using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Models.SafeTensors;
using DotLLM.Vulkan.Interop;
using DotLLM.Vulkan.Kernels;

using QuantType = DotLLM.Core.Configuration.QuantizationType;

namespace DotLLM.Vulkan;

/// <summary>
/// End-to-end Vulkan forward pass for Llama-family transformer models.
/// Implements <see cref="IModel"/> using the wave-1/wave-2 Vulkan compute
/// kernels: <see cref="MatMulF32Kernel"/> plus the Q8_0 matmul kernels
/// (<see cref="MatMulQ8_0Kernel"/> for decode-path GEMV,
/// <see cref="MatMulQ8_0GemmKernel"/> for batched prefill),
/// <see cref="RmsNormF32Kernel"/>, <see cref="RopeF32Kernel"/>,
/// <see cref="AttentionF32Kernel"/>, <see cref="SwiGluF32Kernel"/>, and
/// <see cref="AddKernel"/> for residuals.
/// </summary>
/// <remarks>
/// <para>
/// Supported quantized weights stay on device in their source byte layout
/// and are consumed directly by the matching matmul kernels. This covers
/// Q8_0, Q4_K, Q5_K, Q6_K, F16, and BF16 where shape constraints permit;
/// unsupported shapes fall back to F32 upload. All non-matmul kernels remain
/// F32. Transformer-family MLA and MoE layers are handled by dedicated Vulkan
/// branches; SSM / Mamba models use their separate Vulkan model type.
/// </para>
/// <para>
/// Forward pass is fence-pipelined: a single persistent command buffer
/// records every kernel dispatch + inter-kernel pipeline barrier for the
/// whole forward, submits once per forward, and waits on a single fence
/// before downloading logits. Legacy synchronous kernel launches (one
/// <c>vkQueueWaitIdle</c> per kernel) are only used by the standalone
/// unit tests.
/// </para>
/// <para>
/// Architectural parallel with <c>DotLLM.Cuda.CudaTransformerModel</c>:
/// upload weights once at construction, reuse a single
/// <see cref="VulkanForwardState"/> for scratch. Each linear projection
/// dispatches through <see cref="RecordMatmul"/> which picks
/// <c>matmul_q8_0</c> / <c>matmul_q8_0_gemm</c> / <c>matmul_f32</c> based on
/// the weight's device-side quant type and <c>seqLen</c>. Logits come back
/// as a single <see cref="UnmanagedTensor"/> of shape <c>[1, vocabSize]</c>
/// matching the CUDA return convention.
/// </para>
/// </remarks>
public sealed partial class VulkanTransformerModel : IModel, IEmbeddingModel, IVulkanResidualModifierHost, DotLLM.Core.Diagnostics.IHiddenStateTapHost
{
    /// <summary>
    /// Applies a runtime LoRA adapter (#2108) on every host layout. The Gemma 4 backbone (Gemma 4 and DiffusionGemma, #2159) applies q/k/v/o and the dense gate/up/down
    /// (<c>RecordGemma4Attention</c> / <c>RecordGemma4Ffn</c> dense branch); the sites it has no hook for (routed experts, the diffusion region split and the self-conditioning
    /// module) are refused per site by <see cref="RequireAdapterAcceptable"/>, never silently dropped.
    /// </summary>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    /// <remarks>#2143: draft-model and prompt-lookup verify / replay carry the adapter; covered by <c>AdapterSpeculationCases</c> (identity under an adapter, drop-the-adapter arm).</remarks>
    public bool SupportsSpeculativeVerifyWithAdapter => SupportsRuntimeLora;

    private bool IsGemma4Backbone => Config.Architecture is DotLLM.Core.Configuration.Architecture.Gemma4 or DotLLM.Core.Configuration.Architecture.DiffusionGemma;

    private ILoraAdapter? _loraValidated;   // last adapter that passed RequireAdapterAcceptable: the per-forward check is one reference compare

    // Every adapter that passed (#2143): interleaved requests with different adapters (a pipelined batch, the scheduler) would otherwise re-walk the adapter each step
    // through the single slot above. Weak: an entry lives as long as its adapter.
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<ILoraAdapter, object> _loraAdmitted = new();

    /// <inheritdoc/>
    /// <remarks>
    /// Per site (#2108): an entry is accepted only when this model has an apply site for it on that layer's layout; every other entry is refused by name, so nothing is
    /// uploaded and then skipped. Also here (they used to fail mid-forward): the adapter / model compatibility check, the absorbed-MLA <c>kv_b_proj</c> refusal and the
    /// routed-expert shape check. Cached per adapter instance.
    /// </remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _loraValidated)) return;
        if (_loraAdmitted is not null && _loraAdmitted.TryGetValue(adapter, out _)) { _loraValidated = adapter; return; }
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(VulkanTransformerModel), Config.VocabSize, Config.HiddenSize, VulkanModelSiteSupport.BothDora);   // #2333: embed_tokens / lm_head applied below; a DoRA magnitude on them is refused by site name
        if (adapter.HasDora) RequireDoraAcceptable(adapter);   // #2375: dense layer sites apply DoRA (g once per adapter, epilogue after the delta); everything else is refused by name there
        if (_mlaAbsorbed && MlaLoraHeadTmpBf16Override is null) _ = MlaTmpEnvBf16;   // a bad DOTLLM_LORA_TMP fails here (ArgumentException), not mid-forward (#2221)
        if (_weights is null) return;   // not constructed (reflection): class-level capability only
        var layers = _weights.Layers;
        var entries = adapter.EnumerateWeights();
        if (entries is null)
        {
            bool layout = IsGemma4Backbone;
            for (int i = 0; i < layers.Length && !layout; i++) layout = layers[i].Mla is not null || layers[i].Moe is not null;
            if (layout)
                throw new LoraNotSupportedException(
                    $"LoRA adapter '{adapter.Name}' cannot enumerate its sites, so it cannot be checked against this model's MLA / MoE layers; refusing it rather than risk dropping entries.");
            if (!adapter.IsCompatible(Config)) throw NotCompatible(adapter);
            _loraValidated = adapter;
            return;
        }
        List<string>? bad = null;
        HashSet<(int Layer, string Kind)>? singular = null, plural = null;
        HashSet<int>? expertLayers = null;
        foreach (var (layer, proj, region, w) in entries)
        {
            if (LoraModelSites.IsModelSiteEntry(layer)) continue;   // #2333: the embedding / LM-head sites belong to no layer (admitted by LoraModelSites.Require above)
            string? why = region != LoraRegion.Any ? (IsGemma4Backbone
                    ? "region-scoped (diffusion encoder / decoder) entries have no Vulkan hook: the delta would need a per-row-range split of every site; the CPU model applies them"
                    : "region-scoped entries are not supported")
                : layer == LoraAdapter.SelfConditioningLayerIndex ? "the diffusion self-conditioning module has no LoRA hook on Vulkan (the CPU model applies it; to be filled, #2236)"
                : (uint)layer >= (uint)layers.Length ? $"the model has {layers.Length} layers"
                : LoraSiteRefusal(in layers[layer], layer, proj, w);
            if (why is null && !IsVulkanLoraSiteName(proj))   // #2215: an admitted site must be a declared site name (the uploader contract test relies on it)
                throw new InvalidOperationException($"{nameof(VulkanTransformerModel)} admitted LoRA site '{proj}', which is missing from {nameof(VulkanLoraSiteNames)}.");
            if (why is not null) (bad ??= []).Add($"layer {layer} '{proj}' ({why})");
            if (why is null && proj.StartsWith("mlp.experts.", StringComparison.Ordinal)) (expertLayers ??= []).Add(layer);
            if (proj.StartsWith("mlp.shared_expert.", StringComparison.Ordinal)) (singular ??= []).Add((layer, proj["mlp.shared_expert.".Length..]));
            else if (proj.StartsWith("mlp.shared_experts.", StringComparison.Ordinal)) (plural ??= []).Add((layer, proj["mlp.shared_experts.".Length..]));
        }
        // Both spellings of the SAME shared projection of one layer would stack two deltas on one weight (the single-expert recorder applies both names): refused by name,
        // as on the CPU and CUDA hosts (#2143).
        if (singular is not null && plural is not null)
            foreach (var (layer, kind) in singular)
                if (plural.Contains((layer, kind)))
                    (bad ??= []).Add($"layer {layer} 'mlp.shared_expert.{kind}' and 'mlp.shared_experts.{kind}' (both spellings target the same shared projection: use one)");
        // A routed bank with neither a scalar indexed kernel nor an indexed MMVQ kernel on this model (a codebook IQ / Q3_K / Q2_0 bank on an integer-dot device with the MoE MMVQ
        // kernels opted out or failed to build) cannot carry the indexed expert deltas on any arm: the grouped arm that serves its no-adapter prefill cannot take them, and its
        // decode has no path even without an adapter. Refused here by bank type instead of failing mid-forward (#2143).
        if (expertLayers is not null)
            foreach (int layer in expertLayers.Order())
                if (layers[layer].Moe is { } moe && LacksScalarIndexedKernel(moe) && !IndexedMmvqServes(moe))
                    (bad ??= []).Add(!ScalarIndexedOffsetsFit(moe)
                        ? $"layer {layer} routed experts ({moe.W1DeviceQuantType} / {moe.W3DeviceQuantType} / {moe.W2DeviceQuantType} banks of {moe.NumExperts} x {moe.IntermediateSize} x {moe.HiddenSize}: "
                            + "the bank holds more than 2^32 elements, beyond the u32 element offsets of the F32 / F16 scalar indexed kernel, and no indexed MMVQ kernel serves it)"
                        : $"layer {layer} routed experts ({moe.W1DeviceQuantType} / {moe.W3DeviceQuantType} / {moe.W2DeviceQuantType} banks: "
                        + "no indexed MMVQ kernel is available on this model and the bank type has no scalar indexed kernel, so no expert arm can apply the delta; "
                        + "the same bank also has no decode path without an adapter)");
        if (bad is not null)
            throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}': {nameof(VulkanTransformerModel)} cannot apply these adapter sites: {string.Join("; ", bad.Take(8))}{(bad.Count > 8 ? $"; and {bad.Count - 8} more" : "")}. "
                + "The adapter is refused rather than partly applied.");
        // No descriptor-set budget refusal (#2143): every site (token-level, split plural shared, routed expert) is one tuple per delta kernel, and a full
        // DescriptorSetCache chains another pool instead of overflowing mid-forward; the caches are reset when the adapter changes (Forward), so tuples do not accumulate.
        // After the per-site check, so an unsupported site is named precisely instead of failing as a generic mismatch; this covers the dense shapes. A pipeline stage
        // (_firstLayer > 0) holds window-local indices while its per-layer config tables are the whole model's: translate them, as the stage's own layer loop does (#2143).
        if (!LayerWindowLoraAdapter.IsCompatibleAt(adapter, Config, _firstLayer)) throw NotCompatible(adapter);
        _loraValidated = adapter;
        _loraAdmitted?.AddOrUpdate(adapter, string.Empty);
    }

    /// <summary>
    /// The site names this host's LoRA admission can accept (#2215; routed experts as <c>mlp.experts.0.*</c> samples of the <c>mlp.experts.{j}.*</c> pattern). Admission
    /// asserts every site it accepts is in this set (<see cref="IsVulkanLoraSiteName"/>), and the uploader stages every entry under <see cref="LoraSiteContract"/>, so a
    /// device-free test can check that each admitted site is staged, never skipped.
    /// </summary>
    internal static readonly string[] VulkanLoraSiteNames =
        ["q_proj", "k_proj", "v_proj", "o_proj", "attn_gate", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "gate_proj", "up_proj", "down_proj",
         "mlp.experts.0.gate_proj", "mlp.experts.0.up_proj", "mlp.experts.0.down_proj",
         // #2143: the router, the shared-expert gate vector and the shared-expert projections (singular, and DeepSeek's fused plural site)
         "mlp.gate", "mlp.shared_expert_gate", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
         "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj"];

    /// <summary>True when <paramref name="proj"/> is one of <see cref="VulkanLoraSiteNames"/> (any expert index).</summary>
    internal static bool IsVulkanLoraSiteName(string proj)
        => Array.IndexOf(VulkanLoraSiteNames, proj) >= 0 || Qwen3MoeHybridLora.TryParseExpertSite(proj, out _, out _);

    /// <summary>
    /// This host's uploader contract (#2215): routed experts packed per (layer, projection) for the packed expert kernel (#2131: <see cref="VulkanLoraAdapter.GetExperts"/> is the
    /// only expert lookup this host makes, so an unpacked contract would stage them where nothing reads them), every other admitted site staged; nothing is applied elsewhere.
    /// </summary>
    internal static readonly VulkanLoraAdapter.SiteContract LoraSiteContract = new(nameof(VulkanTransformerModel), PackExperts: true, SkipZeroScale: true, ModelSiteDora: true, LayerSiteDora: true);

    /// <summary>This model's contract: <see cref="LoraSiteContract"/> plus its shared-expert count, so a fused plural shared site is split per expert at upload (#2143).</summary>
    private readonly VulkanLoraAdapter.SiteContract _loraSiteContract;

    private static LoraNotSupportedException NotCompatible(ILoraAdapter adapter)
        => new($"LoRA adapter '{adapter.Name}' is not compatible with the loaded model (layer count, hidden size, or per-projection dimensions mismatch).");

    /// <summary>Why <paramref name="proj"/> has no apply site on a layer of this layout (or null when it has one). Mirrors the <c>MaybeApplyLoraDelta</c> / expert call sites.</summary>
    private string? LoraSiteRefusal(in VulkanWeights.LayerBuffers lw, int layer, string proj, LoraLayerWeights w)
    {
        var mla = lw.Mla;
        if (lw.Gemma4 is { } g4)
        {
            // Gemma 4 / DiffusionGemma (#2159): q/k/v/o and the dense gate/up/down are hooked; a shared-KV layer has no K/V projections and a V-less global layer has
            // no V projection (V is the raw K projection), so an entry there has no base weight to adapt. Routed experts have no hook (fused gate_up bank, per-expert down scale).
            switch (proj)
            {
                case "q_proj" or "o_proj" or "gate_proj" or "up_proj" or "down_proj":
                    return null;
                case "k_proj":
                    return Config.LayerHasOwnKv(layer) ? null : "shared-KV layer: no K projection";
                case "v_proj":
                    return !Config.LayerHasOwnKv(layer) ? "shared-KV layer: no V projection"
                        : g4.VFromK ? "V-less global layer: V is the raw K projection, there is no v_proj weight" : null;
                default:
                    return Qwen3MoeHybridLora.TryParseExpertSite(proj, out _, out _)
                        ? "Gemma 4 routed experts have no LoRA hook on Vulkan (fused gate_up bank, per-expert down scale; the CPU model applies them; to be filled, #2236)"
                        : "no apply site for this projection on the Gemma 4 backbone";
            }
        }
        switch (proj)
        {
            case "q_proj":
                return mla is { QLoraRank: > 0 } ? "this MLA layer factorises Q (q_a_proj / q_b_proj)" : null;
            case "q_a_proj" or "q_b_proj":
                return mla is { QLoraRank: > 0 } ? null : "no factorised Q on this layer";
            case "kv_b_proj":
                if (mla is null) return "not an MLA layer";
                // Absorbed path (#2158): the delta is applied on the absorbed product's inputs / outputs, never by materialising kv_b.
                if (_mlaAbsorbed && _mlaLoraHead is null) return "the MLA LoRA head kernel (mla_lora_head_f32.spv) is not available in this build";
                {
                    var c = Config.MlaConfig!;
                    int kvOut = Config.NumAttentionHeads * (c.QkNopeHeadDim + c.VHeadDim);
                    return w.InputDim != c.KvLoraRank || w.OutputDim != kvOut
                        ? $"factor shape {w.InputDim}x{w.OutputDim} differs from kv_b_proj {c.KvLoraRank}x{kvOut} (input x output)" : null;
                }
            case "kv_a_proj_with_mqa":
                if (mla is null) return "not an MLA layer";
                if (!_mlaAbsorbed && _mlaLoraHead is null) return "the MLA LoRA head kernel (mla_lora_head_f32.spv) is not available in this build";
                {
                    var c = Config.MlaConfig!;
                    return w.InputDim != Config.HiddenSize || w.OutputDim != c.KvLoraRank + c.QkRopeHeadDim
                        ? $"factor shape {w.InputDim}x{w.OutputDim} differs from kv_a_proj_with_mqa {Config.HiddenSize}x{c.KvLoraRank + c.QkRopeHeadDim} (input x output)" : null;
                }
            case "k_proj" or "v_proj":
                return mla is not null ? "MLA layers have no k_proj / v_proj" : null;
            case "o_proj":
                return null;
            case "attn_gate":   // #2418: muse-glimmer's gated-attention gate (hidden -> heads * head_dim); the shape is checked by IsCompatible below
                return lw.AttnGate is not null ? null : "this layer has no attention gate (only muse-glimmer does)";
            case "gate_proj" or "up_proj" or "down_proj":
                return lw.Moe is not null ? "MoE layer: the dense FFN has no site, routed experts are adapted as mlp.experts.{j}.*" : null;
            case "mlp.gate":   // #2143: the router; the delta joins the raw logits before the router bias, softmax / sigmoid and top-k
                return lw.Moe is not { } router ? "not a MoE layer (no router)" : LoraShapeRefusal(w, router.HiddenSize, router.NumExperts, "router");
            case "mlp.shared_expert_gate":   // #2143: the shared-expert gate vector; the delta joins the gate logit before the sigmoid
                if (lw.Moe is not { } gate) return "not a MoE layer (no shared expert)";
                if (gate.SharedExpertGate is null) return "this layer has no shared-expert gate vector";
                return gate.NumSharedExperts != 1 ? "the layer does not have exactly one shared expert" : LoraShapeRefusal(w, gate.HiddenSize, 1, "shared-expert gate vector");
            case "mlp.shared_experts.gate_proj" or "mlp.shared_experts.up_proj" or "mlp.shared_experts.down_proj":   // #2143: DeepSeek-style several shared experts as ONE fused site (n * sharedIntermediate wide)
                if (lw.Moe is not { } many) return "not a MoE layer (no shared experts)";
                if (many.NumSharedExperts < 1) return "this layer has no shared expert";
                return proj.EndsWith("down_proj", StringComparison.Ordinal)
                    ? LoraShapeRefusal(w, many.NumSharedExperts * many.SharedIntermediateSize, many.HiddenSize, "fused shared experts down projection")
                    : LoraShapeRefusal(w, many.HiddenSize, many.NumSharedExperts * many.SharedIntermediateSize, "fused shared experts projection");
            case "mlp.shared_expert.gate_proj" or "mlp.shared_expert.up_proj" or "mlp.shared_expert.down_proj":   // #2143
                if (lw.Moe is not { } shared) return "not a MoE layer (no shared expert)";
                if (shared.NumSharedExperts != 1) return shared.NumSharedExperts == 0 ? "this layer has no shared expert" : "the layer has more than one shared expert (the site names a single one)";
                return proj.EndsWith("down_proj", StringComparison.Ordinal)
                    ? LoraShapeRefusal(w, shared.SharedIntermediateSize, shared.HiddenSize, "shared expert down projection")
                    : LoraShapeRefusal(w, shared.HiddenSize, shared.SharedIntermediateSize, "shared expert projection");
        }
        if (!Qwen3MoeHybridLora.TryParseExpertSite(proj, out int expert, out string kind))
            return "no apply site for this projection on Vulkan (shared-expert and other targets are not adapted)";
        if (lw.Moe is not { } moe) return "no routed experts on this layer";
        if (_moeIndexedLoraDelta is null) return "the indexed per-expert LoRA kernel is not available in this build";
        if (expert >= moe.NumExperts) return $"expert {expert} is outside the layer's {moe.NumExperts} experts";
        (int inDim, int outDim) = kind == "down_proj" ? (moe.IntermediateSize, moe.HiddenSize) : (moe.HiddenSize, moe.IntermediateSize);
        return w.InputDim != inDim || w.OutputDim != outDim
            ? $"factor shape {w.InputDim}x{w.OutputDim} differs from the expert projection {inDim}x{outDim} (input x output)"
            : null;
    }

    private static string? LoraShapeRefusal(LoraLayerWeights w, int inDim, int outDim, string what)
        => w.InputDim != inDim || w.OutputDim != outDim
            ? $"factor shape {w.InputDim}x{w.OutputDim} differs from the {what} {inDim}x{outDim} (input x output)"
            : null;

    /// <summary>Test-only mutants (#2143) of the router / shared-expert LoRA sites on this host, so a test can show it fails against a wrong implementation.</summary>
    internal enum LoraMutantVk
    {
        /// <summary>No mutation.</summary>
        None,
        /// <summary>Applies the router and shared-gate-vector sites nowhere.</summary>
        SkipRouting,
        /// <summary>Applies the router delta to the logits AFTER the top-k kernel consumed them (selection and weights ignore it).</summary>
        RouterAfterTopk,
        /// <summary>Applies the shared-gate-vector delta to the gate value AFTER the sigmoid-gated add (the logit the sigmoid reads is unadapted).</summary>
        SharedGateAfterSigmoid,
        /// <summary>Applies the router / shared sites of layer <c>l</c> with the factors of layer <c>l ^ 1</c>.</summary>
        WrongLayer,
        /// <summary>Applies the shared-expert gate / up / down projection sites nowhere.</summary>
        SkipShared,
        /// <summary>Applies the shared down delta AFTER the sigmoid gate scaled the shared output (an unscaled delta).</summary>
        SharedDownAfterGate,
        /// <summary>Swaps the shared gate and up deltas (the factors of gate_proj land on up and vice versa).</summary>
        SwapSharedGateUp,
        /// <summary>Applies the routed-expert sites nowhere.</summary>
        SkipExperts,
        /// <summary>Applies expert e's factors to expert (e + 1) mod n's rows.</summary>
        WrongExpert,
    }

    internal LoraMutantVk LoraMut { get; set; }

    /// <summary>Test seam (#2143): called once per forward per MoE layer with the layer and the selected expert ids <c>[seqLen * topK]</c> (read back after the submission); null (default) = off, one null check per MoE layer.</summary>
    internal Action<int, int[]>? RoutingTap { get; set; }

    /// <summary>Test seam (#2143): when set, counts the token-level LoRA delta dispatches recorded per adapter site name (the hook reached the site); null (default) = off.</summary>
    internal Dictionary<string, int>? LoraSiteHits { get; set; }

    private VulkanDevice.Buffer? _routingTapBuf;
    private int _routingTapRows;

    private void EnsureRoutingTapBuffer(int seqLen)
    {
        int topK = Config.Moe?.NumExpertsPerTok ?? 0;
        if (topK <= 0) return;
        int rows = Config.NumLayers * seqLen * topK;
        if (_routingTapBuf is not null && _routingTapRows >= rows) return;
        _routingTapBuf?.Dispose();
        _routingTapBuf = _device.AllocateDeviceLocal((long)rows * sizeof(int));
        _routingTapRows = rows;
    }

    private void RecordRoutingTapCopy(nint cmdBuf, int layer, int seqLen, int topK)
    {
        if (_routingTapBuf is null) return;
        long bytes = (long)seqLen * topK * sizeof(int);
        BarrierComputeToTransfer(cmdBuf);
        RecordCopyBufferRange(cmdBuf, _state.MoeTopkIndices!, _routingTapBuf, srcOffset: 0, dstOffset: (ulong)((long)layer * seqLen * topK * sizeof(int)), size: (ulong)bytes);
        BarrierTransferToCompute(cmdBuf);
    }

    private void FlushRoutingTap(int seqLen)
    {
        if (RoutingTap is not { } tap || _routingTapBuf is null) return;
        int topK = Config.Moe!.NumExpertsPerTok, per = seqLen * topK;
        var all = new int[_routingTapRows];
        _device.Download(_routingTapBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<int, float>(all.AsSpan()));
        for (int l = 0; l < Config.NumLayers; l++)
            if (_weights.Layers[l].Moe is not null) tap(l, all.AsSpan(l * per, per).ToArray());
    }

    private readonly VulkanDevice _device;
    private readonly VulkanWeights _weights;
    private readonly VulkanForwardState _state;

    /// <summary>
    /// The device this model's buffers live on. Test-visible only — probes that
    /// read back device memory MUST use the model's own <see cref="VulkanDevice"/>
    /// (a second device sees different buffer handles; see the descriptor-cache
    /// handle-aliasing note in #467).
    /// </summary>
    internal VulkanDevice Device => _device;

    // Kernels — one instance each, pipelines are reused across all launches.
    private readonly MatMulF32Kernel _matmul;
    private readonly MatMulQ8_0Kernel _matmulQ8;
    private readonly MatMulQ8_0GemmKernel _matmulQ8Gemm;
    // Optional: coopmat Q8_0 GEMM for prefill (seqLen>1) on devices that
    // advertise VK_KHR_cooperative_matrix. ~3.8× over the scalar GEMM on AMD
    // RDNA3.5 iGPU at Llama-3 4096² N=64 (790 vs 209 GFLOPS). Null on devices
    // without coopmat — the router falls back to _matmulQ8Gemm then.
    private readonly MatMulQ8_0GemmCoopmatKernel? _matmulQ8GemmCoopmat;
    // Q5_0 matmul kernels (#344) — the legacy 32-element-block 5-bit format.
    // Always created; the dispatcher in RecordMatmul branches on the device-side
    // QuantizationType per call. No MMVQ/MMQ integer-dot variants yet (out of
    // scope per the unit-0 plan), so these are the only Q5_0 consumers.
    private readonly MatMulQ5_0GemvF32Kernel _matmulQ5_0;
    private readonly MatMulQ5_0GemmF32Kernel _matmulQ5_0Gemm;
    // Q2_K + Q3_K matmul kernels — completes the K-quant family on Vulkan.
    // Always created; the dispatcher in RecordMatmul branches on the
    // device-side QuantizationType per call. No coopmat variants — follow-up
    // ticket sibling of the Q4_K / Q5_K / Q6_K coopmat work.
    private readonly MatMulQ2KGemvF32Kernel _matmulQ2K;
    private readonly MatMulQ2KGemmF32Kernel _matmulQ2KGemm;
    private readonly MatMulQ3KGemvF32Kernel _matmulQ3K;
    private readonly MatMulQ3KGemmF32Kernel _matmulQ3KGemm;
    // Q4_K_M matmul kernels — Phase 1 of K-quant work. Always created; the
    // dispatcher in RecordMatmul branches on the device-side QuantizationType
    // per call. Coopmat Q4_K is a follow-up ticket.
    private readonly MatMulQ4KGemvF32Kernel _matmulQ4K;
    private readonly MatMulQ4KGemmF32Kernel _matmulQ4KGemm;
    // Q5_K_M matmul kernels — Phase 1 sibling of Q4_K. Same dispatch shape
    // as Q4_K (just one extra qh-byte read per element); always created.
    private readonly MatMulQ5KGemvF32Kernel _matmulQ5K;
    private readonly MatMulQ5KGemmF32Kernel _matmulQ5KGemm;
    // IQ4_NL / IQ4_XS matmul kernels — IQ-family follow-up to the K-quant
    // Phase 1 work. Same dispatch shape as Q4_K/Q5_K/Q6_K (one workgroup per
    // output row for GEMV, 16x16 cell tile for GEMM). IQ4_NL uses 32-element
    // blocks (alignment 32) while IQ4_XS uses 256-element super-blocks.
    private readonly MatMulIq4NlGemvF32Kernel _matmulIq4Nl;
    private readonly MatMulIq4NlGemmF32Kernel _matmulIq4NlGemm;
    private readonly MatMulIq4XsGemvF32Kernel _matmulIq4Xs;
    private readonly MatMulIq4XsGemmF32Kernel _matmulIq4XsGemm;
    // IQ1_S matmul kernels — smallest GGUF quant (~1.5-1.7 bpw). Same dispatch
    // shape as IQ4_XS: one workgroup per output row for GEMV, 16x16 cell tile
    // for GEMM. 256-element super-block alignment.
    private readonly MatMulIq1SGemvF32Kernel _matmulIq1S;
    private readonly MatMulIq1SGemmF32Kernel _matmulIq1SGemm;
    // I2_S matmul kernels — BitNet b1.58 ternary (~1.6 bpw). 128-element block
    // alignment; raw on-device layout is m·(K/4) packed bytes + one trailing
    // per-tensor float32 scale. Decode via GEMV, prefill via 16x16-tiled GEMM.
    private readonly MatMulI2SGemvF32Kernel _matmulI2S;
    private readonly MatMulI2SGemmF32Kernel _matmulI2SGemm;
    // PQ2_0 matmul kernel — PrismML Bonsai ternary (~2.1 bpw incl. per-group fp16
    // scale). 128-element group alignment; raw on-device layout is (K/128)·34
    // packed-group bytes per row (2-byte fp16 scale + 32-byte codes per group,
    // no per-tensor tail scale, unlike I2_S). Decode via GEMV, prefill via the
    // 32x32 register-blocked GEMM ported from the I2_S design (#233).
    private readonly MatMulPQ2_0GemvF32Kernel _matmulPQ2_0;
    private readonly MatMulPQ2_0GemmF32Kernel _matmulPQ2_0Gemm;
    // PTQ1_0 matmul kernels — PrismML Bonsai dense-trit ternary (1.75 bpw incl. the per-group
    // fp16 scale). Always created alongside the PQ2_0 pair (#436).
    private readonly MatMulPTQ1_0GemvF32Kernel _matmulPTQ1_0;
    private readonly MatMulPTQ1_0GemmF32Kernel _matmulPTQ1_0Gemm;
    // Q6_K_M matmul kernels — Phase 1 sibling of Q4_K / Q5_K, completing the
    // K-quant matmul kernel coverage. Q6_K is structurally simpler on the
    // metadata side (no dmin / 6-bit-packed scales) but has a more intricate
    // (ql, qh) byte-extraction; always created.
    private readonly MatMulQ6KGemvF32Kernel _matmulQ6K;
    private readonly MatMulQ6KGemmF32Kernel _matmulQ6KGemm;
    // IQ2 family (XXS / XS / S) matmul kernels — IQ-family follow-up to the
    // K-quant / IQ4 work. Same dispatch shape as Q4_K/IQ4_XS GEMV/GEMM. The
    // three variants share one Iq2Codebooks instance (4 SSBOs: 3 grids +
    // ksigns) created on the first kernel and threaded through via
    // CreateWithCodebooks. IQ2_S only needs its own grid (no ksigns — sign
    // mask is stored explicitly per pair) but reuses the shared host for
    // disposal symmetry.
    private readonly Iq2Codebooks _iq2Codebooks;
    private readonly MatMulIq2XxsGemvF32Kernel _matmulIq2Xxs;
    private readonly MatMulIq2XxsGemmF32Kernel _matmulIq2XxsGemm;
    private readonly MatMulIq2XsGemvF32Kernel _matmulIq2Xs;
    private readonly MatMulIq2XsGemmF32Kernel _matmulIq2XsGemm;
    private readonly MatMulIq2SGemvF32Kernel _matmulIq2S;
    private readonly MatMulIq2SGemmF32Kernel _matmulIq2SGemm;
    // IQ3 family (XXS / S) matmul kernels — IQ-family follow-up. Shares the
    // same SSBO codebook pattern as IQ2: Iq3Codebooks owns the IQ3_XXS grid
    // (256 × 4 bytes) + IQ3_S grid (512 × 4 bytes), shared across all 4 kernels
    // via CreateWithCodebooks. Bit-perfect against the CPU oracle (Iq3Fixture).
    private readonly Iq3Codebooks _iq3Codebooks;
    private readonly MatMulIq3XxsGemvF32Kernel _matmulIq3Xxs;
    private readonly MatMulIq3XxsGemmF32Kernel _matmulIq3XxsGemm;
    private readonly MatMulIq3SGemvF32Kernel _matmulIq3S;
    private readonly MatMulIq3SGemmF32Kernel _matmulIq3SGemm;
    // F16 / BF16 native matmul kernels — Phase 8. Always created; the
    // RecordMatmul dispatcher routes per device-side QuantizationType. The
    // F16 GEMM coopmat path is optional (null when the device does not
    // advertise VK_KHR_cooperative_matrix); the scalar GEMM picks up the
    // slack on those devices. BF16 has no coopmat path — KHR_coopmat exposes
    // F16 / Sint8 operands on mainstream drivers, not BF16.
    private readonly MatMulF16GemvF32Kernel _matmulF16;
    private readonly MatMulF16GemmF32Kernel _matmulF16Gemm;
    private readonly MatMulF16GemmCoopmatKernel? _matmulF16GemmCoopmat;

    /// <summary>IQ1/IQ2/IQ3 prefill: dequantise to F16 scratch + F16 coopmat GEMM (#621). Null when disabled or unsupported.</summary>
    private IqF16PrefillMatmul? _iqF16Prefill;
    private readonly MatMulBf16GemvF32Kernel _matmulBf16;
    private readonly MatMulBf16GemmF32Kernel _matmulBf16Gemm;
    // Optional decode-path fusion of rmsnorm + Q8_0 GEMV. Eliminates one
    // dispatch + one barrier per attn-norm/Q proj and per ffn-norm/Gate proj
    // (60 dispatches per decode at 30 layers). Null when the SPV is missing
    // or when the model's hidden size exceeds the shader's on-chip cap;
    // router falls back to the standalone (rmsnorm + matmul_q8_0) pair.
    private readonly RmsNormMatmulQ8_0FusedKernel? _rmsnormMatmulQ8Fused;
    private readonly RmsNormQuantizeQ8_1FusedKernel? _rmsnormQuantQ8Fused;
    // Fused SwiGLU + Q8_1 quantize for the down_proj decode GEMV (issue #71,
    // sibling of _rmsnormQuantQ8Fused / issue #145). Null when the SPV is
    // missing; TryRecordFusedSwiGluQuantizeDown then falls back to the
    // standalone SwiGLU -> barrier -> quantize -> barrier -> MMVQ chain.
    private readonly SwiGluQuantizeQ8_1FusedKernel? _swigluQuantQ8Fused;
    // dp4a MMVQ decode path (issue #46) — both null when the device lacks
    // integer-dot-product support, the SPVs are missing, or the env-var
    // opt-out is set; RecordMatmul then falls back to the F32-in Q8_0 GEMV.
    private readonly QuantizeQ8_1Kernel? _quantizeQ8_1;
    private readonly MatMulQ8_0MmvqKernel? _matmulQ8Mmvq;
    // Residual-fused Q8_0 MMVQ decode GEMV (issue #379) — folds the
    // post-matmul residual add into the kernel's final store, eliminating
    // the separate AddKernel dispatch + barrier at o_proj/down_proj residual
    // sites. Null under the same conditions as _matmulQ8Mmvq (plus a missing
    // fused SPV); the router then falls back to _matmulQ8Mmvq + AddKernel.
    private readonly MatMulQ8_0MmvqResidualKernel? _matmulQ8MmvqResidual;
    // Fused dual-output Q8_0 MMVQ decode GEMV (issue #71) — collapses a
    // same-K, same-quant-type PAIR of MMVQ GEMVs sharing one quantized
    // activation (the FFN gate_proj/up_proj group; both K = hidden_size)
    // into ONE dispatch instead of two barrier-free-but-separate ones.
    // OFF BY DEFAULT (opt-in via DOTLLM_VULKAN_MMVQ_DUAL=1) — measured
    // GPU-time regression on RTX 3060, see IsMmvqDualEnabled's doc comment.
    // Null unless explicitly enabled AND _matmulQ8Mmvq is live AND the fused
    // SPV is present; RecordMmvqGroupGemvs then falls back to the
    // per-projection loop (unchanged pre-#71 behaviour).
    private readonly MatMulQ8_0MmvqDualKernel? _matmulQ8MmvqDual;
    // dp4a MMVQ decode path for Q4_K (issue #52) — null under the same
    // conditions as _matmulQ8Mmvq; reuses _quantizeQ8_1 + the Q8_1Xq/Xds
    // activation scratch. RecordMatmul falls back to the F32-in Q4_K GEMV.
    private readonly MatMulQ4KMmvqKernel? _matmulQ4KMmvq;
    // dp4a MMVQ decode path for Q6_K (issue #338) — null under the same
    // conditions as _matmulQ8Mmvq; reuses _quantizeQ8_1 + the Q8_1Xq/Xds
    // activation scratch. RecordMatmul falls back to the F32-in Q6_K GEMV.
    // On 8B-class Q4_K_M models ffn_down/attn_v are Q6_K, so this is the
    // dominant remaining decode GEMV there.
    private readonly MatMulQ6KMmvqKernel? _matmulQ6KMmvq;
    // dp4a MMVQ decode path for Q5_K (issue #338) — sibling of Q4_K/Q6_K MMVQ,
    // completing K-quant decode MMVQ coverage. RecordMatmul falls back to the
    // F32-in Q5_K GEMV when not wired.
    private readonly MatMulQ5KMmvqKernel? _matmulQ5KMmvq;
    // dp4a MMVQ decode path for Q2_K / Q3_K (issue #339) — sibling of the #338
    // K-quant MMVQ kernels. RecordMatmul falls back to the F32-in GEMV otherwise.
    private readonly MatMulQ2KMmvqKernel? _matmulQ2KMmvq;
    private readonly MatMulQ3KMmvqKernel? _matmulQ3KMmvq;
    // dp4a MMVQ decode path for IQ4_NL / IQ4_XS (issue #339) — codebook-lookup
    // weights become int8 for dp4a. RecordMatmul falls back to the F32-in GEMV.
    private readonly MatMulIq4NlMmvqKernel? _matmulIq4NlMmvq;
    private readonly MatMulIq4XsMmvqKernel? _matmulIq4XsMmvq;
    // dp4a MMVQ decode path for the IQ2/IQ3/IQ1 codebook-grid quants (issue #339).
    // Reuse the shared Iq2Codebooks/Iq3Codebooks SSBOs (6 bindings each).
    private readonly MatMulIq2XxsMmvqKernel? _matmulIq2XxsMmvq;
    private readonly MatMulIq2XsMmvqKernel? _matmulIq2XsMmvq;
    private readonly MatMulIq2SMmvqKernel? _matmulIq2SMmvq;
    private readonly MatMulIq3XxsMmvqKernel? _matmulIq3XxsMmvq;
    private readonly MatMulIq3SMmvqKernel? _matmulIq3SMmvq;
    private readonly MatMulIq1SMmvqKernel? _matmulIq1SMmvq;
    // When true (default whenever the MMVQ decode path is wired),
    // RecordSharedInputMmvqGroup quantizes the shared activation once for a group
    // of same-input Q8_0 projections (Q/K/V share the post-attn-norm input;
    // gate/up share the post-ffn-norm input) instead of re-running quantize_q8_1
    // per projection. DOTLLM_VULKAN_MMVQ_NO_SHARE=1 forces the per-projection
    // path (used by the share-vs-no-share bit-identical parity test).
    private readonly bool _mmvqShareActivation = !IsMmvqShareDisabled();
    // Reusable scratch for RecordSharedInputMmvqGroup's projection list — sized
    // for the largest same-input group (Q/K/V = 3). Reused across layers and
    // decode steps to keep command-buffer recording allocation-free (the element
    // type holds a managed VulkanDevice.Buffer, so a Span collection-expression
    // would heap-allocate per call). Recording is single-threaded per model.
    private readonly MmvqGroupProjection[] _mmvqGroupScratch = new MmvqGroupProjection[4];

    /// <summary>
    /// #2425 D1: Muse Glimmer's attention-gate projection reads the same post-attn-norm row as Q/K/V, so it joins their shared-input group
    /// (one Q8_1 quantise at decode instead of a second one behind two barriers). Opt out with <c>DOTLLM_VULKAN_GATE_IN_QKV_GROUP=0</c>.
    /// </summary>
    private static readonly bool GateInQkvGroup = Environment.GetEnvironmentVariable("DOTLLM_VULKAN_GATE_IN_QKV_GROUP") != "0";

    /// <summary>Forwards whose attention gate was recorded inside the shared Q/K/V group (#2425; test hook).</summary>
    internal long GateInQkvGroupCount { get; private set; }

    /// <summary>Per-instance switch for <see cref="GateInQkvGroup"/> (#2425; test hook for same-process A/B).</summary>
    internal bool GateInQkvGroupEnabled { get; set; } = GateInQkvGroup;
    // dp4a MMQ prefill path (issue #50) — both null when the device lacks
    // integer-dot-product support, the SPVs are missing, or the MMQ env-var
    // opt-out is set; RecordMatmul then falls back to the coopmat / scalar
    // F32-in Q8_0 GEMM for seqLen>1.
    private readonly QuantizeQ8_1RowsKernel? _quantizeQ8_1Rows;
    private readonly MatMulQ8_0MmqKernel? _matmulQ8Mmq;
    // Residual-fused Q8_0 MMQ prefill GEMM (issue #379) — prefill analogue of
    // _matmulQ8MmvqResidual. Null under the same conditions as _matmulQ8Mmq
    // (plus a missing fused SPV); the router then falls back to
    // _matmulQ8Mmq + AddKernel.
    private readonly MatMulQ8_0MmqResidualKernel? _matmulQ8MmqResidual;
    private readonly MatMulQ4KMmqKernel? _matmulQ4KMmq;
    // Blocked 128x128 coopmat Q4_K prefill GEMM (issue #582 follow-up). Attached after construction in
    // BuildModel; preferred over MMQ from Q4KCoopmatPreferSeqLen tokens (env opt-out DisableQ4KCoopmatEnvVar).
    private MatMulQ4KGemmCoopmatKernel? _matmulQ4KGemmCoopmat;
    // Same for Q6_K (issue #588): Q4_K_M models carry Q6_K ffn_down/attn_v.
    private MatMulQ6KGemmCoopmatKernel? _matmulQ6KGemmCoopmat;
    // Same for Q2_K (issue #596).
    private MatMulQ2KGemmCoopmatKernel? _matmulQ2KGemmCoopmat;
    // Same for Q5_K (issue #590).
    private MatMulQ5KGemmCoopmatKernel? _matmulQ5KGemmCoopmat;
    // Same for Q5_0 (issue #592).
    private MatMulQ5_0GemmCoopmatKernel? _matmulQ5_0GemmCoopmat;
    // Dense Q5_1 (#1600): F32-in GEMV (decode) + tiled GEMM (prefill), the always-present correctness pair. GLM-4.5-Air's shared-expert
    // down is Q5_1 on 24 layers. #1613 adds the fast arms: dp4a MMVQ decode (shared Q8_1 row), int8-coopmat MMQ (AMD) or dp4a MMQ prefill
    // on Q8_1 rows, and the 128x128x4 F16 coopmat GEMM as the prefill fallback where no MMQ exists.
    private MatMulQ5_1GemvF32Kernel? _matmulQ5_1Gemv;
    private MatMulQ5_1GemmF32Kernel? _matmulQ5_1GemmF32;
    private MatMulQ4_0MmvqKernel? _matmulQ5_1Mmvq;
    // --tensor-overlay TERN_B64_F16 (#1706 S3): dense/indexed packed-ternary MMVQ and the per-layer expert banks. Null without an overlay.
    private MatMulTernB64Kernel? _matmulTern;
    private VulkanTernOverlay? _ternOverlay;
    /// <summary>Ternary overlay expert tensors resident on this model (0 without an overlay; diagnostics / tests).</summary>
    internal int TernExpertTensorCount => _ternOverlay?.ExpertTensorCount ?? 0;
    /// <summary>Dispatches of the packed-ternary dense matmul since load (tests prove the path ran by this count).</summary>
    internal int TernDenseDispatchCount { get; private set; }
    /// <summary>Dispatches of the packed-ternary indexed (routed-expert) matmul since load.</summary>
    internal int TernIndexedDispatchCount { get; private set; }
    private MatMulMmqCm1Kernel? _matmulQ5_1MmqCm1;
    private MatMulQ4_1MmqKernel? _matmulQ5_1Mmq;
    private MatMulQ4_0GemmCoopmatKernel? _matmulQ5_1GemmCoopmat;
    /// <summary>Dense projections that ran on the packed Q5_1 kernels (#1600; test / proof hook).</summary>
    internal long Q5_1DenseDispatchCount { get; private set; }
    /// <summary>Dense Q5_1 projections that ran on the #1613 fast arms (MMVQ decode, MMQ / coopmat prefill) rather than the F32-in pair; test / proof hook.</summary>
    internal long Q5_1FastDispatchCount { get; private set; }
    /// <summary><c>DOTLLM_VK_Q5_1_FAST=0</c> keeps dense Q5_1 on the #1600 F32-in GEMV / GEMM (A/B against the #1613 MMVQ / MMQ / coopmat arms).</summary>
    public const string Q5_1FastEnvVar = "DOTLLM_VK_Q5_1_FAST";
    /// <summary>Runtime switch for the #1613 Q5_1 fast arms (default from <see cref="Q5_1FastEnvVar"/>); off = the #1600 F32-in pair. The
    /// kernels stay created, so a test can A/B both paths on one loaded model.</summary>
    internal bool Q5_1FastEnabled { get; set; } = Environment.GetEnvironmentVariable(Q5_1FastEnvVar) != "0";
    // Native Q4_0 (issue #1018): scalar F32-in GEMV / GEMM fallbacks, dp4a MMVQ decode (needs the shared Q8_1 activation scratch) and the
    // 128x128x4 coopmat prefill GEMM. All created post-construction; a null optional kernel just selects the next fallback.
    private MatMulQ4_0GemvF32Kernel? _matmulQ4_0;
    private MatMulQ4_0GemmF32Kernel? _matmulQ4_0Gemm;
    private MatMulQ4_0MmvqKernel? _matmulQ4_0Mmvq;
    private MatMulQ4_0GemmCoopmatKernel? _matmulQ4_0GemmCoopmat;
    // Native Q4_1 (issue #1171, Recursive Flint): the same four kernel classes on the 20-byte block (value d * nibble + m).
    // Native NVFP4 (#1579): 36-byte blocks of 64, read in place; scalar GEMV/GEMM and the coopmat GEMM apply the per-tensor X.scale
    // (VulkanNvfp4Scales) to the output. Routed banks use the indexed kernel with a per-expert scale buffer.
    private MatMulNvfp4F32Kernel? _matmulNvfp4;
    private MatMulNvfp4GemmCoopmatKernel? _matmulNvfp4Coopmat;
    private MoeIndexedMatmulNvfp4F32Kernel? _moeIndexedNvfp4;
    private MoeGroupedMatmulLegacyQuantCoopmatKernel? _grpNvfp4;
    private MatMulQ4_0GemvF32Kernel? _matmulQ4_1;
    private MatMulQ4_0GemmF32Kernel? _matmulQ4_1Gemm;
    private MatMulQ4_0MmvqKernel? _matmulQ4_1Mmvq;
    private MatMulQ4_0GemmCoopmatKernel? _matmulQ4_1GemmCoopmat;
    // Q4_1 prefill on Q8_1 activations (#1235, llama.cpp's and the CPU's #1159 contract): int8 coopmat where the device has it, else dp4a.
    private MatMulMmqCm1Kernel? _matmulQ4_1MmqCm1;
    private MatMulQ4_1MmqKernel? _matmulQ4_1Mmq;
    // Q4_0 prefill on Q8_1 activations (#1447): the same int8-coopmat / dp4a pair, d * d_x * dot(q - 8, x).
    private MatMulMmqCm1Kernel? _matmulQ4_0MmqCm1;
    // Q4_K prefill on Q8_1 activations with 128 x 128 int8-coopmat tiles (#2425 lever 3; opt-in).
    private MatMulMmqCm1Kernel? _matmulQ4KMmqCm1;
    private MatMulQ4_0MmqKernel? _matmulQ4_0Mmq;
    // Same for Q3_K (issue #598).
    private MatMulQ3KGemmCoopmatKernel? _matmulQ3KGemmCoopmat;
    // Same for IQ4_XS (issue #600).
    private MatMulIq4XsGemmCoopmatKernel? _matmulIq4XsGemmCoopmat;
    // Native dense IQ1_S / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S coopmat GEMMs (#1677): decode in the tile load, no F16 scratch (VX4).
    // Null off wave64 / coopmat devices or under DOTLLM_VULKAN_DISABLE_IQ_COOPMAT=1, in which case prefill falls back to _iqF16Prefill.
    private MatMulIqGemmCoopmatKernel? _matmulIq1SCoopmat, _matmulIq2XsCoopmat, _matmulIq2SCoopmat, _matmulIq3XxsCoopmat, _matmulIq3SCoopmat;

    /// <summary>The native coopmat prefill GEMM for <paramref name="qt"/> (#1677), or null when that format has none on this device.</summary>
    private MatMulIqGemmCoopmatKernel? NativeIqCoopmat(QuantType qt) => qt switch
    {
        QuantType.IQ1_S => _matmulIq1SCoopmat,
        QuantType.IQ2_XS => _matmulIq2XsCoopmat,
        QuantType.IQ2_S => _matmulIq2SCoopmat,
        QuantType.IQ3_XXS => _matmulIq3XxsCoopmat,
        QuantType.IQ3_S => _matmulIq3SCoopmat,
        _ => null,
    };

    /// <summary>Bytes of the IQ F16 prefill scratch allocated so far (#621); 0 when every IQ prefill ran natively (#1677). Read by tests.</summary>
    internal long F16PrefillScratchBytes => _iqF16Prefill?.ScratchBytes ?? 0;
    private readonly MatMulQ6KMmqKernel? _matmulQ6KMmq;
    // Small-row (2..4 rows: speculative verify / scheduler batched decode) multi-column GEMVs (#996). Weights read once for N activation rows,
    // per-column accumulation order == the 1-row coalesced GEMV, instead of the MMQ / tiled GEMM tuned for prefill. Null when the SPIR-V or the
    // device feature is missing; created in Create() after construction.
    private MatMulQuantGemvMultiKernel? _smallRowQ6K;
    private MatMulQuantGemvMultiKernel? _smallRowQ6KR2;
    private MatMulF32GemvMultiKernel? _smallRowF32;
    private MatMulQ8_0MmvqMultiKernel? _smallRowQ8;
    private VulkanSplitKvRowsAttentionKernel? _smallRowAttn;
    private readonly MatMulQ5KMmqKernel? _matmulQ5KMmq;
    private readonly MatMulIq4XsMmqKernel? _matmulIq4XsMmq;
    private readonly MatMulIq4NlMmqKernel? _matmulIq4NlMmq;
    private readonly MatMulQ2KMmqKernel? _matmulQ2KMmq;
    private readonly MatMulQ3KMmqKernel? _matmulQ3KMmq;
    // Grid-codebook IQ prefill MMQ (reuse the shared Iq2/Iq3/Iq1 codebook SSBOs).
    private readonly MatMulIq2XxsMmqKernel? _matmulIq2XxsMmq;

    // issue #139: env-gated prefill per-op-category profiler
    // (DOTLLM_VULKAN_PREFILL_PROFILE=1). Splits the single per-forward command
    // buffer at category boundaries (SubmitAndWait + re-Begin) so each bucket's
    // wall time ≈ its GPU time — the submits are synchronous, so a host
    // Stopwatch around a split measures the dispatches recorded since the last
    // split. Adds ~0.1 ms per split (≈ layers × 9 splits per prefill), which is
    // noise vs the multi-hundred-ms prefill it exists to break down. Zero cost
    // when the env var is unset (single bool check per Forward). Output goes to
    // stderr; set DOTLLM_VULKAN_PREFILL_PROFILE_OUT=<path> to also append to a
    // file (useful under test runners that swallow console output).
    private static readonly bool PrefillProfileEnabled =
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_PREFILL_PROFILE") is "1" or "gpu";

    // DOTLLM_VULKAN_PREFILL_PROFILE=gpu (#1161): GPU timestamps instead of submit splits, so buckets carry no host round trip and each
    // noted matmul dispatch gets its own time (the interval since the previous stamp is charged to the stamp's label).
    private static readonly bool PrefillProfileGpu =
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_PREFILL_PROFILE") == "gpu";
    private const int ProfGpuMaxQueries = 8192;
    private nint _profQueryPool;
    private List<string>? _profGpuLabels;
    private Dictionary<string, double>? _profMs;
    private Dictionary<string, int>? _profCounts;
    private Dictionary<string, int>? _profDispatches;
    private bool _profActive;
    private long _profLastTicks;
    private long _profStartTicks;

    private void ProfBegin(int seqLen)
    {
        _profActive = PrefillProfileEnabled && seqLen > 1;
        if (!_profActive) return;
        (_profMs ??= new()).Clear();
        (_profCounts ??= new()).Clear();
        (_profDispatches ??= new()).Clear();
        _profStartTicks = _profLastTicks = System.Diagnostics.Stopwatch.GetTimestamp();
        if (PrefillProfileGpu) ProfGpuBegin();
    }

    private void ProfGpuBegin()
    {
        if (_profQueryPool == 0)
        {
            var qci = new VkQueryPoolCreateInfo { sType = 11, queryType = 2, queryCount = ProfGpuMaxQueries };
            if (VulkanApi.vkCreateQueryPool(_device.Handle, qci, 0, out _profQueryPool) < 0) _profQueryPool = 0;
        }
        (_profGpuLabels ??= new()).Clear();
        if (_profQueryPool == 0) return;
        VulkanApi.vkCmdResetQueryPool(_submit.CommandBuffer, _profQueryPool, 0, ProfGpuMaxQueries);
        ProfGpuStamp("start");
    }

    private void ProfGpuStamp(string label)
    {
        if (_profQueryPool == 0 || _profGpuLabels!.Count >= ProfGpuMaxQueries) return;
        VulkanApi.vkCmdWriteTimestamp(_submit.CommandBuffer, VkPipelineStageFlags.BottomOfPipe, _profQueryPool, (uint)_profGpuLabels.Count);
        _profGpuLabels.Add(label);
    }

    /// <summary>Reads the forward's timestamps (the fence has been waited) and charges each interval to the later stamp's label.</summary>
    private unsafe void ProfGpuCollect()
    {
        int n = _profGpuLabels?.Count ?? 0;
        if (_profQueryPool == 0 || n < 2) return;
        var ts = new ulong[n];
        fixed (ulong* p = ts)
        {
            if (VulkanApi.vkGetQueryPoolResults(_device.Handle, _profQueryPool, 0, (uint)n, (nuint)(n * sizeof(ulong)), (nint)p, sizeof(ulong),
                    flags: 0x1 | 0x2) < 0)
                return;
        }
        double toMs = _device.TimestampPeriodNs / 1_000_000.0;
        _profMs!.Clear();
        _profCounts!.Clear();
        for (int i = 1; i < n; i++)
        {
            string key = _profGpuLabels![i];
            _profMs.TryGetValue(key, out double acc);
            _profMs[key] = acc + (ts[i] - ts[i - 1]) * toMs;
            _profCounts.TryGetValue(key, out int c);
            _profCounts[key] = c + 1;
        }
    }

    /// <summary>
    /// Profiling split point: submits + waits everything recorded since the last
    /// split, charges the elapsed wall time to <paramref name="category"/>, and
    /// re-opens the per-forward command buffer. No-op unless profiling is active.
    /// </summary>
    private void ProfSample(string category)
    {
        if (!_profActive) return;
        if (PrefillProfileGpu)
        {
            ProfGpuStamp(category);
            return;
        }
        _submit.SubmitAndWait();
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        double ms = (now - _profLastTicks) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        _profMs!.TryGetValue(category, out double acc);
        _profMs[category] = acc + ms;
        _profCounts!.TryGetValue(category, out int c);
        _profCounts[category] = c + 1;
        _submit.Begin();
        KernelSupport.HostToComputeBarrier(_submit.CommandBuffer);
        _profLastTicks = System.Diagnostics.Stopwatch.GetTimestamp();
    }

    /// <summary>Counts which matmul/attention kernel variant was dispatched (profiling only).</summary>
    private void ProfNote(string kernel, int m, int k, int n)
    {
        if (!_profActive) return;
        string key = $"{kernel} m={m} k={k} n={n}";
        if (PrefillProfileGpu) ProfGpuStamp("  " + key);
        _profDispatches!.TryGetValue(key, out int c);
        _profDispatches[key] = c + 1;
    }

    private void ProfEnd(int seqLen)
    {
        if (!_profActive) return;
        _profActive = false;
        if (PrefillProfileGpu) ProfGpuCollect();
        double total = PrefillProfileGpu ? _profMs!.Values.Sum() : (System.Diagnostics.Stopwatch.GetTimestamp() - _profStartTicks)
            * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        var sb = new System.Text.StringBuilder();
        sb.AppendLine($"[prefill-profile] seqLen={seqLen} layers={Config.NumLayers} total_ms={total:F1}");
        foreach (var kv in _profMs!.OrderByDescending(kv => kv.Value))
            sb.AppendLine($"[prefill-profile]   {kv.Key,-16} {kv.Value,9:F1} ms  ({kv.Value / total * 100.0,5:F1} %)  splits={_profCounts![kv.Key]}");
        foreach (var kv in _profDispatches!.OrderByDescending(kv => kv.Value))
            sb.AppendLine($"[prefill-profile]   dispatch {kv.Key} x{kv.Value}");
        string text = sb.ToString();
        Console.Error.Write(text);
        if (Environment.GetEnvironmentVariable("DOTLLM_VULKAN_PREFILL_PROFILE_OUT") is { Length: > 0 } path)
        {
            try { File.AppendAllText(path, text); } catch { /* diagnostics only */ }
        }
    }
    // issue #143: env-gated decode overhead profiler
    // (DOTLLM_VULKAN_DECODE_PROFILE=1). Unlike the prefill profiler above it
    // never splits the submit — it measures the three host-visible phases of
    // each seqLen==1 Forward (record, submit+fence-wait, logits download)
    // with four Stopwatch reads, plus the inter-forward host gap and a
    // census of recorded commands (dispatches / barriers / copies /
    // descriptor churn) from ProfileCounters. Prints an aggregate to stderr
    // every DecodeProfileReportEvery tokens. Zero cost when the env var is
    // unset (single bool check per Forward).
    // Decode record/execute overlap: the layer index at which the forward's
    // command stream is split-submitted (no fence) so GPU execution overlaps
    // the host recording of the remaining layers. Small values start the GPU
    // sooner but the split chunk must carry enough GPU work to outlast the
    // recording of the rest (~8 µs/layer to record vs ~50 µs/layer to execute
    // on SmolLM-135M, so the no-bubble condition is L ≳ 4). Swept on
    // SmolLM-135M @d512: L=1: 510, L=2: 524, L=4: 523-526, L=6: 538,
    // L=8: 543 (best), L=12: 534, L=15: 509 tok/s median. 0 disables.
    // Override via DOTLLM_VULKAN_DECODE_SPLIT_LAYER.
    private static readonly int DecodeSplitLayer = ReadDecodeSplitLayer();

    private static int ReadDecodeSplitLayer()
    {
        // Default 8 (see sweep above). Was briefly 0 during #148: intermittent
        // DEVICE_LOSTs turned out to be cumulative gfx1151 driver-state
        // degradation after heavy load/dispose churn (24/24 clean across the
        // split×barrier matrix once the driver state cleared — 2026-07-17),
        // NOT the fenceless chunked submit. If spells recur after heavy churn,
        // set DOTLLM_VULKAN_DECODE_SPLIT_LAYER=0 while diagnosing, and see #148.
        string? v = Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DECODE_SPLIT_LAYER");
        return v is null ? 8 : int.TryParse(v, out int n) && n >= 0 ? n : 8;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Issue #1723: the engine splits a long prompt here so progress moves and cancellation is observed between chunks.
    /// Diffusion (non-causal) models are one bidirectional pass and cannot be tiled: 0.
    /// </remarks>
    public int PreferredPrefillChunkTokens
    {
        get
        {
            if (Config.DiffusionConfig is not null) return 0;
            int chunk = _prefillChunkTokens ??= VulkanPrefillChunk.Resolve(_device);
            int hard = MaxPrefillForwardTokens;   // in-place TurboQuant KV bounds a forward (#1892)
            return hard > 0 ? (chunk > 0 ? Math.Min(chunk, hard) : hard) : chunk;
        }
    }
    private int? _prefillChunkTokens;

    // Prefill host-synced submit splitting (#1760). 0 (default) = the whole prefill forward is ONE command buffer.
    // N > 0 = every N layers (seqLen > 1, autoregressive forwards) the recorded work is submitted and fence-waited,
    // then recording continues on a fresh command buffer. Same ordering semantics as the per-stage splits of
    // DOTLLM_VULKAN_PREFILL_PROFILE=1, with N x fewer syncs. Diagnostic/workaround for NVIDIA (RTX 3060) device loss on
    // dense models whose monolithic prefill submit faults (TwIL-8B / Llama-3.2-3B, #1760).
    private static readonly int PrefillSplitLayers =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VULKAN_PREFILL_SPLIT_LAYERS"), out int psl) && psl > 0 ? psl : 0;

    // ── Hazard-scoped barriers (issue #144) ────────────────────────────
    // Legacy behaviour emitted a full-pipeline barrier after essentially
    // every dispatch (~573/token on SmolLM decode), serialising the GPU so
    // wall time = sum of op times. The hazard tracker replaces that with
    // per-buffer RAW/WAR/WAW tracking: dispatches declare their read/write
    // sets (reflected from shader SPIR-V via DescriptorSetCache) and a
    // single batched barrier is emitted only on a real conflict, letting
    // independent ops (Q/K/V, gate/up, per-expert matmuls) overlap — the
    // llama.cpp ggml-vulkan model. Kill-switch restores blanket barriers.
    // DEFAULT = legacy (blanket) barriers. Hazard tracking measured perf-NEUTRAL on
    // gfx1151 (#144 ledger) and hazard mode intermittently DEVICE_LOSTs — so hazard
    // mode is opt-IN via DOTLLM_VULKAN_HAZARD_BARRIERS=1 until root-caused.
    // DOTLLM_VULKAN_LEGACY_BARRIERS=1 still forces legacy explicitly (wins over both).
    //
    // Issue #148 status (2026-08-07 re-investigation): the DEVICE_LOST is REAL and
    // reproduces on a second, unrelated GPU/driver (NVIDIA RTX 3060, not just the
    // original gfx1151 report) — `dotllm bench <SmolLM Q8_0 gguf> -d vulkan -p 512
    // -n 128 -r 3` with DOTLLM_VULKAN_HAZARD_BARRIERS=1, ~25-35% of runs, 0/10+ under
    // legacy barriers in the same session. NOT purely environmental/driver flake.
    // BUT the issue's original hypothesis (a #144 x #145 RmsNormQuantizeQ8_1Fused
    // interaction) did NOT hold up: disabling DOTLLM_VULKAN_DISABLE_FUSED_RMSNORM_QUANT=1
    // alone, or DOTLLM_VULKAN_MMVQ_NO_SHARE=1 alone (which also disables #145's fused
    // path), or DOTLLM_VULKAN_DISABLE_FUSED_RMSNORM_MATMUL=1 alone (the older,
    // pre-#145 RmsNormMatmulQ8_0Fused kernel), or forcing split-KV attention off
    // (DOTLLM_VULKAN_SPLIT_TARGET_WG=1) alone, each STILL reproduced the crash at
    // least once. DOTLLM_VULKAN_HAZARD_VALIDATE=1 (forces a barrier at every tracked
    // guard) ALSO still crashed — ruling out "the elision heuristic fires too late"
    // as the mechanism; something writes a buffer without ever routing through
    // DescriptorSetCache.GetOrCreate/OnTransfer, so no amount of forced barriering at
    // the *tracked* guards helps. Manual review of RmsNormQuantizeQ8_1FusedKernel,
    // RecordNormedSharedInputMmvqGroup (whose two KernelSupport.ComputeToComputeBarrier
    // calls are unconditional, NOT gated on ActiveHazards — real but redundant/
    // over-sync, not a candidate for the under-sync bug), RopeKvWriteF32Kernel, and
    // VulkanSplitKvAttentionKernel's split/merge passes found their SPIR-V-reflected
    // read/write declarations correctly wired. Combining ALL four opt-outs above got
    // 5/5 clean runs (vs the ~25-35% baseline), suggesting the true defect lives in
    // MMVQ group-sharing (#46/#139/#150) and/or RmsNormMatmulQ8_0Fused and/or
    // split-KV attention rather than #145 specifically — NOT confirmed to a specific
    // line. Root cause still open; do not flip the default without re-running this
    // matrix and narrowing further.
    private static readonly bool LegacyBarriersEnabled =
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_LEGACY_BARRIERS") == "1" ||
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_HAZARD_BARRIERS") != "1";
    // Debug aid: keep the tracker armed but force a barrier at every guard —
    // legacy-equivalent ordering through the tracked code path.
    private static readonly bool HazardValidateEnabled =
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_HAZARD_VALIDATE") == "1";
    // Null when the kill-switch is set; armed per-forward via _device.ActiveHazards.
    private readonly VulkanHazardTracker? _hazards =
        LegacyBarriersEnabled ? null : new VulkanHazardTracker(HazardValidateEnabled);

    /// <summary>
    /// Legacy COMPUTE→COMPUTE blanket barrier — suppressed while the hazard
    /// tracker is armed (the tracker emits the minimal batched barrier at the
    /// consuming dispatch instead). Unconditional on every untracked path
    /// (batched forward, diagnostics, kill-switch) — bit-identical legacy
    /// behaviour there.
    /// </summary>
    private void BarrierComputeToCompute(nint cmdBuf)
    {
        if (_device.ActiveHazards is null)
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
    }

    /// <summary>Legacy TRANSFER→COMPUTE blanket barrier — see <see cref="BarrierComputeToCompute"/>.</summary>
    private void BarrierTransferToCompute(nint cmdBuf)
    {
        if (_device.ActiveHazards is null)
            KernelSupport.TransferToComputeBarrier(cmdBuf);
    }

    /// <summary>Legacy COMPUTE→TRANSFER blanket barrier — see <see cref="BarrierComputeToCompute"/>.</summary>
    private void BarrierComputeToTransfer(nint cmdBuf)
    {
        if (_device.ActiveHazards is null)
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
    }

    private static readonly bool DecodeProfileEnabled =
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DECODE_PROFILE") == "1";
    // DOTLLM_VULKAN_DECODE_PROFILE_GPU=1 additionally writes a BOTTOM_OF_PIPE
    // timestamp at every op-category boundary (~300 queries/token on a
    // 30-layer model) and reports per-category GPU time. Since every
    // dispatch is barrier-serialised, consecutive-timestamp deltas ARE the
    // category GPU cost (execution + barrier drain). Adds measurable
    // overhead (~0.2 ms/token) — use for attribution, not headline numbers.
    private static readonly bool DecodeProfileGpuEnabled =
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DECODE_PROFILE_GPU") == "1";
    private const int DecodeProfileReportEvery = 64;
    private const int DpMaxQueries = 2048;
    private nint _dpQueryPool;
    private bool _dpQueryPoolFailed;
    private int _dpQueryCount;
    private byte[]? _dpQueryCats;
    private ulong[]? _dpTsScratch;
    private double[]? _dpGpuMsByCat;
    private double _dpGpuTotalMs;
    private float _dpTsPeriodNs;
    private static readonly string[] DpCatNames =
    {
        "start", "embed", "qkv_proj", "rope", "kv_update", "attention",
        "o_proj", "norm_resid", "ffn_gate_up", "ffn_act", "ffn_down", "lm_head",
        "attn_split", "moe_route", "moe_experts",
        "mla_proj", "mla_prep", "mla_attn", "mla_vup", "mla_o",
    };
    private const byte DpCatStart = 0, DpCatEmbed = 1, DpCatQkv = 2, DpCatRope = 3,
        DpCatKv = 4, DpCatAttn = 5, DpCatO = 6, DpCatResid = 7, DpCatGateUp = 8,
        DpCatAct = 9, DpCatDown = 10, DpCatLmHead = 11, DpCatAttnSplit = 12, DpCatMoeRoute = 13, DpCatMoeExperts = 14,
        DpCatMlaProj = 15, DpCatMlaPrep = 16, DpCatMlaAttn = 17, DpCatMlaVup = 18, DpCatMlaO = 19;

    // Cached delegate for the split-KV kernel's inter-pass profiler hook — when
    // the GPU decode profiler is active this splits the "attention" category
    // into split-pass ("attn_split") and merge-pass (remaining "attention")
    // time. Allocated once; passed as null when profiling is off.
    private Action<nint>? _dpAttnSplitStampCached;
    private Action<nint>? DpAttnSplitStamp
    {
        get
        {
            if (!_dpActive || !DecodeProfileGpuEnabled || _dpQueryPool == 0) return null;
            return _dpAttnSplitStampCached ??= cb => DpStamp(cb, DpCatAttnSplit);
        }
    }

    /// <summary>
    /// Records the per-forward timestamp-pool reset + the "start" stamp. Call
    /// immediately after <c>_submit.Begin()</c>. No-op unless the GPU decode
    /// profiler is active for this forward.
    /// </summary>
    private void DpBeginRecord(nint cmdBuf)
    {
        if (!_dpActive || !DecodeProfileGpuEnabled || _dpQueryPoolFailed) return;
        if (_dpQueryPool == 0)
        {
            _dpTsPeriodNs = _device.TimestampPeriodNs;
            if (_dpTsPeriodNs <= 0f)
            {
                _dpQueryPoolFailed = true;
                return;
            }
            var qci = new VkQueryPoolCreateInfo
            {
                sType = 11, // VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO
                queryType = 2, // VK_QUERY_TYPE_TIMESTAMP
                queryCount = DpMaxQueries,
            };
            if (VulkanApi.vkCreateQueryPool(_device.Handle, qci, 0, out _dpQueryPool) < 0
                || _dpQueryPool == 0)
            {
                _dpQueryPoolFailed = true;
                return;
            }
            _dpQueryCats = new byte[DpMaxQueries];
            _dpTsScratch = new ulong[DpMaxQueries];
            _dpGpuMsByCat = new double[DpCatNames.Length];
            Console.Error.WriteLine($"[decode-profile] timestampPeriod={_dpTsPeriodNs} ns/tick");
        }
        VulkanApi.vkCmdResetQueryPool(cmdBuf, _dpQueryPool, 0, DpMaxQueries);
        _dpQueryCount = 0;
        DpStamp(cmdBuf, DpCatStart);
    }

    /// <summary>Writes one category-boundary timestamp (GPU decode profiler only).</summary>
    private void DpStamp(nint cmdBuf, byte cat)
    {
        if (!_dpActive || _dpQueryPool == 0 || !DecodeProfileGpuEnabled) return;
        if (_dpQueryCount >= DpMaxQueries) return;
        _dpQueryCats![_dpQueryCount] = cat;
        VulkanApi.vkCmdWriteTimestamp(cmdBuf, VkPipelineStageFlags.BottomOfPipe,
            _dpQueryPool, (uint)_dpQueryCount++);
    }

    private unsafe void DpCollectGpu()
    {
        if (!_dpActive || _dpQueryPool == 0 || _dpQueryCount < 2) return;
        fixed (ulong* p = _dpTsScratch)
        {
            // 64-bit results; fence already waited so WAIT returns immediately.
            if (VulkanApi.vkGetQueryPoolResults(_device.Handle, _dpQueryPool, 0,
                    (uint)_dpQueryCount, (nuint)(_dpQueryCount * sizeof(ulong)),
                    (nint)p, sizeof(ulong), flags: 0x1 | 0x2) < 0)
                return;
        }
        double toMs = _dpTsPeriodNs / 1_000_000.0;
        for (int i = 1; i < _dpQueryCount; i++)
        {
            double ms = (_dpTsScratch![i] - _dpTsScratch[i - 1]) * toMs;
            _dpGpuMsByCat![_dpQueryCats![i]] += ms;
        }
        _dpGpuTotalMs += (_dpTsScratch![_dpQueryCount - 1] - _dpTsScratch[0]) * toMs;
    }
    private bool _dpActive;
    private int _dpTokens;
    private double _dpRecordMs, _dpWaitMs, _dpDownloadMs, _dpGapMs;
    private double _dpForwardMinMs = double.MaxValue, _dpForwardMaxMs;
    private long _dpT0, _dpT1, _dpT2;
    private long _dpLastEndTicks;
    private long _dpDispatch0, _dpBarrier0, _dpCopy0, _dpDescW0, _dpDescA0;
    private int _dpGc0, _dpGc1, _dpGc2;

    private void DpBegin(int seqLen)
    {
        _dpActive = DecodeProfileEnabled && seqLen == 1;
        if (!_dpActive) return;
        _dpT0 = System.Diagnostics.Stopwatch.GetTimestamp();
        if (_dpTokens == 0)
        {
            _dpDispatch0 = Interop.ProfileCounters.Dispatches;
            _dpBarrier0 = Interop.ProfileCounters.Barriers;
            _dpCopy0 = Interop.ProfileCounters.Copies;
            _dpDescW0 = Interop.ProfileCounters.DescriptorWrites;
            _dpDescA0 = Interop.ProfileCounters.DescriptorAllocs;
            _dpGc0 = GC.CollectionCount(0);
            _dpGc1 = GC.CollectionCount(1);
            _dpGc2 = GC.CollectionCount(2);
        }
        else if (_dpLastEndTicks != 0)
        {
            _dpGapMs += TicksToMs(_dpT0 - _dpLastEndTicks);
        }
    }

    private static double TicksToMs(long ticks)
        => ticks * 1000.0 / System.Diagnostics.Stopwatch.Frequency;

    private void DpPreSubmit()
    {
        if (!_dpActive) return;
        _dpT1 = System.Diagnostics.Stopwatch.GetTimestamp();
    }

    private void DpPostSubmit()
    {
        if (!_dpActive) return;
        DpCollectGpu();
        _dpT2 = System.Diagnostics.Stopwatch.GetTimestamp();
    }

    private void DpEnd()
    {
        if (!_dpActive) return;
        _dpActive = false;
        long t3 = System.Diagnostics.Stopwatch.GetTimestamp();
        _dpLastEndTicks = t3;
        _dpRecordMs += TicksToMs(_dpT1 - _dpT0);
        _dpWaitMs += TicksToMs(_dpT2 - _dpT1);
        _dpDownloadMs += TicksToMs(t3 - _dpT2);
        double fwd = TicksToMs(t3 - _dpT0);
        if (fwd < _dpForwardMinMs) _dpForwardMinMs = fwd;
        if (fwd > _dpForwardMaxMs) _dpForwardMaxMs = fwd;
        if (++_dpTokens < DecodeProfileReportEvery) return;

        double n = _dpTokens;
        long disp = Interop.ProfileCounters.Dispatches - _dpDispatch0;
        long barr = Interop.ProfileCounters.Barriers - _dpBarrier0;
        long copy = Interop.ProfileCounters.Copies - _dpCopy0;
        long descW = Interop.ProfileCounters.DescriptorWrites - _dpDescW0;
        long descA = Interop.ProfileCounters.DescriptorAllocs - _dpDescA0;
        Console.Error.WriteLine(
            $"[decode-profile] tokens={_dpTokens} " +
            $"fwd_avg={(_dpRecordMs + _dpWaitMs + _dpDownloadMs) / n:F3}ms " +
            $"(min={_dpForwardMinMs:F3} max={_dpForwardMaxMs:F3}) | " +
            $"record={_dpRecordMs / n:F3} wait={_dpWaitMs / n:F3} " +
            $"download={_dpDownloadMs / n:F3} gap={_dpGapMs / (n - 1):F3} ms/tok | " +
            $"dispatches={disp / n:F1} barriers={barr / n:F1} copies={copy / n:F1} " +
            $"descWrites={descW / n:F1} descAllocs={descA / n:F1} /tok | " +
            $"GC {GC.CollectionCount(0) - _dpGc0}/{GC.CollectionCount(1) - _dpGc1}/{GC.CollectionCount(2) - _dpGc2}");
        if (_dpGpuMsByCat is not null && _dpGpuTotalMs > 0)
        {
            var gsb = new System.Text.StringBuilder();
            gsb.Append($"[decode-profile]   gpu_total={_dpGpuTotalMs / n:F3} ms/tok |");
            for (int c = 0; c < DpCatNames.Length; c++)
            {
                if (_dpGpuMsByCat[c] <= 0) continue;
                gsb.Append($" {DpCatNames[c]}={_dpGpuMsByCat[c] / n:F3}");
            }
            Console.Error.WriteLine(gsb.ToString());
            Array.Clear(_dpGpuMsByCat);
            _dpGpuTotalMs = 0;
        }
        _dpTokens = 0;
        _dpRecordMs = _dpWaitMs = _dpDownloadMs = _dpGapMs = 0;
        _dpForwardMinMs = double.MaxValue;
        _dpForwardMaxMs = 0;
        _dpLastEndTicks = 0;
    }

    private readonly RmsNormF32Kernel _rmsnorm;
    private readonly RopeF32Kernel _rope;
    // Fused RoPE + KV-cache-write (issue #380, Vulkan port of CudaTransformerModel's
    // FusedRopeAndUpdateDevice). Null when rope_kv_write_f32.spv is missing (older SPV
    // dir) — the forward loop falls back to the unfused _rope + VulkanKvCache.RecordUpdate
    // pair. Only engaged for a plain VulkanKvCache destination with contiguous positions;
    // TurboQuant / MLA / non-contiguous batched writes always use the unfused path.
    private readonly RopeKvWriteF32Kernel? _ropeKvWrite;
    private readonly AttentionF32Kernel _attention;
    // Per-query-row-position attention (#1531): the non-contiguous / mid-cache path (selective recompute). Null if the shader is absent.
    private AttentionQueryPositionsKernel? _attentionQPos;
    /// <summary>Count of attention layers that ran on the per-query-position kernel (#1531; test/diagnostic).</summary>
    public long AttentionQueryPositionsCount { get; private set; }
    // Tiled (GQA-grouped flash) twin of the above (#1540); the reference kernel above stays the oracle and the fallback.
    private VulkanFlashAttentionGqaKernel? _attentionQPosTiled;
    /// <summary>Count of attention layers that ran on the tiled per-query-position kernel (#1540; subset of <see cref="AttentionQueryPositionsCount"/>).</summary>
    public long AttentionQueryPositionsTiledCount { get; private set; }
    /// <summary>
    /// Whether the per-query-position attention (#1531) is loaded, so a caller can refuse a selective recompute before writing instead of
    /// finding out after the forward. When false, the ordinary kernels would mis-mask non-contiguous rows.
    /// </summary>
    public bool SupportsQueryPositionAttention => _attentionQPos is not null;
    /// <summary>Whether the tiled per-query-position kernel (#1540) is loaded (otherwise the one-workgroup-per-row reference runs).</summary>
    public bool SupportsTiledQueryPositionAttention => _attentionQPosTiled is not null;
    /// <summary>Whether the tiled kernel serves the per-query-position path when loaded (default true); false forces the reference kernel (A/B and oracle runs).</summary>
    public bool TiledQueryPositionAttentionEnabled { get; set; } = true;
    /// <summary>Environment variable: <c>ref</c> forces the reference per-query-position kernel (#1540 A/B and oracle).</summary>
    public const string QueryPositionsKernelEnvVar = "DOTLLM_VULKAN_ATTN_QPOS";
    // GQA-grouped tiled flash kernel as the ordinary causal prefill attention (#1548); the per-head flash_cm kernel stays the oracle/fallback.
    private VulkanFlashAttentionGqaKernel? _prefillGqaFlash;
    /// <summary>Count of attention layers that ran the ordinary prefill attention on the GQA-grouped tiled kernel (#1548; test/diagnostic).</summary>
    public long PrefillGqaFlashCount { get; private set; }
    /// <summary>Whether the GQA-grouped tiled kernel serves ordinary prefill attention when loaded (default true); false forces the per-head flash kernel (A/B and oracle runs).</summary>
    public bool PrefillGqaFlashEnabled { get; set; } = true;
    /// <summary>Whether the GQA-grouped prefill kernel (#1548) is loaded.</summary>
    public bool SupportsPrefillGqaFlash => _prefillGqaFlash is not null;
    /// <summary>Environment variable: <c>ref</c> keeps ordinary prefill on the per-head flash kernel (#1548 A/B and oracle).</summary>
    public const string PrefillGqaFlashEnvVar = "DOTLLM_VULKAN_ATTN_PREFILL";
    private VulkanQueryRelevanceProbe? _relevanceProbe;
    /// <summary>Attaches (or, with null, detaches) a query-relevance probe: while attached, every layer of a cached forward on a plain <see cref="VulkanKvCache"/> feeds it (#1531 step 4). Not thread-safe; one forward at a time.</summary>
    public void AttachQueryRelevanceProbe(VulkanQueryRelevanceProbe? probe) => _relevanceProbe = probe;
    /// <summary>Creates a query-relevance probe on this model's own device (buffers of another <see cref="VulkanDevice"/> cannot be bound).</summary>
    public VulkanQueryRelevanceProbe CreateQueryRelevanceProbe(string spvDir, VulkanKvStorage storage = VulkanKvStorage.F32) => VulkanQueryRelevanceProbe.Create(_device, spvDir, storage);
    /// <summary>
    /// Flash-Attention F32 kernel for the GQA prefill path (seqQ &gt; 1). Null
    /// when the SPV is missing (older builds), when the env-var opt-out is
    /// set, or when the model's head_dim exceeds the shader's MAX_HEAD_DIM.
    /// When null, every dispatch falls through to <see cref="_attention"/>.
    /// </summary>
    private readonly VulkanFlashAttentionF32Kernel? _flashAttention;
    private readonly VulkanFlashAttentionCoopmatKernel? _flashAttentionCoopmat;
    /// <summary>
    /// Split-KV (Flash-Decoding) attention kernel for the decode path
    /// (seqQ == 1). Null when the SPVs are missing (older builds) or the
    /// env-var opt-out is set. Even when present it is used only for shapes that
    /// actually split (<see cref="VulkanSplitKvAttentionKernel.WouldSplit"/>).
    /// <b>That is not a "long context only" condition</b>: with the shipping
    /// defaults it is true from <c>seqKv &gt;= 17</c> for any model with
    /// <c>numHeads &lt;= 128</c> — see <see cref="DisableSplitDecodeEnvVar"/> for
    /// the threshold derivation and the evidence behind shipping it on by default.
    /// Only <c>seqKv &lt;= 16</c> (and <c>numHeads &gt; 128</c>) falls through to
    /// <see cref="_attention"/> bit-identically.
    /// </summary>
    private readonly VulkanSplitKvAttentionKernel? _splitKvAttention;
    private readonly SwiGluF32Kernel _swiglu;
    // GeGLU (tanh-approximate GELU) FFN activation — created only when the
    // model's ActivationFunction is GELUTanh (Gemma 2 / Gemma 3). Null on
    // every SwiGLU architecture so the standard path is byte-identical.
    private readonly GeGluTanhF32Kernel? _geglu;
    // Gated squared-ReLU (relu(gate)²·up) FFN activation — created only when the
    // model's ActivationFunction is ReluSquared (BitNet b1.58). Null on every
    // SwiGLU/GeGLU architecture so the standard path is byte-identical.
    private readonly ReLU2GluF32Kernel? _relu2glu;
    // In-place scalar multiply for the Gemma sqrt(hidden) embedding scale —
    // created only when Config.EmbeddingScale is set. Null otherwise. Also
    // reused for the Gemma-4 per-layer output scale (layer_output_scale).
    private readonly ScaleInplaceF32Kernel? _embedScale;
    // Granite residual multiplier (sublayer output scaled before the residual add; 1 = none) and logit divisor (1 = none).
    private readonly bool _postNormOnly;   // OLMo 2: no pre-attention / pre-FFN norm
    private readonly float _residualScale;
    private readonly float _logitScale;
    // Muse Glimmer (#2410): gated attention output, unscaled embedding RMS-norm, post-norm eps 1e-8, logit multiplier before the soft-cap.
    private readonly bool _museGlimmer;
    private readonly float _logitMultiplier = 1.0f;
    private readonly float _postNormEps;
    private SigmoidGateMulF32Kernel? _attnGateMul;
    // Device-resident Q8_0 token-embedding gather (issue #352). Non-null only when
    // VulkanWeights kept the embedding table in its raw Q8_0 layout instead of
    // widening it to F32; null => the legacy vkCmdCopyBuffer F32 row gather.
    private readonly EmbedGatherF32Kernel? _embedGatherQ8;   // packed-table gather (Q8_0 #352; Q4_K/Q6_K/Q5_0/... #2410): the table is never widened
    // Unit-gamma (all-ones) [maxHeadDim] vector for Gemma-4's weight-less V-norm
    // (per-kv-head RMSNorm with no scale). Lazily allocated on first use.
    private VulkanDevice.Buffer? _gemma4OnesVec;
    // ── Gemma-4 dense-PLE (E2B/E4B) state, issue #734 ──
    // Host-built per-layer inputs, layer-major [numLayers, seqLen, pleDim], re-uploaded every forward.
    private VulkanDevice.Buffer? _pleInputs;
    // #916 GPU PLE input pipeline (Gemma-4 E2B/E4B): F32 per_layer_model_proj + norm weight (model lifetime) and the
    // per-forward identity/projection scratch (grown on demand, before recording starts).
    private DotLLM.Vulkan.Kernels.Gemma4PleCombineF32Kernel? _g4PleCombine;
    private VulkanDevice.Buffer? _g4PleProjW, _g4PleNormW, _g4PleIdent, _g4PleProj;

    /// <summary>True when the Gemma-4 PLE per-layer inputs are built on the GPU (#916); false = legacy host path (<c>DOTLLM_VK_GEMMA4_PLE_GPU=0</c>) or no PLE.</summary>
    public bool Gemma4PleOnGpu => _g4PleCombine is not null;

    /// <summary>Test hook: the device-resident PLE per-layer inputs (layer-major) of the last forward, first elems floats.</summary>
    internal float[] DownloadPleInputsForTest(int elems)
    {
        var r = new float[elems];
        _device.Download(_pleInputs ?? throw new InvalidOperationException("No PLE inputs resident."), r);
        return r;
    }
    // Cacheless shared-KV donor stash: slot 0 = sliding donor, slot 1 = full-attention donor.
    private readonly VulkanDevice.Buffer?[] _g4StashK = new VulkanDevice.Buffer?[2];
    private readonly VulkanDevice.Buffer?[] _g4StashV = new VulkanDevice.Buffer?[2];
    private long _g4StashCapacityBytes;
    // Number of leading rotated PAIRS on full-attention layers when the checkpoint carries proportional-rope
    // factors (rope_freqs.weight); 0 = no factors. See Gemma4PerLayerInputs.ResolveProportionalRopePairs.
    private int _proportionalRopePairs;

    // Dense rope_freqs.weight factors and/or Mistral-3 attention temperature (#743). When non-null the dense
    // forward paths use _ropeInvFreq (per-pair inverse-frequency table, factors folded in) instead of the
    // theta-driven _rope, and the fused rope+KV-write shortcut is bypassed (it only knows theta).
    private RopeInvFreqF32Kernel? _ropeInvFreq;
    private VulkanDevice.Buffer? _ropeInvFreqBuf;
    // Gemma-3 dual RoPE (local theta / global theta + linear scale): inverse-frequency table for the
    // FULL-attention (global) layers; _ropeInvFreqBuf then holds the LOCAL table. Null for every other model.
    private VulkanDevice.Buffer? _globalRopeInvFreqBuf;
    private float _attnTempScale;
    private int _attnTempFloor;
    private readonly AddKernel _add;
    // Per-feature bias add. Replaces the host-mapped fallback that used to
    // split the forward into multiple submits whenever Phi-3 / Qwen3 /
    // DeepSeek-V2 layers carried biases — now the whole forward stays in
    // one submit regardless of bias presence.
    private readonly BiasAddF32Kernel _biasAdd;
    // MLA (DeepSeek-V2/V3) — null when the model carries no MLA layer.
    // The post-projection attention loop (per-head SDPA with Q_nope/Q_pe
    // split + MQA-shared K_pe), the decoupled-rope rotation on Q_pe + K_pe,
    // and the per-head split of kv_b_proj's fused output into K_nope/V.
    private readonly AttentionMlaF32Kernel? _mlaAttention;
    private readonly RopeMlaF32Kernel? _mlaRope;
    private readonly MlaKvSplitF32Kernel? _mlaKvSplit;
    // MLA softmax scale = (YaRN mscale²) / sqrt(qk_head_dim). Folded once at
    // construction since the kernel takes scale as a push constant.
    private readonly float _mlaScale;
    private readonly int _mlaQkNopeHeadDim;
    private readonly int _mlaQkRopeHeadDim;
    private readonly int _mlaVHeadDim;
    private readonly int _mlaNumHeads;
    private readonly float _mlaRopeTheta;
    // Absorbed MLA (#913): attention over the compressed latent cache with packed projections. Decided once per model
    // (VulkanWeights.UseAbsorbedMla); when false the pre-#913 expanded path above runs unchanged.
    private bool _mlaAbsorbed;
    private MlaKvPrepKernel? _mlaKvPrep;
    private MlaHeadGemmQ8Kernel? _mlaHeadGemm;
    private MlaLoraHeadKernel? _mlaLoraHeadBo, _mlaLoraHeadBx;   // BF16-intermediate variants of the absorbed kv_b stages (#2158); null without storageBuffer16BitAccess
    private MlaLoraHeadKernel? _mlaLoraHead;   // #2158: strided per-head LoRA GEMV (kv_a split halves, absorbed kv_b); null when the SPIR-V is absent
    private MlaAbsorbedAttentionKernel? _mlaAbsAttn;
    /// <summary>True when this model runs MLA in the absorbed latent form (#913).</summary>
    internal bool MlaAbsorbed => _mlaAbsorbed;

    /// <summary>Layers whose shared-expert gate projection stays in a packed (non-F32) device format (#949).</summary>
    internal int SharedExpertPackedLayerCount => _weights.Layers.Count(l => l.Moe is { NumSharedExperts: > 0 } m && m.SharedW1DeviceQuantType != QuantizationType.F32);

    /// <summary>Device bytes uploaded for weights (as accounted by the loader).</summary>
    internal long WeightBytes => _weights.AllocatedBytes;

    /// <summary>
    /// Test hook (#1171): the device storage type of every attention / FFN projection, routed bank and shared-expert projection, so a parity
    /// test can prove packed weights stayed packed (CLAUDE.md rule 2) instead of inferring it from logits.
    /// </summary>
    internal IEnumerable<(int Layer, string Tensor, QuantizationType DeviceQt)> DeviceQuantTypesForTest()
    {
        for (int l = 0; l < _weights.Layers.Length; l++)
        {
            var lw = _weights.Layers[l];
            yield return (l, "q", lw.QDeviceQuantType);
            yield return (l, "k", lw.KDeviceQuantType);
            yield return (l, "v", lw.VDeviceQuantType);
            yield return (l, "o", lw.ODeviceQuantType);
            if (lw.Moe is { } m)
            {
                yield return (l, "gate_exps", m.W1DeviceQuantType);
                yield return (l, "down_exps", m.W2DeviceQuantType);
                yield return (l, "up_exps", m.W3DeviceQuantType);
                if (m.NumSharedExperts > 0)
                {
                    yield return (l, "gate_shexp", m.SharedW1DeviceQuantType);
                    yield return (l, "down_shexp", m.SharedW2DeviceQuantType);
                    yield return (l, "up_shexp", m.SharedW3DeviceQuantType);
                }
            }
            else
            {
                yield return (l, "ffn_gate", lw.GateDeviceQuantType);
                yield return (l, "ffn_up", lw.UpDeviceQuantType);
                yield return (l, "ffn_down", lw.DownDeviceQuantType);
            }
        }
    }
    // MoE (Mixtral / Qwen-MoE) — null when the model carries no MoE layer.
    private readonly MoeTopKSoftmaxF32Kernel? _moeTopkSoftmax;
    // DeepSeek-V3 / GLM-4.7-Flash sigmoid + selection-bias router (#742). Null unless config.Moe.SigmoidGating.
    private MoeTopKSigmoidBiasF32Kernel? _moeTopkSigmoid;
    private readonly MoeIndexedMatmulF32Kernel? _moeIndexedMatmul;
    /// <summary>F16-bank indexed matmul (#2143): the arm F16 routed banks take while their experts carry LoRA (the grouped coopmat arm cannot take the indexed delta). Null when the SPIR-V is absent.</summary>
    private MoeIndexedMatmulF32Kernel? _moeIndexedMatmulF16;
    /// <summary>
    /// Q4_0 / Q4_1 routed-bank scalar indexed matmuls (#2143), reading the packed blocks in place: the arm those banks take when the indexed MMVQ
    /// kernel is unavailable or switched off (before them such a bank had no non-MMVQ path at all, adapter or not). Null when the SPIR-V is absent.
    /// </summary>
    private MoeIndexedMatmulQ8_0F32Kernel? _moeIndexedMatmulQ4_0, _moeIndexedMatmulQ4_1;
    private readonly MoeIndexedMatmulQ8_0F32Kernel? _moeIndexedMatmulQ8;
    // Gemma-4 quantized experts: Q4_K (fused gate_up → split W1/W3) and Q5_1
    // (down, with the per-expert ffn_down_exps.scale folded in-shader). Keep the
    // real 26B's experts quantized on device. Null when the model has no gemma4
    // quantized-MoE layer.
    private readonly MoeIndexedMatmulQ4_KF32Kernel? _moeIndexedMatmulQ4K;
    // Generic (non-Gemma4) routed-MoE K-quant raw-view path (#191): siblings of
    // _moeIndexedMatmulQ4K covering Q5_K/Q6_K routed banks (e.g. DeepSeek-family
    // "UD" mixed-quant GGUFs whose down-projection quantizes differently from
    // gate/up). Created whenever the model has MoE layers, not gated on
    // Gemma4DualFfn — mirrors VulkanQwen3MoeHybridKernels' unconditional creation.
    private readonly MoeIndexedMatmulQ5_KF32Kernel? _moeIndexedMatmulQ5K;
    private readonly MoeIndexedMatmulQ6_KF32Kernel? _moeIndexedMatmulQ6K;
    private readonly MoeIndexedMatmulQ5_1F32Kernel? _moeIndexedMatmulQ5_1;
    // Indexed MMVQ (dp4a) decode variants of the quantized expert matmuls
    // (issue #137). Used on the S==1 decode path when the expanded MoE
    // activations have been Q8_1-quantized (quantize_q8_1_rows into the
    // MoeQ8_1Xq/Xds scratch): coalesced subgroup-per-cell reads replace the
    // scalar per-thread byte streams, matching the dense mmvq bandwidth.
    // Null without device integer-dot support / SPVs / gemma4 MoE, or when
    // DOTLLM_VULKAN_DISABLE_MOE_MMVQ=1 — the scalar kernels then serve decode.
    private readonly MoeIndexedMatmulQ4KMmvqKernel? _moeIndexedMatmulQ4KMmvq;
    private readonly MoeIndexedMatmulQ5_1MmvqKernel? _moeIndexedMatmulQ5_1Mmvq;
    private readonly MoeIndexedMatmulQ8_0MmvqKernel? _moeIndexedMatmulQ8Mmvq;
    // Tiled (shared-memory) variant of the indexed matmul. Wins on prefill at
    // large N (seqLen * topK ≥ 32) by amortising the x-row load across a
    // TILE_M-wide output tile; the scalar variant remains for decode (small N)
    // where the GEMV-style scalar dispatch wins.
    private readonly MoeIndexedMatmulTiledF32Kernel? _moeIndexedMatmulTiled;
    private readonly MoeIndexedLoraDeltaW16Kernel? _moeIndexedLoraDelta;
    private readonly MoeExpertOffsetsKernel? _moeExpertOffsets;
    private readonly MoeExpandGroupByExpertF32Kernel? _moeExpandGroupByExpert;
    private readonly MoeGroupedMatmulF16CoopmatKernel? _moeGroupedMatmulF16Coopmat;
    private readonly MoeUngroupScatterF32Kernel? _moeUngroupScatter;
    private readonly MoeWeightedScatterF32Kernel? _moeWeightedScatter;
    private readonly MoeBroadcastF32Kernel? _moeBroadcast;
    // Gemma-4 grouped-by-expert coopmat prefill path (#773): Q4_K gate/up + Q5_1/Q8_0 down GEMMs and the indirect tile-list builder.
    // All null unless the device is wave64 + coopmat and every SPIR-V is present (then the indexed kernels above run as before).
    private MoeGroupedMatmulKQuantCoopmatKernel? _gemma4GroupedQ4K;
    private MoeGroupedMatmulLegacyQuantCoopmatKernel? _gemma4GroupedQ5_1;
    private MoeGroupedMatmulLegacyQuantCoopmatKernel? _gemma4GroupedQ8_0;
    private MoeBuildTileListKernel? _gemma4MoeBuildTileList;
    // Generic expert-grouped coopmat prefill (#789): K-quant (Q4_K/Q5_K/Q6_K), Q8_0 and MXFP4 routed banks in RecordMoeLayer. Null unless the
    // device is wave64 + coopmat, the SPIR-V is present and the model has a (non-Gemma-4) MoE.
    private MoeGroupedMatmulKQuantCoopmatKernel? _grpQ4K, _grpQ5K, _grpQ6K;
    private MoeGroupedMatmulLegacyQuantCoopmatKernel? _grpQ8_0, _grpMxfp4;
    private MoeBuildTileListKernel? _grpTileList;
    // Grouped Q4_1 v2 (#1161): fused gate/up + SwiGLU gathering token rows, down scattering to (token, slot) rows.
    private MoeGroupedQ4_1V2Kernel? _grpQ4_1V2;
    /// <summary>Count of generic MoE layers that took the expert-grouped coopmat prefill path (test/diagnostic).</summary>
    public int GroupedMoeDispatchCount { get; private set; }
    /// <summary>Of <see cref="GroupedMoeDispatchCount"/>, layers whose gate/up banks were MXFP4 (gpt-oss).</summary>
    public int GroupedMoeMxfp4DispatchCount { get; private set; }

    // Generic-MoE decode MMVQ (#912): indexed dp4a expert GEMVs for RecordMoeLayer rows below the grouped threshold. All null when the model has no
    // (non-Gemma-4) MoE, the device lacks integer dot product, or DOTLLM_VULKAN_DISABLE_MOE_MMVQ=1 / DOTLLM_VK_MOE_MMVQ=0.
    private MoeIndexedMatmulKQuantMmvqKernel? _gmMmvqQ4K, _gmMmvqQ5K, _gmMmvqQ6K;
    private MoeIndexedMatmulQ8_0MmvqKernel? _gmMmvqQ8_0;
    private MoeIndexedMatmulMxfp4MmvqKernel? _gmMmvqMxfp4;
    private MoeIndexedMatmulKQuantMmvqKernel? _gmMmvqQ4KMr;
    private SwiGluQuantizeRowsKernel? _gmSwiGluQuant;
    // IQ-family routed banks (MiMo-V2 BPW2.0, #955): the #823 indexed MMVQ (decode) and grouped coopmat (prefill) kernels, created only for the
    // formats a loaded MoE layer actually carries. Empty for every other model.
    private readonly Dictionary<MoeIqQuant, MoeIndexedMatmulIqMmvqKernel> _gmMmvqIq = new();
    private readonly Dictionary<MoeIqQuant, MoeGroupedMatmulIqCoopmatKernel> _grpIq = new();
    private Iq1Codebooks? _moeIq1Codebooks;
    // Flint (#1171): F16 KV storage. The writer converts the projected F32 rows into the cache; the split-KV decode and small-row kernels have
    // F16-KV twins that read the rows in place (the sink prefill kernel's twin lives in VulkanGptOssKernels). Null unless the model selects F16 KV.
    private VulkanKvF16WriteKernel? _kvF16Writer;
    // Block-quantised KV (Q8_0: Flint opt-in, then the dense chain in #1884; Q4_0: #1884): one set of writer + attention twins per format.
    private readonly BlockKvTwins _kvQ8Set = new(), _kvQ4Set = new(), _kvQ8Q4Set = new(), _kvQ4Q8Set = new();   // mixed K/V: #1884 stage 3
    // TurboQuant KV read in place in code space (#1892): the same twin slots, specialised for one layout, plus the encode writer and the
    // Q / O rotation kernel. Empty until TryUseInPlaceTurboQuantKv.
    private readonly BlockKvTwins _kvTqSet = new();
    private bool _disposedModel;
    private TurboQuantKvConstants? _tqKv;

    /// <inheritdoc/>
    /// <remarks>
    /// With in-place TurboQuant KV active (issue #1892) a forward is bounded by <see cref="MaxTurboQuantRowsPerForward"/> rows, so the
    /// model asks the engine to prefill in chunks of at most that many: a long prompt is chunked instead of reaching the guard in
    /// <c>Forward</c>. 0 (no hard limit) otherwise. This is the HARD limit; <see cref="PreferredPrefillChunkTokens"/> (the default chunk, #1723) never exceeds it. The engine
    /// applies to an explicit chunk size and to the scheduler.
    /// </remarks>
    public int MaxPrefillForwardTokens =>
        DefaultKvStorage == VulkanKvStorage.Tq ? MaxTurboQuantRowsPerForward(Config.NumAttentionHeads, Config.NumKvHeads) : 0;

    /// <summary>Head vectors (rows x KV heads) one forward may write to a TurboQuant cache: the guaranteed <c>maxComputeWorkGroupCount</c> per dimension.</summary>
    internal const int MaxTurboQuantVectorsPerForward = 65535;

    /// <summary>
    /// Rows one TurboQuant forward may take (#1892): the encode dispatches one workgroup per head vector (rows x <paramref name="numKvHeads"/>
    /// on X), the rotations one workgroup row per query row, and the flash twin's X groups are <c>ceil(rows / 16) x numHeads</c>, each
    /// bounded by the 65535 workgroups Vulkan guarantees per dimension. So <c>min(65535 / numKvHeads, 16 * (65535 / numHeads))</c>:
    /// at a GQA ratio of 16 or more the flash grid, not the encode, binds.
    /// </summary>
    /// <param name="numHeads">Query heads.</param>
    /// <param name="numKvHeads">KV heads.</param>
    /// <returns>The most rows one forward may take.</returns>
    internal static int MaxTurboQuantRowsPerForward(int numHeads, int numKvHeads)
        => Math.Min(MaxTurboQuantVectorsPerForward / numKvHeads, 16 * (MaxTurboQuantVectorsPerForward / numHeads));

    /// <summary>The attention arms of one KV format's twin set, as loaded flags (#1892; pure input to <see cref="TqArmsComplete"/>).</summary>
    internal readonly record struct TqArms(bool Attention, bool SplitKv, bool Flash, bool Coopmat, bool PrefillGqa, bool QPos, bool QPosTiled,
        bool SinkFlash, bool SinkReference);

    /// <summary>
    /// Whether a TurboQuant twin set covers every attention arm its host can dispatch (#1892). Dense chain: the per-token kernel is the
    /// arm of last resort and must exist, and every arm the F32 chain loaded (<paramref name="baseline"/>: split-KV decode, scalar
    /// flash, coopmat flash, GQA prefill flash, the two per-query-position arms) must have its twin, so a stale or missing
    /// <c>_kvtq</c> shader refuses at startup instead of silently running a slower arm. Flint (every layer has sinks): split-KV
    /// decode, the GQA sink flash and the reference sink kernel. Always needs the encoder and the rotations.
    /// </summary>
    /// <param name="flint">The host is Flint's all-sink dispatch.</param>
    /// <param name="writerAndRotation">The encode writer and the Q / O rotation kernel are built.</param>
    /// <param name="tq">The TurboQuant twins loaded.</param>
    /// <param name="baseline">The F32 chain's arms, which the host can dispatch.</param>
    /// <returns>Whether nothing the host can dispatch lacks a TurboQuant twin.</returns>
    internal static bool TqArmsComplete(bool flint, bool writerAndRotation, in TqArms tq, in TqArms baseline)
    {
        if (!writerAndRotation) return false;
        if (flint) return tq.SplitKv && tq.SinkFlash && tq.SinkReference;
        return tq.Attention
            && (!baseline.SplitKv || tq.SplitKv)
            && (!baseline.Flash || tq.Flash)
            && (!baseline.Coopmat || tq.Coopmat)
            && (!baseline.PrefillGqa || tq.PrefillGqa)
            && (!baseline.QPos || tq.QPos)
            && (!baseline.QPosTiled || tq.QPosTiled);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Meaningful only after <see cref="TryUseInPlaceTurboQuantKv"/> succeeded for this request (it builds the twin set; the codec
    /// constants come from the caller): before that, or after a refused or different-layout call, it is false. Then every arm of the
    /// host must have its twin (<see cref="TqArmsComplete"/>), and bits and norm format must be the twin set's.
    /// </remarks>
    public bool SupportsInPlaceTurboQuant(KvCacheConfig kv)
    {
        if (!TurboQuantInPlaceSupport.Eligible(kv, Config)) return false;
        bool flint = Config.Architecture == DotLLM.Core.Configuration.Architecture.Flint && _gptOss is not null;
        if (!IsDenseF16KvEligible && !flint) return false;
        var set = _kvTqSet;
        if (set.Tq is not { } layout || _tqKv is null || KvStorageOverride != VulkanKvStorage.Tq) return false;
        if (layout.MseBits != kv.TurboQuantBits || layout.Norm != TurboQuantLayout.DefaultNorm
            || layout.HeadDim != Config.HeadDim || layout.NumKvHeads != Config.NumKvHeads) return false;
        var tq = new TqArms(set.Attention is not null, set.SplitKv is not null, set.Flash is not null, set.Coopmat is not null,
            set.PrefillGqa is not null, set.QPos is not null, set.QPosTiled is not null, set.SinkFlash is not null, _gptOss?.HasTurboQuantSinks == true);
        var baseline = new TqArms(true, _splitKvAttention is not null, _flashAttention is not null, _flashAttentionCoopmat is not null,
            _prefillGqaFlash is not null, _attentionQPos is not null, _attentionQPosTiled is not null, false, false);
        return TqArmsComplete(flint, set.HasWriter, tq, baseline);
    }

    /// <summary>Count of attention dispatches that ran in TurboQuant code space: query rotated in, <c>_kvtq</c> twin, output rotated out (#1892; test/diagnostic).</summary>
    public long TurboQuantAttentionCount { get; private set; }

    /// <summary>Of <see cref="TurboQuantAttentionCount"/>, decode dispatches served by the split-KV twin (#1892; test/diagnostic).</summary>
    public long TurboQuantSplitKvCount { get; private set; }
    private RopeKvWriteF32Kernel? _ropeKvWriteKvF16;   // fused RoPE + F16 KV write (dense hosts, #1151); null when the SPIR-V is missing
    // Dense F16 KV (#1151): F16-KV twins of the non-sink attention kernels (per-token, scalar flash, coopmat flash, GQA flash, per-query-position
    // reference and tiled). Created together with the writer when DefaultKvStorage is F16 on a non-sink architecture; null otherwise.
    private AttentionF32Kernel? _attentionKvF16;
    private VulkanFlashAttentionF32Kernel? _flashAttentionKvF16;
    private VulkanFlashAttentionCoopmatKernel? _flashAttentionCoopmatKvF16;
    private VulkanFlashAttentionGqaKernel? _prefillGqaFlashKvF16;
    private AttentionQueryPositionsKernel? _attentionQPosKvF16;
    private VulkanFlashAttentionGqaKernel? _attentionQPosTiledKvF16;
    // F16-operand guard for the grouped coopmat MoE down projection (#1171): per-row power-of-two downscale of the input and the matching
    // multiply on the output (llama.cpp build_amax_src1_f16; the CPU MoeSwiGluMlp rescale). Null when the SPIR-V is absent.
    private SimpleComputeKernel? _rowPow2Downscale;
    // #1161: routed combine + shared-expert add + FFN residual add in one dispatch (MoE decode).
    private SimpleComputeKernel? _moeScatterResidual;

    /// <summary>A/B and test switch for the grouped MoE down-input rescale (#1171); <c>DOTLLM_VK_MOE_DOWN_RESCALE=0</c> disables it.</summary>
    internal bool MoeDownRescaleEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_DOWN_RESCALE") != "0";
    private SimpleComputeKernel? _rowScaleMul;
    private VulkanSplitKvAttentionKernel? _splitKvAttentionKvF16;
    private VulkanSplitKvRowsAttentionKernel? _smallRowAttnKvF16;

    /// <summary>
    /// The writer and the attention twins that read one block-quantised KV format in place (issue #1884). A null kernel is a twin this
    /// device or build cannot run; the dispatch then takes the next arm of the same format, never an F32 reader.
    /// </summary>
    private sealed class BlockKvTwins
    {
        public VulkanKvQ8WriteKernel? Writer;        // the K side's writer (both sides unless mixed)
        public VulkanKvQ8WriteKernel? ValueWriter;   // the V side's writer for a mixed format; null otherwise
        public VulkanSplitKvAttentionKernel? SplitKv;
        public VulkanFlashAttentionGqaKernel? SinkFlash;
        public AttentionF32Kernel? Attention;
        public VulkanFlashAttentionF32Kernel? Flash;
        public VulkanFlashAttentionCoopmatKernel? Coopmat;
        public VulkanFlashAttentionGqaKernel? PrefillGqa;
        public AttentionQueryPositionsKernel? QPos;
        public VulkanFlashAttentionGqaKernel? QPosTiled;
        public VulkanSplitKvRowsAttentionKernel? SmallRow;
        // TurboQuant set only (#1892): the layout the twins are specialised for, the encode writer and the Q / O rotations.
        public TurboQuantLayout? Tq;
        public TurboQuantEncodeF32Kernel? TqWriter;
        public TqRotateKernel? TqRotate;

        /// <summary>True when the set can write its cache: the block quantiser, or for TurboQuant the encoder and the rotations.</summary>
        public bool HasWriter => Tq is null ? Writer is not null : TqWriter is not null && TqRotate is not null;

        public void Invalidate()
        {
            TqWriter?.InvalidateDescriptorCache(); TqRotate?.InvalidateDescriptorCache();
            Writer?.InvalidateDescriptorCache(); ValueWriter?.InvalidateDescriptorCache(); SplitKv?.InvalidateDescriptorCache(); SinkFlash?.InvalidateDescriptorCache();
            Attention?.InvalidateDescriptorCache(); Flash?.InvalidateDescriptorCache(); Coopmat?.InvalidateDescriptorCache();
            PrefillGqa?.InvalidateDescriptorCache(); QPos?.InvalidateDescriptorCache(); QPosTiled?.InvalidateDescriptorCache();
            SmallRow?.InvalidateDescriptorCache();
        }

        public void Dispose()
        {
            Writer?.Dispose(); ValueWriter?.Dispose(); SplitKv?.Dispose(); SinkFlash?.Dispose(); Attention?.Dispose(); Flash?.Dispose(); Coopmat?.Dispose();
            PrefillGqa?.Dispose(); QPos?.Dispose(); QPosTiled?.Dispose(); SmallRow?.Dispose();
            TqWriter?.Dispose(); TqRotate?.Dispose();
            Writer = ValueWriter = null; SplitKv = null; SinkFlash = PrefillGqa = QPosTiled = null; Attention = null; Flash = null; Coopmat = null;
            QPos = null; SmallRow = null; TqWriter = null; TqRotate = null;
        }
    }

    /// <summary>
    /// The codec constants of this model's in-place TurboQuant KV (issue #1892): supplied by the caller (the Vulkan project does not
    /// depend on the Engine codec), uploaded into every cache <see cref="CreateKvCache(int)"/> then makes.
    /// </summary>
    private sealed record TurboQuantKvConstants(TurboQuantLayout Layout, float[] Centroids, float[] SignsK, float[] SignsV, float InvSqrtD);

    /// <summary>The signs and operands of the TurboQuant cache layer an attention dispatch reads (issue #1892).</summary>
    private readonly record struct TqAttention(TqKvOperands Operands, VulkanDevice.Buffer SignsK, VulkanDevice.Buffer SignsV);

    private static TqAttention? TqAttentionOf(IKvCache? cache, int layer)
        => cache is VulkanKvCache { Storage: VulkanKvStorage.Tq } c ? new TqAttention(c.TqOperands(layer), c.TqSignsK, c.TqSignsV) : null;

    /// <summary>The twin set for a block-quantised or TurboQuant <paramref name="storage"/>; null for F32 / F16 (#1884, #1892).</summary>
    private BlockKvTwins? BlockSet(VulkanKvStorage storage) => storage switch
    {
        VulkanKvStorage.Q8_0 => _kvQ8Set,
        VulkanKvStorage.Q4_0 => _kvQ4Set,
        VulkanKvStorage.Q8_0K_Q4_0V => _kvQ8Q4Set,
        VulkanKvStorage.Q4_0K_Q8_0V => _kvQ4Q8Set,
        VulkanKvStorage.Tq => _kvTqSet,
        _ => null,
    };
    // Sink prefill (#1200): the GQA flash kernel's attention-sink twins, per KV format. Null when unavailable or turned off.
    private VulkanFlashAttentionGqaKernel? _sinkFlash;
    private VulkanFlashAttentionGqaKernel? _sinkFlashKvF16;
    // KV storage of the cache the current forward reads (set at the top of Forward; F32 for cacheless forwards).
    private VulkanKvStorage _fwdKvStorage = VulkanKvStorage.F32;
    // MiMo-V2: pre-o_proj compaction of the K-shaped (zero-padded V) attention output to the V head dim, with attention_value_scale folded in.
    private SimpleComputeKernel? _attnCompact;
    /// <summary>Runtime A/B switch: fuse the routed-expert activation with the Q8_1 quantize of the down input (default on).</summary>
    public bool GenericMoeFuseEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_GMOE_FUSE") != "0";
    /// <summary>
    /// Multi-row (NR output rows per workgroup) Q4_K indexed MMVQ for the generic MoE arm. OPT-IN (<c>DOTLLM_VK_MOE_MR=&lt;NR&gt;</c>, NR &gt;= 2): measured neutral
    /// within run-to-run noise on GLM-4.7-Flash (#912), so the one-row kernel stays the default.
    /// </summary>
    public bool GenericMoeMrEnabled { get; set; } = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_MR"), out int mrOptIn) && mrOptIn >= 2;
    /// <summary>Count of generic MoE layers whose routed experts ran on the indexed dp4a MMVQ decode kernels (test/diagnostic, #912).</summary>
    public long GenericMoeMmvqLayerCount { get; private set; }
    /// <summary>Count of generic MoE layers that ran the scalar one-thread-per-cell indexed kernels at a decode-sized row count (test/diagnostic, #912).</summary>
    public long GenericMoeScalarDecodeLayerCount { get; private set; }
    /// <summary>True when at least one generic-MoE MMVQ kernel was built for this model (integer-dot device, SPIR-V present, not disabled by env).</summary>
    public bool GenericMoeMmvqAvailable =>
        _quantizeQ8_1Rows is not null && (_gmMmvqQ4K is not null || _gmMmvqQ5K is not null || _gmMmvqQ6K is not null || _gmMmvqQ8_0 is not null || _gmMmvqMxfp4 is not null
            || _gmMmvqIq.Count > 0);
    /// <summary>Runtime A/B switch for the generic MoE MMVQ decode arm (default on). Off = the scalar indexed kernels, so one loaded model can compare both.</summary>
    public bool GenericMoeMmvqEnabled { get; set; } = true;
    /// <summary>
    /// Largest row count the MMVQ arm is PREFERRED over the expert-grouped coopmat GEMM (default 4, measured crossover; <c>DOTLLM_VK_MOE_MMVQ_MAX_ROWS</c>
    /// overrides). Above it, layers whose banks the grouped path supports go grouped (<see cref="EffGroupedMoeMinTokens"/>); layers it cannot serve keep the
    /// arm up to 15 rows (still far faster than the scalar kernels).
    /// </summary>
    public int GenericMoeMmvqMaxRows { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_MMVQ_MAX_ROWS"), out int mmr) && mmr >= 0 ? mmr : 4;
    /// <summary>
    /// Runtime A/B switch for the generic grouped-by-expert prefill path (default on; load-time opt-out <c>DOTLLM_VK_MOE_GROUPED=0</c>).
    /// Off = the scalar indexed kernels, so one loaded model can compare both paths in-process.
    /// </summary>
    public bool GroupedMoeEnabled { get; set; } = true;
    /// <summary>True when the generic expert-grouped coopmat kernels were built for this model (wave64 + coopmat + SPIR-V + not disabled by env).</summary>
    internal bool GroupedMoeKernelsBuilt => _grpTileList is not null;
    /// <summary>Count of Gemma-4 MoE layers that took the grouped-by-expert prefill path (test/diagnostic).</summary>
    public int Gemma4GroupedMoeDispatchCount { get; private set; }

    /// <summary>
    /// Runtime A/B switch for the Gemma-4 grouped-by-expert prefill path (default on; the load-time env opt-out is
    /// <c>DOTLLM_VK_MOE_GROUPED=0</c>). Off = the scalar indexed kernels, so a single loaded model can compare both paths in-process.
    /// </summary>
    public bool Gemma4GroupedMoeEnabled { get; set; } = true;
    // Optional Qwen1.5-MoE per-token sigmoid gate fold for the shared-expert
    // branch. Null when no MoE layer exists OR when no MoE layer carries a
    // SharedExpertGate weight (DeepSeek-V2/V3, Mixtral). Allocated alongside
    // the other MoE kernels so the gated path is wired wherever it might
    // fire across the per-layer mix.
    private readonly MoeSigmoidGatedAddF32Kernel? _moeSigmoidGatedAdd;

    // Persistent command buffer + fence used by Forward. One SubmitContext
    // per model — reset+begin at the start of each forward, submit+wait at
    // the end. Bias host-side steps split the forward into multiple submits
    // but each submit still batches many dispatches behind one fence.
    private readonly VulkanDevice.SubmitContext _submit;

    private readonly TransformerWeights _cpuWeights; // retained for embedding lookup
    private readonly GgufFile? _gguf;

    // ── DiffusionGemma per-forward state ────────────────────────────────────
    // Mirrors the CPU TransformerModel diffusion seam. _diffusionMaskMode /
    // _diffusionPrefixLen carry the region split (Hybrid prefix = prompt length P);
    // the canvas region is rows [P, seqLen). Default Causal/0 ⇒ the AR gemma4 path
    // and every non-diffusion forward are byte-identical (region deltas inert).
    // Single-threaded per generation, like _currentLora.
    private AttentionMaskMode _diffusionMaskMode = AttentionMaskMode.Causal;
    private int _diffusionPrefixLen;
    // Self-conditioning (set by the diffusion generator each denoise step). _scUse
    // is the gate (0 on step 0 ⇒ zero-SC; 1 thereafter); _scPrevLogits holds the
    // previous step's canvas-region logits [_scCanvasLen × vocab] (post-softcap).
    private float[]? _scPrevLogits;
    private int _scCanvasLen;
    private float _scUse;
    // Lazily-allocated all-position logits buffer [maxSeqLen × vocab] for the
    // diffusion forward (the AR Forward returns only the last row; diffusion needs
    // every canvas row). Grows monotonically; null until the first diffusion forward.
    private VulkanDevice.Buffer? _diffusionLogits;

    // Batch length up to which Forward returns a logit row per position. Default 1 = last row only;
    // widened on request by TrySetAllRowLogitsLimit for perplexity scoring (#564).
    private int _allRowLogitsLimit = 1;

    /// <inheritdoc/>
    public int MaxAllRowLogitsLength => _allRowLogitsLimit;

    /// <inheritdoc/>
    public bool TrySetAllRowLogitsLimit(int maxSeqLen)
    {
        if (maxSeqLen > _allRowLogitsLimit)
            _allRowLogitsLimit = maxSeqLen;
        return _allRowLogitsLimit >= maxSeqLen;
    }
    private int _diffusionLogitsCapacityRows;
    // Host-visible scratch holding the host-computed self-conditioning signal
    // [canvasLen × hidden] (uploaded then device-added into the canvas embedding).
    // Lazy; grows monotonically; null until the first SC step.
    private VulkanDevice.Buffer? _diffusionScSig;
    private int _diffusionScSigCapacityElems;
    // ── DiffusionGemma prompt-KV (PKV) phase state ──────────────────────────
    // Drives the two-phase PKV optimisation inside RecordGemma4Attention. None:
    // normal cacheless forward (DEFAULT). Prefill: capture each layer's final K/V
    // into _pkvStore. Decode: read cached prompt K/V and attend [prompt|canvas] under
    // a rectangular Bidirectional mask with positionOffset = promptLen. Single-threaded
    // per generation, like _diffusionMaskMode.
    private DiffusionKvPhase _pkvPhase = DiffusionKvPhase.None;
    private VulkanDiffusionPromptKv? _pkvStore;
    private int _pkvPromptLen;
    // Device-local K/V concat scratch [maxKvCtx × maxKvStride] for the decode phase
    // (cached prompt K/V | fresh canvas K/V). Lazy; grows monotonically.
    private VulkanDevice.Buffer? _pkvKConcat;
    private VulkanDevice.Buffer? _pkvVConcat;
    private long _pkvConcatCapacityBytes;

    private enum DiffusionKvPhase { None, Prefill, Decode }

    // ── Pipeline parallelism (layer-spanning) ───────────────────────────────
    // Global index of this model's first layer. 0 for a single-device / first-stage model. When > 0
    // this is a second (or later) pipeline stage: device weights + the layer loop + KV cache are
    // window-local (0..NumLayers-1), but the FULL-length CPU-side per-layer lookups (cpuWeights.Layers
    // and Config.PerLayerSlidingWindow) are offset by _firstLayer at read time. Set by BuildModel.
    private int _firstLayer;

    /// <summary>
    /// Optional device-side in-place modifier of the residual stream after each layer (<c>HookPoint.PostLayer</c>), e.g. a
    /// <see cref="VulkanTernaryResidualModifier"/> (#1618). Null (the default) costs one branch per layer. Single-threaded per
    /// model instance, like the LoRA adapter. Honoured by the per-sequence <c>Forward</c> core; <see cref="ForwardBatch"/> routes
    /// every sequence through it while a modifier is attached. Not honoured by the other Vulkan model hosts (hybrid/MoE).
    /// </summary>
    public IVulkanResidualModifier? ResidualModifier { get; set; }

    VulkanDevice IVulkanResidualModifierHost.ResidualDevice => _device;
    // VRAM-trim flags for pipeline stages (both false on a normal single-device model). Set by BuildModel.
    // _headless: non-last stage — the final-norm/LM-head weights are 64-byte stubs and Forward returns a
    // dummy logits tensor right after the layer loop (the caller reads DownloadHiddenState instead).
    // _noTokenEmbed: non-first stage — the embedding table is a 64-byte stub; Forward must always be
    // seeded via ForwardFromHidden (a token-gather would read the stub).
    private bool _headless;

    // gpt-oss (#737): sink attention, OAI SwiGLU, expert bias, raw-top-k router, MXFP4 experts and
    // dense-YaRN RoPE. Null on every other architecture (zero overhead).
    private VulkanGptOssKernels? _gptOss;
    private VulkanDevice.Buffer? _ropeYarnInvFreq;   // [ropeDim/2] F32, null when YaRN inactive
    private float _ropeYarnMscale = 1.0f;
    private GptOssDebugToggles _gptOssDbg;

    /// <summary>gpt-oss kernel dispatch counters (null for non-gpt-oss models).</summary>
    internal VulkanGptOssKernels? GptOssKernels => _gptOss;

    /// <summary>
    /// Perturbation toggles for proving each gpt-oss feature is live (#737). Parsed once from
    /// <c>DOTLLM_GPTOSS_DEBUG_OFF</c> (comma list: sinks, yarn_mscale, yarn, router_bias, expert_bias,
    /// swiglu_oai). Each toggle must move PPL / greedy text; production never sets it.
    /// </summary>
    internal readonly struct GptOssDebugToggles
    {
        public readonly bool NoSinks, NoYarnMscale, NoYarn, NoRouterBias, NoExpertBias, PlainSwiGlu;
        public GptOssDebugToggles(string? spec)
        {
            if (string.IsNullOrWhiteSpace(spec)) return;
            foreach (var raw in spec.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                switch (raw)
                {
                    case "sinks": NoSinks = true; break;
                    case "yarn_mscale": NoYarnMscale = true; break;
                    case "yarn": NoYarn = true; break;
                    case "router_bias": NoRouterBias = true; break;
                    case "expert_bias": NoExpertBias = true; break;
                    case "swiglu_oai": PlainSwiGlu = true; break;
                    default: throw new ArgumentException($"Unknown DOTLLM_GPTOSS_DEBUG_OFF toggle '{raw}'.");
                }
            }
        }
    }

    /// <summary>
    /// Creates the gpt-oss kernels and the dense-YaRN inverse-frequency table (single source of
    /// truth: <c>RoPE.ComputeYarnInverseFrequencies</c>, shared with the CPU table builder and CUDA).
    /// </summary>
    private void InitGptOss(string spvDir)
    {
        _gptOssDbg = new GptOssDebugToggles(Environment.GetEnvironmentVariable("DOTLLM_GPTOSS_DEBUG_OFF"));
        for (int l = 0; l < _weights.Layers.Length; l++)
        {
            ref readonly var lw = ref _weights.Layers[l];
            if (lw.Moe is null || lw.Moe.Value.GptOss is null || lw.AttnSinks is null)
                throw new NotSupportedException(
                    $"gpt-oss layer {_firstLayer + l} is missing its MoE extras or attention sinks; refusing to run "
                    + "(this would silently produce wrong logits).");
        }
        _gptOss = VulkanGptOssKernels.Create(_device, spvDir);
        // gpt-oss has no q/k norm, so its scores are not bounded the way the #1148 F16-Q default assumes: keep the Q lo-half term.
        InitSinkFlash(spvDir, splitQ: true);

        if (Config.RoPEConfig is { IsDenseYarnActive: true } rcfg)
        {
            int ropeDim = _ropeDim;
            float[] invFreq = new float[ropeDim / 2];
            DotLLM.Cpu.Kernels.RoPE.ComputeYarnInverseFrequencies(
                ropeDim, rcfg.Theta, rcfg.ScalingFactor, rcfg.OrigMaxSeqLen,
                rcfg.BetaFast, rcfg.BetaSlow, invFreq);
            var buf = _device.Allocate((long)invFreq.Length * sizeof(float));
            _device.Upload(invFreq.AsSpan(), buf);
            _ropeYarnInvFreq = buf;
            _ropeYarnMscale = rcfg.ComputeYarnMscaleMultiplier(Config.Architecture);
        }
    }

    /// <summary>
    /// MiMo-V2 (#955): sink-attention kernels (shared with gpt-oss) and the attention-output compaction kernel. Refuses to run a model whose
    /// sliding layers lack their attention sinks (silently dropping them would be wrong logits).
    /// </summary>
    private void InitMiMoV2(string spvDir)
    {
        _gptOssDbg = new GptOssDebugToggles(Environment.GetEnvironmentVariable("DOTLLM_GPTOSS_DEBUG_OFF"));
        bool flint = Config.Architecture == DotLLM.Core.Configuration.Architecture.Flint;
        for (int l = 0; l < _weights.Layers.Length; l++)
        {
            bool sliding = !Config.IsFullAttentionLayer(_firstLayer + l);
            ref readonly var lw = ref _weights.Layers[l];
            // Flint (#1171) carries sinks on every layer; MiMo-V2 on its sliding layers only.
            if ((sliding || flint) && lw.AttnSinks is null)
                throw new NotSupportedException(
                    $"{Config.Architecture} {(sliding ? "sliding" : "full")} layer {_firstLayer + l} has no attention sinks tensor; refusing to run (wrong logits).");
        }
        _gptOss = VulkanGptOssKernels.Create(_device, spvDir);
        _attnCompact = SimpleComputeKernel.Create(_device, spvDir, "attn_compact_scale_f32", buffers: 2, pushWords: 4);
        // Q8_0 (opt-in) also builds the F16 twins, so a probe / test can run both formats in one process (KvStorageOverride); the F16 set is small.
        if (DefaultKvStorage == VulkanKvStorage.F16 || DefaultKvStorage.IsBlockQuantized())
            InitKvF16Kernels(spvDir);
        if (DefaultKvStorage.IsBlockQuantized())
            InitBlockKvKernels(spvDir, DefaultKvStorage);

        // Flint has per-head q/k RMSNorm (the #1148 F16-Q default holds). MiMo-V2 stays on the reference sink kernel: no parity fixture yet.
        if (flint) InitSinkFlash(spvDir, splitQ: null);
    }

    /// <summary>Environment variable: <c>0</c> keeps sink prefill on the reference sink kernel (#1200 A/B).</summary>
    internal const string SinkFlashEnvVar = "DOTLLM_VK_SINK_FLASH";

    /// <summary>Gets the number of sink-attention dispatches served by the GQA flash sink twins (#1200).</summary>
    public long SinkFlashDispatchCount { get; private set; }

    /// <summary>
    /// Creates the GQA flash kernel's attention-sink twins (#1200) for the KV formats this model can hold, so sink prefill stops running
    /// the reference kernel (one workgroup per query and head over the whole KV range; a 512-row chunk at 32K tripped the TDR on Strix).
    /// </summary>
    private void InitSinkFlash(string spvDir, bool? splitQ)
    {
        if (Environment.GetEnvironmentVariable(SinkFlashEnvVar) == "0" || IsFlashAttentionDisabled()) return;
        _sinkFlash = VulkanFlashAttentionGqaKernel.TryCreate(_device, spvDir, VulkanKvStorage.F32, sinks: true, splitQ: splitQ);
        if (DefaultKvStorage == VulkanKvStorage.F16 || DefaultKvStorage.IsBlockQuantized())
            _sinkFlashKvF16 = VulkanFlashAttentionGqaKernel.TryCreate(_device, spvDir, VulkanKvStorage.F16, sinks: true, splitQ: splitQ);
        if (BlockSet(DefaultKvStorage) is { } sinkSet)
            sinkSet.SinkFlash = VulkanFlashAttentionGqaKernel.TryCreate(_device, spvDir, DefaultKvStorage, sinks: true, splitQ: splitQ);
    }

    /// <summary>
    /// KV storage <see cref="CreateKvCache(int)"/> allocates: F16 for Flint (#1171) and for the plain dense architectures whose every attention
    /// dispatch reads F16 in place (#1151; CLAUDE.md precision rule 1), F32 for every other architecture. <c>DOTLLM_VK_KV=f32</c> is the explicit A/B
    /// and oracle baseline for both.
    /// </summary>
    public VulkanKvStorage DefaultKvStorage =>
        KvStorageOverride ?? (Config.Architecture == DotLLM.Core.Configuration.Architecture.Flint
            ? VulkanKvStorageExtensions.ParseOptions(null, null, allowQ8: true)   // Flint alone accepts the opt-in Q8_0 KV
            : IsDenseF16KvEligible ? VulkanKvStorageExtensions.ParseOptions(null, null, allowQ8: true) : VulkanKvStorage.F32);   // #1884: dense Q8_0 in place

    /// <summary>
    /// Diagnostic / test hook: storage the next <see cref="CreateKvCache(int)"/> allocates, in place of <see cref="DefaultKvStorage"/>'s env resolution. Set it AFTER load
    /// (kernels were built for the env-resolved set: a model loaded with <c>DOTLLM_VK_KV=q8_0</c> holds the F32, F16 and Q8_0 twins, so all three can be A/B'd in one process).
    /// </summary>
    public VulkanKvStorage? KvStorageOverride { get; set; }

    /// <summary>
    /// True for the plain dense GQA decoders (Llama, Mistral, Qwen, Phi): no MLA, no attention sinks, no shared-KV layers, no distinct V head dim,
    /// head dim within the F16 attention twins' bound. Every other architecture keeps F32 KV until its dispatch is audited (#1151 follow-ups).
    /// </summary>
    internal bool IsDenseF16KvEligible =>
        Config.Architecture is DotLLM.Core.Configuration.Architecture.Llama or DotLLM.Core.Configuration.Architecture.Mistral
            or DotLLM.Core.Configuration.Architecture.Qwen or DotLLM.Core.Configuration.Architecture.Phi
            or DotLLM.Core.Configuration.Architecture.MuseGlimmer   // #2410: plain GQA hd128, windowed + NoPE layers, QK-norm; no sinks
            or DotLLM.Core.Configuration.Architecture.Glm4Moe   // #1600: plain GQA hd128 + partial NeoX RoPE; the F16 twins take ropeDim
            or DotLLM.Core.Configuration.Architecture.Granite   // plain GQA SwiGLU; the Granite scalars act on the score scale (scaleOverride) and sublayer outputs, never on KV storage
        && Config.MlaConfig is null && Config.NumSharedKvLayers == 0 && !Config.HasDistinctValueHeadDim
        && Config.AttentionValueScale is null && Config.HeadDim <= VulkanFlashAttentionF32Kernel.MaxHeadDim;

    /// <summary>
    /// Creates the F16-KV writer and the F16-KV twin of every non-sink attention kernel the dense dispatch can pick (#1151), so an F16
    /// <see cref="VulkanKvCache"/> is read in place by decode (split-KV or per-token), prefill (GQA flash, coopmat, scalar flash, per-token)
    /// and the per-query-position arms. A twin that cannot be built (missing SPIR-V, no coopmat) leaves its field null and the dispatch
    /// takes the next arm, exactly as the F32 chain does.
    /// </summary>
    private void InitDenseKvF16Kernels(string spvDir)
    {
        // Writer + split-KV decode twin. The GQA-grouped split pass (one KV read per (KV head, sub-group) instead of one per query head) is
        // on for every F16-eligible dense architecture: glm4moe (#1612, 8K 2.3x), Granite / TwIL (#1744, 32K 2x) and Llama / Qwen / Mistral
        // / Phi (#1686, measured in its PR). An MHA model (group 1) never takes it (UsesGqa). DOTLLM_VULKAN_SPLITKV_GQA=0 restores the
        // per-head pass on any host; =1 forces the grouped one.
        InitKvF16Kernels(spvDir);
        _attentionKvF16 = AttentionF32Kernel.Create(_device, spvDir, VulkanKvStorage.F16);
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_FUSED_ROPE_KV_F16") != "0")
        {
            try { _ropeKvWriteKvF16 = RopeKvWriteF32Kernel.TryCreate(_device, spvDir, VulkanKvStorage.F16); }
            catch (VulkanException) { _ropeKvWriteKvF16 = null; }   // no 16-bit storage on this device: the unfused rope + convert pair serves
        }
        if (!IsFlashAttentionDisabled())
        {
            _flashAttentionKvF16 = VulkanFlashAttentionF32Kernel.TryCreate(_device, spvDir, FlashAttentionWideVariant.None,
                includeHd512: false, kvStorage: VulkanKvStorage.F16);   // head dim <= 128 by IsDenseF16KvEligible
            if (!IsCoopmatAttentionDisabled())
                _flashAttentionCoopmatKvF16 = VulkanFlashAttentionCoopmatKernel.TryCreate(_device, spvDir, VulkanKvStorage.F16);
            if (Environment.GetEnvironmentVariable(PrefillGqaFlashEnvVar) != "ref")
                _prefillGqaFlashKvF16 = VulkanFlashAttentionGqaKernel.TryCreate(_device, spvDir, VulkanKvStorage.F16);
        }
        if (_attentionQPos is not null && File.Exists(Path.Combine(spvDir, VulkanKvStorage.F16.ShaderName("attention_f32_qpos") + ".spv")))
        {
            _attentionQPosKvF16 = AttentionQueryPositionsKernel.Create(_device, spvDir, VulkanKvStorage.F16);
            if (_attentionQPosTiled is not null)
                _attentionQPosTiledKvF16 = VulkanFlashAttentionGqaKernel.TryCreate(_device, spvDir, VulkanKvStorage.F16, queryPositions: true);
        }
    }

    /// <summary>The per-query-position kernel reading <paramref name="storage"/> in place; null when this model has none (#1884).</summary>
    private AttentionQueryPositionsKernel? QPosKernelFor(VulkanKvStorage storage) => storage switch
    {
        _ when BlockSet(storage) is { } set => set.QPos,
        VulkanKvStorage.F16 => _attentionQPosKvF16,
        _ => _attentionQPos,
    };

    /// <summary>The tiled per-query-position kernel reading <paramref name="storage"/> in place, or null (#1884).</summary>
    private VulkanFlashAttentionGqaKernel? QPosTiledKernelFor(VulkanKvStorage storage) => storage switch
    {
        _ when BlockSet(storage) is { } set => set.QPosTiled,
        VulkanKvStorage.F16 => _attentionQPosTiledKvF16,
        _ => _attentionQPosTiled,
    };

    /// <summary>
    /// The block-quantised (Q8_0 / Q4_0) KV writer and twin of every non-sink attention kernel the dense dispatch can pick (issue #1884, the in-place
    /// counterpart of CUDA's #1850): decode (split-KV, small-row), prefill (GQA flash, coopmat, scalar flash, per-token) and the
    /// per-query-position arms all read the 36-byte Q8_0 blocks of a <see cref="VulkanKvCache"/> in place, so q8_0 KV no longer needs
    /// <see cref="VulkanQuantizedKvCache"/>'s full-history F32 dequant scratch. A twin that cannot be built leaves its field null and the
    /// dispatch takes the next Q8_0 arm, ending at the per-token kernel, which must exist. No fused RoPE + Q8_0 write: the unfused
    /// RoPE then the range quantizer serve (the fused path requires the cache's storage).
    /// </summary>
    private void InitDenseBlockKvKernels(string spvDir, VulkanKvStorage storage)
    {
        InitBlockKvKernels(spvDir, storage);
        var set = BlockSet(storage)!;
        // TurboQuant (#1892): the same arms, each twin specialised for the set's layout. The small-row split-KV arm has no TurboQuant twin:
        // the dense chain never dispatches it (sink / MiMo-V2 layers only) and Flint's block sets never build it.
        TurboQuantLayout? tq = set.Tq;
        set.Attention ??= tq is { } la ? AttentionF32Kernel.Create(_device, spvDir, la) : AttentionF32Kernel.Create(_device, spvDir, storage);
        if (_smallRowAttn is not null && tq is null)
            set.SmallRow ??= VulkanSplitKvRowsAttentionKernel.TryCreate(_device, spvDir, storage);
        if (!IsFlashAttentionDisabled())
        {
            set.Flash ??= tq is { } lf ? VulkanFlashAttentionF32Kernel.TryCreate(_device, spvDir, lf)
                : VulkanFlashAttentionF32Kernel.TryCreate(_device, spvDir, FlashAttentionWideVariant.None, includeHd512: false, kvStorage: storage);
            if (!IsCoopmatAttentionDisabled())
                set.Coopmat ??= tq is { } lc ? VulkanFlashAttentionCoopmatKernel.TryCreate(_device, spvDir, lc)
                    : VulkanFlashAttentionCoopmatKernel.TryCreate(_device, spvDir, storage);
            if (Environment.GetEnvironmentVariable(PrefillGqaFlashEnvVar) != "ref")
                set.PrefillGqa ??= VulkanFlashAttentionGqaKernel.TryCreate(_device, spvDir, storage, tq: tq);
        }
        if (_attentionQPos is not null && File.Exists(Path.Combine(spvDir, storage.ShaderName("attention_f32_qpos") + ".spv")))
        {
            set.QPos ??= tq is { } lq ? AttentionQueryPositionsKernel.Create(_device, spvDir, lq) : AttentionQueryPositionsKernel.Create(_device, spvDir, storage);
            if (_attentionQPosTiled is not null)
                set.QPosTiled ??= VulkanFlashAttentionGqaKernel.TryCreate(_device, spvDir, storage, queryPositions: true, tq: tq);
        }
    }

    /// <summary>
    /// Switches this model's <see cref="CreateKvCache(int)"/> to TurboQuant KV read in place (issue #1892): the cache holds only the packed
    /// codes and one norm per head vector, every attention arm reads them through its <c>_kvtq</c> twin in code space, and the query /
    /// output rotations run once per dispatch around the arm (<c>tq_rotate_q</c> before, <c>tq_rotate_o</c> after; for split-KV decode
    /// after the combine pass). No decoded history exists in any format and nothing falls back to the dequant-scratch
    /// <see cref="VulkanTurboQuantKvCache"/>, which is now a test oracle.
    /// <para>Returns false, changing nothing, when this host or device cannot serve it: a host outside the dense chain
    /// (<see cref="IsDenseF16KvEligible"/>) and Flint, a head dim that is not a power of two at most 256 (#1897), or a missing writer,
    /// rotation or required twin (dense: the per-token kernel; Flint: split-KV decode, the GQA sink flash and the reference sink kernel).
    /// The caller must then refuse the request at startup; there is no other TurboQuant path to take.</para>
    /// <para>The codec constants come from the caller (<c>TurboQuantCodec</c>: <c>Centroids</c>, the K codec's and the V codec's
    /// <c>RotationSigns</c>, <c>InvSqrtD</c>). QJL (<c>tq*q</c>) is not served here (step 5). Must not run while a forward is recording
    /// (a call with another layout disposes the previous layout's twins).</para>
    /// <para>One forward takes at most <c>65535 / numKvHeads</c> rows on a TurboQuant cache (the encode dispatches one workgroup per head
    /// vector and the rotations one workgroup row per query row); a longer one throws, so prefill must be chunked.</para>
    /// </summary>
    /// <param name="spvDir">Directory holding the SPIR-V blobs.</param>
    /// <param name="mseBits">Bits per coordinate (1..8).</param>
    /// <param name="centroids">The <c>2^mseBits</c> centroids, already scaled by 1/sqrt(d).</param>
    /// <param name="signsK">K rotation signs, <c>headDim</c> entries of +-1.</param>
    /// <param name="signsV">V rotation signs (a different seed).</param>
    /// <param name="invSqrtD">The codec's exact 1/sqrt(headDim).</param>
    /// <param name="normFormat">Norm storage; null = <see cref="TurboQuantLayout.DefaultNorm"/> (F16).</param>
    /// <returns>Whether in-place TurboQuant KV is now what <see cref="CreateKvCache(int)"/> makes.</returns>
    public bool TryUseInPlaceTurboQuantKv(string spvDir, int mseBits,
        ReadOnlySpan<float> centroids, ReadOnlySpan<float> signsK, ReadOnlySpan<float> signsV, float invSqrtD, TqNormFormat? normFormat = null)
    {
        bool flint = Config.Architecture == DotLLM.Core.Configuration.Architecture.Flint && _gptOss is not null;
        if (!IsDenseF16KvEligible && !flint) return false;
        if (Config.HasDistinctValueHeadDim) return false;   // one rotation dim for K and V
        int headDim = Config.HeadDim;
        if (headDim <= 0 || (headDim & (headDim - 1)) != 0 || headDim > TqRotateKernel.MaxHeadDim) return false;   // #1897
        if (mseBits is < 1 or > 8) throw new ArgumentOutOfRangeException(nameof(mseBits));
        if (centroids.Length != 1 << mseBits) throw new ArgumentException("centroids must have 2^mseBits entries.", nameof(centroids));
        if (signsK.Length != headDim || signsV.Length != headDim) throw new ArgumentException("signs must have headDim entries.", nameof(signsK));
        var layout = new TurboQuantLayout(headDim, Config.NumKvHeads, mseBits, normFormat ?? TurboQuantLayout.DefaultNorm);
        if (layout.Norm == TqNormFormat.F32Reference)
            throw new NotSupportedException("FP32 norms are a reference format (oracles, A/B measurement); a serving cache stores F16 or BF16 norms (CLAUDE.md precision rule 1).");
        if (layout.Norm is not (TqNormFormat.F16 or TqNormFormat.Bf16)) return false;

        var set = _kvTqSet;
        if (set.Tq is { } built && built != layout) Fail();   // another layout: the twins are specialised for the old one; rebuilt below
        set.Tq = layout;

        // A refusal leaves no half-built TurboQuant state behind: no twins, no constants, and CreateKvCache back on the model's default.
        bool Fail()
        {
            set.Dispose();
            set.Tq = null;
            _gptOss?.DisposeTurboQuantSinks();
            _tqKv = null;
            if (KvStorageOverride == VulkanKvStorage.Tq) KvStorageOverride = null;
            return false;
        }
        try
        {
            if (flint)
            {
                // Every Flint layer has sinks: the writer, the split-KV decode twin, the GQA sink flash prefill twin and the reference sink
                // kernel's twin cover its whole dispatch.
                InitBlockKvKernels(spvDir, VulkanKvStorage.Tq);
                if (Environment.GetEnvironmentVariable(SinkFlashEnvVar) != "0" && !IsFlashAttentionDisabled())
                    set.SinkFlash ??= VulkanFlashAttentionGqaKernel.TryCreate(_device, spvDir, VulkanKvStorage.Tq, sinks: true, splitQ: null, tq: layout);
                if (!set.HasWriter || set.SplitKv is null || set.SinkFlash is null || !_gptOss!.TryEnsureTurboQuantSinks(_device, spvDir, layout))
                    return Fail();
            }
            else
            {
                if (set.Attention is null) InitDenseBlockKvKernels(spvDir, VulkanKvStorage.Tq);
                if (set.Attention is null || !set.HasWriter)
                    return Fail();
            }
        }
        catch (Exception e) when (e is FileNotFoundException or VulkanException)
        {
            return Fail();
        }
        catch
        {
            Fail();   // any other failure must not leave a half-built set with set.Tq = layout (#1892 review)
            throw;
        }
        _tqKv = new TurboQuantKvConstants(layout, centroids.ToArray(), signsK.ToArray(), signsV.ToArray(), invSqrtD);
        KvStorageOverride = VulkanKvStorage.Tq;
        return true;
    }

    /// <summary>Environment variable: <c>0</c> disables in-place block KV (#1884) so q8_0 / q4_0 KV runs on the dequant-scratch cache (A/B only).</summary>
    public const string InPlaceBlockKvEnvVar = "DOTLLM_VK_KV_INPLACE";

    /// <summary>
    /// Switches this dense model's <see cref="CreateKvCache(int)"/> to an in-place Q8_0 or Q4_0 <see cref="VulkanKvCache"/> for q8_0 or q4_0 K and V
    /// (issue #1884), building the twins if the model was loaded without them. Returns false, changing nothing, for a model whose
    /// dispatch is not audited for in-place KV (neither <see cref="IsDenseF16KvEligible"/> nor Flint's all-sink dispatch), other K / V types, or a device that cannot build
    /// the writer or the per-token Q8_0 kernel; the caller then keeps <see cref="VulkanQuantizedKvCache"/>.
    /// </summary>
    /// <param name="keyDType">K element type.</param>
    /// <param name="valueDType">V element type.</param>
    /// <param name="spvDir">Directory holding the SPIR-V blobs.</param>
    /// <returns>Whether in-place Q8_0 KV is now the default.</returns>
    public bool TryUseInPlaceQuantizedKv(KvCacheDType keyDType, KvCacheDType valueDType, string spvDir)
    {
        // A/B baseline only: DOTLLM_VK_KV_INPLACE=0 keeps the full-history dequant-scratch VulkanQuantizedKvCache (#1107 expansion).
        if (Environment.GetEnvironmentVariable(InPlaceBlockKvEnvVar) == "0") return false;
        bool flint = Config.Architecture == DotLLM.Core.Configuration.Architecture.Flint && _gptOss is not null;
        if (!IsDenseF16KvEligible && !flint) return false;
        VulkanKvStorage storage = (keyDType, valueDType) switch
        {
            (KvCacheDType.Q8_0, KvCacheDType.Q8_0) => VulkanKvStorage.Q8_0,
            (KvCacheDType.Q4_0, KvCacheDType.Q4_0) => VulkanKvStorage.Q4_0,
            (KvCacheDType.Q8_0, KvCacheDType.Q4_0) => VulkanKvStorage.Q8_0K_Q4_0V,
            (KvCacheDType.Q4_0, KvCacheDType.Q8_0) => VulkanKvStorage.Q4_0K_Q8_0V,
            _ => VulkanKvStorage.F32,   // f16 with a block format, TurboQuant: not in place
        };
        if (storage == VulkanKvStorage.F32) return false;
        if (Config.NumKvHeads * Config.HeadDim % 32 != 0) return false;   // Q8_0 blocks tile each row; head dims not a multiple of 32: #1883
        var set = BlockSet(storage)!;
        if (flint)
        {
            // Every Flint layer has sinks: the writer, the split-KV decode twin and the GQA sink flash prefill twin cover its dispatch; the
            // reference sink kernel (GptOssKernels) has every block twin (#1884).
            InitBlockKvKernels(spvDir, storage);
            if (Environment.GetEnvironmentVariable(SinkFlashEnvVar) != "0" && !IsFlashAttentionDisabled())
                set.SinkFlash ??= VulkanFlashAttentionGqaKernel.TryCreate(_device, spvDir, storage, sinks: true, splitQ: null);
            if (set.Writer is null || set.SplitKv is null || set.SinkFlash is null) return false;
        }
        else
        {
            if (set.Attention is null) InitDenseBlockKvKernels(spvDir, storage);
            if (set.Attention is null || set.Writer is null) return false;
        }
        KvStorageOverride = storage;
        return true;
    }

    /// <summary>The F16-KV writer and attention twins. Every Flint layer has sinks, so these three kernels cover every attention dispatch.</summary>
    private void InitKvF16Kernels(string spvDir)
    {
        _kvF16Writer = VulkanKvF16WriteKernel.Create(_device, spvDir);
        if (!IsSplitDecodeDisabled())
        {
            _splitKvAttentionKvF16 = VulkanSplitKvAttentionKernel.TryCreate(_device, spvDir, VulkanKvStorage.F16);

            // #1200: the GQA-grouped split pass reads each K / V row once for the 8 query heads of a group (the per-head pass reads it
            // 8 times); at 32K the full layers' decode attention dominated the step. DOTLLM_VULKAN_SPLITKV_GQA=0 restores the per-head pass.
            _splitKvAttentionKvF16?.EnableGqaByDefault();   // the F32 chain (_splitKvAttention) keeps the per-head pass: unmeasured there (#1686)
        }
        if (_smallRowAttn is not null)
            _smallRowAttnKvF16 = VulkanSplitKvRowsAttentionKernel.TryCreate(_device, spvDir, VulkanKvStorage.F16);
    }

    /// <summary>
    /// The writer and the split-KV decode twin for a block-quantised KV <paramref name="storage"/> (Flint's opt-in Q8_0; Q4_0 and the
    /// dense chain since #1884). No small-row twin here: the dense set adds it.
    /// </summary>
    private void InitBlockKvKernels(string spvDir, VulkanKvStorage storage)
    {
        var set = BlockSet(storage) ?? throw new ArgumentOutOfRangeException(nameof(storage));
        if (storage == VulkanKvStorage.Tq)
        {
            // #1892: the encoder writes codes + norms; the rotation kernel takes Q into K code space and the output back out of V code space.
            if (set.Tq is null) throw new InvalidOperationException("The TurboQuant twin set has no layout yet.");
            set.TqWriter ??= TurboQuantEncodeF32Kernel.Create(_device, spvDir);
            set.TqRotate ??= TqRotateKernel.Create(_device, spvDir);
        }
        else
        {
            set.Writer ??= VulkanKvQ8WriteKernel.Create(_device, spvDir, storage.KeyFormat());
            if (storage.IsMixed()) set.ValueWriter ??= VulkanKvQ8WriteKernel.Create(_device, spvDir, storage.ValueFormat());
        }
        if (set.SplitKv is null && !IsSplitDecodeDisabled())
        {
            set.SplitKv = set.Tq is { } tq ? VulkanSplitKvAttentionKernel.TryCreate(_device, spvDir, tq) : VulkanSplitKvAttentionKernel.TryCreate(_device, spvDir, storage);
            set.SplitKv?.EnableGqaByDefault();
        }
    }

    /// <summary>Compacts <c>rows</c> attention-output rows from the K head dim to the V head dim (drops the exact-zero pad columns), scaling by <paramref name="scale"/>.</summary>
    private void RecordAttnCompactScale(nint cmdBuf, VulkanDevice.Buffer src, VulkanDevice.Buffer dst, int rows, int kDim, int vDim, float scale)
    {
        uint total = (uint)(rows * vDim);
        Span<nint> bufs = stackalloc nint[2] { src.Handle, dst.Handle };
        Span<uint> pc = stackalloc uint[4] { total, (uint)kDim, (uint)vDim, BitConverter.SingleToUInt32Bits(scale) };
        _attnCompact!.Record(cmdBuf, bufs, pc, (total + 255) / 256);
    }

    private static HashSet<MoeIqQuant> IqBankFormats(TransformerWeights cpuWeights, int firstLayer, int numLayers)
    {
        var set = new HashSet<MoeIqQuant>();
        for (int i = 0; i < numLayers; i++)
        {
            var moe = cpuWeights.Layers[firstLayer + i].Moe;
            if (moe is null) continue;
            foreach (var qt in new[] { moe.GateExpsRawQt, moe.UpExpsRawQt, moe.DownExpsRawQt })
                if (MoeIqFormats.FromQuantizationType(qt) is { } f) set.Add(f);
        }
        return set;
    }

    private void CreateIqMoeMmvqKernels(VulkanDevice device, string spvDir, TransformerWeights cpuWeights, int firstLayer, int numLayers,
        Iq2Codebooks iq2, Iq3Codebooks iq3)
    {
        var formats = IqBankFormats(cpuWeights, firstLayer, numLayers);
        if (formats.Count == 0) return;
        _moeIq1Codebooks ??= Iq1Codebooks.Create(device);
        foreach (var f in formats)
            if (MoeIndexedMatmulIqMmvqKernel.TryCreate(device, spvDir, f, iq3, iq2, _moeIq1Codebooks) is { } k)
                _gmMmvqIq[f] = k;
    }

    private void CreateIqMoeGroupedKernels(VulkanDevice device, string spvDir, TransformerWeights cpuWeights, int firstLayer, int numLayers,
        Iq2Codebooks iq2, Iq3Codebooks iq3)
    {
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_IQ_GROUPED") == "0") return;
        var formats = IqBankFormats(cpuWeights, firstLayer, numLayers);
        if (formats.Count == 0) return;
        _moeIq1Codebooks ??= Iq1Codebooks.Create(device);
        foreach (var f in formats)
            if (MoeGroupedMatmulIqCoopmatKernel.IsSupportedOn(device, spvDir, f))
                _grpIq[f] = MoeGroupedMatmulIqCoopmatKernel.Create(device, spvDir, f, iq3, iq2, _moeIq1Codebooks);
    }

    /// <summary>RoPE on Q/K: dense-YaRN kernel for gpt-oss, the theta-derived kernel otherwise.</summary>
    private void RecordRopeQk(nint cmdBuf, int layer, int seqLen, int numHeads, int numKvHeads, int headDim)
    {
        if (_gptOss is not null && _ropeYarnInvFreq is not null && !_gptOssDbg.NoYarn)
        {
            _gptOss.RecordRopeYarn(cmdBuf, _state.Q, _state.K, _state.PositionsBuffer, _ropeYarnInvFreq,
                seqLen, numHeads, numKvHeads, headDim, _ropeDim, _ropeVariant == RopeF32Kernel.Variant.NeoX,
                _gptOssDbg.NoYarnMscale ? 1.0f : _ropeYarnMscale);
            return;
        }
        RecordDenseRope(cmdBuf, layer, seqLen, numHeads, numKvHeads, headDim);
    }
    private bool _noTokenEmbed;
    // When non-null, the next Forward seeds HiddenState from these host rows (a previous pipeline
    // stage's output) instead of gathering token embeddings — the resume-from-hidden entry. Set/cleared
    // around the inner Forward by ForwardFromHidden; single-threaded per generation like _currentLora.
    private float[]? _seedHiddenRows;
    // Reused host-visible staging for the seed upload (grows monotonically; lazy).
    private VulkanDevice.Buffer? _seedStaging;

    private readonly float _ropeTheta;
    private readonly int _ropeDim;
    private readonly RopeF32Kernel.Variant _ropeVariant;
    private readonly int _slidingWindow;
    private readonly bool _ownsDevice;

    // LoRA (Phase 4b) — device-side cache of uploaded adapters keyed by
    // ILoraAdapter reference identity. Lazy: zero VRAM when no LoRA Forward
    // is ever invoked. _currentLora is set/cleared in the try/finally
    // surrounding the inner Forward and is checked at every projection
    // site in RecordMatmulWithLora to decide whether to dispatch the
    // LoRA delta on top of the base projection.
    private readonly VulkanLoraAdapterCache _loraCache;

    /// <summary>The adapter-upload cache (test seam: LRU eviction under memory pressure, #2131 review).</summary>
    internal VulkanLoraAdapterCache LoraUploadCacheForTests => _loraCache;

    /// <summary>Prompt length of the device-resident diffusion prompt-KV store (0 before a prefill): lets a test prove a refused adapter prefill left it untouched (#2143 review).</summary>
    internal int DiffusionPromptKvDeviceLenForTests => _pkvStore?.PromptLen ?? 0;
    private VulkanLoraAdapter? _currentLora;

    /// <summary>Test seam (#2359 mutant): turns the dense KV-cache adapter-ownership guard off, so a test can show its refusals disappear with the guard.</summary>
    internal bool LoraOwnershipGuardDisabled { get; set; }

    // Adapters the registry released (#2143, LoraAdapterLifetime): their uploads are dropped at this model's next adapter-capable forward, on its own thread
    // (the cache used to keep every adapter ever used until the model was unloaded).
    private readonly LoraReleaseInbox _loraReleased = new();

    /// <inheritdoc/>
    /// <remarks>#2143: frees what this model staged for adapters the registry released; called by the server under the model's gate when an adapter goes,
    /// so an idle model (or one serving only base requests) does not hold a deleted adapter's device memory.</remarks>
    public void DrainReleasedLoraAdapters() { if (_loraReleased is { IsEmpty: false }) DrainReleasedLora(); }

    private void DrainReleasedLora()
    {
        bool dropped = false;
        while (_loraReleased is not null && _loraReleased.TryTake(out var released))
        {
            if (DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(_loraValidated, released)) _loraValidated = null;
            dropped |= _loraCache.Remove(released) > 0;
        }
        if (dropped) InvalidateKernelCaches();   // a freed buffer handle can be recycled: no descriptor set may still name one
    }

    // Fused LoRA delta-GEMV (single dispatch in place of the four-step
    // matmul(B) → matmul(A) → add → vkCmdCopyBuffer chain). Null when the
    // .spv is missing (older builds); router falls back to the un-fused
    // path. Any rank.
    private readonly LoraDeltaGemvFusedF32Kernel? _loraDeltaGemvFused;

    // Phase 5f — ForwardBatch intra-block matmul fusion scratch. Lazy-allocated
    // on first batched call (zero VRAM cost when only Forward is used). The
    // scratch holds per-seq Q / attention-output staging buffers (attention is
    // dispatched per-seq because each sequence has its own VulkanKvCache + own
    // positionOffset) plus a stacked [N_simple, hidden] last-row buffer + a
    // [N_simple, vocab] batched lm_head output. See ForwardBatch + the
    // VulkanForwardBatchScratch summary for the full data-flow.
    private VulkanForwardBatchScratch? _batchScratch;

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _state.AllocatedBytes + _weights.AllocatedBytes;

    /// <summary>
    /// Diagnostic: number of per-layer routed-MoE dispatches that took the indexed
    /// MMVQ (dp4a) decode fast path (issue #137). Increments once per MoE layer per
    /// S==1 forward when the coalesced quantized expert GEMVs ran; stays 0 when the
    /// scalar indexed kernels served every dispatch (multi-token forwards, missing
    /// kernels/scratch, unsupported bank quant mix, or the
    /// <c>DOTLLM_VULKAN_DISABLE_MOE_MMVQ=1</c> opt-out). Parity tests use it to
    /// assert the path under test actually executed.
    /// </summary>
    public long MoeMmvqDispatchCount { get; private set; }

    /// <summary>Creates a <see cref="VulkanKvCache"/> sized for this model.</summary>
    /// <remarks>
    /// Per-layer geometry comes from the single Core helper
    /// <see cref="KvGeometry.FromConfig(DotLLM.Core.Models.ModelConfig)"/>: uniform <c>NumKvHeads × HeadDim</c> for every
    /// dense/GQA/MoE model, and distinct per-layer strides for Gemma-4 (whose sliding and
    /// global layers carry different KV-head counts AND head dims).
    /// </remarks>
    public VulkanKvCache CreateKvCache(int maxSeqLen)
        => CreateKvCache(maxSeqLen, SupportsCompactSlidingKv);

    /// <summary>
    /// As <see cref="CreateKvCache(int)"/>, choosing whether sliding-window layers keep only their recent rows (issue #1176). Passing
    /// <see langword="false"/> gives the full-length baseline for A/B runs; <see langword="true"/> requires
    /// <see cref="SupportsCompactSlidingKv"/>.
    /// </summary>
    /// <param name="maxSeqLen">Positions the cache holds.</param>
    /// <param name="compactSlidingWindows">Keep only the recent rows of sliding-window layers.</param>
    /// <returns>The cache.</returns>
    public VulkanKvCache CreateKvCache(int maxSeqLen, bool compactSlidingWindows)
        => CreateKvCache(maxSeqLen, compactSlidingWindows, DefaultKvStorage);

    /// <summary>
    /// As <see cref="CreateKvCache(int, bool)"/> with an explicit element format. <see cref="VulkanKvStorage.F32"/> is always available (the A/B
    /// baseline and oracle); <see cref="VulkanKvStorage.F16"/> needs this model's F16-KV attention kernels (<see cref="DefaultKvStorage"/> is F16).
    /// </summary>
    /// <param name="maxSeqLen">Positions the cache holds.</param>
    /// <param name="compactSlidingWindows">Keep only the recent rows of sliding-window layers.</param>
    /// <param name="storage">Element format of the cached rows.</param>
    /// <returns>The cache.</returns>
    public VulkanKvCache CreateKvCache(int maxSeqLen, bool compactSlidingWindows, VulkanKvStorage storage)
    {
        if (storage == VulkanKvStorage.F16 && DefaultKvStorage != VulkanKvStorage.F16)
            throw new NotSupportedException($"{Config.Architecture} has no F16-KV attention kernels on this Vulkan model (DOTLLM_VK_KV=f32, or an architecture without the audit, #1151).");
        if (compactSlidingWindows && !SupportsCompactSlidingKv)
            throw new NotSupportedException($"{Config.Architecture} on this Vulkan model reads cached rows by absolute position; it cannot take a compact sliding-window cache.");
        if (storage == VulkanKvStorage.Tq)
        {
            // #1892: codes + norms only, never a wider copy. Muse Glimmer (#2430) keeps a compact ring of codes and norms on its sliding
            // layers; every other architecture keeps full-length rows (windowed layers still attend only their window).
            var c = _tqKv ?? throw new NotSupportedException("TurboQuant KV needs TryUseInPlaceTurboQuantKv (the codec constants) first.");
            if (compactSlidingWindows && Config.Architecture == DotLLM.Core.Configuration.Architecture.MuseGlimmer)
                return new(_device, KvGeometry.FromConfig(Config, true), maxSeqLen, c.Layout, c.Centroids, c.SignsK, c.SignsV, c.InvSqrtD);
            return new(_device, Config.NumLayers, maxSeqLen, c.Layout, c.Centroids, c.SignsK, c.SignsV, c.InvSqrtD);
        }
        return new(_device, KvGeometry.FromConfig(Config, compactSlidingWindows), maxSeqLen, storage);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Flint only (issue #1176): its every attention read goes through the per-sequence <c>Forward</c>'s
    /// <see cref="VulkanKvCache.RecordUpdate"/> arm, which applies the row base. Other sliding-window architectures here
    /// (Gemma-2/3/4, gpt-oss, Mistral) also reach the fused RoPE+KV write, the batched forward or Gemma-4 shared-KV donors,
    /// which address rows by absolute position. A pipeline stage keeps full rows (its cache slots are stage-local).
    /// </remarks>
    public bool SupportsCompactSlidingKv =>
        Config.Architecture is DotLLM.Core.Configuration.Architecture.Flint or DotLLM.Core.Configuration.Architecture.MuseGlimmer && _firstLayer == 0 && !_headless && !_noTokenEmbed;

    /// <summary>
    /// Creates a GPU-resident Q8_0/Q4_0 quantized KV-cache on this model's device. Pure-quantized
    /// (no FP32 recency window): all tokens are quantized on write, dequantized into a shared FP32
    /// scratch before each attention call. Supports mixed K/V types (e.g. K=Q8_0, V=Q4_0).
    /// </summary>
    public VulkanQuantizedKvCache CreateQuantizedKvCache(
        string spvDir, int maxSeqLen, KvCacheDType keyDType, KvCacheDType valueDType)
        => new(_device, spvDir, Config.NumLayers, Config.NumKvHeads, Config.HeadDim,
               maxSeqLen, keyDType, valueDType);

    /// <summary>
    /// Creates a GPU-resident TurboQuant (MSE-stage) KV-cache on this model's device. The caller
    /// supplies the codec constants (the Vulkan project does not depend on the Engine codec):
    /// <paramref name="centroids"/> (2^mseBits, scaled by 1/√d), per-K/V RHT sign sets (length
    /// headDim, ±1), and <paramref name="invSqrtD"/>. Uniform geometry only (headDim a power of two
    /// ≤ 256); used on the single-sequence autoregressive forward path.
    /// </summary>
    public VulkanTurboQuantKvCache CreateTurboQuantKvCache(
        string spvDir, int maxSeqLen, int mseBits,
        ReadOnlySpan<float> centroids, ReadOnlySpan<float> signsK, ReadOnlySpan<float> signsV, float invSqrtD)
        => new(_device, spvDir, Config.NumLayers, Config.NumKvHeads, Config.HeadDim,
               maxSeqLen, mseBits, centroids, signsK, signsV, invSqrtD);

    /// <summary>
    /// Creates a per-layer MLA (DeepSeek-V2/V3) KV-cache sized for this
    /// model. Throws when the model is not an MLA model (no <c>MlaConfig</c>
    /// at construction).
    /// </summary>
    public MlaVulkanKvCache CreateMlaKvCache(int maxSeqLen)
    {
        if (Config.MlaConfig is null)
            throw new InvalidOperationException(
                "CreateMlaKvCache requires a model with MlaConfig set; this model has none.");
        return new MlaVulkanKvCache(_device, Config.NumLayers, maxSeqLen,
            _mlaNumHeads, _mlaQkNopeHeadDim, _mlaVHeadDim, _mlaQkRopeHeadDim,
            latentDim: _mlaAbsorbed ? Config.MlaConfig.KvLoraRank + _mlaQkRopeHeadDim : 0);
    }

    private VulkanTransformerModel(
        VulkanDevice device, bool ownsDevice,
        ModelConfig config, VulkanWeights weights, TransformerWeights cpuWeights,
        VulkanForwardState state,
        MatMulF32Kernel matmul, MatMulQ8_0Kernel matmulQ8, MatMulQ8_0GemmKernel matmulQ8Gemm,
        MatMulQ8_0GemmCoopmatKernel? matmulQ8GemmCoopmat,
        MatMulQ5_0GemvF32Kernel matmulQ5_0, MatMulQ5_0GemmF32Kernel matmulQ5_0Gemm,
        MatMulQ2KGemvF32Kernel matmulQ2K, MatMulQ2KGemmF32Kernel matmulQ2KGemm,
        MatMulQ3KGemvF32Kernel matmulQ3K, MatMulQ3KGemmF32Kernel matmulQ3KGemm,
        MatMulQ4KGemvF32Kernel matmulQ4K, MatMulQ4KGemmF32Kernel matmulQ4KGemm,
        MatMulQ5KGemvF32Kernel matmulQ5K, MatMulQ5KGemmF32Kernel matmulQ5KGemm,
        MatMulQ6KGemvF32Kernel matmulQ6K, MatMulQ6KGemmF32Kernel matmulQ6KGemm,
        MatMulIq4NlGemvF32Kernel matmulIq4Nl, MatMulIq4NlGemmF32Kernel matmulIq4NlGemm,
        MatMulIq4XsGemvF32Kernel matmulIq4Xs, MatMulIq4XsGemmF32Kernel matmulIq4XsGemm,
        Iq2Codebooks iq2Codebooks,
        MatMulIq2XxsGemvF32Kernel matmulIq2Xxs, MatMulIq2XxsGemmF32Kernel matmulIq2XxsGemm,
        MatMulIq2XsGemvF32Kernel matmulIq2Xs, MatMulIq2XsGemmF32Kernel matmulIq2XsGemm,
        MatMulIq2SGemvF32Kernel matmulIq2S, MatMulIq2SGemmF32Kernel matmulIq2SGemm,
        Iq3Codebooks iq3Codebooks,
        MatMulIq3XxsGemvF32Kernel matmulIq3Xxs, MatMulIq3XxsGemmF32Kernel matmulIq3XxsGemm,
        MatMulIq3SGemvF32Kernel matmulIq3S, MatMulIq3SGemmF32Kernel matmulIq3SGemm,
        MatMulIq1SGemvF32Kernel matmulIq1S, MatMulIq1SGemmF32Kernel matmulIq1SGemm,
        MatMulI2SGemvF32Kernel matmulI2S, MatMulI2SGemmF32Kernel matmulI2SGemm,
        MatMulPQ2_0GemvF32Kernel matmulPQ2_0, MatMulPQ2_0GemmF32Kernel matmulPQ2_0Gemm,
        MatMulPTQ1_0GemvF32Kernel matmulPTQ1_0, MatMulPTQ1_0GemmF32Kernel matmulPTQ1_0Gemm,
        MatMulF16GemvF32Kernel matmulF16, MatMulF16GemmF32Kernel matmulF16Gemm,
        MatMulF16GemmCoopmatKernel? matmulF16GemmCoopmat,
        MatMulBf16GemvF32Kernel matmulBf16, MatMulBf16GemmF32Kernel matmulBf16Gemm,
        RmsNormMatmulQ8_0FusedKernel? rmsnormMatmulQ8Fused,
        RmsNormQuantizeQ8_1FusedKernel? rmsnormQuantQ8Fused,
        SwiGluQuantizeQ8_1FusedKernel? swigluQuantQ8Fused,
        QuantizeQ8_1Kernel? quantizeQ8_1, MatMulQ8_0MmvqKernel? matmulQ8Mmvq,
        MatMulQ8_0MmvqResidualKernel? matmulQ8MmvqResidual,
        MatMulQ8_0MmvqDualKernel? matmulQ8MmvqDual,
        MatMulQ4KMmvqKernel? matmulQ4KMmvq,
        MatMulQ6KMmvqKernel? matmulQ6KMmvq,
        MatMulQ5KMmvqKernel? matmulQ5KMmvq,
        MatMulQ2KMmvqKernel? matmulQ2KMmvq,
        MatMulQ3KMmvqKernel? matmulQ3KMmvq,
        MatMulIq4NlMmvqKernel? matmulIq4NlMmvq,
        MatMulIq4XsMmvqKernel? matmulIq4XsMmvq,
        MatMulIq2XxsMmvqKernel? matmulIq2XxsMmvq,
        MatMulIq2XsMmvqKernel? matmulIq2XsMmvq,
        MatMulIq2SMmvqKernel? matmulIq2SMmvq,
        MatMulIq3XxsMmvqKernel? matmulIq3XxsMmvq,
        MatMulIq3SMmvqKernel? matmulIq3SMmvq,
        MatMulIq1SMmvqKernel? matmulIq1SMmvq,
        QuantizeQ8_1RowsKernel? quantizeQ8_1Rows, MatMulQ8_0MmqKernel? matmulQ8Mmq,
        MatMulQ8_0MmqResidualKernel? matmulQ8MmqResidual,
        MatMulQ4KMmqKernel? matmulQ4KMmq,
        MatMulQ6KMmqKernel? matmulQ6KMmq,
        MatMulQ5KMmqKernel? matmulQ5KMmq,
        MatMulIq4XsMmqKernel? matmulIq4XsMmq,
        MatMulIq4NlMmqKernel? matmulIq4NlMmq,
        MatMulQ2KMmqKernel? matmulQ2KMmq,
        MatMulQ3KMmqKernel? matmulQ3KMmq,
        MatMulIq2XxsMmqKernel? matmulIq2XxsMmq,
        RmsNormF32Kernel rmsnorm, RopeF32Kernel rope, RopeKvWriteF32Kernel? ropeKvWrite,
        AttentionF32Kernel attention, VulkanFlashAttentionF32Kernel? flashAttention,
        VulkanFlashAttentionCoopmatKernel? flashAttentionCoopmat,
        VulkanSplitKvAttentionKernel? splitKvAttention,
        SwiGluF32Kernel swiglu, GeGluTanhF32Kernel? geglu, ReLU2GluF32Kernel? relu2glu,
        ScaleInplaceF32Kernel? embedScale,
        EmbedGatherF32Kernel? embedGatherQ8,
        AddKernel add,
        BiasAddF32Kernel biasAdd,
        AttentionMlaF32Kernel? mlaAttention, RopeMlaF32Kernel? mlaRope, MlaKvSplitF32Kernel? mlaKvSplit,
        MoeTopKSoftmaxF32Kernel? moeTopkSoftmax, MoeIndexedMatmulF32Kernel? moeIndexedMatmul,
        MoeIndexedMatmulQ8_0F32Kernel? moeIndexedMatmulQ8,
        MoeIndexedMatmulQ4_KF32Kernel? moeIndexedMatmulQ4K,
        MoeIndexedMatmulQ5_KF32Kernel? moeIndexedMatmulQ5K,
        MoeIndexedMatmulQ6_KF32Kernel? moeIndexedMatmulQ6K,
        MoeIndexedMatmulQ5_1F32Kernel? moeIndexedMatmulQ5_1,
        MoeIndexedMatmulQ4KMmvqKernel? moeIndexedMatmulQ4KMmvq,
        MoeIndexedMatmulQ5_1MmvqKernel? moeIndexedMatmulQ5_1Mmvq,
        MoeIndexedMatmulQ8_0MmvqKernel? moeIndexedMatmulQ8Mmvq,
        MoeIndexedMatmulTiledF32Kernel? moeIndexedMatmulTiled,
        MoeIndexedLoraDeltaW16Kernel? moeIndexedLoraDelta,
        MoeExpertOffsetsKernel? moeExpertOffsets,
        MoeExpandGroupByExpertF32Kernel? moeExpandGroupByExpert,
        MoeGroupedMatmulF16CoopmatKernel? moeGroupedMatmulF16Coopmat,
        MoeUngroupScatterF32Kernel? moeUngroupScatter,
        MoeWeightedScatterF32Kernel? moeWeightedScatter, MoeBroadcastF32Kernel? moeBroadcast,
        MoeSigmoidGatedAddF32Kernel? moeSigmoidGatedAdd,
        LoraDeltaGemvFusedF32Kernel? loraDeltaGemvFused,
        VulkanDevice.SubmitContext submit,
        GgufFile? gguf,
        float ropeTheta, int ropeDim, RopeF32Kernel.Variant ropeVariant, int slidingWindow,
        int mlaNumHeads, int mlaQkNopeHeadDim, int mlaQkRopeHeadDim, int mlaVHeadDim,
        float mlaScale, float mlaRopeTheta)
    {
        _device = device;
        _ownsDevice = ownsDevice;
        Config = config;
        _weights = weights;
        _cpuWeights = cpuWeights;
        _state = state;
        _matmul = matmul;
        _matmulQ8 = matmulQ8;
        _matmulQ8Gemm = matmulQ8Gemm;
        _matmulQ8GemmCoopmat = matmulQ8GemmCoopmat;
        _matmulQ5_0 = matmulQ5_0;
        _matmulQ5_0Gemm = matmulQ5_0Gemm;
        _matmulQ2K = matmulQ2K;
        _matmulQ2KGemm = matmulQ2KGemm;
        _matmulQ3K = matmulQ3K;
        _matmulQ3KGemm = matmulQ3KGemm;
        _matmulQ4K = matmulQ4K;
        _matmulQ4KGemm = matmulQ4KGemm;
        _matmulQ5K = matmulQ5K;
        _matmulQ5KGemm = matmulQ5KGemm;
        _matmulQ6K = matmulQ6K;
        _matmulQ6KGemm = matmulQ6KGemm;
        _matmulIq4Nl = matmulIq4Nl;
        _matmulIq4NlGemm = matmulIq4NlGemm;
        _matmulIq4Xs = matmulIq4Xs;
        _matmulIq4XsGemm = matmulIq4XsGemm;
        _iq2Codebooks = iq2Codebooks;
        _matmulIq2Xxs = matmulIq2Xxs;
        _matmulIq2XxsGemm = matmulIq2XxsGemm;
        _matmulIq2Xs = matmulIq2Xs;
        _matmulIq2XsGemm = matmulIq2XsGemm;
        _matmulIq2S = matmulIq2S;
        _matmulIq2SGemm = matmulIq2SGemm;
        _iq3Codebooks = iq3Codebooks;
        _matmulIq3Xxs = matmulIq3Xxs;
        _matmulIq3XxsGemm = matmulIq3XxsGemm;
        _matmulIq3S = matmulIq3S;
        _matmulIq3SGemm = matmulIq3SGemm;
        _matmulIq1S = matmulIq1S;
        _matmulIq1SGemm = matmulIq1SGemm;
        _matmulI2S = matmulI2S;
        _matmulI2SGemm = matmulI2SGemm;
        _matmulPQ2_0 = matmulPQ2_0;
        _matmulPQ2_0Gemm = matmulPQ2_0Gemm;
        _matmulPTQ1_0 = matmulPTQ1_0;
        _matmulPTQ1_0Gemm = matmulPTQ1_0Gemm;
        _matmulF16 = matmulF16;
        _matmulF16Gemm = matmulF16Gemm;
        _matmulF16GemmCoopmat = matmulF16GemmCoopmat;
        _matmulBf16 = matmulBf16;
        _matmulBf16Gemm = matmulBf16Gemm;
        _rmsnormMatmulQ8Fused = rmsnormMatmulQ8Fused;
        _rmsnormQuantQ8Fused = rmsnormQuantQ8Fused;
        _swigluQuantQ8Fused = swigluQuantQ8Fused;
        _quantizeQ8_1 = quantizeQ8_1;
        _matmulQ8Mmvq = matmulQ8Mmvq;
        _matmulQ8MmvqResidual = matmulQ8MmvqResidual;
        _matmulQ8MmvqDual = matmulQ8MmvqDual;
        _matmulQ4KMmvq = matmulQ4KMmvq;
        _matmulQ6KMmvq = matmulQ6KMmvq;
        _matmulQ5KMmvq = matmulQ5KMmvq;
        _matmulQ2KMmvq = matmulQ2KMmvq;
        _matmulQ3KMmvq = matmulQ3KMmvq;
        _matmulIq4NlMmvq = matmulIq4NlMmvq;
        _matmulIq4XsMmvq = matmulIq4XsMmvq;
        _matmulIq2XxsMmvq = matmulIq2XxsMmvq;
        _matmulIq2XsMmvq = matmulIq2XsMmvq;
        _matmulIq2SMmvq = matmulIq2SMmvq;
        _matmulIq3XxsMmvq = matmulIq3XxsMmvq;
        _matmulIq3SMmvq = matmulIq3SMmvq;
        _matmulIq1SMmvq = matmulIq1SMmvq;
        _quantizeQ8_1Rows = quantizeQ8_1Rows;
        _matmulQ8Mmq = matmulQ8Mmq;
        _matmulQ8MmqResidual = matmulQ8MmqResidual;
        _matmulQ4KMmq = matmulQ4KMmq;
        _matmulQ6KMmq = matmulQ6KMmq;
        _matmulQ5KMmq = matmulQ5KMmq;
        _matmulIq4XsMmq = matmulIq4XsMmq;
        _matmulIq4NlMmq = matmulIq4NlMmq;
        _matmulQ2KMmq = matmulQ2KMmq;
        _matmulQ3KMmq = matmulQ3KMmq;
        _matmulIq2XxsMmq = matmulIq2XxsMmq;
        _rmsnorm = rmsnorm;
        _rope = rope;
        _ropeKvWrite = ropeKvWrite;
        _attention = attention;
        _flashAttention = flashAttention;
        _flashAttentionCoopmat = flashAttentionCoopmat;
        _splitKvAttention = splitKvAttention;
        _swiglu = swiglu;
        _geglu = geglu;
        _relu2glu = relu2glu;
        _embedScale = embedScale;
        _postNormOnly = config.Architecture == DotLLM.Core.Configuration.Architecture.Olmo2;
        _residualScale = config.ResidualScale ?? 1.0f;
        _logitScale = config.LogitScale ?? 1.0f;
        _museGlimmer = config.MuseGlimmer is not null;
        _logitMultiplier = config.MuseGlimmer?.LogitScale ?? 1.0f;
        _postNormEps = config.MuseGlimmer is not null ? MuseGlimmerConfig.PostNormEpsilon : config.NormEpsilon;
        _embedGatherQ8 = embedGatherQ8;
        _add = add;
        _biasAdd = biasAdd;
        _mlaAttention = mlaAttention;
        _mlaRope = mlaRope;
        _mlaKvSplit = mlaKvSplit;
        _moeTopkSoftmax = moeTopkSoftmax;
        _moeIndexedMatmul = moeIndexedMatmul;
        _moeIndexedMatmulQ8 = moeIndexedMatmulQ8;
        _moeIndexedMatmulQ4K = moeIndexedMatmulQ4K;
        _moeIndexedMatmulQ5K = moeIndexedMatmulQ5K;
        _moeIndexedMatmulQ6K = moeIndexedMatmulQ6K;
        _moeIndexedMatmulQ5_1 = moeIndexedMatmulQ5_1;
        _moeIndexedMatmulQ4KMmvq = moeIndexedMatmulQ4KMmvq;
        _moeIndexedMatmulQ5_1Mmvq = moeIndexedMatmulQ5_1Mmvq;
        _moeIndexedMatmulQ8Mmvq = moeIndexedMatmulQ8Mmvq;
        _moeIndexedMatmulTiled = moeIndexedMatmulTiled;
        _moeIndexedLoraDelta = moeIndexedLoraDelta;
        _moeExpertOffsets = moeExpertOffsets;
        _moeExpandGroupByExpert = moeExpandGroupByExpert;
        _moeGroupedMatmulF16Coopmat = moeGroupedMatmulF16Coopmat;
        _moeUngroupScatter = moeUngroupScatter;
        _moeWeightedScatter = moeWeightedScatter;
        _moeBroadcast = moeBroadcast;
        _moeSigmoidGatedAdd = moeSigmoidGatedAdd;
        _loraDeltaGemvFused = loraDeltaGemvFused;
        _submit = submit;
        _gguf = gguf;
        _ropeTheta = ropeTheta;
        _ropeDim = ropeDim;
        _ropeVariant = ropeVariant;
        _slidingWindow = slidingWindow;
        _mlaNumHeads = mlaNumHeads;
        _mlaQkNopeHeadDim = mlaQkNopeHeadDim;
        _mlaQkRopeHeadDim = mlaQkRopeHeadDim;
        _mlaVHeadDim = mlaVHeadDim;
        _mlaScale = mlaScale;
        _mlaRopeTheta = mlaRopeTheta;
        _loraCache = new VulkanLoraAdapterCache(device);
        _loraSiteContract = LoraSiteContract with { SharedSplit = Math.Max(0, config.Moe?.NumSharedExperts ?? 0) };
    }

    /// <summary>
    /// Loads a model from an opened GGUF file onto a new Vulkan device.
    /// The caller owns the returned model; disposing it tears down the
    /// device, pipelines, and weight buffers.
    /// </summary>
    /// <param name="gguf">Opened GGUF file. Must remain alive for the model's lifetime.</param>
    /// <param name="config">Model configuration extracted from the GGUF metadata.</param>
    /// <param name="spvDir">
    /// Directory containing the compiled Vulkan SPIR-V blobs. When null,
    /// falls back to <c>spv/</c> next to the running assembly (matches the
    /// MSBuild <c>Content</c> copy pattern used by the Vulkan project).
    /// </param>
    public static VulkanTransformerModel LoadFromGguf(GgufFile gguf, ModelConfig config, string? spvDir = null)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);

        config = VulkanTransformerModel.NormalizeMlaCacheForVulkan(config);

        RejectUnsupportedArchitecture(config, allowGptOss: true);

        var device = VulkanDevice.Create();
        try
        {
            spvDir ??= Path.Combine(AppContext.BaseDirectory, "spv");
            // #191/#327: skip the per-expert F32 host dequant of a routed MoE bank when
            // THAT bank would resolve to a supported raw-quant device view anyway (see
            // VulkanWeights.ResolveMoeBankResidency) — mirrors what
            // CudaTransformerModel/CudaPipelineTransformerModel already do unconditionally,
            // but gated here since Vulkan didn't have full K-quant routed-bank coverage
            // until #191. Resolved PER BANK (#327): one unsupported sibling (e.g. a Q5_0
            // down bank) no longer forces every other bank in the model to pay for a host
            // F32 array it will never read.
            // #326: when banks do fall back, say what that will cost and why BEFORE
            // allocating it — otherwise the load exhausts host RAM and reports a bare
            // OutOfMemoryException inside SliceExpertsToF32. The plan accounts for exactly
            // the banks the selector below will NOT skip, so the two agree by construction.
            var moePlan = VulkanWeights.PlanMoeF32HostDequant(device, gguf, config);
            VulkanWeights.ThrowIfMoeF32HostDequantUnaffordable(
                moePlan, VulkanWeights.HostPhysicalMemoryBytes());
            var moeBankResidency = VulkanWeights.ResolveMoeBankResidency(device, gguf, config);
            var cpuWeights = TransformerWeights.LoadFromGguf(gguf, config,
                moeBankSkipSelector: layerIdx => moeBankResidency.TryGetValue(layerIdx, out var r)
                    ? (r.Gate, r.Up, r.Down)
                    : (false, false, false),
                skipMlaF32Dequant: VulkanWeights.PlanMlaAbsorbed(gguf, config),
            skipSharedExpertF32Dequant: VulkanWeights.PlanSharedExpertsPacked(gguf, config),
                allowNvfp4Scales: true, allowGlm4MoeCpu: true, allowMuseGlimmerCpu: true);
            return BuildModel(device, ownsDevice: true, config, cpuWeights, spvDir, gguf);
        }
        catch
        {
            device.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Loads a model onto an existing <see cref="VulkanDevice"/>. The device
    /// is NOT disposed when the model is disposed — the caller retains
    /// ownership. Useful when the device is shared with other Vulkan
    /// components (e.g. a diagnostic hook that wants to launch its own
    /// kernels on the same queue).
    /// </summary>
    public static VulkanTransformerModel LoadFromGguf(
        VulkanDevice device, GgufFile gguf, ModelConfig config, string? spvDir = null)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);

        config = VulkanTransformerModel.NormalizeMlaCacheForVulkan(config);

        RejectUnsupportedArchitecture(config, allowGptOss: true);

        spvDir ??= Path.Combine(AppContext.BaseDirectory, "spv");
        // #191/#327/#326: see the other LoadFromGguf overload's comment.
        var moePlan = VulkanWeights.PlanMoeF32HostDequant(device, gguf, config);
        VulkanWeights.ThrowIfMoeF32HostDequantUnaffordable(
            moePlan, VulkanWeights.HostPhysicalMemoryBytes());
        var moeBankResidency = VulkanWeights.ResolveMoeBankResidency(device, gguf, config);
        var cpuWeights = TransformerWeights.LoadFromGguf(gguf, config,
            moeBankSkipSelector: layerIdx => moeBankResidency.TryGetValue(layerIdx, out var r)
                ? (r.Gate, r.Up, r.Down)
                : (false, false, false),
            skipMlaF32Dequant: VulkanWeights.PlanMlaAbsorbed(gguf, config),
            skipSharedExpertF32Dequant: VulkanWeights.PlanSharedExpertsPacked(gguf, config),
            allowNvfp4Scales: true, allowGlm4MoeCpu: true, allowMuseGlimmerCpu: true);
        return BuildModel(device, ownsDevice: false, config, cpuWeights, spvDir, gguf);
    }

    /// <summary>
    /// Loads a model from a HuggingFace-convention safetensors source onto a
    /// new Vulkan device. Mirrors <see cref="TransformerModel.LoadFromSafetensors(ISafetensorsTensorSource, ModelConfig)"/>
    /// but produces a Vulkan-backed model. Used by tests and tooling that
    /// build synthetic fixtures (no GGUF roundtrip).
    /// </summary>
    public static VulkanTransformerModel LoadFromSafetensors(
        ISafetensorsTensorSource file, ModelConfig config, string? spvDir = null)
    {
        ArgumentNullException.ThrowIfNull(file);
        ArgumentNullException.ThrowIfNull(config);

        config = VulkanTransformerModel.NormalizeMlaCacheForVulkan(config);

        RejectUnsupportedArchitecture(config);

        var device = VulkanDevice.Create();
        try
        {
            spvDir ??= Path.Combine(AppContext.BaseDirectory, "spv");
            var cpuWeights = TransformerWeightsSafetensorsLoader.Load(file, config);
            return BuildModel(device, ownsDevice: true, config, cpuWeights, spvDir, gguf: null);
        }
        catch
        {
            device.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Test-only factory that loads a model from already-built CPU
    /// <see cref="TransformerWeights"/>. Used by parity tests that need to inject
    /// Q8_0 overlays onto <see cref="MoeLayerWeights"/> before the Vulkan upload —
    /// the safetensors loader currently upcasts every MoE projection to F32, so
    /// production code paths can't carry a Q8_0 MoE projection through to Vulkan
    /// without this hook.
    /// </summary>
    internal static VulkanTransformerModel BuildFromPrebuiltWeights(
        VulkanDevice device, ModelConfig config, TransformerWeights cpuWeights, string spvDir,
        int firstLayer = 0, bool skipTokenEmbed = false, bool headless = false)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(cpuWeights);
        ArgumentNullException.ThrowIfNull(spvDir);

        config = VulkanTransformerModel.NormalizeMlaCacheForVulkan(config);

        RejectUnsupportedArchitecture(config);
        return BuildModel(device, ownsDevice: false, config, cpuWeights, spvDir, gguf: null,
            firstLayer: firstLayer, skipTokenEmbed: skipTokenEmbed, headless: headless);
    }

    private static VulkanTransformerModel BuildModel(
        VulkanDevice device, bool ownsDevice, ModelConfig config,
        TransformerWeights cpuWeights, string spvDir, GgufFile? gguf, int firstLayer = 0,
        bool skipTokenEmbed = false, bool headless = false, TensorOverlay? overlayOverride = null)
    {
        // --tensor-overlay (#1706 S3): dense-FFN entries are swapped into the CPU layer structs BEFORE the upload (so they stay packed through
        // VulkanWeights); routed-expert entries are uploaded packed after it (VulkanTernOverlay). Unsupported shapes of model fail loudly.
        var overlay = overlayOverride ?? gguf?.Overlay;
        if (overlay is not null)
        {
            VulkanTernOverlay.ValidateArchitecture(config);
            if (firstLayer != 0 || skipTokenEmbed || headless)
                throw new NotSupportedException("--tensor-overlay is not supported on a pipeline-stage (layer-window) Vulkan model.");
            if (!device.HasIntegerDotProduct || IsMmvqDisabled())
                throw new NotSupportedException("--tensor-overlay (TERN_B64_F16) needs the integer-dot-product (dp4a) path: the device lacks it or DOTLLM_VULKAN_DISABLE_MMVQ is set.");
            overlay.ApplyDenseToLayers(cpuWeights.Layers);
        }

        // The VRAM-trim flags are pipeline-stage roles: a non-first stage never gathers embeddings
        // (skipTokenEmbed) and a non-last stage never runs the final norm + LM head (headless). Both
        // are exercised only through the causal ForwardFromHidden pipeline — the diffusion paths
        // assume a full model.
        if ((headless || skipTokenEmbed) && config.DiffusionConfig is not null)
            throw new NotSupportedException("A trimmed pipeline stage is causal-only (no diffusion).");

        // Dense Gemma-4 (E2B/E4B, #734): PLE inputs are built from token ids for the whole model and shared-KV
        // donors can sit on the other side of a stage boundary, so a layer-split pipeline stage is unsupported.
        int proportionalRopePairs = 0;
        if (config.IsGemma4DensePle)
        {
            if (headless || skipTokenEmbed || firstLayer != 0 || config.NumLayers != cpuWeights.Layers.Length)
                throw new NotSupportedException(
                    "The Gemma-4 dense variant (PLE + shared KV) cannot be split across pipeline stages on Vulkan.");
            if (cpuWeights.RopeFreqFactors is { } rff && config.GlobalHeadDim is int ghd)
            {
                if (rff.Length != ghd / 2)
                    throw new NotSupportedException(
                        $"rope_freqs.weight length {rff.Length} != global head dim / 2 ({ghd / 2}).");
                proportionalRopePairs = DotLLM.Models.Architectures.Gemma4PerLayerInputs.ResolveProportionalRopePairs(rff, ghd);
            }
        }

        // Pipeline parallelism (layer-spanning): this model covers global layers
        // [firstLayer .. firstLayer+config.NumLayers). config.NumLayers is the WINDOW size, so the
        // device weights, the layer loop and the KV cache are all window-local (0-indexed); only the
        // FULL-length CPU-side lookups (cpuWeights.Layers, Config.PerLayerSlidingWindow) are offset by
        // _firstLayer at read time. firstLayer=0 (the default) is the single-device / first-stage case.
        // Q8_0 matrices stay on device as 34-byte blocks — the forward pass
        // below dispatches them through the Q8_0 GEMV / GEMM kernels. Other
        // quant types are still dequantised to FP32 at upload.
        var weights = VulkanWeights.Upload(device, cpuWeights, config.NumLayers, firstLayer: firstLayer,
            skipTokenEmbed: skipTokenEmbed, skipOutputHead: headless, spvDir: spvDir,
            valuePad: config.HasDistinctValueHeadDim ? (config.HeadDim, config.GetValueHeadDim()) : null,
            tokenEmbedOnHost: gguf is not null && EmbedOnHostEligible(cpuWeights, config));

        // MoE detection: any layer with non-null Moe in CPU weights. We
        // don't gate on config.Moe because Mixtral/Qwen-MoE configs may
        // mark "MoE everywhere" while DeepSeek-V2 first_k_dense_replace
        // makes only the tail layers MoE — any-layer check is the
        // conservative trigger.
        bool hasMoe = false;
        int moeNumExperts = 0, moeTopK = 0, moeIntermediate = 0;
        int moeSharedIntermediate = 0, moeNumSharedExperts = 0;
        for (int i = 0; i < config.NumLayers; i++)
        {
            ref readonly var lwTmp = ref cpuWeights.Layers[firstLayer + i];
            if (lwTmp.Moe is not null)
            {
                hasMoe = true;
                moeNumExperts = Math.Max(moeNumExperts, lwTmp.Moe.NumExperts);
                moeTopK = Math.Max(moeTopK, lwTmp.Moe.NumExpertsPerTok);
                moeIntermediate = Math.Max(moeIntermediate, lwTmp.Moe.IntermediateSize);
                if (lwTmp.Moe.HasSharedExpert)
                {
                    moeSharedIntermediate = Math.Max(moeSharedIntermediate, lwTmp.Moe.SharedIntermediateSize);
                    moeNumSharedExperts = Math.Max(moeNumSharedExperts, lwTmp.Moe.NumSharedExperts);
                }
            }
        }

        bool hasMla = config.MlaConfig is not null;
        bool mlaAbsorbed = hasMla && VulkanWeights.UseAbsorbedMla(cpuWeights, firstLayer, config.NumLayers);
        int mlaNumHeads = hasMla ? config.NumAttentionHeads : 0;
        int mlaQkNope = hasMla ? config.MlaConfig!.QkNopeHeadDim : 0;
        int mlaQkRope = hasMla ? config.MlaConfig!.QkRopeHeadDim : 0;
        int mlaVHead = hasMla ? config.MlaConfig!.VHeadDim : 0;
        int mlaQLora = hasMla ? config.MlaConfig!.QLoraRank : 0;
        int mlaKvLora = hasMla ? config.MlaConfig!.KvLoraRank : 0;
        float mlaScale = 0f, mlaRopeTheta = 0f;
        if (hasMla)
        {
            int qkHeadDim = mlaQkNope + mlaQkRope;
            float yarnMul = config.MlaConfig!.ComputeYarnSoftmaxScaleMultiplier();
            mlaScale = yarnMul / MathF.Sqrt(qkHeadDim);
            mlaRopeTheta = config.MlaConfig!.RopeTheta;
        }

        // dp4a MMVQ decode path (issue #46). Quantize the F32 activation to
        // Q8_1 on the device, then run an integer-dot (dotPacked4x8AccSatEXT)
        // GEMV against the int8 Q8_0 weights. Created only when the device
        // advertises VK_KHR_shader_integer_dot_product AND the SPVs are present
        // AND the env-var opt-out is unset. Both null => the router falls back
        // to the F32-in Q8_0 GEMV (MatMulQ8_0Kernel). The activation scratch
        // (Q8_1Xq / Q8_1Xds) is only allocated when both kernels are live.
        QuantizeQ8_1Kernel? quantizeQ8_1 = null;
        MatMulQ8_0MmvqKernel? matmulQ8Mmvq = null;
        MatMulQ8_0MmvqResidualKernel? matmulQ8MmvqResidual = null;
        MatMulQ8_0MmvqDualKernel? matmulQ8MmvqDual = null;
        MatMulQ4KMmvqKernel? matmulQ4KMmvq = null;
        MatMulQ6KMmvqKernel? matmulQ6KMmvq = null;
        MatMulQ5KMmvqKernel? matmulQ5KMmvq = null;
        MatMulQ2KMmvqKernel? matmulQ2KMmvq = null;
        MatMulQ3KMmvqKernel? matmulQ3KMmvq = null;
        MatMulIq4NlMmvqKernel? matmulIq4NlMmvq = null;
        MatMulIq4XsMmvqKernel? matmulIq4XsMmvq = null;
        if (!IsMmvqDisabled() && device.HasIntegerDotProduct)
        {
            quantizeQ8_1 = QuantizeQ8_1Kernel.TryCreate(device, spvDir);
            // K-quant (Q4_K/Q5_K/Q6_K) decode: the dp4a MMVQ kernels lose to the coalesced F32-in GEMVs on AMD (#801).
            bool kQuantMmvq = UseKQuantMmvq(device);
            matmulQ8Mmvq = MatMulQ8_0MmvqKernel.TryCreate(device, spvDir);
            // Residual-fused Q8_0 MMVQ (issue #379) — independent SPV load;
            // missing it just disables the fusion, not the base MMVQ path.
            matmulQ8MmvqResidual = matmulQ8Mmvq is not null
                ? MatMulQ8_0MmvqResidualKernel.TryCreate(device, spvDir)
                : null;
            // Fused dual-output Q8_0 MMVQ (issue #71) — OFF BY DEFAULT. Measured
            // regression (see IsMmvqDualEnabled doc): the gate/up pair already
            // dispatches barrier-free, so collapsing it into one dispatch trades
            // a microsecond-scale CPU launch cost for real GPU-side branch/
            // descriptor overhead — a net loss on RTX 3060. Kept as a tested,
            // documented, opt-in artifact (DOTLLM_VULKAN_MMVQ_DUAL=1) rather than
            // removed, in case it pays off on other hardware.
            matmulQ8MmvqDual = matmulQ8Mmvq is not null && IsMmvqDualEnabled()
                ? MatMulQ8_0MmvqDualKernel.TryCreate(device, spvDir)
                : null;
            // Q4_K MMVQ (issue #52) reuses quantizeQ8_1; it is an independent
            // weight-format path, so a missing Q4_K SPV must not disable Q8_0
            // MMVQ (and vice versa).
            matmulQ4KMmvq = UseQ4KMmvq(device) ? MatMulQ4KMmvqKernel.TryCreate(device, spvDir) : null;
            Console.Error.WriteLine($"[vulkan] Q4_K decode GEMV: {(matmulQ4KMmvq is null ? "F32-in GEMV (MMVQ off)" : matmulQ4KMmvq.KernelName)} (vendor 0x{device.VendorId:X4}, subgroup {device.SubgroupSize})");
            // Q6_K / Q5_K MMVQ (issue #338), Q2_K / Q3_K MMVQ (issue #339) — same
            // independent-path policy.
            matmulQ6KMmvq = kQuantMmvq ? MatMulQ6KMmvqKernel.TryCreate(device, spvDir) : null;
            matmulQ5KMmvq = kQuantMmvq ? MatMulQ5KMmvqKernel.TryCreate(device, spvDir) : null;
            matmulQ2KMmvq = MatMulQ2KMmvqKernel.TryCreate(device, spvDir);
            matmulQ3KMmvq = MatMulQ3KMmvqKernel.TryCreate(device, spvDir);
            // IQ4_NL / IQ4_XS MMVQ (issue #339) — codebook-lookup quants.
            matmulIq4NlMmvq = MatMulIq4NlMmvqKernel.TryCreate(device, spvDir);
            matmulIq4XsMmvq = MatMulIq4XsMmvqKernel.TryCreate(device, spvDir);
            // The activation quantizer is shared. Keep it alive if ANY MMVQ
            // weight kernel is present; tear the whole path down only when the
            // quantizer is missing or no weight kernel loaded.
            if (quantizeQ8_1 is null
                || (matmulQ8Mmvq is null && matmulQ4KMmvq is null
                    && matmulQ6KMmvq is null && matmulQ5KMmvq is null
                    && matmulQ2KMmvq is null && matmulQ3KMmvq is null
                    && matmulIq4NlMmvq is null && matmulIq4XsMmvq is null))
            {
                quantizeQ8_1?.Dispose();
                matmulQ8Mmvq?.Dispose();
                matmulQ8MmvqResidual?.Dispose();
                matmulQ8MmvqDual?.Dispose();
                matmulQ4KMmvq?.Dispose();
                matmulQ6KMmvq?.Dispose();
                matmulQ5KMmvq?.Dispose();
                matmulQ2KMmvq?.Dispose();
                matmulQ3KMmvq?.Dispose();
                matmulIq4NlMmvq?.Dispose();
                matmulIq4XsMmvq?.Dispose();
                quantizeQ8_1 = null;
                matmulQ8Mmvq = null;
                matmulQ8MmvqResidual = null;
                matmulQ8MmvqDual = null;
                matmulQ4KMmvq = null;
                matmulQ6KMmvq = null;
                matmulQ5KMmvq = null;
                matmulQ2KMmvq = null;
                matmulQ3KMmvq = null;
                matmulIq4NlMmvq = null;
                matmulIq4XsMmvq = null;
            }
        }
        // The decode activation scratch (Q8_1Xq/Xds) is shared by all MMVQ
        // weight paths; allocate it when the quantizer plus at least one weight
        // kernel are live.
        bool mmvqEnabled = quantizeQ8_1 is not null
            && (matmulQ8Mmvq is not null || matmulQ4KMmvq is not null
                || matmulQ6KMmvq is not null || matmulQ5KMmvq is not null
                || matmulQ2KMmvq is not null || matmulQ3KMmvq is not null
                || matmulIq4NlMmvq is not null || matmulIq4XsMmvq is not null);

        // dp4a MMQ prefill path (issue #50). The compute-bound seqLen>1 analogue
        // of MMVQ: quantize the F32 activation B-matrix to Q8_1 row-wise, then
        // run an integer-dot (dotPacked4x8AccSatEXT) GEMM against the int8 Q8_0
        // weights instead of the dequant→FP GEMM. Same gate as MMVQ (device
        // integer-dot support + SPVs present) plus its own env-var opt-out. Both
        // null => the router falls back to the coopmat / scalar Q8_0 GEMM.
        QuantizeQ8_1RowsKernel? quantizeQ8_1Rows = null;
        MatMulQ8_0MmqKernel? matmulQ8Mmq = null;
        MatMulQ8_0MmqResidualKernel? matmulQ8MmqResidual = null;
        MatMulQ4KMmqKernel? matmulQ4KMmq = null;
        MatMulQ6KMmqKernel? matmulQ6KMmq = null;
        MatMulQ5KMmqKernel? matmulQ5KMmq = null;
        MatMulIq4XsMmqKernel? matmulIq4XsMmq = null;
        MatMulIq4NlMmqKernel? matmulIq4NlMmq = null;
        MatMulQ2KMmqKernel? matmulQ2KMmq = null;
        MatMulQ3KMmqKernel? matmulQ3KMmq = null;
        if (!IsMmqDisabled() && device.HasIntegerDotProduct)
        {
            quantizeQ8_1Rows = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir);
            if (quantizeQ8_1Rows is not null)
            {
                // Each MMQ weight format is independent; they all share the one
                // row-wise Q8_1 activation quantizer. Keep the quantizer if any
                // MMQ kernel loaded (issue #340 adds Q4_K alongside Q8_0).
                matmulQ8Mmq = MatMulQ8_0MmqKernel.TryCreate(device, spvDir);
                // Residual-fused Q8_0 MMQ (issue #379) — independent SPV load;
                // missing it just disables the fusion, not the base MMQ path.
                matmulQ8MmqResidual = matmulQ8Mmq is not null
                    ? MatMulQ8_0MmqResidualKernel.TryCreate(device, spvDir)
                    : null;
                matmulQ4KMmq = MatMulQ4KMmqKernel.TryCreate(device, spvDir);
                if (matmulQ4KMmq is not null)
                    Console.Error.WriteLine($"[vulkan] Q4_K dp4a prefill GEMM: {matmulQ4KMmq.ShaderName} (vendor 0x{device.VendorId:X4}; {MatMulQ4KMmqKernel.L128EnvVar}=0/1 overrides)");
                matmulQ6KMmq = MatMulQ6KMmqKernel.TryCreate(device, spvDir);
                matmulQ5KMmq = MatMulQ5KMmqKernel.TryCreate(device, spvDir);
                matmulIq4XsMmq = MatMulIq4XsMmqKernel.TryCreate(device, spvDir);
                matmulIq4NlMmq = MatMulIq4NlMmqKernel.TryCreate(device, spvDir);
                matmulQ2KMmq = MatMulQ2KMmqKernel.TryCreate(device, spvDir);
                matmulQ3KMmq = MatMulQ3KMmqKernel.TryCreate(device, spvDir);
                if (matmulQ8Mmq is null && matmulQ4KMmq is null && matmulQ6KMmq is null
                    && matmulQ5KMmq is null && matmulIq4XsMmq is null && matmulIq4NlMmq is null
                    && matmulQ2KMmq is null && matmulQ3KMmq is null)
                {
                    quantizeQ8_1Rows.Dispose();
                    quantizeQ8_1Rows = null;
                }
            }
        }
        // The prefill MMQ activation scratch (Q8_1XqRows / Q8_1XdsRows) shares
        // the mmvqEnabled allocation gate — both pairs need the same device
        // integer-dot support. Enable the rows scratch when any MMQ path is live.
        bool mmqEnabled = quantizeQ8_1Rows is not null
            && (matmulQ8Mmq is not null || matmulQ4KMmq is not null || matmulQ6KMmq is not null
                || matmulQ5KMmq is not null || matmulIq4XsMmq is not null
                || matmulIq4NlMmq is not null || matmulQ2KMmq is not null || matmulQ3KMmq is not null);

        // Gemma-4 has a dual head dim (sliding 256 / global 512) and dual KV-head
        // count (sliding 8 / global 2). Size the Q/K/V/AttnOutput scratch for the
        // MAX over the two so global layers fit; the matmul writes each layer's
        // actual (smaller-or-equal) packed dims and the attention/rope kernels
        // use the per-layer dims. No-op for non-Gemma-4 (global dims null → max
        // with 0 = the base dim).
        int stateHeadDim = Math.Max(config.HeadDim, config.GlobalHeadDim ?? 0);
        int stateKvHeads = Math.Max(config.NumKvHeads, config.NumGlobalKvHeads ?? 0);
        var state = new VulkanForwardState(device,
            config.HiddenSize, config.NumAttentionHeads, stateKvHeads,
            stateHeadDim, config.IntermediateSize, config.VocabSize,
            initialSeqLen: 1,
            mlaNumHeads: mlaNumHeads,
            mlaQkNopeHeadDim: mlaQkNope,
            mlaQkRopeHeadDim: mlaQkRope,
            mlaVHeadDim: mlaVHead,
            mlaQLoraRank: mlaQLora,
            mlaKvLoraRank: mlaKvLora,
            mlaAbsorbed: mlaAbsorbed,
            moeNumExperts: moeNumExperts,
            moeTopK: moeTopK,
            moeIntermediateSize: moeIntermediate,
            moeSharedIntermediateSize: moeSharedIntermediate,
            moeNumSharedExperts: moeNumSharedExperts,
            // The forward state's mmvqEnabled gate allocates BOTH the decode
            // (Q8_1Xq/Xds) and prefill (Q8_1XqRows/XdsRows) activation scratch.
            // Enable it when either the decode MMVQ or prefill MMQ path is live.
            mmvqEnabled: mmvqEnabled || mmqEnabled,
            gemma4DualFfn: config.Gemma4DualFfn);

        var matmul = MatMulF32Kernel.Create(device, spvDir);
        var matmulQ8 = MatMulQ8_0Kernel.Create(device, spvDir);
        var matmulQ8Gemm = MatMulQ8_0GemmKernel.Create(device, spvDir);
        // Q5_0 GEMV + GEMM (#344) — makes the Q5_0 device-resident upload path
        // reachable. Always created; the dispatcher routes per device-side
        // QuantizationType.
        var matmulQ5_0 = MatMulQ5_0GemvF32Kernel.Create(device, spvDir);
        var matmulQ5_0Gemm = MatMulQ5_0GemmF32Kernel.Create(device, spvDir);
        // Q2_K + Q3_K GEMV + GEMM — completes the K-quant family on Vulkan.
        // Always created; the dispatcher routes per device-side QuantizationType.
        var matmulQ2K = MatMulQ2KGemvF32Kernel.Create(device, spvDir);
        var matmulQ2KGemm = MatMulQ2KGemmF32Kernel.Create(device, spvDir);
        var matmulQ3K = MatMulQ3KGemvF32Kernel.Create(device, spvDir);
        var matmulQ3KGemm = MatMulQ3KGemmF32Kernel.Create(device, spvDir);
        // Q4_K_M GEMV + GEMM — Phase 1 of K-quant work. Always created; the
        // RecordMatmul dispatcher routes per device-side QuantizationType.
        var matmulQ4K = MatMulQ4KGemvF32Kernel.Create(device, spvDir);
        var matmulQ4KGemm = MatMulQ4KGemmF32Kernel.Create(device, spvDir);
        // Q5_K_M GEMV + GEMM — Phase 1 sibling of Q4_K. Always created.
        var matmulQ5K = MatMulQ5KGemvF32Kernel.Create(device, spvDir);
        var matmulQ5KGemm = MatMulQ5KGemmF32Kernel.Create(device, spvDir);
        // Q6_K_M GEMV + GEMM — Phase 1 sibling of Q4_K / Q5_K. Always created.
        var matmulQ6K = MatMulQ6KGemvF32Kernel.Create(device, spvDir);
        var matmulQ6KGemm = MatMulQ6KGemmF32Kernel.Create(device, spvDir);
        // IQ4_NL / IQ4_XS GEMV + GEMM — IQ-family follow-up. Always created;
        // dispatcher routes per device-side QuantizationType. Most-used IQ
        // quants in production (Llama-3.1 / Qwen2.5 IQ4_XS).
        var matmulIq4Nl = MatMulIq4NlGemvF32Kernel.Create(device, spvDir);
        var matmulIq4NlGemm = MatMulIq4NlGemmF32Kernel.Create(device, spvDir);
        var matmulIq4Xs = MatMulIq4XsGemvF32Kernel.Create(device, spvDir);
        var matmulIq4XsGemm = MatMulIq4XsGemmF32Kernel.Create(device, spvDir);
        // IQ2 (XXS / XS / S) GEMV + GEMM — IQ-family follow-up. Always
        // created. Codebooks (3 grid SSBOs + ksigns) uploaded once and
        // shared across all 6 IQ2 matmul kernels.
        var iq2Codebooks = Iq2Codebooks.Create(device);
        // dp4a MMVQ decode path for the IQ codebook quants (issue #339). Reuses the
        // shared codebooks + the Q8_1 activation scratch (allocated above whenever any
        // K-quant MMVQ kernel is live). null when integer-dot is unavailable / SPV
        // missing / env opt-out → RecordMatmul falls back to the F32-in GEMV.
        var matmulIq2XxsMmvq = IsMmvqDisabled() ? null : MatMulIq2XxsMmvqKernel.TryCreate(device, spvDir, iq2Codebooks);
        // IQ2_XXS MMQ is opt-in (off by default) — driver-faults at scale on gfx1151; see
        // IsIq2XxsMmqEnabled. Default path: dequant→F32 GEMM (matmulIq2XxsGemm below).
        var matmulIq2XxsMmq  = (IsMmqDisabled() || !IsIq2XxsMmqEnabled()) ? null : MatMulIq2XxsMmqKernel.TryCreate(device, spvDir, iq2Codebooks);
        var matmulIq2XsMmvq  = IsMmvqDisabled() ? null : MatMulIq2XsMmvqKernel.TryCreate(device, spvDir, iq2Codebooks);
        var matmulIq2SMmvq   = IsMmvqDisabled() ? null : MatMulIq2SMmvqKernel.TryCreate(device, spvDir, iq2Codebooks);
        var matmulIq2Xxs     = MatMulIq2XxsGemvF32Kernel.CreateWithCodebooks(device, spvDir, iq2Codebooks);
        var matmulIq2XxsGemm = MatMulIq2XxsGemmF32Kernel.CreateWithCodebooks(device, spvDir, iq2Codebooks);
        var matmulIq2Xs      = MatMulIq2XsGemvF32Kernel.CreateWithCodebooks(device, spvDir, iq2Codebooks);
        var matmulIq2XsGemm  = MatMulIq2XsGemmF32Kernel.CreateWithCodebooks(device, spvDir, iq2Codebooks);
        var matmulIq2S       = MatMulIq2SGemvF32Kernel.CreateWithCodebooks(device, spvDir, iq2Codebooks);
        var matmulIq2SGemm   = MatMulIq2SGemmF32Kernel.CreateWithCodebooks(device, spvDir, iq2Codebooks);
        var iq3Codebooks = Iq3Codebooks.Create(device);
        var matmulIq3XxsMmvq = IsMmvqDisabled() ? null : MatMulIq3XxsMmvqKernel.TryCreate(device, spvDir, iq3Codebooks);
        var matmulIq3Xxs     = MatMulIq3XxsGemvF32Kernel.CreateWithCodebooks(device, spvDir, iq3Codebooks);
        var matmulIq3XxsGemm = MatMulIq3XxsGemmF32Kernel.CreateWithCodebooks(device, spvDir, iq3Codebooks);
        var matmulIq3SMmvq   = IsMmvqDisabled() ? null : MatMulIq3SMmvqKernel.TryCreate(device, spvDir, iq3Codebooks);
        var matmulIq3S       = MatMulIq3SGemvF32Kernel.CreateWithCodebooks(device, spvDir, iq3Codebooks);
        var matmulIq3SGemm   = MatMulIq3SGemmF32Kernel.CreateWithCodebooks(device, spvDir, iq3Codebooks);
        // IQ1_S GEMV + GEMM — smallest GGUF quant (~1.5-1.7 bpw). Always
        // created; closes the IQ-family Vulkan matmul coverage.
        var matmulIq1SMmvq = IsMmvqDisabled() ? null : MatMulIq1SMmvqKernel.TryCreate(device, spvDir);
        var matmulIq1S = MatMulIq1SGemvF32Kernel.Create(device, spvDir);
        var matmulIq1SGemm = MatMulIq1SGemmF32Kernel.Create(device, spvDir);
        // I2_S GEMV + GEMM — BitNet b1.58 ternary. Always created; the dispatcher
        // routes per device-side QuantizationType.
        var matmulI2S = MatMulI2SGemvF32Kernel.Create(device, spvDir);
        var matmulI2SGemm = MatMulI2SGemmF32Kernel.Create(device, spvDir);
        // PQ2_0 GEMV + GEMM — PrismML Bonsai ternary. Always created; the
        // dispatcher routes per device-side QuantizationType. The GEMM variant is
        // chosen per device by PQ2_0GemmVariant.SelectFor: the wave32-pinned coopmat
        // kernel where VK_KHR_cooperative_matrix and a pinnable compute subgroup size
        // are both available (1.81-2.15x over register-blocked on gfx1151, #236),
        // the 64-thread coopmat kernel where the pin is not available, and #233's
        // register-blocked F32 kernel everywhere else.
        var matmulPQ2_0 = MatMulPQ2_0GemvF32Kernel.Create(device, spvDir);
        var matmulPQ2_0Gemm = MatMulPQ2_0GemmF32Kernel.Create(device, spvDir);
        var matmulPTQ1_0 = MatMulPTQ1_0GemvF32Kernel.Create(device, spvDir);
        var matmulPTQ1_0Gemm = MatMulPTQ1_0GemmF32Kernel.Create(device, spvDir);
        // F16 / BF16 native matmul kernels — Phase 8. Always created; the
        // dispatcher routes per device-side QuantizationType. The F16 GEMM
        // coopmat path is opportunistic (null on devices without coopmat).
        var matmulF16 = MatMulF16GemvF32Kernel.Create(device, spvDir);
        var matmulF16Gemm = MatMulF16GemmF32Kernel.Create(device, spvDir);
        MatMulF16GemmCoopmatKernel? matmulF16GemmCoopmat = null;
        if (device.HasCooperativeMatrix)
        {
            try { matmulF16GemmCoopmat = MatMulF16GemmCoopmatKernel.Create(device, spvDir); }
            catch (InvalidOperationException) { /* No usable F16 tile shape; stay on scalar. */ }
        }
        var matmulBf16 = MatMulBf16GemvF32Kernel.Create(device, spvDir);
        var matmulBf16Gemm = MatMulBf16GemmF32Kernel.Create(device, spvDir);
        // Optional coopmat prefill GEMM — 3.8× over scalar on AMD RDNA3.5 at
        // Llama-3 4096² N=64. Null on devices without KHR_cooperative_matrix;
        // router falls back to the scalar GEMM. Tolerance: abs 5e-3 / rel 5e-3
        // end-to-end (looser than the 1e-4 / 1e-3 of the scalar path because
        // KHR_coopmat only offers F16 operands — see the coopmat kernel tests).
        MatMulQ8_0GemmCoopmatKernel? matmulQ8GemmCoopmat = null;
        if (device.HasCooperativeMatrix)
        {
            try { matmulQ8GemmCoopmat = MatMulQ8_0GemmCoopmatKernel.Create(device, spvDir); }
            catch (InvalidOperationException) { /* Kernel threw: no usable tile shape. Stay on scalar. */ }
        }
        // Optional decode-path fusion of rmsnorm + Q8_0 GEMV. Older builds
        // without the fused SPV stay working — TryCreate returns null and
        // the router falls back to the standalone pair.
        RmsNormMatmulQ8_0FusedKernel? rmsnormMatmulQ8Fused =
            RmsNormMatmulQ8_0FusedKernel.TryCreate(device, spvDir);

        // Fused rmsnorm + Q8_1 activation quantize for the decode MMVQ shared
        // groups (issue #145): removes one dispatch + one barrier per group
        // (2/layer). Only useful when the Q8_0 shared-group MMVQ path is live;
        // requires subgroup arithmetic so its reduction is bit-identical to the
        // standalone rmsnorm_f32_sg the fallback path uses (honour the same
        // force-shared-reduce test hook). Opt-out:
        // DOTLLM_VULKAN_DISABLE_FUSED_RMSNORM_QUANT=1.
        RmsNormQuantizeQ8_1FusedKernel? rmsnormQuantQ8Fused = null;
        if (quantizeQ8_1 is not null && matmulQ8Mmvq is not null
            && !RmsNormF32Kernel.IsForceSharedReduce()
            && Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DISABLE_FUSED_RMSNORM_QUANT") != "1")
        {
            rmsnormQuantQ8Fused = RmsNormQuantizeQ8_1FusedKernel.TryCreate(device, spvDir);
        }

        // Fused SwiGLU + Q8_1 activation quantize for the down_proj decode MMVQ
        // GEMV (issue #71): removes one dispatch + one barrier per dense-FFN
        // decode layer (SwiGLU -> quantize collapses into one dispatch; the
        // barrier before the MMVQ GEMV itself still stands). No subgroup
        // reduction needed (SwiGLU is pointwise), so no HasSubgroupArithmetic
        // gate. Opt-out: DOTLLM_VULKAN_DISABLE_FUSED_SWIGLU_QUANT=1.
        SwiGluQuantizeQ8_1FusedKernel? swigluQuantQ8Fused = null;
        if (quantizeQ8_1 is not null && matmulQ8Mmvq is not null
            && Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DISABLE_FUSED_SWIGLU_QUANT") != "1")
        {
            swigluQuantQ8Fused = SwiGluQuantizeQ8_1FusedKernel.TryCreate(device, spvDir);
        }

        var rmsnorm = RmsNormF32Kernel.Create(device, spvDir);
        var rope = RopeF32Kernel.Create(device, spvDir);
        // Optional fused RoPE + KV-cache-write (issue #380). Null on SPV dirs predating
        // this kernel — router falls back to the standalone (rope + RecordUpdate) pair.
        var ropeKvWrite = RopeKvWriteF32Kernel.TryCreate(device, spvDir);
        var attention = AttentionF32Kernel.Create(device, spvDir);
        // Optional Flash-Attention kernel for the GQA prefill path. Disabled by
        // env-var opt-out, by missing SPV (older builds), or when the model's
        // head_dim exceeds the shader bound — every gate falls back to the
        // legacy per-token attention kernel.
        // Issue #441: every gate below now reports itself. The head-dim gate used to be silent,
        // which is how a headDim-256 model spent ~20 % of its prefill on the per-token kernel
        // without anything saying so.
        VulkanFlashAttentionF32Kernel? flashAttention =
            VulkanAttentionFallbackDiagnostics.CreatePrefillFlashAttention(
                device, spvDir, Math.Max(config.HeadDim, config.GlobalHeadDim ?? 0), "VulkanTransformerModel");
        // Cooperative-matrix FA prefill kernel (issue #149) — preferred over the
        // scalar FA shader when the device has the 16x16x16 f16->f32 subgroup
        // tile (llama.cpp's FA_COOPMAT1 path). Kill-switch:
        // DOTLLM_VULKAN_DISABLE_COOPMAT_ATTENTION=1 (falls back to the scalar
        // FA kernel above; the AMD LLPC compiler has miscompiled complex
        // shaders before — see the IQ2_XXS MMQ history).
        VulkanFlashAttentionCoopmatKernel? flashAttentionCoopmat =
            IsFlashAttentionDisabled() || IsCoopmatAttentionDisabled()
                || config.HeadDim > VulkanFlashAttentionCoopmatKernel.WideMaxHeadDim
                ? null
                : VulkanFlashAttentionCoopmatKernel.TryCreate(device, spvDir);
        // #914: head_dim 129..256 models (Gemma-2/3/4 sliding layers) use the hi/lo-split hd256 pipeline (#685). Keep the kernel only
        // when this instance can dispatch the model's head_dim (an older SPV cache without the hd256 shader stays on scalar FA).
        if (flashAttentionCoopmat is not null && config.HeadDim > flashAttentionCoopmat.SupportedMaxHeadDim)
        {
            flashAttentionCoopmat.Dispose();
            flashAttentionCoopmat = null;
        }
        // Optional split-KV (Flash-Decoding) kernel for the decode path
        // (seqQ == 1). Disabled by env-var opt-out or missing SPV (older
        // builds); only seqKv <= 16 decode still routes to the per-token kernel
        // (issue #331 — NOT "everything below 256", see DisableSplitDecodeEnvVar).
        VulkanSplitKvAttentionKernel? splitKvAttention =
            IsSplitDecodeDisabled() || config.HeadDim > VulkanSplitKvAttentionKernel.MaxHeadDim
                ? null
                : VulkanSplitKvAttentionKernel.TryCreate(device, spvDir);
        var swiglu = SwiGluF32Kernel.Create(device, spvDir);
        // Gemma GeGLU-tanh FFN activation — created only for GELUTanh models so
        // the SwiGLU path stays untouched. The embedding-scale kernel is
        // created only when Config.EmbeddingScale is set (Gemma sqrt(hidden)).
        GeGluTanhF32Kernel? geglu =
            config.ActivationFunction == ActivationFunction.GELUTanh
                ? GeGluTanhF32Kernel.Create(device, spvDir)
                : null;
        // BitNet gated squared-ReLU FFN activation — created only for ReluSquared
        // models so the SwiGLU/GeGLU paths stay untouched.
        ReLU2GluF32Kernel? relu2glu =
            config.ActivationFunction == ActivationFunction.ReluSquared
                ? ReLU2GluF32Kernel.Create(device, spvDir)
                : null;
        // Also created for the Granite residual multiplier (scales each sublayer output in place before the
        // residual add) — same generic scalar-multiply kernel.
        ScaleInplaceF32Kernel? embedScale =
            (config.EmbeddingScale is float es && es != 1.0f) || (config.ResidualScale is float rs && rs != 1.0f)
                ? ScaleInplaceF32Kernel.Create(device, spvDir)
                : null;
        // Device-resident Q8_0 embedding gather (issue #352) — created only when
        // the upload actually kept the table quantized, so a model whose embed
        // was widened (or stubbed for a pipeline stage) keeps the F32 copy path.
        EmbedGatherF32Kernel? embedGatherQ8 =
            weights.TokenEmbedDeviceQuantType != QuantizationType.F32
                ? EmbedGatherF32Kernel.Create(device, spvDir, weights.TokenEmbedDeviceQuantType)
                : null;
        var add = AddKernel.Create(device, spvDir);
        var biasAdd = BiasAddF32Kernel.Create(device, spvDir);

        AttentionMlaF32Kernel? mlaAttention = null;
        RopeMlaF32Kernel? mlaRope = null;
        MlaKvSplitF32Kernel? mlaKvSplit = null;
        if (hasMla)
        {
            mlaAttention = AttentionMlaF32Kernel.Create(device, spvDir);
            mlaRope = RopeMlaF32Kernel.Create(device, spvDir);
            // YaRN-ramped decoupled rope (#1278): the CPU path rotates DeepSeek-V2/V3 with the ramped table.
            mlaRope.Yarn = MlaYarnRope.From(config.MlaConfig, config.MlaConfig!.QkRopeHeadDim, config.MlaConfig.RopeTheta);
            mlaKvSplit = MlaKvSplitF32Kernel.Create(device, spvDir);
        }

        MoeTopKSoftmaxF32Kernel? moeTopkSoftmax = null;
        MoeIndexedMatmulF32Kernel? moeIndexedMatmul = null;
        MoeIndexedMatmulQ8_0F32Kernel? moeIndexedMatmulQ8 = null;
        MoeIndexedMatmulQ4_KF32Kernel? moeIndexedMatmulQ4K = null;
        MoeIndexedMatmulQ5_KF32Kernel? moeIndexedMatmulQ5K = null;
        MoeIndexedMatmulQ6_KF32Kernel? moeIndexedMatmulQ6K = null;
        MoeIndexedMatmulQ5_1F32Kernel? moeIndexedMatmulQ5_1 = null;
        MoeIndexedMatmulQ4KMmvqKernel? moeIndexedMatmulQ4KMmvq = null;
        MoeIndexedMatmulQ5_1MmvqKernel? moeIndexedMatmulQ5_1Mmvq = null;
        MoeIndexedMatmulQ8_0MmvqKernel? moeIndexedMatmulQ8Mmvq = null;
        MoeIndexedMatmulTiledF32Kernel? moeIndexedMatmulTiled = null;
        MoeIndexedLoraDeltaW16Kernel? moeIndexedLoraDelta = null;
        MoeExpertOffsetsKernel? moeExpertOffsets = null;
        MoeExpandGroupByExpertF32Kernel? moeExpandGroupByExpert = null;
        MoeGroupedMatmulF16CoopmatKernel? moeGroupedMatmulF16Coopmat = null;
        MoeUngroupScatterF32Kernel? moeUngroupScatter = null;
        MoeWeightedScatterF32Kernel? moeWeightedScatter = null;
        MoeBroadcastF32Kernel? moeBroadcast = null;
        MoeSigmoidGatedAddF32Kernel? moeSigmoidGatedAdd = null;
        if (hasMoe)
        {
            moeTopkSoftmax = MoeTopKSoftmaxF32Kernel.Create(device, spvDir);
            moeIndexedMatmul = MoeIndexedMatmulF32Kernel.Create(device, spvDir);
            moeIndexedMatmulQ8 = MoeIndexedMatmulQ8_0F32Kernel.Create(device, spvDir);
            // K-quant indexed-expert matmul kernels: needed both by Gemma-4's fused
            // quantized MoE path (Q4_K gate/up) and the generic DeepSeek/Mixtral/
            // Qwen-MoE routed-bank K-quant raw-view path (#191). Created
            // unconditionally whenever the model has MoE layers — previously Q4_K
            // was only ever instantiated under Gemma4DualFfn, so the generic
            // dispatcher's Q4_K branch threw for every non-Gemma4 model whose
            // routed banks resolved to Q4_K.
            moeIndexedMatmulQ4K = MoeIndexedMatmulQ4_KF32Kernel.Create(device, spvDir);
            moeIndexedMatmulQ5K = MoeIndexedMatmulQ5_KF32Kernel.Create(device, spvDir);
            moeIndexedMatmulQ6K = MoeIndexedMatmulQ6_KF32Kernel.Create(device, spvDir);
            if (config.Gemma4DualFfn)
            {
                // Gemma-4's quantized down-projection bank is Q5_1 (a legacy quant,
                // not a K-quant) — stays Gemma4-specific.
                moeIndexedMatmulQ5_1 = MoeIndexedMatmulQ5_1F32Kernel.Create(device, spvDir);
                // Indexed MMVQ decode variants (issue #137): dp4a + coalesced
                // subgroup-per-cell reads for the S==1 expert GEMVs. TryCreate
                // self-gates on device integer-dot support; env opt-out shares
                // the dense-MMVQ A/B switch plus a dedicated MoE toggle.
                if (!IsMmvqDisabled() && !IsMoeMmvqDisabled())
                {
                    moeIndexedMatmulQ4KMmvq = MoeIndexedMatmulQ4KMmvqKernel.TryCreate(device, spvDir);
                    moeIndexedMatmulQ5_1Mmvq = MoeIndexedMatmulQ5_1MmvqKernel.TryCreate(device, spvDir);
                    moeIndexedMatmulQ8Mmvq = MoeIndexedMatmulQ8_0MmvqKernel.TryCreate(device, spvDir);
                }
            }
            moeIndexedMatmulTiled = MoeIndexedMatmulTiledF32Kernel.Create(device, spvDir);
            moeIndexedLoraDelta = MoeIndexedLoraDeltaW16Kernel.Create(device, spvDir);
            moeExpertOffsets = MoeExpertOffsetsKernel.Create(device, spvDir);
            moeExpandGroupByExpert = MoeExpandGroupByExpertF32Kernel.Create(device, spvDir);
            if (device.HasCooperativeMatrix)
            {
                try { moeGroupedMatmulF16Coopmat = MoeGroupedMatmulF16CoopmatKernel.Create(device, spvDir); }
                catch (InvalidOperationException) { /* Stay on indexed MoE when no usable coopmat tile is exposed. */ }
            }
            moeUngroupScatter = MoeUngroupScatterF32Kernel.Create(device, spvDir);
            moeWeightedScatter = MoeWeightedScatterF32Kernel.Create(device, spvDir);
            moeBroadcast = MoeBroadcastF32Kernel.Create(device, spvDir);
            moeSigmoidGatedAdd = MoeSigmoidGatedAddF32Kernel.Create(device, spvDir);
        }

        // Optional fused LoRA delta-GEMV — TryCreate so older builds without
        // the .spv blob fall back to the un-fused 4-dispatch path. Always
        // attempted (no MoE/MLA gating) because LoRA can target any standard
        // q/k/v/o + gate/up/down projection on the dense path.
        LoraDeltaGemvFusedF32Kernel? loraDeltaGemvFused =
            LoraDeltaGemvFusedF32Kernel.TryCreate(device, spvDir);

        var submit = device.CreateSubmitContext();

        int ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
        if (ropeDim == 0) ropeDim = config.HeadDim;
        float ropeTheta = config.RoPEConfig?.Theta ?? 10000.0f;
        RoPEType ropeType = config.RoPEConfig?.Type ?? RoPEType.Norm;
        var ropeVariant = ropeType == RoPEType.NeoX ? RopeF32Kernel.Variant.NeoX : RopeF32Kernel.Variant.Norm;

        int slidingWindow = config.SlidingWindowSize ?? 0;

        var model = new VulkanTransformerModel(
            device, ownsDevice,
            config, weights, cpuWeights, state,
            matmul, matmulQ8, matmulQ8Gemm, matmulQ8GemmCoopmat,
            matmulQ5_0, matmulQ5_0Gemm,
            matmulQ2K, matmulQ2KGemm,
            matmulQ3K, matmulQ3KGemm,
            matmulQ4K, matmulQ4KGemm,
            matmulQ5K, matmulQ5KGemm,
            matmulQ6K, matmulQ6KGemm,
            matmulIq4Nl, matmulIq4NlGemm,
            matmulIq4Xs, matmulIq4XsGemm,
            iq2Codebooks,
            matmulIq2Xxs, matmulIq2XxsGemm,
            matmulIq2Xs, matmulIq2XsGemm,
            matmulIq2S, matmulIq2SGemm,
            iq3Codebooks,
            matmulIq3Xxs, matmulIq3XxsGemm,
            matmulIq3S, matmulIq3SGemm,
            matmulIq1S, matmulIq1SGemm,
            matmulI2S, matmulI2SGemm,
            matmulPQ2_0, matmulPQ2_0Gemm,
            matmulPTQ1_0, matmulPTQ1_0Gemm,
            matmulF16, matmulF16Gemm, matmulF16GemmCoopmat,
            matmulBf16, matmulBf16Gemm,
            rmsnormMatmulQ8Fused,
            rmsnormQuantQ8Fused,
            swigluQuantQ8Fused,
            quantizeQ8_1, matmulQ8Mmvq,
            matmulQ8MmvqResidual,
            matmulQ8MmvqDual,
            matmulQ4KMmvq,
            matmulQ6KMmvq,
            matmulQ5KMmvq,
            matmulQ2KMmvq,
            matmulQ3KMmvq,
            matmulIq4NlMmvq,
            matmulIq4XsMmvq,
            matmulIq2XxsMmvq,
            matmulIq2XsMmvq,
            matmulIq2SMmvq,
            matmulIq3XxsMmvq,
            matmulIq3SMmvq,
            matmulIq1SMmvq,
            quantizeQ8_1Rows, matmulQ8Mmq,
            matmulQ8MmqResidual,
            matmulQ4KMmq,
            matmulQ6KMmq,
            matmulQ5KMmq,
            matmulIq4XsMmq,
            matmulIq4NlMmq,
            matmulQ2KMmq,
            matmulQ3KMmq,
            matmulIq2XxsMmq,
            rmsnorm, rope, ropeKvWrite, attention, flashAttention, flashAttentionCoopmat, splitKvAttention, swiglu, geglu, relu2glu, embedScale,
            embedGatherQ8,
            add,
            biasAdd,
            mlaAttention, mlaRope, mlaKvSplit,
            moeTopkSoftmax, moeIndexedMatmul, moeIndexedMatmulQ8,
            moeIndexedMatmulQ4K, moeIndexedMatmulQ5K, moeIndexedMatmulQ6K, moeIndexedMatmulQ5_1,
            moeIndexedMatmulQ4KMmvq, moeIndexedMatmulQ5_1Mmvq, moeIndexedMatmulQ8Mmvq,
            moeIndexedMatmulTiled, moeIndexedLoraDelta,
            moeExpertOffsets, moeExpandGroupByExpert, moeGroupedMatmulF16Coopmat, moeUngroupScatter,
            moeWeightedScatter, moeBroadcast,
            moeSigmoidGatedAdd,
            loraDeltaGemvFused,
            submit,
            gguf,
            ropeTheta, ropeDim, ropeVariant, slidingWindow,
            mlaNumHeads, mlaQkNope, mlaQkRope, mlaVHead,
            mlaScale, mlaRopeTheta);
        model.DFlashSpvDir = spvDir;
        if (hasMoe)
        {
            model._moeIndexedMatmulF16 = MoeIndexedMatmulF32Kernel.TryCreateF16(device, spvDir);
            model._moeIndexedMatmulQ4_0 = MoeIndexedMatmulQ8_0F32Kernel.TryCreateLegacy4Bit(device, spvDir, QuantizationType.Q4_0);
            model._moeIndexedMatmulQ4_1 = MoeIndexedMatmulQ8_0F32Kernel.TryCreateLegacy4Bit(device, spvDir, QuantizationType.Q4_1);
        }
        model._loraSpvDir = spvDir;
        if (hasMoe && config.Moe is { SigmoidGating: true })
            model._moeTopkSigmoid = MoeTopKSigmoidBiasF32Kernel.Create(device, spvDir);
        if (hasMla && File.Exists(Path.Combine(spvDir, "mla_lora_head_f32.spv")))
        {
            model._mlaLoraHead = MlaLoraHeadKernel.Create(device, spvDir);
            if (device.NumericFeatures.StorageBuffer16BitAccess
                && File.Exists(Path.Combine(spvDir, "mla_lora_head_bo.spv")) && File.Exists(Path.Combine(spvDir, "mla_lora_head_bx.spv")))
            {
                model._mlaLoraHeadBo = MlaLoraHeadKernel.Create(device, spvDir, MlaLoraHeadKernel.Tmp.Bf16Out);
                model._mlaLoraHeadBx = MlaLoraHeadKernel.Create(device, spvDir, MlaLoraHeadKernel.Tmp.Bf16In);
            }
        }
        if (mlaAbsorbed)
        {
            model._mlaAbsorbed = true;
            model._mlaKvPrep = MlaKvPrepKernel.Create(device, spvDir);
            model._mlaHeadGemm = MlaHeadGemmQ8Kernel.Create(device, spvDir);
            var mlaYarn = MlaYarnRope.From(config.MlaConfig, config.MlaConfig!.QkRopeHeadDim, config.MlaConfig.RopeTheta);
            model._mlaKvPrep.Yarn = mlaYarn;
            model._mlaHeadGemm.Yarn = mlaYarn;
            model._mlaAbsAttn = MlaAbsorbedAttentionKernel.Create(device, spvDir);
        }
        if (Environment.GetEnvironmentVariable(DisableQ4KCoopmatEnvVar) != "1"
            && MatMulQ4KGemmCoopmatKernel.IsSupportedOn(device, spvDir))
            model._matmulQ4KGemmCoopmat = MatMulQ4KGemmCoopmatKernel.Create(device, spvDir);
        if (Environment.GetEnvironmentVariable(DisableQ6KCoopmatEnvVar) != "1"
            && MatMulQ6KGemmCoopmatKernel.IsSupportedOn(device, spvDir))
            model._matmulQ6KGemmCoopmat = MatMulQ6KGemmCoopmatKernel.Create(device, spvDir);
        if (Environment.GetEnvironmentVariable(DisableQ2KCoopmatEnvVar) != "1"
            && MatMulQ2KGemmCoopmatKernel.IsSupportedOn(device, spvDir))
            model._matmulQ2KGemmCoopmat = MatMulQ2KGemmCoopmatKernel.Create(device, spvDir);
        if (Environment.GetEnvironmentVariable(DisableQ5KCoopmatEnvVar) != "1"
            && MatMulQ5KGemmCoopmatKernel.IsSupportedOn(device, spvDir))
            model._matmulQ5KGemmCoopmat = MatMulQ5KGemmCoopmatKernel.Create(device, spvDir);
        model._matmulQ5_1Gemv = MatMulQ5_1GemvF32Kernel.Create(device, spvDir);
        model._matmulQ5_1GemmF32 = MatMulQ5_1GemmF32Kernel.Create(device, spvDir);
        if (Environment.GetEnvironmentVariable(Q5_1FastEnvVar) != "0")
        {
            // #1613: Q8_1-activation arms share the Q4_1 kernel classes (same lane layout on the 24-byte block); the F16 coopmat GEMM is the
            // prefill fallback on devices with cooperative matrices but no int8 MMQ (NVIDIA: dp4a MMQ; Arc: neither cm1 nor wave64 -> F32 GEMM).
            model._matmulQ5_1Mmvq = MatMulQ4_0MmvqKernel.TryCreate(device, spvDir, quant: QuantType.Q5_1);
            if (model._quantizeQ8_1Rows is not null)
            {
                model._matmulQ5_1MmqCm1 = MatMulMmqCm1Kernel.TryCreate(device, spvDir, QuantType.Q5_1);
                if (model._matmulQ5_1MmqCm1 is null) model._matmulQ5_1Mmq = MatMulQ4_1MmqKernel.TryCreate(device, spvDir, QuantType.Q5_1);
            }
            if (MatMulQ4_0GemmCoopmatKernel.IsSupportedOn(device, spvDir, QuantType.Q5_1))
                model._matmulQ5_1GemmCoopmat = MatMulQ4_0GemmCoopmatKernel.Create(device, spvDir, QuantType.Q5_1);
        }
        if (Environment.GetEnvironmentVariable(DisableQ5_0CoopmatEnvVar) != "1"
            && MatMulQ5_0GemmCoopmatKernel.IsSupportedOn(device, spvDir))
            model._matmulQ5_0GemmCoopmat = MatMulQ5_0GemmCoopmatKernel.Create(device, spvDir);
        if (Environment.GetEnvironmentVariable(Q4KPrefillQ8_1EnvVar) == "1" && model._quantizeQ8_1Rows is not null)
        {
            model._matmulQ4KMmqCm1 = MatMulMmqCm1Kernel.TryCreateQ4KLargeTile(device, spvDir);
            model.Q4KPrefillQ8_1 = model._matmulQ4KMmqCm1 is not null;
            if (!model.Q4KPrefillQ8_1) Console.Error.WriteLine($"[vulkan] {Q4KPrefillQ8_1EnvVar}=1 ignored: the int8-coopmat Q4_K GEMM is not available on this device.");
        }
        if (VulkanQwen3MoeMoeUpload.Q4_0NativeEnabled && File.Exists(Path.Combine(spvDir, "matmul_q4_0_f32_gemv.spv")))
        {
            model._matmulQ4_0 = MatMulQ4_0GemvF32Kernel.Create(device, spvDir);
            model._matmulQ4_0Gemm = MatMulQ4_0GemmF32Kernel.Create(device, spvDir);
            model._matmulQ4_0Mmvq = MatMulQ4_0MmvqKernel.TryCreate(device, spvDir);
            if (MatMulQ4_0GemmCoopmatKernel.IsSupportedOn(device, spvDir))
                model._matmulQ4_0GemmCoopmat = MatMulQ4_0GemmCoopmatKernel.Create(device, spvDir);
            string? q40Prefill = Environment.GetEnvironmentVariable(Q4_0PrefillQ8_1EnvVar);
            if (q40Prefill != "0" && model._quantizeQ8_1Rows is not null)
            {
                model._matmulQ4_0MmqCm1 = MatMulMmqCm1Kernel.TryCreate(device, spvDir, QuantType.Q4_0);
                if (model._matmulQ4_0MmqCm1 is null) model._matmulQ4_0Mmq = MatMulQ4_0MmqKernel.TryCreate(device, spvDir);
            }
            model.Q4_0PrefillQ8_1 = q40Prefill != "0";
        }
        if (File.Exists(Path.Combine(spvDir, "matmul_nvfp4_f32_gemv.spv")))
        {
            model._matmulNvfp4 = MatMulNvfp4F32Kernel.Create(device, spvDir);
            model._matmulNvfp4Coopmat = MatMulNvfp4GemmCoopmatKernel.TryCreate(device, spvDir);
            if (hasMoe && File.Exists(Path.Combine(spvDir, "moe_indexed_matmul_nvfp4_f32.spv")))
                model._moeIndexedNvfp4 = MoeIndexedMatmulNvfp4F32Kernel.Create(device, spvDir);
            if (hasMoe && MoeGroupedMatmulLegacyQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedLegacyQuant.Nvfp4))
                model._grpNvfp4 = MoeGroupedMatmulLegacyQuantCoopmatKernel.Create(device, spvDir, MoeGroupedLegacyQuant.Nvfp4);
        }
        if (File.Exists(Path.Combine(spvDir, "matmul_q4_1_f32_gemv.spv")))
        {
            model._matmulQ4_1 = MatMulQ4_0GemvF32Kernel.Create(device, spvDir, QuantType.Q4_1);
            model._matmulQ4_1Gemm = MatMulQ4_0GemmF32Kernel.Create(device, spvDir, QuantType.Q4_1);
            model._matmulQ4_1Mmvq = MatMulQ4_0MmvqKernel.TryCreate(device, spvDir, quant: QuantType.Q4_1);
            if (MatMulQ4_0GemmCoopmatKernel.IsSupportedOn(device, spvDir, QuantType.Q4_1))
                model._matmulQ4_1GemmCoopmat = MatMulQ4_0GemmCoopmatKernel.Create(device, spvDir, QuantType.Q4_1);
            string? q8_1Prefill = Environment.GetEnvironmentVariable(Q4_1PrefillQ8_1EnvVar);
            if (q8_1Prefill != "0" && model._quantizeQ8_1Rows is not null)
            {
                model._matmulQ4_1MmqCm1 = MatMulMmqCm1Kernel.TryCreate(device, spvDir, QuantType.Q4_1);
                if (model._matmulQ4_1MmqCm1 is null) model._matmulQ4_1Mmq = MatMulQ4_1MmqKernel.TryCreate(device, spvDir);
            }
            model.Q4_1PrefillQ8_1 = q8_1Prefill == "1" || (q8_1Prefill != "0" && model._matmulQ4_1GemmCoopmat is null);
        }
        if (Environment.GetEnvironmentVariable(DisableQ3KCoopmatEnvVar) != "1"
            && MatMulQ3KGemmCoopmatKernel.IsSupportedOn(device, spvDir))
            model._matmulQ3KGemmCoopmat = MatMulQ3KGemmCoopmatKernel.Create(device, spvDir);
        if (Environment.GetEnvironmentVariable(DisableIq4XsCoopmatEnvVar) != "1"
            && MatMulIq4XsGemmCoopmatKernel.IsSupportedOn(device, spvDir))
            model._matmulIq4XsGemmCoopmat = MatMulIq4XsGemmCoopmatKernel.Create(device, spvDir);
        // #1677: native dense IQ prefill GEMMs on the shared codebooks (TryCreate gates on coopmat + wave64 + the SPIR-V + the env opt-out).
        if (MatMulIqGemmCoopmatKernel.IsSupportedOn(device, spvDir, QuantType.IQ1_S))
            model._matmulIq1SCoopmat = MatMulIqGemmCoopmatKernel.TryCreate(device, spvDir, QuantType.IQ1_S, iq1: model._moeIq1Codebooks ??= Iq1Codebooks.Create(device));
        model._matmulIq2XsCoopmat = MatMulIqGemmCoopmatKernel.TryCreate(device, spvDir, QuantType.IQ2_XS, iq2: model._iq2Codebooks);
        model._matmulIq2SCoopmat = MatMulIqGemmCoopmatKernel.TryCreate(device, spvDir, QuantType.IQ2_S, iq2: model._iq2Codebooks);
        model._matmulIq3XxsCoopmat = MatMulIqGemmCoopmatKernel.TryCreate(device, spvDir, QuantType.IQ3_XXS, iq3: model._iq3Codebooks);
        model._matmulIq3SCoopmat = MatMulIqGemmCoopmatKernel.TryCreate(device, spvDir, QuantType.IQ3_S, iq3: model._iq3Codebooks);
        if (hasMoe && config.Gemma4DualFfn && Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_GROUPED") != "0"
            && MoeGroupedMatmulKQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Q4_K)
            && device.SubgroupSize == 64
            && MoeGroupedMatmulLegacyQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedLegacyQuant.Q5_1)
            && MoeGroupedMatmulLegacyQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedLegacyQuant.Q8_0)
            && MoeBuildTileListKernel.IsSupportedOn(spvDir)
            && File.Exists(Path.Combine(spvDir, "moe_grouped_matmul_q4_k_coopmat_m64.spv")))
        {
            // 64-row tile (4 x wave64 subgroups) Q4_K; no row-pair variant, so every kernel shares one 16-row tile list.
            model._gemma4GroupedQ4K = MoeGroupedMatmulKQuantCoopmatKernel.Create(device, spvDir, MoeGroupedKQuant.Q4_K, tileMOverride: 64);
            model._gemma4GroupedQ5_1 = MoeGroupedMatmulLegacyQuantCoopmatKernel.Create(device, spvDir, MoeGroupedLegacyQuant.Q5_1);
            model._gemma4GroupedQ8_0 = MoeGroupedMatmulLegacyQuantCoopmatKernel.Create(device, spvDir, MoeGroupedLegacyQuant.Q8_0);
            model._gemma4MoeBuildTileList = MoeBuildTileListKernel.Create(device, spvDir);
        }
        if (hasMoe && !config.Gemma4DualFfn && Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_GROUPED") != "0"
            && device.HasCooperativeMatrix && device.SubgroupSize == 64 && MoeBuildTileListKernel.IsSupportedOn(spvDir))
        {
            // 64-row weight tile x 16 token rows for every bank type, so ONE tile list serves gate/up (args slot 0) and down (slot 1).
            static MoeGroupedMatmulKQuantCoopmatKernel? MakeK(VulkanDevice d, string dir, MoeGroupedKQuant q)
                => MoeGroupedMatmulKQuantCoopmatKernel.IsSupportedOn(d, dir, q)
                   && File.Exists(Path.Combine(dir, q switch { MoeGroupedKQuant.Q4_K => "moe_grouped_matmul_q4_k_coopmat_m64.spv", MoeGroupedKQuant.Q5_K => "moe_grouped_matmul_q5_k_coopmat_m64.spv", _ => "moe_grouped_matmul_q6_k_coopmat_m64.spv" }))
                    ? MoeGroupedMatmulKQuantCoopmatKernel.Create(d, dir, q, tileMOverride: 64) : null;
            model._grpQ4K = MakeK(device, spvDir, MoeGroupedKQuant.Q4_K);
            model._grpQ5K = MakeK(device, spvDir, MoeGroupedKQuant.Q5_K);
            model._grpQ6K = MakeK(device, spvDir, MoeGroupedKQuant.Q6_K);
            if (MoeGroupedMatmulLegacyQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedLegacyQuant.Q8_0))
                model._grpQ8_0 = MoeGroupedMatmulLegacyQuantCoopmatKernel.Create(device, spvDir, MoeGroupedLegacyQuant.Q8_0);
            if (MoeGroupedMatmulLegacyQuantCoopmatKernel.IsSupportedOn(device, spvDir, MoeGroupedLegacyQuant.Mxfp4))
                model._grpMxfp4 = MoeGroupedMatmulLegacyQuantCoopmatKernel.Create(device, spvDir, MoeGroupedLegacyQuant.Mxfp4);
            model._grpTileList = MoeBuildTileListKernel.Create(device, spvDir);
            if (MoeGroupedQ4_1V2Kernel.IsSupportedOn(device, spvDir))
                model._grpQ4_1V2 = MoeGroupedQ4_1V2Kernel.Create(device, spvDir);
            model.CreateIqMoeGroupedKernels(device, spvDir, cpuWeights, firstLayer, config.NumLayers, iq2Codebooks, iq3Codebooks);
        }
        if (hasMoe && !config.Gemma4DualFfn && quantizeQ8_1Rows is not null && !IsMmvqDisabled() && !IsMoeMmvqDisabled()
            && Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_MMVQ") != "0")
        {
            // #912: indexed dp4a MMVQ twins of the scalar decode kernels. K-quant ones take the xDiv broadcast (no expanded-input copy);
            // they bypass UseKQuantMmvq on purpose - that gate is the DENSE-GEMV finding (#801); Qwen3.6-35B-A3B / Gemma-4 run these indexed kernels on AMD.
            model._gmMmvqQ4K = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q4_K);
            model._gmMmvqQ5K = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q5_K);
            model._gmMmvqQ6K = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q6_K);
            model._gmMmvqQ8_0 = MoeIndexedMatmulQ8_0MmvqKernel.TryCreate(device, spvDir);
            model._gmMmvqMxfp4 = MoeIndexedMatmulMxfp4MmvqKernel.TryCreate(device, spvDir);
            if (int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_MR"), out int gmMrEnv) && gmMrEnv >= 2)
                model._gmMmvqQ4KMr = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q4_K, gmMrEnv);
            model._gmSwiGluQuant = SwiGluQuantizeRowsKernel.TryCreate(device, spvDir);
            model.CreateIqMoeMmvqKernels(device, spvDir, cpuWeights, firstLayer, config.NumLayers, iq2Codebooks, iq3Codebooks);
        }
        model._firstLayer = firstLayer;
        model._proportionalRopePairs = proportionalRopePairs;
        model.ConfigureDenseRopeFactorsAndAttnTemperature(device, spvDir, config, cpuWeights.RopeFreqFactors, ropeDim, ropeTheta);
        {
            long hidden = config.HiddenSize;
            long qkvOut = (long)(config.NumAttentionHeads + 2 * config.NumKvHeads) * config.HeadDim;
            long maxLayerElements = Math.Max(Math.Max((long)config.IntermediateSize * hidden, hidden * hidden), qkvOut * hidden);
            model._iqF16Prefill = IqF16PrefillMatmul.TryCreate(device, spvDir, matmulF16GemmCoopmat, maxLayerElements);
        }
        model._headless = headless;
        model._noTokenEmbed = skipTokenEmbed;
        model.CreateSmallRowKernels(device, spvDir);
        if (File.Exists(Path.Combine(spvDir, "row_pow2_downscale_f32.spv")) && File.Exists(Path.Combine(spvDir, "row_scale_mul_f32.spv")))
        {
            model._rowPow2Downscale = SimpleComputeKernel.Create(device, spvDir, "row_pow2_downscale_f32", buffers: 2, pushWords: 2);
            if (File.Exists(Path.Combine(spvDir, "moe_weighted_scatter_residual_f32.spv")))
                model._moeScatterResidual = SimpleComputeKernel.Create(device, spvDir, "moe_weighted_scatter_residual_f32", buffers: 5, pushWords: 3);
            model._rowScaleMul = SimpleComputeKernel.Create(device, spvDir, "row_scale_mul_f32", buffers: 2, pushWords: 2);
        }
        if (Environment.GetEnvironmentVariable(PrefillGqaFlashEnvVar) != "ref" && !IsFlashAttentionDisabled())
            model._prefillGqaFlash = VulkanFlashAttentionGqaKernel.TryCreate(device, spvDir, VulkanKvStorage.F32);
        if (File.Exists(Path.Combine(spvDir, "attention_f32_qpos.spv")))
        {
            model._attentionQPos = AttentionQueryPositionsKernel.Create(device, spvDir);
            if (Environment.GetEnvironmentVariable(QueryPositionsKernelEnvVar) != "ref" && !IsFlashAttentionDisabled())
                model._attentionQPosTiled = VulkanFlashAttentionGqaKernel.TryCreate(device, spvDir, VulkanKvStorage.F32, queryPositions: true);
        }
        if (model.IsDenseF16KvEligible && model.DefaultKvStorage == VulkanKvStorage.F16)
            model.InitDenseKvF16Kernels(spvDir);
        if (model.IsDenseF16KvEligible && model.DefaultKvStorage.IsBlockQuantized())
            model.InitDenseBlockKvKernels(spvDir, model.DefaultKvStorage);   // #1884
        if (config.MuseGlimmer is not null)
        {
            model._attnGateMul = SigmoidGateMulF32Kernel.Create(device, spvDir);
            if (EmbedInjectF16Kernel.IsAvailable(spvDir)) model._imgInject = EmbedInjectF16Kernel.Create(device, spvDir);   // #2447
            model._visionSpvDir = spvDir;
        }
        if (config.Architecture == DotLLM.Core.Configuration.Architecture.GptOss)
            model.InitGptOss(spvDir);
        if (config.Architecture is DotLLM.Core.Configuration.Architecture.MiMoV2 or DotLLM.Core.Configuration.Architecture.Flint)
            model.InitMiMoV2(spvDir);
        if (config.PerLayerEmbedding is not null && config.IsGemma4DensePle)
            model.InitGemma4Ple(spvDir);
        if (overlay is not null)
        {
            try
            {
                model._matmulTern = MatMulTernB64Kernel.TryCreate(device, spvDir)
                    ?? throw new NotSupportedException("matmul_tern_b64_mmvq.spv is missing (rebuild DotLLM.Vulkan) or the device lacks integer dot product.");
                if (model._quantizeQ8_1Rows is null || model._state.Q8_1XqRows is null)
                    throw new NotSupportedException("--tensor-overlay needs the multi-row Q8_1 activation quantizer (dp4a path); it is not available on this device/configuration.");
                model._ternOverlay = VulkanTernOverlay.Create(device, overlay, cpuWeights);
                if (model._ternOverlay is not null && model._state.MoeQ8_1Xq is null)
                    throw new NotSupportedException("--tensor-overlay on routed experts needs the MoE Q8_1 activation scratch (dp4a path); it is not available.");
            }
            catch
            {
                model.Dispose();
                throw;
            }
        }
        return model;
    }

    /// <summary>
    /// Env-var opt-out for the Flash-Attention prefill path. Set
    /// <c>DOTLLM_VULKAN_DISABLE_FLASH_ATTENTION=1</c> to force every dispatch
    /// onto the legacy per-token <see cref="AttentionF32Kernel"/>.
    /// </summary>
    internal const string DisableFlashAttentionEnvVar = "DOTLLM_VULKAN_DISABLE_FLASH_ATTENTION";

    internal static bool IsFlashAttentionDisabled() =>
        Environment.GetEnvironmentVariable(DisableFlashAttentionEnvVar) == "1";

    /// <summary>
    /// Env-var opt-out for the cooperative-matrix Flash-Attention prefill
    /// kernel (issue #149). Set <c>DOTLLM_VULKAN_DISABLE_COOPMAT_ATTENTION=1</c>
    /// to force prefill attention onto the scalar
    /// <see cref="VulkanFlashAttentionF32Kernel"/> — the A/B baseline and the
    /// escape hatch should the driver miscompile the coopmat shader.
    /// </summary>
    internal const string DisableCoopmatAttentionEnvVar = "DOTLLM_VULKAN_DISABLE_COOPMAT_ATTENTION";

    internal static bool IsCoopmatAttentionDisabled() =>
        Environment.GetEnvironmentVariable(DisableCoopmatAttentionEnvVar) == "1";

    /// <summary>
    /// Env-var opt-<b>out</b> for the split-KV (Flash-Decoding) decode path
    /// (issues #345/#346). Set <c>DOTLLM_VULKAN_DISABLE_SPLIT_DECODE=1</c> to force
    /// every decode dispatch onto the legacy per-token
    /// <see cref="AttentionF32Kernel"/> — used for same-session A/B benchmarking of
    /// the split-KV win, and as the escape hatch if a driver miscompiles the split
    /// shaders. <b>Unset means ON</b>; the ON-by-default decision is recorded below.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Engagement threshold: seqKv &gt;= 17, not 256 (issue #331).</b>
    /// <see cref="VulkanSplitKvAttentionKernel.ComputeSplits"/> is
    /// <c>S = min(TargetWorkgroups / numHeads, ceil(seqKv / MinKvPerSplit))</c> and
    /// the router takes the split kernel at <c>S &gt;= 2</c>. With the shipping
    /// defaults (<c>TargetWorkgroups = 256</c>; <c>MinKvPerSplit = 16</c> since
    /// issue #143 lowered it from 256) the KV term reaches 2 at <c>seqKv = 17</c>
    /// and the occupancy term is &gt;= 2 for every <c>numHeads &lt;= 128</c>. #345's
    /// original "short context is bit-identical, so exposure starts past 256"
    /// argument rested on the old 256 floor and has been stale since #143 — the
    /// split path is live on essentially every decode step of every real model.
    /// </para>
    /// <para>
    /// <b>Why it nevertheless ships ON — the evidence (issue #331).</b> The split
    /// kernel differs from the per-token kernel by cross-split online-softmax
    /// reassociation (plus a coalesced subgroup Q·K reduction and shifted KV tile
    /// alignment), so it is divergence-<i>capable</i> in the same class CUDA's
    /// #183/#222 characterised, and exact-token equality over a long generation is
    /// not a sustainable invariant for it. What matters is whether output
    /// <i>quality</i> moves. Measured on Llama-3.2-3B-Instruct IQ4_XS / gfx1151,
    /// ON vs forced-OFF, fresh model per arm
    /// (<c>VulkanSplitDecodeParityTests</c>):
    /// </para>
    /// <list type="bullet">
    ///   <item>Pre-engagement (<c>seqKv &lt; 17</c>) per-step NLL: <b>bit-identical</b>
    ///         (max |Δ| exactly 0) — the gate itself is correct.</item>
    ///   <item>Teacher-forced decode perplexity over 1007 post-engagement steps
    ///         (depth 17-1024): 2.61653 → 2.61640, <b>−0.005%</b>.</item>
    ///   <item>Same at the depth the win was measured at (3840-4096, S = 10):
    ///         1.06913 → 1.06900, <b>−0.012%</b>.</item>
    ///   <item>512-step greedy generation: first argmax flip at step 93 (depth 101)
    ///         at a near-tie (top1−top2 margin 0.036), compounding thereafter —
    ///         the expected signature, not a quality regression.</item>
    /// </list>
    /// <para>
    /// For scale, this project rejected CUDA's #183 as a default at <b>+0.30%</b>
    /// perplexity and accepted the CUDA MMA-decode GQA-split kernel as a default at
    /// <b>−0.173%</b>. Vulkan split-KV moves perplexity by ~0.005-0.012% in the
    /// <i>favourable</i> direction — 25x smaller than the accepted CUDA change and
    /// ~60x smaller than the rejected one. Combined with the shipped win it buys
    /// (2.1x decode at ctx 2048, 2.8x at ctx 4096), ON is the right default. The
    /// regression guard is <c>VulkanSplitDecodeParityTests</c>, which asserts the
    /// bit-exact pre-engagement segment and bounds the post-engagement perplexity
    /// ratio; do not weaken it to an exact-token assertion over a long generation,
    /// which would be permanently red for benign reasons.
    /// </para>
    /// </remarks>
    internal const string DisableSplitDecodeEnvVar = "DOTLLM_VULKAN_DISABLE_SPLIT_DECODE";

    internal static bool IsSplitDecodeDisabled() =>
        Environment.GetEnvironmentVariable(DisableSplitDecodeEnvVar) == "1";

    /// <summary>
    /// Env-var opt-out for the dp4a MMVQ decode path (issue #46). Set
    /// <c>DOTLLM_VULKAN_DISABLE_MMVQ=1</c> to force decode Q8_0 GEMV onto the
    /// F32-in <see cref="MatMulQ8_0Kernel"/> (e.g. to A/B benchmark or to work
    /// around a driver integer-dot bug). When unset, the path is used whenever
    /// the device advertises integer-dot-product support and the SPVs exist.
    /// </summary>
    internal const string DisableMmvqEnvVar = "DOTLLM_VULKAN_DISABLE_MMVQ";

    internal static bool IsMmvqDisabled() =>
        Environment.GetEnvironmentVariable(DisableMmvqEnvVar) == "1";

    /// <summary>
    /// Env override for the K-quant (Q4_K/Q5_K/Q6_K) dp4a MMVQ decode kernels (#801): <c>1</c> forces them on, <c>0</c> forces
    /// them off, unset = <see cref="UseKQuantMmvq"/>'s device default.
    /// </summary>
    internal const string KQuantMmvqEnvVar = "DOTLLM_VULKAN_KQUANT_MMVQ";

    /// <summary>AMD PCI vendor id.</summary>
    private const uint AmdVendorId = 0x1002;

    /// <summary>
    /// Whether decode GEMVs for Q4_K/Q5_K/Q6_K weights take the dp4a MMVQ kernels (<c>true</c>) or the coalesced F32-in GEMVs (#574/#576).
    /// On AMD (gfx1151 measured) the MMVQ kernels are 28-37% SLOWER end to end (Gemma-4-31B Q4_K_M 7.0 vs 9.8 tok/s, Llama-3.1-8B 28.2 vs
    /// 38.6, Devstral-24B 10.2 vs 13.5): one 32-lane workgroup per row issuing a single 4-byte weight load per lane per super-block cannot
    /// keep enough memory requests in flight on a wave64 part. Other vendors keep MMVQ (unmeasured; validate on that hardware first).
    /// Q8_0 MMVQ is unaffected.
    /// </summary>
    internal static bool UseKQuantMmvq(VulkanDevice device) =>
        ResolveKQuantMmvq(device.VendorId, Environment.GetEnvironmentVariable(KQuantMmvqEnvVar));

    /// <summary>
    /// Whether Q4_K decode takes its dp4a MMVQ kernel: <see cref="UseKQuantMmvq"/>, or on AMD the opt-in 16-weights-per-lane shader
    /// (#2425, <see cref="MatMulQ4KMmvqKernel.SixteenPerLaneEnvVar"/> = 1; the K16 shader is the DEFAULT on Intel, #2471). The AMD default stays the F32-in GEMV (#801) until the new
    /// shader is measured on more than one model. <c>DOTLLM_VULKAN_KQUANT_MMVQ=0</c> turns both off.
    /// </summary>
    internal static bool UseQ4KMmvq(VulkanDevice device) =>
        ResolveQ4KMmvq(device.VendorId, Environment.GetEnvironmentVariable(KQuantMmvqEnvVar),
            Environment.GetEnvironmentVariable(MatMulQ4KMmvqKernel.SixteenPerLaneEnvVar));

    /// <summary>Pure form of <see cref="UseQ4KMmvq"/>.</summary>
    internal static bool ResolveQ4KMmvq(uint vendorId, string? kQuantMmvqEnv, string? k16Env) =>
        kQuantMmvqEnv != "0"
        && (ResolveKQuantMmvq(vendorId, kQuantMmvqEnv)
            || MatMulQ4KMmvqKernel.ResolveSixteenPerLane(k16Env, vendorId));

    /// <summary>Pure form of <see cref="UseKQuantMmvq"/> (vendor id + raw env value) so the policy table is testable without a device.</summary>
    internal static bool ResolveKQuantMmvq(uint vendorId, string? envValue) =>
        envValue switch
        {
            "1" => true,
            "0" => false,
            _ => vendorId != AmdVendorId,
        };

    /// <summary>True when any K-quant (Q4_K/Q5_K/Q6_K) dp4a MMVQ decode kernel is wired, i.e. RecordMatmul can take it at seqLen==1.</summary>
    internal bool KQuantMmvqDecodeActive =>
        _matmulQ4KMmvq is not null || _matmulQ5KMmvq is not null || _matmulQ6KMmvq is not null;

    /// <summary>
    /// Env-var opt-out for the indexed MoE MMVQ decode path (issue #137). Set
    /// <c>DOTLLM_VULKAN_DISABLE_MOE_MMVQ=1</c> to force the S==1 expert matmuls
    /// onto the scalar per-cell indexed kernels — used for same-session A/B
    /// benchmarking of the coalesced dp4a expert GEMVs. When unset, the path
    /// is used on decode whenever the kernels + scratch are wired.
    /// </summary>
    internal const string DisableMoeMmvqEnvVar = "DOTLLM_VULKAN_DISABLE_MOE_MMVQ";

    internal static bool IsMoeMmvqDisabled() =>
        Environment.GetEnvironmentVariable(DisableMoeMmvqEnvVar) == "1";

    /// <summary>
    /// Env-var opt-out for the shared-activation-quant optimisation on the MMVQ
    /// decode path. Set <c>DOTLLM_VULKAN_MMVQ_NO_SHARE=1</c> to quantize the
    /// activation per projection (the original per-call behaviour) instead of
    /// once per same-input group (Q/K/V, gate/up). Used by the share-vs-no-share
    /// bit-identical parity test and for A/B benchmarking. When unset, sharing is
    /// on whenever the MMVQ decode path is wired.
    /// </summary>
    internal const string MmvqNoShareEnvVar = "DOTLLM_VULKAN_MMVQ_NO_SHARE";

    internal static bool IsMmvqShareDisabled() =>
        Environment.GetEnvironmentVariable(MmvqNoShareEnvVar) == "1";

    /// <summary>
    /// Env-var OPT-IN for the fused dual-output MMVQ dispatch (issue #71).
    /// Default is OFF — this is a measured, documented NON-win, kept opt-in
    /// rather than removed. Profiling on RTX 3060 (SmolLM-135M Q8_0 decode,
    /// <c>DOTLLM_VULKAN_DECODE_PROFILE_GPU=1</c>, 3 independent runs, &lt;1%
    /// intra-run variance) showed the fused gate/up dispatch is reproducibly
    /// SLOWER in GPU execution time than the pre-#71 two-dispatch form it
    /// replaces (~13.0-13.2 ms/tok fused vs ~9.2-9.3 ms/tok separate — a
    /// ~40% regression in that category), despite issuing one fewer
    /// dispatch. Root cause (not fully isolated): the gate/up pair already
    /// runs with NO inter-GEMV barrier (issue #150's shared-quant sharing),
    /// so there was no barrier-drain cost left to remove — only the
    /// microsecond-scale CPU-side vkCmdDispatch/bind call — while the fused
    /// shader's <c>if (useA) … else …</c> row-routing branch and doubled
    /// descriptor-set size add real per-invocation GPU cost that outweighs
    /// it. Set <c>DOTLLM_VULKAN_MMVQ_DUAL=1</c> to opt in for A/B
    /// re-measurement (e.g. on hardware where the tradeoff may differ).
    /// </summary>
    internal const string MmvqDualEnvVar = "DOTLLM_VULKAN_MMVQ_DUAL";

    internal static bool IsMmvqDualEnabled() =>
        Environment.GetEnvironmentVariable(MmvqDualEnvVar) == "1";

    /// <summary>
    /// Env-var opt-out for the dp4a MMQ prefill path (issue #50). Set
    /// <c>DOTLLM_VULKAN_DISABLE_MMQ=1</c> to force the seqLen&gt;1 Q8_0 GEMM onto
    /// the dequant→FP GEMM (coopmat where available, else scalar
    /// <see cref="MatMulQ8_0GemmKernel"/>) — e.g. to A/B benchmark MMQ vs the FP
    /// GEMM or to work around a driver integer-dot bug. When unset, MMQ is used
    /// for prefill Q8_0 whenever the device advertises integer-dot support and
    /// the SPVs exist.
    /// </summary>
    /// <summary>
    /// Qwen3-style optional per-head RMSNorm on Q and K (after projection/bias/LoRA, before RoPE);
    /// mirrors CPU <c>TransformerModel.ApplyPerHeadNorm</c> and CUDA <c>LaunchPerHeadRmsNorm</c> (issue #594).
    /// No-op when the layer has no Q/K norm weights. Caller owns the trailing barrier decision via the return value.
    /// </summary>
    private bool RecordQkNorm(nint cmdBuf, in VulkanWeights.LayerBuffers lw, int rows, int numHeads, int numKvHeads, int headDim, float eps)
    {
        bool any = false;
        // OLMo 2 / OLMoE: ONE RMSNorm over the whole Q (K) projection, applied before the head reshape. The same kernel,
        // viewed as `rows` rows of n_heads*head_dim (n_kv_heads*head_dim) elements.
        bool whole = Config.QkNormWholeProjection;
        if (lw.QNormWeight is not null)
        {
            _rmsnorm.Record(cmdBuf, _state.Q, lw.QNormWeight, _state.Q,
                rowCount: whole ? rows : rows * numHeads, n: whole ? numHeads * headDim : headDim, eps: eps);
            any = true;
        }
        if (lw.KNormWeight is not null)
        {
            _rmsnorm.Record(cmdBuf, _state.K, lw.KNormWeight, _state.K,
                rowCount: whole ? rows : rows * numKvHeads, n: whole ? numKvHeads * headDim : headDim, eps: eps);
            any = true;
        }
        if (any) BarrierComputeToCompute(cmdBuf);
        return any;
    }

    internal const string DisableQ4KCoopmatEnvVar = "DOTLLM_VULKAN_DISABLE_Q4K_COOPMAT";

    /// <summary>Prefill length from which the blocked coopmat K-quant GEMM replaces dp4a MMQ; lives in <see cref="VulkanDensePrefillGemmPolicy"/> (#1149).</summary>
    internal static int Q4KCoopmatPreferSeqLen => VulkanDensePrefillGemmPolicy.KQuantCoopmatMinTokens;

    internal const string DisableQ6KCoopmatEnvVar = "DOTLLM_VULKAN_DISABLE_Q6K_COOPMAT";

    internal const string DisableQ2KCoopmatEnvVar = "DOTLLM_VULKAN_DISABLE_Q2K_COOPMAT";

    // The crossovers below are the shared table in VulkanDensePrefillGemmPolicy (#1149): the hybrid-dense host selects from the same one.
    private bool PreferQ2KCoopmat(int seqLen) => _matmulQ2KGemmCoopmat is not null && VulkanDensePrefillGemmPolicy.CoopmatWins(QuantType.Q2_K, seqLen); // wins from 4 tokens (#596)
    internal const string DisableQ5KCoopmatEnvVar = "DOTLLM_VULKAN_DISABLE_Q5K_COOPMAT";

    internal const string DisableQ5_0CoopmatEnvVar = "DOTLLM_VULKAN_DISABLE_Q5_0_COOPMAT";

    private bool PreferQ5_0Coopmat(int seqLen) => _matmulQ5_0GemmCoopmat is not null && VulkanDensePrefillGemmPolicy.CoopmatWins(QuantType.Q5_0, seqLen); // the tiled F32 GEMM is 4-33x slower even at p=16 (#592)

    internal const string DisableQ3KCoopmatEnvVar = "DOTLLM_VULKAN_DISABLE_Q3K_COOPMAT";

    internal const string DisableIq4XsCoopmatEnvVar = "DOTLLM_VULKAN_DISABLE_IQ4XS_COOPMAT";

    private bool PreferIq4XsCoopmat(int seqLen) => _matmulIq4XsGemmCoopmat is not null && VulkanDensePrefillGemmPolicy.CoopmatWins(QuantType.IQ4_XS, seqLen); // MMQ wins <=128 for IQ4_XS (#600)

    private bool PreferQ3KCoopmat(int seqLen) => _matmulQ3KGemmCoopmat is not null && VulkanDensePrefillGemmPolicy.CoopmatWins(QuantType.Q3_K, seqLen);

    private bool PreferQ5KCoopmat(int seqLen) => _matmulQ5KGemmCoopmat is not null && VulkanDensePrefillGemmPolicy.CoopmatWins(QuantType.Q5_K, seqLen);

    private bool PreferQ6KCoopmat(int seqLen) => _matmulQ6KGemmCoopmat is not null && VulkanDensePrefillGemmPolicy.CoopmatWins(QuantType.Q6_K, seqLen);

    private bool PreferQ4KCoopmat(int seqLen) => _matmulQ4KGemmCoopmat is not null && VulkanDensePrefillGemmPolicy.CoopmatWins(QuantType.Q4_K, seqLen);

    internal const string DisableMmqEnvVar = "DOTLLM_VULKAN_DISABLE_MMQ";

    internal static bool IsMmqDisabled() =>
        Environment.GetEnvironmentVariable(DisableMmqEnvVar) == "1";

    /// <summary>Which GEMM serves a dense Q8_0 projection above the small-row GEMV range (#1150).</summary>
    public enum Q8_0PrefillKernel
    {
        /// <summary>Per-device default: the F32-accumulate coopmat tile on AMD wave64 devices from <see cref="Q8_0CoopmatPreferSeqLen"/> rows, dp4a MMQ elsewhere.</summary>
        Auto,
        /// <summary>Always the dp4a MMQ on Q8_1-quantised activations (the pre-#1150 default everywhere).</summary>
        Mmq,
        /// <summary>Always the F16-operand / F32-accumulate coopmat GEMM (<see cref="MatMulQ8_0GemmCoopmatKernel"/>).</summary>
        Coopmat,
    }

    /// <summary>Startup override for <see cref="Q8_0Prefill"/>: <c>auto</c> (default), <c>mmq</c> or <c>coopmat</c>.</summary>
    public const string Q8_0PrefillEnvVar = "DOTLLM_VULKAN_Q8_0_PREFILL";

    /// <summary>Row count from which <see cref="Q8_0PrefillKernel.Auto"/> prefers the coopmat GEMM on a qualifying device (<c>DOTLLM_VULKAN_Q8_0_COOPMAT_MIN_TOKENS</c>, default 128 like the K-quants).</summary>
    public static int Q8_0CoopmatPreferSeqLen { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VULKAN_Q8_0_COOPMAT_MIN_TOKENS"), out int q8t) && q8t >= 2 ? q8t : 128;

    /// <summary>
    /// Dense Q8_0 prefill GEMM selection (#1150). On gfx1151 the F16-operand / F32-accumulate blocked coopmat GEMM is
    /// 1.10-1.25x the dp4a MMQ at pp512-8192 (#1109 E12) and, against an F32 reference on the real tensors, 4-8x closer
    /// (MMQ rounds the activations to int8 per 32; the coopmat rounds both operands to F16: <c>VulkanQ8_0PrefillF32ReferenceTests</c>).
    /// Auto resolves to coopmat only on an AMD device that loaded the wave64 128x128 blocked tile; every other device keeps MMQ
    /// (Arc: MMQ is 34x the scalar GEMM; NVIDIA wave32 has only the 16x16 legacy coopmat, unmeasured). Settable for in-process A/B.
    /// </summary>
    public Q8_0PrefillKernel Q8_0Prefill { get; set; } = ParseQ8_0PrefillEnv(Environment.GetEnvironmentVariable(Q8_0PrefillEnvVar));

    internal static Q8_0PrefillKernel ParseQ8_0PrefillEnv(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        "mmq" or "0" => Q8_0PrefillKernel.Mmq,
        "coopmat" or "cm" or "1" => Q8_0PrefillKernel.Coopmat,
        _ => Q8_0PrefillKernel.Auto,
    };

    /// <summary>True when this device's <see cref="Q8_0PrefillKernel.Auto"/> resolves to the coopmat GEMM (AMD, blocked wave64 tile loaded).</summary>
    public bool Q8_0CoopmatIsDeviceDefault =>
        _matmulQ8GemmCoopmat is { } cm && _device.VendorId == AmdVendorId
        && cm.Variant.SpvFileName == Q8_0GemmCoopmatVariant.Blocked128x128x4.SpvFileName;

    /// <summary>The #1150 gate: coopmat for this Q8_0 projection at <paramref name="seqLen"/> rows instead of the dp4a MMQ.</summary>
    private bool PreferQ8_0Coopmat(int seqLen)
    {
        if (seqLen <= 1 || _matmulQ8GemmCoopmat is null) return false;
        return Q8_0Prefill switch
        {
            Q8_0PrefillKernel.Coopmat => true,
            Q8_0PrefillKernel.Mmq => false,
            _ => Q8_0CoopmatIsDeviceDefault && seqLen >= Q8_0CoopmatPreferSeqLen,
        };
    }

    /// <summary>Dense Q8_0 projections (seqLen &gt; 1) recorded on the F32-accumulate coopmat GEMM (path proof for #1150; test/diagnostic).</summary>
    public long Q8_0PrefillCoopmatDispatchCount { get; private set; }

    /// <summary>Dense Q8_0 projections (seqLen &gt; 1) recorded on the dp4a MMQ, shared-quantize and residual-fused forms included (test/diagnostic).</summary>
    public long Q8_0PrefillMmqDispatchCount { get; private set; }

    /// <summary>
    /// Opt-IN gate for the IQ2_XXS dp4a MMQ prefill kernel (issue #344). It is OFF by
    /// default: on the gfx1151 iGPU the AMD driver miscompiles this grid-codebook shader
    /// into a GPU fault once a single submit's total work is large (verified — every GLSL
    /// access is provably in-bounds; robustBufferAccess and per-dispatch chunking only
    /// raise the threshold, they do not remove the fault, which is per-submit-cumulative).
    /// The kernel is bit-correct at small shapes; until the driver is fixed (or a
    /// per-chunk separate-submit path is built) IQ2_XXS prefill stays on the working
    /// dequant→F32 GEMM (<see cref="MatMulIq2XxsGemmF32Kernel"/>). Set
    /// <c>DOTLLM_VULKAN_ENABLE_IQ2XXS_MMQ=1</c> to opt in (small shapes only).
    /// </summary>
    internal static bool IsIq2XxsMmqEnabled() =>
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_ENABLE_IQ2XXS_MMQ") == "1";

    /// <summary>Count of gpt-oss decode attention layers that ran on the split-KV kernel with the sink merge (#915; test/diagnostic).</summary>
    public long GptOssSinkSplitDispatchCount { get; private set; }
    /// <summary>Runtime A/B switch for split-KV gpt-oss decode attention (default on; <c>DOTLLM_VK_SINK_SPLIT=0</c> disables).</summary>
    public bool SinkSplitKvEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_SINK_SPLIT") != "0";

    /// <summary>
    /// Records the attention dispatch using Flash-Attention when the kernel
    /// is available, head_dim fits the shader bound, and the sequence is in
    /// the prefill regime (seqQ &gt; 1); falls back to the legacy per-token
    /// kernel for decode (seqQ == 1). Decode keeps the legacy path because
    /// Flash-Attention's amortisation factor only kicks in across multiple
    /// Q-rows. Both paths now honour the Gemma-2/3 <paramref name="softCap"/>
    /// and the Gemma-3 <paramref name="scaleOverride"/> (QPAS) — see
    /// <c>attention_f32.comp</c> / <c>attention_flash_f32.comp</c> for the
    /// shared push-constant layout.
    /// </summary>
    private void RecordAttention(
        nint cmdBuf,
        VulkanDevice.Buffer q, VulkanDevice.Buffer k, VulkanDevice.Buffer v, VulkanDevice.Buffer output,
        int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
        int positionOffset, int slidingWindow,
        float softCap = 0.0f, float scaleOverride = 0.0f,
        AttentionMaskMode maskMode = AttentionMaskMode.Causal, int prefixLen = 0,
        VulkanDevice.Buffer? sinks = null, TqAttention? tq = null)
    {
        if ((_fwdKvStorage == VulkanKvStorage.Tq) != tq is not null)
            throw new InvalidOperationException("TurboQuant KV and its attention operands go together (#1892): a TurboQuant cache is read only by its _kvtq twins.");
        // TurboQuant (#1892): attention runs in code space. The query is rotated ONCE into K code space before the arm, and the output ONCE
        // back out of V code space after it. Whatever the arm (split-KV decode included: its split and combine passes both stay in code
        // space), the output rotation is recorded after the arm has finished, never per split.
        RecordTqQueryRotation(cmdBuf, tq, q, seqQ, numHeads, headDim);
        RecordAttentionArm(cmdBuf, q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim, positionOffset, slidingWindow,
            softCap, scaleOverride, maskMode, prefixLen, sinks, tq?.Operands);
        RecordTqOutputRotation(cmdBuf, tq, output, seqQ, numHeads, headDim);
    }

    /// <summary>Rotates the query rows in place into K code space, <c>q~ = H(S_k q)/sqrt(d)</c>; a no-op unless the cache is TurboQuant.</summary>
    private void RecordTqQueryRotation(nint cmdBuf, TqAttention? tq, VulkanDevice.Buffer q, int rows, int numHeads, int headDim)
    {
        if (tq is not { } t) return;
        BarrierComputeToCompute(cmdBuf);   // RoPE / the encode read Q's producers; the rotation writes Q
        _kvTqSet.TqRotate!.RecordQuery(cmdBuf, q, rows, numHeads, headDim, t.SignsK);
        BarrierComputeToCompute(cmdBuf);   // the arm reads the rotated Q
    }

    /// <summary>Rotates the attention output in place back out of V code space, <c>o = S_v H(a~)/sqrt(d)</c>; a no-op unless the cache is TurboQuant.</summary>
    private void RecordTqOutputRotation(nint cmdBuf, TqAttention? tq, VulkanDevice.Buffer output, int rows, int numHeads, int headDim)
    {
        if (tq is not { } t) return;
        BarrierComputeToCompute(cmdBuf);   // the arm's last pass (the split-KV combine included) wrote the output
        _kvTqSet.TqRotate!.RecordOutput(cmdBuf, output, rows, numHeads, headDim, t.SignsV);
        TurboQuantAttentionCount++;
    }

    private void RecordAttentionArm(
        nint cmdBuf,
        VulkanDevice.Buffer q, VulkanDevice.Buffer k, VulkanDevice.Buffer v, VulkanDevice.Buffer output,
        int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
        int positionOffset, int slidingWindow,
        float softCap, float scaleOverride,
        AttentionMaskMode maskMode, int prefixLen,
        VulkanDevice.Buffer? sinks, TqKvOperands? tq)
    {
        AttentionSpanInvariant.AssertTight(seqKv, positionOffset, seqQ, "Vulkan");

        // F16 / Q8_0 KV: the sink kernels (Flint, #1171) and the dense non-sink chain (#1151, F16 only) have KV twins; anything without one would
        // misread the stored rows as floats, so it refuses instead.
        bool kvF16 = _fwdKvStorage == VulkanKvStorage.F16;
        var blk = BlockSet(_fwdKvStorage);   // Q8_0 / Q4_0 / TurboQuant twins (#1884, #1892); null for F32 / F16
        bool sinkLayer = sinks is not null && _gptOss is not null && !_gptOssDbg.NoSinks;
        if (blk is not null && !sinkLayer && blk.Attention is null)
            throw new NotSupportedException($"{_fwdKvStorage} KV is wired only for sink attention (Flint) and the dense Llama/Mistral/Qwen/Phi chain (#1884); this layer has neither.");
        if (kvF16 && !sinkLayer && _attentionKvF16 is null)
            throw new NotSupportedException("F16 KV is wired only for sink attention (Flint) and the dense Llama/Mistral/Qwen/Phi chain; this layer has neither.");
        var smallRowAttn = blk is not null ? blk.SmallRow : kvF16 ? _smallRowAttnKvF16 : _smallRowAttn;
        var splitKvSink = blk is not null ? blk.SplitKv : kvF16 ? _splitKvAttentionKvF16 : _splitKvAttention;

        // Small-row (2..4 rows) split-KV attention (#996): each row is the 1-row split-KV decode kernel's result (sink merge + window-clipped span on sink
        // layers), instead of the per-token sink kernel (one workgroup per head, whole KV range) / the f16 coopmat flash kernel. MiMo-V2 and gpt-oss only.
        bool rowsSink = sinks is not null && _gptOss is not null && !_gptOssDbg.NoSinks;
        if (seqQ >= 2 && seqQ <= SmallRowAttnMaxRows && smallRowAttn is not null
            && (rowsSink || (sinks is null && Config.Architecture == DotLLM.Core.Configuration.Architecture.MiMoV2))
            && softCap == 0.0f && scaleOverride == 0.0f && maskMode == AttentionMaskMode.Causal
            && headDim <= VulkanSplitKvAttentionKernel.MaxHeadDim
            && (rowsSink || slidingWindow == 0)
            && VulkanSplitKvRowsAttentionKernel.CanServe(seqQ, positionOffset, numHeads, slidingWindow, rowsSink))
        {
            SmallRowAttnCount++;
            ProfNote("attn_splitkv_rows", seqQ, seqKv, numHeads);
            smallRowAttn.Record(cmdBuf, q, k, v, output,
                seqQ: seqQ, numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim, positionOffset: positionOffset,
                slidingWindow: slidingWindow, sinks: rowsSink ? sinks : null);
            return;
        }

        // Attention sinks (#737): only the sink-aware kernels below (split-KV decode, the GQA flash sink twin for prefill (#1200), the
        // reference sink kernel otherwise); the sink-free split-KV / coopmat / flash variants further down would drop the sink term.
        if (sinks is not null && _gptOss is not null && !_gptOssDbg.NoSinks)
        {
            if (softCap != 0.0f || maskMode != AttentionMaskMode.Causal)
                throw new NotSupportedException("gpt-oss sink attention supports only plain causal attention (no soft-cap / non-causal mask).");
            // Decode (#915): split-KV flash-decoding with the sink folded into the merge, over only the sliding window's KV range for windowed layers.
            // The per-token sink kernel below scans every KV tile with one workgroup per head (64 workgroups, strided K reads) and clips nothing.
            if (seqQ == 1 && SinkSplitKvEnabled && splitKvSink is not null && headDim <= VulkanSplitKvAttentionKernel.MaxHeadDim)
            {
                int kvStart = slidingWindow > 0 ? Math.Max(0, positionOffset - slidingWindow + 1) : 0;
                if (VulkanSplitKvAttentionKernel.WouldSplit(seqKv - kvStart, numHeads))
                {
                    GptOssSinkSplitDispatchCount++;
                    if (tq is not null) TurboQuantSplitKvCount++;
                    splitKvSink.Record(cmdBuf, q, k, v, output,
                        seqQ: seqQ, seqKv: seqKv, numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                        positionOffset: positionOffset, slidingWindow: slidingWindow,
                        softCap: 0.0f, scaleOverride: scaleOverride,
                        interPassStamp: DpAttnSplitStamp, sinks: sinks, kvStart: kvStart, tq: tq);
                    return;
                }
            }
            // Prefill (#1200): the GQA flash kernel's sink twin (K / V tiles shared by the query heads of a group, window-clipped start).
            var sinkFlash = blk is not null ? blk.SinkFlash : kvF16 ? _sinkFlashKvF16 : _sinkFlash;
            if (seqQ > 1 && sinkFlash is not null && sinkFlash.CanDispatch(headDim, numHeads, numKvHeads))
            {
                SinkFlashDispatchCount++;
                ProfNote("attn_flash_sink", seqQ, seqKv, numHeads);
                sinkFlash.Record(cmdBuf, q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                    positionOffset: positionOffset, slidingWindow: slidingWindow, scaleOverride: scaleOverride, sinks: sinks, tq: tq);
                return;
            }

            _gptOss.RecordAttentionSinks(cmdBuf, q, k, v, output, sinks,
                seqQ, seqKv, numHeads, numKvHeads, headDim, positionOffset, slidingWindow, scaleOverride,
                _fwdKvStorage, tq);
            return;
        }

        // Decode (seqQ == 1): split the KV range across many workgroups
        // (Flash-Decoding) when the shape is worth splitting — which, with the
        // shipping heuristic, means seqKv >= 17 on any model with <= 128 heads,
        // i.e. nearly every decode step (issue #331). Only seqKv <= 16 falls
        // through to the per-token kernel (bit-identical to before).
        // Each storage reads only its own twins (#1884): a quantized or F16 cache never falls through to an F32 kernel.
        var coopmatAttn = blk is not null ? blk.Coopmat : kvF16 ? _flashAttentionCoopmatKvF16 : _flashAttentionCoopmat;
        var flashAttn = blk is not null ? blk.Flash : kvF16 ? _flashAttentionKvF16 : _flashAttention;
        if (splitKvSink is not null && seqQ == 1
            && headDim <= VulkanSplitKvAttentionKernel.MaxHeadDim
            && VulkanSplitKvAttentionKernel.WouldSplit(seqKv, numHeads))
        {
            if (tq is not null) TurboQuantSplitKvCount++;
            splitKvSink.Record(cmdBuf, q, k, v, output,
                seqQ: seqQ, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: slidingWindow,
                softCap: softCap, scaleOverride: scaleOverride,
                maskMode: maskMode, prefixLen: prefixLen,
                interPassStamp: DpAttnSplitStamp, tq: tq);
            return;
        }
        // Prefill (seqQ > 1): prefer the cooperative-matrix FA kernel (issue
        // #149, llama.cpp FA_COOPMAT1 analogue) over the scalar FA shader.
        // Same tiling, same mask semantics; f16-matmul numerics (see kernel).
        if (seqQ > 1 && PrefillGqaFlashEnabled && (blk is not null ? blk.PrefillGqa : kvF16 ? _prefillGqaFlashKvF16 : _prefillGqaFlash) is { } gqa && gqa.CanDispatch(headDim, numHeads, numKvHeads))
        {
            PrefillGqaFlashCount++;
            ProfNote("attn_flash_gqa", seqQ, seqKv, numHeads);
            gqa.Record(cmdBuf, q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                positionOffset: positionOffset, slidingWindow: slidingWindow,
                softCap: softCap, scaleOverride: scaleOverride, maskMode: maskMode, prefixLen: prefixLen, tq: tq);
            return;
        }
        if (coopmatAttn is not null && seqQ > 1
            && headDim <= coopmatAttn.SupportedMaxHeadDim)
        {
            ProfNote("attn_flash_cm", seqQ, seqKv, numHeads);
            coopmatAttn.Record(cmdBuf, q, k, v, output,
                seqQ: seqQ, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: slidingWindow,
                softCap: softCap, scaleOverride: scaleOverride,
                maskMode: maskMode, prefixLen: prefixLen, tq: tq);
            return;
        }
        if (flashAttn is not null && seqQ > 1 && headDim <= flashAttn.SupportedMaxHeadDim)
        {
            ProfNote("attn_flash", seqQ, seqKv, numHeads);
            flashAttn.Record(cmdBuf, q, k, v, output,
                seqQ: seqQ, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: slidingWindow,
                softCap: softCap, scaleOverride: scaleOverride,
                maskMode: maskMode, prefixLen: prefixLen, tq: tq);
            return;
        }
        if (seqQ > 1) ProfNote("attn_naive", seqQ, seqKv, numHeads);
        (blk is not null ? blk.Attention! : kvF16 ? _attentionKvF16! : _attention).Record(cmdBuf, q, k, v, output,
            seqQ: seqQ, seqKv: seqKv,
            numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
            positionOffset: positionOffset, slidingWindow: slidingWindow,
            softCap: softCap, scaleOverride: scaleOverride,
            maskMode: maskMode, prefixLen: prefixLen, tq: tq);
    }

    /// <summary>
    /// Returns the effective sliding-window size for <paramref name="layer"/>.
    /// Honours <see cref="ModelConfig.PerLayerSlidingWindow"/> when set (each
    /// entry may be null for full attention or a positive int for sliding);
    /// otherwise falls back to the model-wide <see cref="_slidingWindow"/>,
    /// modulated by <see cref="ModelConfig.SlidingWindowPattern"/> (see
    /// <see cref="ResolveLayerSlidingWindow"/>). Used for Gemma 3's interleaved
    /// local/global list and gpt-oss's alternating sliding/dense pattern.
    /// Mirrors the CPU <c>TransformerModel.GetLayerSlidingWindow</c> helper and
    /// CUDA's <c>CudaSlidingWindowResolver</c> (#366).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int GetLayerSlidingWindow(int layer)
        // PerLayerSlidingWindow and the pattern are both defined over the FULL model's layer index;
        // offset the window-local layer to its global index for a pipeline stage (_firstLayer == 0 on a
        // single-device model, so this is a no-op there). Using the local index would flip every
        // layer's windowed/dense role on a stage that starts at an odd layer (pattern = 2).
        => ResolveLayerSlidingWindow(
            _slidingWindow, Config.SlidingWindowPattern, Config.PerLayerSlidingWindow, _firstLayer + layer);

    /// <summary>
    /// Per-layer sliding-window resolution in the Vulkan attention-kernel convention
    /// (<c>0</c> = dense / full attention, positive = window length). Semantics are
    /// exactly the CPU reference <c>TransformerModel.GetLayerSlidingWindow</c>:
    /// an explicit <paramref name="perLayer"/> entry wins (null = dense); otherwise
    /// with no window the layer is dense; with <paramref name="pattern"/> &lt;= 0 the
    /// window applies uniformly; with pattern N &gt; 0 it applies only where
    /// <c>layer % N &lt; N - 1</c> (llama.cpp <c>set_swa_pattern(N, dense_first=false)</c>;
    /// gpt-oss N = 2: even layers windowed, odd dense). Before #480 the pattern was
    /// ignored and the window landed on every layer.
    /// </summary>
    /// <param name="slidingWindow">Model-wide window, <c>0</c> = none.</param>
    /// <param name="pattern"><see cref="ModelConfig.SlidingWindowPattern"/>.</param>
    /// <param name="perLayer"><see cref="ModelConfig.PerLayerSlidingWindow"/>, full-model length.</param>
    /// <param name="globalLayer">Layer index in the FULL model (not stage-local).</param>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int ResolveLayerSlidingWindow(
        int slidingWindow, int pattern, IReadOnlyList<int?>? perLayer, int globalLayer)
    {
        if (perLayer is not null && (uint)globalLayer < (uint)perLayer.Count)
            return perLayer[globalLayer] ?? 0;
        if (slidingWindow <= 0) return 0;
        if (pattern <= 0) return slidingWindow;
        return (globalLayer % pattern) < pattern - 1 ? slidingWindow : 0;
    }

    /// <summary>
    /// Returns the effective <c>scaleOverride</c> push-constant value for the
    /// attention dispatch. <c>0</c> = use the shader default <c>1/sqrt(headDim)</c>;
    /// when <see cref="ModelConfig.QueryPreAttnScalar"/> is set (Gemma 3),
    /// returns <c>1/sqrt(QPAS)</c> so the shader uses Gemma's alternative scale.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private float GetAttentionScaleOverride()
    {
        // Granite attention_multiplier is the scale itself; Gemma query_pre_attn_scalar is 1/sqrt(value).
        if (Config.AttentionScale is float granite && granite > 0.0f) return granite;
        return Config.QueryPreAttnScalar is float qpas && qpas > 0.0f
            ? 1.0f / MathF.Sqrt(qpas)
            : 0.0f;
    }

    /// <summary>Gemma-4 per-layer KV-head count. Delegates to the single source of truth
    /// <see cref="ModelConfig.GetLayerKvHeads"/> (full layers use <see cref="ModelConfig.NumGlobalKvHeads"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int GemmaLayerKvHeads(int layer) => Config.GetLayerKvHeads(layer);

    /// <summary>
    /// Gemma-4 per-layer RoPE (theta, rotated-dim count). Full-attention layers use the
    /// global table with a partial-rotary factor applied to the full head; sliding layers
    /// use the local table at full rotation. Mirrors the CPU <c>GetLayerRope</c> /
    /// global-rope-dim derivation exactly.
    /// </summary>
    private (float Theta, int RopeDim) GemmaLayerRope(int layer)
    {
        if (Config.GlobalRoPEConfig is RoPEConfig gcfg && Config.IsFullAttentionLayer(layer))
        {
            int baseDim = gcfg.DimensionCount > 0 ? gcfg.DimensionCount : (Config.GlobalHeadDim ?? Config.HeadDim);
            float prf = Config.PartialRotaryFactor ?? 1.0f;
            int rotated = (int)MathF.Floor(prf * baseDim) & ~1; // round down to even
            if (rotated < 2) rotated = 2;
            return (gcfg.Theta, Math.Min(rotated, baseDim));
        }
        var s = Config.RoPEConfig!.Value;
        return (s.Theta, s.DimensionCount > 0 ? s.DimensionCount : Config.HeadDim);
    }

    /// <summary>
    /// Wires llama.cpp <c>rope_freqs.weight</c> factors (Llama-3.x) and Mistral-3 attention temperature
    /// into the dense forward (issue #743). No-op for every model that carries neither.
    /// </summary>
    private void ConfigureDenseRopeFactorsAndAttnTemperature(
        VulkanDevice device, string spvDir, ModelConfig config, float[]? factorsRaw, int ropeDim, float ropeTheta)
    {
        if (config.MlaConfig is not null) return;
        float[]? factors = DotLLM.Models.Architectures.DenseRopeFreqFactors.Select(config, factorsRaw, ropeDim);
        bool temp = config.AttnTemperatureScale != 0f;
        // Gemma-3 dual RoPE: dense (non-Gemma-4) models carrying a GlobalRoPEConfig rotate their full-attention
        // layers with a separate theta (+ optional linear scale), which the theta-driven kernels cannot express.
        bool dual = config.Architecture is DotLLM.Core.Configuration.Architecture.Gemma3 or DotLLM.Core.Configuration.Architecture.MiMoV2
            && config.GlobalRoPEConfig is not null;
        if (factors is null && !temp && !dual) return;
        int half = ropeDim / 2;
        var inv = new float[half];
        for (int i = 0; i < half; i++)
            inv[i] = 1.0f / (MathF.Pow(ropeTheta, 2.0f * i / ropeDim) * (factors is null ? 1.0f : factors[i]));
        var buf = device.Allocate((long)half * sizeof(float));
        device.Upload(inv.AsSpan(), buf);
        _ropeInvFreqBuf = buf;
        _ropeInvFreq = RopeInvFreqF32Kernel.Create(device, spvDir);
        _attnTempScale = config.AttnTemperatureScale;
        _attnTempFloor = temp ? config.AttnTemperatureFloorScale : 0;
        if (dual)
        {
            var g = config.GlobalRoPEConfig!.Value;
            int gDim = g.DimensionCount > 0 ? g.DimensionCount : config.HeadDim;
            if (gDim != ropeDim)
                throw new NotSupportedException(
                    $"{config.Architecture} local/global RoPE rotate different dim counts ({ropeDim} vs {gDim}); not implemented on Vulkan.");
            float lin = g.ScalingType == RoPEScalingType.Linear && g.ScalingFactor > 1f ? g.ScalingFactor : 1f;
            var ginv = new float[half];
            for (int i = 0; i < half; i++)
                ginv[i] = 1.0f / (MathF.Pow(g.Theta, 2.0f * i / gDim) * lin);
            _globalRopeInvFreqBuf = device.Allocate((long)half * sizeof(float));
            device.Upload(ginv.AsSpan(), _globalRopeInvFreqBuf);
        }
    }

    /// <summary>Records the dense Q/K RoPE: the inverse-frequency kernel when #743 features are active, else the theta kernel.</summary>
    /// <summary>
    /// OLMo 2 (no pre-norm): materialises the raw residual stream in <c>NormOutput</c> (the buffer the projections read
    /// everywhere else) with a device copy, barrier-ordered against the surrounding compute dispatches.
    /// </summary>
    private void RecordCopyHiddenToNormOutput(nint cmdBuf, int elements)
    {
        BarrierComputeToTransfer(cmdBuf);
        RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.NormOutput,
            srcOffset: 0, dstOffset: 0, size: (ulong)elements * sizeof(float));
        BarrierTransferToCompute(cmdBuf);
    }

    private void RecordDenseRope(nint cmdBuf, int layer, int seqLen, int numHeads, int numKvHeads, int headDim)
    {
        if (_ropeInvFreq is not null)
            _ropeInvFreq.Record(cmdBuf, _state.Q, _state.K, _state.PositionsBuffer,
                _globalRopeInvFreqBuf is not null && Config.IsFullAttentionLayer(_firstLayer + layer)
                    ? _globalRopeInvFreqBuf : _ropeInvFreqBuf!,
                seqLen: seqLen, numHeads: numHeads, numKvHeads: numKvHeads,
                headDim: headDim, ropeDim: _ropeDim, theta: _ropeTheta,
                variant: _ropeVariant, tempScale: _attnTempScale, tempFloor: _attnTempFloor);
        else
            _rope.Record(cmdBuf, _state.Q, _state.K, _state.PositionsBuffer,
                seqLen: seqLen, numHeads: numHeads, numKvHeads: numKvHeads,
                headDim: headDim, ropeDim: _ropeDim, theta: _ropeTheta,
                variant: _ropeVariant);
    }

    /// <summary>
    /// Lazily-allocated unit-gamma (all-ones) [maxHeadDim] vector for Gemma-4's
    /// weight-less V-norm (per-kv-head RMSNorm with no learned scale). Host-visible
    /// so the single tiny upload is trivial; read-only thereafter.
    /// </summary>
    private VulkanDevice.Buffer Gemma4OnesVec()
    {
        if (_gemma4OnesVec is null)
        {
            // Sized for the widest unit-gamma RMSNorm consumer: the per-kv-head V-norm
            // (n = headDim) AND the DiffusionGemma canvas weight-less rms_noscale (n = hidden).
            int len = Math.Max(Math.Max(Config.HeadDim, Config.GlobalHeadDim ?? 0), Config.HiddenSize);
            var ones = new float[len];
            Array.Fill(ones, 1.0f);
            var buf = _device.Allocate((long)len * sizeof(float));
            _device.Upload(ones.AsSpan(), buf);
            _gemma4OnesVec = buf;
        }
        return _gemma4OnesVec;
    }

    /// <summary>
    /// DiffusionGemma region split P (prompt length) for the current forward: the
    /// Hybrid prefix length clamped to [0, seqLen]. Canvas rows are [P, seqLen).
    /// Returns 0 when not a diffusion-region forward (AR gemma4 / Causal / Bidirectional)
    /// — so every region delta is inert and the AR path is byte-identical.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int DiffusionRegionPrefix(int seqLen)
    {
        if (Config.DiffusionConfig is null) return 0;
        if (_diffusionMaskMode != AttentionMaskMode.Hybrid) return 0;
        int p = _diffusionPrefixLen;
        if (p < 0) p = 0;
        if (p > seqLen) p = seqLen;
        return p;
    }

    /// <summary>
    /// Refusal text for gpt-oss on Vulkan (#480). One definition, shared by
    /// <see cref="RejectUnsupportedArchitecture"/> and <see cref="VulkanModelLoader.CreateFromGguf"/>,
    /// so the two cannot drift. Names the missing features so the caller knows what would have
    /// silently gone wrong.
    /// </summary>
    internal const string GptOssUnsupportedMessage =
        "Architecture GptOss (gpt-oss) is only supported on the single-device Vulkan model (VulkanTransformerModel): "
        + "the Vulkan pipeline-parallel and hybrid Vulkan+CUDA models do not wire its per-head attention sinks "
        + "nor its dense YaRN RoPE scaling, so loading it there would silently produce wrong output rather "
        + "than fail. Use a single Vulkan device, the CPU backend, or CUDA for gpt-oss checkpoints.";

    /// <summary>
    /// The GGUF/HF extractors default DeepSeek-style MLA to the CPU-only hybrid latent cache. The
    /// Vulkan path runs the mathematically equivalent expanded cache, so loaders strip the flags
    /// instead of rejecting a config the user never chose explicitly (#742: GLM-4.7-Flash).
    /// </summary>
    internal static ModelConfig NormalizeMlaCacheForVulkan(ModelConfig config)
        => config.MlaConfig is { UseLatentCache: true } or { UseHybridMlaCache: true }
            ? config with { MlaConfig = config.MlaConfig with { UseLatentCache = false, UseHybridMlaCache = false } }
            : config;

    internal static void RejectUnsupportedArchitecture(ModelConfig config, bool allowGptOss = false)
    {
        // Architectures with a dedicated Vulkan model class must say so BEFORE the generic
        // "hybrid unsupported" message below — Qwen3MoeHybrid / Qwen3HybridDense / NemotronH
        // all carry a HybridLayout, but VulkanQwen3MoeHybridTransformerModel,
        // VulkanQwen3HybridDenseTransformerModel and VulkanNemotronHTransformerModel exist and
        // are reached via VulkanModelLoader.CreateFromGguf. Reporting them as "not supported
        // on the Vulkan backend yet" is simply untrue and sends the caller down a dead end
        // (issue #324).
        // glm4moe (#1600): the single-device model (allowGptOss) runs it; the pipeline / hybrid hosts keep the refusal.
        if (!(allowGptOss && config.Architecture is DotLLM.Core.Configuration.Architecture.Glm4Moe or DotLLM.Core.Configuration.Architecture.MuseGlimmer))
            TransformerWeights.ThrowIfArchitectureNeedsDedicatedLoader(config);
        // Muse Glimmer (#2410): the single-device model runs it; the pipeline-parallel and hybrid Vulkan+CUDA hosts wire none of the gate / ring.
        if (config.Architecture == DotLLM.Core.Configuration.Architecture.MuseGlimmer && !allowGptOss)
            throw new NotSupportedException(MuseGlimmerConfig.UnsupportedMessage("Vulkan pipeline-parallel / hybrid"));

        // Mellum (#2504): per-layer YaRN-on-full / plain-on-SWA RoPE has no Vulkan table; the generic host would run it with the wrong RoPE.
        if (config.Architecture == DotLLM.Core.Configuration.Architecture.Mellum)
            throw new NotSupportedException(ModelConfig.MellumUnsupportedMessage("Vulkan"));

        // MiMo-V2 (#936): V head_dim != QK head_dim, SWA ring + sinks, packed low-bit expert banks - none of it exists in the Vulkan
        // attention/KV/MoE paths. Loading through the dense model would run and be silently wrong.
        if (config.Architecture == DotLLM.Core.Configuration.Architecture.MiMoV2 && !allowGptOss)
            throw new NotSupportedException(ModelConfig.MiMoV2UnsupportedMessage("Vulkan"));

        // Flint (#1171): the single-device model runs it (all-layer sinks, NoPE full layers, ungated shared expert, Q4_1 kernels, F16 KV).
        // The pipeline-parallel and hybrid Vulkan+CUDA models wire none of that.
        if (config.Architecture == DotLLM.Core.Configuration.Architecture.Flint && !allowGptOss)
            throw new NotSupportedException(ModelConfig.FlintUnsupportedMessage("Vulkan pipeline-parallel / hybrid"));

        // gpt-oss (#480): the dense VulkanTransformerModel would load it and produce wrong output
        // with no error — see GptOssUnsupportedMessage. Checked here (not only in
        // VulkanModelLoader.CreateFromGguf) because every factory on this class calls this first,
        // which closes the side doors: direct LoadFromGguf callers (benchmarks), the Vulkan pipeline
        // model's stages, and HybridVulkanCudaTransformerModel's Vulkan half.
        if (config.Architecture == DotLLM.Core.Configuration.Architecture.GptOss)
        {
            // #737: the single-device dense model implements gpt-oss (sinks, YaRN, OAI SwiGLU, MXFP4
            // experts). Every other entry point (pipeline stages, hybrid Vulkan+CUDA, prebuilt-weights
            // stage builds) still refuses: none of them wire the gpt-oss kernels.
            if (!allowGptOss)
                throw new NotSupportedException(GptOssUnsupportedMessage);
            if (config.Moe is null)
                throw new NotSupportedException(
                    "Architecture GptOss on Vulkan requires a MoE config (routed MXFP4 experts); this config has none.");
        }

        if (config.HybridLayout is not null || config.SsmConfig is not null || config.Mamba3Config is not null)
            throw new NotSupportedException("Hybrid SSM / Mamba architectures are not supported on the Vulkan backend yet.");
        // MLA: latent / hybrid cache modes are CPU-only for now; the Vulkan
        // path runs the Phase A expanded cache (MlaVulkanKvCache) which
        // matches the CPU expanded path. Reject the latent flags so callers
        // don't silently get a different attention math.
        if (config.MlaConfig is { UseLatentCache: true } or { UseHybridMlaCache: true })
            throw new NotSupportedException(
                "MLA latent / hybrid KV-cache modes are not supported on the Vulkan backend yet; use the default expanded cache.");
        // Gemma-4 MoE autoregressive forward (gemma4) IS now supported on the
        // Vulkan backend (RecordGemma4Attention + RecordGemma4Ffn; experts
        // host-dequantised to F32 at load). DiffusionGemma generation additionally
        // needs the non-causal canvas attention + region-aware embed / self-cond,
        // which are not wired here yet — but the cacheless gemma4 backbone runs.
    }

    /// <summary>
    /// True if <paramref name="positions"/> is ascending-contiguous (each entry is the
    /// previous plus one) — the shape <see cref="RopeKvWriteF32Kernel"/> and
    /// <see cref="VulkanKvCache.RecordUpdate"/>'s fast path both require. Mirrors
    /// <c>VulkanKvCache.IsContiguousAscending</c> (private there); duplicated here since the
    /// fused-path gate at the call site needs to check BEFORE deciding whether to invoke
    /// <see cref="VulkanKvCache.RecordUpdate"/> at all.
    /// </summary>
    private static bool IsContiguousAscending(ReadOnlySpan<int> positions)
    {
        for (int i = 1; i < positions.Length; i++)
        {
            if (positions[i] != positions[i - 1] + 1)
                return false;
        }
        return true;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => Forward(tokenIds, positions, deviceId, kvCache: null);

    /// <inheritdoc/>
    /// <remarks>
    /// Causal (the default) routes to the byte-identical autoregressive forward. The non-causal
    /// modes (Bidirectional / Hybrid) are supported ONLY for DiffusionGemma (a gemma4 backbone with
    /// a non-null <see cref="ModelConfig.DiffusionConfig"/>): the canvas region attends bidirectionally
    /// (Hybrid keeps the prompt prefix causal), the canvas embedding gets the region-aware
    /// rms_noscale (+ self-conditioning), and the LM head runs over every position — returning
    /// <c>[seqLen, vocab]</c> for the denoise generator. A non-null KV-cache with a non-causal mask
    /// is rejected (PR-3): the diffusion forward is cacheless (the PKV seam carries its own cache).
    /// </remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
        IKvCache? kvCache, ILoraAdapter? adapter, AttentionMaskSpec maskSpec)
    {
        if (maskSpec.IsCausal)
            return Forward(tokenIds, positions, deviceId, kvCache, adapter);

        if (Config.DiffusionConfig is null || !Config.Gemma4DualFfn)
            throw new NotSupportedException(
                $"{nameof(VulkanTransformerModel)} supports non-causal attention only for DiffusionGemma "
                + $"(gemma4 backbone with a diffusion config); mask mode {maskSpec.Mode}.");
        if (kvCache is not null)
            throw new NotSupportedException(
                "A non-null KV-cache with a non-causal mask is not supported (the diffusion forward is cacheless).");
        if (adapter is not null) RequireAdapterAcceptable(adapter);   // #2159: a region-scoped / self-conditioning / expert entry is refused here, before the mask state is set

        _diffusionMaskMode = maskSpec.Mode;
        _diffusionPrefixLen = maskSpec.Mode == AttentionMaskMode.Hybrid ? maskSpec.PrefixLength : 0;
        try
        {
            // The adapter overload applies the (region-free) delta to every row of the unified [prompt | canvas] forward: the same as the CPU model for an adapter with no
            // encoder / decoder split.
            return adapter is null ? Forward(tokenIds, positions, deviceId, kvCache: null)
                                   : Forward(tokenIds, positions, deviceId, kvCache: null, adapter);
        }
        finally
        {
            _diffusionMaskMode = AttentionMaskMode.Causal;
            _diffusionPrefixLen = 0;
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Supported on the DiffusionGemma backbone (gemma4 tower + diffusion config). PKV reuses the
    /// per-layer prompt K/V across denoise steps; the cacheless diffusion forward remains correct
    /// and is unaffected when PKV is off.
    /// </remarks>
    public bool SupportsDiffusionPromptKv => Config.DiffusionConfig is not null && Config.Gemma4DualFfn;

    /// <inheritdoc/>
    public void DiffusionPrefillPromptKv(
        ReadOnlySpan<int> promptTokens, ReadOnlySpan<int> positions, DiffusionPromptKvStore store)
        => DiffusionPrefillPromptKv(promptTokens, positions, store, adapter: null);

    /// <inheritdoc/>
    /// <remarks>The adapter (#2159) is applied to the prompt rows, so the captured K/V are the adapter-applied ones the unified forward computes; the store must be decoded with the same adapter.</remarks>
    public void DiffusionPrefillPromptKv(
        ReadOnlySpan<int> promptTokens, ReadOnlySpan<int> positions, DiffusionPromptKvStore store, ILoraAdapter? adapter)
    {
        ArgumentNullException.ThrowIfNull(store);
        if (adapter is not null) RequireAdapterAcceptable(adapter);
        if (!SupportsDiffusionPromptKv)
            throw new NotSupportedException("DiffusionPrefillPromptKv requires a DiffusionGemma (gemma4) model.");
        if (promptTokens.Length == 0)
            throw new ArgumentException("Prompt must be non-empty for PKV prefill.", nameof(promptTokens));
        if (promptTokens.Length != positions.Length)
            throw new ArgumentException("promptTokens and positions length mismatch.", nameof(positions));

        int p = promptTokens.Length;
        int numLayers = Config.NumLayers;
        // Per-layer KV block width (nKvHead*headDim) — sliding vs global layers differ.
        Span<int> kvBlockElems = numLayers <= 256 ? stackalloc int[numLayers] : new int[numLayers];
        for (int l = 0; l < numLayers; l++)
            kvBlockElems[l] = GemmaLayerKvHeads(l) * Config.GetLayerHeadDim(l);
        // The adapter's upload and scratch are admitted FIRST (#2143 review of #2188): a refusal must leave both stores (the caller's and this model's device-resident one) untouched.
        if (adapter is not null) PrepareAdapter(adapter, p);
        // The CPU-side store mirrors PromptLen for the generator's bookkeeping.
        store.BeginPrefill(p, kvBlockElems);
        // The device-resident store holds the actual K/V (allocated/grown OUTSIDE recording).
        _pkvStore ??= new VulkanDiffusionPromptKv(_device, numLayers);
        _pkvStore.BeginPrefill(p, kvBlockElems);
        if (_pkvStore.LastBeginReallocated) InvalidateKernelCaches();

        _pkvPromptLen = p;
        _pkvPhase = DiffusionKvPhase.Prefill;
        // Hybrid(P) with P == seqLen ⇒ every prompt row is in the causal prefix (the region
        // deltas are inert exactly as the unified forward's prompt rows). No SC on the prompt.
        _diffusionMaskMode = AttentionMaskMode.Hybrid;
        _diffusionPrefixLen = p;
        try
        {
            // Run the layer stack only — the prefill needs the captured K/V, not the LM head.
            if (adapter is null) Forward(promptTokens, positions, deviceId: -1, kvCache: null);
            else Forward(promptTokens, positions, deviceId: -1, kvCache: null, adapter);
        }
        finally
        {
            _pkvPhase = DiffusionKvPhase.None;
            _diffusionMaskMode = AttentionMaskMode.Causal;
            _diffusionPrefixLen = 0;
        }
    }

    /// <inheritdoc/>
    public ITensor DiffusionDecodeWithPromptKv(
        ReadOnlySpan<int> canvasTokens, ReadOnlySpan<int> positions, int deviceId,
        DiffusionPromptKvStore store)
        => DiffusionDecodeWithPromptKv(canvasTokens, positions, deviceId, store, adapter: null);

    /// <inheritdoc/>
    public ITensor DiffusionDecodeWithPromptKv(
        ReadOnlySpan<int> canvasTokens, ReadOnlySpan<int> positions, int deviceId,
        DiffusionPromptKvStore store, ILoraAdapter? adapter)
    {
        ArgumentNullException.ThrowIfNull(store);
        if (adapter is not null) RequireAdapterAcceptable(adapter);
        if (!SupportsDiffusionPromptKv)
            throw new NotSupportedException("DiffusionDecodeWithPromptKv requires a DiffusionGemma (gemma4) model.");
        if (_pkvStore is null || _pkvStore.PromptLen <= 0)
            throw new InvalidOperationException("PKV store is empty — run DiffusionPrefillPromptKv first.");
        if (canvasTokens.Length == 0)
            throw new ArgumentException("Canvas must be non-empty for PKV decode.", nameof(canvasTokens));
        if (canvasTokens.Length != positions.Length)
            throw new ArgumentException("canvasTokens and positions length mismatch.", nameof(positions));

        int c = canvasTokens.Length;
        int p = _pkvStore.PromptLen;
        // Pre-allocate the K/V concat scratch (max per-layer KV width × (P+C)) BEFORE recording —
        // growth may invalidate descriptor caches, which is unsafe mid-command-buffer.
        int maxKvStride = 0;
        for (int l = 0; l < Config.NumLayers; l++)
            maxKvStride = Math.Max(maxKvStride, GemmaLayerKvHeads(l) * Config.GetLayerHeadDim(l));
        EnsurePkvConcat((long)(p + c) * maxKvStride * sizeof(float));

        _pkvPromptLen = p;
        _pkvPhase = DiffusionKvPhase.Decode;
        // Bidirectional spec so the region embed (p == 0 ⇒ all C rows are canvas) and region
        // scalar treat every decode row as canvas; the actual [prompt|canvas] attention is built
        // from the cached prompt K/V inside RecordGemma4Attention.
        _diffusionMaskMode = AttentionMaskMode.Bidirectional;
        _diffusionPrefixLen = 0;
        try
        {
            return adapter is null ? Forward(canvasTokens, positions, deviceId, kvCache: null)
                                   : Forward(canvasTokens, positions, deviceId, kvCache: null, adapter);
        }
        finally
        {
            _pkvPhase = DiffusionKvPhase.None;
            _diffusionMaskMode = AttentionMaskMode.Causal;
            _diffusionPrefixLen = 0;
        }
    }

    /// <summary>Lazily (re)allocates the device-local PKV K/V concat scratch to <paramref name="bytes"/> each.</summary>
    private (VulkanDevice.Buffer k, VulkanDevice.Buffer v) EnsurePkvConcat(long bytes)
    {
        if (_pkvKConcat is null || _pkvConcatCapacityBytes < bytes)
        {
            _pkvKConcat?.Dispose();
            _pkvVConcat?.Dispose();
            _pkvKConcat = _device.AllocateDeviceLocal(bytes);
            _pkvVConcat = _device.AllocateDeviceLocal(bytes);
            _pkvConcatCapacityBytes = bytes;
            InvalidateKernelCaches();
        }
        return (_pkvKConcat!, _pkvVConcat!);
    }

    /// <inheritdoc/>
    public void SetDiffusionSelfCond(ReadOnlySpan<float> prevCanvasLogits, int canvasLen, float scUse)
    {
        if (scUse > 0f && !prevCanvasLogits.IsEmpty && canvasLen > 0)
        {
            // checked: canvasLen × vocab wraps int at ~16.6 k canvas tokens for a
            // 129 k vocab, and a wrapped-positive `need` would silently under-copy
            // (and under-validate) the self-conditioning logits. Matches the
            // `checked(simpleCount * vocabSize)` guards on the batched-logits paths.
            int need = checked(canvasLen * Config.VocabSize);
            if (prevCanvasLogits.Length < need)
                throw new ArgumentException(
                    $"prevCanvasLogits length {prevCanvasLogits.Length} < canvasLen*vocab {need}.",
                    nameof(prevCanvasLogits));
            if (_scPrevLogits is null || _scPrevLogits.Length < need)
                _scPrevLogits = new float[need];
            prevCanvasLogits[..need].CopyTo(_scPrevLogits);
            _scCanvasLen = canvasLen;
            _scUse = scUse;
        }
        else
        {
            _scCanvasLen = 0;
            _scUse = 0f;
        }
    }

    /// <summary>
    /// LoRA-aware forward. When <paramref name="adapter"/> is non-null, each
    /// adapted projection (q/k/v/o + gate/up/down on the standard transformer
    /// path) adds <c>scale × (x · B) · A</c> on top of the base projection.
    /// When null, this is byte-equivalent to the 4-arg overload.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Mirrors the CPU <c>TransformerModel.Forward</c> 5-arg overload: a
    /// per-call <see cref="_currentLora"/> field is set/cleared via
    /// try/finally around the inner forward; <see cref="MaybeApplyLoraDelta"/>
    /// at every standard projection site in the inner forward checks the
    /// field and applies the LoRA delta as an extra dispatch chain.
    /// </para>
    /// <para>
    /// MLA-attention (DeepSeek-V2/V3) and MoE-FFN adapter targets are
    /// rejected at validation time — they are deferred follow-ups.
    /// </para>
    /// </remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
    {
        if (_loraReleased is { IsEmpty: false }) DrainReleasedLora();   // #2143: on this model's thread, before anything of this forward is recorded
        if (adapter is null)
            return Forward(tokenIds, positions, deviceId, kvCache);

        RequireAdapterAcceptable(adapter);   // #2108: sites, compatibility, absorbed-MLA kv_b and expert shapes, all before any device work
        if (!LoraOwnershipGuardDisabled) KvAdapterOwnership.Require(kvCache, KvAdapterOwnership.Applied(adapter), positions);   // #2359: before the factors are uploaded
        if (!_releasedUploads.IsEmpty) DrainReleasedUploads();   // #2143: on this model's thread, before anything of this forward is recorded
        if (LoraScale.IsZero(adapter))
            return Forward(tokenIds, positions, deviceId, kvCache);   // #2131: a zero delta would still turn -0 into +0; the base forward is bit-identical

        // Resolve / lazy-upload device-side LoRA buffers. Subsequent forwards
        // with the same adapter hit the cache and pay zero upload cost.
        // Routed experts packed (#2131), every other admitted site staged (#2215); 16-bit factors on the Gemma 4 backbone (#2159). A split host's batch pins the windows it
        // prepared (_loraPinned, #2143), so this request's upload never evicts another request's prepared one under memory pressure.
        var vkLora = _loraCache.GetOrAdd(adapter, ChooseLoraFactorFormat(adapter), _loraSiteContract, _loraPinned);
        _loraReleased?.Watch(adapter);   // #2143: dropped from the cache when the registry releases it
        LastLoraFormat = vkLora.Format;
        LastLoraTmpBf16 = vkLora.Format != VulkanLoraAdapter.FactorFormat.F32 && LoraTmpBf16Wanted;
        LastLoraDeviceBytes = vkLora.DeviceBytes;
        bool uploadsChanged = _loraCache.Epoch != _loraCacheEpochSeen;   // an eviction (#2131 review) may have freed buffers a cached set still names
        _loraCacheEpochSeen = _loraCache.Epoch;

        // Size LoRA scratch for this adapter's largest output dim. seqLen is
        // honoured via _state._capacitySeqLen (set in EnsureCapacity below
        // when the inner Forward runs); EnsureLoraScratch is called from
        // here AFTER EnsureCapacity has run by routing through the inner
        // Forward — but the inner Forward needs the scratch to exist
        // already. So we EnsureCapacity ourselves first, then EnsureLora.
        int seqLen = tokenIds.Length;
        if (seqLen == 0) throw new ArgumentException("tokenIds must be non-empty.", nameof(tokenIds));
        EnsureLoraForwardScratch(vkLora, seqLen);
        PrepareLayerDora(vkLora);   // #2375: DoRA g of the layer sites, uploaded once per staged adapter
        if (VulkanModelSiteLora.AnyActive(vkLora)) ModelSite.Prepare(vkLora, seqLen);   // #2333: the model sites' own F32 tmp, sized before anything is recorded
        // The LoRA delta kernels' descriptor caches grow without bound within a forward (#2143: chained pools, no mid-forward throw) but never evict, so the sets of a previous adapter are dead weight:
        // switching adapters starts from empty caches.
        if (!ReferenceEquals(_loraCachesFor, adapter) || uploadsChanged)
        {
            if (_loraCachesFor is not null && !ReferenceEquals(_loraCachesFor, adapter)) LoraCacheSwitchResets++;
            _loraDeltaGemvFused?.InvalidateDescriptorCache();
            _moeIndexedLoraDelta?.InvalidateDescriptorCache();
            InvalidateLoraW16Caches();   // the Gemma 4 16-bit delta kernels (#2159)
            // The MLA head kernels (#2158) bind the factor buffers too: an evicted upload's sets must go with it.
            _mlaLoraHead?.InvalidateDescriptorCache();
            _mlaLoraHeadBo?.InvalidateDescriptorCache();
            _mlaLoraHeadBx?.InvalidateDescriptorCache();
            _loraCachesFor = adapter;
        }

        _currentLora = vkLora;
        try
        {
            return Forward(tokenIds, positions, deviceId, kvCache);
        }
        finally
        {
            _currentLora = null;
        }
    }

    /// <summary>
    /// Uploads <paramref name="adapter"/>'s factors and sizes the activation and LoRA scratch for <paramref name="rows"/> tokens, ahead of the forward (#2143): a model
    /// split across devices calls this for EVERY device before any of them runs, so an upload or allocation failure cannot leave another device's KV advanced.
    /// Idempotent; the forward's own calls then find everything in place. Call on this model's forward thread.
    /// </summary>
    /// <param name="adapter">The adapter (for a pipeline stage, its window).</param>
    /// <param name="rows">Tokens of the coming forward.</param>
    /// <param name="keep">
    /// Every window the coming batch will run on this model (a batch prepares them all before any runs): none of them is evicted to make room for another (the cache
    /// evicts least-recently-used uploads under memory pressure, #2131), here or in the batch's forwards. Null for a single forward; replaces the previous batch's set.
    /// </param>
    internal void PrepareAdapter(ILoraAdapter adapter, int rows, IReadOnlySet<ILoraAdapter>? keep = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        RequireAdapterAcceptable(adapter);
        if (!_releasedUploads.IsEmpty) DrainReleasedUploads();
        _loraPinned = keep;
        if (LoraScale.IsZero(adapter)) return;   // #2131: the forward runs the base path for it; nothing to upload
        var vkLora = _loraCache.GetOrAdd(adapter, ChooseLoraFactorFormat(adapter), _loraSiteContract, keep);   // the forward's own key (#2215, #2159): one upload
        EnsureLoraForwardScratch(vkLora, rows);
        PrepareLayerDora(vkLora);   // #2375
        if (VulkanModelSiteLora.AnyActive(vkLora)) ModelSite.Prepare(vkLora, rows);   // #2333
    }

    private IReadOnlySet<ILoraAdapter>? _loraPinned;   // the windows of the batch PrepareAdapter last prepared (#2143); null outside a batch

    // Activation + LoRA scratch for an adapter forward of `rows` tokens; shared by the forward and PrepareAdapter (#2143) so a split's prepare sizes exactly what the forward needs.
    private void EnsureLoraForwardScratch(VulkanLoraAdapter vkLora, int rows)
    {
        bool resized = _state.EnsureCapacity(rows);
        // The absorbed kv_b chains use neither LoraDelta nor LoraDeltaSum, so their wide output (heads * (nope + v)) must not size those F32 scratches. The floor of 1 also
        // covers an experts-only adapter, which has no token-level site (the packed expert kernel keeps its stage-1 tmp in shared memory).
        bool loraResized = _state.EnsureLoraScratch(Math.Max(vkLora.Rank, vkLora.MaxLayerSiteRank), Math.Max(1, _mlaAbsorbed ? vkLora.MaxOutputDimExcept("kv_b_proj") : vkLora.MaxOutputDim));
        if (_mlaAbsorbed && vkLora.Has("kv_b_proj"))
            loraResized |= _state.EnsureMlaLoraHeadTmp(Config.NumAttentionHeads * vkLora.Rank * (MlaHeadTmpBf16 ? sizeof(ushort) : sizeof(float)));   // [seqLen, heads * rank] stage-1 scratch of the absorbed kv_b delta (#2158)
        if (resized || loraResized)
            InvalidateKernelCaches();
    }

    // Adapters released by their owner (#2143), matched by root so the uploads of every view (a pipeline window, a scaled view) go with it. Drained on the forward thread.
    private readonly System.Collections.Concurrent.ConcurrentQueue<ILoraAdapter> _releasedUploads = new();

    /// <summary>
    /// Queues the release of every upload of <paramref name="adapter"/> (any view of it, matched by <see cref="LoraAdapterIdentity.Root"/>); dropped at this model's next
    /// adapter forward or <see cref="PrepareAdapter"/>, on its own thread. Any thread.
    /// </summary>
    /// <param name="adapter">The released adapter.</param>
    internal void ReleaseAdapterUploads(ILoraAdapter adapter) => _releasedUploads.Enqueue(LoraAdapterIdentity.Root(adapter));

    private void DrainReleasedUploads()
    {
        bool dropped = false;
        while (_releasedUploads.TryDequeue(out var root))
        {
            if (_loraValidated is { } v && ReferenceEquals(LoraAdapterIdentity.Root(v), root)) _loraValidated = null;
            // The weak admitted table keeps verdicts of a released adapter only as long as something references it; a released adapter is not passed again.
            dropped |= _loraCache.RemoveRoot(root) > 0;
        }
        if (dropped) InvalidateKernelCaches();   // a freed buffer handle can be recycled: no descriptor set may still name one
    }

    /// <summary>
    /// Phase 5f — Vulkan ForwardBatch override. Fuses the intra-block matmuls
    /// (RMSNorm + Q/K/V/O + gate/up/down + lm_head) across <c>N</c> in-flight
    /// sequences into single dispatches at <c>seqLen = Σ N_i</c>, while keeping
    /// attention per-seq (each sequence has its own <see cref="VulkanKvCache"/>
    /// + own positionOffset). The win amortises ~30 layers × 7 dispatch / submit
    /// overheads × N sequences for the per-iter overhead, on top of the GEMM
    /// vs. <c>N</c> GEMV throughput edge.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Sequences that target features the batched path doesn't yet cover are
    /// peeled off and run through the existing per-seq <c>Forward(... adapter)</c>
    /// loop. The fall-through set is: MLA layers (<c>_weights.Layers[*].Mla != null</c>),
    /// MoE layers, LoRA-active sequences, and sequences whose KV-cache is not a
    /// <see cref="VulkanKvCache"/>. The remaining "simple" sequences run through
    /// the batched path below.
    /// </para>
    /// <para>
    /// The per-seq attention sub-loop copies each seq's Q-slice from the batched
    /// <see cref="VulkanForwardState.Q"/> into <see cref="VulkanForwardBatchScratch.PerSeqQ"/>,
    /// updates that seq's KV-cache from the batched <see cref="VulkanForwardState.K"/>/
    /// <see cref="VulkanForwardState.V"/> slices, runs <see cref="AttentionF32Kernel.Record"/>
    /// with the seq's positionOffset, then copies the per-seq attention output
    /// back into the batched <see cref="VulkanForwardState.AttnOutput"/> slot.
    /// The PerSeqQ / PerSeqAttn scratch is reused across both layers and
    /// sequences within a layer — barriers serialise them.
    /// </para>
    /// <para>
    /// For the lm_head: only the last hidden row of each simple sequence is
    /// fed into the head (matching <c>Forward</c>'s contract that the Vulkan
    /// return is <c>[1, vocab]</c>). The last rows are gathered into
    /// <see cref="VulkanForwardBatchScratch.LastRowHidden"/> at slot <c>i</c>,
    /// a single batched RMSNorm + lm_head matmul produces
    /// <c>[N_simple, vocab]</c> in <see cref="VulkanForwardBatchScratch.BatchedLogits"/>,
    /// and per-seq <c>[1, vocab]</c> host tensors are split out post-submit.
    /// </para>
    /// </remarks>
    public IReadOnlyList<ITensor> ForwardBatch(
        IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        // A trimmed pipeline stage (stubbed embedding table and/or stubbed LM head) cannot serve the
        // fused batched path — it gathers embeddings and runs the batched lm_head. Pipeline batching
        // lives in VulkanPipelineTransformerModel.ForwardBatch, which drives the stages per-sequence.
        if (_headless || _noTokenEmbed)
            throw new InvalidOperationException(
                "ForwardBatch is not supported on a trimmed pipeline stage; " +
                "use VulkanPipelineTransformerModel.ForwardBatch.");
        if (requests.Count == 0) return Array.Empty<ITensor>();
        if (requests.Count == 1)
        {
            return new[] { ForwardRequest(requests[0], deviceId) };
        }

        // #2359: every cache of the batch must be continuable by its request before ANY request runs (a refusal leaves every cache as it was); the fused path below
        // never reaches the per-sequence forward, so the batch binds here.
        if (!LoraOwnershipGuardDisabled) { KvAdapterOwnership.RequireBatch(requests); KvAdapterOwnership.BindBatch(requests); }

        // #2131 review: every adapter of the batch is admitted (sites, then the device memory its upload needs) before ANY request runs, so a refusal never leaves earlier
        // requests' KV advanced. The stage-1 scratch growth is not pre-admitted (bounded by capacity x rank x 4 B per request; see EnsureLoraScratch).
        bool anyAdapter = false;
        for (int i = 0; i < requests.Count; i++)
            if (requests[i].Adapter is { } a) { RequireAdapterAcceptable(a); anyAdapter = true; }
        if (anyAdapter)
            VulkanLoraAdmission.AdmitBatch(_device, _loraCache, requests.Select(r => r.Adapter), ChooseLoraFactorFormat(requests.First(r => r.Adapter is not null).Adapter!), _loraSiteContract, scratchBytes: 0);   // the format the forward uploads and keys the cache with (#2159): a resident 16-bit upload is found, not charged again

        // Partition into "simple" (fused batched path) and "complex" (per-seq fallback).
        // Simple = no LoRA adapter, KvCache is VulkanKvCache, and the model itself
        // carries no MLA / MoE layer (dense VulkanTransformerModel does not support
        // MoE — that's VulkanQwen3MoeHybridTransformerModel — but MLA can appear
        // in DeepSeek-V2/V3 dense hosts and falls through to per-seq for now).
        // Gemma-family ops (GeGLU, sqrt(hidden) embedding scale, post-attn/post-FFN norms,
        // attention/final soft-caps, query_pre_attn_scalar) are implemented ONLY in the
        // per-sequence Forward; the fused batched layer loop below is plain SwiGLU/Llama and would
        // silently produce wrong logits for them. Route those models through the per-seq path.
        // Likewise (#1264): OLMo 2 post-norm-only, gpt-oss YaRN RoPE, MiMo-V2 value-head
        // compaction / attention_value_scale, attention sinks, Gemma 4 layers and the diffusion
        // region embedding exist only in the per-sequence Forward.
        bool modelHasMlaOrMoe = _geglu is not null
            || _embedScale is not null
            || _postNormOnly
            || _gptOss is not null
            || Config.AttnLogitSoftcap is not null
            || Config.FinalLogitSoftcap is not null
            || Config.QueryPreAttnScalar is not null
            || Config.HasGraniteScalars
            || Config.IsGemma4DensePle
            || Config.HasDistinctValueHeadDim
            || Config.AttentionValueScale is not null
            || Config.DiffusionConfig is not null
            || ResidualModifier is not null;   // #1618: the per-sequence core is the one with the PostLayer hook
        for (int layer = 0; layer < Config.NumLayers && !modelHasMlaOrMoe; layer++)
        {
            ref readonly var lw = ref _weights.Layers[layer];
            if (lw.Mla is not null || lw.Moe is not null || lw.Gemma4 is not null
                || lw.PostAttnNormWeight is not null || lw.PostFfnNormWeight is not null
                || lw.AttnSinks is not null)
                modelHasMlaOrMoe = true;
        }
        // A hidden-state tap needs each sequence's own rows: the fused batched layer loop has no tap sites, so every sequence takes the
        // per-sequence core (#1920).
        var batchTaps = _tapState?.Registry.Current;
        DotLLM.Core.Diagnostics.AbortableTapKvGuard.RefuseAbortableBatch(batchTaps);   // abort of request i would leave 0..i-1 committed (#1920 I-6)
        bool tapped = batchTaps is not null;
        if (tapped)
        {
            if (!modelHasMlaOrMoe)
                { DotLLM.Core.Diagnostics.HiddenStateTapRegistry.PathCounters.AddPackedBatchFallback(); VulkanHiddenStateTaps.LogOnce("packed-batch", "a hidden-state tap is attached: ForwardBatch runs per sequence instead of the packed batch."); }
            modelHasMlaOrMoe = true;
        }

        // Build the simple / complex index lists. Preserve input order in the result.
        var simpleIdx = new List<int>(requests.Count);
        var complexIdx = new List<int>(requests.Count);
        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            // A compact sliding-window cache (#1176) stores rows relative to a per-layer base and may
            // need growing first; the batched KV scatter writes absolute rows, so it takes the per-seq path.
            bool simple = IsFusedBatchEligible(modelHasMlaOrMoe, r.Adapter, r.KvCache as VulkanKvCache,
                _kvF16Writer is { SupportsScatter: true } && _attentionKvF16 is not null);
            (simple ? simpleIdx : complexIdx).Add(i);
        }

        var results = new ITensor[requests.Count];

        // Complex / fallback — execute via existing per-seq Forward (which correctly
        // handles MLA / MoE / LoRA via its own dispatch paths).
        foreach (int i in complexIdx)
        {
            var r = requests[i];
            if (tapped) _tapState!.SeqId = i;
            try
            {
                results[i] = ForwardRequest(r, deviceId);
            }
            finally
            {
                if (tapped) _tapState!.SeqId = 0;
            }
        }

        // Fewer than 2 simple seqs: no batching benefit; just run through per-seq Forward.
        if (simpleIdx.Count < 2)
        {
            foreach (int i in simpleIdx)
                results[i] = ForwardRequest(requests[i], deviceId);
            return results;
        }

        ForwardBatchFusedCount++;
        ForwardBatchSimple(requests, simpleIdx, deviceId, results);
        return results;
    }

    /// <summary>
    /// Whether one batched request may take the fused (packed) batch path. A request that carries a LoRA adapter NEVER does (#2108): the fused layer loop has no LoRA sites,
    /// so it would answer from the base model; it falls back to the per-sequence <c>Forward(adapter)</c>. Extracted so a test can pin that without a GPU.
    /// </summary>
    internal static bool IsFusedBatchEligible(bool modelBlocksFusion, ILoraAdapter? adapter, VulkanKvCache? cache, bool f16ScatterAvailable)
        => !modelBlocksFusion
           && adapter is null
           && cache is { HasCompactWindows: false } bc
           && (bc.Storage == VulkanKvStorage.F32 || (bc.Storage == VulkanKvStorage.F16 && f16ScatterAvailable));

    /// <summary>The per-sequence forward of one batched request, carrying the request's own adapter (the fallback and single-request routes of <see cref="ForwardBatch"/>).</summary>
    private ITensor ForwardRequest(SequenceForwardRequest r, int deviceId)
        => Forward(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.Adapter);

    /// <summary>Count of <see cref="ForwardBatch"/> calls that took the fused batched path (test hook: proves a cache format is batchable, #1151).</summary>
    public long ForwardBatchFusedCount { get; private set; }

    /// <summary>
    /// Inner batched dispatch for the subset of <paramref name="requests"/>
    /// pre-classified as "simple" (no LoRA adapter, VulkanKvCache,
    /// non-MLA / non-MoE model). Mirrors the layer-loop structure of
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>
    /// but dispatches every intra-block matmul + RMSNorm + RoPE + residual at
    /// <c>seqLen = Σ N_i</c> against the existing <see cref="VulkanForwardState"/>
    /// scratch. Attention is per-seq via the <see cref="VulkanForwardBatchScratch"/>
    /// staging buffers because the kernel API binds whole buffers — see the
    /// class summary on <see cref="VulkanForwardBatchScratch"/>.
    /// </summary>
    private unsafe void ForwardBatchSimple(
        IReadOnlyList<SequenceForwardRequest> requests,
        List<int> simpleIdx, int deviceId, ITensor[] results)
    {
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        int intermediateSize = Config.IntermediateSize;
        int vocabSize = Config.VocabSize;
        float eps = Config.NormEpsilon;
        int qDim = numHeads * headDim;
        int kvDim = numKvHeads * headDim;
        int maxSeq = Config.MaxSequenceLength;

        int simpleCount = simpleIdx.Count;
        int totalTokens = 0;
        int maxSingleSeq = 0;
        for (int s = 0; s < simpleCount; s++)
        {
            int n = requests[simpleIdx[s]].TokenIds.Length;
            if (n <= 0) throw new ArgumentException("Per-seq tokenIds must be non-empty.", nameof(requests));
            totalTokens += n;
            if (n > maxSingleSeq) maxSingleSeq = n;
        }

        // Resize state scratch for the batched seqLen and ensure batch-scratch buffers exist.
        bool scratchResized = _state.EnsureCapacity(totalTokens);

        _batchScratch ??= new VulkanForwardBatchScratch(_device, hiddenSize, qDim, vocabSize);
        bool batchResized = _batchScratch.EnsureCapacity(
            maxSingleSeqTokens: maxSingleSeq, batchSeqs: simpleCount);

        if (scratchResized || batchResized)
            InvalidateKernelCaches();

        // Build packed tokenIds + positions for the batched dispatch. Per-seq
        // positions are honoured by RoPE (one rotation angle per row); the
        // batched RoPE dispatch reads PositionsBuffer[totalTokens] and rotates
        // each row independently. Validate everything host-side first — a bad
        // id throws cleanly without leaving the submit context half-written.
        int[] packedTokens = new int[totalTokens];
        int[] packedPositions = new int[totalTokens];
        int off = 0;
        for (int s = 0; s < simpleCount; s++)
        {
            var r = requests[simpleIdx[s]];
            int n = r.TokenIds.Length;
            if (r.Positions.Length != n)
                throw new ArgumentException("Per-seq tokenIds and positions must have the same length.", nameof(requests));
            var idsSpan = r.TokenIds.Span;
            var posSpan = r.Positions.Span;
            for (int t = 0; t < n; t++)
            {
                int id = idsSpan[t];
                int pos = posSpan[t];
                if ((uint)id >= (uint)vocabSize)
                    throw new ArgumentOutOfRangeException(nameof(requests), $"Token id {id} is out of range.");
                if ((uint)pos >= (uint)maxSeq)
                    throw new ArgumentOutOfRangeException(nameof(requests), $"Position {pos} exceeds max sequence length {maxSeq}.");
                packedTokens[off + t] = id;
                packedPositions[off + t] = pos;
            }
            off += n;
        }

        // Upload packed positions to PositionsBuffer (sized for totalTokens by EnsureCapacity above).
        var posBytes = MemoryMarshal.AsBytes(packedPositions.AsSpan(0, totalTokens));
        _device.Upload(posBytes, _state.PositionsBuffer);

        // Begin the single per-batch command buffer.
        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);

        _state.ResetHiddenSlot();

        // Embedding gather — batched: one vkCmdCopyBuffer per token writes into
        // HiddenState[t, :] for t in [0, totalTokens). Order matches packedTokens
        // (= per-seq concatenation in simpleIdx order).
        RecordEmbeddingGather(cmdBuf, packedTokens.AsSpan(0, totalTokens));
        BarrierAfterEmbeddingGather(cmdBuf);

        // Per-seq token offset into the batched buffer. Used inside the layer loop
        // to slice Q/K/V/AttnOutput per sequence (computed once, reused per layer).
        int[] seqOffsets = new int[simpleCount];
        off = 0;
        for (int s = 0; s < simpleCount; s++)
        {
            seqOffsets[s] = off;
            off += requests[simpleIdx[s]].TokenIds.Length;
        }

        long qRowBytes = (long)qDim * sizeof(float);
        long kvRowBytes = (long)kvDim * sizeof(float);
        long hiddenRowBytes = (long)hiddenSize * sizeof(float);

        for (int layer = 0; layer < Config.NumLayers; layer++)
        {
            ref readonly var lw = ref _weights.Layers[layer];

            // ── Attention block ────────────────────────────────────────────
            // Batched RMSNorm → Q/K/V — all at seqLen=totalTokens against the
            // existing state scratch.
            // Q/K/V all read the post-attn-norm hidden state. Shares one Q8_1
            // activation-quant across the three GEMMs via the seqLen>1 MMQ
            // sharing path (issue #391 follow-up — this path previously
            // re-quantized the identical NormOutput 3x/layer; the
            // single-sequence Forward() path already shared this quantize
            // via the same helper). Non-qualifying shapes fall back to
            // standalone rmsnorm + per-projection RecordMatmul with the same
            // barriers — bit-identical output either way.
            _mmvqGroupScratch[0] = new(lw.Q, lw.QDeviceQuantType, _state.Q, lw.QOutputDim);
            _mmvqGroupScratch[1] = new(lw.K, lw.KDeviceQuantType, _state.K, lw.KOutputDim);
            _mmvqGroupScratch[2] = new(lw.V, lw.VDeviceQuantType, _state.V, lw.VOutputDim);
            RecordNormedSharedInputMmvqGroup(cmdBuf, _state.HiddenState, lw.AttnNormWeight,
                _state.NormOutput, lw.QInputDim, totalTokens, eps,
                _mmvqGroupScratch.AsSpan(0, 3));
            BarrierComputeToCompute(cmdBuf);

            // Optional Q/K/V biases — add across all totalTokens rows.
            if (lw.QBias is not null) _biasAdd.Record(cmdBuf, _state.Q, lw.QBias, totalTokens, lw.QOutputDim);
            if (lw.KBias is not null) _biasAdd.Record(cmdBuf, _state.K, lw.KBias, totalTokens, lw.KOutputDim);
            if (lw.VBias is not null) _biasAdd.Record(cmdBuf, _state.V, lw.VBias, totalTokens, lw.VOutputDim);
            if (lw.QBias is not null || lw.KBias is not null || lw.VBias is not null)
                BarrierComputeToCompute(cmdBuf);

            RecordQkNorm(cmdBuf, lw, totalTokens, numHeads, numKvHeads, headDim, eps);

            // Batched RoPE — reads packed positions [totalTokens] and rotates each
            // row independently. Per-seq position semantics are preserved by the
            // packed positions array.
            if (!Config.IsNoRopeLayer(_firstLayer + layer))
                RecordDenseRope(cmdBuf, layer, totalTokens, numHeads, numKvHeads, headDim);
            BarrierComputeToCompute(cmdBuf);

            // Per-seq attention sub-loop. Each seq:
            //   (1) copy this seq's K/V slice from _state.K/V into its VulkanKvCache
            //       at positions[s]. The existing RecordUpdate assumes srcOffset=0, so
            //       we issue the vkCmdCopyBuffer commands inline with the per-seq offset.
            //   (2) copy this seq's Q slice from _state.Q into PerSeqQ (offset 0).
            //   (3) run attention with PerSeqQ + cache K/V into PerSeqAttn.
            //   (4) copy PerSeqAttn back into _state.AttnOutput at this seq's offset.
            // PerSeqQ / PerSeqAttn are shared across seqs within the layer — barriers
            // serialise consecutive attention dispatches.
            var perSeqQ = _batchScratch.PerSeqQ!;
            var perSeqAttn = _batchScratch.PerSeqAttn!;

            for (int s = 0; s < simpleCount; s++)
            {
                var req = requests[simpleIdx[s]];
                int nS = req.TokenIds.Length;
                int seqOff = seqOffsets[s];
                var vkCache = (VulkanKvCache)req.KvCache;

                // (1) KV-cache update — copy this seq's contiguous slice from
                // _state.K / _state.V into the cache at positions[s][0]..[N_s-1].
                // The simple case is when positions are contiguous-ascending —
                // single 2-region copy. We restrict to contiguous-ascending for
                // batched-mode simplicity; the scheduler invariant is that per-seq
                // positions are always either decode (1 token at currentLength) or
                // prefill (contiguous from 0). If we encounter a non-contiguous
                // seq we fall back: copy row-by-row. We assert and rely on the
                // scheduler emitting contiguous positions per seq.
                int basePos = req.Positions.Span[0];
                bool contiguous = true;
                for (int t = 1; t < nS; t++)
                {
                    if (req.Positions.Span[t] != basePos + t) { contiguous = false; break; }
                }

                // Hazard guard (no-op today: the batched path never arms the
                // tracker, but keep the declaration in case it ever does).
                _device.ActiveHazards?.OnTransfer(_state.K.Handle, vkCache.GetKeysBuffer(layer).Handle);
                _device.ActiveHazards?.OnTransfer(_state.V.Handle, vkCache.GetValuesBuffer(layer).Handle);
                if (vkCache.Storage == VulkanKvStorage.F16)
                {
                    // F16 cache (#1151): the packed batch rows are converted at their positions by compute dispatches (a COMPUTE barrier
                    // orders them against the batched RoPE before and the attention after); no copy-engine path exists for F16.
                    BarrierComputeToCompute(cmdBuf);
                    int kvStrideB = vkCache.KvStrideOf(layer);
                    _kvF16Writer!.RecordScatterRows(cmdBuf, _state.K, vkCache.GetKeysBuffer(layer), _state.PositionsBuffer, kvStrideB, nS, 0, seqOff);
                    _kvF16Writer.RecordScatterRows(cmdBuf, _state.V, vkCache.GetValuesBuffer(layer), _state.PositionsBuffer, kvStrideB, nS, 0, seqOff);
                    BarrierComputeToCompute(cmdBuf);
                }
                else if (contiguous)
                {
                    var kRegion = new VkBufferCopy
                    {
                        srcOffset = (ulong)((long)seqOff * kvRowBytes),
                        dstOffset = (ulong)((long)basePos * kvRowBytes),
                        size = (ulong)((long)nS * kvRowBytes),
                    };
                    VulkanApi.vkCmdCopyBuffer(cmdBuf, _state.K.Handle,
                        vkCache.GetKeysBuffer(layer).Handle, 1, kRegion);
                    VulkanApi.vkCmdCopyBuffer(cmdBuf, _state.V.Handle,
                        vkCache.GetValuesBuffer(layer).Handle, 1, kRegion);
                }
                else
                {
                    for (int t = 0; t < nS; t++)
                    {
                        int pos = req.Positions.Span[t];
                        var region = new VkBufferCopy
                        {
                            srcOffset = (ulong)((long)(seqOff + t) * kvRowBytes),
                            dstOffset = (ulong)((long)pos * kvRowBytes),
                            size = (ulong)kvRowBytes,
                        };
                        VulkanApi.vkCmdCopyBuffer(cmdBuf, _state.K.Handle,
                            vkCache.GetKeysBuffer(layer).Handle, 1, region);
                        VulkanApi.vkCmdCopyBuffer(cmdBuf, _state.V.Handle,
                            vkCache.GetValuesBuffer(layer).Handle, 1, region);
                    }
                }
                // Advance cache visible length on the LAST layer only — the cache's
                // CurrentLength is a single counter shared across layers, and each
                // layer's RecordUpdate normally advances it. Match the existing
                // per-layer Forward semantics: advance every layer (idempotent
                // because each layer sets the same maxPos+1 value).
                int maxPosThisSeq = basePos;
                for (int t = 1; t < nS; t++)
                {
                    int p = req.Positions.Span[t];
                    if (p > maxPosThisSeq) maxPosThisSeq = p;
                }
                vkCache.SetCurrentLength(Math.Max(vkCache.CurrentLength, maxPosThisSeq + 1));

                // (2) Copy this seq's Q slice into PerSeqQ.
                var qRegion = new VkBufferCopy
                {
                    srcOffset = (ulong)((long)seqOff * qRowBytes),
                    dstOffset = 0,
                    size = (ulong)((long)nS * qRowBytes),
                };
                _device.ActiveHazards?.OnTransfer(_state.Q.Handle, perSeqQ.Handle);
                VulkanApi.vkCmdCopyBuffer(cmdBuf, _state.Q.Handle, perSeqQ.Handle, 1, qRegion);

                // TRANSFER → COMPUTE before the attention dispatch — attention reads
                // PerSeqQ (compute, just-written by vkCmdCopyBuffer = TRANSFER) AND
                // cache K/V (compute, just-written by vkCmdCopyBuffer = TRANSFER).
                BarrierTransferToCompute(cmdBuf);

                // (3) Attention dispatch — honour Gemma-3 per-layer sliding,
                // attn soft-cap, and query-pre-attn scalar (no-op on every
                // other architecture).
                int seqKv = vkCache.CurrentLength;
                int positionOffset = basePos;
                int layerSlidingWindow = GetLayerSlidingWindow(layer);
                float attnScaleOverride = GetAttentionScaleOverride();
                float attnSoftCap = Config.AttnLogitSoftcap ?? 0.0f;
                _fwdKvStorage = vkCache.Storage;
                RecordAttention(cmdBuf, perSeqQ, vkCache.GetKeysBuffer(layer), vkCache.GetValuesBuffer(layer),
                    perSeqAttn,
                    seqQ: nS, seqKv: seqKv,
                    numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                    positionOffset: positionOffset, slidingWindow: layerSlidingWindow,
                    softCap: attnSoftCap, scaleOverride: attnScaleOverride);
                BarrierComputeToTransfer(cmdBuf);

                // (4) Copy PerSeqAttn back into _state.AttnOutput at this seq's offset.
                var attnRegion = new VkBufferCopy
                {
                    srcOffset = 0,
                    dstOffset = (ulong)((long)seqOff * qRowBytes),
                    size = (ulong)((long)nS * qRowBytes),
                };
                _device.ActiveHazards?.OnTransfer(perSeqAttn.Handle, _state.AttnOutput.Handle);
                VulkanApi.vkCmdCopyBuffer(cmdBuf, perSeqAttn.Handle, _state.AttnOutput.Handle, 1, attnRegion);
            }
            // All per-seq attention dispatches done — TRANSFER → COMPUTE so the
            // batched O projection reads the freshly-scattered _state.AttnOutput.
            BarrierTransferToCompute(cmdBuf);

            // BitNet Sub-LN: in-place RMSNorm over the attention output before the
            // batched output projection. No-op for non-BitNet (AttnSubNormWeight null).
            if (lw.AttnSubNormWeight is { } attnSubNorm)
            {
                _rmsnorm.Record(cmdBuf, _state.AttnOutput, attnSubNorm, _state.AttnOutput,
                    rowCount: totalTokens, n: lw.OInputDim, eps: eps);
                BarrierComputeToCompute(cmdBuf);
            }

            // Batched O projection → NormOutput.
            RecordMatmul(cmdBuf, lw.O, lw.ODeviceQuantType, _state.AttnOutput, _state.NormOutput,
                lw.OOutputDim, lw.OInputDim, totalTokens);
            BarrierComputeToCompute(cmdBuf);
            if (lw.OBias is not null)
            {
                _biasAdd.Record(cmdBuf, _state.NormOutput, lw.OBias, totalTokens, lw.OOutputDim);
                BarrierComputeToCompute(cmdBuf);
            }

            // Residual add #1: AddScratch = Residual + NormOutput at totalTokens × hidden.
            _add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.AddScratch, totalTokens * hiddenSize);
            _state.RotateHiddenSlot();
            BarrierComputeToCompute(cmdBuf);

            // ── FFN block (dense — model has no MoE layer in the simple-batched path) ──
            // Gate/Up both read the post-ffn-norm hidden state — same shared
            // activation-quant treatment as Q/K/V above (issue #391 follow-up).
            _mmvqGroupScratch[0] = new(lw.Gate, lw.GateDeviceQuantType, _state.FfnGate, lw.GateOutputDim);
            _mmvqGroupScratch[1] = new(lw.Up, lw.UpDeviceQuantType, _state.FfnUp, lw.UpOutputDim);
            RecordNormedSharedInputMmvqGroup(cmdBuf, _state.HiddenState, lw.FfnNormWeight,
                _state.NormOutput, lw.GateInputDim, totalTokens, eps,
                _mmvqGroupScratch.AsSpan(0, 2));
            BarrierComputeToCompute(cmdBuf);
            if (lw.GateBias is not null) _biasAdd.Record(cmdBuf, _state.FfnGate, lw.GateBias, totalTokens, lw.GateOutputDim);
            if (lw.UpBias is not null) _biasAdd.Record(cmdBuf, _state.FfnUp, lw.UpBias, totalTokens, lw.UpOutputDim);
            if (lw.GateBias is not null || lw.UpBias is not null)
                BarrierComputeToCompute(cmdBuf);

            // FFN gate activation: gated squared-ReLU (BitNet) when _relu2glu is
            // non-null, otherwise the standard SwiGLU. (No GeGLU in this path — the
            // simple-batched path is never taken by Gemma's four-norm layout.)
            if (_relu2glu is not null)
                _relu2glu.Record(cmdBuf, _state.FfnGate, _state.FfnUp, _state.SiluOutput, totalTokens * intermediateSize);
            else
                _swiglu.Record(cmdBuf, _state.FfnGate, _state.FfnUp, _state.SiluOutput, totalTokens * intermediateSize);
            BarrierComputeToCompute(cmdBuf);

            // BitNet Sub-LN: in-place RMSNorm over the gated FFN intermediate before
            // the batched down projection. No-op for non-BitNet (FfnSubNormWeight null).
            if (lw.FfnSubNormWeight is { } ffnSubNorm)
            {
                _rmsnorm.Record(cmdBuf, _state.SiluOutput, ffnSubNorm, _state.SiluOutput,
                    rowCount: totalTokens, n: lw.DownInputDim, eps: eps);
                BarrierComputeToCompute(cmdBuf);
            }

            RecordMatmul(cmdBuf, lw.Down, lw.DownDeviceQuantType, _state.SiluOutput, _state.NormOutput,
                lw.DownOutputDim, lw.DownInputDim, totalTokens);
            BarrierComputeToCompute(cmdBuf);
            if (lw.DownBias is not null)
            {
                _biasAdd.Record(cmdBuf, _state.NormOutput, lw.DownBias, totalTokens, lw.DownOutputDim);
                BarrierComputeToCompute(cmdBuf);
            }

            // Residual add #2 + rotate.
            _add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.AddScratch, totalTokens * hiddenSize);
            _state.RotateHiddenSlot();

            if (layer < Config.NumLayers - 1)
                BarrierComputeToCompute(cmdBuf);
        }

        // ── lm_head fan-out ────────────────────────────────────────────────
        // Each simple seq's LAST hidden row → LastRowHidden[s, :]. Matches the
        // Vulkan Forward contract (lm_head only on the last token, returns
        // [1, vocab]). Batched lm_head: one RMSNorm + matmul at seqLen=N_simple
        // against LastRowHidden, producing BatchedLogits[N_simple, vocab].
        var lastRowHidden = _batchScratch.LastRowHidden!;
        var batchedLogits = _batchScratch.BatchedLogits!;

        BarrierComputeToTransfer(cmdBuf);
        for (int s = 0; s < simpleCount; s++)
        {
            int nS = requests[simpleIdx[s]].TokenIds.Length;
            int seqOff = seqOffsets[s];
            int lastRowAbs = seqOff + nS - 1;
            var region = new VkBufferCopy
            {
                srcOffset = (ulong)((long)lastRowAbs * hiddenRowBytes),
                dstOffset = (ulong)((long)s * hiddenRowBytes),
                size = (ulong)hiddenRowBytes,
            };
            _device.ActiveHazards?.OnTransfer(_state.HiddenState.Handle, lastRowHidden.Handle);
            VulkanApi.vkCmdCopyBuffer(cmdBuf, _state.HiddenState.Handle, lastRowHidden.Handle, 1, region);
        }
        BarrierTransferToCompute(cmdBuf);

        _rmsnorm.Record(cmdBuf, lastRowHidden, _weights.OutputNormWeight, lastRowHidden,
            rowCount: simpleCount, n: hiddenSize, eps: eps);
        BarrierComputeToCompute(cmdBuf);

        RecordMatmul(cmdBuf, _weights.OutputWeight, _weights.OutputDeviceQuantType,
            lastRowHidden, batchedLogits,
            _weights.OutputOutputDim, _weights.OutputInputDim, seqLen: simpleCount);

        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _submit.SubmitAndWait();

        // Download per-seq vocab rows and split into individual [1, vocab] host tensors.
        // BatchedLogits is host-visible (Allocate, not AllocateDeviceLocal — see
        // VulkanForwardBatchScratch.EnsureCapacity), so the device.Download path
        // works as for the per-seq Forward.
        unsafe
        {
            // Stage the full batch into a managed buffer once, then split per-seq.
            // simpleCount × vocabSize fits int — Vulkan vocabSize cap is ~256k and
            // simpleCount is bounded by the scheduler's MaxActiveSequences (64 today).
            int totalLogits = checked(simpleCount * vocabSize);
            float[] hostBuf = new float[totalLogits];
            _device.Download(batchedLogits, hostBuf.AsSpan());
            // Gemma 2/3 final-logit soft-cap over the full batched block.
            // No-op when Config.FinalLogitSoftcap is null.
            ApplyFinalLogitSoftcapHost(hostBuf.AsSpan(0, totalLogits));
            for (int s = 0; s < simpleCount; s++)
            {
                int reqIdx = simpleIdx[s];
                var shape = new TensorShape(1, vocabSize);
                var tensor = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
                var src = hostBuf.AsSpan(s * vocabSize, vocabSize);
                src.CopyTo(new Span<float>((void*)tensor.DataPointer, vocabSize));
                results[reqIdx] = tensor;
            }
        }
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        => ForwardInner(tokenIds, positions, deviceId, kvCache)
           ?? throw new DotLLM.Core.Diagnostics.ForwardAbortedException(_tapAbort);

    /// <summary>
    /// The single-sequence forward; <see langword="null"/> when an abortable hidden-state tap aborted it (#1920, <c>_tapAbort</c> says where).
    /// With a tap attached, a throwing callback rolls the KV-cache back to its entry length and ends the tap plan, then rethrows (I-1).
    /// </summary>
    private ITensor? ForwardInner(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
    {
        if (_tapState?.Registry.Current is null)
            return ForwardInnerCore(tokenIds, positions, deviceId, kvCache);
        int entry = kvCache?.CurrentLength ?? -1;
        try { return ForwardInnerCore(tokenIds, positions, deviceId, kvCache); }
        catch
        {
            RollbackKvAfterTapFailure(kvCache, entry);
            _tapState?.End();
            DpEnd();
            if (_profActive) ProfEnd(tokenIds.Length);
            throw;
        }
    }

    private ITensor? ForwardInnerCore(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
    {
        if (tokenIds.Length != positions.Length)
            throw new ArgumentException("tokenIds and positions must have the same length.");

        int seqLen = tokenIds.Length;
        if (seqLen == 0) throw new ArgumentException("tokenIds must be non-empty.", nameof(tokenIds));

        // #2359: a KV cache holds adapter-dependent K/V, so it is bound to the adapter that wrote it before anything of this forward touches it (position 0 rebinds).
        // _currentLora is set only for an APPLIED adapter (a zero-scale one runs the base forward), so its Source is the owner; null is the base model.
        if (!LoraOwnershipGuardDisabled) KvAdapterOwnership.Bind(kvCache, _currentLora?.Source, positions);

        var tapState = _tapState;
        var taps = tapState?.Registry.Current;   // read once: null (nothing attached) is the whole cost of an untapped forward
        int tapKvEntry = -1;
        DotLLM.Core.Diagnostics.ForwardAbortInfo tapAbortAt = default;
        if (taps is not null)
        {
            GuardTapForward(seqLen);
            if (taps.HasAbortable) tapKvEntry = TapKvCheckpoint(kvCache, positions);
        }

        _fwdKvStorage = kvCache is VulkanKvCache { Storage: var kvs } && kvs != VulkanKvStorage.F32 ? kvs : VulkanKvStorage.F32;   // F16 and every block format (#1884)
        if (_fwdKvStorage == VulkanKvStorage.F16 && (_kvF16Writer is null || (_gptOss is null && _attentionKvF16 is null)))
            throw new NotSupportedException(
                "An F16 VulkanKvCache needs the F16-KV attention kernels, which only sink-attention models (Flint) and the dense Llama/Mistral/Qwen/Phi "
                + "hosts create (DOTLLM_VK_KV=f32 turns them off); use CreateKvCache.");
        if (BlockSet(_fwdKvStorage) is { } fwdSet && (!fwdSet.HasWriter
                || (fwdSet.Attention is null && (_gptOss is null || fwdSet.SplitKv is null || fwdSet.SinkFlash is null))))
            throw new NotSupportedException(
                $"A {_fwdKvStorage} VulkanKvCache needs this model's {_fwdKvStorage}-KV writer and attention twins (dense chain: the per-token twin; Flint: split-KV and coopmat sink flash); use CreateKvCache after TryUseInPlaceQuantizedKv / TryUseInPlaceTurboQuantKv.");
        if (_fwdKvStorage == VulkanKvStorage.Tq && ((VulkanKvCache)kvCache!).TurboQuantLayout != _kvTqSet.Tq)
            throw new NotSupportedException("This TurboQuant KV cache was made for another layout than the model's twins are specialised for (#1892).");
        // The encode dispatches one workgroup per head vector (rows x numKvHeads on X) and the Q / O rotations one workgroup row per query
        // row (Y): both are bounded by the 65535 workgroups Vulkan guarantees per dimension. Refuse rather than record a dispatch the
        // device may clip.
        if (_fwdKvStorage == VulkanKvStorage.Tq && seqLen > MaxTurboQuantRowsPerForward(Config.NumAttentionHeads, Config.NumKvHeads))
            throw new NotSupportedException(
                $"A TurboQuant KV forward takes at most {MaxTurboQuantRowsPerForward(Config.NumAttentionHeads, Config.NumKvHeads)} rows on this model " +
                $"({Config.NumAttentionHeads} heads, {Config.NumKvHeads} KV heads); got {seqLen}. Chunk the prefill.");

        DpBegin(seqLen);

        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        int intermediateSize = Config.IntermediateSize;
        int vocabSize = Config.VocabSize;
        float eps = Config.NormEpsilon;

        bool scratchResized = _state.EnsureCapacity(seqLen);

        // Descriptor sets cache buffer handles. When scratch is re-allocated
        // every cached set becomes stale and must be dropped — otherwise the
        // next dispatch binds a dangling VkBuffer. In steady-state decode
        // (seqLen = 1 after the initial prefill) scratch never grows, so the
        // cache stays warm across forwards.
        // A compact sliding-window cache (#1176) grows a ring that a long prefill chunk would overflow, here, before recording:
        // the grown buffers are new handles, so cached descriptor sets go stale exactly as on a scratch resize.
        bool kvRingGrown = kvCache is VulkanKvCache { HasCompactWindows: true } ringCache && ringCache.EnsureWindowCapacity(positions);
        bool tapStagingGrown = taps is not null && tapState!.Begin(taps, seqLen);
        if (scratchResized || kvRingGrown || tapStagingGrown)
            InvalidateKernelCaches();

        // All-row logits (#564), opt-in: reuse the diffusion all-position head. Its logits buffer is
        // allocated HERE, before any recording, because growing it invalidates the kernel descriptor
        // caches, which must never happen against an open command buffer.
        bool embedForward = _embedRows != EmbedRows.None;
        bool allRowHead = !embedForward && seqLen > 1 && seqLen <= _allRowLogitsLimit;
        if (allRowHead)
            EnsureDiffusionLogits(seqLen, vocabSize);
        // Embedding output (#1406): the host-readback buffer is sized BEFORE recording (growth invalidates the descriptor caches).
        if (embedForward)
            EnsureEmbedReadback(_embedRows == EmbedRows.All ? seqLen : (_embedSegLens?.Length ?? 1), hiddenSize);

        // Pipeline stage resume (layer-spanning): seed HiddenState from the handed-off hidden rows of a
        // previous stage instead of gathering token embeddings. Synchronous host→device upload into the
        // (now correctly-sized) HiddenState slot 0; made visible to the forward submit the same way
        // DownloadHiddenState reads the post-forward state (fence-ordered on the single queue). Causal
        // only — ForwardFromHidden rejects the diffusion path, so this never races the canvas-embed logic.
        bool seedFromHidden = _seedHiddenRows is not null;
        if (seedFromHidden)
        {
            _state.ResetHiddenSlot();
            UploadHiddenStateRows(_seedHiddenRows!, seqLen);
        }
        else if (_noTokenEmbed)
        {
            // Built without the embedding table (non-first pipeline stage) — a token gather would
            // read the 64-byte stub. This stage must always be entered via ForwardFromHidden.
            throw new InvalidOperationException(
                "This pipeline stage was built without a token-embedding table (skipTokenEmbed); " +
                "drive it via ForwardFromHidden, not Forward.");
        }

        // Diffusion forward: pre-allocate the all-position logits buffer and (when
        // self-conditioning is active this step) the SC-signal buffer BEFORE recording
        // begins — both may grow and invalidate descriptor caches, which is only safe
        // outside an open command buffer. No-op on the AR / Causal path.
        bool diffusionForward = _diffusionMaskMode != AttentionMaskMode.Causal && Config.DiffusionConfig is not null;
        if (diffusionForward)
        {
            EnsureDiffusionLogits(seqLen, vocabSize);
            int regionP0 = DiffusionRegionPrefix(seqLen);
            int canvasLen0 = seqLen - regionP0;
            bool scThisStep = _scUse > 0f && _cpuWeights.SelfCond is not null
                && _scPrevLogits is not null && _scCanvasLen == canvasLen0 && canvasLen0 > 0;
            if (scThisStep)
                EnsureScSigBuffer(canvasLen0 * hiddenSize);
        }

        // 1. Validate token IDs (done host-side; cheap), then upload only
        //    positions host→device. The embedding table is device-local and
        //    populated once at construction; per-token rows are gathered into
        //    HiddenState via vkCmdCopyBuffer recorded on the same command
        //    buffer (see RecordEmbeddingGather below).
        ValidateTokenIds(tokenIds);
        UploadPositions(positions);
        _imgActive = false;
        if (_imageSpans is not null) StageImageRows(positions);   // #2447: before recording (a grown buffer invalidates the descriptor caches)

        // Gemma-4 dense-PLE (#734): build the per-layer input tensor on the host (exact CPU-oracle code) and
        // upload it BEFORE recording. Also size the cacheless shared-KV donor stash here (growth invalidates the
        // descriptor caches, which must never happen against an open command buffer).
        if (Config.PerLayerEmbedding is not null)
        {
            if (seedFromHidden)
                throw new NotSupportedException("Gemma-4 PLE cannot be resumed from a seeded hidden state.");
            UploadGemma4PleInputs(tokenIds);
        }
        if (Config.NumSharedKvLayers > 0 && kvCache is not VulkanKvCache)
            EnsureGemma4SharedKvStash(seqLen);

        // 2. Begin the single per-forward command buffer and record the
        //    whole transformer. Bias-add host steps split the forward into
        //    multiple submits (one per distinct set of biases we need to
        //    pause for); everything else stays inside the pipelined path.
        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        // Arm hazard-scoped barriers (issue #144) for this forward. Every
        // dispatch declares its access set via DescriptorSetCache and every
        // copy site below carries an OnTransfer guard; the legacy blanket
        // Barrier* wrappers no-op while armed. Disarmed automatically by the
        // SubmitContext on every submit (and on the next Begin), covering
        // all early-return tails. Host barriers stay unconditional.
        if (_hazards is not null)
        {
            _hazards.Begin(cmdBuf);
            _device.ActiveHazards = _hazards;
        }
        KernelSupport.HostToComputeBarrier(cmdBuf);
        ProfBegin(seqLen);
        DpBeginRecord(cmdBuf);

        // Canonicalise the hidden-slot rotation to slot 0 so the embedding
        // gather below writes into the same physical buffer every forward
        // (keeps kernel descriptor-set caches warm across decode steps).
        _state.ResetHiddenSlot();

        // Gather one embedding row per token from the device-local
        // TokenEmbedding buffer into HiddenState[t, :]. The first consumer
        // is the first RMSNorm's COMPUTE read on HiddenState — hidden/residual
        // now alias (no TRANSFER copy in between) so a TRANSFER→COMPUTE
        // barrier is all we need.
        // Skip the embedding gather when resuming from a seeded hidden state (the previous pipeline
        // stage already produced these rows and applied any embedding scaling).
        if (!seedFromHidden)
        {
            RecordEmbeddingGather(cmdBuf, tokenIds);
            BarrierAfterEmbeddingGather(cmdBuf);
            if (_imgActive && ImageMutant == ImageInjectMutant.BeforeEmbedLora) RecordImageInject(cmdBuf, seqLen);   // mutant only
            // #2333: the embed_tokens LoRA delta joins the gathered base rows BEFORE the Gemma embedding scale (PEFT: the scale multiplies the adapted lookup).
            if (_currentLora is not null && ModelSiteMutantOrder != ModelSiteLoraMutantOrder.EmbeddingAfterScale)
                ModelSite.ApplyEmbedding(cmdBuf, _currentLora, tokenIds, _state.HiddenState, Config.VocabSize, hiddenSize);
            // #2447: image rows replace the token rows here, after the token-embedding delta (which must not touch them) and before the embedding norm (which they take).
            if (_imgActive && ImageMutant == ImageInjectMutant.None) RecordImageInject(cmdBuf, seqLen);
        }

        // Gemma sqrt(hidden) embedding scaling — multiply the gathered
        // embedding rows in-place before the first layer. No-op on every
        // architecture that leaves Config.EmbeddingScale null (_embedScale is
        // null), so non-Gemma output is byte-identical. Skipped when seeding
        // from hidden (the first stage already applied it).
        if (_embedScale is not null && Config.EmbeddingScale is float embScaleValue && embScaleValue != 1.0f && !seedFromHidden)
        {
            _embedScale.Record(cmdBuf, _state.HiddenState, seqLen * hiddenSize,
                embScaleValue);
            BarrierComputeToCompute(cmdBuf);
        }
        // Muse Glimmer: the embedding goes through an unscaled, weightless RMSNorm (llama.cpp build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS)).
        if (_museGlimmer && !seedFromHidden)
        {
            _rmsnorm.Record(cmdBuf, _state.HiddenState, Gemma4OnesVec(), _state.HiddenState,
                rowCount: seqLen, n: hiddenSize, eps: eps);
            BarrierComputeToCompute(cmdBuf);
            if (_imgActive && ImageMutant == ImageInjectMutant.AfterNorm) RecordImageInject(cmdBuf, seqLen);   // mutant only
        }
        if (_currentLora is not null && !seedFromHidden && ModelSiteMutantOrder == ModelSiteLoraMutantOrder.EmbeddingAfterScale)
            ModelSite.ApplyEmbedding(cmdBuf, _currentLora, tokenIds, _state.HiddenState, Config.VocabSize, hiddenSize);   // mutant only: delta after the embedding scale

        // DiffusionGemma region embedding: the canvas rows [P, seqLen) get an
        // EXTRA weight-less rms_norm (no scale) — the zero-self-conditioning path
        // (diffusion-gemma.cpp dg_canvas_embed). With self-conditioning ON (step > 0)
        // the canvas rows first receive sc_sig before the rms_noscale. Gated on a
        // diffusion-region forward (Hybrid) ⇒ AR gemma4 / non-diffusion are
        // byte-identical (regionP == 0 ⇒ no-op). Implemented host-light: the
        // contiguous canvas tail is copied into NormOutput[0..], normed there with
        // a unit-gamma weight, and copied back — reuses the shared kernels with no
        // offset-binding or new shader.
        // A diffusion forward (Hybrid OR Bidirectional) normalises its canvas rows. For
        // Hybrid the canvas is the tail [P, seqLen); for Bidirectional (PKV decode / LLaDA-
        // style) every row is canvas (regionP == 0). Mirrors CPU: p = Hybrid ? prefix : 0.
        if (_diffusionMaskMode != AttentionMaskMode.Causal && _pkvPhase != DiffusionKvPhase.Prefill)
        {
            int regionP = _diffusionMaskMode == AttentionMaskMode.Hybrid ? DiffusionRegionPrefix(seqLen) : 0;
            int canvasLen = seqLen - regionP;
            if (canvasLen > 0)
                RecordDiffusionCanvasEmbed(cmdBuf, regionP, canvasLen, hiddenSize, eps);
        }

        if (Config.PerLayerEmbedding is not null)
            RecordGemma4PleInputs(cmdBuf, seqLen, eps);

        ProfSample("embed");
        DpStamp(cmdBuf, DpCatEmbed);

        if (taps is not null && !TapAt(tapState!, taps, DotLLM.Core.Diagnostics.HookPoint.PostEmbedding, -1,
                _state.HiddenState, seqLen - 1, ref cmdBuf, positions, out tapAbortAt))
            return FinishTapAbort(tapState!, tapAbortAt, kvCache, tapKvEntry, seqLen);

        var residualModifier = ResidualModifier;
        if (RoutingTap is not null) EnsureRoutingTapBuffer(seqLen);   // test seam (#2143)
        for (int layer = 0; layer < Config.NumLayers; layer++)
        {
            // Decode record/execute overlap (issue #143): after the first few
            // layers are recorded, submit them WITHOUT a fence so the GPU starts
            // executing while the host records the remaining layers. Hides most
            // of the ~0.2-0.3 ms/token command-recording cost behind GPU work.
            // Bit-identical: only the submit boundary moves; the barrier chain
            // (which synchronizes across submits on the same queue timeline) is
            // unchanged. AR causal decode only; one split per forward.
            if (DecodeSplitLayer > 0 && layer == DecodeSplitLayer && seqLen == 1
                && !diffusionForward && layer < Config.NumLayers - 1)
            {
                _submit.SplitSubmit();
                cmdBuf = _submit.CommandBuffer;
            }

            if (PrefillSplitLayers > 0 && seqLen > 1 && layer > 0 && layer % PrefillSplitLayers == 0 && !diffusionForward)
            {
                _submit.SubmitAndWait();
                _submit.Begin();
                KernelSupport.HostToComputeBarrier(_submit.CommandBuffer);
                cmdBuf = _submit.CommandBuffer;
            }

            // Device weights are window-local (0-indexed); CPU weights are full-length, so offset by
            // _firstLayer (0 on a single-device model) to read this stage's global layer.
            ref readonly var lw = ref _weights.Layers[layer];
            ref readonly var cpuLw = ref _cpuWeights.Layers[_firstLayer + layer];
            // Per-layer KV-head count (MiMo-V2: 4 global / 8 sliding; equals Config.NumKvHeads for every uniform model).
            numKvHeads = Config.GetLayerKvHeads(_firstLayer + layer);

            // Pre-attention residual snapshot: Residual aliases HiddenState
            // (same physical buffer), so no copy is needed. The barrier from
            // the previous layer's final residual add (or the embedding
            // gather's TRANSFER→COMPUTE on layer 0) has already made the
            // hidden-state writes visible to this rmsnorm.

            // Issue #379: set when the o_proj / down_proj matmul below was
            // fused directly with its residual add (single dispatch, wrote
            // straight into AddScratch) — the shared residual-add code
            // further down then skips the separate AddKernel dispatch for
            // that half of the layer. Declared here (outer per-layer scope)
            // because the matmul lives inside the MLA/Gemma4/GQA and
            // MoE/dense-FFN branches below, but the shared residual-add code
            // that needs to know about it sits after those branches close.
            bool oProjFused = false;
            bool downProjFused = false;

            if (lw.Mla is { } mlaW)
            {
                // MLA (DeepSeek-V2/V3) attention block — projection ladder +
                // decoupled RoPE + per-head SDPA. Writes the post-o_proj
                // result into _state.NormOutput (mirrors the GQA path's
                // contract so the shared residual-add code below works
                // unchanged).
                RecordMlaLayer(cmdBuf, layer, mlaW, lw, seqLen, eps,
                    positions, kvCache);
                ProfSample("attn_block_mla");
            }
            else if (lw.Gemma4 is not null)
            {
                // Gemma-4 attention (V-from-K, weight-less V-norm, per-layer dual
                // head dim / rope, attn scale 1.0). Writes o_proj into NormOutput;
                // the shared post-attn-norm + residual #1 follow. When a
                // VulkanKvCache is supplied (autoregressive generation) the post-
                // norm/post-RoPE K and weight-less-normed V are appended to the
                // per-layer-strided cache and attention reads the full window;
                // otherwise (diffusion / single-shot) it is cacheless.
                RecordGemma4Attention(cmdBuf, layer, lw, seqLen, eps, positions, kvCache);
                ProfSample("attn_block_g4");
            }
            else
            {

            // Attn RMSNorm + Q projection — fused into one dispatch when
            // available (decode + Q8_0 + hidden ≤ shader cap). The fused
            // shader writes BOTH the normalised hidden state (for K/V to
            // read) AND the Q matmul output. Falls back to the standalone
            // pair on prefill, non-Q8_0 weights, or oversized hidden.
            bool gateRecorded = false;
            if (_postNormOnly)
            {
                // OLMo 2: NO pre-attention norm — the projections read the raw residual stream.
                RecordCopyHiddenToNormOutput(cmdBuf, seqLen * hiddenSize);
                RecordMatmul(cmdBuf, lw.Q, lw.QDeviceQuantType, _state.NormOutput, _state.Q,
                    lw.QOutputDim, lw.QInputDim, seqLen);
                RecordMatmul(cmdBuf, lw.K, lw.KDeviceQuantType, _state.NormOutput, _state.K,
                    lw.KOutputDim, lw.KInputDim, seqLen);
                RecordMatmul(cmdBuf, lw.V, lw.VDeviceQuantType, _state.NormOutput, _state.V,
                    lw.VOutputDim, lw.VInputDim, seqLen);
            }
            else if (TryRecordFusedRmsNormMatmul(cmdBuf,
                    _state.HiddenState, lw.AttnNormWeight,
                    lw.Q, lw.QDeviceQuantType,
                    _state.NormOutput, _state.Q,
                    lw.QOutputDim, lw.QInputDim, seqLen, eps))
            {
                // Fused path wrote NormOutput + Q; K/V follow over the same input.
                BarrierComputeToCompute(cmdBuf);
                RecordMatmul(cmdBuf, lw.K, lw.KDeviceQuantType, _state.NormOutput, _state.K,
                    lw.KOutputDim, lw.KInputDim, seqLen);
                BarrierComputeToCompute(cmdBuf);
                RecordMatmul(cmdBuf, lw.V, lw.VDeviceQuantType, _state.NormOutput, _state.V,
                    lw.VOutputDim, lw.VInputDim, seqLen);
            }
            else
            {
                // Q/K/V all read the post-attn-norm hidden state. On the MMVQ
                // decode path this shares one Q8_1 activation-quant across the
                // three GEMVs (issue #46 follow-up), and the attn rmsnorm is
                // fused with that quantize when the group qualifies (issue
                // #145). Non-qualifying groups fall back to standalone rmsnorm
                // + per-projection RecordMatmul with the same barriers.
                _mmvqGroupScratch[0] = new(lw.Q, lw.QDeviceQuantType, _state.Q, lw.QOutputDim);
                _mmvqGroupScratch[1] = new(lw.K, lw.KDeviceQuantType, _state.K, lw.KOutputDim);
                _mmvqGroupScratch[2] = new(lw.V, lw.VDeviceQuantType, _state.V, lw.VOutputDim);
                int groupSize = 3;
                // #2425 D1: the gate writes FfnGate, which nothing below touches before the gate apply (bias, LoRA, QK-norm and RoPE
                // only write Q/K/V), so recording it here is order-equivalent to the standalone RecordMatmul further down.
                if (lw.AttnGate is not null && GateInQkvGroupEnabled && lw.AttnGateInputDim == lw.QInputDim)
                {
                    _mmvqGroupScratch[3] = new(lw.AttnGate, lw.AttnGateDeviceQuantType, _state.FfnGate, lw.AttnGateOutputDim);
                    groupSize = 4;
                    gateRecorded = true;
                    GateInQkvGroupCount++;
                }
                // F16 normOut only when no F32 reader of NormOutput follows: the gate (if any) must be in the group (LoRA is refused inside).
                bool attnF16 = lw.AttnGate is null || gateRecorded;
                RecordNormedSharedInputMmvqGroup(cmdBuf, _state.HiddenState, lw.AttnNormWeight,
                    _state.NormOutput, lw.QInputDim, seqLen, eps,
                    _mmvqGroupScratch.AsSpan(0, groupSize), allowF16Activation: attnF16);
            }

            // Optional QKV biases — kernel path keeps the whole forward in
            // one submit. Each bias add writes a different output buffer
            // (Q / K / V are independent), so no inter-bias barrier needed.
            BarrierComputeToCompute(cmdBuf);
            if (lw.QBias is not null) _biasAdd.Record(cmdBuf, _state.Q, lw.QBias, seqLen, lw.QOutputDim);
            if (lw.KBias is not null) _biasAdd.Record(cmdBuf, _state.K, lw.KBias, seqLen, lw.KOutputDim);
            if (lw.VBias is not null) _biasAdd.Record(cmdBuf, _state.V, lw.VBias, seqLen, lw.VOutputDim);
            if (lw.QBias is not null || lw.KBias is not null || lw.VBias is not null)
                BarrierComputeToCompute(cmdBuf);

            // LoRA delta (q/k/v) — applied AFTER bias and BEFORE QK-norm /
            // RoPE so the delta contributes to the same downstream pipeline
            // as the base projection. The fused rmsnorm+matmul path above
            // still writes F32 normOut (its shader's contract), so the LoRA
            // matmul's input is materialised in either branch — no need to
            // bypass the fused path.
            if (_currentLora is not null)
            {
                MaybeApplyLoraDelta(cmdBuf, layer, "q_proj", _state.NormOutput, _state.Q,
                    seqLen, lw.QInputDim, lw.QOutputDim);
                MaybeApplyLoraDelta(cmdBuf, layer, "k_proj", _state.NormOutput, _state.K,
                    seqLen, lw.KInputDim, lw.KOutputDim);
                MaybeApplyLoraDelta(cmdBuf, layer, "v_proj", _state.NormOutput, _state.V,
                    seqLen, lw.VInputDim, lw.VOutputDim);
            }
            RecordQkNorm(cmdBuf, lw, seqLen, numHeads, numKvHeads, headDim, eps);
            if (lw.AttnGate is not null && !gateRecorded)
            {
                // Muse Glimmer: gate = attn_gate . attn_norm_out (NormOutput still holds the normed input); sigmoid is applied to the attention output below.
                RecordMatmul(cmdBuf, lw.AttnGate, lw.AttnGateDeviceQuantType, _state.NormOutput, _state.FfnGate,
                    lw.AttnGateOutputDim, lw.AttnGateInputDim, seqLen);
                BarrierComputeToCompute(cmdBuf);
            }
            // Runtime LoRA on the gate (#2418): the delta joins the pre-sigmoid logits, where the merged-weights model has it. Outside the block
            // above, so that it also applies when the gate was recorded in the QKV group (#2425 D1).
            if (lw.AttnGate is not null && _currentLora is not null)
                MaybeApplyLoraDelta(cmdBuf, layer, "attn_gate", _state.NormOutput, _state.FfnGate, seqLen, lw.AttnGateInputDim, lw.AttnGateOutputDim);
            ProfSample("qkv_proj");
            DpStamp(cmdBuf, DpCatQkv);

            // Attention input buffers: either the uncached K/V window or the full KV cache.
            VulkanDevice.Buffer kSrc, vSrc;
            int seqKv;
            int positionOffset;

            // Fused RoPE + KV-cache-write (issue #380, Vulkan port of CudaTransformerModel's
            // FusedRopeAndUpdateDevice / native/kernels/fused_rope_kv_write.cu). Collapses the
            // RoPE dispatch + COMPUTE→COMPUTE barrier + 2x vkCmdCopyBuffer + TRANSFER→COMPUTE
            // barrier into one COMPUTE dispatch + one COMPUTE→COMPUTE barrier. Gated to a plain
            // VulkanKvCache destination (matches the CUDA precedent's kvCache is CudaKvCache
            // gate) AND ascending-contiguous positions (VulkanKvCache.RecordUpdate's fast path —
            // the fused shader only knows startPos + t, not a per-token position lookup; the
            // TurboQuant / non-contiguous-batched paths below are unaffected and keep using their
            // existing unfused sequences).
            // SmolLM3 NoPE layers skip RoPE entirely (ModelConfig.NoRopeLayers); the fused shader always rotates.
            bool noRopeLayer = Config.IsNoRopeLayer(_firstLayer + layer);
            var fusedRope = kvCache is VulkanKvCache { Storage: VulkanKvStorage.F16 } ? _ropeKvWriteKvF16 : _ropeKvWrite;
            bool useFusedRopeKv = fusedRope is not null
                && _gptOss is null   // gpt-oss: YaRN table + mscale live in RecordRopeQk, not the fused shader
                && _ropeInvFreq is null
                && !noRopeLayer
                && kvCache is VulkanKvCache { HasCompactWindows: false } fusedCache
                && fusedCache.Storage == fusedRope.KvStorage
                && IsContiguousAscending(positions);

            if (useFusedRopeKv)
            {
                var vkCache = (VulkanKvCache)kvCache!;
                int kvStride = vkCache.KvStrideOf(layer);
                fusedRope!.Record(cmdBuf,
                    _state.Q, _state.K, _state.V, _state.PositionsBuffer,
                    vkCache.GetKeysBuffer(layer), vkCache.GetValuesBuffer(layer),
                    startPos: positions[0], kvStride: kvStride,
                    seqLen: seqLen, numHeads: numHeads, numKvHeads: numKvHeads,
                    headDim: headDim, ropeDim: _ropeDim, theta: _ropeTheta,
                    variant: _ropeVariant);
                ProfSample("rope");
                DpStamp(cmdBuf, DpCatRope);
                BarrierComputeToCompute(cmdBuf);
                // RecordUpdate would normally advance CurrentLength as a side effect of the
                // vkCmdCopyBuffer path; the fused kernel writes cache rows directly without
                // going through it, so mirror the length-tracking here.
                vkCache.AdvanceCurrentLength(positions, seqLen);
                kSrc = vkCache.GetKeysBuffer(layer);
                vSrc = vkCache.GetValuesBuffer(layer);
                seqKv = vkCache.CurrentLength;
                positionOffset = positions[0];
            }
            else
            {
                // RoPE on Q and K (skipped on NoPE layers)
                if (!noRopeLayer)
                    RecordRopeQk(cmdBuf, layer, seqLen, numHeads, numKvHeads, headDim);
                ProfSample("rope");
                DpStamp(cmdBuf, DpCatRope);

                if (kvCache is VulkanKvCache vkCache)
                {
                    // RoPE writes K; attention (via the cache buffers) reads K.
                    // Barrier the RoPE → KV copy, then the KV copy → attention. (The F32 copy path adds its own COMPUTE→TRANSFER barrier.)
                    BarrierComputeToCompute(cmdBuf);
                    vkCache.RecordUpdate(cmdBuf, _state.K, _state.V, positions, seqLen, layer, _kvF16Writer, _state.PositionsBuffer, BlockSet(vkCache.Storage)?.Writer, BlockSet(vkCache.Storage)?.ValueWriter,
                        BlockSet(vkCache.Storage)?.TqWriter);
                    // F32 rows are copied (transfer); F16, Q8_0 and Q4_0 rows are written by a compute dispatch. Q4_0 once took the transfer barrier
                    // here (#1884): attention then raced the quantiser and the logits changed run to run.
                    if (vkCache.Storage != VulkanKvStorage.F32) BarrierComputeToCompute(cmdBuf);
                    else BarrierTransferToCompute(cmdBuf);
                    kSrc = vkCache.GetKeysBuffer(layer);
                    vSrc = vkCache.GetValuesBuffer(layer);

                    // Compact sliding-window slot (#1176): row 0 holds position rowBase; masks are relative and K is stored after
                    // RoPE, so shifting the query offset and the KV length by the same base is exact.
                    int rowBase = vkCache.RowBaseOf(layer);
                    seqKv = vkCache.CurrentLength - rowBase;
                    positionOffset = positions[0] - rowBase;
                }
                else if (kvCache is VulkanTurboQuantKvCache tqCache)
                {
                    // TurboQuant: encode the freshly-projected K/V into compressed codes, then dequant
                    // the live range into the shared fp32 scratch the attention kernel reads. RoPE(K) →
                    // encode, encode(codes) → dequant, dequant(scratch) → attention are all COMPUTE; the
                    // same COMPUTE barriers also order the previous layer's attention reads of the shared
                    // scratch before this layer's dequant overwrites it (WAR).
                    BarrierComputeToCompute(cmdBuf);
                    tqCache.RecordUpdate(cmdBuf, _state.K, _state.V, positions, seqLen, layer);
                    BarrierComputeToCompute(cmdBuf);
                    tqCache.RecordDequant(cmdBuf, layer);
                    BarrierComputeToCompute(cmdBuf);
                    kSrc = tqCache.GetKeysBuffer();
                    vSrc = tqCache.GetValuesBuffer();
                    seqKv = tqCache.CurrentLength;
                    positionOffset = positions[0];
                }
                else if (kvCache is VulkanQuantizedKvCache qCache)
                {
                    // Q8_0/Q4_0: quantize K/V on write, dequant the live range into scratch before attention.
                    BarrierComputeToCompute(cmdBuf);
                    qCache.RecordUpdate(cmdBuf, _state.K, _state.V, positions, seqLen, layer);
                    BarrierComputeToCompute(cmdBuf);
                    qCache.RecordDequant(cmdBuf, layer);
                    BarrierComputeToCompute(cmdBuf);
                    kSrc = qCache.GetKeysBuffer();
                    vSrc = qCache.GetValuesBuffer();
                    seqKv = qCache.CurrentLength;
                    positionOffset = positions[0];
                }
                else
                {
                    BarrierComputeToCompute(cmdBuf);
                    kSrc = _state.K;
                    vSrc = _state.V;
                    seqKv = seqLen;
                    positionOffset = 0;
                }
            }

            // Gemma 3 family extras (no-op on every other architecture):
            //  - PerLayerSlidingWindow[layer]: per-layer override for the
            //    interleaved local/global pattern (e.g. layers 0,2 sliding,
            //    1,3 full). Resolved via GetLayerSlidingWindow.
            //  - QueryPreAttnScalar: optional override of the default
            //    1/sqrt(headDim) attention scale, passed via the shader's
            //    scaleOverride push constant.
            //  - AttnLogitSoftcap: pre-softmax tanh soft-cap (Gemma 2 sets
            //    50.0; Gemma 3 leaves it null). Forwarded via the shader's
            //    softCap push constant.
            int layerSlidingWindow = GetLayerSlidingWindow(layer);
            float attnScaleOverride = GetAttentionScaleOverride();
            float attnSoftCap = Config.AttnLogitSoftcap ?? 0.0f;
            ProfSample("kv_update");
            DpStamp(cmdBuf, DpCatKv);
            if (_embedSegLens is not null)
                RecordPackedEmbedAttention(cmdBuf, numHeads, numKvHeads, headDim, attnScaleOverride);
            else if (kvCache is VulkanKvCache { HasCompactWindows: false } qposCache
                && QPosKernelFor(qposCache.Storage) is not null && lw.AttnSinks is null
                && (!IsContiguousAscending(positions) || seqKv != positionOffset + seqLen))
            {
                // Selective recompute (#1531): query rows at arbitrary positions (non-contiguous, or a run inside an already-filled
                // cache). The flash / coopmat kernels derive each row's position as positionOffset + row and assert a tight span.
                AttentionQueryPositionsCount++;
                var tqQPos = TqAttentionOf(qposCache, layer);
                RecordTqQueryRotation(cmdBuf, tqQPos, _state.Q, seqLen, numHeads, headDim);
                if (TiledQueryPositionAttentionEnabled && QPosTiledKernelFor(qposCache.Storage) is { } tiled && tiled.CanDispatch(headDim, numHeads, numKvHeads))
                {
                    ProfNote("attn_qpos_tiled", seqLen, seqKv, numHeads);
                    AttentionQueryPositionsTiledCount++;
                    tiled.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput, seqLen, seqKv, numHeads, numKvHeads, headDim,
                        slidingWindow: layerSlidingWindow, softCap: attnSoftCap, scaleOverride: attnScaleOverride,
                        queryPositions: _state.PositionsBuffer, tq: tqQPos?.Operands);
                }
                else
                {
                ProfNote("attn_qpos", seqLen, seqKv, numHeads);
                QPosKernelFor(qposCache.Storage)!.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput, _state.PositionsBuffer,
                    seqQ: seqLen, seqKv: seqKv, numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                    slidingWindow: layerSlidingWindow, softCap: attnSoftCap, scaleOverride: attnScaleOverride, tq: tqQPos?.Operands);
                }
                RecordTqOutputRotation(cmdBuf, tqQPos, _state.AttnOutput, seqLen, numHeads, headDim);
            }
            else
            RecordAttention(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: layerSlidingWindow,
                softCap: attnSoftCap, scaleOverride: attnScaleOverride,
                sinks: lw.AttnSinks, tq: TqAttentionOf(kvCache, layer));
            // Query-relevance probe (#1531 step 4): reads the post-RoPE Q and the cache's K the attention just read; own buffers, no model state.
            if (_relevanceProbe is not null && kvCache is VulkanKvCache { HasCompactWindows: false } probeCache && probeCache.Storage == _relevanceProbe.KvStorage)
                _relevanceProbe.RecordLayer(cmdBuf, _state.Q, kSrc, vSrc, _state.PositionsBuffer, seqLen, numHeads, numKvHeads, headDim,
                    attnScaleOverride > 0.0f ? attnScaleOverride : 1.0f / MathF.Sqrt(headDim));
            BarrierComputeToCompute(cmdBuf);
            ProfSample("attention");
            DpStamp(cmdBuf, DpCatAttn);

            // MiMo-V2: V was zero-padded to the K head dim (VulkanWeights), so the attention output rows are K-shaped with exact-zero pad
            // columns; compact them to the V head dim (and apply attention_value_scale, linear in V) into the Q scratch (dead after attention).
            // The scale applies independently of the head dims (llama.cpp mimo2 scales every layer's attention output); with equal dims the
            // kernel degenerates to a scaled copy.
            VulkanDevice.Buffer attnOutBuf = _state.AttnOutput;
            if (Config.HasDistinctValueHeadDim || Config.AttentionValueScale is not null)
            {
                RecordAttnCompactScale(cmdBuf, _state.AttnOutput, _state.Q, seqLen * numHeads, headDim, Config.GetValueHeadDim(),
                    Config.AttentionValueScale ?? 1.0f);
                BarrierComputeToCompute(cmdBuf);
                attnOutBuf = _state.Q;
            }

            // Muse Glimmer gated attention: attnOut *= sigmoid(gate) before the output projection.
            if (lw.AttnGate is not null)
            {
                _attnGateMul!.Record(cmdBuf, attnOutBuf, _state.FfnGate, seqLen * lw.AttnGateOutputDim);
                BarrierComputeToCompute(cmdBuf);
            }

            // BitNet Sub-LN: in-place RMSNorm over the attention output before the
            // output projection. No-op for non-BitNet (AttnSubNormWeight null).
            if (lw.AttnSubNormWeight is { } attnSubNorm)
            {
                _rmsnorm.Record(cmdBuf, attnOutBuf, attnSubNorm, attnOutBuf,
                    rowCount: seqLen, n: lw.OInputDim, eps: eps);
                BarrierComputeToCompute(cmdBuf);
            }

            // Output projection → NormOutput (reuse slot). Issue #379: fuse
            // the residual add directly into this matmul's final store when
            // it qualifies (Q8_0, no bias / LoRA / Gemma post-attn-norm
            // sitting between the raw matmul result and the residual add —
            // any of those would mutate NormOutput before the add, which the
            // fused kernel bypasses entirely by writing straight into
            // AddScratch). Falls back to the standard matmul (+ bias +
            // barrier) otherwise; the residual add itself happens in the
            // shared code below either way.
            oProjFused = lw.OBias is null && _currentLora is null && lw.PostAttnNormWeight is null
                && _residualScale == 1.0f
                && TryRecordMatmulWithResidualQ8_0(cmdBuf, lw.O, lw.ODeviceQuantType,
                    attnOutBuf, _state.Residual, _state.AddScratch,
                    lw.OOutputDim, lw.OInputDim, seqLen);

            if (!oProjFused)
            {
                RecordMatmul(cmdBuf, lw.O, lw.ODeviceQuantType, attnOutBuf, _state.NormOutput,
                    lw.OOutputDim, lw.OInputDim, seqLen);

                BarrierComputeToCompute(cmdBuf);
                if (lw.OBias is not null)
                {
                    _biasAdd.Record(cmdBuf, _state.NormOutput, lw.OBias, seqLen, lw.OOutputDim);
                    BarrierComputeToCompute(cmdBuf);
                }
            }

            // LoRA delta (o_proj): y += scale * (attnOut · B) · A.
            if (_currentLora is not null)
            {
                MaybeApplyLoraDelta(cmdBuf, layer, "o_proj", attnOutBuf, _state.NormOutput,
                    seqLen, lw.OInputDim, lw.OOutputDim);
            }
            ProfSample("o_proj");
            DpStamp(cmdBuf, DpCatO);
            }  // end of GQA branch (else of MLA)

            // Gemma four-norm layout: post-attention RMSNorm applied to the
            // attention sublayer output (NormOutput) BEFORE the residual add.
            // In-place row-wise norm. No-op for non-Gemma (PostAttnNormWeight
            // null) — the standard two-norm residual is byte-identical.
            // #2425 D2: post-norm + residual add in one pass (bit-identical) when nothing sits between them.
            bool attnTailFused = !oProjFused && TryRecordNormResidualTail(cmdBuf, lw.PostAttnNormWeight, seqLen, hiddenSize);
            if (!attnTailFused && lw.PostAttnNormWeight is { } postAttnNorm1)
            {
                _rmsnorm.Record(cmdBuf, _state.NormOutput, postAttnNorm1, _state.NormOutput,
                    rowCount: seqLen, n: hiddenSize, eps: _postNormEps);
                BarrierComputeToCompute(cmdBuf);
            }

            // Granite residual multiplier: scale the attention sublayer output in place BEFORE the residual add
            // (the fused o_proj+residual shortcut above is disabled when it is set).
            if (_residualScale != 1.0f)
            {
                _embedScale!.Record(cmdBuf, _state.NormOutput, seqLen * hiddenSize, _residualScale);
                BarrierComputeToCompute(cmdBuf);
            }

            // Residual add #1: AddScratch = Residual + NormOutput. The add
            // reads from HiddenState (which aliases Residual — same slot)
            // and writes to AddScratch (the alternate slot). After the
            // rotate, HiddenState = old AddScratch and AddScratch = old
            // HiddenState — no copies, just a label swap. The single
            // ComputeToComputeBarrier covers the shader_write→shader_read
            // ordering the FFN rmsnorm needs to see the new hidden state.
            // Issue #379: skipped entirely when oProjFused already wrote
            // Residual + matmul(...) straight into AddScratch above.
            if (!oProjFused && !attnTailFused)
                _add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.AddScratch, seqLen * hiddenSize);
            _state.RotateHiddenSlot();
            BarrierComputeToCompute(cmdBuf);
            ProfSample("norm_resid");
            DpStamp(cmdBuf, DpCatResid);

            // Pre-FFN residual snapshot: Residual aliases HiddenState (same
            // slot); no copy needed.

            if (lw.Moe is { } moeW)
            {
                if (lw.Gemma4 is not null)
                {
                    // Gemma-4 dual parallel dense + MoE FFN. Writes the combined
                    // post_ffw_norm'd result into NormOutput so the shared
                    // residual-add below works unchanged; the per-layer output
                    // scale is applied after that add.
                    RecordGemma4Ffn(cmdBuf, layer, moeW, lw, seqLen, eps);
                }
                else
                {
                    // MoE FFN replaces the dense Gate/Up/Down with a sparse
                    // top-k expert dispatch. Writes the post-MoE result into
                    // _state.NormOutput so the shared residual-add below
                    // works unchanged.
                    // #2143: per-layer LoRA flags the expert-arm predicates read; reset right after so no other caller sees a stale layer.
                    _loraExpertsHere = _currentLora?.HasExpertSites(layer) == true;
                    _loraMoeHere = _currentLora?.HasMoeSites(layer) == true;
                    _loraMoeLayer = layer;
                    try
                    {
                        if (TryRecordMoeLayerDecodeFused(cmdBuf, moeW, lw, seqLen, eps))
                            downProjFused = true;   // the combine kernel wrote Residual + MoE output into AddScratch
                        else
                            RecordMoeLayer(cmdBuf, layer, moeW, lw, seqLen, eps);
                    }
                    finally { _loraExpertsHere = false; _loraMoeHere = false; }
                }
                ProfSample("ffn_moe");
            }
            else
            {

            // FFN RMSNorm + Gate projection — fused when available
            // (mirrors the attn-norm + Q fusion above). Up reads the
            // normalised hidden state written by the fused dispatch.
            if (_postNormOnly)
            {
                // OLMo 2: NO pre-FFN norm — gate/up read the raw post-attention residual stream.
                RecordCopyHiddenToNormOutput(cmdBuf, seqLen * hiddenSize);
                RecordMatmul(cmdBuf, lw.Gate, lw.GateDeviceQuantType, _state.NormOutput, _state.FfnGate,
                    lw.GateOutputDim, lw.GateInputDim, seqLen);
                RecordMatmul(cmdBuf, lw.Up, lw.UpDeviceQuantType, _state.NormOutput, _state.FfnUp,
                    lw.UpOutputDim, lw.UpInputDim, seqLen);
            }
            else if (TryRecordFusedRmsNormMatmul(cmdBuf,
                    _state.HiddenState, lw.FfnNormWeight,
                    lw.Gate, lw.GateDeviceQuantType,
                    _state.NormOutput, _state.FfnGate,
                    lw.GateOutputDim, lw.GateInputDim, seqLen, eps))
            {
                // Fused path wrote NormOutput + Gate; Up follows over the same input.
                BarrierComputeToCompute(cmdBuf);
                RecordMatmul(cmdBuf, lw.Up, lw.UpDeviceQuantType, _state.NormOutput, _state.FfnUp,
                    lw.UpOutputDim, lw.UpInputDim, seqLen);
            }
            else
            {
                // Gate/Up both read the post-ffn-norm hidden state. On the MMVQ
                // decode path this shares one Q8_1 activation-quant across the two
                // GEMVs, and the ffn rmsnorm is fused with that quantize when the
                // group qualifies (issue #145). Non-qualifying groups fall back to
                // standalone rmsnorm + per-projection RecordMatmul with the same
                // barriers.
                _mmvqGroupScratch[0] = new(lw.Gate, lw.GateDeviceQuantType, _state.FfnGate, lw.GateOutputDim);
                _mmvqGroupScratch[1] = new(lw.Up, lw.UpDeviceQuantType, _state.FfnUp, lw.UpOutputDim);
                RecordNormedSharedInputMmvqGroup(cmdBuf, _state.HiddenState, lw.FfnNormWeight,
                    _state.NormOutput, lw.GateInputDim, seqLen, eps,
                    _mmvqGroupScratch.AsSpan(0, 2), allowF16Activation: true);
            }

            BarrierComputeToCompute(cmdBuf);
            if (lw.GateBias is not null) _biasAdd.Record(cmdBuf, _state.FfnGate, lw.GateBias, seqLen, lw.GateOutputDim);
            if (lw.UpBias is not null) _biasAdd.Record(cmdBuf, _state.FfnUp, lw.UpBias, seqLen, lw.UpOutputDim);
            if (lw.GateBias is not null || lw.UpBias is not null)
                BarrierComputeToCompute(cmdBuf);

            // LoRA delta (gate/up): y += scale * (normOut · B) · A.
            if (_currentLora is not null)
            {
                MaybeApplyLoraDelta(cmdBuf, layer, "gate_proj", _state.NormOutput, _state.FfnGate,
                    seqLen, lw.GateInputDim, lw.GateOutputDim);
                MaybeApplyLoraDelta(cmdBuf, layer, "up_proj", _state.NormOutput, _state.FfnUp,
                    seqLen, lw.UpInputDim, lw.UpOutputDim);
            }
            ProfSample("ffn_gate_up");
            DpStamp(cmdBuf, DpCatGateUp);

            // FFN gate activation + down projection. Issue #71: on the
            // qualifying decode path (plain SwiGLU, Q8_0 down_proj, no bias /
            // LoRA / BitNet sub-norm / Gemma post-ffn-norm in the way) the
            // activation, its Q8_1 quantize, AND the down_proj MMVQ GEMV +
            // residual add collapse from 3 dispatches / 2 barriers into 2
            // dispatches / 1 barrier (activation+quantize fused; the GEMV
            // still needs its own barrier to see the just-quantized scratch).
            // Per-layer FFN width: Gemma-4 E2B has a double-wide MLP on its shared-KV
            // layers (6144 vs 12288). Size the activation by THIS layer's gate output,
            // not the model-wide maximum in Config.IntermediateSize, so the narrow
            // layers do not do (and read stale) work for rows that were never written (#917).
            int layerInterm = Config.IsGemma4DensePle && lw.GateOutputDim > 0 ? lw.GateOutputDim : intermediateSize;
            downProjFused = _residualScale == 1.0f
                && TryRecordFusedSwiGluQuantizeDownResidual(cmdBuf, lw, seqLen, layerInterm);

            if (!downProjFused)
            {
                // FFN gate activation: GeGLU-tanh (Gemma) when _geglu is non-null,
                // gated squared-ReLU (BitNet) when _relu2glu is non-null, otherwise
                // the standard SwiGLU. All fuse gate*act + up into SiluOutput; only
                // the gate non-linearity differs.
                // #2425: the F16-activation ffn-down records the activation and the GEMM itself.
                bool f16Down = TryRecordF16ActivationDown(cmdBuf, lw, seqLen, layerInterm);
                if (f16Down) { }
                else if (_geglu is not null)
                    _geglu.Record(cmdBuf, _state.FfnGate, _state.FfnUp, _state.SiluOutput, seqLen * layerInterm);
                else if (_relu2glu is not null)
                    _relu2glu.Record(cmdBuf, _state.FfnGate, _state.FfnUp, _state.SiluOutput, seqLen * layerInterm);
                else
                    _swiglu.Record(cmdBuf, _state.FfnGate, _state.FfnUp, _state.SiluOutput, seqLen * layerInterm);
                if (!f16Down)
                {
                    BarrierComputeToCompute(cmdBuf);
                    ProfSample("ffn_act");
                    DpStamp(cmdBuf, DpCatAct);
                }

                // BitNet Sub-LN: in-place RMSNorm over the gated FFN intermediate before
                // the down projection. No-op for non-BitNet (FfnSubNormWeight null).
                if (lw.FfnSubNormWeight is { } ffnSubNorm)
                {
                    _rmsnorm.Record(cmdBuf, _state.SiluOutput, ffnSubNorm, _state.SiluOutput,
                        rowCount: seqLen, n: lw.DownInputDim, eps: eps);
                    BarrierComputeToCompute(cmdBuf);
                }

                // Down projection. Issue #379: fuse the residual add directly
                // into this matmul's final store under the same qualification
                // rules as the o_proj site above (Q8_0, no bias / LoRA / Gemma
                // post-ffn-norm in between).
                downProjFused = !f16Down && lw.DownBias is null && _currentLora is null && lw.PostFfnNormWeight is null
                    && _residualScale == 1.0f
                    && TryRecordMatmulWithResidualQ8_0(cmdBuf, lw.Down, lw.DownDeviceQuantType,
                        _state.SiluOutput, _state.Residual, _state.AddScratch,
                        lw.DownOutputDim, lw.DownInputDim, seqLen);

                if (!downProjFused)
                {
                    if (!f16Down)
                        RecordMatmul(cmdBuf, lw.Down, lw.DownDeviceQuantType, _state.SiluOutput, _state.NormOutput,
                            lw.DownOutputDim, lw.DownInputDim, seqLen);
                    BarrierComputeToCompute(cmdBuf);
                    if (lw.DownBias is not null)
                    {
                        _biasAdd.Record(cmdBuf, _state.NormOutput, lw.DownBias, seqLen, lw.DownOutputDim);
                        BarrierComputeToCompute(cmdBuf);
                    }
                }
            }

            // LoRA delta (down_proj): y += scale * (siluOut · B) · A.
            // Input is post-SwiGLU (siluOut), not normOut. The base GEMM
            // already wrote into normOut, so we accumulate delta in place.
            if (_currentLora is not null)
            {
                MaybeApplyLoraDelta(cmdBuf, layer, "down_proj", _state.SiluOutput, _state.NormOutput,
                    seqLen, lw.DownInputDim, lw.DownOutputDim);
            }
            ProfSample("ffn_down");
            DpStamp(cmdBuf, DpCatDown);
            }  // end of dense-FFN branch (else of MoE)

            // Gemma four-norm layout: post-FFN RMSNorm applied to the FFN
            // sublayer output (NormOutput) BEFORE the residual add. In-place
            // row-wise norm. No-op for non-Gemma (PostFfnNormWeight null).
            bool ffnTailFused = !downProjFused && TryRecordNormResidualTail(cmdBuf, lw.PostFfnNormWeight, seqLen, hiddenSize);
            if (!ffnTailFused && lw.PostFfnNormWeight is { } postFfnNorm1)
            {
                _rmsnorm.Record(cmdBuf, _state.NormOutput, postFfnNorm1, _state.NormOutput,
                    rowCount: seqLen, n: hiddenSize, eps: _postNormEps);
                BarrierComputeToCompute(cmdBuf);
            }

            // Granite residual multiplier on the FFN / MoE sublayer output (fused down+residual is gated off).
            if (_residualScale != 1.0f)
            {
                _embedScale!.Record(cmdBuf, _state.NormOutput, seqLen * hiddenSize, _residualScale);
                BarrierComputeToCompute(cmdBuf);
            }

            // Residual add #2: AddScratch = Residual + NormOutput; then rotate
            // the slot so the new hidden state lives in the buffer we just
            // wrote. See residual add #1 comment above for why no copy is
            // needed. Issue #379: skipped when downProjFused already wrote
            // Residual + matmul(...) straight into AddScratch above.
            if (!downProjFused && !ffnTailFused)
                _add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.AddScratch, seqLen * hiddenSize);
            _state.RotateHiddenSlot();
            ProfSample("norm_resid");
            DpStamp(cmdBuf, DpCatResid);

            // Gemma-4 dense-PLE per-layer injection (#734): gated residual added AFTER the FFN residual and
            // BEFORE layer_output_scale (llama.cpp gemma4.cpp / CPU RunGemma4Layer).
            if (lw.Gemma4 is { PleGate: not null } g4ple)
            {
                BarrierComputeToCompute(cmdBuf);
                RecordGemma4PleInject(cmdBuf, layer, g4ple, seqLen, eps);
            }

            // Gemma-4 per-layer output scale (layer_output_scale) — the LAST
            // per-layer op, an in-place scalar multiply on the post-residual
            // hidden state. Reuses the embedding-scale kernel (a generic scalar
            // multiply). No-op on every other architecture (lw.Gemma4 null).
            if (lw.Gemma4 is { } g4scale)
            {
                BarrierComputeToCompute(cmdBuf);
                // AR gemma4: every row uses layer_output_scale. DiffusionGemma: the
                // canvas rows [P, seqLen) use layer_output_scale, the PROMPT rows
                // [0, P) use enc_layer_output_scale (same backbone weights — the
                // encoder contributes ONLY the scalar). layer_output_scale is applied
                // to ALL rows first (the canvas-correct value); then the contiguous
                // HEAD prompt rows [0, P) are corrected by the enc/layer ratio. Prompt
                // rows start at offset 0, so the whole-buffer kernel (which processes
                // P*hidden elements from the start) hits exactly them — no offset binding.
                _embedScale!.Record(cmdBuf, _state.HiddenState, seqLen * hiddenSize, g4scale.LayerOutputScale);
                int regionP = DiffusionRegionPrefix(seqLen);
                float? encScale = _cpuWeights.Layers[_firstLayer + layer].Gemma4?.EncLayerOutputScale;
                if (regionP > 0 && encScale is float enc && g4scale.LayerOutputScale != 0f)
                {
                    BarrierComputeToCompute(cmdBuf);
                    float ratio = enc / g4scale.LayerOutputScale;
                    _embedScale!.Record(cmdBuf, _state.HiddenState, regionP * hiddenSize, ratio);
                }
            }

            // Device-side PostLayer residual modifier (#1618), e.g. a ternary steering adapter. In place on the
            // post-layer HiddenState; null (the default) costs this one branch per layer.
            if (residualModifier is not null && residualModifier.AppliesTo(_firstLayer + layer))
            {
                BarrierComputeToCompute(cmdBuf);
                residualModifier.Record(cmdBuf, _state.HiddenState, _firstLayer + layer, seqLen, hiddenSize);
            }

            if (taps is not null && !TapAt(tapState!, taps, DotLLM.Core.Diagnostics.HookPoint.PostLayer, layer,
                    _state.HiddenState, seqLen - 1, ref cmdBuf, positions, out tapAbortAt))
                return FinishTapAbort(tapState!, tapAbortAt, kvCache, tapKvEntry, seqLen);

            // COMPUTE→COMPUTE between layers — next iteration's first op is
            // the attention RMSNorm, which reads the freshly-rotated
            // HiddenState written by the add.
            if (layer < Config.NumLayers - 1)
                BarrierComputeToCompute(cmdBuf);
        }

        // 3-embed. Embedding forward (#1406): final RMSNorm of the pooled row(s) only, no LM head, then a read-back of
        //          just those rows. Same graph as the logits path up to llama.cpp's result_norm.
        if (embedForward)
            return FinishEmbeddingForward(cmdBuf, seqLen, hiddenSize, eps, deviceId);

        // 3a. PKV prefill: the captured per-layer K/V is all we need — skip the final
        //     norm + LM head entirely (the generator discards the prefill result).
        if (_pkvPhase == DiffusionKvPhase.Prefill)
        {
            _submit.SubmitAndWait();
            return UnmanagedTensor.Allocate(new TensorShape(1, vocabSize), DType.Float32, deviceId: -1);
        }

        // 3a'. Headless pipeline stage (non-last): the final-norm/LM-head weights are 64-byte stubs
        //      and the logits are discarded by the pipeline wrapper anyway — it reads
        //      DownloadHiddenState after this returns (fence-ordered by the SubmitAndWait, same
        //      contract as the full-forward case). Skipping the head here also saves the
        //      vocab-scale LM-head matmul every decode step.
        if (_headless)
        {
            _submit.SubmitAndWait();
            return UnmanagedTensor.Allocate(new TensorShape(1, vocabSize), DType.Float32, deviceId: -1);
        }

        // 3b. DiffusionGemma: final RMSNorm + LM head over ALL positions (the
        //     diffusion generator gathers logit rows for the masked canvas
        //     positions, not just the last token). Returns [seqLen, vocab].
        if (allRowHead || (_diffusionMaskMode != AttentionMaskMode.Causal && Config.DiffusionConfig is not null))
        {
            var rows = FinishDiffusionForward(cmdBuf, seqLen, hiddenSize, vocabSize, eps, deviceId);
            if (RoutingTap is not null) FlushRoutingTap(seqLen);   // test seam (#2143): the all-row head submits and waits inside; it skipped the flush (prefill taps were empty)
            if (taps is not null)
            {
                // The all-row head submitted and waited: deliver the deferred taps recorded in that command buffer. They were silently dropped here, so a
                // DFlash verify (2..BlockSize rows) never injected its target features and every later draft block ran on a stale context (#2430).
                try
                {
                    if (!tapState!.Immediate) tapState.DeliverDeferred(positions);
                }
                catch
                {
                    rows.Dispose();
                    throw;
                }
                finally
                {
                    tapState!.End();
                }
            }
            return rows;
        }

        // 3. Final RMSNorm on the last token only, then LM head.
        //    The last hidden state was just written by the final layer's
        //    residual add (compute shader). The following single-row copy
        //    runs in TRANSFER, so we need a compute→transfer barrier — a
        //    plain ComputeToComputeBarrier does NOT synchronise transfer
        //    reads against prior compute writes.
        if (taps is not null)
        {
            if (!TapAt(tapState!, taps, DotLLM.Core.Diagnostics.HookPoint.PreFinalNorm, -1,
                    _state.HiddenState, seqLen - 1, ref cmdBuf, positions, out tapAbortAt))
                return FinishTapAbort(tapState!, tapAbortAt, kvCache, tapKvEntry, seqLen);
            // PreLmHead with every row: a dedicated all-row final norm into the NormOutput scratch (the head below overwrites it).
            if (tapState!.Rows(DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1) > 1)
            {
                KernelSupport.ComputeTransferFullBarrier(cmdBuf);
                _rmsnorm.Record(cmdBuf, _state.HiddenState, _weights.OutputNormWeight, _state.NormOutput,
                    rowCount: seqLen, n: hiddenSize, eps: eps);
                if (!TapAt(tapState, taps, DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1,
                        _state.NormOutput, 0, ref cmdBuf, positions, out tapAbortAt))
                    return FinishTapAbort(tapState, tapAbortAt, kvCache, tapKvEntry, seqLen);
            }
        }
        long rowBytes = (long)hiddenSize * sizeof(float);
        long lastRowOffset = (long)(seqLen - 1) * rowBytes;
        BarrierComputeToTransfer(cmdBuf);
        RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.NormOutput,
            srcOffset: (ulong)lastRowOffset, dstOffset: 0, size: (ulong)rowBytes);
        BarrierTransferToCompute(cmdBuf);

        _rmsnorm.Record(cmdBuf, _state.NormOutput, _weights.OutputNormWeight, _state.NormOutput,
            rowCount: 1, n: hiddenSize, eps: eps);
        BarrierComputeToCompute(cmdBuf);
        if (taps is not null && tapState!.Rows(DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1) == 1
            && !TapAt(tapState, taps, DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1,
                _state.NormOutput, 0, ref cmdBuf, positions, out tapAbortAt))
            return FinishTapAbort(tapState, tapAbortAt, kvCache, tapKvEntry, seqLen);

        RecordMatmul(cmdBuf, _weights.OutputWeight, _weights.OutputDeviceQuantType,
            _state.NormOutput, _state.Logits,
            _weights.OutputOutputDim, _weights.OutputInputDim, seqLen: 1);
        if (_currentLora is not null) ModelSite.ApplyHead(cmdBuf, _currentLora, _state.NormOutput, _state.Logits, 1, hiddenSize, vocabSize);   // #2333: lm_head delta on the RAW logits (the soft-cap runs on the host after the download)

        // 4. COMPUTE→HOST barrier for the vocab-row download that follows, submit, wait.
        DpStamp(cmdBuf, DpCatLmHead);
        if (_profActive && PrefillProfileGpu) ProfGpuStamp("lm_head");
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        DpPreSubmit();
        _submit.SubmitAndWait();
        DpPostSubmit();
        if (RoutingTap is not null) FlushRoutingTap(seqLen);   // test seam (#2143): the per-layer selections, after the fence
        if (_profActive)
        {
            _profMs!.TryGetValue("lm_head", out double lmAcc);
            _profMs["lm_head"] = lmAcc + (System.Diagnostics.Stopwatch.GetTimestamp() - _profLastTicks)
                * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
            _profCounts!["lm_head"] = 1;
            ProfEnd(seqLen);
        }

        // 5. Return logits as a host-resident UnmanagedTensor [1, vocabSize].
        var shape = new TensorShape(1, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
        unsafe
        {
            var dest = new Span<float>((void*)result.DataPointer, vocabSize);
            _device.Download(_state.Logits, dest);
            // Gemma 2/3 final-logit soft-cap: z' = cap * tanh(z / cap). The
            // lm_head download already brings logits to host, so this is the
            // cheaper option vs an extra device-side dispatch + readback.
            // Mirrors the CPU TransformerModel.ApplyFinalLogitSoftcap; no-op
            // when Config.FinalLogitSoftcap is null or non-positive.
            ApplyFinalLogitSoftcapHost(dest);
        }
        if (taps is not null)
        {
            try
            {
                if (!tapState!.Immediate) tapState.DeliverDeferred(positions);
            }
            catch
            {
                result.Dispose();
                throw;
            }
            finally
            {
                tapState!.End();
            }
        }
        DpEnd();
        return result;
    }

    // ── Embedding output (#1406) ─────────────────────────────────────────────

    /// <summary>Which rows of the post-final-norm hidden state an embedding forward reads back.</summary>
    private enum EmbedRows { None, All, First, Last }

    private EmbedRows _embedRows;
    private VulkanDevice.Buffer? _embedReadback;
    private long _embedReadbackBytes;

    /// <summary>Grows the host-readback buffer for <paramref name="rows"/> x <paramref name="hiddenSize"/> floats. Call outside recording.</summary>
    private void EnsureEmbedReadback(int rows, int hiddenSize)
    {
        long bytes = (long)rows * hiddenSize * sizeof(float);
        if (_embedReadback is not null && _embedReadbackBytes >= bytes) return;
        _embedReadback?.Dispose();
        _embedReadback = _device.AllocateHostReadback(bytes);
        _embedReadbackBytes = bytes;
        InvalidateKernelCaches();   // a cached RMSNorm descriptor set may reference the old handle
    }

    /// <summary>
    /// Embedding forward tail: final RMSNorm (no LM head) of the rows pooling reads, written straight into a host-readback
    /// buffer. For last/cls pooling only that one row is copied to the norm scratch, normalised and downloaded
    /// (hiddenSize floats), never the full sequence.
    /// </summary>
    private unsafe ITensor FinishEmbeddingForward(nint cmdBuf, int seqLen, int hiddenSize, float eps, int deviceId)
    {
        var segs = _embedSegLens;
        int rows = _embedRows == EmbedRows.All ? seqLen : (segs?.Length ?? 1);
        if (_embedRows == EmbedRows.All)
        {
            // The last layer's residual add is a compute write the norm reads; the layer loop only barriers BETWEEN layers.
            BarrierComputeToCompute(cmdBuf);
            _rmsnorm.Record(cmdBuf, _state.HiddenState, _weights.OutputNormWeight, _embedReadback!,
                rowCount: seqLen, n: hiddenSize, eps: eps);
        }
        else
        {
            long rowBytes = (long)hiddenSize * sizeof(float);
            BarrierComputeToTransfer(cmdBuf);
            if (segs is null)
            {
                long rowOffset = _embedRows == EmbedRows.Last ? (long)(seqLen - 1) * rowBytes : 0;
                RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.NormOutput,
                    srcOffset: (ulong)rowOffset, dstOffset: 0, size: (ulong)rowBytes);
            }
            else
            {
                // Packed forward (#1437): gather each document's pooled row (its last / first token) into NormOutput row s.
                long start = 0;
                for (int s = 0; s < segs.Length; s++)
                {
                    long row = _embedRows == EmbedRows.Last ? start + segs[s] - 1 : start;
                    RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.NormOutput,
                        srcOffset: (ulong)(row * rowBytes), dstOffset: (ulong)((long)s * rowBytes), size: (ulong)rowBytes);
                    start += segs[s];
                }
            }
            BarrierTransferToCompute(cmdBuf);
            _rmsnorm.Record(cmdBuf, _state.NormOutput, _weights.OutputNormWeight, _embedReadback!,
                rowCount: rows, n: hiddenSize, eps: eps);
        }
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _submit.SubmitAndWait();

        var result = UnmanagedTensor.Allocate(new TensorShape(rows, hiddenSize), DType.Float32, deviceId: -1);
        _device.Download(_embedReadback!, new Span<float>((void*)result.DataPointer, rows * hiddenSize));
        return result;
    }

    /// <summary>Token count of each document of the packed embedding forward in flight (#1437); null for an ordinary forward.</summary>
    private int[]? _embedSegLens;

    /// <summary>Test-only (#1437): attend across document boundaries in a packed forward, to prove the tests can detect a wrong mask.</summary>
    internal bool EmbedPackLeakMutant { get; set; }

    /// <summary>
    /// Packed-embedding attention (#1437): one causal dispatch per document over its slice of Q/K/V/AttnOutput (sub-range descriptors),
    /// so documents never attend across boundaries. Every other op of the layer is row-independent and runs once over all packed rows.
    /// </summary>
    private void RecordPackedEmbedAttention(nint cmdBuf, int numHeads, int numKvHeads, int headDim, float scaleOverride)
    {
        var segs = _embedSegLens!;
        var fa = _flashAttentionCoopmat!;
        long qRow = (long)numHeads * headDim * sizeof(float), kvRow = (long)numKvHeads * headDim * sizeof(float);
        if (EmbedPackLeakMutant)
        {
            // Test-only mutant: ONE causal dispatch over the whole concatenation, so later documents attend earlier ones.
            int total = 0;
            foreach (int l in segs) total += l;
            fa.RecordSlice(cmdBuf, _state.Q, 0, _state.K, _state.V, 0, _state.AttnOutput, 0, total, numHeads, numKvHeads, headDim, scaleOverride);
            return;
        }
        long start = 0;
        for (int s = 0; s < segs.Length; s++)
        {
            fa.RecordSlice(cmdBuf, _state.Q, start * qRow, _state.K, _state.V, start * kvRow, _state.AttnOutput, start * qRow,
                segs[s], numHeads, numKvHeads, headDim, scaleOverride);
            start += segs[s];
        }
    }

    /// <summary>
    /// True when documents can be packed into one embedding forward: the validated plain-causal
    /// decoder shape (Qwen3), the coopmat flash kernel serving the head dim, no window / soft-cap / sinks / distinct V dim, and row
    /// strides that are valid sub-range descriptor offsets.
    /// </summary>
    private bool CanPackEmbeddings()
    {
        if (Environment.GetEnvironmentVariable("DOTLLM_EMBED_PACK") == "0") return false;
        if (Config.Architecture != DotLLM.Core.Configuration.Architecture.Qwen || _flashAttentionCoopmat is null) return false;
        if (Config.HeadDim > _flashAttentionCoopmat.SupportedMaxHeadDim || Config.HasDistinctValueHeadDim || Config.AttentionValueScale is not null) return false;
        if (Config.AttnLogitSoftcap is not null || _gptOss is not null || Config.NumSharedKvLayers > 0) return false;
        for (int l = 0; l < Config.NumLayers; l++)
            if (GetLayerSlidingWindow(l) != 0) return false;
        long kvRow = (long)Config.NumKvHeads * Config.HeadDim * sizeof(float);
        return kvRow % 256 == 0 && ((long)Config.NumAttentionHeads * Config.HeadDim * sizeof(float)) % 256 == 0;
    }

    /// <summary>Token budget of one packed forward (#1437). Packing stops adding documents once the next would exceed it.</summary>
    internal static int EmbedPackTokenBudget =>
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_EMBED_PACK_TOKENS"), out int v) && v > 0 ? v : 1024;

    /// <summary>Proof hook (#2333): packed multi-document embedding forwards run.</summary>
    internal long PackedEmbedForwards { get; private set; }

    private ITensor RunPackedEmbedForward(IReadOnlyList<int[]> docs, int from, int count, EmbedRows rows, ILoraAdapter? adapter = null)
    {
        PackedEmbedForwards++;
        int total = 0;
        for (int i = 0; i < count; i++) total += docs[from + i].Length;
        var tokens = new int[total]; var positions = new int[total];
        var segs = new int[count];
        int off = 0;
        for (int i = 0; i < count; i++)
        {
            var d = docs[from + i];
            segs[i] = d.Length;
            for (int t = 0; t < d.Length; t++) { tokens[off + t] = d[t]; positions[off + t] = t; }   // positions restart per document
            off += d.Length;
        }
        if (_headless || _noTokenEmbed || _seedHiddenRows is not null || _pkvPhase != DiffusionKvPhase.None
            || Config.DiffusionConfig is not null || _diffusionMaskMode != AttentionMaskMode.Causal)
            throw new NotSupportedException($"{Config.Architecture}: embedding extraction is not available on this Vulkan model variant.");
        _embedRows = rows; _embedSegLens = segs;
        try { return adapter is null ? Forward(tokens, positions, deviceId: 0, kvCache: null) : Forward(tokens, positions, deviceId: 0, kvCache: null, adapter); }
        finally { _embedRows = EmbedRows.None; _embedSegLens = null; }
    }

    private ITensor RunEmbedForward(ReadOnlySpan<int> tokenIds, EmbedRows rows, ILoraAdapter? adapter = null)
    {
        if (_headless || _noTokenEmbed || _seedHiddenRows is not null || _pkvPhase != DiffusionKvPhase.None
            || Config.DiffusionConfig is not null || _diffusionMaskMode != AttentionMaskMode.Causal)
            throw new NotSupportedException(
                $"{Config.Architecture}: embedding extraction is not available on this Vulkan model variant (pipeline stage / diffusion).");
        var positions = new int[tokenIds.Length];
        for (int i = 0; i < positions.Length; i++) positions[i] = i;
        _embedRows = rows;
        try { return adapter is null ? Forward(tokenIds, positions, deviceId: 0, kvCache: null) : Forward(tokenIds, positions, deviceId: 0, kvCache: null, adapter); }
        finally { _embedRows = EmbedRows.None; }
    }

    /// <summary>
    /// Admission of an adapter on the embedding-extraction entries (#2333): the layer sites and the token-embedding site apply (the same hooks as the LM forward); an <c>lm_head</c> entry is
    /// refused by name, because these entries never run the LM head (a delta on it would be silently dropped).
    /// </summary>
    private void RequireEmbeddingAdapter(ILoraAdapter adapter)
    {
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(VulkanTransformerModel), Config.VocabSize, Config.HiddenSize, VulkanModelSiteSupport.EmbeddingOnlyDora);
        RequireAdapterAcceptable(adapter);
    }

    /// <inheritdoc/>
    public ITensor ForwardHidden(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, ILoraAdapter? adapter)
    {
        if (adapter is null) return ForwardHidden(tokenIds, positions, deviceId);
        RequireEmbeddingAdapter(adapter);
        for (int i = 0; i < positions.Length; i++)
            if (positions[i] != i)
                throw new NotSupportedException("Vulkan ForwardHidden supports only positions 0..n-1 (cacheless embedding forward).");
        return RunEmbedForward(tokenIds, EmbedRows.All, adapter);
    }

    /// <inheritdoc/>
    public void ForwardHiddenBatch(IReadOnlyList<int[]> sequences, IEmbeddingModel.HiddenStateConsumer consume, int deviceId, ILoraAdapter? adapter)
        => ForwardHiddenForPooling(sequences, PoolingType.Mean, consume, deviceId, adapter);   // PoolingType.Mean = every row (the consumer pools)

    /// <inheritdoc/>
    /// <remarks>The adapter applies to the packed multi-document forward too (layer sites are row-wise and the embedding site gathers per token row, so segments do not interact).</remarks>
    public unsafe void ForwardHiddenForPooling(IReadOnlyList<int[]> sequences, PoolingType pooling,
        IEmbeddingModel.HiddenStateConsumer consume, int deviceId, ILoraAdapter? adapter)
    {
        if (adapter is null) { ForwardHiddenForPooling(sequences, pooling, consume, deviceId); return; }
        RequireEmbeddingAdapter(adapter);
        ForwardHiddenForPoolingCore(sequences, pooling, consume, adapter);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Post-final-norm hidden state of every position (llama.cpp's <c>result_norm</c>); the LM head is not run. Mean pooling needs
    /// every row; last/cls pooling should go through <c>ForwardHiddenForPooling</c>, which reads back one row.
    /// Validated against the CPU path for Qwen3-Embedding only; other architectures share the graph but are unvalidated.
    /// </remarks>
    public ITensor ForwardHidden(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
    {
        for (int i = 0; i < positions.Length; i++)
            if (positions[i] != i)
                throw new NotSupportedException("Vulkan ForwardHidden supports only positions 0..n-1 (cacheless embedding forward).");
        return RunEmbedForward(tokenIds, EmbedRows.All);
    }

    /// <inheritdoc/>
    public void ForwardHiddenForPooling(IReadOnlyList<int[]> sequences, PoolingType pooling,
        IEmbeddingModel.HiddenStateConsumer consume, int deviceId)
        => ForwardHiddenForPoolingCore(sequences, pooling, consume, null);

    private unsafe void ForwardHiddenForPoolingCore(IReadOnlyList<int[]> sequences, PoolingType pooling,
        IEmbeddingModel.HiddenStateConsumer consume, ILoraAdapter? adapter)
    {
        var rows = pooling switch { PoolingType.Last => EmbedRows.Last, PoolingType.Cls => EmbedRows.First, _ => EmbedRows.All };
        bool pack = sequences.Count > 1 && CanPackEmbeddings();
        int budget = EmbedPackTokenBudget;
        int i = 0;
        while (i < sequences.Count)
        {
            // Pack consecutive documents (>= 2 tokens each; a 1-token document keeps the ordinary path) up to the token budget (#1437).
            int n = 1, tokens = sequences[i].Length;
            if (pack && tokens >= 2)
                while (i + n < sequences.Count && sequences[i + n].Length >= 2 && tokens + sequences[i + n].Length <= budget)
                    tokens += sequences[i + n++].Length;
            if (n == 1)
            {
                using var hidden = RunEmbedForward(sequences[i], rows, adapter);
                consume(i, new ReadOnlySpan<float>((void*)hidden.DataPointer, (int)(hidden.Shape[0] * hidden.Shape[1])));
            }
            else
            {
                using var hidden = RunPackedEmbedForward(sequences, i, n, rows, adapter);
                int h = Config.HiddenSize;
                var all = new ReadOnlySpan<float>((void*)hidden.DataPointer, (int)(hidden.Shape[0] * hidden.Shape[1]));
                long start = 0;
                for (int s = 0; s < n; s++)
                {
                    int len = sequences[i + s].Length;
                    consume(i + s, rows == EmbedRows.All ? all.Slice((int)(start * h), len * h) : all.Slice(s * h, h));
                    start += len;
                }
            }
            i += n;
        }
    }

    /// <inheritdoc/>
    public PoolingType? DeclaredPoolingType => Config.PoolingType;

    /// <summary>
    /// DiffusionGemma forward tail: final RMSNorm + LM head over ALL <paramref name="seqLen"/>
    /// positions (vs the AR path's last-token-only head), returning a host-resident
    /// <c>[seqLen, vocab]</c> logits tensor (per-row final soft-cap applied). Used only by the
    /// diffusion forward — the canvas generator gathers the masked-position rows.
    /// </summary>
    private ITensor FinishDiffusionForward(nint cmdBuf, int seqLen, int hiddenSize, int vocabSize, float eps, int deviceId)
    {
        // The last layer's residual add wrote HiddenState in a compute dispatch; the norm below reads
        // it. The per-layer loop only barriers BETWEEN layers, so without this the norm races the
        // add (all-row scoring, #564, was off by ~1e-2 on every row before this).
        BarrierComputeToCompute(cmdBuf);

        // Final RMSNorm over every row, in place on HiddenState → NormOutput.
        _rmsnorm.Record(cmdBuf, _state.HiddenState, _weights.OutputNormWeight, _state.NormOutput,
            rowCount: seqLen, n: hiddenSize, eps: eps);
        BarrierComputeToCompute(cmdBuf);

        VulkanDevice.Buffer logitsBuf = EnsureDiffusionLogits(seqLen, vocabSize);
        RecordMatmul(cmdBuf, _weights.OutputWeight, _weights.OutputDeviceQuantType,
            _state.NormOutput, logitsBuf,
            _weights.OutputOutputDim, _weights.OutputInputDim, seqLen: seqLen);
        if (_currentLora is not null) ModelSite.ApplyHead(cmdBuf, _currentLora, _state.NormOutput, logitsBuf, seqLen, hiddenSize, vocabSize);   // #2333: every row of the all-row head

        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _submit.SubmitAndWait();

        var shape = new TensorShape(seqLen, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
        unsafe
        {
            var dest = new Span<float>((void*)result.DataPointer, seqLen * vocabSize);
            _device.Download(logitsBuf, dest);
            // Per-row Gemma final-logit soft-cap (no-op when FinalLogitSoftcap is null).
            if ((Config.FinalLogitSoftcap is float cap && cap > 0f) || _logitScale != 1.0f || _logitMultiplier != 1.0f)
                for (int r = 0; r < seqLen; r++)
                    ApplyFinalLogitSoftcapHost(dest.Slice(r * vocabSize, vocabSize));
        }
        return result;
    }

    /// <summary>Lazily (re)allocates the all-position diffusion logits buffer for <paramref name="rows"/> × <paramref name="vocab"/>.</summary>
    private VulkanDevice.Buffer EnsureDiffusionLogits(int rows, int vocab)
    {
        if (_diffusionLogits is null || _diffusionLogitsCapacityRows < rows)
        {
            _diffusionLogits?.Dispose();
            _diffusionLogits = _device.AllocateHostReadback((long)rows * vocab * sizeof(float));
            _diffusionLogitsCapacityRows = rows;
            // The new handle invalidates any cached lm-head matmul descriptor set.
            InvalidateKernelCaches();
        }
        return _diffusionLogits;
    }

    /// <summary>
    /// Downloads the post-transformer hidden state (all <paramref name="seqLen"/> rows)
    /// from device-local memory to a freshly-allocated host CPU tensor. Must be called
    /// immediately after <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>
    /// while the device buffers are still valid.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Used by the M1 Vulkan/CUDA hybrid model to extract the hidden state after the
    /// Vulkan-resident layers complete and pass it to the CUDA backend for the
    /// remaining layers. The <c>Forward</c> call on a model loaded with
    /// <c>numVulkanLayers</c> (via <c>config with {{ NumLayers = numVulkanLayers }}</c>)
    /// runs only those layers; the returned logits from <c>Forward</c> are discarded.
    /// </para>
    /// <para>
    /// Two synchronous operations: <c>vkCmdCopyBuffer</c> DEVICE_LOCAL → HOST_VISIBLE
    /// staging (one fence wait), then a host-side <c>MemoryCopy</c>. Both are off
    /// the per-token hot path for the M1 proof-of-concept; async overlap is M3 scope.
    /// </para>
    /// </remarks>
    /// <param name="seqLen">Number of tokens whose hidden states to download. Must match the last Forward call's seqLen.</param>
    /// <returns>
    /// A newly allocated CPU tensor [<paramref name="seqLen"/>, hiddenSize], FP32, deviceId=-1.
    /// Caller owns disposal.
    /// </returns>
    public unsafe ITensor DownloadHiddenState(int seqLen)
    {
        if (seqLen <= 0)
            throw new ArgumentOutOfRangeException(nameof(seqLen));

        int hiddenSize = Config.HiddenSize;
        long bytes = (long)seqLen * hiddenSize * sizeof(float);
        var shape = new TensorShape(seqLen, hiddenSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);

        // Copy DEVICE_LOCAL → HOST_VISIBLE staging via a separate synchronous command buffer.
        // The caller's Forward call already did SubmitAndWait so the compute writes are visible.
        using var staging = _device.AllocateHostReadback(bytes);   // host-read (#2523)
        _device.CopyBufferRangeSynchronous(_state.HiddenState, staging,
            srcOffset: 0, dstOffset: 0, size: (ulong)bytes);
        _device.Download(staging, new Span<float>((void*)result.DataPointer, seqLen * hiddenSize));

        return result;
    }

    /// <summary>
    /// Resume-from-hidden entry for pipeline parallelism (layer-spanning): runs this stage's layers
    /// (global <c>[_firstLayer .. _firstLayer+NumLayers)</c>) plus the final norm + LM head over a hidden
    /// state handed off from the previous stage, skipping the token-embedding gather. The mirror of
    /// <see cref="DownloadHiddenState"/>: the previous stage produced <paramref name="hiddenRows"/> via
    /// that method, this stage consumes them. Positions are absolute (same as a normal forward), so RoPE
    /// and sliding-window masks are correct for the stage's layers. Causal path only.
    /// </summary>
    /// <param name="hiddenRows">Row-major <c>[seqLen, hiddenSize]</c> FP32 hidden state from the previous stage.</param>
    /// <param name="positions">Absolute position of each token (length = seqLen).</param>
    /// <param name="kvCache">This stage's KV cache (sized to its layer window), or null for a cacheless prefill.</param>
    /// <returns>Logits for the last position — identical shape/semantics to <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>.</returns>
    internal ITensor ForwardFromHidden(ReadOnlySpan<float> hiddenRows, ReadOnlySpan<int> positions, IKvCache? kvCache)
        => ForwardFromHidden(hiddenRows, positions, kvCache, adapter: null);

    /// <summary>
    /// <see cref="ForwardFromHidden(ReadOnlySpan{float}, ReadOnlySpan{int}, IKvCache?)"/> with a LoRA adapter whose layer indices are local to this stage
    /// (a <see cref="LayerWindowLoraAdapter"/> over the stage's layers, #2143): the stage's layers apply the adapter exactly as a whole-model forward does.
    /// </summary>
    internal ITensor ForwardFromHidden(ReadOnlySpan<float> hiddenRows, ReadOnlySpan<int> positions, IKvCache? kvCache, ILoraAdapter? adapter)
    {
        if (_diffusionMaskMode != AttentionMaskMode.Causal)
            throw new NotSupportedException("ForwardFromHidden supports only the causal path.");
        int seqLen = positions.Length;
        if (seqLen == 0) throw new ArgumentException("positions must be non-empty.", nameof(positions));
        long expected = (long)seqLen * Config.HiddenSize;
        if (hiddenRows.Length != expected)
            throw new ArgumentException(
                $"hiddenRows must be seqLen × hiddenSize = {expected} floats; got {hiddenRows.Length}.", nameof(hiddenRows));

        // Forward gathers embeddings from tokenIds unless _seedHiddenRows is set; the IDs are then unused
        // (validation only — zeros are valid), so pass a zero token per position.
        _seedHiddenRows = hiddenRows.ToArray();
        try
        {
            int[] dummyTokens = new int[seqLen]; // all zeros; embedding gather is skipped
            return adapter is null
                ? Forward(dummyTokens, positions, deviceId: 0, kvCache)
                : Forward(dummyTokens, positions, deviceId: 0, kvCache, adapter);
        }
        finally
        {
            _seedHiddenRows = null;
        }
    }

    /// <summary>
    /// Uploads host hidden rows into the current device-local HiddenState slot (the inverse of
    /// <see cref="DownloadHiddenState"/>): host → host-visible staging → device-local HiddenState via a
    /// synchronous <c>vkCmdCopyBuffer</c>. Used by the resume-from-hidden seed in <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>.
    /// </summary>
    private void UploadHiddenStateRows(ReadOnlySpan<float> rows, int seqLen)
    {
        int hiddenSize = Config.HiddenSize;
        int count = seqLen * hiddenSize;
        long bytes = (long)count * sizeof(float);
        if (_seedStaging is null || _seedStaging.Size < bytes)
        {
            _seedStaging?.Dispose();
        _embedReadback?.Dispose();
    _seedStaging = _device.Allocate(bytes); // host-visible, host-coherent
        }
        _device.Upload(rows[..count], _seedStaging);                 // host → staging (mapped write)
        _device.CopyBufferRangeSynchronous(_seedStaging, _state.HiddenState,
            srcOffset: 0, dstOffset: 0, size: (ulong)bytes);          // staging → device-local HiddenState
    }

    /// <summary>
    /// Host-side Gemma 2/3 final-logit soft-cap: <c>z' = cap * tanh(z / cap)</c>
    /// in-place. Uses <see cref="TensorPrimitives.Tanh"/> for the SIMD path.
    /// No-op when <see cref="ModelConfig.FinalLogitSoftcap"/> is null or
    /// non-positive. Mirrors <c>TransformerModel.ApplyFinalLogitSoftcap</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ApplyFinalLogitSoftcapHost(Span<float> logits)
    {
        // Granite logit scale: logits are DIVIDED by logits_scaling (applied before any soft-cap; Granite has none).
        if (_logitScale != 1.0f)
            TensorPrimitives.Multiply(logits, 1.0f / _logitScale, logits);
        // Muse Glimmer: logit_scale MULTIPLIES, before the soft-cap (llama.cpp: output * logit_scale, then cap * tanh(x / cap)).
        if (_logitMultiplier != 1.0f)
            TensorPrimitives.Multiply(logits, _logitMultiplier, logits);
        if (Config.FinalLogitSoftcap is not float cap || cap <= 0.0f) return;
        float inv = 1.0f / cap;
        TensorPrimitives.Multiply(logits, inv, logits);
        TensorPrimitives.Tanh(logits, logits);
        TensorPrimitives.Multiply(logits, cap, logits);
    }

    private void InvalidateKernelCaches()
    {
        ResidualModifier?.InvalidateDescriptorCache();
        _matmul.InvalidateDescriptorCache();
        _matmulQ8.InvalidateDescriptorCache();
        _matmulQ8Gemm.InvalidateDescriptorCache();
        _matmulQ8GemmCoopmat?.InvalidateDescriptorCache();
        _matmulQ5_0.InvalidateDescriptorCache();
        _matmulQ5_0Gemm.InvalidateDescriptorCache();
        _matmulQ4_0?.InvalidateDescriptorCache();
        _matmulQ4_0Gemm?.InvalidateDescriptorCache();
        _matmulQ4_0Mmvq?.InvalidateDescriptorCache();
        _matmulQ4_0GemmCoopmat?.InvalidateDescriptorCache();
        _matmulTern?.InvalidateDescriptorCache();
        _matmulNvfp4?.InvalidateDescriptorCache();
        _matmulNvfp4Coopmat?.InvalidateDescriptorCache();
        _moeIndexedNvfp4?.InvalidateDescriptorCache();
        _grpNvfp4?.InvalidateDescriptorCache();
        _matmulQ4_1?.InvalidateDescriptorCache();
        _matmulQ4_1Gemm?.InvalidateDescriptorCache();
        _matmulQ4_1Mmvq?.InvalidateDescriptorCache();
        _matmulQ4_1GemmCoopmat?.InvalidateDescriptorCache();
        _matmulQ4_1MmqCm1?.InvalidateDescriptorCache();
        _matmulQ4_1Mmq?.InvalidateDescriptorCache();
        _matmulQ4_0MmqCm1?.InvalidateDescriptorCache();
        _matmulQ4KMmqCm1?.InvalidateDescriptorCache();
        _matmulQ4_0Mmq?.InvalidateDescriptorCache();
        _matmulQ2K.InvalidateDescriptorCache();
        _matmulQ2KGemm.InvalidateDescriptorCache();
        _matmulQ3K.InvalidateDescriptorCache();
        _matmulQ3KGemm.InvalidateDescriptorCache();
        _matmulQ4K.InvalidateDescriptorCache();
        _matmulQ4KGemm.InvalidateDescriptorCache();
        _matmulQ5K.InvalidateDescriptorCache();
        _matmulQ5KGemm.InvalidateDescriptorCache();
        _matmulQ6K.InvalidateDescriptorCache();
        _matmulQ6KGemm.InvalidateDescriptorCache();
        _matmulIq4Nl.InvalidateDescriptorCache();
        _matmulIq4NlGemm.InvalidateDescriptorCache();
        _matmulIq4Xs.InvalidateDescriptorCache();
        _matmulIq4XsGemm.InvalidateDescriptorCache();
        _matmulIq2Xxs.InvalidateDescriptorCache();
        _matmulIq2XxsGemm.InvalidateDescriptorCache();
        _matmulIq2Xs.InvalidateDescriptorCache();
        _matmulIq2XsGemm.InvalidateDescriptorCache();
        _matmulIq2S.InvalidateDescriptorCache();
        _matmulIq2SGemm.InvalidateDescriptorCache();
        _matmulIq3Xxs.InvalidateDescriptorCache();
        _matmulIq3XxsGemm.InvalidateDescriptorCache();
        _matmulIq3S.InvalidateDescriptorCache();
        _matmulIq3SGemm.InvalidateDescriptorCache();
        _matmulIq1S.InvalidateDescriptorCache();
        _matmulIq1SGemm.InvalidateDescriptorCache();
        _matmulI2S.InvalidateDescriptorCache();
        _matmulI2SGemm.InvalidateDescriptorCache();
        _matmulPQ2_0.InvalidateDescriptorCache();
        _matmulPQ2_0Gemm.InvalidateDescriptorCache();
        _matmulPTQ1_0.InvalidateDescriptorCache();
        _matmulPTQ1_0Gemm.InvalidateDescriptorCache();
        _matmulF16.InvalidateDescriptorCache();
        _matmulF16Gemm.InvalidateDescriptorCache();
        _matmulF16GemmCoopmat?.InvalidateDescriptorCache();
        _iqF16Prefill?.InvalidateDescriptorCache();
        _matmulBf16.InvalidateDescriptorCache();
        _matmulBf16Gemm.InvalidateDescriptorCache();
        _rmsnormMatmulQ8Fused?.InvalidateDescriptorCache();
        _rmsnormQuantQ8Fused?.InvalidateDescriptorCache();
        _swigluQuantQ8Fused?.InvalidateDescriptorCache();
        _quantizeQ8_1?.InvalidateDescriptorCache();
        _matmulQ8Mmvq?.InvalidateDescriptorCache();
        _matmulQ8MmvqResidual?.InvalidateDescriptorCache();
        _matmulQ8MmvqDual?.InvalidateDescriptorCache();
        _matmulQ4KMmvq?.InvalidateDescriptorCache();
        _matmulQ6KMmvq?.InvalidateDescriptorCache();
        _matmulQ5KMmvq?.InvalidateDescriptorCache();
        _matmulQ2KMmvq?.InvalidateDescriptorCache();
        _matmulQ3KMmvq?.InvalidateDescriptorCache();
        _matmulIq4NlMmvq?.InvalidateDescriptorCache();
        _matmulIq4XsMmvq?.InvalidateDescriptorCache();
        _matmulIq2XxsMmvq?.InvalidateDescriptorCache();
        _matmulIq2XsMmvq?.InvalidateDescriptorCache();
        _matmulIq2SMmvq?.InvalidateDescriptorCache();
        _matmulIq3XxsMmvq?.InvalidateDescriptorCache();
        _matmulIq3SMmvq?.InvalidateDescriptorCache();
        _matmulIq1SMmvq?.InvalidateDescriptorCache();
        _gptOss?.InvalidateDescriptorCaches();
        _quantizeQ8_1Rows?.InvalidateDescriptorCache();
        _matmulQ8Mmq?.InvalidateDescriptorCache();
        _matmulQ8MmqResidual?.InvalidateDescriptorCache();
        _matmulQ4KMmq?.InvalidateDescriptorCache();
        _matmulQ4KGemmCoopmat?.InvalidateDescriptorCache();
        _matmulQ6KGemmCoopmat?.InvalidateDescriptorCache();
        _matmulQ2KGemmCoopmat?.InvalidateDescriptorCache();
        _matmulQ5KGemmCoopmat?.InvalidateDescriptorCache();
        _matmulQ5_0GemmCoopmat?.InvalidateDescriptorCache();
        _matmulQ5_1Gemv?.InvalidateDescriptorCache();
        _matmulQ5_1GemmF32?.InvalidateDescriptorCache();
        _matmulQ5_1Mmvq?.InvalidateDescriptorCache(); _matmulQ5_1MmqCm1?.InvalidateDescriptorCache(); _matmulQ5_1Mmq?.InvalidateDescriptorCache(); _matmulQ5_1GemmCoopmat?.InvalidateDescriptorCache();
        _matmulQ3KGemmCoopmat?.InvalidateDescriptorCache();
        _matmulIq4XsGemmCoopmat?.InvalidateDescriptorCache();
        _matmulIq1SCoopmat?.InvalidateDescriptorCache();
        _matmulIq2XsCoopmat?.InvalidateDescriptorCache();
        _matmulIq2SCoopmat?.InvalidateDescriptorCache();
        _matmulIq3XxsCoopmat?.InvalidateDescriptorCache();
        _matmulIq3SCoopmat?.InvalidateDescriptorCache();
        _matmulQ6KMmq?.InvalidateDescriptorCache();
        _smallRowQ6K?.InvalidateDescriptorCache();
        _smallRowQ6KR2?.InvalidateDescriptorCache();
        _smallRowF32?.InvalidateDescriptorCache();
        _smallRowQ8?.InvalidateDescriptorCache();
        _smallRowQ8Wide?.InvalidateDescriptorCache(); _smallRowQ4_0?.InvalidateDescriptorCache(); _smallRowQ5_0?.InvalidateDescriptorCache();
        _smallRowAttn?.InvalidateDescriptorCache();
        _smallRowAttnKvF16?.InvalidateDescriptorCache();
        _splitKvAttentionKvF16?.InvalidateDescriptorCache();
        _sinkFlash?.InvalidateDescriptorCache();
        _sinkFlashKvF16?.InvalidateDescriptorCache();
        _kvF16Writer?.InvalidateDescriptorCache();
        _kvQ8Set.Invalidate();
        _kvQ4Set.Invalidate();
        _kvQ8Q4Set.Invalidate();
        _kvQ4Q8Set.Invalidate();
        _kvTqSet.Invalidate();
        _rowPow2Downscale?.InvalidateDescriptorCache();
        _moeScatterResidual?.InvalidateDescriptorCache();
        _rowScaleMul?.InvalidateDescriptorCache();
        _matmulQ5KMmq?.InvalidateDescriptorCache();
        _matmulIq4XsMmq?.InvalidateDescriptorCache();
        _matmulIq4NlMmq?.InvalidateDescriptorCache();
        _matmulQ2KMmq?.InvalidateDescriptorCache();
        _matmulQ3KMmq?.InvalidateDescriptorCache();
        _matmulIq2XxsMmq?.InvalidateDescriptorCache();
        _rmsnorm.InvalidateDescriptorCache();
        _rope.InvalidateDescriptorCache();
        _ropeInvFreq?.InvalidateDescriptorCache();
        _ropeKvWrite?.InvalidateDescriptorCache();
        _attention.InvalidateDescriptorCache();
        _attentionQPos?.InvalidateDescriptorCache();
        _attentionQPosTiled?.InvalidateDescriptorCache();
        _attentionKvF16?.InvalidateDescriptorCache();
        _ropeKvWriteKvF16?.InvalidateDescriptorCache();
        _flashAttentionKvF16?.InvalidateDescriptorCache();
        _flashAttentionCoopmatKvF16?.InvalidateDescriptorCache();
        _prefillGqaFlashKvF16?.InvalidateDescriptorCache();
        _attentionQPosKvF16?.InvalidateDescriptorCache();
        _attentionQPosTiledKvF16?.InvalidateDescriptorCache();
        _flashAttention?.InvalidateDescriptorCache();
        _flashAttentionCoopmat?.InvalidateDescriptorCache();
        _splitKvAttention?.InvalidateDescriptorCache();
        _swiglu.InvalidateDescriptorCache();
        _geglu?.InvalidateDescriptorCache();
        _g4PleCombine?.InvalidateDescriptorCache();
        _relu2glu?.InvalidateDescriptorCache();
        _embedScale?.InvalidateDescriptorCache();
        _attnGateMul?.InvalidateDescriptorCache();
        _imgInject?.InvalidateDescriptorCache();
        _embedGatherQ8?.InvalidateDescriptorCache();
        _add.InvalidateDescriptorCache();
        _biasAdd.InvalidateDescriptorCache();
        _mlaAttention?.InvalidateDescriptorCache();
        _mlaRope?.InvalidateDescriptorCache();
        _mlaKvSplit?.InvalidateDescriptorCache();
        _mlaKvPrep?.InvalidateDescriptorCache();
        _mlaHeadGemm?.InvalidateDescriptorCache();
        _mlaAbsAttn?.InvalidateDescriptorCache();
        _mlaLoraHead?.InvalidateDescriptorCache();
        _mlaLoraHeadBo?.InvalidateDescriptorCache();
        _mlaLoraHeadBx?.InvalidateDescriptorCache();
        _moeTopkSoftmax?.InvalidateDescriptorCache();
        _moeTopkSigmoid?.InvalidateDescriptorCache();
        _moeIndexedMatmul?.InvalidateDescriptorCache();
        _moeIndexedMatmulF16?.InvalidateDescriptorCache();
        _moeIndexedMatmulQ4_0?.InvalidateDescriptorCache();
        _moeIndexedMatmulQ4_1?.InvalidateDescriptorCache();
        _moeIndexedMatmulQ8?.InvalidateDescriptorCache();
        _moeIndexedMatmulQ4K?.InvalidateDescriptorCache();
        _moeIndexedMatmulQ5K?.InvalidateDescriptorCache();
        _moeIndexedMatmulQ6K?.InvalidateDescriptorCache();
        _moeIndexedMatmulQ5_1?.InvalidateDescriptorCache();
        _moeIndexedMatmulQ4KMmvq?.InvalidateDescriptorCache();
        _moeIndexedMatmulQ5_1Mmvq?.InvalidateDescriptorCache();
        _moeIndexedMatmulQ8Mmvq?.InvalidateDescriptorCache();
        _moeIndexedMatmulTiled?.InvalidateDescriptorCache();
        _moeExpertOffsets?.InvalidateDescriptorCache();
        _moeExpandGroupByExpert?.InvalidateDescriptorCache();
        _moeGroupedMatmulF16Coopmat?.InvalidateDescriptorCache();
        _moeUngroupScatter?.InvalidateDescriptorCache();
        _grpQ4K?.InvalidateDescriptorCache();
        _grpQ5K?.InvalidateDescriptorCache();
        _grpQ6K?.InvalidateDescriptorCache();
        _grpQ8_0?.InvalidateDescriptorCache();
        _grpMxfp4?.InvalidateDescriptorCache();
        _gmMmvqQ4K?.InvalidateDescriptorCache();
        _gmMmvqQ5K?.InvalidateDescriptorCache();
        _gmMmvqQ6K?.InvalidateDescriptorCache();
        _gmMmvqQ8_0?.InvalidateDescriptorCache();
        _gmMmvqMxfp4?.InvalidateDescriptorCache();
        _gmMmvqQ4KMr?.InvalidateDescriptorCache();
        foreach (var iqk in _gmMmvqIq.Values) iqk.InvalidateDescriptorCache();
        foreach (var iqg in _grpIq.Values) iqg.InvalidateDescriptorCache();
        _attnCompact?.InvalidateDescriptorCache();
        _gmSwiGluQuant?.InvalidateDescriptorCache();
        _gemma4GroupedQ4K?.InvalidateDescriptorCache();
        _gemma4GroupedQ5_1?.InvalidateDescriptorCache();
        _gemma4GroupedQ8_0?.InvalidateDescriptorCache();
        _gemma4MoeBuildTileList?.InvalidateDescriptorCache();
        _grpTileList?.InvalidateDescriptorCache();   // generic grouped-MoE tile builder (#789): the one kernel field this method missed
        _grpQ4_1V2?.InvalidateDescriptorCache();
        _moeWeightedScatter?.InvalidateDescriptorCache();
        _moeBroadcast?.InvalidateDescriptorCache();
        _moeIndexedLoraDelta?.InvalidateDescriptorCache();
        _moeSigmoidGatedAdd?.InvalidateDescriptorCache();
        _loraDeltaGemvFused?.InvalidateDescriptorCache();
        InvalidateLoraW16Caches();
    }

    /// <summary>
    /// Dispatches a matmul for a single linear projection: chooses
    /// <see cref="MatMulQ8_0Kernel"/> (decode-path GEMV) when the device-side
    /// weight is Q8_0 and <paramref name="seqLen"/>==1, the batched
    /// <see cref="MatMulQ8_0GemmKernel"/> when Q8_0 and <paramref name="seqLen"/>&gt;1,
    /// and <see cref="MatMulF32Kernel"/> for every non-Q8_0 weight.
    /// </summary>
    /// <remarks>
    /// All Q8_0 kernels require <paramref name="inputDim"/> to be a multiple
    /// of 32 (the Q8_0 group size). Llama-family projections satisfy this by
    /// construction; the Q8_0 kernels still validate at dispatch so a
    /// surprise non-aligned model fails loud.
    /// </remarks>
    /// <summary>
    /// Attempts to dispatch a fused (rmsnorm → Q8_0 matmul) pair as a single
    /// dispatch with one barrier instead of two. Returns false when the fast
    /// path is unavailable (no fused SPV, non-Q8_0 weight, prefill, or hidden
    /// size beyond the shader's on-chip cap) — the caller must record the
    /// standalone (rmsnorm + matmul) pair as a fallback.
    /// </summary>
    /// <remarks>
    /// On success the fused dispatch:
    ///   1. Computes rmsnorm of <paramref name="hidden"/> with
    ///      <paramref name="normWeight"/>, writing the normalised values to
    ///      <paramref name="normOutput"/> (so downstream non-fused matmuls
    ///      like K, V, Up still see the normalised hidden state).
    ///   2. Computes <c>matmulOutput[m] = sum_k weight[m,k] * normalised[k]</c>
    ///      using on-chip shared memory for the dot product.
    /// Caller is responsible for the post-dispatch barrier — same shape as a
    /// standalone matmul.
    /// </remarks>
    private bool TryRecordFusedRmsNormMatmul(
        nint cmdBuf,
        VulkanDevice.Buffer hidden, VulkanDevice.Buffer normWeight,
        VulkanDevice.Buffer weights, QuantType weightQt,
        VulkanDevice.Buffer normOutput, VulkanDevice.Buffer matmulOutput,
        int outputDim, int inputDim, int seqLen, float eps)
    {
        if (_rmsnormMatmulQ8Fused is null) return false;
        // When the dp4a MMVQ decode path is wired, prefer it over the fused
        // rmsnorm+Q8_0 GEMV: MMVQ's integer-dot inner loop is the optimized
        // decode path we want on the hot projections (issue #46). Returning
        // false here routes the (separate rmsnorm + RecordMatmul) pair, and
        // RecordMatmul picks MMVQ for the Q8_0 GEMV. The fused F32-in GEMV only
        // ever fires for models below its 1024-hidden cap; deferring keeps the
        // decode quant path consistent across all Q8_0 projections.
        if (seqLen == 1 && weightQt == QuantType.Q8_0
            && _matmulQ8Mmvq is not null && _quantizeQ8_1 is not null)
            return false;
        // Opt-out switch — default is fused-on. On RDNA3.5 the fused path
        // wins by ~3-5% in median paired-run min latency and is more
        // resilient to dispatch-time contention. Set the env var to "1"
        // to bypass on hardware where fusion regresses (vendor A/B).
        if (Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DISABLE_FUSED_RMSNORM_MATMUL") == "1") return false;
        if (seqLen != 1) return false;
        if (weightQt != QuantType.Q8_0) return false;
        if (!RmsNormMatmulQ8_0FusedKernel.SupportsHiddenSize(inputDim)) return false;

        _rmsnormMatmulQ8Fused.Record(cmdBuf, hidden, normWeight, weights,
            normOutput, matmulOutput,
            m: outputDim, k: inputDim, eps: eps);
        return true;
    }

    /// <summary>
    /// Records the MLA (DeepSeek-V2/V3) attention block for one layer:
    /// rmsnorm → Q path (LoRA-factored or monolithic) → KV path (latent
    /// rmsnorm + kv_b expansion + per-head split) → decoupled-rope on
    /// Q_pe + shared K_pe → optional KV-cache write → per-head SDPA →
    /// o_proj. Writes the post-o_proj result into <c>_state.NormOutput</c>
    /// so the shared residual-add downstream sees the same contract as the
    /// GQA path.
    /// </summary>
    /// <remarks>
    /// All MLA projections are F32 (no Q8_0 path on MLA today; the loader
    /// upcasts F16/BF16 at load). The matmul router still uses
    /// <see cref="RecordMatmul"/> and lands on <c>matmul_f32</c> uniformly.
    /// </remarks>
    private void RecordMlaLayer(
        nint cmdBuf, int layer, VulkanWeights.MlaLayerBuffers mlaW,
        in VulkanWeights.LayerBuffers lw, int seqLen, float eps,
        ReadOnlySpan<int> positions, IKvCache? kvCache)
    {
        if (mlaW.Absorbed)
        {
            RecordMlaLayerAbsorbed(cmdBuf, layer, mlaW, lw, seqLen, eps, positions, kvCache);
            return;
        }

        int qkHeadDim = mlaW.QkHeadDim;
        int hidden = mlaW.HiddenSize;

        // Pre-attention RMSNorm: HiddenState → NormOutput.
        _rmsnorm.Record(cmdBuf, _state.HiddenState, lw.AttnNormWeight, _state.NormOutput,
            rowCount: seqLen, n: hidden, eps: eps);
        BarrierComputeToCompute(cmdBuf);

        // ── Q path ────────────────────────────────────────────────────
        // LoRA: NormOutput → MlaQLatent → (rmsnorm with QALayernormWeight)
        //       → MlaQLatentNorm → MlaQ.
        // Monolithic: NormOutput → MlaQ.
        if (mlaW.QLoraRank > 0)
        {
            _matmul.Record(cmdBuf, mlaW.QAProj!, _state.NormOutput, _state.MlaQLatent!,
                m: mlaW.QLoraRank, k: hidden, n: seqLen);
            BarrierComputeToCompute(cmdBuf);
            MaybeApplyLoraDelta(cmdBuf, layer, "q_a_proj", _state.NormOutput, _state.MlaQLatent!,
                seqLen, hidden, mlaW.QLoraRank);
            _rmsnorm.Record(cmdBuf, _state.MlaQLatent!, mlaW.QALayernormWeight!, _state.MlaQLatentNorm!,
                rowCount: seqLen, n: mlaW.QLoraRank, eps: eps);
            BarrierComputeToCompute(cmdBuf);
            _matmul.Record(cmdBuf, mlaW.QBProj!, _state.MlaQLatentNorm!, _state.MlaQ!,
                m: mlaW.QTotal, k: mlaW.QLoraRank, n: seqLen);
            BarrierComputeToCompute(cmdBuf);
            MaybeApplyLoraDelta(cmdBuf, layer, "q_b_proj", _state.MlaQLatentNorm!, _state.MlaQ!,
                seqLen, mlaW.QLoraRank, mlaW.QTotal);
        }
        else
        {
            _matmul.Record(cmdBuf, mlaW.QProj!, _state.NormOutput, _state.MlaQ!,
                m: mlaW.QTotal, k: hidden, n: seqLen);
            BarrierComputeToCompute(cmdBuf);
            MaybeApplyLoraDelta(cmdBuf, layer, "q_proj", _state.NormOutput, _state.MlaQ!,
                seqLen, hidden, mlaW.QTotal);
        }

        // ── KV path (latent + rope-K split) ──────────────────────────
        // Two parallel matmuls off the same NormOutput: first kvLoraRank
        // rows of kv_a_proj_with_mqa → MlaKvLatent (independent), last
        // qkRopeHeadDim rows → MlaKPe (independent — also independent from
        // the Q matmul above). All three writes complete before the
        // single barrier below.
        _matmul.Record(cmdBuf, mlaW.KvALatentProj!, _state.NormOutput, _state.MlaKvLatent!,
            m: mlaW.KvLoraRank, k: hidden, n: seqLen);
        _matmul.Record(cmdBuf, mlaW.KvAKPeProj!, _state.NormOutput, _state.MlaKPe!,
            m: mlaW.QkRopeHeadDim, k: hidden, n: seqLen);
        BarrierComputeToCompute(cmdBuf);
        ApplyMlaKvASplitLora(cmdBuf, layer, mlaW, seqLen);

        // RMSNorm the latent slice (rope-K is left untouched).
        _rmsnorm.Record(cmdBuf, _state.MlaKvLatent!, mlaW.KvALayernormWeight, _state.MlaKvLatentNorm!,
            rowCount: seqLen, n: mlaW.KvLoraRank, eps: eps);
        BarrierComputeToCompute(cmdBuf);

        // kv_b expansion: latent_norm → MlaKvBExpanded
        // Then split per-head into MlaKNope and MlaV.
        _matmul.Record(cmdBuf, mlaW.KvBProj!, _state.MlaKvLatentNorm!, _state.MlaKvBExpanded!,
            m: mlaW.KvBOutputDim, k: mlaW.KvLoraRank, n: seqLen);
        BarrierComputeToCompute(cmdBuf);
        MaybeApplyLoraDelta(cmdBuf, layer, "kv_b_proj", _state.MlaKvLatentNorm!, _state.MlaKvBExpanded!,
            seqLen, mlaW.KvLoraRank, mlaW.KvBOutputDim);

        _mlaKvSplit!.Record(cmdBuf, _state.MlaKvBExpanded!, _state.MlaKNope!, _state.MlaV!,
            seqLen: seqLen, numHeads: mlaW.NumHeads,
            qkNopeHeadDim: mlaW.QkNopeHeadDim, vHeadDim: mlaW.VHeadDim);
        BarrierComputeToCompute(cmdBuf);
        DpStamp(cmdBuf, DpCatMlaProj);

        // ── Decoupled RoPE on Q_pe (per head) and shared K_pe ────────
        _mlaRope!.Record(cmdBuf, _state.MlaQ!, _state.MlaKPe!, _state.PositionsBuffer,
            seqLen: seqLen, numHeads: mlaW.NumHeads,
            qkNopeHeadDim: mlaW.QkNopeHeadDim, qkRopeHeadDim: mlaW.QkRopeHeadDim,
            theta: _mlaRopeTheta);
        BarrierComputeToCompute(cmdBuf);

        // ── KV-cache update + attention ──────────────────────────────
        VulkanDevice.Buffer kNopeSrc, vSrc, kPeSrc;
        int seqKv;
        int positionOffset;
        if (kvCache is MlaVulkanKvCache mlaCache)
        {
            // Cache the new K_nope / V / K_pe rows; attention then reads
            // the full cached window.
            mlaCache.RecordUpdate(cmdBuf, _state.MlaKNope!, _state.MlaV!, _state.MlaKPe!,
                positions, seqLen, layer);
            BarrierTransferToCompute(cmdBuf);
            kNopeSrc = mlaCache.GetKNopeBuffer(layer);
            vSrc = mlaCache.GetVBuffer(layer);
            kPeSrc = mlaCache.GetKPeBuffer(layer);
            seqKv = mlaCache.CurrentLength;
            positionOffset = positions[0];
        }
        else
        {
            kNopeSrc = _state.MlaKNope!;
            vSrc = _state.MlaV!;
            kPeSrc = _state.MlaKPe!;
            seqKv = seqLen;
            positionOffset = 0;
        }

        _mlaAttention!.Record(cmdBuf, _state.MlaQ!, kNopeSrc, vSrc, kPeSrc, _state.MlaAttnOutput!,
            seqQ: seqLen, seqKv: seqKv, numHeads: mlaW.NumHeads,
            qkNopeHeadDim: mlaW.QkNopeHeadDim, qkRopeHeadDim: mlaW.QkRopeHeadDim,
            vHeadDim: mlaW.VHeadDim,
            positionOffset: positionOffset, scale: _mlaScale);
        BarrierComputeToCompute(cmdBuf);
        DpStamp(cmdBuf, DpCatMlaAttn);

        // ── o_proj → NormOutput (mirrors GQA contract for residual add) ─
        RecordMatmul(cmdBuf, lw.O, lw.ODeviceQuantType, _state.MlaAttnOutput!, _state.NormOutput,
            lw.OOutputDim, lw.OInputDim, seqLen);
        BarrierComputeToCompute(cmdBuf);
        if (lw.OBias is not null)
        {
            _biasAdd.Record(cmdBuf, _state.NormOutput, lw.OBias, seqLen, lw.OOutputDim);
            BarrierComputeToCompute(cmdBuf);
        }
        MaybeApplyLoraDelta(cmdBuf, layer, "o_proj", _state.MlaAttnOutput!, _state.NormOutput,
            seqLen, lw.OInputDim, lw.OOutputDim);
        DpStamp(cmdBuf, DpCatMlaO);
    }

    /// <summary>
    /// Absorbed MLA attention block (#913). The cache holds the compressed latent row <c>[c_kv | k_pe]</c> (576 floats) per
    /// token; the query is multiplied by the per-head <c>W_UK</c> (<c>attn_k_b</c>) so scores and the value mix run in the
    /// latent space, and <c>W_UV</c> (<c>attn_v_b</c>) is applied once to the mixed latent. All projections keep their
    /// packed GGUF quantization and go through the ordinary <see cref="RecordMatmul"/> router (MMVQ at one row, coopmat /
    /// MMQ for prefill chunks). Output contract identical to the expanded path: post-o_proj result in NormOutput.
    /// </summary>
    private void RecordMlaLayerAbsorbed(
        nint cmdBuf, int layer, VulkanWeights.MlaLayerBuffers mlaW,
        in VulkanWeights.LayerBuffers lw, int seqLen, float eps,
        ReadOnlySpan<int> positions, IKvCache? kvCache)
    {
        int hidden = mlaW.HiddenSize;
        int numHeads = mlaW.NumHeads;
        int kvLora = mlaW.KvLoraRank;
        int rope = mlaW.QkRopeHeadDim;
        int cDim = kvLora + rope;
        int qkHead = mlaW.QkHeadDim;

        _rmsnorm.Record(cmdBuf, _state.HiddenState, lw.AttnNormWeight, _state.NormOutput,
            rowCount: seqLen, n: hidden, eps: eps);
        BarrierComputeToCompute(cmdBuf);

        // Q path (packed q_a / q_b through the dense router)
        if (mlaW.QLoraRank > 0)
        {
            RecordMatmul(cmdBuf, mlaW.QAProj!, mlaW.QAQt, _state.NormOutput, _state.MlaQLatent!,
                mlaW.QLoraRank, hidden, seqLen);
            BarrierComputeToCompute(cmdBuf);
            MaybeApplyLoraDelta(cmdBuf, layer, "q_a_proj", _state.NormOutput, _state.MlaQLatent!,
                seqLen, hidden, mlaW.QLoraRank);
            _rmsnorm.Record(cmdBuf, _state.MlaQLatent!, mlaW.QALayernormWeight!, _state.MlaQLatentNorm!,
                rowCount: seqLen, n: mlaW.QLoraRank, eps: eps);
            BarrierComputeToCompute(cmdBuf);
            RecordMatmul(cmdBuf, mlaW.QBProj!, mlaW.QBQt, _state.MlaQLatentNorm!, _state.MlaQ!,
                mlaW.QTotal, mlaW.QLoraRank, seqLen);
            BarrierComputeToCompute(cmdBuf);
            MaybeApplyLoraDelta(cmdBuf, layer, "q_b_proj", _state.MlaQLatentNorm!, _state.MlaQ!,
                seqLen, mlaW.QLoraRank, mlaW.QTotal);
        }
        else
        {
            RecordMatmul(cmdBuf, mlaW.QProj!, mlaW.QQt, _state.NormOutput, _state.MlaQ!,
                mlaW.QTotal, hidden, seqLen);
            BarrierComputeToCompute(cmdBuf);
            MaybeApplyLoraDelta(cmdBuf, layer, "q_proj", _state.NormOutput, _state.MlaQ!,
                seqLen, hidden, mlaW.QTotal);
        }

        // fused kv_a_mqa (latent + rope-K rows in one matmul)
        RecordMatmul(cmdBuf, mlaW.KvAFull!, mlaW.KvAFullQt, _state.NormOutput, _state.MlaKvA!,
            cDim, hidden, seqLen);
        BarrierComputeToCompute(cmdBuf);
        // kv_a_proj_with_mqa delta over the full fused [kvLora + rope] row (#2158); the latent norm / rope below read the adapted rows.
        if (MlaLoraMutant != MlaLoraMutantKind.SkipKvA)
        {
            // The generic delta kernel has no scale input, so the ScaleX2 mutant doubles the delta by applying it twice.
            for (int rep = MlaLoraMutant == MlaLoraMutantKind.ScaleX2 ? 2 : 1; rep > 0; rep--)
                MaybeApplyLoraDelta(cmdBuf, MlaLoraMutant == MlaLoraMutantKind.WrongLayer ? layer ^ 1 : layer, "kv_a_proj_with_mqa", _state.NormOutput, _state.MlaKvA!,
                    seqLen, hidden, cDim);
        }
        DpStamp(cmdBuf, DpCatMlaProj);

        // latent cache row: rmsnorm(c_kv) | rope(k_pe), written in place
        VulkanDevice.Buffer cBuf;
        int rowOffset, seqKv, positionOffset;
        if (kvCache is MlaVulkanKvCache mlaCache)
        {
            if (!mlaCache.IsLatent)
                throw new InvalidOperationException(
                    "The absorbed MLA path needs a latent MlaVulkanKvCache (use the model's CreateMlaKvCache / VulkanModelLoader factory); "
                    + "got an expanded one.");
            rowOffset = mlaCache.NoteLatentWrite(positions, seqLen);
            cBuf = mlaCache.GetLatentBuffer(layer);
            seqKv = mlaCache.CurrentLength;
            positionOffset = positions[0];
        }
        else
        {
            cBuf = _state.MlaCKvScratch!;
            rowOffset = 0;
            seqKv = seqLen;
            positionOffset = 0;
        }
        _mlaKvPrep!.Record(cmdBuf, _state.MlaKvA!, mlaW.KvALayernormWeight, _state.PositionsBuffer, cBuf,
            seqLen, rowOffset, kvLora, rope, eps, _mlaRopeTheta);

        // query absorption: q_abs[t,h,0..kvLora) = W_UK_h . q_nope[t,h], q_abs[..kvLora..) = rope(q_pe)
        _mlaHeadGemm!.Record(cmdBuf, mlaW.KBProj!, _state.MlaQ!, _state.MlaQAbs!, _state.PositionsBuffer,
            m: kvLora, k: mlaW.QkNopeHeadDim, numHeads: numHeads, seqLen: seqLen,
            xTokStride: numHeads * qkHead, xHeadStride: qkHead,
            outTokStride: numHeads * cDim, outHeadStride: cDim,
            ropeDim: rope, ropeSrcOff: mlaW.QkNopeHeadDim, ropeDstOff: kvLora, theta: _mlaRopeTheta);
        BarrierComputeToCompute(cmdBuf);
        ApplyAbsorbedKvBLoraQ(cmdBuf, layer, mlaW, seqLen);
        DpStamp(cmdBuf, DpCatMlaPrep);

        // attention over the latent cache (split-KV for decode / tiny verify chunks)
        int numSplits = seqLen <= VulkanForwardState.MlaSplitMaxRows
            ? MlaAbsorbedAttentionKernel.ChooseSplits(seqKv, VulkanForwardState.MlaSplitMaxSplits)
            : 1;
        int splitRows = VulkanForwardState.MlaSplitMaxRows * numHeads;
        _mlaAbsAttn!.Record(cmdBuf, _state.MlaQAbs!, cBuf, _state.MlaLatOut!, _state.MlaSplitO!, _state.MlaSplitML!,
            seqLen, seqKv, numHeads, positionOffset, _mlaScale, numSplits, splitRows);
        if (numSplits > 1)
        {
            BarrierComputeToCompute(cmdBuf);
            _mlaAbsAttn.RecordMerge(cmdBuf, _state.MlaSplitO!, _state.MlaSplitML!, _state.MlaLatOut!,
                seqLen * numHeads, numSplits, splitRows);
        }
        BarrierComputeToCompute(cmdBuf);
        DpStamp(cmdBuf, DpCatMlaAttn);

        // value up-projection W_UV_h . latent_out[t,h] -> per-head v
        _mlaHeadGemm.Record(cmdBuf, mlaW.VBProj!, _state.MlaLatOut!, _state.MlaAttnOutput!, _state.PositionsBuffer,
            m: mlaW.VHeadDim, k: kvLora, numHeads: numHeads, seqLen: seqLen,
            xTokStride: numHeads * kvLora, xHeadStride: kvLora,
            outTokStride: numHeads * mlaW.VHeadDim, outHeadStride: mlaW.VHeadDim,
            ropeDim: 0, ropeSrcOff: 0, ropeDstOff: 0, theta: 0f);
        BarrierComputeToCompute(cmdBuf);
        ApplyAbsorbedKvBLoraV(cmdBuf, layer, mlaW, seqLen);
        DpStamp(cmdBuf, DpCatMlaVup);

        // o_proj -> NormOutput (same contract as the GQA path for the residual add)
        RecordMatmul(cmdBuf, lw.O, lw.ODeviceQuantType, _state.MlaAttnOutput!, _state.NormOutput,
            lw.OOutputDim, lw.OInputDim, seqLen);
        BarrierComputeToCompute(cmdBuf);
        if (lw.OBias is not null)
        {
            _biasAdd.Record(cmdBuf, _state.NormOutput, lw.OBias, seqLen, lw.OOutputDim);
            BarrierComputeToCompute(cmdBuf);
        }
        MaybeApplyLoraDelta(cmdBuf, layer, "o_proj", _state.MlaAttnOutput!, _state.NormOutput,
            seqLen, lw.OInputDim, lw.OOutputDim);
        DpStamp(cmdBuf, DpCatMlaO);
    }

    /// <summary>Test seam (#2158): a deliberately wrong MLA LoRA hook, so a test can prove it fails against a broken implementation. <c>None</c> in production.</summary>
    internal enum MlaLoraMutantKind { None, SkipKvA, SkipKvARope, SkipKvBQ, SkipKvBV, WrongLayer, ScaleX2 }

    /// <summary>The active <see cref="MlaLoraMutantKind"/>; never set outside tests.</summary>
    internal static MlaLoraMutantKind MlaLoraMutant;

    private static float MlaMutMul => MlaLoraMutant == MlaLoraMutantKind.ScaleX2 ? 2f : 1f;

    /// <summary>Test seam: stage-1 intermediate of the absorbed kv_b chains as BF16 (true) or F32 (false); null follows <c>DOTLLM_LORA_TMP</c> (BF16 by default, <c>f32</c> opts out; the shared strict parser).</summary>
    internal static bool? MlaLoraHeadTmpBf16Override;

    /// <summary>BF16 intermediate for the absorbed kv_b chains: wanted by the mode and supported (the BF16 shaders need <c>storageBuffer16BitAccess</c>), else F32.</summary>
    private bool MlaHeadTmpBf16 => _mlaLoraHeadBo is not null && _mlaLoraHeadBx is not null && (MlaLoraHeadTmpBf16Override ?? MlaTmpEnvBf16);

    // DOTLLM_LORA_TMP parsed once with the shared strict parser (an unknown value throws ArgumentException; checked at admission, so never mid-forward).
    private static bool? s_mlaTmpEnvBf16;
    private static bool MlaTmpEnvBf16 => s_mlaTmpEnvBf16 ??= VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP"));

    /// <summary>Test seam: forget the parsed <c>DOTLLM_LORA_TMP</c> so the next admission re-reads the environment.</summary>
    internal static void ResetMlaLoraTmpEnvCache() => s_mlaTmpEnvBf16 = null;

    private VulkanLoraAdapter.LayerBuffers? MlaLoraSite(int layer, string proj)
        => _currentLora?.Get(MlaLoraMutant == MlaLoraMutantKind.WrongLayer ? layer ^ 1 : layer, proj);

    /// <summary>
    /// kv_a_proj_with_mqa delta on the expanded MLA path (#2158). The base projection is split into a latent and a rope matmul with separate outputs, so the delta
    /// <c>tmp = B x</c> (rank-sized) is computed once and <c>A</c>'s row ranges [0, kvLora) and [kvLora, kvLora + rope) are accumulated into the two buffers.
    /// </summary>
    private void ApplyMlaKvASplitLora(nint cmdBuf, int layer, VulkanWeights.MlaLayerBuffers mlaW, int seqLen)
    {
        if (MlaLoraMutant == MlaLoraMutantKind.SkipKvA || MlaLoraSite(layer, "kv_a_proj_with_mqa") is not { } w) return;   // SkipKvARope drops only the rope half below
        int hidden = mlaW.HiddenSize, kvLora = mlaW.KvLoraRank, rope = mlaW.QkRopeHeadDim;
        if (w.InputDim != hidden || w.OutputDim != kvLora + rope)
            throw new InvalidOperationException($"LoRA kv_a_proj_with_mqa layer={layer} shape ({w.InputDim}x{w.OutputDim}) does not match the base projection ({hidden}x{kvLora + rope}).");
        var head = _mlaLoraHead ?? throw new InvalidOperationException("mla_lora_head_f32 kernel is not available.");
        var tmp = _state.LoraTmp ?? throw new InvalidOperationException("LoraTmp scratch is null — EnsureLoraScratch was not called before a LoRA-active Forward.");
        int r = w.Rank;
        float mul = MlaMutMul;
        head.Record(cmdBuf, w.B, _state.NormOutput, tmp, m: r, k: hidden, numHeads: 1, seqLen: seqLen,
            xTokStride: hidden, xHeadStride: 0, oTokStride: r, oHeadStride: 0, wBase: 0, wHeadStride: 0, wIStride: hidden, wJStride: 1, accumulate: false);
        BarrierComputeToCompute(cmdBuf);
        head.Record(cmdBuf, w.A, tmp, _state.MlaKvLatent!, m: kvLora, k: r, numHeads: 1, seqLen: seqLen,
            xTokStride: r, xHeadStride: 0, oTokStride: kvLora, oHeadStride: 0, wBase: 0, wHeadStride: 0, wIStride: r, wJStride: 1, accumulate: true, mul: mul);
        if (MlaLoraMutant != MlaLoraMutantKind.SkipKvARope)
            head.Record(cmdBuf, w.A, tmp, _state.MlaKPe!, m: rope, k: r, numHeads: 1, seqLen: seqLen,
                xTokStride: r, xHeadStride: 0, oTokStride: rope, oHeadStride: 0, wBase: (long)kvLora * r, wHeadStride: 0, wIStride: r, wJStride: 1, accumulate: true, mul: mul);
        BarrierComputeToCompute(cmdBuf);
    }

    // Absorbed-MLA kv_b_proj LoRA (#2158). kv_b (W, [H*(nope+v), kvLora], row block h = [UK_h (nope rows) | UV_h (v rows)]) is never materialised, and neither is its
    // delta dW = s * A * B (A [H*(nope+v), r], B [r, kvLora], s = alpha / rank folded into B at upload). The absorbed attention uses W only through
    //   q_abs[t,h] = UK_h^T q_nope[t,h]            (kvLora)   and   out[t,h] = UV_h (sum_j p_j c_j) = UV_h lat[t,h]   (v),
    // both linear in W, so dW enters exactly (no approximation) as two rank-r chains per head, A_h^nope / A_h^v being the head's row slices of A:
    //   q_abs[t,h] += B^T (A_h^nope)^T q_nope[t,h]        out[t,h] += A_h^v (B lat[t,h])
    // Each chain is one stage-1 GEMV into a [seqLen, H, r] scratch and one accumulating stage-2 GEMV; A and B are read in place through strides (transposed where needed).

    private void ApplyAbsorbedKvBLoraQ(nint cmdBuf, int layer, VulkanWeights.MlaLayerBuffers mlaW, int seqLen)
    {
        if (MlaLoraMutant == MlaLoraMutantKind.SkipKvBQ || MlaLoraSite(layer, "kv_b_proj") is not { } w) return;
        var (head1, head2, tmp) = AbsorbedKvBScratch(w, mlaW);
        int H = mlaW.NumHeads, nope = mlaW.QkNopeHeadDim, v = mlaW.VHeadDim, kvLora = mlaW.KvLoraRank, r = w.Rank;
        int cDim = kvLora + mlaW.QkRopeHeadDim, qkHead = mlaW.QkHeadDim;
        // u[t,h,r'] = sum_n A[h*(nope+v) + n, r'] * q_nope[t,h,n]
        head1.Record(cmdBuf, w.A, _state.MlaQ!, tmp, m: r, k: nope, numHeads: H, seqLen: seqLen,
            xTokStride: H * qkHead, xHeadStride: qkHead, oTokStride: H * r, oHeadStride: r,
            wBase: 0, wHeadStride: (nope + v) * r, wIStride: 1, wJStride: r, accumulate: false);
        BarrierComputeToCompute(cmdBuf);
        // q_abs[t,h,i<kvLora] += sum_r' B[r', i] * u[t,h,r']   (the rope slice [kvLora, cDim) is untouched)
        head2.Record(cmdBuf, w.B, tmp, _state.MlaQAbs!, m: kvLora, k: r, numHeads: H, seqLen: seqLen,
            xTokStride: H * r, xHeadStride: r, oTokStride: H * cDim, oHeadStride: cDim,
            wBase: 0, wHeadStride: 0, wIStride: 1, wJStride: kvLora, accumulate: true, mul: MlaMutMul);
        BarrierComputeToCompute(cmdBuf);
    }

    private void ApplyAbsorbedKvBLoraV(nint cmdBuf, int layer, VulkanWeights.MlaLayerBuffers mlaW, int seqLen)
    {
        if (MlaLoraMutant == MlaLoraMutantKind.SkipKvBV || MlaLoraSite(layer, "kv_b_proj") is not { } w) return;
        var (head1, head2, tmp) = AbsorbedKvBScratch(w, mlaW);
        int H = mlaW.NumHeads, nope = mlaW.QkNopeHeadDim, v = mlaW.VHeadDim, kvLora = mlaW.KvLoraRank, r = w.Rank;
        // w[t,h,r'] = sum_j B[r', j] * lat[t,h,j]
        head1.Record(cmdBuf, w.B, _state.MlaLatOut!, tmp, m: r, k: kvLora, numHeads: H, seqLen: seqLen,
            xTokStride: H * kvLora, xHeadStride: kvLora, oTokStride: H * r, oHeadStride: r,
            wBase: 0, wHeadStride: 0, wIStride: kvLora, wJStride: 1, accumulate: false);
        BarrierComputeToCompute(cmdBuf);
        // out[t,h,i<v] += sum_r' A[h*(nope+v) + nope + i, r'] * w[t,h,r']
        head2.Record(cmdBuf, w.A, tmp, _state.MlaAttnOutput!, m: v, k: r, numHeads: H, seqLen: seqLen,
            xTokStride: H * r, xHeadStride: r, oTokStride: H * v, oHeadStride: v,
            wBase: (long)nope * r, wHeadStride: (nope + v) * r, wIStride: r, wJStride: 1, accumulate: true, mul: MlaMutMul);
        BarrierComputeToCompute(cmdBuf);
    }

    private (MlaLoraHeadKernel Stage1, MlaLoraHeadKernel Stage2, VulkanDevice.Buffer Tmp) AbsorbedKvBScratch(VulkanLoraAdapter.LayerBuffers w, VulkanWeights.MlaLayerBuffers mlaW)
    {
        int kvOut = mlaW.NumHeads * (mlaW.QkNopeHeadDim + mlaW.VHeadDim);
        if (w.InputDim != mlaW.KvLoraRank || w.OutputDim != kvOut)
            throw new InvalidOperationException($"LoRA kv_b_proj shape ({w.InputDim}x{w.OutputDim}) does not match the base projection ({mlaW.KvLoraRank}x{kvOut}).");
        var f32 = _mlaLoraHead ?? throw new InvalidOperationException("mla_lora_head_f32 kernel is not available.");
        var tmp = _state.MlaLoraHeadTmp ?? throw new InvalidOperationException("MlaLoraHeadTmp scratch is null — EnsureMlaLoraHeadTmp was not called before a LoRA-active Forward.");
        return MlaHeadTmpBf16 ? (_mlaLoraHeadBo!, _mlaLoraHeadBx!, tmp) : (f32, f32, tmp);
    }

    // ─────────────────────────────────────────────────────────────────────
    // DIAGNOSTIC HARNESS (bug-#2 bisection). Run ONE Gemma-4 layer on the GPU
    // against a host-supplied residual stream so a working CPU forward can swap
    // individual layers to Vulkan one at a time and re-test ("still Paris?").
    // NOT a production path (one submit per call). RecordGemma4LayerBody mirrors
    // the Forward loop's gemma4 path verbatim so the swap is numerically faithful.
    // ─────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Diagnostic: compute one Gemma-4 layer on the GPU given a host residual
    /// stream <paramref name="hidden"/> (<c>[seqLen × hiddenSize]</c>, row-major
    /// F32 — the same layout as the CPU forward), overwriting it in place with
    /// the post-layer residual stream. Cacheless / AR. For the hybrid CPU↔Vulkan
    /// bisection harness only; do not use on the hot path.
    /// </summary>
    public unsafe void RunGemma4LayerOnHost(Span<float> hidden, int layer, int seqLen, ReadOnlySpan<int> positions)
    {
        int hiddenSize = Config.HiddenSize;
        float eps = Config.NormEpsilon;
        if (hidden.Length != (long)seqLen * hiddenSize)
            throw new ArgumentException(
                $"hidden length {hidden.Length} != seqLen*hidden {(long)seqLen * hiddenSize}.", nameof(hidden));
        if ((uint)layer >= (uint)Config.NumLayers) throw new ArgumentOutOfRangeException(nameof(layer));
        if (_weights.Layers[layer].Gemma4 is null)
            throw new InvalidOperationException($"Layer {layer} is not a Gemma-4 layer.");

        bool resized = _state.EnsureCapacity(seqLen);
        if (resized) InvalidateKernelCaches();
        UploadPositions(positions);

        // HiddenState is device-local (not host-mappable on this UMA path), so
        // bridge host↔device through a host-visible staging buffer + synchronous
        // copy. The buffer is tiny (seqLen*hidden*4) and diagnostic-only.
        long bytes = (long)hidden.Length * sizeof(float);
        using var staging = _device.Allocate(bytes);

        // Canonicalise the hidden slot (label op), then stage the host residual
        // stream into HiddenState before recording begins.
        _state.ResetHiddenSlot();
        _device.Upload(hidden, staging);
        _device.CopyBufferSynchronous(staging, _state.HiddenState, (ulong)bytes);

        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);
        RecordGemma4LayerBody(cmdBuf, layer, seqLen, eps, positions);
        _submit.SubmitAndWait();

        _device.CopyBufferSynchronous(_state.HiddenState, staging, (ulong)bytes);
        _device.Download(staging, hidden);
    }

    /// <summary>
    /// Records exactly the per-layer op sequence the Forward loop runs for a
    /// Gemma-4 layer (attention → post-attn-norm → residual → dual FFN →
    /// residual → layer_output_scale), so the diagnostic single-layer path stays
    /// numerically faithful to the full forward. AR / cacheless only (regionP 0).
    /// </summary>
    private void RecordGemma4LayerBody(nint cmdBuf, int layer, int seqLen, float eps, ReadOnlySpan<int> positions)
    {
        ref readonly var lw = ref _weights.Layers[layer];
        int hiddenSize = Config.HiddenSize;

        // Attention → o_proj into NormOutput.
        RecordGemma4Attention(cmdBuf, layer, lw, seqLen, eps, positions, kvCache: null);

        // Post-attention RMSNorm (Gemma four-norm) on NormOutput, then residual #1.
        if (lw.PostAttnNormWeight is { } postAttnNorm1)
        {
            _rmsnorm.Record(cmdBuf, _state.NormOutput, postAttnNorm1, _state.NormOutput,
                rowCount: seqLen, n: hiddenSize, eps: eps);
            BarrierComputeToCompute(cmdBuf);
        }
        _add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.AddScratch, seqLen * hiddenSize);
        _state.RotateHiddenSlot();
        BarrierComputeToCompute(cmdBuf);

        // Dual parallel dense + MoE FFN → combined post_ffw_norm'd result in NormOutput.
        var moeW = lw.Moe!.Value;
        RecordGemma4Ffn(cmdBuf, layer, moeW, lw, seqLen, eps);

        // Post-FFN RMSNorm is null for gemma4 (its post_ffw_norm lives inside the
        // FFN); mirror the loop's guarded check for fidelity anyway.
        if (lw.PostFfnNormWeight is { } postFfnNorm1)
        {
            _rmsnorm.Record(cmdBuf, _state.NormOutput, postFfnNorm1, _state.NormOutput,
                rowCount: seqLen, n: hiddenSize, eps: eps);
            BarrierComputeToCompute(cmdBuf);
        }
        _add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.AddScratch, seqLen * hiddenSize);
        _state.RotateHiddenSlot();

        // layer_output_scale (AR: all rows; regionP 0 so no enc correction).
        if (lw.Gemma4 is { } g4scale)
        {
            BarrierComputeToCompute(cmdBuf);
            _embedScale!.Record(cmdBuf, _state.HiddenState, seqLen * hiddenSize, g4scale.LayerOutputScale);
        }
    }

    /// <summary>
    /// Diagnostic: run the EMBEDDING (gather + Gemma sqrt(hidden) scale) on the
    /// GPU for <paramref name="tokenIds"/>, returning the host residual stream
    /// <c>[seqLen × hiddenSize]</c>. Mirrors the prologue of Forward. For the
    /// hybrid bisection harness (embedding-vs-pipeline localisation) only.
    /// </summary>
    public unsafe float[] RunGemma4EmbeddingOnHost(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions)
    {
        int seqLen = tokenIds.Length;
        int hiddenSize = Config.HiddenSize;
        bool resized = _state.EnsureCapacity(seqLen);
        if (resized) InvalidateKernelCaches();
        ValidateTokenIds(tokenIds);
        UploadPositions(positions);

        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);
        _state.ResetHiddenSlot();
        RecordEmbeddingGather(cmdBuf, tokenIds);
        BarrierAfterEmbeddingGather(cmdBuf);
        if (_embedScale is not null)
        {
            _embedScale.Record(cmdBuf, _state.HiddenState, seqLen * hiddenSize, Config.EmbeddingScale!.Value);
            BarrierComputeToCompute(cmdBuf);
        }
        _submit.SubmitAndWait();

        long bytes = (long)seqLen * hiddenSize * sizeof(float);
        using var staging = _device.AllocateHostReadback(bytes);   // host-read (#2523)
        _device.CopyBufferSynchronous(_state.HiddenState, staging, (ulong)bytes);
        var result = new float[seqLen * hiddenSize];
        _device.Download(staging, result);
        return result;
    }

    /// <summary>
    /// Diagnostic: run the FINAL head (last-row copy → output RMSNorm → lm_head →
    /// final-logit soft-cap) on the GPU given a host residual stream
    /// <paramref name="hidden"/> (<c>[seqLen × hiddenSize]</c>), returning the
    /// host last-token logits <c>[vocabSize]</c>. Mirrors the tail of Forward.
    /// For the hybrid bisection harness (embedding-vs-head localisation) only.
    /// </summary>
    public unsafe float[] RunGemma4FinalHeadOnHost(ReadOnlySpan<float> hidden, int seqLen)
    {
        int hiddenSize = Config.HiddenSize;
        int vocabSize = Config.VocabSize;
        float eps = Config.NormEpsilon;
        if (hidden.Length != (long)seqLen * hiddenSize)
            throw new ArgumentException($"hidden length {hidden.Length} != seqLen*hidden {(long)seqLen * hiddenSize}.", nameof(hidden));

        bool resized = _state.EnsureCapacity(seqLen);
        if (resized) InvalidateKernelCaches();

        long bytes = (long)hidden.Length * sizeof(float);
        using var staging = _device.Allocate(bytes);
        _state.ResetHiddenSlot();
        _device.Upload(hidden, staging);
        _device.CopyBufferSynchronous(staging, _state.HiddenState, (ulong)bytes);

        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);

        long rowBytes = (long)hiddenSize * sizeof(float);
        long lastRowOffset = (long)(seqLen - 1) * rowBytes;
        BarrierComputeToTransfer(cmdBuf);
        RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.NormOutput,
            srcOffset: (ulong)lastRowOffset, dstOffset: 0, size: (ulong)rowBytes);
        BarrierTransferToCompute(cmdBuf);

        _rmsnorm.Record(cmdBuf, _state.NormOutput, _weights.OutputNormWeight, _state.NormOutput,
            rowCount: 1, n: hiddenSize, eps: eps);
        BarrierComputeToCompute(cmdBuf);
        RecordMatmul(cmdBuf, _weights.OutputWeight, _weights.OutputDeviceQuantType,
            _state.NormOutput, _state.Logits,
            _weights.OutputOutputDim, _weights.OutputInputDim, seqLen: 1);
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _submit.SubmitAndWait();

        var logits = new float[vocabSize];
        _device.Download(_state.Logits, logits);
        ApplyFinalLogitSoftcapHost(logits);
        return logits;
    }

    /// <summary>Builds and uploads the Gemma-4 PLE per-layer inputs (layer-major) for <paramref name="tokenIds"/>.</summary>
    private unsafe void UploadGemma4PleInputs(ReadOnlySpan<int> tokenIds)
    {
        if (_g4PleCombine is null)
        {
            // Legacy host path (kept as the oracle/fallback): build everything on the host.
            float[] data = DotLLM.Models.Architectures.Gemma4PerLayerInputs.ComputeLayerMajor(_cpuWeights, Config, tokenIds);
            long hostBytes = (long)data.Length * sizeof(float);
            if (_pleInputs is null || _pleInputs.Size < hostBytes)
            {
                _pleInputs?.Dispose();
                _pleInputs = _device.Allocate(hostBytes);
            }
            _device.Upload(data.AsSpan(), _pleInputs);
            return;
        }

        // #916: only the token-identity gather (a row lookup into the huge per_layer_token_embd table) stays on the
        // host; the context projection GEMM, per-block RMSNorm, combine and layer-major transpose run on the GPU
        // at the start of the forward (RecordGemma4PleInputs).
        var ple = _cpuWeights.PerLayerEmbedding!;
        int seq = tokenIds.Length;
        int pleDim = ple.PerLayerDim;
        int lp = Config.NumLayers * pleDim;
        long bytes = (long)seq * lp * sizeof(float);
        if (_g4PleIdent is null || _g4PleIdent.Size < bytes)
        {
            _g4PleIdent?.Dispose(); _g4PleProj?.Dispose(); _pleInputs?.Dispose();
            _g4PleIdent = _device.Allocate(bytes);              // host-written every forward
            _g4PleProj = _device.AllocateDeviceLocal(bytes);    // GEMM output, GPU-only
            _pleInputs = _device.AllocateDeviceLocal(bytes);    // layer-major combine output, GPU-only
        }

        float[] identity = System.Buffers.ArrayPool<float>.Shared.Rent(checked(seq * lp));
        try
        {
            fixed (float* idp = identity)
                DotLLM.Models.Architectures.Gemma4PerLayerInputs.GatherIdentity(ple, tokenIds, idp, lp, MathF.Sqrt(pleDim));
            _device.Upload(identity.AsSpan(0, seq * lp), _g4PleIdent);
        }
        finally { System.Buffers.ArrayPool<float>.Shared.Return(identity); }
    }

    /// <summary>
    /// Creates the Gemma-4 dense-PLE GPU input pipeline (#916): the F32 <c>per_layer_model_proj</c> device copy
    /// (mirrors the qwen4exp <see cref="VulkanQwen4ExpPleGpu"/> approach), its norm weight and the combine kernel.
    /// <c>DOTLLM_VK_GEMMA4_PLE_GPU=0</c> keeps the host path (A/B arm).
    /// </summary>
    private unsafe void InitGemma4Ple(string spvDir)
    {
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_GEMMA4_PLE_GPU") == "0") return;
        var ple = _cpuWeights.PerLayerEmbedding ?? throw new InvalidOperationException("Model has no Per-Layer Embedding weights.");
        int hidden = Config.HiddenSize;
        long lp = (long)Config.NumLayers * ple.PerLayerDim;
        long bytes = lp * hidden * sizeof(float);
        _g4PleCombine = DotLLM.Vulkan.Kernels.Gemma4PleCombineF32Kernel.Create(_device, spvDir);
        _g4PleProjW = _device.AllocateDeviceLocal(bytes);
        _device.Upload(new ReadOnlySpan<byte>((void*)ple.ModelProjection, checked((int)bytes)), _g4PleProjW);
        _g4PleNormW = _device.Allocate((long)ple.PerLayerDim * sizeof(float));
        _device.Upload(ple.ProjectionNorm.AsSpan(), _g4PleNormW);
    }

    /// <summary>
    /// Records the PLE per-layer-input pipeline right after the scaled embedding is in <c>HiddenState</c>:
    /// <c>proj = per_layer_model_proj . hidden</c> (F32 GEMM) then the combine kernel (scale, per-block RMSNorm,
    /// + token identity, * 1/sqrt2, layer-major write). Mirrors <c>PerLayerEmbeddings.ComputeInputs</c>.
    /// </summary>
    private void RecordGemma4PleInputs(nint cmdBuf, int seqLen, float eps)
    {
        if (_g4PleCombine is null) return;
        int hidden = Config.HiddenSize;
        int pleDim = Config.PerLayerEmbedding!.PerLayerDim;
        int layers = Config.NumLayers;
        RecordMatmul(cmdBuf, _g4PleProjW!, QuantType.F32, _state.HiddenState, _g4PleProj!, layers * pleDim, hidden, seqLen);
        BarrierComputeToCompute(cmdBuf);   // legacy blanket barriers are the default (hazard tracker is opt-in)
        _g4PleCombine.Record(cmdBuf, _g4PleProj!, _g4PleIdent!, _g4PleNormW!, _pleInputs!,
            seqLen, layers, pleDim, 1.0f / MathF.Sqrt(hidden), eps, 1.0f / MathF.Sqrt(2.0f));
        BarrierComputeToCompute(cmdBuf);
    }

    /// <summary>Lazily (re)allocates the cacheless shared-KV donor stash for <paramref name="seqLen"/> rows.</summary>
    private void EnsureGemma4SharedKvStash(int seqLen)
    {
        int maxKvStride = Math.Max(
            Config.NumKvHeads * Config.HeadDim,
            (Config.NumGlobalKvHeads ?? Config.NumKvHeads) * (Config.GlobalHeadDim ?? Config.HeadDim));
        long bytes = (long)seqLen * maxKvStride * sizeof(float);
        if (_g4StashK[0] is not null && _g4StashCapacityBytes >= bytes) return;
        for (int i = 0; i < 2; i++)
        {
            _g4StashK[i]?.Dispose();
            _g4StashV[i]?.Dispose();
            _g4StashK[i] = _device.AllocateDeviceLocal(bytes);
            _g4StashV[i] = _device.AllocateDeviceLocal(bytes);
        }
        _g4StashCapacityBytes = bytes;
        InvalidateKernelCaches();
    }

    /// <summary>
    /// Records the Gemma-4 PLE per-layer injection on the current hidden state, mirroring CPU
    /// <c>PerLayerEmbeddings.InjectLayer</c>: gate = inp_gate·h; g = gelu_tanh(gate) * perLayerInput[layer];
    /// p = post_norm(proj·g); h += p. Scratch: FfnGate (gate), FfnUp (layer slice), SiluOutput (g), NormOutput (p).
    /// </summary>
    private void RecordGemma4PleInject(nint cmdBuf, int layer, in VulkanWeights.Gemma4LayerBuffers g4, int seqLen, float eps)
    {
        int hidden = Config.HiddenSize;
        int pleDim = Config.PerLayerEmbedding!.PerLayerDim;

        RecordMatmul(cmdBuf, g4.PleGate!, g4.PleQuantType, _state.HiddenState, _state.FfnGate,
            pleDim, hidden, seqLen);
        BarrierComputeToCompute(cmdBuf);

        long sliceBytes = (long)seqLen * pleDim * sizeof(float);
        BarrierComputeToTransfer(cmdBuf);
        RecordCopyBufferRange(cmdBuf, _pleInputs!, _state.FfnUp, (ulong)((long)layer * sliceBytes), 0, (ulong)sliceBytes);
        BarrierTransferToCompute(cmdBuf);

        _geglu!.Record(cmdBuf, _state.FfnGate, _state.FfnUp, _state.SiluOutput, seqLen * pleDim);
        BarrierComputeToCompute(cmdBuf);

        RecordMatmul(cmdBuf, g4.PleProj!, g4.PleQuantType, _state.SiluOutput, _state.NormOutput,
            hidden, pleDim, seqLen);
        BarrierComputeToCompute(cmdBuf);

        _rmsnorm.Record(cmdBuf, _state.NormOutput, g4.PlePostNorm!, _state.NormOutput,
            rowCount: seqLen, n: hidden, eps: eps);
        BarrierComputeToCompute(cmdBuf);

        _add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.AddScratch, seqLen * hidden);
        _state.RotateHiddenSlot();
        BarrierComputeToCompute(cmdBuf);
    }

    /// <summary>
    /// Records the Gemma-4 attention block for one layer (cacheless / single
    /// forward — the AR validation + diffusion paths are cacheless). Mirrors the
    /// CPU <c>RunGemma4Layer</c> attention: attn_norm → Q/K(/V) proj (V branches
    /// off the RAW K projection on V-less global layers) → per-head Q/K-norm +
    /// WEIGHT-LESS V-norm → partial/dual RoPE → softmax(QᵀK·1.0)·V → o_proj.
    /// Writes o_proj into <c>NormOutput</c>; the shared post-attn-norm
    /// (<c>lw.PostAttnNormWeight</c>) + residual #1 in the layer loop then produce
    /// attn_out, exactly as for the Gemma-3 four-norm path.
    /// </summary>
    private void RecordGemma4Attention(nint cmdBuf, int layer, in VulkanWeights.LayerBuffers lw, int seqLen, float eps,
        ReadOnlySpan<int> positions, IKvCache? kvCache)
    {
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int headDim = Config.GetLayerHeadDim(layer);
        int numKvHeads = GemmaLayerKvHeads(layer);
        var g4 = lw.Gemma4!.Value;
        var (ropeTheta, ropeDim) = GemmaLayerRope(layer);
        // Shared-KV (Gemma-4 E2B/E4B, #734): trailing layers skip K/V entirely and attend over the donor
        // layer's KV (same attention kind); the donor itself also stashes its post-rope K / post-norm V for
        // the cacheless path.
        bool ownKv = Config.LayerHasOwnKv(layer);
        int sharedSlot = Config.IsFullAttentionLayer(layer) ? 1 : 0;
        bool isSharedDonor = Config.NumSharedKvLayers > 0
            && layer == Config.NumLayers - Config.NumSharedKvLayers - (Config.IsFullAttentionLayer(layer) ? 1 : 2);

        // attn_norm → NormOutput
        _rmsnorm.Record(cmdBuf, _state.HiddenState, lw.AttnNormWeight, _state.NormOutput,
            rowCount: seqLen, n: hiddenSize, eps: eps);
        BarrierComputeToCompute(cmdBuf);

        // Q, K projections (raw — K is captured before k-norm/rope for V-from-K).
        RecordMatmul(cmdBuf, lw.Q, lw.QDeviceQuantType, _state.NormOutput, _state.Q,
            lw.QOutputDim, lw.QInputDim, seqLen);
        if (ownKv)
            RecordMatmul(cmdBuf, lw.K, lw.KDeviceQuantType, _state.NormOutput, _state.K,
                lw.KOutputDim, lw.KInputDim, seqLen);
        BarrierComputeToCompute(cmdBuf);

        if (!ownKv)
        {
            // No K/V projections on a shared-KV layer.
        }
        else if (g4.VFromK)
        {
            // V-less global layer: V = raw K projection (no attn_v weight).
            long kvBytes = (long)seqLen * numKvHeads * headDim * sizeof(float);
            BarrierComputeToTransfer(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.K, _state.V, 0, 0, (ulong)kvBytes);
            BarrierTransferToCompute(cmdBuf);
        }
        else
        {
            RecordMatmul(cmdBuf, lw.V, lw.VDeviceQuantType, _state.NormOutput, _state.V,
                lw.VOutputDim, lw.VInputDim, seqLen);
            BarrierComputeToCompute(cmdBuf);
        }

        // LoRA delta (q/k/v, #2159): after the base projections and BEFORE the per-head norms / RoPE, mirroring the CPU RunGemma4Layer. The V-from-K copy above
        // already ran, so a V-less global layer's V is the RAW K projection (the k_proj delta does not reach V, as on the CPU); a V-less layer has no v_proj site and a
        // shared-KV layer has no k/v sites.
        if (_currentLora is not null)
        {
            MaybeApplyLoraDelta(cmdBuf, layer, "q_proj", _state.NormOutput, _state.Q, seqLen, lw.QInputDim, lw.QOutputDim);
            if (ownKv)
            {
                MaybeApplyLoraDelta(cmdBuf, layer, "k_proj", _state.NormOutput, _state.K, seqLen, lw.KInputDim, lw.KOutputDim);
                if (!g4.VFromK)
                    MaybeApplyLoraDelta(cmdBuf, layer, "v_proj", _state.NormOutput, _state.V, seqLen, lw.VInputDim, lw.VOutputDim);
            }
        }

        // Per-head Q/K RMSNorm (× learned weight); weight-less V RMSNorm (unit gamma).
        _rmsnorm.Record(cmdBuf, _state.Q, lw.QNormWeight!, _state.Q,
            rowCount: seqLen * numHeads, n: headDim, eps: eps);
        if (ownKv)
        {
            _rmsnorm.Record(cmdBuf, _state.K, lw.KNormWeight!, _state.K,
                rowCount: seqLen * numKvHeads, n: headDim, eps: eps);
            _rmsnorm.Record(cmdBuf, _state.V, Gemma4OnesVec(), _state.V,
                rowCount: seqLen * numKvHeads, n: headDim, eps: eps);
        }
        BarrierComputeToCompute(cmdBuf);

        // RoPE(Q, K) — per-layer theta / rotated dims, NeoX. V is NOT roped.
        // Gemma-4 global (full-attention) layers use a NON-STANDARD partial-rotary
        // NeoX (matches CPU RoPE.ExecutePartialNeoX → ApplyRotationNeoXPartial): only
        // the leading `ropeDim` dims rotate, but BOTH (a) the per-pair frequency
        // denominator AND (b) the rotate-half pairing offset are over the FULL head
        // dim (freqDim = headDim, neoxPairOffset = headDim/2) — e.g. dims [0,64) ↔
        // [256,320). Sliding / full-rope layers keep the standard convention
        // (freqDim = ropeDim, pairing = ropeDim/2 — kernel defaults), which for those
        // layers (ropeDim == headDim) coincides anyway. This differs from EVERY OTHER
        // partial-rotary NeoX model (Qwen3 / NemotronH / Llama) which pairs and scales
        // within the rotated block (CPU RoPE.Execute → ApplyRotationNeoX) — those must
        // NOT receive the Gemma overrides.
        bool partialGlobal = Config.IsFullAttentionLayer(layer)
            && Config.PartialRotaryFactor is float prf && prf > 0f && prf < 1f
            && ropeDim < headDim;
        if (_proportionalRopePairs > 0 && Config.IsFullAttentionLayer(layer))
        {
            // Proportional rope (rope_freqs.weight, E2B/E4B): factors are {1.0 x n, huge x rest} = rotate only the
            // leading n pairs with the freq denominator / pairing over the FULL head dim (validated at load).
            ropeDim = 2 * _proportionalRopePairs;
            partialGlobal = ropeDim < headDim;
        }
        // Shared-KV layers rotate Q only; rotate one (stale, never read) K head to keep the kernel's contract.
        _rope.Record(cmdBuf, _state.Q, _state.K, _state.PositionsBuffer,
            seqLen: seqLen, numHeads: numHeads, numKvHeads: ownKv ? numKvHeads : 1,
            headDim: headDim, ropeDim: ropeDim, theta: ropeTheta,
            variant: RopeF32Kernel.Variant.NeoX,
            freqDim: partialGlobal ? headDim : 0,
            neoxPairOffset: partialGlobal ? headDim / 2 : (int?)null);
        BarrierComputeToCompute(cmdBuf);

        // Cacheless shared-KV donor stash: capture this donor layer's post-rope K / post-norm V.
        if (ownKv && isSharedDonor && kvCache is not VulkanKvCache)
        {
            long stashBytes = (long)seqLen * numKvHeads * headDim * sizeof(float);
            BarrierComputeToTransfer(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.K, _g4StashK[sharedSlot]!, 0, 0, (ulong)stashBytes);
            RecordCopyBufferRange(cmdBuf, _state.V, _g4StashV[sharedSlot]!, 0, 0, (ulong)stashBytes);
            BarrierTransferToCompute(cmdBuf);
        }

        // Attention K/V source: either this forward's freshly-projected window
        // (cacheless — diffusion / single-shot) or the per-layer-strided KV cache
        // (autoregressive generation). The cache stores the FINAL K (post per-head
        // norm + RoPE) and V (post weight-less norm; on V-from-K global layers this
        // is the normed copy of the raw K projection) — exactly the buffers the
        // attention kernel reads, so appending them here mirrors the GQA path.
        int kvStride = numKvHeads * headDim;
        VulkanDevice.Buffer kSrc, vSrc;
        int seqKv;
        int positionOffset;
        AttentionMaskMode maskMode;
        int prefixLen;
        if (!ownKv)
        {
            if (kvCache is VulkanKvCache donorCache)
            {
                int donor = Config.SharedKvDonorLayer(layer);
                kSrc = donorCache.GetKeysBuffer(donor);
                vSrc = donorCache.GetValuesBuffer(donor);
                seqKv = donorCache.CurrentLength;
                positionOffset = positions[0];
                maskMode = AttentionMaskMode.Causal;
                prefixLen = 0;
            }
            else if (kvCache is null)
            {
                kSrc = _g4StashK[sharedSlot]!;
                vSrc = _g4StashV[sharedSlot]!;
                seqKv = seqLen;
                positionOffset = 0;
                maskMode = _diffusionMaskMode;
                prefixLen = _diffusionPrefixLen;
            }
            else
                throw new NotSupportedException(
                    "Gemma-4 shared-KV layers require a VulkanKvCache (or no cache); "
                    + $"{kvCache.GetType().Name} is not supported (issue #734).");
        }
        else if (kvCache is VulkanKvCache vkCache)
        {
            vkCache.RecordUpdate(cmdBuf, _state.K, _state.V, positions, seqLen, layer);
            BarrierTransferToCompute(cmdBuf);
            kSrc = vkCache.GetKeysBuffer(layer);
            vSrc = vkCache.GetValuesBuffer(layer);
            seqKv = vkCache.CurrentLength;
            positionOffset = positions[0];
            maskMode = AttentionMaskMode.Causal;
            prefixLen = 0;
        }
        else if (kvCache is VulkanTurboQuantKvCache tqCache)
        {
            // See the GQA path for the barrier rationale (encode → dequant → attention, all COMPUTE).
            BarrierComputeToCompute(cmdBuf);
            tqCache.RecordUpdate(cmdBuf, _state.K, _state.V, positions, seqLen, layer);
            BarrierComputeToCompute(cmdBuf);
            tqCache.RecordDequant(cmdBuf, layer);
            BarrierComputeToCompute(cmdBuf);
            kSrc = tqCache.GetKeysBuffer();
            vSrc = tqCache.GetValuesBuffer();
            seqKv = tqCache.CurrentLength;
            positionOffset = positions[0];
            maskMode = AttentionMaskMode.Causal;
            prefixLen = 0;
        }
        else if (kvCache is VulkanQuantizedKvCache qCache)
        {
            BarrierComputeToCompute(cmdBuf);
            qCache.RecordUpdate(cmdBuf, _state.K, _state.V, positions, seqLen, layer);
            BarrierComputeToCompute(cmdBuf);
            qCache.RecordDequant(cmdBuf, layer);
            BarrierComputeToCompute(cmdBuf);
            kSrc = qCache.GetKeysBuffer();
            vSrc = qCache.GetValuesBuffer();
            seqKv = qCache.CurrentLength;
            positionOffset = positions[0];
            maskMode = AttentionMaskMode.Causal;
            prefixLen = 0;
        }
        else if (_pkvPhase == DiffusionKvPhase.Prefill)
        {
            // Capture this layer's final K/V (post per-head norm + RoPE; V post
            // weight-less norm, incl. V-from-K) for reuse across denoise steps, then
            // run the normal causal prompt attention (Hybrid(P) with P == seqLen).
            var store = _pkvStore!;
            long kvBytes = (long)seqLen * kvStride * sizeof(float);
            BarrierComputeToTransfer(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.K, store.Keys(layer), 0, 0, (ulong)kvBytes);
            RecordCopyBufferRange(cmdBuf, _state.V, store.Values(layer), 0, 0, (ulong)kvBytes);
            BarrierTransferToCompute(cmdBuf);
            kSrc = _state.K;
            vSrc = _state.V;
            seqKv = seqLen;
            positionOffset = 0;
            maskMode = _diffusionMaskMode;       // Hybrid(P==seqLen) ⇒ all-causal prompt
            prefixLen = _diffusionPrefixLen;
        }
        else if (_pkvPhase == DiffusionKvPhase.Decode)
        {
            // Attend the C canvas queries over [cached prompt K/V | fresh canvas K/V]
            // (length P+C) under a rectangular Bidirectional mask: a canvas query at
            // logical position P+i attends every prompt key + every canvas key, clipped
            // by the per-layer sliding window via positionOffset = P.
            int p = _pkvPromptLen;
            int c = seqLen;
            int kvCtx = p + c;
            var store = _pkvStore!;
            (VulkanDevice.Buffer kCat, VulkanDevice.Buffer vCat) = EnsurePkvConcat((long)kvCtx * kvStride * sizeof(float));
            long promptBytes = (long)p * kvStride * sizeof(float);
            long canvasBytes = (long)c * kvStride * sizeof(float);
            BarrierComputeToTransfer(cmdBuf);
            RecordCopyBufferRange(cmdBuf, store.Keys(layer), kCat, 0, 0, (ulong)promptBytes);
            RecordCopyBufferRange(cmdBuf, store.Values(layer), vCat, 0, 0, (ulong)promptBytes);
            RecordCopyBufferRange(cmdBuf, _state.K, kCat, 0, (ulong)promptBytes, (ulong)canvasBytes);
            RecordCopyBufferRange(cmdBuf, _state.V, vCat, 0, (ulong)promptBytes, (ulong)canvasBytes);
            BarrierTransferToCompute(cmdBuf);
            kSrc = kCat;
            vSrc = vCat;
            seqKv = kvCtx;
            positionOffset = p;
            maskMode = AttentionMaskMode.Bidirectional;
            prefixLen = 0;
        }
        else
        {
            kSrc = _state.K;
            vSrc = _state.V;
            seqKv = seqLen;
            positionOffset = 0;
            // Diffusion: the cacheless canvas forward uses the region-aware mask
            // (Hybrid(P): prompt prefix causal, canvas bidirectional). On the AR path
            // _diffusionMaskMode is Causal/0 ⇒ byte-identical.
            maskMode = _diffusionMaskMode;
            prefixLen = _diffusionPrefixLen;
        }

        // Attention: scale = 1/sqrt(QPAS) = 1.0 (q/k-norm make Q,K unit); no attn softcap.
        RecordAttention(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
            seqQ: seqLen, seqKv: seqKv,
            numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
            positionOffset: positionOffset, slidingWindow: GetLayerSlidingWindow(layer),
            softCap: 0.0f, scaleOverride: GetAttentionScaleOverride(),
            maskMode: maskMode, prefixLen: prefixLen);
        BarrierComputeToCompute(cmdBuf);

        // o_proj → NormOutput. Shared post-attn-norm + residual #1 follow.
        RecordMatmul(cmdBuf, lw.O, lw.ODeviceQuantType, _state.AttnOutput, _state.NormOutput,
            lw.OOutputDim, lw.OInputDim, seqLen);
        BarrierComputeToCompute(cmdBuf);
        if (_currentLora is not null)   // LoRA delta (o_proj, #2159): y += scale * (attnOut . B) . A, before the shared post-attn-norm
            MaybeApplyLoraDelta(cmdBuf, layer, "o_proj", _state.AttnOutput, _state.NormOutput, seqLen, lw.OInputDim, lw.OOutputDim);
    }

    /// <summary>
    /// Records the Gemma-4 dual parallel FFN for one layer. Reads attn_out
    /// (<c>HiddenState</c>, after residual #1), runs a dense GeGLU MLP and a
    /// 128-expert routed GeGLU MoE IN PARALLEL (each over its own pre-norm of
    /// attn_out), post-norms each branch, sums them, applies the combined
    /// post_ffw_norm, and writes the result into <c>NormOutput</c> — so the
    /// shared residual #2 adds attn_out and the per-layer output scale applies
    /// after. Mirrors CPU <c>Gemma4DenseFfn</c> + <c>Gemma4Moe</c>. The custom
    /// router input is <c>rms(attn_out)·(ffn_gate_inp.scale·1/√hidden)</c> (the
    /// 1/√hidden is pre-folded into RouterScale at upload); the per-expert down
    /// scale is pre-folded into the W2 bank.
    /// </summary>
    private unsafe void RecordGemma4Ffn(
        nint cmdBuf, int layer, VulkanWeights.MoeLayerBuffers moeW,
        in VulkanWeights.LayerBuffers lw, int seqLen, float eps)
    {
        int hidden = Config.HiddenSize;
        int interm = moeW.IntermediateSize;        // expert FF width (Ie)
        int denseInterm = lw.GateOutputDim;        // dense ("shared expert") FF width
        int numE = moeW.NumExperts;
        int topK = moeW.NumExpertsPerTok;
        int expandedRows = seqLen * topK;
        var g4 = lw.Gemma4!.Value;

        // ── Dense ("shared expert") branch: cur_mlp = rms(rms(attn_out)*ffn_norm GeGLU) * post_ffw_norm_1 ──
        _rmsnorm.Record(cmdBuf, _state.HiddenState, lw.FfnNormWeight, _state.NormOutput,
            rowCount: seqLen, n: hidden, eps: eps);
        BarrierComputeToCompute(cmdBuf);
        RecordMatmul(cmdBuf, lw.Gate, lw.GateDeviceQuantType, _state.NormOutput, _state.FfnGate,
            lw.GateOutputDim, lw.GateInputDim, seqLen);
        RecordMatmul(cmdBuf, lw.Up, lw.UpDeviceQuantType, _state.NormOutput, _state.FfnUp,
            lw.UpOutputDim, lw.UpInputDim, seqLen);
        BarrierComputeToCompute(cmdBuf);
        if (_currentLora is not null)   // LoRA deltas of the dense branch (#2159), before the GeGLU, as on the CPU Gemma4DenseFfn
        {
            MaybeApplyLoraDelta(cmdBuf, layer, "gate_proj", _state.NormOutput, _state.FfnGate, seqLen, lw.GateInputDim, lw.GateOutputDim);
            MaybeApplyLoraDelta(cmdBuf, layer, "up_proj", _state.NormOutput, _state.FfnUp, seqLen, lw.UpInputDim, lw.UpOutputDim);
        }
        _geglu!.Record(cmdBuf, _state.FfnGate, _state.FfnUp, _state.SiluOutput, seqLen * denseInterm);
        BarrierComputeToCompute(cmdBuf);
        RecordMatmul(cmdBuf, lw.Down, lw.DownDeviceQuantType, _state.SiluOutput, _state.Gemma4DenseResult!,
            lw.DownOutputDim, lw.DownInputDim, seqLen);
        BarrierComputeToCompute(cmdBuf);
        if (_currentLora is not null)
            MaybeApplyLoraDelta(cmdBuf, layer, "down_proj", _state.SiluOutput, _state.Gemma4DenseResult!, seqLen, lw.DownInputDim, lw.DownOutputDim);
        _rmsnorm.Record(cmdBuf, _state.Gemma4DenseResult!, g4.PostFfwNorm1!, _state.Gemma4DenseResult!,
            rowCount: seqLen, n: hidden, eps: eps);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("g4ffn_dense");

        // ── MoE branch ──
        // Custom router: logits = ffn_gate_inp · (rms(attn_out) · RouterScale·1/√H).
        _rmsnorm.Record(cmdBuf, _state.HiddenState, g4.RouterScale!, _state.NormOutput,
            rowCount: seqLen, n: hidden, eps: eps);
        BarrierComputeToCompute(cmdBuf);
        RecordMatmul(cmdBuf, moeW.Gate, moeW.GateDeviceQuantType, _state.NormOutput, _state.MoeRouterLogits!,
            outputDim: numE, inputDim: hidden, seqLen: seqLen);
        BarrierComputeToCompute(cmdBuf);
        _moeTopkSoftmax!.Record(cmdBuf, _state.MoeRouterLogits!, _state.MoeTopkIndices!, _state.MoeTopkWeights!,
            seqLen: seqLen, numExperts: numE, k: topK, normTopKProb: moeW.NormTopKProb);
        BarrierComputeToCompute(cmdBuf);
        // Expert input = rms(attn_out) * pre_ffw_norm_2 (overwrites the router-input temp).
        _rmsnorm.Record(cmdBuf, _state.HiddenState, g4.PreFfwNorm2!, _state.NormOutput,
            rowCount: seqLen, n: hidden, eps: eps);
        BarrierComputeToCompute(cmdBuf);
        _moeBroadcast!.Record(cmdBuf, _state.NormOutput, _state.MoeExpandedInput!,
            seqLen: seqLen, topK: topK, hidden: hidden);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("g4ffn_route");

        // ── Grouped-by-expert coopmat prefill (issue #773) ───────────────────
        // seqLen >= Gemma4GroupedMoeMinTokens: sort the routed rows by expert once and run each expert's weights through a cooperative-matrix
        // GEMM per 16-row tile, instead of the indexed kernels re-reading an expert's weights for every routed row (the real 26B-A4B
        // prefill ran ~20 tok/s, 94% of it in those two stages). Result lands in MoeDownRows in the original (token, slot) order, so
        // the weighted scatter below is unchanged. Decode (S == 1) never takes this path.
        if (CanUseGemma4GroupedMoe(moeW, g4, seqLen, hidden, interm))
        {
            Gemma4GroupedMoeDispatchCount++;
            RecordGemma4GroupedExperts(cmdBuf, moeW, g4, hidden, interm, numE, expandedRows);
        }
        else
        {
        // ── Indexed MMVQ decode fast path (issue #137) ──────────────────────
        // S==1 only: the dense decode GEMVs already run coalesced dp4a (mmvq);
        // the scalar per-cell indexed kernels left the expert GEMVs far below
        // that bandwidth. Quantize the expanded activations to Q8_1 row-wise
        // once for the gate/up pair (K = hidden), and again for the down input
        // (K = interm) after the GeGLU — same scratch, WAR-ordered by the
        // barriers. Multi-token forwards (prefill / diffusion) keep the scalar
        // kernels, so every existing seqLen>1 parity path stays byte-identical.
        bool useMoeMmvq = seqLen == 1
            && _quantizeQ8_1Rows is not null
            && _state.MoeQ8_1Xq is not null && _state.MoeQ8_1Xds is not null
            && moeW.W1DeviceQuantType == QuantType.Q4_K
            && moeW.W3DeviceQuantType == QuantType.Q4_K
            && _moeIndexedMatmulQ4KMmvq is not null
            && (hidden % 256) == 0 && (interm % 32) == 0
            && moeW.W2DeviceQuantType switch
            {
                QuantType.Q5_1 => _moeIndexedMatmulQ5_1Mmvq is not null && g4.DownExpertScale is not null,
                QuantType.Q8_0 => _moeIndexedMatmulQ8Mmvq is not null,
                _ => false,
            };

        if (useMoeMmvq)
        {
            MoeMmvqDispatchCount++;
            _quantizeQ8_1Rows!.Record(cmdBuf, _state.MoeExpandedInput!, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!,
                n: expandedRows, k: hidden);
            BarrierComputeToCompute(cmdBuf);
            _moeIndexedMatmulQ4KMmvq!.Record(cmdBuf, moeW.W1Bank, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!,
                _state.MoeTopkIndices!, _state.MoeGateInter!, m: interm, k: hidden, n: expandedRows, numExperts: numE);
            _moeIndexedMatmulQ4KMmvq!.Record(cmdBuf, moeW.W3Bank, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!,
                _state.MoeTopkIndices!, _state.MoeUpInter!, m: interm, k: hidden, n: expandedRows, numExperts: numE);
        }
        else
        {
            RecordMoeIndexedMatmul(cmdBuf, moeW.W1Bank, _state.MoeExpandedInput!, _state.MoeTopkIndices!, _state.MoeGateInter!,
                moeW.W1DeviceQuantType, m: interm, k: hidden, n: expandedRows, numExperts: numE);
            RecordMoeIndexedMatmul(cmdBuf, moeW.W3Bank, _state.MoeExpandedInput!, _state.MoeTopkIndices!, _state.MoeUpInter!,
                moeW.W3DeviceQuantType, m: interm, k: hidden, n: expandedRows, numExperts: numE);
        }
        BarrierComputeToCompute(cmdBuf);
        ProfSample("g4ffn_gateup");
        _geglu!.Record(cmdBuf, _state.MoeGateInter!, _state.MoeUpInter!, _state.MoeSiluInter!, expandedRows * interm);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("g4ffn_geglu");
        if (useMoeMmvq)
        {
            // Re-quantize the GeGLU output rows (K = interm) into the same
            // scratch (the gate/up reads completed before the geglu barrier).
            _quantizeQ8_1Rows!.Record(cmdBuf, _state.MoeSiluInter!, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!,
                n: expandedRows, k: interm);
            BarrierComputeToCompute(cmdBuf);
            if (moeW.W2DeviceQuantType == QuantType.Q5_1)
            {
                // The Q5_1 mmvq shader folds the per-expert ffn_down_exps.scale
                // (op #14) into its output — same fold order as the scalar kernel.
                _moeIndexedMatmulQ5_1Mmvq!.Record(cmdBuf, moeW.W2Bank, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!,
                    _state.MoeTopkIndices!, _state.MoeDownRows!, g4.DownExpertScale!,
                    m: hidden, k: interm, n: expandedRows, numExperts: numE);
            }
            else
            {
                // Q8_0 down bank: per-expert scale pre-folded into the block
                // scales at upload — the kernel must not apply it again.
                _moeIndexedMatmulQ8Mmvq!.Record(cmdBuf, moeW.W2Bank, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!,
                    _state.MoeTopkIndices!, _state.MoeDownRows!,
                    m: hidden, k: interm, n: expandedRows, numExperts: numE);
            }
        }
        else if (moeW.W2DeviceQuantType == QuantType.Q5_1)
        {
            // Quantized down path: the Q5_1 indexed-matmul shader folds the per-expert
            // ffn_down_exps.scale (op #14) into its output, so the weighted-scatter below
            // carries only the routing weight — exactly matching the CPU fold order.
            if (_moeIndexedMatmulQ5_1 is null)
                throw new InvalidOperationException("Q5_1 MoE indexed matmul kernel was not created.");
            _moeIndexedMatmulQ5_1.Record(cmdBuf, moeW.W2Bank, _state.MoeSiluInter!, _state.MoeTopkIndices!,
                _state.MoeDownRows!, g4.DownExpertScale!, m: hidden, k: interm, n: expandedRows, numExperts: numE);
        }
        else
        {
            // F32 host-dequant path: per-expert down scale was pre-folded into W2 at upload.
            RecordMoeIndexedMatmul(cmdBuf, moeW.W2Bank, _state.MoeSiluInter!, _state.MoeTopkIndices!, _state.MoeDownRows!,
                moeW.W2DeviceQuantType, m: hidden, k: interm, n: expandedRows, numExperts: numE);
        }
        BarrierComputeToCompute(cmdBuf);
        ProfSample("g4ffn_down");
        }
        // Weighted scatter (routing weights; per-expert down scale folded by the Q5_1 shader
        // or pre-folded into the F32 W2) → Gemma4MoeResult.
        _moeWeightedScatter!.Record(cmdBuf, _state.MoeDownRows!, _state.MoeTopkWeights!, _state.Gemma4MoeResult!,
            seqLen: seqLen, topK: topK, hiddenSize: hidden);
        BarrierComputeToCompute(cmdBuf);
        _rmsnorm.Record(cmdBuf, _state.Gemma4MoeResult!, g4.PostFfwNorm2!, _state.Gemma4MoeResult!,
            rowCount: seqLen, n: hidden, eps: eps);
        BarrierComputeToCompute(cmdBuf);

        ProfSample("g4ffn_scatter_norm");
        // ── Combine: cur = rms(dense + moe) * post_ffw_norm → NormOutput ──
        _add.Record(cmdBuf, _state.Gemma4DenseResult!, _state.Gemma4MoeResult!, _state.NormOutput, seqLen * hidden);
        BarrierComputeToCompute(cmdBuf);
        _rmsnorm.Record(cmdBuf, _state.NormOutput, g4.PostFfwNorm, _state.NormOutput,
            rowCount: seqLen, n: hidden, eps: eps);
        BarrierComputeToCompute(cmdBuf);
    }

    private static readonly int Gemma4GroupedMoeMinTokens =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_GROUPED_MIN_TOKENS"), out int g) && g > 0 ? g : 16;

    private bool CanUseGemma4GroupedMoe(in VulkanWeights.MoeLayerBuffers moeW, in VulkanWeights.Gemma4LayerBuffers g4, int seqLen, int hidden, int interm)
        => Gemma4GroupedMoeEnabled && seqLen >= Gemma4GroupedMoeMinTokens
        && _gemma4GroupedQ4K is not null && _gemma4GroupedQ5_1 is not null && _gemma4GroupedQ8_0 is not null && _gemma4MoeBuildTileList is not null
        && _moeExpertOffsets is not null && _moeExpandGroupByExpert is not null && _moeUngroupScatter is not null
        && _state.MoeGroupDispatchArgs is not null && _state.MoeGroupedHidden is not null && _state.MoePermutation is not null
        && moeW.W1DeviceQuantType == QuantType.Q4_K && moeW.W3DeviceQuantType == QuantType.Q4_K
        && (moeW.W2DeviceQuantType == QuantType.Q8_0 || (moeW.W2DeviceQuantType == QuantType.Q5_1 && g4.DownExpertScale is not null))
        && (hidden % MoeGroupedMatmulKQuantCoopmatKernel.KGroup) == 0
        && (interm % MoeGroupedMatmulLegacyQuantCoopmatKernel.KGroup) == 0;

    /// <summary>
    /// Grouped-by-expert routed experts for a Gemma-4 layer (#773). On entry <c>MoeExpandedInput</c> holds the broadcast
    /// (token, slot) rows; on exit <c>MoeDownRows</c> holds the per-routed-row down outputs (per-expert down scale applied) in the original
    /// row order. Buffer reuse: expanded input -> packed rows (<c>MoeGroupedHidden</c>) -> grouped gate/up
    /// (<c>MoeGrouped{Gate,Up}Inter</c>) -> GeGLU in packed order (<c>MoeSiluInter</c>) -> grouped down into <c>MoeGroupedHidden</c> (the packed
    /// input is dead by then) -> ungroup into <c>MoeDownRows</c>.
    /// </summary>
    private void RecordGemma4GroupedExperts(nint cmdBuf, in VulkanWeights.MoeLayerBuffers moeW, in VulkanWeights.Gemma4LayerBuffers g4,
        int hidden, int interm, int numE, int expandedRows)
    {
        _moeExpertOffsets!.Record(cmdBuf, _state.MoeTopkIndices!, _state.MoeExpertCounts!, _state.MoeExpertOffsets!, _state.MoeExpertCounters!,
            rows: expandedRows, numExperts: numE);
        BarrierComputeToCompute(cmdBuf);
        _moeExpandGroupByExpert!.Record(cmdBuf, _state.MoeExpandedInput!, _state.MoeTopkIndices!, _state.MoeExpertOffsets!,
            _state.MoeExpertCounters!, _state.MoeGroupedHidden!, _state.MoePermutation!, rows: expandedRows, hidden: hidden, numExperts: numE);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("g4ffn_group");

        var q4k = _gemma4GroupedQ4K!;
        var down = moeW.W2DeviceQuantType == QuantType.Q5_1 ? _gemma4GroupedQ5_1! : _gemma4GroupedQ8_0!;
        // Launch only the (expert, 16-row tile) pairs that exist (the legacy grid is ~10-30x larger than the work).
        _gemma4MoeBuildTileList!.Record(cmdBuf, _state.MoeExpertOffsets!, _state.MoeGroupDispatchArgs!, numE,
            q4k.MTiles(interm), down.MTiles(hidden), tileRows: q4k.RowTile);
        KernelSupport.ComputeToIndirectAndComputeBarrier(cmdBuf);

        q4k.RecordIndirect(cmdBuf, moeW.W1Bank, _state.MoeGroupedHidden!, _state.MoeExpertOffsets!, _state.MoeGroupedGateInter!,
            _state.MoeGroupDispatchArgs!, 0, m: interm, k: hidden, rows: expandedRows, numExperts: numE);
        q4k.RecordIndirect(cmdBuf, moeW.W3Bank, _state.MoeGroupedHidden!, _state.MoeExpertOffsets!, _state.MoeGroupedUpInter!,
            _state.MoeGroupDispatchArgs!, 0, m: interm, k: hidden, rows: expandedRows, numExperts: numE);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("g4ffn_gateup");

        _geglu!.Record(cmdBuf, _state.MoeGroupedGateInter!, _state.MoeGroupedUpInter!, _state.MoeSiluInter!, expandedRows * interm);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("g4ffn_geglu");

        // Q5_1 banks fold ffn_down_exps.scale[e] into the accumulator (matches the scalar kernel's fold order); Q8_0 banks were pre-folded at upload.
        bool applyScale = moeW.W2DeviceQuantType == QuantType.Q5_1;
        down.RecordIndirect(cmdBuf, moeW.W2Bank, _state.MoeSiluInter!, _state.MoeExpertOffsets!, _state.MoeGroupedHidden!,
            g4.DownExpertScale ?? _state.MoeTopkWeights!, applyScale, _state.MoeGroupDispatchArgs!, MoeBuildTileListKernel.ArgsStrideBytes,
            m: hidden, k: interm, rows: expandedRows, numExperts: numE);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("g4ffn_down");

        _moeUngroupScatter!.Record(cmdBuf, _state.MoeGroupedHidden!, _state.MoePermutation!, _state.MoeDownRows!,
            rows: expandedRows, hidden: hidden);
        BarrierComputeToCompute(cmdBuf);
    }

    /// <summary>
    /// Records the DiffusionGemma canvas region embedding for the contiguous canvas
    /// tail rows <c>[regionP, regionP+canvasLen)</c> of <see cref="VulkanForwardState.HiddenState"/>:
    /// (optionally) adds the self-conditioning signal, then applies the weight-less
    /// (unit-gamma) <c>rms_norm</c> — mirroring CPU <c>TransformerModel</c>'s region-embed
    /// block (diffusion-gemma.cpp <c>dg_canvas_embed</c>). The canvas rows are a contiguous
    /// tail, so the work is done in <see cref="VulkanForwardState.NormOutput"/> (a device
    /// scratch, free before the layer loop) and copied back — reusing the shared rmsnorm/add
    /// kernels with no offset binding or new shader.
    /// </summary>
    private void RecordDiffusionCanvasEmbed(nint cmdBuf, int regionP, int canvasLen, int hiddenSize, float eps)
    {
        long rowBytes = (long)hiddenSize * sizeof(float);
        ulong canvasOffset = (ulong)((long)regionP * rowBytes);
        ulong canvasBytes = (ulong)((long)canvasLen * rowBytes);

        // Copy the canvas tail of HiddenState into NormOutput[0..] (device scratch).
        BarrierComputeToTransfer(cmdBuf);
        RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.NormOutput,
            srcOffset: canvasOffset, dstOffset: 0, size: canvasBytes);
        BarrierTransferToCompute(cmdBuf);

        // Self-conditioning (steps > 0): add the host-computed sc_sig to the canvas
        // embedding BEFORE the weight-less rms_norm. sc_sig is computed entirely from
        // the previous step's canvas logits (already on host) — independent of device
        // state — so it is uploaded into a host-visible buffer and device-added here.
        bool applySc = _scUse > 0f
            && _cpuWeights.SelfCond is not null
            && _scPrevLogits is not null
            && _scCanvasLen == canvasLen
            && canvasLen > 0;
        if (applySc)
        {
            VulkanDevice.Buffer scSig = EnsureScSigBuffer(canvasLen * hiddenSize);
            ComputeSelfConditioningSignalHost(canvasLen, hiddenSize, eps, scSig);
            _add.Record(cmdBuf, _state.NormOutput, scSig, _state.NormOutput, canvasLen * hiddenSize);
            BarrierComputeToCompute(cmdBuf);
        }

        // Weight-less rms_norm (unit gamma) over the canvasLen rows in place.
        _rmsnorm.Record(cmdBuf, _state.NormOutput, Gemma4OnesVec(), _state.NormOutput,
            rowCount: canvasLen, n: hiddenSize, eps: eps);
        BarrierComputeToTransfer(cmdBuf);

        // Copy the normalised canvas rows back into HiddenState's canvas tail.
        RecordCopyBufferRange(cmdBuf, _state.NormOutput, _state.HiddenState,
            srcOffset: 0, dstOffset: canvasOffset, size: canvasBytes);
        BarrierTransferToCompute(cmdBuf);
    }

    /// <summary>Lazily (re)allocates the host-visible self-conditioning signal buffer to hold <paramref name="elems"/> floats.</summary>
    private VulkanDevice.Buffer EnsureScSigBuffer(int elems)
    {
        if (_diffusionScSig is null || _diffusionScSigCapacityElems < elems)
        {
            _diffusionScSig?.Dispose();
            _diffusionScSig = _device.Allocate((long)elems * sizeof(float));
            _diffusionScSigCapacityElems = elems;
            // The new handle invalidates any cached add-kernel descriptor set.
            InvalidateKernelCaches();
        }
        return _diffusionScSig;
    }

    /// <summary>
    /// Computes the DiffusionGemma self-conditioning signal <c>sc_sig[canvasLen × hidden]</c>
    /// entirely on the host (mirrors CPU <c>TransformerModel.ApplySelfConditioning</c>) and
    /// uploads it into <paramref name="dst"/>. SC feeds the previous step's canvas logits back
    /// via a gated GeGLU MLP over a soft token-embedding:
    /// <code>
    /// soft[c]   = sqrt(n_embd) * Σ_v softmax(prev_logits[c])[v] * tok_embd[v]
    /// normed[c] = rms_norm(soft[c]) * self_cond_pre_norm
    /// sc_sig[c] = self_cond_down( gelu_tanh(self_cond_gate·normed) * (self_cond_up·normed) )
    /// </code>
    /// Source-confirmed against diffusion-gemma.cpp; runs only on the (small) canvas region,
    /// once per denoise step. The soft-embed sweeps the tied token-embedding table once.
    /// </summary>
    private unsafe void ComputeSelfConditioningSignalHost(int canvasLen, int hiddenSize, float eps, VulkanDevice.Buffer dst)
    {
        var sc = _cpuWeights.SelfCond!;
        int vocab = Config.VocabSize;
        int ff = sc.GateOut;
        float embScale = Config.EmbeddingScale ?? 1.0f;
        float[] prev = _scPrevLogits!;

        var soft = new float[canvasLen * hiddenSize];
        var probs = new float[vocab];
        var row = new float[hiddenSize];
        var normed = new float[canvasLen * hiddenSize];
        var gate = new float[canvasLen * ff];
        var up = new float[canvasLen * ff];
        var gelu = new float[canvasLen * ff];
        var sig = new float[canvasLen * hiddenSize];

        // soft[c] = Σ_v softmax(prev_logits[c])[v] * tok_embd[v]. Single vocab sweep:
        // each embedding row is dequantized once and scatter-accumulated into every
        // canvas soft-vector weighted by that token's probability.
        // (Compute per-column probs lazily to avoid a [canvasLen × vocab] buffer.)
        var allProbs = new float[canvasLen * vocab];
        for (int c = 0; c < canvasLen; c++)
            Softmax.Execute(prev.AsSpan(c * vocab, vocab), allProbs.AsSpan(c * vocab, vocab));
        for (int v = 0; v < vocab; v++)
        {
            DequantTokenEmbedRow(v, row, hiddenSize);
            for (int c = 0; c < canvasLen; c++)
            {
                float w = allProbs[c * vocab + v];
                if (w == 0f) continue;
                TensorPrimitives.MultiplyAdd(row, w, soft.AsSpan(c * hiddenSize, hiddenSize),
                    soft.AsSpan(c * hiddenSize, hiddenSize));
            }
        }
        _ = probs;

        // soft *= sqrt(n_embd); normed = rms_norm(soft) * self_cond_pre_norm.
        for (int c = 0; c < canvasLen; c++)
        {
            var softC = soft.AsSpan(c * hiddenSize, hiddenSize);
            if (embScale != 1.0f) TensorPrimitives.Multiply(softC, embScale, softC);
            RmsNorm.Execute(softC, sc.PreNorm, eps, normed.AsSpan(c * hiddenSize, hiddenSize));
        }

        // g = gate·normed ; u = up·normed (batched). gelu = gelu_tanh(g) * u.
        HostGemm(sc.GatePtr, sc.GateQt, normed, gate, sc.GateOut, sc.GateIn, canvasLen);
        HostGemm(sc.UpPtr, sc.UpQt, normed, up, sc.UpOut, sc.UpIn, canvasLen);
        for (int c = 0; c < canvasLen; c++)
            FusedOps.GeGLUTanh(gate.AsSpan(c * ff, ff), up.AsSpan(c * ff, ff), gelu.AsSpan(c * ff, ff));

        // sc_sig = down·(gelu*u).
        HostGemm(sc.DownPtr, sc.DownQt, gelu, sig, sc.DownOut, sc.DownIn, canvasLen);

        _device.Upload(sig.AsSpan(0, canvasLen * hiddenSize), dst);
    }

    /// <summary>
    /// Host F32 GEMM mirroring the CPU model's row-major projection contract:
    /// <c>out[r*M + m] = Σ_k W[m,k] * in[r*K + k]</c>, dequantizing each weight row of
    /// <paramref name="weightPtr"/> (quant <paramref name="qt"/>) on the fly. Used only for
    /// the small self-conditioning gate/up/down projections.
    /// </summary>
    private static unsafe void HostGemm(
        nint weightPtr, QuantizationType qt, ReadOnlySpan<float> input, Span<float> output,
        int m, int k, int rows)
    {
        long rowBytes = qt == QuantizationType.F32 ? (long)k * sizeof(float)
            : qt == QuantizationType.F16 ? (long)k * sizeof(Half)
            : Dequantize.RowByteSize(k, qt);
        Span<float> wRow = k <= 4096 ? stackalloc float[k] : new float[k];
        for (int mi = 0; mi < m; mi++)
        {
            nint rp = weightPtr + (nint)((long)mi * rowBytes);
            if (qt == QuantizationType.F32)
                new ReadOnlySpan<float>((float*)rp, k).CopyTo(wRow);
            else if (qt == QuantizationType.F16)
                TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>((Half*)rp, k), wRow);
            else
                Dequantize.ToFloat32(rp, k, qt, wRow);
            for (int r = 0; r < rows; r++)
                output[r * m + mi] = TensorPrimitives.Dot(wRow, input.Slice(r * k, k));
        }
    }

    /// <summary>Dequantizes one token-embedding row (raw, no embedding scale) into <paramref name="dest"/> [hidden].</summary>
    private unsafe void DequantTokenEmbedRow(int tokenId, Span<float> dest, int hiddenSize)
    {
        nint embPtr = _cpuWeights.TokenEmbedWeight;
        var qt = _cpuWeights.TokenEmbedQuantType;
        if (qt == QuantizationType.F32)
            new ReadOnlySpan<float>((float*)embPtr + (long)tokenId * hiddenSize, hiddenSize).CopyTo(dest);
        else if (qt == QuantizationType.F16)
            TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>((Half*)embPtr + (long)tokenId * hiddenSize, hiddenSize), dest);
        else
        {
            long rowBytes = Dequantize.RowByteSize(hiddenSize, qt);
            Dequantize.ToFloat32(embPtr + (nint)((long)tokenId * rowBytes), hiddenSize, qt, dest);
        }
    }

    /// <summary>
    /// Records the MoE (Mixtral / Qwen-MoE) FFN block for one layer:
    /// rmsnorm → router gate matmul → top-k softmax → broadcast hidden
    /// to per-(token, slot) → indexed gate / up matmuls (W1, W3) →
    /// SwiGLU → indexed down matmul (W2) → weighted scatter back to
    /// per-token output. Writes the post-MoE result into <c>_state.NormOutput</c>
    /// so the shared residual-add downstream sees the same contract as
    /// the dense FFN path.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The per-routed-expert <c>W1</c>/<c>W2</c>/<c>W3</c> banks are always F32 — the
    /// indexed-matmul kernel (<c>moe_indexed_matmul_f32</c>) is F32-only in tree, no Q8_0
    /// indexed variant exists yet. The router gate and the shared-expert
    /// <c>W1</c>/<c>W2</c>/<c>W3</c> + sigmoid gate are dispatched through the standard
    /// <see cref="RecordMatmul"/> router so they pick the Q8_0 GEMV/GEMM kernels when the
    /// upload kept the source as raw Q8_0 blocks (and fall back to <c>matmul_f32</c>
    /// otherwise — the production loader path today).
    /// </para>
    /// </remarks>
    private unsafe void RecordMoeLayer(
        nint cmdBuf, int layer, VulkanWeights.MoeLayerBuffers moeW,
        in VulkanWeights.LayerBuffers lw, int seqLen, float eps)
    {
        int hidden = moeW.HiddenSize;
        int interm = moeW.IntermediateSize;
        int numE = moeW.NumExperts;
        int topK = moeW.NumExpertsPerTok;
        int expandedRows = seqLen * topK;

        // 1. Pre-FFN RMSNorm: HiddenState → NormOutput.
        _rmsnorm.Record(cmdBuf, _state.HiddenState, lw.FfnNormWeight, _state.NormOutput,
            rowCount: seqLen, n: hidden, eps: eps);
        BarrierComputeToCompute(cmdBuf);

        // Decode-sized rows on packed K-quant / Q8_0 / MXFP4 banks take the indexed dp4a MMVQ arm (#912). When the gate/up kernels read the
        // activation through xDiv (everything but Q8_0) the single quantize of the normed rows runs here, beside the router matmul, and the
        // topK broadcast copy below is skipped.
        // --tensor-overlay (#1706 S3): a layer with ternary expert tensors runs the existing generic indexed (scalar) path for the original-format
        // experts, then the packed-ternary pass overwrites the (token, slot) cells whose expert is ternary. The grouped / fused-MMVQ arms keep their
        // intermediates in grouped or fused layouts the overwrite cannot reach, so they are not taken for such a layer.
        VulkanTernMoeLayer? tern = null;
        bool ternLayer = _ternOverlay is not null && _ternOverlay.TryGetLayer(layer + _firstLayer, out tern);
        bool mmvqXDiv = false;
        bool mmvqArm = !ternLayer && !CanUseGroupedF16Moe(moeW, hidden, interm) && !CanUseGroupedQuantMoe(moeW, seqLen, hidden, interm)
            && CanUseGenericMoeMmvq(moeW, seqLen, hidden, interm, out mmvqXDiv);
        if (mmvqArm && mmvqXDiv)
            _quantizeQ8_1Rows!.Record(cmdBuf, _state.NormOutput, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!, n: seqLen, k: hidden);

        // 2. Router gate matmul: Gate @ NormOutput → MoeRouterLogits.
        //    Q8_0 dispatch via RecordMatmul (matmul_q8_0 GEMV at seqLen==1 / GEMM at >1)
        //    when the upload kept the gate as Q8_0; otherwise the standard F32 kernel.
        RecordMatmul(cmdBuf, moeW.Gate, moeW.GateDeviceQuantType,
            _state.NormOutput, _state.MoeRouterLogits!,
            outputDim: numE, inputDim: hidden, seqLen: seqLen);
        BarrierComputeToCompute(cmdBuf);
        // #2143 router LoRA, llama.cpp placement: the delta joins the raw logits BEFORE the router bias, softmax / sigmoid and top-k, so an adapter can change the selected experts
        // (the delta kernel leaves a compute barrier behind).
        if (_currentLora is not null && LoraMut != LoraMutantVk.RouterAfterTopk && LoraMut != LoraMutantVk.SkipRouting)
            MaybeApplyLoraDelta(cmdBuf, LoraMut == LoraMutantVk.WrongLayer ? layer ^ 1 : layer, "mlp.gate", _state.NormOutput, _state.MoeRouterLogits!,
                seqLen, hidden, numE);

        var gptOssMoe = moeW.GptOss;
        // gpt-oss router bias (ffn_gate_inp.bias) joins the logits BEFORE top-k.
        if (gptOssMoe?.RouterBias is { } routerBias && !_gptOssDbg.NoRouterBias)
        {
            _biasAdd.Record(cmdBuf, _state.MoeRouterLogits!, routerBias, seqLen, numE);
            BarrierComputeToCompute(cmdBuf);
        }

        // 3. Top-k softmax: writes MoeTopkIndices (int) and MoeTopkWeights.
        if (gptOssMoe is { SoftmaxAfterTopK: true })
        {
            _gptOss!.RecordTopKRawSoftmax(cmdBuf, _state.MoeRouterLogits!, _state.MoeTopkIndices!,
                _state.MoeTopkWeights!, seqLen, numE, topK);
        }
        else if (moeW.SigmoidGating)
        {
            // DeepSeek-V3 / GLM-4.7-Flash: sigmoid scores, selection bias, renorm + scale (#742).
            _moeTopkSigmoid!.Record(cmdBuf,
                _state.MoeRouterLogits!, moeW.SelectionBias!, _state.MoeTopkIndices!, _state.MoeTopkWeights!,
                seqLen: seqLen, numExperts: numE, k: topK,
                normTopKProb: moeW.NormTopKProb, weightsScale: moeW.WeightsScale);
        }
        else
        {
            _moeTopkSoftmax!.Record(cmdBuf,
                _state.MoeRouterLogits!, _state.MoeTopkIndices!, _state.MoeTopkWeights!,
                seqLen: seqLen, numExperts: numE, k: topK, normTopKProb: moeW.NormTopKProb);
        }
        // Broadcast (compute) reads NormOutput, writes MoeExpandedInput; the
        // indexed matmul downstream reads MoeExpandedInput plus topk
        // indices/weights. A single compute→compute barrier covers both
        // RMSNorm-output → broadcast-read on NormOutput and topk-write →
        // matmul-read on the indices/weights.
        BarrierComputeToCompute(cmdBuf);
        if (_currentLora is not null && LoraMut == LoraMutantVk.RouterAfterTopk)   // mutant: the delta lands after the selection was made
            MaybeApplyLoraDelta(cmdBuf, layer, "mlp.gate", _state.NormOutput, _state.MoeRouterLogits!, seqLen, hidden, numE);
        if (RoutingTap is not null) RecordRoutingTapCopy(cmdBuf, layer, seqLen, topK);   // test seam: this layer's selection, copied out before the next layer overwrites it
        ProfSample("moe_router_topk");
        DpStamp(cmdBuf, DpCatMoeRoute);

        // 4. Broadcast NormOutput[seqLen, hidden] → MoeExpandedInput[seqLen*topK, hidden].
        //    Each token's row gets replicated topK times so each (t, slot)
        //    shares the same input but consumes a different expert. One
        //    compute dispatch replaces the seqLen × topK loop of
        //    vkCmdCopyBuffer regions the previous implementation issued —
        //    same math, no transfer↔compute stage transition, dispatch
        //    count drops from O(seqLen·topK) to 1 per MoE layer.
        bool q41v2 = !ternLayer && !mmvqArm && CanUseGroupedQ4_1V2(moeW, seqLen, hidden, interm);
        if (!(mmvqArm && mmvqXDiv && !_loraExpertsHere) && !q41v2)   // the indexed LoRA deltas read the F32 expanded input
        {
            _moeBroadcast!.Record(cmdBuf,
                _state.NormOutput, _state.MoeExpandedInput!,
                seqLen: seqLen, topK: topK, hidden: hidden);
            BarrierComputeToCompute(cmdBuf);
            ProfSample("moe_broadcast");
        }

        if (!ternLayer && CanUseGroupedF16Moe(moeW, hidden, interm))
        {
            RecordMoeGroupedF16Layer(cmdBuf, moeW, expandedRows, hidden, interm, numE);
        }
        else if (mmvqArm)
        {
            GenericMoeMmvqLayerCount++;
            RecordGenericMoeMmvqExperts(cmdBuf, layer, moeW, hidden, interm, numE, topK, expandedRows, mmvqXDiv);
        }
        else if (q41v2)
        {
            GroupedMoeDispatchCount++;
            GroupedMoeQ4_1V2DispatchCount++;
            RecordGroupedQ4_1V2Experts(cmdBuf, moeW, hidden, interm, numE, topK, expandedRows);
        }
        else if (!ternLayer && CanUseGroupedQuantMoe(moeW, seqLen, hidden, interm))
        {
            GroupedMoeDispatchCount++;
            if (moeW.W1DeviceQuantType == QuantType.MXFP4) GroupedMoeMxfp4DispatchCount++;
            RecordGroupedQuantMoeExperts(cmdBuf, moeW, hidden, interm, numE, expandedRows);
        }
        else
        {
            if (seqLen < 16) GenericMoeScalarDecodeLayerCount++;
            GenericMoeScalarLayerCount++;
            // 5. Indexed expert matmuls: gate (W1) and up (W3) project the
            //    expanded input through the experts selected by topk indices.
            RecordMoeIndexedMatmul(cmdBuf,
                moeW.W1Bank, _state.MoeExpandedInput!, _state.MoeTopkIndices!, _state.MoeGateInter!,
                moeW.W1DeviceQuantType,
                m: interm, k: hidden, n: expandedRows, numExperts: numE, expertScale: moeW.W1Scale);
            RecordMoeIndexedMatmul(cmdBuf,
                moeW.W3Bank, _state.MoeExpandedInput!, _state.MoeTopkIndices!, _state.MoeUpInter!,
                moeW.W3DeviceQuantType,
                m: interm, k: hidden, n: expandedRows, numExperts: numE, expertScale: moeW.W3Scale);
            if (ternLayer)
                RecordTernExpertPass(cmdBuf, tern!, _state.NormOutput, seqLen, topK, expandedRows, hidden, interm, numE, xDiv: topK, projs: 0b011);
            BarrierComputeToCompute(cmdBuf);
            ProfSample("moe_gateup_scalar");
            if (gptOssMoe is not null && !_gptOssDbg.NoExpertBias)
            {
                if (gptOssMoe.GateBias is { } gb)
                    _gptOss!.RecordExpertBiasAdd(cmdBuf, _state.MoeGateInter!, gb, _state.MoeTopkIndices!, expandedRows, interm, numE);
                if (gptOssMoe.UpBias is { } ub)
                    _gptOss!.RecordExpertBiasAdd(cmdBuf, _state.MoeUpInter!, ub, _state.MoeTopkIndices!, expandedRows, interm, numE);
                BarrierComputeToCompute(cmdBuf);
            }
            MaybeApplyMoeIndexedLoraDeltas(cmdBuf, layer, "gate_proj",
                _state.MoeExpandedInput!, _state.MoeTopkIndices!, _state.MoeGateInter!,
                rows: expandedRows, inputDim: hidden, outputDim: interm, numExperts: numE, arm: "scalar");
            MaybeApplyMoeIndexedLoraDeltas(cmdBuf, layer, "up_proj",
                _state.MoeExpandedInput!, _state.MoeTopkIndices!, _state.MoeUpInter!,
                rows: expandedRows, inputDim: hidden, outputDim: interm, numExperts: numE, arm: "scalar");
            if (_currentLora is not null)
                BarrierComputeToCompute(cmdBuf);

            // 6. SwiGLU pointwise: silu(gate) * up (gpt-oss: clamped swiglu_oai).
            if (gptOssMoe is { UseSwiGluOai: true } && !_gptOssDbg.PlainSwiGlu)
                _gptOss!.RecordSwiGluOai(cmdBuf, _state.MoeGateInter!, _state.MoeUpInter!, _state.MoeSiluInter!,
                    expandedRows * interm);
            else
                _swiglu.Record(cmdBuf, _state.MoeGateInter!, _state.MoeUpInter!, _state.MoeSiluInter!,
                    n: expandedRows * interm);
            BarrierComputeToCompute(cmdBuf);
            ProfSample("moe_act");

            // 7. Indexed down matmul (W2): silu_intermediate → MoeDownRows.
            RecordMoeIndexedMatmul(cmdBuf,
                moeW.W2Bank, _state.MoeSiluInter!, _state.MoeTopkIndices!, _state.MoeDownRows!,
                moeW.W2DeviceQuantType,
                m: hidden, k: interm, n: expandedRows, numExperts: numE, expertScale: moeW.W2Scale);
            if (ternLayer)
                RecordTernExpertPass(cmdBuf, tern!, _state.MoeSiluInter!, expandedRows, topK, expandedRows, interm, hidden, numE, xDiv: 1, projs: 0b100);
            BarrierComputeToCompute(cmdBuf);
            ProfSample("moe_down_scalar");
            if (gptOssMoe?.DownBias is { } db && !_gptOssDbg.NoExpertBias)
            {
                // Per-expert down bias joins each (token, slot) row BEFORE the routing-weight scatter.
                _gptOss!.RecordExpertBiasAdd(cmdBuf, _state.MoeDownRows!, db, _state.MoeTopkIndices!, expandedRows, hidden, numE);
                BarrierComputeToCompute(cmdBuf);
            }
            MaybeApplyMoeIndexedLoraDeltas(cmdBuf, layer, "down_proj",
                _state.MoeSiluInter!, _state.MoeTopkIndices!, _state.MoeDownRows!,
                rows: expandedRows, inputDim: interm, outputDim: hidden, numExperts: numE, arm: "scalar");
            if (_currentLora is not null)
                BarrierComputeToCompute(cmdBuf);
        }

        // 8. Weighted scatter: combine each token's topK expert outputs into
        //    NormOutput, scaled by the routing weights.
        _moeWeightedScatter!.Record(cmdBuf,
            _state.MoeDownRows!, _state.MoeTopkWeights!, _state.NormOutput,
            seqLen: seqLen, topK: topK, hiddenSize: hidden);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("moe_scatter");
        DpStamp(cmdBuf, DpCatMoeExperts);

        // 9. Shared-expert branch (DeepSeek-V2/V3 ungated). Each shared expert
        //    runs a dense SwiGLU MLP on the per-token hidden state and the
        //    outputs are summed into the routed result. Skipped when the
        //    layer has no shared experts (Mixtral / Qwen3-MoE without shared).
        if (moeW.NumSharedExperts > 0)
        {
            RecordMoeSharedExperts(cmdBuf, layer, moeW, lw.FfnNormWeight, seqLen, hidden, eps);
        }
    }

    /// <summary>
    /// Packed-ternary overwrite pass for one MoE layer (#1706 S3). Quantizes <paramref name="input"/> (<paramref name="inputRows"/> rows of
    /// <paramref name="k"/>) to Q8_1 into the MoE scratch, then for each projection in <paramref name="projs"/> (bit 0 gate, 1 up, 2 down) that has
    /// ternary experts runs the indexed kernel, which rewrites only the (token, slot) cells whose expert is ternary for that projection (the
    /// original-format kernel already wrote every other cell). <paramref name="xDiv"/> maps an expanded row to its activation row.
    /// Barriers: the base kernels' writes are ordered before the overwrite (WAW), and the quantize before the matmuls (RAW).
    /// </summary>
    private void RecordTernExpertPass(nint cmdBuf, VulkanTernMoeLayer tern, VulkanDevice.Buffer input, int inputRows, int topK, int expandedRows,
        int k, int m, int numE, int xDiv, int projs)
    {
        bool any = false;
        for (int p = 0; p < 3; p++) any |= (projs & (1 << p)) != 0 && tern.Bank[p] is not null;
        if (!any) return;
        BarrierComputeToCompute(cmdBuf);
        _quantizeQ8_1Rows!.Record(cmdBuf, input, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!, n: inputRows, k: k);
        BarrierComputeToCompute(cmdBuf);
        for (int p = 0; p < 3; p++)
        {
            if ((projs & (1 << p)) == 0 || tern.Bank[p] is not { } bank) continue;
            var y = p == 0 ? _state.MoeGateInter! : p == 1 ? _state.MoeUpInter! : _state.MoeDownRows!;
            _matmulTern!.RecordIndexed(cmdBuf, bank, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!, _state.MoeTopkIndices!, tern.Slot[p]!, y,
                m: m, k: k, n: expandedRows, numExperts: numE, xDiv: xDiv);
            TernIndexedDispatchCount++;
        }
    }

    /// <summary><c>DOTLLM_VK_MOE_DECODE_FUSED=0</c> disables <see cref="TryRecordMoeLayerDecodeFused"/> (A/B, bisection; settable for tests).</summary>
    internal static bool MoeDecodeFusedEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_DECODE_FUSED") != "0";

    /// <summary>
    /// One-token MoE layer with an ungated shared expert (Flint, GLM-4.5-Air / glm4moe, DeepSeek-style) on the indexed MMVQ kernels, scheduled
    /// so the shared expert rides in the routed path's barrier intervals and its result, the routed combine and the FFN residual add land in one
    /// final dispatch (#1161; generalised past Flint in #1614). Returns false (nothing recorded) when the layer does not qualify; on true,
    /// <c>AddScratch</c> holds <c>Residual + routed + shared</c> and the caller skips its residual add.
    /// </summary>
    /// <remarks>
    /// <para>The routed gate / up and the shared gate / up read the same Q8_1 quantisation of the normalised row (one row, so the dense and
    /// per-row quantize layouts coincide); the per-op math is unchanged. 20 dispatches / ~16 barriers per layer become 13 / 7.</para>
    /// <para>Two arms added for glm4moe (#1614): (a) a routed gate / up bank without an xDiv shader (Q8_0) gets the row broadcast + quantised into
    /// the routed scratch inside the router / top-k epochs (2 extra dispatches, no extra barrier); (b) a shared down projection without an MMVQ
    /// decode kernel (REAP's Q5_1 <c>ffn_down_shexp</c> on 24 of 46 layers) runs through <see cref="RecordMatmul"/> on the F32 SwiGLU output
    /// the fused activation kernel writes anyway. Both keep the single combine dispatch.</para>
    /// <para><c>DOTLLM_VK_MOE_DECODE_FUSED=0</c> disables.</para>
    /// </remarks>
    private bool TryRecordMoeLayerDecodeFused(nint cmdBuf, VulkanWeights.MoeLayerBuffers moeW, in VulkanWeights.LayerBuffers lw, int seqLen, float eps)
    {
        int hidden = moeW.HiddenSize, interm = moeW.IntermediateSize, numE = moeW.NumExperts, topK = moeW.NumExpertsPerTok;
        int sharedI = moeW.SharedIntermediateSize;
        // Architectures with a real-model parity check on this chain: Flint (#1161) and glm4moe (#1614, REAP-82B IQ4_XS). DeepSeek-V2 /
        // GLM-4.7-Flash meet the same shape; add them here once one passes (`Glm4MoeVulkanParityTests.DecodeFused_*` is the template).
        if (Config.Architecture is not (DotLLM.Core.Configuration.Architecture.Flint or DotLLM.Core.Configuration.Architecture.Glm4Moe)) return false;
        if (!MoeDecodeFusedEnabled || seqLen != 1 || moeW.GptOss is not null || moeW.NumSharedExperts != 1 || moeW.SharedExpertGate is not null
            || _loraMoeHere || _residualScale != 1.0f || lw.PostFfnNormWeight is not null || lw.Gemma4 is not null
            || moeW.GateDeviceQuantType != QuantType.F32)
            return false;
        if (_moeScatterResidual is null || _rmsnormQuantQ8Fused is null || _swigluQuantQ8Fused is null || _quantizeQ8_1 is null
            || !GenericMoeFuseEnabled || _gmSwiGluQuant is null || (interm % 32) != 0 || (sharedI % 32) != 0)
            return false;
        if (CanUseGroupedF16Moe(moeW, hidden, interm) || CanUseGroupedQuantMoe(moeW, seqLen, hidden, interm)
            || !CanUseGenericMoeMmvq(moeW, seqLen, hidden, interm, out bool xDiv))
            return false;
        // Q8_0 gate / up banks have no xDiv shader: the row is broadcast to its topK slots and quantised into the routed scratch (arm a).
        if (!xDiv && (_moeBroadcast is null || _quantizeQ8_1Rows is null || _state.MoeExpandedInput is null))
            return false;
        _mmvqGroupScratch[0] = new(moeW.SharedW1![0], moeW.SharedW1DeviceQuantType, _state.MoeSharedGate!, sharedI);
        _mmvqGroupScratch[1] = new(moeW.SharedW3![0], moeW.SharedW3DeviceQuantType, _state.MoeSharedUp!, sharedI);
        var sharedGateUp = _mmvqGroupScratch.AsSpan(0, 2);
        if (QuantizeQ8_1Kernel.PackedBytes(sharedI) > _state.Q8_1Xq!.Size || QuantizeQ8_1Kernel.ScaleBytes(sharedI) > _state.Q8_1Xds!.Size)
            return false;
        // Shared gate / up: read the shared Q8_1 quantisation when both have an MMVQ decode kernel; otherwise (arm c: K-quant shared experts on
        // AMD, where the dense K-quant MMVQ is off by policy, #574/#576, so REAP's Q5_K shared gate/up take the coalesced F32-in GEMV) record them
        // through RecordMatmul on the F32 normalised row. A mix (one MMVQ, one not) would make RecordMatmul re-quantise into the shared scratch
        // under the group's reads (#949), so it is refused.
        bool sharedGateUpShared = CanShareMmvqQuant(hidden, 1, sharedGateUp);
        if (!sharedGateUpShared && (HasMmvqDecodeKernel(moeW.SharedW1DeviceQuantType, hidden) || HasMmvqDecodeKernel(moeW.SharedW3DeviceQuantType, hidden)))
            return false;
        // Shared down: the MMVQ GEMV over the fused activation's Q8_1 output when the type has one, else RecordMatmul over its F32 output (arm b).
        bool sharedDownMmvq = HasMmvqDecodeKernel(moeW.SharedW2DeviceQuantType, sharedI);
        var xq = _state.Q8_1Xq!;
        var xds = _state.Q8_1Xds!;

        // 1. Normalised row (F32, for the router) and its Q8_1 quantisation (for every expert GEMV that reads it).
        _rmsnormQuantQ8Fused.Record(cmdBuf, _state.HiddenState, lw.FfnNormWeight, _state.NormOutput, xq, xds, hidden, eps);
        BarrierComputeToCompute(cmdBuf);

        // 2. Router logits; shared gate / up; (arm a) the row broadcast to its topK slots.
        RecordMatmul(cmdBuf, moeW.Gate, moeW.GateDeviceQuantType, _state.NormOutput, _state.MoeRouterLogits!, outputDim: numE, inputDim: hidden, seqLen: 1);
        if (sharedGateUpShared)
            RecordMmvqGroupGemvs(cmdBuf, hidden, sharedGateUp);
        else
        {
            RecordMatmul(cmdBuf, moeW.SharedW1![0], moeW.SharedW1DeviceQuantType, _state.NormOutput, _state.MoeSharedGate!, outputDim: sharedI, inputDim: hidden, seqLen: 1);
            RecordMatmul(cmdBuf, moeW.SharedW3![0], moeW.SharedW3DeviceQuantType, _state.NormOutput, _state.MoeSharedUp!, outputDim: sharedI, inputDim: hidden, seqLen: 1);
        }
        if (!xDiv)
            _moeBroadcast!.Record(cmdBuf, _state.NormOutput, _state.MoeExpandedInput!, seqLen: 1, topK: topK, hidden: hidden);
        BarrierComputeToCompute(cmdBuf);
        // #2143: the router delta joins the raw logits before the top-k (the only MoE LoRA site this fused layer carries; the delta leaves a barrier behind).
        if (_currentLora is not null && LoraMut != LoraMutantVk.RouterAfterTopk && LoraMut != LoraMutantVk.SkipRouting)
            MaybeApplyLoraDelta(cmdBuf, LoraMut == LoraMutantVk.WrongLayer ? _loraMoeLayer ^ 1 : _loraMoeLayer, "mlp.gate", _state.NormOutput, _state.MoeRouterLogits!, 1, hidden, numE);

        // 3. Top-k; (arm a) quantise the broadcast rows into the routed scratch.
        if (moeW.SigmoidGating)
            _moeTopkSigmoid!.Record(cmdBuf, _state.MoeRouterLogits!, moeW.SelectionBias!, _state.MoeTopkIndices!, _state.MoeTopkWeights!,
                seqLen: 1, numExperts: numE, k: topK, normTopKProb: moeW.NormTopKProb, weightsScale: moeW.WeightsScale);
        else
            _moeTopkSoftmax!.Record(cmdBuf, _state.MoeRouterLogits!, _state.MoeTopkIndices!, _state.MoeTopkWeights!,
                seqLen: 1, numExperts: numE, k: topK, normTopKProb: moeW.NormTopKProb);
        if (!xDiv)
            _quantizeQ8_1Rows!.Record(cmdBuf, _state.MoeExpandedInput!, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!, n: topK, k: hidden);
        BarrierComputeToCompute(cmdBuf);
        if (_currentLora is not null && LoraMut == LoraMutantVk.RouterAfterTopk)   // mutant: the delta lands after the selection was made
            MaybeApplyLoraDelta(cmdBuf, _loraMoeLayer, "mlp.gate", _state.NormOutput, _state.MoeRouterLogits!, 1, hidden, numE);
        if (RoutingTap is not null) RecordRoutingTapCopy(cmdBuf, _loraMoeLayer, 1, topK);
        ProfSample("moe_router_topk");
        DpStamp(cmdBuf, DpCatMoeRoute);

        // 4. Routed gate / up: the single row broadcast to its slots, read from the shared quantisation (xDiv) or the routed scratch (arm a).
        if (xDiv)
        {
            RecordGenericMoeMmvqProjection(cmdBuf, moeW.W1DeviceQuantType, moeW.W1Bank, _state.MoeGateInter!, null, interm, hidden, topK, numE, topK, xq, xds);
            RecordGenericMoeMmvqProjection(cmdBuf, moeW.W3DeviceQuantType, moeW.W3Bank, _state.MoeUpInter!, null, interm, hidden, topK, numE, topK, xq, xds);
        }
        else
        {
            RecordGenericMoeMmvqProjection(cmdBuf, moeW.W1DeviceQuantType, moeW.W1Bank, _state.MoeGateInter!, null, interm, hidden, topK, numE, 1);
            RecordGenericMoeMmvqProjection(cmdBuf, moeW.W3DeviceQuantType, moeW.W3Bank, _state.MoeUpInter!, null, interm, hidden, topK, numE, 1);
        }
        BarrierComputeToCompute(cmdBuf);

        // 5. Routed SwiGLU into the routed Q8_1 scratch (its gate / up reads finished above); shared SwiGLU into the dense one.
        _gmSwiGluQuant.Record(cmdBuf, _state.MoeGateInter!, _state.MoeUpInter!, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!, topK * interm, false);
        _swigluQuantQ8Fused.Record(cmdBuf, _state.MoeSharedGate!, _state.MoeSharedUp!, _state.MoeSharedSilu!, xq, xds, sharedI);
        BarrierComputeToCompute(cmdBuf);

        // 6. Routed down; shared down (MMVQ over the Q8_1 scratch, or arm b: RecordMatmul over the F32 SwiGLU output).
        RecordGenericMoeMmvqProjection(cmdBuf, moeW.W2DeviceQuantType, moeW.W2Bank, _state.MoeDownRows!, null, hidden, interm, topK, numE, 1);
        if (sharedDownMmvq)
            RecordMmvqGemvPreQuantized(cmdBuf, moeW.SharedW2![0], moeW.SharedW2DeviceQuantType, _state.MoeSharedSumA!, hidden, sharedI);
        else
            RecordMatmul(cmdBuf, moeW.SharedW2![0], moeW.SharedW2DeviceQuantType, _state.MoeSharedSilu!, _state.MoeSharedSumA!,
                outputDim: hidden, inputDim: sharedI, seqLen: 1);
        BarrierComputeToCompute(cmdBuf);

        // 7. AddScratch = Residual + (routed combine + shared).
        Span<nint> bufs = stackalloc nint[5]
        {
            _state.MoeDownRows!.Handle, _state.MoeTopkWeights!.Handle, _state.Residual.Handle, _state.MoeSharedSumA!.Handle, _state.AddScratch.Handle,
        };
        Span<uint> pc = stackalloc uint[3] { (uint)hidden, (uint)hidden, (uint)topK };
        _moeScatterResidual.Record(cmdBuf, bufs, pc, (uint)((hidden + 255) / 256));
        GenericMoeDecodeFusedCount++;
        DpStamp(cmdBuf, DpCatMoeExperts);
        return true;
    }

    /// <summary>MoE layers recorded by <see cref="TryRecordMoeLayerDecodeFused"/> (test hook).</summary>
    internal long GenericMoeDecodeFusedCount { get; private set; }

    private static readonly int? GroupedMoeMinTokensEnv =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_GROUPED_MIN_TOKENS"), out int gmt) && gmt > 0 ? gmt : null;

    /// <summary>
    /// Smallest row count that takes the expert-grouped coopmat path. Explicit <c>DOTLLM_VK_MOE_GROUPED_MIN_TOKENS</c> wins; otherwise 16 when the decode
    /// MMVQ arm is unavailable (grouped GEMM tiles are 16 rows wide) and <see cref="GenericMoeMmvqMaxRows"/> + 1 when it is: measured on this box (#912), the
    /// arm wins up to ~4 rows and the grouped GEMM wins from ~5 (gpt-oss-20b p8 54.9 vs 58.6 ms, GLM-4.7-Flash p4 112 vs 120 ms).
    /// </summary>
    internal int EffGroupedMoeMinTokens =>
        GroupedMoeMinTokensEnv ?? (GenericMoeMmvqAvailable && GenericMoeMmvqEnabled ? Math.Min(16, GenericMoeMmvqMaxRows + 1) : 16);

    private bool GroupedQuantBankSupported(QuantType qt, int k)
        => qt switch
        {
            QuantType.Q4_K => _grpQ4K is not null && (k % MoeGroupedMatmulKQuantCoopmatKernel.KGroup) == 0,
            QuantType.Q5_K => _grpQ5K is not null && (k % MoeGroupedMatmulKQuantCoopmatKernel.KGroup) == 0,
            QuantType.Q6_K => _grpQ6K is not null && (k % MoeGroupedMatmulKQuantCoopmatKernel.KGroup) == 0,
            QuantType.Q8_0 => _grpQ8_0 is not null && (k % MoeGroupedMatmulLegacyQuantCoopmatKernel.KGroup) == 0,
            QuantType.MXFP4 => _grpMxfp4 is not null && (k % MoeGroupedMatmulLegacyQuantCoopmatKernel.KGroup) == 0,
            QuantType.NVFP4 => _grpNvfp4 is not null && (k % MoeGroupedMatmulLegacyQuantCoopmatKernel.KGroup) == 0,
            _ => MoeIqFormats.FromQuantizationType(qt) is { } f && _grpIq.TryGetValue(f, out var gk) && (k % gk.KGroup) == 0,
        };

    /// <summary>
    /// Whether this MoE layer can use the expert-grouped coopmat prefill (#789): every routed bank is a packed K-quant / Q8_0 / MXFP4 type with a grouped
    /// kernel and a 256 / 64 aligned contraction dim, no LoRA is active (the indexed LoRA deltas are not grouped), and per-expert biases (gpt-oss) only
    /// when the bank is MXFP4 (the only grouped shader with a bias epilogue). Decode (S below the min-token gate) keeps the indexed MMVQ kernels.
    /// </summary>
    private bool CanUseGroupedQuantMoe(in VulkanWeights.MoeLayerBuffers moeW, int seqLen, int hidden, int interm)
    {
        if (!GroupedMoeEnabled || seqLen < EffGroupedMoeMinTokens || _loraExpertsHere) return false;
        if (_grpTileList is null || _moeExpertOffsets is null || _moeExpandGroupByExpert is null || _moeUngroupScatter is null) return false;
        if (_state.MoeGroupDispatchArgs is null || _state.MoeGroupedHidden is null || _state.MoePermutation is null
            || _state.MoeGroupedGateInter is null || _state.MoeGroupedUpInter is null) return false;
        if (!GroupedQuantBankSupported(moeW.W1DeviceQuantType, hidden)
            || !GroupedQuantBankSupported(moeW.W3DeviceQuantType, hidden)
            || !GroupedQuantBankSupported(moeW.W2DeviceQuantType, interm)) return false;
        if (moeW.GptOss is { } g && !_gptOssDbg.NoExpertBias)
        {
            if (g.GateBias is not null && moeW.W1DeviceQuantType != QuantType.MXFP4) return false;
            if (g.UpBias is not null && moeW.W3DeviceQuantType != QuantType.MXFP4) return false;
            if (g.DownBias is not null && moeW.W2DeviceQuantType != QuantType.MXFP4) return false;
        }
        return true;
    }

    /// <summary>Whether a routed bank of type <paramref name="qt"/> with contraction dim <paramref name="k"/> has a generic decode MMVQ kernel; <paramref name="xDiv"/> = it reads a broadcast activation row.</summary>
    private bool GenericMoeMmvqBankSupported(QuantType qt, int k, out bool xDiv)
    {
        xDiv = qt != QuantType.Q8_0;
        return qt switch
        {
            QuantType.Q4_K => _gmMmvqQ4K is not null && (k % 256) == 0,
            QuantType.Q5_K => _gmMmvqQ5K is not null && (k % 256) == 0,
            QuantType.Q6_K => _gmMmvqQ6K is not null && (k % 256) == 0,
            QuantType.Q8_0 => _gmMmvqQ8_0 is not null && (k % 32) == 0,
            QuantType.MXFP4 => _gmMmvqMxfp4 is not null && (k % 32) == 0,
            _ => GenericMoeMmvqIqSupported(qt, k, out xDiv),
        };
    }

    /// <summary>
    /// Whether this MoE layer's routed experts can run on the indexed dp4a MMVQ decode kernels (#912): row count within
    /// <see cref="GenericMoeMmvqMaxRows"/>, no LoRA (the indexed LoRA deltas read the F32 expanded input), the Q8_1 row quantizer + scratch exist, and
    /// every bank (gate, up, down) is a packed type with a kernel. <paramref name="xDiv"/> = the gate/up kernels read one quantized row per token
    /// (broadcast to its topK slots) instead of an expanded copy; false when a Q8_0 gate/up bank (no xDiv shader) forces the expanded input.
    /// </summary>
    private bool CanUseGenericMoeMmvq(in VulkanWeights.MoeLayerBuffers moeW, int seqLen, int hidden, int interm, out bool xDiv)
    {
        xDiv = false;
        // The enable switch is a perf A/B knob that selects the scalar indexed kernels instead: it must never strand a bank that has no scalar kernel (the codebook IQ
        // formats, Q3_K, Q2_0), adapter or not, so such a layer keeps this arm (#2143; it used to throw at decode with the switch off even without LoRA).
        if (!GenericMoeMmvqEnabled && !LacksScalarIndexedKernel(moeW)) return false;
        // Above 15 rows the grouped coopmat GEMM (or the scalar indexed kernel) is faster, but IQ-family / Q4_0 / Q4_1 banks have no scalar
        // indexed kernel: on a device without the grouped kernels (no wave64 coopmat, e.g. Arc) the MMVQ arm is their only path (#1171).
        // The same holds for a layer whose routed experts carry LoRA (#2143): the grouped arms are off for it, so a bank without a scalar kernel
        // stays on this arm at any row count. The Q8_1 scratch is sized per forward for seqLen * topK rows, so any row count fits.
        if (seqLen > 15 && !HasIqFormatBank(moeW) && !(_loraExpertsHere && LacksScalarIndexedKernel(moeW))) return false;
        if (_quantizeQ8_1Rows is null || _state.MoeQ8_1Xq is null || _state.MoeQ8_1Xds is null) return false;
        if (!GenericMoeMmvqBankSupported(moeW.W1DeviceQuantType, hidden, out bool d1)
            || !GenericMoeMmvqBankSupported(moeW.W3DeviceQuantType, hidden, out bool d3)
            || !GenericMoeMmvqBankSupported(moeW.W2DeviceQuantType, interm, out _)) return false;
        xDiv = d1 && d3;
        return true;
    }

    /// <summary>Whether every routed bank of the layer has an indexed MMVQ kernel on this model (the switch aside: it never strands a bank without a scalar kernel).</summary>
    private bool IndexedMmvqServes(in VulkanWeights.MoeLayerBuffers moeW)
        => _quantizeQ8_1Rows is not null
        && GenericMoeMmvqBankSupported(moeW.W1DeviceQuantType, moeW.HiddenSize, out _)
        && GenericMoeMmvqBankSupported(moeW.W3DeviceQuantType, moeW.HiddenSize, out _)
        && GenericMoeMmvqBankSupported(moeW.W2DeviceQuantType, moeW.IntermediateSize, out _);

    private bool LacksScalarIndexedKernel(in VulkanWeights.MoeLayerBuffers moeW)
        => !ScalarIndexedKernelExists(moeW.W1DeviceQuantType) || !ScalarIndexedKernelExists(moeW.W2DeviceQuantType) || !ScalarIndexedKernelExists(moeW.W3DeviceQuantType)
        || !ScalarIndexedOffsetsFit(moeW);

    /// <summary>
    /// The F32 and F16 scalar indexed kernels (<c>moe_indexed_matmul_f32/_f16.comp</c>) address the bank by a u32 ELEMENT offset
    /// (<c>expert * M * K + m * K + k</c>), so a bank of more than 2^32 elements would wrap and read another expert's weights. Such a bank does not count as served by
    /// the scalar arm (#2143); the block-quantised kernels index blocks, 32 or more elements each, and are not limited here.
    /// </summary>
    internal static bool ScalarIndexedOffsetsFit(QuantizationType qt, long numExperts, long m, long k)
        => qt is not (QuantizationType.F32 or QuantizationType.F16) || numExperts * m * k <= (long)uint.MaxValue + 1;   // largest element index 2^32 - 1

    private static bool ScalarIndexedOffsetsFit(in VulkanWeights.MoeLayerBuffers moeW)
        => ScalarIndexedOffsetsFit(moeW.W1DeviceQuantType, moeW.NumExperts, moeW.IntermediateSize, moeW.HiddenSize)
        && ScalarIndexedOffsetsFit(moeW.W3DeviceQuantType, moeW.NumExperts, moeW.IntermediateSize, moeW.HiddenSize)
        && ScalarIndexedOffsetsFit(moeW.W2DeviceQuantType, moeW.NumExperts, moeW.HiddenSize, moeW.IntermediateSize);

    /// <summary>
    /// Whether <see cref="RecordMoeIndexedMatmul"/> can serve a routed bank of type <paramref name="qt"/> on this model (the scalar arm every expert-LoRA layer above the
    /// MMVQ row limit falls to). MXFP4's scalar kernel lives in the gpt-oss kernel set, so a non-gpt-oss MXFP4 bank counts as MMVQ-only.
    /// </summary>
    private bool ScalarIndexedKernelExists(QuantType qt) => qt switch
    {
        QuantType.F32 or QuantType.Q8_0 or QuantType.Q4_K or QuantType.Q5_K or QuantType.Q6_K => true,
        QuantType.F16 => _moeIndexedMatmulF16 is not null,
        QuantType.Q4_0 => _moeIndexedMatmulQ4_0 is not null,
        QuantType.Q4_1 => _moeIndexedMatmulQ4_1 is not null,
        QuantType.MXFP4 => _gptOss is not null,
        QuantType.NVFP4 => _moeIndexedNvfp4 is not null,
        _ => false,
    };

    /// <summary>
    /// Test seam (#2143): disposes and drops every generic-MoE MMVQ kernel, as on a model loaded with <c>DOTLLM_VK_MOE_MMVQ=0</c> or whose MMVQ blobs failed to build
    /// (the banks stay packed: the loader keeps IQ-family banks packed on any integer-dot device). Lets a test separate "MMVQ unavailable" from the perf switch.
    /// </summary>
    internal void DropGenericMoeMmvqKernelsForTest(bool alsoLegacy4BitScalar = false)
    {
        if (alsoLegacy4BitScalar)   // the position of a bank with no scalar kernel at all (codebook IQ, Q3_K, Q2_0), emulated on Q4_0 / Q4_1
        {
            _moeIndexedMatmulQ4_0?.Dispose(); _moeIndexedMatmulQ4_0 = null;
            _moeIndexedMatmulQ4_1?.Dispose(); _moeIndexedMatmulQ4_1 = null;
        }
        _gmMmvqQ4K?.Dispose(); _gmMmvqQ4K = null;
        _gmMmvqQ5K?.Dispose(); _gmMmvqQ5K = null;
        _gmMmvqQ6K?.Dispose(); _gmMmvqQ6K = null;
        _gmMmvqQ8_0?.Dispose(); _gmMmvqQ8_0 = null;
        _gmMmvqMxfp4?.Dispose(); _gmMmvqMxfp4 = null;
        _gmMmvqQ4KMr?.Dispose(); _gmMmvqQ4KMr = null;
        foreach (var k in _gmMmvqIq.Values) k.Dispose();
        _gmMmvqIq.Clear();
        _loraValidated = null;   // admission depends on which kernels exist
    }

    /// <summary>Test seam (#2143): the on-device type of layer <paramref name="layer"/>'s routed gate bank (null for a non-MoE layer), e.g. to tell a packed F16 bank from one the loader widened.</summary>
    internal QuantizationType? RoutedBankDeviceQuantTypeForTest(int layer) => _weights.Layers[layer].Moe?.W1DeviceQuantType;

    /// <summary>Why <see cref="RecordMoeIndexedMatmul"/> has no kernel for a <paramref name="qt"/> bank with contraction <paramref name="k"/>: the two conditions differ (#2143).</summary>
    private string NoScalarIndexedKernelReason(QuantizationType qt, int k)
    {
        bool mmvq = GenericMoeMmvqBankSupported(qt, k, out _);
        string what = mmvq
            ? $"the indexed MMVQ kernel for {qt} exists but was not selected (row count above the MMVQ row limit, or the MMVQ switch off) and no grouped arm was taken"
            : $"no indexed MMVQ kernel for {qt} is available on this model (device without integer dot product, DOTLLM_VK_MOE_MMVQ=0 / DOTLLM_VULKAN_DISABLE_MOE_MMVQ, the blob failed to build, or K={k} off its block granule)";
        return $"{qt} routed-expert banks have no scalar indexed kernel: {what}. Without an adapter the same bank fails here at decode; a prefill of 16+ rows otherwise runs "
            + "only on the grouped coopmat arm, which cannot take an expert adapter's indexed delta.";
    }

    /// <summary>The MoE layer being recorded carries routed-expert LoRA sites (#2143): the expert arms that cannot take the indexed delta (grouped) are off for it. Set around the MoE FFN of each layer.</summary>
    private bool _loraExpertsHere;

    /// <summary>The MoE layer being recorded carries a shared-expert, gate-vector or routed-expert LoRA site: the fused single-token layer (which has only the router delta hook) is off for it.</summary>
    private bool _loraMoeHere;

    /// <summary>Layer index of the MoE layer being recorded (for the router delta inside the fused single-token layer).</summary>
    private int _loraMoeLayer;

    private static bool HasIqFormatBank(in VulkanWeights.MoeLayerBuffers moeW)
        => MoeIqFormats.FromQuantizationType(moeW.W1DeviceQuantType) is not null
        || MoeIqFormats.FromQuantizationType(moeW.W2DeviceQuantType) is not null
        || MoeIqFormats.FromQuantizationType(moeW.W3DeviceQuantType) is not null;

    private bool GenericMoeMmvqIqSupported(QuantType qt, int k, out bool xDiv)
    {
        xDiv = true;
        return MoeIqFormats.FromQuantizationType(qt) is { } f && _gmMmvqIq.TryGetValue(f, out var mk) && (k % mk.GroupSize) == 0;
    }

    private void RecordGenericMoeMmvqProjection(nint cmdBuf, QuantType qt, VulkanDevice.Buffer bank, VulkanDevice.Buffer y, VulkanDevice.Buffer? bias,
        int m, int k, int n, int numE, int xDiv, VulkanDevice.Buffer? xqOverride = null, VulkanDevice.Buffer? xdsOverride = null)
    {
        var xq = xqOverride ?? _state.MoeQ8_1Xq!;
        var xds = xdsOverride ?? _state.MoeQ8_1Xds!;
        var idx = _state.MoeTopkIndices!;
        switch (qt)
        {
            case QuantType.Q4_K:
                if (GenericMoeMrEnabled && _gmMmvqQ4KMr is { } mr && (m % mr.RowsPerGroup) == 0) mr.Record(cmdBuf, bank, xq, xds, idx, y, m, k, n, numE, xDiv);
                else _gmMmvqQ4K!.Record(cmdBuf, bank, xq, xds, idx, y, m, k, n, numE, xDiv);
                break;
            case QuantType.Q5_K: _gmMmvqQ5K!.Record(cmdBuf, bank, xq, xds, idx, y, m, k, n, numE, xDiv); break;
            case QuantType.Q6_K: _gmMmvqQ6K!.Record(cmdBuf, bank, xq, xds, idx, y, m, k, n, numE, xDiv); break;
            case QuantType.Q8_0: _gmMmvqQ8_0!.Record(cmdBuf, bank, xq, xds, idx, y, m, k, n, numE); break;
            case QuantType.MXFP4: _gmMmvqMxfp4!.Record(cmdBuf, bank, xq, xds, idx, y, bias, m, k, n, numE, xDiv); break;
            default:
                if (MoeIqFormats.FromQuantizationType(qt) is { } iqf && _gmMmvqIq.TryGetValue(iqf, out var iqk))
                {
                    iqk.Record(cmdBuf, bank, xq, xds, idx, y, m, k, n, numE, xDiv);
                    break;
                }
                throw new InvalidOperationException($"No generic MoE MMVQ kernel for {qt}.");
        }
    }

    /// <summary>
    /// Routed experts of a generic MoE layer at decode-sized row counts on the indexed dp4a kernels (#912). On entry the Q8_1-quantized
    /// activation is in <c>MoeQ8_1Xq/Xds</c> (one row per token when <paramref name="xDiv"/>, else one per routed row, quantized here from
    /// <c>MoeExpandedInput</c>); on exit <c>MoeDownRows</c> holds the per-routed-row down outputs (gpt-oss down bias included), exactly as the
    /// scalar path leaves them. gpt-oss per-expert biases ride in the MXFP4 kernels' epilogue; other bank types add them with the separate dispatch.
    /// </summary>
    private void RecordGenericMoeMmvqExperts(nint cmdBuf, int layer, in VulkanWeights.MoeLayerBuffers moeW, int hidden, int interm, int numE, int topK, int expandedRows, bool xDiv)
    {
        var g = moeW.GptOss;
        bool bias = g is not null && !_gptOssDbg.NoExpertBias;
        if (!xDiv)
        {
            _quantizeQ8_1Rows!.Record(cmdBuf, _state.MoeExpandedInput!, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!, n: expandedRows, k: hidden);
            BarrierComputeToCompute(cmdBuf);
        }
        int gdDiv = xDiv ? topK : 1;
        var gateBias = bias && moeW.W1DeviceQuantType == QuantType.MXFP4 ? g!.GateBias : null;
        var upBias = bias && moeW.W3DeviceQuantType == QuantType.MXFP4 ? g!.UpBias : null;
        var downBias = bias && moeW.W2DeviceQuantType == QuantType.MXFP4 ? g!.DownBias : null;
        RecordGenericMoeMmvqProjection(cmdBuf, moeW.W1DeviceQuantType, moeW.W1Bank, _state.MoeGateInter!, gateBias, interm, hidden, expandedRows, numE, gdDiv);
        RecordGenericMoeMmvqProjection(cmdBuf, moeW.W3DeviceQuantType, moeW.W3Bank, _state.MoeUpInter!, upBias, interm, hidden, expandedRows, numE, gdDiv);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("moe_gateup_mmvq");
        if (bias)
        {
            // Banks without the in-kernel bias epilogue (non-MXFP4 types never ship with biases today; kept for exactness).
            if (g!.GateBias is { } gb && gateBias is null)
                _gptOss!.RecordExpertBiasAdd(cmdBuf, _state.MoeGateInter!, gb, _state.MoeTopkIndices!, expandedRows, interm, numE);
            if (g.UpBias is { } ub && upBias is null)
                _gptOss!.RecordExpertBiasAdd(cmdBuf, _state.MoeUpInter!, ub, _state.MoeTopkIndices!, expandedRows, interm, numE);
            if ((g.GateBias is not null && gateBias is null) || (g.UpBias is not null && upBias is null))
                BarrierComputeToCompute(cmdBuf);
        }

        bool lora = _loraExpertsHere;
        if (lora)   // #2143: routed-expert LoRA deltas join the gate / up outputs (after the in-kernel bias, as on the scalar arm), reading the F32 expanded input
        {
            MaybeApplyMoeIndexedLoraDeltas(cmdBuf, layer, "gate_proj", _state.MoeExpandedInput!, _state.MoeTopkIndices!, _state.MoeGateInter!,
                rows: expandedRows, inputDim: hidden, outputDim: interm, numExperts: numE, arm: "mmvq");
            MaybeApplyMoeIndexedLoraDeltas(cmdBuf, layer, "up_proj", _state.MoeExpandedInput!, _state.MoeTopkIndices!, _state.MoeUpInter!,
                rows: expandedRows, inputDim: hidden, outputDim: interm, numExperts: numE, arm: "mmvq");
            BarrierComputeToCompute(cmdBuf);
        }
        bool oai = g is { UseSwiGluOai: true } && !_gptOssDbg.PlainSwiGlu;
        if (GenericMoeFuseEnabled && _gmSwiGluQuant is { } fused && (interm % 32) == 0 && !lora)
        {
            // Down input = Q8_1(act(gate, up)) in one dispatch (the F32 activation is not needed: no LoRA on this arm; with LoRA the F32 activation feeds the down delta). The gate/up reads of the
            // scratch finished before the barrier above, so overwriting it is safe.
            fused.Record(cmdBuf, _state.MoeGateInter!, _state.MoeUpInter!, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!, expandedRows * interm, oai);
            BarrierComputeToCompute(cmdBuf);
            ProfSample("moe_act");
        }
        else
        {
            if (oai)
                _gptOss!.RecordSwiGluOai(cmdBuf, _state.MoeGateInter!, _state.MoeUpInter!, _state.MoeSiluInter!, expandedRows * interm);
            else
                _swiglu.Record(cmdBuf, _state.MoeGateInter!, _state.MoeUpInter!, _state.MoeSiluInter!, n: expandedRows * interm);
            BarrierComputeToCompute(cmdBuf);
            ProfSample("moe_act");

            // Down input: re-quantize the activation rows (K = interm) into the same scratch (the gate/up reads completed before the swiglu barrier).
            _quantizeQ8_1Rows!.Record(cmdBuf, _state.MoeSiluInter!, _state.MoeQ8_1Xq!, _state.MoeQ8_1Xds!, n: expandedRows, k: interm);
            BarrierComputeToCompute(cmdBuf);
        }
        RecordGenericMoeMmvqProjection(cmdBuf, moeW.W2DeviceQuantType, moeW.W2Bank, _state.MoeDownRows!, downBias, hidden, interm, expandedRows, numE, 1);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("moe_down_mmvq");
        if (bias && g!.DownBias is { } db && downBias is null)
        {
            _gptOss!.RecordExpertBiasAdd(cmdBuf, _state.MoeDownRows!, db, _state.MoeTopkIndices!, expandedRows, hidden, numE);
            BarrierComputeToCompute(cmdBuf);
        }
        if (lora)
        {
            MaybeApplyMoeIndexedLoraDeltas(cmdBuf, layer, "down_proj", _state.MoeSiluInter!, _state.MoeTopkIndices!, _state.MoeDownRows!,
                rows: expandedRows, inputDim: interm, outputDim: hidden, numExperts: numE, arm: "mmvq");
            BarrierComputeToCompute(cmdBuf);
        }
    }

    /// <summary>Layers that took the grouped Q4_1 v2 path (#1161; test hook).</summary>
    internal long GroupedMoeQ4_1V2DispatchCount { get; private set; }

    /// <summary>
    /// Whether this MoE layer takes the grouped Q4_1 v2 kernels (#1161): the v1 grouped path applies, all three banks are Q4_1, and no
    /// per-expert bias (gpt-oss) is in play.
    /// </summary>
    private bool CanUseGroupedQ4_1V2(in VulkanWeights.MoeLayerBuffers moeW, int seqLen, int hidden, int interm)
        => _grpQ4_1V2 is not null && moeW.GptOss is null
        && moeW.W1DeviceQuantType == QuantType.Q4_1 && moeW.W3DeviceQuantType == QuantType.Q4_1 && moeW.W2DeviceQuantType == QuantType.Q4_1
        && (hidden % MoeGroupedQ4_1V2Kernel.KGroup) == 0 && (interm % MoeGroupedQ4_1V2Kernel.KGroup) == 0
        && CanUseGroupedQuantMoe(moeW, seqLen, hidden, interm);

    /// <summary>
    /// Routed experts on the grouped Q4_1 v2 kernels (#1161). On entry <c>NormOutput</c> holds the normalised token rows and the top-k
    /// indices are set; on exit <c>MoeDownRows</c> holds the per-(token, slot) down outputs, as the v1 path leaves them. Rows are grouped by
    /// expert as a permutation only (no copy of the activations); gate/up gather their token rows through it and write the SwiGLU activation
    /// in packed order; the down pass writes each row back to its (token, slot) position.
    /// </summary>
    private void RecordGroupedQ4_1V2Experts(nint cmdBuf, in VulkanWeights.MoeLayerBuffers moeW, int hidden, int interm, int numE, int topK, int expandedRows)
    {
        _moeExpertOffsets!.Record(cmdBuf, _state.MoeTopkIndices!, _state.MoeExpertCounts!, _state.MoeExpertOffsets!, _state.MoeExpertCounters!,
            rows: expandedRows, numExperts: numE);
        BarrierComputeToCompute(cmdBuf);
        // hidden: 0 = permutation only.
        _moeExpandGroupByExpert!.Record(cmdBuf, _state.NormOutput, _state.MoeTopkIndices!, _state.MoeExpertOffsets!,
            _state.MoeExpertCounters!, _state.MoeGroupedHidden!, _state.MoePermutation!, rows: expandedRows, hidden: 0, numExperts: numE);
        BarrierComputeToCompute(cmdBuf);
        _grpTileList!.Record(cmdBuf, _state.MoeExpertOffsets!, _state.MoeGroupDispatchArgs!, numE,
            MoeGroupedQ4_1V2Kernel.GateUpMTiles(interm), MoeGroupedQ4_1V2Kernel.DownMTiles(hidden), tileRows: MoeGroupedQ4_1V2Kernel.RowTile);
        KernelSupport.ComputeToIndirectAndComputeBarrier(cmdBuf);
        ProfSample("moe_group");

        _grpQ4_1V2!.RecordGateUpIndirect(cmdBuf, moeW.W1Bank, moeW.W3Bank, _state.NormOutput, _state.MoeExpertOffsets!, _state.MoePermutation!,
            _state.MoeSiluInter!, _state.MoeGroupDispatchArgs!, 0, interm, hidden, expandedRows, numE, topK);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("moe_gateup_grouped");

        // The down kernel folds the activation into an F16 operand; Flint's SwiGLU output can exceed 65504 (#1171), so rows are brought
        // under 1024 by an exact power of two first and the kernel multiplies the factor back.
        bool downScaled = RecordRowPow2Downscale(cmdBuf, _state.MoeSiluInter!, expandedRows, interm);
        _grpQ4_1V2.RecordDownIndirect(cmdBuf, moeW.W2Bank, _state.MoeSiluInter!, _state.MoeExpertOffsets!, _state.MoePermutation!,
            _state.MoeDownRows!, downScaled ? _state.MoeRowScale : null, _state.MoeGroupDispatchArgs!, MoeBuildTileListKernel.ArgsStrideBytes,
            hidden, interm, expandedRows, numE);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("moe_down_grouped");
    }

    private void RecordGroupedQuantProjection(nint cmdBuf, QuantType qt, VulkanDevice.Buffer bank, VulkanDevice.Buffer packedIn,
        VulkanDevice.Buffer packedOut, int argsOffset, int m, int k, int rows, int numE, VulkanDevice.Buffer? bias,
        VulkanDevice.Buffer? expertScale = null)
    {
        var offsets = _state.MoeExpertOffsets!;
        var args = _state.MoeGroupDispatchArgs!;
        switch (qt)
        {
            case QuantType.Q4_K: _grpQ4K!.RecordIndirect(cmdBuf, bank, packedIn, offsets, packedOut, args, argsOffset, m, k, rows, numE); break;
            case QuantType.Q5_K: _grpQ5K!.RecordIndirect(cmdBuf, bank, packedIn, offsets, packedOut, args, argsOffset, m, k, rows, numE); break;
            case QuantType.Q6_K: _grpQ6K!.RecordIndirect(cmdBuf, bank, packedIn, offsets, packedOut, args, argsOffset, m, k, rows, numE); break;
            case QuantType.Q8_0:
                _grpQ8_0!.RecordIndirect(cmdBuf, bank, packedIn, offsets, packedOut, _state.MoeTopkWeights!, false, args, argsOffset, m, k, rows, numE); break;
            case QuantType.MXFP4:
                _grpMxfp4!.RecordIndirect(cmdBuf, bank, packedIn, offsets, packedOut, bias ?? _state.MoeTopkWeights!, false, args, argsOffset, m, k, rows, numE,
                    applyBias: bias is not null);
                break;
            case QuantType.NVFP4:
                // #1579: packed bank read in place; ffn_*_exps.scale[expert] multiplies the accumulator in the epilogue.
                _grpNvfp4!.RecordIndirect(cmdBuf, bank, packedIn, offsets, packedOut,
                    expertScale ?? throw new InvalidOperationException("NVFP4 grouped MoE needs its per-expert scale buffer."), true, args, argsOffset, m, k, rows, numE);
                Nvfp4MoeGroupedCount++;
                break;
            default:
                if (MoeIqFormats.FromQuantizationType(qt) is { } iqf && _grpIq.TryGetValue(iqf, out var iqg))
                {
                    iqg.RecordIndirect(cmdBuf, bank, packedIn, offsets, packedOut, args, argsOffset, m, k, rows, numE);
                    break;
                }
                throw new InvalidOperationException($"No grouped MoE kernel for {qt}.");
        }
    }

    /// <summary>
    /// Expert-grouped routed experts for a generic MoE layer (#789). On entry <c>MoeExpandedInput</c> holds the broadcast (token, slot) rows; on exit
    /// <c>MoeDownRows</c> holds the per-routed-row down outputs (gpt-oss down bias included) in the original row order, so the weighted scatter is
    /// unchanged. Rows are sorted by expert once; gate/up run per (expert, 16-row tile) on cooperative matrices with the gpt-oss gate/up bias in the shader
    /// epilogue; the activation (SiLU, or the clamped OAI SwiGLU for gpt-oss) is pointwise so it runs in PACKED order; the down GEMM reads that packed
    /// activation directly and writes into <c>MoeGroupedHidden</c> (the packed input is dead by then); one ungroup restores the (token, slot) order.
    /// </summary>
    private void RecordGroupedQuantMoeExperts(nint cmdBuf, in VulkanWeights.MoeLayerBuffers moeW, int hidden, int interm, int numE, int expandedRows)
    {
        var g = moeW.GptOss;
        bool bias = g is not null && !_gptOssDbg.NoExpertBias;
        _moeExpertOffsets!.Record(cmdBuf, _state.MoeTopkIndices!, _state.MoeExpertCounts!, _state.MoeExpertOffsets!, _state.MoeExpertCounters!,
            rows: expandedRows, numExperts: numE);
        BarrierComputeToCompute(cmdBuf);
        _moeExpandGroupByExpert!.Record(cmdBuf, _state.MoeExpandedInput!, _state.MoeTopkIndices!, _state.MoeExpertOffsets!,
            _state.MoeExpertCounters!, _state.MoeGroupedHidden!, _state.MoePermutation!, rows: expandedRows, hidden: hidden, numExperts: numE);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("moe_group");

        // Tile list: slot 0 = gate/up (m = interm), slot 1 = down (m = hidden); every grouped kernel has a 64-row weight tile and 16 token rows.
        int tilesGateUp = MTilesFor(moeW.W1DeviceQuantType, interm);
        int tilesDown = MTilesFor(moeW.W2DeviceQuantType, hidden);
        _grpTileList!.Record(cmdBuf, _state.MoeExpertOffsets!, _state.MoeGroupDispatchArgs!, numE, tilesGateUp, tilesDown,
            tileRows: MoeBuildTileListKernel.TileRows);
        KernelSupport.ComputeToIndirectAndComputeBarrier(cmdBuf);

        RecordGroupedQuantProjection(cmdBuf, moeW.W1DeviceQuantType, moeW.W1Bank, _state.MoeGroupedHidden!, _state.MoeGroupedGateInter!, 0,
            interm, hidden, expandedRows, numE, bias ? g!.GateBias : null, moeW.W1Scale);
        RecordGroupedQuantProjection(cmdBuf, moeW.W3DeviceQuantType, moeW.W3Bank, _state.MoeGroupedHidden!, _state.MoeGroupedUpInter!, 0,
            interm, hidden, expandedRows, numE, bias ? g!.UpBias : null, moeW.W3Scale);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("moe_gateup_grouped");

        if (g is { UseSwiGluOai: true } && !_gptOssDbg.PlainSwiGlu)
            _gptOss!.RecordSwiGluOai(cmdBuf, _state.MoeGroupedGateInter!, _state.MoeGroupedUpInter!, _state.MoeSiluInter!, expandedRows * interm);
        else
            _swiglu.Record(cmdBuf, _state.MoeGroupedGateInter!, _state.MoeGroupedUpInter!, _state.MoeSiluInter!, n: expandedRows * interm);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("moe_act");

        // The down kernels fold the activation into an F16 operand; Flint's SwiGLU output can exceed 65504 (inf -> NaN token, #1171).
        // The rescale is exact; a per-expert down bias (gpt-oss) would be scaled with the row, so it is skipped there (MXFP4 activations
        // stay far below the F16 range).
        bool downScaled = !(bias && g!.DownBias is not null) && RecordRowPow2Downscale(cmdBuf, _state.MoeSiluInter!, expandedRows, interm);
        RecordGroupedQuantProjection(cmdBuf, moeW.W2DeviceQuantType, moeW.W2Bank, _state.MoeSiluInter!, _state.MoeGroupedHidden!,
            MoeBuildTileListKernel.ArgsStrideBytes, hidden, interm, expandedRows, numE, bias ? g!.DownBias : null, moeW.W2Scale);
        BarrierComputeToCompute(cmdBuf);
        if (downScaled) RecordRowScaleMul(cmdBuf, _state.MoeGroupedHidden!, expandedRows, hidden);
        ProfSample("moe_down_grouped");

        _moeUngroupScatter!.Record(cmdBuf, _state.MoeGroupedHidden!, _state.MoePermutation!, _state.MoeDownRows!, rows: expandedRows, hidden: hidden);
        BarrierComputeToCompute(cmdBuf);
    }

    /// <summary>
    /// Divides each of <paramref name="rows"/> rows of <paramref name="x"/> (width <paramref name="n"/>) by a power of two that brings
    /// max|row| to at most 1024, recording the factor per row in <c>MoeRowScale</c>. Returns false (nothing recorded) when the kernels or the
    /// scale buffer are absent. Pair with <see cref="RecordRowScaleMul"/> on the projected rows.
    /// </summary>
    private bool RecordRowPow2Downscale(nint cmdBuf, VulkanDevice.Buffer x, int rows, int n)
    {
        if (!MoeDownRescaleEnabled || _rowPow2Downscale is null || _rowScaleMul is null || _state.MoeRowScale is null) return false;
        Span<nint> bufs = stackalloc nint[2] { x.Handle, _state.MoeRowScale.Handle };
        Span<uint> pc = stackalloc uint[2] { (uint)rows, (uint)n };
        _rowPow2Downscale.Record(cmdBuf, bufs, pc, (uint)rows);
        BarrierComputeToCompute(cmdBuf);
        return true;
    }

    /// <summary>Multiplies each row of <paramref name="y"/> by its <c>MoeRowScale</c> factor (undoes <see cref="RecordRowPow2Downscale"/>).</summary>
    private void RecordRowScaleMul(nint cmdBuf, VulkanDevice.Buffer y, int rows, int n)
    {
        uint total = (uint)(rows * n);
        Span<nint> bufs = stackalloc nint[2] { y.Handle, _state.MoeRowScale!.Handle };
        Span<uint> pc = stackalloc uint[2] { total, (uint)n };
        _rowScaleMul!.Record(cmdBuf, bufs, pc, (total + 255) / 256);
        BarrierComputeToCompute(cmdBuf);
    }

    private int MTilesFor(QuantType qt, int m) => qt switch
    {
        QuantType.Q4_K => _grpQ4K!.MTiles(m),
        QuantType.Q5_K => _grpQ5K!.MTiles(m),
        QuantType.Q6_K => _grpQ6K!.MTiles(m),
        QuantType.Q8_0 => _grpQ8_0!.MTiles(m),
        QuantType.MXFP4 => _grpMxfp4!.MTiles(m),
        QuantType.NVFP4 => _grpNvfp4!.MTiles(m),
        _ => _grpIq[MoeIqFormats.FromQuantizationType(qt) ?? throw new InvalidOperationException($"No grouped MoE kernel for {qt}.")].MTiles(m),
    };

    private bool CanUseGroupedF16Moe(
        in VulkanWeights.MoeLayerBuffers moeW, int hidden, int interm)
        => !_loraExpertsHere
        && _moeExpertOffsets is not null
        && _moeExpandGroupByExpert is not null
        && _moeGroupedMatmulF16Coopmat is not null
        && _moeUngroupScatter is not null
        && moeW.W1DeviceQuantType == QuantType.F16
        && moeW.W2DeviceQuantType == QuantType.F16
        && moeW.W3DeviceQuantType == QuantType.F16
        && (hidden % MoeGroupedMatmulF16CoopmatKernel.KChunk) == 0
        && (interm % MoeGroupedMatmulF16CoopmatKernel.KChunk) == 0;

    private void RecordMoeGroupedF16Layer(
        nint cmdBuf, VulkanWeights.MoeLayerBuffers moeW,
        int expandedRows, int hidden, int interm, int numExperts)
    {
        _moeExpertOffsets!.Record(cmdBuf,
            _state.MoeTopkIndices!, _state.MoeExpertCounts!,
            _state.MoeExpertOffsets!, _state.MoeExpertCounters!,
            rows: expandedRows, numExperts: numExperts);
        BarrierComputeToCompute(cmdBuf);

        _moeExpandGroupByExpert!.Record(cmdBuf,
            _state.MoeExpandedInput!, _state.MoeTopkIndices!, _state.MoeExpertOffsets!,
            _state.MoeExpertCounters!, _state.MoeGroupedHidden!, _state.MoePermutation!,
            rows: expandedRows, hidden: hidden, numExperts: numExperts);
        BarrierComputeToCompute(cmdBuf);

        _moeGroupedMatmulF16Coopmat!.Record(cmdBuf,
            moeW.W1Bank, _state.MoeGroupedHidden!, _state.MoeExpertOffsets!, _state.MoeGroupedGateInter!,
            m: interm, k: hidden, rows: expandedRows, numExperts: numExperts);
        _moeGroupedMatmulF16Coopmat.Record(cmdBuf,
            moeW.W3Bank, _state.MoeGroupedHidden!, _state.MoeExpertOffsets!, _state.MoeGroupedUpInter!,
            m: interm, k: hidden, rows: expandedRows, numExperts: numExperts);
        BarrierComputeToCompute(cmdBuf);

        _moeUngroupScatter!.Record(cmdBuf,
            _state.MoeGroupedGateInter!, _state.MoePermutation!, _state.MoeGateInter!,
            rows: expandedRows, hidden: interm);
        _moeUngroupScatter.Record(cmdBuf,
            _state.MoeGroupedUpInter!, _state.MoePermutation!, _state.MoeUpInter!,
            rows: expandedRows, hidden: interm);
        BarrierComputeToCompute(cmdBuf);

        _swiglu.Record(cmdBuf, _state.MoeGateInter!, _state.MoeUpInter!, _state.MoeSiluInter!,
            n: expandedRows * interm);
        BarrierComputeToCompute(cmdBuf);

        // Re-run the count/prefix kernel to reset group counters before grouping the
        // post-SwiGLU rows for W2. Offsets/counts are deterministic for the same indices.
        _moeExpertOffsets.Record(cmdBuf,
            _state.MoeTopkIndices!, _state.MoeExpertCounts!,
            _state.MoeExpertOffsets!, _state.MoeExpertCounters!,
            rows: expandedRows, numExperts: numExperts);
        BarrierComputeToCompute(cmdBuf);

        _moeExpandGroupByExpert.Record(cmdBuf,
            _state.MoeSiluInter!, _state.MoeTopkIndices!, _state.MoeExpertOffsets!,
            _state.MoeExpertCounters!, _state.MoeGroupedGateInter!, _state.MoePermutation!,
            rows: expandedRows, hidden: interm, numExperts: numExperts);
        BarrierComputeToCompute(cmdBuf);

        bool downScaled = RecordRowPow2Downscale(cmdBuf, _state.MoeGroupedGateInter!, expandedRows, interm);   // F16 operand guard (#1171)
        _moeGroupedMatmulF16Coopmat.Record(cmdBuf,
            moeW.W2Bank, _state.MoeGroupedGateInter!, _state.MoeExpertOffsets!, _state.MoeGroupedHidden!,
            m: hidden, k: interm, rows: expandedRows, numExperts: numExperts);
        BarrierComputeToCompute(cmdBuf);
        if (downScaled) RecordRowScaleMul(cmdBuf, _state.MoeGroupedHidden!, expandedRows, hidden);

        _moeUngroupScatter.Record(cmdBuf,
            _state.MoeGroupedHidden!, _state.MoePermutation!, _state.MoeDownRows!,
            rows: expandedRows, hidden: hidden);
        BarrierComputeToCompute(cmdBuf);
    }

    /// <summary>
    /// Records the shared-expert branch of a DeepSeek-V2/V3-style MoE layer:
    /// for each shared expert run a dense SwiGLU MLP over the per-token
    /// normalised hidden state, sum the outputs, and add the sum into the
    /// routed-MoE result already in <c>_state.NormOutput</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The routed-MoE scatter has overwritten <c>NormOutput</c> with the
    /// routed sum already, so we re-derive the normalised hidden state from
    /// <c>HiddenState</c> via a fresh rmsnorm into
    /// <see cref="VulkanForwardState.MoeSharedInput"/> — a dedicated buffer
    /// that pins the shared-expert input across every iteration. That keeps
    /// the SumA / SumB pair available as pure ping-pong accumulator slots.
    /// </para>
    /// <para>
    /// Accumulation: shared expert 0's down-projection writes directly into
    /// SumA. For each subsequent expert we matmul into MoeSharedDown and add
    /// (running-sum, MoeSharedDown) into the alternating ping-pong side.
    /// After all shared experts the running sum is folded into NormOutput via
    /// the unused ping-pong slot and a device-to-device copy lands the result
    /// back in <c>NormOutput</c> so the caller's residual-add contract is
    /// preserved.
    /// </para>
    /// </remarks>
    private unsafe void RecordMoeSharedExperts(
        nint cmdBuf, int layer, VulkanWeights.MoeLayerBuffers moeW,
        VulkanDevice.Buffer ffnNormWeight, int seqLen, int hidden, float eps)
    {
        int numShared = moeW.NumSharedExperts;
        int loraLayer = LoraMut == LoraMutantVk.WrongLayer ? layer ^ 1 : layer;
        // #2143: shared-expert sites: one expert as mlp.shared_expert.* or the plural mlp.shared_experts.* (below); several as "#k" slices of the fused plural site (split at upload).
        bool loraShared = _currentLora is not null && numShared >= 1 && LoraMut != LoraMutantVk.SkipShared;
        // A single shared expert is adapted as mlp.shared_expert.*; several as per-expert slices ("#k") of the fused mlp.shared_experts.* sites (split at upload).
        // One shared expert answers to the singular name AND to DeepSeek's plural one (HF builds one fused MLP: the loaders model a shipped checkpoint as NumSharedExperts = 1, width n * moe_intermediate).
        void SharedDelta(string kind, int k, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int inDim, int outDim)
        {
            if (numShared == 1)
            {
                MaybeApplyLoraDelta(cmdBuf, loraLayer, $"mlp.shared_expert.{kind}", x, y, seqLen, inDim, outDim);
                MaybeApplyLoraDelta(cmdBuf, loraLayer, $"mlp.shared_experts.{kind}", x, y, seqLen, inDim, outDim);
            }
            else
                MaybeApplyLoraDelta(cmdBuf, loraLayer, $"mlp.shared_experts.{kind}#{k}", x, y, seqLen, inDim, outDim);
        }
        int sharedI = moeW.SharedIntermediateSize;
        int hiddenElems = seqLen * hidden;
        int sharedInterElems = seqLen * sharedI;

        // Re-derive the normalised hidden state. NormOutput is occupied by
        // the routed-MoE result; HiddenState still holds the pre-FFN residual.
        var sharedInput = _state.MoeSharedInput!;
        _rmsnorm.Record(cmdBuf, _state.HiddenState, ffnNormWeight, sharedInput,
            rowCount: seqLen, n: hidden, eps: eps);
        BarrierComputeToCompute(cmdBuf);

        // SumA / SumB ping-pong; activeSum tracks the slot currently holding
        // the running shared-expert sum. Expert 0 writes directly into SumA;
        // subsequent experts compute their down-output into MoeSharedDown and
        // we add (activeSum + MoeSharedDown) → the OTHER side, alternating.
        VulkanDevice.Buffer activeSum = _state.MoeSharedSumA!;

        for (int s = 0; s < numShared; s++)
        {
            // gate / up matmuls share sharedInput; SwiGLU then fuses them. Each
            // dispatch goes through RecordMatmul so Q8_0 shared-expert weights pick
            // the matmul_q8_0[_gemm[_coopmat]] kernels when the upload kept them
            // Q8_0; F32 dispatches stay on matmul_f32 (production path).
            RecordMatmul(cmdBuf, moeW.SharedW1![s], moeW.SharedW1DeviceQuantType,
                sharedInput, _state.MoeSharedGate!,
                outputDim: sharedI, inputDim: hidden, seqLen: seqLen);
            // #949: with packed K-quant weights both projections quantise the SAME input into the shared Q8_1 scratch;
            // without this barrier the second quantise races the first MMVQ's reads of that scratch (KL 0.066 vs 0.004).
            BarrierComputeToCompute(cmdBuf);
            RecordMatmul(cmdBuf, moeW.SharedW3![s], moeW.SharedW3DeviceQuantType,
                sharedInput, _state.MoeSharedUp!,
                outputDim: sharedI, inputDim: hidden, seqLen: seqLen);
            BarrierComputeToCompute(cmdBuf);
            if (loraShared)   // #2143: the shared gate / up deltas join their projections before the SwiGLU (each delta leaves a barrier behind)
            {
                bool swap = LoraMut == LoraMutantVk.SwapSharedGateUp;
                SharedDelta(swap ? "up_proj" : "gate_proj", s, sharedInput, _state.MoeSharedGate!, hidden, sharedI);
                SharedDelta(swap ? "gate_proj" : "up_proj", s, sharedInput, _state.MoeSharedUp!, hidden, sharedI);
            }

            _swiglu.Record(cmdBuf, _state.MoeSharedGate!, _state.MoeSharedUp!, _state.MoeSharedSilu!,
                n: sharedInterElems);
            BarrierComputeToCompute(cmdBuf);

            if (s == 0)
            {
                // First expert seeds the running sum directly into SumA.
                RecordMatmul(cmdBuf, moeW.SharedW2![s], moeW.SharedW2DeviceQuantType,
                    _state.MoeSharedSilu!, _state.MoeSharedSumA!,
                    outputDim: hidden, inputDim: sharedI, seqLen: seqLen);
                BarrierComputeToCompute(cmdBuf);
                if (loraShared && LoraMut != LoraMutantVk.SharedDownAfterGate)   // #2143: before the sigmoid gate scales the shared output
                    SharedDelta("down_proj", s, _state.MoeSharedSilu!, _state.MoeSharedSumA!, sharedI, hidden);
                activeSum = _state.MoeSharedSumA!;
            }
            else
            {
                // Per-expert down output → MoeSharedDown, then ping-pong add
                // into the slot opposite activeSum.
                RecordMatmul(cmdBuf, moeW.SharedW2![s], moeW.SharedW2DeviceQuantType,
                    _state.MoeSharedSilu!, _state.MoeSharedDown!,
                    outputDim: hidden, inputDim: sharedI, seqLen: seqLen);
                BarrierComputeToCompute(cmdBuf);
                if (loraShared)   // #2143: expert s's down delta joins ITS output before it is summed
                    SharedDelta("down_proj", s, _state.MoeSharedSilu!, _state.MoeSharedDown!, sharedI, hidden);

                var sumDst = activeSum.Handle == _state.MoeSharedSumA!.Handle
                    ? _state.MoeSharedSumB!
                    : _state.MoeSharedSumA!;
                _add.Record(cmdBuf, activeSum, _state.MoeSharedDown!, sumDst, hiddenElems);
                BarrierComputeToCompute(cmdBuf);
                activeSum = sumDst;
            }
        }

        // Fold the running shared sum into NormOutput. Two paths:
        //  - DeepSeek-V2/V3 (no gate): plain add via a ping-pong destination,
        //    then a vkCmdCopyBuffer back into NormOutput (the existing add
        //    kernel cannot self-write).
        //  - Qwen1.5-MoE (sigmoid gate): compute per-token gate logits via a
        //    1×hidden matmul against SharedExpertGate, then apply sigmoid +
        //    weighted-add into NormOutput in place via the fused kernel.
        //    No ping-pong / copy needed — the gated kernel writes NormOutput
        //    directly, with sigmoid(logit_t) folded into the per-token scale.
        if (moeW.SharedExpertGate is not null)
        {
            // gateLogits[t] = SharedExpertGate[1, hidden] @ MoeSharedInput[t, :].
            // The post-FFN-RMSNorm hidden state is the right input here — it
            // mirrors MoeSwiGluMlp.ExecuteCoreGrouped which receives the
            // already-RMSNormed hidden as `hidden` and computes the gate
            // logit against that same buffer. RecordMatmul picks Q8_0 vs F32
            // based on the upload-time storage choice.
            RecordMatmul(cmdBuf, moeW.SharedExpertGate, moeW.SharedExpertGateDeviceQuantType,
                sharedInput, _state.MoeSharedGateLogits!,
                outputDim: 1, inputDim: hidden, seqLen: seqLen);
            BarrierComputeToCompute(cmdBuf);
            bool gateLora = _currentLora is not null && LoraMut != LoraMutantVk.SkipRouting;
            if (gateLora && LoraMut != LoraMutantVk.SharedGateAfterSigmoid)   // #2143: the delta joins the gate LOGIT, before the sigmoid
                MaybeApplyLoraDelta(cmdBuf, loraLayer, "mlp.shared_expert_gate", sharedInput, _state.MoeSharedGateLogits!, seqLen, hidden, 1);

            _moeSigmoidGatedAdd!.Record(cmdBuf,
                output: _state.NormOutput, b: activeSum, gateLogits: _state.MoeSharedGateLogits!,
                seqLen: seqLen, hiddenSize: hidden);
            BarrierComputeToCompute(cmdBuf);
            if (gateLora && LoraMut == LoraMutantVk.SharedGateAfterSigmoid)   // mutant: the logit buffer is adapted after the gated add consumed it
                MaybeApplyLoraDelta(cmdBuf, loraLayer, "mlp.shared_expert_gate", sharedInput, _state.MoeSharedGateLogits!, seqLen, hidden, 1);
            if (loraShared && LoraMut == LoraMutantVk.SharedDownAfterGate)   // mutant: the shared down delta lands on the combined output, unscaled by the sigmoid gate
                MaybeApplyLoraDelta(cmdBuf, loraLayer, "mlp.shared_expert.down_proj", _state.MoeSharedSilu!, _state.NormOutput, seqLen, sharedI, hidden);
        }
        else
        {
            VulkanDevice.Buffer foldDst = activeSum.Handle == _state.MoeSharedSumA!.Handle
                ? _state.MoeSharedSumB!
                : _state.MoeSharedSumA!;
            _add.Record(cmdBuf, _state.NormOutput, activeSum, foldDst, hiddenElems);
            BarrierComputeToCompute(cmdBuf);

            BarrierComputeToTransfer(cmdBuf);
            var foldRegion = new VkBufferCopy
            {
                srcOffset = 0,
                dstOffset = 0,
                size = (ulong)hiddenElems * sizeof(float),
            };
            _device.ActiveHazards?.OnTransfer(foldDst.Handle, _state.NormOutput.Handle);
            VulkanApi.vkCmdCopyBuffer(cmdBuf, foldDst.Handle, _state.NormOutput.Handle, 1, foldRegion);
            BarrierTransferToCompute(cmdBuf);
        }
        ProfSample("moe_shared");
    }

    /// <summary>
    /// Routes between the scalar and tiled (shared-memory) variants of the
    /// MoE indexed expert matmul based on dispatch shape. Tiled wins on
    /// prefill at large N (each token's x-row is reloaded TILE_M times by
    /// the scalar variant — the tile amortises that), scalar wins on decode
    /// where N is tiny and a TILE_M-wide cooperative load is mostly idle.
    /// </summary>
    /// <remarks>
    /// Heuristic: use the tiled kernel when <c>n ≥ TiledMinRows</c> AND
    /// <c>m % TILE_M == 0</c>. The first guard keeps decode (N ≤ 16, e.g.
    /// 1 token × topK=8 = 8 expanded rows) on the scalar fast path. The
    /// second avoids the shader's tail-bounds path on prefill — the tile
    /// kernel handles ragged m correctly via its in-shader bounds checks,
    /// but on a divisible m we get the cleanest dispatch shape with no
    /// branching in the inner loop. The threshold is conservative; a
    /// future perf-wave should re-tune from device benchmarks.
    /// </remarks>
    private const int TiledMinRows = 32;

    /// <summary>NVFP4 dense projections dispatched (test hook, #1579).</summary>
    internal long Nvfp4MatmulCount { get; private set; }

    /// <summary>NVFP4 routed-bank grouped coopmat projections dispatched (test hook, #1579).</summary>
    internal long Nvfp4MoeGroupedCount { get; private set; }

    /// <summary>NVFP4 routed-bank indexed matmuls dispatched (test hook, #1579).</summary>
    internal long Nvfp4MoeIndexedCount { get; private set; }

    /// <summary>F16 routed-bank indexed matmuls dispatched (test hook, #2143).</summary>
    internal long MoeIndexedF16DispatchCount { get; private set; }

    /// <summary>Q4_0 / Q4_1 routed-bank scalar indexed matmuls dispatched (test hook, #2143).</summary>
    internal long MoeIndexedLegacy4BitDispatchCount { get; private set; }

    /// <summary>Generic MoE layers whose routed experts ran on the scalar indexed kernels, at ANY row count (test hook, #2143; <see cref="GenericMoeScalarDecodeLayerCount"/> counts decode-sized ones only).</summary>
    internal long GenericMoeScalarLayerCount { get; private set; }

    private void RecordMoeIndexedMatmul(
        nint cmdBuf,
        VulkanDevice.Buffer bank, VulkanDevice.Buffer x,
        VulkanDevice.Buffer indices, VulkanDevice.Buffer y,
        QuantizationType weightQt,
        int m, int k, int n, int numExperts, VulkanDevice.Buffer? expertScale = null)
    {
        if (weightQt == QuantizationType.NVFP4)
        {
            // #1579: packed bank read in place; the per-expert ffn_*_exps.scale is applied in the kernel epilogue.
            if (_moeIndexedNvfp4 is null || expertScale is null)
                throw new InvalidOperationException("NVFP4 MoE indexed matmul kernel or its per-expert scale buffer is missing.");
            _moeIndexedNvfp4.Record(cmdBuf, bank, x, indices, y, expertScale, m: m, k: k, n: n, numExperts: numExperts);
            Nvfp4MoeIndexedCount++;
            return;
        }
        if (weightQt == QuantizationType.Q8_0)
        {
            if (_moeIndexedMatmulQ8 is null)
                throw new InvalidOperationException("Q8_0 MoE indexed matmul kernel was not created.");
            _moeIndexedMatmulQ8.Record(cmdBuf,
                bank, x, indices, y,
                m: m, k: k, n: n, numExperts: numExperts);
            return;
        }

        if (weightQt == QuantizationType.Q4_K)
        {
            if (_moeIndexedMatmulQ4K is null)
                throw new InvalidOperationException("Q4_K MoE indexed matmul kernel was not created.");
            _moeIndexedMatmulQ4K.Record(cmdBuf,
                bank, x, indices, y,
                m: m, k: k, n: n, numExperts: numExperts);
            return;
        }

        if (weightQt == QuantizationType.Q5_K)
        {
            if (_moeIndexedMatmulQ5K is null)
                throw new InvalidOperationException("Q5_K MoE indexed matmul kernel was not created.");
            _moeIndexedMatmulQ5K.Record(cmdBuf,
                bank, x, indices, y,
                m: m, k: k, n: n, numExperts: numExperts);
            return;
        }

        if (weightQt == QuantizationType.Q6_K)
        {
            if (_moeIndexedMatmulQ6K is null)
                throw new InvalidOperationException("Q6_K MoE indexed matmul kernel was not created.");
            _moeIndexedMatmulQ6K.Record(cmdBuf,
                bank, x, indices, y,
                m: m, k: k, n: n, numExperts: numExperts);
            return;
        }

        if (weightQt == QuantizationType.MXFP4)
        {
            if (_gptOss is null)
                throw new InvalidOperationException("MXFP4 MoE indexed matmul kernel was not created (non-gpt-oss model).");
            _gptOss.RecordIndexedMxfp4(cmdBuf, bank, x, indices, y,
                m: m, k: k, n: n, numExperts: numExperts);
            return;
        }

        if (weightQt == QuantizationType.F16)
        {
            // #2143: an F16 routed bank read in place (no widening) by the scalar indexed kernel; reached while the layer's experts carry LoRA (the grouped coopmat arm is bypassed for it).
            if (_moeIndexedMatmulF16 is null)
                throw new InvalidOperationException("F16 MoE indexed matmul kernel (moe_indexed_matmul_f16.spv) was not created.");
            MoeIndexedF16DispatchCount++;
            _moeIndexedMatmulF16.Record(cmdBuf, bank, x, indices, y, m: m, k: k, n: n, numExperts: numExperts);
            return;
        }

        if (weightQt is QuantizationType.Q4_0 or QuantizationType.Q4_1
            && (weightQt == QuantizationType.Q4_0 ? _moeIndexedMatmulQ4_0 : _moeIndexedMatmulQ4_1) is { } legacy4)
        {
            // #2143: the packed Q4_0 / Q4_1 bank read in place (dequant in registers, F32 accumulate): the arm these banks take without an MMVQ kernel or with the switch off.
            MoeIndexedLegacy4BitDispatchCount++;
            legacy4.Record(cmdBuf, bank, x, indices, y, m: m, k: k, n: n, numExperts: numExperts);
            return;
        }

        if (weightQt != QuantizationType.F32)
            throw new NotSupportedException(MoeIqFormats.FromQuantizationType(weightQt) is not null
                ? NoScalarIndexedKernelReason(weightQt, k)
                : $"MoE indexed matmul does not support {weightQt} banks.");

        bool useTiled = _moeIndexedMatmulTiled is not null
            && n >= TiledMinRows
            && (m % MoeIndexedMatmulTiledF32Kernel.TileM) == 0;

        if (useTiled)
        {
            _moeIndexedMatmulTiled!.Record(cmdBuf,
                bank, x, indices, y,
                m: m, k: k, n: n, numExperts: numExperts);
        }
        else
        {
            _moeIndexedMatmul!.Record(cmdBuf,
                bank, x, indices, y,
                m: m, k: k, n: n, numExperts: numExperts);
        }
    }

    /// <summary>
    /// Records the routed-expert LoRA delta of <paramref name="layer"/>'s <paramref name="projection"/> into the expanded rows <paramref name="y"/> (#2131): ONE packed dispatch for every
    /// adapted expert of the (layer, projection) (<see cref="VulkanLoraAdapter.GetExperts"/>: one factor buffer pair + an expert-to-slot table; the shader picks each row's expert from
    /// <paramref name="indices"/>, rows routed to an expert the adapter does not target are untouched). A per-expert buffer pair made one descriptor set per adapted expert projection
    /// (768 per layer on a 256-expert model) and overflowed the 1024-set cache mid-forward.
    /// </summary>
    private void MaybeApplyMoeIndexedLoraDeltas(
        nint cmdBuf,
        int layer,
        string projection,
        VulkanDevice.Buffer x,
        VulkanDevice.Buffer indices,
        VulkanDevice.Buffer y,
        int rows,
        int inputDim,
        int outputDim,
        int numExperts,
        string arm)
    {
        var lora = _currentLora;
        if (lora is null || LoraMut == LoraMutantVk.SkipExperts || LoraMutExperts == LoraMutantMoe.SkipExperts) return;
        if (_moeIndexedLoraDelta is null)
        {
            if (lora.HasExpertSites(layer))
                throw new InvalidOperationException("MoE indexed LoRA delta kernel was not created; an expert adapter would be silently dropped.");
            return;
        }
        if (LoraMut == LoraMutantVk.WrongLayer) layer ^= 1;
        if (lora.GetExperts(layer, projection) is not { } chunks) return;

        // Usually one packed buffer; a group larger than maxStorageBufferRange is split (#2143), each buffer's slot table naming only its experts, so every row is touched by one dispatch.
        for (int c = 0; c < chunks.Length; c++)
        {
            var pe = chunks[c];
            if (pe.InputDim != inputDim || pe.OutputDim != outputDim)
                throw new InvalidOperationException(
                    $"LoRA adapter '{lora.Source.Name}' layer={layer} expert '{projection}' shape "
                    + $"({pe.InputDim}x{pe.OutputDim}) does not match MoE projection ({inputDim}x{outputDim}).");

            var slotOf = pe.SlotOf;
            if (LoraMut == LoraMutantVk.WrongExpert) slotOf = WrongExpertSlotTable(pe, layer, projection, c);   // mutant: each expert's factors land on the next expert's rows
            BarrierComputeToCompute(cmdBuf);   // the delta RMWs y: order it after the base expert matmul's write (and after the previous buffer's delta)
            _moeIndexedLoraDelta.Record(cmdBuf, x, indices, slotOf, pe.B, pe.A, y,
                rows: rows, inputDim: inputDim, outputDim: outputDim, rank: pe.Rank,
                numExperts: Math.Min(pe.NumExperts, numExperts), fmt: 2 /* F32 factors */);
            LoraExpertDispatches++;
        }
        // Test seam (#2143): which expert arm carried the indexed deltas ("experts.{projection}@{arm}", one count per layer-forward and projection).
        if (LoraSiteHits is { } hits)
        {
            string key = $"experts.{projection}@{arm}";
            hits[key] = hits.GetValueOrDefault(key) + 1;
        }
    }

    private Dictionary<(int Layer, string Projection, int Chunk), VulkanDevice.Buffer>? _loraWrongSlots;

    /// <summary>Test mutant: a device slot table where expert e takes expert (e+1)'s slot, built once per (layer, projection, buffer) from the adapter's host copy.</summary>
    private VulkanDevice.Buffer WrongExpertSlotTable(VulkanLoraAdapter.PackedExperts pe, int layer, string projection, int chunk)
    {
        _loraWrongSlots ??= new();
        if (_loraWrongSlots.TryGetValue((layer, projection, chunk), out var cached)) return cached;
        int n = Math.Max(1, pe.NumExperts);
        var host = new int[n];
        for (int e = 0; e < pe.NumExperts; e++) host[e] = pe.HostSlotOf![(e + 1) % pe.NumExperts];
        var buf = _device.AllocateDeviceLocal(host.Length * sizeof(int));
        using (var staging = _device.Allocate(host.Length * sizeof(int)))
            _device.UploadToDeviceLocal(System.Runtime.InteropServices.MemoryMarshal.AsBytes(host.AsSpan()), staging, buf);
        _loraWrongSlots[(layer, projection, chunk)] = buf;
        return buf;
    }

    /// <summary>Test seam (mutants): the deliberate defect in the dense host's packed expert LoRA path (default none).</summary>
    internal enum LoraMutantMoe { None, SkipExperts }

    internal LoraMutantMoe LoraMutExperts { get; set; }

    /// <summary>Packed expert delta dispatches recorded (proof hook: the hooks ran, once per (layer, projection) however many experts are adapted).</summary>
    internal long LoraExpertDispatches { get; private set; }

    /// <summary>Descriptor sets cached by the LoRA delta kernels (test seam: stays bounded by sites, not by adapted experts).</summary>
    internal int LoraCachedSets => (_loraDeltaGemvFused?.CachedSets ?? 0) + (_moeIndexedLoraDelta?.CachedSets ?? 0);

    /// <summary>Times the LoRA delta kernels' descriptor caches were reset because a different adapter became active (test seam).</summary>
    internal int LoraCacheSwitchResets { get; private set; }

    private ILoraAdapter? _loraCachesFor;   // the adapter whose descriptor sets the LoRA delta kernels' caches hold
    private long _loraCacheEpochSeen;       // VulkanLoraAdapterCache.Epoch the LoRA delta kernels' caches were filled under

    /// <summary>
    /// Dispatches the LoRA delta for <paramref name="projName"/> at
    /// <paramref name="layer"/> when an adapter is active and targets that
    /// site. No-op when there is no active adapter or no entry.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Fast path (any rank
    /// and the fused .spv blob is present): a single dispatch of
    /// <see cref="LoraDeltaGemvFusedF32Kernel"/> performs
    /// <c>y[t, m] += sum_r A[m, r] · dot(B[r, :], x[t, :])</c> in place.
    /// One workgroup per token row keeps the rank-sized inner reduction in
    /// shared memory and reuses it across the full output dim.
    /// </para>
    /// <para>
    /// Fallback path (older builds without the fused .spv, or <c>DOTLLM_VULKAN_DISABLE_FUSED_LORA_DELTA=1</c>):
    /// the original 4-dispatch chain
    /// <list type="number">
    ///   <item><c>tmp[seqLen, rank] = matmul_f32(B_scaled, x)</c> via <see cref="MatMulF32Kernel"/>.</item>
    ///   <item><c>delta[seqLen, outputDim] = matmul_f32(A, tmp)</c> via <see cref="MatMulF32Kernel"/>.</item>
    ///   <item><c>deltaSum[seqLen, outputDim] = AddKernel(y, delta)</c> via <see cref="AddKernel"/>.</item>
    ///   <item><c>vkCmdCopyBuffer(deltaSum -> y)</c>.</item>
    /// </list>
    /// </para>
    /// <para>
    /// The <c>scale = alpha / rank</c> factor is folded into <c>B</c> at
    /// upload time (see <see cref="VulkanLoraAdapter.Upload"/>), so neither
    /// path needs a separate scale parameter.
    /// </para>
    /// </remarks>
    private void MaybeApplyLoraDeltaOnly(
        nint cmdBuf, int layer, string projName,
        VulkanDevice.Buffer x, VulkanDevice.Buffer y,
        int seqLen, int inputDim, int outputDim)
    {
        var lora = _currentLora;
        if (lora is null) return;
        if (LoraMutation != LoraMutant.None && LoraMutantSkips(ref layer, projName)) return;   // test seam (mutants); one enum compare per site otherwise
        var lb = lora.Get(layer, projName);
        if (lb is not { } w) return;
        LoraAppliedSites++;   // #2143 review: record-time count of the sites that really got a delta dispatch (tests assert it equals the adapter's site count)

        if (w.InputDim != inputDim || w.OutputDim != outputDim)
            throw new InvalidOperationException(
                $"LoRA adapter '{lora.Source.Name}' layer={layer} proj='{projName}' shape "
                + $"({w.InputDim}x{w.OutputDim}) does not match base projection ({inputDim}x{outputDim}).");

        if (LoraSiteHits is { } hits) hits[projName] = hits.GetValueOrDefault(projName) + 1;   // test seam (#2143): proves the hook reached the site

        var tmp = _state.LoraTmp ?? throw new InvalidOperationException(
            "LoraTmp scratch is null — EnsureLoraScratch was not called before a LoRA-active Forward.");

        // 16-bit factors (the Gemma 4 backbone, #2159): the same two-dispatch fused delta over the w16 shaders, any rank (#2143), so no unfused fallback is needed.
        if (lora.Format != VulkanLoraAdapter.FactorFormat.F32)
        {
            var k16 = LoraW16Kernel(lora.Format) ?? throw new InvalidOperationException("The 16-bit LoRA delta kernels disappeared after the adapter was uploaded.");
            k16.Record(cmdBuf, x, w.B, w.A, y, tmp, seqLen: seqLen, inputDim: inputDim, outputDim: outputDim, rank: w.Rank);
            BarrierComputeToCompute(cmdBuf);
            return;
        }

        // Fused fast path: two dispatches (B-reduce + A-accumulate-in-place)
        // in place of the original four. Gated by SPV availability only: any rank (#2143).
        if (_loraDeltaGemvFused is not null
            && Environment.GetEnvironmentVariable("DOTLLM_VULKAN_DISABLE_FUSED_LORA_DELTA") != "1")
        {
            _loraDeltaGemvFused.Record(cmdBuf, x, w.B, w.A, y, tmp,
                seqLen: seqLen, inputDim: inputDim, outputDim: outputDim, rank: w.Rank);
            BarrierComputeToCompute(cmdBuf);
            return;
        }

        var delta = _state.LoraDelta ?? throw new InvalidOperationException("LoraDelta scratch is null.");
        var deltaSum = _state.LoraDeltaSum ?? throw new InvalidOperationException("LoraDeltaSum scratch is null.");

        _matmul.Record(cmdBuf, w.B, x, tmp, m: w.Rank, k: inputDim, n: seqLen);
        BarrierComputeToCompute(cmdBuf);

        _matmul.Record(cmdBuf, w.A, tmp, delta, m: outputDim, k: w.Rank, n: seqLen);
        BarrierComputeToCompute(cmdBuf);

        _add.Record(cmdBuf, y, delta, deltaSum, seqLen * outputDim);
        BarrierComputeToTransfer(cmdBuf);

        var region = new VkBufferCopy
        {
            srcOffset = 0,
            dstOffset = 0,
            size = (ulong)((long)seqLen * outputDim * sizeof(float)),
        };
        _device.ActiveHazards?.OnTransfer(deltaSum.Handle, y.Handle);
        VulkanApi.vkCmdCopyBuffer(cmdBuf, deltaSum.Handle, y.Handle, 1, region);
        BarrierTransferToCompute(cmdBuf);
    }

    /// <summary>
    /// One projection in a same-input MMVQ group: the quantized weight blob,
    /// its device-side quant type, the output buffer, and the output dimension.
    /// </summary>
    private readonly record struct MmvqGroupProjection(
        VulkanDevice.Buffer Weights, QuantType WeightQt,
        VulkanDevice.Buffer Output, int OutputDim);

    /// <summary>
    /// Records a group of decode (<c>seqLen==1</c>) projections that all read the
    /// same activation <paramref name="input"/> (e.g. Q/K/V over the post-attn-norm
    /// hidden state, or gate/up over the post-ffn-norm hidden state), sharing one
    /// Q8_1 activation-quant across the group's MMVQ GEMVs.
    /// </summary>
    /// <remarks>
    /// <para>
    /// When sharing is enabled (<see cref="_mmvqShareActivation"/>) and every
    /// projection has a live MMVQ decode kernel for its weight quant with a
    /// qualifying shape (any mix of MMVQ-wired quants — the Q8_1 activation
    /// format is weight-quant-independent; issue #150 extended the group from
    /// Q8_0-only), the activation is quantized to Q8_1 once into the shared
    /// <c>_state.Q8_1Xq</c>/<c>_state.Q8_1Xds</c> scratch, then each projection's
    /// integer-dot GEMV runs against that one quantized copy. Recording is:
    /// <c>quantize → barrier → GEMV_0, GEMV_1, …</c> with NO barrier between the
    /// GEMVs (they only read the shared scratch; their outputs are disjoint). The
    /// caller is responsible for the barrier that precedes the next dispatch which
    /// WRITES the shared scratch (e.g. the o-proj / down-proj quantize), exactly
    /// as for a standalone <see cref="RecordMatmul"/>.
    /// </para>
    /// <para>
    /// Results are bit-identical to the per-projection path
    /// (<c>DOTLLM_VULKAN_MMVQ_NO_SHARE=1</c>): the same quantized activation feeds
    /// every GEMV, so sharing only removes redundant quantize dispatches. When the
    /// group does not qualify (sharing off, a member without an MMVQ decode
    /// kernel, an unsupported shape, or scratch too small) each projection falls
    /// back to a standalone
    /// <see cref="RecordMatmul"/> with a separating barrier — identical semantics
    /// to recording them individually.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Records an RMSNorm followed by a shared-input projection group, fusing the
    /// norm with the group's Q8_1 activation quantize into ONE dispatch when the
    /// decode MMVQ shared path qualifies (issue #145): fused rmsnorm+quantize →
    /// barrier → GEMVs, instead of rmsnorm → barrier → quantize → barrier → GEMVs
    /// (saves one dispatch + one full-pipeline barrier per group, 2 per dense
    /// layer). The fused shader still writes the normalized F32 row into
    /// <paramref name="normOut"/> so downstream consumers (LoRA deltas) are
    /// unaffected. Non-qualifying shapes fall back to the standalone rmsnorm +
    /// <see cref="RecordSharedInputMmvqGroup"/> pair — bit-identical output either
    /// way (the fused shader replicates the standalone reduction + quantization).
    /// </summary>
    private void RecordNormedSharedInputMmvqGroup(
        nint cmdBuf, VulkanDevice.Buffer input, VulkanDevice.Buffer normWeight,
        VulkanDevice.Buffer normOut, int inputDim, int seqLen, float eps,
        ReadOnlySpan<MmvqGroupProjection> projections, bool allowF16Activation = false)
    {
        // #2425 lever 2: prefill group whose every member is a wide-K Q4_K coopmat GEMM: the norm writes F16 (packed halves into normOut)
        // and each GEMM reads it through its F16-activation twin. The caller vouches (allowF16Activation) that nothing later reads normOut as F32.
        if (allowF16Activation && TryRecordF16ActivationGroup(cmdBuf, input, normWeight, normOut, inputDim, seqLen, eps, projections))
            return;
        if (_rmsnormQuantQ8Fused is not null && CanShareMmvqQuant(inputDim, seqLen, projections))
        {
            _rmsnormQuantQ8Fused.Record(cmdBuf, input, normWeight, normOut,
                _state.Q8_1Xq!, _state.Q8_1Xds!, inputDim, eps);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            RecordMmvqGroupGemvs(cmdBuf, inputDim, projections);
            return;
        }

        _rmsnorm.Record(cmdBuf, input, normWeight, normOut,
            rowCount: seqLen, n: inputDim, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        RecordSharedInputMmvqGroup(cmdBuf, normOut, inputDim, seqLen, projections);
    }

    /// <summary>Prefill norm + projection groups that ran on the F16-activation GEMMs (#2425; test hook).</summary>
    internal long F16ActivationGroupCount { get; private set; }

    /// <summary>Smallest contraction width for the F16-activation paths (#2425; default <see cref="CoopmatF16Gemm.MinK"/>, lowered only by tests).</summary>
    internal int F16ActivationMinK { get; set; } = CoopmatF16Gemm.MinK;

    private bool TryRecordF16ActivationGroup(
        nint cmdBuf, VulkanDevice.Buffer input, VulkanDevice.Buffer normWeight, VulkanDevice.Buffer normOut,
        int inputDim, int seqLen, float eps, ReadOnlySpan<MmvqGroupProjection> projections)
    {
        if (!F16ActivationDownEnabled || seqLen < F16ActMinSeqLen || _currentLora is not null || !_rmsnorm.HasF16Out || Q4KCm1Applies(seqLen, inputDim)
            || inputDim < F16ActivationMinK || (inputDim % 256) != 0 || !PreferQ4KCoopmat(seqLen)
            || _matmulQ4KGemmCoopmat!.F16Activation is not { } f16Gemm)
            return false;
        foreach (var p in projections)
            if (p.WeightQt != QuantType.Q4_K) return false;
        _rmsnorm.RecordF16Out(cmdBuf, input, normWeight, normOut, seqLen, inputDim, eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        // No inter-GEMM barrier: every GEMM only reads normOut and writes its own output.
        foreach (var p in projections)
        {
            f16Gemm.Record(cmdBuf, p.Weights, normOut, p.Output, m: p.OutputDim, k: inputDim, n: seqLen);
            ProfNote("q4_k_coopmat_f16act", p.OutputDim, inputDim, seqLen);
        }
        F16ActivationGroupCount++;
        return true;
    }

    private void RecordSharedInputMmvqGroup(
        nint cmdBuf, VulkanDevice.Buffer input, int inputDim, int seqLen,
        ReadOnlySpan<MmvqGroupProjection> projections)
    {
        if (CanShareMmvqQuant(inputDim, seqLen, projections))
        {
            // One activation quant shared by every projection in the group.
            // The Q8_1 activation format is weight-quant-independent: every
            // MMVQ decode kernel consumes the same packed xq/xds pair, so
            // mixed-quant groups (e.g. Q4_K q/k + Q6_K v) share the one quant.
            _quantizeQ8_1!.Record(cmdBuf, input, _state.Q8_1Xq!, _state.Q8_1Xds!, inputDim);
            BarrierComputeToCompute(cmdBuf);
            // No inter-GEMV barrier: all GEMVs only read the shared scratch
            // and write disjoint outputs (read-after-write on the scratch is
            // ordered by the single barrier above).
            RecordMmvqGroupGemvs(cmdBuf, inputDim, projections);
            return;
        }

        // issue #139: prefill (seqLen>1) analogue of the decode sharing above —
        // every projection in the group reads the same activation matrix, so the
        // Q8_1 row-wise quantize (previously re-run per projection: 3× for Q/K/V,
        // 2× for gate/up, every layer) runs ONCE into the shared rows scratch and
        // each MMQ GEMM reads that one quantized copy. No inter-GEMM barrier:
        // the GEMMs only read the scratch and write disjoint outputs. Results are
        // bit-identical to the per-projection path (same quantized bits feed the
        // same kernels); disable via DOTLLM_VULKAN_MMVQ_NO_SHARE=1.
        if (CanShareMmqRowsQuant(inputDim, seqLen, projections))
        {
            _quantizeQ8_1Rows!.Record(cmdBuf, input, _state.Q8_1XqRows!, _state.Q8_1XdsRows!,
                n: seqLen, k: inputDim);
            BarrierComputeToCompute(cmdBuf);
            foreach (var p in projections)
                RecordMmqGemmPreQuantized(cmdBuf, p.Weights, p.WeightQt, p.Output,
                    p.OutputDim, inputDim, seqLen);
            return;
        }

        // Fallback: dispatch each projection independently, with a barrier between
        // them, at the caller's real seqLen. RecordMatmul routes each to the
        // appropriate kernel (decode MMVQ / prefill MMQ / coopmat / scalar). The
        // barrier orders each projection's activation-quant after the prior GEMV's
        // shared-scratch read (WAR on _state.Q8_1Xq); non-shared paths are
        // order-independent anyway.
        for (int i = 0; i < projections.Length; i++)
        {
            if (i > 0) BarrierComputeToCompute(cmdBuf);
            var p = projections[i];
            RecordMatmul(cmdBuf, p.Weights, p.WeightQt, input, p.Output,
                p.OutputDim, inputDim, seqLen);
        }
    }

    /// <summary>
    /// Returns true when every projection in <paramref name="projections"/>
    /// qualifies for the shared MMVQ activation-quant: decode step
    /// (<paramref name="seqLen"/>==1), sharing enabled, the quantize kernel and
    /// shared scratch present and large enough for <paramref name="inputDim"/>,
    /// and every member has a live MMVQ decode kernel for its weight quant with
    /// a compatible alignment (issue #150 — the Q8_1 activation format is
    /// weight-quant-independent, so mixed-quant groups qualify too). The
    /// group's input dim is identical for all members (they read the same
    /// buffer) — asserted via the shared-scratch size check on
    /// <paramref name="inputDim"/>. Prefill (seqLen&gt;1) never shares here:
    /// the quantize_q8_1 / MMVQ kernels are single-row decode kernels, so each
    /// projection must fall back to the row-wise MMQ / GEMM path.
    /// </summary>
    private bool CanShareMmvqQuant(int inputDim, int seqLen, ReadOnlySpan<MmvqGroupProjection> projections)
    {
        if (seqLen != 1) return false;
        if (!_mmvqShareActivation || projections.Length < 2) return false;
        if (_quantizeQ8_1 is null || _state.Q8_1Xq is null || _state.Q8_1Xds is null)
            return false;
        if ((inputDim % QuantizeQ8_1Kernel.GroupSize) != 0) return false;
        if (QuantizeQ8_1Kernel.PackedBytes(inputDim) > _state.Q8_1Xq.Size) return false;
        if (QuantizeQ8_1Kernel.ScaleBytes(inputDim) > _state.Q8_1Xds.Size) return false;
        foreach (var p in projections)
            if (!HasMmvqDecodeKernel(p.WeightQt, inputDim)) return false;
        return true;
    }

    /// <summary>
    /// True when the decode MMVQ GEMV kernel for <paramref name="qt"/> is loaded
    /// and <paramref name="inputDim"/> meets its block alignment — i.e.
    /// RecordMatmul would take the MMVQ path for this projection at seqLen==1.
    /// Mirrors <see cref="HasMmqPrefillKernel"/> for the decode side (issue #150).
    /// </summary>
    private bool HasMmvqDecodeKernel(QuantType qt, int inputDim) => qt switch
    {
        QuantType.Q8_0 => _matmulQ8Mmvq is not null && (inputDim % MatMulQ8_0MmvqKernel.Q8_0GroupSize) == 0,
        QuantType.Q2_K => _matmulQ2KMmvq is not null && (inputDim % MatMulQ2KMmvqKernel.Q2KGroupSize) == 0,
        QuantType.Q3_K => _matmulQ3KMmvq is not null && (inputDim % MatMulQ3KMmvqKernel.Q3KGroupSize) == 0,
        QuantType.Q4_K => _matmulQ4KMmvq is not null && (inputDim % MatMulQ4KMmvqKernel.Q4KGroupSize) == 0,
        QuantType.Q5_K => _matmulQ5KMmvq is not null && (inputDim % MatMulQ5KMmvqKernel.Q5KGroupSize) == 0,
        QuantType.Q6_K => _matmulQ6KMmvq is not null && (inputDim % MatMulQ6KMmvqKernel.Q6KGroupSize) == 0,
        QuantType.IQ4_NL => _matmulIq4NlMmvq is not null && (inputDim % MatMulIq4NlMmvqKernel.Iq4NlGroupSize) == 0,
        QuantType.IQ4_XS => _matmulIq4XsMmvq is not null && (inputDim % MatMulIq4XsMmvqKernel.Iq4XsGroupSize) == 0,
        QuantType.IQ2_XXS => _matmulIq2XxsMmvq is not null && (inputDim % MatMulIq2XxsMmvqKernel.Iq2XxsGroupSize) == 0,
        QuantType.IQ2_XS => _matmulIq2XsMmvq is not null && (inputDim % MatMulIq2XsMmvqKernel.Iq2XsGroupSize) == 0,
        QuantType.IQ2_S => _matmulIq2SMmvq is not null && (inputDim % MatMulIq2SMmvqKernel.Iq2SGroupSize) == 0,
        QuantType.IQ3_XXS => _matmulIq3XxsMmvq is not null && (inputDim % MatMulIq3XxsMmvqKernel.Iq3XxsGroupSize) == 0,
        QuantType.IQ3_S => _matmulIq3SMmvq is not null && (inputDim % MatMulIq3SMmvqKernel.Iq3SGroupSize) == 0,
        QuantType.IQ1_S => _matmulIq1SMmvq is not null && (inputDim % MatMulIq1SMmvqKernel.Iq1SGroupSize) == 0,
        // #1161: the legacy 4-bit MMVQs read the same Q8_1 scratch (Flint's q / k / v and shared-expert gate / up now share one quantize).
        QuantType.Q4_0 => _matmulQ4_0Mmvq is not null && (inputDim % MatMulQ4_0MmvqKernel.Q4_0GroupSize) == 0,
        QuantType.Q4_1 => _matmulQ4_1Mmvq is not null && (inputDim % MatMulQ4_0MmvqKernel.Q4_0GroupSize) == 0,
        QuantType.Q5_1 => Q5_1FastEnabled && _matmulQ5_1Mmvq is not null && (inputDim % MatMulQ4_0MmvqKernel.Q4_0GroupSize) == 0,   // #1613
        _ => false,
    };

    /// <summary>
    /// Records the GEMVs for a shared-activation MMVQ group (issue #71). A
    /// same-<c>K</c> PAIR that are both Q8_0 collapses into one
    /// <see cref="MatMulQ8_0MmvqDualKernel"/> dispatch instead of two
    /// separate <see cref="MatMulQ8_0MmvqKernel"/> dispatches — every member
    /// of a shared-quant group already reads the same <c>inputDim</c> (that
    /// is the sharing precondition), so any Q8_0 pair automatically has
    /// matching K. Covers the FFN gate_proj/up_proj group (both K =
    /// hidden_size). Groups of any other size/quant mix, or when the dual
    /// kernel isn't wired, fall back to the per-projection loop (unchanged
    /// pre-#71 behaviour; still barrier-free between GEMVs).
    /// </summary>
    private void RecordMmvqGroupGemvs(nint cmdBuf, int inputDim, ReadOnlySpan<MmvqGroupProjection> projections)
    {
        if (_matmulQ8MmvqDual is not null && projections.Length == 2
            && projections[0].WeightQt == QuantType.Q8_0 && projections[1].WeightQt == QuantType.Q8_0)
        {
            _matmulQ8MmvqDual.Record(cmdBuf,
                projections[0].Weights, projections[1].Weights,
                _state.Q8_1Xq!, _state.Q8_1Xds!,
                projections[0].Output, projections[1].Output,
                mA: projections[0].OutputDim, mB: projections[1].OutputDim, k: inputDim);
            return;
        }

        foreach (var p in projections)
            RecordMmvqGemvPreQuantized(cmdBuf, p.Weights, p.WeightQt, p.Output, p.OutputDim, inputDim);
    }

    /// <summary>
    /// Dispatches the decode MMVQ GEMV for <paramref name="qt"/> against the
    /// ALREADY populated shared Q8_1 activation scratch (no quantize, no
    /// barrier — the caller ordered the one shared quantize). Callers must have
    /// verified <see cref="HasMmvqDecodeKernel"/> for this quant/shape. The
    /// dispatched kernel and quantized activation bits are identical to the
    /// standalone <see cref="RecordMatmul"/> decode path, so outputs are
    /// bit-identical shared vs unshared.
    /// </summary>
    private void RecordMmvqGemvPreQuantized(
        nint cmdBuf, VulkanDevice.Buffer weights, QuantType qt,
        VulkanDevice.Buffer output, int outputDim, int inputDim)
    {
        var xq = _state.Q8_1Xq!;
        var xds = _state.Q8_1Xds!;
        switch (qt)
        {
            case QuantType.Q8_0:
                _matmulQ8Mmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.Q2_K:
                _matmulQ2KMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.Q3_K:
                _matmulQ3KMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.Q4_K:
                _matmulQ4KMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.Q5_K:
                _matmulQ5KMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.Q6_K:
                _matmulQ6KMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.IQ4_NL:
                _matmulIq4NlMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.IQ4_XS:
                _matmulIq4XsMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.IQ2_XXS:
                _matmulIq2XxsMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.IQ2_XS:
                _matmulIq2XsMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.IQ2_S:
                _matmulIq2SMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.IQ3_XXS:
                _matmulIq3XxsMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.IQ3_S:
                _matmulIq3SMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.Q4_0:
                _matmulQ4_0Mmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.Q4_1:
                _matmulQ4_1Mmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            case QuantType.Q5_1:
                _matmulQ5_1Mmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                Q5_1DenseDispatchCount++; Q5_1FastDispatchCount++;
                ProfNote("q5_1_mmvq", outputDim, inputDim, 1);
                break;
            case QuantType.IQ1_S:
                _matmulIq1SMmvq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim);
                break;
            default:
                throw new InvalidOperationException(
                    $"No MMVQ decode kernel for {qt}; callers must check HasMmvqDecodeKernel first.");
        }
    }

    /// <summary>
    /// Returns true when every projection in <paramref name="projections"/> qualifies
    /// for the shared prefill (seqLen&gt;1) Q8_1 rows activation-quant (issue #139):
    /// sharing enabled, the rows quantize + scratch wired and large enough for
    /// <c>[seqLen, inputDim]</c>, and every member has a live MMQ kernel for its
    /// weight quant with a compatible alignment. The group reads one input buffer,
    /// so a single quantize feeds every GEMM.
    /// </summary>
    private bool CanShareMmqRowsQuant(int inputDim, int seqLen, ReadOnlySpan<MmvqGroupProjection> projections)
    {
        if (seqLen <= 1) return false;
        if (!_mmvqShareActivation || projections.Length < 2) return false;
        if (_quantizeQ8_1Rows is null || _state.Q8_1XqRows is null || _state.Q8_1XdsRows is null)
            return false;
        if ((inputDim % QuantizeQ8_1RowsKernel.GroupSize) != 0) return false;
        if (!_state.Q8_1RowsFit(seqLen, inputDim)) return false;
        foreach (var p in projections)
        {
            if (SmallRowGemvApplies(p.WeightQt, inputDim, seqLen)) return false;   // #996: each projection goes through RecordMatmul's multi-column GEMV
            if (p.WeightQt == QuantType.Q4_K && PreferQ4KCoopmat(seqLen) && !Q4KCm1Applies(seqLen, inputDim)) return false;
            if (p.WeightQt == QuantType.Q6_K && PreferQ6KCoopmat(seqLen)) return false;
            if (p.WeightQt == QuantType.Q2_K && PreferQ2KCoopmat(seqLen)) return false;
            if (p.WeightQt == QuantType.Q5_K && PreferQ5KCoopmat(seqLen)) return false;
            if (p.WeightQt == QuantType.Q3_K && PreferQ3KCoopmat(seqLen)) return false;
            if (p.WeightQt == QuantType.IQ4_XS && PreferIq4XsCoopmat(seqLen)) return false;
            if (p.WeightQt == QuantType.Q8_0 && PreferQ8_0Coopmat(seqLen)) return false;   // #1150: the coopmat reads F32 activations
            if (p.WeightQt == QuantType.Q4_K && _matmulQ4KMmq is null && !Q4KCm1Applies(seqLen, inputDim)) return false;
            if (!HasMmqPrefillKernel(p.WeightQt, inputDim)) return false;
        }
        return true;
    }

    /// <summary>
    /// True when the prefill MMQ kernel for <paramref name="qt"/> is loaded and
    /// <paramref name="inputDim"/> meets its block alignment — i.e. RecordMatmul
    /// would take the MMQ path for this projection at seqLen&gt;1. IQ2_XXS is
    /// excluded (opt-in gated; see <see cref="IsIq2XxsMmqEnabled"/>).
    /// </summary>
    private bool HasMmqPrefillKernel(QuantType qt, int inputDim) => qt switch
    {
        QuantType.Q8_0 => _matmulQ8Mmq is not null && (inputDim % MatMulQ8_0MmqKernel.Q8_0GroupSize) == 0,
        QuantType.Q2_K => _matmulQ2KMmq is not null && (inputDim % MatMulQ2KMmqKernel.Q2KGroupSize) == 0,
        QuantType.Q3_K => _matmulQ3KMmq is not null && (inputDim % MatMulQ3KMmqKernel.Q3KGroupSize) == 0,
        QuantType.Q4_K => (_matmulQ4KMmq is not null || Q4KPrefillQ8_1) && (inputDim % MatMulQ4KMmqKernel.Q4KGroupSize) == 0,
        QuantType.Q5_K => _matmulQ5KMmq is not null && (inputDim % MatMulQ5KMmqKernel.Q5KGroupSize) == 0,
        QuantType.Q6_K => _matmulQ6KMmq is not null && (inputDim % MatMulQ6KMmqKernel.Q6KGroupSize) == 0,
        QuantType.IQ4_XS => _matmulIq4XsMmq is not null && (inputDim % MatMulIq4XsMmqKernel.Iq4XsGroupSize) == 0,
        QuantType.IQ4_NL => _matmulIq4NlMmq is not null && (inputDim % MatMulIq4NlMmqKernel.Iq4NlGroupSize) == 0,
        QuantType.Q4_1 => Q4_1PrefillQ8_1 && (_matmulQ4_1MmqCm1 is { } cm1 ? cm1.SupportsK(inputDim)
            : _matmulQ4_1Mmq is not null && (inputDim % MatMulQ4_1MmqKernel.Q4_1GroupSize) == 0),
        QuantType.Q4_0 => Q4_0PrefillQ8_1 && (_matmulQ4_0MmqCm1 is { } cm0 ? cm0.SupportsK(inputDim)
            : _matmulQ4_0Mmq is not null && (inputDim % MatMulQ4_0MmqKernel.Q4_0GroupSize) == 0),
        QuantType.Q5_1 => Q5_1FastEnabled && (_matmulQ5_1MmqCm1 is { } cm51 ? cm51.SupportsK(inputDim)
            : _matmulQ5_1Mmq is not null && (inputDim % MatMulQ4_1MmqKernel.Q4_1GroupSize) == 0),   // #1613
        _ => false,
    };

    /// <summary>
    /// Dispatches the prefill MMQ GEMM for <paramref name="qt"/> against the ALREADY
    /// populated shared Q8_1 rows scratch (no quantize, no barrier — the caller
    /// ordered the one shared quantize). Callers must have verified
    /// <see cref="HasMmqPrefillKernel"/> for this quant/shape.
    /// </summary>
    private void RecordMmqGemmPreQuantized(
        nint cmdBuf, VulkanDevice.Buffer weights, QuantType qt,
        VulkanDevice.Buffer output, int outputDim, int inputDim, int seqLen)
    {
        var xq = _state.Q8_1XqRows!;
        var xds = _state.Q8_1XdsRows!;
        switch (qt)
        {
            case QuantType.Q8_0:
                _matmulQ8Mmq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
                Q8_0PrefillMmqDispatchCount++;
                ProfNote("q8_0_mmq", outputDim, inputDim, seqLen);
                break;
            case QuantType.Q2_K:
                _matmulQ2KMmq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantType.Q3_K:
                _matmulQ3KMmq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantType.Q4_K when Q4KCm1Applies(seqLen, inputDim):
                RecordQ4KCm1PreQuantized(cmdBuf, weights, output, outputDim, inputDim, seqLen);
                break;
            case QuantType.Q4_K:
                _matmulQ4KMmq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q4_k_mmq", outputDim, inputDim, seqLen);
                break;
            case QuantType.Q5_K:
                _matmulQ5KMmq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantType.Q6_K:
                _matmulQ6KMmq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q6_k_mmq", outputDim, inputDim, seqLen);
                break;
            case QuantType.IQ4_XS:
                _matmulIq4XsMmq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
                ProfNote("iq4_xs_mmq", outputDim, inputDim, seqLen);
                break;
            case QuantType.IQ4_NL:
                _matmulIq4NlMmq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantType.Q4_1:
                RecordQ4_1MmqPreQuantized(cmdBuf, weights, output, outputDim, inputDim, seqLen);
                break;
            case QuantType.Q4_0:
                RecordQ4_0MmqPreQuantized(cmdBuf, weights, output, outputDim, inputDim, seqLen);
                break;
            case QuantType.Q5_1:
                RecordQ5_1MmqPreQuantized(cmdBuf, weights, output, outputDim, inputDim, seqLen);
                break;
            default:
                throw new InvalidOperationException($"No prefill MMQ kernel for {qt}.");
        }
    }

    /// <summary>
    /// Issue #71: attempts the fused decode-path chain for a dense-FFN's
    /// gate activation through the down_proj residual store — SwiGLU
    /// activation + Q8_1 quantize collapse into ONE dispatch
    /// (<see cref="SwiGluQuantizeQ8_1FusedKernel"/>), followed by the
    /// existing residual-fused MMVQ GEMV (issue #379). Replaces the
    /// (SwiGLU → barrier → quantize → barrier → MMVQ+residual) chain with
    /// (fused-act-quantize → barrier → MMVQ+residual) — one fewer dispatch
    /// and one fewer barrier per qualifying layer.
    /// </summary>
    /// <remarks>
    /// Only fires for plain SwiGLU (not GeGLU/relu²GLU), Q8_0 down_proj,
    /// decode (<c>seqLen==1</c>), and the same "nothing sits between the raw
    /// result and the residual add" qualification as
    /// <see cref="TryRecordMatmulWithResidualQ8_0"/> (no bias, no LoRA, no
    /// Gemma post-ffn-norm, no BitNet sub-norm — the sub-norm case needs
    /// <c>SiluOutput</c> materialized as an intermediate step the fused
    /// kernel doesn't expose, so it is excluded here and falls back to the
    /// standalone chain, matching BitNet's relu²-GLU gate anyway).
    /// </remarks>
    private bool TryRecordFusedSwiGluQuantizeDownResidual(
        nint cmdBuf, in VulkanWeights.LayerBuffers lw, int seqLen, int intermediateSize)
    {
        if (_swigluQuantQ8Fused is null) return false;
        if (seqLen != 1) return false;
        if (_geglu is not null || _relu2glu is not null) return false;
        if (lw.FfnSubNormWeight is not null) return false;
        if (lw.DownDeviceQuantType != QuantType.Q8_0) return false;
        if (lw.DownBias is not null || _currentLora is not null || lw.PostFfnNormWeight is not null) return false;
        if (_matmulQ8MmvqResidual is null || _state.Q8_1Xq is null || _state.Q8_1Xds is null) return false;
        if ((intermediateSize % SwiGluQuantizeQ8_1FusedKernel.GroupSize) != 0) return false;
        if (QuantizeQ8_1Kernel.PackedBytes(intermediateSize) > _state.Q8_1Xq.Size) return false;
        if (QuantizeQ8_1Kernel.ScaleBytes(intermediateSize) > _state.Q8_1Xds.Size) return false;

        _swigluQuantQ8Fused.Record(cmdBuf, _state.FfnGate, _state.FfnUp, _state.SiluOutput,
            _state.Q8_1Xq, _state.Q8_1Xds, intermediateSize);
        BarrierComputeToCompute(cmdBuf);
        ProfSample("ffn_act");
        DpStamp(cmdBuf, DpCatAct);

        _matmulQ8MmvqResidual.Record(cmdBuf, lw.Down, _state.Q8_1Xq, _state.Q8_1Xds,
            _state.Residual, _state.AddScratch, m: lw.DownOutputDim, k: lw.DownInputDim);
        return true;
    }

    /// <summary>
    /// Issue #379: attempts a single fused dispatch that computes
    /// <c>output = matmul(weights, input) + residual</c> for Q8_0 weights,
    /// replacing the (RecordMatmul → barrier → AddKernel) triple at
    /// residual-connection call sites (o_proj, down_proj). Returns
    /// <c>false</c> when the quant type isn't Q8_0 or the fused kernels /
    /// activation scratch aren't wired — callers must fall back to the
    /// unfused RecordMatmul + AddKernel pair in that case. Only called at
    /// sites that have already confirmed no bias / no LoRA delta / no
    /// intervening in-place norm applies to this projection's output, so the
    /// residual is the ONLY transform between the raw matmul result and the
    /// value that would have been added — required for the fused store's
    /// bit-exact-vs-unfused guarantee to hold.
    /// </summary>
    private bool TryRecordMatmulWithResidualQ8_0(
        nint cmdBuf,
        VulkanDevice.Buffer weights, QuantType weightQt,
        VulkanDevice.Buffer input, VulkanDevice.Buffer residual, VulkanDevice.Buffer output,
        int outputDim, int inputDim, int seqLen)
    {
        // #1161: legacy 4-bit decode GEMV with the residual in its store (Flint's o_proj every layer).
        if (seqLen == 1 && (weightQt == QuantType.Q4_1 ? _matmulQ4_1Mmvq : weightQt == QuantType.Q4_0 ? _matmulQ4_0Mmvq : null) is { HasResidual: true } q4
            && _quantizeQ8_1 is not null && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
            && (inputDim % QuantizeQ8_1Kernel.GroupSize) == 0
            && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
            && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
        {
            _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
            BarrierComputeToCompute(cmdBuf);
            q4.RecordResidual(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, residual, output, m: outputDim, k: inputDim);
            return true;
        }

        if (weightQt != QuantType.Q8_0)
            return false;

        if (seqLen == 1)
        {
            if (_matmulQ8MmvqResidual is null || _quantizeQ8_1 is null
                || _state.Q8_1Xq is null || _state.Q8_1Xds is null
                || (inputDim % QuantizeQ8_1Kernel.GroupSize) != 0
                || QuantizeQ8_1Kernel.PackedBytes(inputDim) > _state.Q8_1Xq.Size
                || QuantizeQ8_1Kernel.ScaleBytes(inputDim) > _state.Q8_1Xds.Size)
            {
                return false;
            }

            _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
            BarrierComputeToCompute(cmdBuf);
            _matmulQ8MmvqResidual.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, residual, output,
                m: outputDim, k: inputDim);
            return true;
        }

        // #2296: 2..16 rows are speculative-verify / short-chunk forwards and must reproduce one-token decode, which the residual-fused MMQ
        // below does not (different float summation order). RecordMatmul serves them on the multi-column GEMV and the caller adds the residual.
        if (SmallRowGemvApplies(weightQt, inputDim, seqLen))
            return false;

        if (_matmulQ8MmqResidual is null || _quantizeQ8_1Rows is null
            || _state.Q8_1XqRows is null || _state.Q8_1XdsRows is null
            || (inputDim % QuantizeQ8_1RowsKernel.GroupSize) != 0
            || !_state.Q8_1RowsFit(seqLen, inputDim)
            || PreferQ8_0Coopmat(seqLen))   // #1150: the residual-fused form is MMQ; fall back to coopmat GEMM + add
        {
            return false;
        }

        _quantizeQ8_1Rows.Record(cmdBuf, input, _state.Q8_1XqRows, _state.Q8_1XdsRows,
            n: seqLen, k: inputDim);
        BarrierComputeToCompute(cmdBuf);
        _matmulQ8MmqResidual.Record(cmdBuf, weights, _state.Q8_1XqRows, _state.Q8_1XdsRows, residual, output,
            m: outputDim, k: inputDim, n: seqLen);
        Q8_0PrefillMmqDispatchCount++;
        return true;
    }

    /// <summary>Load-time default of <see cref="Q4_1PrefillQ8_1"/>: <c>1</c> = on, <c>0</c> = off (kernels not even created), unset = auto.</summary>
    public const string Q4_1PrefillQ8_1EnvVar = "DOTLLM_VK_Q4_1_PREFILL_Q8_1";

    /// <summary>
    /// Whether the Q4_1 prefill quantises its activations to Q8_1 and runs the MMQ (#1235: llama.cpp's and the CPU's #1159 contract) instead
    /// of the F16 coopmat / F32 GEMMs on F32 activations. Effective only where the int8-coopmat or dp4a MMQ was created.
    /// Auto default: on where the device has no Q4_1 F16 coopmat GEMM (RTX 3060: the dp4a MMQ is 8-12x the F32 GEMM at Flint's shapes);
    /// off where it has one (8060S: that GEMM, tuned in #1161, ran Flint's dense pp512 projections in 2.12 ms against 2.40 ms for the
    /// int8-coopmat MMQ, at equal wikitext PPL), so the default never slows prefill.
    /// </summary>
    public bool Q4_1PrefillQ8_1 { get; set; }

    /// <summary>Q4_1 prefill projections that ran on Q8_1 activations (#1235; test hook).</summary>
    internal long Q4_1MmqDispatchCount { get; private set; }

    /// <summary>
    /// The Q4_1 prefill on Q8_1 activations (#1235): quantise the <c>[seqLen, inputDim]</c> activation row-wise, then the int8-coopmat or
    /// dp4a MMQ. Returns <see langword="false"/> (nothing recorded) when neither kernel is wired or the rows scratch cannot hold the input.
    /// </summary>
    private bool TryRecordQ4_1Mmq(nint cmdBuf, VulkanDevice.Buffer weights, VulkanDevice.Buffer input, VulkanDevice.Buffer output,
        int outputDim, int inputDim, int seqLen)
    {
        if (!HasMmqPrefillKernel(QuantType.Q4_1, inputDim) || _quantizeQ8_1Rows is null
            || _state.Q8_1XqRows is not { } xq || _state.Q8_1XdsRows is not { } xds || !_state.Q8_1RowsFit(seqLen, inputDim))
            return false;
        // The rows scratch is shared: order this quantize after any GEMM still reading it (callers may record projections back to back).
        BarrierComputeToCompute(cmdBuf);
        _quantizeQ8_1Rows.Record(cmdBuf, input, xq, xds, n: seqLen, k: inputDim);
        BarrierComputeToCompute(cmdBuf);
        RecordQ4_1MmqPreQuantized(cmdBuf, weights, output, outputDim, inputDim, seqLen);
        return true;
    }

    /// <summary>The Q4_1 MMQ (#1235) on the already quantised rows scratch.</summary>
    private void RecordQ4_1MmqPreQuantized(nint cmdBuf, VulkanDevice.Buffer weights, VulkanDevice.Buffer output, int outputDim, int inputDim, int seqLen)
    {
        var xq = _state.Q8_1XqRows!;
        var xds = _state.Q8_1XdsRows!;
        if (_matmulQ4_1MmqCm1 is { } cm1)
        {
            cm1.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
            ProfNote("q4_1_mmq_cm1", outputDim, inputDim, seqLen);
        }
        else
        {
            _matmulQ4_1Mmq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
            ProfNote("q4_1_mmq", outputDim, inputDim, seqLen);
        }
        Q4_1MmqDispatchCount++;
    }

    /// <summary>#2425 lever 3, opt-in: <c>1</c> = Q4_K prefill quantises its activations to Q8_1 and runs the 128 x 128-tile int8-coopmat GEMM.</summary>
    public const string Q4KPrefillQ8_1EnvVar = "DOTLLM_VK_Q4_K_PREFILL_Q8_1";

    /// <summary>
    /// Whether the dense Q4_K prefill runs on Q8_1 activations and int8 cooperative matrices (llama.cpp's contract) instead of the F16 coopmat
    /// GEMM (#2425; test hook for same-process A/B). Effective only where <see cref="Q4KPrefillQ8_1EnvVar"/> created the kernel. The norm and
    /// the SwiGLU keep their F32 outputs on this path, so LoRA deltas read them unchanged.
    /// </summary>
    internal bool Q4KPrefillQ8_1 { get; set; }

    /// <summary>Q4_K prefill projections that ran on the int8-coopmat GEMM (#2425; test hook).</summary>
    internal long Q4KCm1DispatchCount { get; private set; }

    private bool Q4KCm1Applies(int seqLen, int inputDim)
        => Q4KPrefillQ8_1 && _matmulQ4KMmqCm1 is { } cm1 && _quantizeQ8_1Rows is not null && PreferQ4KCoopmat(seqLen)
            && cm1.SupportsK(inputDim) && _state.Q8_1RowsFit(seqLen, inputDim);

    /// <summary>The Q4_K int8-coopmat GEMM (#2425) on the already quantised rows scratch.</summary>
    private void RecordQ4KCm1PreQuantized(nint cmdBuf, VulkanDevice.Buffer weights, VulkanDevice.Buffer output, int outputDim, int inputDim, int seqLen)
    {
        _matmulQ4KMmqCm1!.Record(cmdBuf, weights, _state.Q8_1XqRows!, _state.Q8_1XdsRows!, output, m: outputDim, k: inputDim, n: seqLen);
        ProfNote("q4_k_mmq_cm1", outputDim, inputDim, seqLen);
        Q4KCm1DispatchCount++;
    }

    /// <summary>Load-time default of <see cref="Q4_0PrefillQ8_1"/>: <c>1</c> = on, <c>0</c> = off (kernels not even created), unset = on.</summary>
    public const string Q4_0PrefillQ8_1EnvVar = "DOTLLM_VK_Q4_0_PREFILL_Q8_1";

    /// <summary>
    /// Whether the dense Q4_0 prefill quantises its activations to Q8_1 and runs the MMQ (#1447: llama.cpp's and the CPU's #1159
    /// contract) instead of the F16 coopmat / F32 GEMMs on F32 activations. Effective only where the int8-coopmat or dp4a MMQ was created.
    /// Default ON (unlike Q4_1, where the F16 coopmat GEMM wins on the 8060S): Llama-3.2-1B/3B pure Q4_0 on the 8060S, paired A/B in both
    /// orders, pp128 4.0-4.2k -> 6.5-6.9k tok/s, pp512 6.1-6.6k -> 6.9-7.3k (3B: 2.37-2.42k -> 2.78-2.82k), pp2048 5.1k -> 5.4-5.5k; decode
    /// unchanged; wikitext PPL 16.614 against the CPU's 16.614 (the F16/F32-activation path: 16.583).
    /// </summary>
    public bool Q4_0PrefillQ8_1 { get; set; }

    /// <summary>Q4_0 prefill projections that ran on Q8_1 activations (#1447; test hook).</summary>
    internal long Q4_0MmqDispatchCount { get; private set; }

    /// <summary>The Q4_0 prefill on Q8_1 activations (#1447); see <see cref="TryRecordQ4_1Mmq"/>.</summary>
    private bool TryRecordQ4_0Mmq(nint cmdBuf, VulkanDevice.Buffer weights, VulkanDevice.Buffer input, VulkanDevice.Buffer output,
        int outputDim, int inputDim, int seqLen)
    {
        if (!HasMmqPrefillKernel(QuantType.Q4_0, inputDim) || _quantizeQ8_1Rows is null
            || _state.Q8_1XqRows is not { } xq || _state.Q8_1XdsRows is not { } xds || !_state.Q8_1RowsFit(seqLen, inputDim))
            return false;
        BarrierComputeToCompute(cmdBuf);
        _quantizeQ8_1Rows.Record(cmdBuf, input, xq, xds, n: seqLen, k: inputDim);
        BarrierComputeToCompute(cmdBuf);
        RecordQ4_0MmqPreQuantized(cmdBuf, weights, output, outputDim, inputDim, seqLen);
        return true;
    }

    /// <summary>The Q5_1 prefill on Q8_1 activations (#1613); see <see cref="TryRecordQ4_1Mmq"/>.</summary>
    private bool TryRecordQ5_1Mmq(nint cmdBuf, VulkanDevice.Buffer weights, VulkanDevice.Buffer input, VulkanDevice.Buffer output,
        int outputDim, int inputDim, int seqLen)
    {
        if (!HasMmqPrefillKernel(QuantType.Q5_1, inputDim) || _quantizeQ8_1Rows is null
            || _state.Q8_1XqRows is not { } xq || _state.Q8_1XdsRows is not { } xds || !_state.Q8_1RowsFit(seqLen, inputDim))
            return false;
        BarrierComputeToCompute(cmdBuf);
        _quantizeQ8_1Rows.Record(cmdBuf, input, xq, xds, n: seqLen, k: inputDim);
        BarrierComputeToCompute(cmdBuf);
        RecordQ5_1MmqPreQuantized(cmdBuf, weights, output, outputDim, inputDim, seqLen);
        return true;
    }

    /// <summary>The Q5_1 MMQ (#1613) on the already quantised rows scratch.</summary>
    private void RecordQ5_1MmqPreQuantized(nint cmdBuf, VulkanDevice.Buffer weights, VulkanDevice.Buffer output, int outputDim, int inputDim, int seqLen)
    {
        var xq = _state.Q8_1XqRows!;
        var xds = _state.Q8_1XdsRows!;
        if (_matmulQ5_1MmqCm1 is { } cm1)
        {
            cm1.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
            ProfNote("q5_1_mmq_cm1", outputDim, inputDim, seqLen);
        }
        else
        {
            _matmulQ5_1Mmq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
            ProfNote("q5_1_mmq", outputDim, inputDim, seqLen);
        }
        Q5_1FastDispatchCount++;
    }

    /// <summary>The Q4_0 MMQ (#1447) on the already quantised rows scratch.</summary>
    private void RecordQ4_0MmqPreQuantized(nint cmdBuf, VulkanDevice.Buffer weights, VulkanDevice.Buffer output, int outputDim, int inputDim, int seqLen)
    {
        var xq = _state.Q8_1XqRows!;
        var xds = _state.Q8_1XdsRows!;
        if (_matmulQ4_0MmqCm1 is { } cm1)
        {
            cm1.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
            ProfNote("q4_0_mmq_cm1", outputDim, inputDim, seqLen);
        }
        else
        {
            _matmulQ4_0Mmq!.Record(cmdBuf, weights, xq, xds, output, m: outputDim, k: inputDim, n: seqLen);
            ProfNote("q4_0_mmq", outputDim, inputDim, seqLen);
        }
        Q4_0MmqDispatchCount++;
    }

    /// <summary>
    /// One legacy 4-bit projection (Q4_0 #1018 / Q4_1 #1171) on the native kernels. Decode: dp4a MMVQ against the Q8_1 activation when the
    /// scratch exists, else the F32-in GEMV. Prefill: Q4_1 / Q4_0 on Q8_1 activations (#1235 / #1447) where wired, else the 128x128x4 coopmat GEMM, else the
    /// tiled F32 GEMM.
    /// </summary>
    private void RecordLegacyQ4Matmul(
        nint cmdBuf, QuantType qt,
        MatMulQ4_0GemvF32Kernel? gemv, MatMulQ4_0GemmF32Kernel? gemm, MatMulQ4_0MmvqKernel? mmvq, MatMulQ4_0GemmCoopmatKernel? coopmat,
        VulkanDevice.Buffer weights, VulkanDevice.Buffer input, VulkanDevice.Buffer output,
        int outputDim, int inputDim, int seqLen)
    {
        if (gemv is null || gemm is null)
            throw new InvalidOperationException($"{qt} weights are device-resident but the {qt} kernels were not created.");
        bool q41 = qt == QuantType.Q4_1;
        if (seqLen > 1 && q41 && TryRecordQ4_1Mmq(cmdBuf, weights, input, output, outputDim, inputDim, seqLen))
            return;
        if (seqLen > 1 && qt == QuantType.Q4_0 && TryRecordQ4_0Mmq(cmdBuf, weights, input, output, outputDim, inputDim, seqLen))
            return;
        if (seqLen == 1)
        {
            if (mmvq is not null && _quantizeQ8_1 is not null
                && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                && (inputDim % QuantizeQ8_1Kernel.GroupSize) == 0
                && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
            {
                _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                BarrierComputeToCompute(cmdBuf);
                mmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output, m: outputDim, k: inputDim);
                ProfNote(q41 ? "q4_1_mmvq" : "q4_0_mmvq", outputDim, inputDim, seqLen);
            }
            else
            {
                gemv.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                ProfNote(q41 ? "q4_1_f32gemv" : "q4_0_f32gemv", outputDim, inputDim, seqLen);
            }
        }
        else if (coopmat is not null)
        {
            coopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
            ProfNote(q41 ? "q4_1_coopmat" : "q4_0_coopmat", outputDim, inputDim, seqLen);
        }
        else
        {
            gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
            ProfNote(q41 ? "q4_1_f32gemm" : "q4_0_f32gemm", outputDim, inputDim, seqLen);
        }
    }

    /// <summary>
    /// Dense TERN_B64_F16 matmul: quantize the F32 activation rows to Q8_1 (multi-row house quantizer), then the packed-ternary dp4a kernel.
    /// A barrier first orders the shared rows scratch against any earlier reader (several projections quantize into it back to back).
    /// </summary>
    private void RecordTernDenseMatmul(nint cmdBuf, VulkanDevice.Buffer weights, VulkanDevice.Buffer input, VulkanDevice.Buffer output,
        int outputDim, int inputDim, int seqLen)
    {
        if (_matmulTern is null || _quantizeQ8_1Rows is null || !_state.Q8_1RowsFit(seqLen, inputDim) || (inputDim % MatMulTernB64Kernel.GroupSize) != 0)
            throw new NotSupportedException(
                $"TERN_B64_F16 projection [{outputDim} x {inputDim}], {seqLen} rows: the packed-ternary kernel or its Q8_1 activation scratch is unavailable.");
        BarrierComputeToCompute(cmdBuf);
        _quantizeQ8_1Rows.Record(cmdBuf, input, _state.Q8_1XqRows!, _state.Q8_1XdsRows!, n: seqLen, k: inputDim);
        BarrierComputeToCompute(cmdBuf);
        _matmulTern.Record(cmdBuf, weights, _state.Q8_1XqRows!, _state.Q8_1XdsRows!, output, m: outputDim, k: inputDim, n: seqLen);
        TernDenseDispatchCount++;
        ProfNote("tern_b64_mmvq", outputDim, inputDim, seqLen);
    }

    /// <summary>Smallest prefill row count for the F16-activation ffn-down (#2425; same switch and default as the hybrid host).</summary>
    private static readonly int F16ActMinSeqLen =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_F16_ACT_MIN_N"), out int f16n) && f16n > 0 ? f16n : 384;

    /// <summary>Prefill ffn-down projections that ran on the F16-activation GEMM (#2425; test hook).</summary>
    internal long F16ActivationDownCount { get; private set; }

    /// <summary>Per-instance switch for the F16-activation ffn-down (#2425; test hook for same-process A/B; the env opt-out removes the kernel).</summary>
    internal bool F16ActivationDownEnabled { get; set; } = true;

    /// <summary>Whether this device has the F16-output SwiGLU and the F16-activation Q4_K coopmat GEMM (#2425; test hook).</summary>
    internal bool HasF16ActivationDownKernels => _swiglu.HasF16Out && _matmulQ4KGemmCoopmat?.F16Activation is not null;

    /// <summary>
    /// #2425 lever 2: wide-K Q4_K down projection at prefill. The SwiGLU writes F16 (packed halves into <c>SiluOutput</c>) and the
    /// F16-activation twin of the Q4_K coopmat GEMM reads it: half the activation traffic of the F32 operand, which at k = 19968 and
    /// 512 rows (40.9 MB) does not fit the Infinity Cache. Equivalent, not bit-identical (the coopmat GEMM stages B as F16 anyway).
    /// Removes an F32 hot-path store (CLAUDE.md precision rule 1). Plain SwiGLU only; LoRA, BitNet sub-norm and the other GLUs keep F32.
    /// Opt out with <c>DOTLLM_VK_F16_ACT=0</c>. Records the activation and the GEMM; the caller adds the trailing barrier.
    /// </summary>
    private bool TryRecordF16ActivationDown(nint cmdBuf, in VulkanWeights.LayerBuffers lw, int seqLen, int intermediate)
    {
        if (!F16ActivationDownEnabled || seqLen < F16ActMinSeqLen || _geglu is not null || _relu2glu is not null || lw.FfnSubNormWeight is not null
            || _currentLora is not null || !_swiglu.HasF16Out || lw.DownInputDim != intermediate || Q4KCm1Applies(seqLen, lw.DownInputDim))
            return false;
        if (lw.DownDeviceQuantType != QuantType.Q4_K || lw.DownInputDim < F16ActivationMinK || (lw.DownInputDim % 256) != 0
            || !PreferQ4KCoopmat(seqLen) || _matmulQ4KGemmCoopmat!.F16Activation is not { } f16Gemm)
            return false;
        _swiglu.RecordF16Out(cmdBuf, _state.FfnGate, _state.FfnUp, _state.SiluOutput, checked(seqLen * intermediate));
        BarrierComputeToCompute(cmdBuf);
        ProfSample("ffn_act");
        DpStamp(cmdBuf, DpCatAct);
        f16Gemm.Record(cmdBuf, lw.Down, _state.SiluOutput, _state.NormOutput, m: lw.DownOutputDim, k: lw.DownInputDim, n: seqLen);
        ProfNote("q4_k_coopmat_f16act", lw.DownOutputDim, lw.DownInputDim, seqLen);
        F16ActivationDownCount++;
        return true;
    }

    /// <summary>Post-norm + residual tails recorded as one fused pass (#2425 D2; test hook).</summary>
    internal long NormResidualTailCount { get; private set; }

    /// <summary>Per-instance switch for the fused post-norm + residual tail (#2425; test hook; <c>DOTLLM_VULKAN_DISABLE_RMSNORM_ADD=1</c> removes the kernel).</summary>
    internal bool NormResidualTailEnabled { get; set; } = true;

    /// <summary>Whether the fused norm + residual kernel exists on this device (#2425; test hook).</summary>
    internal bool HasNormResidualTailKernel => _rmsnorm.HasResidualAdd;

    /// <summary>
    /// #2425 D2: sandwich-norm tail <c>AddScratch = Residual + rmsnorm(NormOutput) * w</c> (eps = the post-norm epsilon) in one dispatch instead
    /// of an in-place norm, a barrier and the residual add. Bit-identical to the two passes. Declined (nothing recorded) without a post-norm
    /// weight, with the Granite residual multiplier in between, or without the kernel.
    /// </summary>
    private bool TryRecordNormResidualTail(nint cmdBuf, VulkanDevice.Buffer? postNormWeight, int seqLen, int hiddenSize)
    {
        if (postNormWeight is null || !NormResidualTailEnabled || _residualScale != 1.0f || !_rmsnorm.HasResidualAdd)
            return false;
        _rmsnorm.RecordResidualAdd(cmdBuf, _state.NormOutput, postNormWeight, _state.Residual, _state.AddScratch,
            rowCount: seqLen, n: hiddenSize, eps: _postNormEps);
        NormResidualTailCount++;
        return true;
    }

    private void RecordMatmul(
        nint cmdBuf,
        VulkanDevice.Buffer weights, QuantType weightQt,
        VulkanDevice.Buffer input, VulkanDevice.Buffer output,
        int outputDim, int inputDim, int seqLen)
    {
        // TERN_B64_F16 overlay tensor (#1706 S3): packed-ternary dp4a matmul on the house Q8_1 row quantisation. Taken first: every other arm
        // below would reinterpret or widen the packed blocks (a ternary tensor is never expanded).
        if (weightQt == QuantType.TERN_B64_F16)
        {
            RecordTernDenseMatmul(cmdBuf, weights, input, output, outputDim, inputDim, seqLen);
            return;
        }

        // NVFP4 (#1579): read in place by the packed kernels; the per-tensor X.scale multiplies the F32 output. Taken before the small-row
        // and IQ F16-scratch arms below, which would otherwise expand the weight (CLAUDE.md rule 2) or drop the scale.
        if (weightQt == QuantType.NVFP4)
        {
            float scale = VulkanNvfp4Scales.Get(weights);
            if (seqLen > 1 && _matmulNvfp4Coopmat is not null)
                _matmulNvfp4Coopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen, scale: scale);
            else
                (_matmulNvfp4 ?? throw new InvalidOperationException("NVFP4 matmul kernel was not created."))
                    .Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen, scale: scale);
            Nvfp4MatmulCount++;
            return;
        }

        // Small-row multi-column GEMVs (#996): 2..4 rows read the weights once instead of running the prefill GEMM / MMQ.
        if (seqLen > 1 && TryRecordSmallRowGemv(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen))
            return;

        // #1677: dense IQ1_S / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S prefill decodes the sub-blocks inside the coopmat tile load: no F16 copy of
        // the weight exists (PRECISION.md VX4). Any seqLen > 1 (the alternatives are the F16 scratch at >= 32 tokens and the scalar F32 GEMM
        // below it); the 2..16-row multi-column GEMVs above keep precedence.
        if (seqLen > 1 && (inputDim % MatMulIqGemmCoopmatKernel.GroupSize) == 0 && NativeIqCoopmat(weightQt) is { } iqCoopmat)
        {
            iqCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
            ProfNote("iq_coopmat", outputDim, inputDim, seqLen);
            return;
        }

        // IQ1/IQ2/IQ3 prefill: dequant to F16 scratch + coopmat GEMM instead of the scalar tiled GEMM (#621).
        if (seqLen > 1 && _iqF16Prefill is not null
            && _iqF16Prefill.TryRecord(cmdBuf, weightQt, weights, input, output, outputDim, inputDim, seqLen))
            return;

        if (weightQt == QuantType.Q8_0)
        {
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #46): quantize the F32
                // activation row to Q8_1, then run the integer-dot GEMV.
                // Falls back to the F32-in GEMV when the path isn't wired
                // (no integer-dot support / SPV missing / env opt-out) or the
                // shapes don't qualify.
                if (_matmulQ8Mmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % QuantizeQ8_1Kernel.GroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulQ8Mmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulQ8.Record(cmdBuf, weights, input, output,
                        m: outputDim, k: inputDim);
                }
            }
            else if (_matmulQ8Mmq is not null && _quantizeQ8_1Rows is not null
                && _state.Q8_1XqRows is not null && _state.Q8_1XdsRows is not null
                && (inputDim % QuantizeQ8_1RowsKernel.GroupSize) == 0
                && _state.Q8_1RowsFit(seqLen, inputDim)
                && !PreferQ8_0Coopmat(seqLen))
            {
                // dp4a MMQ prefill path (issue #50): quantize the F32 activation
                // B-matrix to Q8_1 row-wise, then run the integer-dot GEMM. The
                // compute-bound seqLen>1 analogue of the MMVQ decode GEMV; the
                // integer-dot inner loop replaces the per-element dequant FMA of
                // the FP GEMM. Falls through to coopmat / scalar when the path
                // isn't wired or the activation scratch can't hold [N, K], and
                // yields to the coopmat GEMM where PreferQ8_0Coopmat says so (#1150).
                _quantizeQ8_1Rows.Record(cmdBuf, input, _state.Q8_1XqRows, _state.Q8_1XdsRows,
                    n: seqLen, k: inputDim);
                BarrierComputeToCompute(cmdBuf);
                _matmulQ8Mmq.Record(cmdBuf, weights, _state.Q8_1XqRows, _state.Q8_1XdsRows, output,
                    m: outputDim, k: inputDim, n: seqLen);
                Q8_0PrefillMmqDispatchCount++;
                ProfNote("q8_0_mmq", outputDim, inputDim, seqLen);
            }
            else if (_matmulQ8GemmCoopmat is not null)
            {
                // F16-operand / F32-accumulate blocked coopmat GEMM: the gfx1151 default above
                // Q8_0CoopmatPreferSeqLen rows (#1150: 1.10-1.25x the MMQ and closer to an F32
                // reference), and the fallback everywhere the MMQ path isn't wired.
                _matmulQ8GemmCoopmat.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                Q8_0PrefillCoopmatDispatchCount++;
                ProfNote("q8_0_coopmat", outputDim, inputDim, seqLen);
            }
            else
            {
                _matmulQ8Gemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q8_0_f32gemm", outputDim, inputDim, seqLen);
            }
        }
        else if (weightQt == QuantType.Q5_0)
        {
            // Q5_0 (#344): 32-element blocks, 22 bytes each (fp16 scale + 4-byte qh
            // bitfield + 16 packed nibble bytes). Alignment (inputDim % 32 == 0) is
            // enforced upstream by VulkanWeights.KeepQ5_0OnDevice. No MMVQ/MMQ
            // integer-dot variants yet — decode goes through the F32-in GEMV,
            // prefill through the 16x16-tiled F32-in GEMM. Reaching the trailing
            // generic-F32 `else` instead would reinterpret packed Q5_0 blocks as
            // floats: no crash, silently wrong logits — hence this branch is the
            // load-bearing half of making Q5_0 device-resident.
            if (seqLen == 1)
            {
                _matmulQ5_0.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
                ProfNote("q5_0_f32gemv", outputDim, inputDim, seqLen);
            }
            else if (PreferQ5_0Coopmat(seqLen) && (inputDim % 32) == 0)
            {
                _matmulQ5_0GemmCoopmat!.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q5_0_coopmat", outputDim, inputDim, seqLen);
            }
            else
            {
                _matmulQ5_0Gemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q5_0_f32gemm", outputDim, inputDim, seqLen);
            }
        }
        else if (weightQt == QuantType.Q5_1)
        {
            // Q5_1 (#1600 / #1613): 24-byte word-aligned blocks, value d * q + m; inputDim % 32 == 0 is enforced by VulkanWeights.KeepQ5_1OnDevice.
            // Decode: dp4a MMVQ on the shared Q8_1 row, else the F32-in GEMV. Prefill: int8-coopmat / dp4a MMQ on Q8_1 rows, else the F16
            // coopmat GEMM, else the tiled F32-in GEMM. Reaching the trailing generic-F32 `else` instead would reinterpret packed blocks as floats.
            Q5_1DenseDispatchCount++;
            if (seqLen > 1 && Q5_1FastEnabled && TryRecordQ5_1Mmq(cmdBuf, weights, input, output, outputDim, inputDim, seqLen))
            {
                // recorded
            }
            else if (seqLen == 1 && Q5_1FastEnabled && _matmulQ5_1Mmvq is not null && _quantizeQ8_1 is not null
                && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                && (inputDim % QuantizeQ8_1Kernel.GroupSize) == 0
                && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
            {
                _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                BarrierComputeToCompute(cmdBuf);
                _matmulQ5_1Mmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output, m: outputDim, k: inputDim);
                Q5_1FastDispatchCount++;
                ProfNote("q5_1_mmvq", outputDim, inputDim, seqLen);
            }
            else if (seqLen == 1)
            {
                _matmulQ5_1Gemv!.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                ProfNote("q5_1_f32gemv", outputDim, inputDim, seqLen);
            }
            else if (Q5_1FastEnabled && _matmulQ5_1GemmCoopmat is not null)
            {
                _matmulQ5_1GemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                Q5_1FastDispatchCount++;
                ProfNote("q5_1_coopmat", outputDim, inputDim, seqLen);
            }
            else
            {
                _matmulQ5_1GemmF32!.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q5_1_f32gemm", outputDim, inputDim, seqLen);
            }
        }
        else if (weightQt == QuantType.Q4_0)
        {
            // Native Q4_0 (#1018): 18-byte blocks (fp16 scale + 16 nibble bytes), value d * (nibble - 8); inputDim % 32 == 0 is enforced by
            // VulkanWeights.KeepQ4_0OnDevice.
            RecordLegacyQ4Matmul(cmdBuf, weightQt, _matmulQ4_0, _matmulQ4_0Gemm, _matmulQ4_0Mmvq, _matmulQ4_0GemmCoopmat,
                weights, input, output, outputDim, inputDim, seqLen);
        }
        else if (weightQt == QuantType.Q4_1)
        {
            // Native Q4_1 (#1171): 20-byte blocks (fp16 d, fp16 m, 16 nibble bytes), value d * nibble + m; VulkanWeights.KeepQ4_1OnDevice.
            RecordLegacyQ4Matmul(cmdBuf, weightQt, _matmulQ4_1, _matmulQ4_1Gemm, _matmulQ4_1Mmvq, _matmulQ4_1GemmCoopmat,
                weights, input, output, outputDim, inputDim, seqLen);
        }
        else if (weightQt == QuantType.Q2_K)
        {
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #339); F32-in fallback otherwise.
                if (_matmulQ2KMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulQ2KMmvqKernel.Q2KGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulQ2KMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulQ2K.Record(cmdBuf, weights, input, output,
                        m: outputDim, k: inputDim);
                }
            }
            else if (PreferQ2KCoopmat(seqLen) && (inputDim % 256) == 0)
            {
                _matmulQ2KGemmCoopmat!.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q2_k_coopmat", outputDim, inputDim, seqLen);
            }
            else if (_matmulQ2KMmq is not null && _quantizeQ8_1Rows is not null
                && _state.Q8_1XqRows is not null && _state.Q8_1XdsRows is not null
                && (inputDim % MatMulQ2KMmqKernel.Q2KGroupSize) == 0
                && _state.Q8_1RowsFit(seqLen, inputDim))
            {
                // dp4a MMQ prefill path (issue #344).
                _quantizeQ8_1Rows.Record(cmdBuf, input, _state.Q8_1XqRows, _state.Q8_1XdsRows,
                    n: seqLen, k: inputDim);
                BarrierComputeToCompute(cmdBuf);
                _matmulQ2KMmq.Record(cmdBuf, weights, _state.Q8_1XqRows, _state.Q8_1XdsRows, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
            else
            {
                _matmulQ2KGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantType.Q3_K)
        {
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #339); F32-in fallback otherwise.
                if (_matmulQ3KMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulQ3KMmvqKernel.Q3KGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulQ3KMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulQ3K.Record(cmdBuf, weights, input, output,
                        m: outputDim, k: inputDim);
                }
            }
            else if (PreferQ3KCoopmat(seqLen) && (inputDim % 256) == 0)
            {
                _matmulQ3KGemmCoopmat!.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q3_k_coopmat", outputDim, inputDim, seqLen);
            }
            else if (_matmulQ3KMmq is not null && _quantizeQ8_1Rows is not null
                && _state.Q8_1XqRows is not null && _state.Q8_1XdsRows is not null
                && (inputDim % MatMulQ3KMmqKernel.Q3KGroupSize) == 0
                && _state.Q8_1RowsFit(seqLen, inputDim))
            {
                // dp4a MMQ prefill path (issue #344).
                _quantizeQ8_1Rows.Record(cmdBuf, input, _state.Q8_1XqRows, _state.Q8_1XdsRows,
                    n: seqLen, k: inputDim);
                BarrierComputeToCompute(cmdBuf);
                _matmulQ3KMmq.Record(cmdBuf, weights, _state.Q8_1XqRows, _state.Q8_1XdsRows, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
            else
            {
                _matmulQ3KGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantType.Q4_K)
        {
            // Q4_K_M decode-path GEMV (seqLen==1) or prefill-path tiled GEMM.
            // No coopmat variant in Phase 1 — follow-up ticket.
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #52): quantize the F32 activation
                // row to Q8_1, then run the integer-dot Q4_K GEMV. Reuses the
                // same Q8_1 activation scratch as the Q8_0 MMVQ path (the
                // activation quant is weight-format-independent). Falls back to
                // the F32-in Q4_K GEMV when the path isn't wired (no integer-dot
                // support / SPV missing / env opt-out) or the shapes don't
                // qualify (Q4_K needs inputDim % 256 == 0).
                if (_matmulQ4KMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulQ4KMmvqKernel.Q4KGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulQ4KMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulQ4K.Record(cmdBuf, weights, input, output,
                        m: outputDim, k: inputDim);
                }
            }
            else if (Q4KCm1Applies(seqLen, inputDim))
            {
                // The rows scratch is shared: order this quantize after any GEMM still reading it.
                BarrierComputeToCompute(cmdBuf);
                _quantizeQ8_1Rows!.Record(cmdBuf, input, _state.Q8_1XqRows!, _state.Q8_1XdsRows!, n: seqLen, k: inputDim);
                BarrierComputeToCompute(cmdBuf);
                RecordQ4KCm1PreQuantized(cmdBuf, weights, output, outputDim, inputDim, seqLen);
            }
            else if (PreferQ4KCoopmat(seqLen) && (inputDim % 256) == 0)
            {
                _matmulQ4KGemmCoopmat!.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q4_k_coopmat", outputDim, inputDim, seqLen);
            }
            else if (_matmulQ4KMmq is not null && _quantizeQ8_1Rows is not null
                && _state.Q8_1XqRows is not null && _state.Q8_1XdsRows is not null
                && (inputDim % MatMulQ4KMmqKernel.Q4KGroupSize) == 0
                && _state.Q8_1RowsFit(seqLen, inputDim))
            {
                // dp4a MMQ prefill path (issue #340): quantize the F32 activation
                // B-matrix to Q8_1 row-wise, then run the integer-dot Q4_K GEMM.
                // The compute-bound seqLen>1 analogue of the Q4_K MMVQ decode GEMV;
                // replaces the dequant→FP GEMM. Falls through to the F32-in GEMM
                // when not wired or the activation scratch can't hold [N, K].
                _quantizeQ8_1Rows.Record(cmdBuf, input, _state.Q8_1XqRows, _state.Q8_1XdsRows,
                    n: seqLen, k: inputDim);
                BarrierComputeToCompute(cmdBuf);
                _matmulQ4KMmq.Record(cmdBuf, weights, _state.Q8_1XqRows, _state.Q8_1XdsRows, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q4_k_mmq", outputDim, inputDim, seqLen);
            }
            else
            {
                _matmulQ4KGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q4_k_f32gemm", outputDim, inputDim, seqLen);
            }
        }
        else if (weightQt == QuantType.Q5_K)
        {
            // Q5_K_M decode-path GEMV (seqLen==1) or prefill-path tiled GEMM.
            // Same dispatch shape as Q4_K — same alignment requirement
            // (inputDim % 256 == 0, enforced by the upload path).
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #338) — sibling of Q4_K/Q6_K;
                // falls back to the F32-in Q5_K GEMV when not wired or unaligned.
                if (_matmulQ5KMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulQ5KMmvqKernel.Q5KGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulQ5KMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulQ5K.Record(cmdBuf, weights, input, output,
                        m: outputDim, k: inputDim);
                }
            }
            else if (PreferQ5KCoopmat(seqLen) && (inputDim % 256) == 0)
            {
                _matmulQ5KGemmCoopmat!.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q5_k_coopmat", outputDim, inputDim, seqLen);
            }
            else if (_matmulQ5KMmq is not null && _quantizeQ8_1Rows is not null
                && _state.Q8_1XqRows is not null && _state.Q8_1XdsRows is not null
                && (inputDim % MatMulQ5KMmqKernel.Q5KGroupSize) == 0
                && _state.Q8_1RowsFit(seqLen, inputDim))
            {
                // dp4a MMQ prefill path (issue #342): sibling of the Q4_K MMQ +
                // the qh 5th bit. Quantize the F32 activation B-matrix to Q8_1
                // row-wise, then run the integer-dot Q5_K GEMM.
                _quantizeQ8_1Rows.Record(cmdBuf, input, _state.Q8_1XqRows, _state.Q8_1XdsRows,
                    n: seqLen, k: inputDim);
                BarrierComputeToCompute(cmdBuf);
                _matmulQ5KMmq.Record(cmdBuf, weights, _state.Q8_1XqRows, _state.Q8_1XdsRows, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
            else
            {
                _matmulQ5KGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantType.Q6_K)
        {
            // Q6_K_M decode-path GEMV (seqLen==1) or prefill-path tiled GEMM.
            // Same dispatch shape as Q4_K / Q5_K — same alignment requirement
            // (inputDim % 256 == 0, enforced by the upload path). No coopmat
            // variant in Phase 1 — follow-up ticket sibling of the Q4_K /
            // Q5_K coopmat work.
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #338): quantize the F32 activation
                // row to Q8_1, then run the integer-dot Q6_K GEMV. Reuses the same
                // Q8_1 activation scratch as the Q8_0 / Q4_K MMVQ paths. Falls back
                // to the F32-in Q6_K GEMV when not wired (no integer-dot / SPV
                // missing) or the shapes don't qualify (Q6_K needs inputDim % 256 == 0).
                if (_matmulQ6KMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulQ6KMmvqKernel.Q6KGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulQ6KMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulQ6K.Record(cmdBuf, weights, input, output,
                        m: outputDim, k: inputDim);
                }
            }
            else if (PreferQ6KCoopmat(seqLen) && (inputDim % 256) == 0)
            {
                _matmulQ6KGemmCoopmat!.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q6_k_coopmat", outputDim, inputDim, seqLen);
            }
            else if (_matmulQ6KMmq is not null && _quantizeQ8_1Rows is not null
                && _state.Q8_1XqRows is not null && _state.Q8_1XdsRows is not null
                && (inputDim % MatMulQ6KMmqKernel.Q6KGroupSize) == 0
                && _state.Q8_1RowsFit(seqLen, inputDim))
            {
                // dp4a MMQ prefill path (issue #341): quantize the F32 activation
                // B-matrix to Q8_1 row-wise, then run the integer-dot Q6_K GEMM —
                // the seqLen>1 analogue of the Q6_K MMVQ decode GEMV. Completes the
                // Q4_K_M prefill win (#340 left ffn_down/attn_v on dequant→FP).
                _quantizeQ8_1Rows.Record(cmdBuf, input, _state.Q8_1XqRows, _state.Q8_1XdsRows,
                    n: seqLen, k: inputDim);
                BarrierComputeToCompute(cmdBuf);
                _matmulQ6KMmq.Record(cmdBuf, weights, _state.Q8_1XqRows, _state.Q8_1XdsRows, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q6_k_mmq", outputDim, inputDim, seqLen);
            }
            else
            {
                _matmulQ6KGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("q6_k_f32gemm", outputDim, inputDim, seqLen);
            }
        }
        else if (weightQt == QuantType.IQ4_NL)
        {
            // IQ4_NL: 32-element block alignment (inputDim % 32 == 0, enforced
            // by the upload path's KeepIq4NlOnDevice predicate).
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #339); F32-in fallback otherwise.
                if (_matmulIq4NlMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulIq4NlMmvqKernel.Iq4NlGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulIq4NlMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulIq4Nl.Record(cmdBuf, weights, input, output,
                        m: outputDim, k: inputDim);
                }
            }
            else if (_matmulIq4NlMmq is not null && _quantizeQ8_1Rows is not null
                && _state.Q8_1XqRows is not null && _state.Q8_1XdsRows is not null
                && (inputDim % MatMulIq4NlMmqKernel.Iq4NlGroupSize) == 0
                && _state.Q8_1RowsFit(seqLen, inputDim))
            {
                // dp4a MMQ prefill path (issue #344).
                _quantizeQ8_1Rows.Record(cmdBuf, input, _state.Q8_1XqRows, _state.Q8_1XdsRows,
                    n: seqLen, k: inputDim);
                BarrierComputeToCompute(cmdBuf);
                _matmulIq4NlMmq.Record(cmdBuf, weights, _state.Q8_1XqRows, _state.Q8_1XdsRows, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
            else
            {
                _matmulIq4NlGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantType.IQ4_XS)
        {
            // IQ4_XS: 256-element super-block alignment, mirrors Q4_K_M shape.
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #339); F32-in fallback otherwise.
                if (_matmulIq4XsMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulIq4XsMmvqKernel.Iq4XsGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulIq4XsMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulIq4Xs.Record(cmdBuf, weights, input, output,
                        m: outputDim, k: inputDim);
                }
            }
            else if (PreferIq4XsCoopmat(seqLen) && (inputDim % 256) == 0)
            {
                _matmulIq4XsGemmCoopmat!.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("iq4_xs_coopmat", outputDim, inputDim, seqLen);
            }
            else if (_matmulIq4XsMmq is not null && _quantizeQ8_1Rows is not null
                && _state.Q8_1XqRows is not null && _state.Q8_1XdsRows is not null
                && (inputDim % MatMulIq4XsMmqKernel.Iq4XsGroupSize) == 0
                && _state.Q8_1RowsFit(seqLen, inputDim))
            {
                // dp4a MMQ prefill path (issue #343): the first IQ-family prefill
                // MMQ — codebook-decode in shared mem, no min term. Quantize the F32
                // activation B-matrix to Q8_1 row-wise, then run the integer-dot GEMM.
                _quantizeQ8_1Rows.Record(cmdBuf, input, _state.Q8_1XqRows, _state.Q8_1XdsRows,
                    n: seqLen, k: inputDim);
                BarrierComputeToCompute(cmdBuf);
                _matmulIq4XsMmq.Record(cmdBuf, weights, _state.Q8_1XqRows, _state.Q8_1XdsRows, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("iq4_xs_mmq", outputDim, inputDim, seqLen);
            }
            else
            {
                _matmulIq4XsGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("iq4_xs_f32gemm", outputDim, inputDim, seqLen);
            }
        }
        else if (weightQt == QuantType.IQ2_XXS)
        {
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #339); F32-in fallback otherwise.
                if (_matmulIq2XxsMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulIq2XxsMmvqKernel.Iq2XxsGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulIq2XxsMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulIq2Xxs.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                }
            }
            else if (_matmulIq2XxsMmq is not null && _quantizeQ8_1Rows is not null
                && _state.Q8_1XqRows is not null && _state.Q8_1XdsRows is not null
                && (inputDim % MatMulIq2XxsMmqKernel.Iq2XxsGroupSize) == 0
                && _state.Q8_1RowsFit(seqLen, inputDim))
            {
                // dp4a MMQ prefill path (issue #344).
                _quantizeQ8_1Rows.Record(cmdBuf, input, _state.Q8_1XqRows, _state.Q8_1XdsRows,
                    n: seqLen, k: inputDim);
                BarrierComputeToCompute(cmdBuf);
                _matmulIq2XxsMmq.Record(cmdBuf, weights, _state.Q8_1XqRows, _state.Q8_1XdsRows, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
            else
                _matmulIq2XxsGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
        }
        else if (weightQt == QuantType.IQ2_XS)
        {
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #339); F32-in fallback otherwise.
                if (_matmulIq2XsMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulIq2XsMmvqKernel.Iq2XsGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulIq2XsMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulIq2Xs.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                }
            }
            else
                _matmulIq2XsGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
        }
        else if (weightQt == QuantType.IQ2_S)
        {
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #339); F32-in fallback otherwise.
                if (_matmulIq2SMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulIq2SMmvqKernel.Iq2SGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulIq2SMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulIq2S.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                }
            }
            else
                _matmulIq2SGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
        }
        else if (weightQt == QuantType.IQ3_XXS)
        {
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #339); F32-in fallback otherwise.
                if (_matmulIq3XxsMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulIq3XxsMmvqKernel.Iq3XxsGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulIq3XxsMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulIq3Xxs.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                }
            }
            else
                _matmulIq3XxsGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
        }
        else if (weightQt == QuantType.IQ3_S)
        {
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #339); F32-in fallback otherwise.
                if (_matmulIq3SMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulIq3SMmvqKernel.Iq3SGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulIq3SMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulIq3S.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                }
            }
            else
                _matmulIq3SGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
        }
        else if (weightQt == QuantType.I2_S)
        {
            // I2_S (BitNet b1.58 ternary): 128-element block alignment (enforced by
            // KeepI2SOnDevice). Decode via GEMV, prefill via 16x16-tiled GEMM. The
            // per-tensor scale lives at the weight-buffer tail; both kernels read it.
            if (seqLen == 1)
            {
                _matmulI2S.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else
            {
                _matmulI2SGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantType.PQ2_0)
        {
            // PQ2_0 (PrismML Bonsai ternary): 128-element group alignment (enforced by
            // KeepPQ2_0OnDevice). Each group carries its own fp16 scale (read + applied
            // in-shader per group), unlike I2_S's single per-tensor tail scale. Decode via
            // GEMV, prefill via the 32x32 register-blocked GEMM (#233) — the port of the
            // shipped I2_S prefill kernel, which folds each group's scale into the staged
            // weight tile rather than applying one tensor scale to the finished accumulator.
            // #446/#470: small batches (2-8 tokens) go to the multi-column GEMV, not the
            // 128x128 GEMM tile; the policy lives in PQ2_0SmallNDispatch and is shared with
            // the two hybrid models.
            PQ2_0SmallNDispatch.Record(cmdBuf, _matmulPQ2_0, _matmulPQ2_0Gemm,
                weights, input, output, m: outputDim, k: inputDim, n: seqLen, hostMaxColumns: PQ2_0SmallNDispatch.UnvalidatedHostMaxColumns);
        }
        else if (weightQt == QuantType.PTQ1_0)
        {
            // PTQ1_0 (PrismML Bonsai dense-trit ternary, type 143): 128-element group alignment
            // (enforced by KeepPTQ1_0OnDevice), 28 bytes per group at 1.75 bpw, fp16 group scale
            // at the END of the block. Decode via GEMV; prefill via the untiled correctness-first
            // GEMM (#436), which is one workgroup per (row, token) and re-reads the weight row per
            // token. It is there so every sequence length has an arm, not because it is fast.
            if (seqLen == 1)
            {
                _matmulPTQ1_0.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else
            {
                _matmulPTQ1_0Gemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantType.IQ1_S)
        {
            // IQ1_S: 256-element super-block alignment, ~1.5-1.7 bpw smallest GGUF quant.
            if (seqLen == 1)
            {
                // dp4a MMVQ decode path (issue #339); F32-in fallback otherwise.
                if (_matmulIq1SMmvq is not null && _quantizeQ8_1 is not null
                    && _state.Q8_1Xq is not null && _state.Q8_1Xds is not null
                    && (inputDim % MatMulIq1SMmvqKernel.Iq1SGroupSize) == 0
                    && QuantizeQ8_1Kernel.PackedBytes(inputDim) <= _state.Q8_1Xq.Size
                    && QuantizeQ8_1Kernel.ScaleBytes(inputDim) <= _state.Q8_1Xds.Size)
                {
                    _quantizeQ8_1.Record(cmdBuf, input, _state.Q8_1Xq, _state.Q8_1Xds, inputDim);
                    BarrierComputeToCompute(cmdBuf);
                    _matmulIq1SMmvq.Record(cmdBuf, weights, _state.Q8_1Xq, _state.Q8_1Xds, output,
                        m: outputDim, k: inputDim);
                }
                else
                {
                    _matmulIq1S.Record(cmdBuf, weights, input, output,
                        m: outputDim, k: inputDim);
                }
            }
            else
            {
                _matmulIq1SGemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else if (weightQt == QuantType.F16)
        {
            // Phase 8: native F16 weights stay 2 bytes / element on device.
            // Decode (seqLen==1) -> GEMV; prefill -> coopmat GEMM when
            // available, scalar tiled GEMM otherwise. Alignment: inputDim %
            // 32 == 0 for the GEMM path (K-chunk = 32); inputDim % 2 == 0 for
            // the GEMV. Both enforced by the upload path's KeepF16OnDevice
            // predicate (which itself requires inputDim % 2 == 0; layers with
            // inputDim % 32 != 0 are decode-only and stay on the GEMV).
            if (seqLen == 1)
            {
                _matmulF16.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else if (_matmulF16GemmCoopmat is not null)
            {
                _matmulF16GemmCoopmat.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("f16_coopmat", outputDim, inputDim, seqLen);
            }
            else
            {
                _matmulF16Gemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
                ProfNote("f16_f32gemm", outputDim, inputDim, seqLen);
            }
        }
        else if (weightQt == QuantType.BF16)
        {
            // Phase 8: native BF16 weights stay 2 bytes / element on device.
            // No coopmat path for BF16 (KHR_cooperative_matrix exposes F16 /
            // Sint8 operands on mainstream drivers, not BF16) — decode goes
            // through the scalar GEMV, prefill through the scalar tiled GEMM.
            if (seqLen == 1)
            {
                _matmulBf16.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim);
            }
            else
            {
                _matmulBf16Gemm.Record(cmdBuf, weights, input, output,
                    m: outputDim, k: inputDim, n: seqLen);
            }
        }
        else
        {
            _matmul.Record(cmdBuf, weights, input, output,
                outputDim, inputDim, seqLen);
        }
    }

    /// <summary>
    /// Records a single-region device-to-device <c>vkCmdCopyBuffer</c>. The
    /// residual-shuffle copies that used to run here were eliminated via
    /// hidden-slot rotation (<see cref="VulkanForwardState.RotateHiddenSlot"/>).
    /// Remaining callers: the last-row extraction before the LM-head RMSNorm
    /// (offset copy of one row), the embedding gather, and the KV-cache
    /// update — none of which can be turned into a label swap.
    /// </summary>
    private void RecordCopyBufferRange(
        nint cmdBuf, VulkanDevice.Buffer src, VulkanDevice.Buffer dst,
        ulong srcOffset, ulong dstOffset, ulong size)
    {
        _device.ActiveHazards?.OnTransfer(src.Handle, dst.Handle);
        var region = new VkBufferCopy { srcOffset = srcOffset, dstOffset = dstOffset, size = size };
        VulkanApi.vkCmdCopyBuffer(cmdBuf, src.Handle, dst.Handle, 1, region);
    }

    /// <summary>
    /// Validates every token id is in range <c>[0, vocabSize)</c>. Separated
    /// from <see cref="RecordEmbeddingGather"/> so the check happens before
    /// we begin recording the command buffer — a bad id throws cleanly
    /// without leaving the submit context half-written.
    /// </summary>
    private void ValidateTokenIds(ReadOnlySpan<int> tokenIds)
    {
        int vocab = Config.VocabSize;
        for (int t = 0; t < tokenIds.Length; t++)
        {
            int id = tokenIds[t];
            if ((uint)id >= (uint)vocab)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token id {id} is out of range");
        }
    }

    /// <summary>
    /// Records N device-local <c>vkCmdCopyBuffer</c> calls (one per input
    /// token) that gather per-token rows from the already-resident
    /// <see cref="VulkanWeights.TokenEmbedding"/> buffer into
    /// <see cref="VulkanForwardState.HiddenState"/>. The embedding table was
    /// dequantised to F32 and uploaded to device-local VRAM at construction
    /// time (see <see cref="VulkanWeights.Upload"/>), so the only
    /// per-forward cost here is <c>seqLen</c> cheap on-device copy commands
    /// — no host-mapped write, no host→device transfer bandwidth.
    /// </summary>
    /// <remarks>
    /// Vulkan's <c>vkCmdCopyBuffer</c> does accept a regions array, but the
    /// current P/Invoke surface takes a single region (matching the
    /// KV-cache-update path in <see cref="VulkanKvCache.RecordUpdate"/>).
    /// For <c>seqLen=1</c> decode this is one call; for prefill it's
    /// <c>promptLen</c> calls, still dwarfed by the per-layer matmul cost.
    /// </remarks>
    /// <summary>
    /// Barrier between the embedding gather and its first consumer (the first
    /// RMSNorm's COMPUTE read of HiddenState). The F32 gather is a TRANSFER
    /// (<c>vkCmdCopyBuffer</c>); the device-resident quantized gather (issue
    /// #352) is a COMPUTE dispatch — so the source stage differs.
    /// </summary>
    private void BarrierAfterEmbeddingGather(nint cmdBuf)
    {
        if (_embedGatherQ8 is not null) BarrierComputeToCompute(cmdBuf);
        else BarrierTransferToCompute(cmdBuf);
    }

    /// <summary>
    /// Whether an F32 token table is large enough to leave in the host mapping (#1161; Flint's is 1.2 GB): the forward gathers its
    /// rows on the host instead (a few KB per token). <c>DOTLLM_VK_EMBED_HOST=0</c> uploads it as before, <c>1</c> forces it for any F32 table.
    /// </summary>
    private static bool EmbedOnHostEligible(TransformerWeights w, ModelConfig config)
        // glm4moe (#1600): a packed (non-Q8_0) table is gathered on the host instead of being widened to a 2.3 GiB F32 device copy.
        => config.Architecture == DotLLM.Core.Configuration.Architecture.Glm4Moe && w.TokenEmbedWeight != 0
            && w.TokenEmbedQuantType != QuantizationType.F32 && w.TokenEmbedQuantType != QuantizationType.Q8_0
            && Environment.GetEnvironmentVariable("DOTLLM_VK_EMBED_HOST") != "0"
        || EmbedOnHostEligible(w);

    private static bool EmbedOnHostEligible(TransformerWeights w)
        => w.TokenEmbedQuantType == QuantizationType.F32 && w.TokenEmbedWeight != 0
        && Environment.GetEnvironmentVariable("DOTLLM_VK_EMBED_HOST") switch
        {
            "0" => false,
            "1" => true,
            _ => (long)w.VocabSize * w.HiddenSize * sizeof(float) >= 256L << 20,
        };

    private VulkanDevice.Buffer? _embedStaging;

    /// <summary>
    /// Host gather of a PACKED token table (#1600: glm4moe's IQ4_XS table, 314 MiB packed vs 2.3 GiB widened): each requested row is decoded
    /// from the mmap'd blocks into a pooled scratch (seqLen x hidden floats on the host, a few KB per token) and copied to the host-visible
    /// staging buffer. The table itself never gets a device copy, so there is no F32 expansion of it anywhere.
    /// </summary>
    private void UploadQuantizedEmbeddingRows(TransformerWeights w, ReadOnlySpan<int> tokenIds, int hidden)
    {
        long rowSrcBytes = Dequantize.RowByteSize(hidden, w.TokenEmbedQuantType);
        var scratch = System.Buffers.ArrayPool<float>.Shared.Rent(tokenIds.Length * hidden);
        try
        {
            for (int t = 0; t < tokenIds.Length; t++)
            {
                int id = tokenIds[t];
                if ((uint)id >= (uint)Config.VocabSize)
                    throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token id {id} is out of range");
                Dequantize.ToFloat32(w.TokenEmbedWeight + (nint)(id * rowSrcBytes), hidden, w.TokenEmbedQuantType,
                    scratch.AsSpan(t * hidden, hidden));
            }
            _device.Upload(MemoryMarshal.AsBytes(scratch.AsSpan(0, tokenIds.Length * hidden)), _embedStaging!);
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(scratch);
        }
    }

    private void RecordEmbeddingGather(nint cmdBuf, ReadOnlySpan<int> tokenIds)
    {
        int hiddenSize = Config.HiddenSize;

        if (_weights.TokenEmbeddingOnHost)
        {
            // #1161: rows straight from the mmap'd F32 table into host-visible staging, one device copy into HiddenState. The previous
            // forward has completed (every forward ends in a fence wait), so the staging buffer is free to rewrite or replace here.
            int rowBytesHost = hiddenSize * sizeof(float);
            long need = (long)tokenIds.Length * rowBytesHost;
            if (_embedStaging is null || _embedStaging.Size < need)
            {
                _embedStaging?.Dispose();
                _embedStaging = _device.Allocate(Math.Max(need, 64L * rowBytesHost));
            }
            if (_cpuWeights.TokenEmbedQuantType == QuantizationType.F32)
                _device.UploadRows(_embedStaging, _cpuWeights.TokenEmbedWeight, rowBytesHost, Config.VocabSize, tokenIds);
            else
                UploadQuantizedEmbeddingRows(_cpuWeights, tokenIds, hiddenSize);
            _device.ActiveHazards?.OnTransfer(_embedStaging.Handle, _state.HiddenState.Handle);
            VulkanApi.vkCmdCopyBuffer(cmdBuf, _embedStaging.Handle, _state.HiddenState.Handle, 1,
                new VkBufferCopy { srcOffset = 0, dstOffset = 0, size = (ulong)need });
            return;
        }

        // Device-resident quantized table (issue #352): the table never got
        // widened to F32, so the gather is a dequantizing compute dispatch that
        // reads the token ids from a device buffer instead of N row copies with
        // host-resolved offsets. Bit-identical to the F32 copy path — the shader
        // reproduces the CPU scalar dequant exactly.
        if (_embedGatherQ8 is not null)
        {
            _device.Upload(MemoryMarshal.AsBytes(tokenIds), _state.TokenIdsBuffer);
            _embedGatherQ8.Record(
                cmdBuf, _weights.TokenEmbedding, _state.TokenIdsBuffer, _state.HiddenState,
                tokenIds.Length, hiddenSize, Config.VocabSize);
            return;
        }

        long rowBytes = (long)hiddenSize * sizeof(float);
        if (_weights.TokenEmbeddingRows is { } chunkedRows)
        {
            // #778: widened table over maxStorageBufferRange, held as row chunks.
            chunkedRows.NoteTransfers(_device.ActiveHazards, _state.HiddenState.Handle);
            for (int t = 0; t < tokenIds.Length; t++)
            {
                int id = tokenIds[t];
                if ((uint)id >= (uint)Config.VocabSize)
                    throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token id {id} is out of range");
                chunkedRows.RecordRowCopy(cmdBuf, id, _state.HiddenState, (long)t * rowBytes);
            }
            return;
        }
        var srcBuf = _weights.TokenEmbedding.Handle;
        var dstBuf = _state.HiddenState.Handle;
        // One hazard declaration covers the whole gather: every copy reads the
        // embedding table and writes a disjoint HiddenState row, so the N
        // copies need no barrier between each other.
        _device.ActiveHazards?.OnTransfer(srcBuf, dstBuf);
        for (int t = 0; t < tokenIds.Length; t++)
        {
            int id = tokenIds[t];
            var region = new VkBufferCopy
            {
                srcOffset = (ulong)((long)id * rowBytes),
                dstOffset = (ulong)((long)t * rowBytes),
                size = (ulong)rowBytes,
            };
            VulkanApi.vkCmdCopyBuffer(cmdBuf, srcBuf, dstBuf, 1, region);
        }
    }

    private unsafe void UploadPositions(ReadOnlySpan<int> positions)
    {
        // The Allocate in EnsureCapacity already sized PositionsBuffer for seqLen;
        // delegate the mapped copy to device.Upload via a raw byte span.
        var posBytes = MemoryMarshal.AsBytes(positions);
        _device.Upload(posBytes, _state.PositionsBuffer);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposedModel) return;   // idempotent: a refusal path and a finally may both dispose (#1892)
        _disposedModel = true;
        _gumbelHostDrawer?.Dispose();
        // Drop the device-side LoRA cache before tearing down the device —
        // each VulkanLoraAdapter owns VkBuffers that must be freed before
        // the device is disposed.
        _loraCache.Dispose();
        _routingTapBuf?.Dispose();

        // ForwardBatch scratch — null when batched path was never invoked.
        _batchScratch?.Dispose();

        _tapState?.Dispose();
        _g4mtp?.Dispose();
        DisposeDFlash();
        _diffusionLogits?.Dispose();
        _diffusionScSig?.Dispose();
        _pkvStore?.Dispose();
        _pkvKConcat?.Dispose();
        _pkvVConcat?.Dispose();
        _seedStaging?.Dispose();

        _submit.Dispose();
        _state.Dispose();
        _weights.Dispose();

        _loraDeltaGemvFused?.Dispose();
        _doraEpilogue?.Dispose();
        _doraCache?.Dispose();
        _modelSite?.Dispose();
        DisposeLoraW16Kernels();
        _moeSigmoidGatedAdd?.Dispose();
        _moeBroadcast?.Dispose();
        _moeWeightedScatter?.Dispose();
        _moeUngroupScatter?.Dispose();
        _grpQ4K?.Dispose();
        _grpQ5K?.Dispose();
        _grpQ6K?.Dispose();
        _grpQ8_0?.Dispose();
        _grpMxfp4?.Dispose();
        _gmMmvqQ4K?.Dispose();
        _gmMmvqQ5K?.Dispose();
        _gmMmvqQ6K?.Dispose();
        _gmMmvqQ8_0?.Dispose();
        _gmMmvqMxfp4?.Dispose();
        _gmMmvqQ4KMr?.Dispose();
        foreach (var iqk in _gmMmvqIq.Values) iqk.Dispose();
        _moeIndexedMatmulQ4_0?.Dispose();
        _moeIndexedMatmulQ4_1?.Dispose();
        foreach (var iqg in _grpIq.Values) iqg.Dispose();
        _moeIq1Codebooks?.Dispose();
        _attnCompact?.Dispose();
        _gmSwiGluQuant?.Dispose();
        _grpTileList?.Dispose();
        _grpQ4_1V2?.Dispose();
        _gemma4GroupedQ4K?.Dispose();
        _gemma4GroupedQ5_1?.Dispose();
        _gemma4GroupedQ8_0?.Dispose();
        _gemma4MoeBuildTileList?.Dispose();
        _moeGroupedMatmulF16Coopmat?.Dispose();
        _moeExpandGroupByExpert?.Dispose();
        _moeExpertOffsets?.Dispose();
        _moeIndexedLoraDelta?.Dispose();
        if (_loraWrongSlots is not null) foreach (var b in _loraWrongSlots.Values) b.Dispose();
        _moeIndexedMatmulTiled?.Dispose();
        _moeIndexedMatmulQ5_1Mmvq?.Dispose();
        _moeIndexedMatmulQ4KMmvq?.Dispose();
        _moeIndexedMatmulQ8Mmvq?.Dispose();
        _moeIndexedMatmulQ5_1?.Dispose();
        _moeIndexedMatmulQ6K?.Dispose();
        _moeIndexedMatmulQ5K?.Dispose();
        _moeIndexedMatmulQ4K?.Dispose();
        _moeIndexedMatmulQ8?.Dispose();
        _moeIndexedMatmul?.Dispose();
        _moeIndexedMatmulF16?.Dispose();
        _moeTopkSoftmax?.Dispose();
        _moeTopkSigmoid?.Dispose();
        _mlaKvSplit?.Dispose();
        _mlaKvPrep?.Dispose();
        _mlaHeadGemm?.Dispose();
        _mlaAbsAttn?.Dispose();
        _mlaLoraHead?.Dispose();
        _mlaLoraHeadBo?.Dispose();
        _mlaLoraHeadBx?.Dispose();
        _mlaRope?.Dispose();
        _mlaAttention?.Dispose();
        _biasAdd.Dispose();
        _add.Dispose();
        _swiglu.Dispose();
        _geglu?.Dispose();
        _relu2glu?.Dispose();
        _embedScale?.Dispose();
        _embedGatherQ8?.Dispose();
        _embedStaging?.Dispose();
        _gemma4OnesVec?.Dispose();
        _pleInputs?.Dispose();
        _g4PleProjW?.Dispose(); _g4PleNormW?.Dispose(); _g4PleIdent?.Dispose(); _g4PleProj?.Dispose();
        _g4PleCombine?.Dispose();
        for (int i = 0; i < 2; i++) { _g4StashK[i]?.Dispose(); _g4StashV[i]?.Dispose(); }
        _splitKvAttention?.Dispose();
        _flashAttention?.Dispose();
        _flashAttentionCoopmat?.Dispose();
        _attention.Dispose();
        _attentionQPos?.Dispose();
        _attentionQPosTiled?.Dispose();
        _attentionKvF16?.Dispose();
        _ropeKvWriteKvF16?.Dispose();
        _flashAttentionKvF16?.Dispose();
        _flashAttentionCoopmatKvF16?.Dispose();
        _prefillGqaFlashKvF16?.Dispose();
        _attentionQPosKvF16?.Dispose();
        _attentionQPosTiledKvF16?.Dispose();
        _gptOss?.Dispose();
        _attnGateMul?.Dispose();
        DisposeVision();
        _ropeYarnInvFreq?.Dispose();
        _rope.Dispose();
        _ropeInvFreq?.Dispose();
        _ropeInvFreqBuf?.Dispose();
        _globalRopeInvFreqBuf?.Dispose();
        _ropeKvWrite?.Dispose();
        _rmsnorm.Dispose();
        _rmsnormMatmulQ8Fused?.Dispose();
        _rmsnormQuantQ8Fused?.Dispose();
        _swigluQuantQ8Fused?.Dispose();
        _matmulBf16Gemm.Dispose();
        _matmulBf16.Dispose();
        _matmulF16GemmCoopmat?.Dispose();
        _iqF16Prefill?.Dispose();
        _matmulF16Gemm.Dispose();
        _matmulF16.Dispose();
        _matmulIq1SGemm.Dispose();
        _matmulIq1S.Dispose();
        _matmulI2SGemm.Dispose();
        _matmulI2S.Dispose();
        _matmulPTQ1_0Gemm.Dispose();
        _matmulPTQ1_0.Dispose();
        _matmulPQ2_0.Dispose();
        _matmulPQ2_0Gemm.Dispose();
        _matmulIq4XsGemm.Dispose();
        _matmulIq4Xs.Dispose();
        _matmulIq4NlGemm.Dispose();
        _matmulIq4Nl.Dispose();
        _matmulIq2SGemm.Dispose();
        _matmulIq2S.Dispose();
        _matmulIq2XsGemm.Dispose();
        _matmulIq2Xs.Dispose();
        _matmulIq2XxsGemm.Dispose();
        _matmulIq2Xxs.Dispose();
        _iq2Codebooks.Dispose();
        _matmulIq3SGemm.Dispose();
        _matmulIq3S.Dispose();
        _matmulIq3XxsGemm.Dispose();
        _matmulIq3Xxs.Dispose();
        _iq3Codebooks.Dispose();
        _matmulQ6KGemm.Dispose();
        _matmulQ6K.Dispose();
        _matmulQ5KGemm.Dispose();
        _matmulQ5K.Dispose();
        _matmulQ4KGemm.Dispose();
        _matmulQ4K.Dispose();
        _matmulQ3KGemm.Dispose();
        _matmulQ3K.Dispose();
        _matmulQ2KGemm.Dispose();
        _matmulQ2K.Dispose();
        _matmulQ5_0Gemm.Dispose();
        _matmulQ5_0.Dispose();
        _matmulQ4_0Gemm?.Dispose();
        _matmulQ4_0?.Dispose();
        _matmulQ4_0Mmvq?.Dispose();
        _matmulQ4_0GemmCoopmat?.Dispose();
        _matmulTern?.Dispose();
        _ternOverlay?.Dispose();
        _matmulNvfp4?.Dispose();
        _matmulNvfp4Coopmat?.Dispose();
        _moeIndexedNvfp4?.Dispose();
        _grpNvfp4?.Dispose();
        _matmulQ4_1Gemm?.Dispose();
        _matmulQ4_1?.Dispose();
        _matmulQ4_1Mmvq?.Dispose();
        _matmulQ4_1GemmCoopmat?.Dispose();
        _matmulQ4_1MmqCm1?.Dispose();
        _matmulQ4_1Mmq?.Dispose();
        _matmulQ4_0MmqCm1?.Dispose();
        _matmulQ4KMmqCm1?.Dispose();
        _matmulQ4_0Mmq?.Dispose();
        _matmulQ8Mmq?.Dispose();
        _matmulQ8MmqResidual?.Dispose();
        _matmulQ4KMmq?.Dispose();
        _matmulQ4KGemmCoopmat?.Dispose();
        _matmulQ6KGemmCoopmat?.Dispose();
        _matmulQ2KGemmCoopmat?.Dispose();
        _matmulQ5KGemmCoopmat?.Dispose();
        _matmulQ5_0GemmCoopmat?.Dispose();
        _matmulQ5_1Gemv?.Dispose();
        _matmulQ5_1GemmF32?.Dispose();
        _matmulQ5_1Mmvq?.Dispose(); _matmulQ5_1MmqCm1?.Dispose(); _matmulQ5_1Mmq?.Dispose(); _matmulQ5_1GemmCoopmat?.Dispose();
        _matmulQ3KGemmCoopmat?.Dispose();
        _matmulIq4XsGemmCoopmat?.Dispose();
        _matmulIq1SCoopmat?.Dispose();
        _matmulIq2XsCoopmat?.Dispose();
        _matmulIq2SCoopmat?.Dispose();
        _matmulIq3XxsCoopmat?.Dispose();
        _matmulIq3SCoopmat?.Dispose();
        _matmulQ6KMmq?.Dispose();
        _smallRowQ6K?.Dispose();
        _smallRowQ6KR2?.Dispose();
        _smallRowF32?.Dispose();
        _smallRowQ8?.Dispose();
        _smallRowQ8Wide?.Dispose(); _smallRowQ4_0?.Dispose(); _smallRowQ5_0?.Dispose();
        _smallRowAttn?.Dispose();
        _smallRowAttnKvF16?.Dispose();
        _splitKvAttentionKvF16?.Dispose();
        _sinkFlash?.Dispose();
        _sinkFlashKvF16?.Dispose();
        _kvF16Writer?.Dispose();
        _kvQ8Set.Dispose();
        _kvQ4Set.Dispose();
        _kvQ8Q4Set.Dispose();
        _kvQ4Q8Set.Dispose();
        _kvTqSet.Dispose();
        _rowPow2Downscale?.Dispose();
        _moeScatterResidual?.Dispose();
        _rowScaleMul?.Dispose();
        _matmulQ5KMmq?.Dispose();
        _matmulIq4XsMmq?.Dispose();
        _matmulIq4NlMmq?.Dispose();
        _matmulQ2KMmq?.Dispose();
        _matmulQ3KMmq?.Dispose();
        _matmulIq2XxsMmq?.Dispose();
        _quantizeQ8_1Rows?.Dispose();
        _matmulQ4KMmvq?.Dispose();
        _matmulQ6KMmvq?.Dispose();
        _matmulQ5KMmvq?.Dispose();
        _matmulQ2KMmvq?.Dispose();
        _matmulQ3KMmvq?.Dispose();
        _matmulIq4NlMmvq?.Dispose();
        _matmulIq4XsMmvq?.Dispose();
        _matmulIq2XxsMmvq?.Dispose();
        _matmulIq2XsMmvq?.Dispose();
        _matmulIq2SMmvq?.Dispose();
        _matmulIq3XxsMmvq?.Dispose();
        _matmulIq3SMmvq?.Dispose();
        _matmulIq1SMmvq?.Dispose();
        _matmulQ8Mmvq?.Dispose();
        _matmulQ8MmvqResidual?.Dispose();
        _matmulQ8MmvqDual?.Dispose();
        _quantizeQ8_1?.Dispose();
        _matmulQ8GemmCoopmat?.Dispose();
        _matmulQ8Gemm.Dispose();
        _matmulQ8.Dispose();
        _matmul.Dispose();

        _cpuWeights.Dispose();
        if (_ownsDevice)
            _device.Dispose();
    }
}
