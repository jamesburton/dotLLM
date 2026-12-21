using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// DoRA at the layer sites of the dense Vulkan host (#2375, part of #2143). peft: <c>y = g (.) (W0 x + s B A x) + b</c> with <c>g = m / ||W0 + s B A||</c> per output row (norm over the input axis).
/// The delta kernels add <c>s B A x</c> to <c>y</c> exactly as for plain LoRA; one per-output epilogue follows (<c>y = g y + (1 - g) b</c>, the bias unscaled; <see cref="LoraDoraEpilogueKernel"/>).
/// </summary>
/// <remarks>
/// <c>g</c> is formed ONCE per (adapter, scale) on the host by <see cref="DoraScaleCache"/>, streaming the base weight (the host-resident GGUF view this model retains) row by row through the
/// kernels' own dequantizers: no weight is expanded or copied, and no device-side weight is read back. It is stored F16 (2 B per output feature per site) and uploaded to a device buffer owned by the
/// staged <see cref="VulkanLoraAdapter"/> (<see cref="VulkanLoraAdapter.DoraG"/>), so an adapter switch or eviction can never leave another adapter's g in use.
/// </remarks>
public sealed partial class VulkanTransformerModel
{
    /// <inheritdoc/>
    /// <remarks>Class-level: true for the dense layout. An MoE / MLA / Gemma 4 / pipeline-stage model still refuses a DoRA adapter by name in <see cref="RequireAdapterAcceptable"/> (#2375).</remarks>
    public bool SupportsDoraLora => true;

    private DoraScaleCache? _doraCache;
    private LoraDoraEpilogueKernel? _doraEpilogue;

    private static readonly string[] DoraDenseSites = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "attn_gate"];

    /// <summary>Test seam: DoRA epilogue dispatches recorded (a site whose g was applied).</summary>
    internal long DoraEpilogueRecords;

    /// <summary>Test seam (mutant): which deliberately wrong DoRA application to run.</summary>
    internal enum DoraMutantVk { None, DropEpilogue, ShiftedG, DropBiasTerm }

    /// <summary>Test seam: the wrong application in force (default none).</summary>
    internal DoraMutantVk DoraMutation { get; set; }

    private DoraScaleCache DoraCache => LazyInitializer.EnsureInitialized(ref _doraCache, CreateDoraCache)!;   // one cache even for concurrent first admissions;

    private DoraScaleCache CreateDoraCache()
    {
        var c = new DoraScaleCache(null);
        c.SetModelTables(_cpuWeights.TokenEmbedWeight, _cpuWeights.TokenEmbedQuantType, _cpuWeights.OutputWeight, _cpuWeights.OutputQuantType, Config.VocabSize, Config.HiddenSize);
        return c;
    }

    /// <summary>Test seam: the host DoRA store.</summary>
    internal DoraScaleCache DoraStore => DoraCache;

    /// <summary>
    /// Admission for a DoRA adapter: refuses by name everything this host cannot apply exactly (MoE / MLA layers, the Gemma 4 backbone, a pipeline stage, sites outside the dense
    /// projections and <c>attn_gate</c>, a base weight that is not row-decodable), then builds g once. A plain-LoRA adapter passes untouched.
    /// </summary>
    private void RequireDoraAcceptable(ILoraAdapter adapter)
    {
        if (!adapter.HasDora) return;
        var layers = _weights.Layers;
        bool moeOrMla = false;
        for (int i = 0; i < layers.Length && !moeOrMla; i++) moeOrMla = layers[i].Mla is not null || layers[i].Moe is not null;
        if (IsGemma4Backbone || moeOrMla || _firstLayer != 0 || Config.DiffusionConfig is not null)
            throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}' is a DoRA adapter; {nameof(VulkanTransformerModel)} applies DoRA on dense attention and dense FFN layers only. "
                + "This model is MoE / MLA / Gemma 4 / a pipeline stage: its expert, latent-attention and per-window sites have no per-output scale hook on Vulkan yet (#2375, #2143).");
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' is a DoRA adapter that cannot enumerate its tensors; {nameof(VulkanTransformerModel)} cannot admit it.");
        List<string>? bad = null;
        foreach (var (layer, proj, region, w) in entries)
        {
            if (LoraModelSites.IsModelSiteEntry(layer)) continue;   // embedding / LM head: VulkanModelSiteLora computes its own g
            if (!w.HasMagnitude) { (bad ??= []).Add($"layer {layer} '{proj}' has no magnitude vector (a DoRA adapter mixing plain and DoRA sites is not applied)"); continue; }
            if (region != LoraRegion.Any || layer < 0 || layer >= layers.Length || Array.IndexOf(DoraDenseSites, proj) < 0)
                (bad ??= []).Add($"layer {layer} '{proj}' region {region}");
        }
        if (bad is not null)
            throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}' is a DoRA adapter and {nameof(VulkanTransformerModel)} cannot apply it at: {string.Join("; ", bad.Take(8))}{(bad.Count > 8 ? $"; and {bad.Count - 8} more" : "")}. "
                + "DoRA runs on dense q/k/v/o, attn_gate and gate/up/down sites; the adapter is refused rather than partly applied.");
        DoraCache.Ensure(adapter, nameof(VulkanTransformerModel), ResolveDoraBase, layerSitesOnly: true);
    }

    /// <summary>The host-resident base weight of a dense site (the GGUF view this model retains), or null.</summary>
    private DoraBaseSite? ResolveDoraBase(int layer, string proj)
    {
        if ((uint)layer >= (uint)_cpuWeights.Layers.Length) return null;
        ref readonly var lw = ref _cpuWeights.Layers[layer];
        return proj switch
        {
            "q_proj" => new(lw.QWeight, lw.QQuantType, lw.QOutputDim, lw.QInputDim),
            "k_proj" => new(lw.KWeight, lw.KQuantType, lw.KOutputDim, lw.KInputDim),
            "v_proj" => new(lw.VWeight, lw.VQuantType, lw.VOutputDim, lw.VInputDim),
            "o_proj" => new(lw.OWeight, lw.OQuantType, lw.OOutputDim, lw.OInputDim),
            "gate_proj" => new(lw.GateWeight, lw.GateQuantType, lw.GateOutputDim, lw.GateInputDim),
            "up_proj" => new(lw.UpWeight, lw.UpQuantType, lw.UpOutputDim, lw.UpInputDim),
            "down_proj" => new(lw.DownWeight, lw.DownQuantType, lw.DownOutputDim, lw.DownInputDim),
            "attn_gate" => new(lw.AttnGateWeight, lw.AttnGateQuantType, lw.AttnGateOutputDim, lw.AttnGateInputDim),
            _ => null,
        };
    }

    /// <summary>
    /// Uploads (once per staged adapter) the F16 g of every layer site with a magnitude, before anything is recorded. Re-running it for a staged adapter is a no-op;
    /// the descriptor caches are dropped when a buffer is added.
    /// </summary>
    private unsafe void PrepareLayerDora(VulkanLoraAdapter vkLora)
    {
        var src = vkLora.Source;
        if (!src.HasDora) return;
        DoraCache.Ensure(src, nameof(VulkanTransformerModel), ResolveDoraBase, layerSitesOnly: true);
        bool added = false;
        foreach (var (layer, proj, _, w) in src.EnumerateWeights()!)
        {
            if (!w.HasMagnitude || LoraModelSites.IsModelSiteEntry(layer) || vkLora.DoraG.ContainsKey((layer, proj))) continue;
            nint g = DoraCache.Get(src, layer, proj);
            long bytes = Math.Max(256, ((w.OutputDim + 1) & ~1) * 2L);
            VulkanLoraAdmission.EnsureFits(_device, $"layer-site DoRA g (layer {layer} '{proj}', {w.OutputDim} features)", bytes);
            var buf = _device.Allocate(bytes);
            var host = new byte[bytes];
            new ReadOnlySpan<byte>((void*)g, w.OutputDim * 2).CopyTo(host);
            _device.Upload(host, buf);
            vkLora.DoraG[(layer, proj)] = buf;
            added = true;
        }
        if (added) _doraEpilogue?.InvalidateDescriptorCache();
    }

    private VulkanDevice.Buffer? DoraBias(int layer, string proj)
    {
        if ((uint)layer >= (uint)_weights.Layers.Length) return null;
        var lw = _weights.Layers[layer];
        return proj switch
        {
            "q_proj" => lw.QBias, "k_proj" => lw.KBias, "v_proj" => lw.VBias, "o_proj" => lw.OBias,
            "gate_proj" => lw.GateBias, "up_proj" => lw.UpBias, "down_proj" => lw.DownBias,
            _ => null,
        };
    }

    /// <summary>The delta of one site (plain LoRA) followed, for a DoRA site, by the per-output epilogue <c>y = g y + (1 - g) b</c>.</summary>
    private void MaybeApplyLoraDelta(
        nint cmdBuf, int layer, string projName,
        VulkanDevice.Buffer x, VulkanDevice.Buffer y,
        int seqLen, int inputDim, int outputDim)
    {
        MaybeApplyLoraDeltaOnly(cmdBuf, layer, projName, x, y, seqLen, inputDim, outputDim);
        if (_currentLora is not { } lora || lora.DoraG.Count == 0 || DoraMutation == DoraMutantVk.DropEpilogue) return;
        if (!lora.DoraG.TryGetValue((layer, projName), out var g)) return;
        _doraEpilogue ??= LoraDoraEpilogueKernel.Create(_device, _loraSpvDir ?? throw new InvalidOperationException("Vulkan model built without a SPIR-V directory."));
        LoraDoraEpilogueKernel.TestShiftG = DoraMutation == DoraMutantVk.ShiftedG;
        _doraEpilogue.Record(cmdBuf, g, y, DoraMutation == DoraMutantVk.DropBiasTerm ? null : DoraBias(layer, projName), seqLen, outputDim);
        BarrierComputeToCompute(cmdBuf);
        DoraEpilogueRecords++;
    }
}
