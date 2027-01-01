using System.Runtime.CompilerServices;
using System.Buffers;
using System.Numerics.Tensors;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Diagnostics;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Models.SafeTensors;

namespace DotLLM.Cuda;

/// <summary>
/// GPU-accelerated transformer forward pass using CUDA. All operations execute on a single
/// CUDA stream with no host synchronization until the final logits D2H transfer.
/// Mirrors <see cref="TransformerModel"/> structure but uses cuBLAS GEMM/GEMV and custom PTX kernels.
/// </summary>
public sealed unsafe partial class CudaTransformerModel : IModel, IContextLimitable, DotLLM.Core.Diagnostics.IHiddenStateTapHost, ICudaResidualModifierHost
{
    /// <summary>
    /// False (an adapter is REFUSED, never silently dropped, #2108) for no model on the dense host: every forward applies the adapter. The dedicated F32 dense forward (the Gemma family, OLMo 2,
    /// SmolLM3, Granite with non-foldable scalars) applies it through the fused F16-factor kernel (#2160, <c>CudaTransformerModel.LoraF32.cs</c>) and the Gemma 4 forward (Gemma 4, DiffusionGemma) applies
    /// q/k/v/o and the dense gate/up/down (#2159, <c>CudaTransformerModel.Gemma4Lora.cs</c>), refusing its routed experts per site. Everything else applies the adapter after
    /// q/k/v/o and the dense gate/up/down GEMMs, and <see cref="RequireAdapterAcceptable"/> refuses, per site, the entries that have no hook (an MLA attention entry the layer lacks or whose shape mismatches, routed-expert
    /// MoE FFN, any other projection name); MLA attention applies q_a / q_b / q / kv_a_proj_with_mqa / kv_b / o (#2143); an attention-only adapter on a MoE model is applied. A model that is not yet constructed (reflection) reports the class-level capability.
    /// </summary>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    /// <remarks>#2143: draft-model and prompt-lookup verify / replay carry the adapter; covered by <c>AdapterSpeculationCases</c> (identity under an adapter, drop-the-adapter arm).</remarks>
    public bool SupportsSpeculativeVerifyWithAdapter => SupportsRuntimeLora;

    private ILoraAdapter? _loraValidated;   // last adapter that passed RequireAdapterAcceptable: the per-forward check is one reference compare

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _loraValidated)) return;
        DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, nameof(CudaTransformerModel), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // #2171: DoRA is not additive; the layer-site delta kernels have no per-output scale yet (#2375). The two model sites apply it (#2333).
        // #2332: the embedding and LM-head sites are applied by every forward of this host (CudaModelSiteLora); checked once here, and skipped by the per-layer validators below.
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) DotLLM.Core.Lora.LoraModelSites.Require(adapter, nameof(CudaTransformerModel), Config.VocabSize, Config.HiddenSize, DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);
        // Muse Glimmer (#2418): q/k/v/o, the gated-attention gate (attn_gate) and the dense gate/up/down are applied by the generic F16 layer loop below; the shape check
        // (an attn_gate that is not hidden -> heads * head_dim, a q/k/v of another width) is the shared IsCompatible one, which this loop does not otherwise run.
        if (_isMuse && !adapter.IsCompatible(Config))
            throw new DotLLM.Core.Lora.LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}' does not fit this muse-glimmer model (layer count, hidden size or per-projection dimensions differ): it was loaded for another model.");
        if (_isGemmaFamily)
        {
            ValidateF32DenseAdapter(adapter);
            _loraValidated = adapter;
            return;
        }
        if (_isGemma4)
        {
            RequireGemma4AdapterAcceptable(adapter);   // #2159
            _loraValidated = adapter;
            return;
        }
        var entries = adapter.EnumerateWeights();
        if (entries is null && (_weights.MlaLayers is not null || _weights.MoeLayers is not null))
            throw new DotLLM.Core.Lora.LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}' cannot enumerate its sites, so it cannot be checked against this model's MLA / MoE layers; refusing it rather than risk dropping entries.");
        if (entries is not null)
        {
            bool mla = _weights.MlaLayers is not null;
            var moe = _weights.MoeLayers;
            List<string>? bad = null;
            var spellings = new HashSet<(int Layer, string Kind, bool Plural)>();
            foreach (var (layer, proj, _, w) in entries)
            {
                if (DotLLM.Core.Lora.LoraModelSites.IsModelSiteEntry(layer)) continue;   // admitted above (LoraModelSites.Require)
                if (proj.StartsWith("mlp.shared_expert.", StringComparison.Ordinal)) spellings.Add((layer, proj[(proj.LastIndexOf('.') + 1)..], false));
                else if (proj.StartsWith("mlp.shared_experts.", StringComparison.Ordinal)) spellings.Add((layer, proj[(proj.LastIndexOf('.') + 1)..], true));
                string? why = proj switch
                {
                    _ when mla && IsMlaAttentionProj(proj) => MlaSiteRefusal(layer, proj, w.InputDim, w.OutputDim),   // #2143: q_a / q_b / q / kv_a_proj_with_mqa / kv_b / o are applied, per-site checked
                    "q_proj" or "k_proj" or "v_proj" or "o_proj" => null,
                    "attn_gate" => _isMuse ? null : "only muse-glimmer has the gated-attention gate site",   // #2418
                    "gate_proj" or "up_proj" or "down_proj" => moe is not null && (uint)layer < (uint)moe.Length && moe[layer] is not null
                        ? "this is a MoE layer: its dense FFN has no site, the routed experts are adapted as mlp.experts.{j}.*" : null,
                    _ => MoeSiteRefusal(layer, proj, w),
                };
                if (why is not null) (bad ??= []).Add($"layer {layer} '{proj}' ({why})");
            }
            // both spellings of the SAME shared projection of one layer would stack two deltas on one weight: refused by name
            foreach (var (layer, kind, plural) in spellings)
                if (!plural && spellings.Contains((layer, kind, true)))
                    (bad ??= []).Add($"layer {layer} 'mlp.shared_expert.{kind}' and 'mlp.shared_experts.{kind}' (both spellings target the same shared projection: use one)");
            if (bad is not null)
                throw new DotLLM.Core.Lora.LoraNotSupportedException(
                    $"LoRA '{adapter.Name}': {nameof(CudaTransformerModel)} cannot apply these adapter sites: {string.Join("; ", bad.Take(8))}{(bad.Count > 8 ? $"; and {bad.Count - 8} more" : "")}. "
                    + "The adapter is refused rather than partly applied (the CPU model applies MLA attention and routed-expert adapters; Vulkan applies MLA q / o / kv_b and routed experts).");
        }
        _loraValidated = adapter;
    }

    /// <summary>
    /// The route check an adapter forward needs on top of <see cref="RequireAdapterAcceptable"/>. The uncached high-precision (IQ-quant) forward applies the adapter too
    /// (#2143, <see cref="ApplyLoraHighPrecision"/>), so no route is refused any more; kept as the single place a future route without a hook would be refused.
    /// </summary>
    private void RequireLoraRoute(IKvCache? kvCache) { }

    // Uncached high-precision (F32-activation) forward (#2143): it reads the SAME staged F16 factors as the cached path (_cudaLora, one device copy per model,
    // admitted against free VRAM in StageAdapter, replaced when another adapter is staged) through the fused low-rank kernel (widened in registers, F32 accumulate,
    // the F32 activations as the input), the kernel the Qwen3.5 hybrid uses. Its stage-1 tmp[rows, rank] is F32 by default: the measured precision-rule-1
    // exception docs/PRECISION.md E22 for this kernel (BF16 tmp is measurably lossy for cancelling adapters); DOTLLM_LORA_TMP=bf16 opts in to 2 bytes. Cost:
    // rows x rank x 4 bytes (prefill 512 x rank 16 = 32 KiB), grown on demand, admitted, freed with the model.
    private nint _loraHpTmp;
    private long _loraHpTmpBytes;
    private static readonly bool s_loraHpTmpBf16 = DotLLM.Cuda.Architectures.CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP"));

    /// <summary>Test hook: when set, the stage-1 tmp is BF16 (otherwise <c>DOTLLM_LORA_TMP</c>).</summary>
    internal bool? LoraHpTmpBf16Override { get; set; }
    private bool LoraHpTmpBf16 => LoraHpTmpBf16Override ?? s_loraHpTmpBf16;

    /// <summary>Deliberately wrong high-precision LoRA behaviours for the CUDA parity test's mutants (#2143). Never set outside a test.</summary>
    internal enum HighPrecisionLoraMutant { None, SkipOProj, SkipDownProj, DropScale, ApplyTwice }

    /// <summary>Test hook: the active mutant of <see cref="ApplyLoraHighPrecision"/>.</summary>
    internal HighPrecisionLoraMutant HpLoraMutant { get; set; }

    /// <summary>Test observable: delta launches the uncached high-precision forward made (proof that the IQ-quant path, not the cached one, applied the adapter).</summary>
    internal long HighPrecisionLoraLaunches { get; private set; }

    /// <summary>Test observable: forwards that ran <see cref="ForwardHighPrecision"/>.</summary>
    internal long HighPrecisionForwards { get; private set; }

    /// <summary>Test-only mutant (#2421): lets a Muse Glimmer model take the Muse-blind high-precision IQ forward again.</summary>
    internal static bool MuseAllowHighPrecisionMutant { get; set; }

    /// <summary>Test observable: the adapter whose F16 factors are staged (<c>null</c> when none) and their device bytes.</summary>
    internal (ILoraAdapter? Source, long DeviceBytes) StagedLoraForTest => (_cudaLora?.Source, _cudaLora?.DeviceBytes ?? 0);


    /// <summary>
    /// Why a MoE site (routed expert <c>mlp.experts.{j}.{gate,up,down}_proj</c>, router <c>mlp.gate</c>, shared-expert gate vector <c>mlp.shared_expert_gate</c>, single shared expert
    /// <c>mlp.shared_expert.{gate,up,down}_proj</c>, #2143) has no apply site on <paramref name="layer"/> of THIS model, or null when it has one: the layer must be a MoE layer with those parts, the factor
    /// shape must equal the base projection, and BitNet I2_S layers apply the router and routed-expert sites (no shared experts). Several shared experts take the fused <c>mlp.shared_experts.{gate,up,down}_proj</c> sites. The deltas run through <see cref="CudaMoeLoraHook"/> inside <see cref="CudaMoeFfn"/>.
    /// </summary>
    private string? MoeSiteRefusal(int layer, string proj, LoraLayerWeights w)
    {
        const string NoSite = "not an adaptable projection on CUDA (q/k/v/o, dense gate/up/down, and the MoE router / shared-expert / routed-expert sites)";
        bool expert = Qwen3MoeHybridLora.TryParseExpertSite(proj, out int e, out string kind);
        bool shared = proj is "mlp.shared_expert.gate_proj" or "mlp.shared_expert.up_proj" or "mlp.shared_expert.down_proj";
        bool fused = proj is "mlp.shared_experts.gate_proj" or "mlp.shared_experts.up_proj" or "mlp.shared_experts.down_proj";   // #2143: several shared experts, one fused site of width n*sI
        if (!expert && !shared && !fused && proj is not ("mlp.gate" or "mlp.shared_expert_gate")) return NoSite;
        var layers = _weights.MoeLayers;
        if (layers is null || (uint)layer >= (uint)layers.Length || layers[layer] is not { } m) return "not a MoE layer";
        int hidden = m.HiddenSize;
        (int In, int Out) want;
        if (expert)
        {
            if (e >= m.NumExperts) return $"expert {e} is outside the layer's {m.NumExperts} experts";
            want = kind == "down_proj" ? (m.MoeIntermediateSize, hidden) : (hidden, m.MoeIntermediateSize);
        }
        else if (proj == "mlp.gate") want = (hidden, m.NumExperts);
        else if (fused)
        {
            if (m.NumSharedExperts < 1 || m.SharedIntermediateSize <= 0) return "this layer has no shared expert";
            int width = m.NumSharedExperts * m.SharedIntermediateSize;
            want = proj == "mlp.shared_experts.down_proj" ? (width, hidden) : (hidden, width);
        }
        else
        {
            if (m.NumSharedExperts != 1 || m.SharedIntermediateSize <= 0) return $"adapter shared-expert sites address exactly one shared expert; this layer has {m.NumSharedExperts} (several shared experts use the fused mlp.shared_experts.* sites)";
            if (proj == "mlp.shared_expert_gate")
            {
                if (m.SharedExpertGate == 0) return "this layer has no shared-expert gate vector";
                want = (hidden, 1);
            }
            else want = proj == "mlp.shared_expert.down_proj" ? (m.SharedIntermediateSize, hidden) : (hidden, m.SharedIntermediateSize);
        }
        return w.InputDim == want.In && w.OutputDim == want.Out
            ? null
            : $"factor shape {w.InputDim}x{w.OutputDim} differs from the base projection {want.In}x{want.Out} (input x output)";
    }

    private CudaMoeLoraHook? _moeLora;          // the active adapter's MoE hook while a forward runs (null otherwise)
    private CudaMoeLoraHook? _moeLoraStaged;    // the last adapter's hook (test seam view of the cache below)
    private const int MoeLoraCacheSize = 4;     // staged adapters kept: two adapters alternating (ForwardBatch) no longer re-stage on every switch
    private readonly List<(ILoraAdapter Adapter, CudaMoeLoraHook? Hook)> _moeLoraCache = [];   // most recent last; Hook null = the adapter has no MoE sites (nothing staged)

    /// <summary>Test seam: a deliberately wrong MoE delta (mutants); <see cref="CudaMoeLoraHook.Mutant.None"/> in production.</summary>
    internal CudaMoeLoraHook.Mutant LoraMutation { get; set; }

    /// <summary>Test seam: stage-1 tmp storage of the MoE LoRA delta (true = BF16, false = F32); null follows <c>DOTLLM_LORA_TMP</c>.</summary>
    internal bool? LoraTmpBf16Override { get; set; }

    /// <summary>The staged MoE hook of the last adapter (test seam), or null.</summary>
    internal CudaMoeLoraHook? StagedMoeLoraHook => _moeLoraStaged;

    /// <summary>The forward scratch (test seam: LoRA rank columns and the active rank, #2131 review).</summary>
    internal CudaForwardState ForwardStateForTests => _state;

    /// <summary>
    /// Stages (once per adapter object) and returns the MoE LoRA hook for an adapter forward, or null when this model has no MoE layer. The hook holds F16 factors resident on the device and the fused
    /// low-rank kernel reads them directly (#2110); an adapter forward bypasses every decode graph (the captured bodies carry no adapter), so no capture is keyed on the hook.
    /// </summary>
    private CudaMoeLoraHook? StageMoeLora(ILoraAdapter adapter)
    {
        var layers = _weights.MoeLayers;
        if (layers is null) return null;
        if (!_kernels.HasLoraDeltaF16)
            throw new NotSupportedException("CUDA dense host MoE LoRA: lora_delta_f16.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        int at = _moeLoraCache.FindIndex(e => ReferenceEquals(e.Adapter, adapter));
        if (at < 0)
        {
            // Stage only the MoE sites (attention / dense FFN go through _cudaLora), and nothing at all for an adapter without any (an attention-only adapter on a MoE model).
            bool anyMoe = false;
            foreach (var (_, proj, _, _) in adapter.EnumerateWeights() ?? [])
                if (proj.StartsWith("mlp.", StringComparison.Ordinal)) { anyMoe = true; break; }
            int numExperts = 1;
            foreach (var m in layers) if (m is not null) { numExperts = Math.Max(numExperts, m.NumExperts); }
            _moeLoraCache.Add((adapter, anyMoe ? new CudaMoeLoraHook(adapter, numExperts, p => p.StartsWith("mlp.", StringComparison.Ordinal)) : null));
            if (_moeLoraCache.Count > MoeLoraCacheSize) { _moeLoraCache[0].Hook?.Dispose(); _moeLoraCache.RemoveAt(0); }
        }
        else if (at != _moeLoraCache.Count - 1)
        {
            var hit = _moeLoraCache[at]; _moeLoraCache.RemoveAt(at); _moeLoraCache.Add(hit);
        }
        var hook = _moeLoraCache[^1].Hook;
        _moeLoraStaged = hook;
        if (hook is null) return null;
        hook.TmpBf16Override = LoraTmpBf16Override;
        hook.Mutation = LoraMutation;
        return hook;
    }

    private void EnsureHighPrecisionLora(int rows)
    {
        if (!_kernels.HasLoraDeltaF16)
            throw new DotLLM.Core.Lora.LoraNotSupportedException(GetType(), "lora_delta_f16.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        if (_cudaLora is null || !ReferenceEquals(_cudaLora.Source, _currentAdapter))
            throw new InvalidOperationException("The adapter's factors were not staged before the high-precision forward (Forward(..., adapter) stages them).");
        long need = (long)rows * _cudaLora.Rank * (LoraHpTmpBf16 ? sizeof(ushort) : sizeof(float));
        if (_loraHpTmp == 0 || _loraHpTmpBytes < need)
        {
            CudaAdmission.EnsureFits($"LoRA stage-1 scratch ({rows} rows x rank {_cudaLora.Rank})", need, releasedBytes: _loraHpTmpBytes,
                remedies: "Shorten the prompt or free device memory.");
            if (_loraHpTmp != 0) CudaDriverApi.cuMemFree_v2(_loraHpTmp);
            _loraHpTmp = 0; _loraHpTmpBytes = 0;   // freed: nothing may use the old pointer even if the allocation below fails
            CudaDriverApi.cuMemAlloc_v2(out _loraHpTmp, (nuint)need).ThrowOnError();
            _loraHpTmpBytes = need;
        }
    }

    /// <summary>Adds the active adapter's delta for (<paramref name="layer"/>, <paramref name="proj"/>) to the F32 projection output <paramref name="y"/> (input <paramref name="x"/> F32).</summary>
    private void ApplyLoraHighPrecision(int layer, string proj, nint x, nint y, int rows)
    {
        if (_currentAdapter is null || _cudaLora is null) return;
        if (!_cudaLora.TryGet(layer, proj, out nint a, out nint b, out int inDim, out int outDim, out int rank, out float scale)) return;
        var mutant = HpLoraMutant;
        if (scale == 0f) return;   // y stays bit-identical to the base run (y + 0 would turn -0 into +0)
        if (mutant == HighPrecisionLoraMutant.SkipOProj && proj == "o_proj" || mutant == HighPrecisionLoraMutant.SkipDownProj && proj == "down_proj") return;
        if (mutant == HighPrecisionLoraMutant.DropScale) scale = 1f;
        int passes = mutant == HighPrecisionLoraMutant.ApplyTwice ? 2 : 1;
        for (int p = 0; p < passes; p++)
        {
            _kernels.LaunchLoraDeltaF16(x, b, a, _loraHpTmp, y, rows, inDim, outDim, rank, scale, _stream.Handle, tmpBf16: LoraHpTmpBf16);
            HighPrecisionLoraLaunches++;
        }
    }

    // Adapters the registry released (#2143, LoraAdapterLifetime): their staged factors are freed on this model's own thread, at its next forward (or at its
    // disposal), never from the releasing request's thread, which would race a forward staging another adapter.
    private readonly DotLLM.Core.Lora.LoraReleaseInbox _loraReleased = new();

    /// <inheritdoc/>
    /// <remarks>#2143: frees what this model staged for adapters the registry released; called by the server under the model's gate when an adapter goes,
    /// so an idle model (or one serving only base requests) does not hold a deleted adapter's device memory.</remarks>
    public void DrainReleasedLoraAdapters() { if (_loraReleased is { IsEmpty: false } && _currentAdapter is null) DrainReleasedLora(); }

    private void DrainReleasedLora()
    {
        while (_loraReleased is not null && _loraReleased.TryTake(out var released))
        {
            if (DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(_loraValidated, released)) _loraValidated = null;
            _modelSite?.Release(released);   // #2332: the embedding / LM-head factors
            if (_cudaLora is not null && DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(_cudaLora.Source, released))
            {
                _context.MakeCurrent();
                _cudaLora.Dispose();
                _cudaLora = null;
            }
            if (_loraF16 is not null && DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(_loraF16.Source, released))   // the F32 dense (Gemma family) forward's copy (#2160)
            {
                _context.MakeCurrent();
                _loraF16.Dispose();
                _loraF16 = null;
            }
            if (_g4Lora is not null && DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(_g4Lora.Source, released))   // the Gemma 4 forward's hook (#2159)
            {
                _context.MakeCurrent();
                _g4Lora.Dispose();
                _g4Lora = null;
            }
            for (int mi = _mlaLoraCache.Count - 1; mi >= 0; mi--)   // the MLA attention hooks are cached per adapter too
                if (DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(_mlaLoraCache[mi].Source, released))
                {
                    _context.MakeCurrent();
                    var h = _mlaLoraCache[mi];
                    _mlaLoraCache.RemoveAt(mi);
                    if (ReferenceEquals(_mlaLora, h)) _mlaLora = null;
                    h.Dispose();
                }
            // The MoE hooks (router / shared / routed-expert factors) are cached per adapter too.
            int at = _moeLoraCache?.FindIndex(e => DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(e.Adapter, released)) ?? -1;
            if (at >= 0)
            {
                var hook = _moeLoraCache![at].Hook;
                _moeLoraCache.RemoveAt(at);
                if (ReferenceEquals(_moeLoraStaged, hook)) _moeLoraStaged = null;
                if (hook is not null) { _context.MakeCurrent(); hook.Dispose(); }
            }
        }
    }

    /// <summary>Optional PostLayer residual modifier (#1919): called after every layer of the eager forward; a set modifier bypasses the decode graphs. Null costs one branch per layer.</summary>
    public ICudaResidualModifier? ResidualModifier { get; set; }

    private readonly CudaWeights _weights;
    private readonly CudaForwardState _state;
    private readonly CudaStream _stream;
    private readonly CudaCublasHandle _cublas;
    private readonly CudaContext _context;
    private readonly CudaKernels _kernels;
    private readonly GgufFile? _gguf;
    private readonly TransformerWeights? _cpuWeights;
    private readonly int _deviceId;
    private readonly float _ropeTheta;
    private readonly int _ropeDim;
    private readonly int _ropeType;
    // Dense-YaRN scaling (#366). _ropeYarnInvFreq is CudaWeights' [_ropeDim/2] device
    // buffer of ramped inverse frequencies (0 when the model has no dense YaRN), and
    // _ropeYarnMscale the companion cos/sin multiplier (1.0f when inactive). Every RoPE
    // launch on this model's paths threads both through; the (0, 1.0f) pair is the
    // kernels' bit-identical no-scaling sentinel. Owned by CudaWeights — do NOT free here.
    private readonly nint _ropeYarnInvFreq;
    private readonly float _ropeYarnMscale;
    private readonly bool _useHighPrecisionForward;

    /// <summary>
    /// Number of loader-owned host allocations that were stream-freed (released as
    /// soon as their host→device copy completed, rather than at
    /// <see cref="TransformerWeights.Dispose"/>) during the most recent load on the
    /// direct-to-device path. Zero when the host weights were retained for a CPU-side
    /// forward (high-precision I-quant / Gemma-4), for a pure-mmap GGUF load where the
    /// per-layer projections are mmap views (nothing owned to free), or for the hybrid /
    /// pipeline paths (which retain the host bundle). Diagnostic only.
    /// </summary>
    internal static int LastLoadStreamedHostFreeCount { get; private set; }

    // ── Gemma-4 (DiffusionGemma AR) per-attention-type rope params ──
    // Sliding (SWA) layers use _ropeTheta/_ropeDim (full NeoX rotation over the
    // sliding head dim). Global (full-attention) layers use _gemma4GlobalRopeTheta
    // and a PARTIAL NeoX rotation of _gemma4GlobalRotatedPairs pairs, coupling
    // (i, i + GlobalHeadDim/2), with the freq base over the full GlobalHeadDim.
    // Computed once in the ctor; mirror of TransformerModel's GetLayerRope.
    private readonly bool _isGemma4;
    private bool _disposed;
    private readonly float _gemma4GlobalRopeTheta;
    private readonly int _gemma4GlobalRotatedPairs;
    private readonly float _gemma4FinalSoftcap;

    // ── Gemma 1 / CodeGemma / Gemma 2 (GGUF `gemma` / `gemma2`) ──
    // The generic FP16 forward has no GeGLU, embedding scale, post-attn/post-FFN norms, attention
    // or final soft-capping, nor the query_pre_attn_scalar score scale — and Gemma's residual
    // stream overflows FP16. These models therefore run a dedicated FP32 forward
    // (ForwardGemmaF32) over the standard FP16 CudaKvCache. Norm gains are kept as F32 device
    // vectors (the generic loader only uploads F16 copies).
    private readonly bool _isGemmaFamily;

    // ── Muse Glimmer (#2411) ──
    // Runs the GENERIC F16 layer loop (quantized weights read in place, F16 KV) with: a weightless RMSNorm on the embedding rows, a sigmoid output gate
    // (attn_gate GEMV on the normed block input, multiplied into the attention output before attn_output), post-attention / post-FFN sandwich norms with
    // epsilon 1e-8 ahead of the residual adds, NoPE on the global layers, and logits scaled by logit_scale BEFORE the soft-cap.
    private readonly bool _isMuse;

    /// <summary>
    /// A Muse model's prompt is prefilled in forwards of at most the rows a sliding-window ring takes without growing (#2440,
    /// <see cref="Core.Attention.SlidingWindowRows.MaxAppendWithoutGrowth"/>, 2111 rows at W = 2048). One pass over a long prompt would regrow every windowed layer
    /// to the prompt length in the same forward (39 layers for Muse Glimmer), a device allocation no admission had sized. 0 for every other model.
    /// </summary>
    public int PreferredPrefillChunkTokens => _isMuse ? Core.Attention.SlidingWindowRows.MaxAppendWithoutGrowth(Core.Attention.KvGeometry.FromConfig(Config, compactSlidingWindows: true)) : 0;
    private readonly float _museLogitScale;
    private readonly float _museFinalSoftcap;

    // Test-only mutants (#2411, "prove the test can fail"): each breaks exactly one Muse Glimmer semantic. Static, set by a test around a fresh model; never set in production.
    internal static bool MuseWindowMutant;             // sliding window one row too wide (#2414)
    internal static bool MuseRowBaseMutant;            // attention ignores the ring row base (#2414)
    internal static bool MuseGateOffMutant;            // skip the sigmoid output gate
    internal static bool MuseNopeAsRopeMutant;         // rotate the global (NoPE) layers too
    internal static bool MuseLogitOrderMutant;         // soft-cap THEN logit_scale (wrong order)
    internal static bool MuseEmbedNormOffMutant;       // skip the weightless embedding RMSNorm
    internal static bool MusePostNormEpsMutant;        // post-norm eps = model eps instead of 1e-8
    private GemmaNormSet[]? _gemmaNorms;
    private nint _gemmaOutputNormF32;
    private nint _gemmaKvScratchK;
    private nint _gemmaKvScratchV;
    private long _gemmaKvScratchElems;

    /// <summary>Per-layer F32 device norm gains for the Gemma forward (post norms are 0 on Gemma 1).</summary>
    private readonly record struct GemmaNormSet(nint AttnNorm, nint PostAttnNorm, nint FfnNorm, nint PostFfnNorm,
        nint QNorm, nint KNorm);

    // Gemma 3 dual RoPE: [ropeDim/2] F32 device inverse frequencies for the FULL-attention (global) layers
    // (theta_global with the linear scale folded in). The local table is the model's _ropeTheta/_ropeDim.
    private nint _gemma3GlobalInvFreq;

    // Launch-ceiling profiling (env DOTLLM_PROFILE_LAUNCH=1).
    // Measures CPU-side kernel-dispatch time (queue all launches, no GPU wait) vs the full
    // forward including the single _stream.Synchronize(). Zero-cost when the env var is unset.
    private static readonly bool s_profileLaunch =
        Environment.GetEnvironmentVariable("DOTLLM_PROFILE_LAUNCH") == "1";
    private long _profDispatchTicks;   // accumulated dispatch-only ticks (decode steps)
    private long _profTotalTicks;      // accumulated total forward ticks (decode steps)
    private int _profSteps;            // counted steady-state decode steps
    private int _profWarmupSkipped;    // warmup decode steps skipped before accumulation
    private const int ProfWarmupSteps = 10; // skip first N decode steps (lazy alloc/JIT)
    private static readonly bool s_i2sA8Decode =
        Environment.GetEnvironmentVariable("DOTLLM_CUDA_I2S_A8") == "1";

    // LoRA adapter staging — set by the 5-arg Forward overload. Read in the layer
    // loop to gate fused decode kernels off and apply the per-projection delta.
    private ILoraAdapter? _currentAdapter;

    /// <summary>Test seam (#2359 mutant): turns the dense KV-cache adapter-ownership guard off, so a test can show its refusals disappear with the guard.</summary>
    internal bool LoraOwnershipGuardDisabled { get; set; }
    private CudaLoraWeights? _cudaLora;
    private CudaModelSiteLora? _modelSite;   // #2332: embedding / LM-head LoRA (staged factors per adapter + the stage-1 scratch), created on first use

    /// <summary>The embedding / LM-head LoRA applier (#2332).</summary>
    private CudaModelSiteLora ModelSite => _modelSite ??= new CudaModelSiteLora(_kernels) { DoraTables = CudaModelSiteLora.TablesFromWeights(_weights, _cpuWeights) };

    /// <summary>Test seam: the model-site LoRA applier (mutants, launch counter).</summary>
    internal CudaModelSiteLora ModelSiteLoraForTest => ModelSite;

    /// <summary>The staged embedding / LM-head factors of the adapter of the forward in flight (null: none, so no delta runs).</summary>
    private CudaLoraWeightsF16? ModelSiteWeights => _currentAdapter is null ? null : _modelSite?.Lookup(_currentAdapter);

    /// <summary>Stages the adapter's model-level sites (#2332) and sizes their scratch for <paramref name="rows"/> rows, before the forward enqueues anything.</summary>
    private void StageModelSites(ILoraAdapter adapter, int rows)
    {
        if (!LoraModelSites.HasAny(adapter)) return;
        ModelSite.RequireKernels(nameof(CudaTransformerModel), f16Activations: !_isGemmaFamily && !_isGemma4 && !_useHighPrecisionForward);
        if (_loraReleased is { IsEmpty: false }) DrainReleasedLora();
        ModelSite.Stage(adapter, rows);
        _loraReleased.Watch(adapter);
    }

    /// <summary>Admits, before any request of a batch runs, the device bytes the embedding / LM-head factors of its not-yet-staged adapters need.</summary>
    private void AdmitBatchModelSites(IReadOnlyList<SequenceForwardRequest> requests)
    {
        long need = 0; var seen = new HashSet<ILoraAdapter>(ReferenceEqualityComparer.Instance);
        foreach (var r in requests)
        {
            if (r.Adapter is not { } a || LoraScale.IsZero(a) || !seen.Add(a) || _modelSite?.Lookup(a) is not null) continue;
            need += CudaModelSiteLora.PlannedSiteBytes(a);
        }
        if (need > 0)
            CudaAdmission.EnsureFits($"embedding / LM-head LoRA factors of a {seen.Count}-adapter batch", need,
                remedies: "Use lower-rank adapters, fewer distinct adapters per batch, or free GPU memory");
    }

    /// <summary>
    /// Steady-state status of the single-token decode CUDA graph (last decode step). Diagnostic only.
    /// </summary>
    public CudaDecodeGraphState DecodeGraphState { get; private set; } = CudaDecodeGraphState.None;

    // G3 tensor-core prefill-attention path (cuBLAS QK/PV + coalesced causal softmax).
    // Owns the grow-on-demand scores scratch; used only when CudaG3Attention.CanUse(...)
    // confirms a pure square-causal global-attention prefill. Otherwise attention_f16.
    private readonly CudaG3Attention _g3Attention;

    // G-flash long-context prefill-attention path (hand-fused mma.sync flash kernel). Used
    // ahead of G3 when CudaFlashAttention.CanUse(...) confirms a long-enough (s >= crossover)
    // pure square-causal global prefill at the prototype head shape (headDim 64). Otherwise
    // the dispatch falls through to G3, then attention_f16.
    private readonly CudaFlashAttention _flashAttention;

    // #1922: split-KV tensor-core decode attention at depth (eager decode, f16 / q8_0 / q4_0 / TurboQuant in place).
    private readonly CudaDenseDecodeV2 _denseDecodeV2;
    internal CudaDenseDecodeV2 DenseDecodeV2 => _denseDecodeV2;

    /// <inheritdoc/>
    public ModelConfig Config { get; private set; }

    /// <summary>
    /// The window the model was loaded with, before any <see cref="LimitContextLength"/> (issue #1841): the checkpoint's own.
    /// </summary>
    public int NativeMaxSequenceLength { get; }

    /// <summary>
    /// Lowers the served context window (issue #1841): <c>--ctx-size</c>, the fit to free VRAM
    /// (<see cref="MeasureServingContextFit"/>) or the paged pool's capacity. <see cref="Config"/>'s <c>MaxSequenceLength</c> then
    /// bounds every KV allocation and prompt-length check, the server reports it in <c>/props</c>, <c>/v1/status</c> and
    /// <c>/v1/models</c>, and the forward scratch never rounds its capacity past it.
    /// </summary>
    /// <param name="maxSequenceLength">The new window, 1..<see cref="NativeMaxSequenceLength"/>.</param>
    public void LimitContextLength(int maxSequenceLength)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSequenceLength);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(maxSequenceLength, NativeMaxSequenceLength);
        Config = Config with { MaxSequenceLength = maxSequenceLength };
        _state.CapacityCap = maxSequenceLength;
    }

    // #1834: the runtime backstop for spill that admission cannot see (another process growing on the same card after the fit).
    private readonly GpuSpillMonitor _spillMonitor;

    /// <summary>Whether the WDDM spill monitor is attached (tests; #1834).</summary>
    internal bool HasSpillMonitor => _spillMonitor is not null;

    /// <summary>Whether a cold square-causal prefill of <paramref name="seqLen"/> rows may take G3 on this model (tests; #1848).</summary>
    internal bool G3CanUse(int seqLen)
        => _g3Attention.CanUse(seqLen, seqLen, 0, Config.SlidingWindowSize ?? 0, Config.NumAttentionHeads, Config.NumKvHeads);

    /// <summary>Score elements the G3 scratch holds now (tests; #1848).</summary>
    internal long G3ScratchElems => _g3Attention.PlaneElems;

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _state.AllocatedBytes;

    /// <summary>Non-null when model weights exceed available VRAM. Caller should display after loading.</summary>
    public string? VramWarning { get; }

    /// <summary>Debug: limit the number of transformer layers processed. 0 = all layers (default). -1 = skip all layers (embedding + LM head only).</summary>
    internal int DebugMaxLayers { get; set; }

    /// <summary>Diagnostic (issue #221): number of transformer layers with GPU weights loaded.</summary>
    internal int DiagLayerCount => _weights.Layers.Length;

    /// <summary>
    /// Diagnostic (issue #221): whether the QKV weight-packing load-time optimization
    /// (<c>CudaWeights.TryUploadPackedThree</c>) succeeded for the given layer — i.e.
    /// <c>lw.QkvPacked != 0</c>.
    /// </summary>
    internal bool DiagIsQkvPacked(int layer) => _weights.Layers[layer].QkvPacked != 0;

    /// <summary>
    /// Diagnostic (issue #221): whether the Gate/Up weight-packing load-time optimization
    /// (<c>CudaWeights.TryUploadPackedTwo</c>) succeeded for the given layer — i.e.
    /// <c>lw.GateUpPacked != 0</c>.
    /// </summary>
    internal bool DiagIsGateUpPacked(int layer) => _weights.Layers[layer].GateUpPacked != 0;

    /// <summary>
    /// Diagnostic (issue #221): whether the decode-time fused I2_S QKV GEMV
    /// (<see cref="CanFuseI2SDecode(int, QuantizationType, QuantizationType, QuantizationType, int, int, int)"/>,
    /// dispatched as <c>LaunchI2_SGemv3F16In</c>) would engage for the given layer at
    /// <c>seqLen == 1</c> (single-token decode). Independent of <see cref="DiagIsQkvPacked"/> —
    /// this fused path reads the three per-tensor quantized pointers directly and never consults
    /// the packed QKV buffer.
    /// </summary>
    internal bool DiagCanFuseQkvDecode(int layer)
    {
        ref readonly var lw = ref _weights.Layers[layer];
        return CanFuseI2SDecode(1, lw.QQuantType, lw.KQuantType, lw.VQuantType,
            lw.QInputDim, lw.KInputDim, lw.VInputDim);
    }

    /// <summary>
    /// Diagnostic (issue #221): whether the decode-time fused I2_S Gate/Up GEMV
    /// (<c>LaunchI2_SGemv2F16In</c>) would engage for the given layer at <c>seqLen == 1</c>.
    /// Independent of <see cref="DiagIsGateUpPacked"/> — see <see cref="DiagCanFuseQkvDecode"/>.
    /// </summary>
    internal bool DiagCanFuseGateUpDecode(int layer)
    {
        ref readonly var lw = ref _weights.Layers[layer];
        return CanFuseI2SDecode(1, lw.GateQuantType, lw.UpQuantType, lw.GateInputDim, lw.UpInputDim);
    }

    /// <summary>Debug: override RoPE type. -1 = use model's type (default).</summary>
    internal int DebugRopeTypeOverride { get; set; } = -1;

    /// <summary>Debug: skip bias add operations.</summary>
    internal bool DebugSkipBias { get; set; }

    /// <summary>
    /// Debug: when &gt;= 0, copy the row-major attention output ([seqLen × numHeads·headDim])
    /// of this layer index into <see cref="DebugAttnOutputCapture"/> right after the
    /// attention dispatch. Used to isolate G3-vs-attention_f16 parity at the attention
    /// output (before downstream O-proj/FFN/LM-head amplification). -1 disables.
    /// </summary>
    internal int DebugCaptureAttnLayer { get; set; } = -1;

    /// <summary>Debug: host copy of the captured attention output (FP16 bits). Null until captured.</summary>
    internal ushort[]? DebugAttnOutputCapture { get; private set; }

    /// <summary>
    /// When true, <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>
    /// brackets the kernel-launch sequence with CUDA events so <see cref="LastGpuLaunchMs"/>
    /// reports the GPU-side wallclock between the first and last kernel of the forward pass.
    /// Wall time is measured by the caller; <c>wall - LastGpuLaunchMs</c> bounds the
    /// host-dispatch + sync + D2H overhead. Off by default — events themselves are cheap
    /// but the read after sync adds a little host-side serialisation.
    /// </summary>
    internal bool ProfilingEnabled { get; set; }

    /// <summary>GPU wallclock (ms) of the most recent <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/> when <see cref="ProfilingEnabled"/> is on. NaN otherwise.</summary>
    internal float LastGpuLaunchMs { get; private set; } = float.NaN;

    /// <summary>Per-category GPU time (ms) for the most recent profiled forward, indexed by <see cref="ProfileCategory"/>.</summary>
    internal float[] LastCategoryMs => _categoryMsLast;

    /// <summary>
    /// When set, single-token decode steps are captured into a CUDA Graph the first time
    /// they are seen, then replayed via <c>cuGraphLaunch</c> on each subsequent step.
    /// Collapses ~400 per-step kernel submissions into one stream packet — typically
    /// 2-3× decode speedup on Windows / WDDM where each launch costs ~22 µs.
    /// <para>
    /// Both the standard <see cref="CudaKvCache"/> and the mixed-precision
    /// <see cref="CudaQuantizedKvCache"/> (with <c>WindowCapacity &gt; 0</c>) decode
    /// paths are graph-capable. Pure-quantized configs (<c>WindowCapacity == 0</c>)
    /// stay on the eager path. Prefill (seqLen &gt; 1) always stays eager. The graph is
    /// invalidated when the kvCache identity changes or when <see cref="DebugMaxLayers"/>
    /// flips between calls.
    /// </para>
    /// <para>
    /// <b>Default ON</b> (post re-bench on RTX 3060: graph is never slower across
    /// SmolLM-135M / Qwen3-4B / Qwen3-8B). Override with the
    /// <c>DOTLLM_DISABLE_GRAPH_CAPTURE=1</c> env var (matches the
    /// <c>DOTLLM_DISABLE_*</c> kernel-feature convention) or by explicitly
    /// assigning <c>false</c>. When the model is constructed without the
    /// kv-write fusion kernel (<see cref="CudaKernels.HasKvWriteKernel"/>),
    /// the default silently falls back to eager and a one-line warning is
    /// emitted — speculative decoding (multi-token decode) and prefill
    /// (multi-token forward) always fall through to the eager path at
    /// runtime regardless of this flag.
    /// </para>
    /// </summary>
    public bool UseGraphCapture { get; set; }

    /// <summary>
    /// Paged-cache attention calls that read the block pool in place (<c>attention_f16_paged</c>),
    /// one per layer per decode step (issue #1839). Diagnostics: proves which paged path ran.
    /// </summary>
    internal long PagedNativeAttentionCalls { get; private set; }

    /// <summary>Paged-cache attention calls that took the gather-into-scratch path (prefill, sinks, opt-out).</summary>
    internal long PagedGatherAttentionCalls { get; private set; }

    /// <summary>
    /// Whether a paged-cache attention call reads the pool in place instead of gathering it
    /// (issue #200 / #1839): single-token decode, no attention sinks (the paged kernel has no sink
    /// epilogue), the kill-switch not set, and the kernel present in the loaded PTX.
    /// </summary>
    internal static bool UsePagedNativeAttention(int seqLen, nint layerSinks, bool enabled, bool hasKernel)
        => seqLen == 1 && layerSinks == 0 && enabled && hasKernel;

    /// <summary>
    /// Most rows one forward projects through the LM head. Each row is its own in-place GEMV: a batched projection of a quantized
    /// LM head would expand the whole vocab x hidden matrix into a scratch sized for layer projections (#1099).
    /// </summary>
    internal const int MaxLogitRows = 16;   // a DFlash2 block verifies 16 rows (#2430)

    /// <summary>Whether this model's F16 GEMMs accumulate in FP16 (#2295). Test seam.</summary>
    internal bool UsesFp16Accumulate => CudaGemm.Uses16F(_cublas.Handle);

    private int _allRowLogitsLimit = 1;
    private nint _rowLogitsF16;     // [MaxLogitRows, vocab] F16, allocated by the first multi-row forward
    private bool _lastLogitsOnly;

    /// <summary>Developer opt-in for draft-model and prompt-lookup speculation on this host (#2085):
    /// <c>DOTLLM_CUDA_SPECULATION=1</c>. Mutable for tests.</summary>
    internal static bool SpeculationOptIn = Environment.GetEnvironmentVariable("DOTLLM_CUDA_SPECULATION") == "1";

    /// <summary>
    /// Non-null unless opted in. Measured on an RTX 3060 (#2085): verify rows differ from one-token decode (at every depth with
    /// Q8_0 weights, whose projections take another path; from 512 cached tokens with Q4_K, where decode switches attention kernel), so near-ties flip and
    /// greedy output changes.
    /// </summary>
    public string? SpeculationBlocker => SpeculationOptIn
        ? null
        : "speculation is off on dense CUDA: its verify rows differ from one-token decode, which changes greedy output (#2085); " +
          "DOTLLM_CUDA_SPECULATION=1 turns it on anyway";

    /// <summary>
    /// Longest forward that returns a logit row per token: 1 until a caller widens it with
    /// <see cref="TrySetAllRowLogitsLimit"/> (speculative verification, #2030). Longer forwards return the last row only.
    /// </summary>
    public int MaxAllRowLogitsLength => _allRowLogitsLimit;

    /// <summary>
    /// Raises <see cref="MaxAllRowLogitsLength"/> to <paramref name="maxSeqLen"/>, capped at <see cref="MaxLogitRows"/>.
    /// False on the Gemma forwards, which project one row, and on MLA models: the MLA attention appends to its own K/V cache,
    /// which speculation cannot roll back, so a rejected draft would stay in the history.
    /// </summary>
    /// <param name="maxSeqLen">Rows the caller wants back from one forward.</param>
    /// <returns>True when a forward of <paramref name="maxSeqLen"/> tokens now returns every row.</returns>
    public bool TrySetAllRowLogitsLimit(int maxSeqLen)
    {
        if (_isGemma4 || _isGemmaFamily || _weights.MlaLayers is not null) return false;
        _allRowLogitsLimit = Math.Max(_allRowLogitsLimit, Math.Min(maxSeqLen, MaxLogitRows));
        return maxSeqLen <= _allRowLogitsLimit;
    }

    /// <summary>
    /// As the four-argument forward, but <paramref name="lastTokenLogitsOnly"/> keeps the result at one row even within the
    /// all-row limit (prefill reads nothing else).
    /// </summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
                           bool lastTokenLogitsOnly)
    {
        _lastLogitsOnly = lastTokenLogitsOnly;
        try { return Forward(tokenIds, positions, deviceId, kvCache); }
        finally { _lastLogitsOnly = false; }
    }

    /// <summary>
    /// The hint-aware forward under an optional LoRA adapter (#2315): without this override <see cref="IModel"/>'s default drops the hint once
    /// an adapter is present, so a LoRA prefill would return up to <see cref="MaxAllRowLogitsLength"/> rows instead of one and a verify
    /// forward would not state that it wants every row.
    /// </summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
                           ILoraAdapter? adapter, IMtpState? mtpState, bool lastTokenLogitsOnly)
    {
        if (mtpState is not null) return ((IModel)this).Forward(tokenIds, positions, deviceId, kvCache, adapter, mtpState);
        _lastLogitsOnly = lastTokenLogitsOnly;
        try { return Forward(tokenIds, positions, deviceId, kvCache, adapter); }
        finally { _lastLogitsOnly = false; }
    }

    /// <summary>
    /// Power of two the F16 residual stream is carried at on architectures whose residual nears the F16 range (Flint, #1191):
    /// default 1/8 (<c>DOTLLM_CUDA_RESIDUAL_SCALE</c>; 1 disables it for A/B). Exact: every residual read is an RMSNorm.
    /// </summary>
    internal float ResidualStreamScale { get; set; } =
        float.TryParse(Environment.GetEnvironmentVariable("DOTLLM_CUDA_RESIDUAL_SCALE"), System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out float rs) && rs > 0f && MathF.ScaleB(1f, MathF.ILogB(rs)) == rs ? rs : 0.125f;   // powers of two only: exact

    /// <summary>Env-var override for the default-on graph-capture path. Set
    /// <c>DOTLLM_DISABLE_GRAPH_CAPTURE=1</c> to force eager decode regardless
    /// of capability. Test/benchmark hook follows the same convention as
    /// <see cref="CudaKernels.DisablePreQ8_1"/>, etc.</summary>
    public static bool DisableGraphCapture { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_DISABLE_GRAPH_CAPTURE") == "1";

    /// <summary>
    /// Issue #213 mitigation: BitNet-only context-depth ceiling for the CUDA-Graphs decode
    /// path. Root cause (confirmed via <c>CudaAttentionDynVsScalarPerfTest</c>, an isolated
    /// CUDA-event microbenchmark with no graph capture involved): the graph-friendly
    /// <c>attention_f16_dyn</c> kernel entry point (device-pointer <c>seq_kv</c>/
    /// <c>position_offset</c>, required so the graph can replay with a growing KV length
    /// without re-instantiation) is measurably slower per launch than the eager path's
    /// <c>attention_f16</c> (scalar kernel args) at the SAME <c>seq_kv</c> — identical
    /// register count and zero local-memory spill for both (<c>DebugGetAttentionFuncStats</c>),
    /// so this is a SASS-scheduling inefficiency in the dyn entry point, not an
    /// occupancy/resource difference. The per-launch gap grows from single-digit µs at
    /// shallow depth to 100+ µs at seq_kv≈1500-2000, and — summed across every BitNet decode
    /// layer — eventually exceeds CUDA Graphs' launch-overhead savings, producing the
    /// deep-context regression. Until the dyn kernel itself is fixed (or the graph body is
    /// restructured to patch captured node parameters via <c>cuGraphExecKernelNodeSetParams</c>
    /// instead of a device-pointer indirection — tracked as a follow-up), BitNet falls back to
    /// eager once the running KV length would exceed this ceiling, preserving the proven
    /// shallow/moderate-depth graph-capture win while avoiding the deep-context loss. Default
    /// 384 sits with margin below the measured zero-crossing (~context 480-560 depending on
    /// model shape) for both real BitNet models this was validated against. Override via
    /// <c>DOTLLM_BITNET_GRAPH_MAX_DEPTH</c> (int) for experimentation. Superseded in scope (not
    /// value) by <see cref="GraphCaptureMaxDepth"/> below, which generalizes this same mitigation
    /// shape to every architecture (issue #218) -- see that property's doc comment.
    /// </summary>
    public static int BitNetGraphCaptureMaxDepth { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_BITNET_GRAPH_MAX_DEPTH"),
            out int v) ? v : 384;

    /// <summary>
    /// Issue #218: generalizes <see cref="BitNetGraphCaptureMaxDepth"/>'s depth-ceiling mitigation
    /// to every graph-capable architecture, not just BitNet. #213/#217 found and fixed the
    /// regression for BitNet specifically; #218 confirmed via real-model benchmarks
    /// (Falcon-E-3B-Instruct, Falcon3-3B-Base-1.58bit -- I2_S/Llama-arch, not BitNet) that the
    /// same underlying <c>attention_f16_dyn</c> per-launch cost regresses non-BitNet decode too,
    /// worse than BitNet did (-21.8% decode throughput at depth 1536 on Falcon-E-3B, uncapped).
    /// <para>
    /// Issue #218 also shipped a real kernel-level partial fix (native/kernels/attention.cu:
    /// <c>attention_f16_dyn</c> now has only thread 0 dereference the device-resident
    /// <c>seq_kv</c>/<c>position_offset</c> pointers, broadcasting via shared memory instead of
    /// every one of the 256 threads/8 warps independently paying the load latency) -- this closed
    /// roughly a third of the regression (Falcon-E-3B depth 1536: -21.8% to -13.6% measured
    /// post-fix) but did not eliminate it, so this ceiling remains necessary as the backstop for
    /// the residual gap. This property is the general-architecture ceiling; BitNet keeps using its
    /// own separately-validated (and tighter) <see cref="BitNetGraphCaptureMaxDepth"/> instead --
    /// the two are not combined/multiplied, each architecture uses exactly one.
    /// </para>
    /// Default 512 sits with margin below the observed zero-crossing (regression becomes clearly
    /// negative between depth 512 and 1024 on both Falcon-E-3B-Instruct and
    /// Falcon3-3B-Base-1.58bit, post kernel-fix). Override via <c>DOTLLM_GRAPH_MAX_DEPTH</c> (int)
    /// for experimentation.
    /// </summary>
    public static int GraphCaptureMaxDepth { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_GRAPH_MAX_DEPTH"),
            out int gv) ? gv : 512;

    /// <summary>Disable the F32 activation correctness path for IQ4-family models.</summary>
    public static bool EnableHighPrecisionIQuants { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_ENABLE_HIGH_PRECISION_IQUANTS") == "1";

    private nint _evtStart;
    private nint _evtEnd;

    // ── CUDA Graphs decode-capture state ──
    // Two device-resident ints feed graph-baked kernel pointers so seq_kv and the
    // RoPE/attention position offset can grow per replay without re-instantiation:
    //   _decodePosDevice   — int  (= absolute decode position; seq_kv = pos + 1)
    //   _decodeSeqKvDevice — int  (= seq_kv = pos + 1)
    // Host bumps both via cuMemcpyHtoD_v2 (~1 µs each) before each cuGraphLaunch.
    private nint _decodePosDevice;
    private nint _decodeSeqKvDevice;
    private nint _decodeGraph;       // cuGraph handle (intermediate, freed after instantiate)
    private nint _decodeGraphExec;   // cuGraphExec handle (the launchable instance)
    // KvCache the graph was captured against (may be CudaKvCache or CudaQuantizedKvCache);
    // invalidate if it changes. Stored as object since both implementations are graph-capable
    // but go through different launch sequences.
    private object? _decodeGraphKvCache;
    private int _decodeGraphLayerCount;       // DebugMaxLayers snapshot at capture time
    private int _decodeGraphKvGeneration;     // the cache's Generation at capture time: a grown cache has new buffers (#1594)

    // ── graph-engagement observables (#338) ─────────────────────────────────────────────
    // Setting UseGraphCapture is NOT evidence that capture engaged: the constructor clears the
    // flag when the kv-write kernel is missing, and the dispatch gate above re-checks six more
    // conditions (batched call, multi-token, profiling, MLA/MoE, active LoRA adapter, depth
    // ceiling) — each of which silently routes to the eager body with at most a one-line
    // warning. An equivalence test that compares "eager" against a run that silently fell back
    // to eager passes green while proving nothing, which is exactly what the graph-capture
    // suite was doing. These counters are the observable that lets a test assert engagement
    // instead of assuming it. Internal (InternalsVisibleTo DotLLM.Tests.Unit/Integration);
    // plain int fields on a non-thread-safe model, no interlocking, no hot-path cost.

    /// <summary>Number of <c>cuGraphLaunch</c> replays performed by the decode fast path.</summary>
    internal int GraphReplayCount { get; private set; }

    /// <summary>Number of times a decode graph was captured and instantiated.</summary>
    internal int GraphCaptureCount { get; private set; }

    /// <summary>Number of single-token decodes that fell through to the eager body.</summary>
    internal int EagerDecodeCount { get; private set; }

    // ── MLA / MoE per-model state (lazy-allocated, populated only when the
    //    model declares the matching config) ──
    // RoPE cos/sin tables for MLA's decoupled rope sub-dimension. Shape:
    // [maxSeqLen, qkRopeHeadDim/2] each, F32. Allocated on first MLA forward.
    private nint _mlaRopeCosF32;
    private nint _mlaRopeSinF32;
    private int _mlaRopeMaxSeqLen;
    // FP16 MLA scratch + KV cache (Phase A expanded layout). The KV cache is
    // owned by the model since the standard kvCache parameter shape doesn't
    // match MLA's decoupled K_nope / V / K_pe storage. Reset when positions[0]==0.
    private CudaMlaScratchF16? _mlaScratchF16;
    private CudaMlaKvCache? _mlaKvCache;
    // F32 staging buffers for the F16↔F32 conversion at the MoE FFN boundary
    // (the routed-MoE kernel takes F32 in/out; the rest of the model is F16).
    private nint _moeStagingInF32;
    private nint _moeStagingOutF32;
    private int _moeStagingCapacityElems;
    private CudaMoeScratch? _moeScratch;

    /// <summary>Test seam: frees the MoE scratch so that the next forward has to grow it again.</summary>
    internal void ReleaseRowScratchForTest() { _context.MakeCurrent(); _stream.Synchronize(); _moeScratch?.ReleaseScratch(); }
    // CPU leg for MoE layers whose routed experts stay in the mmap'd GGUF (--cpu-moe / --n-cpu-moe, #1187). Null when
    // every expert is device-resident.
    private CudaMoeHostExperts? _moeHost;

    /// <summary>The forward's scratch (tests).</summary>
    internal CudaForwardState ForwardState => _state;

    /// <summary>The device weights (tests).</summary>
    internal CudaWeights DeviceWeights => _weights;

    // MoE decode graph (#1210): the eager decode body captured whole, CPU-expert layers as host-function nodes.
    private nint _moeGraph;
    private nint _moeGraphExec;
    private object? _moeGraphKey;
    private object? _moeGraphWarmKv;       // the cache whose first decode step ran eagerly (allocates the lazy scratch)
    private bool _moeGraphCapturing;
    private bool _moeGraphFailed;
    private bool? _moeGraphCapable;
    private int _scratchGeneration;        // bumped when the MoE staging or the host-embedding staging moves
    private nint _moeGraphScalarsHost;     // pinned int[4]: token, position, KV length

    /// <summary>
    /// Captures single-token decode of MoE models into a CUDA graph (#1210). On by default with <see cref="UseGraphCapture"/>;
    /// <c>DOTLLM_CUDA_MOE_GRAPH=0</c> keeps the eager body (A/B).
    /// </summary>
    internal static bool MoeDecodeGraphEnabled { get; set; } =
        Environment.GetEnvironmentVariable("DOTLLM_CUDA_MOE_GRAPH") != "0";

    /// <summary>
    /// Layers below this index keep their routed experts on the CPU (<c>--n-cpu-moe</c> semantics, #1187); 0 when every
    /// expert is device-resident. <see cref="MoeOffloadOptions.AllLayers"/> means every MoE layer.
    /// </summary>
    public int CpuMoeLayers { get; private set; }

    /// <summary>Routed experts the CPU leg has computed (one per expert per layer call), for telemetry and tests.</summary>
    public long CpuMoeExpertsComputed => _moeHost?.ExpertsComputed ?? 0;

    /// <summary>True when the token-embedding table stayed in the mmap and the forward gathers its rows on the host (#1183).</summary>
    public bool TokenEmbeddingsOnHost => _weights.TokenEmbedHost != 0;

    /// <summary>Experts of CPU-expert layers streamed to the GPU for multi-token calls so far (#1202).</summary>
    public long CpuMoeExpertsStreamed => _moeHost?.Stream?.ExpertsStreamed ?? 0;

    /// <summary>Host wall time spent in the CPU leg, microseconds.</summary>
    public long CpuMoeMicroseconds => _moeHost?.ComputeMicroseconds ?? 0;

    // F32 gemma4 dual-FFN scratch: dense-branch result, MoE-branch result, and the
    // custom-router input (rms(attn_out)·RouterScale·1/√H). Sized [seqLen × hidden].
    private nint _gemma4DenseF32;
    private nint _gemma4MoeF32;
    private nint _gemma4RouterInF32;
    private int _gemma4ScratchCapacityElems;

    // Scratch for the per-projection activation Q8_0 round-trip (matches the CPU
    // oracle's on-the-fly activation quantization). Sized to the largest projection
    // input the gemma4 forward feeds (hidden or the attn-output width).
    private nint _gemma4ActScratchF32;

    // ── Gemma-4 dense-PLE (E2B/E4B), issue #734 ──
    // Host-built per-layer inputs, layer-major [numLayers, seqLen, pleDim] F32, re-uploaded every forward.
    private nint _gemma4PleDevice;
    private long _gemma4PleCapacityBytes;
    // Cacheless shared-KV donor stash: slot 0 = sliding donor, slot 1 = full-attention donor (F32 K / V).
    private readonly nint[] _gemma4StashK = new nint[2];
    private readonly nint[] _gemma4StashV = new nint[2];
    private long _gemma4StashCapacityBytes;
    // KV-cache round-trip scratch for the cached dense-Gemma-4 forward: F16 staging of the new rows (write) and F32
    // expansion of the cached rows (read) - the F32 attention kernel consumes F32 K/V.
    private nint _gemma4KvTmpK16, _gemma4KvTmpV16, _gemma4KvReadK, _gemma4KvReadV;
    private long _gemma4KvTmpCapacityBytes, _gemma4KvReadCapacityBytes;
    private int _gemma4ActScratchElems;

    // #251: grow-only pool of pinned ("page-locked") host buffers for ForwardBatch's
    // per-request async D2H logits copy, one per batch lane, each sized for vocabSize
    // floats. See EnsureBatchPinnedHostBuffers / ForwardInternal's deferredHostDest param.
    private nint[]? _batchPinnedHostBuffers;
    private int _batchPinnedHostVocabSize;

    // ── per-category profiling state (only allocated when ProfilingEnabled is set) ──
    internal const int ProfileCategoryCount = 12;
    private nint[]? _profEvents;        // event pool, allocated lazily
    private byte[]? _profEventCategory; // category id of the interval ENDING at event[i] (i>0)
    private int _profEventCursor;
    private readonly float[] _categoryMsLast = new float[ProfileCategoryCount];

    /// <summary>Buckets used by per-category profiling. Order matches <see cref="LastCategoryMs"/> indices.</summary>
    internal enum ProfileCategory : byte
    {
        Embed = 0,
        QkvProj = 1,
        RopeAndExtras = 2,   // bias adds + QK norms + RoPE
        KvUpdate = 3,
        Attention = 4,
        OProj = 5,
        Norm = 6,            // initial rmsnorm + every fused-add-rmsnorm + final rmsnorm
        MlpUp = 7,           // gate + up projections
        Swiglu = 8,
        MlpDown = 9,
        LmHead = 10,
        Convert = 11,        // FP16 logits → FP32 + final residual add for the last layer
    }

    private CudaTransformerModel(
        ModelConfig config, CudaWeights weights, CudaForwardState state,
        CudaStream stream, CudaCublasHandle cublas, CudaContext context,
        CudaKernels kernels, GgufFile? gguf, TransformerWeights? cpuWeights, int deviceId,
        float ropeTheta, int ropeDim, int ropeType, string? vramWarning)
    {
        Config = config;
        _weights = weights;
        _state = state;
        _stream = stream;
        _cublas = cublas;
        _context = context;
        _kernels = kernels;
        _gguf = gguf;
        _deviceId = deviceId;
        _ropeTheta = ropeTheta;
        _ropeDim = ropeDim;
        _ropeYarnInvFreq = weights.RopeYarnInvFreqDevice;
        _ropeYarnMscale = weights.RopeYarnMscale;
        VramWarning = vramWarning;
        _ropeType = ropeType;

        // ── Gemma-4 per-attention-type rope (global layers: partial NeoX) ──
        _isGemma4 = weights.Gemma4Layers is not null;
        if (_isGemma4 && config.GlobalRoPEConfig is RoPEConfig gcfg)
        {
            int baseDim = gcfg.DimensionCount > 0
                ? gcfg.DimensionCount
                : (config.GlobalHeadDim ?? config.HeadDim);
            float prf = config.PartialRotaryFactor ?? 1.0f;
            int rotated = (int)MathF.Floor(prf * baseDim);
            rotated &= ~1;                       // round down to even (RoPE rotates pairs)
            if (rotated < 2) rotated = 2;
            rotated = Math.Min(rotated, config.GlobalHeadDim ?? config.HeadDim);
            _gemma4GlobalRotatedPairs = rotated / 2;
            _gemma4GlobalRopeTheta = gcfg.Theta;

            // Proportional rope (rope_freqs.weight, E2B/E4B): factors {1.0 x n, huge x rest} = rotate only the
            // leading n pairs over the FULL head dim (validated; see Gemma4PerLayerInputs).
            if (config.IsGemma4DensePle && cpuWeights?.RopeFreqFactors is { } rff && config.GlobalHeadDim is int ghd)
            {
                if (rff.Length != ghd / 2)
                    throw new NotSupportedException(
                        $"rope_freqs.weight length {rff.Length} != global head dim / 2 ({ghd / 2}).");
                _gemma4GlobalRotatedPairs =
                    DotLLM.Models.Architectures.Gemma4PerLayerInputs.ResolveProportionalRopePairs(rff, ghd);
            }
        }
        _gemma4FinalSoftcap = config.FinalLogitSoftcap ?? 0f;

        _g3Attention = new CudaG3Attention(kernels);
        _flashAttention = new CudaFlashAttention(kernels);
        _denseDecodeV2 = new CudaDenseDecodeV2(kernels, config.NumAttentionHeads, config.NumKvHeads, config.HeadDim);
        _useHighPrecisionForward = ShouldUseHighPrecisionForward(weights, config);
        // The gemma4 forward runs the F32 path and uses the host LM head (the tied
        // vocab x hidden table is too large to expand to F32 device scratch), so it
        // also needs the CPU weights retained.
        _isGemmaFamily = UsesF32DenseForward(config);
        _isMuse = config.MuseGlimmer is not null;
        if (_isMuse)
        {
            _museLogitScale = config.MuseGlimmer!.LogitScale;
            _museFinalSoftcap = config.FinalLogitSoftcap ?? 0f;
            if (!kernels.HasMuseGlimmerKernels || !kernels.HasGemma4Kernels)
                throw new InvalidOperationException(
                    "Muse Glimmer on CUDA needs muse_glimmer.ptx and gemma4_f32.ptx (native/build.{sh,ps1} regenerates them); the PTX directory has a stale build.");
        }
        if (_useHighPrecisionForward || _isGemma4 || _isGemmaFamily)
        {
            _cpuWeights = cpuWeights;
            if (_isGemmaFamily)
            {
                UploadGemmaNorms(cpuWeights!);
                UploadGemma3GlobalRope(config);
            }
        }
        else
        {
            _cpuWeights = null;
            cpuWeights?.Dispose();
        }

        // Default-on graph capture when capable. Re-bench on RTX 3060
        // (post pre-Q8_1 + MMVQ-large default-ON) shows graph never regresses
        // across SmolLM-135M / Qwen3-4B / Qwen3-8B. Env-var override:
        // DOTLLM_DISABLE_GRAPH_CAPTURE=1.
        // The runtime path-selection in Forward() additionally gates on
        // single-token decode, no profiling, and a graph-capable kvCache,
        // so prefill / speculative-verify / pure-quant configs naturally
        // fall through to eager. Here we only suppress the default-on
        // when the underlying kv-write fusion kernel isn't loaded.
        if (DisableGraphCapture)
        {
            UseGraphCapture = false;
        }
        else if (!kernels.HasKvWriteKernel)
        {
            UseGraphCapture = false;
            Console.Error.WriteLine(
                "[dotLLM.Cuda] Graph-capture default disabled: kv-write fusion kernel " +
                "not available — falling back to eager decode.");
        }
        else
        {
            UseGraphCapture = true;
        }

        NativeMaxSequenceLength = config.MaxSequenceLength;
        _state.CapacityCap = config.MaxSequenceLength;
        // #1834: baseline taken now, with the weights resident and nothing context-sized allocated yet.
        _spillMonitor = new GpuSpillMonitor(() => $"forward scratch {_state.SequenceBytes >> 20} MiB");
    }

    /// <summary>
    /// Loads a transformer model onto the GPU from an opened GGUF file.
    /// </summary>
    /// <param name="gguf">Opened GGUF file (must remain alive for model lifetime).</param>
    /// <param name="config">Model configuration extracted from GGUF metadata.</param>
    /// <param name="deviceId">GPU device ordinal (0-based).</param>
    /// <param name="ptxDir">Directory containing compiled PTX files. If null, auto-detects from assembly location.</param>
    /// <param name="moeOffload">
    /// Routed-expert placement (<c>--cpu-moe</c> / <c>--n-cpu-moe</c> / <c>--moe-offload</c>, #1187); null = defaults plus the
    /// <c>DOTLLM_MOE_*</c> environment variables. In <c>auto</c> mode, an MoE model whose experts do not fit keeps the
    /// experts of its first layers on the CPU.
    /// </param>
    public static CudaTransformerModel LoadFromGguf(GgufFile gguf, ModelConfig config,
                                                       int deviceId = 0, string? ptxDir = null,
                                                       MoeOffloadOptions? moeOffload = null)
    {
        // Dense Gemma-4 (E2B/E4B) is CPU-only: fail before any weight load / device work (#730).
        // Load CPU weights (mmap references only, no heavy allocation)
        // GPU-only path: skip the F32 host dequant of the per-expert MoE 3D
        // tensors. Saves ~2.2 GB host RAM per V2-Lite Q4_K_M MoE layer
        // (the GPU loader takes the raw view; the CPU MoeSwiGluMlp oracle
        // is never called on a CudaTransformerModel anyway).
        var cpuWeights = TransformerWeights.LoadFromGguf(gguf, config, skipF32MoeDequant: true,
            allowMuseGlimmerCpu: config.Architecture == Architecture.MuseGlimmer);   // #2411: this host runs it (the flag name predates the GPU ports)

        // VRAM estimate uses GGUF quant info — cheaper than walking cpuWeights.
        long estimatedWeightBytes = 0;
        foreach (var t in gguf.TensorsByName.Values)
        {
            int innerDim = t.Shape[0];
            long outerDim = (long)t.Shape.ElementCount / innerDim;
            estimatedWeightBytes += Cpu.Kernels.Dequantize.RowByteSize(innerDim, t.QuantizationType) * outerDim;
        }

        // A table the forward gathers on the host takes no VRAM (#1183).
        if (UsesHostTokenEmbed(config, cpuWeights) && gguf.TensorsByName.TryGetValue("token_embd.weight", out var embd))
            estimatedWeightBytes -= embd.Shape.ElementCount * sizeof(float);

        CpuMoePlacementInput? placement = config.Moe is null || config.Gemma4DualFfn ? null
            : new CpuMoePlacementInput(MoeOffloadOptions.WithEnvironmentFallback(moeOffload),
                RoutedExpertBytes(gguf, config, out bool biased), !biased);
        return LoadFromCpuWeights(cpuWeights, config, gguf, deviceId, ptxDir, estimatedWeightBytes, placement);
    }

    /// <summary>
    /// The refusal for model weights that do not fit (#1848), or <see langword="null"/> when they fit: <paramref name="weightBytes"/>
    /// plus <paramref name="reserveBytes"/> must be free. No reading (<paramref name="freeBytes"/> null) is not a refusal here: the
    /// upload's own allocations then report the failure.
    /// </summary>
    /// <param name="weightBytes">Estimated device bytes of the weights.</param>
    /// <param name="freeBytes">Free device bytes, or null when unknown.</param>
    /// <param name="reserveBytes">Bytes kept free.</param>
    /// <returns>The message, or null.</returns>
    internal static string? DescribeWeightsRefusal(long weightBytes, long? freeBytes, long reserveBytes)
        => freeBytes is long free && !DeviceMemoryBudget.Fits(free, weightBytes, reserveBytes)
            ? DeviceMemoryBudget.DescribeRefusal($"model weights (~{weightBytes >> 20} MiB)", weightBytes, free, reserveBytes,
                WeightsRemedies)
            : null;

    /// <summary>Remedies for weights that do not fit (#1848). Automatic partial offload is #1851.</summary>
    internal const string WeightsRemedies =
        "Put only part of the model on the GPU with --gpu-layers N (the rest runs on the CPU), use a smaller quantization, " +
        "let --device auto choose another device, or free GPU memory";

    // GPU leg for multi-token calls of CPU-expert layers (#1202); DOTLLM_CUDA_MOE_STREAM=0 keeps them on the CPU.
    internal static bool StreamCpuExperts { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_CUDA_MOE_STREAM") != "0";

    /// <summary>
    /// CPU leg threads when <c>--moe-cpu-threads</c> is not given: physical cores - 1 from the detected topology (the forward
    /// thread joins the workers). <see cref="MoeOffloadOptions.DefaultCpuThreads"/> halves the logical count, which assumes
    /// SMT on every core and gave 7 threads on a 16-core Core Ultra 7 155H (no SMT); 12-15 decode 20-40 % faster there (#1202).
    /// </summary>
    internal static int DefaultCpuLegThreads()
    {
        try
        {
            var cores = new HashSet<int>();
            foreach (var p in DotLLM.Cpu.Threading.NumaTopology.Detect().Processors) cores.Add(p.PhysicalCoreId);
            if (cores.Count > 1) return cores.Count - 1;
        }
        catch (Exception)
        {
            // Unknown topology: keep the logical-count heuristic.
        }
        return MoeOffloadOptions.DefaultCpuThreads();
    }

    /// <summary>What the loader needs to place routed experts on the CPU (#1187).</summary>
    /// <param name="Options">Resolved offload options.</param>
    /// <param name="RoutedBytesPerLayer">Device bytes of each layer's routed expert banks (0 for a dense layer).</param>
    /// <param name="AutoEligible">False when the CPU leg cannot run this model's experts, so <c>auto</c> never picks it.</param>
    private sealed record CpuMoePlacementInput(MoeOffloadOptions Options, long[] RoutedBytesPerLayer, bool AutoEligible);

    /// <summary>Bytes of each layer's <c>ffn_{gate,up,down}_exps</c> banks; <paramref name="biased"/> reports per-expert biases.</summary>
    private static long[] RoutedExpertBytes(GgufFile gguf, ModelConfig config, out bool biased)
    {
        var bytes = new long[config.NumLayers];
        biased = false;
        string[] projections = ["gate", "up", "down"];
        for (int l = 0; l < config.NumLayers; l++)
        {
            foreach (string p in projections)
            {
                if (gguf.TensorsByName.TryGetValue($"blk.{l}.ffn_{p}_exps.weight", out var t))
                    bytes[l] += Cpu.Kernels.Dequantize.RowByteSize(t.Shape[0], t.QuantizationType) * ((long)t.Shape.ElementCount / t.Shape[0]);
                biased |= gguf.TensorsByName.ContainsKey($"blk.{l}.ffn_{p}_exps.bias");
            }
        }
        return bytes;
    }

    /// <summary>
    /// The <c>--n-cpu-moe</c> value to load with (#1187): the explicit <c>--cpu-moe</c> / <c>--n-cpu-moe</c>, every layer for
    /// <c>--moe-offload on</c>, 0 for <c>off</c>, and in <c>auto</c> the fewest leading layers whose routed experts, kept on
    /// the CPU, bring the device-resident weights plus <paramref name="reserveBytes"/> under <paramref name="freeBytes"/>.
    /// </summary>
    /// <param name="options">Resolved offload options.</param>
    /// <param name="routedBytesPerLayer">Device bytes of each layer's routed banks.</param>
    /// <param name="autoEligible">Whether <c>auto</c> may place experts on the CPU at all.</param>
    /// <param name="weightBytes">Device bytes of the whole model with every expert resident.</param>
    /// <param name="freeBytes">Free device memory before the upload.</param>
    /// <param name="reserveBytes">Device memory to leave for the KV cache, forward state and scratch.</param>
    /// <returns>Layers whose index is below the result keep their experts on the CPU.</returns>
    internal static int PlanCpuMoeLayers(MoeOffloadOptions options, ReadOnlySpan<long> routedBytesPerLayer, bool autoEligible,
        long weightBytes, long freeBytes, long reserveBytes)
    {
        if (options.CpuMoeLayers > 0) return options.CpuMoeLayers;
        if (options.Mode == MoeOffloadMode.On) return MoeOffloadOptions.AllLayers;
        if (options.Mode == MoeOffloadMode.Off || !autoEligible || weightBytes <= 0 || freeBytes <= 0) return 0;
        long over = weightBytes + reserveBytes - freeBytes;
        if (over <= 0) return 0;
        long freed = 0;
        for (int l = 0; l < routedBytesPerLayer.Length; l++)
        {
            freed += routedBytesPerLayer[l];
            if (routedBytesPerLayer[l] > 0 && freed >= over) return l + 1;
        }
        return MoeOffloadOptions.AllLayers;
    }

    /// <summary>
    /// Loads a transformer model onto the GPU from an opened HuggingFace-convention
    /// safetensors source (single-file or multi-shard). Same arch coverage as
    /// <see cref="LoadFromGguf"/> for the Transformer family; MLA/Mamba3 not yet
    /// ported to CUDA and will throw at forward time if attempted.
    /// </summary>
    /// <param name="file">Opened safetensors source; caller retains ownership.</param>
    /// <param name="config">Model configuration parsed from <c>config.json</c>.</param>
    /// <param name="deviceId">GPU device ordinal (0-based).</param>
    /// <param name="ptxDir">Directory containing compiled PTX files. Null auto-detects.</param>
    public static CudaTransformerModel LoadFromSafetensors(ISafetensorsTensorSource file,
                                                              ModelConfig config,
                                                              int deviceId = 0, string? ptxDir = null)
        => LoadFromSafetensors(file, config, deviceId, ptxDir, i2sCache: null);

    /// <summary>
    /// Safetensors CUDA load with an optional BitNet I2_S weight cache. The cache is consumed by
    /// the shared CPU weight-production path (<see cref="TransformerWeightsSafetensorsLoader"/>)
    /// before the resulting ternary-packed tensors are uploaded to the GPU, so repeated BitNet
    /// loads skip the online bf16→I2_S quantization on CUDA just as on CPU.
    /// </summary>
    internal static CudaTransformerModel LoadFromSafetensors(ISafetensorsTensorSource file,
                                                              ModelConfig config,
                                                              int deviceId, string? ptxDir,
                                                              BitNetI2SCacheContext? i2sCache)
    {
        ArgumentNullException.ThrowIfNull(file);
        ArgumentNullException.ThrowIfNull(config);

        // Safetensors path produces a TransformerWeights that owns bf16→F32 upcast
        // allocations; do NOT call RepackWeights (R4 interleaving is a CPU-SIMD
        // concern, not a GPU one) — CudaWeights.LoadFromGguf reads the raw tensor
        // pointers and uploads them. The misleading method name stays for now; the
        // underlying flow is source-agnostic.
        var cpuWeights = TransformerWeightsSafetensorsLoader.Load(file, config, i2sCache);

        // VRAM estimate: skip for the safetensors path for now — TransformerWeights
        // doesn't expose per-tensor byte sizes cheaply, and the CPU pre-load above
        // already either succeeded in RAM or failed with an explicit error. Follow-up:
        // add a TransformerWeights.EstimatedDeviceBytes helper.
        return LoadFromCpuWeights(cpuWeights, config, gguf: null, deviceId, ptxDir,
                                  estimatedWeightBytes: 0);
    }

    /// <summary>
    /// Test-only factory that wires a CUDA model around an already-built CPU
    /// <see cref="TransformerWeights"/>. Mirrors
    /// <see cref="TransformerModel.BuildFromPrebuiltWeights(TransformerWeights, ModelConfig, ThreadingConfig?)"/>
    /// so synthetic fixtures can pin CPU-vs-CUDA parity without a GGUF / safetensors
    /// file. Caller retains ownership of every host pointer carried by
    /// <paramref name="cpuWeights"/>; <see cref="Dispose"/> only releases the device
    /// allocations created by the loader.
    /// </summary>
    /// <param name="cpuWeights">Already-built weight bundle (host F32 pointers OK).</param>
    /// <param name="config">Matching model configuration.</param>
    /// <param name="deviceId">GPU device ordinal (0-based).</param>
    /// <param name="ptxDir">Directory containing compiled PTX files. Null auto-detects.</param>
    internal static CudaTransformerModel BuildFromPrebuiltWeights(
        TransformerWeights cpuWeights, ModelConfig config,
        int deviceId = 0, string? ptxDir = null)
    {
        ArgumentNullException.ThrowIfNull(cpuWeights);
        ArgumentNullException.ThrowIfNull(config);
        // Skip the VRAM-estimate path — synthetic fixtures are tiny and we
        // don't have a GGUF tensor manifest to walk; passing 0 disables the
        // warning emission inside LoadFromCpuWeights.
        return LoadFromCpuWeights(cpuWeights, config, gguf: null, deviceId, ptxDir,
                                  estimatedWeightBytes: 0);
    }

    /// <summary>
    /// Shared CUDA init + upload used by both the GGUF and safetensors entrypoints.
    /// Creates the CUDA context/stream/cuBLAS, loads the PTX module, emits the VRAM
    /// warning if the estimate exceeds free device memory, and uploads the already-
    /// loaded <see cref="TransformerWeights"/> to the GPU.
    /// </summary>
    private static CudaTransformerModel LoadFromCpuWeights(
        TransformerWeights cpuWeights, ModelConfig config, GgufFile? gguf,
        int deviceId, string? ptxDir, long estimatedWeightBytes, CpuMoePlacementInput? placement = null)
    {
        RejectUnsupportedArchitecture(config);

        // #484: validate the PTX deployment BEFORE any CUDA resource exists. A bad or
        // incomplete ptxDir is by far the most common way this factory throws, and doing the
        // check up front means it can no longer orphan a context/stream/cuBLAS handle,
        // whatever the unwind path does (see CudaKernels.ResolveAndValidatePtxDirectory).
        ptxDir = CudaKernels.ResolveAndValidatePtxDirectory(ptxDir);

        // #383: context creation cannot leak on its own throw (nothing allocated yet), so it
        // stays outside the try/catch — everything created from here on (stream/cublas/kernels/
        // weights/state) is disposed on any failure before rethrowing.
        var context = CudaContext.Create(deviceId);
        CudaMemTrace.Mark("context");
        CudaStream? stream = null;
        CudaCublasHandle? cublas = null;
        CudaKernels? kernels = null;
        CudaWeights? weights = null;
        CudaForwardState? state = null;
        CudaMoeHostExperts? moeHost = null;
        try
        {
        stream = CudaStream.Create();
        cublas = CudaCublasHandle.Create();
        cublas.SetStream(stream);
        CudaMemTrace.Mark("stream + cuBLAS");

        kernels = new CudaKernels(ptxDir);
        CudaMemTrace.Mark("kernels");

        // Routed experts on the CPU (#1187): explicit --cpu-moe / --n-cpu-moe, or auto when the experts do not fit.
        int cpuMoeLayers = 0;
        if (placement is not null)
        {
            CudaDriverApi.cuMemGetInfo_v2(out nuint freeNow, out _).ThrowOnError();
            // Leave the reserve plus an F16 KV cache for the served context (default 4096 tokens) to the forward.
            int ctx = Math.Min(placement.Options.ContextTokens ?? 4096, config.MaxSequenceLength);
            long kvBytes = (long)ctx * config.NumLayers * 2 * config.NumKvHeads * config.HeadDim * sizeof(ushort);
            long reserve = (placement.Options.ReserveMib ?? 512) * 1048576L + kvBytes;
            cpuMoeLayers = PlanCpuMoeLayers(placement.Options, placement.RoutedBytesPerLayer, placement.AutoEligible,
                estimatedWeightBytes, (long)freeNow, reserve);

            // Once some experts live on the CPU, also leave room for the GPU leg's expert ring (#1202), which the first
            // multi-token call allocates. A model that fits whole is not pushed onto the CPU for it.
            if (cpuMoeLayers > 0 && StreamCpuExperts && config.Moe is { NumExperts: > 0 } moeCfg)
            {
                long ring = CudaMoeExpertStream.RingBytes(placement.RoutedBytesPerLayer.Max() / moeCfg.NumExperts);
                cpuMoeLayers = PlanCpuMoeLayers(placement.Options, placement.RoutedBytesPerLayer, placement.AutoEligible,
                    estimatedWeightBytes, (long)freeNow, reserve + ring + CudaMoeExpertStream.RingMarginBytes);
            }
            if (cpuMoeLayers > 0)
            {
                long kept = 0;
                int n = 0;
                for (int l = 0; l < placement.RoutedBytesPerLayer.Length; l++)
                {
                    if (l < cpuMoeLayers && placement.RoutedBytesPerLayer[l] > 0)
                    {
                        kept += placement.RoutedBytesPerLayer[l];
                        n++;
                    }
                }
                estimatedWeightBytes -= kept;
                int threads = placement.Options.CpuThreads ?? DefaultCpuLegThreads();
                string nArg = cpuMoeLayers == MoeOffloadOptions.AllLayers ? "all" : cpuMoeLayers.ToString();
                (placement.Options.Log ?? Console.Error.WriteLine)(
                    $"MoE experts on CPU: {n} layer(s) (--n-cpu-moe {nArg}), {kept / 1048576} MiB read from the mmap'd GGUF, "
                    + $"{threads} CPU thread(s); {estimatedWeightBytes / 1048576} MiB device weights.");
                moeHost = new CudaMoeHostExperts(threads, packedLegacyExperts: config.Architecture == Architecture.Flint);
            }
        }

        // #1848: weights that do not fit in free VRAM are refused before the upload (this try's catch releases the context), not
        // warned about and spilled into shared system memory by WDDM, where every token streams them across PCIe. An explicit
        // --device gpu surfaces the message; --device auto moves on to the next device.
        string? vramWarning = null;
        if (estimatedWeightBytes > 0
            && DescribeWeightsRefusal(estimatedWeightBytes, CudaAdmission.QueryFreeBytes(), CudaAdmission.ReserveBytes) is { } weightsRefusal)
            throw new DeviceMemoryAdmissionException(weightsRefusal);

        // ── Direct-to-device weight streaming ──
        // On the quantized/BitNet path the CPU weights are disposed immediately after
        // upload (see the ctor), so we can free each owned host scratch buffer (bf16→F32
        // upcasts, I2_S packed) as soon as its synchronous H2D copy completes, instead of
        // holding the whole host TransformerWeights resident through the entire upload.
        // That roughly halves the transient CPU-RAM peak (host copy + device copy no longer
        // coexist for the full model). We MUST disable it whenever the host weights will be
        // retained for a CPU-side forward — the high-precision I-quant path and Gemma-4's
        // host LM head both read those host buffers later. WillRetainHostWeights is a
        // conservative superset of the ctor's retain decision (it ignores the
        // EnableHighPrecisionIQuants env gate), so we never stream-free a buffer the forward
        // might read.
        int streamedFreeCount = 0;
        Action<nint>? onHostTensorUploaded = null;
        if (!WillRetainHostWeights(cpuWeights, config))
        {
            onHostTensorUploaded = ptr =>
            {
                if (cpuWeights.TryReleaseOwnedHostAllocation(ptr))
                    streamedFreeCount++;
            };
        }

        weights = CudaWeights.LoadFromGguf(cpuWeights, config, kernels, stream.Handle,
            onHostTensorUploaded: onHostTensorUploaded,
            hostMoeLayer: cpuMoeLayers > 0 ? layer => layer < cpuMoeLayers : null,
            hostTokenEmbed: UsesHostTokenEmbed(config, cpuWeights));
        if (moeHost is not null && StreamCpuExperts)
        {
            // GPU leg for multi-token calls (#1202): page-lock the mapped experts of the CPU layers in place.
            var hostLayers = new List<DotLLM.Models.Architectures.MoeLayerWeights>();
            foreach (var ml in weights.MoeLayers ?? [])
                if (ml?.HostExperts is { } h) hostLayers.Add(h);
            moeHost.Stream = CudaMoeExpertStream.TryCreate(hostLayers, placement!.Options.Log ?? Console.Error.WriteLine);
        }
        LastLoadStreamedHostFreeCount = streamedFreeCount;
        CudaMemTrace.Mark("weights");

        // Gemma-4 full-attention (global) layers may use a distinct head dim and
        // KV-head count (GlobalHeadDim / NumGlobalKvHeads). Size the Q/K/V scratch
        // for the LARGER of the sliding and global layer types so a single
        // allocation covers both; per-layer dispatch uses the layer's own dims.
        int stateHeadDim = Math.Max(config.HeadDim, config.GlobalHeadDim ?? config.HeadDim);
        int stateKvHeads = Math.Max(config.NumKvHeads, config.NumGlobalKvHeads ?? config.NumKvHeads);

        // BitNet's residual stream exceeds FP16 range in deep layers, so it carries the
        // residual in FP32 (overflow→NaN otherwise).
        // Muse Glimmer: F16 residual by default (CLAUDE.md precision rule 1); DOTLLM_CUDA_MUSE_F32_RESIDUAL=1 is a diagnostic arm that carries it in F32 (#2411).
        bool useFp32Residual = FullHostUsesFp32Residual(config);

        // G1: default the FP16-accumulate prefill GEMM on for GeForce Ampere with quantized weights —
        // validated quality-safe (decode-mode perplexity ±0.000%, prefill −0.079% on Llama-3.2-1B Q8_0)
        // and ~1.06–1.22× faster whole-prefill there. Off elsewhere: datacenter Ampere doesn't throttle
        // FP32 accumulate (no win), and 16F decode-GEMV for non-quant weights is unvalidated (quant
        // decode is integer, so 16F never touches it). DOTLLM_CUDA_GEMM_16F overrides ("1"/"0").
        // BitNet excluded: its prefill dequantizes I2_S → F16 and routes through CudaGemm.LinearF16,
        // but its activations/residual exceed FP16 range (the model carries the residual in FP32 for
        // exactly this reason), so FP16-accumulate prefill GEMM is unvalidated and risks overflow.
        var device = CudaDevice.GetDevice(deviceId);
        bool geForceAmpere = device.ComputeCapabilityMajor == 8
            && device.Name.Contains("GeForce", StringComparison.OrdinalIgnoreCase);
        // Turing (sm_75 — Tesla T4 / RTX 20xx): the G3 cuBLAS tensor-core prefill-attention path is a
        // large prefill win here too — measured ~3.15× (2072→6535 prefill tok/s) on a Tesla T4 with
        // Llama-3.2-1B Q4_K_M @ 601-token prompt (#362). G1 (FP16-accumulate GEMM) showed NO T4 benefit
        // and G-flash emits Ampere-only mma.sync, so ONLY G3 is extended to Turing (G1/G-flash unchanged).
        bool turing = device.ComputeCapabilityMajor == 7 && device.ComputeCapabilityMinor >= 5;
        bool quantizedWeights = weights.Layers.Length > 0
            && weights.Layers[0].QQuantType is not (QuantizationType.F32 or QuantizationType.F16);
        CudaGemm.ConfigureDefault(cublas.Handle,
            geForceAmpere && quantizedWeights && config.Architecture != Architecture.BitNet);

        // G3: default the tensor-core prefill-attention path on for GeForce Ampere — the
        // parts whose FP32-accumulate CUDA-core attention is throttled to ~half rate.
        // Independent of weight quantization (attention runs on FP16 Q/K/V regardless).
        // DOTLLM_CUDA_G3_ATTN overrides ("1"/"0"). Gating to a pure square-causal global
        // prefill happens per-call in CudaG3Attention.CanUse.
        CudaG3Attention.ConfigureDefault(geForceAmpere || turing);

        // G-flash: default the hand-fused mma.sync long-context prefill kernel on for the
        // same GeForce Ampere parts (it emits Ampere-only mma.sync PTX). It is dispatched
        // ahead of G3 only for long-context prefill at the prototype head shape; shorter
        // sequences keep G3. DOTLLM_CUDA_FLASH_ATTN overrides ("1"/"0"); the crossover is
        // DOTLLM_CUDA_FLASH_ATTN_MINSEQ. Per-call gating in CudaFlashAttention.CanUse.
        CudaFlashAttention.ConfigureDefault(geForceAmpere);

        // The F32 activation shadows are read only by the Gemma and high-precision I-quant forwards (#1211); the
        // conditions mirror the constructor's choice of forward.
        bool f32Activations = ShouldUseHighPrecisionForward(weights, config) || weights.Gemma4Layers is not null
            || UsesF32DenseForward(config);
        state = new CudaForwardState(
            config.HiddenSize, config.NumAttentionHeads, stateKvHeads,
            stateHeadDim, config.IntermediateSize, config.VocabSize, useFp32Residual, f32Activations);
        CudaMemTrace.Mark("forward state");

        int ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
        if (ropeDim == 0) ropeDim = config.HeadDim;
        float ropeTheta = config.RoPEConfig?.Theta ?? 10000.0f;
        // Translate the public RoPEType enum (Norm=0, NeoX=2) to the CUDA
        // kernel's encoding (Norm=0, NeoX=1). Direct cast was a long-standing
        // bug — passing NeoX=2 fell into the kernel's "anything but 1 → GPT-J
        // interleaved" branch, silently mis-rotating every Qwen/Phi forward.
        int ropeType = CudaKernels.ToCudaRopeType(config.RoPEConfig?.Type ?? RoPEType.Norm);

        var model = new CudaTransformerModel(config, weights, state, stream, cublas, context,
            kernels, gguf, cpuWeights, deviceId, ropeTheta, ropeDim, ropeType, vramWarning);
        model._moeHost = moeHost;
        model.CpuMoeLayers = cpuMoeLayers;
        // Page-locked on purpose: WDDM reports the locked expert span as shared GPU usage, which is not a spill (#2184 review S8).
        model._spillMonitor.ExcludeExpectedSharedBytes(moeHost?.Stream?.RegisteredBytes ?? 0);
        return model;
        }
        catch
        {
            moeHost?.Dispose();
            state?.Dispose();
            weights?.Dispose();
            kernels?.Dispose();
            cublas?.Dispose();
            stream?.Dispose();
            // CudaContext.Create (above) makes the context current on THIS thread, and this
            // catch runs synchronously on the same thread — no MakeCurrent() call is needed
            // here (matches #368's convention: only cross-thread entry points need an explicit
            // rebind before touching CUDA state).
            context.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => Forward(tokenIds, positions, deviceId, kvCache: null);

    /// <summary>
    /// Records an event on the stream tagged with the given category. The interval
    /// (previous event → this event) is attributed to <paramref name="cat"/> when
    /// per-category timings are aggregated after stream sync. No-op when profiling
    /// is disabled — kept tight enough for the JIT to drop it from the hot path.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void MarkProfile(ProfileCategory cat)
    {
        if (!ProfilingEnabled) return;
        EnsureProfileCapacity(_profEventCursor + 1);
        CudaDriverApi.cuEventRecord(_profEvents![_profEventCursor], _stream.Handle).ThrowOnError();
        _profEventCategory![_profEventCursor] = (byte)cat;
        _profEventCursor++;
    }

    private void EnsureProfileCapacity(int needed)
    {
        if (_profEvents != null && _profEvents.Length >= needed) return;

        int newCap = Math.Max(needed, _profEvents?.Length * 2 ?? 512);
        var newEvents = new nint[newCap];
        var newCats = new byte[newCap];
        int oldLen = _profEvents?.Length ?? 0;
        if (_profEvents != null) Array.Copy(_profEvents, newEvents, oldLen);
        if (_profEventCategory != null) Array.Copy(_profEventCategory, newCats, oldLen);
        for (int i = oldLen; i < newCap; i++)
            CudaDriverApi.cuEventCreate(out newEvents[i], CudaDriverApi.CU_EVENT_DEFAULT).ThrowOnError();
        _profEvents = newEvents;
        _profEventCategory = newCats;
    }

    /// <summary>
    /// Lazy-allocate the per-model MLA state (RoPE cos/sin tables sized for the
    /// configured max sequence length, FP16 scratch, F16 KV cache). Reset the KV
    /// cache when <paramref name="positions"/>[0] == 0 (fresh sequence).
    /// </summary>
    private void EnsureMlaState(ReadOnlySpan<int> positions)
    {
        var mla = Config.MlaConfig
            ?? throw new InvalidOperationException("EnsureMlaState called without MlaConfig.");

        int maxSeq = Config.MaxSequenceLength > 0 ? Config.MaxSequenceLength : 4096;

        // RoPE tables: F32 cos/sin, [maxSeq, qkRope/2] each.
        if (_mlaRopeCosF32 == 0 || _mlaRopeMaxSeqLen < maxSeq)
        {
            if (_mlaRopeCosF32 != 0) CudaDriverApi.cuMemFree_v2(_mlaRopeCosF32);
            if (_mlaRopeSinF32 != 0) CudaDriverApi.cuMemFree_v2(_mlaRopeSinF32);

            int half = mla.QkRopeHeadDim / 2;
            long elems = (long)maxSeq * half;
            long bytes = elems * sizeof(float);
            CudaDriverApi.cuMemAlloc_v2(out _mlaRopeCosF32, (nuint)bytes).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out _mlaRopeSinF32, (nuint)bytes).ThrowOnError();

            var cosArr = new float[elems];
            var sinArr = new float[elems];
            DotLLM.Cpu.Kernels.RoPE.PrecomputeFrequencyTable(maxSeq, mla.QkRopeHeadDim, mla.RopeTheta, cosArr, sinArr);
            unsafe
            {
                fixed (float* cp = cosArr) CudaDriverApi.cuMemcpyHtoD_v2(_mlaRopeCosF32, (nint)cp, (nuint)bytes).ThrowOnError();
                fixed (float* sp = sinArr) CudaDriverApi.cuMemcpyHtoD_v2(_mlaRopeSinF32, (nint)sp, (nuint)bytes).ThrowOnError();
            }
            _mlaRopeMaxSeqLen = maxSeq;
        }

        _mlaScratchF16 ??= new CudaMlaScratchF16();

        if (_mlaKvCache is null)
        {
            _mlaKvCache = new CudaMlaKvCache(
                numLayers: Config.NumLayers,
                maxSeqLen: maxSeq,
                numHeads: Config.NumAttentionHeads,
                qkNopeHeadDim: mla.QkNopeHeadDim,
                vHeadDim: mla.VHeadDim,
                qkRopeHeadDim: mla.QkRopeHeadDim,
                precision: MlaPrecision.F16);
        }

        // Fresh sequence — clear cached lengths so layer N's cache write goes to row 0.
        if (positions.Length > 0 && positions[0] == 0)
            _mlaKvCache.Reset();
    }

    /// <summary>
    /// Lazy-allocate F32 staging buffers for the F16↔F32 conversion at the
    /// MoE FFN boundary. Two buffers of [seqLen × hiddenSize] floats each;
    /// reused across layers and forward calls.
    /// </summary>
    private void EnsureMoeStaging(int seqLen, int hiddenSize)
    {
        int needed = seqLen * hiddenSize;
        if (_moeStagingCapacityElems >= needed) return;

        if (_moeStagingInF32 != 0) CudaDriverApi.cuMemFree_v2(_moeStagingInF32);
        if (_moeStagingOutF32 != 0) CudaDriverApi.cuMemFree_v2(_moeStagingOutF32);
        long bytes = (long)needed * sizeof(float);
        CudaDriverApi.cuMemAlloc_v2(out _moeStagingInF32, (nuint)bytes).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out _moeStagingOutF32, (nuint)bytes).ThrowOnError();
        _moeStagingCapacityElems = needed;
        _scratchGeneration++;
    }

    /// <summary>
    /// Lazily (re)allocates the gemma4 dual-FFN F32 scratch (dense result, MoE
    /// result, custom-router input), each sized <c>[seqLen × hidden]</c>. Also
    /// ensures the shared MoE staging input buffer (<see cref="_moeStagingInF32"/>)
    /// exists — the gemma4 MoE branch reuses it as the expert input.
    /// </summary>
    private void EnsureGemma4Staging(int seqLen, int hiddenSize)
    {
        EnsureMoeStaging(seqLen, hiddenSize);
        int needed = seqLen * hiddenSize;
        if (_gemma4ScratchCapacityElems >= needed) return;

        if (_gemma4DenseF32 != 0) CudaDriverApi.cuMemFree_v2(_gemma4DenseF32);
        if (_gemma4MoeF32 != 0) CudaDriverApi.cuMemFree_v2(_gemma4MoeF32);
        if (_gemma4RouterInF32 != 0) CudaDriverApi.cuMemFree_v2(_gemma4RouterInF32);
        long bytes = (long)needed * sizeof(float);
        CudaDriverApi.cuMemAlloc_v2(out _gemma4DenseF32, (nuint)bytes).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out _gemma4MoeF32, (nuint)bytes).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out _gemma4RouterInF32, (nuint)bytes).ThrowOnError();
        _gemma4ScratchCapacityElems = needed;
    }

    /// <summary>Shortest forward after which the spill counter is read (#1834); speculative verify rows stay cheap.</summary>
    private const int SpillCheckMinTokens = 64;

    /// <summary>
    /// After a forward whose logits are on the host (the stream is idle): #1848, a long cold prompt grows the quadratic G3 score
    /// scratch to GiBs, so it is not kept past the prefill; #1834, a prefill is where a spill would first show.
    /// </summary>
    /// <param name="tokens">The most tokens any sequence of the forward carried.</param>
    private void AfterMultiTokenForward(int tokens)
    {
        if (tokens <= 1) return;
        _g3Attention.ReleaseIfLarge();
        if (tokens >= SpillCheckMinTokens)
            _spillMonitor.Check($"{tokens}-token prefill; forward scratch {_state.SequenceBytes >> 20} MiB");
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache)
    {
        // A released adapter's factors are freed here too, so base-only traffic after an unload does not keep them (#2143). An adapter forward staged its
        // own adapter just before (StageAdapter), and a released adapter can never be the current one (its lease is gone), so this frees nothing in use.
        if (_loraReleased is { IsEmpty: false } && _currentAdapter is null) DrainReleasedLora();
        var r = ForwardInternal(tokenIds, positions, deviceId, kvCache,
            suppressGraphCapture: false, deferredHostDest: 0)
            ?? throw new DotLLM.Core.Diagnostics.ForwardAbortedException(_tapAbort);
        CudaMemTrace.Mark(tokenIds.Length > 1 ? "multi-token forward" : "decode forward");
        AfterMultiTokenForward(tokenIds.Length);
        return r;
    }

    /// <summary>
    /// Core forward body shared by the single-sequence <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>
    /// entrypoint and <see cref="ForwardBatch"/> (issue #251).
    /// </summary>
    /// <param name="tokenIds">Input token IDs for this step.</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <param name="kvCache">Optional KV-cache. When null, behaves identically to the uncached forward pass.</param>
    /// <param name="suppressGraphCapture">
    /// When <see langword="true"/>, always takes the eager per-layer body even when
    /// <see cref="UseGraphCapture"/> would otherwise engage. <see cref="ForwardBatch"/> sets this
    /// because CUDA-graph <em>capture</em> (first decode step for a given KV-cache) puts the whole
    /// stream into a capturing state — any other sequence's kernels enqueued on the same stream
    /// while a different sequence's graph is being recorded would be silently swept into that
    /// graph. Graph <em>replay</em> (`cuGraphLaunch`, all subsequent steps) is ordinary
    /// stream-ordered work and would be safe to interleave, but the capture path only knows "first
    /// time this KV-cache is seen", so the simplest correct rule is to disable capture for the
    /// whole batched call rather than special-case the first-vs-later step per request.
    /// </param>
    /// <param name="deferredHostDest">
    /// 0 (default): unchanged behaviour — synchronize the stream, allocate a fresh
    /// <see cref="UnmanagedTensor"/>, D2H-copy the logits into it, and return it.
    /// Non-zero: a pinned host pointer (<see cref="CudaDriverApi.cuMemHostAlloc"/>) sized for
    /// <c>vocabSize</c> floats. The logits are D2H-copied there via
    /// <see cref="CudaDriverApi.cuMemcpyDtoHAsync_v2"/> on this model's stream (genuinely
    /// non-blocking because the destination is pinned) and the method returns
    /// <see langword="null"/> without synchronizing — the caller (<see cref="ForwardBatch"/>)
    /// is responsible for synchronizing once after every sequence in the batch has been
    /// dispatched, then copying each pinned buffer into its own result tensor.
    /// </param>
    private ITensor? ForwardInternalCore(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, bool suppressGraphCapture, nint deferredHostDest)
    {
        var ts = _tapTs;   // the plan of a tapped forward (set by ForwardInternal); null: untapped, one local null check per site
        var tapAt = default(DotLLM.Core.Diagnostics.ForwardAbortInfo);
        bool isMla = _weights.MlaLayers is not null;
        bool isMoe = _weights.MoeLayers is not null;
        bool isBitNet = Config.Architecture == Architecture.BitNet;

        // #1892: the MLA attention block runs on its own _mlaKvCache and never reads `kvCache`, so an in-place TurboQuant cache
        // handed to an MLA model would be silently ignored (KV kept in F16). Refuse instead (MLA TurboQuant: #1899 / #1900).
        if (isMla && kvCache is CudaTurboQuantInPlaceKvCache)
            throw new NotSupportedException(
                "TurboQuant KV is not supported on CUDA MLA models: the MLA attention keeps its own cache (#1899, #1900). Use q8_0/q4_0 or f16 KV.");

        // Gemma-4 (DiffusionGemma AR) — dedicated F32 forward. AR only (no KV cache
        // on CUDA yet; the cacheless path covers single-shot / short-context decode).
        if (_isGemma4)
        {
            // The dense variant (E2B/E4B, #734) supports the FP16 CudaKvCache (per-layer strides); the MoE (26B)
            // forward remains cacheless.
            if (kvCache is not null && !(Config.IsGemma4DensePle && kvCache is CudaKvCache))
                throw new NotSupportedException(
                    "CUDA gemma4 forward is cacheless (autoregressive, no KV cache yet). "
                    + "Pass kvCache: null. KV-cache support is a follow-up"
                    + (Config.IsGemma4DensePle ? " (the dense E2B/E4B variant accepts a CudaKvCache only)." : "."));
            return ForwardGemma4(tokenIds, positions, deviceId, kvCache as CudaKvCache);
        }

        // Gemma 1 / CodeGemma / Gemma 2 — dedicated F32 forward with FP16 KV cache support.
        if (_isGemmaFamily)
        {
            if (deferredHostDest != 0)
                throw new NotSupportedException("The CUDA Gemma forward does not support deferred pinned-host logits.");
            return ForwardGemmaF32(tokenIds, positions, deviceId, kvCache);
        }

        if (_useHighPrecisionForward && kvCache is null && !isMla && !isMoe)
        {
            return ForwardHighPrecision(tokenIds, positions, deviceId);
        }

        // CUDA Graphs decode fast-path: single-token decode for both the standard
        // FP16 KV-cache and the quantized cache (when a mixed-precision FP16 window
        // is configured). Captures on first invocation, replays via cuGraphLaunch
        // thereafter. Falls through to eager for prefill, multi-token decode
        // (speculative verify), and pure-quantized configs (windowCapacity == 0).
        // MLA / MoE are not graph-capable today (MoE has host-side bucketing; MLA's
        // absorbed kernel uses dynamic shmem) — they fall through to eager.
        // A tap needs the layer boundaries, which a graph launch does not have: a tapped forward runs the eager body (#1920).
        if (ts is not null && TapWouldHaveUsedGraph(tokenIds, positions, kvCache, suppressGraphCapture, deferredHostDest, isMla, isMoe, isBitNet))
        {
            HiddenStateTapRegistry.PathCounters.AddCudaGraphBypassed();
            CudaHiddenStateTaps.LogOnce("cuda-graph", "a hidden-state tap is attached: the CUDA decode graph is bypassed and the layer loop runs eagerly.");
        }
        if (ts is null && UseGraphCapture
            && !suppressGraphCapture        // #251: batched calls force the eager body — see doc comment above
            && tokenIds.Length == 1
            && _kernels.HasKvWriteKernel
            && !ProfilingEnabled            // event injection between launches breaks capture
            && !isMla && !isMoe
            // The captured bodies always rotate; NoPE layers are honoured by the eager body only (#1172).
            && Config.NoRopeLayers is not { Count: > 0 }
            // BitNet IS graph-capable (issue #212): CaptureDecodeGraph/CaptureDecodeGraphQuantized
            // now carry the same fp32Res-gated FP32 residual accumulation, Sub-LN, and ReLU² FFN
            // activation as this eager body, ported 1:1 from the branches below.
            && ResidualModifier is null     // #1919: a graph replay never reaches the per-layer PostLayer call
            && _currentAdapter is null      // the captured body has no ApplyLoraDeltaDevice call, so an active adapter would be silently dropped on every decoded token
            // Issue #213/#218: the graph-friendly attention_f16_dyn kernel is measurably
            // slower than eager's attention_f16 at the same seq_kv (confirmed at the kernel
            // level, see BitNetGraphCaptureMaxDepth / GraphCaptureMaxDepth's doc comments), and
            // the gap grows with depth until it exceeds the graph's launch-overhead savings.
            // #218 confirmed this regresses non-BitNet decode too (Falcon-E-3B/Falcon3-3B), so
            // every architecture gets a depth ceiling now, not just BitNet -- BitNet keeps its
            // own separately-validated (tighter) ceiling, everything else uses the general one.
            && positions[0] < (isBitNet ? BitNetGraphCaptureMaxDepth : GraphCaptureMaxDepth))
        {
            if (kvCache is CudaKvCache stdKv)
            {
                // A rollback (speculative verify, prefix reuse #1594) leaves the graph valid: the write row and seq_kv come from
                // device scalars uploaded before every replay. A growth replaces the buffers and is caught by the Generation key.
                return ForwardDecodeGraph(tokenIds, positions, deviceId, stdKv);
            }
            if (kvCache is CudaQuantizedKvCache qKv && qKv.WindowCapacity > 0 && !qKv.ReferenceDequantScratch)
                return ForwardDecodeGraphQuantized(tokenIds, positions, deviceId, qKv);
        }

        // MoE decode graph (#1210): the eager body below, captured whole. Resident layers route on the device (#1182) and
        // CPU-expert layers run their CPU leg as a host-function node, so nothing in it waits for the host. Position-dependent
        // arguments come from device scalars; NoPE, sinks and sliding windows are the eager body's own.
        if (ts is null && !_moeGraphCapturing && !_moeGraphFailed && UseGraphCapture && MoeDecodeGraphEnabled
            && !suppressGraphCapture && deferredHostDest == 0 && tokenIds.Length == 1
            && isMoe && !isMla && !ProfilingEnabled && _currentAdapter is null && ResidualModifier is null && DebugCaptureAttnLayer < 0
            && kvCache is CudaKvCache moeKv && positions[0] == moeKv.CurrentLength
            && _kernels.HasFusedRopeKvWriteKernel && CanCaptureMoeDecode()
            && ForwardMoeDecodeGraph(tokenIds, positions, deviceId, moeKv) is { } graphLogits)
            return graphLogits;

        // #1922 E2: a dense decode step the graphs above did not take (past GraphCaptureMaxDepth, pure-quantized or in-place
        // TurboQuant KV) runs this eager body captured whole, re-captured every step and pushed with cuGraphExecUpdate.
        if (ts is null && !_stepGraphCapturing && !_moeGraphCapturing   // #1920: a step graph replay never reaches the per-layer tap sites
            && StepGraphEligible(tokenIds.Length, suppressGraphCapture, deferredHostDest, isMla, isMoe, kvCache, positions[0])
            && ForwardStepGraph(tokenIds, positions, deviceId, kvCache!) is { } stepLogits)
            return stepLogits;

        bool capturing = _moeGraphCapturing;
        bool stepCapturing = _stepGraphCapturing;

        // #338: a single-token decode reaching here did NOT use graph replay, whatever
        // UseGraphCapture says. Counted so a test can tell "capture engaged" from "capture
        // was requested and silently declined".
        if (tokenIds.Length == 1 && !capturing && !stepCapturing) EagerDecodeCount++;

        _context.MakeCurrent();
        int seqLen = tokenIds.Length;
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        int intermediateSize = Config.IntermediateSize;
        int vocabSize = Config.VocabSize;
        float eps = Config.NormEpsilon;
        int h = sizeof(ushort); // FP16 element size

        nint s = _stream.Handle;
        nint cublasH = _cublas.Handle;

        // Profiling is only meaningful for the single-token decode step.
        bool profile = s_profileLaunch && seqLen == 1;
        long dispatchStartTs = profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;

        if (_currentAdapter is null) _state.NoteNoActiveAdapter();   // #2131 review: base traffic gives a large adapter's LoRA columns back at this regrow
        _state.EnsureCapacity(seqLen);

        if (ProfilingEnabled)
        {
            if (_evtStart == 0)
            {
                CudaDriverApi.cuEventCreate(out _evtStart, CudaDriverApi.CU_EVENT_DEFAULT).ThrowOnError();
                CudaDriverApi.cuEventCreate(out _evtEnd, CudaDriverApi.CU_EVENT_DEFAULT).ThrowOnError();
            }
            CudaDriverApi.cuEventRecord(_evtStart, s).ThrowOnError();
        }

        // 1. Upload tokenIds + positions to device (a captured MoE / step decode has them uploaded before each replay)
        if (!capturing && !stepCapturing)
        {
            fixed (int* tokenPtr = tokenIds)
                CudaDriverApi.cuMemcpyHtoD_v2(_state.TokenIdsDevice, (nint)tokenPtr,
                    (nuint)(seqLen * sizeof(int))).ThrowOnError();
            fixed (int* posPtr = positions)
                CudaDriverApi.cuMemcpyHtoD_v2(_state.PositionsDevice, (nint)posPtr,
                    (nuint)(seqLen * sizeof(int))).ThrowOnError();
        }

        // Decode CUDA-graph capture/replay is handled by dev's dedicated
        // ForwardDecodeGraph / ForwardDecodeGraphQuantized early-return path
        // (dispatched near the top of this method when UseGraphCapture is on).
        // This straight-through body runs without graph wrapping; it serves prefill,
        // BitNet I2_S decode, and adapter-active decode (all graph-ineligible).

        // 2. Embedding lookup → FP16 HiddenState
        if (_weights.TokenEmbedHost != 0)
            GatherHostEmbeddings(tokenIds, hiddenSize, s, gather: !capturing);
        else
            _kernels.LaunchEmbeddingLookup(
                _weights.TokenEmbedDevice, _weights.TokenEmbedQuantType,
                _state.TokenIdsDevice, _state.HiddenState,
                seqLen, hiddenSize, s);
        if (_currentAdapter is not null)   // #2332: embedding LoRA, on the freshly gathered rows, before the PostEmbedding tap (the tap sees the adapted embedding)
            ModelSite.ApplyEmbedding(ModelSiteWeights, _state.TokenIdsDevice, _state.HiddenState, hiddenIsF16: true, seqLen, s);
        // Muse Glimmer: unscaled, weightless RMSNorm of the embedding rows (llama.cpp build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS)); in place, before the residual copy.
        if (_isMuse && !MuseEmbedNormOffMutant)
            _kernels.LaunchRmsNorm(_state.HiddenState, _weights.MuseEmbedUnitGain, _state.HiddenState, hiddenSize, eps, seqLen, s);
        MarkProfile(ProfileCategory.Embed);
        // Tap: the embedding, F16 and unscaled (a Flint stream is scaled only from layer 0's attention add on).
        if (ts is not null && !ts.TapSite(HookPoint.PostEmbedding, -1, true, seqLen, _state.HiddenState, h, 1f, s, out tapAt))
            return TapAborted(tapAt);

        // FP32 residual stream for BitNet (its residual magnitude exceeds FP16's ~65504 ceiling).
        bool fp32Res = _state.ResidualF32 != 0 && (isBitNet || _isMuse);

        // Power-of-two scaled F16 residual stream (#1191): Flint's residual reaches ~3.5e4 on real text (half the F16 range). Every
        // residual read is an RMSNorm (scale-invariant once eps is scaled by resScale^2), so carrying residual * resScale is exact.
        // The embedding enters at layer 0's attention add, each sublayer output is scaled as it is added, and the MoE output is
        // scaled in F32 before its F16 store. Flint's last layer is MoE, so the unscaled last-layer add below never sees a dense output.
        float resScale = !fp32Res && !isMla && Config.Architecture == Architecture.Flint ? ResidualStreamScale : 1f;
        float resEps = eps * resScale * resScale;

        // 3. Layer 0 setup: copy hidden→residual; on the GQA path also
        //    pre-RmsNorm into NormOutput. The MLA path skips the pre-norm —
        //    CudaMlaAttention.ForwardF16 applies its own input RMSNorm internally,
        //    and consumes the raw hidden state from Residual. BitNet carries the
        //    residual in FP32 (LaunchCopyF16ToF32 into ResidualF32).
        long hiddenBytes = (long)seqLen * hiddenSize * h;
        if (fp32Res)
            _kernels.LaunchCopyF16ToF32(_state.HiddenState, _state.ResidualF32, seqLen * hiddenSize, s);
        else
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.Residual, _state.HiddenState, (nuint)hiddenBytes, s).ThrowOnError();
        if (!isMla)
        {
            _kernels.LaunchRmsNorm(_state.HiddenState, _weights.Layers[0].AttnNormWeight, _state.NormOutput,
                hiddenSize, eps, seqLen, s);
        }
        MarkProfile(ProfileCategory.Norm);

        // Lazy-allocate MLA / MoE per-model state on first invocation that needs it.
        if (isMla)
            EnsureMlaState(positions);
        if (isMoe)
            EnsureMoeStaging(seqLen, hiddenSize);

        // 4. Transformer layers — FP16 activations, cuBLAS GEMM for prefill, quantized GEMV for decode,
        //    FusedAddRmsNorm at residual junctions to avoid FP16 truncation.
        int numLayers = DebugMaxLayers switch
        {
            < 0 => 0,   // skip all layers (embedding + LM head only)
            0 => Config.NumLayers,
            _ => Math.Min(DebugMaxLayers, Config.NumLayers)
        };

        // When skipping all layers, treat embedding output as final hidden state.
        // (HiddenState already holds the embedding; with FP16 residual we restore from the
        // residual copy, with FP32 residual HiddenState is already correct so nothing to do.)
        if (numLayers == 0 && !fp32Res)
        {
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.HiddenState, _state.Residual, (nuint)hiddenBytes, s).ThrowOnError();
        }

        var residualModifier = ResidualModifier;
        CudaMlaLoraHook? mlaLora = isMla && _currentAdapter is { } mlaAdapter ? GetMlaLoraHook(mlaAdapter) : null;   // #2143
        for (int layer = 0; layer < numLayers; layer++)
        {
            ref readonly var lw = ref _weights.Layers[layer];

            // Per-layer window: gpt-oss alternates window/dense (pattern=2), Gemma-3 uses
            // pattern=6; uniform-window and no-window models resolve identically to the old
            // hoisted value. 0 = dense (kernel convention). Mirrors CPU GetLayerSlidingWindow.
            int slidingWindow = CudaSlidingWindowResolver.Resolve(
                Config.SlidingWindowSize, Config.SlidingWindowPattern,
                Config.PerLayerSlidingWindow, layer);
            if (_isMuse && MuseWindowMutant && slidingWindow > 0) slidingWindow++;   // test-only: window off by one

            // When a LoRA adapter is active, every fused decode kernel below is bypassed.
            // Declared at the top of the loop (before the MLA `goto FfnBlock`) so it is
            // definitely assigned on every path that reaches the FFN gate/up gating.
            bool adapterActive = _currentAdapter is not null;

            // ── ATTENTION BLOCK ──
            // MLA path: CudaMlaAttention.ForwardF16 absorbs the entire QKV/RoPE/
            // KV-update/Attention/OProj sequence into one helper. Reads raw hidden
            // from Residual (does its own input RMSNorm internally), writes
            // post-O_proj F16 output into NormOutput (no residual add — that
            // happens in the shared FusedAddRmsNorm step below).
            if (isMla)
            {
                ref readonly var mlaLayer = ref _weights.MlaLayers![layer];
                float scale = 1.0f / MathF.Sqrt(mlaLayer.QkNopeHeadDim + mlaLayer.QkRopeHeadDim);
                scale *= Config.MlaConfig!.ComputeYarnSoftmaxScaleMultiplier();
                _mlaScratchF16!.EnsureCapacity(seqLen, in mlaLayer);
                if (mlaLora is not null) mlaLora.Layer = layer;
                CudaMlaAttention.ForwardF16(
                    hiddenF16: _state.Residual,
                    outputF16: _state.NormOutput,
                    seqLen: seqLen,
                    positionOffset: positions[0],
                    layer: in mlaLayer,
                    kvCache: _mlaKvCache!,
                    layerIndex: layer,
                    ropeCosF32: _mlaRopeCosF32,
                    ropeSinF32: _mlaRopeSinF32,
                    rmsNormEps: eps,
                    softmaxScale: scale,
                    scratch: _mlaScratchF16,
                    cublasHandle: cublasH,
                    kernels: _kernels,
                    stream: s,
                    lora: mlaLora);
                _mlaKvCache!.Advance(layer, seqLen);
                MarkProfile(ProfileCategory.QkvProj);
                MarkProfile(ProfileCategory.RopeAndExtras);
                MarkProfile(ProfileCategory.KvUpdate);
                MarkProfile(ProfileCategory.Attention);
                MarkProfile(ProfileCategory.OProj);

                // Residual + FfnNorm. The MLA loader uploads its FfnNormWeight as F32
                // (the FP16 RMSNorm helper inside CudaMlaAttention.ForwardF16 takes an
                // F32 weight). LaunchFusedAddRmsNorm expects F16 — use the F16 sibling
                // already uploaded into _weights.Layers[layer].FfnNormWeight, which
                // shares the same source data via UploadNormWeight's F32→F16 cast.
                _kernels.LaunchFusedAddRmsNorm(
                    _state.Residual, _state.NormOutput, lw.FfnNormWeight, _state.NormOutput,
                    hiddenSize, eps, seqLen, s);
                MarkProfile(ProfileCategory.Norm);

                goto FfnBlock;
            }

            // adapterActive (declared at the top of this layer loop) gates the fused
            // decode kernels below so the LoRA delta lands against the SAME intermediate
            // buffers the CPU path uses (see TransformerModel.cs). When no adapter is
            // active this is byte-for-byte the existing decode path.

            // ── ATTENTION BLOCK (NormOutput has normalized input) ──
            // Q/K/V projections. Decode dispatch order:
            //  1. I2_S (BitNet) fused 3-way GEMV → _state.Q/K/V (no adapter, no A8 mode)
            //  2. Pre-packed quantized QKV (dev) → one fused GEMV into _state.QkvPacked
            //  3. Fallback: three separate Project calls → _state.Q/K/V
            // Aliases qPtr/kPtr/vPtr hide the path choice from the rest of the layer body.
            // An active adapter forces the unfused (_state.Q/K/V) path so LoRA deltas land
            // on the same intermediate buffers as the CPU path.
            nint qPtr, kPtr, vPtr;
            bool fusedI2SQkv = !adapterActive && !s_i2sA8Decode
                && CanFuseI2SDecode(seqLen, lw.QQuantType, lw.KQuantType, lw.VQuantType,
                    lw.QInputDim, lw.KInputDim, lw.VInputDim);
            bool fusedQkv = !adapterActive && !fusedI2SQkv && seqLen == 1 && lw.QkvPacked != 0;
            if (fusedI2SQkv)
            {
                _kernels.LaunchI2_SGemv3F16In(
                    lw.QQuant, lw.KQuant, lw.VQuant, _state.NormOutput,
                    _state.Q, _state.K, _state.V,
                    lw.QOutputDim, lw.KOutputDim, lw.VOutputDim, lw.QInputDim, s);
                qPtr = _state.Q;
                kPtr = _state.K;
                vPtr = _state.V;
            }
            else if (fusedQkv)
            {
                if (_kernels.HasMmq(lw.QkvPackedQuantType) && !CudaKernels.ForceDirectGemv)
                {
                    nint scratch = MaybePreQuantize(_state.NormOutput, lw.QInputDim, s);
                    _kernels.LaunchQuantizedGemvMmq(lw.QkvPacked, lw.QkvPackedQuantType,
                        _state.NormOutput, _state.QkvPacked,
                        lw.QkvPackedOutputDim, lw.QInputDim, scratch, s);
                }
                else
                {
                    _kernels.LaunchQuantizedGemv(lw.QkvPacked, lw.QkvPackedQuantType,
                        _state.NormOutput, _state.QkvPacked,
                        lw.QkvPackedOutputDim, lw.QInputDim, s);
                }
                qPtr = _state.QkvPacked;
                kPtr = _state.QkvPacked + (nint)((long)lw.QOutputDim * h);
                vPtr = _state.QkvPacked + (nint)((long)(lw.QOutputDim + lw.KOutputDim) * h);
            }
            else
            {
                Project(lw.QQuant, lw.QQuantType, lw.Q, _state.NormOutput, _state.Q, lw.QOutputDim, lw.QInputDim, seqLen);
                Project(lw.KQuant, lw.KQuantType, lw.K, _state.NormOutput, _state.K, lw.KOutputDim, lw.KInputDim, seqLen);
                Project(lw.VQuant, lw.VQuantType, lw.V, _state.NormOutput, _state.V, lw.VOutputDim, lw.VInputDim, seqLen);
                qPtr = _state.Q;
                kPtr = _state.K;
                vPtr = _state.V;
            }
            MarkProfile(ProfileCategory.QkvProj);

            // Muse Glimmer gated attention: gate = attn_gate . attn_norm_out, from the same normed block input as Q/K/V (NormOutput is untouched until the O projection).
            // Kept in the FFN gate scratch (F16, seqLen x intermediate >= seqLen x numHeads x headDim, unused until the FFN) and applied below.
            if (_isMuse)
                Project(lw.AttnGateQuant, lw.AttnGateQuantType, lw.AttnGateF16, _state.NormOutput, _state.FfnGate, lw.AttnGateOutputDim, lw.AttnGateInputDim, seqLen);

            // Optional biases (FP16)
            if (lw.QBias != 0 && !DebugSkipBias) _kernels.LaunchBiasAdd(qPtr, lw.QBias, lw.QOutputDim, seqLen, s);
            if (lw.KBias != 0 && !DebugSkipBias) _kernels.LaunchBiasAdd(kPtr, lw.KBias, lw.KOutputDim, seqLen, s);
            if (lw.VBias != 0 && !DebugSkipBias) _kernels.LaunchBiasAdd(vPtr, lw.VBias, lw.VOutputDim, seqLen, s);

            // LoRA delta (q/k/v): y += scale · (NormOutput · B) · A. Applied AFTER bias and
            // BEFORE QK-norm + RoPE, mirroring TransformerModel.cs:298-300. x = NormOutput
            // (the projection input), y = Q/K/V (the raw projection output). No-op for
            // projections the adapter does not target (ApplyLoraDeltaDevice early-returns).
            if (adapterActive)
            {
                ApplyLoraDeltaDevice(layer, "q_proj", _state.NormOutput, _state.Q, seqLen);
                ApplyLoraDeltaDevice(layer, "k_proj", _state.NormOutput, _state.K, seqLen);
                ApplyLoraDeltaDevice(layer, "v_proj", _state.NormOutput, _state.V, seqLen);
            }

            // Muse Glimmer gate LoRA (#2418): the delta joins the pre-sigmoid gate logits (FfnGate holds attn_gate . NormOutput), the same place the merged-weights model has it.
            if (adapterActive && _isMuse)
                ApplyLoraDeltaDevice(layer, "attn_gate", _state.NormOutput, _state.FfnGate, seqLen);

            // Optional QK-norms (FP16)
            if (lw.QNormWeight != 0)
                if (Config.QkNormWholeProjection)
                    _kernels.LaunchPerHeadRmsNorm(qPtr, lw.QNormWeight, eps, 1, numHeads * headDim, seqLen, s);
                else
                    _kernels.LaunchPerHeadRmsNorm(qPtr, lw.QNormWeight, eps, numHeads, headDim, seqLen, s);
            if (lw.KNormWeight != 0)
                if (Config.QkNormWholeProjection)
                    _kernels.LaunchPerHeadRmsNorm(kPtr, lw.KNormWeight, eps, 1, numKvHeads * headDim, seqLen, s);
                else
                    _kernels.LaunchPerHeadRmsNorm(kPtr, lw.KNormWeight, eps, numKvHeads, headDim, seqLen, s);

            // RoPE + KV-cache write. For decode (seqLen=1) against a standard
            // CudaKvCache with the fused kernel available, fold both into a single
            // launch — saves 2 launches/layer (rope + 2× cuMemcpyDtoDAsync) → 1.
            int effectiveRopeType = DebugRopeTypeOverride >= 0 ? DebugRopeTypeOverride : _ropeType;
            bool useFusedRopeKv = seqLen == 1
                && kvCache is CudaKvCache
                && _kernels.HasFusedRopeKvWriteKernel;
            // #1839: the paged twin. One fused launch writes the decode row straight into its pool
            // block, instead of an eager RoPE launch plus two D2D copies. Never during capture
            // (capture requires a CudaKvCache).
            bool usePagedFusedRopeKv = seqLen == 1
                && !capturing
                && kvCache is CudaPagedKvCache
                && CudaKernels.EnableNativePagedAttention
                && _kernels.HasFusedRopeKvWriteKernel;

            // NoPE layers (Flint's full-attention layers, #1172): rotate nothing. The fused kernel with rope_dim 0
            // copies all of K as its "tail", so the KV write is unchanged.
            bool noRope = Config.IsNoRopeLayer(layer) && !(_isMuse && MuseNopeAsRopeMutant);
            int layerRopeDim = noRope ? 0 : _ropeDim;

            if (useFusedRopeKv && capturing)
            {
                // Captured MoE decode (#1210): the KV row and the attention length come from device scalars, uploaded per replay.
                var cudaKvCache = (CudaKvCache)kvCache!;
                _kernels.LaunchFusedRopeKvWriteF16Dyn(
                    qPtr, kPtr, vPtr,
                    cudaKvCache.GetKeysPtr(layer), cudaKvCache.GetValuesPtr(layer),
                    _state.PositionsDevice, _decodePosDevice,
                    numHeads, numKvHeads, headDim,
                    layerRopeDim, cudaKvCache.KvStrideOf(layer), _ropeTheta, effectiveRopeType, s,
                    _ropeYarnInvFreq, _ropeYarnMscale);
                _kernels.LaunchAttentionDyn(qPtr, cudaKvCache.GetKeysPtr(layer),
                    cudaKvCache.GetValuesPtr(layer), _state.AttnOutput,
                    seqLen, _decodeSeqKvDevice, numHeads, numKvHeads, headDim,
                    _decodePosDevice, slidingWindow, s, lw.AttnSinksDevice);
            }
            else if (useFusedRopeKv)
            {
                var cudaKvCache = (CudaKvCache)kvCache!;
                cudaKvCache.FusedRopeAndUpdateDevice(
                    qPtr, kPtr, vPtr,
                    _state.PositionsDevice, positions[0],
                    layer,
                    numHeads, numKvHeads, headDim,
                    layerRopeDim, _ropeTheta, effectiveRopeType,
                    s, _kernels, _ropeYarnInvFreq, _ropeYarnMscale);
                MarkProfile(ProfileCategory.RopeAndExtras);
                // Compact ring (#2414): row 0 holds position `rowBase`, so the kernels see rebased lengths and offsets.
                int rowBase = cudaKvCache.BaseOf(layer);
                int seqKv = cudaKvCache.CurrentLength - (MuseRowBaseMutant ? 0 : rowBase);
                int posOff = positions[0] - (MuseRowBaseMutant ? 0 : rowBase);
                MarkProfile(ProfileCategory.KvUpdate);

                // #1922: split-KV tensor-core decode at depth; otherwise the scalar attention_f16.
                if (!_denseDecodeV2.TryRun(qPtr, cudaKvCache.GetKeysPtr(layer), cudaKvCache.GetValuesPtr(layer),
                        KvCacheDType.F32, KvCacheDType.F32, _state.AttnOutput, seqLen, seqKv, posOff, slidingWindow,
                        lw.AttnSinksDevice, window: 0, numHeads, numKvHeads, headDim, s))
                    _kernels.LaunchAttention(qPtr, cudaKvCache.GetKeysPtr(layer),
                        cudaKvCache.GetValuesPtr(layer), _state.AttnOutput,
                        seqLen, seqKv, numHeads, numKvHeads, headDim,
                        posOff, slidingWindow, s, lw.AttnSinksDevice);
            }
            else
            {
                // Eager fallback path (prefill seqLen>1, quantized KV, or no fused kernel).
                // The paged fused path applies RoPE inside its KV-write kernel below.
                if (!noRope && !usePagedFusedRopeKv)
                    _kernels.LaunchRoPE(qPtr, kPtr, _state.PositionsDevice,
                        seqLen, numHeads, numKvHeads, headDim,
                        _ropeDim, _ropeTheta, effectiveRopeType, s,
                        _ropeYarnInvFreq, _ropeYarnMscale);
                MarkProfile(ProfileCategory.RopeAndExtras);

                // gpt-oss per-head attention sinks (#365). Hoisted out of `lw` because `lw` is a
                // `ref readonly` local and so cannot be captured by the local function below.
                // 0 for every model without `attn_sinks.weight` ⇒ every gate below is a no-op
                // and every kernel launch is bit-identical to its pre-#365 form.
                nint layerSinks = lw.AttnSinksDevice;

                // Dispatch G3 (cuBLAS tensor-core prefill attention) when the call is a
                // pure square-causal global-attention prefill on an eligible device;
                // otherwise the FP32 CUDA-core attention_f16. Same Q/K/V FP16 buffers and
                // same row-major [seq, heads, headDim] output either way.
                void DispatchAttention(nint kBuf, nint vBuf, int seqKv, int positionOffset, bool offsetG3 = false,
                    bool f16Flash = true)
                {
                    // Long-context prefill on GeForce Ampere → G-flash (fused mma.sync, fewer
                    // FLOPs + no score round-trip). Shorter prefill on Ampere → G3 (cuBLAS+
                    // softmax). Everything else (decode, prefix reuse, sliding window, non-64
                    // headDim, non-Ampere) → attention_f16.
                    //
                    // `layerSinks == 0` guards: neither G-flash nor G3 implements the sink
                    // epilogue, so a sink-bearing layer must fall through to attention_f16,
                    // which does (#365). Teaching flash/G3 about sinks is a follow-up perf
                    // issue (Task 6); correctness first.
                    if (layerSinks == 0
                        && _flashAttention.CanUse(seqLen, seqKv, positionOffset, slidingWindow,
                            numHeads, numKvHeads, headDim))
                        _flashAttention.Run(qPtr, kBuf, vBuf, _state.AttnOutput,
                            seqLen, numHeads, numKvHeads, headDim, s);
                    // #1923: the fused mma.sync flash prefill (the kvq kernel's F16 entry) for hd64 / hd128, cold or at an offset (a
                    // later prefill chunk, a prefix-reuse suffix). No score plane: replaces G3's FP32 scores + F16 probs round trip.
                    else if (f16Flash && UseF16FlashPrefill(EnableF16FlashPrefill, _kernels.HasAttentionFlashPrefillKvq(headDim, null, null),
                                 seqLen, seqKv, positionOffset, slidingWindow, layerSinks != 0, numHeads, numKvHeads, headDim))
                        _kernels.LaunchAttentionFlashPrefillKvq(qPtr, kBuf, vBuf, null, null, _state.AttnOutput,
                            seqLen, seqKv, numHeads, numKvHeads, headDim, positionOffset, s);
                    // #1848: G3's score scratch is quadratic in the prompt and admitted against free VRAM (TryReserve); a
                    // prefill whose scratch does not fit runs attention_f16 below instead of spilling.
                    else if (layerSinks == 0
                        && _g3Attention.CanUse(seqLen, seqKv, positionOffset, slidingWindow, numHeads, numKvHeads)
                        && _g3Attention.TryReserve(CudaG3Attention.SquareScratchElems(seqLen, numHeads)))
                        _g3Attention.Run(_cublas.Handle, qPtr, kBuf, vBuf, _state.AttnOutput,
                            seqLen, numHeads, numKvHeads, headDim, s);
                    // Prefill over a cached prefix (prefix-cache hit, #1594): G3 with the query rows offset into the cache.
                    // Only the dense F16 cache opts in (offsetG3): over the q8_0 dequant scratch it moved Qwen2.5-0.5B's
                    // first-token logprob 0.055 nats from cold against attention_f16's 0.015, cause not yet found (#1846).
                    else if (layerSinks == 0 && offsetG3
                        && _g3Attention.CanUseOffset(seqLen, seqKv, positionOffset, slidingWindow, numHeads, numKvHeads)
                        && _g3Attention.TryReserve(CudaG3Attention.OffsetScratchElems(seqLen, positionOffset, numHeads)))
                        _g3Attention.RunOffset(_cublas.Handle, qPtr, kBuf, vBuf, _state.AttnOutput,
                            seqLen, positionOffset, numHeads, numKvHeads, headDim, s);
                    else
                        _kernels.LaunchAttention(qPtr, kBuf, vBuf, _state.AttnOutput,
                            seqLen, seqKv, numHeads, numKvHeads, headDim,
                            positionOffset, slidingWindow, s, layerSinks);
                }

                if (kvCache is CudaQuantizedKvCache cudaQKvCache)
                {
                    cudaQKvCache.UpdateDevice(kPtr, vPtr, positions, seqLen, layer, s, _kernels);
                    int seqKv = cudaQKvCache.CurrentLength;

                    if (cudaQKvCache.ReferenceDequantScratch)
                    {
                        // Test-only oracle (#1850): the pre-#1850 path, dequant into a full-history FP16 scratch + DispatchAttention.
                        var (kCachePtr, vCachePtr) = cudaQKvCache.PrepareReferenceScratch(layer, s, _kernels);
                        MarkProfile(ProfileCategory.KvUpdate);
                        DispatchAttention(kCachePtr, vCachePtr, seqKv, positions[0], f16Flash: false);   // keeps its pre-#1850 meaning
                    }
                    else
                    {
                        // #1850 (CLAUDE.md rule 2): attention reads the quantized rows (and the FP16 window ring) in place.
                        MarkProfile(ProfileCategory.KvUpdate);
                        DispatchQuantizedKvAttention(cudaQKvCache, layer, qPtr, seqLen, seqKv, positions[0],
                            slidingWindow, numHeads, numKvHeads, headDim, layerSinks, s);
                    }
                }
                else if (kvCache is CudaTurboQuantKvCache cudaTqKvCache)
                {
                    // TurboQuant: encode fresh FP16 K/V → codes, then dequant the live range into the
                    // shared FP16 scratch the attention kernel reads (same shape as a plain F16 cache).
                    cudaTqKvCache.UpdateDevice(kPtr, vPtr, positions, seqLen, layer, s, _kernels);
                    int seqKv = cudaTqKvCache.CurrentLength;
                    var (kCachePtr, vCachePtr) = cudaTqKvCache.PrepareAttentionScratch(layer, s, _kernels);
                    MarkProfile(ProfileCategory.KvUpdate);
                    _kernels.LaunchAttention(qPtr, kCachePtr, vCachePtr, _state.AttnOutput,
                        seqLen, seqKv, numHeads, numKvHeads, headDim,
                        positions[0], slidingWindow, s, layerSinks);
                }
                else if (kvCache is CudaTurboQuantInPlaceKvCache tqInPlaceCache)
                {
                    // #1892 (CLAUDE.md rule 2): encode the current rows into codes, rotate Q into K code space, attend over the
                    // cache only (current rows included, never the fresh K/V), rotate the output back with the V signs. The device-
                    // scalar graphs never take this type; the step graph (#1922) captures this body as is, one capture per step.
                    MarkProfile(ProfileCategory.KvUpdate);
                    CudaTurboQuantInPlaceAttention.Run(_kernels, tqInPlaceCache, layer, qPtr, kPtr, vPtr, positions, seqLen,
                        numHeads, numKvHeads, headDim, slidingWindow, layerSinks, _state.AttnOutput, s, EnableKvqFlashPrefill,
                        _denseDecodeV2);
                }
                else if (kvCache is CudaKvCache cudaKvCache)
                {
                    cudaKvCache.UpdateDevice(kPtr, vPtr, positions, seqLen, layer, s);
                    int rowBase = MuseRowBaseMutant ? 0 : cudaKvCache.BaseOf(layer);   // compact ring (#2414)
                    int seqKv = cudaKvCache.CurrentLength - rowBase;
                    MarkProfile(ProfileCategory.KvUpdate);

                    DispatchAttention(cudaKvCache.GetKeysPtr(layer), cudaKvCache.GetValuesPtr(layer),
                        seqKv, positions[0] - rowBase, offsetG3: true);
                }
                else if (kvCache is CudaPagedKvCache cudaPagedKvCache)
                {
                    // Issue #252: block-scattered storage. Write into the (possibly newly
                    // allocated / CoW'd) block(s). #1839: decode fuses RoPE into that write.
                    if (usePagedFusedRopeKv)
                        cudaPagedKvCache.FusedRopeAndUpdateDevice(
                            qPtr, kPtr, vPtr,
                            _state.PositionsDevice, positions[0],
                            layer,
                            numHeads, numKvHeads, headDim,
                            layerRopeDim, _ropeTheta, effectiveRopeType,
                            s, _kernels, _ropeYarnInvFreq, _ropeYarnMscale);
                    else
                        cudaPagedKvCache.UpdateDevice(kPtr, vPtr, positions, seqLen, layer, s);
                    int seqKv = cudaPagedKvCache.CurrentLength;

                    // Issue #200, default since #1839 (DOTLLM_ATTN_PAGED_NATIVE=0 opts out):
                    // decode-only (seqLen==1) direct block-table-read attention, skipping the
                    // gather below entirely. The gather cost two D2D copies per block per layer
                    // per step, i.e. it scaled with context: 4.8x slower decode at 686 tokens.
                    // Restricted to decode because that's this issue's scope (title: "paged
                    // decode attention kernel") and because prefill already prefers G3/flash,
                    // which need a contiguous buffer regardless — extending the paged-native
                    // path to prefill is a separate, later decision (see
                    // docs/perf/CUDA_PAGED_ATTENTION_DESIGN.md).
                    // `layerSinks == 0`: attention_f16_paged is a deliberately separate entry
                    // point that did NOT receive the #365 sink epilogue, so a sink-bearing layer
                    // must fall through to the gather + DispatchAttention path below (which
                    // reaches sink-aware attention_f16). Sink support in the paged kernel is
                    // a follow-up perf issue (Task 6); correctness first.
                    if (UsePagedNativeAttention(seqLen, layerSinks,
                            CudaKernels.EnableNativePagedAttention, _kernels.HasAttentionF16Paged))
                    {
                        PagedNativeAttentionCalls++;
                        var (kBlockPtrs, vBlockPtrs, _) = cudaPagedKvCache.PrepareNativeBlockPtrs(layer, s);
                        MarkProfile(ProfileCategory.KvUpdate);
                        _kernels.LaunchAttentionPaged(qPtr, kBlockPtrs, vBlockPtrs, _state.AttnOutput,
                            seqLen, seqKv, cudaPagedKvCache.Pool.BlockSize,
                            numHeads, numKvHeads, headDim,
                            positions[0], slidingWindow, s);
                    }
                    else
                    {
                        // Prefill / sinks / opt-out / stale PTX: gather into the contiguous
                        // scratch buffer the existing attention kernels expect — same
                        // staging-buffer shape as the CPU PagedKvCache.
                        PagedGatherAttentionCalls++;
                        var (kCachePtr, vCachePtr) = cudaPagedKvCache.PrepareAttentionScratch(layer, s);
                        MarkProfile(ProfileCategory.KvUpdate);
                        // #1843: the gather is the same contiguous F16 layout as CudaKvCache, so a prefix-reuse suffix (or a later
                        // prefill chunk) takes G3's offset path over it, as the dense F16 cache does (#1594).
                        DispatchAttention(kCachePtr, vCachePtr, seqKv, positions[0], offsetG3: true);
                    }
                }
                else
                {
                    MarkProfile(ProfileCategory.KvUpdate);
                    DispatchAttention(kPtr, vPtr, seqLen, 0);
                }
            }
            MarkProfile(ProfileCategory.Attention);

            // Muse Glimmer: attention output *= sigmoid(gate), before attn_output.
            if (_isMuse && !MuseGateOffMutant)
                _kernels.LaunchSigmoidGateMulF16(_state.AttnOutput, _state.FfnGate, seqLen * numHeads * headDim, s);

            // Optional attention Sub-LN (BitNet): RMSNorm over the attention output [numHeads·headDim]
            // before the output projection. No-op for non-BitNet models (weight == 0).
            // When an adapter is active we MUST take the unfused path so that, at delta
            // time, _state.AttnOutput holds the Sub-LN'd attention output — the exact
            // O-projection input the CPU uses (TransformerModel.cs:354-368: Sub-LN is
            // applied in place into attnOut, then the O GEMM reads attnOut).
            bool fusedAttnSubNormO = !adapterActive && !s_i2sA8Decode && CanFuseI2SNormDecode(
                seqLen, lw.AttnSubNormWeight, lw.OQuantType, lw.OInputDim, numHeads * headDim);
            if (fusedAttnSubNormO)
            {
                _kernels.LaunchI2_SGemvNormF16In(
                    lw.OQuant, _state.AttnOutput, lw.AttnSubNormWeight, _state.NormOutput,
                    lw.OOutputDim, lw.OInputDim, eps, s);
            }

            if (lw.AttnSubNormWeight != 0 && !fusedAttnSubNormO)
                _kernels.LaunchRmsNorm(_state.AttnOutput, lw.AttnSubNormWeight, _state.AttnOutput,
                    numHeads * headDim, eps, seqLen, s);

            if (DebugCaptureAttnLayer == layer)
            {
                int attnElems = seqLen * numHeads * headDim;
                var host = new ushort[attnElems];
                _stream.Synchronize();
                fixed (ushort* hp = host)
                    CudaDriverApi.cuMemcpyDtoH_v2((nint)hp, _state.AttnOutput, (nuint)(attnElems * sizeof(ushort))).ThrowOnError();
                DebugAttnOutputCapture = host;
            }

            // O projection → NormOutput
            if (!fusedAttnSubNormO)
                Project(lw.OQuant, lw.OQuantType, lw.O, _state.AttnOutput, _state.NormOutput, lw.OOutputDim, lw.OInputDim, seqLen);
            if (lw.OBias != 0) _kernels.LaunchBiasAdd(_state.NormOutput, lw.OBias, lw.OOutputDim, seqLen, s);
            MarkProfile(ProfileCategory.OProj);

            // LoRA delta (o_proj): y += scale · (AttnOutput · B) · A. Mirrors
            // TransformerModel.cs:374 — x is the Sub-LN'd attention output (AttnOutput,
            // normed in place above on the unfused path), y is the O-projection output
            // (NormOutput). Applied after the O bias and BEFORE the fused residual add.
            if (adapterActive)
                ApplyLoraDeltaDevice(layer, "o_proj", _state.AttnOutput, _state.NormOutput, seqLen);

            // Muse Glimmer sandwich norm: RMSNorm of the attention output (epsilon 1e-8, hard-coded in llama.cpp) before the residual add.
            if (_isMuse)
                _kernels.LaunchRmsNorm(_state.NormOutput, lw.PostAttnNormWeight, _state.NormOutput, hiddenSize,
                    MusePostNormEpsMutant ? eps : MuseGlimmerConfig.PostNormEpsilon, seqLen, s);

            // ── FUSED: attention residual + FFN norm ──
            // residual = residual + NormOutput, NormOutput = rmsnorm(new_residual, ffnNormWeight).
            // BitNet carries the residual in FP32 to avoid FP16 overflow.
            if (fp32Res)
                _kernels.LaunchFusedAddRmsNormF32Res(_state.ResidualF32, _state.NormOutput, lw.FfnNormWeight, _state.NormOutput,
                    hiddenSize, eps, seqLen, s);
            else
                _kernels.LaunchFusedAddRmsNorm(_state.Residual, _state.NormOutput, lw.FfnNormWeight, _state.NormOutput,
                    hiddenSize, resEps, seqLen, s, residualScale: layer == 0 ? resScale : 1f, xScale: resScale);
            MarkProfile(ProfileCategory.Norm);

        FfnBlock:
            // ── FFN BLOCK (NormOutput has FFN-normalized input) ──
            // MoE path: CudaMoeFfn.Forward takes F32 in/out so we stage via the
            // model-owned F32 conversion buffers. Routed top-k + per-expert SwiGLU +
            // optional shared-expert sum all happen inside the helper.
            CudaMoeLayerWeights? moeLayer = isMoe ? _weights.MoeLayers![layer] : null;
            if (moeLayer is not null)
            {
                _moeScratch ??= new CudaMoeScratch();
                _moeScratch.EnsureCapacity(seqLen, moeLayer);
                int hiddenElems = seqLen * hiddenSize;
                _kernels.LaunchConvertF16ToF32(_state.NormOutput, _moeStagingInF32, hiddenElems, s);
                if (_moeLora is { } layerLora) { layerLora.Layer = layer; layerLora.Mutation = LoraMutation; layerLora.NumExperts = moeLayer.NumExperts; }   // #2143: every adapted MoE site of this layer addresses it
                CudaMoeFfn.ForwardWithHostExperts(
                    hiddenF32: _moeStagingInF32,
                    outputF32: _moeStagingOutF32,
                    seqLen: seqLen,
                    weights: moeLayer,
                    scratch: _moeScratch,
                    cublasHandle: cublasH,
                    kernels: _kernels,
                    stream: s,
                    hostExperts: _moeHost,
                    nextHostLayer: layer + 1 < _weights.MoeLayers!.Length ? _weights.MoeLayers[layer + 1]?.HostExperts : null,
                    graphSafe: capturing && moeLayer.HostExperts is not null,
                    lora: _moeLora);
                if (resScale != 1f)
                    _kernels.LaunchScaleInplaceF32(_moeStagingOutF32, hiddenElems, resScale, s);
                _kernels.LaunchConvertF32ToF16(_moeStagingOutF32, _state.NormOutput, hiddenElems, s);
                MarkProfile(ProfileCategory.MlpUp);
                MarkProfile(ProfileCategory.Swiglu);
                MarkProfile(ProfileCategory.MlpDown);
                goto EndOfLayer;
            }

            // Gate/Up projections. Decode dispatch order mirrors Q/K/V:
            //  1. I2_S (BitNet) fused 2-way GEMV → _state.FfnGate/FfnUp
            //  2. Pre-packed quantized Gate/Up (dev) → one fused GEMV into _state.GateUpPacked
            //  3. Fallback: two separate Project calls → _state.FfnGate/FfnUp
            // An active adapter forces the unfused path so LoRA deltas land on _state.FfnGate/FfnUp.
            nint gatePtr, upPtr;
            bool fusedI2SGateUp = !adapterActive && !s_i2sA8Decode
                && CanFuseI2SDecode(seqLen, lw.GateQuantType, lw.UpQuantType, lw.GateInputDim, lw.UpInputDim);
            bool fusedGateUp = !adapterActive && !fusedI2SGateUp && seqLen == 1 && lw.GateUpPacked != 0;
            if (fusedI2SGateUp)
            {
                _kernels.LaunchI2_SGemv2F16In(
                    lw.GateQuant, lw.UpQuant, _state.NormOutput,
                    _state.FfnGate, _state.FfnUp,
                    lw.GateOutputDim, lw.UpOutputDim, lw.GateInputDim, s);
                gatePtr = _state.FfnGate;
                upPtr = _state.FfnUp;
            }
            else if (fusedGateUp)
            {
                if (_kernels.HasMmq(lw.GateUpPackedQuantType) && !CudaKernels.ForceDirectGemv)
                {
                    nint scratch = MaybePreQuantize(_state.NormOutput, lw.GateInputDim, s);
                    _kernels.LaunchQuantizedGemvMmq(lw.GateUpPacked, lw.GateUpPackedQuantType,
                        _state.NormOutput, _state.GateUpPacked,
                        lw.GateUpPackedOutputDim, lw.GateInputDim, scratch, s);
                }
                else
                {
                    _kernels.LaunchQuantizedGemv(lw.GateUpPacked, lw.GateUpPackedQuantType,
                        _state.NormOutput, _state.GateUpPacked,
                        lw.GateUpPackedOutputDim, lw.GateInputDim, s);
                }
                gatePtr = _state.GateUpPacked;
                upPtr = _state.GateUpPacked + (nint)((long)lw.GateOutputDim * h);
            }
            else
            {
                Project(lw.GateQuant, lw.GateQuantType, lw.Gate, _state.NormOutput, _state.FfnGate, lw.GateOutputDim, lw.GateInputDim, seqLen);
                Project(lw.UpQuant, lw.UpQuantType, lw.Up, _state.NormOutput, _state.FfnUp, lw.UpOutputDim, lw.UpInputDim, seqLen);
                gatePtr = _state.FfnGate;
                upPtr = _state.FfnUp;
            }

            if (lw.GateBias != 0) _kernels.LaunchBiasAdd(gatePtr, lw.GateBias, lw.GateOutputDim, seqLen, s);
            if (lw.UpBias != 0) _kernels.LaunchBiasAdd(upPtr, lw.UpBias, lw.UpOutputDim, seqLen, s);
            MarkProfile(ProfileCategory.MlpUp);

            // LoRA delta (gate/up): y += scale · (NormOutput · B) · A. Mirrors the CPU path —
            // x = NormOutput (the FFN-normed input), y = FfnGate/FfnUp (raw projection outputs).
            // Applied after the gate/up biases and BEFORE the GLU activation below. The adapter-
            // active path forces the unfused projections so gatePtr/upPtr alias _state.FfnGate/FfnUp.
            if (adapterActive)
            {
                ApplyLoraDeltaDevice(layer, "gate_proj", _state.NormOutput, _state.FfnGate, seqLen);
                ApplyLoraDeltaDevice(layer, "up_proj", _state.NormOutput, _state.FfnUp, seqLen);
            }

            // Gated activation (FP16). BitNet b1.58 uses squared-ReLU GLU followed by a Sub-LN
            // RMSNorm; the un-normalized relu(gate)²·up intermediate overflows FP16, so when the
            // Sub-LN weight is present we fuse activation + RMSNorm (large value kept in FP32,
            // only the normalized O(1) result hits FP16). Otherwise dispatch the plain activation.
            if (Config.ActivationFunction == ActivationFunction.ReluSquared && lw.FfnSubNormWeight != 0)
            {
                _kernels.LaunchReLU2GluRmsNorm(gatePtr, upPtr, lw.FfnSubNormWeight,
                    _state.SiluOutput, intermediateSize, eps, seqLen, s);
            }
            else if (Config.ActivationFunction == ActivationFunction.ReluSquared)
            {
                _kernels.LaunchReLU2(gatePtr, upPtr, _state.SiluOutput,
                    intermediateSize, seqLen, s);

                // Optional FFN Sub-LN (BitNet) for the non-fused fallback. No-op when weight == 0.
                if (lw.FfnSubNormWeight != 0)
                    _kernels.LaunchRmsNorm(_state.SiluOutput, lw.FfnSubNormWeight, _state.SiluOutput,
                        intermediateSize, eps, seqLen, s);
            }
            else
            {
                _kernels.LaunchSwiGLU(gatePtr, upPtr, _state.SiluOutput,
                    intermediateSize, seqLen, s);
            }
            MarkProfile(ProfileCategory.Swiglu);

            // Down projection → NormOutput
            Project(lw.DownQuant, lw.DownQuantType, lw.Down, _state.SiluOutput, _state.NormOutput, lw.DownOutputDim, lw.DownInputDim, seqLen);
            if (lw.DownBias != 0) _kernels.LaunchBiasAdd(_state.NormOutput, lw.DownBias, lw.DownOutputDim, seqLen, s);
            MarkProfile(ProfileCategory.MlpDown);

            // LoRA delta (down_proj): y += scale · (SiluOutput · B) · A. Mirrors the CPU path —
            // x = SiluOutput (the post-(SwiGLU/ReLU²) GLU, possibly FFN-Sub-LN'd, down-projection
            // input), y = NormOutput (the down output). Applied after the down bias, BEFORE the
            // fused residual add. Not reached on the MoE path (it jumps to EndOfLayer below).
            if (adapterActive)
                ApplyLoraDeltaDevice(layer, "down_proj", _state.SiluOutput, _state.NormOutput, seqLen);

            // Muse Glimmer sandwich norm after the FFN (epsilon 1e-8), before the residual add.
            if (_isMuse)
                _kernels.LaunchRmsNorm(_state.NormOutput, lw.PostFfnNormWeight, _state.NormOutput, hiddenSize,
                    MusePostNormEpsMutant ? eps : MuseGlimmerConfig.PostNormEpsilon, seqLen, s);

        EndOfLayer:
            // ── FUSED: FFN residual + next layer's attention norm ──
            // GQA path needs the next layer's AttnNorm pre-applied to NormOutput
            // (FusedAddRmsNorm's combined add + norm). MLA does its own input
            // RMSNorm internally, so for an MLA-next-layer we only need the
            // residual update; the next iteration reads raw hidden from Residual.
            if (layer < numLayers - 1)
            {
                if (isMla)
                {
                    // MLA does its own input RMSNorm; only update the residual here.
                    _kernels.LaunchAdd(_state.Residual, _state.NormOutput, _state.Residual,
                        seqLen * hiddenSize, s);
                }
                else
                {
                    ref readonly var nextLw = ref _weights.Layers[layer + 1];
                    // BitNet carries the residual in FP32 to avoid FP16 overflow.
                    if (fp32Res)
                        _kernels.LaunchFusedAddRmsNormF32Res(_state.ResidualF32, _state.NormOutput, nextLw.AttnNormWeight, _state.NormOutput,
                            hiddenSize, eps, seqLen, s);
                    else
                        _kernels.LaunchFusedAddRmsNorm(_state.Residual, _state.NormOutput, nextLw.AttnNormWeight, _state.NormOutput,
                            hiddenSize, resEps, seqLen, s, xScale: moeLayer is null ? resScale : 1f);
                }
            }
            else
            {
                // Last processed layer: add residual + FFN output for the final norm.
                if (fp32Res)
                    // Accumulate into the FP32 residual (the final norm reads it directly, avoiding an
                    // FP16 truncation that would overflow for BitNet's large final residual).
                    _kernels.LaunchAddF32F16(_state.ResidualF32, _state.NormOutput, _state.ResidualF32,
                        seqLen * hiddenSize, s);
                else
                    _kernels.LaunchAdd(_state.Residual, _state.NormOutput, _state.HiddenState,
                        seqLen * hiddenSize, s);
            }
            if (residualModifier is not null && residualModifier.AppliesTo(layer))
                ApplyResidualModifier(residualModifier, layer, numLayers, fp32Res, isMla, seqLen, hiddenSize, eps, resEps, s);
            MarkProfile(ProfileCategory.Norm);

            // Tap: the residual leaving this layer. Layers before the last hold it in Residual (F16, or ResidualF32 for BitNet); the last
            // layer's add wrote HiddenState. Flint carries it at resScale: the host multiplies by its reciprocal (a power of two, exact).
            if (ts is not null)
            {
                bool last = layer == numLayers - 1;
                nint src = fp32Res ? _state.ResidualF32 : (last ? _state.HiddenState : _state.Residual);
                if (!ts.TapSite(HookPoint.PostLayer, layer, true, seqLen, src, fp32Res ? sizeof(float) : h,
                        fp32Res ? 1f : 1f / resScale, s, out tapAt))
                    return TapAborted(tapAt);
            }
        }

        // Tap: PreFinalNorm is the residual leaving the last layer (the same rows as PostLayer(last)); the final norm below writes NormOutput,
        // never the residual.
        if (ts is not null)
        {
            bool resF32 = fp32Res && numLayers > 0;
            if (!ts.TapSite(HookPoint.PreFinalNorm, -1, true, seqLen, resF32 ? _state.ResidualF32 : _state.HiddenState,
                    resF32 ? sizeof(float) : h, resF32 || numLayers == 0 ? 1f : 1f / resScale, s, out tapAt))
                return TapAborted(tapAt);
            // PreLmHead with every row: a dedicated all-row final norm into NormOutput first (copied before the one-row norm overwrites row 0).
            if (seqLen > 1 && ts.Wants(HookPoint.PreLmHead, -1) && ts.WantsAll(HookPoint.PreLmHead, -1))
            {
                if (resF32)
                    _kernels.LaunchRmsNormF32InF16W(_state.ResidualF32, _weights.OutputNormWeight, _state.NormOutput,
                        hiddenSize, eps, seqLen, s);
                else
                    _kernels.LaunchRmsNorm(_state.HiddenState, _weights.OutputNormWeight, _state.NormOutput,
                        hiddenSize, numLayers > 0 ? resEps : eps, seqLen, s);
                if (!ts.TapSite(HookPoint.PreLmHead, -1, true, seqLen, _state.NormOutput, h, 1f, s, out tapAt))
                    return TapAborted(tapAt);
            }
        }

        // 5. Final RmsNorm over the rows the LM head projects: the last token, or every token of a short forward when a
        // speculative caller widened the all-row limit (#2030). Captured and deferred forwards are single-row. For BitNet, read
        // the FP32 residual directly so the large final residual is never truncated to FP16.
        int logitRows = !_lastLogitsOnly && deferredHostDest == 0 && !capturing && !stepCapturing
            && seqLen > 1 && seqLen <= _allRowLogitsLimit ? seqLen : 1;
        if (fp32Res && numLayers > 0)
        {
            nint lastResF32 = _state.ResidualF32 + (nint)((long)(seqLen - logitRows) * hiddenSize * sizeof(float));
            _kernels.LaunchRmsNormF32InF16W(lastResF32, _weights.OutputNormWeight, _state.NormOutput,
                hiddenSize, eps, logitRows, s);
        }
        else
        {
            nint lastHidden = _state.HiddenState + (nint)((long)(seqLen - logitRows) * hiddenSize * h);
            _kernels.LaunchRmsNorm(lastHidden, _weights.OutputNormWeight, _state.NormOutput,
                hiddenSize, numLayers > 0 ? resEps : eps, logitRows, s);
        }
        MarkProfile(ProfileCategory.Norm);
        // Tap: PreLmHead, one row: the last token's. An all-row tap already took its rows above.
        if (ts is not null && !(seqLen > 1 && ts.Wants(HookPoint.PreLmHead, -1) && ts.WantsAll(HookPoint.PreLmHead, -1))
            && !ts.TapSite(HookPoint.PreLmHead, -1, true, 1,
                _state.NormOutput + (nint)((long)(logitRows - 1) * hiddenSize * h), h, 1f, s, out tapAt))
            return TapAborted(tapAt);

        // 6. LM head -> FP16 logits. One row is converted to FP32 on the device; several are downloaded as FP16 and widened on
        // the host, so no wider device store is added.
        if (logitRows > 1 && _rowLogitsF16 == 0)
            CudaDriverApi.cuMemAlloc_v2(out _rowLogitsF16, (nuint)((long)MaxLogitRows * vocabSize * h)).ThrowOnError();
        for (int row = 0; row < logitRows; row++)
        {
            nint rowOut = logitRows == 1 ? _state.LogitsF16 : _rowLogitsF16 + (nint)((long)row * vocabSize * h);
            Project(_weights.OutputWeightQuant, _weights.OutputQuantType, _weights.OutputWeight,
                _state.NormOutput + (nint)((long)row * hiddenSize * h), rowOut,
                _weights.OutputOutputDim, _weights.OutputInputDim, 1);
        }
        if (_currentAdapter is not null)   // #2332: LM-head LoRA on the raw F16 logits of every projected row, before the F32 convert
            ModelSite.ApplyHead(ModelSiteWeights, _state.NormOutput, logitRows == 1 ? _state.LogitsF16 : _rowLogitsF16, f16: true, logitRows, s);
        MarkProfile(ProfileCategory.LmHead);

        if (logitRows == 1)
            _kernels.LaunchConvertF16ToF32(_state.LogitsF16, _state.LogitsF32, vocabSize, s);
        // Muse Glimmer head: z = logit_scale * z, THEN cap * tanh(z / cap) (llama.cpp ggml_scale then ggml_scale/tanh/scale). One row here; the multi-row exit
        // widens on the host and applies MuseHeadHost to the downloaded rows below. A batched / captured decode ends at LogitsF32, so this covers it too.
        if (_isMuse && logitRows == 1)
        {
            if (MuseLogitOrderMutant)
            {
                if (_museFinalSoftcap > 0f) _kernels.LaunchSoftcapInplaceF32(_state.LogitsF32, vocabSize, _museFinalSoftcap, s);
                _kernels.LaunchScaleInplaceF32(_state.LogitsF32, vocabSize, _museLogitScale, s);
            }
            else
            {
                _kernels.LaunchScaleInplaceF32(_state.LogitsF32, vocabSize, _museLogitScale, s);
                if (_museFinalSoftcap > 0f) _kernels.LaunchSoftcapInplaceF32(_state.LogitsF32, vocabSize, _museFinalSoftcap, s);
            }
        }
        MarkProfile(ProfileCategory.Convert);

        if (ProfilingEnabled)
            CudaDriverApi.cuEventRecord(_evtEnd, s).ThrowOnError();

        // Decode CUDA-graph capture for this straight-through body is not used here;
        // dev's ForwardDecodeGraph early-return path handles graph replay separately.
        if (seqLen == 1 && !stepCapturing)
            DecodeGraphState = CudaDecodeGraphState.Off;

        // Capture dispatch-only time (all launches queued, before GPU wait).
        long dispatchEndTs = profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;

        // A captured MoE / step decode ends at the F32 logits; the replay copies them out.
        if (capturing || stepCapturing)
            return null;

        // #251 batched-decode path: enqueue a genuinely async D2H copy into caller-owned
        // PINNED host memory and return without synchronizing. Async D2H into pageable
        // memory would still block the calling thread (CUDA driver requirement), which is
        // why ForwardBatch pre-allocates pinned buffers instead of reusing UnmanagedTensor's
        // normal (pageable) NativeMemory allocation. Single-stream ordering guarantees this
        // copy drains _state.LogitsF32 before the NEXT batched request's kernels (enqueued
        // immediately after this call returns, on the same stream) overwrite it — see
        // ForwardBatch's doc comment for the full correctness argument. The caller
        // synchronizes ONCE after the whole batch has been dispatched.
        if (deferredHostDest != 0)
        {
            CudaDriverApi.cuMemcpyDtoHAsync_v2(deferredHostDest, _state.LogitsF32,
                (nuint)(vocabSize * sizeof(float)), s).ThrowOnError();
            // Per-category profiling event timing is not meaningful without the sync point above
            // (the events recorded this call haven't completed yet), so reset the cursor here
            // rather than leaving it to grow unboundedly across every request in every batched
            // call — ProfilingEnabled + ForwardBatch is an unsupported diagnostic combination
            // (LastGpuLaunchMs / LastCategoryMs simply won't reflect batched requests).
            if (ProfilingEnabled)
                _profEventCursor = 0;
            return null;
        }

        // 7. Stream sync (single sync point for entire forward pass)
        _stream.Synchronize();

        if (ProfilingEnabled)
        {
            CudaDriverApi.cuEventElapsedTime(out float gpuMs, _evtStart, _evtEnd).ThrowOnError();
            LastGpuLaunchMs = gpuMs;

            // Walk per-category events: interval (prev → events[i]) is attributed to category[i].
            Array.Clear(_categoryMsLast);
            nint prev = _evtStart;
            for (int i = 0; i < _profEventCursor; i++)
            {
                CudaDriverApi.cuEventElapsedTime(out float ms, prev, _profEvents![i]).ThrowOnError();
                _categoryMsLast[_profEventCategory![i]] += ms;
                prev = _profEvents[i];
            }
            _profEventCursor = 0;
        }

        if (profile)
        {
            long totalEndTs = System.Diagnostics.Stopwatch.GetTimestamp();
            if (_profWarmupSkipped < ProfWarmupSteps)
            {
                _profWarmupSkipped++;
            }
            else
            {
                _profDispatchTicks += dispatchEndTs - dispatchStartTs;
                _profTotalTicks += totalEndTs - dispatchStartTs;
                _profSteps++;
            }
        }

        // 8. D2H copy of the logits to a CPU UnmanagedTensor
        var shape = new TensorShape(logitRows, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
        if (logitRows == 1)
            CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer, _state.LogitsF32,
                (nuint)(vocabSize * sizeof(float))).ThrowOnError();
        else
            DownloadRowLogits(result.DataPointer, logitRows * vocabSize);

        if (_isMuse && logitRows > 1)
            MuseHeadHost(new Span<float>((void*)result.DataPointer, logitRows * vocabSize));

        if (ts is not null && !ts.Immediate)
        {
            try { ts.DeliverDeferred(); }   // the stream synchronize above ended the forward: every staged copy has landed
            catch { result.Dispose(); throw; }
        }
        return result;
    }

    /// <summary>
    /// Grow-only pool of pinned ("page-locked") host buffers backing <see cref="ForwardBatch"/>'s
    /// per-request async D2H logits copy — one buffer per batch lane, each sized for
    /// <c>vocabSize</c> floats. Pinned (vs. the ordinary pageable <see cref="UnmanagedTensor"/>
    /// allocation the single-sequence path uses) is required for a genuinely non-blocking
    /// <c>cuMemcpyDtoHAsync_v2</c> — see <see cref="ForwardInternal"/>'s <c>deferredHostDest</c>
    /// doc comment. Buffers are reused (never freed) across calls; only grown when a larger
    /// batch is seen. Freed in <see cref="Dispose"/>.
    /// </summary>
    private void EnsureBatchPinnedHostBuffers(int count, int vocabSize)
    {
        if (_batchPinnedHostBuffers is not null && _batchPinnedHostVocabSize != vocabSize)
        {
            // Config.VocabSize is fixed for the lifetime of a model instance, so this only
            // guards a theoretical future reuse; free and reallocate from scratch rather than
            // risk copying stale-sized buffers forward.
            foreach (var p in _batchPinnedHostBuffers)
                if (p != 0) CudaDriverApi.cuMemFreeHost(p);
            _batchPinnedHostBuffers = null;
        }

        int have = _batchPinnedHostBuffers?.Length ?? 0;
        if (have >= count)
        {
            _batchPinnedHostVocabSize = vocabSize;
            return;
        }

        var grown = new nint[count];
        if (_batchPinnedHostBuffers is not null)
            Array.Copy(_batchPinnedHostBuffers, grown, have);

        nuint bytes = (nuint)((long)vocabSize * sizeof(float));
        for (int i = have; i < count; i++)
            CudaDriverApi.cuMemHostAlloc(out grown[i], bytes, flags: 0).ThrowOnError();

        _batchPinnedHostBuffers = grown;
        _batchPinnedHostVocabSize = vocabSize;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para><b>Issue #251 design decision.</b> This is a per-sequence-loop implementation, NOT a
    /// fused single-launch-across-the-batch kernel. Every request still runs the exact same
    /// per-layer kernel sequence <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>
    /// would run for it alone (same GPU-side computation, byte-identical output), reusing this
    /// model's single <see cref="_state"/> scratch and single <see cref="_stream"/> — sequentially,
    /// never concurrently. A genuinely fused kernel (one launch, grid indexed over sequences) was
    /// considered and rejected for this issue: the model's per-layer forward body is ~700 lines of
    /// architecture-specific dispatch (MLA, MoE, BitNet I2_S fused GEMV, LoRA, quantized-KV, plus
    /// three live decode-attention kernel variants — see
    /// <c>docs/perf/CUDA_PAGED_ATTENTION_DESIGN.md</c> §4.2) all built around ONE sequence's worth
    /// of shared scratch; batching it for real would mean either (a) replicating
    /// <see cref="_state"/>/<see cref="_cublas"/> per concurrent stream — a substantial VRAM and
    /// correctness-surface increase for an unverified win on shared hardware, or (b) rewriting
    /// every kernel to take a batch dimension — the "different kernel, not the same kernel with a
    /// loop" rewrite <c>docs/perf/CUDA_PAGED_ATTENTION_DESIGN.md</c> §4.2 already flagged as a
    /// separate, much larger design surface. Neither is verifiable in this issue's time budget
    /// without GPU access to validate correctness under real concurrency.
    /// </para>
    /// <para>What IS real here: the interface's default <c>ForwardBatch</c> loops calling
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/> per request, and
    /// EVERY one of those calls ends with a blocking <c>_stream.Synchronize()</c> followed by a
    /// synchronous D2H copy — i.e. the host is forced to fully drain the GPU and wait N times
    /// before N sequences' kernels are all even dispatched, with the GPU sitting idle during each
    /// host-side dispatch gap in between. This override removes ALL of that per-sequence
    /// serialization: every request's kernels are enqueued back-to-back on the same stream (via
    /// <see cref="ForwardInternal"/> with <c>deferredHostDest</c> set to a pinned per-lane host
    /// buffer, which makes the tail D2H copy genuinely asynchronous instead of the blocking
    /// pageable-memory copy the single-sequence path uses), and the host only synchronizes ONCE
    /// after the whole batch is dispatched. CUDA-graph capture is force-disabled for the whole call
    /// (<c>suppressGraphCapture: true</c>) — interleaving a different sequence's kernels into an
    /// in-progress graph *capture* (not replay) on the shared single stream would silently corrupt
    /// that graph; see <see cref="ForwardInternal"/>'s doc comment for the full argument. This is
    /// exactly the "batch the host-side kernel-launch/memory-management bookkeeping while still
    /// issuing N kernel launches" pragmatic option the issue named as the safer first step, chosen
    /// over the fused-kernel rewrite because it is mechanically verifiable by inspection (same
    /// kernels, same order, same scratch, only the host-side synchronization points move) and
    /// requires no new PTX.</para>
    /// <para>Gemma-4 (<c>_isGemma4</c>) is excluded: its CUDA forward is cacheless (no KV-cache
    /// support yet), and every <see cref="SequenceForwardRequest.KvCache"/> is a required non-null
    /// field, so routing it through the batched core below would throw for every request. It falls
    /// back to the interface-default per-sequence loop instead, so behaviour (including the
    /// exception) is unchanged from calling <c>Forward</c> directly per request.</para>
    /// </remarks>
    public IReadOnlyList<ITensor> ForwardBatch(IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0) return Array.Empty<ITensor>();
        DotLLM.Core.Diagnostics.AbortableTapKvGuard.RefuseAbortableBatch(_tapState?.Registry.Current);   // abort of request i would leave 0..i-1 committed (#1920 I-6)
        // Admit EVERY request's adapter before any device work or any request runs (#2159 review): a refusal on request i must not follow request 0's KV advance. One request validates in Forward.
        if (requests.Count > 1) ValidateBatchAdapters(requests);
        // #2359: every cache of the batch must be continuable by its request before ANY request runs (a refusal leaves every cache as it was). Recorded per request by the forward.
        if (!LoraOwnershipGuardDisabled) KvAdapterOwnership.RequireBatch(requests);
        _context.MakeCurrent();
        if (requests.Count == 1)
        {
            var r0 = requests[0];
            return new[] { Forward(r0.TokenIds.Span, r0.Positions.Span, deviceId, r0.KvCache, r0.Adapter) };
        }

        if (_isGemma4 || _isGemmaFamily)
        {
            // Every adapter of the batch is admitted (sites, then the device memory its staging needs) before ANY request runs (#2108, #2131 review): the per-request loop
            // below would otherwise leave earlier requests' KV advanced when a later request's adapter is refused.
            for (int i = 0; i < requests.Count; i++)
                if (requests[i].Adapter is { } ga) { RequireAdapterAcceptable(ga); RequireLoraRoute(requests[i].KvCache); }
            AdmitBatchModelSites(requests);   // #2332
            if (_isGemma4) AdmitBatchGemma4Lora(requests);   // #2143 review: Gemma 4 factors + stage-1 tmp, in request order
            else if (_isGemmaFamily) AdmitBatchF32DenseLora(requests);
            var fallback = new ITensor[requests.Count];
            for (int i = 0; i < requests.Count; i++)
            {
                var r = requests[i];
                fallback[i] = Forward(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.Adapter);
            }
            return fallback;
        }

        for (int i = 0; i < requests.Count; i++)
            if (requests[i].Adapter is { } ra) { RequireAdapterAcceptable(ra); RequireLoraRoute(requests[i].KvCache); }   // #2108
        AdmitBatchLora(requests);   // #2131 review: device memory too, before ANY request runs (the tapped path included)
        AdmitBatchModelSites(requests);   // #2332

        // A tap delivers after the stream synchronize that ends each forward, so every request runs its own synchronous forward
        // instead of the deferred pinned-logits batch (one synchronize for the whole batch); the request index is the sample's sequence id.
        if (_tapState?.Registry.Current is not null)
            return ForwardBatchTapped(requests, deviceId);
        int vocabSize = Config.VocabSize;
        EnsureBatchPinnedHostBuffers(requests.Count, vocabSize);
        nint[] pinned = _batchPinnedHostBuffers!;

        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            bool hasAdapter = r.Adapter is not null && !LoraScale.IsZero(r.Adapter);   // a zero-scale adapter runs the base forward (bit-identical, #2131)
            if (hasAdapter)
            {
                StageAdapter(r.Adapter!, r.TokenIds.Length);
                StageModelSites(r.Adapter!, r.TokenIds.Length);   // #2332
                _currentAdapter = r.Adapter;
                _moeLora = StageMoeLora(r.Adapter!);
            }
            try
            {
                ForwardInternal(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache,
                    suppressGraphCapture: true, deferredHostDest: pinned[i]);
            }
            finally
            {
                if (hasAdapter) { _currentAdapter = null; _moeLora = null; }
            }
        }

        // The ONE synchronize for the entire batch — see the doc comment above for why removing
        // the other (requests.Count - 1) host-blocking syncs is this override's whole point.
        _stream.Synchronize();
        int longest = 0;
        for (int i = 0; i < requests.Count; i++) longest = Math.Max(longest, requests[i].TokenIds.Length);
        AfterMultiTokenForward(longest);

        var results = new ITensor[requests.Count];
        long bytes = (long)vocabSize * sizeof(float);
        for (int i = 0; i < requests.Count; i++)
        {
            var shape = new TensorShape(1, vocabSize);
            var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
            Buffer.MemoryCopy((void*)pinned[i], (void*)result.DataPointer, bytes, bytes);
            results[i] = result;
        }
        return results;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
    {
        if (adapter is null)
            return Forward(tokenIds, positions, deviceId, kvCache);

        RequireAdapterAcceptable(adapter);   // #2108: before any device work
        RequireLoraRoute(kvCache);
        if (!LoraOwnershipGuardDisabled) KvAdapterOwnership.Require(kvCache, KvAdapterOwnership.Applied(adapter), positions);   // #2359: before the adapter is staged
        if (LoraScale.IsZero(adapter))
            return Forward(tokenIds, positions, deviceId, kvCache);   // #2131: a zero delta would still turn -0 into +0; the base forward is bit-identical
        _context.MakeCurrent();
        if (_isGemma4)
            StageGemma4Lora(adapter, tokenIds.Length);   // F16 factors for the F32 Gemma 4 forward (#2159); the F16-activation staging below does not apply
        else if (_isGemmaFamily) StageF32DenseLora(adapter, tokenIds.Length);   // F16 factors read by the fused kernel against F32 activations (#2160); admitted in the staging (#2143)
        else StageAdapter(adapter, tokenIds.Length);
        StageModelSites(adapter, tokenIds.Length);   // #2332: embedding / LM-head factors (admitted before the forward enqueues anything)

        _currentAdapter = adapter;
        _moeLora = StageMoeLora(adapter);
        try
        {
            return Forward(tokenIds, positions, deviceId, kvCache);
        }
        finally
        {
            _currentAdapter = null;
            _moeLora = null;
        }
    }

    /// <summary>
    /// Admits the device memory a batch's adapters need before any of its requests runs (#2131 review): the adapters are staged one at a time (the previous one released first),
    /// so the peak is the largest adapter's staging, plus the stage-1 scratch grown to the largest rank, plus the MoE-site factors of every adapter whose hook is not cached yet,
    /// plus, on an MLA model, the MLA attention factors of every adapter whose hook (<see cref="CudaMlaLoraHook"/>) is not cached yet and each hook's own stage-1 tmp where it
    /// has to grow (evictions from the hook cache are not credited: conservative). A refusal leaves every request of the batch un-run.
    /// </summary>
    private void AdmitBatchLora(IReadOnlyList<SequenceForwardRequest> requests)
    {
        long largest = 0, moe = 0, mla = 0; int maxRank = 0, maxRows = 0;
        bool isMla = _weights.MlaLayers is not null;
        Func<string, bool>? dense = isMla ? static p => !CudaMlaLoraHook.IsSite(p) : null;   // the filter StageDenseLora stages with
        bool mlaTmpBf16 = MlaLoraTmpBf16Override ?? CudaMlaLoraHook.TmpBf16FromEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP"));
        var mlaRows = isMla ? new Dictionary<ILoraAdapter, int>(ReferenceEqualityComparer.Instance) : null;
        var seen = new HashSet<ILoraAdapter>(ReferenceEqualityComparer.Instance);
        foreach (var r in requests)
        {
            if (r.Adapter is not { } a || LoraScale.IsZero(a)) continue;
            if (mlaRows is not null) mlaRows[a] = Math.Max(mlaRows.GetValueOrDefault(a), r.TokenIds.Length);
            maxRows = Math.Max(maxRows, r.TokenIds.Length);
            if (!seen.Add(a)) continue;
            if (!ReferenceEquals(_cudaLora?.Source, a)) largest = Math.Max(largest, CudaLoraWeights.PlannedBytes(a, Config, dense));
            maxRank = Math.Max(maxRank, a.Rank);
            if (_weights.MoeLayers is not null && _moeLoraCache.FindIndex(e => ReferenceEquals(e.Adapter, a)) < 0)
                moe += CudaLoraWeightsF16.PlannedBytes(a, p => p.StartsWith("mlp.", StringComparison.Ordinal));
        }
        if (seen.Count == 0) return;
        if (mlaRows is not null)
            foreach (var (a, hookRows) in mlaRows)
            {
                var hook = _mlaLoraCache.Find(h => ReferenceEquals(h.Source, a));
                long factors = hook is null ? CudaLoraWeightsF16.PlannedBytes(a, CudaMlaLoraHook.IsSite) : 0;
                if (hook is null ? factors == 0 : !hook.HasSites) continue;   // no MLA attention site: the hook never allocates a tmp
                long tmp = CudaMlaLoraHook.TmpBytesFor(hookRows, a.Rank, mlaTmpBf16);
                mla += factors + (hook is not null && hook.TmpCapacityBytes >= (long)hookRows * a.Rank * (mlaTmpBf16 ? sizeof(ushort) : sizeof(float)) ? 0 : tmp);
            }
        int rows = Math.Max(maxRows, 1);
        long tmpGrowth = Math.Max(0, CudaForwardState.LoraTmpBytes(rows, maxRank) - CudaForwardState.LoraTmpBytes(rows, _state.LoraRankCapacity));
        CudaAdmission.EnsureFits($"LoRA staging of a {seen.Count}-adapter batch", largest + moe + mla + tmpGrowth, releasedBytes: largest > 0 ? (_cudaLora?.DeviceBytes ?? 0) : 0,
            remedies: "Use lower-rank adapters, fewer distinct adapters per batch, or free GPU memory");
    }

    /// <summary>
    /// Makes <paramref name="adapter"/> the staged adapter (#2143). The rank scratch is grown first (admitted, allocate-then-free: a refusal leaves the previous adapter staged and
    /// usable); then a different adapter's factors replace the old ones, which are released and forgotten BEFORE staging, so a staging failure (admission refusal, dtype,
    /// out of memory) leaves no adapter staged rather than a disposed one whose <see cref="CudaLoraWeights.Source"/> still matches (the next request would read freed pointers).
    /// </summary>
    /// <remarks>
    /// On an MLA model the dense staging holds the FFN sites only (<see cref="StageDenseLora"/>), and the attention sites' hook (<see cref="CudaMlaLoraHook"/>, #2143) is staged
    /// here too, with its stage-1 tmp sized for <paramref name="rows"/>: every allocation an adapter forward needs is admitted before the forward starts, so a refusal can
    /// never come from between two MLA layers (the forward only looks the hook up).
    /// </remarks>
    private void StageAdapter(ILoraAdapter adapter, int rows)
    {
        if (_loraReleased is { IsEmpty: false }) DrainReleasedLora();   // a released adapter's copy goes before this staging (and counts as free for it)
        _state.EnsureLoraRank(adapter.Rank);   // idempotent; also re-checked for an already-staged adapter, so a refused growth is retried, never skipped
        try
        {
            if (!ReferenceEquals(_cudaLora?.Source, adapter))
            {
                var old = _cudaLora;
                _cudaLora = null;
                old?.Dispose();
                _cudaLora = StageDenseLora(adapter);
                _loraReleased.Watch(adapter);   // #2143: freed when the registry releases it
            }
            if (_weights.MlaLayers is not null) GetMlaLoraHook(adapter).ReserveTmp(rows);
        }
        catch
        {
            _state.NoteNoActiveAdapter();   // a refused / failed staging must not size (or refuse) the next regrow with this adapter's rank
            throw;
        }
    }

    /// <summary>
    /// PostLayer hook of the eager forward (#1919). The layer's closing add is fused with the NEXT layer's attention RMSNorm, so after the
    /// modifier edits the residual (the last layer's lands in HiddenState, a BitNet model's in ResidualF32) the next layer's normalised input
    /// is recomputed from the modified residual; without that the perturbation would only reach the skip path.
    /// </summary>
    private void ApplyResidualModifier(ICudaResidualModifier modifier, int layer, int numLayers, bool fp32Res, bool isMla,
        int seqLen, int hiddenSize, float eps, float resEps, nint s)
    {
        bool last = layer == numLayers - 1;
        nint residual = fp32Res ? _state.ResidualF32 : last ? _state.HiddenState : _state.Residual;
        modifier.Apply(residual, fp32Res ? CudaResidualDType.F32 : CudaResidualDType.F16, layer, seqLen, hiddenSize, s);
        if (last || isMla) return;   // MLA's next layer norms the raw residual itself
        ref readonly var nextLw = ref _weights.Layers[layer + 1];
        if (fp32Res)
            _kernels.LaunchRmsNormF32InF16W(_state.ResidualF32, nextLw.AttnNormWeight, _state.NormOutput, hiddenSize, eps, seqLen, s);
        else
            _kernels.LaunchRmsNorm(_state.Residual, nextLw.AttnNormWeight, _state.NormOutput, hiddenSize, resEps, seqLen, s);
    }

    /// <summary>
    /// CUDA Graphs decode replay path. Mirrors the eager <c>Forward</c> body for
    /// the seqLen=1 / standard <see cref="CudaKvCache"/> case, but with two structural
    /// changes that make it graph-replay-safe:
    /// <list type="number">
    /// <item><description>The attention launch goes through <see cref="CudaKernels.LaunchAttentionDyn"/>,
    /// which reads <c>seq_kv</c> and <c>position_offset</c> from device-resident ints
    /// (<see cref="_decodeSeqKvDevice"/> / <see cref="_decodePosDevice"/>). Host bumps
    /// these via <c>cuMemcpyHtoD</c> before each <c>cuGraphLaunch</c> — the kernel arg
    /// pointer values are baked into the graph but the values they reference are not.</description></item>
    /// <item><description>The KV-cache write goes through <see cref="CudaKvCache.UpdateDeviceSingleDevicePos"/>,
    /// which fires a <c>kv_write_one_f16</c> kernel that computes <c>dst = base + posPtr[0] * stride</c>
    /// device-side. The eager path's host-computed <c>cuMemcpyDtoDAsync</c> destination
    /// would be baked into the graph and clobber the same row each replay.</description></item>
    /// </list>
    /// Token id and RoPE position already pass through device buffers (TokenIdsDevice,
    /// PositionsDevice), so those uploads land in stable graph-baked pointers and don't
    /// need any kernel changes. The final logits D2H is issued AFTER the graph launch
    /// (and after the stream sync) so it stays a normal sync memcpy.
    /// </summary>
    private ITensor ForwardDecodeGraph(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                                        int deviceId, CudaKvCache kvCache)
    {
        _context.MakeCurrent();
        int vocabSize = Config.VocabSize;

        _state.EnsureCapacity(1);
        EnsureGraphScalarBuffers();

        nint s = _stream.Handle;
        int pos = positions[0];
        int seqKv = pos + 1;

        // ── Per-step host inputs uploaded BEFORE the graph launch ──
        // These land in stable device buffers; the graph reads them via baked-in
        // pointers. Each is one 4-byte cuMemcpyHtoD (~1 µs on WDDM).
        unsafe
        {
            int tok = tokenIds[0];
            CudaDriverApi.cuMemcpyHtoD_v2(_state.TokenIdsDevice, (nint)(&tok), sizeof(int)).ThrowOnError();
            int p = positions[0];
            CudaDriverApi.cuMemcpyHtoD_v2(_state.PositionsDevice, (nint)(&p), sizeof(int)).ThrowOnError();
            CudaDriverApi.cuMemcpyHtoD_v2(_decodePosDevice, (nint)(&pos), sizeof(int)).ThrowOnError();
            CudaDriverApi.cuMemcpyHtoD_v2(_decodeSeqKvDevice, (nint)(&seqKv), sizeof(int)).ThrowOnError();
        }

        // Capture the graph the first time we see a graph-eligible decode call against
        // this kvCache. Re-capture if the kvCache identity OR the layer count changed
        // (DebugMaxLayers can flip between calls in tests).
        int effectiveLayers = DebugMaxLayers switch
        {
            < 0 => 0,
            0 => Config.NumLayers,
            _ => Math.Min(DebugMaxLayers, Config.NumLayers)
        };

        if (_decodeGraphExec == 0
            || !ReferenceEquals(_decodeGraphKvCache, kvCache)
            || _decodeGraphKvGeneration != kvCache.Generation
            || _decodeGraphLayerCount != effectiveLayers)
        {
            DisposeDecodeGraph();
            CaptureDecodeGraph(kvCache, effectiveLayers);
            GraphCaptureCount++;   // #338: engagement observable
            _decodeGraphKvCache = kvCache;
            _decodeGraphKvGeneration = kvCache.Generation;
            _decodeGraphLayerCount = effectiveLayers;
        }

        // Replay: single packet submission.
        CudaDriverApi.cuGraphLaunch(_decodeGraphExec, s).ThrowOnError();
        GraphReplayCount++;   // #338: engagement observable
        _stream.Synchronize();

        // Update host-side KV length so the next eager call (or sampler stop check) sees
        // the right value. The graph already wrote into the cache at posPtr[0].
        kvCache.AdvanceLengthForGraphDecode(seqKv);

        // D2H final logits.
        var shape = new TensorShape(1, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
        CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer, _state.LogitsF32,
            (nuint)(vocabSize * sizeof(float))).ThrowOnError();

        return result;
    }

    /// <summary>
    /// CUDA Graphs decode replay path for the mixed-precision quantized KV cache.
    /// Mirrors <see cref="ForwardDecodeGraph"/> but routes the KV-cache update and
    /// attention through <see cref="CudaQuantizedKvCache"/>'s graph-friendly update and the
    /// in-place <c>attention_kvq_dyn</c> kernel, which read the absolute decode position from
    /// <see cref="_decodePosDevice"/> and predicate quantize-on-evict device-side.
    /// </summary>
    private ITensor ForwardDecodeGraphQuantized(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                                                  int deviceId, CudaQuantizedKvCache kvCache)
    {
        _context.MakeCurrent();
        int vocabSize = Config.VocabSize;

        _state.EnsureCapacity(1);
        EnsureGraphScalarBuffers();

        nint s = _stream.Handle;
        int pos = positions[0];
        int seqKv = pos + 1;

        unsafe
        {
            int tok = tokenIds[0];
            CudaDriverApi.cuMemcpyHtoD_v2(_state.TokenIdsDevice, (nint)(&tok), sizeof(int)).ThrowOnError();
            int p = positions[0];
            CudaDriverApi.cuMemcpyHtoD_v2(_state.PositionsDevice, (nint)(&p), sizeof(int)).ThrowOnError();
            CudaDriverApi.cuMemcpyHtoD_v2(_decodePosDevice, (nint)(&pos), sizeof(int)).ThrowOnError();
            CudaDriverApi.cuMemcpyHtoD_v2(_decodeSeqKvDevice, (nint)(&seqKv), sizeof(int)).ThrowOnError();
        }

        int effectiveLayers = DebugMaxLayers switch
        {
            < 0 => 0,
            0 => Config.NumLayers,
            _ => Math.Min(DebugMaxLayers, Config.NumLayers)
        };

        if (_decodeGraphExec == 0
            || !ReferenceEquals(_decodeGraphKvCache, kvCache)
            || _decodeGraphKvGeneration != kvCache.Generation
            || _decodeGraphLayerCount != effectiveLayers)
        {
            DisposeDecodeGraph();
            CaptureDecodeGraphQuantized(kvCache, effectiveLayers);
            GraphCaptureCount++;   // #338: engagement observable
            _decodeGraphKvCache = kvCache;
            _decodeGraphKvGeneration = kvCache.Generation;
            _decodeGraphLayerCount = effectiveLayers;
        }

        CudaDriverApi.cuGraphLaunch(_decodeGraphExec, s).ThrowOnError();
        GraphReplayCount++;   // #338: engagement observable
        _stream.Synchronize();

        kvCache.AdvanceLengthForGraphDecode(seqKv);

        var shape = new TensorShape(1, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
        CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer, _state.LogitsF32,
            (nuint)(vocabSize * sizeof(float))).ThrowOnError();

        return result;
    }

    /// <summary>
    /// Captures the decode forward into a CUDA Graph by running the same kernel sequence
    /// as the eager path, but on a stream that has <c>cuStreamBeginCapture</c> active.
    /// All API calls that would normally enqueue work on the stream are added to the
    /// graph instead of executing. <c>cuStreamEndCapture</c> returns the topology-only
    /// graph, which we instantiate into an executable graph and cache.
    /// </summary>
    private void CaptureDecodeGraph(CudaKvCache kvCache, int numLayers)
    {
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        int intermediateSize = Config.IntermediateSize;
        int vocabSize = Config.VocabSize;
        float eps = Config.NormEpsilon;
        const int seqLen = 1;
        const int h = sizeof(ushort);

        // FP32 residual stream for BitNet (its residual magnitude exceeds FP16's ~65504
        // ceiling) — same condition the eager Forward() body uses. Ported for issue #212.
        bool isBitNet = Config.Architecture == Architecture.BitNet;
        bool fp32Res = _state.ResidualF32 != 0 && isBitNet;

        nint s = _stream.Handle;

        CudaDriverApi.cuStreamBeginCapture_v2(s, CudaDriverApi.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).ThrowOnError();

        try
        {
            // --- Same kernel sequence as the eager Forward(seqLen=1) path ---

            // Embedding lookup → FP16 HiddenState
            _kernels.LaunchEmbeddingLookup(
                _weights.TokenEmbedDevice, _weights.TokenEmbedQuantType,
                _state.TokenIdsDevice, _state.HiddenState,
                seqLen, hiddenSize, s);

            // Layer 0 setup: copy hidden→residual, RmsNorm→NormOutput. BitNet carries the
            // residual in FP32 (LaunchCopyF16ToF32 into ResidualF32) — mirrors eager Forward().
            long hiddenBytes = (long)seqLen * hiddenSize * h;
            if (fp32Res)
                _kernels.LaunchCopyF16ToF32(_state.HiddenState, _state.ResidualF32, seqLen * hiddenSize, s);
            else
                CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.Residual, _state.HiddenState, (nuint)hiddenBytes, s).ThrowOnError();
            _kernels.LaunchRmsNorm(_state.HiddenState, _weights.Layers[0].AttnNormWeight, _state.NormOutput,
                hiddenSize, eps, seqLen, s);

            if (numLayers == 0 && !fp32Res)
                CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.HiddenState, _state.Residual, (nuint)hiddenBytes, s).ThrowOnError();

            for (int layer = 0; layer < numLayers; layer++)
            {
                ref readonly var lw = ref _weights.Layers[layer];

                // Per-layer window: see the comment on the eager Forward() body's identical
                // computation. Baking the resolved per-layer value into the captured graph is
                // correct because the window is a static per-layer architectural property that
                // never changes across replays of this graph.
                int slidingWindow = CudaSlidingWindowResolver.Resolve(
                    Config.SlidingWindowSize, Config.SlidingWindowPattern,
                    Config.PerLayerSlidingWindow, layer);

                // BitNet (I2_S) decode: fuse the Q/K/V projections into ONE GEMV launch
                // when eligible (same condition as the eager path — no adapter is ever
                // active under graph capture, see the `_currentAdapter is null` gate).
                // Ported for issue #212: the eager path always takes this branch for
                // BitNet's 128-aligned layers, so leaving it out of the graph body would
                // replay 3 unfused GEMV kernels/layer instead of 1 — real GPU time, not
                // just extra launch count, since the graph collapses CPU dispatch either way.
                bool fusedI2SQkv = !s_i2sA8Decode
                    && CanFuseI2SDecode(seqLen, lw.QQuantType, lw.KQuantType, lw.VQuantType,
                        lw.QInputDim, lw.KInputDim, lw.VInputDim);

                nint qPtr, kPtr, vPtr;
                if (fusedI2SQkv)
                {
                    _kernels.LaunchI2_SGemv3F16In(
                        lw.QQuant, lw.KQuant, lw.VQuant, _state.NormOutput,
                        _state.Q, _state.K, _state.V,
                        lw.QOutputDim, lw.KOutputDim, lw.VOutputDim, lw.QInputDim, s);
                    qPtr = _state.Q;
                    kPtr = _state.K;
                    vPtr = _state.V;
                }
                else if (lw.QkvPacked != 0)
                {
                    if (_kernels.HasMmq(lw.QkvPackedQuantType) && !CudaKernels.ForceDirectGemv)
                    {
                        nint scratch = MaybePreQuantize(_state.NormOutput, lw.QInputDim, s);
                        _kernels.LaunchQuantizedGemvMmq(lw.QkvPacked, lw.QkvPackedQuantType,
                            _state.NormOutput, _state.QkvPacked,
                            lw.QkvPackedOutputDim, lw.QInputDim, scratch, s);
                    }
                    else
                    {
                        _kernels.LaunchQuantizedGemv(lw.QkvPacked, lw.QkvPackedQuantType,
                            _state.NormOutput, _state.QkvPacked,
                            lw.QkvPackedOutputDim, lw.QInputDim, s);
                    }
                    qPtr = _state.QkvPacked;
                    kPtr = _state.QkvPacked + (nint)((long)lw.QOutputDim * h);
                    vPtr = _state.QkvPacked + (nint)((long)(lw.QOutputDim + lw.KOutputDim) * h);
                }
                else
                {
                    Project(lw.QQuant, lw.QQuantType, lw.Q, _state.NormOutput, _state.Q, lw.QOutputDim, lw.QInputDim, seqLen);
                    Project(lw.KQuant, lw.KQuantType, lw.K, _state.NormOutput, _state.K, lw.KOutputDim, lw.KInputDim, seqLen);
                    Project(lw.VQuant, lw.VQuantType, lw.V, _state.NormOutput, _state.V, lw.VOutputDim, lw.VInputDim, seqLen);
                    qPtr = _state.Q;
                    kPtr = _state.K;
                    vPtr = _state.V;
                }

                if (lw.QBias != 0 && !DebugSkipBias) _kernels.LaunchBiasAdd(qPtr, lw.QBias, lw.QOutputDim, seqLen, s);
                if (lw.KBias != 0 && !DebugSkipBias) _kernels.LaunchBiasAdd(kPtr, lw.KBias, lw.KOutputDim, seqLen, s);
                if (lw.VBias != 0 && !DebugSkipBias) _kernels.LaunchBiasAdd(vPtr, lw.VBias, lw.VOutputDim, seqLen, s);

                if (lw.QNormWeight != 0)
                    if (Config.QkNormWholeProjection)
                        _kernels.LaunchPerHeadRmsNorm(qPtr, lw.QNormWeight, eps, 1, numHeads * headDim, seqLen, s);
                    else
                        _kernels.LaunchPerHeadRmsNorm(qPtr, lw.QNormWeight, eps, numHeads, headDim, seqLen, s);
                if (lw.KNormWeight != 0)
                    if (Config.QkNormWholeProjection)
                        _kernels.LaunchPerHeadRmsNorm(kPtr, lw.KNormWeight, eps, 1, numKvHeads * headDim, seqLen, s);
                    else
                        _kernels.LaunchPerHeadRmsNorm(kPtr, lw.KNormWeight, eps, numKvHeads, headDim, seqLen, s);

                int effectiveRopeType = DebugRopeTypeOverride >= 0 ? DebugRopeTypeOverride : _ropeType;

                // Fold RoPE + KV-cache write into a single launch when the graph-friendly
                // fused kernel is loaded — mirrors the eager path's useFusedRopeKv branch
                // (FusedRopeAndUpdateDevice), which decode always takes for a standard
                // CudaKvCache. Previously this graph body always took the 3-launch unfused
                // path (LaunchRoPE + 2× LaunchKvWriteOneF16); wiring in the pre-existing
                // Dyn variant here closes a kernel-count gap versus eager for every
                // graph-captured architecture, not just BitNet, uncovered while
                // benchmarking issue #212's depth scaling.
                if (_kernels.HasFusedRopeKvWriteKernel)
                {
                    _kernels.LaunchFusedRopeKvWriteF16Dyn(
                        qPtr, kPtr, vPtr,
                        kvCache.GetKeysPtr(layer), kvCache.GetValuesPtr(layer),
                        _state.PositionsDevice, _decodePosDevice,
                        numHeads, numKvHeads, headDim,
                        _ropeDim, kvCache.KvStrideOf(layer), _ropeTheta, effectiveRopeType, s,
                        _ropeYarnInvFreq, _ropeYarnMscale);
                }
                else
                {
                    _kernels.LaunchRoPE(qPtr, kPtr, _state.PositionsDevice,
                        seqLen, numHeads, numKvHeads, headDim,
                        _ropeDim, _ropeTheta, effectiveRopeType, s,
                        _ropeYarnInvFreq, _ropeYarnMscale);

                    // KV-cache update via device-resident position; replaces the eager
                    // path's cuMemcpyDtoDAsync (which would bake the dst address).
                    kvCache.UpdateDeviceSingleDevicePos(kPtr, vPtr, layer, _decodePosDevice, s, _kernels);
                }

                // Attention with device-resident seq_kv / position_offset.
                // lw.AttnSinksDevice (#365) is graph-safe as a baked argument: it is a fixed
                // per-layer allocation whose CONTENTS never change between decode steps — unlike
                // seqKv / positionOffset, which is why only those two are passed indirectly.
                _kernels.LaunchAttentionDyn(qPtr, kvCache.GetKeysPtr(layer),
                    kvCache.GetValuesPtr(layer), _state.AttnOutput,
                    seqLen, _decodeSeqKvDevice, numHeads, numKvHeads, headDim,
                    _decodePosDevice, slidingWindow, s, lw.AttnSinksDevice);

                // Optional attention Sub-LN (BitNet), fused into the O-projection GEMV when
                // eligible — mirrors the eager path's fusedAttnSubNormO branch (issue #212).
                bool fusedAttnSubNormO = !s_i2sA8Decode && CanFuseI2SNormDecode(
                    seqLen, lw.AttnSubNormWeight, lw.OQuantType, lw.OInputDim, numHeads * headDim);
                if (fusedAttnSubNormO)
                {
                    _kernels.LaunchI2_SGemvNormF16In(
                        lw.OQuant, _state.AttnOutput, lw.AttnSubNormWeight, _state.NormOutput,
                        lw.OOutputDim, lw.OInputDim, eps, s);
                }

                if (lw.AttnSubNormWeight != 0 && !fusedAttnSubNormO)
                    _kernels.LaunchRmsNorm(_state.AttnOutput, lw.AttnSubNormWeight, _state.AttnOutput,
                        numHeads * headDim, eps, seqLen, s);

                if (!fusedAttnSubNormO)
                    Project(lw.OQuant, lw.OQuantType, lw.O, _state.AttnOutput, _state.NormOutput, lw.OOutputDim, lw.OInputDim, seqLen);
                if (lw.OBias != 0) _kernels.LaunchBiasAdd(_state.NormOutput, lw.OBias, lw.OOutputDim, seqLen, s);

                // BitNet carries the residual in FP32 to avoid FP16 overflow.
                if (fp32Res)
                    _kernels.LaunchFusedAddRmsNormF32Res(_state.ResidualF32, _state.NormOutput, lw.FfnNormWeight, _state.NormOutput,
                        hiddenSize, eps, seqLen, s);
                else
                    _kernels.LaunchFusedAddRmsNorm(_state.Residual, _state.NormOutput, lw.FfnNormWeight, _state.NormOutput,
                        hiddenSize, eps, seqLen, s);

                // BitNet (I2_S) decode: fuse the Gate/Up projections into ONE GEMV launch
                // when eligible — mirrors the eager path's fusedI2SGateUp branch (#212).
                bool fusedI2SGateUp = !s_i2sA8Decode
                    && CanFuseI2SDecode(seqLen, lw.GateQuantType, lw.UpQuantType, lw.GateInputDim, lw.UpInputDim);

                nint gatePtr, upPtr;
                if (fusedI2SGateUp)
                {
                    _kernels.LaunchI2_SGemv2F16In(
                        lw.GateQuant, lw.UpQuant, _state.NormOutput,
                        _state.FfnGate, _state.FfnUp,
                        lw.GateOutputDim, lw.UpOutputDim, lw.GateInputDim, s);
                    gatePtr = _state.FfnGate;
                    upPtr = _state.FfnUp;
                }
                else if (lw.GateUpPacked != 0)
                {
                    if (_kernels.HasMmq(lw.GateUpPackedQuantType) && !CudaKernels.ForceDirectGemv)
                    {
                        nint scratch = MaybePreQuantize(_state.NormOutput, lw.GateInputDim, s);
                        _kernels.LaunchQuantizedGemvMmq(lw.GateUpPacked, lw.GateUpPackedQuantType,
                            _state.NormOutput, _state.GateUpPacked,
                            lw.GateUpPackedOutputDim, lw.GateInputDim, scratch, s);
                    }
                    else
                    {
                        _kernels.LaunchQuantizedGemv(lw.GateUpPacked, lw.GateUpPackedQuantType,
                            _state.NormOutput, _state.GateUpPacked,
                            lw.GateUpPackedOutputDim, lw.GateInputDim, s);
                    }
                    gatePtr = _state.GateUpPacked;
                    upPtr = _state.GateUpPacked + (nint)((long)lw.GateOutputDim * h);
                }
                else
                {
                    Project(lw.GateQuant, lw.GateQuantType, lw.Gate, _state.NormOutput, _state.FfnGate, lw.GateOutputDim, lw.GateInputDim, seqLen);
                    Project(lw.UpQuant, lw.UpQuantType, lw.Up, _state.NormOutput, _state.FfnUp, lw.UpOutputDim, lw.UpInputDim, seqLen);
                    gatePtr = _state.FfnGate;
                    upPtr = _state.FfnUp;
                }

                if (lw.GateBias != 0) _kernels.LaunchBiasAdd(gatePtr, lw.GateBias, lw.GateOutputDim, seqLen, s);
                if (lw.UpBias != 0) _kernels.LaunchBiasAdd(upPtr, lw.UpBias, lw.UpOutputDim, seqLen, s);

                // Gated activation. BitNet b1.58 uses squared-ReLU GLU followed by a Sub-LN
                // RMSNorm; fuse activation + RMSNorm when the Sub-LN weight is present (keeps the
                // un-normalized relu(gate)²·up intermediate, which can overflow FP16, in FP32).
                // Mirrors the eager path's three-way branch exactly.
                if (Config.ActivationFunction == ActivationFunction.ReluSquared && lw.FfnSubNormWeight != 0)
                {
                    _kernels.LaunchReLU2GluRmsNorm(gatePtr, upPtr, lw.FfnSubNormWeight,
                        _state.SiluOutput, intermediateSize, eps, seqLen, s);
                }
                else if (Config.ActivationFunction == ActivationFunction.ReluSquared)
                {
                    _kernels.LaunchReLU2(gatePtr, upPtr, _state.SiluOutput,
                        intermediateSize, seqLen, s);

                    if (lw.FfnSubNormWeight != 0)
                        _kernels.LaunchRmsNorm(_state.SiluOutput, lw.FfnSubNormWeight, _state.SiluOutput,
                            intermediateSize, eps, seqLen, s);
                }
                else
                {
                    _kernels.LaunchSwiGLU(gatePtr, upPtr, _state.SiluOutput, intermediateSize, seqLen, s);
                }

                Project(lw.DownQuant, lw.DownQuantType, lw.Down, _state.SiluOutput, _state.NormOutput, lw.DownOutputDim, lw.DownInputDim, seqLen);
                if (lw.DownBias != 0) _kernels.LaunchBiasAdd(_state.NormOutput, lw.DownBias, lw.DownOutputDim, seqLen, s);

                if (layer < numLayers - 1)
                {
                    ref readonly var nextLw = ref _weights.Layers[layer + 1];
                    if (fp32Res)
                        _kernels.LaunchFusedAddRmsNormF32Res(_state.ResidualF32, _state.NormOutput, nextLw.AttnNormWeight, _state.NormOutput,
                            hiddenSize, eps, seqLen, s);
                    else
                        _kernels.LaunchFusedAddRmsNorm(_state.Residual, _state.NormOutput, nextLw.AttnNormWeight, _state.NormOutput,
                            hiddenSize, eps, seqLen, s);
                }
                else
                {
                    if (fp32Res)
                        _kernels.LaunchAddF32F16(_state.ResidualF32, _state.NormOutput, _state.ResidualF32,
                            seqLen * hiddenSize, s);
                    else
                        _kernels.LaunchAdd(_state.Residual, _state.NormOutput, _state.HiddenState,
                            seqLen * hiddenSize, s);
                }
            }

            // Final RmsNorm. For BitNet, read the FP32 residual directly so the large final
            // residual is never truncated to FP16 (mirrors eager Forward()).
            if (fp32Res && numLayers > 0)
            {
                _kernels.LaunchRmsNormF32InF16W(_state.ResidualF32, _weights.OutputNormWeight, _state.NormOutput,
                    hiddenSize, eps, 1, s);
            }
            else
            {
                nint lastHidden = _state.HiddenState; // seqLen=1
                _kernels.LaunchRmsNorm(lastHidden, _weights.OutputNormWeight, _state.NormOutput,
                    hiddenSize, eps, 1, s);
            }

            Project(_weights.OutputWeightQuant, _weights.OutputQuantType, _weights.OutputWeight,
                _state.NormOutput, _state.LogitsF16,
                _weights.OutputOutputDim, _weights.OutputInputDim, 1);

            _kernels.LaunchConvertF16ToF32(_state.LogitsF16, _state.LogitsF32, vocabSize, s);
        }
        catch
        {
            // Capture must always be ended (or aborted) — otherwise the stream is
            // left in capturing state and all subsequent ops fail.
            CudaDriverApi.cuStreamEndCapture(s, out _);
            throw;
        }

        CudaDriverApi.cuStreamEndCapture(s, out _decodeGraph).ThrowOnError();
        CudaDriverApi.cuGraphInstantiateWithFlags(out _decodeGraphExec, _decodeGraph, 0).ThrowOnError();
    }

    /// <summary>
    /// Quantized-KV variant of <see cref="CaptureDecodeGraph"/>. Identical kernel
    /// sequence except the per-layer KV-cache update goes through
    /// <see cref="CudaQuantizedKvCache.UpdateDeviceForGraph"/> (FP16 ring write +
    /// predicated quantize-on-evict) and the attention (<c>attention_kvq_dyn</c>, #1850) reads
    /// the quantized rows and the FP16 ring in place. Both are driven by the existing
    /// device-resident <see cref="_decodePosDevice"/> / <see cref="_decodeSeqKvDevice"/>
    /// counters so no new device-side state is required.
    /// </summary>
    private void CaptureDecodeGraphQuantized(CudaQuantizedKvCache kvCache, int numLayers)
    {
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        int intermediateSize = Config.IntermediateSize;
        int vocabSize = Config.VocabSize;
        float eps = Config.NormEpsilon;
        const int seqLen = 1;
        const int h = sizeof(ushort);

        // FP32 residual stream for BitNet (its residual magnitude exceeds FP16's ~65504
        // ceiling) — same condition the eager Forward() body uses. Ported for issue #212.
        bool isBitNet = Config.Architecture == Architecture.BitNet;
        bool fp32Res = _state.ResidualF32 != 0 && isBitNet;

        nint s = _stream.Handle;

        CudaDriverApi.cuStreamBeginCapture_v2(s, CudaDriverApi.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).ThrowOnError();

        try
        {
            _kernels.LaunchEmbeddingLookup(
                _weights.TokenEmbedDevice, _weights.TokenEmbedQuantType,
                _state.TokenIdsDevice, _state.HiddenState,
                seqLen, hiddenSize, s);

            long hiddenBytes = (long)seqLen * hiddenSize * h;
            if (fp32Res)
                _kernels.LaunchCopyF16ToF32(_state.HiddenState, _state.ResidualF32, seqLen * hiddenSize, s);
            else
                CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.Residual, _state.HiddenState, (nuint)hiddenBytes, s).ThrowOnError();
            _kernels.LaunchRmsNorm(_state.HiddenState, _weights.Layers[0].AttnNormWeight, _state.NormOutput,
                hiddenSize, eps, seqLen, s);

            if (numLayers == 0 && !fp32Res)
                CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.HiddenState, _state.Residual, (nuint)hiddenBytes, s).ThrowOnError();

            for (int layer = 0; layer < numLayers; layer++)
            {
                ref readonly var lw = ref _weights.Layers[layer];

                // Per-layer window: see the comment on the eager Forward() body's identical
                // computation. Baking the resolved per-layer value into the captured graph is
                // correct because the window is a static per-layer architectural property that
                // never changes across replays of this graph.
                int slidingWindow = CudaSlidingWindowResolver.Resolve(
                    Config.SlidingWindowSize, Config.SlidingWindowPattern,
                    Config.PerLayerSlidingWindow, layer);

                // BitNet (I2_S) decode: fuse the Q/K/V projections into ONE GEMV launch
                // when eligible — mirrors the eager path's fusedI2SQkv branch (#212).
                bool fusedI2SQkv = !s_i2sA8Decode
                    && CanFuseI2SDecode(seqLen, lw.QQuantType, lw.KQuantType, lw.VQuantType,
                        lw.QInputDim, lw.KInputDim, lw.VInputDim);

                nint qPtr, kPtr, vPtr;
                if (fusedI2SQkv)
                {
                    _kernels.LaunchI2_SGemv3F16In(
                        lw.QQuant, lw.KQuant, lw.VQuant, _state.NormOutput,
                        _state.Q, _state.K, _state.V,
                        lw.QOutputDim, lw.KOutputDim, lw.VOutputDim, lw.QInputDim, s);
                    qPtr = _state.Q;
                    kPtr = _state.K;
                    vPtr = _state.V;
                }
                else if (lw.QkvPacked != 0)
                {
                    if (_kernels.HasMmq(lw.QkvPackedQuantType) && !CudaKernels.ForceDirectGemv)
                    {
                        nint scratch = MaybePreQuantize(_state.NormOutput, lw.QInputDim, s);
                        _kernels.LaunchQuantizedGemvMmq(lw.QkvPacked, lw.QkvPackedQuantType,
                            _state.NormOutput, _state.QkvPacked,
                            lw.QkvPackedOutputDim, lw.QInputDim, scratch, s);
                    }
                    else
                    {
                        _kernels.LaunchQuantizedGemv(lw.QkvPacked, lw.QkvPackedQuantType,
                            _state.NormOutput, _state.QkvPacked,
                            lw.QkvPackedOutputDim, lw.QInputDim, s);
                    }
                    qPtr = _state.QkvPacked;
                    kPtr = _state.QkvPacked + (nint)((long)lw.QOutputDim * h);
                    vPtr = _state.QkvPacked + (nint)((long)(lw.QOutputDim + lw.KOutputDim) * h);
                }
                else
                {
                    Project(lw.QQuant, lw.QQuantType, lw.Q, _state.NormOutput, _state.Q, lw.QOutputDim, lw.QInputDim, seqLen);
                    Project(lw.KQuant, lw.KQuantType, lw.K, _state.NormOutput, _state.K, lw.KOutputDim, lw.KInputDim, seqLen);
                    Project(lw.VQuant, lw.VQuantType, lw.V, _state.NormOutput, _state.V, lw.VOutputDim, lw.VInputDim, seqLen);
                    qPtr = _state.Q;
                    kPtr = _state.K;
                    vPtr = _state.V;
                }

                if (lw.QBias != 0 && !DebugSkipBias) _kernels.LaunchBiasAdd(qPtr, lw.QBias, lw.QOutputDim, seqLen, s);
                if (lw.KBias != 0 && !DebugSkipBias) _kernels.LaunchBiasAdd(kPtr, lw.KBias, lw.KOutputDim, seqLen, s);
                if (lw.VBias != 0 && !DebugSkipBias) _kernels.LaunchBiasAdd(vPtr, lw.VBias, lw.VOutputDim, seqLen, s);

                if (lw.QNormWeight != 0)
                    if (Config.QkNormWholeProjection)
                        _kernels.LaunchPerHeadRmsNorm(qPtr, lw.QNormWeight, eps, 1, numHeads * headDim, seqLen, s);
                    else
                        _kernels.LaunchPerHeadRmsNorm(qPtr, lw.QNormWeight, eps, numHeads, headDim, seqLen, s);
                if (lw.KNormWeight != 0)
                    if (Config.QkNormWholeProjection)
                        _kernels.LaunchPerHeadRmsNorm(kPtr, lw.KNormWeight, eps, 1, numKvHeads * headDim, seqLen, s);
                    else
                        _kernels.LaunchPerHeadRmsNorm(kPtr, lw.KNormWeight, eps, numKvHeads, headDim, seqLen, s);

                int effectiveRopeType = DebugRopeTypeOverride >= 0 ? DebugRopeTypeOverride : _ropeType;
                _kernels.LaunchRoPE(qPtr, kPtr, _state.PositionsDevice,
                    seqLen, numHeads, numKvHeads, headDim,
                    _ropeDim, _ropeTheta, effectiveRopeType, s,
                    _ropeYarnInvFreq, _ropeYarnMscale);

                // KV-cache update (FP16 ring write + predicated quantize-on-evict),
                // device-side eviction state.
                kvCache.UpdateDeviceForGraph(kPtr, vPtr, layer, _decodePosDevice, s, _kernels);

                // Attention reads the quantized rows [0, seqKv - window) and the FP16 ring in place (#1850), with device-resident
                // seq_kv / position_offset. lw.AttnSinksDevice (#365): graph-safe baked argument — see the sibling
                // LaunchAttentionDyn call in the FP16-cache graph body above.
                _kernels.LaunchAttentionKvqDyn(qPtr,
                    kvCache.GetQuantizedKeysPtr(layer), kvCache.GetQuantizedValuesPtr(layer),
                    kvCache.GetWindowKeysPtr(layer), kvCache.GetWindowValuesPtr(layer), _state.AttnOutput,
                    seqLen, _decodeSeqKvDevice, numHeads, numKvHeads, headDim,
                    _decodePosDevice, slidingWindow, s, lw.AttnSinksDevice,
                    kvCache.KeyDType, kvCache.ValueDType, kvCache.WindowCapacity);

                // Optional attention Sub-LN (BitNet), fused into the O-projection GEMV when
                // eligible — mirrors the eager path's fusedAttnSubNormO branch (issue #212).
                bool fusedAttnSubNormO = !s_i2sA8Decode && CanFuseI2SNormDecode(
                    seqLen, lw.AttnSubNormWeight, lw.OQuantType, lw.OInputDim, numHeads * headDim);
                if (fusedAttnSubNormO)
                {
                    _kernels.LaunchI2_SGemvNormF16In(
                        lw.OQuant, _state.AttnOutput, lw.AttnSubNormWeight, _state.NormOutput,
                        lw.OOutputDim, lw.OInputDim, eps, s);
                }

                if (lw.AttnSubNormWeight != 0 && !fusedAttnSubNormO)
                    _kernels.LaunchRmsNorm(_state.AttnOutput, lw.AttnSubNormWeight, _state.AttnOutput,
                        numHeads * headDim, eps, seqLen, s);

                if (!fusedAttnSubNormO)
                    Project(lw.OQuant, lw.OQuantType, lw.O, _state.AttnOutput, _state.NormOutput, lw.OOutputDim, lw.OInputDim, seqLen);
                if (lw.OBias != 0) _kernels.LaunchBiasAdd(_state.NormOutput, lw.OBias, lw.OOutputDim, seqLen, s);

                // BitNet carries the residual in FP32 to avoid FP16 overflow.
                if (fp32Res)
                    _kernels.LaunchFusedAddRmsNormF32Res(_state.ResidualF32, _state.NormOutput, lw.FfnNormWeight, _state.NormOutput,
                        hiddenSize, eps, seqLen, s);
                else
                    _kernels.LaunchFusedAddRmsNorm(_state.Residual, _state.NormOutput, lw.FfnNormWeight, _state.NormOutput,
                        hiddenSize, eps, seqLen, s);

                // BitNet (I2_S) decode: fuse the Gate/Up projections into ONE GEMV launch
                // when eligible — mirrors the eager path's fusedI2SGateUp branch (#212).
                bool fusedI2SGateUp = !s_i2sA8Decode
                    && CanFuseI2SDecode(seqLen, lw.GateQuantType, lw.UpQuantType, lw.GateInputDim, lw.UpInputDim);

                nint gatePtr, upPtr;
                if (fusedI2SGateUp)
                {
                    _kernels.LaunchI2_SGemv2F16In(
                        lw.GateQuant, lw.UpQuant, _state.NormOutput,
                        _state.FfnGate, _state.FfnUp,
                        lw.GateOutputDim, lw.UpOutputDim, lw.GateInputDim, s);
                    gatePtr = _state.FfnGate;
                    upPtr = _state.FfnUp;
                }
                else if (lw.GateUpPacked != 0)
                {
                    if (_kernels.HasMmq(lw.GateUpPackedQuantType) && !CudaKernels.ForceDirectGemv)
                    {
                        nint scratch = MaybePreQuantize(_state.NormOutput, lw.GateInputDim, s);
                        _kernels.LaunchQuantizedGemvMmq(lw.GateUpPacked, lw.GateUpPackedQuantType,
                            _state.NormOutput, _state.GateUpPacked,
                            lw.GateUpPackedOutputDim, lw.GateInputDim, scratch, s);
                    }
                    else
                    {
                        _kernels.LaunchQuantizedGemv(lw.GateUpPacked, lw.GateUpPackedQuantType,
                            _state.NormOutput, _state.GateUpPacked,
                            lw.GateUpPackedOutputDim, lw.GateInputDim, s);
                    }
                    gatePtr = _state.GateUpPacked;
                    upPtr = _state.GateUpPacked + (nint)((long)lw.GateOutputDim * h);
                }
                else
                {
                    Project(lw.GateQuant, lw.GateQuantType, lw.Gate, _state.NormOutput, _state.FfnGate, lw.GateOutputDim, lw.GateInputDim, seqLen);
                    Project(lw.UpQuant, lw.UpQuantType, lw.Up, _state.NormOutput, _state.FfnUp, lw.UpOutputDim, lw.UpInputDim, seqLen);
                    gatePtr = _state.FfnGate;
                    upPtr = _state.FfnUp;
                }

                if (lw.GateBias != 0) _kernels.LaunchBiasAdd(gatePtr, lw.GateBias, lw.GateOutputDim, seqLen, s);
                if (lw.UpBias != 0) _kernels.LaunchBiasAdd(upPtr, lw.UpBias, lw.UpOutputDim, seqLen, s);

                // Gated activation. BitNet b1.58 uses squared-ReLU GLU followed by a Sub-LN
                // RMSNorm; fuse activation + RMSNorm when the Sub-LN weight is present (keeps the
                // un-normalized relu(gate)²·up intermediate, which can overflow FP16, in FP32).
                // Mirrors the eager path's three-way branch exactly.
                if (Config.ActivationFunction == ActivationFunction.ReluSquared && lw.FfnSubNormWeight != 0)
                {
                    _kernels.LaunchReLU2GluRmsNorm(gatePtr, upPtr, lw.FfnSubNormWeight,
                        _state.SiluOutput, intermediateSize, eps, seqLen, s);
                }
                else if (Config.ActivationFunction == ActivationFunction.ReluSquared)
                {
                    _kernels.LaunchReLU2(gatePtr, upPtr, _state.SiluOutput,
                        intermediateSize, seqLen, s);

                    if (lw.FfnSubNormWeight != 0)
                        _kernels.LaunchRmsNorm(_state.SiluOutput, lw.FfnSubNormWeight, _state.SiluOutput,
                            intermediateSize, eps, seqLen, s);
                }
                else
                {
                    _kernels.LaunchSwiGLU(gatePtr, upPtr, _state.SiluOutput, intermediateSize, seqLen, s);
                }

                Project(lw.DownQuant, lw.DownQuantType, lw.Down, _state.SiluOutput, _state.NormOutput, lw.DownOutputDim, lw.DownInputDim, seqLen);
                if (lw.DownBias != 0) _kernels.LaunchBiasAdd(_state.NormOutput, lw.DownBias, lw.DownOutputDim, seqLen, s);

                if (layer < numLayers - 1)
                {
                    ref readonly var nextLw = ref _weights.Layers[layer + 1];
                    if (fp32Res)
                        _kernels.LaunchFusedAddRmsNormF32Res(_state.ResidualF32, _state.NormOutput, nextLw.AttnNormWeight, _state.NormOutput,
                            hiddenSize, eps, seqLen, s);
                    else
                        _kernels.LaunchFusedAddRmsNorm(_state.Residual, _state.NormOutput, nextLw.AttnNormWeight, _state.NormOutput,
                            hiddenSize, eps, seqLen, s);
                }
                else
                {
                    if (fp32Res)
                        _kernels.LaunchAddF32F16(_state.ResidualF32, _state.NormOutput, _state.ResidualF32,
                            seqLen * hiddenSize, s);
                    else
                        _kernels.LaunchAdd(_state.Residual, _state.NormOutput, _state.HiddenState,
                            seqLen * hiddenSize, s);
                }
            }

            // Final RmsNorm. For BitNet, read the FP32 residual directly so the large final
            // residual is never truncated to FP16 (mirrors eager Forward()).
            if (fp32Res && numLayers > 0)
            {
                _kernels.LaunchRmsNormF32InF16W(_state.ResidualF32, _weights.OutputNormWeight, _state.NormOutput,
                    hiddenSize, eps, 1, s);
            }
            else
            {
                nint lastHidden = _state.HiddenState; // seqLen=1
                _kernels.LaunchRmsNorm(lastHidden, _weights.OutputNormWeight, _state.NormOutput,
                    hiddenSize, eps, 1, s);
            }

            Project(_weights.OutputWeightQuant, _weights.OutputQuantType, _weights.OutputWeight,
                _state.NormOutput, _state.LogitsF16,
                _weights.OutputOutputDim, _weights.OutputInputDim, 1);

            _kernels.LaunchConvertF16ToF32(_state.LogitsF16, _state.LogitsF32, vocabSize, s);
        }
        catch
        {
            CudaDriverApi.cuStreamEndCapture(s, out _);
            throw;
        }

        CudaDriverApi.cuStreamEndCapture(s, out _decodeGraph).ThrowOnError();
        CudaDriverApi.cuGraphInstantiateWithFlags(out _decodeGraphExec, _decodeGraph, 0).ThrowOnError();
    }

    private void EnsureGraphScalarBuffers()
    {
        if (_decodePosDevice == 0)
            CudaDriverApi.cuMemAlloc_v2(out _decodePosDevice, sizeof(int)).ThrowOnError();
        if (_decodeSeqKvDevice == 0)
            CudaDriverApi.cuMemAlloc_v2(out _decodeSeqKvDevice, sizeof(int)).ThrowOnError();
    }

    private void DisposeDecodeGraph()
    {
        if (_decodeGraphExec != 0) { CudaDriverApi.cuGraphExecDestroy(_decodeGraphExec); _decodeGraphExec = 0; }
        if (_decodeGraph != 0) { CudaDriverApi.cuGraphDestroy(_decodeGraph); _decodeGraph = 0; }
        _decodeGraphKvCache = null;
        _decodeGraphLayerCount = 0;
    }

    /// <summary>
    /// Pre-quantizes the input vector to INT8 (Q8_1) into <see cref="CudaForwardState.PreQ8_1Scratch"/>
    /// when the pre-Q8_1 kernel is available, the scratch is large enough, inputDim is a
    /// 32-element multiple, AND inputDim ≥ <see cref="CudaKernels.MmvqLargeKThreshold"/>. Returns
    /// the scratch pointer for the GEMV launcher to consume, or 0 when the on-the-fly Stage 1
    /// path should be used.
    /// <para>
    /// The k threshold is the same one that gates MMVQ-large dispatch: below 1024 elements the
    /// MMQ-4-rows path's in-kernel Stage 1 already amortizes across 4 rows, so the extra
    /// pre-quant launch overhead (~22 µs on WDDM eager) outweighs the saving and SmolLM-class
    /// models regress slightly. At k≥1024 MMVQ-large runs Stage 1 once per output row (n× across
    /// the GEMV) — pre-quantization eliminates that and unlocks the structural win on
    /// Qwen3-class models.
    /// </para>
    /// </summary>
    private nint MaybePreQuantize(nint input, int inputDim, nint stream)
    {
        if (!_kernels.HasPreQ8_1) return 0;
        if (_state.PreQ8_1Scratch == 0) return 0;
        if (inputDim > _state.PreQ8_1ScratchK) return 0;
        if ((inputDim & 31) != 0) return 0;
        if (inputDim < CudaKernels.MmvqLargeKThreshold) return 0;

        _kernels.LaunchQuantizeXToQ8_1(input, _state.PreQ8_1Scratch, inputDim, stream);
        return _state.PreQ8_1Scratch;
    }

    /// <summary>
    /// Whether the CUDA model will RETAIN the host <see cref="TransformerWeights"/> after
    /// upload (and therefore must NOT stream-free per-tensor host scratch during upload).
    /// This is a conservative SUPERSET of the constructor's retain condition
    /// (<c>_useHighPrecisionForward || _isGemma4</c>): it flags any IQ-quant model
    /// regardless of the <see cref="EnableHighPrecisionIQuants"/> env gate, and any Gemma-4
    /// dual-FFN model (host LM head). Computed from <paramref name="cpuWeights"/> +
    /// <paramref name="config"/> BEFORE upload, so the streaming decision is made up front.
    /// Erring toward "retain" only forfeits the RAM optimization in rare cases; it can never
    /// free a buffer the forward later reads.
    /// </summary>
    /// <summary>
    /// True when the F32 token-embedding table stays in the mmap and the eager forward gathers its rows on the host (#1183):
    /// MoE models on the generic eager body only (they never take the graph-captured decode, which reads a device table;
    /// MLA and the Gemma forwards have their own lookups). <c>DOTLLM_CUDA_HOST_EMBED=0</c> uploads the table.
    /// </summary>
    private static bool UsesHostTokenEmbed(ModelConfig config, TransformerWeights cpuWeights)
        => cpuWeights.TokenEmbedQuantType == QuantizationType.F32 && config.Moe is not null && config.MlaConfig is null
            && !config.Gemma4DualFfn && !UsesF32DenseForward(config) && !WillRetainHostWeights(cpuWeights, config)
            && Environment.GetEnvironmentVariable("DOTLLM_CUDA_HOST_EMBED") != "0";

    // Pinned F16 staging of the gathered embedding rows; the forward's final sync completes each upload before the next
    // forward rewrites it.
    private nint _embedStaging;
    private long _embedStagingElems;

    /// <summary>
    /// Gathers the call's F32 embedding rows from the host table (<see cref="CudaWeights.TokenEmbedHost"/>), converts them
    /// to F16 (round to nearest even, as the device lookup kernel does) and queues their upload into the hidden state.
    /// </summary>
    private void GatherHostEmbeddings(ReadOnlySpan<int> tokenIds, int hiddenSize, nint stream, bool gather = true)
    {
        long elems = (long)tokenIds.Length * hiddenSize;
        if (!gather)
        {
            // Captured decode (#1210): the rows were gathered into the staging before the replay; only the copy is a node.
            CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.HiddenState, _embedStaging, (nuint)(elems * sizeof(ushort)), stream).ThrowOnError();
            return;
        }
        if (elems > _embedStagingElems)
        {
            _scratchGeneration++;
            if (_embedStaging != 0) CudaDriverApi.cuMemFreeHost(_embedStaging);
            _embedStaging = 0;
            long cap = (long)System.Numerics.BitOperations.RoundUpToPowerOf2((ulong)elems);
            CudaDriverApi.cuMemHostAlloc(out _embedStaging, (nuint)(cap * sizeof(ushort)), 0).ThrowOnError();
            _embedStagingElems = cap;
        }
        float* table = (float*)_weights.TokenEmbedHost;
        Half* dst = (Half*)_embedStaging;
        int vocab = Config.VocabSize;
        for (int t = 0; t < tokenIds.Length; t++)
        {
            int id = tokenIds[t];
            if ((uint)id >= (uint)vocab)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), id, $"Token id outside the vocabulary ({vocab}).");
            System.Numerics.Tensors.TensorPrimitives.ConvertToHalf(
                new ReadOnlySpan<float>(table + (long)id * hiddenSize, hiddenSize), new Span<Half>(dst + (long)t * hiddenSize, hiddenSize));
        }
        if (stream != 0)
            CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.HiddenState, _embedStaging, (nuint)(elems * sizeof(ushort)), stream).ThrowOnError();
    }

    /// <summary>Whether every MoE layer's single-token call is capturable (#1210); fixed for the model's lifetime.</summary>
    private bool CanCaptureMoeDecode()
    {
        if (_moeGraphCapable is { } known)
            return known;
        bool ok = _weights.MoeLayers is not null;
        if (ok)
        {
            foreach (var ml in _weights.MoeLayers!)
            {
                if (ml is not null && !CudaMoeFfn.CanCaptureDecode(ml, _kernels, _moeHost is not null))
                {
                    ok = false;
                    break;
                }
            }
        }
        _moeGraphCapable = ok;
        return ok;
    }

    /// <summary>
    /// Replays (capturing first when needed) the MoE decode graph (#1210). The first decode step on a cache runs eagerly, so
    /// every lazily allocated buffer exists before the capture; the graph is recaptured when the cache, the layer count or
    /// any buffer it bakes in changes.
    /// </summary>
    /// <returns>The logits, or null to run the eager body this time.</returns>
    private ITensor? ForwardMoeDecodeGraph(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
        CudaKvCache kvCache)
    {
        if (!ReferenceEquals(_moeGraphWarmKv, kvCache))
        {
            _moeGraphWarmKv = kvCache;
            return null;
        }

        _context.MakeCurrent();
        _state.EnsureCapacity(1);
        EnsureGraphScalarBuffers();
        nint s = _stream.Handle;
        int pos = positions[0];
        int seqKv = pos + 1;
        // Pinned, so the four scalar uploads are queued without a link round trip each (the stream is idle here).
        if (_moeGraphScalarsHost == 0)
            CudaDriverApi.cuMemHostAlloc(out _moeGraphScalarsHost, 4 * sizeof(int), 0).ThrowOnError();
        int* scalars = (int*)_moeGraphScalarsHost;
        scalars[0] = tokenIds[0];
        scalars[1] = pos;
        scalars[2] = seqKv;
        CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.TokenIdsDevice, (nint)scalars, sizeof(int), s).ThrowOnError();
        CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.PositionsDevice, (nint)(scalars + 1), sizeof(int), s).ThrowOnError();
        CudaDriverApi.cuMemcpyHtoDAsync_v2(_decodePosDevice, (nint)(scalars + 1), sizeof(int), s).ThrowOnError();
        CudaDriverApi.cuMemcpyHtoDAsync_v2(_decodeSeqKvDevice, (nint)(scalars + 2), sizeof(int), s).ThrowOnError();
        if (_weights.TokenEmbedHost != 0)
            GatherHostEmbeddings(tokenIds, Config.HiddenSize, stream: 0);

        int effectiveLayers = DebugMaxLayers switch
        {
            < 0 => 0,
            0 => Config.NumLayers,
            _ => Math.Min(DebugMaxLayers, Config.NumLayers),
        };
        var key = (kvCache, kvCache.Generation, effectiveLayers, _state.Generation, _moeScratch?.Generation ?? -1,
            _moeHost?.Generation ?? -1, _scratchGeneration);
        if (_moeGraphExec == 0 || !key.Equals(_moeGraphKey))
        {
            DisposeMoeGraph();
            if (!CaptureMoeDecodeGraph(tokenIds, positions, deviceId, kvCache))
                return null;
            GraphCaptureCount++;
            _moeGraphKey = key;
        }

        CudaDriverApi.cuGraphLaunch(_moeGraphExec, s).ThrowOnError();
        GraphReplayCount++;
        _stream.Synchronize();
        _moeHost?.ThrowHostJobError();
        kvCache.AdvanceLengthForGraphDecode(seqKv);

        var result = UnmanagedTensor.Allocate(new TensorShape(1, Config.VocabSize), DType.Float32, deviceId: -1);
        CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer, _state.LogitsF32, (nuint)(Config.VocabSize * sizeof(float))).ThrowOnError();
        return result;
    }

    /// <summary>Captures the eager decode body; on failure logs once and leaves MoE decode eager for this model.</summary>
    private bool CaptureMoeDecodeGraph(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, CudaKvCache kvCache)
    {
        nint s = _stream.Handle;
        CudaDriverApi.cuStreamBeginCapture_v2(s, CudaDriverApi.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).ThrowOnError();
        _moeGraphCapturing = true;
        Exception? error = null;
        try
        {
            ForwardInternal(tokenIds, positions, deviceId, kvCache, suppressGraphCapture: false, deferredHostDest: 0);
        }
        catch (Exception e)
        {
            error = e;
        }
        finally
        {
            _moeGraphCapturing = false;
        }

        int rc = CudaDriverApi.cuStreamEndCapture(s, out _moeGraph);
        if (error is null && rc == 0)
            rc = CudaDriverApi.cuGraphInstantiateWithFlags(out _moeGraphExec, _moeGraph, 0);
        if (error is null && rc == 0)
            return true;

        DisposeMoeGraph();
        _moeGraphFailed = true;
        Console.Error.WriteLine($"[dotLLM.Cuda] MoE decode graph capture failed ({error?.Message ?? $"CUresult {rc}"}); "
            + "decode stays eager.");
        return false;
    }

    private void DisposeMoeGraph()
    {
        if (_moeGraphExec != 0) { CudaDriverApi.cuGraphExecDestroy(_moeGraphExec); _moeGraphExec = 0; }
        if (_moeGraph != 0) { CudaDriverApi.cuGraphDestroy(_moeGraph); _moeGraph = 0; }
        _moeHost?.ReleaseHostJobs();
        _moeGraphKey = null;
    }

    private static bool WillRetainHostWeights(TransformerWeights cpuWeights, ModelConfig config)
    {
        // Gemma-4 dual-FFN keeps the host weights for the CPU LM head (mirrors _isGemma4,
        // which is exactly `weights.Gemma4Layers is not null` ⇔ config.Gemma4DualFfn).
        if (config.Gemma4DualFfn)
            return true;

        // Gemma 1/2/3 keep the host norm gains for the F32 forward's device upload.
        if (UsesF32DenseForward(config))
            return true;

        // High-precision I-quant forward retains host weights for the dequant→F32→dot CPU
        // fallback. Mirror ShouldUseHighPrecisionForward's IQ detector, but read the quant
        // types off the CPU weights (identical to the device-side types) and ignore the env
        // gate for a conservative superset.
        if (IsIQuant(cpuWeights.OutputQuantType))
            return true;
        foreach (ref readonly var lw in cpuWeights.Layers.AsSpan())
        {
            if (IsIQuant(lw.QQuantType) || IsIQuant(lw.KQuantType) || IsIQuant(lw.VQuantType)
                || IsIQuant(lw.OQuantType) || IsIQuant(lw.GateQuantType)
                || IsIQuant(lw.UpQuantType) || IsIQuant(lw.DownQuantType))
                return true;
        }
        return false;

        static bool IsIQuant(QuantizationType qt) =>
            qt is QuantizationType.IQ4_NL or QuantizationType.IQ4_XS
                or QuantizationType.IQ2_XXS or QuantizationType.IQ2_XS or QuantizationType.IQ2_S
                or QuantizationType.IQ3_XXS or QuantizationType.IQ3_S or QuantizationType.IQ1_S;
    }

    /// <summary>
    /// Whether the whole-model host builds its forward state with the F32 activation twins, decided from the GGUF alone (#2538): the same
    /// three conditions as the load (<see cref="ShouldUseHighPrecisionForward"/>, Gemma-4 dual FFN, the F32 dense forward), with the
    /// projection and head types read from the tensor list. <c>--gpu-layers auto</c> uses it to charge the "every layer fits" test.
    /// </summary>
    /// <param name="config">Model configuration.</param>
    /// <param name="tensors">Name and type of every tensor.</param>
    /// <param name="highPrecisionIQuants">The <see cref="EnableHighPrecisionIQuants"/> gate (<c>DOTLLM_ENABLE_HIGH_PRECISION_IQUANTS</c>, off by default); null = its current value.</param>
    /// <returns>True when <see cref="CudaForwardState"/> is created with <c>f32Activations</c>.</returns>
    internal static bool FullHostUsesF32Activations(ModelConfig config, IEnumerable<(string Name, QuantizationType Type)> tensors, bool? highPrecisionIQuants = null)
    {
        if (config.Gemma4DualFfn || UsesF32DenseForward(config)) return true;
        if (!(highPrecisionIQuants ?? EnableHighPrecisionIQuants)) return false;
        if (config.MuseGlimmer is not null && !MuseAllowHighPrecisionMutant) return false;
        bool hasOutput = false, embedIsIQuant = false;
        foreach (var (name, type) in tensors)
        {
            bool iq = type is QuantizationType.IQ4_NL or QuantizationType.IQ4_XS
                or QuantizationType.IQ2_XXS or QuantizationType.IQ2_XS or QuantizationType.IQ2_S
                or QuantizationType.IQ3_XXS or QuantizationType.IQ3_S or QuantizationType.IQ1_S;
            if (name == "output.weight") { hasOutput = true; if (iq) return true; }
            else if (name == "token_embd.weight") embedIsIQuant = iq;   // the tied head reads the embedding table
            else if (iq && name.StartsWith("blk.", StringComparison.Ordinal) && Array.Exists(HighPrecisionProjections, p => name.EndsWith(p, StringComparison.Ordinal)))
                return true;
        }
        return !hasOutput && embedIsIQuant;
    }

    /// <summary>
    /// Whether the whole-model host keeps its residual in F32. BitNet's residual stream exceeds FP16 range in deep layers (overflow->NaN otherwise).
    /// Muse Glimmer: F16 residual by default (CLAUDE.md precision rule 1); DOTLLM_CUDA_MUSE_F32_RESIDUAL=1 is a diagnostic arm that carries it in F32 (#2411).
    /// </summary>
    internal static bool FullHostUsesFp32Residual(ModelConfig config)
        => config.Architecture == Architecture.BitNet
            || (config.Architecture == Architecture.MuseGlimmer && Environment.GetEnvironmentVariable("DOTLLM_CUDA_MUSE_F32_RESIDUAL") == "1");

    private static readonly string[] HighPrecisionProjections =
        [".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight", ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"];

    internal static bool ShouldUseHighPrecisionForward(CudaWeights weights, ModelConfig config)
    {
        if (!EnableHighPrecisionIQuants) return false;
        // #2421: the F32 high-precision forward has none of the Muse Glimmer ops (gated attention, sandwich norms,
        // weightless embedding norm, NoPE/SWA layers, logit_scale before soft-cap). Muse always takes the F16 path.
        if (config.MuseGlimmer is not null && !MuseAllowHighPrecisionMutant) return false;
        if (IsIQuant(weights.OutputQuantType))
            return true;

        foreach (ref readonly var lw in weights.Layers.AsSpan())
        {
            if (IsIQuant(lw.QQuantType)
                || IsIQuant(lw.KQuantType)
                || IsIQuant(lw.VQuantType)
                || IsIQuant(lw.OQuantType)
                || IsIQuant(lw.GateQuantType)
                || IsIQuant(lw.UpQuantType)
                || IsIQuant(lw.DownQuantType))
                return true;
        }

        return false;

        // IQ-family detector covers IQ4_NL / IQ4_XS plus the 2-bit IQ2_* family
        // (IQ2_XXS / IQ2_XS / IQ2_S — IQ2_S also stores IQ2_M file-type tensors).
        // Higher precision-loss formats benefit from the dequant→F32→dot fallback.
        static bool IsIQuant(QuantizationType qt) =>
            qt is QuantizationType.IQ4_NL or QuantizationType.IQ4_XS
                or QuantizationType.IQ2_XXS or QuantizationType.IQ2_XS or QuantizationType.IQ2_S
                or QuantizationType.IQ3_XXS or QuantizationType.IQ3_S or QuantizationType.IQ1_S;
    }

    private ITensor ForwardHighPrecision(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
    {
        _context.MakeCurrent();
        int seqLen = tokenIds.Length;
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        int intermediateSize = Config.IntermediateSize;
        int vocabSize = Config.VocabSize;
        float eps = Config.NormEpsilon;
        nint s = _stream.Handle;

        if (_currentAdapter is null) _state.NoteNoActiveAdapter();   // #2131 review: base traffic gives a large adapter's LoRA columns back at this regrow
        _state.EnsureCapacity(seqLen);
        HighPrecisionForwards++;
        if (_currentAdapter is not null) EnsureHighPrecisionLora(seqLen);   // #2143: the staged factors (one copy) and the stage-1 scratch

        fixed (int* tokenPtr = tokenIds)
            CudaDriverApi.cuMemcpyHtoD_v2(_state.TokenIdsDevice, (nint)tokenPtr,
                (nuint)(seqLen * sizeof(int))).ThrowOnError();
        fixed (int* posPtr = positions)
            CudaDriverApi.cuMemcpyHtoD_v2(_state.PositionsDevice, (nint)posPtr,
                (nuint)(seqLen * sizeof(int))).ThrowOnError();

        _kernels.LaunchEmbeddingLookupF32(
            _weights.TokenEmbedDevice, _weights.TokenEmbedQuantType,
            _state.TokenIdsDevice, _state.HiddenStateF32,
            seqLen, hiddenSize, s);
        if (_currentAdapter is not null)   // #2332: embedding LoRA on the F32 rows, before any embedding scale (Gemma 4 scales right below)
            ModelSite.ApplyEmbedding(ModelSiteWeights, _state.TokenIdsDevice, _state.HiddenStateF32, hiddenIsF16: false, seqLen, s);

        long hiddenBytesF32 = (long)seqLen * hiddenSize * sizeof(float);
        CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.ResidualF32, _state.HiddenStateF32,
            (nuint)hiddenBytesF32, s).ThrowOnError();

        int numLayers = DebugMaxLayers switch
        {
            < 0 => 0,
            0 => Config.NumLayers,
            _ => Math.Min(DebugMaxLayers, Config.NumLayers)
        };

        if (numLayers > 0)
            RmsNormF32WithWeight(_state.ResidualF32, _weights.Layers[0].AttnNormWeight,
                _cpuWeights?.Layers[0].AttnNormWeight,
                _state.NormOutputF32, hiddenSize, eps, seqLen, s);

        for (int layer = 0; layer < numLayers; layer++)
        {
            ref readonly var lw = ref _weights.Layers[layer];

            // Per-layer window: see the comment on the eager Forward() body's identical
            // computation. Mirrors CPU GetLayerSlidingWindow.
            int slidingWindow = CudaSlidingWindowResolver.Resolve(
                Config.SlidingWindowSize, Config.SlidingWindowPattern,
                Config.PerLayerSlidingWindow, layer);

            ProjectF32(lw.QQuant, lw.QQuantType, lw.Q, _state.NormOutputF32, _state.QF32,
                lw.QOutputDim, lw.QInputDim, seqLen);
            ProjectF32(lw.KQuant, lw.KQuantType, lw.K, _state.NormOutputF32, _state.KF32,
                lw.KOutputDim, lw.KInputDim, seqLen);
            ProjectF32(lw.VQuant, lw.VQuantType, lw.V, _state.NormOutputF32, _state.VF32,
                lw.VOutputDim, lw.VInputDim, seqLen);
            if (_currentAdapter is not null)   // #2143: the delta joins each projection's F32 output (the adapter's input is the normed activation)
            {
                ApplyLoraHighPrecision(layer, "q_proj", _state.NormOutputF32, _state.QF32, seqLen);
                ApplyLoraHighPrecision(layer, "k_proj", _state.NormOutputF32, _state.KF32, seqLen);
                ApplyLoraHighPrecision(layer, "v_proj", _state.NormOutputF32, _state.VF32, seqLen);
            }

            if (lw.QBias != 0 && !DebugSkipBias) _kernels.LaunchBiasAddF32(_state.QF32, lw.QBias, lw.QOutputDim, seqLen, s);
            if (lw.KBias != 0 && !DebugSkipBias) _kernels.LaunchBiasAddF32(_state.KF32, lw.KBias, lw.KOutputDim, seqLen, s);
            if (lw.VBias != 0 && !DebugSkipBias) _kernels.LaunchBiasAddF32(_state.VF32, lw.VBias, lw.VOutputDim, seqLen, s);

            if (lw.QNormWeight != 0)
                _kernels.LaunchPerHeadRmsNormF32(_state.QF32, lw.QNormWeight, eps, numHeads, headDim, seqLen, s);
            if (lw.KNormWeight != 0)
                _kernels.LaunchPerHeadRmsNormF32(_state.KF32, lw.KNormWeight, eps, numKvHeads, headDim, seqLen, s);

            int effectiveRopeType = DebugRopeTypeOverride >= 0 ? DebugRopeTypeOverride : _ropeType;
            _kernels.LaunchRoPEF32(_state.QF32, _state.KF32, _state.PositionsDevice,
                seqLen, numHeads, numKvHeads, headDim, _ropeDim, _ropeTheta, effectiveRopeType, s,
                ropeInvFreq: _ropeYarnInvFreq, ropeMscale: _ropeYarnMscale);

            // lw.AttnSinksDevice (#365) is 0 for every model that reaches this high-precision
            // path today (it is gated on IQ-family quantization; gpt-oss ships MXFP4, which is
            // not IQ). Passed anyway so a future sinks model routed here cannot silently drop
            // them — the F32 kernel has implemented the sink epilogue since Task 1.
            _kernels.LaunchAttentionF32(_state.QF32, _state.KF32, _state.VF32, _state.AttnOutputF32,
                seqLen, seqLen, numHeads, numKvHeads, headDim, 0, slidingWindow, s,
                lw.AttnSinksDevice);

            ProjectF32(lw.OQuant, lw.OQuantType, lw.O, _state.AttnOutputF32, _state.NormOutputF32,
                lw.OOutputDim, lw.OInputDim, seqLen);
            if (_currentAdapter is not null) ApplyLoraHighPrecision(layer, "o_proj", _state.AttnOutputF32, _state.NormOutputF32, seqLen);
            if (lw.OBias != 0) _kernels.LaunchBiasAddF32(_state.NormOutputF32, lw.OBias, lw.OOutputDim, seqLen, s);

            _kernels.LaunchAddF32(_state.ResidualF32, _state.NormOutputF32, _state.ResidualF32,
                seqLen * hiddenSize, s);

            RmsNormF32WithWeight(_state.ResidualF32, lw.FfnNormWeight,
                _cpuWeights?.Layers[layer].FfnNormWeight, _state.NormOutputF32,
                hiddenSize, eps, seqLen, s);

            ProjectF32(lw.GateQuant, lw.GateQuantType, lw.Gate, _state.NormOutputF32, _state.FfnGateF32,
                lw.GateOutputDim, lw.GateInputDim, seqLen);
            ProjectF32(lw.UpQuant, lw.UpQuantType, lw.Up, _state.NormOutputF32, _state.FfnUpF32,
                lw.UpOutputDim, lw.UpInputDim, seqLen);
            if (_currentAdapter is not null)
            {
                ApplyLoraHighPrecision(layer, "gate_proj", _state.NormOutputF32, _state.FfnGateF32, seqLen);
                ApplyLoraHighPrecision(layer, "up_proj", _state.NormOutputF32, _state.FfnUpF32, seqLen);
            }
            if (lw.GateBias != 0) _kernels.LaunchBiasAddF32(_state.FfnGateF32, lw.GateBias, lw.GateOutputDim, seqLen, s);
            if (lw.UpBias != 0) _kernels.LaunchBiasAddF32(_state.FfnUpF32, lw.UpBias, lw.UpOutputDim, seqLen, s);

            _kernels.LaunchSwiGLUF32(_state.FfnGateF32, _state.FfnUpF32, _state.SiluOutputF32,
                intermediateSize, seqLen, s);

            ProjectF32(lw.DownQuant, lw.DownQuantType, lw.Down, _state.SiluOutputF32, _state.NormOutputF32,
                lw.DownOutputDim, lw.DownInputDim, seqLen);
            if (_currentAdapter is not null) ApplyLoraHighPrecision(layer, "down_proj", _state.SiluOutputF32, _state.NormOutputF32, seqLen);
            if (lw.DownBias != 0) _kernels.LaunchBiasAddF32(_state.NormOutputF32, lw.DownBias, lw.DownOutputDim, seqLen, s);

            _kernels.LaunchAddF32(_state.ResidualF32, _state.NormOutputF32, _state.ResidualF32,
                seqLen * hiddenSize, s);

            if (layer < numLayers - 1)
            {
                ref readonly var nextLw = ref _weights.Layers[layer + 1];
                RmsNormF32WithWeight(_state.ResidualF32, nextLw.AttnNormWeight,
                    _cpuWeights?.Layers[layer + 1].AttnNormWeight, _state.NormOutputF32,
                    hiddenSize, eps, seqLen, s);
            }
        }

        nint lastHidden = _state.ResidualF32 + (nint)((long)(seqLen - 1) * hiddenSize * sizeof(float));
        RmsNormF32WithWeight(lastHidden, _weights.OutputNormWeight, _cpuWeights?.OutputNormWeight, _state.NormOutputF32,
            hiddenSize, eps, 1, s);

        _stream.Synchronize();

        var shape = new TensorShape(1, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);

        if (_cpuWeights is not null)
        {
            float[] normHost = ArrayPool<float>.Shared.Rent(hiddenSize);
            try
            {
                fixed (float* pNorm = normHost)
                {
                    CudaDriverApi.cuMemcpyDtoH_v2((nint)pNorm, _state.NormOutputF32,
                        (nuint)(hiddenSize * sizeof(float))).ThrowOnError();
                    ProjectCpuLmHead(_cpuWeights.OutputWeight, _cpuWeights.OutputQuantType,
                        pNorm, (float*)result.DataPointer, _cpuWeights.OutputOutputDim,
                        _cpuWeights.OutputInputDim);
                    // #2332: LM-head LoRA on the host logits (the head runs on the CPU here): the shared CPU reference, before any soft-cap
                    if (_currentAdapter is not null && ModelSiteWeights is not null)
                        DotLLM.Models.Architectures.ModelSiteLora.ApplyHead(_currentAdapter, pNorm, (float*)result.DataPointer, 1, hiddenSize, vocabSize, null, ModelSite.HostHeadG(_currentAdapter));
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(normHost);
            }
        }
        else
        {
            // Keep the large LM head on the existing quantized/FP16 projection path:
            // expanding vocab x hidden to F32 would require several GiB of scratch.
            _kernels.LaunchConvertF32ToF16(_state.NormOutputF32, _state.NormOutput, hiddenSize, s);
            Project(_weights.OutputWeightQuant, _weights.OutputQuantType, _weights.OutputWeight,
                _state.NormOutput, _state.LogitsF16,
                _weights.OutputOutputDim, _weights.OutputInputDim, 1);
            _kernels.LaunchConvertF16ToF32(_state.LogitsF16, _state.LogitsF32, vocabSize, s);
            if (_currentAdapter is not null)   // #2332: LM-head LoRA on the raw F32 logits (before any soft-cap)
                ModelSite.ApplyHead(ModelSiteWeights, _state.NormOutputF32, _state.LogitsF32, f16: false, 1, s);
            _stream.Synchronize();
            CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer, _state.LogitsF32,
                (nuint)(vocabSize * sizeof(float))).ThrowOnError();
        }
        return result;
    }

    /// <summary>
    /// Gemma-4 (DiffusionGemma AR) forward — dedicated F32 path mirroring the CPU
    /// <c>TransformerModel.RunGemma4Layer</c> and the Vulkan
    /// <c>RecordGemma4Attention</c>/<c>RecordGemma4Ffn</c>. Cacheless (autoregressive,
    /// single-shot / short-context). Covers per-layer dual head dim/KV/rope, V-from-K
    /// (copy K→V, skip V matmul), per-head QK-norm, weight-less V-norm, attn scale 1.0
    /// (Q pre-scaled by sqrt(headDim) so the kernel's 1/sqrt(headDim) cancels), partial/
    /// dual RoPE, dual parallel dense-GeGLU + MoE-GeGLU FFN with the five norms, the
    /// custom router (1/√H folded into RouterScale), per-expert down scale (folded into
    /// the F32 down bank at load), layer_output_scale, and the final-logit softcap.
    /// </summary>
    private ITensor ForwardGemma4(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
        CudaKvCache? kv = null)
    {
        if (!_kernels.HasGemma4Kernels)
            throw new InvalidOperationException(
                "Gemma4 F32 helper kernels not available. Compile native/kernels/gemma4_f32.cu to "
                + "PTX (native/build.{sh,ps1}) and ensure gemma4_f32.ptx ships under runtimes/.../ptx.");
        if (Config.Moe is not null && !_kernels.HasMoeKernels)
            throw new InvalidOperationException(
                "MoE kernels not available (required for the gemma4 expert path). Compile "
                + "native/kernels/moe_ffn.cu to PTX.");

        _context.MakeCurrent();
        int seqLen = tokenIds.Length;
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int vocabSize = Config.VocabSize;
        float eps = Config.NormEpsilon;
        nint s = _stream.Handle;

        if (_currentAdapter is null) _state.NoteNoActiveAdapter();   // #2131 review: base traffic gives a large adapter's LoRA columns back at this regrow
        _state.EnsureCapacity(seqLen);
        EnsureGemma4Staging(seqLen, hiddenSize);
        _moeScratch ??= new CudaMoeScratch();

        fixed (int* tokenPtr = tokenIds)
            CudaDriverApi.cuMemcpyHtoD_v2(_state.TokenIdsDevice, (nint)tokenPtr,
                (nuint)(seqLen * sizeof(int))).ThrowOnError();
        fixed (int* posPtr = positions)
            CudaDriverApi.cuMemcpyHtoD_v2(_state.PositionsDevice, (nint)posPtr,
                (nuint)(seqLen * sizeof(int))).ThrowOnError();

        // Embedding lookup (× sqrt(hidden) baked into the GGUF EmbeddingScale path
        // — gemma ties + scales the embed). LaunchEmbeddingLookupF32 applies the
        // tok_embd table directly; the sqrt(hidden) scale is applied here.
        _kernels.LaunchEmbeddingLookupF32(
            _weights.TokenEmbedDevice, _weights.TokenEmbedQuantType,
            _state.TokenIdsDevice, _state.HiddenStateF32,
            seqLen, hiddenSize, s);
        bool lateEmb = _currentAdapter is not null && ModelSite.EmbeddingAfterScaleMutant;   // test mutant only: the delta after the scale (wrong)
        if (_currentAdapter is not null && !lateEmb)   // #2332: embedding LoRA on the F32 rows, before any embedding scale (Gemma 4 scales right below)
            ModelSite.ApplyEmbedding(ModelSiteWeights, _state.TokenIdsDevice, _state.HiddenStateF32, hiddenIsF16: false, seqLen, s);
        float embedScale = Config.EmbeddingScale ?? 1.0f;
        if (embedScale != 1.0f)
            _kernels.LaunchScaleInplaceF32(_state.HiddenStateF32, seqLen * hiddenSize, embedScale, s);
        if (lateEmb) ModelSite.ApplyEmbedding(ModelSiteWeights, _state.TokenIdsDevice, _state.HiddenStateF32, hiddenIsF16: false, seqLen, s);

        // Dense-PLE (#734): per-layer inputs built on the host with the exact CPU-oracle code, uploaded layer-major.
        if (Config.PerLayerEmbedding is not null)
            UploadGemma4PleInputs(tokenIds);
        if (Config.NumSharedKvLayers > 0)
            EnsureGemma4SharedKvStash(seqLen);

        int numLayers = DebugMaxLayers switch
        {
            < 0 => 0,
            0 => Config.NumLayers,
            _ => Math.Min(DebugMaxLayers, Config.NumLayers)
        };

        for (int layer = 0; layer < numLayers; layer++)
        {
            ref readonly var lw = ref _weights.Layers[layer];
            var g4 = _weights.Gemma4Layers![layer]!;
            var moeW = _weights.MoeLayers?[layer];

            // ResidualF32 holds the layer input (== HiddenStateF32 at entry).
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.ResidualF32, _state.HiddenStateF32,
                (nuint)((long)seqLen * hiddenSize * sizeof(float)), s).ThrowOnError();

            RunGemma4AttentionF32(layer, in lw, g4, seqLen, eps, s, kv, positions);
            // attn_out = post_attention_norm(O) + residual ; leaves attn_out in HiddenStateF32.
            _kernels.LaunchRmsNormF32(_state.NormOutputF32, g4.PostAttnNorm, _state.NormOutputF32,
                hiddenSize, eps, seqLen, s);
            _kernels.LaunchAddF32(_state.ResidualF32, _state.NormOutputF32, _state.HiddenStateF32,
                seqLen * hiddenSize, s);

            if (moeW is null)
                RunGemma4DenseFfnF32(layer, in lw, g4, seqLen, eps, s);
            else
                RunGemma4FfnF32(layer, in lw, g4, moeW, seqLen, eps, s);
        }

        // Final RMSNorm (last token only) + LM head + softcap.
        nint lastHidden = _state.HiddenStateF32 + (nint)((long)(seqLen - 1) * hiddenSize * sizeof(float));
        RmsNormF32WithWeight(lastHidden, _weights.OutputNormWeight, _cpuWeights?.OutputNormWeight,
            _state.NormOutputF32, hiddenSize, eps, 1, s);

        _stream.Synchronize();

        var shape = new TensorShape(1, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
        float softcap = _gemma4FinalSoftcap;

        if (Config.IsGemma4DensePle && _weights.OutputWeightQuant != 0)
        {
            // Dense variant (#734): F32 LM head on the device, chunked by rows so the dequant scratch (sized for the
            // largest projection) is reused. The tied 262144 x 2560 table on the host would cost ~1 s/token.
            int inDim = _weights.OutputInputDim, outDim = _weights.OutputOutputDim;
            long rowBytes = DotLLM.Cpu.Kernels.Dequantize.RowByteSize(inDim, _weights.OutputQuantType);
            int chunkRows = Math.Max(1, (int)Math.Min((long)Config.IntermediateSize * hiddenSize / inDim, outDim));
            for (int r0 = 0; r0 < outDim; r0 += chunkRows)
            {
                int rows = Math.Min(chunkRows, outDim - r0);
                ProjectF32(_weights.OutputWeightQuant + (nint)(r0 * rowBytes), _weights.OutputQuantType, 0,
                    _state.NormOutputF32, _state.LogitsF32 + (nint)((long)r0 * sizeof(float)), rows, inDim, 1);
            }
            if (_currentAdapter is not null)   // #2332: LM-head LoRA on the raw chunked F32 logits (before the soft-cap)
                ModelSite.ApplyHead(ModelSiteWeights, _state.NormOutputF32, _state.LogitsF32, f16: false, 1, s);
            if (softcap > 0f)
                _kernels.LaunchSoftcapInplaceF32(_state.LogitsF32, vocabSize, softcap, s);
            _stream.Synchronize();
            CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer, _state.LogitsF32,
                (nuint)(vocabSize * sizeof(float))).ThrowOnError();
        }
        else if (_cpuWeights is not null)
        {
            float[] normHost = ArrayPool<float>.Shared.Rent(hiddenSize);
            try
            {
                fixed (float* pNorm = normHost)
                {
                    CudaDriverApi.cuMemcpyDtoH_v2((nint)pNorm, _state.NormOutputF32,
                        (nuint)(hiddenSize * sizeof(float))).ThrowOnError();
                    ProjectCpuLmHead(_cpuWeights.OutputWeight, _cpuWeights.OutputQuantType,
                        pNorm, (float*)result.DataPointer, _cpuWeights.OutputOutputDim,
                        _cpuWeights.OutputInputDim);
                    // #2332: LM-head LoRA on the host logits (the head runs on the CPU here): the shared CPU reference, before any soft-cap
                    if (_currentAdapter is not null && ModelSiteWeights is not null)
                        DotLLM.Models.Architectures.ModelSiteLora.ApplyHead(_currentAdapter, pNorm, (float*)result.DataPointer, 1, hiddenSize, vocabSize, null, ModelSite.HostHeadG(_currentAdapter));
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(normHost);
            }

            // Final-logit soft-capping on the host output: c * tanh(x / c).
            if (softcap > 0f)
            {
                float* logits = (float*)result.DataPointer;
                float inv = 1.0f / softcap;
                for (int i = 0; i < vocabSize; i++)
                    logits[i] = softcap * MathF.Tanh(logits[i] * inv);
            }
        }
        else
        {
            _kernels.LaunchConvertF32ToF16(_state.NormOutputF32, _state.NormOutput, hiddenSize, s);
            Project(_weights.OutputWeightQuant, _weights.OutputQuantType, _weights.OutputWeight,
                _state.NormOutput, _state.LogitsF16,
                _weights.OutputOutputDim, _weights.OutputInputDim, 1);
            _kernels.LaunchConvertF16ToF32(_state.LogitsF16, _state.LogitsF32, vocabSize, s);
            if (_currentAdapter is not null)   // #2332: LM-head LoRA on the raw F32 logits (before any soft-cap)
                ModelSite.ApplyHead(ModelSiteWeights, _state.NormOutputF32, _state.LogitsF32, f16: false, 1, s);
            if (softcap > 0f)
                _kernels.LaunchSoftcapInplaceF32(_state.LogitsF32, vocabSize, softcap, s);
            _stream.Synchronize();
            CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer, _state.LogitsF32,
                (nuint)(vocabSize * sizeof(float))).ThrowOnError();
        }
        return result;
    }

    /// <summary>
    /// Gemma-4 attention (F32). Reads the layer input from <c>ResidualF32</c>,
    /// writes the o_proj output into <c>NormOutputF32</c> (the shared
    /// post-attention norm + residual run in the caller). Per-layer dual head dim /
    /// KV / rope, V-from-K, per-head QK-norm, weight-less V-norm, scale 1.0.
    /// </summary>
    private void RunGemma4AttentionF32(int layer, in CudaLayerWeights lw,
        CudaGemma4LayerWeights g4, int seqLen, float eps, nint s,
        CudaKvCache? kv = null, ReadOnlySpan<int> positions = default)
    {
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int headDim = Config.GetLayerHeadDim(layer);
        int numKvHeads = Config.NumGlobalKvHeads is int gk && Config.IsFullAttentionLayer(layer)
            ? gk : Config.NumKvHeads;
        // Shared-KV (E2B/E4B, #734): trailing layers skip K/V and attend over the donor layer's K/V
        // (same attention kind); the donor stashes its post-rope K / post-norm V for them.
        bool ownKv = Config.LayerHasOwnKv(layer);
        int sharedSlot = Config.IsFullAttentionLayer(layer) ? 1 : 0;
        bool isSharedDonor = Config.NumSharedKvLayers > 0
            && layer == Config.NumLayers - Config.NumSharedKvLayers - (Config.IsFullAttentionLayer(layer) ? 1 : 2);

        // attn_norm(input) → NormOutputF32
        _kernels.LaunchRmsNormF32(_state.ResidualF32, g4.AttnNorm, _state.NormOutputF32,
            hiddenSize, eps, seqLen, s);

        // Q, K projections (raw — K captured before k-norm/rope for V-from-K).
        ProjectF32Gemma4(lw.QQuant, lw.QQuantType, lw.Q, _state.NormOutputF32, _state.QF32,
            lw.QOutputDim, lw.QInputDim, seqLen);
        if (ownKv)
            ProjectF32Gemma4(lw.KQuant, lw.KQuantType, lw.K, _state.NormOutputF32, _state.KF32,
                lw.KOutputDim, lw.KInputDim, seqLen);

        // V branch: V-from-K (global, V-less) copies the raw K projection into V;
        // else V = wv · normIn.
        if (!ownKv)
        {
            // No K/V projections on a shared-KV layer.
        }
        else if (g4.VFromK)
        {
            long kvBytes = (long)seqLen * numKvHeads * headDim * sizeof(float);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.VF32, _state.KF32, (nuint)kvBytes, s).ThrowOnError();
        }
        else
        {
            ProjectF32Gemma4(lw.VQuant, lw.VQuantType, lw.V, _state.NormOutputF32, _state.VF32,
                lw.VOutputDim, lw.VInputDim, seqLen);
        }

        // LoRA delta (q/k/v, #2159): after the base projections, BEFORE the per-head norms / RoPE, on the true F32 activation (not the Q8_0 round-trip copy the base GEMM read).
        // The V-from-K copy above already ran, so a V-less global layer's V is the RAW K projection (the k_proj delta does not reach V, as on the CPU); there is no v_proj site on
        // such a layer and no k/v site on a shared-KV layer.
        if (_currentAdapter is not null)
        {
            Gemma4LoraSite(layer, "q_proj", _state.NormOutputF32, _state.QF32, seqLen);
            if (ownKv)
            {
                Gemma4LoraSite(layer, "k_proj", _state.NormOutputF32, _state.KF32, seqLen);
                if (!g4.VFromK)
                    Gemma4LoraSite(layer, "v_proj", _state.NormOutputF32, _state.VF32, seqLen);
            }
        }

        // Per-head Q/K RMSNorm (× learned weight); weight-less V RMSNorm (unit gamma).
        _kernels.LaunchPerHeadRmsNormF32(_state.QF32, g4.QNorm, eps, numHeads, headDim, seqLen, s);
        if (ownKv)
        {
            _kernels.LaunchPerHeadRmsNormF32(_state.KF32, g4.KNorm, eps, numKvHeads, headDim, seqLen, s);
            _kernels.LaunchRmsNormWeightlessF32(_state.VF32, _state.VF32, headDim, eps,
                seqLen * numKvHeads, s);
        }

        // RoPE on Q and K (V not roped). Global layers: partial NeoX (pair (i, i+headDim/2),
        // freq base over the full head dim). Sliding layers: full NeoX rotation.
        if (Config.IsFullAttentionLayer(layer) && _gemma4GlobalRotatedPairs > 0
            && Config.GlobalHeadDim is int)
        {
            // Shared-KV layers rotate Q only; rotate one (stale, never read) K head to keep the kernel contract.
            _kernels.LaunchRoPEF32PartialNeoX(_state.QF32, _state.KF32, _state.PositionsDevice,
                seqLen, numHeads, ownKv ? numKvHeads : 1, headDim, _gemma4GlobalRotatedPairs,
                _gemma4GlobalRopeTheta, s);
        }
        else
        {
            // Sliding layers use the primary (sliding) rope schedule, full NeoX.
            _kernels.LaunchRoPEF32(_state.QF32, _state.KF32, _state.PositionsDevice,
                seqLen, numHeads, ownKv ? numKvHeads : 1, headDim, _ropeDim, _ropeTheta,
                CudaKernels.ToCudaRopeType(RoPEType.NeoX), s);
        }

        // Cacheless shared-KV donor stash: capture this donor layer's post-rope K / post-norm V.
        if (ownKv && isSharedDonor)
        {
            long stashBytes = (long)seqLen * numKvHeads * headDim * sizeof(float);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_gemma4StashK[sharedSlot], _state.KF32, (nuint)stashBytes, s).ThrowOnError();
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_gemma4StashV[sharedSlot], _state.VF32, (nuint)stashBytes, s).ThrowOnError();
        }

        // Attention scale = 1.0 (q/k-norm make Q,K unit). The F32 attention kernel
        // hardcodes 1/sqrt(headDim); pre-scale Q by sqrt(headDim) so it cancels.
        _kernels.LaunchScaleInplaceF32(_state.QF32, seqLen * numHeads * headDim,
            MathF.Sqrt((float)headDim), s);

        int slidingWindow = GetGemmaLayerSlidingWindow(layer);
        // lw.AttnSinksDevice (#365) is 0 for Gemma-4 (no attn_sinks.weight tensor); passed for
        // the same defensive reason as the high-precision path's sibling call.
        nint attnK = ownKv ? _state.KF32 : _gemma4StashK[sharedSlot];
        nint attnV = ownKv ? _state.VF32 : _gemma4StashV[sharedSlot];
        int seqKv = seqLen, posOffset = 0;
        if (kv is not null)
        {
            // Cached path (dense variant): write this layer's new rows (F32 -> F16) into the per-layer-strided
            // CudaKvCache, then expand the cached rows of the K/V SOURCE layer (own layer, or the donor for a
            // shared-KV layer) back to F32 for the F32 attention kernel.
            int kvStride = numKvHeads * headDim;
            if (ownKv)
            {
                EnsureGemma4KvTmp((long)seqLen * kvStride * sizeof(ushort));
                _kernels.LaunchConvertF32ToF16(_state.KF32, _gemma4KvTmpK16, seqLen * kvStride, s);
                _kernels.LaunchConvertF32ToF16(_state.VF32, _gemma4KvTmpV16, seqLen * kvStride, s);
                kv.UpdateDevice(_gemma4KvTmpK16, _gemma4KvTmpV16, positions, seqLen, layer, s);
            }
            int srcLayer = ownKv ? layer : Config.SharedKvDonorLayer(layer);
            seqKv = kv.CurrentLength;
            posOffset = positions[0];
            EnsureGemma4KvRead((long)seqKv * kvStride * sizeof(float));
            _kernels.LaunchConvertF16ToF32(kv.GetKeysPtr(srcLayer), _gemma4KvReadK, seqKv * kvStride, s);
            _kernels.LaunchConvertF16ToF32(kv.GetValuesPtr(srcLayer), _gemma4KvReadV, seqKv * kvStride, s);
            attnK = _gemma4KvReadK;
            attnV = _gemma4KvReadV;
        }
        _kernels.LaunchAttentionF32(_state.QF32, attnK, attnV, _state.AttnOutputF32,
            seqLen, seqKv, numHeads, numKvHeads, headDim, posOffset, slidingWindow, s,
            lw.AttnSinksDevice);

        // o_proj → NormOutputF32.
        ProjectF32Gemma4(lw.OQuant, lw.OQuantType, lw.O, _state.AttnOutputF32, _state.NormOutputF32,
            lw.OOutputDim, lw.OInputDim, seqLen);
        if (_currentAdapter is not null)   // LoRA delta (o_proj, #2159), before the shared post-attention norm
            Gemma4LoraSite(layer, "o_proj", _state.AttnOutputF32, _state.NormOutputF32, seqLen);
    }

    private void EnsureGemma4KvTmp(long bytes)
    {
        if (_gemma4KvTmpCapacityBytes >= bytes) return;
        if (_gemma4KvTmpK16 != 0) CudaDriverApi.cuMemFree_v2(_gemma4KvTmpK16);
        if (_gemma4KvTmpV16 != 0) CudaDriverApi.cuMemFree_v2(_gemma4KvTmpV16);
        CudaDriverApi.cuMemAlloc_v2(out _gemma4KvTmpK16, (nuint)bytes).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out _gemma4KvTmpV16, (nuint)bytes).ThrowOnError();
        _gemma4KvTmpCapacityBytes = bytes;
    }

    private void EnsureGemma4KvRead(long bytes)
    {
        if (_gemma4KvReadCapacityBytes >= bytes) return;
        long grown = Math.Max(bytes, _gemma4KvReadCapacityBytes * 2);
        if (_gemma4KvReadK != 0) CudaDriverApi.cuMemFree_v2(_gemma4KvReadK);
        if (_gemma4KvReadV != 0) CudaDriverApi.cuMemFree_v2(_gemma4KvReadV);
        CudaDriverApi.cuMemAlloc_v2(out _gemma4KvReadK, (nuint)grown).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out _gemma4KvReadV, (nuint)grown).ThrowOnError();
        _gemma4KvReadCapacityBytes = grown;
    }

    /// <summary>Builds the Gemma-4 PLE per-layer inputs on the host and uploads them layer-major to the device.</summary>
    private void UploadGemma4PleInputs(ReadOnlySpan<int> tokenIds)
    {
        if (_cpuWeights is null)
            throw new InvalidOperationException("Gemma-4 PLE needs the retained host weights.");
        float[] data = DotLLM.Models.Architectures.Gemma4PerLayerInputs.ComputeLayerMajor(_cpuWeights, Config, tokenIds);
        long bytes = (long)data.Length * sizeof(float);
        if (_gemma4PleCapacityBytes < bytes)
        {
            if (_gemma4PleDevice != 0) CudaDriverApi.cuMemFree_v2(_gemma4PleDevice);
            CudaDriverApi.cuMemAlloc_v2(out _gemma4PleDevice, (nuint)bytes).ThrowOnError();
            _gemma4PleCapacityBytes = bytes;
        }
        fixed (float* p = data)
            CudaDriverApi.cuMemcpyHtoD_v2(_gemma4PleDevice, (nint)p, (nuint)bytes).ThrowOnError();
    }

    /// <summary>Lazily (re)allocates the cacheless shared-KV donor stash for <paramref name="seqLen"/> rows.</summary>
    private void EnsureGemma4SharedKvStash(int seqLen)
    {
        int maxKvStride = Math.Max(
            Config.NumKvHeads * Config.HeadDim,
            (Config.NumGlobalKvHeads ?? Config.NumKvHeads) * (Config.GlobalHeadDim ?? Config.HeadDim));
        long bytes = (long)seqLen * maxKvStride * sizeof(float);
        if (_gemma4StashCapacityBytes >= bytes) return;
        for (int i = 0; i < 2; i++)
        {
            if (_gemma4StashK[i] != 0) CudaDriverApi.cuMemFree_v2(_gemma4StashK[i]);
            if (_gemma4StashV[i] != 0) CudaDriverApi.cuMemFree_v2(_gemma4StashV[i]);
            CudaDriverApi.cuMemAlloc_v2(out _gemma4StashK[i], (nuint)bytes).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out _gemma4StashV[i], (nuint)bytes).ThrowOnError();
        }
        _gemma4StashCapacityBytes = bytes;
    }

    /// <summary>
    /// Gemma-4 DENSE-only FFN (E2B/E4B, issue #734). Reads attn_out from <c>HiddenStateF32</c>:
    /// cur = rms(down(geglu(gate·n, up·n)))·post_ffw_norm + attn_out, then the PLE gated injection, then
    /// layer_output_scale. Mirrors CPU <c>RunGemma4Layer</c> (dense-only else branch + InjectLayer).
    /// </summary>
    private void RunGemma4DenseFfnF32(int layer, in CudaLayerWeights lw,
        CudaGemma4LayerWeights g4, int seqLen, float eps, nint s)
    {
        int hiddenSize = Config.HiddenSize;
        int denseInterm = lw.GateOutputDim;

        _kernels.LaunchRmsNormF32(_state.HiddenStateF32, g4.FfnNorm, _state.NormOutputF32,
            hiddenSize, eps, seqLen, s);
        ProjectF32Gemma4(lw.GateQuant, lw.GateQuantType, lw.Gate, _state.NormOutputF32, _state.FfnGateF32,
            lw.GateOutputDim, lw.GateInputDim, seqLen);
        ProjectF32Gemma4(lw.UpQuant, lw.UpQuantType, lw.Up, _state.NormOutputF32, _state.FfnUpF32,
            lw.UpOutputDim, lw.UpInputDim, seqLen);
        if (_currentAdapter is not null)   // LoRA deltas of the dense (shared) branch (#2159), before the GeGLU, as on the CPU Gemma4DenseFfn
        {
            Gemma4LoraSite(layer, "gate_proj", _state.NormOutputF32, _state.FfnGateF32, seqLen);
            Gemma4LoraSite(layer, "up_proj", _state.NormOutputF32, _state.FfnUpF32, seqLen);
        }
        _kernels.LaunchGeGLUTanhF32(_state.FfnGateF32, _state.FfnUpF32, _state.SiluOutputF32,
            denseInterm, seqLen, s);
        ProjectF32Gemma4(lw.DownQuant, lw.DownQuantType, lw.Down, _state.SiluOutputF32, _gemma4DenseF32,
            lw.DownOutputDim, lw.DownInputDim, seqLen);
        if (_currentAdapter is not null)
            Gemma4LoraSite(layer, "down_proj", _state.SiluOutputF32, _gemma4DenseF32, seqLen);
        _kernels.LaunchRmsNormF32(_gemma4DenseF32, g4.PostFfwNorm, _gemma4DenseF32,
            hiddenSize, eps, seqLen, s);
        _kernels.LaunchAddF32(_state.HiddenStateF32, _gemma4DenseF32, _state.HiddenStateF32,
            seqLen * hiddenSize, s);

        // ── PLE injection (after the FFN residual, before layer_output_scale) ──
        if (g4.PleGate != 0)
        {
            int pleDim = g4.PleDim;
            // gate = inp_gate · hidden  → FfnGateF32 [seq, pleDim]
            CudaGemm.LinearF32(_cublas.Handle, _state.HiddenStateF32, g4.PleGate, _state.FfnGateF32,
                seqLen, hiddenSize, pleDim, s);
            // g = gelu_tanh(gate) * perLayerInput[layer]  → SiluOutputF32
            nint slice = _gemma4PleDevice + (nint)((long)layer * seqLen * pleDim * sizeof(float));
            _kernels.LaunchGeGLUTanhF32(_state.FfnGateF32, slice, _state.SiluOutputF32, pleDim, seqLen, s);
            // p = post_norm(proj · g); hidden += p
            CudaGemm.LinearF32(_cublas.Handle, _state.SiluOutputF32, g4.PleProj, _state.NormOutputF32,
                seqLen, pleDim, hiddenSize, s);
            _kernels.LaunchRmsNormF32(_state.NormOutputF32, g4.PlePostNorm, _state.NormOutputF32,
                hiddenSize, eps, seqLen, s);
            _kernels.LaunchAddF32(_state.HiddenStateF32, _state.NormOutputF32, _state.HiddenStateF32,
                seqLen * hiddenSize, s);
        }

        if (g4.LayerOutputScale != 1.0f)
            _kernels.LaunchScaleInplaceF32(_state.HiddenStateF32, seqLen * hiddenSize,
                g4.LayerOutputScale, s);
    }

    /// <summary>
    /// Gemma-4 dual parallel FFN (F32). Reads attn_out from <c>HiddenStateF32</c>;
    /// runs the dense GeGLU branch and the MoE GeGLU branch, combines them
    /// (rms(dense+moe)·post_ffw_norm + attn_out), then applies layer_output_scale.
    /// Leaves the layer output in <c>HiddenStateF32</c>.
    /// </summary>
    private void RunGemma4FfnF32(int layer, in CudaLayerWeights lw,
        CudaGemma4LayerWeights g4, CudaMoeLayerWeights moeW, int seqLen, float eps, nint s)
    {
        int hiddenSize = Config.HiddenSize;
        int denseInterm = lw.GateOutputDim; // dense ("shared expert") FF width

        // ── Dense branch → Gemma4DenseF32 ──
        // cur_mlp = rms(attn_out)*ffn_norm ; geglu(gate, up) ; down ; rms*post_ffw_norm_1
        _kernels.LaunchRmsNormF32(_state.HiddenStateF32, g4.FfnNorm, _state.NormOutputF32,
            hiddenSize, eps, seqLen, s);
        ProjectF32Gemma4(lw.GateQuant, lw.GateQuantType, lw.Gate, _state.NormOutputF32, _state.FfnGateF32,
            lw.GateOutputDim, lw.GateInputDim, seqLen);
        ProjectF32Gemma4(lw.UpQuant, lw.UpQuantType, lw.Up, _state.NormOutputF32, _state.FfnUpF32,
            lw.UpOutputDim, lw.UpInputDim, seqLen);
        if (_currentAdapter is not null)   // LoRA deltas of the dense (shared) branch (#2159), before the GeGLU, as on the CPU Gemma4DenseFfn
        {
            Gemma4LoraSite(layer, "gate_proj", _state.NormOutputF32, _state.FfnGateF32, seqLen);
            Gemma4LoraSite(layer, "up_proj", _state.NormOutputF32, _state.FfnUpF32, seqLen);
        }
        _kernels.LaunchGeGLUTanhF32(_state.FfnGateF32, _state.FfnUpF32, _state.SiluOutputF32,
            denseInterm, seqLen, s);
        ProjectF32Gemma4(lw.DownQuant, lw.DownQuantType, lw.Down, _state.SiluOutputF32, _gemma4DenseF32,
            lw.DownOutputDim, lw.DownInputDim, seqLen);
        if (_currentAdapter is not null)
            Gemma4LoraSite(layer, "down_proj", _state.SiluOutputF32, _gemma4DenseF32, seqLen);
        _kernels.LaunchRmsNormF32(_gemma4DenseF32, g4.PostFfwNorm1, _gemma4DenseF32,
            hiddenSize, eps, seqLen, s);

        // ── MoE branch → Gemma4MoeF32 ──
        // Expert input = rms(attn_out)*pre_ffw_norm_2 (into the shared MoE staging buffer).
        _kernels.LaunchRmsNormF32(_state.HiddenStateF32, g4.PreFfwNorm2, _moeStagingInF32,
            hiddenSize, eps, seqLen, s);
        // Custom-router input = rms(attn_out)*RouterScale (RouterScale carries 1/√H).
        _kernels.LaunchRmsNormF32(_state.HiddenStateF32, g4.RouterScaleDevice, _gemma4RouterInF32,
            hiddenSize, eps, seqLen, s);
        // Gemma-4 MoE: custom router (separate router input) + GeGLU experts +
        // per-expert down scale (pre-folded into the F32 down bank) + renorm clamp.
        CudaGemma4Ffn.ForwardMoe(
            expertInF32: _moeStagingInF32,
            routerInF32: _gemma4RouterInF32,
            outputF32: _gemma4MoeF32,
            seqLen: seqLen,
            weights: moeW,
            scratch: _moeScratch!,
            cublasHandle: _cublas.Handle,
            kernels: _kernels,
            stream: s);
        _kernels.LaunchRmsNormF32(_gemma4MoeF32, g4.PostFfwNorm2, _gemma4MoeF32,
            hiddenSize, eps, seqLen, s);

        // ── Combine: cur = rms(dense + moe)*post_ffw_norm + attn_out, then ×layer_output_scale ──
        _kernels.LaunchAddF32(_gemma4DenseF32, _gemma4MoeF32, _state.NormOutputF32,
            seqLen * hiddenSize, s);
        _kernels.LaunchRmsNormF32(_state.NormOutputF32, g4.PostFfwNorm, _state.NormOutputF32,
            hiddenSize, eps, seqLen, s);
        _kernels.LaunchAddF32(_state.HiddenStateF32, _state.NormOutputF32, _state.HiddenStateF32,
            seqLen * hiddenSize, s);
        if (g4.LayerOutputScale != 1.0f)
            _kernels.LaunchScaleInplaceF32(_state.HiddenStateF32, seqLen * hiddenSize,
                g4.LayerOutputScale, s);
    }

    /// <summary>
    /// Composite hosts (multi-GPU pipeline, CPU+CUDA hybrid, Vulkan+CUDA hybrid) drive their own
    /// generic FP16 layer loops, which have no Gemma ops; loading Gemma 1/2 through them would
    /// silently produce wrong logits. Refuse loudly instead.
    /// </summary>
    /// <param name="config">Model configuration.</param>
    /// <param name="host">Host name for the message.</param>
    /// <param name="allowFoldedGraniteScalars">The host applies a Granite attention multiplier that folds into RoPE
    /// (<see cref="ModelConfig.GraniteScalarsFoldIntoRope"/>, TwIL-8B) on every layer it runs (#1851).</param>
    /// <param name="allowMuseGlimmer">The host implements the Muse Glimmer body (gate, sandwich norms, embedding norm, NoPE layers, scale-then-softcap head) on every layer it runs (#2424).</param>
    internal static void RejectGemmaForCompositeHost(ModelConfig config, string host, bool allowFoldedGraniteScalars = false, bool allowMuseGlimmer = false)
    {
        if (allowMuseGlimmer && config.MuseGlimmer is not null) return;   // #2424: HybridTransformerModel implements the Muse body on both halves
        bool graniteScalars = config.HasGraniteScalars && !(allowFoldedGraniteScalars && config.GraniteScalarsFoldIntoRope);
        if (UsesF32DenseForward(config) || graniteScalars || config.QkNormWholeProjection
            || config.NoRopeLayers is { Count: > 0 })
            throw new NotSupportedException(
                $"{config.Architecture} (GGUF 'gemma'/'gemma2'/'gemma3'/'granite'/'smollm3'/'olmo2'/'olmoe') is not supported by {host}: its layer loop has no "
                + "GeGLU / embedding scale / post-norms / QK-norm / whole-projection QK-norm / NoPE layers / dual RoPE / soft-capping / Granite residual, attention "
                + "and logit scalars. Use CudaTransformerModel (single GPU, FP32 dense forward), the CPU backend, or Vulkan.");
    }

    /// <summary>
    /// Models served by the dedicated FP32-activation dense forward (<c>ForwardGemmaF32</c>): the Gemma family and
    /// dense Granite. The generic FP16 layer loop (fused add+RMSNorm kernels, CUDA-graph capture) implements none of
    /// their extra ops (Granite residual / attention / logit scalars) and Gemma residual stream overflows FP16.
    /// </summary>
    internal static bool UsesF32DenseForward(ModelConfig config)
        => IsGemmaDenseFamily(config)
           // Dense Granite whose only scalar is the attention multiplier (TwIL-8B / Granite-4.2: embedding, residual and
           // logit scalars are 1) runs the generic FP16 loop with the score scale folded into RoPE (CudaWeights).
           || (config.Architecture == Architecture.Granite && !config.GraniteScalarsFoldIntoRope)
           || config.Architecture == Architecture.Olmo2
           // SmolLM3 NoPE layers (skipped RoPE) are only implemented in this forward.
           || config.Architecture == Architecture.SmolLM3;

    /// <summary>
    /// Architectures CUDA cannot honour: refuse at load with an actionable message instead of silently running a
    /// path that lacks the model ops. GraniteMoe: the generic CUDA MoE layer loop has no Granite scalars.
    /// </summary>
    internal static void RejectUnsupportedArchitecture(ModelConfig config)
    {
        if (config.Architecture == Architecture.Qwen4Exp)
            throw new NotSupportedException("Qwen4Exp does not run on the plain CudaTransformerModel (4-stream gated residual, QSA indexer, n-gram branch); CudaModelLoader.CreateFromGguf routes it to its own host (CudaQwen3MoeHybridTransformerModel in Qwen4Exp mode, #2168).");
        if (config.Architecture == Architecture.MiMoV2)
            throw new NotSupportedException(ModelConfig.MiMoV2UnsupportedMessage("CUDA"));
        if (config.Architecture == Architecture.Glm4Moe)
            throw new NotSupportedException(ModelConfig.Glm4MoeUnsupportedMessage("CUDA"));
        if (config.Architecture == Architecture.Ricursive)
            throw new NotSupportedException(RicursiveConfig.UnsupportedMessage("CUDA"));
        if (config.Architecture == Architecture.NemoChonk)
            throw new NotSupportedException(NemoChonkConfig.UnsupportedMessage("CUDA"));
        if (config.Architecture == Architecture.Mellum)
            throw new NotSupportedException(ModelConfig.MellumUnsupportedMessage("CUDA"));
        if (config.Architecture == Architecture.Olala)
            throw new NotSupportedException(
                "The olala architecture (OVHcloud Olala) cannot run on the generic CudaTransformerModel: it has Mamba-3 MIMO and differential-TPA mixers, "
                + "a geodesic residual and a latent sigmoid-router MoE. It runs through CudaModelLoader.CreateFromGguf (CudaOlalaTransformerModel, issue #1984).");
        if (config.Architecture == Architecture.Inkling2)
            throw new NotSupportedException("The inkling2 architecture is not run by the generic CUDA transformer: load it through CudaModelLoader.CreateFromGguf, which routes it to CudaInkling2TransformerModel "
                                            + "(text prefill + decode with runtime LoRA, issue #2165). Loading it through the generic path would silently run a different model.");
        if (config.Architecture == Architecture.GraniteMoe)
            throw new NotSupportedException(
                "Architecture GraniteMoe (Granite-3.x MoE, GGUF granitemoe) is not supported on the CUDA backend: the "
                + "routed-MoE layer loop does not implement the Granite embedding / attention / residual / logit scalars, so "
                + "it would silently produce wrong logits. Dense Granite (granite) is supported on CUDA; use the Vulkan or "
                + "CPU backend for granitemoe. Tracked in https://github.com/jamesburton/dotLLM/issues/764.");
    }

    /// <summary>
    /// Gemma 1 / CodeGemma, Gemma 2 and Gemma 3 — the dense Gemma family served by the dedicated
    /// <c>ForwardGemmaF32</c> path (Gemma 4 / DiffusionGemma have their own MoE forward).
    /// </summary>
    internal static bool IsGemmaDenseFamily(ModelConfig config)
        => config.Architecture is Architecture.Gemma or Architecture.Gemma2 or Architecture.Gemma3;

    /// <summary>
    /// Builds the Gemma-3 global-layer inverse-frequency table (<c>1/(theta_g^(2i/d) * linearScale)</c>), the
    /// device-side equivalent of the CPU global cos/sin table (llama.cpp: global layers use freq_base and
    /// freq_scale = 1/factor, windowed layers freq_base_swa and scale 1). No-op for Gemma 1/2.
    /// </summary>
    private void UploadGemma3GlobalRope(ModelConfig config)
    {
        if (config.Architecture != Architecture.Gemma3 || config.GlobalRoPEConfig is not RoPEConfig g)
            return;
        int dim = g.DimensionCount > 0 ? g.DimensionCount : config.HeadDim;
        if (dim != _ropeDim)
            throw new NotSupportedException(
                $"Gemma-3 local/global RoPE rotate different dim counts ({_ropeDim} vs {dim}); not implemented on CUDA.");
        float lin = g.ScalingType == RoPEScalingType.Linear && g.ScalingFactor > 1f ? g.ScalingFactor : 1f;
        var inv = new float[dim / 2];
        for (int i = 0; i < inv.Length; i++)
            inv[i] = 1.0f / (MathF.Pow(g.Theta, 2.0f * i / dim) * lin);
        _context.MakeCurrent();
        CudaDriverApi.cuMemAlloc_v2(out _gemma3GlobalInvFreq, (nuint)((long)inv.Length * sizeof(float))).ThrowOnError();
        fixed (float* src = inv)
            CudaDriverApi.cuMemcpyHtoD_v2(_gemma3GlobalInvFreq, (nint)src, (nuint)((long)inv.Length * sizeof(float))).ThrowOnError();
    }

    /// <summary>Uploads the per-layer and output norm gains as F32 device vectors (Gemma family).</summary>
    private void UploadGemmaNorms(TransformerWeights cpuWeights)
    {
        _context.MakeCurrent();
        nint Up(float[]? v)
        {
            if (v is null) return 0;
            CudaDriverApi.cuMemAlloc_v2(out nint p, (nuint)((long)v.Length * sizeof(float))).ThrowOnError();
            fixed (float* src = v)
                CudaDriverApi.cuMemcpyHtoD_v2(p, (nint)src, (nuint)((long)v.Length * sizeof(float))).ThrowOnError();
            return p;
        }

        var sets = new GemmaNormSet[Config.NumLayers];
        for (int l = 0; l < sets.Length; l++)
        {
            ref readonly var lw = ref cpuWeights.Layers[l];
            sets[l] = new GemmaNormSet(Up(lw.AttnNormWeight), Up(lw.PostAttnNormWeight),
                Up(lw.FfnNormWeight), Up(lw.PostFfnNormWeight), Up(lw.QNormWeight), Up(lw.KNormWeight));
        }
        _gemmaNorms = sets;
        _gemmaOutputNormF32 = Up(cpuWeights.OutputNormWeight);
    }

    /// <summary>
    /// Gemma 1 / CodeGemma / Gemma 2 forward (llama.cpp <c>gemma</c> / <c>gemma2</c> graph), FP32
    /// activations with an FP16 KV cache. Mirrors <c>TransformerModel</c>'s Gemma handling:
    /// <c>sqrt(hidden)</c> embedding scale, plain-gain RMSNorm (the GGUF bakes <c>1+w</c>), NeoX RoPE,
    /// per-layer sliding window, <c>query_pre_attn_scalar</c> score scale + attention soft-cap (both
    /// folded into <c>attention_f32</c>), GeGLU FFN, post-attention / post-FFN norms before each
    /// residual add (Gemma 2), tied LM head and the final-logit soft-cap.
    /// </summary>
    /// <remarks>
    /// <b>Attention reads F32.</b> The cache stores FP16 (shared <see cref="CudaKvCache"/>), so each
    /// layer converts the live <c>[kvLen, kvStride]</c> region to F32 scratch before the F32 kernel —
    /// a bandwidth cost of <c>kvLen * kvStride * 6</c> bytes/layer/step, deliberately accepted over a
    /// second cache type so rollback / prefix / host-staging machinery keeps working unchanged.
    /// <b>Logits</b> are produced by the shared FP16 LM-head projection, as for every other CUDA model.
    /// </remarks>
    private ITensor ForwardGemmaF32(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                                    int deviceId, IKvCache? kvCache)
    {
        if (!_kernels.HasGemma4Kernels)
            throw new InvalidOperationException(
                "Gemma F32 helper kernels not available. Compile native/kernels/gemma4_f32.cu to "
                + "PTX (native/build.{sh,ps1}) and ensure gemma4_f32.ptx ships under runtimes/.../ptx.");
        if (_gemmaNorms is null)
            throw new InvalidOperationException("CUDA Gemma norm gains were not uploaded.");

        CudaKvCache? cache = null;
        if (kvCache is not null)
        {
            cache = kvCache as CudaKvCache
                ?? throw new NotSupportedException(
                    $"The CUDA Gemma forward supports only the standard {nameof(CudaKvCache)} (got {kvCache.GetType().Name}); "
                    + "quantized / paged KV caches are not wired for Gemma on CUDA.");
        }

        int seqLen = tokenIds.Length;
        if (seqLen == 0 || positions.Length != seqLen)
            throw new ArgumentException("tokenIds and positions must be non-empty and equal length.");
        int startPos = positions[0];
        for (int i = 1; i < seqLen; i++)
            if (positions[i] != startPos + i)
                throw new NotSupportedException("The CUDA Gemma forward requires contiguous ascending positions.");
        if (cache is null && startPos != 0)
            throw new NotSupportedException("Cacheless CUDA Gemma forward must start at position 0.");
        int kvLen = startPos + seqLen;

        _context.MakeCurrent();
        // Gemma 2 and Gemma 3 share the four-norm layout (post-attn / post-FFN norms before each residual add).
        bool gemma2 = Config.Architecture is Architecture.Gemma2 or Architecture.Gemma3 or Architecture.Olmo2;
        // OLMo 2: NO pre-attention / pre-FFN norm (the sublayers read the raw residual stream); whole-projection QK-norm.
        bool postNormOnly = Config.Architecture == Architecture.Olmo2;
        bool qkWhole = Config.QkNormWholeProjection;
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        int intermediate = Config.IntermediateSize;
        int vocabSize = Config.VocabSize;
        int kvStride = numKvHeads * headDim;
        float eps = Config.NormEpsilon;
        nint s = _stream.Handle;

        // Granite attention_multiplier / Gemma query_pre_attn_scalar; 0 keeps the kernel default 1/sqrt(head_dim).
        float scoreScale = Config.AttentionScale is not null || Config.QueryPreAttnScalar is not null
            ? Config.AttentionScoreScale(headDim) : 0f;
        float residualScale = Config.ResidualScale ?? 1.0f;
        float logitScale = Config.LogitScale ?? 1.0f;
        bool geglu = Config.ActivationFunction == ActivationFunction.GELUTanh;
        float attnSoftcap = Config.AttnLogitSoftcap ?? 0f;
        float finalSoftcap = Config.FinalLogitSoftcap ?? 0f;

        if (_currentAdapter is null) _state.NoteNoActiveAdapter();   // #2131 review: base traffic gives a large adapter's LoRA columns back at this regrow
        _state.EnsureCapacity(seqLen);
        if (cache is not null)
            EnsureGemmaKvScratch((long)kvLen * kvStride);

        fixed (int* tokenPtr = tokenIds)
            CudaDriverApi.cuMemcpyHtoD_v2(_state.TokenIdsDevice, (nint)tokenPtr,
                (nuint)(seqLen * sizeof(int))).ThrowOnError();
        fixed (int* posPtr = positions)
            CudaDriverApi.cuMemcpyHtoD_v2(_state.PositionsDevice, (nint)posPtr,
                (nuint)(seqLen * sizeof(int))).ThrowOnError();

        // Embedding lookup → F32, then × sqrt(hidden). ResidualF32 is the residual stream.
        _kernels.LaunchEmbeddingLookupF32(
            _weights.TokenEmbedDevice, _weights.TokenEmbedQuantType,
            _state.TokenIdsDevice, _state.ResidualF32,
            seqLen, hiddenSize, s);
        bool lateEmb = _currentAdapter is not null && ModelSite.EmbeddingAfterScaleMutant;   // test mutant only: the delta after the scale (wrong)
        if (_currentAdapter is not null && !lateEmb)   // #2332: embedding LoRA, before the sqrt(hidden) embedding scale
            ModelSite.ApplyEmbedding(ModelSiteWeights, _state.TokenIdsDevice, _state.ResidualF32, hiddenIsF16: false, seqLen, s);
        float embedScale = Config.EmbeddingScale ?? 1.0f;
        if (embedScale != 1.0f)
            _kernels.LaunchScaleInplaceF32(_state.ResidualF32, seqLen * hiddenSize, embedScale, s);
        if (lateEmb) ModelSite.ApplyEmbedding(ModelSiteWeights, _state.TokenIdsDevice, _state.ResidualF32, hiddenIsF16: false, seqLen, s);

        for (int layer = 0; layer < Config.NumLayers; layer++)
        {
            ref readonly var lw = ref _weights.Layers[layer];
            var norms = _gemmaNorms[layer];

            // ── attention ──
            if (postNormOnly)
                CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.NormOutputF32, _state.ResidualF32,
                    (nuint)((long)seqLen * hiddenSize * sizeof(float)), s).ThrowOnError();
            else
                _kernels.LaunchRmsNormF32(_state.ResidualF32, norms.AttnNorm, _state.NormOutputF32,
                    hiddenSize, eps, seqLen, s);
            ProjectF32(lw.QQuant, lw.QQuantType, lw.Q, _state.NormOutputF32, _state.QF32,
                lw.QOutputDim, lw.QInputDim, seqLen);
            ProjectF32(lw.KQuant, lw.KQuantType, lw.K, _state.NormOutputF32, _state.KF32,
                lw.KOutputDim, lw.KInputDim, seqLen);
            ProjectF32(lw.VQuant, lw.VQuantType, lw.V, _state.NormOutputF32, _state.VF32,
                lw.VOutputDim, lw.VInputDim, seqLen);
            // LoRA (#2160): delta joins each projection output before the Gemma 3 / OLMo 2 QK-norm and RoPE, as on the CPU.
            if (_currentAdapter is not null)
            {
                ApplyLoraF32(layer, "q_proj", _state.NormOutputF32, _state.QF32, seqLen);
                ApplyLoraF32(layer, "k_proj", _state.NormOutputF32, _state.KF32, seqLen);
                ApplyLoraF32(layer, "v_proj", _state.NormOutputF32, _state.VF32, seqLen);
            }

            // Gemma 3 per-head Q/K RMSNorm (gain [headDim], (1+w) baked) before RoPE; norms.QNorm is 0 otherwise.
            // qkWhole (OLMo 2): one norm over the whole [n_heads*head_dim] / [n_kv_heads*head_dim] projection row.
            if (norms.QNorm != 0)
                _kernels.LaunchRmsNormF32(_state.QF32, norms.QNorm, _state.QF32,
                    qkWhole ? numHeads * headDim : headDim, eps, qkWhole ? seqLen : seqLen * numHeads, s);
            if (norms.KNorm != 0)
                _kernels.LaunchRmsNormF32(_state.KF32, norms.KNorm, _state.KF32,
                    qkWhole ? numKvHeads * headDim : headDim, eps, qkWhole ? seqLen : seqLen * numKvHeads, s);

            // SmolLM3 NoPE layers skip RoPE entirely.
            if (Config.IsNoRopeLayer(layer))
            {
                // no rotation
            }
            // Gemma 3 dual RoPE: global (full-attention) layers use the pre-folded inverse-frequency table.
            else if (_gemma3GlobalInvFreq != 0 && Config.IsFullAttentionLayer(layer))
                _kernels.LaunchRoPEF32(_state.QF32, _state.KF32, _state.PositionsDevice,
                    seqLen, numHeads, numKvHeads, headDim, _ropeDim, _ropeTheta, _ropeType, s,
                    ropeInvFreq: _gemma3GlobalInvFreq);
            else
                _kernels.LaunchRoPEF32(_state.QF32, _state.KF32, _state.PositionsDevice,
                    seqLen, numHeads, numKvHeads, headDim, _ropeDim, _ropeTheta, _ropeType, s);

            nint kAttn = _state.KF32, vAttn = _state.VF32;
            if (cache is not null)
            {
                // Store the new rows (FP16), then expand the live region back to F32 for the kernel.
                int newElems = seqLen * kvStride;
                _kernels.LaunchConvertF32ToF16(_state.KF32, _state.K, newElems, s);
                _kernels.LaunchConvertF32ToF16(_state.VF32, _state.V, newElems, s);
                cache.UpdateDevice(_state.K, _state.V, positions, seqLen, layer, s);
                int liveElems = kvLen * kvStride;
                _kernels.LaunchConvertF16ToF32(cache.GetKeysPtr(layer), _gemmaKvScratchK, liveElems, s);
                _kernels.LaunchConvertF16ToF32(cache.GetValuesPtr(layer), _gemmaKvScratchV, liveElems, s);
                kAttn = _gemmaKvScratchK;
                vAttn = _gemmaKvScratchV;
            }

            int slidingWindow = CudaSlidingWindowResolver.Resolve(
                Config.SlidingWindowSize, Config.SlidingWindowPattern, Config.PerLayerSlidingWindow, layer);
            _kernels.LaunchAttentionF32(_state.QF32, kAttn, vAttn, _state.AttnOutputF32,
                seqLen, kvLen, numHeads, numKvHeads, headDim, startPos, slidingWindow, s,
                sinks: 0, scoreScale: scoreScale, attnSoftcap: attnSoftcap);

            ProjectF32(lw.OQuant, lw.OQuantType, lw.O, _state.AttnOutputF32, _state.NormOutputF32,
                lw.OOutputDim, lw.OInputDim, seqLen);
            if (_currentAdapter is not null)   // before the Gemma 2 / OLMo 2 post-attention norm and the residual scale
                ApplyLoraF32(layer, "o_proj", _state.AttnOutputF32, _state.NormOutputF32, seqLen);
            if (gemma2)
                _kernels.LaunchRmsNormF32(_state.NormOutputF32, norms.PostAttnNorm, _state.NormOutputF32,
                    hiddenSize, eps, seqLen, s);
            // Granite residual multiplier: h = h + residual_scale * sublayer(h).
            if (residualScale != 1.0f)
                _kernels.LaunchScaleInplaceF32(_state.NormOutputF32, seqLen * hiddenSize, residualScale, s);
            _kernels.LaunchAddF32(_state.ResidualF32, _state.NormOutputF32, _state.ResidualF32,
                seqLen * hiddenSize, s);

            // ── FFN (GeGLU / SwiGLU) ──
            if (postNormOnly)
                CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.NormOutputF32, _state.ResidualF32,
                    (nuint)((long)seqLen * hiddenSize * sizeof(float)), s).ThrowOnError();
            else
                _kernels.LaunchRmsNormF32(_state.ResidualF32, norms.FfnNorm, _state.NormOutputF32,
                    hiddenSize, eps, seqLen, s);
            ProjectF32(lw.GateQuant, lw.GateQuantType, lw.Gate, _state.NormOutputF32, _state.FfnGateF32,
                lw.GateOutputDim, lw.GateInputDim, seqLen);
            ProjectF32(lw.UpQuant, lw.UpQuantType, lw.Up, _state.NormOutputF32, _state.FfnUpF32,
                lw.UpOutputDim, lw.UpInputDim, seqLen);
            if (_currentAdapter is not null)   // before the GeGLU / SwiGLU activation
            {
                ApplyLoraF32(layer, "gate_proj", _state.NormOutputF32, _state.FfnGateF32, seqLen);
                ApplyLoraF32(layer, "up_proj", _state.NormOutputF32, _state.FfnUpF32, seqLen);
            }
            if (geglu)
                _kernels.LaunchGeGLUTanhF32(_state.FfnGateF32, _state.FfnUpF32, _state.SiluOutputF32,
                    intermediate, seqLen, s);
            else
                _kernels.LaunchSwiGLUF32(_state.FfnGateF32, _state.FfnUpF32, _state.SiluOutputF32,
                    intermediate, seqLen, s);
            ProjectF32(lw.DownQuant, lw.DownQuantType, lw.Down, _state.SiluOutputF32, _state.NormOutputF32,
                lw.DownOutputDim, lw.DownInputDim, seqLen);
            if (_currentAdapter is not null)   // before the post-FFN norm and the residual scale
                ApplyLoraF32(layer, "down_proj", _state.SiluOutputF32, _state.NormOutputF32, seqLen);
            if (gemma2)
                _kernels.LaunchRmsNormF32(_state.NormOutputF32, norms.PostFfnNorm, _state.NormOutputF32,
                    hiddenSize, eps, seqLen, s);
            if (residualScale != 1.0f)
                _kernels.LaunchScaleInplaceF32(_state.NormOutputF32, seqLen * hiddenSize, residualScale, s);
            _kernels.LaunchAddF32(_state.ResidualF32, _state.NormOutputF32, _state.ResidualF32,
                seqLen * hiddenSize, s);
        }

        // Final RMSNorm (last token only) → LM head (tied, shared FP16 projection) → final soft-cap.
        nint lastHidden = _state.ResidualF32 + (nint)((long)(seqLen - 1) * hiddenSize * sizeof(float));
        _kernels.LaunchRmsNormF32(lastHidden, _gemmaOutputNormF32, _state.NormOutputF32,
            hiddenSize, eps, 1, s);
        _kernels.LaunchConvertF32ToF16(_state.NormOutputF32, _state.NormOutput, hiddenSize, s);
        Project(_weights.OutputWeightQuant, _weights.OutputQuantType, _weights.OutputWeight,
            _state.NormOutput, _state.LogitsF16,
            _weights.OutputOutputDim, _weights.OutputInputDim, 1);
        _kernels.LaunchConvertF16ToF32(_state.LogitsF16, _state.LogitsF32, vocabSize, s);
        if (_currentAdapter is not null)   // #2332: LM-head LoRA on the raw logits, before the Granite divisor and the soft-cap
            ModelSite.ApplyHead(ModelSiteWeights, _state.NormOutputF32, _state.LogitsF32, f16: false, 1, s);
        // Granite logit scale: logits are divided by logits_scaling (before any soft-cap; Granite has none).
        if (logitScale != 1.0f)
            _kernels.LaunchScaleInplaceF32(_state.LogitsF32, vocabSize, 1.0f / logitScale, s);
        if (finalSoftcap > 0f)
            _kernels.LaunchSoftcapInplaceF32(_state.LogitsF32, vocabSize, finalSoftcap, s);
        _stream.Synchronize();

        var result = UnmanagedTensor.Allocate(new TensorShape(1, vocabSize), DType.Float32, deviceId: -1);
        CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer, _state.LogitsF32,
            (nuint)(vocabSize * sizeof(float))).ThrowOnError();
        return result;
    }

    /// <summary>Grows the F32 KV expansion scratch (K and V) to at least <paramref name="elems"/> floats each.</summary>
    private void EnsureGemmaKvScratch(long elems)
    {
        if (_gemmaKvScratchElems >= elems) return;
        // Grow geometrically so a long generation does not realloc every few tokens.
        long target = Math.Max(elems, Math.Min(elems * 2, 1L << 28));
        if (_gemmaKvScratchK != 0) CudaDriverApi.cuMemFree_v2(_gemmaKvScratchK);
        if (_gemmaKvScratchV != 0) CudaDriverApi.cuMemFree_v2(_gemmaKvScratchV);
        CudaDriverApi.cuMemAlloc_v2(out _gemmaKvScratchK, (nuint)(target * sizeof(float))).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out _gemmaKvScratchV, (nuint)(target * sizeof(float))).ThrowOnError();
        _gemmaKvScratchElems = target;
    }

    private int GetGemmaLayerSlidingWindow(int layer)
    {
        var perLayer = Config.PerLayerSlidingWindow;
        if (perLayer is not null && (uint)layer < (uint)perLayer.Count)
            return perLayer[layer] ?? 0;
        return Config.SlidingWindowSize ?? 0;
    }

    private static void ProjectCpuLmHead(nint weights, QuantizationType qt, float* input, float* output,
                                          int outputDim, int inputDim)
    {
        long rowBytes = DotLLM.Cpu.Kernels.Dequantize.RowByteSize(inputDim, qt);
        float[] rowBuf = ArrayPool<float>.Shared.Rent(inputDim);
        try
        {
            var row = rowBuf.AsSpan(0, inputDim);
            var x = new ReadOnlySpan<float>(input, inputDim);
            for (int i = 0; i < outputDim; i++)
            {
                DotLLM.Cpu.Kernels.Dequantize.ToFloat32(weights + i * (nint)rowBytes,
                    inputDim, qt, row);
                output[i] = TensorPrimitives.Dot(row, x);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rowBuf);
        }
    }

    private void RmsNormF32WithWeight(nint inputF32, nint weightF16, float[]? hostWeightF32, nint outputF32,
                                      int hiddenSize, float eps, int rows, nint stream)
    {
        if (hostWeightF32 is not null)
        {
            fixed (float* pWeight = hostWeightF32)
            {
                CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.DequantScratchF32, (nint)pWeight,
                    (nuint)(hiddenSize * sizeof(float)), stream).ThrowOnError();
            }
        }
        else
        {
            _kernels.LaunchConvertF16ToF32(weightF16, _state.DequantScratchF32, hiddenSize, stream);
        }
        _kernels.LaunchRmsNormF32(inputF32, _state.DequantScratchF32, outputF32,
            hiddenSize, eps, rows, stream);
    }

    /// <summary>
    /// Ensures the gemma4 activation round-trip scratch holds at least
    /// <paramref name="elems"/> F32 values.
    /// </summary>
    private void EnsureGemma4ActScratch(int elems)
    {
        if (_gemma4ActScratchElems >= elems) return;
        if (_gemma4ActScratchF32 != 0) CudaDriverApi.cuMemFree_v2(_gemma4ActScratchF32);
        CudaDriverApi.cuMemAlloc_v2(out _gemma4ActScratchF32, (nuint)((long)elems * sizeof(float))).ThrowOnError();
        _gemma4ActScratchElems = elems;
    }

    /// <summary>
    /// Gemma4 projection that reproduces the CPU oracle's per-projection ACTIVATION
    /// quantization. The CPU <c>TransformerModel.Gemm</c> for Q8_0 weights quantizes
    /// the F32 activation to Q8_0 before the int8 dot; the F32 cuBLAS path here would
    /// otherwise keep the activation in full precision and drift enough that a logit
    /// pokes over the CPU-parity tolerance. For Q8_0 weights we copy the input to
    /// scratch, round-trip it through Q8_0 (FP16 scale, round-nearest-even), then
    /// GEMM — within reduction-order of the CPU. Other quant types fall through to
    /// the plain F32 projection (their CPU activation-quant round-trips can be added
    /// if a future fixture's experts push the worst logit over tolerance).
    /// </summary>
    private void ProjectF32Gemma4(nint quantWeight, QuantizationType qt, nint fp16Weight,
                                   nint inputF32, nint outputF32, int outputDim, int inputDim, int seqLen)
    {
        if (qt == QuantizationType.Q8_0 && (inputDim & 31) == 0)
        {
            nint s = _stream.Handle;
            int elems = seqLen * inputDim;
            EnsureGemma4ActScratch(elems);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_gemma4ActScratchF32, inputF32,
                (nuint)((long)elems * sizeof(float)), s).ThrowOnError();
            _kernels.LaunchQuantizeActivationQ8_0RoundtripF32(_gemma4ActScratchF32, inputDim, seqLen, s);
            ProjectF32(quantWeight, qt, fp16Weight, _gemma4ActScratchF32, outputF32, outputDim, inputDim, seqLen);
            return;
        }
        ProjectF32(quantWeight, qt, fp16Weight, inputF32, outputF32, outputDim, inputDim, seqLen);
    }

    private void ProjectF32(nint quantWeight, QuantizationType qt, nint fp16Weight,
                             nint inputF32, nint outputF32, int outputDim, int inputDim, int seqLen)
    {
        nint s = _stream.Handle;
        nint weightF32 = _state.DequantScratchF32;

        if (quantWeight != 0)
        {
            if (qt is QuantizationType.IQ4_NL or QuantizationType.IQ4_XS or QuantizationType.Q5_K
                    or QuantizationType.IQ2_XXS or QuantizationType.IQ2_XS or QuantizationType.IQ2_S
                    or QuantizationType.IQ3_XXS or QuantizationType.IQ3_S or QuantizationType.IQ1_S)
            {
                _kernels.LaunchDequantToF32(quantWeight, qt, weightF32,
                    outputDim * inputDim, s);
            }
            else
            {
                _kernels.LaunchDequantToF16(quantWeight, qt, _state.DequantScratch,
                    outputDim * inputDim, s);
                _kernels.LaunchConvertF16ToF32(_state.DequantScratch, weightF32,
                    outputDim * inputDim, s);
            }
        }
        else
        {
            _kernels.LaunchConvertF16ToF32(fp16Weight, weightF32,
                outputDim * inputDim, s);
        }

        CudaGemm.LinearF32(_cublas.Handle, inputF32, weightF32, outputF32,
            seqLen, inputDim, outputDim, s);
    }

    /// <summary>Downloads the first <paramref name="count"/> FP16 values of the multi-row logits and widens them into <paramref name="destination"/>.</summary>
    private unsafe void DownloadRowLogits(nint destination, int count)
    {
        Half[] half = System.Buffers.ArrayPool<Half>.Shared.Rent(count);
        try
        {
            fixed (Half* source = half)
                CudaDriverApi.cuMemcpyDtoH_v2((nint)source, _rowLogitsF16, (nuint)((long)count * sizeof(ushort))).ThrowOnError();
            System.Numerics.Tensors.TensorPrimitives.ConvertToSingle(half.AsSpan(0, count), new Span<float>((void*)destination, count));
        }
        finally
        {
            System.Buffers.ArrayPool<Half>.Shared.Return(half);
        }
    }

    /// <summary>
    /// Dispatches projection as batched-MMQ / cuBLAS HGEMM (prefill) or quantized/cuBLAS GEMV
    /// (decode). Prefill (seqLen &gt; 1) uses the dp4a-batched-MMQ kernel for Q4_K weights once
    /// seqLen clears <see cref="CudaKernels.MmqBatchedMinSeqLen"/> (issue #349); otherwise — and
    /// for every other quant type — falls back to dequant→cuBLAS HGEMM. For quantized weights with
    /// no persistent FP16 copy (<paramref name="fp16Weight"/> == 0), the fallback dequantizes
    /// on-the-fly into <see cref="CudaForwardState.DequantScratch"/> before calling cuBLAS.
    /// </summary>
    private void Project(nint quantWeight, QuantizationType qt, nint fp16Weight,
                          nint input, nint output, int outputDim, int inputDim, int seqLen)
    {
        nint s = _stream.Handle;

        if (seqLen > 1) // Prefill
        {
            // dp4a-batched-MMQ prefill (issue #349 PoC): skip dequant+cuBLAS entirely for Q4_K
            // once seqLen clears the crossover gate (mirrors llama.cpp's MMVQ_MAX_BATCH_SIZE /
            // MMQ_DP4A_MAX_BATCH_SIZE-style batch-size dispatch — docs/perf/MMA_BATCHED_MMQ.md §1d).
            if (quantWeight != 0 && qt == QuantizationType.Q4_K
                && seqLen >= CudaKernels.MmqBatchedMinSeqLen
                && (inputDim & 31) == 0 && inputDim <= _state.PreQ8_1ScratchK
                && _kernels.HasMmqBatchedQ4K
                // MmqBatchedMinSeqLen is a settable static — a test/A-B harness could lower it
                // after this CudaForwardState was constructed (or after an EnsureCapacity growth
                // that ran under a higher threshold), in which case PreQ8_1BatchedScratch was never
                // allocated (see CudaForwardState.EnsureCapacity's gate, issue #349/#367). Without
                // this check we'd dispatch into LaunchQuantizedGemvMmqBatchedQ4K with a null/zero
                // scratch pointer instead of cleanly falling back to dequant->cuBLAS.
                && _state.PreQ8_1BatchedScratch != 0)
            {
                _kernels.LaunchQuantizeXToQ8_1Batched(input, _state.PreQ8_1BatchedScratch, inputDim, seqLen, s);
                _kernels.LaunchQuantizedGemvMmqBatchedQ4K(quantWeight, _state.PreQ8_1BatchedScratch,
                    output, outputDim, inputDim, seqLen, s);
            }
            else if (quantWeight != 0 && qt == QuantizationType.Q4_1 && fp16Weight == 0 && _kernels.HasQ4_1Gemm
                     && (inputDim & 31) == 0)
            {
                // Q4_1 prefill (Flint, #1172): in-place GEMM over the blocks, no dequant scratch (rule 2).
                _kernels.LaunchQuantizedGemmQ4_1F16(quantWeight, input, output, outputDim, inputDim, seqLen, s);
            }
            else if (CanUseKQuantRows4Multi(quantWeight, qt, inputDim, seqLen))
            {
                // Small-S K-quant / IQ4 projection (#1316/#1375): the 2..8 verify / draft rows share one read of the
                // quantized blocks through the rows4 _c{S} GEMV, with the activations pre-quantised to Q8_1 once per
                // projection. Replaces the whole-matrix F16 dequant + HGEMM below for these types (rule 2).
                _kernels.LaunchQuantizeXToQ8_1Batched(input, _state.KQuantMultiScratch, inputDim, seqLen, s);
                _kernels.LaunchQuantizedGemvMmvqRows4Multi(quantWeight, qt, _state.KQuantMultiScratch,
                    output, outputDim, inputDim, seqLen, s);
            }
            else // Fallback: dequant into scratch, then cuBLAS HGEMM
            {
                nint w = fp16Weight;
                if (w == 0)
                {
                    // Quantized: dequant into scratch, then GEMM
                    if (qt == QuantizationType.I2_S && inputDim % I2SBlockSize128 != 0)
                        // Ragged K (issue #206): the aligned dequant kernel's blocks_per_row=k/128
                        // integer division would silently drop each row's tail elements.
                        _kernels.LaunchDequantI2_SToF16Ragged(quantWeight, _state.DequantScratch, outputDim, inputDim, s);
                    else if (qt == QuantizationType.I2_S)
                        _kernels.LaunchDequantI2_SToF16(quantWeight, _state.DequantScratch, outputDim, inputDim, s);
                    else if (qt == QuantizationType.PQ2_0)
                        _kernels.LaunchDequantPQ2_0ToF16(quantWeight, _state.DequantScratch, outputDim, inputDim, s);
                    else
                        _kernels.LaunchDequantToF16(quantWeight, qt, _state.DequantScratch,
                            outputDim * inputDim, s);
                    w = _state.DequantScratch;
                }
                CudaGemm.LinearF16(_cublas.Handle, input, w, output, seqLen, inputDim, outputDim, s);
            }
        }
        else if (CanUseI2SA8Project(qt, seqLen, outputDim, inputDim)) // Decode: I2_S W2A8 GEMV
        {
            _kernels.LaunchQuantizeF16ToI8AbsMax(input, _state.A8Input, _state.A8InvScale, inputDim, s);
            _kernels.LaunchI2_SGemvA8DeviceScale(
                quantWeight, _state.A8Input, _state.A8OutputF32, outputDim, inputDim, _state.A8InvScale, s);
            _kernels.LaunchConvertF32ToF16(_state.A8OutputF32, output, outputDim, s);
        }
        else if (quantWeight != 0 && qt == QuantizationType.I2_S && inputDim % I2SBlockSize128 != 0)
        {
            // Ragged K (issue #206): the aligned GEMV kernel's uint4/block addressing assumes
            // k % 128 == 0 and would read misaligned/wrong data (CUDA error 716) otherwise.
            _kernels.LaunchI2_SGemvF16InRagged(quantWeight, input, output, outputDim, inputDim, s);
        }
        else if (quantWeight != 0 && qt == QuantizationType.I2_S) // Decode: I2_S ternary GEMV
        {
            _kernels.LaunchI2_SGemvF16In(quantWeight, input, output, outputDim, inputDim, s);
        }
        else if (quantWeight != 0 && qt == QuantizationType.PQ2_0) // Decode: PQ2_0 ternary GEMV
        {
            _kernels.LaunchPQ2_0GemvF16In(quantWeight, input, output, outputDim, inputDim, s);
        }
        else if (quantWeight != 0 && _kernels.HasMmq(qt) && !CudaKernels.ForceDirectGemv)
        {
            // Decode: MMQ-style fused dequant+matmul (dp4a) — faster than the FP fmuladd kernel.
            // Routes Q4_K, Q5_K, Q6_K through the dp4a path; the rest fall through to the
            // legacy FP-fmuladd kernel below. Use the pre-Q8_1 scratch when available and
            // when inputDim fits — eliminates per-block redundant Stage 1 work
            // (especially material for the MMVQ-large variant).
            nint scratch = MaybePreQuantize(input, inputDim, s);
            _kernels.LaunchQuantizedGemvMmq(quantWeight, qt, input, output, outputDim, inputDim, scratch, s);
        }
        else if (quantWeight != 0 && _kernels.HasQuantizedGemvKernel(qt)) // Decode: quantized GEMV
        {
            _kernels.LaunchQuantizedGemv(quantWeight, qt, input, output, outputDim, inputDim, s);
        }
        else // Decode fallback: cuBLAS GEMV (F16/F32 weights or unsupported quant)
        {
            nint w = fp16Weight;
            if (w == 0)
            {
                _kernels.LaunchDequantToF16(quantWeight, qt, _state.DequantScratch,
                    outputDim * inputDim, s);
                w = _state.DequantScratch;
            }
            CudaGemm.GemvF16(_cublas.Handle, w, input, output, outputDim, inputDim, s);
        }
    }

    /// <summary>
    /// Whether a <paramref name="seqLen"/>-row projection over quantized <paramref name="qt"/> weights takes the rows4
    /// multi-column GEMV (#1316/#1375): the policy range (<see cref="CudaSmallSGemvDispatch.CoversKQuant"/>), the
    /// <c>_c{seqLen}</c> kernel loaded, <c>inputDim % 256 == 0</c> and within the pre-Q8_1 scratch capacity, and the batched
    /// activation quantiser available. Everything else keeps the dequant + HGEMM prefill path.
    /// </summary>
    private bool CanUseKQuantRows4Multi(nint quantWeight, QuantizationType qt, int inputDim, int seqLen)
        => quantWeight != 0
           && CudaSmallSGemvDispatch.CoversKQuant(seqLen)
           && _kernels.HasMmvqRows4Multi(qt, seqLen)
           && _kernels.HasPreQ8_1 && _kernels.HasQuantizeXToQ8_1Batched
           && (inputDim & 255) == 0 && inputDim <= _state.PreQ8_1ScratchK
           && !CudaKernels.ForceDirectGemv;

    /// <summary>
    /// Most rows the fused LoRA delta serves (#2315): above it (prefill) the cuBLAS GEMM runs. Covers every verify forward
    /// (<see cref="MaxLogitRows"/> rows at most) with room for a longer draft. Test seam.
    /// </summary>
    internal static int FusedLoraDeltaMaxRows = 64;

    /// <summary>Test / A-B seam: <c>DOTLLM_CUDA_LORA_CUBLAS=1</c> keeps the cuBLAS GEMV / GEMM dense LoRA delta (differs between one row and several, #2315).</summary>
    internal static bool CublasLoraDelta = Environment.GetEnvironmentVariable("DOTLLM_CUDA_LORA_CUBLAS") == "1";

    /// <summary>
    /// Applies the LoRA delta for one (layer, proj) site on device:
    /// <c>yDev += scale · (A[outputDim, rank] · (B[rank, inputDim] · xDev))</c>.
    /// All operands are FP16 on device; intermediate tmp is <see cref="CudaForwardState.LoraTmp"/>.
    /// For decode (seqLen == 1): two GEMVs via cuBLAS.
    /// For prefill (seqLen &gt; 1): two batched GEMMs via cuBLAS.
    /// Early-returns without error when <paramref name="layer"/>/<paramref name="proj"/> is
    /// not covered by the staged adapter.
    /// </summary>
    /// <param name="layer">Zero-based transformer layer index.</param>
    /// <param name="proj">Canonical projection name (e.g. <c>q_proj</c>).</param>
    /// <param name="xDev">Device pointer to the FP16 input [seqLen, inputDim].</param>
    /// <param name="yDev">Device pointer to the FP16 output [seqLen, outputDim] to accumulate into.</param>
    /// <param name="seqLen">Number of tokens in the current step (1 = decode, &gt;1 = prefill).</param>
    private void ApplyLoraDeltaDevice(int layer, string proj, nint xDev, nint yDev, int seqLen)
    {
        if (_cudaLora is null)
            return;
        if (!_cudaLora.TryGet(layer, proj, out nint aF16, out nint bF16, out int inputDim, out int outputDim, out int rank, out float scale))
            return;
        if (scale == 0f) return;   // a site at scale 0 keeps the base output bit-identical on every route (cuBLAS alpha 0 would still turn -0 into +0 and 0 * NaN into NaN, #2422)

        // No rank cap (#2143): LoraTmp was grown to this adapter's rank when it was staged (EnsureLoraRank).

        nint tmp = _state.LoraTmp;  // [seqLen, LoraRankCapacity >= rank] FP16
        nint s = _stream.Handle;
        nint cublasH = _cublas.Handle;

        // One route for every row count (#2315): the cuBLAS GEMV (seqLen == 1) and GEMM (seqLen > 1) below round and accumulate differently, so a verify
        // forward under an adapter produced rows that differ from one-token decode and flipped near-ties (Qwen3-4B Q4_K_M + LoRA, RTX 3060: lookup
        // speculation diverged from plain greedy at the 24th token). The fused kernels are row-independent (rows only tile the grid; fixed reduction order,
        // F32 accumulate), so row i of a batch equals that token decoded alone. The stage-1 tmp is BF16 in the existing [capacity, rank] half-width buffer.
        // Longer batches are prefill, whose rows need only the usual tolerance: they keep the cuBLAS GEMM, which is faster at hundreds of rows.
        if (!CublasLoraDelta && seqLen <= FusedLoraDeltaMaxRows && _kernels.HasLoraDeltaF16Act)
        {
            if (scale != 0f)
                _kernels.LaunchLoraDeltaF16Act(xDev, bF16, aF16, tmp, yDev, seqLen, inputDim, outputDim, rank, scale, s, CudaKernels.LoraTmpMode.Bf16);
            return;
        }

        if (seqLen == 1)
        {
            // Decode path — two GEMVs.
            // Step 1: tmp[rank] = B[rank, inputDim] · x[inputDim]  (overwrites tmp)
            CudaGemm.GemvF16(cublasH, bF16, xDev, tmp, rank, inputDim, s);

            // Step 2: y[outputDim] += scale · A[outputDim, rank] · tmp[rank]
            CudaGemm.GemvF16Accum(cublasH, aF16, tmp, yDev, outputDim, rank, scale, s);
        }
        else
        {
            // Prefill path — two batched GEMMs.
            // Step 1: tmp[seqLen, rank] = X[seqLen, inputDim] × B^T  (overwrites tmp)
            CudaGemm.LinearF16(cublasH, xDev, bF16, tmp, seqLen, inputDim, rank, s);

            // Step 2: Y[seqLen, outputDim] += scale · tmp[seqLen, rank] × A^T
            CudaGemm.LinearF16Accum(cublasH, tmp, aF16, yDev, seqLen, rank, outputDim, scale, s);
        }
    }

    // The fused multi-tensor GEMV kernels (i2_s_gemv2/3_f16in) and the W2A8 int8-activation
    // kernel share the SAME 128-aligned uint4/block addressing as the single-tensor fast path
    // (i2_s_gemv_f16in) — none of them are ragged-safe (see MatMul.I2S.cs's class remarks / issue
    // #206 for why a ragged row doesn't even start on a block boundary in general). Gating every
    // fusion/A8 predicate on `inputDim % I2SBlockSize128 == 0` routes ragged projections through
    // the single-tensor Project() fallback, which dispatches to the ragged-safe kernel instead.
    private const int I2SBlockSize128 = 128;

    private static bool CanFuseI2SDecode(
        int seqLen,
        QuantizationType qt0, QuantizationType qt1,
        int inputDim0, int inputDim1)
        => seqLen == 1
           && qt0 == QuantizationType.I2_S
           && qt1 == QuantizationType.I2_S
           && inputDim0 == inputDim1
           && inputDim0 % I2SBlockSize128 == 0;

    private static bool CanFuseI2SDecode(
        int seqLen,
        QuantizationType qt0, QuantizationType qt1, QuantizationType qt2,
        int inputDim0, int inputDim1, int inputDim2)
        => seqLen == 1
           && qt0 == QuantizationType.I2_S
           && qt1 == QuantizationType.I2_S
           && qt2 == QuantizationType.I2_S
           && inputDim0 == inputDim1
           && inputDim0 == inputDim2
           && inputDim0 % I2SBlockSize128 == 0;

    private static bool CanFuseI2SNormDecode(
        int seqLen,
        nint normWeight,
        QuantizationType qt,
        int inputDim,
        int normDim)
        => seqLen == 1
           && normWeight != 0
           && qt == QuantizationType.I2_S
           && inputDim == normDim
           && inputDim % I2SBlockSize128 == 0;

    private bool CanUseI2SA8Project(QuantizationType qt, int seqLen, int outputDim, int inputDim)
        => s_i2sA8Decode
           && seqLen == 1
           && qt == QuantizationType.I2_S
           && Config.Architecture == Architecture.BitNet
           && outputDim != Config.VocabSize
           && inputDim <= Math.Max(Config.HiddenSize, Config.IntermediateSize)
           && outputDim <= Math.Max(Config.HiddenSize, Config.IntermediateSize)
           && inputDim % I2SBlockSize128 == 0;

    /// <summary>
    /// Creates a <see cref="CudaKvCache"/> for this model.
    /// </summary>
    /// <param name="maxSeqLen">Maximum sequence length for the cache.</param>
    public CudaKvCache CreateKvCache(int maxSeqLen)
    {
        _context.MakeCurrent();
        // The context travels with the cache (#1594): a retained prefix-cache entry is grown, seeded and disposed later, maybe on
        // another thread, and the current context is per thread. The constructor admits it against free VRAM (#1848).
        var cache = AdmitReleasingG3(() => new CudaKvCache(Core.Attention.KvGeometry.FromConfig(Config, compactSlidingWindows: _isMuse), maxSeqLen, _context));
        _spillMonitor.Check($"KV cache (f16) allocated for {maxSeqLen} tokens");
        return cache;
    }

    /// <summary>
    /// Runs a KV cache constructor; when it is refused admission and a retained G3 score plane holds VRAM (#1848: up to 384 MiB stays
    /// allocated between prefills), frees the plane and tries once more. The next prefill then re-admits the plane, or runs
    /// <c>attention_f16</c> when it no longer fits. Only a refusal that releasing the plane cannot fix reaches the caller, whose
    /// prefix-cache eviction runs next.
    /// </summary>
    private T AdmitReleasingG3<T>(Func<T> create)
    {
        try
        {
            return create();
        }
        catch (DeviceMemoryAdmissionException ex) when (_g3Attention.PlaneElems > 0
            && ex.CouldFitAfterReleasing(_g3Attention.PlaneElems * CudaG3Attention.ScratchBytesPerElement))
        {
            _stream.Synchronize();   // the plane may still be read by queued work
            _g3Attention.Release();
            return create();
        }
    }

    /// <summary>
    /// Opt-out for the in-place tensor-core prefill over the dense quantized KV cache (issue #1850):
    /// <c>DOTLLM_CUDA_KVQ_FLASH_PREFILL=0</c> sends every quantized-KV prefill to the scalar <c>attention_kvq</c> kernel (also in
    /// place, slower). Read once; default on. Mutable so a test can pin the scalar arm.
    /// </summary>
    internal static bool EnableKvqFlashPrefill =
        Environment.GetEnvironmentVariable("DOTLLM_CUDA_KVQ_FLASH_PREFILL") != "0";

    /// <summary>Query rows from which a quantized-KV prefill uses the tensor-core kernel (one 16-row q-tile); below it, scalar.</summary>
    internal const int KvqFlashPrefillMinRows = 16;

    private static int s_kvqScalarPrefillLogged;

    /// <summary>
    /// Opt-out for the tensor-core flash prefill over F16 K/V (issue #1923): <c>DOTLLM_CUDA_F16_FLASH_PREFILL=0</c> sends the dense F16
    /// cache's prefills back to G-flash / G3 / <c>attention_f16</c>. Read once; default on. Mutable so a test can pin the old arms.
    /// </summary>
    internal static bool EnableF16FlashPrefill =
        Environment.GetEnvironmentVariable("DOTLLM_CUDA_F16_FLASH_PREFILL") != "0";

    /// <summary>
    /// Whether an F16-K/V attention call (the dense <see cref="CudaKvCache"/>, the paged gather, or the uncached forward) takes the
    /// F16 entry of <c>attention_flash_mma_prefill_kvq</c> (issue #1923): the <see cref="UseKvqFlashPrefill"/> conditions with no
    /// FP16 window ring. Pure so it is testable without a GPU.
    /// </summary>
    internal static bool UseF16FlashPrefill(bool enabled, bool kernelLoaded, int seqLen, int seqKv, int positionOffset,
        int slidingWindow, bool hasSinks, int numHeads, int numKvHeads, int headDim)
        => UseKvqFlashPrefill(enabled, kernelLoaded, seqLen, seqKv, positionOffset, slidingWindow, hasSinks, window: 0,
            numHeads, numKvHeads, headDim);

    /// <summary>
    /// Whether the F16 flash prefill (<see cref="UseF16FlashPrefill"/>) serves every prefill of at least
    /// <see cref="KvqFlashPrefillMinRows"/> rows on this model, so G3 only ever sees shorter prefills (its plane is then at most
    /// numHeads x 15^2 elements and needs no fixed charge in the context fit). Sliding-window and sink layers never reach G3 either.
    /// </summary>
    private bool F16FlashPrefillCoversModel
        => F16FlashPrefillCovers(EnableF16FlashPrefill, Core.Attention.KvGeometry.FromConfig(Config).IsUniform,
            _kernels.HasAttentionFlashPrefillKvq(Config.HeadDim, null, null),
            Config.NumAttentionHeads, Config.NumKvHeads, Config.HeadDim);

    /// <summary>Pure form of <see cref="F16FlashPrefillCoversModel"/> (testable without a GPU).</summary>
    internal static bool F16FlashPrefillCovers(bool enabled, bool uniformGeometry, bool kernelLoaded,
        int numHeads, int numKvHeads, int headDim)
        => enabled && uniformGeometry && kernelLoaded
        && CudaKernels.IsAttentionFlashPrefillKvqShape(numHeads, numKvHeads, headDim);

    /// <summary>
    /// Whether the dense context fit charges (and keeps) a G3 score plane for <paramref name="kv"/> (#1850, #1923): only when G3 can
    /// serve the cache (<see cref="G3ServesKvCache"/>) and the F16 flash prefill does not already take every prefill G3 would.
    /// </summary>
    internal static bool G3PlaneCharged(KvCacheConfig kv, bool f16FlashCoversModel)
        => G3ServesKvCache(kv) && !f16FlashCoversModel;

    /// <summary>The model's kernel set (tests: which optional kernels loaded on this device).</summary>
    internal CudaKernels Kernels => _kernels;

    /// <summary>
    /// Whether a quantized-KV attention call goes to the tensor-core <c>attention_flash_mma_prefill_kvq</c> kernel (issue #1850):
    /// a prefill of at least <see cref="KvqFlashPrefillMinRows"/> rows whose queries are the newest rows (<paramref name="seqKv"/>
    /// = offset + rows; cold or prefix-reuse suffix), global causal attention without sinks, no FP16 window ring (pure quantized,
    /// the serve default), head_dim 64 / 128 with a GQA group of at most 8, and a loaded kernel for the K/V pair. Everything else
    /// runs the scalar <c>attention_kvq</c>, which reads the same storage in place. Pure so it is testable without a GPU.
    /// </summary>
    internal static bool UseKvqFlashPrefill(bool enabled, bool kernelLoaded, int seqLen, int seqKv, int positionOffset,
        int slidingWindow, bool hasSinks, int window, int numHeads, int numKvHeads, int headDim)
        => enabled && kernelLoaded
        && seqLen >= KvqFlashPrefillMinRows
        && seqKv == positionOffset + seqLen
        && slidingWindow <= 0 && !hasSinks && window <= 0
        && CudaKernels.IsAttentionFlashPrefillKvqShape(numHeads, numKvHeads, headDim);

    /// <summary>
    /// Attention for one layer over <see cref="CudaQuantizedKvCache"/> storage, read in place (issue #1850): the tensor-core prefill
    /// kernel when <see cref="UseKvqFlashPrefill"/> allows, else the scalar <c>attention_kvq</c> (decode, short prefills, sliding
    /// window, sinks, the FP16 window ring, other head dims). Neither allocates anything: there is no fallback that expands the
    /// history. Output goes to <c>_state.AttnOutput</c> (F16), as <c>attention_f16</c>'s does.
    /// </summary>
    private void DispatchQuantizedKvAttention(CudaQuantizedKvCache cache, int layer, nint qPtr, int seqLen, int seqKv,
        int positionOffset, int slidingWindow, int numHeads, int numKvHeads, int headDim, nint sinks, nint s)
    {
        int window = cache.WindowCapacity;
        if (UseKvqFlashPrefill(EnableKvqFlashPrefill, _kernels.HasAttentionFlashPrefillKvq(headDim, cache.KeyDType, cache.ValueDType),
                seqLen, seqKv, positionOffset, slidingWindow, sinks != 0, window, numHeads, numKvHeads, headDim))
        {
            _kernels.LaunchAttentionFlashPrefillKvq(qPtr, cache.GetQuantizedKeysPtr(layer), cache.GetQuantizedValuesPtr(layer),
                cache.KeyDType, cache.ValueDType, _state.AttnOutput, seqLen, seqKv, numHeads, numKvHeads, headDim, positionOffset, s);
            return;
        }

        // #1922: split-KV tensor-core decode at depth over the quantized rows in place (pure quantized only: window == 0).
        if (_denseDecodeV2.TryRun(qPtr, cache.GetQuantizedKeysPtr(layer), cache.GetQuantizedValuesPtr(layer),
                cache.KeyDType, cache.ValueDType, _state.AttnOutput, seqLen, seqKv, positionOffset, slidingWindow, sinks, window,
                numHeads, numKvHeads, headDim, s))
            return;

        if (seqLen >= KvqFlashPrefillMinRows && Interlocked.Exchange(ref s_kvqScalarPrefillLogged, 1) == 0)
            Console.Error.WriteLine(
                $"[dotLLM.Cuda] {cache.KeyDType}/{cache.ValueDType} KV prefill runs the scalar in-place attention_kvq kernel " +
                $"(head_dim {headDim}, {numHeads}/{numKvHeads} heads, window {window}, sliding {slidingWindow}, sinks {sinks != 0}, " +
                $"tensor-core kernel loaded {_kernels.HasAttentionFlashPrefillKvq(headDim, cache.KeyDType, cache.ValueDType)}): " +
                "correct and allocation-free, but slower than the tensor-core prefill.");

        _kernels.LaunchAttentionKvq(qPtr, cache.GetQuantizedKeysPtr(layer), cache.GetQuantizedValuesPtr(layer),
            cache.GetWindowKeysPtr(layer), cache.GetWindowValuesPtr(layer), _state.AttnOutput,
            seqLen, seqKv, numHeads, numKvHeads, headDim, positionOffset, slidingWindow, s, sinks,
            cache.KeyDType, cache.ValueDType, quantLen: window > 0 ? cache.QuantizedLength : seqKv, window);
    }

    /// <summary>
    /// Whether <see cref="CreateKvCache(int, KvCacheConfig)"/> builds the in-place TurboQuant cache (#1892): TurboQuant on BOTH sides,
    /// MSE stage only (no <c>tq*q</c>/QJL, step 5), a uniform geometry, and a head dim that is a power of two of at most 256. Every other
    /// config, including mixed and V-only TurboQuant, keeps the behaviour it had before; none is routed here.
    /// </summary>
    internal static bool UsesInPlaceTurboQuant(KvCacheConfig kv, Core.Attention.KvGeometry geometry, int headDim)
        => kv.KeyDType == KvCacheDType.TurboQuant && kv.ValueDType == KvCacheDType.TurboQuant
        && !kv.TurboQuantUseQjl && geometry.IsUniform
        && headDim > 0 && headDim <= 256 && (headDim & (headDim - 1)) == 0;

    /// <summary>
    /// The in-place TurboQuant kernels this host needs, all loaded: encode, the Q / O rotations and the code-space attention
    /// (#1892). Pure over the four flags so a test can drive each one.
    /// </summary>
    /// <summary>
    /// Whether this host's forward can run an in-place TurboQuant cache: not MLA (own latent cache), not the F32 Gemma-4 forward, and not
    /// the F32 dense family (<c>ForwardGemmaF32</c>: Gemma 1/2, Olmo2, SmolLM3, non-fold Granite), which accepts only a <c>CudaKvCache</c> (#1892).
    /// </summary>
    internal static bool InPlaceTurboQuantHostServed(bool isMla, bool isGemma4, bool isGemmaFamily)
        => !isMla && !isGemma4 && !isGemmaFamily;

    internal static bool InPlaceTurboQuantKernelsLoaded(bool encode, bool rotateQ, bool rotateO, bool attention)
        => encode && rotateQ && rotateO && attention;

    /// <inheritdoc/>
    /// <remarks>
    /// True when the request is both-side MSE TurboQuant on a geometry in-place TurboQuant serves
    /// (<see cref="TurboQuantInPlaceSupport.Eligible"/>), this host is the dense F16 chain (not MLA, whose attention keeps its own
    /// cache, nor the F32 Gemma-4 forward) and every kernel of the forward is loaded: a missing or stale PTX is a refusal here, at
    /// startup, not an exception mid-forward.
    /// </remarks>
    public bool SupportsInPlaceTurboQuant(KvCacheConfig kv)
        => TurboQuantInPlaceSupport.Eligible(kv, Config)
           && InPlaceTurboQuantHostServed(_weights.MlaLayers is not null, _isGemma4, _isGemmaFamily)
           && InPlaceTurboQuantKernelsLoaded(_kernels.TurboQuantF16Available, _kernels.TqRotateAvailable, _kernels.TqRotateOF16Available,
               _kernels.HasAttentionKvTq);

    private string DescribeInPlaceTurboQuantRefusal(KvCacheConfig kv)
    {
        if (kv.IsTurboQuantMixed) return $"TurboQuant KV must be used for both K and V (got K={kv.KeyDType}, V={kv.ValueDType}); mixed pairs arrive in #1895.";
        if (kv.TurboQuantUseQjl) return "TurboQuant with QJL (tq*q) does not run on CUDA yet (#1894).";
        if (kv.MixedPrecisionWindowSize > 0) return "TurboQuant KV has no original-space window: drop --cache-window.";
        if (_weights.MlaLayers is not null) return "TurboQuant KV is not supported on CUDA MLA models: the MLA attention keeps its own cache (#1899, #1900).";
        if (_isGemma4 || _isGemmaFamily) return "TurboQuant KV is not supported on this CUDA model's FP32 dense forward (Gemma family, Olmo2, SmolLM3, non-fold Granite): it accepts only the F16 cache (#1892, #1900).";
        if (!TurboQuantInPlaceSupport.Eligible(kv, Config))
            return $"TurboQuant KV needs a uniform KV width and a power-of-two head dim of at most {TurboQuantInPlaceSupport.MaxHeadDim} (#1897, #1898); this model has head dim {Config.HeadDim}.";
        return "In-place TurboQuant KV needs turboquant.ptx, turboquant_rotate.ptx and attention_kvtq.ptx; one is missing or stale (#1892).";
    }

    /// <summary>
    /// Creates a KV-cache with optional quantization for this model.
    /// Returns <see cref="CudaQuantizedKvCache"/> when quantization is configured,
    /// otherwise a standard <see cref="CudaKvCache"/>.
    /// </summary>
    public Core.Attention.IKvCache CreateKvCache(int maxSeqLen, Core.Configuration.KvCacheConfig config)
    {
        _context.MakeCurrent();
        var geom = Core.Attention.KvGeometry.FromConfig(Config);
        if (config.IsTurboQuantAny)
        {
            // #1892: a TurboQuant request is served in place or refused, never by the F16 cache below (which a request this host
            // cannot run - mixed, V-only, QJL, an odd head dim, a missing kernel - used to reach, because IsQuantized excludes it).
            if (!SupportsInPlaceTurboQuant(config))
                throw new NotSupportedException(DescribeInPlaceTurboQuantRefusal(config));
            // #1892: both-side TurboQuant (MSE stage) is stored as codes + norms and never decoded into a history. K and V
            // rotations use independent seeds (V = seed ^ TurboQuantCodec.VSeedMask), as the scratch oracle and the CPU cache do.
            var codecK = new Engine.KvCache.Codecs.TurboQuantCodec(Config.HeadDim, config.TurboQuantBits, config.TurboQuantSeed);
            var codecV = new Engine.KvCache.Codecs.TurboQuantCodec(Config.HeadDim, config.TurboQuantBits, config.TurboQuantSeed ^ Engine.KvCache.Codecs.TurboQuantCodec.VSeedMask);
            var tqCache = AdmitReleasingG3<CudaTurboQuantInPlaceKvCache>(() => new CudaTurboQuantInPlaceKvCache(
                Config.NumLayers, Config.NumKvHeads, Config.HeadDim, maxSeqLen, codecK.MseBits,
                codecK.Centroids, codecK.RotationSigns, codecV.RotationSigns, codecK.InvSqrtD,
                window: config.MixedPrecisionWindowSize, context: _context));
            _spillMonitor.Check($"KV cache (in-place tq{config.TurboQuantBits}) allocated for {maxSeqLen} tokens");
            return tqCache;
        }
        Core.Attention.IKvCache cache = AdmitReleasingG3<Core.Attention.IKvCache>(() => config.IsQuantized
            ? new CudaQuantizedKvCache(geom, maxSeqLen, config, _context, inPlaceAttentionLoaded: _kernels.HasAttentionKvq)
            : new CudaKvCache(_isMuse ? Core.Attention.KvGeometry.FromConfig(Config, compactSlidingWindows: true) : geom, maxSeqLen, _context));
        _spillMonitor.Check($"KV cache ({config.KeyDType}/{config.ValueDType}) allocated for {maxSeqLen} tokens");
        return cache;
    }

    /// <summary>
    /// Creates a shared GPU-resident paged block pool (issue #252) sized for this model's layer
    /// geometry. Pass the returned pool to <see cref="CreatePagedKvCache"/> for each sequence, or
    /// use <see cref="CudaPagedKvCacheFactory"/> directly when a single owner should manage the
    /// pool's lifetime across many per-sequence caches (server / continuous-batching pattern,
    /// mirrors <c>PagedKvCacheFactory</c> on the CPU side).
    /// </summary>
    /// <param name="blockSize">Number of tokens per block (default: 16, matches the CPU pool).</param>
    /// <param name="maxTotalTokens">Maximum total tokens across all sequences sharing this pool.</param>
    public CudaKvBlockPool CreateKvBlockPool(int blockSize = 16, int maxTotalTokens = 65536)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxTotalTokens);
        _context.MakeCurrent();
        // The pool takes a BLOCK count. Passing the token count straight through (as before #1843) made every pool blockSize
        // times larger than asked: 65536 tokens allocated 65536 blocks (1M tokens of KV).
        int totalBlocks = (int)(((long)maxTotalTokens + blockSize - 1) / blockSize);
        return new CudaKvBlockPool(Core.Attention.KvGeometry.FromConfig(Config), blockSize, totalBlocks, _context);
    }

    /// <summary>
    /// Issue #1833: creates the shared paged-KV block pool sized to fit this device. The pool takes the smaller of
    /// <paramref name="requestedTokens"/> and the tokens that fit in free VRAM after this model's not-yet-allocated forward
    /// scratch, the per-request gather scratch and prompt activations, keeping
    /// <see cref="Core.Configuration.DeviceMemoryBudget.ReserveEnvVar"/> free. A pool past dedicated VRAM is not refused by
    /// WDDM: it and every later allocation land in shared system memory, and prefill then crawls over PCIe.
    /// </summary>
    /// <param name="requestedTokens">Upper bound on pool capacity, normally the served context.</param>
    /// <param name="summary">One log line describing the chosen size and why.</param>
    /// <param name="blockSize">Tokens per block.</param>
    /// <returns>The factory owning the pool.</returns>
    public CudaPagedKvCacheFactory CreateFittedPagedKvCacheFactory(int requestedTokens, out string summary, int blockSize = 16)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(requestedTokens);
        _context.MakeCurrent();
        var geom = Core.Attention.KvGeometry.FromConfig(Config);
        CudaDriverApi.cuMemGetInfo_v2(out nuint free, out _).ThrowOnError();
        long reserve = Core.Configuration.DeviceMemoryBudget.ResolveReserveBytes(
            Environment.GetEnvironmentVariable(Core.Configuration.DeviceMemoryBudget.ReserveEnvVar));
        long fixedBytes = _state.PendingLazyScratchBytes;
        long poolPerToken = CudaPagedKvCacheFactory.PoolBytesPerToken(geom);
        // Each live cache owns a gather scratch up to the pool's length: the request's own plus the live-KV prefix cache's
        // retained entries (PrefixCache keeps up to 4).
        long perToken = poolPerToken
                        + CudaPagedKvCacheFactory.GatherScratchBytesPerToken(geom) * CudaPagedKvCacheFactory.LiveCachesCharged
                        + _state.ActivationBytesPerToken;
        int fit = CudaPagedKvCacheFactory.FitPoolTokens((long)free, reserve, fixedBytes, perToken, requestedTokens);
        int tokens = fit > 0 ? fit : Math.Min(requestedTokens, Core.Configuration.DeviceMemoryBudget.ContextGranularity);
        summary = $"GPU paged KV pool: {tokens} tokens ({(tokens * poolPerToken) >> 20} MiB) of {requestedTokens} requested; "
                  + $"{(long)free >> 20} MiB free, {reserve >> 20} MiB reserve, {fixedBytes >> 20} MiB pending scratch, "
                  + $"{perToken >> 10} KiB per token";
        if (fit == 0)
            summary += ". WARNING: even this does not fit in free VRAM; expect the driver to spill into system memory";
        return new CudaPagedKvCacheFactory(geom, blockSize, tokens, _context);
    }

    /// <summary>
    /// Creates a paged KV-cache (issue #252) for a single sequence, backed by
    /// <paramref name="pool"/>. The pool is typically shared across every sequence a
    /// server/scheduler admits, so caller owns disposing it once (via <see cref="CudaKvBlockPool"/>
    /// or a wrapping <see cref="CudaPagedKvCacheFactory"/>) — disposing the per-sequence
    /// <see cref="CudaPagedKvCache"/> only frees that sequence's block-table entries back to the
    /// shared pool plus its own scratch buffers, not the pool itself.
    /// </summary>
    /// <param name="pool">Shared block pool, e.g. from <see cref="CreateKvBlockPool"/>.</param>
    /// <param name="maxSeqLen">Maximum sequence length for this cache.</param>
    public CudaPagedKvCache CreatePagedKvCache(CudaKvBlockPool pool, int maxSeqLen)
    {
        _context.MakeCurrent();
        // #1833: a sequence cannot outgrow the pool, so its gather scratch (sized by maxSeqLen, allocated per request on top of
        // the pool) is bounded to the capacity the pool fit charged for. A longer request fails at the first position past the
        // pool with the cache's own length error instead of exhausting the pool mid-prefill.
        int length = CudaPagedKvCacheFactory.ClampToPool(maxSeqLen, pool);
        // #1848 / #1836: refused at admission, with the standard message, when the pool cannot hold the request, rather than
        // throwing "pool exhausted" part-way through prefill. Serving runs one request at a time on this pool, but since #1843 the
        // prefix cache retains up to 2 entries that hold blocks; a refusal here is what makes TextGenerator.AllocateKvCacheEvicting
        // evict them and retry. The served context is capped to the pool (ServerStartup), so the whole pool always fits one request.
        if (DescribePoolRefusal(length, pool.BlockSize, pool.FreeBlocks, pool.TotalBlocks,
                CudaPagedKvCacheFactory.PoolBytesPerToken(KvGeometry.FromConfig(Config))) is { } refusal)
            throw new DeviceMemoryAdmissionException(refusal);
        return new CudaPagedKvCache(pool, length);
    }

    /// <summary>
    /// The refusal for a paged request whose blocks are not free in the pool (#1848), or <see langword="null"/> when they are.
    /// </summary>
    /// <param name="maxSeqLen">Positions the request needs.</param>
    /// <param name="blockSize">Tokens per block.</param>
    /// <param name="freeBlocks">Free blocks now.</param>
    /// <param name="totalBlocks">Blocks in the pool.</param>
    /// <param name="poolBytesPerToken">Pool bytes per token, for the message.</param>
    /// <returns>The message, or null.</returns>
    internal static string? DescribePoolRefusal(int maxSeqLen, int blockSize, int freeBlocks, int totalBlocks, long poolBytesPerToken)
    {
        int needed = (maxSeqLen + blockSize - 1) / blockSize;
        if (needed <= freeBlocks) return null;
        long needBytes = (long)needed * blockSize * poolBytesPerToken, freeBytes = (long)freeBlocks * blockSize * poolBytesPerToken;
        return $"Not enough free GPU memory for the paged KV cache for {maxSeqLen} tokens ({needed} blocks; {freeBlocks} of the " +
               $"pool's {totalBlocks} are free): it needs {(needBytes + (1L << 20) - 1) >> 20} MiB and the pool has " +
               $"{(freeBytes + (1L << 20) - 1) >> 20} MiB free. The pool was sized to free VRAM at startup and does not grow; refusing " +
               "rather than letting the driver spill into shared system memory. Shorten the conversation or max_tokens, lower the " +
               "context with 'dotllm serve --ctx-size', or free GPU memory before starting the server.";
    }

    /// <summary>
    /// Device bytes one served context token costs on the dense (non-paged) path (issue #1841): its K/V rows in the requested KV
    /// type (q8_0 / q4_0: only their block bytes, read in place since #1850), plus the forward
    /// scratch an unchunked prefill of that length grows (<paramref name="activationBytesPerToken"/>; none when
    /// <paramref name="chunkedPrefill"/>, which bounds it to the chunk). The quadratic G3 score scratch is not per-token: it is
    /// admitted per prefill and falls back to <c>attention_f16</c> when it does not fit (<see cref="CudaG3Attention.TryReserve"/>).
    /// </summary>
    /// <param name="geometry">KV row widths.</param>
    /// <param name="kv">KV storage types.</param>
    /// <param name="activationBytesPerToken">Forward scratch bytes per token (<see cref="CudaForwardState.ActivationBytesPerToken"/>).</param>
    /// <param name="chunkedPrefill">Whether prefill is chunked (<c>--prefill-chunk-size</c>).</param>
    /// <param name="headDim">The head dimension; required for TurboQuant, whose cost is its codes plus norms (#1892).</param>
    /// <returns>Bytes per token.</returns>
    internal static long DenseContextBytesPerToken(KvGeometry geometry, KvCacheConfig kv, long activationBytesPerToken, bool chunkedPrefill,
        int headDim = 0)
    {
        if (kv.IsTurboQuantAny)
        {
            // #1892: the in-place cache holds codes + norms, so that is what a token costs - not the F16 figure this used to charge.
            if (headDim <= 0 || !geometry.IsUniform)
                throw new ArgumentException("TurboQuant sizing needs the head dim and a uniform geometry.", nameof(headDim));
            var layout = new TurboQuantLayout(headDim, geometry.UniformStride / headDim, kv.TurboQuantBits, TurboQuantLayout.DefaultNorm);
            return layout.KvBytesPerPosition(geometry.LayerCount) + (chunkedPrefill ? 0 : activationBytesPerToken);
        }
        bool blockQuant = kv.IsQuantized
            && kv.KeyDType is KvCacheDType.Q8_0 or KvCacheDType.Q4_0 or KvCacheDType.F32
            && kv.ValueDType is KvCacheDType.Q8_0 or KvCacheDType.Q4_0 or KvCacheDType.F32;
        // F16: the slope of the shared estimate (a compact geometry's rings cost nothing per token past their capacity, #2440).
        long kvBytes = blockQuant ? CudaQuantizedKvCache.BytesPerPosition(geometry, kv) : CudaKvCache.LinearKv(geometry).PerTokenBytes;
        return kvBytes + (chunkedPrefill ? 0 : activationBytesPerToken);
    }

    /// <summary>
    /// The context-independent KV bytes of the dense cache (#2440), charged once by <see cref="FitDenseContext"/>: the rings of a compact geometry,
    /// the compaction staging peak and regrow, and for TurboQuant the guard words and norm round-up (bounded per layer by
    /// <see cref="TurboQuantLayout.FixedBytesPerLayerBound"/>). 0 for block-quantized KV, whose cache keeps full-length rows.
    /// </summary>
    /// <param name="geometry">KV row widths (compact windows when the cache is).</param>
    /// <param name="kv">KV storage types.</param>
    /// <param name="appendRows">Largest append (the prefill chunk), 0 when none is configured.</param>
    /// <returns>Bytes.</returns>
    internal static long DenseContextKvFixedBytes(KvGeometry geometry, KvCacheConfig kv, int appendRows)
    {
        if (kv.IsTurboQuantAny) return (long)geometry.LayerCount * TurboQuantLayout.FixedBytesPerLayerBound;
        bool blockQuant = kv.IsQuantized
            && kv.KeyDType is KvCacheDType.Q8_0 or KvCacheDType.Q4_0 or KvCacheDType.F32
            && kv.ValueDType is KvCacheDType.Q8_0 or KvCacheDType.Q4_0 or KvCacheDType.F32;
        return blockQuant ? 0 : CudaKvCache.LinearKv(geometry, appendRows).FixedBytes;
    }

    /// <summary>
    /// The longest context the dense (non-paged) path can serve in free VRAM (issue #1841). Call after warm-up, with no KV cache
    /// alive: free memory then already excludes the weights and every fixed buffer. Charges one live KV cache: the engine evicts
    /// retained prefix entries before it refuses a new cache (<c>TextGenerator</c>), so they need no share of the fit.
    /// </summary>
    /// <param name="kv">KV storage types the server will use.</param>
    /// <param name="prefillChunkTokens">The prefill chunk (<c>--prefill-chunk-size</c>), 0 when prefill is not chunked.</param>
    /// <returns>The fit and the numbers behind it.</returns>
    public Architectures.HybridContextFit MeasureServingContextFit(KvCacheConfig kv, int prefillChunkTokens)
    {
        _context.MakeCurrent();
        // #1850: a q8_0 / q4_0 cache reads in place (attention_kvq / the tensor-core kvq prefill), so G3's plane is never used
        // over it: free a plane warm-up left behind and charge none, instead of losing up to RetainedMaxElems x 6 B (384 MiB) of
        // window to it.
        // #1923: likewise when the F16 flash prefill serves every prefill of 16+ rows (G3 then only sees shorter ones, whose plane
        // is a few tens of KiB and admitted per prefill by TryReserve).
        bool g3Serves = G3PlaneCharged(kv, F16FlashPrefillCoversModel);
        if (!g3Serves && _g3Attention.PlaneElems > 0)
        {
            _stream.Synchronize();   // the plane may still be read by queued work
            _g3Attention.Release();
        }
        bool chunked = prefillChunkTokens > 0;
        // The F16 cache of a windowed model (Muse Glimmer) is a ring on its sliding layers: charge its real size, not full-length rows (#2440).
        var denseGeometry = KvGeometry.FromConfig(Config, compactSlidingWindows: _isMuse && !kv.IsQuantized && !kv.IsTurboQuantAny);
        long? chunkScratch = null;
        if (chunked)
        {
            int chunkCapacity = (int)Math.Min(System.Numerics.BitOperations.RoundUpToPowerOf2((uint)prefillChunkTokens),
                (uint)Math.Max(prefillChunkTokens, NativeMaxSequenceLength));
            chunkScratch = _state.SequenceBytesAt(chunkCapacity);
        }
        return FitDenseContext(
            CudaAdmission.QueryFreeBytes(), CudaAdmission.ReserveBytes, _state.PendingLazyScratchBytes, _state.SequenceBytes, chunkScratch,
            g3PlaneHeldBytes: _g3Attention.PlaneElems * CudaG3Attention.ScratchBytesPerElement,
            g3PlaneMaxBytes: G3PlaneChargeBytes(g3Serves && _g3Attention.MayRun, prefillChunkTokens, Config.NumAttentionHeads),
            perTokenBytes: DenseContextBytesPerToken(denseGeometry, kv, _state.ActivationBytesPerToken, chunked, Config.HeadDim),
            NativeMaxSequenceLength,
            kvFixedBytes: DenseContextKvFixedBytes(denseGeometry, kv, prefillChunkTokens > 0 ? prefillChunkTokens : PreferredPrefillChunkTokens));
    }

    /// <summary>
    /// Whether attention over the dense cache <see cref="CreateKvCache(int, Core.Configuration.KvCacheConfig)"/> builds for <paramref name="kv"/> can take G3 (#1850):
    /// q8_0 / q4_0 (<see cref="CudaQuantizedKvCache"/>) read in place and never do; f16 / f32 get the f16 <see cref="CudaKvCache"/>,
    /// which does. TurboQuant (either side) never does: its KV is codes, read in place (#1888, #1887), so it is never served by the f16 cache.
    /// </summary>
    /// <param name="kv">KV storage types.</param>
    /// <returns>Whether G3 may run over that cache.</returns>
    internal static bool G3ServesKvCache(KvCacheConfig kv) => !kv.IsQuantized && !kv.IsTurboQuantAny;

    /// <summary>
    /// G3 score-plane bytes the dense context fit charges as fixed (#1848 / #1862): 0 when G3 cannot run; otherwise the plane kept
    /// between prefills (<see cref="CudaG3Attention.RetainedMaxElems"/>, 384 MiB), or, with a prefill chunk, the first chunk's square
    /// plane (numHeads x chunk^2) when that is larger. A chunked prefill's plane is bounded (later chunks run the offset path, which
    /// stays under the retained plane), so charging it lets the first chunk keep G3 at a full window instead of falling back to
    /// <c>attention_f16</c>. An unchunked prefill's square plane grows with the prompt and is admitted per prefill instead.
    /// </summary>
    /// <param name="mayRun">Whether G3 can run on this model and device.</param>
    /// <param name="prefillChunkTokens">The prefill chunk, 0 when prefill is not chunked.</param>
    /// <param name="numHeads">Query heads.</param>
    /// <returns>Bytes.</returns>
    internal static long G3PlaneChargeBytes(bool mayRun, int prefillChunkTokens, int numHeads)
    {
        if (!mayRun) return 0;
        long elems = CudaG3Attention.RetainedMaxElems;
        if (prefillChunkTokens > 0)
            elems = Math.Max(elems, CudaG3Attention.SquareScratchElems(prefillChunkTokens, numHeads));
        return elems * CudaG3Attention.ScratchBytesPerElement;
    }

    /// <summary>
    /// Arithmetic of <see cref="MeasureServingContextFit"/> (#1841 / #1848), pure so it is unit-testable:
    /// <list type="bullet">
    /// <item>fixed bytes: the lazy dequant scratch not yet allocated, plus the G3 score plane that can stay allocated between
    /// prefills or that one prefill chunk needs (<paramref name="g3PlaneMaxBytes"/>, <see cref="G3PlaneChargeBytes"/>) minus what of
    /// it is already held, and with a prefill
    /// chunk the growth of the forward scratch to the chunk (<paramref name="chunkScratchBytes"/> minus what is held);</item>
    /// <item>without a chunk, the forward scratch grows per token (inside <paramref name="perTokenBytes"/>) and replaces the scratch
    /// held now, which therefore counts as free.</item>
    /// </list>
    /// </summary>
    /// <param name="freeBytes">Free device bytes, or null when there is no reading (the fit is then refused: 0 tokens).</param>
    /// <param name="reserveBytes">Bytes kept free.</param>
    /// <param name="pendingLazyBytes">Lazy scratch not yet allocated.</param>
    /// <param name="sequenceBytesHeld">Forward scratch held now.</param>
    /// <param name="chunkScratchBytes">Forward scratch at the prefill chunk, or null when prefill is not chunked.</param>
    /// <param name="g3PlaneHeldBytes">G3 score plane held now.</param>
    /// <param name="g3PlaneMaxBytes">Largest G3 plane kept between prefills (0 when G3 cannot run).</param>
    /// <param name="perTokenBytes">Bytes per context token (<see cref="DenseContextBytesPerToken"/>).</param>
    /// <param name="kvFixedBytes">Context-independent KV bytes (<see cref="DenseContextKvFixedBytes"/>): rings, compaction staging, guard words.</param>
    /// <param name="native">The model's window.</param>
    /// <returns>The fit.</returns>
    internal static Architectures.HybridContextFit FitDenseContext(long? freeBytes, long reserveBytes, long pendingLazyBytes,
        long sequenceBytesHeld, long? chunkScratchBytes, long g3PlaneHeldBytes, long g3PlaneMaxBytes, long perTokenBytes, int native,
        long kvFixedBytes = 0)
    {
        if (freeBytes is not long free)
            return new Architectures.HybridContextFit(0, 0, reserveBytes, 0, perTokenBytes,
                "no free-memory reading from the driver (cuMemGetInfo failed)");
        long fixedBytes = pendingLazyBytes + Math.Max(0, g3PlaneMaxBytes - g3PlaneHeldBytes) + kvFixedBytes;
        if (chunkScratchBytes is long chunk)
            fixedBytes += Math.Max(0, chunk - sequenceBytesHeld);
        else
            free += sequenceBytesHeld;
        int fit = DeviceMemoryBudget.MaxFittingContext(free, reserveBytes, fixedBytes, perTokenBytes, native);
        return new Architectures.HybridContextFit(fit, free, reserveBytes, fixedBytes, perTokenBytes, null);
    }

    /// <summary>
    /// Creates a GPU-resident TurboQuant (MSE-stage) KV-cache on this model's CUDA context. The caller
    /// supplies the codec constants (the Cuda project does not depend on the Engine codec):
    /// <paramref name="centroids"/> (2^mseBits, scaled by 1/√d), per-K/V RHT sign sets (length headDim,
    /// ±1), and <paramref name="invSqrtD"/>. Uniform geometry, headDim a power of two ≤ 256; eager decode.
    /// </summary>
    public CudaTurboQuantKvCache CreateTurboQuantKvCache(
        int maxSeqLen, int mseBits,
        ReadOnlySpan<float> centroids, ReadOnlySpan<float> signsK, ReadOnlySpan<float> signsV, float invSqrtD)
    {
        _context.MakeCurrent();
        return new CudaTurboQuantKvCache(Config.NumLayers, Config.NumKvHeads, Config.HeadDim,
            maxSeqLen, mseBits, centroids, signsK, signsV, invSqrtD);
    }

    /// <summary>
    /// Prints mean CPU-side dispatch ms/token vs total ms/token over the profiled
    /// steady-state decode steps. No-op unless DOTLLM_PROFILE_LAUNCH=1.
    /// </summary>
    private void ReportLaunchProfile()
    {
        if (!s_profileLaunch || _profSteps == 0)
            return;

        double freq = System.Diagnostics.Stopwatch.Frequency;
        double dispatchMs = (_profDispatchTicks / freq) * 1000.0 / _profSteps;
        double totalMs = (_profTotalTicks / freq) * 1000.0 / _profSteps;
        double ratio = totalMs > 0 ? dispatchMs / totalMs : 0;
        Console.Error.WriteLine(
            $"[DOTLLM_PROFILE_LAUNCH] decode steps={_profSteps} " +
            $"dispatch={dispatchMs:F3} ms/token  total={totalMs:F3} ms/token  " +
            $"ratio(dispatch/total)={ratio:F3}");
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;   // idempotent: a refusal path and a finally may both dispose (#1892)
        _disposed = true;
        _context.MakeCurrent();
        DisposeDFlash();            // the drafter first: its buffers and kernels use this model's stream
        _tapState?.Dispose();   // after MakeCurrent: cuMemFreeHost needs the context
        CudaMemTrace.Dump("CudaTransformerModel.Dispose");
        ReportLaunchProfile();
        DisposeStepGraph();          // the exec first: it was captured against the scratch below
        _denseDecodeV2.Dispose();
        _cudaLora?.Dispose();
        _modelSite?.Dispose();
        _g4Lora?.Dispose();
        DisposeMlaLora();
        if (_loraHpTmp != 0) { CudaDriverApi.cuMemFree_v2(_loraHpTmp); _loraHpTmp = 0; }
        DisposeF32DenseLora();
        foreach (var (_, h) in _moeLoraCache) h?.Dispose();
        _moeLoraCache.Clear();
        _moeLoraStaged = null;
        _moeLora = null;
        DisposeDecodeGraph();
        DisposeMoeGraph();
        if (_moeGraphScalarsHost != 0) { CudaDriverApi.cuMemFreeHost(_moeGraphScalarsHost); _moeGraphScalarsHost = 0; }
        if (_decodePosDevice != 0) { CudaDriverApi.cuMemFree_v2(_decodePosDevice); _decodePosDevice = 0; }
        if (_decodeSeqKvDevice != 0) { CudaDriverApi.cuMemFree_v2(_decodeSeqKvDevice); _decodeSeqKvDevice = 0; }
        if (_evtStart != 0) CudaDriverApi.cuEventDestroy_v2(_evtStart);
        if (_evtEnd != 0) CudaDriverApi.cuEventDestroy_v2(_evtEnd);
        if (_profEvents != null)
        {
            for (int i = 0; i < _profEvents.Length; i++)
                if (_profEvents[i] != 0) CudaDriverApi.cuEventDestroy_v2(_profEvents[i]);
        }
        if (_mlaRopeCosF32 != 0) { CudaDriverApi.cuMemFree_v2(_mlaRopeCosF32); _mlaRopeCosF32 = 0; }
        if (_mlaRopeSinF32 != 0) { CudaDriverApi.cuMemFree_v2(_mlaRopeSinF32); _mlaRopeSinF32 = 0; }
        if (_moeStagingInF32 != 0) { CudaDriverApi.cuMemFree_v2(_moeStagingInF32); _moeStagingInF32 = 0; }
        if (_embedStaging != 0) { CudaDriverApi.cuMemFreeHost(_embedStaging); _embedStaging = 0; }
        if (_moeStagingOutF32 != 0) { CudaDriverApi.cuMemFree_v2(_moeStagingOutF32); _moeStagingOutF32 = 0; }
        if (_gemma4DenseF32 != 0) { CudaDriverApi.cuMemFree_v2(_gemma4DenseF32); _gemma4DenseF32 = 0; }
        if (_gemma4MoeF32 != 0) { CudaDriverApi.cuMemFree_v2(_gemma4MoeF32); _gemma4MoeF32 = 0; }
        if (_gemma4RouterInF32 != 0) { CudaDriverApi.cuMemFree_v2(_gemma4RouterInF32); _gemma4RouterInF32 = 0; }
        if (_gemma4ActScratchF32 != 0) { CudaDriverApi.cuMemFree_v2(_gemma4ActScratchF32); _gemma4ActScratchF32 = 0; }
        if (_gemmaKvScratchK != 0) { CudaDriverApi.cuMemFree_v2(_gemmaKvScratchK); _gemmaKvScratchK = 0; }
        if (_gemmaKvScratchV != 0) { CudaDriverApi.cuMemFree_v2(_gemmaKvScratchV); _gemmaKvScratchV = 0; }
        if (_gemmaOutputNormF32 != 0) { CudaDriverApi.cuMemFree_v2(_gemmaOutputNormF32); _gemmaOutputNormF32 = 0; }
        if (_gemma3GlobalInvFreq != 0) { CudaDriverApi.cuMemFree_v2(_gemma3GlobalInvFreq); _gemma3GlobalInvFreq = 0; }
        if (_gemmaNorms is not null)
        {
            foreach (var n in _gemmaNorms)
            {
                if (n.AttnNorm != 0) CudaDriverApi.cuMemFree_v2(n.AttnNorm);
                if (n.PostAttnNorm != 0) CudaDriverApi.cuMemFree_v2(n.PostAttnNorm);
                if (n.FfnNorm != 0) CudaDriverApi.cuMemFree_v2(n.FfnNorm);
                if (n.PostFfnNorm != 0) CudaDriverApi.cuMemFree_v2(n.PostFfnNorm);
                if (n.QNorm != 0) CudaDriverApi.cuMemFree_v2(n.QNorm);
                if (n.KNorm != 0) CudaDriverApi.cuMemFree_v2(n.KNorm);
            }
            _gemmaNorms = null;
        }
        if (_gemma4PleDevice != 0) { CudaDriverApi.cuMemFree_v2(_gemma4PleDevice); _gemma4PleDevice = 0; }
        if (_gemma4KvTmpK16 != 0) { CudaDriverApi.cuMemFree_v2(_gemma4KvTmpK16); _gemma4KvTmpK16 = 0; }
        if (_gemma4KvTmpV16 != 0) { CudaDriverApi.cuMemFree_v2(_gemma4KvTmpV16); _gemma4KvTmpV16 = 0; }
        if (_gemma4KvReadK != 0) { CudaDriverApi.cuMemFree_v2(_gemma4KvReadK); _gemma4KvReadK = 0; }
        if (_gemma4KvReadV != 0) { CudaDriverApi.cuMemFree_v2(_gemma4KvReadV); _gemma4KvReadV = 0; }
        for (int i = 0; i < 2; i++)
        {
            if (_gemma4StashK[i] != 0) { CudaDriverApi.cuMemFree_v2(_gemma4StashK[i]); _gemma4StashK[i] = 0; }
            if (_gemma4StashV[i] != 0) { CudaDriverApi.cuMemFree_v2(_gemma4StashV[i]); _gemma4StashV[i] = 0; }
        }
        if (_batchPinnedHostBuffers != null)
        {
            foreach (var p in _batchPinnedHostBuffers)
                if (p != 0) CudaDriverApi.cuMemFreeHost(p);
            _batchPinnedHostBuffers = null;
        }
        _mlaScratchF16?.Dispose();
        _mlaKvCache?.Dispose();
        _moeScratch?.Dispose();
        _moeHost?.Dispose();
        if (_rowLogitsF16 != 0) { CudaDriverApi.cuMemFree_v2(_rowLogitsF16); _rowLogitsF16 = 0; }
        _g3Attention.Dispose();
        _spillMonitor.Dispose();
        _state.Dispose();
        _weights.Dispose();
        _cpuWeights?.Dispose();
        _kernels.Dispose();
        _cublas.Dispose();
        _stream.Dispose();
        _context.Dispose();
    }
}
