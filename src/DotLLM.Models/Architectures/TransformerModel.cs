using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Models.Gguf;
using DotLLM.Models.SafeTensors;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Transformer forward pass: embedding lookup → N × transformer blocks → final norm → LM head → logits.
/// Operates entirely on the CPU using pre-allocated scratch buffers for zero-allocation inference.
/// </summary>
public sealed unsafe partial class TransformerModel : IModel, IEmbeddingModel, DotLLM.Core.Diagnostics.IResidualModifierHost, DotLLM.Core.Diagnostics.IHiddenStateTapHost
{
    /// <summary>Applies a runtime LoRA adapter (#2108).</summary>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    /// <remarks>Covered by <c>AdapterSpeculationIdentityTests</c> (draft model and prompt lookup, streaming and not, with rejections).</remarks>
    public bool SupportsSpeculativeVerifyWithAdapter => true;

    /// <summary>Q8_0 block: 2 bytes (Half scale) + 32 bytes (sbyte values).</summary>
    private const int Q8_0BlockBytes = QuantFormat.Q8_0BlockBytes;

    /// <summary>Elements per Q8_0 block.</summary>
    private const int Q8_0GroupSize = QuantFormat.LegacyGroupSize;

    /// <summary>Elements per Q8_1 block.</summary>
    private const int Q8_1GroupSize = QuantFormat.LegacyGroupSize;

    private readonly TransformerWeights _weights;
    private readonly TransformerForwardState _state;
    // Persistent KV cache for MLA layers. Exactly one of these is non-null
    // at any time, selected by Config.MlaConfig.UseLatentCache at first use.
    // Both are lazily constructed on the first MLA forward and reset when
    // the caller signals a fresh sequence via positions[0] == 0. See
    // MlaExpandedKvState / MlaLatentKvState docstrings for the Phase A vs
    // Phase B distinction (correctness oracle vs ~7× memory win).
    private MlaExpandedKvState? _mlaKvState;
    private MlaLatentKvState? _mlaLatentKvState;
    // Active LoRA adapter for the current Forward call (when invoked via the
    // 5-arg adapter-aware overload). Cleared back to null in the try/finally
    // surrounding the call. Not thread-safe — TransformerModel as a whole is
    // single-threaded per instance (forward state buffers, MLA caches are
    // also instance-scoped) so this is consistent with existing semantics.
    private ILoraAdapter? _currentAdapter;

    /// <summary>Test seam (#2359 mutant): turns the dense KV-cache adapter-ownership guard off, so a test can show its refusals disappear with the guard.</summary>
    internal bool LoraOwnershipGuardDisabled { get; set; }
    // Active attention-mask spec for the current Forward call. Set by the mask-aware
    // Forward overload, cleared back to Causal in the try/finally surrounding the call.
    // Same single-threaded-per-instance contract as _currentAdapter. Defaults to Causal
    // so every existing call path is byte-identical to the pre-bidirectional code.
    private AttentionMaskSpec _currentMaskSpec = AttentionMaskSpec.Causal;
    // DiffusionGemma self-conditioning state for the NEXT forward (set by the diffusion
    // generator via SetDiffusionSelfCond each denoise step). _scUse is the SC gate (0 on
    // step 0 ⇒ zero-SC, exactly the AR/LLaDA-identical path; 1 on steps > 0). _scPrevLogits
    // holds the previous step's canvas-region logits [_scCanvasLen × vocab] (post-softcap);
    // null/zero-length on step 0. Single-threaded per generation, like _currentMaskSpec.
    private float[]? _scPrevLogits;
    private int _scCanvasLen;
    private float _scUse;
    // ── DiffusionGemma prompt-KV (PKV) phase state ──────────────────────────
    // Drives the two-phase PKV optimisation inside RunGemma4Layer. None: normal
    // cacheless forward (DEFAULT — every other path unchanged). Prefill: capture
    // each layer's prompt K/V into _pkvStore. Decode: read cached prompt K/V and
    // attend [prompt K/V | fresh canvas K/V] under a rectangular bidirectional mask.
    // _pkvPromptLen is the prompt length P (the cached prefix); the canvas RoPE
    // positions on a decode forward start at P. Single-threaded per generation,
    // like _currentMaskSpec / _scUse.
    private DiffusionKvPhase _pkvPhase = DiffusionKvPhase.None;
    private DiffusionPromptKvStore? _pkvStore;
    private int _pkvPromptLen;

    private enum DiffusionKvPhase { None, Prefill, Decode }
    // Lifetime anchor for the underlying mmap-backed weight file. Holds a
    // strong reference so the GC cannot collect the GgufFile / SafetensorsFile
    // while weight pointers are still in use. Not null for any loaded model.
#pragma warning disable IDE0052, CA1823 // field used only as a GC root
    private readonly object _mmapAnchor;
#pragma warning restore IDE0052, CA1823
    private readonly int _ropeDim;
    private readonly RoPEType _ropeType;
    // Per-attention-type RoPE element-pairing convention for the FULL-attention
    // layers (Gemma 4). Equal to _ropeType when no global RoPE table is present.
    private readonly RoPEType _globalRopeType;
    private readonly ComputeThreadPool? _threadPool;
    private readonly bool _ownsThreadPool;
    // Gemma-family embedding scale: input embeddings are multiplied by
    // sqrt(hidden_size) immediately after the lookup. 1.0f (a no-op) for every
    // architecture that leaves ModelConfig.EmbeddingScale null.
    private readonly float _embeddingScale;
    private readonly bool _postNormOnly;    // OLMo 2: no pre-attention / pre-FFN norm
    private readonly float _residualScale;   // Granite residual multiplier (1 = none)
    private readonly float _logitScale;      // Granite logit divisor (1 = none)
    // Muse Glimmer (#2405): logits are MULTIPLIED by logit_scale before the soft-cap (1 = none); the token embeddings go through an unscaled
    // RMS-norm; the post-attention / post-FFN norms use MuseGlimmerConfig.PostNormEpsilon instead of the model epsilon (== eps elsewhere).
    private readonly float _logitMultiplier;
    private readonly bool _embeddingRmsNorm;
    private readonly float _postNormEps;
    // True when the dense FFN must use the GeGLU (tanh-approximate GELU) gate
    // activation instead of SwiGLU (SiLU). Gemma sets ActivationFunction =
    // GELUTanh; every other dense architecture keeps SwiGLU.
    private readonly bool _useGeGLU;

    // True when ForwardBatch may run the matmul-fused packed loop (see CanUsePackedBatch).
    private readonly bool _canUsePackedBatch;

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <summary>Total bytes allocated for inference scratch buffers.</summary>
    public long ComputeMemoryBytes => _state.AllocatedBytes;

    /// <inheritdoc/>
    public long RepackedWeightBytes => _weights.RepackedBytes;

    /// <summary>Debug: limit the number of transformer layers processed. 0 = all layers (default). -1 = skip all layers (embedding + LM head only).</summary>
    internal int DebugMaxLayers { get; set; }

    /// <summary>
    /// Diagnostic hybrid hook (bug-#2 bisection). When set, Gemma-4 layers
    /// selected by <see cref="Gemma4LayerOverrideSelector"/> are computed by this
    /// delegate (e.g. a Vulkan single-layer) instead of the in-process
    /// <c>RunGemma4Layer</c> — letting a working CPU forward swap layers to
    /// another backend one at a time and re-test. The delegate must overwrite the
    /// <c>[seqLen × hiddenSize]</c> residual stream in place. NOT a production path.
    /// </summary>
    internal unsafe delegate void Gemma4LayerOverrideFn(float* hidden, int layer, int seqLen);
    /// <summary>Diagnostic override for selected Gemma-4 layers. See <see cref="Gemma4LayerOverrideFn"/>.</summary>
    internal Gemma4LayerOverrideFn? Gemma4LayerOverride { get; set; }
    /// <summary>Predicate selecting which layers the override applies to. Null ⇒ all gemma4 layers when an override is set.</summary>
    internal Func<int, bool>? Gemma4LayerOverrideSelector { get; set; }
    /// <summary>Diagnostic: invoked with the residual stream right AFTER the embedding lookup (layer = -1), so a harness can capture or replace the embedding (e.g. inject a Vulkan embedding). NOT a production path.</summary>
    internal Gemma4LayerOverrideFn? Gemma4PostEmbeddingHook { get; set; }

    /// <summary>
    /// Optional in-place modifier of the residual stream after each layer (<c>HookPoint.PostLayer</c>), e.g. a
    /// ternary steering adapter (#1616). Null (the default) costs one predictable branch per layer and nothing
    /// else. Single-threaded per model instance, like the LoRA adapter. When set, <see cref="ForwardBatch"/>
    /// uses the per-sequence core so the modifier sees each sequence's own rows.
    /// </summary>
    public DotLLM.Core.Diagnostics.IResidualModifier? ResidualModifier { get; set; }

    private unsafe void ApplyResidualModifier(DotLLM.Core.Diagnostics.IResidualModifier modifier, int layer, float* hidden, int seqLen)
    {
        if (modifier.AppliesTo(layer))
            modifier.ModifyResidual(new Span<float>(hidden, seqLen * Config.HiddenSize), layer, seqLen);
    }

    // ── Hidden-state taps (#1920) ─────────────────────────────────────────────
    private readonly DotLLM.Core.Diagnostics.HiddenStateTapRegistry _taps;
    private int _tapStep;       // forwards that ran with a tap attached
    private int _tapSeqId;      // sequence index reported in samples (ForwardBatch sets it per request)

    /// <inheritdoc/>
    /// <remarks>Plain dense / GQA / MoE trunks only: Gemma-3n/4, MLA, diffusion and bidirectional towers are refused (their loops carry cross-layer state).</remarks>
    public IDisposable RegisterTap(DotLLM.Core.Diagnostics.HiddenStateTapSubscription subscription, Action<DotLLM.Core.Diagnostics.HiddenStateSample> onSample)
    {
        ArgumentNullException.ThrowIfNull(onSample);
        GuardTapsSupported();
        return _taps.Register(subscription, onSample, null);
    }

    /// <inheritdoc/>
    public IDisposable RegisterAbortableTap(DotLLM.Core.Diagnostics.HiddenStateTapSubscription subscription,
                                            Func<DotLLM.Core.Diagnostics.HiddenStateSample, DotLLM.Core.Diagnostics.HookResult> onSample)
    {
        ArgumentNullException.ThrowIfNull(onSample);
        GuardTapsSupported();
        return _taps.Register(subscription, null, onSample);
    }

    /// <inheritdoc/>
    public IDisposable RegisterAbortableTap(DotLLM.Core.Diagnostics.HiddenStateTapSubscription subscription,
                                            Func<DotLLM.Core.Diagnostics.HiddenStateSample, DotLLM.Core.Diagnostics.HookResult> onSample,
                                            DotLLM.Core.Attention.IKvCache cache)
    {
        DotLLM.Core.Diagnostics.AbortableTapKvGuard.ThrowIfCacheCannotAbort(cache);
        return RegisterAbortableTap(subscription, onSample);
    }

    /// <inheritdoc/>
    public bool TryForward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
                           out ITensor? logits, out DotLLM.Core.Diagnostics.ForwardAbortInfo abort)
    {
        if (!RunLayersAndFinalNormTry(tokenIds, positions, kvCache, out abort))
        {
            logits = null;
            return false;
        }
        logits = RunLmHead(tokenIds.Length, deviceId);
        return true;
    }

    private void GuardTapsSupported()
    {
        static NotSupportedException Reject(string what) => new(
            $"Hidden-state taps are not supported on {what}: its forward pass carries state across the whole trunk "
            + "(only the plain dense / GQA / MoE trunk is wired).");
        if (Config.DiffusionConfig is not null) throw Reject("diffusion models");
        if (Config.BidirectionalAttention) throw Reject("bidirectional embedding towers");
        if (Config.MlaConfig is not null) throw Reject("MLA models");
        if (Config.Gemma3n is not null) throw Reject("Gemma-3n models");
        if (Config.NumSharedKvLayers > 0) throw Reject("shared-KV (Gemma-4) models");
        if (_weights.PerLayerEmbedding is not null) throw Reject("per-layer-embedding (Gemma-4) models");
        if (_weights.Layers.Length > 0 && _weights.Layers[0].Gemma4 is not null) throw Reject("Gemma-4 models");
    }

    /// <summary>Delivers one tap point; false when an abortable tap aborted the forward.</summary>
    private unsafe bool DispatchTap(DotLLM.Core.Diagnostics.HiddenStateTapRegistry.Snapshot taps, DotLLM.Core.Diagnostics.HookPoint point,
                                    int layer, float* hidden, int seqLen, ReadOnlySpan<int> positions,
                                    out DotLLM.Core.Diagnostics.ForwardAbortInfo abort)
        => taps.Dispatch(point, layer, new ReadOnlySpan<float>(hidden, seqLen * Config.HiddenSize), seqLen, 0,
                         Config.HiddenSize, positions, _tapSeqId, _tapStep - 1, out abort);

    private TransformerModel(ModelConfig config, TransformerWeights weights, TransformerForwardState state,
                       object? mmapAnchor, int ropeDim, RoPEType ropeType,
                       ComputeThreadPool? threadPool, bool ownsPool, RoPEType globalRopeType = RoPEType.Norm)
    {
        Config = config;
        _weights = weights;
        _state = state;
        // mmapAnchor is non-null on production load paths (mmap-backed weights need to be
        // pinned for the model's lifetime); test paths that build from prebuilt weights
        // may pass null when the source memory is owned by the caller.
        _mmapAnchor = mmapAnchor!;
        _ropeDim = ropeDim;
        _ropeType = ropeType;
        _globalRopeType = globalRopeType;
        _threadPool = threadPool;
        _ownsThreadPool = ownsPool;
        _embeddingScale = config.EmbeddingScale ?? 1.0f;
        _postNormOnly = config.Architecture == DotLLM.Core.Configuration.Architecture.Olmo2;
        _residualScale = config.ResidualScale ?? 1.0f;
        _logitScale = config.LogitScale ?? 1.0f;
        _logitMultiplier = config.MuseGlimmer?.LogitScale ?? 1.0f;
        _embeddingRmsNorm = config.MuseGlimmer is not null;
        _postNormEps = config.MuseGlimmer is not null ? MuseGlimmerConfig.PostNormEpsilon : config.NormEpsilon;
        _useGeGLU = config.ActivationFunction == ActivationFunction.GELUTanh;
        _canUsePackedBatch = CanUsePackedBatch(config, weights);
        _taps = new DotLLM.Core.Diagnostics.HiddenStateTapRegistry(config.NumLayers);
    }

    /// <summary>
    /// Loads a transformer model from an opened GGUF file (single-threaded).
    /// The <paramref name="gguf"/> must remain alive for the lifetime of the returned model.
    /// </summary>
    public static TransformerModel LoadFromGguf(GgufFile gguf, ModelConfig config)
        => LoadFromGguf(gguf, config, ThreadingConfig.SingleThreaded);

    /// <summary>
    /// Loads a transformer model from an opened GGUF file with threading configuration.
    /// When <paramref name="threading"/> is parallel, creates a <see cref="ComputeThreadPool"/>
    /// owned by this model (disposed with the model).
    /// </summary>
    public static TransformerModel LoadFromGguf(GgufFile gguf, ModelConfig config, ThreadingConfig threading)
    {
        // MLA + routed-MoE GGUFs (DeepSeek-V2/V3, GLM-4.7-Flash): keep the routed experts in the
        // raw quant view and run them through the grouped quantised kernels (ForwardMoeGrouped).
        // The F32 host dequant is ~57 GB at V2-Lite and ~120 GB at GLM-4.7-Flash scale (#742).
        Func<int, (bool, bool, bool)>? skipRoutedF32 = (config.MlaConfig is not null
                                                         || config.Architecture == DotLLM.Core.Configuration.Architecture.MiMoV2) && config.Moe is not null
            ? static _ => (true, true, true)
            : null;
        var weights = TransformerWeights.LoadFromGguf(gguf, config, moeBankSkipSelector: skipRoutedF32, allowNanoQuant: true,
                                                      allowNvfp4Scales: true,
                                                      allowGlm4MoeCpu: true, // glm4moe CPU forward (#1599)
                                                      allowMuseGlimmerCpu: true, // muse-glimmer CPU forward (#2405)
                                                      overlay: gguf.Overlay); // --tensor-overlay (#1706); null = unchanged load
        // Route through the shared state builder so the GGUF path gets the same
        // per-attention-type RoPE tables, partial-rotary handling, and distinct
        // per-layer head-dim scratch sizing as the safetensors path (Gemma 4 needs
        // all three). The GGUF file is the mmap anchor.
        return BuildFromPrebuiltWeightsInternal(weights, config, threading, anchorSource: gguf);
    }

    /// <summary>
    /// Loads a transformer model from an opened HuggingFace-convention
    /// safetensors file (single-threaded). The <paramref name="file"/> must
    /// remain alive for the lifetime of the returned model — internally
    /// anchored to prevent GC, but the caller must still dispose it after
    /// disposing the model.
    /// </summary>
    public static TransformerModel LoadFromSafetensors(ISafetensorsTensorSource file, ModelConfig config)
        => LoadFromSafetensors(file, config, ThreadingConfig.SingleThreaded);

    /// <summary>
    /// Loads a transformer model from an opened HuggingFace-convention
    /// safetensors source (single-file or multi-shard) with threading
    /// configuration.
    /// </summary>
    public static TransformerModel LoadFromSafetensors(
        ISafetensorsTensorSource file, ModelConfig config, ThreadingConfig threading)
        => LoadFromSafetensors(file, config, threading, i2sCache: null);

    /// <summary>
    /// Loads a transformer model from an opened HuggingFace-convention safetensors source with
    /// threading configuration and an optional BitNet I2_S weight cache. When
    /// <paramref name="i2sCache"/> is supplied (BitNet checkpoints only), each linear
    /// projection's ternary-packed bytes are served from / persisted to disk, avoiding the
    /// dominant online bf16→I2_S quantization cost on repeated loads.
    /// </summary>
    internal static TransformerModel LoadFromSafetensors(
        ISafetensorsTensorSource file, ModelConfig config, ThreadingConfig threading,
        BitNetI2SCacheContext? i2sCache, TensorOverlay? overlay = null)
    {
        ArgumentNullException.ThrowIfNull(file);
        ArgumentNullException.ThrowIfNull(config);

        var weights = TransformerWeightsSafetensorsLoader.Load(file, config, i2sCache, allowFactorized: true, overlay: overlay);
        return BuildFromPrebuiltWeightsInternal(weights, config, threading, anchorSource: file);
    }

    /// <summary>
    /// Test-only factory that wires a model around already-built CPU
    /// <see cref="TransformerWeights"/>. Used by parity tests that mutate
    /// <see cref="MoeLayerWeights"/> (e.g. attaching a Q8_0 overlay) between the
    /// safetensors load and model construction — there is no production loader
    /// today that emits a Q8_0-overlay-bearing <c>MoeLayerWeights</c>, so the
    /// tests need to skip the loader's F32 upcast for those projections.
    /// </summary>
    internal static TransformerModel BuildFromPrebuiltWeights(
        TransformerWeights weights, ModelConfig config, ThreadingConfig? threading = null)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(config);
        return BuildFromPrebuiltWeightsInternal(weights, config, threading ?? ThreadingConfig.SingleThreaded, anchorSource: null);
    }

    private static TransformerModel BuildFromPrebuiltWeightsInternal(
        TransformerWeights weights, ModelConfig config, ThreadingConfig threading, object? anchorSource)
    {
        weights.RepackWeights(); // views over the mmap, no copy (#1156)

        // For MLA (DeepSeek-V2/V3) RoPE applies only to the decoupled
        // qk_rope_head_dim sub-dimension — NOT the full qk_head_dim carried
        // in ModelConfig.HeadDim. Size the RoPE table accordingly so the MLA
        // kernel's [pos, qk_rope_head_dim / 2] indexing lines up.
        int ropeDim = config.MlaConfig is not null
            ? config.MlaConfig.QkRopeHeadDim
            : (config.RoPEConfig?.DimensionCount ?? config.HeadDim);
        if (ropeDim == 0) ropeDim = config.HeadDim;
        float ropeTheta = config.MlaConfig?.RopeTheta ?? config.RoPEConfig?.Theta ?? 10000.0f;
        RoPEType ropeType = config.RoPEConfig?.Type ?? RoPEType.Norm;

        // Per-attention-type RoPE (Gemma 4 / DiffusionGemma). Full-attention
        // layers may use a different base theta AND a partial-rotary factor than
        // the sliding-window layers. We build a secondary cos/sin table for the
        // full-attention layers and dispatch per layer in the forward pass.
        // The full-attention layers may ALSO use a distinct per-head dimension
        // (GlobalHeadDim != HeadDim): the cacheless forward resolves the layer
        // head dim per layer and sizes its scratch for the larger of the two
        // (handled below). A KV-cache combined with a distinct head dim is
        // rejected at Forward time (the single-stride cache can't hold two
        // per-layer K/V block sizes) — see GuardKvCacheHeadDim.
        int globalRopeDim = 0;
        float globalRopeTheta = 0f;
        RoPEType globalRopeType = ropeType;
        if (config.GlobalRoPEConfig is RoPEConfig gcfg && config.MlaConfig is null)
        {
            // RoPE rotates pairs within each head's leading dims. For a partial
            // rotary factor on the full-attention layers, the rotated span is a
            // fraction of the FULL-attention head dim (GlobalHeadDim when set).
            int baseDim = gcfg.DimensionCount > 0
                ? gcfg.DimensionCount
                : (config.GlobalHeadDim ?? config.HeadDim);
            // Partial-rotary factor (Gemma 4 full-attention layers): only the
            // leading round-down-to-even fraction of each head rotates.
            float prf = config.PartialRotaryFactor ?? 1.0f;
            int rotated = (int)MathF.Floor(prf * baseDim);
            rotated &= ~1; // round down to even (RoPE rotates dim pairs)
            if (rotated < 2) rotated = 2;
            globalRopeDim = Math.Min(rotated, baseDim);
            globalRopeTheta = gcfg.Theta;
            globalRopeType = gcfg.Type;
        }

        // Per-token Q/KV scratch block sizes. With a uniform head dim these are
        // the standard numHeads*headDim and numKvHeads*headDim. With Gemma 4's
        // distinct global_head_dim the full-attention layers project a wider
        // per-head slice and a different KV-head count, so we size each block to
        // the LARGER of the sliding and full layer types — a single allocation
        // then covers both. The per-layer dispatch in the forward uses the
        // layer's own head dim / KV-head count.
        int slidingHeadDim = config.HeadDim;
        int fullHeadDim = config.GlobalHeadDim ?? config.HeadDim;
        int slidingKvHeads = config.NumKvHeads;
        int fullKvHeads = config.NumGlobalKvHeads ?? config.NumKvHeads;
        int qBlockElems = config.NumAttentionHeads * Math.Max(slidingHeadDim, fullHeadDim);
        int kvBlockElems = Math.Max(slidingKvHeads * slidingHeadDim, fullKvHeads * fullHeadDim);

        // MLA (DeepSeek-V2/V3) fuses o_proj INSIDE the attention kernel: unlike
        // the GQA branch (which writes the pre-o_proj, numHeads*headDim-wide
        // attention output into AttnOutput and applies o_proj afterward into a
        // separate hiddenSize-wide buffer), the MLA branch writes its ALREADY
        // o_proj-expanded, hiddenSize-wide result directly into the shared
        // AttnOutput scratch. AttnOutput must therefore be sized to at least
        // hiddenSize for MLA models — qBlockElems alone
        // (numHeads*(qkNopeHeadDim+qkRopeHeadDim)) can be far smaller than
        // hiddenSize on compact/synthetic configs (undersized allocation here
        // is a native heap buffer overflow, not a catchable exception — #193).
        // Real DeepSeek-V2-Lite-scale configs happen to satisfy qBlockElems >
        // hiddenSize already (16 heads * 192 = 3072 > 2048), so this is a
        // no-op there; Math.Max keeps every non-MLA architecture byte-for-byte
        // unchanged.
        int attnOutBlockElems = config.MlaConfig is not null
            ? Math.Max(qBlockElems, config.HiddenSize)
            : qBlockElems;

        var state = new TransformerForwardState(
            config.HiddenSize,
            config.NumAttentionHeads,
            // Size the K/V scratch for the LARGER of the two KV-head counts so
            // both sliding (NumKvHeads) and full (NumGlobalKvHeads) layers fit.
            // Per-layer dispatch uses the layer's own count. (kvBlockElems below
            // supersedes this for the distinct-head-dim case.)
            Math.Max(config.NumKvHeads, config.NumGlobalKvHeads ?? config.NumKvHeads),
            config.HeadDim,
            config.IntermediateSize,
            config.VocabSize,
            config.MaxSequenceLength,
            ropeDim,
            ropeTheta,
            globalRopeDim,
            globalRopeTheta,
            qBlockElems,
            kvBlockElems,
            attnOutBlockElems: attnOutBlockElems,
            // Full global head dim — the partial-rotary frequency denominator
            // (Gemma 4 global layers: rotate globalRopeDim=128 dims but use freq
            // base over the full head dim 512). Equals globalRopeDim when there is
            // no partial rotary (Gemma 3), collapsing to the standard precompute.
            // MiMo-V2 (HF compute_default_rope_parameters / ggml rope n_rot): the denominator is the ROTATED dim, not the
            // head dim, so the partial-rotary table must collapse to the standard precompute.
            globalFullHeadDim: config.Architecture == DotLLM.Core.Configuration.Architecture.MiMoV2 ? globalRopeDim : config.GlobalHeadDim ?? config.HeadDim,
            // Proportional-rope factors (rope_freqs.weight — Gemma-4 E2B/E4B
            // full-attention layers): folded into the global cos/sin table
            // (angle = pos * θ^(-2i/dim) / factor[i], ggml theta/ff). Null for
            // every model without the tensor.
            globalFreqFactors: globalRopeDim > 0
                ? weights.RopeFreqFactors ?? LinearGlobalRopeFactors(config.GlobalRoPEConfig, globalRopeDim)
                : null,
            // Dense models (no global table): rope_freqs.weight applies to every layer (#743).
            ropeFreqFactors: DenseRopeFreqFactors.Select(config, weights.RopeFreqFactors, ropeDim));

        // For MLA + YaRN (DeepSeek-V2/V3 long-context), rebuild cos/sin tables
        // using per-dim ramped inverse frequencies. Plain precompute above is a
        // no-op for positions < original_max_position_embeddings, but the two
        // paths diverge beyond that threshold — the ramp mixes the original
        // base (fast rotations — extrapolation) with the scaled base (slow
        // rotations — interpolation). See DeepSeek-V2 paper §3.2.
        if (config.MlaConfig is { RopeScalingFactor: float scalingFactor } mla
            && scalingFactor > 1.0f
            && mla.RopeScalingOriginalMaxPositionEmbeddings is int originalMaxPos
            && originalMaxPos > 0)
        {
            // HF multiplies cos/sin by yarn_get_mscale(factor, mscale) /
            // yarn_get_mscale(factor, mscale_all_dim). For V2-Lite mscale ==
            // mscale_all_dim so the ratio is 1.0 — we still compute it to
            // track configs where they diverge.
            float mscaleNum = (mla.RopeScalingMscale is float m && m != 0.0f)
                ? 0.1f * m * MathF.Log(scalingFactor) + 1.0f : 1.0f;
            float mscaleDen = (mla.RopeScalingMscaleAllDim is float mad && mad != 0.0f)
                ? 0.1f * mad * MathF.Log(scalingFactor) + 1.0f : 1.0f;
            float mscaleMultiplier = mscaleNum / mscaleDen;

            DotLLM.Cpu.Kernels.RoPE.PrecomputeFrequencyTableYarn(
                config.MaxSequenceLength, ropeDim, ropeTheta,
                scalingFactor, originalMaxPos,
                mla.RopeScalingBetaFast, mla.RopeScalingBetaSlow,
                mscaleMultiplier,
                state.CosTable, state.SinTable);
        }
        // Dense-path YaRN (SmolLM3 128k SKU, Llama 3.1+ extended context). Same
        // ramped-inverse-frequency kernel as MLA above, only without the MLA
        // mscale split (RoPEConfig.AttnFactor carries the optional softmax
        // multiplier — when ScalingFactor>1 and OrigMaxSeqLen>0, the YaRN ramp
        // is applied; positions below the threshold still produce identical
        // cos/sin to the plain table, so the base 3B SmolLM3 (scaling=null,
        // factor==1) is byte-identical to the non-YaRN path).
        else if (config.MlaConfig is null
                 && config.RoPEConfig is RoPEConfig rcfg
                 && rcfg.IsDenseYarnActive)
        {
            // gpt-oss (llama.cpp ggml_rope_ext yarn, ext_factor=1) additionally
            // applies the attention-magnitude concentration
            // mscale = attn_factor * (1 + 0.1 * ln(factor)) to cos/sin. Other
            // dense-YaRN archs (SmolLM3, Llama 3.1+) keep the plain AttnFactor
            // convention established when they were wired. Both the predicate and
            // the mscale convention live on RoPEConfig so the CUDA backend's
            // inverse-frequency upload (CudaWeights.RopeYarnInvFreqDevice) gates and
            // scales identically — see #366.
            float mscaleMultiplier = rcfg.ComputeYarnMscaleMultiplier(config.Architecture);
            DotLLM.Cpu.Kernels.RoPE.PrecomputeFrequencyTableYarn(
                config.MaxSequenceLength, ropeDim, ropeTheta,
                rcfg.ScalingFactor, rcfg.OrigMaxSeqLen,
                rcfg.BetaFast, rcfg.BetaSlow,
                mscaleMultiplier: mscaleMultiplier,
                state.CosTable, state.SinTable);
        }

        // Mellum (#2504): YaRN lives on the FULL-attention layers only (llama.cpp llama_model_mellum::get_rope_params zeroes ext_factor on
        // SWA layers). The local table above is plain RoPE (RoPEConfig carries the SWA theta, no scaling); rebuild the GLOBAL table with the
        // YaRN ramp + the 1 + 0.1 ln(factor) cos/sin magnitude. Gated on the architecture so every other model's tables are untouched.
        if (config.Architecture == DotLLM.Core.Configuration.Architecture.Mellum
            && config.GlobalRoPEConfig is RoPEConfig mellumGlobal && mellumGlobal.IsDenseYarnActive
            && state.GlobalCosTable is not null && state.GlobalSinTable is not null)
        {
            DotLLM.Cpu.Kernels.RoPE.PrecomputeFrequencyTableYarn(
                config.MaxSequenceLength, state.GlobalRopeDim, mellumGlobal.Theta,
                mellumGlobal.ScalingFactor, mellumGlobal.OrigMaxSeqLen,
                mellumGlobal.BetaFast, mellumGlobal.BetaSlow,
                mscaleMultiplier: mellumGlobal.ComputeYarnMscaleMultiplier(config.Architecture),
                state.GlobalCosTable, state.GlobalSinTable);
        }

        ComputeThreadPool? pool = null;
        if (threading.IsParallel)
        {
            int effectiveThreads = threading.EffectiveThreadCount;
            if (threading.EnableNumaPinning || threading.EnablePCorePinning)
            {
                var topology = NumaTopology.Detect();
                if (threading.EnablePCorePinning && topology.IsHybrid)
                    effectiveThreads = Math.Min(effectiveThreads, topology.PerformanceCoreIds.Count);
                pool = new ComputeThreadPool(effectiveThreads, topology, threading);
            }
            else
            {
                pool = new ComputeThreadPool(effectiveThreads, topology: null, threading);
            }
        }

        return new TransformerModel(config, weights, state, anchorSource, ropeDim, ropeType, pool, ownsPool: pool is not null, globalRopeType);
    }

    /// <summary>
    /// Returns true when this model has a distinct per-layer attention head
    /// dimension (Gemma 4 <c>global_head_dim</c> != <c>head_dim</c>). The cacheless
    /// forward path fully supports this (scratch buffers + the per-layer attention
    /// dispatch are sized/threaded per layer); the KV-cached path does not — the
    /// single-stride KV cache cannot hold two distinct per-layer K/V block sizes.
    /// </summary>
    private bool HasDistinctPerLayerHeadDim =>
        (Config.GlobalHeadDim is int ghd && ghd != Config.HeadDim)
        // Per-layer KV-head counts (MiMo-V2: 8 sliding / 4 global) give the same non-uniform per-layer KV row width.
        || (Config.NumGlobalKvHeads is int gkv && gkv != Config.NumKvHeads);

    /// <summary>
    /// Validates a supplied KV-cache against a distinct-per-layer-head-dim model
    /// (Gemma 4 <c>global_head_dim</c> != <c>head_dim</c>). Such a model has DIFFERENT
    /// per-layer K/V row widths (full-attention layers <c>NumGlobalKvHeads *
    /// GlobalHeadDim</c>; sliding layers <c>NumKvHeads * HeadDim</c>). As of KV Phase 0
    /// the contiguous F32 <c>SimpleKvCache</c> supports this via per-layer
    /// strides, so the cache is accepted when its geometry MATCHES
    /// <see cref="KvGeometry.FromConfig(ModelConfig)"/>; a mismatched cache (e.g. a uniform cache
    /// built for a different model) fails fast. Quantized / paged caches do not yet
    /// carry per-layer strides for distinct-head-dim models and are still rejected.
    /// Non-distinct (uniform) models skip this entirely — every cache type is valid.
    /// </summary>
    private void GuardKvCacheHeadDim(IKvCache? kvCache)
    {
        if (kvCache is null || !HasDistinctPerLayerHeadDim)
            return;

        var geom = KvGeometry.FromConfig(Config);

        if (kvCache is IPerLayerKvCache perLayer)
        {
            if (perLayer.LayerCount != geom.LayerCount)
                throw new ArgumentException(
                    $"KV-cache layer count {perLayer.LayerCount} does not match model layer count "
                    + $"{geom.LayerCount}.", nameof(kvCache));
            for (int l = 0; l < geom.LayerCount; l++)
            {
                if (perLayer.KvStrideOf(l) != geom.KvStrideOf(l))
                    throw new ArgumentException(
                        $"KV-cache geometry mismatch at layer {l}: cache stride {perLayer.KvStrideOf(l)} "
                        + $"!= model stride {geom.KvStrideOf(l)}. Build the cache with "
                        + "KvGeometry.FromConfig(Config).", nameof(kvCache));
            }
            return;
        }

        throw new NotSupportedException(
            $"A model with per-layer KV row widths (Gemma 4 global_head_dim {Config.GlobalHeadDim?.ToString() ?? "n/a"} vs head_dim "
            + $"{Config.HeadDim}; per-layer KV-head counts {Config.NumKvHeads} vs {Config.NumGlobalKvHeads?.ToString() ?? "n/a"}, e.g. MiMo-V2) requires a per-layer-strided KV-cache. Only the contiguous F32 "
            + $"SimpleKvCache carries per-layer strides today; the supplied "
            + $"{kvCache.GetType().Name} does not. Build a SimpleKvCache with "
            + "KvGeometry.FromConfig(Config) (F32) or run cacheless. Per-layer quantized / paged "
            + "KV strides are tracked as future work.");
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => Forward(tokenIds, positions, deviceId, kvCache: null);

    /// <summary>
    /// LoRA-aware forward. When <paramref name="adapter"/> is non-null, each
    /// adapted projection adds <c>scale × (x · B) · A</c> on top of the base
    /// projection. When null, this is byte-equivalent to the 4-arg overload.
    /// </summary>
    /// <remarks>
    /// MoE FFN sites are not adapted in this Phase 4a slice — if the model
    /// has any MoE layer AND <paramref name="adapter"/> targets a gate / up /
    /// down projection, the call throws <see cref="NotSupportedException"/>.
    /// MLA-specific projections (DeepSeek-V2/V3 q_a_proj, kv_a_proj_with_mqa,
    /// …) are also out of scope and silently passed through.
    /// </remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, adapter, lastTokenLogitsOnly: false);

    /// <summary>
    /// Adapter-aware forward with the <paramref name="lastTokenLogitsOnly"/> hint (shared by the
    /// public adapter overload and <see cref="ForwardBatch"/>).
    /// </summary>
    /// <param name="tokenIds">Input token IDs for this step.</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <param name="kvCache">Optional KV-cache.</param>
    /// <param name="adapter">Optional LoRA adapter; <see langword="null"/> for the base model.</param>
    /// <param name="lastTokenLogitsOnly">When true and there is more than one token, return only the last row.</param>
    /// <returns>Logits <c>[1, vocab]</c> when the hint applies, otherwise <c>[seqLen, vocab]</c>.</returns>
    private ITensor ForwardWithAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                                       int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, bool lastTokenLogitsOnly)
    {
        if (adapter is null)
            return Forward(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly);

        ValidateAdapterForModel(adapter);

        // Phase 4d.6 — eager transposed-A materialisation. The outer-product
        // stage-2 fast path needs a [rank, outputDim] view of A; building it
        // is O(outputDim × rank) per (layer, proj) — a few ms total for a
        // typical Llama-3.2-1B / rank=16 adapter. PrewarmAdapter is
        // idempotent so the actual cost is paid only on first activation;
        // hoisting it out of the per-Apply lazy path eliminates first-token
        // latency contamination AND smooths low-iteration BDN measurement
        // variance. No-op for rank != 16 or non-AVX-512 hosts.
        LoraStage2.PrewarmAdapter(LoraAdapter.AsConcrete(adapter));

        _currentAdapter = adapter;
        try
        {
            return Forward(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly);
        }
        finally
        {
            _currentAdapter = null;
        }
    }

    /// <summary>
    /// Mask-mode-aware forward (causal / bidirectional / hybrid). When
    /// <paramref name="maskSpec"/> is the causal default this is byte-identical to the
    /// adapter-aware overload — the mask spec only diverts the core attention masking for
    /// the non-causal modes.
    /// </summary>
    /// <remarks>
    /// Non-causal masking is wired through the cacheless GQA attention path only. A non-null
    /// <paramref name="kvCache"/> combined with a non-causal mask throws
    /// <see cref="NotSupportedException"/> — the canvas/KV-cache interaction is a later PR (#28).
    /// MLA layers are causal-only and likewise reject non-causal masks.
    /// </remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, AttentionMaskSpec maskSpec)
    {
        if (maskSpec.IsCausal)
            return Forward(tokenIds, positions, deviceId, kvCache, adapter);

        if (kvCache is not null)
            throw new NotSupportedException(
                "Non-causal attention (bidirectional / hybrid) is only supported on the cacheless "
                + "forward path. KV-cache wiring for the diffusion canvas is tracked separately (#28).");
        if (Config.MlaConfig is not null)
            throw new NotSupportedException(
                "Non-causal attention is not supported for MLA (DeepSeek-V2/V3) layers.");
        if (maskSpec.Mode == AttentionMaskMode.Hybrid && maskSpec.PrefixLength > tokenIds.Length)
            throw new ArgumentOutOfRangeException(nameof(maskSpec),
                $"Hybrid prefix length {maskSpec.PrefixLength} exceeds sequence length {tokenIds.Length}.");

        _currentMaskSpec = maskSpec;
        _currentAdapter = adapter;
        try
        {
            if (adapter is not null)
            {
                ValidateAdapterForModel(adapter);
                LoraStage2.PrewarmAdapter(LoraAdapter.AsConcrete(adapter));
            }
            return Forward(tokenIds, positions, deviceId, kvCache: null);
        }
        finally
        {
            _currentAdapter = null;
            _currentMaskSpec = AttentionMaskSpec.Causal;
        }
    }

    /// <inheritdoc/>
    public void SetDiffusionSelfCond(ReadOnlySpan<float> prevCanvasLogits, int canvasLen, float scUse)
    {
        // Stash the previous step's canvas logits for the canvas region-embed in the
        // NEXT forward. scUse == 0 (step 0) ⇒ no SC: clear the buffer so the region
        // embed keeps the byte-identical zero-SC rms_noscale path. We copy into a model-
        // owned buffer (the caller's span is a view into a pooled/disposed tensor).
        if (scUse > 0f && !prevCanvasLogits.IsEmpty && canvasLen > 0)
        {
            int need = canvasLen * Config.VocabSize;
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

    /// <inheritdoc/>
    /// <remarks>
    /// Supported only on the diffusion-gemma backbone (the Gemma-4 tower with a non-null
    /// <see cref="ModelConfig.DiffusionConfig"/>). PKV reuses the per-layer prompt K/V across
    /// denoise steps; the cacheless unified forward remains the default and is unaffected.
    /// </remarks>
    public bool SupportsDiffusionPromptKv =>
        Config.DiffusionConfig is not null && _weights.Layers.Length > 0
        && _weights.Layers[0].Gemma4 is not null;

    /// <inheritdoc/>
    public void DiffusionPrefillPromptKv(
        ReadOnlySpan<int> promptTokens, ReadOnlySpan<int> positions, DiffusionPromptKvStore store)
        => DiffusionPrefillPromptKv(promptTokens, positions, store, adapter: null);

    /// <inheritdoc/>
    public void DiffusionPrefillPromptKv(
        ReadOnlySpan<int> promptTokens, ReadOnlySpan<int> positions, DiffusionPromptKvStore store, ILoraAdapter? adapter)
    {
        ArgumentNullException.ThrowIfNull(store);
        if (!SupportsDiffusionPromptKv)
            throw new NotSupportedException(
                "DiffusionPrefillPromptKv requires a diffusion-gemma (Gemma-4) model.");
        if (promptTokens.Length == 0)
            throw new ArgumentException("Prompt must be non-empty for PKV prefill.", nameof(promptTokens));
        if (promptTokens.Length != positions.Length)
            throw new ArgumentException("promptTokens and positions length mismatch.", nameof(positions));

        // Validate the adapter BEFORE touching the store: a refused adapter must leave the store exactly as it was
        // (BeginPrefill resets it, so validating after would wipe a previously valid prompt KV on a refusal).
        if (adapter is not null)
        {
            ValidateAdapterForModel(adapter);
            LoraStage2.PrewarmAdapter(LoraAdapter.AsConcrete(adapter));
        }

        int p = promptTokens.Length;
        int numLayers = Config.NumLayers;
        // Per-layer KV block width (nKvHead*headDim) — differs for sliding vs global layers.
        Span<int> kvBlockElems = numLayers <= 256 ? stackalloc int[numLayers] : new int[numLayers];
        for (int l = 0; l < numLayers; l++)
            kvBlockElems[l] = GetLayerKvHeads(l) * Config.GetLayerHeadDim(l);
        store.BeginPrefill(p, kvBlockElems);

        // Run a prompt-only causal forward (Hybrid(P) with P == seqLen ⇒ every row is in the
        // causal prefix, so the region-embed and region scalar deltas are inert exactly as the
        // unified path's prompt rows). RunGemma4Layer captures K/V per layer while _pkvPhase is
        // Prefill. No SC on the prompt (the generator clears SC before prefill). No KV-cache.
        _pkvStore = store;
        _pkvPromptLen = p;
        _pkvPhase = DiffusionKvPhase.Prefill;
        _currentMaskSpec = AttentionMaskSpec.Hybrid(p);
        _currentAdapter = adapter;   // prompt K/V are captured WITH the adapter, exactly as the unified forward computes them (#2143)
        try
        {
            RunLayersAndFinalNormCore(promptTokens, positions, kvCache: null);
            // No LM head needed for prefill — we only want the captured K/V. (Running the head
            // would be wasted work; the store now holds every layer's prompt K/V.)
        }
        finally
        {
            _pkvPhase = DiffusionKvPhase.None;
            _pkvStore = null;
            _pkvPromptLen = 0;
            _currentAdapter = null;
            _currentMaskSpec = AttentionMaskSpec.Causal;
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
        if (!SupportsDiffusionPromptKv)
            throw new NotSupportedException(
                "DiffusionDecodeWithPromptKv requires a diffusion-gemma (Gemma-4) model.");
        if (store.PromptLen <= 0)
            throw new InvalidOperationException("PKV store is empty — run DiffusionPrefillPromptKv first.");
        if (canvasTokens.Length == 0)
            throw new ArgumentException("Canvas must be non-empty for PKV decode.", nameof(canvasTokens));
        if (canvasTokens.Length != positions.Length)
            throw new ArgumentException("canvasTokens and positions length mismatch.", nameof(positions));

        if (adapter is not null)
        {
            ValidateAdapterForModel(adapter);
            LoraStage2.PrewarmAdapter(LoraAdapter.AsConcrete(adapter));
        }
        _pkvStore = store;
        _pkvPromptLen = store.PromptLen;
        _currentAdapter = adapter;
        _pkvPhase = DiffusionKvPhase.Decode;
        // Bidirectional mask spec so the region-embed (p == 0 ⇒ all C rows are canvas) and the
        // region per-layer scalar (regionP == 0 ⇒ all C rows use layer_output_scale) treat every
        // decode row as a canvas row. The actual canvas↔[prompt|canvas] attention is built inside
        // RunGemma4Layer from the cached prompt K/V (the mask spec's attention mode is overridden
        // there for the Decode phase).
        _currentMaskSpec = AttentionMaskSpec.Bidirectional;
        try
        {
            RunLayersAndFinalNormCore(canvasTokens, positions, kvCache: null);
            return RunLmHead(canvasTokens.Length, deviceId);
        }
        finally
        {
            _pkvPhase = DiffusionKvPhase.None;
            _pkvStore = null;
            _pkvPromptLen = 0;
            _currentAdapter = null;
            _currentMaskSpec = AttentionMaskSpec.Causal;
        }
    }

    /// <summary>
    /// Runs a forward pass with optional KV-cache. When <paramref name="kvCache"/> is provided,
    /// K/V projections are stored in the cache after RoPE, and attention reads from the full
    /// cached context — enabling O(1) per-token decode instead of O(n) recomputation.
    /// </summary>
    /// <param name="tokenIds">Input token IDs for this step (all prompt tokens for prefill, single token for decode).</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for computation.</param>
    /// <param name="kvCache">Optional KV-cache. When null, behaves identically to the uncached forward pass.</param>
    /// <returns>Logits tensor of shape [seqLen, vocab_size] for all input positions.</returns>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache)
    {
        RunLayersAndFinalNormCore(tokenIds, positions, kvCache);
        return RunLmHead(tokenIds.Length, deviceId);
    }

    /// <summary>
    /// Runs a contiguous window of this model's layers standalone, entering from token ids
    /// (<paramref name="firstLayer"/> is 0) or from a boundary hidden state, and leaving the
    /// residual stream at the window's far edge.
    /// </summary>
    /// <remarks>
    /// <para>This is the layer-cycling entry point (issue #395). It runs the same trunk loop the
    /// whole-model forward runs, restricted to <c>[firstLayer, firstLayer + layerCount)</c>, with no
    /// final norm and no LM head — apply those with <see cref="ApplyOutputHead"/>.</para>
    /// <para><b>Scope.</b> Only the plain dense / GQA-and-MoE trunk is windowable. Every architecture
    /// whose forward carries cross-layer state or a whole-trunk pre/post pass is rejected up front by
    /// <see cref="GuardLayerWindowSupported"/> rather than silently producing a plausible wrong
    /// number: Gemma-4 (per-layer embeddings, shared-KV donor stash), Gemma-3n (AltUp streams built
    /// before the first layer and collapsed after the last), MLA (persistent per-layer latent/expanded
    /// KV state), and diffusion-gemma (region embedding + self-conditioning). Layer-local features —
    /// per-layer sliding windows, per-layer RoPE tables, per-layer head dims, MoE FFNs — all resolve
    /// from the absolute layer index and are window-safe.</para>
    /// </remarks>
    /// <param name="tokenIds">Token ids; required when <paramref name="firstLayer"/> is 0, else ignored.</param>
    /// <param name="hiddenIn">
    /// Row-major <c>[seqLen, HiddenSize]</c> boundary hidden state to resume from. Required when
    /// <paramref name="firstLayer"/> is greater than 0; empty for the first window.
    /// </param>
    /// <param name="positions">Absolute position id per row; its length defines <c>seqLen</c>.</param>
    /// <param name="firstLayer">First global layer index to execute.</param>
    /// <param name="layerCount">Number of layers to execute; at least one.</param>
    /// <param name="hiddenOut">Destination for the <c>[seqLen, HiddenSize]</c> residual stream leaving the window.</param>
    /// <exception cref="NotSupportedException">This model's architecture cannot be windowed.</exception>
    /// <exception cref="ArgumentOutOfRangeException">The window falls outside the layer range.</exception>
    /// <exception cref="ArgumentException">A required span is empty or wrongly sized.</exception>
    internal void ForwardLayerWindow(
        ReadOnlySpan<int> tokenIds, ReadOnlySpan<float> hiddenIn, ReadOnlySpan<int> positions,
        int firstLayer, int layerCount, Span<float> hiddenOut)
    {
        GuardLayerWindowSupported();

        ArgumentOutOfRangeException.ThrowIfNegative(firstLayer);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(layerCount);
        if (firstLayer + layerCount > Config.NumLayers)
            throw new ArgumentOutOfRangeException(nameof(layerCount),
                $"Layer window [{firstLayer}..{firstLayer + layerCount}) falls outside the " +
                $"{Config.NumLayers}-layer trunk.");

        int seqLen = positions.Length;
        if (seqLen == 0)
            throw new ArgumentException("positions must be non-empty.", nameof(positions));
        if (hiddenIn.IsEmpty && tokenIds.Length != seqLen)
            throw new ArgumentException("tokenIds and positions must have equal length.", nameof(tokenIds));

        long need = (long)seqLen * Config.HiddenSize;
        if (!hiddenIn.IsEmpty && hiddenIn.Length < need)
            throw new ArgumentException(
                $"hiddenIn must hold {seqLen}x{Config.HiddenSize} floats; got {hiddenIn.Length}.", nameof(hiddenIn));
        if (hiddenOut.Length < need)
            throw new ArgumentException(
                $"hiddenOut must hold {seqLen}x{Config.HiddenSize} floats; got {hiddenOut.Length}.", nameof(hiddenOut));

        RunLayerRangeCore(tokenIds, hiddenIn, positions, kvCache: null,
                          firstLayer, layerCount, hiddenOut, taps: null, out _);
    }

    /// <summary>Applies the final output norm + LM head to a post-trunk hidden state, all rows.</summary>
    /// <param name="hidden">Row-major <c>[seqLen, HiddenSize]</c> hidden state leaving the last layer.</param>
    /// <param name="seqLen">Number of rows in <paramref name="hidden"/>.</param>
    /// <param name="deviceId">Target device for the returned tensor.</param>
    /// <returns>A caller-owned <c>[seqLen, VocabSize]</c> FP32 logits tensor.</returns>
    /// <remarks>
    /// Reuses the same <see cref="ApplyFinalNorm"/> + <c>RunLmHead</c> pair the whole-model forward
    /// ends with — including the optional Gemma final-logit soft-cap — so a cycled result is
    /// numerically identical to the un-cycled one rather than merely close.
    /// </remarks>
    internal unsafe ITensor ApplyOutputHead(ReadOnlySpan<float> hidden, int seqLen, int deviceId)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(seqLen);
        int hiddenSize = Config.HiddenSize;
        if (hidden.Length < (long)seqLen * hiddenSize)
            throw new ArgumentException(
                $"hidden must hold {seqLen}x{hiddenSize} floats; got {hidden.Length}.", nameof(hidden));

        _state.EnsureCapacity(seqLen);
        hidden[..(seqLen * hiddenSize)].CopyTo(new Span<float>((float*)_state.HiddenState, seqLen * hiddenSize));
        ApplyFinalNorm(seqLen);
        return RunLmHead(seqLen, deviceId);
    }

    /// <summary>
    /// Rejects the architectures whose forward pass is not expressible as an independent slice of the
    /// layer loop. See <see cref="ForwardLayerWindow"/> remarks for why each one is excluded.
    /// </summary>
    private void GuardLayerWindowSupported()
    {
        static NotSupportedException Reject(string what) => new(
            $"TransformerModel.ForwardLayerWindow does not support {what}: its forward pass carries "
            + "state across the whole trunk, so an isolated layer window would silently compute a "
            + "different result. Layer cycling (issue #395) is limited to the plain dense / GQA path.");

        if (Config.DiffusionConfig is not null) throw Reject("diffusion (diffusion-gemma) models");
        if (Config.MlaConfig is not null) throw Reject("MLA (DeepSeek-V2/V3) models");
        if (Config.Gemma3n is not null) throw Reject("Gemma-3n (AltUp multi-stream) models");
        if (Config.NumSharedKvLayers > 0) throw Reject("shared-KV (Gemma-4 E2B/E4B) models");
        if (_weights.PerLayerEmbedding is not null) throw Reject("per-layer-embedding (Gemma-4 dense tower) models");
        if (_weights.Layers.Length > 0 && _weights.Layers[0].Gemma4 is not null) throw Reject("Gemma-4 models");
        if (DebugMaxLayers != 0)
            throw new NotSupportedException(
                "TransformerModel.ForwardLayerWindow cannot be combined with DebugMaxLayers, which "
                + "truncates the trunk and would make the window range mean something else.");
    }

    /// <summary>
    /// Hint-aware forward (#933). With <paramref name="lastTokenLogitsOnly"/> and more than one token, only the
    /// LAST row goes through the LM head (<c>[1, vocab]</c>): a 262k-vocab head over a 512-token prefill is
    /// 6-10% of the CPU forward for logits nobody reads. The row is computed by the same n == 1 kernel arm as
    /// a decode step, which the batch-invariance guarantee (#530) makes bit-identical to the full-rows result.
    /// </summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, bool lastTokenLogitsOnly)
    {
        RunLayersAndFinalNormCore(tokenIds, positions, kvCache);
        return RunLmHead(tokenIds.Length, deviceId, lastTokenLogitsOnly && tokenIds.Length > 1);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Runs exactly the same graph as <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>
    /// up to and including the final output norm, then stops: the LM head is not evaluated.
    /// This is the tensor llama.cpp names <c>result_norm</c> and assigns to <c>res-&gt;t_embd</c>
    /// (<c>src/models/llama.cpp</c>), i.e. the tensor its pooling operates on
    /// (<c>llm_graph_context::build_pooling</c>).
    /// </remarks>
    public ITensor ForwardHidden(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
    {
        if (Config.BidirectionalAttention)
        {
            // EmbeddingGemma: bidirectional attention with symmetric sliding windows (llama.cpp causal_attn = false).
            _currentMaskSpec = AttentionMaskSpec.SymmetricWindow;
            try { RunLayersAndFinalNormCore(tokenIds, positions, kvCache: null); }
            finally { _currentMaskSpec = AttentionMaskSpec.Causal; }
            ApplyEmbeddingDenseHeads(tokenIds.Length);
        }
        else
        {
            RunLayersAndFinalNormCore(tokenIds, positions, kvCache: null);
        }

        int seqLen = tokenIds.Length;
        int hiddenSize = Config.HiddenSize;
        float* hidden = (float*)_state.HiddenState;

        var result = UnmanagedTensor.Allocate(new TensorShape(seqLen, hiddenSize), DType.Float32, deviceId);
        new ReadOnlySpan<float>(hidden, seqLen * hiddenSize)
            .CopyTo(new Span<float>((void*)result.DataPointer, seqLen * hiddenSize));
        return result;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Runtime LoRA on the embedding forward (#2163): the same per-site hooks the logits forward applies (attention q/k/v/o, dense FFN gate/up/down), so a decoder
    /// embedder (Qwen3-Embedding) and EmbeddingGemma take an adapter exactly as chat does. The EmbeddingGemma post-pooling dense heads and the embeddings are not adapted.
    /// </remarks>
    public ITensor ForwardHidden(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, ILoraAdapter? adapter)
    {
        if (adapter is null) return ForwardHidden(tokenIds, positions, deviceId);
        // The embedding forward returns the final-normed hidden rows and never reaches the LM head: an adapter with a head site would lose it silently (#2334).
        if (LoraModelSites.Head(adapter) is not null)
            throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' adapts 'lm_head', but the embedding forward (ForwardHidden) returns the hidden rows before the LM head, so that site has no effect there; the adapter is refused rather than half applied.");
        ValidateAdapterForModel(adapter);
        LoraStage2.PrewarmAdapter(LoraAdapter.AsConcrete(adapter));
        _currentAdapter = adapter;
        try { return ForwardHidden(tokenIds, positions, deviceId); }
        finally { _currentAdapter = null; }
    }

    /// <inheritdoc/>
    public void ForwardHiddenBatch(IReadOnlyList<int[]> sequences, IEmbeddingModel.HiddenStateConsumer consume, int deviceId, ILoraAdapter? adapter)
    {
        ArgumentNullException.ThrowIfNull(sequences);
        ArgumentNullException.ThrowIfNull(consume);
        for (int i = 0; i < sequences.Count; i++)
        {
            int[] tokens = sequences[i];
            var positions = new int[tokens.Length];
            for (int p = 0; p < positions.Length; p++) positions[p] = p;
            using var hidden = ForwardHidden(tokens, positions, deviceId, adapter);
            consume(i, new ReadOnlySpan<float>((void*)hidden.DataPointer, tokens.Length * Config.HiddenSize));
        }
    }

    /// <summary>
    /// EmbeddingGemma post-pooling heads <c>dense_3(dense_2(pooled))</c> (bias-free, identity activation; llama.cpp
    /// <c>build_dense_out</c>). Both heads are linear and every supported pooling (mean, CLS, last) is a fixed linear
    /// row combination, so <c>dense(pool(h)) == pool(dense(h))</c> up to float rounding: the heads are applied to each
    /// token row here and the caller's ordinary pooling and normalisation produce the final vector. This keeps
    /// every <see cref="IEmbeddingModel"/> consumer (CLI, server, batcher, bench) unchanged. In place on the final
    /// hidden state, in row chunks so the 3072-wide intermediate stays small. No-op when the GGUF has no dense tensors.
    /// </summary>
    private void ApplyEmbeddingDenseHeads(int seqLen)
    {
        var heads = _weights.EmbeddingDense;
        if (heads is null) return;

        const int ChunkRows = 128;
        int hiddenSize = Config.HiddenSize;
        float* hidden = (float*)_state.HiddenState;
        float* mid = (float*)NativeMemory.AlignedAlloc((nuint)((long)ChunkRows * heads.Out2 * sizeof(float)), 64);
        try
        {
            for (int row = 0; row < seqLen; row += ChunkRows)
            {
                int n = Math.Min(ChunkRows, seqLen - row);
                float* chunk = hidden + (long)row * hiddenSize;
                Gemm(heads.Ptr2, heads.Qt2, chunk, mid, heads.Out2, heads.In2, n, null);
                Gemm(heads.Ptr3, heads.Qt3, mid, chunk, heads.Out3, heads.In3, n, null);
            }
        }
        finally
        {
            NativeMemory.AlignedFree(mid);
        }
    }

    /// <inheritdoc/>
    public PoolingType? DeclaredPoolingType => Config.PoolingType;

    /// <summary>The effective sliding-window size for <paramref name="layer"/> (see <see cref="ModelConfig.SlidingWindowOf"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int? GetLayerSlidingWindow(int layer) => Config.SlidingWindowOf(layer);

    /// <inheritdoc/>
    /// <remarks>Every cached read goes through <see cref="AttendCachedF32"/> or the quantized kernel, which both apply the row base.</remarks>
    public bool SupportsCompactSlidingKv => true;

    /// <inheritdoc/>
    /// <remarks>
    /// Every attention arm of this host goes through <see cref="AttendQuantizedKv"/>, which reads a <see cref="ITurboQuantKvCache"/> in
    /// place in code space, so the host-independent geometry check is the whole answer. MLA layers keep their own latent KV and are
    /// refused by it (#1899); Gemma-3n's <c>RunGemma3nLayer</c> attends through <see cref="AttendCachedF32"/> (<c>GetKeysRef</c>), which an in-place
    /// cache cannot serve, so it is refused here (#1892); the other host classes (hybrids, recurrent, Qwen4Exp) keep the interface default (#1900).
    /// </remarks>
    public bool SupportsInPlaceTurboQuant(KvCacheConfig kv) => Config.Gemma3n is null && TurboQuantInPlaceSupport.Eligible(kv, Config);

    /// <summary>
    /// Causal attention of <paramref name="seqQ"/> queries over the F32 rows cached for <paramref name="cacheLayer"/>,
    /// or over an <see cref="IPagedKvCache"/>'s blocks in place (F16/Q8_0, no staging). Applies a compact sliding-window cache's row base (<see cref="IWindowedKvCache"/>, #1169): the kernel sees rows
    /// <c>[base, CurrentLength)</c> and a query offset shifted by the same base.
    /// </summary>
    private void AttendCachedF32(float* q, IKvCache kvCache, int cacheLayer, float* output, int seqQ, int positionOffset,
        int numHeads, int numKvHeads, int headDim, float scale, int? slidingWindow, float softCap, float[]? sinks = null)
    {
        // Paged cache (#1268): read the F16/Q8_0 blocks in place, no contiguous gather.
        if (kvCache is IPagedKvCache paged)
        {
            Attention.Execute(q, paged, cacheLayer, output, seqQ, numHeads, numKvHeads, headDim, positionOffset, scale,
                _threadPool, slidingWindow, softCap, sinks);
            return;
        }

        int rowBase = (kvCache as IWindowedKvCache)?.RowBaseOf(cacheLayer) ?? 0;
        var cachedK = kvCache.GetKeysRef(cacheLayer);
        var cachedV = kvCache.GetValuesRef(cacheLayer);
        Attention.Execute(q, (float*)cachedK.DataPointer, (float*)cachedV.DataPointer, output,
            seqQ, kvCache.CurrentLength - rowBase, numHeads, numKvHeads, headDim, positionOffset - rowBase, scale,
            _threadPool, slidingWindow, softCap, AttentionMaskMode.Causal, 0, sinks);
    }

    /// <summary>
    /// Per-pair frequency divisors realising GGUF/HF <c>linear</c> RoPE scaling on the GLOBAL (full-attention)
    /// table — Gemma-3 4B+ (factor 8, llama.cpp <c>freq_scale = 1/8</c> on global layers only). Linear
    /// scaling is exactly "angle = pos * theta^(-2i/d) / factor", i.e. the proportional-rope factor table
    /// with a constant factor. Returns null when the table is unscaled.
    /// </summary>
    internal static float[]? LinearGlobalRopeFactors(RoPEConfig? global, int ropeDim)
    {
        if (global is not { ScalingType: RoPEScalingType.Linear } g || g.ScalingFactor <= 1.0f)
            return null;
        var f = new float[ropeDim / 2];
        Array.Fill(f, g.ScalingFactor);
        return f;
    }

    /// <summary>
    /// Resolves the per-attention-type RoPE table set + rotated-dim + element
    /// pairing for <paramref name="layer"/>. Returns the secondary (global)
    /// table — different base theta and optional partial-rotary — for the
    /// full-attention layers when a global RoPE table is present (Gemma 4);
    /// otherwise returns the primary (sliding) table. When no global table
    /// exists every layer uses the primary table, so non-Gemma-4 architectures
    /// are unaffected.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private (float[] Cos, float[] Sin, int RopeDim, RoPEType Type) GetLayerRope(int layer)
    {
        if (_state.GlobalCosTable is float[] gCos && _state.GlobalSinTable is float[] gSin
            && Config.IsFullAttentionLayer(layer))
        {
            return (gCos, gSin, _state.GlobalRopeDim, _globalRopeType);
        }
        return (_state.CosTable, _state.SinTable, _ropeDim, _ropeType);
    }

    /// <summary>
    /// Resolves the KV-head count for <paramref name="layer"/>. Full-attention
    /// layers use <see cref="ModelConfig.NumGlobalKvHeads"/> when set (Gemma 4);
    /// sliding-window layers and every other architecture use
    /// <see cref="ModelConfig.NumKvHeads"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private int GetLayerKvHeads(int layer)
    {
        if (Config.NumGlobalKvHeads is int g && Config.IsFullAttentionLayer(layer))
            return g;
        return Config.NumKvHeads;
    }

    /// <summary>
    /// Grouped MoE FFN for DeepSeek-family layers whose routed experts stay in the raw GGUF quant
    /// view and/or use sigmoid + selection-bias routing (#742). Reads the FFN-normed activations
    /// from <paramref name="normOut"/> and writes routed + shared expert output back to it.
    /// </summary>
    private unsafe void ForwardMoeGrouped(MoeLayerWeights moe, int layer, int seqLen, int hiddenSize, float* normOut)
    {
        int numExperts = moe.NumExperts;
        int k = moe.NumExpertsPerTok;
        int intermediate = moe.IntermediateSize;
        int total = seqLen * k;

        int[] assignExpertBuf = System.Buffers.ArrayPool<int>.Shared.Rent(total);
        float[] assignWeightBuf = System.Buffers.ArrayPool<float>.Shared.Rent(total);
        int[] bucketCursorsBuf = System.Buffers.ArrayPool<int>.Shared.Rent(numExperts + 1);
        int[] bucketTokensBuf = System.Buffers.ArrayPool<int>.Shared.Rent(total);
        int[] bucketSlotsBuf = System.Buffers.ArrayPool<int>.Shared.Rent(total);
        int[] uniqueBuf = System.Buffers.ArrayPool<int>.Shared.Rent(numExperts);
        try
        {
            Span<int> assignExpert = assignExpertBuf.AsSpan(0, total);
            Span<float> assignWeight = assignWeightBuf.AsSpan(0, total);
            Span<int> bucketCursors = bucketCursorsBuf.AsSpan(0, numExperts + 1);
            Span<int> bucketTokens = bucketTokensBuf.AsSpan(0, total);
            Span<int> bucketSlots = bucketSlotsBuf.AsSpan(0, total);
            Span<int> unique = uniqueBuf.AsSpan(0, numExperts);

            long _tr = DotLLM.Cpu.CpuStageProf.T();
            int uniqueCount = MoeSwiGluMlp.Route(
                hidden: new ReadOnlySpan<float>(normOut, seqLen * hiddenSize),
                gateWeights: moe.Gate,
                assignExpert: assignExpert, assignWeight: assignWeight,
                bucketCursors: bucketCursors, bucketTokens: bucketTokens, bucketSlots: bucketSlots,
                uniqueExperts: unique,
                numExperts: numExperts, numExpertsPerTok: k,
                hiddenSize: hiddenSize, seqLen: seqLen,
                normTopKProb: moe.NormTopKProb,
                sigmoidGating: moe.SigmoidGating,
                selectionBias: moe.SelectionBias is null ? default : moe.SelectionBias.AsSpan(),
                weightsScale: moe.WeightsScale,
                pool: _threadPool,
                loraAdapter: _currentAdapter, loraLayer: layer, routerLora: true);
            DotLLM.Cpu.CpuStageProf.E(4, _tr);

            bool raw = moe.HasRawQuantView;
            QuantizationType gateQt = raw ? moe.GateExpsRawQt : QuantizationType.F32;
            QuantizationType upQt = raw ? moe.UpExpsRawQt : QuantizationType.F32;
            QuantizationType downQt = raw ? moe.DownExpsRawQt : QuantizationType.F32;
            long gateRowBytes = raw ? Dequantize.RowByteSize((long)intermediate * hiddenSize, gateQt) : 0;
            long upRowBytes = raw ? Dequantize.RowByteSize((long)intermediate * hiddenSize, upQt) : 0;
            long downRowBytes = raw ? Dequantize.RowByteSize((long)hiddenSize * intermediate, downQt) : 0;

            MoeSwiGluMlp.ExecuteRoutedFromAssignments(
                hidden: new ReadOnlySpan<float>(normOut, seqLen * hiddenSize),
                gateExpsRawBase: raw ? moe.GateExpsRaw : 0, gateExpsQt: gateQt, gateExpsRowBytes: gateRowBytes,
                gateExpsF32Ptrs: raw ? ReadOnlySpan<nint>.Empty : moe.W1,
                upExpsRawBase: raw ? moe.UpExpsRaw : 0, upExpsQt: upQt, upExpsRowBytes: upRowBytes,
                upExpsF32Ptrs: raw ? ReadOnlySpan<nint>.Empty : moe.W3,
                downExpsRawBase: raw ? moe.DownExpsRaw : 0, downExpsQt: downQt, downExpsRowBytes: downRowBytes,
                downExpsF32Ptrs: raw ? ReadOnlySpan<nint>.Empty : moe.W2,
                assignExpert: assignExpert, assignWeight: assignWeight,
                bucketCursors: bucketCursors, bucketTokens: bucketTokens, bucketSlots: bucketSlots,
                uniqueExperts: unique, uniqueExpertCount: uniqueCount,
                output: new Span<float>(normOut, seqLen * hiddenSize),
                numExperts: numExperts, numExpertsPerTok: k,
                hiddenSize: hiddenSize, intermediateSize: intermediate, seqLen: seqLen,
                sharedGateProj: moe.SharedGateProj, sharedUpProj: moe.SharedUpProj,
                sharedDownProj: moe.SharedDownProj,
                sharedIntermediateSize: moe.SharedIntermediateSize,
                sharedExpertGate: moe.SharedExpertGate is not null
                    ? moe.SharedExpertGate.AsSpan() : ReadOnlySpan<float>.Empty,
                loraAdapter: _currentAdapter, loraLayer: layer,
                threadPool: _threadPool,
                // Flint's official file is Q4_1 throughout: the packed x Q8_1 dot is batch-invariant and ~10x the dequant fallback.
                packedLegacyExperts: Config.Architecture is DotLLM.Core.Configuration.Architecture.Flint or DotLLM.Core.Configuration.Architecture.Glm4Moe,
                sharedGateRaw: moe.SharedGateRaw, sharedGateRawQt: moe.SharedGateRawQt,
                sharedUpRaw: moe.SharedUpRaw, sharedUpRawQt: moe.SharedUpRawQt,
                sharedDownRaw: moe.SharedDownRaw, sharedDownRawQt: moe.SharedDownRawQt,
                gateExpsScale: moe.GateExpsScale, upExpsScale: moe.UpExpsScale, downExpsScale: moe.DownExpsScale,
                sharedGateScale: moe.SharedGateScale, sharedUpScale: moe.SharedUpScale, sharedDownScale: moe.SharedDownScale,
                sharedLora: moe.SharedGateProj.Length >= 1);
        }
        finally
        {
            System.Buffers.ArrayPool<int>.Shared.Return(assignExpertBuf);
            System.Buffers.ArrayPool<float>.Shared.Return(assignWeightBuf);
            System.Buffers.ArrayPool<int>.Shared.Return(bucketCursorsBuf);
            System.Buffers.ArrayPool<int>.Shared.Return(bucketTokensBuf);
            System.Buffers.ArrayPool<int>.Shared.Return(bucketSlotsBuf);
            System.Buffers.ArrayPool<int>.Shared.Return(uniqueBuf);
        }
    }

    /// <summary>
    /// Embedding lookup + transformer layer loop + final RMSNorm. Leaves the final
    /// hidden state in <c>_state.HiddenState[0..seqLen*hiddenSize]</c>. Used by both
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>
    /// (which then runs the lm_head per call) and <see cref="ForwardBatch"/> (which
    /// invokes this once per sequence, snapshots each result, then runs ONE batched
    /// lm_head GEMM on the stacked snapshot).
    /// </summary>
    private unsafe void RunLayersAndFinalNormCore(
        ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, IKvCache? kvCache)
    {
        if (!RunLayersAndFinalNormTry(tokenIds, positions, kvCache, out var abort))
            throw new DotLLM.Core.Diagnostics.ForwardAbortedException(abort);
    }

    /// <summary>
    /// <see cref="RunLayersAndFinalNormCore"/> without the exception: returns false when an abortable hidden-state tap aborted the
    /// pass (KV already rolled back; the final norm and everything after it skipped). With no tap attached this is one null check.
    /// </summary>
    private unsafe bool RunLayersAndFinalNormTry(
        ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, IKvCache? kvCache,
        out DotLLM.Core.Diagnostics.ForwardAbortInfo abort)
    {
        // #2359: a KV cache holds adapter-dependent K/V, so it is bound to the adapter that wrote it before anything of this forward touches it (position 0 rebinds).
        if (!LoraOwnershipGuardDisabled) KvAdapterOwnership.Bind(kvCache, KvAdapterOwnership.Applied(_currentAdapter), positions);
        var taps = _taps.Current;
        if (taps is not null)
            return RunLayersWithTaps(taps, tokenIds, positions, kvCache, out abort);
        abort = default;
        RunLayerRangeCore(tokenIds, ReadOnlySpan<float>.Empty, positions, kvCache,
                          firstLayer: 0, layerCount: -1, hiddenOut: Span<float>.Empty, taps: null, out _);
        return true;
    }

    private static void RollbackAfterFailure(IKvCache? kvCache, int kvEntry)
    {
        if (kvCache is null || kvEntry < 0 || kvCache.CurrentLength <= kvEntry) return;
        try { kvCache.Rollback(kvEntry); }
        catch (Exception ex) when (ex is NotSupportedException or InvalidOperationException) { /* windowed read-only cache: best effort */ }
    }

    private unsafe bool RunLayersWithTaps(
        DotLLM.Core.Diagnostics.HiddenStateTapRegistry.Snapshot taps,
        ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, IKvCache? kvCache,
        out DotLLM.Core.Diagnostics.ForwardAbortInfo abort)
    {
        DotLLM.Core.Diagnostics.HiddenStateTapRegistry.PathCounters.AddTapForward();
        _tapStep++;
        // Every tapped forward records the entry length (free): a callback that throws must not leave KV half-advanced (#1920 I-1).
        int kvEntry = kvCache?.CurrentLength ?? -1;
        if (taps.HasAbortable && kvCache is not null)
        {
            // An abort must be able to undo this forward's KV writes. A cache that cannot truncate refuses here, before
            // anything is written: a no-op rollback to the current length is the probe.
            kvEntry = DotLLM.Core.Diagnostics.AbortableTapKvGuard.Checkpoint(kvCache, positions);
            DotLLM.Core.Diagnostics.HiddenStateTapRegistry.PathCounters.AddAbortCheckpoint();
        }
        bool done;
        try
        {
            done = RunLayerRangeCore(tokenIds, ReadOnlySpan<float>.Empty, positions, kvCache,
                                     firstLayer: 0, layerCount: -1, hiddenOut: Span<float>.Empty, taps, out abort);
        }
        catch
        {
            // A throwing tap callback (or any trunk failure on the tapped path): undo this forward's KV writes, then rethrow.
            RollbackAfterFailure(kvCache, kvEntry);
            throw;
        }
        if (!done)
        {
            if (kvCache is not null && kvEntry >= 0)
                kvCache.Rollback(kvEntry);
            DotLLM.Core.Diagnostics.HiddenStateTapRegistry.PathCounters.AddAbortedForward();
        }
        return done;
    }

    /// <summary>
    /// The single trunk implementation: embed (or resume from a boundary hidden state), run layers
    /// <c>[firstLayer, firstLayer + layerCount)</c>, then either export the residual stream
    /// (<paramref name="hiddenOut"/> non-empty — no final norm) or apply the final RMSNorm in place
    /// over <c>_state.HiddenState</c> for the caller's lm_head.
    /// </summary>
    /// <param name="tokenIds">Token ids; ignored when <paramref name="hiddenIn"/> is supplied.</param>
    /// <param name="hiddenIn">
    /// Row-major <c>[seqLen, hiddenSize]</c> boundary hidden state replacing the embedding lookup.
    /// Empty on the whole-model path.
    /// </param>
    /// <param name="positions">Absolute position id per row; its length defines <c>seqLen</c>.</param>
    /// <param name="kvCache">Optional KV-cache.</param>
    /// <param name="layerCount">Layers to execute, or <c>-1</c> for "the whole trunk".</param>
    /// <param name="firstLayer">First global layer index to execute.</param>
    /// <param name="hiddenOut">
    /// When non-empty, receives the residual stream leaving the last executed layer and the final
    /// norm is skipped.
    /// </param>
    /// <param name="taps">Hidden-state tap snapshot (null when none attached, and ignored for a layer window).</param>
    /// <param name="abort">Where an abortable tap stopped the pass, when the result is <see langword="false"/>.</param>
    /// <returns><see langword="false"/> when an abortable tap aborted the pass.</returns>
    private unsafe bool RunLayerRangeCore(
        ReadOnlySpan<int> tokenIds, ReadOnlySpan<float> hiddenIn, ReadOnlySpan<int> positions,
        IKvCache? kvCache, int firstLayer, int layerCount, Span<float> hiddenOut,
        DotLLM.Core.Diagnostics.HiddenStateTapRegistry.Snapshot? taps, out DotLLM.Core.Diagnostics.ForwardAbortInfo abort)
    {
        abort = default;
        // Taps ride the whole-model path only (a layer window starts or ends mid-trunk).
        if (!hiddenIn.IsEmpty || !hiddenOut.IsEmpty) taps = null;
        // A distinct per-layer head dim (Gemma 4 global_head_dim) is supported on
        // the cacheless path only — reject a KV-cache up front with a clear message.
        GuardKvCacheHeadDim(kvCache);

        if (Config.BidirectionalAttention && _currentMaskSpec.Mode != AttentionMaskMode.SymmetricWindow)
            throw new NotSupportedException(
                $"{Config.Architecture} is a bidirectional embedding tower: use IEmbeddingModel.ForwardHidden "
                + "(a causal Forward would silently produce wrong hidden states).");

        int maxSeq = Config.MaxSequenceLength;
        for (int i = 0; i < positions.Length; i++)
        {
            if ((uint)positions[i] >= (uint)maxSeq)
                throw new ArgumentOutOfRangeException(nameof(positions),
                    $"Position {positions[i]} at index {i} exceeds max sequence length {maxSeq}.");
        }

        // A window that starts above layer 0 carries no token ids, so `positions` — the one input
        // every entry mode supplies — defines the row count.
        int seqLen = hiddenIn.IsEmpty ? tokenIds.Length : positions.Length;
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        // Note: the per-head dimension is resolved PER LAYER inside the loop
        // (Config.GetLayerHeadDim) — Gemma 4 full-attention layers may use a
        // distinct GlobalHeadDim. Every other architecture collapses to the
        // uniform Config.HeadDim.
        int intermediateSize = Config.IntermediateSize;
        int vocabSize = Config.VocabSize;
        float eps = Config.NormEpsilon;

        _state.EnsureCapacity(seqLen);

        // Adaptive dispatch mode: spin-wait for decode (short, frequent dispatches),
        // event-based for prefill (long dispatches where kernel transition cost is negligible).
        _threadPool?.SetDispatchMode(seqLen == 1 ? DispatchMode.SpinWait : DispatchMode.EventBased);

        float* hidden = (float*)_state.HiddenState;
        float* residual = (float*)_state.Residual;
        float* normOut = (float*)_state.NormOutput;
        float* q = (float*)_state.Q;
        float* k = (float*)_state.K;
        float* v = (float*)_state.V;
        float* attnOut = (float*)_state.AttnOutput;
        float* ffnGate = (float*)_state.FfnGate;
        float* ffnUp = (float*)_state.FfnUp;
        float* siluOut = (float*)_state.SiluOutput;

        // 1. EMBEDDING LOOKUP — or, for a layer window that does not own the embedding, the
        // boundary residual stream saved by the preceding window.
        if (hiddenIn.IsEmpty)
        {
            EmbeddingLookup(tokenIds, hidden, hiddenSize, _currentAdapter);
            if (_imageSpans is not null) InjectImageRows(hidden, hiddenSize, positions);   // #2439: image rows replace the token rows, then take the embedding norm
            if (s_diagEmbedNoise != 0f)
            {
                var nr = new Random(1234);
                for (long i = 0; i < (long)seqLen * hiddenSize; i++) hidden[i] *= 1f + s_diagEmbedNoise * (float)(nr.NextDouble() * 2 - 1);
            }
        }
        else
            hiddenIn[..(seqLen * hiddenSize)].CopyTo(new Span<float>(hidden, seqLen * hiddenSize));

        // Diagnostic embedding hook (bug-#2 bisection): capture or replace the
        // scaled embedding before the layers. No-op on the normal path (null).
        Gemma4PostEmbeddingHook?.Invoke(hidden, -1, seqLen);

        if (taps is not null && taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PostEmbedding, -1)
            && !DispatchTap(taps, DotLLM.Core.Diagnostics.HookPoint.PostEmbedding, -1, hidden, seqLen, positions, out abort))
            return false;

        // 1b. DIFFUSION region embedding (diffusion-gemma only). The unified
        // [prompt | canvas] forward splits at P = _currentMaskSpec.PrefixLength
        // (the Hybrid prompt length / region split). Prompt rows [0, P) keep the
        // scaled embedding; canvas rows [P, seqLen) get an EXTRA weight-less
        // rms_norm(row, eps) (no scale) (diffusion-gemma.cpp:363-365,378-386).
        // Gated on DiffusionConfig so the autoregressive gemma4 / every other
        // architecture is byte-identical.
        //
        // SELF-CONDITIONING: on denoise steps > 0 (_scUse > 0 with prev canvas logits
        // set + the SC weights present), the canvas rms_noscale is applied to
        // (scaled_embed + sc_signal), where sc_signal is a gated GeGLU MLP over a soft
        // token-embedding of the previous step's canvas logits (dg_canvas_embed). On
        // step 0 (_scUse == 0) this term is skipped ⇒ exactly the zero-SC path.
        if (Config.DiffusionConfig is not null)
        {
            int p = _currentMaskSpec.Mode == AttentionMaskMode.Hybrid
                ? _currentMaskSpec.PrefixLength
                : 0;
            if (p < 0) p = 0;
            if (p > seqLen) p = seqLen;

            int canvasLen = seqLen - p;
            bool applySc = _scUse > 0f
                && _weights.SelfCond is not null
                && _scPrevLogits is not null
                && _scCanvasLen == canvasLen
                && canvasLen > 0;
            if (applySc)
            {
                // Add sc_signal to the canvas rows of `hidden` (scaled embeddings)
                // BEFORE the weight-less rms_norm. soft-embed sweeps the vocab once.
                ApplySelfConditioning(hidden, p, canvasLen, hiddenSize, eps);
            }

            for (int t = p; t < seqLen; t++)
            {
                var row = new Span<float>(hidden + t * hiddenSize, hiddenSize);
                RmsNorm.ExecuteUnit(row, eps, row);
            }
        }

        // 1c. Per-Layer Embeddings (PLE) — Gemma-4 dense text tower (E2B/E4B).
        // Build the per-layer input tensor [seq, numLayers*pleDim] ONCE from the
        // scaled main embedding (`hidden`) and the token-identity table, then inject
        // a gated residual into every layer's output inside the loop. Null for every
        // other architecture (buffers stay null, no work). Cross-backend: CUDA/Vulkan
        // would compute/upload this same buffer and reuse the identical injection.
        float* pleInputs = null, pleIdentity = null, pleGateScratch = null, pleProjScratch = null;
        var pleWeights = _weights.PerLayerEmbedding;
        int pleDim = pleWeights?.PerLayerDim ?? 0;
        int pleLp = pleWeights is not null ? Config.NumLayers * pleDim : 0;
        if (pleWeights is not null)
        {
            pleInputs = (float*)NativeMemory.AlignedAlloc((nuint)(sizeof(float) * seqLen * pleLp), 64);
            pleIdentity = (float*)NativeMemory.AlignedAlloc((nuint)(sizeof(float) * seqLen * pleLp), 64);
            pleGateScratch = (float*)NativeMemory.AlignedAlloc((nuint)(sizeof(float) * seqLen * pleDim), 64);
            pleProjScratch = (float*)NativeMemory.AlignedAlloc((nuint)(sizeof(float) * seqLen * hiddenSize), 64);

            // Token-identity gather: embed_tokens_per_layer[token] scaled by √pleDim.
            GatherPerLayerIdentity(tokenIds, pleIdentity, pleLp, MathF.Sqrt(pleDim),
                pleWeights.EmbedTokensPerLayer, pleWeights.EmbedTokensPerLayerQt);

            long _tp = G4Prof.T();
            // Combine with the context projection (output aliases projScratch = pleInputs).
            PerLayerEmbeddings.ComputeInputs(
                tokenIdentity: pleIdentity,
                inputsEmbeds: hidden,
                projWeight: (float*)pleWeights.ModelProjection,
                projNormWeight: pleWeights.ProjectionNorm,
                projScratch: pleInputs,
                output: pleInputs,
                seqLen: seqLen, hiddenSize: hiddenSize,
                numLayers: Config.NumLayers, pleDim: pleDim, eps: eps, pool: _threadPool);
            G4Prof.E(12,_tp);
        }

        // 1d. Shared-KV donor stash (Gemma-4 E2B/E4B, cacheless path only). The
        // trailing NumSharedKvLayers layers attend over the KV of the LAST own-KV
        // layer of their attention kind (llama.cpp reuse rule — see
        // ModelConfig.SharedKvDonorLayer). On the cacheless full-sequence forward
        // the donor layers stash their post-rope K / post-norm V here (slot 0 =
        // sliding donor, slot 1 = full donor); with a KV-cache the shared layers
        // read the donor's cache lines instead and the stash stays null.
        float* sharedKvK = null, sharedKvV = null;
        int sharedKvSlotStride = 0;
        if (Config.NumSharedKvLayers > 0 && kvCache is null)
        {
            int maxKvStride = Math.Max(
                Config.NumKvHeads * Config.HeadDim,
                (Config.NumGlobalKvHeads ?? Config.NumKvHeads) * (Config.GlobalHeadDim ?? Config.HeadDim));
            sharedKvSlotStride = seqLen * maxKvStride;
            nuint stashBytes = (nuint)(sizeof(float) * 2L * sharedKvSlotStride);
            sharedKvK = (float*)NativeMemory.AlignedAlloc(stashBytes, 64);
            sharedKvV = (float*)NativeMemory.AlignedAlloc(stashBytes, 64);
        }

        // 1e. Gemma-3n AltUp stream stack. Every decoder layer operates on
        // Config.Gemma3n!.NumInputs parallel hidden-state streams instead of one —
        // built once here from the (scaled, PLE-input-precomputed but not yet
        // injected) embedding via the model-level altup_projections, threaded
        // through the layer loop by RunGemma3nLayer (predict → attend/Laurel/MLP
        // the active stream → correct all streams), and collapsed back to a
        // single hidden vector below, after the last layer. Null for every other
        // architecture (buffers stay null, no work).
        // Pointer-array (not tensor-data) allocations use plain NativeMemory.Alloc —
        // stackalloc cannot target a pointer-to-pointer element type (CS0306).
        float** g3nStreams = null;
        float* g3nStreamsBacking = null;
        int g3nNumInputs = 0;
        if (Config.Gemma3n is { } g3nCfgOuter)
        {
            g3nNumInputs = g3nCfgOuter.NumInputs;
            g3nStreamsBacking = (float*)NativeMemory.AlignedAlloc(
                (nuint)(sizeof(float) * (long)g3nNumInputs * seqLen * hiddenSize), 64);
            g3nStreams = (float**)NativeMemory.Alloc((nuint)(sizeof(float*) * g3nNumInputs));
            for (int i = 0; i < g3nNumInputs; i++)
                g3nStreams[i] = g3nStreamsBacking + (long)i * seqLen * hiddenSize;

            float** altupProjPtrs = (float**)NativeMemory.Alloc((nuint)(sizeof(float*) * (g3nNumInputs - 1)));
            for (int i = 0; i < g3nNumInputs - 1; i++)
                altupProjPtrs[i] = (float*)_weights.Gemma3nAltUp!.AltUpProjections[i];

            Gemma3nAltUp.BuildInputStreams(hidden, g3nStreams, altupProjPtrs, seqLen, hiddenSize, g3nNumInputs);
            NativeMemory.Free(altupProjPtrs);
        }

        // 2. TRANSFORMER LAYERS
        var repackedLayers = _weights.RepackedLayers;
        int numLayers = DebugMaxLayers switch
        {
            < 0 => 0,
            0 => Config.NumLayers,
            _ => Math.Min(DebugMaxLayers, Config.NumLayers)
        };

        // MLA cache lifecycle: allocated lazily on the first MLA forward
        // pass, reset when positions[0] == 0 so successive unrelated calls
        // (integration tests, multiple prompts, …) don't reuse stale KV.
        // Phase A (default) uses MlaExpandedKvState; Phase B / Phase C use
        // the smaller MlaLatentKvState. Phase C (UseHybridMlaCache) shares
        // the Phase B cache layout verbatim — the only difference is which
        // kernel consumes it (absorbed decode, expand-then-MHA prefill).
        // UseLatentCache and UseHybridMlaCache are mutually exclusive.
        if (Config.MlaConfig is not null)
        {
            var mla = Config.MlaConfig;
            if (mla.UseLatentCache && mla.UseHybridMlaCache)
                throw new InvalidOperationException(
                    "MlaConfig.UseLatentCache and MlaConfig.UseHybridMlaCache are mutually exclusive.");

            if (mla.UseLatentCache || mla.UseHybridMlaCache)
            {
                if (_mlaLatentKvState is null)
                {
                    _mlaLatentKvState = new MlaLatentKvState(
                        numLayers: Config.NumLayers,
                        maxSeqLen: Config.MaxSequenceLength,
                        kvLoraRank: mla.KvLoraRank,
                        qkRopeHeadDim: mla.QkRopeHeadDim);
                }
                if (positions[0] == 0)
                    _mlaLatentKvState.Reset();
            }
            else
            {
                if (_mlaKvState is null)
                {
                    _mlaKvState = new MlaExpandedKvState(
                        numLayers: Config.NumLayers,
                        maxSeqLen: Config.MaxSequenceLength,
                        numHeads: Config.NumAttentionHeads,
                        qkNopeHeadDim: mla.QkNopeHeadDim,
                        vHeadDim: mla.VHeadDim,
                        qkRopeHeadDim: mla.QkRopeHeadDim);
                }
                if (positions[0] == 0)
                    _mlaKvState.Reset();
            }
        }

        // Layer-window bound: layerCount < 0 means "the whole trunk" (every pre-existing caller).
        int endLayer = layerCount < 0 ? numLayers : Math.Min(firstLayer + layerCount, numLayers);
        var residualModifier = ResidualModifier;
        for (int layer = firstLayer; layer < endLayer; layer++)
        {
            // (#1822) Intra-forward progress for a long CPU prefill; one thread-static null check when nobody listens.
            DotLLM.Core.Diagnostics.ForwardProgress.LayersCompleted(layer - firstLayer, endLayer - firstLayer);
            // PostLayer residual modifier for the PREVIOUS layer (several branches below `continue`, so
            // applying at the top of the next iteration covers all of them).
            if (residualModifier is not null && layer > firstLayer)
                ApplyResidualModifier(residualModifier, layer - 1, hidden, seqLen);
            if (taps is not null && layer > firstLayer && taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PostLayer, layer - 1)
                && !DispatchTap(taps, DotLLM.Core.Diagnostics.HookPoint.PostLayer, layer - 1, hidden, seqLen, positions, out abort))
                return false;
            if (DotLLM.Cpu.MoeRoutingProbe.Sink is not null) DotLLM.Cpu.MoeRoutingProbe.Layer = layer;   // #1706 routing tap
            ref readonly var lw = ref _weights.Layers[layer];
            var rl = repackedLayers?[layer];

            // Per-attention-type KV-head count (Gemma 4: full-attention layers
            // use NumGlobalKvHeads, sliding layers use NumKvHeads). Collapses to
            // the uniform Config.NumKvHeads for every other architecture.
            int numKvHeadsLayer = GetLayerKvHeads(layer);
            // Per-attention-type head dim (Gemma 4: full-attention layers use
            // GlobalHeadDim, sliding layers use HeadDim). Collapses to the uniform
            // Config.HeadDim for every other architecture, so headDimLayer ==
            // headDim and qStrideLayer == numHeads*headDim on the standard path.
            int headDimLayer = Config.GetLayerHeadDim(layer);
            int qStrideLayer = numHeads * headDimLayer;
            int kvStrideLayer = numKvHeadsLayer * headDimLayer;

            // Declared once for the whole layer so both the GQA and MLA
            // paths share the same input-quantisation scratch region.
            byte* inputQ8Scratch = (byte*)_state.InputQ8Scratch;

            // a. Copy hiddenState → residual
            new Span<float>(hidden, seqLen * hiddenSize).CopyTo(new Span<float>(residual, seqLen * hiddenSize));
            long _pt = DotLLM.Cpu.CpuStageProf.T();

            // ── Gemma 4 MoE branch ───────────────────────────────────────
            // The gemma4 graph is sufficiently distinct (V-from-K, weight-less
            // V-norm, attn scale 1.0, dual-parallel FFN with a custom router,
            // per-expert down scale, layer_output_scale) that it runs as a
            // self-contained per-layer method rather than threading flags through
            // the shared GQA/MoE/dense blocks. Cacheless single-forward only.
            if (lw.Gemma4 is not null)
            {
                // Diagnostic hybrid bisection: a selected layer is computed by the
                // override backend (e.g. Vulkan) instead of in-process. No-op on
                // the normal path (Gemma4LayerOverride null).
                if (Gemma4LayerOverride is { } over
                    && (Gemma4LayerOverrideSelector is null || Gemma4LayerOverrideSelector(layer)))
                {
                    over(hidden, layer, seqLen);
                }
                else
                {
                    RunGemma4Layer(
                        in lw, layer, seqLen,
                        hidden, residual, normOut, q, k, v, attnOut,
                        numKvHeadsLayer, headDimLayer, qStrideLayer, kvStrideLayer,
                        positions, eps, kvCache,
                        pleInputs, pleGateScratch, pleProjScratch, pleDim,
                        sharedKvK, sharedKvV, sharedKvSlotStride, rl);
                }
                continue;
            }

            // ── Gemma-3n branch ───────────────────────────────────────────
            // AltUp (multi-stream predict/correct) + Laurel + per-layer
            // activation sparsity are sufficiently distinct from the shared
            // GQA/dense blocks that this runs as a self-contained per-layer
            // method, mirroring RunGemma4Layer's style. g3nStreams is non-null
            // iff Config.Gemma3n is set.
            if (lw.Gemma3n is not null)
            {
                RunGemma3nLayer(
                    in lw, layer, seqLen,
                    g3nStreams!, g3nNumInputs,
                    hidden, residual, normOut, q, k, v, attnOut,
                    numKvHeadsLayer, headDimLayer, qStrideLayer, kvStrideLayer,
                    positions, eps, kvCache,
                    pleInputs, pleGateScratch, pleProjScratch, pleDim,
                    sharedKvK, sharedKvV, sharedKvSlotStride);
                continue;
            }

            // ── MLA branch (DeepSeek-V2/V3) ──────────────────────────────
            // Routes through the standalone MlaAttention kernel: RMSNorm → Q
            // path (LoRA or monolithic) → KV path (LoRA + MQA-shared rope-K)
            // → decoupled RoPE on the rope sub-dim only → per-head
            // scaled-dot-product attention with causal mask → o_proj.
            //
            // Cache: the kernel writes new K_nope / V / K_pe into the
            // persistent per-layer _mlaKvState store at offset
            // currentLength[layer] and attends over all (currentLength +
            // seqLen) tokens. This is the "non-absorbed reference" path per
            // the P2.3 plan — it matches the cacheless kernel numerically
            // and unblocks generation-loop tests on DeepSeek. Phase B
            // (latent compression + W_UK absorption) will layer on top,
            // using this as the correctness oracle. The caller-supplied
            // IKvCache is still ignored for MLA layers (shape-incompatible).
            if (lw.Mla is not null)
            {
                // RMSNorm per token into normOut (MLA kernel consumes the
                // normalised hidden state).
                for (int t = 0; t < seqLen; t++)
                {
                    RmsNorm.Execute(
                        new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                        lw.AttnNormWeight, eps,
                        new Span<float>(normOut + t * hiddenSize, hiddenSize));
                }

                MlaLayerWeights mlaW = lw.Mla!;
                int qTotalElems = mlaW.NumHeads * (mlaW.QkNopeHeadDim + mlaW.QkRopeHeadDim);
                int kvAElems = mlaW.KvLoraRank + mlaW.QkRopeHeadDim;
                int kvBElems = mlaW.NumHeads * (mlaW.QkNopeHeadDim + mlaW.VHeadDim);
                int oElems = hiddenSize * (mlaW.NumHeads * mlaW.VHeadDim);
                int qAElems = mlaW.QLoraRank > 0 ? mlaW.QLoraRank * hiddenSize : 0;
                int qBElems = mlaW.QLoraRank > 0 ? qTotalElems * mlaW.QLoraRank : 0;
                int qMonoElems = mlaW.QLoraRank > 0 ? 0 : qTotalElems * hiddenSize;

                int ropeHalf = mlaW.QkRopeHeadDim / 2;
                int ropeTableLen = _state.CosTable.Length;

                float mlaScaleMultiplier = Config.MlaConfig!.ComputeYarnSoftmaxScaleMultiplier();
                if (_mlaLatentKvState is not null)
                {
                    // Phase B (pure absorbed) OR Phase C (hybrid
                    // expand-prefill / absorbed-decode) — both share the
                    // latent cache layout; the config flag picks the kernel.
                    bool hybrid = Config.MlaConfig!.UseHybridMlaCache;
                    if (hybrid)
                    {
                        MlaAttention.ExecuteLatentHybrid(
                            hidden: new ReadOnlySpan<float>(normOut, seqLen * hiddenSize),
                            output: new Span<float>(attnOut, seqLen * hiddenSize),
                            seqLen: seqLen,
                            positionOffset: positions[0],
                            hiddenSize: hiddenSize,
                            numHeads: mlaW.NumHeads,
                            qkNopeHeadDim: mlaW.QkNopeHeadDim,
                            qkRopeHeadDim: mlaW.QkRopeHeadDim,
                            vHeadDim: mlaW.VHeadDim,
                            qLoraRank: mlaW.QLoraRank,
                            kvLoraRank: mlaW.KvLoraRank,
                            rmsNormEps: eps,
                            ropeCosTable: _state.CosTable.AsSpan(0, ropeTableLen),
                            ropeSinTable: _state.SinTable.AsSpan(0, ropeTableLen),
                            qAProj: qAElems > 0 ? new ReadOnlySpan<float>((void*)mlaW.QAProj, qAElems) : ReadOnlySpan<float>.Empty,
                            qALayernormWeight: mlaW.QALayernormWeight ?? (ReadOnlySpan<float>)ReadOnlySpan<float>.Empty,
                            qBProj: qBElems > 0 ? new ReadOnlySpan<float>((void*)mlaW.QBProj, qBElems) : ReadOnlySpan<float>.Empty,
                            qProj: qMonoElems > 0 ? new ReadOnlySpan<float>((void*)mlaW.QProj, qMonoElems) : ReadOnlySpan<float>.Empty,
                            kvAProjWithMqa: new ReadOnlySpan<float>((void*)mlaW.KvAProjWithMqa, kvAElems * hiddenSize),
                            kvALayernormWeight: mlaW.KvALayernormWeight,
                            kvBProj: new ReadOnlySpan<float>((void*)mlaW.KvBProj, kvBElems * mlaW.KvLoraRank),
                            oProj: new ReadOnlySpan<float>((void*)lw.OWeight, oElems),
                            cachedLatent: _mlaLatentKvState.GetLatentPointer(layer),
                            cachedKPe: _mlaLatentKvState.GetKPePointer(layer),
                            cachedLength: _mlaLatentKvState.GetCurrentLength(layer),
                            attnScaleMultiplier: mlaScaleMultiplier,
                            loraAdapter: _currentAdapter,
                            loraLayer: layer);
                    }
                    else
                    {
                        MlaAttention.ExecuteLatent(
                            hidden: new ReadOnlySpan<float>(normOut, seqLen * hiddenSize),
                            output: new Span<float>(attnOut, seqLen * hiddenSize),
                            seqLen: seqLen,
                            positionOffset: positions[0],
                            hiddenSize: hiddenSize,
                            numHeads: mlaW.NumHeads,
                            qkNopeHeadDim: mlaW.QkNopeHeadDim,
                            qkRopeHeadDim: mlaW.QkRopeHeadDim,
                            vHeadDim: mlaW.VHeadDim,
                            qLoraRank: mlaW.QLoraRank,
                            kvLoraRank: mlaW.KvLoraRank,
                            rmsNormEps: eps,
                            ropeCosTable: _state.CosTable.AsSpan(0, ropeTableLen),
                            ropeSinTable: _state.SinTable.AsSpan(0, ropeTableLen),
                            qAProj: qAElems > 0 ? new ReadOnlySpan<float>((void*)mlaW.QAProj, qAElems) : ReadOnlySpan<float>.Empty,
                            qALayernormWeight: mlaW.QALayernormWeight ?? (ReadOnlySpan<float>)ReadOnlySpan<float>.Empty,
                            qBProj: qBElems > 0 ? new ReadOnlySpan<float>((void*)mlaW.QBProj, qBElems) : ReadOnlySpan<float>.Empty,
                            qProj: qMonoElems > 0 ? new ReadOnlySpan<float>((void*)mlaW.QProj, qMonoElems) : ReadOnlySpan<float>.Empty,
                            kvAProjWithMqa: new ReadOnlySpan<float>((void*)mlaW.KvAProjWithMqa, kvAElems * hiddenSize),
                            kvALayernormWeight: mlaW.KvALayernormWeight,
                            kvBProj: new ReadOnlySpan<float>((void*)mlaW.KvBProj, kvBElems * mlaW.KvLoraRank),
                            oProj: new ReadOnlySpan<float>((void*)lw.OWeight, oElems),
                            cachedLatent: _mlaLatentKvState.GetLatentPointer(layer),
                            cachedKPe: _mlaLatentKvState.GetKPePointer(layer),
                            cachedLength: _mlaLatentKvState.GetCurrentLength(layer),
                            attnScaleMultiplier: mlaScaleMultiplier,
                            loraAdapter: _currentAdapter,
                            loraLayer: layer);
                    }
                    _mlaLatentKvState.Advance(layer, seqLen);
                }
                else
                {
                    // Phase A — expanded cache + standard per-head attention.
                    MlaAttention.Execute(
                        hidden: new ReadOnlySpan<float>(normOut, seqLen * hiddenSize),
                        output: new Span<float>(attnOut, seqLen * hiddenSize),
                        seqLen: seqLen,
                        positionOffset: positions[0],
                        hiddenSize: hiddenSize,
                        numHeads: mlaW.NumHeads,
                        qkNopeHeadDim: mlaW.QkNopeHeadDim,
                        qkRopeHeadDim: mlaW.QkRopeHeadDim,
                        vHeadDim: mlaW.VHeadDim,
                        qLoraRank: mlaW.QLoraRank,
                        kvLoraRank: mlaW.KvLoraRank,
                        rmsNormEps: eps,
                        ropeCosTable: _state.CosTable.AsSpan(0, ropeTableLen),
                        ropeSinTable: _state.SinTable.AsSpan(0, ropeTableLen),
                        qAProj: qAElems > 0 ? new ReadOnlySpan<float>((void*)mlaW.QAProj, qAElems) : ReadOnlySpan<float>.Empty,
                        qALayernormWeight: mlaW.QALayernormWeight ?? (ReadOnlySpan<float>)ReadOnlySpan<float>.Empty,
                        qBProj: qBElems > 0 ? new ReadOnlySpan<float>((void*)mlaW.QBProj, qBElems) : ReadOnlySpan<float>.Empty,
                        qProj: qMonoElems > 0 ? new ReadOnlySpan<float>((void*)mlaW.QProj, qMonoElems) : ReadOnlySpan<float>.Empty,
                        kvAProjWithMqa: new ReadOnlySpan<float>((void*)mlaW.KvAProjWithMqa, kvAElems * hiddenSize),
                        kvALayernormWeight: mlaW.KvALayernormWeight,
                        kvBProj: new ReadOnlySpan<float>((void*)mlaW.KvBProj, kvBElems * mlaW.KvLoraRank),
                        oProj: new ReadOnlySpan<float>((void*)lw.OWeight, oElems),
                        attnScaleMultiplier: mlaScaleMultiplier,
                        cachedKNope: _mlaKvState!.GetKNopePointer(layer),
                        cachedV: _mlaKvState.GetVPointer(layer),
                        cachedKPe: _mlaKvState.GetKPePointer(layer),
                        cachedLength: _mlaKvState.GetCurrentLength(layer),
                        loraAdapter: _currentAdapter,
                        loraLayer: layer);
                    _mlaKvState.Advance(layer, seqLen);
                }

                // Bias on o_proj (rare — DeepSeek doesn't ship one by default).
                AddBias(lw.OBias, attnOut, hiddenSize, seqLen);

                // Residual add: attnOut + residual → hidden
                for (int t = 0; t < seqLen; t++)
                {
                    Add.Execute(
                        new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                        new ReadOnlySpan<float>(attnOut + t * hiddenSize, hiddenSize),
                        new Span<float>(hidden + t * hiddenSize, hiddenSize));
                }

                // Prepare residual for FFN.
                new Span<float>(hidden, seqLen * hiddenSize).CopyTo(new Span<float>(residual, seqLen * hiddenSize));
            }
            else
            {
                // ── GQA branch ──────────────────────────────────────────────
                // b. RMSNorm + Pre-quantize + Q/K/V projections
                //
                // When a LoRA adapter is active we need the F32 normalised
                // hidden state (`normOut`) to feed LoraDelta — the fused
                // RmsNormQuantize decode path skips that intermediate. Force
                // the unfused path in that case.
            bool adapterActive = _currentAdapter is not null;
            // Phase 4d.5 / Gap 2: hoist preQuantNorm out of the decode/prefill
            // sub-branches so the LoRA delta call site (Q8_0-B fast path) can
            // re-use the buffer for stage 1. Pre-LoRA-Q8_0 this was scoped
            // inside each sub-branch.
            byte* preQuantNormQkv = null;
            // The fused decode kernels only cover the formats with a dedicated ComputeRows
            // implementation. Everything else (ternary, K-quants without a fused kernel, all the
            // IQ formats, BF16, MXFP4, …) routes through the standard unfused projection path
            // below, which has a complete dispatch table plus a dequantize fallback. Asking the
            // kernel via SupportsFusedDecode keeps this in step with the kernel's own tables
            // rather than duplicating a type list that goes stale.
            if (seqLen == 1 && _threadPool != null && !adapterActive && !_postNormOnly
                && lw.AttnGateWeight == 0   // the gate needs the materialised normed input (normOut), which the fused RmsNormQuantize path skips
                && MatMul.SupportsFusedDecode(lw.QQuantType)
                && MatMul.SupportsFusedDecode(lw.KQuantType)
                && MatMul.SupportsFusedDecode(lw.VQuantType))
            {
                // Decode path: try fused RmsNorm+Quantize (skips normOut intermediate)
                byte* preQuantNorm = null;
                if (IsCompatiblePreQuant(lw.QQuantType, lw.KQuantType)
                    && IsCompatiblePreQuant(lw.QQuantType, lw.VQuantType))
                {
                    preQuantNorm = FusedOps.RmsNormQuantize(hidden, lw.AttnNormWeight, eps,
                        inputQ8Scratch, hiddenSize, lw.QQuantType);
                }

                if (preQuantNorm == null)
                {
                    // Fallback: unfused (F32/F16 weights or cross-family projections)
                    PreNorm(
                        new ReadOnlySpan<float>(hidden, hiddenSize),
                        lw.AttnNormWeight, eps,
                        new Span<float>(normOut, hiddenSize));
                    preQuantNorm = QuantizeInput(normOut, inputQ8Scratch, hiddenSize, 1, lw.QQuantType);
                }

                FusedQkvDecode(in lw, normOut, preQuantNorm, q, k, v);
                preQuantNormQkv = preQuantNorm;
            }
            else
            {
                // Prefill path: unfused RmsNorm + Quantize + individual projections
                for (int t = 0; t < seqLen; t++)
                {
                    PreNorm(
                        new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                        lw.AttnNormWeight, eps,
                        new Span<float>(normOut + t * hiddenSize, hiddenSize));
                }

                if (DotLLM.Cpu.ActivationRangeProbe.On) DotLLM.Cpu.ActivationRangeProbe.Record(layer, "attn_in", normOut, (long)seqLen * hiddenSize);
                byte* preQuantNorm = QuantizeInput(normOut, inputQ8Scratch, hiddenSize, seqLen, lw.QQuantType);

                var rwQ = rl?.Q ?? default;
                var rwK = rl?.K ?? default;
                var rwV = rl?.V ?? default;
                GemmInterleaved(lw.QWeight, lw.QQuantType, normOut, q, lw.QOutputDim, lw.QInputDim, seqLen,
                    preQuantNorm, in rwQ);
                GemmInterleaved(lw.KWeight, lw.KQuantType, normOut, k, lw.KOutputDim, lw.KInputDim, seqLen,
                    IsCompatiblePreQuant(lw.QQuantType, lw.KQuantType) ? preQuantNorm : null, in rwK);
                GemmInterleaved(lw.VWeight, lw.VQuantType, normOut, v, lw.VOutputDim, lw.VInputDim, seqLen,
                    IsCompatiblePreQuant(lw.QQuantType, lw.VQuantType) ? preQuantNorm : null, in rwV);
                preQuantNormQkv = preQuantNorm;
            }

            // Optional bias: y = Wx + b (no-op when null)
            AddBias(lw.QBias, q, lw.QOutputDim, seqLen);
            AddBias(lw.KBias, k, lw.KOutputDim, seqLen);
            AddBias(lw.VBias, v, lw.VOutputDim, seqLen);

            // LoRA delta (q/k/v): y += scale * (normOut · B) · A. No-op when
            // no adapter is active. Applied AFTER bias and BEFORE QK-norm /
            // RoPE so the delta contributes to the same downstream pipeline
            // as the base projection. F32 normOut is guaranteed materialised
            // here (we forced the unfused path above when adapter is active).
            //
            // Phase 4d.5 / Gap 2: when the base projection is Q8_0 the
            // `preQuantNormQkv` buffer is the Q8_0-encoded F32 input. We hand
            // that to ApplyLoraDelta so a Q8_0-B adapter's stage 1 can re-use
            // the buffer via `GemmQ8_0(preQuantizedInput=preQuantNormQkv)`,
            // skipping the activation quantise step that Phase 4d.4 had to
            // pay per-projection. Re-quantised path (`QuantizeInput` returning
            // null) drops through to the F32 / dequant-once fallback as before.
            if (_currentAdapter is not null)
            {
                // preQuantNormQkv is only valid for k/v when K/V quant types
                // are compatible with Q (same IsCompatiblePreQuant check the
                // base GEMM uses for the shared-input optimisation).
                byte* preQ_q = preQuantNormQkv;
                byte* preQ_k = (preQ_q is not null && IsCompatiblePreQuant(lw.QQuantType, lw.KQuantType)) ? preQ_q : null;
                byte* preQ_v = (preQ_q is not null && IsCompatiblePreQuant(lw.QQuantType, lw.VQuantType)) ? preQ_q : null;
                ApplyLoraDelta(layer, "q_proj", normOut, q, seqLen, lw.QInputDim, lw.QOutputDim,
                               preQ_q, lw.QQuantType);
                ApplyLoraDelta(layer, "k_proj", normOut, k, seqLen, lw.KInputDim, lw.KOutputDim,
                               preQ_k, lw.KQuantType);
                ApplyLoraDelta(layer, "v_proj", normOut, v, seqLen, lw.VInputDim, lw.VOutputDim,
                               preQ_v, lw.VQuantType);
            }

            // Gated attention (muse-glimmer, #2405): gate = sigmoid(attn_gate · attn_norm_out), computed from the same normed block input as Q/K/V and
            // kept in the FFN gate scratch (unused until the FFN; capacity seqLen * intermediate >= seqLen * numHeads * headDim). Applied to the attention
            // output below, before o_proj.
            if (lw.AttnGateWeight != 0)
            {
                byte* preQ_gate = (preQuantNormQkv is not null && IsCompatiblePreQuant(lw.QQuantType, lw.AttnGateQuantType)) ? preQuantNormQkv : null;
                var rwAttnGate = rl?.AttnGate ?? default;
                GemmInterleaved(lw.AttnGateWeight, lw.AttnGateQuantType, normOut, ffnGate, lw.AttnGateOutputDim, lw.AttnGateInputDim, seqLen,
                    preQ_gate, in rwAttnGate);
                // Runtime LoRA on the gate (#2418): the delta joins the pre-sigmoid logits, exactly where the merged-weights model has it.
                ApplyLoraDelta(layer, "attn_gate", normOut, ffnGate, seqLen, lw.AttnGateInputDim, lw.AttnGateOutputDim, preQ_gate, lw.AttnGateQuantType);
                TensorPrimitives.Sigmoid(new ReadOnlySpan<float>(ffnGate, seqLen * lw.AttnGateOutputDim),
                                         new Span<float>(ffnGate, seqLen * lw.AttnGateOutputDim));
            }

            // V head dim != Q/K head dim (MiMo-V2: K 192, V 128). CPU reference realisation: zero-pad each V head to the
            // K head dim so the shared attention kernels and every KV cache (single K/V row stride) are used unchanged.
            // The pad columns are exact zeros, so the attention output's pad columns are exact zeros as well; they are
            // compacted away again below, before o_proj. Exact (not an approximation); costs 1.5x V memory/PV work.
            bool distinctV = Config.HasDistinctValueHeadDim;
            int vHeadDimLayer = distinctV ? Config.GetValueHeadDim() : headDimLayer;
            if (distinctV)
                ExpandValueHeads(v, seqLen, numKvHeadsLayer, vHeadDimLayer, headDimLayer);

            // Optional QK-norms (Qwen3-style): per-head RMSNorm on Q/K after projection, before RoPE
            if (lw.QNormWeight is not null)
                ApplyPerHeadNorm(lw.QNormWeight, q, numHeads, headDimLayer, seqLen, eps);
            if (lw.KNormWeight is not null)
                ApplyPerHeadNorm(lw.KNormWeight, k, numKvHeadsLayer, headDimLayer, seqLen, eps);

            DotLLM.Cpu.CpuStageProf.E(0, _pt); _pt = DotLLM.Cpu.CpuStageProf.T();
            // d. RoPE (in-place on Q and K for all tokens). SmolLM3 marks
            // selected layers as NoPE (skip RoPE entirely) via
            // ModelConfig.NoRopeLayers — the attention math runs unmodified on
            // position-free Q/K, which is the whole point of NoPE. Gemma 4 picks
            // a per-attention-type table/dim/pairing via GetLayerRope (full vs
            // sliding); every other architecture resolves to the single table.
            if (!Config.IsNoRopeLayer(layer))
            {
                var (ropeCos, ropeSin, ropeDimLayer, ropeTypeLayer) = GetLayerRope(layer);
                RoPE.Execute(
                    new Span<float>(q, seqLen * qStrideLayer),
                    new Span<float>(k, seqLen * kvStrideLayer),
                    positions,
                    numHeads, numKvHeadsLayer, headDimLayer, ropeDimLayer,
                    ropeCos, ropeSin, ropeTypeLayer);
            }
            // Mistral-3 attention temperature (no-op when disabled): Q *= f(pos) after RoPE (#743).
            ApplyAttnTemperature(q, positions, seqLen, qStrideLayer);

            // e. Attention — with or without KV-cache
            // Gemma 3 family extras (no-op on every other architecture):
            //  - PerLayerSlidingWindow[layer]: per-layer sliding-window override
            //    (Gemma 3 interleaves local/global attention; gpt-oss alternates
            //    windowed/dense via ModelConfig.SlidingWindowPattern).
            //  - QueryPreAttnScalar: override the default 1/sqrt(headDim) scale.
            //  - AttnLogitSoftcap: pre-softmax tanh soft-cap (Gemma 2 sets 50.0;
            //    Gemma 3 leaves null but the plumbing is wired).
            // gpt-oss extras: lw.AttnSinks — per-head sink logits joining each
            // head's softmax denominator (null for every other architecture).
            int? layerSlidingWindow = GetLayerSlidingWindow(layer);
            float attnScale = Config.AttentionScoreScale(headDimLayer);
            float attnSoftCap = Config.AttnLogitSoftcap ?? 0f;

            if (kvCache is not null)
            {
                // KV-cache + distinct per-layer head dim is rejected at entry
                // (GuardKvCacheHeadDim), so headDimLayer == headDim here and the
                // single-stride cache geometry is consistent.
                // Store new K/V in cache, then attend over full cached context (zero allocations)
                var kRef = new TensorRef(seqLen, kvStrideLayer, DType.Float32, -1, (nint)k);
                var vRef = new TensorRef(seqLen, kvStrideLayer, DType.Float32, -1, (nint)v);

                if (DotLLM.Cpu.ActivationRangeProbe.On)
                {
                    DotLLM.Cpu.ActivationRangeProbe.Record(layer, "q", q, (long)seqLen * qStrideLayer);
                    DotLLM.Cpu.ActivationRangeProbe.Record(layer, "k", k, (long)seqLen * kvStrideLayer);
                    DotLLM.Cpu.ActivationRangeProbe.Record(layer, "v", v, (long)seqLen * kvStrideLayer);
                }

                kvCache.Update(kRef, vRef, positions, layer);

                int seqKv = kvCache.CurrentLength;

                if (kvCache is IQuantizedKvCache qkvCache)
                {
                    // The quantized-KV kernel hard-codes 1/sqrt(headDim); realise a non-default score scale
                    // (Gemma query_pre_attn_scalar, Granite attention_multiplier) by pre-scaling Q.
                    PrescaleQForKernelDefault(q, seqLen * qStrideLayer, attnScale, headDimLayer);
                    // Quantized path: dequantize KV tiles on-the-fly during attention
                    AttendQuantizedKv(q, qkvCache, layer, attnOut,
                        seqLen, seqKv, numHeads, numKvHeadsLayer, headDimLayer, positions[0], _threadPool,
                        layerSlidingWindow, attnSoftCap, lw.AttnSinks);
                }
                else
                {
                    AttendCachedF32(q, kvCache, layer, attnOut, seqLen, positions[0],
                        numHeads, numKvHeadsLayer, headDimLayer, attnScale, layerSlidingWindow, attnSoftCap, lw.AttnSinks);
                }
            }
            else
            {
                // Cacheless attention. _currentMaskSpec is Causal for every existing caller
                // (the field defaults to Causal and only the mask-aware Forward overload sets
                // it otherwise), so this call is byte-identical to the pre-bidirectional code
                // on the causal path. Bidirectional / hybrid divert masking inside the kernel.
                Attention.Execute(q, k, v, attnOut,
                    seqLen, seqLen, numHeads, numKvHeadsLayer, headDimLayer, 0, attnScale, _threadPool,
                    layerSlidingWindow, attnSoftCap,
                    _currentMaskSpec.Mode, _currentMaskSpec.PrefixLength, lw.AttnSinks);
            }

            // Pre-o_proj attention output row width: numHeads * V head dim (== lw.OInputDim). Equal to qStrideLayer unless
            // V's head dim differs from K's (MiMo-V2), in which case drop the zero pad columns (see ExpandValueHeads).
            int oInStride = numHeads * vHeadDimLayer;
            if (distinctV)
                CompactAttentionHeads(attnOut, seqLen, numHeads, headDimLayer, vHeadDimLayer);
            // MiMo-V2 attention_value_scale: V is linear in the output, so scaling the pre-o_proj output is exactly V*scale.
            if (Config.AttentionValueScale is float valueScale)
                TensorPrimitives.Multiply(new Span<float>(attnOut, seqLen * oInStride), valueScale, new Span<float>(attnOut, seqLen * oInStride));

            // Gated attention: attnOut *= sigmoid(gate) elementwise, before o_proj (the gate was computed above into ffnGate).
            if (lw.AttnGateWeight != 0)
                TensorPrimitives.Multiply(new ReadOnlySpan<float>(attnOut, seqLen * oInStride), new ReadOnlySpan<float>(ffnGate, seqLen * lw.AttnGateOutputDim),
                                          new Span<float>(attnOut, seqLen * oInStride));

            // Optional attention sub-norm (BitNet Sub-LN): RMSNorm over the attention output
            // before the output projection. In-place per token. No-op for non-BitNet models.
            if (lw.AttnSubNormWeight is not null)
            {
                for (int t = 0; t < seqLen; t++)
                {
                    var s = new Span<float>(attnOut + t * oInStride, oInStride);
                    RmsNorm.Execute(s, lw.AttnSubNormWeight, eps, s);
                }
            }

            DotLLM.Cpu.CpuStageProf.E(1, _pt); _pt = DotLLM.Cpu.CpuStageProf.T();
            // f. Batched O projection. The O projection input width is the
            // attention output stride (numHeads * vHeadDimLayer == lw.OInputDim).
            if (DotLLM.Cpu.ActivationRangeProbe.On) DotLLM.Cpu.ActivationRangeProbe.Record(layer, "attn_out", attnOut, (long)seqLen * oInStride);
            byte* preQuantAttn = QuantizeInput(attnOut, inputQ8Scratch, oInStride, seqLen, lw.OQuantType);
            var rwO = rl?.O ?? default;
            GemmInterleaved(lw.OWeight, lw.OQuantType, attnOut, normOut, lw.OOutputDim, lw.OInputDim, seqLen,
                preQuantAttn, in rwO);
            AddBias(lw.OBias, normOut, lw.OOutputDim, seqLen);

            // LoRA delta (o_proj): y += scale * (attnOut · B) · A.
            // Phase 4d.5 / Gap 2: pass preQuantAttn so Q8_0-B adapter stage 1
            // re-uses the activation Q8_0 buffer.
            if (_currentAdapter is not null)
            {
                ApplyLoraDelta(layer, "o_proj", attnOut, normOut, seqLen, lw.OInputDim, lw.OOutputDim,
                               preQuantAttn, lw.OQuantType);
            }

            // g0. Gemma post-attention RMSNorm — applied to the attention
            // sublayer output (normOut) BEFORE the residual add (four-norm
            // layout). No-op for non-Gemma (PostAttnNormWeight is null).
            if (lw.PostAttnNormWeight is float[] postAttnNorm)
            {
                for (int t = 0; t < seqLen; t++)
                    RmsNorm.Execute(
                        new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                        postAttnNorm, _postNormEps,
                        new Span<float>(normOut + t * hiddenSize, hiddenSize));
            }

            // g. Residual add (per token)
            ScaleSublayerOutput(normOut, seqLen * hiddenSize);   // Granite residual multiplier (no-op otherwise)
            for (int t = 0; t < seqLen; t++)
            {
                Add.Execute(
                    new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                    new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                    new Span<float>(hidden + t * hiddenSize, hiddenSize));
            }
            if (DotLLM.Cpu.ActivationRangeProbe.On)
            {
                DotLLM.Cpu.ActivationRangeProbe.Record(layer, "attn_proj", normOut, (long)seqLen * hiddenSize);
                DotLLM.Cpu.ActivationRangeProbe.Record(layer, "resid_mid", hidden, (long)seqLen * hiddenSize);
            }

            // h. Copy hiddenState → residual
            new Span<float>(hidden, seqLen * hiddenSize).CopyTo(new Span<float>(residual, seqLen * hiddenSize));
            }

            DotLLM.Cpu.CpuStageProf.E(2, _pt); _pt = DotLLM.Cpu.CpuStageProf.T();
            // ── MoE branch ──────────────────────────────────────────────
            // Mixtral-convention top-k dense routing replaces the dense FFN
            // block entirely. Takes post-attn hidden + FFN RMSNorm weight,
            // runs router + top-k experts, writes into normOut, then residual
            // adds into hidden and continues to the next layer. No R4 repack
            // (expert GEMMs are tiny), no pre-quantise (experts are F32).
            if (lw.Moe is not null)
            {
                // FFN RMSNorm per token into normOut.
                for (int t = 0; t < seqLen; t++)
                {
                    RmsNorm.Execute(
                        new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                        lw.FfnNormWeight, eps,
                        new Span<float>(normOut + t * hiddenSize, hiddenSize));
                }

                DotLLM.Cpu.CpuStageProf.E(3, _pt); _pt = DotLLM.Cpu.CpuStageProf.T();
                if (DotLLM.Cpu.ActivationRangeProbe.On) DotLLM.Cpu.ActivationRangeProbe.Record(layer, "ffn_in", normOut, (long)seqLen * hiddenSize);
                MoeLayerWeights moe = lw.Moe!;
                // BitNet-ternary MoE (identity-MoTE): experts are I2_S with a relu² +
                // per-expert ffn_sub_norm body, dispatched through the indexed I2_S kernel.
                // The router (Gate + optional GateBias) stays F32.
                // CROSS-BACKEND TODO (CPU-first landed here): mirror this in CudaMoeFfn
                // (add an I2_S variant of native moe_grouped_gemv.cu — the quant path already
                // uploads per-expert quant bytes) and VulkanTransformerModel (new
                // moe_indexed_matmul_i2s_f32.comp; the q4_k/q8_0 indexed shaders are templates),
                // plus the GateBias add in each backend's router. See
                // .planning/2026-07-08-mote-dotllm-export-design.md §3.4.
                if (moe.IsBitNetI2S)
                {
                    MoeSwiGluMlp.ExecuteBitNetMoe(
                        hidden: new ReadOnlySpan<float>(normOut, seqLen * hiddenSize),
                        gateWeights: moe.Gate,
                        gateBias: moe.GateBias is not null ? moe.GateBias.AsSpan() : ReadOnlySpan<float>.Empty,
                        gateBank: (byte*)moe.GateExpsI2SBase, gateRowBytes: moe.GateExpsI2SRowBytes, gateScales: moe.GateExpsI2SScales!,
                        upBank: (byte*)moe.UpExpsI2SBase, upRowBytes: moe.UpExpsI2SRowBytes, upScales: moe.UpExpsI2SScales!,
                        downBank: (byte*)moe.DownExpsI2SBase, downRowBytes: moe.DownExpsI2SRowBytes, downScales: moe.DownExpsI2SScales!,
                        expertFfnSubNorm: moe.ExpertFfnSubNorm!,
                        output: new Span<float>(normOut, seqLen * hiddenSize),
                        numExperts: moe.NumExperts,
                        numExpertsPerTok: moe.NumExpertsPerTok,
                        hiddenSize: hiddenSize,
                        intermediateSize: moe.IntermediateSize,
                        seqLen: seqLen,
                        normTopKProb: moe.NormTopKProb,
                        rmsEps: eps,
                        threadPool: _threadPool,
                        loraAdapter: _currentAdapter, loraLayer: layer);
                }
                // Quantized-expert path (gpt-oss): consume the raw GGUF expert
                // banks directly (MXFP4/Q8_0), with router/expert biases,
                // softmax-after-top-k gating, and clamped swiglu_oai.
                else if (moe.UseQuantExperts)
                {
                    MoeQuantSwiGluMlp.Execute(
                        hidden: normOut, output: normOut, seqLen: seqLen,
                        routerWeight: moe.Gate,
                        routerBias: moe.RouterBias is null ? ReadOnlySpan<float>.Empty : moe.RouterBias,
                        gateExpsBase: moe.GateExpsRaw, gateQt: moe.GateExpsRawQt,
                        upExpsBase: moe.UpExpsRaw, upQt: moe.UpExpsRawQt,
                        downExpsBase: moe.DownExpsRaw, downQt: moe.DownExpsRawQt,
                        gateBias: moe.GateExpsBias is null ? ReadOnlySpan<float>.Empty : moe.GateExpsBias,
                        upBias: moe.UpExpsBias is null ? ReadOnlySpan<float>.Empty : moe.UpExpsBias,
                        downBias: moe.DownExpsBias is null ? ReadOnlySpan<float>.Empty : moe.DownExpsBias,
                        numExperts: moe.NumExperts,
                        numExpertsPerTok: moe.NumExpertsPerTok,
                        hiddenSize: hiddenSize,
                        intermediateSize: moe.IntermediateSize,
                        softmaxAfterTopK: moe.SoftmaxAfterTopK,
                        useSwiGluOai: moe.UseSwiGluOai,
                        pool: _threadPool,
                        normTopKProb: moe.NormTopKProb,
                        overlay: moe.ExpertOverlay,
                        loraAdapter: _currentAdapter, loraLayer: layer);
                }
                // DeepSeek-V3 / GLM-4.7-Flash routing (sigmoid + selection bias + scale, #742) and
                // any MoE layer whose routed experts were left in the raw GGUF quant view (the F32
                // host dequant is ~120 GB at GLM-4.7-Flash scale): grouped Route + per-expert
                // quantised GEMM, exactly as the Qwen3.5-MoE CPU path does.
                else if (moe.SigmoidGating || moe.WeightsScale != 1.0f
                         || (moe.HasRawQuantView && (moe.W1.Length == 0 || moe.W1[0] == 0)))
                {
                    ForwardMoeGrouped(moe, layer, seqLen, hiddenSize, normOut);
                }
                // Route through the shared-expert-aware overload iff we need
                // shared-expert addition OR the raw-softmax (non-renormalised)
                // Qwen1.5-MoE gating. The simple Mixtral path stays the call
                // target for the common case.
                else if (moe.HasSharedExpert || !moe.NormTopKProb)
                {
                    ReadOnlySpan<float> sharedGateSpan = moe.SharedExpertGate is not null
                        ? moe.SharedExpertGate.AsSpan()
                        : ReadOnlySpan<float>.Empty;
                    MoeSwiGluMlp.ExecuteWithSharedExpert(
                        hidden: new ReadOnlySpan<float>(normOut, seqLen * hiddenSize),
                        gateWeights: moe.Gate,
                        expertsW1: moe.W1,
                        expertsW2: moe.W2,
                        expertsW3: moe.W3,
                        output: new Span<float>(normOut, seqLen * hiddenSize),
                        numExperts: moe.NumExperts,
                        numExpertsPerTok: moe.NumExpertsPerTok,
                        hiddenSize: hiddenSize,
                        intermediateSize: moe.IntermediateSize,
                        seqLen: seqLen,
                        normTopKProb: moe.NormTopKProb,
                        sharedGateProj: moe.SharedGateProj,
                        sharedUpProj: moe.SharedUpProj,
                        sharedDownProj: moe.SharedDownProj,
                        sharedIntermediateSize: moe.SharedIntermediateSize,
                        sharedExpertGate: sharedGateSpan,
                        loraAdapter: _currentAdapter,
                        loraLayer: layer,
                        useGeGLU: _useGeGLU,
                        routerLora: true,
                        sharedLora: moe.SharedGateProj.Length >= 1);
                }
                else
                {
                    MoeSwiGluMlp.Execute(
                        hidden: new ReadOnlySpan<float>(normOut, seqLen * hiddenSize),
                        gateWeights: moe.Gate,
                        expertsW1: moe.W1,
                        expertsW2: moe.W2,
                        expertsW3: moe.W3,
                        output: new Span<float>(normOut, seqLen * hiddenSize),
                        numExperts: moe.NumExperts,
                        numExpertsPerTok: moe.NumExpertsPerTok,
                        hiddenSize: hiddenSize,
                        intermediateSize: moe.IntermediateSize,
                        seqLen: seqLen,
                        loraAdapter: _currentAdapter,
                        loraLayer: layer,
                        useGeGLU: _useGeGLU,
                        routerLora: true);
                }

                DotLLM.Cpu.CpuStageProf.E(5, _pt); _pt = DotLLM.Cpu.CpuStageProf.T();
                // Residual add (per token) → hidden. Same as dense path.
                ScaleSublayerOutput(normOut, seqLen * hiddenSize);   // Granite residual multiplier (no-op otherwise)
                for (int t = 0; t < seqLen; t++)
                {
                    Add.Execute(
                        new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                        new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                        new Span<float>(hidden + t * hiddenSize, hiddenSize));
                }
                if (DotLLM.Cpu.ActivationRangeProbe.On)
                {
                    DotLLM.Cpu.ActivationRangeProbe.Record(layer, "ffn_out", normOut, (long)seqLen * hiddenSize);
                    DotLLM.Cpu.ActivationRangeProbe.Record(layer, "resid_out", hidden, (long)seqLen * hiddenSize);
                }
                DotLLM.Cpu.CpuStageProf.E(6, _pt);
                continue;
            }
            _pt = DotLLM.Cpu.CpuStageProf.T();

            // i. FFN RMSNorm + Pre-quantize + Gate/Up projections
            // When a LoRA adapter is active we need F32 normOut for delta —
            // skip the fused decode path so it materialises (same trick as Q/K/V).
            bool ffnAdapterActive = _currentAdapter is not null;
            // Phase 4d.5 / Gap 2: hoist preQuantFfn out of both sub-branches
            // so the LoRA delta call site can reuse the activation Q8_0
            // buffer for stage 1.
            byte* preQuantFfnHoisted = null;
            // Same capability gate as Q/K/V: formats without a fused decode kernel take the
            // standard unfused projection path instead of failing.
            if (seqLen == 1 && _threadPool != null && !ffnAdapterActive && !_postNormOnly
                && MatMul.SupportsFusedDecode(lw.GateQuantType)
                && MatMul.SupportsFusedDecode(lw.UpQuantType))
            {
                // Decode path: try fused RmsNorm+Quantize (skips normOut intermediate)
                byte* preQuantFfn = null;
                if (IsCompatiblePreQuant(lw.GateQuantType, lw.UpQuantType))
                {
                    preQuantFfn = FusedOps.RmsNormQuantize(hidden, lw.FfnNormWeight, eps,
                        inputQ8Scratch, hiddenSize, lw.GateQuantType);
                }

                if (preQuantFfn == null)
                {
                    // Fallback: unfused (F32/F16 weights or cross-family projections)
                    PreNorm(
                        new ReadOnlySpan<float>(hidden, hiddenSize),
                        lw.FfnNormWeight, eps,
                        new Span<float>(normOut, hiddenSize));
                    preQuantFfn = QuantizeInput(normOut, inputQ8Scratch, hiddenSize, 1, lw.GateQuantType);
                }

                FusedGateUpDecode(in lw, normOut, preQuantFfn, ffnGate, ffnUp);
                preQuantFfnHoisted = preQuantFfn;
            }
            else
            {
                // Prefill path: unfused RmsNorm + Quantize + individual projections
                long _pf = DotLLM.Cpu.CpuStageProf.T();
                fixed (float* ffnNormW = lw.FfnNormWeight)
                {
                    var nc = new ParTokCtx { Kind = ParTokKindNorm, SeqLen = seqLen, Dim = hiddenSize, In = hidden, Out = normOut,
                        NormWeight = ffnNormW, Eps = eps, PostNormOnly = _postNormOnly };
                    RunParTok(ref nc);
                }

                if (DotLLM.Cpu.ActivationRangeProbe.On) DotLLM.Cpu.ActivationRangeProbe.Record(layer, "ffn_in", normOut, (long)seqLen * hiddenSize);
                byte* preQuantFfn = QuantizeInputPar(normOut, inputQ8Scratch, hiddenSize, seqLen, lw.GateQuantType);
                DotLLM.Cpu.CpuStageProf.E(16, _pf); _pf = DotLLM.Cpu.CpuStageProf.T();

                var rwGate = rl?.Gate ?? default;
                var rwUp = rl?.Up ?? default;
                GemmInterleaved(lw.GateWeight, lw.GateQuantType, normOut, ffnGate, lw.GateOutputDim, lw.GateInputDim, seqLen,
                    preQuantFfn, in rwGate);
                GemmInterleaved(lw.UpWeight, lw.UpQuantType, normOut, ffnUp, lw.UpOutputDim, lw.UpInputDim, seqLen,
                    IsCompatiblePreQuant(lw.GateQuantType, lw.UpQuantType) ? preQuantFfn : null, in rwUp);
                DotLLM.Cpu.CpuStageProf.E(17, _pf);
                preQuantFfnHoisted = preQuantFfn;
            }
            AddBias(lw.GateBias, ffnGate, lw.GateOutputDim, seqLen);
            AddBias(lw.UpBias, ffnUp, lw.UpOutputDim, seqLen);

            // LoRA delta (gate/up): y += scale * (normOut · B) · A.
            // Phase 4d.5 / Gap 2: pass the hoisted preQuantFfn so the Q8_0-B
            // adapter stage 1 re-uses the activation Q8_0 buffer.
            if (_currentAdapter is not null)
            {
                byte* preQ_gate = preQuantFfnHoisted;
                byte* preQ_up = (preQ_gate is not null && IsCompatiblePreQuant(lw.GateQuantType, lw.UpQuantType)) ? preQ_gate : null;
                ApplyLoraDelta(layer, "gate_proj", normOut, ffnGate, seqLen, lw.GateInputDim, lw.GateOutputDim,
                               preQ_gate, lw.GateQuantType);
                ApplyLoraDelta(layer, "up_proj", normOut, ffnUp, seqLen, lw.UpInputDim, lw.UpOutputDim,
                               preQ_up, lw.UpQuantType);
            }

            // Fused gate activation: GeGLU (tanh-approx GELU) for Gemma (GELUTanh),
            // ReLU² for BitNet (ReluSquared), otherwise SwiGLU (SiLU). Single tiled
            // pass per token; all kernels are shape-identical (down(act(gate) * up)).
            bool useReluSquared = Config.ActivationFunction == ActivationFunction.ReluSquared;
            long _ps2 = DotLLM.Cpu.CpuStageProf.T();
            {
                var gc = new ParTokCtx { Kind = ParTokKindGlu, SeqLen = seqLen, Dim = intermediateSize, In = ffnGate, In2 = ffnUp,
                    Out = siluOut, GeGlu = _useGeGLU, ReluSquared = useReluSquared };
                RunParTok(ref gc);
            }

            // Optional FFN sub-norm (BitNet Sub-LN): RMSNorm over the gated intermediate
            // before the down projection. In-place per token. No-op for non-BitNet models.
            if (lw.FfnSubNormWeight is not null)
            {
                for (int t = 0; t < seqLen; t++)
                {
                    var s = new Span<float>(siluOut + t * intermediateSize, intermediateSize);
                    RmsNorm.Execute(s, lw.FfnSubNormWeight, eps, s);
                }
            }

            if (DotLLM.Cpu.ActivationRangeProbe.On) DotLLM.Cpu.ActivationRangeProbe.Record(layer, "ffn_down_in", siluOut, (long)seqLen * intermediateSize);
            // Pre-quantize siluOutput for Down projection (different input dim = intermediateSize)
            DotLLM.Cpu.CpuStageProf.E(18, _ps2); _ps2 = DotLLM.Cpu.CpuStageProf.T();
            byte* preQuantSilu = QuantizeInputPar(siluOut, inputQ8Scratch, intermediateSize, seqLen, lw.DownQuantType);
            DotLLM.Cpu.CpuStageProf.E(19, _ps2); _ps2 = DotLLM.Cpu.CpuStageProf.T();

            // Batched Down projection (output into normOut as scratch)
            var rwDown = rl?.Down ?? default;
            GemmInterleaved(lw.DownWeight, lw.DownQuantType, siluOut, normOut, lw.DownOutputDim, lw.DownInputDim, seqLen,
                preQuantSilu, in rwDown);
            DotLLM.Cpu.CpuStageProf.E(20, _ps2);
            AddBias(lw.DownBias, normOut, lw.DownOutputDim, seqLen);

            // LoRA delta (down_proj): y += scale * (siluOut · B) · A.
            // Input is post-SwiGLU (siluOut), not normOut. The base GEMM
            // already wrote into normOut, so we accumulate delta in place.
            // Phase 4d.5 / Gap 2: pass preQuantSilu so Q8_0-B adapter stage 1
            // re-uses the activation Q8_0 buffer.
            if (_currentAdapter is not null)
            {
                ApplyLoraDelta(layer, "down_proj", siluOut, normOut, seqLen, lw.DownInputDim, lw.DownOutputDim,
                               preQuantSilu, lw.DownQuantType);
            }

            // j0. Gemma post-FFN RMSNorm — applied to the FFN sublayer output
            // (normOut) BEFORE the residual add (four-norm layout). No-op for
            // non-Gemma (PostFfnNormWeight is null).
            if (lw.PostFfnNormWeight is float[] postFfnNorm)
            {
                for (int t = 0; t < seqLen; t++)
                    RmsNorm.Execute(
                        new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                        postFfnNorm, _postNormEps,
                        new Span<float>(normOut + t * hiddenSize, hiddenSize));
            }

            DotLLM.Cpu.CpuStageProf.E(7, _pt);
            // k. Residual add (per token)
            ScaleSublayerOutput(normOut, seqLen * hiddenSize);   // Granite residual multiplier (no-op otherwise)
            for (int t = 0; t < seqLen; t++)
            {
                Add.Execute(
                    new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                    new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                    new Span<float>(hidden + t * hiddenSize, hiddenSize));
            }
            if (DotLLM.Cpu.ActivationRangeProbe.On)
            {
                DotLLM.Cpu.ActivationRangeProbe.Record(layer, "ffn_out", normOut, (long)seqLen * hiddenSize);
                DotLLM.Cpu.ActivationRangeProbe.Record(layer, "resid_out", hidden, (long)seqLen * hiddenSize);
            }

            // l. Per-Layer Embeddings (PLE) injection — Gemma-4 dense text tower.
            // Gated residual added to the layer output using this layer's slice of the
            // precomputed per-layer input tensor. No-op for every other architecture
            // (pleInputs null). See docs verified against HF Gemma4TextDecoderLayer.
            if (pleInputs is not null && lw.PleGateWeight != 0)
            {
                PerLayerEmbeddings.InjectLayer(
                    hidden: hidden,
                    perLayerInputs: pleInputs,
                    layerIdx: layer, numLayers: Config.NumLayers,
                    gateWeight: (float*)lw.PleGateWeight,
                    projWeight: (float*)lw.PleProjWeight,
                    postNormWeight: lw.PlePostNormWeight,
                    gateScratch: pleGateScratch,
                    projScratch: pleProjScratch,
                    seqLen: seqLen, hiddenSize: hiddenSize, pleDim: pleDim, eps: eps, pool: _threadPool);
            }
        }

        if (pleInputs is not null)
        {
            NativeMemory.AlignedFree(pleInputs);
            NativeMemory.AlignedFree(pleIdentity);
            NativeMemory.AlignedFree(pleGateScratch);
            NativeMemory.AlignedFree(pleProjScratch);
        }
        if (sharedKvK is not null)
        {
            NativeMemory.AlignedFree(sharedKvK);
            NativeMemory.AlignedFree(sharedKvV);
        }

        // 2b. Gemma-3n AltUp stream reduction. Collapses the final numInputs-
        // stream stack to a single hidden vector: streams 1..N-1 are unembed-
        // projected + magnitude-matched to stream 0, then all N streams
        // (including the untouched stream 0) are averaged into `hidden`. No-op
        // for every other architecture (g3nStreams null).
        if (g3nStreams is not null)
        {
            float** altupUnembedPtrs = (float**)NativeMemory.Alloc((nuint)(sizeof(float*) * (g3nNumInputs - 1)));
            for (int i = 0; i < g3nNumInputs - 1; i++)
                altupUnembedPtrs[i] = (float*)_weights.Gemma3nAltUp!.AltUpUnembedProjections[i];

            float* reduceScratchBacking = (float*)NativeMemory.AlignedAlloc(
                (nuint)(sizeof(float) * (long)(g3nNumInputs - 1) * seqLen * hiddenSize), 64);
            float** reduceScratch = (float**)NativeMemory.Alloc((nuint)(sizeof(float*) * (g3nNumInputs - 1)));
            for (int i = 0; i < g3nNumInputs - 1; i++)
                reduceScratch[i] = reduceScratchBacking + (long)i * seqLen * hiddenSize;

            Gemma3nAltUp.ReduceOutputStreams(
                g3nStreams, altupUnembedPtrs, hidden, reduceScratch, seqLen, hiddenSize, g3nNumInputs);

            NativeMemory.Free(altupUnembedPtrs);
            NativeMemory.Free(reduceScratch);
            NativeMemory.AlignedFree(reduceScratchBacking);
            NativeMemory.AlignedFree(g3nStreamsBacking);
            NativeMemory.Free(g3nStreams);
        }

        if (residualModifier is not null && endLayer > firstLayer)
            ApplyResidualModifier(residualModifier, endLayer - 1, hidden, seqLen);
        if (taps is not null && endLayer > firstLayer)
        {
            if (taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PostLayer, endLayer - 1)
                && !DispatchTap(taps, DotLLM.Core.Diagnostics.HookPoint.PostLayer, endLayer - 1, hidden, seqLen, positions, out abort))
                return false;
            if (taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PreFinalNorm, -1)
                && !DispatchTap(taps, DotLLM.Core.Diagnostics.HookPoint.PreFinalNorm, -1, hidden, seqLen, positions, out abort))
                return false;
        }

        // Window mode: hand back the residual stream leaving the last executed layer and stop short
        // of the final norm — the caller either feeds it to the next window or, after the last
        // window, to ApplyOutputHead.
        if (!hiddenOut.IsEmpty)
        {
            new ReadOnlySpan<float>(hidden, seqLen * hiddenSize).CopyTo(hiddenOut[..(seqLen * hiddenSize)]);
            return true;
        }

        // 3. FINAL NORM (in-place: hidden → hidden)
        ApplyFinalNorm(seqLen);

        // PreLmHead (#1920): post-final-norm, the rows the LM head reads (Last = the last row; All = every trunk row,
        // including when the head itself only projects the last one).
        if (taps is not null && taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1)
            && !DispatchTap(taps, DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1, hidden, seqLen, positions, out abort))
            return false;
        return true;
    }

    /// <summary>
    /// Applies the model's final RMSNorm in place over <c>_state.HiddenState[0..seqLen*hiddenSize]</c>,
    /// using <c>_state.NormOutput</c> as the per-row temporary.
    /// </summary>
    /// <param name="seqLen">Row count to normalise.</param>
    private unsafe void ApplyFinalNorm(int seqLen)
    {
        int hiddenSize = Config.HiddenSize;
        float eps = Config.NormEpsilon;
        float* hidden = (float*)_state.HiddenState;
        float* normOut = (float*)_state.NormOutput;

        for (int t = 0; t < seqLen; t++)
        {
            float* hiddenT = hidden + t * hiddenSize;
            // Use normOut as temp so we can copy back
            float* normOutT = normOut + t * hiddenSize;

            RmsNorm.Execute(
                new ReadOnlySpan<float>(hiddenT, hiddenSize),
                _weights.OutputNormWeight,
                eps,
                new Span<float>(normOutT, hiddenSize));

            new Span<float>(normOutT, hiddenSize).CopyTo(new Span<float>(hiddenT, hiddenSize));
        }
    }

    /// <summary>
    /// Runs one Gemma-4 MoE transformer layer (cacheless, causal). Implements the
    /// source-confirmed gemma4 graph (<c>docs/diffusiongemma/GEMMA4-GRAPH-SPEC.md</c>):
    /// QK-normed attention with V-from-K on V-less layers + a weight-less V-norm and
    /// softmax scale 1.0, then a dual <i>parallel</i> FFN (a dense GeGLU MLP summed
    /// with a 128-expert MoE driven by a custom router), wrapped by the five FFN
    /// norms, residual-added, and finally multiplied by <c>layer_output_scale</c>.
    /// </summary>
    /// <remarks>
    /// On entry <paramref name="hidden"/> = <paramref name="residual"/> = the layer
    /// input (the loop copied hidden→residual before this call). On exit
    /// <paramref name="hidden"/> holds the layer output. Scratch buffers
    /// <paramref name="normOut"/>/<paramref name="q"/>/<paramref name="k"/>/
    /// <paramref name="v"/>/<paramref name="attnOut"/> are reused; hidden-sized
    /// branch temporaries are rented from <see cref="ArrayPool{T}"/> (seqLen is
    /// small on the single-forward path).
    /// </remarks>
    private unsafe void RunGemma4Layer(
        in TransformerLayerWeights lw, int layer, int seqLen,
        float* hidden, float* residual, float* normOut,
        float* q, float* k, float* v, float* attnOut,
        int numKvHeadsLayer, int headDimLayer, int qStrideLayer, int kvStrideLayer,
        ReadOnlySpan<int> positions, float eps, IKvCache? kvCache = null,
        float* pleInputs = null, float* pleGateScratch = null, float* pleProjScratch = null,
        int pleDim = 0,
        float* sharedKvK = null, float* sharedKvV = null, int sharedKvSlotStride = 0,
        RepackedLayerWeights? rl = null)
    {
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        var g4 = lw.Gemma4!;
        byte* inputQ8Scratch = (byte*)_state.InputQ8Scratch;

        // Shared-KV (Gemma-4 E2B/E4B): the trailing NumSharedKvLayers layers skip
        // their own K/V entirely and attend over the donor layer's KV — donor =
        // last own-KV layer of the same attention kind (ModelConfig.SharedKvDonorLayer,
        // mirroring llama.cpp's reuse rule). Every other model has ownKv == true.
        bool ownKv = Config.LayerHasOwnKv(layer);
        // Stash slot: 0 = sliding donor, 1 = full donor (only used when sharing).
        int sharedSlot = Config.IsFullAttentionLayer(layer) ? 1 : 0;
        bool isSharedDonor = Config.NumSharedKvLayers > 0
            && layer == Config.NumLayers - Config.NumSharedKvLayers - (Config.IsFullAttentionLayer(layer) ? 1 : 2);

        // DIFFUSION region per-layer scalar split. On diffusion-gemma the LAST
        // per-layer op uses enc_layer_output_scale for the PROMPT rows [0, P) and
        // layer_output_scale for the CANVAS rows [P, seqLen) — same backbone
        // weights, the encoder contributes ONLY the scalar (diffusion-gemma.cpp:
        // 475-489). P is the Hybrid region split (prompt length). On autoregressive
        // gemma4 (DiffusionConfig null) regionP == 0 so every row uses
        // LayerOutputScale, byte-identical to the validated AR path.
        bool diffusion = Config.DiffusionConfig is not null;
        int regionP = 0;
        if (diffusion && _currentMaskSpec.Mode == AttentionMaskMode.Hybrid)
        {
            regionP = _currentMaskSpec.PrefixLength;
            if (regionP < 0) regionP = 0;
            if (regionP > seqLen) regionP = seqLen;
        }
        float encScale = diffusion && g4.EncLayerOutputScale is float e
            ? e
            : g4.LayerOutputScale;

        long _t0 = G4Prof.T();
        // ── Attention ─────────────────────────────────────────────────────
        // normIn = rms(hidden) * attn_norm  (into normOut)
        for (int t = 0; t < seqLen; t++)
            RmsNorm.Execute(
                new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                lw.AttnNormWeight, eps,
                new Span<float>(normOut + t * hiddenSize, hiddenSize));

        G4Prof.E(0,_t0); _t0=G4Prof.T();
        // Q = wq · normIn ; K = wk · normIn (raw projections, GEMM quantizes internally)
        byte* preQuantNorm = QuantizeInput(normOut, inputQ8Scratch, hiddenSize, seqLen, lw.QQuantType);
        var rwQ = rl?.Q ?? default;
        GemmInterleaved(lw.QWeight, lw.QQuantType, normOut, q, lw.QOutputDim, lw.QInputDim, seqLen, preQuantNorm, in rwQ);
        if (ownKv)
        {
            var rwK = rl?.K ?? default;
            GemmInterleaved(lw.KWeight, lw.KQuantType, normOut, k, lw.KOutputDim, lw.KInputDim, seqLen,
                IsCompatiblePreQuant(lw.QQuantType, lw.KQuantType) ? preQuantNorm : null, in rwK);

            // V branch: off the RAW K projection when wv absent (global layers),
            // else V = wv · normIn. K is captured BEFORE k-norm/rope, so when
            // VFromK we copy k → v now (k still holds the raw projection).
            if (g4.VFromK)
                new Span<float>(k, seqLen * kvStrideLayer).CopyTo(new Span<float>(v, seqLen * kvStrideLayer));
            else
            {
                var rwV = rl?.V ?? default;
                GemmInterleaved(lw.VWeight, lw.VQuantType, normOut, v, lw.VOutputDim, lw.VInputDim, seqLen,
                    IsCompatiblePreQuant(lw.QQuantType, lw.VQuantType) ? preQuantNorm : null, in rwV);
            }
        }

        G4Prof.E(1,_t0); _t0=G4Prof.T();
        // LoRA delta (q/k/v): y += scale * (normIn · B) · A. No-op when no adapter is
        // active. Applied AFTER the base projection and BEFORE QK-norm/RoPE, same
        // ordering as the generic Llama-style layer path. No v_proj delta on VFromK
        // layers — the base model has no v_proj weight there for an adapter to target.
        // Shared-KV layers have no K/V projections at all, so no k/v deltas either.
        if (_currentAdapter is not null)
        {
            ApplyLoraDelta(layer, "q_proj", normOut, q, seqLen, lw.QInputDim, lw.QOutputDim);
            if (ownKv)
            {
                ApplyLoraDelta(layer, "k_proj", normOut, k, seqLen, lw.KInputDim, lw.KOutputDim);
                if (!g4.VFromK)
                    ApplyLoraDelta(layer, "v_proj", normOut, v, seqLen, lw.VInputDim, lw.VOutputDim);
            }
        }

        // Q-norm (rms * attn_q_norm per head), then K-norm (rms * attn_k_norm per
        // kv head). V-norm is WEIGHT-LESS rms per kv head (no scale), all layers.
        if (lw.QNormWeight is not null)
            ApplyPerHeadNorm(lw.QNormWeight, q, numHeads, headDimLayer, seqLen, eps);
        if (ownKv)
        {
            if (lw.KNormWeight is not null)
                ApplyPerHeadNorm(lw.KNormWeight, k, numKvHeadsLayer, headDimLayer, seqLen, eps);
            ApplyPerHeadNormWeightless(v, numKvHeadsLayer, headDimLayer, seqLen, eps);
        }

        // RoPE on Q and K (V is NOT roped). Per-attention-type table/dim/pairing.
        // Global (full-attention) layers use PARTIAL NeoX rope: only the leading
        // GlobalRopeDim dims rotate, but the rotate_half pairing offset is the FULL
        // head's half-dim (dims [0,64) ↔ [256,320)). Sliding layers use full rope.
        // Shared-KV layers rope Q only (their donor's K is already roped).
        var (ropeCos, ropeSin, ropeDimLayer, ropeTypeLayer) = GetLayerRope(layer);
        var qSpan = new Span<float>(q, seqLen * qStrideLayer);
        var kSpan = ownKv ? new Span<float>(k, seqLen * kvStrideLayer) : Span<float>.Empty;
        int ropeKvHeads = ownKv ? numKvHeadsLayer : 0;
        bool partialGlobal = Config.IsFullAttentionLayer(layer)
            && Config.PartialRotaryFactor is float prf && prf > 0f && prf < 1f
            && ropeDimLayer < headDimLayer;
        if (partialGlobal)
            RoPE.ExecutePartialNeoX(
                qSpan, kSpan, positions,
                numHeads, ropeKvHeads, headDimLayer, ropeDimLayer / 2,
                ropeCos, ropeSin);
        else
            RoPE.Execute(
                qSpan, kSpan, positions,
                numHeads, ropeKvHeads, headDimLayer, ropeDimLayer,
                ropeCos, ropeSin, ropeTypeLayer);

        G4Prof.E(2,_t0); _t0=G4Prof.T();
        // Shared-KV donor stash (cacheless): capture this donor layer's post-rope
        // K / post-norm V for the trailing shared layers of the same kind.
        if (isSharedDonor && sharedKvK is not null)
        {
            int kvElemsStash = seqLen * kvStrideLayer;
            new ReadOnlySpan<float>(k, kvElemsStash)
                .CopyTo(new Span<float>(sharedKvK + sharedSlot * sharedKvSlotStride, kvElemsStash));
            new ReadOnlySpan<float>(v, kvElemsStash)
                .CopyTo(new Span<float>(sharedKvV + sharedSlot * sharedKvSlotStride, kvElemsStash));
        }

        // Attention: softmax(Qᵀ·K * 1.0 + causal mask) · V, GQA broadcast. Scale is
        // 1.0 (q_norm/k_norm make Q,K unit) — QueryPreAttnScalar=1.0 → 1/sqrt(1)=1.
        float attnScale = Config.AttentionScoreScale(headDimLayer);
        int? layerSlidingWindow = GetLayerSlidingWindow(layer);

        // ── PKV phase split ─────────────────────────────────────────────────
        // Prefill: capture this layer's post-rope K (and post-vnorm V) for reuse
        //   across denoise steps, then run the normal causal prompt attention.
        // Decode: attend the C canvas queries over [cached prompt K/V | fresh canvas
        //   K/V] (length P+C) under a RECTANGULAR bidirectional mask — a canvas query
        //   (RoPE position P+i) attends every prompt key + every canvas key, clipped by
        //   the per-layer sliding window. positionOffset = P maps the canvas query to
        //   logical position P+i so the sliding-window lower bound matches the unified
        //   Hybrid path exactly.
        // None (default): the verbatim unified cacheless attention — byte-identical.
        if (!ownKv)
        {
            // ── Shared-KV layer: attend over the donor layer's KV ─────────────
            // The donor (same attention kind) has already run this forward — its
            // post-rope K / post-norm V sit in the KV-cache (cached path) or the
            // per-forward stash (cacheless path). This layer neither projects nor
            // stores KV (llama.cpp gemma4.cpp "reuse KV cache of earlier layers").
            int donorLayer = Config.SharedKvDonorLayer(layer);
            if (kvCache is not null)
            {
                int seqKv = kvCache.CurrentLength;
                if (kvCache is IQuantizedKvCache qkvCacheShared)
                {
                    // Gemma-4 scale is 1.0; the quantized kernel hard-codes 1/sqrt(headDim).
                    PrescaleQForKernelDefault(q, seqLen * qStrideLayer, attnScale, headDimLayer);
                    AttendQuantizedKv(q, qkvCacheShared, donorLayer, attnOut,
                        seqLen, seqKv, numHeads, numKvHeadsLayer, headDimLayer, positions[0], _threadPool,
                        layerSlidingWindow, softCap: 0f);
                }
                else
                {
                    AttendCachedF32(q, kvCache, donorLayer, attnOut, seqLen, positions[0],
                        numHeads, numKvHeadsLayer, headDimLayer, attnScale, layerSlidingWindow, softCap: 0f);
                }
            }
            else
            {
                if (sharedKvK is null)
                    throw new InvalidOperationException(
                        "Shared-KV layer reached without a donor stash — cacheless forward must allocate it.");
                float* donorK = sharedKvK + sharedSlot * sharedKvSlotStride;
                float* donorV = sharedKvV + sharedSlot * sharedKvSlotStride;
                Attention.Execute(q, donorK, donorV, attnOut,
                    seqLen, seqLen, numHeads, numKvHeadsLayer, headDimLayer, 0, attnScale, _threadPool,
                    layerSlidingWindow, softCap: 0f,
                    _currentMaskSpec.Mode, _currentMaskSpec.PrefixLength);
            }
        }
        else if (_pkvPhase == DiffusionKvPhase.Prefill)
        {
            // K/V are row-major [seqLen × kvStrideLayer]; store them whole (seqLen == P).
            var store = _pkvStore!;
            int kvElems = seqLen * kvStrideLayer;
            new Span<float>(k, kvElems).CopyTo(new Span<float>(store.Keys(layer), kvElems));
            new Span<float>(v, kvElems).CopyTo(new Span<float>(store.Values(layer), kvElems));

            Attention.Execute(q, k, v, attnOut,
                seqLen, seqLen, numHeads, numKvHeadsLayer, headDimLayer, 0, attnScale, _threadPool,
                layerSlidingWindow, softCap: 0f,
                _currentMaskSpec.Mode, _currentMaskSpec.PrefixLength);
        }
        else if (_pkvPhase == DiffusionKvPhase.Decode)
        {
            int p = _pkvPromptLen;            // cached prompt length
            int c = seqLen;                   // canvas length (this forward's row count)
            int kvCtx = p + c;                // concat key/value rows
            var store = _pkvStore!;
            long concatElems = (long)kvCtx * kvStrideLayer;
            float[] kCat = ArrayPool<float>.Shared.Rent((int)concatElems);
            float[] vCat = ArrayPool<float>.Shared.Rent((int)concatElems);
            try
            {
                fixed (float* kCatP = kCat)
                fixed (float* vCatP = vCat)
                {
                    // [0, P) = cached prompt K/V (post-norm/post-rope, V-from-K on global
                    // layers exactly as captured); [P, P+C) = fresh canvas K/V.
                    int promptKvElems = p * kvStrideLayer;
                    int canvasKvElems = c * kvStrideLayer;
                    new Span<float>(store.Keys(layer), promptKvElems).CopyTo(new Span<float>(kCatP, promptKvElems));
                    new Span<float>(store.Values(layer), promptKvElems).CopyTo(new Span<float>(vCatP, promptKvElems));
                    new Span<float>(k, canvasKvElems).CopyTo(new Span<float>(kCatP + promptKvElems, canvasKvElems));
                    new Span<float>(v, canvasKvElems).CopyTo(new Span<float>(vCatP + promptKvElems, canvasKvElems));

                    // seqQ = C canvas queries, seqKv = P+C keys, positionOffset = P (canvas
                    // query i has logical position P+i). Bidirectional: every canvas query
                    // attends all P+C keys, with the sliding-window lower bound applied.
                    Attention.Execute(q, kCatP, vCatP, attnOut,
                        c, kvCtx, numHeads, numKvHeadsLayer, headDimLayer, p, attnScale, _threadPool,
                        layerSlidingWindow, softCap: 0f,
                        AttentionMaskMode.Bidirectional, 0);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(kCat);
                ArrayPool<float>.Shared.Return(vCat);
            }
        }
        else if (kvCache is not null)
        {
            // Autoregressive Gemma-4 decode. Store this layer's post-rope K and
            // post-vnorm V (exactly what cacheless attention consumes) into the
            // per-layer-strided cache at `positions`, then attend over the full
            // cached context [0, CurrentLength). The cache row width for this layer
            // is kvStrideLayer (= numKvHeadsLayer * headDimLayer), which matches the
            // KvGeometry.FromConfig stride validated up front by GuardKvCacheHeadDim
            // — so the sliding (e.g. 2×16) and global (2×32) layers each address
            // their own buffer correctly. Causal mask, positionOffset = positions[0].
            var kRef = new TensorRef(seqLen, kvStrideLayer, DType.Float32, -1, (nint)k);
            var vRef = new TensorRef(seqLen, kvStrideLayer, DType.Float32, -1, (nint)v);
            kvCache.Update(kRef, vRef, positions, layer);

            int seqKv = kvCache.CurrentLength;
            if (kvCache is IQuantizedKvCache qkvCache)
            {
                // Quantized KV: dequantize tiles on-the-fly during attention. (A
                // per-layer-strided quantized cache for distinct-head-dim Gemma-4 is
                // future work — GuardKvCacheHeadDim only admits per-layer F32 today,
                // so this branch is reached only for uniform-head-dim Gemma-4.)
                // Gemma-4 scale is 1.0; the quantized kernel hard-codes 1/sqrt(headDim).
                PrescaleQForKernelDefault(q, seqLen * qStrideLayer, attnScale, headDimLayer);
                AttendQuantizedKv(q, qkvCache, layer, attnOut,
                    seqLen, seqKv, numHeads, numKvHeadsLayer, headDimLayer, positions[0], _threadPool,
                    layerSlidingWindow, softCap: 0f);
            }
            else
            {
                AttendCachedF32(q, kvCache, layer, attnOut, seqLen, positions[0],
                    numHeads, numKvHeadsLayer, headDimLayer, attnScale, layerSlidingWindow, softCap: 0f);
            }
        }
        else
        {
            Attention.Execute(q, k, v, attnOut,
                seqLen, seqLen, numHeads, numKvHeadsLayer, headDimLayer, 0, attnScale, _threadPool,
                layerSlidingWindow, softCap: 0f,
                _currentMaskSpec.Mode, _currentMaskSpec.PrefixLength);
        }

        G4Prof.E(3,_t0); _t0=G4Prof.T();
        // O projection: attnOut [seqLen × numHeads*headDim] → normOut [seqLen × hidden]
        byte* preQuantAttn = QuantizeInput(attnOut, inputQ8Scratch, lw.OInputDim, seqLen, lw.OQuantType);
        var rwO = rl?.O ?? default;
        GemmInterleaved(lw.OWeight, lw.OQuantType, attnOut, normOut, lw.OOutputDim, lw.OInputDim, seqLen, preQuantAttn, in rwO);
        if (_currentAdapter is not null)
            ApplyLoraDelta(layer, "o_proj", attnOut, normOut, seqLen, lw.OInputDim, lw.OOutputDim);

        G4Prof.E(4,_t0); _t0=G4Prof.T();
        // post_attention_norm, then residual add: attn_out = rms(O)*post_attn + input.
        for (int t = 0; t < seqLen; t++)
            RmsNorm.Execute(
                new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                lw.PostAttnNormWeight!, eps,
                new Span<float>(normOut + t * hiddenSize, hiddenSize));

        long hElems = (long)seqLen * hiddenSize;
        float[] attnOutBuf = ArrayPool<float>.Shared.Rent((int)hElems); // post-attn residual (input to both FFN branches)
        float[] denseBuf = ArrayPool<float>.Shared.Rent((int)hElems);
        float[] moeBuf = ArrayPool<float>.Shared.Rent((int)hElems);
        float[] tmpNormBuf = ArrayPool<float>.Shared.Rent((int)hElems);
        try
        {
            fixed (float* attnOutP = attnOutBuf)
            fixed (float* denseP = denseBuf)
            fixed (float* moeP = moeBuf)
            fixed (float* tmpP = tmpNormBuf)
            {
                // attn_out = post_attn_norm(O) + residual(input)
                for (int t = 0; t < seqLen; t++)
                    Add.Execute(
                        new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                        new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                        new Span<float>(attnOutP + t * hiddenSize, hiddenSize));

                G4Prof.E(5,_t0); _t0=G4Prof.T();
                // ── Dense FFN branch (shared expert / the ONLY FFN on E2B/E4B) ──
                // cur_mlp = down( geglu(gate·n) * (up·n) ), n = rms(attn_out)*ffn_norm
                Gemma4DenseFfn(in lw, layer, attnOutP, denseP, tmpP, normOut, seqLen, eps, rl);

                _t0=G4Prof.T();
                if (lw.Moe is not null)
                {
                    // ── MoE layer: dual parallel FFN (26B backbone) ────────
                    // cur_mlp = rms(cur_mlp) * post_ffw_norm_1
                    for (int t = 0; t < seqLen; t++)
                        RmsNorm.Execute(
                            new ReadOnlySpan<float>(denseP + t * hiddenSize, hiddenSize),
                            g4.PostFfwNorm1!, eps,
                            new Span<float>(denseP + t * hiddenSize, hiddenSize));

                    Gemma4Moe(in lw, layer, attnOutP, moeP, tmpP, seqLen, eps);
                    // cur_moe = rms(cur_moe) * post_ffw_norm_2
                    for (int t = 0; t < seqLen; t++)
                        RmsNorm.Execute(
                            new ReadOnlySpan<float>(moeP + t * hiddenSize, hiddenSize),
                            g4.PostFfwNorm2!, eps,
                            new Span<float>(moeP + t * hiddenSize, hiddenSize));

                    // ── Combine: cur = rms(cur_mlp + cur_moe)*post_ffw_norm + attn_out ──
                    for (int t = 0; t < seqLen; t++)
                    {
                        var dSpan = new ReadOnlySpan<float>(denseP + t * hiddenSize, hiddenSize);
                        var mSpan = new ReadOnlySpan<float>(moeP + t * hiddenSize, hiddenSize);
                        var sumSpan = new Span<float>(tmpP + t * hiddenSize, hiddenSize);
                        TensorPrimitives.Add(dSpan, mSpan, sumSpan);
                        RmsNorm.Execute(
                            (ReadOnlySpan<float>)sumSpan, g4.PostFfwNorm, eps, sumSpan);
                        Add.Execute(
                            (ReadOnlySpan<float>)sumSpan,
                            new ReadOnlySpan<float>(attnOutP + t * hiddenSize, hiddenSize),
                            new Span<float>(hidden + t * hiddenSize, hiddenSize));
                    }
                }
                else
                {
                    // ── Dense-only layer (E2B/E4B): cur = rms(cur_mlp)*post_ffw_norm
                    // + attn_out (llama.cpp gemma4.cpp non-MoE else branch) ──
                    for (int t = 0; t < seqLen; t++)
                    {
                        var dSpan = new Span<float>(denseP + t * hiddenSize, hiddenSize);
                        RmsNorm.Execute(
                            (ReadOnlySpan<float>)dSpan, g4.PostFfwNorm, eps, dSpan);
                        Add.Execute(
                            (ReadOnlySpan<float>)dSpan,
                            new ReadOnlySpan<float>(attnOutP + t * hiddenSize, hiddenSize),
                            new Span<float>(hidden + t * hiddenSize, hiddenSize));
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(attnOutBuf);
            ArrayPool<float>.Shared.Return(denseBuf);
            ArrayPool<float>.Shared.Return(moeBuf);
            ArrayPool<float>.Shared.Return(tmpNormBuf);
        }

        G4Prof.E(10,_t0); _t0=G4Prof.T();
        // ── Per-Layer Embeddings injection (Gemma-4 dense E2B/E4B) ──────────
        // Gated residual added to the layer output BEFORE layer_output_scale
        // (llama.cpp gemma4.cpp: residual add → per-layer embedding → out_scale).
        // No-op for the 26B backbone / diffusion (pleInputs null).
        if (pleInputs is not null && lw.PleGateWeight != 0)
        {
            PerLayerEmbeddings.InjectLayer(
                hidden: hidden,
                perLayerInputs: pleInputs,
                layerIdx: layer, numLayers: Config.NumLayers,
                gateWeight: (float*)lw.PleGateWeight,
                projWeight: (float*)lw.PleProjWeight,
                postNormWeight: lw.PlePostNormWeight,
                gateScratch: pleGateScratch,
                projScratch: pleProjScratch,
                seqLen: seqLen, hiddenSize: hiddenSize, pleDim: pleDim, eps: eps, pool: _threadPool);
        }

        G4Prof.E(11,_t0); _t0=G4Prof.T();
        // ── layer_output_scale — the LAST per-layer op ───────────────────────
        // Diffusion: prompt rows [0,P) use enc_layer_output_scale, canvas rows
        // [P,seqLen) layer_output_scale. Non-diffusion gemma4 scales ALL rows
        // (regionP == 0). Arithmetic is identical to the previous fused
        // (sum + attn_out) * scale — the multiply just moved after the PLE hook.
        for (int t = 0; t < seqLen; t++)
        {
            float scale = t < regionP ? encScale : g4.LayerOutputScale;
            var row = new Span<float>(hidden + t * hiddenSize, hiddenSize);
            TensorPrimitives.Multiply(row, scale, row);
        }
        G4Prof.E(15,_t0);
    }

    /// <summary>
    /// Runs one Gemma-3n transformer layer. Operates on <paramref name="streams"/>,
    /// the AltUp multi-stream stack maintained by the caller across the whole
    /// layer loop: <see cref="Gemma3nAltUp.Predict"/> derives a per-stream
    /// prediction, the active stream's prediction is copied into
    /// <paramref name="hidden"/> and run through the standard Gemma four-norm
    /// attention (own-KV or shared-KV donor reuse, per-attention-type RoPE,
    /// weight-less V-norm) with a parallel Laurel block, then the dense GeGLU FFN
    /// (with per-layer activation sparsity), and finally
    /// <see cref="Gemma3nAltUp.Correct"/> propagates the result back across every
    /// stream. The Per-Layer-Embeddings gate is computed from the (optionally
    /// <c>correct_output_scale</c>-scaled) corrected active stream and added onto
    /// the NON-active streams only — the one point where Gemma-3n's PLE injection
    /// differs from Gemma-4's (see <see cref="RunGemma4Layer"/> /
    /// <see cref="PerLayerEmbeddings.InjectLayer"/>). Verified against HF
    /// <c>transformers</c> <c>modeling_gemma3n.py</c>
    /// <c>Gemma3nTextDecoderLayer.forward</c>.
    /// </summary>
    /// <remarks>
    /// F32 reference path (issue #136 scope): every projection still goes through
    /// the quantization-aware <see cref="Gemm"/> dispatcher so quantized
    /// checkpoints load and run, but LoRA deltas are not threaded through this
    /// method (Gemma-3n + LoRA is follow-up work), and attention biases are not
    /// applied (no released Gemma-3n checkpoint carries them —
    /// <c>attention_bias=false</c>).
    /// </remarks>
    private unsafe void RunGemma3nLayer(
        in TransformerLayerWeights lw, int layer, int seqLen,
        float** streams, int numInputs,
        float* hidden, float* residual, float* normOut,
        float* q, float* k, float* v, float* attnOut,
        int numKvHeadsLayer, int headDimLayer, int qStrideLayer, int kvStrideLayer,
        ReadOnlySpan<int> positions, float eps, IKvCache? kvCache,
        float* pleInputs, float* pleGateScratch, float* pleProjScratch, int pleDim,
        float* sharedKvK, float* sharedKvV, int sharedKvSlotStride)
    {
        var g3n = lw.Gemma3n!;
        var g3nCfg = Config.Gemma3n!;
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int activeIdx = g3nCfg.ActiveIdx;
        long hElems = (long)seqLen * hiddenSize;

        // Shared-KV (mirrors RunGemma4Layer — same generic ModelConfig donor rule).
        bool ownKv = Config.LayerHasOwnKv(layer);
        int sharedSlot = Config.IsFullAttentionLayer(layer) ? 1 : 0;
        bool isSharedDonor = Config.NumSharedKvLayers > 0
            && layer == Config.NumLayers - Config.NumSharedKvLayers - (Config.IsFullAttentionLayer(layer) ? 1 : 2);

        float[] predictionsBuf = ArrayPool<float>.Shared.Rent((int)(hElems * numInputs));
        float[] modalityBuf = ArrayPool<float>.Shared.Rent(seqLen * numInputs);
        float[] coefBuf = ArrayPool<float>.Shared.Rent(numInputs * numInputs);
        float[] altupNormScratchBuf = ArrayPool<float>.Shared.Rent(hiddenSize);
        float[] innovationBuf = ArrayPool<float>.Shared.Rent(hiddenSize);
        float[] laurelDeltaBuf = ArrayPool<float>.Shared.Rent((int)hElems);
        float[] laurelRankBuf = ArrayPool<float>.Shared.Rent(seqLen * g3nCfg.LaurelRank);
        float[] activatedBuf = ArrayPool<float>.Shared.Rent((int)hElems);
        float[] firstPredBuf = ArrayPool<float>.Shared.Rent((int)hElems);
        // Pointer array (not tensor data) — stackalloc cannot target a
        // pointer-to-pointer element type (CS0306), so this uses plain
        // NativeMemory.Alloc, freed in the `finally` below.
        float** predictions = (float**)NativeMemory.Alloc((nuint)(sizeof(float*) * numInputs));

        try
        {
            fixed (float* predictionsFlat = predictionsBuf)
            fixed (float* modalityP = modalityBuf)
            fixed (float* coefP = coefBuf)
            fixed (float* altupNormScratchP = altupNormScratchBuf)
            fixed (float* innovationP = innovationBuf)
            fixed (float* laurelDeltaP = laurelDeltaBuf)
            fixed (float* laurelRankP = laurelRankBuf)
            fixed (float* activatedP = activatedBuf)
            fixed (float* firstPredP = firstPredBuf)
            {
                for (int i = 0; i < numInputs; i++)
                    predictions[i] = predictionsFlat + (long)i * hElems;

                // ── AltUp predict ────────────────────────────────────────────
                Gemma3nAltUp.Predict(
                    streams, (float*)g3n.PredictionCoefs, g3n.RouterNorm, (float*)g3n.ModalityRouter,
                    predictions, seqLen, hiddenSize, numInputs, activeIdx, eps,
                    modalityP, coefP, altupNormScratchP);

                // active_prediction := predictions[activeIdx]. `hidden` becomes the
                // scratch buffer the rest of this method's attention/FFN math reads
                // and writes, exactly like the standard GQA/RunGemma4Layer branches.
                new ReadOnlySpan<float>(predictions[activeIdx], (int)hElems)
                    .CopyTo(new Span<float>(hidden, (int)hElems));
                new ReadOnlySpan<float>(hidden, (int)hElems).CopyTo(new Span<float>(residual, (int)hElems));

                // ── input_layernorm (shared by attention AND Laurel) ──────────
                for (int t = 0; t < seqLen; t++)
                    RmsNorm.Execute(
                        new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                        lw.AttnNormWeight, eps,
                        new Span<float>(normOut + t * hiddenSize, hiddenSize));

                // ── Laurel (parallel to attention, same normed input) ─────────
                Gemma3nLaurel.ComputeDelta(
                    normOut, (float*)g3n.LaurelLinearLeft, (float*)g3n.LaurelLinearRight,
                    g3n.PostLaurelNorm, laurelRankP, laurelDeltaP,
                    seqLen, hiddenSize, g3nCfg.LaurelRank, eps);

                // ── Attention: Q/K/V/O (own-KV or shared-KV donor reuse) ──────
                Gemm(lw.QWeight, lw.QQuantType, normOut, q, lw.QOutputDim, lw.QInputDim, seqLen);
                if (ownKv)
                {
                    Gemm(lw.KWeight, lw.KQuantType, normOut, k, lw.KOutputDim, lw.KInputDim, seqLen);
                    Gemm(lw.VWeight, lw.VQuantType, normOut, v, lw.VOutputDim, lw.VInputDim, seqLen);
                }

                if (lw.QNormWeight is not null)
                    ApplyPerHeadNorm(lw.QNormWeight, q, numHeads, headDimLayer, seqLen, eps);
                if (ownKv)
                {
                    if (lw.KNormWeight is not null)
                        ApplyPerHeadNorm(lw.KNormWeight, k, numKvHeadsLayer, headDimLayer, seqLen, eps);
                    // Gemma-3n v_norm is weight-less (with_scale=False in HF).
                    ApplyPerHeadNormWeightless(v, numKvHeadsLayer, headDimLayer, seqLen, eps);
                }

                var (ropeCos, ropeSin, ropeDimLayer, ropeTypeLayer) = GetLayerRope(layer);
                var qSpan = new Span<float>(q, seqLen * qStrideLayer);
                var kSpan = ownKv ? new Span<float>(k, seqLen * kvStrideLayer) : Span<float>.Empty;
                int ropeKvHeads = ownKv ? numKvHeadsLayer : 0;
                RoPE.Execute(qSpan, kSpan, positions, numHeads, ropeKvHeads, headDimLayer, ropeDimLayer,
                    ropeCos, ropeSin, ropeTypeLayer);

                if (isSharedDonor && sharedKvK is not null)
                {
                    int kvElemsStash = seqLen * kvStrideLayer;
                    new ReadOnlySpan<float>(k, kvElemsStash)
                        .CopyTo(new Span<float>(sharedKvK + sharedSlot * sharedKvSlotStride, kvElemsStash));
                    new ReadOnlySpan<float>(v, kvElemsStash)
                        .CopyTo(new Span<float>(sharedKvV + sharedSlot * sharedKvSlotStride, kvElemsStash));
                }

                float attnScale = Config.AttentionScoreScale(headDimLayer);
                int? layerSlidingWindow = GetLayerSlidingWindow(layer);
                float attnSoftcap = Config.AttnLogitSoftcap ?? 0f;

                if (!ownKv)
                {
                    int donorLayer = Config.SharedKvDonorLayer(layer);
                    if (kvCache is not null)
                    {
                        AttendGemma3nCached(q, kvCache, donorLayer, attnOut, seqLen, positions[0], numHeads, numKvHeadsLayer,
                            headDimLayer, qStrideLayer, attnScale, layerSlidingWindow, attnSoftcap);
                    }
                    else
                    {
                        if (sharedKvK is null)
                            throw new InvalidOperationException(
                                "Gemma-3n shared-KV layer reached without a donor stash — cacheless forward must allocate it.");
                        float* donorK = sharedKvK + sharedSlot * sharedKvSlotStride;
                        float* donorV = sharedKvV + sharedSlot * sharedKvSlotStride;
                        Attention.Execute(q, donorK, donorV, attnOut,
                            seqLen, seqLen, numHeads, numKvHeadsLayer, headDimLayer, 0, attnScale, _threadPool,
                            layerSlidingWindow, softCap: attnSoftcap,
                            _currentMaskSpec.Mode, _currentMaskSpec.PrefixLength);
                    }
                }
                else if (kvCache is not null)
                {
                    var kRef = new TensorRef(seqLen, kvStrideLayer, DType.Float32, -1, (nint)k);
                    var vRef = new TensorRef(seqLen, kvStrideLayer, DType.Float32, -1, (nint)v);
                    kvCache.Update(kRef, vRef, positions, layer);
                    AttendGemma3nCached(q, kvCache, layer, attnOut, seqLen, positions[0], numHeads, numKvHeadsLayer,
                        headDimLayer, qStrideLayer, attnScale, layerSlidingWindow, attnSoftcap);
                }
                else
                {
                    Attention.Execute(q, k, v, attnOut,
                        seqLen, seqLen, numHeads, numKvHeadsLayer, headDimLayer, 0, attnScale, _threadPool,
                        layerSlidingWindow, softCap: attnSoftcap,
                        _currentMaskSpec.Mode, _currentMaskSpec.PrefixLength);
                }

                // O projection → normOut, then post_attention_layernorm.
                Gemm(lw.OWeight, lw.OQuantType, attnOut, normOut, lw.OOutputDim, lw.OInputDim, seqLen);
                for (int t = 0; t < seqLen; t++)
                    RmsNorm.Execute(
                        new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                        lw.PostAttnNormWeight!, eps,
                        new Span<float>(normOut + t * hiddenSize, hiddenSize));

                // attn_gated = active_prediction + attn; attn_laurel = (attn_gated + laurel) / sqrt(2).
                const float invSqrt2 = 0.70710678118654752f;
                for (int t = 0; t < seqLen; t++)
                {
                    float* h = hidden + t * hiddenSize;   // active_prediction (residual copy still intact)
                    float* a = normOut + t * hiddenSize;  // post_attention_layernorm(O)
                    float* l = laurelDeltaP + t * hiddenSize;
                    for (int i = 0; i < hiddenSize; i++)
                        h[i] = (h[i] + a[i] + l[i]) * invSqrt2;
                }
                // hidden now holds attn_laurel; refresh residual for the FFN sublayer.
                new ReadOnlySpan<float>(hidden, (int)hElems).CopyTo(new Span<float>(residual, (int)hElems));

                // ── pre_feedforward_layernorm → dense GeGLU MLP (with per-layer
                // activation sparsity applied to the gate before the activation) ──
                for (int t = 0; t < seqLen; t++)
                    RmsNorm.Execute(
                        new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                        lw.FfnNormWeight, eps,
                        new Span<float>(normOut + t * hiddenSize, hiddenSize));

                float* ffnGate = (float*)_state.FfnGate;
                float* ffnUp = (float*)_state.FfnUp;
                float* siluOut = (float*)_state.SiluOutput;
                Gemm(lw.GateWeight, lw.GateQuantType, normOut, ffnGate, lw.GateOutputDim, lw.GateInputDim, seqLen);
                Gemm(lw.UpWeight, lw.UpQuantType, normOut, ffnUp, lw.UpOutputDim, lw.UpInputDim, seqLen);

                float sparsity = layer < g3nCfg.ActivationSparsityPattern.Count
                    ? g3nCfg.ActivationSparsityPattern[layer] : 0f;
                if (sparsity > 0f)
                    GaussianTopK.Apply(ffnGate, seqLen, lw.GateOutputDim, sparsity);

                for (int t = 0; t < seqLen; t++)
                {
                    var gSpan = new ReadOnlySpan<float>(ffnGate + t * lw.GateOutputDim, lw.GateOutputDim);
                    var uSpan = new ReadOnlySpan<float>(ffnUp + t * lw.UpOutputDim, lw.UpOutputDim);
                    var oSpan = new Span<float>(siluOut + t * lw.GateOutputDim, lw.GateOutputDim);
                    FusedOps.GeGLUTanh(gSpan, uSpan, oSpan);
                }
                Gemm(lw.DownWeight, lw.DownQuantType, siluOut, normOut, lw.DownOutputDim, lw.DownInputDim, seqLen);

                // post_feedforward_layernorm, then activated = attn_laurel + ffn_out.
                for (int t = 0; t < seqLen; t++)
                    RmsNorm.Execute(
                        new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                        lw.PostFfnNormWeight!, eps,
                        new Span<float>(normOut + t * hiddenSize, hiddenSize));
                for (int t = 0; t < seqLen; t++)
                    Add.Execute(
                        new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                        new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                        new Span<float>(activatedP + t * hiddenSize, hiddenSize));

                // ── AltUp correct — writes the corrected stack back into `streams` ──
                Gemma3nAltUp.Correct(
                    predictions, activatedP, (float*)g3n.CorrectionCoefs, g3n.RouterNorm, (float*)g3n.ModalityRouter,
                    streams, seqLen, hiddenSize, numInputs, activeIdx, eps,
                    modalityP, innovationP, altupNormScratchP);

                // ── Per-Layer Embeddings gate, computed from the (optionally
                // correct_output_scale-scaled) corrected active stream, injected
                // onto the NON-active streams only (HF:
                // `corrected_predictions[1:] += first_prediction`). No-op for a
                // Gemma-3n checkpoint without PLE tables (pleInputs null). ─────
                if (pleInputs is not null && lw.PleGateWeight != 0)
                {
                    new ReadOnlySpan<float>(streams[activeIdx], (int)hElems)
                        .CopyTo(new Span<float>(firstPredP, (int)hElems));
                    if (g3nCfg.CorrectOutputScale)
                    {
                        fixed (float* scaleP = g3n.CorrectOutputScale)
                            for (int t = 0; t < seqLen; t++)
                            {
                                float* row = firstPredP + t * hiddenSize;
                                for (int h = 0; h < hiddenSize; h++)
                                    row[h] *= scaleP[h];
                            }
                    }

                    // InjectLayer computes gate→act→(×per-layer input)→proj→post-norm
                    // and ADDS it into its `hidden` arg in place; we pass a throwaway
                    // copy (firstPredP) as that "hidden" so the real streams are
                    // untouched by this call, then read the delta back out of
                    // pleProjScratch (still holding the post-norm value) and add
                    // it onto every non-active stream ourselves.
                    PerLayerEmbeddings.InjectLayer(
                        hidden: firstPredP,
                        perLayerInputs: pleInputs,
                        layerIdx: layer, numLayers: Config.NumLayers,
                        gateWeight: (float*)lw.PleGateWeight,
                        projWeight: (float*)lw.PleProjWeight,
                        postNormWeight: lw.PlePostNormWeight!,
                        gateScratch: pleGateScratch,
                        projScratch: pleProjScratch,
                        seqLen: seqLen, hiddenSize: hiddenSize, pleDim: pleDim, eps: eps, pool: _threadPool);

                    for (int i = 0; i < numInputs; i++)
                    {
                        if (i == activeIdx) continue;
                        for (int t = 0; t < seqLen; t++)
                        {
                            float* s = streams[i] + t * hiddenSize;
                            float* d = pleProjScratch + t * hiddenSize;
                            for (int h = 0; h < hiddenSize; h++)
                                s[h] += d[h];
                        }
                    }
                }
            }
        }
        finally
        {
            NativeMemory.Free(predictions);
            ArrayPool<float>.Shared.Return(predictionsBuf);
            ArrayPool<float>.Shared.Return(modalityBuf);
            ArrayPool<float>.Shared.Return(coefBuf);
            ArrayPool<float>.Shared.Return(altupNormScratchBuf);
            ArrayPool<float>.Shared.Return(innovationBuf);
            ArrayPool<float>.Shared.Return(laurelDeltaBuf);
            ArrayPool<float>.Shared.Return(laurelRankBuf);
            ArrayPool<float>.Shared.Return(activatedBuf);
            ArrayPool<float>.Shared.Return(firstPredBuf);
        }
    }

    // ──────────────────── Parallel per-token element-wise stages (#1675) ────────────────────
    // Prefill ran the FFN input RMSNorm, the activation quantizers and the gate*up activation as serial per-token loops on the
    // caller thread while every other worker idled (about 12 % of TwIL-8B's FFN time at 16 threads). Each token row is
    // independent and processed by exactly the same kernel call as before, so results are bit-identical; only the rows are
    // spread across the pool.

    /// <summary>Test/diagnostic switch (also <c>DOTLLM_CPU_SERIAL_ELTWISE=1</c>): run the per-token FFN stages serially.</summary>
    internal static volatile bool ForceSerialElementwise =
        Environment.GetEnvironmentVariable("DOTLLM_CPU_SERIAL_ELTWISE") == "1";

    private const int ParTokKindNorm = 0, ParTokKindQuant = 1, ParTokKindGlu = 2;

    private struct ParTokCtx
    {
        public int Kind, SeqLen, Dim;
        public float* In, In2, Out;
        public float* NormWeight;
        public float Eps;
        public byte* Q;
        public int QFamily;
        public bool PostNormOnly, GeGlu, ReluSquared;
    }

    private static void ParTokWorker(nint ctxPtr, int threadIdx, int threadCount)
    {
        ref var c = ref Unsafe.AsRef<ParTokCtx>((void*)ctxPtr);
        ComputeThreadPool.PartitionRange(c.SeqLen, threadIdx, threadCount, out int start, out int end);
        ParTokRange(ref c, start, end);
    }

    private static void ParTokRange(ref ParTokCtx c, int start, int end)
    {
        int dim = c.Dim;
        switch (c.Kind)
        {
            case ParTokKindNorm:
                for (int t = start; t < end; t++)
                {
                    var x = new ReadOnlySpan<float>(c.In + (long)t * dim, dim);
                    var y = new Span<float>(c.Out + (long)t * dim, dim);
                    if (c.PostNormOnly) x.CopyTo(y);
                    else RmsNorm.Execute(x, new ReadOnlySpan<float>(c.NormWeight, dim), c.Eps, y);
                }
                break;
            case ParTokKindQuant:
                QuantizeInputRange(c.In, c.Q, dim, start, end, c.QFamily);
                break;
            default:
                for (int t = start; t < end; t++)
                {
                    var g = new ReadOnlySpan<float>(c.In + (long)t * dim, dim);
                    var u = new ReadOnlySpan<float>(c.In2 + (long)t * dim, dim);
                    var o = new Span<float>(c.Out + (long)t * dim, dim);
                    if (c.GeGlu) FusedOps.GeGLUTanh(g, u, o);
                    else if (c.ReluSquared) FusedOps.ReLU2GLU(g, u, o);
                    else FusedOps.SwiGLU(g, u, o);
                }
                break;
        }
    }

    private void RunParTok(ref ParTokCtx c)
    {
        if (_threadPool is null || c.SeqLen < 8 || ForceSerialElementwise)
        {
            ParTokRange(ref c, 0, c.SeqLen);
            return;
        }
        fixed (ParTokCtx* p = &c)
            _threadPool.Dispatch((nint)p, &ParTokWorker);
    }

    private struct GeGluCtx
    {
        public float* Gate, Up, Out;
        public int Interm, SeqLen;
    }

    private static void GeGluWorker(nint ctxPtr, int threadIdx, int threadCount)
    {
        ref var c = ref Unsafe.AsRef<GeGluCtx>((void*)ctxPtr);
        ComputeThreadPool.PartitionRange(c.SeqLen, threadIdx, threadCount, out int start, out int end);
        for (int t = start; t < end; t++)
            FusedOps.GeGLUTanh(
                new ReadOnlySpan<float>(c.Gate + (long)t * c.Interm, c.Interm),
                new ReadOnlySpan<float>(c.Up + (long)t * c.Interm, c.Interm),
                new Span<float>(c.Out + (long)t * c.Interm, c.Interm));
    }

    /// <summary>
    /// Gemma-4 dense FFN branch: <c>down( geglu(gate·n) * (up·n) )</c> where
    /// <c>n = rms(attn_out) * ffn_norm</c>. Writes [seqLen × hidden] into
    /// <paramref name="dense"/>. Uses the layer's dense gate/up/down slots and the
    /// model-wide dense intermediate width. LoRA (when active) applies to this
    /// dense/"shared expert" branch here; the routed MoE experts
    /// (<see cref="Gemma4Moe"/>) get their own per-expert LoRA delta via the shared
    /// <c>MoeSwiGluMlp.ExecuteRoutedFromAssignments</c> kernel's
    /// <c>"mlp.experts.{j}.{proj}"</c> lookup.
    /// </summary>
    private unsafe void Gemma4DenseFfn(
        in TransformerLayerWeights lw, int layer, float* attnOut, float* dense, float* normScratch,
        float* hiddenScratch, int seqLen, float eps, RepackedLayerWeights? rl = null)
    {
        int hiddenSize = Config.HiddenSize;
        byte* inputQ8Scratch = (byte*)_state.InputQ8Scratch;
        int interm = lw.GateOutputDim; // dense FFN width (2112)
        float* ffnGate = (float*)_state.FfnGate;
        float* ffnUp = (float*)_state.FfnUp;
        float* siluOut = (float*)_state.SiluOutput;

        long _t1 = G4Prof.T();
        // n = rms(attn_out) * ffn_norm
        for (int t = 0; t < seqLen; t++)
            RmsNorm.Execute(
                new ReadOnlySpan<float>(attnOut + t * hiddenSize, hiddenSize),
                lw.FfnNormWeight, eps,
                new Span<float>(hiddenScratch + t * hiddenSize, hiddenSize));

        G4Prof.E(6,_t1); _t1=G4Prof.T();
        byte* preQuantFfn = QuantizeInput(hiddenScratch, inputQ8Scratch, hiddenSize, seqLen, lw.GateQuantType);
        var rwGate = rl?.Gate ?? default;
        var rwUp = rl?.Up ?? default;
        GemmInterleaved(lw.GateWeight, lw.GateQuantType, hiddenScratch, ffnGate, lw.GateOutputDim, lw.GateInputDim, seqLen, preQuantFfn, in rwGate);
        GemmInterleaved(lw.UpWeight, lw.UpQuantType, hiddenScratch, ffnUp, lw.UpOutputDim, lw.UpInputDim, seqLen,
            IsCompatiblePreQuant(lw.GateQuantType, lw.UpQuantType) ? preQuantFfn : null, in rwUp);
        if (_currentAdapter is not null)
        {
            ApplyLoraDelta(layer, "gate_proj", hiddenScratch, ffnGate, seqLen, lw.GateInputDim, lw.GateOutputDim);
            ApplyLoraDelta(layer, "up_proj", hiddenScratch, ffnUp, seqLen, lw.UpInputDim, lw.UpOutputDim);
        }

        G4Prof.E(7,_t1); _t1=G4Prof.T();
        if (_threadPool is not null && seqLen >= 8)
        {
            // Prefill: GeGLU is per-token independent; the tanh pass over seqLen x 6-12k floats is ~10% of
            // the E2B CPU forward when run on one thread (#933). Per-row arithmetic is unchanged.
            var gctx = new GeGluCtx { Gate = ffnGate, Up = ffnUp, Out = siluOut, Interm = interm, SeqLen = seqLen };
            _threadPool.Dispatch((nint)(&gctx), &GeGluWorker);
        }
        else
        {
            for (int t = 0; t < seqLen; t++)
            {
                var gSpan = new ReadOnlySpan<float>(ffnGate + t * interm, interm);
                var uSpan = new ReadOnlySpan<float>(ffnUp + t * interm, interm);
                var oSpan = new Span<float>(siluOut + t * interm, interm);
                FusedOps.GeGLUTanh(gSpan, uSpan, oSpan);
            }
        }

        G4Prof.E(8,_t1); _t1=G4Prof.T();
        byte* preQuantSilu = QuantizeInput(siluOut, inputQ8Scratch, lw.DownInputDim, seqLen, lw.DownQuantType);
        var rwDown = rl?.Down ?? default;
        GemmInterleaved(lw.DownWeight, lw.DownQuantType, siluOut, dense, lw.DownOutputDim, lw.DownInputDim, seqLen, preQuantSilu, in rwDown);
        if (_currentAdapter is not null)
            ApplyLoraDelta(layer, "down_proj", siluOut, dense, seqLen, lw.DownInputDim, lw.DownOutputDim);
        G4Prof.E(9,_t1);
    }

    /// <summary>
    /// Gemma-4 MoE branch with the custom router and per-expert down scale.
    /// Expert input <c>cur_moe = rms(attn_out) * pre_ffw_norm_2</c>; router logits
    /// <c>= ffn_gate_inp · (rms(attn_out) * 1/sqrt(hidden) * ffn_gate_inp_s)</c>.
    /// Routes (softmax → top-k → renorm with 6.1e-5 clamp), runs the GeGLU experts
    /// over the fused gate_up bank (raw quant, split by row offset) + the down bank,
    /// folds <c>ffn_down_exps.scale[e]</c> into each routing weight, and writes the
    /// weighted sum [seqLen × hidden] into <paramref name="moe"/>.
    /// </summary>
    private unsafe void Gemma4Moe(
        in TransformerLayerWeights lw, int layer, float* attnOut, float* moe, float* normScratch,
        int seqLen, float eps)
    {
        int hiddenSize = Config.HiddenSize;
        var g4 = lw.Gemma4!;
        var moeW = lw.Moe!;
        int numExperts = moeW.NumExperts;
        int topK = moeW.NumExpertsPerTok;
        int moeInterm = moeW.IntermediateSize;
        float invSqrtH = 1.0f / MathF.Sqrt(hiddenSize);

        long hElems = (long)seqLen * hiddenSize;
        float[] expertInBuf = ArrayPool<float>.Shared.Rent((int)hElems);   // rms(attn_out)*pre_ffw_norm_2
        float[] routerInBuf = ArrayPool<float>.Shared.Rent((int)hElems);   // rms(attn_out)*invSqrtH*router_scale
        float[] rmsBuf = ArrayPool<float>.Shared.Rent(hiddenSize);

        int totalAssign = seqLen * topK;
        int[] assignExpert = ArrayPool<int>.Shared.Rent(totalAssign);
        float[] assignWeight = ArrayPool<float>.Shared.Rent(totalAssign);
        int[] bucketCursors = ArrayPool<int>.Shared.Rent(numExperts + 1);
        int[] bucketTokens = ArrayPool<int>.Shared.Rent(totalAssign);
        int[] bucketSlots = ArrayPool<int>.Shared.Rent(totalAssign);
        int[] uniqueExperts = ArrayPool<int>.Shared.Rent(Math.Min(numExperts, totalAssign));
        float[] logitsBuf = ArrayPool<float>.Shared.Rent(numExperts);
        float[] probsBuf = ArrayPool<float>.Shared.Rent(numExperts);
        try
        {
            // Expert input + router input (both derived from rms(attn_out)).
            for (int t = 0; t < seqLen; t++)
            {
                var rms = rmsBuf.AsSpan(0, hiddenSize);
                RmsNorm.ExecuteUnit(
                    new ReadOnlySpan<float>(attnOut + t * hiddenSize, hiddenSize), eps, rms);
                // expert input = rms * pre_ffw_norm_2
                TensorPrimitives.Multiply(rms, g4.PreFfwNorm2, expertInBuf.AsSpan(t * hiddenSize, hiddenSize));
                // router input = rms * invSqrtH * router_scale
                var rin = routerInBuf.AsSpan(t * hiddenSize, hiddenSize);
                for (int j = 0; j < hiddenSize; j++)
                    rin[j] = rms[j] * invSqrtH * g4.RouterScale![j];
            }

            // Custom routing: logits = ffn_gate_inp · routerInput, softmax over E,
            // top-k, renorm (sum 1) with min-clamp 6.1e-5. Fill buckets.
            bucketCursors.AsSpan(0, numExperts + 1).Clear();
            Span<int> topkIdx = stackalloc int[topK];
            Span<float> topkProb = stackalloc float[topK];
            fixed (float* gatePtr = moeW.Gate)
            fixed (float* routerInP = routerInBuf)
            fixed (float* logitsP = logitsBuf)
            {
                for (int t = 0; t < seqLen; t++)
                {
                    MatMul.GemvF32(gatePtr, routerInP + (long)t * hiddenSize, logitsP, numExperts, hiddenSize);
                    // #2143: llama.cpp computes gate_inp with build_lora_mm on the router input, so the delta joins the raw logits BEFORE softmax / top-k.
                    if (_currentAdapter is not null)
                        LoraProjection.Apply(_currentAdapter, layer, "mlp.gate", routerInP + (long)t * hiddenSize, logitsP, 1, hiddenSize, numExperts, _threadPool);

                    Softmax.Execute(logitsBuf.AsSpan(0, numExperts), probsBuf.AsSpan(0, numExperts));
                    MoeSwiGluMlp.SelectTopK(probsBuf.AsSpan(0, numExperts), topkIdx, topkProb);

                    float sum = 0f;
                    for (int i = 0; i < topK; i++) sum += topkProb[i];
                    // Renorm to sum 1, clamping the denominator at 6.1e-5 to avoid
                    // dividing by a vanishing top-k mass (gemma4.cpp).
                    if (sum < 6.103515625e-05f) sum = 6.103515625e-05f;
                    float invSum = 1.0f / sum;
                    for (int i = 0; i < topK; i++)
                    {
                        float w = topkProb[i] * invSum;
                        int e = topkIdx[i];
                        int idx = t * topK + i;
                        assignExpert[idx] = e;
                        // Fold the per-expert down scale into the routing weight: the
                        // final accumulation does sum_e w[e]*down_e, and the spec
                        // scales down_e by ffn_down_exps.scale[e] — equivalent.
                        assignWeight[idx] = w * g4.DownExpertScale![e];
                        bucketCursors[e]++;
                    }
                }
            }

            // Exclusive prefix sum → bucket offsets.
            int running = 0;
            for (int e = 0; e <= numExperts; e++)
            {
                int c = bucketCursors[e];
                bucketCursors[e] = running;
                running += c;
            }
            // Fill buckets.
            int[] cursor = ArrayPool<int>.Shared.Rent(numExperts);
            try
            {
                for (int e = 0; e < numExperts; e++) cursor[e] = bucketCursors[e];
                for (int t = 0; t < seqLen; t++)
                    for (int slot = 0; slot < topK; slot++)
                    {
                        int e = assignExpert[t * topK + slot];
                        int pos = cursor[e]++;
                        bucketTokens[pos] = t;
                        bucketSlots[pos] = slot;
                    }
            }
            finally { ArrayPool<int>.Shared.Return(cursor); }

            int uniqueCount = 0;
            for (int e = 0; e < numExperts; e++)
                if (bucketCursors[e + 1] - bucketCursors[e] > 0)
                    uniqueExperts[uniqueCount++] = e;

            // Per-expert GeGLU over the raw fused gate_up bank (gate offset 0, up
            // offset Ie rows, both step the 2*Ie-row slab) + the down bank. The
            // kernel applies assignWeight (which carries the per-expert down scale).
            MoeSwiGluMlp.ExecuteRoutedFromAssignments(
                expertInBuf.AsSpan(0, (int)hElems),
                gateExpsRawBase: moeW.GateExpsRaw, moeW.GateExpsRawQt, g4.GateUpExpsRowBytes, ReadOnlySpan<nint>.Empty,
                upExpsRawBase: moeW.UpExpsRaw, moeW.UpExpsRawQt, g4.GateUpExpsRowBytes, ReadOnlySpan<nint>.Empty,
                downExpsRawBase: moeW.DownExpsRaw, moeW.DownExpsRawQt, g4.DownExpsRowBytes, ReadOnlySpan<nint>.Empty,
                assignExpert.AsSpan(0, totalAssign),
                assignWeight.AsSpan(0, totalAssign),
                bucketCursors.AsSpan(0, numExperts + 1),
                bucketTokens.AsSpan(0, totalAssign),
                bucketSlots.AsSpan(0, totalAssign),
                uniqueExperts.AsSpan(0, uniqueCount),
                uniqueCount,
                new Span<float>(moe, (int)hElems),
                numExperts, topK, hiddenSize, moeInterm, seqLen,
                ReadOnlySpan<nint>.Empty, ReadOnlySpan<nint>.Empty, ReadOnlySpan<nint>.Empty,
                0, ReadOnlySpan<float>.Empty,
                loraAdapter: _currentAdapter, loraLayer: layer,
                threadPool: _threadPool,
                useGeGLU: true);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(expertInBuf);
            ArrayPool<float>.Shared.Return(routerInBuf);
            ArrayPool<float>.Shared.Return(rmsBuf);
            ArrayPool<int>.Shared.Return(assignExpert);
            ArrayPool<float>.Shared.Return(assignWeight);
            ArrayPool<int>.Shared.Return(bucketCursors);
            ArrayPool<int>.Shared.Return(bucketTokens);
            ArrayPool<int>.Shared.Return(bucketSlots);
            ArrayPool<int>.Shared.Return(uniqueExperts);
            ArrayPool<float>.Shared.Return(logitsBuf);
            ArrayPool<float>.Shared.Return(probsBuf);
        }
    }

    /// <summary>
    /// Weight-less per-head RMSNorm (rms only, no learned scale) applied in place to
    /// each of <paramref name="numKvHeads"/> head slices of width
    /// <paramref name="headDim"/>. Gemma 4's V-norm: <c>Vcur = rms(Vcur)</c> with no
    /// weight, on every layer, before attention (V is not roped).
    /// </summary>
    private static unsafe void ApplyPerHeadNormWeightless(
        float* v, int numKvHeads, int headDim, int seqLen, float eps)
    {
        int stride = numKvHeads * headDim;
        for (int t = 0; t < seqLen; t++)
            for (int h = 0; h < numKvHeads; h++)
            {
                float* head = v + t * stride + h * headDim;
                RmsNorm.ExecuteUnit(
                    new ReadOnlySpan<float>(head, headDim), eps,
                    new Span<float>(head, headDim));
            }
    }

    /// <summary>
    /// LM head GEMM at <paramref name="seqLen"/> rows. Reads the final hidden state
    /// from <c>_state.HiddenState[0..seqLen*hiddenSize]</c> (left there by
    /// <see cref="RunLayersAndFinalNormCore"/>), writes logits into
    /// <c>_state.Logits</c>, allocates a freshly-owned tensor and copies the logits
    /// into it. Caller disposes the tensor.
    /// </summary>
    private unsafe ITensor RunLmHead(int seqLen, int deviceId, bool lastRowOnly = false)
    {
        int vocabSize = Config.VocabSize;
        float* hidden = (float*)_state.HiddenState;
        if (lastRowOnly)
        {
            hidden += (long)(seqLen - 1) * Config.HiddenSize;
            seqLen = 1;
        }

        _state.EnsureLogitsCapacity(seqLen);   // only the rows the head computes (#1137)
        float* logits = (float*)_state.Logits;

        long _tl = G4Prof.T();
        long _tlp = DotLLM.Cpu.CpuStageProf.T();
        var rwOutput = _weights.RepackedOutput ?? default;
        GemmInterleaved(_weights.OutputWeight, _weights.OutputQuantType,
            hidden, logits, _weights.OutputOutputDim, _weights.OutputInputDim, seqLen,
            null, in rwOutput);
        G4Prof.E(13,_tl);
        DotLLM.Cpu.CpuStageProf.E(8, _tlp);

        // LM-head LoRA (#2173): an ordinary linear delta over the final-normed rows, added to the raw logits BEFORE the Granite divisor and the Gemma soft-cap (llama.cpp applies
        // build_lora_mm(output) before both). Not the tied embedding: only a site that targets lm_head reaches here.
        ModelSiteLora.ApplyHead(_currentAdapter, hidden, logits, seqLen, Config.HiddenSize, vocabSize, _threadPool, ModelSiteDoraG(_currentAdapter, LoraAdapter.LmHeadSite));   // (the shared seam: the mutant harness covers this host too)

        // Optional Gemma 2/3 final-logit soft-cap (z' = cap * tanh(z / cap)).
        // Fires when Config.FinalLogitSoftcap is non-null and positive. Uses
        // TensorPrimitives.Tanh for the SIMD-accelerated kernel.
        ApplyFinalLogitSoftcap(logits, (long)seqLen * vocabSize);

        var shape = new TensorShape(seqLen, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId);
        new Span<float>(logits, seqLen * vocabSize).CopyTo(
            new Span<float>((void*)result.DataPointer, seqLen * vocabSize));
        return result;
    }

    /// <summary>
    /// Applies the Granite logit divisor (when configured) and then <c>z' = cap * tanh(z / cap)</c> in-place over <paramref name="count"/> floats
    /// at <paramref name="logits"/> when <see cref="ModelConfig.FinalLogitSoftcap"/> is set
    /// (Gemma 2 / Gemma 3). No-op when the field is null or non-positive. Uses
    /// <see cref="TensorPrimitives"/> for SIMD-accelerated multiply/tanh.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private unsafe void ApplyFinalLogitSoftcap(float* logits, long count)
    {
        // Muse Glimmer: logits *= logit_scale BEFORE the soft-cap (llama.cpp ggml_scale(cur, f_logit_scale), then scale(1/cap) / tanh / scale(cap)).
        if (_logitMultiplier != 1.0f)
        {
            for (long o = 0; o < count; )
            {
                int c = (int)Math.Min(count - o, int.MaxValue);
                var sp = new Span<float>(logits + o, c);
                TensorPrimitives.Multiply(sp, _logitMultiplier, sp);
                o += c;
            }
        }
        // Granite logit scale: logits are DIVIDED by logits_scaling (llama.cpp ggml_scale(cur, 1/f_logit_scale)).
        if (_logitScale != 1.0f)
        {
            for (long o = 0; o < count; )
            {
                int c = (int)Math.Min(count - o, int.MaxValue);
                var sp = new Span<float>(logits + o, c);
                TensorPrimitives.Multiply(sp, 1.0f / _logitScale, sp);
                o += c;
            }
        }
        if (Config.FinalLogitSoftcap is not float cap || cap <= 0f) return;
        // Process in <= int.MaxValue chunks (the span constructor is int-bounded).
        long offset = 0;
        while (offset < count)
        {
            int chunk = (int)Math.Min(count - offset, int.MaxValue);
            var span = new Span<float>(logits + offset, chunk);
            float inv = 1.0f / cap;
            TensorPrimitives.Multiply(span, inv, span);
            TensorPrimitives.Tanh(span, span);
            TensorPrimitives.Multiply(span, cap, span);
            offset += chunk;
        }
    }

    /// <summary>
    /// Fused forward across multiple in-flight sequences. Sequences are partitioned
    /// into a SIMPLE subgroup (GQA / MHA / MQA, no MLA, no MoE, no adapter) and a
    /// COMPLEX subgroup (any of those features present). The simple subgroup runs
    /// through <see cref="RunLayersAndFinalNormBatched"/>, which fuses the per-layer
    /// Q/K/V/O/gate/up/down GEMMs across sequences (one big <c>[Σ N_i, hidden] × W</c>
    /// dispatch instead of N small ones — the matmul-fusion win this method exists for).
    /// Complex sequences fall back to a per-seq <see cref="RunLayersAndFinalNormCore"/>
    /// loop. The lm_head GEMM is fused across the union of both subgroups, over only the rows
    /// that get logits: a request with <see cref="SequenceForwardRequest.LastTokenLogitsOnly"/>
    /// contributes (and gets back) its last row alone (#1267).
    /// </summary>
    /// <remarks>
    /// <para>Phase 5a fused the lm_head only. Phase 5b adds intra-block matmul fusion
    /// for the simple subgroup. Attention still runs per-seq (each sequence has its
    /// own KV cache, positions, and position offset) — only the GEMMs at the seam
    /// of the attention block are fused.</para>
    /// <para>Parity contract: byte-identical per-element logits vs the per-seq
    /// <see cref="Forward(System.ReadOnlySpan{int},System.ReadOnlySpan{int},int,IKvCache?)"/>
    /// loop. Each batched-GEMM output element is an independent dot product over a
    /// fixed-length contraction axis, so per-row results don't depend on the batched
    /// row count.</para>
    /// </remarks>
    public IReadOnlyList<ITensor> ForwardBatch(
        IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0) return Array.Empty<ITensor>();
        DotLLM.Core.Diagnostics.AbortableTapKvGuard.RefuseAbortableBatch(_taps.Current);
        if (requests.Count == 1)
        {
            var r0 = requests[0];
            return new[] { ForwardWithAdapter(r0.TokenIds.Span, r0.Positions.Span,
                                              deviceId, r0.KvCache, r0.Adapter, r0.LastTokenLogitsOnly) };
        }

        // #2359: every cache of the batch must be continuable by its request before ANY request runs (a refusal leaves every cache as it was); the fused packed
        // path below never reaches the per-sequence core, so the batch binds here.
        if (!LoraOwnershipGuardDisabled) { KvAdapterOwnership.RequireBatch(requests); KvAdapterOwnership.BindBatch(requests); }

        int hiddenSize = Config.HiddenSize;
        int vocabSize = Config.VocabSize;
        int totalTokens = 0;
        int outTotal = 0;
        foreach (var r in requests)
        {
            totalTokens += r.TokenIds.Length;
            outTotal += LogitRows(r);
        }

        _state.EnsureCapacity(totalTokens);

        // Partition into simple (matmul-fused) vs complex (per-seq fallback)
        // subgroups. The model-level capability is fixed at construction: if ANY
        // layer uses a feature the packed loop lacks (CanUsePackedBatch), every
        // sequence takes the per-seq core. The diagnostic post-embedding hook is
        // settable at runtime, so it is checked per call. LoRA adapters are
        // per-sequence, so each request is judged individually.
        bool modelHasComplexLayer = !_canUsePackedBatch || Gemma4PostEmbeddingHook is not null || ResidualModifier is not null;
        // A tap needs each sequence's own rows, like the residual modifier: the packed loop is bypassed (#1920).
        if (_taps.Current is not null)
        {
            if (!modelHasComplexLayer)
                DotLLM.Core.Diagnostics.HiddenStateTapRegistry.PathCounters.AddPackedBatchFallback();
            modelHasComplexLayer = true;
        }
        Span<int> simpleIdxs = requests.Count <= 256
            ? stackalloc int[requests.Count]
            : new int[requests.Count];
        Span<int> complexIdxs = requests.Count <= 256
            ? stackalloc int[requests.Count]
            : new int[requests.Count];
        int simpleCount = 0;
        int complexCount = 0;
        int simpleTotalTokens = 0;
        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            bool seqComplex = modelHasComplexLayer || r.Adapter is not null;
            if (seqComplex)
            {
                complexIdxs[complexCount++] = i;
            }
            else
            {
                simpleIdxs[simpleCount++] = i;
                simpleTotalTokens += r.TokenIds.Length;
            }
        }

        // Only the rows that get logits are kept (#1267): every row of an all-rows request, the
        // last row of a LastTokenLogitsOnly one. They are gathered, in request order, into a
        // contiguous [outTotal, hidden] block at the head of _state.HiddenState for ONE lm_head GEMM.
        // With no complex sequence the packed pass leaves every hidden row in request order, so the
        // gather is an in-place compaction. A per-seq RunLayersAndFinalNormCore call overwrites
        // _state.HiddenState from row 0, so with any complex sequence the kept rows are staged in a
        // pooled side buffer first (sized by kept rows, not by Σ N_i).
        float* hidden = (float*)_state.HiddenState;
        var pool = ArrayPool<float>.Shared;
        float[]? staged = complexCount > 0 ? pool.Rent(outTotal * hiddenSize) : null;
        try
        {
            // Per-seq offset of the first kept row in the gathered block, in request order.
            Span<int> outOffsets = requests.Count <= 256
                ? stackalloc int[requests.Count]
                : new int[requests.Count];
            int running = 0;
            for (int i = 0; i < requests.Count; i++)
            {
                outOffsets[i] = running;
                running += LogitRows(requests[i]);
            }

            // ── Simple subgroup: batched matmul path ────────────────────────
            // Writes its sequences' final hidden states into _state.HiddenState
            // packed in the order of `simpleIdxs[0..simpleCount]`.
            if (simpleCount > 0)
            {
                RunLayersAndFinalNormBatched(requests, simpleIdxs[..simpleCount], simpleTotalTokens);

                int packedOff = 0;
                for (int s = 0; s < simpleCount; s++)
                {
                    int origIdx = simpleIdxs[s];
                    int n = requests[origIdx].TokenIds.Length;
                    int keep = LogitRows(requests[origIdx]);
                    float* src = hidden + (long)(packedOff + n - keep) * hiddenSize;
                    var srcSpan = new ReadOnlySpan<float>(src, keep * hiddenSize);
                    if (staged is not null)
                    {
                        srcSpan.CopyTo(staged.AsSpan(outOffsets[origIdx] * hiddenSize, keep * hiddenSize));
                    }
                    else
                    {
                        // In-place compaction: dst never passes src, and CopyTo is overlap-safe.
                        float* dst = hidden + (long)outOffsets[origIdx] * hiddenSize;
                        if (dst != src)
                            srcSpan.CopyTo(new Span<float>(dst, keep * hiddenSize));
                    }

                    packedOff += n;
                }
            }

            // ── Complex subgroup: per-seq fallback (Phase 5a behaviour) ─────
            for (int c = 0; c < complexCount; c++)
            {
                int origIdx = complexIdxs[c];
                var r = requests[origIdx];
                int n = r.TokenIds.Length;
                int keep = LogitRows(r);
                if (r.Adapter is not null)
                {
                    ValidateAdapterForModel(r.Adapter);
                    LoraStage2.PrewarmAdapter(LoraAdapter.AsConcrete(r.Adapter));
                    _currentAdapter = r.Adapter;
                }
                try
                {
                    _tapSeqId = origIdx;
                    RunLayersAndFinalNormCore(r.TokenIds.Span, r.Positions.Span, r.KvCache);
                    new ReadOnlySpan<float>(hidden + (long)(n - keep) * hiddenSize, keep * hiddenSize)
                        .CopyTo(staged!.AsSpan(outOffsets[origIdx] * hiddenSize, keep * hiddenSize));
                }
                finally
                {
                    if (r.Adapter is not null) _currentAdapter = null;
                }
            }

            // Stack the staged rows back into _state.HiddenState in request order.
            staged?.AsSpan(0, outTotal * hiddenSize).CopyTo(new Span<float>(hidden, outTotal * hiddenSize));

            // One batched lm_head dispatch over the kept rows only.
            _state.EnsureLogitsCapacity(outTotal);   // only the kept rows (#1137)
            float* logitsPtr = (float*)_state.Logits;
            var rwOutput = _weights.RepackedOutput ?? default;
            GemmInterleaved(_weights.OutputWeight, _weights.OutputQuantType,
                hidden, logitsPtr,
                _weights.OutputOutputDim, _weights.OutputInputDim, outTotal,
                null, in rwOutput);

            // Per-request LM-head LoRA (#2173): adapter requests are the per-sequence ("complex") subgroup, their kept rows sit at outOffsets[i]; each gets its OWN adapter's delta.
            for (int i = 0; i < requests.Count; i++)
            {
                if (requests[i].Adapter is not { } headAdapter) continue;
                ModelSiteLora.ApplyHead(headAdapter,
                    hidden + (long)outOffsets[i] * hiddenSize, logitsPtr + (long)outOffsets[i] * vocabSize, LogitRows(requests[i]), hiddenSize, vocabSize, _threadPool, ModelSiteDoraG(headAdapter, LoraAdapter.LmHeadSite));
            }

            // Optional Gemma 2/3 final-logit soft-cap over the entire batched logits
            // block. Same convention as the per-seq path; no-op when not configured.
            ApplyFinalLogitSoftcap(logitsPtr, (long)outTotal * vocabSize);

            // Split logits per-seq: [keep_i, vocab] each.
            var results = new ITensor[requests.Count];
            for (int i = 0; i < requests.Count; i++)
            {
                int keep = LogitRows(requests[i]);
                var tensor = UnmanagedTensor.Allocate(new TensorShape(keep, vocabSize), DType.Float32, deviceId);
                new Span<float>(logitsPtr + (long)outOffsets[i] * vocabSize, keep * vocabSize).CopyTo(
                    new Span<float>((void*)tensor.DataPointer, keep * vocabSize));
                results[i] = tensor;
            }
            return results;
        }
        finally
        {
            if (staged is not null) pool.Return(staged);
        }
    }

    /// <summary>Number of logit rows <see cref="ForwardBatch"/> returns for <paramref name="request"/>.</summary>
    /// <param name="request">The batched request.</param>
    /// <returns>1 when the request asks for the last row only and has more than one token, otherwise its token count.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int LogitRows(in SequenceForwardRequest request)
        => request.LastTokenLogitsOnly && request.TokenIds.Length > 1 ? 1 : request.TokenIds.Length;

    /// <summary>
    /// Capability check for the Phase 5b matmul-fused batch path: false when the model
    /// uses any feature the packed <see cref="RunLayersAndFinalNormBatched"/> loop does not
    /// implement, in which case the entire batch falls back to the per-sequence core.
    /// </summary>
    /// <param name="config">The model configuration.</param>
    /// <param name="weights">The loaded model weights.</param>
    /// <returns>
    /// <see langword="true"/> when every layer is one the packed loop computes exactly as
    /// <see cref="RunLayersAndFinalNormCore"/> does; otherwise <see langword="false"/>.
    /// </returns>
    /// <remarks>
    /// The packed loop implements only the shared dense GQA layer: pre/post norms, biases,
    /// QK-norm, RoPE (incl. NoPE layers and per-layer tables), attention temperature,
    /// per-layer sliding window, attention soft-cap, Granite residual/logit scales and
    /// SwiGLU/GeGLU. Any feature the per-sequence core adds on top of that must be rejected
    /// here, or batched logits silently diverge from per-sequence ones (#1264).
    /// </remarks>
    private static bool CanUsePackedBatch(ModelConfig config, TransformerWeights weights)
    {
        if (config.HasDistinctValueHeadDim                                 // MiMo-V2 padded V heads
            || config.AttentionValueScale is not null                      // MiMo-V2 attention_value_scale
            || config.ActivationFunction == ActivationFunction.ReluSquared // BitNet ReLU²
            || config.Gemma3n is not null                                  // AltUp stream stack
            || config.DiffusionConfig is not null                          // diffusion region embedding
            || config.MuseGlimmer is not null                              // gated attention / embedding norm / post-norm eps (#2405)
            || config.NumSharedKvLayers > 0                                // Gemma 4 shared-KV layers
            || weights.PerLayerEmbedding is not null)                      // Gemma 4 per-layer embeddings
            return false;

        foreach (ref readonly var lw in weights.Layers.AsSpan())
        {
            if (lw.Mla is not null || lw.Moe is not null
                || lw.Gemma4 is not null || lw.Gemma3n is not null
                || lw.AttnSubNormWeight is not null || lw.FfnSubNormWeight is not null // BitNet Sub-LN
                || lw.AttnSinks is not null)                                           // gpt-oss sinks
                return false;
        }

        return true;
    }

    /// <summary>
    /// Phase 5b matmul-fused layer loop for the SIMPLE subgroup (GQA / MHA / MQA,
    /// no MLA / no MoE / no LoRA adapter). For each transformer layer:
    /// <list type="number">
    /// <item>Concat per-seq hidden states into a single <c>[Σ N_i, hidden]</c>
    ///   batched buffer (residual copy already does this via the packed layout
    ///   — sequences are stored contiguously in <c>_state.HiddenState</c>).</item>
    /// <item>One batched RMSNorm over <c>Σ N_i</c> rows.</item>
    /// <item>One batched QuantizeInput.</item>
    /// <item>One batched Q/K/V GEMM at <c>[Σ N_i, hidden] × [hidden, dim]</c>.</item>
    /// <item>Q/K/V outputs are sliced per-seq for RoPE + attention (each seq has
    ///   independent positions / position offset / KV cache).</item>
    /// <item>One batched O projection + residual.</item>
    /// <item>Same pattern for the FFN block (RMSNorm + gate/up GEMM + SwiGLU +
    ///   down GEMM + residual).</item>
    /// </list>
    /// At return, each simple sequence's final hidden state is packed contiguously
    /// in <c>_state.HiddenState</c> in <paramref name="simpleIdxs"/> order, having
    /// passed through the final RMSNorm.
    /// </summary>
    /// <remarks>
    /// Parity contract with <see cref="RunLayersAndFinalNormCore"/>: byte-identical
    /// per-element output. Each batched-GEMM output element is an independent dot
    /// product over a fixed-length contraction axis, so the FP accumulation order
    /// (and therefore the per-row result) does NOT depend on whether the GEMM
    /// processes 1 or <c>Σ N_i</c> rows.
    /// </remarks>
    [SkipLocalsInit]
    private unsafe void RunLayersAndFinalNormBatched(
        IReadOnlyList<SequenceForwardRequest> requests,
        ReadOnlySpan<int> simpleIdxs,
        int simpleTotalTokens)
    {
        // The batched path attends through per-request KV caches; a distinct
        // per-layer head dim is cacheless-only (see GuardKvCacheHeadDim).
        if (HasDistinctPerLayerHeadDim)
            throw new NotSupportedException(
                $"Gemma 4 with distinct global_head_dim ({Config.GlobalHeadDim}) and head_dim "
                + $"({Config.HeadDim}) is not supported on the batched (KV-cached) forward path. "
                + "Use the cacheless single-sequence Forward path.");

        int maxSeq = Config.MaxSequenceLength;
        // Validate positions per-seq (mirrors the per-seq core).
        for (int s = 0; s < simpleIdxs.Length; s++)
        {
            var positions = requests[simpleIdxs[s]].Positions.Span;
            for (int i = 0; i < positions.Length; i++)
            {
                if ((uint)positions[i] >= (uint)maxSeq)
                    throw new ArgumentOutOfRangeException(nameof(requests),
                        $"Position {positions[i]} at index {i} of sequence {simpleIdxs[s]} exceeds max sequence length {maxSeq}.");
            }
        }

        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int headDim = Config.HeadDim;
        int intermediateSize = Config.IntermediateSize;
        int qStride = numHeads * headDim;
        float eps = Config.NormEpsilon;

        // Total tokens across simple seqs. The caller has already called
        // EnsureCapacity on _state for at least this much.
        int total = simpleTotalTokens;

        // EventBased: batched is by definition multi-token (we early-return at
        // requests.Count==1 above, so simpleCount + complexCount ≥ 2; even with
        // 4× decode the batched matmul is "prefill-shaped" relative to a 1-token
        // dispatch). The per-seq fallback path may flip back to SpinWait inside
        // RunLayersAndFinalNormCore — that's fine, both modes are independent.
        _threadPool?.SetDispatchMode(DispatchMode.EventBased);

        float* hidden = (float*)_state.HiddenState;
        float* residual = (float*)_state.Residual;
        float* normOut = (float*)_state.NormOutput;
        float* q = (float*)_state.Q;
        float* k = (float*)_state.K;
        float* v = (float*)_state.V;
        float* attnOut = (float*)_state.AttnOutput;
        float* ffnGate = (float*)_state.FfnGate;
        float* ffnUp = (float*)_state.FfnUp;
        float* siluOut = (float*)_state.SiluOutput;

        // Packed per-seq token offsets (into the batched [total, *] buffers).
        // simpleIdxs[s] gives the caller-supplied request index for sub-seq s,
        // packedOffsets[s] gives where that seq starts in the batched buffers.
        Span<int> packedOffsets = simpleIdxs.Length <= 256
            ? stackalloc int[simpleIdxs.Length]
            : new int[simpleIdxs.Length];
        int run = 0;
        for (int s = 0; s < simpleIdxs.Length; s++)
        {
            packedOffsets[s] = run;
            run += requests[simpleIdxs[s]].TokenIds.Length;
        }

        // 1. EMBEDDING LOOKUP — pack per-seq directly into the batched buffer.
        for (int s = 0; s < simpleIdxs.Length; s++)
        {
            var r = requests[simpleIdxs[s]];
            int n = r.TokenIds.Length;
            EmbeddingLookup(r.TokenIds.Span, hidden + (long)packedOffsets[s] * hiddenSize, hiddenSize, r.Adapter);
        }

        // 2. TRANSFORMER LAYERS
        var repackedLayers = _weights.RepackedLayers;
        int numLayers = DebugMaxLayers switch
        {
            < 0 => 0,
            0 => Config.NumLayers,
            _ => Math.Min(DebugMaxLayers, Config.NumLayers)
        };

        for (int layer = 0; layer < numLayers; layer++)
        {
            ref readonly var lw = ref _weights.Layers[layer];
            var rl = repackedLayers?[layer];

            // Per-attention-type KV-head count (Gemma 4 dual-KV-head). Uniform
            // Config.NumKvHeads for every other architecture.
            int numKvHeadsLayer = GetLayerKvHeads(layer);
            int kvStrideLayer = numKvHeadsLayer * headDim;

            byte* inputQ8Scratch = (byte*)_state.InputQ8Scratch;

            // a. Copy hidden → residual (whole packed buffer).
            new Span<float>(hidden, total * hiddenSize).CopyTo(new Span<float>(residual, total * hiddenSize));

            // b. Batched RMSNorm: same per-row math as the prefill path of the
            // unfused loop (each row is an independent normalisation). Loop is
            // identical to RunLayersAndFinalNormCore's prefill RMSNorm.
            for (int t = 0; t < total; t++)
            {
                PreNorm(
                    new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                    lw.AttnNormWeight, eps,
                    new Span<float>(normOut + t * hiddenSize, hiddenSize));
            }

            // c. Batched QuantizeInput + Q/K/V projections at n=total.
            byte* preQuantNorm = QuantizeInput(normOut, inputQ8Scratch, hiddenSize, total, lw.QQuantType);

            var rwQ = rl?.Q ?? default;
            var rwK = rl?.K ?? default;
            var rwV = rl?.V ?? default;
            GemmInterleaved(lw.QWeight, lw.QQuantType, normOut, q, lw.QOutputDim, lw.QInputDim, total,
                preQuantNorm, in rwQ);
            GemmInterleaved(lw.KWeight, lw.KQuantType, normOut, k, lw.KOutputDim, lw.KInputDim, total,
                IsCompatiblePreQuant(lw.QQuantType, lw.KQuantType) ? preQuantNorm : null, in rwK);
            GemmInterleaved(lw.VWeight, lw.VQuantType, normOut, v, lw.VOutputDim, lw.VInputDim, total,
                IsCompatiblePreQuant(lw.QQuantType, lw.VQuantType) ? preQuantNorm : null, in rwV);

            // Optional bias (operates over all batched rows uniformly).
            AddBias(lw.QBias, q, lw.QOutputDim, total);
            AddBias(lw.KBias, k, lw.KOutputDim, total);
            AddBias(lw.VBias, v, lw.VOutputDim, total);

            // Optional QK-norms (Qwen3-style) — independently applied per row.
            if (lw.QNormWeight is not null)
                ApplyPerHeadNorm(lw.QNormWeight, q, numHeads, headDim, total, eps);
            if (lw.KNormWeight is not null)
                ApplyPerHeadNorm(lw.KNormWeight, k, numKvHeadsLayer, headDim, total, eps);

            // d/e. Per-sequence RoPE + Attention + KV-cache update. The Q/K/V
            // slices live at packedOffsets[s] in the batched buffers; we hand
            // each slice and the seq's own positions to the per-seq kernels.
            // Attention writes its output back into attnOut at the same offset,
            // re-stacking the post-attention tokens into a single packed buffer
            // ready for the next batched GEMM (O projection).
            bool applyRoPE = !Config.IsNoRopeLayer(layer);
            var (ropeCos, ropeSin, ropeDimLayer, ropeTypeLayer) = GetLayerRope(layer);
            for (int s = 0; s < simpleIdxs.Length; s++)
            {
                int origIdx = simpleIdxs[s];
                var r = requests[origIdx];
                int n = r.TokenIds.Length;
                int off = packedOffsets[s];
                var positions = r.Positions.Span;

                float* qSlice = q + (long)off * qStride;
                float* kSlice = k + (long)off * kvStrideLayer;
                float* vSlice = v + (long)off * kvStrideLayer;
                float* aSlice = attnOut + (long)off * qStride;

                if (applyRoPE)
                {
                    RoPE.Execute(
                        new Span<float>(qSlice, n * qStride),
                        new Span<float>(kSlice, n * kvStrideLayer),
                        positions,
                        numHeads, numKvHeadsLayer, headDim, ropeDimLayer,
                        ropeCos, ropeSin, ropeTypeLayer);
                }
                ApplyAttnTemperature(qSlice, positions, n, qStride);

                IKvCache kvCache = r.KvCache;
                // KV cache is required on the request — write new K/V then attend
                // over the cached range.
                var kRef = new TensorRef(n, kvStrideLayer, DType.Float32, -1, (nint)kSlice);
                var vRef = new TensorRef(n, kvStrideLayer, DType.Float32, -1, (nint)vSlice);
                kvCache.Update(kRef, vRef, positions, layer);

                int seqKv = kvCache.CurrentLength;
                int? layerSlidingWindow = GetLayerSlidingWindow(layer);
                float attnScale = Config.AttentionScoreScale(headDim);
                float attnSoftCap = Config.AttnLogitSoftcap ?? 0f;
                if (kvCache is IQuantizedKvCache qkvCache)
                {
                    PrescaleQForKernelDefault(qSlice, n * qStride, attnScale, headDim);
                    AttendQuantizedKv(qSlice, qkvCache, layer, aSlice,
                        n, seqKv, numHeads, numKvHeadsLayer, headDim, positions[0], _threadPool,
                        layerSlidingWindow, attnSoftCap);
                }
                else
                {
                    AttendCachedF32(qSlice, kvCache, layer, aSlice, n, positions[0],
                        numHeads, numKvHeadsLayer, headDim, attnScale, layerSlidingWindow, attnSoftCap);
                }
            }

            // f. Batched O projection: [total, qStride] × [qStride, hidden] → [total, hidden] into normOut.
            byte* preQuantAttn = QuantizeInput(attnOut, inputQ8Scratch, qStride, total, lw.OQuantType);
            var rwO = rl?.O ?? default;
            GemmInterleaved(lw.OWeight, lw.OQuantType, attnOut, normOut, lw.OOutputDim, lw.OInputDim, total,
                preQuantAttn, in rwO);
            AddBias(lw.OBias, normOut, lw.OOutputDim, total);

            // g0. Gemma post-attention RMSNorm before the residual add (no-op
            // when PostAttnNormWeight is null — non-Gemma two-norm layout).
            if (lw.PostAttnNormWeight is float[] postAttnNorm)
            {
                for (int t = 0; t < total; t++)
                    RmsNorm.Execute(
                        new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                        postAttnNorm, eps,
                        new Span<float>(normOut + t * hiddenSize, hiddenSize));
            }

            // g. Residual add: hidden ← residual + normOut (all batched rows).
            ScaleSublayerOutput(normOut, total * hiddenSize);   // Granite residual multiplier (no-op otherwise)
            for (int t = 0; t < total; t++)
            {
                Add.Execute(
                    new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                    new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                    new Span<float>(hidden + t * hiddenSize, hiddenSize));
            }

            // h. Copy hidden → residual (snapshot for FFN block).
            new Span<float>(hidden, total * hiddenSize).CopyTo(new Span<float>(residual, total * hiddenSize));

            // i. Batched FFN RMSNorm + Gate/Up + SwiGLU + Down.
            for (int t = 0; t < total; t++)
            {
                PreNorm(
                    new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                    lw.FfnNormWeight, eps,
                    new Span<float>(normOut + t * hiddenSize, hiddenSize));
            }

            byte* preQuantFfn = QuantizeInput(normOut, inputQ8Scratch, hiddenSize, total, lw.GateQuantType);

            var rwGate = rl?.Gate ?? default;
            var rwUp = rl?.Up ?? default;
            GemmInterleaved(lw.GateWeight, lw.GateQuantType, normOut, ffnGate, lw.GateOutputDim, lw.GateInputDim, total,
                preQuantFfn, in rwGate);
            GemmInterleaved(lw.UpWeight, lw.UpQuantType, normOut, ffnUp, lw.UpOutputDim, lw.UpInputDim, total,
                IsCompatiblePreQuant(lw.GateQuantType, lw.UpQuantType) ? preQuantFfn : null, in rwUp);

            AddBias(lw.GateBias, ffnGate, lw.GateOutputDim, total);
            AddBias(lw.UpBias, ffnUp, lw.UpOutputDim, total);

            // Fused gate activation per row: GeGLU (Gemma) or SwiGLU.
            for (int t = 0; t < total; t++)
            {
                float* gateT = ffnGate + t * intermediateSize;
                float* upT = ffnUp + t * intermediateSize;
                float* siluT = siluOut + t * intermediateSize;

                var gateSpan = new ReadOnlySpan<float>(gateT, intermediateSize);
                var upSpan = new ReadOnlySpan<float>(upT, intermediateSize);
                var outSpan = new Span<float>(siluT, intermediateSize);
                if (_useGeGLU)
                    FusedOps.GeGLUTanh(gateSpan, upSpan, outSpan);
                else
                    FusedOps.SwiGLU(gateSpan, upSpan, outSpan);
            }

            // Batched Down projection: [total, intermediate] × [intermediate, hidden] → [total, hidden] into normOut.
            byte* preQuantSilu = QuantizeInput(siluOut, inputQ8Scratch, intermediateSize, total, lw.DownQuantType);
            var rwDown = rl?.Down ?? default;
            GemmInterleaved(lw.DownWeight, lw.DownQuantType, siluOut, normOut, lw.DownOutputDim, lw.DownInputDim, total,
                preQuantSilu, in rwDown);
            AddBias(lw.DownBias, normOut, lw.DownOutputDim, total);

            // j0. Gemma post-FFN RMSNorm before the residual add (no-op when null).
            if (lw.PostFfnNormWeight is float[] postFfnNorm)
            {
                for (int t = 0; t < total; t++)
                    RmsNorm.Execute(
                        new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                        postFfnNorm, eps,
                        new Span<float>(normOut + t * hiddenSize, hiddenSize));
            }

            // k. Final residual add.
            ScaleSublayerOutput(normOut, total * hiddenSize);   // Granite residual multiplier (no-op otherwise)
            for (int t = 0; t < total; t++)
            {
                Add.Execute(
                    new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                    new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                    new Span<float>(hidden + t * hiddenSize, hiddenSize));
            }
        }

        // 3. FINAL NORM (in-place: hidden → hidden) over all batched rows.
        for (int t = 0; t < total; t++)
        {
            float* hiddenT = hidden + t * hiddenSize;
            float* normOutT = normOut + t * hiddenSize;

            RmsNorm.Execute(
                new ReadOnlySpan<float>(hiddenT, hiddenSize),
                _weights.OutputNormWeight,
                eps,
                new Span<float>(normOutT, hiddenSize));

            new Span<float>(normOutT, hiddenSize).CopyTo(new Span<float>(hiddenT, hiddenSize));
        }
    }

    private ILoraAdapter? _sitesValidated;   // last adapter whose site names passed: the per-forward check is one reference compare

    /// <inheritdoc/>
    /// <remarks>
    /// Accepts only the projection names this model has an apply site for: q/k/v/o and gate/up/down, the MLA projections (q_a / q_b / q / kv_a_proj_with_mqa / kv_b / o), the
    /// per-expert <c>mlp.experts.{j}.{gate,up,down}_proj</c>, the router <c>mlp.gate</c> (its delta joins the raw logits before the bias, softmax and top-k, so it can change the
    /// selected experts, #2143) on a layer with exactly one shared expert <c>mlp.shared_expert.{gate,up,down}_proj</c> and <c>mlp.shared_expert_gate</c> (before the sigmoid), and the fused <c>mlp.shared_experts.{gate,up,down}_proj</c> (HF DeepSeek name, width n*sI; with several shared experts expert k = slice [k*sI,(k+1)*sI), with one it is that expert's own site, #2143).
    /// Anything else is refused by name rather than dropped (#2108), and so is a MoE site on a layer that has no such MoE part (a dense layer, a shared-expert site on a layer without shared experts). BitNet I2_S MoE layers apply the router and routed-expert sites (#2143).
    /// </remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _sitesValidated)) return;
        if (adapter.HasDora) RequireDoraAcceptable(adapter);   // #2171: DoRA is applied on dense q/k/v/o + gate/up/down only; everything else is refused by name
        if (adapter.EnumerateWeights() is { } entries)
        {
            List<string>? bad = null;
            var spellings = new HashSet<(int Layer, string Kind, bool Plural)>();
            // Model-level sites (#2173, #2334): applied by EmbeddingLookup / RunLmHead and admitted through the shared check (shape, rank, unknown names, a DoRA magnitude this host
            // does not apply). A bidirectional embedding tower (EmbeddingGemma) has no LM head: its head site is refused by name. DiffusionGemma self-conditioning needs no refusal: its soft
            // embed reads embed_tokens.weight directly, which peft's wrapper returns UNADAPTED (BaseTunerLayer.weight -> base_layer.weight), so the base-table read IS the peft semantic.
            if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(TransformerModel), Config.VocabSize, Config.HiddenSize, new ModelSiteSupport(Embedding: true, Head: !Config.BidirectionalAttention, Dora: true));   // (DoRA at the two sites: RequireDoraAcceptable + ModelSiteDora)
            foreach (var (layer, proj, _, w) in entries)
            {
                if (LoraModelSites.IsModelSiteEntry(layer)) continue;
                if (proj.StartsWith("mlp.shared_expert.", StringComparison.Ordinal)) spellings.Add((layer, proj[(proj.LastIndexOf('.') + 1)..], false));
                else if (proj.StartsWith("mlp.shared_experts.", StringComparison.Ordinal)) spellings.Add((layer, proj[(proj.LastIndexOf('.') + 1)..], true));
                bool known = proj is "q_proj" or "k_proj" or "v_proj" or "o_proj" or "gate_proj" or "up_proj" or "down_proj"
                                 or "q_a_proj" or "q_b_proj" or "kv_a_proj_with_mqa" or "kv_b_proj"
                                 or "mlp.gate" or "mlp.shared_expert_gate"
                                 or "mlp.shared_expert.gate_proj" or "mlp.shared_expert.up_proj" or "mlp.shared_expert.down_proj"
                                 or "mlp.shared_experts.gate_proj" or "mlp.shared_experts.up_proj" or "mlp.shared_experts.down_proj"
                             || (proj == "attn_gate" && Config.MuseGlimmer is not null)   // #2418: the gated-attention gate (muse-glimmer); no other model has the site
                             || Qwen3MoeHybridLora.TryParseExpertSite(proj, out _, out _);
                if (!known) { (bad ??= []).Add($"layer {layer} '{proj}'"); continue; }
                if (MoeSiteRefusal(layer, proj, w) is { } why) (bad ??= []).Add($"layer {layer} '{proj}' ({why})");
                else if (MlaAttentionSiteRefusal(proj) is { } mlaWhy) (bad ??= []).Add($"layer {layer} '{proj}' ({mlaWhy})");
            }
            // both spellings of the SAME shared projection of one layer would stack two deltas on one weight: refused by name
            foreach (var (layer, kind, plural) in spellings)
                if (!plural && spellings.Contains((layer, kind, true)))
                    (bad ??= []).Add($"layer {layer} 'mlp.shared_expert.{kind}' and 'mlp.shared_experts.{kind}' (both spellings target the same shared projection: use one)");
            if (bad is not null)
                throw new LoraNotSupportedException(
                    $"LoRA adapter '{adapter.Name}': {nameof(TransformerModel)} has no apply site for these adapter sites: {string.Join(", ", bad.Take(8))}{(bad.Count > 8 ? $", and {bad.Count - 8} more" : "")} "
                    + "(other targets are not adapted). The adapter is refused rather than partly applied.");
        }
        // Shapes too: the server resolves the adapter before it binds the model, so a model swap in between can hand this model an adapter that was validated for another
        // one. The scheduler admits at Submit through this hook, so such an adapter is refused there, not inside a batch it would fail together with its co-batched requests (#2135).
        if (!adapter.IsCompatible(Config))
            throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}' does not fit this model (layer count, hidden size or per-projection dimensions differ): it was loaded for another model.");
        EnsureDoraScales(adapter);   // #2171: the DoRA row-norm pass runs at ADMISSION (server startup, /v1/lora/load, CLI --lora), not in the first request
        _sitesValidated = adapter;
    }

    /// <summary>
    /// Why an attention name has no apply site on this model (or null). On an MLA model: there is no separate k / v projection, and only the Q form the model has (monolithic
    /// <c>q_proj</c>, or <c>q_a_proj</c> / <c>q_b_proj</c>) is applied (#2143; the CPU used to drop k / v / the wrong q_proj silently, and let a q_a / q_b entry on a monolithic-Q model
    /// through admission to fail later as a generic error). On a model without MLA attention the MLA names have no site at all.
    /// </summary>
    private string? MlaAttentionSiteRefusal(string proj)
    {
        if (Config.MlaConfig is not { } mla)
            return proj is "q_a_proj" or "q_b_proj" or "kv_a_proj_with_mqa" or "kv_b_proj" ? "this model has no MLA attention" : null;
        return proj switch
        {
            "k_proj" or "v_proj" => "MLA attention has no separate k / v projection: adapt kv_a_proj_with_mqa / kv_b_proj",
            "q_proj" when mla.QLoraRank > 0 => "this model has a factorised Q (q_a_proj / q_b_proj), not a monolithic one",
            "q_a_proj" or "q_b_proj" when mla.QLoraRank <= 0 => "this model has a monolithic Q (q_proj), not a factorised one",
            _ => null,
        };
    }

    /// <summary>Why a MoE site (router, shared expert, shared gate vector, routed expert) has no apply site on <paramref name="layer"/> of THIS model (or null when it has one).</summary>
    private string? MoeSiteRefusal(int layer, string proj, LoraLayerWeights w)
    {
        bool expert = Qwen3MoeHybridLora.TryParseExpertSite(proj, out _, out _);
        if ((uint)layer >= (uint)_weights.Layers.Length) return null;   // IsCompatible reports the layer range
        // A dense FFN name on a MoE layer has no apply site (the MoE branch replaces the dense FFN; HF / llama.cpp name the experts mlp.experts.{j}.* and the shared expert
        // mlp.shared_expert.*, never a bare gate_proj / up_proj / down_proj): it used to pass and be silently dropped. Gemma 4's MoE layers keep their own dense MLP (it is adapted).
        if (proj is "gate_proj" or "up_proj" or "down_proj")
            return _weights.Layers[layer].Moe is not null && _weights.Layers[layer].Gemma4 is null
                ? "this is a MoE layer: its dense FFN has no site, the routed experts are adapted as mlp.experts.{j}.*" : null;
        if (!expert && !proj.StartsWith("mlp.", StringComparison.Ordinal)) return null;
        var moe = _weights.Layers[layer].Moe;
        if (moe is null) return "not a MoE layer";
        if (proj == "mlp.shared_expert_gate")
            return moe.SharedExpertGate is null ? "this layer has no shared-expert gate vector"
                : moe.SharedGateProj.Length != 1 ? "the shared-expert gate vector addresses exactly one shared expert" : null;
        bool singular = proj.StartsWith("mlp.shared_expert.", StringComparison.Ordinal), plural = proj.StartsWith("mlp.shared_experts.", StringComparison.Ordinal);
        if (singular && moe.SharedGateProj.Length != 1)
            return "adapter shared-expert sites address exactly one shared expert; this layer has " + moe.SharedGateProj.Length + " (several shared experts use the fused mlp.shared_experts.* sites)";
        if (plural && moe.SharedGateProj.Length < 1) return "this layer has no shared expert";
        if (singular || plural)
        {
            // #2143: the factor must match the LOADED projection (one fused expert of width sI, or n experts of sI each: fused width n*sI): mirrors the CUDA check, so a width the kernel would reject mid-request is refused at admission
            int width = moe.SharedGateProj.Length * moe.SharedIntermediateSize;
            bool down = proj.EndsWith("down_proj", StringComparison.Ordinal);
            bool ok = down ? w.InputDim == width && w.OutputDim == _weights.HiddenSize : w.InputDim == _weights.HiddenSize && w.OutputDim == width;
            if (!ok) return $"factor shape {w.InputDim}x{w.OutputDim} differs from the loaded shared projection ({(down ? width + "x" + _weights.HiddenSize : _weights.HiddenSize + "x" + width)}, input x output)";
        }
        return null;
    }

    /// <summary>
    /// Validates that <paramref name="adapter"/> is compatible with this
    /// model and that its targeted projections do not collide with
    /// out-of-scope MLA / MoE structures. Called once per LoRA-aware Forward.
    /// </summary>
    private void ValidateAdapterForModel(ILoraAdapter adapter)
    {
        RequireAdapterAcceptable(adapter);   // #2108: an entry with no apply site is refused by name (cached per adapter)
        if (!adapter.IsCompatible(Config))
            throw new InvalidOperationException(
                $"LoRA adapter '{adapter.Name}' is not compatible with the loaded model "
                + "(layer count, hidden size, or per-projection dimensions mismatch).");
        EnsureDoraScales(adapter);   // #2171: DoRA row-norm pass, once per (adapter, scale) on this model

        // Phase 4d.2: MLA / MoE rejections are lifted. The standard
        // ApplyLoraDelta call sites are only reached on non-MLA / dense FFN
        // layers (the MLA branch in Forward routes through MlaAttention which
        // has its own LoRA hooks; MoE routes through MoeSwiGluMlp, which now
        // also resolves per-expert "mlp.experts.{j}.{proj}" entries — see
        // Gemma4Moe / PeftAdapterLoader's MoeExpertPathRegex). Adapters that
        // target standard q/k/v/o or gate/up/down on MLA layers still pass
        // through silently — applying the delta there requires the
        // MLA-specific (q_a_proj, q_b_proj, q_proj, kv_a_proj_with_mqa,
        // kv_b_proj, o_proj) projection names, which are all wired: every one
        // of the three MLA forward kernels — Execute (Phase A, expanded
        // cache), ExecuteLatent (Phase B, absorbed decode), and
        // ExecuteLatentHybrid (Phase C, hybrid expand-prefill / absorbed-
        // decode) — now applies each of those deltas, including kv_b_proj,
        // which is never expanded as a plain GEMV in the absorbed kernels:
        // its delta is folded into the absorbed Q/K/V math via a low-rank
        // "delta-expansion" over the cached latent (Phase B) or applied
        // directly to the fully-expanded per-position scratch (Phase C's
        // expand-prefill sub-path) — see
        // MlaAttention.ApplyKvBProjLoraDeltaExpanded for the derivation. A
        // target that isn't one of the above names (or the per-expert MoE
        // names) is a no-op rather than an error.
    }

    /// <summary>
    /// Applies the LoRA delta for <paramref name="projName"/> at
    /// <paramref name="layer"/> if the active adapter targets that site.
    /// No-op when there is no active adapter or no entry for this projection.
    /// <para>
    /// Phase 4d.5 / Gap 2 — when the caller has already quantised
    /// <paramref name="x"/> for the base projection's GEMM
    /// (<see cref="QuantizeInput"/>) and passes the resulting buffer as
    /// <paramref name="preQuantX"/>, AND <paramref name="preQuantXType"/> is
    /// <see cref="QuantizationType.Q8_0"/>, AND the adapter's B factor is
    /// <see cref="LoraWeightDType.Q8_0"/>, the LoRA stage-1 GEMM re-uses
    /// the pre-quantised buffer via
    /// <see cref="LoraDelta.ApplyQ8_0BWithPreQuantX"/> instead of dequanting B
    /// to F32 and running an F32 GEMM. This closes the residual −16% prefill
    /// regression the Phase 4d.4 dequant-once path left on the table on a
    /// Q8_0 base (Strix Halo / Llama-3.2-1B). The default arguments give the
    /// legacy F32 / dequant-once behaviour.
    /// </para>
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ApplyLoraDelta(int layer, string projName,
                                float* x, float* y, int seqLen, int inputDim, int outputDim,
                                byte* preQuantX = null,
                                QuantizationType preQuantXType = QuantizationType.F32)
    {
        if (_currentAdapter is null) return;

        // DIFFUSION region split: real DiffusionGemma PEFT adapters train INDEPENDENT
        // LoRA deltas for the prompt (encoder) and canvas (decoder) rows of the SAME
        // unified [prompt|canvas] forward — mirroring the backbone's own region-aware
        // per-layer scalar (see RunGemma4Layer's regionP / enc_layer_output_scale).
        // preQuantX is never non-null on this path (only the generic non-Gemma4 layer
        // path passes it, and that path never runs under DiffusionConfig), so a plain
        // pointer-offset split is safe here.
        bool diffusion = Config.DiffusionConfig is not null;
        if (diffusion && _currentMaskSpec.Mode == AttentionMaskMode.Hybrid && preQuantX is null)
        {
            int p = Math.Clamp(_currentMaskSpec.PrefixLength, 0, seqLen);
            if (p > 0)
                LoraProjection.Apply(_currentAdapter, layer, projName, x, y,
                                     p, inputDim, outputDim, _threadPool,
                                     region: LoraRegion.Encoder);
            if (p < seqLen)
                LoraProjection.Apply(_currentAdapter, layer, projName,
                                     x + (long)p * inputDim, y + (long)p * outputDim,
                                     seqLen - p, inputDim, outputDim, _threadPool,
                                     region: LoraRegion.Decoder);
            return;
        }

        LoraProjection.Apply(_currentAdapter, layer, projName, x, y,
                             seqLen, inputDim, outputDim, _threadPool,
                             preQuantX, preQuantXType, allowDora: true);
        // DoRA (#2171): the per-output scale follows the delta (plain LoRA: no-op). The self-conditioning and diffusion-region paths above refuse DoRA at admission.
        ApplyDoraScale(layer, projName, y, seqLen, outputDim);
    }

    /// <summary>
    /// Applies the LoRA delta for DiffusionGemma's model-level self-conditioning module
    /// (<see cref="ApplySelfConditioning"/>'s gate/up/down GeGLU MLP). Unlike
    /// <see cref="ApplyLoraDelta"/>, this does NOT go through the diffusion
    /// encoder/decoder region split: self-conditioning is a single computation that runs
    /// once per forward and only ever touches canvas rows (there is no prompt/canvas row
    /// split to make for it — the caller already restricts <paramref name="x"/> /
    /// <paramref name="y"/> to the <c>canvasLen</c> rows). Looked up under
    /// <see cref="LoraAdapter.SelfConditioningLayerIndex"/> with
    /// <see cref="LoraRegion.Any"/>, using the same <c>gate_proj</c>/<c>up_proj</c>/
    /// <c>down_proj</c> names the dense FFN uses (see
    /// <see cref="PeftAdapterLoader"/>'s <c>SelfConditioningPathRegex</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ApplySelfConditioningLoraDelta(string projName,
                                                float* x, float* y, int canvasLen, int inputDim, int outputDim)
    {
        if (_currentAdapter is null) return;

        LoraProjection.Apply(_currentAdapter, LoraAdapter.SelfConditioningLayerIndex, projName, x, y,
                             canvasLen, inputDim, outputDim, _threadPool,
                             region: LoraRegion.Any);
    }

    /// <summary>
    /// The pre-attention / pre-FFN RMSNorm. OLMo 2 has none (post-norm-only layout): the sublayer then reads the raw
    /// residual stream, so this is a plain copy; every other architecture runs the RMSNorm.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void PreNorm(ReadOnlySpan<float> x, float[] weight, float eps, Span<float> y)
    {
        if (_postNormOnly) x.CopyTo(y);
        else RmsNorm.Execute(x, weight, eps, y);
    }

    /// <summary>
    /// Granite residual multiplier: scales a sublayer output in place BEFORE it is added back to the residual
    /// stream (<c>h = h + residual_scale * sublayer(h)</c>). No-op (one comparison) when the model has none.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ScaleSublayerOutput(float* buf, int count)
    {
        if (_residualScale != 1.0f)
            TensorPrimitives.Multiply(new Span<float>(buf, count), _residualScale, new Span<float>(buf, count));
    }

    /// <summary>
    /// Gemma-3n's cached attention: a quantized cache (q8_0/q4_0) goes through the quantized kernel (Q prescaled to the kernel's fixed
    /// <c>1/sqrt(headDim)</c>), anything else through <see cref="AttendCachedF32"/>. Until #1892's review this arm called
    /// <see cref="AttendCachedF32"/> for every cache, whose <c>GetKeysRef</c> is empty on a <c>QuantizedKvCache</c>.
    /// TurboQuant stays refused for Gemma-3n at the capability check (not validated on this arm).
    /// </summary>
    private void AttendGemma3nCached(float* q, IKvCache kvCache, int cacheLayer, float* output, int seqLen, int positionOffset,
        int numHeads, int numKvHeads, int headDim, int qStride, float scale, int? slidingWindow, float softCap)
    {
        if (kvCache is IQuantizedKvCache qkv)
        {
            PrescaleQForKernelDefault(q, seqLen * qStride, scale, headDim);
            AttendQuantizedKv(q, qkv, cacheLayer, output, seqLen, kvCache.CurrentLength, numHeads, numKvHeads, headDim, positionOffset,
                _threadPool, slidingWindow, softCap);
        }
        else
        {
            AttendCachedF32(q, kvCache, cacheLayer, output, seqLen, positionOffset, numHeads, numKvHeads, headDim, scale, slidingWindow,
                softCap);
        }
    }

    /// <summary>
    /// Attention over a quantized KV cache. A TurboQuant cache (<see cref="ITurboQuantKvCache"/>) is read in place in rotated code
    /// space: the query is rotated before and the output rotated back after (#1892). Every other quantized cache keeps the plain
    /// kernel; the plain kernel refuses a TurboQuant cache, so no host can reach it without the rotations.
    /// </summary>
    private static void AttendQuantizedKv(float* q, IQuantizedKvCache cache, int layer, float* output,
                                          int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim, int positionOffset,
                                          ComputeThreadPool? pool, int? slidingWindow, float softCap, float[]? sinks = null)
    {
        if (cache is ITurboQuantKvCache tq)
            Attention.ExecuteTurboQuant(q, tq, layer, output, seqQ, seqKv, numHeads, numKvHeads, headDim, positionOffset, pool,
                                        slidingWindow, softCap, sinks);
        else
            Attention.Execute(q, cache, layer, output, seqQ, seqKv, numHeads, numKvHeads, headDim, positionOffset, pool,
                              slidingWindow, softCap, sinks);
    }

    /// <summary>
    /// The quantized-KV attention kernel has no score-scale parameter (it hard-codes <c>1/sqrt(headDim)</c>).
    /// Multiplying Q by <c>scale * sqrt(headDim)</c> first realises any other scale exactly
    /// (<c>(q*c)·k/sqrt(d) = scale * q·k</c>), including under the soft-cap (applied after the scale).
    /// </summary>
    private static void PrescaleQForKernelDefault(float* q, int count, float scale, int headDim)
    {
        float fix = scale * MathF.Sqrt(headDim);
        if (MathF.Abs(fix - 1.0f) > 1e-6f)
            TensorPrimitives.Multiply(new Span<float>(q, count), fix, new Span<float>(q, count));
    }

    /// <summary>
    /// Mistral-3 / Ministral-3 attention temperature (llama.cpp <c>llm_graph_input_attn_temp</c>):
    /// multiplies every post-RoPE query row by <see cref="ModelConfig.AttnTemperatureAt"/> of its
    /// position. No-op (single branch) for every other model (#743).
    /// </summary>
    /// <summary>
    /// In place: widens each token's V rows from <c>numKvHeads * vDim</c> (head-major, contiguous) to
    /// <c>numKvHeads * kDim</c> by zero-padding every head from <paramref name="vDim"/> to <paramref name="kDim"/> columns.
    /// Walks tokens and heads from the end so the widening never overwrites unread source columns.
    /// </summary>
    internal static unsafe void ExpandValueHeads(float* v, int seqLen, int numKvHeads, int vDim, int kDim)
    {
        if (vDim == kDim) return;
        if (vDim > kDim) throw new ArgumentOutOfRangeException(nameof(vDim), "V head dim larger than K head dim is not supported by the padded CPU path.");
        for (int t = seqLen - 1; t >= 0; t--)
        {
            float* src = v + (long)t * numKvHeads * vDim;
            float* dst = v + (long)t * numKvHeads * kDim;
            for (int h = numKvHeads - 1; h >= 0; h--)
            {
                // dst >= src for every (t, h): safe to move high-to-low (Buffer.MemoryCopy handles overlap).
                Buffer.MemoryCopy(src + h * vDim, dst + h * kDim, vDim * sizeof(float), vDim * sizeof(float));
                new Span<float>(dst + h * kDim + vDim, kDim - vDim).Clear();
            }
        }
    }

    /// <summary>
    /// In place: compacts each token's attention output from <c>numHeads * kDim</c> to <c>numHeads * vDim</c> by dropping
    /// the (zero) pad columns of every head. Inverse of the widening done by <see cref="ExpandValueHeads"/>.
    /// </summary>
    internal static unsafe void CompactAttentionHeads(float* attnOut, int seqLen, int numHeads, int kDim, int vDim)
    {
        if (vDim == kDim) return;
        for (int t = 0; t < seqLen; t++)
        {
            float* src = attnOut + (long)t * numHeads * kDim;
            float* dst = attnOut + (long)t * numHeads * vDim;
            for (int h = 0; h < numHeads; h++)
                Buffer.MemoryCopy(src + h * kDim, dst + h * vDim, vDim * sizeof(float), vDim * sizeof(float));
        }
    }

    private void ApplyAttnTemperature(float* q, ReadOnlySpan<int> positions, int seqLen, int qStride)
    {
        if (Config.AttnTemperatureScale == 0f) return;
        for (int t = 0; t < seqLen; t++)
        {
            float f = Config.AttnTemperatureAt(positions[t]);
            System.Numerics.Tensors.TensorPrimitives.Multiply(new Span<float>(q + (long)t * qStride, qStride), f, new Span<float>(q + (long)t * qStride, qStride));
        }
    }

    /// <summary>
    /// Applies RMSNorm per attention head to a Q or K tensor [seqLen, numHeads * headDim].
    /// Used for QK-norm (Qwen3-style) where each head vector is independently normalized
    /// after projection and before RoPE.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplyPerHeadNorm(float[] normWeight, float* qk,
        int numHeads, int headDim, int seqLen, float eps)
    {
        int stride = numHeads * headDim;

        // OLMoE applies a SINGLE RMSNorm over the entire Q/K projection (weight
        // length == num_heads*head_dim) before splitting into heads, whereas
        // Qwen3/Gemma apply a PER-HEAD RMSNorm (weight length == head_dim) after
        // the split. Distinguish by the resolved weight length. When numHeads==1
        // the two are numerically identical, so the guard is harmless.
        if (numHeads > 1 && normWeight.Length == stride)
        {
            for (int t = 0; t < seqLen; t++)
            {
                float* row = qk + t * stride;
                RmsNorm.Execute(
                    new ReadOnlySpan<float>(row, stride), normWeight, eps,
                    new Span<float>(row, stride));
            }
            return;
        }

        for (int t = 0; t < seqLen; t++)
        {
            for (int h = 0; h < numHeads; h++)
            {
                float* head = qk + t * stride + h * headDim;
                var input = new ReadOnlySpan<float>(head, headDim);
                var output = new Span<float>(head, headDim);
                RmsNorm.Execute(input, normWeight, eps, output);
            }
        }
    }

    /// <summary>
    /// Adds a bias vector [outputDim] to each row of a [seqLen, outputDim] output buffer.
    /// No-op when <paramref name="bias"/> is null (zero overhead for bias-less models).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddBias(float[]? bias, float* output, int outputDim, int seqLen)
    {
        if (bias is null) return;
        for (int t = 0; t < seqLen; t++)
        {
            var row = new Span<float>(output + t * outputDim, outputDim);
            TensorPrimitives.Add((ReadOnlySpan<float>)row, bias, row);
        }
    }

    /// <summary>
    /// Dispatches to the appropriate GEMV kernel based on quantization type.
    /// Passes <see cref="_threadPool"/> for parallel execution.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Gemv(nint weights, QuantizationType qt, float* x, float* y, int m, int k)
    {
        if (qt == QuantizationType.NVFP4)
            GemmNvfp4Scaled(weights, x, y, m, k, 1);
        else if (qt == QuantizationType.Q8_0)
            MatMul.GemvQ8_0((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.Q5_0)
            MatMul.GemvQ5_0((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.Q2_K)
            MatMul.GemvQ2_K((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.Q3_K)
            MatMul.GemvQ3_K((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.IQ4_XS)
            MatMul.GemvIQ4_XS((byte*)weights, x, y, m, k, _threadPool);
        else if (MatMul.IsCodebookIq(qt))
            MatMul.GemvIQCodebook(qt, (byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.Q4_K)
            MatMul.GemvQ4_K((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.Q5_K)
            MatMul.GemvQ5_K((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.Q6_K)
            MatMul.GemvQ6_K((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.MXFP4)
            MatMul.GemvMxfp4((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.F32)
            MatMul.GemvF32((float*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.F16)
            MatMul.GemvF16(weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.BF16)
            // Shift-widen BF16 kernel, weights read as BF16 in place (#1118); DOTLLM_CPU_BF16_KERNEL=0 restores dequant-rows.
            MatMul.GemvBf16(weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.I2_S)
            MatMul.GemvI2_S((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.TERN_B64_F16)
            TernB64F16.GemvQ8((byte*)weights, x, y, m, k, _threadPool);   // overlay ternary (#1706): packed blocks, int8 activations
        else if (qt == QuantizationType.Q2_0)
            MatMul.GemvQ2_0((byte*)weights, x, y, m, k, _threadPool);   // upstream ggml Q2_0 x Q8_0, packed (#2074)
        else if (qt == QuantizationType.PQ2_0)
            MatMul.GemvPQ2_0((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.PTQ1_0)
            MatMul.GemvPTQ1_0((byte*)weights, x, y, m, k, _threadPool);
        else if (MatMul.HasPackedLegacyDot(qt))
            // Q4_0/Q4_1/Q5_1/IQ4_NL — packed × Q8_1 dot instead of dequantize-to-F32 (#489).
            MatMul.GemvLegacyQuant((byte*)weights, qt, x, y, m, k, _threadPool);
        else
            MatMul.GemvDequantRows((byte*)weights, qt, x, y, m, k, _threadPool);
    }

    /// <summary>
    /// DIAGNOSTIC (<c>DOTLLM_DIAG_F32ACT_ALL=1</c>): every quantized dense projection runs dequantize-rows x F32 activations instead of the
    /// quantized-activation kernels (combine with <c>DOTLLM_Q4E_DIAG_F32ACT=1</c> for the MoE banks). The F32-activation control for a
    /// quantized-model divergence hunt (#1599): with both set the forward is bit-identical across batch shapes.
    /// </summary>
    private static readonly bool s_diagF32Act = Environment.GetEnvironmentVariable("DOTLLM_DIAG_F32ACT_ALL") == "1";

    /// <summary>DIAGNOSTIC (<c>DOTLLM_DIAG_EMBED_NOISE=&lt;eps&gt;</c>): multiplies every embedding element by <c>1 + eps*u</c>, u in [-1,1] (fixed seed): the noise-injection floor probe (#1599).</summary>
    private static readonly float s_diagEmbedNoise = float.TryParse(Environment.GetEnvironmentVariable("DOTLLM_DIAG_EMBED_NOISE"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var nz) ? nz : 0f;

    /// <summary>
    /// Dispatches to the appropriate GEMM kernel based on quantization type.
    /// Passes <see cref="_threadPool"/> for parallel execution.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Gemm(nint weights, QuantizationType qt, float* b, float* c,
                      int m, int k, int n, byte* preQuantizedInput = null)
    {
        if (s_diagF32Act && qt is not (QuantizationType.F32 or QuantizationType.F16))
            MatMul.GemmDequantRows((byte*)weights, qt, b, c, m, k, n, _threadPool);
        else if (qt == QuantizationType.LittleBit)
            GemmLittleBit(weights, b, c, m, k, n);
        else if (qt == QuantizationType.NVFP4)
            GemmNvfp4Scaled(weights, b, c, m, k, n);
        else if (qt == QuantizationType.Q8_0)
            MatMul.GemmQ8_0((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.Q5_0)
            MatMul.GemmQ5_0((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.Q2_K)
            MatMul.GemmQ2_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.Q3_K)
            MatMul.GemmQ3_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.IQ4_XS)
            MatMul.GemmIQ4_XS((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (MatMul.IsCodebookIq(qt))
            MatMul.GemmIQCodebook(qt, (byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.Q4_K)
            MatMul.GemmQ4_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.Q5_K)
            MatMul.GemmQ5_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.Q6_K)
            MatMul.GemmQ6_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.MXFP4)
            MatMul.GemmMxfp4((byte*)weights, b, c, m, k, n, _threadPool);
        else if (qt == QuantizationType.F32)
            MatMul.GemmF32((float*)weights, b, c, m, k, n, _threadPool);
        else if (qt == QuantizationType.F16)
            MatMul.GemmF16(weights, b, c, m, k, n, _threadPool);
        else if (qt == QuantizationType.BF16)
            // Shift-widen BF16 kernel, weights read as BF16 in place (#1118); DOTLLM_CPU_BF16_KERNEL=0 restores dequant-rows.
            MatMul.GemmBf16(weights, b, c, m, k, n, _threadPool);
        else if (qt == QuantizationType.I2_S)
            MatMul.GemmI2_S((byte*)weights, b, c, m, k, n, _threadPool);
        else if (qt == QuantizationType.TERN_B64_F16)
            TernB64F16.GemmQ8((byte*)weights, b, c, m, k, n, _threadPool);   // overlay ternary (#1706)
        else if (qt == QuantizationType.Q2_0)
            MatMul.GemmQ2_0((byte*)weights, b, c, m, k, n, _threadPool);   // (#2074)
        else if (qt == QuantizationType.PQ2_0)
            MatMul.GemmPQ2_0((byte*)weights, b, c, m, k, n, _threadPool);
        else if (qt == QuantizationType.PTQ1_0)
            MatMul.GemmPTQ1_0((byte*)weights, b, c, m, k, n, _threadPool);
        else if (MatMul.HasPackedLegacyDot(qt))
            // Q4_0/Q4_1/Q5_1/IQ4_NL — packed × Q8_1 dot instead of dequantize-to-F32 (#489).
            MatMul.GemmLegacyQuantOrDequant((byte*)weights, qt, b, c, m, k, n, _threadPool, preQuantizedInput);
        else
            // Formats with no dedicated vec_dot kernel (BF16, Q4_0/Q4_1/Q5_1, Q2_K/Q3_K, the IQ
            // family). MatMul.GemmDequantRows decodes each weight row once and reuses it across
            // all n columns, row-parallel over the pool — bit-identical to the serial per-token
            // fallback it replaces, just not single-threaded any more (#263).
            MatMul.GemmDequantRows((byte*)weights, qt, b, c, m, k, n, _threadPool);
    }

    /// <summary>
    /// NVFP4 projection (#1578): the NVFP4 x Q8_0 GEMM, then the weight's per-tensor second-level scale
    /// (<c>X.scale</c>, from <see cref="TransformerWeights.WeightScales"/>) multiplied into the output, as llama.cpp's
    /// <c>build_lora_mm</c> does (<c>res = mul_mat(w, x) * w_s</c>). A weight without a scale entry is left unscaled.
    /// </summary>
    private void GemmNvfp4Scaled(nint weights, float* b, float* c, int m, int k, int n)
    {
        MatMul.GemmNvfp4((byte*)weights, b, c, m, k, n, _threadPool);
        if (_weights.WeightScales is { } scales && scales.TryGetValue(weights, out float scale))
            MoeSwiGluMlp.ScaleInPlace(c, (long)n * m, scale);
    }

    private DotLLM.Cpu.Kernels.Experimental.LittleBitScratch[]? _littleBitScratch;

    /// <summary>
    /// LittleBit factorized projection (#864): c[t*m..] = layer(b[t*k..]) for each of the n tokens. Decode (n == 1) runs the
    /// row-parallel GEMV; prefill (n &gt; 1) parallelises over tokens with per-thread scratch. The model is driven by one
    /// caller at a time, so the scratch set is shared across layers.
    /// </summary>
    private void GemmLittleBit(nint token, float* b, float* c, int m, int k, int n)
    {
        var layer = FactorizedWeights.Get(token);
        if (layer.DOut != m || layer.DIn != k)
            throw new InvalidOperationException($"LittleBit layer is {layer.DOut}x{layer.DIn}, call expects {m}x{k}.");
        var (dIn, r) = layer.ScratchDims;
        int threads = Math.Max(1, _threadPool?.ThreadCount ?? 1);
        var set = _littleBitScratch;
        if (set is null || set.Length != threads || set[0].MaxDInPad < dIn || set[0].MaxRPad < r)
        {
            int nd = Math.Max(dIn, set?[0].MaxDInPad ?? 0), nr = Math.Max(r, set?[0].MaxRPad ?? 0);
            if (set is not null) foreach (var s0 in set) s0.Dispose();
            set = new DotLLM.Cpu.Kernels.Experimental.LittleBitScratch[threads];
            for (int i = 0; i < threads; i++) set[i] = new DotLLM.Cpu.Kernels.Experimental.LittleBitScratch(nd, nr);
            _littleBitScratch = set;
        }
        layer.GemmTokens(b, c, n, set, _threadPool);
        FactorizedWeights.GetSalient(token)?.AddTo(b, c, n, k);   // NanoQuant salient columns (#869)
    }

    /// <summary>
    /// Minimum row byte stride for R4 interleaving to be beneficial.
    /// Below this, 4 rows span &lt; 4KB (1 page) and the hardware prefetcher
    /// handles the original stride efficiently. Above this, R4 contiguity
    /// avoids cross-page TLB misses and prefetcher stride-limit failures.
    /// </summary>
    private const int InterleavedMinRowBytes = 1024;
    private static readonly bool _r4DecodeKQuants = Environment.GetEnvironmentVariable("DOTLLM_R4_DECODE_KQUANT") == "1";

    /// <summary>
    /// True when the R4 repacked kernels should serve this projection. K-quants are exempt from
    /// <see cref="InterleavedMinRowBytes"/>: their "R4" layout is just four rows' super-blocks adjacent
    /// and the 4-row strided dot is far faster than the row-major GEMV even on short rows (Gemma-4 E2B
    /// K=1536 Q4_K rows are 864 B: decode 13 -> 19 tok/s with the exemption).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool UseR4(in WeightRepacking.RepackedWeight rw, QuantizationType qt)
        => rw.Ptr != 0 && (rw.RowBytes >= InterleavedMinRowBytes
            || qt is QuantizationType.Q4_K or QuantizationType.Q5_K or QuantizationType.Q6_K);

    /// <summary>
    /// GEMV using R4-interleaved repacked weights for improved cache locality.
    /// Falls back to original Gemv when repacked weight is default (Ptr == 0)
    /// or when row stride is too small for interleaving to help.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void GemvInterleaved(nint origWeights, QuantizationType qt, float* x, float* y,
                                 int m, int k, in WeightRepacking.RepackedWeight rw)
    {
        if (!UseR4(in rw, qt))
        {
            Gemv(origWeights, qt, x, y, m, k);
            return;
        }

        // Quantize input for the interleaved ComputeRows variant
        byte* inputQ8Scratch = (byte*)_state.InputQ8Scratch;
        if (qt == QuantizationType.Q8_0)
        {
            int blockCount = k / Q8_0GroupSize;
            int xQ8Bytes = blockCount * Q8_0BlockBytes;
            byte* xQ8 = (byte*)(_threadPool?.GetWorkerScratch(0, xQ8Bytes) ?? (nint)inputQ8Scratch);
            MatMul.QuantizeF32ToQ8_0(x, xQ8, k);
            MatMul.ComputeRowsQ8_0Interleaved((byte*)rw.Ptr, xQ8, y, rw.FullGroupCount, rw.TailRows, blockCount, _threadPool);
        }
        else if (qt == QuantizationType.Q5_0)
        {
            int blockCount = k / Q8_0GroupSize;
            int xQ8Bytes = blockCount * MatMul.Q8_1BlockBytes;
            byte* xQ8 = (byte*)(_threadPool?.GetWorkerScratch(0, xQ8Bytes) ?? (nint)inputQ8Scratch);
            MatMul.QuantizeF32ToQ8_1(x, xQ8, k);
            MatMul.ComputeRowsQ5_0Interleaved((byte*)rw.Ptr, xQ8, y, rw.FullGroupCount, rw.TailRows, blockCount, _threadPool);
        }
        else if (qt is QuantizationType.Q4_K or QuantizationType.Q5_K or QuantizationType.Q6_K)
        {
            int superBlockCount = k / 256;
            int xQ8KBytes = superBlockCount * MatMul.Q8_K_BlockBytes;
            byte* xQ8K = (byte*)(_threadPool?.GetWorkerScratch(0, xQ8KBytes) ?? (nint)inputQ8Scratch);
            MatMul.QuantizeF32ToQ8_K(x, xQ8K, k);
            if (qt == QuantizationType.Q4_K)
                MatMul.ComputeRowsQ4_KInterleaved((byte*)rw.Ptr, xQ8K, y, rw.FullGroupCount, rw.TailRows, superBlockCount, _threadPool);
            else if (qt == QuantizationType.Q5_K)
                MatMul.ComputeRowsQ5_KInterleaved((byte*)rw.Ptr, xQ8K, y, rw.FullGroupCount, rw.TailRows, superBlockCount, _threadPool);
            else
                MatMul.ComputeRowsQ6_KInterleaved((byte*)rw.Ptr, xQ8K, y, rw.FullGroupCount, rw.TailRows, superBlockCount, _threadPool);
        }
        else
        {
            Gemv(origWeights, qt, x, y, m, k);
        }
    }

    /// <summary>
    /// GEMM using R4-interleaved repacked weights, for every batch size.
    /// </summary>
    /// <remarks>
    /// Issue #530: this used to dispatch on batch size — <c>n == 1</c> through the repacked
    /// <c>ComputeRows*Interleaved</c> kernels, <c>n &gt; 1</c> through <see cref="Gemm"/> over the
    /// original row-major weights for every non-Q8_0 quant. That made a token's logits depend on
    /// how many tokens shared its forward pass. Both arms now run the repacked kernels, so a row's
    /// output is bit-identical regardless of <paramref name="n"/>.
    /// The multi-token form tiles over 4-row groups (the L2-tiled shape that already won for Q8_0),
    /// not the outer-product microkernels, which don't win on AVX2 due to RyuJIT register pressure
    /// (12 YMM accumulators spill with only 16 registers available).
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void GemmInterleaved(nint origWeights, QuantizationType qt, float* b, float* c,
                                 int m, int k, int n, byte* preQuantizedInput,
                                 in WeightRepacking.RepackedWeight rw)
    {
        if (s_diagF32Act || !UseR4(in rw, qt))
        {
            // No repacked copy, or rows too short for interleaving to pay: original path.
            Gemm(origWeights, qt, b, c, m, k, n, preQuantizedInput);
            return;
        }

        if (n > 1)
        {
            // Multi-token: L2-tiled GEMM over the R4 layout. Same tiling shape as the row-major
            // path, so it inherits the interleaved dot kernel's advantage instead of fighting
            // register pressure the way the outer-product microkernels do (Step 26, #61).
            if (qt == QuantizationType.Q8_0 && preQuantizedInput != null)
            {
                MatMul.GemmR4TiledQ8_0((byte*)rw.Ptr, preQuantizedInput, c,
                    rw.FullGroupCount, rw.TailRows, k / 32, m, n, _threadPool);
                return;
            }

            // Every other repackable quant takes kernels whose per-row arithmetic equals the n == 1 arm's, so the
            // result does not depend on batch size or composition (#530). Q4_K: 16+ tokens take the row-lane GEMM and
            // every Q4_K kernel (this one and the decode GEMV) follows the same row-lane arithmetic (#1927). Self-quantizes
            // when the caller had no compatible pre-quantized buffer.
            switch (qt)
            {
                case QuantizationType.Q8_0:
                    MatMul.GemmR4TiledQ8_0((byte*)rw.Ptr, b, preQuantizedInput, c,
                        rw.FullGroupCount, rw.TailRows, k / 32, m, k, n, _threadPool);
                    return;
                case QuantizationType.Q5_0:
                    MatMul.GemmR4TiledQ5_0((byte*)rw.Ptr, b, preQuantizedInput, c,
                        rw.FullGroupCount, rw.TailRows, k / 32, m, k, n, _threadPool);
                    return;
                case QuantizationType.Q4_K:
                    MatMul.GemmR4TiledQ4_K((byte*)rw.Ptr, b, preQuantizedInput, c,
                        rw.FullGroupCount, rw.TailRows, k / 256, m, k, n, _threadPool);
                    return;
                case QuantizationType.Q5_K:
                    MatMul.GemmR4TiledQ5_K((byte*)rw.Ptr, b, preQuantizedInput, c,
                        rw.FullGroupCount, rw.TailRows, k / 256, m, k, n, _threadPool);
                    return;
                case QuantizationType.Q6_K:
                    MatMul.GemmR4TiledQ6_K((byte*)rw.Ptr, b, preQuantizedInput, c,
                        rw.FullGroupCount, rw.TailRows, k / 256, m, k, n, _threadPool);
                    return;
            }

            Gemm(origWeights, qt, b, c, m, k, n, preQuantizedInput);
            return;
        }

        // Single token on a K-quant: the row-major GEMV beats the R4 ComputeRows arm on decode (Gemma-4 E2B,
        // same session: 26-28 vs 16-17 tok/s with identical bits - both run the same 4-row dot, #933), so
        // decode keeps reading the mmap weights and the R4 copy only serves n > 1.
        if ((qt is QuantizationType.Q4_K or QuantizationType.Q5_K or QuantizationType.Q6_K) && !_r4DecodeKQuants)
        {
            Gemm(origWeights, qt, b, c, m, k, n, preQuantizedInput);
            return;
        }

        // Single-token with pre-quantized input: use interleaved ComputeRows directly
        if (preQuantizedInput != null)
        {
            DispatchInterleavedComputeRows(qt, (byte*)rw.Ptr, preQuantizedInput, c,
                rw.FullGroupCount, rw.TailRows, k);
            return;
        }

        // Single-token without pre-quantized: quantize + interleaved dispatch
        GemvInterleaved(origWeights, qt, b, c, m, k, in rw);
    }

    /// <summary>
    /// Dispatches interleaved ComputeRows for a given quant type with pre-quantized input.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void DispatchInterleavedComputeRows(QuantizationType qt, byte* repackedWeights,
        byte* preQuantInput, float* result, int fullGroups, int tailRows, int k)
    {
        if (qt == QuantizationType.Q8_0)
            MatMul.ComputeRowsQ8_0Interleaved(repackedWeights, preQuantInput, result,
                fullGroups, tailRows, k / 32, _threadPool);
        else if (qt == QuantizationType.Q5_0)
            MatMul.ComputeRowsQ5_0Interleaved(repackedWeights, preQuantInput, result,
                fullGroups, tailRows, k / 32, _threadPool);
        else if (qt == QuantizationType.Q4_K)
            MatMul.ComputeRowsQ4_KInterleaved(repackedWeights, preQuantInput, result,
                fullGroups, tailRows, k / 256, _threadPool);
        else if (qt == QuantizationType.Q5_K)
            MatMul.ComputeRowsQ5_KInterleaved(repackedWeights, preQuantInput, result,
                fullGroups, tailRows, k / 256, _threadPool);
        else if (qt == QuantizationType.Q6_K)
            MatMul.ComputeRowsQ6_KInterleaved(repackedWeights, preQuantInput, result,
                fullGroups, tailRows, k / 256, _threadPool);
    }

    /// <summary>
    /// Returns true when a pre-quantized buffer produced for <paramref name="preQuantSource"/>
    /// can be safely reused for a GEMM targeting <paramref name="target"/>.
    /// K-quant types share Q8_K layout. Q8_0 and Q5_0 each use different input quantization
    /// (Q8_0 and Q8_1 respectively) and cannot share pre-quantized buffers.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsCompatiblePreQuant(QuantizationType preQuantSource, QuantizationType target)
    {
        if (preQuantSource == target) return true;

        bool sourceIsKQuant = MatMul.UsesQ8KDot(preQuantSource);
        bool targetIsKQuant = MatMul.UsesQ8KDot(target);
        if (sourceIsKQuant && targetIsKQuant) return true;

        // Q8_0 and Q5_0 no longer share input format — Q8_0 uses Q8_0, Q5_0 uses Q8_1.
        return false;
    }

    /// <summary>
    /// Pre-quantizes [seqLen, dim] f32 input for GEMM reuse across Q/K/V or Gate/Up projections.
    /// K-quant types (Q4_K, Q5_K, Q6_K) use Q8_K (float32 scale, 256 elements/block).
    /// Q8_0 uses Q8_0 (Half scale, 32 elements/block).
    /// Q5_0 uses Q8_1 (Half d + Half s, 32 elements/block) with precomputed block sums.
    /// Returns the scratch pointer if quantized, otherwise null.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte* QuantizeInput(float* input, byte* scratch, int dim, int seqLen,
                                       QuantizationType qt)
    {
        int family = QuantFamily(qt, seqLen);
        if (family == 0) return null;
        QuantizeInputRange(input, scratch, dim, 0, seqLen, family);
        return scratch;
    }

    /// <summary><see cref="QuantizeInput"/> with the token rows spread across the pool (bit-identical, per-row independent).</summary>
    private byte* QuantizeInputPar(float* input, byte* scratch, int dim, int seqLen, QuantizationType qt)
    {
        int family = QuantFamily(qt, seqLen);
        if (family == 0) return null;
        var c = new ParTokCtx { Kind = ParTokKindQuant, SeqLen = seqLen, Dim = dim, In = input, Q = scratch, QFamily = family };
        RunParTok(ref c);
        return scratch;
    }

    /// <summary>Activation-quantizer family for a weight type: 0 none, 1 Q8_K, 2 Q8_1, 3 Q8_0 (same priority order as always).</summary>
    private static int QuantFamily(QuantizationType qt, int seqLen)
    {
        if (MatMul.UsesQ8KDot(qt)) return 1;
        // Q5_0 and the packed legacy quants (Q4_0/Q4_1/Q5_1/IQ4_NL, #489) all dot against Q8_1.
        if (qt == QuantizationType.Q5_0 || MatMul.UsesPackedLegacyDot(qt, seqLen)) return 2;
        if (qt == QuantizationType.Q8_0) return 3;
        return 0;
    }

    private static void QuantizeInputRange(float* input, byte* scratch, int dim, int t0, int t1, int family)
    {
        if (family == 1)
        {
            int blockCount = dim / 256; // Q8_K_GroupSize
            int q8kRowBytes = blockCount * MatMul.Q8_K_BlockBytes;
            for (int t = t0; t < t1; t++)
                MatMul.QuantizeF32ToQ8_K(input + (long)t * dim, scratch + (long)t * q8kRowBytes, dim);
        }
        else if (family == 2)
        {
            int blockCount = dim / Q8_1GroupSize;
            int q8_1RowBytes = blockCount * MatMul.Q8_1BlockBytes;
            for (int t = t0; t < t1; t++)
                MatMul.QuantizeF32ToQ8_1(input + (long)t * dim, scratch + (long)t * q8_1RowBytes, dim);
        }
        else
        {
            int blockCount = dim / Q8_0GroupSize;
            int q8RowBytes = blockCount * Q8_0BlockBytes;
            for (int t = t0; t < t1; t++)
                MatMul.QuantizeF32ToQ8_0(input + (long)t * dim, scratch + (long)t * q8RowBytes, dim);
        }
    }

    /// <summary>
    /// Copies or dequantizes one row of the embedding table per token into the hidden state buffer.
    /// </summary>
    private void EmbeddingLookup(ReadOnlySpan<int> tokenIds, float* hidden, int hiddenSize, ILoraAdapter? adapter = null)
    {
        nint embPtr = _weights.TokenEmbedWeight;
        var qt = _weights.TokenEmbedQuantType;
        // Embedding LoRA (#2173): a column GATHER of the down factor per token, never a GEMM; added BEFORE the Gemma embedding scale (peft Embedding.forward multiplies the
        // adapter output by the module's embed_scale too). Only this lookup is adapted: a tied LM head, the self-conditioning soft-embed sweep and the PLE identity table read
        // the base table, exactly as peft only wraps the embed_tokens MODULE.
        LoraLayerWeights? embLora = adapter?.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite);
        nint embG = embLora is { HasMagnitude: true } ? ModelSiteDoraG(adapter, LoraAdapter.EmbedTokensSite) : 0;   // DoRA: g (.) (row + delta), F16 per hidden column (built at admission)

        for (int t = 0; t < tokenIds.Length; t++)
        {
            int tokenId = tokenIds[t];
            if ((uint)tokenId >= (uint)Config.VocabSize)
                throw new ArgumentOutOfRangeException(nameof(tokenIds),
                    $"Token ID {tokenId} at position {t} is out of range [0, {Config.VocabSize}).");

            float* dest = hidden + t * hiddenSize;
            var destSpan = new Span<float>(dest, hiddenSize);

            if (qt == QuantizationType.F32)
            {
                // Direct copy
                float* src = (float*)embPtr + (long)tokenId * hiddenSize;
                new ReadOnlySpan<float>(src, hiddenSize).CopyTo(destSpan);
            }
            else if (qt == QuantizationType.Q8_0)
            {
                // Dequantize one row: each row is hiddenSize elements in Q8_0 blocks
                int blocksPerRow = hiddenSize / Q8_0GroupSize;
                long rowOffset = (long)tokenId * blocksPerRow * Q8_0BlockBytes;
                nint rowPtr = embPtr + (nint)rowOffset;
                Dequantize.ToFloat32(rowPtr, hiddenSize, QuantizationType.Q8_0, destSpan);
            }
            else if (qt == QuantizationType.F16)
            {
                Half* src = (Half*)embPtr + (long)tokenId * hiddenSize;
                System.Numerics.Tensors.TensorPrimitives.ConvertToSingle(
                    new ReadOnlySpan<Half>(src, hiddenSize), destSpan);
            }
            else
            {
                // Generic dequant fallback for any supported quant type (Q4_K, Q5_K, Q6_K, Q5_0, etc.)
                if (EmbeddingRowDecoder.Supports(qt))
                {
                    // #2538: addressed by element, so a row that is not a whole number of blocks (hidden % 256 != 0 on a K-quant) is read correctly.
                    EmbeddingRowDecoder.DecodeRow(embPtr, qt, hiddenSize, tokenId, destSpan);
                }
                else
                {
                    long rowBytes = Dequantize.RowByteSize(hiddenSize, qt);
                    long rowOffset = (long)tokenId * rowBytes;
                    nint rowPtr = embPtr + (nint)rowOffset;
                    Dequantize.ToFloat32(rowPtr, hiddenSize, qt, destSpan);
                }
            }

            if (embLora is { } ew) ModelSiteLora.AddEmbeddingRow(adapter!, in ew, tokenId, destSpan, embG);

            // Gemma embedding scaling: multiply by sqrt(hidden_size). No-op for
            // every architecture that leaves ModelConfig.EmbeddingScale null
            // (_embeddingScale == 1.0f), so non-Gemma output is bit-identical.
            if (_embeddingScale != 1.0f)
                TensorPrimitives.Multiply(destSpan, _embeddingScale, destSpan);

            // Muse Glimmer: unscaled, weight-less RMS-norm of the embedding row (llama.cpp build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS)).
            if (_embeddingRmsNorm)
                RmsNorm.ExecuteUnit(destSpan, Config.NormEpsilon, destSpan);
        }
    }

    /// <summary>
    /// Gathers the Per-Layer Embeddings (PLE) token-identity rows into
    /// <paramref name="dest"/> <c>[seq, rowWidth]</c> (rowWidth = numLayers*pleDim),
    /// dequantizing per token and applying the ScaledWordEmbedding factor
    /// <paramref name="scale"/> = √pleDim. Mirrors <see cref="EmbeddingLookup"/>'s
    /// per-row dequant switch but for the wide per-layer table.
    /// </summary>
    private void GatherPerLayerIdentity(
        ReadOnlySpan<int> tokenIds, float* dest, int rowWidth, float scale,
        nint tablePtr, QuantizationType qt)
        => Gemma4PerLayerInputs.GatherIdentity(_weights.PerLayerEmbedding!, tokenIds, dest, rowWidth, scale);

    /// <summary>
    /// Dequantizes one token-embedding row (token id <paramref name="tokenId"/>) into
    /// <paramref name="dest"/> [hiddenSize], WITHOUT the Gemma embedding scale. Mirrors the
    /// per-row dequant in <see cref="EmbeddingLookup"/> but raw (the SC soft-embed folds
    /// the sqrt(n_embd) scale once, per canvas column, after the vocab sweep).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void DequantEmbeddingRowRaw(int tokenId, Span<float> dest, int hiddenSize)
    {
        nint embPtr = _weights.TokenEmbedWeight;
        var qt = _weights.TokenEmbedQuantType;
        if (qt == QuantizationType.F32)
        {
            float* src = (float*)embPtr + (long)tokenId * hiddenSize;
            new ReadOnlySpan<float>(src, hiddenSize).CopyTo(dest);
        }
        else if (qt == QuantizationType.F16)
        {
            Half* src = (Half*)embPtr + (long)tokenId * hiddenSize;
            TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(src, hiddenSize), dest);
        }
        else
        {
            long rowBytes = Dequantize.RowByteSize(hiddenSize, qt);
            nint rowPtr = embPtr + (nint)((long)tokenId * rowBytes);
            Dequantize.ToFloat32(rowPtr, hiddenSize, qt, dest);
        }
    }

    /// <summary>
    /// DiffusionGemma self-conditioning (dg_canvas_embed). For each of the
    /// <paramref name="canvasLen"/> canvas rows (sequence rows [P, P+canvasLen)), adds a
    /// gated GeGLU MLP signal of the PREVIOUS step's canvas logits to the canvas embedding
    /// IN PLACE on <paramref name="hidden"/>, BEFORE the caller's weight-less rms_norm:
    /// <code>
    /// soft[c]   = sqrt(n_embd) * Σ_v softmax(prev_logits[c])[v] * tok_embd[v]
    /// normed[c] = rms_norm(soft[c]) * self_cond_pre_norm
    /// sc_sig[c] = self_cond_down( gelu_tanh(self_cond_gate·normed[c]) * (self_cond_up·normed[c]) )
    /// hidden[P+c] += sc_sig[c]
    /// </code>
    /// The soft-embed sweeps the (vocab × n_embd) table ONCE per step — each embedding row is
    /// dequantized once and scatter-accumulated into all C canvas soft-vectors weighted by that
    /// token's probability. The gate/up/down are batched as single [C × …] GEMMs. SC consumes the
    /// FULL distribution (no mask suppression). Caller guarantees <c>_weights.SelfCond</c>,
    /// <c>_scPrevLogits</c>, and <c>_scCanvasLen == canvasLen</c> are valid.
    /// </summary>
    private void ApplySelfConditioning(float* hidden, int p, int canvasLen, int hiddenSize, float eps)
    {
        var sc = _weights.SelfCond!;
        int vocab = Config.VocabSize;
        int ff = sc.GateOut;            // dense FFN width (2112)
        float embScale = _embeddingScale; // sqrt(n_embd)
        float[] prev = _scPrevLogits!;

        // soft[c] : weighted token-embedding sum per canvas column [canvasLen × hidden].
        float[] softBuf = ArrayPool<float>.Shared.Rent(canvasLen * hiddenSize);
        // probs[c] : softmax of prev_logits[c] over vocab (sc_temp_inv = 1.0).
        float[] probsBuf = ArrayPool<float>.Shared.Rent(canvasLen * vocab);
        float[] rowBuf = ArrayPool<float>.Shared.Rent(hiddenSize);
        // GeGLU MLP scratch (batched over canvasLen).
        float[] normedBuf = ArrayPool<float>.Shared.Rent(canvasLen * hiddenSize);
        float[] gateBuf = ArrayPool<float>.Shared.Rent(canvasLen * ff);
        float[] upBuf = ArrayPool<float>.Shared.Rent(canvasLen * ff);
        float[] geluBuf = ArrayPool<float>.Shared.Rent(canvasLen * ff);
        float[] sigBuf = ArrayPool<float>.Shared.Rent(canvasLen * hiddenSize);
        try
        {
            var softSpan = softBuf.AsSpan(0, canvasLen * hiddenSize);
            softSpan.Clear();

            // probs[c] = softmax(prev_logits[c]) over the full vocab (post-softcap logits,
            // sc_temp_inv = 1.0 so no rescale).
            for (int c = 0; c < canvasLen; c++)
                Softmax.Execute(
                    prev.AsSpan(c * vocab, vocab),
                    probsBuf.AsSpan(c * vocab, vocab));

            // Single vocab sweep: read each embedding row ONCE, accumulate into every
            // canvas soft-vector weighted by that token's probability. soft += prob * row.
            var rowSpan = rowBuf.AsSpan(0, hiddenSize);
            for (int v = 0; v < vocab; v++)
            {
                DequantEmbeddingRowRaw(v, rowSpan, hiddenSize);
                for (int c = 0; c < canvasLen; c++)
                {
                    float w = probsBuf[c * vocab + v];
                    if (w == 0f) continue;
                    TensorPrimitives.MultiplyAdd(
                        rowSpan, w, softSpan.Slice(c * hiddenSize, hiddenSize),
                        softSpan.Slice(c * hiddenSize, hiddenSize));
                }
            }

            // soft *= sqrt(n_embd); normed = rms_norm(soft) * self_cond_pre_norm.
            for (int c = 0; c < canvasLen; c++)
            {
                var softC = softSpan.Slice(c * hiddenSize, hiddenSize);
                if (embScale != 1.0f)
                    TensorPrimitives.Multiply(softC, embScale, softC);
                RmsNorm.Execute(
                    softC, sc.PreNorm, eps,
                    normedBuf.AsSpan(c * hiddenSize, hiddenSize));
            }

            fixed (float* normedP = normedBuf)
            fixed (float* gateP = gateBuf)
            fixed (float* upP = upBuf)
            fixed (float* sigP = sigBuf)
            {
                // g = gate·normed ; u = up·normed  (batched [canvasLen × ff]).
                Gemm(sc.GatePtr, sc.GateQt, normedP, gateP, sc.GateOut, sc.GateIn, canvasLen);
                Gemm(sc.UpPtr, sc.UpQt, normedP, upP, sc.UpOut, sc.UpIn, canvasLen);
                if (_currentAdapter is not null)
                {
                    ApplySelfConditioningLoraDelta("gate_proj", normedP, gateP, canvasLen, sc.GateIn, sc.GateOut);
                    ApplySelfConditioningLoraDelta("up_proj", normedP, upP, canvasLen, sc.UpIn, sc.UpOut);
                }

                // gelu_tanh(g) * u   (SAME GeGLU-tanh as the dense FFN).
                for (int c = 0; c < canvasLen; c++)
                    FusedOps.GeGLUTanh(
                        gateBuf.AsSpan(c * ff, ff),
                        upBuf.AsSpan(c * ff, ff),
                        geluBuf.AsSpan(c * ff, ff));

                // sc_sig = down·(gelu*u)   [canvasLen × hidden].
                fixed (float* geluP = geluBuf)
                {
                    Gemm(sc.DownPtr, sc.DownQt, geluP, sigP, sc.DownOut, sc.DownIn, canvasLen);
                    if (_currentAdapter is not null)
                        ApplySelfConditioningLoraDelta("down_proj", geluP, sigP, canvasLen, sc.DownIn, sc.DownOut);
                }

                // canvas += sc_sig (added to the scaled embeddings; caller rms_noscales after).
                for (int c = 0; c < canvasLen; c++)
                {
                    var dst = new Span<float>(hidden + (p + c) * hiddenSize, hiddenSize);
                    TensorPrimitives.Add(
                        dst, sigBuf.AsSpan(c * hiddenSize, hiddenSize), dst);
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(softBuf);
            ArrayPool<float>.Shared.Return(probsBuf);
            ArrayPool<float>.Shared.Return(rowBuf);
            ArrayPool<float>.Shared.Return(normedBuf);
            ArrayPool<float>.Shared.Return(gateBuf);
            ArrayPool<float>.Shared.Return(upBuf);
            ArrayPool<float>.Shared.Return(geluBuf);
            ArrayPool<float>.Shared.Return(sigBuf);
        }
    }

    /// <summary>
    /// Fused Q/K/V decode: dispatches all three projections in a single pool.Dispatch() call
    /// when they share the same quant family, saving 2 dispatch overheads per layer.
    /// Cross-family projections dispatch individually with self-quantizing GEMV.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void FusedQkvDecode(ref readonly TransformerLayerWeights lw,
        float* normOut, byte* preQuantNorm, float* q, float* k, float* v)
    {
        // preQuantNorm was quantized for lw.QQuantType's family.
        // FusedDecodeGemv3 handles cross-family by dispatching those projections
        // individually with self-quantizing GEMV (null preQuant).
        MatMul.FusedDecodeGemv3(
            (byte*)lw.QWeight, lw.QQuantType, q, lw.QOutputDim,
            (byte*)lw.KWeight, lw.KQuantType, k, lw.KOutputDim,
            (byte*)lw.VWeight, lw.VQuantType, v, lw.VOutputDim,
            normOut, preQuantNorm, lw.QInputDim,
            _threadPool!);
    }

    /// <summary>
    /// Fused Gate/Up decode: dispatches both projections in a single pool.Dispatch() call
    /// when they share the same quant family, saving 1 dispatch overhead per layer.
    /// Cross-family projections dispatch individually with self-quantizing GEMV.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void FusedGateUpDecode(ref readonly TransformerLayerWeights lw,
        float* normOut, byte* preQuantFfn, float* ffnGate, float* ffnUp)
    {
        // preQuantFfn was quantized for lw.GateQuantType's family.
        // FusedDecodeGemv2 handles cross-family by dispatching separately.
        MatMul.FusedDecodeGemv2(
            (byte*)lw.GateWeight, lw.GateQuantType, ffnGate, lw.GateOutputDim,
            (byte*)lw.UpWeight, lw.UpQuantType, ffnUp, lw.UpOutputDim,
            normOut, preQuantFfn, lw.GateInputDim,
            _threadPool!);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        // Free the TurboQuant decode-tile buffers of the pool workers (and this thread) deterministically (#1892).
        // A pool this model does not own may already be disposed (a broadcast dispatch on it would throw from Dispose): trim only this thread then.
        DotLLM.Cpu.Kernels.Attention.TrimTurboQuantTileBuffers(_ownsThreadPool ? _threadPool : null);
        _dflash?.Dispose();
        if (_ownsThreadPool)
            _threadPool?.Dispose();
        _state.Dispose();
        _mlaKvState?.Dispose();
        _mlaLatentKvState?.Dispose();
        if (_littleBitScratch is not null) foreach (var s0 in _littleBitScratch) s0.Dispose();
        DisposeDoraScales();
        _weights.Dispose(); // free R4-interleaved weight buffers and any owned bf16→F32 scratch
        // _mmapAnchor is not owned by us — caller disposes the GgufFile / SafetensorsFile.
    }
}
