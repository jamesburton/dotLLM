using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Models.Gguf;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Qwen3HybridDense (<c>qwen35</c>) model — Gated DeltaNet recurrence + dense SwiGLU FFN.
/// First observed in PrismML's Bonsai-27B (a PQ2_0 ternary model distilled from
/// Qwen/Qwen3.6-27B).
///
/// Each layer has:
///   - a token-mixing path: GDN (Gated DeltaNet) or full GQA attention, and
///   - a dense SwiGLU FFN (always present, every layer — no MoE routing at all).
/// Full-attention layers occur every <see cref="GatedDeltaNetConfig.FullAttnInterval"/> steps
/// (1-indexed), e.g. layers 4, 8, 12, … for interval=4.
///
/// Adapted from <see cref="Qwen3MoeHybridTransformerModel"/>: the GDN/full-attention
/// token-mixing paths, RoPE precompute, and embed/output projections lift verbatim (identical
/// tensor naming and forward semantics, confirmed against real Bonsai-27B GGUF tensor names).
/// The only structural difference is the FFN sublayer — dense gate/up/down instead of sparse
/// MoE routing — and the corresponding per-model quant dispatch gaining a <c>PQ2_0</c> arm
/// (Bonsai's ternary quant type; see <c>MatMul.PQ2S.cs</c>).
/// </summary>
public sealed unsafe partial class Qwen3HybridDenseTransformerModel : IModel, DotLLM.Core.Diagnostics.IResidualModifierHost, DotLLM.Core.Diagnostics.IHiddenStateTapHost
{
    /// <summary>Applies a runtime LoRA adapter (#2108).</summary>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    public bool SupportsMtpWithAdapter => true;

    /// <inheritdoc/>
    /// <remarks>Covered by <c>AdapterSpeculationIdentityTests</c> (draft model and prompt lookup, streaming and not, with rejections).</remarks>
    public bool SupportsSpeculativeVerifyWithAdapter => true;

    private readonly GgufFile? _gguf; // kept alive; null when built from prebuilt weights
    private readonly Qwen3HybridDenseLayerWeights[] _layers;
    private readonly float[] _outputNormWeight;

    private readonly nint _tokenEmbedWeight;
    private readonly QuantizationType _tokenEmbedQuantType;
    private readonly nint _outputWeight;
    private readonly QuantizationType _outputQuantType;
    private readonly int _outputOutputDim;  // vocab size
    private readonly int _outputInputDim;   // hidden size

    private readonly HybridLayerLayout _layout;
    private readonly GatedDeltaNetConfig _gdn;

    // KV-cache slot per layer index (-1 for GDN layers).
    private readonly int[] _kvSlotForLayer;
    private readonly int _attentionLayerCount;

    // GDN layer ordinal per layer index (-1 for attention layers).
    private readonly int[] _gdnLayerOrdinal;

    // Issue #1101: inverse frequencies + mscale only; cos/sin rows are computed per forward for the positions in flight, so
    // nothing here grows with the context window (YaRN takes it to ~1M; #1107 bars context-sized F32 tables).
    private readonly RoPERotation _rope;
    private readonly int _ropeDim;

    /// <summary>Test hook (issue #1101): the rotation the trunk and the MTP head use.</summary>
    internal RoPERotation RopeForTest => _rope;

    private readonly Qwen3HybridDenseForwardState _state;

    /// <summary>
    /// Optional in-place modifier of the residual stream after each layer (<c>HookPoint.PostLayer</c>), e.g. a ternary residual
    /// adapter (#1711). Null costs one branch per layer. Applied after every layer, GDN and full-attention alike, in every forward
    /// (decode, prefill, chunked prefill, batch, verify). Single-threaded per model instance.
    /// </summary>
    public DotLLM.Core.Diagnostics.IResidualModifier? ResidualModifier { get; set; }

    // ── Hidden-state taps (#1920) ─────────────────────────────────────────────
    private readonly DotLLM.Core.Diagnostics.HiddenStateTapRegistry _taps;
    private int _tapStep;       // forwards that ran with a tap attached
    private int _tapSeqId;      // sequence index reported in samples (ForwardBatch sets it per request)

    /// <inheritdoc/>
    public IDisposable RegisterTap(DotLLM.Core.Diagnostics.HiddenStateTapSubscription subscription, Action<DotLLM.Core.Diagnostics.HiddenStateSample> onSample)
    {
        ArgumentNullException.ThrowIfNull(onSample);
        return _taps.Register(subscription, onSample, null);
    }

    /// <inheritdoc/>
    public IDisposable RegisterAbortableTap(DotLLM.Core.Diagnostics.HiddenStateTapSubscription subscription,
                                            Func<DotLLM.Core.Diagnostics.HiddenStateSample, DotLLM.Core.Diagnostics.HookResult> onSample)
    {
        ArgumentNullException.ThrowIfNull(onSample);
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
        logits = ForwardOrAbort(tokenIds, positions, deviceId, kvCache, null, null, false, out abort);
        return logits is not null;
    }

    private unsafe bool DispatchTap(DotLLM.Core.Diagnostics.HiddenStateTapRegistry.Snapshot taps, DotLLM.Core.Diagnostics.HookPoint point,
                                    int layer, float* rows, int rowCount, int rowOffset, ReadOnlySpan<int> positions,
                                    out DotLLM.Core.Diagnostics.ForwardAbortInfo abort)
        => taps.Dispatch(point, layer, new ReadOnlySpan<float>(rows, rowCount * Config.HiddenSize), rowCount, rowOffset,
                         Config.HiddenSize, positions, _tapSeqId, _tapStep - 1, out abort);

    private unsafe void ApplyResidualModifier(DotLLM.Core.Diagnostics.IResidualModifier modifier, int layer, float* hidden, int seqLen)
    {
        if (modifier.AppliesTo(layer))
            modifier.ModifyResidual(new Span<float>(hidden, seqLen * Config.HiddenSize), layer, seqLen);
    }

    // PrismML Hadamard fold (prism.hadamard.*) — null for every checkpoint outside the Bonsai 2
    // family, and every rotation site below is a no-op when it is null.
    private readonly HadamardActivationRotator? _hadamard;
    private readonly GdnStateCache _gdnCache;

    private readonly ComputeThreadPool? _threadPool;
    private readonly bool _ownsThreadPool;

    // Multi-Token Prediction (MTP / "NextN") head — issue #253. Null for every GGUF without a
    // nextn.* tensor group, which is the overwhelming majority: every other field and code path
    // in this class is completely unaffected by MTP being absent.
    private MtpHeadWeights? _mtpHead; // set at load (embedded head) or by AttachMtpHead (separate mtp-*.gguf, #1185)

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _state.AllocatedBytes + _gdnCache.AllocatedBytes;

    /// <summary>
    /// The weights are memory-mapped and so absent from <see cref="ComputeMemoryBytes"/> (a 7 GiB Bonsai-2.5 looked like a 170 MiB model to the
    /// adaptive MTP gate, which therefore tried plain decode first: a one-shot <c>run</c> never used MTP, though forced MTP measured 1.7x on CPU,
    /// #2072). The mapped data section is what the gate's size prior is about.
    /// </summary>
    public long MtpGatePriorBytes => ComputeMemoryBytes + (_gguf?.DataSectionLength ?? 0L);

    /// <summary>Number of full-attention layers — the matching sparse KV-cache slot count.</summary>
    public int AttentionLayerCount => _attentionLayerCount;

    /// <inheritdoc/>
    public bool SupportsMtp => _mtpHead is not null || _dflash is not null;

    private Qwen3HybridDenseTransformerModel(
        ModelConfig config,
        GgufFile? gguf,
        Qwen3HybridDenseLayerWeights[] layers,
        float[] outputNormWeight,
        nint tokenEmbedWeight, QuantizationType tokenEmbedQuantType,
        nint outputWeight, QuantizationType outputQuantType, int outputOutputDim, int outputInputDim,
        int[] kvSlotForLayer, int attentionLayerCount,
        RoPERotation rope, int ropeDim,
        ComputeThreadPool? threadPool, bool ownsPool,
        MtpHeadWeights? mtpHead = null,
        int hadamardFirstLayer = 0, int hadamardFullLayerCount = 0)
    {
        Config = config;
        _gguf = gguf;
        _layers = layers;
        _taps = new DotLLM.Core.Diagnostics.HiddenStateTapRegistry(layers.Length);
        _outputNormWeight = outputNormWeight;
        _mtpHead = mtpHead;
        _tokenEmbedWeight = tokenEmbedWeight;
        _tokenEmbedQuantType = tokenEmbedQuantType;
        _outputWeight = outputWeight;
        _outputQuantType = outputQuantType;
        _outputOutputDim = outputOutputDim;
        _outputInputDim = outputInputDim;
        _layout = config.HybridLayout!;
        _gdn = config.GdnConfig!.Value;
        _kvSlotForLayer = kvSlotForLayer;
        _attentionLayerCount = attentionLayerCount;
        _rope = rope;
        _ropeDim = ropeDim;
        _threadPool = threadPool;
        _ownsThreadPool = ownsPool;

        _gdnLayerOrdinal = new int[config.NumLayers];
        int gdnOrdinal = 0;
        for (int i = 0; i < config.NumLayers; i++)
        {
            _gdnLayerOrdinal[i] = _layout.LayerKind[i] == HybridLayerKind.GatedDeltaNet
                ? gdnOrdinal++
                : -1;
        }

        _gdnCache = new GdnStateCache(_gdn, gdnOrdinal);

        _state = new Qwen3HybridDenseForwardState(
            hiddenSize: config.HiddenSize,
            vocabSize: config.VocabSize,
            qElems: config.NumAttentionHeads * config.HeadDim,
            kvElems: config.NumKvHeads * config.HeadDim,
            convDim: (2 * _gdn.NKHead + _gdn.NVHead) * _gdn.DState,
            dConv: _gdn.DConv,
            nVHead: _gdn.NVHead,
            nKHead: _gdn.NKHead,
            dState: _gdn.DState,
            intermediateSize: config.IntermediateSize,
            hasHadamardFold: config.HadamardFold is not null);

        if (config.HadamardFold is { } fold)
        {
            _hadamard = new HadamardActivationRotator(fold, _gdn);
            // Cheap insurance for the fixed-site rotation strategy: if a checkpoint ever folds a
            // different set of weights than the sites below cover, fail here rather than generate
            // fluent text in the wrong basis.
            //
            // A partial-offload tail (LoadTailFromGguf) is a sliced instance: its config.NumLayers
            // is the slice, local block i is GLOBAL block hadamardFirstLayer + i, and the
            // declaration still names every block of the full trunk. It therefore validates the
            // blocks it owns (plus the lm_head it runs) against the full declaration (#481) —
            // the GPU head does the same for its prefix, and both refuse any declared name that
            // no block of the whole model rotates.
            int fullLayerCount = hadamardFullLayerCount > 0 ? hadamardFullLayerCount : config.NumLayers;
            _hadamard.ValidateQwen35FoldSet(fullLayerCount, _gdn.FullAttnInterval,
                ownedFirstLayer: hadamardFirstLayer, ownedLayerCount: config.NumLayers, ownsLmHead: true);
        }
    }

    /// <summary>
    /// Loads a Qwen3HybridDense model from an opened GGUF file (single-threaded).
    /// The <paramref name="gguf"/> must remain alive for the lifetime of the returned model.
    /// </summary>
    /// <param name="gguf">An opened GGUF file.</param>
    /// <param name="config">Model configuration extracted from the file.</param>
    /// <returns>A loaded model.</returns>
    public static Qwen3HybridDenseTransformerModel LoadFromGguf(GgufFile gguf, ModelConfig config)
        => LoadFromGguf(gguf, config, ThreadingConfig.SingleThreaded);

    /// <summary>
    /// Loads a Qwen3HybridDense model from an opened GGUF file with threading configuration.
    /// When <paramref name="threading"/> is parallel, creates a <see cref="ComputeThreadPool"/>
    /// owned by this model (disposed with the model). The <paramref name="gguf"/> must remain
    /// alive for the lifetime of the returned model.
    /// </summary>
    /// <param name="gguf">An opened GGUF file.</param>
    /// <param name="config">Model configuration extracted from the file.</param>
    /// <param name="threading">Threading configuration: number of threads, NUMA / P-core pinning, dispatch policy.</param>
    /// <returns>A loaded model.</returns>
    public static Qwen3HybridDenseTransformerModel LoadFromGguf(GgufFile gguf, ModelConfig config, ThreadingConfig threading)
    {
        if (config.Architecture != Architecture.Qwen3HybridDense)
            throw new ArgumentException(
                $"Qwen3HybridDenseTransformerModel requires Architecture.Qwen3HybridDense, got {config.Architecture}.",
                nameof(config));
        if (config.HybridLayout is null)
            throw new ArgumentException("Qwen3HybridDense config must have HybridLayout populated.", nameof(config));
        if (config.GdnConfig is null)
            throw new ArgumentException("Qwen3HybridDense config must have GdnConfig populated.", nameof(config));

        var dataBase = new GgufDataBase(gguf);
        var tensors = gguf.TensorsByName;
        var layout = config.HybridLayout;
        Nvfp4Support.RejectUnappliedScales(tensors, consumedScales: null, "The Qwen3 hybrid-dense loader"); // #1038
        config.HadamardFold?.ValidateOutputHead(tensors.ContainsKey("output.weight")); // #1276

        var embDesc = tensors["token_embd.weight"];
        nint embPtr = dataBase.Of(embDesc);

        var outNormDesc = tensors["output_norm.weight"];
        float[] outputNormWeight = DequantizeF32(dataBase, outNormDesc, config.HiddenSize);

        nint outputPtr;
        QuantizationType outputQt;
        int outputM, outputK;
        if (tensors.TryGetValue("output.weight", out var outDesc))
        {
            outputPtr = dataBase.Of(outDesc);
            outputQt = outDesc.QuantizationType;
            outputK = outDesc.Shape[0];
            outputM = outDesc.Shape[1];
        }
        else
        {
            outputPtr = embPtr;
            outputQt = embDesc.QuantizationType;
            outputK = embDesc.Shape[0];
            outputM = embDesc.Shape[1];
        }

        int ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
        if ((ropeDim & 1) != 0)
            throw new InvalidDataException(
                $"Qwen3HybridDense rope_dim={ropeDim} must be even for pair-wise rotation.");
        if (ropeDim > config.HeadDim)
            throw new InvalidDataException(
                $"Qwen3HybridDense rope_dim={ropeDim} exceeds head_dim={config.HeadDim}.");

        var layers = new Qwen3HybridDenseLayerWeights[config.NumLayers];
        var kvSlotForLayer = new int[config.NumLayers];
        int attentionLayerCount = 0;
        for (int i = 0; i < config.NumLayers; i++)
        {
            layers[i] = LoadLayer(i, dataBase, tensors, config);
            kvSlotForLayer[i] = layout.LayerKind[i] == HybridLayerKind.Attention
                ? attentionLayerCount++
                : -1;
        }

        // Plain theta rotation, or YaRN's when --rope-scaling yarn is active (issue #1101).
        var rope = new RoPERotation(config.RoPEConfig, config.Architecture, ropeDim);

        ComputeThreadPool? pool = CreatePool(threading);

        // MTP (issue #253): load the trailing NextN head when the GGUF carries one. Zero behavior
        // change for every other checkpoint — LoadMtpHeadIfPresent returns null unless
        // config.NextnPredictLayers > 0 AND the nextn.* tensors are actually present.
        MtpHeadWeights? mtpHead = LoadMtpHeadIfPresent(dataBase, tensors, config);

        return new Qwen3HybridDenseTransformerModel(
            config, gguf, layers, outputNormWeight,
            embPtr, embDesc.QuantizationType,
            outputPtr, outputQt, outputM, outputK,
            kvSlotForLayer, attentionLayerCount,
            rope, ropeDim,
            pool, ownsPool: pool is not null,
            mtpHead);
    }

    private static ComputeThreadPool? CreatePool(ThreadingConfig threading)
    {
        if (!threading.IsParallel)
            return null;

        int effectiveThreads = threading.EffectiveThreadCount;
        if (threading.EnableNumaPinning || threading.EnablePCorePinning)
        {
            var topology = NumaTopology.Detect();
            if (threading.EnablePCorePinning && topology.IsHybrid)
                effectiveThreads = Math.Min(effectiveThreads, topology.PerformanceCoreIds.Count);
            return new ComputeThreadPool(effectiveThreads, topology, threading);
        }

        return new ComputeThreadPool(effectiveThreads, topology: null, threading);
    }

    /// <summary>
    /// Loads ONLY the CPU-resident tail <c>[startLayer, fullConfig.NumLayers)</c> of a
    /// Qwen3HybridDense model — the CPU half of a CPU/GPU partial-offload split (issue #291).
    /// Pairs with a GPU-side head instance
    /// (<c>DotLLM.Cuda.Architectures.CudaQwen3HybridDenseTransformerModel.LoadHeadFromGguf</c>)
    /// covering layers <c>[0, startLayer)</c>; the composition model D2H-transfers the GPU head's
    /// boundary hidden state and feeds it into this tail via <c>ForwardFromHiddenState</c>.
    /// </summary>
    /// <remarks>
    /// Reuses <see cref="LoadLayer"/> — the SAME per-layer tensor-name resolution the full
    /// CPU-only <see cref="LoadFromGguf(GgufFile, ModelConfig, ThreadingConfig)"/> path already
    /// gets right for this architecture's GDN-vs-full-attention naming split. Before this method
    /// existed, the generic (architecture-unaware) <c>DotLLM.Cuda.HybridTransformerModel</c>
    /// partial-offload splitter was the only CPU/GPU-split path, and it always called the
    /// Llama-style <c>TransformerWeights.LoadFromGguf</c> — which assumes every layer has a
    /// uniform <c>attn_output.weight</c>, throwing <c>KeyNotFoundException</c> the moment it hit a
    /// GDN layer (no attention output projection at all). This is issue #291's actual root cause:
    /// the splitter was never taught this architecture's per-layer-kind naming, not a subtly wrong
    /// boundary calculation.
    /// </remarks>
    /// <param name="gguf">Opened GGUF file (must remain alive for the model's lifetime).</param>
    /// <param name="fullConfig">
    /// The FULL model's configuration (<c>NumLayers</c> = the whole trunk, <c>HybridLayout</c>
    /// covering every layer). <see cref="LoadLayer"/> needs the untouched global layout to resolve
    /// <c>blk.{startLayer + i}</c>'s tensor names/kind correctly — this tail's OWN
    /// <see cref="Config"/> is a re-sliced view scoped to just <c>[startLayer, NumLayers)</c>.
    /// </param>
    /// <param name="startLayer">
    /// First GLOBAL layer index this tail owns (the GPU head owns <c>[0, startLayer)</c>). Must be
    /// in <c>(0, fullConfig.NumLayers)</c>.
    /// </param>
    /// <param name="threading">CPU threading configuration for this tail's layers.</param>
    internal static Qwen3HybridDenseTransformerModel LoadTailFromGguf(
        GgufFile gguf, ModelConfig fullConfig, int startLayer, ThreadingConfig threading)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(fullConfig);
        if (fullConfig.Architecture != Architecture.Qwen3HybridDense)
            throw new ArgumentException(
                $"Qwen3HybridDenseTransformerModel requires Architecture.Qwen3HybridDense, got {fullConfig.Architecture}.",
                nameof(fullConfig));
        if (fullConfig.HybridLayout is null)
            throw new ArgumentException("Qwen3HybridDense config must have HybridLayout populated.", nameof(fullConfig));
        if (fullConfig.GdnConfig is null)
            throw new ArgumentException("Qwen3HybridDense config must have GdnConfig populated.", nameof(fullConfig));
        if (startLayer <= 0 || startLayer >= fullConfig.NumLayers)
            throw new ArgumentOutOfRangeException(nameof(startLayer),
                $"startLayer must be between 1 and {fullConfig.NumLayers - 1} for a GPU/CPU split.");

        var dataBase = new GgufDataBase(gguf);
        var tensors = gguf.TensorsByName;
        int tailCount = fullConfig.NumLayers - startLayer;

        // Sliced layout/config: LOCAL layer index i (0..tailCount-1) here corresponds to GLOBAL
        // layer (startLayer + i). Weight loading below still passes the UNSLICED fullConfig plus
        // the GLOBAL index to LoadLayer (tensor-name/kind resolution needs the real blk.N index
        // against the full layout); this sliced config only drives the tail's own local
        // bookkeeping (KV slots, GDN ordinals, Config.NumLayers, RoPE/GDN-cache sizing).
        var tailLayout = new HybridLayerLayout
        {
            LayerKind = fullConfig.HybridLayout.LayerKind[startLayer..],
            HeadCountKv = fullConfig.HybridLayout.HeadCountKv[startLayer..],
            FeedForwardLength = fullConfig.HybridLayout.FeedForwardLength[startLayer..],
        };
        // MTP is not yet supported through the partial-offload split (out of scope for #291) —
        // force NextnPredictLayers=0 so this slice never tries (and fails) to resolve an MTP
        // block at the wrong raw index.
        var tailConfig = fullConfig with { NumLayers = tailCount, HybridLayout = tailLayout, NextnPredictLayers = 0 };
        fullConfig.HadamardFold?.ValidateOutputHead(tensors.ContainsKey("output.weight")); // #1276

        var embDesc = tensors["token_embd.weight"];
        nint embPtr = dataBase.Of(embDesc);

        var outNormDesc = tensors["output_norm.weight"];
        float[] outputNormWeight = DequantizeF32(dataBase, outNormDesc, fullConfig.HiddenSize);

        nint outputPtr;
        QuantizationType outputQt;
        int outputM, outputK;
        if (tensors.TryGetValue("output.weight", out var outDesc))
        {
            outputPtr = dataBase.Of(outDesc);
            outputQt = outDesc.QuantizationType;
            outputK = outDesc.Shape[0];
            outputM = outDesc.Shape[1];
        }
        else
        {
            outputPtr = embPtr;
            outputQt = embDesc.QuantizationType;
            outputK = embDesc.Shape[0];
            outputM = embDesc.Shape[1];
        }

        int ropeDim = fullConfig.RoPEConfig?.DimensionCount ?? fullConfig.HeadDim;
        if ((ropeDim & 1) != 0)
            throw new InvalidDataException(
                $"Qwen3HybridDense rope_dim={ropeDim} must be even for pair-wise rotation.");
        if (ropeDim > fullConfig.HeadDim)
            throw new InvalidDataException(
                $"Qwen3HybridDense rope_dim={ropeDim} exceeds head_dim={fullConfig.HeadDim}.");

        var layers = new Qwen3HybridDenseLayerWeights[tailCount];
        var kvSlotForLayer = new int[tailCount];
        int attentionLayerCount = 0;
        for (int i = 0; i < tailCount; i++)
        {
            // Global raw GGUF block index (startLayer + i) against the UNSLICED fullConfig —
            // LoadLayer indexes fullConfig.HybridLayout.LayerKind[layerIdx] directly, which only
            // lines up with the real blk.N tensor names when layerIdx is the global index.
            layers[i] = LoadLayer(startLayer + i, dataBase, tensors, fullConfig);
            kvSlotForLayer[i] = tailLayout.LayerKind[i] == HybridLayerKind.Attention
                ? attentionLayerCount++
                : -1;
        }

        // Plain theta rotation, or YaRN's when --rope-scaling yarn is active (issue #1101).
        var rope = new RoPERotation(fullConfig.RoPEConfig, fullConfig.Architecture, ropeDim);

        ComputeThreadPool? pool = CreatePool(threading);

        return new Qwen3HybridDenseTransformerModel(
            tailConfig, gguf, layers, outputNormWeight,
            embPtr, embDesc.QuantizationType,
            outputPtr, outputQt, outputM, outputK,
            kvSlotForLayer, attentionLayerCount,
            rope, ropeDim,
            pool, ownsPool: pool is not null,
            mtpHead: null,
            hadamardFirstLayer: startLayer, hadamardFullLayerCount: fullConfig.NumLayers);
    }

    /// <summary>
    /// Runs this model's layer loop + final norm + lm_head starting from a CALLER-SUPPLIED
    /// initial hidden state instead of an embedding lookup — the CPU-tail half of a CPU/GPU
    /// partial-offload split (issue #291): <paramref name="initialHidden"/> is the GPU head's
    /// boundary hidden state (D2H-transferred by the composition model), continuing exactly where
    /// the GPU's layer prefix left off.
    /// </summary>
    /// <remarks>
    /// SYNC WARNING: mirrors <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IGdnState?, IMtpState?)"/>
    /// byte-for-byte except for the embedding step (no <c>EmbedTokens</c> call — the caller
    /// supplies the starting hidden state directly) and the omitted MTP-capture hook (MTP is not
    /// yet supported through the partial-offload split). Any future fix to the layer loop /
    /// GDN-vs-attention dispatch / final norm / lm-head in that method must be mirrored here.
    /// </remarks>
    /// <param name="initialHidden">
    /// Row-major <c>[seqLen, hiddenSize]</c> F32 hidden state to resume from, in place of
    /// embedding <paramref name="positions"/>.Length tokens. <c>seqLen</c> is inferred from
    /// <c>initialHidden.Length / Config.HiddenSize</c> and must exactly match
    /// <paramref name="positions"/>.Length.
    /// </param>
    /// <param name="positions">Position indices for each row of <paramref name="initialHidden"/>.</param>
    /// <param name="deviceId">Target device for the returned logits tensor (CPU: -1).</param>
    /// <param name="kvCache">Optional KV-cache for this tail's attention layers. Null runs uncached.</param>
    /// <param name="gdnState">
    /// Optional caller-supplied GDN state container. Null falls back to this model's own
    /// model-owned default state (see <see cref="ResetSequenceState"/>).
    /// </param>
    internal ITensor ForwardFromHiddenState(ReadOnlySpan<float> initialHidden, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, IGdnState? gdnState)
        => ForwardFromHiddenState(initialHidden, positions, deviceId, kvCache, gdnState, adapter: null);

    /// <summary>
    /// <see cref="ForwardFromHiddenState(ReadOnlySpan{float}, ReadOnlySpan{int}, int, IKvCache?, IGdnState?)"/> with a LoRA adapter whose layer indices are
    /// SLICE-LOCAL (a <see cref="DotLLM.Core.Lora.LayerWindowLoraAdapter"/> over this tail's layers, #2143). The caller (the split host) must have admitted it through
    /// <see cref="ValidateTailAdapter"/>, before any device ran; it is not re-validated here.
    /// </summary>
    internal ITensor ForwardFromHiddenState(ReadOnlySpan<float> initialHidden, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, IGdnState? gdnState, ILoraAdapter? adapter)
    {
        if (adapter is null) return ForwardFromHiddenStateCore(initialHidden, positions, deviceId, kvCache, gdnState);
        // No ValidateLoraAdapter here, like the CUDA head: the split host's admission is cached per adapter (LoraLayerWindows), while this model's single-slot
        // memo would re-walk the window (and allocate its entry list) on every step of interleaved requests with different adapters (#2152 delta review).
        // DoRA at the LM head (#2333): the split host (CUDA head | this CPU tail) supplies the per-vocab-row g; a magnitude with no supplier would run as plain LoRA, so it is refused instead.
        if (adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite) is { HasMagnitude: true })
            _headDoraG = HeadDoraGProvider?.Invoke(adapter)
                ?? throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}': DoRA at the lm_head site needs the split host's g (no supplier is attached to this tail).");
        _lora = adapter;
        try { return ForwardFromHiddenStateCore(initialHidden, positions, deviceId, kvCache, gdnState); }
        finally { _lora = null; _headDoraG = 0; }
    }

    /// <summary>Validates a slice-local adapter against this tail's layers (before any compute).</summary>
    internal void ValidateTailAdapter(ILoraAdapter adapter) => ValidateLoraAdapter(adapter, tailHeadDora: true);

    private ITensor ForwardFromHiddenStateCore(ReadOnlySpan<float> initialHidden, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, IGdnState? gdnState)
    {
        int hiddenSize = Config.HiddenSize;
        int seqLen = positions.Length;
        if (seqLen == 0)
            throw new ArgumentException("positions must be non-empty.", nameof(positions));
        if (initialHidden.Length != seqLen * hiddenSize)
            throw new ArgumentException(
                $"initialHidden.Length ({initialHidden.Length}) must equal positions.Length * Config.HiddenSize " +
                $"({seqLen} * {hiddenSize} = {seqLen * hiddenSize}).", nameof(initialHidden));

        GdnStateCache gdnCache;
        if (gdnState is null)
        {
            gdnCache = _gdnCache;
        }
        else if (gdnState is GdnStateCache typed)
        {
            if (typed.NumGdnLayers != _gdnCache.NumGdnLayers)
                throw new ArgumentException(
                    $"GdnState NumGdnLayers ({typed.NumGdnLayers}) does not match model GDN-layer count ({_gdnCache.NumGdnLayers}).",
                    nameof(gdnState));
            gdnCache = typed;
        }
        else
        {
            throw new ArgumentException(
                $"Qwen3HybridDenseTransformerModel requires a CPU GdnStateCache; got {gdnState.GetType().Name}.",
                nameof(gdnState));
        }

        // Mirrors Forward: a read-only verify's accepted rows land before anything reads the model-owned state (#1194).
        CommitPendingRows();

        int vocabSize = Config.VocabSize;
        int intermediateSize = Config.IntermediateSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        float eps = Config.NormEpsilon;
        int maxSeq = Config.MaxSequenceLength;

        for (int i = 0; i < positions.Length; i++)
        {
            if ((uint)positions[i] >= (uint)maxSeq)
                throw new ArgumentOutOfRangeException(nameof(positions),
                    $"Position {positions[i]} at index {i} exceeds max sequence length {maxSeq}.");
        }

        _state.EnsureCapacity(seqLen);
        _threadPool?.SetDispatchMode(seqLen == 1 ? DispatchMode.SpinWait : DispatchMode.EventBased);

        float* hidden = (float*)_state.HiddenState;
        float* residual = (float*)_state.Residual;
        float* normOut = (float*)_state.NormOutput;
        float* qAttn = (float*)_state.QScratch;
        float* kAttn = (float*)_state.KScratch;
        float* vAttn = (float*)_state.VScratch;
        float* attnOut = (float*)_state.AttnOutput;

        initialHidden.CopyTo(new Span<float>(hidden, seqLen * hiddenSize));
        _ropeMode = RopeMode.Plain;   // the partial-offload tail never carries image rows or a rope delta (#2073): do not reuse the last trunk forward's mode

        var kinds = _layout.LayerKind;
        // The tail's layer indices are LOCAL (the config is a re-sliced view), so a global-index modifier cannot be applied here.
        if (ResidualModifier is not null)
            throw new NotSupportedException(
                "A residual modifier (ternary adapter) is not supported on the CPU tail of a GPU/CPU partial-offload split: " +
                "its layer indices are slice-local. Run the whole model on one device.");
        for (int layer = 0; layer < _layers.Length; layer++)
        {
            var lw = _layers[layer];
            // ── Token-mixing sub-layer ─────────────────────────────────────────
            new Span<float>(hidden, seqLen * hiddenSize)
                .CopyTo(new Span<float>(residual, seqLen * hiddenSize));
            for (int t = 0; t < seqLen; t++)
            {
                RmsNorm.Execute(
                    new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                    lw.AttnNormWeight, eps,
                    new Span<float>(normOut + t * hiddenSize, hiddenSize));
            }

            if (kinds[layer] == HybridLayerKind.GatedDeltaNet)
                ForwardGdnBody(lw.Gdn!, layer, seqLen, hiddenSize, normOut, eps, gdnCache);
            else
                ForwardFullAttnBody(lw.FullAttn!, layer, seqLen, positions,
                    normOut, qAttn, kAttn, vAttn, attnOut,
                    numHeads, numKvHeads, headDim, kvCache);
            // First residual add: hidden = residual + normOut (token-mixing output).
            for (int t = 0; t < seqLen; t++)
            {
                Add.Execute(
                    new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                    new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                    new Span<float>(hidden + t * hiddenSize, hiddenSize));
            }
            // ── Dense SwiGLU FFN sub-layer ──────────────────────────────────────
            new Span<float>(hidden, seqLen * hiddenSize)
                .CopyTo(new Span<float>(residual, seqLen * hiddenSize));
            for (int t = 0; t < seqLen; t++)
            {
                RmsNorm.Execute(
                    new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                    lw.PostAttnNormWeight, eps,
                    new Span<float>(normOut + t * hiddenSize, hiddenSize));
            }

            ForwardDenseFfnBody(lw, layer, seqLen, hiddenSize, intermediateSize, normOut);

            // Second residual add.
            for (int t = 0; t < seqLen; t++)
            {
                Add.Execute(
                    new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                    new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                    new Span<float>(hidden + t * hiddenSize, hiddenSize));
            }
        }

        // Final output norm + logit projection.
        for (int t = 0; t < seqLen; t++)
        {
            RmsNorm.Execute(
                new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                _outputNormWeight, eps,
                new Span<float>(hidden + t * hiddenSize, hiddenSize));
        }

        // output.weight is folded too — the final-norm output needs rotating before the lm_head.
        float* headIn = hidden;
        if (_hadamard is { } headRot)
        {
            headIn = (float*)_state.HadamardScratch;
            headRot.RotateForward(hidden, headIn, seqLen, _outputInputDim);
        }

        // The head writes straight into the caller-owned result: no model-state logits buffer, no rows*V*4 copy (#1485).
        var result = UnmanagedTensor.Allocate(new TensorShape(seqLen, vocabSize), DType.Float32, deviceId);
        Gemm(_outputWeight, _outputQuantType, headIn, (float*)result.DataPointer,
             _outputOutputDim, _outputInputDim, seqLen);
        // LM-head LoRA (#2334): the split host's tail owns the head; a window adapter without the head site returns null here.
        if (_lora is not null)
            ModelSiteLora.ApplyHead(_lora, hidden, (float*)result.DataPointer, seqLen, hiddenSize, vocabSize, _threadPool, _headDoraG);

        return result;
    }

    /// <summary>
    /// Builds a Qwen3HybridDense model from caller-owned, pre-dequantised weight pointers —
    /// used by parity tests that construct synthetic weight banks in unmanaged memory directly,
    /// bypassing the GGUF loader. Caller retains ownership of every <see cref="nint"/> pointer
    /// (token embed, output, plus every projection inside <paramref name="layers"/>).
    /// </summary>
    /// <remarks>
    /// Unlike <see cref="LoadFromGguf(GgufFile, ModelConfig)"/> there is no <see cref="GgufFile"/>
    /// to keep alive — the model holds <c>null</c> for the gguf reference. Disposing frees only
    /// the forward scratch and the GDN state cache; weight memory belongs to the caller.
    /// </remarks>
    internal static Qwen3HybridDenseTransformerModel BuildFromPrebuiltWeights(
        ModelConfig config,
        Qwen3HybridDenseLayerWeights[] layers,
        float[] outputNormWeight,
        nint tokenEmbedWeight, QuantizationType tokenEmbedQuantType,
        nint outputWeight, QuantizationType outputQuantType, int outputOutputDim, int outputInputDim)
    {
        if (config.Architecture != Architecture.Qwen3HybridDense)
            throw new ArgumentException(
                $"Qwen3HybridDenseTransformerModel requires Architecture.Qwen3HybridDense, got {config.Architecture}.",
                nameof(config));
        if (config.HybridLayout is null)
            throw new ArgumentException("Qwen3HybridDense config must have HybridLayout populated.", nameof(config));
        if (config.GdnConfig is null)
            throw new ArgumentException("Qwen3HybridDense config must have GdnConfig populated.", nameof(config));
        if (layers.Length != config.NumLayers)
            throw new ArgumentException(
                $"layers length {layers.Length} != config.NumLayers {config.NumLayers}.", nameof(layers));

        var layout = config.HybridLayout!;

        var kvSlotForLayer = new int[config.NumLayers];
        int attentionLayerCount = 0;
        for (int i = 0; i < config.NumLayers; i++)
        {
            kvSlotForLayer[i] = layout.LayerKind[i] == HybridLayerKind.Attention
                ? attentionLayerCount++
                : -1;
        }

        int ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
        if ((ropeDim & 1) != 0)
            throw new ArgumentException(
                $"rope_dim={ropeDim} must be even for pair-wise rotation.", nameof(config));
        if (ropeDim > config.HeadDim)
            throw new ArgumentException(
                $"rope_dim={ropeDim} exceeds head_dim={config.HeadDim}.", nameof(config));

        var rope = new RoPERotation(config.RoPEConfig, config.Architecture, ropeDim);

        return new Qwen3HybridDenseTransformerModel(
            config, gguf: null, layers, outputNormWeight,
            tokenEmbedWeight, tokenEmbedQuantType,
            outputWeight, outputQuantType, outputOutputDim, outputInputDim,
            kvSlotForLayer, attentionLayerCount,
            rope, ropeDim,
            threadPool: null, ownsPool: false);
    }

    private static Qwen3HybridDenseLayerWeights LoadLayer(
        int layerIdx,
        GgufDataBase dataBase,
        IReadOnlyDictionary<string, GgufTensorDescriptor> tensors,
        ModelConfig config)
    {
        string prefix = $"blk.{layerIdx}";
        int hiddenSize = config.HiddenSize;
        var layout = config.HybridLayout!;

        var attnNormDesc = tensors[$"{prefix}.attn_norm.weight"];
        float[] attnNormWeight = DequantizeF32(dataBase, attnNormDesc, hiddenSize);

        // Same LLM_TENSOR_ATTN_POST_NORM → "blk.%d.post_attention_norm" convention as
        // qwen35moe (confirmed against real Bonsai-27B GGUF tensor names this session) — NOT
        // the standard "ffn_norm" name used by Qwen2/Qwen3 dense MoE.
        var postAttnNormDesc = tensors[$"{prefix}.post_attention_norm.weight"];
        float[] postAttnNormWeight = DequantizeF32(dataBase, postAttnNormDesc, hiddenSize);

        var tokenMixing = layout.LayerKind[layerIdx] switch
        {
            HybridLayerKind.GatedDeltaNet =>
                (gdn: LoadGdnLayer(prefix, dataBase, tensors, config), attn: (Qwen3FullAttnWeights?)null),
            HybridLayerKind.Attention =>
                (gdn: (GdnTokenMixingWeights?)null, attn: LoadFullAttnLayer(prefix, dataBase, tensors, config, layout.HeadCountKv[layerIdx])),
            _ => throw new InvalidOperationException(
                $"Unexpected HybridLayerKind {layout.LayerKind[layerIdx]} at layer {layerIdx} in Qwen3HybridDense."),
        };

        // Dense SwiGLU FFN — standard ffn_gate/up/down naming, confirmed against the real
        // Ternary-Bonsai-27B-Q2_0.gguf (no "_exps" suffix, no expert_count metadata at all).
        var gateDesc = tensors[$"{prefix}.ffn_gate.weight"];
        var upDesc = tensors[$"{prefix}.ffn_up.weight"];
        var downDesc = tensors[$"{prefix}.ffn_down.weight"];

        return new Qwen3HybridDenseLayerWeights
        {
            AttnNormWeight = attnNormWeight,
            PostAttnNormWeight = postAttnNormWeight,
            Gdn = tokenMixing.gdn,
            FullAttn = tokenMixing.attn,

            GateWeight = dataBase.Of(gateDesc),
            GateQuantType = gateDesc.QuantizationType,
            GateInputDim = gateDesc.Shape[0],
            GateOutputDim = gateDesc.Shape[1],

            UpWeight = dataBase.Of(upDesc),
            UpQuantType = upDesc.QuantizationType,
            UpInputDim = upDesc.Shape[0],
            UpOutputDim = upDesc.Shape[1],

            DownWeight = dataBase.Of(downDesc),
            DownQuantType = downDesc.QuantizationType,
            DownInputDim = downDesc.Shape[0],
            DownOutputDim = downDesc.Shape[1],
        };
    }

    private static GdnTokenMixingWeights LoadGdnLayer(
        string prefix,
        GgufDataBase dataBase,
        IReadOnlyDictionary<string, GgufTensorDescriptor> tensors,
        ModelConfig config)
    {
        var gdn = config.GdnConfig!.Value;

        var qkvDesc = tensors[$"{prefix}.attn_qkv.weight"];
        var gateDesc = tensors[$"{prefix}.attn_gate.weight"];
        var aDesc = tensors[$"{prefix}.ssm_a"];
        var alphaDesc = tensors[$"{prefix}.ssm_alpha.weight"];
        var betaDesc = tensors[$"{prefix}.ssm_beta.weight"];
        var conv1dWDesc = tensors[$"{prefix}.ssm_conv1d.weight"];
        var dtBDesc = tensors[$"{prefix}.ssm_dt.bias"];
        var normDesc = tensors[$"{prefix}.ssm_norm.weight"];
        var outDesc = tensors[$"{prefix}.ssm_out.weight"];

        int convDim = (2 * gdn.NKHead + gdn.NVHead) * gdn.DState;
        float[] conv1dWeight = DequantizeF32(dataBase, conv1dWDesc, gdn.DConv * convDim);
        float[] conv1dBias = new float[convDim]; // GDN has no conv bias — zeros satisfy Conv1dCausal precondition
        float[] a = DequantizeF32(dataBase, aDesc, gdn.NVHead);
        float[] dtBias = DequantizeF32(dataBase, dtBDesc, gdn.NVHead);
        float[] ssmNormWeight = DequantizeF32(dataBase, normDesc, gdn.DState);

        return new GdnTokenMixingWeights
        {
            QkvWeight = dataBase.Of(qkvDesc),
            QkvQuantType = qkvDesc.QuantizationType,
            QkvInputDim = qkvDesc.Shape[0],
            QkvOutputDim = qkvDesc.Shape[1],

            GateWeight = dataBase.Of(gateDesc),
            GateQuantType = gateDesc.QuantizationType,
            GateInputDim = gateDesc.Shape[0],
            GateOutputDim = gateDesc.Shape[1],

            A = a,

            AlphaWeight = dataBase.Of(alphaDesc),
            AlphaQuantType = alphaDesc.QuantizationType,
            AlphaInputDim = alphaDesc.Shape[0],
            AlphaOutputDim = alphaDesc.Shape[1],

            BetaWeight = dataBase.Of(betaDesc),
            BetaQuantType = betaDesc.QuantizationType,
            BetaInputDim = betaDesc.Shape[0],
            BetaOutputDim = betaDesc.Shape[1],

            Conv1dWeight = conv1dWeight,
            Conv1dBias = conv1dBias,
            DtBias = dtBias,
            SsmNormWeight = ssmNormWeight,

            OutWeight = dataBase.Of(outDesc),
            OutQuantType = outDesc.QuantizationType,
            OutInputDim = outDesc.Shape[0],
            OutOutputDim = outDesc.Shape[1],
        };
    }

    private static Qwen3FullAttnWeights LoadFullAttnLayer(
        string prefix,
        GgufDataBase dataBase,
        IReadOnlyDictionary<string, GgufTensorDescriptor> tensors,
        ModelConfig config,
        int numKvHeads)
    {
        var q = tensors[$"{prefix}.attn_q.weight"];
        var k = tensors[$"{prefix}.attn_k.weight"];
        var v = tensors[$"{prefix}.attn_v.weight"];
        var o = tensors[$"{prefix}.attn_output.weight"];

        // qwen35 full-attn: attn_q.weight has output dim 2 * nQ * headDim (Q + Gate fused per
        // head) — same convention as qwen35moe, confirmed against real Bonsai-27B GGUF tensor
        // shapes this session. Verify shape so we don't silently regress if the naming shifts.
        int expectedQGateOut = 2 * config.NumAttentionHeads * config.HeadDim;
        if (q.Shape[1] != expectedQGateOut)
        {
            throw new InvalidDataException(
                $"{prefix}.attn_q.weight has output dim {q.Shape[1]} but qwen35 expects " +
                $"{expectedQGateOut} = 2 * {config.NumAttentionHeads} * {config.HeadDim} (Q+Gate fused).");
        }

        // QK-norm tensors are required by llama.cpp's qwen35(moe) loader (no TENSOR_NOT_REQUIRED flag).
        float[] qNorm = DequantizeF32(dataBase, tensors[$"{prefix}.attn_q_norm.weight"], config.HeadDim);
        float[] kNorm = DequantizeF32(dataBase, tensors[$"{prefix}.attn_k_norm.weight"], config.HeadDim);

        return new Qwen3FullAttnWeights
        {
            QWeight = dataBase.Of(q),
            QQuantType = q.QuantizationType,
            QInputDim = q.Shape[0],
            QOutputDim = q.Shape[1],

            KWeight = dataBase.Of(k),
            KQuantType = k.QuantizationType,
            KInputDim = k.Shape[0],
            KOutputDim = k.Shape[1],

            VWeight = dataBase.Of(v),
            VQuantType = v.QuantizationType,
            VInputDim = v.Shape[0],
            VOutputDim = v.Shape[1],

            OWeight = dataBase.Of(o),
            OQuantType = o.QuantizationType,
            OInputDim = o.Shape[0],
            OOutputDim = o.Shape[1],

            NumKvHeads = numKvHeads,
            QNormWeight = qNorm,
            KNormWeight = kNorm,
        };
    }

    /// <summary>
    /// Loads the trailing Multi-Token Prediction (MTP / "NextN") head when the GGUF has one
    /// (issue #253), or returns <see langword="null"/> for a checkpoint without MTP — the
    /// overwhelming majority of GGUFs, completely unaffected by this method.
    /// </summary>
    /// <remarks>
    /// Tensor naming and layout confirmed against llama.cpp PR ggml-org/llama.cpp#22673
    /// (<c>src/models/qwen35.cpp</c>'s <c>load_block_mtp</c>): the MTP block sits at raw GGUF
    /// block index <c>config.NumLayers</c> (trunk layers occupy <c>[0, NumLayers)</c>, since
    /// <c>GgufModelConfigExtractor</c> already subtracted <c>nextn_predict_layers</c>
    /// back out of the raw <c>block_count</c> — see <see cref="ModelConfig.NextnPredictLayers"/>).
    /// It is structurally a full-attention decoder layer (same tensors <see cref="LoadLayer"/>
    /// would load for an <see cref="HybridLayerKind.Attention"/> block), plus four "nextn.*"
    /// tensors. Only <c>nextn_predict_layers == 1</c> is supported, matching llama.cpp's own
    /// <c>GGML_ASSERT(hparams.nextn_predict_layers == 1)</c> for the QWEN35 family today.
    /// </remarks>
    private static MtpHeadWeights? LoadMtpHeadIfPresent(
        GgufDataBase dataBase,
        IReadOnlyDictionary<string, GgufTensorDescriptor> tensors,
        ModelConfig config)
    {
        if (config.NextnPredictLayers <= 0)
            return null;

        if (config.NextnPredictLayers != 1)
            throw new NotSupportedException(
                $"Qwen3HybridDense MTP only supports a single trailing MTP block " +
                $"(nextn_predict_layers=1); got {config.NextnPredictLayers}. Matches llama.cpp's own " +
                "current QWEN35 MTP assertion (issue #253 scope: Qwen3.6, not a future multi-head variant).");

        int mtpBlk = config.NumLayers; // trunk occupies [0, NumLayers); MTP is appended right after
        string prefix = $"blk.{mtpBlk}";

        // The hparam can be set without the tensors actually being present (e.g. a trunk-only
        // GGUF someone hand-edited the metadata on) — treat that as "no MTP head", not an error,
        // to keep the zero-behavior-change guarantee unconditional.
        if (!tensors.ContainsKey($"{prefix}.nextn.eh_proj.weight"))
            return null;

        int hiddenSize = config.HiddenSize;

        // The MTP block's own attn+ffn tensors use the exact same naming/shapes as any other
        // full-attention Qwen3HybridDense layer — reuse the trunk loaders directly.
        var attn = LoadFullAttnLayer(prefix, dataBase, tensors, config, config.NumKvHeads);
        var attnNorm = DequantizeF32(dataBase, tensors[$"{prefix}.attn_norm.weight"], hiddenSize);
        var postAttnNorm = DequantizeF32(dataBase, tensors[$"{prefix}.post_attention_norm.weight"], hiddenSize);

        var gateDesc = tensors[$"{prefix}.ffn_gate.weight"];
        var upDesc = tensors[$"{prefix}.ffn_up.weight"];
        var downDesc = tensors[$"{prefix}.ffn_down.weight"];

        var layer = new Qwen3HybridDenseLayerWeights
        {
            AttnNormWeight = attnNorm,
            PostAttnNormWeight = postAttnNorm,
            FullAttn = attn,
            Gdn = null,

            GateWeight = dataBase.Of(gateDesc),
            GateQuantType = gateDesc.QuantizationType,
            GateInputDim = gateDesc.Shape[0],
            GateOutputDim = gateDesc.Shape[1],

            UpWeight = dataBase.Of(upDesc),
            UpQuantType = upDesc.QuantizationType,
            UpInputDim = upDesc.Shape[0],
            UpOutputDim = upDesc.Shape[1],

            DownWeight = dataBase.Of(downDesc),
            DownQuantType = downDesc.QuantizationType,
            DownInputDim = downDesc.Shape[0],
            DownOutputDim = downDesc.Shape[1],
        };

        var ehProjDesc = tensors[$"{prefix}.nextn.eh_proj.weight"];
        float[] enorm = DequantizeF32(dataBase, tensors[$"{prefix}.nextn.enorm.weight"], hiddenSize);
        float[] hnorm = DequantizeF32(dataBase, tensors[$"{prefix}.nextn.hnorm.weight"], hiddenSize);

        nint? embedTokensPtr = null;
        QuantizationType embedTokensQt = default;
        if (tensors.TryGetValue($"{prefix}.nextn.embed_tokens.weight", out var embedDesc))
        {
            embedTokensPtr = dataBase.Of(embedDesc);
            embedTokensQt = embedDesc.QuantizationType;
        }

        nint? sharedHeadPtr = null;
        QuantizationType sharedHeadQt = default;
        if (tensors.TryGetValue($"{prefix}.nextn.shared_head_head.weight", out var sharedHeadDesc))
        {
            sharedHeadPtr = dataBase.Of(sharedHeadDesc);
            sharedHeadQt = sharedHeadDesc.QuantizationType;
        }

        float[]? sharedHeadNorm = tensors.TryGetValue($"{prefix}.nextn.shared_head_norm.weight", out var shnDesc)
            ? DequantizeF32(dataBase, shnDesc, hiddenSize)
            : null;

        return new MtpHeadWeights
        {
            Layer = layer,

            EhProjWeight = dataBase.Of(ehProjDesc),
            EhProjQuantType = ehProjDesc.QuantizationType,
            EhProjInputDim = ehProjDesc.Shape[0],
            EhProjOutputDim = ehProjDesc.Shape[1],

            EnormWeight = enorm,
            HnormWeight = hnorm,

            EmbedTokensWeight = embedTokensPtr,
            EmbedTokensQuantType = embedTokensQt,

            SharedHeadHeadWeight = sharedHeadPtr,
            SharedHeadHeadQuantType = sharedHeadQt,

            SharedHeadNormWeight = sharedHeadNorm,
        };
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => Forward(tokenIds, positions, deviceId, kvCache: null, gdnState: null);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache)
        => Forward(tokenIds, positions, deviceId, kvCache, gdnState: null);

    /// <summary>
    /// LoRA-aware forward (#2097): <paramref name="adapter"/> is applied as runtime LoRA after the base GEMM of every adapted projection
    /// (see <c>Qwen3HybridDenseTransformerModel.Lora.cs</c>); null runs the base model.
    /// </summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardLora(tokenIds, positions, deviceId, kvCache, adapter, null, false);

    /// <inheritdoc/>
    /// <remarks>
    /// MTP (issue #253): when <paramref name="mtpState"/> is a <see cref="CpuMtpState"/>, this
    /// call additionally captures the pre-final-norm hidden state for every position in
    /// <paramref name="tokenIds"/> into it — see the capture point inside the core
    /// <c>Forward(..., IGdnState?, IMtpState?)</c> overload. The returned logits are byte-identical
    /// to calling without <paramref name="mtpState"/>.
    /// </remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
        => ForwardLora(tokenIds, positions, deviceId, kvCache, adapter, mtpState, false);

    /// <summary>
    /// Runs a forward pass with optional KV-cache (for the GQA layers) and optional
    /// per-sequence GDN recurrent state (for the GDN layers). When
    /// <paramref name="gdnState"/> is <see langword="null"/>, falls back to the
    /// model-owned default cache — single-sequence dispatch only. A call with neither
    /// <paramref name="kvCache"/> nor <paramref name="gdnState"/> whose first position is 0
    /// starts a new sequence and re-zeroes that default state first (#1786); every other
    /// call continues it. Multi-seq batched dispatch must supply a fresh
    /// per-seq <see cref="GdnStateCache"/> for each request, otherwise state leaks
    /// across sequences.
    /// </summary>
    /// <param name="tokenIds">Input token IDs.</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for the returned tensor.</param>
    /// <param name="kvCache">Optional per-seq KV-cache for the GQA layers.</param>
    /// <param name="gdnState">
    /// Optional per-seq GDN recurrent state container. Must be a
    /// <see cref="GdnStateCache"/> sized for this model's GDN-layer count.
    /// </param>
    /// <param name="mtpState">
    /// Optional MTP state (issue #253). When a <see cref="CpuMtpState"/>, this call additionally
    /// captures the pre-final-norm hidden state for every position into it as a side effect — see
    /// the capture point right before the final RMSNorm below. Ignored (and safe to pass null) for
    /// callers that don't use MTP self-speculative decoding.
    /// </param>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, IGdnState? gdnState, IMtpState? mtpState = null)
        => Forward(tokenIds, positions, deviceId, kvCache, gdnState, mtpState, lastTokenLogitsOnly: false);

    /// <summary>
    /// Hint-aware forward (#1485): with <paramref name="lastTokenLogitsOnly"/> and more than one token the LM head runs over the last
    /// row only and the result is <c>[1, vocab]</c>; every position still runs through the trunk and MTP capture still sees every row.
    /// </summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, bool lastTokenLogitsOnly)
        => Forward(tokenIds, positions, deviceId, kvCache, gdnState: null, mtpState: null, lastTokenLogitsOnly);

    /// <summary>Hint-aware forward with an MTP state (#1485); see the overload above. The adapter is applied as runtime LoRA (#2097).</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState,
                           bool lastTokenLogitsOnly)
        => ForwardLora(tokenIds, positions, deviceId, kvCache, adapter, mtpState, lastTokenLogitsOnly);

    /// <summary>The trunk implementation behind every public <c>Forward</c> overload on this class.</summary>
    /// <exception cref="DotLLM.Core.Diagnostics.ForwardAbortedException">An abortable hidden-state tap aborted the pass (KV and recurrent state already restored).</exception>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, IGdnState? gdnState, IMtpState? mtpState,
                           bool lastTokenLogitsOnly)
        => ForwardOrAbort(tokenIds, positions, deviceId, kvCache, gdnState, mtpState, lastTokenLogitsOnly, out var abort)
           ?? throw new DotLLM.Core.Diagnostics.ForwardAbortedException(abort);

    /// <summary>Runs the trunk; null (with <paramref name="abort"/>) when an abortable tap aborted. One null check when no tap is attached.</summary>
    private ITensor? ForwardOrAbort(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                                    int deviceId, IKvCache? kvCache, IGdnState? gdnState, IMtpState? mtpState,
                                    bool lastTokenLogitsOnly, out DotLLM.Core.Diagnostics.ForwardAbortInfo abort)
    {
        var taps = _taps.Current;
        if (taps is null)
            return ForwardTrunk(tokenIds, positions, deviceId, kvCache, gdnState, mtpState, lastTokenLogitsOnly, null, out abort);
        return ForwardWithTaps(taps, tokenIds, positions, deviceId, kvCache, gdnState, mtpState, lastTokenLogitsOnly, out abort);
    }

    private ITensor? ForwardWithTaps(DotLLM.Core.Diagnostics.HiddenStateTapRegistry.Snapshot taps,
                                     ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                                     int deviceId, IKvCache? kvCache, IGdnState? gdnState, IMtpState? mtpState,
                                     bool lastTokenLogitsOnly, out DotLLM.Core.Diagnostics.ForwardAbortInfo abort)
    {
        DotLLM.Core.Diagnostics.HiddenStateTapRegistry.PathCounters.AddTapForward();
        _tapStep++;
        bool abortable = taps.HasAbortable;
        int kvEntry = kvCache?.CurrentLength ?? -1;   // every tapped forward records it (free): a throwing callback must not leave KV half-advanced
        GdnStateCache target = gdnState as GdnStateCache ?? _gdnCache;
        if (abortable)
        {
            // Abortable: an abort must leave the model exactly as it was at entry. MTP/DFlash state is updated after the trunk and is not
            // checkpointed, so that combination is refused rather than corrupted (a read-only tap with MTP is fine on every backend).
            if (mtpState is not null)
                throw new NotSupportedException("An abortable hidden-state tap cannot be combined with an MTP/DFlash state on this forward.");
            // Pending verify-row snapshots (MTP/DFlash verify, before RestoreRecurrentStateToRow) must survive: refuse instead of committing them.
            if (ReferenceEquals(target, _gdnCache) && _rowSnapshotValidRows > 0)
                throw new NotSupportedException(
                    "An abortable hidden-state tap cannot start while verify-row snapshots are pending (RestoreRecurrentStateToRow has not run): "
                    + "the entry checkpoint would commit the rejected draft rows. Nothing was modified.");
            kvEntry = DotLLM.Core.Diagnostics.AbortableTapKvGuard.Checkpoint(kvCache, positions);
        }
        // Entry checkpoint of the GDN state: always for an abortable tap; for a read-only tap too (so a throwing callback leaves
        // recurrent state consistent with the rolled-back KV), except with an MTP state or pending verify rows, which a checkpoint
        // cannot cover. Tapped forwards already leave the fused/graph paths, so one state copy per forward is the cheap side.
        bool takeCkpt = abortable || (mtpState is null && !(ReferenceEquals(target, _gdnCache) && _rowSnapshotValidRows > 0));
        PooledGdnCheckpoint? checkpoint = takeCkpt ? TakeGdnCheckpoint(target) : null;
        if (abortable) DotLLM.Core.Diagnostics.HiddenStateTapRegistry.PathCounters.AddAbortCheckpoint();
        try
        {
            var result = ForwardTrunk(tokenIds, positions, deviceId, kvCache, gdnState, mtpState, lastTokenLogitsOnly, taps, out abort);
            if (result is null)
            {
                if (kvCache is not null) kvCache.Rollback(kvEntry);
                checkpoint?.Snapshot.CopyTo(target);
                if (ReferenceEquals(target, _gdnCache)) _rowSnapshotValidRows = 0;
                DotLLM.Core.Diagnostics.HiddenStateTapRegistry.PathCounters.AddAbortedForward();
            }
            return result;
        }
        catch
        {
            // A throwing tap callback (or any failure on the tapped path): restore KV and recurrent state to forward entry, rethrow.
            if (kvCache is not null && kvEntry >= 0 && kvCache.CurrentLength > kvEntry)
            {
                try { kvCache.Rollback(kvEntry); }
                catch (Exception ex) when (ex is NotSupportedException or InvalidOperationException) { /* windowed read-only cache: best effort */ }
            }
            if (checkpoint is not null)
            {
                checkpoint.Snapshot.CopyTo(target);
                if (ReferenceEquals(target, _gdnCache)) _rowSnapshotValidRows = 0;
            }
            throw;
        }
        finally { checkpoint?.Dispose(); }
    }

    private ITensor? ForwardTrunk(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                                  int deviceId, IKvCache? kvCache, IGdnState? gdnState, IMtpState? mtpState,
                                  bool lastTokenLogitsOnly,
                                  DotLLM.Core.Diagnostics.HiddenStateTapRegistry.Snapshot? taps,
                                  out DotLLM.Core.Diagnostics.ForwardAbortInfo abort)
    {
        abort = default;
        // Resolve the GDN state: caller-supplied container preferred, model-owned
        // fallback for the single-seq Forward callers that pre-date the per-seq API.
        // The fallback is unsafe across multi-seq batched dispatch — that path is
        // expected to pass a fresh per-seq state via ForwardBatch.
        GdnStateCache gdnCache;
        if (gdnState is null)
        {
            gdnCache = _gdnCache;
        }
        else if (gdnState is GdnStateCache typed)
        {
            if (typed.NumGdnLayers != _gdnCache.NumGdnLayers)
                throw new ArgumentException(
                    $"GdnState NumGdnLayers ({typed.NumGdnLayers}) does not match model GDN-layer count ({_gdnCache.NumGdnLayers}).",
                    nameof(gdnState));
            gdnCache = typed;
        }
        else
        {
            throw new ArgumentException(
                $"Qwen3HybridDenseTransformerModel requires a CPU GdnStateCache; got {gdnState.GetType().Name}.",
                nameof(gdnState));
        }

        int seqLen = tokenIds.Length;
        if (seqLen == 0 || seqLen != positions.Length)
            throw new ArgumentException("tokenIds and positions must have equal, non-zero length.");

        int hiddenSize = Config.HiddenSize;
        int vocabSize = Config.VocabSize;
        int intermediateSize = Config.IntermediateSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        float eps = Config.NormEpsilon;
        int maxSeq = Config.MaxSequenceLength;

        for (int i = 0; i < positions.Length; i++)
        {
            if ((uint)positions[i] >= (uint)maxSeq)
                throw new ArgumentOutOfRangeException(nameof(positions),
                    $"Position {positions[i]} at index {i} exceeds max sequence length {maxSeq}.");
        }

        // Argument checks come first (#2539 review): a refused forward leaves the model-owned state as it was.
        // #1786: a forward that starts at position 0 on the model-owned state is a new sequence (with or without a KV cache, #2531): drop the previous prompt's model-owned
        // GDN + conv state (and any pending verify rows, which ResetSequenceState also clears) before anything reads it.
        if (gdnState is null && positions[0] == 0)
            ResetSequenceState();

        _state.EnsureCapacity(seqLen);

        // #1194: the last read-only verify left the model-owned state untouched; its accepted rows (all, unless a rollback said
        // otherwise) land before this forward reads it. ForwardWithRecurrentSnapshots re-validates after this call returns.
        CommitPendingRows();

        // Adaptive dispatch mode: spin-wait for decode (short, frequent dispatches),
        // event-based for prefill (long dispatches where kernel transition cost is negligible).
        _threadPool?.SetDispatchMode(seqLen == 1 ? DispatchMode.SpinWait : DispatchMode.EventBased);

        float* hidden = (float*)_state.HiddenState;
        float* residual = (float*)_state.Residual;
        float* normOut = (float*)_state.NormOutput;
        float* qAttn = (float*)_state.QScratch;
        float* kAttn = (float*)_state.KScratch;
        float* vAttn = (float*)_state.VScratch;
        float* attnOut = (float*)_state.AttnOutput;

        EmbedTokens(tokenIds, hidden, hiddenSize);
        PrepareVision(positions, kvCache, hidden, hiddenSize, mtpState is not null);   // #2073: image rows + the rope mode (plain / delta-shifted / M-RoPE)

        if (TensorDump.Enabled)
            TensorDump.Dump2D("token_embd", hidden, seqLen, hiddenSize);

        if (taps is not null && taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PostEmbedding, -1)
            && !DispatchTap(taps, DotLLM.Core.Diagnostics.HookPoint.PostEmbedding, -1, hidden, seqLen, 0, positions, out abort))
            return null;

        var kinds = _layout.LayerKind;
        var residualModifier = ResidualModifier;
        // DFlash (#1175): the drafter conditions on these layers' inputs; only the rows its context ring can hold are kept.
        DFlash.DFlashMtpState? dflashTaps = _dflash is not null ? mtpState as DFlash.DFlashMtpState : null;
        int tapFirst = dflashTaps is null ? 0 : Math.Max(0, seqLen - dflashTaps.RingCapacity);
        dflashTaps?.EnsureTapRows(seqLen - tapFirst);
        for (int layer = 0; layer < _layers.Length; layer++)
        {
            // (#1822) Intra-forward progress for a long CPU prefill; one thread-static null check when nobody listens.
            DotLLM.Core.Diagnostics.ForwardProgress.LayersCompleted(layer, _layers.Length);
            var lw = _layers[layer];
            if (dflashTaps is not null)
                CaptureDFlashTaps(dflashTaps, layer, hidden, tapFirst, seqLen, hiddenSize);
            // ── Token-mixing sub-layer ─────────────────────────────────────────
            // Snapshot hidden as residual, then attn_norm.
            new Span<float>(hidden, seqLen * hiddenSize)
                .CopyTo(new Span<float>(residual, seqLen * hiddenSize));
            for (int t = 0; t < seqLen; t++)
            {
                RmsNorm.Execute(
                    new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                    lw.AttnNormWeight, eps,
                    new Span<float>(normOut + t * hiddenSize, hiddenSize));
            }
            if (TensorDump.Enabled)
                TensorDump.Dump2D($"blk.{layer}.attn_norm", normOut, seqLen, hiddenSize);

            if (kinds[layer] == HybridLayerKind.GatedDeltaNet)
                ForwardGdnBody(lw.Gdn!, layer, seqLen, hiddenSize, normOut, eps, gdnCache);
            else
                ForwardFullAttnBody(lw.FullAttn!, layer, seqLen, positions,
                    normOut, qAttn, kAttn, vAttn, attnOut,
                    numHeads, numKvHeads, headDim, kvCache);
            // First residual add: hidden = residual + normOut (token-mixing output).
            for (int t = 0; t < seqLen; t++)
            {
                Add.Execute(
                    new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                    new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                    new Span<float>(hidden + t * hiddenSize, hiddenSize));
            }
            // ── Dense SwiGLU FFN sub-layer ──────────────────────────────────────
            // Snapshot updated hidden as residual again, then post_attn_norm.
            new Span<float>(hidden, seqLen * hiddenSize)
                .CopyTo(new Span<float>(residual, seqLen * hiddenSize));
            for (int t = 0; t < seqLen; t++)
            {
                RmsNorm.Execute(
                    new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                    lw.PostAttnNormWeight, eps,
                    new Span<float>(normOut + t * hiddenSize, hiddenSize));
            }

            if (TensorDump.Enabled)
                TensorDump.Dump2D($"blk.{layer}.attn_post_norm", normOut, seqLen, hiddenSize);

            ForwardDenseFfnBody(lw, layer, seqLen, hiddenSize, intermediateSize, normOut);
            if (TensorDump.Enabled)
                TensorDump.Dump2D($"blk.{layer}.ffn_out", normOut, seqLen, hiddenSize);

            // Second residual add.
            for (int t = 0; t < seqLen; t++)
            {
                Add.Execute(
                    new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                    new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                    new Span<float>(hidden + t * hiddenSize, hiddenSize));
            }
            // PostLayer residual modifier (#1711): same convention as TransformerModel (after layer L's output, GDN and attention layers alike).
            if (residualModifier is not null)
                ApplyResidualModifier(residualModifier, layer, hidden, seqLen);
            if (taps is not null && taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PostLayer, layer)
                && !DispatchTap(taps, DotLLM.Core.Diagnostics.HookPoint.PostLayer, layer, hidden, seqLen, 0, positions, out abort))
                return null;
            if (TensorDump.Enabled)
                TensorDump.Dump2D($"blk.{layer}.l_out", hidden, seqLen, hiddenSize);
        }

        if (dflashTaps is not null)
            CaptureDFlashTaps(dflashTaps, _layers.Length, hidden, tapFirst, seqLen, hiddenSize);

        if (taps is not null && taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PreFinalNorm, -1)
            && !DispatchTap(taps, DotLLM.Core.Diagnostics.HookPoint.PreFinalNorm, -1, hidden, seqLen, 0, positions, out abort))
            return null;

        // Final output norm + logit projection. MTP capture reads every post-norm row, so only a head without capture
        // may skip the norm of the rows it will not project (#1485).
        bool lastOnly = lastTokenLogitsOnly && seqLen > 1;
        int headRows = lastOnly ? 1 : seqLen;
        CpuMtpState? mtpCapture = mtpState as CpuMtpState;
        bool captureMtp = mtpCapture is not null && _mtpHead is not null;
        // PreLmHead + TapRows.All means every trunk row of the forward on every backend (#1920 M-1), even when the head projects only the
        // last one: such a tap forces the all-row norm (only while attached).
        bool tapAllPre = taps is not null && taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1)
                         && taps.WantsAllRows(DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1);
        int firstNorm = lastOnly && !captureMtp && !tapAllPre ? seqLen - 1 : 0;
        for (int t = firstNorm; t < seqLen; t++)
        {
            RmsNorm.Execute(
                new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                _outputNormWeight, eps,
                new Span<float>(hidden + t * hiddenSize, hiddenSize));
        }
        if (TensorDump.Enabled)
            TensorDump.Dump2D("result_norm", hidden, seqLen, hiddenSize);

        // PreLmHead (#1920): the post-norm rows (Last: the last row; All: every trunk row, see tapAllPre above).
        int preRows = tapAllPre ? seqLen : headRows;
        if (taps is not null && taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1)
            && !DispatchTap(taps, DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1,
                            hidden + (long)(seqLen - preRows) * hiddenSize, preRows, seqLen - preRows, positions, out abort))
            return null;

        // MTP (issues #253, #469): capture the POST-final-norm hidden state for every position —
        // llama.cpp's `h_nextn`, taken after output_norm and before the lm_head (and before the
        // Hadamard rotation that feeds it). Pre-norm rows are the wrong input: the head's hnorm
        // is an RMSNorm, which cancels scale but not output_norm's per-channel weights.
        if (captureMtp)
            mtpCapture!.SetCapturedRows(new ReadOnlySpan<float>(hidden, seqLen * hiddenSize), seqLen);

        // output.weight is folded too — the final-norm output needs rotating before the lm_head.
        float* headIn = hidden + (long)(seqLen - headRows) * hiddenSize;
        if (_hadamard is { } headRot)
        {
            float* rotated = (float*)_state.HadamardScratch;
            headRot.RotateForward(headIn, rotated, headRows, _outputInputDim);
            headIn = rotated;
        }

        // The head writes straight into the caller-owned result: no model-state logits buffer, no rows*V*4 copy (#1485).
        var result = UnmanagedTensor.Allocate(new TensorShape(headRows, vocabSize), DType.Float32, deviceId);
        float* logits = (float*)result.DataPointer;
        Gemm(_outputWeight, _outputQuantType, headIn, logits,
             _outputOutputDim, _outputInputDim, headRows);
        // LM-head LoRA (#2334): over the final-normed rows BEFORE the Hadamard rotation (the adapter lives in the unfolded basis), on every row the head projects (full or last-row-only).
        if (_lora is not null)
            ModelSiteLora.ApplyHead(_lora, hidden + (long)(seqLen - headRows) * hiddenSize, logits, headRows, hiddenSize, vocabSize, _threadPool, _headDoraG);

        if (TensorDump.Enabled)
            TensorDump.Dump2D("result_output", logits, headRows, vocabSize);

        if (mtpCapture is not null && _mtpHead is not null)
            AbsorbMtp(_mtpHead, mtpCapture, tokenIds, positions);
        if (dflashTaps is not null)
        {
            dflashTaps.InjectCaptured(positions.Slice(tapFirst));
            dflashTaps.TrimTapRows();
        }

        return result;
    }

    /// <summary>
    /// Runs the MTP head over every token of a trunk batch, without logits, so its KV-cache holds
    /// the whole sequence — llama.cpp's <c>common_speculative_impl_draft_mtp::process()</c>
    /// (issue #469). Token <c>i</c> at <c>positions[i]</c> pairs with the trunk hidden state of
    /// the PREVIOUS position: the carried row for <c>i == 0</c>, captured row <c>i - 1</c>
    /// otherwise. Leaves the carry and the pending hidden at the batch's last captured row.
    /// </summary>
    private void AbsorbMtp(MtpHeadWeights mtpHead, CpuMtpState state,
                           ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions)
    {
        if (!MtpAbsorbDispatch.UsePerToken && MtpAbsorbDispatch.IsContiguous(positions))
        {
            AbsorbMtpBatched(mtpHead, state, tokenIds, positions[0]);
            state.SeedFromCapturedRow(tokenIds.Length - 1);
            return;
        }
        for (int i = 0; i < tokenIds.Length; i++)
        {
            if (i == 0) state.SetPendingFromCarry();
            else state.SetPendingFromCapturedRow(i - 1);
            ForwardMtpCore(mtpHead, state, tokenIds[i], positions[i], computeLogits: false);
        }
        state.SeedFromCapturedRow(tokenIds.Length - 1);
    }

    /// <summary>
    /// Batched, KV-only absorb of S contiguous positions (issue #472) — see
    /// <see cref="MtpAbsorbDispatch"/>. Computes exactly the K/V rows <see cref="ForwardMtpCore"/>
    /// writes per token, for all S rows at once, and nothing past them: an absorbed step's output
    /// hidden is discarded, so its attention, O-projection and FFN are dead compute.
    /// </summary>
    private void AbsorbMtpBatched(MtpHeadWeights mtpHead, CpuMtpState state,
                                  ReadOnlySpan<int> tokenIds, int firstPosition)
    {
        int s = tokenIds.Length;
        int hiddenSize = Config.HiddenSize;
        var attn = mtpHead.Layer.FullAttn!;
        int numKvHeads = attn.NumKvHeads;
        int headDim = Config.HeadDim;
        int kvStride = numKvHeads * headDim;
        float eps = Config.NormEpsilon;

        state.BeginAbsorb(firstPosition, s);

        var pool = ArrayPool<float>.Shared;
        float[] embedArr = pool.Rent(s * hiddenSize);
        float[] pairArr = pool.Rent(s * hiddenSize);
        float[] concatArr = pool.Rent(s * 2 * hiddenSize);
        float[] curArr = pool.Rent(s * hiddenSize);
        float[] normedArr = pool.Rent(s * hiddenSize);
        float[] kScratch = pool.Rent(s * kvStride);
        float[] vScratch = pool.Rent(s * kvStride);
        int[] posArr = ArrayPool<int>.Shared.Rent(s);
        try
        {
            var embed = embedArr.AsSpan(0, s * hiddenSize);
            var pair = pairArr.AsSpan(0, s * hiddenSize);
            var concat = concatArr.AsSpan(0, s * 2 * hiddenSize);
            var cur = curArr.AsSpan(0, s * hiddenSize);
            var normed = normedArr.AsSpan(0, s * hiddenSize);
            var pos = posArr.AsSpan(0, s);
            for (int i = 0; i < s; i++) pos[i] = firstPosition + i;

            // ── Embed all S tokens. The trunk-table fallback goes through EmbedTokens, which also
            //    restores the primal basis of a Hadamard-latent table (#435); a head-local
            //    nextn.embed_tokens is not folded. ──
            if (mtpHead.EmbedTokensWeight is { } headEmbed)
            {
                for (int i = 0; i < s; i++)
                    EmbedOneToken(tokenIds[i], headEmbed, mtpHead.EmbedTokensQuantType,
                        embed.Slice(i * hiddenSize, hiddenSize), hiddenSize);
            }
            else
            {
                fixed (float* embedPtr = embed)
                    EmbedTokens(tokenIds, embedPtr, hiddenSize, applyLora: false);   // the MTP head is adapter-blind (#2334)
            }

            // Pairing (#469): token i goes with h_{p-1} — the carry for i == 0, captured row i-1 otherwise.
            state.CopyAbsorbPairingRows(s, pair);

            // concat row i = [enorm(embed_i), hnorm(h_i)]
            for (int i = 0; i < s; i++)
            {
                var row = concat.Slice(i * 2 * hiddenSize, 2 * hiddenSize);
                RmsNorm.Execute(embed.Slice(i * hiddenSize, hiddenSize), mtpHead.EnormWeight, eps,
                    row.Slice(0, hiddenSize));
                RmsNorm.Execute(pair.Slice(i * hiddenSize, hiddenSize), mtpHead.HnormWeight, eps,
                    row.Slice(hiddenSize, hiddenSize));
            }

            fixed (float* concatPtr = concat, curPtr = cur)
                Gemm(mtpHead.EhProjWeight, mtpHead.EhProjQuantType, concatPtr, curPtr,
                     mtpHead.EhProjOutputDim, mtpHead.EhProjInputDim, s);

            for (int i = 0; i < s; i++)
                RmsNorm.Execute(cur.Slice(i * hiddenSize, hiddenSize), mtpHead.Layer.AttnNormWeight, eps,
                    normed.Slice(i * hiddenSize, hiddenSize));

            // K/V projections land in transient F32 scratch (not storage), are normed + rotated there, then are stored into
            // the head's cache slab [firstPosition, +s) in its format (F16 / q8_0 / q4_0, issue #1141).
            fixed (float* normedPtr = normed, kDst = kScratch, vDst = vScratch)
            {
                Gemm(attn.KWeight, attn.KQuantType, normedPtr, kDst, attn.KOutputDim, attn.KInputDim, s);
                Gemm(attn.VWeight, attn.VQuantType, normedPtr, vDst, attn.VOutputDim, attn.VInputDim, s);
            }

            var kSlab = kScratch.AsSpan(0, s * kvStride);
            Mamba3QkNorm.Execute(kSlab, attn.KNormWeight, eps, s, numKvHeads, headDim);
            _rope.Apply(Span<float>.Empty, kSlab, pos, /* numHeads */ 0, numKvHeads, headDim, RoPEType.NeoX);
            state.StoreKeyRows(firstPosition, kSlab, s);
            state.StoreValueRows(firstPosition, vScratch.AsSpan(0, s * kvStride), s);

            state.EndAbsorb(firstPosition + s);
        }
        finally
        {
            pool.Return(kScratch);
            pool.Return(vScratch);
            pool.Return(embedArr);
            pool.Return(pairArr);
            pool.Return(concatArr);
            pool.Return(curArr);
            pool.Return(normedArr);
            ArrayPool<int>.Shared.Return(posArr);
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Re-zeroes the model-owned Gated-DeltaNet cache used by every forward that does not carry a
    /// caller-supplied <see cref="IGdnState"/>. Callers that treat each forward as an independent
    /// sequence (perplexity windows) must call this between sequences — see issue #261.
    /// </remarks>
    public void ResetSequenceState()
    {
        _gdnCache.Reset();
        _rowSnapshotValidRows = 0;   // issue #473: snapshots no longer describe the state
    }

    /// <inheritdoc/>
    public bool RequiresPerSequenceState => true;

    /// <inheritdoc/>
    public bool SupportsThreadedSequenceState => true;

    /// <inheritdoc/>
    public IRecurrentSequenceState? CreateSequenceState() => new GdnStateCache(_gdn, _gdnCache.NumGdnLayers);

    /// <inheritdoc/>
    /// <remarks>
    /// Issue #287: this is the model that motivated <see cref="IModel.SupportsRecurrentStateCheckpoint"/> —
    /// speculative decoding's batched verify forward mutates <see cref="_gdnCache"/> for every
    /// drafted token before accept/reject is known, and <see cref="GdnStateCache"/> has no
    /// position addressing to undo a rejected token's contribution the way <see cref="IKvCache"/>
    /// rollback does.
    /// </remarks>
    public bool SupportsRecurrentStateCheckpoint => true;

    /// <inheritdoc/>
    /// <remarks>
    /// Snapshots are pooled (one spare): a speculative decoder takes one per round, and allocating
    /// and zeroing a fresh copy of every layer's recurrent state each time cost more than the copy
    /// (issue #469). Disposing the returned checkpoint hands its buffers back for the next round.
    /// </remarks>
    public object? CheckpointRecurrentState()
    {
        CommitPendingRows();
        return TakeGdnCheckpoint(_gdnCache);
    }

    private PooledGdnCheckpoint TakeGdnCheckpoint(GdnStateCache source)
    {
        GdnStateCache snapshot = Interlocked.Exchange(ref _spareGdnCheckpoint, null)
            ?? new GdnStateCache(_gdn, _gdnCache.NumGdnLayers);
        source.CopyTo(snapshot);
        return new PooledGdnCheckpoint(this, snapshot);
    }

    /// <inheritdoc/>
    public long RecurrentStateCheckpointBytes => _gdnCache.AllocatedBytes;

    private GdnStateCache? _spareGdnCheckpoint;

    /// <summary>A pooled GDN snapshot; disposing returns its buffers to the owning model.</summary>
    private sealed class PooledGdnCheckpoint(Qwen3HybridDenseTransformerModel owner, GdnStateCache snapshot)
        : IDisposable
    {
        private GdnStateCache? _snapshot = snapshot;

        public GdnStateCache Snapshot
            => _snapshot ?? throw new ObjectDisposedException(nameof(PooledGdnCheckpoint));

        public void Dispose()
        {
            var s = Interlocked.Exchange(ref _snapshot, null);
            if (s is null) return;
            if (Interlocked.CompareExchange(ref owner._spareGdnCheckpoint, s, null) is not null)
                s.Dispose();
        }
    }

    /// <inheritdoc/>
    public void RestoreRecurrentState(object? checkpoint)
    {
        GdnStateCache snapshot = checkpoint switch
        {
            null => null!,
            PooledGdnCheckpoint pooled => pooled.Snapshot,
            GdnStateCache raw => raw,
            _ => throw new ArgumentException(
                $"{GetType().Name}.RestoreRecurrentState expects a checkpoint from CheckpointRecurrentState; " +
                $"got {checkpoint.GetType().Name}.",
                nameof(checkpoint)),
        };
        snapshot?.CopyTo(_gdnCache);
        if (snapshot is not null)
            _rowSnapshotValidRows = 0;   // issue #473
    }

    // ── Per-row recurrent snapshots (issue #473) ─────────────────────────────

    // Issue #1194: no copy of the GDN state at all. The verify scan reads the live state and never writes it (nor the conv state);
    // per row and GDN layer it keeps only what GatedDeltaNetScan.Replay needs: the L2-normalised keys, the decays and the scan's
    // deltas (nV * (1 + dS) + nK * dS floats vs nV * dS^2). The conv windows of all rows share one slice of ConvInput
    // (rows 1 .. rows + dConv - 2). The accepted rows are then replayed into the live state in place. Capacity is the most rows any
    // verify has asked for.
    private readonly Qwen4ExpNativeBuffer _rowRecK = new(), _rowRecG = new(), _rowRecD = new(), _rowSnapConv = new();
    private int _rowSnapCapacity;
    private int _rowSnapshotRequestRows;   // > 0 only while ForwardWithRecurrentSnapshots runs
    private int _rowSnapshotValidRows;     // rows the last such forward recorded and not yet committed; 0 = none

    /// <summary>Bytes currently held by the per-row recurrent snapshot scratch (issues #473, #1194).</summary>
    public long RecurrentRowSnapshotBytes
        => _rowRecK.Bytes + _rowRecG.Bytes + _rowRecD.Bytes + _rowSnapConv.Bytes;

    /// <inheritdoc/>
    /// <remarks>
    /// Read-only verify (#1194): the forward leaves the GDN and conv state untouched and records, per row and GDN layer, the scan's
    /// keys, decays and deltas. <see cref="RestoreRecurrentStateToRow"/> replays rows 0..r into the live state in place; without a
    /// rollback, the next forward (or checkpoint) replays every row. The replay is bit-identical to the scan's own update, so the state
    /// matches what plain decoding of the accepted tokens leaves.
    /// </remarks>
    public bool SupportsRecurrentRowSnapshots => true;

    /// <inheritdoc/>
    public ITensor ForwardWithRecurrentSnapshots(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                                                 int deviceId, IKvCache? kvCache, IMtpState? mtpState)
        => ForwardWithRecurrentSnapshots(tokenIds, positions, deviceId, kvCache, adapter: null, mtpState);

    /// <inheritdoc/>
    public bool SupportsVerifyFastPathsWithAdapter => true;

    /// <summary>Test mutant (#2291): true drops the adapter in the row-snapshot verify forward. Always false in production.</summary>
    internal bool DropAdapterInSnapshotForward { get; set; }

    /// <summary>Counter (#2291): row-snapshot verify forwards that ran under a non-null adapter.</summary>
    internal int AdapterSnapshotForwards { get; private set; }

    /// <inheritdoc/>
    /// <remarks>#2291: the adapter reaches every projection of the verify forward, so the recorded keys, decays, deltas and conv windows are the adapter-applied trunk's and a restore is exact under it.</remarks>
    public ITensor ForwardWithRecurrentSnapshots(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                                                 int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
    {
        if (adapter is not null) AdapterSnapshotForwards++;
        if (DropAdapterInSnapshotForward) adapter = null;
        CommitPendingRows();   // before the records are reused or regrown
        int rows = tokenIds.Length;
        EnsureRowSnapshotCapacity(rows);
        _rowSnapshotRequestRows = rows;
        ITensor logits;
        try
        {
            logits = ForwardLora(tokenIds, positions, deviceId, kvCache, adapter, mtpState, lastTokenLogitsOnly: false);
        }
        finally
        {
            _rowSnapshotRequestRows = 0;
        }
        _rowSnapshotValidRows = rows;
        return logits;
    }

    /// <inheritdoc/>
    public void RestoreRecurrentStateToRow(int row)
    {
        if ((uint)row >= (uint)_rowSnapshotValidRows)
            throw new InvalidOperationException(
                $"No recurrent snapshot for row {row}: the last ForwardWithRecurrentSnapshots recorded " +
                $"{_rowSnapshotValidRows} row(s), or a later forward invalidated them.");
        CommitRows(row + 1);
    }

    /// <summary>Replays every row of a not-yet-committed read-only verify into the live state (#1194).</summary>
    private void CommitPendingRows()
    {
        if (_rowSnapshotValidRows > 0) CommitRows(_rowSnapshotValidRows);
    }

    /// <summary>Advances the untouched live GDN and conv state through the first <paramref name="rows"/> verify rows, in place.</summary>
    private void CommitRows(int rows)
    {
        _rowSnapshotValidRows = 0;
        for (int l = 0; l < _gdnCache.NumGdnLayers; l++)
        {
            GatedDeltaNetScan.Replay(_gdnCache.GetGdnState(l), default, RowRecLayer(_rowRecK, l, _gdn.NKHead * _gdn.DState),
                RowRecLayer(_rowRecG, l, _gdn.NVHead), RowRecLayer(_rowRecD, l, _gdn.NVHead * _gdn.DState),
                _gdn.NVHead, _gdn.NKHead, _gdn.DState, rows);
            if (_gdn.DConv > 1) RowSnapshotConv(l, rows - 1).CopyTo(_gdnCache.GetConvState(l));
        }
    }

    private void EnsureRowSnapshotCapacity(int rows)
    {
        if (rows <= _rowSnapCapacity) return;
        int layers = _gdnCache.NumGdnLayers;
        int kDim = _gdn.NKHead * _gdn.DState, vDim = _gdn.NVHead * _gdn.DState, convDim = 2 * kDim + vDim;
        _rowRecK.EnsureExact(Math.Max((long)layers * rows * kDim, 16));
        _rowRecG.EnsureExact(Math.Max((long)layers * rows * _gdn.NVHead, 16));
        _rowRecD.EnsureExact(Math.Max((long)layers * rows * vDim, 16));
        _rowSnapConv.EnsureExact(Math.Max((long)layers * RowSnapConvRows(rows) * convDim, 16));
        _rowSnapCapacity = rows;
    }

    private void FreeRowSnapshots()
    {
        _rowRecK.Dispose();
        _rowRecG.Dispose();
        _rowRecD.Dispose();
        _rowSnapConv.Dispose();
        _rowSnapCapacity = 0;
        _rowSnapshotValidRows = 0;
    }

    /// <summary>ConvInput rows the conv windows of <paramref name="rows"/> snapshot rows span: rows 1 .. rows + dConv - 2.</summary>
    private int RowSnapConvRows(int rows) => _gdn.DConv > 1 ? rows + _gdn.DConv - 2 : 0;

    /// <summary>GDN layer <paramref name="ordinal"/>'s region of a per-row record (<paramref name="perRow"/> floats per row).</summary>
    private Span<float> RowRecLayer(Qwen4ExpNativeBuffer buffer, int ordinal, int perRow)
        => buffer.Slice((long)ordinal * _rowSnapCapacity * perRow, _rowSnapCapacity * perRow);

    /// <summary>GDN layer <paramref name="ordinal"/>'s conv window after row <paramref name="row"/>: stashed ConvInput rows row+1 .. row+dConv-1.</summary>
    private Span<float> RowSnapshotConv(int ordinal, int row)
    {
        int convDim = (2 * _gdn.NKHead + _gdn.NVHead) * _gdn.DState;
        return _rowSnapConv.Slice(((long)ordinal * RowSnapConvRows(_rowSnapCapacity) + row) * convDim, _gdnCache.ConvStateElements);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Sized for the MTP head's own attention (<see cref="Config"/>'s standard head count/dim —
    /// the MTP block is a normal full-attention layer, see <see cref="MtpHeadWeights"/>). The head's
    /// KV-cache is indexed by sequence position (issue #469), so it must cover the whole sequence;
    /// this overload uses the model's whole context window as the ceiling. The head KV allocates
    /// lazily (issue #966), so that costs only the first 1024 positions up front.
    /// </remarks>
    public IMtpState? CreateMtpState()
        => CreateMtpState(Math.Max(MtpDefaultMaxSequenceLength, Config.MaxSequenceLength));

    /// <inheritdoc/>
    public IMtpState? CreateMtpState(int maxSequenceLength)
    {
        if (_dflash is not null)
            return new DFlash.DFlashMtpState(_dflash);   // an attached DFlash drafter takes the MTP slot (#1175)
        if (_mtpHead is null)
            return null;

        return new CpuMtpState(
            hiddenSize: Config.HiddenSize,
            numKvHeads: _mtpHead.Layer.FullAttn!.NumKvHeads,
            headDim: Config.HeadDim,
            maxSteps: maxSequenceLength);
    }

    /// <inheritdoc/>
    public IMtpState? CreateMtpState(int maxSequenceLength, KvCacheDType? trunkKvType)
    {
        if (_dflash is not null || _mtpHead is null || CpuMtpState.FromTrunk(trunkKvType) is not { } format)
            return CreateMtpState(maxSequenceLength);
        return new CpuMtpState(Config.HiddenSize, _mtpHead.Layer.FullAttn!.NumKvHeads, Config.HeadDim, maxSequenceLength, format);
    }

    /// <summary>
    /// Floor of the ceiling <see cref="CreateMtpState()"/> uses: <c>max(this, Config.MaxSequenceLength)</c>.
    /// Callers that know their context length should use <see cref="CreateMtpState(int)"/>.
    /// </summary>
    public const int MtpDefaultMaxSequenceLength = 4096;

    /// <inheritdoc/>
    public ITensor ForwardMtp(IMtpState state, int tokenId, int position)
    {
        if (state is DFlash.DFlashMtpState dflash)
            return ForwardDFlashDraft(dflash, tokenId, position);
        if (_mtpHead is null)
            throw new NotSupportedException(
                $"{nameof(Qwen3HybridDenseTransformerModel)} has no MTP head loaded (SupportsMtp=false).");
        if (state is not CpuMtpState mtp)
            throw new ArgumentException(
                $"Qwen3HybridDenseTransformerModel requires a CPU CpuMtpState; got {state.GetType().Name}.",
                nameof(state));
        if ((uint)tokenId >= (uint)Config.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(tokenId));

        return ForwardMtpCore(_mtpHead, mtp, tokenId, position, computeLogits: true)!;
    }

    /// <summary>
    /// Per-sequence loop over <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IGdnState?, IMtpState?)"/>
    /// — threads each request's GDN state through to the GDN scan, so multi-seq batched
    /// dispatch is safe as long as every request supplies a fresh <see cref="GdnStateCache"/>.
    /// </summary>
    public IReadOnlyList<ITensor> ForwardBatch(
        IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0) return Array.Empty<ITensor>();

        // Every request's adapter is validated before any request runs: a refusal must not leave earlier requests' KV / GDN state advanced (#2143).
        for (int i = 0; i < requests.Count; i++)
            if (requests[i].Adapter is { } requestAdapter) RequireAdapterAcceptable(requestAdapter);

        DotLLM.Core.Diagnostics.AbortableTapKvGuard.RefuseAbortableBatch(_taps.Current);
        var results = new ITensor[requests.Count];
        int done = 0;
        try
        {
            for (int i = 0; i < requests.Count; i++)
            {
                var r = requests[i];
                _tapSeqId = i;
                results[i] = ForwardLora(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.Adapter, null, r.LastTokenLogitsOnly, r.GdnState);   // each request's own adapter (#2097)
                done++;
            }
        }
        catch
        {
            for (int d = 0; d < done; d++) results[d].Dispose();   // do not leak the completed requests' logits
            throw;
        }
        return results;
    }

    /// <summary>
    /// GDN (Gated DeltaNet) token-mixing forward pass. Reads pre-normed activations from
    /// <paramref name="normOut"/> and writes the <c>ssm_out</c> projection back to the same buffer.
    /// Advances the per-layer GDN conv and associative-memory state in place.
    /// </summary>
    /// <remarks>
    /// Operation order (confirmed from llama.cpp <c>qwen35moe.cpp</c> — identical for the dense
    /// <c>qwen35</c> variant, only the FFN sublayer differs):
    /// <list type="number">
    ///   <item>Project <c>attn_qkv</c>, <c>attn_gate</c>, <c>ssm_alpha</c>, <c>ssm_beta</c> from <c>input</c>.</item>
    ///   <item>Sigmoid(<c>beta</c>); compute decay <c>g = exp(softplus(alpha + dt_bias) × A)</c>.</item>
    ///   <item>Conv1d on QKV concat (prepend rolling conv state, causal 1-D, SiLU).</item>
    ///   <item>De-interleave conv output into Q, K, V; L2-normalise both Q and K.</item>
    ///   <item><see cref="GatedDeltaNetScan.Execute"/> → GDN output.</item>
    ///   <item>Per-head <c>RMSNorm(out, ssm_norm_weight) × silu(z)</c> gating.</item>
    ///   <item><c>ssm_out</c> projection back into <paramref name="normOut"/>.</item>
    /// </list>
    /// </remarks>
    [SkipLocalsInit]
    private void ForwardGdnBody(
        GdnTokenMixingWeights gdnW, int absoluteLayerIdx, int seqLen,
        int hiddenSize, float* normOut, float eps, GdnStateCache gdnCache)
    {
        int nVHead = _gdn.NVHead;
        int nKHead = _gdn.NKHead;
        int dState = _gdn.DState;
        int dConv = _gdn.DConv;
        int convDim = (2 * nKHead + nVHead) * dState;
        int vDim = nVHead * dState;   // NVHead*DState per token
        int kDim = nKHead * dState;   // NKHead*DState per token

        float* qkvBuf = (float*)_state.GdnQkvBuf;
        float* zBuf = (float*)_state.GdnZBuf;
        float* alphaBuf = (float*)_state.GdnAlphaBuf;
        float* betaBuf = (float*)_state.GdnBetaBuf;
        float* qBuf = (float*)_state.GdnQBuf;
        float* kBuf = (float*)_state.GdnKBuf;
        float* vBuf = (float*)_state.GdnVBuf;
        float* gdnOut = (float*)_state.GdnOut;
        float* convInput = (float*)_state.GdnConvInput;

        int gdnOrdinal = _gdnLayerOrdinal[absoluteLayerIdx];

        // ── 1. Projections from normed input ──────────────────────────────────
        // All four projections read from normOut (the attn_norm output), but on a
        // Hadamard-folded checkpoint only qkv and gate are folded: alpha and beta are NOT, so they
        // must keep reading the unrotated activation. Hence the rotation goes to scratch.
        float* foldedIn = normOut;
        if (_hadamard is { } rot)
        {
            foldedIn = (float*)_state.HadamardScratch;
            rot.RotateForward(normOut, foldedIn, seqLen, gdnW.QkvInputDim);
        }

        Gemm(gdnW.QkvWeight, gdnW.QkvQuantType, foldedIn, qkvBuf,
             gdnW.QkvOutputDim, gdnW.QkvInputDim, seqLen);
        Gemm(gdnW.GateWeight, gdnW.GateQuantType, foldedIn, zBuf,
             gdnW.GateOutputDim, gdnW.GateInputDim, seqLen);
        Gemm(gdnW.AlphaWeight, gdnW.AlphaQuantType, normOut, alphaBuf,
             gdnW.AlphaOutputDim, gdnW.AlphaInputDim, seqLen);
        Gemm(gdnW.BetaWeight, gdnW.BetaQuantType, normOut, betaBuf,
             gdnW.BetaOutputDim, gdnW.BetaInputDim, seqLen);
        if (_lora is not null)   // LoRA (#2097): the adapter's input is the unrotated attn_norm output
        {
            ApplyLora(absoluteLayerIdx, "in_proj_qkv", normOut, qkvBuf, seqLen, gdnW.QkvInputDim, gdnW.QkvOutputDim);
            ApplyLora(absoluteLayerIdx, "in_proj_z", normOut, zBuf, seqLen, gdnW.GateInputDim, gdnW.GateOutputDim);
            ApplyLora(absoluteLayerIdx, "in_proj_a", normOut, alphaBuf, seqLen, gdnW.AlphaInputDim, gdnW.AlphaOutputDim);
            ApplyLora(absoluteLayerIdx, "in_proj_b", normOut, betaBuf, seqLen, gdnW.BetaInputDim, gdnW.BetaOutputDim);
        }

        if (TensorDump.Enabled)
        {
            TensorDump.Dump2D($"blk.{absoluteLayerIdx}.linear_attn_qkv_mixed", qkvBuf, seqLen, convDim);
            TensorDump.Dump2D($"blk.{absoluteLayerIdx}.z", zBuf, seqLen, vDim);
            TensorDump.Dump2D($"blk.{absoluteLayerIdx}.alpha_proj", alphaBuf, seqLen, nVHead);
            TensorDump.Dump2D($"blk.{absoluteLayerIdx}.beta_proj", betaBuf, seqLen, nVHead);
        }

        // ── 2. Compute decay g and write-gate beta ────────────────────────────
        // g[t,vh] = exp(softplus(alpha[t,vh] + DtBias[vh]) * A[vh])
        for (int t = 0; t < seqLen; t++)
        {
            int gbOff = t * nVHead;
            for (int vh = 0; vh < nVHead; vh++)
            {
                float alpha = alphaBuf[gbOff + vh] + gdnW.DtBias[vh];
                float sp = MathF.Log(1f + MathF.Exp(alpha)); // softplus
                alphaBuf[gbOff + vh] = MathF.Exp(sp * gdnW.A[vh]);
            }
        }
        // beta = sigmoid(beta_proj)
        TensorPrimitives.Sigmoid(
            new ReadOnlySpan<float>(betaBuf, seqLen * nVHead),
            new Span<float>(betaBuf, seqLen * nVHead));

        if (TensorDump.Enabled)
        {
            TensorDump.Dump2D($"blk.{absoluteLayerIdx}.g", alphaBuf, seqLen, nVHead);
            TensorDump.Dump2D($"blk.{absoluteLayerIdx}.beta_sigmoid", betaBuf, seqLen, nVHead);
        }

        // ── 3. Conv1d on QKV concat ────────────────────────────────────────────
        // Fill ConvInput: [conv_state (DConv-1 rows) | qkvBuf (seqLen rows)]
        var convState = gdnCache.GetConvState(gdnOrdinal);
        convState.CopyTo(new Span<float>(convInput, (dConv - 1) * convDim));
        for (int t = 0; t < seqLen; t++)
        {
            new ReadOnlySpan<float>(qkvBuf + t * convDim, convDim)
                .CopyTo(new Span<float>(convInput + (dConv - 1 + t) * convDim, convDim));
        }

        // Conv1d → qkvBuf (reuse as output), then SiLU in place.
        int convInputElems = (dConv - 1 + seqLen) * convDim;
        Conv1dCausal.Execute(
            input: new ReadOnlySpan<float>(convInput, convInputElems),
            weight: gdnW.Conv1dWeight,
            bias: gdnW.Conv1dBias,
            output: new Span<float>(qkvBuf, seqLen * convDim),
            dConv: dConv,
            channels: convDim,
            seqLen: seqLen);
        SiLu.Execute(
            new ReadOnlySpan<float>(qkvBuf, seqLen * convDim),
            new Span<float>(qkvBuf, seqLen * convDim));

        if (TensorDump.Enabled)
            TensorDump.Dump2D($"blk.{absoluteLayerIdx}.conv_output_silu", qkvBuf, seqLen, convDim);

        // Issue #473/#1194: a read-only verify records every row and leaves the conv and GDN state untouched.
        int snapRows = _rowSnapshotRequestRows > 0 && ReferenceEquals(gdnCache, _gdnCache)
            ? Math.Min(_rowSnapshotRequestRows, seqLen)
            : 0;

        // Save the trailing (dConv-1) rows of convInput back as rolling state (not in a read-only verify: the commit does it).
        for (int r = 0; snapRows == 0 && r < dConv - 1; r++)
        {
            new ReadOnlySpan<float>(convInput + (seqLen + r) * convDim, convDim)
                .CopyTo(convState.Slice(r * convDim, convDim));
        }
        // After row t the rolling window is convInput rows t+1 .. t+dConv-1 (the save above takes t = seqLen-1); every window lies in
        // convInput rows 1 .. snapRows + dConv - 2, stashed once (#1194).
        if (snapRows > 0 && dConv > 1)
        {
            int convRows = RowSnapConvRows(snapRows);
            new ReadOnlySpan<float>(convInput + convDim, convRows * convDim)
                .CopyTo(_rowSnapConv.Slice((long)gdnOrdinal * RowSnapConvRows(_rowSnapCapacity) * convDim, convRows * convDim));
        }

        // ── 4. De-interleave Q/K/V and L2-normalise Q and K ──────────────────
        // Conv output layout per token: [Q (kDim) | K (kDim) | V (vDim)]
        for (int t = 0; t < seqLen; t++)
        {
            float* row = qkvBuf + t * convDim;
            new ReadOnlySpan<float>(row,          kDim).CopyTo(new Span<float>(qBuf + t * kDim, kDim));
            new ReadOnlySpan<float>(row + kDim,   kDim).CopyTo(new Span<float>(kBuf + t * kDim, kDim));
            new ReadOnlySpan<float>(row + 2 * kDim, vDim).CopyTo(new Span<float>(vBuf + t * vDim, vDim));
        }
        if (TensorDump.Enabled)
        {
            TensorDump.Dump3D($"blk.{absoluteLayerIdx}.q_conv", qBuf, seqLen, nKHead, dState);
            TensorDump.Dump3D($"blk.{absoluteLayerIdx}.k_conv", kBuf, seqLen, nKHead, dState);
            TensorDump.Dump3D($"blk.{absoluteLayerIdx}.v_conv", vBuf, seqLen, nVHead, dState);
        }
        GatedDeltaNetScan.L2NormalizeHeads(new Span<float>(qBuf, seqLen * kDim), dState);
        GatedDeltaNetScan.L2NormalizeHeads(new Span<float>(kBuf, seqLen * kDim), dState);
        if (TensorDump.Enabled)
        {
            TensorDump.Dump3D($"blk.{absoluteLayerIdx}.q_conv_predelta", qBuf, seqLen, nKHead, dState);
            TensorDump.Dump3D($"blk.{absoluteLayerIdx}.k_conv_predelta", kBuf, seqLen, nKHead, dState);
        }

        // ── 5. GDN scan ───────────────────────────────────────────────────────
        var gdnState = gdnCache.GetGdnState(gdnOrdinal);
        if (snapRows > 0)
        {
            // #1194: what Replay advances the untouched live state with: the rows' keys and decays (the scan records the deltas).
            new ReadOnlySpan<float>(kBuf, snapRows * kDim).CopyTo(RowRecLayer(_rowRecK, gdnOrdinal, kDim));
            new ReadOnlySpan<float>(alphaBuf, snapRows * nVHead).CopyTo(RowRecLayer(_rowRecG, gdnOrdinal, nVHead));
        }
        GatedDeltaNetScan.Execute(
            state: gdnState,
            q: new ReadOnlySpan<float>(qBuf, seqLen * kDim),
            k: new ReadOnlySpan<float>(kBuf, seqLen * kDim),
            v: new ReadOnlySpan<float>(vBuf, seqLen * vDim),
            g: new ReadOnlySpan<float>(alphaBuf, seqLen * nVHead),
            beta: new ReadOnlySpan<float>(betaBuf, seqLen * nVHead),
            output: new Span<float>(gdnOut, seqLen * vDim),
            nVHead: nVHead,
            nKHead: nKHead,
            dState: dState,
            seqLen: seqLen,
            snapshotRows: snapRows,
            deltaRecord: snapRows > 0 ? RowRecLayer(_rowRecD, gdnOrdinal, vDim) : default,
            readOnlyState: snapRows > 0,
            pool: _threadPool);
        if (TensorDump.Enabled)
            TensorDump.Dump3D($"blk.{absoluteLayerIdx}.attn_output", gdnOut, seqLen, nVHead, dState);

        // ── 6. Per-head RMSNorm(out) * silu(z) gating ─────────────────────────
        // ssm_norm_weight [dState] is broadcast across all heads.
        for (int t = 0; t < seqLen; t++)
        {
            int tBase = t * vDim;
            for (int vh = 0; vh < nVHead; vh++)
            {
                int headOff = tBase + vh * dState;
                // RMSNorm in place with shared norm weight.
                RmsNorm.Execute(
                    new ReadOnlySpan<float>(gdnOut + headOff, dState),
                    gdnW.SsmNormWeight, eps,
                    new Span<float>(gdnOut + headOff, dState));
                // Multiply by silu(z[head]).
                float* zHead = zBuf + headOff;
                float* outHead = gdnOut + headOff;
                for (int i = 0; i < dState; i++)
                {
                    float zi = zHead[i];
                    outHead[i] *= zi * (1f / (1f + MathF.Exp(-zi))); // silu(z) = z * sigmoid(z)
                }
            }
        }
        if (TensorDump.Enabled)
            TensorDump.Dump3D($"blk.{absoluteLayerIdx}.final_output", gdnOut, seqLen, nVHead, dState);

        // ── 7. ssm_out projection into normOut ────────────────────────────────
        // ssm_out is the one folded weight that also needs the value-head permutation: the fold was
        // computed in grouped [dState, rep, nKHead] order while the recurrence emits tiled order.
        float* outIn = gdnOut;
        if (_hadamard is { } outRot)
        {
            outIn = (float*)_state.HadamardScratch;
            outRot.RotateForward(gdnOut, outIn, seqLen, gdnW.OutInputDim,
                                 permuteGdnValueHeads: true);
        }

        Gemm(gdnW.OutWeight, gdnW.OutQuantType, outIn, normOut,
             gdnW.OutOutputDim, gdnW.OutInputDim, seqLen);
        if (_lora is not null) ApplyLora(absoluteLayerIdx, "out_proj", gdnOut, normOut, seqLen, gdnW.OutInputDim, gdnW.OutOutputDim);

        if (TensorDump.Enabled)
            TensorDump.Dump2D($"blk.{absoluteLayerIdx}.linear_attn_out", normOut, seqLen, hiddenSize);
    }

    /// <summary>
    /// Full GQA attention forward (qwen35 dense variant — identical semantics to qwen35moe's
    /// equivalent). Reads pre-normed activations from <paramref name="normOut"/> and writes the
    /// gated output projection back to the same buffer.
    /// </summary>
    /// <remarks>
    /// Operation order (verified against llama.cpp <c>build_layer_attn</c> in qwen35moe.cpp —
    /// the qwen35 dense variant shares the same attention implementation):
    /// <list type="number">
    ///   <item>Fused QG projection: <c>QG = attn_q @ norm_in</c>, output dim <c>2 * nQ * headDim</c>
    ///         interleaved per head as <c>[Q_h0, Gate_h0, Q_h1, Gate_h1, ...]</c>.</item>
    ///   <item>De-interleave QG into Q (per-head offset 0) and Gate (per-head offset <c>headDim</c>).</item>
    ///   <item>Q RMSNorm with <c>attn_q_norm</c>.</item>
    ///   <item>K = <c>attn_k @ norm_in</c>, then K RMSNorm with <c>attn_k_norm</c>.</item>
    ///   <item>V = <c>attn_v @ norm_in</c>.</item>
    ///   <item>RoPE on Q and K (text-only mRoPE with all-equal positions collapses to single-axis RoPE
    ///         over the rotary partial-dim slice).</item>
    ///   <item>Standard GQA attention.</item>
    ///   <item>Multiply attention output element-wise by <c>sigmoid(Gate)</c>.</item>
    ///   <item>Output projection <c>attn_output @ gated_attn</c>.</item>
    /// </list>
    /// </remarks>
    private void ForwardFullAttnBody(
        Qwen3FullAttnWeights attn, int layer, int seqLen, ReadOnlySpan<int> positions,
        float* normOut, float* q, float* k, float* v, float* attnOut,
        int numHeads, int numKvHeads, int headDim, IKvCache? kvCache)
    {
        int qElems = numHeads * headDim;
        int qgElems = 2 * qElems;
        float* qgBuf = (float*)_state.QGateScratch;
        float* gate = (float*)_state.GateScratch;

        // 1. Fused Q+Gate projection.
        // attn_q/attn_k/attn_v are all folded and all read the same attn_norm output, so one
        // rotation serves the three (the fork memoizes the identical way).
        float* projIn = normOut;
        if (_hadamard is { } qkvRot)
        {
            projIn = (float*)_state.HadamardScratch;
            qkvRot.RotateForward(normOut, projIn, seqLen, attn.QInputDim);
        }

        Gemm(attn.QWeight, attn.QQuantType, projIn, qgBuf, attn.QOutputDim, attn.QInputDim, seqLen);
        if (_lora is not null) ApplyLora(layer, "q_proj", normOut, qgBuf, seqLen, attn.QInputDim, attn.QOutputDim);
        if (TensorDump.Enabled)
            TensorDump.Dump2D($"blk.{layer}.fa_qg", qgBuf, seqLen, qgElems);

        // 2. De-interleave QG → Q and Gate. Layout per token: [Q_h0(headDim), Gate_h0(headDim), Q_h1, Gate_h1, ...].
        //    Each head occupies 2*headDim contiguous floats in qgBuf with Q first, Gate second.
        for (int t = 0; t < seqLen; t++)
        {
            float* qgRow = qgBuf + (long)t * qgElems;
            float* qRow = q + (long)t * qElems;
            float* gRow = gate + (long)t * qElems;
            for (int h = 0; h < numHeads; h++)
            {
                int qgHeadOff = h * 2 * headDim;
                int hOff = h * headDim;
                new ReadOnlySpan<float>(qgRow + qgHeadOff, headDim)
                    .CopyTo(new Span<float>(qRow + hOff, headDim));
                new ReadOnlySpan<float>(qgRow + qgHeadOff + headDim, headDim)
                    .CopyTo(new Span<float>(gRow + hOff, headDim));
            }
        }

        if (TensorDump.Enabled)
        {
            TensorDump.Dump2D($"blk.{layer}.fa_q_split", q, seqLen, numHeads * headDim);
            TensorDump.Dump2D($"blk.{layer}.fa_gate_split", gate, seqLen, numHeads * headDim);
        }

        // 3. K and V projections.
        Gemm(attn.KWeight, attn.KQuantType, projIn, k, attn.KOutputDim, attn.KInputDim, seqLen);
        Gemm(attn.VWeight, attn.VQuantType, projIn, v, attn.VOutputDim, attn.VInputDim, seqLen);
        if (_lora is not null)
        {
            ApplyLora(layer, "k_proj", normOut, k, seqLen, attn.KInputDim, attn.KOutputDim);
            ApplyLora(layer, "v_proj", normOut, v, seqLen, attn.VInputDim, attn.VOutputDim);
        }
        if (TensorDump.Enabled)
        {
            TensorDump.Dump2D($"blk.{layer}.fa_k", k, seqLen, numKvHeads * headDim);
            TensorDump.Dump2D($"blk.{layer}.fa_v", v, seqLen, numKvHeads * headDim);
        }

        // 4. Per-head QK-norm (Qwen3 convention: normalise Q and K before RoPE).
        Mamba3QkNorm.Execute(
            new Span<float>(q, seqLen * qElems),
            attn.QNormWeight, Config.NormEpsilon, seqLen, numHeads, headDim);
        Mamba3QkNorm.Execute(
            new Span<float>(k, seqLen * numKvHeads * headDim),
            attn.KNormWeight, Config.NormEpsilon, seqLen, numKvHeads, headDim);
        if (TensorDump.Enabled)
        {
            TensorDump.Dump2D($"blk.{layer}.fa_q_postnorm", q, seqLen, qElems);
            TensorDump.Dump2D($"blk.{layer}.fa_k_postnorm", k, seqLen, numKvHeads * headDim);
        }

        // 5. RoPE — partial-rotary over the first ropeDim of each head.
        //    NOTE: qwen35(moe) uses mRoPE with sections [11,11,10,0] and mrope_interleaved=true. For
        //    text-only inference (positions identical across all 4 axes), this collapses to
        //    single-axis RoPE. Pair pattern is NeoX (HuggingFace rotate_half) — verified by the
        //    synthetic CPU↔CUDA parity fixture in CudaQwen3MoeHybridParityTests.cs (shared attention
        //    implementation).
        int kvStride = numKvHeads * headDim;
        ApplyAttentionRope(
            new Span<float>(q, seqLen * qElems),
            new Span<float>(k, seqLen * kvStride),
            positions,
            numHeads, numKvHeads, headDim);
        if (TensorDump.Enabled)
        {
            TensorDump.Dump2D($"blk.{layer}.fa_q_postrope", q, seqLen, qElems);
            TensorDump.Dump2D($"blk.{layer}.fa_k_postrope", k, seqLen, kvStride);
        }

        // 6. Attention.
        if (kvCache is not null)
        {
            int kvSlot = _kvSlotForLayer[layer];
            if (kvSlot < 0)
                throw new InvalidOperationException(
                    $"Layer {layer} has no KV-cache slot.");

            var kRef = new TensorRef(seqLen, kvStride, DType.Float32, -1, (nint)k);
            var vRef = new TensorRef(seqLen, kvStride, DType.Float32, -1, (nint)v);
            kvCache.Update(kRef, vRef, positions, kvSlot);

            int seqKv = kvCache.CurrentLength;

            if (kvCache is IQuantizedKvCache qkvCache)
            {
                // Quantized (Q8_0/Q4_0) cache has no fp32 K/V buffers (GetKeysRef yields a null pointer, #1482):
                // dequantize tiles on the fly inside the kernel (default 1/sqrt(headDim) scale matches this path).
                Attention.Execute(q, qkvCache, kvSlot, attnOut,
                    seqLen, seqKv, numHeads, numKvHeads, headDim, positions[0], pool: null,
                    slidingWindowSize: null);
            }
            else
            {
                var cachedK = kvCache.GetKeysRef(kvSlot);
                var cachedV = kvCache.GetValuesRef(kvSlot);

                Attention.Execute(q, (float*)cachedK.DataPointer, (float*)cachedV.DataPointer, attnOut,
                    seqLen, seqKv, numHeads, numKvHeads, headDim, positions[0], pool: null,
                    slidingWindowSize: null);
            }
        }
        else
        {
            Attention.Execute(q, k, v, attnOut,
                seqLen, seqLen, numHeads, numKvHeads, headDim, 0, pool: null,
                slidingWindowSize: null);
        }
        if (TensorDump.Enabled)
            TensorDump.Dump2D($"blk.{layer}.fa_attnout_pregate", attnOut, seqLen, qElems);

        // 7. Apply sigmoid(gate) element-wise to attention output BEFORE O-proj.
        //    sigmoid(x) = 1 / (1 + exp(-x)); fused into one pass over qElems-sized rows.
        for (int t = 0; t < seqLen; t++)
        {
            float* aRow = attnOut + (long)t * qElems;
            float* gRow = gate + (long)t * qElems;
            for (int i = 0; i < qElems; i++)
            {
                float gi = gRow[i];
                aRow[i] *= 1f / (1f + MathF.Exp(-gi));
            }
        }
        if (TensorDump.Enabled)
            TensorDump.Dump2D($"blk.{layer}.fa_attnout_postgate", attnOut, seqLen, qElems);

        // 8. Output projection.
        // attn_output shares the 6144-wide sign vector with ssm_out but takes NO value-head
        // permutation — the permutation is per-weight state, not a property of the width.
        float* oIn = attnOut;
        if (_hadamard is { } oRot)
        {
            oIn = (float*)_state.HadamardScratch;
            oRot.RotateForward(attnOut, oIn, seqLen, attn.OInputDim);
        }

        Gemm(attn.OWeight, attn.OQuantType, oIn, normOut, attn.OOutputDim, attn.OInputDim, seqLen);
        if (_lora is not null) ApplyLora(layer, "o_proj", attnOut, normOut, seqLen, attn.OInputDim, attn.OOutputDim);
    }

    /// <summary>
    /// Dense SwiGLU FFN sub-layer. Reads pre-normed activations from <paramref name="normOut"/>
    /// and overwrites the same buffer with the FFN output (caller adds the residual). Replaces
    /// <c>Qwen3MoeHybridTransformerModel.ForwardMoeBody</c>'s sparse-routing MoE FFN — no
    /// routing, no per-expert bucketing, every layer runs the same dense gate/up/down.
    /// </summary>
    private void ForwardDenseFfnBody(
        Qwen3HybridDenseLayerWeights lw, int layer, int seqLen, int hiddenSize, int intermediateSize, float* normOut)
    {
        float* ffnGate = (float*)_state.FfnGate;
        float* ffnUp = (float*)_state.FfnUp;
        float* siluOut = (float*)_state.SiluOutput;

        // ffn_gate and ffn_up are both folded and share the same input — one rotation.
        float* ffnIn = normOut;
        if (_hadamard is { } ffnRot)
        {
            ffnIn = (float*)_state.HadamardScratch;
            ffnRot.RotateForward(normOut, ffnIn, seqLen, lw.GateInputDim);
        }

        Gemm(lw.GateWeight, lw.GateQuantType, ffnIn, ffnGate, lw.GateOutputDim, lw.GateInputDim, seqLen);
        Gemm(lw.UpWeight, lw.UpQuantType, ffnIn, ffnUp, lw.UpOutputDim, lw.UpInputDim, seqLen);
        if (_lora is not null)
        {
            ApplyLora(layer, "gate_proj", normOut, ffnGate, seqLen, lw.GateInputDim, lw.GateOutputDim);
            ApplyLora(layer, "up_proj", normOut, ffnUp, seqLen, lw.UpInputDim, lw.UpOutputDim);
        }

        for (int t = 0; t < seqLen; t++)
        {
            var gateSpan = new ReadOnlySpan<float>(ffnGate + (long)t * intermediateSize, intermediateSize);
            var upSpan = new ReadOnlySpan<float>(ffnUp + (long)t * intermediateSize, intermediateSize);
            var outSpan = new Span<float>(siluOut + (long)t * intermediateSize, intermediateSize);
            FusedOps.SwiGLU(gateSpan, upSpan, outSpan);
        }

        // ffn_down's input is the 17408-wide SwiGLU result. Reusing the scratch is safe: the
        // gate/up rotation above has already been consumed by both GEMMs.
        float* downIn = siluOut;
        if (_hadamard is { } downRot)
        {
            downIn = (float*)_state.HadamardScratch;
            downRot.RotateForward(siluOut, downIn, seqLen, lw.DownInputDim);
        }

        Gemm(lw.DownWeight, lw.DownQuantType, downIn, normOut, lw.DownOutputDim, lw.DownInputDim, seqLen);
        if (_lora is not null) ApplyLora(layer, "down_proj", siluOut, normOut, seqLen, lw.DownInputDim, lw.DownOutputDim);
    }

    private void EmbedTokens(ReadOnlySpan<int> tokenIds, float* hidden, int hiddenSize, bool applyLora = true)
    {
        nint embPtr = _tokenEmbedWeight;
        var qt = _tokenEmbedQuantType;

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
                new ReadOnlySpan<float>((float*)embPtr + (long)tokenId * hiddenSize, hiddenSize)
                    .CopyTo(destSpan);
            }
            else if (qt == QuantizationType.F16)
            {
                TensorPrimitives.ConvertToSingle(
                    new ReadOnlySpan<Half>((Half*)embPtr + (long)tokenId * hiddenSize, hiddenSize),
                    destSpan);
            }
            else
            {
                long rowBytes = Dequantize.RowByteSize(hiddenSize, qt);
                Dequantize.ToFloat32(embPtr + (nint)((long)tokenId * rowBytes), hiddenSize, qt, destSpan);
            }
        }

        // A Hadamard-latent embedding table stores rotated rows: restore the primal basis right
        // after the lookup. Note the INVERSE order — rotation first, then signs (h = s * (H z)) —
        // which is the opposite of every folded-weight site above.
        if (_hadamard is { } embRot)
            embRot.RotateInverseInPlace(hidden, tokenIds.Length, hiddenSize);

        // Embedding LoRA (#2334): a column gather of the down factor per token, added to the PRIMAL-basis row (after the Hadamard un-rotation: an adapter is expressed in the
        // unfolded basis, like every layer site). The MTP head is adapter-blind (no layer site reaches it either), so its embedding lookups opt out.
        if (applyLora && _lora is not null)
            ModelSiteLora.AddEmbeddingRows(_lora, tokenIds, hidden, hiddenSize);
    }

    /// <summary>Single-token embedding lookup against an arbitrary embedding table — used by
    /// <see cref="ForwardMtpCore"/> to embed from either <c>nextn.embed_tokens</c> (when present)
    /// or the trunk's own <c>token_embd.weight</c> (fallback), mirroring <see cref="EmbedTokens"/>'s
    /// per-quant-type dispatch for a single row.</summary>
    private static void EmbedOneToken(int tokenId, nint embPtr, QuantizationType qt, Span<float> dest, int hiddenSize)
    {
        if (qt == QuantizationType.F32)
        {
            new ReadOnlySpan<float>((float*)embPtr + (long)tokenId * hiddenSize, hiddenSize).CopyTo(dest);
        }
        else if (qt == QuantizationType.F16)
        {
            TensorPrimitives.ConvertToSingle(
                new ReadOnlySpan<Half>((Half*)embPtr + (long)tokenId * hiddenSize, hiddenSize), dest);
        }
        else
        {
            long rowBytes = Dequantize.RowByteSize(hiddenSize, qt);
            Dequantize.ToFloat32(embPtr + (nint)((long)tokenId * rowBytes), hiddenSize, qt, dest);
        }
    }

    /// <summary>
    /// Runs one MTP head autoregressive draft step (issue #253) — see <see cref="ForwardMtp"/>.
    /// Off the trunk's hot forward path (single token, called K≤~16 times per speculation round),
    /// so this uses <see cref="ArrayPool{T}"/> scratch rather than the trunk's dedicated
    /// <see cref="Qwen3HybridDenseForwardState"/> scratch arena — simplicity over micro-optimising
    /// a call that runs orders of magnitude less often than the main per-layer forward loop.
    /// </summary>
    /// <remarks>
    /// Operation order confirmed against llama.cpp PR ggml-org/llama.cpp#22673
    /// (<c>src/models/qwen35.cpp</c>'s <c>graph_mtp</c> constructor):
    /// <list type="number">
    ///   <item><c>h_norm = RMSNorm(pendingHidden, nextn.hnorm)</c>; <c>e_norm = RMSNorm(embed(tokenId), nextn.enorm)</c>.</item>
    ///   <item><c>cur = eh_proj @ concat(e_norm, h_norm)</c> — this becomes the attention sub-block's residual (<c>inpSA</c>).</item>
    ///   <item>Gated full attention over the MTP head's own KV-cache (identical math to
    ///         <see cref="ForwardFullAttnBody"/>, but seqQ=1 against the head's private cache rather
    ///         than the trunk's), residual-added back onto <c>inpSA</c>.</item>
    ///   <item>Dense SwiGLU FFN, residual-added — the result is the MTP block's own output hidden
    ///         state ("h_pre_norm"), which seeds <em>this state's next</em> <see cref="ForwardMtp"/> call.</item>
    ///   <item><c>shared_head_norm</c> (or the trunk's <c>output_norm</c> fallback) then
    ///         <c>shared_head_head</c> (or the trunk's own LM head fallback) → logits.</item>
    /// </list>
    /// </remarks>
    private ITensor? ForwardMtpCore(MtpHeadWeights mtpHead, CpuMtpState state, int tokenId, int position,
                                    bool computeLogits)
    {
        int hiddenSize = Config.HiddenSize;
        int vocabSize = Config.VocabSize;
        var attn = mtpHead.Layer.FullAttn!;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = attn.NumKvHeads;
        int headDim = Config.HeadDim;
        int qElems = numHeads * headDim;
        int kvStride = numKvHeads * headDim;
        int intermediateSize = mtpHead.Layer.GateOutputDim;
        float eps = Config.NormEpsilon;

        // The head's KV-cache is indexed by sequence position (issue #469): slot p holds the pair
        // (h_{p-1}, x_p). Writing at a later position discards anything speculative beyond it;
        // a gap would leave unwritten slots inside the attention window.
        if (state.CurrentLength > position)
            state.Rollback(position);
        else if (state.CurrentLength < position)
            throw new InvalidOperationException(
                $"MTP step at position {position} but the MTP KV-cache only covers {state.CurrentLength} " +
                "positions. Every trunk Forward of the sequence must pass the MTP state so the head " +
                "absorbs it (prefill included).");
        int step = position;
        if (step >= state.MaxSteps)
            throw new InvalidOperationException(
                $"CpuMtpState KV-cache exhausted at position {position} (MaxSteps={state.MaxSteps}). " +
                "Create the state with CreateMtpState(maxSequenceLength) covering the whole sequence.");
        state.EnsureCapacity(step + 1);   // issue #966: lazy head-KV growth, before any row pointer is taken

        var pool = ArrayPool<float>.Shared;
        float[] tokEmbedArr = pool.Rent(hiddenSize);
        float[] eNormArr = pool.Rent(hiddenSize);
        float[] hNormArr = pool.Rent(hiddenSize);
        float[] concatArr = pool.Rent(2 * hiddenSize);
        float[] curArr = pool.Rent(hiddenSize);
        float[] residualArr = pool.Rent(hiddenSize);
        float[] normedArr = pool.Rent(hiddenSize);
        float[] qgArr = pool.Rent(2 * qElems);
        float[] qArr = pool.Rent(qElems);
        float[] gateArr = pool.Rent(qElems);
        float[] kArr = pool.Rent(kvStride);
        float[] vArr = pool.Rent(kvStride);
        float[] attnOutArr = pool.Rent(qElems);
        float[] ffnGateArr = pool.Rent(intermediateSize);
        float[] ffnUpArr = pool.Rent(intermediateSize);
        float[] siluArr = pool.Rent(intermediateSize);
        float[] normedHeadArr = pool.Rent(hiddenSize);
        float[] logitsArr = pool.Rent(vocabSize);

        try
        {
            var tokEmbed = tokEmbedArr.AsSpan(0, hiddenSize);
            var eNorm = eNormArr.AsSpan(0, hiddenSize);
            var hNorm = hNormArr.AsSpan(0, hiddenSize);
            var concat = concatArr.AsSpan(0, 2 * hiddenSize);
            var cur = curArr.AsSpan(0, hiddenSize);
            var residual = residualArr.AsSpan(0, hiddenSize);
            var normed = normedArr.AsSpan(0, hiddenSize);
            var qg = qgArr.AsSpan(0, 2 * qElems);
            var q = qArr.AsSpan(0, qElems);
            var gate = gateArr.AsSpan(0, qElems);
            var k = kArr.AsSpan(0, kvStride);
            var v = vArr.AsSpan(0, kvStride);
            var attnOut = attnOutArr.AsSpan(0, qElems);
            var ffnGate = ffnGateArr.AsSpan(0, intermediateSize);
            var ffnUp = ffnUpArr.AsSpan(0, intermediateSize);
            var silu = siluArr.AsSpan(0, intermediateSize);
            var normedHead = normedHeadArr.AsSpan(0, hiddenSize);
            var logits = logitsArr.AsSpan(0, vocabSize);

            // ── Embed predicted-from token, combine with pending trunk/MTP hidden state ──
            bool usesTrunkEmbed = mtpHead.EmbedTokensWeight is null;
            EmbedOneToken(tokenId,
                mtpHead.EmbedTokensWeight ?? _tokenEmbedWeight,
                mtpHead.EmbedTokensWeight is not null ? mtpHead.EmbedTokensQuantType : _tokenEmbedQuantType,
                tokEmbed, hiddenSize);

            // PrismML Hadamard fold (#435): the MTP head falls back to the trunk's own
            // token_embd.weight whenever the checkpoint ships no nextn.embed_tokens — and on a
            // folded checkpoint (Bonsai 2) that table is in prism.hadamard.inverse_weight_names,
            // i.e. it stores ROTATED rows. EmbedTokens restores the primal basis right after the
            // lookup; this path must do the same or every MTP draft step runs on garbage. The MTP
            // block's own nextn.embed_tokens (when present) is NOT folded, so it stays untouched.
            if (usesTrunkEmbed && _hadamard is { } embRot)
                fixed (float* tokEmbedPtr = tokEmbed)
                    embRot.RotateInverseInPlace(tokEmbedPtr, 1, hiddenSize);

            RmsNorm.Execute(tokEmbed, mtpHead.EnormWeight, eps, eNorm);
            RmsNorm.Execute(state.PendingHidden, mtpHead.HnormWeight, eps, hNorm);

            eNorm.CopyTo(concat);
            hNorm.CopyTo(concat.Slice(hiddenSize));

            fixed (float* concatPtr = concat, curPtr = cur)
                Gemm(mtpHead.EhProjWeight, mtpHead.EhProjQuantType, concatPtr, curPtr,
                     mtpHead.EhProjOutputDim, mtpHead.EhProjInputDim, 1);

            // inpSA: the attention sub-block's residual is the eh_proj output, not the raw input.
            cur.CopyTo(residual);

            // ── Attention sub-block — same gated-QKV math as ForwardFullAttnBody, seqQ=1 ──
            RmsNorm.Execute(cur, mtpHead.Layer.AttnNormWeight, eps, normed);

            fixed (float* normedPtr = normed, qgPtr = qg)
                Gemm(attn.QWeight, attn.QQuantType, normedPtr, qgPtr, attn.QOutputDim, attn.QInputDim, 1);

            for (int h = 0; h < numHeads; h++)
            {
                int qgOff = h * 2 * headDim;
                int hOff = h * headDim;
                qg.Slice(qgOff, headDim).CopyTo(q.Slice(hOff));
                qg.Slice(qgOff + headDim, headDim).CopyTo(gate.Slice(hOff));
            }

            fixed (float* normedPtr = normed, kPtr = k, vPtr = v)
            {
                Gemm(attn.KWeight, attn.KQuantType, normedPtr, kPtr, attn.KOutputDim, attn.KInputDim, 1);
                Gemm(attn.VWeight, attn.VQuantType, normedPtr, vPtr, attn.VOutputDim, attn.VInputDim, 1);
            }

            Mamba3QkNorm.Execute(q, attn.QNormWeight, eps, 1, numHeads, headDim);
            Mamba3QkNorm.Execute(k, attn.KNormWeight, eps, 1, numKvHeads, headDim);

            Span<int> posSpan = stackalloc int[1];
            posSpan[0] = position;
            _rope.Apply(q, k, posSpan, numHeads, numKvHeads, headDim, RoPEType.NeoX);

            // Append this step's K/V into the MTP head's own tiny cache and attend causally over
            // everything drafted so far in this round (NOT the trunk's KV-cache).
            state.StoreKeyRows(step, k, 1);
            state.StoreValueRows(step, v, 1);

            int seqKv = step + 1;
            state.AttendOver(q, attnOut, seqKv, numHeads, /* positionOffset */ step);

            // sigmoid(gate) applied to attention output before O-proj (Qwen3.5/3.6 gated attention).
            for (int i = 0; i < qElems; i++)
                attnOut[i] *= 1f / (1f + MathF.Exp(-gate[i]));

            fixed (float* attnOutPtr = attnOut, curPtr = cur)
                Gemm(attn.OWeight, attn.OQuantType, attnOutPtr, curPtr, attn.OOutputDim, attn.OInputDim, 1);

            Add.Execute(residual, cur, cur); // cur = inpSA + attn_out_projected

            // ── Dense SwiGLU FFN sub-layer ──
            cur.CopyTo(residual); // ffn_residual
            RmsNorm.Execute(cur, mtpHead.Layer.PostAttnNormWeight, eps, normed);

            fixed (float* normedPtr = normed, ffnGatePtr = ffnGate, ffnUpPtr = ffnUp)
            {
                Gemm(mtpHead.Layer.GateWeight, mtpHead.Layer.GateQuantType, normedPtr, ffnGatePtr,
                     mtpHead.Layer.GateOutputDim, mtpHead.Layer.GateInputDim, 1);
                Gemm(mtpHead.Layer.UpWeight, mtpHead.Layer.UpQuantType, normedPtr, ffnUpPtr,
                     mtpHead.Layer.UpOutputDim, mtpHead.Layer.UpInputDim, 1);
            }

            FusedOps.SwiGLU(ffnGate, ffnUp, silu);

            fixed (float* siluPtr = silu, curPtr = cur)
                Gemm(mtpHead.Layer.DownWeight, mtpHead.Layer.DownQuantType, siluPtr, curPtr,
                     mtpHead.Layer.DownOutputDim, mtpHead.Layer.DownInputDim, 1);

            Add.Execute(residual, cur, cur); // cur = ffn_residual + ffn_out

            state.Advance();
            if (!computeLogits)
                return null;   // absorb: the caller seeds the next step from a trunk row

            // ── Shared LM head (falls back to the trunk's output_norm/output.weight when the
            //    GGUF didn't ship head-local nextn.shared_head_* tensors) ──
            float[] headNormWeight = mtpHead.SharedHeadNormWeight ?? _outputNormWeight;
            RmsNorm.Execute(cur, headNormWeight, eps, normedHead);

            // The next chained draft step pairs this step's hidden state with the token it
            // predicts. llama.cpp chains the head's `h_nextn`, i.e. AFTER shared_head_norm — the
            // same post-norm convention as the trunk rows (issue #469).
            normedHead.CopyTo(state.PendingHiddenMutable);

            bool usesTrunkHead = mtpHead.SharedHeadHeadWeight is null;
            nint headWeight = mtpHead.SharedHeadHeadWeight ?? _outputWeight;
            QuantizationType headQt = mtpHead.SharedHeadHeadWeight is not null
                ? mtpHead.SharedHeadHeadQuantType : _outputQuantType;
            int headOutputDim = mtpHead.SharedHeadHeadWeight is not null ? vocabSize : _outputOutputDim;
            int headInputDim = mtpHead.SharedHeadHeadWeight is not null ? hiddenSize : _outputInputDim;

            // PrismML Hadamard fold (#435), the mirror of the embedding case above: falling back
            // to the trunk's own output.weight means falling back to a FOLDED matrix (it is the
            // first entry of prism.hadamard.weight_names), so its input needs the forward rotation
            // exactly as the trunk's own lm_head does. A head-local nextn.shared_head_head is not
            // folded and takes the unrotated input.
            fixed (float* normedHeadPtr = normedHead, logitsPtr = logits)
            {
                float* headInPtr = normedHeadPtr;
                float[]? headRotArr = null;
                try
                {
                    if (usesTrunkHead && _hadamard is { } headRot)
                    {
                        headRotArr = pool.Rent(headInputDim);
                        fixed (float* headRotPtr = headRotArr)
                        {
                            headRot.RotateForward(normedHeadPtr, headRotPtr, 1, headInputDim);
                            Gemm(headWeight, headQt, headRotPtr, logitsPtr, headOutputDim, headInputDim, 1);
                        }
                    }
                    else
                    {
                        Gemm(headWeight, headQt, headInPtr, logitsPtr, headOutputDim, headInputDim, 1);
                    }
                }
                finally
                {
                    if (headRotArr is not null) pool.Return(headRotArr);
                }
            }

            var shape = new TensorShape(1, vocabSize);
            var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
            logits.CopyTo(new Span<float>((void*)result.DataPointer, vocabSize));
            return result;
        }
        finally
        {
            pool.Return(tokEmbedArr);
            pool.Return(eNormArr);
            pool.Return(hNormArr);
            pool.Return(concatArr);
            pool.Return(curArr);
            pool.Return(residualArr);
            pool.Return(normedArr);
            pool.Return(qgArr);
            pool.Return(qArr);
            pool.Return(gateArr);
            pool.Return(kArr);
            pool.Return(vArr);
            pool.Return(attnOutArr);
            pool.Return(ffnGateArr);
            pool.Return(ffnUpArr);
            pool.Return(siluArr);
            pool.Return(normedHeadArr);
            pool.Return(logitsArr);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Gemm(nint weights, QuantizationType qt, float* b, float* c, int m, int k, int n,
                      byte* preQuantizedInput = null)
    {
        // Pool-aware GEMM dispatch — mirrors TransformerModel.Gemm and
        // Qwen3MoeHybridTransformerModel.Gemm. Adds PQ2_0 (Bonsai's ternary quant type) and
        // I2_S arms that the MoE hybrid's own copy of this switch is still missing (tracked
        // separately) — every dense-FFN and GDN/attention projection on Bonsai is PQ2_0, so
        // this arm is on the hot path for every layer, not an edge case.
        switch (qt)
        {
            case QuantizationType.Q2_0:
                MatMul.GemmQ2_0((byte*)weights, b, c, m, k, n, _threadPool);   // upstream ggml Q2_0 x Q8_0, packed (#2074)
                return;
            case QuantizationType.PQ2_0:
                MatMul.GemmPQ2_0((byte*)weights, b, c, m, k, n, _threadPool);
                return;
            case QuantizationType.PTQ1_0:
                MatMul.GemmPTQ1_0((byte*)weights, b, c, m, k, n, _threadPool);
                return;
            case QuantizationType.I2_S:
                MatMul.GemmI2_S((byte*)weights, b, c, m, k, n, _threadPool);
                return;
            case QuantizationType.Q8_0:
                MatMul.GemmQ8_0((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
                return;
            case QuantizationType.Q5_0:
                MatMul.GemmQ5_0((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
                return;
            case QuantizationType.Q2_K:
                MatMul.GemmQ2_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
                return;
            case QuantizationType.Q3_K:
                MatMul.GemmQ3_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
                return;
            case QuantizationType.IQ4_XS:
                MatMul.GemmIQ4_XS((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
                return;
            case QuantizationType.IQ2_XXS:
            case QuantizationType.IQ2_XS:
            case QuantizationType.IQ2_S:
            case QuantizationType.IQ3_XXS:
            case QuantizationType.IQ3_S:
            case QuantizationType.IQ1_M:
            case QuantizationType.IQ1_S:
                MatMul.GemmIQCodebook(qt, (byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
                return;
            case QuantizationType.Q4_K:
                MatMul.GemmQ4_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
                return;
            case QuantizationType.Q5_K:
                MatMul.GemmQ5_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
                return;
            case QuantizationType.Q6_K:
                MatMul.GemmQ6_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
                return;
            case QuantizationType.F32:
                MatMul.GemmF32((float*)weights, b, c, m, k, n, _threadPool);
                return;
            case QuantizationType.F16:
                MatMul.GemmF16(weights, b, c, m, k, n, _threadPool);
                return;
            case QuantizationType.Q4_0:
            case QuantizationType.Q4_1:
            case QuantizationType.Q5_1:
            case QuantizationType.IQ4_NL:
                // Packed x Q8_1 dot instead of dequantize-to-F32 (#489).
                MatMul.GemmLegacyQuantOrDequant((byte*)weights, qt, b, c, m, k, n, _threadPool, preQuantizedInput);
                return;
            default:
                // Shared dequantize-and-dot fallback (#263): decodes each weight row once and
                // reuses it across all n columns instead of re-decoding the matrix per token.
                MatMul.GemmDequantRows((byte*)weights, qt, b, c, m, k, n, pool: null);
                return;
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        // #1927: free this thread's CPU kernel scratch (attention tiles, split-KV partials, Q4_K row-lane tile); an owned pool trims its
        // workers when it is disposed.
        DotLLM.Cpu.Kernels.CpuKernelScratch.Trim(null);
        if (_ownsThreadPool)
            _threadPool?.Dispose();
        _state.Dispose();
        _gdnCache.Dispose();
        Interlocked.Exchange(ref _spareGdnCheckpoint, null)?.Dispose();
        FreeRowSnapshots();
        _dflash?.Dispose();
        if (_dflashHeadScratch != 0) { System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)_dflashHeadScratch); _dflashHeadScratch = 0; }
        _ownedMtpHeadFile?.Dispose();
        GC.SuppressFinalize(this);
    }

    private static float[] DequantizeF32(GgufDataBase dataBase, GgufTensorDescriptor desc, int expectedSize)
    {
        nint ptr = dataBase.Of(desc);
        float[] result = new float[expectedSize];
        Dequantize.ToFloat32(ptr, expectedSize, desc.QuantizationType, result);
        return result;
    }
}
