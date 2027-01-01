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
using DotLLM.Models.Quantization.Mach1;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Qwen3MoeHybrid (<c>qwen35moe</c>) model — Gated DeltaNet recurrence + sparse MoE FFN.
///
/// Each of the 40 layers has:
///   - a token-mixing path: GDN (Gated DeltaNet) or full GQA attention, and
///   - a sparse MoE SwiGLU FFN (always present, all 40 layers).
/// Full-attention layers occur every <see cref="GatedDeltaNetConfig.FullAttnInterval"/> steps
/// (1-indexed), e.g. layers 4, 8, 12, … 40 for interval=4.
/// </summary>
public sealed unsafe partial class Qwen3MoeHybridTransformerModel : IModel, DotLLM.Core.Diagnostics.IResidualModifierHost, DotLLM.Core.Diagnostics.IHiddenStateTapHost
{
    /// <summary>Applies a runtime LoRA adapter (#2108, #2121): routed experts, GDN, attention and the shared expert (<see cref="Qwen3MoeHybridLora"/>); an entry with no hook is refused whole (<see cref="RequireAdapterAcceptable"/>).</summary>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    /// <remarks>#2143: draft-model and prompt-lookup verify / replay carry the adapter; covered by <c>AdapterSpeculationCases</c> (identity under an adapter, drop-the-adapter arm).</remarks>
    public bool SupportsSpeculativeVerifyWithAdapter => true;

    private const int Q8_0BlockBytes = QuantFormat.Q8_0BlockBytes;
    private const int Q8_0GroupSize = QuantFormat.LegacyGroupSize;

    private readonly GgufFile? _gguf; // kept alive; null when built from prebuilt weights
    private readonly Qwen3MoeLayerWeights[] _layers;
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

    private readonly float[] _ropeCosTable;
    private readonly float[] _ropeSinTable;
    private readonly int _ropeDim;

    private readonly Qwen3MoeHybridForwardState _state;
    private readonly GdnStateCache _gdnCache;

    private readonly ComputeThreadPool? _threadPool;
    private readonly bool _ownsThreadPool;

    // NativeMemory.AlignedAlloc allocations this model owns and must free on Dispose.
    // Null for the GGUF path (weights are zero-copy mmap views owned by _gguf) and for
    // BuildFromPrebuiltWeights (caller owns every pointer). Populated by
    // LoadFromMach1Packed, whose weights are all decoded (not mmap-backed) and therefore
    // genuinely owned by this instance.
    private readonly IReadOnlyList<nint>? _ownedMemory;

    // Set for the duration of one Forward(..., ILoraAdapter?) call; consulted only by
    // ForwardMoeBody's MoeSwiGluMlp.ExecuteRoutedFromAssignments call site (per-expert
    // "mlp.experts.{j}.{proj}" hook). Same single-threaded-per-instance lifecycle as
    // TransformerModel._currentAdapter — not reentrant, not thread-safe across concurrent
    // Forward calls on the same instance.
    private ILoraAdapter? _currentAdapter;

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _state.AllocatedBytes + _gdnCache.AllocatedBytes;

    /// <summary>Number of full-attention layers — the matching sparse KV-cache slot count.</summary>
    public int AttentionLayerCount => _attentionLayerCount;

    private Qwen3MoeHybridTransformerModel(
        ModelConfig config,
        GgufFile? gguf,
        Qwen3MoeLayerWeights[] layers,
        float[] outputNormWeight,
        nint tokenEmbedWeight, QuantizationType tokenEmbedQuantType,
        nint outputWeight, QuantizationType outputQuantType, int outputOutputDim, int outputInputDim,
        int[] kvSlotForLayer, int attentionLayerCount,
        float[] ropeCosTable, float[] ropeSinTable, int ropeDim,
        ComputeThreadPool? threadPool, bool ownsPool,
        IReadOnlyList<nint>? ownedMemory = null)
    {
        Config = config;
        _gguf = gguf;
        _layers = layers;
        _taps = new DotLLM.Core.Diagnostics.HiddenStateTapRegistry(layers.Length);
        _outputNormWeight = outputNormWeight;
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
        _ropeCosTable = ropeCosTable;
        _ropeSinTable = ropeSinTable;
        _ropeDim = ropeDim;
        _threadPool = threadPool;
        _ownsThreadPool = ownsPool;
        _ownedMemory = ownedMemory;

        _gdnLayerOrdinal = new int[config.NumLayers];
        int gdnOrdinal = 0;
        for (int i = 0; i < config.NumLayers; i++)
        {
            _gdnLayerOrdinal[i] = _layout.LayerKind[i] == HybridLayerKind.GatedDeltaNet
                ? gdnOrdinal++
                : -1;
        }

        _gdnCache = new GdnStateCache(_gdn, gdnOrdinal);

        // MoE routing scratch is sized to (numExperts + 1) for the cursor histogram and
        // (seqLen × numExpertsPerTok) per-(token,slot) arrays grown lazily by EnsureCapacity.
        // No per-layer weight dequant scratch — the routed path now matmuls the raw GGUF
        // quant view directly via MoeSwiGluMlp.ExecuteRoutedFromAssignments.
        var moe = config.Moe!;
        _state = new Qwen3MoeHybridForwardState(
            hiddenSize: config.HiddenSize,
            vocabSize: config.VocabSize,
            qElems: config.NumAttentionHeads * config.HeadDim,
            kvElems: config.NumKvHeads * config.HeadDim,
            convDim: (2 * _gdn.NKHead + _gdn.NVHead) * _gdn.DState,
            dConv: _gdn.DConv,
            nVHead: _gdn.NVHead,
            nKHead: _gdn.NKHead,
            dState: _gdn.DState,
            moeNumExperts: moe.NumExperts,
            moeNumExpertsPerTok: moe.NumExpertsPerTok);
    }

    /// <summary>
    /// Loads a Qwen3MoeHybrid model from an opened GGUF file (single-threaded).
    /// The <paramref name="gguf"/> must remain alive for the lifetime of the returned model.
    /// </summary>
    /// <param name="gguf">An opened GGUF file.</param>
    /// <param name="config">Model configuration extracted from the file.</param>
    /// <returns>A loaded model.</returns>
    public static Qwen3MoeHybridTransformerModel LoadFromGguf(GgufFile gguf, ModelConfig config)
        => LoadFromGguf(gguf, config, ThreadingConfig.SingleThreaded);

    /// <summary>
    /// Loads a Qwen3MoeHybrid model from an opened GGUF file with threading configuration.
    /// When <paramref name="threading"/> is parallel, creates a <see cref="ComputeThreadPool"/>
    /// owned by this model (disposed with the model). The <paramref name="gguf"/> must remain
    /// alive for the lifetime of the returned model.
    /// </summary>
    /// <param name="gguf">An opened GGUF file.</param>
    /// <param name="config">Model configuration extracted from the file.</param>
    /// <param name="threading">Threading configuration: number of threads, NUMA / P-core pinning, dispatch policy.</param>
    /// <returns>A loaded model.</returns>
    public static Qwen3MoeHybridTransformerModel LoadFromGguf(GgufFile gguf, ModelConfig config, ThreadingConfig threading)
    {
        if (config.Architecture != Architecture.Qwen3MoeHybrid)
            throw new ArgumentException(
                $"Qwen3MoeHybridTransformerModel requires Architecture.Qwen3MoeHybrid, got {config.Architecture}.",
                nameof(config));
        if (config.HybridLayout is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have HybridLayout populated.", nameof(config));
        if (config.GdnConfig is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have GdnConfig populated.", nameof(config));
        if (config.Moe is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have Moe populated.", nameof(config));

        var dataBase = new GgufDataBase(gguf);
        var tensors = gguf.TensorsByName;
        Nvfp4Support.RejectUnappliedScales(tensors, consumedScales: null, "The Qwen3 MoE-hybrid loader"); // #1038
        CloverGgufConventions.LogUnconsumedTensors(config, tensors, "Qwen3MoeHybrid CPU loader"); // #1794
        var layout = config.HybridLayout;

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
                $"Qwen3MoeHybrid rope_dim={ropeDim} must be even for pair-wise rotation.");
        if (ropeDim > config.HeadDim)
            throw new InvalidDataException(
                $"Qwen3MoeHybrid rope_dim={ropeDim} exceeds head_dim={config.HeadDim}.");

        var owned = new List<nint>();
        var layers = new Qwen3MoeLayerWeights[config.NumLayers];
        var kvSlotForLayer = new int[config.NumLayers];
        int attentionLayerCount = 0;
        for (int i = 0; i < config.NumLayers; i++)
        {
            layers[i] = LoadLayer(i, dataBase, tensors, config, owned);
            kvSlotForLayer[i] = layout.LayerKind[i] == HybridLayerKind.Attention
                ? attentionLayerCount++
                : -1;
        }

        float ropeTheta = config.RoPEConfig?.Theta ?? 10000.0f;
        int halfRope = ropeDim / 2;
        var ropeCos = new float[config.MaxSequenceLength * halfRope];
        var ropeSin = new float[config.MaxSequenceLength * halfRope];
        RoPE.PrecomputeFrequencyTable(config.MaxSequenceLength, ropeDim, ropeTheta, ropeCos, ropeSin);

        // MTP head (#1188): null unless the file declares nextn_predict_layers and carries blk.{NumLayers}.nextn.*.
        var mtpHead = LoadMtpHeadIfPresent(dataBase, tensors, config, owned);

        ComputeThreadPool? pool = CreatePool(threading);

        return new Qwen3MoeHybridTransformerModel(
            config, gguf, layers, outputNormWeight,
            embPtr, embDesc.QuantizationType,
            outputPtr, outputQt, outputM, outputK,
            kvSlotForLayer, attentionLayerCount,
            ropeCos, ropeSin, ropeDim,
            pool, ownsPool: pool is not null)
        {
            _mtpHead = mtpHead,
        };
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
    /// Builds a Qwen3MoeHybrid model from caller-owned, pre-dequantised weight pointers — used by
    /// parity tests that construct synthetic weight banks in unmanaged memory directly, bypassing
    /// the GGUF loader. Caller retains ownership of every <see cref="nint"/> pointer (token embed,
    /// output, plus every projection inside <paramref name="layers"/>).
    /// </summary>
    /// <remarks>
    /// Unlike <see cref="LoadFromGguf(GgufFile, ModelConfig)"/> there is no <see cref="GgufFile"/>
    /// to keep alive — the model holds <c>null</c> for the gguf reference. Disposing frees only
    /// the forward scratch and the GDN state cache; weight memory belongs to the caller.
    /// </remarks>
    internal static Qwen3MoeHybridTransformerModel BuildFromPrebuiltWeights(
        ModelConfig config,
        Qwen3MoeLayerWeights[] layers,
        float[] outputNormWeight,
        nint tokenEmbedWeight, QuantizationType tokenEmbedQuantType,
        nint outputWeight, QuantizationType outputQuantType, int outputOutputDim, int outputInputDim)
    {
        if (config.Architecture != Architecture.Qwen3MoeHybrid)
            throw new ArgumentException(
                $"Qwen3MoeHybridTransformerModel requires Architecture.Qwen3MoeHybrid, got {config.Architecture}.",
                nameof(config));
        if (config.HybridLayout is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have HybridLayout populated.", nameof(config));
        if (config.GdnConfig is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have GdnConfig populated.", nameof(config));
        if (config.Moe is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have Moe populated.", nameof(config));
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

        float ropeTheta = config.RoPEConfig?.Theta ?? 10000.0f;
        int halfRope = ropeDim / 2;
        float[] ropeCos, ropeSin;
        if (attentionLayerCount > 0)
        {
            ropeCos = new float[config.MaxSequenceLength * halfRope];
            ropeSin = new float[config.MaxSequenceLength * halfRope];
            RoPE.PrecomputeFrequencyTable(config.MaxSequenceLength, ropeDim, ropeTheta, ropeCos, ropeSin);
        }
        else
        {
            ropeCos = Array.Empty<float>();
            ropeSin = Array.Empty<float>();
        }

        return new Qwen3MoeHybridTransformerModel(
            config, gguf: null, layers, outputNormWeight,
            tokenEmbedWeight, tokenEmbedQuantType,
            outputWeight, outputQuantType, outputOutputDim, outputInputDim,
            kvSlotForLayer, attentionLayerCount,
            ropeCos, ropeSin, ropeDim,
            threadPool: null, ownsPool: false);
    }

    /// <summary>
    /// Loads a Qwen3MoeHybrid model from a Mach-1 additive-codec HF checkpoint's
    /// <c>packed/</c> directory tree (issue #266 Phase B). Decodes every tensor
    /// to dense fp32 via <see cref="Mach1PackedCheckpoint"/> / Phase A's codec
    /// decoders and wires them into the SAME <see cref="Qwen3MoeLayerWeights"/> /
    /// <see cref="GdnTokenMixingWeights"/> / <see cref="Qwen3FullAttnWeights"/> /
    /// <see cref="MoeLayerWeights"/> shapes <see cref="LoadFromGguf(GgufFile, ModelConfig)"/>
    /// populates — the forward pass (<see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IGdnState?, IMtpState?)"/>)
    /// is completely unmodified; this method is a loader-only addition.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Memory.</b> Unlike the GGUF path (zero-copy mmap views), every
    /// tensor here is decoded into a fresh <c>NativeMemory.AlignedAlloc</c>
    /// buffer this instance owns and frees on <see cref="Dispose"/> — there is
    /// no on-disk representation to memory-map (the trellis/RHT codec is not a
    /// simple byte layout). At full 40-layer / 256-expert scale the routed
    /// experts alone are <c>256 * 40 * 3 * 512 * 2048 * 4 bytes ≈ 128 GB</c> —
    /// far beyond a typical workstation's RAM. Per issue #266's "Practical
    /// constraints" section, this method decodes and materializes layers
    /// SEQUENTIALLY (one <see cref="Mach1PackedCheckpoint"/> layer-file open at
    /// a time) but still ends up holding ALL decoded layers resident
    /// simultaneously once the loop completes, because the unmodified forward
    /// pass requires every layer's weights present as plain pointers. Callers
    /// on memory-constrained hardware should load a config with a reduced
    /// <see cref="ModelConfig.NumLayers"/> (see <c>Mach1PackedCheckpointTests</c>
    /// for a truncated-layer-count smoke test) rather than attempt the full
    /// 40-layer checkpoint; full-scale resident-memory avoidance is Phase C's
    /// fused-kernel path, not this one.
    /// </para>
    /// </remarks>
    /// <param name="checkpointRoot">
    /// The checkpoint root directory (containing <c>packed/</c>,
    /// <c>extras.safetensors</c>, <c>config.json</c>).
    /// </param>
    /// <param name="config">
    /// Model configuration extracted via <see cref="DotLLM.Models.SafeTensors.Qwen35MoeConfigExtractor"/>.
    /// </param>
    /// <param name="threading">Threading configuration. Defaults to single-threaded.</param>
    public static Qwen3MoeHybridTransformerModel LoadFromMach1Packed(
        string checkpointRoot, ModelConfig config, ThreadingConfig? threading = null)
    {
        ArgumentNullException.ThrowIfNull(checkpointRoot);
        if (config.Architecture != Architecture.Qwen3MoeHybrid)
            throw new ArgumentException(
                $"Qwen3MoeHybridTransformerModel requires Architecture.Qwen3MoeHybrid, got {config.Architecture}.",
                nameof(config));
        if (config.HybridLayout is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have HybridLayout populated.", nameof(config));
        if (config.GdnConfig is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have GdnConfig populated.", nameof(config));
        if (config.Moe is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have Moe populated.", nameof(config));

        var layout = config.HybridLayout;
        var owned = new List<nint>();

        // Decoding at this scale allocates many GB of NativeMemory across dozens of calls
        // (see the "Memory" remarks above) — an exception partway through (e.g. a shape
        // mismatch on a later layer) must not leak everything decoded so far.
        try
        {
            using var checkpoint = Mach1PackedCheckpoint.Open(checkpointRoot);
            using var extras = Mach1ExtrasReader.Open(checkpointRoot);

            int vh = config.VocabSize, hs = config.HiddenSize;

            nint tokenEmbedWeight = AllocAndDecode(vh * hs, owned, dest => checkpoint.DecodeEmbedding(dest));
            float[] outputNormWeight = extras.ReadF32("model.language_model.norm.weight", hs);
            nint outputWeight = AllocAndDecode(vh * hs, owned, dest => checkpoint.DecodeHead(dest, hs));

            int ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
            if ((ropeDim & 1) != 0)
                throw new InvalidDataException(
                    $"Qwen3MoeHybrid rope_dim={ropeDim} must be even for pair-wise rotation.");
            if (ropeDim > config.HeadDim)
                throw new InvalidDataException(
                    $"Qwen3MoeHybrid rope_dim={ropeDim} exceeds head_dim={config.HeadDim}.");

            var layers = new Qwen3MoeLayerWeights[config.NumLayers];
            var kvSlotForLayer = new int[config.NumLayers];
            int attentionLayerCount = 0;
            for (int i = 0; i < config.NumLayers; i++)
            {
                layers[i] = LoadLayerFromMach1(i, checkpoint, extras, config, owned);
                kvSlotForLayer[i] = layout.LayerKind[i] == HybridLayerKind.Attention
                    ? attentionLayerCount++
                    : -1;
            }

            float ropeTheta = config.RoPEConfig?.Theta ?? 10000.0f;
            int halfRope = ropeDim / 2;
            float[] ropeCos, ropeSin;
            if (attentionLayerCount > 0)
            {
                ropeCos = new float[config.MaxSequenceLength * halfRope];
                ropeSin = new float[config.MaxSequenceLength * halfRope];
                RoPE.PrecomputeFrequencyTable(config.MaxSequenceLength, ropeDim, ropeTheta, ropeCos, ropeSin);
            }
            else
            {
                ropeCos = Array.Empty<float>();
                ropeSin = Array.Empty<float>();
            }

            ComputeThreadPool? pool = CreatePool(threading ?? ThreadingConfig.SingleThreaded);

            return new Qwen3MoeHybridTransformerModel(
                config, gguf: null, layers, outputNormWeight,
                tokenEmbedWeight, QuantizationType.F32,
                outputWeight, QuantizationType.F32, outputOutputDim: vh, outputInputDim: hs,
                kvSlotForLayer, attentionLayerCount,
                ropeCos, ropeSin, ropeDim,
                pool, ownsPool: pool is not null,
                ownedMemory: owned);
        }
        catch
        {
            foreach (nint ptr in owned)
            {
                if (ptr != 0)
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)ptr);
            }
            throw;
        }
    }

    internal static Qwen3MoeLayerWeights LoadLayerFromMach1(
        int layerIdx,
        Mach1PackedCheckpoint checkpoint,
        Mach1ExtrasReader extras,
        ModelConfig config,
        List<nint> owned)
    {
        string prefix = $"model.language_model.layers.{layerIdx}";
        int hiddenSize = config.HiddenSize;
        var layout = config.HybridLayout!;

        float[] attnNormWeight = extras.ReadF32($"{prefix}.input_layernorm.weight", hiddenSize);
        float[] postAttnNormWeight = extras.ReadF32($"{prefix}.post_attention_layernorm.weight", hiddenSize);

        var tokenMixing = layout.LayerKind[layerIdx] switch
        {
            HybridLayerKind.GatedDeltaNet =>
                (gdn: LoadGdnLayerFromMach1(layerIdx, prefix, checkpoint, extras, config, owned), attn: (Qwen3FullAttnWeights?)null),
            HybridLayerKind.Attention =>
                (gdn: (GdnTokenMixingWeights?)null, attn: LoadFullAttnLayerFromMach1(layerIdx, prefix, checkpoint, extras, config, layout.HeadCountKv[layerIdx], owned)),
            _ => throw new InvalidOperationException(
                $"Unexpected HybridLayerKind {layout.LayerKind[layerIdx]} at layer {layerIdx} in Qwen3MoeHybrid."),
        };

        MoeLayerWeights moe = LoadMoeLayerFromMach1(layerIdx, prefix, checkpoint, extras, config, owned);

        return new Qwen3MoeLayerWeights
        {
            AttnNormWeight = attnNormWeight,
            PostAttnNormWeight = postAttnNormWeight,
            Gdn = tokenMixing.gdn,
            FullAttn = tokenMixing.attn,
            Moe = moe,
        };
    }

    /// <summary>
    /// Loads one GDN layer's token-mixing weights from Mach-1-decoded NE-tier
    /// tensors + <c>extras.safetensors</c> scalars. HF tensor names verified
    /// against the real <c>SyzygyResearch/Mach-1-Additive-35B</c> fixture:
    /// <c>linear_attn.in_proj_qkv.weight</c> [2*NKHead*DState+NVHead*DState, hidden],
    /// <c>linear_attn.in_proj_z.weight</c> [NVHead*DState, hidden],
    /// <c>linear_attn.out_proj.weight</c> [hidden, NVHead*DState],
    /// <c>linear_attn.A_log</c>/<c>dt_bias</c>/<c>norm.weight</c> (extras),
    /// <c>linear_attn.conv1d.weight</c> [convDim, 1, dConv] (extras — PyTorch
    /// Conv1d depthwise layout; flattened row-major this is BYTE-IDENTICAL to
    /// <see cref="DotLLM.Cpu.Kernels.Conv1dCausal.Execute"/>'s expected
    /// channel-major <c>[dConv, convDim]</c> layout — element (k,c) at flat
    /// index c*dConv+k either way — so no transpose is needed),
    /// <c>linear_attn.in_proj_a.weight</c>/<c>in_proj_b.weight</c> [NVHead, hidden]
    /// (alpha/beta decay + write-gate projections, extras).
    /// </summary>
    internal static GdnTokenMixingWeights LoadGdnLayerFromMach1(
        int layerIdx,
        string prefix,
        Mach1PackedCheckpoint checkpoint,
        Mach1ExtrasReader extras,
        ModelConfig config,
        List<nint> owned)
    {
        var gdn = config.GdnConfig!.Value;
        int hiddenSize = config.HiddenSize;
        int qkvOut = 2 * gdn.NKHead * gdn.DState + gdn.NVHead * gdn.DState;
        int zOut = gdn.NVHead * gdn.DState;
        int convDim = (2 * gdn.NKHead + gdn.NVHead) * gdn.DState;

        nint qkvWeight = AllocAndDecode(qkvOut * hiddenSize, owned,
            dest => checkpoint.DecodeNeTensor(layerIdx, $"{prefix}.linear_attn.in_proj_qkv.weight", dest));
        nint gateWeight = AllocAndDecode(zOut * hiddenSize, owned,
            dest => checkpoint.DecodeNeTensor(layerIdx, $"{prefix}.linear_attn.in_proj_z.weight", dest));
        nint outWeight = AllocAndDecode(hiddenSize * zOut, owned,
            dest => checkpoint.DecodeNeTensor(layerIdx, $"{prefix}.linear_attn.out_proj.weight", dest));

        float[] a = extras.ReadF32($"{prefix}.linear_attn.A_log", gdn.NVHead);
        float[] dtBias = extras.ReadF32($"{prefix}.linear_attn.dt_bias", gdn.NVHead);
        float[] ssmNormWeight = extras.ReadF32($"{prefix}.linear_attn.norm.weight", gdn.DState);
        // PyTorch depthwise Conv1d weight [convDim, 1, dConv] flattens row-major to the
        // same c*dConv+k layout Conv1dCausal.Execute expects — direct reinterpretation,
        // no transpose (see method doc).
        float[] conv1dWeight = extras.ReadF32($"{prefix}.linear_attn.conv1d.weight", gdn.DConv * convDim);
        float[] conv1dBias = new float[convDim]; // GDN has no conv bias — zeros satisfy Conv1dCausal precondition

        nint alphaWeight = AllocAndDecodeFromExtras(extras, $"{prefix}.linear_attn.in_proj_a.weight", gdn.NVHead * hiddenSize, owned);
        nint betaWeight = AllocAndDecodeFromExtras(extras, $"{prefix}.linear_attn.in_proj_b.weight", gdn.NVHead * hiddenSize, owned);

        return new GdnTokenMixingWeights
        {
            QkvWeight = qkvWeight,
            QkvQuantType = QuantizationType.F32,
            QkvInputDim = hiddenSize,
            QkvOutputDim = qkvOut,

            GateWeight = gateWeight,
            GateQuantType = QuantizationType.F32,
            GateInputDim = hiddenSize,
            GateOutputDim = zOut,

            A = a,

            AlphaWeight = alphaWeight,
            AlphaQuantType = QuantizationType.F32,
            AlphaInputDim = hiddenSize,
            AlphaOutputDim = gdn.NVHead,

            BetaWeight = betaWeight,
            BetaQuantType = QuantizationType.F32,
            BetaInputDim = hiddenSize,
            BetaOutputDim = gdn.NVHead,

            Conv1dWeight = conv1dWeight,
            Conv1dBias = conv1dBias,
            DtBias = dtBias,
            SsmNormWeight = ssmNormWeight,

            OutWeight = outWeight,
            OutQuantType = QuantizationType.F32,
            OutInputDim = zOut,
            OutOutputDim = hiddenSize,
        };
    }

    /// <summary>
    /// Loads one full-attention layer's weights from Mach-1-decoded NE-tier
    /// tensors + <c>extras.safetensors</c> QK-norm. HF tensor names verified
    /// against the real fixture's <c>packed/ne/L03.safetensors</c> (the first
    /// full-attention layer): <c>self_attn.q_proj.weight</c>
    /// [2*numAttentionHeads*headDim, hidden] (Q+Gate fused per head — same
    /// convention llama.cpp's qwen35moe GGUF conversion preserves verbatim),
    /// <c>self_attn.k_proj.weight</c>/<c>v_proj.weight</c> [numKvHeads*headDim, hidden],
    /// <c>self_attn.o_proj.weight</c> [hidden, numAttentionHeads*headDim].
    /// </summary>
    internal static Qwen3FullAttnWeights LoadFullAttnLayerFromMach1(
        int layerIdx,
        string prefix,
        Mach1PackedCheckpoint checkpoint,
        Mach1ExtrasReader extras,
        ModelConfig config,
        int numKvHeads,
        List<nint> owned)
    {
        int hiddenSize = config.HiddenSize;
        int qGateOut = 2 * config.NumAttentionHeads * config.HeadDim;
        int kvOut = numKvHeads * config.HeadDim;
        int oIn = config.NumAttentionHeads * config.HeadDim;

        nint qWeight = AllocAndDecode(qGateOut * hiddenSize, owned,
            dest => checkpoint.DecodeNeTensor(layerIdx, $"{prefix}.self_attn.q_proj.weight", dest));
        nint kWeight = AllocAndDecode(kvOut * hiddenSize, owned,
            dest => checkpoint.DecodeNeTensor(layerIdx, $"{prefix}.self_attn.k_proj.weight", dest));
        nint vWeight = AllocAndDecode(kvOut * hiddenSize, owned,
            dest => checkpoint.DecodeNeTensor(layerIdx, $"{prefix}.self_attn.v_proj.weight", dest));
        nint oWeight = AllocAndDecode(hiddenSize * oIn, owned,
            dest => checkpoint.DecodeNeTensor(layerIdx, $"{prefix}.self_attn.o_proj.weight", dest));

        float[] qNorm = extras.ReadF32($"{prefix}.self_attn.q_norm.weight", config.HeadDim);
        float[] kNorm = extras.ReadF32($"{prefix}.self_attn.k_norm.weight", config.HeadDim);

        return new Qwen3FullAttnWeights
        {
            QWeight = qWeight,
            QQuantType = QuantizationType.F32,
            QInputDim = hiddenSize,
            QOutputDim = qGateOut,

            KWeight = kWeight,
            KQuantType = QuantizationType.F32,
            KInputDim = hiddenSize,
            KOutputDim = kvOut,

            VWeight = vWeight,
            VQuantType = QuantizationType.F32,
            VInputDim = hiddenSize,
            VOutputDim = kvOut,

            OWeight = oWeight,
            OQuantType = QuantizationType.F32,
            OInputDim = oIn,
            OOutputDim = hiddenSize,

            NumKvHeads = numKvHeads,
            QNormWeight = qNorm,
            KNormWeight = kNorm,
        };
    }

    /// <summary>
    /// Loads one layer's sparse MoE FFN from Mach-1-decoded tensors: 256 routed
    /// experts (chunked v3t expert-tier decode, per-expert gate/up/down),
    /// router gate + shared-expert branch (extras/NE tier). Populates the SAME
    /// F32 <see cref="MoeLayerWeights.W1"/>/<see cref="MoeLayerWeights.W2"/>/<see cref="MoeLayerWeights.W3"/>
    /// per-expert pointer banks the CPU <c>MoeSwiGluMlp</c> kernel already
    /// consumes for the GGUF path's non-quantized MoE experts — no forward-pass
    /// changes. See the "Memory" remarks on <see cref="LoadFromMach1Packed"/>:
    /// this is ~3 GB of NativeMemory PER LAYER (256 experts x 3 projections x
    /// 512x2048 fp32), the dominant cost of this loader.
    /// </summary>
    internal static MoeLayerWeights LoadMoeLayerFromMach1(
        int layerIdx,
        string prefix,
        Mach1PackedCheckpoint checkpoint,
        Mach1ExtrasReader extras,
        ModelConfig config,
        List<nint> owned)
    {
        var moe = config.Moe!;
        int hiddenSize = config.HiddenSize;
        int numExperts = moe.NumExperts;
        int moeIntermediate = moe.MoeIntermediateSize;

        float[] router = extras.ReadF32($"{prefix}.mlp.gate.weight", numExperts * hiddenSize);

        var w1 = new nint[numExperts]; // gate_proj [Ie, H]
        var w3 = new nint[numExperts]; // up_proj   [Ie, H]
        var w2 = new nint[numExperts]; // down_proj [H, Ie]
        for (int e = 0; e < numExperts; e++)
        {
            w1[e] = AllocAndDecode(moeIntermediate * hiddenSize, owned,
                dest => checkpoint.DecodeExpertProjection(layerIdx, e, "gate", moeIntermediate, hiddenSize, dest));
            w3[e] = AllocAndDecode(moeIntermediate * hiddenSize, owned,
                dest => checkpoint.DecodeExpertProjection(layerIdx, e, "up", moeIntermediate, hiddenSize, dest));
            w2[e] = AllocAndDecode(hiddenSize * moeIntermediate, owned,
                dest => checkpoint.DecodeExpertProjection(layerIdx, e, "down", hiddenSize, moeIntermediate, dest));
        }

        nint[] sharedGate = Array.Empty<nint>();
        nint[] sharedUp = Array.Empty<nint>();
        nint[] sharedDown = Array.Empty<nint>();
        int sharedIntermediate = 0;
        float[]? sharedExpertGate = null;
        if (moe.SharedExpertIntermediateSize is int sharedI && sharedI > 0)
        {
            sharedIntermediate = sharedI;
            sharedGate = [AllocAndDecode(sharedI * hiddenSize, owned,
                dest => checkpoint.DecodeNeTensor(layerIdx, $"{prefix}.mlp.shared_expert.gate_proj.weight", dest))];
            sharedUp = [AllocAndDecode(sharedI * hiddenSize, owned,
                dest => checkpoint.DecodeNeTensor(layerIdx, $"{prefix}.mlp.shared_expert.up_proj.weight", dest))];
            sharedDown = [AllocAndDecode(hiddenSize * sharedI, owned,
                dest => checkpoint.DecodeNeTensor(layerIdx, $"{prefix}.mlp.shared_expert.down_proj.weight", dest))];

            if (moe.HasSharedExpertGate)
                sharedExpertGate = extras.ReadF32($"{prefix}.mlp.shared_expert_gate.weight", hiddenSize);
        }

        return new MoeLayerWeights(
            gate: router,
            w1: w1, w2: w2, w3: w3,
            numExperts: numExperts,
            numExpertsPerTok: moe.NumExpertsPerTok,
            hiddenSize: hiddenSize,
            intermediateSize: moeIntermediate,
            normTopKProb: moe.NormTopKProb,
            sharedGateProj: sharedGate,
            sharedUpProj: sharedUp,
            sharedDownProj: sharedDown,
            sharedIntermediateSize: sharedIntermediate,
            sharedExpertGate: sharedExpertGate);
    }

    /// <summary>
    /// Allocates a 64-byte-aligned NativeMemory F32 buffer, invokes
    /// <paramref name="decode"/> to fill it, registers it in
    /// <paramref name="owned"/> for the model's <see cref="Dispose"/> to free,
    /// and returns the pointer.
    /// </summary>
    private static unsafe nint AllocAndDecode(int elementCount, List<nint> owned, Action<Span<float>> decode)
    {
        nuint bytes = (nuint)((long)elementCount * sizeof(float));
        nint dst = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc(bytes, 64);
        owned.Add(dst);
        decode(new Span<float>((void*)dst, elementCount));
        return dst;
    }

    /// <summary>
    /// Allocates a 64-byte-aligned NativeMemory F32 buffer and copies an
    /// <c>extras.safetensors</c>-resolved tensor into it (small GDN alpha/beta
    /// projections — kept off the managed heap only for uniformity with the
    /// other GDN projection pointers, which all flow through the same
    /// <c>nint</c> + <see cref="QuantizationType.F32"/> slots).
    /// </summary>
    private static unsafe nint AllocAndDecodeFromExtras(Mach1ExtrasReader extras, string name, int elementCount, List<nint> owned)
    {
        float[] values = extras.ReadF32(name, elementCount);
        nuint bytes = (nuint)((long)elementCount * sizeof(float));
        nint dst = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc(bytes, 64);
        owned.Add(dst);
        values.AsSpan().CopyTo(new Span<float>((void*)dst, elementCount));
        return dst;
    }

    private static Qwen3MoeLayerWeights LoadLayer(
        int layerIdx,
        GgufDataBase dataBase,
        IReadOnlyDictionary<string, GgufTensorDescriptor> tensors,
        ModelConfig config,
        List<nint> owned)
    {
        string prefix = $"blk.{layerIdx}";
        int hiddenSize = config.HiddenSize;
        var layout = config.HybridLayout!;

        var attnNormDesc = tensors[$"{prefix}.attn_norm.weight"];
        float[] attnNormWeight = DequantizeF32(dataBase, attnNormDesc, hiddenSize);

        // qwen35moe uses LLM_TENSOR_ATTN_POST_NORM → "blk.%d.post_attention_norm" for the
        // pre-MoE norm (verified against llama.cpp src/models/qwen35moe.cpp: tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i)).
        // This is *not* the standard "ffn_norm" name used by Qwen2/Qwen3 dense MoE.
        var postAttnNormDesc = tensors[$"{prefix}.post_attention_norm.weight"];
        float[] postAttnNormWeight = DequantizeF32(dataBase, postAttnNormDesc, hiddenSize);

        var tokenMixing = layout.LayerKind[layerIdx] switch
        {
            HybridLayerKind.GatedDeltaNet =>
                (gdn: LoadGdnLayer(prefix, dataBase, tensors, config), attn: (Qwen3FullAttnWeights?)null),
            HybridLayerKind.Attention =>
                (gdn: (GdnTokenMixingWeights?)null, attn: LoadFullAttnLayer(prefix, dataBase, tensors, config, layout.HeadCountKv[layerIdx])),
            _ => throw new InvalidOperationException(
                $"Unexpected HybridLayerKind {layout.LayerKind[layerIdx]} at layer {layerIdx} in Qwen3MoeHybrid."),
        };

        // skipRoutedF32Only: skip the F32 dequant of routed experts (~120 GB at Qwen3.6-35B-A3B
        // scale) while keeping shared-expert F32 (small, ~10 MB per layer). The routed experts'
        // raw quant views are populated; ForwardMoeBody dequantizes them on-demand per layer.
        MoeLayerWeights moe = TransformerWeights.LoadDeepSeekMoeLayer(
            layerIdx, dataBase, tensors, config, owned, skipRoutedF32Only: true);

        return new Qwen3MoeLayerWeights
        {
            AttnNormWeight = attnNormWeight,
            PostAttnNormWeight = postAttnNormWeight,
            Gdn = tokenMixing.gdn,
            FullAttn = tokenMixing.attn,
            Moe = moe,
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
        // #1794: the official Clover GGUF stores the raw A_log under ssm_a; the forward expects qwen35moe's -exp(A_log).
        if (CloverGgufConventions.SsmAIsALog(config, tensors, prefix, a))
            CloverGgufConventions.ALogToSsmA(a);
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

            Preview = CloverGgufConventions.LoadPreviewWeights(config, tensors, prefix, convDim,
                (desc, n) => DequantizeF32(dataBase, desc, n)),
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

        // qwen35moe full-attn: attn_q.weight has output dim 2 * nQ * headDim (Q + Gate fused per head).
        // Verify shape so we don't silently regress if the GGUF naming convention shifts.
        int expectedQGateOut = 2 * config.NumAttentionHeads * config.HeadDim;
        if (q.Shape[1] != expectedQGateOut)
        {
            throw new InvalidDataException(
                $"{prefix}.attn_q.weight has output dim {q.Shape[1]} but qwen35moe expects " +
                $"{expectedQGateOut} = 2 * {config.NumAttentionHeads} * {config.HeadDim} (Q+Gate fused).");
        }

        // QK-norm tensors are required by llama.cpp's qwen35moe loader (no TENSOR_NOT_REQUIRED flag).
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
    /// Optional in-place modifier of the residual stream after each layer (<c>HookPoint.PostLayer</c>), e.g. a ternary residual adapter (#1711).
    /// Same convention as <see cref="TransformerModel"/>: applied after every layer, GDN and attention alike, in every forward. Null costs one
    /// branch per layer. Single-threaded per model instance.
    /// </summary>
    public DotLLM.Core.Diagnostics.IResidualModifier? ResidualModifier { get; set; }

    // ── Hidden-state taps (#1920) ─────────────────────────────────────────────
    private readonly DotLLM.Core.Diagnostics.HiddenStateTapRegistry _taps;
    private int _tapStep;       // forwards that ran with a tap attached
    private int _tapSeqId;      // sequence index reported in samples (ForwardBatch sets it per request)
    private DotLLM.Core.Diagnostics.ForwardAbortInfo _headAbort;   // set when a PreLmHead tap aborts inside RunOutputHead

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
        logits = ForwardCoreTry(tokenIds, ReadOnlySpan<float>.Empty, positions, deviceId, kvCache, null,
                                0, _layers.Length, Span<float>.Empty, null, false, out abort);
        return logits is not null;
    }

    private bool DispatchTap(DotLLM.Core.Diagnostics.HiddenStateTapRegistry.Snapshot taps, DotLLM.Core.Diagnostics.HookPoint point,
                             int layer, float* rows, int rowCount, int rowOffset, ReadOnlySpan<int> positions,
                             out DotLLM.Core.Diagnostics.ForwardAbortInfo abort)
        => taps.Dispatch(point, layer, new ReadOnlySpan<float>(rows, rowCount * Config.HiddenSize), rowCount, rowOffset,
                         Config.HiddenSize, positions, _tapSeqId, _tapStep - 1, out abort);

    private void ApplyResidualModifier(DotLLM.Core.Diagnostics.IResidualModifier modifier, int layer, float* hidden, int seqLen)
    {
        if (modifier.AppliesTo(layer))
            modifier.ModifyResidual(new Span<float>(hidden, seqLen * Config.HiddenSize), layer, seqLen);
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => Forward(tokenIds, positions, deviceId, kvCache: null, gdnState: null);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache)
        => Forward(tokenIds, positions, deviceId, kvCache, gdnState: null);

    /// <summary>
    /// Refuses, before any compute or state change, an adapter that targets a projection this class has no apply site for (#2108, #2121). Routed-expert, GDN,
    /// full-attention and shared-expert projections have a hook; anything else (the router, the shared-expert gate vector, a bare dense FFN name) used to be
    /// skipped silently, which is a partly ignored adapter.
    /// </summary>
    private void ValidateAdapterSites(ILoraAdapter adapter) => RequireAdapterAcceptable(adapter);

    private ILoraAdapter? _validatedAdapter;   // the last adapter that passed validation: the per-forward call is one reference compare

    /// <inheritdoc/>
    /// <remarks>Sites first (no model state needed), then fit against this model's layers / layer kinds / experts / shapes; cached per adapter instance (no per-forward walk or allocation).</remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _validatedAdapter)) return;
        DotLLM.Core.Lora.LoraDora.RequireNone(adapter, nameof(Qwen3MoeHybridTransformerModel));   // #2171
        Qwen3MoeHybridLora.RequireKnownSites(adapter, nameof(Qwen3MoeHybridTransformerModel), modelSitesApplied: true);
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(Qwen3MoeHybridTransformerModel), Config.VocabSize, Config.HiddenSize, ModelSiteSupport.Both);   // #2334: EmbedTokens / RunOutputHead apply them
        var moe = Config.Moe!;
        Qwen3MoeHybridLora.RequireFit(adapter, nameof(Qwen3MoeHybridTransformerModel), Config.NumLayers, Config.HiddenSize,
            layer => moe.IsMoeLayer(layer) ? (moe.NumExperts, moe.MoeIntermediateSize) : (0, 0),
            NonExpertSiteShape, modelSitesApplied: true);
        _validatedAdapter = adapter;
    }

    /// <summary>Base-projection (input, output) dims of a non-expert LoRA site, or null when the layer has no such projection.</summary>
    private (int In, int Out)? NonExpertSiteShape(int layer, string proj)
    {
        var lw = _layers[layer];
        var kind = Qwen3MoeHybridLora.Classify(proj);
        if (kind == Qwen3MoeHybridLora.SiteKind.Router) return lw.Moe.NumExperts > 0 ? (Config.HiddenSize, lw.Moe.NumExperts) : null;
        if (kind == Qwen3MoeHybridLora.SiteKind.SharedGateVector)
            return lw.Moe.HasSharedExpert && lw.Moe.SharedExpertGate is { Length: > 0 } ? (Config.HiddenSize, 1) : null;
        if (kind == Qwen3MoeHybridLora.SiteKind.Shared)
        {
            // One shared expert with its own weights (F32 or raw quant view).
            var m = lw.Moe;
            if (!m.HasSharedExpert || m.NumSharedExperts != 1) return null;
            int sI = m.SharedIntermediateSize;
            return proj == Qwen3MoeHybridLora.SharedDownProj ? (sI, Config.HiddenSize) : (Config.HiddenSize, sI);
        }
        if (lw.Gdn is { } g)
            return proj switch
            {
                "in_proj_qkv" => (g.QkvInputDim, g.QkvOutputDim),
                "in_proj_z" => (g.GateInputDim, g.GateOutputDim),
                "in_proj_a" => (g.AlphaInputDim, g.AlphaOutputDim),
                "in_proj_b" => (g.BetaInputDim, g.BetaOutputDim),
                "out_proj" => (g.OutInputDim, g.OutOutputDim),
                _ => null,
            };
        if (lw.FullAttn is { } a)
            return proj switch
            {
                "q_proj" => (a.QInputDim, a.QOutputDim),
                "k_proj" => (a.KInputDim, a.KOutputDim),
                "v_proj" => (a.VInputDim, a.VOutputDim),
                "o_proj" => (a.OInputDim, a.OOutputDim),
                _ => null,
            };
        return null;
    }

    /// <summary>
    /// LoRA-aware forward. When <paramref name="adapter"/> is non-null, the routed MoE
    /// FFN sub-layer (present on every layer of this architecture) adds the per-expert
    /// LoRA delta for any <c>mlp.experts.{j}.{gate,up,down}_proj</c> entry the adapter
    /// declares — the same hook <see cref="MoeSwiGluMlp.ExecuteRoutedFromAssignments"/>
    /// already exposes for the non-hybrid MoE architectures and Gemma4Moe. When
    /// <paramref name="adapter"/> is null this is byte-equivalent to the 4-arg overload.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Scope (#2121, <see cref="Qwen3MoeHybridLora"/>): the routed experts, the GDN recurrent-mixing projections (qkv/z/a/b/out — see
    /// <see cref="ForwardGdnBody"/>), the full-attention q/k/v/o projections (see <see cref="ForwardFullAttnBody"/>) and the shared expert are
    /// LoRA-adapted. An adapter entry with no hook (the router, the shared-expert gate vector, a bare dense FFN name) or that does not fit the model is REFUSED
    /// up front (<c>ValidateAdapterSites</c>) with the site named: such entries used to be skipped silently, which is a partly ignored adapter. This class deliberately does NOT call <c>adapter.IsCompatible(Config)</c>
    /// (unlike <c>TransformerModel.ValidateAdapterForModel</c>).
    /// Per-expert MoE shape mismatches are still caught — and throw — inside
    /// <c>MoeSwiGluMlp</c>'s own <c>ApplyLoraDelta</c> at the point an entry actually
    /// matches and is about to be applied.
    /// </para>
    /// </remarks>
    /// <param name="tokenIds">Input token IDs for this step.</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for the returned tensor.</param>
    /// <param name="kvCache">Optional per-seq KV-cache for the GQA layers.</param>
    /// <param name="adapter">Optional LoRA adapter. See remarks for the supported scope.</param>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
    {
        if (adapter is null)
            return Forward(tokenIds, positions, deviceId, kvCache, gdnState: null);

        ValidateAdapterSites(adapter);
        _currentAdapter = adapter;
        try
        {
            return Forward(tokenIds, positions, deviceId, kvCache, gdnState: null);
        }
        finally
        {
            _currentAdapter = null;
        }
    }

    /// <summary>
    /// Runs a forward pass with optional KV-cache (for the GQA layers) and optional
    /// per-sequence GDN recurrent state (for the GDN layers). When
    /// <paramref name="gdnState"/> is <see langword="null"/>, falls back to the
    /// model-owned default cache — safe only for single-sequence dispatch from a
    /// freshly-constructed model. Multi-seq batched dispatch must supply a fresh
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
    /// Optional MTP state (#1188): when a <see cref="CpuMtpState"/> on a model with a head, the post-final-norm rows are captured and the
    /// batch is absorbed into the head's KV. Logits are unaffected.
    /// </param>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, IGdnState? gdnState, IMtpState? mtpState = null)
        => ForwardCore(tokenIds, ReadOnlySpan<float>.Empty, positions, deviceId, kvCache, gdnState,
                       firstLayer: 0, layerCount: _layers.Length, hiddenOut: Span<float>.Empty, mtpState)!;

    /// <summary>
    /// Hint-aware forward (#1485): with <paramref name="lastTokenLogitsOnly"/> and more than one token, the LM head runs over the last
    /// row only and the result is <c>[1, vocab]</c>; every position is still processed and MTP capture still sees every row.
    /// </summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, bool lastTokenLogitsOnly)
        => ForwardCore(tokenIds, ReadOnlySpan<float>.Empty, positions, deviceId, kvCache, null,
                       firstLayer: 0, layerCount: _layers.Length, hiddenOut: Span<float>.Empty, null, lastTokenLogitsOnly)!;

    /// <summary>Hint-aware forward with an MTP state (#1485); see the overload above.</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState,
                           bool lastTokenLogitsOnly)
    {
        if (adapter is null)
            return ForwardCore(tokenIds, ReadOnlySpan<float>.Empty, positions, deviceId, kvCache, null,
                               firstLayer: 0, layerCount: _layers.Length, hiddenOut: Span<float>.Empty, mtpState, lastTokenLogitsOnly)!;
        ValidateAdapterSites(adapter);
        _currentAdapter = adapter;
        try
        {
            return ForwardCore(tokenIds, ReadOnlySpan<float>.Empty, positions, deviceId, kvCache, null,
                               firstLayer: 0, layerCount: _layers.Length, hiddenOut: Span<float>.Empty, mtpState, lastTokenLogitsOnly)!;
        }
        finally { _currentAdapter = null; }
    }

    /// <summary>
    /// Runs a contiguous window of this model's layers standalone, entering from token ids
    /// (<paramref name="firstLayer"/> is 0) or from a boundary hidden state, and leaving the
    /// residual stream at the window's far edge.
    /// </summary>
    /// <remarks>
    /// <para>This is the layer-cycling entry point (issue #395): the same trunk loop the whole-model
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IGdnState?, IMtpState?)"/> runs,
    /// restricted to <c>[firstLayer, firstLayer + layerCount)</c>, with no output norm and no LM
    /// head. Apply those separately with <see cref="ApplyOutputHead"/>.</para>
    /// <para><b>GDN state stays globally indexed.</b> Each Gated-DeltaNet layer addresses its
    /// recurrent slot through the constructor-built <c>_gdnLayerOrdinal</c> table, which is keyed by
    /// <em>absolute</em> layer index. A window therefore reads and writes exactly the slots that
    /// layer would touch in a whole-model run — re-deriving the ordinal by counting from the window
    /// start would silently shift every GDN layer onto the wrong slot and produce a plausible wrong
    /// number rather than an exception.</para>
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
    /// <exception cref="ArgumentOutOfRangeException">The window falls outside the layer range.</exception>
    /// <exception cref="ArgumentException">A required span is empty or wrongly sized.</exception>
    internal void ForwardLayerWindow(
        ReadOnlySpan<int> tokenIds, ReadOnlySpan<float> hiddenIn, ReadOnlySpan<int> positions,
        int firstLayer, int layerCount, Span<float> hiddenOut)
    {
        if (hiddenOut.IsEmpty)
            throw new ArgumentException("hiddenOut must be sized [seqLen, HiddenSize].", nameof(hiddenOut));

        ForwardCore(tokenIds, hiddenIn, positions, deviceId: -1, kvCache: null, gdnState: null,
                    firstLayer, layerCount, hiddenOut);
    }

    /// <summary>Applies the final output norm + LM head to a post-trunk hidden state, all rows.</summary>
    /// <param name="hidden">Row-major <c>[seqLen, HiddenSize]</c> hidden state leaving the last layer.</param>
    /// <param name="seqLen">Number of rows in <paramref name="hidden"/>.</param>
    /// <param name="deviceId">Target device for the returned tensor.</param>
    /// <returns>A caller-owned <c>[seqLen, VocabSize]</c> FP32 logits tensor.</returns>
    /// <remarks>
    /// Shares <c>RunOutputHead</c> with the whole-model forward, so a cycled result is numerically
    /// identical to the un-cycled one rather than merely close.
    /// </remarks>
    internal ITensor ApplyOutputHead(ReadOnlySpan<float> hidden, int seqLen, int deviceId)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(seqLen);
        int hiddenSize = Config.HiddenSize;
        if (hidden.Length < (long)seqLen * hiddenSize)
            throw new ArgumentException(
                $"hidden must hold {seqLen}x{hiddenSize} floats; got {hidden.Length}.", nameof(hidden));

        _state.EnsureCapacity(seqLen);
        hidden[..(seqLen * hiddenSize)].CopyTo(new Span<float>((float*)_state.HiddenState, seqLen * hiddenSize));
        return RunOutputHead(seqLen, deviceId)!;
    }

    /// <summary>
    /// Final output norm (in place over <c>_state.HiddenState</c>) + LM-head GEMM, materialised into
    /// a freshly-allocated caller-owned logits tensor.
    /// </summary>
    private ITensor? RunOutputHead(
        int seqLen, int deviceId,
        ReadOnlySpan<int> tokenIds = default, ReadOnlySpan<int> positions = default, IMtpState? mtpState = null,
        bool lastRowOnly = false, DotLLM.Core.Diagnostics.HiddenStateTapRegistry.Snapshot? taps = null)
    {
        int hiddenSize = Config.HiddenSize;
        int vocabSize = Config.VocabSize;
        float eps = Config.NormEpsilon;
        float* hidden = (float*)_state.HiddenState;

        // MTP capture reads every post-final-norm row, so only a head without capture may skip the other rows (#1485).
        bool captureMtp = _mtpHead is not null && mtpState is CpuMtpState;
        // PreLmHead + TapRows.All means every trunk row of the forward on every backend (#1920 M-1), even when the head projects only the
        // last one: such a tap forces the all-row norm (only while attached).
        bool tapAllPre = taps is not null && taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1)
                         && taps.WantsAllRows(DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1);
        int firstNorm = lastRowOnly && !captureMtp && !tapAllPre ? seqLen - 1 : 0;
        int headRows = lastRowOnly ? 1 : seqLen;
        float* headIn = hidden + (long)(seqLen - headRows) * hiddenSize;

        // Final output norm + logit projection.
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
                            hidden + (long)(seqLen - preRows) * hiddenSize, preRows, seqLen - preRows, positions, out _headAbort))
            return null;

        // The GEMM writes straight into the caller-owned result: no model-state logits buffer, no rows*V*4 copy (#1485).
        var result = UnmanagedTensor.Allocate(new TensorShape(headRows, vocabSize), DType.Float32, deviceId);
        float* logits = (float*)result.DataPointer;
        Gemm(_outputWeight, _outputQuantType, headIn, logits,
             _outputOutputDim, _outputInputDim, headRows, preQuantizedInput: null);
        // LM-head LoRA (#2334): the final-normed rows the head projected (full or last-row-only), added to the raw logits.
        if (_currentAdapter is not null)
            ModelSiteLora.ApplyHead(_currentAdapter, headIn, logits, headRows, hiddenSize, vocabSize, _threadPool);

        if (TensorDump.Enabled)
            TensorDump.Dump2D("result_output", logits, headRows, vocabSize);

        // hidden still holds the post-final-norm rows (llama.cpp's h_nextn) the MTP head pairs with.
        if (_mtpHead is not null && mtpState is CpuMtpState mtp)
            CaptureAndAbsorbMtp(mtp, hidden, tokenIds, positions);

        return result;
    }

    /// <summary>
    /// The single trunk implementation behind every forward on this class: embed (or resume from a
    /// boundary hidden state), run layers <c>[firstLayer, firstLayer + layerCount)</c>, then either
    /// export the residual stream (<paramref name="hiddenOut"/> non-empty, returns
    /// <see langword="null"/>) or run the output head.
    /// </summary>
    private ITensor? ForwardCore(
        ReadOnlySpan<int> tokenIds, ReadOnlySpan<float> hiddenIn, ReadOnlySpan<int> positions,
        int deviceId, IKvCache? kvCache, IGdnState? gdnState,
        int firstLayer, int layerCount, Span<float> hiddenOut, IMtpState? mtpState = null,
        bool lastTokenLogitsOnly = false)
    {
        var result = ForwardCoreTry(tokenIds, hiddenIn, positions, deviceId, kvCache, gdnState,
                                    firstLayer, layerCount, hiddenOut, mtpState, lastTokenLogitsOnly, out var abort);
        if (result is null && hiddenOut.IsEmpty)
            throw new DotLLM.Core.Diagnostics.ForwardAbortedException(abort);
        return result;
    }

    /// <summary>
    /// <see cref="ForwardCore"/> without the exception: null with <paramref name="abort"/> when an abortable hidden-state tap aborted
    /// the pass (KV and GDN state already restored). A layer window (hiddenIn / hiddenOut) never carries taps.
    /// </summary>
    private ITensor? ForwardCoreTry(
        ReadOnlySpan<int> tokenIds, ReadOnlySpan<float> hiddenIn, ReadOnlySpan<int> positions,
        int deviceId, IKvCache? kvCache, IGdnState? gdnState,
        int firstLayer, int layerCount, Span<float> hiddenOut, IMtpState? mtpState,
        bool lastTokenLogitsOnly, out DotLLM.Core.Diagnostics.ForwardAbortInfo abort)
    {
        var taps = hiddenIn.IsEmpty && hiddenOut.IsEmpty ? _taps.Current : null;
        if (taps is null)
            return ForwardTrunk(tokenIds, hiddenIn, positions, deviceId, kvCache, gdnState, firstLayer, layerCount, hiddenOut,
                                mtpState, lastTokenLogitsOnly, null, out abort);

        DotLLM.Core.Diagnostics.HiddenStateTapRegistry.PathCounters.AddTapForward();
        _tapStep++;
        bool abortable = taps.HasAbortable;
        int kvEntry = kvCache?.CurrentLength ?? -1;   // every tapped forward records it (free): a throwing callback must not leave KV half-advanced
        if (abortable)
        {
            // Abortable: an abort must leave the model exactly as it was at entry. MTP state is updated after the trunk and is not
            // checkpointed, so that combination is refused rather than corrupted (a read-only tap with MTP is fine on every backend).
            if (mtpState is not null)
                throw new NotSupportedException("An abortable hidden-state tap cannot be combined with an MTP state on this forward.");
            kvEntry = DotLLM.Core.Diagnostics.AbortableTapKvGuard.Checkpoint(kvCache, positions);
        }
        GdnStateCache target = gdnState as GdnStateCache ?? _gdnCache;
        // Entry checkpoint: always for an abortable tap; for a read-only tap too (a throwing callback must leave recurrent state
        // consistent with the rolled-back KV), except with an MTP state (not covered by a checkpoint).
        PooledGdnCheckpoint? checkpoint = abortable || mtpState is null ? TakeGdnCheckpoint(target) : null;
        if (abortable) DotLLM.Core.Diagnostics.HiddenStateTapRegistry.PathCounters.AddAbortCheckpoint();
        try
        {
            var result = ForwardTrunk(tokenIds, hiddenIn, positions, deviceId, kvCache, gdnState, firstLayer, layerCount, hiddenOut,
                                      mtpState, lastTokenLogitsOnly, taps, out abort);
            if (result is null)
            {
                if (kvCache is not null) kvCache.Rollback(kvEntry);
                checkpoint?.Snapshot.CopyTo(target);
                DotLLM.Core.Diagnostics.HiddenStateTapRegistry.PathCounters.AddAbortedForward();
            }
            return result;
        }
        catch
        {
            if (kvCache is not null && kvEntry >= 0 && kvCache.CurrentLength > kvEntry)
            {
                try { kvCache.Rollback(kvEntry); }
                catch (Exception ex) when (ex is NotSupportedException or InvalidOperationException) { /* windowed read-only cache: best effort */ }
            }
            checkpoint?.Snapshot.CopyTo(target);
            throw;
        }
        finally { checkpoint?.Dispose(); }
    }

    [SkipLocalsInit]
    private ITensor? ForwardTrunk(
        ReadOnlySpan<int> tokenIds, ReadOnlySpan<float> hiddenIn, ReadOnlySpan<int> positions,
        int deviceId, IKvCache? kvCache, IGdnState? gdnState,
        int firstLayer, int layerCount, Span<float> hiddenOut, IMtpState? mtpState,
        bool lastTokenLogitsOnly, DotLLM.Core.Diagnostics.HiddenStateTapRegistry.Snapshot? taps,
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
                $"Qwen3MoeHybridTransformerModel requires a CPU GdnStateCache; got {gdnState.GetType().Name}.",
                nameof(gdnState));
        }

        // A window that starts above layer 0 carries no token ids at all, so the row count is
        // defined by `positions` — the one input every entry mode supplies.
        int seqLen = positions.Length;
        if (seqLen == 0)
            throw new ArgumentException("positions must be non-empty.", nameof(positions));
        if (hiddenIn.IsEmpty && seqLen != tokenIds.Length)
            throw new ArgumentException("tokenIds and positions must have equal, non-zero length.");

        int hiddenSize = Config.HiddenSize;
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

        ArgumentOutOfRangeException.ThrowIfNegative(firstLayer);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(layerCount);
        if (firstLayer + layerCount > _layers.Length)
            throw new ArgumentOutOfRangeException(nameof(layerCount),
                $"Layer window [{firstLayer}..{firstLayer + layerCount}) falls outside the " +
                $"{_layers.Length}-layer trunk.");

        long stateElems = (long)seqLen * hiddenSize;
        if (!hiddenIn.IsEmpty && hiddenIn.Length < stateElems)
            throw new ArgumentException(
                $"hiddenIn must hold {seqLen}x{hiddenSize} floats; got {hiddenIn.Length}.", nameof(hiddenIn));
        if (!hiddenOut.IsEmpty && hiddenOut.Length < stateElems)
            throw new ArgumentException(
                $"hiddenOut must hold {seqLen}x{hiddenSize} floats; got {hiddenOut.Length}.", nameof(hiddenOut));

        // Argument checks come first (#2539 review): a refused forward leaves the model-owned state as it was.
        // #1786: a token-id forward that starts at position 0 on the model-owned state is a new sequence (with or without a KV cache, #2531), so it must not inherit the
        // previous prompt's model-owned recurrent state. Layer windows (non-empty hiddenOut) are excluded: a window above
        // layer 0 also starts at position 0 and must keep the state its predecessor wrote; those callers reset explicitly.
        if (gdnState is null && positions[0] == 0 && firstLayer == 0 && hiddenOut.IsEmpty)
            ResetSequenceState();

        _state.EnsureCapacity(seqLen);

        // Adaptive dispatch mode: spin-wait for decode (short, frequent dispatches),
        // event-based for prefill (long dispatches where kernel transition cost is negligible).
        _threadPool?.SetDispatchMode(seqLen == 1 ? DispatchMode.SpinWait : DispatchMode.EventBased);

        float* hidden = (float*)_state.HiddenState;
        float* residual = (float*)_state.Residual;
        float* normOut = (float*)_state.NormOutput;
        byte* inputQ8Scratch = (byte*)_state.InputQ8Scratch;
        float* qAttn = (float*)_state.QScratch;
        float* kAttn = (float*)_state.KScratch;
        float* vAttn = (float*)_state.VScratch;
        float* attnOut = (float*)_state.AttnOutput;

        // Entry: either the embedding table (window starts at layer 0) or a caller-supplied
        // boundary residual stream saved by the preceding layer window.
        if (hiddenIn.IsEmpty)
        {
            EmbedTokens(tokenIds, hidden, hiddenSize);

            if (TensorDump.Enabled)
                TensorDump.Dump2D("token_embd", hidden, seqLen, hiddenSize);
        }
        else
        {
            hiddenIn[..(int)stateElems].CopyTo(new Span<float>(hidden, (int)stateElems));
        }

        if (taps is not null && taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PostEmbedding, -1)
            && !DispatchTap(taps, DotLLM.Core.Diagnostics.HookPoint.PostEmbedding, -1, hidden, seqLen, 0, positions, out abort))
            return null;

        var kinds = _layout.LayerKind;
        var residualModifier = ResidualModifier;
        int endLayer = firstLayer + layerCount;
        for (int layer = firstLayer; layer < endLayer; layer++)
        {
            var lw = _layers[layer];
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
            if (DotLLM.Cpu.ActivationRangeProbe.On) DotLLM.Cpu.ActivationRangeProbe.Record(layer, "attn_in", normOut, (long)seqLen * hiddenSize);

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
            // ── MoE FFN sub-layer ─────────────────────────────────────────────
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
            if (DotLLM.Cpu.ActivationRangeProbe.On)
            {
                DotLLM.Cpu.ActivationRangeProbe.Record(layer, "resid_mid", hidden, (long)seqLen * hiddenSize);
                DotLLM.Cpu.ActivationRangeProbe.Record(layer, "ffn_in", normOut, (long)seqLen * hiddenSize);
            }

            ForwardMoeBody(lw.Moe, layer, seqLen, hiddenSize, normOut);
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
            // PostLayer residual modifier (#1711): after layer L's output (absolute layer index, also inside a layer window).
            if (residualModifier is not null)
                ApplyResidualModifier(residualModifier, layer, hidden, seqLen);
            if (taps is not null && taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PostLayer, layer)
                && !DispatchTap(taps, DotLLM.Core.Diagnostics.HookPoint.PostLayer, layer, hidden, seqLen, 0, positions, out abort))
                return null;
            if (TensorDump.Enabled)
                TensorDump.Dump2D($"blk.{layer}.l_out", hidden, seqLen, hiddenSize);
            if (DotLLM.Cpu.ActivationRangeProbe.On)
            {
                DotLLM.Cpu.ActivationRangeProbe.Record(layer, "ffn_out", normOut, (long)seqLen * hiddenSize);
                DotLLM.Cpu.ActivationRangeProbe.Record(layer, "resid_out", hidden, (long)seqLen * hiddenSize);
            }
        }

        if (taps is not null && taps.Wants(DotLLM.Core.Diagnostics.HookPoint.PreFinalNorm, -1)
            && !DispatchTap(taps, DotLLM.Core.Diagnostics.HookPoint.PreFinalNorm, -1, hidden, seqLen, 0, positions, out abort))
            return null;

        // Window mode: hand back the residual stream leaving the last executed layer and stop
        // short of the head — the caller either feeds it to the next window or, after the last
        // window, to ApplyOutputHead.
        if (!hiddenOut.IsEmpty)
        {
            new ReadOnlySpan<float>(hidden, (int)stateElems).CopyTo(hiddenOut[..(int)stateElems]);
            return null;
        }

        var logits = RunOutputHead(seqLen, deviceId, tokenIds, positions, mtpState,
            lastRowOnly: lastTokenLogitsOnly && seqLen > 1, taps);
        if (logits is null) abort = _headAbort;
        return logits;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Re-zeroes the model-owned Gated-DeltaNet cache used by every forward that does not carry a
    /// caller-supplied <see cref="IGdnState"/>. Callers that treat each forward as an independent
    /// sequence (perplexity windows) must call this between sequences — see issue #261.
    /// </remarks>
    public void ResetSequenceState() => _gdnCache.Reset();

    /// <inheritdoc/>
    public bool RequiresPerSequenceState => true;

    /// <inheritdoc/>
    public bool SupportsThreadedSequenceState => true;

    /// <inheritdoc/>
    public IRecurrentSequenceState? CreateSequenceState() => new GdnStateCache(_gdn, _gdnCache.NumGdnLayers);

    /// <summary>
    /// Per-sequence loop over <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IGdnState?, IMtpState?)"/>
    /// — threads each request's GDN state through to the GDN scan, so multi-seq batched
    /// dispatch is safe as long as every request supplies a fresh
    /// <see cref="GdnStateCache"/>. The default <see cref="IModel.ForwardBatch"/> would
    /// silently corrupt state across sequences because it ignores
    /// <see cref="SequenceForwardRequest.GdnState"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The single-request <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, ILoraAdapter?)"/>
    /// overload now supports per-expert MoE LoRA (see its remarks for scope), but batched
    /// dispatch through this method applies each request's own <see cref="SequenceForwardRequest.Adapter"/>
    /// (#2143; it used to refuse one): every adapter is validated before any compute and the
    /// loop below sets it around that request's forward only. Per-seq fusion across the GDN scan + MoE
    /// routing is not viable (the scan is per-token recurrent and the MoE routing mask is
    /// per-token); this override simply loops Forward, trading the per-iter
    /// dispatch-overhead amortisation for correctness.
    /// </para>
    /// </remarks>
    public IReadOnlyList<ITensor> ForwardBatch(
        IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0) return Array.Empty<ITensor>();

        // #2143: each request runs with its OWN adapter (or none): validated for every request before any compute, applied around that
        // request's forward only, so a mixed batch (adapter A, adapter B, none) never lets one request's adapter reach another.
        for (int i = 0; i < requests.Count; i++)
            if (requests[i].Adapter is { } a) ValidateAdapterSites(a);

        DotLLM.Core.Diagnostics.AbortableTapKvGuard.RefuseAbortableBatch(_taps.Current);
        var results = new ITensor[requests.Count];
        int done = 0;
        try
        {
            for (int i = 0; i < requests.Count; i++)
            {
                var r = requests[i];
                _tapSeqId = i;
                _currentAdapter = r.Adapter;
                try
                {
                    results[i] = ForwardCore(r.TokenIds.Span, ReadOnlySpan<float>.Empty, r.Positions.Span, deviceId, r.KvCache, r.GdnState,
                        firstLayer: 0, layerCount: _layers.Length, hiddenOut: Span<float>.Empty, null, r.LastTokenLogitsOnly)!;
                }
                finally { _currentAdapter = null; }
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
    /// Advances the per-layer GDN conv and associative-memory state in place. The body is the shared
    /// <see cref="GdnTokenMixer"/> (Qwen3.5 uses the SiLU output gate); this wrapper only binds the model's scratch and GEMM dispatch.
    /// </summary>
    /// <remarks>
    /// Operation order (confirmed from llama.cpp <c>qwen35moe.cpp</c>): project <c>attn_qkv</c>, <c>attn_gate</c>, <c>ssm_alpha</c>,
    /// <c>ssm_beta</c>; sigmoid(beta) and decay <c>g = exp(softplus(alpha + dt_bias) x A)</c>; causal conv + SiLU; Q/K/V split and
    /// L2-normalised Q/K; delta-rule scan; per-head <c>RMSNorm(out, ssm_norm_weight) x silu(z)</c>; <c>ssm_out</c> back into
    /// <paramref name="normOut"/>.
    /// </remarks>
    private void ForwardGdnBody(
        GdnTokenMixingWeights gdnW, int absoluteLayerIdx, int seqLen,
        int hiddenSize, float* normOut, float eps, GdnStateCache gdnCache)
    {
        int nV = _gdn.NVHead, nK = _gdn.NKHead, dS = _gdn.DState, dC = _gdn.DConv;
        int convDim = (2 * nK + nV) * dS, vDim = nV * dS, kDim = nK * dS, T = seqLen;
        var scratch = new GdnMixerScratch(
            new Span<float>((float*)_state.GdnQkvBuf, T * convDim), new Span<float>((float*)_state.GdnZBuf, T * vDim),
            new Span<float>((float*)_state.GdnAlphaBuf, T * nV), new Span<float>((float*)_state.GdnBetaBuf, T * nV),
            new Span<float>((float*)_state.GdnConvInput, (dC - 1 + T) * convDim), new Span<float>((float*)_state.GdnQBuf, T * kDim),
            new Span<float>((float*)_state.GdnKBuf, T * kDim), new Span<float>((float*)_state.GdnVBuf, T * vDim),
            new Span<float>((float*)_state.GdnOut, T * vDim));
        _gdnLoraLayer = absoluteLayerIdx;
        GdnTokenMixer.Forward(gdnW, _gdn, absoluteLayerIdx, _gdnLayerOrdinal[absoluteLayerIdx], T, hiddenSize, eps, GdnOutputGate.SiLu,
                              new ReadOnlySpan<float>(normOut, T * hiddenSize), new Span<float>(normOut, T * hiddenSize),
                              _gdnGemm ??= GdnGemmAdapter, scratch, gdnCache);
    }

    private GdnGemm? _gdnGemm;

    private void GdnGemmAdapter(GdnProjection projection, nint weight, QuantizationType qt, ReadOnlySpan<float> input, Span<float> output, int outDim, int inDim, int seqLen)
    {
        fixed (float* b = input)
        fixed (float* c = output)
        {
            Gemm(weight, qt, b, c, outDim, inDim, seqLen, preQuantizedInput: null);
            // #2121: the delta joins the projection output; for out_proj the input is the gated scan output and the output is the (aliased) normOut.
            if (_currentAdapter is not null)
                ApplyLora(_gdnLoraLayer, projection switch
                {
                    GdnProjection.Qkv => "in_proj_qkv", GdnProjection.Gate => "in_proj_z", GdnProjection.Alpha => "in_proj_a",
                    GdnProjection.Beta => "in_proj_b", _ => "out_proj",
                }, b, c, seqLen, inDim, outDim);
        }
    }

    private int _gdnLoraLayer;

    /// <summary>Adds the active adapter's delta for (<paramref name="layer"/>, <paramref name="proj"/>) to <paramref name="y"/> when it targets that site (#2121); a scale of 0 leaves <paramref name="y"/> untouched.</summary>
    private void ApplyLora(int layer, string proj, float* x, float* y, int seqLen, int inDim, int outDim)
    {
        var a = _currentAdapter;
        if (a is null || a.Alpha == 0f) return;
        LoraProjection.Apply(a, layer, proj, x, y, seqLen, inDim, outDim, _threadPool);
    }

    /// <summary>
    /// Full GQA attention forward (qwen35moe variant). Reads pre-normed activations from
    /// <paramref name="normOut"/> and writes the gated output projection back to the same buffer.
    /// </summary>
    /// <remarks>
    /// Operation order (verified against llama.cpp <c>build_layer_attn</c> in qwen35moe.cpp):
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
        int numHeads, int numKvHeads, int headDim, IKvCache? kvCache, bool bidirectionalBlock = false)
    {
        int qElems = numHeads * headDim;
        int qgElems = 2 * qElems;
        float* qgBuf = (float*)_state.QGateScratch;
        float* gate = (float*)_state.GateScratch;

        // 1. Fused Q+Gate projection.
        Gemm(attn.QWeight, attn.QQuantType, normOut, qgBuf, attn.QOutputDim, attn.QInputDim, seqLen, preQuantizedInput: null);
        ApplyLora(layer, "q_proj", normOut, qgBuf, seqLen, attn.QInputDim, attn.QOutputDim);   // #2121: on the FUSED [q | gate] output, before the de-interleave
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
        Gemm(attn.KWeight, attn.KQuantType, normOut, k, attn.KOutputDim, attn.KInputDim, seqLen, preQuantizedInput: null);
        Gemm(attn.VWeight, attn.VQuantType, normOut, v, attn.VOutputDim, attn.VInputDim, seqLen, preQuantizedInput: null);
        ApplyLora(layer, "k_proj", normOut, k, seqLen, attn.KInputDim, attn.KOutputDim);   // #2121: before QK-norm / RoPE, as the base k
        ApplyLora(layer, "v_proj", normOut, v, seqLen, attn.VInputDim, attn.VOutputDim);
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
        //    NOTE: qwen35moe uses mRoPE with sections [11,11,10,0] and mrope_interleaved=true. For text-only
        //    inference (positions identical across all 4 axes), this collapses to single-axis RoPE.
        //    Pair pattern is NeoX (HuggingFace rotate_half) — verified by the synthetic CPU↔CUDA parity
        //    fixture in tests/DotLLM.Tests.Unit/Cuda/CudaQwen3MoeHybridParityTests.cs.
        int kvStride = numKvHeads * headDim;
        RoPE.Execute(
            new Span<float>(q, seqLen * qElems),
            new Span<float>(k, seqLen * kvStride),
            positions,
            numHeads, numKvHeads, headDim, _ropeDim,
            _ropeCosTable, _ropeSinTable, RoPEType.NeoX);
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
            var cachedK = kvCache.GetKeysRef(kvSlot);
            var cachedV = kvCache.GetValuesRef(kvSlot);

            if (bidirectionalBlock)
                // Clover block preview (#1815): every block query sees the whole prefix and the whole block.
                Attention.Execute(q, (float*)cachedK.DataPointer, (float*)cachedV.DataPointer, attnOut,
                    seqLen, seqKv, numHeads, numKvHeads, headDim, positions[0], 1.0f / MathF.Sqrt(headDim), pool: null,
                    slidingWindowSize: null, maskMode: AttentionMaskMode.Bidirectional);
            else
                Attention.Execute(q, (float*)cachedK.DataPointer, (float*)cachedV.DataPointer, attnOut,
                    seqLen, seqKv, numHeads, numKvHeads, headDim, positions[0], pool: null,
                    slidingWindowSize: null);
        }
        else if (bidirectionalBlock)
        {
            Attention.Execute(q, k, v, attnOut,
                seqLen, seqLen, numHeads, numKvHeads, headDim, 0, 1.0f / MathF.Sqrt(headDim), pool: null,
                slidingWindowSize: null, maskMode: AttentionMaskMode.Bidirectional);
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
        Gemm(attn.OWeight, attn.OQuantType, attnOut, normOut, attn.OOutputDim, attn.OInputDim, seqLen, preQuantizedInput: null);
        ApplyLora(layer, "o_proj", attnOut, normOut, seqLen, attn.OInputDim, attn.OOutputDim);   // #2121: input is the sigmoid-gated attention output
    }

    /// <summary>
    /// MoE SwiGLU FFN forward. Reads pre-normed activations from <paramref name="normOut"/>
    /// and writes the weighted-sum expert output back to the same buffer.
    /// </summary>
    /// <summary>
    /// MoE SwiGLU FFN forward (qwen35moe variant). Reads pre-normed activations from
    /// <paramref name="normOut"/> and writes the routed + shared expert output back to the same buffer.
    /// </summary>
    /// <remarks>
    /// qwen35moe uses the Qwen1.5-MoE shared-expert convention: a single shared SwiGLU expert whose
    /// output is gated by a per-token sigmoid (loaded from <c>ffn_gate_inp_shexp.weight</c> into
    /// <see cref="MoeLayerWeights.SharedExpertGate"/>). When that gate is absent the call degenerates
    /// to the routed-only Mixtral path.
    /// </remarks>
    private void ForwardMoeBody(MoeLayerWeights moe, int layer, int seqLen, int hiddenSize, float* normOut, float blockCoresetTopP = 0f)
    {
        int numExperts = moe.NumExperts;
        int numExpertsPerTok = moe.NumExpertsPerTok;
        int intermediate = moe.IntermediateSize;
        int totalAssignments = seqLen * numExpertsPerTok;

        // Phase 1: routing + bucketing. Reuses persistent state-side arrays grown by
        // EnsureCapacity; the bucket cursor / unique-expert arrays are sized for numExperts
        // (small constant) at construction time.
        Span<int> assignExpert = _state.MoeAssignExpert.AsSpan(0, totalAssignments);
        Span<float> assignWeight = _state.MoeAssignWeight.AsSpan(0, totalAssignments);
        Span<int> bucketCursors = _state.MoeBucketCursors.AsSpan(0, numExperts + 1);
        Span<int> bucketTokens = _state.MoeBucketTokens.AsSpan(0, totalAssignments);
        Span<int> bucketSlots = _state.MoeBucketSlots.AsSpan(0, totalAssignments);
        Span<int> uniqueExperts = _state.MoeUniqueExperts.AsSpan(0, Math.Min(numExperts, _state.MoeUniqueExperts.Length));

        int uniqueCount = MoeSwiGluMlp.Route(
            hidden: new ReadOnlySpan<float>(normOut, seqLen * hiddenSize),
            gateWeights: moe.Gate,
            assignExpert: assignExpert,
            assignWeight: assignWeight,
            bucketCursors: bucketCursors,
            bucketTokens: bucketTokens,
            bucketSlots: bucketSlots,
            uniqueExperts: uniqueExperts,
            numExperts: numExperts,
            numExpertsPerTok: numExpertsPerTok,
            hiddenSize: hiddenSize,
            seqLen: seqLen,
            normTopKProb: moe.NormTopKProb,
            blockCoresetTopP: blockCoresetTopP,
            loraAdapter: _currentAdapter, loraLayer: layer, routerLora: true,
            gateWeightsQ8: moe.GateQ8(numExperts, hiddenSize), gateWeightsBf16: moe.GateBf16(numExperts, hiddenSize));   // #2239: BF16 router by default when lossless (else F32); Q8_0 only on DOTLLM_MOE_ROUTER=q8_0

        // Phase 2: per-expert SwiGLU directly against the raw GGUF quant view (no per-call
        // dequant). When the load path didn't populate the raw view (synthetic F32 fixtures,
        // safetensors), fall through to the F32 per-expert pointer arrays in moe.W1/W2/W3.
        ReadOnlySpan<float> sharedGateSpan = moe.SharedExpertGate is not null
            ? moe.SharedExpertGate.AsSpan()
            : ReadOnlySpan<float>.Empty;

        bool useRawQuantView = moe.HasRawQuantView;
        nint gateBase = useRawQuantView ? moe.GateExpsRaw : 0;
        nint upBase = useRawQuantView ? moe.UpExpsRaw : 0;
        nint downBase = useRawQuantView ? moe.DownExpsRaw : 0;
        QuantizationType gateQt = useRawQuantView ? moe.GateExpsRawQt : QuantizationType.F32;
        QuantizationType upQt = useRawQuantView ? moe.UpExpsRawQt : QuantizationType.F32;
        QuantizationType downQt = useRawQuantView ? moe.DownExpsRawQt : QuantizationType.F32;

        // Per-expert byte stride into the fused gate/up/down tensors. The slice for expert e
        // is at base + e * RowByteSize(M*K, qt) — i.e. M * RowByteSize(K, qt) for valid quant
        // data (K divisible by the block size).
        long gateRowBytes = useRawQuantView
            ? Dequantize.RowByteSize((long)intermediate * hiddenSize, gateQt)
            : 0;
        long upRowBytes = useRawQuantView
            ? Dequantize.RowByteSize((long)intermediate * hiddenSize, upQt)
            : 0;
        long downRowBytes = useRawQuantView
            ? Dequantize.RowByteSize((long)hiddenSize * intermediate, downQt)
            : 0;

        // F32 per-expert pointer overrides — populated only on the synthetic / safetensors path
        // where weights are discontiguous F32 allocations. Empty when we're going through the
        // strided raw quant view.
        ReadOnlySpan<nint> gateF32Ptrs = useRawQuantView ? ReadOnlySpan<nint>.Empty : moe.W1;
        ReadOnlySpan<nint> upF32Ptrs = useRawQuantView ? ReadOnlySpan<nint>.Empty : moe.W3;
        ReadOnlySpan<nint> downF32Ptrs = useRawQuantView ? ReadOnlySpan<nint>.Empty : moe.W2;

        MoeSwiGluMlp.ExecuteRoutedFromAssignments(
            hidden: new ReadOnlySpan<float>(normOut, seqLen * hiddenSize),
            gateExpsRawBase: gateBase, gateExpsQt: gateQt, gateExpsRowBytes: gateRowBytes, gateExpsF32Ptrs: gateF32Ptrs,
            upExpsRawBase: upBase, upExpsQt: upQt, upExpsRowBytes: upRowBytes, upExpsF32Ptrs: upF32Ptrs,
            downExpsRawBase: downBase, downExpsQt: downQt, downExpsRowBytes: downRowBytes, downExpsF32Ptrs: downF32Ptrs,
            assignExpert: assignExpert,
            assignWeight: assignWeight,
            bucketCursors: bucketCursors,
            bucketTokens: bucketTokens,
            bucketSlots: bucketSlots,
            uniqueExperts: uniqueExperts,
            uniqueExpertCount: uniqueCount,
            output: new Span<float>(normOut, seqLen * hiddenSize),
            numExperts: numExperts,
            numExpertsPerTok: numExpertsPerTok,
            hiddenSize: hiddenSize,
            intermediateSize: intermediate,
            seqLen: seqLen,
            sharedGateProj: moe.SharedGateProj,
            sharedUpProj: moe.SharedUpProj,
            sharedDownProj: moe.SharedDownProj,
            sharedIntermediateSize: moe.SharedIntermediateSize,
            sharedExpertGate: sharedGateSpan,
            loraAdapter: _currentAdapter,
            loraLayer: layer,
            threadPool: _threadPool,
            sharedLora: true);
    }

    private void EmbedTokens(ReadOnlySpan<int> tokenIds, float* hidden, int hiddenSize)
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

        // Embedding LoRA (#2334): a column gather of the down factor per token, added to the base rows (this host has no embedding scale).
        if (_currentAdapter is not null)
            ModelSiteLora.AddEmbeddingRows(_currentAdapter, tokenIds, hidden, hiddenSize);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Gemm(nint weights, QuantizationType qt, float* b, float* c,
                      int m, int k, int n, byte* preQuantizedInput)
    {
        // Pool-aware GEMM dispatch — mirrors TransformerModel.Gemm. Passes the model's
        // ComputeThreadPool so projection matmuls (Q/K/V/O, GDN QKV/Gate/Alpha/Beta/Out,
        // output head) parallelise across rows. The MoE expert FFN uses a separate
        // parallel path inside MoeSwiGluMlp.ExecuteRoutedFromAssignments.
        switch (qt)
        {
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
            case QuantizationType.BF16:
                // Clover (#1794) ships a BF16 LM head and BF16 GDN alpha/beta: shift-widen in place, pool-parallel (#1118). The
                // default arm below is single-threaded and made the 248320-row head dominate CPU decode.
                MatMul.GemmBf16(weights, b, c, m, k, n, _threadPool);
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
        if (_ownedMemory is { } owned)
        {
            foreach (nint ptr in owned)
            {
                if (ptr != 0)
                    System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)ptr);
            }
        }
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
