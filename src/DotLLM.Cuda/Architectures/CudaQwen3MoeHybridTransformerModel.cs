using System.Runtime.CompilerServices;
using DotLLM.Core.Lora;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// CUDA implementation of the Qwen3MoeHybrid (<c>qwen35moe</c>) model. F32 activations
/// throughout — mirrors <see cref="Qwen3MoeHybridTransformerModel"/> on the GPU to deliver
/// initial-correctness parity with the CPU oracle for the Qwen3.6-35B-A3B-UD-Q6_K_XL GGUF.
/// An FP16 fast-path is left to follow-up optimisation.
/// </summary>
/// <remarks>
/// <para>
/// Each of the 40 layers has a token-mixing sub-layer (GDN recurrence or full GQA attention)
/// followed by a sparse MoE SwiGLU FFN. Layer kind for every index comes from
/// <see cref="ModelConfig.HybridLayout"/>; full-attention layers are placed every
/// <see cref="GatedDeltaNetConfig.FullAttnInterval"/> steps (e.g. 4, 8, 12, ... 40 for interval = 4).
/// </para>
/// <para>
/// Memory footprint at Qwen3.6-35B-A3B-UD-Q6_K_XL scale is dominated by the routed expert
/// raw-quant uploads (~25-30 GB for 128 experts × 3 projection matrices × 40 layers at Q6_K).
/// This is fine on A6000 / H100; will OOM on a 24 GB card. The shared-expert F32 weights
/// (small) are uploaded as F32 device buffers.
/// </para>
/// </remarks>
public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel : IModel, DotLLM.Core.Diagnostics.IHiddenStateTapHost, ICudaResidualModifierHost, IInPlaceTurboQuantPreparable
{
    /// <summary>Optional PostLayer residual modifier (#1919): called on the F32 HiddenState after every layer's closing add. This model has no decode graph, so nothing is bypassed. Null costs one branch per layer.</summary>
    public ICudaResidualModifier? ResidualModifier { get; set; }

    // #1848 / #1834: WDDM sysmem-fallback detector for this CUDA host. Created with the model object (baseline: this process's shared usage then,
    // so later growth past dedicated VRAM warns); polls in the background, never on the inference thread. No-op off Windows.
    private readonly GpuSpillMonitor _spillMonitor = new(() => "CudaQwen3MoeHybridTransformerModel");

    /// <summary>Whether the WDDM spill monitor is attached (tests; #1848).</summary>
    internal bool HasSpillMonitor => _spillMonitor is not null;

    private readonly CudaQwen3MoeHybridForwardState _state;
    private readonly CudaGdnStateCache _gdnCache;
    // The GDN state the running forward reads and advances: the model-owned cache, or the one a ForwardBatch request carries (#2143).
    private CudaGdnStateCache _activeGdn = null!;
    private readonly CudaStream _stream;
    private readonly CudaCublasHandle _cublas;
    private readonly CudaContext _context;
    private readonly CudaKernels _kernels;
    private readonly GgufFile? _gguf;
    private readonly int _deviceId;

    // Per-layer device-side weight pointers — loaded once, alive for model lifetime.
    private readonly DeviceLayer[] _layers;

    // Output stage: token embedding (shared with lm_head when output.weight is missing) and
    // the final RMSNorm gain + lm_head projection.
    private readonly nint _tokenEmbedDevice;
    private readonly QuantizationType _tokenEmbedQt;
    private readonly long _tokenEmbedBytes;
    private readonly nint _outputNormDevice; // F32 [hiddenSize]
    private readonly nint _outputDevice;     // lm_head raw quant bytes (may alias _tokenEmbedDevice)
    private readonly QuantizationType _outputQt;
    private readonly int _outputOutputDim;   // vocab size
    private readonly int _outputInputDim;    // hidden size
    private readonly bool _ownsOutputDevice; // false when aliased to embed

    private readonly HybridLayerLayout _layout;
    private readonly GatedDeltaNetConfig _gdn;
    private readonly int[] _kvSlotForLayer;
    private readonly int _attentionLayerCount;
    private readonly int[] _gdnLayerOrdinal;

    private readonly float _ropeTheta;
    private readonly int _ropeDim;

    // Model-owned device F16 scratch for on-the-fly weight dequant in the prefill path
    // (seqLen > 1). Holds the dequantised weight tile that cuBLAS HGEMM then consumes —
    // mirrors the dense CudaTransformerModel.Project() prefill branch which dequants
    // quantised weights into an F16 scratch and runs F16 GEMM. Sized to the `m*k` of the
    // projection that first needs it and grown from there. The routed-expert dequant has its
    // own dedicated scratch in _state.MoeW{1,2,3}Scratch.
    // Decode-time (seqLen == 1) projections bypass this entirely via the quantised GEMV
    // path (LaunchQuantizedGemv / LaunchQuantizedGemvMmq / LaunchQuantizedGemvF32In).
    // #495: LAZY and demand-sized — see the identical field in
    // CudaQwen3HybridDenseTransformerModel for the full rationale. It used to be allocated at
    // load sized to the widest tile in the model (the lm_head), which is dead weight for every
    // projection a packed/GEMV path covers.
    private nint _dequantScratchF16Weight;
    private long _dequantScratchElems;
    private int _lmHeadDequantTiles;    // #1099 (LmHeadDequantTiles)
    private bool _warnedLmHeadTiled;    // #1099: one notice per model that the head dequantizes in tiles

    // Lazily allocated F16 activation staging buffers for the decode/prefill F16 GEMV/GEMM
    // path. Activations on this model live in F32, but the quantised GEMV kernels and
    // cuBLAS HGEMM consume F16. We stage F32→F16 on the way in and F16→F32 on the way out.
    // Sized in F16 *elements* (each = 2 bytes). Grown lazily to the widest (seqLen × K_max)
    // and (seqLen × M_max) seen across calls.
    private nint _activF16InScratch;       // input staging: seqLen × K halfs
    private long _activF16InScratchElems;
    private nint _activF16OutScratch;      // output staging: seqLen × M halfs
    private long _activF16OutScratchElems;

    // F32 token embedding scratch used when the embedding table is not in F32/F16/Q8_0
    // (LaunchEmbeddingLookupF32 only supports those three formats). At Q6_K we pre-dequant
    // the entire table to a device-side F32 buffer at load time. Zero when the lookup kernel
    // can read the raw embedding table directly.
    private readonly nint _embedF32Device;
    private readonly bool _ownsEmbedF32;

    // Per-model MoE scratch reused across layers and forward calls. Owned by the model,
    // disposed in Dispose(). Sized once for (numExperts, topK, intermediate, hidden).
    private readonly CudaMoeScratch _moeScratch;

    /// <summary>Test seam: frees the row-dependent forward scratch so that the next forward has to grow it again.</summary>
    internal void ReleaseRowScratchForTest() { _context.MakeCurrent(); _stream.Synchronize(); if (_q4 is not null) { ReleaseQ4Scratch(); return; } _state.ReleaseScratch(); _moeScratch.ReleaseScratch(); }

    // Per-attention-layer F16 KV cache. Sized lazily on first kvCache-enabled Forward
    // call from kvCache.MaxLength. Slot index per absolute layer comes from
    // _kvSlotForLayer; non-attention layers map to -1. Each entry is a device F16
    // buffer [maxSeqLen, kvElems].
    //
    // History: was F32 prior to #44 — halved to F16 to free roughly half the
    // sidecar bytes (~650 MB at 8K context on qwen35moe; 16 KV heads × 256 headDim
    // × 4 → 2 bytes × 2 sides × 10 attention layers × maxSeqLen). The freshly-
    // projected K/V come out of RoPE as F32 and are converted to F16 via the
    // small _f16KvWriteStaging buffer before each row-copy into the cache. On the
    // read side the live cache prefix is dequanted F16→F32 into the per-call
    // _f32KvReadStaging{K,V} scratch and consumed by LaunchAttentionF32 — keeping
    // Q and the attention accumulator in F32 was necessary to stay inside the
    // synthetic-fixture AbsTol(1e-4)+RelTol(1e-3) bars (a full-F16 attention path
    // — Q→F16, attn out F16→F32 — was tried and breached Q5_K and F16 parity by
    // ~0.5–1× on the hidden=32 / headDim=8 fixture).
    private nint[]? _f16KCache;
    private nint[]? _f16VCache;
    private int _f16CacheMaxSeqLen;        // current allocated capacity
    private int _f16CacheCurrentLength;    // mirrors IKvCache.CurrentLength for the model-internal cache

    // Identity of the IKvCache instance last seen by ForwardFullAttnBody (issue #185) -- see
    // CudaQwen3HybridDenseTransformerModel's field doc for the full rationale. A same-size fresh
    // IKvCache instance (a new logical sequence) must reset _f16CacheCurrentLength even when
    // EnsureF16KvCache's capacity-driven reallocation guard no-ops.
    private IKvCache? _lastForwardKvCache;

    /// <summary>Test-only accessor for issue #185's regression test — see the Dense hybrid
    /// model's identically-named member for the full rationale.</summary>
    internal int DebugF16CacheCurrentLengthForTest => _f16CacheCurrentLength;

    // Per-step staging for the cache-enabled full-attention path.
    //
    // _f16KvWriteStaging: F32→F16 conversion target for the freshly-projected
    //   K or V rows before each row-copy into the F16 cache. Sized lazily to
    //   max(seqLen × kvElems) ever seen — at 8K context × 16 KV × 256 = 8 MB.
    //
    // _f32KvReadStagingK / _f32KvReadStagingV: per-attention-layer F32 scratch
    //   that the F16 cache prefix gets dequanted into before LaunchAttentionF32.
    //   ONE pair shared across all attention layers (each layer's call overwrites
    //   the previous content; attention reads it before the next layer's dequant
    //   begins). Sized lazily to max(currentLength × kvElems) ever seen — at 8K
    //   context × 16 KV × 256 × 4 bytes = 32 MB per side, 64 MB total. Still a
    //   large net win vs the 1.3 GB F32-cache the change replaces.
    //
    // History: rolled forward to "F32 attention with F16-stored KV that's
    // dequanted on read" (Option A in the plan-issue) after Option B (all-F16
    // internal attention) breached the synthetic Q5_K and F16 parity bars by
    // ~0.5-1× — too much drift introduced by the Q-cast on a 16-element headDim.
    // Restricting the F16 precision loss to the cache storage only keeps Q and
    // accumulator in F32 where the synthetic bars need them.
    private nint _f16KvWriteStaging;
    private long _f16KvWriteStagingElems;
    private nint _f32KvReadStagingK;
    private nint _f32KvReadStagingV;
    private long _f32KvReadStagingElems;

    private bool _disposed;

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _state.AllocatedBytes + _gdnCache.AllocatedBytes + (_q4 is null ? 0 : _q4.ScratchBytes + _q4.IndexerStateBytes);

    /// <inheritdoc/>
    /// <remarks>
    /// Re-zeroes the model-owned Gated-DeltaNet cache used by every forward that does not carry a
    /// caller-supplied <see cref="IGdnState"/>. The GDN cache persists across uncached forwards, so
    /// callers that treat each forward as an independent sequence (perplexity windows, and
    /// <c>TextGenerator</c> requests) must reset it — see issues #261 and #615.
    /// </remarks>
    public void ResetSequenceState()
    {
        _context.MakeCurrent();
        _rowSnapshotValidRows = 0;   // #2291: a pending read-only verify belongs to the sequence being dropped
        _gdnCache.Reset();
        _q4?.ResetSequence();   // #2168: indexer token counts + n-gram history
    }

    /// <inheritdoc/>
    /// <remarks>
    /// True: the model-owned <see cref="_gdnCache"/> is per-sequence state with no position addressing.
    /// This used to be left undeclared, which made <c>TextGenerator</c> skip
    /// <see cref="ResetSequenceState"/> and let each request inherit the previous one's state (measured on
    /// Tev1-4B, T5500: a repeated greedy prompt flipped its answer from A to B) — issue #615.
    /// </remarks>
    public bool RequiresPerSequenceState => true;

    /// <inheritdoc/>
    /// <remarks>
    /// Issue #1919 CUDA parity with <c>CudaQwen3HybridDenseTransformerModel</c> and the CPU MoE host: a <c>GenerationSession</c>
    /// rolls recurrent state back to a recorded pause, and <see cref="CudaGdnStateCache"/> has no position addressing, so the
    /// whole model-owned cache is snapshotted device-to-device. Without this the session refuses every rollback on this model.
    /// </remarks>
    public bool SupportsRecurrentStateCheckpoint => true;

    /// <inheritdoc/>
    /// <remarks>
    /// Snapshots are pooled (one spare), like the dense hybrid (#469): disposing the returned checkpoint hands its device buffers
    /// back for the next one. A fresh snapshot allocation is admitted against free device memory (never spills), like every
    /// other growth on this host (#1099).
    /// </remarks>
    public object? CheckpointRecurrentState()
    {
        CommitPendingRows(synchronize: false);   // #2291: the checkpoint must see the state the accepted verify rows leave
        object? gdn = CheckpointGdnState();
        return _q4 is null ? gdn : CheckpointQwen4Exp(gdn);   // #2168: + indexer tails and n-gram state
    }

    private object? CheckpointGdnState()
    {
        _stream.Synchronize();
        _context.MakeCurrent();
        CudaGdnStateCache? snapshot = Interlocked.Exchange(ref _spareGdnCheckpoint, null);
        if (snapshot is null)
        {
            AdmitDeviceGrowth(_gdnCache.AllocatedBytes, "recurrent-state checkpoint");
            snapshot = new CudaGdnStateCache(_gdn, _gdnCache.NumGdnLayers);
        }
        _gdnCache.CopyTo(snapshot);
        return new PooledGdnCheckpoint(this, snapshot);
    }

    /// <inheritdoc/>
    public void RestoreRecurrentState(object? checkpoint)
    {
        if (MtpSkipRestore) return;   // test mutant (#2185)
        _rowSnapshotValidRows = 0;    // #2291: the state is overwritten below; the verify's recorded rows described the state it replaces
        if (checkpoint is Q4Checkpoint q4c)
        {
            RestoreGdnState(q4c.Gdn);
            RestoreQwen4Exp(q4c);
            return;
        }
        RestoreGdnState(checkpoint);
    }

    private void RestoreGdnState(object? checkpoint)
    {
        CudaGdnStateCache? snapshot = checkpoint switch
        {
            null => null,
            PooledGdnCheckpoint pooled => pooled.Snapshot,
            CudaGdnStateCache raw => raw,
            _ => throw new ArgumentException(
                $"{GetType().Name}.RestoreRecurrentState expects a checkpoint from CheckpointRecurrentState; " +
                $"got {checkpoint.GetType().Name}.",
                nameof(checkpoint)),
        };
        if (snapshot is null) return;
        _stream.Synchronize();
        _context.MakeCurrent();
        snapshot.CopyTo(_gdnCache, copyState: CheckpointMutation != CheckpointMutant.SkipGdnState, copyConv: CheckpointMutation != CheckpointMutant.SkipConv);
    }

    /// <inheritdoc/>
    public long RecurrentStateCheckpointBytes => _gdnCache.AllocatedBytes + (_q4 is null ? 0 : Q4CheckpointExtraBytes());

    private CudaGdnStateCache? _spareGdnCheckpoint;

    /// <summary>A pooled GDN snapshot; disposing returns its buffers to the owning model (issue #469 pattern).</summary>
    private sealed class PooledGdnCheckpoint(CudaQwen3MoeHybridTransformerModel owner, CudaGdnStateCache snapshot) : IDisposable
    {
        private CudaGdnStateCache? _snapshot = snapshot;

        public CudaGdnStateCache Snapshot
            => _snapshot ?? throw new ObjectDisposedException(nameof(PooledGdnCheckpoint));

        public void Dispose()
        {
            var s = Interlocked.Exchange(ref _snapshot, null);
            if (s is null) return;
            // #2143: disposed after its model, the CUDA context that owned this memory is destroyed (which released it), and a cuMemFree now could
            // release an address since handed to another model's allocation (the CUDA runner saw exactly that, through a finalizer). Drop it.
            if (owner._disposed) return;
            if (Interlocked.CompareExchange(ref owner._spareGdnCheckpoint, s, null) is not null)
                s.Dispose();
        }
    }

    /// <summary>Number of full-attention layers — matches the sparse KV-cache slot count.</summary>
    public int AttentionLayerCount => _attentionLayerCount;

    /// <summary>
    /// Rejects KV storage settings this model cannot honor: it owns its K/V as F16 slots, so quantized storage
    /// (<c>--cache-type-k/v q8_0/q4_0/turbo</c>) and mixed-precision cache windows are refused by name rather than ignored (#2185).
    /// </summary>
    public static void ValidateKvStorage(KvCacheDType key, KvCacheDType value, int cacheWindow = 0)
    {
        if (key != KvCacheDType.F32 || value != KvCacheDType.F32 || cacheWindow != 0)
            throw new NotSupportedException("CUDA Qwen3.5-MoE-hybrid / Qwen4Exp stores its own F16 K/V only; quantized KV (--cache-type-k/--cache-type-v) and mixed-precision cache windows are not supported.");
    }

    /// <summary>
    /// Creates a length-only <see cref="IKvCache"/> handle sized to <paramref name="maxSeqLen"/>.
    /// K/V storage is owned internally by this model (a per-attention-layer F16 device
    /// cache) — the returned handle only communicates the capacity to <see cref="Forward(System.ReadOnlySpan{int}, System.ReadOnlySpan{int}, int, IKvCache?)"/>.
    /// </summary>
    public CudaHybridKvCacheHandle CreateKvCache(int maxSeqLen) { _kvHandlesHandedOut++; return new(maxSeqLen, CanGrowKvStorageTo); }   // EnsureF16KvCache keeps rows on growth (#1919)

    /// <summary>
    /// Admission for <see cref="CudaHybridKvCacheHandle.TryGrowTo"/> (issue #1919): the growth copies, so the new storage must fit
    /// in free device memory beside the old, leaving <see cref="VramReserveBytes"/>. A refusal makes the handle report it cannot grow.
    /// </summary>
    /// <param name="maxLength">The handle's requested length.</param>
    /// <returns><see langword="true"/> when the growth may proceed.</returns>
    internal bool CanGrowKvStorageTo(int maxLength)
    {
        if (maxLength <= _f16CacheMaxSeqLen) return true;
        if (_q4 is not null) return true;   // #2299 S2: growing the window costs a page table; the pages are admitted one by one as a forward reaches them
        long newBytes = (long)maxLength * KvRowBytes(Config.NumKvHeads * Config.HeadDim) * 2L * _attentionLayerCount;
        if (_q4 is null || Q4Scratch.Busy) return DeviceMemoryBudget.Fits(QueryFreeDeviceBytes(), newBytes, VramReserveBytes);
        // Asked even when the new storage fits as things stand: after a decode (or a yield) the scratch is small, and K/V that took the rest would leave the next prompt no chunk at all.
        // #2292: the prefill scratch fills what the first long forward found free, so a growth asks it to make room: the scratch is re-allocated around the new storage, at a smaller chunk if need be.
        int tokens = _q4KvTokens;
        _q4KvTokens = maxLength;
        if (Q4Scratch.TryMakeRoom(() => DeviceMemoryBudget.Fits(QueryFreeDeviceBytes(), newBytes, VramReserveBytes) ? CudaAdmission.Hold(newBytes) : null)) return true;
        _q4KvTokens = tokens;
        return false;
    }

    private long QueryFreeDeviceBytes()
    {
        _context.MakeCurrent();
        return CudaAdmission.QueryFreeBytes() ?? 0;
    }

    private CudaQwen3MoeHybridTransformerModel(
        ModelConfig config,
        GgufFile? gguf,
        DeviceLayer[] layers,
        nint tokenEmbedDevice, QuantizationType tokenEmbedQt, long tokenEmbedBytes,
        nint embedF32Device, bool ownsEmbedF32,
        nint outputNormDevice,
        nint outputDevice, QuantizationType outputQt, int outputOutputDim, int outputInputDim,
        bool ownsOutputDevice,
        int[] kvSlotForLayer, int attentionLayerCount,
        float ropeTheta, int ropeDim,
        CudaQwen3MoeHybridForwardState state, CudaGdnStateCache gdnCache,
        CudaStream stream, CudaCublasHandle cublas, CudaContext context, CudaKernels kernels,
        int deviceId,
        CudaMoeScratch moeScratch)
    {
        Config = config;
        _gguf = gguf;
        _layers = layers;
        _tokenEmbedDevice = tokenEmbedDevice;
        _tokenEmbedQt = tokenEmbedQt;
        _tokenEmbedBytes = tokenEmbedBytes;
        _embedF32Device = embedF32Device;
        _ownsEmbedF32 = ownsEmbedF32;
        _outputNormDevice = outputNormDevice;
        _outputDevice = outputDevice;
        _outputQt = outputQt;
        _outputOutputDim = outputOutputDim;
        _outputInputDim = outputInputDim;
        _ownsOutputDevice = ownsOutputDevice;
        _layout = config.HybridLayout!;
        _gdn = config.GdnConfig!.Value;
        _kvSlotForLayer = kvSlotForLayer;
        _attentionLayerCount = attentionLayerCount;
        _ropeTheta = ropeTheta;
        _ropeDim = ropeDim;
        _state = state;
        _gdnCache = gdnCache;
        _activeGdn = gdnCache;
        _stream = stream;
        _cublas = cublas;
        _context = context;
        _kernels = kernels;
        _deviceId = deviceId;
        _moeScratch = moeScratch;

        _gdnLayerOrdinal = new int[config.NumLayers];
        int gdnOrdinal = 0;
        for (int i = 0; i < config.NumLayers; i++)
        {
            _gdnLayerOrdinal[i] = _layout.LayerKind[i] == HybridLayerKind.GatedDeltaNet
                ? gdnOrdinal++
                : -1;
        }
    }

    /// <summary>
    /// Loads a Qwen3MoeHybrid model from an opened GGUF file onto the given CUDA device.
    /// </summary>
    /// <param name="gguf">Opened GGUF file (must remain alive for the model's lifetime).</param>
    /// <param name="config">Model configuration extracted from GGUF metadata.</param>
    /// <param name="deviceId">GPU device ordinal (0-based).</param>
    /// <param name="ptxDir">Directory containing compiled PTX. Null auto-detects.</param>
    /// <param name="moeOffload">
    /// Routed-expert offload (#2261): <c>--cpu-moe</c> / <c>--n-cpu-moe</c> / auto keep the routed experts of the leading layers in the mmap'd GGUF and run
    /// them on the CPU leg, planned before any upload. Null = every expert resident; the fit check still runs (as <c>--moe-offload off</c>) and refuses
    /// a model that does not fit rather than letting WDDM spill it.
    /// </param>
    public static CudaQwen3MoeHybridTransformerModel LoadFromGguf(
        GgufFile gguf, ModelConfig config, int deviceId = 0, string? ptxDir = null, MoeOffloadOptions? moeOffload = null)
        => LoadFromGgufCore(gguf, config, deviceId, ptxDir, qwen4Exp: false, moeOffload);

    /// <summary>
    /// The shared GGUF loader. <paramref name="qwen4Exp"/> (#2168) loads a <c>qwen4exp</c> trunk as this class's building-block set: the layer norms and the
    /// final <c>output_norm</c> do not exist there (the 4-stream gated residual replaces them), so those device pointers stay 0.
    /// <paramref name="moeOffload"/> (#2184): non-null plans CPU-expert layers (<c>--cpu-moe</c> / <c>--n-cpu-moe</c> / auto) before any upload.
    /// </summary>
    private static CudaQwen3MoeHybridTransformerModel LoadFromGgufCore(
        GgufFile gguf, ModelConfig config, int deviceId, string? ptxDir, bool qwen4Exp, MoeOffloadOptions? moeOffload = null,
        DotLLM.Models.Edge0.Edge0Pack? edge0Pack = null, GgufFile? edge0Ple = null)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);
        if (config.Architecture != (qwen4Exp ? Architecture.Qwen4Exp : Architecture.Qwen3MoeHybrid))
            throw new ArgumentException(
                $"CudaQwen3MoeHybridTransformerModel requires Architecture.{(qwen4Exp ? "Qwen4Exp" : "Qwen3MoeHybrid")}, got {config.Architecture}.",
                nameof(config));
        if (config.HybridLayout is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have HybridLayout populated.", nameof(config));
        if (config.GdnConfig is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have GdnConfig populated.", nameof(config));
        if (config.Moe is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have Moe populated.", nameof(config));

        // #484: validate the PTX deployment BEFORE any CUDA resource exists. A bad or
        // incomplete ptxDir is by far the most common way this factory throws, and doing the
        // check up front means it can no longer orphan a context/stream/cuBLAS handle,
        // whatever the unwind path does (see CudaKernels.ResolveAndValidatePtxDirectory).
        ptxDir = CudaKernels.ResolveAndValidatePtxDirectory(ptxDir);

        // #383: context creation cannot leak on its own throw (nothing allocated yet), so it
        // stays outside the try/catch — everything created from here on (stream/cublas/kernels/
        // state/gdnCache/moeScratch/every device buffer, tracked via `allocs`) is disposed on
        // any failure before rethrowing.
        var context = CudaContext.Create(deviceId);
        CudaStream? stream = null;
        CudaCublasHandle? cublas = null;
        CudaKernels? kernels = null;
        CudaQwen3MoeHybridForwardState? state = null;
        CudaGdnStateCache? gdnCache = null;
        CudaMoeScratch? moeScratch = null;
        CudaMoeHostExperts? moeHostLeg = null;
        Edge0Host? edge0Host = null;
        var allocs = new List<nint>();
        try
        {
        stream = CudaStream.Create();
        cublas = CudaCublasHandle.Create();
        cublas.SetStream(stream);

        kernels = new CudaKernels(ptxDir);

        // ── Routed experts on the CPU (#2184): planned before any upload, from the measured free memory ──
        int cpuMoeLayers = 0;
        string? moeSummary = null;
        (long FreeBytes, long DeviceBytes)? plannedBytes = null;
        Action<string> moeLog = moeOffload?.Log ?? Console.Error.WriteLine;
        if (edge0Pack is not null)
        {
            // #2183: an Edge0 skeleton has no routed banks. The pack's D / U join the device plan; whole layers whose D / U do not fit run on the host.
            int attnLayers = 0;
            for (int i = 0; i < config.NumLayers; i++) if (config.HybridLayout!.LayerKind[i] == HybridLayerKind.Attention) attnLayers++;
            var (cpuLayers, summary) = PlanEdge0(moeOffload ?? new MoeOffloadOptions(), gguf, config, edge0Pack, attnLayers);
            moeLog(summary);
            moeSummary = summary;
            edge0Host = new Edge0Host(edge0Pack, edge0Ple ?? throw new ArgumentNullException(nameof(edge0Ple)), cpuLayers,
                new DotLLM.Cpu.Threading.ComputeThreadPool(Math.Max(1, moeOffload?.CpuThreads ?? CudaTransformerModel.DefaultCpuLegThreads())), config.NumLayers);
        }
        else
        {
            int attnLayers = 0;
            for (int i = 0; i < config.NumLayers; i++) if (config.HybridLayout!.LayerKind[i] == HybridLayerKind.Attention) attnLayers++;
            // No options = every expert resident, admitted like --moe-offload off: the fit check runs in every mode, before the first allocation (#2184 review B1).
            var planned = PlanHybridCpuMoe(moeOffload ?? new MoeOffloadOptions { Mode = MoeOffloadMode.Off }, gguf, config, attnLayers, qwen4Exp);
            if (moeOffload is not null) { (cpuMoeLayers, moeSummary, _, _) = planned; plannedBytes = (planned.FreeBytes, planned.DeviceBytes); }
            if (cpuMoeLayers > 0)
            {
                int threads = moeOffload!.CpuThreads ?? CudaTransformerModel.DefaultCpuLegThreads();
                moeSummary += $" CPU leg: {threads} thread(s).";
                moeLog(moeSummary);
                moeHostLeg = new CudaMoeHostExperts(threads, packedLegacyExperts: false);
            }
        }

        var dataBase = new GgufDataBase(gguf);
        var tensors = gguf.TensorsByName;
        var layout = config.HybridLayout!;
        int hiddenSize = config.HiddenSize;

        // ── Token embedding ──
        var embDesc = tensors["token_embd.weight"];
        long embRowBytes = Dequantize.RowByteSize(hiddenSize, embDesc.QuantizationType);
        long embTotalBytes = embRowBytes * config.VocabSize;
        nint tokenEmbedDevice = AllocDevice(embTotalBytes, allocs);
        CopyHtoD(tokenEmbedDevice, dataBase.Of(embDesc), embTotalBytes);

        // #2261: no F32 copy of the vocab table (the Forward gather dequantizes only the looked-up rows of a block-quantized table, Q4EmbedRows; qwen4exp did already, #2168).
        // The old expansion cost 2 GiB at a 248k vocabulary and hidden 2048 and was refused by default (EnsureQuantExpansionAllowed), so a Q4_K / Q6_K-embedding checkpoint did not load.
        nint embedF32Device = 0;
        bool ownsEmbedF32 = false;

        // ── Output norm (always F32 [hiddenSize], dequant on host then H2D) ──
        nint outputNormDevice = 0;   // qwen4exp: the head mixer (output_hc_*) replaces the final norm (#2168)
        if (!qwen4Exp)
        {
        var outNormDesc = tensors["output_norm.weight"];
        float[] outputNormHost = new float[hiddenSize];
        Dequantize.ToFloat32(dataBase.Of(outNormDesc), hiddenSize,
            outNormDesc.QuantizationType, outputNormHost);
        outputNormDevice = AllocDevice((long)hiddenSize * sizeof(float), allocs);
        fixed (float* p = outputNormHost)
        {
            CopyHtoD(outputNormDevice, (nint)p, (long)hiddenSize * sizeof(float));
        }
        }

        // ── lm_head ──
        // When "output.weight" is missing, the model ties the lm_head with the token
        // embedding (Qwen3 follows this convention for most checkpoints). In that case
        // the device pointer is aliased — no separate upload, and Dispose() must not
        // free it twice.
        nint outputDevice;
        QuantizationType outputQt;
        int outputOutputDim;
        int outputInputDim;
        bool ownsOutputDevice;
        if (tensors.TryGetValue("output.weight", out var outDesc))
        {
            long outRowBytes = Dequantize.RowByteSize(outDesc.Shape[0], outDesc.QuantizationType);
            long outTotalBytes = outRowBytes * outDesc.Shape[1];
            outputDevice = AllocDevice(outTotalBytes, allocs);
            CopyHtoD(outputDevice, dataBase.Of(outDesc), outTotalBytes);
            outputQt = outDesc.QuantizationType;
            outputInputDim = outDesc.Shape[0];
            outputOutputDim = outDesc.Shape[1];
            ownsOutputDevice = true;
        }
        else
        {
            outputDevice = tokenEmbedDevice;
            outputQt = embDesc.QuantizationType;
            outputInputDim = embDesc.Shape[0];
            outputOutputDim = embDesc.Shape[1];
            ownsOutputDevice = false;
        }

        // ── RoPE config ──
        int ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
        if ((ropeDim & 1) != 0)
            throw new InvalidDataException(
                $"Qwen3MoeHybrid rope_dim={ropeDim} must be even for pair-wise rotation.");
        if (ropeDim > config.HeadDim)
            throw new InvalidDataException(
                $"Qwen3MoeHybrid rope_dim={ropeDim} exceeds head_dim={config.HeadDim}.");
        float ropeTheta = config.RoPEConfig?.Theta ?? 10000.0f;

        // ── Per-layer load ──
        var layers = new DeviceLayer[config.NumLayers];
        var kvSlotForLayer = new int[config.NumLayers];
        int attentionLayerCount = 0;
        var owned = new List<nint>(); // CPU-side mmap pointers the GGUF loader may own

        for (int i = 0; i < config.NumLayers; i++)
        {
            layers[i] = LoadLayerDevice(i, dataBase, tensors, config, owned, allocs, qwen4Exp, hostExperts: i < cpuMoeLayers, edge0: edge0Host is not null);
            kvSlotForLayer[i] = layout.LayerKind[i] == HybridLayerKind.Attention
                ? attentionLayerCount++
                : -1;
            edge0Host?.UploadLayer(i, tensors, dataBase, allocs);   // #2183: BF16 router pointer (host) and, for a device-tier layer, D / U
        }

        // Largest weight tile we ever GEMM with. Used as the F16 weight dequant scratch
        // for the prefill (seqLen > 1) cuBLAS HGEMM path. The lm_head dominates
        // (vocab × hidden), then the routed-expert dequant which has its own scratch in
        // _state. Decode (seqLen == 1) bypasses this scratch entirely via the quantised
        // GEMV kernels (LaunchQuantizedGemv / LaunchQuantizedGemvMmq /
        // LaunchQuantizedGemvF32In).

        // ── GDN ordinal count + state cache + scratch state ──
        int gdnLayerCount = 0;
        for (int i = 0; i < config.NumLayers; i++)
            if (layout.LayerKind[i] == HybridLayerKind.GatedDeltaNet) gdnLayerCount++;

        var gdn = config.GdnConfig!.Value;
        var moe = config.Moe!;
        // allocFullExpertDequantScratch:false — the GPU dispatcher dequants per-active-expert
        // on each MoE forward via CudaMoeFfn (grouped GEMV when available). Pre-allocating the
        // full [3 × numExperts × intermediate × hidden] F32 scratch alone is ~3.2 GiB at
        // qwen35moe shapes and OOMs any sub-A6000 GPU. Leave the scratch fields at zero.
        state = new CudaQwen3MoeHybridForwardState(
            hiddenSize: hiddenSize,
            vocabSize: config.VocabSize,
            qElems: config.NumAttentionHeads * config.HeadDim,
            kvElems: config.NumKvHeads * config.HeadDim,
            convDim: (2 * gdn.NKHead + gdn.NVHead) * gdn.DState,
            dConv: gdn.DConv,
            nVHead: gdn.NVHead,
            nKHead: gdn.NKHead,
            dState: gdn.DState,
            moeNumExperts: moe.NumExperts,
            moeIntermediate: moe.MoeIntermediateSize,
            allocFullExpertDequantScratch: false,
            externalStageScratch: qwen4Exp);
        gdnCache = new CudaGdnStateCache(gdn, gdnLayerCount);
        moeScratch = new CudaMoeScratch();

        var built = new CudaQwen3MoeHybridTransformerModel(
            config, gguf, layers,
            tokenEmbedDevice, embDesc.QuantizationType, embTotalBytes,
            embedF32Device, ownsEmbedF32,
            outputNormDevice,
            outputDevice, outputQt, outputOutputDim, outputInputDim, ownsOutputDevice,
            kvSlotForLayer, attentionLayerCount,
            ropeTheta, ropeDim,
            state, gdnCache, stream, cublas, context, kernels, deviceId,
            moeScratch);
        if (moeHostLeg is not null)
        {
            try { built.AttachCpuMoeLeg(moeHostLeg, cpuMoeLayers, moeSummary!, moeLog); }
            catch
            {
                // The catch below frees every other part by hand (built.Dispose would free them twice); what only `built` owns is the page-locked
                // expert span (~16 GiB on the 35B) and the streaming rings' events (#2184 review S1).
                built.DisposeMoeStreams();
                built._spillMonitor.Dispose();
                throw;
            }
        }
        else built.MoeOffloadSummary = moeSummary;
        built.PlannedDeviceBytes = plannedBytes;
        built._edge0 = edge0Host;   // #2183: from here the model owns the pack, the n-gram file, the pool and the D / U uploads
        return built;
        }
        catch
        {
            edge0Host?.DisposeScratchAndPool();   // the pack and the n-gram file stay with the caller on a failed load; D / U are in `allocs`
            moeHostLeg?.Dispose();
            moeScratch?.Dispose();
            gdnCache?.Dispose();
            state?.Dispose();
            for (int i = allocs.Count - 1; i >= 0; i--)
                FreeIfNonZeroValue(allocs[i]);
            kernels?.Dispose();
            cublas?.Dispose();
            stream?.Dispose();
            // CudaContext.Create (above) makes the context current on THIS thread, and this
            // catch runs synchronously on the same thread — no MakeCurrent() call is needed
            // here (matches #368's convention).
            context.Dispose();
            throw;
        }
    }

    private static void FreeIfNonZeroValue(nint ptr)
    {
        if (ptr != 0) CudaDriverApi.cuMemFree_v2(ptr);
    }

    /// <summary>
    /// Builds a Qwen3MoeHybrid CUDA model in <i>layer-by-layer harness mode</i>: all
    /// global state (token embedding, output norm, lm_head, RoPE config, F32 activation
    /// scratch, GDN state cache, dequant scratch sized for the widest weight tile across
    /// the model) is uploaded, but every per-layer
    /// <see cref="DeviceLayer"/> slot is left zeroed. Per-layer weights are then streamed in
    /// and out of device memory one layer at a time via
    /// <see cref="LoadSingleLayerWeightsFromGguf"/> /
    /// <see cref="FreeSingleLayerWeights"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Purpose: enables CPU↔CUDA per-layer parity testing against the full real GGUF
    /// (~30 GiB Q6_K_XL) on a consumer 12 GiB GPU. At qwen35moe scale the routed-expert
    /// fused tensors dominate device residency (~6 GiB per layer); holding 40 layers on
    /// device at once is impossible. The harness loops one layer at a time:
    /// load → set input → run body → compare → free.
    /// </para>
    /// <para>
    /// <b>What is uploaded eagerly.</b> Everything that must remain alive across all 40
    /// layer iterations (token embedding for the layer-0 input shortcut, lm_head and
    /// output_norm for the projection sanity check, all activation scratch).
    /// <b>What is NOT uploaded.</b> Any <c>blk.NN.*</c> tensor — those flow through
    /// <see cref="LoadSingleLayerWeightsFromGguf"/>.
    /// </para>
    /// <para>
    /// <b>Dequant scratch sizing.</b> Nothing to do (issue #495): <c>_dequantScratchF16Weight</c>
    /// is allocated on first actual use at the size that use needs and grown from there, so a
    /// layer streamed in later needs no pre-sized buffer.
    /// </para>
    /// </remarks>
    /// <param name="gguf">Opened GGUF file. Must remain alive for the model's lifetime.</param>
    /// <param name="config">Extracted model configuration.</param>
    /// <param name="deviceId">CUDA device ordinal.</param>
    /// <param name="ptxDir">Optional PTX kernel directory override.</param>
    internal static CudaQwen3MoeHybridTransformerModel LoadFromGgufForLayerByLayerHarness(
        GgufFile gguf, ModelConfig config, int deviceId = 0, string? ptxDir = null)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);
        if (config.Architecture != Architecture.Qwen3MoeHybrid)
            throw new ArgumentException(
                $"CudaQwen3MoeHybridTransformerModel requires Architecture.Qwen3MoeHybrid, got {config.Architecture}.",
                nameof(config));
        if (config.HybridLayout is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have HybridLayout populated.", nameof(config));
        if (config.GdnConfig is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have GdnConfig populated.", nameof(config));
        if (config.Moe is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have Moe populated.", nameof(config));

        // #484: validate the PTX deployment BEFORE any CUDA resource exists. A bad or
        // incomplete ptxDir is by far the most common way this factory throws, and doing the
        // check up front means it can no longer orphan a context/stream/cuBLAS handle,
        // whatever the unwind path does (see CudaKernels.ResolveAndValidatePtxDirectory).
        ptxDir = CudaKernels.ResolveAndValidatePtxDirectory(ptxDir);

        // #383: context creation cannot leak on its own throw (nothing allocated yet), so it
        // stays outside the try/catch — everything created from here on is disposed on any
        // failure before rethrowing.
        var context = CudaContext.Create(deviceId);
        CudaStream? stream = null;
        CudaCublasHandle? cublas = null;
        CudaKernels? kernels = null;
        CudaQwen3MoeHybridForwardState? state = null;
        CudaGdnStateCache? gdnCache = null;
        CudaMoeScratch? moeScratch = null;
        var allocs = new List<nint>();
        try
        {
        stream = CudaStream.Create();
        cublas = CudaCublasHandle.Create();
        cublas.SetStream(stream);

        kernels = new CudaKernels(ptxDir);

        var dataBase = new GgufDataBase(gguf);
        var tensors = gguf.TensorsByName;
        var layout = config.HybridLayout!;
        int hiddenSize = config.HiddenSize;

        // ── Token embedding (same path as LoadFromGguf) ──
        var embDesc = tensors["token_embd.weight"];
        long embRowBytes = Dequantize.RowByteSize(hiddenSize, embDesc.QuantizationType);
        long embTotalBytes = embRowBytes * config.VocabSize;
        nint tokenEmbedDevice = AllocDevice(embTotalBytes, allocs);
        CopyHtoD(tokenEmbedDevice, dataBase.Of(embDesc), embTotalBytes);

        nint embedF32Device = 0;
        bool ownsEmbedF32 = false;
        bool needsEmbedF32 =
            embDesc.QuantizationType != QuantizationType.F32 &&
            embDesc.QuantizationType != QuantizationType.F16 &&
            embDesc.QuantizationType != QuantizationType.Q8_0;
        if (needsEmbedF32)
        {
            long totalElems = (long)config.VocabSize * hiddenSize;
            long embedF32Bytes = totalElems * sizeof(float);
            // Same gate as LoadFromGguf's identical fallback — see
            // CudaKernels.EnsureQuantExpansionAllowed.
            CudaKernels.EnsureQuantExpansionAllowed(
                embDesc.QuantizationType, "token embedding table", embTotalBytes, embedF32Bytes);

            embedF32Device = AllocDevice(embedF32Bytes, allocs);
            ownsEmbedF32 = true;
            float[] embedF32Host = new float[totalElems];
            Dequantize.ToFloat32(dataBase.Of(embDesc), totalElems,
                embDesc.QuantizationType, embedF32Host);
            fixed (float* pHost = embedF32Host)
            {
                CopyHtoD(embedF32Device, (nint)pHost, totalElems * sizeof(float));
            }
        }

        // ── Output norm ──
        var outNormDesc = tensors["output_norm.weight"];
        float[] outputNormHost = new float[hiddenSize];
        Dequantize.ToFloat32(dataBase.Of(outNormDesc), hiddenSize,
            outNormDesc.QuantizationType, outputNormHost);
        nint outputNormDevice = AllocDevice((long)hiddenSize * sizeof(float), allocs);
        fixed (float* p = outputNormHost)
        {
            CopyHtoD(outputNormDevice, (nint)p, (long)hiddenSize * sizeof(float));
        }

        // ── lm_head ──
        nint outputDevice;
        QuantizationType outputQt;
        int outputOutputDim;
        int outputInputDim;
        bool ownsOutputDevice;
        if (tensors.TryGetValue("output.weight", out var outDesc))
        {
            long outRowBytes = Dequantize.RowByteSize(outDesc.Shape[0], outDesc.QuantizationType);
            long outTotalBytes = outRowBytes * outDesc.Shape[1];
            outputDevice = AllocDevice(outTotalBytes, allocs);
            CopyHtoD(outputDevice, dataBase.Of(outDesc), outTotalBytes);
            outputQt = outDesc.QuantizationType;
            outputInputDim = outDesc.Shape[0];
            outputOutputDim = outDesc.Shape[1];
            ownsOutputDevice = true;
        }
        else
        {
            outputDevice = tokenEmbedDevice;
            outputQt = embDesc.QuantizationType;
            outputInputDim = embDesc.Shape[0];
            outputOutputDim = embDesc.Shape[1];
            ownsOutputDevice = false;
        }

        // ── RoPE config (same as LoadFromGguf) ──
        int ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
        if ((ropeDim & 1) != 0)
            throw new InvalidDataException(
                $"Qwen3MoeHybrid rope_dim={ropeDim} must be even for pair-wise rotation.");
        if (ropeDim > config.HeadDim)
            throw new InvalidDataException(
                $"Qwen3MoeHybrid rope_dim={ropeDim} exceeds head_dim={config.HeadDim}.");
        float ropeTheta = config.RoPEConfig?.Theta ?? 10000.0f;

        // ── Per-layer kvSlot ordinals ──
        // #495: this used to also walk every blk.NN.* projection descriptor to pre-size the F16
        // dequant scratch to the widest tile in the model, so a later per-layer streaming load
        // could GEMM into a pre-allocated buffer. The scratch is now allocated on first actual
        // use and grown from there (EnsureDequantScratchF16Weight), so the walk is unnecessary
        // — a layer loaded later simply grows the buffer when it first needs one.
        var kvSlotForLayer = new int[config.NumLayers];
        int attentionLayerCount = 0;
        for (int i = 0; i < config.NumLayers; i++)
        {
            kvSlotForLayer[i] = layout.LayerKind[i] == HybridLayerKind.Attention
                ? attentionLayerCount++
                : -1;
        }

        // ── GDN ordinal count + state cache + activation scratch ──
        int gdnLayerCount = 0;
        for (int i = 0; i < config.NumLayers; i++)
            if (layout.LayerKind[i] == HybridLayerKind.GatedDeltaNet) gdnLayerCount++;

        var gdn = config.GdnConfig!.Value;
        var moe = config.Moe!;
        state = new CudaQwen3MoeHybridForwardState(
            hiddenSize: hiddenSize,
            vocabSize: config.VocabSize,
            qElems: config.NumAttentionHeads * config.HeadDim,
            kvElems: config.NumKvHeads * config.HeadDim,
            convDim: (2 * gdn.NKHead + gdn.NVHead) * gdn.DState,
            dConv: gdn.DConv,
            nVHead: gdn.NVHead,
            nKHead: gdn.NKHead,
            dState: gdn.DState,
            moeNumExperts: moe.NumExperts,
            moeIntermediate: moe.MoeIntermediateSize,
            allocFullExpertDequantScratch: false);
        gdnCache = new CudaGdnStateCache(gdn, gdnLayerCount);
        moeScratch = new CudaMoeScratch();

        // Per-layer device slots — left zeroed; populated lazily by
        // LoadSingleLayerWeightsFromGguf.
        var layers = new DeviceLayer[config.NumLayers];

        return new CudaQwen3MoeHybridTransformerModel(
            config, gguf, layers,
            tokenEmbedDevice, embDesc.QuantizationType, embTotalBytes,
            embedF32Device, ownsEmbedF32,
            outputNormDevice,
            outputDevice, outputQt, outputOutputDim, outputInputDim, ownsOutputDevice,
            kvSlotForLayer, attentionLayerCount,
            ropeTheta, ropeDim,
            state, gdnCache, stream, cublas, context, kernels, deviceId,
            moeScratch);
        }
        catch
        {
            moeScratch?.Dispose();
            gdnCache?.Dispose();
            state?.Dispose();
            for (int i = allocs.Count - 1; i >= 0; i--)
                FreeIfNonZeroValue(allocs[i]);
            kernels?.Dispose();
            cublas?.Dispose();
            stream?.Dispose();
            // CudaContext.Create (above) makes the context current on THIS thread, and this
            // catch runs synchronously on the same thread — no MakeCurrent() call is needed
            // here (matches #368's convention).
            context.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Loads the weight bundle for layer <paramref name="layerIdx"/> into the
    /// <see cref="DeviceLayer"/> slot held by this model. The model must have been built via
    /// <see cref="LoadFromGgufForLayerByLayerHarness"/>; the slot must be empty (every device
    /// pointer in <see cref="DeviceLayer"/> is zero, the state immediately after harness
    /// construction or after <see cref="FreeSingleLayerWeights"/>).
    /// </summary>
    /// <param name="layerIdx">Zero-based absolute layer index.</param>
    internal void LoadSingleLayerWeightsFromGguf(int layerIdx)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_gguf is null)
            throw new InvalidOperationException(
                "LoadSingleLayerWeightsFromGguf requires the model to have been built via " +
                "LoadFromGgufForLayerByLayerHarness (with a retained GgufFile).");
        if ((uint)layerIdx >= (uint)_layers.Length)
            throw new ArgumentOutOfRangeException(nameof(layerIdx));
        if (_layers[layerIdx].AttnNormWeightDevice != 0)
            throw new InvalidOperationException(
                $"Layer {layerIdx} is already loaded. Call FreeSingleLayerWeights({layerIdx}) first.");

        _context.MakeCurrent();
        var dataBase = new GgufDataBase(_gguf);
        var tensors = _gguf.TensorsByName;
        // #383: this is a post-construction, per-layer streaming load on an already-valid model
        // (not model construction itself), but LoadLayerDevice still makes several device
        // allocations before returning its DeviceLayer record — a throw partway through (e.g.
        // device OOM on this layer's multi-GB routed-expert tensors, the single largest
        // allocation class in this model) would otherwise leak everything uploaded so far for
        // this one layer. `_layers[layerIdx]` is intentionally left at its already-zeroed slot
        // state on failure (never partially assigned), matching this method's own precondition
        // check above (`AttnNormWeightDevice != 0` means loaded) for the next
        // LoadSingleLayerWeightsFromGguf/FreeSingleLayerWeights call.
        var allocs = new List<nint>();
        try
        {
            _layers[layerIdx] = LoadLayerDevice(layerIdx, dataBase, tensors, Config,
                owned: new List<nint>(), allocs);
        }
        catch
        {
            for (int i = allocs.Count - 1; i >= 0; i--)
                FreeIfNonZeroValue(allocs[i]);
            throw;
        }
    }

    /// <summary>
    /// Frees the device weight bundle held for layer <paramref name="layerIdx"/> and
    /// zeroes its <see cref="DeviceLayer"/> slot, releasing the routed-expert raw-quant
    /// allocations (which dominate per-layer device footprint at Q6_K_XL scale).
    /// </summary>
    /// <param name="layerIdx">Zero-based absolute layer index.</param>
    internal void FreeSingleLayerWeights(int layerIdx)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)layerIdx >= (uint)_layers.Length)
            throw new ArgumentOutOfRangeException(nameof(layerIdx));

        _context.MakeCurrent();
        FreeLayer(ref _layers[layerIdx]);
        // FreeLayer leaves the struct fields zeroed (every FreeIfNonZero sets ref to 0)
        // but doesn't reset the optional sub-structs (Gdn / FullAttn). Clear them so a
        // subsequent LoadSingleLayerWeightsFromGguf can detect an empty slot.
        _layers[layerIdx] = default;
    }

    /// <summary>
    /// Runs a single layer (<paramref name="layerIdx"/>) of the Qwen3MoeHybrid block in
    /// isolation: copies <paramref name="hostInput"/> (a CPU-captured hidden-state row
    /// trace, shape <c>[seqLen, hiddenSize]</c>, F32 row-major) into device hidden state,
    /// runs <see cref="RunSingleLayerBody"/> for the given layer, and copies the result
    /// back into <paramref name="hostOutput"/>. The GDN recurrent state for this layer's
    /// ordinal is zeroed before the call so the run starts from a clean state — matching
    /// the start of a CPU full-forward where every layer's GDN state begins at zero.
    /// </summary>
    /// <param name="layerIdx">Zero-based absolute layer index.</param>
    /// <param name="hostInput">Input hidden state <c>[seqLen, hiddenSize]</c> F32 row-major.</param>
    /// <param name="positions">Per-token absolute positions (length seqLen).</param>
    /// <param name="kvCache">Optional KV cache. Pass <c>null</c> for the no-cache prefill fast path — recommended for parity testing to dodge the F16 KV cache sidecar.</param>
    /// <param name="hostOutput">Output hidden state <c>[seqLen, hiddenSize]</c> F32 row-major. Filled on return.</param>
    internal void RunIsolatedLayerFromHostInput(int layerIdx,
        ReadOnlySpan<float> hostInput, ReadOnlySpan<int> positions, IKvCache? kvCache,
        Span<float> hostOutput)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)layerIdx >= (uint)_layers.Length)
            throw new ArgumentOutOfRangeException(nameof(layerIdx));
        if (_layers[layerIdx].AttnNormWeightDevice == 0)
            throw new InvalidOperationException(
                $"Layer {layerIdx} weights are not loaded. Call LoadSingleLayerWeightsFromGguf first.");

        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        float eps = Config.NormEpsilon;
        int seqLen = positions.Length;
        long hiddenElems = (long)seqLen * hiddenSize;

        if (hostInput.Length != hiddenElems)
            throw new ArgumentException(
                $"hostInput length {hostInput.Length} != seqLen*hiddenSize = {hiddenElems}.",
                nameof(hostInput));
        if (hostOutput.Length != hiddenElems)
            throw new ArgumentException(
                $"hostOutput length {hostOutput.Length} != seqLen*hiddenSize = {hiddenElems}.",
                nameof(hostOutput));

        _context.MakeCurrent();
        _state.EnsureCapacity(seqLen);
        nint streamH = _stream.Handle;
        long hiddenBytes = hiddenElems * sizeof(float);

        // Reset the GDN state for this layer's ordinal — only matters for GDN layers, but
        // calling Reset() (which zeros all layers) is fine because the harness runs one
        // layer at a time and never depends on cross-call state.
        _gdnCache.Reset();

        // H2D copy hidden input.
        fixed (float* pIn = hostInput)
        {
            CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.HiddenState, (nint)pIn,
                (nuint)hiddenBytes, streamH).ThrowOnError();
        }
        // H2D copy positions (required by full-attn RoPE kernel).
        fixed (int* pPos = positions)
        {
            CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.PositionsDevice, (nint)pPos,
                (nuint)(seqLen * sizeof(int)), streamH).ThrowOnError();
        }

        RunSingleLayerBody(layerIdx, seqLen, positions, hiddenSize,
            numHeads, numKvHeads, headDim, eps, kvCache);

        // D2H copy hidden output.
        _stream.Synchronize();
        fixed (float* pOut = hostOutput)
        {
            CudaDriverApi.cuMemcpyDtoH_v2((nint)pOut, _state.HiddenState,
                (nuint)hiddenBytes).ThrowOnError();
        }
    }

    /// <summary>
    /// Applies the final RMSNorm + lm_head projection to a CPU-captured hidden state and
    /// returns the resulting logits. Used by the layer-by-layer harness to verify the
    /// output stage in isolation. Matches the tail of
    /// <see cref="Forward(System.ReadOnlySpan{int}, System.ReadOnlySpan{int}, int, IKvCache?)"/>
    /// after the per-layer loop.
    /// </summary>
    /// <param name="hostInputHidden">Input hidden state <c>[seqLen, hiddenSize]</c> F32.</param>
    /// <param name="seqLen">Number of rows in <paramref name="hostInputHidden"/>.</param>
    /// <param name="hostOutputLogits">Output logits <c>[seqLen, vocabSize]</c> F32. Filled on return.</param>
    internal void RunOutputProjectionFromHostInput(
        ReadOnlySpan<float> hostInputHidden, int seqLen, Span<float> hostOutputLogits)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int hiddenSize = Config.HiddenSize;
        int vocabSize = Config.VocabSize;
        float eps = Config.NormEpsilon;
        long hiddenElems = (long)seqLen * hiddenSize;
        long logitElems = (long)seqLen * vocabSize;
        if (hostInputHidden.Length != hiddenElems)
            throw new ArgumentException(
                $"hostInputHidden length {hostInputHidden.Length} != seqLen*hiddenSize = {hiddenElems}.",
                nameof(hostInputHidden));
        if (hostOutputLogits.Length != logitElems)
            throw new ArgumentException(
                $"hostOutputLogits length {hostOutputLogits.Length} != seqLen*vocabSize = {logitElems}.",
                nameof(hostOutputLogits));

        _context.MakeCurrent();
        _state.EnsureCapacity(seqLen);
        nint streamH = _stream.Handle;
        long hiddenBytes = hiddenElems * sizeof(float);

        fixed (float* pIn = hostInputHidden)
        {
            CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.HiddenState, (nint)pIn,
                (nuint)hiddenBytes, streamH).ThrowOnError();
        }
        _kernels.LaunchRmsNormF32(_state.HiddenState, _outputNormDevice, _state.HiddenState,
            hiddenSize, eps, seqLen, streamH);
        GemmLmHead(_outputDevice, _outputQt, _state.HiddenState, _state.Logits,
             _outputOutputDim, _outputInputDim, seqLen);

        _stream.Synchronize();
        fixed (float* pOut = hostOutputLogits)
        {
            CudaDriverApi.cuMemcpyDtoH_v2((nint)pOut, _state.Logits,
                (nuint)(logitElems * sizeof(float))).ThrowOnError();
        }
    }

    /// <summary>
    /// Reads the device's current free / total memory via <c>cuMemGetInfo</c>. Used by the
    /// layer-by-layer harness for VRAM bookkeeping at layer boundaries.
    /// </summary>
    /// <returns>(usedBytes, totalBytes) on the current CUDA device.</returns>
    internal (long Used, long Total) GetDeviceMemoryUsage()
    {
        _context.MakeCurrent();
        CudaDriverApi.cuMemGetInfo_v2(out nuint free, out nuint total).ThrowOnError();
        return ((long)(total - free), (long)total);
    }

    /// <summary>
    /// Embedding lookup helper for the layer-by-layer harness: copies the F32 embedding
    /// rows for the given token IDs into <paramref name="hostOutput"/>. Mirrors the first
    /// step of <see cref="Forward(System.ReadOnlySpan{int}, System.ReadOnlySpan{int}, int, IKvCache?)"/>
    /// so the harness can compare CUDA's layer-0 input against the CPU dump <c>token_embd</c>.
    /// </summary>
    /// <param name="tokenIds">Token IDs to look up.</param>
    /// <param name="hostOutput">Output buffer <c>[tokenIds.Length, hiddenSize]</c> F32.</param>
    internal void LookupEmbeddingsToHost(ReadOnlySpan<int> tokenIds, Span<float> hostOutput)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int hiddenSize = Config.HiddenSize;
        int seqLen = tokenIds.Length;
        long elems = (long)seqLen * hiddenSize;
        if (hostOutput.Length != elems)
            throw new ArgumentException(
                $"hostOutput length {hostOutput.Length} != seqLen*hiddenSize = {elems}.",
                nameof(hostOutput));

        _context.MakeCurrent();
        _state.EnsureCapacity(seqLen);
        nint streamH = _stream.Handle;
        fixed (int* pIds = tokenIds)
        {
            CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.TokenIdsDevice, (nint)pIds,
                (nuint)(seqLen * sizeof(int)), streamH).ThrowOnError();
        }
        if (_embedF32Device != 0)
        {
            _kernels.LaunchEmbeddingLookupF32(_embedF32Device, QuantizationType.F32,
                _state.TokenIdsDevice, _state.HiddenState, seqLen, hiddenSize, streamH);
        }
        else
        {
            Q4EmbedRows(tokenIds, seqLen);   // #2261
        }

        _stream.Synchronize();
        fixed (float* pOut = hostOutput)
        {
            CudaDriverApi.cuMemcpyDtoH_v2((nint)pOut, _state.HiddenState,
                (nuint)(elems * sizeof(float))).ThrowOnError();
        }
    }

    /// <summary>
    /// Builds a CUDA Qwen3MoeHybrid model from caller-owned, pre-dequantised F32 host weight
    /// pointers — the CUDA parallel of
    /// <see cref="Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(ModelConfig, Qwen3MoeLayerWeights[], float[], nint, QuantizationType, nint, QuantizationType, int, int)"/>.
    /// Uploads every weight to device memory and returns a fully self-contained model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Ownership.</b> Unlike <see cref="LoadFromGguf"/> which mmap-aliases the GGUF
    /// data region, this constructor <i>copies</i> every host buffer onto the device.
    /// The returned model OWNS every device allocation and frees them in
    /// <see cref="Dispose"/>. Host-side ownership of the input pointers stays with the
    /// caller — they may be freed as soon as this method returns.
    /// </para>
    /// <para>
    /// <b>F32 throughout.</b> Every projection is uploaded as raw F32 row-major bytes;
    /// <see cref="BuildRoutedMoeLayerWeights"/> automatically selects
    /// <see cref="MoePrecision.F32"/> when the routed-expert quant types are F32, avoiding
    /// the lossy F32→F16→F32 round-trip the quantized dispatch would otherwise apply.
    /// </para>
    /// <para>
    /// <b>Routed-expert layout.</b> The synthetic CPU fixture stores per-expert
    /// projections as <c>nint[]</c> of discontiguous F32 allocations (one per expert).
    /// We pack each expert's bytes contiguously into ONE fused device buffer per
    /// projection, in expert-major order, matching the GGUF mmap stride convention that
    /// <see cref="BuildRoutedMoeLayerWeights"/> already consumes (per-expert offset
    /// <c>= e * RowByteSize(M*K, F32) = e * M * K * 4</c>).
    /// </para>
    /// </remarks>
    /// <param name="config">Model configuration. Must have <see cref="Architecture.Qwen3MoeHybrid"/>.</param>
    /// <param name="layers">Per-layer weight bundle, length must equal <c>config.NumLayers</c>.</param>
    /// <param name="outputNormWeight">Final RMSNorm gain [hiddenSize] F32.</param>
    /// <param name="tokenEmbedWeight">Host F32 [vocab, hidden] token-embedding table.</param>
    /// <param name="tokenEmbedQuantType">Must be <see cref="QuantizationType.F32"/>.</param>
    /// <param name="outputWeight">Host F32 [vocab, hidden] lm_head — may alias <paramref name="tokenEmbedWeight"/> for tied embeddings.</param>
    /// <param name="outputQuantType">Must be <see cref="QuantizationType.F32"/>.</param>
    /// <param name="outputOutputDim">lm_head output dim (vocab size).</param>
    /// <param name="outputInputDim">lm_head input dim (hidden size).</param>
    /// <param name="deviceId">GPU device ordinal (0-based).</param>
    /// <param name="ptxDir">Directory containing compiled PTX. Null auto-detects.</param>
    internal static CudaQwen3MoeHybridTransformerModel BuildFromPrebuiltWeights(
        ModelConfig config,
        Qwen3MoeLayerWeights[] layers,
        float[] outputNormWeight,
        nint tokenEmbedWeight, QuantizationType tokenEmbedQuantType,
        nint outputWeight, QuantizationType outputQuantType, int outputOutputDim, int outputInputDim,
        int deviceId = 0, string? ptxDir = null)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(layers);
        ArgumentNullException.ThrowIfNull(outputNormWeight);
        if (config.Architecture != Architecture.Qwen3MoeHybrid)
            throw new ArgumentException(
                $"CudaQwen3MoeHybridTransformerModel requires Architecture.Qwen3MoeHybrid, got {config.Architecture}.",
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
        if (tokenEmbedQuantType != QuantizationType.F32)
            throw new ArgumentException(
                $"BuildFromPrebuiltWeights expects F32 tokenEmbedQuantType, got {tokenEmbedQuantType}.",
                nameof(tokenEmbedQuantType));
        if (outputQuantType != QuantizationType.F32)
            throw new ArgumentException(
                $"BuildFromPrebuiltWeights expects F32 outputQuantType, got {outputQuantType}.",
                nameof(outputQuantType));

        // #484: validate the PTX deployment BEFORE any CUDA resource exists. A bad or
        // incomplete ptxDir is by far the most common way this factory throws, and doing the
        // check up front means it can no longer orphan a context/stream/cuBLAS handle,
        // whatever the unwind path does (see CudaKernels.ResolveAndValidatePtxDirectory).
        ptxDir = CudaKernels.ResolveAndValidatePtxDirectory(ptxDir);

        // #383: context creation cannot leak on its own throw (nothing allocated yet), so it
        // stays outside the try/catch — everything created from here on is disposed on any
        // failure before rethrowing.
        var context = CudaContext.Create(deviceId);
        CudaStream? stream = null;
        CudaCublasHandle? cublas = null;
        CudaKernels? kernels = null;
        CudaQwen3MoeHybridForwardState? state = null;
        CudaGdnStateCache? gdnCache = null;
        CudaMoeScratch? moeScratch = null;
        var allocs = new List<nint>();
        try
        {
        stream = CudaStream.Create();
        cublas = CudaCublasHandle.Create();
        cublas.SetStream(stream);

        kernels = new CudaKernels(ptxDir);

        var layout = config.HybridLayout!;
        int hiddenSize = config.HiddenSize;
        int vocabSize = config.VocabSize;

        // ── Token embedding (F32 host → F32 device) ──
        long embTotalBytes = (long)vocabSize * hiddenSize * sizeof(float);
        nint tokenEmbedDevice = AllocDevice(embTotalBytes, allocs);
        CopyHtoD(tokenEmbedDevice, tokenEmbedWeight, embTotalBytes);

        // ── Output norm — F32 [hiddenSize] from managed array → device ──
        nint outputNormDevice = AllocDevice((long)hiddenSize * sizeof(float), allocs);
        unsafe
        {
            fixed (float* p = outputNormWeight)
            {
                CopyHtoD(outputNormDevice, (nint)p, (long)hiddenSize * sizeof(float));
            }
        }

        // ── lm_head ──
        // Detect aliasing: when the caller passed the same host pointer for embed and
        // lm_head we mirror the GGUF tied-embedding path (no second device alloc), so
        // Dispose() doesn't double-free.
        nint outputDevice;
        bool ownsOutputDevice;
        if (outputWeight == tokenEmbedWeight)
        {
            outputDevice = tokenEmbedDevice;
            ownsOutputDevice = false;
        }
        else
        {
            long outBytes = (long)outputOutputDim * outputInputDim * sizeof(float);
            outputDevice = AllocDevice(outBytes, allocs);
            CopyHtoD(outputDevice, outputWeight, outBytes);
            ownsOutputDevice = true;
        }

        // ── RoPE config (mirrors LoadFromGguf) ──
        int ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
        if ((ropeDim & 1) != 0)
            throw new ArgumentException(
                $"rope_dim={ropeDim} must be even for pair-wise rotation.", nameof(config));
        if (ropeDim > config.HeadDim)
            throw new ArgumentException(
                $"rope_dim={ropeDim} exceeds head_dim={config.HeadDim}.", nameof(config));
        float ropeTheta = config.RoPEConfig?.Theta ?? 10000.0f;

        // ── Per-layer device upload (host pointers → fresh device allocations) ──
        var deviceLayers = new DeviceLayer[config.NumLayers];
        var kvSlotForLayer = new int[config.NumLayers];
        int attentionLayerCount = 0;
        for (int i = 0; i < config.NumLayers; i++)
        {
            deviceLayers[i] = UploadLayerFromHost(i, layers[i], config, allocs);
            kvSlotForLayer[i] = layout.LayerKind[i] == HybridLayerKind.Attention
                ? attentionLayerCount++
                : -1;
        }

        // Account for the lm_head tile in the dequant scratch sizing. F16 element width
        // (2 bytes) — see _dequantScratchF16Weight field comment for the rewire rationale.

        // ── GDN ordinal count + state cache + scratch state ──
        int gdnLayerCount = 0;
        for (int i = 0; i < config.NumLayers; i++)
            if (layout.LayerKind[i] == HybridLayerKind.GatedDeltaNet) gdnLayerCount++;

        var gdn = config.GdnConfig!.Value;
        var moe = config.Moe!;
        state = new CudaQwen3MoeHybridForwardState(
            hiddenSize: hiddenSize,
            vocabSize: vocabSize,
            qElems: config.NumAttentionHeads * config.HeadDim,
            kvElems: config.NumKvHeads * config.HeadDim,
            convDim: (2 * gdn.NKHead + gdn.NVHead) * gdn.DState,
            dConv: gdn.DConv,
            nVHead: gdn.NVHead,
            nKHead: gdn.NKHead,
            dState: gdn.DState,
            moeNumExperts: moe.NumExperts,
            moeIntermediate: moe.MoeIntermediateSize,
            allocFullExpertDequantScratch: false);
        gdnCache = new CudaGdnStateCache(gdn, gdnLayerCount);
        moeScratch = new CudaMoeScratch();

        return new CudaQwen3MoeHybridTransformerModel(
            config, gguf: null, deviceLayers,
            tokenEmbedDevice, QuantizationType.F32, embTotalBytes,
            embedF32Device: 0, ownsEmbedF32: false,
            outputNormDevice,
            outputDevice, QuantizationType.F32, outputOutputDim, outputInputDim, ownsOutputDevice,
            kvSlotForLayer, attentionLayerCount,
            ropeTheta, ropeDim,
            state, gdnCache, stream, cublas, context, kernels, deviceId,
            moeScratch);
        }
        catch
        {
            moeScratch?.Dispose();
            gdnCache?.Dispose();
            state?.Dispose();
            for (int i = allocs.Count - 1; i >= 0; i--)
                FreeIfNonZeroValue(allocs[i]);
            kernels?.Dispose();
            cublas?.Dispose();
            stream?.Dispose();
            // CudaContext.Create (above) makes the context current on THIS thread, and this
            // catch runs synchronously on the same thread — no MakeCurrent() call is needed
            // here (matches #368's convention).
            context.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Uploads one <see cref="Qwen3MoeLayerWeights"/> bundle to device memory and returns
    /// a fully-populated <see cref="DeviceLayer"/>. Mirrors <see cref="LoadLayerDevice"/>
    /// but reads from caller-owned host F32 pointers instead of an mmap'd GGUF region.
    /// </summary>
    private static DeviceLayer UploadLayerFromHost(
        int layerIdx, Qwen3MoeLayerWeights host,
        ModelConfig config, List<nint> allocs)
    {
        int hiddenSize = config.HiddenSize;
        var layout = config.HybridLayout!;

        nint attnNormDevice = UploadF32Array(host.AttnNormWeight, allocs);
        nint postAttnNormDevice = UploadF32Array(host.PostAttnNormWeight, allocs);

        DeviceGdn? gdnDev = null;
        DeviceFullAttn? attnDev = null;
        switch (layout.LayerKind[layerIdx])
        {
            case HybridLayerKind.GatedDeltaNet:
                if (host.Gdn is null)
                    throw new ArgumentException(
                        $"Layer {layerIdx} is GDN in HybridLayout but Qwen3MoeLayerWeights.Gdn is null.",
                        nameof(host));
                gdnDev = UploadGdnLayer(host.Gdn, allocs);
                break;
            case HybridLayerKind.Attention:
                if (host.FullAttn is null)
                    throw new ArgumentException(
                        $"Layer {layerIdx} is Attention in HybridLayout but Qwen3MoeLayerWeights.FullAttn is null.",
                        nameof(host));
                attnDev = UploadFullAttnLayer(host.FullAttn, allocs);
                break;
            default:
                throw new InvalidOperationException(
                    $"Unexpected HybridLayerKind {layout.LayerKind[layerIdx]} at layer {layerIdx} in Qwen3MoeHybrid.");
        }

        DeviceMoe moeDev = UploadMoeLayerFromHost(host.Moe, hiddenSize, allocs);

        return new DeviceLayer
        {
            AttnNormWeightDevice = attnNormDevice,
            PostAttnNormWeightDevice = postAttnNormDevice,
            Gdn = gdnDev,
            FullAttn = attnDev,
            Moe = moeDev,
            // MoeHost is kept for descriptor metadata only — the actual weight bytes live on
            // device. Hand back the same host bundle the caller built so any downstream
            // diagnostic introspection sees consistent dim metadata.
            MoeHost = host.Moe,
        };
    }

    private static DeviceGdn UploadGdnLayer(GdnTokenMixingWeights gdn, List<nint> allocs)
    {
        // Quantised-projection upload: each projection's raw bytes already lay out in the
        // declared quant format ([M*K] elements packed via Dequantize.RowByteSize). The
        // Gemm() dispatcher reads QkvQt / GateQt / ... and routes through the matching
        // CUDA branch (decode-direct quantised GEMV, prefill F16-dequant + cuBLAS HGEMM,
        // or cuBLAS LinearF32 for the F32 fast path).
        nint qkvDevice = UploadProjectionPtr(gdn.QkvWeight, gdn.QkvOutputDim, gdn.QkvInputDim, gdn.QkvQuantType, allocs);
        nint gateDevice = UploadProjectionPtr(gdn.GateWeight, gdn.GateOutputDim, gdn.GateInputDim, gdn.GateQuantType, allocs);
        // #2089 (#2082): opt-in narrowing of exactly-BF16 F32 gates, both or neither (GemmGdnGateBf16 serves the pair).
        bool gatesNarrowed = GdnGateNarrowing.CanNarrowPair(GdnGateBf16NarrowEnabled,
            new(gdn.AlphaQuantType, gdn.AlphaInputDim, gdn.AlphaWeight, (long)gdn.AlphaInputDim * gdn.AlphaOutputDim),
            new(gdn.BetaQuantType, gdn.BetaInputDim, gdn.BetaWeight, (long)gdn.BetaInputDim * gdn.BetaOutputDim));
        nint alphaDevice = UploadGdnGate(gdn.AlphaWeight, gdn.AlphaOutputDim, gdn.AlphaInputDim, gdn.AlphaQuantType, gatesNarrowed, allocs, out var alphaQt);
        nint betaDevice = UploadGdnGate(gdn.BetaWeight, gdn.BetaOutputDim, gdn.BetaInputDim, gdn.BetaQuantType, gatesNarrowed, allocs, out var betaQt);
        nint outDevice = UploadProjectionPtr(gdn.OutWeight, gdn.OutOutputDim, gdn.OutInputDim, gdn.OutQuantType, allocs);

        nint conv1dWeightDevice = UploadF32Array(gdn.Conv1dWeight, allocs);
        nint conv1dBiasDevice = UploadF32Array(gdn.Conv1dBias, allocs);
        nint aDevice = UploadF32Array(gdn.A, allocs);
        nint dtBiasDevice = UploadF32Array(gdn.DtBias, allocs);
        nint ssmNormDevice = UploadF32Array(gdn.SsmNormWeight, allocs);


        return new DeviceGdn
        {
            QkvDevice = qkvDevice, QkvQt = gdn.QkvQuantType,
            QkvInputDim = gdn.QkvInputDim, QkvOutputDim = gdn.QkvOutputDim,

            GateDevice = gateDevice, GateQt = gdn.GateQuantType,
            GateInputDim = gdn.GateInputDim, GateOutputDim = gdn.GateOutputDim,

            AlphaDevice = alphaDevice, AlphaQt = alphaQt,
            AlphaInputDim = gdn.AlphaInputDim, AlphaOutputDim = gdn.AlphaOutputDim,

            BetaDevice = betaDevice, BetaQt = betaQt,
            BetaInputDim = gdn.BetaInputDim, BetaOutputDim = gdn.BetaOutputDim,
            GatesNarrowedToBf16 = gatesNarrowed,

            Conv1dWeightDevice = conv1dWeightDevice,
            Conv1dBiasDevice = conv1dBiasDevice,
            ADevice = aDevice,
            DtBiasDevice = dtBiasDevice,
            SsmNormDevice = ssmNormDevice,

            OutDevice = outDevice, OutQt = gdn.OutQuantType,
            OutInputDim = gdn.OutInputDim, OutOutputDim = gdn.OutOutputDim,
        };
    }

    private static DeviceFullAttn UploadFullAttnLayer(Qwen3FullAttnWeights attn, List<nint> allocs)
    {
        // Quant-aware upload: see UploadGdnLayer for rationale; the QQt/KQt/VQt/OQt fields
        // drive Gemm() dispatch in the per-layer body.
        nint qDevice = UploadProjectionPtr(attn.QWeight, attn.QOutputDim, attn.QInputDim, attn.QQuantType, allocs);
        nint kDevice = UploadProjectionPtr(attn.KWeight, attn.KOutputDim, attn.KInputDim, attn.KQuantType, allocs);
        nint vDevice = UploadProjectionPtr(attn.VWeight, attn.VOutputDim, attn.VInputDim, attn.VQuantType, allocs);
        nint oDevice = UploadProjectionPtr(attn.OWeight, attn.OOutputDim, attn.OInputDim, attn.OQuantType, allocs);

        nint qNormDevice = UploadF32Array(attn.QNormWeight, allocs);
        nint kNormDevice = UploadF32Array(attn.KNormWeight, allocs);


        return new DeviceFullAttn
        {
            QDevice = qDevice, QQt = attn.QQuantType,
            QInputDim = attn.QInputDim, QOutputDim = attn.QOutputDim,

            KDevice = kDevice, KQt = attn.KQuantType,
            KInputDim = attn.KInputDim, KOutputDim = attn.KOutputDim,

            VDevice = vDevice, VQt = attn.VQuantType,
            VInputDim = attn.VInputDim, VOutputDim = attn.VOutputDim,

            ODevice = oDevice, OQt = attn.OQuantType,
            OInputDim = attn.OInputDim, OOutputDim = attn.OOutputDim,

            NumKvHeads = attn.NumKvHeads,
            QNormDevice = qNormDevice,
            KNormDevice = kNormDevice,
        };
    }

    /// <summary>
    /// Packs per-expert discontiguous F32 host pointers (one nint per expert) into a
    /// single contiguous device buffer per projection, matching the GGUF fused-expert
    /// stride convention <see cref="BuildRoutedMoeLayerWeights"/> consumes. F32 router
    /// gate, shared-expert F32 projections, and the optional shared-expert sigmoid gate
    /// are uploaded one-shot from their managed-array hosts.
    /// </summary>
    private static DeviceMoe UploadMoeLayerFromHost(MoeLayerWeights moe, int hiddenSize, List<nint> allocs)
    {
        int E = moe.NumExperts;
        int I = moe.IntermediateSize;
        if (moe.W1.Length != E || moe.W2.Length != E || moe.W3.Length != E)
            throw new ArgumentException(
                $"MoeLayerWeights expert pointer arrays must each have NumExperts={E} entries " +
                $"(W1={moe.W1.Length}, W2={moe.W2.Length}, W3={moe.W3.Length}).", nameof(moe));

        // #427 (cross-backend): the length check above passes for an array of NULL pointers,
        // which a quant-expert loader produces. This path is F32-only, so those would be
        // copied verbatim — silent corruption, not a crash.
        MoeLayerWeights.ValidateF32ExpertSource(moe.W1, E, "ffn_gate_exps.weight");
        MoeLayerWeights.ValidateF32ExpertSource(moe.W3, E, "ffn_up_exps.weight");
        MoeLayerWeights.ValidateF32ExpertSource(moe.W2, E, "ffn_down_exps.weight");

        // Router gate [E, hidden]: F32 by default; Q8_0 on DOTLLM_MOE_ROUTER=q8_0 (#2239).
        nint gateRouterDevice = UploadRouter(moe, hiddenSize, allocs, out var gateRouterQt);

        // Routed experts — concatenate W1/W3 ([I, hidden]) and W2 ([hidden, I]) into fused
        // device buffers. Per-expert byte stride = M*K*4 (F32). The forward path in
        // BuildRoutedMoeLayerWeights pulls per-expert pointers at e * stride.
        // W1 = gate proj, W3 = up proj, W2 = down proj (verified against the CPU oracle's
        // MoeSwiGluMlp.ExecuteRoutedFromAssignments mapping at
        // Qwen3MoeHybridTransformerModel.cs:1006-1008).
        long gateBytesPerExpert = (long)I * hiddenSize * sizeof(float);
        long upBytesPerExpert = gateBytesPerExpert;
        long downBytesPerExpert = (long)hiddenSize * I * sizeof(float);

        nint gateExpsDevice = AllocDevice((long)E * gateBytesPerExpert, allocs);
        nint upExpsDevice = AllocDevice((long)E * upBytesPerExpert, allocs);
        nint downExpsDevice = AllocDevice((long)E * downBytesPerExpert, allocs);
        for (int e = 0; e < E; e++)
        {
            CopyHtoD(gateExpsDevice + (nint)(e * gateBytesPerExpert), moe.W1[e], gateBytesPerExpert);
            CopyHtoD(upExpsDevice + (nint)(e * upBytesPerExpert), moe.W3[e], upBytesPerExpert);
            CopyHtoD(downExpsDevice + (nint)(e * downBytesPerExpert), moe.W2[e], downBytesPerExpert);
        }


        // Shared experts — F32 [sI, hidden] / [hidden, sI] managed pointers.
        int numShared = moe.NumSharedExperts;
        if (numShared > 1)
            throw new NotSupportedException(
                $"CUDA Qwen3MoeHybrid shared-expert path handles at most one shared expert; " +
                $"got {numShared}. Extend ForwardSharedExpertF32 to loop and accumulate.");
        nint[] sharedGateDevice = new nint[numShared];
        nint[] sharedUpDevice = new nint[numShared];
        nint[] sharedDownDevice = new nint[numShared];
        long sharedFloats = (long)moe.SharedIntermediateSize * hiddenSize;
        for (int s = 0; s < numShared; s++)
        {
            sharedGateDevice[s] = UploadF32Ptr(moe.SharedGateProj[s], sharedFloats, allocs);
            sharedUpDevice[s] = UploadF32Ptr(moe.SharedUpProj[s], sharedFloats, allocs);
            sharedDownDevice[s] = UploadF32Ptr(moe.SharedDownProj[s], sharedFloats, allocs);
        }

        nint sharedExpertGateDevice = 0;
        if (moe.SharedExpertGate is not null)
            sharedExpertGateDevice = UploadF32Array(moe.SharedExpertGate, allocs);

        return new DeviceMoe
        {
            GateRouterDevice = gateRouterDevice, GateRouterQt = gateRouterQt,
            NumExperts = E,
            NumExpertsPerTok = moe.NumExpertsPerTok,
            IntermediateSize = I,
            NormTopKProb = moe.NormTopKProb,

            GateExpsDevice = gateExpsDevice, GateExpsQt = QuantizationType.F32,
            GateExpsMDim = I, GateExpsKDim = hiddenSize,

            UpExpsDevice = upExpsDevice, UpExpsQt = QuantizationType.F32,
            UpExpsMDim = I, UpExpsKDim = hiddenSize,

            DownExpsDevice = downExpsDevice, DownExpsQt = QuantizationType.F32,
            DownExpsMDim = hiddenSize, DownExpsKDim = I,

            SharedGateDevice = sharedGateDevice,
            SharedUpDevice = sharedUpDevice,
            SharedDownDevice = sharedDownDevice,
            SharedIntermediateSize = moe.SharedIntermediateSize,
            SharedExpertGateDevice = sharedExpertGateDevice,
        };
    }

    /// <summary>Allocates a device F32 buffer and copies <paramref name="elemCount"/> floats from <paramref name="hostF32Ptr"/>.</summary>
    private static nint UploadF32Ptr(nint hostF32Ptr, long elemCount, List<nint>? allocs = null)
    {
        long bytes = elemCount * sizeof(float);
        nint device = AllocDevice(bytes, allocs);
        CopyHtoD(device, hostF32Ptr, bytes);
        return device;
    }

    /// <summary>
    /// Allocates a device buffer sized for an <c>[m, k]</c> row-major weight matrix in the
    /// declared quantisation format and copies the raw bytes from host. The byte count is
    /// <c>RowByteSize(k, qt) * m</c> — so K-quants (block size 256) and Q8_0 (block size 32)
    /// use their packed block byte layout, F16 uses 2 bytes/elem, F32 uses 4. The Gemm()
    /// dispatcher (see file header) then routes each call by the matching DeviceGdn /
    /// DeviceFullAttn QuantType field to the correct CUDA branch.
    /// </summary>
    /// <param name="hostPtr">Host base pointer of the row-major weight matrix, <c>RowByteSize(k, qt) * m</c> bytes.</param>
    /// <param name="m">Output dim (rows).</param>
    /// <param name="k">Input/contraction dim (columns per row of un-quantised view).</param>
    /// <param name="qt">Quantisation format of the row bytes.</param>
    /// <param name="allocs">#383 allocation ledger — see <see cref="AllocDevice"/>.</param>
    private static nint UploadProjectionPtr(nint hostPtr, int m, int k, QuantizationType qt, List<nint>? allocs = null)
    {
        long bytes = Dequantize.RowByteSize(k, qt) * m;
        nint device = AllocDevice(bytes, allocs);
        CopyHtoD(device, hostPtr, bytes);
        return device;
    }

    /// <summary>#2089 (#2082): <c>DOTLLM_CUDA_GDN_GATE_BF16_NARROW=1</c> stores exactly-BF16 F32 GDN gates as BF16 on device. Opt-in until it has run on a CUDA GPU.</summary>
    internal static bool GdnGateBf16NarrowEnabled { get; set; } = GdnGateNarrowing.EnvEnabled("DOTLLM_CUDA_GDN_GATE_BF16_NARROW", defaultOn: false);

    /// <summary>Uploads an alpha/beta gate; with <paramref name="narrow"/> (a pair already checked by <see cref="GdnGateNarrowing.CanNarrowPair"/>) the device copy is BF16.</summary>
    private static nint UploadGdnGate(nint hostPtr, int m, int k, QuantizationType declared, bool narrow, List<nint> allocs, out QuantizationType qt)
    {
        qt = declared;
        if (!narrow)
            return UploadProjectionPtr(hostPtr, m, k, declared, allocs);
        long count = (long)m * k;
        // Aligned native scratch, never a managed array (CLAUDE.md memory rules); freed as soon as the copy is on the device.
        nint host = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)(count * sizeof(ushort)), 64);
        try
        {
            GdnGateNarrowing.NarrowToBf16(hostPtr, (ushort*)host, count);
            nint device = AllocDevice(count * sizeof(ushort), allocs);
            CopyHtoD(device, host, count * sizeof(ushort));
            qt = QuantizationType.BF16;
            return device;
        }
        finally { System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)host); }
    }

    private nint _gateWidenScratch;
    private long _gateWidenScratchElems;

    /// <summary>
    /// #2089 (#2082): runs a narrowed (BF16-on-device) GDN gate. The gate is tiny (NVHead x hidden), so it is widened into a bounded, admitted, grow-only
    /// F32 scratch (BF16 to F32 is an exact shift) and run through the same cuBLAS LinearF32 as an F32-declared gate, so the result is bit-identical to
    /// the F32 route (the F16 dequant route a BF16 tensor takes through <see cref="Gemm"/> would also round the activations to F16).
    /// </summary>
    private void GemmGdnGateBf16(nint weightBf16, nint x, nint y, int m, int k, int seqLen)
    {
        long elems = (long)m * k;
        EnsureGateWidenScratch(elems);
        nint streamH = _stream.Handle;
        _kernels.LaunchDequantToF32(weightBf16, QuantizationType.BF16, _gateWidenScratch, checked((int)elems), streamH);
        CudaGemm.LinearF32(_cublas.Handle, x, _gateWidenScratch, y, seqLen, k, m, streamH);
    }

    private void EnsureGateWidenScratch(long elems)
    {
        if (elems > _gateWidenScratchElems)
        {
            FreeIfNonZero(ref _gateWidenScratch);
            _gateWidenScratchElems = 0;
            AdmitDeviceGrowth(elems * sizeof(float), $"GDN gate BF16->F32 scratch ({elems:N0} elements)");
            _gateWidenScratch = AllocDevice(elems * sizeof(float));
            _gateWidenScratchElems = elems;
            // CLAUDE.md rule 2: a widened scratch is an expansion; log its byte cost (bounded, grow-only, one gate at a time).
            Console.Error.WriteLine(
                $"[dotLLM.Cuda] GDN gates are stored BF16 (DOTLLM_CUDA_GDN_GATE_BF16_NARROW=1) and widened per call into an F32 scratch: {elems * sizeof(float):N0} bytes " +
                $"({elems:N0} elements, grow-only, one gate at a time) (issue #2089).");
        }
    }

    /// <summary>Allocates a device F32 buffer and copies a managed <c>float[]</c> into it.</summary>
    private static nint UploadF32Array(ReadOnlySpan<float> hostArray, List<nint>? allocs = null)
    {
        long bytes = (long)hostArray.Length * sizeof(float);
        nint device = AllocDevice(bytes, allocs);
        unsafe
        {
            fixed (float* p = hostArray)
            {
                CopyHtoD(device, (nint)p, bytes);
            }
        }
        return device;
    }

    // ──────────────────────────────────────────────────────────────────────
    //  Per-layer loaders (host → device upload of raw quant bytes)
    // ──────────────────────────────────────────────────────────────────────

    private static DeviceLayer LoadLayerDevice(
        int layerIdx, GgufDataBase dataBase,
        IReadOnlyDictionary<string, GgufTensorDescriptor> tensors,
        ModelConfig config, List<nint> owned, List<nint> allocs, bool qwen4Exp = false, bool hostExperts = false, bool edge0 = false)
    {
        string prefix = $"blk.{layerIdx}";
        int hiddenSize = config.HiddenSize;
        var layout = config.HybridLayout!;

        // Norms — F32 [hiddenSize]. qwen4exp has none: the gated residual's group norm replaces both (#2168).
        nint attnNormDevice = 0, postAttnNormDevice = 0;
        if (!qwen4Exp)
        {
            var attnNormDesc = tensors[$"{prefix}.attn_norm.weight"];
            attnNormDevice = UploadF32Tensor(dataBase, attnNormDesc, hiddenSize, allocs);
            var postNormDesc = tensors[$"{prefix}.post_attention_norm.weight"];
            postAttnNormDevice = UploadF32Tensor(dataBase, postNormDesc, hiddenSize, allocs);
        }

        DeviceGdn? gdnDev = null;
        DeviceFullAttn? attnDev = null;
        switch (layout.LayerKind[layerIdx])
        {
            case HybridLayerKind.GatedDeltaNet:
                gdnDev = LoadGdnLayerDevice(prefix, dataBase, tensors, config, allocs);
                break;
            case HybridLayerKind.Attention:
                attnDev = LoadFullAttnLayerDevice(prefix, dataBase, tensors, config,
                    layout.HeadCountKv[layerIdx], allocs);
                break;
            default:
                throw new InvalidOperationException(
                    $"Unexpected HybridLayerKind {layout.LayerKind[layerIdx]} at layer {layerIdx} in Qwen3MoeHybrid.");
        }

        if (edge0)
        {
            // #2183: no routed banks, no F32 router: the BF16 router is read in place by the host and D / U / the experts come from the pack; only the shared expert is uploaded.
            return new DeviceLayer
            {
                AttnNormWeightDevice = attnNormDevice,
                PostAttnNormWeightDevice = postAttnNormDevice,
                Gdn = gdnDev,
                FullAttn = attnDev,
                Moe = UploadEdge0SharedMoe(layerIdx, dataBase, tensors, config, allocs),
            };
        }

        // Routed-expert raw-quant view + shared expert F32 weights (small).
        MoeLayerWeights moeHost = TransformerWeights.LoadDeepSeekMoeLayer(
            layerIdx, dataBase, tensors, config, owned, skipRoutedF32Only: true,
            skipSharedDequant: qwen4Exp ? true : null);   // #2184: qwen4exp reads the raw shared-expert blocks; no host F32 copy
        DeviceMoe moeDev = UploadMoeLayer(moeHost, hiddenSize, allocs, uploadRouted: !hostExperts, sharedRaw: qwen4Exp);   // #2184: CPU-expert layers keep their banks in the mmap

        return new DeviceLayer
        {
            AttnNormWeightDevice = attnNormDevice,
            PostAttnNormWeightDevice = postAttnNormDevice,
            Gdn = gdnDev,
            FullAttn = attnDev,
            Moe = moeDev,
            MoeHost = moeHost,
        };
    }

    private static DeviceGdn LoadGdnLayerDevice(
        string prefix, GgufDataBase dataBase,
        IReadOnlyDictionary<string, GgufTensorDescriptor> tensors,
        ModelConfig config, List<nint> allocs)
    {
        var gdn = config.GdnConfig!.Value;
        int convDim = (2 * gdn.NKHead + gdn.NVHead) * gdn.DState;

        var qkvDesc = tensors[$"{prefix}.attn_qkv.weight"];
        var gateDesc = tensors[$"{prefix}.attn_gate.weight"];
        var alphaDesc = tensors[$"{prefix}.ssm_alpha.weight"];
        var betaDesc = tensors[$"{prefix}.ssm_beta.weight"];
        var conv1dWDesc = tensors[$"{prefix}.ssm_conv1d.weight"];
        var aDesc = tensors[$"{prefix}.ssm_a"];
        var dtBDesc = tensors[$"{prefix}.ssm_dt.bias"];
        var ssmNormDesc = tensors[$"{prefix}.ssm_norm.weight"];
        var outDesc = tensors[$"{prefix}.ssm_out.weight"];

        // Quantized projections — upload raw bytes.
        nint qkvDevice = UploadRawTensor(dataBase, qkvDesc, allocs);
        nint gateDevice = UploadRawTensor(dataBase, gateDesc, allocs);
        // #2089 (#2082): opt-in narrowing of exactly-BF16 F32 gates, both or neither (GemmGdnGateBf16 serves the pair).
        bool gatesNarrowed = GdnGateNarrowing.CanNarrowPair(GdnGateBf16NarrowEnabled,
            GdnGateNarrowing.GateOf(alphaDesc, GdnGateBf16NarrowEnabled ? dataBase.Of(alphaDesc) : 0),
            GdnGateNarrowing.GateOf(betaDesc, GdnGateBf16NarrowEnabled ? dataBase.Of(betaDesc) : 0));
        var (alphaM, alphaK) = GdnGateNarrowing.UploadDims(alphaDesc);
        var (betaM, betaK) = GdnGateNarrowing.UploadDims(betaDesc);
        nint alphaDevice = UploadGdnGate(dataBase.Of(alphaDesc), alphaM, alphaK, alphaDesc.QuantizationType, gatesNarrowed, allocs, out var alphaQt);
        nint betaDevice = UploadGdnGate(dataBase.Of(betaDesc), betaM, betaK, betaDesc.QuantizationType, gatesNarrowed, allocs, out var betaQt);
        nint outDevice = UploadRawTensor(dataBase, outDesc, allocs);

        // Conv1d weight — F32 [DConv, convDim]; CPU oracle host-dequants then we H2D.
        nint conv1dWeightDevice = UploadF32Tensor(dataBase, conv1dWDesc, gdn.DConv * convDim, allocs);
        // Conv bias is zero-filled (GDN has no conv bias tensor).
        nint conv1dBiasDevice = AllocDevice((long)convDim * sizeof(float), allocs);
        CudaDriverApi.cuMemsetD8_v2(conv1dBiasDevice, 0, (nuint)((long)convDim * sizeof(float)))
            .ThrowOnError();

        // Small F32 scalars — A, dt_bias, ssm_norm.
        // #1794: the official Clover GGUF stores the raw A_log under ssm_a; the GDN kernels expect qwen35moe's -exp(A_log).
        float[] aHost = new float[gdn.NVHead];
        Dequantize.ToFloat32(dataBase.Of(aDesc), gdn.NVHead, aDesc.QuantizationType, aHost);
        if (CloverGgufConventions.SsmAIsALog(config, tensors, prefix, aHost))
            CloverGgufConventions.ALogToSsmA(aHost);
        nint aDevice = UploadF32Array(aHost, allocs);
        nint dtBiasDevice = UploadF32Tensor(dataBase, dtBDesc, gdn.NVHead, allocs);
        nint ssmNormDevice = UploadF32Tensor(dataBase, ssmNormDesc, gdn.DState, allocs);


        return new DeviceGdn
        {
            QkvDevice = qkvDevice, QkvQt = qkvDesc.QuantizationType,
            QkvInputDim = qkvDesc.Shape[0], QkvOutputDim = qkvDesc.Shape[1],

            GateDevice = gateDevice, GateQt = gateDesc.QuantizationType,
            GateInputDim = gateDesc.Shape[0], GateOutputDim = gateDesc.Shape[1],

            AlphaDevice = alphaDevice, AlphaQt = alphaQt,
            AlphaInputDim = alphaDesc.Shape[0], AlphaOutputDim = alphaDesc.Shape[1],

            BetaDevice = betaDevice, BetaQt = betaQt,
            BetaInputDim = betaDesc.Shape[0], BetaOutputDim = betaDesc.Shape[1],
            GatesNarrowedToBf16 = gatesNarrowed,

            Conv1dWeightDevice = conv1dWeightDevice,
            Conv1dBiasDevice = conv1dBiasDevice,
            ADevice = aDevice,
            DtBiasDevice = dtBiasDevice,
            SsmNormDevice = ssmNormDevice,

            OutDevice = outDevice, OutQt = outDesc.QuantizationType,
            OutInputDim = outDesc.Shape[0], OutOutputDim = outDesc.Shape[1],
        };
    }

    private static DeviceFullAttn LoadFullAttnLayerDevice(
        string prefix, GgufDataBase dataBase,
        IReadOnlyDictionary<string, GgufTensorDescriptor> tensors,
        ModelConfig config, int numKvHeads, List<nint> allocs)
    {
        var q = tensors[$"{prefix}.attn_q.weight"];
        var k = tensors[$"{prefix}.attn_k.weight"];
        var v = tensors[$"{prefix}.attn_v.weight"];
        var o = tensors[$"{prefix}.attn_output.weight"];

        int expectedQGateOut = 2 * config.NumAttentionHeads * config.HeadDim;
        if (q.Shape[1] != expectedQGateOut)
        {
            throw new InvalidDataException(
                $"{prefix}.attn_q.weight has output dim {q.Shape[1]} but qwen35moe expects " +
                $"{expectedQGateOut} = 2 * {config.NumAttentionHeads} * {config.HeadDim} (Q+Gate fused).");
        }

        nint qDevice = UploadRawTensor(dataBase, q, allocs);
        nint kDevice = UploadRawTensor(dataBase, k, allocs);
        nint vDevice = UploadRawTensor(dataBase, v, allocs);
        nint oDevice = UploadRawTensor(dataBase, o, allocs);

        nint qNormDevice = UploadF32Tensor(dataBase, tensors[$"{prefix}.attn_q_norm.weight"], config.HeadDim, allocs);
        nint kNormDevice = UploadF32Tensor(dataBase, tensors[$"{prefix}.attn_k_norm.weight"], config.HeadDim, allocs);


        return new DeviceFullAttn
        {
            QDevice = qDevice, QQt = q.QuantizationType,
            QInputDim = q.Shape[0], QOutputDim = q.Shape[1],

            KDevice = kDevice, KQt = k.QuantizationType,
            KInputDim = k.Shape[0], KOutputDim = k.Shape[1],

            VDevice = vDevice, VQt = v.QuantizationType,
            VInputDim = v.Shape[0], VOutputDim = v.Shape[1],

            ODevice = oDevice, OQt = o.QuantizationType,
            OInputDim = o.Shape[0], OOutputDim = o.Shape[1],

            NumKvHeads = numKvHeads,
            QNormDevice = qNormDevice,
            KNormDevice = kNormDevice,
        };
    }

    /// <summary>
    /// Uploads the router (<c>ffn_gate_inp</c>) of one MoE layer: the host Q8_0 copy (<see cref="MoeLayerWeights.GateQ8"/>, same bytes the CPU and Vulkan read) or, with
    /// <c>DOTLLM_MOE_ROUTER=f32</c> / a hidden size that is not a multiple of 32, the F32 matrix.
    /// </summary>
    private static nint UploadRouter(MoeLayerWeights moe, int hiddenSize, List<nint> allocs, out QuantizationType qt)
    {
        long elems = (long)moe.NumExperts * hiddenSize;
        nint bf16 = moe.GateBf16(moe.NumExperts, hiddenSize);
        if (bf16 != 0)
        {
            // BF16 router (the default when the F32 router is exactly BF16): 2 bytes per element on device, read in place by moe_router_bf16_f32in; no F32 device copy exists.
            qt = QuantizationType.BF16;
            nint devBf = AllocDevice(elems * 2, allocs);
            CopyHtoD(devBf, bf16, elems * 2);
            return devBf;
        }
        nint q8 = moe.GateQ8(moe.NumExperts, hiddenSize);
        if (q8 != 0)
        {
            qt = QuantizationType.Q8_0;
            long bytes = Dequantize.RowByteSize(elems, QuantizationType.Q8_0);
            nint dev = AllocDevice(bytes, allocs);
            CopyHtoD(dev, q8, bytes);
            return dev;
        }
        qt = QuantizationType.F32;
        nint f32 = AllocDevice(elems * sizeof(float), allocs);
        fixed (float* pGate = moe.Gate) CopyHtoD(f32, (nint)pGate, elems * sizeof(float));
        return f32;
    }

    /// <summary>
    /// Uploads the per-layer MoE weights to device. Routed experts are stored as raw
    /// quant bytes (host mmap → device). Shared expert F32 dequants are uploaded as F32.
    /// The router gate.weight is F32 (already produced by the CPU loader).
    /// </summary>
    private static DeviceMoe UploadMoeLayer(MoeLayerWeights moe, int hiddenSize, List<nint> allocs, bool uploadRouted = true, bool sharedRaw = false)
    {
        // Router gate weight [numExperts, hiddenSize]: F32 by default; Q8_0 with DOTLLM_MOE_ROUTER=q8_0 (#2239).
        nint gateDevice = UploadRouter(moe, hiddenSize, allocs, out var gateRouterQt);

        // Routed expert raw quant views — single contiguous H2D per fused-experts tensor.
        long gateExpsBytes = Dequantize.RowByteSize(moe.GateExpsKDim, moe.GateExpsRawQt) *
                             moe.GateExpsMDim * moe.NumExperts;
        long upExpsBytes = Dequantize.RowByteSize(moe.UpExpsKDim, moe.UpExpsRawQt) *
                           moe.UpExpsMDim * moe.NumExperts;
        long downExpsBytes = Dequantize.RowByteSize(moe.DownExpsKDim, moe.DownExpsRawQt) *
                             moe.DownExpsMDim * moe.NumExperts;

        // #383: these three fused-expert tensors are the largest allocations in the whole
        // model (multi-GB each at qwen35moe scale) — exactly where a device-OOM throw is most
        // likely to occur, and exactly the buffers a leak here would be most expensive to lose.
        nint gateExpsDevice = 0, upExpsDevice = 0, downExpsDevice = 0;
        if (uploadRouted)
        {
            gateExpsDevice = AllocDevice(gateExpsBytes, allocs);
            upExpsDevice = AllocDevice(upExpsBytes, allocs);
            downExpsDevice = AllocDevice(downExpsBytes, allocs);
            CopyHtoD(gateExpsDevice, moe.GateExpsRaw, gateExpsBytes);
            CopyHtoD(upExpsDevice, moe.UpExpsRaw, upExpsBytes);
            CopyHtoD(downExpsDevice, moe.DownExpsRaw, downExpsBytes);
        }


        // Shared experts: F32 pointers from the CPU loader → device F32.
        // Qwen3.6-A3B ships exactly one shared expert (verified from the Q6_K_XL GGUF
        // metadata: qwen35moe.expert_shared_feed_forward_length = 512, single tensor).
        // ForwardSharedExpertF32 below only walks index 0 — if a future variant ships
        // multiple shared experts the cross-expert accumulation would be silently dropped.
        // Fail loud at load.
        int numShared = moe.NumSharedExperts;
        if (numShared > 1)
            throw new NotSupportedException(
                $"CUDA Qwen3MoeHybrid shared-expert path handles at most one shared expert; " +
                $"got {numShared}. Extend ForwardSharedExpertF32 to loop and accumulate.");
        nint[] sharedGateDevice = new nint[numShared];
        nint[] sharedUpDevice = new nint[numShared];
        nint[] sharedDownDevice = new nint[numShared];
        long sharedHiddenIntFloats = (long)moe.SharedIntermediateSize * hiddenSize;
        // #2184: qwen4exp keeps the shared expert in the file's quantization (raw blocks; the GEMMs dequantize in registers / per tile).
        bool raw = sharedRaw && numShared == 1 && moe.SharedGateRaw is { Length: 1 } && moe.SharedGateRaw[0] != 0
            && moe.SharedUpRaw is { Length: 1 } && moe.SharedUpRaw[0] != 0 && moe.SharedDownRaw is { Length: 1 } && moe.SharedDownRaw[0] != 0;
        if (sharedRaw && numShared > 0 && !raw)
            throw new InvalidDataException("Qwen4Exp CUDA: the shared expert has no raw tensor views (the loader skipped its F32 copy); cannot upload it.");
        for (int s = 0; s < numShared && raw; s++)
        {
            long gb = Dequantize.RowByteSize(hiddenSize, moe.SharedGateRawQt) * moe.SharedIntermediateSize;
            long ub = Dequantize.RowByteSize(hiddenSize, moe.SharedUpRawQt) * moe.SharedIntermediateSize;
            long db = Dequantize.RowByteSize(moe.SharedIntermediateSize, moe.SharedDownRawQt) * hiddenSize;
            sharedGateDevice[s] = AllocDevice(gb, allocs); CopyHtoD(sharedGateDevice[s], moe.SharedGateRaw[s], gb);
            sharedUpDevice[s] = AllocDevice(ub, allocs); CopyHtoD(sharedUpDevice[s], moe.SharedUpRaw[s], ub);
            sharedDownDevice[s] = AllocDevice(db, allocs); CopyHtoD(sharedDownDevice[s], moe.SharedDownRaw[s], db);
        }
        for (int s = 0; s < numShared && !raw; s++)
        {
            sharedGateDevice[s] = AllocDevice(sharedHiddenIntFloats * sizeof(float), allocs);
            CopyHtoD(sharedGateDevice[s], moe.SharedGateProj[s], sharedHiddenIntFloats * sizeof(float));
            sharedUpDevice[s] = AllocDevice(sharedHiddenIntFloats * sizeof(float), allocs);
            CopyHtoD(sharedUpDevice[s], moe.SharedUpProj[s], sharedHiddenIntFloats * sizeof(float));
            sharedDownDevice[s] = AllocDevice(sharedHiddenIntFloats * sizeof(float), allocs);
            CopyHtoD(sharedDownDevice[s], moe.SharedDownProj[s], sharedHiddenIntFloats * sizeof(float));
        }

        // Optional Qwen1.5-MoE shared-expert sigmoid gate [hiddenSize] F32.
        nint sharedExpertGateDevice = 0;
        if (moe.SharedExpertGate is not null)
        {
            sharedExpertGateDevice = AllocDevice((long)hiddenSize * sizeof(float), allocs);
            fixed (float* pGateShared = moe.SharedExpertGate)
            {
                CopyHtoD(sharedExpertGateDevice, (nint)pGateShared, (long)hiddenSize * sizeof(float));
            }
        }

        return new DeviceMoe
        {
            GateRouterDevice = gateDevice, GateRouterQt = gateRouterQt,
            NumExperts = moe.NumExperts,
            NumExpertsPerTok = moe.NumExpertsPerTok,
            IntermediateSize = moe.IntermediateSize,
            NormTopKProb = moe.NormTopKProb,

            GateExpsDevice = gateExpsDevice, GateExpsQt = moe.GateExpsRawQt,
            GateExpsMDim = moe.GateExpsMDim, GateExpsKDim = moe.GateExpsKDim,

            UpExpsDevice = upExpsDevice, UpExpsQt = moe.UpExpsRawQt,
            UpExpsMDim = moe.UpExpsMDim, UpExpsKDim = moe.UpExpsKDim,

            DownExpsDevice = downExpsDevice, DownExpsQt = moe.DownExpsRawQt,
            DownExpsMDim = moe.DownExpsMDim, DownExpsKDim = moe.DownExpsKDim,

            SharedGateDevice = sharedGateDevice,
            SharedUpDevice = sharedUpDevice,
            SharedDownDevice = sharedDownDevice,
            SharedIntermediateSize = moe.SharedIntermediateSize,
            SharedExpertGateDevice = sharedExpertGateDevice,
            SharedRaw = raw, SharedGateQt = moe.SharedGateRawQt, SharedUpQt = moe.SharedUpRawQt, SharedDownQt = moe.SharedDownRawQt,
        };
    }

    // ──────────────────────────────────────────────────────────────────────
    //  Forward dispatch
    // ──────────────────────────────────────────────────────────────────────

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => Forward(tokenIds, positions, deviceId, kvCache: null);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache)
        => Forward(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly: false);

    /// <inheritdoc/>
    /// <remarks>
    /// Issue #493: a Qwen3.5 MoE trunk has no MTP support, so the MTP state is ignored (per the <see cref="IModel"/> contract) and the hint is
    /// honoured; a qwen4exp trunk with an attached head absorbs the batch into it (#2185, see the <c>.Qwen4ExpMtp.cs</c> partial). A non-null
    /// adapter is applied as routed-expert LoRA (#2108, see the <c>.Lora.cs</c> partial); this method used to discard it silently.
    /// </remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ILoraAdapter? adapter,
                           IMtpState? mtpState, bool lastTokenLogitsOnly)
        => ForwardWithMtp(tokenIds, positions, deviceId, kvCache, adapter, mtpState, lastTokenLogitsOnly);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, bool lastTokenLogitsOnly)
        => ForwardTapped(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly)
           ?? throw new DotLLM.Core.Diagnostics.ForwardAbortedException(_tapAbort);

    /// <summary>The forward; <see langword="null"/> only when an abortable hidden-state tap aborted it (#1920, <c>_tapAbort</c> says where).</summary>
    [SkipLocalsInit]
    private ITensor? ForwardCore(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, bool lastTokenLogitsOnly,
                           DotLLM.Core.Diagnostics.HiddenStateTapRegistry.Snapshot? taps)
    {
        DrainReleasedLoraOnBasePath();   // #2143: a released adapter's staged copy goes under base-only traffic too
        ObjectDisposedException.ThrowIf(_disposed, this);

        if (_q4 is not null)
        {
            if (taps is not null)
                throw new NotSupportedException("Qwen4Exp CUDA does not implement hidden-state taps (the 4-stream residual has no single hidden state to tap).");
            return ForwardQwen4Exp(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly);   // #2168
        }

        int seqLen = tokenIds.Length;
        if (seqLen == 0 || seqLen != positions.Length)
            throw new ArgumentException("tokenIds and positions must have equal, non-zero length.");

        int hiddenSize = Config.HiddenSize;
        int vocabSize = Config.VocabSize;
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

        // The handle is length-only, but callers rely on its CurrentLength: speculative decoding
        // rolls it back to a committed position after a rejected round. Nothing used to advance
        // it, so Rollback(n > 0) always threw (surfaced by the MTP replay path on real hardware).
        if (kvCache is CudaHybridKvCacheHandle handle)
        {
            // #2351: the storage's owner and size are settled (admitted, then replaced) before the handle or any state moves.
            ClaimKvStorage(handle, positions[0], positions.Length);

            // Issue #478: the handle's length before this call is the committed prefix. After a
            // speculative rollback the model's own cursor still sits at the old maximum, and every
            // later forward would convert and attend over the rejected rows until the sequence
            // outgrew it (masked by position, so wasted work rather than wrong output). This model
            // has no incremental #182 staging, so only the F16 cursor needs the sync.
            _f16CacheCurrentLength = HybridKvLengthBookkeeping.SyncToCommitted(
                _f16CacheCurrentLength, Span<int>.Empty, handle.CurrentLength);

            int maxPos = 0;
            for (int i = 0; i < positions.Length; i++)
                if (positions[i] > maxPos) maxPos = positions[i];
            handle.Advance(maxPos + 1);
        }

        // Argument checks and KV admission come first (#2539 review): a refused forward leaves the model-owned state as it was.
        // #1786: a forward that starts at position 0 on the model-owned state is a new sequence (with or without a KV cache, #2531): drop the previous prompt's model-owned
        // GDN + conv state first. One predicate on CPU, Vulkan and CUDA: a per-request state (ForwardBatch, #2143) is the caller's and is never
        // reset here, cached or not (its owner resets it through IRecurrentSequenceState.Reset).
        if (positions[0] == 0 && ReferenceEquals(_activeGdn, _gdnCache))
        {
            _context.MakeCurrent();
            _gdnCache.Reset();
        }

        _context.MakeCurrent();
        if (DebugTrace) LogVram($"before EnsureCapacity(seqLen={seqLen})");
        _state.EnsureCapacity(seqLen);
        if (DebugTrace) LogVram($"after EnsureCapacity (state.AllocatedBytes={_state.AllocatedBytes:N0})");

        nint streamH = _stream.Handle;
        var ts = taps is not null ? _tapState : null;
        ts?.Begin(taps!, positions, _stream.Handle);
        var tapAt = default(DotLLM.Core.Diagnostics.ForwardAbortInfo);

        // ── Upload tokenIds + positions to device ──
        fixed (int* tokenPtr = tokenIds)
        {
            CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.TokenIdsDevice, (nint)tokenPtr,
                (nuint)(seqLen * sizeof(int)), streamH).ThrowOnError();
        }
        fixed (int* posPtr = positions)
        {
            CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.PositionsDevice, (nint)posPtr,
                (nuint)(seqLen * sizeof(int)), streamH).ThrowOnError();
        }

        // ── Embedding lookup → HiddenState (F32) ──
        if (_embedF32Device != 0)
        {
            // Pre-dequanted F32 table — use the F32-format lookup path.
            _kernels.LaunchEmbeddingLookupF32(_embedF32Device, QuantizationType.F32,
                _state.TokenIdsDevice, _state.HiddenState, seqLen, hiddenSize, streamH);
        }
        else
        {
            Q4EmbedRows(tokenIds, seqLen);   // #2261: F32 / F16 / Q8_0 gather directly; a block-quantized table dequantizes only the looked-up rows (no F32 copy of the vocab table)
        }
        ApplyModelEmbedding(seqLen);   // #2332: embedding LoRA on the gathered rows (no-op without an adapter)

        if (ts is not null && !ts.TapSite(DotLLM.Core.Diagnostics.HookPoint.PostEmbedding, -1, true, seqLen,
                _state.HiddenState, sizeof(float), 1f, streamH, out tapAt))
            return TapAborted(tapAt);

        // ── Per-layer body ──
        for (int layer = 0; layer < _layers.Length; layer++)
        {
            RunSingleLayerBody(layer, seqLen, positions, hiddenSize,
                numHeads, numKvHeads, headDim, eps, kvCache);
            if (ts is not null && !ts.TapSite(DotLLM.Core.Diagnostics.HookPoint.PostLayer, layer, true, seqLen,
                    _state.HiddenState, sizeof(float), 1f, streamH, out tapAt))
                return TapAborted(tapAt);
        }
        if (ts is not null && !ts.TapSite(DotLLM.Core.Diagnostics.HookPoint.PreFinalNorm, -1, true, seqLen,
                _state.HiddenState, sizeof(float), 1f, streamH, out tapAt))
            return TapAborted(tapAt);

        // ── Final norm + lm_head ──
        // Issue #185: see CudaQwen3HybridDenseTransformerModel's identically-structured block for
        // the full rationale -- only shrink to the last row when the caller explicitly opts in via
        // lastTokenLogitsOnly (never inferred from kvCache alone: speculative-decoding verification
        // also submits multiple tokens through a kvCache-bearing call and needs every position).
        if (DebugTrace) LogVram("before lm-head");
        int logitsRows = lastTokenLogitsOnly ? 1 : seqLen;
        _state.EnsureLogitsCapacity(logitsRows);
        nint lmHeadInput = logitsRows == seqLen
            ? _state.HiddenState
            : _state.HiddenState + (nint)((long)(seqLen - 1) * hiddenSize * sizeof(float));
        // A tap that wants every row after the final norm needs all of them normalised, even when the LM head projects only the last
        // (in place, as the head's own rows are: the last row is then already normalised for the head below).
        bool normAll = ts is not null && logitsRows != seqLen
            && ts.Wants(DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1) && ts.WantsAll(DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1);
        nint normPtr = normAll ? _state.HiddenState : lmHeadInput;
        _kernels.LaunchRmsNormF32(normPtr, _outputNormDevice, normPtr,
            hiddenSize, eps, normAll ? seqLen : logitsRows, streamH);
        if (ts is not null && !ts.TapSite(DotLLM.Core.Diagnostics.HookPoint.PreLmHead, -1, true, seqLen,
                _state.HiddenState, sizeof(float), 1f, streamH, out tapAt))
            return TapAborted(tapAt);
        GemmLmHead(_outputDevice, _outputQt, lmHeadInput, _state.Logits,
             _outputOutputDim, _outputInputDim, logitsRows);
        ApplyModelHead(lmHeadInput, logitsRows);   // #2332: LM-head LoRA on the raw logits
        if (DebugTrace) LogVram("after lm-head");

        // Sync and D2H the logits.
        _stream.Synchronize();

        var shape = new TensorShape(logitsRows, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId);
        CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer, _state.Logits,
            (nuint)((long)logitsRows * vocabSize * sizeof(float))).ThrowOnError();
        if (DebugTrace) LogVram("after D2H logits copy");

        if (ts is not null && !ts.Immediate)
        {
            try { ts.DeliverDeferred(); }
            catch { result.Dispose(); throw; }
        }
        return result;
    }

    private static readonly bool DebugTrace =
        Environment.GetEnvironmentVariable("DOTLLM_HYBRID_DEBUG") == "1";

    /// <summary>
    /// Issue #188 diagnostic: logs free/total device VRAM (via <c>cuMemGetInfo</c>) under the
    /// same <see cref="DebugTrace"/> gate as <c>CudaQwen3HybridDenseTransformerModel.LogVram</c>
    /// -- zero cost when unset. Added so the MoE hybrid model has the same VRAM-checkpoint
    /// instrumentation the Dense model already carries from issue #185, since both classes share
    /// the identical <c>EnsureCapacity</c> scratch-sizing logic (issue #188).
    /// </summary>
    private static void LogVram(string label)
    {
        CudaDriverApi.cuMemGetInfo_v2(out nuint free, out nuint total).ThrowOnError();
        long usedMiB = (long)(total - free) / (1024 * 1024);
        long freeMiB = (long)free / (1024 * 1024);
        long totalMiB = (long)total / (1024 * 1024);
        Console.Error.WriteLine($"[hybrid-debug][vram] {label}: used={usedMiB}MiB free={freeMiB}MiB total={totalMiB}MiB");
        Console.Error.Flush();
    }

    /// <summary>
    /// Runs a single transformer-block body for the layer at <paramref name="layerIdx"/>:
    /// reads the current hidden state from <see cref="CudaQwen3MoeHybridForwardState.HiddenState"/>,
    /// applies attn_norm, the token-mixing sub-layer (GDN or full-attention) with first
    /// residual add, post_attn_norm, the MoE FFN, and the second residual add — then writes
    /// the updated hidden back to the same <c>HiddenState</c> buffer in-place. Mirrors
    /// the body of the per-layer loop in <see cref="Forward(System.ReadOnlySpan{int}, System.ReadOnlySpan{int}, int, IKvCache?)"/>;
    /// extracted so the layer-by-layer parity harness can drive one layer at a time on top
    /// of a CPU-captured activation trace.
    /// </summary>
    /// <remarks>
    /// The caller is responsible for ensuring <see cref="CudaQwen3MoeHybridForwardState.EnsureCapacity"/>
    /// has been called with at least <paramref name="seqLen"/>, that
    /// <see cref="DeviceLayer"/> at <paramref name="layerIdx"/> has its weight pointers
    /// populated (e.g. via <c>LoadFromGguf</c> or <c>LoadSingleLayerWeightsFromGguf</c>),
    /// and that <c>_state.PositionsDevice</c> has been written with the F32-attn position
    /// values when this layer is a full-attention layer.
    /// </remarks>
    private void RunSingleLayerBody(int layerIdx, int seqLen, ReadOnlySpan<int> positions,
        int hiddenSize, int numHeads, int numKvHeads, int headDim, float eps, IKvCache? kvCache)
    {
        nint streamH = _stream.Handle;
        long hiddenBytes = (long)seqLen * hiddenSize * sizeof(float);
        var kinds = _layout.LayerKind;
        ref readonly DeviceLayer lw = ref _layers[layerIdx];
        if (_moeLora is { } layerLora) { layerLora.Layer = layerIdx; layerLora.Mutation = LoraMutation; }   // #2108/#2121: every adapted site of this layer addresses it

        // 1. Token mixing — residual = hidden; normOut = RmsNorm(hidden, attn_norm).
        CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.Residual, _state.HiddenState,
            (nuint)hiddenBytes, streamH).ThrowOnError();
        _kernels.LaunchRmsNormF32(_state.HiddenState, lw.AttnNormWeightDevice, _state.NormOutput,
            hiddenSize, eps, seqLen, streamH);

        if (kinds[layerIdx] == HybridLayerKind.GatedDeltaNet)
        {
            ForwardGdnBody(lw.Gdn!.Value, layerIdx, seqLen, hiddenSize, eps);
        }
        else
        {
            ForwardFullAttnBody(lw.FullAttn!.Value, layerIdx, seqLen, positions,
                numHeads, numKvHeads, headDim, eps, kvCache);
        }

        // 2. First residual add: hidden = residual + normOut.
        _kernels.LaunchAddF32(_state.Residual, _state.NormOutput, _state.HiddenState,
            seqLen * hiddenSize, streamH);

        // 3. MoE FFN — residual = hidden; normOut = RmsNorm(hidden, post_attn_norm).
        CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.Residual, _state.HiddenState,
            (nuint)hiddenBytes, streamH).ThrowOnError();
        _kernels.LaunchRmsNormF32(_state.HiddenState, lw.PostAttnNormWeightDevice, _state.NormOutput,
            hiddenSize, eps, seqLen, streamH);

        // Capture the normed FFN input for the shared expert — CudaMoeFfn overwrites
        // NormOutput with the routed sum and the shared MLP reads the same normed
        // tensor as input. We reuse _state.GateScratch (sized seqLen * qElems floats);
        // for qwen35moe qElems = 16 * 256 = 4096 >= hiddenSize = 2048, so it fits.
        // The full-attn body owns this buffer but the MoE runs AFTER attention each
        // layer, so the buffer is free at this point.
        if (lw.Moe.SharedGateDevice is { Length: > 0 })
        {
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.GateScratch, _state.NormOutput,
                (nuint)hiddenBytes, streamH).ThrowOnError();
        }

        ForwardMoeBody(lw, layerIdx, seqLen, hiddenSize);

        // 4. Second residual add: hidden = residual + normOut.
        _kernels.LaunchAddF32(_state.Residual, _state.NormOutput, _state.HiddenState,
            seqLen * hiddenSize, streamH);
        if (ResidualModifier is { } modifier && modifier.AppliesTo(layerIdx))
            modifier.Apply(_state.HiddenState, CudaResidualDType.F32, layerIdx, seqLen, hiddenSize, streamH);   // #1919 PostLayer
    }

    // ──────────────────────────────────────────────────────────────────────
    //  GDN token-mixing body
    // ──────────────────────────────────────────────────────────────────────

    /// <summary>Measurement seam (#2347): true restores the per-token copy loop so a same-session A/B against the one-launch split is possible. Off in production.</summary>
    internal static bool GdnQkvSplitPerTokenCopies { get; set; }

    /// <summary>
    /// GDN (Gated DeltaNet) token-mixing forward. Reads pre-normed activations from
    /// <see cref="CudaQwen3MoeHybridForwardState.NormOutput"/> and writes the ssm_out
    /// projection back to the same buffer. Advances the per-layer GDN conv and
    /// associative-memory state in place.
    /// </summary>
    private void ForwardGdnBody(
        in DeviceGdn gdnW, int absoluteLayerIdx, int seqLen, int hiddenSize, float eps)
    {
        nint streamH = _stream.Handle;
        int nVHead = _gdn.NVHead;
        int nKHead = _gdn.NKHead;
        int dState = _gdn.DState;
        int dConv = _gdn.DConv;
        int convDim = (2 * nKHead + nVHead) * dState;
        int vDim = nVHead * dState;
        int kDim = nKHead * dState;
        int gdnOrdinal = _gdnLayerOrdinal[absoluteLayerIdx];

        nint normOut = _state.NormOutput;
        nint qkvBuf = _state.GdnQkvBuf;
        nint zBuf = _state.GdnZBuf;
        nint alphaBuf = _state.GdnAlphaBuf;
        nint betaBuf = _state.GdnBetaBuf;
        nint qBuf = _state.GdnQBuf;
        nint kBuf = _state.GdnKBuf;
        nint vBuf = _state.GdnVBuf;
        nint gdnOut = _state.GdnOut;
        nint convInput = _state.GdnConvInput;

        // ── 1. Projections from the normed input ──
        Gemm(gdnW.QkvDevice, gdnW.QkvQt, normOut, qkvBuf,
             gdnW.QkvOutputDim, gdnW.QkvInputDim, seqLen);
        ApplyLoraSite("in_proj_qkv", normOut, qkvBuf, seqLen);   // #2121: after the base projection, before conv / scan
        Gemm(gdnW.GateDevice, gdnW.GateQt, normOut, zBuf,
             gdnW.GateOutputDim, gdnW.GateInputDim, seqLen);
        ApplyLoraSite("in_proj_z", normOut, zBuf, seqLen);
        if (gdnW.GatesNarrowedToBf16)
        {
            GemmGdnGateBf16(gdnW.AlphaDevice, normOut, alphaBuf, gdnW.AlphaOutputDim, gdnW.AlphaInputDim, seqLen);
            GemmGdnGateBf16(gdnW.BetaDevice, normOut, betaBuf, gdnW.BetaOutputDim, gdnW.BetaInputDim, seqLen);
        }
        else
        {
            Gemm(gdnW.AlphaDevice, gdnW.AlphaQt, normOut, alphaBuf,
                 gdnW.AlphaOutputDim, gdnW.AlphaInputDim, seqLen);
            Gemm(gdnW.BetaDevice, gdnW.BetaQt, normOut, betaBuf,
                 gdnW.BetaOutputDim, gdnW.BetaInputDim, seqLen);
        }
        ApplyLoraSite("in_proj_a", normOut, alphaBuf, seqLen);   // both gate branches (F32 GEMM and BF16-narrowed); before the decay and sigmoid
        ApplyLoraSite("in_proj_b", normOut, betaBuf, seqLen);

        Q4Stage("gdn.proj");
        // ── 2. Decay g and write-gate beta ──
        // g[t, vh] = exp(softplus(alpha[t, vh] + dt_bias[vh]) * A[vh])
        // beta = sigmoid(beta_proj)
        if (_kernels.HasGdnDecayF32)
        {
            _kernels.LaunchGdnDecayF32(alphaBuf, gdnW.DtBiasDevice, gdnW.ADevice,
                seqLen, nVHead, streamH);
        }
        else
        {
            LaunchGdnDecayHostFallback(alphaBuf, gdnW.DtBiasDevice, gdnW.ADevice, seqLen, nVHead);
        }
        if (_kernels.HasElementwiseF32)
        {
            _kernels.LaunchSigmoidF32(betaBuf, (long)seqLen * nVHead, streamH);
        }
        else
        {
            LaunchSigmoidHostFallback(betaBuf, seqLen * nVHead);
        }

        // ── 3. Conv1d on QKV concat ──
        // Fill ConvInput: [(DConv-1) conv-state rows | seqLen qkvBuf rows].
        nint convStateDev = _activeGdn.GetConvStatePtr(gdnOrdinal);
        long convStateBytes = (long)(dConv - 1) * convDim * sizeof(float);
        CudaDriverApi.cuMemcpyDtoDAsync_v2(convInput, convStateDev,
            (nuint)convStateBytes, streamH).ThrowOnError();
        long qkvRowsBytes = (long)seqLen * convDim * sizeof(float);
        nint convInputQkvOff = convInput + (nint)convStateBytes;
        CudaDriverApi.cuMemcpyDtoDAsync_v2(convInputQkvOff, qkvBuf,
            (nuint)qkvRowsBytes, streamH).ThrowOnError();

        // Conv1d → qkvBuf (in place), then SiLU. The Conv1d kernel currently does
        // NOT apply SiLU itself; we apply it as a separate elementwise pass.
        _kernels.LaunchConv1dCausalF32(convInput, gdnW.Conv1dWeightDevice, gdnW.Conv1dBiasDevice,
            qkvBuf, dConv, convDim, seqLen, streamH);
        if (_kernels.HasElementwiseF32)
        {
            _kernels.LaunchSiluF32(qkvBuf, (long)seqLen * convDim, streamH);
        }
        else
        {
            LaunchSiluHostFallback(qkvBuf, (long)seqLen * convDim);
        }

        // Save the trailing (DConv-1) rows of convInput back to the rolling state. A read-only verify (#2291) leaves the conv state to the commit and records every row's window instead.
        int snapRows = GdnSnapshotRows(seqLen);
        if (snapRows == 0)
        {
            nint trailRowsSrc = convInput + (nint)((long)seqLen * convDim * sizeof(float));
            CudaDriverApi.cuMemcpyDtoDAsync_v2(convStateDev, trailRowsSrc,
                (nuint)convStateBytes, streamH).ThrowOnError();
        }
        else RecordGdnConvRows(gdnOrdinal, convInput, snapRows, convDim, dConv, streamH);

        Q4Stage("gdn.conv");
        // ── 4. De-interleave Q/K/V from conv output, L2-normalise Q and K per head ──
        // Layout per token: [Q (kDim) | K (kDim) | V (vDim)].
        // #2347: one gather launch for all tokens (the same kernel the dense hybrid host uses), instead of three
        // cuMemcpyDtoDAsync per token. Pure copies, so bit-identical to the loop kept below as the stale-PTX fallback.
        if (_kernels.HasDeinterleaveF32 && !GdnQkvSplitPerTokenCopies)
        {
            _kernels.LaunchDeinterleaveGdnQkvF32(qkvBuf, qBuf, kBuf, vBuf, kDim, vDim, seqLen, streamH);
        }
        else
        {
            long rowBytes = (long)convDim * sizeof(float);
            long kDimBytes = (long)kDim * sizeof(float);
            long vDimBytes = (long)vDim * sizeof(float);
            for (int t = 0; t < seqLen; t++)
            {
                nint srcRow = qkvBuf + (nint)(t * rowBytes);
                nint qDst = qBuf + (nint)(t * kDimBytes);
                nint kDst = kBuf + (nint)(t * kDimBytes);
                nint vDst = vBuf + (nint)(t * vDimBytes);
                CudaDriverApi.cuMemcpyDtoDAsync_v2(qDst, srcRow, (nuint)kDimBytes, streamH).ThrowOnError();
                CudaDriverApi.cuMemcpyDtoDAsync_v2(kDst, srcRow + (nint)kDimBytes, (nuint)kDimBytes, streamH).ThrowOnError();
                CudaDriverApi.cuMemcpyDtoDAsync_v2(vDst, srcRow + (nint)(2 * kDimBytes), (nuint)vDimBytes, streamH).ThrowOnError();
            }
        }

        Q4Stage("gdn.split");
        // Per-head L2 normalisation (seqLen * nKHead heads of length dState in each of Q and K).
        _kernels.LaunchL2NormalizeHeadsF32(qBuf, seqLen * nKHead, dState, 1e-6f, streamH);
        _kernels.LaunchL2NormalizeHeadsF32(kBuf, seqLen * nKHead, dState, 1e-6f, streamH);

        Q4Stage("gdn.l2");
        // ── 5. GDN scan — single-token kernel driven by host loop ──
        nint gdnStateDev = _activeGdn.GetGdnStatePtr(gdnOrdinal);
        long qStepBytes = (long)kDim * sizeof(float);
        long kStepBytes = qStepBytes;
        long vStepBytes = (long)vDim * sizeof(float);
        long gStepBytes = (long)nVHead * sizeof(float);
        long betaStepBytes = gStepBytes;
        long outStepBytes = vStepBytes;
        // #2291: a read-only verify records the scan inputs the commit replays into the untouched live state.
        if (snapRows > 0) RecordGdnScanInputs(gdnOrdinal, kBuf, vBuf, alphaBuf, betaBuf, snapRows, streamH);
        // #1222: one launch for all tokens, state in registers (bit-identical to the loop below).
        if (_kernels.CanGdnScanMultiF32(dState))
        {
            _kernels.LaunchGdnScanMultiF32(gdnStateDev, qBuf, kBuf, vBuf, alphaBuf, betaBuf, gdnOut,
                nVHead, nKHead, seqLen, streamH, writeState: snapRows == 0 || ReplayMutation == ReplayMutant.VerifyWritesState);
        }
        else for (int t = 0; t < seqLen; t++)
        {
            nint qT = qBuf + (nint)(t * qStepBytes);
            nint kT = kBuf + (nint)(t * kStepBytes);
            nint vT = vBuf + (nint)(t * vStepBytes);
            nint gT = alphaBuf + (nint)(t * gStepBytes);
            nint betaT = betaBuf + (nint)(t * betaStepBytes);
            nint outT = gdnOut + (nint)(t * outStepBytes);
            _kernels.LaunchGdnScanStepF32(gdnStateDev, qT, kT, vT, gT, betaT, outT,
                nVHead, nKHead, dState, streamH);
        }

        Q4Stage("gdn.scan");
        // ── 6. Per-head RMSNorm(out, ssm_norm) * silu(z) gating ──
        // ssm_norm weight [dState] is broadcast across all (seqLen * nVHead) heads.
        // Reuse the existing RMSNorm-F32 kernel as a per-head normaliser:
        //   rows = seqLen * nVHead, hiddenSize = dState. The weight is dState floats
        //   shared across all rows — exactly what LaunchRmsNormF32 does.
        // Investigated fusing these two launches (issue #172, same pattern as
        // CudaQwen3HybridDenseTransformerModel's ForwardGdnBody step 6): implemented,
        // SASS-verified, correctness-tested, but showed no reproducible real-bench decode win
        // (within this machine's thermal-drift noise floor) — see rmsnorm_f32.cu's header.
        _kernels.LaunchRmsNormF32(gdnOut, gdnW.SsmNormDevice, gdnOut,
            dState, eps, seqLen * nVHead, streamH);
        // gdnOut *= silu(z). silu(z) = z * sigmoid(z); SwiGLU(gate=z, up=gdnOut) = silu(z)*up.
        if (_q4 is not null && Q4Mutation != Q4Mutant.GdnSiluGate)
        {
            // qwen4exp: norm(core) * SIGMOID(z), not silu (llama.cpp qwen4exp.cpp build_norm_gated; CPU Qwen4ExpTransformerModel.ForwardGdn).
            if (_kernels.HasElementwiseF32) _kernels.LaunchSigmoidMulF32(gdnOut, zBuf, (long)seqLen * vDim, streamH);
            else LaunchSigmoidMulHostFallback(gdnOut, zBuf, (long)seqLen * vDim);
        }
        else
        _kernels.LaunchSwiGLUF32(zBuf, gdnOut, gdnOut, vDim, seqLen, streamH);

        Q4Stage("gdn.gate");
        // ── 7. ssm_out projection into NormOutput ──
        Gemm(gdnW.OutDevice, gdnW.OutQt, gdnOut, normOut,
             gdnW.OutOutputDim, gdnW.OutInputDim, seqLen);
        ApplyLoraSite("out_proj", gdnOut, normOut, seqLen);   // #2121: input is the gated scan output
        Q4Stage("gdn.out");
    }

    // ──────────────────────────────────────────────────────────────────────
    //  Full GQA attention body
    // ──────────────────────────────────────────────────────────────────────

    /// <summary>Measurement seam (#2353): true restores the per-head copy loop so a same-session A/B against the one-launch Q/Gate split is possible. Off in production.</summary>
    internal static bool FullAttnQGateSplitPerHeadCopies { get; set; }

    /// <summary>
    /// Full GQA attention (qwen35moe variant) — Q+Gate fused projection, QK-norm, partial-rotary
    /// RoPE (NeoX pair pattern), GQA SDPA, and a post-attention sigmoid(gate) elementwise
    /// product before the O projection. Reads from <see cref="CudaQwen3MoeHybridForwardState.NormOutput"/>
    /// and writes back to the same buffer.
    /// </summary>
    private void ForwardFullAttnBody(
        in DeviceFullAttn attn, int layer, int seqLen, ReadOnlySpan<int> positions,
        int numHeads, int numKvHeads, int headDim, float eps, IKvCache? kvCache)
    {
        nint streamH = _stream.Handle;
        int qElems = numHeads * headDim;
        int qgElems = 2 * qElems;
        int kvElems = numKvHeads * headDim;

        nint normOut = _state.NormOutput;
        nint qgBuf = _state.QGateScratch;
        nint q = _state.QScratch;
        nint k = _state.KScratch;
        nint v = _state.VScratch;
        nint gate = _state.GateScratch;
        nint attnOut = _state.AttnOutput;

        Q4Stage("fa.pre");   // closes the previous stage so fa.qgproj below times only this body (profiling only)
        // ── 1. Fused Q+Gate projection ──
        Gemm(attn.QDevice, attn.QQt, normOut, qgBuf, attn.QOutputDim, attn.QInputDim, seqLen);
        ApplyLoraSite("q_proj", normOut, qgBuf, seqLen);   // #2121: on the FUSED [q | gate] output, before the de-interleave
        DumpDevice2D($"blk.{layer}.fa_qg", qgBuf, seqLen, qgElems);

        // ── 2. De-interleave QG → Q and Gate. Per-token layout:
        //       [Q_h0(headDim), Gate_h0(headDim), Q_h1(headDim), Gate_h1(headDim), ...]
        //    Each head is 2*headDim contiguous floats with Q first, Gate second.
        Q4Stage("fa.qgproj");
        // #2353: one gather launch for all tokens and heads (the kernel the dense hybrid host uses), instead of two
        // cuMemcpyDtoDAsync per head per token. Pure copies, so bit-identical to the loop kept below as the stale-PTX fallback.
        if (_kernels.HasDeinterleaveF32 && !FullAttnQGateSplitPerHeadCopies)
        {
            _kernels.LaunchDeinterleaveQGateF32(qgBuf, q, gate, numHeads, headDim, seqLen, streamH);
        }
        else
        {
            long perTokenQgBytes = (long)qgElems * sizeof(float);
            long perTokenQBytes = (long)qElems * sizeof(float);
            long perHeadBytes = (long)headDim * sizeof(float);
            for (int t = 0; t < seqLen; t++)
            {
                nint qgRow = qgBuf + (nint)(t * perTokenQgBytes);
                nint qRow = q + (nint)(t * perTokenQBytes);
                nint gRow = gate + (nint)(t * perTokenQBytes);
                for (int h = 0; h < numHeads; h++)
                {
                    nint qgHead = qgRow + (nint)(h * 2 * perHeadBytes);
                    nint qHead = qRow + (nint)(h * perHeadBytes);
                    nint gHead = gRow + (nint)(h * perHeadBytes);
                    CudaDriverApi.cuMemcpyDtoDAsync_v2(qHead, qgHead, (nuint)perHeadBytes, streamH).ThrowOnError();
                    CudaDriverApi.cuMemcpyDtoDAsync_v2(gHead, qgHead + (nint)perHeadBytes,
                        (nuint)perHeadBytes, streamH).ThrowOnError();
                }
            }
        }
        Q4Stage("fa.split");
        DumpDevice2D($"blk.{layer}.fa_q_split", q, seqLen, numHeads * headDim);
        DumpDevice2D($"blk.{layer}.fa_gate_split", gate, seqLen, numHeads * headDim);

        // ── 3. K and V projections ──
        Gemm(attn.KDevice, attn.KQt, normOut, k, attn.KOutputDim, attn.KInputDim, seqLen);
        Gemm(attn.VDevice, attn.VQt, normOut, v, attn.VOutputDim, attn.VInputDim, seqLen);
        ApplyLoraSite("k_proj", normOut, k, seqLen);   // before QK-norm / RoPE, as the base k
        ApplyLoraSite("v_proj", normOut, v, seqLen);
        DumpDevice2D($"blk.{layer}.fa_k", k, seqLen, numKvHeads * headDim);
        DumpDevice2D($"blk.{layer}.fa_v", v, seqLen, numKvHeads * headDim);

        // ── 4. Per-head QK-norm. Treat Q as [seqLen*numHeads, headDim] and apply RMSNorm
        //       with the F32 attn_q_norm weight broadcast across rows (same weight, same
        //       headDim). Same for K with attn_k_norm and seqLen*numKvHeads rows.
        _kernels.LaunchRmsNormF32(q, attn.QNormDevice, q,
            headDim, eps, seqLen * numHeads, streamH);
        _kernels.LaunchRmsNormF32(k, attn.KNormDevice, k,
            headDim, eps, seqLen * numKvHeads, streamH);
        DumpDevice2D($"blk.{layer}.fa_q_postnorm", q, seqLen, qElems);
        DumpDevice2D($"blk.{layer}.fa_k_postnorm", k, seqLen, numKvHeads * headDim);

        // ── 5. RoPE — partial-rotary NeoX (HuggingFace rotate_half) over the first ropeDim
        //    of each head. The CUDA kernel `rope_f32.cu` encodes the pair pattern as:
        //    rope_type == 1 → NeoX split halves (pair i, i + halfRope), anything else →
        //    GPT-J interleaved (2i, 2i+1). That convention is pinned by
        //    CudaKernelComparisonTests.RoPEF32_NeoX_MatchesCpuReference. The C# enum value
        //    RoPEType.NeoX = 2 must NOT be passed straight through.
        _kernels.LaunchRoPEF32(q, k, _state.PositionsDevice,
            seqLen, numHeads, numKvHeads, headDim, _ropeDim, _ropeTheta, 1, streamH);
        DumpDevice2D($"blk.{layer}.fa_q_postrope", q, seqLen, qElems);
        DumpDevice2D($"blk.{layer}.fa_k_postrope", k, seqLen, numKvHeads * headDim);

        // ── 6. Attention (GQA with causal mask). Two paths:
        //   - kvCache == null: F32 kernel walks the freshly-projected K and V as the
        //     entire context (prefill chunk, no cache).
        //   - kvCache != null: stage the new K/V rows F32→F16 into the model-private
        //     F16 KV cache at their absolute positions, then dequant the live cache
        //     prefix F16→F32 into a per-layer-reused F32 scratch and run the F32
        //     attention kernel over the dequanted context [0, currentLength).
        //     positionOffset = positions[0] sets the causal mask anchor so position
        //     p only attends to keys at index ≤ p. The F32→F16→F32 round-trip
        //     restricts precision loss to cache storage only — Q and attention
        //     accumulator stay F32, which keeps synthetic-fixture parity inside the
        //     existing AbsTol(1e-4)+RelTol(1e-3) bars (a full-F16 attention path was
        //     tried and breached Q5_K + F16 parity by ~0.5–1× on a hidden=32 fixture).
        //     KV cache halving still cuts ~650 MB at 8K context on qwen35moe; the
        //     per-call F32 dequant scratch is shared across all attention layers
        //     (each layer's launch consumes the scratch before the next layer's
        //     dequant overwrites it) so the net savings is ~600 MB.
        if (kvCache is not null)
        {
            if (!ReferenceEquals(kvCache, _lastForwardKvCache))
            {
                _lastForwardKvCache = kvCache;
                _f16CacheCurrentLength = 0;
            }

            EnsureF16KvCache(kvCache.MaxLength, numKvHeads, headDim);
            int slot = _kvSlotForLayer[layer];
            if (slot < 0)
                throw new InvalidOperationException(
                    $"Layer {layer} is not a full-attention layer but ForwardFullAttnBody was invoked.");
            WriteF16KvRows(slot, k, v, positions, numKvHeads, headDim);

            int positionOffset = positions[0];
            int seqKv = _f16CacheCurrentLength;
            int kvLiveElems = seqKv * kvElems;

            // Dequant the [0, seqKv) prefix of K and V F16→F32 into the shared F32
            // read-side scratch. Only the live prefix is touched — the rest of the
            // cache (positions ≥ seqKv) is irrelevant for this forward.
            EnsureF32KvReadStaging(seqKv, kvElems);
            _kernels.LaunchConvertF16ToF32(_f16KCache![slot], _f32KvReadStagingK, kvLiveElems, streamH);
            _kernels.LaunchConvertF16ToF32(_f16VCache![slot], _f32KvReadStagingV, kvLiveElems, streamH);

            // Scope note (issues #197 + #198): this MoE-hybrid architecture's decode attention
            // has never had the #183 split-KV tier wired in (unlike CudaQwen3HybridDenseTransformerModel),
            // so the new opt-in combined GQA-group + split-KV kernel (CudaKernels.LaunchAttentionF32GqaSplit)
            // is intentionally NOT wired here either -- this is a scope decision to keep the #197/#198
            // PR focused, not a regression (nothing here regresses; there was no split-KV path to lose).
            // Wiring it here is a reasonable, non-blocking follow-up.
            _kernels.LaunchAttentionF32(q, _f32KvReadStagingK, _f32KvReadStagingV, attnOut,
                seqLen, seqKv, numHeads, numKvHeads, headDim,
                positionOffset: positionOffset, slidingWindow: 0, streamH);
        }
        else
        {
            _kernels.LaunchAttentionF32(q, k, v, attnOut,
                seqLen, seqLen, numHeads, numKvHeads, headDim,
                positionOffset: 0, slidingWindow: 0, streamH);
        }
        DumpDevice2D($"blk.{layer}.fa_attnout_pregate", attnOut, seqLen, qElems);

        // ── 7. attnOut *= sigmoid(gate). ──
        if (_kernels.HasElementwiseF32)
        {
            _kernels.LaunchSigmoidMulF32(attnOut, gate, (long)seqLen * qElems, streamH);
        }
        else
        {
            LaunchSigmoidMulHostFallback(attnOut, gate, (long)seqLen * qElems);
        }
        DumpDevice2D($"blk.{layer}.fa_attnout_postgate", attnOut, seqLen, qElems);

        // ── 8. Output projection ──
        Gemm(attn.ODevice, attn.OQt, attnOut, _state.NormOutput,
             attn.OOutputDim, attn.OInputDim, seqLen);
        ApplyLoraSite("o_proj", attnOut, _state.NormOutput, seqLen);   // #2121: input is the sigmoid-gated attention output
    }

    /// <summary>
    /// Debug helper: D2H-copy a contiguous F32 device buffer and forward it to TensorDump.
    /// Compiled away to a single env-var check when DOTLLM_TENSOR_DUMP is unset.
    /// </summary>
    private void DumpDevice2D(string name, nint devPtr, int d0, int d1)
    {
        if (!DotLLM.Models.Architectures.TensorDump.Enabled) return;
        long n = (long)d0 * d1;
        if (n <= 0) return;
        _stream.Synchronize();
        float[] host = new float[n];
        fixed (float* pHost = host)
        {
            CudaDriverApi.cuMemcpyDtoH_v2((nint)pHost, devPtr, (nuint)(n * sizeof(float))).ThrowOnError();
            DotLLM.Models.Architectures.TensorDump.Dump2D(name, pHost, d0, d1);
        }
    }

    // ──────────────────────────────────────────────────────────────────────
    //  Per-attention-layer F16 KV cache (model-private)
    // ──────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Lazily allocates the per-attention-layer F16 K and V buffers. Called only from
    /// the full-attn path when the caller passes a non-null <see cref="IKvCache"/>.
    /// Each buffer is sized to <c>maxSeqLen × (numKvHeads × headDim) × sizeof(ushort)</c>
    /// — at qwen35moe (16 KV heads × 256 = 4096 halves per token × 2 cache halves × 10
    /// attention layers × maxSeqLen) the total scales linearly with maxSeqLen. At 8K
    /// context this is ~640 MiB total (half of the previous F32 sidecar). The model's
    /// full 262144 context would still be ~40 GiB — the caller is expected to size the
    /// cache to something reasonable for their hardware.
    /// </summary>
    /// <remarks>
    /// History: was F32 prior to #44 (one cuMemcpy per write, F32 attention reads
    /// direct). Halved to F16 by staging F32→F16 on the write and switching the
    /// attention launch to the dense-path's FP16 kernel (LaunchAttention). The
    /// existing <see cref="CudaKvCache"/> is shaped for the dense Llama path where
    /// K/V come out of GEMM already F16; here we have F32 RoPE output so a thin
    /// owned cache is simpler than threading dtypes through the dense cache.
    /// </remarks>
    /// <summary>
    /// #2351: gives <paramref name="handle"/> the model's one K/V storage, asking admission BEFORE anything is freed, replaced or moved. The storage holds one sequence (the last
    /// handle's); another handle takes it over only here, at position 0, and only once its storage is admitted, so a refusal leaves the previous owner's rows as they were.
    /// A handle that is not the owner and does not start at 0 has lost its rows and throws instead of attending over another sequence's.
    /// </summary>
    private void ClaimKvStorage(CudaHybridKvCacheHandle handle, int firstPosition, int tokens)
    {
        if (_attentionLayerCount == 0) return;
        bool owner = ReferenceEquals(handle, _lastForwardKvCache);
        if (!owner && firstPosition != 0)
            throw new InvalidOperationException($"CUDA hybrid model: this KV handle's rows are not in the model's K/V storage (it holds one sequence, and another handle has used it since), so it cannot continue at position {firstPosition}; start again at position 0.");
        _context.MakeCurrent();
        if (owner)
        {
            EnsureF16KvCache(handle.MaxLength, Config.NumKvHeads, Config.HeadDim);   // a refused growth throws here, with the rows kept
            return;
        }
        PrewarmForwardScratch(tokens);   // scratch that grows inside the layer loop is allocated (and admitted) now, while the previous owner's rows are still whole
        if (_f16KCache is null || handle.MaxLength > _f16CacheMaxSeqLen)
        {
            AdmitKvReplacement(handle.MaxLength);   // throws with the old rows untouched
            _lastForwardKvCache = null;             // from here on they are going: their handle must not continue
        }
        _f16CacheCurrentLength = 0;
        EnsureF16KvCache(handle.MaxLength, Config.NumKvHeads, Config.HeadDim);
        _lastForwardKvCache = handle;
    }

    /// <summary>One projection the layer loop runs through <see cref="Gemm"/> (or <see cref="SharedGemm"/> when <paramref name="Shared"/>).</summary>
    internal readonly record struct ProjectionShape(QuantizationType Qt, int OutDim, int InDim, bool Shared);

    /// <summary>
    /// The scratch a <paramref name="tokens"/>-row forward grows through <see cref="Gemm"/> / <see cref="SharedGemm"/> (#2351, #2292), in F16 elements: the widest weight dequant (<c>m*k</c>), the activation
    /// staging in (<c>tokens*k</c>, or the q8 staging of an in-place shared-expert MMQ, rows x (k + k/32 x 4) bytes) and out (<c>tokens*m</c>). One row is the GEMV path (no scratch of this kind) and F32 goes
    /// straight to cuBLAS. <paramref name="sharedInPlace"/> says whether a shared-expert projection of that type and shape is taken in place (no dequant, no output staging).
    /// </summary>
    internal static (long Weight, long ActIn, long ActOut) PlanProjectionScratch(int tokens, IEnumerable<ProjectionShape> projections, Func<QuantizationType, int, int, bool> sharedInPlace)
    {
        long weight = 0, actIn = 0, actOut = 0;
        if (tokens <= 1) return (0, 0, 0);
        int mutant = PlanMutantForTest;
        int rows = mutant == 2 ? 1 : tokens;   // test seam: 2 = size for one row instead of the chunk
        ProjectionShape? skip = null;
        if (mutant == 1) foreach (var p in projections) if (p.Qt != QuantizationType.F32 && (skip is null || (long)p.OutDim * p.InDim > (long)skip.Value.OutDim * skip.Value.InDim)) skip = p;   // 1 = leave out the largest projection
        foreach (var p in projections)
        {
            if (p.Qt == QuantizationType.F32) continue;
            if (skip is { } sk && p == sk) continue;
            if (p.Shared && p.Qt != QuantizationType.F16 && sharedInPlace(p.Qt, p.OutDim, p.InDim))
            {
                actIn = Math.Max(actIn, (CudaKernels.MmqSingleScratchBytes(rows, p.InDim) + 1) / 2);
                continue;
            }
            weight = Math.Max(weight, (long)p.OutDim * p.InDim);
            actIn = Math.Max(actIn, (long)rows * p.InDim);
            actOut = Math.Max(actOut, (long)rows * p.OutDim);
        }
        if (mutant == 3) actOut = 0;   // 3 = drop one buffer (the output staging)
        if (mutant == 4) weight = 0;   // 4 = drop another (the weight dequant)
        return (weight, actIn, actOut);
    }

    /// <summary>Test seam for <see cref="PlanProjectionScratch"/> (0 in production): 1 leave out the largest projection, 2 size for one row, 3 drop the output staging, 4 drop the weight dequant.</summary>
    internal static int PlanMutantForTest;

    /// <summary>
    /// #2351: allocates, through admission, the scratch a <paramref name="tokens"/>-row forward would otherwise grow inside its layer loop (the routed-MoE row scratch, which asks
    /// no admission of its own, the F16 weight-dequant scratch of the widest quantized projection over more than one row, and the F16 activation staging of those projections), so a
    /// refusal or a failed allocation comes before another handle's rows are replaced. The projections are the token mixers' and the shared experts' (#2292: a shared expert that
    /// <see cref="SharedGemm"/> takes in place stages its q8 activations in the same F16 input scratch, rows x 1.125 K bytes, which the rows x K halfs planned here cover; one it widens needs
    /// the dequant scratch like any other). Grow-only: the scratch the forward needs anyway. The qwen4exp and Edge0 paths size and admit theirs up front already (<c>Q4Scratch</c>), so they are skipped.
    /// </summary>
    internal void PrewarmForwardScratchForTest(int tokens) => PrewarmForwardScratch(tokens);

    private void PrewarmForwardScratch(int tokens)
    {
        if (_q4 is not null || _edge0 is not null) return;
        _context.MakeCurrent();
        using var gate = CudaAdmission.GateAllocations($"forward scratch for a {tokens}-token sequence");
        _state.EnsureCapacity(tokens);   // the per-row activation buffers the layer loop reads and writes
        var projections = new List<ProjectionShape>();
        void Add(QuantizationType qt, int outDim, int inDim, bool shared = false) => projections.Add(new ProjectionShape(qt, outDim, inDim, shared));
        foreach (var lw in _layers)
        {
            if (lw.Gdn is { } g)
            {
                Add(g.QkvQt, g.QkvOutputDim, g.QkvInputDim);
                Add(g.GateQt, g.GateOutputDim, g.GateInputDim);
                if (!g.GatesNarrowedToBf16)
                {
                    Add(g.AlphaQt, g.AlphaOutputDim, g.AlphaInputDim);
                    Add(g.BetaQt, g.BetaOutputDim, g.BetaInputDim);
                }
                Add(g.OutQt, g.OutOutputDim, g.OutInputDim);
            }
            if (lw.FullAttn is { } a)
            {
                Add(a.QQt, a.QOutputDim, a.QInputDim);
                Add(a.KQt, a.KOutputDim, a.KInputDim);
                Add(a.VQt, a.VOutputDim, a.VInputDim);
                Add(a.OQt, a.OOutputDim, a.OInputDim);
            }
            if (lw.Moe.NumExperts > 0)
                _moeScratch.EnsureCapacity(tokens, BuildRoutedMoeLayerWeights(lw.Moe, Config.HiddenSize, IsCpuMoeLayer(lw) ? lw.MoeHost : null));
            if (lw.Moe.NumExperts > 0 && lw.Moe.SharedRaw)
            {
                int sI = lw.Moe.SharedIntermediateSize, hid = Config.HiddenSize;
                Add(lw.Moe.SharedGateQt, sI, hid, shared: true);
                Add(lw.Moe.SharedUpQt, sI, hid, shared: true);
                Add(lw.Moe.SharedDownQt, hid, sI, shared: true);
            }
        }
        var (widest, actIn, actOut) = PlanProjectionScratch(tokens, projections, (qt, m, k) => !DisableSharedMmq && CudaKernels.MoeMmqShapeOk(m, k) && _kernels.HasMoeMmq(qt));
        if (actIn > 0) EnsureActivF16InScratch(actIn);
        if (actOut > 0) EnsureActivF16OutScratch(actOut);
        if (widest > 0) EnsureDequantScratchF16Weight(widest);
    }

    private void EnsureF16KvCache(int maxSeqLen, int numKvHeads, int headDim)
    {
        if (_q4 is not null) throw new InvalidOperationException("Qwen4Exp K/V is paged (EnsureQ4ePages); EnsureF16KvCache is the contiguous cache of the other hybrid hosts.");
        if (_f16KCache is not null && maxSeqLen <= _f16CacheMaxSeqLen) return;

        // Growth keeps the live rows [0, _f16CacheCurrentLength) (issue #1919): a session grows its handle past the initial
        // capacity (CudaHybridKvCacheHandle.TryGrowTo) and the rows already written live in this storage. A new handle has
        // already reset the live length to 0 (see _lastForwardKvCache), so nothing is copied for an unrelated sequence.
        int keepRows = _f16KCache is null ? 0 : Math.Min(_f16CacheCurrentLength, _f16CacheMaxSeqLen);
        long rowBytes = KvRowBytes(numKvHeads * headDim);   // F16 rows, or Q8_0 blocks for the Qwen4Exp Q8_0 K/V cache (#2254)
        long bytesPerLayer = (long)maxSeqLen * rowBytes;
        if (keepRows == 0)
        {
            FreeF16KvStorage(_f16KCache, _f16VCache);
            _f16KCache = null;
            _f16VCache = null;
            _f16CacheMaxSeqLen = 0;
            _f16CacheCurrentLength = 0;
        }

        // Admit against free device memory before allocating (never spill); a copying growth holds old and new together.
        AdmitDeviceGrowth(bytesPerLayer * 2L * _attentionLayerCount, $"F16 KV cache for {maxSeqLen} tokens");

        var newK = new nint[_attentionLayerCount];
        var newV = new nint[_attentionLayerCount];
        try
        {
            for (int i = 0; i < _attentionLayerCount; i++)
            {
                newK[i] = AllocDevice(bytesPerLayer);
                newV[i] = AllocDevice(bytesPerLayer);
            }
            if (keepRows > 0)
            {
                long keepBytes = (long)keepRows * rowBytes;
                nint streamH = _stream.Handle;
                for (int i = 0; i < _attentionLayerCount; i++)
                {
                    CudaDriverApi.cuMemcpyDtoDAsync_v2(newK[i], _f16KCache![i], (nuint)keepBytes, streamH).ThrowOnError();
                    CudaDriverApi.cuMemcpyDtoDAsync_v2(newV[i], _f16VCache![i], (nuint)keepBytes, streamH).ThrowOnError();
                }
                _stream.Synchronize();   // the old buffers are freed below
            }
        }
        catch
        {
            if (keepRows > 0)
            {
                try { _stream.Synchronize(); } catch { /* a faulted stream: free regardless */ }
            }
            FreeF16KvStorage(newK, newV);
            throw;
        }

        FreeF16KvStorage(_f16KCache, _f16VCache);
        _f16KCache = newK;
        _f16VCache = newV;
        _f16CacheMaxSeqLen = maxSeqLen;
        _f16CacheCurrentLength = keepRows;
    }

    private static void FreeF16KvStorage(nint[]? k, nint[]? v)
    {
        if (k is null) return;
        for (int i = 0; i < k.Length; i++)
        {
            if (k[i] != 0) CudaDriverApi.cuMemFree_v2(k[i]);
            if (v![i] != 0) CudaDriverApi.cuMemFree_v2(v[i]);
        }
    }

    /// <summary>
    /// Lazily grows the per-step F16 KV write-side staging scratch (used for the
    /// F32→F16 convert of freshly-projected K or V rows before each row-copy into
    /// the F16 cache) to cover <c>seqLen × kvElems</c> halves. Power-of-two growth.
    /// </summary>
    private void EnsureF16KvWriteStaging(int seqLen, int kvElems)
    {
        long needed = (long)seqLen * kvElems;
        if (needed <= _f16KvWriteStagingElems) return;

        long grown = _f16KvWriteStagingElems == 0 ? 256L : _f16KvWriteStagingElems;
        while (grown < needed) grown *= 2;

        FreeIfNonZero(ref _f16KvWriteStaging);
        _f16KvWriteStagingElems = 0;
        _f16KvWriteStaging = AllocDevice(grown * sizeof(ushort));
        _f16KvWriteStagingElems = grown;
    }

    /// <summary>
    /// Lazily grows the F32 KV read-side staging buffers (K and V) used to dequant
    /// the live F16 cache prefix back to F32 before <see cref="CudaKernels.LaunchAttentionF32"/>.
    /// Shared across all attention layers — each layer overwrites the previous
    /// layer's content before its own attention launch, so a single pair suffices.
    /// Power-of-two growth.
    /// </summary>
    private void EnsureF32KvReadStaging(int seqKv, int kvElems)
    {
        long needed = (long)seqKv * kvElems;
        if (needed <= _f32KvReadStagingElems) return;

        long grown = _f32KvReadStagingElems == 0 ? 256L : _f32KvReadStagingElems;
        while (grown < needed) grown *= 2;

        FreeIfNonZero(ref _f32KvReadStagingK);
        FreeIfNonZero(ref _f32KvReadStagingV);
        _f32KvReadStagingK = AllocDevice(grown * sizeof(float));
        _f32KvReadStagingV = AllocDevice(grown * sizeof(float));
        _f32KvReadStagingElems = grown;
    }

    /// <summary>
    /// Writes the freshly-projected K and V rows for one attention layer into the
    /// per-layer F16 KV cache at their absolute positions. K and V arrive F32 from
    /// the RoPE kernel; this routine converts them F32→F16 into the
    /// <see cref="_f16KvWriteStaging"/> per call, then row-copies into the cache.
    /// Updates the cache's current-length counter to <c>max(positions) + 1</c> on a
    /// per-call basis (the same length is shared across all attention layers — they
    /// always advance in lockstep because every layer runs once per forward).
    /// </summary>
    /// <remarks>
    /// Contiguous-positions fast path issues a single bulk <c>cuMemcpyDtoDAsync</c>
    /// per K/V buffer — the common case for prefill and sequential decode. The
    /// non-contiguous fallback (e.g. partial-cache reuse after rollback) issues one
    /// DtoD per row.
    /// </remarks>
    private void WriteF16KvRows(int layerSlot, nint kSrcF32, nint vSrcF32,
                                 ReadOnlySpan<int> positions, int numKvHeads, int headDim)
    {
        nint streamH = _stream.Handle;
        int seqLen = positions.Length;
        int kvElems = numKvHeads * headDim;
        long rowBytes = (long)kvElems * sizeof(ushort);
        int totalElems = seqLen * kvElems;

        // #2299 S2: the Qwen4Exp host keeps K/V in pages (codes + norms, Q8_0 blocks or F16 rows); the cache below is the other hybrid hosts\x27 contiguous one.
        if (_q4 is not null)
        {
            if (_q4eTq is not null) WriteTqKvRowsPaged(layerSlot, kSrcF32, vSrcF32, positions);
            else if (_q4eKvQ8) WriteQ8KvRowsPaged(layerSlot, kSrcF32, vSrcF32, positions, kvElems);
            else WriteF16KvRowsPaged(layerSlot, kSrcF32, vSrcF32, positions, kvElems);
            return;
        }

        bool contiguous = seqLen > 0;
        int maxPos = positions[0];
        for (int i = 0; i < seqLen; i++)
        {
            int p = positions[i];
            if ((uint)p >= (uint)_f16CacheMaxSeqLen)
                throw new ArgumentOutOfRangeException(nameof(positions),
                    $"Position {p} at index {i} exceeds F16 KV cache capacity {_f16CacheMaxSeqLen}.");
            if (p > maxPos) maxPos = p;
            if (i > 0 && positions[i] != positions[i - 1] + 1) contiguous = false;
        }

        // Stage K/V F32→F16 into the shared staging buffer. We do K then V back-to-back
        // and copy each into the cache before reusing the staging for the next side, so
        // a single seqLen × kvElems buffer suffices.
        EnsureF16KvWriteStaging(seqLen, kvElems);
        nint stagingF16 = _f16KvWriteStaging;
        nint kBase = _f16KCache![layerSlot];
        nint vBase = _f16VCache![layerSlot];

        // ── K ──
        _kernels.LaunchConvertF32ToF16(kSrcF32, stagingF16, totalElems, streamH);
        if (contiguous && seqLen > 1)
        {
            long bulkBytes = (long)seqLen * rowBytes;
            nint kDst = kBase + (nint)((long)positions[0] * rowBytes);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(kDst, stagingF16, (nuint)bulkBytes, streamH).ThrowOnError();
        }
        else
        {
            for (int i = 0; i < seqLen; i++)
            {
                nint kDst = kBase + (nint)((long)positions[i] * rowBytes);
                nint kS = stagingF16 + (nint)((long)i * rowBytes);
                CudaDriverApi.cuMemcpyDtoDAsync_v2(kDst, kS, (nuint)rowBytes, streamH).ThrowOnError();
            }
        }

        // ── V ──
        _kernels.LaunchConvertF32ToF16(vSrcF32, stagingF16, totalElems, streamH);
        if (contiguous && seqLen > 1)
        {
            long bulkBytes = (long)seqLen * rowBytes;
            nint vDst = vBase + (nint)((long)positions[0] * rowBytes);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(vDst, stagingF16, (nuint)bulkBytes, streamH).ThrowOnError();
        }
        else
        {
            for (int i = 0; i < seqLen; i++)
            {
                nint vDst = vBase + (nint)((long)positions[i] * rowBytes);
                nint vS = stagingF16 + (nint)((long)i * rowBytes);
                CudaDriverApi.cuMemcpyDtoDAsync_v2(vDst, vS, (nuint)rowBytes, streamH).ThrowOnError();
            }
        }

        int newLength = maxPos + 1;
        if (newLength > _f16CacheCurrentLength)
            _f16CacheCurrentLength = newLength;
    }

    // ──────────────────────────────────────────────────────────────────────
    //  MoE FFN body
    // ──────────────────────────────────────────────────────────────────────

    /// <summary>
    /// MoE SwiGLU FFN forward (qwen35moe variant). Reads pre-normed activations from
    /// <see cref="CudaQwen3MoeHybridForwardState.NormOutput"/> and writes the routed +
    /// shared-expert output back to the same buffer. Entirely on-device — no host
    /// round-trip.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Routed expert pipeline runs through <see cref="CudaMoeFfn"/> with a per-call
    /// adapter that builds per-expert raw-quant pointers from the fused-experts base
    /// pointer + the <c>e * RowByteSize(M*K, qt)</c> stride convention used by the CPU
    /// oracle (<see cref="MoeSwiGluMlp"/>) and the GGUF mmap layout. The adapter
    /// declares <c>NumSharedExperts = 0</c> — <see cref="CudaMoeFfn"/> has a single
    /// <c>Precision</c> field that would force the F32-resident shared experts down
    /// the quantized dequant path. We run the shared expert separately below via
    /// direct cuBLAS F32 GEMM, summed (with optional sigmoid gating for the Qwen1.5
    /// shared-expert-gate variant) into the routed output.
    /// </para>
    /// <para>
    /// The CudaMoeFfn dispatcher syncs the stream once for the topk DtoH copy — for
    /// decode (seqLen=1, K=8) that's <c>8 × sizeof(int) = 32 bytes</c> and is the only
    /// host round-trip per MoE layer. Routed expert dispatch then runs via the
    /// Phase-B grouped quantized GEMV (Q6_K / Q8_0 supported) collapsing all
    /// <c>K_active</c> gate / up projections into two single-launch kernels each.
    /// </para>
    /// </remarks>
    private void ForwardMoeBody(in DeviceLayer lw, int layerIndex, int seqLen, int hiddenSize)
    {
        // CudaMoeFfn zero-clears outputF32 BEFORE it reads hiddenF32 (line ~80 of
        // CudaMoeFfn.cs), so we cannot pass the same pointer for both. The normed input
        // lives in _state.NormOutput; we route the routed-expert sum into _state.HiddenState
        // (currently a duplicate of _state.Residual — the residual was just copied from
        // HiddenState in the outer Forward loop) and copy it back to NormOutput on exit so
        // the final residual add at step 4 reads the right buffer.
        nint streamH = _stream.Handle;
        nint moeInput = _state.NormOutput;
        nint moeOutput = _state.HiddenState;
        long hiddenBytes = (long)seqLen * hiddenSize * sizeof(float);
        if (_q4 is not null)
        {
            Q4EnterStage();
            if (Q4ArenaMutation == Q4ArenaMutant.SharedInputInArena) Q4SaveSharedInputMutant(seqLen);
        }

        if (_edge0 is not null)
        {
            // #2183: Edge0 latent MoE (router + experts on the host reading the pack in place, D / U on the device for device-tier layers).
            // The layer is the caller's, never ambient state: a head layer (index >= NumLayers) has no pack record and must not alias a trunk layer.
            if ((uint)layerIndex >= (uint)Config.NumLayers)
                throw new NotSupportedException($"Edge0 CUDA: routed MoE requested for layer {layerIndex}, outside the {Config.NumLayers} trunk layers (the Edge0 MTP head is not supported on CUDA, #2274).");
            ForwardEdge0Routed(layerIndex, seqLen, moeInput, moeOutput);
            if (lw.Moe.SharedGateDevice is { Length: > 0 })
                ForwardSharedExpertF32(lw.Moe, seqLen, hiddenSize, moeOutput);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.NormOutput, moeOutput, (nuint)hiddenBytes, streamH).ThrowOnError();
            return;
        }

        bool cpuExperts = IsCpuMoeLayer(lw);
        var weights = BuildRoutedMoeLayerWeights(lw.Moe, hiddenSize, cpuExperts ? lw.MoeHost : null);
        if (cpuExperts)
        {
            // #2184: the routed experts of this layer live in the mmap'd GGUF and run on the CPU leg (the router stays on the device).
            SelectMoeStream(lw);
            CudaMoeFfn.ForwardWithHostExperts(moeInput, moeOutput, seqLen, weights, _moeScratch, _cublas.Handle, _kernels, streamH,
                _moeHostLeg, lora: _moeLora);
        }
        else
        CudaMoeFfn.Forward(
            hiddenF32: moeInput,
            outputF32: moeOutput,
            seqLen: seqLen,
            weights: weights,
            scratch: _moeScratch,
            cublasHandle: _cublas.Handle,
            kernels: _kernels,
            stream: streamH,
            lora: _moeLora);   // #2108: per-expert LoRA (null = the unchanged paths)

        // Shared expert(s) — F32 device-resident; one MLP per token, summed into moeOutput.
        // The shared-expert input is the captured pre-MoE normed tensor in
        // _state.GateScratch (see the outer Forward loop).
        if (lw.Moe.SharedGateDevice is { Length: > 0 })
        {
            ForwardSharedExpertF32(lw.Moe, seqLen, hiddenSize, moeOutput);
        }

        // Stage the routed+shared sum back into _state.NormOutput so the caller's
        // step-4 residual add (Residual + NormOutput → HiddenState) sees the right
        // buffer. Single D2D copy of seqLen × hiddenSize × 4B floats (8 KB per token
        // at hiddenSize=2048) — overhead is dominated by the GEMM work.
        CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.NormOutput, moeOutput,
            (nuint)hiddenBytes, streamH).ThrowOnError();
    }

    /// <summary>
    /// Builds a <see cref="CudaMoeLayerWeights"/> view over the routed experts only.
    /// Per-expert pointers slice into the fused <c>GateExpsDevice</c> /
    /// <c>UpExpsDevice</c> / <c>DownExpsDevice</c> raw-quant tensors at byte offset
    /// <c>e * RowByteSize(M × K, qt)</c> — the same stride
    /// <see cref="Qwen3MoeHybridTransformerModel"/> uses on the CPU side
    /// (verified against <see cref="MoeSwiGluMlp.ExecuteRoutedFromAssignments"/>).
    /// Shared experts are intentionally omitted (NumSharedExperts=0); the caller runs
    /// them via the F32 helper below.
    /// </summary>
    private CudaMoeLayerWeights BuildRoutedMoeLayerWeights(in DeviceMoe moe, int hiddenSize, MoeLayerWeights? hostExperts = null)
    {
        int E = moe.NumExperts;
        long gateBytesPerExpert = Dequantize.RowByteSize((long)moe.GateExpsMDim * moe.GateExpsKDim, moe.GateExpsQt);
        long upBytesPerExpert = Dequantize.RowByteSize((long)moe.UpExpsMDim * moe.UpExpsKDim, moe.UpExpsQt);
        long downBytesPerExpert = Dequantize.RowByteSize((long)moe.DownExpsMDim * moe.DownExpsKDim, moe.DownExpsQt);

        var gateProj = new nint[E];
        var upProj = new nint[E];
        var downProj = new nint[E];
        for (int e = 0; e < E; e++)
        {
            gateProj[e] = moe.GateExpsDevice + (nint)(e * gateBytesPerExpert);
            upProj[e] = moe.UpExpsDevice + (nint)(e * upBytesPerExpert);
            downProj[e] = moe.DownExpsDevice + (nint)(e * downBytesPerExpert);
        }

        // F32-only synthetic / parity-test path: when every routed projection is F32 the
        // fused per-expert tensors are just packed row-major F32 matrices, so we drop the
        // dequant round-trip and let CudaMoeFfn dispatch through MoePrecision.F32 — direct
        // cuBLAS LinearF32 per expert. This is the path the CPU-vs-CUDA parity tests
        // exercise; the Quantized path stays the default for real GGUF Q*_K checkpoints.
        bool allRoutedF32 = moe.GateExpsQt == QuantizationType.F32
                            && moe.UpExpsQt == QuantizationType.F32
                            && moe.DownExpsQt == QuantizationType.F32;
        var precision = allRoutedF32 ? MoePrecision.F32 : MoePrecision.Quantized;

        return new CudaMoeLayerWeights(
            numExperts: E,
            numExpertsPerTok: moe.NumExpertsPerTok,
            hiddenSize: hiddenSize,
            moeIntermediateSize: moe.IntermediateSize,
            normTopKProb: moe.NormTopKProb,
            router: moe.GateRouterDevice,
            routerQuantType: moe.GateRouterQt,
            gateProj: gateProj,
            upProj: upProj,
            downProj: downProj,
            // Shared experts handled separately — see ForwardSharedExpertF32.
            numSharedExperts: 0,
            sharedIntermediateSize: 0,
            sharedGateProj: null,
            sharedUpProj: null,
            sharedDownProj: null,
            sharedExpertGate: 0,
            precision: precision,
            gateProjQuantType: moe.GateExpsQt,
            upProjQuantType: moe.UpExpsQt,
            downProjQuantType: moe.DownExpsQt,
            sharedGateProjQuantType: QuantizationType.F32,
            sharedUpProjQuantType: QuantizationType.F32,
            sharedDownProjQuantType: QuantizationType.F32)
        {
            HostExperts = hostExperts,   // #2184: non-null = the routed experts run on the CPU leg from the mmap'd banks
        };
    }

    /// <summary>
    /// Adds the shared-expert SwiGLU MLP contribution to <c>_state.NormOutput</c>.
    /// Reads the original layer input from <c>_state.HiddenState</c> (which already
    /// holds the post-attention residual — see <see cref="Forward(System.ReadOnlySpan{int}, System.ReadOnlySpan{int}, int, IKvCache?)"/>'s
    /// outer loop), but we don't have direct access to it here — instead the caller
    /// guarantees <c>_state.NormOutput</c> was written by RmsNorm(hiddenState, post_attn_norm)
    /// and CudaMoeFfn has overwritten it with the routed output. We need the
    /// post-attn-norm-ed input, so we keep a copy in <c>_state.Residual</c> before
    /// invoking the MoE — see the outer Forward loop. Actually the outer loop already
    /// keeps <c>_state.Residual</c> as the pre-norm value, so we must dedicate a
    /// separate scratch buffer for the shared-expert input. Simpler approach: take
    /// the normed input from <c>_state.NormOutput</c> BEFORE CudaMoeFfn overwrites it
    /// by capturing it in <c>_state.GateScratch</c> just before the MoE call. The
    /// outer loop has been updated accordingly.
    /// </summary>
    /// <remarks>
    /// At Qwen3.6-A3B scale: SharedIntermediateSize=512, hiddenSize=2048. So the
    /// shared MLP is a 2048→512 gate + 2048→512 up + SwiGLU + 512→2048 down. Tiny vs
    /// the routed work; F32 cuBLAS GEMV is fine.
    /// </remarks>
    private void ForwardSharedExpertF32(in DeviceMoe moe, int seqLen, int hiddenSize, nint outF32)
    {
        nint streamH = _stream.Handle;
        if (_q4 is not null) Q4EnterStage();   // the routed experts are summed: their buffers are dead
        int sI = moe.SharedIntermediateSize;
        // The normed input we want is in _state.GateScratch (captured by the outer loop
        // before the routed MoE overwrote its output). See Forward() body.
        nint sharedInput = _q4 is not null ? Q4SharedExpertInput : _state.GateScratch;
        // Per-token scratch buffers reused — these are sized to seqLen * sI, but
        // _state.GdnQkvBuf is conv-sized (seqLen * convDim); for qwen35moe convDim
        // includes 2*NKHead*DState + NVHead*DState = (2 + groupRatio) * groups * DState.
        // The smaller candidates are _state.GdnZBuf (seqLen * NVHead*DState = seqLen * 4096
        // for our config) which dwarfs sI*seqLen. Just allocate dedicated buffers — at
        // qwen35moe sI=512 we'd want sI*seqLen * 4B per scratch, but for the typical decode
        // (seqLen=1) that's 2 KB. To avoid permanent allocation when shared experts are
        // absent we lazily allocate three small per-call scratches under the moe-scratch
        // umbrella; for now we share with the routed _moeScratch instance's shared-* buffers.
        // CudaMoeScratch only allocates these when the bundle declares numSharedExperts > 0,
        // which we set to 0 above; so use a local re-EnsureCapacity flag... simplest path:
        // allocate the four shared buffers on this object as model-private once.
        EnsureSharedExpertScratch(seqLen, hiddenSize, sI);

        long sIBytes = (long)seqLen * sI * sizeof(float);

        // 1. Optional sigmoid gate: scale = sigmoid(hidden @ gate_logit)
        bool hasGate = moe.SharedExpertGateDevice != 0;

        // 2. gate proj + up proj (F32 GEMMs).
        if (moe.SharedRaw)
        {
            SharedGemm(moe.SharedGateDevice[0], moe.SharedGateQt, sharedInput, _sharedGateBuf, sI, hiddenSize, seqLen);   // #2184: raw blocks, read in place
            SharedGemm(moe.SharedUpDevice[0], moe.SharedUpQt, sharedInput, _sharedUpBuf, sI, hiddenSize, seqLen);
        }
        else
        {
        CudaGemm.LinearF32(_cublas.Handle, sharedInput, moe.SharedGateDevice[0],
            _sharedGateBuf, seqLen, hiddenSize, sI, streamH);
        CudaGemm.LinearF32(_cublas.Handle, sharedInput, moe.SharedUpDevice[0],
            _sharedUpBuf, seqLen, hiddenSize, sI, streamH);
        }
        ApplyLoraSite(Qwen3MoeHybridLora.SharedGateProj, sharedInput, _sharedGateBuf, seqLen);   // #2121: before SwiGLU
        ApplyLoraSite(Qwen3MoeHybridLora.SharedUpProj, sharedInput, _sharedUpBuf, seqLen);

        // 3. SwiGLU element-wise: silu(gate) * up → silu buffer.
        _kernels.LaunchSwiGLUF32(_sharedGateBuf, _sharedUpBuf, _sharedSiluBuf,
            sI, seqLen, streamH);

        // 4. down proj into a dedicated buffer, then sum into outF32.
        if (moe.SharedRaw) SharedGemm(moe.SharedDownDevice[0], moe.SharedDownQt, _sharedSiluBuf, _sharedDownBuf, hiddenSize, sI, seqLen);
        else
        CudaGemm.LinearF32(_cublas.Handle, _sharedSiluBuf, moe.SharedDownDevice[0],
            _sharedDownBuf, seqLen, sI, hiddenSize, streamH);
        ApplyLoraSite(Qwen3MoeHybridLora.SharedDownProj, _sharedSiluBuf, _sharedDownBuf, seqLen);   // before the sigmoid shared-expert gate scales the row

        if (hasGate)
        {
            // sigmoid_logit = hidden · gate (per token) — compute per-token sigmoid scale,
            // then a scaled add into outF32.
            if (_moeLora is { } gateLora && gateLora.Targets(Qwen3MoeHybridLora.SharedGateVectorSite))
            {
                // #2131: the gate vector's LoRA delta (hidden -> 1) joins the LOGIT before the sigmoid. The fused logit+sigmoid kernel cannot take a delta, so while the adapter targets this
                // site the logit is computed by a plain GEMV, the delta added to it, and an in-place sigmoid turns it into the scale (same values as the fused kernel up to summation order).
                CudaGemm.LinearF32(_cublas.Handle, sharedInput, moe.SharedExpertGateDevice, _sharedScaleBuf, seqLen, hiddenSize, 1, streamH);
                ApplyLoraSite(Qwen3MoeHybridLora.SharedGateVectorSite, sharedInput, _sharedScaleBuf, seqLen);
                _kernels.LaunchSigmoidF32(_sharedScaleBuf, seqLen, streamH);
            }
            else
            _kernels.LaunchMoeSigmoidLogitF32(
                sharedInput, moe.SharedExpertGateDevice, _sharedScaleBuf,
                seqLen, hiddenSize, streamH);
            _kernels.LaunchMoeAxpyScaledPerTokenF32(
                outF32, _sharedDownBuf, _sharedScaleBuf, seqLen, hiddenSize, streamH);
        }
        else
        {
            _kernels.LaunchMoeAxpyUnweightedF32(outF32, _sharedDownBuf, seqLen, hiddenSize, streamH);
        }
    }

    // ── Shared-expert per-call scratch (lazy, F32) ──
    // Allocated by EnsureSharedExpertScratch on first MoE forward that has a shared
    // expert. Sized to (capSeqLen × max(hidden, sI)) so all three reuse one alloc class
    // but each gets its own buffer for clarity.
    private nint _sharedGateBuf;     // [seqLen, sI]
    private nint _sharedUpBuf;       // [seqLen, sI]
    private nint _sharedSiluBuf;     // [seqLen, sI]
    private nint _sharedDownBuf;     // [seqLen, hidden]
    private nint _sharedScaleBuf;    // [seqLen]
    private int _sharedScratchSeqLen;
    private int _sharedScratchSI;
    private int _sharedScratchHidden;

    private void FreeSharedExpertScratch()
    {
        if (_q4 is not null) return;   // #2349: views into the stage arena
        FreeIfNonZero(ref _sharedGateBuf);
        FreeIfNonZero(ref _sharedUpBuf);
        FreeIfNonZero(ref _sharedSiluBuf);
        FreeIfNonZero(ref _sharedDownBuf);
        FreeIfNonZero(ref _sharedScaleBuf);
        _sharedScratchSeqLen = 0;
    }

    private void EnsureSharedExpertScratch(int seqLen, int hiddenSize, int sI)
    {
        if (_q4 is not null)
        {
            if (seqLen <= _sharedScratchSeqLen && sI <= _q4Arena!.Shape.SharedInter) return;
            throw new InvalidOperationException($"The qwen4exp stage arena was not prepared for a shared expert of {seqLen} rows x {sI}.");
        }
        if (seqLen <= _sharedScratchSeqLen
            && sI == _sharedScratchSI
            && hiddenSize == _sharedScratchHidden)
            return;

        FreeSharedExpertScratch();

        int cap = (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(seqLen, 1));
        _sharedGateBuf = AllocDevice((long)cap * sI * sizeof(float));
        _sharedUpBuf = AllocDevice((long)cap * sI * sizeof(float));
        _sharedSiluBuf = AllocDevice((long)cap * sI * sizeof(float));
        _sharedDownBuf = AllocDevice((long)cap * hiddenSize * sizeof(float));
        _sharedScaleBuf = AllocDevice((long)cap * sizeof(float));
        _sharedScratchSeqLen = cap;
        _sharedScratchSI = sI;
        _sharedScratchHidden = hiddenSize;
    }

    // ──────────────────────────────────────────────────────────────────────
    //  Gemm dispatcher — quantised-direct GEMV (decode) / HGEMM-after-F16-dequant (prefill)
    // ──────────────────────────────────────────────────────────────────────

    /// <summary><c>DOTLLM_CUDA_SHARED_MMQ=0</c>: the shared expert's multi-row projections take <see cref="Gemm"/>'s dequant-to-F16 path again (A/B, #2292).</summary>
    internal static bool DisableSharedMmq { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_CUDA_SHARED_MMQ") == "0";

    /// <summary>
    /// A shared-expert projection (#2292): multi-row calls with a type the in-place MMQ covers (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS; M % 64 == 0, K % 256 == 0) read the
    /// blocks in place, the activations quantized to q8 into the F16 activation scratch (rows x 1.125 K bytes, under the rows x 2 K the dequant path
    /// stages there) instead of dequantizing the matrix to the F16 weight scratch (rule 2). Everything else is <see cref="Gemm"/>. Counted per path.
    /// </summary>
    private void SharedGemm(nint weight, QuantizationType qt, nint x, nint y, int m, int k, int rows)
    {
        if (rows > 1 && qt != QuantizationType.F32 && qt != QuantizationType.F16)
        {
            if (!DisableSharedMmq && CudaKernels.MoeMmqShapeOk(m, k) && _kernels.HasMoeMmq(qt))
            {
                EnsureActivF16InScratch((CudaKernels.MmqSingleScratchBytes(rows, k) + 1) / 2);
                _kernels.LaunchMmqSingle(qt, weight, x, y, m, k, rows, _activF16InScratch, _stream.Handle);
                CudaMoeFfn.CountProjection(qt, CudaMoeFfn.ProjectionPath.InPlace);
                return;
            }
            CudaMoeFfn.CountProjection(qt, CudaMoeFfn.ProjectionPath.Widen);
        }
        else if (rows == 1 && qt != QuantizationType.F32) CudaMoeFfn.CountProjection(qt, CudaMoeFfn.ProjectionPath.Gemv);
        Gemm(weight, qt, x, y, m, k, rows);
    }

    /// <summary>
    /// Per-layer F32-in / F32-out projection dispatcher. Routes through the smallest-VRAM
    /// path that produces correct output for the given quant type and batch shape:
    /// <list type="bullet">
    ///   <item><term>F32 weights</term><description>cuBLAS <see cref="CudaGemm.LinearF32"/>
    ///     directly on the raw weight pointer; no dequant.</description></item>
    ///   <item><term>Decode (<paramref name="seqLen"/> == 1), Q8_0</term><description>
    ///     <see cref="CudaKernels.LaunchQuantizedGemvF32In"/> — single-launch F32-in/F32-out
    ///     fused dequant+GEMV. No staging buffers needed.</description></item>
    ///   <item><term>Decode (<paramref name="seqLen"/> == 1), supported Q-type</term>
    ///     <description>Stage input F32→F16 → run MMQ/MMVQ-large
    ///     (<c>LaunchQuantizedGemvMmq</c>) or the legacy per-row
    ///     <c>LaunchQuantizedGemv</c> in F16 → stage output F16→F32. Per-call F16 staging
    ///     is tiny (≤ <c>max(M,K)</c> halfs). Mirrors the dense
    ///     <c>CudaTransformerModel.Project()</c> decode branch.</description>
    ///   </item>
    ///   <item><term>Prefill (<paramref name="seqLen"/> &gt; 1)</term><description>Dequantise
    ///     the weight tile to <see cref="_dequantScratchF16Weight"/> (F16) → stage input F32→F16 →
    ///     cuBLAS HGEMM → stage output F16→F32. Mirrors the dense prefill branch. The F16 weight
    ///     scratch is <c>m*k × 2 B</c>, allocated on first use and grown only (issue #495).
    ///     </description></item>
    ///   <item><term>F16 weights</term><description>Decode goes via the F16→F16 GEMV path
    ///     directly (no dequant). Prefill copies the F16 weight to the dequant scratch (no
    ///     conversion) and runs HGEMM.</description></item>
    /// </list>
    /// The <c>_dequantScratchF16Weight</c> allocation is only touched on prefill — decode-time
    /// projections never expand a weight tile to dense memory, so on a model whose prefill is
    /// fully covered by packed paths it is never allocated at all (issue #495).
    /// </summary>
    /// <param name="weight">Device pointer to raw weight bytes (quant-format or F16/F32).</param>
    /// <param name="qt">Quantization type of the weight.</param>
    /// <param name="x">Device F32 input pointer [seqLen, K].</param>
    /// <param name="y">Device F32 output pointer [seqLen, M].</param>
    /// <param name="m">Output dimension (rows of the weight matrix).</param>
    /// <param name="k">Input dimension (cols of the weight matrix).</param>
    /// <param name="seqLen">Number of input rows.</param>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Gemm(nint weight, QuantizationType qt, nint x, nint y, int m, int k, int seqLen)
    {
        nint streamH = _stream.Handle;

        if (qt == QuantizationType.F32)
        {
            // Direct F32 — no dequant.
            CudaGemm.LinearF32(_cublas.Handle, x, weight, y, seqLen, k, m, streamH);
            return;
        }

        if (seqLen == 1)
        {
            // ── Decode path: quantised-direct GEMV ──
            // Special-cased Q8_0 has a single-launch F32-in/F32-out kernel that fuses
            // dequant + matmul + the F32 cast — avoids two staging launches.
            if (qt == QuantizationType.Q8_0)
            {
                _kernels.LaunchQuantizedGemvF32In(weight, x, y, m, k, streamH);
                return;
            }

            // General decode path: F32→F16 input stage → F16 GEMV (quantised-direct) →
            // F16→F32 output stage. Per-call F16 staging is <= max(m, k) halfs (~kilobytes
            // for hidden ≤ 4096) vs the multi-GB F32 weight expansion the previous path used.
            if (qt == QuantizationType.F16
                || _kernels.HasMmq(qt)
                || _kernels.HasQuantizedGemvKernel(qt))
            {
                EnsureActivF16InScratch(k);
                EnsureActivF16OutScratch(m);
                _kernels.LaunchConvertF32ToF16(x, _activF16InScratch, k, streamH);

                if (qt == QuantizationType.F16)
                {
                    // F16 weight + F16 input → cuBLAS GEMV (HGEMM-1xK).
                    CudaGemm.GemvF16(_cublas.Handle, weight, _activF16InScratch,
                        _activF16OutScratch, m, k, streamH);
                }
                else if (_kernels.HasMmq(qt) && !CudaKernels.ForceDirectGemv)
                {
                    // Prefer MMQ/MMVQ-large where available. preqScratch=0 keeps this
                    // path stateless — we don't share a pre-Q8_1 buffer across the MoE
                    // model's projections (the dense path does, but the MoE residual
                    // stream layout doesn't pool an equivalent scratch). The on-the-fly
                    // Stage 1 path inside the kernel runs instead — adds ~µs per call,
                    // dwarfed by the VRAM win.
                    _kernels.LaunchQuantizedGemvMmq(weight, qt,
                        _activF16InScratch, _activF16OutScratch, m, k, preqScratch: 0, streamH);
                }
                else
                {
                    // Legacy per-row quantised GEMV — covers Q5_0 and anything MMQ doesn't.
                    _kernels.LaunchQuantizedGemv(weight, qt,
                        _activF16InScratch, _activF16OutScratch, m, k, streamH);
                }

                _kernels.LaunchConvertF16ToF32(_activF16OutScratch, y, m, streamH);
                return;
            }
        }

        // ── Prefill (seqLen > 1) and decode fallback ──
        // Dequant the weight tile to F16, stage input F32→F16, cuBLAS HGEMM, stage
        // output F16→F32. The F16 weight scratch is the model-owned _dequantScratchF16Weight
        // (issue #495: allocated here on first use, grown only). All quant types that LaunchDequantToF16
        // covers route through here — same kernel coverage as the dense prefill path.
        long totalElems = (long)m * k;
        int totalElemsI = checked((int)totalElems);
        // LaunchConvertF32ToF16 / LaunchConvertF16ToF32 take `int n` — checked casts will
        // surface an OverflowException if a future caller ever uses seqLen × {k,m} > 2^31
        // (e.g. lm_head at vocab≈152k with seqLen > ~14k). Realistic contexts stay well
        // under that — no need to tile today, but make the failure mode explicit.
        int activInElems  = checked((int)((long)seqLen * k));
        int activOutElems = checked((int)((long)seqLen * m));
        EnsureActivF16InScratch(activInElems);
        EnsureActivF16OutScratch(activOutElems);

        // F16-weight branch: no dequant needed — copy is implicit (LaunchDequantToF16
        // handles QuantizationType.F16 as a DtoD copy already).
        EnsureDequantScratchF16Weight(totalElems);   // #495: demand-sized, grow-only
        _kernels.LaunchDequantToF16(weight, qt, _dequantScratchF16Weight, totalElemsI, streamH);
        _kernels.LaunchConvertF32ToF16(x, _activF16InScratch, activInElems, streamH);
        CudaGemm.LinearF16(_cublas.Handle, _activF16InScratch, _dequantScratchF16Weight,
            _activF16OutScratch, seqLen, k, m, streamH);
        _kernels.LaunchConvertF16ToF32(_activF16OutScratch, y, activOutElems, streamH);
    }

    /// <summary>Test observable (#2351 / #2292): how many times a forward scratch (F16 activation in / out, F16 weight dequant) was grown. A forward after <see cref="PrewarmForwardScratch"/> must not move it.</summary>
    internal long ForwardScratchGrowths { get; private set; }

    private void EnsureActivF16InScratch(long halfs)
    {
        if (halfs <= _activF16InScratchElems) return;
        ForwardScratchGrowths++;
        FreeIfNonZero(ref _activF16InScratch);
        _activF16InScratchElems = 0;
        _activF16InScratch = AllocDevice(halfs * sizeof(ushort));
        _activF16InScratchElems = halfs;
    }

    private void EnsureActivF16OutScratch(long halfs)
    {
        if (halfs <= _activF16OutScratchElems) return;
        ForwardScratchGrowths++;
        FreeIfNonZero(ref _activF16OutScratch);
        _activF16OutScratchElems = 0;
        _activF16OutScratch = AllocDevice(halfs * sizeof(ushort));
        _activF16OutScratchElems = halfs;
    }

    /// <summary>Issue #495: grows the F16 weight-dequant scratch to the <c>m*k</c> of the
    /// projection about to run. Grow-only, allocated on first actual use.</summary>
    private void EnsureDequantScratchF16Weight(long halfs)
    {
        if (halfs <= _dequantScratchElems) return;
        ForwardScratchGrowths++;
        // Round up to a whole K-quant super-block: dequant_q{2,3,4,5,6}_k_f16 are driven by a
        // super-block count and each block unconditionally writes all 256 of its elements, with no
        // per-element tail guard. Every block-quantised GGUF tensor has a row length that is a
        // multiple of its block size, so m*k already is — but the old buffer was sized to the
        // largest tile and so carried slack for every smaller one, and an exactly-sized buffer does
        // not. 510 bytes of insurance against a shape that is not.
        halfs = (halfs + 255) & ~255L;
        FreeIfNonZero(ref _dequantScratchF16Weight);
        _dequantScratchElems = 0;
        // #1099: admitted against free VRAM (freed first, so the figure includes the old buffer), so a
        // dequant that cannot fit is a clean refusal rather than a WDDM spill into shared memory.
        AdmitDeviceGrowth(halfs * sizeof(ushort), $"F16 weight-dequant scratch ({halfs:N0} elements)");
        _dequantScratchF16Weight = AllocDevice(halfs * sizeof(ushort));
        _dequantScratchElems = halfs;
    }

    /// <summary>Free device memory a dequant-scratch growth must leave (<see cref="DeviceMemoryBudget.ReserveEnvVar"/>).</summary>
    private static readonly long VramReserveBytes =
        DeviceMemoryBudget.ResolveReserveBytes(Environment.GetEnvironmentVariable(DeviceMemoryBudget.ReserveEnvVar));

    /// <summary>
    /// Refuses a device allocation of <paramref name="bytes"/> that would not leave
    /// <see cref="VramReserveBytes"/> free (issue #1099; the dense hybrid's #1068 admission).
    /// </summary>
    /// <param name="bytes">Bytes about to be allocated.</param>
    /// <param name="what">What they are for, for the error message.</param>
    /// <param name="releasedBytes">Bytes the caller frees before it allocates; they count as free.</param>
    /// <exception cref="DeviceMemoryAdmissionException">The allocation does not fit.</exception>
    private void AdmitDeviceGrowth(long bytes, string what, long releasedBytes = 0)
    {
        long free = QueryFreeDeviceBytes() + releasedBytes;
        if (DeviceMemoryBudget.Fits(free, bytes, VramReserveBytes)) return;
        // #2292: between forwards the qwen4exp scratch is the lowest-priority consumer: K/V growth, a checkpoint or an MTP head takes its memory, and the next forward re-allocates what then fits.
        if (_q4Scratch?.Yield() == true && DeviceMemoryBudget.Fits(free = QueryFreeDeviceBytes() + releasedBytes, bytes, VramReserveBytes)) return;
        string message = DeviceMemoryBudget.DescribeRefusal(what, bytes, free, VramReserveBytes);
        if (_q4Scratch?.Busy != true) Console.Error.WriteLine($"[dotllm] ERROR: {message}");   // a step-down attempt is not an error; a refusal that ends the forward is thrown either way
        throw new DeviceMemoryAdmissionException(message, bytes, free, VramReserveBytes);
    }

    /// <summary>
    /// The LM head over <paramref name="seqLen"/> rows (issue #1099). This host has no packed
    /// multi-row kernel, so a multi-row head goes through dequant + cuBLAS — but in output-row tiles
    /// bounded by the scratch the layers already use (<see cref="CudaWideProjection"/>), not as one
    /// whole <c>[vocab, hidden]</c> F16 copy (~1 GiB for a 248k vocabulary at hidden 2048).
    /// </summary>
    private void GemmLmHead(nint weight, QuantizationType qt, nint x, nint y, int m, int k, int seqLen)
    {
        long bound = Math.Max(_dequantScratchElems, CudaWideProjection.TileFloorElems);
        if (seqLen == 1 || (long)m * k <= bound || !CudaWideProjection.SupportsRowTiles(qt)
            || CudaWideProjection.BoundedLmHeadOverride == false)
        {
            Gemm(weight, qt, x, y, m, k, seqLen);
            return;
        }

        int tileRows = CudaWideProjection.TileRows(m, k, bound);
        if (!_warnedLmHeadTiled)
        {
            _warnedLmHeadTiled = true;
            Console.Error.WriteLine(
                $"[dotLLM.Cuda] LM head ({qt}) has no packed multi-row kernel: {seqLen}-row logits dequantize it in " +
                $"{(m + tileRows - 1) / tileRows} tiles of {(long)tileRows * k * sizeof(ushort) >> 20} MiB F16 " +
                $"instead of one {(long)m * k * sizeof(ushort) >> 20} MiB copy (issue #1099).");
        }
        nint streamH = _stream.Handle;
        int activInElems = checked(seqLen * k);
        int activOutElems = checked(seqLen * m);
        EnsureActivF16InScratch(activInElems);
        EnsureActivF16OutScratch(activOutElems);
        EnsureDequantScratchF16Weight((long)tileRows * k);
        _kernels.LaunchConvertF32ToF16(x, _activF16InScratch, activInElems, streamH);
        _lmHeadDequantTiles += CudaWideProjection.RunTiled(_kernels, _cublas.Handle, weight, qt,
            _activF16InScratch, _activF16OutScratch, f32Out: false, m, k, seqLen,
            _dequantScratchF16Weight, tileRows, streamH);
        _kernels.LaunchConvertF16ToF32(_activF16OutScratch, y, activOutElems, streamH);
    }

    /// <summary>Test hook (issue #1099): LM-head dequant tiles launched since the model was created.</summary>
    internal int LmHeadDequantTiles => _lmHeadDequantTiles;

    /// <summary>Device bytes currently held by the F16 weight-dequant scratch (issue #495).</summary>
    public long DequantScratchF16WeightBytes => _dequantScratchElems * sizeof(ushort);

    // ──────────────────────────────────────────────────────────────────────
    //  Host fallbacks — temporary CPU paths used while waiting on CUDA kernels.
    //  Each one mirrors the CPU oracle exactly and is gated behind a TODO.
    // ──────────────────────────────────────────────────────────────────────

    /// <summary>
    /// TODO(CUDA-KERNEL): Replace with LaunchGdnDecayF32 (fused softplus+exp+A*).
    /// Computes g[t, vh] = exp(softplus(alpha[t, vh] + dt_bias[vh]) * A[vh]) in place on alphaBuf.
    /// </summary>
    private void LaunchGdnDecayHostFallback(nint alphaBufDev, nint dtBiasDev, nint aDev,
                                            int seqLen, int nVHead)
    {
        _stream.Synchronize();
        int n = seqLen * nVHead;
        float[] alphaHost = new float[n];
        float[] dtBiasHost = new float[nVHead];
        float[] aHost = new float[nVHead];
        fixed (float* pAlpha = alphaHost)
        {
            CudaDriverApi.cuMemcpyDtoH_v2((nint)pAlpha, alphaBufDev,
                (nuint)((long)n * sizeof(float))).ThrowOnError();
        }
        fixed (float* pDt = dtBiasHost)
        {
            CudaDriverApi.cuMemcpyDtoH_v2((nint)pDt, dtBiasDev,
                (nuint)((long)nVHead * sizeof(float))).ThrowOnError();
        }
        fixed (float* pA = aHost)
        {
            CudaDriverApi.cuMemcpyDtoH_v2((nint)pA, aDev,
                (nuint)((long)nVHead * sizeof(float))).ThrowOnError();
        }
        for (int t = 0; t < seqLen; t++)
        {
            int off = t * nVHead;
            for (int vh = 0; vh < nVHead; vh++)
            {
                float alpha = alphaHost[off + vh] + dtBiasHost[vh];
                float sp = MathF.Log(1f + MathF.Exp(alpha));
                alphaHost[off + vh] = MathF.Exp(sp * aHost[vh]);
            }
        }
        fixed (float* pAlpha = alphaHost)
        {
            CudaDriverApi.cuMemcpyHtoD_v2(alphaBufDev, (nint)pAlpha,
                (nuint)((long)n * sizeof(float))).ThrowOnError();
        }
    }

    /// <summary>
    /// TODO(CUDA-KERNEL): Replace with LaunchSigmoidF32 (in-place).
    /// </summary>
    private void LaunchSigmoidHostFallback(nint bufDev, long elems)
    {
        _stream.Synchronize();
        float[] host = new float[elems];
        fixed (float* p = host)
        {
            CudaDriverApi.cuMemcpyDtoH_v2((nint)p, bufDev,
                (nuint)(elems * sizeof(float))).ThrowOnError();
        }
        for (long i = 0; i < elems; i++)
        {
            host[i] = 1f / (1f + MathF.Exp(-host[i]));
        }
        fixed (float* p = host)
        {
            CudaDriverApi.cuMemcpyHtoD_v2(bufDev, (nint)p,
                (nuint)(elems * sizeof(float))).ThrowOnError();
        }
    }

    /// <summary>
    /// TODO(CUDA-KERNEL): Replace with LaunchSiluF32 (in-place).
    /// </summary>
    private void LaunchSiluHostFallback(nint bufDev, long elems)
    {
        _stream.Synchronize();
        float[] host = new float[elems];
        fixed (float* p = host)
        {
            CudaDriverApi.cuMemcpyDtoH_v2((nint)p, bufDev,
                (nuint)(elems * sizeof(float))).ThrowOnError();
        }
        for (long i = 0; i < elems; i++)
        {
            float x = host[i];
            host[i] = x * (1f / (1f + MathF.Exp(-x)));
        }
        fixed (float* p = host)
        {
            CudaDriverApi.cuMemcpyHtoD_v2(bufDev, (nint)p,
                (nuint)(elems * sizeof(float))).ThrowOnError();
        }
    }

    /// <summary>
    /// TODO(CUDA-KERNEL): Replace with LaunchSigmoidMulF32 (a *= sigmoid(b), elementwise).
    /// </summary>
    private void LaunchSigmoidMulHostFallback(nint aDev, nint bDev, long elems)
    {
        _stream.Synchronize();
        float[] aHost = new float[elems];
        float[] bHost = new float[elems];
        fixed (float* pa = aHost)
        {
            CudaDriverApi.cuMemcpyDtoH_v2((nint)pa, aDev,
                (nuint)(elems * sizeof(float))).ThrowOnError();
        }
        fixed (float* pb = bHost)
        {
            CudaDriverApi.cuMemcpyDtoH_v2((nint)pb, bDev,
                (nuint)(elems * sizeof(float))).ThrowOnError();
        }
        for (long i = 0; i < elems; i++)
        {
            float bi = bHost[i];
            aHost[i] *= 1f / (1f + MathF.Exp(-bi));
        }
        fixed (float* pa = aHost)
        {
            CudaDriverApi.cuMemcpyHtoD_v2(aDev, (nint)pa,
                (nuint)(elems * sizeof(float))).ThrowOnError();
        }
    }

    // ──────────────────────────────────────────────────────────────────────
    //  Disposal
    // ──────────────────────────────────────────────────────────────────────

    /// <inheritdoc/>
    public void Dispose()
    {
        _spillMonitor.Dispose();
        if (_disposed) return;
        _disposed = true;
        _context.MakeCurrent();
        ReleaseQ4Arena();   // #2349: first, so nothing below sees a pointer into it
        _tapState?.Dispose();
        DisposeLora();
        DisposeMtp();   // #2185: the MTP head (device layer, scratch, draft argmax)
        _q4?.Dispose();
        _q4 = null;
        _edge0?.Dispose();   // #2183: after _q4 (the n-gram branch reads the FP8 table and shares the pool)
        _edge0 = null;

        // Per-layer weight free.
        for (int i = 0; i < _layers.Length; i++)
        {
            FreeLayer(ref _layers[i]);
        }

        FreeIfNonZero(ref _gateWidenScratch);
        _gateWidenScratchElems = 0;
        FreeIfNonZero(ref _dequantScratchF16Weight);
        _dequantScratchElems = 0;
        FreeIfNonZero(ref _activF16InScratch);
        FreeIfNonZero(ref _activF16OutScratch);

        if (_ownsEmbedF32)
        {
            nint p = _embedF32Device;
            if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        }

        // Output stage. Output may alias the embedding table — only free when we own it.
        nint outNormPtr = _outputNormDevice;
        if (outNormPtr != 0) CudaDriverApi.cuMemFree_v2(outNormPtr);
        if (_ownsOutputDevice)
        {
            nint outPtr = _outputDevice;
            if (outPtr != 0) CudaDriverApi.cuMemFree_v2(outPtr);
        }
        nint embPtr = _tokenEmbedDevice;
        if (embPtr != 0) CudaDriverApi.cuMemFree_v2(embPtr);

        // Shared-expert scratch (lazily allocated).
        FreeIfNonZero(ref _sharedGateBuf);
        FreeIfNonZero(ref _sharedUpBuf);
        FreeIfNonZero(ref _sharedSiluBuf);
        FreeIfNonZero(ref _sharedDownBuf);
        FreeIfNonZero(ref _sharedScaleBuf);

        // Per-attention-layer F16 KV cache + per-step staging scratches.
        if (_f16KCache is not null)
        {
            for (int i = 0; i < _f16KCache.Length; i++)
            {
                if (_f16KCache[i] != 0) CudaDriverApi.cuMemFree_v2(_f16KCache[i]);
                if (_f16VCache![i] != 0) CudaDriverApi.cuMemFree_v2(_f16VCache[i]);
            }
            _f16KCache = null;
            _f16VCache = null;
        }
        FreeQ4ePages();
        FreeIfNonZero(ref _q4UncachedTables);
        _q4eTq?.Dispose(); _q4eTq = null;
        FreeIfNonZero(ref _tqMutScratch);
        FreeIfNonZero(ref _f16KvWriteStaging);
        FreeIfNonZero(ref _f32KvReadStagingK);
        FreeIfNonZero(ref _f32KvReadStagingV);

        _moeScratch.Dispose();
        DisposeMoeStreams();      // #2184: per-layout streaming rings + their shared page-locked span
        _moeHostLeg?.Dispose();   // #2184: CPU leg
        FreeRowSnapshots();   // #2291
        _state.Dispose();
        Interlocked.Exchange(ref _spareGdnCheckpoint, null)?.Dispose();
        _gdnCache.Dispose();
        _kernels.Dispose();
        _cublas.Dispose();
        _stream.Dispose();
        _context.Dispose();

        GC.SuppressFinalize(this);
    }

    private static void FreeLayer(ref DeviceLayer layer)
    {
        FreeIfNonZero(ref layer.AttnNormWeightDevice);
        FreeIfNonZero(ref layer.PostAttnNormWeightDevice);

        if (layer.Gdn is { } gdn)
        {
            FreeIfNonZero(ref gdn.QkvDevice);
            FreeIfNonZero(ref gdn.GateDevice);
            FreeIfNonZero(ref gdn.AlphaDevice);
            FreeIfNonZero(ref gdn.BetaDevice);
            FreeIfNonZero(ref gdn.Conv1dWeightDevice);
            FreeIfNonZero(ref gdn.Conv1dBiasDevice);
            FreeIfNonZero(ref gdn.ADevice);
            FreeIfNonZero(ref gdn.DtBiasDevice);
            FreeIfNonZero(ref gdn.SsmNormDevice);
            FreeIfNonZero(ref gdn.OutDevice);
            layer.Gdn = gdn;
        }
        if (layer.FullAttn is { } attn)
        {
            FreeIfNonZero(ref attn.QDevice);
            FreeIfNonZero(ref attn.KDevice);
            FreeIfNonZero(ref attn.VDevice);
            FreeIfNonZero(ref attn.ODevice);
            FreeIfNonZero(ref attn.QNormDevice);
            FreeIfNonZero(ref attn.KNormDevice);
            layer.FullAttn = attn;
        }
        var moe = layer.Moe;
        FreeIfNonZero(ref moe.GateRouterDevice);
        FreeIfNonZero(ref moe.GateExpsDevice);
        FreeIfNonZero(ref moe.UpExpsDevice);
        FreeIfNonZero(ref moe.DownExpsDevice);
        FreeIfNonZero(ref moe.SharedExpertGateDevice);
        if (moe.SharedGateDevice is not null)
        {
            for (int s = 0; s < moe.SharedGateDevice.Length; s++)
            {
                if (moe.SharedGateDevice[s] != 0) CudaDriverApi.cuMemFree_v2(moe.SharedGateDevice[s]);
                if (moe.SharedUpDevice[s] != 0) CudaDriverApi.cuMemFree_v2(moe.SharedUpDevice[s]);
                if (moe.SharedDownDevice[s] != 0) CudaDriverApi.cuMemFree_v2(moe.SharedDownDevice[s]);
            }
        }
        layer.Moe = moe;
    }

    // ──────────────────────────────────────────────────────────────────────
    //  Static helpers
    // ──────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Allocates a device buffer. <paramref name="allocs"/> (#383), when supplied, is the
    /// caller's allocation ledger — every pointer is appended the instant <c>cuMemAlloc</c>
    /// succeeds, so a throw anywhere later in the same load sequence can free everything
    /// allocated so far. Null (the default) preserves every pre-existing runtime call site's
    /// behavior unchanged (per-instance scratch buffers own their own field-based cleanup via
    /// <c>Dispose</c>, not this ledger).
    /// </summary>
    private static nint AllocDevice(long bytes, List<nint>? allocs = null)
    {
        CudaDriverApi.cuMemAlloc_v2(out nint ptr, (nuint)bytes).ThrowOnError();
        allocs?.Add(ptr);
        return ptr;
    }

    private static void CopyHtoD(nint dst, nint src, long bytes)
    {
        CudaDriverApi.cuMemcpyHtoD_v2(dst, src, (nuint)bytes).ThrowOnError();
    }

    private static void FreeIfNonZero(ref nint ptr)
    {
        if (ptr != 0)
        {
            CudaDriverApi.cuMemFree_v2(ptr);
            ptr = 0;
        }
    }

    /// <summary>
    /// Dequantizes a small tensor to F32 on the host then uploads to device.
    /// Used for norms, A, dt_bias, ssm_norm, conv1d_weight (host-dequant is cheap for
    /// these shapes).
    /// </summary>
    private static nint UploadF32Tensor(GgufDataBase dataBase, GgufTensorDescriptor desc, int expectedElems, List<nint>? allocs = null)
    {
        float[] host = new float[expectedElems];
        Dequantize.ToFloat32(dataBase.Of(desc), expectedElems,
            desc.QuantizationType, host);
        nint device = AllocDevice((long)expectedElems * sizeof(float), allocs);
        fixed (float* p = host)
        {
            CopyHtoD(device, (nint)p, (long)expectedElems * sizeof(float));
        }
        return device;
    }

    /// <summary>
    /// Uploads a tensor's raw quantized bytes to device unmodified. The output device
    /// pointer holds the same byte representation as the source mmap region; dequant
    /// happens at GEMM time via <see cref="Gemm"/>.
    /// </summary>
    private static nint UploadRawTensor(GgufDataBase dataBase, GgufTensorDescriptor desc, List<nint>? allocs = null)
    {
        int innerDim = desc.Shape[0];
        long outerDim = desc.Shape.ElementCount / innerDim;
        long bytes = Dequantize.RowByteSize(innerDim, desc.QuantizationType) * outerDim;
        nint device = AllocDevice(bytes, allocs);
        CopyHtoD(device, dataBase.Of(desc), bytes);
        return device;
    }

    // ──────────────────────────────────────────────────────────────────────
    //  Per-layer device-side bundles
    // ──────────────────────────────────────────────────────────────────────

    /// <summary>Per-layer device pointers (norms + token-mixing + MoE).</summary>
    internal struct DeviceLayer
    {
        public nint AttnNormWeightDevice;
        public nint PostAttnNormWeightDevice;
        public DeviceGdn? Gdn;
        public DeviceFullAttn? FullAttn;
        public DeviceMoe Moe;
        /// <summary>
        /// Host-side MoE bundle retained for the on-the-fly raw-quant view of the routed
        /// experts. The CUDA forward needs the descriptor metadata even when the actual
        /// bytes live on device — this keeps the bookkeeping out of <see cref="DeviceMoe"/>.
        /// </summary>
        public MoeLayerWeights MoeHost;
    }

    /// <summary>Device-side GDN token-mixing weights.</summary>
    internal struct DeviceGdn
    {
        public nint QkvDevice;
        public QuantizationType QkvQt;
        public int QkvInputDim;
        public int QkvOutputDim;

        public nint GateDevice;
        public QuantizationType GateQt;
        public int GateInputDim;
        public int GateOutputDim;

        public nint AlphaDevice;
        public QuantizationType AlphaQt;
        public int AlphaInputDim;
        public int AlphaOutputDim;

        public nint BetaDevice;
        public QuantizationType BetaQt;
        public int BetaInputDim;
        public int BetaOutputDim;

        /// <summary>#2089: alpha and beta were F32 in the file but exactly BF16, and are stored BF16 on device (<see cref="AlphaQt"/>/<see cref="BetaQt"/> read BF16); GemmGdnGateBf16 runs them.</summary>
        public bool GatesNarrowedToBf16;

        public nint Conv1dWeightDevice;
        public nint Conv1dBiasDevice;
        public nint ADevice;
        public nint DtBiasDevice;
        public nint SsmNormDevice;

        public nint OutDevice;
        public QuantizationType OutQt;
        public int OutInputDim;
        public int OutOutputDim;
    }

    /// <summary>Device-side full-attention weights.</summary>
    internal struct DeviceFullAttn
    {
        public nint QDevice;
        public QuantizationType QQt;
        public int QInputDim;
        public int QOutputDim;

        public nint KDevice;
        public QuantizationType KQt;
        public int KInputDim;
        public int KOutputDim;

        public nint VDevice;
        public QuantizationType VQt;
        public int VInputDim;
        public int VOutputDim;

        public nint ODevice;
        public QuantizationType OQt;
        public int OInputDim;
        public int OOutputDim;

        public int NumKvHeads;
        public nint QNormDevice;
        public nint KNormDevice;
    }

    /// <summary>Device-side MoE weights — router + routed-expert raw views + shared experts.</summary>
    internal struct DeviceMoe
    {
        public nint GateRouterDevice;     // [numExperts, hiddenSize]; type = GateRouterQt
        public QuantizationType GateRouterQt;   // Q8_0 (#2239 default) or F32
        public int NumExperts;
        public int NumExpertsPerTok;
        public int IntermediateSize;
        public bool NormTopKProb;

        // Routed experts — single fused tensor per (gate/up/down) holding all experts.
        public nint GateExpsDevice;
        public QuantizationType GateExpsQt;
        public int GateExpsMDim;
        public int GateExpsKDim;

        public nint UpExpsDevice;
        public QuantizationType UpExpsQt;
        public int UpExpsMDim;
        public int UpExpsKDim;

        public nint DownExpsDevice;
        public QuantizationType DownExpsQt;
        public int DownExpsMDim;
        public int DownExpsKDim;

        // Shared experts — F32 device pointers.
        public nint[] SharedGateDevice;
        public nint[] SharedUpDevice;
        public nint[] SharedDownDevice;
        public int SharedIntermediateSize;
        public nint SharedExpertGateDevice; // Qwen1.5-MoE sigmoid gate; 0 when absent.
        // #2184 (qwen4exp): the shared expert's weights are the file's raw quantized blocks, read in place by the quantized GEMMs (no F32 widening,
        // CLAUDE.md rule 2); SharedGateDevice / SharedUpDevice / SharedDownDevice then hold the raw device copies.
        public bool SharedRaw;
        public QuantizationType SharedGateQt, SharedUpQt, SharedDownQt;
    }
}
