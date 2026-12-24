using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan.Kernels;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Vulkan;

/// <summary>
/// Per-sequence state of a <see cref="VulkanQwen4ExpTransformerModel"/>: the device-resident Gated-DeltaNet state of every GDN layer,
/// the host-side PLE hash window + dilated-conv history, and (when no engine <see cref="IKvCache"/> is supplied) the dense K/V cache of every QSA layer.
/// </summary>
public sealed class VulkanQwen4ExpSequenceState : IGdnState
{
    private readonly Func<VulkanNemotronHKvCache>? _kvFactory;
    private readonly Func<VulkanQwen4ExpIndexerState>? _indexerFactory;
    private VulkanNemotronHKvCache? _kv;
    private VulkanQwen4ExpIndexerState? _indexer;

    internal VulkanGdnStateCache Gdn { get; }
    internal Qwen4ExpPleState? Ple { get; }

    /// <summary>
    /// #2239: the sequence's device PLE conv history (ping-pong pair), allocated on the first device-PLE forward. When <see cref="PleOnDevice"/> is true the HOST
    /// <see cref="Ple"/> conv history is stale by design (only its hash window is live); the choice is made once per sequence, at its first forward.
    /// </summary>
    internal VulkanQwen4ExpPleSeqState? PleDev { get; set; }

    /// <summary>#2239: whether this sequence's PLE branch runs on the device (null = not decided yet; <see cref="Reset"/> clears it so the next sequence re-decides).</summary>
    internal bool? PleOnDevice { get; set; }

    /// <inheritdoc/>
    public int NumGdnLayers => Gdn.NumGdnLayers;

    /// <summary>The state's own dense QSA K/V rows, allocated on first use (an engine-supplied KV cache bypasses them entirely).</summary>
    internal VulkanNemotronHKvCache OwnKv => _kv ??= _kvFactory!();

    /// <summary>Test hook: positions the state's own K/V cache holds on the device right now (0 before first use).</summary>
    internal int OwnKvAllocatedForTests => _kv?.AllocatedLength ?? 0;

    /// <summary>The state's QSA indexer key cache (F16 pooled keys per QSA layer + a small raw-key ring), allocated on first use (#819).</summary>
    internal VulkanQwen4ExpIndexerState Indexer => _indexer ??= _indexerFactory!();

    /// <summary>The indexer state when a forward has already created it, else null (a checkpoint of a not-yet-started sequence has nothing to copy).</summary>
    internal VulkanQwen4ExpIndexerState? IndexerIfCreated => _indexer;

    /// <summary>Tokens consumed so far (the next position).</summary>
    public int Length { get; internal set; }

    /// <summary>
    /// #2239 V3b: verify row whose recorded GDN/conv snapshot still has to be copied into the live state (-1 = none). A lazy restore is recorded at the
    /// head of the next forward's first command buffer instead of a submission of its own; <see cref="Reset"/> discards it.
    /// </summary>
    internal int PendingRestoreRow { get; set; } = -1;

    /// <summary>
    /// #2291: rows of the last read-only verify still to replay into the live GDN / conv state (-1 = none). A verify leaves the live state untouched; its accepted
    /// rows are replayed at the head of the next forward's first command buffer (all of them unless a rollback lowered it), or by <c>FlushPendingRestore</c> before
    /// anything reads the state outside a forward.
    /// </summary>
    internal int PendingCommitRows { get; set; } = -1;

    internal VulkanQwen4ExpSequenceState(VulkanGdnStateCache gdn, Func<VulkanNemotronHKvCache> kvFactory, Qwen4ExpPleState? ple,
        Func<VulkanQwen4ExpIndexerState> indexerFactory)
    {
        Gdn = gdn; _kvFactory = kvFactory; Ple = ple; _indexerFactory = indexerFactory;
    }

    /// <inheritdoc/>
    public void Reset()
    {
        PendingRestoreRow = -1;
        PendingCommitRows = -1;
        Gdn.Reset();
        _kv?.Rollback(0);
        Ple?.Reset();
        if (PleDev is not null) PleDev.NeedsZero = true;
        PleOnDevice = null;
        Length = 0;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        Gdn.Dispose();
        _kv?.Dispose();
        _indexer?.Dispose();
        PleDev?.Dispose();
    }
}

/// <summary>
/// Vulkan forward pass for Qwen4-Exp / Qwen3.8-Flash-Next (<c>qwen4exp</c>): 48 blocks of <c>(GDN | QSA) + 512-expert softmax MoE</c> on a
/// 4-stream gated residual, an n-gram hash embedding injected before layer 1, and a head mixer in place of the final norm (#818).
/// </summary>
/// <remarks>
/// <para>
/// <b>Composition, not a fork.</b> The Gated-DeltaNet layer, full-GQA attention layer, routed+shared MoE layer and the quant-aware
/// matmul dispatcher are the already-validated blocks of <see cref="VulkanQwen3MoeHybridTransformerModel"/>, driven through its
/// <c>Q4*</c> surface; this class adds the gated-residual plumbing (<see cref="Qwen4ExpGatedResidualKernel"/>), the sigmoid GDN output
/// gate, the host n-gram branch and the sequence state. It mirrors the CPU oracle <c>Qwen4ExpTransformerModel</c> step for step.
/// </para>
/// <para>
/// <b>V1 scope.</b> (a) Attention is DENSE: exact while the context is within the indexer budget (<c>top_k + block - 1</c> tokens,
/// 2051 on the released model); beyond that the call fails loudly instead of silently diverging from sparse QSA (V2, #819).
/// (b) The n-gram branch runs on the host at its layer: the residual is downloaded once, the CPU branch (<see cref="Qwen4ExpPleBranch"/>,
/// the oracle's own code) gathers the 16 table rows from the mmap'd table and runs key/value projections, gate and the dilated conv, and
/// the residual is uploaded back. The 28.8 GB table is registered host-only and can never be imported or staged. (c) Sequence state is per-sequence
/// (<see cref="CreateSequenceState"/>, threaded through <see cref="ForwardBatch"/>) with the QSA K/V rows in the engine KV cache (#871). (d) MTP (#820): the draft head
/// (<see cref="AttachMtpHead(string)"/>) and per-row recurrent snapshots live on the model-owned state only (see <c>VulkanQwen4ExpTransformerModel.Mtp.cs</c>); the batch scheduler does not speculate.
/// </para>
/// </remarks>
public sealed unsafe partial class VulkanQwen4ExpTransformerModel : IModel, IContextLimitable, IInPlaceTurboQuantPreparable
{
    /// <summary>This model's own K/V format (#2299), or null to follow the process-wide <see cref="KvStorage"/> / <c>DOTLLM_VK_QWEN4EXP_KV</c> default. Set per instance by <see cref="ConfigureKvStorage"/>.</summary>
    private VulkanKvStorage? _kvStorageOverride;

    /// <summary>The TurboQuant bits the load plan was sized for (<c>BuildFromGguf(..., turboQuantBits)</c>), null when the plan was not TurboQuant.</summary>
    private int? _plannedTqBits;

    /// <summary>The TurboQuant bits the load plan was sized for, or null when it was sized for F32 / F16 / Q8_0 (test and diagnostics).</summary>
    internal int? PlannedTqBits => _plannedTqBits;

    /// <summary>Bytes per context token (K/V + indexer, every layer) the load plan reserved, in the format it was planned for; what residency, KV capacity and the default context were sized with.</summary>
    internal long PlannedKvBytesPerToken { get; private set; }

    /// <summary>The host owns its KV (one cache per sequence in the model's own format) and never uses the engine's paged pool (#2299).</summary>
    public bool NeverUsesPagedKv => true;

    /// <inheritdoc/>
    /// <remarks>
    /// The codec constants (centroids, rotation signs) are the Engine's, which this project cannot see, so the caller (<c>TurboQuantKv.PrepareHost</c>) builds them and
    /// calls <see cref="TryUseInPlaceTurboQuantKv"/> first; this answers whether that left the instance able to run <paramref name="kv"/> in place. No static is touched
    /// and no other format is chosen: a request that cannot run is refused, never served by the F16 cache.
    /// </remarks>
    public bool TryPrepareInPlaceTurboQuantKv(KvCacheConfig kv) => SupportsInPlaceTurboQuant(kv);

    /// <inheritdoc/>
    /// <remarks>True when this instance was configured for TurboQuant at the request's bit width (the twin set is built complete by <see cref="TryUseInPlaceTurboQuantKv"/>) and the request is eligible (#2299, flipped in F1).</remarks>
    public bool SupportsInPlaceTurboQuant(KvCacheConfig kv)
        => _edge0Pack is null && _kvStorageOverride == VulkanKvStorage.Tq && _tqConst is { } c && c.Layout.MseBits == kv.TurboQuantBits
           && (_tqSeed is null || _tqSeed == kv.TurboQuantSeed) && TurboQuantInPlaceSupport.Eligible(kv, Config);

    /// <inheritdoc/>
    public bool IsEdge0Host => _edge0Pack is not null;

    /// <summary>The rotation seed the codec constants were built from (<c>TurboQuantSeed</c> of the request), or null when the caller did not say; the capability compares it like the CUDA host's <c>Matches</c>.</summary>
    private ulong? _tqSeed;

    /// <inheritdoc/>
    /// <remarks>The head's cache takes the trunk's codec when attached, so it runs in place exactly when the trunk does.</remarks>
    public bool SupportsInPlaceTurboQuantMtp(KvCacheConfig kv) => SupportsInPlaceTurboQuant(kv);

    /// <summary>The codec constants of this instance's in-place TurboQuant K/V (#2299), or null when it is not configured for TurboQuant.</summary>
    private VulkanTqConstants? _tqConst;

    /// <summary>The TurboQuant layout this instance runs in place, or null.</summary>
    internal DotLLM.Core.Attention.TurboQuantLayout? TurboQuantLayout => _tqConst?.Layout;

    /// <summary>
    /// Switches THIS instance's K/V to TurboQuant read in place (#2299): every QSA layer's cache holds only the packed codes and one F16 norm per head
    /// vector, written by the encode kernel from the final K / V projections and read in code space by the <c>qsa_attention_kvtq</c> gather (the query is
    /// rotated into K code space after RoPE, the merged output out of V code space BEFORE the sigmoid gate). The MTP head, when attached, keeps its own cache
    /// in the same codec. No decoded history exists in any format and nothing falls back to another cache format. The codec constants come from the caller
    /// (<c>TurboQuantCodec</c>: <c>Centroids</c>, the K codec's and the V codec's <c>RotationSigns</c>, <c>InvSqrtD</c>); the Vulkan project does not depend on
    /// the Engine codec. Sets no process-wide static. Returns false, changing nothing observable, when the host cannot serve it (QSA disabled, head dim not
    /// a power of two at most 256, an odd KV head count, a missing SPIR-V blob). Call it before the first forward: it re-creates the default sequence state.
    /// <para>This is what makes <see cref="IModel.SupportsInPlaceTurboQuant"/> answer true (flipped in F1 of #2299).</para>
    /// </summary>
    /// <param name="mseBits">Bits per coordinate (1..8).</param>
    /// <param name="centroids">The <c>2^mseBits</c> centroids, already scaled by 1/sqrt(d).</param>
    /// <param name="signsK">K rotation signs (+-1, head-dim entries).</param>
    /// <param name="signsV">V rotation signs (a different seed).</param>
    /// <param name="invSqrtD">The codec's exact 1/sqrt(headDim).</param>
    /// <param name="normFormat">Norm storage, F16 (default) or BF16.</param>
    /// <param name="seed">The request's <c>TurboQuantSeed</c> the signs were derived from; kept so the capability can refuse a request with another seed.</param>
    /// <returns>Whether this instance now runs TurboQuant K/V in place.</returns>
    public bool TryUseInPlaceTurboQuantKv(int mseBits, ReadOnlySpan<float> centroids, ReadOnlySpan<float> signsK, ReadOnlySpan<float> signsV, float invSqrtD,
        DotLLM.Core.Attention.TqNormFormat? normFormat = null, ulong? seed = null)
    {
        if (_spvDir is null || !VulkanQwen4ExpQsa.Enabled) return false;
        int hd = Config.HeadDim, nkv = Config.NumKvHeads;
        if (hd <= 0 || (hd & (hd - 1)) != 0 || hd > TqRotateKernel.MaxHeadDim) return false;
        if (mseBits is < 1 or > 8) throw new ArgumentOutOfRangeException(nameof(mseBits));
        if (centroids.Length != 1 << mseBits) throw new ArgumentException("centroids must have 2^mseBits entries.", nameof(centroids));
        if (signsK.Length != hd || signsV.Length != hd) throw new ArgumentException("signs must have headDim entries.", nameof(signsK));
        var layout = new DotLLM.Core.Attention.TurboQuantLayout(hd, nkv, mseBits, normFormat ?? DotLLM.Core.Attention.TurboQuantLayout.DefaultNorm);
        if (layout.Norm == DotLLM.Core.Attention.TqNormFormat.F32Reference)
            throw new NotSupportedException("FP32 norms are a reference format (oracles, A/B measurement); a serving cache stores F16 or BF16 norms (CLAUDE.md precision rule 1).");
        if (layout.Norm is not (DotLLM.Core.Attention.TqNormFormat.F16 or DotLLM.Core.Attention.TqNormFormat.Bf16) || (nkv & 1) != 0) return false;
        var candidate = new VulkanTqConstants(layout, centroids.ToArray(), signsK.ToArray(), signsV.ToArray(), invSqrtD);
        // Idempotent like ConfigureKvStorage: the identical codec already in effect is a no-op, also once the format is locked.
        if (_kvStorageOverride == VulkanKvStorage.Tq && _tqConst is not null && _tqConst.SameCodec(candidate)) return true;
        if (KvFormatLocked)
            throw new InvalidOperationException("This qwen4exp model already runs a K/V format (a sequence state, a cache or a forward is live); configure TurboQuant right after the load, before the first state or forward.");
        if (_plannedTqBits is { } planned && planned != mseBits)
            throw new InvalidOperationException($"The load plan (residency, KV capacity, default context) was sized for TurboQuant {planned} bits per coordinate; configuring {mseBits} bits would invalidate it. Reload with BuildFromGguf(..., turboQuantBits: {mseBits}).");
        try
        {
            // The core's encode / rotation / dense twins first: if they cannot be built nothing observable has changed (the QSA twin is built atomically).
            _core.Q4EnsureTurboQuantKernels(layout);
            _qsa.EnableTurboQuant(_spvDir, layout);
        }
        catch (Exception e) when (e is FileNotFoundException or NotSupportedException or Interop.VulkanException)
        {
            return false;
        }
        _tqConst = candidate;
        _tqSeed = seed;
        _kvStorageOverride = VulkanKvStorage.Tq;
        RebuildDefaultStateForTest();
        return true;
    }

    /// <summary>TEST SEAM (#2299): the scratch-decode oracle for the trunk AND the MTP head cores (see <c>Q4TqOracleDecode</c>); null in production.</summary>
    internal Func<nint, VulkanNemotronHKvCache, int, int, (VulkanDevice.Buffer K, VulkanDevice.Buffer V)>? TqOracleDecode
    {
        get => _core.Q4TqOracleDecode;
        set { _core.Q4TqOracleDecode = value; if (_mtp is not null) _mtp.Core.Q4TqOracleDecode = value; }
    }

    /// <summary>TEST SEAM (#2299): drops the kernel descriptor caches of the trunk and head cores (after the oracle scratch was (re)allocated).</summary>
    /// <summary>GDN layers whose Q8_0 alpha / beta GEMVs read the shared qkv / gate Q8_1 row (#2239).</summary>
    internal long GdnAlphaBetaSharedQuantReads => _core.GdnAlphaBetaSharedQuantReads;
    internal void InvalidateCoreCaches() { _core.Q4InvalidateCaches(); _mtp?.Core.Q4InvalidateCaches(); }

    /// <summary>Bytes per token of the K/V + indexer caches in THIS instance's K/V format (what the overflow message and the attach estimate charge).</summary>
    public long InstanceKvBytesPerToken => Qwen4ExpResidencyPlan.ContextBytes(Config, 4096, KvElementBytes(InstanceKvStorage, _tqConst?.Layout)) / 4096;

    /// <summary>
    /// The K/V format a new sequence state of THIS model gets (#2299): its own <see cref="ConfigureKvStorage"/> choice, else the process-wide
    /// <see cref="KvStorage"/> default; F32 when the QSA indexer is off (only the QSA kernels read the narrow formats), as <see cref="EffectiveKvStorage"/>.
    /// </summary>
    public VulkanKvStorage InstanceKvStorage => VulkanQwen4ExpQsa.Enabled ? _kvStorageOverride ?? KvStorage : VulkanKvStorage.F32;

    /// <summary>
    /// Sets this model's K/V format (F32, F16 or Q8_0) without touching the process-wide <see cref="KvStorage"/> (#2299), so a process can hold
    /// two models in two formats and a request can choose its format instead of the environment. Re-creates the default sequence state in the
    /// new format. Idempotent: the format already in effect is a no-op, and changing it once any state or cache has been handed out or the default state holds K/V throws
    /// <see cref="InvalidOperationException"/> (it would discard live history). The environment variable keeps working for a
    /// model that is never configured. TurboQuant is not a format of this method: it arrives with its in-place cache (V1 of #2299) and is refused here.
    /// </summary>
    /// <param name="storage">F32, F16 or Q8_0.</param>
    /// <exception cref="NotSupportedException">TurboQuant, or a format whose shaders are not loaded.</exception>
    public void ConfigureKvStorage(VulkanKvStorage storage)
    {
        if (storage is not (VulkanKvStorage.F32 or VulkanKvStorage.F16 or VulkanKvStorage.Q8_0))
            throw new NotSupportedException($"The qwen4exp Vulkan host stores K/V as F32, F16 or Q8_0, not {storage}; TurboQuant KV on this host is #2299 (in progress).");
        ResolveKvStorage(storage);   // throws for a missing shader before anything is changed
        var effective = VulkanQwen4ExpQsa.Enabled ? storage : VulkanKvStorage.F32;
        if (effective == InstanceKvStorage)
        {
            _kvStorageOverride = storage;   // same format: pin it, change nothing else (idempotent, safe after use)
            return;
        }
        if (KvFormatLocked)
            throw new InvalidOperationException(
                $"This qwen4exp model already runs in {InstanceKvStorage} K/V (a sequence state, a cache or a forward is live); it cannot switch to {storage}. " +
                "Configure the format right after the load, before the first state or forward.");
        _kvStorageOverride = storage;
        _tqConst = null;
        _tqSeed = null;
        RebuildDefaultStateForTest();
    }

    /// <summary>Sequence states and caches handed to callers (their K/V was allocated in the current format).</summary>
    private int _handedOut;

    /// <summary>True once any state, cache or forward has used the current K/V format, so switching it would orphan live K/V.</summary>
    private bool KvFormatLocked => _handedOut > 0 || _defaultState.Length > 0 || _defaultState.OwnKvAllocatedForTests > 0;

    private T HandOut<T>(Func<T> make) { _handedOut++; return make(); }

    private readonly VulkanDevice _device;
    private readonly GgufFile _gguf;
    private readonly VulkanQwen3MoeHybridTransformerModel _core;
    private readonly Qwen4ExpConfig _q4;
    private readonly VulkanQwen4ExpGrWeights[] _attnGr, _ffnGr;
    private readonly VulkanQwen4ExpGrWeights _headGr;
    private readonly VulkanQwen3MoeMoeUpload.LayerBundle[] _moe;
    /// <summary>Expert tiering (#939): non-null when the routed experts live on the SSD and a per-layer slot pool caches them. Set once by the loader.</summary>
    private Tiering.VulkanExpertTier? _tier;

    /// <summary>The expert tier (null = every routed expert is resident). Counters and the summary line are the tiering evidence.</summary>
    internal Tiering.VulkanExpertTier? ExpertTier => _tier;

    /// <summary>True when the routed experts are tiered (decode-shaped single-row forwards; MTP, speculative verify and batched forwards are not available).</summary>
    public bool ExpertsTiered => _tier is not null;

    /// <summary>Tiering counters on one line (hit rate, SSD bytes, stall split); null when not tiered.</summary>
    public string? ExpertTierSummary => _tier?.Describe();
    /// <summary>Edge0 (G3, #1981): the strata pack and the FP8 n-gram file the skeleton was opened with; owned, disposed with the model. Null for a stock file.</summary>
    private DotLLM.Models.Edge0.Edge0Pack? _edge0Pack;
    private GgufFile? _edge0Ple;
    private readonly Qwen4ExpPleBranch? _ple;
    private readonly VulkanQwen4ExpPleGpu? _pleGpu;
    private readonly VulkanQwen4ExpPleDevice? _pleDev;
    private readonly int _pleLayer;
    private readonly List<nint> _owned;
    private readonly (nint Ptr, long Bytes)? _hostOnlyTable;
    private readonly Qwen4ExpGatedResidualKernel _gr;
    private readonly GroupRmsNormF32Kernel _groupRms;
    internal GroupRmsNormOopF32Kernel? _groupRmsOop;
    internal Qwen4ExpGrNormInjectKernel? _grNormInject;   // #2239 prefill-B: group norm + inject GEMV + gains in one dispatch (prefill rows)
    private readonly GdnPostScanGateF32Kernel _sigmoidGate;
    private readonly int _hidden, _streams, _lowRank, _vocab, _kvCapacity;
    private readonly float _eps;
    private VulkanQwen4ExpSequenceState _defaultState;
    private readonly long _weightBytes;
    private readonly VulkanQwen4ExpQsa _qsa;
    private readonly bool _hostEmbedding;
    private readonly nint _embPtr;
    private readonly QuantizationType _embQt;
    private readonly long _embRowBytes;
    private VulkanDevice.Buffer? _embStage, _embStageAbsorb;
    private readonly List<VulkanDevice.Buffer> _retiredStages = [];

    /// <summary>
    /// Token embedding for a batch: rows dequantised from the mmap'd table on the host (no device-resident F32 table, #819), written to a host-visible
    /// stage and copied into <c>HiddenState</c> inside the command buffer. One call per submission: the stage is rewritten by the next call.
    /// </summary>
    private void RecordEmbedding(nint cmd, ReadOnlySpan<int> tokenIds, bool absorbStage = false)
    {
        if (!_hostEmbedding) { _core.Q4RecordEmbedding(cmd, tokenIds); return; }
        int T = tokenIds.Length, H = _hidden;
        long bytes = (long)T * H * 4;
        // #2239 V3b: an MTP absorb recorded into the SAME submission as the forward it follows needs its own stage (the forward's copy may not have run yet).
        ref VulkanDevice.Buffer? stage = ref absorbStage ? ref _embStageAbsorb : ref _embStage;
        if (stage is null || stage.Size < bytes)
        {
            if (stage is not null) _retiredStages.Add(stage);   // a recorded-but-unsubmitted copy may still name it
            stage = _device.Allocate(Math.Max(bytes, 1L << 20));
        }
        float[] host = System.Buffers.ArrayPool<float>.Shared.Rent(T * H);
        try
        {
            for (int t = 0; t < T; t++)
            {
                int id = tokenIds[t];
                if ((uint)id >= (uint)_vocab) throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token id {id} is out of range");
                Dequantize.ToFloat32(_embPtr + (nint)(id * _embRowBytes), H, _embQt, host.AsSpan(t * H, H));
            }
            _device.Upload(host.AsSpan(0, T * H), stage);
        }
        finally { System.Buffers.ArrayPool<float>.Shared.Return(host); }
        VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, stage, _core.Q4State.HiddenState, 0, 0, (ulong)bytes);
    }

    // Own scratch (the block input / output and every MoE / GDN / attention scratch buffer is the core's).
    private VulkanDevice.Buffer _res = null!, _xn = null!, _low = null!, _mix = null!, _gains = null!;
    private VulkanDevice.Buffer _headRes = null!;
    private int _scratchCapacity;
    private bool _disposed;

    /// <inheritdoc/>
    public ModelConfig Config { get; private set; }

    /// <summary>
    /// The window the model was loaded with: the K/V + indexer capacity, at most the checkpoint's own. <see cref="Config"/>'s
    /// <c>MaxSequenceLength</c> starts here, so the server clamps <c>max_tokens</c> to it (finish_reason <c>length</c>), rejects longer prompts with
    /// <c>context_length_exceeded</c> and reports it as <c>n_ctx</c>, instead of advertising the checkpoint's window and failing mid-generation.
    /// </summary>
    public int NativeMaxSequenceLength { get; private set; }

    /// <inheritdoc/>
    public void LimitContextLength(int maxSequenceLength)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSequenceLength);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(maxSequenceLength, NativeMaxSequenceLength);
        Config = Config with { MaxSequenceLength = maxSequenceLength };
    }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _core.ComputeMemoryBytes + _weightBytes;

    /// <inheritdoc/>
    public bool RequiresPerSequenceState => true;

    /// <summary>
    /// Maximum number of tokens for which QSA attention equals dense attention: <c>indexer.top_k + block - 1</c>. Beyond it the QSA layers
    /// run the indexer (block scoring, exact top-k, gather attention; #819) - the result is still exact QSA, just no longer dense.
    /// </summary>
    public int DenseContextLimit => _qsa.DenseLimit;

    /// <summary>
    /// Positions the K/V and indexer caches are sized for (the longest context this model instance serves). Default
    /// <c>min(context_length, 8192)</c> (32768 with F16 K/V), further reduced to fit the device; <see cref="RequestedContextTokens"/> (serve
    /// <c>--ctx-size</c>) and <c>DOTLLM_VK_QWEN4EXP_CONTEXT</c> override the default. <see cref="Config"/> advertises this window.
    /// </summary>
    public int ContextCapacity => _kvCapacity;

    /// <summary>Test hook: the QSA path (kernels + indexer scratch).</summary>
    internal VulkanQwen4ExpQsa Qsa => _qsa;

    /// <summary>Test/diagnostic hook: receives <c>(name, data, rows, cols)</c> after each block (residual) (null = off, zero cost).</summary>
    internal Action<string, float[], int, int>? Trace { get; set; }

    /// <summary>Test-only (#2290): the layer whose sub-layer taps the next forward captures (-1 = none); read them with <see cref="TakeTaps"/>.</summary>
    internal int TapLayer { get => _core.Q4TapLayer; set => _core.Q4TapLayer = value; }

    /// <summary>The slots captured at <see cref="TapLayer"/> by the forward that just returned; clears them.</summary>
    internal List<(string Name, int Rows, int Width, float[] Data)> TakeTaps() => _core.Q4TakeTaps();

    /// <summary>Device storage type of every layer's routed gate / down / up bank (F32 = widened because no resident kernel exists for the source quant).</summary>
    internal IReadOnlyList<(Core.Configuration.QuantizationType Gate, Core.Configuration.QuantizationType Down, Core.Configuration.QuantizationType Up)> ExpertBankDeviceTypes
        => _moe.Select(m => (m.W1QuantType, m.W2QuantType, m.W3QuantType)).ToArray();

    /// <summary>Test hook (#849): how many times each routed-MoE fast path was recorded (see <c>MoePath</c>).</summary>
    internal void RouterShadowReset() => _core.RouterShadowReset();
    internal (float[] Input, float[] Logits, int Slots, int Rows, int Experts, int Hidden) RouterCaptureTake() => _core.RouterCaptureTake();
    internal (float[] Main, float[] Shadow, int Slots, int Rows, int Experts) RouterShadowTake() => _core.RouterShadowTake();
    internal long MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath p) => _core.MoePathCounts[(int)p];

    /// <summary>#2465: dense prefill projections recorded on the dp4a MMQ (proof hook; see <see cref="VulkanQwen3MoeHybridTransformerModel.DenseMmqPrefillEnabled"/>).</summary>
    internal long DenseMmqPrefillDispatches => _core.DenseMmqPrefillDispatches;

    /// <summary>#2465: dense prefill projections that fell to the tiled F32 GEMM (no coopmat GEMM, no usable MMQ).</summary>
    internal long DenseScalarPrefillDispatches => _core.DenseScalarPrefillDispatches;

    /// <summary>#2465: of <see cref="DenseScalarPrefillDispatches"/>, those declined only because the Q8_1 rows scratch was too small.</summary>
    internal long DenseMmqPrefillScratchDeclines => _core.DenseMmqPrefillScratchDeclines;

    /// <summary>Diagnostic (#2239): top-k ids captured per MoE layer while <c>VulkanQwen3MoeHybridTransformerModel.Q4RouteDebug</c> = 1.</summary>
    internal int[] TakeRouteCapture() => _core.Q4TakeRouteCapture(_moe.Length);
    /// <summary>Diagnostic (#2239 P8): every row's top-k ids per MoE layer captured while <c>Q4RouteDebug</c> = 3.</summary>
    internal int[] TakeRouteFull() => _core.Q4TakeRouteFull();

    /// <summary>Test hook (#876): how many times each 2..8-row fast path was recorded.</summary>
    internal long SmallRowPathCount(VulkanQwen3MoeHybridTransformerModel.SmallRowPath p) => _core.SmallRowPathCounts[(int)p];

    /// <summary>Diagnostic (#2239 S0): per-layer MoE arm census, filled while <c>DOTLLM_VK_Q4E_CENSUS=1</c> (empty otherwise).</summary>
    internal List<(int Layer, int Rows, string Class, string Paths)> CensusLog => _core.Q4CensusLog;
    internal static bool CensusEnabled { get => VulkanQwen3MoeHybridTransformerModel.Q4CensusEnabled; set => VulkanQwen3MoeHybridTransformerModel.Q4CensusEnabled = value; }
    internal long Q4MoeFusedLayersTotal => _core.Q4MoeFusedLayers;
    internal long Q4CombineFusedLayersTotal => _core.Q4CombineFusedLayers;

    /// <summary>Test hook: per-row split-KV attention dispatches (the 2..8-row verify forwards' dense full-attention layers).</summary>
    internal long SplitKvRowsDispatches => _core.Q4SplitKvRowsDispatches;

    /// <summary>Address of the n-gram table inside the GGUF mapping (0 when absent) - tests assert nothing was uploaded from this range.</summary>
    internal (nint Pointer, long Bytes) HostOnlyTableRange => _hostOnlyTable ?? (0, 0);

    /// <summary>Bytes of the n-gram table the model deliberately keeps off the device (0 when the checkpoint has none).</summary>
    public long HostOnlyTableBytes => _hostOnlyTable?.Bytes ?? 0;

    private VulkanQwen4ExpTransformerModel(
        VulkanDevice device, GgufFile gguf, ModelConfig config, VulkanQwen3MoeHybridTransformerModel core,
        VulkanQwen4ExpGrWeights[] attnGr, VulkanQwen4ExpGrWeights[] ffnGr, VulkanQwen4ExpGrWeights headGr,
        VulkanQwen3MoeMoeUpload.LayerBundle[] moe, Qwen4ExpPleBranch? ple, int pleLayer, List<nint> owned,
        (nint, long)? hostOnlyTable, Qwen4ExpGatedResidualKernel gr, GroupRmsNormF32Kernel groupRms,
        GdnPostScanGateF32Kernel sigmoidGate, int kvCapacity, long weightBytes, VulkanQwen4ExpQsa qsa, bool hostEmbedding,
        VulkanQwen4ExpPleGpu? pleGpu = null, VulkanQwen4ExpPleDevice? pleDev = null, VulkanKvStorage? kvStorage = null)
    {
        _kvStorageOverride = kvStorage;   // before the default state below: the load plan was made for this format (#2299)
        _pleGpu = pleGpu;
        _pleDev = pleDev;
        _plannedRows = Qwen4ExpResidencyPlan.PlannedRows(kvCapacity);   // what the loader allocated first; SetPlannedRows may widen it
        _qsa = qsa;
        _hostEmbedding = hostEmbedding;
        var ed = gguf.TensorsByName[Qwen4ExpTensors.TokenEmbd];
        _embPtr = gguf.TensorDataPointer(ed);
        _embQt = ed.QuantizationType;
        _embRowBytes = Dequantize.RowByteSize(ed.Shape[0], ed.QuantizationType);
        NativeMaxSequenceLength = Math.Min(config.MaxSequenceLength, kvCapacity);
        Config = config with { MaxSequenceLength = NativeMaxSequenceLength };
        _device = device; _gguf = gguf; _core = core; _q4 = config.Qwen4Exp!;
        _attnGr = attnGr; _ffnGr = ffnGr; _headGr = headGr; _moe = moe; _ple = ple; _pleLayer = pleLayer;
        _owned = owned; _hostOnlyTable = hostOnlyTable; _gr = gr; _groupRms = groupRms; _sigmoidGate = sigmoidGate;
        _hidden = config.HiddenSize; _streams = _q4.HyperConnectionCount; _lowRank = _q4.HyperConnectionLowRank;
        _vocab = config.VocabSize; _eps = config.NormEpsilon; _kvCapacity = kvCapacity; _weightBytes = weightBytes;
        EnsureScratch(1);
        _core.Q4AttentionHook = _qsa;
        _defaultState = NewState();
    }

    // ───────────────────────────── state ─────────────────────────────

    /// <summary>
    /// Counters of the n-gram table prefetch / row-cache service (#822); <c>null</c> when the model has no n-gram branch or the service is off
    /// (<c>DOTLLM_PLE_PREFETCH=off</c> without a cache).
    /// </summary>
    public PleTableStats? PleTableStats => _ple?.Prefetcher is { } pf ? pf.Stats : null;

    /// <summary>Allocates a fresh sequence state (KV capacity <see cref="DenseContextLimit"/>).</summary>
    public VulkanQwen4ExpSequenceState CreateState()
    {
        _handedOut++;
        return NewState();
    }

    private VulkanQwen4ExpSequenceState NewState()
    {
        // The formats are read now, so one state is internally consistent even if the switches change later.
        var storage = ResolveKvStorage();
        bool lazy = LazyKv;
        var tqc = storage == VulkanKvStorage.Tq ? _tqConst : null;
        // A load planned for TurboQuant reserved codes + norms, so a state that is not (yet) in the TurboQuant format must not allocate F16 rows behind that plan
        // (the default state is built in the constructor, before TryUseInPlaceTurboQuantKv; with DOTLLM_VK_QWEN4EXP_KV_LAZY=0 the rows would be allocated whole).
        Func<VulkanNemotronHKvCache> kvFactory = tqc is not null
            ? () => _core.Q4CreateKvCache(_kvCapacity, tqc, lazy, _kvCapacity)
            : () => _plannedTqBits is not null
                ? throw new InvalidOperationException($"This qwen4exp model was loaded with a plan for TurboQuant {_plannedTqBits} bits per coordinate; configure TurboQuant (TryUseInPlaceTurboQuantKv) before the first state or forward instead of allocating {storage} K/V that the plan did not reserve.")
                : _core.Q4CreateKvCache(_kvCapacity, storage, lazy, _kvCapacity);
        var state = new VulkanQwen4ExpSequenceState(_core.Q4CreateGdnState(), kvFactory, _ple?.CreateState(),
            () => new VulkanQwen4ExpIndexerState(_device, _qsa.Ordinal.Count(o => o >= 0), _kvCapacity, _q4.IndexerKeyLength, _q4.IndexerBlockSize, lazy));
        if (_pleDev is not null) state.PleDev = _pleDev.CreateSeqState();   // #2239: a ping-pong pair of conv history (2 x 288 KiB at F32 on Qwen4-35B-A3B), allocated with the state so no forward pays for it
        return state;
    }

    /// <summary>
    /// The backstop for a call that would pass the served window. The server clamps <c>max_tokens</c> to <see cref="Config"/>'s window, so this only
    /// fires for a caller that bypasses it; being a <see cref="DeviceMemoryAdmissionException"/> it is reported as a 400 <c>context_length_exceeded</c>
    /// (or an in-stream error event), never an unhandled 500.
    /// </summary>
    internal DeviceMemoryAdmissionException ContextOverflow(int reach)
        => new($"qwen4exp on Vulkan serves a {Config.MaxSequenceLength}-token context window (K/V and indexer caches sized for {_kvCapacity}); " +
               $"this call would reach {reach}. Shorten the prompt or max_tokens, or restart with a larger --ctx-size (DOTLLM_VK_QWEN4EXP_CONTEXT) if the device has the memory " +
               $"(K/V + indexer cost {InstanceKvBytesPerToken / 1024.0:F1} KiB per token in the current {InstanceKvStorage} K/V format).");

    private VulkanKvStorage ResolveKvStorage() => ResolveKvStorage(InstanceKvStorage);

    private VulkanKvStorage ResolveKvStorage(VulkanKvStorage s)
    {
        if (s == VulkanKvStorage.F16 && !_qsa.F16Supported)
            throw new NotSupportedException("DOTLLM_VK_QWEN4EXP_KV=f16 needs qsa_attention_f16kv.spv / convert_f32_to_f16_range.spv next to the other SPIR-V blobs.");
        if (s == VulkanKvStorage.Tq && (_tqConst is null || !_qsa.TurboQuantSupported))
            throw new NotSupportedException("TurboQuant K/V on the qwen4exp Vulkan host needs TryUseInPlaceTurboQuantKv (codec constants and qsa_attention_kvtq.spv).");
        if (s == VulkanKvStorage.Q8_0 && !_qsa.Q8Supported)
            throw new NotSupportedException("DOTLLM_VK_QWEN4EXP_KV=q8_0 needs qsa_attention_q8kv.spv / convert_f32_to_q8_0_kv_range.spv next to the other SPIR-V blobs.");
        return s;
    }

    /// <summary>
    /// Allocates an engine KV cache for the QSA layers (capacity clamped to <see cref="ContextCapacity"/>), in the format of <see cref="KvStorage"/>;
    /// grows on demand unless <see cref="LazyKv"/> is off.
    /// </summary>
    public VulkanNemotronHKvCache CreateKvCache(int maxSeqLen) => HandOut(() =>
    {
        var storage = ResolveKvStorage();
        int len = Math.Min(maxSeqLen, _kvCapacity);
        // Growth limit = the served window (what the indexer state is sized for too): a retained prefix whose next turn outgrew the cache, or a
        // recurrent-prefix refill of a long prompt, grows it (admitted against free memory) instead of failing with context_length_exceeded.
        return storage == VulkanKvStorage.Tq ? _core.Q4CreateKvCache(len, _tqConst!, LazyKv, _kvCapacity) : _core.Q4CreateKvCache(len, storage, LazyKv, _kvCapacity);
    });

    /// <summary>
    /// Grows the lazily allocated K/V cache and indexer state of a sequence to hold <paramref name="positions"/> positions (before any recording), and
    /// drops every descriptor cache that could name the freed buffers. True when anything was re-created. A multi-row forward grows both with
    /// a quantum of headroom (<paramref name="rows"/> &gt; 1), so the decode token after a prefill that ends on the allocation edge does not
    /// re-create them (issue #1770).
    /// </summary>
    private bool EnsureContext(VulkanNemotronHKvCache kv, VulkanQwen4ExpSequenceState state, int positions, int rows)
    {
        bool grew;
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        int headroom = VulkanNemotronHKvCache.ForwardGrowthHeadroom(rows);
        try { grew = kv.EnsureCapacity(positions, headroom) | state.Indexer.EnsureCapacity(positions, state.Length, headroom); }
        catch (Interop.VulkanException e) when (e.ErrorCode is -2 or -1)   // out of device / host memory
        {
            throw new InvalidOperationException(
                $"Out of device memory growing the K/V + indexer caches to {positions} positions ({e.Message}). Use DOTLLM_VK_QWEN4EXP_KV=q8_0 or a shorter context.", e);
        }
        if (grew)
        {
            _core.Q4InvalidateCaches(); _qsa.InvalidateDescriptorCaches(); CacheGrowths++;
            CacheGrowthSeconds += System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalSeconds;
        }
        return grew;
    }

    /// <summary>
    /// Test / probe hook (#2239 P1): re-creates the default sequence state in the CURRENT <see cref="KvStorage"/>, so one loaded model can score or time
    /// several K/V formats in the same process (the format is otherwise fixed when the state is created at load).
    /// </summary>
    internal void RebuildDefaultStateForTest()
    {
        _core.Q4Submit.DrainPipelined();
        var old = _defaultState;
        _defaultState = NewState();
        old.Dispose();
        _core.Q4InvalidateCaches(); _qsa.InvalidateDescriptorCaches();
    }

    /// <summary>Test hook: the K/V format of the default sequence state's cache (creates the cache if needed).</summary>
    internal VulkanKvStorage DefaultStateKvStorage => _defaultState.OwnKv.Storage;

    /// <summary>Test hook: how many forwards re-created a K/V or indexer buffer.</summary>
    internal long CacheGrowths { get; private set; }

    /// <summary>Test hook: wall seconds spent re-creating and copying K/V + indexer buffers (the stall of a growth step).</summary>
    internal double CacheGrowthSeconds { get; private set; }

    /// <inheritdoc/>
    public bool SupportsThreadedSequenceState => true;

    /// <inheritdoc/>
    public IRecurrentSequenceState? CreateSequenceState() => CreateState();

    private int _allRowLogitsLimit = 1;

    /// <inheritdoc/>
    public int MaxAllRowLogitsLength => _allRowLogitsLimit;

    /// <inheritdoc/>
    public bool TrySetAllRowLogitsLimit(int maxSeqLen)
    {
        if (maxSeqLen > _allRowLogitsLimit) _allRowLogitsLimit = Math.Min(maxSeqLen, _kvCapacity + 1);
        return _allRowLogitsLimit >= maxSeqLen;
    }

    /// <inheritdoc/>
    public void ResetSequenceState() { _core.Q4Submit.DrainPipelined(); _defaultState.Reset(); }   // drain first: an aborted pipelined forward may still be writing the state (#2239 V4)

    /// <summary>Test hook (#2239 prefill-B): fill every forward scratch buffer (residual, group-norm output, low-rank, mix, gains, head residual) with NaN, so a
    /// stage that is skipped cannot pass on the previous forward's leftovers.</summary>
    internal void PoisonScratchForTest()
    {
        foreach (var b in new[] { _res, _xn, _low, _mix, _gains, _headRes })
        {
            if (b is null) continue;
            var nan = new float[b.Size / 4];
            Array.Fill(nan, float.NaN);
            _device.Upload(nan, b);
        }
    }

    private VulkanDevice.Buffer? _placementPadForTest;

    /// <summary>
    /// Diagnostic (#2239 P2 two-state investigation): frees and re-allocates the gated-residual scratch at the same capacity, after first allocating
    /// (and keeping) a <paramref name="padBytes"/> pad so the new buffers land elsewhere. Returns the new buffers' memory type and size. Not for production use.
    /// </summary>
    internal string ReallocateGrScratchForTest(long padBytes)
    {
        int cap = _scratchCapacity;
        _placementPadForTest?.Dispose();
        _placementPadForTest = padBytes > 0 ? _device.AllocateDeviceLocal(padBytes) : null;
        _scratchCapacity = 0;
        EnsureScratch(cap);
        _groupRmsOop?.InvalidateDescriptorCache(); _grNormInject?.InvalidateDescriptorCache();
        string D(string n, VulkanDevice.Buffer b) => $"{n} type {b.TypeIndex} size {b.Size} handle 0x{b.Handle:X}";
        string W(string n, VulkanDevice.Buffer b) => $"{n} type {b.TypeIndex} import {b.IsHostImported} sub {b.IsSubAllocated} off 0x{b.MemoryOffset:X} mem 0x{b.Memory:X}";
        return $"pad {padBytes} | {D("xn", _xn)} | {D("low", _low)} | {D("mix", _mix)} | {D("gains", _gains)} | {D("res", _res)} || "
               + $"{W("ffnGr0.down", _ffnGr[0].Down)} | {W("ffnGr0.up", _ffnGr[0].Up)} | {W("ffnGr0.inject", _ffnGr[0].Inject!)} | {W("attnGr5.down", _attnGr[5].Down)}";
    }

    private void EnsureScratch(int seqLen)
    {
        if (seqLen <= _scratchCapacity) return;
        _res?.Dispose(); _xn?.Dispose(); _low?.Dispose(); _mix?.Dispose(); _gains?.Dispose(); _headRes?.Dispose();
        _core.Q4InvalidateCaches();   // freed handles can be recycled into the new buffers: no cached descriptor may name an old one
        long row = (long)_streams * _hidden;
        _res = _device.AllocateDeviceLocal(seqLen * row * 4);
        _xn = _device.AllocateDeviceLocal(seqLen * row * 4);
        _low = _device.AllocateDeviceLocal((long)seqLen * _lowRank * 4);
        _mix = _device.AllocateDeviceLocal(seqLen * row * 4);
        _gains = _device.AllocateDeviceLocal((long)seqLen * _streams * 4);
        _headRes = _device.AllocateDeviceLocal(row * 4);
        _scratchCapacity = seqLen;
        _gr?.InvalidateDescriptorCache(); _groupRms?.InvalidateDescriptorCache(); _sigmoidGate?.InvalidateDescriptorCache();
    }

    /// <summary>
    /// Diagnostic (#876): split-submit per-stage wall timing. When on, every stage of the forward (and the core's GDN / attention / MoE
    /// sub-stages, at any row count) is followed by a submit + wait and its host-observed ms accumulated; read with <see cref="TakeStageTimes"/>.
    /// Off by default; <c>DOTLLM_VULKAN_MOE_STAGE_PROFILE=1</c> turns it on at startup. Each stage carries ~50 us of sync cost.
    /// </summary>
    public static bool StageProfile
    {
        get => VulkanQwen3MoeHybridTransformerModel.StageProfileEnabled;
        set => VulkanQwen3MoeHybridTransformerModel.StageProfileEnabled = value;
    }

    /// <summary>Diagnostic (#876): the 2..8-row multi-column GEMVs (Q8_0 MMVQ, F32). On by default; <c>DOTLLM_VK_SMALLROW_GEMV=0</c> disables them at startup.</summary>
    public static bool SmallRowGemv
    {
        get => VulkanQwen3MoeHybridTransformerModel.SmallRowGemvEnabled;
        set => VulkanQwen3MoeHybridTransformerModel.SmallRowGemvEnabled = value;
    }

    /// <summary>Diagnostic (#885): with <see cref="StageProfile"/> on, charge stage deltas from GPU timestamps inside the one command buffer instead of submit+wait per stage.</summary>
    public static bool StageTimestamps
    {
        get => VulkanQwen3MoeHybridTransformerModel.StageTimestamps;
        set => VulkanQwen3MoeHybridTransformerModel.StageTimestamps = value;
    }

    /// <summary>Returns and clears the accumulated per-stage times (ms) recorded while <see cref="StageProfile"/> was on.</summary>
    public IReadOnlyDictionary<string, double> TakeStageTimes() => _core.TakeStageTimes();

    // ───────────────────────────── forward ─────────────────────────────

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => ForwardCore(tokenIds, positions, deviceId, _defaultState, null, lastTokenLogitsOnly: false);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        => ForwardCore(tokenIds, positions, deviceId, _defaultState, kvCache, lastTokenLogitsOnly: false);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, bool lastTokenLogitsOnly)
        => ForwardCore(tokenIds, positions, deviceId, _defaultState, kvCache, lastTokenLogitsOnly);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardCore(tokenIds, positions, deviceId, _defaultState, kvCache, lastTokenLogitsOnly: false, adapter: AdapterOnSingleRowOnlyMutant && tokenIds.Length > 1 ? null : adapter);

    /// <summary>
    /// Applies a runtime LoRA adapter (#2161, #2252), never merged, at the same sites with the same names as the CPU model: the QSA <c>q_proj</c> (fused q-and-gate), <c>k_proj</c>,
    /// <c>v_proj</c>, <c>o_proj</c>, the Gated-DeltaNet projections, the routed experts, the shared expert, the router <c>mlp.gate</c>, the shared-expert gate <c>mlp.shared_expert_gate</c>, the
    /// per-layer gated-residual mixers (<c>attn_hyper_connection</c> / <c>mlp_hyper_connection</c>: down, up, block inject) and the model-level head mixer, through the Qwen3.5 MoE hybrid's
    /// delta kernels (F16 factors, fused two-dispatch delta, indexed per-expert kernel; any rank). The sparse QSA attention core sits between the adapted projections and needs no hook of
    /// its own. The MTP head, the n-gram branch, the QSA indexer, the embeddings and the LM head are not adaptable, nor are the MoE sites of an Edge0 latent-MoE layer or tiered
    /// experts: an adapter targeting any of them is refused by name (<see cref="LoraNotSupportedException"/>) before any device work.
    /// </summary>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    /// <remarks>
    /// #2290: the multi-row <c>Forward(..., adapter)</c> applies the adapter to every returned logit row, and a rejected round restores the checkpoint (GDN state + conv window, n-gram
    /// state, sequence length; the indexer is position-addressed) and replays the accepted prefix through the same adapter-carrying forward. Covered by
    /// <c>VulkanQwen4ExpSpeculationTests</c> (greedy identity under an adapter that changes the output, one mutant per restored component, an adapter-only-on-single-row mutant).
    /// </remarks>
    public bool SupportsSpeculativeVerifyWithAdapter => true;

    /// <inheritdoc/>
    /// <remarks>
    /// #2291: <c>Forward(..., adapter, mtpState)</c> records the adapter-applied trunk and the head absorbs its residual rows (the adapter scope ends after the head mixer, so the absorb and the
    /// draft steps are the base head); the engine verifies with the same row-snapshot / device-argmax / device-Gumbel forwards as without an adapter (#2291 fast: they take the adapter), so a rejection restores a row. Covered by
    /// <c>VulkanQwen4ExpMtpAdapterTests</c> (greedy identity, a drop-the-adapter mutant that must diverge, zero-scale).
    /// </remarks>
    public bool SupportsMtpWithAdapter => true;

    private ILoraAdapter? _loraAdmitted;

    /// <summary>
    /// The site names this host's LoRA admission can accept (#2215, #2252; routed experts as <c>mlp.experts.0.*</c> samples of the <c>mlp.experts.{j}.*</c> pattern): the CPU model's contract
    /// (<c>Qwen4ExpLoraContext</c>) plus the shared expert, router, shared-expert gate and gated-residual mixers. Each is staged by the uploader under <see cref="LoraSiteContract"/>.
    /// </summary>
    internal static readonly string[] VulkanLoraSiteNames =
    [
        "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj",
        "mlp.experts.0.gate_proj", "mlp.experts.0.up_proj", "mlp.experts.0.down_proj",
        "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj", "mlp.gate", "mlp.shared_expert_gate",
        "attn_hyper_connection.input_mix_weight_down", "attn_hyper_connection.input_mix_weight_up", "attn_hyper_connection.block_inject_weight",
        "mlp_hyper_connection.input_mix_weight_down", "mlp_hyper_connection.input_mix_weight_up", "mlp_hyper_connection.block_inject_weight",
        "hyper_connection_mixer.input_mix_weight_down", "hyper_connection_mixer.input_mix_weight_up",
    ];

    /// <summary>True when <paramref name="proj"/> is a site name this host's admission can accept (shape and layer fit are admission's own checks).</summary>
    internal static bool IsVulkanLoraSiteName(string proj)
        => Array.IndexOf(VulkanLoraSiteNames, proj) >= 0 || proj.StartsWith("mlp.experts.", StringComparison.Ordinal);

    /// <summary>This host's uploader contract (#2215): routed experts packed per (layer, projection), every other admitted site staged (the driven Qwen3.5 core applies them).</summary>
    internal static readonly VulkanLoraAdapter.SiteContract LoraSiteContract = new(nameof(VulkanQwen4ExpTransformerModel), PackExperts: true, ModelSiteDora: true);

    /// <summary>Test seam (mutants, proof counters): the shared Qwen3.5 MoE hybrid core's LoRA hooks drive this model's layers.</summary>
    internal VulkanQwen3MoeHybridTransformerModel.LoraMutantVk LoraMut { get => _core.LoraMut; set => _core.LoraMut = value; }

    /// <summary>Test seam: the factor storage format for the next adapter upload (null = <c>DOTLLM_VK_LORA_FACTORS</c>, F16 by default).</summary>
    internal VulkanLoraAdapter.FactorFormat? LoraFactorFormat { get => _core.FactorFormatOverride; set => _core.FactorFormatOverride = value; }

    /// <summary>Test seam: store the stage-1 scratch as BF16 (null = <c>DOTLLM_LORA_TMP</c>).</summary>
    internal bool? LoraTmpBf16 { get => _core.LoraTmpBf16Override; set => _core.LoraTmpBf16Override = value; }

    /// <summary>Test seam: the model-site mutant of the shared host's embedding / LM-head helper (#2333).</summary>
    internal ModelSiteLoraMutant ModelSiteMutant { get => _core.ModelSite.Mutant; set => _core.ModelSite.Mutant = value; }

    /// <summary>Embedding / head delta chains recorded (proof hook, #2333).</summary>
    internal long ModelSiteMidRecordingResets => _core.ModelSite.MidRecordingResets;

    internal (long Embedding, long Head) ModelSiteApplied => (_core.ModelSite.AppliedEmbedding, _core.ModelSite.AppliedHead);

    /// <summary>Proof counters: token-level delta dispatches, expert delta dispatches, decode forwards that took the adapter-aware route instead of the fused single-token MoE chain.</summary>
    internal long LoraSiteDispatches => _core.LoraSiteDispatches;
    internal long LoraExpertDispatches => _core.LoraExpertDispatches;
    internal long LoraSingleTokenMoeBypasses => _core.LoraSingleTokenMoeBypasses;

    /// <inheritdoc/>
    /// <remarks>Whole-adapter admission before any device work: site names, layer kinds and shapes (the CPU model's checks) and the device's rank, descriptor and expert-layout limits.</remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(VulkanQwen4ExpTransformerModel), Config.VocabSize, Config.HiddenSize, VulkanModelSiteSupport.BothDora);   // #2333: a DoRA magnitude on a model site is refused by site name
        if (ReferenceEquals(adapter, _loraAdmitted)) return;
        Qwen4ExpLoraContext.RequireAcceptable(adapter, Config, nameof(VulkanQwen4ExpTransformerModel), _edge0Pack?.Latent ?? 0, VulkanModelSiteSupport.BothDora);
        // #2215: every admitted name must be one this host declares (VulkanLoraSiteNames, staged under LoraSiteContract), so a site the CPU contract grows without a Vulkan hook is
        // refused here instead of being uploaded and never read.
        if (adapter.EnumerateWeights() is { } entries)
            foreach (var (layer, proj, _, _) in entries)
                if (!LoraModelSites.IsModelSiteEntry(layer) && !IsVulkanLoraSiteName(proj))
                    throw new LoraNotSupportedException(
                        $"LoRA adapter '{adapter.Name}' layer {layer} projection '{proj}': admitted by the qwen4exp site contract but not a Vulkan qwen4exp LoRA site; the adapter is refused rather than half applied.");
        _core.Q4RequireLoraDeviceFit(adapter, "qwen4exp", _moe);
        _loraAdmitted = adapter;
    }

    /// <summary>
    /// Per-sequence loop over the forward: each request's <see cref="SequenceForwardRequest.GdnState"/> (a
    /// <see cref="VulkanQwen4ExpSequenceState"/>) is threaded through, with the QSA K/V rows in the request's KV cache. Returns the LAST
    /// row's logits (<c>[1, vocab]</c>) per request. Interleaved sequences equal separate runs (state is per sequence).
    /// </summary>
    public IReadOnlyList<ITensor> ForwardBatch(IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0) return Array.Empty<ITensor>();
        for (int i = 0; i < requests.Count; i++)
        {
            if (requests[i].GdnState is null && requests.Count >= 2)
                throw new ArgumentException(
                    $"Multi-seq ForwardBatch requires each SequenceForwardRequest to carry its own GdnState (request {i} has none): " +
                    "the model-owned default state would be shared across sequences. Allocate one with CreateSequenceState().", nameof(requests));
            if (requests[i].GdnState is not null and not VulkanQwen4ExpSequenceState)
                throw new ArgumentException(
                    $"Request {i} carries a {requests[i].GdnState!.GetType().Name}; qwen4exp on Vulkan needs a VulkanQwen4ExpSequenceState.", nameof(requests));
            if (requests[i].Adapter is { } ra) RequireAdapterAcceptable(ra);   // every request admitted before the first one runs
        }
        // #2252 review: the device half too (factor uploads + stage-1 scratch of every live adapter, against free device memory) before any request runs or advances its state.
        // AdmitBatch skips zero-scale adapters (they run the base forward, nothing is uploaded) and plans under this host's own contract, the one LoraBegin uploads under.
        if (requests.Any(r => r.Adapter is not null)) _core.AdmitBatchLoraUploads(requests, LoraSiteContract);
        var results = new List<ITensor>(requests.Count);
        try
        {
            foreach (var r in requests)
            {
                var st = (VulkanQwen4ExpSequenceState?)r.GdnState ?? _defaultState;
                results.Add(ForwardCore(r.TokenIds.Span, r.Positions.Span, deviceId, st, r.KvCache, lastTokenLogitsOnly: true, adapter: r.Adapter));
            }
        }
        catch
        {
            foreach (var t in results) t.Dispose();
            throw;
        }
        return results;
    }

    /// <summary>
    /// Forward over a caller-owned sequence state (chunked prefill / decode). <c>positions[i]</c> must equal <c>state.Length + i</c>;
    /// the model-owned default state restarts when a call begins at position 0. Returns the LAST token's logits <c>[1, vocab]</c>.
    /// </summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, VulkanQwen4ExpSequenceState state)
        => ForwardCore(tokenIds, positions, deviceId, state, null, lastTokenLogitsOnly: false);

    /// <summary>Forward over a caller-owned sequence state with the explicit last-row-logits request (what a serving prefill chunk passes): the last layer runs on one row (#2239 P6).</summary>
    public ITensor ForwardLastRowLogits(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, VulkanQwen4ExpSequenceState state, bool lastTokenLogitsOnly = true)
        => ForwardCore(tokenIds, positions, deviceId, state, null, lastTokenLogitsOnly);

    /// <summary>
    /// Largest number of rows one device forward processes (<c>DOTLLM_VK_PLANNED_ROWS</c>; default 2048 when free device memory admits it, else 1024, #1791): the per-forward scratch is planned and allocated for this
    /// many rows at load. A longer call (a whole perplexity window, an unchunked prompt) is split into chunks of this size, which equals a chunked prefill
    /// (verified bit-for-bit class: relL2 3e-7) instead of growing the scratch past the resident-memory wall after the weights filled it.
    /// </summary>
    public int MaxRowsPerForward => _tier is not null ? 1 : _plannedRows;

    /// <summary>Rows the per-forward scratch was allocated for at load (#1791: 2048 when free device memory admitted it, else 1024, or the override).</summary>
    private int _plannedRows;

    /// <summary>Why <see cref="MaxRowsPerForward"/> has its value (logged at load).</summary>
    internal string? PlannedRowsReason { get; private set; }

    /// <summary>
    /// Load time only (#1791): sizes every row-scaled scratch (core forward state, the model's own scratch, the PLE row buffers) for
    /// <paramref name="rows"/> rows. Each buffer set is released before its replacement is allocated, so growing never holds both.
    /// </summary>
    internal void SetPlannedRows(int rows, string reason)
    {
        if (rows > _plannedRows)
        {
            _pleGpu?.GrowRows(_device, rows);
            _pleDev?.GrowRows(rows);
            _core.Q4EnsureCapacity(rows);
            EnsureScratch(rows);
            _core.Q4InvalidateCaches();   // the PLE row buffers were re-created too (only when something grew: an idle invalidate re-allocates lazily)
        }
        _plannedRows = rows;
        PlannedRowsReason = reason;
    }

    private ITensor ForwardChunked(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, VulkanQwen4ExpSequenceState state,
                                   IKvCache? kvCache, bool lastTokenLogitsOnly, bool allRows, int cap, VulkanQwen4ExpMtpState? mtp = null, ILoraAdapter? adapter = null)
    {
        int total = tokenIds.Length;
        bool wantAll = allRows || (!lastTokenLogitsOnly && total <= _allRowLogitsLimit);
        ITensor? result = wantAll ? UnmanagedTensor.Allocate(new TensorShape(total, _vocab), DType.Float32, deviceId: -1) : null;
        ITensor? last = null;
        try
        {
            for (int a = 0; a < total; a += cap)
            {
                int n = Math.Min(cap, total - a);
                var part = ForwardCore(tokenIds.Slice(a, n), positions.Slice(a, n), deviceId, state, kvCache, lastTokenLogitsOnly: !wantAll,
                    mtp: mtp, snapRows: 0, allRows: wantAll, adapter: adapter,
                    explicitLastRow: lastTokenLogitsOnly);   // the row count is forced to one by an over-limit call, but the prune follows the CALLER's request only; each chunk absorbs into the MTP head as its own batch (carry/seed chain across calls, #2011)
                if (wantAll)
                {
                    using (part)
                        new ReadOnlySpan<float>((void*)part.DataPointer, n * _vocab).CopyTo(new Span<float>((void*)(result!.DataPointer + (nint)((long)a * _vocab * 4)), n * _vocab));
                }
                else { last?.Dispose(); last = part; }
            }
        }
        catch { result?.Dispose(); last?.Dispose(); throw; }
        if (mtp is not null)
        {
            // The last chunk's absorb left the captured rows (and the queued seed) indexed within that chunk: rebase them onto the whole call, so
            // SeedFromCapturedRow / CapturedRowCount mean the same as after a one-shot forward (rows of earlier chunks are not kept and still refuse).
            int a0 = (total - 1) / cap * cap;
            mtp.CapturedFirst += a0;
            mtp.CapturedTotal += a0;
            if (mtp.PendingSeedRow >= 0) mtp.PendingSeedRow += a0;
        }
        return wantAll ? result! : last!;
    }

    private ITensor ForwardCore(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, VulkanQwen4ExpSequenceState state,
                                IKvCache? kvCache, bool lastTokenLogitsOnly, VulkanQwen4ExpMtpState? mtp = null, int snapRows = 0, bool allRows = false,
                                ILoraAdapter? adapter = null, Span<int> argMaxOut = default, bool explicitLastRow = true)
    {
        if (adapter is not null)
        {
            // A previous forward that threw mid-recording may have split submissions still in flight: finish them before anything below (#2239 V4).
            _core.Q4Submit.DrainPipelined();
            RequireAdapterAcceptable(adapter);   // whole-adapter admission before any state or device work (cached per adapter instance); a bad zero-scale adapter is still refused
            // #2252 review: a zero-scale adapter adds exactly nothing, so it runs the base forward (the fused MoE decode chain, the grouped coopmat experts, the overlapped shared
            // chain and the fused norm + inject read that an active adapter bypasses): bit-identical to no adapter, as on CUDA. ZeroScaleRunsBase = false is the test mutant.
            if (_core.ZeroScaleRunsBase && LoraScale.IsZero(adapter)) adapter = null;
        }
        try { return ForwardCoreBody(tokenIds, positions, deviceId, state, kvCache, lastTokenLogitsOnly, mtp, snapRows, allRows, adapter, argMaxOut, explicitLastRow); }
        finally { if (adapter is not null) _core.LoraEnd(); }   // the body ends the scope after the head mixer; this covers a throw inside it
    }

    /// <summary>Test seam (mutant): false dispatches a zero-scale adapter's deltas like any other (the pre-fix behaviour); true (production) runs the base forward.</summary>
    internal bool ZeroScaleRunsBase { get => _core.ZeroScaleRunsBase; set => _core.ZeroScaleRunsBase = value; }

    private ITensor ForwardCoreBody(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, VulkanQwen4ExpSequenceState state,
                                IKvCache? kvCache, bool lastTokenLogitsOnly, VulkanQwen4ExpMtpState? mtp, int snapRows, bool allRows, ILoraAdapter? adapter, Span<int> argMaxOut, bool explicitLastRow)
    {
        ArgumentNullException.ThrowIfNull(state);
        // A previous forward that threw mid-recording may have split submissions still in flight: finish them BEFORE state.Reset() / any
        // buffer is re-created or overwritten, or they would race the new forward's host writes (#2239 V4).
        _core.Q4Submit.DrainPipelined();
        if (adapter is not null) RequireAdapterAcceptable(adapter);   // whole-adapter admission before any device work (cached per adapter instance; ForwardCore admitted it already)
        if (!argMaxOut.IsEmpty && (argMaxOut.Length != tokenIds.Length || !allRows || tokenIds.Length > 32 || EnsureArgMax() is null))
            throw new NotSupportedException("A device greedy argmax covers an all-rows forward of at most 32 rows and needs argmax_rows_f32.spv.");
        if (snapRows == 0 && tokenIds.Length > MaxRowsPerForward && tokenIds.Length == positions.Length)
            return ForwardChunked(tokenIds, positions, deviceId, state, kvCache, lastTokenLogitsOnly, allRows, MaxRowsPerForward, mtp, adapter);
        if (snapRows > 0 && !ReferenceEquals(state, _defaultState))
            throw new InvalidOperationException("Row snapshots are only recorded on the model-owned state.");
        // #2161 / #2252 review: stage the factors (upload + device-memory admission) and size the stage-1 scratch BEFORE the state reset, the KV rollback and the context growth
        // below, so a refused upload leaves the sequence exactly as it was; every layer recorder below consults it. Uses this host's own uploader contract (#2215).
        if (adapter is not null) _core.LoraBegin(adapter, tokenIds.Length, LoraSiteContract);
        VulkanNemotronHKvCache kv;
        if (kvCache is null) kv = state.OwnKv;
        else if (kvCache is VulkanNemotronHKvCache vk) kv = vk;
        else throw new ArgumentException($"qwen4exp on Vulkan needs a VulkanNemotronHKvCache (from CreateKvCache); got {kvCache.GetType().Name}.", nameof(kvCache));
        int T = tokenIds.Length;
        if (T == 0 || T != positions.Length) throw new ArgumentException("tokenIds and positions must have equal, non-zero length.");
        if (ReferenceEquals(state, _defaultState) && positions[0] == 0 && state.Length != 0) state.Reset();
        for (int i = 0; i < T; i++)
            if (positions[i] != state.Length + i)
                throw new ArgumentException($"qwen4exp keeps its own sequence state: positions[{i}] = {positions[i]} but the state is at {state.Length + i}.");
        if (state.Length + T > Config.MaxSequenceLength || state.Length + T > _kvCapacity)
            throw ContextOverflow(state.Length + T);
        if (kvCache is null && kv.CurrentLength > state.Length) kv.Rollback(state.Length);   // rows of rejected speculative tokens
        if (kvCache is not null)
        {
            if (kv.CurrentLength < state.Length)
                throw new InvalidOperationException(
                    $"The KV cache holds {kv.CurrentLength} rows but the sequence state is at position {state.Length}: they must advance together.");
            if (kv.CurrentLength > state.Length) kv.Rollback(state.Length);   // stale rows after a rollback are overwritten
            if (kv.MaxLength < state.Length + T)
                throw new NotSupportedException(
                    $"The KV cache holds {kv.MaxLength} positions but this call would reach {state.Length + T} (model capacity {_kvCapacity}).");
        }
        for (int i = 0; i < T; i++)
            if ((uint)tokenIds[i] >= (uint)_vocab)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token ID {tokenIds[i]} at position {i} is out of range [0, {_vocab}).");

        if (kv.Storage != VulkanKvStorage.F32 && !VulkanQwen4ExpQsa.Enabled)
            throw new NotSupportedException($"A {kv.Storage} KV cache is read only by the QSA kernels; DOTLLM_VK_QWEN4EXP_QSA=0 needs DOTLLM_VK_QWEN4EXP_KV=f32.");
        EnsureContext(kv, state, state.Length + T, T);   // lazy K/V + indexer growth (#437)

        bool resized = _core.Q4EnsureCapacity(T);
        EnsureScratch(T);
        if (resized) { _pleDev?.InvalidateDescriptorCache(); _gr.InvalidateDescriptorCache(); _argMax?.InvalidateDescriptorCache(); _groupRms.InvalidateDescriptorCache(); _groupRmsOop?.InvalidateDescriptorCache(); _grNormInject?.InvalidateDescriptorCache(); _sigmoidGate.InvalidateDescriptorCache(); }
        _core.Q4UploadPositions(positions);
        if (!VulkanQwen4ExpQsa.Enabled && state.Length + T > _qsa.DenseLimit)
            throw new NotSupportedException("The QSA indexer is disabled (DOTLLM_VK_QWEN4EXP_QSA=0): attention is dense and only exact up to " +
                                            $"{_qsa.DenseLimit} tokens, this call would reach {state.Length + T}.");
        _qsa.EnsureRows(T);                    // QSA scratch + the sequence's indexer cache (#819); allocated before any recording starts
        _qsa.Begin(state.Indexer);

        // Speculative verify (#820): record the recurrent state after each of the first T-1 rows (GDN scan twin + conv windows + n-gram state).
        _snapValid = false;
        state.Ple?.InvalidateRows();
        // #2291: read-only verify. EVERY row is recorded (the scan inputs and conv windows, ~1.8 MiB per row), the live GDN / conv state is left to the commit.
        int recorded = snapRows > 0 && T > 1 ? Math.Min(snapRows, T) : 0;
        Q4GdnReplayRecord? rec = null;
        if (recorded > 0)
        {
            rec = EnsureReplayRecord(recorded);
            rec.Rows = recorded;
            if (state.Ple is { } ps) ps.RecordRowCount = recorded - 1;   // the n-gram branch keeps the state after each of the first T-1 rows (the last is the live state)
        }

        var submit = _core.Q4Submit;
        var st = _core.Q4State;
        int H = _hidden, S = _streams, row = S * H;
        long rowBytes = (long)row * 4;
        nint cmd = 0;

        Qwen4ExpSplitTrace? trace = null;
        if (SplitTraceEnabled && _tier is null && Trace is null)
        {
            if (_splitTrace is null && !_splitTraceRefused)
            {
                if (Qwen4ExpSplitTrace.IsSupported(_device, out string refusal)) _splitTrace = new Qwen4ExpSplitTrace(_device, SplitTraceMaxSubmissions);
                else { _splitTraceRefused = true; Console.Error.WriteLine(refusal); }
            }
            trace = _splitTrace;
        }
        _traceActive = trace;
        string openLabel = "first";
        void Begin()
        {
            submit.Begin();
            cmd = submit.CommandBuffer;
            KernelSupport.HostToComputeBarrier(cmd);
            trace?.Open(cmd, submit, openLabel);
        }
        void End()
        {
            KernelSupport.ComputeToHostBarrier(cmd);
            trace?.Close(cmd);
            long tw = System.Diagnostics.Stopwatch.GetTimestamp();
            submit.SubmitAndWait();
            _fwdWaitTicks += System.Diagnostics.Stopwatch.GetTimestamp() - tw;
            _fwdSubmits++;
            trace?.Submitted(submit);
        }
        void Barrier() => KernelSupport.ComputeTransferFullBarrier(cmd);
        long tFwd0 = System.Diagnostics.Stopwatch.GetTimestamp();
        // #2239 V4: a half-layer boundary submits WITHOUT waiting (pipelined ring, PipelinedSplitDepth in flight) so the GPU does not idle
        // through fence wait + host recording + submit 80 times per prefill. PipelinedSplitDepth = 0 restores the submit-and-wait split.
        int halvesPerSubmit = PipelinedSplitDepth > 0 && PipelinedSplitRows > 0 ? Math.Max(1, PipelinedSplitRows / T) : 1;
        int halvesSinceSplit = 0;
        void SplitHalf()
        {
            if (++halvesSinceSplit < halvesPerSubmit) return;
            halvesSinceSplit = 0;
            openLabel = "half";
            if (PipelinedSplitDepth > 0)
            {
                trace?.Close(cmd);
                submit.SplitSubmitPipelined(PipelinedSplitDepth); cmd = submit.CommandBuffer; PipelinedHalfSplits++;
                trace?.Submitted(submit);
                trace?.Open(cmd, submit, openLabel);
                SplitFaultHook?.Invoke(PipelinedHalfSplits);
            }
            else { End(); Begin(); }
            // Profile-only row. It is NOT idle at the submit boundary: the split trace (SplitTraceEnabled, #2257) finds only a few ms of real GPU
            // idle over all boundaries, and one unsplit buffer is not faster. The row is created by the profiler itself: with stage profiling on,
            // RecordGroupedExperts does synchronous count downloads mid-forward, and skipping them collapses this row (#2239 per-op analysis).
            _core.Q4Stage("~split_gap");
        }

        // Splitting a long prefill into per-half-layer submissions keeps each under the driver watchdog (the hybrid model does the same);
        // single-token decode runs as one command buffer except at the host PLE step.
        // Short forwards (decode, 2..8-row MTP verify) stay in ONE command buffer: each split costs a submit + fence wait (~0.1 ms x 96 per forward, #876).
        bool splitHalves = T > SplitHalvesAbove;
        // #885: ONE fence-free mid-forward submit a few layers after the host PLE step (or from the start without one): the GPU runs those layers
        // while the host records the remaining ~45 (~1.3 ms of recording that would otherwise be idle GPU time). Same queue order, so bit-identical.
        int splitAt = !splitHalves && _tier is null && DecodeSplitLayers > 0 && Trace is null && (!_core.Q4StageProfiling || StageTimestamps)
            ? (_ple is not null ? _pleLayer : 0) + DecodeSplitLayers : -1;

        void GrRead(VulkanQwen4ExpGrWeights w, VulkanDevice.Buffer src, int tokens, bool inject, string? loraStem = null, int loraLayer = -1)
            => RecordGrRead(cmd, w, src, st.NormOutput, tokens, inject, loraStem, loraLayer);

        _core.Q4DecodeMr = DecodeMoeMr;
        trace?.BeginForward(submit);
        // #2239 P6: prune the last layer to the one row the head reads. Only on the EXPLICIT last-row-logits request, and never when anything
        // downstream reads another row's final hidden state: the MTP absorb, row snapshots, the per-layer trace, the all-rows logits arms.
        bool pruneLast = LastLayerPrune && lastTokenLogitsOnly && explicitLastRow && !allRows && T > 1 && mtp is null && recorded == 0 && Trace is null && _tier is null
                        && adapter is null;   // #2252: an adapter forward keeps every row through the last layer (its deltas are staged and checked per full-row forward)
        Begin();
        if (state.PendingRestoreRow >= 0 || state.PendingCommitRows >= 0) RecordPendingRestore(cmd, state);   // #2239 V3b / #2291: the previous round's commit or rollback, in this submission
        if (_tier is { } tier)
        {
            if (T != 1) throw new NotSupportedException("Tiered routed experts support single-row forwards only (MTP verify / batched rows need the resident bank).");
            tier.EndSubmit = End;
            tier.Begin = () => { Begin(); return cmd; };
        }
        _core.Q4StageBegin();
        // #2239: the whole n-gram branch on the device (hash + gather + projections + apply), decided once per sequence at its first forward. The host
        // conv history of such a sequence is stale by design, so a later forward never changes the choice (flipping PleOnGpu / PleDevice mid-sequence is inert).
        bool pleDevice = false;
        if (_ple is not null && _pleDev is not null && _pleGpu is not null)
        {
            state.PleOnDevice ??= PleDevice && PleOnGpu && T <= _pleGpu.MaxRows;
            pleDevice = state.PleOnDevice.Value;
            if (pleDevice && state.PleDev is { } pds0 && state.Length == 0) { if (PleConvStorage == PleConvFormat.F32 && !PleConvWide) throw new InvalidOperationException("PleConvStorage F32 needs DOTLLM_VK_Q4E_PLE_CONV=f32 set before the process starts (the buffers are sized at load)."); pds0.Fmt = PleConvStorage; }   // the history is stored in this format for the whole sequence
            if (pleDevice && T > _pleGpu.MaxRows)
                throw new InvalidOperationException($"PLE on the device handles {_pleGpu.MaxRows} rows per forward, got {T}: split the call.");
        }
        if (NgramPrefetch && !pleDevice) _ple?.BeginPrefetch(tokenIds, state.Ple!);   // #822: the n-gram rows depend only on token ids - start paging the table in before layer 0
        // #885: the PLE key/value projections need only the token ids: run them on the GPU ahead of layer 0 (short forwards), so the host step
        // between layer 0 and layer 1 is just the residual-dependent remainder (no 131 MB F32 CPU GEMM).
        bool pleOnGpu = _ple is not null && _pleGpu is not null && PleOnGpu && T <= _pleGpu.MaxRows && !pleDevice;
        // #2239 split-gap: on a per-half-layer split forward the host gather (8 ms at 512 rows, 26 ms at 2048) ran before the first submit, with
        // the GPU idle. Deferred, it runs at the PLE layer while the GPU executes the layers before it (already submitted), and the projections
        // are recorded right before the host step. Same kernels on the same inputs: bit-identical.
        bool pleDefer = pleOnGpu && splitHalves && PleDeferGather && _pleLayer > 0 && PipelinedSplitDepth > 0;
        if (pleOnGpu && !pleDefer) { RecordPleProjections(cmd, tokenIds, state.Ple!, T); PleGpuForwards++; }
        if (pleDevice) RecordPleDeviceStart(cmd, tokenIds, state, T);
        RecordEmbedding(cmd, tokenIds);
        Barrier();
        if (_core.CurrentVkLora is { } embLora) _core.ModelSite.ApplyEmbedding(cmd, embLora, tokenIds, st.HiddenState, _vocab, H);   // #2333: before the stream broadcast (and any PLE step)
        _core.Q4Stage("embed");
        _gr.RecordBroadcast(cmd, _res, st.HiddenState, T, S, H);
        Barrier();

        for (int il = 0; il < Config.NumLayers; il++)
        {
            // ── n-gram branch: R += PLE(R, token history) ──
            if (pleDevice && il == _pleLayer)
            {
                // #2239: on the device, inside this command buffer: no download, no host step, no upload.
                var pst = state.PleDev!;
                if (recorded > 0) state.Ple!.RecordTokenRows(tokenIds, recorded);
                _pleDev!.RecordApply(cmd, Barrier, _res, _pleGpu!.KeyOut, _pleGpu.ValueOut, pst, T);
                if (PleDeviceMutant != PleDevMutant.StaleIds) Qwen4ExpPle.AdvanceHistory(state.Ple!.TokenHistory, tokenIds);   // mutant: the carried hash window never advances
                Barrier();
                _core.Q4Stage("ple_apply_dev");
            }
            else if (pleOnGpu && il == _pleLayer)
            {
                if (pleDefer) { RecordPleProjections(cmd, tokenIds, state.Ple!, T); PleGpuForwards++; PleDeferredGathers++; }
                var pg = _pleGpu!;
                int n = T * row, emb = T * pg.KeyDim, vlen = T * pg.ValueDim;
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, _res, pg.ResidualOut, 0, 0, (ulong)((long)n * 4));
                KernelSupport.TransferToHostBarrier(cmd);
                End();
                float[] hostR = System.Buffers.ArrayPool<float>.Shared.Rent(n);
                float[] hostK = System.Buffers.ArrayPool<float>.Shared.Rent(emb);
                float[] hostV = System.Buffers.ArrayPool<float>.Shared.Rent(vlen);
                try
                {
                    long pt0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    _device.Download(pg.ResidualOut, hostR.AsSpan(0, n));
                    _device.Download(pg.KeyOut, hostK.AsSpan(0, emb));
                    _device.Download(pg.ValueOut, hostV.AsSpan(0, vlen));
                    long pt1 = System.Diagnostics.Stopwatch.GetTimestamp();
                    _ple!.ApplyProjected(tokenIds, state.Ple!, hostR.AsSpan(0, n), hostK.AsSpan(0, emb), hostV.AsSpan(0, vlen));
                    long pt2 = System.Diagnostics.Stopwatch.GetTimestamp();
                    _device.Upload(hostR.AsSpan(0, n), pg.ResidualIn);
                    long pt3 = System.Diagnostics.Stopwatch.GetTimestamp();
                    double f = 1000.0 / System.Diagnostics.Stopwatch.Frequency; _fwdPleTicks += pt3 - pt0;
                    _core.Q4AddStageMs("host.ple_download", (pt1 - pt0) * f);
                    _core.Q4AddStageMs("host.ple_apply", (pt2 - pt1) * f);
                    _core.Q4AddStageMs("host.ple_upload", (pt3 - pt2) * f);
                    trace?.Note("ple.download", (pt1 - pt0) * f);
                    trace?.Note("ple.apply", (pt2 - pt1) * f);
                    trace?.Note("ple.upload", (pt3 - pt2) * f);
                }
                finally
                {
                    System.Buffers.ArrayPool<float>.Shared.Return(hostR); System.Buffers.ArrayPool<float>.Shared.Return(hostK);
                    System.Buffers.ArrayPool<float>.Shared.Return(hostV);
                }
                openLabel = "post-ple";
                Begin();
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, pg.ResidualIn, _res, 0, 0, (ulong)((long)n * 4));
                Barrier();
                _core.Q4Stage("~ple");
            }
            else if (_ple is not null && il == _pleLayer && !pleDevice)
            {
                End();
                int n = T * row;
                float[] host = System.Buffers.ArrayPool<float>.Shared.Rent(n);
                try
                {
                    long pt0 = System.Diagnostics.Stopwatch.GetTimestamp();
                    _device.Download(_res, host.AsSpan(0, n));
                    long pt1 = System.Diagnostics.Stopwatch.GetTimestamp();
                    _ple.Apply(tokenIds, state.Ple!, host.AsSpan(0, n));
                    long pt2 = System.Diagnostics.Stopwatch.GetTimestamp();
                    _device.Upload(host.AsSpan(0, n), _res);
                    long pt3 = System.Diagnostics.Stopwatch.GetTimestamp();
                    double f = 1000.0 / System.Diagnostics.Stopwatch.Frequency; _fwdPleTicks += pt3 - pt0;
                    _core.Q4AddStageMs("host.ple_download", (pt1 - pt0) * f);
                    _core.Q4AddStageMs("host.ple_apply", (pt2 - pt1) * f);
                    _core.Q4AddStageMs("host.ple_upload", (pt3 - pt2) * f);
                    trace?.Note("ple.download", (pt1 - pt0) * f);
                    trace?.Note("ple.apply", (pt2 - pt1) * f);
                    trace?.Note("ple.upload", (pt3 - pt2) * f);
                }
                finally { System.Buffers.ArrayPool<float>.Shared.Return(host); }
                openLabel = "post-ple";
                Begin();
                _core.Q4Stage("~ple");
            }

            // ── token mixer ──
            _core.Q4Tap(cmd, "blk.res_in", il, _res, T, row);   // #2290 test-only taps (null / -1 in production)
            GrRead(_attnGr[il], _res, T, inject: true, Qwen4ExpLoraSites.AttnHc, il);
            _core.Q4Tap(cmd, "blk.mixer_in", il, st.NormOutput, T, H);
            if (Config.HybridLayout!.LayerKind[il] == HybridLayerKind.GatedDeltaNet)
                _core.Q4RecordGdn(cmd, il, T, _eps, state.Gdn, _sigmoidGate, rec: rec);
            else
                _core.Q4RecordAttention(cmd, il, T, positions, kv);
            Barrier();
            _core.Q4Tap(cmd, "blk.mixer_out", il, st.NormOutput, T, H);
            // #2239 P6: the token mixer above has written this layer's KV / recurrent / indexer state for every row. Everything after it in the LAST
            // layer only feeds the head, which reads one row: compact that row (residual, block output, inject gains) to row 0 and run the rest at 1 row.
            bool lastRowHere = pruneLast && il == Config.NumLayers - 1;
            int Tl = T;
            if (lastRowHere)
            {
                ulong gb = (ulong)((long)S * 4);
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, _res, _res, (ulong)((T - 1) * rowBytes), 0, (ulong)rowBytes);
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, st.NormOutput, st.NormOutput, (ulong)((long)(T - 1) * H * 4), 0, (ulong)((long)H * 4));   // block output is [T, H] (stream mean), not [T, S*H]
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, _gains, _gains, (ulong)(T - 1) * gb, 0, gb);
                Barrier();
                Tl = 1; LastLayerPrunedForwards++;
            }
            _gr.RecordWrite(cmd, _res, st.NormOutput, _gains, Tl, S, H);
            Barrier();
            _core.Q4Stage("gr_write_x");
            _core.Q4Tap(cmd, "blk.res_post_mixer", il, _res, Tl, row);
            if (splitHalves) SplitHalf();

            // ── MoE ──
            GrRead(_ffnGr[il], _res, Tl, inject: true, Qwen4ExpLoraSites.MlpHc, il);
            _core.Q4Tap(cmd, "blk.ffn_in", il, st.NormOutput, Tl, H);
            _core.Q4RecordMoe(cmd, _moe[il], Tl, il);
            Barrier();
            _core.Q4Stage("moe_total");
            _gr.RecordWrite(cmd, _res, st.NormOutput, _gains, Tl, S, H);
            Barrier();
            _core.Q4Stage("gr_write_x");
            _core.Q4Tap(cmd, "blk.res_post_moe", il, _res, Tl, row);
            if (splitHalves) SplitHalf();
            if (il == splitAt)
            {
                trace?.Close(cmd);
                submit.SplitSubmit(); cmd = submit.CommandBuffer; DecodeSplits++;
                trace?.Submitted(submit);
                openLabel = "decode-split";
                trace?.Open(cmd, submit, openLabel);
            }

            if (Trace is { } tr)
            {
                End();
                float[] dump = new float[T * row];
                _device.Download(_res, dump);
                tr($"blk.{il}.l_out", dump, T, row);
                Begin();
            }
        }

        // The head mixer is adapted (#2252, model-level sites); the LM head and the MTP absorb are the base model's (as on the CPU): the adapter scope ends after the head mixer is recorded.

        // ── head mixer (replaces the final norm) + LM head: the LAST row, or every row when the caller opted in (perplexity) ──
        int rows = allRows || (!lastTokenLogitsOnly && T <= _allRowLogitsLimit) ? T : 1;
        var w0 = _core.Q4Weights;
        if (rows == 1)
        {
            VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, _res, _headRes, pruneLast ? 0UL : (ulong)((T - 1) * rowBytes), 0, (ulong)rowBytes);   // pruned: the last layer left its row at row 0
            Barrier();
            GrRead(_headGr, _headRes, 1, inject: false, Qwen4ExpLoraSites.HeadHc, Qwen4ExpLoraSites.HeadLayer);
            var siteLora = _core.CurrentVkLora;   // the scope ends before the LM head (the head mixer was its last token-level site); the model-level lm_head site still needs the factors (#2333)
            if (adapter is not null) _core.LoraEnd();
            _core.Q4Stage("head_gr");
            _core.Q4RecordMatmul(cmd, w0.OutputWeight, w0.OutputDeviceQuantType, st.NormOutput, st.Logits,
                outputDim: w0.OutputOutputDim, inputDim: w0.OutputInputDim, seqLen: 1);
            if (siteLora is not null) _core.ModelSite.ApplyHead(cmd, siteLora, st.NormOutput, st.Logits, 1, H, _vocab);   // #2333: lm_head delta on the raw logits
            _core.Q4Stage("lm_head");
            bool argMax1 = !argMaxOut.IsEmpty;   // a 1-row verify (k = 0 calibration round, or k clamped to 0 at the end of the context)
            if (argMax1)
            {
                KernelSupport.ComputeToComputeBarrier(cmd);
                _argMax!.Record(cmd, st.Logits, _argIds!, 1, _vocab, _vocab);
            }
            int folded1 = mtp is not null && CanFoldAbsorb(T) ? RecordFoldedAbsorb(cmd, mtp, tokenIds, positions[0]) : -1;
            End();
            trace?.EndForward();
            state.Length += T;
            var one = UnmanagedTensor.Allocate(argMax1 ? new TensorShape(1, 1) : new TensorShape(1, _vocab), DType.Float32, deviceId: -1);
            long td1 = System.Diagnostics.Stopwatch.GetTimestamp();
            if (argMax1) DownloadIds(argMaxOut);
            else _device.Download(st.Logits, new Span<float>((void*)one.DataPointer, _vocab));
            _fwdDownloadTicks += System.Diagnostics.Stopwatch.GetTimestamp() - td1;
            _fwdTotalTicks += System.Diagnostics.Stopwatch.GetTimestamp() - tFwd0; _fwdCount++;
            return FinishForward(one, tokenIds, positions, state, mtp, recorded, folded1);
        }

        // All rows: head mixer over all T rows, then the LM head in chunks so the device logits scratch stays small
        // (a 2K window x 248K vocab is 2 GB; the host result tensor is the only full-size allocation).
        GrRead(_headGr, _res, T, inject: false, Qwen4ExpLoraSites.HeadHc, Qwen4ExpLoraSites.HeadLayer);
        var chunkSiteLora = _core.CurrentVkLora;   // #2333
        if (adapter is not null) _core.LoraEnd();
        _core.Q4Stage("head_gr");
        const int Chunk = 32;
        EnsureHeadChunk(Chunk);
        bool argMax = !argMaxOut.IsEmpty;
        var result = UnmanagedTensor.Allocate(argMax ? new TensorShape(1, 1) : new TensorShape(T, _vocab), DType.Float32, deviceId: -1);
        int folded = -1;
        try
        {
            for (int c0 = 0; c0 < T; c0 += Chunk)
            {
                int n = Math.Min(Chunk, T - c0);
                if (c0 > 0) { openLabel = "head"; Begin(); }
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, st.NormOutput, _headIn!, (ulong)((long)c0 * H * 4), 0, (ulong)((long)n * H * 4));
                Barrier();
                _core.Q4RecordMatmul(cmd, w0.OutputWeight, w0.OutputDeviceQuantType, _headIn!, _headLogits!,
                    outputDim: w0.OutputOutputDim, inputDim: w0.OutputInputDim, seqLen: n);
                if (chunkSiteLora is not null) _core.ModelSite.ApplyHead(cmd, chunkSiteLora, _headIn!, _headLogits!, n, H, _vocab);   // #2333
                _core.Q4Stage("lm_head");
                if (argMax)
                {
                    KernelSupport.ComputeToComputeBarrier(cmd);
                    _argMax!.Record(cmd, _headLogits!, _argIds!, n, _vocab, _vocab);
                }
                if (T <= Chunk && mtp is not null && CanFoldAbsorb(T)) folded = RecordFoldedAbsorb(cmd, mtp, tokenIds, positions[0]);
                End();
                long td = System.Diagnostics.Stopwatch.GetTimestamp();
                if (argMax) DownloadIds(argMaxOut);
                else _device.Download(_headLogits!, new Span<float>((void*)(result.DataPointer + (nint)((long)c0 * _vocab * 4)), n * _vocab));
                _fwdDownloadTicks += System.Diagnostics.Stopwatch.GetTimestamp() - td;
            }
        }
        catch { result.Dispose(); throw; }
        trace?.EndForward();
        _fwdTotalTicks += System.Diagnostics.Stopwatch.GetTimestamp() - tFwd0; _fwdCount++;
        state.Length += T;
        return FinishForward(result, tokenIds, positions, state, mtp, recorded, folded);
    }

    private long _fwdWaitTicks, _fwdDownloadTicks, _fwdTotalTicks, _fwdCount, _fwdSubmits, _fwdPleTicks;

    /// <summary>Diagnostic: cumulative wall ms of the host PLE step (download, apply, upload) inside forwards; reset with <see cref="ResetForwardSplit"/>.</summary>
    public double ForwardPleMs => _fwdPleTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency;

    /// <summary>
    /// Diagnostic (#2239 V3b): cumulative wall split of <c>ForwardCore</c> (to the end of the logits download, before any separate MTP absorb): total, time
    /// blocked in submit + fence waits, logits download, forwards, submissions. Recording + host work = total - wait - download. Reset with <see cref="ResetForwardSplit"/>.
    /// </summary>
    public (double TotalMs, double WaitMs, double DownloadMs, long Forwards, long Submits) ForwardSplit
    {
        get { double f = 1000.0 / System.Diagnostics.Stopwatch.Frequency; return (_fwdTotalTicks * f, _fwdWaitTicks * f, _fwdDownloadTicks * f, _fwdCount, _fwdSubmits); }
    }

    /// <summary>Zeroes <see cref="ForwardSplit"/>.</summary>
    public void ResetForwardSplit() { _fwdWaitTicks = _fwdDownloadTicks = _fwdTotalTicks = _fwdCount = _fwdSubmits = _fwdPleTicks = 0; }

    /// <summary>Common tail of a forward: closes the row recording and, when an MTP state rides along, feeds the batch to the head.</summary>
    private ITensor FinishForward(ITensor logits, ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, VulkanQwen4ExpSequenceState state,
                                  VulkanQwen4ExpMtpState? mtp, int recorded, int foldedCells = -1)
    {
        _qsa.Begin(null);
        if (state.Ple is { } ps) ps.RecordRowCount = 0;
        if (recorded > 0) { _snapBase = positions[0]; _snapRowsRecorded = recorded; _snapValid = true; state.PendingCommitRows = recorded; }   // #2291: every row accepted unless a rollback says otherwise
        if (mtp is not null && foldedCells >= 0)
            FinishFoldedAbsorb(mtp, tokenIds.Length, positions[0], foldedCells);   // recorded into the forward's own submission
        else if (mtp is not null)
        {
            long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
            try { AbsorbBatch(mtp, tokenIds, positions[0]); }
            catch { logits.Dispose(); throw; }
            _absorbTicks += System.Diagnostics.Stopwatch.GetTimestamp() - t0;
        }
        return logits;
    }

    /// <summary>
    /// Forwards run the n-gram key/value projections on the GPU (#885: ~4 ms of a ~57 ms decode step; #896: prefill chunks too - the CPU F32 GEMM
    /// was ~0.75 s of every 1024-row chunk). On by default; <c>DOTLLM_VK_Q4E_PLE_GPU=0</c> at startup (or setting this) restores the all-host
    /// branch. Read at the top of every forward.
    /// </summary>
    public static bool PleOnGpu { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_PLE_GPU") != "0";

    /// <summary>
    /// #2239 split-gap: on forwards that split per half layer (more than <see cref="SplitAbove"/> rows, pipelined), gather the n-gram rows and
    /// record the PLE projections at the PLE layer, while the GPU runs the layers before it, instead of before the first submit. Bit-identical.
    /// OFF by default: in-model A/B was neutral to +1% (pp512 0.978-1.025, pp2048 0.992-1.012 over two windows; on top of the row-parallel PLE
    /// host step of #2248 the gather is ~3.5 ms). <c>DOTLLM_VK_Q4E_PLE_DEFER=1</c> at startup (or setting this) turns it on. Read once per forward, when the PLE step is planned (a change takes effect on the next forward).
    /// </summary>
    public static bool PleDeferGather { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_PLE_DEFER") == "1";

    /// <summary>Test hook (#2239 split-gap): forwards whose PLE gather + projections were deferred to the PLE layer.</summary>
    internal long PleDeferredGathers { get; private set; }

    /// <summary>Test hook (#885): Q8_0 GEMVs recorded through the wide MMVQ twins.</summary>
    internal long WideQ8Dispatches => _core.Q4WideDispatches;

    /// <summary>Diagnostic (#885): wide Q8_0 MMVQ twins for the gated-residual projections.</summary>
    public static bool Q8Wide
    {
        get => VulkanQwen3MoeHybridTransformerModel.Q4WideEnabled;
        set => VulkanQwen3MoeHybridTransformerModel.Q4WideEnabled = value;
    }

    /// <summary>Test hook (#885): gated-residual reads recorded on the fused path.</summary>
    internal long GrFusedReads { get; private set; }

    /// <summary>Test hook (Edge0 G3): Edge0 layers recorded on the group-skipping decode path.</summary>
    internal long Edge0SkipLayersForTest => _core.Edge0SkipLayersCount;
    internal long Edge0WideDispatchesForTest => _core.Edge0WideDispatches;
    /// <summary>Test hook: bytes of the Edge0 per-forward scratch (F16 D output + F16 U slab).</summary>
    internal long Edge0ScratchBytesForTest => _core.Edge0ScratchBytes;

    /// <summary>Test hook (#885): decode MoE layers that used the fused scatter + shared-gate add kernel.</summary>
    internal long CombineFusedLayers => _core.Q4CombineFusedLayers;

    /// <summary>Test hook (#2239 D1): decode MoE layers whose routed Q5_K down ran on the F32-activation kernel (router weight folded in).</summary>
    internal long Q5KDownF32InLayers => _core.Q5KDownF32InLayers;

    /// <summary>Diagnostic (#885): fused weighted scatter + shared-expert gated add on decode.</summary>
    public static bool CombineFused
    {
        get => VulkanQwen3MoeHybridTransformerModel.Q4CombineFused;
        set => VulkanQwen3MoeHybridTransformerModel.Q4CombineFused = value;
    }

    /// <summary>Test hook (#885): MoE layers that ran on the fused single-token decode chain.</summary>
    internal long MoeFusedLayers => _core.Q4MoeFusedLayers;

    /// <summary>Diagnostic (#885): fused single-token MoE decode chain (see <see cref="VulkanQwen3MoeHybridTransformerModel.Q4MoeDecodeFused"/>).</summary>
    public static bool MoeDecodeFused
    {
        get => VulkanQwen3MoeHybridTransformerModel.Q4MoeDecodeFused;
        set => VulkanQwen3MoeHybridTransformerModel.Q4MoeDecodeFused = value;
    }

    /// <summary>
    /// Layers of work submitted ahead (fence-free) after the PLE step so the GPU runs while the host records the rest of a short forward (#885); 0 disables.
    /// <c>DOTLLM_VK_Q4E_SPLIT_LAYERS</c> at startup, default 3. Read at the top of every forward.
    /// </summary>
    public static int DecodeSplitLayers { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_SPLIT_LAYERS"), out int dsl) && dsl >= 0 ? dsl : 3;

    /// <summary>Test hook (#885): forwards that took the mid-forward submit.</summary>
    internal long DecodeSplits { get; private set; }

    /// <summary>Test hook (#885): forwards whose PLE key/value projections ran on the GPU.</summary>
    internal long PleGpuForwards { get; private set; }

    /// <summary>
    /// #2239: the device n-gram branch, ahead of layer 0 (it depends on the ids only): the host hashes the ids and uploads the needed PACKED table rows (the only PLE host-to-device
    /// traffic of the forward); the row dequant and both projections are recorded here.
    /// </summary>
    private void RecordPleDeviceStart(nint cmd, ReadOnlySpan<int> tokenIds, VulkanQwen4ExpSequenceState state, int T)
    {
        var pst = state.PleDev ??= _pleDev!.CreateSeqState();
        if (pst.NeedsZero) { VulkanQwen4ExpPleDevice.RecordZero(cmd, pst); KernelSupport.ComputeTransferFullBarrier(cmd); }
        ReadOnlySpan<int> window = state.Ple!.TokenHistory;
        if (PleDeviceMutant == PleDevMutant.WindowOffByOne) window = new[] { window[1], tokenIds[0] };   // mutant: the hash window slid one token too far
        long[]? mult = null, offs = null;
        if (PleDeviceMutant == PleDevMutant.WrongSeed) { mult = (long[])_ple!.Multipliers.Clone(); mult[0] += 2; }   // mutant: a wrong hash multiplier
        if (PleDeviceMutant == PleDevMutant.WrongRow) { offs = (long[])_ple!.HeadOffsets.Clone(); offs[0] += 1; }   // mutant: a wrong table row of one head
        // llama.cpp-style host get_rows BEFORE the graph: hash the ids and copy only the needed rows, still packed, out of the mapping in place.
        long packed = (long)T * _pleDev!.RowBytesPerToken;
        byte[] raw = System.Buffers.ArrayPool<byte>.Shared.Rent((int)packed);
        try
        {
            long g0 = System.Diagnostics.Stopwatch.GetTimestamp();
            _ple!.GatherRawRows(tokenIds, window, raw.AsSpan(0, (int)packed), mult, offs);
            _pleDev.UploadRows(raw.AsSpan(0, (int)packed));
            _core.Q4AddStageMs("host.ple_rows", (System.Diagnostics.Stopwatch.GetTimestamp() - g0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency);
            PleDeviceRowBytes += packed;
        }
        finally { System.Buffers.ArrayPool<byte>.Shared.Return(raw); }
        var pg = _pleGpu!;
        _pleDev.RecordDequant(cmd, pg.Emb, T);
        KernelSupport.ComputeTransferFullBarrier(cmd);
        _core.Q4Stage("ple_gather_dev");
        pg.Record(_core, cmd, T);
        KernelSupport.ComputeTransferFullBarrier(cmd);
        _core.Q4Stage("ple_proj");
        PleDeviceForwards++; PleGpuForwards++;
    }

    /// <summary>Deliberately wrong device-PLE behaviours the unit parity test must catch (#2239 mutants; None in production).</summary>
    public enum PleDevMutant
    {
        /// <summary>Production behaviour.</summary>
        None,
        /// <summary>The uploaded hash window slid one token too far.</summary>
        WindowOffByOne,
        /// <summary>A wrong hash multiplier in the device constants.</summary>
        WrongSeed,
        /// <summary>A wrong table row offset of one head in the device constants.</summary>
        WrongRow,
        /// <summary>The carried hash window never advances (stale previous-token ids at decode).</summary>
        StaleIds,
        /// <summary>The conv-history rollback to "after row r" shifts by <c>r</c> instead of <c>r + 1</c> (both the lazy-restore recording and its test seam).</summary>
        RestoreShiftOff,
        /// <summary>The ping-pong live pointer never flips after a forward (the next chunk reads the stale history).</summary>
        SkipFlip,
        /// <summary>The dilated conv reads its taps one row too close (dilation - 1).</summary>
        WrongTap,
    }

    /// <summary>Test seam: the active <see cref="PleDevMutant"/> (read per forward by the host row gather).</summary>
    internal static PleDevMutant PleDeviceMutant { get; set; }

    /// <summary>
    /// Test hook (#2239): runs ONLY the device n-gram branch on <paramref name="residual"/> (<c>[tokens, streams*hidden]</c> F32) for a sequence state and returns the corrected residual,
    /// so a test can compare the device output against <see cref="Qwen4ExpPleBranch.Apply"/> chunk by chunk (the conv history carries across calls on both sides).
    /// </summary>
    internal float[] PleDeviceApplyForTests(ReadOnlySpan<int> tokenIds, VulkanQwen4ExpSequenceState state, ReadOnlySpan<float> residual, int recordRows = 0)
    {
        if (_pleDev is null || _pleGpu is null || _ple is null) throw new InvalidOperationException("The device PLE branch is not resident (load with PleDevice on).");
        int T = tokenIds.Length, row = _streams * _hidden;
        if (residual.Length != T * row) throw new ArgumentException("residual must be [tokens, streams*hidden].", nameof(residual));
        bool resized = _core.Q4EnsureCapacity(T);
        EnsureScratch(T);
        if (resized) { _pleDev.InvalidateDescriptorCache(); }
        state.PleOnDevice = true;
        if (state.PleDev is { } hp) hp.Fmt = PleConvStorage;
        state.Ple!.InvalidateRows();
        _device.Upload(residual, _res);
        var submit = _core.Q4Submit;
        submit.Begin();
        nint cmd = submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmd);
        RecordPleDeviceStart(cmd, tokenIds, state, T);
        if (recordRows > 0) state.Ple.RecordTokenRows(tokenIds, recordRows);
        _pleDev.RecordApply(cmd, () => KernelSupport.ComputeTransferFullBarrier(cmd), _res, _pleGpu.KeyOut, _pleGpu.ValueOut, state.PleDev!, T);
        if (PleDeviceMutant != PleDevMutant.StaleIds) Qwen4ExpPle.AdvanceHistory(state.Ple.TokenHistory, tokenIds);
        KernelSupport.ComputeToHostBarrier(cmd);
        submit.SubmitAndWait();
        var host = new float[T * row];
        _device.Download(_res, host);
        return host;
    }

    /// <summary>Test hook (#2239): rolls the device conv history back to "after row <paramref name="row"/>" of the last recorded chunk (the lazy-restore recording, run in its own submission).</summary>
    internal void PleDeviceRestoreForTests(VulkanQwen4ExpSequenceState state, int row)
    {
        state.Ple!.RestoreRow(row);
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        _pleDev!.RecordHistory(ctx.CommandBuffer, state.PleDev!.Other, state.PleDev.Live, VulkanQwen4ExpPleDevice.RestoreShift(row), state.PleDev.Fmt);
        ctx.SubmitAndWait();
    }

    /// <summary>Test hook (#2239): the host n-gram branch (the reference arm of the device-parity tests).</summary>
    internal Qwen4ExpPleBranch? PleBranchForTests => _ple;

    /// <summary>Test hook (#2239): forwards whose n-gram branch (row dequant, projections, apply) ran on the device.</summary>
    internal long PleDeviceForwards { get; private set; }

    /// <summary>Diagnostic (#2239): packed table bytes copied host-to-device for the device n-gram branch (the only PLE bounce; <c>1152</c> per token on Qwen4-35B-A3B).</summary>
    internal long PleDeviceRowBytes { get; private set; }

    /// <summary>#2239: storage format of the device PLE conv input / history for new sequences (F32 by default: James's 2026-12-07 sign-off, an exception to precision rule 1 (+16 KB per row over BF16, speed-neutral, restores the LoRA cross-device error to the host-branch level); <c>DOTLLM_VK_Q4E_PLE_CONV=f16|bf16|q8</c> select the narrower opt-in formats, and the buffers are then sized narrow).</summary>
    public static PleConvFormat PleConvStorage { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_PLE_CONV")?.ToLowerInvariant() switch { "f16" => PleConvFormat.F16, "bf16" => PleConvFormat.Bf16, "q8" => PleConvFormat.Q8, _ => PleConvFormat.F32 };

    /// <summary>True unless a narrower <c>DOTLLM_VK_Q4E_PLE_CONV</c> was chosen at startup (default and <c>f32</c>): the conv-input buffers are sized for F32 (an in-process A/B can then flip <see cref="PleConvStorage"/> to <see cref="PleConvFormat.F32"/>).</summary>
    internal static bool PleConvWide { get; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_PLE_CONV")?.ToLowerInvariant() is not ("f16" or "bf16" or "q8");   // exactly the values PleConvStorage maps to F32

    /// <summary>Whether the device n-gram branch was built at load (the table type has a device row decoder; the table itself stays a host mapping).</summary>
    internal bool PleDeviceResident => _pleDev is not null;

    /// <summary>
    /// #2239: run the n-gram branch on the device, llama.cpp style. The host hashes the token ids before the forward and copies only the needed table rows, still PACKED, out of the
    /// GGUF mapping (1152 B per token on Qwen4-35B-A3B: the one host-to-device PLE bounce; the table itself stays a host mapping, nothing resident); the device decodes the rows,
    /// runs both projections, norms + gate, the dilated conv and the residual add inside the forward, with no download and no host step. Decided per sequence at its first forward.
    /// <b>On by default</b>; <c>DOTLLM_VK_Q4E_PLE_DEVICE=0</c> (or setting this false) keeps the host branch, the reference arm. Not bit-identical to it (reduction order, <c>exp</c>,
    /// device conv-input storage when an opt-in narrow format is chosen): in-process interleaved A/B on the real 35B file: pp512 +3.1%, pp2048 +1.9%, decode -0.5 ms, KL inside the gate in every shape.
    /// </summary>
    public static bool PleDevice { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_PLE_DEVICE") != "0";

    /// <summary>Gathers the table rows on the host, writes them to the device scratch and records both projections (key, value).</summary>
    private void RecordPleProjections(nint cmd, ReadOnlySpan<int> tokenIds, Qwen4ExpPleState pleState, int T)
    {
        var pg = _pleGpu!;
        int embLen = _ple!.EmbeddingLength(T);
        float[] emb = System.Buffers.ArrayPool<float>.Shared.Rent(embLen);
        try
        {
            long g0 = System.Diagnostics.Stopwatch.GetTimestamp();
            _ple.GatherEmbeddings(tokenIds, pleState, emb.AsSpan(0, embLen));
            long g1 = System.Diagnostics.Stopwatch.GetTimestamp();
            _device.Upload(emb.AsSpan(0, embLen), pg.Emb);
            long g2 = System.Diagnostics.Stopwatch.GetTimestamp();
            double gf = 1000.0 / System.Diagnostics.Stopwatch.Frequency;
            _core.Q4AddStageMs("host.ple_gather", (g1 - g0) * gf);   // profile-only rows (no-op when the stage profile is off)
            _core.Q4AddStageMs("host.ple_emb_upload", (g2 - g1) * gf);
            if (_traceActive is { } tr)
            {
                tr.Note("ple.gather", (g1 - g0) * gf);
                tr.Note("ple.emb_upload", (g2 - g1) * gf);
            }
        }
        finally { System.Buffers.ArrayPool<float>.Shared.Return(emb); }
        pg.Record(_core, cmd, T);
        KernelSupport.ComputeTransferFullBarrier(cmd);
        _core.Q4Stage("ple_proj");
    }

    /// <summary>#2239: the gated-residual down and inject GEMVs share one Q8_1 quantize of xn (bit-identical). <c>DOTLLM_VK_Q4E_GR_SHAREQ=0</c> restores the per-GEMV quantize.</summary>
    internal static bool GrShareQuant { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_GR_SHAREQ") != "0";

    /// <summary>Test hook (#2239): gated-residual reads whose down and inject GEMVs shared one quantize.</summary>
    internal long GrSharedQuantReads { get; private set; }

    /// <summary>Diagnostic (#2239): split the gated-residual down stage into quantize / down / inject stage rows (adds a barrier; timing attribution only).</summary>
    internal static bool GrSplitStages { get; set; }

    /// <summary>GR read: group-RMS(src) -> low-rank mix -> block input written to <paramref name="dst"/>; inject gains when requested.</summary>
    private void RecordGrRead(nint cmd, VulkanQwen4ExpGrWeights w, VulkanDevice.Buffer src, VulkanDevice.Buffer dst, int tokens, bool inject,
                              string? loraStem = null, int loraLayer = -1)
    {
        int S = _streams, H = _hidden, row = S * H;
        long rowBytes = (long)row * 4;
        // #885: the residual -> scratch copy is folded into an out-of-place norm, and the inject projection (independent of the
        // low-rank chain, M = 4 rows so latency-bound) runs concurrently with the down projection instead of after the mix-mean.
        bool fast = _groupRmsOop is not null && GrFused;
        if (fast) GrFusedReads++;
        // #2239 prefill-B: at prefill rows the inject GEMM (M = S = 4 live rows of a 128-row coopmat tile, split-K + its own reduce) and the gains
        // pass fold into the norm, which reads every element of xn anyway. Decode / verify rows keep the path below byte for byte.
        bool normInject = fast && inject && !PerturbSkipInject && tokens >= GrNormInjectMinRows && GrNormInjectMinRows > 0 && _grNormInject is not null
                          && w.InjectQt == QuantizationType.Q8_0
                          // #2252: the fused kernel applies the inject-gain activation itself, so an adapted block_inject_weight (whose delta joins BEFORE that activation)
                          // takes the unfused read for this layer. InjectAfterActivation is the test mutant that keeps the fused kernel (delta after the activation).
                          && !(loraStem is not null && _core.Q4LoraMut != VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.InjectAfterActivation
                               && _core.Q4LoraTargets(loraLayer, loraStem + Qwen4ExpLoraSites.Inject));
        if (!normInject && fast && inject && loraStem is not null && tokens >= GrNormInjectMinRows && GrNormInjectMinRows > 0 && _grNormInject is not null
            && w.InjectQt == QuantizationType.Q8_0 && !PerturbSkipInject)
            GrNormInjectLoraBypasses++;
        if (normInject && GrRowBlock > 0 && tokens >= 2 * Math.Max(GrRowBlock, GrRowBlockMinRows)
            && (!GrBlockedLoraGuard || !GrSiteLoraTargeted(loraStem, loraLayer)))
        {
            RecordGrReadBlocked(cmd, w, src, dst, tokens, Math.Max(GrRowBlock, GrRowBlockMinRows));
            return;
        }
        if (normInject)
        {
            GrNormInjectReads++;
            _grNormInject!.Record(cmd, src, w.Norm, _xn, w.Inject!, _gains, tokens, S, H, _eps);
            KernelSupport.ComputeTransferFullBarrier(cmd);
            _core.Q4Stage("gr.grouprms");
        }
        else if (fast)
        {
            _groupRmsOop!.Record(cmd, src, w.Norm, _xn, tokens, S, H, _eps);
            KernelSupport.ComputeTransferFullBarrier(cmd);
            _core.Q4Stage("gr.grouprms");
        }
        else
        {
            VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, src, _xn, 0, 0, (ulong)(tokens * rowBytes));
            KernelSupport.ComputeTransferFullBarrier(cmd);
            _core.Q4Stage("gr.copy");
            _groupRms.Record(cmd, _xn, w.Norm, tokens, S, H, _eps);
            KernelSupport.ComputeTransferFullBarrier(cmd);
            _core.Q4Stage("gr.grouprms");
        }
        // fast path + inject: quantize xn once, then record the down GEMV and the (latency-bound, 4-row) inject GEMV with no barrier between them
        bool q8 = fast && tokens == 1 && w.DownQt == QuantizationType.Q8_0 && w.UpQt == QuantizationType.Q8_0;
        // #2239 D2: at one row the down and the inject are ONE F32-activation GEMV over both Q8_0 tensors (llama.cpp's m = 260 on the merged
        // hc_*_down_inject), with no Q8_1 quantise of xn; the up below quantizes its own input.
        bool pair = q8 && inject && !PerturbSkipInject && !normInject && GrDownInjectPairEnabled && w.Inject is not null && w.InjectQt == QuantizationType.Q8_0
                    && (row % 32) == 0 && _core.Q4RecordGrDownInjectPair(cmd, w.Down, w.Inject, _xn, _low, _gains, _lowRank, S, row);
        if (pair) GrDownInjectPairReads++;
        else
        {
            bool xqReady = q8 && _core.Q4PrepareQ8Row(cmd, _xn, row);
            // #2239: 2..8 rows quantize xn ONCE for both the down and the inject GEMV (each used to quantize the same rows again behind
            // two extra barriers); 1 row: the inject reuses the row the down's wide GEMV reads. Same Q8_1 bytes and kernels, so bit-identical.
            bool injectQ8 = fast && inject && w.InjectQt == QuantizationType.Q8_0;
            // Disjoint from normInject: the shared quantize serves 2..8 rows (SmallRowQ8), the fused norm+inject >= GrNormInjectMinRows (17); !normInject
            // keeps them disjoint even if DOTLLM_VK_Q4E_GR_NORM_INJECT_MIN is lowered into the small-row range. 9..16 rows take neither.
            bool xqMulti = !q8 && fast && GrShareQuant && !normInject && tokens >= 2 && w.DownQt == QuantizationType.Q8_0 && (!inject || injectQ8)
                && _core.Q4PrepareQ8Rows(cmd, _xn, row, tokens);
            if (xqMulti || (injectQ8 && xqReady && GrShareQuant)) GrSharedQuantReads++;
            if (GrSplitStages && (xqReady || xqMulti)) _core.Q4Stage("gr.down_quant");   // diagnostics only (#2239): attribute the quantize phase
            if (!(xqReady && _core.Q4RecordQ8Wide(cmd, kSplit: true, w.Down, _low, _lowRank, row)))
                _core.Q4RecordMatmul(cmd, w.Down, w.DownQt, _xn, _low, outputDim: _lowRank, inputDim: row, seqLen: tokens, xqReady: xqReady || xqMulti);
            if (GrSplitStages && fast && inject && !normInject)
            {
                // diagnostics only (#2239): the inject GEMV behind its own barrier, so the stage profile separates it from the down GEMV
                KernelSupport.ComputeTransferFullBarrier(cmd);
                _core.Q4Stage("gr.down_main");
            }
            // Inject GEMV: skipped when the fused norm already applied it (>= GrNormInjectMinRows, prefill-B); otherwise it reads the shared Q8_1 rows when xqMulti / xqReady quantized them.
            if (fast && inject && !PerturbSkipInject && !normInject) _core.Q4RecordMatmul(cmd, w.Inject!, w.InjectQt, _xn, _gains, outputDim: S, inputDim: row, seqLen: tokens,
                xqReady: injectQ8 && (xqMulti || (xqReady && GrShareQuant)));
        }
        KernelSupport.ComputeTransferFullBarrier(cmd);
        _core.Q4Stage("gr.down");
        // #2252: the adapter's deltas join the projection outputs where the CPU host's do. down: before the low-rank activation; inject (fast path: its GEMV ran with the down one): before the inject-gain activation.
        if (loraStem is not null)
        {
            _core.Q4RecordLora(cmd, loraLayer, loraStem + Qwen4ExpLoraSites.Down, _xn, _low, tokens, row, _lowRank);
            if (fast && inject) _core.Q4RecordLora(cmd, loraLayer, loraStem + Qwen4ExpLoraSites.Inject, _xn, _gains, tokens, row, S);
        }
        _gr.RecordActivateLowRank(cmd, _low, tokens * _lowRank, S);
        KernelSupport.ComputeTransferFullBarrier(cmd);
        _core.Q4Stage("gr.act");
        if (!(q8 && _lowRank % 32 == 0 && _core.Q4PrepareQ8Row(cmd, _low, _lowRank) && _core.Q4RecordQ8Wide(cmd, kSplit: false, w.Up, _mix, row, _lowRank)))
            _core.Q4RecordMatmul(cmd, w.Up, w.UpQt, _low, _mix, outputDim: row, inputDim: _lowRank, seqLen: tokens);
        KernelSupport.ComputeTransferFullBarrier(cmd);
        _core.Q4Stage("gr.up");
        if (loraStem is not null) _core.Q4RecordLora(cmd, loraLayer, loraStem + Qwen4ExpLoraSites.Up, _low, _mix, tokens, _lowRank, row);   // before the mix-and-mean
        _gr.RecordMixMean(cmd, dst, _mix, _xn, tokens, S, H);
        if (inject && fast && !normInject) _gr.RecordInjectGains(cmd, _gains, tokens, S);   // independent of the mix-mean: same barrier slot
        KernelSupport.ComputeTransferFullBarrier(cmd);
        _core.Q4Stage("gr.mixmean");
        if (inject && !fast)
        {
            _core.Q4RecordMatmul(cmd, w.Inject!, w.InjectQt, _xn, _gains, outputDim: S, inputDim: row, seqLen: tokens);
            KernelSupport.ComputeTransferFullBarrier(cmd);
            _core.Q4Stage("gr.inject_mm");
            if (loraStem is not null) _core.Q4RecordLora(cmd, loraLayer, loraStem + Qwen4ExpLoraSites.Inject, _xn, _gains, tokens, row, S);
            _gr.RecordInjectGains(cmd, _gains, tokens, S);
            KernelSupport.ComputeTransferFullBarrier(cmd);
            _core.Q4Stage("gr.inject_gains");
        }
    }

    /// <summary>
    /// #2239 P2: the prefill GR read (fused norm + inject -> down -> act -> up -> mix-mean) run in row blocks. Every stage is per-row independent, so
    /// each block's chain runs to completion on the FRONT rows of <c>_xn</c> / <c>_low</c> / <c>_mix</c> (block-local scratch that stays cache-resident
    /// between the stages; the same buffer handles as the unblocked read, so no new descriptor sets) while the norm reads <paramref name="src"/> and
    /// writes the gains at the block's rows and the mix-mean writes <paramref name="dst"/> at them. The MoE, scan and attention stay at full rows.
    /// Only reached when the whole read takes the fused norm + inject arm; a short tail folds into the previous block, so every block keeps the
    /// unblocked read's GEMM family (no block drops to the small-row GEMVs). Per row the arithmetic is the unblocked read's, except the gr.down split-K
    /// count, which <see cref="Kernels.CoopmatSplitK.ChooseSplits"/> takes from the rows of the call: equal at <c>tokens</c> &lt;= 512, different above.
    /// </summary>
    private void RecordGrReadBlocked(nint cmd, VulkanQwen4ExpGrWeights w, VulkanDevice.Buffer src, VulkanDevice.Buffer dst, int tokens, int block)
    {
        int S = _streams, H = _hidden, row = S * H;
        GrNormInjectReads++;
        GrBlockedReads++;
        for (int r0 = 0; r0 < tokens;)
        {
            int n = Math.Min(block, tokens - r0);
            if (tokens - r0 - n < GrRowBlockMinRows) n = tokens - r0;   // fold a short tail into this block
            _grNormInject!.Record(cmd, src, w.Norm, _xn, w.Inject!, _gains, n, S, H, _eps, rowOffset: r0);
            KernelSupport.ComputeTransferFullBarrier(cmd);
            _core.Q4Stage("gr.grouprms");
            _core.Q4RecordMatmul(cmd, w.Down, w.DownQt, _xn, _low, outputDim: _lowRank, inputDim: row, seqLen: n);
            KernelSupport.ComputeTransferFullBarrier(cmd);
            _core.Q4Stage("gr.down");
            _gr.RecordActivateLowRank(cmd, _low, n * _lowRank, S);
            KernelSupport.ComputeTransferFullBarrier(cmd);
            _core.Q4Stage("gr.act");
            _core.Q4RecordMatmul(cmd, w.Up, w.UpQt, _low, _mix, outputDim: row, inputDim: _lowRank, seqLen: n);
            KernelSupport.ComputeTransferFullBarrier(cmd);
            _core.Q4Stage("gr.up");
            _gr.RecordMixMean(cmd, dst, _mix, _xn, n, S, H, rowOffset: r0);
            KernelSupport.ComputeTransferFullBarrier(cmd);   // also orders this block's reads of _xn / _mix before the next block's writes
            _core.Q4Stage("gr.mixmean");
            GrRowBlocks++;
            r0 += n;
        }
    }

    /// <summary>
    /// #2239 P2: rows per block of a prefill gated-residual read (<see cref="RecordGrReadBlocked"/>); 0 = unblocked. Blocking starts at forwards of
    /// two blocks; values below <see cref="GrRowBlockMinRows"/> are raised to it. Default 256: the in-process sweep over 7 processes put 256 ahead
    /// of 64 (-8%), 128 (noisy, ~0 to +4%) and 512 (+0..2% at pp2048); smaller blocks underfill the M = 256 gr.down GEMM. Bit-identical to the
    /// unblocked read up to 512 rows (measured on the real file); above, the gr.down split-K count follows the block's rows. <c>DOTLLM_VK_Q4E_GR_BLOCK</c> at startup (0 = off)
    /// or setting this per call (A/B).
    /// </summary>
    public static int GrRowBlock { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_GR_BLOCK"), out int grb) && grb >= 0 ? grb : 256;

    /// <summary>Smallest GR row block (and smallest folded tail): keeps every block's GEMMs on the coopmat family the unblocked read uses.</summary>
    internal const int GrRowBlockMinRows = 32;

    /// <summary>
    /// #2239 P2 x #2258: true when a LoRA adapter targets the down, up or inject projection of this gated-residual site. The row-blocked read does
    /// not hook those sites (the unblocked read does, via <c>Q4RecordLora</c>), so such a read falls back to the unblocked path rather than dropping the delta.
    /// </summary>
    private bool GrSiteLoraTargeted(string? loraStem, int loraLayer)
    {
        if (loraStem is null) return false;
        bool t = _core.Q4LoraTargets(loraLayer, loraStem + Qwen4ExpLoraSites.Down)
              || _core.Q4LoraTargets(loraLayer, loraStem + Qwen4ExpLoraSites.Up)
              || _core.Q4LoraTargets(loraLayer, loraStem + Qwen4ExpLoraSites.Inject);
        if (t) GrBlockedLoraFallbacks++;
        return t;
    }

    /// <summary>Test mutant switch (#2239 P2): false removes the LoRA fallback so the blocked read silently drops adapter deltas. Always true in production.</summary>
    internal static bool GrBlockedLoraGuard { get; set; } = true;

    /// <summary>Test hook (#2239 P2): gated-residual reads that would have been row-blocked but fell back to the unblocked read because a LoRA targets the site.</summary>
    internal long GrBlockedLoraFallbacks { get; private set; }

    /// <summary>Test hook (#2239 P2): gated-residual reads recorded in row blocks.</summary>
    internal long GrBlockedReads { get; private set; }

    /// <summary>Test hook (#2239 P2): row blocks recorded by the blocked gated-residual reads.</summary>
    internal long GrRowBlocks { get; private set; }

    /// <summary>
    /// #2239 D2: one-row gated-residual reads run the low-rank down and the inject projection as ONE F32-activation Q8_0 GEMV (no Q8_1 quantise of xn).
    /// On by default; <c>DOTLLM_VK_Q4E_GR_DOWN_INJECT_PAIR=0</c> at startup or setting this per call (A/B) restores the quantise + two GEMVs.
    /// </summary>
    public static bool GrDownInjectPairEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_GR_DOWN_INJECT_PAIR") != "0";

    /// <summary>Test hook (#2239 D2): gated-residual reads recorded on the paired down + inject GEMV.</summary>
    internal long GrDownInjectPairReads { get; private set; }

    /// <summary>
    /// Gated-residual reads fold the residual copy into an out-of-place group norm and overlap the inject projection with the low-rank
    /// chain (#885). Bit-identical to the unfused sequence. On by default; <c>DOTLLM_VK_Q4E_GR_FUSED=0</c> (or setting this) restores it.
    /// </summary>
    public static bool GrFused { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_GR_FUSED") != "0";

    /// <summary>
    /// Start paging the n-gram table rows of a chunk in at the top of the forward (#822) and, for MTP, while the draft steps run. On by default;
    /// <c>DOTLLM_VK_Q4E_PREFETCH=0</c> turns it off at startup (A/B diagnostic - it never changes a result, only when the table pages become resident).
    /// </summary>
    public static bool NgramPrefetch { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_PREFETCH") != "0";

    /// <summary>
    /// #2239 V4: split submissions a long prefill keeps in flight at a half-layer boundary (0 = the old submit-and-wait split). Default 3;
    /// <c>DOTLLM_VK_Q4E_SPLIT_DEPTH</c> at startup or setting this per call (A/B). Bit-identical either way: same queue, same barriers.
    /// </summary>
    public static int PipelinedSplitDepth { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_SPLIT_DEPTH"), out int sd) && sd >= 0 ? sd : 3;

    /// <summary>
    /// #2239 V4: with pipelined splits, how many row-halves one submission may carry: a forward of T rows submits every
    /// <c>max(1, PipelinedSplitRows / T)</c> half layers (0 = every half layer). Bounds the per-submission GPU time (watchdog) by work, not by layer count.
    /// <c>DOTLLM_VK_Q4E_SPLIT_ROWS</c> at startup or setting this per call (A/B).
    /// </summary>
    public static int PipelinedSplitRows { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_SPLIT_ROWS"), out int sr) && sr >= 0 ? sr : 0;

    /// <summary>
    /// #2239 prefill-B: smallest row count whose gated-residual reads fold the inject projection and its gains into the group norm
    /// (<see cref="Qwen4ExpGrNormInjectKernel"/>; F32 inject in place of the F16-staged coopmat GEMM, so not bit-identical). Default 17 (the forwards
    /// that also split per half layer); 0 = never. <c>DOTLLM_VK_Q4E_GR_NORM_INJECT_MIN</c> at startup or setting this per call (A/B).
    /// </summary>
    public static int GrNormInjectMinRows { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_GR_NORM_INJECT_MIN"), out int nim) && nim >= 0 ? nim : 17;

    /// <summary>Test hook (#2239 prefill-B): gated-residual reads recorded on the fused norm + inject kernel.</summary>
    internal long GrNormInjectReads { get; private set; }

    /// <summary>Test hook (#2252): gated-residual reads that would have taken the fused norm + inject kernel but took the unfused read because the adapter targets their inject site.</summary>
    internal long GrNormInjectLoraBypasses { get; private set; }

    /// <summary>Perturbation (#2239 V4, timing attribution only - outputs are garbage): skip the 4-row inject GEMM of every gated-residual read.</summary>
    internal static bool PerturbSkipInject { get; set; }

    /// <summary>
    /// Diagnostic (#2239 split-gap): trace every submission of each forward (host record / submit / ring-wait times against GPU start/end
    /// timestamps on a calibrated clock). Off by default; read the result with <see cref="TakeSplitTraceReport"/>.
    /// </summary>
    public static bool SplitTraceEnabled
    {
        get => _splitTraceEnabled;
        set { _splitTraceEnabled = value; VulkanDevice.SubmitContext.DiagTiming = value; }   // the submit path reads the host clock only while tracing
    }
    private static bool _splitTraceEnabled;

    /// <summary>Test hook (#2257): per-forward submission cap of the split trace; a forward with more submissions reports an OVERFLOW line. Read when the trace is created.</summary>
    internal static int SplitTraceMaxSubmissions { get; set; } = Qwen4ExpSplitTrace.DefaultMaxSubmissions;

    private bool _splitTraceRefused;

    /// <summary>Test hook (#2257): the trace object, or null when tracing never ran on this model (no object, no query pool).</summary>
    internal Qwen4ExpSplitTrace? SplitTraceForTest => _splitTrace;

    private Qwen4ExpSplitTrace? _splitTrace;
    private Qwen4ExpSplitTrace? _traceActive;

    /// <summary>Formats and clears the split-trace rows accumulated while <see cref="SplitTraceEnabled"/> was on.</summary>
    public string TakeSplitTraceReport() => _splitTrace?.TakeReport() ?? "split trace: not enabled";

    /// <summary>Test hook (#2239 V4): called after every pipelined split with the running split count; a test throws from it to abort a forward mid-recording with submissions in flight.</summary>
    internal static Action<long>? SplitFaultHook { get; set; }

    /// <summary>Test hook (#2239 V4): pipelined split submissions not yet retired.</summary>
    internal int InFlightSplits => _core.Q4Submit.InFlightSplits;

    /// <summary>Test hook (#2239 V4): times a forward found submissions left in flight by an aborted one and drained them.</summary>
    internal long OrphanDrains => _core.Q4Submit.OrphanDrains;

    /// <summary>Test hook (#2239 V4): half-layer boundaries recorded as pipelined (no-wait) splits.</summary>
    public long PipelinedHalfSplits { get; private set; }

    /// <summary>
    /// #2239 P6: when the caller asked for last-row logits only, the last layer's post-token-mixer half (gated-residual write, FFN read, MoE, write)
    /// runs on that one row instead of all T (llama.cpp's <c>inp_out_ids</c> pruning). On by default; <c>DOTLLM_VK_Q4E_LASTROW=0</c> at startup or
    /// setting this per call (A/B) restores the full-row path. Read at the top of every forward.
    /// </summary>
    public static bool LastLayerPrune { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_LASTROW") != "0";

    /// <summary>Test hook (#2239 P6): forwards whose last layer ran on one row.</summary>
    public long LastLayerPrunedForwards { get; private set; }

    private static int SplitHalvesAbove =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_SPLIT_ABOVE"), out int sa) && sa >= 1 ? sa : 16;

    /// <summary>Diagnostic (#876): forwards longer than this many rows split each half-layer into its own submission (default 16).</summary>
    public static int SplitAbove { get => SplitHalvesAbove; set => SplitHalvesAbove = value; }

    /// <summary>Diagnostic (#876): smallest token count that takes the expert-grouped coopmat MoE path (default 16).</summary>
    public int MoeGroupedMinTokens
    {
        get => _core.GroupedMinTokens;
        set => _core.GroupedMinTokens = value;
    }

    /// <summary>
    /// Single-token decode uses the multi-row routed-MoE MMVQs (#885; 56.7 -> 52.5 ms per 1-row forward on UD-Q4_K_XL). On by default;
    /// <c>DOTLLM_VK_Q4E_DECODE_MR=0</c> at startup (or setting this) restores the one-row kernels. Read at the top of every forward.
    /// </summary>
    public static bool DecodeMoeMr { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_DECODE_MR") != "0";

    /// <summary>Diagnostic (#876): smallest token count that uses the multi-row routed-MoE MMVQ variants (0 = never; default 2).</summary>
    public static int MoeMultiRowMinRows
    {
        get => VulkanQwen3MoeHybridTransformerModel.MoeMrMinRows;
        set => VulkanQwen3MoeHybridTransformerModel.MoeMrMinRows = value;
    }

    private VulkanDevice.Buffer? _headIn, _headLogits;

    private ArgMaxRowsF32Kernel? _argMax;
    private VulkanDevice.Buffer? _argIds;
    private bool _argMaxProbed;

    /// <summary>The device argmax kernel and its 32-slot host-readback id buffer, created on first use; null when the SPIR-V is missing.</summary>
    private ArgMaxRowsF32Kernel? EnsureArgMax()
    {
        if (!_argMaxProbed)
        {
            _argMaxProbed = true;
            _argMax = _spvDir is null ? null : ArgMaxRowsF32Kernel.TryCreate(_device, _spvDir);
            if (_argMax is not null) _argIds = _device.AllocateHostReadback(32 * sizeof(uint));
        }
        return _argMax;
    }

    /// <summary>Copies the first <c>ids.Length</c> device argmax results to <paramref name="ids"/>.</summary>
    private void DownloadIds(Span<int> ids)
    {
        Span<float> raw = stackalloc float[ids.Length];
        _device.Download(_argIds!, raw);
        System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(raw).CopyTo(ids);
    }

    /// <summary>Test hook: device argmax dispatches.</summary>
    internal long DeviceArgMaxDispatches => _argMax?.RecordCount ?? 0;

    private void EnsureHeadChunk(int rows)
    {
        if (_headIn is not null) return;
        _headIn = _device.AllocateDeviceLocal((long)rows * _hidden * 4);
        // Host-readback on purpose: a device-local-only buffer is read back through a freshly allocated staging buffer on every call, which cost
        // ~25 ms per 5-row verify (measured, #820); a host-visible one is mapped directly, like the core's 1-row logits buffer.
        _headLogits = _device.AllocateHostReadback((long)rows * _vocab * 4);
    }

    // ───────────────────────────── lifetime ─────────────────────────────

    /// <inheritdoc/>
    public void Dispose()
    {
        _gumbelHostDrawer?.Dispose();
        if (_disposed) return;
        _disposed = true;
        _mtp?.Dispose();
        _ple?.Prefetcher?.Dispose();
        _ple?.Dispose();   // the branch's private PLE host pool (#2239)
        _pleGpu?.Dispose();
        _pleDev?.Dispose();
        _splitTrace?.Dispose();
        _defaultState.Dispose();
        foreach (var m in _moe) m.Dispose();
        _tier?.Dispose();
        _edge0Pack?.Dispose();
        _edge0Ple?.Dispose();
        foreach (var g in _attnGr) g.Dispose();
        foreach (var g in _ffnGr) g.Dispose();
        _headGr.Dispose();
        _res?.Dispose(); _xn?.Dispose(); _low?.Dispose(); _mix?.Dispose(); _gains?.Dispose(); _headRes?.Dispose();
        _headIn?.Dispose(); _headLogits?.Dispose();
        _replay?.Dispose();
        Interlocked.Exchange(ref _spareGdnCheckpoint, null)?.Dispose();
        Interlocked.Exchange(ref _sparePleHistCheckpoint, null)?.Dispose();
        _gr.Dispose(); _groupRms.Dispose(); _groupRmsOop?.Dispose(); _grNormInject?.Dispose(); _sigmoidGate.Dispose();
        _core.Q4AttentionHook = null;
        _qsa.Dispose();
        _embStage?.Dispose();
        _embStageAbsorb?.Dispose();
        _argMax?.Dispose();
        _argIds?.Dispose();
        foreach (var d in _draftLm.Values) d.W.Dispose();
        foreach (var b in _retiredStages) b.Dispose();
        _core.Dispose();
        foreach (nint p in _owned) NativeMemory.AlignedFree((void*)p);
        _owned.Clear();
        if (_hostOnlyTable is { } h) VulkanWeightImportPolicy.UnregisterHostOnly(h.Ptr);
        GC.SuppressFinalize(this);
    }
}
