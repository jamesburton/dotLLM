using DotLLM.Core.Configuration;
using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;

namespace DotLLM.Vulkan;

// Per-sequence state of the nemochonk Vulkan host (#2571). A sequence is a pair: a KV handle (F16 K / V / indexer-key caches of the attention layers + the
// token count) and a recurrent state (F32 conv carry + SSM state of the SSM layers). Both keep the host's existing storage formats; nothing new is FP32.
// The scheduler threads the pair through ForwardBatch; the host swaps it into the layers' active binding under one lock per forward (see Bind).
public sealed unsafe partial class VulkanNemoChonkTransformerModel
{
    /// <summary>The K / V / indexer-key buffers of one sequence (by layer index; null on SSM layers) and its token count.</summary>
    internal sealed class KvSet
    {
        public VulkanDevice.Buffer?[] K = [], V = [], IK = [];
        public int Capacity, Length;
        /// <summary>The longest this sequence may grow to (its handle's max length; 0 = the model's served context).</summary>
        public int MaxLen;
        public void Init(int layers) { K = new VulkanDevice.Buffer?[layers]; V = new VulkanDevice.Buffer?[layers]; IK = new VulkanDevice.Buffer?[layers]; }
        public long Bytes { get { long b = 0; for (int i = 0; i < K.Length; i++) b += (K[i]?.Size ?? 0) + (V[i]?.Size ?? 0) + (IK[i]?.Size ?? 0); return b; } }
    }

    /// <summary>The F32 conv carry and SSM state of one sequence (by layer index; null on attention layers), the tokens folded into them, and its adapter pin.</summary>
    internal sealed class RecSet
    {
        public VulkanDevice.Buffer?[] Conv = [], Ssm = [];
        public int Consumed;
        public readonly RecurrentAdapterBinding Binding = new();
        public void Init(int layers) { Conv = new VulkanDevice.Buffer?[layers]; Ssm = new VulkanDevice.Buffer?[layers]; }
        public long Bytes { get { long b = 0; for (int i = 0; i < Conv.Length; i++) b += (Conv[i]?.Size ?? 0) + (Ssm[i]?.Size ?? 0); return b; } }
    }

    // DOTLLM_NEMOCHONK_VK_SEQ_TIMING=1 logs the per-request setup costs (#2571 first-token regression): CreateSequenceState and a sequence's first KV growth.
    private static readonly bool s_seqTiming = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_SEQ_TIMING") == "1";
    private static void SeqTiming(string what, long t0)
    {
        if (s_seqTiming) Console.Error.WriteLine($"[nemochonk seq] {what}: {(System.Diagnostics.Stopwatch.GetTimestamp() - t0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F1} ms");
    }

    private int _nativeCtx;

    /// <inheritdoc/>
    public int NativeMaxSequenceLength => _nativeCtx;

    /// <summary>
    /// Lowers the served context window (<c>--ctx-size</c>). Every stream is bounded by it: a KV growth stops at it (<see cref="GrowKv"/>), a position or prompt past it is refused, and the
    /// scheduler's slot count is sized from the same figure (<see cref="AdmissibleSequences"/> / <see cref="SequenceStateBytes"/> read <see cref="Config"/>).
    /// </summary>
    public void LimitContextLength(int maxSequenceLength)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maxSequenceLength, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(maxSequenceLength, _nativeCtx);
        lock (_fwdLock) Config = Config with { MaxSequenceLength = maxSequenceLength };
    }

    /// <summary>Test seam: grows a handle's KV to hold <paramref name="needed"/> tokens, returning its capacity.</summary>
    internal int GrowForTest(IKvCache handle, int needed)
    {
        var h = (NemoChonkVkKvCache)handle;
        lock (_fwdLock) { GrowKv(h.Set, needed); return h.Set.Capacity; }
    }

    private long ConvStateBytes => (long)(_n.SsmConvKernel - 1) * _C * 4;
    private long SsmStateBytes => (long)_hs * _vv * _d * 4;

    /// <summary>Makes <paramref name="kv"/> and <paramref name="rec"/> the layers' active binding (the caller holds <see cref="_fwdLock"/>).</summary>
    private void Bind(KvSet kv, RecSet rec)
    {
        _curKv = kv; _curRec = rec;
        foreach (var l in _layers)
        {
            int i = l.Index;
            l.ConvState = rec.Conv[i]; l.SsmState = rec.Ssm[i];
            l.KCache = kv.K[i]; l.VCache = kv.V[i]; l.IKCache = kv.IK[i];
        }
        if (kv.Capacity > 0) EnsureIndexerKeys(kv.Capacity);   // the key scratch's stride follows the bound sequence's capacity
    }

    /// <summary>Bytes a sequence holds when its context is <paramref name="ctxTokens"/> tokens: the F32 recurrent state plus the F16 K / V / indexer-key caches of the attention layers.</summary>
    public long SequenceStateBytes(int ctxTokens)
    {
        static long R16(long b) => (b + 15) & ~15L;
        int ctx = Math.Min(Math.Max(1, ctxTokens), Config.MaxSequenceLength);
        int attn = _layers.Count(l => !l.IsSsm), ssm = _layers.Length - attn;
        return ssm * (ConvStateBytes + SsmStateBytes) + attn * (2 * R16((long)ctx * _hd * 2) + R16((long)ctx * _id * 2));
    }

    // Device-memory admission (#2571): ONE policy for the slot count (AdmissibleSequences), a new sequence's recurrent state and every K/V growth, so they cannot disagree.
    //  - a reading: a request is admitted when its bytes fit in (free - reserve), free = usable capacity - live device bytes - other processes' bytes;
    //  - no reading: one slot, and the allocation is the check (as before the per-sequence state: a model-owned growth was never pre-admitted).
    // The other-process figure is a PDH query (tens of ms): it is cached for a few seconds, never read inside a batched step.
    private long _otherBytes, _otherStamp;
    private const long OtherPressureTtlMs = 5000;

    /// <summary>Test seam: replaces the free-bytes reading (null return = no reading).</summary>
    internal Func<long?>? FreeBytesProbe { get; set; }

    private long? FreeDeviceBytes()
    {
        if (FreeBytesProbe is { } probe) return probe();
        try
        {
            long usable = VulkanMemoryCapacity.UsableCapacityBytes(_device.ResidentCapacityBytes(), GC.GetGCMemoryInfo().TotalAvailableMemoryBytes, _device.PhysicalDeviceTypeValue);
            long now = System.Diagnostics.Stopwatch.GetTimestamp();
            if (_otherStamp == 0 || (now - _otherStamp) * 1000 / System.Diagnostics.Stopwatch.Frequency > OtherPressureTtlMs)
            {
                _otherBytes = _device.ReadOtherProcessPressure()?.OtherBytes ?? 0;
                _otherStamp = now;
            }
            return usable - _device.ResidentLiveBytes() - _otherBytes;
        }
        catch (Exception e) when (e is not OutOfMemoryException) { return null; }
    }

    private static long ReserveBytes() => DotLLM.Core.Configuration.DeviceMemoryBudget.ResolveReserveBytes(Environment.GetEnvironmentVariable(DotLLM.Core.Configuration.DeviceMemoryBudget.ReserveEnvVar));

    /// <summary>Admits <paramref name="bytes"/> of new device buffers (see the policy above). Never spills.</summary>
    private bool AdmitBytes(long bytes)
    {
        if (VulkanKvCache.GrowthAdmissionOverride is { } admit) return admit(_device, bytes);
        if (string.Equals(Environment.GetEnvironmentVariable("DOTLLM_VK_ALLOW_OVERCOMMIT"), "1", StringComparison.Ordinal)) return true;
        if (FreeDeviceBytes() is not long free) return true;   // no reading: the allocation is the check
        return bytes <= free - ReserveBytes();
    }

    /// <summary>
    /// How many sequences the device can hold at <paramref name="ctxTokens"/> of context each, admitted against the free device bytes (never spilling, #2571), capped at
    /// <paramref name="cap"/>. At least 1. With no free-bytes reading: 1 (and <see cref="AdmitBytes"/> then admits, the allocation being the check).
    /// </summary>
    public int AdmissibleSequences(int ctxTokens, int cap)
    {
        long per = SequenceStateBytes(ctxTokens);
        if (FreeDeviceBytes() is not long free) return 1;
        return (int)Math.Clamp((free - ReserveBytes()) / Math.Max(1, per), 1, Math.Max(1, cap));
    }

    /// <summary>Test seam: the device buffers a sequence holds right now.</summary>
    internal static long HeldBytes(IKvCache? kv, IRecurrentSequenceState? st)
        => (kv is NemoChonkVkKvCache k ? k.Set.Bytes : 0) + (st is NemoChonkVkSequenceState s ? s.Set.Bytes : 0);

    /// <inheritdoc/>
    public bool SupportsThreadedSequenceState => true;

    /// <summary>The tokens one forward submission takes (<c>MaxChunk</c>): a longer prompt is already split here internally, so a scheduler chunk of this size changes nothing numerically (#2575).</summary>
    public int PreferredPrefillChunkTokens => _chunk;

    /// <inheritdoc/>
    public bool SupportsSchedulerChunkedPrefill => true;

    /// <inheritdoc/>
    public IRecurrentSequenceState? CreateSequenceState() => CreateSequenceStateCore();

    // Released (KV set, recurrent state) pairs are kept for the next request instead of freed and reallocated (64 state buffers + 24 K/V buffers, each with its own zero-fill
    // submit, were ~250 ms per request, #2571). At most PoolMax of each: the slot count already counted them. The recurrent state is re-zeroed on reuse.
    private readonly Stack<KvSet> _kvPool = new();
    private readonly Stack<RecSet> _recPool = new();
    internal const int PoolMax = 8;

    /// <summary>Test seam: pooled (KV, state) sets held right now.</summary>
    internal (int Kv, int Rec) PooledSets { get { lock (_fwdLock) return (_kvPool.Count, _recPool.Count); } }

    /// <summary>Zeroes a recurrent set in two submits (conv buffers, SSM buffers) and resets its consumed count and adapter pin.</summary>
    private void ZeroRec(RecSet set)
    {
        var conv = new List<VulkanDevice.Buffer>(); var ssm = new List<VulkanDevice.Buffer>();
        foreach (var b in set.Conv) if (b is not null) conv.Add(b);
        foreach (var b in set.Ssm) if (b is not null) ssm.Add(b);
        if (conv.Count > 0) _device.FillBufferRangesSynchronous(conv.ToArray(), 0, (ulong)ConvStateBytes, 0);
        if (ssm.Count > 0) _device.FillBufferRangesSynchronous(ssm.ToArray(), 0, (ulong)SsmStateBytes, 0);
        set.Consumed = 0; set.Binding.Reset();
    }

    /// <summary>Allocates (or reuses a pooled) zeroed recurrent state: conv carry + SSM state of every SSM layer, 30 MiB on Mistral 5 Nano, admitted against the free device bytes.</summary>
    internal NemoChonkVkSequenceState CreateSequenceStateCore()
    {
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        lock (_fwdLock)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(VulkanNemoChonkTransformerModel));
            int ssm = _layers.Count(l => l.IsSsm);
            if (_recPool.Count > 0)
            {
                var pooled = _recPool.Pop();
                if (Mutant == NemoChonkVkMutant.SeqPoolSkipRezero) { pooled.Consumed = 0; pooled.Binding.Reset(); } else ZeroRec(pooled);
                SeqTiming("CreateSequenceState (pooled)", t0);
                return new NemoChonkVkSequenceState(this, pooled, ssm);
            }
            long bytes = ssm * (ConvStateBytes + SsmStateBytes);
            if (!AdmitBytes(bytes))
                throw new InvalidOperationException($"nemochonk: the device has no room for another sequence's recurrent state ({bytes / 1048576} MiB); it does not spill.");
            var set = new RecSet(); set.Init(_layers.Length);
            try
            {
                foreach (var l in _layers)
                {
                    if (!l.IsSsm) continue;
                    set.Conv[l.Index] = _device.AllocateDeviceLocal(ConvStateBytes);
                    set.Ssm[l.Index] = _device.AllocateDeviceLocal(SsmStateBytes);
                }
                ZeroRec(set);
            }
            catch { FreeRec(set); throw; }
            SeqTiming("CreateSequenceState", t0);
            return new NemoChonkVkSequenceState(this, set, ssm);
        }
    }

    /// <summary>Engine-facing KV handle: one sequence's K / V / indexer-key caches, allocated on first use and grown on demand.</summary>
    /// <param name="maxLength">Requested capacity (informational).</param>
    public IKvCache CreateKvCacheHandle(int maxLength)
    {
        int max = Math.Max(1, Math.Min(maxLength, Config.MaxSequenceLength));
        KvSet set;
        lock (_fwdLock)
        {
            if (_kvPool.Count > 0) { set = _kvPool.Pop(); set.Length = 0; }
            else { set = new KvSet(); set.Init(_layers.Length); }
        }
        set.MaxLen = max;
        return new NemoChonkVkKvCache(this, set, max);
    }

    private void FreeKv(KvSet kv)
    {
        foreach (var b in kv.K) b?.Dispose();
        foreach (var b in kv.V) b?.Dispose();
        foreach (var b in kv.IK) b?.Dispose();
        kv.Init(_layers.Length); kv.Capacity = 0; kv.Length = 0;
    }

    private void FreeRec(RecSet rec)
    {
        foreach (var b in rec.Conv) b?.Dispose();
        foreach (var b in rec.Ssm) b?.Dispose();
        rec.Init(_layers.Length);
    }

    /// <summary>Called after a sequence's buffers were freed: cached descriptor sets keyed by their (now reusable) handles must go (the aliasing trap).</summary>
    private void AfterFree()
    {
        if (_curKv is not null) { foreach (var l in _layers) { l.ConvState = null; l.SsmState = null; l.KCache = null; l.VCache = null; l.IKCache = null; } _curKv = null!; _curRec = null!; }
        InvalidateDescriptorCaches();
    }

    internal void ReleaseKv(NemoChonkVkKvCache h)
    {
        lock (_fwdLock)
        {
            if (!_disposed && h.Set.Capacity > 0 && _kvPool.Count < PoolMax) { h.Set.Length = 0; _kvPool.Push(h.Set); return; }   // kept: no free, no descriptor-cache flush
            FreeKv(h.Set); if (!_disposed) AfterFree();
        }
    }

    internal void ReleaseRec(NemoChonkVkSequenceState s)
    {
        lock (_fwdLock)
        {
            if (!_disposed && _recPool.Count < PoolMax) { _recPool.Push(s.Set); return; }   // re-zeroed when taken
            FreeRec(s.Set); if (!_disposed) AfterFree();
        }
    }

    internal void ResetRec(NemoChonkVkSequenceState s)
    {
        lock (_fwdLock) ZeroRec(s.Set);
    }

    private void DisposePools()
    {
        while (_kvPool.Count > 0) FreeKv(_kvPool.Pop());
        while (_recPool.Count > 0) FreeRec(_recPool.Pop());
    }

    /// <summary>Forward on a caller-threaded sequence state (the typed overload the scheduler's request slot reaches through <see cref="ForwardBatch"/>).</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ISsmState? ssmState)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false, kvCache: kvCache, ssmState: ssmState);

    // DOTLLM_NEMOCHONK_VK_BATCH_DECODE: unset = auto (batched decode when every projection a batched row goes through is a kernel variant proven bit-identical between batched and
    // single-row forwards, per-row forwards otherwise); 1 forces the batched forward on (not bit-identical to solo for K-quant / IQ dense projections); 0 runs every scheduled decode
    // row as its own forward (the #2571 stage-1 interleaving) everywhere.
    private bool? _batchDecode;

    /// <summary>Weight types whose batched (multi-column) GEMV is proven bit-identical to the single-row kernel: F32 and Q8_0 (tiny fixtures and the real model). K-quant, IQ and BF16 variants are not.</summary>
    private static bool BatchBitIdentical(QuantizationType qt) => qt is QuantizationType.F32 or QuantizationType.Q8_0;

    /// <summary>The first dense projection (a name and its type) whose batched kernel is not proven bit-identical to the single-row one; null when every one is.</summary>
    internal (string Name, QuantizationType Type)? FirstNonBatchIdenticalProjection()
    {
        foreach (var l in _layers)
        {
            (string, Mat?)[] mats = [("attn_q", l.Q), ("attn_k", l.K), ("attn_v", l.V), ("attn_out", l.Out), ("gate", l.Gate), ("alpha", l.Alpha), ("beta", l.Beta), ("idx_q", l.IdxQ), ("idx_k", l.IdxK),
                ("idx_proj", l.IdxProj), ("ffn_up", l.Up), ("ffn_down", l.Down), ("latent_down", l.LatentDown), ("latent_up", l.LatentUp), ("shared_up", l.SharedUp), ("shared_down", l.SharedDown)];
            foreach (var (n, m) in mats)
                if (m is not null && !BatchBitIdentical(m.Qt) && (Mutant != NemoChonkVkMutant.SeqAutoTreatAllIdentical)) return ($"blk.{l.Index}.{n}", m.Qt);
        }
        if (!BatchBitIdentical(_output.Qt) && Mutant != NemoChonkVkMutant.SeqAutoTreatAllIdentical) return ("output", _output.Qt);
        return null;
    }

    /// <summary>One line on how the batched decode forward was decided at load (null when it is on by default): see <c>DOTLLM_NEMOCHONK_VK_BATCH_DECODE</c>.</summary>
    public string? BatchDecodeDecision
    {
        get
        {
            string? env = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_DECODE");
            var bad = FirstNonBatchIdenticalProjection();
            if (env == "0") return "batched decode OFF (DOTLLM_NEMOCHONK_VK_BATCH_DECODE=0): every scheduled decode row runs as its own forward.";
            if (bad is { } b)
                return env == "1"
                    ? $"batched decode FORCED ON (DOTLLM_NEMOCHONK_VK_BATCH_DECODE=1) although {b.Name} is {b.Type}: its batched kernel is not bit-identical to the single-row one (KL about 5e-5 vs solo on the mixed-quant test file), so a stream's text can depend on server load."
                    : $"batched decode OFF by default: {b.Name} is {b.Type}, whose batched kernel is not bit-identical to the single-row one, so concurrent streams run per-row forwards (interleaved, identical to running alone, no batching gain). DOTLLM_NEMOCHONK_VK_BATCH_DECODE=1 forces batching (KL about 5e-5 vs solo, not bit-identical).";
            return null;
        }
    }

    /// <summary>DOTLLM_NEMOCHONK_VK_BATCH_DECODE: unset = auto (batched decode only when every dense projection's batched kernel is proven bit-identical to the single-row one: F32 / Q8_0; K-quant, IQ and BF16 files run per-row forwards); 1 forces batching (not bit-identical to solo on K-quant / IQ dense projections, KL about 5e-5); 0 = per-row forwards everywhere. Also a per-instance test seam.</summary>
    internal bool BatchDecode
    {
        get => _batchDecode ??= Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_DECODE") switch { "0" => false, "1" => true, _ => FirstNonBatchIdenticalProjection() is null };
        set => _batchDecode = value;
    }

    /// <summary>Test hook (#2571): batched decode forwards run since construction, and the rows they carried.</summary>
    internal long BatchedForwards { get; private set; }
    internal long BatchedRows { get; private set; }

    /// <summary>Most decode rows one batched forward takes: the small-row kernels (split router, split indexer, four-wave attention) stop at 8 rows.</summary>
    internal const int BatchDecodeMaxRows = 8;

    /// <summary>Whether a run of decode rows may share one batched forward: the small-row kernels' row limit, and the activation scratch (sized from the prefill chunk).</summary>
    private int BatchRowLimit => Math.Min(BatchDecodeMaxRows, _chunk);

    /// <summary>
    /// Runs the requests: the one-token decode requests (2 to <see cref="BatchDecodeMaxRows"/> of them, each on its own KV handle and sequence state, no adapter) as ONE batched
    /// forward (stage 2 of #2571); every other request (prefill chunks, a lone row, adapters, model-owned state) as its own forward, in order. The first failing request throws
    /// (after every other request has run: a failure never leaves another sequence's counters half-advanced); <see cref="ForwardBatchIsolated"/> reports failures per request.
    /// </summary>
    public IReadOnlyList<ITensor> ForwardBatch(IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        var errors = new Exception?[requests.Count];
        var results = ForwardBatchCore(requests, deviceId, errors);
        var first = errors.FirstOrDefault(e => e is not null);
        if (first is not null)
        {
            foreach (var t in results) t?.Dispose();
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(first).Throw();
        }
        return results!;
    }

    /// <summary>
    /// As <see cref="ForwardBatch"/>, but a request that fails (its KV growth refused, a non-finite logit, a bad position or token) fails ONLY itself: its result is null and
    /// <paramref name="errors"/>[i] holds the exception, while every other request completes with its counters advanced (#2571 review).
    /// </summary>
    public IReadOnlyList<ITensor?> ForwardBatchIsolated(IReadOnlyList<SequenceForwardRequest> requests, int deviceId, Exception?[] errors)
    {
        ArgumentNullException.ThrowIfNull(requests);
        ArgumentNullException.ThrowIfNull(errors);
        if (errors.Length < requests.Count) throw new ArgumentException("errors must have one slot per request.", nameof(errors));
        Array.Clear(errors, 0, requests.Count);
        var local = new Exception?[requests.Count];
        var results = ForwardBatchCore(requests, deviceId, local);
        for (int i = 0; i < local.Length; i++) errors[i] = local[i];
        return results;
    }

    private ITensor?[] ForwardBatchCore(IReadOnlyList<SequenceForwardRequest> requests, int deviceId, Exception?[] errors)
    {
        var results = new ITensor?[requests.Count];
        var rows = new List<int>();
        TryBatchPrefill(requests, deviceId, errors, results);
        if (BatchDecode && Trace is null && Mutant is NemoChonkVkMutant.None or NemoChonkVkMutant.BatchStateRowShift or NemoChonkVkMutant.BatchKvRowShift or NemoChonkVkMutant.BatchPositionRowShift
            && SplitIndexerTaken(1) && requests.Count >= 2)
        {
            var seen = new HashSet<object>(ReferenceEqualityComparer.Instance);
            for (int i = 0; i < requests.Count; i++)
            {
                var r = requests[i];
                if (results[i] is null && errors[i] is null && r.TokenIds.Length == 1 && r.Adapter is null && r.KvCache is NemoChonkVkKvCache kv && r.SsmState is NemoChonkVkSequenceState st
                    && ReferenceEquals(kv.Owner, this) && ReferenceEquals(st.Owner, this) && !kv.Disposed && !st.Disposed && seen.Add(kv) && seen.Add(st)
                    && rows.Count < BatchRowLimit)
                    rows.Add(i);
            }
            if (rows.Count < 2) rows.Clear();
        }
        if (rows.Count >= 2)
        {
            var sub = new SequenceForwardRequest[rows.Count];
            for (int j = 0; j < rows.Count; j++) sub[j] = requests[rows[j]];   // (a request the batched prefill above already answered is not a decode row: its result is set)
            var subErr = new Exception?[rows.Count];
            var got = ForwardDecodeRows(sub, deviceId, subErr);
            for (int j = 0; j < rows.Count; j++)
            {
                results[rows[j]] = got[j];
                errors[rows[j]] = subErr[j];
                if (got[j] is null && subErr[j] is null) errors[rows[j]] = new InvalidOperationException("nemochonk: a batched decode row produced no result.");
            }
        }
        for (int i = 0; i < requests.Count; i++)
        {
            if (results[i] is not null || errors[i] is not null) continue;
            var r = requests[i];
            try { results[i] = ForwardCore(r.TokenIds.Span, r.Positions.Span, deviceId, r.LastTokenLogitsOnly, r.Adapter, r.KvCache, r.SsmState); }
            catch (Exception ex) when (ex is not OutOfMemoryException) { errors[i] = ex; }
        }
        return results;
    }

    // DOTLLM_NEMOCHONK_VK_BATCH_PREFILL: 0 prefills every prompt as its own forward (the #2571 behaviour); default on when batched decode is (every dense projection bit-identical between batched and single-row kernels).
    private bool? _batchPrefill;

    /// <summary>Several prompts prefilled in ONE forward (#2575): the state-free stages run once over all their tokens (the routed experts read the weights once instead of once per prompt), the per-sequence stages per segment. Default on with <see cref="BatchDecode"/>; <c>DOTLLM_NEMOCHONK_VK_BATCH_PREFILL=0</c> turns it off. Per-instance test seam.</summary>
    internal bool BatchPrefill
    {
        get => _batchPrefill ??= Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_PREFILL") != "0";
        set => _batchPrefill = value;
    }

    /// <summary>Test hook (#2575): packed prefill forwards run since construction, and the prompt segments they carried.</summary>
    internal long BatchedPrefillForwards { get; private set; }
    internal long BatchedPrefillSegments { get; private set; }

    /// <summary>
    /// Shortest prompt segment that may share a prefill forward with others (#2575). A segment's solo prefill picks its kernels from its own length (the dense coopmat GEMM from
    /// <see cref="DenseGemmMinTokens"/>, the grouped expert GEMM from <see cref="GroupedMinRows"/> routed rows, the small-row router / indexer / attention below 9 rows); the packed chunk
    /// is longer than any segment, so a segment below these thresholds would take a different kernel than alone (another summation order). At or above them the packed chunk and the
    /// solo chunk choose the same kernels, and rows of those kernels do not depend on the other rows.
    /// </summary>
    internal int PrefillBatchMinTokens
    {
        get
        {
            int min = Math.Max(IndexerCachedMaxRows, Math.Max(SplitRouterRows, MqaMultiWaveMaxRows)) + 1;
            if (DenseGemmMinTokens > 0) min = Math.Max(min, DenseGemmMinTokens);
            if (GroupedMinRows > 0) min = Math.Max(min, (GroupedMinRows + _K - 1) / _K);
            return min;
        }
    }

    /// <summary>
    /// Answers the prompt-prefill requests of <paramref name="requests"/> that can share one forward (two or more, each at least <see cref="PrefillBatchMinTokens"/> tokens, together at most one
    /// chunk, all dense or all sparse-attention) into <paramref name="results"/> / <paramref name="errors"/>; leaves every other slot untouched for the per-request path.
    /// </summary>
    private void TryBatchPrefill(IReadOnlyList<SequenceForwardRequest> requests, int deviceId, Exception?[] errors, ITensor?[] results)
    {
        if (!BatchPrefill || !BatchDecode || Trace is not null || requests.Count < 2) return;
        if (Mutant is not (NemoChonkVkMutant.None or NemoChonkVkMutant.BatchStateRowShift or NemoChonkVkMutant.BatchKvRowShift or NemoChonkVkMutant.BatchPositionRowShift)) return;
        int min = PrefillBatchMinTokens;
        var pick = new List<int>();
        var seen = new HashSet<object>(ReferenceEqualityComparer.Instance);
        int total = 0; bool? sparse = null;
        for (int i = 0; i < requests.Count && pick.Count < BatchRowLimit; i++)
        {
            var r = requests[i];
            int len = r.TokenIds.Length;
            if (len < min || len > _chunk || total + len > _chunk || r.Adapter is not null || !r.LastTokenLogitsOnly) continue;
            if (r.KvCache is not NemoChonkVkKvCache kv || r.SsmState is not NemoChonkVkSequenceState st || !ReferenceEquals(kv.Owner, this) || !ReferenceEquals(st.Owner, this) || kv.Disposed || st.Disposed) continue;
            if (r.Positions.Length != len || r.Positions.Span[0] != kv.Set.Length) continue;
            bool sp = kv.Set.Length + len > _topK && Mutant != NemoChonkVkMutant.IndexerOff;
            if (sparse is { } s0 && s0 != sp) continue;
            if (!seen.Add(kv) || !seen.Add(st)) continue;
            sparse = sp; total += len; pick.Add(i);
        }
        if (pick.Count < 2) return;
        var sub = new SequenceForwardRequest[pick.Count];
        for (int j = 0; j < pick.Count; j++) sub[j] = requests[pick[j]];
        var subErr = new Exception?[pick.Count];
        var got = ForwardPrefillSegments(sub, deviceId, subErr);
        for (int j = 0; j < pick.Count; j++)
        {
            results[pick[j]] = got[j];
            errors[pick[j]] = subErr[j];
            if (got[j] is null && subErr[j] is null) errors[pick[j]] = new InvalidOperationException("nemochonk: a packed prefill segment produced no result.");
        }
    }

    /// <summary>
    /// One forward over several prompts (#2575): their tokens are packed into one chunk (sequence j owns rows [Off, Off + Len)); the projections, hyper-connection mixes, router, routed and shared
    /// experts and norms run once over every row, the conv / scan / K-V store / indexer / attention per segment on that sequence's own state, and each segment's last row goes through the
    /// single-row LM head. Same validation and failure isolation as <see cref="ForwardDecodeRows"/>: a segment that fails validation or KV growth is left out, the others run.
    /// </summary>
    private ITensor?[] ForwardPrefillSegments(SequenceForwardRequest[] reqs, int deviceId, Exception?[] errs)
    {
        lock (_fwdLock)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(VulkanNemoChonkTransformerModel));
            int N = reqs.Length;
            var results = new ITensor?[N];
            var ids = new List<int>(_chunk);
            var rows = new List<BatchRow>(N);
            var map = new List<int>(N);
            int off = 0;
            for (int i = 0; i < N; i++)
            {
                try
                {
                    var kv = ((NemoChonkVkKvCache)reqs[i].KvCache).Set; var rec = ((NemoChonkVkSequenceState)reqs[i].SsmState!).Set;
                    var toks = reqs[i].TokenIds.Span; var pos = reqs[i].Positions.Span; int len = toks.Length;
                    for (int t = 0; t < len; t++)
                    {
                        if (pos[t] != kv.Length + t) throw new ArgumentException($"nemochonk keeps its own sequence state: segment {i} positions[{t}] = {pos[t]} but the state is at {kv.Length + t}.");
                        if ((uint)toks[t] >= (uint)_vocab) throw new ArgumentOutOfRangeException(nameof(reqs), $"Token ID {toks[t]} at segment {i} position {t} is out of range [0, {_vocab}).");
                    }
                    if ((long)kv.Length + len > Config.MaxSequenceLength) throw new ArgumentOutOfRangeException(nameof(reqs), $"Sequence would exceed the context length {Config.MaxSequenceLength}.");
                    GrowKv(kv, kv.Length + len);   // admitted and allocated before the forward is recorded: a refusal leaves the segment out, nothing else changed
                    for (int t = 0; t < len; t++) ids.Add(toks[t]);
                    rows.Add(new BatchRow(kv, rec, kv.Length, off, len)); map.Add(i);
                    off += len;
                }
                catch (Exception ex) when (ex is not OutOfMemoryException) { errs[i] = ex; }
            }
            if (rows.Count == 0) return results;
            if (rows.Count == 1)
            {
                int i = map[0];
                try { results[i] = ForwardLocked(reqs[i].TokenIds.Span, reqs[i].Positions.Span, deviceId, reqs[i].LastTokenLogitsOnly, null, reqs[i].KvCache, reqs[i].SsmState); }
                catch (Exception ex) when (ex is not OutOfMemoryException) { errs[i] = ex; }
                return results;
            }
            int B = rows.Count;
            var rowArr = rows.ToArray();
            for (int i = 0; i < B; i++) rowArr[i].Rec.Binding.Bind(null, "The nemochonk Vulkan sequence state");
            BeginLora(null);
            GroupedChunksLastForward = 0; DenseGemmCallsLastForward = 0; DenseGemmCallsByTypeLastForward.Clear(); DenseGemmOutAlignFallbacksLastForward = 0;
            var outs = new UnmanagedTensor[B];
            try
            {
                for (int j = 0; j < B; j++) outs[j] = UnmanagedTensor.Allocate(new TensorShape(1, _vocab), DType.Float32, deviceId);
                _segDst = outs.Select(t => (nint)t.DataPointer).ToArray();
                _rows = rowArr; _rowsPrefill = true;
                RunChunk(ids.ToArray(), 0, 0, true, default);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                foreach (var t in outs) t?.Dispose();
                foreach (int i in map) errs[i] = ex;   // the shared forward itself failed (a device error): every segment of it did
                return results;
            }
            finally { _rows = null; _rowsPrefill = false; _segDst = null; _loraOn = false; }
            for (int j = 0; j < B; j++) { rowArr[j].Kv.Length += rowArr[j].Len; rowArr[j].Rec.Consumed += rowArr[j].Len; }
            BatchedPrefillForwards++; BatchedPrefillSegments += B;
            for (int j = 0; j < B; j++)
            {
                var slice = new ReadOnlySpan<float>((void*)outs[j].DataPointer, _vocab);
                if (NonFiniteLogitError(slice, rowArr[j].Pos) is { } bad) { errs[map[j]] = bad; outs[j].Dispose(); continue; }
                results[map[j]] = outs[j];
            }
            return results;
        }
    }

    /// <summary>
    /// One forward over <paramref name="reqs"/>.Count sequences, one token each, each at its own position on its own state: row i of every activation buffer is sequence i. The dense
    /// projections, hyper-connection mixes, router, routed and shared experts, norms and the LM head run once over all rows; the kernels that read or write per-sequence state (the
    /// causal conv and gated-delta-product scan, the K/V/indexer-key store, the indexer, the attention) run once per row on that row's own buffers (<see cref="RunRows"/>).
    /// Failure isolation: every row is validated and its KV growth admitted BEFORE anything is recorded, and a row that fails either step is left out of the forward (its error is
    /// set, its state untouched); each remaining row's logits are checked for overflow on their own. A row that is left out never fails another.
    /// </summary>
    private ITensor?[] ForwardDecodeRows(SequenceForwardRequest[] reqs, int deviceId, Exception?[] errs)
    {
        lock (_fwdLock)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(VulkanNemoChonkTransformerModel));
            int N = reqs.Length;
            var results = new ITensor?[N];
            var ids = new List<int>(N);
            var rows = new List<BatchRow>(N);
            var map = new List<int>(N);
            for (int i = 0; i < N; i++)
            {
                try
                {
                    var kv = ((NemoChonkVkKvCache)reqs[i].KvCache).Set; var rec = ((NemoChonkVkSequenceState)reqs[i].SsmState!).Set;
                    int pos = reqs[i].Positions.Span[0], tok = reqs[i].TokenIds.Span[0];
                    if (pos != kv.Length) throw new ArgumentException($"nemochonk keeps its own sequence state: row {i} position {pos} but its state is at {kv.Length}.");
                    if ((long)pos + 1 > Config.MaxSequenceLength) throw new ArgumentOutOfRangeException(nameof(reqs), $"Sequence would exceed the context length {Config.MaxSequenceLength}.");
                    if ((uint)tok >= (uint)_vocab) throw new ArgumentOutOfRangeException(nameof(reqs), $"Token ID {tok} at row {i} is out of range [0, {_vocab}).");
                    GrowKv(kv, pos + 1);   // admitted and allocated before the forward is recorded: a refusal leaves the row out, nothing else changed
                    ids.Add(tok); rows.Add(new BatchRow(kv, rec, pos, rows.Count, 1)); map.Add(i);
                }
                catch (Exception ex) when (ex is not OutOfMemoryException) { errs[i] = ex; }
            }
            if (rows.Count == 0) return results;
            if (rows.Count == 1)
            {
                int i = map[0];
                try { results[i] = ForwardLocked(reqs[i].TokenIds.Span, reqs[i].Positions.Span, deviceId, reqs[i].LastTokenLogitsOnly, null, reqs[i].KvCache, reqs[i].SsmState); }
                catch (Exception ex) when (ex is not OutOfMemoryException) { errs[i] = ex; }
                return results;
            }
            int B = rows.Count;
            var rowArr = rows.ToArray();
            for (int i = 0; i < B; i++) rowArr[i].Rec.Binding.Bind(null, "The nemochonk Vulkan sequence state");
            int maxCap = 0;
            for (int i = 0; i < B; i++) maxCap = Math.Max(maxCap, rowArr[i].Kv.Capacity);
            EnsureIndexerKeys(maxCap);
            BeginLora(null);
            GroupedChunksLastForward = 0; DenseGemmCallsLastForward = 0; DenseGemmCallsByTypeLastForward.Clear(); DenseGemmOutAlignFallbacksLastForward = 0;
            var all = UnmanagedTensor.Allocate(new TensorShape(B, _vocab), DType.Float32, deviceId);
            try
            {
                _rows = rowArr;
                RunChunk(ids.ToArray(), 0, B, false, new Span<float>((void*)all.DataPointer, B * _vocab));
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                // The shared forward itself failed (a device error): every row of it did.
                all.Dispose();
                foreach (int i in map) errs[i] = ex;
                return results;
            }
            finally { _rows = null; _loraOn = false; }
            for (int i = 0; i < B; i++) { rowArr[i].Kv.Length++; rowArr[i].Rec.Consumed++; }   // the forward advanced every row's device state, including one whose logits overflowed
            BatchedForwards++; BatchedRows += B;
            try
            {
                for (int j = 0; j < B; j++)
                {
                    var slice = new ReadOnlySpan<float>((void*)all.DataPointer, B * _vocab).Slice(j * _vocab, _vocab);
                    if (NonFiniteLogitError(slice, rowArr[j].Pos) is { } bad) { errs[map[j]] = bad; continue; }
                    var t = UnmanagedTensor.Allocate(new TensorShape(1, _vocab), DType.Float32, deviceId);
                    slice.CopyTo(new Span<float>((void*)t.DataPointer, _vocab));
                    results[map[j]] = t;
                }
            }
            catch { foreach (var t in results) t?.Dispose(); throw; }
            finally { all.Dispose(); }
            return results;
        }
    }

    /// <summary>One sequence's K / V / indexer-key caches (F16). Owns its device buffers; <see cref="Dispose"/> frees them. Not thread-safe against its model's forward except through the model's lock.</summary>
    internal sealed class NemoChonkVkKvCache : IKvCache
    {
        internal readonly VulkanNemoChonkTransformerModel Owner;
        internal readonly KvSet Set;
        private readonly int _max;
        internal bool Disposed;
        internal NemoChonkVkKvCache(VulkanNemoChonkTransformerModel owner, KvSet set, int max) { Owner = owner; Set = set; _max = max; }
        public int CurrentLength => Set.Length;
        public int MaxLength => _max;
        public void Update(ITensor keys, ITensor values, ReadOnlySpan<int> positions, int layerIndex) => throw new NotSupportedException("nemochonk owns its K/V state.");
        public ITensor GetKeys(int layerIndex) => throw new NotSupportedException("nemochonk owns its K/V state.");
        public ITensor GetValues(int layerIndex) => throw new NotSupportedException("nemochonk owns its K/V state.");
        public void Update(TensorRef keys, TensorRef values, ReadOnlySpan<int> positions, int layerIndex) => throw new NotSupportedException("nemochonk owns its K/V state.");
        public TensorRef GetKeysRef(int layerIndex) => throw new NotSupportedException("nemochonk owns its K/V state.");
        public TensorRef GetValuesRef(int layerIndex) => throw new NotSupportedException("nemochonk owns its K/V state.");
        /// <summary>Rewinding to the current length is a no-op; to 0 drops the history (pool reuse: the buffers stay). The recurrent state cannot roll back, so nothing else.</summary>
        public void Rollback(int length)
        {
            if (length == Set.Length) return;
            if (length == 0) { lock (Owner._fwdLock) Set.Length = 0; return; }
            throw new NotSupportedException("nemochonk cannot roll its recurrent state back (prefix snapshots are not implemented).");
        }
        public bool CanRollbackAfterAppend(int minPos, int maxPos) => false;
        public bool SupportsAbortRollback => false;
        public void Dispose() { if (Disposed) return; Disposed = true; Owner.ReleaseKv(this); }
    }

    /// <summary>One sequence's F32 conv carry and SSM state. <see cref="Reset"/> re-zeroes it for the next sequence; <see cref="Dispose"/> frees it.</summary>
    internal sealed class NemoChonkVkSequenceState : ISsmState
    {
        internal readonly VulkanNemoChonkTransformerModel Owner;
        internal readonly RecSet Set;
        internal bool Disposed;
        internal NemoChonkVkSequenceState(VulkanNemoChonkTransformerModel owner, RecSet set, int ssmLayers) { Owner = owner; Set = set; NumSsmLayers = ssmLayers; }
        public int NumSsmLayers { get; }
        public void Reset() { if (Disposed) throw new ObjectDisposedException(nameof(NemoChonkVkSequenceState)); Owner.ResetRec(this); }
        public void Dispose() { if (Disposed) return; Disposed = true; Owner.ReleaseRec(this); }
    }
}
