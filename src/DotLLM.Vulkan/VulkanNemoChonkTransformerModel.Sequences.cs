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

    /// <summary>
    /// How many sequences the device can hold at <paramref name="ctxTokens"/> of context each, admitted against the free device bytes (never spilling, #2571), capped at
    /// <paramref name="cap"/>. At least 1. When the free figure cannot be read, <paramref name="cap"/> is clamped to 4 (the allocation is then the check).
    /// </summary>
    public int AdmissibleSequences(int ctxTokens, int cap)
    {
        long per = SequenceStateBytes(ctxTokens);
        if (VulkanKvCache.GrowthFreeBytes(_device) is not long free) return Math.Clamp(cap, 1, 4);
        long reserve = DotLLM.Core.Configuration.DeviceMemoryBudget.ResolveReserveBytes(Environment.GetEnvironmentVariable(DotLLM.Core.Configuration.DeviceMemoryBudget.ReserveEnvVar));
        return (int)Math.Clamp((free - reserve) / Math.Max(1, per), 1, cap);
    }

    /// <summary>Test seam: the device buffers a sequence holds right now.</summary>
    internal static long HeldBytes(IKvCache? kv, IRecurrentSequenceState? st)
        => (kv is NemoChonkVkKvCache k ? k.Set.Bytes : 0) + (st is NemoChonkVkSequenceState s ? s.Set.Bytes : 0);

    /// <inheritdoc/>
    public bool SupportsThreadedSequenceState => true;

    /// <inheritdoc/>
    public IRecurrentSequenceState? CreateSequenceState() => CreateSequenceStateCore();

    /// <summary>Allocates one sequence's zeroed recurrent state (conv carry + SSM state of every SSM layer; 30 MiB on Mistral 5 Nano), admitted against the free device bytes.</summary>
    internal NemoChonkVkSequenceState CreateSequenceStateCore()
    {
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        try { return CreateSequenceStateCore2(); }
        finally { SeqTiming("CreateSequenceState", t0); }
    }

    // DOTLLM_NEMOCHONK_VK_SEQ_TIMING=1 logs the per-request setup costs (#2571 first-token regression): CreateSequenceState and a sequence's first KV growth.
    private static readonly bool s_seqTiming = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_SEQ_TIMING") == "1";
    private static void SeqTiming(string what, long t0)
    {
        if (s_seqTiming) Console.Error.WriteLine($"[nemochonk seq] {what}: {(System.Diagnostics.Stopwatch.GetTimestamp() - t0) * 1000.0 / System.Diagnostics.Stopwatch.Frequency:F1} ms");
    }

    private NemoChonkVkSequenceState CreateSequenceStateCore2()
    {
        lock (_fwdLock)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(VulkanNemoChonkTransformerModel));
            int ssm = _layers.Count(l => l.IsSsm);
            long bytes = ssm * (ConvStateBytes + SsmStateBytes);
            if (!VulkanKvCache.AdmitGrowth(_device, bytes))
                throw new InvalidOperationException($"nemochonk: the device has no room for another sequence's recurrent state ({bytes / 1048576} MiB); it does not spill.");
            var set = new RecSet(); set.Init(_layers.Length);
            try
            {
                foreach (var l in _layers)
                {
                    if (!l.IsSsm) continue;
                    set.Conv[l.Index] = _device.AllocateDeviceLocal(ConvStateBytes); _device.FillBufferSynchronous(set.Conv[l.Index]!, 0);
                    set.Ssm[l.Index] = _device.AllocateDeviceLocal(SsmStateBytes); _device.FillBufferSynchronous(set.Ssm[l.Index]!, 0);
                }
            }
            catch { FreeRec(set); throw; }
            return new NemoChonkVkSequenceState(this, set, ssm);
        }
    }

    /// <summary>Engine-facing KV handle: one sequence's K / V / indexer-key caches, allocated on first use and grown on demand.</summary>
    /// <param name="maxLength">Requested capacity (informational).</param>
    public IKvCache CreateKvCacheHandle(int maxLength)
    {
        var set = new KvSet(); set.Init(_layers.Length);
        return new NemoChonkVkKvCache(this, set, Math.Min(maxLength, Config.MaxSequenceLength));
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
        lock (_fwdLock) { FreeKv(h.Set); if (!_disposed) AfterFree(); }
    }

    internal void ReleaseRec(NemoChonkVkSequenceState s)
    {
        lock (_fwdLock) { FreeRec(s.Set); if (!_disposed) AfterFree(); }
    }

    internal void ResetRec(NemoChonkVkSequenceState s)
    {
        lock (_fwdLock)
        {
            foreach (var b in s.Set.Conv) if (b is not null) _device.FillBufferSynchronous(b, 0);
            foreach (var b in s.Set.Ssm) if (b is not null) _device.FillBufferSynchronous(b, 0);
            s.Set.Consumed = 0; s.Set.Binding.Reset();
        }
    }

    /// <summary>Forward on a caller-threaded sequence state (the typed overload the scheduler's request slot reaches through <see cref="ForwardBatch"/>).</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ISsmState? ssmState)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false, kvCache: kvCache, ssmState: ssmState);

    // DOTLLM_NEMOCHONK_VK_BATCH_DECODE: 0 runs every scheduled decode row as its own forward (the #2571 stage-1 interleaving) instead of one batched forward whose dense projections, router,
    // experts and head are shared by all rows; default on.
    private static readonly bool s_batchDecode = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_BATCH_DECODE") != "0";

    /// <summary>Per-instance switch of the batched decode forward (default from <c>DOTLLM_NEMOCHONK_VK_BATCH_DECODE</c>); a test seam for the A/B.</summary>
    internal bool BatchDecode { get; set; } = s_batchDecode;

    /// <summary>Test hook (#2571): batched decode forwards run since construction, and the rows they carried.</summary>
    internal long BatchedForwards { get; private set; }
    internal long BatchedRows { get; private set; }

    /// <summary>Most decode rows one batched forward takes: the small-row kernels (split router, split indexer, four-wave attention) stop at 8 rows.</summary>
    internal const int BatchDecodeMaxRows = 8;

    /// <summary>
    /// Runs the requests: the one-token decode requests (2 to <see cref="BatchDecodeMaxRows"/> of them, each on its own KV handle and sequence state, no adapter) as ONE batched
    /// forward (stage 2 of #2571); every other request (prefill chunks, a lone row, adapters, model-owned state) as its own forward, in order.
    /// </summary>
    public IReadOnlyList<ITensor> ForwardBatch(IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        var results = new ITensor?[requests.Count];
        try
        {
            var rows = new List<int>();
            if (BatchDecode && Trace is null && Mutant is NemoChonkVkMutant.None or NemoChonkVkMutant.BatchStateRowShift or NemoChonkVkMutant.BatchKvRowShift or NemoChonkVkMutant.BatchPositionRowShift
                && SplitIndexerTaken(1) && requests.Count >= 2)
            {
                var seen = new HashSet<object>(ReferenceEqualityComparer.Instance);
                for (int i = 0; i < requests.Count; i++)
                {
                    var r = requests[i];
                    if (r.TokenIds.Length == 1 && r.Adapter is null && r.KvCache is NemoChonkVkKvCache kv && r.SsmState is NemoChonkVkSequenceState st
                        && ReferenceEquals(kv.Owner, this) && ReferenceEquals(st.Owner, this) && !kv.Disposed && !st.Disposed && seen.Add(kv) && seen.Add(st)
                        && rows.Count < BatchDecodeMaxRows)
                        rows.Add(i);
                }
                if (rows.Count < 2) rows.Clear();
            }
            if (rows.Count >= 2)
            {
                var got = ForwardDecodeRows([.. rows.Select(i => requests[i])], deviceId);
                for (int j = 0; j < rows.Count; j++) results[rows[j]] = got[j];
            }
            for (int i = 0; i < requests.Count; i++)
            {
                if (results[i] is not null) continue;
                var r = requests[i];
                results[i] = ForwardCore(r.TokenIds.Span, r.Positions.Span, deviceId, r.LastTokenLogitsOnly, r.Adapter, r.KvCache, r.SsmState);
            }
        }
        catch
        {
            foreach (var t in results) t?.Dispose();
            throw;
        }
        return results!;
    }

    /// <summary>
    /// One forward over <paramref name="reqs"/>.Count sequences, one token each, each at its own position on its own state: row i of every activation buffer is sequence i. The dense
    /// projections, hyper-connection mixes, router, routed and shared experts, norms and the LM head run once over all rows; the kernels that read or write per-sequence state (the
    /// causal conv and gated-delta-product scan, the K/V/indexer-key store, the indexer, the attention) run once per row on that row's own buffers (<see cref="RunRows"/>).
    /// </summary>
    private ITensor[] ForwardDecodeRows(SequenceForwardRequest[] reqs, int deviceId)
    {
        lock (_fwdLock)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(VulkanNemoChonkTransformerModel));
            int B = reqs.Length;
            var ids = new int[B];
            var rows = new BatchRow[B];
            for (int i = 0; i < B; i++)
            {
                var kv = ((NemoChonkVkKvCache)reqs[i].KvCache).Set; var rec = ((NemoChonkVkSequenceState)reqs[i].SsmState!).Set;
                int pos = reqs[i].Positions.Span[0], tok = reqs[i].TokenIds.Span[0];
                if (pos != kv.Length) throw new ArgumentException($"nemochonk keeps its own sequence state: row {i} position {pos} but its state is at {kv.Length}.");
                if ((long)pos + 1 > Config.MaxSequenceLength) throw new ArgumentOutOfRangeException(nameof(reqs), $"Sequence would exceed the context length {Config.MaxSequenceLength}.");
                if ((uint)tok >= (uint)_vocab) throw new ArgumentOutOfRangeException(nameof(reqs), $"Token ID {tok} at row {i} is out of range [0, {_vocab}).");
                ids[i] = tok; rows[i] = new BatchRow(kv, rec, pos);
            }
            for (int i = 0; i < B; i++) rows[i].Rec.Binding.Bind(null, "The nemochonk Vulkan sequence state");
            int maxCap = 0;
            for (int i = 0; i < B; i++) { GrowKv(rows[i].Kv, rows[i].Pos + 1); maxCap = Math.Max(maxCap, rows[i].Kv.Capacity); }
            EnsureIndexerKeys(maxCap);
            BeginLora(null);
            GroupedChunksLastForward = 0; DenseGemmCallsLastForward = 0; DenseGemmCallsByTypeLastForward.Clear(); DenseGemmOutAlignFallbacksLastForward = 0;
            var results = new ITensor[B];
            var all = UnmanagedTensor.Allocate(new TensorShape(B, _vocab), DType.Float32, deviceId);
            try
            {
                _rows = rows;
                RunChunk(ids, 0, B, false, new Span<float>((void*)all.DataPointer, B * _vocab));
            }
            catch { all.Dispose(); throw; }
            finally { _rows = null; _loraOn = false; }
            for (int i = 0; i < B; i++) { rows[i].Kv.Length++; rows[i].Rec.Consumed++; }
            BatchedForwards++; BatchedRows += B;
            try
            {
                for (int i = 0; i < B; i++)
                {
                    results[i] = UnmanagedTensor.Allocate(new TensorShape(1, _vocab), DType.Float32, deviceId);
                    new ReadOnlySpan<float>((void*)all.DataPointer, B * _vocab).Slice(i * _vocab, _vocab).CopyTo(new Span<float>((void*)results[i].DataPointer, _vocab));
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
