using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Per-sequence QSA indexer state on the device (issue #819, #2306): for every QSA layer the block-pooled keys (F16: normed + rotated, one row per block) and a small
/// RING of the most recent raw (un-normed, un-rotated) indexer rows. Pooled block <c>b</c> is a pure function of raw rows <c>R*b..R*b+R-1</c>, so only the
/// incomplete tail block's rows (at most <c>R - 1</c>) ever have to be kept: they live in ring slot <c>position % RingRows</c> and are read back when a later forward
/// completes the block. A rollback to length <c>L</c> needs the rows of the block containing <c>L</c>: they are still in the ring after a verify forward of at most
/// <see cref="MaxRowRestoreRows"/> rows, and a checkpoint copies the ring (<see cref="CopyRingTo"/>) because arbitrary forwards may follow it. Blocks that were not
/// complete at the restored length are never read and are re-derived when their last row is rewritten.
/// </summary>
public sealed class VulkanQwen4ExpIndexerState : IDisposable
{
    private readonly VulkanDevice _device;
    private readonly int _qsaLayers, _dim, _blockSize;
    private bool _disposed;

    internal VulkanDevice.Buffer Ring { get; }
    internal VulkanDevice.Buffer[] Pooled { get; }

    /// <summary>Positions the state may be asked to hold (the logical limit).</summary>
    public int Capacity { get; }

    /// <summary>Positions the device buffers hold right now (equals <see cref="Capacity"/> unless the state is lazy).</summary>
    public int AllocatedPositions { get; private set; }

    /// <summary>Device bytes held right now (pooled keys + the raw-key ring).</summary>
    public long Bytes => BytesFor(_qsaLayers, AllocatedPositions, _dim, _blockSize) + RingBytesFor(_qsaLayers, _dim);

    /// <summary>Largest verify forward whose rows can each be rolled back to (the ring keeps the tail block plus the forward's own rows).</summary>
    public static int MaxRowRestoreRows(int blockSize) => Kernels.Qwen4ExpQsaKernels.RingRows - blockSize + 1;

    internal VulkanQwen4ExpIndexerState(VulkanDevice device, int qsaLayers, int capacity, int dim, int blockSize, bool lazy = false)
    {
        if ((dim & 1) != 0) throw new ArgumentException("F16 pooled keys need an even indexer width.", nameof(dim));
        if (blockSize > Kernels.Qwen4ExpQsaKernels.RingRows) throw new ArgumentException("The indexer block size exceeds the raw-key ring.", nameof(blockSize));
        _device = device; _qsaLayers = qsaLayers; _dim = dim; _blockSize = blockSize;
        Capacity = capacity;
        Ring = device.AllocateDeviceLocal(RingBytesFor(qsaLayers, dim));
        Pooled = new VulkanDevice.Buffer[qsaLayers];
        if (lazy) return;
        for (int i = 0; i < qsaLayers; i++) Pooled[i] = _device.AllocateDeviceLocal(PooledBytes(capacity));
        AllocatedPositions = capacity;
    }

    private long PooledBytes(int positions) => (long)(positions / _blockSize + 1) * _dim * 2;

    /// <summary>Float offset of layer <paramref name="ordinal"/>'s ring inside <see cref="Ring"/>.</summary>
    internal long RingBase(int ordinal) => (long)ordinal * Kernels.Qwen4ExpQsaKernels.RingRows * _dim;

    /// <summary>Allocates a buffer shaped like <see cref="Ring"/> (a checkpoint's private copy).</summary>
    internal VulkanDevice.Buffer AllocateRingSnapshot() => _device.AllocateDeviceLocal(RingBytesFor(_qsaLayers, _dim));

    /// <summary>Copies the whole ring into <paramref name="dst"/> (from <see cref="AllocateRingSnapshot"/>), synchronously. A checkpoint needs it: later forwards overwrite the slots of its tail block.</summary>
    internal void CopyRingTo(VulkanDevice.Buffer dst) => CopyRing(Ring, dst);

    /// <summary>Restores the ring from a snapshot taken by <see cref="CopyRingTo"/>, synchronously.</summary>
    internal void CopyRingFrom(VulkanDevice.Buffer src) => CopyRing(src, Ring);

    private void CopyRing(VulkanDevice.Buffer src, VulkanDevice.Buffer dst)
    {
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        KernelSupport.ComputeToTransferBarrier(ctx.CommandBuffer);
        VulkanQwen3MoeHybridTransformerModel.Q4Copy(ctx.CommandBuffer, src, dst, 0, 0, (ulong)RingBytesFor(_qsaLayers, _dim));
        KernelSupport.TransferToComputeBarrier(ctx.CommandBuffer);
        ctx.SubmitAndWait();
    }

    /// <summary>
    /// Lazy states only: makes the pooled buffers hold at least <paramref name="positions"/> positions, preserving the pooled blocks of the first
    /// <paramref name="validLength"/> positions (layer by layer, so the transient is one layer). The ring is fixed-size and untouched. True when buffers were re-created: the
    /// caller MUST then drop every descriptor cache that may name the old handles. Call BEFORE recording.
    /// </summary>
    /// <param name="positions">Positions the forward needs.</param>
    /// <param name="validLength">Positions whose pooled blocks must survive a re-creation.</param>
    /// <param name="headroom">
    /// Positions of slack to leave beyond <paramref name="positions"/>, clamped to <see cref="Capacity"/> (the buffers grow whenever fewer are allocated); mirrors
    /// <see cref="VulkanNemotronHKvCache.EnsureCapacity"/> so a prefill does not leave the indexer on the allocation edge (issue #1770).
    /// </param>
    internal bool EnsureCapacity(int positions, int validLength, int headroom = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (positions > Capacity) throw new ArgumentOutOfRangeException(nameof(positions), $"{positions} exceeds the indexer capacity {Capacity}.");
        int needed = (int)Math.Min(Capacity, (long)positions + Math.Max(0, headroom));
        if (needed <= AllocatedPositions) return false;
        int q = VulkanNemotronHKvCache.LazyGrowthQuantum;
        int target = Math.Max(needed, AllocatedPositions + Math.Max(q, AllocatedPositions / 4));
        target = (int)Math.Min(Capacity, ((long)target + q - 1) / q * q);
        bool replaced = false;
        try { GrowTo(target, validLength, ref replaced); }
        catch (Interop.VulkanException e) when (needed > positions && VulkanNemotronHKvCache.IsOutOfMemory(e))
        {
            // The headroom is best-effort (issue #1770): never refuse a forward the state could hold without it.
            if (positions > AllocatedPositions) return EnsureCapacity(positions, validLength) | replaced;
        }
        return replaced;
    }

    /// <summary>
    /// Re-creates every layer's pooled buffer at <paramref name="target"/> positions, copying the first <paramref name="validLength"/> positions' complete blocks. Each
    /// layer's new buffer is allocated before its old one is released, so an allocation failure leaves every layer valid (the ones already
    /// grown are larger than <see cref="AllocatedPositions"/>, which still names the smaller size).
    /// </summary>
    private void GrowTo(int target, int validLength, ref bool replaced)
    {
        ulong poolKeep = (ulong)(validLength / _blockSize) * (ulong)_dim * 2;
        for (int i = 0; i < _qsaLayers; i++)
        {
            var oldPooled = Pooled[i];
            var newPooled = _device.AllocateDeviceLocal(PooledBytes(target));
            if (oldPooled is not null && poolKeep > 0)
            {
                using var ctx = _device.CreateSubmitContext();
                ctx.Begin();
                KernelSupport.ComputeToTransferBarrier(ctx.CommandBuffer);
                VulkanQwen3MoeHybridTransformerModel.Q4Copy(ctx.CommandBuffer, oldPooled, newPooled, 0, 0, poolKeep);
                KernelSupport.TransferToComputeBarrier(ctx.CommandBuffer);
                ctx.SubmitAndWait();
            }
            Pooled[i] = newPooled;
            oldPooled?.Dispose();
            replaced = true;
        }
        AllocatedPositions = target;
    }

    /// <summary>Device bytes of the F16 pooled keys of <paramref name="qsaLayers"/> layers for <paramref name="capacity"/> positions (one row per block); the fixed raw-key ring is <see cref="RingBytesFor"/>.</summary>
    public static long BytesFor(int qsaLayers, int capacity, int dim, int blockSize)
        => qsaLayers * (long)(capacity / blockSize + 1) * dim * 2;

    /// <summary>Device bytes of the fixed raw-key ring of <paramref name="qsaLayers"/> layers (independent of the context length).</summary>
    public static long RingBytesFor(int qsaLayers, int dim) => (long)qsaLayers * Kernels.Qwen4ExpQsaKernels.RingRows * dim * 4;

    /// <inheritdoc/>
    public void Dispose()
    {
        _disposed = true;
        Ring.Dispose();
        foreach (var b in Pooled) b?.Dispose();
    }
}

/// <summary>
/// The QSA path of the Vulkan qwen4exp forward: keeps the indexer key cache current on EVERY forward (so a long context can cross
/// the dense limit mid-sequence) and, once a forward reaches positions whose complete-block count exceeds the budget, replaces the
/// dense attention of the QSA layers with indexer scoring, exact top-k block selection and gather attention (issue #819).
/// Installed on the trunk core only; the MTP draft head keeps attending densely (a draft only has to be a good guess).
/// </summary>
internal sealed class VulkanQwen4ExpQsa : IQ4AttentionHook, IDisposable
{
    internal sealed class LayerWeights : IDisposable
    {
        public required VulkanDevice.Buffer QProj, KProj, QGamma, KGamma;
        public required QuantizationType QQt, KQt;
        public long Bytes;
        public void Dispose() { QProj.Dispose(); KProj.Dispose(); QGamma.Dispose(); KGamma.Dispose(); }
    }

    private readonly VulkanDevice _device;
    private readonly VulkanQwen3MoeHybridTransformerModel _core;
    private readonly Qwen4ExpQsaKernels _k;
    private readonly LayerWeights[] _w;
    private readonly int[] _ordinal;
    private readonly int _heads, _dim, _blockSize, _budgetBlocks, _ropeDim, _hidden, _attnHeads, _kvHeads, _headDim, _capacity, _nbCap;
    private readonly float _theta, _eps;
    private VulkanDevice.Buffer? _iq, _ik, _scores, _sel, _partOut, _partMs;
    private int _rows, _qc, _qcAlloc;
    private long _partFloats;
    private VulkanQwen4ExpIndexerState? _cur;

    /// <summary>
    /// Diagnostic A/B switch (<c>DOTLLM_VK_QWEN4EXP_QSA=0</c> at startup): off = the QSA layers run the plain dense attention and the indexer is not
    /// maintained, which is only correct up to <see cref="DenseLimit"/> tokens (a longer forward then throws). Measures what the indexer costs at short context.
    /// </summary>
    public static bool Enabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_QWEN4EXP_QSA") != "0";

    /// <summary>Largest query sub-chunk (bounds the score / partial scratch regardless of the prefill chunk size).</summary>
    internal const int MaxQueryChunk = 1024;
    private const long ScoreScratchFloats = 12L << 20;   // 48 MiB

    /// <summary>Largest total of (queries x blocks) the score scratch holds; see <see cref="MaxQueryChunk"/>.</summary>
    internal int QueryChunk { get; }

    /// <summary>Tokens a query may reach before its complete-block count exceeds the budget (dense below, sparse above).</summary>
    public int DenseLimit { get; }

    /// <summary>Per-layer QSA ordinal (-1 for GDN layers).</summary>
    internal int[] Ordinal => _ordinal;

    /// <summary>Test hook: how many sparse (scored) layer recordings happened.</summary>
    internal long SparseLayerRecordings { get; private set; }

    /// <summary>Test hook: the block selection scratch <c>[queries, budget]</c> ints of the most recent sparse sub-chunk.</summary>
    internal VulkanDevice.Buffer? SelectionBuffer => _sel;

    /// <summary>Test hook: the block score scratch <c>[queries, NbCap]</c> floats of the most recent sparse sub-chunk.</summary>
    internal VulkanDevice.Buffer? ScoresBuffer => _scores;

    /// <summary>Test hook: row stride of <see cref="ScoresBuffer"/>.</summary>
    internal int NbCap => _nbCap;

    public VulkanQwen4ExpQsa(VulkanDevice device, VulkanQwen3MoeHybridTransformerModel core, Qwen4ExpQsaKernels kernels, LayerWeights[] weights,
        int[] ordinal, ModelConfig config, Qwen4ExpConfig q4, int capacity)
    {
        _device = device; _core = core; _k = kernels; _w = weights; _ordinal = ordinal;
        _heads = q4.IndexerHeadCount; _dim = q4.IndexerKeyLength; _blockSize = q4.IndexerBlockSize;
        _budgetBlocks = q4.IndexerTopK / q4.IndexerBlockSize;
        _ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
        _theta = config.RoPEConfig?.Theta ?? 10000.0f;
        _eps = config.NormEpsilon;
        _hidden = config.HiddenSize; _attnHeads = config.NumAttentionHeads; _kvHeads = config.NumKvHeads; _headDim = config.HeadDim;
        _capacity = capacity;
        _nbCap = capacity / _blockSize + 1;
        DenseLimit = q4.IndexerTopK + q4.IndexerBlockSize - 1;
        QueryChunk = (int)Math.Clamp(ScoreScratchFloats / _nbCap, 1, MaxQueryChunk);
    }

    /// <summary>Sets the sequence whose indexer the next recordings use (null clears it).</summary>
    public void Begin(VulkanQwen4ExpIndexerState? state) => _cur = state;

    /// <summary>Grows the scratch for a forward of <paramref name="rows"/> rows. Call BEFORE recording starts (it may re-create buffers).</summary>
    public void EnsureRows(int rows)
    {
        bool changed = false;
        if (_iq is null || rows > _rows)
        {
            _iq?.Dispose(); _ik?.Dispose();
            _iq = _device.AllocateDeviceLocal((long)rows * _heads * _dim * 4);
            _ik = _device.AllocateDeviceLocal((long)rows * _dim * 4);
            _rows = rows;
            changed = true;
        }
        int qc = Math.Min(rows, QueryChunk);
        if (_scores is null || qc > _qcAlloc)
        {
            _scores?.Dispose(); _sel?.Dispose();
            _scores = _device.AllocateDeviceLocal((long)qc * _nbCap * 4);
            _sel = _device.AllocateDeviceLocal((long)qc * _budgetBlocks * 4);
            _qcAlloc = qc;
            changed = true;
        }
        long partRows = 1;
        for (int n = 1; n <= qc; n++) partRows = Math.Max(partRows, (long)n * MaxSplitsFor(n));
        // The grouped decode gather (#2239) serves fewer than CoopmatMinQueries rows with up to GqaMaxSplits splits.
        partRows = Math.Max(partRows, (long)Math.Min(qc, Qwen4ExpQsaKernels.CoopmatMinQueries - 1) * Qwen4ExpQsaKernels.GqaMaxSplits);
        partRows *= _attnHeads;
        if (_partOut is null || partRows > _partFloats)
        {
            _partOut?.Dispose(); _partMs?.Dispose();
            _partOut = _device.AllocateDeviceLocal(partRows * _headDim * 4);
            _partMs = _device.AllocateDeviceLocal(partRows * 2 * 4);
            _partFloats = partRows;
            changed = true;
        }
        if (changed) _k.InvalidateDescriptorCache();
        _qc = qc;
    }

    /// <summary>Length of the virtual key list of the query at absolute position <paramref name="pos"/> (selected or all blocks, plus the tail).</summary>
    private int MaxKeysFor(int pos)
    {
        int nb = (pos + 1) / _blockSize;
        return Math.Min(nb, _budgetBlocks) * _blockSize + (pos + 1 - nb * _blockSize);
    }

    private int MaxSplitsFor(int queries) => Math.Clamp((256 + queries * _attnHeads - 1) / (queries * _attnHeads), 1, 16);

    /// <summary>
    /// Test hook (0 = off): caps the KV splits of the gather attention. Fewer splits change only the float summation order of the softmax merge, which makes
    /// it the control perturbation for noise-floor measurements (a harmless ~1e-7 change that the quantised network may still amplify).
    /// </summary>
    internal static int SplitsOverride { get; set; }

    private int SplitsFor(int queries) => SplitsOverride > 0 ? Math.Min(SplitsOverride, MaxSplitsFor(queries)) : MaxSplitsFor(queries);

    private int _preProjLayer = -1;

    private static bool PlainProj(QuantizationType qt) => qt is QuantizationType.BF16 or QuantizationType.F16 or QuantizationType.F32;

    /// <inheritdoc/>
    public bool RecordIndexerProjection(nint cmd, int layer, int seqLen, ReadOnlySpan<int> positions)
    {
        _preProjLayer = -1;
        var ist = _cur;
        if (!VulkanQwen3MoeHybridTransformerModel.AttnProjOverlap || !Enabled || ist is null || _ordinal[layer] < 0) return false;
        var w = _w[_ordinal[layer]];
        int first = positions[0];
        if (first + seqLen > ist.Capacity || first + seqLen > ist.AllocatedPositions) return false;   // RecordAttention throws the diagnostic
        bool sparse = first + seqLen > DenseLimit;
        if (!PlainProj(w.KQt) || (sparse && !PlainProj(w.QQt))) return false;   // a quantising projection would write the Q8_1 scratch the concurrent q projection reads
        if (seqLen == 1 && w.KQt == QuantizationType.BF16 && (!sparse || w.QQt == QuantizationType.BF16) && _k.IndexerGemv2Supported(_hidden))
            _k.RecordIndexerProjections(cmd, w.KProj, _core.Q4State.NormOutput, _ik!, _dim, sparse ? w.QProj : null, sparse ? _iq! : null, _heads * _dim, _hidden);
        else
        {
            _core.Q4RecordMatmul(cmd, w.KProj, w.KQt, _core.Q4State.NormOutput, _ik!, outputDim: _dim, inputDim: _hidden, seqLen: seqLen);
            if (sparse)
                _core.Q4RecordMatmul(cmd, w.QProj, w.QQt, _core.Q4State.NormOutput, _iq!, outputDim: _heads * _dim, inputDim: _hidden, seqLen: seqLen);
        }
        _preProjLayer = layer;
        return true;
    }

    /// <inheritdoc/>
    public bool RecordAttention(nint cmd, int layer, int seqLen, ReadOnlySpan<int> positions,
        VulkanDevice.Buffer kSrc, VulkanDevice.Buffer vSrc, VulkanKvStorage kvStorage = VulkanKvStorage.F32, TqKvOperands? tq = null)
    {
        var ist = _cur;
        bool kvNarrow = kvStorage != VulkanKvStorage.F32;
        if (kvNarrow && (!Enabled || ist is null))
            throw new InvalidOperationException($"A {kvStorage} KV cache needs the QSA indexer state of the sequence (QSA disabled or no sequence begun).");
        if (!Enabled || ist is null || _ordinal[layer] < 0) return false;
        int ord = _ordinal[layer];
        var w = _w[ord];
        var st = _core.Q4State;
        int first = positions[0];
        if (first + seqLen > ist.Capacity) throw new InvalidOperationException("QSA indexer capacity exceeded.");
        if (first + seqLen > ist.AllocatedPositions)
            throw new InvalidOperationException($"QSA indexer holds {ist.AllocatedPositions} positions but this forward reaches {first + seqLen}: EnsureCapacity was not called.");
        bool sparse = first + seqLen > DenseLimit;

        // The (cheap) key projection runs on every forward so the pooled blocks exist when a later forward crosses the dense limit.
        if (_preProjLayer == layer) _preProjLayer = -1;   // recorded ahead, in the q projection's barrier window (RecordIndexerProjection)
        else if (seqLen == 1 && w.KQt == QuantizationType.BF16 && (!sparse || w.QQt == QuantizationType.BF16) && _k.IndexerGemv2Supported(_hidden))
            _k.RecordIndexerProjections(cmd, w.KProj, st.NormOutput, _ik!, _dim, sparse ? w.QProj : null, sparse ? _iq! : null, _heads * _dim, _hidden);   // #2239
        else
        {
            _core.Q4RecordMatmul(cmd, w.KProj, w.KQt, st.NormOutput, _ik!, outputDim: _dim, inputDim: _hidden, seqLen: seqLen);
            if (sparse)
                _core.Q4RecordMatmul(cmd, w.QProj, w.QQt, st.NormOutput, _iq!, outputDim: _heads * _dim, inputDim: _hidden, seqLen: seqLen);
        }
        KernelSupport.ComputeToComputeBarrier(cmd);   // the key projection is complete before the pool / ring-write kernels read it
        _core.Q4Stage("ar_ix_proj");

        // #2306: no per-position raw store. Complete blocks are pooled from the ring (the tail rows of earlier forwards) + this forward's keys, then the
        // forward's last rows replace the ring slots. The two are independent unless the forward is longer than the ring can hold apart from the tail.
        int firstBlock = first / _blockSize, endBlock = (first + seqLen) / _blockSize;
        long ringBase = ist.RingBase(ord);
        _k.RecordPool(cmd, ist.Ring, ringBase, _ik!, first, w.KGamma, ist.Pooled[ord], firstBlock, endBlock - firstBlock, _dim, _ropeDim, _blockSize, _eps, _theta);
        if (seqLen > Qwen4ExpQsaKernels.RingRows - _blockSize + 1) KernelSupport.ComputeToComputeBarrier(cmd);
        _k.RecordRingWrite(cmd, _ik!, ist.Ring, ringBase, first, seqLen, _dim);
        _core.Q4Stage("ar_ix_pool");
        // An F32 cache keeps the exact dense kernels below the budget. A narrow (F16 / Q8_0) cache below the budget takes the dense flash kernel
        // (#2239 P1) for prefill-sized chunks, else the gather kernel, which attends every block while a query's block count fits the budget (the
        // scoring below is skipped for those queries).
        if (!sparse && !kvNarrow)
        {
            KernelSupport.ComputeToComputeBarrier(cmd);
            return false;
        }
        if (!sparse && Qwen4ExpQsaKernels.DenseFlash > 0 && seqLen >= Qwen4ExpQsaKernels.DenseFlashMinQueries && _headDim == 256
            && _k.DenseFlashSupported(kvStorage, Qwen4ExpQsaKernels.DenseFlash))
        {
            KernelSupport.ComputeToComputeBarrier(cmd);
            _k.RecordDenseFlash(cmd, st.Q, kSrc, vSrc, st.AttnOutput, 0, seqLen, first, _attnHeads, _kvHeads, _headDim, kvStorage, Qwen4ExpQsaKernels.DenseFlash, tq);
            KernelSupport.ComputeToComputeBarrier(cmd);
            _core.Q4Stage("ar_dense_flash");
            return true;
        }

        if (sparse)
        {
            // Indexer queries: per-head RMSNorm, then NeoX RoPE at the query position (the Rope kernel also rotates its K operand: the
            // already-copied scratch key, which is dead after this point).
            var kern = _core.Q4Kernels;
            kern.RmsNorm.Record(cmd, _iq!, w.QGamma, _iq!, rowCount: seqLen * _heads, n: _dim, eps: _eps);
            KernelSupport.ComputeToComputeBarrier(cmd);
            kern.Rope.Record(cmd, _iq!, _ik!, st.PositionsBuffer, seqLen: seqLen, numHeads: _heads, numKvHeads: 1, headDim: _dim,
                ropeDim: _ropeDim, theta: _theta, variant: RopeF32Kernel.Variant.NeoX);
        }
        KernelSupport.ComputeToComputeBarrier(cmd);
        _core.Q4Stage("ar_ix_qrope");

        for (int q0 = 0; q0 < seqLen; q0 += _qc)
        {
            int n = Math.Min(_qc, seqLen - q0);
            int nbMax = (first + q0 + n) / _blockSize;
            if (nbMax > _budgetBlocks)
            {
                _k.RecordScore(cmd, _iq!, ist.Pooled[ord], _scores!, q0, n, first, _heads, _dim, _blockSize, _budgetBlocks, _nbCap, nbMax);
                KernelSupport.ComputeToComputeBarrier(cmd);
                _core.Q4Stage("ar_ix_score");
                _k.RecordSelect(cmd, _scores!, _sel!, q0, n, first, _blockSize, _budgetBlocks, _nbCap);
                KernelSupport.ComputeToComputeBarrier(cmd);
                _core.Q4Stage("ar_ix_select");
            }
            int splits = _k.UsesGqaGather(kvStorage, n, _attnHeads, _kvHeads, _headDim)
                ? (SplitsOverride > 0 ? Math.Min(SplitsOverride, Qwen4ExpQsaKernels.GqaMaxSplits) : Qwen4ExpQsaKernels.GqaSplitsFor(n, _kvHeads, MaxKeysFor(first + q0 + n - 1)))
                : SplitsFor(n);
            _k.RecordAttention(cmd, st.Q, kSrc, vSrc, _sel!, _partOut!, _partMs!, st.AttnOutput, q0, n, first, _attnHeads, _kvHeads,
                _headDim, _blockSize, _budgetBlocks, splits, kvStorage, _core.Q4StageProfiling ? _core.Q4Stage : null, tq);
            KernelSupport.ComputeToComputeBarrier(cmd);
            _core.Q4Stage("ar_gather_merge");
        }
        if (sparse) SparseLayerRecordings++;
        return true;
    }

    /// <inheritdoc/>
    public Qwen4ExpQsaKernels? F16Writer => _k.F16Supported || _k.Q8Supported ? _k : null;   // also the Q8_0 writer (#2254)

    /// <summary>True when the F16 KV / F16 raw-key kernels are available.</summary>
    internal bool F16Supported => _k.F16Supported;

    /// <summary>Builds the TurboQuant gather twin for <paramref name="layout"/> (#2299); throws when its SPIR-V is missing.</summary>
    internal void EnableTurboQuant(string spvDir, DotLLM.Core.Attention.TurboQuantLayout layout) => _k.EnableTurboQuant(spvDir, layout);

    /// <summary>True when the TurboQuant gather twin is built (#2299).</summary>
    internal bool TurboQuantSupported => _k.TurboQuantSupported;

    /// <summary>True when the Q8_0 KV kernels are available (#2254).</summary>
    internal bool Q8Supported => _k.Q8Supported;

    /// <summary>Test hook: the kernel set (dispatch counters).</summary>
    internal Qwen4ExpQsaKernels QsaKernels => _k;

    /// <summary>Drops every cached descriptor set of the QSA stages (call after a K/V or indexer buffer was re-created).</summary>
    internal void InvalidateDescriptorCaches() => _k.InvalidateDescriptorCache();

    /// <summary>Device bytes of the projection weights.</summary>
    public long WeightBytes => _w.Sum(x => x.Bytes);

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var w in _w) w.Dispose();
        _iq?.Dispose(); _ik?.Dispose(); _scores?.Dispose(); _sel?.Dispose(); _partOut?.Dispose(); _partMs?.Dispose();
        _k.Dispose();
    }
}
