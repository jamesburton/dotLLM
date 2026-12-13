using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using DotLLM.Core.Attention;

namespace DotLLM.Cpu.Kernels;

/// <summary>
/// Per-layer QSA indexer key cache: the block-pooled, normed and rotated indexer keys of every COMPLETE block plus the
/// raw keys of the incomplete tail block. Pooling precedes the norm and the rotation (pool-then-rope): block <c>b</c> is
/// <c>rope(rmsnorm(mean(raw[b*R .. b*R+R-1])), position = b*R)</c>. Because a block is pooled the moment its last raw key
/// arrives, chunked prefill and token-by-token decode produce identical pooled keys to a single shot.
/// </summary>
/// <remarks>
/// <para>Native memory (<see cref="Qwen4ExpNativeBuffer"/>), grown geometrically. Pooled block <c>b</c> is a pure function
/// of raw keys <c>R*b .. R*b+R-1</c> and is never modified once written, so rolling back to token count <c>C</c> only needs
/// the <b>tail</b> (the raw keys of the incomplete block at <c>C</c>) restored: pooled rows past <c>C / R</c> are simply
/// unreachable and are re-derived bit-identically by a replay.</para>
/// </remarks>
public sealed class Qwen4ExpIndexerCache : IDisposable
{
    private readonly Qwen4ExpNativeBuffer _pooled = new();
    private readonly Qwen4ExpRowStamps _poolStamps = new();   // content identity of the pooled rows (delta checkpoint, #840)
    private readonly Qwen4ExpNativeBuffer _tailRaw = new();
    private int _tailCount;

    // Row-snapshot recording (speculative verify): the pre-chunk tail and the chunk's raw keys.
    private readonly Qwen4ExpNativeBuffer _recPreTail = new();
    private readonly Qwen4ExpNativeBuffer _recChunk = new();
    private int _recPreTokens, _recPreTailCount, _recRows;

    /// <summary>Indexer key width (128 on the released model).</summary>
    public int HeadDim { get; }

    /// <summary>Tokens per pooled block (compress ratio, 4).</summary>
    public int BlockSize { get; }

    /// <summary>Total raw keys appended so far.</summary>
    public int TokenCount { get; private set; }

    /// <summary>Number of fully pooled blocks, <c>TokenCount / BlockSize</c>.</summary>
    public int CompleteBlocks => TokenCount / BlockSize;

    /// <summary>Pooled keys of the complete blocks, <c>[CompleteBlocks, HeadDim]</c>.</summary>
    public unsafe ReadOnlySpan<float> Pooled
        => CompleteBlocks == 0 ? default : new ReadOnlySpan<float>(_pooled.Pointer, CompleteBlocks * HeadDim);

    /// <summary>Resident bytes (pooled keys + tail + any row-snapshot scratch).</summary>
    public long Bytes => _pooled.Bytes + _tailRaw.Bytes + _recPreTail.Bytes + _recChunk.Bytes;

    /// <summary>Bytes of the pooled-key store (grows with context).</summary>
    public long PooledBytes => _pooled.Bytes;

    /// <summary>Bytes of the row-snapshot recording scratch.</summary>
    public long SnapshotScratchBytes => _recPreTail.Bytes + _recChunk.Bytes;

    /// <summary>Bytes of the tail block buffer (the part a checkpoint copies).</summary>
    public long TailBytes => (long)BlockSize * HeadDim * sizeof(float);

    /// <summary>Rows of the last recorded chunk that <see cref="RestoreToRow"/> can restore.</summary>
    public int RecordedRows => _recRows;

    /// <summary>When &gt; 0, the next <see cref="Append"/> records per-row snapshots for that many rows (set by the model).</summary>
    internal int RecordRowCount { get; set; }

    /// <summary>Creates an empty cache.</summary>
    /// <param name="headDim">Indexer key width.</param>
    /// <param name="blockSize">Tokens per pooled block.</param>
    public Qwen4ExpIndexerCache(int headDim, int blockSize)
    {
        if (headDim <= 0 || blockSize <= 0) throw new ArgumentOutOfRangeException();
        HeadDim = headDim;
        BlockSize = blockSize;
        _tailRaw.EnsureExact((long)blockSize * headDim);
        _pooled.EnsureCapacity(16L * headDim);
    }

    /// <summary>Back to an empty sequence.</summary>
    public void Reset()
    {
        TokenCount = 0;
        _tailCount = 0;
        _recRows = 0;
    }

    /// <summary>Pooled rows physically copied by the last <see cref="CopyFrom"/> (the rest were already identical).</summary>
    public long LastCopiedPooledRows => _poolStamps.LastCopiedRows;

    /// <summary>
    /// Makes this cache equal to <paramref name="other"/> (identical geometry): token count, tail, and the pooled blocks. Only the
    /// pooled blocks whose content stamps differ are copied (<see cref="Qwen4ExpRowStamps"/>), so syncing a checkpoint shell that
    /// last synced from (a descendant of) the same history costs a stamp compare, not a copy of the whole context. Correct for any
    /// pair of caches, including ones that diverged (the stamps identify content, not lineage).
    /// </summary>
    public unsafe void CopyFrom(Qwen4ExpIndexerCache other)
    {
        if (other.HeadDim != HeadDim || other.BlockSize != BlockSize) throw new ArgumentException("geometry mismatch.");
        int blocks = other.CompleteBlocks;
        if (blocks > 0)
        {
            _pooled.EnsureCapacity((long)blocks * HeadDim);
            Qwen4ExpRowStamps.DeltaCopy(other._poolStamps, _poolStamps, blocks, other._pooled.Pointer, _pooled.Pointer, HeadDim);
        }
        else _poolStamps.ResetCopied();
        CopyTailFrom(other);
    }

    /// <summary>
    /// Copies only the token count and the tail block of <paramref name="other"/> (checkpoint / rollback within one
    /// sequence: the pooled blocks below the restored count are already in place and immutable).
    /// </summary>
    public void CopyTailFrom(Qwen4ExpIndexerCache other)
    {
        if (other.HeadDim != HeadDim || other.BlockSize != BlockSize) throw new ArgumentException("geometry mismatch.");
        other._tailRaw.Slice(0, BlockSize * HeadDim).CopyTo(_tailRaw.Slice(0, BlockSize * HeadDim));
        _tailCount = other._tailCount;
        TokenCount = other.TokenCount;
        _recRows = 0;
    }

    /// <summary>
    /// Appends <paramref name="count"/> raw (un-normed, un-rotated) indexer keys and pools every block they complete.
    /// </summary>
    /// <param name="rawKeys">Raw keys <c>[count, HeadDim]</c>.</param>
    /// <param name="count">Number of keys.</param>
    /// <param name="kNormGamma">Folded gamma of the indexer key norm <c>[HeadDim]</c>.</param>
    /// <param name="eps">Norm epsilon.</param>
    /// <param name="ropeCos">cos table <c>[position, ropeDim/2]</c> (see <see cref="RoPE.PrecomputeFrequencyTable"/> with head dim = <paramref name="ropeDim"/>).</param>
    /// <param name="ropeSin">sin table.</param>
    /// <param name="ropeDim">Rotated leading dims (64); the remaining <c>HeadDim - ropeDim</c> pass through.</param>
    [SkipLocalsInit]
    public void Append(ReadOnlySpan<float> rawKeys, int count, ReadOnlySpan<float> kNormGamma, float eps,
                       ReadOnlySpan<float> ropeCos, ReadOnlySpan<float> ropeSin, int ropeDim)
    {
        int d = HeadDim;
        if (rawKeys.Length < (long)count * d) throw new ArgumentException("rawKeys too small.", nameof(rawKeys));
        int half = ropeDim / 2;
        if (RecordRowCount > 0) RecordChunk(rawKeys, count);
        Span<float> mean = stackalloc float[d];
        for (int i = 0; i < count; i++)
        {
            rawKeys.Slice(i * d, d).CopyTo(_tailRaw.Slice((long)_tailCount * d, d));
            _tailCount++;
            TokenCount++;
            if (_tailCount < BlockSize) continue;

            // Complete block: mean (float accumulation, as HF's .float().mean), norm, rotate at the block's first position.
            int block = TokenCount / BlockSize - 1;
            mean.Clear();
            for (int j = 0; j < BlockSize; j++) TensorPrimitives.Add(mean, _tailRaw.Slice((long)j * d, d), mean);
            TensorPrimitives.Multiply(mean, 1.0f / BlockSize, mean);
            _pooled.EnsureCapacity((long)(block + 1) * d);
            Span<float> dst = _pooled.Slice((long)block * d, d);
            RmsNorm.Execute(mean, kNormGamma, eps, dst);
            int startPos = block * BlockSize;
            if (ropeDim > 0)
                RoPE.ApplyRotationNeoX(dst.Slice(0, ropeDim), ropeCos.Slice(startPos * half, half),
                                       ropeSin.Slice(startPos * half, half), ropeDim);
            _poolStamps.Touch(block, 1);
            _tailCount = 0;
        }
    }

    private void RecordChunk(ReadOnlySpan<float> rawKeys, int count)
    {
        int d = HeadDim;
        _recPreTokens = TokenCount;
        _recPreTailCount = _tailCount;
        _recPreTail.EnsureExact((long)BlockSize * d);
        _tailRaw.Slice(0, BlockSize * d).CopyTo(_recPreTail.Slice(0, BlockSize * d));
        _recChunk.EnsureExact(Math.Max(1L, (long)count * d));
        rawKeys.Slice(0, count * d).CopyTo(_recChunk.Slice(0, count * d));
        _recRows = Math.Min(RecordRowCount, Math.Max(count - 1, 0));
    }

    /// <summary>
    /// Sets the cache to exactly what it was right after row <paramref name="row"/> of the last recorded chunk: token count
    /// <c>pre + row + 1</c> and the tail rebuilt from the pre-chunk tail and the recorded raw keys. Pooled blocks are
    /// untouched (append-only), so the result is bit-identical to a forward of only rows <c>0..row</c>.
    /// </summary>
    /// <param name="row">Row index in <c>[0, RecordedRows)</c>.</param>
    public void RestoreToRow(int row)
    {
        if ((uint)row >= (uint)_recRows) throw new InvalidOperationException($"No indexer row snapshot for row {row} ({_recRows} recorded).");
        int d = HeadDim, newCount = _recPreTokens + row + 1, tail = newCount % BlockSize;
        int preTailStart = _recPreTokens - _recPreTailCount;
        // The new tail is assembled in the (separate) live tail buffer from the recorded copies, never from itself.
        for (int j = 0; j < tail; j++)
        {
            int q = newCount - tail + j;
            var src = q < _recPreTokens
                ? _recPreTail.Slice((long)(q - preTailStart) * d, d)
                : _recChunk.Slice((long)(q - _recPreTokens) * d, d);
            src.CopyTo(_tailRaw.Slice((long)j * d, d));
        }
        _tailCount = tail;
        TokenCount = newCount;
    }

    /// <summary>Drops recorded row snapshots (a later forward invalidates them).</summary>
    internal void InvalidateRows() => _recRows = 0;

    /// <inheritdoc/>
    public void Dispose()
    {
        _pooled.Dispose(); _tailRaw.Dispose(); _recPreTail.Dispose(); _recChunk.Dispose();
    }
}

/// <summary>
/// Per-sequence, per-layer state of a Qwen4-Exp QSA attention layer: the indexer key cache and, when no engine
/// <see cref="DotLLM.Core.Attention.IKvCache"/> carries the K/V rows, a native position-indexed K/V store.
/// </summary>
/// <remarks>
/// <para><see cref="Length"/> is the indexer's token count: the single source of truth for the layer's position, valid in both
/// modes. The own K/V store (<see cref="Keys"/>/<see cref="Values"/>) is allocated lazily on the first <see cref="AppendKv"/>,
/// so a state driven through an engine KV cache never pays for it. Position-indexed: rolling back is a length change.</para>
/// </remarks>
public sealed unsafe class Qwen4ExpQsaState : IDisposable
{
    private readonly Qwen4ExpNativeBuffer _k = new(), _v = new();
    private readonly Qwen4ExpRowStamps _kStamps = new(), _vStamps = new();   // content identity of the own K/V rows (#840)

    /// <summary>Cached tokens (the indexer's token count).</summary>
    public int Length => Indexer.TokenCount;

    /// <summary>Indexer key cache of this layer.</summary>
    public Qwen4ExpIndexerCache Indexer { get; }

    /// <summary>KV row width <c>numKvHeads * headDim</c>.</summary>
    public int KvStride { get; }

    /// <summary>Creates an empty state.</summary>
    public Qwen4ExpQsaState(int kvStride, int indexerHeadDim, int blockSize)
    {
        KvStride = kvStride;
        Indexer = new Qwen4ExpIndexerCache(indexerHeadDim, blockSize);
    }

    /// <summary>Own-store keys <c>[Length, KvStride]</c> (empty when the K/V rows live in an engine KV cache).</summary>
    public unsafe ReadOnlySpan<float> Keys
        => _k.Pointer == null ? default : new ReadOnlySpan<float>(_k.Pointer, Length * KvStride);

    /// <summary>Own-store values <c>[Length, KvStride]</c>.</summary>
    public unsafe ReadOnlySpan<float> Values
        => _v.Pointer == null ? default : new ReadOnlySpan<float>(_v.Pointer, Length * KvStride);

    /// <summary>Resident bytes (own K/V store + indexer).</summary>
    public long Bytes => _k.Bytes + _v.Bytes + Indexer.Bytes;

    /// <summary>Back to an empty sequence.</summary>
    public void Reset() => Indexer.Reset();

    /// <summary>Copies another state of identical geometry (own K/V rows below <c>other.Length</c> and the indexer).</summary>
    public unsafe void CopyFrom(Qwen4ExpQsaState other)
    {
        long floats = (long)other.Length * KvStride;
        if (floats > 0 && other._k.Pointer != null)
        {
            _k.EnsureCapacity(floats); _v.EnsureCapacity(floats);
            Qwen4ExpRowStamps.DeltaCopy(other._kStamps, _kStamps, other.Length, other._k.Pointer, _k.Pointer, KvStride);
            Qwen4ExpRowStamps.DeltaCopy(other._vStamps, _vStamps, other.Length, other._v.Pointer, _v.Pointer, KvStride);
        }
        Indexer.CopyFrom(other.Indexer);
    }

    /// <summary>
    /// Appends <paramref name="count"/> K/V rows to the own store at row <see cref="Length"/>. Call BEFORE
    /// <see cref="Qwen4ExpIndexerCache.Append"/> (which advances <see cref="Length"/>).
    /// </summary>
    public void AppendKv(ReadOnlySpan<float> k, ReadOnlySpan<float> v, int count)
    {
        long end = (long)(Length + count) * KvStride;
        _k.EnsureCapacity(end); _v.EnsureCapacity(end);
        k.Slice(0, count * KvStride).CopyTo(_k.Slice((long)Length * KvStride, count * KvStride));
        v.Slice(0, count * KvStride).CopyTo(_v.Slice((long)Length * KvStride, count * KvStride));
        _kStamps.Touch(Length, count); _vStamps.Touch(Length, count);
    }

    /// <inheritdoc/>
    public void Dispose() { _k.Dispose(); _v.Dispose(); Indexer.Dispose(); }
}

/// <summary>
/// Position-indexed K/V store of a QSA layer that attends DENSELY (no indexer): the MTP draft head's cache. Rolling back is a length
/// change, so speculative draft rows are simply overwritten when their cells are processed again.
/// </summary>
public sealed unsafe class Qwen4ExpDenseKv : IDisposable
{
    private readonly Qwen4ExpNativeBuffer _k = new(), _v = new();
    private ITurboQuantKvCache? _tq;

    /// <summary>KV row width <c>numKvHeads * headDim</c>.</summary>
    public int KvStride { get; }

    /// <summary>Cells held (the next write slot).</summary>
    public int Length { get; private set; }

    /// <summary>Creates an empty store.</summary>
    /// <param name="kvStride">KV row width.</param>
    public Qwen4ExpDenseKv(int kvStride)
    {
        if (kvStride <= 0) throw new ArgumentOutOfRangeException(nameof(kvStride));
        KvStride = kvStride;
    }

    /// <summary>
    /// The TurboQuant code store holding the cells (one layer: codes + norms), or null when the cells are F32 (#2299). While set, <see cref="Keys"/> /
    /// <see cref="Values"/> are empty: nothing is decoded into a history, attention reads the codes.
    /// </summary>
    public ITurboQuantKvCache? TurboQuant => _tq;

    /// <summary>
    /// Chooses the cell format for an EMPTY store: codes of the trunk cache's codec (<paramref name="trunk"/> non-null; the head gets its own one-layer cache
    /// built from the trunk's, so bits, seed and norm format are the trunk's by construction), or F32 (<paramref name="trunk"/> null). Idempotent when the
    /// store already holds that codec. A store that already holds cells cannot change format (the cells would be lost or decoded).
    /// </summary>
    /// <param name="trunk">The trunk's in-place cache, or null for F32 cells.</param>
    /// <param name="maxCells">Cells the code store must hold.</param>
    public void UseFormatOf(ITurboQuantKvCache? trunk, int maxCells)
    {
        if (trunk is null)
        {
            if (_tq is null) return;
            if (Length > 0) throw new InvalidOperationException("The MTP head already holds TurboQuant cells; it cannot switch to F32 cells.");
            _tq.Dispose(); _tq = null;
            return;
        }
        if (_tq is not null && _tq.HasSameCodec(trunk) && _tq.MaxLength >= maxCells) return;
        if (Length > 0)
            throw new InvalidOperationException("The MTP head already holds cells in another KV format or codec; it cannot adopt the trunk's.");
        _tq?.Dispose();
        _tq = trunk.CreateCompanion(1, Math.Max(maxCells, 1));
    }

    /// <summary>Keys <c>[Length, KvStride]</c> (F32 cells only; empty in TurboQuant mode).</summary>
    public ReadOnlySpan<float> Keys => _k.Pointer == null ? default : new ReadOnlySpan<float>(_k.Pointer, Length * KvStride);

    /// <summary>Values <c>[Length, KvStride]</c> (F32 cells only; empty in TurboQuant mode).</summary>
    public ReadOnlySpan<float> Values => _v.Pointer == null ? default : new ReadOnlySpan<float>(_v.Pointer, Length * KvStride);

    /// <summary>Resident bytes.</summary>
    public long Bytes => _k.Bytes + _v.Bytes + (_tq?.AllocatedBytes ?? 0);

    /// <summary>Drops every cell at or beyond <paramref name="length"/> (a length change; the rows stay until overwritten).</summary>
    public void Truncate(int length)
    {
        if ((uint)length > (uint)Length) throw new ArgumentOutOfRangeException(nameof(length), $"{length} is beyond the {Length} held cells.");
        Length = length;
        _tq?.Rollback(length);   // codes and norms are position-indexed and self-contained: a rollback is a length change, the next encode overwrites both
    }

    /// <summary>Appends <paramref name="count"/> K/V rows at <see cref="Length"/> (encoded to codes + norms in TurboQuant mode).</summary>
    public unsafe void Append(ReadOnlySpan<float> k, ReadOnlySpan<float> v, int count)
    {
        if (_tq is not null)
        {
            int[] positions = System.Buffers.ArrayPool<int>.Shared.Rent(count);
            try
            {
                for (int i = 0; i < count; i++) positions[i] = Length + i;
                fixed (float* kp = k) fixed (float* vp = v)
                    _tq.Update(new DotLLM.Core.Tensors.TensorRef(count, KvStride, DotLLM.Core.Tensors.DType.Float32, -1, (nint)kp),
                               new DotLLM.Core.Tensors.TensorRef(count, KvStride, DotLLM.Core.Tensors.DType.Float32, -1, (nint)vp),
                               positions.AsSpan(0, count), 0);
            }
            finally { System.Buffers.ArrayPool<int>.Shared.Return(positions); }
            Length += count;
            return;
        }
        long end = (long)(Length + count) * KvStride;
        _k.EnsureCapacity(end); _v.EnsureCapacity(end);
        k.Slice(0, count * KvStride).CopyTo(_k.Slice((long)Length * KvStride, count * KvStride));
        v.Slice(0, count * KvStride).CopyTo(_v.Slice((long)Length * KvStride, count * KvStride));
        Length += count;
    }

    /// <inheritdoc/>
    public void Dispose() { _k.Dispose(); _v.Dispose(); _tq?.Dispose(); _tq = null; }
}

/// <summary>
/// Qwen4-Exp QSA (query-sparse attention) kernels: the block-pooled relu-sum indexer with top-k + incomplete tail, and
/// GQA over the selected keys. Verified against HF <c>Qwen4ExpTextQSAIndexer</c> (eager) and llama.cpp
/// <c>build_qsa_sel</c> / <c>build_attn_qsa</c>.
/// </summary>
/// <remarks>
/// <para>
/// For a query at absolute position <c>p</c> (<c>n = p+1</c> visible tokens) the visible tokens are grouped from the start
/// into blocks of <c>R</c> (4); <c>nb = floor(n / R)</c> blocks are complete and the remaining <c>n mod R</c> tokens are the
/// tail. Block score is <c>sum_h relu(q_h · k_block) / sqrt(D)</c>; the top <c>min(budget/R, nb)</c> blocks plus ALL tail
/// tokens are attended. Ties break toward the lower block index (HF's <c>torch.topk</c> tie order is unspecified).
/// </para>
/// <para>
/// <b>Dense equivalence.</b> When <c>nb &lt;= budget/R</c> every complete block is selected, so the keys attended are exactly
/// <c>0..p</c> and QSA == dense causal attention. That holds for <c>n &lt;= budget + R - 1</c> (2051 tokens on the released
/// model); the scoring/top-k is skipped in that regime without changing the result. Selected keys are visited in ascending
/// position order, so the fully-selected case is bitwise identical to the forced-dense path.
/// </para>
/// </remarks>
public static class Qwen4ExpQsa
{
    /// <summary>
    /// Scores every visible complete block for one query token and returns the selected block ids in ascending order.
    /// </summary>
    /// <param name="q">The token's indexer queries, normed and rotated, <c>[heads, headDim]</c>.</param>
    /// <param name="heads">Indexer query heads (4).</param>
    /// <param name="headDim">Indexer head width (128).</param>
    /// <param name="pooled">Pooled keys <c>[>= visibleBlocks, headDim]</c>.</param>
    /// <param name="visibleBlocks">Complete blocks visible to this query.</param>
    /// <param name="budgetBlocks">Blocks to keep (<c>indexer.top_k / compress_ratio</c>, 512).</param>
    /// <param name="selected">Output block ids, ascending; needs <c>min(budgetBlocks, visibleBlocks)</c> slots.</param>
    /// <param name="scores">Scratch array <c>[>= visibleBlocks]</c>; holds the block scores afterwards (unset when everything is selected).</param>
    /// <returns>Number of selected blocks.</returns>
    [SkipLocalsInit]
    public static int SelectBlocks(ReadOnlySpan<float> q, int heads, int headDim, ReadOnlySpan<float> pooled,
                                   int visibleBlocks, int budgetBlocks, Span<int> selected, float[] scores)
    {
        int take = Math.Min(budgetBlocks, visibleBlocks);
        if (take == visibleBlocks)
        {
            for (int b = 0; b < visibleBlocks; b++) selected[b] = b;   // everything selected: scoring cannot change the set
            return take;
        }

        float inv = 1.0f / MathF.Sqrt(headDim);
        for (int b = 0; b < visibleBlocks; b++)
        {
            ReadOnlySpan<float> kb = pooled.Slice(b * headDim, headDim);
            float s = 0;
            for (int h = 0; h < heads; h++)
            {
                float dot = TensorPrimitives.Dot(q.Slice(h * headDim, headDim), kb);
                if (dot > 0) s += dot;
            }
            scores[b] = s * inv;
        }

        int[] order = ArrayPool<int>.Shared.Rent(visibleBlocks);
        try
        {
            for (int b = 0; b < visibleBlocks; b++) order[b] = b;
            // Top `take` by (score desc, index asc). Full sort: oracle clarity over speed (visibleBlocks <= 65536).
            Array.Sort(order, 0, visibleBlocks, Comparer<int>.Create((a, b) =>
            {
                int c = scores[b].CompareTo(scores[a]);   // higher score first
                return c != 0 ? c : a.CompareTo(b);
            }));
            order.AsSpan(0, take).CopyTo(selected);
            selected.Slice(0, take).Sort();
        }
        finally
        {
            ArrayPool<int>.Shared.Return(order);
        }
        return take;
    }

    /// <summary>Scalar reference of <see cref="SelectBlocks"/> scoring (double accumulation) for tests.</summary>
    internal static void ScoreBlocksScalar(ReadOnlySpan<float> q, int heads, int headDim, ReadOnlySpan<float> pooled,
                                           int visibleBlocks, Span<float> scores)
    {
        for (int b = 0; b < visibleBlocks; b++)
        {
            double s = 0;
            for (int h = 0; h < heads; h++)
            {
                double dot = 0;
                for (int i = 0; i < headDim; i++) dot += (double)q[h * headDim + i] * pooled[b * headDim + i];
                if (dot > 0) s += dot;
            }
            scores[b] = (float)(s / Math.Sqrt(headDim));
        }
    }

    /// <summary>
    /// Fills <paramref name="keyIdx"/> with the attended key positions for a query at <paramref name="position"/>:
    /// selected blocks' tokens (ascending) then the tail. With <paramref name="selectedBlocks"/> empty and
    /// <paramref name="dense"/> true it is simply <c>0..position</c>.
    /// </summary>
    /// <returns>Number of keys.</returns>
    public static int BuildKeyList(int position, int blockSize, bool dense, ReadOnlySpan<int> selectedBlocks, Span<int> keyIdx)
    {
        int n = position + 1;
        if (dense)
        {
            for (int i = 0; i < n; i++) keyIdx[i] = i;
            return n;
        }
        int count = 0;
        foreach (int b in selectedBlocks)
            for (int j = 0; j < blockSize; j++) keyIdx[count++] = b * blockSize + j;
        for (int i = (n / blockSize) * blockSize; i < n; i++) keyIdx[count++] = i;
        return count;
    }

    /// <summary>
    /// GQA attention of one query token over an explicit key list: per head, softmax of scaled dot products then
    /// the weighted value sum. Head <c>h</c> reads KV head <c>h / (numHeads / numKvHeads)</c>.
    /// </summary>
    /// <param name="q">The token's queries <c>[numHeads, headDim]</c> (normed, rotated).</param>
    /// <param name="keys">Cached keys <c>[*, numKvHeads * headDim]</c>.</param>
    /// <param name="values">Cached values.</param>
    /// <param name="keyIdx">Attended positions.</param>
    /// <param name="numHeads">Query heads.</param>
    /// <param name="numKvHeads">KV heads.</param>
    /// <param name="headDim">Head width.</param>
    /// <param name="scale">Softmax scale (<c>1/sqrt(headDim)</c>).</param>
    /// <param name="output">Destination <c>[numHeads, headDim]</c>.</param>
    /// <param name="scores">Scratch <c>[keyIdx.Length * (numHeads / numKvHeads)]</c> for the KV-head-grouped loop (#2239); a shorter span, or one query head per KV head, runs <see cref="AttendKeysPerHead"/>.</param>
    [SkipLocalsInit]
    public static void AttendKeys(ReadOnlySpan<float> q, ReadOnlySpan<float> keys, ReadOnlySpan<float> values,
                                  ReadOnlySpan<int> keyIdx, int numHeads, int numKvHeads, int headDim, float scale,
                                  Span<float> output, Span<float> scores)
    {
        int group = numHeads / numKvHeads;
        int n = keyIdx.Length;
        if (group <= 1 || group > 64 || scores.Length < (long)group * n || !GroupedGather)
        {
            AttendKeysPerHead(q, keys, values, keyIdx, numHeads, numKvHeads, headDim, scale, output, scores);
            return;
        }
        // KV-head-grouped loop (#2239, the CPU twin of the grouped GPU gather): every cached K / V row of a KV head is read once for all of its query heads
        // instead of once per head. Each (head, key) dot product, each head's softmax and each head's value accumulation (ascending key order) are the same
        // operations as in AttendKeysPerHead, so the result is bit-identical; only the loop nest changes.
        int kvStride = numKvHeads * headDim;
        Span<float> max = stackalloc float[group], sum = stackalloc float[group];
        for (int kvh = 0; kvh < numKvHeads; kvh++)
        {
            int h0 = kvh * group;
            max.Fill(float.NegativeInfinity);
            for (int i = 0; i < n; i++)
            {
                ReadOnlySpan<float> kRow = keys.Slice(keyIdx[i] * kvStride + kvh * headDim, headDim);
                for (int g = 0; g < group; g++)
                {
                    float s = TensorPrimitives.Dot(q.Slice((h0 + g) * headDim, headDim), kRow) * scale;
                    scores[g * n + i] = s;
                    if (s > max[g]) max[g] = s;
                }
            }
            for (int g = 0; g < group; g++)
            {
                float sm = 0, mg = max[g];
                Span<float> sg = scores.Slice(g * n, n);
                for (int i = 0; i < n; i++)
                {
                    float e = MathF.Exp(sg[i] - mg);
                    sg[i] = e;
                    sm += e;
                }
                sum[g] = sm;
                output.Slice((h0 + g) * headDim, headDim).Clear();
            }
            for (int i = 0; i < n; i++)
            {
                ReadOnlySpan<float> vRow = values.Slice(keyIdx[i] * kvStride + kvh * headDim, headDim);
                for (int g = 0; g < group; g++)
                {
                    Span<float> o = output.Slice((h0 + g) * headDim, headDim);
                    TensorPrimitives.MultiplyAdd(vRow, scores[g * n + i] / sum[g], o, o);
                }
            }
        }
    }

    /// <summary>
    /// GQA attention of one query token over an explicit key list that lives in an in-place TurboQuant cache (#2299): the CODE-SPACE twin of
    /// <see cref="AttendKeys"/>. <paramref name="qRot"/> is the query already rotated into K code space (<see cref="TurboQuantRotation.RotateQueryInPlace"/>);
    /// each listed K / V head vector is decoded one at a time into a <c>headDim</c>-float row (<c>norm * centroid[code]</c>, the bounded per-worker row
    /// <c>Attention.ExecuteTurboQuant</c> uses: no decoded history, no scratch the size of the key list), and the value sum is accumulated in code space.
    /// <paramref name="output"/> is therefore in V code space: the caller rotates it back (<see cref="TurboQuantRotation.RotateOutputInPlace"/>) BEFORE the
    /// sigmoid gate, which is elementwise in the original space and does not commute with the rotation.
    /// Same loop nest, same softmax and same accumulation order as the grouped <see cref="AttendKeys"/>; only the row load differs.
    /// </summary>
    /// <param name="qRot">The token's rotated queries <c>[numHeads, headDim]</c>.</param>
    /// <param name="cache">The in-place cache holding the keys.</param>
    /// <param name="slot">Layer slot inside <paramref name="cache"/>.</param>
    /// <param name="keyIdx">Attended positions (any order; selected blocks are gathered, not a range).</param>
    /// <param name="numHeads">Query heads.</param>
    /// <param name="numKvHeads">KV heads (must equal the cache layout).</param>
    /// <param name="headDim">Head width (must equal the cache layout).</param>
    /// <param name="scale">Softmax scale.</param>
    /// <param name="output">Destination <c>[numHeads, headDim]</c>, in V code space.</param>
    /// <param name="scores">Scratch <c>[keyIdx.Length * (numHeads / numKvHeads)]</c>.</param>
    [SkipLocalsInit]
    internal static unsafe void AttendKeysTurboQuant(ReadOnlySpan<float> qRot, ITurboQuantKvCache cache, int slot, ReadOnlySpan<int> keyIdx,
                                                     int numHeads, int numKvHeads, int headDim, float scale, Span<float> output, Span<float> scores)
    {
        var layout = cache.Layout;
        if (layout.HeadDim != headDim || layout.NumKvHeads != numKvHeads)
            throw new ArgumentException($"Cache layout ({layout.NumKvHeads} kv heads x {layout.HeadDim}) does not match the call ({numKvHeads} x {headDim}).", nameof(cache));
        int group = numHeads / numKvHeads, n = keyIdx.Length;
        if (group < 1 || numHeads % numKvHeads != 0 || group > 64)
            throw new ArgumentException($"{numHeads} query heads over {numKvHeads} KV heads is not a supported GQA grouping.");
        if (scores.Length < (long)group * n) throw new ArgumentException("scores scratch is too small.", nameof(scores));
        int vecBytes = layout.CodeUintsPerVec * 4, normBytes = layout.NormBytes, bits = layout.MseBits;
        var normFormat = layout.Norm;
        byte* kCodes = (byte*)cache.GetQuantizedKeysPtr(slot), vCodes = (byte*)cache.GetQuantizedValuesPtr(slot);
        byte* kNorms = (byte*)cache.GetKeyNormsPtr(slot), vNorms = (byte*)cache.GetValueNormsPtr(slot);
        float* row = stackalloc float[headDim];
        float* lut = stackalloc float[16];
        Span<float> max = stackalloc float[group], sum = stackalloc float[group];
        var rowSpan = new ReadOnlySpan<float>(row, headDim);
        fixed (float* centroids = cache.Centroids)
        {
            for (int kvh = 0; kvh < numKvHeads; kvh++)
            {
                int h0 = kvh * group;
                max.Fill(float.NegativeInfinity);
                for (int i = 0; i < n; i++)
                {
                    long vec = (long)keyIdx[i] * numKvHeads + kvh;
                    float norm = TurboQuantNormDecoder.Decode(normFormat, kNorms + vec * normBytes, normBytes);
                    Attention.DecodeTurboQuantVector(norm, bits, centroids, (uint*)(kCodes + vec * vecBytes), headDim, row, lut);
                    for (int g = 0; g < group; g++)
                    {
                        float s = TensorPrimitives.Dot(qRot.Slice((h0 + g) * headDim, headDim), rowSpan) * scale;
                        scores[g * n + i] = s;
                        if (s > max[g]) max[g] = s;
                    }
                }
                for (int g = 0; g < group; g++)
                {
                    float sm = 0, mg = max[g];
                    Span<float> sg = scores.Slice(g * n, n);
                    for (int i = 0; i < n; i++)
                    {
                        float e = MathF.Exp(sg[i] - mg);
                        sg[i] = e;
                        sm += e;
                    }
                    sum[g] = sm;
                    output.Slice((h0 + g) * headDim, headDim).Clear();
                }
                for (int i = 0; i < n; i++)
                {
                    long vec = (long)keyIdx[i] * numKvHeads + kvh;
                    float norm = TurboQuantNormDecoder.Decode(normFormat, vNorms + vec * normBytes, normBytes);
                    Attention.DecodeTurboQuantVector(norm, bits, centroids, (uint*)(vCodes + vec * vecBytes), headDim, row, lut);
                    for (int g = 0; g < group; g++)
                    {
                        Span<float> o = output.Slice((h0 + g) * headDim, headDim);
                        TensorPrimitives.MultiplyAdd(rowSpan, scores[g * n + i] / sum[g], o, o);
                    }
                }
            }
        }
    }

    /// <summary>Whether <see cref="AttendKeys"/> uses the KV-head-grouped loop (default; <c>DOTLLM_QSA_GROUPED_GATHER=0</c> keeps the per-head loop, for A/B).</summary>
    internal static bool GroupedGather { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_QSA_GROUPED_GATHER") != "0";

    /// <summary>The per-head loop (the original form, and the reference the grouped loop is checked bit-for-bit against): scratch <c>[keyIdx.Length]</c>.</summary>
    [SkipLocalsInit]
    internal static void AttendKeysPerHead(ReadOnlySpan<float> q, ReadOnlySpan<float> keys, ReadOnlySpan<float> values,
                                           ReadOnlySpan<int> keyIdx, int numHeads, int numKvHeads, int headDim, float scale,
                                           Span<float> output, Span<float> scores)
    {
        int group = numHeads / numKvHeads;
        int kvStride = numKvHeads * headDim;
        int n = keyIdx.Length;
        for (int h = 0; h < numHeads; h++)
        {
            int kvh = h / group;
            ReadOnlySpan<float> qh = q.Slice(h * headDim, headDim);
            float max = float.NegativeInfinity;
            for (int i = 0; i < n; i++)
            {
                float s = TensorPrimitives.Dot(qh, keys.Slice(keyIdx[i] * kvStride + kvh * headDim, headDim)) * scale;
                scores[i] = s;
                if (s > max) max = s;
            }
            float sum = 0;
            for (int i = 0; i < n; i++)
            {
                float e = MathF.Exp(scores[i] - max);
                scores[i] = e;
                sum += e;
            }
            Span<float> o = output.Slice(h * headDim, headDim);
            o.Clear();
            for (int i = 0; i < n; i++)
                TensorPrimitives.MultiplyAdd(values.Slice(keyIdx[i] * kvStride + kvh * headDim, headDim),
                                             scores[i] / sum, o, o);
        }
    }
}

/// <summary>
/// One Qwen4-Exp QSA attention layer (CPU reference): fused <c>[q|gate]</c> projection, per-head QK RMSNorm, partial NeoX
/// RoPE, indexer (pooled-key cache + top-k + tail), GQA over the selected keys, <c>sigmoid(gate)</c>, output projection.
/// Projections are quant-aware callbacks so the model owns GEMM dispatch (F32 in tests).
/// </summary>
public sealed class Qwen4ExpQsaLayer
{
    private readonly int _hidden, _numHeads, _numKvHeads, _headDim, _ropeDim, _idxHeads, _idxDim, _blockSize, _budgetBlocks;
    private readonly float _eps;
    private readonly float[] _qNorm, _kNorm, _idxQNorm, _idxKNorm, _ropeCos, _ropeSin;
    private readonly Qwen4ExpProjection _qProj, _kProj, _vProj, _oProj, _idxQProj, _idxKProj;

    /// <summary>Receives the selected block ids (ascending) of every SPARSE query row, on the thread that runs <see cref="Forward"/> (test seam, #2299).</summary>
    internal delegate void SelectionObserver(int position, ReadOnlySpan<int> selectedBlocks);

    [ThreadStatic] private static SelectionObserver? s_selectionObserver;

    /// <summary>
    /// Test seam (#2299): when set on the calling thread, every sparse row (one whose key list is a selection, not the whole prefix) reports its position
    /// and selected blocks before it attends. A fixture that claims to exercise sparse attention uses it to show the selection is real and not a prefix.
    /// Thread-local, so parallel tests cannot see each other's rows; null (the default) costs one thread-local read per sparse row.
    /// </summary>
    internal static SelectionObserver? Observer { get => s_selectionObserver; set => s_selectionObserver = value; }

    /// <summary>When true the indexer is bypassed and every query attends densely (diagnostic; differs from QSA beyond the budget).</summary>
    public bool ForceDense { get; set; }

    /// <summary>Token budget (<c>indexer.top_k</c>); contexts up to <c>budget + blockSize - 1</c> tokens are exactly dense.</summary>
    public int BudgetTokens => _budgetBlocks * _blockSize;

    /// <summary>Creates the layer.</summary>
    /// <param name="hidden">Hidden size (block input width).</param>
    /// <param name="numHeads">Query heads (24).</param>
    /// <param name="numKvHeads">KV heads (2).</param>
    /// <param name="headDim">Attention head width (256).</param>
    /// <param name="ropeDim">Rotated dims (64) for both the attention and the indexer.</param>
    /// <param name="indexerHeads">Indexer query heads (4).</param>
    /// <param name="indexerDim">Indexer head width (128).</param>
    /// <param name="blockSize">Pool block size (4).</param>
    /// <param name="budgetTokens">Token budget (2048).</param>
    /// <param name="eps">Norm epsilon.</param>
    /// <param name="qNorm">Folded per-head Q norm gamma <c>[headDim]</c>.</param>
    /// <param name="kNorm">Folded per-head K norm gamma.</param>
    /// <param name="indexerQNorm">Folded indexer query norm gamma <c>[indexerDim]</c>.</param>
    /// <param name="indexerKNorm">Folded indexer key norm gamma.</param>
    /// <param name="ropeCos">cos table <c>[position, ropeDim/2]</c>.</param>
    /// <param name="ropeSin">sin table.</param>
    /// <param name="qProj">Fused <c>[q|gate]</c> projection (<c>hidden -&gt; 2*numHeads*headDim</c>, interleaved per head).</param>
    /// <param name="kProj">K projection.</param>
    /// <param name="vProj">V projection.</param>
    /// <param name="oProj">Output projection (<c>numHeads*headDim -&gt; hidden</c>).</param>
    /// <param name="indexerQProj">Indexer query projection (<c>hidden -&gt; indexerHeads*indexerDim</c>).</param>
    /// <param name="indexerKProj">Indexer key projection (<c>hidden -&gt; indexerDim</c>).</param>
    public Qwen4ExpQsaLayer(int hidden, int numHeads, int numKvHeads, int headDim, int ropeDim,
                            int indexerHeads, int indexerDim, int blockSize, int budgetTokens, float eps,
                            float[] qNorm, float[] kNorm, float[] indexerQNorm, float[] indexerKNorm,
                            float[] ropeCos, float[] ropeSin,
                            Qwen4ExpProjection qProj, Qwen4ExpProjection kProj, Qwen4ExpProjection vProj,
                            Qwen4ExpProjection oProj, Qwen4ExpProjection indexerQProj, Qwen4ExpProjection indexerKProj)
    {
        if (budgetTokens % blockSize != 0) throw new ArgumentException("budget must be a multiple of the block size.");
        if (ropeDim > indexerDim || ropeDim > headDim) throw new ArgumentException("ropeDim must fit both heads.");
        _hidden = hidden; _numHeads = numHeads; _numKvHeads = numKvHeads; _headDim = headDim; _ropeDim = ropeDim;
        _idxHeads = indexerHeads; _idxDim = indexerDim; _blockSize = blockSize; _budgetBlocks = budgetTokens / blockSize;
        _eps = eps; _qNorm = qNorm; _kNorm = kNorm; _idxQNorm = indexerQNorm; _idxKNorm = indexerKNorm;
        _ropeCos = ropeCos; _ropeSin = ropeSin;
        _qProj = qProj; _kProj = kProj; _vProj = vProj; _oProj = oProj; _idxQProj = indexerQProj; _idxKProj = indexerKProj;
    }

    /// <summary>Allocates an empty per-sequence state for this layer.</summary>
    public Qwen4ExpQsaState CreateState() => new(_numKvHeads * _headDim, _idxDim, _blockSize);

    /// <summary>KV row width <c>numKvHeads * headDim</c> of this layer.</summary>
    public int KvStride => _numKvHeads * _headDim;

    /// <summary>
    /// Runs the layer on a chunk of <paramref name="tokens"/> block-input rows (positions continue from <c>state.Length</c>)
    /// and appends their K/V and indexer keys to <paramref name="state"/>.
    /// </summary>
    /// <param name="x">Block input <c>[tokens, hidden]</c>.</param>
    /// <param name="tokens">Chunk length.</param>
    /// <param name="state">Per-sequence state.</param>
    /// <param name="output">Destination <c>[tokens, hidden]</c>.</param>
    /// <param name="kvCache">Engine KV cache carrying this layer's K/V rows at <paramref name="kvSlot"/> (null: the state's own native store).
    /// Rows <c>state.Length .. state.Length + tokens - 1</c> are written; the cache must already hold at least <c>state.Length</c> rows.</param>
    /// <param name="kvSlot">Layer slot inside <paramref name="kvCache"/> (the QSA ordinal).</param>
    [SkipLocalsInit]
    public unsafe void Forward(ReadOnlySpan<float> x, int tokens, Qwen4ExpQsaState state, Span<float> output,
                               DotLLM.Core.Attention.IKvCache? kvCache = null, int kvSlot = 0)
    {
        int nH = _numHeads, nKv = _numKvHeads, d = _headDim;
        int qElems = nH * d, kvElems = nKv * d, idxQElems = _idxHeads * _idxDim;
        int first = state.Length;
        int half = _ropeDim / 2;
        if ((long)(first + tokens) * half > _ropeCos.Length)
            throw new ArgumentOutOfRangeException(nameof(tokens), "position exceeds the RoPE table.");

        float[] qg = ArrayPool<float>.Shared.Rent(tokens * 2 * qElems);
        float[] q = ArrayPool<float>.Shared.Rent(tokens * qElems);
        float[] gate = ArrayPool<float>.Shared.Rent(tokens * qElems);
        float[] k = ArrayPool<float>.Shared.Rent(tokens * kvElems);
        float[] v = ArrayPool<float>.Shared.Rent(tokens * kvElems);
        float[] iq = ArrayPool<float>.Shared.Rent(tokens * idxQElems);
        float[] ik = ArrayPool<float>.Shared.Rent(tokens * _idxDim);
        float[] attn = ArrayPool<float>.Shared.Rent(tokens * qElems);
        try
        {
            // ── projections ──
            _qProj(x, qg.AsSpan(0, tokens * 2 * qElems), tokens);
            for (int t = 0; t < tokens; t++)
            for (int h = 0; h < nH; h++)
            {
                qg.AsSpan(t * 2 * qElems + h * 2 * d, d).CopyTo(q.AsSpan(t * qElems + h * d, d));
                qg.AsSpan(t * 2 * qElems + h * 2 * d + d, d).CopyTo(gate.AsSpan(t * qElems + h * d, d));
            }
            _kProj(x, k.AsSpan(0, tokens * kvElems), tokens);
            _vProj(x, v.AsSpan(0, tokens * kvElems), tokens);
            _idxQProj(x, iq.AsSpan(0, tokens * idxQElems), tokens);
            _idxKProj(x, ik.AsSpan(0, tokens * _idxDim), tokens);

            // ── per-head QK norm, partial NeoX rope ──
            NormHeads(q, tokens, nH, d, _qNorm);
            NormHeads(k, tokens, nKv, d, _kNorm);
            NormHeads(iq, tokens, _idxHeads, _idxDim, _idxQNorm);
            for (int t = 0; t < tokens; t++)
            {
                int pos = first + t;
                var cos = _ropeCos.AsSpan(pos * half, half);
                var sin = _ropeSin.AsSpan(pos * half, half);
                for (int h = 0; h < nH; h++) RoPE.ApplyRotationNeoX(q.AsSpan(t * qElems + h * d, _ropeDim), cos, sin, _ropeDim);
                for (int h = 0; h < nKv; h++) RoPE.ApplyRotationNeoX(k.AsSpan(t * kvElems + h * d, _ropeDim), cos, sin, _ropeDim);
                for (int h = 0; h < _idxHeads; h++)
                    RoPE.ApplyRotationNeoX(iq.AsSpan(t * idxQElems + h * _idxDim, _ropeDim), cos, sin, _ropeDim);
            }

            // ── cache update (this chunk is visible to its own queries) ──
            nint kvKeysPtr = 0, kvValuesPtr = 0;
            var tq = kvCache as ITurboQuantKvCache;   // in-place TurboQuant codes: attended in code space, chunk included (#2299)
            var qkv = tq is null ? kvCache as DotLLM.Core.Attention.IQuantizedKvCache : null;   // int8 / int4 rows: gathered + dequantised per query (#841)
            if (tq is not null)
            {
                if (tq.Layout.HeadDim != d || tq.Layout.NumKvHeads != nKv)
                    throw new ArgumentException($"TurboQuant KV layout ({tq.Layout.NumKvHeads} kv heads x {tq.Layout.HeadDim}) does not match the layer ({nKv} x {d}).");
                if (kvCache!.CurrentLength < first)
                    throw new InvalidOperationException(
                        $"QSA KV cache holds {kvCache.CurrentLength} rows but the sequence state is at position {first}.");
                // The query rotation runs after RoPE (and after any LoRA q delta, which is inside _qProj); the K / V encode below reads the
                // projections after their LoRA deltas too. Both are before anything reads the codes.
                fixed (float* qp = q) TurboQuantRotation.RotateQueryInPlace(qp, tokens, nH, d, tq.SignsK);
                int[] positions = ArrayPool<int>.Shared.Rent(tokens);
                try
                {
                    for (int t = 0; t < tokens; t++) positions[t] = first + t;
                    fixed (float* kp = k) fixed (float* vp = v)
                        Qwen4ExpKvRows.Update(kvCache, kp, vp, tokens, kvElems, positions.AsSpan(0, tokens), kvSlot);
                }
                finally { ArrayPool<int>.Shared.Return(positions); }
            }
            else if (kvCache is null)
                state.AppendKv(k, v, tokens);
            else if (qkv is not null)
            {
                Qwen4ExpKvRows.RequireSupported(qkv);
                if (kvCache.CurrentLength < first)
                    throw new InvalidOperationException(
                        $"QSA KV cache holds {kvCache.CurrentLength} rows but the sequence state is at position {first}.");
                int[] positions = ArrayPool<int>.Shared.Rent(tokens);
                try
                {
                    for (int t = 0; t < tokens; t++) positions[t] = first + t;
                    fixed (float* kp = k) fixed (float* vp = v)
                        Qwen4ExpKvRows.Update(kvCache, kp, vp, tokens, kvElems, positions.AsSpan(0, tokens), kvSlot);
                }
                finally { ArrayPool<int>.Shared.Return(positions); }
            }
            else
            {
                if (kvCache.CurrentLength < first)
                    throw new InvalidOperationException(
                        $"QSA KV cache holds {kvCache.CurrentLength} rows but the sequence state is at position {first}.");
                int[] positions = ArrayPool<int>.Shared.Rent(tokens);
                try
                {
                    for (int t = 0; t < tokens; t++) positions[t] = first + t;
                    fixed (float* kp = k) fixed (float* vp = v)
                    {
                        var kRef = new DotLLM.Core.Tensors.TensorRef(tokens, kvElems, DotLLM.Core.Tensors.DType.Float32, -1, (nint)kp);
                        var vRef = new DotLLM.Core.Tensors.TensorRef(tokens, kvElems, DotLLM.Core.Tensors.DType.Float32, -1, (nint)vp);
                        kvCache.Update(kRef, vRef, positions.AsSpan(0, tokens), kvSlot);
                    }
                }
                finally { ArrayPool<int>.Shared.Return(positions); }
                var kr = kvCache.GetKeysRef(kvSlot); var vr = kvCache.GetValuesRef(kvSlot);
                if (kr.DType != DotLLM.Core.Tensors.DType.Float32 || kr.Dim1 != kvElems || kr.Dim0 < first + tokens)
                    throw new NotSupportedException(
                        $"QSA needs a float32 KV cache slot of stride {kvElems} holding {first + tokens} rows; got {kr.DType} stride {kr.Dim1} rows {kr.Dim0}.");
                kvKeysPtr = kr.DataPointer; kvValuesPtr = vr.DataPointer;
            }
            state.Indexer.Append(ik, tokens, _idxKNorm, _eps, _ropeCos, _ropeSin, _ropeDim);

            // ── attention ──
            float scale = 1.0f / MathF.Sqrt(d);
            int maxKeys = first + tokens;
            int[] keyIdx = ArrayPool<int>.Shared.Rent(maxKeys);
            int[] sel = ArrayPool<int>.Shared.Rent(_budgetBlocks);
            float[] scores = ArrayPool<float>.Shared.Rent((maxKeys + 1) * Math.Max(1, nH / nKv));
            float[] blockScores = ArrayPool<float>.Shared.Rent(maxKeys / _blockSize + 1);
            float[]? gK = null, gV = null;      // quantised path: gathered + dequantised selected rows
            int[]? ramp = null;
            try
            {
                ReadOnlySpan<float> keys, values;
                if (kvCache is null) { keys = state.Keys; values = state.Values; }
                else if (qkv is not null || tq is not null) { keys = default; values = default; }
                else
                {
                    keys = new ReadOnlySpan<float>((void*)kvKeysPtr, (first + tokens) * kvElems);
                    values = new ReadOnlySpan<float>((void*)kvValuesPtr, (first + tokens) * kvElems);
                }
                var pooled = state.Indexer.Pooled;
                for (int t = 0; t < tokens; t++)
                {
                    int pos = first + t;
                    int nb = (pos + 1) / _blockSize;
                    bool dense = ForceDense || nb <= _budgetBlocks;   // nb <= budget: every complete block is selected == dense
                    int count;
                    if (dense)
                    {
                        count = Qwen4ExpQsa.BuildKeyList(pos, _blockSize, true, default, keyIdx);
                    }
                    else
                    {
                        int taken = Qwen4ExpQsa.SelectBlocks(iq.AsSpan(t * idxQElems, idxQElems), _idxHeads, _idxDim,
                                                             pooled, nb, _budgetBlocks, sel, blockScores);
                        s_selectionObserver?.Invoke(pos, sel.AsSpan(0, taken));
                        count = Qwen4ExpQsa.BuildKeyList(pos, _blockSize, false, sel.AsSpan(0, taken), keyIdx);
                    }
                    if (tq is not null)
                        Qwen4ExpQsa.AttendKeysTurboQuant(q.AsSpan(t * qElems, qElems), tq, kvSlot, keyIdx.AsSpan(0, count),
                                                         nH, nKv, d, scale, attn.AsSpan(t * qElems, qElems), scores);
                    else if (qkv is null)
                        Qwen4ExpQsa.AttendKeys(q.AsSpan(t * qElems, qElems), keys, values, keyIdx.AsSpan(0, count),
                                               nH, nKv, d, scale, attn.AsSpan(t * qElems, qElems), scores);
                    else
                    {
                        // Selected rows are dequantised into a dense scratch (row i = keyIdx[i]) and attended through a 0..n-1 ramp.
                        if (gK is null || gK.Length < (long)count * kvElems)
                        {
                            if (gK is not null) { ArrayPool<float>.Shared.Return(gK); ArrayPool<float>.Shared.Return(gV!); ArrayPool<int>.Shared.Return(ramp!); }
                            gK = ArrayPool<float>.Shared.Rent(count * kvElems); gV = ArrayPool<float>.Shared.Rent(count * kvElems);
                            ramp = ArrayPool<int>.Shared.Rent(count);
                            for (int i = 0; i < ramp.Length; i++) ramp[i] = i;
                        }
                        Qwen4ExpKvRows.Gather(qkv, kvSlot, keyIdx.AsSpan(0, count), first, kvElems, k.AsSpan(0, tokens * kvElems),
                                              v.AsSpan(0, tokens * kvElems), gK, gV!);
                        Qwen4ExpQsa.AttendKeys(q.AsSpan(t * qElems, qElems), gK, gV!, ramp.AsSpan(0, count),
                                               nH, nKv, d, scale, attn.AsSpan(t * qElems, qElems), scores);
                    }
                }
                // keys / values / pooled are raw spans over the state's native buffers, whose finalizers free them: the state
                // must stay reachable until the last read (otherwise a GC mid-loop frees memory under the span; observed as
                // an AccessViolation in Dot under whole-suite GC timing).
                GC.KeepAlive(state);
            }
            finally
            {
                if (gK is not null) { ArrayPool<float>.Shared.Return(gK); ArrayPool<float>.Shared.Return(gV!); ArrayPool<int>.Shared.Return(ramp!); }
                ArrayPool<int>.Shared.Return(keyIdx); ArrayPool<int>.Shared.Return(sel);
                ArrayPool<float>.Shared.Return(scores); ArrayPool<float>.Shared.Return(blockScores);
            }

            // ── sigmoid gate, output projection ──
            // TurboQuant: the accumulated output is in V code space. Rotate it back BEFORE the gate (elementwise in the original space; it does not
            // commute with the rotation) and before o_proj (and its LoRA delta), which read the original-space, gated output.
            if (tq is not null)
                fixed (float* ap = attn) TurboQuantRotation.RotateOutputInPlace(ap, tokens, nH, d, tq.SignsV);
            Span<float> a = attn.AsSpan(0, tokens * qElems);
            Span<float> g = gate.AsSpan(0, tokens * qElems);
            TensorPrimitives.Sigmoid(g, g);
            TensorPrimitives.Multiply(a, g, a);
            _oProj(a, output, tokens);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(qg); ArrayPool<float>.Shared.Return(q); ArrayPool<float>.Shared.Return(gate);
            ArrayPool<float>.Shared.Return(k); ArrayPool<float>.Shared.Return(v); ArrayPool<float>.Shared.Return(iq);
            ArrayPool<float>.Shared.Return(ik); ArrayPool<float>.Shared.Return(attn);
        }
    }

    /// <summary>
    /// Dense, indexer-less pass for a draft layer (the MTP head): appends the chunk's K/V to <paramref name="kv"/> at cell
    /// <c>kv.Length</c> (the RoPE position of row 0) and, when <paramref name="attend"/>, attends every row densely over cells
    /// <c>0 .. its own</c>. No indexer keys are kept: QSA equals dense attention below <c>budget + blockSize - 1</c> tokens
    /// (2051), and a draft only has to be a good guess - the verify forward decides every emitted token.
    /// </summary>
    /// <param name="x">Block input <c>[tokens, hidden]</c>.</param>
    /// <param name="tokens">Chunk length.</param>
    /// <param name="kv">Dense K/V store; advanced by <paramref name="tokens"/>.</param>
    /// <param name="output">Destination <c>[tokens, hidden]</c> (ignored, may be empty, when <paramref name="attend"/> is false).</param>
    /// <param name="attend">False: only compute and append K/V (an MTP cell absorbed for its cache alone).</param>
    [SkipLocalsInit]
    public unsafe void ForwardDense(ReadOnlySpan<float> x, int tokens, Qwen4ExpDenseKv kv, Span<float> output, bool attend)
    {
        var tq = kv.TurboQuant;   // TurboQuant cells (#2299): K/V are encoded on append and attended in code space, as in the trunk layers
        int nH = _numHeads, nKv = _numKvHeads, d = _headDim;
        int qElems = nH * d, kvElems = nKv * d;
        int first = kv.Length;
        int half = _ropeDim / 2;
        if (kv.KvStride != kvElems) throw new ArgumentException("K/V store geometry mismatch.", nameof(kv));
        if ((long)(first + tokens) * half > _ropeCos.Length)
            throw new ArgumentOutOfRangeException(nameof(tokens), "position exceeds the RoPE table.");

        float[] k = ArrayPool<float>.Shared.Rent(tokens * kvElems);
        float[] v = ArrayPool<float>.Shared.Rent(tokens * kvElems);
        float[]? qg = null, q = null, gate = null, attn = null;
        try
        {
            _kProj(x, k.AsSpan(0, tokens * kvElems), tokens);
            _vProj(x, v.AsSpan(0, tokens * kvElems), tokens);
            NormHeads(k, tokens, nKv, d, _kNorm);
            for (int t = 0; t < tokens; t++)
            {
                var cos = _ropeCos.AsSpan((first + t) * half, half);
                var sin = _ropeSin.AsSpan((first + t) * half, half);
                for (int h = 0; h < nKv; h++) RoPE.ApplyRotationNeoX(k.AsSpan(t * kvElems + h * d, _ropeDim), cos, sin, _ropeDim);
            }

            if (attend)
            {
                qg = ArrayPool<float>.Shared.Rent(tokens * 2 * qElems);
                q = ArrayPool<float>.Shared.Rent(tokens * qElems);
                gate = ArrayPool<float>.Shared.Rent(tokens * qElems);
                attn = ArrayPool<float>.Shared.Rent(tokens * qElems);
                _qProj(x, qg.AsSpan(0, tokens * 2 * qElems), tokens);
                for (int t = 0; t < tokens; t++)
                for (int h = 0; h < nH; h++)
                {
                    qg.AsSpan(t * 2 * qElems + h * 2 * d, d).CopyTo(q.AsSpan(t * qElems + h * d, d));
                    qg.AsSpan(t * 2 * qElems + h * 2 * d + d, d).CopyTo(gate.AsSpan(t * qElems + h * d, d));
                }
                NormHeads(q, tokens, nH, d, _qNorm);
                for (int t = 0; t < tokens; t++)
                {
                    var cos = _ropeCos.AsSpan((first + t) * half, half);
                    var sin = _ropeSin.AsSpan((first + t) * half, half);
                    for (int h = 0; h < nH; h++) RoPE.ApplyRotationNeoX(q.AsSpan(t * qElems + h * d, _ropeDim), cos, sin, _ropeDim);
                }
                if (tq is not null)
                    fixed (float* qp = q) TurboQuantRotation.RotateQueryInPlace(qp, tokens, nH, d, tq.SignsK);
            }

            kv.Append(k, v, tokens);   // this chunk is visible to its own queries

            if (!attend) return;
            float scale = 1.0f / MathF.Sqrt(d);
            int maxKeys = first + tokens;
            int[] keyIdx = ArrayPool<int>.Shared.Rent(maxKeys);
            float[] scores = ArrayPool<float>.Shared.Rent((maxKeys + 1) * Math.Max(1, nH / nKv));
            try
            {
                for (int i = 0; i < maxKeys; i++) keyIdx[i] = i;
                for (int t = 0; t < tokens; t++)
                    if (tq is not null)
                        Qwen4ExpQsa.AttendKeysTurboQuant(q!.AsSpan(t * qElems, qElems), tq, 0, keyIdx.AsSpan(0, first + t + 1),
                                                         nH, nKv, d, scale, attn!.AsSpan(t * qElems, qElems), scores);
                    else
                        Qwen4ExpQsa.AttendKeys(q!.AsSpan(t * qElems, qElems), kv.Keys, kv.Values, keyIdx.AsSpan(0, first + t + 1),
                                               nH, nKv, d, scale, attn!.AsSpan(t * qElems, qElems), scores);
                GC.KeepAlive(kv);
            }
            finally { ArrayPool<int>.Shared.Return(keyIdx); ArrayPool<float>.Shared.Return(scores); }

            if (tq is not null)   // code space -> original space BEFORE the gate (see Forward)
                fixed (float* ap = attn) TurboQuantRotation.RotateOutputInPlace(ap, tokens, nH, d, tq.SignsV);
            Span<float> a = attn!.AsSpan(0, tokens * qElems);
            Span<float> g = gate!.AsSpan(0, tokens * qElems);
            TensorPrimitives.Sigmoid(g, g);
            TensorPrimitives.Multiply(a, g, a);
            _oProj(a, output, tokens);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(k); ArrayPool<float>.Shared.Return(v);
            if (qg is not null) ArrayPool<float>.Shared.Return(qg);
            if (q is not null) ArrayPool<float>.Shared.Return(q);
            if (gate is not null) ArrayPool<float>.Shared.Return(gate);
            if (attn is not null) ArrayPool<float>.Shared.Return(attn);
        }
    }

    private void NormHeads(float[] data, int tokens, int heads, int dim, float[] gamma)
    {
        for (int i = 0; i < tokens * heads; i++)
            RmsNorm.Execute(data.AsSpan(i * dim, dim), gamma, _eps, data.AsSpan(i * dim, dim));
    }
}
