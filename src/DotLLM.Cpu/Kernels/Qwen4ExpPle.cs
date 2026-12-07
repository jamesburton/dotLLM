using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Threading;

namespace DotLLM.Cpu.Kernels;

/// <summary>
/// Per-sequence state of one Qwen4-Exp PLE (n-gram hash embedding) module: the last <c>ngram-1</c> raw token ids (the
/// hash window — HF keeps these in <c>conv_states[2]</c>) and the last <c>(K-1)*dilation</c> rows of the normalised
/// gated value (the dilated-conv history, HF <c>conv_states[1]</c>). A fresh sequence has an EOS-filled window and a
/// zero conv history. Chunked prefill threads one instance through the chunks, so chunked == single-shot.
/// </summary>
public sealed class Qwen4ExpPleState : IDisposable
{
    private readonly Qwen4ExpNativeBuffer _conv = new();
    private readonly Qwen4ExpNativeBuffer _snapConv = new();
    private readonly int _eos, _histRows, _channels;
    private int[] _snapTokens = [];
    private int _snapRows;

    /// <summary>Last <c>ngram-1</c> raw token ids, oldest first.</summary>
    public int[] TokenHistory { get; }

    /// <summary>Conv history <c>[(K-1)*dilation, channels]</c>, oldest row first (native memory).</summary>
    public Span<float> ConvHistory => _conv.Slice(0, _histRows * _channels);

    /// <summary>Rows <see cref="Qwen4ExpPleBranch.Apply"/> should record per-row snapshots for on its next call (0 = off).</summary>
    internal int RecordRowCount { get; set; }

    /// <summary>In-flight n-gram table prefetch for the next <see cref="Qwen4ExpPleBranch.Apply"/> (#822); consumed by it.</summary>
    internal PleRowPrefetcher.Request? PendingPrefetch { get; set; }

    /// <summary>Creates a fresh (start-of-sequence) state.</summary>
    /// <param name="ngramSize">N-gram order (window is <c>ngramSize - 1</c> tokens).</param>
    /// <param name="eosTokenId">EOS id the window is filled with.</param>
    /// <param name="convHistoryRows"><c>(kernel-1)*dilation</c>.</param>
    /// <param name="channels"><c>hcCount * hiddenSize</c>.</param>
    public Qwen4ExpPleState(int ngramSize, int eosTokenId, int convHistoryRows, int channels)
    {
        _eos = eosTokenId; _histRows = convHistoryRows; _channels = channels;
        TokenHistory = new int[ngramSize - 1];
        _conv.EnsureExact(Math.Max(1L, (long)convHistoryRows * channels));
        Reset();
    }

    /// <summary>Back to start-of-sequence.</summary>
    public void Reset()
    {
        Array.Fill(TokenHistory, _eos);
        ConvHistory.Clear();
        _snapRows = 0;
    }

    /// <summary>Copies another state (checkpoint / rollback).</summary>
    public void CopyFrom(Qwen4ExpPleState other)
    {
        other.TokenHistory.CopyTo(TokenHistory, 0);
        other.ConvHistory.CopyTo(ConvHistory);
        _snapRows = 0;
    }

    /// <summary>Resident bytes of this state (history plus any row-snapshot scratch).</summary>
    public long Bytes => TokenHistory.Length * 4L + _conv.Bytes + _snapConv.Bytes + _snapTokens.Length * 4L;

    /// <summary>Resident bytes of the sequence state proper (history only, no scratch).</summary>
    public long StateBytes => TokenHistory.Length * 4L + (long)_histRows * _channels * 4L;

    /// <summary>
    /// Records, for rows <c>0 .. rows-1</c> of a chunk, the hash window and conv history as they stand AFTER that row.
    /// Must be called before the chunk advances the state. The conv history after row <c>t</c> is rows
    /// <c>t+1 .. t+hist</c> of <c>[history ; normed]</c>.
    /// </summary>
    internal void RecordRows(ReadOnlySpan<int> tokens, ReadOnlySpan<float> normed, int rows)
    {
        int n1 = TokenHistory.Length, hist = _histRows, ch = _channels;
        _snapConv.EnsureExact(Math.Max(1L, (long)rows * hist * ch));
        if (_snapTokens.Length < rows * n1) _snapTokens = new int[rows * n1];
        var cur = ConvHistory;
        for (int t = 0; t < rows; t++)
        {
            var tokDst = _snapTokens.AsSpan(t * n1, n1);
            TokenHistory.CopyTo(tokDst);
            Qwen4ExpPle.AdvanceHistory(tokDst, tokens.Slice(0, t + 1));
            var dst = _snapConv.Slice((long)t * hist * ch, hist * ch);
            for (int r = 0; r < hist; r++)
            {
                int src = t + 1 + r;   // row index in [history ; normed]
                var from = src < hist ? cur.Slice(src * ch, ch) : normed.Slice((src - hist) * ch, ch);
                from.CopyTo(dst.Slice(r * ch, ch));
            }
        }
        _snapRows = rows;
        _snapTokensOnly = false;
    }

    /// <summary>
    /// Records only the hash window after each of rows <c>0 .. rows-1</c> (a device twin keeps the conv history on the device and rolls it back there,
    /// #2239). <see cref="RestoreRow"/> then restores the window and leaves the host conv history alone. Must be called before the chunk advances the window.
    /// </summary>
    internal void RecordTokenRows(ReadOnlySpan<int> tokens, int rows)
    {
        int n1 = TokenHistory.Length;
        if (_snapTokens.Length < rows * n1) _snapTokens = new int[rows * n1];
        for (int t = 0; t < rows; t++)
        {
            var tokDst = _snapTokens.AsSpan(t * n1, n1);
            TokenHistory.CopyTo(tokDst);
            Qwen4ExpPle.AdvanceHistory(tokDst, tokens.Slice(0, t + 1));
        }
        _snapRows = rows;
        _snapTokensOnly = true;
    }

    private bool _snapTokensOnly;

    /// <summary>Sets the state to what it was right after row <paramref name="row"/> of the last recorded chunk.</summary>
    internal void RestoreRow(int row)
    {
        if ((uint)row >= (uint)_snapRows) throw new InvalidOperationException($"No PLE row snapshot for row {row} ({_snapRows} recorded).");
        int n1 = TokenHistory.Length;
        _snapTokens.AsSpan(row * n1, n1).CopyTo(TokenHistory);
        if (_snapTokensOnly) return;
        _snapConv.Slice((long)row * _histRows * _channels, _histRows * _channels).CopyTo(ConvHistory);
    }

    /// <summary>Drops recorded row snapshots (a later forward invalidates them).</summary>
    internal void InvalidateRows() { _snapRows = 0; _snapTokensOnly = false; }

    /// <inheritdoc/>
    public void Dispose() { _conv.Dispose(); _snapConv.Dispose(); }
}

/// <summary>
/// Qwen4-Exp (Qwen3.8-Flash-Next) PLE n-gram hash-embedding branch kernels. Verified against HF
/// <c>Qwen4ExpTextNGramEmbedding</c> / <c>Qwen4ExpTextPLELayer</c> and llama.cpp <c>qwen4exp.cpp</c>
/// (<c>llm_graph_input_qwen4exp_ple::set_input</c>, <c>build_ple</c>).
/// </summary>
/// <remarks>
/// <para>
/// <b>Hash.</b> For position <c>p</c> with context <c>c[0]=t[p], c[1]=t[p-1], c[2]=t[p-2]</c> (an EOS in the window
/// resets everything at or before it; a missing predecessor reads as EOS; a token's own EOS does not cut its own
/// context): <c>mixed_n = (c[0]*m[0]) XOR (c[1]*m[1]) [XOR (c[2]*m[2])]</c> in wrapping int64, and
/// <c>row_h = floorMod(mixed_n, vocab[h]) + offset[h]</c>; n = 2 feeds heads <c>[0, heads)</c>, n = 3 the next block.
/// All arithmetic is exact <see cref="long"/> (the multipliers are ~45-bit constants — never pass them through
/// <see cref="double"/>). HF uses signed floor-mod; for in-vocabulary token ids the products never exceed
/// <c>2^63-1</c> by construction of the multipliers, so unsigned (llama.cpp) and signed (HF) agree — this code follows HF.
/// </para>
/// <para>
/// <b>Branch.</b> <c>emb = rows.flatten</c> (head-major <c>[numHeads * rowDim]</c>); <c>key = groupNorm(Wk emb)</c>,
/// <c>value = Wv emb</c>, <c>query = groupNorm(R)</c>; <c>g = sum_i key*query / sqrt(H)</c> per stream,
/// <c>gate = sigmoid(sign(g) * sqrt(max(|g|, 1e-6)))</c>; <c>gated = gate * value</c> (value broadcast over streams);
/// <c>out = gated + silu(dilatedConv(groupNorm(gated)))</c>; <c>R += out</c>.
/// </para>
/// </remarks>
public static unsafe class Qwen4ExpPle
{
    /// <summary>Signed floor modulo (Python / <c>torch.remainder</c> semantics), non-negative for a positive divisor.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static long FloorMod(long a, long m)
    {
        long r = a % m;
        return (r != 0 && ((r ^ m) < 0)) ? r + m : r;
    }

    /// <summary>
    /// Builds the table row index of every (token, head): exact int64 hash with EOS-reset window semantics.
    /// </summary>
    /// <param name="tokens">Raw token ids of this chunk.</param>
    /// <param name="history">Window carried from the previous chunk (<c>ngramSize-1</c> ids, oldest first; EOS-filled at sequence start).</param>
    /// <param name="ngramSize">N-gram order (3).</param>
    /// <param name="headsPerNgram">Heads per order (8).</param>
    /// <param name="eosTokenId">EOS id that cuts the window.</param>
    /// <param name="multipliers">Per-position hash multipliers (at least <paramref name="ngramSize"/>), exact int64.</param>
    /// <param name="headOffsets">First table row of every head (<c>(ngramSize-1)*headsPerNgram</c> entries).</param>
    /// <param name="headVocabSizes">Hash modulus of every head.</param>
    /// <param name="rows">Destination <c>[tokens.Length * numHeads]</c>.</param>
    [SkipLocalsInit]
    public static void BuildRowIndices(ReadOnlySpan<int> tokens, ReadOnlySpan<int> history,
                                       int ngramSize, int headsPerNgram, int eosTokenId,
                                       ReadOnlySpan<long> multipliers, ReadOnlySpan<long> headOffsets,
                                       ReadOnlySpan<long> headVocabSizes, Span<long> rows)
    {
        int nPrev = ngramSize - 1;
        int numHeads = nPrev * headsPerNgram;
        if (history.Length < nPrev) throw new ArgumentException("history must hold ngramSize-1 ids.", nameof(history));
        if (multipliers.Length < ngramSize) throw new ArgumentException("multipliers too short.", nameof(multipliers));
        if (headOffsets.Length < numHeads || headVocabSizes.Length < numHeads)
            throw new ArgumentException("headOffsets / headVocabSizes too short.");
        if (rows.Length < (long)tokens.Length * numHeads) throw new ArgumentException("rows too small.", nameof(rows));

        Span<long> ctx = stackalloc long[ngramSize];
        for (int i = 0; i < tokens.Length; i++)
        {
            ctx[0] = tokens[i];
            bool cut = false;
            for (int s = 1; s < ngramSize; s++)
            {
                int src = i - s;
                int t = src >= 0 ? tokens[src] : history[nPrev + src];
                cut |= t == eosTokenId;
                ctx[s] = cut ? eosTokenId : t;
            }

            for (int n = 2; n <= ngramSize; n++)
            {
                long mixed = unchecked(ctx[0] * multipliers[0]);
                for (int j = 1; j < n; j++)
                    mixed ^= unchecked(ctx[j] * multipliers[j]);
                int baseHead = (n - 2) * headsPerNgram;
                for (int g = 0; g < headsPerNgram; g++)
                {
                    int h = baseHead + g;
                    rows[i * numHeads + h] = FloorMod(mixed, headVocabSizes[h]) + headOffsets[h];
                }
            }
        }
    }

    /// <summary>Slides the token window forward over this chunk (last <c>ngramSize-1</c> of <c>history ++ tokens</c>).</summary>
    public static void AdvanceHistory(Span<int> history, ReadOnlySpan<int> tokens)
    {
        int n = history.Length;
        if (tokens.Length >= n)
        {
            tokens.Slice(tokens.Length - n).CopyTo(history);
            return;
        }
        history.Slice(tokens.Length).CopyTo(history);
        tokens.CopyTo(history.Slice(n - tokens.Length));
    }

    /// <summary>
    /// Gathers and dequantises table rows into F32 (lazy-mmap friendly: touches only the requested rows, never copies the table).
    /// </summary>
    /// <param name="table">Base pointer of the table (row-major, one row = <paramref name="rowDim"/> elements).</param>
    /// <param name="quantType">Table storage type (IQ4_NL, BF16, F16, F32, Q8_0, ...).</param>
    /// <param name="tableRows">Rows in the table (bounds check).</param>
    /// <param name="rowDim">Elements per row (160 on the released model).</param>
    /// <param name="rows">Row indices.</param>
    /// <param name="dest">Destination <c>[rows.Length * rowDim]</c>.</param>
    /// <param name="fp8Scale">Table scale of an FP8 (<see cref="QuantizationType.I8"/>) table, see <see cref="PleRowCodec"/>; ignored for every other type.</param>
    public static void GatherRows(nint table, QuantizationType quantType, long tableRows, int rowDim,
                                  ReadOnlySpan<long> rows, Span<float> dest, float fp8Scale = 0f)
    {
        if (dest.Length < (long)rows.Length * rowDim) throw new ArgumentException("dest too small.", nameof(dest));
        PleRowCodec.Validate(quantType, fp8Scale);
        long rowBytes = Dequantize.RowByteSize(rowDim, quantType);
        for (int i = 0; i < rows.Length; i++)
        {
            long r = rows[i];
            if ((ulong)r >= (ulong)tableRows)
                throw new ArgumentOutOfRangeException(nameof(rows), $"PLE row {r} outside table of {tableRows} rows.");
            PleRowCodec.Decode(table + (nint)(r * rowBytes), rowDim, quantType, fp8Scale, dest.Slice(i * rowDim, rowDim));
        }
    }

    /// <summary>
    /// Pre-sigmoid-free gate: <c>gate[t,s] = sigmoid(sign(g) * sqrt(max(|g|, 1e-6)))</c> with
    /// <c>g = sum_i key[t,s,i] * query[t,s,i] / sqrt(hiddenSize)</c>.
    /// </summary>
    /// <param name="keyNormed">Normed key <c>[seqLen, hcCount*hiddenSize]</c>.</param>
    /// <param name="queryNormed">Normed query (of the residual) <c>[seqLen, hcCount*hiddenSize]</c>.</param>
    /// <param name="hcCount">Streams.</param>
    /// <param name="hiddenSize">Channels per stream.</param>
    /// <param name="gate">Destination <c>[seqLen, hcCount]</c>.</param>
    /// <param name="seqLen">Tokens.</param>
    [SkipLocalsInit]
    public static void ComputeGate(ReadOnlySpan<float> keyNormed, ReadOnlySpan<float> queryNormed,
                                   int hcCount, int hiddenSize, Span<float> gate, int seqLen)
    {
        float inv = 1.0f / MathF.Sqrt(hiddenSize);
        for (int t = 0; t < seqLen; t++)
        for (int s = 0; s < hcCount; s++)
        {
            int off = (t * hcCount + s) * hiddenSize;
            float g = TensorPrimitives.Dot(keyNormed.Slice(off, hiddenSize), queryNormed.Slice(off, hiddenSize)) * inv;
            gate[t * hcCount + s] = SignedSqrtSigmoid(g);
        }
    }

    /// <summary>Scalar reference for <see cref="ComputeGate"/> (double-accumulated dot).</summary>
    internal static void ComputeGateScalar(ReadOnlySpan<float> keyNormed, ReadOnlySpan<float> queryNormed,
                                           int hcCount, int hiddenSize, Span<float> gate, int seqLen)
    {
        for (int t = 0; t < seqLen; t++)
        for (int s = 0; s < hcCount; s++)
        {
            int off = (t * hcCount + s) * hiddenSize;
            double d = 0;
            for (int i = 0; i < hiddenSize; i++) d += (double)keyNormed[off + i] * queryNormed[off + i];
            gate[t * hcCount + s] = SignedSqrtSigmoid((float)(d / Math.Sqrt(hiddenSize)));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float SignedSqrtSigmoid(float g)
    {
        float m = MathF.Sqrt(MathF.Max(MathF.Abs(g), 1e-6f));
        float signed = g > 0 ? m : g < 0 ? -m : 0f;   // torch.sign(0) == 0 -> sigmoid(0) = 0.5
        return 1f / (1f + MathF.Exp(-signed));
    }

    /// <summary>
    /// <c>gated[t,s,:] = gate[t,s] * value[t,:]</c> — the shared value broadcast over streams, scaled by each stream's gate.
    /// </summary>
    /// <param name="gate"><c>[seqLen, hcCount]</c>.</param>
    /// <param name="value"><c>[seqLen, hiddenSize]</c>.</param>
    /// <param name="hcCount">Streams.</param>
    /// <param name="hiddenSize">Channels per stream.</param>
    /// <param name="gated">Destination <c>[seqLen, hcCount*hiddenSize]</c>.</param>
    /// <param name="seqLen">Tokens.</param>
    public static void ApplyGate(ReadOnlySpan<float> gate, ReadOnlySpan<float> value,
                                 int hcCount, int hiddenSize, Span<float> gated, int seqLen)
    {
        for (int t = 0; t < seqLen; t++)
        for (int s = 0; s < hcCount; s++)
            TensorPrimitives.Multiply(value.Slice(t * hiddenSize, hiddenSize), gate[t * hcCount + s],
                                      gated.Slice((t * hcCount + s) * hiddenSize, hiddenSize));
    }

    /// <summary>
    /// Transposes the depthwise conv weight from the checkpoint layout <c>[channels, kernel]</c> (HF
    /// <c>conv1d.weight[C,1,K]</c> flattened; GGUF <c>ple_conv1d [K, C]</c> with K fastest) to tap-major <c>[kernel, channels]</c>.
    /// </summary>
    public static float[] TransposeConvWeight(ReadOnlySpan<float> channelMajor, int channels, int kernel)
    {
        var tap = new float[kernel * channels];
        for (int c = 0; c < channels; c++)
        for (int k = 0; k < kernel; k++)
            tap[k * channels + c] = channelMajor[c * kernel + k];
        return tap;
    }

    /// <summary>
    /// Dilated depthwise causal conv + SiLU with carried history:
    /// <c>y[t,c] = silu( sum_k w[k,c] * x[t - (K-1-k)*dilation, c] )</c>, positions before the chunk read the history
    /// (zeros at sequence start). Updates <paramref name="history"/> to the last <c>(K-1)*dilation</c> rows of input.
    /// </summary>
    /// <param name="x">Input <c>[seqLen, channels]</c>.</param>
    /// <param name="history">History <c>[(K-1)*dilation, channels]</c>, oldest first; updated in place.</param>
    /// <param name="weightTapMajor">Tap-major weight <c>[kernel, channels]</c> (see <see cref="TransposeConvWeight"/>).</param>
    /// <param name="kernel">Taps (4).</param>
    /// <param name="dilation">Dilation (ngram size, 3).</param>
    /// <param name="channels">Channels (hcCount*hiddenSize).</param>
    /// <param name="y">Destination <c>[seqLen, channels]</c>; may NOT alias <paramref name="x"/>.</param>
    /// <param name="seqLen">Tokens.</param>
    [SkipLocalsInit]
    public static void DilatedConvSilu(ReadOnlySpan<float> x, Span<float> history, ReadOnlySpan<float> weightTapMajor,
                                       int kernel, int dilation, int channels, Span<float> y, int seqLen)
    {
        int hist = (kernel - 1) * dilation;
        if (history.Length < (long)hist * channels) throw new ArgumentException("history too small.", nameof(history));
        if (weightTapMajor.Length < kernel * channels) throw new ArgumentException("weight too small.", nameof(weightTapMajor));
        if (x.Length < (long)seqLen * channels || y.Length < (long)seqLen * channels)
            throw new ArgumentException("x / y too small.");

        int rowsTotal = hist + seqLen;
        float[] comb = ArrayPool<float>.Shared.Rent(rowsTotal * channels);
        try
        {
            history.Slice(0, hist * channels).CopyTo(comb);
            x.Slice(0, seqLen * channels).CopyTo(comb.AsSpan(hist * channels));
            for (int t = 0; t < seqLen; t++)
            {
                Span<float> row = y.Slice(t * channels, channels);
                TensorPrimitives.Multiply(comb.AsSpan((t + 0 * dilation) * channels, channels),
                                          weightTapMajor.Slice(0, channels), row);
                for (int k = 1; k < kernel; k++)
                    TensorPrimitives.FusedMultiplyAdd(comb.AsSpan((t + k * dilation) * channels, channels),
                                                      weightTapMajor.Slice(k * channels, channels), row, row);
            }
            SiLu.Execute(y.Slice(0, seqLen * channels), y.Slice(0, seqLen * channels));
            // new history = last `hist` rows of comb
            comb.AsSpan(seqLen * channels, hist * channels).CopyTo(history);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(comb);
        }
    }

    /// <summary>
    /// The rows <c>[t0, t1)</c> of <see cref="DilatedConvSilu"/>, reading the carried history and the chunk input directly (no combined
    /// copy) and leaving <paramref name="history"/> untouched, so disjoint row ranges can run on different threads. Per-row arithmetic is
    /// exactly <see cref="DilatedConvSilu"/>'s (tap 0 multiply, taps 1.. fused multiply-add, in-place SiLU), so the result is bit-identical.
    /// Follow with <see cref="AdvanceConvHistory"/> once every range has finished.
    /// </summary>
    internal static unsafe void DilatedConvSiluRows(float* x, float* history, float* weightTapMajor,
                                                    int kernel, int dilation, int channels, float* y, int t0, int t1)
    {
        int hist = (kernel - 1) * dilation;
        for (int t = t0; t < t1; t++)
        {
            var row = new Span<float>(y + (long)t * channels, channels);
            for (int k = 0; k < kernel; k++)
            {
                int src = t + k * dilation;   // row of [history ; x]
                float* sp = src < hist ? history + (long)src * channels : x + (long)(src - hist) * channels;
                var s = new ReadOnlySpan<float>(sp, channels);
                var w = new ReadOnlySpan<float>(weightTapMajor + (long)k * channels, channels);
                if (k == 0) TensorPrimitives.Multiply(s, w, row);
                else TensorPrimitives.FusedMultiplyAdd(s, w, row, row);
            }
            SiLu.Execute(row, row);
        }
    }

    /// <summary>New conv history after a chunk: the last <c>(K-1)*dilation</c> rows of <c>[history ; x]</c> (<see cref="DilatedConvSilu"/>'s tail).</summary>
    internal static void AdvanceConvHistory(Span<float> history, ReadOnlySpan<float> x, int kernel, int dilation, int channels, int seqLen)
    {
        int hist = (kernel - 1) * dilation;
        for (int j = 0; j < hist; j++)
        {
            int src = seqLen + j;   // row of [history ; x]; always >= j, so a forward copy never reads a row it already overwrote
            var from = src < hist ? history.Slice(src * channels, channels) : x.Slice((src - hist) * channels, channels);
            from.CopyTo(history.Slice(j * channels, channels));
        }
    }

    /// <summary>Row threshold below which the host PLE steps stay serial (decode / MTP verify; dispatch overhead would dominate).</summary>
    internal const int ParallelMinRows = 32;

    /// <summary>
    /// <see cref="GatherRows"/> with the row loop split over <paramref name="pool"/> (rows are independent; same bounds check, same decode,
    /// bit-identical output). Falls back to the serial loop for a null pool or few rows.
    /// </summary>
    public static unsafe void GatherRowsParallel(ComputeThreadPool? pool, nint table, QuantizationType quantType, long tableRows, int rowDim,
                                         ReadOnlySpan<long> rows, Span<float> dest, float fp8Scale = 0f)
    {
        if (pool is null || rows.Length < ParallelMinRows * 8 || !Monitor.TryEnter(pool))
        {
            GatherRows(table, quantType, tableRows, rowDim, rows, dest, fp8Scale);
            return;
        }
        try
        {
            if (dest.Length < (long)rows.Length * rowDim) throw new ArgumentException("dest too small.", nameof(dest));
            PleRowCodec.Validate(quantType, fp8Scale);
            for (int i = 0; i < rows.Length; i++)   // bounds check up front: a worker must not throw
                if ((ulong)rows[i] >= (ulong)tableRows)
                    throw new ArgumentOutOfRangeException(nameof(rows), $"PLE row {rows[i]} outside table of {tableRows} rows.");
            fixed (long* pr = rows)
            fixed (float* pd = dest)
            {
                var ctx = new GatherCtx { Table = table, Qt = quantType, RowDim = rowDim, RowBytes = Dequantize.RowByteSize(rowDim, quantType),
                                          Rows = pr, Dest = pd, Count = rows.Length, Fp8Scale = fp8Scale };
                pool.Dispatch((nint)(&ctx), &GatherWorker);
            }
        }
        finally { Monitor.Exit(pool); }
    }

    private unsafe struct GatherCtx
    {
        public nint Table; public QuantizationType Qt; public int RowDim; public long RowBytes; public long* Rows; public float* Dest; public int Count; public float Fp8Scale;
    }

    private static unsafe void GatherWorker(nint c, int tid, int n)
    {
        ref var ctx = ref *(GatherCtx*)c;
        ComputeThreadPool.PartitionRange(ctx.Count, tid, n, out int a, out int b);
        for (int i = a; i < b; i++)
            PleRowCodec.Decode(ctx.Table + (nint)(ctx.Rows[i] * ctx.RowBytes), ctx.RowDim, ctx.Qt, ctx.Fp8Scale, new Span<float>(ctx.Dest + (long)i * ctx.RowDim, ctx.RowDim));
    }

    /// <summary>Scalar reference for <see cref="DilatedConvSilu"/> (double accumulation; does not touch <paramref name="history"/>).</summary>
    internal static void DilatedConvSiluScalar(ReadOnlySpan<float> x, ReadOnlySpan<float> history,
                                               ReadOnlySpan<float> weightTapMajor, int kernel, int dilation,
                                               int channels, Span<float> y, int seqLen)
    {
        int hist = (kernel - 1) * dilation;
        for (int t = 0; t < seqLen; t++)
        for (int c = 0; c < channels; c++)
        {
            double acc = 0;
            for (int k = 0; k < kernel; k++)
            {
                int pos = t - (kernel - 1 - k) * dilation;   // relative to chunk start
                float v = pos >= 0 ? x[pos * channels + c] : history[(hist + pos) * channels + c];
                acc += (double)weightTapMajor[k * channels + c] * v;
            }
            y[t * channels + c] = (float)(acc / (1.0 + Math.Exp(-acc)));
        }
    }
}

/// <summary>Quant-aware linear projection callback: <c>output[t, :] = W · input[t, :]</c> for <c>tokens</c> rows.</summary>
/// <param name="input">Input <c>[tokens, inDim]</c>.</param>
/// <param name="output">Output <c>[tokens, outDim]</c>.</param>
/// <param name="tokens">Row count.</param>
public delegate void Qwen4ExpProjection(ReadOnlySpan<float> input, Span<float> output, int tokens);

/// <summary>
/// The worker pool of the parallel PLE host step (#2239), shared by every <see cref="Qwen4ExpPleBranch"/> of ONE model and owned by that model
/// (disposed with it). Resolved lazily and thread-safely on first use: <c>DOTLLM_PLE_HOST_THREADS</c> &gt;= 2 forces a private pool of that size;
/// otherwise a pool handed in by the model (its compute pool, like every other CPU kernel) is borrowed; otherwise a private pool of
/// <c>min(16, max(2, cores / 2))</c> threads is created. A private pool is disposed here; a borrowed one never is. Resolves to <c>null</c> (serial)
/// when the thread count is below 2 or after disposal.
/// </summary>
public sealed class Qwen4ExpPleHostPool : IDisposable
{
    private readonly ComputeThreadPool? _borrowed;
    private readonly object _gate = new();
    private ComputeThreadPool? _own, _resolvedPool;
    private bool _resolved, _disposed;
    /// <summary>Creates the holder; <paramref name="borrowed"/> is the model's own compute pool (never disposed by this holder), or null.</summary>
    public Qwen4ExpPleHostPool(ComputeThreadPool? borrowed = null) { _borrowed = borrowed; }

    /// <summary>The pool (null = serial). Thread-safe: concurrent first calls create at most one pool.</summary>
    public ComputeThreadPool? Pool
    {
        get
        {
            lock (_gate)
            {
                if (_disposed) return null;
                if (!_resolved)
                {
                    _resolved = true;
                    int th = Qwen4ExpPleBranch.HostThreadsFromEnv();
                    if (th < 0 && _borrowed is not null) _resolvedPool = _borrowed;
                    else
                    {
                        if (th < 0) th = Math.Min(16, Math.Max(2, Environment.ProcessorCount / 2));
                        if (th >= 2) _resolvedPool = _own = new ComputeThreadPool(th);
                    }
                }
                return _resolvedPool;
            }
        }
    }

    /// <summary>True when this holder created (and will dispose) its own pool.</summary>
    public bool OwnsPool { get { lock (_gate) return _own is not null; } }

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            _own?.Dispose();
            _own = null; _resolvedPool = null;
        }
    }
}

/// <summary>
/// One Qwen4-Exp PLE module (the n-gram branch on layer index 1 of the released model): static hash parameters, the lazy
/// table view, norms/conv weights and the two projections. <see cref="Apply"/> adds the branch output to the residual.
/// </summary>
public sealed class Qwen4ExpPleBranch : IDisposable
{
    private readonly nint _table;
    private readonly QuantizationType _tableQt;
    private readonly float _tableScale;
    private readonly long _tableRows;
    private readonly int _rowDim;
    private readonly int _ngram, _headsPerNgram, _eos, _convKernel;
    private readonly long[] _multipliers, _offsets, _vocab;
    private readonly float[] _normKey, _normQuery, _normConv, _convTap;
    private readonly Qwen4ExpProjection _keyProj, _valueProj;
    private readonly int _hc, _hidden;
    private readonly float _eps;
    private readonly PleRowPrefetcher? _prefetcher;
    private readonly Qwen4ExpPleHostPool _hostPool;
    private readonly bool _ownsHostPool;
    private readonly bool _rowWidthParallelSafe;

    /// <summary>
    /// Host-step parallelism (#2239 PLE): the gather/dequant and the residual-dependent remainder of prefill-sized chunks run per row on a
    /// <see cref="ComputeThreadPool"/>; every row is computed by the same calls as the serial path, so the output is bit-identical.
    /// Default on; <c>DOTLLM_PLE_HOST_THREADS=1</c> (or 0) or setting this to false restores the serial path (the A/B arm and the test oracle).
    /// </summary>
    public static bool ParallelHost { get; set; } = HostThreadsFromEnv() != 1;

    internal static int HostThreadsFromEnv()
        => int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_PLE_HOST_THREADS"), out int n) && n >= 0 ? (n == 0 ? 1 : n) : -1;

    /// <summary>Pool for the parallel host step (null = serial): the model-owned shared <see cref="Qwen4ExpPleHostPool"/>, resolved lazily and thread-safely.</summary>
    internal ComputeThreadPool? HostPool => ParallelHost ? _hostPool.Pool : null;

    /// <summary>
    /// Whether the row-parallel <see cref="ApplyProjected"/> may run for this geometry. The per-row split is bit-identical to the whole-array passes
    /// only when the row width <c>hc * hidden</c> is a multiple of 256 (<c>SiLu</c>'s tile; the other kernels are per-element or per-row). That is a
    /// conservative precondition, not a measured failure: at width 288 the unguarded split matched serial bit for bit on this machine (see
    /// <c>RowWidthNotAMultipleOf256_StaysSerial_AndIsBitIdentical</c>), but a different vector width or tile could tail differently, so any other
    /// width stays on the serial path. Released-model widths (<c>hc * hidden</c>) are multiples of 256.
    /// </summary>
    internal bool ParallelApplySafe => _rowWidthParallelSafe;

    /// <summary>The (possibly shared) host-pool holder this branch resolves its pool from.</summary>
    internal Qwen4ExpPleHostPool HostPoolHolder => _hostPool;

    /// <summary>Test hook: row-parallel <see cref="ApplyProjected"/> calls taken (not the serial fallback).</summary>
    internal long ParallelApplies { get; private set; }

    /// <summary>Releases the host pool when this branch created it (a pool injected by the model stays the model's).</summary>
    public void Dispose() { if (_ownsHostPool) _hostPool.Dispose(); }

    // ── geometry / constants the device twins (Vulkan, CUDA #2239) build their own copies from ──
    internal int NgramSize => _ngram;
    internal int HeadsPerNgram => _headsPerNgram;
    internal int EosTokenId => _eos;
    internal int Hc => _hc;
    internal int Hidden => _hidden;
    internal int RowDim => _rowDim;
    internal int ConvKernel => _convKernel;
    internal float Eps => _eps;
    internal long[] Multipliers => _multipliers;
    internal long[] HeadOffsets => _offsets;
    internal long[] HeadVocabSizes => _vocab;
    internal float[] NormKey => _normKey;
    internal float[] NormQuery => _normQuery;
    internal float[] NormConv => _normConv;
    /// <summary>Conv weight tap-major <c>[kernel, hc*hidden]</c>.</summary>
    internal float[] ConvTapMajor => _convTap;
    internal nint TablePointer => _table;
    internal QuantizationType TableQuantType => _tableQt;
    internal long TableRows => _tableRows;
    internal float TableScale => _tableScale;

    /// <summary>The n-gram table service (null = plain demand-faulting gather).</summary>
    public PleRowPrefetcher? Prefetcher => _prefetcher;

    /// <summary>Hash window / conv history geometry for allocating a <see cref="Qwen4ExpPleState"/>.</summary>
    public int ConvHistoryRows => (_convKernel - 1) * _ngram;

    /// <summary>Number of hash heads, <c>(ngram-1) * headsPerNgram</c>.</summary>
    public int NumHeads => (_ngram - 1) * _headsPerNgram;

    /// <summary>Creates the branch. The table pointer is borrowed (typically a lazy mmap view; never copied).</summary>
    /// <param name="table">Pointer to the hash table (row-major).</param>
    /// <param name="tableQt">Table storage type.</param>
    /// <param name="tableRows">Table row count.</param>
    /// <param name="rowDim">Elements per table row.</param>
    /// <param name="ngramSize">N-gram order.</param>
    /// <param name="headsPerNgram">Heads per order.</param>
    /// <param name="eosTokenId">EOS id.</param>
    /// <param name="convKernel">Conv taps.</param>
    /// <param name="multipliers">Exact int64 multipliers.</param>
    /// <param name="headOffsets">Head row offsets.</param>
    /// <param name="headVocabSizes">Head moduli.</param>
    /// <param name="hcCount">Residual streams.</param>
    /// <param name="hiddenSize">Channels per stream.</param>
    /// <param name="eps">Norm epsilon.</param>
    /// <param name="normKey">Folded gamma <c>[hc*hidden]</c> for the key norm.</param>
    /// <param name="normQuery">Folded gamma for the query norm.</param>
    /// <param name="normConv">Folded gamma for the conv-input norm.</param>
    /// <param name="convWeightTapMajor">Conv weight <c>[kernel, hc*hidden]</c> (see <see cref="Qwen4ExpPle.TransposeConvWeight"/>).</param>
    /// <param name="keyProj">Key projection (<c>numHeads*rowDim -&gt; hc*hidden</c>).</param>
    /// <param name="valueProj">Value projection (<c>numHeads*rowDim -&gt; hidden</c>).</param>
    /// <param name="tableOptions">Table prefetch / cache options (<c>null</c> = <see cref="PleTableOptions.FromEnvironment"/>).</param>
    /// <param name="tableScale">Table scale of an FP8 (<see cref="QuantizationType.I8"/>) table (<c>strata.ple.scale</c>); ignored for every other type.</param>
    /// <param name="hostPool">Host-step pool shared by every branch of the model (the model owns and disposes it); null = this branch owns a private one (<see cref="Dispose"/>).</param>
    public Qwen4ExpPleBranch(nint table, QuantizationType tableQt, long tableRows, int rowDim,
                             int ngramSize, int headsPerNgram, int eosTokenId, int convKernel,
                             long[] multipliers, long[] headOffsets, long[] headVocabSizes,
                             int hcCount, int hiddenSize, float eps,
                             float[] normKey, float[] normQuery, float[] normConv, float[] convWeightTapMajor,
                             Qwen4ExpProjection keyProj, Qwen4ExpProjection valueProj,
                             PleTableOptions? tableOptions = null, float tableScale = 0f, Qwen4ExpPleHostPool? hostPool = null)
    {
        PleRowCodec.Validate(tableQt, tableScale);
        _ownsHostPool = hostPool is null;
        _hostPool = hostPool ?? new Qwen4ExpPleHostPool();
        _rowWidthParallelSafe = ((long)hcCount * hiddenSize) % 256 == 0;
        _table = table; _tableQt = tableQt; _tableRows = tableRows; _rowDim = rowDim; _tableScale = tableScale;
        _ngram = ngramSize; _headsPerNgram = headsPerNgram; _eos = eosTokenId; _convKernel = convKernel;
        _multipliers = multipliers; _offsets = headOffsets; _vocab = headVocabSizes;
        _hc = hcCount; _hidden = hiddenSize; _eps = eps;
        _normKey = normKey; _normQuery = normQuery; _normConv = normConv; _convTap = convWeightTapMajor;
        _keyProj = keyProj; _valueProj = valueProj;
        long minRows = 0;
        for (int h = 0; h < NumHeads; h++) minRows = Math.Max(minRows, headOffsets[h] + headVocabSizes[h]);
        if (tableRows < minRows)
            throw new ArgumentException($"PLE table has {tableRows} rows, head ranges need {minRows}.");
        var opts = tableOptions ?? PleTableOptions.FromEnvironment();
        if (opts.NeedsService && table != 0)
            _prefetcher = new PleRowPrefetcher(table, tableQt, tableRows, rowDim, opts, tableScale);
    }

    /// <summary>
    /// Starts pulling this chunk's n-gram table rows into memory on a background task (#822). Call as soon as the token ids are
    /// known, before the layers preceding this module run; <see cref="Apply"/> collects it. Safe to skip, to call twice (the later
    /// call wins) or to abandon: it never changes the result, only when the table pages become resident.
    /// </summary>
    /// <param name="tokens">Raw token ids of the chunk <see cref="Apply"/> will see.</param>
    /// <param name="state">This module's state; its hash window must still be the one at the start of the chunk.</param>
    public void BeginPrefetch(ReadOnlySpan<int> tokens, Qwen4ExpPleState state)
    {
        if (_prefetcher is not { PrefetchEnabled: true } pf || tokens.IsEmpty) return;
        int n = tokens.Length * NumHeads;
        long[] rows = ArrayPool<long>.Shared.Rent(n);
        try
        {
            Qwen4ExpPle.BuildRowIndices(tokens, state.TokenHistory, _ngram, _headsPerNgram, _eos, _multipliers, _offsets, _vocab, rows);
            state.PendingPrefetch = pf.Begin(rows.AsSpan(0, n));
        }
        finally { ArrayPool<long>.Shared.Return(rows); }
    }

    /// <summary>Allocates a fresh start-of-sequence state for this module.</summary>
    public Qwen4ExpPleState CreateState() => new(_ngram, _eos, ConvHistoryRows, _hc * _hidden);

    /// <summary>
    /// Adds the PLE branch output to <paramref name="residual"/> (<c>R += gated + silu(conv(norm(gated)))</c>) and advances
    /// <paramref name="state"/> past <paramref name="tokens"/>.
    /// </summary>
    /// <param name="tokens">Raw token ids of this chunk (the ids the main embedding used).</param>
    /// <param name="state">Per-sequence state.</param>
    /// <param name="residual">Residual <c>[tokens, hc*hidden]</c>, read (query) then updated.</param>
    public void Apply(ReadOnlySpan<int> tokens, Qwen4ExpPleState state, Span<float> residual)
    {
        int T = tokens.Length, row = _hc * _hidden, numHeads = NumHeads;
        if (residual.Length < (long)T * row) throw new ArgumentException("residual too small.", nameof(residual));

        float[] emb = ArrayPool<float>.Shared.Rent(T * numHeads * _rowDim);
        float[] key = ArrayPool<float>.Shared.Rent(T * row);
        float[] value = ArrayPool<float>.Shared.Rent(T * _hidden);
        try
        {
            GatherEmbeddings(tokens, state, emb);
            var embSpan = emb.AsSpan(0, T * numHeads * _rowDim);
            _keyProj(embSpan, key.AsSpan(0, T * row), T);
            _valueProj(embSpan, value.AsSpan(0, T * _hidden), T);
            ApplyProjected(tokens, state, residual, key, value);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(emb); ArrayPool<float>.Shared.Return(key); ArrayPool<float>.Shared.Return(value);
        }
    }

    /// <summary>
    /// <see cref="Apply"/> over a BF16 residual (<paramref name="residualBf16"/> <c>[tokens, hc*hidden]</c>, raw BF16 bits), read and written in place (#2228). The CUDA host keeps
    /// its residual in BF16, so this stages 2 bytes per element instead of widening the whole residual into an F32 buffer. The arithmetic is the F32 one:
    /// every element is widened (exact), the gate / conv terms are added in F32 in registers and the sum is rounded to BF16 (nearest even) once, so the result is
    /// bit-identical to widen -> <see cref="Apply"/> -> round; there is no BF16 add anywhere.
    /// </summary>
    /// <param name="tokens">Raw token ids of this chunk.</param>
    /// <param name="state">Per-sequence state.</param>
    /// <param name="residualBf16">BF16 residual bits <c>[tokens, hc*hidden]</c>, updated in place.</param>
    public void ApplyBf16(ReadOnlySpan<int> tokens, Qwen4ExpPleState state, Span<ushort> residualBf16)
    {
        int T = tokens.Length, row = _hc * _hidden, numHeads = NumHeads;
        if (residualBf16.Length < (long)T * row) throw new ArgumentException("residual too small.", nameof(residualBf16));

        float[] emb = ArrayPool<float>.Shared.Rent(T * numHeads * _rowDim);
        float[] key = ArrayPool<float>.Shared.Rent(T * row);
        float[] value = ArrayPool<float>.Shared.Rent(T * _hidden);
        try
        {
            GatherEmbeddings(tokens, state, emb);
            var embSpan = emb.AsSpan(0, T * numHeads * _rowDim);
            _keyProj(embSpan, key.AsSpan(0, T * row), T);
            _valueProj(embSpan, value.AsSpan(0, T * _hidden), T);
            ApplyProjectedBf16(tokens, state, residualBf16, key, value);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(emb); ArrayPool<float>.Shared.Return(key); ArrayPool<float>.Shared.Return(value);
        }
    }

    /// <summary>The BF16-residual twin of <see cref="ApplyProjected"/> (see <see cref="ApplyBf16"/>): only the residual read (query norm) and the final add differ.</summary>
    public void ApplyProjectedBf16(ReadOnlySpan<int> tokens, Qwen4ExpPleState state, Span<ushort> residualBf16, Span<float> key, ReadOnlySpan<float> value)
    {
        int T = tokens.Length, row = _hc * _hidden;
        if (residualBf16.Length < (long)T * row) throw new ArgumentException("residual too small.", nameof(residualBf16));
        float[] query = ArrayPool<float>.Shared.Rent(T * row);
        float[] gate = ArrayPool<float>.Shared.Rent(T * _hc);
        float[] gated = ArrayPool<float>.Shared.Rent(T * row);
        float[] normed = ArrayPool<float>.Shared.Rent(T * row);
        float[] conv = ArrayPool<float>.Shared.Rent(T * row);
        float[] rowBuf = ArrayPool<float>.Shared.Rent(row);   // one widened residual row at a time: no [T, row] F32 copy of the residual
        try
        {
            Qwen4ExpGatedResidual.GroupRmsNorm(key, _normKey, _hc, _hidden, _eps, key, T);
            for (int t = 0; t < T; t++)
            {
                WidenBf16(residualBf16.Slice(t * row, row), rowBuf);
                Qwen4ExpGatedResidual.GroupRmsNorm(rowBuf, _normQuery, _hc, _hidden, _eps, query.AsSpan(t * row, row), 1);
            }

            Qwen4ExpPle.ComputeGate(key, query, _hc, _hidden, gate, T);
            Qwen4ExpPle.ApplyGate(gate, value, _hc, _hidden, gated, T);
            Qwen4ExpGatedResidual.GroupRmsNorm(gated, _normConv, _hc, _hidden, _eps, normed, T);
            if (state.RecordRowCount > 0)
                state.RecordRows(tokens, normed.AsSpan(0, T * row), Math.Min(state.RecordRowCount, T - 1));
            Qwen4ExpPle.DilatedConvSilu(normed.AsSpan(0, T * row), state.ConvHistory, _convTap, _convKernel, _ngram,
                                        row, conv.AsSpan(0, T * row), T);

            // R' = rn_bf16((R + gated) + conv), the F32 order of ApplyProjected, rounded once.
            for (int t = 0; t < T; t++)
            {
                var rb = residualBf16.Slice(t * row, row);
                WidenBf16(rb, rowBuf);
                var rf = rowBuf.AsSpan(0, row);
                TensorPrimitives.Add(rf, gated.AsSpan(t * row, row), rf);
                TensorPrimitives.Add(rf, conv.AsSpan(t * row, row), rf);
                for (int i = 0; i < row; i++) rb[i] = RoundBf16(rf[i]);
            }

            Qwen4ExpPle.AdvanceHistory(state.TokenHistory, tokens);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(query); ArrayPool<float>.Shared.Return(gate); ArrayPool<float>.Shared.Return(gated);
            ArrayPool<float>.Shared.Return(normed); ArrayPool<float>.Shared.Return(conv); ArrayPool<float>.Shared.Return(rowBuf);
        }
    }

    private static void WidenBf16(ReadOnlySpan<ushort> src, Span<float> dst)
    {
        for (int i = 0; i < src.Length; i++) dst[i] = BitConverter.Int32BitsToSingle(src[i] << 16);
    }

    /// <summary>F32 -> BF16 round to nearest even (NaN -> the canonical quiet NaN 0x7FFF), the device's <c>__float2bfloat16_rn</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static ushort RoundBf16(float f)
    {
        uint u = BitConverter.SingleToUInt32Bits(f);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFF;
        u += 0x7FFFu + ((u >> 16) & 1u);
        return (ushort)(u >> 16);
    }

    /// <summary>Packed bytes of one table row (what <see cref="GatherRawRows"/> copies per (token, head)).</summary>
    internal long RawRowBytes => Dequantize.RowByteSize(_rowDim, _tableQt);

    /// <summary>
    /// llama.cpp's "host get_rows before the graph" (#2239): hashes the token ids and copies ONLY the needed table rows, still PACKED (no dequant), out of the table mapping in place into
    /// <paramref name="dest"/> (<c>tokens * NumHeads * RawRowBytes</c>, row <c>(t * NumHeads + h)</c> at that index times <see cref="RawRowBytes"/>). A device decodes them. Does NOT advance
    /// <paramref name="history"/>. <paramref name="multipliers"/> / <paramref name="offsets"/> override the branch's hash constants (test mutants only).
    /// </summary>
    internal void GatherRawRows(ReadOnlySpan<int> tokens, ReadOnlySpan<int> history, Span<byte> dest, long[]? multipliers = null, long[]? offsets = null)
    {
        int T = tokens.Length, numHeads = NumHeads;
        long rowBytes = RawRowBytes;
        if (dest.Length < T * numHeads * rowBytes) throw new ArgumentException("dest too small.", nameof(dest));
        PleRowCodec.Validate(_tableQt, _tableScale);
        long[] rows = ArrayPool<long>.Shared.Rent(T * numHeads);
        try
        {
            Qwen4ExpPle.BuildRowIndices(tokens, history, _ngram, _headsPerNgram, _eos, multipliers ?? _multipliers, offsets ?? _offsets, _vocab, rows);
            int count = T * numHeads;
            for (int i = 0; i < count; i++)
                if ((ulong)rows[i] >= (ulong)_tableRows) throw new ArgumentOutOfRangeException(nameof(tokens), $"PLE row {rows[i]} outside table of {_tableRows} rows.");
            unsafe
            {
                fixed (byte* d = dest)
                {
                    byte* dp = d; long[] rr = rows; nint tbl = _table;
                    void Copy(int a, int b) { for (int i = a; i < b; i++) Buffer.MemoryCopy((void*)(tbl + (nint)(rr[i] * rowBytes)), dp + (long)i * rowBytes, rowBytes, rowBytes); }
                    if (count < 1024) Copy(0, count);
                    else
                    {
                        int parts = Math.Min(Environment.ProcessorCount, 16), per = (count + parts - 1) / parts;
                        Parallel.For(0, parts, p => Copy(p * per, Math.Min(count, (p + 1) * per)));   // cold table pages fault in parallel
                    }
                }
            }
        }
        finally { ArrayPool<long>.Shared.Return(rows); }
    }

    /// <summary>Elements of the gathered embedding of <paramref name="tokens"/> tokens (<c>tokens * NumHeads * rowDim</c>).</summary>
    public int EmbeddingLength(int tokens) => tokens * NumHeads * _rowDim;

    /// <summary>
    /// The token-id-only half of <see cref="Apply"/>: hashes the n-gram rows and gathers (dequantised, F32) the table rows into
    /// <paramref name="emb"/> (<c>tokens * NumHeads * rowDim</c>, head-major per token). Collects an in-flight prefetch. Does NOT advance
    /// <paramref name="state"/>; <see cref="ApplyProjected"/> does. A caller that projects <paramref name="emb"/> elsewhere (the Vulkan
    /// decode path runs the two projections on the GPU before layer 0) feeds the results to <see cref="ApplyProjected"/>.
    /// </summary>
    public void GatherEmbeddings(ReadOnlySpan<int> tokens, Qwen4ExpPleState state, Span<float> emb)
    {
        int T = tokens.Length, numHeads = NumHeads;
        long[] rows = ArrayPool<long>.Shared.Rent(T * numHeads);
        try
        {
            Qwen4ExpPle.BuildRowIndices(tokens, state.TokenHistory, _ngram, _headsPerNgram, _eos,
                                        _multipliers, _offsets, _vocab, rows);
            var pending = state.PendingPrefetch;
            state.PendingPrefetch = null;
            if (_prefetcher is { } pf)
                pf.Gather(pending, rows.AsSpan(0, T * numHeads), emb, HostPool);
            else
                Qwen4ExpPle.GatherRowsParallel(HostPool, _table, _tableQt, _tableRows, _rowDim, rows.AsSpan(0, T * numHeads), emb, _tableScale);
        }
        finally { ArrayPool<long>.Shared.Return(rows); }
    }

    /// <summary>
    /// The residual-dependent half of <see cref="Apply"/>, given the key / value projections of the gathered embeddings:
    /// <paramref name="key"/> <c>[tokens, hc*hidden]</c> (RAW, un-normalised; normed in place here) and <paramref name="value"/>
    /// <c>[tokens, hidden]</c>. Adds the branch output to <paramref name="residual"/> and advances <paramref name="state"/>.
    /// </summary>
    public void ApplyProjected(ReadOnlySpan<int> tokens, Qwen4ExpPleState state, Span<float> residual, Span<float> key, ReadOnlySpan<float> value)
    {
        if (_rowWidthParallelSafe && tokens.Length >= Qwen4ExpPle.ParallelMinRows && HostPool is { } pool && Monitor.TryEnter(pool))
        {
            ParallelApplies++;
            try { ApplyProjectedParallel(pool, tokens, state, residual, key, value); }
            finally { Monitor.Exit(pool); }
            return;
        }
        ApplyProjectedSerial(tokens, state, residual, key, value);
    }

    /// <summary>The single-threaded <see cref="ApplyProjected"/> (reference for the parallel path; whole-array passes).</summary>
    internal void ApplyProjectedSerial(ReadOnlySpan<int> tokens, Qwen4ExpPleState state, Span<float> residual, Span<float> key, ReadOnlySpan<float> value)
    {
        int T = tokens.Length, row = _hc * _hidden;
        if (residual.Length < (long)T * row) throw new ArgumentException("residual too small.", nameof(residual));
        float[] query = ArrayPool<float>.Shared.Rent(T * row);
        float[] gate = ArrayPool<float>.Shared.Rent(T * _hc);
        float[] gated = ArrayPool<float>.Shared.Rent(T * row);
        float[] normed = ArrayPool<float>.Shared.Rent(T * row);
        float[] conv = ArrayPool<float>.Shared.Rent(T * row);
        try
        {
            Qwen4ExpGatedResidual.GroupRmsNorm(key, _normKey, _hc, _hidden, _eps, key, T);
            Qwen4ExpGatedResidual.GroupRmsNorm(residual, _normQuery, _hc, _hidden, _eps, query, T);

            Qwen4ExpPle.ComputeGate(key, query, _hc, _hidden, gate, T);
            Qwen4ExpPle.ApplyGate(gate, value, _hc, _hidden, gated, T);
            Qwen4ExpGatedResidual.GroupRmsNorm(gated, _normConv, _hc, _hidden, _eps, normed, T);
            if (state.RecordRowCount > 0)
                state.RecordRows(tokens, normed.AsSpan(0, T * row), Math.Min(state.RecordRowCount, T - 1));
            Qwen4ExpPle.DilatedConvSilu(normed.AsSpan(0, T * row), state.ConvHistory, _convTap, _convKernel, _ngram,
                                        row, conv.AsSpan(0, T * row), T);

            Span<float> res = residual.Slice(0, T * row);
            TensorPrimitives.Add(res, gated.AsSpan(0, T * row), res);
            TensorPrimitives.Add(res, conv.AsSpan(0, T * row), res);

            Qwen4ExpPle.AdvanceHistory(state.TokenHistory, tokens);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(query); ArrayPool<float>.Shared.Return(gate); ArrayPool<float>.Shared.Return(gated);
            ArrayPool<float>.Shared.Return(normed); ArrayPool<float>.Shared.Return(conv);
        }
    }

    /// <summary>
    /// <see cref="ApplyProjectedSerial"/> with the per-token work split over <paramref name="pool"/>: phase A (key norm, query norm, gate,
    /// gated value, conv-input norm) is row-local; phase B (dilated conv + SiLU + residual adds) reads earlier rows of phase A, so it is a
    /// second dispatch. Every row runs the same kernels on the same operands as the serial path (single-row slices of the same functions),
    /// so the residual is bit-identical for any thread count.
    /// </summary>
    internal void ApplyProjectedParallelForTest(ComputeThreadPool pool, ReadOnlySpan<int> tokens, Qwen4ExpPleState state, Span<float> residual, Span<float> key, ReadOnlySpan<float> value)
        => ApplyProjectedParallel(pool, tokens, state, residual, key, value);

    private unsafe void ApplyProjectedParallel(ComputeThreadPool pool, ReadOnlySpan<int> tokens, Qwen4ExpPleState state, Span<float> residual,
                                               Span<float> key, ReadOnlySpan<float> value)
    {
        int T = tokens.Length, row = _hc * _hidden;
        if (residual.Length < (long)T * row) throw new ArgumentException("residual too small.", nameof(residual));
        if (key.Length < (long)T * row || value.Length < (long)T * _hidden) throw new ArgumentException("key / value too small.");
        float[] query = ArrayPool<float>.Shared.Rent(T * row);
        float[] gate = ArrayPool<float>.Shared.Rent(T * _hc);
        float[] gated = ArrayPool<float>.Shared.Rent(T * row);
        float[] normed = ArrayPool<float>.Shared.Rent(T * row);
        float[] conv = ArrayPool<float>.Shared.Rent(T * row);
        try
        {
            fixed (float* pKey = key) fixed (float* pVal = value) fixed (float* pRes = residual)
            fixed (float* pQ = query) fixed (float* pGate = gate) fixed (float* pGated = gated) fixed (float* pNormed = normed) fixed (float* pConv = conv)
            fixed (float* pNk = _normKey) fixed (float* pNq = _normQuery) fixed (float* pNc = _normConv) fixed (float* pTap = _convTap)
            fixed (float* pHist = state.ConvHistory)
            {
                var ctx = new ApplyCtx
                {
                    Key = pKey, Value = pVal, Res = pRes, Query = pQ, Gate = pGate, Gated = pGated, Normed = pNormed, Conv = pConv,
                    NormKey = pNk, NormQuery = pNq, NormConv = pNc, Tap = pTap, Hist = pHist,
                    Hc = _hc, Hidden = _hidden, Row = row, Eps = _eps, T = T, Kernel = _convKernel, Dilation = _ngram,
                };
                pool.Dispatch((nint)(&ctx), &PhaseA);
                if (state.RecordRowCount > 0)
                    state.RecordRows(tokens, normed.AsSpan(0, T * row), Math.Min(state.RecordRowCount, T - 1));
                pool.Dispatch((nint)(&ctx), &PhaseB);
            }
            Qwen4ExpPle.AdvanceConvHistory(state.ConvHistory, normed.AsSpan(0, T * row), _convKernel, _ngram, row, T);
            Qwen4ExpPle.AdvanceHistory(state.TokenHistory, tokens);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(query); ArrayPool<float>.Shared.Return(gate); ArrayPool<float>.Shared.Return(gated);
            ArrayPool<float>.Shared.Return(normed); ArrayPool<float>.Shared.Return(conv);
        }
    }

    private unsafe struct ApplyCtx
    {
        public float* Key, Value, Res, Query, Gate, Gated, Normed, Conv, NormKey, NormQuery, NormConv, Tap, Hist;
        public int Hc, Hidden, Row, T, Kernel, Dilation;
        public float Eps;
    }

    private static unsafe void PhaseA(nint c, int tid, int n)
    {
        ref var x = ref *(ApplyCtx*)c;
        ComputeThreadPool.PartitionRange(x.T, tid, n, out int a, out int b);
        int row = x.Row, hc = x.Hc, hid = x.Hidden;
        var nk = new ReadOnlySpan<float>(x.NormKey, row); var nq = new ReadOnlySpan<float>(x.NormQuery, row); var nc = new ReadOnlySpan<float>(x.NormConv, row);
        for (int t = a; t < b; t++)
        {
            var key = new Span<float>(x.Key + (long)t * row, row);
            var res = new ReadOnlySpan<float>(x.Res + (long)t * row, row);
            var query = new Span<float>(x.Query + (long)t * row, row);
            var gate = new Span<float>(x.Gate + (long)t * hc, hc);
            var gated = new Span<float>(x.Gated + (long)t * row, row);
            Qwen4ExpGatedResidual.GroupRmsNorm(key, nk, hc, hid, x.Eps, key, 1);
            Qwen4ExpGatedResidual.GroupRmsNorm(res, nq, hc, hid, x.Eps, query, 1);
            Qwen4ExpPle.ComputeGate(key, query, hc, hid, gate, 1);
            Qwen4ExpPle.ApplyGate(gate, new ReadOnlySpan<float>(x.Value + (long)t * hid, hid), hc, hid, gated, 1);
            Qwen4ExpGatedResidual.GroupRmsNorm(gated, nc, hc, hid, x.Eps, new Span<float>(x.Normed + (long)t * row, row), 1);
        }
    }

    private static unsafe void PhaseB(nint c, int tid, int n)
    {
        ref var x = ref *(ApplyCtx*)c;
        ComputeThreadPool.PartitionRange(x.T, tid, n, out int a, out int b);
        Qwen4ExpPle.DilatedConvSiluRows(x.Normed, x.Hist, x.Tap, x.Kernel, x.Dilation, x.Row, x.Conv, a, b);
        for (int t = a; t < b; t++)
        {
            var res = new Span<float>(x.Res + (long)t * x.Row, x.Row);
            TensorPrimitives.Add(res, new ReadOnlySpan<float>(x.Gated + (long)t * x.Row, x.Row), res);
            TensorPrimitives.Add(res, new ReadOnlySpan<float>(x.Conv + (long)t * x.Row, x.Row), res);
        }
    }
}
