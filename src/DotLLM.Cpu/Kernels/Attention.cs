using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Threading;

namespace DotLLM.Cpu.Kernels;

/// <summary>
/// Scaled dot-product attention kernel with GQA head broadcast and causal masking.
/// Handles MHA, MQA, and GQA via <c>groupSize = numHeads / numKvHeads</c>.
/// <para>
/// For each query head <c>h</c>, the corresponding KV head is <c>h / groupSize</c>.
/// Attention is computed as: <c>softmax((Q @ K^T) / sqrt(headDim) + causalMask) @ V</c>.
/// </para>
/// </summary>
public static class Attention
{
    /// <summary>Test-only mutant (#2428): the quantized-cache attention ignores the compact-window row base.</summary>
    internal static bool TestIgnoreRowBase;
    internal static void TestIgnoreRowBaseForTests(bool on) => TestIgnoreRowBase = on;

    /// <summary>Test-only mutant (#2428): skips the head-dim guard of <see cref="ExecuteQuantizedCore"/>.</summary>
    internal static bool TestSkipHeadDimGuard;
    internal static void TestSkipHeadDimGuardForTests(bool on) => TestSkipHeadDimGuard = on;

    /// <summary>
    /// A Q8_0 / Q4_0 KV cache is read one head at a time (<c>headDim</c> elements), so a head must be a whole number of 32-element blocks.
    /// A cache whose row is a multiple of 32 but whose head is not (2 heads x 16) passes the cache constructor and would otherwise fail on a
    /// worker thread, which kills the process. Throws on the calling thread instead.
    /// </summary>
    private static void RejectStraddlingQuantizedHead(IQuantizedKvCache kvCache, int headDim)
    {
        if (TestSkipHeadDimGuard || headDim % 32 == 0) return;
        if (kvCache.KeyDType is KvCacheDType.Q8_0 or KvCacheDType.Q4_0 || kvCache.ValueDType is KvCacheDType.Q8_0 or KvCacheDType.Q4_0)
            throw new ArgumentException(
                $"A {kvCache.KeyDType}/{kvCache.ValueDType} KV cache needs head_dim to be a multiple of 32 (got {headDim}): attention dequantizes one head at a time and a " +
                "quantization block must not straddle two heads. Use an F32/F16 KV cache for this model.", nameof(kvCache));
    }

    /// <summary>Stackalloc threshold in bytes. Above this, use ArrayPool.</summary>
    private const int StackAllocThreshold = 8192;

    /// <summary>Maximum tile size for tiled attention. Used for constant-size stackalloc.</summary>
    private const int MaxTileSize = 256;

    /// <summary>
    /// Largest visible-key count a query row may have and still take the single-shot (non-tiled)
    /// path. Expressed in floats from <see cref="StackAllocThreshold"/> so a decode step over a
    /// context of this length keeps exactly the numerics it had before #525.
    /// </summary>
    private const int OneShotMaxKeys = StackAllocThreshold / sizeof(float);

    /// <summary>
    /// Computes scaled dot-product attention with causal masking and GQA head broadcast.
    /// Convenience overload that computes <c>scale = 1/sqrt(headDim)</c>.
    /// </summary>
    /// <param name="q">Query tensor. Layout: <c>[seqQ, numHeads * headDim]</c>.</param>
    /// <param name="k">Key tensor. Layout: <c>[seqKv, numKvHeads * headDim]</c>.</param>
    /// <param name="v">Value tensor. Layout: <c>[seqKv, numKvHeads * headDim]</c>.</param>
    /// <param name="output">Output tensor. Layout: <c>[seqQ, numHeads * headDim]</c>.</param>
    /// <param name="seqQ">Number of query positions (tokens being generated).</param>
    /// <param name="seqKv">Number of key/value positions (total context length).</param>
    /// <param name="numHeads">Number of query attention heads.</param>
    /// <param name="numKvHeads">Number of key/value heads.</param>
    /// <param name="headDim">Dimension per attention head.</param>
    /// <param name="positionOffset">Position offset for causal mask. For prefill: 0. For decode: number of cached tokens.</param>
    /// <param name="slidingWindowSize">Optional sliding window size. When non-null, limits attention to the most recent positions.</param>
    /// <param name="softCap">Optional Gemma-2/3 style soft-cap on raw scores. When &gt; 0, raw scores
    /// pass through <c>softCap * tanh(s / softCap)</c> before softmax. Default 0 = disabled. Mirrors the
    /// Vulkan <c>attention_flash_f32.comp</c> convention.</param>
    /// <param name="sinks">Optional per-head attention-sink logits [numHeads] (gpt-oss). Empty = no sinks.</param>
    [SkipLocalsInit]
    public static void Execute(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                Span<float> output,
                                int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                int positionOffset, int? slidingWindowSize = null, float softCap = 0f,
                                ReadOnlySpan<float> sinks = default)
        => Execute(q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                   positionOffset, 1.0f / MathF.Sqrt(headDim), default, slidingWindowSize, softCap,
                   AttentionMaskMode.Causal, 0, sinks);

    /// <summary>
    /// Computes scaled dot-product attention with causal masking, GQA head broadcast, and ALiBi.
    /// </summary>
    /// <param name="q">Query tensor. Layout: <c>[seqQ, numHeads * headDim]</c>.</param>
    /// <param name="k">Key tensor. Layout: <c>[seqKv, numKvHeads * headDim]</c>.</param>
    /// <param name="v">Value tensor. Layout: <c>[seqKv, numKvHeads * headDim]</c>.</param>
    /// <param name="output">Output tensor. Layout: <c>[seqQ, numHeads * headDim]</c>.</param>
    /// <param name="seqQ">Number of query positions.</param>
    /// <param name="seqKv">Number of key/value positions.</param>
    /// <param name="numHeads">Number of query attention heads.</param>
    /// <param name="numKvHeads">Number of key/value heads.</param>
    /// <param name="headDim">Dimension per attention head.</param>
    /// <param name="positionOffset">Position offset for causal mask.</param>
    /// <param name="alibiSlopes">Per-query-head slopes. Length must be at least <paramref name="numHeads"/>.</param>
    /// <param name="slidingWindowSize">Optional sliding window size.</param>
    /// <param name="softCap">Optional Gemma-2/3 style soft-cap on raw scores. Default 0 = disabled.</param>
    [SkipLocalsInit]
    public static void Execute(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                Span<float> output,
                                int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                int positionOffset, ReadOnlySpan<float> alibiSlopes,
                                int? slidingWindowSize = null, float softCap = 0f)
        => Execute(q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                   positionOffset, 1.0f / MathF.Sqrt(headDim), alibiSlopes, slidingWindowSize, softCap);

    /// <summary>
    /// Computes scaled dot-product attention with causal masking, GQA head broadcast, and caller-provided scale.
    /// </summary>
    /// <param name="q">Query tensor. Layout: <c>[seqQ, numHeads * headDim]</c>.</param>
    /// <param name="k">Key tensor. Layout: <c>[seqKv, numKvHeads * headDim]</c>.</param>
    /// <param name="v">Value tensor. Layout: <c>[seqKv, numKvHeads * headDim]</c>.</param>
    /// <param name="output">Output tensor. Layout: <c>[seqQ, numHeads * headDim]</c>.</param>
    /// <param name="seqQ">Number of query positions (tokens being generated).</param>
    /// <param name="seqKv">Number of key/value positions (total context length).</param>
    /// <param name="numHeads">Number of query attention heads.</param>
    /// <param name="numKvHeads">Number of key/value heads.</param>
    /// <param name="headDim">Dimension per attention head.</param>
    /// <param name="positionOffset">Position offset for causal mask. For prefill: 0. For decode: number of cached tokens.</param>
    /// <param name="scale">Attention scale factor applied to dot-product scores.</param>
    /// <param name="slidingWindowSize">Optional sliding window size. When non-null, limits attention to the most recent positions.</param>
    /// <param name="softCap">Optional Gemma-2/3 style soft-cap on raw scores. Default 0 = disabled.</param>
    /// <param name="sinks">Optional per-head attention-sink logits [numHeads] (gpt-oss). When
    /// non-empty, each head's softmax denominator additionally includes <c>exp(sink[h] - max)</c>
    /// — a virtual key receiving probability mass but contributing nothing to the output.</param>
    [SkipLocalsInit]
    public static void Execute(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                Span<float> output,
                                int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                int positionOffset, float scale, int? slidingWindowSize = null, float softCap = 0f,
                                ReadOnlySpan<float> sinks = default)
        => Execute(q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                   positionOffset, scale, default, slidingWindowSize, softCap,
                   AttentionMaskMode.Causal, 0, sinks);

    /// <summary>
    /// Computes scaled dot-product attention with causal masking, GQA head broadcast, caller-provided scale, and ALiBi.
    /// </summary>
    [SkipLocalsInit]
    public static void Execute(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                Span<float> output,
                                int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                int positionOffset, float scale, ReadOnlySpan<float> alibiSlopes,
                                int? slidingWindowSize = null, float softCap = 0f,
                                AttentionMaskMode maskMode = AttentionMaskMode.Causal, int prefixLen = 0,
                                ReadOnlySpan<float> sinks = default)
    {
        if (headDim <= 0)
            throw new ArgumentException($"headDim must be positive, got {headDim}", nameof(headDim));
        if (numHeads % numKvHeads != 0)
            throw new ArgumentException(
                $"numHeads ({numHeads}) must be divisible by numKvHeads ({numKvHeads})", nameof(numKvHeads));
        ValidateAlibiSlopes(alibiSlopes, numHeads);
        if (!sinks.IsEmpty && sinks.Length < numHeads)
            throw new ArgumentException(
                $"sinks must have at least numHeads ({numHeads}) entries, got {sinks.Length}", nameof(sinks));

        int groupSize = numHeads / numKvHeads;
        int qStride = numHeads * headDim;
        int kvStride = numKvHeads * headDim;

        int tileSize = ComputeTileSize(headDim);
        Span<float> scratch = stackalloc float[OneShotMaxKeys];

        for (int h = 0; h < numHeads; h++)
        {
            ExecuteHead(q, k, v, output, scratch, seqQ, seqKv, headDim, scale,
                        qStride, kvStride, positionOffset, tileSize, slidingWindowSize ?? 0,
                        h, h / groupSize, GetAlibiSlope(alibiSlopes, h), softCap,
                        maskMode, prefixLen,
                        sinks.IsEmpty ? float.NegativeInfinity : sinks[h]);
        }
    }

    /// <summary>
    /// Computes attention for a single (query head, KV head) pair, one query row at a time.
    /// <para>
    /// Every reduction is confined to the row's visible key range <c>[visibleStart, visibleEnd)</c>,
    /// which depends only on the query's own position, the mask mode and the sliding window — never
    /// on how many keys happen to be resident in the KV cache. That invariance is the point (#525):
    /// the previous implementation reduced each softmax row over the padded <c>seqKv</c>, and although
    /// <c>-inf</c> padding contributes exactly <c>0.0</c> mathematically, changing the span length
    /// changes SIMD lane assignment and the remainder tail, so the *real* elements accumulate in a
    /// different order. The resulting ULP moved with the KV-cache length, which on a quantized model
    /// is digitized by activation quantization and can change the emitted token. Skipping the padding
    /// is also strictly less work.
    /// </para>
    /// <para>
    /// The per-row dispatch between the single-shot and tiled (online-softmax) forms is made on the
    /// row's own <paramref name="seqKv"/>-independent visible length for the same reason: a per-call
    /// <c>seqQ * seqKv</c> decision would make the arithmetic formula itself depend on cache length.
    /// </para>
    /// </summary>
    private static void ExecuteHead(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                    Span<float> output, Span<float> scratch,
                                    int seqQ, int seqKv, int headDim, float scale,
                                    int qStride, int kvStride, int positionOffset, int tileSize,
                                    int slidingWindowSize, int headIdx, int kvHeadIdx, float alibiSlope,
                                    float softCap, AttentionMaskMode maskMode, int prefixLen,
                                    float sinkLogit)
        => ExecuteHeadRows(q, k, v, output, scratch, 0, seqQ, seqKv, headDim, scale,
                           qStride, kvStride, positionOffset, tileSize, slidingWindowSize, headIdx, kvHeadIdx,
                           alibiSlope, softCap, maskMode, prefixLen, sinkLogit);

    /// <summary><see cref="ExecuteHead"/> restricted to query rows <c>[rowStart, rowEnd)</c>; each row's arithmetic is unchanged.</summary>
    private static void ExecuteHeadRows(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                    Span<float> output, Span<float> scratch, int rowStart, int rowEnd,
                                    int seqKv, int headDim, float scale,
                                    int qStride, int kvStride, int positionOffset, int tileSize,
                                    int slidingWindowSize, int headIdx, int kvHeadIdx, float alibiSlope,
                                    float softCap, AttentionMaskMode maskMode, int prefixLen,
                                    float sinkLogit)
    {
        bool hasSink = !float.IsNegativeInfinity(sinkLogit);

        for (int i = rowStart; i < rowEnd; i++)
        {
            int qPos = positionOffset + i;
            var qRow = q.Slice(i * qStride + headIdx * headDim, headDim);
            var outRow = output.Slice(i * qStride + headIdx * headDim, headDim);
            outRow.Clear();

            int visibleEnd = VisibleEnd(maskMode, qPos, prefixLen, seqKv, slidingWindowSize);
            int visibleStart = VisibleStart(qPos, slidingWindowSize, maskMode);
            if (visibleStart >= visibleEnd)
                continue;

            int visibleLen = visibleEnd - visibleStart;

            if (visibleLen <= OneShotMaxKeys)
            {
                OneShotRow(k, v, qRow, outRow, scratch.Slice(0, visibleLen),
                           qPos, visibleStart, headDim, scale, kvStride, kvHeadIdx,
                           alibiSlope, softCap, hasSink, sinkLogit);
            }
            else
            {
                TiledRow(k, v, qRow, outRow, scratch.Slice(0, tileSize),
                         qPos, visibleStart, visibleEnd, headDim, scale, kvStride, kvHeadIdx,
                         tileSize, alibiSlope, softCap, hasSink, sinkLogit);
            }
        }
    }

    /// <summary>
    /// Single-shot attention for one query row: materialize the visible score row, mask-free
    /// (out-of-range keys are never scored), softmax it, then accumulate the weighted values.
    /// </summary>
    private static void OneShotRow(ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                   ReadOnlySpan<float> qRow, Span<float> outRow, Span<float> scores,
                                   int qPos, int visibleStart, int headDim, float scale, int kvStride,
                                   int kvHeadIdx, float alibiSlope, float softCap,
                                   bool hasSink, float sinkLogit)
    {
        int n = scores.Length;

        for (int j = 0; j < n; j++)
        {
            var kRow = k.Slice((visibleStart + j) * kvStride + kvHeadIdx * headDim, headDim);
            scores[j] = TensorPrimitives.Dot(qRow, kRow) * scale;
        }

        if (alibiSlope != 0f)
        {
            for (int j = 0; j < n; j++)
                scores[j] -= alibiSlope * (qPos - (visibleStart + j));
        }

        // Optional Gemma 2/3 attention-logit soft-cap, on raw scores, before softmax.
        if (softCap > 0f)
            ApplySoftCap(scores, softCap);

        // Fused shift+exp+store+sum softmax. The exp is precise since #501 (DOTLLM_FAST_EXP=1
        // restores the Schraudolph approximation, opt-in and CPU-only).
        if (hasSink)
            SoftmaxRowWithSink(scores, sinkLogit);
        else
            Softmax.ExecuteFast(scores, scores);

        for (int j = 0; j < n; j++)
        {
            float w = scores[j];
            if (w == 0f) continue;
            var vRow = v.Slice((visibleStart + j) * kvStride + kvHeadIdx * headDim, headDim);
            TensorPrimitives.MultiplyAdd(vRow, w, outRow, outRow);
        }
    }

    /// <summary>
    /// Tiled (online-softmax) attention for one query row. Used when the visible range is too long
    /// to materialize; tiles start at <paramref name="visibleStart"/> so tile boundaries — and hence
    /// every reduction — are a function of the query position alone.
    /// </summary>
    private static void TiledRow(ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                 ReadOnlySpan<float> qRow, Span<float> outRow, Span<float> tileScores,
                                 int qPos, int visibleStart, int visibleEnd, int headDim, float scale,
                                 int kvStride, int kvHeadIdx, int tileSize, float alibiSlope,
                                 float softCap, bool hasSink, float sinkLogit)
    {
        // Attention sink (gpt-oss): seed the online softmax as if a virtual key
        // with logit sinkLogit (and zero value vector) had already been processed.
        float maxSoFar = hasSink ? sinkLogit : float.NegativeInfinity;
        float sumExp = hasSink ? 1f : 0f;

        for (int tileBase = visibleStart; tileBase < visibleEnd; tileBase += tileSize)
        {
            int tileLen = Math.Min(tileSize, visibleEnd - tileBase);
            var scores = tileScores.Slice(0, tileLen);

            for (int j = 0; j < tileLen; j++)
            {
                var kRow = k.Slice((tileBase + j) * kvStride + kvHeadIdx * headDim, headDim);
                int keyPosition = tileBase + j;
                scores[j] = TensorPrimitives.Dot(qRow, kRow) * scale
                    - alibiSlope * (qPos - keyPosition);
            }

            // Optional Gemma 2/3 soft-cap on raw scores, before softmax (mirrors
            // attention_flash_f32.comp convention).
            if (softCap > 0f)
                ApplySoftCap(scores, softCap);

            float tileMax = TensorPrimitives.Max(scores);
            float newMax = MathF.Max(maxSoFar, tileMax);
            float correction = FastMath.FastExp(maxSoFar - newMax);

            if (correction < 1f)
            {
                sumExp *= correction;
                TensorPrimitives.Multiply(outRow, correction, outRow);
            }

            sumExp += FastMath.ExpSumAndStore(scores, scores, -newMax);

            for (int j = 0; j < tileLen; j++)
            {
                float w = scores[j];
                if (w == 0f) continue;
                var vRow = v.Slice((tileBase + j) * kvStride + kvHeadIdx * headDim, headDim);
                TensorPrimitives.MultiplyAdd(vRow, w, outRow, outRow);
            }

            maxSoFar = newMax;
        }

        if (sumExp > 0f)
            TensorPrimitives.Multiply(outRow, 1f / sumExp, outRow);
    }

    /// <summary>
    /// In-place softmax over <paramref name="row"/> whose denominator includes an
    /// extra sink logit: <c>p_j = exp(x_j - m) / (Σ exp(x_i - m) + exp(sink - m))</c>
    /// with <c>m = max(max(x), sink)</c>. Matches llama.cpp's
    /// <c>ggml_soft_max_add_sinks</c> semantics — the sink absorbs probability
    /// mass but contributes no value vector.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void SoftmaxRowWithSink(Span<float> row, float sink)
    {
        float max = TensorPrimitives.Max((ReadOnlySpan<float>)row);
        float m = MathF.Max(max, sink);
        TensorPrimitives.Add((ReadOnlySpan<float>)row, -m, row);
        PortableMath.Exp(row, row);
        float sum = TensorPrimitives.Sum((ReadOnlySpan<float>)row) + PortableMath.Exp(sink - m);
        TensorPrimitives.Multiply((ReadOnlySpan<float>)row, 1f / sum, row);
    }

    /// <summary>
    /// Computes KV tile size targeting L2 cache residency.
    /// Each tile loads Tc K vectors + Tc V vectors of headDim floats.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ComputeTileSize(int headDim)
    {
        const int L2Budget = 256 * 1024; // 256 KB conservative L2 estimate
        int bytesPerKvToken = headDim * sizeof(float) * 2; // K + V
        int tc = L2Budget / bytesPerKvToken;
        return Math.Clamp(tc, 64, MaxTileSize);
    }

    // ──────────────────── Parallel overloads ────────────────────

    /// <summary>
    /// Pointer-based attention with optional head-parallel execution via <paramref name="pool"/>.
    /// When pool is null or numHeads &lt; 2, falls back to the single-threaded span-based path.
    /// </summary>
    [SkipLocalsInit]
    public static unsafe void Execute(float* q, float* k, float* v, float* output,
                                      int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                      int positionOffset, ComputeThreadPool? pool,
                                      int? slidingWindowSize = null, float softCap = 0f,
                                      float[]? sinks = null)
        => Execute(q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                   positionOffset, 1.0f / MathF.Sqrt(headDim), pool, slidingWindowSize, softCap,
                   AttentionMaskMode.Causal, 0, sinks);

    /// <summary>
    /// Pointer-based attention with optional head-parallel execution and ALiBi.
    /// </summary>
    [SkipLocalsInit]
    public static unsafe void Execute(float* q, float* k, float* v, float* output,
                                      int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                      int positionOffset, float* alibiSlopes, ComputeThreadPool? pool,
                                      int? slidingWindowSize = null, float softCap = 0f)
        => Execute(q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                   positionOffset, 1.0f / MathF.Sqrt(headDim), alibiSlopes, pool, slidingWindowSize, softCap);

    /// <summary>
    /// Pointer-based attention with caller-provided scale and optional head-parallel execution.
    /// </summary>
    [SkipLocalsInit]
    public static unsafe void Execute(float* q, float* k, float* v, float* output,
                                      int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                      int positionOffset, float scale, ComputeThreadPool? pool,
                                      int? slidingWindowSize = null, float softCap = 0f,
                                      AttentionMaskMode maskMode = AttentionMaskMode.Causal, int prefixLen = 0,
                                      float[]? sinks = null)
        => Execute(q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                   positionOffset, scale, null, pool, slidingWindowSize, softCap, maskMode, prefixLen, sinks);

    /// <summary>
    /// Pointer-based attention with caller-provided scale, optional head-parallel execution, and ALiBi.
    /// </summary>
    [SkipLocalsInit]
    public static unsafe void Execute(float* q, float* k, float* v, float* output,
                                      int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                      int positionOffset, float scale, float* alibiSlopes,
                                      ComputeThreadPool? pool, int? slidingWindowSize = null,
                                      float softCap = 0f,
                                      AttentionMaskMode maskMode = AttentionMaskMode.Causal, int prefixLen = 0,
                                      float[]? sinks = null)
    {
        if (headDim <= 0)
            throw new ArgumentException($"headDim must be positive, got {headDim}", nameof(headDim));
        if (numHeads % numKvHeads != 0)
            throw new ArgumentException(
                $"numHeads ({numHeads}) must be divisible by numKvHeads ({numKvHeads})", nameof(numKvHeads));

        // Before the single-threaded fallback: decode past the one-shot bound takes the split-KV kernel at ANY thread count (with
        // no pool it runs inline), so a token's logits do not depend on whether a pool exists (#1927 E2c).
        if (DecodeSplitKvApplies(seqQ, seqKv, numHeads, numKvHeads, positionOffset, alibiSlopes, slidingWindowSize, softCap, maskMode, sinks))
        {
            ExecuteDecodeSplitKv(q, k, v, output, Math.Min(seqKv, positionOffset + 1), numHeads, numKvHeads, headDim, scale, pool);
            return;
        }

        if (pool is null || numHeads < 2)
        {
            // Fall back to span-based single-threaded path
            int qLen = seqQ * numHeads * headDim;
            int kvLen = seqKv * numKvHeads * headDim;
            Execute(
                new ReadOnlySpan<float>(q, qLen),
                new ReadOnlySpan<float>(k, kvLen),
                new ReadOnlySpan<float>(v, kvLen),
                new Span<float>(output, qLen),
                seqQ, seqKv, numHeads, numKvHeads, headDim, positionOffset, scale,
                alibiSlopes is null ? default : new ReadOnlySpan<float>(alibiSlopes, numHeads),
                slidingWindowSize, softCap, maskMode, prefixLen,
                sinks is null ? ReadOnlySpan<float>.Empty : sinks);
            return;
        }

        if (BlockedPrefillApplies(seqQ, seqKv, positionOffset, alibiSlopes, slidingWindowSize, softCap, maskMode, sinks))
        {
            ExecuteBlockedCausal(q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim, positionOffset, scale, pool);
            return;
        }

        fixed (float* sinksPtr = sinks)
        {
            var ctx = new AttentionCtx
            {
                Q = q, K = k, V = v, Output = output,
                SeqQ = seqQ, SeqKv = seqKv, NumHeads = numHeads, NumKvHeads = numKvHeads,
                HeadDim = headDim, Scale = scale, PositionOffset = positionOffset,
                GroupSize = numHeads / numKvHeads,
                QStride = numHeads * headDim,
                KvStride = numKvHeads * headDim,
                TileSize = ComputeTileSize(headDim),
                SlidingWindowSize = slidingWindowSize ?? 0,
                AlibiSlopes = alibiSlopes,
                SoftCap = softCap,
                MaskMode = maskMode,
                PrefixLen = prefixLen,
                Sinks = sinksPtr
            };
            pool.Dispatch((nint)(&ctx), &AttentionWorker);
        }
    }

    private unsafe struct AttentionCtx
    {
        public float* Q;
        public float* K;
        public float* V;
        public float* Output;
        public int SeqQ;
        public int SeqKv;
        public int NumHeads;
        public int NumKvHeads;
        public int HeadDim;
        public float Scale;
        public int PositionOffset;
        public int GroupSize;
        public int QStride;
        public int KvStride;
        public int TileSize;
        /// <summary>Sliding window size. 0 means no sliding window (full context).</summary>
        public int SlidingWindowSize;
        public float* AlibiSlopes;
        /// <summary>Gemma 2/3 attention-logit soft-cap. 0 = disabled.</summary>
        public float SoftCap;
        /// <summary>Attention mask mode. Causal (default) preserves the original fast path.</summary>
        public AttentionMaskMode MaskMode;
        /// <summary>Causal-prefix length for <see cref="AttentionMaskMode.Hybrid"/>.</summary>
        public int PrefixLen;
        /// <summary>Optional per-head sink logits [NumHeads] (gpt-oss). Null = no sinks.</summary>
        public float* Sinks;
    }

    [SkipLocalsInit]
    private static unsafe void AttentionWorker(nint ctxPtr, int threadIdx, int threadCount)
    {
        ref var ctx = ref Unsafe.AsRef<AttentionCtx>((void*)ctxPtr);

        // Partition heads across threads
        ComputeThreadPool.PartitionRange(ctx.NumHeads, threadIdx, threadCount, out int startHead, out int endHead);
        if (startHead >= ctx.NumHeads) return;

        var qSpan = new ReadOnlySpan<float>(ctx.Q, ctx.SeqQ * ctx.QStride);
        var kSpan = new ReadOnlySpan<float>(ctx.K, ctx.SeqKv * ctx.KvStride);
        var vSpan = new ReadOnlySpan<float>(ctx.V, ctx.SeqKv * ctx.KvStride);
        var outSpan = new Span<float>(ctx.Output, ctx.SeqQ * ctx.QStride);

        // Each worker gets its own row scratch — the same bound the single-threaded path uses.
        Span<float> scratch = stackalloc float[OneShotMaxKeys];

        for (int h = startHead; h < endHead; h++)
        {
            ExecuteHead(qSpan, kSpan, vSpan, outSpan, scratch,
                        ctx.SeqQ, ctx.SeqKv, ctx.HeadDim, ctx.Scale,
                        ctx.QStride, ctx.KvStride, ctx.PositionOffset, ctx.TileSize,
                        ctx.SlidingWindowSize, h, h / ctx.GroupSize,
                        ctx.AlibiSlopes is null ? 0f : ctx.AlibiSlopes[h],
                        ctx.SoftCap, ctx.MaskMode, ctx.PrefixLen,
                        ctx.Sinks is null ? float.NegativeInfinity : ctx.Sinks[h]);
        }
    }


    // ──────────────────── Blocked causal prefill over long KV (#1570) ────────────────────

    /// <summary>
    /// Environment variable: <c>0</c> disables <see cref="ExecuteBlockedCausal"/> (the head-parallel per-row path runs instead; A/B).
    /// </summary>
    public const string BlockedPrefillEnvVar = "DOTLLM_CPU_ATTN_BLOCKED";

    /// <summary>Runtime switch (tests, in-process A/B); initialised from <see cref="BlockedPrefillEnvVar"/>.</summary>
    internal static bool BlockedPrefillEnabled = Environment.GetEnvironmentVariable(BlockedPrefillEnvVar) != "0";

    /// <summary>Query tokens per work item; with GQA 16/4 that is 128 (token, head) rows sharing one K/V block.</summary>
    internal const int BlockedRowsPerItem = 32;

    /// <summary>Number of times <see cref="ExecuteBlockedCausal"/> ran (test and profiling hook).</summary>
    public static long BlockedPrefillCount;

    /// <summary>
    /// Whether the blocked kernel serves a call: plain causal GQA attention (no ALiBi, soft-cap, sinks, mask variant or sliding
    /// window) with at least one query row long enough to take the tiled online-softmax path. Shorter rows are one-shot in either
    /// kernel, and windowed layers never exceed their window, so the per-row path is left untouched there.
    /// </summary>
    internal static unsafe bool BlockedPrefillApplies(int seqQ, int seqKv, int positionOffset, float* alibiSlopes, int? slidingWindowSize,
                                                      float softCap, AttentionMaskMode maskMode, float[]? sinks)
        => BlockedPrefillEnabled && seqQ > 1 && alibiSlopes is null && (slidingWindowSize ?? 0) <= 0 && softCap == 0f
           && maskMode == AttentionMaskMode.Causal && sinks is null
           && Math.Min(seqKv, positionOffset + seqQ) > OneShotMaxKeys;

    private unsafe struct BlockedCausalCtx
    {
        public float* Q, K, V, Output;
        public int SeqQ, SeqKv, NumHeads, NumKvHeads, HeadDim, GroupSize, QStride, KvStride, TileSize, PositionOffset, RowsPerItem, ItemsPerKvHead;
        public float Scale;
        /// <summary>Next work item (dynamic scheduling: late row blocks see more keys than early ones).</summary>
        public int Next;
    }

    /// <summary>
    /// Causal GQA prefill attention blocked as <c>(KV head) x (query-row block) x (key tile)</c> (issue #1570). A work item is one KV
    /// head and <see cref="BlockedRowsPerItem"/> consecutive query tokens: all <c>groupSize</c> query heads of those tokens walk the
    /// same key tiles, so one K/V tile (hd128: 2 x 128 KiB at the 256-key tile) is read from L2 by every row of the item instead of
    /// being streamed from memory once per (head, row) as the per-row kernel does over a 32K history. Each tile's K and V slices of the
    /// item's KV head are first copied into dense per-worker buffers (#1927): read in place they sit one KV row apart (4 KiB at
    /// 8 x hd128), so a tile maps onto a few L1 sets and every dot refetches from L2. The copy changes no value or order.
    /// <para>
    /// The arithmetic of every row is exactly that of the per-row kernel: rows whose visible length fits the one-shot bound take
    /// <see cref="OneShotRow"/>; longer rows run <see cref="TiledRow"/>'s online softmax with the same tile size, the same tiles
    /// (anchored at key 0, which is every causal row's visible start) and the same primitives in the same order, so the output is
    /// bit-identical to the head-parallel path and the KV-length invariance of #525 is kept. Only the schedule differs: items are
    /// handed out dynamically from the heaviest (last) row block, which also uses every thread where the per-head partition idled
    /// <c>threads - numHeads</c> of them.
    /// </para>
    /// </summary>
    [SkipLocalsInit]
    internal static unsafe void ExecuteBlockedCausal(float* q, float* k, float* v, float* output,
                                                     int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                                     int positionOffset, float scale, ComputeThreadPool pool)
    {
        int rowsPerItem = Math.Min(BlockedRowsPerItem, seqQ);
        var ctx = new BlockedCausalCtx
        {
            Q = q, K = k, V = v, Output = output,
            SeqQ = seqQ, SeqKv = seqKv, NumHeads = numHeads, NumKvHeads = numKvHeads, HeadDim = headDim,
            GroupSize = numHeads / numKvHeads, QStride = numHeads * headDim, KvStride = numKvHeads * headDim,
            TileSize = ComputeTileSize(headDim), PositionOffset = positionOffset, Scale = scale,
            RowsPerItem = rowsPerItem, ItemsPerKvHead = (seqQ + rowsPerItem - 1) / rowsPerItem, Next = 0,
        };
        Interlocked.Increment(ref BlockedPrefillCount);
        pool.Dispatch((nint)(&ctx), &BlockedCausalWorker);
    }

    [SkipLocalsInit]
    private static unsafe void BlockedCausalWorker(nint ctxPtr, int threadIdx, int threadCount)
    {
        ref var ctx = ref Unsafe.AsRef<BlockedCausalCtx>((void*)ctxPtr);
        int items = ctx.NumKvHeads * ctx.ItemsPerKvHead;
        var qSpan = new ReadOnlySpan<float>(ctx.Q, ctx.SeqQ * ctx.QStride);
        var kSpan = new ReadOnlySpan<float>(ctx.K, ctx.SeqKv * ctx.KvStride);
        var vSpan = new ReadOnlySpan<float>(ctx.V, ctx.SeqKv * ctx.KvStride);
        var outSpan = new Span<float>(ctx.Output, ctx.SeqQ * ctx.QStride);
        Span<float> scratch = stackalloc float[OneShotMaxKeys];
        Span<float> maxSoFar = stackalloc float[BlockedRowsPerItem * 64];   // (token, head) rows of one item; groupSize <= 64
        Span<float> sumExp = stackalloc float[BlockedRowsPerItem * 64];
        int G = ctx.GroupSize;
        if (G > 64) throw new NotSupportedException("Blocked attention supports at most 64 query heads per KV head.");

        // Dense per-worker copies of one key tile's K and V slices for the item's KV head (#1927): bounded by TileSize x headDim.
        // F32 storage approval (rule 1): James 2026-11-21, bounded F32 tile pack; follows cache dtype under #1107 (256 KiB per worker
        // at hd128, context-independent, bit-identical). When the CPU cache moves to F16 (#1107) this pack becomes the F16 -> F32 tile load.
        Span<float> kPack = default, vPack = default;
        if (BlockedPackEnabled)
        {
            int packFloats = ctx.TileSize * ctx.HeadDim;
            KvTileBuffers tiles = t_kvTiles ??= new KvTileBuffers();
            tiles.Ensure(packFloats);
            kPack = new Span<float>(tiles.K, packFloats);
            vPack = new Span<float>(tiles.V, packFloats);
        }

        while (true)
        {
            int item = Interlocked.Increment(ref ctx.Next) - 1;
            if (item >= items) break;
            // Heaviest first: the last row block of each KV head sees the longest causal range.
            int kvHead = item % ctx.NumKvHeads;
            int block = ctx.ItemsPerKvHead - 1 - item / ctx.NumKvHeads;
            int t0 = block * ctx.RowsPerItem;
            int t1 = Math.Min(ctx.SeqQ, t0 + ctx.RowsPerItem);
            BlockedCausalItem(ref ctx, qSpan, kSpan, vSpan, outSpan, scratch, maxSoFar, sumExp, kPack, vPack, kvHead, t0, t1);
        }
    }

    /// <summary>
    /// Environment variable: <c>0</c> makes <see cref="BlockedCausalItem"/> read K/V slices in place instead of from a dense packed
    /// tile (#1927 A/B; the output is bit-identical either way).
    /// </summary>
    public const string BlockedPackEnvVar = "DOTLLM_CPU_ATTN_PACK";

    /// <summary>Runtime switch (tests, in-process A/B); initialised from <see cref="BlockedPackEnvVar"/>.</summary>
    internal static bool BlockedPackEnabled = Environment.GetEnvironmentVariable(BlockedPackEnvVar) != "0";

    /// <summary>
    /// Copies keys <c>[tileBase, tileBase + tileLen)</c> of KV head <paramref name="kvHead"/> from the strided cache layout
    /// <c>[key][kvHead][dim]</c> into <paramref name="dst"/> as dense rows of <paramref name="hd"/> floats. On a GQA model the source
    /// rows sit one full KV row apart (4 KiB on Qwen3-4B), so a 256-key tile maps onto a handful of L1 sets; the dense copy is
    /// contiguous and stays cache-resident for every query row of the item.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackKvTile(ReadOnlySpan<float> src, Span<float> dst, int tileBase, int tileLen, int kvStride, int kvHead, int hd)
    {
        int off = tileBase * kvStride + kvHead * hd;
        for (int j = 0; j < tileLen; j++, off += kvStride)
            src.Slice(off, hd).CopyTo(dst.Slice(j * hd, hd));
    }

    /// <summary>One work item: KV head <paramref name="kvHead"/>, query tokens <c>[t0, t1)</c>, all of its query heads.</summary>
    private static void BlockedCausalItem(ref BlockedCausalCtx ctx, ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                          Span<float> output, Span<float> scratch, Span<float> maxSoFar, Span<float> sumExp,
                                          Span<float> kPack, Span<float> vPack, int kvHead, int t0, int t1)
    {
        bool packed = !kPack.IsEmpty;
        int G = ctx.GroupSize, hd = ctx.HeadDim, qStride = ctx.QStride, kvStride = ctx.KvStride, tileSize = ctx.TileSize;
        float scale = ctx.Scale;
        int firstHead = kvHead * G;

        // Rows short enough for the one-shot form run it exactly as the per-row kernel does; the rest start the online softmax.
        int tiledFrom = t1;
        for (int t = t0; t < t1; t++)
        {
            int qPos = ctx.PositionOffset + t;
            int visibleEnd = Math.Min(ctx.SeqKv, qPos + 1);
            if (visibleEnd <= 0) { for (int g = 0; g < G; g++) output.Slice(t * qStride + (firstHead + g) * hd, hd).Clear(); continue; }
            if (visibleEnd > OneShotMaxKeys) { tiledFrom = t; break; }
            for (int g = 0; g < G; g++)
            {
                int h = firstHead + g;
                var outRow = output.Slice(t * qStride + h * hd, hd);
                outRow.Clear();
                OneShotRow(k, v, q.Slice(t * qStride + h * hd, hd), outRow, scratch.Slice(0, visibleEnd),
                           qPos, 0, hd, scale, kvStride, kvHead, 0f, 0f, false, float.NegativeInfinity);
            }
        }
        if (tiledFrom >= t1) return;

        int rows = (t1 - tiledFrom) * G;
        for (int r = 0; r < rows; r++)
        {
            maxSoFar[r] = float.NegativeInfinity;
            sumExp[r] = 0f;
            int t = tiledFrom + r / G, h = firstHead + r % G;
            output.Slice(t * qStride + h * hd, hd).Clear();
        }

        // Key tiles anchored at 0 (= every causal row's visible start), the per-row kernel's tile grid.
        int blockEnd = Math.Min(ctx.SeqKv, ctx.PositionOffset + t1);
        var tileScores = scratch.Slice(0, tileSize);
        // With packing, K/V slices are read from dense copies: row j of the tile at j * hd (stride hd, offset 0); else in place.
        ReadOnlySpan<float> kTile = packed ? kPack : k, vTile = packed ? vPack : v;
        int tileStride = packed ? hd : kvStride, headOff = packed ? 0 : kvHead * hd;
        for (int tileBase = 0; tileBase < blockEnd; tileBase += tileSize)
        {
            int keyBase = 0;
            if (packed)
            {
                // Every row of the item needs at most the keys below blockEnd; pack them once for all (token, head) rows.
                int packLen = Math.Min(tileSize, blockEnd - tileBase);
                PackKvTile(k, kPack, tileBase, packLen, kvStride, kvHead, hd);
                PackKvTile(v, vPack, tileBase, packLen, kvStride, kvHead, hd);
            }
            else
            {
                keyBase = tileBase;
            }

            for (int r = 0; r < rows; r++)
            {
                int t = tiledFrom + r / G, h = firstHead + r % G;
                int qPos = ctx.PositionOffset + t;
                int visibleEnd = Math.Min(ctx.SeqKv, qPos + 1);
                int tileLen = Math.Min(tileSize, visibleEnd - tileBase);
                if (tileLen <= 0) continue;   // this row's causal range ended before the tile: TiledRow would have no such tile
                var qRow = q.Slice(t * qStride + h * hd, hd);
                var outRow = output.Slice(t * qStride + h * hd, hd);
                var scores = tileScores.Slice(0, tileLen);

                for (int j = 0; j < tileLen; j++)
                {
                    var kRow = kTile.Slice((keyBase + j) * tileStride + headOff, hd);
                    // TiledRow subtracts `0f * (qPos - key)` here (ALiBi slope 0): x - (+0.0) is x for every x, so dropping it is exact.
                    scores[j] = TensorPrimitives.Dot(qRow, kRow) * scale;
                }

                float tileMax = TensorPrimitives.Max(scores);
                float newMax = MathF.Max(maxSoFar[r], tileMax);
                float correction = FastMath.FastExp(maxSoFar[r] - newMax);
                if (correction < 1f)
                {
                    sumExp[r] *= correction;
                    TensorPrimitives.Multiply(outRow, correction, outRow);
                }
                sumExp[r] += FastMath.ExpSumAndStore(scores, scores, -newMax);

                for (int j = 0; j < tileLen; j++)
                {
                    float w = scores[j];
                    if (w == 0f) continue;
                    var vRow = vTile.Slice((keyBase + j) * tileStride + headOff, hd);
                    TensorPrimitives.MultiplyAdd(vRow, w, outRow, outRow);
                }
                maxSoFar[r] = newMax;
            }
        }

        for (int r = 0; r < rows; r++)
        {
            if (sumExp[r] > 0f)
            {
                int t = tiledFrom + r / G, h = firstHead + r % G;
                var outRow = output.Slice(t * qStride + h * hd, hd);
                TensorPrimitives.Multiply(outRow, 1f / sumExp[r], outRow);
            }
        }
    }

    // ──────────────────── Split-KV decode attention (#1927 E2c) ────────────────────

    /// <summary>
    /// Environment variable selecting the split-KV decode kernel's partial-output storage: <c>f16</c> (default), <c>f32</c> (control
    /// arm) or <c>0</c> (off: the per-head <see cref="TiledRow"/> path).
    /// </summary>
    public const string DecodeSplitKvEnvVar = "DOTLLM_CPU_ATTN_SPLITKV";

    /// <summary>
    /// Split-KV decode mode (tests, in-process A/B, quality gates); initialised from <see cref="DecodeSplitKvEnvVar"/>.
    /// </summary>
    public static DecodeSplitKvPartials DecodeSplitKv { get; set; } =
        Environment.GetEnvironmentVariable(DecodeSplitKvEnvVar)?.Trim().ToLowerInvariant() switch
        {
            "0" or "off" => DecodeSplitKvPartials.Off,
            "f32" => DecodeSplitKvPartials.F32,
            _ => DecodeSplitKvPartials.F16,
        };

    [ThreadStatic] private static DecodeSplitKvPartials? t_decodeSplitKvOverride;

    /// <summary>The mode decode on the CURRENT thread uses: a thread-scoped override if one is active, else <see cref="DecodeSplitKv"/>.</summary>
    internal static DecodeSplitKvPartials EffectiveDecodeSplitKv => t_decodeSplitKvOverride ?? DecodeSplitKv;

    /// <summary>
    /// Pins the split-KV mode for attention calls made from the calling thread until the scope is disposed (tests: a reference arm
    /// that must be the tiled path, without racing other tests through the process-wide <see cref="DecodeSplitKv"/>). The decision
    /// is taken on the thread that calls <c>Execute</c> (the model's forward thread), never on pool workers.
    /// </summary>
    internal static DecodeSplitKvScope OverrideDecodeSplitKvOnThisThread(DecodeSplitKvPartials mode)
    {
        var scope = new DecodeSplitKvScope(t_decodeSplitKvOverride);
        t_decodeSplitKvOverride = mode;
        return scope;
    }

    /// <summary>Restores the previous thread-scoped split-KV override on dispose.</summary>
    internal readonly struct DecodeSplitKvScope : IDisposable
    {
        private readonly DecodeSplitKvPartials? _previous;
        internal DecodeSplitKvScope(DecodeSplitKvPartials? previous) => _previous = previous;
        /// <inheritdoc/>
        public void Dispose() => t_decodeSplitKvOverride = _previous;
    }

    /// <summary>Keys per split-KV range. Fixed (not <c>seqKv / threads</c>), so the result does not depend on the thread count.</summary>
    internal const int SplitKvRangeKeys = 256;

    /// <summary>Number of times <see cref="ExecuteDecodeSplitKv"/> ran (test and profiling hook).</summary>
    public static long DecodeSplitKvCount;

    /// <summary>
    /// Whether the split-KV kernel serves a call: one query row (decode), plain causal GQA attention (no ALiBi, soft-cap, sinks,
    /// mask variant or sliding window), and a visible range past the one-shot bound (shorter rows keep the exact one-shot form).
    /// </summary>
    internal static unsafe bool DecodeSplitKvApplies(int seqQ, int seqKv, int numHeads, int numKvHeads, int positionOffset, float* alibiSlopes,
                                                     int? slidingWindowSize, float softCap, AttentionMaskMode maskMode, float[]? sinks)
        => EffectiveDecodeSplitKv != DecodeSplitKvPartials.Off && seqQ == 1 && alibiSlopes is null && (slidingWindowSize ?? 0) <= 0
           && softCap == 0f && maskMode == AttentionMaskMode.Causal && sinks is null && numHeads <= 256
           && Math.Min(seqKv, positionOffset + 1) > OneShotMaxKeys;

    private unsafe struct SplitKvCtx
    {
        public float* Q, K, V, Output, PartM, PartS, PartF32;
        public Half* PartF16;
        public int NumHeads, HeadDim, GroupSize, KvStride, Visible, Ranges;
        public float Scale;
        public int Next;
    }

    /// <summary>
    /// Decode attention split over the KEY range (llama.cpp's shape, issue #1927 E2c). Pass 1: fixed 256-key ranges are claimed
    /// dynamically; each walks its keys in order and reads every K and V row once for ALL query heads (whole 4 KiB rows: a sequential
    /// stream, and one read per GQA group instead of one per query head), keeping the range's running max and exp-sum in F32 and its
    /// normalised output in a per-worker F32 accumulator, then stores the output as F16 (or F32, the control arm) with the max and sum
    /// as F32 scalars. Pass 2 combines the ranges of each head in range order: <c>out = Σ s_r e^(m_r - M) o_r / Σ s_r e^(m_r - M)</c>.
    /// <para>
    /// Not bit-identical to <see cref="TiledRow"/> (the per-head online recurrence is replaced by a combine, and the partials are
    /// rounded to F16): a token's attention output differs between decode and prefill (#530). Gated on teacher-forced KL/PPL at depth
    /// (James 2026-11-21: F16 partials, F32 running max/sum, F32-partials control arm). The result is thread-count independent: the
    /// ranges and the combine order are fixed. Partials cost <c>ceil(visible / 256) x numHeads x (2 x headDim + 8)</c> bytes
    /// (248 KiB at 7.6K keys, 32 heads, hd128, F16: 240 KiB outputs + 7.5 KiB F32 max/sum), held by the calling thread and grown on demand.
    /// </para>
    /// </summary>
    [SkipLocalsInit]
    internal static unsafe void ExecuteDecodeSplitKv(float* q, float* k, float* v, float* output, int visible,
                                                    int numHeads, int numKvHeads, int headDim, float scale, ComputeThreadPool? pool)
    {
        int ranges = (visible + SplitKvRangeKeys - 1) / SplitKvRangeKeys;
        bool f16 = EffectiveDecodeSplitKv != DecodeSplitKvPartials.F32;   // read once: the buffers and the kernel use the same choice
        SplitKvPartialBuffers parts = t_splitKvParts ??= new SplitKvPartialBuffers();
        parts.Ensure(ranges * numHeads, headDim, f16);
        var ctx = new SplitKvCtx
        {
            Q = q, K = k, V = v, Output = output, PartM = parts.M, PartS = parts.S,
            PartF32 = f16 ? null : parts.O32, PartF16 = f16 ? parts.O16 : null,
            NumHeads = numHeads, HeadDim = headDim, GroupSize = numHeads / numKvHeads, KvStride = numKvHeads * headDim,
            Visible = visible, Ranges = ranges, Scale = scale, Next = 0,
        };
        Interlocked.Increment(ref DecodeSplitKvCount);
        t_decodeSplitKvCalls++;
        if (pool is null)
        {
            SplitKvRangeWorker((nint)(&ctx), 0, 1);
            ctx.Next = 0;
            SplitKvCombineWorker((nint)(&ctx), 0, 1);
            return;
        }
        pool.Dispatch((nint)(&ctx), &SplitKvRangeWorker);
        ctx.Next = 0;
        pool.Dispatch((nint)(&ctx), &SplitKvCombineWorker);
    }

    /// <summary>Split-KV calls dispatched from the CURRENT thread (tests: immune to concurrent decodes on other threads).</summary>
    [ThreadStatic] internal static long t_decodeSplitKvCalls;

    [SkipLocalsInit]
    private static unsafe void SplitKvRangeWorker(nint ctxPtr, int threadIdx, int threadCount)
    {
        ref var ctx = ref Unsafe.AsRef<SplitKvCtx>((void*)ctxPtr);
        int H = ctx.NumHeads, hd = ctx.HeadDim, G = ctx.GroupSize, R = SplitKvRangeKeys;
        KvTileBuffers tiles = t_kvTiles ??= new KvTileBuffers();
        tiles.Ensure(Math.Max(H * R, H * hd));
        float* sc = tiles.K;    // scores [H][R]
        float* acc = tiles.V;   // F32 output accumulators [H][hd]

        while (true)
        {
            int r = Interlocked.Increment(ref ctx.Next) - 1;
            if (r >= ctx.Ranges) break;
            int k0 = r * R, len = Math.Min(R, ctx.Visible - k0);

            // Scores, key-major: each K row is read once, front to back, for every query head.
            for (int j = 0; j < len; j++)
            {
                float* kRow = ctx.K + (long)(k0 + j) * ctx.KvStride;
                for (int h = 0; h < H; h++)
                    sc[h * R + j] = TensorPrimitives.Dot(new ReadOnlySpan<float>(ctx.Q + (long)h * hd, hd),
                                                         new ReadOnlySpan<float>(kRow + (long)(h / G) * hd, hd)) * ctx.Scale;
            }

            int pBase = r * H;
            for (int h = 0; h < H; h++)
            {
                var s = new Span<float>(sc + h * R, len);
                float m = TensorPrimitives.Max((ReadOnlySpan<float>)s);
                ctx.PartM[pBase + h] = m;
                ctx.PartS[pBase + h] = FastMath.ExpSumAndStore(s, s, -m);   // >= 1: the max key contributes e^0
            }

            new Span<float>(acc, H * hd).Clear();
            for (int j = 0; j < len; j++)
            {
                float* vRow = ctx.V + (long)(k0 + j) * ctx.KvStride;
                for (int h = 0; h < H; h++)
                {
                    float w = sc[h * R + j];
                    if (w == 0f) continue;
                    var o = new Span<float>(acc + (long)h * hd, hd);
                    TensorPrimitives.MultiplyAdd(new ReadOnlySpan<float>(vRow + (long)(h / G) * hd, hd), w, o, o);
                }
            }

            // Store each head's range output normalised by its own sum (|o| <= max |V|, F16-safe), as F16 or F32.
            for (int h = 0; h < H; h++)
            {
                var o = new Span<float>(acc + (long)h * hd, hd);
                float inv = 1f / ctx.PartS[pBase + h];
                long off = (long)(pBase + h) * hd;
                if (ctx.PartF16 != null)
                {
                    TensorPrimitives.Multiply(o, inv, o);
                    TensorPrimitives.ConvertToHalf(o, new Span<Half>(ctx.PartF16 + off, hd));
                }
                else
                {
                    TensorPrimitives.Multiply(o, inv, new Span<float>(ctx.PartF32 + off, hd));
                }
            }
        }
    }

    [SkipLocalsInit]
    private static unsafe void SplitKvCombineWorker(nint ctxPtr, int threadIdx, int threadCount)
    {
        ref var ctx = ref Unsafe.AsRef<SplitKvCtx>((void*)ctxPtr);
        int H = ctx.NumHeads, hd = ctx.HeadDim;
        float* tmp = stackalloc float[hd];
        while (true)
        {
            int h = Interlocked.Increment(ref ctx.Next) - 1;
            if (h >= H) break;
            float M = float.NegativeInfinity;
            for (int r = 0; r < ctx.Ranges; r++) M = MathF.Max(M, ctx.PartM[r * H + h]);
            var o = new Span<float>(ctx.Output + (long)h * hd, hd);
            o.Clear();
            float den = 0f;
            for (int r = 0; r < ctx.Ranges; r++)
            {
                int p = r * H + h;
                float w = ctx.PartS[p] * MathF.Exp(ctx.PartM[p] - M);
                den += w;
                ReadOnlySpan<float> part;
                if (ctx.PartF16 != null)
                {
                    TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(ctx.PartF16 + (long)p * hd, hd), new Span<float>(tmp, hd));
                    part = new ReadOnlySpan<float>(tmp, hd);
                }
                else
                {
                    part = new ReadOnlySpan<float>(ctx.PartF32 + (long)p * hd, hd);
                }
                TensorPrimitives.MultiplyAdd(part, w, o, o);
            }
            TensorPrimitives.Multiply(o, 1f / den, o);
        }
    }

    /// <summary>
    /// Split-KV partials of the calling (dispatching) thread: per (range, head) max and sum (F32) and the normalised output (F16, or
    /// F32 for the control arm). Grown on demand, never shrunk; freed by the finalizer at thread exit or by
    /// <see cref="TrimTurboQuantTileBuffers(ComputeThreadPool?)"/>.
    /// </summary>
    private sealed unsafe class SplitKvPartialBuffers
    {
        public float* M, S, O32;
        public Half* O16;
        private long _slots, _o16, _o32;

        /// <summary>Slots currently allocated (test hook for the growth policy).</summary>
        internal long Slots => _slots;

        public void Ensure(int slots, int headDim, bool f16)
        {
            bool f32 = !f16;
            // Geometric growth (#1927 review M1): decode adds a range every 256 keys, so exact-fit growth would free and re-allocate
            // on the hot path every 256 tokens. Doubling bounds that to O(log context) re-allocations.
            if (_slots < slots)
            {
                if (M != null) { NativeMemory.AlignedFree(M); NativeMemory.AlignedFree(S); }
                slots = (int)Math.Min(int.MaxValue, Math.Max(slots, 2L * _slots));
                M = (float*)NativeMemory.AlignedAlloc((nuint)slots * sizeof(float), 64);
                S = (float*)NativeMemory.AlignedAlloc((nuint)slots * sizeof(float), 64);
                _slots = slots;
            }
            slots = (int)_slots;
            long need = (long)slots * headDim;
            if (!f32 && _o16 < need)
            {
                if (O16 != null) NativeMemory.AlignedFree(O16);
                O16 = (Half*)NativeMemory.AlignedAlloc((nuint)need * 2, 64);
                _o16 = need;
            }
            if (f32 && _o32 < need)
            {
                if (O32 != null) NativeMemory.AlignedFree(O32);
                O32 = (float*)NativeMemory.AlignedAlloc((nuint)need * sizeof(float), 64);
                _o32 = need;
            }
        }

        public void Free()
        {
            if (M != null) NativeMemory.AlignedFree(M);
            if (S != null) NativeMemory.AlignedFree(S);
            if (O16 != null) NativeMemory.AlignedFree(O16);
            if (O32 != null) NativeMemory.AlignedFree(O32);
            M = S = O32 = null; O16 = null; _slots = _o16 = _o32 = 0;
        }

        ~SplitKvPartialBuffers() => Free();
    }

    [ThreadStatic] private static SplitKvPartialBuffers? t_splitKvParts;

    /// <summary>Split-KV partial slots (range x head) the calling thread holds; 0 when none (test hook).</summary>
    internal static long SplitKvPartialSlotsOnThisThread => t_splitKvParts?.Slots ?? 0;

    // ──────────────────── Bidirectional encoder attention (#1402) ────────────────────

    private unsafe struct BlockedCtx
    {
        public float* Q, K, V, Output;
        public int Seq, NumHeads, HeadDim, QStride, QBlock, BlocksPerHead, TileSize;
        public float Scale;
    }

    /// <summary>
    /// Full (bidirectional, no GQA, no mask) self-attention for BERT-class encoders, parallelised over
    /// <c>head x query-block</c> work items on <paramref name="pool"/>. Each query row runs exactly the arithmetic of
    /// the single-threaded <c>Execute</c>, so the result is bit-identical; rows are independent, so only the
    /// schedule changes. Layout of q/k/v/output: <c>[seq, numHeads * headDim]</c>.
    /// </summary>
    [SkipLocalsInit]
    public static unsafe void ExecuteBidirectional(float* q, float* k, float* v, float* output,
                                                   int seq, int numHeads, int headDim, float scale,
                                                   ComputeThreadPool? pool)
    {
        if (pool is null || pool.ThreadCount < 2)
        {
            int len = seq * numHeads * headDim;
            Execute(new ReadOnlySpan<float>(q, len), new ReadOnlySpan<float>(k, len), new ReadOnlySpan<float>(v, len),
                    new Span<float>(output, len), seq, seq, numHeads, numHeads, headDim, 0, scale, default, null, 0f,
                    AttentionMaskMode.Bidirectional, 0, default);
            return;
        }

        // Aim for ~8 work items per thread so the static partition stays balanced; a block is at least 4 rows.
        int target = pool.ThreadCount * 8;
        int blocksPerHead = Math.Clamp(target / numHeads, 1, Math.Max(1, seq / 4));
        int qBlock = (seq + blocksPerHead - 1) / blocksPerHead;
        blocksPerHead = (seq + qBlock - 1) / qBlock;
        var ctx = new BlockedCtx
        {
            Q = q, K = k, V = v, Output = output, Seq = seq, NumHeads = numHeads, HeadDim = headDim,
            QStride = numHeads * headDim, QBlock = qBlock, BlocksPerHead = blocksPerHead,
            TileSize = ComputeTileSize(headDim), Scale = scale,
        };
        pool.Dispatch((nint)(&ctx), &BlockedWorker);
    }

    [SkipLocalsInit]
    private static unsafe void BlockedWorker(nint ctxPtr, int threadIdx, int threadCount)
    {
        ref var ctx = ref Unsafe.AsRef<BlockedCtx>((void*)ctxPtr);
        int items = ctx.NumHeads * ctx.BlocksPerHead;
        ComputeThreadPool.PartitionRange(items, threadIdx, threadCount, out int start, out int end);
        if (start >= end) return;

        int len = ctx.Seq * ctx.QStride;
        var qSpan = new ReadOnlySpan<float>(ctx.Q, len);
        var kSpan = new ReadOnlySpan<float>(ctx.K, len);
        var vSpan = new ReadOnlySpan<float>(ctx.V, len);
        var outSpan = new Span<float>(ctx.Output, len);
        Span<float> scratch = stackalloc float[OneShotMaxKeys];

        for (int item = start; item < end; item++)
        {
            int h = item / ctx.BlocksPerHead;
            int b = item - h * ctx.BlocksPerHead;
            int r0 = b * ctx.QBlock;
            int r1 = Math.Min(ctx.Seq, r0 + ctx.QBlock);
            ExecuteHeadRows(qSpan, kSpan, vSpan, outSpan, scratch, r0, r1, ctx.Seq, ctx.HeadDim, ctx.Scale,
                            ctx.QStride, ctx.QStride, 0, ctx.TileSize, 0, h, h, 0f, 0f,
                            AttentionMaskMode.Bidirectional, 0, float.NegativeInfinity);
        }
    }

    /// <summary>
    /// Scalar reference implementation for correctness verification.
    /// Convenience overload that computes <c>scale = 1/sqrt(headDim)</c>.
    /// </summary>
    [SkipLocalsInit]
    internal static void ExecuteScalar(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                        Span<float> output,
                                        int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                        int positionOffset, int? slidingWindowSize = null, float softCap = 0f)
        => ExecuteScalar(q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                         positionOffset, 1.0f / MathF.Sqrt(headDim), default, slidingWindowSize, softCap);

    /// <summary>
    /// Scalar reference implementation with ALiBi.
    /// </summary>
    [SkipLocalsInit]
    internal static void ExecuteScalar(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                        Span<float> output,
                                        int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                        int positionOffset, ReadOnlySpan<float> alibiSlopes,
                                        int? slidingWindowSize = null, float softCap = 0f)
        => ExecuteScalar(q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                         positionOffset, 1.0f / MathF.Sqrt(headDim), alibiSlopes, slidingWindowSize, softCap);

    /// <summary>
    /// Scalar reference implementation with caller-provided scale.
    /// </summary>
    [SkipLocalsInit]
    internal static void ExecuteScalar(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                        Span<float> output,
                                        int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                        int positionOffset, float scale, int? slidingWindowSize = null,
                                        float softCap = 0f)
        => ExecuteScalar(q, k, v, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                         positionOffset, scale, default, slidingWindowSize, softCap);

    /// <summary>
    /// Scalar reference implementation with caller-provided scale and ALiBi.
    /// </summary>
    [SkipLocalsInit]
    internal static void ExecuteScalar(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
                                        Span<float> output,
                                        int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                        int positionOffset, float scale, ReadOnlySpan<float> alibiSlopes,
                                        int? slidingWindowSize = null, float softCap = 0f,
                                        AttentionMaskMode maskMode = AttentionMaskMode.Causal, int prefixLen = 0,
                                        ReadOnlySpan<float> sinks = default)
    {
        if (headDim <= 0)
            throw new ArgumentException($"headDim must be positive, got {headDim}", nameof(headDim));
        if (numHeads % numKvHeads != 0)
            throw new ArgumentException(
                $"numHeads ({numHeads}) must be divisible by numKvHeads ({numKvHeads})", nameof(numKvHeads));
        ValidateAlibiSlopes(alibiSlopes, numHeads);

        int groupSize = numHeads / numKvHeads;
        int qStride = numHeads * headDim;
        int kvStride = numKvHeads * headDim;

        float[] scores = new float[seqQ * seqKv];

        for (int h = 0; h < numHeads; h++)
        {
            int kvH = h / groupSize;

            // Scores: Q_h @ K_kvH^T
            for (int i = 0; i < seqQ; i++)
            {
                for (int j = 0; j < seqKv; j++)
                {
                    float dot = 0;
                    for (int d = 0; d < headDim; d++)
                        dot += q[i * qStride + h * headDim + d] * k[j * kvStride + kvH * headDim + d];
                    scores[i * seqKv + j] = dot * scale
                        - GetAlibiSlope(alibiSlopes, h) * (positionOffset + i - j);
                }
            }

            // Optional Gemma 2/3 attention-logit soft-cap (pre-mask, pre-softmax).
            if (softCap > 0f)
            {
                for (int i = 0; i < seqQ * seqKv; i++)
                    scores[i] = softCap * MathF.Tanh(scores[i] / softCap);
            }

            // Attention mask. Causal (default) reproduces the original j > positionOffset+i rule;
            // Bidirectional applies no upper bound; Hybrid is causal below prefixLen, open above.
            for (int i = 0; i < seqQ; i++)
            {
                int qPos = positionOffset + i;
                int upperExclusive = VisibleEnd(maskMode, qPos, prefixLen, seqKv, slidingWindowSize ?? 0);
                for (int j = upperExclusive; j < seqKv; j++)
                    scores[i * seqKv + j] = float.NegativeInfinity;
            }

            // Sliding window mask
            if (slidingWindowSize.HasValue)
            {
                int window = slidingWindowSize.Value;
                for (int i = 0; i < seqQ; i++)
                {
                    int earliestVisible = VisibleStart(positionOffset + i, window, maskMode);
                    for (int j = 0; j < seqKv && j < earliestVisible; j++)
                    {
                        scores[i * seqKv + j] = float.NegativeInfinity;
                    }
                }
            }

            // Softmax per row (with optional gpt-oss sink logit joining the denominator)
            if (sinks.IsEmpty)
            {
                for (int i = 0; i < seqQ; i++)
                    Softmax.ExecuteScalar(scores.AsSpan(i * seqKv, seqKv), scores.AsSpan(i * seqKv, seqKv));
            }
            else
            {
                float sink = sinks[h];
                for (int i = 0; i < seqQ; i++)
                {
                    var row = scores.AsSpan(i * seqKv, seqKv);
                    float m = sink;
                    for (int j = 0; j < seqKv; j++) m = MathF.Max(m, row[j]);
                    float sum = PortableMath.Exp(sink - m);
                    for (int j = 0; j < seqKv; j++)
                    {
                        row[j] = MathF.Exp(row[j] - m);
                        sum += row[j];
                    }
                    float inv = 1f / sum;
                    for (int j = 0; j < seqKv; j++) row[j] *= inv;
                }
            }

            // Weighted values
            for (int i = 0; i < seqQ; i++)
            {
                for (int d = 0; d < headDim; d++)
                {
                    float sum = 0;
                    for (int j = 0; j < seqKv; j++)
                        sum += scores[i * seqKv + j] * v[j * kvStride + kvH * headDim + d];
                    output[i * qStride + h * headDim + d] = sum;
                }
            }
        }
    }

    /// <summary>
    /// Computes scaled dot-product scores: <c>scores[i,j] = (Q_h[i,:] · K_kvH[j,:]) * scale</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ScaledDotProductScores(ReadOnlySpan<float> q, ReadOnlySpan<float> k,
                                                 Span<float> scores,
                                                 int seqQ, int seqKv, int headDim, float scale,
                                                 int headIdx, int kvHeadIdx,
                                                 int qStride, int kvStride)
    {
        for (int i = 0; i < seqQ; i++)
        {
            var qRow = q.Slice(i * qStride + headIdx * headDim, headDim);
            for (int j = 0; j < seqKv; j++)
            {
                var kRow = k.Slice(j * kvStride + kvHeadIdx * headDim, headDim);
                scores[i * seqKv + j] = TensorPrimitives.Dot(qRow, kRow) * scale;
            }
        }
    }

    /// <summary>
    /// Adds ALiBi score bias in-place: <c>score[i,j] += -slope * (positionOffset + i - j)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ApplyAlibiBias(Span<float> scores, int seqQ, int seqKv, int positionOffset, float slope)
    {
        if (slope == 0f) return;

        for (int i = 0; i < seqQ; i++)
        {
            int queryPosition = positionOffset + i;
            for (int j = 0; j < seqKv; j++)
                scores[i * seqKv + j] -= slope * (queryPosition - j);
        }
    }

    private static void ValidateAlibiSlopes(ReadOnlySpan<float> alibiSlopes, int numHeads)
    {
        if (!alibiSlopes.IsEmpty && alibiSlopes.Length < numHeads)
            throw new ArgumentException(
                $"ALiBi slope count ({alibiSlopes.Length}) must be at least numHeads ({numHeads}).",
                nameof(alibiSlopes));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float GetAlibiSlope(ReadOnlySpan<float> alibiSlopes, int headIdx) =>
        alibiSlopes.IsEmpty ? 0f : alibiSlopes[headIdx];

    /// <summary>
    /// Applies the Gemma 2/3 attention-logit soft-cap in place: <c>s = softCap * tanh(s / softCap)</c>.
    /// Caller must ensure <paramref name="softCap"/> &gt; 0. Mirrors the Vulkan FA shader convention
    /// (<c>attention_flash_f32.comp</c>) — applied to raw scores (post scale and ALiBi, pre causal mask).
    /// Uses <see cref="TensorPrimitives"/> for SIMD-accelerated tanh.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ApplySoftCap(Span<float> scores, float softCap)
    {
        // s' = softCap * tanh(s / softCap).
        // SIMD path: divide-in-place, tanh-in-place, multiply-in-place. The TensorPrimitives
        // overloads accept aliased source/destination spans.
        float inv = 1.0f / softCap;
        TensorPrimitives.Multiply(scores, inv, scores);
        TensorPrimitives.Tanh(scores, scores);
        TensorPrimitives.Multiply(scores, softCap, scores);
    }

    /// <summary>
    /// Applies causal (autoregressive) mask. Sets <c>scores[i,j] = -inf</c> where
    /// <c>j &gt; positionOffset + i</c> (query at position <c>positionOffset + i</c>
    /// cannot attend to keys at later positions).
    /// Optionally applies a sliding window mask that limits attention to the most recent
    /// <paramref name="slidingWindowSize"/> positions.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ApplyCausalMask(Span<float> scores, int seqQ, int seqKv, int positionOffset,
                                         int? slidingWindowSize = null)
    {
        for (int i = 0; i < seqQ; i++)
        {
            for (int j = positionOffset + i + 1; j < seqKv; j++)
            {
                scores[i * seqKv + j] = float.NegativeInfinity;
            }
        }

        ApplySlidingWindowMask(scores, seqQ, seqKv, positionOffset, slidingWindowSize);
    }

    /// <summary>
    /// Applies the optional sliding-window lower bound in place: masks any key earlier than
    /// <c>positionOffset + i - window + 1</c>. Shared by every mask mode (the window limit composes
    /// with causal / bidirectional / hybrid alike). No-op when <paramref name="slidingWindowSize"/>
    /// is null.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplySlidingWindowMask(Span<float> scores, int seqQ, int seqKv,
                                               int positionOffset, int? slidingWindowSize)
    {
        if (!slidingWindowSize.HasValue) return;

        int window = slidingWindowSize.Value;
        for (int i = 0; i < seqQ; i++)
        {
            int earliestVisible = positionOffset + i - window + 1;
            for (int j = 0; j < seqKv && j < earliestVisible; j++)
            {
                scores[i * seqKv + j] = float.NegativeInfinity;
            }
        }
    }

    /// <summary>
    /// Applies the attention mask selected by <paramref name="mode"/>:
    /// <list type="bullet">
    /// <item><see cref="AttentionMaskMode.Causal"/> — identical to <see cref="ApplyCausalMask"/>
    /// (the byte-identical fast path).</item>
    /// <item><see cref="AttentionMaskMode.Bidirectional"/> — no causal upper bound; only the optional
    /// sliding window is applied.</item>
    /// <item><see cref="AttentionMaskMode.Hybrid"/> — query positions <c>&lt; prefixLen</c> stay causal;
    /// query positions <c>&gt;= prefixLen</c> attend to the full <c>[0, seqKv)</c> range.</item>
    /// </list>
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ApplyMask(Span<float> scores, int seqQ, int seqKv, int positionOffset,
                                   AttentionMaskMode mode, int prefixLen, int? slidingWindowSize = null)
    {
        switch (mode)
        {
            case AttentionMaskMode.Causal:
                // Exact original fast path — preserved verbatim for byte-identical causal output.
                ApplyCausalMask(scores, seqQ, seqKv, positionOffset, slidingWindowSize);
                return;

            case AttentionMaskMode.Bidirectional:
                // No causal upper bound; sliding window (if any) still applies.
                ApplySlidingWindowMask(scores, seqQ, seqKv, positionOffset, slidingWindowSize);
                return;

            case AttentionMaskMode.SymmetricWindow:
                if (slidingWindowSize is int sw && sw > 0)
                {
                    int half = sw / 2;
                    for (int i = 0; i < seqQ; i++)
                    {
                        int qPos = positionOffset + i;
                        for (int j = 0; j < seqKv; j++)
                            if (j < qPos - half || j > qPos + half)
                                scores[i * seqKv + j] = float.NegativeInfinity;
                    }
                }
                return;

            case AttentionMaskMode.Hybrid:
                // Causal prefix; bidirectional canvas. A prefix query (qPos < prefixLen) masks
                // future keys exactly like the causal path; a canvas query (qPos >= prefixLen)
                // attends to every key in [0, seqKv).
                for (int i = 0; i < seqQ; i++)
                {
                    int qPos = positionOffset + i;
                    if (qPos < prefixLen)
                    {
                        for (int j = qPos + 1; j < seqKv; j++)
                            scores[i * seqKv + j] = float.NegativeInfinity;
                    }
                }
                ApplySlidingWindowMask(scores, seqQ, seqKv, positionOffset, slidingWindowSize);
                return;
        }
    }

    /// <summary>
    /// Computes the per-query exclusive visible upper bound for the tiled / online-softmax paths.
    /// Causal: <c>min(seqKv, qPos+1)</c>. Bidirectional: <c>seqKv</c>. Hybrid: causal for prefix
    /// queries, <c>seqKv</c> for canvas queries.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int VisibleEnd(AttentionMaskMode mode, int qPos, int prefixLen, int seqKv, int slidingWindowSize = 0)
    {
        switch (mode)
        {
            case AttentionMaskMode.Bidirectional:
                return seqKv;
            case AttentionMaskMode.SymmetricWindow:
                // Windowed layer: keys up to qPos + window/2 (inclusive); no window: fully bidirectional.
                return slidingWindowSize > 0 ? Math.Min(seqKv, qPos + slidingWindowSize / 2 + 1) : seqKv;
            case AttentionMaskMode.Hybrid:
                return qPos < prefixLen ? Math.Min(seqKv, qPos + 1) : seqKv;
            default: // Causal
                return Math.Min(seqKv, qPos + 1);
        }
    }

    /// <summary>
    /// Computes the per-query inclusive visible lower bound. Without a sliding window this is 0;
    /// with one it is <c>max(0, qPos - window + 1)</c>. Independent of <c>seqKv</c> by construction.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int VisibleStart(int qPos, int slidingWindowSize, AttentionMaskMode mode = AttentionMaskMode.Causal)
        => slidingWindowSize <= 0 ? 0
         : mode == AttentionMaskMode.SymmetricWindow ? Math.Max(0, qPos - slidingWindowSize / 2)
         : Math.Max(0, qPos - slidingWindowSize + 1);

    /// <summary>
    /// Computes weighted sum: <c>output_h[i,:] = sum_j(weights[i,j] * V_kvH[j,:])</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void WeightedValues(ReadOnlySpan<float> weights, ReadOnlySpan<float> v,
                                         Span<float> output,
                                         int seqQ, int seqKv, int headDim,
                                         int headIdx, int kvHeadIdx,
                                         int qStride, int kvStride)
    {
        for (int i = 0; i < seqQ; i++)
        {
            var outSlice = output.Slice(i * qStride + headIdx * headDim, headDim);
            outSlice.Clear();

            for (int j = 0; j < seqKv; j++)
            {
                float w = weights[i * seqKv + j];
                // Exact 0f comparison is safe: softmax(exp(-∞ - max)) == 0f exactly in IEEE 754.
                // ApplyCausalMask writes float.NegativeInfinity, which exp() maps to exactly zero.
                if (w == 0f) continue;

                var vRow = v.Slice(j * kvStride + kvHeadIdx * headDim, headDim);
                TensorPrimitives.MultiplyAdd(vRow, w, outSlice, outSlice);
            }
        }
    }

    // ──────────────────── Tiled attention over cached KV rows (quantized, ring, paged) ────────────────────

    /// <summary>Element format of a cached K or V row, decoded one head slice at a time into F32 scratch.</summary>
    public enum KvRowFormat : byte
    {
        /// <summary>32-bit float.</summary>
        F32,
        /// <summary>16-bit float.</summary>
        F16,
        /// <summary>Q8_0 blocks.</summary>
        Q8_0,
        /// <summary>Q4_0 blocks.</summary>
        Q4_0,
        /// <summary>TurboQuant codes (packed words per head vector) with a separate norm array, decoded as <c>norm * centroid[code]</c> (#1892).</summary>
        TurboQuant,
    }

    /// <summary>
    /// Where the cached K (or V) rows of one segment live, and in what format. Logical row <c>r</c> is at
    /// <c>Base + physical(r) * RowBytes</c> where <c>physical</c> is the identity (contiguous), <c>r % RingCapacity</c>
    /// (ring window) or <c>Blocks[r / BlockSize] * BlockSize + r % BlockSize</c> (paged).
    /// </summary>
    private unsafe struct KvRows
    {
        public byte* Base;
        public int RowBytes;
        /// <summary>Bytes of one head's slice within a row.</summary>
        public int HeadBytes;
        public KvRowFormat Format;
        /// <summary>&gt; 0: ring buffer of this many rows.</summary>
        public int RingCapacity;
        /// <summary>Non-null: logical block → physical block table (paged).</summary>
        public int* Blocks;
        public int BlockSize;
        // TurboQuant only (Format == TurboQuant): the norm array parallel to the code rows, the norm format, the code width and the
        // centroid table. Contiguous rows only (no ring, no paging).
        public byte* Norms;
        public int NormRowBytes;
        public int NormBytes;
        public TqNormFormat NormFormat;
        public int Bits;
        public float* Centroids;

        /// <summary>
        /// Address of logical row <paramref name="row"/>; <paramref name="runLen"/> receives how many rows from it on
        /// (at most <paramref name="limit"/>) are physically consecutive — so a paged block is resolved once, not per row.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public readonly byte* Run(int row, int limit, out int runLen)
        {
            long physical;
            if (Blocks != null)
            {
                int block = row / BlockSize;
                int offset = row - block * BlockSize;
                runLen = Math.Min(BlockSize - offset, limit);
                physical = (long)Blocks[block] * BlockSize + offset;
            }
            else if (RingCapacity > 0)
            {
                int index = row % RingCapacity;
                runLen = Math.Min(RingCapacity - index, limit);
                physical = index;
            }
            else
            {
                runLen = limit;
                physical = row;
            }

            return Base + physical * RowBytes;
        }

        /// <summary>Builds a TurboQuant descriptor over a layer's code rows and norm array.</summary>
        public static KvRows CreateTurboQuant(void* codes, void* norms, in TurboQuantLayout layout, float* centroids)
            => new()
            {
                Base = (byte*)codes, RowBytes = layout.NumKvHeads * layout.CodeUintsPerVec * 4, Format = KvRowFormat.TurboQuant,
                HeadBytes = layout.CodeUintsPerVec * 4,
                Norms = (byte*)norms, NormBytes = layout.NormBytes, NormRowBytes = layout.NumKvHeads * layout.NormBytes,
                NormFormat = layout.Norm, Bits = layout.MseBits, Centroids = centroids,
            };

        /// <summary>Builds a descriptor; <see cref="HeadBytes"/> follows from the format.</summary>
        public static KvRows Create(void* basePtr, int rowBytes, KvRowFormat format, int headDim,
                                    int ringCapacity = 0, int* blocks = null, int blockSize = 0)
            => new()
            {
                Base = (byte*)basePtr, RowBytes = rowBytes, Format = format,
                HeadBytes = format switch
                {
                    KvRowFormat.F32 => headDim * sizeof(float),
                    KvRowFormat.F16 => headDim * 2,
                    KvRowFormat.Q8_0 => headDim / KvQuantize.BlockSize * KvQuantize.Q8_0BlockBytes,
                    _ => headDim / KvQuantize.BlockSize * KvQuantize.Q4_0BlockBytes,
                },
                RingCapacity = ringCapacity, Blocks = blocks, BlockSize = blockSize,
            };
    }

    /// <summary>
    /// Returns one head's slice of a cached row as F32: the row itself for F32, else decoded into <paramref name="scratch"/>
    /// (<paramref name="headDim"/> floats) by the same per-row helpers the quantized cache always used.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float* LoadHeadRow(byte* src, KvRowFormat format, int headDim, float* scratch)
    {
        switch (format)
        {
            case KvRowFormat.F32:
                return (float*)src;
            case KvRowFormat.F16:
                TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(src, headDim), new Span<float>(scratch, headDim));
                return scratch;
            case KvRowFormat.Q8_0:
                KvQuantize.Q8_0ToF32(src, scratch, headDim);
                return scratch;
            default:
                KvQuantize.Q4_0ToF32(src, scratch, headDim);
                return scratch;
        }
    }

    /// <summary>
    /// One head slice of a TurboQuant row, decoded into <paramref name="scratch"/> as <c>norm * centroid[code]</c>. This is the
    /// code-space vector (the rotation is applied once to the query and once to the output, never per row). Reads only the words
    /// of this head vector; nothing wider than one row is ever materialised (#1892).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float* LoadTurboQuantHeadRow(in KvRows rows, byte* src, int row, int kvHeadIdx, int headDim, float* scratch)
    {
        float* lut = stackalloc float[TqLutFloats];
        DecodeTurboQuantCodes(in rows, src, row, kvHeadIdx, headDim, scratch, lut);
        return scratch;
    }

    /// <summary>Floats of the pre-multiplied centroid table <see cref="DecodeTurboQuantVector"/> needs (<c>2^4</c>, the widest table it builds).</summary>
    private const int TqLutFloats = 16;

    /// <summary>Decodes one head vector of codes to <c>dst[i] = norm * centroid[code_i]</c>; <paramref name="lut"/> is caller-owned scratch of <see cref="TqLutFloats"/> floats.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void DecodeTurboQuantCodes(in KvRows rows, byte* src, int row, int kvHeadIdx, int headDim, float* dst, float* lut)
    {
        float norm = TurboQuantNormDecoder.Decode(rows.NormFormat, rows.Norms + (long)row * rows.NormRowBytes + kvHeadIdx * rows.NormBytes, rows.NormBytes);
        DecodeTurboQuantVector(norm, rows.Bits, rows.Centroids, (uint*)src, headDim, dst, lut);
    }

    /// <summary>
    /// Decodes <paramref name="headDim"/> codes of <paramref name="bits"/> bits (little-endian bit stream over <paramref name="words"/>) to
    /// <c>dst[i] = norm * centroids[code_i]</c>. Word-aligned widths (2, 4, 8) and 3 bits (32 codes per three words) are unrolled; for
    /// widths up to 4 the centroid table is pre-multiplied by the norm into <paramref name="lut"/> (<c>2^bits</c> products instead of
    /// <c>headDim</c>; the same single product per element, so the floats are identical to the generic loop). Any other width, or a
    /// <paramref name="headDim"/> that is not a multiple of the unroll, takes <see cref="DecodeTurboQuantVectorGeneric"/>.
    /// Internal so the tests can compare it bit for bit with the generic loop.
    /// </summary>
    [SkipLocalsInit]
    internal static unsafe void DecodeTurboQuantVector(float norm, int bits, float* centroids, uint* words, int headDim, float* dst, float* lut)
    {
        if (bits == 4 && (headDim & 7) == 0)
        {
            for (int k = 0; k < 16; k++) lut[k] = norm * centroids[k];
            for (int i = 0; i < headDim; i += 8)
            {
                uint w = *words++;
                dst[i] = lut[w & 15u]; dst[i + 1] = lut[(w >> 4) & 15u]; dst[i + 2] = lut[(w >> 8) & 15u]; dst[i + 3] = lut[(w >> 12) & 15u];
                dst[i + 4] = lut[(w >> 16) & 15u]; dst[i + 5] = lut[(w >> 20) & 15u]; dst[i + 6] = lut[(w >> 24) & 15u]; dst[i + 7] = lut[w >> 28];
            }
            return;
        }
        if (bits == 2 && (headDim & 15) == 0)
        {
            for (int k = 0; k < 4; k++) lut[k] = norm * centroids[k];
            for (int i = 0; i < headDim; i += 16)
            {
                uint w = *words++;
                for (int k = 0; k < 16; k++) dst[i + k] = lut[(w >> (2 * k)) & 3u];
            }
            return;
        }
        if (bits == 3 && (headDim & 31) == 0)
        {
            for (int k = 0; k < 8; k++) lut[k] = norm * centroids[k];
            for (int i = 0; i < headDim; i += 32)
            {
                uint w0 = words[0], w1 = words[1], w2 = words[2];
                words += 3;
                for (int k = 0; k < 10; k++) dst[i + k] = lut[(w0 >> (3 * k)) & 7u];
                dst[i + 10] = lut[(w0 >> 30) | ((w1 & 1u) << 2)];
                for (int k = 0; k < 10; k++) dst[i + 11 + k] = lut[(w1 >> (1 + 3 * k)) & 7u];
                dst[i + 21] = lut[(w1 >> 31) | ((w2 & 3u) << 1)];
                for (int k = 0; k < 10; k++) dst[i + 22 + k] = lut[(w2 >> (2 + 3 * k)) & 7u];
            }
            return;
        }
        if (bits == 8 && (headDim & 3) == 0)
        {
            for (int i = 0; i < headDim; i += 4)
            {
                uint w = *words++;
                dst[i] = norm * centroids[w & 255u]; dst[i + 1] = norm * centroids[(w >> 8) & 255u];
                dst[i + 2] = norm * centroids[(w >> 16) & 255u]; dst[i + 3] = norm * centroids[w >> 24];
            }
            return;
        }

        DecodeTurboQuantVectorGeneric(norm, bits, centroids, words, headDim, dst);
    }

    /// <summary>The width-agnostic bit-accumulator decode: the oracle for the unrolled arms of <see cref="DecodeTurboQuantVector"/>.</summary>
    internal static unsafe void DecodeTurboQuantVectorGeneric(float norm, int bits, float* centroids, uint* words, int headDim, float* dst)
    {
        uint mask = (1u << bits) - 1u;
        ulong acc = 0;
        int have = 0;
        for (int i = 0; i < headDim; i++)
        {
            if (have < bits) { acc |= (ulong)(*words++) << have; have += 32; }
            dst[i] = norm * centroids[(int)(acc & mask)];
            acc >>= bits;
            have -= bits;
        }
    }

    /// <summary>Test hook: decodes one head vector of an in-place cache's K or V rows through the production decode (norm format included).</summary>
    internal static unsafe void DecodeTurboQuantRowForTest(ITurboQuantKvCache cache, int layer, bool values, int row, int kvHead, float* dst)
    {
        var layout = cache.Layout;
        fixed (float* centroids = cache.Centroids)
        {
            var rows = values
                ? KvRows.CreateTurboQuant((void*)cache.GetQuantizedValuesPtr(layer), (void*)cache.GetValueNormsPtr(layer), layout, centroids)
                : KvRows.CreateTurboQuant((void*)cache.GetQuantizedKeysPtr(layer), (void*)cache.GetKeyNormsPtr(layer), layout, centroids);
            float* lut = stackalloc float[TqLutFloats];
            byte* src = rows.Base + (long)row * rows.RowBytes + (long)kvHead * rows.HeadBytes;
            DecodeTurboQuantCodes(in rows, src, row, kvHead, layout.HeadDim, dst, lut);
        }
    }

    /// <summary>
    /// Attention with quantized KV-cache. Dequantizes tiles on-the-fly during attention
    /// computation, then processes the full-precision window region directly.
    /// </summary>
    /// <exception cref="InvalidOperationException">The cache is an <see cref="ITurboQuantKvCache"/>: its codes live in rotated space, so
    /// the caller must go through <see cref="ExecuteTurboQuant"/>, which rotates the query and the output.</exception>
    [SkipLocalsInit]
    public static unsafe void Execute(float* q, IQuantizedKvCache kvCache, int layerIndex,
                                       float* output,
                                       int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                       int positionOffset, ComputeThreadPool? pool,
                                       int? slidingWindowSize = null, float softCap = 0f,
                                       float[]? sinks = null)
    {
        if (kvCache is ITurboQuantKvCache)
            throw new InvalidOperationException(
                "A TurboQuant cache stores rotated codes; call Attention.ExecuteTurboQuant so the query and output are rotated.");
        ExecuteQuantizedCore(q, kvCache, layerIndex, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                             positionOffset, pool, slidingWindowSize, softCap, sinks);
    }

    /// <summary>
    /// Attention over an in-place TurboQuant cache (#1892): rotates the query into K code space, runs the tiled quantized-cache
    /// kernel (each row decoded to <c>norm * centroid[code]</c> in a per-worker row scratch), then rotates the code-space output back
    /// with the V rotation. The pre-rotation is gated on K being TurboQuant and the post-rotation on V being TurboQuant, so the
    /// call stays pair-shaped even though only both-side TurboQuant exists today.
    /// </summary>
    /// <param name="q">Queries <c>[seqQ, numHeads * headDim]</c>, already scaled for a non-default score scale; rotated IN PLACE.</param>
    /// <param name="kvCache">The in-place cache already holding positions <c>[0, seqKv)</c>.</param>
    /// <param name="layerIndex">Layer to read.</param>
    /// <param name="output">Output <c>[seqQ, numHeads * headDim]</c>, in original space.</param>
    /// <param name="seqQ">Query rows.</param>
    /// <param name="seqKv">Cached positions.</param>
    /// <param name="numHeads">Query heads.</param>
    /// <param name="numKvHeads">KV heads (must equal the cache layout).</param>
    /// <param name="headDim">Head dimension (must equal the cache layout).</param>
    /// <param name="positionOffset">Position of the first query row.</param>
    /// <param name="pool">Optional worker pool.</param>
    /// <param name="slidingWindowSize">Optional sliding-window attention mask (not a cache window).</param>
    /// <param name="softCap">Attention-logit soft-cap; 0 = disabled.</param>
    /// <param name="sinks">Optional per-head sink logits.</param>
    [SkipLocalsInit]
    public static unsafe void ExecuteTurboQuant(float* q, ITurboQuantKvCache kvCache, int layerIndex, float* output,
                                                int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                                int positionOffset, ComputeThreadPool? pool,
                                                int? slidingWindowSize = null, float softCap = 0f, float[]? sinks = null)
    {
        var layout = kvCache.Layout;
        if (layout.HeadDim != headDim || layout.NumKvHeads != numKvHeads)
            throw new ArgumentException(
                $"Cache layout ({layout.NumKvHeads} kv heads x {layout.HeadDim}) does not match the call ({numKvHeads} x {headDim}).");
        var pair = KvFormatPair.Both(KvSideFormat.Tq);
        if (pair.RotatesQuery)
            TurboQuantRotation.RotateQueryInPlace(q, seqQ, numHeads, headDim, kvCache.SignsK);
        ExecuteQuantizedCore(q, kvCache, layerIndex, output, seqQ, seqKv, numHeads, numKvHeads, headDim,
                             positionOffset, pool, slidingWindowSize, softCap, sinks);
        if (pair.RotatesOutput)
            TurboQuantRotation.RotateOutputInPlace(output, seqQ, numHeads, headDim, kvCache.SignsV);
    }

    [SkipLocalsInit]
    private static unsafe void ExecuteQuantizedCore(float* q, IQuantizedKvCache kvCache, int layerIndex,
                                       float* output,
                                       int seqQ, int seqKv, int numHeads, int numKvHeads, int headDim,
                                       int positionOffset, ComputeThreadPool? pool,
                                       int? slidingWindowSize, float softCap, float[]? sinks)
    {
        ValidateHeads(numHeads, numKvHeads, headDim);
        RejectStraddlingQuantizedHead(kvCache, headDim);

        int kvStride = numKvHeads * headDim;

        int quantLen = kvCache.QuantizedLength;
        int windowLen = kvCache.WindowLength;
        // Compact sliding-window layer (#1169): row 0 holds position rowBase. Masks are relative, so shift both.
        int rowBase = (kvCache as IWindowedKvCache)?.RowBaseOf(layerIndex) ?? 0;
        quantLen -= rowBase;   // always: it bounds the rows read, so the mutant below stays inside the ring
        positionOffset -= TestIgnoreRowBase ? 0 : rowBase;   // TestIgnoreRowBase: test-only mutant (#2428), the query position is not shifted into row space

        // Per-layer quantized row bytes: equals the scalar property for every uniform
        // model; for Gemma-4 the sliding/global layers carry distinct widths. The
        // kvStride local above is already per-layer (derived from the per-call
        // numKvHeads/headDim the caller passes for this layer).
        var tqCache = kvCache as ITurboQuantKvCache;
        if (tqCache is not null && rowBase != 0)
            throw new ArgumentException("An in-place TurboQuant cache has no compact sliding-window rows.", nameof(kvCache));
        // The window segment (K1/V1) is built over a null pointer for TurboQuant; that is only sound while it is never read.
        if (tqCache is not null && (windowLen != 0 || kvCache.WindowCapacity != 0))
            throw new ArgumentException("An in-place TurboQuant cache has no original-space window (WindowLength and WindowCapacity must be 0).", nameof(kvCache));
        // The centroid table is pinned for the whole call (workers read it through a raw pointer).
        fixed (float* centroids = tqCache is null ? default : tqCache.Centroids)
        {
        var ctx = new TiledKvCtx
        {
            K0 = tqCache is not null
                ? KvRows.CreateTurboQuant((void*)kvCache.GetQuantizedKeysPtr(layerIndex), (void*)tqCache.GetKeyNormsPtr(layerIndex), tqCache.Layout, centroids)
                : KvRows.Create((void*)kvCache.GetQuantizedKeysPtr(layerIndex), kvCache.KeyQuantizedRowBytesOf(layerIndex),
                               QuantizedRowFormat(kvCache.KeyDType), headDim),
            V0 = tqCache is not null
                ? KvRows.CreateTurboQuant((void*)kvCache.GetQuantizedValuesPtr(layerIndex), (void*)tqCache.GetValueNormsPtr(layerIndex), tqCache.Layout, centroids)
                : KvRows.Create((void*)kvCache.GetQuantizedValuesPtr(layerIndex), kvCache.ValueQuantizedRowBytesOf(layerIndex),
                               QuantizedRowFormat(kvCache.ValueDType), headDim),
            // The full-precision recent window is an F32 ring indexed by logical position.
            K1 = KvRows.Create((void*)kvCache.GetWindowKeysPtr(layerIndex), kvStride * sizeof(float), KvRowFormat.F32, headDim,
                               ringCapacity: kvCache.WindowCapacity),
            V1 = KvRows.Create((void*)kvCache.GetWindowValuesPtr(layerIndex), kvStride * sizeof(float), KvRowFormat.F32, headDim,
                               ringCapacity: kvCache.WindowCapacity),
            Split = quantLen,
            SeqKv = quantLen + windowLen,
            Scale = 1.0f / MathF.Sqrt(headDim),
        };
        RunTiled(ref ctx, q, output, seqQ, numHeads, numKvHeads, headDim, positionOffset, pool,
                 slidingWindowSize, softCap, sinks);
        }
    }

    /// <summary>
    /// Attention that reads a paged KV cache's physical blocks in place (#1268): no gather of the history into a
    /// contiguous copy. Rows may be F16, Q8_0 or F32; each head slice is decoded into a per-worker row scratch.
    /// Same tiled online-softmax arithmetic, worker split and tile boundaries as the quantized-cache path.
    /// </summary>
    /// <param name="q">Queries <c>[seqQ, numHeads * headDim]</c>.</param>
    /// <param name="kvCache">Paged cache already holding positions <c>[0, positionOffset + seqQ)</c>.</param>
    /// <param name="layerIndex">Layer whose blocks to read.</param>
    /// <param name="output">Output <c>[seqQ, numHeads * headDim]</c>.</param>
    /// <param name="seqQ">Query rows.</param>
    /// <param name="numHeads">Query heads.</param>
    /// <param name="numKvHeads">KV heads; <c>numKvHeads * headDim</c> must equal the cache stride.</param>
    /// <param name="headDim">Head dimension.</param>
    /// <param name="positionOffset">Position of the first query row.</param>
    /// <param name="scale">Score scale (1/sqrt(headDim), or Gemma <c>query_pre_attn_scalar</c> / Granite multiplier).</param>
    /// <param name="pool">Optional worker pool (heads partitioned as in the contiguous path).</param>
    /// <param name="slidingWindowSize">Optional sliding window.</param>
    /// <param name="softCap">Attention-logit soft-cap; 0 = disabled.</param>
    /// <param name="sinks">Optional per-head sink logits [numHeads].</param>
    /// <exception cref="ArgumentException">Geometry mismatch, unsupported row type or an incomplete block table.</exception>
    [SkipLocalsInit]
    public static unsafe void Execute(float* q, IPagedKvCache kvCache, int layerIndex, float* output,
                                      int seqQ, int numHeads, int numKvHeads, int headDim, int positionOffset,
                                      float scale, ComputeThreadPool? pool,
                                      int? slidingWindowSize = null, float softCap = 0f, float[]? sinks = null)
    {
        ValidateHeads(numHeads, numKvHeads, headDim);
        int kvStride = numKvHeads * headDim;
        if (kvCache.KvStride != kvStride)
            throw new ArgumentException($"numKvHeads * headDim ({kvStride}) must equal the paged cache stride ({kvCache.KvStride}).");
        int seqKv = kvCache.CurrentLength;
        if (seqQ <= 0 || positionOffset < 0 || (long)positionOffset + seqQ > seqKv)
            throw new ArgumentException("Query positions must already be present in the cache.");

        var keys = kvCache.GetKeyBlocksRef(layerIndex);
        var values = kvCache.GetValueBlocksRef(layerIndex);
        if (keys.DeviceId != -1 || values.DeviceId != -1 || keys.DType != values.DType)
            throw new ArgumentException("Paged attention needs host K/V blocks of one element type.");
        KvRowFormat format = keys.DType == DType.Float16 ? KvRowFormat.F16
            : keys.DType == DType.Q8_0 ? KvRowFormat.Q8_0
            : keys.DType == DType.Float32 ? KvRowFormat.F32
            : throw new ArgumentException($"Unsupported paged KV row type {keys.DType}.");
        if (format == KvRowFormat.Q8_0 && headDim % KvQuantize.BlockSize != 0)
            throw new ArgumentException($"Q8_0 paged KV needs headDim % {KvQuantize.BlockSize} == 0.");

        int blockSize = kvCache.BlockSize;
        ReadOnlySpan<int> blocks = kvCache.BlockIds;
        int usedBlocks = (seqKv + blockSize - 1) / blockSize;
        if (blockSize <= 0 || blocks.Length < usedBlocks)
            throw new ArgumentException("Paged block table does not cover the cached length.", nameof(kvCache));
        uint physicalBlocks = (uint)(keys.Dim0 / blockSize);
        for (int i = 0; i < usedBlocks; i++)
        {
            if ((uint)blocks[i] >= physicalBlocks)
                throw new ArgumentException($"Block id {blocks[i]} lies outside the pool.", nameof(kvCache));
        }

        int rowBytes = (int)keys.DType.ComputeByteCount(kvStride);
        fixed (int* table = blocks)
        {
            var ctx = new TiledKvCtx
            {
                K0 = KvRows.Create((void*)keys.DataPointer, rowBytes, format, headDim, blocks: table, blockSize: blockSize),
                V0 = KvRows.Create((void*)values.DataPointer, rowBytes, format, headDim, blocks: table, blockSize: blockSize),
                Split = seqKv,
                SeqKv = seqKv,
                Scale = scale,
                OneShot = true,
            };
            RunTiled(ref ctx, q, output, seqQ, numHeads, numKvHeads, headDim, positionOffset, pool,
                     slidingWindowSize, softCap, sinks);
        }
    }

    /// <summary>
    /// Attention over one contiguous run of cached K / V rows in <paramref name="format"/> (F16, Q8_0 or Q4_0; F32 too), read in place
    /// with the same tiled online-softmax arithmetic as the paged and quantized-cache paths. Used by the MTP head's own tiny cache
    /// (issue #1141): rows <c>[0, seqKv)</c> start at <paramref name="keys"/> / <paramref name="values"/>, <paramref name="rowBytes"/> apart.
    /// </summary>
    [SkipLocalsInit]
    public static unsafe void ExecuteContiguousRows(float* q, byte* keys, byte* values, KvRowFormat format, int rowBytes,
                                                    float* output, int seqQ, int seqKv, int numHeads, int numKvHeads,
                                                    int headDim, int positionOffset, ComputeThreadPool? pool,
                                                    int? slidingWindowSize = null)
    {
        ValidateHeads(numHeads, numKvHeads, headDim);
        if (seqQ <= 0 || seqKv <= 0 || positionOffset < 0 || (long)positionOffset + seqQ > seqKv)
            throw new ArgumentException("Query positions must lie inside the cached rows.");
        if (format is KvRowFormat.Q8_0 or KvRowFormat.Q4_0 && headDim % KvQuantize.BlockSize != 0)
            throw new ArgumentException($"Quantized KV rows need headDim % {KvQuantize.BlockSize} == 0.");
        var ctx = new TiledKvCtx
        {
            K0 = KvRows.Create(keys, rowBytes, format, headDim),
            V0 = KvRows.Create(values, rowBytes, format, headDim),
            Split = seqKv,
            SeqKv = seqKv,
            Scale = 1.0f / MathF.Sqrt(headDim),
            OneShot = true,
        };
        RunTiled(ref ctx, q, output, seqQ, numHeads, numKvHeads, headDim, positionOffset, pool,
                 slidingWindowSize, 0f, null);
    }

    private static void ValidateHeads(int numHeads, int numKvHeads, int headDim)
    {
        if (headDim <= 0)
            throw new ArgumentException($"headDim must be positive, got {headDim}", nameof(headDim));
        if (numKvHeads <= 0 || numHeads % numKvHeads != 0)
            throw new ArgumentException(
                $"numHeads ({numHeads}) must be divisible by numKvHeads ({numKvHeads})", nameof(numKvHeads));
    }

    private static KvRowFormat QuantizedRowFormat(KvCacheDType dtype) => dtype switch
    {
        KvCacheDType.Q8_0 => KvRowFormat.Q8_0,
        KvCacheDType.Q4_0 => KvRowFormat.Q4_0,
        _ => throw new ArgumentOutOfRangeException(nameof(dtype), dtype, "Quantized KV region must be Q8_0 or Q4_0."),
    };

    /// <summary>Fills the shared fields of <paramref name="ctx"/> and runs every head, on <paramref name="pool"/> when given.</summary>
    private static unsafe void RunTiled(ref TiledKvCtx ctx, float* q, float* output, int seqQ,
                                        int numHeads, int numKvHeads, int headDim, int positionOffset,
                                        ComputeThreadPool? pool, int? slidingWindowSize, float softCap, float[]? sinks)
    {
        if (sinks is not null && sinks.Length < numHeads)
            throw new ArgumentException($"sinks must have at least numHeads ({numHeads}) entries.", nameof(sinks));

        ctx.Q = q;
        ctx.Output = output;
        ctx.SeqQ = seqQ;
        ctx.NumHeads = numHeads;
        ctx.GroupSize = numHeads / numKvHeads;
        ctx.HeadDim = headDim;
        ctx.QStride = numHeads * headDim;
        ctx.PositionOffset = positionOffset;
        ctx.TileSize = ComputeTileSize(headDim);
        ctx.SlidingWindowSize = slidingWindowSize ?? 0;
        ctx.SoftCap = softCap;

        fixed (float* sinksPtr = sinks)
        fixed (TiledKvCtx* ctxPtr = &ctx)
        {
            ctx.Sinks = sinksPtr;
            if (pool is null || numHeads < 2)
                TiledKvWorker((nint)ctxPtr, 0, 1);
            else
                pool.Dispatch((nint)ctxPtr, &TiledKvWorker);
        }
    }

    /// <summary>
    /// One attention call over cached rows split into two segments: <c>[0, Split)</c> read through
    /// <see cref="K0"/>/<see cref="V0"/> and <c>[Split, SeqKv)</c> through <see cref="K1"/>/<see cref="V1"/>
    /// (quantized history + F32 recent ring, or a single paged segment with <c>Split == SeqKv</c>).
    /// </summary>
    private unsafe struct TiledKvCtx
    {
        public float* Q;
        public float* Output;
        public KvRows K0;
        public KvRows V0;
        public KvRows K1;
        public KvRows V1;
        public int Split;
        public int SeqKv;
        public int SeqQ;
        public int NumHeads;
        public int GroupSize;
        public int HeadDim;
        public int QStride;
        public int PositionOffset;
        public int TileSize;
        public int SlidingWindowSize;
        public float Scale;
        /// <summary>Gemma-2/3 attention-logit soft-cap; 0 = disabled.</summary>
        public float SoftCap;
        /// <summary>Optional per-head sink logits [NumHeads] (gpt-oss). Null = no sinks.</summary>
        public float* Sinks;
        /// <summary>
        /// Rows with at most <see cref="OneShotMaxKeys"/> visible keys take the single-shot softmax, exactly as the contiguous
        /// path does, so F32 paged rows reproduce it bit for bit (#530). The quantized-cache path keeps tiling every row.
        /// </summary>
        public bool OneShot;
    }

    /// <summary>
    /// Test hook (#1892): when a test installs a box here, the tiled kernel stores the floats of per-worker row scratch it requested
    /// (must equal <c>headDim</c> and never scale with the cached length). Null in production, so the hook costs one static read and a
    /// null check per worker invocation and never writes shared state (the zero-overhead-hook rule).
    /// </summary>
    internal static System.Runtime.CompilerServices.StrongBox<int>? RowScratchObserver;

    /// <summary>Query heads sharing one KV head that are processed together, so each cached row is decoded once for all of them.</summary>
    private const int MaxGroupHeads = 4;

    [SkipLocalsInit]
    private static unsafe void TiledKvWorker(nint ctxPtr, int threadIdx, int threadCount)
    {
        ref var ctx = ref Unsafe.AsRef<TiledKvCtx>((void*)ctxPtr);

        // Contiguous head ranges, as in the contiguous path: heads sharing a KV head stay on one worker.
        ComputeThreadPool.PartitionRange(ctx.NumHeads, threadIdx, threadCount, out int startHead, out int endHead);
        if (startHead >= ctx.NumHeads) return;

        int scoreStride = ctx.OneShot ? OneShotMaxKeys : MaxTileSize;
        float* scores = stackalloc float[MaxGroupHeads * scoreStride];
        // Multi-row TurboQuant prefill decodes each K/V tile once for a block of query rows (see ExecuteHeadGroupTqBlocked).
        bool blockedTq = ctx.K0.Format == KvRowFormat.TurboQuant && ctx.V0.Format == KvRowFormat.TurboQuant
                         && !ctx.OneShot && ctx.Split >= ctx.SeqKv && ctx.SeqQ >= TqBlockedMinRows && !TurboQuantPerRowOnly;
        // The per-row path decodes one head vector at a time into this scratch (the only buffer a quantized / TurboQuant row is decoded
        // into); the blocked path decodes into its tile ring instead and needs none.
        int rowScratchFloats = blockedTq ? 0 : ctx.HeadDim;
        float* rowScratch = stackalloc float[rowScratchFloats];
        if (RowScratchObserver is { } rowScratchObserver) rowScratchObserver.Value = rowScratchFloats;
        float* tqState = stackalloc float[blockedTq ? TqStateFloats : 1];
        if (blockedTq)
        {

            KvTileBuffers tiles = t_kvTiles ??= new KvTileBuffers();
            tiles.Ensure(TqRingRows(in ctx) * ctx.HeadDim);
            if (TqTileBufferObserver is { } tileObserver) tileObserver.Value = 2L * TqRingRows(in ctx) * ctx.HeadDim * sizeof(float);
        }

        for (int h = startHead; h < endHead;)
        {
            // Run of consecutive heads on the same KV head (capped), never crossing the worker's range.
            int groupEnd = Math.Min(endHead, (h / ctx.GroupSize + 1) * ctx.GroupSize);
            int count = Math.Min(MaxGroupHeads, groupEnd - h);
            if (blockedTq)
                ExecuteHeadGroupTqBlocked(ref ctx, h, count, scores, scoreStride, tqState);
            else
                ExecuteHeadGroup(ref ctx, h, count, scores, scoreStride, rowScratch);
            h += count;
        }
    }

    /// <summary>
    /// Processes <paramref name="count"/> consecutive query heads that share one KV head. Per query row: softmax over the
    /// visible keys of segment 0 then segment 1 — single-shot for short rows when <see cref="TiledKvCtx.OneShot"/>, else
    /// online, tile by tile from the row's own visible start (tile boundaries depend on the query position only, #530).
    /// Each head's arithmetic is exactly the single-head sequence; only the K/V row decode is shared.
    /// </summary>
    [SkipLocalsInit]
    private static unsafe void ExecuteHeadGroup(ref TiledKvCtx ctx, int firstHead, int count, float* scores, int scoreStride,
                                                float* rowScratch)
    {
        int headDim = ctx.HeadDim;
        int kvHeadIdx = firstHead / ctx.GroupSize;
        int window = ctx.SlidingWindowSize;
        float* maxSoFar = stackalloc float[MaxGroupHeads];
        float* sumExp = stackalloc float[MaxGroupHeads];

        for (int i = 0; i < ctx.SeqQ; i++)
        {
            float* q = ctx.Q + (long)i * ctx.QStride + (long)firstHead * headDim;
            float* outRows = ctx.Output + (long)i * ctx.QStride + (long)firstHead * headDim;
            new Span<float>(outRows, count * headDim).Clear();

            int visibleEnd = Math.Min(ctx.SeqKv, ctx.PositionOffset + i + 1);
            int visibleStart = window > 0 ? Math.Max(0, ctx.PositionOffset + i - window + 1) : 0;
            if (visibleStart >= visibleEnd) continue;

            int split = Math.Clamp(ctx.Split, visibleStart, visibleEnd);
            if (ctx.OneShot && visibleEnd - visibleStart <= OneShotMaxKeys)
            {
                // Mirrors OneShotRow per head: score every visible key, soft-cap, softmax, then accumulate.
                int n = visibleEnd - visibleStart;
                int mid = split - visibleStart;
                ScoreRows(in ctx.K0, visibleStart, split, kvHeadIdx, q, count, scores, scoreStride, rowScratch, ctx.Scale, headDim);
                ScoreRows(in ctx.K1, split, visibleEnd, kvHeadIdx, q, count, scores + mid, scoreStride, rowScratch, ctx.Scale, headDim);
                for (int g = 0; g < count; g++)
                {
                    var row = new Span<float>(scores + g * scoreStride, n);
                    if (ctx.SoftCap > 0f)
                        ApplySoftCap(row, ctx.SoftCap);
                    float sink = ctx.Sinks is null ? float.NegativeInfinity : ctx.Sinks[firstHead + g];
                    if (!float.IsNegativeInfinity(sink))
                        SoftmaxRowWithSink(row, sink);
                    else
                        Softmax.ExecuteFast(row, row);
                }

                AccumulateRows(in ctx.V0, visibleStart, split, kvHeadIdx, scores, scoreStride, count, outRows, rowScratch, headDim);
                AccumulateRows(in ctx.V1, split, visibleEnd, kvHeadIdx, scores + mid, scoreStride, count, outRows, rowScratch, headDim);
                continue;
            }

            // Attention sink (gpt-oss): seed the online softmax as if a virtual key
            // with logit sinkLogit (and zero value vector) had already been processed.
            for (int g = 0; g < count; g++)
            {
                float sink = ctx.Sinks is null ? float.NegativeInfinity : ctx.Sinks[firstHead + g];
                bool hasSink = !float.IsNegativeInfinity(sink);
                maxSoFar[g] = hasSink ? sink : float.NegativeInfinity;
                sumExp[g] = hasSink ? 1f : 0f;
            }

            AttendSegment(in ctx.K0, in ctx.V0, visibleStart, split, kvHeadIdx, q, outRows, count,
                          scores, scoreStride, rowScratch, ref ctx, maxSoFar, sumExp);
            AttendSegment(in ctx.K1, in ctx.V1, split, visibleEnd, kvHeadIdx, q, outRows, count,
                          scores, scoreStride, rowScratch, ref ctx, maxSoFar, sumExp);

            for (int g = 0; g < count; g++)
            {
                if (sumExp[g] > 0f)
                {
                    var outRow = new Span<float>(outRows + g * headDim, headDim);
                    TensorPrimitives.Multiply(outRow, 1f / sumExp[g], outRow);
                }
            }
        }
    }

    /// <summary>Online-softmax accumulation of keys <c>[start, end)</c> of one segment, for each head of the group.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void AttendSegment(in KvRows k, in KvRows v, int start, int end, int kvHeadIdx,
                                             float* q, float* outRows, int count, float* scores, int scoreStride,
                                             float* rowScratch, ref TiledKvCtx ctx, float* maxSoFar, float* sumExp)
    {
        int headDim = ctx.HeadDim;
        int tileSize = ctx.TileSize;
        float softCap = ctx.SoftCap;

        for (int tileBase = start; tileBase < end; tileBase += tileSize)
        {
            int tileLen = Math.Min(tileSize, end - tileBase);

            ScoreRows(in k, tileBase, tileBase + tileLen, kvHeadIdx, q, count, scores, scoreStride, rowScratch, ctx.Scale, headDim);

            for (int g = 0; g < count; g++)
            {
                var tile = new Span<float>(scores + g * scoreStride, tileLen);
                var outRow = new Span<float>(outRows + g * headDim, headDim);

                // Gemma 2/3 soft-cap on raw scores, before the running max (same placement as TiledRow).
                if (softCap > 0f)
                    ApplySoftCap(tile, softCap);

                // Online softmax update
                float tileMax = TensorPrimitives.Max(tile);
                float newMax = MathF.Max(maxSoFar[g], tileMax);
                float correction = FastMath.FastExp(maxSoFar[g] - newMax);

                if (correction < 1f)
                {
                    sumExp[g] *= correction;
                    TensorPrimitives.Multiply(outRow, correction, outRow);
                }

                sumExp[g] += FastMath.ExpSumAndStore(tile, tile, -newMax);
                maxSoFar[g] = newMax;
            }

            AccumulateRows(in v, tileBase, tileBase + tileLen, kvHeadIdx, scores, scoreStride, count, outRows, rowScratch, headDim);
        }
    }

    /// <summary>
    /// <c>scores[g * scoreStride + j] = dot(q_g, K[start + j]) * scale</c> for keys <c>[start, end)</c> and each of the
    /// <paramref name="count"/> heads; each K row is decoded once and paged blocks are resolved once per run.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void ScoreRows(in KvRows k, int start, int end, int kvHeadIdx, float* q, int count,
                                         float* scores, int scoreStride, float* rowScratch, float scale, int headDim)
    {
        long headOffset = (long)kvHeadIdx * k.HeadBytes;
        int rowBytes = k.RowBytes;
        KvRowFormat format = k.Format;
        for (int j = 0, n = end - start; j < n;)
        {
            byte* row = k.Run(start + j, n - j, out int run) + headOffset;
            for (int r = 0; r < run; r++, j++, row += rowBytes)
            {
                float* kPtr = format == KvRowFormat.TurboQuant
                    ? LoadTurboQuantHeadRow(in k, row, start + j, kvHeadIdx, headDim, rowScratch)
                    : LoadHeadRow(row, format, headDim, rowScratch);
                var kRow = new ReadOnlySpan<float>(kPtr, headDim);
                for (int g = 0; g < count; g++)
                    scores[g * scoreStride + j] = TensorPrimitives.Dot(new ReadOnlySpan<float>(q + g * headDim, headDim), kRow) * scale;
            }
        }
    }

    /// <summary>
    /// <c>out_g += weights[g * weightStride + j] * V[start + j]</c> for values <c>[start, end)</c> and each head, skipping
    /// zero weights; a V row is decoded once, and only when some head weights it.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void AccumulateRows(in KvRows v, int start, int end, int kvHeadIdx, float* weights, int weightStride,
                                              int count, float* outRows, float* rowScratch, int headDim)
    {
        long headOffset = (long)kvHeadIdx * v.HeadBytes;
        int rowBytes = v.RowBytes;
        KvRowFormat format = v.Format;
        for (int j = 0, n = end - start; j < n;)
        {
            byte* row = v.Run(start + j, n - j, out int run) + headOffset;
            for (int r = 0; r < run; r++, j++, row += rowBytes)
            {
                float* vRow = null;
                for (int g = 0; g < count; g++)
                {
                    float w = weights[g * weightStride + j];
                    if (w == 0f) continue;
                    vRow = vRow != null ? vRow
                        : format == KvRowFormat.TurboQuant ? LoadTurboQuantHeadRow(in v, row, start + j, kvHeadIdx, headDim, rowScratch)
                        : LoadHeadRow(row, format, headDim, rowScratch);
                    var outRow = new Span<float>(outRows + g * headDim, headDim);
                    TensorPrimitives.MultiplyAdd(new ReadOnlySpan<float>(vRow, headDim), w, outRow, outRow);
                }
            }
        }
    }

    // ──────────────────── Blocked multi-row TurboQuant prefill (#1892) ────────────────────

    /// <summary>Query rows processed together against one decoded K/V tile.</summary>
    private const int TqBlockRows = 128;

    /// <summary>Fewer query rows than this keep the per-row path: a single query row (decode) has nothing to share a decoded tile with, so it already decodes each row once.</summary>
    private const int TqBlockedMinRows = 2;

    // Per-worker stack state of the blocked kernel: cursor[R] and rowEnd[R] (ints), maxSoFar[R * MaxGroupHeads] and sumExp[R * MaxGroupHeads].
    private const int TqStateFloats = 2 * TqBlockRows + 2 * TqBlockRows * MaxGroupHeads;

    /// <summary>Test hook: forces the per-row TurboQuant path (the oracle for the blocked kernel). Never set in production.</summary>
    internal static bool TurboQuantPerRowOnly;

    /// <summary>Test hook: receives the bytes of the per-worker K+V tile buffers (bounded: never scales with the cached length).</summary>
    internal static System.Runtime.CompilerServices.StrongBox<long>? TqTileBufferObserver;

    /// <summary>
    /// Rows of the per-worker decoded K (and V) ring: one tile without a sliding window (every row's tiles share one grid), two tiles
    /// with one (rows start their tile grids at their own window start, so a tile can straddle two grid chunks).
    /// </summary>
    private static int TqRingRows(in TiledKvCtx ctx) => ctx.SlidingWindowSize > 0 ? 2 * ctx.TileSize : ctx.TileSize;

    /// <summary>
    /// Per-thread dense K/V tile buffers (native, 64-byte aligned, grown on demand): the decoded tile ring of the blocked TurboQuant
    /// prefill, the packed F32 tile of <see cref="BlockedCausalItem"/> and the split-KV per-tile scores and accumulators (#1927). A
    /// worker runs one kernel at a time, so they share one holder. (The split-KV partials, which DO grow with context, live in
    /// <see cref="SplitKvPartialBuffers"/>.) Deliberate, bounded exception to the "wrap all
    /// unmanaged memory in a deterministically disposed owner" rule (#1892): the ring is one worker thread's scratch, at most
    /// <c>4 * TileSize * headDim * 4</c> bytes (512 KiB at hd 128, with a sliding window), never scales with the cached length, and is
    /// reused across layers and calls so the hot path allocates nothing. It is freed by this holder's finalizer when the thread exits;
    /// <see cref="TrimTurboQuantTileBuffers(ComputeThreadPool?)"/> frees it deterministically (the model calls it on dispose).
    /// </summary>
    private sealed unsafe class KvTileBuffers
    {
        public float* K;
        public float* V;
        public int Floats;

        public void Ensure(int floats)
        {
            if (Floats >= floats) return;
            Free();
            K = (float*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)floats * sizeof(float), 64);
            V = (float*)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)floats * sizeof(float), 64);
            Floats = floats;
        }

        public void Free()
        {
            if (K != null) System.Runtime.InteropServices.NativeMemory.AlignedFree(K);
            if (V != null) System.Runtime.InteropServices.NativeMemory.AlignedFree(V);
            K = V = null;
            Floats = 0;
        }

        ~KvTileBuffers() => Free();
    }

    [ThreadStatic] private static KvTileBuffers? t_kvTiles;

    /// <summary>
    /// Frees the TurboQuant decode-tile buffers of the calling thread and, when <paramref name="pool"/> is given, of the workers its
    /// dispatch reaches (the active ones: in decode spin mode a prefill-only worker keeps its ring, at most 512 KiB, until that thread
    /// exits and the holder's finalizer runs). Idempotent; buffers are re-grown on the next blocked call. Call it from the owner of a pool when the
    /// model is disposed, before the pool is.
    /// </summary>
    public static void TrimTurboQuantTileBuffers(ComputeThreadPool? pool) => CpuKernelScratch.Trim(pool);

    /// <summary>Frees the calling thread's attention scratch: the dense K/V tile holder and the split-KV partials (idempotent).</summary>
    internal static void FreeThreadScratch() { t_kvTiles?.Free(); t_splitKvParts?.Free(); }

    /// <summary>
    /// Flash-style multi-row path for an in-place TurboQuant cache: key tiles outer, query rows inner. Each K/V tile is decoded ONCE
    /// into the per-worker ring and reused by up to <see cref="TqBlockRows"/> query rows and every head of the GQA group, instead of
    /// once per query row. Per (row, head) the arithmetic is exactly the per-row path's: every row walks its own tile grid
    /// (<c>visibleStart + k * TileSize</c>, truncated at its causal end, #530: tile boundaries depend on the query position only), a
    /// tile is processed as soon as every key of it is resident, and the dots, soft-cap, online softmax and zero-weight skipping are the
    /// same calls in the same order, so the output is bit-identical to <see cref="ExecuteHeadGroup"/>.
    /// </summary>
    [SkipLocalsInit]
    private static unsafe void ExecuteHeadGroupTqBlocked(ref TiledKvCtx ctx, int firstHead, int count, float* scores, int scoreStride, float* state)
    {
        int headDim = ctx.HeadDim;
        int tileSize = ctx.TileSize;
        int ringRows = TqRingRows(in ctx);
        int kvHeadIdx = firstHead / ctx.GroupSize;
        int window = ctx.SlidingWindowSize;
        float softCap = ctx.SoftCap;
        KvTileBuffers tiles = t_kvTiles!;
        float* kRing = tiles.K;
        float* vRing = tiles.V;

        float* lut = stackalloc float[TqLutFloats];
        int* cursor = (int*)state;
        int* rowEnd = cursor + TqBlockRows;
        float* maxSoFar = state + 2 * TqBlockRows;
        float* sumExp = maxSoFar + TqBlockRows * MaxGroupHeads;

        for (int i0 = 0; i0 < ctx.SeqQ; i0 += TqBlockRows)
        {
            int n = Math.Min(TqBlockRows, ctx.SeqQ - i0);
            int gridStart = int.MaxValue, maxEnd = 0;
            for (int r = 0; r < n; r++)
            {
                int i = i0 + r;
                float* outRows0 = ctx.Output + (long)i * ctx.QStride + (long)firstHead * headDim;
                new Span<float>(outRows0, count * headDim).Clear();
                int ve = Math.Min(ctx.SeqKv, ctx.PositionOffset + i + 1);
                int vs = window > 0 ? Math.Max(0, ctx.PositionOffset + i - window + 1) : 0;
                if (vs >= ve) { cursor[r] = 0; rowEnd[r] = 0; continue; }
                cursor[r] = vs;
                rowEnd[r] = ve;
                gridStart = Math.Min(gridStart, vs);
                maxEnd = Math.Max(maxEnd, ve);
                for (int g = 0; g < count; g++)
                {
                    float sink = ctx.Sinks is null ? float.NegativeInfinity : ctx.Sinks[firstHead + g];
                    bool hasSink = !float.IsNegativeInfinity(sink);
                    maxSoFar[r * MaxGroupHeads + g] = hasSink ? sink : float.NegativeInfinity;
                    sumExp[r * MaxGroupHeads + g] = hasSink ? 1f : 0f;
                }
            }
            if (maxEnd == 0) continue;

            for (int chunkLo = gridStart; chunkLo < maxEnd; chunkLo += tileSize)
            {
                int chunkHi = Math.Min(chunkLo + tileSize, maxEnd);
                int slot = (chunkLo - gridStart) % ringRows;
                for (int row = chunkLo; row < chunkHi; row++, slot = slot + 1 == ringRows ? 0 : slot + 1)
                {
                    byte* kSrc = ctx.K0.Base + (long)row * ctx.K0.RowBytes + (long)kvHeadIdx * ctx.K0.HeadBytes;
                    byte* vSrc = ctx.V0.Base + (long)row * ctx.V0.RowBytes + (long)kvHeadIdx * ctx.V0.HeadBytes;
                    DecodeTurboQuantCodes(in ctx.K0, kSrc, row, kvHeadIdx, headDim, kRing + (long)slot * headDim, lut);
                    DecodeTurboQuantCodes(in ctx.V0, vSrc, row, kvHeadIdx, headDim, vRing + (long)slot * headDim, lut);
                }

                for (int r = 0; r < n; r++)
                {
                    int end = rowEnd[r];
                    while (cursor[r] < end)
                    {
                        int s = cursor[r];
                        int e = Math.Min(s + tileSize, end);
                        if (e > chunkHi) break;   // the rest of this tile is in a later chunk
                        int tileLen = e - s;
                        int firstSlot = (s - gridStart) % ringRows;
                        float* q = ctx.Q + (long)(i0 + r) * ctx.QStride + (long)firstHead * headDim;
                        float* outRows = ctx.Output + (long)(i0 + r) * ctx.QStride + (long)firstHead * headDim;

                        int sl = firstSlot;
                        for (int j = 0; j < tileLen; j++, sl = sl + 1 == ringRows ? 0 : sl + 1)
                        {
                            var kRow = new ReadOnlySpan<float>(kRing + (long)sl * headDim, headDim);
                            for (int g = 0; g < count; g++)
                                scores[g * scoreStride + j] = TensorPrimitives.Dot(new ReadOnlySpan<float>(q + g * headDim, headDim), kRow) * ctx.Scale;
                        }

                        for (int g = 0; g < count; g++)
                        {
                            var tile = new Span<float>(scores + g * scoreStride, tileLen);
                            var outRow = new Span<float>(outRows + g * headDim, headDim);
                            if (softCap > 0f)
                                ApplySoftCap(tile, softCap);

                            float tileMax = TensorPrimitives.Max(tile);
                            int si = r * MaxGroupHeads + g;
                            float newMax = MathF.Max(maxSoFar[si], tileMax);
                            float correction = FastMath.FastExp(maxSoFar[si] - newMax);
                            if (correction < 1f)
                            {
                                sumExp[si] *= correction;
                                TensorPrimitives.Multiply(outRow, correction, outRow);
                            }
                            sumExp[si] += FastMath.ExpSumAndStore(tile, tile, -newMax);
                            maxSoFar[si] = newMax;
                        }

                        sl = firstSlot;
                        for (int j = 0; j < tileLen; j++, sl = sl + 1 == ringRows ? 0 : sl + 1)
                        {
                            var vRow = new ReadOnlySpan<float>(vRing + (long)sl * headDim, headDim);
                            for (int g = 0; g < count; g++)
                            {
                                float w = scores[g * scoreStride + j];
                                if (w == 0f) continue;
                                var outRow = new Span<float>(outRows + g * headDim, headDim);
                                TensorPrimitives.MultiplyAdd(vRow, w, outRow, outRow);
                            }
                        }
                        cursor[r] = e;
                    }
                }
            }

            for (int r = 0; r < n; r++)
            {
                if (rowEnd[r] == 0) continue;
                float* outRows = ctx.Output + (long)(i0 + r) * ctx.QStride + (long)firstHead * headDim;
                for (int g = 0; g < count; g++)
                {
                    float sum = sumExp[r * MaxGroupHeads + g];
                    if (sum > 0f)
                    {
                        var outRow = new Span<float>(outRows + g * headDim, headDim);
                        TensorPrimitives.Multiply(outRow, 1f / sum, outRow);
                    }
                }
            }
        }
    }
}

/// <summary>Partial-output storage of the CPU split-KV decode attention kernel (#1927 E2c).</summary>
public enum DecodeSplitKvPartials
{
    /// <summary>Kernel off: decode runs the per-head tiled online-softmax path.</summary>
    Off = 0,
    /// <summary>Range outputs stored as F16 (default); running max and sum stay F32.</summary>
    F16 = 1,
    /// <summary>Range outputs stored as F32 (control arm for the F16 quality gate).</summary>
    F32 = 2,
}
