using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Engine.KvCache;
using Xunit;

namespace DotLLM.Tests.Unit.Cpu.Kernels;

/// <summary>
/// #1120 / #978: the int8 QK^T over Q8_0 K rows and the F16 in-place read of a <see cref="SimpleKvCache"/>, each against
/// the F32-KV contiguous kernel on real GQA shapes (numKvHeads &gt; 1, so a wrong head offset or block count reads another
/// head's blocks). The int8 arm is proved to run by perturbation: switching it off changes the output.
/// Toggles <see cref="Attention.KvInt8QkEnabled"/>, so the class is sequential.
/// </summary>
[Collection("CpuKvInt8Qk")]
public sealed unsafe class KvInt8QkAttentionTests
{
    private const int NumLayers = 1;

    private static float[] RandomArray(Random rng, int n, float scale = 1f)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = scale * (float)(rng.NextDouble() * 2 - 1);
        return a;
    }

    private static void Fill(DotLLM.Core.Attention.IKvCache cache, float[] k, float[] v, int seqKv, int stride)
    {
        int[] positions = new int[seqKv];
        for (int i = 0; i < seqKv; i++) positions[i] = i;
        fixed (float* kp = k)
        fixed (float* vp = v)
        {
            cache.Update(new TensorRef(seqKv, stride, DType.Float32, -1, (nint)kp),
                         new TensorRef(seqKv, stride, DType.Float32, -1, (nint)vp), positions, 0);
        }
    }

    private static float MaxAbsDiff(float* a, float* b, int n, out int worst)
    {
        float max = 0f; worst = 0;
        for (int i = 0; i < n; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (d > max) { max = d; worst = i; }
        }
        return max;
    }

    /// <summary>Runs F32-KV (reference), Q8_0 cache with int8 QK^T, and Q8_0 cache with the F32-dequant dot.</summary>
    private static (float[] Ref, float[] Int8, float[] F32Dot) RunQ8Arms(int numHeads, int numKvHeads, int headDim, int seqKv, int seqQ,
        ComputeThreadPool? pool, int? slidingWindow = null, int seed = 42)
    {
        var rng = new Random(seed);
        int kvStride = numKvHeads * headDim, qStride = numHeads * headDim;
        float[] k = RandomArray(rng, seqKv * kvStride), v = RandomArray(rng, seqKv * kvStride), q = RandomArray(rng, seqQ * qStride, 3f);

        using var fp = new SimpleKvCache(NumLayers, numKvHeads, headDim, seqKv);
        using var q8 = new QuantizedKvCache(NumLayers, numKvHeads, headDim, seqKv, KvCacheDType.Q8_0, KvCacheDType.Q8_0, windowSize: 0);
        Fill(fp, k, v, seqKv, kvStride);
        Fill(q8, k, v, seqKv, kvStride);

        int n = seqQ * qStride;
        float* qp = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oRef = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oInt8 = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oF32 = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        bool saved = Attention.KvInt8QkEnabled;
        try
        {
            q.AsSpan().CopyTo(new Span<float>(qp, n));
            int positionOffset = seqKv - seqQ;
            var kRef = fp.GetKeysRef(0); var vRef = fp.GetValuesRef(0);
            Attention.Execute(qp, (float*)kRef.DataPointer, (float*)vRef.DataPointer, oRef,
                seqQ, seqKv, numHeads, numKvHeads, headDim, positionOffset, pool, slidingWindow);

            Attention.KvInt8QkEnabled = true;
            Attention.Execute(qp, q8, 0, oInt8, seqQ, seqKv, numHeads, numKvHeads, headDim, positionOffset, pool, slidingWindow);
            Attention.KvInt8QkEnabled = false;
            Attention.Execute(qp, q8, 0, oF32, seqQ, seqKv, numHeads, numKvHeads, headDim, positionOffset, pool, slidingWindow);

            return (new Span<float>(oRef, n).ToArray(), new Span<float>(oInt8, n).ToArray(), new Span<float>(oF32, n).ToArray());
        }
        finally
        {
            Attention.KvInt8QkEnabled = saved;
            NativeMemory.AlignedFree(qp); NativeMemory.AlignedFree(oRef); NativeMemory.AlignedFree(oInt8); NativeMemory.AlignedFree(oF32);
        }
    }

    [Theory]
    [InlineData(8, 2, 64, 128, 1, false)]      // Llama-style GQA 8:2, decode
    [InlineData(32, 4, 128, 300, 1, true)]     // Qwen-style GQA 32:4 (group 8 > MaxGroupHeads), decode, pool
    [InlineData(4, 2, 256, 70, 1, false)]      // wide head (Gemma)
    [InlineData(4, 2, 32, 96, 1, false)]       // smallest block-aligned head: one block per head slice
    [InlineData(16, 4, 64, 200, 8, true)]      // prefill rows, pool
    [InlineData(8, 2, 64, 520, 1, false)]      // several tiles (tile 256 at hd 64) and a tail
    public void Int8Qk_Q8_0Cache_MatchesF32Kv_AndPerturbationShowsItRan(int numHeads, int numKvHeads, int headDim, int seqKv, int seqQ, bool usePool)
    {
        using var pool = usePool ? new ComputeThreadPool(4) : null;
        var (r, i8, f32) = RunQ8Arms(numHeads, numKvHeads, headDim, seqKv, seqQ, pool);
        fixed (float* pr = r, pi = i8, pf = f32)
        {
            float errInt8 = MaxAbsDiff(pr, pi, r.Length, out int wi);
            float errF32Dot = MaxAbsDiff(pr, pf, r.Length, out int wf);
            // Both Q8_0 arms sit at the Q8_0-KV error level against F32 KV (the existing quantized-KV gate is 0.05).
            Assert.True(errInt8 < 0.05f, $"int8 QK^T vs F32 KV: max err {errInt8:G5} at {wi} (ref {r[wi]:G5}, got {i8[wi]:G5})");
            Assert.True(errF32Dot < 0.05f, $"F32-dot vs F32 KV: max err {errF32Dot:G5} at {wf}");
            // Perturbation: the int8 arm quantizes Q, so its output must differ from the F32-dequant dot. A build where the
            // int8 path is never reached (gate always false, Q8_0 not recognised) makes the two arms identical and fails here.
            float delta = MaxAbsDiff(pi, pf, r.Length, out _);
            Assert.True(delta > 1e-6f, $"int8 and F32-dot arms are bit-identical (delta {delta}): the int8 QK^T did not run");
            // ...and the int8 arm is close to the F32-dot arm: the Q rounding costs far less than the gate against F32 KV.
            Assert.True(delta < 0.02f, $"int8 vs F32-dot arms differ by {delta:G5}: more than Q8_0 Q rounding explains");
        }
    }

    [Fact]
    public void Int8Qk_SlidingWindow_MatchesF32Kv()
    {
        var (r, i8, _) = RunQ8Arms(8, 2, 64, 200, 4, pool: null, slidingWindow: 48);
        fixed (float* pr = r, pi = i8)
        {
            float err = MaxAbsDiff(pr, pi, r.Length, out int w);
            Assert.True(err < 0.05f, $"windowed int8 QK^T: max err {err:G5} at {w}");
        }
    }

    [Fact]
    public void Int8Qk_WindowedQuantizedCache_ScoresBothSegments()
    {
        // 128 quantized rows + 32 F32 window rows: the int8 dot applies to the Q8_0 segment, the F32 window keeps the F32 dot.
        const int numHeads = 8, numKvHeads = 2, headDim = 64, seqKv = 160, seqQ = 1;
        var rng = new Random(7);
        int kvStride = numKvHeads * headDim, qStride = numHeads * headDim;
        float[] k = RandomArray(rng, seqKv * kvStride), v = RandomArray(rng, seqKv * kvStride), q = RandomArray(rng, seqQ * qStride, 3f);
        using var fp = new SimpleKvCache(NumLayers, numKvHeads, headDim, seqKv);
        using var q8 = new QuantizedKvCache(NumLayers, numKvHeads, headDim, seqKv, KvCacheDType.Q8_0, KvCacheDType.Q8_0, windowSize: 32);
        Fill(fp, k, v, seqKv, kvStride);
        Fill(q8, k, v, seqKv, kvStride);
        Assert.Equal(128, q8.QuantizedLength);

        int n = seqQ * qStride;
        float* qp = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oRef = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oInt8 = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oF32 = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        bool saved = Attention.KvInt8QkEnabled;
        try
        {
            q.AsSpan().CopyTo(new Span<float>(qp, n));
            var kRef = fp.GetKeysRef(0); var vRef = fp.GetValuesRef(0);
            Attention.Execute(qp, (float*)kRef.DataPointer, (float*)vRef.DataPointer, oRef, seqQ, seqKv, numHeads, numKvHeads, headDim, seqKv - 1, pool: null);
            Attention.KvInt8QkEnabled = true;
            Attention.Execute(qp, q8, 0, oInt8, seqQ, seqKv, numHeads, numKvHeads, headDim, seqKv - 1, pool: null);
            Attention.KvInt8QkEnabled = false;
            Attention.Execute(qp, q8, 0, oF32, seqQ, seqKv, numHeads, numKvHeads, headDim, seqKv - 1, pool: null);
            Assert.True(MaxAbsDiff(oRef, oInt8, n, out int w) < 0.05f, $"max err at {w}");
            Assert.True(MaxAbsDiff(oInt8, oF32, n, out _) > 1e-6f, "int8 arm did not run on the quantized segment");
        }
        finally
        {
            Attention.KvInt8QkEnabled = saved;
            NativeMemory.AlignedFree(qp); NativeMemory.AlignedFree(oRef); NativeMemory.AlignedFree(oInt8); NativeMemory.AlignedFree(oF32);
        }
    }

    [Fact]
    public void Int8Qk_ContiguousQ8Rows_HonoursExplicitScale()
    {
        // The MTP-head form (ExecuteContiguousRows over Q8_0 rows) with a non-default score scale: a kernel that drops
        // the scale (or applies 1/sqrt(hd)) cannot match the F32 kernel run with the same explicit scale.
        const int numHeads = 8, numKvHeads = 2, headDim = 64, seqKv = 96, seqQ = 1;
        const float scale = 0.31f; // not 1/sqrt(64) = 0.125
        var rng = new Random(11);
        int kvStride = numKvHeads * headDim, qStride = numHeads * headDim;
        float[] k = RandomArray(rng, seqKv * kvStride), v = RandomArray(rng, seqKv * kvStride), q = RandomArray(rng, seqQ * qStride, 3f);
        using var fp = new SimpleKvCache(NumLayers, numKvHeads, headDim, seqKv);
        using var q8 = new QuantizedKvCache(NumLayers, numKvHeads, headDim, seqKv, KvCacheDType.Q8_0, KvCacheDType.Q8_0, windowSize: 0);
        Fill(fp, k, v, seqKv, kvStride);
        Fill(q8, k, v, seqKv, kvStride);

        int n = seqQ * qStride;
        float* qp = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oRef = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oRefDefault = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oInt8 = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        bool saved = Attention.KvInt8QkEnabled;
        try
        {
            q.AsSpan().CopyTo(new Span<float>(qp, n));
            var kRef = fp.GetKeysRef(0); var vRef = fp.GetValuesRef(0);
            Attention.Execute(qp, (float*)kRef.DataPointer, (float*)vRef.DataPointer, oRef, seqQ, seqKv, numHeads, numKvHeads, headDim, seqKv - 1, scale, pool: null);
            Attention.Execute(qp, (float*)kRef.DataPointer, (float*)vRef.DataPointer, oRefDefault, seqQ, seqKv, numHeads, numKvHeads, headDim, seqKv - 1, pool: null);
            Attention.KvInt8QkEnabled = true;
            Attention.ExecuteContiguousRows(qp, (byte*)q8.GetQuantizedKeysPtr(0), (byte*)q8.GetQuantizedValuesPtr(0), Attention.KvRowFormat.Q8_0,
                q8.KeyQuantizedRowBytes, oInt8, seqQ, seqKv, numHeads, numKvHeads, headDim, seqKv - 1, scale, pool: null, null, 0f, null);
            float err = MaxAbsDiff(oRef, oInt8, n, out int w);
            Assert.True(err < 0.05f, $"explicit-scale int8 QK^T: max err {err:G5} at {w}");
            // The control is sensitive: the same inputs under the default scale land far outside the gate.
            Assert.True(MaxAbsDiff(oRefDefault, oInt8, n, out _) > 0.05f, "scale 0.31 and 0.125 give indistinguishable outputs: control is inert");
        }
        finally
        {
            Attention.KvInt8QkEnabled = saved;
            NativeMemory.AlignedFree(qp); NativeMemory.AlignedFree(oRef); NativeMemory.AlignedFree(oRefDefault); NativeMemory.AlignedFree(oInt8);
        }
    }

    [Fact]
    public void Int8Qk_PagedQ8_0Blocks_MatchesF32Kv()
    {
        const int numHeads = 8, numKvHeads = 2, headDim = 64, seqKv = 100, seqQ = 1;
        var rng = new Random(5);
        int kvStride = numKvHeads * headDim, qStride = numHeads * headDim;
        float[] k = RandomArray(rng, seqKv * kvStride), v = RandomArray(rng, seqKv * kvStride), q = RandomArray(rng, seqQ * qStride, 3f);
        using var fp = new SimpleKvCache(NumLayers, numKvHeads, headDim, seqKv);
        var factory = new PagedKvCacheFactory(NumLayers, numKvHeads, headDim, elementType: DType.Q8_0);
        using var paged = factory.Create(seqKv);
        Fill(fp, k, v, seqKv, kvStride);
        Fill(paged, k, v, seqKv, kvStride);

        int n = seqQ * qStride;
        float* qp = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oRef = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oInt8 = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oF32 = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        bool saved = Attention.KvInt8QkEnabled;
        try
        {
            q.AsSpan().CopyTo(new Span<float>(qp, n));
            var kRef = fp.GetKeysRef(0); var vRef = fp.GetValuesRef(0);
            float scale = 1f / MathF.Sqrt(headDim);
            Attention.Execute(qp, (float*)kRef.DataPointer, (float*)vRef.DataPointer, oRef, seqQ, seqKv, numHeads, numKvHeads, headDim, seqKv - 1, pool: null);
            Attention.KvInt8QkEnabled = true;
            Attention.Execute(qp, paged, 0, oInt8, seqQ, numHeads, numKvHeads, headDim, seqKv - 1, scale, pool: null);
            Attention.KvInt8QkEnabled = false;
            Attention.Execute(qp, paged, 0, oF32, seqQ, numHeads, numKvHeads, headDim, seqKv - 1, scale, pool: null);
            Assert.True(MaxAbsDiff(oRef, oInt8, n, out int w) < 0.05f, $"paged int8 QK^T: max err at {w}");
            Assert.True(MaxAbsDiff(oInt8, oF32, n, out _) > 1e-6f, "int8 arm did not run over the paged Q8_0 blocks");
        }
        finally
        {
            Attention.KvInt8QkEnabled = saved;
            NativeMemory.AlignedFree(qp); NativeMemory.AlignedFree(oRef); NativeMemory.AlignedFree(oInt8); NativeMemory.AlignedFree(oF32);
        }
    }

    [Fact]
    public void Int8Qk_LeavesF16AndQ4_0KSegmentsAlone()
    {
        // Q4_0 K has no int8 path (nibble order differs from GGUF, #1120 ask 3): the flag must not change its output.
        const int numHeads = 8, numKvHeads = 2, headDim = 64, seqKv = 96, seqQ = 1;
        var rng = new Random(13);
        int kvStride = numKvHeads * headDim, qStride = numHeads * headDim;
        float[] k = RandomArray(rng, seqKv * kvStride), v = RandomArray(rng, seqKv * kvStride), q = RandomArray(rng, seqQ * qStride, 3f);
        using var q4 = new QuantizedKvCache(NumLayers, numKvHeads, headDim, seqKv, KvCacheDType.Q4_0, KvCacheDType.Q8_0, windowSize: 0);
        Fill(q4, k, v, seqKv, kvStride);
        int n = seqQ * qStride;
        float* qp = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* a = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* b = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        bool saved = Attention.KvInt8QkEnabled;
        try
        {
            q.AsSpan().CopyTo(new Span<float>(qp, n));
            Attention.KvInt8QkEnabled = true;
            Attention.Execute(qp, q4, 0, a, seqQ, seqKv, numHeads, numKvHeads, headDim, seqKv - 1, pool: null);
            Attention.KvInt8QkEnabled = false;
            Attention.Execute(qp, q4, 0, b, seqQ, seqKv, numHeads, numKvHeads, headDim, seqKv - 1, pool: null);
            Assert.Equal(0f, MaxAbsDiff(a, b, n, out _));
        }
        finally
        {
            Attention.KvInt8QkEnabled = saved;
            NativeMemory.AlignedFree(qp); NativeMemory.AlignedFree(a); NativeMemory.AlignedFree(b);
        }
    }

    // ──────────────────── F16 SimpleKvCache rows read in place (#978) ────────────────────

    [Theory]
    [InlineData(8, 2, 64, 128, 1, false, 0f, false)]
    [InlineData(32, 4, 128, 300, 1, true, 0f, false)]
    [InlineData(4, 2, 256, 70, 1, false, 0f, false)]
    [InlineData(16, 4, 64, 200, 8, true, 0f, false)]
    [InlineData(8, 2, 64, 1100, 1, false, 0f, false)]     // beyond OneShotMaxKeys: the tiled online softmax
    [InlineData(8, 2, 64, 128, 4, false, 5f, false)]      // Gemma soft-cap through the new overload
    [InlineData(8, 2, 64, 128, 4, false, 0f, true)]       // gpt-oss sinks through the new overload
    public void F16Rows_MatchF32Kv(int numHeads, int numKvHeads, int headDim, int seqKv, int seqQ, bool usePool, float softCap, bool sinks)
    {
        using var pool = usePool ? new ComputeThreadPool(4) : null;
        var rng = new Random(99);
        int kvStride = numKvHeads * headDim, qStride = numHeads * headDim;
        float[] k = RandomArray(rng, seqKv * kvStride), v = RandomArray(rng, seqKv * kvStride), q = RandomArray(rng, seqQ * qStride, softCap > 0 ? 12f : 3f);
        float[]? sinkLogits = sinks ? RandomArray(rng, numHeads, 2f) : null;
        const float scale = 0.2f; // explicit, non-default

        using var f32 = new SimpleKvCache(NumLayers, numKvHeads, headDim, seqKv);
        using var f16 = new SimpleKvCache(NumLayers, numKvHeads, headDim, seqKv, DType.Float16);
        Fill(f32, k, v, seqKv, kvStride);
        Fill(f16, k, v, seqKv, kvStride);

        int n = seqQ * qStride;
        float* qp = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oRef = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oF16 = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* oCtl = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        try
        {
            q.AsSpan().CopyTo(new Span<float>(qp, n));
            int positionOffset = seqKv - seqQ;
            var kRef = f32.GetKeysRef(0); var vRef = f32.GetValuesRef(0);
            Attention.Execute(qp, (float*)kRef.DataPointer, (float*)vRef.DataPointer, oRef, seqQ, seqKv, numHeads, numKvHeads, headDim,
                positionOffset, scale, pool, null, softCap, DotLLM.Core.Attention.AttentionMaskMode.Causal, 0, sinkLogits);

            var k16 = f16.GetKeysRef(0); var v16 = f16.GetValuesRef(0);
            Assert.Equal(DType.Float16, k16.DType);
            Attention.ExecuteContiguousRows(qp, (byte*)k16.DataPointer, (byte*)v16.DataPointer, Attention.KvRowFormat.F16, k16.Dim1 * 2,
                oF16, seqQ, seqKv, numHeads, numKvHeads, headDim, positionOffset, scale, pool, null, softCap, sinkLogits);

            float err = MaxAbsDiff(oRef, oF16, n, out int w);
            // F16 storage: V rows carry a relative 2^-11 rounding, score errors move softmax weights by the same order.
            Assert.True(err < 5e-3f, $"F16 rows vs F32 KV: max err {err:G5} at {w} (ref {oRef[w]:G5}, f16 {oF16[w]:G5})");
            Assert.True(err > 0f, "F16 and F32 arms are bit-identical: the fixture cannot see the storage format");

            // Sensitive controls for the overload's extra parameters: dropping the cap or the sinks must be visible.
            if (softCap > 0f)
            {
                Attention.ExecuteContiguousRows(qp, (byte*)k16.DataPointer, (byte*)v16.DataPointer, Attention.KvRowFormat.F16, k16.Dim1 * 2,
                    oCtl, seqQ, seqKv, numHeads, numKvHeads, headDim, positionOffset, scale, pool, null, 0f, sinkLogits);
                Assert.True(MaxAbsDiff(oRef, oCtl, n, out _) > 5e-3f, "soft-cap control inert: uncapped output within tolerance");
            }
            if (sinks)
            {
                Attention.ExecuteContiguousRows(qp, (byte*)k16.DataPointer, (byte*)v16.DataPointer, Attention.KvRowFormat.F16, k16.Dim1 * 2,
                    oCtl, seqQ, seqKv, numHeads, numKvHeads, headDim, positionOffset, scale, pool, null, softCap, null);
                Assert.True(MaxAbsDiff(oRef, oCtl, n, out _) > 5e-3f, "sink control inert: sink-less output within tolerance");
            }
        }
        finally
        {
            NativeMemory.AlignedFree(qp); NativeMemory.AlignedFree(oRef); NativeMemory.AlignedFree(oF16); NativeMemory.AlignedFree(oCtl);
        }
    }

    [Fact]
    public void F16Rows_ReadAsF32_IsNotWithinTolerance()
    {
        // Negative control for the dispatch: handing F16 rows to the F32 kernel (the pre-#978 dispatch) is far outside the gate.
        const int numHeads = 8, numKvHeads = 2, headDim = 64, seqKv = 64, seqQ = 1;
        var rng = new Random(3);
        int kvStride = numKvHeads * headDim, qStride = numHeads * headDim;
        float[] k = RandomArray(rng, seqKv * kvStride), v = RandomArray(rng, seqKv * kvStride), q = RandomArray(rng, seqQ * qStride, 3f);
        using var f32 = new SimpleKvCache(NumLayers, numKvHeads, headDim, seqKv);
        using var f16 = new SimpleKvCache(NumLayers, numKvHeads, headDim, seqKv * 2, DType.Float16); // twice the rows so the F32 misread stays in bounds
        Fill(f32, k, v, seqKv, kvStride);
        Fill(f16, k, v, seqKv, kvStride);
        int n = seqQ * qStride;
        float* qp = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* a = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        float* b = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
        try
        {
            q.AsSpan().CopyTo(new Span<float>(qp, n));
            var kRef = f32.GetKeysRef(0); var vRef = f32.GetValuesRef(0);
            Attention.Execute(qp, (float*)kRef.DataPointer, (float*)vRef.DataPointer, a, seqQ, seqKv, numHeads, numKvHeads, headDim, seqKv - 1, pool: null);
            var k16 = f16.GetKeysRef(0); var v16 = f16.GetValuesRef(0);
            Attention.Execute(qp, (float*)k16.DataPointer, (float*)v16.DataPointer, b, seqQ, seqKv / 2, numHeads, numKvHeads, headDim, seqKv / 2 - 1, pool: null);
            float err = MaxAbsDiff(a, b, n, out _);
            Assert.True(float.IsNaN(err) || err > 5e-3f, $"F16 bytes read as F32 landed within tolerance ({err}): the gate cannot see a dispatch bug");
        }
        finally
        {
            NativeMemory.AlignedFree(qp); NativeMemory.AlignedFree(a); NativeMemory.AlignedFree(b);
        }
    }
}

/// <summary>Tests that toggle the process-global <see cref="Attention.KvInt8QkEnabled"/> run sequentially.</summary>
[CollectionDefinition("CpuKvInt8Qk", DisableParallelization = true)]
public class CpuKvInt8QkCollection
{
}
