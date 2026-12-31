using DotLLM.Core.Attention;
using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Engine.KvCache;
using Xunit;

namespace DotLLM.Tests.Unit.Engine.KvCache;

/// <summary>
/// The shared KV estimate (#2440) against the bytes the caches actually allocate, per format. Before it, the printed line, the context fit and
/// the admission check charged <c>slots x context x row</c>: full-length rows on layers that are rings, so a context that fits was refused.
/// </summary>
public sealed unsafe class KvMemoryEstimateTests
{
    // Muse-Glimmer-shaped: [window, window, window, full] repeating; the stride and window are small so the CPU caches stay tiny.
    private const int Layers = 12;
    private const int Stride = 64;      // 2 kv heads x 32
    private const int Window = 128;

    private static KvGeometry Pattern()
    {
        var strides = new int[Layers];
        var windows = new int[Layers];
        for (int i = 0; i < Layers; i++) { strides[i] = Stride; windows[i] = i % 4 == 3 ? 0 : Window; }
        return KvGeometry.PerLayerWithWindows(strides, windows);
    }

    [Theory]
    [InlineData(300)]      // shorter than a ring: capacity is capped by the context
    [InlineData(2000)]
    [InlineData(9000)]
    public void Cpu_F32_EstimateEqualsAllocatedBytes(int ctx)
    {
        var geom = Pattern();
        using var cache = new SimpleKvCache(geom, ctx);
        var e = KvMemoryEstimate.Estimate(geom, ctx, KvLayouts.Dense(geom, sizeof(float)), KvMoveScratch.None);
        Assert.Equal(cache.AllocatedBytes, e.SteadyBytes);
        Assert.Equal(cache.AllocatedBytes, e.PeakBytes);   // in-place memmove: no scratch, no growth charged without an append size
    }

    [Theory]
    [InlineData(KvCacheDType.Q8_0, 34, 2000)]
    [InlineData(KvCacheDType.Q4_0, 18, 2000)]
    [InlineData(KvCacheDType.Q8_0, 34, 9000)]
    public void Cpu_BlockQuant_EstimateEqualsAllocatedBytes(KvCacheDType dtype, int blockBytes, int ctx)
    {
        var geom = Pattern();
        using var cache = new QuantizedKvCache(geom, ctx, dtype, dtype, windowSize: 0);
        long rowKv = 2L * (Stride / 32) * blockBytes;
        var layout = new KvLayout((_, rows) => rows * rowKv, _ => rowKv);
        Assert.Equal(cache.AllocatedBytes, KvMemoryEstimate.Estimate(geom, ctx, layout, KvMoveScratch.None).SteadyBytes);
    }

    [Theory]
    [InlineData(2000)]
    [InlineData(100_000)]
    public void Cuda_F16_EstimateEqualsTheRingBytesTheCacheAllocates(int ctx)
    {
        var geom = Pattern();
        // CudaKvCache.DeviceBytes is SlidingWindowRows.AllocatedBytes over the same capacities (no device needed to ask it).
        long allocated = new SlidingWindowRows(geom, ctx).AllocatedBytes(l => 2L * geom.KvStrideOf(l) * sizeof(ushort));
        Assert.Equal(allocated, CudaKvCache.EstimateKv(geom, ctx).SteadyBytes);
        Assert.Equal(allocated, CudaKvCache.BytesFor(geom, ctx));
    }

    [Fact]
    public void LongContext_RingsAreMuchSmallerThanFullLengthRows()
    {
        var geom = Pattern();
        long full = 2L * Layers * 100_000 * Stride * sizeof(ushort);
        long ring = KvMemoryEstimate.Estimate(geom, 100_000, KvLayouts.Dense(geom, sizeof(ushort)), KvMoveScratch.None).SteadyBytes;
        Assert.True(ring < full * 0.30, $"ring {ring} vs full-length {full}");   // 3 of 4 layers are rings
    }

    [Fact]
    public void Scratch_IsTheLargestCompactionStage_AndIsCharged()
    {
        var geom = Pattern();
        var layout = KvLayouts.Dense(geom, sizeof(ushort));
        var rows = new SlidingWindowRows(geom, 9000, growOnly: true, baseAlignment: 256);
        long expected = 0;
        for (int l = 0; l < Layers; l++) expected = Math.Max(expected, rows.MaxKeptRows(l) * layout.RowBytes(l));
        Assert.True(expected > 0);

        var persistent = KvMemoryEstimate.Estimate(geom, 9000, layout, KvMoveScratch.Persistent, 256, growOnly: true);
        Assert.Equal(expected, persistent.PersistentScratchBytes);
        Assert.Equal(persistent.SteadyBytes + expected, persistent.ResidentBytes);

        var transient = KvMemoryEstimate.Estimate(geom, 9000, layout, KvMoveScratch.Transient);
        Assert.Equal(0, transient.PersistentScratchBytes);
        Assert.True(transient.TransientScratchBytes > 0);
        Assert.True(transient.PeakBytes > transient.ResidentBytes);   // admission is charged the staging peak, not only the steady state
    }

    [Fact]
    public void ResizePeak_HoldsOldAndNewBuffers_WhenOneAppendOutgrowsTheRing()
    {
        var geom = Pattern();
        var layout = KvLayouts.Dense(geom, sizeof(ushort));
        var none = KvMemoryEstimate.Estimate(geom, 9000, layout, KvMoveScratch.None);
        var chunked = KvMemoryEstimate.Estimate(geom, 9000, layout, KvMoveScratch.None, appendRows: 2048);   // a prefill chunk far past the ring
        Assert.Equal(0, none.ResizePeakExtraBytes);
        Assert.Equal(none.SteadyBytes, chunked.SteadyBytes);   // steady state is the same ring
        // Every windowed layer regrows to the chunk plus the kept window in the same forward; one more buffer (old beside new) is alive on top.
        long grownRows = 2048 + (Window - 1 + SlidingWindowRows.Margin);
        long capRows = new SlidingWindowRows(geom, 9000).CapacityOf(0);
        int windowed = Enumerable.Range(0, Layers).Count(l => geom.SlidingWindowOf(l) > 0);
        Assert.Equal(windowed * (grownRows - capRows) * layout.RowBytes(0) + grownRows * layout.RowBytes(0), chunked.ResizePeakExtraBytes);
        Assert.Equal(chunked.ResidentBytes + chunked.ResizePeakExtraBytes, chunked.PeakBytes);
    }

    [Theory]
    [InlineData(KvMoveScratch.None, 1, false, 0)]
    [InlineData(KvMoveScratch.Persistent, 256, true, 512)]
    [InlineData(KvMoveScratch.Transient, 1, false, 2048)]
    public void Linear_NeverUnderCountsTheFullEstimate(KvMoveScratch scratch, int align, bool growOnly, int append)
    {
        var geom = Pattern();
        var layout = KvLayouts.Dense(geom, sizeof(ushort));
        var lin = KvMemoryEstimate.Linear(geom, layout, scratch, align, growOnly, append);
        foreach (int ctx in new[] { lin.MinContext, lin.MinContext + 1, 5000, 33_548, 131_072 })
        {
            long exact = KvMemoryEstimate.Estimate(geom, ctx, layout, scratch, align, growOnly, append).PeakBytes;
            Assert.True(lin.BytesAt(ctx) >= exact, $"ctx {ctx}: linear {lin.BytesAt(ctx)} < exact {exact}");
            Assert.True(lin.BytesAt(ctx) - exact < 64 * 1024, $"ctx {ctx}: linear is loose by {lin.BytesAt(ctx) - exact}");
        }
        // The slope is only the full layers: a ring costs nothing more per token.
        Assert.Equal(3L * 2 * Stride * sizeof(ushort), lin.PerTokenBytes);
    }

    [Fact]
    public void TurboQuantLayout_ChargesGuardWordsNormRoundUpAndTables()
    {
        var geom = KvGeometry.PerLayerWithWindows(new[] { 64, 64, 64, 64 }, new[] { 128, 128, 128, 0 });
        var tq = new TurboQuantLayout(HeadDim: 32, NumKvHeads: 2, MseBits: 8, TurboQuantLayout.DefaultNorm);
        var layout = KvLayouts.TurboQuant(tq);
        const int ctx = 5000;
        var rows = new SlidingWindowRows(geom, ctx, growOnly: true, baseAlignment: 256);
        long expected = (1L << 8) * sizeof(float) + 2L * 32 * sizeof(float);   // tables
        for (int l = 0; l < 4; l++)
        {
            long cap = rows.CapacityOf(l);
            long norms = (cap * 2 * tq.NormBytes + 3) / 4 * 4;
            expected += 2 * (cap * 2 * tq.CodeUintsPerVec * 4 + 4 + norms);   // K and V: codes + guard word, norms rounded to a word
        }
        Assert.Equal(expected, KvMemoryEstimate.Estimate(geom, ctx, layout, KvMoveScratch.None, 256, growOnly: true).SteadyBytes);
    }

    [Fact]
    public void DenseContextFit_UsesTheRing_SoAContextThatFitsIsNotRefused()
    {
        var geom = Pattern();
        var f16 = KvCacheConfig.Default;
        long perToken = CudaTransformerModel.DenseContextBytesPerToken(geom, f16, activationBytesPerToken: 0, chunkedPrefill: true);
        long fixedKv = CudaTransformerModel.DenseContextKvFixedBytes(geom, f16, appendRows: 512);
        long fullLengthPerToken = CudaTransformerModel.DenseContextBytesPerToken(
            KvGeometry.PerLayer(Enumerable.Repeat(Stride, Layers).ToArray()), f16, 0, chunkedPrefill: true);
        Assert.True(perToken * 3 < fullLengthPerToken * 2);   // only the full layers grow with the context
        Assert.True(fixedKv > 0);

        long mib = 1L << 20, free = 64 * mib;
        var fit = CudaTransformerModel.FitDenseContext(free, 0, 0, 0, null, 0, 0, perToken, int.MaxValue, kvFixedBytes: fixedKv);
        var fullFit = CudaTransformerModel.FitDenseContext(free, 0, 0, 0, null, 0, 0, fullLengthPerToken, int.MaxValue);
        Assert.True(fit.MaxContext > fullFit.MaxContext);
        // ...and what it admits really fits: the exact peak at that context stays inside the budget.
        long exact = KvMemoryEstimate.Estimate(geom, fit.MaxContext, KvLayouts.Dense(geom, sizeof(ushort)), KvMoveScratch.Transient, appendRows: 512).PeakBytes;
        Assert.True(exact <= free, $"admitted {fit.MaxContext} tokens needing {exact} of {free}");
    }

    // Plays every layer of the cache through SlidingWindowRows.TryPlan for a stream of appends and returns the most bytes ever alive:
    // every layer's current buffer, plus the NEW buffer while a layer regrows (old and new at once), plus the compaction scratch.
    private static long SimulatedPeak(KvGeometry geom, int maxSeqLen, bool growOnly, int align, int[] appends, KvLayout layout, KvMoveScratch scratch)
    {
        var rows = new SlidingWindowRows(geom, maxSeqLen, growOnly, align);
        long Live()
        {
            long b = layout.FixedBytes;
            for (int l = 0; l < geom.LayerCount; l++) b += layout.LayerBytes(l, rows.CapacityOf(l));
            return b;
        }
        long persistent = 0;
        if (scratch == KvMoveScratch.Persistent)
            for (int l = 0; l < geom.LayerCount; l++) persistent = Math.Max(persistent, rows.MaxKeptRows(l) * layout.RowBytes(l));
        long peak = Live() + persistent;
        int length = 0;
        foreach (int a in appends)
        {
            for (int l = 0; l < geom.LayerCount; l++)
            {
                if (!rows.TryPlan(l, length, length + a - 1, length, out var m)) continue;
                long during = Live() + persistent;
                if (m.Resize) during += layout.LayerBytes(l, m.Capacity);                          // old and new buffer alive together
                else if (scratch == KvMoveScratch.Transient && m.Shift < m.Keep) during += m.Keep * layout.RowBytes(l);   // overlapping move stages
                peak = Math.Max(peak, during);
                rows.Commit(l, m);
                peak = Math.Max(peak, Live() + persistent);
            }
            length += a;
        }
        return peak;
    }

    [Theory]
    [InlineData(KvMoveScratch.Persistent, 256, true)]    // Vulkan: grow-only, tile-aligned
    [InlineData(KvMoveScratch.Transient, 1, false)]      // CUDA: rings shrink back at the next compaction
    [InlineData(KvMoveScratch.None, 1, false)]           // CPU
    public void Estimate_IsAtLeastTheSimulatedPeak_OfEveryLayerRegrowingInOneForward(KvMoveScratch scratch, int align, bool growOnly)
    {
        var geom = Pattern();
        var layout = KvLayouts.Dense(geom, sizeof(ushort));
        const int max = 60_000;
        int[][] streams =
        [
            [8, 64, 1, 1, 1, 1],                      // small appends only
            [4, 3000, 1, 1, 8, 3000, 1],              // one 3000-row append (past the ring's free part) amid decode
            [5000, 1, 1, 1],                          // whole short prompt, then decode
            [45_000, 1, 1, 1],                        // whole long prompt in one forward
        ];
        foreach (int[] appends in streams)
        {
            long sim = SimulatedPeak(geom, max, growOnly, align, appends, layout, scratch);
            long est = KvMemoryEstimate.Estimate(geom, max, layout, scratch, align, growOnly, appendRows: appends.Max()).PeakBytes;
            Assert.True(est >= sim, $"[{string.Join(",", appends)}] estimate {est} < simulated peak {sim}");
        }
    }

    [Fact]
    public void Estimate_ChargesTheGrowthOfAllWindowedLayers_NotOneRing()
    {
        var geom = Pattern();
        var layout = KvLayouts.Dense(geom, sizeof(ushort));
        var none = KvMemoryEstimate.Estimate(geom, 60_000, layout, KvMoveScratch.None);
        var big = KvMemoryEstimate.Estimate(geom, 60_000, layout, KvMoveScratch.None, appendRows: 3000);
        int windowed = Enumerable.Range(0, Layers).Count(l => geom.SlidingWindowOf(l) > 0);
        long grownRows = 3000 + (Window - 1 + SlidingWindowRows.Margin);
        long capRows = new SlidingWindowRows(geom, 60_000).CapacityOf(0);
        long expectedSum = windowed * (grownRows - capRows) * layout.RowBytes(0);
        Assert.True(big.ResizePeakExtraBytes >= expectedSum, $"{big.ResizePeakExtraBytes} < {expectedSum}");
        Assert.Equal(0, none.ResizePeakExtraBytes);
    }

    [Theory]
    [InlineData(1, false)]
    [InlineData(256, true)]
    public void AnAppendOfMaxAppendWithoutGrowth_NeverRegrowsARing_AndOneMoreDoes(int align, bool growOnly)
    {
        var geom = Pattern();
        int bound = SlidingWindowRows.MaxAppendWithoutGrowth(geom);
        Assert.Equal(Window - 1 + SlidingWindowRows.Margin, bound);
        long Resizes(int append)
        {
            var rows = new SlidingWindowRows(geom, 60_000, growOnly, align);
            int length = 0, resizes = 0;
            for (int step = 0; step < 12; step++)
            {
                for (int l = 0; l < Layers; l++)
                    if (rows.TryPlan(l, length, length + append - 1, length, out var m)) { if (m.Resize) resizes++; rows.Commit(l, m); }
                length += append;
            }
            return resizes;
        }
        Assert.Equal(0, Resizes(bound));
        Assert.True(Resizes(bound + 1 + align) > 0);
        // ...and then the estimate at that append size charges no growth, so the admission it feeds is exact.
        Assert.Equal(0, KvMemoryEstimate.Estimate(geom, 60_000, KvLayouts.Dense(geom, 2), KvMoveScratch.None, align, growOnly, appendRows: bound).ResizePeakExtraBytes);
    }

    [Fact]
    public void Cpu_UnchunkedLongPrompt_RegrowsEveryRing_AndTheEstimateCoversIt()
    {
        var geom = Pattern();
        const int ctx = 9000, prompt = 3000;                      // past the ring's free part (Window - 1 + Margin = 191 rows)
        using var cache = new SimpleKvCache(geom, ctx);
        long before = cache.AllocatedBytes;
        int[] positions = Enumerable.Range(0, prompt).ToArray();
        nint k = (nint)NativeMemory.AllocZeroed((nuint)(prompt * Stride * sizeof(float)));
        nint v = (nint)NativeMemory.AllocZeroed((nuint)(prompt * Stride * sizeof(float)));
        try
        {
            for (int l = 0; l < Layers; l++)
                cache.Update(new TensorRef(prompt, Stride, DType.Float32, -1, k), new TensorRef(prompt, Stride, DType.Float32, -1, v), positions, l);
        }
        finally { NativeMemory.Free((void*)k); NativeMemory.Free((void*)v); }

        long after = cache.AllocatedBytes;
        Assert.True(after > before, "the long append must have grown the rings");
        var layout = KvLayouts.Dense(geom, sizeof(float));
        var e = KvMemoryEstimate.Estimate(geom, ctx, layout, KvMoveScratch.None, appendRows: prompt);
        Assert.Equal(before, e.SteadyBytes);
        // What the cache holds after the prompt is inside what the estimate charges, and the peak (old beside new) is above it.
        Assert.True(after <= e.SteadyBytes + e.ResizePeakExtraBytes, $"allocated {after} > estimate {e.SteadyBytes + e.ResizePeakExtraBytes}");
        Assert.True(e.PeakBytes > after);
    }
}
