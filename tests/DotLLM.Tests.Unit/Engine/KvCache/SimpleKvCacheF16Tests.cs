using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using Xunit;

namespace DotLLM.Tests.Unit.Engine.KvCache;

/// <summary>
/// F16 storage in <see cref="SimpleKvCache"/> (#978, #1120): rows are narrowed once at the store (round to nearest even),
/// the refs report the stored type, F16 and F32 caches interchange rows through <c>Update(TensorRef)</c>, and the
/// F32-only surfaces refuse an F16 cache instead of returning reinterpreted bytes.
/// </summary>
public sealed unsafe class SimpleKvCacheF16Tests
{
    private const int NumLayers = 2;
    private const int NumKvHeads = 2;
    private const int HeadDim = 32;
    private const int Stride = NumKvHeads * HeadDim;
    private const int MaxSeqLen = 16;

    private static float[] Rows(int seqLen, int seed, float scale = 1f)
    {
        var rng = new Random(seed);
        var data = new float[seqLen * Stride];
        for (int i = 0; i < data.Length; i++)
            data[i] = scale * (float)(rng.NextDouble() * 2 - 1);
        return data;
    }

    private static void Update(SimpleKvCache cache, float[] k, float[] v, ReadOnlySpan<int> positions, int layer)
    {
        fixed (float* kp = k)
        fixed (float* vp = v)
        {
            cache.Update(new TensorRef(positions.Length, Stride, DType.Float32, -1, (nint)kp),
                         new TensorRef(positions.Length, Stride, DType.Float32, -1, (nint)vp), positions, layer);
        }
    }

    [Fact]
    public void F16Cache_StoresHalfRoundedRows_AndReportsFloat16()
    {
        using var cache = new SimpleKvCache(NumLayers, NumKvHeads, HeadDim, MaxSeqLen, DType.Float16);
        Assert.Equal(DType.Float16, cache.ElementType);
        Assert.Equal(2, cache.ElementBytes);
        Assert.Equal(Stride * 2, cache.KvRowBytesOf(0));

        float[] k = Rows(3, 1, scale: 37f), v = Rows(3, 2, scale: 0.001f);
        Update(cache, k, v, [0, 1, 2], layer: 1);

        var kRef = cache.GetKeysRef(1);
        var vRef = cache.GetValuesRef(1);
        Assert.Equal(DType.Float16, kRef.DType);
        Assert.Equal(3, kRef.Dim0);
        Assert.Equal(Stride, kRef.Dim1);

        var kHalf = new ReadOnlySpan<Half>((void*)kRef.DataPointer, 3 * Stride);
        var vHalf = new ReadOnlySpan<Half>((void*)vRef.DataPointer, 3 * Stride);
        int exactlyRepresentable = 0;
        for (int i = 0; i < 3 * Stride; i++)
        {
            // The store is a single round-to-nearest-even narrowing: bit-identical to the scalar cast.
            Assert.Equal((Half)k[i], kHalf[i]);
            Assert.Equal((Half)v[i], vHalf[i]);
            if ((float)(Half)k[i] == k[i]) exactlyRepresentable++;
        }
        // Random F32 values are almost never exactly F16-representable, so this fixture does observe the rounding.
        Assert.True(exactlyRepresentable < 3 * Stride / 4, $"fixture too F16-friendly: {exactlyRepresentable} exact of {3 * Stride}");

        Assert.Equal(DType.Float16, cache.GetKeys(1).DType);
        Assert.Equal(DType.Float16, cache.GetValues(1).DType);
        // Layer 0 is untouched; the live row count is cache-wide.
        Assert.Equal(3, cache.CurrentLength);
    }

    [Fact]
    public void F16Cache_HalvesAllocatedBytes()
    {
        using var f32 = new SimpleKvCache(NumLayers, NumKvHeads, HeadDim, MaxSeqLen);
        using var f16 = new SimpleKvCache(NumLayers, NumKvHeads, HeadDim, MaxSeqLen, DType.Float16);
        Assert.Equal(DType.Float32, f32.ElementType);
        Assert.Equal(2L * NumLayers * MaxSeqLen * Stride * sizeof(float), f32.AllocatedBytes);
        Assert.Equal(f32.AllocatedBytes / 2, f16.AllocatedBytes);
    }

    [Fact]
    public void F16Cache_RefusesF32OnlySurfaces()
    {
        using var cache = new SimpleKvCache(NumLayers, NumKvHeads, HeadDim, MaxSeqLen, DType.Float16);
        Update(cache, Rows(2, 3), Rows(2, 4), [0, 1], layer: 0);
        Assert.False(cache.SupportsExactF32PrefixCopy);
        Assert.Throws<NotSupportedException>(() => cache.KeysSpan(0));
        Assert.Throws<NotSupportedException>(() => cache.ValuesSpan(0));

        using var f32 = new SimpleKvCache(NumLayers, NumKvHeads, HeadDim, MaxSeqLen);
        Assert.True(f32.SupportsExactF32PrefixCopy);
    }

    [Fact]
    public void Constructor_RejectsNonFloatElementTypes()
    {
        Assert.Throws<ArgumentException>(() => new SimpleKvCache(NumLayers, NumKvHeads, HeadDim, MaxSeqLen, DType.Q8_0));
        Assert.Throws<ArgumentException>(() => new SimpleKvCache(NumLayers, NumKvHeads, HeadDim, MaxSeqLen, DType.BFloat16));
    }

    [Fact]
    public void Update_RejectsMismatchedOrUnsupportedSourceTypes()
    {
        using var cache = new SimpleKvCache(NumLayers, NumKvHeads, HeadDim, MaxSeqLen, DType.Float16);
        float[] k = Rows(1, 5), v = Rows(1, 6);
        fixed (float* kp = k)
        fixed (float* vp = v)
        {
            var kRef = new TensorRef(1, Stride, DType.Float32, -1, (nint)kp);
            var vHalf = new TensorRef(1, Stride, DType.Float16, -1, (nint)vp);
            var vQ8 = new TensorRef(1, Stride, DType.Q8_0, -1, (nint)vp);
            var vDevice = new TensorRef(1, Stride, DType.Float32, 0, (nint)vp);
            Assert.Throws<ArgumentException>(() => cache.Update(kRef, vHalf, [0], 0));
            Assert.Throws<ArgumentException>(() => cache.Update(vQ8, vQ8, [0], 0));
            Assert.Throws<ArgumentException>(() => cache.Update(kRef, vDevice, [0], 0));
        }
    }

    [Fact]
    public void Handoff_F16SourceRows_IntoF16AndF32Caches_RoundTripExactly()
    {
        // An F16 cache's rows pushed through Update(TensorRef) into another F16 cache (bit copy) and into an F32 cache
        // (exact widening): the KV handoff path (IKvHandoffTransfer: GetKeysRef -> destination.Update).
        using var source = new SimpleKvCache(NumLayers, NumKvHeads, HeadDim, MaxSeqLen, DType.Float16);
        float[] k = Rows(4, 7, scale: 5f), v = Rows(4, 8, scale: 5f);
        Update(source, k, v, [0, 1, 2, 3], layer: 0);

        using var destF16 = new SimpleKvCache(NumLayers, NumKvHeads, HeadDim, MaxSeqLen, DType.Float16);
        using var destF32 = new SimpleKvCache(NumLayers, NumKvHeads, HeadDim, MaxSeqLen);
        int[] positions = [0, 1, 2, 3];
        destF16.Update(source.GetKeysRef(0), source.GetValuesRef(0), positions, 0);
        destF32.Update(source.GetKeysRef(0), source.GetValuesRef(0), positions, 0);

        var srcK = new ReadOnlySpan<Half>((void*)source.GetKeysRef(0).DataPointer, 4 * Stride);
        var f16K = new ReadOnlySpan<Half>((void*)destF16.GetKeysRef(0).DataPointer, 4 * Stride);
        var f32K = destF32.KeysSpan(0);
        var f32V = destF32.ValuesSpan(0);
        var srcV = new ReadOnlySpan<Half>((void*)source.GetValuesRef(0).DataPointer, 4 * Stride);
        for (int i = 0; i < 4 * Stride; i++)
        {
            Assert.Equal(srcK[i], f16K[i]);
            Assert.Equal((float)srcK[i], f32K[i]);
            Assert.Equal((float)srcV[i], f32V[i]);
        }
        Assert.Equal(4, destF16.CurrentLength);
        Assert.Equal(4, destF32.CurrentLength);
    }

    [Fact]
    public void TryGrowTo_KeepsF16Rows()
    {
        using var cache = new SimpleKvCache(NumLayers, NumKvHeads, HeadDim, maxSeqLen: 4, DType.Float16);
        float[] k = Rows(4, 9), v = Rows(4, 10);
        Update(cache, k, v, [0, 1, 2, 3], layer: 0);
        Assert.True(cache.TryGrowTo(12));
        Assert.Equal(12, cache.MaxLength);
        Assert.Equal(2L * NumLayers * 12 * Stride * 2, cache.AllocatedBytes);

        var kHalf = new ReadOnlySpan<Half>((void*)cache.GetKeysRef(0).DataPointer, 4 * Stride);
        for (int i = 0; i < 4 * Stride; i++)
            Assert.Equal((Half)k[i], kHalf[i]);

        // The grown cache still accepts rows beyond the old capacity.
        Update(cache, Rows(1, 11), Rows(1, 12), [11], layer: 0);
        Assert.Equal(12, cache.CurrentLength);
    }

    [Fact]
    public void F16Cache_CompactSlidingWindow_AddressesRowsByBase()
    {
        // Sliding layer 0 (window 17, buffer 2 x (16 + 64) rows) + global layer 1: the windowed layer keeps the recent rows
        // in F16 and reports its base once the schedule has compacted it.
        const int total = 300;
        var geom = KvGeometry.FromConfig(new DotLLM.Core.Models.ModelConfig
        {
            VocabSize = 16, NumLayers = 2, NumAttentionHeads = NumKvHeads, NumKvHeads = NumKvHeads,
            HiddenSize = Stride, IntermediateSize = Stride, HeadDim = HeadDim, MaxSequenceLength = 2048,
            Architecture = DotLLM.Core.Configuration.Architecture.Llama,
            SlidingWindowSize = 17, SlidingWindowPattern = 2,
        }, compactSlidingWindows: true);
        Assert.True(geom.HasSlidingWindows);
        using var cache = new SimpleKvCache(geom, 2048, DType.Float16);
        Assert.False(cache.SupportsExactF32PrefixCopy);

        for (int pos = 0; pos < total; pos++)
        {
            float[] k = Rows(1, 100 + pos), v = Rows(1, 10000 + pos);
            Update(cache, k, v, [pos], layer: 0);
            Update(cache, k, v, [pos], layer: 1);
        }
        Assert.Equal(total, cache.CurrentLength);
        int rowBase = cache.RowBaseOf(0);
        Assert.True(rowBase > 0, "the sliding layer should have dropped early rows");
        Assert.Equal(0, cache.RowBaseOf(1));

        var kRef0 = cache.GetKeysRef(0);
        Assert.Equal(DType.Float16, kRef0.DType);
        Assert.Equal(total - rowBase, kRef0.Dim0);
        // The last position's row is the last live row of the windowed layer and row total-1 of the global layer.
        var expected = Rows(1, 100 + total - 1);
        var win = new ReadOnlySpan<Half>((void*)(kRef0.DataPointer + (nint)((long)(total - 1 - rowBase) * Stride * 2)), Stride);
        var glob = new ReadOnlySpan<Half>((void*)(cache.GetKeysRef(1).DataPointer + (nint)((long)(total - 1) * Stride * 2)), Stride);
        for (int i = 0; i < Stride; i++)
        {
            Assert.Equal((Half)expected[i], win[i]);
            Assert.Equal((Half)expected[i], glob[i]);
        }
    }
}
