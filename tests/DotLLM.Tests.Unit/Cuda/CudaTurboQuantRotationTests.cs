using System;
using System.IO;
using System.Runtime.InteropServices;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Engine.KvCache.Codecs;
using DotLLM.Tests.Unit.Engine.KvCache;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #1892 Task 3: the CUDA Q/O rotation kernels (<c>tq_rotate_q_f16</c>, <c>tq_rotate_o_f32</c> and their <c>_dyn</c> twins)
/// against <see cref="TurboQuantCodec"/>'s <c>Rotate</c> / <c>InverseRotate</c>. Runs on framework (RTX 3060).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaTurboQuantRotationTests
{
    private readonly ITestOutputHelper _out;
    public CudaTurboQuantRotationTests(ITestOutputHelper output) => _out = output;

    private static bool IsCudaDriverPresent()
    {
        string lib = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return CudaDevice.IsAvailable();
    }

    private static string? FindPtxDir()
    {
        foreach (var dir in new[]
        {
            Path.Combine(AppContext.BaseDirectory, "ptx"),
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx"),
        })
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }

    private static nint Alloc(long bytes) { CudaDriverApi.cuMemAlloc_v2(out nint p, (nuint)bytes).ThrowOnError(); return p; }
    private static void Free(nint p) { if (p != 0) CudaDriverApi.cuMemFree_v2(p); }
    private static void Up<T>(nint dst, T[] src) where T : unmanaged
    { fixed (T* p = src) CudaDriverApi.cuMemcpyHtoD_v2(dst, (nint)p, (nuint)(src.Length * sizeof(T))).ThrowOnError(); }
    private static void Down<T>(T[] dst, nint src) where T : unmanaged
    { fixed (T* p = dst) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, src, (nuint)(dst.Length * sizeof(T))).ThrowOnError(); }

    public static TheoryData<int, int, int> Geometries => new()
    {
        { 64, 3, 2 }, { 128, 8, 4 }, { 256, 2, 3 },
    };

    [SkippableTheory]
    [MemberData(nameof(Geometries))]
    public void RotateQuery_MatchesCodecRotate(int headDim, int numHeads, int rows)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptxDir!);
        Skip.IfNot(kernels.TqRotateAvailable, "turboquant_rotate.ptx not present/loaded");

        var codecK = new TurboQuantCodec(headDim, 4, TurboQuantRotationTests.Seed);
        float[] signs = codecK.RotationSigns.ToArray();
        var rng = new Random(headDim * 31 + numHeads);
        int n = rows * numHeads * headDim;
        var q = new Half[n];
        float[] qf = TurboQuantRotationTests.Gaussian(rng, n, 3f);
        for (int i = 0; i < n; i++) { q[i] = (Half)qf[i]; qf[i] = (float)q[i]; }
        float[] expected = (float[])qf.Clone();
        for (int v = 0; v < rows * numHeads; v++) codecK.Rotate(expected.AsSpan(v * headDim, headDim));

        foreach (bool dyn in new[] { false, true })
        {
            nint dQ = 0, dSign = 0, dRows = 0;
            try
            {
                dQ = Alloc(n * sizeof(ushort)); dSign = Alloc(signs.Length * sizeof(float)); dRows = Alloc(sizeof(int));
                Up(dQ, q); Up(dSign, signs); Up(dRows, new[] { rows });
                if (dyn) kernels.LaunchTqRotateQDyn(dQ, dRows, rows + 3, numHeads, headDim, dSign, stream.Handle);
                else kernels.LaunchTqRotateQ(dQ, rows, numHeads, headDim, dSign, stream.Handle);
                stream.Synchronize();
                var got = new Half[n];
                Down(got, dQ);
                for (int i = 0; i < n; i++)
                {
                    float e = expected[i], g = (float)got[i];
                    Assert.True(MathF.Abs(e - g) <= 1e-3f * MathF.Abs(e) + 1e-3f, $"dyn={dyn} i={i}: codec={e} gpu={g}");
                }
            }
            finally { Free(dQ); Free(dSign); Free(dRows); }
        }
    }

    /// <summary>
    /// #2299: the F32 query rotation (<c>tq_rotate_q_f32</c>, the Qwen4Exp host keeps Q in F32) against <see cref="TurboQuantCodec.Rotate"/> with the K signs.
    /// Tight tolerance (the file is built without FMA, so the order of operations is the codec's), against a full-precision F32 oracle, so an F16 round
    /// trip inside the kernel (the F16 entry's behaviour) would not pass. The V-side signs are the negative control: they must NOT match.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(Geometries))]
    public void RotateQueryF32_MatchesCodecRotate_AndOnlyWithKSigns(int headDim, int numHeads, int rows)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptxDir!);
        Skip.IfNot(kernels.TqRotateQF32Available, "tq_rotate_q_f32 not present in turboquant_rotate.ptx (stale build)");

        var codecK = new TurboQuantCodec(headDim, 4, TurboQuantRotationTests.Seed);
        var codecV = new TurboQuantCodec(headDim, 4, TurboQuantRotationTests.Seed ^ TurboQuantRotationTests.VSeedXor);
        var rng = new Random(headDim * 13 + numHeads);
        int n = rows * numHeads * headDim;
        float[] q = TurboQuantRotationTests.Gaussian(rng, n, 3f);   // not representable in F16: a half round trip would show
        float[] expected = (float[])q.Clone();
        for (int v = 0; v < rows * numHeads; v++) codecK.Rotate(expected.AsSpan(v * headDim, headDim));
        float[] wrongSigns = (float[])q.Clone();
        for (int v = 0; v < rows * numHeads; v++) codecV.Rotate(wrongSigns.AsSpan(v * headDim, headDim));

        foreach (bool useK in new[] { true, false })
        {
            float[] signs = (useK ? codecK : codecV).RotationSigns.ToArray();
            nint dQ = 0, dSign = 0;
            try
            {
                // canary: a padded buffer, so a launch that covers more blocks than rows * numHeads (or writes out of its row) is caught
                int pad = 2 * numHeads * headDim;
                var init = new float[n + pad];
                Array.Copy(q, init, n);
                for (int i = n; i < init.Length; i++) init[i] = 123.5f;
                dQ = Alloc((n + pad) * sizeof(float)); dSign = Alloc(signs.Length * sizeof(float));
                Up(dQ, init); Up(dSign, signs);
                kernels.LaunchTqRotateQF32(dQ, rows, numHeads, headDim, dSign, stream.Handle);
                stream.Synchronize();
                var all = new float[n + pad];
                Down(all, dQ);
                for (int i = n; i < all.Length; i++) Assert.Equal(123.5f, all[i]);
                var got = all[..n];
                double max = 0;
                for (int i = 0; i < n; i++) max = Math.Max(max, Math.Abs(expected[i] - got[i]));
                _out.WriteLine($"d={headDim} signs={(useK ? "K" : "V")}: maxAbsDiff vs K-rotation={max:E3}");
                if (useK)
                {
                    for (int i = 0; i < n; i++)
                        Assert.True(MathF.Abs(expected[i] - got[i]) <= 1e-5f * MathF.Max(1f, MathF.Abs(expected[i])), $"i={i}: codec={expected[i]} gpu={got[i]}");
                    // a half-precision round trip (the F16 entry) would leave an error of ~1e-3 relative: the kernel must be tighter than that
                    Assert.True(max < 1e-4, $"F32 rotation is not F32-exact: max diff {max}");
                }
                else
                {
                    Assert.True(max > 0.1, "the control arm cannot fail: V-signs rotation equals K-signs rotation");
                    for (int i = 0; i < n; i++)
                        Assert.True(MathF.Abs(wrongSigns[i] - got[i]) <= 1e-5f * MathF.Max(1f, MathF.Abs(wrongSigns[i])), $"V-sign arm i={i}");
                }
            }
            finally { Free(dQ); Free(dSign); }
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Geometries))]
    public void RotateOutput_InvertsCodec(int headDim, int numHeads, int rows)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptxDir!);
        Skip.IfNot(kernels.TqRotateAvailable, "turboquant_rotate.ptx not present/loaded");

        var codecV = new TurboQuantCodec(headDim, 4, TurboQuantRotationTests.Seed ^ TurboQuantRotationTests.VSeedXor);
        float[] signs = codecV.RotationSigns.ToArray();
        var rng = new Random(headDim * 17 + rows);
        int n = rows * numHeads * headDim;
        float[] a = TurboQuantRotationTests.Gaussian(rng, n, 2f);
        float[] expected = (float[])a.Clone();
        for (int v = 0; v < rows * numHeads; v++) codecV.InverseRotate(expected.AsSpan(v * headDim, headDim));

        foreach (bool dyn in new[] { false, true })
        {
            nint dO = 0, dSign = 0, dRows = 0;
            try
            {
                dO = Alloc((n + 5 * numHeads * headDim) * sizeof(float));
                dSign = Alloc(signs.Length * sizeof(float)); dRows = Alloc(sizeof(int));
                // rows beyond *dRows carry a sentinel the dyn kernel must leave alone
                var init = new float[n + 5 * numHeads * headDim];
                Array.Copy(a, init, n);
                for (int i = n; i < init.Length; i++) init[i] = 123.5f;
                Up(dO, init); Up(dSign, signs); Up(dRows, new[] { rows });
                if (dyn) kernels.LaunchTqRotateODyn(dO, dRows, rows + 5, numHeads, headDim, dSign, stream.Handle);
                else kernels.LaunchTqRotateO(dO, rows, numHeads, headDim, dSign, stream.Handle);
                stream.Synchronize();
                var got = new float[init.Length];
                Down(got, dO);
                double max = 0;
                for (int i = 0; i < n; i++)
                {
                    max = Math.Max(max, Math.Abs(expected[i] - got[i]));
                    Assert.True(MathF.Abs(expected[i] - got[i]) <= 1e-5f * MathF.Max(1f, MathF.Abs(expected[i])),
                        $"dyn={dyn} i={i}: codec={expected[i]} gpu={got[i]}");
                }
                for (int i = n; i < init.Length; i++) Assert.Equal(123.5f, got[i]);
                _out.WriteLine($"d={headDim} dyn={dyn}: maxAbsDiff={max:E3}");
            }
            finally { Free(dO); Free(dSign); Free(dRows); }
        }
    }

    /// <summary>The dyn twin must read the row count from the device pointer at run time (graph-capture safety): shrinking it leaves later rows untouched.</summary>
    [SkippableFact]
    public void Dyn_ReadsRowCountFromDevicePointer()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptxDir!);
        Skip.IfNot(kernels.TqRotateAvailable, "turboquant_rotate.ptx not present/loaded");

        const int hd = 128, heads = 2, maxRows = 4;
        var codec = new TurboQuantCodec(hd, 4, TurboQuantRotationTests.Seed ^ TurboQuantRotationTests.VSeedXor);
        float[] signs = codec.RotationSigns.ToArray();
        float[] a = TurboQuantRotationTests.Gaussian(new Random(5), maxRows * heads * hd, 1f);
        nint dO = Alloc(a.Length * sizeof(float)), dSign = Alloc(signs.Length * sizeof(float)), dRows = Alloc(sizeof(int));
        try
        {
            Up(dO, a); Up(dSign, signs); Up(dRows, new[] { 1 });
            kernels.LaunchTqRotateODyn(dO, dRows, maxRows, heads, hd, dSign, stream.Handle);
            stream.Synchronize();
            var got = new float[a.Length];
            Down(got, dO);
            int rotated = heads * hd;
            Assert.True(TurboQuantRotationTests.MaxAbsDiff(a[..rotated], got[..rotated]) > 0.1f, "row 0 was not rotated");
            for (int i = rotated; i < a.Length; i++) Assert.Equal(a[i], got[i]);
        }
        finally { Free(dO); Free(dSign); Free(dRows); }
    }

    // CheckTqRotate: the kernels serve a power-of-two head dim up to 256 (one thread per coordinate, 256 threads). 96 is not a power of
    // two and 512 is above the block width; both must throw before any launch (the device pointers are never touched).
    [SkippableTheory]
    [InlineData(96)]
    [InlineData(512)]
    [InlineData(0)]
    public void UnsupportedHeadDim_IsRejectedBeforeLaunch(int headDim)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");
        using var ctx = CudaContext.Create(0);
        using var kernels = new CudaKernels(ptxDir!);
        Skip.IfNot(kernels.TqRotateAvailable && kernels.TqRotateOF16Available, "turboquant_rotate.ptx not present/loaded");

        Assert.Throws<ArgumentException>(() => kernels.LaunchTqRotateQ(0, 2, 3, headDim, 0, 0));
        Assert.Throws<ArgumentException>(() => kernels.LaunchTqRotateO(0, 2, 3, headDim, 0, 0));
        Assert.Throws<ArgumentException>(() => kernels.LaunchTqRotateOF16(0, 2, 3, headDim, 0, 0));
        Skip.IfNot(kernels.TqRotateQF32Available, "tq_rotate_q_f32 not present in turboquant_rotate.ptx (stale build)");
        Assert.Throws<ArgumentException>(() => kernels.LaunchTqRotateQF32(0, 2, 3, headDim, 0, 0));
        Assert.Throws<ArgumentException>(() => kernels.LaunchTqRotateQDyn(0, 0, 2, 3, headDim, 0, 0));
        Assert.Throws<ArgumentException>(() => kernels.LaunchTqRotateODyn(0, 0, 2, 3, headDim, 0, 0));
    }

    // The Dyn clamp, documented on LaunchTqRotateQDyn: a live row count above maxRows leaves the rows past maxRows unrotated.
    [SkippableFact]
    public void DynLiveCountAboveMaxRows_IsClampedToMaxRows()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir == null, "PTX files not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptxDir!);
        Skip.IfNot(kernels.TqRotateAvailable, "turboquant_rotate.ptx not present/loaded");

        const int headDim = 64, numHeads = 2, maxRows = 2, liveRows = 4;
        var codecK = new TurboQuantCodec(headDim, 4, TurboQuantRotationTests.Seed);
        float[] signs = codecK.RotationSigns.ToArray();
        int n = liveRows * numHeads * headDim;
        var q = new Half[n];
        for (int i = 0; i < n; i++) q[i] = (Half)(1f + (i % 7));
        nint dQ = Alloc((long)n * 2), dS = Alloc(signs.Length * 4), dR = Alloc(4);
        try
        {
            Up(dQ, q); Up(dS, signs); Up(dR, new[] { liveRows });
            kernels.LaunchTqRotateQDyn(dQ, dR, maxRows, numHeads, headDim, dS, stream.Handle);
            stream.Synchronize();
            var got = new Half[n];
            Down(got, dQ);
            int rowLen = numHeads * headDim;
            Assert.NotEqual(q[0], got[0]);                                            // row 0 rotated
            Assert.NotEqual(q[(maxRows - 1) * rowLen], got[(maxRows - 1) * rowLen]);  // last row inside the clamp rotated
            for (int i = maxRows * rowLen; i < n; i++) Assert.Equal(q[i], got[i]);    // rows past maxRows untouched
        }
        finally { Free(dQ); Free(dS); Free(dR); }
    }
}
