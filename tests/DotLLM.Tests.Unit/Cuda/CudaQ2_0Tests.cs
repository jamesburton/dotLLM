using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Upstream ggml Q2_0 on CUDA (#2074): the F16 dequant (<c>dequant_q2_0_f16</c>) and the packed 1..8-column GEMV (<c>q2_0_gemv_f32io</c>)
/// against the CPU dequantiser over RANDOM blocks (all four codes - real Bonsai 2.5 tensors never carry code 3). Skipped without a CUDA GPU;
/// as of this PR neither box with an NVIDIA GPU (framework's eGPU is absent, T5500 is offline) could run it, so the kernels are build-verified only.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQ2_0Tests
{
    private static byte[] RandomBlocks(int rows, int k, int seed)
    {
        var rng = new Random(seed);
        byte[] w = new byte[(long)rows * (k / 64) * 18];
        for (int b = 0; b < rows * (k / 64); b++)
        {
            BitConverter.TryWriteBytes(w.AsSpan(b * 18, 2), (Half)(0.001f + rng.NextSingle() * 0.01f));
            rng.NextBytes(w.AsSpan(b * 18 + 2, 16));
        }
        return w;
    }

    private static float[] CpuDequant(byte[] w, int rows, int k)
    {
        float[] wf = new float[(long)rows * k];
        fixed (byte* p = w)
            for (int r = 0; r < rows; r++)
                Dequantize.ToFloat32((nint)(p + (long)r * (k / 64) * 18), k, QuantizationType.Q2_0, wf.AsSpan(r * k, k));
        return wf;
    }

    [SkippableFact]
    public void Dequant_MatchesCpu()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        const int rows = 5, k = 192;
        var w = RandomBlocks(rows, k, 3);
        var expected = CpuDequant(w, rows, k);
        using var context = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ResolvePtxDir());
        nint dSrc = 0, dDst = 0;
        try
        {
            CudaDriverApi.cuMemAlloc_v2(out dSrc, (nuint)w.Length).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out dDst, (nuint)(rows * k * sizeof(ushort))).ThrowOnError();
            fixed (byte* p = w) CudaDriverApi.cuMemcpyHtoD_v2(dSrc, (nint)p, (nuint)w.Length).ThrowOnError();
            kernels.LaunchDequantToF16(dSrc, QuantizationType.Q2_0, dDst, rows * k, stream.Handle);
            stream.Synchronize();
            ushort[] f16 = new ushort[rows * k];
            fixed (ushort* p = f16) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, dDst, (nuint)(rows * k * sizeof(ushort))).ThrowOnError();
            for (int i = 0; i < f16.Length; i++)
                Assert.Equal(expected[i], (float)BitConverter.UInt16BitsToHalf(f16[i]), 3);   // d*{-1,0,1,2} is exact in F16
        }
        finally { if (dSrc != 0) CudaDriverApi.cuMemFree_v2(dSrc); if (dDst != 0) CudaDriverApi.cuMemFree_v2(dDst); }
    }

    [SkippableTheory]
    [InlineData(1, 64, 1)]
    [InlineData(37, 640, 1)]
    [InlineData(37, 640, 3)]
    [InlineData(70, 5120, 8)]
    public void Gemv_MatchesCpu(int n, int k, int cols)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        var w = RandomBlocks(n, k, 5 + n + k);
        var wf = CpuDequant(w, n, k);
        var rng = new Random(9);
        float[] x = new float[cols * k];
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextSingle() * 2f - 1f;
        using var context = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ResolvePtxDir());
        nint dW = 0, dX = 0, dY = 0;
        try
        {
            CudaDriverApi.cuMemAlloc_v2(out dW, (nuint)w.Length).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out dX, (nuint)(x.Length * sizeof(float))).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out dY, (nuint)(cols * n * sizeof(float))).ThrowOnError();
            fixed (byte* p = w) CudaDriverApi.cuMemcpyHtoD_v2(dW, (nint)p, (nuint)w.Length).ThrowOnError();
            fixed (float* p = x) CudaDriverApi.cuMemcpyHtoD_v2(dX, (nint)p, (nuint)(x.Length * sizeof(float))).ThrowOnError();
            kernels.LaunchQ2_0GemvF32(dW, dX, dY, n, k, cols, stream.Handle);
            stream.Synchronize();
            float[] y = new float[cols * n];
            fixed (float* p = y) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, dY, (nuint)(y.Length * sizeof(float))).ThrowOnError();
            for (int c = 0; c < cols; c++)
                for (int r = 0; r < n; r++)
                {
                    double e = 0;
                    for (int j = 0; j < k; j++) e += (double)wf[r * k + j] * x[c * k + j];
                    Assert.True(Math.Abs(y[c * n + r] - e) <= 1e-3 + 1e-4 * Math.Abs(e), $"col {c} row {r}: {y[c * n + r]} vs {e}");
                }
        }
        finally { if (dW != 0) CudaDriverApi.cuMemFree_v2(dW); if (dX != 0) CudaDriverApi.cuMemFree_v2(dX); if (dY != 0) CudaDriverApi.cuMemFree_v2(dY); }
    }

    // ───────────────────────── in-place prefill GEMM (#2079) ─────────────────────────

    /// <summary>Shapes (columns, n, k): odd/ragged rows and columns, odd and even Q2_0 block counts (k = 64, 192, 640 are not multiples of 128), and Bonsai widths.</summary>
    public static TheoryData<int, int, int> MmqShapes() => new()
    {
        { 9, 1, 64 },        // one block, one row, just past the GEMV range
        { 9, 37, 192 },      // odd block count (3)
        { 13, 129, 640 },
        { 16, 257, 5120 },   // widest narrow-tile column count
        { 17, 129, 576 },    // first wide-tile width; 9 blocks
        { 37, 257, 5120 },
        { 65, 70, 640 },     // one past the mma tile's 64 columns
        { 100, 37, 17408 },  // Bonsai FFN width
    };

    /// <summary>
    /// The in-place MMQ (dp4a tiles bn16/bn32 and, on sm_80+, the int8 tensor-core tile) against (A) an exact integer reference over the GPU's own
    /// int8 activations, (C) the CPU W2A8 path (CPU Q8_0 quantizer + <c>VecDotQ2_0Q8_0Scalar</c>) on the raw float activations, and each other: the three
    /// tiles run the same per-output fmaf chain, so they must be bit-identical. Random blocks carry all four codes (real Bonsai tensors never carry 3).
    /// Tolerance 2e-6 * sqrt(K/64) * sum|term| (float accumulation error grows as sqrt(blocks)); a dropped block moves an output by ~sum|term|/blocks.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(MmqShapes))]
    public void Mmq_MatchesReferences(int columns, int n, int k)
    {
        string ptxDir = CudaPQ2_0MmqDp4aTests.SkipUnlessMmqKernel();
        var w = RandomBlocks(n, k, 77 + n + k);
        var rng = new Random(31 + columns + k);
        float[] x = CudaPQ2_0GemvDp4aTests.RealisticActivations(rng, columns * k);

        using var context = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptxDir);
        Assert.True(kernels.HasQ2_0Mmq, kernels.Q2_0MmqUnavailableReason);
        nint s = stream.Handle;
        int blocks32 = columns * k / 32;
        nint dW = CudaPQ2_0MmqDp4aTests.Alloc(w.Length), dX = CudaPQ2_0MmqDp4aTests.Alloc((long)x.Length * 4);
        nint dQ = CudaPQ2_0MmqDp4aTests.Alloc(x.Length), dM = CudaPQ2_0MmqDp4aTests.Alloc((long)blocks32 * CudaKernels.Pq2_0Dp4aMetaBytesPerBlock);
        nint dY = CudaPQ2_0MmqDp4aTests.Alloc((long)columns * n * 4);
        try
        {
            fixed (byte* p = w) CudaDriverApi.cuMemcpyHtoD_v2(dW, (nint)p, (nuint)w.Length).ThrowOnError();
            fixed (float* p = x) CudaDriverApi.cuMemcpyHtoD_v2(dX, (nint)p, (nuint)((long)x.Length * 4)).ThrowOnError();
            kernels.LaunchPQ2_0Dp4aQuantizeX(dX, dQ, dM, x.Length, s);

            var tiles = new List<int> { CudaKernels.Pq2_0MmqTileColumnsNarrow, CudaKernels.Pq2_0MmqTileColumnsWide };
            if (kernels.HasQ2_0MmqMma) tiles.Add(CudaKernels.Q2_0MmqTileColumnsMma);
            var outs = new List<float[]>();
            foreach (int tile in tiles)
            {
                CudaDriverApi.cuMemsetD8_v2(dY, 0xFF, (nuint)((long)columns * n * 4)).ThrowOnError();   // NaN-fill: an unwritten output cannot pass
                kernels.LaunchQ2_0Mmq(dW, dQ, dM, dY, n, k, columns, tile, s);
                stream.Synchronize();
                outs.Add(CudaPQ2_0MmqDp4aTests.Download<float>(dY, (long)columns * n));
            }
            (sbyte[] q, float[] d) = CudaPQ2_0MmqDp4aTests.DownloadQuant(dQ, dM, x.Length);
            var wf = CpuDequant(w, n, k);
            int bpr = k / 64;
            double tolScale = 2e-6 * Math.Sqrt(bpr);

            // CPU W2A8 on the raw activations
            float[] cpu = new float[(long)columns * n];
            byte[] q8 = new byte[(long)columns * (k / 32) * 34];
            fixed (float* px = x) fixed (byte* pq = q8) fixed (byte* pw = w)
            {
                for (int c = 0; c < columns; c++)
                    MatMul.QuantizeF32ToQ8_0(px + (long)c * k, pq + (long)c * (k / 32) * 34, k);
                for (int c = 0; c < columns; c++)
                    for (int r = 0; r < n; r++)
                        cpu[(long)c * n + r] = MatMul.VecDotQ2_0Q8_0Scalar(pw + (long)r * bpr * 18, pq + (long)c * (k / 32) * 34, bpr);
            }

            for (int c = 0; c < columns; c++)
                for (int r = 0; r < n; r++)
                {
                    double acc = 0, abs = 0, absWx = 0;
                    for (int b = 0; b < k / 32; b++)
                    {
                        float dw = (float)BitConverter.UInt16BitsToHalf((ushort)(w[(r * bpr + b / 2) * 18] | (w[(r * bpr + b / 2) * 18 + 1] << 8)));
                        int isum = 0;
                        for (int i = 0; i < 32; i++)
                        {
                            int j = (b % 2) * 32 + i;
                            int code = (w[(r * bpr + b / 2) * 18 + 2 + j / 4] >> (2 * (j % 4))) & 3;
                            isum += (code - 1) * q[(long)c * k + b * 32 + i];
                            absWx += Math.Abs((double)wf[r * k + b * 32 + i] * x[(long)c * k + b * 32 + i]);
                        }
                        double term = (double)isum * (float)(d[(long)c * (k / 32) + b] * dw);
                        acc += term; abs += Math.Abs(term);
                    }
                    for (int t = 0; t < tiles.Count; t++)
                    {
                        double got = outs[t][(long)c * n + r];
                        Assert.True(Math.Abs(acc - got) <= tolScale * abs + 1e-6,
                            $"S={columns} n={n} k={k} tile {tiles[t]} col {c} row {r}: {got:R} vs exact-integer {acc:R}");
                        if (t > 0)
                            Assert.True(BitConverter.SingleToInt32Bits(outs[t][(long)c * n + r]) == BitConverter.SingleToInt32Bits(outs[0][(long)c * n + r]),
                                $"S={columns} n={n} k={k}: tile {tiles[t]} differs bitwise from tile {tiles[0]} at col {c} row {r}");
                    }
                    Assert.True(Math.Abs(cpu[(long)c * n + r] - outs[0][(long)c * n + r]) <= 1e-5 * absWx + 1e-6,
                        $"S={columns} n={n} k={k} col {c} row {r}: GPU {outs[0][(long)c * n + r]:R} vs CPU W2A8 {cpu[(long)c * n + r]:R} (sum|wx| {absWx:E3})");
                }
        }
        finally { foreach (nint p in new[] { dW, dX, dQ, dM, dY }) if (p != 0) CudaDriverApi.cuMemFree_v2(p); }
    }

    private static string ResolvePtxDir()
    {
        string? envDir = Environment.GetEnvironmentVariable("DOTLLM_PTX_DIR");
        if (envDir is not null && Directory.Exists(envDir)) return envDir;
        string root = Path.GetDirectoryName(typeof(CudaQ2_0Tests).Assembly.Location)!;
        while (root.Length > 3 && !File.Exists(Path.Combine(root, "dotLLM.slnx"))) root = Path.GetDirectoryName(root)!;
        return Path.Combine(root, "native", "ptx");
    }
}
