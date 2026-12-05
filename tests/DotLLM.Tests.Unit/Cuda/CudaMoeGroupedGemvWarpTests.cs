using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The warp-per-row grouped decode GEMV (<c>moe_grouped_gemv_*_f32w</c>, #2239) against the CPU dequantizer (<see cref="Dequantize.ToFloat32"/>, the
/// oracle's own block decode) on random blocks, per type, in both modes: one shared input row (gate / up) and one input row per expert (down). Every
/// expert has its own weights and (per-expert mode) its own input, so a wrong expert pointer or input stride is visible; random scale / min / high-bit
/// bytes make a wrong scale offset or bit position visible.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaMoeGroupedGemvWarpTests(ITestOutputHelper output)
{
    // F32 accumulation against a double reference over the same dequantized weights; the kernel factors the scale out of each lane's 8 products
    // (d*sc*sum(q x) - dmin*m*sum(x)), so its rounding differs from per-element dequant. Error is measured relative to sum |w_i x_i| of the row.
    private const double RelTol = 1e-5;

    public static IEnumerable<object[]> Cases()
    {
        foreach (var qt in new[] { QuantizationType.Q4_K, QuantizationType.Q5_K, QuantizationType.Q6_K, QuantizationType.IQ4_XS, QuantizationType.Q8_0 })
        {
            yield return [qt, 8, 512, 2048, false];   // 35B gate / up: 8 experts, I = 512 rows over hidden = 2048
            yield return [qt, 8, 2048, 512, true];    // 35B down: hidden = 2048 rows over I = 512, one SwiGLU row per expert
            yield return [qt, 3, 36, 256, true];      // a partial last block of rows (36 = 4.5 x 8) and a single super-block per row
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void Warp_MatchesCpuDequantReference(QuantizationType qt, int kActive, int M, int K, bool perExpertInput)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptx);
        Skip.IfNot(kernels.HasMoeGroupedGemvWarp(qt), $"moe_grouped_gemv_warp.ptx has no {qt} entry");

        var rng = new Random(2239 ^ (int)qt * 131 ^ M * 7 ^ K);
        long rowBytes = Dequantize.RowByteSize(K, qt), expertBytes = M * rowBytes;
        var w = new byte[kActive][];
        for (int e = 0; e < kActive; e++) w[e] = RandomBlocks(rng, qt, M, K);
        int xRows = perExpertInput ? kActive : 1;
        var x = new float[xRows * K];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1) * (i % 7 == 0 ? 3f : 1f);

        var y = new float[kActive * M];
        nint dX = 0, dY = 0, dPtrs = 0;
        var dW = new nint[kActive];
        try
        {
            CudaDriverApi.cuMemAlloc_v2(out dX, (nuint)(x.Length * 4)).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out dY, (nuint)(y.Length * 4)).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out dPtrs, (nuint)(kActive * 8)).ThrowOnError();
            fixed (float* p = x) CudaDriverApi.cuMemcpyHtoD_v2(dX, (nint)p, (nuint)(x.Length * 4)).ThrowOnError();
            var ptrs = new long[kActive];
            for (int e = 0; e < kActive; e++)
            {
                CudaDriverApi.cuMemAlloc_v2(out dW[e], (nuint)expertBytes).ThrowOnError();
                fixed (byte* p = w[e]) CudaDriverApi.cuMemcpyHtoD_v2(dW[e], (nint)p, (nuint)expertBytes).ThrowOnError();
                ptrs[e] = dW[e];
            }
            fixed (long* p = ptrs) CudaDriverApi.cuMemcpyHtoD_v2(dPtrs, (nint)p, (nuint)(kActive * 8)).ThrowOnError();
            CudaDriverApi.cuMemsetD8_v2(dY, 0xFF, (nuint)(y.Length * 4)).ThrowOnError();   // NaN: a row the kernel skips cannot pass

            kernels.LaunchMoeGroupedGemvWarp(dX, perExpertInput ? K : 0, dPtrs, dY, qt, M, K, kActive, stream.Handle);
            stream.Synchronize();
            fixed (float* p = y) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, dY, (nuint)(y.Length * 4)).ThrowOnError();
        }
        finally
        {
            if (dX != 0) CudaDriverApi.cuMemFree_v2(dX);
            if (dY != 0) CudaDriverApi.cuMemFree_v2(dY);
            if (dPtrs != 0) CudaDriverApi.cuMemFree_v2(dPtrs);
            foreach (nint p in dW) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        }

        double worst = 0;
        var deq = new float[(long)M * K];
        for (int e = 0; e < kActive; e++)
        {
            fixed (byte* p = w[e]) Dequantize.ToFloat32((nint)p, (long)M * K, qt, deq);
            int xo = perExpertInput ? e * K : 0;
            for (int m = 0; m < M; m++)
            {
                double dot = 0, mag = 0;
                for (int k = 0; k < K; k++)
                {
                    double t = (double)deq[(long)m * K + k] * x[xo + k];
                    dot += t; mag += Math.Abs(t);
                }
                double err = Math.Abs(y[e * M + m] - dot) / Math.Max(mag, 1e-30);
                Assert.False(double.IsNaN(y[e * M + m]), $"{qt} expert {e} row {m}: not written");
                worst = Math.Max(worst, err);
                Assert.True(err < RelTol, $"{qt} expert {e} row {m}: {y[e * M + m]} vs reference {dot} (|err| / sum|w x| = {err:E2})");
            }
        }
        output.WriteLine($"{qt} kActive={kActive} M={M} K={K} perExpertInput={perExpertInput}: worst |err| / sum|w x| = {worst:E2}");
    }

    /// <summary>Random blocks of <paramref name="qt"/> with realistic fp16 scales (every other byte random, so all scale / min / high bits vary).</summary>
    internal static byte[] RandomBlocks(Random rng, QuantizationType qt, int rows, int k)
    {
        long rowBytes = Dequantize.RowByteSize(k, qt);
        var b = new byte[rows * rowBytes];
        rng.NextBytes(b);
        int blockBytes = qt == QuantizationType.Q8_0 ? 34 : (int)Dequantize.RowByteSize(256, qt);
        for (long o = 0; o < b.Length; o += blockBytes)
        {
            void SetHalf(int at, double v) => BitConverter.TryWriteBytes(b.AsSpan((int)(o + at), 2), (Half)v);
            switch (qt)
            {
                case QuantizationType.Q4_K:
                case QuantizationType.Q5_K:
                    SetHalf(0, rng.NextDouble() * 0.02 + 0.002); SetHalf(2, rng.NextDouble() * 0.02); break;
                case QuantizationType.Q6_K:
                    SetHalf(208, rng.NextDouble() * 0.002 + 0.0005); break;
                case QuantizationType.IQ4_XS:
                    SetHalf(0, (rng.NextDouble() - 0.5) * 0.004); break;
                case QuantizationType.Q8_0:
                    SetHalf(0, rng.NextDouble() * 0.01 + 0.001); break;
            }
        }
        return b;
    }
}
