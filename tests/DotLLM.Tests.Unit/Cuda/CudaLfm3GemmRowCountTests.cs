using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Is <c>CudaGemm.LinearF32</c> (the F32 projection of the CUDA LFM3 host) exact at every row count? The LFM3 chunk test found that row 0 of a forward differs by 3e-4 relative between chunks of
/// 5-13 rows and chunks of 30+ rows, so the suspect is a row-count-dependent cuBLAS kernel choice. This runs the same projection shapes the host uses at m = 1 .. 60 against a double-precision
/// reference and prints the worst relative error per m and whether row 0 is bit-identical to the m = 1 result. <b>Not run on the dev host (no GPU).</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaLfm3GemmRowCountTests
{
    private readonly ITestOutputHelper _out;
    public CudaLfm3GemmRowCountTests(ITestOutputHelper output) => _out = output;

    [SkippableTheory]
    [InlineData(64, 192)]   // conv in_proj
    [InlineData(64, 100)]   // tied head
    [InlineData(96, 64)]    // ffn down
    [InlineData(64, 4)]     // attn gate
    public unsafe void LinearF32_IsExactAtEveryRowCount(int k, int n)
    {
        Lfm3CudaEnv.SkipUnlessReady(out _);
        const int MaxM = 60;
        var rng = new Random(7);
        var x = new float[MaxM * k]; var w = new float[n * k];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2 - 1) / MathF.Sqrt(k);
        using var context = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var cublas = CudaCublasHandle.Create();
        cublas.SetStream(stream);
        CudaDriverApi.cuMemAlloc_v2(out nint dx, (nuint)(x.Length * 4)).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out nint dw, (nuint)(w.Length * 4)).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out nint dy, (nuint)(MaxM * n * 4)).ThrowOnError();
        try
        {
            fixed (float* px = x) CudaDriverApi.cuMemcpyHtoD_v2(dx, (nint)px, (nuint)(x.Length * 4)).ThrowOnError();
            fixed (float* pw = w) CudaDriverApi.cuMemcpyHtoD_v2(dw, (nint)pw, (nuint)(w.Length * 4)).ThrowOnError();
            float[] row0AtM1 = [];
            double worstOverall = 0;
            foreach (int m in new[] { 1, 2, 5, 8, 13, 16, 24, 30, 32, 48, 60 })
            {
                CudaGemm.LinearF32(cublas.Handle, dx, dw, dy, m, k, n, stream.Handle);
                stream.Synchronize();
                var y = new float[m * n];
                fixed (float* py = y) CudaDriverApi.cuMemcpyDtoH_v2((nint)py, dy, (nuint)(y.Length * 4)).ThrowOnError();
                double worst = 0;
                for (int r = 0; r < m; r++)
                    for (int o = 0; o < n; o++)
                    {
                        double acc = 0, scale = 0;
                        for (int i = 0; i < k; i++) { double t = (double)x[r * k + i] * w[o * k + i]; acc += t; scale += Math.Abs(t); }
                        worst = Math.Max(worst, Math.Abs(y[r * n + o] - acc) / Math.Max(scale, 1e-30));
                    }
                var row0 = y.AsSpan(0, n).ToArray();
                if (m == 1) row0AtM1 = row0;
                bool same = row0.AsSpan().SequenceEqual(row0AtM1);
                worstOverall = Math.Max(worstOverall, worst);
                _out.WriteLine($"k {k} n {n} m {m}: worst |err| / sum|terms| vs double {worst:E3}; row 0 bit-identical to m=1: {same}");
            }
            Assert.True(worstOverall < 1e-5, $"LinearF32 k={k} n={n} is not F32-exact at some row count: {worstOverall:E3} (TF32-class error is ~1e-3)");
        }
        finally { CudaDriverApi.cuMemFree_v2(dx); CudaDriverApi.cuMemFree_v2(dw); CudaDriverApi.cuMemFree_v2(dy); }
    }
}
