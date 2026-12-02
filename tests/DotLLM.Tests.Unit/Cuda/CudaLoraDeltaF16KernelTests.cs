using System.Runtime.InteropServices;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Kernel-level parity for the fused F16-factor LoRA delta (<see cref="CudaKernels.LaunchLoraDeltaF16"/>, issue #2110) against a double-precision CPU
/// reference over the SAME F16-rounded factors. The tolerance scales with the reduction length: an F32 sum of K terms is off by at most ~sqrt(K) * 2^-24 *
/// sum|terms| in practice, so the bound is built from the per-element magnitude, not a fixed epsilon. Includes the scale and rank mutant controls, determinism,
/// and a stream-captured (graph) launch that must equal the eager launch bit for bit.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaLoraDeltaF16KernelTests
{
    private readonly ITestOutputHelper _out;
    public CudaLoraDeltaF16KernelTests(ITestOutputHelper output) => _out = output;

    private static bool IsCudaDriverPresent()
    {
        string lib = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return CudaDevice.IsAvailable();
    }

    private static string? FindPtxDir()
    {
        foreach (var dir in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && File.Exists(Path.Combine(full, "lora_delta_f16.ptx"))) return full;
        }
        return null;
    }

    private sealed class Case
    {
        public int Rows, In, Out, Rank;
        public float Scale;
        public float[] X = null!, Y0 = null!;
        public Half[] A = null!, B = null!;
    }

    private static Case Make(int rows, int inDim, int outDim, int rank, float scale, int seed)
    {
        var rng = new Random(seed);
        float R() => (float)(rng.NextDouble() * 2 - 1);
        var c = new Case { Rows = rows, In = inDim, Out = outDim, Rank = rank, Scale = scale };
        c.X = Enumerable.Range(0, rows * inDim).Select(_ => R()).ToArray();
        c.Y0 = Enumerable.Range(0, rows * outDim).Select(_ => R()).ToArray();
        c.B = Enumerable.Range(0, rank * inDim).Select(_ => (Half)(R() * 0.5f)).ToArray();
        c.A = Enumerable.Range(0, outDim * rank).Select(_ => (Half)(R() * 0.5f)).ToArray();
        return c;
    }

    /// <summary>Double reference of <c>y0 + scale * A (B x)</c> and the per-element magnitude bound <c>|scale| sum_r |A| sum_k |B||x|</c>.</summary>
    private static (double[] Y, double[] Mag) Reference(Case c)
    {
        var y = new double[c.Rows * c.Out];
        var mag = new double[c.Rows * c.Out];
        var tmp = new double[c.Rank];
        var tmpMag = new double[c.Rank];
        for (int t = 0; t < c.Rows; t++)
        {
            for (int r = 0; r < c.Rank; r++)
            {
                double s = 0, sm = 0;
                for (int k = 0; k < c.In; k++)
                {
                    double p = (double)(float)c.B[r * c.In + k] * c.X[t * c.In + k];
                    s += p; sm += Math.Abs(p);
                }
                tmp[r] = s; tmpMag[r] = sm;
            }
            for (int m = 0; m < c.Out; m++)
            {
                double d = 0, dm = 0;
                for (int r = 0; r < c.Rank; r++)
                {
                    double a = (float)c.A[m * c.Rank + r];
                    d += a * tmp[r]; dm += Math.Abs(a) * tmpMag[r];
                }
                y[t * c.Out + m] = c.Y0[t * c.Out + m] + c.Scale * d;
                mag[t * c.Out + m] = Math.Abs(c.Scale) * dm;
            }
        }
        return (y, mag);
    }

    private static nint Upload<T>(T[] data) where T : unmanaged
    {
        nuint bytes = (nuint)((long)data.Length * sizeof(T));
        CudaDriverApi.cuMemAlloc_v2(out nint d, Math.Max(bytes, 4)).ThrowOnError();
        fixed (T* p = data) CudaDriverApi.cuMemcpyHtoD_v2(d, (nint)p, bytes).ThrowOnError();
        return d;
    }

    private static float[] Download(nint d, int n)
    {
        var o = new float[n];
        fixed (float* p = o) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, d, (nuint)((long)n * sizeof(float))).ThrowOnError();
        return o;
    }

    /// <summary>Runs the kernel on a fresh copy of y0; <paramref name="viaGraph"/> captures the two launches into a graph and replays it.</summary>
    private static float[] Run(CudaKernels k, CudaStream stream, Case c, float scale, int rankA = -1, bool viaGraph = false)
    {
        nint dx = Upload(c.X), dy = Upload(c.Y0), da = Upload(c.A), db = Upload(c.B);
        CudaDriverApi.cuMemAlloc_v2(out nint dtmp, (nuint)Math.Max(4L, (long)c.Rows * c.Rank * sizeof(float))).ThrowOnError();
        nint g = 0, exec = 0;
        try
        {
            nint s = stream.Handle;
            if (!viaGraph)
                k.LaunchLoraDeltaF16(dx, db, da, dtmp, dy, c.Rows, c.In, c.Out, c.Rank, scale, s, rankA);
            else
            {
                CudaDriverApi.cuStreamBeginCapture_v2(s, CudaDriverApi.CU_STREAM_CAPTURE_MODE_RELAXED).ThrowOnError();
                k.LaunchLoraDeltaF16(dx, db, da, dtmp, dy, c.Rows, c.In, c.Out, c.Rank, scale, s, rankA);
                CudaDriverApi.cuStreamEndCapture(s, out g).ThrowOnError();
                CudaDriverApi.cuGraphInstantiateWithFlags(out exec, g, 0).ThrowOnError();
                CudaDriverApi.cuGraphLaunch(exec, s).ThrowOnError();
            }
            stream.Synchronize();
            return Download(dy, c.Rows * c.Out);
        }
        finally
        {
            if (exec != 0) CudaDriverApi.cuGraphExecDestroy(exec);
            if (g != 0) CudaDriverApi.cuGraphDestroy(g);
            foreach (nint p in new[] { dx, dy, da, db, dtmp }) CudaDriverApi.cuMemFree_v2(p);
        }
    }

    /// <summary>Worst (error / allowed) ratio over the output; &lt;= 1 passes.</summary>
    private static double WorstRatio(Case c, float[] got, double[] want, double[] mag)
    {
        double worst = 0;
        double eps = Math.Pow(2, -24);
        double lenFactor = Math.Sqrt(c.In) + c.Rank;   // the two reductions: K = In, then K = Rank
        for (int i = 0; i < got.Length; i++)
        {
            double allowed = 4 * eps * lenFactor * mag[i] + 2 * eps * Math.Abs(want[i]) + 1e-30;
            worst = Math.Max(worst, Math.Abs(got[i] - want[i]) / allowed);
        }
        return worst;
    }

    [SkippableTheory]
    [InlineData(1, 5120, 5120, 1)]
    [InlineData(1, 5120, 17408, 1)]
    [InlineData(1, 777, 513, 4)]     // odd in/out
    [InlineData(3, 1023, 301, 16)]   // rows not a multiple of the 4-row tile
    [InlineData(5, 5120, 1024, 32)]
    [InlineData(9, 257, 129, 32)]
    [InlineData(17, 129, 1, 4)]      // out = 1, partial last tile
    [InlineData(4, 100, 70, 64)]     // above rank 32: the kernel has no rank limit
    [InlineData(2, 1, 1, 1)]
    public void FusedKernel_MatchesDoubleReference_WithinLengthScaledBound(int rows, int inDim, int outDim, int rank)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "lora_delta_f16.ptx not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaF16, "lora_delta_f16 not loaded");
        var c = Make(rows, inDim, outDim, rank, 0.7f, 17 + rows * 31 + rank);
        var (want, mag) = Reference(c);
        var got = Run(k, stream, c, c.Scale);
        double ratio = WorstRatio(c, got, want, mag);
        _out.WriteLine($"rows={rows} in={inDim} out={outDim} rank={rank}: worst error/allowed = {ratio:F3}");
        Assert.True(ratio <= 1.0, $"error {ratio:F2}x over the length-scaled bound");

        // Controls: the same check must reject a dropped scale and a rank loop that stops one short (the test can fail).
        if (rank > 1)
        {
            var noScale = Run(k, stream, c, 1f);
            var shortRank = Run(k, stream, c, c.Scale, rankA: rank - 1);
            Assert.True(WorstRatio(c, noScale, want, mag) > 1.0, "scale-dropped mutant was not detected");
            Assert.True(WorstRatio(c, shortRank, want, mag) > 1.0, "rank-off-by-one mutant was not detected");
        }

        // Determinism, and a graph replay of the launch equals the eager launch bit for bit.
        Assert.True(got.AsSpan().SequenceEqual(Run(k, stream, c, c.Scale)), "two eager launches differ");
        Assert.True(got.AsSpan().SequenceEqual(Run(k, stream, c, c.Scale, viaGraph: true)), "graph replay differs from the eager launch");
    }

    [SkippableFact]
    public void FusedKernel_AccumulatesOntoExistingY_WithNegativeScale()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "lora_delta_f16.ptx not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaF16, "lora_delta_f16 not loaded");
        var c = Make(6, 300, 200, 8, -1.5f, 5);
        var (want, mag) = Reference(c);
        var got = Run(k, stream, c, c.Scale);
        Assert.True(WorstRatio(c, got, want, mag) <= 1.0);
        Assert.False(got.AsSpan().SequenceEqual(c.Y0), "the delta must change y (control)");
    }
}
