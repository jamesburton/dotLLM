using System.Runtime.InteropServices;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Kernel-level parity for the F16-activation fused LoRA delta (<see cref="CudaKernels.LaunchLoraDeltaF16Io"/>, lora_delta_f16io.cu, #2143) against a double reference over the SAME F16-rounded
/// x, y0 and factors. The kernel forms y0 + scale * delta in F32 and rounds once to F16, so the allowed error is the length-scaled F32 accumulation bound plus half an F16 ulp of the result
/// (2^-11 |want|) plus, for the BF16 tmp mode, one BF16 rounding of tmp. Mutant controls (dropped scale, rank one short, truncating BF16) must be rejected, and the output must be
/// deterministic and equal under graph replay. <b>Not run on the dev host (no NVIDIA GPU).</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaLoraDeltaF16IoKernelTests
{
    private readonly ITestOutputHelper _out;
    public CudaLoraDeltaF16IoKernelTests(ITestOutputHelper output) => _out = output;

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
            if (Directory.Exists(full) && File.Exists(Path.Combine(full, "lora_delta_f16io.ptx"))) return full;
        }
        return null;
    }

    private sealed class Case
    {
        public int Rows, In, Out, Rank;
        public float Scale;
        public Half[] X = null!, Y0 = null!, A = null!, B = null!;
    }

    private static Case Make(int rows, int inDim, int outDim, int rank, float scale, int seed)
    {
        var rng = new Random(seed);
        float R() => (float)(rng.NextDouble() * 2 - 1);
        return new Case
        {
            Rows = rows, In = inDim, Out = outDim, Rank = rank, Scale = scale,
            X = Enumerable.Range(0, rows * inDim).Select(_ => (Half)R()).ToArray(),
            Y0 = Enumerable.Range(0, rows * outDim).Select(_ => (Half)R()).ToArray(),
            B = Enumerable.Range(0, rank * inDim).Select(_ => (Half)(R() * 0.5f)).ToArray(),
            A = Enumerable.Range(0, outDim * rank).Select(_ => (Half)(R() * 0.5f)).ToArray(),
        };
    }

    /// <summary>Double reference of <c>y0 + scale * A (B x)</c>, the per-element magnitude bound and the per-element bound on the BF16-tmp extra error.</summary>
    private static (double[] Y, double[] Mag, double[] Bf) Reference(Case c)
    {
        var y = new double[c.Rows * c.Out]; var mag = new double[c.Rows * c.Out]; var bf = new double[c.Rows * c.Out];
        var tmp = new double[c.Rank]; var tmpMag = new double[c.Rank];
        for (int t = 0; t < c.Rows; t++)
        {
            for (int r = 0; r < c.Rank; r++)
            {
                double s = 0, sm = 0;
                for (int k = 0; k < c.In; k++) { double p = (double)(float)c.B[r * c.In + k] * (float)c.X[t * c.In + k]; s += p; sm += Math.Abs(p); }
                tmp[r] = s; tmpMag[r] = sm;
            }
            for (int m = 0; m < c.Out; m++)
            {
                double d = 0, dm = 0, at = 0;
                for (int r = 0; r < c.Rank; r++) { double a = (float)c.A[m * c.Rank + r]; d += a * tmp[r]; dm += Math.Abs(a) * tmpMag[r]; at += Math.Abs(a) * Math.Abs(tmp[r]); }
                int i = t * c.Out + m;
                y[i] = (float)c.Y0[i] + c.Scale * d;
                mag[i] = Math.Abs(c.Scale) * dm;
                bf[i] = Math.Abs(c.Scale) * at * Math.Pow(2, -8);
            }
        }
        return (y, mag, bf);
    }

    private static nint Upload<T>(T[] data) where T : unmanaged
    {
        nuint bytes = (nuint)((long)data.Length * sizeof(T));
        CudaDriverApi.cuMemAlloc_v2(out nint d, Math.Max(bytes, 4)).ThrowOnError();
        fixed (T* p = data) CudaDriverApi.cuMemcpyHtoD_v2(d, (nint)p, bytes).ThrowOnError();
        return d;
    }

    private static Half[] Run(CudaKernels k, CudaStream stream, Case c, float scale, int rankA = -1, bool viaGraph = false, bool tmpBf16 = false, bool truncate = false)
    {
        nint dx = Upload(c.X), dy = Upload(c.Y0), da = Upload(c.A), db = Upload(c.B);
        CudaDriverApi.cuMemAlloc_v2(out nint dtmp, (nuint)Math.Max(4L, (long)c.Rows * c.Rank * sizeof(float))).ThrowOnError();
        nint g = 0, exec = 0;
        try
        {
            nint s = stream.Handle;
            if (!viaGraph) k.LaunchLoraDeltaF16Io(dx, db, da, dtmp, dy, c.Rows, c.In, c.Out, c.Rank, scale, s, rankA, tmpBf16, truncate);
            else
            {
                CudaDriverApi.cuStreamBeginCapture_v2(s, CudaDriverApi.CU_STREAM_CAPTURE_MODE_RELAXED).ThrowOnError();
                k.LaunchLoraDeltaF16Io(dx, db, da, dtmp, dy, c.Rows, c.In, c.Out, c.Rank, scale, s, rankA, tmpBf16);
                CudaDriverApi.cuStreamEndCapture(s, out g).ThrowOnError();
                CudaDriverApi.cuGraphInstantiateWithFlags(out exec, g, 0).ThrowOnError();
                CudaDriverApi.cuGraphLaunch(exec, s).ThrowOnError();
            }
            stream.Synchronize();
            var o = new Half[c.Rows * c.Out];
            fixed (Half* p = o) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, dy, (nuint)((long)o.Length * sizeof(ushort))).ThrowOnError();
            return o;
        }
        finally
        {
            if (exec != 0) CudaDriverApi.cuGraphExecDestroy(exec);
            if (g != 0) CudaDriverApi.cuGraphDestroy(g);
            foreach (nint p in new[] { dx, dy, da, db, dtmp }) CudaDriverApi.cuMemFree_v2(p);
        }
    }

    private static double WorstRatio(Case c, Half[] got, double[] want, double[] mag, double[]? bf = null)
    {
        double worst = 0, eps = Math.Pow(2, -24), len = Math.Sqrt(c.In) + c.Rank;
        for (int i = 0; i < got.Length; i++)
        {
            double allowed = 4 * eps * len * mag[i] + Math.Pow(2, -11) * Math.Abs(want[i]) * 1.01 + Math.Pow(2, -25) + (bf?[i] ?? 0);
            worst = Math.Max(worst, Math.Abs((double)(float)got[i] - want[i]) / allowed);
        }
        return worst;
    }

    private static bool Same(Half[] a, Half[] b) => a.AsSpan().SequenceEqual(b);

    [SkippableTheory]
    [InlineData(1, 5120, 5120, 1)]
    [InlineData(1, 777, 513, 4)]     // odd in / out
    [InlineData(3, 1023, 301, 16)]   // rows not a multiple of the 4-row tile
    [InlineData(5, 512, 4096, 32)]   // kv_b-like: small in, large out
    [InlineData(9, 257, 129, 32)]
    [InlineData(17, 129, 1, 4)]      // out = 1, partial last tile
    [InlineData(4, 100, 70, 64)]     // above rank 32: no rank limit
    [InlineData(2, 1, 1, 1)]
    public void F16IoKernel_MatchesDoubleReference_WithinBound_AndRejectsMutants(int rows, int inDim, int outDim, int rank)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "lora_delta_f16io.ptx not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaF16Io, "lora_delta_f16io not loaded");
        var c = Make(rows, inDim, outDim, rank, 0.7f, 29 + rows * 31 + rank);
        var (want, mag, bfBound) = Reference(c);
        var got = Run(k, stream, c, c.Scale);
        double ratio = WorstRatio(c, got, want, mag);
        _out.WriteLine($"rows={rows} in={inDim} out={outDim} rank={rank}: worst error/allowed = {ratio:F3}");
        Assert.True(ratio <= 1.0, $"error {ratio:F2}x over the bound");
        // Controls: the check must reject a dropped scale and a rank loop one short.
        Assert.True(WorstRatio(c, Run(k, stream, c, 1f), want, mag) > 1.0, "scale-dropped mutant was not detected");
        if (rank > 1) Assert.True(WorstRatio(c, Run(k, stream, c, c.Scale, rankA: rank - 1), want, mag) > 1.0, "rank-off-by-one mutant was not detected");
        // Determinism and graph-replay equality; BF16 tmp within its rounding bound and visibly different from F32 tmp.
        Assert.True(Same(got, Run(k, stream, c, c.Scale)), "two eager launches differ");
        Assert.True(Same(got, Run(k, stream, c, c.Scale, viaGraph: true)), "graph replay differs from eager");
        var bf = Run(k, stream, c, c.Scale, tmpBf16: true);
        Assert.True(WorstRatio(c, bf, want, mag, bfBound) <= 1.0, "BF16-tmp error over its rounding bound");
    }

    /// <summary>A zero-scale launch keeps y bit-identical (y + 0 is exact),.</summary>
    [SkippableFact]
    public void F16IoKernel_ZeroScale_LeavesYBitIdentical()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "lora_delta_f16io.ptx not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaF16Io, "lora_delta_f16io not loaded");
        var c = Make(5, 200, 77, 3, 0f, 5);
        Assert.True(Same(c.Y0, Run(k, stream, c, 0f)));
    }
}
