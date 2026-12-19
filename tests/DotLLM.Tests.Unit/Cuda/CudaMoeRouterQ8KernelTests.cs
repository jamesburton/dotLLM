using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2239: <c>moe_router_q8_0_f32in</c> (Q8_0 router, F32 activations, F32 accumulate) against a double-precision reference built from the same Q8_0 bytes, for a
/// 1-token launch (decode) and a multi-token launch (prefill, blockIdx.y = token). The control arms prove the bound can fail: the same weights with a wrong
/// block scale, and the F32 router, both differ from the reference by far more than the tolerance on this data.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaMoeRouterQ8KernelTests
{
    private readonly ITestOutputHelper _out;
    public CudaMoeRouterQ8KernelTests(ITestOutputHelper output) => _out = output;

    private static string? FindPtxDir()
    {
        foreach (var dir in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }

    private static float[] Gaussian(int n, int seed, double std)
    {
        var rng = new Random(seed); var r = new float[n];
        for (int i = 0; i < n; i++) r[i] = (float)(std * Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
        return r;
    }

    [SkippableTheory]
    [InlineData(1, 256, 2048)]
    [InlineData(7, 256, 2048)]
    [InlineData(33, 64, 512)]
    public void Q8Router_MatchesDoubleReference_AndControlsFail(int tokens, int experts, int hidden)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        string? ptx = FindPtxDir(); Skip.If(ptx is null, "PTX files not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptx!);
        Skip.IfNot(kernels.HasMoeRouterQ8, "moe_router_q8_0.ptx not deployed");

        var w = Gaussian(experts * hidden, 3, 1.0 / Math.Sqrt(hidden));
        var x = Gaussian(tokens * hidden, 4, 1.0);
        byte[] wq = Quantize.FromFloat32(w, w.Length, QuantizationType.Q8_0);
        int nb = hidden / 32;

        double[] Ref(byte[] bytes, double scaleMut)
        {
            var r = new double[tokens * experts];
            for (int t = 0; t < tokens; t++)
                for (int e = 0; e < experts; e++)
                {
                    double acc = 0;
                    for (int b = 0; b < nb; b++)
                    {
                        int off = (e * nb + b) * 34; double d = (double)BitConverter.ToHalf(bytes, off) * scaleMut, s = 0;
                        for (int j = 0; j < 32; j++) s += (sbyte)bytes[off + 2 + j] * (double)x[t * hidden + b * 32 + j];
                        acc += d * s;
                    }
                    r[t * experts + e] = acc;
                }
            return r;
        }

        nint dW = 0, dX = 0, dY = 0;
        try
        {
            CudaDriverApi.cuMemAlloc_v2(out dW, (nuint)wq.Length).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out dX, (nuint)(x.Length * 4)).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out dY, (nuint)(tokens * experts * 4)).ThrowOnError();
            fixed (byte* p = wq) CudaDriverApi.cuMemcpyHtoD_v2(dW, (nint)p, (nuint)wq.Length).ThrowOnError();
            fixed (float* p = x) CudaDriverApi.cuMemcpyHtoD_v2(dX, (nint)p, (nuint)(x.Length * 4)).ThrowOnError();
            kernels.LaunchMoeRouterQ8(dW, dX, dY, experts, hidden, tokens, stream.Handle);
            stream.Synchronize();
            var got = new float[tokens * experts];
            fixed (float* p = got) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, dY, (nuint)(got.Length * 4)).ThrowOnError();

            double Rel(double[] reference) { double n = 0, d = 0; for (int i = 0; i < got.Length; i++) { double dd = got[i] - reference[i]; n += dd * dd; d += reference[i] * reference[i]; } return Math.Sqrt(n / d); }
            double good = Rel(Ref(wq, 1.0)), wrongScale = Rel(Ref(wq, 1.05));
            // the F32 router: same data, never quantised
            var f32 = new double[tokens * experts];
            for (int t = 0; t < tokens; t++) for (int e = 0; e < experts; e++) { double a = 0; for (int i = 0; i < hidden; i++) a += (double)w[e * hidden + i] * x[t * hidden + i]; f32[t * experts + e] = a; }
            double vsF32 = Rel(f32);
            _out.WriteLine($"tokens={tokens} E={experts} H={hidden}: relL2 vs Q8 reference {good:E2}; against a x1.05-scale reference {wrongScale:E2}; against the F32 router {vsF32:E2}");
            Assert.True(good < 1e-5, $"kernel is {good:E2} from the Q8 reference");
            Assert.True(wrongScale > 100 * good && wrongScale > 1e-3, "control: a wrong block scale must be visible to this bound");
            Assert.True(vsF32 > 100 * good, "control: the Q8 router must be distinguishable from the F32 router on this data");
        }
        finally
        {
            if (dW != 0) CudaDriverApi.cuMemFree_v2(dW);
            if (dX != 0) CudaDriverApi.cuMemFree_v2(dX);
            if (dY != 0) CudaDriverApi.cuMemFree_v2(dY);
        }
    }
}
