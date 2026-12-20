using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2239: <c>moe_router_bf16_f32in</c> (BF16 router read in place, F32 activations, F32 accumulate) against a double-precision reference built from the same BF16 values, for a
/// 1-token launch (decode) and a multi-token launch (prefill). Controls through the kernel's mutant seam: a truncated-mantissa narrowing and a dropped sign both violate the bound by orders
/// of magnitude on this data, so the bound can fail. The device buffer holds exactly 2 bytes per element (no F32 copy is ever read).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaMoeRouterBf16KernelTests
{
    private readonly ITestOutputHelper _out;
    public CudaMoeRouterBf16KernelTests(ITestOutputHelper output) => _out = output;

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
    public void Bf16Router_MatchesDoubleReference_AndMutantsFail(int tokens, int experts, int hidden)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        string? ptx = FindPtxDir(); Skip.If(ptx is null, "PTX files not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptx!);
        Skip.IfNot(kernels.HasMoeRouterBf16, "moe_router_bf16_f32in not deployed");

        var w = Gaussian(experts * hidden, 3, 1.0 / Math.Sqrt(hidden));
        var x = Gaussian(tokens * hidden, 4, 1.0);
        byte[] wb = MoeRouterNarrowing.ToBf16(w, w.Length);
        Assert.Equal(w.Length * 2, wb.Length);   // 2 bytes per element resident
        var wExact = new float[w.Length];
        for (int i = 0; i < w.Length; i++) wExact[i] = BitConverter.UInt32BitsToSingle((uint)(wb[2 * i] | wb[2 * i + 1] << 8) << 16);
        var reference = new double[tokens * experts];
        for (int t = 0; t < tokens; t++) for (int e = 0; e < experts; e++) { double a = 0; for (int i = 0; i < hidden; i++) a += (double)wExact[e * hidden + i] * x[t * hidden + i]; reference[t * experts + e] = a; }

        nint dW = 0, dX = 0, dY = 0;
        try
        {
            CudaDriverApi.cuMemAlloc_v2(out dW, (nuint)wb.Length).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out dX, (nuint)(x.Length * 4)).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out dY, (nuint)(tokens * experts * 4)).ThrowOnError();
            fixed (byte* p = wb) CudaDriverApi.cuMemcpyHtoD_v2(dW, (nint)p, (nuint)wb.Length).ThrowOnError();
            fixed (float* p = x) CudaDriverApi.cuMemcpyHtoD_v2(dX, (nint)p, (nuint)(x.Length * 4)).ThrowOnError();
            double Run(int mutant)
            {
                kernels.LaunchMoeRouterBf16(dW, dX, dY, experts, hidden, tokens, stream.Handle, mutant);
                stream.Synchronize();
                var got = new float[tokens * experts];
                fixed (float* p = got) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, dY, (nuint)(got.Length * 4)).ThrowOnError();
                double n = 0, d = 0; for (int i = 0; i < got.Length; i++) { double dd = got[i] - reference[i]; n += dd * dd; d += reference[i] * reference[i]; }
                return Math.Sqrt(n / d);
            }
            double good = Run(0), truncated = Run(1), noSign = Run(2);
            _out.WriteLine($"tokens={tokens} E={experts} H={hidden}: relL2 {good:E2}; truncated-mantissa mutant {truncated:E2}; dropped-sign mutant {noSign:E2}");
            Assert.True(good < 1e-5, $"kernel is {good:E2} from the double reference");
            Assert.True(truncated > 100 * good && truncated > 1e-3, "control: a truncated-mantissa narrowing must be visible to this bound");
            Assert.True(noSign > 100 * good && noSign > 1e-3, "control: a dropped sign must be visible to this bound");
        }
        finally
        {
            if (dW != 0) CudaDriverApi.cuMemFree_v2(dW);
            if (dX != 0) CudaDriverApi.cuMemFree_v2(dX);
            if (dY != 0) CudaDriverApi.cuMemFree_v2(dY);
        }
    }
}
