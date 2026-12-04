using System.Runtime.InteropServices;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using F = DotLLM.Tests.Unit.Models.Architectures.Mamba3LoraFixture;
using R = DotLLM.Tests.Unit.Models.Architectures.Mamba3LoraDeltaReference;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Kernel-level CUDA checks for the Mamba-3 runtime-LoRA forward (#2164), at the fixture's exact shapes and with the host's exact dtypes and pointers (F32 activation buffers at
/// offset 0, F16 factors staged by <see cref="CudaLoraWeightsF16"/>, the stage-1 tmp owned by <see cref="CudaMoeLoraHook"/>), each against a scalar double reference that
/// <c>Mamba3LoraDeltaReferenceTests</c> validates on the CPU. Run this class FIRST and in its own <c>dotnet test</c> process: a device fault (CUDA error 716 is sticky for the whole
/// process) is then attributed to one kernel call instead of poisoning every later model test.
/// <para>
/// The first RTX 3060 run of <c>CudaMamba3LoraTests</c> faulted with 716 / <c>CUBLAS_STATUS_EXECUTION_FAILED</c> before any comparison. Root cause: <c>rmsnorm_f32</c> cast each
/// row base (<c>input + row * n</c>) to <c>float2*</c>; with the SISO fixture's odd hidden size 7, row 1 starts at byte 28 and the vector load faults; the fault surfaced at the
/// next checked call, the in_proj cuBLAS GEMM. <see cref="RmsNormF32_RowWise_MatchesScalarReference"/> with an odd <c>n</c> and more than one row is the red arm on the old PTX.
/// </para>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaMamba3LoraKernelTests
{
    private readonly ITestOutputHelper _out;
    public CudaMamba3LoraKernelTests(ITestOutputHelper output) => _out = output;

    private static bool Cuda()
    {
        string lib = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return CudaDevice.IsAvailable();
    }

    private static string? Ptx()
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && File.Exists(Path.Combine(full, "rmsnorm_f32.ptx"))) return full;
        }
        return null;
    }

    private static nint Upload(float[] data, long capacityElems = 0)
    {
        long elems = Math.Max(data.Length, capacityElems);
        CudaDriverApi.cuMemAlloc_v2(out nint d, (nuint)Math.Max(4L, elems * sizeof(float))).ThrowOnError();
        fixed (float* p = data) CudaDriverApi.cuMemcpyHtoD_v2(d, (nint)p, (nuint)((long)data.Length * sizeof(float))).ThrowOnError();
        return d;
    }

    private static float[] Download(nint d, int n)
    {
        var o = new float[n];
        fixed (float* p = o) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, d, (nuint)((long)n * sizeof(float))).ThrowOnError();
        return o;
    }

    /// <summary>
    /// <c>rmsnorm_f32</c> (the host's pre-in_proj norm, <c>rows = seqLen</c>) and <c>copy_rmsnorm_f32</c> at the fixture's hidden sizes, odd and even, prefill and decode row counts.
    /// On the pre-fix PTX the odd-<c>n</c>, multi-row cases fault with CUDA error 716 (misaligned address).
    /// </summary>
    [SkippableTheory]
    [InlineData(7, 7)]    // SISO hidden, prompt rows: faulted before the fix
    [InlineData(7, 1)]
    [InlineData(6, 7)]    // MIMO hidden
    [InlineData(15, 3)]   // SISO d_inner
    [InlineData(12, 2)]   // MIMO d_inner
    [InlineData(1025, 5)] // odd, wider than one 256-thread pass of float2
    [InlineData(1024, 5)]
    public void RmsNormF32_RowWise_MatchesScalarReference(int n, int rows)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU available");
        string? ptx = Ptx();
        Skip.If(ptx is null, "PTX not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        const float Eps = 1e-5f;
        float[] x = R.Activations(n * rows, n), w = R.Activations(n, 100 + n);
        double[] want = R.RmsNorm(x, w, n, rows, Eps);
        double[] mag = want.Select(Math.Abs).ToArray();

        nint dx = Upload(x), dw = Upload(w), dy = Upload(new float[n * rows]), dres = Upload(new float[n * rows]);
        try
        {
            k.LaunchRmsNormF32(dx, dw, dy, n, Eps, rows, stream.Handle);
            stream.Synchronize();
            var (ratio, maxAbs) = R.Worst(Download(dy, n * rows), want, mag, rel: 1e-5, abs: 1e-6);
            _out.WriteLine($"rmsnorm_f32 n={n} rows={rows}: max |err| {maxAbs:E2}, worst/allowed {ratio:F4}");
            Assert.True(ratio <= 1, $"rmsnorm_f32 differs from the scalar reference by {maxAbs:E2}");

            if (k.HasCopyRmsNormF32)
            {
                CudaDriverApi.cuMemsetD8_v2(dy, 0, (nuint)((long)n * rows * sizeof(float))).ThrowOnError();
                k.LaunchCopyRmsNormF32(dx, dres, dw, dy, n, Eps, rows, stream.Handle);
                stream.Synchronize();
                var (r2, a2) = R.Worst(Download(dy, n * rows), want, mag, rel: 1e-5, abs: 1e-6);
                bool copied = Download(dres, n * rows).AsSpan().SequenceEqual(x);
                _out.WriteLine($"copy_rmsnorm_f32 n={n} rows={rows}: max |err| {a2:E2}, worst/allowed {r2:F4}, residual copy exact {copied}");
                Assert.True(r2 <= 1, $"copy_rmsnorm_f32 differs from the scalar reference by {a2:E2}");
                Assert.True(copied, "copy_rmsnorm_f32 residual copy is not the input");
            }
        }
        finally { foreach (nint p in new[] { dx, dw, dy, dres }) CudaDriverApi.cuMemFree_v2(p); }
    }

    public static IEnumerable<object[]> DeltaCases() =>
        R.Cases().SelectMany(c => new[] { false, true }.Select(bf => new object[] { c[0], c[1], c[2], bf }));

    /// <summary>
    /// The site delta exactly as the Mamba-3 host issues it: a staged <see cref="CudaMoeLoraHook"/> (one "expert", the adapter's F16 factors), <c>Layer</c> set, then
    /// <see cref="CudaMoeLoraHook.ApplySite"/> with the F32 site input / output buffers (sized to the model's 32-row capacity, offset 0, as the host allocates them), versus the scalar
    /// reference. Mutants (dropped scale, wrong layer, skip) must each fail the same bound.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(DeltaCases))]
    public void SiteDelta_ViaTheHostHook_MatchesScalarReference_AndMutantsFail(bool mimo, string proj, int rows, bool tmpBf16)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU available");
        string? ptx = Ptx();
        Skip.If(ptx is null, "PTX not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaF16, "lora_delta_f16 not loaded (stale PTX)");

        var s = F.S(mimo);
        var (inDim, outDim) = F.Dims(s, proj);
        using var ad = F.Adapter(s, "kernel", F.AllSites(), narrowToF16: true);
        float scale = ad.Alpha / ad.Rank;
        const int Layer = 1;
        float[] x = R.Activations(rows * inDim, 1 + rows), y0 = R.Activations(rows * outDim, 2 + rows);
        var (want, mag) = R.Delta(ad, Layer, proj, x, y0, rows, scale);
        // F32 tmp: two F32 reductions of length in and rank. BF16 tmp adds one BF16 rounding (2^-8 relative) of each tmp element.
        double rel = tmpBf16 ? 1e-2 : 1e-5, abs = 1e-6;
        int capacity = F.Config(s).MaxSequenceLength;

        float[] Run(CudaMoeLoraHook.Mutant mutant)
        {
            nint dx = Upload(x, (long)capacity * inDim), dy = Upload(y0, (long)capacity * outDim);
            try
            {
                using var hook = new CudaMoeLoraHook(ad, numExperts: 1) { TmpBf16Override = tmpBf16, Mutation = mutant, Layer = Layer };
                hook.ApplySite(k, stream.Handle, proj, dx, dy, rows);
                stream.Synchronize();
                Assert.Equal(mutant is CudaMoeLoraHook.Mutant.SkipAll ? 0L : 1L, hook.AppliedSites);
                return Download(dy, rows * outDim);
            }
            finally { CudaDriverApi.cuMemFree_v2(dx); CudaDriverApi.cuMemFree_v2(dy); }
        }

        var (ratio, maxAbs) = R.Worst(Run(CudaMoeLoraHook.Mutant.None), want, mag, rel, abs);
        _out.WriteLine($"mimo={mimo} {proj} {inDim}->{outDim} rank={ad.Rank} rows={rows} tmp={(tmpBf16 ? "bf16" : "f32")}: max |err| {maxAbs:E2}, worst/allowed {ratio:F4}");
        Assert.True(ratio <= 1, $"CUDA site delta differs from the scalar reference by {maxAbs:E2}");

        foreach (var m in new[] { CudaMoeLoraHook.Mutant.DropScale, CudaMoeLoraHook.Mutant.WrongLayer, CudaMoeLoraHook.Mutant.SkipAll })
        {
            var (mr, ma) = R.Worst(Run(m), want, mag, rel, abs);
            _out.WriteLine($"  mutant {m}: deviates {ma:E2} (worst/allowed {mr:F1})");
            Assert.True(mr > 1, $"mutant {m} survived the kernel check");
        }
    }
}
