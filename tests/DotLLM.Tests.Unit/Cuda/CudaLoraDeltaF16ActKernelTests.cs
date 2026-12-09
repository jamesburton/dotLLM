using System.Runtime.InteropServices;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Kernel-level check of the F16-activation LoRA delta (<see cref="CudaKernels.LaunchLoraDeltaF16Act"/>, lora_delta_f16act.cu, #2143): the kernel must equal the scalar model
/// <see cref="LoraDeltaF16ActReference"/> BIT FOR BIT (same reduction order, no FMA contraction), for F32 and BF16 tmp, F16 and BF16 factors, non-square shapes, row counts off the
/// 4-row tile and ranks up to 48; y is updated in place and nothing outside the addressed rows is written. The model itself is proven against the CPU LoRA delta by
/// <see cref="LoraDeltaF16ActReferenceTests"/>, which runs without a device. Controls: the truncating-tmp mutant and a wrong rank must differ.
/// <b>Not run on the dev host (no NVIDIA GPU): the RTX 3060 run is the evidence.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaLoraDeltaF16ActKernelTests
{
    private const int GuardRows = 3;   // rows after the addressed ones, which the kernel must leave alone

    private readonly ITestOutputHelper _out;
    public CudaLoraDeltaF16ActKernelTests(ITestOutputHelper output) => _out = output;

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
            if (Directory.Exists(full) && File.Exists(Path.Combine(full, "lora_delta_f16act.ptx"))) return full;
        }
        return null;
    }

    private static nint Upload<T>(T[] data) where T : unmanaged
    {
        nuint bytes = (nuint)((long)data.Length * sizeof(T));
        CudaDriverApi.cuMemAlloc_v2(out nint d, Math.Max(bytes, 4)).ThrowOnError();
        fixed (T* p = data) CudaDriverApi.cuMemcpyHtoD_v2(d, (nint)p, bytes).ThrowOnError();
        return d;
    }

    /// <summary>Runs the two launches on a fresh copy of y0 followed by guard rows; returns the whole y buffer (addressed rows then the guard).</summary>
    private static Half[] Run(CudaKernels k, CudaStream stream, LoraDeltaF16ActReferenceTests.Case c, ushort[] a, ushort[] b, CudaKernels.LoraTmpMode mode, bool factorsBf16, int rankA = -1)
    {
        var y0 = new Half[(c.Rows + GuardRows) * c.Out];
        c.Y0.CopyTo(y0, 0);
        for (int i = c.Rows * c.Out; i < y0.Length; i++) y0[i] = (Half)(-3.5f);
        nint dx = Upload(c.X), dy = Upload(y0), da = Upload(a), db = Upload(b);
        CudaDriverApi.cuMemAlloc_v2(out nint dtmp, (nuint)Math.Max(4L, (long)c.Rows * c.Rank * sizeof(float))).ThrowOnError();
        try
        {
            k.LaunchLoraDeltaF16ActReduce(dx, db, dtmp, c.Rows, c.In, c.Rank, stream.Handle, mode, factorsBf16);
            k.LaunchLoraDeltaF16ActApply(dtmp, da, dy, c.Rows, c.Out, rankA < 0 ? c.Rank : rankA, c.Scale, stream.Handle, mode, factorsBf16);
            stream.Synchronize();
            var o = new Half[y0.Length];
            fixed (Half* p = o) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, dy, (nuint)((long)o.Length * sizeof(Half))).ThrowOnError();
            return o;
        }
        finally
        {
            foreach (nint p in new[] { dx, dy, da, db, dtmp }) CudaDriverApi.cuMemFree_v2(p);
        }
    }

    private static Half[] Model(LoraDeltaF16ActReferenceTests.Case c, ushort[] a, ushort[] b, LoraDeltaF16ActReference.Tmp tmp, bool factorsBf16)
    {
        var y = (Half[])c.Y0.Clone();
        LoraDeltaF16ActReference.Apply(c.X, b, a, y, c.Rows, c.In, c.Out, c.Rank, c.Scale, tmp, factorsBf16);
        return y;
    }

    private static void AssertBitIdentical(Half[] want, Half[] got, int rows, int outDim, string what)
    {
        for (int i = 0; i < rows * outDim; i++)
            Assert.True(BitConverter.HalfToUInt16Bits(want[i]) == BitConverter.HalfToUInt16Bits(got[i]),
                $"{what}: row {i / outDim} col {i % outDim}: model {(float)want[i]:R} (0x{BitConverter.HalfToUInt16Bits(want[i]):X4}) kernel {(float)got[i]:R} (0x{BitConverter.HalfToUInt16Bits(got[i]):X4})");
        for (int i = rows * outDim; i < got.Length; i++)
            Assert.True((float)got[i] == -3.5f, $"{what}: the kernel wrote past the addressed rows (guard element {i - rows * outDim})");
    }

    public static IEnumerable<object[]> Shapes() => LoraDeltaF16ActReferenceTests.Shapes();

    /// <summary>The kernel equals the scalar model bit for bit, with F32 tmp and with BF16 tmp, and writes nothing past its rows.</summary>
    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Kernel_IsBitIdenticalToTheScalarModel(int rows, int inDim, int outDim, int rank)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "lora_delta_f16act.ptx not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaF16Act, "lora_delta_f16act not loaded");
        var c = LoraDeltaF16ActReferenceTests.Make(rows, inDim, outDim, rank, 0.7f, 100 + rows * 31 + rank + inDim);
        Half[] f32 = Run(k, stream, c, c.A, c.B, CudaKernels.LoraTmpMode.F32, false), bf = Run(k, stream, c, c.A, c.B, CudaKernels.LoraTmpMode.Bf16, false);
        AssertBitIdentical(Model(c, c.A, c.B, LoraDeltaF16ActReference.Tmp.F32, false), f32, rows, outDim, "F32 tmp");
        AssertBitIdentical(Model(c, c.A, c.B, LoraDeltaF16ActReference.Tmp.Bf16, false), bf, rows, outDim, "BF16 tmp");
        var (cpu, mag) = LoraDeltaF16ActReferenceTests.Cpu(c);
        double ratio = LoraDeltaF16ActReferenceTests.WorstRatio(c, f32.AsSpan(0, rows * outDim), cpu, mag);
        _out.WriteLine($"rows {rows} in {inDim} out {outDim} rank {rank}: kernel vs CPU LoRA delta, worst error / bound {ratio:F3}");
        Assert.True(ratio <= 1.0, $"kernel is {ratio:F2}x outside the bound against the CPU LoRA delta");
    }

    /// <summary>BF16 factor bits are read as BF16 (bit-identical to the model), and the same bits read as F16 are not.</summary>
    [SkippableFact]
    public void Kernel_ReadsBf16Factors()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "lora_delta_f16act.ptx not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaF16Act, "lora_delta_f16act not loaded");
        var c = LoraDeltaF16ActReferenceTests.Make(5, 40, 24, 4, 0.7f, 77);
        ushort[] ToBf(ushort[] f16) => f16.Select(u => DotLLM.Cpu.Kernels.OlalaOps.ToBf16((float)BitConverter.UInt16BitsToHalf(u))).ToArray();
        ushort[] aBf = ToBf(c.A), bBf = ToBf(c.B);
        Half[] got = Run(k, stream, c, aBf, bBf, CudaKernels.LoraTmpMode.F32, factorsBf16: true);
        AssertBitIdentical(Model(c, aBf, bBf, LoraDeltaF16ActReference.Tmp.F32, true), got, c.Rows, c.Out, "BF16 factors");
        Half[] asF16 = Run(k, stream, c, aBf, bBf, CudaKernels.LoraTmpMode.F32, factorsBf16: false);
        Assert.NotEqual(got, asF16);
    }

    /// <summary>Controls: truncating the BF16 tmp and dropping the last rank term each change the output, so the bit-identity above is not met by an inert kernel; a repeat launch is deterministic.</summary>
    [SkippableFact]
    public void Kernel_Mutants_Differ_AndRepeatIsDeterministic()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "lora_delta_f16act.ptx not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaF16Act, "lora_delta_f16act not loaded");
        var c = LoraDeltaF16ActReferenceTests.Make(9, 257, 129, 32, 0.7f, 900 + 9 + 32);
        Half[] real = Run(k, stream, c, c.A, c.B, CudaKernels.LoraTmpMode.Bf16, false);
        Assert.Equal(real, Run(k, stream, c, c.A, c.B, CudaKernels.LoraTmpMode.Bf16, false));
        Half[] truncated = Run(k, stream, c, c.A, c.B, CudaKernels.LoraTmpMode.Bf16TruncateMutant, false);
        Assert.NotEqual(real, truncated);
        AssertBitIdentical(Model(c, c.A, c.B, LoraDeltaF16ActReference.Tmp.Bf16Truncate, false), truncated, c.Rows, c.Out, "truncating tmp (the model has the same mutant)");
        Assert.NotEqual(real, Run(k, stream, c, c.A, c.B, CudaKernels.LoraTmpMode.Bf16, false, rankA: c.Rank - 1));
        Assert.NotEqual(c.Y0, real.AsSpan(0, c.Rows * c.Out).ToArray());
    }
}
