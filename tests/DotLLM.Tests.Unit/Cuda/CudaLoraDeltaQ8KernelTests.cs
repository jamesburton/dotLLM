using System.Runtime.InteropServices;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Kernel-level tests of the fused LoRA delta with a q8_0 stage-1 tmp (<see cref="CudaKernels.LaunchLoraDeltaQ8"/>, #2228).
/// Two statements, each with a mutant that must fail it:
/// <list type="bullet">
/// <item>On integer-valued data every stage-1 sum is exact in F32 whatever the reduction order, so the stored q8_0 tmp (scales and quants) must equal the host quantizer BIT FOR BIT
/// (ties away from zero, d = amax / 127, F16 scale). A kernel storing the wrong scale, or truncating instead of rounding, differs.</item>
/// <item>On random data the delta stays within the F32-accumulation bound plus the q8_0 rounding of tmp (each tmp element is off by at most d/2, so the output by at most
/// |scale| sum_r |A| d/2); the same bound must reject the two kernel mutants.</item>
/// </list>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaLoraDeltaQ8KernelTests
{
    private readonly ITestOutputHelper _out;
    public CudaLoraDeltaQ8KernelTests(ITestOutputHelper output) => _out = output;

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
            if (Directory.Exists(full) && File.Exists(Path.Combine(full, "lora_delta_f16_q8.ptx"))) return full;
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

    private static Case Make(int rows, int inDim, int outDim, int rank, float scale, int seed, bool integers)
    {
        var rng = new Random(seed);
        float Real() => (float)(rng.NextDouble() * 2 - 1);
        var c = new Case { Rows = rows, In = inDim, Out = outDim, Rank = rank, Scale = scale };
        if (integers)
        {
            c.X = Enumerable.Range(0, rows * inDim).Select(_ => (float)rng.Next(-8, 9)).ToArray();
            c.B = Enumerable.Range(0, rank * inDim).Select(_ => (Half)rng.Next(-3, 4)).ToArray();
        }
        else
        {
            c.X = Enumerable.Range(0, rows * inDim).Select(_ => Real()).ToArray();
            c.B = Enumerable.Range(0, rank * inDim).Select(_ => (Half)(Real() * 0.5f)).ToArray();
        }
        c.Y0 = Enumerable.Range(0, rows * outDim).Select(_ => Real()).ToArray();
        c.A = Enumerable.Range(0, outDim * rank).Select(_ => (Half)(Real() * 0.5f)).ToArray();
        return c;
    }

    private static nint Upload<T>(T[] data) where T : unmanaged
    {
        nuint bytes = (nuint)((long)data.Length * sizeof(T));
        CudaDriverApi.cuMemAlloc_v2(out nint d, Math.Max(bytes, 4)).ThrowOnError();
        fixed (T* p = data) CudaDriverApi.cuMemcpyHtoD_v2(d, (nint)p, bytes).ThrowOnError();
        return d;
    }

    private static T[] Download<T>(nint d, long n) where T : unmanaged
    {
        var o = new T[n];
        fixed (T* p = o) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, d, (nuint)(n * sizeof(T))).ThrowOnError();
        return o;
    }

    /// <summary>Runs the kernels; returns y and the raw q8_0 tmp bytes.</summary>
    private static (float[] Y, byte[] Tmp) Run(CudaKernels k, CudaStream stream, Case c, int mutant = 0, float? scale = null)
    {
        nint dx = Upload(c.X), dy = Upload(c.Y0), da = Upload(c.A), db = Upload(c.B);
        long tmpBytes = CudaKernels.LoraQ8TmpBytes(c.Rows, c.Rank);
        CudaDriverApi.cuMemAlloc_v2(out nint dtmp, (nuint)tmpBytes).ThrowOnError();
        CudaDriverApi.cuMemsetD8_v2(dtmp, 0, (nuint)tmpBytes).ThrowOnError();
        try
        {
            k.LaunchLoraDeltaQ8(dx, db, da, dtmp, dy, c.Rows, c.In, c.Out, c.Rank, scale ?? c.Scale, stream.Handle, mutant);
            stream.Synchronize();
            return (Download<float>(dy, c.Rows * c.Out), Download<byte>(dtmp, tmpBytes));
        }
        finally { foreach (nint p in new[] { dx, dy, da, db, dtmp }) CudaDriverApi.cuMemFree_v2(p); }
    }

    private static double[] TmpDouble(Case c)
    {
        var tmp = new double[c.Rows * c.Rank];
        for (int t = 0; t < c.Rows; t++)
            for (int r = 0; r < c.Rank; r++)
            {
                double s = 0;
                for (int k = 0; k < c.In; k++) s += (double)(float)c.B[r * c.In + k] * c.X[t * c.In + k];
                tmp[t * c.Rank + r] = s;
            }
        return tmp;
    }

    /// <summary>The host quantizer of the kernel's contract (ggml quantize_row_q8_0 over blocks of 32 ranks, F16 scale), from F32 sums.</summary>
    private static (Half[] Scales, sbyte[] Quants) HostQ8(float[] tmp, int rows, int rank)
    {
        int nb = (rank + 31) / 32;
        var scales = new Half[rows * nb];
        var q = new sbyte[rows * rank];
        for (int t = 0; t < rows; t++)
            for (int g = 0; g < nb; g++)
            {
                int r0 = g * 32, n = Math.Min(32, rank - r0);
                float amax = 0;
                for (int i = 0; i < n; i++) amax = MathF.Max(amax, MathF.Abs(tmp[t * rank + r0 + i]));
                float d = amax / 127f, id = d != 0f ? 1f / d : 0f;
                scales[t * nb + g] = (Half)d;
                for (int i = 0; i < n; i++)
                    q[t * rank + r0 + i] = (sbyte)Math.Clamp((int)MathF.Round(tmp[t * rank + r0 + i] * id, MidpointRounding.AwayFromZero), -127, 127);
            }
        return (scales, q);
    }

    private static (Half[] Scales, sbyte[] Quants) Parse(byte[] tmp, int rows, int rank)
    {
        int nb = (rank + 31) / 32;
        var scales = new Half[rows * nb];
        tmp.AsSpan(0, scales.Length * 2).CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(scales.AsSpan()));
        var q = new sbyte[rows * rank];
        int qbase = (int)((((long)rows * nb * 2) + 15) & ~15L);
        for (int i = 0; i < q.Length; i++) q[i] = (sbyte)tmp[qbase + i];
        return (scales, q);
    }

    [SkippableTheory]
    [InlineData(1, 257, 40, 6)]       // the qwen4exp LoRA test rank
    [InlineData(1, 1000, 33, 16)]
    [InlineData(3, 130, 70, 32)]      // exactly one block
    [InlineData(5, 129, 9, 33)]       // one past a block: a 1-element tail group
    [InlineData(4, 100, 70, 64)]
    [InlineData(7, 131, 70, 97)]      // rows not a multiple of the 4-row tile, partial last group
    [InlineData(2, 1, 1, 1)]
    public void Q8Tmp_IsBitIdentical_ToHostQuantizer_OnExactData(int rows, int inDim, int outDim, int rank)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "lora_delta_f16_q8.ptx not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaQ8, "lora_delta_f16_q8 not loaded");
        var c = Make(rows, inDim, outDim, rank, 0.7f, 5 + rows * 13 + rank, integers: true);
        var f32 = TmpDouble(c).Select(v => (float)v).ToArray();   // exact: integer sums far below 2^24
        var (wantScales, wantQ) = HostQ8(f32, rows, rank);
        var (_, tmp) = Run(k, stream, c);
        var (gotScales, gotQ) = Parse(tmp, rows, rank);
        Assert.Equal(wantQ, gotQ);
        Assert.Equal(wantScales.Select(h => BitConverter.HalfToUInt16Bits(h)).ToArray(), gotScales.Select(h => BitConverter.HalfToUInt16Bits(h)).ToArray());

        // Observability: the data actually exercises the quantizer (non-trivial scales, quants span the int8 range, rounding ties and inexact quotients occur), so the mutants differ on it.
        Assert.Contains(wantQ, v => Math.Abs(v) == 127);
        int inexact = 0;
        for (int i = 0; i < f32.Length; i++)
        {
            int g = i % rank / 32, t = i / rank;
            float d = (float)wantScales[t * ((rank + 31) / 32) + g];
            if (d != 0 && MathF.Abs(f32[i] / d - MathF.Round(f32[i] / d)) > 0.05f) inexact++;
        }
        Assert.True(rank == 1 || inexact > 0, "no tmp element lies off the quantization grid: truncation vs rounding is unobservable");

        // Mutants: stored scale = 1, and truncation instead of rounding, must each change the stored tmp.
        var (_, tmpScaleMutant) = Run(k, stream, c, mutant: 1);
        Assert.NotEqual(tmp, tmpScaleMutant);
        var (_, tmpTrunc) = Run(k, stream, c, mutant: 2);
        if (rank > 1) Assert.NotEqual(tmp, tmpTrunc);
    }

    [SkippableTheory]
    [InlineData(1, 2048, 512, 6)]
    [InlineData(1, 5120, 1024, 16)]
    [InlineData(5, 4000, 301, 32)]
    [InlineData(3, 777, 129, 33)]
    [InlineData(9, 1023, 70, 64)]
    public void Q8Tmp_Delta_WithinQ8AndF32Bound_AndMutantsExceedIt(int rows, int inDim, int outDim, int rank)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "lora_delta_f16_q8.ptx not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaQ8, "lora_delta_f16_q8 not loaded");
        var c = Make(rows, inDim, outDim, rank, 0.7f, 71 + rows + rank, integers: false);
        var tmp = TmpDouble(c);
        int nb = (rank + 31) / 32;
        double eps = Math.Pow(2, -24);

        // Per (row, group) quantization step d = amax / 127 of the exact tmp (the device's F32 sums differ from it by ~1e-6 relative, folded into the F32 term).
        double Worst(float[] got)
        {
            double worst = 0;
            for (int t = 0; t < rows; t++)
                for (int m = 0; m < outDim; m++)
                {
                    double want = c.Y0[t * outDim + m], mag = 0, q8 = 0;
                    for (int r = 0; r < rank; r++)
                    {
                        double a = (float)c.A[m * rank + r], v = tmp[t * rank + r];
                        want += c.Scale * a * v;
                        mag += Math.Abs(c.Scale * a * v);
                        int g = r / 32, r0 = g * 32, n = Math.Min(32, rank - r0);
                        double amax = 0; for (int i = 0; i < n; i++) amax = Math.Max(amax, Math.Abs(tmp[t * rank + r0 + i]));
                        q8 += Math.Abs(c.Scale * a) * amax / 127.0 * 0.5;   // tmp element error <= d / 2 (scale itself rounded to F16: +2^-11 relative, folded below)
                    }
                    double allowed = q8 * (1 + Math.Pow(2, -9)) + 4 * eps * (Math.Sqrt(inDim) + rank) * mag + 2 * eps * Math.Abs(want) + 1e-30;
                    worst = Math.Max(worst, Math.Abs(got[t * outDim + m] - want) / allowed);
                }
            return worst;
        }

        var (y, _) = Run(k, stream, c);
        double healthy = Worst(y);
        var (yScale, _) = Run(k, stream, c, mutant: 1);
        var (yTrunc, _) = Run(k, stream, c, mutant: 2);
        var (yNoScale, _) = Run(k, stream, c, scale: 1f);
        double mScale = Worst(yScale), mTrunc = Worst(yTrunc), mNoScale = Worst(yNoScale);
        _out.WriteLine($"rows={rows} in={inDim} out={outDim} rank={rank}: worst error/allowed healthy {healthy:F3}; scale-1 mutant {mScale:F2}; truncation mutant {mTrunc:F2}; dropped delta scale {mNoScale:F2}");
        Assert.True(healthy <= 1.0, $"q8_0-tmp delta is {healthy:F2}x over its bound");
        Assert.True(mScale > 1.0, "stored-scale mutant was not detected");
        Assert.True(mNoScale > 1.0, "scale-dropped mutant was not detected");
        Assert.True(mTrunc > healthy, "truncation mutant was not worse than the healthy kernel");
        var (y2, _) = Run(k, stream, c);
        Assert.True(y.AsSpan().SequenceEqual(y2), "two launches differ");
    }
}
