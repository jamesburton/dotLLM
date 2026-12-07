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
    private static float[] Run(CudaKernels k, CudaStream stream, Case c, float scale, int rankA = -1, bool viaGraph = false, bool tmpBf16 = false, bool truncate = false)
    {
        nint dx = Upload(c.X), dy = Upload(c.Y0), da = Upload(c.A), db = Upload(c.B);
        CudaDriverApi.cuMemAlloc_v2(out nint dtmp, (nuint)Math.Max(4L, (long)c.Rows * c.Rank * sizeof(float))).ThrowOnError();
        nint g = 0, exec = 0;
        try
        {
            nint s = stream.Handle;
            if (!viaGraph)
                k.LaunchLoraDeltaF16(dx, db, da, dtmp, dy, c.Rows, c.In, c.Out, c.Rank, scale, s, rankA, tmpBf16, truncate);
            else
            {
                CudaDriverApi.cuStreamBeginCapture_v2(s, CudaDriverApi.CU_STREAM_CAPTURE_MODE_RELAXED).ThrowOnError();
                k.LaunchLoraDeltaF16(dx, db, da, dtmp, dy, c.Rows, c.In, c.Out, c.Rank, scale, s, rankA, tmpBf16);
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
    [InlineData(3, 131, 70, 33)]     // #2143: one past the old Vulkan cap, not a multiple of anything
    [InlineData(3, 131, 70, 97)]
    [InlineData(2, 100, 70, 128)]
    [InlineData(2, 64, 33, 300)]     // above the old dense-host tmp cap of 256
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
        var noScale = Run(k, stream, c, 1f);
        Assert.True(WorstRatio(c, noScale, want, mag) > 1.0, "scale-dropped mutant was not detected");
        if (rank > 1)
        {
            var shortRank = Run(k, stream, c, c.Scale, rankA: rank - 1);
            Assert.True(WorstRatio(c, shortRank, want, mag) > 1.0, "rank-off-by-one mutant was not detected");
        }

        // Determinism, and a graph replay of the launch equals the eager launch bit for bit.
        Assert.True(got.AsSpan().SequenceEqual(Run(k, stream, c, c.Scale)), "two eager launches differ");
        Assert.True(got.AsSpan().SequenceEqual(Run(k, stream, c, c.Scale, viaGraph: true)), "graph replay differs from the eager launch");
    }

    /// <summary>
    /// #2110 evaluation: BF16 storage of tmp. The extra error over F32 tmp is one BF16 rounding (relative 2^-9) per tmp element, so the bound adds
    /// 2^-8 * |scale| sum_r |A||tmp_r| to the F32 bound. It must also be MEASURABLY different from F32 tmp (the option is not silently inert), and deterministic.
    /// </summary>
    [SkippableTheory]
    [InlineData(1, 5120, 5120, 1)]
    [InlineData(3, 4000, 301, 16)]
    [InlineData(5, 17408, 1024, 32)]
    public void FusedKernel_Bf16Tmp_WithinBf16RoundingBound_AndDiffersFromF32Tmp(int rows, int inDim, int outDim, int rank)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "lora_delta_f16.ptx not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaF16, "lora_delta_f16 not loaded");
        var c = Make(rows, inDim, outDim, rank, 0.7f, 91 + rows + rank);
        var (want, mag) = Reference(c);
        var f32 = Run(k, stream, c, c.Scale);
        var bf = Run(k, stream, c, c.Scale, tmpBf16: true);
        double worstBf = 0, worstF32 = 0, maxAbsDelta = 0;
        double eps = Math.Pow(2, -24), len = Math.Sqrt(c.In) + c.Rank;
        for (int t = 0; t < rows; t++)
        {
            var tmp = new double[rank];
            for (int r = 0; r < rank; r++) { double s = 0; for (int kk = 0; kk < inDim; kk++) s += (double)(float)c.B[r * inDim + kk] * c.X[t * inDim + kk]; tmp[r] = s; }
            for (int m = 0; m < outDim; m++)
            {
                double aTmp = 0; for (int r = 0; r < rank; r++) aTmp += Math.Abs((float)c.A[m * rank + r]) * Math.Abs(tmp[r]);
                int i = t * outDim + m;
                double allowed = 4 * eps * len * mag[i] + 2 * eps * Math.Abs(want[i]) + Math.Abs(c.Scale) * aTmp * Math.Pow(2, -8) + 1e-30;
                worstBf = Math.Max(worstBf, Math.Abs(bf[i] - want[i]) / allowed);
                worstF32 = Math.Max(worstF32, Math.Abs(f32[i] - want[i]));
                maxAbsDelta = Math.Max(maxAbsDelta, Math.Abs(bf[i] - f32[i]));
            }
        }
        _out.WriteLine($"rows={rows} in={inDim} out={outDim} rank={rank}: BF16-tmp worst error/allowed {worstBf:F3}; max|BF16-tmp - F32-tmp| {maxAbsDelta:E2}");
        Assert.True(worstBf <= 1.0, "BF16-tmp error over its rounding bound");
        Assert.True(maxAbsDelta > 0, "BF16 tmp produced output identical to F32 tmp: the option is inert");
        Assert.True(bf.AsSpan().SequenceEqual(Run(k, stream, c, c.Scale, tmpBf16: true)), "BF16-tmp launches are not deterministic");
        Assert.True(bf.AsSpan().SequenceEqual(Run(k, stream, c, c.Scale, viaGraph: true, tmpBf16: true)), "BF16-tmp graph replay differs from eager");
    }

    private static float Bf16Rne(float v)
    {
        if (float.IsNaN(v)) return v;
        uint u = BitConverter.SingleToUInt32Bits(v);
        if ((u & 0x7F800000u) == 0x7F800000u) return v;   // +-inf
        u += 0x7FFFu + ((u >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle(u & 0xFFFF0000u);
    }

    private static float Bf16Trunc(float v) => float.IsNaN(v) ? v : BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(v) & 0xFFFF0000u);

    /// <summary>
    /// The BF16 store must be round-to-nearest-even, exactly. With B = [1, 0] and A = [1] the delta is bf16(x0), so y equals the host RNE of x0 bit for bit
    /// (ties, carries into the exponent, negatives, large values, NaN). The truncation mutant must visibly differ, so the data can tell the two apart.
    /// </summary>
    [SkippableFact]
    public void FusedKernel_Bf16Tmp_RoundsToNearestEven_Exactly_AndTruncationIsDetected()
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "lora_delta_f16.ptx not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaF16, "lora_delta_f16 not loaded");
        float[] v =
        [
            1f + 0.75f / 128f, 1f + 1f / 256f, 1f + 3f / 256f, 3.14159274f, -2.71828175f, 1e-3f, 12345.678f, 0.99999994f, -0.99999994f, 65504f * 3f,
            BitConverter.UInt32BitsToSingle(0x7F7FFFFFu), float.NaN, BitConverter.UInt32BitsToSingle(0x7FFFFFFFu),
        ];
        var c = new Case { Rows = v.Length, In = 2, Out = 1, Rank = 1, Scale = 1f, Y0 = new float[v.Length], X = new float[v.Length * 2],
                           B = [(Half)1f, (Half)0f], A = [(Half)1f] };
        for (int t = 0; t < v.Length; t++) c.X[t * 2] = v[t];
        var got = Run(k, stream, c, 1f, tmpBf16: true);
        var trunc = Run(k, stream, c, 1f, tmpBf16: true, truncate: true);
        int truncDiffers = 0;
        for (int t = 0; t < v.Length; t++)
        {
            float want = Bf16Rne(v[t]);
            if (float.IsNaN(want)) { Assert.True(float.IsNaN(got[t]), $"x={v[t]}: NaN must stay NaN, got {got[t]}"); continue; }
            Assert.Equal(BitConverter.SingleToUInt32Bits(want), BitConverter.SingleToUInt32Bits(got[t]));
            if (BitConverter.SingleToUInt32Bits(trunc[t]) != BitConverter.SingleToUInt32Bits(want)) truncDiffers++;
            Assert.Equal(BitConverter.SingleToUInt32Bits(Bf16Trunc(v[t])), BitConverter.SingleToUInt32Bits(trunc[t]));
        }
        Assert.True(truncDiffers >= 3, $"the data must distinguish truncation from RNE (only {truncDiffers} values differ)");
    }

    /// <summary>
    /// Element-wise check of the BF16-tmp output against an exact host emulation of the same arithmetic: tmp = RNE_bf16(double sum), y = y0 + scale * sum_r A tmp,
    /// on Bonsai-sized shapes with heavy-tailed activations (outlier channels) and a cancelling y0 (so the result is tiny next to the delta, as in the real
    /// adapter, where |r.y| drops from 0.5 to 0.001). Allowed error = the F32 accumulation bound + one BF16 ulp of tmp only where the F32 sum sits within its own
    /// accumulation error of a rounding boundary (the host and GPU sums can then legitimately round to neighbouring BF16 values). A stride / offset / rounding
    /// bug fails this on real shapes; the F32-tmp output is checked against the F32 bound on the same data. Both modes are also compared with each other: their
    /// difference must be explained by BF16 rounding of tmp (|d| &lt;= 2^-8 sum|A tmp| scale), never more.
    /// </summary>
    [SkippableTheory]
    [InlineData(1, 5120, 5120, 1)]       // decode, attn / ssm out
    [InlineData(1, 17408, 5120, 1)]      // decode, ffn_down
    [InlineData(12, 17408, 5120, 1)]     // 12-row prefill, ffn_down
    [InlineData(12, 5120, 17408, 1)]     // 12-row prefill, gate/up
    [InlineData(4, 5120, 6144, 32)]
    [InlineData(9, 17408, 5120, 32)]
    public void FusedKernel_Bf16Tmp_MatchesHostBf16Emulation_Elementwise(int rows, int inDim, int outDim, int rank)
    {
        Skip.IfNot(IsCudaDriverPresent(), "No CUDA GPU available");
        string? ptx = FindPtxDir();
        Skip.If(ptx is null, "lora_delta_f16.ptx not found");
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var k = new CudaKernels(ptx!);
        Skip.IfNot(k.HasLoraDeltaF16, "lora_delta_f16 not loaded");

        var rng = new Random(2110 + rows * 7 + rank);
        double Gauss() { double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble(); return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2); }
        var c = new Case { Rows = rows, In = inDim, Out = outDim, Rank = rank, Scale = 1.7f };
        c.X = new float[rows * inDim];
        for (int i = 0; i < c.X.Length; i++) c.X[i] = (float)(Gauss() * (rng.NextDouble() < 0.01 ? 40.0 : 1.0));   // outlier channels
        c.B = new Half[rank * inDim];
        for (int i = 0; i < c.B.Length; i++) c.B[i] = (Half)(float)(Gauss() / Math.Sqrt(inDim));
        c.A = new Half[outDim * rank];
        for (int i = 0; i < c.A.Length; i++) c.A[i] = (Half)(float)(Gauss() / Math.Sqrt(rank));
        c.Y0 = new float[rows * outDim];

        // Host: exact tmp (double), and the delta it produces, then a y0 that cancels the F32 delta (leaves a small residual).
        var tmp = new double[rows * rank];
        var tmpMag = new double[rows * rank];
        for (int t = 0; t < rows; t++)
            for (int r = 0; r < rank; r++)
            {
                double sum = 0, mg = 0;
                for (int kk = 0; kk < inDim; kk++) { double pr = (double)(float)c.B[r * inDim + kk] * c.X[t * inDim + kk]; sum += pr; mg += Math.Abs(pr); }
                tmp[t * rank + r] = sum; tmpMag[t * rank + r] = mg;
            }
        for (int t = 0; t < rows; t++)
            for (int m = 0; m < outDim; m++)
            {
                double d = 0; for (int r = 0; r < rank; r++) d += (float)c.A[m * rank + r] * tmp[t * rank + r];
                c.Y0[t * outDim + m] = (float)(-c.Scale * d + 1e-3 * Gauss());
            }

        var f32 = Run(k, stream, c, c.Scale);
        var bf = Run(k, stream, c, c.Scale, tmpBf16: true);
        double eps = Math.Pow(2, -24);
        double worstBf = 0, worstF32 = 0, worstDiff = 0, deltaMax = 0;
        int nearTies = 0;
        for (int t = 0; t < rows; t++)
        {
            var bfTmp = new double[rank]; var tieUlp = new double[rank];
            for (int r = 0; r < rank; r++)
            {
                double tv = tmp[t * rank + r], slack = 4 * eps * Math.Sqrt(inDim) * tmpMag[t * rank + r];
                float center = Bf16Rne((float)tv), lo = Bf16Rne((float)(tv - slack)), hi = Bf16Rne((float)(tv + slack));
                bfTmp[r] = center;
                if (lo != center || hi != center) { tieUlp[r] = Math.Abs((double)hi - lo); nearTies++; }
            }
            for (int m = 0; m < outDim; m++)
            {
                int i = t * outDim + m;
                double want = c.Y0[i], wantF32 = c.Y0[i], mag = 0, aTmp = 0, flip = 0;
                for (int r = 0; r < rank; r++)
                {
                    double a = (float)c.A[m * rank + r];
                    want += c.Scale * a * bfTmp[r]; wantF32 += c.Scale * a * tmp[t * rank + r];
                    mag += Math.Abs(c.Scale * a) * Math.Abs(tmp[t * rank + r]);
                    aTmp += Math.Abs(c.Scale * a) * Math.Abs(tmp[t * rank + r]);
                    flip += Math.Abs(c.Scale * a) * tieUlp[r];
                }
                double magMag = mag;
                double allowedBf = 4 * eps * (Math.Sqrt(inDim) + rank) * (magMag + Math.Abs(c.Y0[i])) + 2 * eps * Math.Abs(want) + flip + 1e-30;
                worstBf = Math.Max(worstBf, Math.Abs(bf[i] - want) / allowedBf);
                double allowedF32 = 4 * eps * (Math.Sqrt(inDim) + rank) * (magMag + Math.Abs(c.Y0[i])) + 2 * eps * Math.Abs(wantF32) + 1e-30;
                worstF32 = Math.Max(worstF32, Math.Abs(f32[i] - wantF32) / allowedF32);
                double dAllowed = Math.Pow(2, -8) * aTmp + allowedF32;
                worstDiff = Math.Max(worstDiff, Math.Abs(bf[i] - f32[i]) / dAllowed);
                deltaMax = Math.Max(deltaMax, Math.Abs(bf[i] - f32[i]));
            }
        }
        _out.WriteLine($"rows={rows} in={inDim} out={outDim} rank={rank}: BF16 vs host-BF16-emulation worst error/allowed {worstBf:F3}; F32 vs host worst {worstF32:F3}; BF16-vs-F32 worst diff/(2^-8 sum|A tmp|) {worstDiff:F3}, max|diff| {deltaMax:E2}; near-tie tmp {nearTies}");
        Assert.True(worstF32 <= 1.0, "F32-tmp output over its accumulation bound");
        Assert.True(worstBf <= 1.0, "BF16-tmp output differs from the host BF16 emulation beyond rounding-boundary flips: a store / load / stride bug");
        Assert.True(worstDiff <= 1.0, "BF16 vs F32 tmp differ by more than one BF16 rounding of tmp can explain");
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
