using DotLLM.Cpu.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Scalar C# model of the F16-activation LoRA delta kernels (native/kernels/lora_delta_f16act.cu, #2143), operation for operation: the same widenings, the same F32 reduction
/// order (128 strided per-thread partials, the 32-lane shuffle tree per warp, the four warp partials summed in order; stage 2 summed r = 0..rank-1), the same stage-1 tmp
/// storage (F32 or BF16 round to nearest even) and the same round-to-nearest-even F16 store. The kernels are built with -fmad=false, so every multiply and add is a separate
/// IEEE F32 operation, as here: the GPU test (<see cref="CudaLoraDeltaF16ActKernelTests"/>) asserts the kernel equals this bit for bit, and
/// <see cref="LoraDeltaF16ActReferenceTests"/> (no device) proves this arithmetic against the CPU <see cref="LoraDelta"/> path.
/// </summary>
internal static class LoraDeltaF16ActReference
{
    public const int Block = 128, Rows = 4;

    public enum Tmp { F32 = 0, Bf16 = 1, Bf16Truncate = 2 }

    /// <summary>Deliberately wrong variants, to show the comparisons that use this reference can fail.</summary>
    public enum Mutant { None, XStrideIsOutDim, YStrideIsInDim, DropScale, RankOffByOne, TruncateF16Store, TransposedA }

    public static float Factor(ushort bits, bool bf16) => bf16 ? BitConverter.UInt32BitsToSingle((uint)bits << 16) : (float)BitConverter.UInt16BitsToHalf(bits);

    private static ushort TmpBits(float v, Tmp mode) => mode == Tmp.Bf16Truncate ? (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16) : OlalaOps.ToBf16(v);

    /// <summary>Truncating F32 -> F16 (toward zero), the wrong store a mutant uses.</summary>
    private static Half TruncateToHalf(float v)
    {
        Half h = (Half)v;
        if (!float.IsFinite(v) || (float)h == v) return h;
        return MathF.Abs((float)h) > MathF.Abs(v) ? BitConverter.UInt16BitsToHalf((ushort)(BitConverter.HalfToUInt16Bits(h) - 1)) : h;
    }

    /// <summary>Stage 1 for one (row, r): the kernel's reduction order.</summary>
    public static float Reduce(ReadOnlySpan<Half> x, ReadOnlySpan<ushort> b, int t, int r, int inDim, int xStride, bool factorsBf16)
    {
        Span<float> part = stackalloc float[Block];
        for (int tid = 0; tid < Block; tid++)
        {
            float acc = 0f;
            for (int k = tid; k < inDim; k += Block)
            {
                float bv = Factor(b[r * inDim + k], factorsBf16);
                float p = bv * (float)x[t * xStride + k];
                acc += p;
            }
            part[tid] = acc;
        }
        float s = 0f;
        Span<float> v = stackalloc float[32], n = stackalloc float[32];
        for (int w = 0; w < Block / 32; w++)
        {
            part.Slice(w * 32, 32).CopyTo(v);
            for (int o = 16; o > 0; o >>= 1)
            {
                for (int lane = 0; lane < 32; lane++) n[lane] = v[lane] + (lane + o < 32 ? v[lane + o] : v[lane]);
                n.CopyTo(v);
            }
            s += v[0];
        }
        return s;
    }

    /// <summary><c>y = rn_f16(y + scale * A (B x))</c> in place, as the two kernels compute it.</summary>
    public static void Apply(ReadOnlySpan<Half> x, ReadOnlySpan<ushort> b, ReadOnlySpan<ushort> a, Span<Half> y, int rows, int inDim, int outDim, int rank, float scale,
        Tmp tmpMode = Tmp.F32, bool factorsBf16 = false, Mutant mutant = Mutant.None)
    {
        int xStride = mutant == Mutant.XStrideIsOutDim ? outDim : inDim, yStride = mutant == Mutant.YStrideIsInDim ? inDim : outDim;
        if (mutant == Mutant.DropScale) scale = 1f;
        int rankA = mutant == Mutant.RankOffByOne && rank > 1 ? rank - 1 : rank;
        var tmp = new float[rows * rank];
        for (int t = 0; t < rows; t++)
            for (int r = 0; r < rank; r++)
            {
                float s = Reduce(x, b, t, r, inDim, xStride, factorsBf16);
                tmp[t * rank + r] = tmpMode == Tmp.F32 ? s : BitConverter.UInt32BitsToSingle((uint)TmpBits(s, tmpMode) << 16);   // stored narrow, widened on read
            }
        for (int t = 0; t < rows; t++)
            for (int m = 0; m < outDim; m++)
            {
                float acc = 0f;
                for (int r = 0; r < rankA; r++)
                {
                    float av = Factor(mutant == Mutant.TransposedA ? a[(r * outDim + m) % a.Length] : a[m * rank + r], factorsBf16);
                    float p = av * tmp[t * rank + r];
                    acc += p;
                }
                int yi = t * yStride + m;
                float d = scale * acc;
                float sum = (float)y[yi] + d;
                y[yi] = mutant == Mutant.TruncateF16Store ? TruncateToHalf(sum) : (Half)sum;
            }
    }
}

/// <summary>
/// Device-free proof of the F16-activation LoRA delta arithmetic (#2143): the scalar model of the kernels (<see cref="LoraDeltaF16ActReference"/>) against the CPU
/// <see cref="LoraDelta"/> path over the same F16-rounded inputs, for non-square projections, row counts off the 4-row tile, widths off the 128-thread stride and ranks from 1 to
/// 48; the F16 store's rounding (ties to even, overflow); both tmp modes; BF16 factors; and mutants of the model that the comparison must reject. The bound is half an F16 ULP of
/// the result (the store) plus an F32 accumulation term that scales with the reduction lengths, not a fixed epsilon.
/// </summary>
public sealed unsafe class LoraDeltaF16ActReferenceTests
{
    private readonly ITestOutputHelper _out;
    public LoraDeltaF16ActReferenceTests(ITestOutputHelper output) => _out = output;

    internal sealed class Case
    {
        public int Rows, In, Out, Rank;
        public float Scale;
        public Half[] X = null!, Y0 = null!;
        public ushort[] A = null!, B = null!;   // F16 bits
    }

    internal static Case Make(int rows, int inDim, int outDim, int rank, float scale, int seed, float amp = 0.5f)
    {
        var rng = new Random(seed);
        float R() => (float)(rng.NextDouble() * 2 - 1);
        Half[] H(int n, float a) => Enumerable.Range(0, n).Select(_ => (Half)(R() * a)).ToArray();
        ushort[] Bits(int n, float a) => Enumerable.Range(0, n).Select(_ => BitConverter.HalfToUInt16Bits((Half)(R() * a))).ToArray();
        return new Case { Rows = rows, In = inDim, Out = outDim, Rank = rank, Scale = scale, X = H(rows * inDim, 1f), Y0 = H(rows * outDim, 2f), B = Bits(rank * inDim, amp), A = Bits(outDim * rank, amp) };
    }

    /// <summary>The CPU LoRA delta (<see cref="LoraDelta"/>, the F32 <c>Apply</c>) on the same values widened to F32, and the magnitude <c>|scale| sum_r |A| sum_k |B||x|</c> per output.</summary>
    internal static (float[] Y, double[] Mag) Cpu(Case c)
    {
        float[] x = c.X.Select(h => (float)h).ToArray(), y = c.Y0.Select(h => (float)h).ToArray();
        float[] b = c.B.Select(u => (float)BitConverter.UInt16BitsToHalf(u)).ToArray(), a = c.A.Select(u => (float)BitConverter.UInt16BitsToHalf(u)).ToArray();
        fixed (float* px = x, pb = b, pa = a, py = y) LoraDelta.Apply(px, pb, pa, py, c.Rows, c.In, c.Out, c.Rank, c.Scale);
        var mag = new double[c.Rows * c.Out];
        var tm = new double[c.Rank];
        for (int t = 0; t < c.Rows; t++)
        {
            for (int r = 0; r < c.Rank; r++)
            {
                double s = 0;
                for (int k = 0; k < c.In; k++) s += Math.Abs((double)b[r * c.In + k] * x[t * c.In + k]);
                tm[r] = s;
            }
            for (int m = 0; m < c.Out; m++)
            {
                double d = 0;
                for (int r = 0; r < c.Rank; r++) d += Math.Abs(a[m * c.Rank + r]) * tm[r];
                mag[t * c.Out + m] = Math.Abs(c.Scale) * d;
            }
        }
        return (y, mag);
    }

    /// <summary>Half an F16 ULP at <paramref name="v"/> (the round-to-nearest store's worst error).</summary>
    internal static double HalfUlp16(double v)
    {
        double av = Math.Abs(v);
        if (av < Math.Pow(2, -14)) return Math.Pow(2, -25);                 // subnormal spacing 2^-24
        return Math.Pow(2, Math.Floor(Math.Log2(av)) - 11);
    }

    /// <summary>Worst (error / allowed) over the outputs; &lt;= 1 passes. Allowed: the F16 store (half an ULP at the larger of the two values, so a result that rounds across a binade is covered) plus the F32 accumulation of both reductions.</summary>
    internal static double WorstRatio(Case c, ReadOnlySpan<Half> got, float[] cpu, double[] mag, double extraPerMag = 0)
    {
        double worst = 0, eps = Math.Pow(2, -24), len = c.In + c.Rank;
        for (int i = 0; i < got.Length; i++)
        {
            double g = (float)got[i];
            if (double.IsInfinity(g) || double.IsNaN(g)) return double.PositiveInfinity;
            double allowed = HalfUlp16(Math.Max(Math.Abs(cpu[i]), Math.Abs(g))) + 4 * eps * len * mag[i] + 4 * eps * Math.Abs(cpu[i]) + extraPerMag * mag[i] + 1e-30;
            worst = Math.Max(worst, Math.Abs((double)(float)got[i] - cpu[i]) / allowed);
        }
        return worst;
    }

    private static Half[] RunRef(Case c, LoraDeltaF16ActReference.Tmp tmp = LoraDeltaF16ActReference.Tmp.F32, LoraDeltaF16ActReference.Mutant mutant = LoraDeltaF16ActReference.Mutant.None, float? scale = null)
    {
        var y = (Half[])c.Y0.Clone();
        LoraDeltaF16ActReference.Apply(c.X, c.B, c.A, y, c.Rows, c.In, c.Out, c.Rank, scale ?? c.Scale, tmp, factorsBf16: false, mutant);
        return y;
    }

    public static IEnumerable<object[]> Shapes() =>
    [
        [1, 24, 10, 3],      // the MLA fixture's sites: q_a
        [5, 10, 30, 3],      // q_b
        [5, 24, 16, 3],      // kv_a_proj_with_mqa
        [6, 12, 36, 3],      // kv_b
        [5, 18, 24, 3],      // o
        [1, 5120, 1536, 16], // DeepSeek-V2 q_a at decode
        [3, 512, 4096, 8],   // kv_b-like: narrow in, wide out, rows off the 4-row tile
        [9, 257, 129, 32],   // widths off the 128-thread stride and the 128-wide output block
        [17, 129, 1, 4],     // out = 1
        [4, 100, 70, 48],    // rank above 32
        [2, 1, 1, 1],
        [7, 300, 200, 1],
    ];

    /// <summary>The kernel's arithmetic equals the CPU LoRA delta on the same F16-rounded inputs, to half an F16 ULP of the result plus a length-scaled F32 term.</summary>
    [Theory]
    [MemberData(nameof(Shapes))]
    public void Reference_MatchesCpuLoraDelta(int rows, int inDim, int outDim, int rank)
    {
        var c = Make(rows, inDim, outDim, rank, 0.7f, 100 + rows * 31 + rank + inDim);
        var (cpu, mag) = Cpu(c);
        Half[] got = RunRef(c);
        double ratio = WorstRatio(c, got, cpu, mag);
        int moved = 0;
        for (int i = 0; i < got.Length; i++) if (got[i] != c.Y0[i]) moved++;
        _out.WriteLine($"rows {rows} in {inDim} out {outDim} rank {rank}: worst error / bound {ratio:F3}, {moved}/{got.Length} outputs moved");
        Assert.True(ratio <= 1.0, $"scalar model of the kernel is {ratio:F2}x outside the bound against the CPU LoRA delta");
        Assert.True(moved > got.Length / 2 || got.Length < 4, "the delta did not move the outputs: the comparison would be vacuous");
    }

    /// <summary>Each wrong variant of the model must fall outside the bound the right one meets (on a non-square case, so a stride mix-up cannot hide).</summary>
    [Theory]
    [InlineData(nameof(LoraDeltaF16ActReference.Mutant.XStrideIsOutDim))]
    [InlineData(nameof(LoraDeltaF16ActReference.Mutant.YStrideIsInDim))]
    [InlineData(nameof(LoraDeltaF16ActReference.Mutant.DropScale))]
    [InlineData(nameof(LoraDeltaF16ActReference.Mutant.RankOffByOne))]
    [InlineData(nameof(LoraDeltaF16ActReference.Mutant.TruncateF16Store))]
    [InlineData(nameof(LoraDeltaF16ActReference.Mutant.TransposedA))]
    public void Mutants_OfTheModel_FailTheCpuComparison(string mutantName)
    {
        var mutant = Enum.Parse<LoraDeltaF16ActReference.Mutant>(mutantName);
        // Non-square on purpose. in > out for the x-stride mutant and in < out for the others, so a wrong stride stays inside the buffers and is caught by value, not by a range check.
        bool wide = mutant == LoraDeltaF16ActReference.Mutant.XStrideIsOutDim;
        var c = Make(rows: 6, inDim: wide ? 40 : 24, outDim: wide ? 24 : 40, rank: 5, scale: 0.7f, seed: 4242);
        var (cpu, mag) = Cpu(c);
        Assert.True(WorstRatio(c, RunRef(c), cpu, mag) <= 1.0, "control: the right model must pass");
        double ratio = WorstRatio(c, RunRef(c, mutant: mutant), cpu, mag);
        _out.WriteLine($"{mutant}: worst error / bound {ratio:F1}");
        Assert.True(ratio > 1.0, $"{mutant} survived the CPU comparison (ratio {ratio:F3})");
    }

    /// <summary>The F16 store rounds to nearest, ties to even, and overflows to infinity: single-term cases whose exact sum is known.</summary>
    [Theory]
    [InlineData(1.0f, 0.00048828125f, 1.0f)]                 // + half an ULP (2^-11): tie, 1.0 is even
    [InlineData(1.0009765625f, 0.00048828125f, 1.001953125f)]// 1 + 2^-10 is odd: the tie rounds up to 1 + 2^-9
    [InlineData(1.0f, 0.000732421875f, 1.0009765625f)]       // + 0.75 ULP: up
    [InlineData(1.0f, 0.000244140625f, 1.0f)]                // + 0.25 ULP: down
    [InlineData(-1.0f, -0.000732421875f, -1.0009765625f)]
    [InlineData(65504f, 16f, float.PositiveInfinity)]        // the tie at the top of the range rounds to infinity
    [InlineData(65504f, 8f, 65504f)]
    [InlineData(0f, 0.25f, 0.25f)]
    public void F16Store_RoundsToNearestEven(float y0, float delta, float expected)
    {
        // rank 1, in 1, out 1: tmp = B * x = delta (B = 1), y = y0 + 1 * (A * tmp) with A = 1; delta is F16-representable or a power of two.
        Half[] x = [(Half)delta], y = [(Half)y0];
        Assert.Equal(delta, (float)x[0]);
        ushort one = BitConverter.HalfToUInt16Bits((Half)1f);
        LoraDeltaF16ActReference.Apply(x, [one], [one], y, 1, 1, 1, 1, 1f);
        Assert.Equal(expected, (float)y[0]);
    }

    /// <summary>BF16 tmp: the result stays within the BF16 rounding of the stage-1 partials (2^-9 relative each) of the F32-tmp result, really differs from it, and truncation is not rounding.</summary>
    [Theory]
    [InlineData(5, 24, 16, 3)]
    [InlineData(9, 257, 129, 32)]
    [InlineData(3, 512, 4096, 8)]
    public void Bf16Tmp_IsWithinItsRoundingOfF32Tmp_AndIsNotTruncation(int rows, int inDim, int outDim, int rank)
    {
        var c = Make(rows, inDim, outDim, rank, 0.7f, 900 + rows + rank);
        var (cpu, mag) = Cpu(c);
        Half[] f32 = RunRef(c), bf = RunRef(c, LoraDeltaF16ActReference.Tmp.Bf16), tr = RunRef(c, LoraDeltaF16ActReference.Tmp.Bf16Truncate);
        // |tmp_r - bf16(tmp_r)| <= 2^-9 |tmp_r| <= 2^-9 sum_k |B||x|, so the output moves by at most 2^-9 * mag.
        double ratio = WorstRatio(c, bf, cpu, mag, extraPerMag: Math.Pow(2, -9));
        int differs = 0, trDiffers = 0;
        for (int i = 0; i < bf.Length; i++) { if (bf[i] != f32[i]) differs++; if (tr[i] != bf[i]) trDiffers++; }
        _out.WriteLine($"BF16 tmp: worst error / bound {ratio:F3}; {differs}/{bf.Length} outputs differ from F32 tmp; truncation differs on {trDiffers}");
        Assert.True(ratio <= 1.0, $"BF16 tmp is {ratio:F2}x outside its rounding bound");
        Assert.True(differs > 0, "BF16 tmp never changed an output");
        Assert.True(trDiffers > 0, "truncating the tmp gave the rounded result everywhere: the rounding is unobservable on this case");
    }

    /// <summary>BF16 factor bits are read as BF16: with factor values exact in both formats the result is bit-identical to the F16-factor run, and reading them as the wrong format is not.</summary>
    [Fact]
    public void Bf16Factors_AreReadAsBf16()
    {
        var c = Make(rows: 5, inDim: 40, outDim: 24, rank: 4, scale: 0.7f, seed: 77);
        // Quantise the factors to 1/64 steps in [-0.5, 0.5]: 7 significant bits, exact as F16 and as BF16.
        ushort Q16(ushort bits) => BitConverter.HalfToUInt16Bits((Half)(MathF.Round((float)BitConverter.UInt16BitsToHalf(bits) * 64f) / 64f));
        c.A = c.A.Select(Q16).ToArray(); c.B = c.B.Select(Q16).ToArray();
        ushort[] ToBf(ushort[] f16) => f16.Select(u => (ushort)(BitConverter.SingleToUInt32Bits((float)BitConverter.UInt16BitsToHalf(u)) >> 16)).ToArray();
        ushort[] aBf = ToBf(c.A), bBf = ToBf(c.B);
        for (int i = 0; i < aBf.Length; i++) Assert.Equal((float)BitConverter.UInt16BitsToHalf(c.A[i]), LoraDeltaF16ActReference.Factor(aBf[i], true));
        Half[] f16 = RunRef(c), bf = (Half[])c.Y0.Clone(), wrong = (Half[])c.Y0.Clone();
        LoraDeltaF16ActReference.Apply(c.X, bBf, aBf, bf, c.Rows, c.In, c.Out, c.Rank, c.Scale, factorsBf16: true);
        LoraDeltaF16ActReference.Apply(c.X, bBf, aBf, wrong, c.Rows, c.In, c.Out, c.Rank, c.Scale, factorsBf16: false);
        Assert.Equal(f16, bf);
        Assert.NotEqual(f16, wrong);
    }

    /// <summary>A zero scale leaves y bit-identical (no y here is a negative zero), and a doubled scale is told apart from the single one by the bound.</summary>
    [Fact]
    public void ScaleIsApplied_Once()
    {
        var c = Make(rows: 4, inDim: 24, outDim: 30, rank: 3, scale: 0.7f, seed: 5);
        Half[] zero = RunRef(c, scale: 0f);
        Assert.Equal(c.Y0, zero);
        var (cpu, mag) = Cpu(c);
        c.Scale = 1.4f;
        var (cpu2, mag2) = Cpu(c);
        Assert.True(WorstRatio(c, RunRef(c), cpu2, mag2) <= 1.0);
        Assert.True(WorstRatio(c, RunRef(c), cpu, mag) > 1.0, "doubling the scale stayed within the bound of the single-scale result");
    }

    /// <summary>The per-site scratch of the CUDA MLA hook is the stage-1 tmp only: its size for the shapes quoted in the PR.</summary>
    [Theory]
    [InlineData(1, 16, false, 64L)]                 // decode, rank 16, F32 tmp
    [InlineData(1, 16, true, 32L)]
    [InlineData(4096, 16, false, 262144L)]          // 4096-row prefill, rank 16: 256 KiB (the removed F32 shadow of kv_b's y was 512 MiB)
    [InlineData(4096, 16, true, 131072L)]
    [InlineData(4096, 64, false, 1048576L)]
    [InlineData(3000, 8, false, 131072L)]           // rows round up to 4096
    public void TmpScratchBytes_AreRowsTimesRank(int rows, int rank, bool bf16, long expected)
        => Assert.Equal(expected, DotLLM.Cuda.CudaMlaLoraHook.TmpBytesFor(rows, rank, bf16));
}
