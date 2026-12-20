using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cpu.Kernels;

/// <summary>
/// #2239 / #1107 rule 1: the MoE router is stored BF16 by default (when the F32 router is exactly BF16, as in the Qwen4-35B-A3B GGUF) and read in place on the CPU.
/// Pins (a) the resolver, (b) the resident bytes (2 per element, no F32 copy built), (c) the Route arithmetic against a double reference built from the BF16 bytes,
/// and carries the controls that make each bound able to fail (a truncated-mantissa narrowing, a skipped router, the wrong activation contract).
/// </summary>
[Collection("MoeRouterFormat")]
public sealed unsafe class MoeRouterBf16Tests
{
    private const int E = 16, H = 512;
    private readonly ITestOutputHelper _out;
    public MoeRouterBf16Tests(ITestOutputHelper output) => _out = output;

    private static float[] Gaussian(int n, int seed, double std)
    {
        var rng = new Random(seed); var r = new float[n];
        for (int i = 0; i < n; i++) r[i] = (float)(std * Math.Sqrt(-2 * (Math.Log(1 - rng.NextDouble()))) * Math.Cos(2 * Math.PI * rng.NextDouble()));
        return r;
    }

    /// <summary>Rounds each value to the nearest BF16 and widens it back: an F32 router that is exactly BF16 (what the real GGUF stores).</summary>
    private static float[] ExactBf16(float[] v)
    {
        var bytes = MoeRouterNarrowing.ToBf16(v, v.Length); var r = new float[v.Length];
        for (int i = 0; i < r.Length; i++) r[i] = BitConverter.UInt32BitsToSingle((uint)(bytes[2 * i] | bytes[2 * i + 1] << 8) << 16);
        return r;
    }

    /// <summary>Wrong narrowing a plausible bug would produce: keep only the top 4 mantissa bits (truncate, no rounding).</summary>
    private static float[] TruncateMantissa(float[] v)
    {
        var r = new float[v.Length];
        for (int i = 0; i < r.Length; i++) r[i] = BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(v[i]) & 0xFFF00000u);
        return r;
    }

    private static double[][] RouteLogitDiffs(float[] gate, float[] hidden, int seqLen, nint bf16, ComputeThreadPool? pool)
    {
        int total = seqLen * E;
        var ae = new int[total]; var aw = new float[total]; var cur = new int[E + 1]; var bt = new int[total]; var bs = new int[total]; var uq = new int[E];
        MoeSwiGluMlp.Route(hidden, gate, ae, aw, cur, bt, bs, uq, E, E, H, seqLen, normTopKProb: false, pool: pool, gateWeightsBf16: bf16);
        var res = new double[seqLen][];
        for (int t = 0; t < seqLen; t++)
        {
            var w = new double[E];
            for (int j = 0; j < E; j++) w[ae[t * E + j]] = aw[t * E + j];
            res[t] = new double[E];
            for (int e = 0; e < E; e++) res[t][e] = Math.Log(w[e] / w[0]) ;
        }
        return res;
    }

    private static double[] RefLogits(float[] w, float[] x)
    {
        var r = new double[E];
        for (int e = 0; e < E; e++) { double acc = 0; for (int i = 0; i < H; i++) acc += (double)w[e * H + i] * x[i]; r[e] = acc; }
        return r;
    }

    private static double MaxAbsDiff(double[] a, double[] b)
    {
        double m = 0; for (int e = 0; e < E; e++) m = Math.Max(m, Math.Abs((a[e] - a[0]) - (b[e] - b[0]))); return m;
    }

    [SkippableFact]
    public void Resolve_DefaultIsBf16_OnlyWhenLossless_ExplicitFormatsWin()
    {
        // The environment is never touched (tests run in parallel): DOTLLM_MOE_ROUTER unset in CI is the default under test, the explicit values go through the thread-local override.
        Assert.Null(MoeRouterNarrowing.ParseEnvValue(null));
        Assert.Equal(QuantizationType.F32, MoeRouterNarrowing.ParseEnvValue("f32"));
        Assert.Equal(QuantizationType.BF16, MoeRouterNarrowing.ParseEnvValue("BF16"));
        Assert.Equal(QuantizationType.F16, MoeRouterNarrowing.ParseEnvValue("f16"));
        Assert.Equal(QuantizationType.Q8_0, MoeRouterNarrowing.ParseEnvValue("q8_0"));
        Assert.Null(MoeRouterNarrowing.ParseEnvValue("nonsense"));
        try
        {
            MoeRouterNarrowing.FormatOverride = null;
            Skip.If(Environment.GetEnvironmentVariable("DOTLLM_MOE_ROUTER") is not null || Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER") is not null, "router format set in the environment");
            var exact = ExactBf16(Gaussian(E * H, 1, 0.05)); var inexact = Gaussian(E * H, 1, 0.05);
            Assert.False(MoeRouterNarrowing.IsExactlyBf16(inexact));
            Assert.True(MoeRouterNarrowing.IsExactlyBf16(exact));
            Assert.Equal(QuantizationType.BF16, MoeRouterNarrowing.Resolve(H, exact));      // the default: lossless BF16
            Assert.Equal(QuantizationType.F32, MoeRouterNarrowing.Resolve(H, inexact));     // would round: stays F32 (needs an explicit opt-in)
            Assert.Equal(QuantizationType.F32, MoeRouterNarrowing.Resolve(H));              // no data, no narrowing
            Assert.Equal(QuantizationType.F32, MoeRouterNarrowing.Resolve(H + 1, exact));   // odd width
            MoeRouterNarrowing.FormatOverride = QuantizationType.F32;
            Assert.Equal(QuantizationType.F32, MoeRouterNarrowing.Resolve(H, exact));       // A/B toggle
            MoeRouterNarrowing.FormatOverride = QuantizationType.BF16;
            Assert.Equal(QuantizationType.BF16, MoeRouterNarrowing.Resolve(H, inexact));    // explicit: rounds (diagnostic)
            MoeRouterNarrowing.FormatOverride = QuantizationType.Q8_0;
            Assert.Equal(QuantizationType.Q8_0, MoeRouterNarrowing.Resolve(H, exact));
        }
        finally { MoeRouterNarrowing.FormatOverride = null; }
    }

    [SkippableFact]
    public void ResidentBytes_AreTwoPerElement_AndNoCopyIsBuiltForAnInexactRouter()
    {
        MoeRouterNarrowing.FormatOverride = null;
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_MOE_ROUTER") is not null || Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER") is not null, "router format set in the environment");
        try
        {
            var exact = ExactBf16(Gaussian(E * H, 2, 0.05));
            MoeRouterNarrowing.Q8Router? slot = null; int decided = 0;
            nint p = MoeRouterNarrowing.GetBf16(exact, E, H, ref slot, ref decided);
            Assert.NotEqual(0, p);
            Assert.NotNull(slot);
            Assert.Equal((long)E * H * 2, slot!.Bytes);                       // 2 bytes per element resident: half of the F32 router, never a wider copy
            Assert.Equal(1, decided);
            Assert.Equal(p, MoeRouterNarrowing.GetBf16(exact, E, H, ref slot, ref decided));   // cached: no rebuild
            // the resident bytes are the high half of every F32 word (exact), not a re-encoding
            var src = System.Runtime.InteropServices.MemoryMarshal.Cast<float, uint>(exact.AsSpan());
            for (int i = 0; i < src.Length; i += 37)
                Assert.Equal((ushort)(src[i] >> 16), *(ushort*)(p + 2 * i));

            MoeRouterNarrowing.Q8Router? slot2 = null; int decided2 = 0;
            Assert.Equal(0, MoeRouterNarrowing.GetBf16(Gaussian(E * H, 2, 0.05), E, H, ref slot2, ref decided2));   // would round: F32 stays, nothing built
            Assert.Null(slot2); Assert.Equal(2, decided2);
            MoeRouterNarrowing.FormatOverride = QuantizationType.F32;
            Assert.Equal(0, MoeRouterNarrowing.GetBf16(exact, E, H, ref slot, ref decided));   // the A/B toggle works on a layer whose BF16 copy already exists
        }
        finally { MoeRouterNarrowing.FormatOverride = null; }
    }

    [Fact]
    public void ToBf16_RoundsToNearestEven_NotTruncation()
    {
        // 1.0 + 3/256 sits above the BF16 midpoint (1 + 1/256) and must round UP; truncation would drop it. Exact ties round to even.
        float[] v = [1.0f + 3f / 256f, 1.0f + 1f / 256f, 1.0f + 3f / 128f + 1f / 256f, -2.0f - 5f / 128f, 0.1f];
        var b = MoeRouterNarrowing.ToBf16(v, v.Length);
        // reference: independent RNE using Half-free integer math
        for (int i = 0; i < v.Length; i++)
        {
            uint bits = BitConverter.SingleToUInt32Bits(v[i]); uint lower = bits & 0xFFFF; uint hi = bits >> 16;
            if (lower > 0x8000 || (lower == 0x8000 && (hi & 1) == 1)) hi++;
            Assert.Equal((ushort)hi, (ushort)(b[2 * i] | b[2 * i + 1] << 8));
        }
    }

    [SkippableTheory]
    [InlineData(1, false)]
    [InlineData(5, false)]
    [InlineData(5, true)]
    public void Bf16Router_MatchesDoubleReference_AndControlsFail(int seqLen, bool usePool)
    {
        MoeRouterNarrowing.FormatOverride = null;
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_MOE_ROUTER") is not null || Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER") is not null, "router format set in the environment");
        try
        {
            var gate = ExactBf16(Gaussian(E * H, 21, 1.0 / Math.Sqrt(H)));
            var hidden = Gaussian(seqLen * H, 22, 1.0);
            MoeRouterNarrowing.Q8Router? slot = null; int decided = 0;
            nint bf = MoeRouterNarrowing.GetBf16(gate, E, H, ref slot, ref decided);
            Assert.NotEqual(0, bf);
            using var pool = usePool ? new ComputeThreadPool(4) : null;
            var got = RouteLogitDiffs(Array.Empty<float>(), hidden, seqLen, bf, pool);   // gate span empty: the BF16 bytes are the only router the call can use
            var truncated = TruncateMantissa(gate);
            double worst = 0, minGapTrunc = double.MaxValue, minGapSkipped = double.MaxValue;
            for (int t = 0; t < seqLen; t++)
            {
                var x = hidden.AsSpan(t * H, H).ToArray();
                var reference = RefLogits(gate, x);
                worst = Math.Max(worst, MaxAbsDiff(got[t], reference));
                minGapTrunc = Math.Min(minGapTrunc, MaxAbsDiff(reference, RefLogits(truncated, x)));        // control: the truncated-mantissa router is far from the BF16 one
                minGapSkipped = Math.Min(minGapSkipped, MaxAbsDiff(reference, new double[E]));              // control: a skipped router (all-zero logits)
            }
            _out.WriteLine($"T={seqLen} pool={usePool}: |route - double ref| {worst:E2}; truncated-mantissa control gap {minGapTrunc:E2}; skipped-router gap {minGapSkipped:E2}");
            Assert.True(worst < 2e-5, $"BF16 router logits deviate from the double reference by {worst:E2}");
            Assert.True(minGapTrunc > 20 * 2e-5, $"precondition: a truncated-mantissa router must be distinguishable here (gap {minGapTrunc:E2})");
            Assert.True(minGapSkipped > 20 * 2e-5, $"precondition: a skipped router must be distinguishable here (gap {minGapSkipped:E2})");
            // and the bound really does fail on the wrong narrowing: route through the truncated bytes
            MoeRouterNarrowing.Q8Router? tslot = null; int td = 0;
            MoeRouterNarrowing.FormatOverride = QuantizationType.BF16;
            nint tb = MoeRouterNarrowing.GetBf16(truncated, E, H, ref tslot, ref td);
            var wrong = RouteLogitDiffs(Array.Empty<float>(), hidden, seqLen, tb, pool);
            double wrongWorst = 0; for (int t = 0; t < seqLen; t++) wrongWorst = Math.Max(wrongWorst, MaxAbsDiff(wrong[t], RefLogits(gate, hidden.AsSpan(t * H, H).ToArray())));
            Assert.True(wrongWorst > 20 * 2e-5, $"control: routing through a truncated-mantissa router must violate the bound (got {wrongWorst:E2})");
        }
        finally { MoeRouterNarrowing.FormatOverride = null; }
    }
}
