using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cpu.Kernels;

/// <summary>
/// #2239 / #1107 rule 1: the MoE router is a Q8_0 matrix on every device. These tests pin the CPU arithmetic of the DEFAULT path
/// (<see cref="MoeSwiGluMlp.Route"/> with <c>gateWeightsQ8</c>) against an independent scalar reference, and prove it is not the F32 router or the F32-activation variant:
/// the three differ by far more than the tolerance on this data, so a wrong block scale, a missing activation quantisation or a skipped router would fail here.
/// </summary>
[Collection("MoeRouterFormat")]
public sealed unsafe class MoeRouterNarrowingTests
{
    private const int E = 16, H = 512;
    private readonly ITestOutputHelper _out;
    public MoeRouterNarrowingTests(ITestOutputHelper output) => _out = output;

    private static float[] Gaussian(int n, int seed, double std)
    {
        var rng = new Random(seed); var r = new float[n];
        for (int i = 0; i < n; i++)
        {
            double u1 = 1 - rng.NextDouble(), u2 = rng.NextDouble();
            r[i] = (float)(std * Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
        }
        return r;
    }

    /// <summary>Independent scalar Q8_0 activation quantiser: d = amax / 127 (stored as F16), q = round-half-even(x / d).</summary>
    private static (sbyte[] q, float[] d) QuantizeAct(ReadOnlySpan<float> x)
    {
        int nb = x.Length / 32; var q = new sbyte[x.Length]; var d = new float[nb];
        for (int b = 0; b < nb; b++)
        {
            float amax = 0; for (int j = 0; j < 32; j++) amax = Math.Max(amax, Math.Abs(x[b * 32 + j]));
            float dd = amax / 127f; d[b] = (float)(Half)dd; float id = dd == 0 ? 0 : 1f / dd;
            for (int j = 0; j < 32; j++) q[b * 32 + j] = (sbyte)Math.Clamp((int)MathF.Round(x[b * 32 + j] * id, MidpointRounding.ToEven), -127, 127);
        }
        return (q, d);
    }

    /// <summary>Reference logits of a Q8_0 weight matrix (read from its raw blocks) against one activation row. <paramref name="actQ8"/> false = F32 activations (the contract), true = Q8-quantised activations (the variant a mutant would use).</summary>
    private static double[] RefLogits(byte[] w, float[] x, bool actQ8)
    {
        int nb = H / 32; var (xq, xd) = QuantizeAct(x); var r = new double[E];
        for (int e = 0; e < E; e++)
        {
            double acc = 0;
            for (int b = 0; b < nb; b++)
            {
                int off = (e * nb + b) * 34;
                double dw = (double)BitConverter.ToHalf(w, off), s = 0;
                for (int j = 0; j < 32; j++)
                {
                    sbyte qw = (sbyte)w[off + 2 + j];
                    s += actQ8 ? (double)qw * xq[b * 32 + j] * xd[b] : (double)qw * x[b * 32 + j];
                }
                acc += dw * s;
            }
            r[e] = acc;
        }
        return r;
    }

    private static double[] RefLogitsF32(float[] w, float[] x)
    {
        var r = new double[E];
        for (int e = 0; e < E; e++) { double acc = 0; for (int i = 0; i < H; i++) acc += (double)w[e * H + i] * x[i]; r[e] = acc; }
        return r;
    }

    /// <summary>Route with k = E (every expert selected), no renormalisation: the assignment weights are softmax(logits), so log(w_e / w_0) = logit_e - logit_0.</summary>
    private static double[][] RouteLogitDiffs(float[] gate, float[] hidden, int seqLen, nint q8, ComputeThreadPool? pool)
    {
        int total = seqLen * E;
        var ae = new int[total]; var aw = new float[total]; var cur = new int[E + 1]; var bt = new int[total]; var bs = new int[total]; var uq = new int[E];
        MoeSwiGluMlp.Route(hidden, gate, ae, aw, cur, bt, bs, uq, E, E, H, seqLen, normTopKProb: false, pool: pool, gateWeightsQ8: q8);
        var res = new double[seqLen][];
        for (int t = 0; t < seqLen; t++)
        {
            var w = new double[E];
            for (int j = 0; j < E; j++) w[ae[t * E + j]] = aw[t * E + j];
            res[t] = new double[E];
            for (int e = 0; e < E; e++) res[t][e] = Math.Log(w[e] / w[0]);
        }
        return res;
    }

    private static double MaxAbsDiff(double[] a, double[] b)
    {
        double m = 0; for (int e = 0; e < E; e++) m = Math.Max(m, Math.Abs((a[e] - a[0]) - (b[e] - b[0]))); return m;
    }

    [Theory]
    [InlineData(1, false)]
    [InlineData(5, false)]
    [InlineData(5, true)]
    public void OptInQ8Router_MatchesScalarQ8Reference_AndNotF32OrF32Activations(int seqLen, bool usePool)
    {
        try
        {
        MoeRouterNarrowing.FormatOverride = QuantizationType.Q8_0;   // Q8_0 is opt-in (default is F32)
        var gate = Gaussian(E * H, 11, 1.0 / Math.Sqrt(H));
        var hidden = Gaussian(seqLen * H, 12, 1.0);
        byte[] wq = Quantize.FromFloat32(gate, (long)E * H, QuantizationType.Q8_0);
        MoeRouterNarrowing.Q8Router? slot = null;
        nint q8 = MoeRouterNarrowing.GetQ8(gate, E, H, ref slot);
        Assert.NotEqual(0, q8);
        // the cached copy holds exactly the independently quantised bytes
        Assert.True(new ReadOnlySpan<byte>((void*)q8, wq.Length).SequenceEqual(wq));

        using var pool = usePool ? new ComputeThreadPool(4) : null;
        var got = RouteLogitDiffs(gate, hidden, seqLen, q8, pool);
        var f32Router = RouteLogitDiffs(gate, hidden, seqLen, 0, pool);
        double worstRef = 0, minGapF32Act = double.MaxValue, minGapF32 = double.MaxValue;
        for (int t = 0; t < seqLen; t++)
        {
            var x = hidden.AsSpan(t * H, H).ToArray();
            double[] refQ8 = RefLogits(wq, x, actQ8: false), refF32Act = RefLogits(wq, x, actQ8: true), refF32 = RefLogitsF32(gate, x);   // contract: Q8_0 weights, F32 activations (refF32Act here = the Q8-activation variant)
            worstRef = Math.Max(worstRef, MaxAbsDiff(got[t], refQ8));
            minGapF32Act = Math.Min(minGapF32Act, MaxAbsDiff(refQ8, refF32Act));
            minGapF32 = Math.Min(minGapF32, MaxAbsDiff(refQ8, refF32));
            Assert.True(MaxAbsDiff(f32Router[t], refF32) < 1e-4, "the F32 router path matches the F32 reference (control)");
        }
        _out.WriteLine($"T={seqLen} pool={usePool}: |route - Q8ref| {worstRef:E2}; gaps: contract vs Q8-activation {minGapF32Act:E2}, vs F32 router {minGapF32:E2}");
        Assert.True(worstRef < 2e-5, $"Q8 router logits (F32 activations) deviate from the scalar reference by {worstRef:E2}");
        Assert.True(minGapF32Act > 20 * 2e-5, $"precondition: quantising the activation (the Q8-activation variant) must matter on this data (gap {minGapF32Act:E2}), else an F32-input mutant survives");
        Assert.True(minGapF32 > 20 * 2e-5, $"precondition: Q8 vs F32 router must differ (gap {minGapF32:E2}), else a skipped router survives");
        }
        finally { MoeRouterNarrowing.FormatOverride = null; }
    }

    [Fact]
    public void Resolve_Q8IsOptIn_OddWidthsKeepF32_DefaultWithoutDataIsF32()
    {
        string? priorVk = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER");
        try
        {
            MoeRouterNarrowing.FormatOverride = null;
            Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER", null);
            Environment.SetEnvironmentVariable("DOTLLM_MOE_ROUTER", null);
            Assert.Equal(QuantizationType.F32, MoeRouterNarrowing.Resolve(2048));   // no router data to prove BF16 is lossless: F32 (the BF16 default is in MoeRouterBf16Tests)
            MoeRouterNarrowing.Q8Router? none = null;
            Assert.Equal(0, MoeRouterNarrowing.GetQ8(Gaussian(E * H, 1, 1), E, H, ref none));   // default: no Q8 pointer, the host keeps the F32 router
            Assert.Null(none);
            Environment.SetEnvironmentVariable("DOTLLM_MOE_ROUTER", "f32");
            Assert.Equal(QuantizationType.F32, MoeRouterNarrowing.Resolve(2048));
            Environment.SetEnvironmentVariable("DOTLLM_MOE_ROUTER", "q8_0");
            Assert.Equal(QuantizationType.Q8_0, MoeRouterNarrowing.Resolve(2048));
            Assert.Equal(QuantizationType.F32, MoeRouterNarrowing.Resolve(48));   // not a multiple of 32
            MoeRouterNarrowing.Q8Router? slot = null;
            Assert.NotEqual(0, MoeRouterNarrowing.GetQ8(Gaussian(E * H, 1, 1), E, H, ref slot));
            Assert.NotNull(slot);
            Environment.SetEnvironmentVariable("DOTLLM_MOE_ROUTER", null);
            Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER", "q8_0");   // legacy spelling opts in too
            Assert.Equal(QuantizationType.Q8_0, MoeRouterNarrowing.Resolve(2048));
        }
        finally { Environment.SetEnvironmentVariable("DOTLLM_MOE_ROUTER", null); Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER", priorVk); MoeRouterNarrowing.FormatOverride = null; }
    }
}
