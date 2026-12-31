using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Weightless DoRA norm oracle (#2516): no model, no GGUF. A small NON-SQUARE F32 base (24 outputs x 40 inputs) with a per-tensor base scale K != 1 and a random rank-3 adapter; the reference
/// <c>g[o] = m[o] / sqrt(sum_i (K W0[o,i] + s sum_r A[o,r] B[r,i])^2)</c> is formed in double right here, and <see cref="DoraScaleCache"/>'s stored F16 g must match it, through BOTH base
/// representations (a pointer into the tensor, and a row reader as the Neutrino-2 sites use). Each mutant of the norm (the delta omitted, the wrong axis, a wrong s, the base scale dropped, the
/// magnitude not applied) must leave the reference by far more than F16 rounding: the assertion could not pass against any of them.
/// </summary>
public sealed unsafe class DoraRowNormWeightlessTests
{
    private const int Out = 24, In = 40, Rank = 3;
    private const float Alpha = 7f, K = 0.5f;
    private static float S => Alpha / Rank;

    private sealed class Sample : IDisposable
    {
        public readonly float[] W = new float[Out * In];
        public readonly float[] M = new float[Out];
        public readonly LoraAdapter Adapter = new("weightless", Rank, Alpha, ["fixture"]);
        private readonly GCHandle _pin;
        public nint Ptr => _pin.AddrOfPinnedObject();

        public Sample()
        {
            var rng = new Random(2516);
            for (int i = 0; i < W.Length; i++) W[i] = (float)(rng.NextDouble() * 2 - 1);
            nint a = LoraAdapter.AllocAligned((long)Out * Rank), b = LoraAdapter.AllocAligned((long)Rank * In), m = LoraAdapter.AllocAligned(Out * 4L);
            for (int i = 0; i < Out * Rank; i++) ((float*)a)[i] = (float)(rng.NextDouble() - 0.5);
            for (int i = 0; i < Rank * In; i++) ((float*)b)[i] = (float)(rng.NextDouble() - 0.5);
            for (int o = 0; o < Out; o++) ((float*)m)[o] = M[o] = (float)(0.7 + 0.6 * rng.NextDouble());
            Adapter.AddLayerWeights(0, "q_proj", new LoraLayerWeights(a, b, In, Out, MagnitudeHandle: m));
            _pin = GCHandle.Alloc(W, GCHandleType.Pinned);
        }

        public double[] Reference(bool deltaOnlyOmitted = false, double sScale = 1.0, double baseScale = K)
        {
            var w = Adapter.GetLayerWeights(0, "q_proj")!.Value;
            float* A = (float*)w.AHandle, B = (float*)w.BHandle;
            var g = new double[Out];
            for (int o = 0; o < Out; o++)
            {
                double ss = 0;
                for (int i = 0; i < In; i++)
                {
                    double d = 0; for (int r = 0; r < Rank; r++) d += (double)A[o * Rank + r] * B[r * In + i];
                    double v = baseScale * W[o * In + i] + (deltaOnlyOmitted ? 0 : sScale * S * d);
                    ss += v * v;
                }
                g[o] = M[o] / Math.Sqrt(ss);
            }
            return g;
        }

        public void Dispose() { _pin.Free(); Adapter.Dispose(); }
    }

    private static DoraBaseSite PointerSite(Sample s) => new(s.Ptr, QuantizationType.F32, Out, In, K);
    private static DoraBaseSite ReaderSite(Sample s) => new(0, default, Out, In, K, (row, dst) => new ReadOnlySpan<float>(s.W, row * In, In).CopyTo(dst));

    private static double[] Stored(Sample s, Func<Sample, DoraBaseSite> site, DoraScaleCache.DoraMutant mutant)
    {
        var cache = new DoraScaleCache(null) { Mutant = mutant };
        cache.Ensure(s.Adapter, "test", (_, _) => site(s));
        var h = cache.Snapshot(s.Adapter, 0, "q_proj", Out)!;
        return h.Select(x => (double)(float)x).ToArray();
    }

    private static double MaxRel(double[] got, double[] want) => got.Zip(want, (g, w) => Math.Abs(g - w) / w).Max();

    public static IEnumerable<object[]> Sites() { yield return ["pointer"]; yield return ["reader"]; }
    private static Func<Sample, DoraBaseSite> SiteOf(string kind) => kind == "pointer" ? PointerSite : ReaderSite;

    [Theory]
    [MemberData(nameof(Sites))]
    public void G_MatchesTheDoubleReference_ThroughPointerAndReader(string kind)
    {
        using var s = new Sample();
        double err = MaxRel(Stored(s, SiteOf(kind), DoraScaleCache.DoraMutant.None), s.Reference());
        Assert.True(err < 1.5e-3, $"g differs from the double reference by {err:E2} (F16 rounding is 4.9e-4)");
    }

    /// <summary>The negative controls the weightless test is for: every plausible wrong norm leaves the reference by far more than rounding (they would also fail the assertion above).</summary>
    [Theory]
    [InlineData("pointer", "DeltaOnlyNorm")]
    [InlineData("pointer", "WrongAxis")]
    [InlineData("pointer", "WrongScale")]
    [InlineData("pointer", "DropBaseScale")]
    [InlineData("pointer", "IgnoreMagnitude")]
    [InlineData("reader", "DeltaOnlyNorm")]
    [InlineData("reader", "WrongAxis")]
    [InlineData("reader", "WrongScale")]
    [InlineData("reader", "DropBaseScale")]
    [InlineData("reader", "IgnoreMagnitude")]
    public void WrongNorms_AreCaught(string kind, string mutantName)
    {
        var mutant = Enum.Parse<DoraScaleCache.DoraMutant>(mutantName);
        using var s = new Sample();
        double err = MaxRel(Stored(s, SiteOf(kind), mutant), s.Reference());
        Assert.True(err > 0.02, $"{mutant} stayed within {err:E2} of the reference: the oracle cannot see it");
    }

    /// <summary>The reference itself separates the hypotheses (a self-check of the oracle: each wrong formula is far from the right one on this data).</summary>
    [Fact]
    public void TheReferenceSeparatesTheHypotheses()
    {
        using var s = new Sample();
        var right = s.Reference();
        Assert.True(MaxRel(s.Reference(deltaOnlyOmitted: true), right) > 0.02);
        Assert.True(MaxRel(s.Reference(sScale: 2), right) > 0.02);
        Assert.True(MaxRel(s.Reference(baseScale: 1.0), right) > 0.02);
    }
}
