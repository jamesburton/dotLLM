using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models;
using DotLLM.Vulkan;
using Xunit;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;
using W = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.W;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Zero-norm rows on the Vulkan dense host (#2375): the shared <see cref="DoraGRule"/> (m = 0 and small m accepted with g = 1; large m refused by name; a zero BASE row with a nonzero delta takes the ordinary m / n path).
/// Oracle: the same device running the merged-DoRA weights. Each case also runs under the wrong rule it must fail under.
/// </summary>
public sealed partial class MuseGlimmerVulkanLoraTests
{
    private const int ZeroRowIdx = 3;

    /// <summary>Layer-0 q_proj row <see cref="ZeroRowIdx"/> zeroed in the base; <paramref name="zeroDelta"/> also zeroes that row of A (effective row 0) and sets m to <paramref name="frac"/> x median nonzero row norm.</summary>
    private static (W Wts, Dictionary<(int, string), MuseGlimmerLoraKit.Factors> F, Cfg C) ZeroRig(bool zeroDelta, double frac)
    {
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var (inD, outD) = MuseGlimmerLoraKit.Dims(c, "q_proj");
        Array.Clear(wts.Layers[0].Q, ZeroRowIdx * inD, inD);
        var plain = MuseGlimmerLoraKit.MakeFactors(c, ["q_proj"], [0], seed: 4242);
        var f = MuseGlimmerLoraKit.WithMagnitudes(wts, plain);
        var fa = f[(0, "q_proj")]; var a = (float[])fa.A.Clone(); var m = (float[])fa.M!.Clone();
        if (zeroDelta)
        {
            for (int k = 0; k < MuseGlimmerLoraKit.Rank; k++) a[ZeroRowIdx * MuseGlimmerLoraKit.Rank + k] = 0f;
            // median of the OTHER rows' effective norm = m / (factor in [0.4, 2.5]) is not recoverable, so recompute it exactly
            float scale = MuseGlimmerLoraKit.Alpha / MuseGlimmerLoraKit.Rank; var norms = new List<double>();
            for (int r = 0; r < outD; r++)
            {
                if (r == ZeroRowIdx) continue;
                double ss = 0;
                for (int col = 0; col < inD; col++)
                {
                    double d = 0; for (int k = 0; k < MuseGlimmerLoraKit.Rank; k++) d += (double)a[r * MuseGlimmerLoraKit.Rank + k] * fa.B[k * inD + col];
                    double v = wts.Layers[0].Q[(long)r * inD + col] + scale * d; ss += v * v;
                }
                norms.Add(Math.Sqrt(ss));
            }
            norms.Sort(); m[ZeroRowIdx] = (float)(frac * norms[norms.Count / 2]);
        }
        return (wts, new Dictionary<(int, string), MuseGlimmerLoraKit.Factors> { [(0, "q_proj")] = fa with { A = a, M = m } }, c);
    }

    [SkippableTheory]
    [InlineData(0.0)]
    [InlineData(0.005)]
    public void ZeroRow_SmallOrZeroMagnitude_IsAccepted_WithGOne_AndMatchesTheMergedOracle(double frac)
    {
        RequireVulkan();
        var (wts, f, c) = ZeroRig(true, frac);
        var merged = Run(MuseGlimmerLoraKit.MergeDora(wts, f));
        using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c);
        using var live = new Live(_scratch, wts);
        double match = Dist(live.Go(ad), merged), none = Dist(live.Go(null), merged);
        string report = live.Model.DoraStore.LastZeroRowReport ?? "(no report)";
        _out.WriteLine($"frac {frac}: |dora - merged| = {match:E3}  base = {none:E3}  {report}");
        Assert.True(match < DoraTol); Assert.True(none > Separation, "the fixture cannot see the adapter");
        Assert.Contains("1 zero-norm rows accepted with g = 1", report);
        // the old rule (refuse any zero row) fails this case
        DoraGRule.Mutant = DoraGRule.ZeroRowMutant.RefuseAllZeroRows;
        try
        {
            var (w2, f2, c2) = ZeroRig(true, frac); using var ad2 = MuseGlimmerLoraKit.BuildAdapter(f2, c2); using var live2 = new Live(_scratch, w2);
            Assert.Throws<LoraNotSupportedException>(() => live2.Go(ad2));
        }
        finally { DoraGRule.Mutant = DoraGRule.ZeroRowMutant.None; }
    }

    [SkippableFact]
    public void ZeroRow_LargeMagnitude_IsRefusedByName_AndAcceptAnythingWouldNotBe()
    {
        RequireVulkan();
        var (wts, f, c) = ZeroRig(true, 0.5);
        using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c); using var live = new Live(_scratch, wts);
        var ex = Assert.Throws<LoraNotSupportedException>(() => live.Go(ad));
        Assert.Contains("does not belong to this model", ex.Message); Assert.Contains($"row {ZeroRowIdx}", ex.Message);
        DoraGRule.Mutant = DoraGRule.ZeroRowMutant.AcceptAnyMagnitude;
        try
        {
            var (w2, f2, c2) = ZeroRig(true, 0.5); using var ad2 = MuseGlimmerLoraKit.BuildAdapter(f2, c2); using var live2 = new Live(_scratch, w2);
            _ = live2.Go(ad2);   // the too-permissive rule does not refuse: only the assertion above catches it
        }
        finally { DoraGRule.Mutant = DoraGRule.ZeroRowMutant.None; }
    }

    [SkippableFact]
    public void ZeroBaseRow_WithANonzeroDelta_UsesTheOrdinaryNorm_AndTheDeltaLessNormIsCaught()
    {
        RequireVulkan();
        var (wts, f, c) = ZeroRig(false, 0);   // base row zero, A row nonzero, m = k x ||W0 + sBA|| = k x ||sBA|| > 0
        var merged = Run(MuseGlimmerLoraKit.MergeDora(wts, f));
        using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c); using var live = new Live(_scratch, wts);
        double match = Dist(live.Go(ad), merged), none = Dist(live.Go(null), merged);
        _out.WriteLine($"zero base row + delta: |dora - merged| = {match:E3}  base = {none:E3}");
        Assert.True(match < DoraTol); Assert.True(none > Separation);
        // the norm without the delta is 0 for this row while m is large: refused, so the delta really is in the norm
        using var live2 = new Live(_scratch, wts);
        live2.Model.DoraStore.Mutant = DoraScaleCache.DoraMutant.DeltaOnlyNorm;
        Assert.Throws<LoraNotSupportedException>(() => live2.Go(ad));
    }
}
