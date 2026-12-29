using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using Xunit;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;

namespace DotLLM.Tests.Unit.Models;

/// <summary>
/// DoRA on every layer site of <c>muse-glimmer</c> on the CPU host (#2375), including the gated-attention gate <c>attn_gate</c>: the DoRA scale joins the pre-sigmoid logits like the delta.
/// Oracle: the model with <c>g (.) (W0 + s*A*B)</c> merged into the weights (double, F16-rounded g as stored), independent of every kernel and of the host's norm pass.
/// </summary>
public sealed partial class MuseGlimmerLoraTests
{
    private const double DoraTol = 2e-3;   // g is stored F16 (5e-4 relative): looser than the F32 plain-LoRA 1e-4

    [Theory, MemberData(nameof(Sites))]
    public void Dora_Site_MatchesTheMergedDoraWeights_AndTheDropMutantFails(string site)
    {
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var plain = MuseGlimmerLoraKit.MakeFactors(c, [site], AllLayers, seed: 2000 + site.Length * 7 + site[0]);
        var f = MuseGlimmerLoraKit.WithMagnitudes(wts, plain);
        var merged = Run(MuseGlimmerLoraKit.MergeDora(wts, f));
        double match, asPlain, drop;
        using (var ad = MuseGlimmerLoraKit.BuildAdapter(f, c)) match = Dist(Run(wts, ad), merged);
        using (var ad = MuseGlimmerLoraKit.BuildAdapter(plain, c)) asPlain = Dist(Run(wts, ad), merged);   // magnitude ignored (a plain LoRA run)
        drop = Dist(Run(wts), merged);
        _out.WriteLine($"{site}: |dora - merged| = {match:E3}  plain-lora = {asPlain:E3}  base = {drop:E3}");
        Assert.True(match < DoraTol, $"{site}: runtime DoRA differs from the merged-DoRA model");
        Assert.True(asPlain > Separation, $"{site}: plain LoRA matches the DoRA oracle (the magnitude is not exercised)");
        Assert.True(drop > Separation, $"{site}: the fixture cannot see this site");
    }

    [Fact]
    public void Dora_AllSites_Match_AndAnAdapterSwitchOrRemovalIsExact()
    {
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var fa = MuseGlimmerLoraKit.WithMagnitudes(wts, MuseGlimmerLoraKit.MakeFactors(c, MuseGlimmerLoraKit.AllSites, AllLayers, seed: 91, amplitude: 0.25f), seed: 5);
        var fb = MuseGlimmerLoraKit.WithMagnitudes(wts, MuseGlimmerLoraKit.MakeFactors(c, MuseGlimmerLoraKit.AllSites, AllLayers, seed: 92, amplitude: 0.25f), seed: 6);
        var mergedA = Run(MuseGlimmerLoraKit.MergeDora(wts, fa)); var mergedB = Run(MuseGlimmerLoraKit.MergeDora(wts, fb));
        using var a = MuseGlimmerLoraKit.BuildAdapter(fa, c, "a"); using var b = MuseGlimmerLoraKit.BuildAdapter(fb, c, "b");
        string path = Path.Combine(_scratch, $"muse-sw-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(wts));
        var (model, gguf, _) = DotLLM.Models.ModelLoader.LoadFromGguf(path, DotLLM.Core.Configuration.ThreadingConfig.SingleThreaded);
        using (gguf) using (model)
        {
            float[] Go(DotLLM.Core.Lora.ILoraAdapter? ad)
            {
                if (ad is not null) LoraAdmission.EnsureSupported(model, ad);
                using var t = ad is null ? model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1) : model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, ad);
                return LastRow(t);
            }
            var baseRow = Go(null);
            Assert.True(Dist(Go(a), mergedA) < DoraTol);
            Assert.True(Dist(Go(b), mergedB) < DoraTol);
            Assert.True(Dist(Go(a), mergedA) < DoraTol);       // A again after B: nothing stale
            Assert.Equal(baseRow, Go(null));                    // removal restores the base bit for bit
            Assert.True(Dist(mergedA, mergedB) > Separation);
        }
    }
}
