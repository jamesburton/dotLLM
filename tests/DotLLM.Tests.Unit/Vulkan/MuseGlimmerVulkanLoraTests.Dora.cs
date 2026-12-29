using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// DoRA on every layer site of <c>muse-glimmer</c> on the Vulkan dense host (#2375), including <c>attn_gate</c>. Oracle: the same device running the model with <c>g (.) (W0 + s*A*B)</c> merged into
/// its weights (double, F16-rounded g as stored: independent of the host norm pass and of every GPU kernel). Per site the plain-LoRA reading of the same adapter, a dropped epilogue, a shifted g
/// and the base model must all be far from it, so each assertion is shown able to fail.
/// </summary>
public sealed partial class MuseGlimmerVulkanLoraTests
{
    private const double DoraTol = 3e-3;   // g stored F16 (5e-4 relative) plus the F32 GPU accumulation; the mutants below sit >= 2.0 away

    /// <summary>One model kept alive across calls, so adapter switches and removal go through the same staged caches a server uses.</summary>
    private sealed class Live : IDisposable
    {
        private readonly VulkanTransformerModel _model; private readonly GgufFile _gguf;
        public Live(string scratch, DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.W wts)
        {
            string path = Path.Combine(scratch, $"muse-live-{Guid.NewGuid():N}.gguf");
            File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(wts));
            _gguf = GgufFile.Open(path);
            _model = VulkanTransformerModel.LoadFromGguf(_gguf, GgufModelConfigExtractor.Extract(_gguf.Metadata), SpvDir());
        }
        public VulkanTransformerModel Model => _model;
        public float[] Go(ILoraAdapter? ad, bool decode = false)
        {
            if (ad is not null) LoraAdmission.EnsureSupported(_model, ad);
            int[] p = MuseGlimmerGgufTests.Prompt;
            if (!decode)
            {
                using ITensor l = _model.Forward(p, Enumerable.Range(0, p.Length).ToArray(), -1, null, ad);
                return Last(l);
            }
            using var cache = _model.CreateKvCache(p.Length + 8);
            float[] last;
            using (ITensor l = _model.Forward(p.AsSpan(0, 8), Enumerable.Range(0, 8).ToArray(), -1, cache, ad)) last = Last(l);
            for (int t = 8; t < p.Length; t++) { using ITensor l = _model.Forward(p.AsSpan(t, 1), [t], -1, cache, ad); last = Last(l); }
            return last;
        }
        public void Dispose() { _model.Dispose(); _gguf.Dispose(); }
    }

    public static IEnumerable<object[]> DoraSites() => MuseGlimmerLoraKit.AllSites.Select(s => new object[] { s });

    [SkippableTheory, MemberData(nameof(DoraSites))]
    public void Dora_Site_MatchesTheMergedDoraWeights_AndTheMutantsFail(string site)
    {
        RequireVulkan();
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var plain = MuseGlimmerLoraKit.MakeFactors(c, [site], AllLayers, seed: 2000 + site.Length * 7 + site[0]);
        var f = MuseGlimmerLoraKit.WithMagnitudes(wts, plain);
        foreach (bool decode in new[] { false, true })
        {
            var merged = Run(MuseGlimmerLoraKit.MergeDora(wts, f), decode: decode);
            using var live = new Live(_scratch, wts);
            using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c);
            double match = Dist(live.Go(ad, decode), merged);
            long before = live.Model.DoraEpilogueRecords;
            double asPlain; using (var pa = MuseGlimmerLoraKit.BuildAdapter(plain, c)) asPlain = Dist(live.Go(pa, decode), merged);
            double drop = Dist(live.Go(null, decode), merged);
            live.Model.DoraMutation = VulkanTransformerModel.DoraMutantVk.DropEpilogue; double dropEpi = Dist(live.Go(ad, decode), merged);
            live.Model.DoraMutation = VulkanTransformerModel.DoraMutantVk.ShiftedG; double shifted = Dist(live.Go(ad, decode), merged);
            live.Model.DoraMutation = VulkanTransformerModel.DoraMutantVk.None;
            _out.WriteLine($"{site} decode={decode}: |dora - merged| = {match:E3}  plain = {asPlain:E3}  base = {drop:E3}  drop-epilogue = {dropEpi:E3}  shifted-g = {shifted:E3}  epilogues = {before}");
            Assert.True(before > 0, $"{site}: the DoRA epilogue never ran");
            Assert.True(match < DoraTol, $"{site} decode={decode}: runtime DoRA differs from the merged-DoRA model ({match:E3})");
            Assert.True(asPlain > Separation, $"{site}: plain LoRA matches the DoRA oracle (the magnitude is not exercised)");
            Assert.True(drop > Separation, $"{site}: the fixture cannot see this site");
            Assert.True(dropEpi > Separation, $"{site}: dropping the epilogue is not detected");
            Assert.True(shifted > Separation, $"{site}: a shifted g is not detected");
        }
    }

    [SkippableFact]
    public void Dora_AllSites_Match_AndAdapterSwitchAndRemovalAreExact_ABANoneB()
    {
        RequireVulkan();
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var fa = MuseGlimmerLoraKit.WithMagnitudes(wts, MuseGlimmerLoraKit.MakeFactors(c, MuseGlimmerLoraKit.AllSites, AllLayers, seed: 91, amplitude: 0.25f), seed: 5);
        var fb = MuseGlimmerLoraKit.WithMagnitudes(wts, MuseGlimmerLoraKit.MakeFactors(c, MuseGlimmerLoraKit.AllSites, AllLayers, seed: 92, amplitude: 0.25f), seed: 6);
        var mergedA = Run(MuseGlimmerLoraKit.MergeDora(wts, fa)); var mergedB = Run(MuseGlimmerLoraKit.MergeDora(wts, fb));
        using var a = MuseGlimmerLoraKit.BuildAdapter(fa, c, "a"); using var b = MuseGlimmerLoraKit.BuildAdapter(fb, c, "b");
        using var live = new Live(_scratch, wts);
        var baseRow = live.Go(null);
        Assert.True(Dist(live.Go(a), mergedA) < DoraTol);
        Assert.True(Dist(live.Go(b), mergedB) < DoraTol);
        Assert.True(Dist(live.Go(a), mergedA) < DoraTol);   // A after B: no stale g
        Assert.Equal(baseRow, live.Go(null));               // removal restores the base bit for bit
        Assert.True(Dist(live.Go(b), mergedB) < DoraTol);
        Assert.True(Dist(mergedA, mergedB) > Separation);
    }

    [SkippableFact]
    public void Dora_ScaleZero_StillAppliesG()
    {
        RequireVulkan();
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.WithMagnitudes(wts, MuseGlimmerLoraKit.MakeFactors(c, MuseGlimmerLoraKit.AllSites, AllLayers, seed: 33), alpha: 0f);
        var merged = Run(MuseGlimmerLoraKit.MergeDora(wts, f, alpha: 0f));
        using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c, alpha: 0f);
        double match = Dist(Run(wts, ad), merged), noAdapter = Dist(Run(wts), merged);
        _out.WriteLine($"scale 0: |dora - merged| = {match:E3}  no adapter = {noAdapter:E3}");
        Assert.True(match < DoraTol); Assert.True(noAdapter > Separation);   // g != 1 even with a zero delta
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void EpilogueKernel_MatchesTheCpuFormula_WithAndWithoutBias_AndTheMutantsFail(bool bias)
    {
        RequireVulkan();
        const int rows = 5, cols = 37;   // odd cols: the F16 pair straddles a word boundary
        var rng = new Random(bias ? 4 : 3);
        var g = Enumerable.Range(0, cols).Select(_ => (float)(Half)(0.3f + 2.2f * (float)rng.NextDouble())).ToArray();
        var b = Enumerable.Range(0, cols).Select(_ => (float)rng.NextDouble() * 4f - 2f).ToArray();
        var y0 = Enumerable.Range(0, rows * cols).Select(_ => (float)rng.NextDouble() * 6f - 3f).ToArray();
        var expect = y0.Select((v, i) => g[i % cols] * v + (bias ? (1f - g[i % cols]) * b[i % cols] : 0f)).ToArray();
        using var dev = VulkanDevice.Create();
        using var k = LoraDoraEpilogueKernel.Create(dev, SpvDir());
        float[] Run(bool shift, bool withBias)
        {
            var packed = new Half[(cols + 1) & ~1]; for (int i = 0; i < cols; i++) packed[i] = (Half)g[i];
            using var gb = dev.Allocate(256); dev.Upload(System.Runtime.InteropServices.MemoryMarshal.AsBytes(packed.AsSpan()), gb);
            using var yb = dev.Allocate(rows * cols * 4); dev.Upload(y0, yb);
            using var bb = dev.Allocate(256); dev.Upload(b, bb);
            LoraDoraEpilogueKernel.TestShiftG = shift;
            try { k.Launch(gb, yb, withBias ? bb : null, rows, cols); } finally { LoraDoraEpilogueKernel.TestShiftG = false; }
            var o = new float[rows * cols]; dev.Download(yb, o); return o;
        }
        double Max(float[] x) => x.Select((v, i) => Math.Abs(v - expect[i])).Max();
        Assert.True(Max(Run(false, bias)) < 1e-5);
        Assert.True(Max(Run(true, bias)) > 0.1, "a shifted g must differ");
        if (bias) Assert.True(Max(Run(false, false)) > 0.1, "dropping the (1 - g) b term must differ");
    }
}
