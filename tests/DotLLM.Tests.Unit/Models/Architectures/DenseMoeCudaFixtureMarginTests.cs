using DotLLM.Core.Lora;
using DotLLM.Cpu;
using DotLLM.Tests.Unit.Cuda;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.DenseMoeLoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// CPU guard for the CUDA dense-MoE LoRA tests (#2143): in every scenario <c>CudaTransformerModelMoeLoraTests</c> runs, with no adapter, with the adapter and with the adapter merged into the weights,
/// the gap between the last selected and the first unselected router logit exceeds <see cref="CudaTransformerModelMoeLoraTests.MinRouterGap"/> (well above the 9e-4..1.3e-3 CPU-vs-CUDA base drift measured on the
/// RTX 3060), so the two hosts cannot resolve a top-k near-tie differently. A fixture change that reintroduces a near-tie fails HERE, on the CPU, not as a confusing CUDA tolerance miss.
/// </summary>
[Collection("MoeRoutingProbe")]   // the probe is process-global
public sealed class DenseMoeCudaFixtureMarginTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-densemoe-margin-{Guid.NewGuid():N}");

    public DenseMoeCudaFixtureMarginTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }

    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    [Fact]
    public void EveryCudaScenario_HasNoRouterNearTie_WithOrWithoutTheAdapter()
    {
        float worst = float.PositiveInfinity; string worstName = "";
        foreach (var (name, make, decode) in CudaTransformerModelMoeLoraTests.Scenarios())
        {
            using var adapter = make();
            var b = DenseMoeMargin.Measure(CudaTransformerModelMoeLoraTests.Mk(), null, decode, _scratch);
            var h = DenseMoeMargin.Measure(CudaTransformerModelMoeLoraTests.Mk(), adapter, decode, _scratch);
            var mf = CudaTransformerModelMoeLoraTests.Mk(); mf.Merge(adapter);
            var m = DenseMoeMargin.Measure(mf, null, decode, _scratch);
            float min = MathF.Min(b.MinGap, MathF.Min(h.MinGap, m.MinGap));
            Assert.True(h.Count > 0, "the logits tap measured nothing");
            if (min < worst) { worst = min; worstName = name; }
            Assert.True(min >= CudaTransformerModelMoeLoraTests.MinRouterGap, $"scenario '{name}': smallest router top-k gap {min:E2} (base {b.MinGap:E2}, adapter {h.MinGap:E2}, merged {m.MinGap:E2}) < {CudaTransformerModelMoeLoraTests.MinRouterGap}");
        }
        _out.WriteLine($"smallest gap over all scenarios: {worst:E3} ('{worstName}'), margin {CudaTransformerModelMoeLoraTests.MinRouterGap}");
    }

    /// <summary>The router-adapter flip precondition the CUDA suite relies on (`RouterAdapter_ChangesTheSelectedExperts`) still holds at the chosen router scale: the adapter changes at least 3 selections.</summary>
    [Fact]
    public void TheRouterAdapter_StillFlipsSelections_AtTheChosenScale()
    {
        using var adapter = Fx.BuildAdapter("routers", Fx.RouterSites(), rank: 3, alpha: 6f, amplitude: 0.5f * CudaTransformerModelMoeLoraTests.RouterScale, narrowToF16: true);
        DenseMoeMargin.MeasureWithSelections(CudaTransformerModelMoeLoraTests.Mk(), null, false, _scratch, out var b);
        DenseMoeMargin.MeasureWithSelections(CudaTransformerModelMoeLoraTests.Mk(), adapter, false, _scratch, out var h);
        int flips = 0;
        for (int c = 0; c < b.Count; c++)
            for (int t = 0; t < b[c].Length; t += Fx.TopK)
                if (!b[c].AsSpan(t, Fx.TopK).ToArray().Order().SequenceEqual(h[c].AsSpan(t, Fx.TopK).ToArray().Order())) flips++;
        Assert.True(flips >= 3, $"only {flips} selections flipped");
    }

    private const float EffectMin = 2e-3f;   // CudaTransformerModelMoeLoraTests.EffectMin
    private const int MutantLayer = 1;       // the layer Mutants_AreCaughtByTheMergedOracle adapts

    /// <summary>
    /// Every site the CUDA mutant / single-site tests adapt is LIVE on the CPU prompt: an expert site's expert is selected in its layer for at least 2 tokens; every mutant case's effect (base vs the adapter merged) exceeds 5x (single-site cases 3x)
    /// the effect floor; and for the WrongExpert mutant the adapter's delta merged into expert (e+1) % N (what the mutant computes) differs from the right model by more than the survival bar (<c>MutantFrac * effect</c>) with margin.
    /// A mutant on a site nobody routes to would otherwise fail on the GPU as a bare precondition.
    /// </summary>
    [Fact]
    public void EveryMutantAndSingleSiteCase_IsLive_AndWrongExpertIsDistinguishable()
    {
        var baseRun = DenseMoeMargin.RunPrefill(CudaTransformerModelMoeLoraTests.Mk(), null, _scratch);
        var cases = new List<(string Name, int Layer, string Site, bool WrongExpert)>();
        foreach (var row in CudaTransformerModelMoeLoraTests.Mutants())
            cases.Add((row[0].ToString()!, MutantLayer, (string)row[1], row[0].ToString() == "WrongExpert"));
        foreach (var row in CudaTransformerModelMoeLoraTests.Cases()) cases.Add(("single", (int)row[0], (string)row[1], false));
        foreach (var (name, layer, site, wrong) in cases)
        {
            using var adapter = Fx.BuildAdapter($"m-{site}", [(layer, site)], rank: 3, alpha: 6f, amplitude: name == "single" ? CudaTransformerModelMoeLoraTests.AmpOf(site) : MathF.Max(0.4f, CudaTransformerModelMoeLoraTests.AmpOf(site)), narrowToF16: true);
            var fx = CudaTransformerModelMoeLoraTests.Mk(); fx.Merge(adapter);
            var merged = DenseMoeMargin.RunPrefill(fx, null, _scratch);
            float effect = 0; for (int i = 0; i < merged.Logits.Length; i++) effect = MathF.Max(effect, MathF.Abs(merged.Logits[i] - baseRun.Logits[i]));
            float factor = name == "single" ? 3f : 5f;   // mutants 5x; single-site cases 3x (the weakest, the layer-2 shared gate vector, is 4.3x)
            Assert.True(effect > factor * EffectMin, $"{name} '{site}' layer {layer}: effect {effect:E2} <= {factor} x {EffectMin:E0}: the site is not live in this fixture");
            if (site.StartsWith("mlp.experts.", StringComparison.Ordinal))
            {
                int expert = int.Parse(site.Split('.')[2]);
                var sel = baseRun.Selections[layer];
                int tokens = 0;
                for (int t = 0; t < sel.Length; t += Fx.TopK) if (sel.AsSpan(t, Fx.TopK).Contains(expert)) tokens++;
                Assert.True(tokens >= 2, $"{name} '{site}' layer {layer}: expert {expert} is selected for {tokens} token(s) (< 2) in the prompt; pick a routed expert");
            }
            if (wrong)
            {
                var wfx = CudaTransformerModelMoeLoraTests.Mk();
                wfx.Merge(adapter, p => $"mlp.experts.{(int.Parse(p.Split('.')[2]) + 1) % Fx.NumExperts}.{p.Split('.')[3]}");
                var wrongRun = DenseMoeMargin.RunPrefill(wfx, null, _scratch);
                float dev = 0; for (int i = 0; i < wrongRun.Logits.Length; i++) dev = MathF.Max(dev, MathF.Abs(wrongRun.Logits[i] - merged.Logits[i]));
                Assert.True(dev > 0.1f * effect, $"{name} '{site}': applying the delta to expert (e+1) % N moves the logits by only {dev:E2} (effect {effect:E2}): the wrong-expert mutant would not be distinguishable");
            }
        }
    }

    /// <summary>The guard can fail: with a fixture whose router weights are nearly uniform the gaps collapse below the margin (so a passing run above is evidence, not a vacuous tap).</summary>
    [Fact]
    public void TheGuardDetectsANearTie()
    {
        var fx = Fx.Build(CudaTransformerModelMoeLoraTests.CudaSeed, routerScale: 0.01f);
        var r = DenseMoeMargin.Measure(fx, null, false, _scratch);
        Assert.True(r.MinGap < CudaTransformerModelMoeLoraTests.MinRouterGap, $"a 100x flattened router still has gap {r.MinGap:E2}: the margin measurement cannot see near-ties");
    }
}
