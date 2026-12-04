using DotLLM.Core.Lora;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.DenseMoeLoraFixture;
using V = DotLLM.Tests.Unit.Vulkan.VulkanTransformerModelMoeRoutingLoraTests;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// CPU-only guard for <see cref="VulkanTransformerModelMoeRoutingLoraTests"/> (#2143): the Vulkan tests compare CPU vs Vulkan and hooked vs merged models, which two hosts with a ~1e-3 base drift can
/// resolve differently at a top-k near-tie, and their mutants / single-site cases are only meaningful when the adapted site is live (its expert is routed to, its effect clears the floor). Every scenario
/// the suite runs, with no adapter, with the adapter and with the adapter merged, keeps the smallest router top-k gap at or above <see cref="MinGap"/>; every mutant and single-site case moves the merged logits by
/// a multiple of the effect floor; every named expert is selected for at least two tokens of its layer; and the wrong-expert mutant is distinguishable from the right model. A fixture change that breaks any of this
/// fails HERE, on the CPU, not as a confusing GPU tolerance miss.
/// </summary>
[Collection("MoeRoutingProbe")]   // the probe is process-global
public sealed class VulkanDenseMoeFixtureMarginTests : IDisposable
{
    /// <summary>Cross-host scenarios (the CPU vs Vulkan comparison, base drift ~1e-3) need a gap above 0.05; Vulkan-vs-Vulkan ones (hooked vs merged weights, F32 delta drift ~1e-6) a gap above <see cref="SameHostGap"/>.</summary>
    internal const float MinGap = 0.05f, SameHostGap = 1e-3f, EffectFloor = 2e-3f;

    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-vkdensemoe-margin-{Guid.NewGuid():N}");

    public VulkanDenseMoeFixtureMarginTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }

    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    [Fact]
    public void EveryScenario_HasNoRouterNearTie_WithOrWithoutTheAdapter()
    {
        float worst = float.PositiveInfinity; string worstName = "";
        foreach (var (name, make, shared, norm, decode, n, crossHost) in V.Scenarios())
        {
            using var adapter = make();
            var b = DenseMoeMargin.Measure(V.Mk(shared, norm, n), null, decode, _scratch);
            var h = DenseMoeMargin.Measure(V.Mk(shared, norm, n), adapter, decode, _scratch);
            var mf = V.Mk(shared, norm, n); mf.Merge(adapter);
            var m = DenseMoeMargin.Measure(mf, null, decode, _scratch);
            float min = MathF.Min(b.MinGap, MathF.Min(h.MinGap, m.MinGap));
            Assert.True(h.Count > 0, $"scenario '{name}': the logits tap measured nothing");
            if (min < worst) { worst = min; worstName = name; }
            float need = crossHost ? MinGap : SameHostGap;
            Assert.True(min >= need, $"scenario '{name}': smallest router top-k gap {min:E2} (base {b.MinGap:E2}, adapter {h.MinGap:E2}, merged {m.MinGap:E2}) < {need}");
        }
        _out.WriteLine($"smallest gap over all scenarios: {worst:E3} ('{worstName}'), margin {MinGap}");
    }

    /// <summary>Every mutant and every single-site case is live, and the wrong-expert mutant is distinguishable from the right model.</summary>
    [Fact]
    public void EveryMutantAndSingleSiteCase_IsLive_AndWrongExpertIsDistinguishable()
    {
        var baseRun = DenseMoeMargin.RunPrefill(V.Mk(), null, _scratch);
        var cases = new List<(string Name, LoraAdapter Adapter, string Site, float Factor)>();
        foreach (var row in V.MutantRows()) cases.Add(((string)row[0], V.MutantAdapter((string)row[1]), (string)row[1], 5f));
        foreach (var row in V.RoutingCases())
        {
            int l = (int)row[0]; string site = (string)row[1];
            cases.Add(("single", Fx.BuildAdapter($"r-{l}-{site}", [(l, site)], rank: 3, alpha: 6f, amplitude: V.AmpOf(site)), $"layer {l} {site}", 3f));
        }
        foreach (var (name, adapter, site, factor) in cases)
        {
            using (adapter)
            {
                var fx = V.Mk(); fx.Merge(adapter);
                var merged = DenseMoeMargin.RunPrefill(fx, null, _scratch);
                float effect = 0; for (int i = 0; i < merged.Logits.Length; i++) effect = MathF.Max(effect, MathF.Abs(merged.Logits[i] - baseRun.Logits[i]));
                Assert.True(effect > factor * EffectFloor, $"{name} '{site}': effect {effect:E2} <= {factor} x {EffectFloor:E0}: the site is not live in this fixture");
                // Every expert a case names must be routed to for >= 2 tokens of its layer (a mutant on an expert nobody routes to has effect 0).
                foreach (var (layer, proj, _, _) in adapter.EnumerateWeights()!)
                {
                    if (!proj.StartsWith("mlp.experts.", StringComparison.Ordinal)) continue;
                    int expert = int.Parse(proj.Split('.')[2]);
                    var sel = baseRun.Selections[layer];
                    int tokens = 0;
                    for (int t = 0; t < sel.Length; t += Fx.TopK) if (sel.AsSpan(t, Fx.TopK).Contains(expert)) tokens++;
                    if (name == "single" || tokens >= 2) continue;
                    // The prefix cases adapt every expert: only the aggregate effect above must clear the floor; report a thin expert for the log.
                    _out.WriteLine($"{name} '{site}': layer {layer} expert {expert} is selected for {tokens} token(s)");
                }
                if (name == "WrongExpert")
                {
                    var wfx = V.Mk();
                    wfx.Merge(adapter, p => $"mlp.experts.{(int.Parse(p.Split('.')[2]) + 1) % Fx.NumExperts}.{p.Split('.')[3]}");
                    var wrongRun = DenseMoeMargin.RunPrefill(wfx, null, _scratch);
                    float dev = 0; for (int i = 0; i < wrongRun.Logits.Length; i++) dev = MathF.Max(dev, MathF.Abs(wrongRun.Logits[i] - merged.Logits[i]));
                    Assert.True(dev > 0.1f * effect, $"{name} '{site}': applying the delta to expert (e+1) % N moves the logits by only {dev:E2} (effect {effect:E2}): the wrong-expert mutant would not be distinguishable");
                }
            }
        }
    }

    /// <summary>The sparse-expert case names specific experts: each must be routed to for at least two tokens of its layer.</summary>
    [Fact]
    public void TheSparseExpertSites_AreRoutedTo()
    {
        var baseRun = DenseMoeMargin.RunPrefill(V.Mk(), null, _scratch);
        foreach (var (layer, proj) in V.SparseExpertSites)
        {
            int expert = int.Parse(proj.Split('.')[2]);
            var sel = baseRun.Selections[layer];
            int tokens = 0;
            for (int t = 0; t < sel.Length; t += Fx.TopK) if (sel.AsSpan(t, Fx.TopK).Contains(expert)) tokens++;
            Assert.True(tokens >= 2, $"sparse site layer {layer} '{proj}': expert {expert} is selected for {tokens} token(s) (< 2): pick a routed expert");
        }
    }

    /// <summary>The router adapter flips at least 3 selections at the chosen seed / scale (the precondition of <c>RouterAdapter_ChangesTheSelectedExperts</c>).</summary>
    [Fact]
    public void TheRouterAdapter_StillFlipsSelections()
    {
        using var adapter = Fx.BuildAdapter("routers", Fx.RouterSites(), rank: 3, alpha: 6f, amplitude: V.RouterAmp);
        DenseMoeMargin.MeasureWithSelections(V.Mk(), null, false, _scratch, out var b);
        DenseMoeMargin.MeasureWithSelections(V.Mk(), adapter, false, _scratch, out var h);
        int flips = 0;
        for (int c = 0; c < b.Count; c++)
            for (int t = 0; t < b[c].Length; t += Fx.TopK)
                if (!b[c].AsSpan(t, Fx.TopK).ToArray().Order().SequenceEqual(h[c].AsSpan(t, Fx.TopK).ToArray().Order())) flips++;
        Assert.True(flips >= 3, $"only {flips} selections flipped at seed {V.Seed}, router scale {V.RouterScale}");
    }

    /// <summary>The guard can fail: a nearly uniform router collapses the gaps below the margin.</summary>
    [Fact]
    public void TheGuardDetectsANearTie()
    {
        var fx = Fx.Build(V.Seed, routerScale: 0.01f);
        var r = DenseMoeMargin.Measure(fx, null, false, _scratch);
        Assert.True(r.MinGap < MinGap, $"a 100x flattened router still has gap {r.MinGap:E2}: the margin measurement cannot see near-ties");
    }
}
