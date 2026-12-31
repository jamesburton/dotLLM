using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Layer-site DoRA on the Vulkan Inkling 2 model (#2516): <c>y = g (.) (K W0 x + s B A x)</c> at every adapted projection (attention, router, routed experts, loop controllers). The oracle is the CPU reference
/// (itself pinned to an F64 merged-weights oracle by <see cref="Inkling2DoraLayerSiteTests"/>) on the q8-exact fixture, where the CPU reads exactly the weights the Vulkan model reads, with F32 activations
/// and the expert selections of both backends asserted identical first. Each group also runs as PLAIN LoRA (same factors, no magnitude): it must differ from the DoRA run by far more than the parity bound.
/// Mutants (g dropped, g table read one row late) must leave the CPU by more than the bound, per group.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class Inkling2VulkanDoraTests : IDisposable
{
    private const int Rank = 5;
    private const float Alpha = 7f;
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];
    private const float CpuTol = 1.5e-2f, CpuFrac = 0.01f;

    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];
    private VulkanDevice? _dev;

    public Inkling2VulkanDoraTests(ITestOutputHelper output) => _output = output;
    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); _dev?.Dispose(); }

    private static void SkipUnlessGpu()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
    }

    private static Inkling2VulkanOptions Opt(Inkling2ActFormat act, int chunk = 128) => act switch
    {
        Inkling2ActFormat.F32 => new(ActivationF32: true, MaxChunk: chunk),
        Inkling2ActFormat.F16 => new(MaxChunk: chunk),
        _ => new(ActivationF16: false, MaxChunk: chunk),
    };

    private Inkling2LoraFixture Fx(bool nvfp4)
    {
        var fx = nvfp4 ? new Inkling2LoraFixture(grid: true, nvfp4Experts: true) : new Inkling2LoraFixture(q8Exact: true);
        _owned.Add(fx);
        return fx;
    }

    private VulkanInkling2TransformerModel Vk(Inkling2LoraFixture fx, Inkling2VulkanOptions opt)
    {
        SkipUnlessGpu();
        var file = GgufFile.Open(fx.WriteGguf(q8: true)); _owned.Add(file);
        _dev ??= VulkanDevice.Create();
        var vk = VulkanInkling2TransformerModel.BuildFromGguf(_dev, file, GgufModelConfigExtractor.Extract(file.Metadata), Inkling2VulkanTests.SpvDir(), opt);
        _owned.Add(vk);
        return vk;
    }

    private Inkling2TransformerModel Cpu(Inkling2LoraFixture fx)
    {
        var file = GgufFile.Open(fx.WriteGguf(q8: false)); _owned.Add(file);
        var cpu = Inkling2TransformerModel.LoadFromGguf(file, GgufModelConfigExtractor.Extract(file.Metadata), ThreadingConfig.SingleThreaded, new Inkling2Options(ConvState: Inkling2ConvStateStorage.BF16));
        _owned.Add(cpu);
        return cpu;
    }

    private sealed record Out(float[] Logits, Dictionary<int, List<int>> Sel);

    private static Out VkRun(VulkanInkling2TransformerModel m, ILoraAdapter? adapter)
    {
        var sel = new Dictionary<int, List<int>>();
        m.RouteTrace = (slot, s) => { if (!sel.TryGetValue(slot, out var l)) sel[slot] = l = []; l.AddRange(s); };
        try
        {
            m.ResetSequenceState();
            using var r = ((IModel)m).Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, adapter);
            return new Out(new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray(), sel);
        }
        finally { m.RouteTrace = null; }
    }

    private static Out CpuRun(Inkling2TransformerModel m, ILoraAdapter? adapter)
    {
        var sel = new Dictionary<int, List<int>>();
        m.RouteTrace = (slot, s, sc) => sel[slot] = [.. s];
        try
        {
            using var st = m.CreateState();
            using var r = m.ForwardWithState(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, st, false, adapter);
            return new Out(new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray(), sel);
        }
        finally { m.RouteTrace = null; }
    }

    private static float MaxAbs(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = Math.Abs(a[i] - b[i]); Assert.True(float.IsFinite(d), $"non-finite at {i}"); m = Math.Max(m, d); }
        return m;
    }

    private static void AssertSameSelections(Out a, Out b, string what)
    {
        Assert.Equal(a.Sel.Keys.OrderBy(k => k), b.Sel.Keys.OrderBy(k => k));
        int K = Inkling2LoraFixture.TopK;
        foreach (var (slot, la) in a.Sel)
        {
            var lb = b.Sel[slot];
            Assert.Equal(la.Count, lb.Count);
            for (int t = 0; t < la.Count / K; t++)
                Assert.True(la.GetRange(t * K, K).Order().SequenceEqual(lb.GetRange(t * K, K).Order()),
                    $"{what}: slot {slot} token {t} routes to [{string.Join(',', la.GetRange(t * K, K))}] vs [{string.Join(',', lb.GetRange(t * K, K))}]: parity cannot be judged");
        }
    }

    public static IEnumerable<object[]> Groups() => Inkling2DoraLayerSiteTests.Groups();

    private static bool IsExpert(string group) => group.StartsWith("experts:", StringComparison.Ordinal);

    /// <summary>Factor amplitude per group: a weakly coupled site needs a larger one to move the logits past the bound; one next to a top-k near-tie a smaller one.</summary>
    private static float AmpOf(string group) => group switch { "k_conv_proj" => 0.6f, "controllers:k" => 0.6f, "controllers:attn" => 0.05f, _ => 0.1f };

    private (Inkling2LoraFixture Fx, LoraAdapter Dora, LoraAdapter Plain) Adapters(string group)
    {
        float amp = AmpOf(group);
        (double lo, double hi) = group == "controllers:k" ? (0.4, 1.6) : (0.8, 1.2);   // the key-controller path is weakly coupled to g: a wide magnitude range makes g clearly not 1
        var fx = Fx(nvfp4: IsExpert(group));
        var sites = Inkling2DoraLayerSiteTests.SitesOfGroup(group).ToList();
        var dora = fx.BuildDoraAdapter("dora", sites, Rank, Alpha, out _, amplitude: amp, lo: lo, hi: hi);
        var plain = Inkling2LoraFixture.BuildAdapter("plain", sites, Rank, Alpha, amplitude: amp);
        _owned.Add(dora); _owned.Add(plain);
        return (fx, dora, plain);
    }

    [SkippableTheory]
    [MemberData(nameof(Groups))]
    public void SiteGroup_MatchesTheCpuReference_AndDiffersFromPlainLora(string group)
    {
        var (fx, dora, plain) = Adapters(group);
        var vk = Vk(fx, Opt(Inkling2ActFormat.F32));
        var cpu = Cpu(fx);
        Out cBase = CpuRun(cpu, null), cDora = CpuRun(cpu, dora);
        Out vBase = VkRun(vk, null), vDora = VkRun(vk, dora), vPlain = VkRun(vk, plain);
        AssertSameSelections(cDora, vDora, $"{group}: CPU vs Vulkan with the DoRA adapter");
        float effect = MaxAbs(cDora.Logits, cBase.Logits), err = MaxAbs(cDora.Logits, vDora.Logits), notPlain = MaxAbs(vDora.Logits, vPlain.Logits), baseErr = MaxAbs(cBase.Logits, vBase.Logits);
        float bound = CpuTol + CpuFrac * effect;
        _output.WriteLine($"{group}: CPU effect {effect:G4}, Vulkan-vs-CPU {err:G3} (base {baseErr:G3}, bound {bound:G3}), Vulkan DoRA-vs-plain {notPlain:G4}; epilogues {vk.DoraEpilogueDispatches}, expert expansions {vk.DoraExpertExpansions}, router {vk.DoraRouterScalings}");
        Assert.True(vk.DoraEpilogueDispatches + vk.DoraExpertExpansions + vk.DoraRouterScalings > 0, "no DoRA dispatch ran: the g path was never exercised");
        Assert.True(effect > 10 * CpuTol, $"{group}: the adapter must move the logits (effect {effect})");
        Assert.True(notPlain > 10 * CpuTol, $"{group}: DoRA must differ from plain LoRA on Vulkan (by {notPlain})");
        Assert.True(err < bound, $"{group}: Vulkan DoRA differs from the CPU reference by {err} (bound {bound})");
    }

    [SkippableTheory]
    [MemberData(nameof(MutantGroups))]
    public void Mutant_IsCaught(string mutant, string group)
    {
        var (fx, dora, _) = Adapters(group);
        var vk = Vk(fx, Opt(Inkling2ActFormat.F32));
        var cpu = Cpu(fx);
        Out cDora = CpuRun(cpu, dora), cBase = CpuRun(cpu, null);
        vk.DoraMut = Enum.Parse<VulkanInkling2TransformerModel.DoraMutantVk>(mutant);
        Out v = VkRun(vk, dora);
        float effect = MaxAbs(cDora.Logits, cBase.Logits), err = MaxAbs(cDora.Logits, v.Logits), bound = CpuTol + CpuFrac * effect;
        _output.WriteLine($"{group} / {mutant}: Vulkan-vs-CPU {err:G4} (bound {bound:G3})");
        Assert.True(err > 3 * bound, $"{group} / {mutant}: the mutant stayed within {err} of the CPU reference (bound {bound}): the comparison cannot detect it");
    }

    /// <summary>
    /// Every site at once (the loop core visits its layers on every pass), on the F32 control arm and the shipped F16 arm (the BF16 measurement arm flips a near-tie top-k on this fixture, which makes logit parity meaningless): the 16-bit arm rounds the site output once where the CPU does not, so the bound
    /// is the plain-LoRA suite's activation-format fraction of the effect.
    /// </summary>
    [SkippableTheory]
    [InlineData(Inkling2ActFormat.F32, 0.02f)]
    [InlineData(Inkling2ActFormat.F16, 0.05f)]
    public void AllSites_MatchTheCpu_OnEveryActivationArm(Inkling2ActFormat act, float frac)
    {
        var fx = Fx(nvfp4: false);
        using var adapter = fx.BuildDoraAdapter("dora-all", Inkling2LoraFixture.AllSites(), Rank, Alpha, out _, amplitude: 0.03f, lo: 0.9, hi: 1.1);
        var vk = Vk(fx, Opt(act));
        var cpu = Cpu(fx);
        Out cBase = CpuRun(cpu, null), cDora = CpuRun(cpu, adapter), vDora = VkRun(vk, adapter);
        AssertSameSelections(cDora, vDora, $"all sites {act}");
        float effect = MaxAbs(cDora.Logits, cBase.Logits), err = MaxAbs(cDora.Logits, vDora.Logits), bound = CpuTol + frac * effect;
        _output.WriteLine($"all sites, {act}: effect {effect:G4}, Vulkan-vs-CPU {err:G3} (bound {bound:G3}); epilogues {vk.DoraEpilogueDispatches}, expansions {vk.DoraExpertExpansions}, router {vk.DoraRouterScalings}");
        Assert.True(effect > 10 * CpuTol, "the adapter barely moves the logits");
        Assert.True(err < bound, $"all-sites DoRA on {act} differs from the CPU reference by {err} (bound {bound})");
    }

    /// <summary>A DoRA adapter mixing plain and DoRA entries: the plain ones run as plain LoRA (no g dispatch), the DoRA ones with g.</summary>
    [SkippableFact]
    public void MixedPlainAndDoraSites_MatchTheCpu()
    {
        var fx = Fx(nvfp4: false);
        using var adapter = fx.BuildDoraAdapter("dora-mixed", Inkling2LoraFixture.AllSites(), Rank, Alpha, out var gs, amplitude: 0.03f, lo: 0.9, hi: 1.1, plainEvery: 2);
        Assert.True(gs.Count > 0 && gs.Count < Inkling2LoraFixture.AllSites().Count());
        var vk = Vk(fx, Opt(Inkling2ActFormat.F32));
        var cpu = Cpu(fx);
        Out cBase = CpuRun(cpu, null), cMix = CpuRun(cpu, adapter), vMix = VkRun(vk, adapter);
        AssertSameSelections(cMix, vMix, "mixed");
        float effect = MaxAbs(cMix.Logits, cBase.Logits), err = MaxAbs(cMix.Logits, vMix.Logits), bound = CpuTol + 0.02f * effect;
        _output.WriteLine($"mixed: effect {effect:G4}, Vulkan-vs-CPU {err:G3} (bound {bound:G3})");
        Assert.True(effect > 10 * CpuTol && err < bound, $"mixed plain/DoRA adapter: effect {effect}, error {err} (bound {bound})");
    }

    /// <summary>
    /// Scale 0 (alpha 0): the delta vanishes but the magnitude still rescales the base rows (<c>g = m / ||K W0||</c>), so a DoRA site must still apply g on the device even with B folded to zero.
    /// </summary>
    [SkippableFact]
    public void ScaleZero_StillAppliesG_OnTheDevice()
    {
        var fx = Fx(nvfp4: true);
        var sites = Inkling2DoraLayerSiteTests.SitesOfGroup("experts:gate_proj").Concat(Inkling2DoraLayerSiteTests.SitesOfGroup("q_proj")).Concat(Inkling2DoraLayerSiteTests.SitesOfGroup("mlp.gate")).ToList();
        using var adapter = fx.BuildDoraAdapter("dora-s0", sites, Rank, 0f, out _, amplitude: 0.1f, lo: 0.8, hi: 1.2);
        var vk = Vk(fx, Opt(Inkling2ActFormat.F32));
        var cpu = Cpu(fx);
        Out cBase = CpuRun(cpu, null), cDora = CpuRun(cpu, adapter), vDora = VkRun(vk, adapter);
        AssertSameSelections(cDora, vDora, "scale 0");
        float effect = MaxAbs(cDora.Logits, cBase.Logits), err = MaxAbs(cDora.Logits, vDora.Logits), bound = CpuTol + CpuFrac * effect;
        _output.WriteLine($"scale 0: effect {effect:G4}, Vulkan-vs-CPU {err:G3} (bound {bound:G3})");
        Assert.True(effect > 10 * CpuTol, "g alone must move the logits (the magnitudes are not the base norms)");
        Assert.True(err < bound);
    }

    /// <summary>No refusal: the Vulkan host admits a layer-site DoRA adapter (it used to refuse it by name) and the uploader stages its magnitudes.</summary>
    [SkippableFact]
    public void LayerSiteDora_IsAdmitted_NotRefused()
    {
        var fx = Fx(nvfp4: false);
        using var adapter = fx.BuildDoraAdapter("dora-admit", Inkling2DoraLayerSiteTests.SitesOfGroup("q_proj"), Rank, Alpha, out _);
        var vk = Vk(fx, Opt(Inkling2ActFormat.F32));
        vk.RequireAdapterAcceptable(adapter);
        Assert.NotNull(VkRun(vk, adapter));
        Assert.True(vk.DoraEpilogueDispatches > 0);
    }

    private static readonly (string Group, int Rank, float Alpha)[] Pattern = [("q_proj", 3, 10f), ("o_proj", 6, 2f), ("gate_attn", 5, 7f), ("controllers:mlp", 4, 1f)];

    /// <summary>
    /// PEFT rank_pattern + alpha_pattern (#2172): every group has its own rank and alpha, so its own scale (3.33, 0.33, 1.4, 0.25), against the adapter-wide rank 6 / alpha 7. Vulkan pads each site to the widest
    /// rank with zeros and folds its own scale into B; the result must match the CPU (per-site) for plain LoRA and for DoRA, and the adapter-wide alpha / rank mutant must die.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void PerSiteRankAndScale_MatchTheCpu_AndAdapterWideScaleMutantDies(bool dora, bool mutant)
    {
        var fx = Fx(nvfp4: false);
        var ad = new LoraAdapter("pattern", 6, 7f, ["fixture"]);
        foreach (var (group, rank, alpha) in Pattern)
        {
            var sites = Inkling2DoraLayerSiteTests.SitesOfGroup(group).ToList();
            LoraAdapter part = dora ? fx.BuildDoraAdapter("p-" + group, sites, rank, alpha, out _, amplitude: AmpOf(group), lo: 0.8, hi: 1.2)
                                    : Inkling2LoraFixture.BuildAdapter("p-" + group, sites, rank, alpha, amplitude: AmpOf(group));
            foreach (var (layer, proj, _, w) in part.EnumerateWeights()!)   // the part's buffers move into the merged adapter (never disposed twice: the part is not disposed)
                ad.AddLayerWeights(layer, proj, w with { SiteRank = rank, SiteScale = alpha / rank });
        }
        _owned.Add(ad);
        var vk = Vk(fx, Opt(Inkling2ActFormat.F32));
        var cpu = Cpu(fx);
        Out cBase = CpuRun(cpu, null), cAd = CpuRun(cpu, ad);
        VulkanInkling2LoraAdapter.TestAdapterWideScale = mutant;
        Out v;
        try { v = VkRun(vk, ad); }
        finally { VulkanInkling2LoraAdapter.TestAdapterWideScale = false; }
        float effect = MaxAbs(cAd.Logits, cBase.Logits), err = MaxAbs(cAd.Logits, v.Logits), bound = CpuTol + CpuFrac * effect;
        _output.WriteLine($"per-site {(dora ? "DoRA" : "LoRA")}{(mutant ? " [adapter-wide mutant]" : "")}: CPU effect {effect:G4}, Vulkan-vs-CPU {err:G4} (bound {bound:G3})");
        Assert.True(effect > 10 * CpuTol, "the adapter must move the logits");
        if (mutant) Assert.True(err > 3 * bound, $"the adapter-wide alpha / rank mutant stayed within {err} of the CPU (bound {bound}): the test cannot detect it");
        else { AssertSameSelections(cAd, v, "per-site adapter"); Assert.True(err < bound, $"per-site rank / scale: Vulkan differs from the CPU by {err} (bound {bound})"); }
    }

    public static IEnumerable<object[]> MutantGroups()
    {
        foreach (var m in new[] { "DropG", "ShiftedG" })
            foreach (var g in Inkling2DoraLayerSiteTests.Groups())
                yield return [m, g[0]];
    }
}
