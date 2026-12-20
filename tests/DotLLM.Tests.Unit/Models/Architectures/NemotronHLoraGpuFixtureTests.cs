using DotLLM.Core.Models;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.NemotronHLoraGpuFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// CPU-only validation of <see cref="NemotronHLoraGpuFixture"/>, the instrument of the GPU Nemotron-H LoRA suites (#2143): a GPU runner round trip must test the hooks,
/// never the fixture. Asserts what the GPU tests assume: base logits of order one, data-dependent routing that uses every expert with router gaps above
/// <see cref="Fx.MinRouterGap"/> for the base and every cross-check adapter, a measurable effect of every single site (a dead site passes any oracle), and both merged
/// oracles (F32 sites with the ssm scales; the Q8_0 grid for expert sites) agreeing with the CPU hooks.
/// </summary>
// Serialized with the classes that toggle NemotronHTransformerModel.GroupedMoePrefill: a toggle between a hook run and its merged run switches the MoE body (grouped vs per-token)
// between the two and moved a tight oracle case once in ~6 parallel runs (layer 1 v_proj, F32Scaled).
[Collection("NemotronHMoeStatics")]
public sealed class NemotronHLoraGpuFixtureTests(ITestOutputHelper output)
{
    /// <summary>The SSM storages the GPU suites build (CUDA: F32Scaled; Vulkan: Nvfp4Scaled and F32Unscaled) and the Vulkan F32-arm twin.</summary>
    public static IEnumerable<object[]> Storages() => Enum.GetNames<Fx.SsmStorage>().Select(s => new object[] { s });
    public static IEnumerable<object[]> GpuStorages() => new[] { nameof(Fx.SsmStorage.F32Scaled), nameof(Fx.SsmStorage.Nvfp4Scaled), nameof(Fx.SsmStorage.F32Unscaled) }.Select(s => new object[] { s });

    [Theory]
    [MemberData(nameof(Storages))]
    public void Base_IsSane_AndRoutingUsesEveryExpertWithMargin(string storage)
    {
        var ssm = Enum.Parse<Fx.SsmStorage>(storage);
        using var fx = new Fx(ssm: ssm);
        using var cpu = fx.BuildCpu();
        float[] b = Fx.Run(cpu, null);
        Fx.AssertBaseSane(b, "CPU");
        var routing = Fx.CpuRouting(cpu, null);
        foreach (int l in Fx.MoeLayers)
        {
            output.WriteLine($"layer {l} selections: {string.Join(" ", routing.Selected[l])}");
            Assert.True(!routing.Unused(l).Any(), $"layer {l}: experts {string.Join(", ", routing.Unused(l))} are never selected, so their sites are dead");
        }
        output.WriteLine($"base: max |logit| {b.Max(Math.Abs):G4}, min router gap {routing.MinGap:G4}");
        Assert.True(routing.MinGap >= Fx.MinRouterGap, $"base router gap {routing.MinGap} < {Fx.MinRouterGap}");
    }

    public static IEnumerable<object[]> Groups() => Fx.CrossCheckGroups().SelectMany(g => GpuStorages().Select(s => new object[] { g, s[0] }));

    [Theory]
    [MemberData(nameof(Groups))]
    public void CrossCheckAdapter_KeepsTheRouterMargin(string group, string storage)
    {
        var ssm = Enum.Parse<Fx.SsmStorage>(storage);
        using var fx = new Fx(ssm: ssm);
        using var cpu = fx.BuildCpu();
        using var ad = Fx.GroupAdapter(group);
        var r = Fx.CpuRouting(cpu, ad);
        output.WriteLine($"{group}: min router gap {r.MinGap:G4}");
        Assert.True(r.MinGap >= Fx.MinRouterGap, $"{group}: router gap {r.MinGap} < {Fx.MinRouterGap}: a cross-backend effect comparison could see a flipped expert");
    }

    public static IEnumerable<object[]> Sites() => Fx.AllSites().Select(s => new object[] { s.Layer, s.Proj, nameof(Fx.SsmStorage.F32Scaled) })
        .Concat(Fx.AllSites().Where(s => s.Proj is "in_proj" or "out_proj")
            .SelectMany(s => new[] { new object[] { s.Layer, s.Proj, nameof(Fx.SsmStorage.Nvfp4AsF32Scaled) }, new object[] { s.Layer, s.Proj, nameof(Fx.SsmStorage.F32Unscaled) } }));
    public static IEnumerable<object[]> ExpertSitesF32() => Fx.ExpertSites().Select(s => new object[] { s.Layer, s.Proj });

    /// <summary>
    /// The grid merge itself, isolated: on the F32-bank twin of the fixture (same grid values, no activation quantization in the CPU expert GEMMs) the CPU hook and the
    /// merged oracle of every expert site agree to accumulation order.
    /// </summary>
    [Theory]
    [MemberData(nameof(ExpertSitesF32))]
    public void ExpertSite_GridMerge_MatchesTheCpuHook_OnF32Banks(int layer, string proj)
    {
        using var fx = new Fx(f32Banks: true);
        using var cpu = fx.BuildCpu();
        using var ad = Fx.GridAdapter("s", [(layer, proj)], scaleExp: layer == 7 ? 1 : 0);
        float[] b = Fx.Run(cpu, null), a = Fx.Run(cpu, ad);
        using var mfx = new Fx(f32Banks: true);
        mfx.MergeInto(ad);
        using var mcpu = mfx.BuildCpu();
        float effect = Fx.MaxDiff(a, b, "effect"), err = Fx.MaxDiff(a, Fx.Run(mcpu, null), "merged");
        output.WriteLine($"F32 banks, layer {layer} {proj}: effect {effect:G4}, CPU hook vs merged {err:G3}");
        Assert.True(effect > Fx.MinEffect, $"layer {layer} {proj}: effect {effect}");
        Assert.True(err < 1e-4f + 1e-4f * effect, $"layer {layer} {proj}: CPU hook vs grid-merged oracle {err} on F32 banks (effect {effect})");
    }

    /// <summary>Every single site moves the CPU logits (so its GPU case can fail), and its merged oracle (F32 or Q8_0 grid) matches the CPU hook.</summary>
    [Theory]
    [MemberData(nameof(Sites))]
    public void EverySite_HasItsOwnEffect_AndTheMergedOracleMatchesTheCpuHook(int layer, string proj, string storage)
    {
        var ssm = Enum.Parse<Fx.SsmStorage>(storage);
        bool expert = Fx.IsExpertSite(proj);
        // Non-expert sites run on the F32-bank twin: with Q8_0 banks the CPU expert GEMMs quantize their activations to int8, which DIGITIZES the hook's ~1e-7
        // reassociation drift upstream of a MoE layer into whole int8 steps. Measured: 0.0115 (k_proj, layer 1) and 8.6e-4 (in_proj, layer 4) on the scalar
        // (no-AVX) CPU path, 1e-6 on AVX2: rounding luck, not a hook property. Without activation quantization the tight bound holds on every ISA.
        using var fx = new Fx(f32Banks: !expert, ssm: ssm);
        using var cpu = fx.BuildCpu();
        using var ad = expert ? Fx.GridAdapter("s", [(layer, proj)], scaleExp: layer == 7 ? 1 : 0) : Fx.RandomAdapter("s", [(layer, proj)]);
        float[] b = Fx.Run(cpu, null), a = Fx.Run(cpu, ad);
        float effect = Fx.MaxDiff(a, b, "effect");

        using var mfx = new Fx(f32Banks: !expert, ssm: ssm);
        mfx.MergeInto(ad);
        using var mcpu = mfx.BuildCpu();
        float[] merged = Fx.Run(mcpu, null);
        float err = Fx.MaxDiff(a, merged, "merged");
        var rh = Fx.CpuRouting(cpu, ad);
        var rm = Fx.CpuRouting(mcpu, null);
        output.WriteLine($"{ssm} layer {layer} {proj}: effect {effect:G4}, CPU hook vs merged {err:G3}, router gap hook {rh.MinGap:G3} merged {rm.MinGap:G3}");
        foreach (int l in Fx.MoeLayers)
            Assert.True(rh.Selected[l].SequenceEqual(rm.Selected[l]), $"layer {layer} {proj}: MoE layer {l} selections differ between the hook and the merged model");
        Assert.True(effect > Fx.MinEffect, $"layer {layer} {proj}: the site's own effect {effect} is below {Fx.MinEffect}; the fixture cannot test it");
        // F32 sites: the CPU F32 GEMMs make hook and merge differ by accumulation order only. Expert sites: the CPU Q8_0 GEMM quantizes its activations per 32-block,
        // which the merged bank sees on (W + dW) and the hook only on W (its delta reads the F32 rows): dW (x - q8(x)). The relu-squared input of a down projection is
        // heavy tailed, so most of its elements sit far below the block's int8 step and that term reaches 25% of the effect here (measured: 0.2% .. 25%). On the F32-bank
        // twin the same comparison is 1e-6 (ExpertSite_GridMerge_MatchesTheCpuHook_OnF32Banks), so this arm only proves the delta was applied: a skipped delta gives
        // err == effect.
        float tol = expert ? 0.01f + 0.6f * effect : 1e-4f + 1e-4f * effect;
        Assert.True(err < tol, $"layer {layer} {proj}: CPU hook vs merged oracle {err} (tolerance {tol}, effect {effect})");
    }

    /// <summary>
    /// The two CPU references of the GPU suites. The F32-bank twin runs the experts on F32 activations, as the Vulkan F32-indexed arm does; the Q8_0 fixture quantizes
    /// them per 32-block, as the dp4a arm does (Q8_1, same blocks). Measured here: the two references differ by 0.10 on the base logits (heavy-tailed relu-squared
    /// inputs of the down projections), so a GPU arm must be compared with ITS twin, never across. Both twins route identically and keep the router margin for the
    /// base and every cross-check adapter, so either is a valid reference for selections.
    /// </summary>
    [Theory]
    [MemberData(nameof(GpuStorages))]
    public void ActivationTwins_RouteIdentically_WithMargin_AndTheirGapIsMeasured(string storage)
    {
        var ssm = Enum.Parse<Fx.SsmStorage>(storage);
        using var fq = new Fx(ssm: ssm);
        using var ff = new Fx(f32Banks: true, ssm: fq.CpuTwinSsm);
        using var cq = fq.BuildCpu();
        using var cf = ff.BuildCpu();
        float[] bq = Fx.Run(cq, null), bf = Fx.Run(cf, null);
        float floor = Fx.MaxDiff(bq, bf, "base");
        output.WriteLine($"base: int8-activation (Q8_0) vs F32-activation (F32 twin) experts {floor:G3}");
        Assert.True(floor < 0.2f, $"the activation twins differ by {floor} on the base logits");
        foreach (string g in new[] { "" }.Concat(Fx.CrossCheckGroups()))
        {
            using var ad = g.Length == 0 ? null : Fx.GroupAdapter(g);
            var rq = Fx.CpuRouting(cq, ad);
            var rf = Fx.CpuRouting(cf, ad);
            float cross = g.Length == 0 ? 0 : Fx.MaxDiff(Fx.Sub(Fx.Run(cf, ad), bf), Fx.Sub(Fx.Run(cq, ad), bq), "cross");
            output.WriteLine($"{(g.Length == 0 ? "base" : g)}: router gaps {rq.MinGap:G3} / {rf.MinGap:G3}, effect difference between the twins {cross:G3}");
            Assert.True(Math.Min(rq.MinGap, rf.MinGap) >= Fx.MinRouterGap, $"{g}: router gap below {Fx.MinRouterGap} on a twin");
            foreach (int l in Fx.MoeLayers) Assert.True(rq.Selected[l].SequenceEqual(rf.Selected[l]), $"{g}: the twins route layer {l} differently");
        }
    }

    public static IEnumerable<object[]> GpuMutants() =>
    [
        ["SkipSite", "in_proj"], ["SkipSite", "out_proj"], ["SkipSite", "q_proj"], ["SkipSite", "k_proj"], ["SkipSite", "v_proj"], ["SkipSite", "o_proj"],
        ["SkipSite", "up_proj"], ["SkipSite", "down_proj"], ["SkipSite", "mlp.gate"], ["SkipSite", "mlp.experts.*"], ["SkipSite", "mlp.shared_expert.*"], ["SkipSite", "mlp.latent_*"],
        ["WrongLayer", null!],
    ];

    /// <summary>
    /// The Vulkan suite's mutant list on the CPU host (same seam semantics: SkipSite by name / trailing-* prefix, WrongLayer = layer + 1), on the same fixture and
    /// all-sites adapter: every mutant must move the logits, so a GPU mutant that does not is a GPU finding, not a weak fixture.
    /// </summary>
    [Theory]
    [MemberData(nameof(GpuMutants))]
    public void GpuMutantList_MovesTheCpuLogits(string mutant, string? site)
    {
        using var fx = new Fx();
        using var cpu = fx.BuildCpu();
        using var ad = Fx.RandomAdapter("m", Fx.AllSites());
        float[] good = Fx.Run(cpu, ad);
        cpu.LoraMutant = Enum.Parse<NemotronHLoraMutant>(mutant); cpu.LoraMutantSite = site;
        float[] bad;
        try { bad = Fx.Run(cpu, ad); }
        finally { cpu.LoraMutant = NemotronHLoraMutant.None; cpu.LoraMutantSite = null; }
        float moved = Fx.MaxDiff(good, bad, "mutant");
        output.WriteLine($"{mutant} {site}: moves the CPU logits by {moved:G4}");
        Assert.True(moved > 0.05f, $"{mutant} {site} survived on the CPU (moved {moved})");
    }

    /// <summary>
    /// The Vulkan loader's own scale predicate (<c>VulkanNemotronHWeights.ValidateSsmScales</c>, #1038) on every SSM layer the Vulkan suite builds, base and merged:
    /// a fixture the loader refuses fails here on the CPU, not on the runner. Control: the CUDA / CPU storage (F32 with scale 0.5 / 2) IS refused.
    /// </summary>
    [Fact]
    public void VulkanSuiteFixtures_PassTheVulkanLoadersScaleCheck_AndTheControlIsRefused()
    {
        foreach (var ssm in new[] { Fx.SsmStorage.Nvfp4Scaled, Fx.SsmStorage.F32Unscaled })
        {
            using var fx = new Fx(ssm: ssm);
            foreach (var l in fx.Layers) if (l.Ssm is { } s) DotLLM.Vulkan.VulkanNemotronHWeights.ValidateSsmScales(s);
            using var ad = Fx.RandomAdapter("m", Fx.NonExpertSites());
            fx.MergeInto(ad);
            foreach (var l in fx.Layers) if (l.Ssm is { } s) DotLLM.Vulkan.VulkanNemotronHWeights.ValidateSsmScales(s);
            output.WriteLine($"{ssm}: accepted base and merged; ssm_in {fx.Layers[0].Ssm!.InQuantType} x {fx.Layers[0].Ssm!.InScale}");
        }
        using var control = new Fx(ssm: Fx.SsmStorage.F32Scaled);
        Assert.Contains("ssm_in", Assert.Throws<NotSupportedException>(() => DotLLM.Vulkan.VulkanNemotronHWeights.ValidateSsmScales(control.Layers[0].Ssm!)).Message);
    }

    [Fact]
    public void GridMerge_IsExact_AndARandomAdapterOnAnExpertIsRefusedByTheMerge()
    {
        using var fx = new Fx();
        using (var grid = Fx.GridAdapter("g", Fx.ExpertSites(), scaleExp: 1))
            fx.MergeInto(grid);   // throws unless every merged bank re-quantizes with zero rounding
        using var fx2 = new Fx();
        using var random = Fx.RandomAdapter("r", [(3, "mlp.experts.0.up_proj")]);
        Assert.Throws<InvalidOperationException>(() => fx2.MergeInto(random));
    }

    [Fact]
    public void DoRA_IsAdmittedByTheCpuHost_ItAppliesItSinceTheCpuSlice2375()
    {
        using var fx = new Fx();
        using var cpu = fx.BuildCpu();
        using var ad = Fx.RandomAdapter("d", [(1, "q_proj")]);
        unsafe
        {
            var (_, o) = Fx.Dims(1, "q_proj");
            nint m = LoraAdapter.AllocAligned(o);
            for (int i = 0; i < o; i++) ((float*)m)[i] = 1f;
            var w = ad.GetLayerWeights(1, "q_proj")!.Value;
            using var dora = new LoraAdapter("dora", Fx.Rank, Fx.Alpha, ["x"]);
            nint a = LoraAdapter.AllocAligned((long)o * Fx.Rank), b = LoraAdapter.AllocAligned((long)Fx.Rank * w.InputDim);
            // AllocAligned does not clear: unfilled factors are whatever the heap held, and the row norm was NaN in about half the runs.
            for (long i = 0; i < (long)o * Fx.Rank; i++) ((float*)a)[i] = 0.01f * (i % 5 - 2);
            for (long i = 0; i < (long)Fx.Rank * w.InputDim; i++) ((float*)b)[i] = 0.01f * (i % 7 - 3);
            dora.AddLayerWeights(1, "q_proj", new LoraLayerWeights(a, b, w.InputDim, o) { MagnitudeHandle = m });
            Assert.True(((IModel)cpu).SupportsDoraLora);
            cpu.RequireAdapterAcceptable(dora);   // admitted: g is built from the base weights (the numerical oracles are in NemotronHLoraTests.Dora.cs); the GPU hosts still refuse a layer-site DoRA (#2375 slices b, c)
        }
    }
}
