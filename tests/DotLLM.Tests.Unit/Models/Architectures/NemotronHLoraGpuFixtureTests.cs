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
public sealed class NemotronHLoraGpuFixtureTests(ITestOutputHelper output)
{
    [Fact]
    public void Base_IsSane_AndRoutingUsesEveryExpertWithMargin()
    {
        using var fx = new Fx();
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

    public static IEnumerable<object[]> Groups() => Fx.CrossCheckGroups().Select(g => new object[] { g });

    [Theory]
    [MemberData(nameof(Groups))]
    public void CrossCheckAdapter_KeepsTheRouterMargin(string group)
    {
        using var fx = new Fx();
        using var cpu = fx.BuildCpu();
        using var ad = Fx.GroupAdapter(group);
        var r = Fx.CpuRouting(cpu, ad);
        output.WriteLine($"{group}: min router gap {r.MinGap:G4}");
        Assert.True(r.MinGap >= Fx.MinRouterGap, $"{group}: router gap {r.MinGap} < {Fx.MinRouterGap}: a cross-backend effect comparison could see a flipped expert");
    }

    public static IEnumerable<object[]> Sites() => Fx.AllSites().Select(s => new object[] { s.Layer, s.Proj });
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
    public void EverySite_HasItsOwnEffect_AndTheMergedOracleMatchesTheCpuHook(int layer, string proj)
    {
        using var fx = new Fx();
        using var cpu = fx.BuildCpu();
        bool expert = Fx.IsExpertSite(proj);
        using var ad = expert ? Fx.GridAdapter("s", [(layer, proj)], scaleExp: layer == 7 ? 1 : 0) : Fx.RandomAdapter("s", [(layer, proj)]);
        float[] b = Fx.Run(cpu, null), a = Fx.Run(cpu, ad);
        float effect = Fx.MaxDiff(a, b, "effect");

        using var mfx = new Fx();
        mfx.MergeInto(ad);
        using var mcpu = mfx.BuildCpu();
        float[] merged = Fx.Run(mcpu, null);
        float err = Fx.MaxDiff(a, merged, "merged");
        var rh = Fx.CpuRouting(cpu, ad);
        var rm = Fx.CpuRouting(mcpu, null);
        output.WriteLine($"layer {layer} {proj}: effect {effect:G4}, CPU hook vs merged {err:G3}, router gap hook {rh.MinGap:G3} merged {rm.MinGap:G3}");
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
    public void DoRA_IsRefusedByName_ByTheCpuHost()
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
            dora.AddLayerWeights(1, "q_proj", new LoraLayerWeights(a, b, w.InputDim, o) { MagnitudeHandle = m });
            Assert.Contains("DoRA", Assert.Throws<LoraNotSupportedException>(() => cpu.RequireAdapterAcceptable(dora)).Message);
        }
    }
}
