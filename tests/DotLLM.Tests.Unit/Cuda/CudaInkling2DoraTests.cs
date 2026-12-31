using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Cuda.Inkling2CudaRig;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Layer-site DoRA on the CUDA Inkling 2 model (#2516): <c>y = g (.) (K W0 x + s B A x)</c> at every adapted projection (attention, router, routed experts, loop controllers), g formed from the quantized weights
/// read in place and uploaded F16. The oracle is the CPU reference (itself pinned to an F64 merged-weights oracle by <see cref="Inkling2DoraLayerSiteTests"/>) on the Q8-exact fixture. The comparison is the
/// adapter's EFFECT on each side, <c>(cudaDora - cudaBase) - (cpuDora - cpuBase)</c>, with the CPU's expert selections replayed on the device (so a top-k near-tie flip cannot masquerade as a DoRA mismatch);
/// the router group is unpinned and judged by the effect difference alone. Each group also runs plain LoRA (same factors, no magnitude): it must differ from the DoRA run, and two mutants (g dropped, g table read
/// one row late) must each leave the CPU effect by more than the bound.
/// <para><b>Hardware:</b> built on the dev host; run on ZLUDA where it loads (functional), the RTX 3060 is the confirming run.</para>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaInkling2DoraTests : IDisposable
{
    private const int Rank = 5;
    /// <summary>
    /// Seed of the magnitude draws. How strongly a wrong g moves the logits through the dynamic-conv projections and the K controller depends on the draw (seeds 11-16 on the 3060: 0 to 4 of 9 cases of those
    /// groups failed the 2x-bound mutant requirement); 15 is the first seed where every case of the suite discriminates. The mutants are the discriminating evidence, so the seed is pinned, not swept.
    /// </summary>
    private const int MagnitudeSeed = 15;
    private const float Alpha = 7f;
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];
    private readonly ITestOutputHelper _out;
    private readonly List<IDisposable> _owned = [];

    public CudaInkling2DoraTests(ITestOutputHelper output) => _out = output;
    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); }

    private static float AmpOf(string group) => group switch { "k_conv_proj" => 0.6f, "controllers:k" => 0.6f, "controllers:attn" => 0.05f, _ => 0.1f };
    /// <summary>
    /// The span the fixture draws g from. The 0.8..1.2 span of the CPU/Vulkan fixture leaves the projections that feed a normalisation (q_proj / rel_proj through the QK clip, attn_sink, the conv projections,
    /// the loop controllers) with a DoRA-vs-plain gap and a mutant displacement of only 0.03-0.35 against bounds of 0.06-0.17 (#2516: 16 of 53 cases could not discriminate, while the CUDA effect matched the CPU
    /// to 0.005-0.016 everywhere). A wide span makes g a large, observable per-row change, so the mutants (g dropped, g read one row late) move the logits well past twice the bound.
    /// </summary>
    private static (double Lo, double Hi) GRange(string group) => group is "mlp.gate" or "o_proj" or "gate_attn" || IsExpert(group) ? (0.8, 1.2)
        : group is "k_conv_proj" or "v_conv_proj" or "controllers:k" ? (0.02, 5.0)   // the dynamic-conv projections and the K controller dilute a per-row g the most
        : (0.3, 1.7);
    private static bool IsExpert(string group) => group.StartsWith("experts:", StringComparison.Ordinal);
    public static IEnumerable<object[]> Groups() => Inkling2DoraLayerSiteTests.Groups();
    public static IEnumerable<object[]> MutantGroups()
    {
        foreach (var m in new[] { "DoraDropG", "DoraShiftedG" })
            foreach (var g in Inkling2DoraLayerSiteTests.Groups()) yield return new object[] { m, g[0] };
    }

    private (Inkling2LoraFixture Fx, Inkling2TransformerModel Cpu, CudaInkling2TransformerModel Cuda) Rig(bool nvfp4)
    {
        string ptx = RequireGpu();
        var fx = nvfp4 ? new Inkling2LoraFixture(grid: true, nvfp4Experts: true) : new Inkling2LoraFixture(q8Exact: true);
        _owned.Add(fx);
        var cudaFile = GgufFile.Open(fx.WriteGguf(q8: true)); _owned.Add(cudaFile);
        var cpuFile = GgufFile.Open(fx.WriteGguf(q8: false)); _owned.Add(cpuFile);
        var cpu = Inkling2TransformerModel.LoadFromGguf(cpuFile, GgufModelConfigExtractor.Extract(cpuFile.Metadata), ThreadingConfig.SingleThreaded, new Inkling2Options(ConvState: Inkling2ConvStateStorage.BF16));
        _owned.Add(cpu);
        var cuda = CudaInkling2TransformerModel.LoadFromGguf(cudaFile, GgufModelConfigExtractor.Extract(cudaFile.Metadata), 0, ptx, new CudaInkling2Options(MaxChunk: 128));
        _owned.Add(cuda);
        return (fx, cpu, cuda);
    }

    private (float[] Base, float[] Dora) Pair(Inkling2TransformerModel cpu, CudaInkling2TransformerModel cuda, ILoraAdapter adapter, bool pin, out float[] cpuEffect, out float[] cpuBase)
    {
        float[] cb, ca, ub, ua;
        if (pin)
        {
            var (b, rb) = CpuRunRouted(cpu, Prompt); var (a, ra) = CpuRunRouted(cpu, Prompt, adapter);
            cb = b; ca = a;
            cuda.ForcedRoute = (slot, pos0, t) => rb.Slice(slot, pos0, t);
            try { ub = CudaRun(cuda, null); } finally { cuda.ForcedRoute = null; }
            cuda.ForcedRoute = (slot, pos0, t) => ra.Slice(slot, pos0, t);
            try { ua = CudaRun(cuda, adapter); } finally { cuda.ForcedRoute = null; }
        }
        else { cb = CpuRun(cpu, Prompt); ca = CpuRun(cpu, Prompt, adapter); ub = CudaRun(cuda, null); ua = CudaRun(cuda, adapter); }
        cpuEffect = Sub(ca, cb); cpuBase = cb;
        return (ub, ua);
    }

    private static float[] CudaRun(CudaInkling2TransformerModel m, ILoraAdapter? adapter)
    {
        m.ResetSequenceState();
        using var r = ((DotLLM.Core.Models.IModel)m).Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, adapter, null, false);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }

    private (Inkling2LoraFixture Fx, LoraAdapter Dora, LoraAdapter Plain, Inkling2TransformerModel Cpu, CudaInkling2TransformerModel Cuda) Setup(string group)
    {
        var (fx, cpu, cuda) = Rig(IsExpert(group));
        (double lo, double hi) = GRange(group);
        var sites = Inkling2DoraLayerSiteTests.SitesOfGroup(group).ToList();
        var dora = fx.BuildDoraAdapter("dora", sites, Rank, Alpha, out _, amplitude: AmpOf(group), lo: lo, hi: hi, seed: MagnitudeSeed);
        var plain = Inkling2LoraFixture.BuildAdapter("plain", sites, Rank, Alpha, amplitude: AmpOf(group));
        _owned.Add(dora); _owned.Add(plain);
        return (fx, dora, plain, cpu, cuda);
    }

    /// <summary>Bound: 3x the base CUDA-vs-CPU floor + 5% of the adapter effect (the plain-LoRA suite's calibration), plus a small absolute term.</summary>
    private static float Bound(float floor, float effect) => 3 * floor + 0.05f * effect + 0.01f;

    [SkippableTheory]
    [MemberData(nameof(Groups))]
    public void SiteGroup_MatchesTheCpuReference_AndDiffersFromPlainLora(string group)
    {
        var (_, dora, plain, cpu, cuda) = Setup(group);
        bool pin = group != "mlp.gate";   // the router group changes the selections themselves
        var (ub, ua) = Pair(cpu, cuda, dora, pin, out var cpuEffect, out var cpuBase);
        float floor = MaxAbs(Sub(ub, cpuBase)), effect = MaxAbs(cpuEffect), err = MaxAbs(Sub(Sub(ua, ub), cpuEffect));
        float notPlain = MaxAbs(Sub(ua, CudaRun(cuda, plain)));
        _out.WriteLine($"{group}: floor {floor:G3}, CPU effect {effect:G4}, CUDA effect-vs-CPU {err:G3} (bound {Bound(floor, effect):G3}), DoRA-vs-plain {notPlain:G4}; epilogues {cuda.DoraEpilogueLaunches}, expansions {cuda.DoraExpertExpansions}, router {cuda.DoraRouterScalings}");
        Assert.True(cuda.DoraEpilogueLaunches + cuda.DoraExpertExpansions + cuda.DoraRouterScalings > 0, "no DoRA launch ran: the g path was never exercised");
        Assert.True(effect > 10 * floor && effect > 0.1f, $"{group}: the adapter must be observable (effect {effect}, floor {floor})");
        Assert.True(notPlain > 3 * Bound(floor, effect), $"{group}: DoRA must differ from plain LoRA on CUDA (by {notPlain})");
        Assert.True(err <= Bound(floor, effect), $"{group}: CUDA DoRA effect differs from the CPU's by {err} (bound {Bound(floor, effect)})");
    }

    [SkippableTheory]
    [MemberData(nameof(MutantGroups))]
    public void Mutant_IsCaught(string mutant, string group)
    {
        var (_, dora, _, cpu, cuda) = Setup(group);
        bool pin = group != "mlp.gate";
        var (ub0, _) = Pair(cpu, cuda, dora, pin, out var cpuEffect, out var cpuBase);
        float floor = MaxAbs(Sub(ub0, cpuBase)), effect = MaxAbs(cpuEffect);
        cuda.Mutant = Enum.Parse<CudaInkling2Mutant>(mutant);
        float err;
        try { var (ub, ua) = Pair(cpu, cuda, dora, pin, out _, out _); err = MaxAbs(Sub(Sub(ua, ub), cpuEffect)); }
        finally { cuda.Mutant = CudaInkling2Mutant.None; }
        _out.WriteLine($"{group} / {mutant}: effect-vs-CPU {err:G4} (bound {Bound(floor, effect):G3})");
        Assert.True(err > 2 * Bound(floor, effect), $"{group} / {mutant}: the mutant stayed within {err} of the CPU effect (bound {Bound(floor, effect)}): the comparison cannot detect it");
    }

    /// <summary>A scale-0 DoRA adapter still rescales (m / ||W0||): g must apply on the device even though there is no delta.</summary>
    [SkippableFact]
    public void ScaleZero_StillAppliesG_OnTheDevice()
    {
        var (fx, cpu, cuda) = Rig(false);
        var sites = Inkling2DoraLayerSiteTests.SitesOfGroup("q_proj").ToList();
        using var adapter = fx.BuildDoraAdapter("dora-s0", sites, Rank, 0f, out _, amplitude: 0.1f, lo: 0.3, hi: 1.7);
        var (ub, ua) = Pair(cpu, cuda, adapter, true, out var cpuEffect, out var cpuBase);
        float floor = MaxAbs(Sub(ub, cpuBase)), effect = MaxAbs(cpuEffect), err = MaxAbs(Sub(Sub(ua, ub), cpuEffect));
        _out.WriteLine($"scale 0: floor {floor:G3}, CPU effect {effect:G4}, mismatch {err:G3}");
        Assert.True(effect > 0.1f, "a scale-0 DoRA adapter must move the logits through g alone");
        Assert.True(err <= Bound(floor, effect), $"scale-0 DoRA mismatch {err}");
    }

    /// <summary>A no-adapter run is unchanged by DoRA support: the same logits before and after a DoRA adapter was used (no stale g binds).</summary>
    [SkippableFact]
    public void NoAdapter_AfterADoraRun_IsByteIdentical()
    {
        var (_, dora, _, _, cuda) = Setup("q_proj");
        float[] before = CudaRun(cuda, null);
        _ = CudaRun(cuda, dora);
        float[] after = CudaRun(cuda, null);
        Assert.True(before.AsSpan().SequenceEqual(after), "the no-adapter logits changed after a DoRA run");
    }
}
