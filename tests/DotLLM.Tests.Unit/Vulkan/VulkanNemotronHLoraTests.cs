using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.NemotronHLoraGpuFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan Nemotron-H / Nemotron-H MoE model (#2143), on <see cref="Fx"/> (validated on the CPU by <c>NemotronHLoraGpuFixtureTests</c>).
/// <list type="bullet">
/// <item><b>Precondition</b> (<see cref="Base_IsSane_MatchesTheCpu_AndRoutesLikeIt"/>; repeated inside every oracle): one logit row per token, finite and of order one,
/// within a stated bound of the CPU, with the CPU's expert selections. A failure there says "FIXTURE BROKEN": it is not evidence about a hook.</item>
/// <item><b>Same-backend merged oracle, per site</b>: the adapter merged into an identical Vulkan model (no hook code), F32 sites in F32, expert sites into the Q8_0 grid
/// bank (re-quantized with zero rounding, checked on every merge). Selections of the two runs are asserted equal and the same MoE arm is asserted to have run.
/// Tight on the F32-activation indexed MoE arm; the default dp4a arm quantizes activations (int8), which the merged bank sees on <c>W + dW</c> and the hook only on
/// <c>W</c>, so there the expert check only proves the delta applied (a skipped delta gives err == effect).</item>
/// <item><b>CPU cross-check of EFFECTS</b> (<c>adapted - base</c> per backend) per site group, with the CPU router gaps of both runs above <see cref="Fx.MinRouterGap"/>
/// and the Vulkan selections equal to the CPU's first.</item>
/// <item>Mutants per site class (SkipSite, WrongLayer) must move the output; ForwardBatch per request; null / zero-scale identity.</item>
/// </list>
/// Every measured error and every site's own effect is printed. Tight tests pin the stage-1 tmp to F32; <see cref="DefaultArms_AllNonExpertSites_MatchTheMergedOracle"/>
/// runs the defaults (BF16 tmp, dp4a MoE arm).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanNemotronHLoraTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];
    private VulkanDevice? _dev;
    private string _spv = "";
    private readonly bool _savedMmvq = VulkanNemotronHTransformerModel.MoeMmvqEnabled;

    public VulkanNemotronHLoraTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        VulkanNemotronHTransformerModel.MoeMmvqEnabled = _savedMmvq;
        for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose();
        _dev?.Dispose();
    }

    /// <summary>
    /// The Vulkan fixture: NVFP4 SSM projections with per-tensor scales 0.5 / 2 (the only storage whose X.scale the Vulkan loader applies, #1038; real checkpoints
    /// carry X.scale on NVFP4 tensors), so the delta-after-scale placement is observable; <see cref="Fx.SsmStorage.F32Unscaled"/> is the scale-1 F32 arm of the SSM
    /// sites. NemotronHLoraGpuFixtureTests runs the loader's own scale predicate on both, base and merged.
    /// </summary>
    private Fx NewFx(string ssm = nameof(Fx.SsmStorage.Nvfp4Scaled)) { var fx = new Fx(ssm: Enum.Parse<Fx.SsmStorage>(ssm)); _owned.Add(fx); return fx; }

    /// <summary>A Vulkan model of <paramref name="fx"/>: all-row logits, routing capture on, stage-1 tmp pinned to F32 (the defaults are tested separately).</summary>
    private VulkanNemotronHTransformerModel Vk(Fx fx)
    {
        EnsureDevice();
        // The MoE expert kernel set (dp4a MMVQ vs F32 indexed) is chosen when the model is BUILT, from MoeMmvqEnabled: set it here, from the arm the test selected.
        // (At 3fb3912e the arm was switched after construction, so the "F32 arm" cases ran dp4a: 45 arm-precondition failures and 15 base floors of 0.043.)
        VulkanNemotronHTransformerModel.MoeMmvqEnabled = _mmvq;
        var vk = VulkanNemotronHTransformerModel.BuildFromPrebuiltWeights(_dev!, fx.Config, fx.Layers, fx.OutNorm, fx.Output, QuantizationType.F32, Fx.Vocab, Fx.Hidden, fx.Embed, QuantizationType.F32, _spv);
        _owned.Add(vk);
        Assert.True(vk.TrySetAllRowLogitsLimit(Fx.Prompt.Length), "FIXTURE BROKEN: the Vulkan model refused all-row logits");
        vk.CaptureRouting = true;
        vk.LoraTmpBf16Override = false;
        return vk;
    }

    private NemotronHTransformerModel Cpu(Fx fx) { var cpu = fx.BuildCpu(); _owned.Add(cpu); return cpu; }

    /// <summary>
    /// The CPU reference of a MoE arm: the F32-indexed arm reads F32 activations, so its reference is the F32-bank twin (same grid values, no activation rounding);
    /// the dp4a arm quantizes its activations per 32-block like the CPU Q8_0 GEMM, so its reference is the Q8_0 fixture. The twins differ by 0.10 on the base logits
    /// (NemotronHLoraGpuFixtureTests.ActivationTwins_*), so an arm is never compared across.
    /// </summary>
    private NemotronHTransformerModel CpuTwin(bool mmvq) { var t = new Fx(f32Banks: !mmvq, ssm: Fx.SsmStorage.Nvfp4AsF32Scaled); _owned.Add(t); return Cpu(t); }   // NVFP4 SSM values as F32: the Vulkan NVFP4 GEMV reads F32 activations

    /// <summary>Vulkan-vs-CPU base bound per arm: F32 arm vs the F32 twin (accumulation order only), dp4a arm vs the Q8_0 CPU (Q8_1 vs Q8_0 activation rounding).</summary>
    private static float BaseVsCpu(bool mmvq) => mmvq ? 0.25f : 0.02f;

    /// <summary>Selects the MoE expert arm for the rest of the test (restored at dispose): true = dp4a MMVQ (default), false = the F32-activation indexed kernels.</summary>
    private void Arm(bool mmvq)
    {
        EnsureDevice();
        if (mmvq) Skip.If(_dev is { HasIntegerDotProduct: false }, "device lacks integer dot product");
        _mmvq = mmvq;
    }

    /// <summary>The MoE arm the next <see cref="Vk"/> builds (default: dp4a, the production default; F32 indexed where the device lacks integer dot product).</summary>
    private bool _mmvq = true;

    private void EnsureDevice()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out _spv);
        if (_dev is null)
        {
            _dev = VulkanDevice.Create();
            _mmvq = _dev.HasIntegerDotProduct;
        }
    }

    private (float[] Logits, int[][] Routing, long Mmvq, long F32) RunVk(VulkanNemotronHTransformerModel vk, ILoraAdapter? ad)
    {
        VulkanNemotronHTransformerModel.MoePathCounters.Reset();
        float[] l = Fx.Run(vk, ad);
        long mmvq = Interlocked.Read(ref VulkanNemotronHTransformerModel.MoePathCounters.Mmvq), f32 = Interlocked.Read(ref VulkanNemotronHTransformerModel.MoePathCounters.F32Indexed);
        return (l, Fx.MoeLayers.Select(vk.CapturedRouting).ToArray(), mmvq, f32);
    }

    private static void AssertSameRouting(int[][] a, int[][] b, string what)
    {
        for (int i = 0; i < Fx.MoeLayers.Length; i++)
            Assert.True(a[i].SequenceEqual(b[i]), $"{what}: MoE layer {Fx.MoeLayers[i]} selected [{string.Join(" ", a[i])}] vs [{string.Join(" ", b[i])}]");
    }

    private static void AssertArm(bool mmvq, long viaMmvq, long viaF32, string what)
        => Assert.True(mmvq ? viaMmvq > 0 && viaF32 == 0 : viaF32 > 0 && viaMmvq == 0, $"{what}: the {(mmvq ? "dp4a" : "F32 indexed")} MoE arm did not run (mmvq {viaMmvq}, f32 {viaF32})");


    // ───────────────────────────── precondition ─────────────────────────────

    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void Base_IsSane_MatchesTheCpu_AndRoutesLikeIt(bool mmvq)
    {
        Arm(mmvq);   // BEFORE the model is built: the MoE kernel set is chosen at construction
        var vk = Vk(NewFx());
        var cpu = CpuTwin(mmvq);
        var (vb, vr, viaMmvq, viaF32) = RunVk(vk, null);
        Fx.AssertBaseSane(vb, "Vulkan");
        AssertArm(mmvq, viaMmvq, viaF32, "base");
        float[] cb = Fx.Run(cpu, null);
        var cr = Fx.CpuRouting(cpu, null);
        float floor = Fx.MaxDiff(vb, cb, "base Vulkan vs CPU");
        _output.WriteLine($"mmvq={mmvq}: base max |logit| {vb.Max(Math.Abs):G4}, Vulkan-vs-CPU ({(mmvq ? "Q8_0" : "F32-bank twin")}) {floor:G3}, CPU router gap {cr.MinGap:G3}");
        Assert.True(cr.MinGap >= Fx.MinRouterGap, $"FIXTURE BROKEN: CPU router gap {cr.MinGap}");
        AssertSameRouting(vr, Fx.MoeLayers.Select(l => cr.Selected[l]).ToArray(), "FIXTURE BROKEN: base Vulkan vs CPU routing");
        Assert.True(floor < BaseVsCpu(mmvq), $"FIXTURE BROKEN, not a LoRA result: base Vulkan-vs-CPU {floor} (bound {BaseVsCpu(mmvq)}, mmvq={mmvq})");
    }

    // ───────────────────────────── same-backend merged oracle, per site ─────────────────────────────

    public static IEnumerable<object[]> NonExpertSites() => Fx.NonExpertSites().Select(s => new object[] { s.Layer, s.Proj, nameof(Fx.SsmStorage.Nvfp4Scaled) })
        .Concat(Fx.NonExpertSites().Where(s => s.Proj is "in_proj" or "out_proj").Select(s => new object[] { s.Layer, s.Proj, nameof(Fx.SsmStorage.F32Unscaled) }));

    /// <remarks>On <c>Nvfp4Scaled</c> the merged model stores a merged ssm projection as F32 <c>scale * deq(W) + dW</c> with scale 1 (an NVFP4 tensor cannot hold W + dW / scale).</remarks>
    [SkippableTheory]
    [MemberData(nameof(NonExpertSites))]
    public void NonExpertSite_MatchesTheSameBackendMergedOracle(int layer, string proj, string ssm)
    {
        Arm(false);   // BEFORE the model is built: the MoE kernel set is chosen at construction
        var vk = Vk(NewFx(ssm));
        using var ad = Fx.RandomAdapter("s", [(layer, proj)]);
        var mfx = NewFx(ssm);
        mfx.MergeInto(ad);
        var mvk = Vk(mfx);
        var b = RunVk(vk, null);
        Fx.AssertBaseSane(b.Logits, "Vulkan");
        var a = RunVk(vk, ad);
        var m = RunVk(mvk, null);
        float effect = Fx.MaxDiff(a.Logits, b.Logits, "effect"), err = Fx.MaxDiff(a.Logits, m.Logits, "merged");
        _output.WriteLine($"{ssm} layer {layer} {proj}: effect {effect:G4}, Vulkan hook vs same-backend merged {err:G3}");
        Assert.True(effect > Fx.MinEffect, $"layer {layer} {proj}: the site's own effect {effect} is below {Fx.MinEffect}; the delta never reached the logits (or the fixture cannot test it)");
        AssertArm(false, a.Mmvq, a.F32, "hook"); AssertArm(false, m.Mmvq, m.F32, "merged");
        AssertSameRouting(a.Routing, m.Routing, $"layer {layer} {proj}: hook vs merged");
        float tol = 2e-3f + 2e-3f * effect;   // F16 factors (2^-11) and accumulation order
        Assert.True(err < tol, $"layer {layer} {proj}: Vulkan runtime LoRA differs from the same-backend merged oracle by {err} (tolerance {tol}, effect {effect})");
    }

    public static IEnumerable<object[]> ExpertSiteArms() =>
        Fx.ExpertSites().SelectMany(s => new[] { new object[] { s.Layer, s.Proj, false }, new object[] { s.Layer, s.Proj, true } });

    [SkippableTheory]
    [MemberData(nameof(ExpertSiteArms))]
    public void ExpertSite_MatchesTheGridMergedOracle(int layer, string proj, bool mmvq)
    {
        Arm(mmvq);   // BEFORE the model is built: the MoE kernel set is chosen at construction
        var vk = Vk(NewFx());
        using var ad = Fx.GridAdapter("g", [(layer, proj)], scaleExp: layer == 7 ? 1 : 0);   // layer 7: alpha / rank = 2 on the expert path
        var mfx = NewFx();
        mfx.MergeInto(ad);   // throws unless the merged bank re-quantizes with zero rounding
        var mvk = Vk(mfx);
        var b = RunVk(vk, null);
        Fx.AssertBaseSane(b.Logits, "Vulkan");
        var a = RunVk(vk, ad);
        var m = RunVk(mvk, null);
        float effect = Fx.MaxDiff(a.Logits, b.Logits, "effect"), err = Fx.MaxDiff(a.Logits, m.Logits, "merged");
        _output.WriteLine($"mmvq={mmvq} layer {layer} {proj}: effect {effect:G4}, Vulkan hook vs grid-merged {err:G3}");
        Assert.True(effect > Fx.MinEffect, $"layer {layer} {proj}: the expert's own effect {effect} is below {Fx.MinEffect}; the delta never reached the logits");
        AssertArm(mmvq, a.Mmvq, a.F32, "hook"); AssertArm(mmvq, m.Mmvq, m.F32, "merged");
        AssertSameRouting(a.Routing, m.Routing, $"layer {layer} {proj}: hook vs merged");
        // F32 arm: grid factors are exact in F16, so only accumulation order differs. dp4a arm: dW (x - q(x)) (see the class remarks) reaches 25% of the effect on
        // the CPU's int8 arm; a skipped or misplaced delta gives err ~ effect.
        float tol = mmvq ? 0.01f + 0.6f * effect : 2e-3f + 2e-3f * effect;
        Assert.True(err < tol, $"layer {layer} {proj} (mmvq={mmvq}): Vulkan runtime expert LoRA differs from the grid-merged oracle by {err} (tolerance {tol}, effect {effect})");
    }

    /// <summary>The defaults: BF16 stage-1 tmp (#2142) and the dp4a MoE arm, every non-expert site at once.</summary>
    [SkippableFact]
    public void DefaultArms_AllNonExpertSites_MatchTheMergedOracle()
    {
        Arm(true);   // BEFORE the model is built: the MoE kernel set is chosen at construction
        var vk = Vk(NewFx());
        vk.LoraTmpBf16Override = null;
        using var ad = Fx.RandomAdapter("all", Fx.NonExpertSites());
        var mfx = NewFx();
        mfx.MergeInto(ad);
        var mvk = Vk(mfx);
        var b = RunVk(vk, null);
        var a = RunVk(vk, ad);
        var m = RunVk(mvk, null);
        float effect = Fx.MaxDiff(a.Logits, b.Logits, "effect"), err = Fx.MaxDiff(a.Logits, m.Logits, "merged");
        _output.WriteLine($"defaults (BF16 tmp, dp4a): all non-expert sites: effect {effect:G4}, hook vs merged {err:G3}");
        Assert.True(effect > Fx.MinEffect);
        // BF16 tmp rounds B x to 2^-9 relative; the dp4a arm re-rounds the experts' int8 inputs, which digitizes any difference upstream of a MoE layer.
        float tol = 0.02f + 0.02f * effect;
        Assert.True(err < tol, $"defaults: Vulkan runtime LoRA vs same-backend merged {err} (tolerance {tol}, effect {effect})");
    }

    // ───────────────────────────── CPU cross-check of effects ─────────────────────────────

    public static IEnumerable<object[]> Groups() => Fx.CrossCheckGroups().Select(g => new object[] { g });

    [SkippableTheory]
    [MemberData(nameof(Groups))]
    public void Group_EffectMatchesTheCpu_WithTheSameSelections(string group)
    {
        Arm(false);   // BEFORE the model is built: the MoE kernel set is chosen at construction
        var vk = Vk(NewFx());
        var cpu = CpuTwin(false);   // F32 activations on both sides
        using var ad = Fx.GroupAdapter(group);
        var vb = RunVk(vk, null);
        var va = RunVk(vk, ad);
        float[] cb = Fx.Run(cpu, null), ca = Fx.Run(cpu, ad);
        var crb = Fx.CpuRouting(cpu, null);
        var cra = Fx.CpuRouting(cpu, ad);
        float floor = Fx.MaxDiff(vb.Logits, cb, "base Vulkan vs CPU");
        float vEffect = Fx.MaxDiff(va.Logits, vb.Logits, "Vulkan effect"), cEffect = Fx.MaxDiff(ca, cb, "CPU effect");
        float cross = Fx.MaxDiff(Fx.Sub(va.Logits, vb.Logits), Fx.Sub(ca, cb), "effect Vulkan vs CPU");
        _output.WriteLine($"{group}: Vulkan effect {vEffect:G4}, CPU effect {cEffect:G4}, effect difference {cross:G3}, base floor {floor:G3}, CPU router gaps {crb.MinGap:G3} / {cra.MinGap:G3}");
        Assert.True(floor < BaseVsCpu(false), $"FIXTURE BROKEN, not a LoRA result: base Vulkan-vs-CPU {floor}");
        Assert.True(Math.Min(crb.MinGap, cra.MinGap) >= Fx.MinRouterGap, $"FIXTURE BROKEN: {group}: CPU router gap below {Fx.MinRouterGap}");
        AssertSameRouting(vb.Routing, Fx.MoeLayers.Select(l => crb.Selected[l]).ToArray(), $"{group}: base Vulkan vs CPU");
        AssertSameRouting(va.Routing, Fx.MoeLayers.Select(l => cra.Selected[l]).ToArray(), $"{group}: adapted Vulkan vs CPU");
        Assert.True(vEffect > Fx.MinEffect, $"{group}: the adapter must move the Vulkan logits (effect {vEffect})");
        // F32 activations on both sides (the F32 arm and the F32-bank twin): F16 factors on the Vulkan side, accumulation order, the base drift.
        float tol = 3f * floor + 0.02f + 0.03f * cEffect;
        Assert.True(cross < tol, $"{group}: the Vulkan adapter effect differs from the CPU's by {cross} (tolerance {tol}; effects {vEffect} / {cEffect}, base floor {floor})");
    }

    // ───────────────────────────── mutants, identity, batch ─────────────────────────────

    public static IEnumerable<object[]> Mutants() =>
    [
        ["SkipSite", "in_proj"], ["SkipSite", "out_proj"], ["SkipSite", "q_proj"], ["SkipSite", "k_proj"], ["SkipSite", "v_proj"], ["SkipSite", "o_proj"],
        ["SkipSite", "up_proj"], ["SkipSite", "down_proj"], ["SkipSite", "mlp.gate"], ["SkipSite", "mlp.experts.*"], ["SkipSite", "mlp.shared_expert.*"], ["SkipSite", "mlp.latent_*"],
        ["WrongLayer", null!],
    ];

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_MovesTheOutput_SoTheOracleTestsCanFail(string mutantName, string? site)
    {
        var vk = Vk(NewFx());
        using var ad = Fx.RandomAdapter("m", Fx.AllSites());
        float[] good = Fx.Run(vk, ad);
        vk.LoraMut = Enum.Parse<VulkanNemotronHTransformerModel.LoraMutantVk>(mutantName); vk.LoraMutSite = site;
        float[] bad;
        try { bad = Fx.Run(vk, ad); }
        finally { vk.LoraMut = VulkanNemotronHTransformerModel.LoraMutantVk.None; vk.LoraMutSite = null; }
        float moved = Fx.MaxDiff(good, bad, "mutant");
        _output.WriteLine($"{mutantName} {site}: moves the logits by {moved:G4}");
        Assert.True(moved > 0.05f, $"{mutantName} {site} survived (moved {moved})");
    }

    [SkippableFact]
    public void NullAdapter_AndZeroScale_AreBitIdentical_AndDispatchesRan()
    {
        var vk = Vk(NewFx());
        float[] b = Fx.Run(vk, null);
        using var zero = Fx.RandomAdapter("z", Fx.AllSites(), alpha: 0f);
        float[] z = Fx.Run(vk, zero);
        for (int i = 0; i < b.Length; i++) Assert.True(b[i] == z[i], $"zero-scale adapter changed logit {i}: {b[i]} vs {z[i]}");
        using var live = Fx.RandomAdapter("l", Fx.AllSites());
        long sites0 = vk.LoraSiteDispatches, experts0 = vk.LoraExpertDispatches;
        float effect = Fx.MaxDiff(Fx.Run(vk, live), b, "live");
        _output.WriteLine($"all sites: effect {effect:G4}, token-site dispatches {vk.LoraSiteDispatches - sites0}, expert dispatches {vk.LoraExpertDispatches - experts0}");
        Assert.True(effect > Fx.MinEffect);
        Assert.True(vk.LoraSiteDispatches > sites0 && vk.LoraExpertDispatches > experts0, "token-level and expert hooks must both have run");
        float[] again = Fx.Run(vk, null);
        for (int i = 0; i < b.Length; i++) Assert.True(b[i] == again[i], $"the base forward after an adapted one differs at {i}: {b[i]} vs {again[i]}");
    }

    [SkippableFact]
    public void ForwardBatch_AppliesEachRequestsOwnAdapter_LikeForward()
    {
        var vk = Vk(NewFx());
        using var ad = Fx.RandomAdapter("fb", Fx.AllSites());
        int[] pos = Enumerable.Range(0, Fx.Prompt.Length).ToArray();
        int v = Fx.Vocab;

        // One request: the last row equals Forward's.
        float[] direct = Fx.Run(vk, ad), baseLogits = Fx.Run(vk, null);
        vk.ResetSequenceState();
        var outs = ((IModel)vk).ForwardBatch([new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, Adapter = ad, LastTokenLogitsOnly = true }], -1);
        try
        {
            float[] last = Last(outs[0], v);
            float e1 = Fx.MaxDiff(last, direct[^v..], "single");
            _output.WriteLine($"single request: |batch - Forward| {e1:G3}, effect {Fx.MaxDiff(last, baseLogits[^v..], "eff"):G4}");
            Assert.True(e1 < 1e-5f, $"ForwardBatch did not apply the adapter like Forward ({e1})");
            Assert.True(Fx.MaxDiff(last, baseLogits[^v..], "eff") > Fx.MinEffect);
        }
        finally { foreach (var t in outs) t.Dispose(); }

        // Two requests, one adapted and one not, each with its own recurrent state: each equals its own per-request forward.
        float[] refA, refB;
        using (var s = vk.CreateSsmState()) using (var t = vk.ForwardAdapted(Fx.Prompt, pos, -1, null, s, ad)) refA = Last(t, v);
        using (var s = vk.CreateSsmState()) using (var t = vk.ForwardAdapted(Fx.Prompt, pos, -1, null, s, null)) refB = Last(t, v);
        using var sa = vk.CreateSsmState();
        using var sb = vk.CreateSsmState();
        var two = ((IModel)vk).ForwardBatch(
        [
            new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, SsmState = sa, Adapter = ad, LastTokenLogitsOnly = true },
            new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, SsmState = sb, Adapter = null, LastTokenLogitsOnly = true },
        ], -1);
        try
        {
            float ea = Fx.MaxDiff(Last(two[0], v), refA, "adapted"), eb = Fx.MaxDiff(Last(two[1], v), refB, "plain");
            _output.WriteLine($"two requests: adapted {ea:G3}, plain {eb:G3}, adapted-vs-plain {Fx.MaxDiff(refA, refB, "ab"):G4}");
            Assert.True(ea < 1e-5f && eb < 1e-5f, $"ForwardBatch with mixed adapters: adapted {ea}, plain {eb}");
            Assert.True(Fx.MaxDiff(refA, refB, "ab") > Fx.MinEffect, "the two requests must differ (each its own adapter)");
        }
        finally { foreach (var t in two) t.Dispose(); }

        // Admission is whole and before any work; 2+ adapted requests still need per-sequence state.
        using var bad = new LoraAdapter("bad", Fx.Rank, Fx.Alpha, ["x"]);
        bad.AddLayerWeights(0, "norm", new LoraLayerWeights(LoraAdapter.AllocAligned(Fx.Hidden * Fx.Rank), LoraAdapter.AllocAligned(Fx.Rank * Fx.Hidden), Fx.Hidden, Fx.Hidden));
        Assert.Contains("norm", Assert.Throws<LoraNotSupportedException>(() => ((IModel)vk).ForwardBatch(
        [
            new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, SsmState = sa, Adapter = ad },
            new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, SsmState = sb, Adapter = bad },
        ], -1)).Message);
        Assert.Throws<ArgumentException>(() => ((IModel)vk).ForwardBatch(
        [
            new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, Adapter = ad },
            new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, Adapter = ad },
        ], -1));
    }


    // ───────────────────────────── recurrent state / KV ownership (#2143 review HIGH 1) ─────────────────────────────

    public static IEnumerable<object[]> OwnershipScenarios() => new[] { "kv", "kv-mutant", "state", "state-mutant", "model-owned", "model-owned-mutant", "batch" }.Select(s => new object[] { s });

    /// <summary>
    /// A continuation under another adapter (or the base model) is refused before any recording: each guard alone (the other holder fresh or absent), and with that guard
    /// removed (mutant) the same scenario runs, proving the guard is what refuses. A refused batch runs no request.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(OwnershipScenarios))]
    public void Ownership_ForeignContinuationIsRefused_EachGuardAlone(string scenario)
    {
        var vk = Vk(NewFx());
        using var a = Fx.RandomAdapter("A", Fx.NonExpertSites(), seed: 11);
        using var b = Fx.RandomAdapter("B", Fx.NonExpertSites(), seed: 12);
        int[] pos = Enumerable.Range(0, Fx.Prompt.Length).ToArray(), next = [4], nextPos = [Fx.Prompt.Length];
        void Run(int[] t, int[] p, DotLLM.Core.Attention.IKvCache? kv, ISsmState? s, ILoraAdapter? ad)
        {
            var outs = ((IModel)vk).ForwardBatch([new SequenceForwardRequest { TokenIds = t, Positions = p, KvCache = kv!, SsmState = s, Adapter = ad }], -1);
            foreach (var o in outs) o.Dispose();
        }
        bool mutant = scenario.EndsWith("-mutant", StringComparison.Ordinal);
        Exception? ex;
        switch (scenario)
        {
            case "kv" or "kv-mutant":
                {
                    using var kv = vk.CreateKvCache(32);
                    using var s1 = vk.CreateSsmState();
                    using var s2 = vk.CreateSsmState();
                    Run(Fx.Prompt, pos, kv, s1, a);
                    vk.LoraOwnerMutant = mutant ? NemotronHLora.OwnerMutant.SkipKv : NemotronHLora.OwnerMutant.None;
                    ex = Record.Exception(() => Run(next, nextPos, kv, s2, b));
                    break;
                }
            case "state" or "state-mutant":
                {
                    using var s = vk.CreateSsmState();
                    Run(Fx.Prompt, pos, null, s, a);
                    vk.LoraOwnerMutant = mutant ? NemotronHLora.OwnerMutant.SkipState : NemotronHLora.OwnerMutant.None;
                    ex = Record.Exception(() => Run(next, nextPos, null, s, b));
                    break;
                }
            case "model-owned" or "model-owned-mutant":
                {
                    using (var t = vk.Forward(Fx.Prompt, pos, -1, null, a)) { }
                    vk.LoraOwnerMutant = mutant ? NemotronHLora.OwnerMutant.SkipState : NemotronHLora.OwnerMutant.None;
                    ex = Record.Exception(() => { using var t = vk.Forward(next, nextPos, -1, null, (ILoraAdapter?)null); });
                    break;
                }
            default:
                {
                    using var s0 = vk.CreateSsmState();
                    using var s1 = vk.CreateSsmState();
                    Run(Fx.Prompt, pos, null, s1, a);
                    ex = Record.Exception(() => ((IModel)vk).ForwardBatch(
                    [
                        new SequenceForwardRequest { TokenIds = Fx.Prompt, Positions = pos, KvCache = null!, SsmState = s0, Adapter = b },
                        new SequenceForwardRequest { TokenIds = next, Positions = nextPos, KvCache = null!, SsmState = s1, Adapter = b },
                    ], -1));
                    Assert.False(LoraOwnership.Get(s0).Bound, "request 0 ran although the batch was refused");
                    break;
                }
        }
        vk.LoraOwnerMutant = NemotronHLora.OwnerMutant.None;
        _output.WriteLine($"{scenario}: {(ex is null ? "ran" : ex.GetType().Name + ": " + ex.Message)}");
        if (mutant) Assert.Null(ex);
        else Assert.IsType<LoraStateConflictException>(ex);
    }
    /// <summary>
    /// #2143 review MEDIUM 5: no token-level site count is refused. The delta kernels are sharded by site ordinal (one descriptor pool per shard); with the shard size
    /// forced down to 5 sites the all-sites adapter runs on several shards and must give the single-shard logits bit for bit.
    /// </summary>
    [SkippableFact]
    public void ManySites_AreShardedAcrossDescriptorPools_NotRefused()
    {
        var vk = Vk(NewFx());
        using var ad = Fx.RandomAdapter("many", Fx.AllSites());
        float[] one = Fx.Run(vk, ad);
        int saved = VulkanNemotronHTransformerModel.LoraSitesPerShard;
        var vk2 = Vk(NewFx());
        VulkanNemotronHTransformerModel.LoraSitesPerShard = 5;
        float[] many;
        try { many = Fx.Run(vk2, ad); }
        finally { VulkanNemotronHTransformerModel.LoraSitesPerShard = saved; }
        _output.WriteLine($"shards: {vk2.LoraSiteShards}, |one shard - many| {Fx.MaxDiff(one, many, "shards"):G3}");
        Assert.True(vk2.LoraSiteShards > 1, "the forced shard size did not produce several shards");
        Assert.Equal(one, many);
    }
    private static unsafe float[] Last(ITensor t, int v) => new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * v, v).ToArray();
}
