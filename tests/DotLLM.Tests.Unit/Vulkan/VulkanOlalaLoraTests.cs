using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Vulkan.OlalaLoraSyntheticFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan Olala forward (#2166). Oracle: the adapter MERGED into the weights of an identical model on the SAME backend (Vulkan hook vs Vulkan merged,
/// <see cref="OlalaLoraSyntheticFixture"/>); before logits are compared, every layer's expert selection of the two runs is asserted identical (a router or expert delta can move the routing).
/// Prefill of 12 tokens then 3 single-token decode steps, in the shipped BF16-activation arm and in the F32-activation reference arm (a tighter instrument: only the BF16 merge rounding remains).
/// <para>
/// <b>Tolerances are provisional</b> (the suite was written on a host that does not run Vulkan tests): every test prints its measured error, effect and ratio so the gates can be set from data.
/// A cross-backend raw-logit comparison on a random model cannot tell right from wrong, so the only CPU comparison is <see cref="CpuCrossCheck_AdapterEffectMatches"/>, on a fixture whose router gaps
/// are asserted on the CPU (<see cref="OlalaLoraVulkanFixtureCpuTests.CrossCheckFixture_RouterGapsExceedTheMargin_BaseAndAdapted"/>), comparing adapter EFFECTS.
/// </para>
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanOlalaLoraTests
{
    private readonly ITestOutputHelper _out;
    public VulkanOlalaLoraTests(ITestOutputHelper output) => _out = output;

    // Gates set from measurement (Radeon 8060S, Vulkan, f32-activation arm, 2026-12-13; the printed per-site lines are the evidence):
    //  - hook-vs-merged error: max|hook - merged| <= 7.1e-5 absolute on every site/arm, err/effect <= 2.8e-4 (worst: attn_lambda 2.76e-4, ffn_up_exps.even 1.86e-4); all-sites and per-site-rank runs ~1e-6.
    //    ErrFrac = 5e-3 leaves ~18x headroom over the worst site and is 20x tighter than the provisional 0.1.
    //  - effect max|hook - base|: weakest sites attn_shift_k 6.3e-3, attn_shift_v 1.05e-2, attn_lambda 1.7e-2, others >= 6e-2. The provisional 1e-2 failed attn_shift_k, whose effect is real (the
    //    SkipSite mutant on it deviates by exactly that, and the hook equals the merged model bit-for-bit). MinEffect = 2e-3 is 3x below the weakest site and 28x above the worst absolute error.
    //  - mutants: smallest mutant/hook-error ratio measured 3.6e3 (SkipSite attn_lambda); the rest 4e4..1e6 or hook error exactly 0. MutantOverErr = 100 keeps >35x headroom and still rejects anything
    //    that is not far outside the hook's own error; the absolute floor (1e-4) is unchanged.
    private const float ErrFrac = 5e-3f, MinEffect = 2e-3f, MutantOverErr = 100f;

    private static void SkipUnlessGpu()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
    }

    private static string SpvDir()
    {
        string dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "spv"));
        if (!Directory.Exists(dir) || Directory.GetFiles(dir, "*.spv").Length == 0)
            dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"));
        return dir;
    }

    private sealed record Run(float[] Logits, List<uint[]> Sel, long Dispatches, long Dense, long Router, long Expert);

    private static float[] Rows(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray();

    private static VulkanOlalaTransformerModel Load(VulkanDevice dev, GgufFile f, bool f32Act, bool f32Weights = false)
        => VulkanOlalaTransformerModel.BuildFromGguf(dev, f, Fx.Config(f), SpvDir(), new OlalaVulkanOptions(ActivationF32: f32Act, AllowF32Weights: f32Weights));

    /// <summary>Prefill of <see cref="Fx.Prompt"/> then the decode tokens, from a fresh sequence, under <paramref name="adapter"/>.</summary>
    private static Run Go(VulkanOlalaTransformerModel m, ILoraAdapter? adapter, bool selections = true)
    {
        var sel = new List<uint[]>();
        m.SelectionSink = selections ? (_, s, _, _) => sel.Add(s) : null;
        long d0 = m.Dispatches, dd = m.LoraDenseDispatches, dr = m.LoraRouterDispatches, de = m.LoraExpertDispatches;
        try
        {
            var all = new List<float>();
            IModel im = m;
            using (var t = im.Forward(Fx.Prompt, Enumerable.Range(0, Fx.Prompt.Length).ToArray(), -1, null, adapter)) all.AddRange(Rows(t));
            for (int j = 0; j < Fx.Decode.Length; j++)
                using (var t = im.Forward([Fx.Decode[j]], [Fx.Prompt.Length + j], -1, null, adapter)) all.AddRange(Rows(t));
            return new Run(all.ToArray(), sel, m.Dispatches - d0, m.LoraDenseDispatches - dd, m.LoraRouterDispatches - dr, m.LoraExpertDispatches - de);
        }
        finally { m.SelectionSink = null; }
    }

    private static Run GoFile(VulkanDevice dev, string path, bool f32Act, ILoraAdapter? adapter = null, Action<VulkanOlalaTransformerModel>? configure = null, bool f32Weights = false)
    {
        using var f = GgufFile.Open(path);
        using var m = Load(dev, f, f32Act, f32Weights);
        // The gate arm is the F32-activation reference arm with an F32 tmp (the CUDA control arm's shape): a BF16 tmp is a 2^-9 relative perturbation of every delta, which this
        // model amplifies to logit scale. The shipped BF16 activations / BF16 tmp / BF16 factors are measured (printed), not gated. A configure action may override.
        if (f32Act) m.LoraTmpF32Override = true;
        configure?.Invoke(m);
        return Go(m, adapter);
    }

    /// <summary>The oracle: the adapter merged into F32 copies of the adapted tensors (read in place by the test-only F32-weight shaders), every other tensor unchanged.</summary>
    private static Run Merged(VulkanDevice dev, GgufFile src, ILoraAdapter adapter, bool f32Act)
    {
        string p = Fx.WriteMerged(src, adapter, asF32: true);
        try { return GoFile(dev, p, f32Act, f32Weights: true); }
        finally { Fx.TryDelete(p); }
    }

    /// <summary>(layer, token) selections that differ (as sets) between two runs.</summary>
    private static int SelectionDiffs(List<uint[]> a, List<uint[]> b, int topk)
    {
        Assert.Equal(a.Count, b.Count);
        int diffs = 0;
        for (int c = 0; c < a.Count; c++)
        {
            Assert.Equal(a[c].Length, b[c].Length);
            for (int t = 0; t < a[c].Length; t += topk)
                if (!a[c].AsSpan(t, topk).ToArray().Order().SequenceEqual(b[c].AsSpan(t, topk).ToArray().Order())) diffs++;
        }
        return diffs;
    }

    private static string Arm(bool f32Act) => f32Act ? "f32act" : "bf16";

    /// <summary>Hook vs merged with selections first; returns the hook error for mutant calibration.</summary>
    private float AssertHookMatchesMerged(string label, Run hook, Run merged, Run @base, int topk, bool? gate = null)
    {
        int selDiff = SelectionDiffs(hook.Sel, merged.Sel, topk);
        int moved = SelectionDiffs(hook.Sel, @base.Sel, topk);
        float err = Fx.MaxAbs(hook.Logits, merged.Logits), effect = Fx.MaxAbs(hook.Logits, @base.Logits);
        _out.WriteLine($"{label}: selections hook vs merged differ at {selDiff}, hook vs base {moved}; max|hook - merged| {err:E3} (KL {Fx.WorstKl(merged.Logits, hook.Logits, Fx.Vocab):E2}), "
                       + $"effect max|hook - base| {effect:E3}, err/effect {err / Math.Max(effect, 1e-30f):E2}; dispatches {hook.Dispatches} (base {@base.Dispatches}): dense {hook.Dense}, router {hook.Router}, expert {hook.Expert}");
        Assert.All(hook.Logits, v => Assert.True(float.IsFinite(v)));
        Assert.True(effect > MinEffect, $"{label}: the adapter does not move the logits ({effect:E3}); the site is not observable or the delta was dropped");
        if (gate ?? !label.Contains("[bf16]", StringComparison.Ordinal))
        {
            Assert.Equal(0, selDiff);
            Assert.True(err <= ErrFrac * effect, $"{label}: hook vs merged {err:E3} > {ErrFrac} x effect {effect:E3}");
        }
        else
        {
            // The shipped BF16-activation arm rounds every adapted site output once more than the merged model does, and this synthetic model amplifies a BF16-sized perturbation to about
            // the size of the adapter effect (CPU: a BF16 weight merge moves the logits 1.06 vs an effect of 1.5). That arm is a MEASUREMENT here (printed); the gate is the f32act arm.
            // Loose sanity bound only: the hook must not be further from the merge than the adapter is from the base.
            Assert.True(err <= effect, $"{label}: hook vs merged {err:E3} exceeds the whole adapter effect {effect:E3}");
        }
        return err;
    }

    public static IEnumerable<object[]> GroupsAndArms() => Fx.Groups.SelectMany(g => new[] { new object[] { g, false }, new object[] { g, true } });

    [SkippableTheory]
    [MemberData(nameof(GroupsAndArms))]
    public void PerSite_HookMatchesMerged(string group, bool f32Act)
    {
        SkipUnlessGpu();
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var ad = Fx.Build(cfg, Fx.Group(group));
        Assert.True(ad.EnumerateWeights()!.Any(), group);
        using var dev = VulkanDevice.Create();
        var b = GoFile(dev, Fx.BasePath(), f32Act);
        var h = GoFile(dev, Fx.BasePath(), f32Act, ad);
        var m = Merged(dev, f, ad, f32Act);
        AssertHookMatchesMerged($"{group} [{Arm(f32Act)}]", h, m, b, cfg.Olala!.ExpertUsedCount);
        Assert.True(h.Dense + h.Router + h.Expert > 0, "no delta dispatch was recorded");
    }

    [SkippableTheory]
    [InlineData(false, 4, 8f)]
    [InlineData(true, 4, 8f)]
    [InlineData(false, 37, 74f)]   // any rank: 37 > the 32 of the old shader caps, odd (the BF16 tmp packs ranks in pairs), five stage-1 rank tiles; scale 2
    [InlineData(true, 37, 74f)]
    public void AllSites_HookMatchesMerged(bool f32Act, int rank, float alpha)
    {
        SkipUnlessGpu();
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var ad = Fx.Build(cfg, Fx.Group("*"), rank: rank, alpha: alpha, mag: rank > 8 ? 0.08f : 0.25f);
        using var dev = VulkanDevice.Create();
        var b = GoFile(dev, Fx.BasePath(), f32Act);
        var h = GoFile(dev, Fx.BasePath(), f32Act, ad);
        var m = Merged(dev, f, ad, f32Act);
        AssertHookMatchesMerged($"all sites rank {rank} [{Arm(f32Act)}]", h, m, b, cfg.Olala!.ExpertUsedCount);
        int layers = cfg.NumLayers, ssm = cfg.Olala.SsmLayerCount, attn = layers - ssm, steps = 1 + Fx.Decode.Length;
        _out.WriteLine($"dispatches per forward: base {b.Dispatches / (double)steps:F1}, all sites {h.Dispatches / (double)steps:F1} ({ssm} M + {attn} V layers); "
                       + $"per layer: base M 13 / V 22 expected, adapter adds {(h.Dispatches - b.Dispatches) / (double)steps / layers:F1} on average");
    }

    /// <summary>
    /// #2207: every site runs at ITS OWN rank and scale (a PEFT <c>rank_pattern</c> / <c>alpha_pattern</c> adapter): ranks 1, 2, 3, 5 and 8 (below, off and at the stage-1 rank tile), scales 0.5 / the
    /// default / 2 / 0.25, routed experts of one group at different ranks (packed at the group maximum, zero-padded). Oracle: the same per-site factors merged into the weights. The effect must be well above
    /// <see cref="MinEffect"/> so the comparison can fail.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void PerSiteRankAndScale_HookMatchesMerged(bool f32Act)
    {
        SkipUnlessGpu();
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var ad = Fx.Build(cfg, Fx.Group("*"), rank: 8, alpha: 8f, perSite: Fx.MixedRankAndScale());
        using var dev = VulkanDevice.Create();
        var b = GoFile(dev, Fx.BasePath(), f32Act);
        var h = GoFile(dev, Fx.BasePath(), f32Act, ad);
        var m = Merged(dev, f, ad, f32Act);
        float err = AssertHookMatchesMerged($"per-site rank/scale [{Arm(f32Act)}]", h, m, b, cfg.Olala!.ExpertUsedCount);
        float effect = Fx.MaxAbs(h.Logits, b.Logits);
        Assert.True(effect > 10 * MinEffect, $"the per-site adapter's effect {effect:E3} is not well above the threshold {MinEffect:E1}");
        Assert.True(h.Dense > 0 && h.Router > 0 && h.Expert > 0, "a delta stage was not recorded");
        _out.WriteLine($"[{Arm(f32Act)}] per-site rank/scale: err {err:E3}, effect {effect:E3}");
    }

    /// <summary>
    /// #2207 (the Olala CUDA regression, d2259004f): a site, or a routed-expert group, at its OWN scale 0 keeps the base kernels, exactly as if it were not in the adapter. The router, shared up and routed up have
    /// fused base kernels that an adapted site replaces by delta-input / pre-activation variants (different rounding), so the adapter-wide scale cannot decide this: the adapter below has a live default scale and
    /// zeroes those sites one by one. Bit-identical to the same adapter without them, and with the same dispatch count.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void SitesAtScaleZero_KeepTheBaseKernels_BitIdenticalToTheSitesOmitted(bool f32Act)
    {
        SkipUnlessGpu();
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        static bool Zeroed(int l, string s) => s is "ffn_gate_inp" or "ffn_up_shexp" or "attn_q" || s.StartsWith("ffn_up_exps.", StringComparison.Ordinal);
        using var withZero = Fx.Build(cfg, Fx.Group("*"), rank: 8, alpha: 8f, perSite: Fx.MixedRankAndScale(Zeroed));
        using var omitted = Fx.Build(cfg, (l, s) => !Zeroed(l, s), rank: 8, alpha: 8f, perSite: Fx.MixedRankAndScale());
        using var dev = VulkanDevice.Create();
        using var model = Load(dev, f, f32Act);
        var b = Go(model, null);
        var z = Go(model, withZero);
        var o = Go(model, omitted);
        float effect = Fx.MaxAbs(z.Logits, b.Logits);
        _out.WriteLine($"[{Arm(f32Act)}] dispatches base {b.Dispatches}, zeroed {z.Dispatches} (router {z.Router}, dense {z.Dense}, expert {z.Expert}), omitted {o.Dispatches} (router {o.Router}, dense {o.Dense}, expert {o.Expert}); effect of the live sites {effect:E3}");
        Assert.True(effect > 10 * MinEffect, $"the live sites must still move the logits well above the threshold (effect {effect:E3})");
        Assert.True(z.Logits.AsSpan().SequenceEqual(o.Logits), "a site at scale 0 is not bit-identical to the site omitted: it left the fused base kernel");
        Assert.Equal(o.Dispatches, z.Dispatches);
        Assert.Equal(0, z.Router);   // the router at scale 0 runs olala_moe_route, not the delta-input variant
        Assert.Equal(o.Expert, z.Expert);
    }

    /// <summary>
    /// A routed-expert group larger than the device's <c>maxStorageBufferRange</c> splits into several packed buffers, each with its own slot table (#2143): the forward must dispatch every chunk, and the ReLU^2 of the
    /// routed up must run once, after every chunk's delta. The range is forced down so the 8 experts of a group take 4 buffers. F32 activations: the split must agree with the unsplit hook to the summation order
    /// of the routing-weighted down sum (the up rows are bit-identical).
    /// </summary>
    [SkippableFact]
    public void SplitExpertGroups_MatchTheUnsplitHook()
    {
        SkipUnlessGpu();
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        const int rank = 4;
        using var ad = Fx.Build(cfg, (l, s) => OlalaLoraSites.TryParseExpertSite(s, out _, out _), rank: rank, alpha: 8f);
        using var dev = VulkanDevice.Create();
        var o = cfg.Olala!;
        long perSlot = (long)rank * Math.Max(o.MoeLatentSize, o.ExpertFfLength) * sizeof(ushort);   // F16 factors
        var b = GoFile(dev, Fx.BasePath(), true);
        var whole = GoFile(dev, Fx.BasePath(), true, ad);
        VulkanLoraAdapter.PackedRangeOverride = (ulong)(2 * perSlot + 4);   // two experts per packed buffer
        try
        {
            using var m = Load(dev, f, true);
            m.LoraTmpF32Override = true;
            var split = Go(m, ad);
            Assert.Equal(cfg.NumLayers * 2 * (o.ExpertCount / 2), m.LoraPackedBuffers);   // 4 buffers per (layer, up / down)
            float err = Fx.MaxAbs(split.Logits, whole.Logits), effect = Fx.MaxAbs(whole.Logits, b.Logits);
            _out.WriteLine($"split into {m.LoraPackedBuffers} buffers: max|split - whole| {err:E3}, effect {effect:E3}, dispatches {split.Dispatches} vs {whole.Dispatches}");
            Assert.True(effect > 10 * MinEffect, $"effect {effect:E3}");
            Assert.True(split.Expert > whole.Expert, "the split run did not dispatch more than one chunk per group");
            Assert.True(err <= 1e-3f * effect, $"split vs whole {err:E3} exceeds 1e-3 of the effect {effect:E3}");
            Assert.Equal(0, SelectionDiffs(split.Sel, whole.Sel, o.ExpertUsedCount));
        }
        finally { VulkanLoraAdapter.PackedRangeOverride = null; }
    }

    [SkippableFact]
    public void TmpF32OptOut_MatchesMerged_AndTheBf16TmpCostIsPrinted()
    {
        SkipUnlessGpu();
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var ad = Fx.Build(cfg, Fx.Group("*"));
        using var dev = VulkanDevice.Create();
        var b = GoFile(dev, Fx.BasePath(), true);
        var h32 = GoFile(dev, Fx.BasePath(), true, ad, m => m.LoraTmpF32Override = true);
        var h16 = GoFile(dev, Fx.BasePath(), true, ad, m => m.LoraTmpF32Override = false);
        var m = Merged(dev, f, ad, true);
        float e32 = AssertHookMatchesMerged("all sites, F32 tmp [f32act]", h32, m, b, cfg.Olala!.ExpertUsedCount);
        float e16 = AssertHookMatchesMerged("all sites, BF16 tmp [f32act] (measured)", h16, m, b, cfg.Olala.ExpertUsedCount, gate: false);
        _out.WriteLine($"tmp F32 vs BF16: max|dlogit| {Fx.MaxAbs(h32.Logits, h16.Logits):E3} (errors vs merged {e32:E3} / {e16:E3})");
        Assert.False(Fx.MaxAbs(h32.Logits, h16.Logits) == 0f, "the tmp override did not change the arithmetic (the switch is inert)");
    }

    [SkippableFact]
    public void FactorFormats_Bf16AndF32_MatchMerged()
    {
        SkipUnlessGpu();
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var ad = Fx.Build(cfg, Fx.Group("*"));
        using var dev = VulkanDevice.Create();
        var b = GoFile(dev, Fx.BasePath(), true);
        var m = Merged(dev, f, ad, true);
        foreach (var fmt in new[] { VulkanLoraAdapter.FactorFormat.BF16, VulkanLoraAdapter.FactorFormat.F32 })
        {
            var h = GoFile(dev, Fx.BasePath(), true, ad, mm => { mm.FactorFormatOverride = fmt; mm.LoraTmpF32Override = true; });
            // BF16 factors are not F16-exact factors' exact image: the error includes the factor rounding (printed, gated loosely).
            AssertHookMatchesMerged($"all sites, {fmt} factors [f32act]{(fmt == VulkanLoraAdapter.FactorFormat.BF16 ? " (measured)" : "")}", h, m, b, cfg.Olala!.ExpertUsedCount,
                                    gate: fmt != VulkanLoraAdapter.FactorFormat.BF16);
        }
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void NullAndZeroScaleAdapters_AreBitIdenticalToTheBaseForward(bool f32Act)
    {
        SkipUnlessGpu();
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var zero = Fx.Build(cfg, Fx.Group("*"), alpha: 0f);
        using var dev = VulkanDevice.Create();
        using var model = Load(dev, f, f32Act);
        var b = Go(model, null);
        var z = Go(model, zero);
        var b2 = Go(model, null);
        _out.WriteLine($"[{Arm(f32Act)}] dispatches base {b.Dispatches}, alpha-0 adapter {z.Dispatches}, delta dispatches {z.Dense + z.Router + z.Expert}");
        Assert.True(b.Logits.AsSpan().SequenceEqual(z.Logits), "an alpha-0 adapter changed the logits");
        Assert.True(b.Logits.AsSpan().SequenceEqual(b2.Logits), "the base forward is not deterministic after an adapter forward");
        Assert.Equal(b.Dispatches, z.Dispatches);
        string p = Fx.WriteMerged(f, zero);
        try
        {
            var mz = GoFile(dev, p, f32Act);
            Assert.True(b.Logits.AsSpan().SequenceEqual(mz.Logits), "the alpha-0 merged GGUF is not bit-identical on Vulkan: the oracle machinery moves the forward by itself");
        }
        finally { Fx.TryDelete(p); }
        // The oracle's own floor: an alpha-0 merge stored as F32 holds the same weights but runs the F32-weight kernels (another summation order).
        string p32 = Fx.WriteMerged(f, zero, asF32: true);
        try
        {
            var m32 = GoFile(dev, p32, f32Act, f32Weights: true);
            _out.WriteLine($"[{Arm(f32Act)}] oracle kernel floor (alpha-0 F32 merge vs base): max|dlogit| {Fx.MaxAbs(b.Logits, m32.Logits):E3}, KL {Fx.WorstKl(b.Logits, m32.Logits, Fx.Vocab):E2}");
            Assert.Equal(0, SelectionDiffs(b.Sel, m32.Sel, cfg.Olala!.ExpertUsedCount));
        }
        finally { Fx.TryDelete(p32); }
    }

    [SkippableFact]
    public void AdapterSwitch_BaseAfterAdapter_AndStateBinding()
    {
        SkipUnlessGpu();
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var a = Fx.Build(cfg, Fx.Group("*"), seed: 11, name: "A");
        using var bAd = Fx.Build(cfg, Fx.Group("*"), seed: 29, name: "B");
        using var dev = VulkanDevice.Create();
        Run fa, fb, f0;
        using (var fresh = Load(dev, f, false)) fa = Go(fresh, a);
        using (var fresh = Load(dev, f, false)) fb = Go(fresh, bAd);
        using (var fresh = Load(dev, f, false)) f0 = Go(fresh, null);
        using var m = Load(dev, f, false);
        var r1 = Go(m, a); var r2 = Go(m, bAd); var r3 = Go(m, null); var r4 = Go(m, a);
        _out.WriteLine($"A vs B max|dlogit| {Fx.MaxAbs(fa.Logits, fb.Logits):E3}; staged factor bytes {m.LoraDeviceBytes}");
        Assert.True(Fx.MaxAbs(fa.Logits, fb.Logits) > MinEffect, "the two adapters are indistinguishable");
        Assert.True(fa.Logits.AsSpan().SequenceEqual(r1.Logits), "adapter A on a used model differs from a fresh model");
        Assert.True(fb.Logits.AsSpan().SequenceEqual(r2.Logits), "adapter B after A differs from a fresh model under B");
        Assert.True(f0.Logits.AsSpan().SequenceEqual(r3.Logits), "the base forward after an adapter differs from a fresh base model");
        Assert.True(fa.Logits.AsSpan().SequenceEqual(r4.Logits), "adapter A after B and the base differs from a fresh model under A");

        // State binding: a sequence advanced under A cannot be continued by B or by the base model; the refused call changes nothing, A continues.
        IModel im = m;
        using (var t = im.Forward(Fx.Prompt, Enumerable.Range(0, Fx.Prompt.Length).ToArray(), -1, null, a)) { }
        int next = Fx.Prompt.Length;
        Assert.Throws<InvalidOperationException>(() => im.Forward([Fx.Decode[0]], [next], -1, null, bAd).Dispose());
        Assert.Throws<InvalidOperationException>(() => im.Forward([Fx.Decode[0]], [next], -1, null, (ILoraAdapter?)null).Dispose());
        Assert.Throws<InvalidOperationException>(() => im.Forward([Fx.Decode[0]], [next], -1).Dispose());
        float[] cont;
        using (var t = im.Forward([Fx.Decode[0]], [next], -1, null, a)) cont = Rows(t);
        Assert.True(cont.AsSpan().SequenceEqual(fa.Logits.AsSpan(Fx.Prompt.Length * Fx.Vocab, Fx.Vocab)), "continuing under A after two refused calls differs from the uninterrupted run");
        // position 0 starts a new sequence under any adapter
        using (var t = im.Forward(Fx.Prompt, Enumerable.Range(0, Fx.Prompt.Length).ToArray(), -1, null, bAd)) { }
    }

    [SkippableFact]
    public void AnAdapterWithANonSite_IsRefusedWhole_BeforeAnyStateChange()
    {
        SkipUnlessGpu();
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var dev = VulkanDevice.Create();
        using var m = Load(dev, f, false);
        using var ad = Fx.Build(cfg, Fx.Group(OlalaLoraSites.SsmIn));
        nint x = LoraAdapter.AllocAligned(64), y = LoraAdapter.AllocAligned(64);
        ad.AddLayerWeights(0, "ssm_mimo_x", new LoraLayerWeights(x, y, 4, 4));
        var ex = Assert.Throws<LoraNotSupportedException>(() => ((IModel)m).Forward(Fx.Prompt, Enumerable.Range(0, Fx.Prompt.Length).ToArray(), -1, null, ad).Dispose());
        Assert.Contains("ssm_mimo_x", ex.Message);
        Assert.Equal(0, m.Length);
        Assert.Equal(0, m.LoraDeviceBytes);
    }

    public static IEnumerable<object[]> Mutants()
    {
        // the skip pattern must name the site the host checks: an expert group is skipped by its prefix (the host matches the pattern against ffn_{up,down}_exps.0)
        foreach (string g in Fx.Groups)
            yield return new object[] { "SkipSite", g, g switch { "ffn_up_exps.even" => "ffn_up_exps.*", "ffn_down_exps.even" => "ffn_down_exps.*", _ => g } };
        yield return new object[] { "WrongLayer", "*", "" };
        yield return new object[] { "RouterDeltaAfterTopK", "ffn_gate_inp", "" };
        yield return new object[] { "UpDeltaAfterActivation", "ffn_up_shexp", "" };
        yield return new object[] { "UpDeltaAfterActivation", "ffn_up_exps.*", "" };
        yield return new object[] { "DownDeltaUnweighted", "ffn_down_exps.*", "" };
        yield return new object[] { "WrongExpert", "ffn_up_exps.*", "" };
        yield return new object[] { "WrongExpert", "ffn_down_exps.*", "" };
    }

    /// <summary>
    /// Every deliberately wrong implementation must be caught by the oracle: its selections differ from the merged model's, or its logits deviate by more than <see cref="MutantOverErr"/> times the
    /// correct hook's own error on the same adapter (measured in the same test). Prints the deviation. F32-activation arm (the tighter instrument).
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutants_AreCaught(string mutant, string group, string skipPattern)
    {
        SkipUnlessGpu();
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var ad = Fx.Build(cfg, Fx.Group(group));
        using var dev = VulkanDevice.Create();
        var merged = Merged(dev, f, ad, true);
        var hook = GoFile(dev, Fx.BasePath(), true, ad);
        var kind = Enum.Parse<VulkanOlalaLoraMutant>(mutant);
        var bad = GoFile(dev, Fx.BasePath(), true, ad, m => { m.LoraMutant = kind; m.LoraMutantSite = skipPattern.Length > 0 ? skipPattern : null; });
        int topk = cfg.Olala!.ExpertUsedCount;
        float hookErr = Fx.MaxAbs(hook.Logits, merged.Logits), dev2 = Fx.MaxAbs(bad.Logits, merged.Logits);
        int selDiff = SelectionDiffs(bad.Sel, merged.Sel, topk), hookSel = SelectionDiffs(hook.Sel, merged.Sel, topk);
        _out.WriteLine($"mutant {mutant} on {group}: max|mutant - merged| {dev2:E3} (KL {Fx.WorstKl(merged.Logits, bad.Logits, Fx.Vocab):E2}), selection diffs {selDiff}; "
                       + $"correct hook {hookErr:E3}, selection diffs {hookSel}; ratio {dev2 / Math.Max(hookErr, 1e-30f):E2}");
        Assert.Equal(0, hookSel);
        Assert.True(selDiff > 0 || dev2 > MutantOverErr * hookErr && dev2 > 1e-4f, $"mutant {mutant} on {group} survived: deviation {dev2:E3} vs the hook's {hookErr:E3}, no selection change");
    }

    /// <summary>
    /// The only cross-backend comparison: adapter EFFECTS (hook minus base) on the CPU and on Vulkan, on a fixture whose router gaps the CPU test asserts exceed the margin (so BF16 rounding
    /// cannot flip a selection). Selections of the Vulkan hook are first asserted equal to the Vulkan merged model's. F32-activation arm.
    /// </summary>
    [SkippableFact]
    public void CpuCrossCheck_AdapterEffectMatches()
    {
        SkipUnlessGpu();
        using var f = GgufFile.Open(Fx.BasePath());
        var cfg = Fx.Config(f);
        using var ad = OlalaLoraVulkanFixtureCpuTests.CrossCheckAdapter(cfg);
        using var cpu = Assert.IsType<OlalaTransformerModel>(ModelLoader.CreateCpuModelFromGguf(f, cfg));
        var g0 = OlalaLoraVulkanFixtureCpuTests.RouterGaps(f, cfg, cpu, null);
        var g1 = OlalaLoraVulkanFixtureCpuTests.RouterGaps(f, cfg, cpu, ad);
        Assert.True(Math.Min(g0.Min(), g1.Min()) > OlalaLoraVulkanFixtureCpuTests.GapMargin, $"router gaps {g0.Min():E3} / {g1.Min():E3} below the margin: the cross-check is not meaningful on this fixture");
        float[] cb = OlalaLoraVulkanFixtureCpuTests.RunCpu(cpu, null), ch = OlalaLoraVulkanFixtureCpuTests.RunCpu(cpu, ad);
        using var dev = VulkanDevice.Create();
        var vb = GoFile(dev, Fx.BasePath(), true);
        var vh = GoFile(dev, Fx.BasePath(), true, ad);
        var vm = Merged(dev, f, ad, true);
        Assert.Equal(0, SelectionDiffs(vh.Sel, vm.Sel, cfg.Olala!.ExpertUsedCount));
        float worst = 0, scale = 0;
        for (int i = 0; i < cb.Length; i++)
        {
            float ce = ch[i] - cb[i], ve = vh.Logits[i] - vb.Logits[i];
            worst = MathF.Max(worst, MathF.Abs(ce - ve)); scale = MathF.Max(scale, MathF.Abs(ce));
        }
        _out.WriteLine($"adapter effect CPU max {scale:E3}; max|effect_cpu - effect_vk| {worst:E3} ({worst / scale:E2} of the effect); router gap min base {g0.Min():E3} adapted {g1.Min():E3}");
        Assert.True(scale > MinEffect, "the cross-check adapter does not move the CPU logits");
        Assert.True(worst <= 0.2f * scale, $"CPU and Vulkan adapter effects differ by {worst:E3} ({worst / scale:E2} of the effect)");
    }
}
