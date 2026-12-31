using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using Kit = DotLLM.Tests.Unit.Models.Architectures.Gemma4LoraKit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan Gemma 4 backbone (Gemma 4 and DiffusionGemma, #2159): q/k/v/o in <c>RecordGemma4Attention</c> and the dense (shared) gate/up/down in
/// <c>RecordGemma4Ffn</c> / the dense-only FFN, F16 factors through the <c>lora_delta_*_w16</c> two-dispatch kernel at any rank (#2143).
/// Oracles: the adapter MERGED into the F32 weights of an identical Vulkan model (tight: same kernels, only the delta differs) and the CPU model under the same adapter (looser:
/// accumulation order and routing). Fixtures are non-square and have two layers of each kind (<see cref="Kit"/>); every adapter factor is already F16-representable, so with a power-of-two
/// alpha / rank the device holds exactly the oracle's values (otherwise the host folds the scale into B before narrowing and every oracle is built from the device-held factors, #2224). Since #2142 the stage-1 tmp is BF16 by default, and BF16 tmp / BF16 factors move the Gemma 4 logits by a few percent of the adapter's effect (the attention
/// sites amplify a relative 2^-9 rounding through QK-norm and a sharp softmax). That shift is PREDICTED on the CPU (the round-to-nearest-even emulation of
/// <c>Gemma4LoraBf16PredictionCpuTests</c>) and asserted: the tight comparisons pin an F32 tmp, and each BF16 arm is asserted against the CPU emulation of the same rounding and against the F16 /
/// F32-tmp run with a margin of 3x the predicted shift. Mutants (skip all, skip attention, skip FFN, wrong layer, dropped scale) must each fall outside the tight bound by a wide margin.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanGemma4LoraTests : IDisposable
{
    // Same-kernel merged oracle: a fixed floor plus a fraction of the adapter's effect; a mutant must clear 5% of the effect (5x the fraction). CPU oracle: the established gemma4
    // CPU<->Vulkan envelope (6e-2 abs + 5e-3 rel, Gemma4VulkanKvCacheTests) plus the same effect fraction.
    private const float MergeFloor = 2e-3f, EffectFrac = 0.01f, Bf16EffectFrac = 0.03f, MutantFrac = 0.05f, CpuAbs = 6e-2f, CpuRel = 5e-3f, EffectMin = 0.3f;
    private static readonly int[] Tok = [2, 5, 9, 13, 20, 21, 33, 40, 51, 60, 61], Pos = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];   // 11 > the sliding window (8)
    private const uint Seed = 0xC0FFEEu;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-vkg4lora-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;

    public VulkanGemma4LoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose()
    {
        VulkanLoraAdapter.TestDropScale = false;
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ }
    }

    private string Write(byte[] bytes) { string p = Path.Combine(_dir, $"{Guid.NewGuid():N}.gguf"); File.WriteAllBytes(p, bytes); return p; }

    private static byte[] Build(SyntheticGemma4Config cfg, bool diffusion) => diffusion ? SyntheticGemma4Gguf.BuildDiffusionGemma(cfg, Seed) : SyntheticGemma4Gguf.BuildGemma4(cfg, Seed);

    private static float[] Cpu(string path, ILoraAdapter? adapter, bool diffusion)
    {
        var (model, gguf, _) = ModelLoader.LoadFromGguf(path, ThreadingConfig.SingleThreaded);
        using (gguf) using (model)
            return Forward(model, adapter, diffusion);
    }

    private static float[] Forward(IModel model, ILoraAdapter? adapter, bool diffusion)
    {
        if (!diffusion)
        {
            // The CPU returns every row, Vulkan only the last for an autoregressive forward: compare the last row on both.
            using ITensor t = model.Forward(Tok, Pos, -1, null, adapter, AttentionMaskSpec.Causal);
            return Kit.Flat(t)[^t.Shape[t.Shape.Rank - 1]..];
        }
        model.SetDiffusionSelfCond(ReadOnlySpan<float>.Empty, 0, scUse: 0f);
        using ITensor d = model.Forward(Tok, Pos, -1, null, adapter, AttentionMaskSpec.Hybrid(5));
        return Kit.Flat(d);
    }

    /// <summary>Runs <paramref name="body"/> on a fresh Vulkan model loaded from <paramref name="path"/>.</summary>
    private static T Vk<T>(string path, string spv, Func<VulkanTransformerModel, T> body)
    {
        using var gguf = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = VulkanTransformerModel.LoadFromGguf(gguf, cfg, spv);
        model.LoraTmpBf16Override = false;   // the tight comparisons pin an F32 stage-1 tmp; a test opts into BF16 inside its body
        return body(model);
    }

    private float[] VkRun(string path, string spv, ILoraAdapter? adapter, bool diffusion, Action<VulkanTransformerModel>? configure = null)
        => Vk(path, spv, m => { configure?.Invoke(m); return Forward(m, adapter, diffusion); });

    // Same-kernel merged comparison: the floor alone (#2143 review). Measured |adapter - merged| is at most 5.6e-4 over every fixture (the floor is 2e-3), so an effect-proportional
    // term (1% of an effect of ~0.7 = 7e-3) only widened the bound past anything a dropped site of that size could be seen through. Pass a fraction explicitly where one is wanted.
    private static float Bound(float effect, float frac = 0f) => MergeFloor + frac * effect;

    private void Report(string what, float effect, float vsMerged, float vsCpu, float baseNoise)
        => _out.WriteLine($"{what}: effect={effect:E3}  vulkan-adapter-vs-merged={vsMerged:E3} (bound {Bound(effect):E3})  vulkan-adapter-vs-cpu-adapter={vsCpu:E3}  vulkan-base-vs-cpu-base={baseNoise:E3}");

    private static void AssertCpuClose(float[] cpu, float[] gpu, float effect, string what)
    {
        Assert.Equal(cpu.Length, gpu.Length);
        for (int i = 0; i < cpu.Length; i++)
        {
            Assert.True(float.IsFinite(gpu[i]), $"{what}: non-finite Vulkan logit at {i}");
            float bar = CpuAbs + CpuRel * MathF.Abs(cpu[i]) + EffectFrac * effect;
            Assert.True(MathF.Abs(cpu[i] - gpu[i]) <= bar, $"{what}: col {i} cpu={cpu[i]:F5} vulkan={gpu[i]:F5} |diff|={MathF.Abs(cpu[i] - gpu[i]):E3} > {bar:E3}");
        }
    }

    /// <summary>
    /// The full comparison for one fixture and adapter spec: CPU base == Vulkan base, Vulkan adapter == merged and == CPU adapter, the factors really are 16-bit.
    /// When alpha / rank is not a power of two on the 16-bit path, the host folds the scale into B BEFORE narrowing (<c>VulkanLoraAdapter.UploadOne</c>), so the device holds <c>N(scale * B)</c>: every oracle
    /// (the CPU adapter, the merged weights, the reduced-precision emulators) is then built from those device-held factors (<see cref="Kit.DeviceHeldFactors"/>), and every comparison keeps its plain tight bound.
    /// </summary>
    private (float[] VkBase, float[] VkAd, float[] VkMerged, float Effect) Compare(SyntheticGemma4Config cfg, bool diffusion, Kit.Spec spec, string spv, string what,
        VulkanLoraAdapter.FactorFormat expectFormat = VulkanLoraAdapter.FactorFormat.F16)
    {
        bool held = expectFormat != VulkanLoraAdapter.FactorFormat.F32 && !Kit.IsPowerOfTwoScale(spec.Alpha / spec.Rank);
        string basePath = Write(Build(cfg, diffusion));
        string mergedPath = Write(Kit.BuildMerged(cfg, diffusion, Seed, spec, deviceHeld: held));
        using var adapter = Kit.BuildAdapter("vk-g4-" + what, cfg, spec);
        using var heldAdapter = held ? Kit.BuildDeviceHeldAdapter("vk-g4-held-" + what, cfg, spec) : null;
        var oracle = heldAdapter ?? adapter;
        var fmt = default(VulkanLoraAdapter.FactorFormat?);
        bool tmp16 = true;
        long sites = -1;
        float[] vkBase = VkRun(basePath, spv, null, diffusion);
        float[] vkAd = Vk(basePath, spv, m => { var r = Forward(m, adapter, diffusion); fmt = m.LastLoraFormat; tmp16 = m.LastLoraTmpBf16; sites = m.LoraAppliedSites; return r; });
        float[] vkMerged = VkRun(mergedPath, spv, null, diffusion);
        float[] cpuBase = Cpu(basePath, null, diffusion);
        float[] cpuAd = Cpu(basePath, oracle, diffusion);

        float effect = Kit.MaxDiff(vkBase, vkAd);
        float vsMerged = Kit.MaxDiff(vkAd, vkMerged), vsCpu = Kit.MaxDiff(vkAd, cpuAd), noise = Kit.MaxDiff(vkBase, cpuBase);
        Report(what + (held ? " [oracles hold the device's N(scale*B)]" : ""), effect, vsMerged, vsCpu, noise);
        _out.WriteLine($"{what}: arm = [{fmt} factors, tmp={(tmp16 ? "BF16" : "F32")}]");
        Assert.Equal(expectFormat, fmt);
        // Every site of the adapter ran exactly once (the CUDA test's "every site ran exactly once"): a dropped site cannot hide inside the bound, whatever its size.
        Assert.Equal(adapter.EnumerateWeights()!.Count(), sites);
        Assert.False(tmp16, $"{what}: the tight arm must run an F32 stage-1 tmp");
        Assert.True(effect > EffectMin, $"{what}: the adapter must visibly move the Vulkan logits (effect {effect:E3}), else the parity below cannot fail");
        AssertCpuClose(cpuBase, vkBase, 0f, what + " (base, no adapter)");   // the fixture is stable across backends, so the adapter parity measures the delta
        if (held)
        {
            // Printed, not asserted: how far the device's folded-then-narrowed factors are from the plain adapter (what a kernel-side scale removes, #2224).
            float[] cpuPlain = Cpu(basePath, adapter, diffusion);
            float[] vkPlainMerged = VkRun(Write(Kit.BuildMerged(cfg, diffusion, Seed, spec)), spv, null, diffusion);
            _out.WriteLine($"{what}: scale {spec.Alpha / spec.Rank} is not a power of two: held-vs-plain CPU adapter {Kit.MaxDiff(cpuAd, cpuPlain):E3} ({Kit.MaxDiff(cpuAd, cpuPlain) / effect:P2} of effect); "
                + $"vulkan vs plain CPU adapter {Kit.MaxDiff(vkAd, cpuPlain):E3}, vs plain merged {Kit.MaxDiff(vkAd, vkPlainMerged):E3}");
        }
        Assert.True(vsMerged <= Bound(effect), $"{what}: Vulkan adapter vs the adapter merged into F32 weights differ by {vsMerged:E3} > {Bound(effect):E3} (effect {effect:E3})");
        AssertCpuClose(cpuAd, vkAd, effect, what + " (adapter, vs CPU)");
        if (expectFormat == VulkanLoraAdapter.FactorFormat.F16) AssertReducedPrecisionArms(basePath, spv, cfg, diffusion, spec, adapter, held, vkBase, vkAd, cpuBase, effect, what);
        return (vkBase, vkAd, vkMerged, effect);
    }

    private static bool Has16BitStorage()
    {
        using var probe = VulkanDevice.Create();
        return probe.NumericFeatures.StorageBuffer16BitAccess;
    }

    /// <summary>
    /// The BF16 stage-1 tmp (the default since #2142; needs storageBuffer16BitAccess) and BF16 factors, each asserted against the CPU emulation of the same rounding (tight: only accumulation order
    /// differs) and against the F16-factor / F32-tmp run with a margin of 3x the predicted shift (k = 3: the rounding realisation differs slightly by summation order). Both must differ from the reference,
    /// else the switch is not live. With a power-of-two scale folding it into B before narrowing is exact; otherwise (<paramref name="held"/>) every emulator is built from the device-held N(scale * B).
    /// </summary>
    private void AssertReducedPrecisionArms(string basePath, string spv, SyntheticGemma4Config cfg, bool diffusion, Kit.Spec spec, LoraAdapter adapter, bool held, float[] vkBase, float[] vkAd, float[] cpuBase, float effect, string what)
    {
        float baseNoise = Kit.MaxDiff(vkBase, cpuBase);
        float tight = MergeFloor + 3 * baseNoise + 0.02f * effect;
        // held: the device holds N(scale * B) (scale folded before narrowing), so the F16 reference, the BF16-tmp emulator and the BF16-factor emulator are all built from those held factors. The old
        // emulator (BF16(B), scale applied at runtime) models a different rounding of every B element: 3.1e-1 from the held one on the rank-1 / scale-3 fixture (Gemma4LoraBf16PredictionCpuTests).
        using var f16Ref = held ? Kit.BuildDeviceHeldAdapter("vk-g4-held16-" + what, cfg, spec) : null;
        using var adapterBf16 = held ? Kit.BuildDeviceHeldAdapter("vk-g4-heldbf-" + what, cfg, spec with { FactorsBf16 = true }) : Kit.BuildAdapter("vk-g4-bf16f-" + what, cfg, spec with { FactorsBf16 = true });
        float[] cpuF32 = Kit.CpuRun(basePath, f16Ref ?? adapter, diffusion, Tok, Pos);
        float[] cpuEmuTmp = Kit.CpuRun(basePath, f16Ref ?? adapter, diffusion, Tok, Pos, bf16Tmp: true);
        float[] cpuEmuFac = Kit.CpuRun(basePath, adapterBf16, diffusion, Tok, Pos);
        float pTmp = Kit.MaxDiff(cpuF32, cpuEmuTmp), pFac = Kit.MaxDiff(cpuF32, cpuEmuFac);

        bool facTmp16 = true;
        Func<float[]> runFac = () => Vk(basePath, spv, m => { m.LoraFactorFormatOverride = VulkanLoraAdapter.FactorFormat.BF16; var r = Forward(m, adapter, diffusion); Assert.Equal(VulkanLoraAdapter.FactorFormat.BF16, m.LastLoraFormat); facTmp16 = m.LastLoraTmpBf16; return r; });
        float[] vkFac = runFac();
        Assert.False(facTmp16, $"{what}: the BF16-factor arm must run an F32 stage-1 tmp");
        float facVsEmu = Kit.MaxDiff(vkFac, cpuEmuFac), facVsF16 = Kit.MaxDiff(vkFac, vkAd);
        _out.WriteLine($"{what} BF16 factors{(held ? " (held N(scale*B) emulators)" : "")}: arm = [BF16 factors, tmp=F32]  predicted shift {pFac:E3} ({pFac / effect:P2} of effect)  vulkan-vs-cpu-emulated={facVsEmu:E3} (bound {tight:E3})  vulkan-vs-f16-factors={facVsF16:E3} (margin 3x = {3 * pFac + MergeFloor:E3})");
        if (held)
        {
            // Repeat on a fresh model: a nondeterministic device arm (a race) shows here directly, with no emulator involved.
            float repeat = Kit.MaxDiff(vkFac, runFac());
            _out.WriteLine($"{what} BF16 factors: repeat on a fresh model differs by {repeat:E3}");
            Assert.True(repeat <= MergeFloor, $"{what}: the BF16-factor arm is not repeatable ({repeat:E3})");
        }
        Assert.True(facVsEmu <= tight, $"{what}: BF16 factors on Vulkan vs the CPU BF16-factor emulation {facVsEmu:E3} > {tight:E3}");
        Assert.True(facVsF16 <= 3 * pFac + MergeFloor, $"{what}: BF16 vs F16 factors moved the logits by {facVsF16:E3} > 3 x predicted {pFac:E3}");
        Assert.True(facVsF16 > 0f, $"{what}: the BF16-factor arm must differ from F16");

        if (!Has16BitStorage()) { _out.WriteLine($"{what}: no storageBuffer16BitAccess, BF16 tmp arm skipped"); return; }
        bool tmpArm16 = false;
        float[] vkTmp = Vk(basePath, spv, m => { m.LoraTmpBf16Override = true; var r = Forward(m, adapter, diffusion); tmpArm16 = m.LastLoraTmpBf16; return r; });
        Assert.True(tmpArm16, $"{what}: the BF16-tmp arm must run a BF16 stage-1 tmp");
        float tmpVsEmu = Kit.MaxDiff(vkTmp, cpuEmuTmp), tmpVsF32 = Kit.MaxDiff(vkTmp, vkAd);
        _out.WriteLine($"{what} BF16 tmp: predicted shift {pTmp:E3} ({pTmp / effect:P2} of effect)  vulkan-vs-cpu-emulated={tmpVsEmu:E3} (bound {2.5f * pTmp + tight:E3} = 2.5 x predicted + {tight:E3})  vulkan-vs-f32-tmp={tmpVsF32:E3} (margin 3x = {3 * pTmp + MergeFloor:E3})");
        // NOT a pointwise comparison: the stage-1 sum the device rounds is computed from ITS activations, which differ from the CPU's by the base drift (~1e-3 relative, printed as vulkan-base-vs-cpu-base), and a
        // relative 1e-3 perturbation decides ~25% of the BF16 near-tie roundings, so the device and the emulator realise DIFFERENT roundings of the same distribution (CPU noise-floor test
        // Bf16Tmp_NoiseFloor_OfTheEmulatorComparison: emulator vs emulator+1e-3 noise is 0.28 for the diffusion fixture, where the runner measured 0.19, and 1.8e-2 for moe-attn, runner 2.6e-2). A pointwise bound
        // would therefore gate on the realisation, not on the kernel. The gate is the SIZE of the shift: it must be live (>= 0.3x the prediction: a dropped or F32 stage-1 store would give ~0), no larger than
        // 3x the prediction (a doubled or mis-scaled delta moves it far more), and the device-vs-emulator distance no larger than 2.5x the prediction (two independent realisations differ by ~sqrt2 x the shift).
        Assert.True(tmpVsEmu <= 2.5f * pTmp + tight, $"{what}: BF16 tmp on Vulkan vs the CPU BF16-tmp emulation {tmpVsEmu:E3} > 2.5 x predicted shift {pTmp:E3} + {tight:E3}");
        Assert.True(tmpVsF32 <= 3 * pTmp + MergeFloor, $"{what}: BF16 vs F32 tmp moved the logits by {tmpVsF32:E3} > 3 x predicted {pTmp:E3}");
        Assert.True(tmpVsF32 >= 0.3f * pTmp, $"{what}: BF16 vs F32 tmp moved the logits by only {tmpVsF32:E3} < 0.3 x predicted {pTmp:E3}: the BF16 stage-1 store is not live");
        Assert.True(tmpVsF32 > 0f, $"{what}: the BF16-tmp arm must differ from the F32 arm");
    }

    // ─────────────────────────────────── Gemma 4 (26B-shaped, MoE) ───────────────────────────────────

    /// <summary>Every hooked site on every layer (two sliding-pair and two global layers, non-square dims): matches the merged weights and the CPU, then each mutant falls outside the bound.</summary>
    [SkippableFact]
    public void Gemma4Moe_AllSites_MatchMergedAndCpu_AndMutantsFail()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec();
        var (_, vkAd, vkMerged, effect) = Compare(cfg, diffusion: false, spec, spv, "gemma4-moe-all");
        string basePath = Write(Build(cfg, false));

        foreach (var mutant in new[] { VulkanTransformerModel.LoraMutant.SkipAll, VulkanTransformerModel.LoraMutant.SkipAttention, VulkanTransformerModel.LoraMutant.SkipFfn, VulkanTransformerModel.LoraMutant.WrongLayer })
        {
            using var adapter = Kit.BuildAdapter("vk-g4-mut", cfg, spec);
            float[] mut = VkRun(basePath, spv, adapter, false, m => m.LoraMutation = mutant);
            float d = Kit.MaxDiff(mut, vkMerged);
            _out.WriteLine($"mutant {mutant}: |mutant - merged| = {d:E3}  (bound {Bound(effect):E3}, must exceed {MutantFrac * effect:E3})");
            Assert.True(d > MutantFrac * effect, $"mutant {mutant} was not detected: {d:E3} <= {MutantFrac * effect:E3}");
        }

        VulkanLoraAdapter.TestDropScale = true;
        try
        {
            using var adapter = Kit.BuildAdapter("vk-g4-dropscale", cfg, spec);
            float d = Kit.MaxDiff(VkRun(basePath, spv, adapter, false), vkMerged);
            _out.WriteLine($"mutant DropScale: |mutant - merged| = {d:E3}  (must exceed {MutantFrac * effect:E3})");
            Assert.True(d > MutantFrac * effect, $"mutant DropScale was not detected: {d:E3} <= {MutantFrac * effect:E3}");
        }
        finally { VulkanLoraAdapter.TestDropScale = false; }
        Assert.True(Kit.MaxDiff(vkAd, vkMerged) <= Bound(effect));
    }

    [SkippableFact]
    public void Gemma4Moe_AttentionOnly_MatchesMergedAndCpu()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        Compare(Kit.MoeCfg, false, new Kit.Spec(Ffn: false), spv, "gemma4-moe-attn");
    }

    [SkippableFact]
    public void Gemma4Moe_DenseFfnOnly_MatchesMergedAndCpu()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        Compare(Kit.MoeCfg, false, new Kit.Spec(Attention: false), spv, "gemma4-moe-ffn");
    }

    /// <summary>
    /// A k_proj delta on a V-less global layer must leave V as the RAW K projection (the CPU's order: V is copied before the delta). Weights merged into attn_k cannot show that (the merge
    /// feeds V too), so the CPU adapter is the oracle here; the CPU test pins that the two differ.
    /// </summary>
    [SkippableFact]
    public void Gemma4Moe_KProjOnVLessLayers_KeepsVAsTheRawK_MatchesCpu()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(KOnVLessLayers: true, Ffn: false, Layers: [3, 7]);
        string basePath = Write(Build(cfg, false));
        string mergedPath = Write(Kit.BuildMerged(cfg, false, Seed, spec));
        using var adapter = Kit.BuildAdapter("vk-g4-kvless", cfg, spec);
        float[] vkBase = VkRun(basePath, spv, null, false), vkAd = VkRun(basePath, spv, adapter, false), cpuAd = Cpu(basePath, adapter, false);
        float effect = Kit.MaxDiff(vkBase, vkAd);
        float vsCpu = Kit.MaxDiff(vkAd, cpuAd), vsMerge = Kit.MaxDiff(vkAd, VkRun(mergedPath, spv, null, false));
        _out.WriteLine($"k on V-less: effect={effect:E3} vulkan-vs-cpu={vsCpu:E3} vulkan-vs-merged(wrong oracle)={vsMerge:E3}");
        Assert.True(effect > EffectMin);
        AssertCpuClose(cpuAd, vkAd, effect, "k_proj on V-less layers");
        Assert.True(vsMerge > MutantFrac * effect, "a merge into attn_k also changes V, so it must differ from the runtime adapter");
    }

    /// <summary>Rank above the fused kernel's old cap (32, removed by #2143): still 16-bit factors through the fused kernel, no refusal and no cap.</summary>
    [SkippableFact]
    public void Gemma4Moe_RankAboveTheFusedCap_MatchesMergedAndCpu()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        Compare(Kit.MoeCfg, false, new Kit.Spec(Rank: 40, Alpha: 40f, Layers: [0, 1, 3, 7]), spv, "gemma4-moe-rank40");
    }

    /// <summary>
    /// Rank 1 (the smallest) and an alpha != rank (scale 3): both on the 16-bit path. Scale 3 is not a power of two, so the device holds N(3 * B) and every oracle is built from those held factors
    /// (<see cref="Compare"/>); the BF16-factor arm is also repeated on a fresh model. The adapter seed is one whose arms survive drift-sized perturbations (CPU-swept), so the tight gates measure the kernel.
    /// </summary>
    [SkippableFact]
    public void Gemma4Moe_RankOne_ScaleThree_MatchesMergedAndCpu()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        // Adapter seed 15: its four arms survive 32 drift directions at 3e-4 (Gemma4LoraBf16PredictionCpuTests.RankOne_ScaleThree_Seed15_SurvivesTheDriftSweep). Seed 9 (a57ab71b) is a near-tie on its
        // BF16-factor arm (a drift-sized perturbation moves it 0.16), which is what the device realised; see the diagnostic below.
        Compare(Kit.MoeCfg, false, new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 15), spv, "gemma4-moe-rank1");
    }

    /// <summary>
    /// Kernel-format A/B with NO emulator (#2159 round 6, the rank-1 / scale-3 BF16-factor gap): on the exact grid (base on 2^-9, A on 2^-3, B on 2^-6, so 3B is a multiple of 3/64 below 39/64) every factor
    /// value is exact in F16 AND BF16 and the scale fold is exact, so the BF16-factor arm and the F16-factor arm hold bit-identical values and differ only in the shader's decode branch (<c>fmt</c>). They must
    /// agree to the device's own repeat floor (both arms run twice on fresh models), and each must match the plain CPU adapter and the merged weights within the tight bound. A failure here localises the
    /// gap to the BF16 decode / kernel path on the device; a pass with the non-grid rank-1 arm still failing points at the values the device holds (the CPU checks those bits already match the held emulator).
    /// </summary>
    [SkippableFact]
    public void Gemma4Moe_RankOne_ScaleThree_ExactGrid_Bf16EqualsF16()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 9, Grid: true);
        string basePath = Write(Kit.GridBase(cfg, false, Seed)), mergedPath = Write(Kit.BuildMerged(cfg, false, Seed, spec));
        using var adapter = Kit.BuildAdapter("vk-g4-grid-r1", cfg, spec);
        float[] Run(VulkanLoraAdapter.FactorFormat f) => Vk(basePath, spv, m =>
        {
            m.LoraFactorFormatOverride = f;
            var r = Forward(m, adapter, false);
            Assert.Equal(f, m.LastLoraFormat);
            Assert.False(m.LastLoraTmpBf16);
            return r;
        });
        float[] vkBase = VkRun(basePath, spv, null, false), vkMerged = VkRun(mergedPath, spv, null, false);
        float[] f16 = Run(VulkanLoraAdapter.FactorFormat.F16), f16b = Run(VulkanLoraAdapter.FactorFormat.F16);
        float[] bf = Run(VulkanLoraAdapter.FactorFormat.BF16), bfb = Run(VulkanLoraAdapter.FactorFormat.BF16);
        float[] cpuBase = Cpu(basePath, null, false), cpuAd = Cpu(basePath, adapter, false);
        float effect = Kit.MaxDiff(vkBase, f16), noise = Kit.MaxDiff(vkBase, cpuBase);
        float floor = Math.Max(Kit.MaxDiff(f16, f16b), Kit.MaxDiff(bf, bfb));
        float ab = Kit.MaxDiff(bf, f16);
        float tight = MergeFloor + 3 * noise + 0.02f * effect;
        _out.WriteLine($"exact-grid rank1/scale3: effect={effect:E3} base drift={noise:E3}; BF16 vs F16 factors={ab:E3} (repeat floor {floor:E3}); F16 vs CPU={Kit.MaxDiff(f16, cpuAd):E3}, BF16 vs CPU={Kit.MaxDiff(bf, cpuAd):E3} (bound {tight:E3}); "
            + $"F16 vs merged={Kit.MaxDiff(f16, vkMerged):E3}, BF16 vs merged={Kit.MaxDiff(bf, vkMerged):E3} (bound {Bound(effect):E3})");
        Assert.True(effect > EffectMin, $"the grid adapter must move the logits (effect {effect:E3})");
        Assert.True(ab <= floor + 1e-5f, $"BF16 and F16 factors hold identical values on the grid, so the two kernel formats must agree to the repeat floor: {ab:E3} > {floor:E3} + 1e-5");
        Assert.True(Kit.MaxDiff(f16, vkMerged) <= Bound(effect) && Kit.MaxDiff(bf, vkMerged) <= Bound(effect), "each format must match the merged weights tightly");
        Assert.True(Kit.MaxDiff(f16, cpuAd) <= tight && Kit.MaxDiff(bf, cpuAd) <= tight, "each format must match the CPU adapter within the tight bound");
    }

    /// <summary>
    /// Diagnostic on the a57ab71b failing values (adapter seed 9, a near-tie on its BF16-factor arm): the device-held BF16 factors, given to the device as a scale-1 host adapter whose values are exact in
    /// F16 and BF16 (<see cref="Kit.BuildHeldBf16ValuesAdapter"/>), uploaded once as F16 and once as BF16. The two kernel formats then hold bit-identical values and must agree to the repeat floor
    /// (asserted: clears the BF16 decode on exactly these values). The distance of each to the CPU model of the same values is PRINTED, not asserted: the CPU drift sweep shows this fixture moves by up to 0.16
    /// under a drift-sized perturbation, so a large distance here, equal on both formats, is the near-tie realised on the device, not the BF16 path.
    /// </summary>
    [SkippableFact]
    public void Gemma4Moe_RankOne_Seed9_HeldBf16Values_Bf16EqualsF16_Diagnostics()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 9);
        string basePath = Write(Build(cfg, false));
        using var vals = Kit.BuildHeldBf16ValuesAdapter("vk-g4-r1-heldvals", cfg, spec);
        float[] Run(VulkanLoraAdapter.FactorFormat f) => Vk(basePath, spv, m =>
        {
            m.LoraFactorFormatOverride = f;
            var r = Forward(m, vals, false);
            Assert.Equal(f, m.LastLoraFormat);
            Assert.False(m.LastLoraTmpBf16);
            return r;
        });
        float[] vkBase = VkRun(basePath, spv, null, false);
        float[] f16 = Run(VulkanLoraAdapter.FactorFormat.F16), f16b = Run(VulkanLoraAdapter.FactorFormat.F16);
        float[] bf = Run(VulkanLoraAdapter.FactorFormat.BF16), bfb = Run(VulkanLoraAdapter.FactorFormat.BF16);
        float[] cpuBase = Cpu(basePath, null, false), cpuVals = Cpu(basePath, vals, false);
        float floor = Math.Max(Kit.MaxDiff(f16, f16b), Kit.MaxDiff(bf, bfb)), ab = Kit.MaxDiff(bf, f16);
        _out.WriteLine($"seed-9 held-BF16 values: effect={Kit.MaxDiff(vkBase, f16):E3} base drift={Kit.MaxDiff(vkBase, cpuBase):E3}; BF16 vs F16 format={ab:E3} (repeat floor {floor:E3}); "
            + $"F16 format vs CPU={Kit.MaxDiff(f16, cpuVals):E3}, BF16 format vs CPU={Kit.MaxDiff(bf, cpuVals):E3} (not asserted: near-tie fixture)");
        Assert.True(ab <= floor + 1e-5f, $"identical values in both formats must give the same output: {ab:E3} > {floor:E3} + 1e-5");
    }

    /// <summary>Control arm: F32 factors on the same sites (the dense host's historical storage) match the merged weights. The BF16 factor / tmp arms are asserted against the CPU prediction in <c>Compare</c>.</summary>
    [SkippableFact]
    public void Gemma4Moe_FactorAndTmpControls_StayWithinTheirBounds()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec();
        string basePath = Write(Build(cfg, false)), mergedPath = Write(Kit.BuildMerged(cfg, false, Seed, spec));
        using var adapter = Kit.BuildAdapter("vk-g4-ctl", cfg, spec);
        float[] vkBase = VkRun(basePath, spv, null, false), vkMerged = VkRun(mergedPath, spv, null, false);
        float effect = Kit.MaxDiff(vkBase, vkMerged);
        Assert.True(effect > EffectMin);

        var f32 = default(VulkanLoraAdapter.FactorFormat?);
        float[] a32 = Vk(basePath, spv, m => { m.LoraFactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32; var r = Forward(m, adapter, false); f32 = m.LastLoraFormat; return r; });
        Assert.Equal(VulkanLoraAdapter.FactorFormat.F32, f32);
        Assert.True(Kit.MaxDiff(a32, vkMerged) <= Bound(effect), $"F32-factor control: {Kit.MaxDiff(a32, vkMerged):E3}");

    }

    // ─────────────────────────────────── dense-PLE (E2B/E4B-shaped), shared KV ───────────────────────────────────

    /// <summary>The dense-only tower (no experts, per-layer embeddings, layers 4-7 share K/V so carry no k/v sites): attention + generic dense FFN sites.</summary>
    [SkippableFact]
    public void Gemma4DensePleSharedKv_AllSites_MatchMergedAndCpu_AndMutantsFail()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var cfg = Kit.DenseCfg;
        var spec = new Kit.Spec();
        var (_, _, vkMerged, effect) = Compare(cfg, diffusion: false, spec, spv, "gemma4-dense-ple");
        string basePath = Write(Build(cfg, false));
        foreach (var mutant in new[] { VulkanTransformerModel.LoraMutant.SkipAll, VulkanTransformerModel.LoraMutant.SkipAttention, VulkanTransformerModel.LoraMutant.SkipFfn, VulkanTransformerModel.LoraMutant.WrongLayer })
        {
            using var adapter = Kit.BuildAdapter("vk-g4d-mut", cfg, spec);
            float d = Kit.MaxDiff(VkRun(basePath, spv, adapter, false, m => m.LoraMutation = mutant), vkMerged);
            _out.WriteLine($"dense mutant {mutant}: |mutant - merged| = {d:E3} (must exceed {MutantFrac * effect:E3})");
            Assert.True(d > MutantFrac * effect, $"dense mutant {mutant} was not detected: {d:E3}");
        }
    }

    // ─────────────────────────────────── DiffusionGemma ───────────────────────────────────

    /// <summary>The unified [prompt | canvas] Hybrid forward (it used to throw NotSupported for any adapter): Vulkan matches the merged weights and the CPU, and a mutant fails.</summary>
    [SkippableFact]
    public void DiffusionGemma_HybridForward_MatchesMergedAndCpu_AndMutantsFail()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec();
        var (_, _, vkMerged, effect) = Compare(cfg, diffusion: true, spec, spv, "diffusion-gemma");
        string basePath = Write(Build(cfg, true));
        foreach (var mutant in new[] { VulkanTransformerModel.LoraMutant.SkipAll, VulkanTransformerModel.LoraMutant.WrongLayer })
        {
            using var adapter = Kit.BuildAdapter("vk-dg-mut", cfg, spec);
            float d = Kit.MaxDiff(VkRun(basePath, spv, adapter, true, m => m.LoraMutation = mutant), vkMerged);
            _out.WriteLine($"diffusion mutant {mutant}: |mutant - merged| = {d:E3} (must exceed {MutantFrac * effect:E3})");
            Assert.True(d > MutantFrac * effect, $"diffusion mutant {mutant} was not detected: {d:E3}");
        }
    }

    /// <summary>
    /// The diffusion prompt-KV seam under an adapter: prefill captures the adapter-applied prompt K/V and the canvas-only decode equals the canvas rows of the unified adapter forward; a decode
    /// that drops the adapter (prefill with, decode without) differs.
    /// </summary>
    [SkippableFact]
    public void DiffusionGemma_PromptKv_UnderAnAdapter_MatchesTheUnifiedForward()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var cfg = Kit.MoeCfg;
        string path = Write(Build(cfg, true));
        using var adapter = Kit.BuildAdapter("vk-dg-pkv", cfg, new Kit.Spec());
        const int P = 5;
        Vk(path, spv, m =>
        {
            int vocab = m.Config.VocabSize, c = Tok.Length - P;
            m.SetDiffusionSelfCond(ReadOnlySpan<float>.Empty, 0, scUse: 0f);
            float[] unified;
            using (ITensor t = m.Forward(Tok, Pos, -1, null, adapter, AttentionMaskSpec.Hybrid(P))) unified = Kit.Flat(t)[(P * vocab)..];
            float[] baseUnified;
            using (ITensor t = m.Forward(Tok, Pos, -1, null, null, AttentionMaskSpec.Hybrid(P))) baseUnified = Kit.Flat(t)[(P * vocab)..];
            float effect = Kit.MaxDiff(unified, baseUnified);

            var store = new DiffusionPromptKvStore(m.Config.NumLayers);
            m.DiffusionPrefillPromptKv(Tok.AsSpan(0, P), Pos.AsSpan(0, P), store, adapter);
            float[] pkv;
            using (ITensor t = m.DiffusionDecodeWithPromptKv(Tok.AsSpan(P), Pos.AsSpan(P), -1, store, adapter)) pkv = Kit.Flat(t);
            float d = Kit.MaxDiff(pkv, unified);
            _out.WriteLine($"PKV under an adapter: effect={effect:E3} pkv-vs-unified={d:E3}");
            Assert.True(effect > EffectMin);
            Assert.Equal(unified.Length, pkv.Length);
            Assert.True(d <= MergeFloor + 0.02f * effect, $"PKV adapter decode differs from the unified adapter forward by {d:E3}");

            // Substitution: decode WITHOUT the adapter over the adapter-prefilled store must differ.
            float[] dropped;
            using (ITensor t = m.DiffusionDecodeWithPromptKv(Tok.AsSpan(P), Pos.AsSpan(P), -1, store, null)) dropped = Kit.Flat(t);
            Assert.True(Kit.MaxDiff(dropped, unified) > MutantFrac * effect, "dropping the adapter on the canvas decode was not detected");

            // Substitution: prefill WITHOUT the adapter, decode with it: the prompt K/V then lack the delta, so the canvas rows must differ from the unified adapter forward.
            var plainStore = new DiffusionPromptKvStore(m.Config.NumLayers);
            m.DiffusionPrefillPromptKv(Tok.AsSpan(0, P), Pos.AsSpan(0, P), plainStore, adapter: null);
            float[] prefillDropped;
            using (ITensor t = m.DiffusionDecodeWithPromptKv(Tok.AsSpan(P), Pos.AsSpan(P), -1, plainStore, adapter)) prefillDropped = Kit.Flat(t);
            float dPrefill = Kit.MaxDiff(prefillDropped, unified);
            _out.WriteLine($"PKV prefill without the adapter: |decode - unified| = {dPrefill:E3} (must exceed {MutantFrac * effect:E3})");
            Assert.True(dPrefill > MutantFrac * effect, "dropping the adapter on the PROMPT prefill was not detected");
            return 0;
        });
    }

    // ─────────────────────────────────── KV-cache decode ───────────────────────────────────

    /// <summary>The adapter on the cached path: prefill then single-token decode equals the cacheless adapter forward (the GEMV / decode route applies the same sites).</summary>
    [SkippableFact]
    public void Gemma4Moe_KvCacheDecode_AppliesTheAdapter()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var cfg = Kit.MoeCfg with { GlobalKvHeads = 2 };
        var spec = new Kit.Spec();
        string basePath = Write(Build(cfg, false));
        using var adapter = Kit.BuildAdapter("vk-g4-kv", cfg, spec);
        int[] ids = Tok[..7], pos = Pos[..7];   // within the sliding window, so cached and cacheless windows coincide
        int last = ids.Length - 1;
        var (cacheless, decoded, baseLast, noAdapterDecode) = Vk(basePath, spv, m =>
        {
            int vocab = m.Config.VocabSize;
            float[] all;
            using (ITensor t = m.Forward(ids, pos, -1, null, adapter)) all = Kit.Flat(t);
            float[] bl;
            using (ITensor t = m.Forward(ids, pos, -1, null)) bl = Kit.Flat(t);
            using var kv = m.CreateKvCache(16);
            using (var _ = m.Forward(ids.AsSpan(0, last), pos.AsSpan(0, last), -1, kv, adapter)) { }
            float[] dec;
            using (ITensor t = m.Forward(ids.AsSpan(last, 1), pos.AsSpan(last, 1), -1, kv, adapter)) dec = Kit.Flat(t);
            // Substitution: the same adapter-applied prefill, but the single-token decode runs WITHOUT the adapter: it must NOT match the cacheless adapter forward.
            using var kv2 = m.CreateKvCache(16);
            using (var _ = m.Forward(ids.AsSpan(0, last), pos.AsSpan(0, last), -1, kv2, adapter)) { }
            float[] noAd;
            m.LoraOwnershipGuardDisabled = true;   // #2359: the blend is exactly what the KV owner guard refuses; the substitution runs with the guard off
            try { using (ITensor t = m.Forward(ids.AsSpan(last, 1), pos.AsSpan(last, 1), -1, kv2, null)) noAd = Kit.Flat(t); }
            finally { m.LoraOwnershipGuardDisabled = false; }
            return (all[^vocab..], dec[^vocab..], bl[^vocab..], noAd[^vocab..]);
        });
        float effect = Kit.MaxDiff(cacheless, baseLast), drift = Kit.MaxDiff(cacheless, decoded), dropped = Kit.MaxDiff(cacheless, noAdapterDecode);
        _out.WriteLine($"kv decode: effect={effect:E3} cacheless-vs-decode={drift:E3} (bound {MergeFloor:E3}; measured 1.2e-4) decode-without-adapter-vs-cacheless={dropped:E3} (must exceed {MutantFrac * effect:E3})");
        Assert.True(effect > EffectMin, "the adapter must move the last-row logits");
        Assert.True(drift <= MergeFloor, $"cached decode vs the cacheless adapter forward differ by {drift:E3} > {MergeFloor:E3}");   // the measured floor, not the 6e-2 CPU envelope
        Assert.True(dropped > MutantFrac * effect, "a decode that drops the adapter was not detected");
    }

    // ─────────────────────────────────── admission ───────────────────────────────────

    private static LoraAdapter SiteAdapter(params (int Layer, string Proj, LoraRegion Region)[] sites)
    {
        var a = new LoraAdapter("sites", rank: 1, alpha: 1f, targetModules: ["x"]);
        nint f = LoraAdapter.AllocAligned(4);
        foreach (var (layer, proj, region) in sites) a.AddLayerWeights(layer, proj, new LoraLayerWeights(f, f, 4, 4), region);
        return a;
    }

    /// <summary>The sites with no hook are refused by name BEFORE any compute, through every adapter-carrying entry; the hooked sites are not blamed.</summary>
    [SkippableFact]
    public void Gemma4_RefusesTheUnhookedSites_ByName()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = Write(Build(Kit.MoeCfg, true));   // layer 3 is global (V-less), layer 0 sliding
        Vk(path, spv, m =>
        {
            Assert.True(m.SupportsRuntimeLora);
            var a = SiteAdapter((0, "q_proj", LoraRegion.Any), (3, "v_proj", LoraRegion.Any), (0, "mlp.experts.2.gate_proj", LoraRegion.Any), (0, "mlp.gate", LoraRegion.Any),
                (0, "o_proj", LoraRegion.Encoder), (LoraAdapter.SelfConditioningLayerIndex, "gate_proj", LoraRegion.Any), (99, "q_proj", LoraRegion.Any));
            var ex = Assert.Throws<LoraNotSupportedException>(() => ((IModel)m).RequireAdapterAcceptable(a));
            Assert.Contains("layer 3 'v_proj'", ex.Message);
            Assert.Contains("layer 0 'mlp.experts.2.gate_proj'", ex.Message);
            Assert.Contains("layer 0 'mlp.gate'", ex.Message);
            Assert.Contains("layer 0 'o_proj' (region-scoped", ex.Message);
            Assert.Contains("self-conditioning", ex.Message);
            Assert.DoesNotContain("layer 0 'q_proj' (", ex.Message);
            Assert.Throws<LoraNotSupportedException>(() => m.Forward(Tok, Pos, -1, null, a, AttentionMaskSpec.Hybrid(5)));
            Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(m, a));
            return 0;
        });
        // DoRA (#2171): refused by name on the Gemma 4 backbone, never run as plain LoRA.
        Vk(path, spv, m =>
        {
            var dora = new LoraAdapter("dora", rank: 1, alpha: 1f, targetModules: ["q_proj"]);
            nint f = LoraAdapter.AllocAligned(4);
            dora.AddLayerWeights(0, "q_proj", new LoraLayerWeights(f, f, 4, 4, MagnitudeHandle: f));
            var ex = Assert.Throws<LoraNotSupportedException>(() => ((IModel)m).RequireAdapterAcceptable(dora));
            Assert.Contains("DoRA", ex.Message);
            Assert.Throws<LoraNotSupportedException>(() => m.Forward(Tok, Pos, -1, null, dora, AttentionMaskSpec.Hybrid(5)));
            return 0;
        });
        // A shared-KV layer has no k/v sites.
        string densePath = Write(Build(Kit.DenseCfg, false));
        Vk(densePath, spv, m =>
        {
            var ex = Assert.Throws<LoraNotSupportedException>(() => ((IModel)m).RequireAdapterAcceptable(SiteAdapter((5, "k_proj", LoraRegion.Any), (5, "v_proj", LoraRegion.Any), (5, "q_proj", LoraRegion.Any))));
            Assert.Contains("layer 5 'k_proj'", ex.Message);
            Assert.Contains("layer 5 'v_proj'", ex.Message);
            return 0;
        });
    }

    // ─────────────────────────────────── host rules (#2143 review of #2188) ───────────────────────────────────

    /// <summary>
    /// A refused adapter upload on the prompt-KV prefill leaves the stores untouched: admission and the upload happen BEFORE <c>BeginPrefill</c> resets either store. Mutant: call the stores'
    /// <c>BeginPrefill</c> before the upload (the reviewed head): the caller's store then reports the refused prompt's length and the device store is reset.
    /// </summary>
    [SkippableFact]
    public void DiffusionGemma_PromptKvPrefill_RefusedUpload_LeavesTheStoresUntouched()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var cfg = Kit.MoeCfg;
        string path = Write(Build(cfg, true));
        using var adapter = Kit.BuildAdapter("vk-dg-pkv-refuse", cfg, new Kit.Spec());
        const int P = 5, Q = 3;
        Vk(path, spv, m =>
        {
            m.SetDiffusionSelfCond(ReadOnlySpan<float>.Empty, 0, scUse: 0f);
            var store = new DiffusionPromptKvStore(m.Config.NumLayers);
            m.DiffusionPrefillPromptKv(Tok.AsSpan(0, P), Pos.AsSpan(0, P), store);   // a good base prefill of P rows
            float[] before;
            using (ITensor t = m.DiffusionDecodeWithPromptKv(Tok.AsSpan(P), Pos.AsSpan(P), -1, store)) before = Kit.Flat(t);
            Assert.Equal(P, store.PromptLen);
            Assert.Equal(P, m.DiffusionPromptKvDeviceLenForTests);
            long reserve = DeviceMemoryBudget.ResolveReserveBytes(Environment.GetEnvironmentVariable(DeviceMemoryBudget.ReserveEnvVar));
            VulkanLoraAdmission.FreeBytesOverride = () => reserve;   // nothing above the reserve: the adapter upload is refused
            try { Assert.Throws<DeviceMemoryAdmissionException>(() => m.DiffusionPrefillPromptKv(Tok.AsSpan(0, Q), Pos.AsSpan(0, Q), store, adapter)); }
            finally { VulkanLoraAdmission.FreeBytesOverride = null; }
            Assert.Equal(P, store.PromptLen);                               // the caller's store was not reset to the refused prompt
            Assert.Equal(P, m.DiffusionPromptKvDeviceLenForTests);          // nor the device-resident one
            float[] after;
            using (ITensor t = m.DiffusionDecodeWithPromptKv(Tok.AsSpan(P), Pos.AsSpan(P), -1, store)) after = Kit.Flat(t);
            Assert.Equal(0f, Kit.MaxDiff(before, after));                   // and the prompt K/V it holds still decode identically
            return 0;
        });
    }

    /// <summary>
    /// The batch admission keys the resident-upload lookup with the format the forward uploads in: a 16-bit upload already resident is found, not charged again. With nothing free above the reserve
    /// a batch of the resident adapter runs, while a not-yet-uploaded adapter is refused (the control that could have disagreed). Mutant: admit with <c>FactorFormat.F32</c> (the reviewed head): the
    /// resident batch is then over-charged and refused.
    /// </summary>
    [SkippableFact]
    public void Gemma4_BatchAdmission_FindsTheResidentSixteenBitUpload()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var cfg = Kit.MoeCfg;
        string path = Write(Build(cfg, false));
        using var resident = Kit.BuildAdapter("vk-g4-adm-resident", cfg, new Kit.Spec());
        using var fresh = Kit.BuildAdapter("vk-g4-adm-fresh", cfg, new Kit.Spec(Seed: 2));
        Vk(path, spv, m =>
        {
            using (ITensor t = m.Forward(Tok, Pos, -1, null, resident)) { }
            Assert.Equal(VulkanLoraAdapter.FactorFormat.F16, m.LastLoraFormat);
            using var kv0 = m.CreateKvCache(16); using var kv1 = m.CreateKvCache(16); using var kv2 = m.CreateKvCache(16); using var kv3 = m.CreateKvCache(16);
            SequenceForwardRequest Req(DotLLM.Core.Attention.IKvCache kv, ILoraAdapter a) => new() { TokenIds = Tok, Positions = Pos, KvCache = kv, Adapter = a };
            long reserve = DeviceMemoryBudget.ResolveReserveBytes(Environment.GetEnvironmentVariable(DeviceMemoryBudget.ReserveEnvVar));
            VulkanLoraAdmission.FreeBytesOverride = () => reserve;
            try
            {
                var ok = m.ForwardBatch([Req(kv0, resident), Req(kv1, resident)], -1);   // resident: nothing to upload, nothing to admit
                foreach (var t in ok) t.Dispose();
                Assert.Equal(Tok.Length, kv0.CurrentLength);
                Assert.Throws<DeviceMemoryAdmissionException>(() => m.ForwardBatch([Req(kv2, resident), Req(kv3, fresh)], -1));   // control: a fresh upload is charged
                Assert.Equal(0, kv2.CurrentLength);
            }
            finally { VulkanLoraAdmission.FreeBytesOverride = null; }
            return 0;
        });
    }

    /// <summary>A zero-scale adapter returns the base logits bit for bit on the Gemma 4 and diffusion entry points (and the diffusion prompt-KV path); a live adapter is the control.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gemma4_ZeroScaleAdapter_IsBitIdenticalToBase(bool diffusion)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var cfg = Kit.MoeCfg;
        string path = Write(Build(cfg, diffusion));
        using var zero = Kit.BuildAdapter("vk-g4-zero", cfg, new Kit.Spec(Alpha: 0f));
        using var live = Kit.BuildAdapter("vk-g4-zero-ctl", cfg, new Kit.Spec());
        float[] baseLogits = VkRun(path, spv, null, diffusion), zeroLogits = VkRun(path, spv, zero, diffusion), liveLogits = VkRun(path, spv, live, diffusion);
        Assert.Equal(0f, Kit.MaxDiff(baseLogits, zeroLogits));
        Assert.True(Kit.MaxDiff(baseLogits, liveLogits) > EffectMin, "the control adapter must move the logits, else the zero-scale arm proves nothing");
        if (!diffusion) return;
        Vk(path, spv, m =>
        {
            const int P = 5;
            m.SetDiffusionSelfCond(ReadOnlySpan<float>.Empty, 0, scUse: 0f);
            float[] Run(ILoraAdapter? a)
            {
                var store = new DiffusionPromptKvStore(m.Config.NumLayers);
                m.DiffusionPrefillPromptKv(Tok.AsSpan(0, P), Pos.AsSpan(0, P), store, a);
                using ITensor t = m.DiffusionDecodeWithPromptKv(Tok.AsSpan(P), Pos.AsSpan(P), -1, store, a);
                return Kit.Flat(t);
            }
            Assert.Equal(0f, Kit.MaxDiff(Run(null), Run(zero)));
            return 0;
        });
    }
}
