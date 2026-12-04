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
/// <c>RecordGemma4Ffn</c> / the dense-only FFN, F16 factors through the <c>lora_delta_*_w16</c> two-dispatch kernel (rank above the fused cap keeps F32 factors and the unfused chain).
/// Oracles: the adapter MERGED into the F32 weights of an identical Vulkan model (tight: same kernels, only the delta differs) and the CPU model under the same adapter (looser:
/// accumulation order and routing). Fixtures are non-square and have two layers of each kind (<see cref="Kit"/>); every adapter factor is already F16-representable, so the device
/// holds exactly the oracle's values. Since #2142 the stage-1 tmp is BF16 by default, and BF16 tmp / BF16 factors move the Gemma 4 logits by a few percent of the adapter's effect (the attention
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

    private static float Bound(float effect, float frac = EffectFrac) => MergeFloor + frac * effect;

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

    /// <summary>The full comparison for one fixture and adapter spec: CPU base == Vulkan base, Vulkan adapter == merged and == CPU adapter, the factors really are 16-bit.</summary>
    private (float[] VkBase, float[] VkAd, float[] VkMerged, float Effect) Compare(SyntheticGemma4Config cfg, bool diffusion, Kit.Spec spec, string spv, string what,
        VulkanLoraAdapter.FactorFormat expectFormat = VulkanLoraAdapter.FactorFormat.F16)
    {
        string basePath = Write(Build(cfg, diffusion));
        string mergedPath = Write(Kit.BuildMerged(cfg, diffusion, Seed, spec));
        using var adapter = Kit.BuildAdapter("vk-g4-" + what, cfg, spec);
        var fmt = default(VulkanLoraAdapter.FactorFormat?);
        float[] vkBase = VkRun(basePath, spv, null, diffusion);
        float[] vkAd = Vk(basePath, spv, m => { var r = Forward(m, adapter, diffusion); fmt = m.LastLoraFormat; return r; });
        float[] vkMerged = VkRun(mergedPath, spv, null, diffusion);
        float[] cpuBase = Cpu(basePath, null, diffusion);
        float[] cpuAd = Cpu(basePath, adapter, diffusion);

        float effect = Kit.MaxDiff(vkBase, vkAd);
        float vsMerged = Kit.MaxDiff(vkAd, vkMerged), vsCpu = Kit.MaxDiff(vkAd, cpuAd), noise = Kit.MaxDiff(vkBase, cpuBase);
        Report(what, effect, vsMerged, vsCpu, noise);
        Assert.Equal(expectFormat, fmt);
        Assert.True(effect > EffectMin, $"{what}: the adapter must visibly move the Vulkan logits (effect {effect:E3}), else the parity below cannot fail");
        AssertCpuClose(cpuBase, vkBase, 0f, what + " (base, no adapter)");   // the fixture is stable across backends, so the adapter parity measures the delta
        // alpha / rank not a power of two: the host folds the scale into B BEFORE narrowing it to 16 bits, so the device holds B' = F16(scale * B) (a 2^-12 relative re-rounding the CPU adapter does not have).
        // That is PREDICTED on the CPU (the device-held adapter) and asserted tightly against it; the plain CPU adapter / merged weights are allowed exactly that predicted shift (x1.5) on top.
        float heldShift = 0f;
        if (expectFormat == VulkanLoraAdapter.FactorFormat.F16 && !Kit.IsPowerOfTwoScale(spec.Alpha / spec.Rank))
        {
            using var held = Kit.BuildDeviceHeldAdapter("vk-g4-held-" + what, cfg, spec);
            float[] cpuHeld = Cpu(basePath, held, diffusion);
            heldShift = Kit.MaxDiff(cpuAd, cpuHeld);
            float vsHeld = Kit.MaxDiff(vkAd, cpuHeld);
            _out.WriteLine($"{what}: scale {spec.Alpha / spec.Rank} is not a power of two: device-held F16(scale*B) predicted shift vs the plain CPU adapter {heldShift:E3} ({heldShift / effect:P2} of effect); vulkan vs the device-held CPU adapter {vsHeld:E3} (bound {Bound(effect):E3})");
            Assert.True(heldShift > 0f, $"{what}: the folded-scale re-rounding must be live on the CPU prediction");
            Assert.True(vsHeld <= Bound(effect), $"{what}: Vulkan adapter vs the CPU adapter holding the factors as the device does (F16(scale*B)) {vsHeld:E3} > {Bound(effect):E3}");
        }
        float mergedBound = Bound(effect) + 1.5f * heldShift;
        Assert.True(vsMerged <= mergedBound, $"{what}: Vulkan adapter vs the adapter merged into F32 weights differ by {vsMerged:E3} > {mergedBound:E3} (effect {effect:E3}, predicted folded-scale shift {heldShift:E3})");
        AssertCpuClose(cpuAd, vkAd, effect + 1.5f * heldShift / EffectFrac, what + " (adapter, vs CPU)");
        if (expectFormat == VulkanLoraAdapter.FactorFormat.F16) AssertReducedPrecisionArms(basePath, spv, cfg, diffusion, spec, adapter, vkBase, vkAd, cpuBase, effect, what);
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
    /// else the switch is not live. The scale (alpha / rank = 4) is a power of two, so folding it into B before narrowing is exact.
    /// </summary>
    private void AssertReducedPrecisionArms(string basePath, string spv, SyntheticGemma4Config cfg, bool diffusion, Kit.Spec spec, LoraAdapter adapter, float[] vkBase, float[] vkAd, float[] cpuBase, float effect, string what)
    {
        float baseNoise = Kit.MaxDiff(vkBase, cpuBase);
        float tight = MergeFloor + 3 * baseNoise + 0.02f * effect;
        float[] cpuF32 = Kit.CpuRun(basePath, adapter, diffusion, Tok, Pos);
        float[] cpuEmuTmp = Kit.CpuRun(basePath, adapter, diffusion, Tok, Pos, bf16Tmp: true);
        using var adapterBf16 = Kit.BuildAdapter("vk-g4-bf16f-" + what, cfg, spec with { FactorsBf16 = true });
        float[] cpuEmuFac = Kit.CpuRun(basePath, adapterBf16, diffusion, Tok, Pos);
        float pTmp = Kit.MaxDiff(cpuF32, cpuEmuTmp), pFac = Kit.MaxDiff(cpuF32, cpuEmuFac);

        float[] vkFac = Vk(basePath, spv, m => { m.LoraFactorFormatOverride = VulkanLoraAdapter.FactorFormat.BF16; var r = Forward(m, adapter, diffusion); Assert.Equal(VulkanLoraAdapter.FactorFormat.BF16, m.LastLoraFormat); return r; });
        float facVsEmu = Kit.MaxDiff(vkFac, cpuEmuFac), facVsF16 = Kit.MaxDiff(vkFac, vkAd);
        _out.WriteLine($"{what} BF16 factors: predicted shift {pFac:E3} ({pFac / effect:P2} of effect)  vulkan-vs-cpu-emulated={facVsEmu:E3} (bound {tight:E3})  vulkan-vs-f16-factors={facVsF16:E3} (margin 3x = {3 * pFac + MergeFloor:E3})");
        Assert.True(facVsEmu <= tight, $"{what}: BF16 factors on Vulkan vs the CPU BF16-factor emulation {facVsEmu:E3} > {tight:E3}");
        Assert.True(facVsF16 <= 3 * pFac + MergeFloor, $"{what}: BF16 vs F16 factors moved the logits by {facVsF16:E3} > 3 x predicted {pFac:E3}");
        Assert.True(facVsF16 > 0f, $"{what}: the BF16-factor arm must differ from F16");

        if (!Has16BitStorage()) { _out.WriteLine($"{what}: no storageBuffer16BitAccess, BF16 tmp arm skipped"); return; }
        float[] vkTmp = Vk(basePath, spv, m => { m.LoraTmpBf16Override = true; return Forward(m, adapter, diffusion); });
        float tmpVsEmu = Kit.MaxDiff(vkTmp, cpuEmuTmp), tmpVsF32 = Kit.MaxDiff(vkTmp, vkAd);
        _out.WriteLine($"{what} BF16 tmp: predicted shift {pTmp:E3} ({pTmp / effect:P2} of effect)  vulkan-vs-cpu-emulated={tmpVsEmu:E3} (bound {tight:E3})  vulkan-vs-f32-tmp={tmpVsF32:E3} (margin 3x = {3 * pTmp + MergeFloor:E3})");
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

    /// <summary>Rank above the fused kernel's cap (32): F32 factors and the unfused matmul chain, no refusal and no cap.</summary>
    [SkippableFact]
    public void Gemma4Moe_RankAboveTheFusedCap_MatchesMergedAndCpu()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        Compare(Kit.MoeCfg, false, new Kit.Spec(Rank: 40, Alpha: 40f, Layers: [0, 1, 3, 7]), spv, "gemma4-moe-rank40", VulkanLoraAdapter.FactorFormat.F32);
    }

    /// <summary>Rank 1 (the smallest) and an alpha != rank (scale 3): both on the 16-bit path.</summary>
    [SkippableFact]
    public void Gemma4Moe_RankOne_ScaleThree_MatchesMergedAndCpu()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        Compare(Kit.MoeCfg, false, new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 9), spv, "gemma4-moe-rank1");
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
        var (cacheless, decoded, baseLast) = Vk(basePath, spv, m =>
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
            return (all[^vocab..], dec[^vocab..], bl[^vocab..]);
        });
        float effect = Kit.MaxDiff(cacheless, baseLast), drift = Kit.MaxDiff(cacheless, decoded);
        _out.WriteLine($"kv decode: effect={effect:E3} cacheless-vs-decode={drift:E3}");
        Assert.True(effect > EffectMin, "the adapter must move the last-row logits");
        AssertCpuClose(cacheless, decoded, 0f, "cached decode vs cacheless (adapter)");
        Assert.True(drift < 0.5f * effect, "cached decode must carry the adapter's effect");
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
}
