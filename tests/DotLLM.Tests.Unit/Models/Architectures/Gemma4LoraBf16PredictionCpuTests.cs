using DotLLM.Core.Lora;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;
using Kit = DotLLM.Tests.Unit.Models.Architectures.Gemma4LoraKit;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Predicts, on the CPU, how far a GPU's reduced-precision LoRA storage moves the Gemma 4 logits (#2159), so the GPU tests can assert against a prediction instead of a guessed bound:
/// (a) the stage-1 <c>tmp[rows, rank]</c> rounded to BF16 (round-to-nearest-even, where the CUDA and Vulkan kernels store it; since #2142 that is the default),
/// (b) the factors rounded to BF16 instead of F16, (c) the merged weights narrowed to F16 (the CUDA merged oracle).
/// The Gemma 4 attention path amplifies a small delta error (QK-norm, then a logit scale of sqrt(head_dim) into a sharp softmax, over 8 layers), so a relative 2^-9 rounding of the
/// delta moves the logits by percent of the adapter's effect on attention sites and by far less on the FFN sites; this pins both numbers and that the emulation is live
/// (a null hook is bit-identical to F32, the BF16 hook is not).
/// </summary>
public sealed class Gemma4LoraBf16PredictionCpuTests : IDisposable
{
    private static readonly int[] Tok = [2, 5, 9, 13, 20, 21, 33, 40, 51, 60, 61], Pos = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    private const uint Seed = 0xC0FFEEu;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-g4bf16-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;

    public Gemma4LoraBf16PredictionCpuTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ } }

    private string Write(byte[] bytes) { string p = Path.Combine(_dir, $"{Guid.NewGuid():N}.gguf"); File.WriteAllBytes(p, bytes); return p; }

    private void Predict(SyntheticGemma4Config cfg, Kit.Spec spec, string what, bool expectBigAttentionShift, bool diffusion = false, bool arDiffusion = false)
    {
        string basePath = Write(arDiffusion ? SyntheticGemma4Gguf.BuildDiffusionTensorsAsGemma4(cfg, Seed) : (diffusion ? SyntheticGemma4Gguf.BuildDiffusionGemma(cfg, Seed) : SyntheticGemma4Gguf.BuildGemma4(cfg, Seed)));
        using var adapter = Kit.BuildAdapter("bf16-" + what, cfg, spec);
        using var adapterBf16 = Kit.BuildAdapter("bf16f-" + what, cfg, spec with { FactorsBf16 = true });
        float[] none = Kit.CpuRun(basePath, null, diffusion, Tok, Pos);
        float[] f32 = Kit.CpuRun(basePath, adapter, diffusion, Tok, Pos);
        float[] f32Again = Kit.CpuRun(basePath, adapter, diffusion, Tok, Pos);
        float[] tmpBf16 = Kit.CpuRun(basePath, adapter, diffusion, Tok, Pos, bf16Tmp: true);
        float[] facBf16 = Kit.CpuRun(basePath, adapterBf16, diffusion, Tok, Pos);
        float[] mergedF16 = Kit.CpuRun(Write(Kit.BuildMerged(cfg, diffusion, Seed, spec, roundWeightsF16: true, diffusionAsGemma4Ar: arDiffusion)), null, diffusion, Tok, Pos);

        float effect = Kit.MaxDiff(none, f32);
        float pTmp = Kit.MaxDiff(f32, tmpBf16), pFac = Kit.MaxDiff(f32, facBf16), pWeights = Kit.MaxDiff(f32, mergedF16);
        _out.WriteLine($"{what}: effect={effect:E3}  BF16-tmp shift={pTmp:E3} ({pTmp / effect:P2})  BF16-factor shift={pFac:E3} ({pFac / effect:P2})  F16-narrowed-merged-weights shift={pWeights:E3} ({pWeights / effect:P2})");
        Assert.Equal(0f, Kit.MaxDiff(f32, f32Again));   // the hook is off by default: deterministic
        Assert.True(pTmp > 0f, "the BF16 tmp emulation must move the logits, else it is not live");
        Assert.True(pFac > 0f);
        if (expectBigAttentionShift) Assert.True(pTmp > 0.005f * effect, $"attention sites are expected to amplify the BF16 tmp rounding (shift {pTmp:E3})");
    }

    [Fact]
    public void Moe_AllSites() => Predict(Kit.MoeCfg, new Kit.Spec(), "moe-all", expectBigAttentionShift: true);

    [Fact]
    public void Moe_AttentionOnly() => Predict(Kit.MoeCfg, new Kit.Spec(Ffn: false), "moe-attn", expectBigAttentionShift: true);

    [Fact]
    public void Moe_DenseFfnOnly() => Predict(Kit.MoeCfg, new Kit.Spec(Attention: false), "moe-ffn", expectBigAttentionShift: false);

    /// <summary>The DiffusionGemma unified [prompt | canvas] Hybrid forward (all rows compared): the Vulkan hybrid-vs-merged gap of 24% of the effect measured on the runner is checked against this prediction.</summary>
    [Fact]
    public void DiffusionGemma_Hybrid_AllSites() => Predict(Kit.MoeCfg, new Kit.Spec(), "diffusion-hybrid", expectBigAttentionShift: true, diffusion: true);

    /// <summary>The DiffusionGemma tensors run through the autoregressive Gemma 4 forward (what CUDA computes for a DiffusionGemma file): the oracle of the CUDA diffusion test.</summary>
    [Fact]
    public void DiffusionTensorsAsGemma4Ar_AllSites() => Predict(Kit.MoeCfg, new Kit.Spec(), "diffusion-as-gemma4-ar", expectBigAttentionShift: true, arDiffusion: true);

    /// <summary>
    /// The F16-narrowed merged-weights prediction used by the CUDA oracle (#2159): a device stores EVERY weight as F16, so the faithful prediction narrows every matrix, not only the merged ones.
    /// Pins that the three scopes (merged-only / all seven projections / every matrix) are each live and ordered by how much they narrow, and prints the shifts: the CUDA attention-only merged
    /// oracle (4.3e-2 against the merged-only prediction) is re-checked against the every-matrix one. The attention-only spec leaves the FFN and the global-layer k_proj un-merged, which is
    /// exactly what the merged-only prediction left in F32.
    /// </summary>
    [Fact]
    public void MergedOracle_NarrowingScope_IsLive_AttentionOnly()
    {
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(Ffn: false);
        string basePath = Write(SyntheticGemma4Gguf.BuildGemma4(cfg, Seed));
        using var adapter = Kit.BuildAdapter("scope", cfg, spec);
        float[] none = Kit.CpuRun(basePath, null, false, Tok, Pos), f32 = Kit.CpuRun(basePath, adapter, false, Tok, Pos);
        float[] only = Kit.CpuRun(Write(Kit.BuildMerged(cfg, false, Seed, spec, roundWeightsF16: true)), null, false, Tok, Pos);
        float[] proj = Kit.CpuRun(Write(Kit.BuildMerged(cfg, false, Seed, spec, roundWeightsF16: true, scope: Kit.F16Scope.AllProjections)), null, false, Tok, Pos);
        float[] all = Kit.CpuRun(Write(Kit.BuildMerged(cfg, false, Seed, spec, roundWeightsF16: true, scope: Kit.F16Scope.EveryMatrix)), null, false, Tok, Pos);
        float effect = Kit.MaxDiff(none, f32);
        _out.WriteLine($"attention-only: effect={effect:E3}  shift vs F32 adapter: merged-only={Kit.MaxDiff(f32, only):E3} all-projections={Kit.MaxDiff(f32, proj):E3} every-matrix={Kit.MaxDiff(f32, all):E3}; "
            + $"merged-only vs every-matrix prediction={Kit.MaxDiff(only, all):E3}");
        Assert.True(Kit.MaxDiff(only, all) > 0f, "narrowing the unmerged matrices must move the prediction, else the scope switch is not live");
        Assert.True(Kit.MaxDiff(only, proj) > 0f);
        Assert.True(Kit.MaxDiff(f32, all) < 0.1f * effect, "the every-matrix prediction still tracks the adapter");
    }

    /// <summary>
    /// Which model does a device that stores EVERY weight as F16 (the CUDA loader narrows each F32 matrix on upload) actually run? Its hook arm is a NARROWED base plus the adapter; its merged arm is the narrowed merged
    /// weights. Printing both against the F32 adapter shows whether "every matrix narrowed" describes the device for both arms (then the merged oracle is right to narrow everything) or only the merged one.
    /// </summary>
    [Fact]
    public void NarrowedBase_Hook_VsNarrowedMerged_AttentionOnly()
    {
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(Ffn: false);
        string basePath = Write(SyntheticGemma4Gguf.BuildGemma4(cfg, Seed));
        string narrowedBasePath = Write(SyntheticGemma4Gguf.BuildTransformed(cfg, false, Seed, (name, inK, outM, w) =>
        {
            var r = (float[])w.Clone();
            for (int i = 0; i < r.Length; i++) r[i] = (float)(Half)r[i];
            return r;
        }));
        using var adapter = Kit.BuildAdapter("narrowed-hook", cfg, spec);
        float[] none = Kit.CpuRun(basePath, null, false, Tok, Pos), f32 = Kit.CpuRun(basePath, adapter, false, Tok, Pos);
        float[] hookNarrowed = Kit.CpuRun(narrowedBasePath, adapter, false, Tok, Pos);
        float[] mergedAll = Kit.CpuRun(Write(Kit.BuildMerged(cfg, false, Seed, spec, roundWeightsF16: true, scope: Kit.F16Scope.EveryMatrix)), null, false, Tok, Pos);
        float[] mergedExact = Kit.CpuRun(Write(Kit.BuildMerged(cfg, false, Seed, spec)), null, false, Tok, Pos);
        _out.WriteLine($"attention-only effect={Kit.MaxDiff(none, f32):E3}; F32 hook vs narrowed-base hook={Kit.MaxDiff(f32, hookNarrowed):E3}; F32 hook vs every-matrix-narrowed merged={Kit.MaxDiff(f32, mergedAll):E3}; "
            + $"narrowed-base hook vs every-matrix-narrowed merged={Kit.MaxDiff(hookNarrowed, mergedAll):E3}; exact merged vs F32 hook={Kit.MaxDiff(mergedExact, f32):E3}");
    }

    /// <summary>
    /// The noise floor of a device-vs-emulator BF16-tmp comparison. A GPU reduces the stage-1 dot product in a different order than the CPU, so its pre-rounding value differs by a few F32 ulps and a few near-tie
    /// BF16 roundings flip; where the model amplifies rounding (attention, bidirectional diffusion) each flip is NOT small. Emulator vs the same emulator with a 1e-6 relative perturbation of the stage-1 sum measures how far
    /// two correct implementations of "BF16 tmp" can be apart; a device-vs-emulator gate must be judged against it, not against a fixed bound. The runner measured (Vulkan vs emulator): diffusion 1.933e-1,
    /// moe-all 2.012e-2, moe-attn 2.616e-2, dense-ple 3.499e-3, moe-ffn 3.310e-3.
    /// </summary>
    [Fact]
    public void Bf16Tmp_NoiseFloor_OfTheEmulatorComparison()
    {
        var rows = new (SyntheticGemma4Config Cfg, Kit.Spec Spec, bool Diffusion, string Name, float Measured)[]
        {
            (Kit.MoeCfg, new Kit.Spec(), true, "diffusion-hybrid", 1.933e-1f),
            (Kit.MoeCfg, new Kit.Spec(), false, "moe-all", 2.012e-2f),
            (Kit.MoeCfg, new Kit.Spec(Ffn: false), false, "moe-attn", 2.616e-2f),
            (Kit.DenseCfg, new Kit.Spec(), false, "dense-ple", 3.499e-3f),
            (Kit.MoeCfg, new Kit.Spec(Attention: false), false, "moe-ffn", 3.310e-3f),
        };
        foreach (var r in rows)
        {
            string basePath = Write(r.Diffusion ? SyntheticGemma4Gguf.BuildDiffusionGemma(r.Cfg, Seed) : SyntheticGemma4Gguf.BuildGemma4(r.Cfg, Seed));
            using var adapter = Kit.BuildAdapter("noise-" + r.Name, r.Cfg, r.Spec);
            float[] f32 = Kit.CpuRun(basePath, adapter, r.Diffusion, Tok, Pos);
            float[] emu = Kit.CpuRun(basePath, adapter, r.Diffusion, Tok, Pos, bf16Tmp: true);
            float[] noisy = Kit.CpuRun(basePath, adapter, r.Diffusion, Tok, Pos, bf16Tmp: true, stage1Noise: 1e-6f);
            float[] noisier = Kit.CpuRun(basePath, adapter, r.Diffusion, Tok, Pos, bf16Tmp: true, stage1Noise: 1e-5f);
            float[] drifted = Kit.CpuRun(basePath, adapter, r.Diffusion, Tok, Pos, bf16Tmp: true, stage1Noise: 1e-3f);
            _out.WriteLine($"{r.Name}: BF16-tmp shift vs F32={Kit.MaxDiff(f32, emu):E3}; emulator vs emulator+1e-6 noise={Kit.MaxDiff(emu, noisy):E3}; vs +1e-5 noise={Kit.MaxDiff(emu, noisier):E3}; vs +1e-3 noise (the Vulkan/CUDA base-vs-CPU activation drift is 4e-4..6e-3 relative)={Kit.MaxDiff(emu, drifted):E3}; runner-measured Vulkan vs emulator={r.Measured:E3}");
        }
    }

    /// <summary>The emulator is only as good as its coverage: counts how many times the stage-1 seam fires in one forward against the number of hooked sites (a site the seam misses is rounded on the device but not predicted).</summary>
    [Fact]
    public void Bf16Tmp_EmulatorSeam_FiresOncePerSite()
    {
        foreach (var (cfg, spec, diffusion, name) in new (SyntheticGemma4Config, Kit.Spec, bool, string)[]
        {
            (Kit.MoeCfg, new Kit.Spec(), false, "moe-all"), (Kit.MoeCfg, new Kit.Spec(Ffn: false), false, "moe-attn"),
            (Kit.DenseCfg, new Kit.Spec(), false, "dense-ple"), (Kit.MoeCfg, new Kit.Spec(), true, "diffusion-hybrid"),
        })
        {
            string basePath = Write(diffusion ? SyntheticGemma4Gguf.BuildDiffusionGemma(cfg, Seed) : SyntheticGemma4Gguf.BuildGemma4(cfg, Seed));
            using var adapter = Kit.BuildAdapter("count-" + name, cfg, spec);
            int calls = 0;
            var (model, gguf, _) = DotLLM.Models.ModelLoader.LoadFromGguf(basePath, DotLLM.Core.Configuration.ThreadingConfig.SingleThreaded);
            using (gguf) using (model)
            {
                DotLLM.Cpu.Kernels.LoraDelta.TestStage1Hook = _ => calls++;
                try
                {
                    if (diffusion) { model.SetDiffusionSelfCond(ReadOnlySpan<float>.Empty, 0, scUse: 0f); using var d = model.Forward(Tok, Pos, -1, null, adapter, DotLLM.Core.Attention.AttentionMaskSpec.Hybrid(5)); }
                    else { using var t = model.Forward(Tok, Pos, -1, null, adapter, DotLLM.Core.Attention.AttentionMaskSpec.Causal); }
                }
                finally { DotLLM.Cpu.Kernels.LoraDelta.TestStage1Hook = null; }
            }
            int sites = Kit.Sites(cfg, spec).Count();
            _out.WriteLine($"{name}: stage-1 seam fired {calls} times; hooked sites {sites}");
        }
    }

    private static List<(string Name, DotLLM.Core.Configuration.QuantizationType Type, long Elements)> TensorTypes(string path)
    {
        using var g = DotLLM.Models.Gguf.GgufFile.Open(path);
        return g.Tensors.Select(t => (t.Name, t.QuantizationType, t.Shape.ElementCount)).OrderBy(t => t.Name, StringComparer.Ordinal).ToList();
    }

    /// <summary>
    /// The base and the merged fixture must be stored EXACTLY alike (same tensors, same per-tensor type, same shape): every fixture here is all-F32, which the CUDA loader narrows to F16 on upload for
    /// BOTH, so a merged oracle that disagrees with the hook arm is a statement about F16 narrowing of the merged values, not about the fixture types (#2159).
    /// </summary>
    [Fact]
    public void BaseAndMergedFixtures_CarryIdenticalPerTensorTypes()
    {
        foreach (var (cfg, spec, diffusion) in new (SyntheticGemma4Config, Kit.Spec, bool)[]
        {
            (Kit.MoeCfg, new Kit.Spec(Ffn: false), false), (Kit.MoeCfg, new Kit.Spec(), false), (Kit.DenseCfg, new Kit.Spec(), false), (Kit.MoeCfg, new Kit.Spec(Grid: true), false), (Kit.MoeCfg, new Kit.Spec(), true),
        })
        {
            string b = Write(spec.Grid ? Kit.GridBase(cfg, diffusion, Seed) : (diffusion ? SyntheticGemma4Gguf.BuildDiffusionGemma(cfg, Seed) : SyntheticGemma4Gguf.BuildGemma4(cfg, Seed)));
            string m = Write(Kit.BuildMerged(cfg, diffusion, Seed, spec));
            string mF16 = Write(Kit.BuildMerged(cfg, diffusion, Seed, spec, roundWeightsF16: true, scope: Kit.F16Scope.EveryMatrix));
            var tb = TensorTypes(b);
            Assert.Equal(tb, TensorTypes(m));
            Assert.Equal(tb, TensorTypes(mF16));   // even the "F16-narrowed" prediction stores F32 (values rounded, type unchanged)
            Assert.All(tb.Where(t => t.Elements > 1), t => Assert.Equal(DotLLM.Core.Configuration.QuantizationType.F32, t.Type));
        }
    }

    /// <summary>
    /// The exact-merge grid: base weights on a 2^-9 grid, A on 2^-3, B on 2^-6, power-of-two scale. Every merged weight is then exactly F16-representable, so narrowing the merged (or the base) model to F16 is a
    /// NO-OP (max logit difference exactly 0) and the hook model equals the merged model to F32 accumulation order (a device that narrows every weight to F16 holds the merged model exactly).
    /// </summary>
    [Fact]
    public void ExactGrid_MergedModelIsF16Exact_AndHookEqualsMerged()
    {
        foreach (var (spec, name) in new[] { (new Kit.Spec(Ffn: false, Grid: true), "grid-attn"), (new Kit.Spec(Grid: true), "grid-all"), (new Kit.Spec(Attention: false, Grid: true), "grid-ffn") })
        {
            var cfg = Kit.MoeCfg;
            string basePath = Write(Kit.GridBase(cfg, false, Seed));
            using var adapter = Kit.BuildAdapter(name, cfg, spec);
            float[] none = Kit.CpuRun(basePath, null, false, Tok, Pos), hook = Kit.CpuRun(basePath, adapter, false, Tok, Pos);
            float[] merged = Kit.CpuRun(Write(Kit.BuildMerged(cfg, false, Seed, spec)), null, false, Tok, Pos);
            float[] mergedF16 = Kit.CpuRun(Write(Kit.BuildMerged(cfg, false, Seed, spec, roundWeightsF16: true, scope: Kit.F16Scope.EveryMatrix)), null, false, Tok, Pos);
            float[] baseF16 = Kit.CpuRun(Write(SyntheticGemma4Gguf.BuildTransformed(cfg, false, Seed, (n, k, m, w) => { var r = Kit.OnGrid(w); for (int i = 0; i < r.Length; i++) r[i] = (float)(Half)r[i]; return r; })), null, false, Tok, Pos);
            float effect = Kit.MaxDiff(none, hook);
            _out.WriteLine($"{name}: effect={effect:E3}  hook-vs-merged={Kit.MaxDiff(hook, merged):E3}  merged vs F16-narrowed merged={Kit.MaxDiff(merged, mergedF16):E3}  base vs F16-narrowed base={Kit.MaxDiff(none, baseF16):E3}");
            Assert.True(effect > 0.1f, $"{name}: the grid adapter must visibly move the logits ({effect:E3})");
            Assert.Equal(0f, Kit.MaxDiff(merged, mergedF16));   // narrowing is a no-op: the grid values are F16-exact
            Assert.Equal(0f, Kit.MaxDiff(none, baseF16));
            Assert.True(Kit.MaxDiff(hook, merged) <= 1e-4f + 1e-4f * effect, $"{name}: hook vs the exactly merged model {Kit.MaxDiff(hook, merged):E3}");
        }
    }

    /// <summary>
    /// The Vulkan rank-1 / scale-3 BF16-factor failure at a57ab71b (#2159 round 6). The device holds <c>BF16(3 * B)</c> (<c>VulkanLoraAdapter.UploadOne</c> folds alpha / rank into the F16-exact B in F32,
    /// then narrows; bit-checked by <see cref="RankOne_ScaleThree_HostStagedBytes_EqualTheHeldEmulator"/>), the old emulator held <c>BF16(B)</c> and applied the 3 at runtime: two different 2^-9 roundings of
    /// every B element on a fixture whose BF16-factor shift is 40% of the effect, so the old emulator was the wrong oracle (held vs old 3.1e-1 here, against a tight bound of 2e-2). It does NOT explain the
    /// device on its own: the held BF16 emulator is 4.5e-2 from the held F16 one, but the runner measured the device's BF16 arm 1.807e-1 from its F16 arm (which matches the held F16 emulator to 1.25e-3).
    /// One fixed perturbation direction moves every arm by only ~3e-3 (<see cref="RankOne_ScaleThree_SensitivityToBaseDrift"/>), but 32 directions find one that moves the held BF16 arm by 0.16
    /// (<see cref="RankOne_ScaleThree_Seed9_IsANearTieOnItsBf16Arm"/>): seed 9 is a near-tie on that arm, so the Vulkan rank-1 test moved to a seed that survives the sweep. Also pins: a power-of-two scale makes both fold orders bit-identical (every other
    /// Vulkan case), and the held factors merged into F32 weights equal the held adapter (the merged oracle the Vulkan test now uses).
    /// </summary>
    [Fact]
    public void RankOne_ScaleThree_Bf16Factors_FoldOrder_ReproducesTheVulkanGap()
    {
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 9);
        string basePath = Write(SyntheticGemma4Gguf.BuildGemma4(cfg, Seed));
        using var plain = Kit.BuildAdapter("r1-plain", cfg, spec);
        using var oldEmu = Kit.BuildAdapter("r1-old-emu", cfg, spec with { FactorsBf16 = true });
        using var heldF16 = Kit.BuildDeviceHeldAdapter("r1-held-f16", cfg, spec);
        using var heldBf16 = Kit.BuildDeviceHeldAdapter("r1-held-bf16", cfg, spec with { FactorsBf16 = true });
        float[] none = Kit.CpuRun(basePath, null, false, Tok, Pos);
        float[] f32 = Kit.CpuRun(basePath, plain, false, Tok, Pos);
        float[] old = Kit.CpuRun(basePath, oldEmu, false, Tok, Pos);
        float[] hF16 = Kit.CpuRun(basePath, heldF16, false, Tok, Pos);
        float[] hBf16 = Kit.CpuRun(basePath, heldBf16, false, Tok, Pos);
        float[] hF16Tmp = Kit.CpuRun(basePath, heldF16, false, Tok, Pos, bf16Tmp: true);
        float[] plainTmp = Kit.CpuRun(basePath, plain, false, Tok, Pos, bf16Tmp: true);
        float[] mergedHeld = Kit.CpuRun(Write(Kit.BuildMerged(cfg, false, Seed, spec, deviceHeld: true)), null, false, Tok, Pos);

        float effect = Kit.MaxDiff(none, f32);
        float oldShift = Kit.MaxDiff(f32, old), heldVsOld = Kit.MaxDiff(hBf16, old), bf16VsF16 = Kit.MaxDiff(hBf16, hF16), f16Held = Kit.MaxDiff(hF16, f32);
        float tmpHeldShift = Kit.MaxDiff(hF16Tmp, hF16), tmpPlainVsHeld = Kit.MaxDiff(plainTmp, hF16Tmp), mergedVsHeld = Kit.MaxDiff(mergedHeld, hF16);
        // The Vulkan tight bound for this case: MergeFloor 2e-3 + 3 x base drift (7.75e-4) + 2% of the effect.
        float tight = 2e-3f + 3 * 7.75e-4f + 0.02f * effect;
        _out.WriteLine($"rank1/scale3: effect={effect:E3}; old-emulator BF16-factor shift vs F32 = {oldShift:E3} (runner printed 3.091e-1)");
        _out.WriteLine($"  held BF16(3B) vs old emulator 3*BF16(B) = {heldVsOld:E3} (runner device vs old emulator 3.539e-1; tight bound {tight:E3})");
        _out.WriteLine($"  held BF16(3B) vs held F16(3B) = {bf16VsF16:E3} (runner device BF16 vs device F16 factors 1.807e-1)");
        _out.WriteLine($"  held F16(3B) vs plain CPU adapter = {f16Held:E3} (runner device F16 vs plain CPU adapter 1.129e-2, held shift 1.046e-2)");
        _out.WriteLine($"  held F16 BF16-tmp shift = {tmpHeldShift:E3}; plain-adapter BF16 tmp vs held BF16 tmp = {tmpPlainVsHeld:E3}; held merged into F32 vs held adapter = {mergedVsHeld:E3}");

        Assert.True(effect > 0.3f);
        Assert.True(heldVsOld > tight, $"substitution: the old fold order must be distinguishable from the device's at the tight bound ({heldVsOld:E3} <= {tight:E3}), else the gate cannot see it");
        Assert.True(f16Held > 0f && f16Held < 0.05f * effect, $"the F16 held re-rounding is live and small ({f16Held:E3})");
        Assert.True(mergedVsHeld < 1e-3f, $"the held factors merged into F32 weights must equal the held adapter (accumulation order only): {mergedVsHeld:E3}");

        // Control: a power-of-two scale (alpha 16, rank 4 = 4) makes both fold orders the same values, so no other Vulkan case changes.
        var p2 = new Kit.Spec();
        using var p2Old = Kit.BuildAdapter("p2-old-emu", cfg, p2 with { FactorsBf16 = true });
        using var p2Held = Kit.BuildDeviceHeldAdapter("p2-held-bf16", cfg, p2 with { FactorsBf16 = true });
        using var p2Plain = Kit.BuildAdapter("p2-plain", cfg, p2);
        using var p2HeldF16 = Kit.BuildDeviceHeldAdapter("p2-held-f16", cfg, p2);
        float p2Bf16 = Kit.MaxDiff(Kit.CpuRun(basePath, p2Old, false, Tok, Pos), Kit.CpuRun(basePath, p2Held, false, Tok, Pos));
        float p2F16 = Kit.MaxDiff(Kit.CpuRun(basePath, p2Plain, false, Tok, Pos), Kit.CpuRun(basePath, p2HeldF16, false, Tok, Pos));
        _out.WriteLine($"power-of-two scale 4: held vs old emulator BF16 = {p2Bf16:E3}, F16 = {p2F16:E3}");
        Assert.True(p2Bf16 < 1e-5f && p2F16 < 1e-5f, $"a power-of-two scale folds exactly: {p2Bf16:E3} / {p2F16:E3}");
    }

    /// <summary>
    /// How sensitive is each rank-1 / scale-3 arm to a perturbation of the size of the device-vs-CPU base drift? Every 2-D base matrix gets a deterministic relative perturbation (1e-5..1e-3), and each arm
    /// (held F16 factors, held BF16 factors, old emulator) is compared with its unperturbed self: a pointwise device-vs-emulator gate is only meaningful when this is far below the tight bound.
    /// </summary>
    [Fact]
    public void RankOne_ScaleThree_SensitivityToBaseDrift()
    {
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 9);
        string basePath = Write(SyntheticGemma4Gguf.BuildGemma4(cfg, Seed));
        using var heldF16 = Kit.BuildDeviceHeldAdapter("s-held-f16", cfg, spec);
        using var heldBf16 = Kit.BuildDeviceHeldAdapter("s-held-bf16", cfg, spec with { FactorsBf16 = true });
        using var oldEmu = Kit.BuildAdapter("s-old", cfg, spec with { FactorsBf16 = true });
        float[] b0 = Kit.CpuRun(basePath, null, false, Tok, Pos), f0 = Kit.CpuRun(basePath, heldF16, false, Tok, Pos), h0 = Kit.CpuRun(basePath, heldBf16, false, Tok, Pos), o0 = Kit.CpuRun(basePath, oldEmu, false, Tok, Pos);
        foreach (float rel in new[] { 1e-5f, 1e-4f, 1e-3f })
        {
            uint st = 0x2545F491u;
            string pPath = Write(SyntheticGemma4Gguf.BuildTransformed(cfg, false, Seed, (name, inK, outM, w) =>
            {
                var r = (float[])w.Clone();
                for (int i = 0; i < r.Length; i++) { st = st * 1664525u + 1013904223u; r[i] *= 1f + rel * (((st >> 8) / (float)(1 << 24)) * 2f - 1f); }
                return r;
            }));
            float drift = Kit.MaxDiff(b0, Kit.CpuRun(pPath, null, false, Tok, Pos));
            float dF16 = Kit.MaxDiff(f0, Kit.CpuRun(pPath, heldF16, false, Tok, Pos)), dBf16 = Kit.MaxDiff(h0, Kit.CpuRun(pPath, heldBf16, false, Tok, Pos)), dOld = Kit.MaxDiff(o0, Kit.CpuRun(pPath, oldEmu, false, Tok, Pos));
            _out.WriteLine($"weights x (1 +- {rel:E0}): base drift={drift:E3}; held F16 moved {dF16:E3}; held BF16 moved {dBf16:E3}; old emulator moved {dOld:E3}");
        }
        // The same drift on the delta itself (a relative perturbation of the stage-1 sum, no rounding), for the rank-1 arms and for moe-all's BF16-factor arm (runner: Vulkan vs emulator 1.130e-2 there).
        using var allBf16 = Kit.BuildAdapter("s-all-bf16", cfg, new Kit.Spec(FactorsBf16: true));
        float[] a0 = Kit.CpuRun(basePath, allBf16, false, Tok, Pos);
        foreach (float nz in new[] { 1e-6f, 1e-4f, 1e-3f })
            _out.WriteLine($"delta x (1 +- {nz:E0}): held F16 moved {Kit.MaxDiff(f0, Kit.CpuRun(basePath, heldF16, false, Tok, Pos, stage1Noise: nz)):E3}; held BF16 moved {Kit.MaxDiff(h0, Kit.CpuRun(basePath, heldBf16, false, Tok, Pos, stage1Noise: nz)):E3}; "
                + $"old emulator moved {Kit.MaxDiff(o0, Kit.CpuRun(basePath, oldEmu, false, Tok, Pos, stage1Noise: nz)):E3}; moe-all BF16 factors moved {Kit.MaxDiff(a0, Kit.CpuRun(basePath, allBf16, false, Tok, Pos, stage1Noise: nz)):E3}");
    }

    /// <summary>
    /// The largest move of each arm the Vulkan rank-1 test compares (plain adapter, device-held F16 factors, device-held BF16 factors, held F16 + BF16 tmp) over 32 perturbation directions of every base matrix
    /// at <paramref name="rel"/> relative (base drift of the order of the Vulkan-vs-CPU drift, 7.75e-4) and of the delta (stage-1 sum). A fixture whose arm moves far under SOME direction sits near a tie
    /// (an expert flip / softmax near-tie): a device realises one direction, the CPU none, so a pointwise device-vs-CPU gate on that arm measures the tie, not the kernel.
    /// </summary>
    private (float Drift, float Plain, float F16, float Bf16, float Tmp, float DeltaF16, float DeltaBf16) DriftSweep(SyntheticGemma4Config cfg, Kit.Spec spec, float rel)
    {
        string basePath = Write(spec.Grid ? Kit.GridBase(cfg, false, Seed) : SyntheticGemma4Gguf.BuildGemma4(cfg, Seed));
        using var plain = Kit.BuildAdapter("sw-plain", cfg, spec);
        using var heldF16 = Kit.BuildDeviceHeldAdapter("sw-held-f16", cfg, spec);
        using var heldBf16 = Kit.BuildDeviceHeldAdapter("sw-held-bf16", cfg, spec with { FactorsBf16 = true });
        float[] n0 = Kit.CpuRun(basePath, null, false, Tok, Pos), p0 = Kit.CpuRun(basePath, plain, false, Tok, Pos), f0 = Kit.CpuRun(basePath, heldF16, false, Tok, Pos);
        float[] h0 = Kit.CpuRun(basePath, heldBf16, false, Tok, Pos), t0 = Kit.CpuRun(basePath, heldF16, false, Tok, Pos, bf16Tmp: true);
        float drift = 0, mp = 0, mf = 0, mb = 0, mt = 0, df = 0, db = 0;
        for (uint seed = 1; seed <= 32; seed++)
        {
            uint ns = seed * 2654435761u, st = ns;
            string pPath = Write(SyntheticGemma4Gguf.BuildTransformed(cfg, false, Seed, (name, inK, outM, w) =>
            {
                var r = spec.Grid ? Kit.OnGrid(w) : (float[])w.Clone();
                for (int i = 0; i < r.Length; i++) { st = st * 1664525u + 1013904223u; r[i] *= 1f + rel * (((st >> 8) / (float)(1 << 24)) * 2f - 1f); }
                return r;
            }));
            drift = Math.Max(drift, Kit.MaxDiff(n0, Kit.CpuRun(pPath, null, false, Tok, Pos)));
            mp = Math.Max(mp, Kit.MaxDiff(p0, Kit.CpuRun(pPath, plain, false, Tok, Pos)));
            mf = Math.Max(mf, Kit.MaxDiff(f0, Kit.CpuRun(pPath, heldF16, false, Tok, Pos)));
            mb = Math.Max(mb, Kit.MaxDiff(h0, Kit.CpuRun(pPath, heldBf16, false, Tok, Pos)));
            mt = Math.Max(mt, Kit.MaxDiff(t0, Kit.CpuRun(pPath, heldF16, false, Tok, Pos, bf16Tmp: true)));
            df = Math.Max(df, Kit.MaxDiff(f0, Kit.CpuRun(basePath, heldF16, false, Tok, Pos, stage1Noise: rel, noiseSeed: ns)));
            db = Math.Max(db, Kit.MaxDiff(h0, Kit.CpuRun(basePath, heldBf16, false, Tok, Pos, stage1Noise: rel, noiseSeed: ns)));
            File.Delete(pPath);
        }
        _out.WriteLine($"seed {spec.Seed}{(spec.Grid ? " (exact grid)" : "")}, {rel:E0} relative x 32 directions: max base drift {drift:E3}; max move on the weights: plain {mp:E3}, held F16 {mf:E3}, held BF16 {mb:E3}, held F16 + BF16 tmp {mt:E3}; "
            + $"on the delta: held F16 {df:E3}, held BF16 {db:E3}");
        return (drift, mp, mf, mb, mt, df, db);
    }

    /// <summary>
    /// The a57ab71b rank-1 fixture (adapter seed 9) is a NEAR-TIE on its BF16-factor arm: some drift-sized perturbation directions move the held-BF16 output by ~0.16 (the device's unexplained BF16-arm gap
    /// was >= 0.13), while one fixed direction moved it 3e-3. That is why the device and the held emulator disagreed; the Vulkan rank-1 test now uses a seed that survives the sweep
    /// (<see cref="RankOne_ScaleThree_Seed15_SurvivesTheDriftSweep"/>). Pinned so the explanation cannot silently go stale.
    /// </summary>
    [Fact]
    public void RankOne_ScaleThree_Seed9_IsANearTieOnItsBf16Arm()
    {
        var r = DriftSweep(Kit.MoeCfg, new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 9), 3e-4f);
        Assert.True(r.Bf16 > 0.1f, $"seed 9's held-BF16 arm is expected to jump under some drift direction ({r.Bf16:E3})");
    }

    /// <summary>
    /// The rank-1 / scale-3 fixture the Vulkan test uses (adapter seed 15, chosen from 16 seeds as the one whose four arms all survive): under 32 drift directions at 3e-4 relative (base drift several times
    /// the device's) no arm moves by more than 1e-2, so a tight pointwise device-vs-CPU gate on each arm measures the kernel. The exact-grid variant (seed 9 on the grid) is swept too.
    /// </summary>
    [Fact]
    public void RankOne_ScaleThree_Seed15_SurvivesTheDriftSweep()
    {
        var r = DriftSweep(Kit.MoeCfg, new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 15), 3e-4f);
        Assert.True(Math.Max(Math.Max(r.Plain, r.F16), Math.Max(r.Bf16, r.Tmp)) < 1e-2f, "every arm of the seed-15 rank-1 fixture must survive drift-sized perturbations");
        Assert.True(Math.Max(r.DeltaF16, r.DeltaBf16) < 1e-2f);
        var g = DriftSweep(Kit.MoeCfg, new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 9, Grid: true), 3e-4f);
        Assert.True(Math.Max(g.Plain, g.F16) < 1e-2f, "the exact-grid rank-1 fixture must survive drift-sized perturbations");
    }

    /// <summary>The held-BF16-values host adapter of the Vulkan kernel-format A/B on seed 9: every value is exact in F16 and in BF16 (so both formats hold identical bits), and it is the held-BF16 model up to the flushed subnormals.</summary>
    [Fact]
    public unsafe void HeldBf16ValuesAdapter_IsExactInBothFormats()
    {
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 9);
        using var vals = Kit.BuildHeldBf16ValuesAdapter("hv", cfg, spec);
        int n = 0;
        foreach (var (layer, proj, _, w) in vals.EnumerateWeights()!)
        {
            foreach (var (h, len) in new[] { (w.BHandle, spec.Rank * w.InputDim), (w.AHandle, w.OutputDim * spec.Rank) })
            {
                var v = new ReadOnlySpan<float>((void*)h, len);
                foreach (float x in v) { Assert.Equal(x, (float)(Half)x); Assert.Equal(x, Kit.Bf16(x)); n++; }
            }
        }
        string basePath = Write(SyntheticGemma4Gguf.BuildGemma4(cfg, Seed));
        using var held = Kit.BuildDeviceHeldAdapter("hb", cfg, spec with { FactorsBf16 = true });
        float d = Kit.MaxDiff(Kit.CpuRun(basePath, vals, false, Tok, Pos), Kit.CpuRun(basePath, held, false, Tok, Pos));
        _out.WriteLine($"{n} values exact in F16 and BF16; flushed-subnormal adapter vs held BF16 adapter {d:E3}");
        Assert.True(n > 1000);
        Assert.True(d < 1e-3f, $"flushing the F16 subnormals must not change the model: {d:E3}");
    }

    /// <summary>
    /// The host half of the Vulkan 16-bit upload, bit for bit: the bytes <c>VulkanLoraAdapter.UploadOne</c> stages for the rank-1 / scale-3 adapter (scale folded into B by <c>DequantAndScale</c>, then
    /// <c>Narrow</c>) equal <see cref="Kit.DeviceHeldFactors"/> for F16 and BF16 on every site. So the device holds exactly what the held emulator assumes, and any device-vs-held-emulator gap is device-side.
    /// </summary>
    [Fact]
    public unsafe void RankOne_ScaleThree_HostStagedBytes_EqualTheHeldEmulator()
    {
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 9);
        float scale = spec.Alpha / spec.Rank;
        int sites = 0;
        foreach (var fmt in new[] { DotLLM.Vulkan.VulkanLoraAdapter.FactorFormat.F16, DotLLM.Vulkan.VulkanLoraAdapter.FactorFormat.BF16 })
        {
            bool bf16 = fmt == DotLLM.Vulkan.VulkanLoraAdapter.FactorFormat.BF16;
            foreach (var (layer, proj) in Kit.Sites(cfg, spec))
            {
                var (a, b) = Kit.Factors(cfg, spec, layer, proj);   // the host adapter's F32 (F16-exact) values
                var (ha, hb) = Kit.DeviceHeldFactors(cfg, spec with { FactorsBf16 = bf16 }, layer, proj);
                var (inDim, _) = Kit.Dims(cfg, layer, proj);
                var scaled = new float[b.Length];
                fixed (float* bp = b) DotLLM.Vulkan.VulkanLoraAdapter.DequantAndScale(bp, LoraWeightDType.F32, inDim, spec.Rank, scale, scaled);
                ushort[] bBits = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(DotLLM.Vulkan.VulkanLoraAdapter.Narrow(scaled, fmt)).ToArray();
                ushort[] aBits = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(DotLLM.Vulkan.VulkanLoraAdapter.Narrow(a, fmt)).ToArray();
                for (int i = 0; i < hb.Length; i++)
                    Assert.Equal(BitConverter.SingleToUInt32Bits(hb[i]), Widen(bBits[i], bf16));
                for (int i = 0; i < ha.Length; i++)
                    Assert.Equal(BitConverter.SingleToUInt32Bits(ha[i]), Widen(aBits[i], bf16));
                sites++;
            }
        }
        _out.WriteLine($"{sites} (site, format) pairs: staged B / A bits == held emulator bits");
        Assert.True(sites > 40);

        static uint Widen(ushort h, bool bf16) => bf16 ? (uint)h << 16 : BitConverter.SingleToUInt32Bits((float)BitConverter.UInt16BitsToHalf(h));
    }

    /// <summary>
    /// The exact-grid rank-1 / scale-3 fixture of the Vulkan kernel-format A/B (<c>Gemma4Moe_RankOne_ScaleThree_ExactGrid_Bf16EqualsF16</c>): base weights on 2^-9, A on 2^-3, B on 2^-6, so 3B is a
    /// multiple of 3/64 below 39/64 and every factor is exact in F16 AND BF16. Pins on the CPU that both fold orders and both formats hold the same values (so a device BF16 arm must equal its F16 arm), that
    /// the held factors merged into F32 weights equal the adapter, and that the adapter still moves the logits enough for the comparison to fail.
    /// </summary>
    [Fact]
    public void RankOne_ScaleThree_ExactGrid_EveryFormatHoldsTheSameValues()
    {
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(Rank: 1, Alpha: 3f, Seed: 9, Grid: true);
        string basePath = Write(Kit.GridBase(cfg, false, Seed));
        using var plain = Kit.BuildAdapter("g-plain", cfg, spec);
        using var oldEmu = Kit.BuildAdapter("g-old", cfg, spec with { FactorsBf16 = true });
        using var hF16 = Kit.BuildDeviceHeldAdapter("g-hf16", cfg, spec);
        using var hBf16 = Kit.BuildDeviceHeldAdapter("g-hbf16", cfg, spec with { FactorsBf16 = true });
        float[] none = Kit.CpuRun(basePath, null, false, Tok, Pos), f32 = Kit.CpuRun(basePath, plain, false, Tok, Pos);
        float[] merged = Kit.CpuRun(Write(Kit.BuildMerged(cfg, false, Seed, spec)), null, false, Tok, Pos);
        float effect = Kit.MaxDiff(none, f32);
        float dOld = Kit.MaxDiff(f32, Kit.CpuRun(basePath, oldEmu, false, Tok, Pos)), dF16 = Kit.MaxDiff(f32, Kit.CpuRun(basePath, hF16, false, Tok, Pos)), dBf16 = Kit.MaxDiff(f32, Kit.CpuRun(basePath, hBf16, false, Tok, Pos));
        _out.WriteLine($"exact-grid rank1/scale3: effect={effect:E3}; plain vs old BF16 emulator {dOld:E3}, vs held F16 {dF16:E3}, vs held BF16 {dBf16:E3}; vs merged {Kit.MaxDiff(f32, merged):E3}");
        Assert.True(effect > 0.3f, $"the grid adapter must move the logits (effect {effect:E3})");
        foreach (var (layer, proj) in Kit.Sites(cfg, spec))
        {
            var (a, b) = Kit.Factors(cfg, spec, layer, proj);
            var (ha, hb) = Kit.DeviceHeldFactors(cfg, spec with { FactorsBf16 = true }, layer, proj);
            var (fa, fb) = Kit.DeviceHeldFactors(cfg, spec, layer, proj);
            for (int i = 0; i < b.Length; i++) { Assert.Equal(3f * b[i], hb[i]); Assert.Equal(hb[i], fb[i]); }
            for (int i = 0; i < a.Length; i++) { Assert.Equal(a[i], ha[i]); Assert.Equal(ha[i], fa[i]); }
        }
        Assert.True(dOld < 1e-5f && dF16 < 1e-5f && dBf16 < 1e-5f, "every format and fold order holds the plain values on the grid");
        Assert.True(Kit.MaxDiff(f32, merged) < 1e-3f);
    }

    [Fact]
    public void DensePleSharedKv_AllSites() => Predict(Kit.DenseCfg, new Kit.Spec(), "dense-ple", expectBigAttentionShift: true);
}
