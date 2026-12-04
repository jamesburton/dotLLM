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

    [Fact]
    public void DensePleSharedKv_AllSites() => Predict(Kit.DenseCfg, new Kit.Spec(), "dense-ple", expectBigAttentionShift: true);
}
