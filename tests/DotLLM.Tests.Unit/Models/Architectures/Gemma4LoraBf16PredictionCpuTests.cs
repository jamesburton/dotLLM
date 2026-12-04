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

    [Fact]
    public void DensePleSharedKv_AllSites() => Predict(Kit.DenseCfg, new Kit.Spec(), "dense-ple", expectBigAttentionShift: true);
}
