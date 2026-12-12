using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;
using Kit = DotLLM.Tests.Unit.Models.Architectures.Gemma4LoraKit;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// The oracle behind the GPU Gemma 4 LoRA tests (#2159), pinned on the CPU model: the adapter applied at runtime equals the same adapter MERGED into the F32 weights of an otherwise
/// identical checkpoint (<see cref="Kit.BuildMerged"/>), on the non-square two-layers-of-each-kind fixtures (MoE-shaped 8 layers, sliding 0,1,2,4,5,6 and global 3,7; dense-PLE
/// shared-KV; DiffusionGemma with a Hybrid mask). If this oracle were wrong (a mis-mapped tensor, a delta on the wrong side of the V-from-K copy) the GPU comparison would be meaningless,
/// so each arm also shows a deliberately wrong merge differs. Bound: a fixed floor plus a fraction of the adapter's effect (the logit movement it causes).
/// </summary>
public sealed class Gemma4LoraMergeCpuTests : IDisposable
{
    private const float Floor = 1e-4f, EffectFrac = 0.002f, MutantFrac = 0.05f;
    private static readonly int[] Tok = [2, 5, 9, 13, 20, 21, 33, 40, 51, 60, 61], Pos = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];   // 11 > the sliding window (8)
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-g4lora-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;

    public Gemma4LoraMergeCpuTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ } }

    private string Write(byte[] bytes) { string p = Path.Combine(_dir, $"{Guid.NewGuid():N}.gguf"); File.WriteAllBytes(p, bytes); return p; }

    private static float[] Run(string path, ILoraAdapter? adapter, bool diffusion)
    {
        var (model, gguf, _) = ModelLoader.LoadFromGguf(path, ThreadingConfig.SingleThreaded);
        using (gguf) using (model)
        {
            if (!diffusion)
            {
                using ITensor t = model.Forward(Tok, Pos, -1, null, adapter, AttentionMaskSpec.Causal);
                return Kit.Flat(t);
            }
            model.SetDiffusionSelfCond(ReadOnlySpan<float>.Empty, 0, scUse: 0f);
            using ITensor d = model.Forward(Tok, Pos, -1, null, adapter, AttentionMaskSpec.Hybrid(5));
            return Kit.Flat(d);
        }
    }

    private void Check(SyntheticGemma4Config cfg, bool diffusion, Kit.Spec spec, string what)
    {
        const uint Seed = 0xC0FFEEu;
        string basePath = Write(diffusion ? SyntheticGemma4Gguf.BuildDiffusionGemma(cfg, Seed) : SyntheticGemma4Gguf.BuildGemma4(cfg, Seed));
        string mergedPath = Write(Kit.BuildMerged(cfg, diffusion, Seed, spec));
        using var adapter = Kit.BuildAdapter("g4-" + what, cfg, spec);
        float[] baseLogits = Run(basePath, null, diffusion);
        float[] adapted = Run(basePath, adapter, diffusion);
        float[] merged = Run(mergedPath, null, diffusion);

        float effect = Kit.MaxDiff(baseLogits, adapted), err = Kit.MaxDiff(adapted, merged);
        _out.WriteLine($"{what}: effect={effect:E3}  runtime-vs-merged={err:E3}  bound={Floor + EffectFrac * effect:E3}");
        Assert.True(effect > 0.5f, $"{what}: the adapter must visibly move the logits (effect {effect:E3}), else this oracle cannot fail");
        Assert.True(err <= Floor + EffectFrac * effect, $"{what}: runtime adapter vs merged weights differ by {err:E3} (effect {effect:E3})");

        // The oracle must be able to fail: a merge with the scale dropped (alpha 8 instead of 16) and a merge of another seed's factors are each far from the runtime result.
        string wrongScale = Write(Kit.BuildMerged(cfg, diffusion, Seed, spec with { Alpha = spec.Alpha / 2 }));
        string wrongSeed = Write(Kit.BuildMerged(cfg, diffusion, Seed, spec with { Seed = spec.Seed + 1 }));
        Assert.True(Kit.MaxDiff(adapted, Run(wrongScale, null, diffusion)) > MutantFrac * effect, $"{what}: a merge with the wrong scale was not detected");
        Assert.True(Kit.MaxDiff(adapted, Run(wrongSeed, null, diffusion)) > MutantFrac * effect, $"{what}: a merge of other factors was not detected");
    }

    [Fact]
    public void Moe_AllSites_RuntimeEqualsMerged() => Check(Kit.MoeCfg, diffusion: false, new Kit.Spec(), "moe-all");

    [Fact]
    public void Moe_AttentionOnly_RuntimeEqualsMerged() => Check(Kit.MoeCfg, diffusion: false, new Kit.Spec(Ffn: false), "moe-attn");

    [Fact]
    public void Moe_DenseFfnOnly_RuntimeEqualsMerged() => Check(Kit.MoeCfg, diffusion: false, new Kit.Spec(Attention: false), "moe-ffn");

    [Fact]
    public void Moe_RankAboveTheFusedCap_RuntimeEqualsMerged() => Check(Kit.MoeCfg, diffusion: false, new Kit.Spec(Rank: 40, Alpha: 40f, Layers: [0, 3]), "moe-rank40");

    [Fact]
    public void DensePleSharedKv_AllSites_RuntimeEqualsMerged() => Check(Kit.DenseCfg, diffusion: false, new Kit.Spec(), "dense-ple");

    [Fact]
    public void DiffusionGemma_HybridMask_RuntimeEqualsMerged() => Check(Kit.MoeCfg, diffusion: true, new Kit.Spec(), "diffusion");

    /// <summary>
    /// A k_proj delta on a V-less global layer: the runtime adapter leaves V as the RAW K projection (the base-model semantics: V is copied before the delta), whereas weights merged into
    /// attn_k feed the delta into V as well. They must DIFFER, which is why the merged oracle excludes that one site; the GPU models must reproduce the runtime (CPU) result, not the merge.
    /// </summary>
    [Fact]
    public void KOnAVLessLayer_RuntimeKeepsVAsTheRawK_AndDiffersFromAMerge()
    {
        var cfg = Kit.MoeCfg;
        var spec = new Kit.Spec(KOnVLessLayers: true, Attention: true, Ffn: false, Layers: [3, 7]);
        const uint Seed = 0xC0FFEEu;
        string basePath = Write(SyntheticGemma4Gguf.BuildGemma4(cfg, Seed));
        string mergedPath = Write(Kit.BuildMerged(cfg, false, Seed, spec));
        using var adapter = Kit.BuildAdapter("g4-kvless", cfg, spec);
        float effect = Kit.MaxDiff(Run(basePath, null, false), Run(basePath, adapter, false));
        float diff = Kit.MaxDiff(Run(basePath, adapter, false), Run(mergedPath, null, false));
        _out.WriteLine($"k on V-less layers: effect={effect:E3} runtime-vs-merged={diff:E3}");
        Assert.True(diff > MutantFrac * effect, "the runtime adapter and the merged weights should differ when k_proj is adapted on a V-less layer");
    }
}
