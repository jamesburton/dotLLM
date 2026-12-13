using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Runtime LoRA with a DIFFERENT rank and scale at every site (PEFT <c>rank_pattern</c> / <c>alpha_pattern</c> / rsLoRA; #2172) on the CPU Qwen3.5 / 3.6 MoE hybrid: GDN, attention, the shared
/// expert and every routed expert, against the independent merged-weights oracle (<see cref="Qwen3MoeHybridLoraFixture.Merge"/> adds <c>ScaleFor * A * B</c> at each site's own rank).
/// The same site layout is the oracle for the CUDA and Vulkan mixed-rank classes (<c>CudaQwen3MoeHybridMixedRankLoraTests</c>, <c>VulkanQwen3MoeHybridMixedRankLoraTests</c>).
/// </summary>
public sealed unsafe class Qwen3MoeHybridMixedRankLoraTests
{
    private const float ParityTol = 1e-4f, EffectMin = 2e-3f;
    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

    /// <summary>The adapter-level rank (the maximum site rank) and its default scale; every site's own rank and scale come from <see cref="PerSite"/>.</summary>
    public const int MaxRank = 5;
    public const float DefaultAlpha = MaxRank * 0.5f;

    /// <summary>Ranks 1..5 and scales 0.3..0.75 chosen by a stable hash of (layer, site), so the same site differs between layers and neighbouring sites differ.</summary>
    public static (int Rank, float Scale) PerSite(int layer, string proj)
    {
        uint h = 2166136261u;
        foreach (char c in proj) h = (h ^ c) * 16777619u;
        h = (h ^ (uint)layer) * 16777619u;
        return (1 + (int)(h % MaxRank), 0.3f + 0.15f * ((h >> 8) % 4));
    }

    private static float[] Run(Fx fx, ILoraAdapter? adapter, bool decode)
    {
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);
        using var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] last = Copy(p);
        if (!decode) return last;
        using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter);
        return last.Concat(Copy(d)).ToArray();
    }

    private static float[] Copy(ITensor t)
    {
        int n = checked(t.Shape[0] * t.Shape[1]);
        var a = new float[n];
        new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(a);
        return a;
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (!float.IsFinite(d)) return float.PositiveInfinity;
            m = MathF.Max(m, d);
        }
        return m;
    }

    private static LoraAdapter Build(IEnumerable<(int Layer, string Proj)> sites)
        => Fx.BuildAdapter("mixed", sites, MaxRank, DefaultAlpha, amplitude: 0.1f, perSite: PerSite);

    [Fact]
    public void TheFixtureAdapter_ReallyMixesRanksAndScales()
    {
        using var adapter = Build(Fx.AllSites(withExperts: true));
        var ranks = new HashSet<int>(); var scales = new HashSet<float>();
        ILoraAdapter view = adapter;
        foreach (var (_, _, _, w) in adapter.EnumerateWeights()!) { ranks.Add(view.RankFor(in w)); scales.Add(view.ScaleFor(in w)); }
        Assert.True(ranks.Count >= 4 && scales.Count >= 3, $"ranks {string.Join(",", ranks)} scales {string.Join(",", scales)}");
        Assert.Equal(MaxRank, ranks.Max());
        Assert.Equal(MaxRank, adapter.Rank);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AllSites_MatchMergedWeights(bool decode)
    {
        using var adapter = Build(Fx.AllSites(withExperts: true));
        float[] baseLogits, merged, adapted;
        using (var fx = Fx.Build(5)) baseLogits = Run(fx, null, decode);
        using (var fx = Fx.Build(5)) { fx.Merge(adapter); merged = Run(fx, null, decode); }
        using (var fx = Fx.Build(5)) adapted = Run(fx, adapter, decode);
        float effect = MaxDiff(baseLogits, merged);
        Assert.True(effect > EffectMin, $"the adapter barely moves the logits ({effect:E3})");
        Assert.True(MaxDiff(merged, adapted) < ParityTol, $"runtime vs merged {MaxDiff(merged, adapted):E3} (effect {effect:E3})");
    }

    [Fact]
    public void BlendWeight_MultipliesEverySitesOwnScale()
    {
        using var adapter = Build(Fx.AllSites(withExperts: true));
        var view = new ScaledLoraAdapter(adapter, 0.5f);
        float[] baseLogits, merged, adapted;
        using (var fx = Fx.Build(5)) baseLogits = Run(fx, null, false);
        using (var fx = Fx.Build(5)) { fx.Merge(view); merged = Run(fx, null, false); }
        using (var fx = Fx.Build(5)) adapted = Run(fx, view, false);
        Assert.True(MaxDiff(baseLogits, merged) > EffectMin);
        Assert.True(MaxDiff(merged, adapted) < ParityTol, $"weighted runtime vs merged {MaxDiff(merged, adapted):E3}");
    }

    [Theory]
    [InlineData("in_proj_qkv")] [InlineData("in_proj_z")] [InlineData("in_proj_a")] [InlineData("in_proj_b")] [InlineData("out_proj")]
    [InlineData("mlp.shared_expert.gate_proj")] [InlineData("mlp.shared_expert.down_proj")]
    public void SingleSite_OnTheGdnLayers_MatchesMergedWeights(string site)
    {
        using var adapter = Build([(0, site), (1, site)]);
        float[] baseLogits, merged, adapted;
        using (var fx = Fx.Build(5)) baseLogits = Run(fx, null, false);
        using (var fx = Fx.Build(5)) { fx.Merge(adapter); merged = Run(fx, null, false); }
        using (var fx = Fx.Build(5)) adapted = Run(fx, adapter, false);
        Assert.True(MaxDiff(baseLogits, merged) > EffectMin, $"'{site}' barely moves the logits");
        Assert.True(MaxDiff(merged, adapted) < ParityTol, $"'{site}' runtime vs merged {MaxDiff(merged, adapted):E3}");
    }
}
