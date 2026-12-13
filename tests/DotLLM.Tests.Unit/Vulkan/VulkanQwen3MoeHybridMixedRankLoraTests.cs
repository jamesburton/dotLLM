using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;
using Mixed = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridMixedRankLoraTests;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Vulkan mirror of <c>Qwen3MoeHybridMixedRankLoraTests</c> (#2172): every site at its own rank (1..5) and scale. The uploader folds each site's own scale into <c>B</c> and the fused delta
/// kernels take the site's rank; the packed routed-expert banks (one buffer pair per layer and projection) zero-pad a slot whose rank is below the group maximum inside that private layout. Two
/// oracles as in <c>VulkanQwen3MoeHybridNonExpertLoraTests</c>: the adapter merged into the F32 weights of an identical Vulkan model (tight) and the CPU model running the adapter (looser).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanQwen3MoeHybridMixedRankLoraTests
{
    private const float MergeTol = 2e-3f, EffectFrac = 0.01f, CpuTol = 8e-3f, EffectMin = 4e-3f;
    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

    private static T WithResidentMoe<T>(Func<T> body)
    {
        string? old = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_RESIDENT");
        Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_RESIDENT", "1");
        try { return body(); }
        finally { Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_RESIDENT", old); }
    }

    private static float[] CopyAll(ITensor t)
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

    private static float[] Gpu(Fx fx, string spv, ILoraAdapter? adapter, bool decode)
    {
        using var device = VulkanDevice.Create();
        using var m = VulkanQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(device, fx.Config, fx.Layers, fx.OutputNormWeight, fx.OutputWeightPtr, QuantizationType.F32,
            Fx.VocabSize, Fx.Hidden, fx.TokenEmbedPtr, QuantizationType.F32, spv, 0);
        using var kv = m.CreateKvCache(Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] r = CopyAll(p);
        if (decode)
        {
            using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter);
            r = r.Concat(CopyAll(d)).ToArray();
        }
        return r;
    }

    private static float[] Cpu(Fx fx, ILoraAdapter? adapter, bool decode)
    {
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);
        using var kv = new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] r = CopyAll(p);
        if (!decode) return r;
        using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter);
        return r.Concat(CopyAll(d)).ToArray();
    }

    private static float[] GpuMerged(ILoraAdapter adapter, string spv, bool decode)
    {
        using var fx = Fx.Build(5);
        fx.Merge(adapter);
        return Gpu(fx, spv, null, decode);
    }

    private static LoraAdapter Build(IEnumerable<(int Layer, string Proj)> sites)
        => Fx.BuildAdapter("mixed", sites, Mixed.MaxRank, Mixed.DefaultAlpha, amplitude: 0.1f, perSite: Mixed.PerSite);

    /// <summary>Every site, experts included (the packed banks pad lower-rank slots), at its own rank and scale: prefill, and prefill + a decode step.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void AllSites_MixedRankAndScale_MatchMergedWeightsAndCpu(bool decode)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Build(Fx.AllSites(withExperts: true));
        float[] baseLogits = Gpu(fx, spv, null, decode);
        float[] merged = GpuMerged(adapter, spv, decode);
        float[] adapted = Gpu(fx, spv, adapter, decode);
        float effect = MaxDiff(baseLogits, merged);
        Assert.True(effect > EffectMin, $"the adapter barely moves the merged Vulkan logits ({effect:E2}); parity would be vacuous");
        Assert.True(MaxDiff(merged, adapted) < MergeTol + EffectFrac * effect, $"mixed-rank vs merged {MaxDiff(merged, adapted):E2} (effect {effect:E2})");
        Assert.True(MaxDiff(Cpu(fx, adapter, decode), adapted) < CpuTol + EffectFrac * effect, $"mixed-rank vs CPU {MaxDiff(Cpu(fx, adapter, decode), adapted):E2}");
    }

    /// <summary>The resident-expert fused single-token decode route (one command buffer) with mixed-rank packed experts.</summary>
    [SkippableFact]
    public void ResidentFusedDecode_MixedRankExperts_MatchMergedWeights()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Build(Fx.AllSites(withExperts: true));
        float[] baseLogits = WithResidentMoe(() => Gpu(fx, spv, null, true));
        float[] merged = WithResidentMoe(() => GpuMerged(adapter, spv, true));
        float[] adapted = WithResidentMoe(() => Gpu(fx, spv, adapter, true));
        float effect = MaxDiff(baseLogits, merged);
        Assert.True(effect > EffectMin);
        Assert.True(MaxDiff(merged, adapted) < MergeTol + EffectFrac * effect, $"resident decode vs merged {MaxDiff(merged, adapted):E2} (effect {effect:E2})");
    }

    /// <summary>A blend weight over a mixed-rank adapter multiplies every site's own scale (the upload folds it per site).</summary>
    [SkippableFact]
    public void BlendWeight_OverAMixedRankAdapter_MatchesMergedWeights()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var fx = Fx.Build(5);
        using var adapter = Build(Fx.AllSites(withExperts: true));
        var view = new ScaledLoraAdapter(adapter, 0.5f);
        float[] baseLogits = Gpu(fx, spv, null, false);
        float[] merged = GpuMerged(view, spv, false);
        float[] adapted = Gpu(fx, spv, view, false);
        float effect = MaxDiff(baseLogits, merged);
        Assert.True(effect > EffectMin);
        Assert.True(MaxDiff(merged, adapted) < MergeTol + EffectFrac * effect, $"weighted vs merged {MaxDiff(merged, adapted):E2}");
    }
}
