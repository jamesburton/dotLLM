using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Fixture = DotLLM.Tests.Unit.Vulkan.VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Adapter switching on the Vulkan Qwen3.5 dense hybrid (Bonsai) with a synthetic fixture (#2131): the 2-layer (one Gated-DeltaNet layer, one full-attention layer, dense SwiGLU FFN) model of
/// <see cref="VulkanHybridLegacyQuantForwardTests"/> with Q4_0 projections, so no Bonsai / Tev GGUF is needed. The fused delta kernels' descriptor caches never evict (an overflow throws
/// mid-forward), so #2129 resets them whenever a different adapter becomes active (<c>_loraCachesFor</c>). A, then B, then A on ONE model must give each adapter's fresh-model output and leave
/// only the active adapter's descriptor sets: B (fewer sites, a larger rank so the stage-1 tmp does not regrow) differs from A in set count, so "A's sets are not kept next to B's" is observable.
/// Only the SECOND A run discriminates the switch reset from the reset an upload or tmp growth already forces.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanQwen3HybridDenseLoraAdapterSwitchTests
{
    private const int Hidden = 256, Vocab = 8, MaxSeqLen = 16;
    private static readonly int[] Tok = [3, 1, 4], Pos = [0, 1, 2];

    private static float Hash(int seed, long i) => MathF.Sin(0.61803398875f * (i + 1) + seed * 0.37f);

    /// <summary>Every site of the fixture's two layers (dims read off the layer weights), or only those of <paramref name="onlyLayer"/>.</summary>
    private static LoraAdapter BuildAdapter(string name, Fixture fx, int rank, float alpha, int seed, int? onlyLayer)
    {
        var adapter = new LoraAdapter(name, rank, alpha, ["fixture"]);
        void Add(int layer, string proj, int inD, int outD)
        {
            if (onlyLayer is int l && l != layer) return;
            nint b = LoraAdapter.AllocAligned((long)rank * inD), a = LoraAdapter.AllocAligned((long)outD * rank);
            int s = seed + layer * 1009 + proj.Length * 31 + proj[0];
            for (long i = 0; i < (long)rank * inD; i++) ((float*)b)[i] = (float)(Half)(0.1f * Hash(s, i));
            for (long i = 0; i < (long)outD * rank; i++) ((float*)a)[i] = (float)(Half)(0.1f * Hash(s + 17, i));
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(AHandle: a, BHandle: b, InputDim: inD, OutputDim: outD));
        }
        for (int l = 0; l < fx.DenseLayers.Length; l++)
        {
            var lw = fx.DenseLayers[l];
            if (lw.Gdn is { } g)
            {
                Add(l, "in_proj_qkv", g.QkvInputDim, g.QkvOutputDim); Add(l, "in_proj_z", g.GateInputDim, g.GateOutputDim);
                Add(l, "in_proj_a", g.AlphaInputDim, g.AlphaOutputDim); Add(l, "in_proj_b", g.BetaInputDim, g.BetaOutputDim);
                Add(l, "out_proj", g.OutInputDim, g.OutOutputDim);
            }
            if (lw.FullAttn is { } a)
            {
                Add(l, "q_proj", a.QInputDim, a.QOutputDim); Add(l, "k_proj", a.KInputDim, a.KOutputDim);
                Add(l, "v_proj", a.VInputDim, a.VOutputDim); Add(l, "o_proj", a.OInputDim, a.OOutputDim);
            }
            Add(l, "gate_proj", lw.GateInputDim, lw.GateOutputDim); Add(l, "up_proj", lw.UpInputDim, lw.UpOutputDim); Add(l, "down_proj", lw.DownInputDim, lw.DownOutputDim);
        }
        return adapter;
    }

    private static float[] Copy(ITensor t)
    {
        int n = checked((int)t.Shape.ElementCount);
        var f = new float[n];
        new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(f);
        return f;
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); }
        return m;
    }

    private static VulkanQwen3HybridDenseTransformerModel Build(Fixture fx, VulkanDevice device, string spv)
        => VulkanQwen3HybridDenseTransformerModel.BuildFromPrebuiltWeights(device, fx.DenseConfig, fx.DenseLayers, fx.OutputNormWeight, fx.OutputWeightPtr, QuantizationType.Q4_0,
            Vocab, Hidden, fx.TokenEmbedPtr, QuantizationType.F32, spv);

    private static float[] Run(VulkanQwen3HybridDenseTransformerModel m, ILoraAdapter? adapter)
    {
        using var kv = m.CreateKvCache(MaxSeqLen);
        m.ResetSequenceState();
        using ITensor t = m.Forward(Tok, Pos, -1, kv, adapter);
        return Copy(t);
    }

    /// <summary>A, B, A on one model: each equals a fresh-model run, the descriptor caches hold only the active adapter's sets after every switch, and the model counted the resets.</summary>
    [SkippableFact]
    public void AdapterSwitch_ResetsTheDeltaKernelCaches_AndEachAdapterMatchesAFreshModel()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        Skip.If(!VulkanQwen3MoeMoeUpload.Q4_0NativeEnabled, "DOTLLM_VK_Q4_0_NATIVE=0");
        using var fx = Fixture.Build(seed: 2131, QuantizationType.Q4_0);
        using var a = BuildAdapter("A", fx, rank: 2, alpha: 4f, seed: 11, onlyLayer: null);
        using var b = BuildAdapter("B", fx, rank: 3, alpha: 6f, seed: 41, onlyLayer: 0);   // fewer sites (a different number of descriptor sets), rank x seqLen >= A's: the tmp does not regrow on the second A run
        using var device = VulkanDevice.Create();
        float[] baseLogits;
        using (var m0 = Build(fx, device, spv)) baseLogits = Run(m0, null);
        float[] fa, fb; int setsA, setsB;
        using (var m = Build(fx, device, spv)) { fa = Run(m, a); setsA = m.LoraCachedSets; }
        using (var m = Build(fx, device, spv)) { fb = Run(m, b); setsB = m.LoraCachedSets; }
        Assert.NotEqual(setsA, setsB);   // "only B's sets" is observable
        Assert.True(MaxDiff(baseLogits, fa) > 1e-3f && MaxDiff(fa, fb) > 1e-3f, "the adapters must change the logits and differ from each other");

        using var model = Build(fx, device, spv);
        float[] a1 = Run(model, a); Assert.Equal(setsA, model.LoraCachedSets);
        float[] b1 = Run(model, b); Assert.Equal(setsB, model.LoraCachedSets);   // A's sets were dropped by the switch, not kept next to B's
        float[] a2 = Run(model, a); Assert.Equal(setsA, model.LoraCachedSets);   // the second A run: nothing was uploaded or regrown, so only the switch reset can give this
        Assert.Equal(2, model.LoraCacheSwitchResets);
        Assert.True(MaxDiff(a1, fa) < 1e-4f && MaxDiff(b1, fb) < 1e-4f && MaxDiff(a2, fa) < 1e-4f, "an adapter's output after a switch differs from a fresh model's");
    }
}
