using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using Xunit;
using Fixture = DotLLM.Tests.Unit.Vulkan.VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture;

namespace DotLLM.Tests.Unit.Models;

/// <summary>
/// #2531 contract: a forward at <c>positions[0] == 0</c> on the model-owned recurrent state starts a new sequence even when the caller
/// supplies a (fresh) KV cache. Before the fix the hosts reset only when <c>kvCache is null</c>, so a harness giving each run a fresh cache
/// silently continued from the previous run's final GDN state (CUDA measured KL 0.6-1.4 between two identical runs). The same predicate
/// was copied across the CPU, Vulkan and CUDA hybrids; this guards the CPU copies on a synthetic fixture (the GPU copies are covered by the
/// opt-in real-model probe in the CUDA tests).
/// </summary>
public sealed unsafe class FreshKvCacheResetsRecurrentStateTests
{
    private const int Vocab = 8, KvHeads = 2, HeadDim = 64, MaxSeq = 16;
    private const QuantizationType Qt = QuantizationType.Q4_1;
    private static readonly int[] Ids = [1, 5, 2, 7, 3, 0];

    private static float[] Fwd(IModel m, int[] ids, int firstPos, SimpleKvCache kv)
    {
        using ITensor t = m.Forward(ids, Enumerable.Range(firstPos, ids.Length).ToArray(), -1, kv);
        return new ReadOnlySpan<float>((float*)t.DataPointer, (int)t.Shape.ElementCount).ToArray();
    }

    private static void AssertBits(float[] a, float[] b, string what)
    {
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b[i]), $"{what}: element {i} {a[i]} != {b[i]}");
    }

    private static double MaxDiff(float[] a, float[] b)
    {
        double m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m;
    }

    private static void Check(IModel m, int attnLayers)
    {
        SimpleKvCache Fresh() => new(attnLayers, KvHeads, HeadDim, MaxSeq);
        m.ResetSequenceState();
        float[] r1, r2;
        using (var kv = Fresh()) r1 = Fwd(m, Ids, 0, kv);
        using (var kv = Fresh()) r2 = Fwd(m, Ids, 0, kv);   // fresh cache, position 0, NO ResetSequenceState: must not inherit r1's GDN state
        AssertBits(r1, r2, "two fresh-cache runs");

        // Continuation (same cache, position > 0) must still carry the state: split run == one-shot run on the last rows.
        int cut = 3, v = Vocab;
        float[] whole = r1;
        float[] tail;
        using (var kv = Fresh())
        {
            _ = Fwd(m, Ids[..cut], 0, kv);
            tail = Fwd(m, Ids[cut..], cut, kv);
        }
        float[] wholeTail = whole[(cut * v)..];
        Assert.Equal(wholeTail.Length, tail.Length);
        Assert.True(MaxDiff(wholeTail, tail) < 2e-3, $"continuation lost state: {MaxDiff(wholeTail, tail)}");

        // And the discriminator for the continuation arm: the same tail computed from zero state must differ, or the arm proves nothing.
        float[] noState;
        using (var kv = Fresh()) { m.ResetSequenceState(); noState = Fwd(m, Ids[cut..], 0, kv); }
        Assert.True(MaxDiff(wholeTail, noState) > 1e-3, "fixture cannot distinguish carried state from zero state");
    }

    [Fact]
    public void MoeHybrid_FreshCachePositionZero_StartsFromZeroRecurrentState()
    {
        using var fx = Fixture.Build(1717, Qt);
        int d = fx.MoeConfig.HiddenSize;
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(
            fx.MoeConfig, fx.MoeLayers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32, fx.OutputWeightPtr, Qt, Vocab, d);
        Check(m, m.AttentionLayerCount);
    }

    [Fact]
    public void DenseHybrid_FreshCachePositionZero_StartsFromZeroRecurrentState()
    {
        using var fx = Fixture.Build(1717, Qt);
        using var m = Qwen3HybridDenseTransformerModel.BuildFromPrebuiltWeights(
            fx.DenseConfig, fx.DenseLayers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, Qt, Vocab, fx.DenseConfig.HiddenSize);
        Check(m, m.AttentionLayerCount);
    }
}
