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
/// <para>The rule keys on the position, not on the cache: it must fire for a fresh cache and for the same cache rewound to 0, and it must
/// NOT fire for a continuation above 0, for the forward that follows a recurrent-checkpoint restore, or for a caller-threaded state
/// (the caller owns that container). Each arm below kills a different wrong predicate; see <c>IModel.ResetSequenceState</c>.</para>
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

    /// <param name="threaded">Forward through a caller-threaded state container (with the KV cache), or null when the host has none.</param>
    private static void Check(IModel m, int attnLayers, Func<int[], int, SimpleKvCache, IRecurrentSequenceState, float[]>? threaded)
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

        // The SAME cache rewound to 0 is a new sequence too: the rule keys on the position, not on the cache object being new.
        using (var kv = Fresh())
        {
            _ = Fwd(m, Ids, 0, kv);
            kv.Rollback(0);
            AssertBits(r1, Fwd(m, Ids, 0, kv), "same cache rewound to 0");
        }

        // Checkpoint restore is preserved: restore, then forward above 0, continues the restored state, even though a position-0
        // forward on another cache (which resets the model-owned state) ran in between.
        if (m.SupportsRecurrentStateCheckpoint)
        {
            using var kv = Fresh();
            _ = Fwd(m, Ids[..cut], 0, kv);
            object cp = m.CheckpointRecurrentState()!;
            try
            {
                float[] first = Fwd(m, Ids[cut..], cut, kv);
                using (var other = Fresh()) _ = Fwd(m, [6, 4, 2], 0, other);   // an unrelated sequence start: zeroes the model-owned state
                kv.Rollback(cut);
                m.RestoreRecurrentState(cp);
                AssertBits(first, Fwd(m, Ids[cut..], cut, kv), "tail after checkpoint restore");
            }
            finally { (cp as IDisposable)?.Dispose(); }
        }

        // A caller-threaded state is the caller's: a position-0 forward that carries one (with a fresh cache) must NOT zero it.
        if (threaded is not null)
        {
            using var fresh = m.CreateSequenceState()!;
            using var used = m.CreateSequenceState()!;
            float[] zero, carried;
            using (var kv = Fresh()) zero = threaded(Ids[cut..], 0, kv, fresh);
            using (var kv = Fresh()) _ = threaded(Ids[..cut], 0, kv, used);
            using (var kv = Fresh()) carried = threaded(Ids[cut..], 0, kv, used);
            Assert.True(MaxDiff(zero, carried) > 1e-3,
                $"a position-0 forward zeroed a caller-threaded state (max |diff| vs a zero state {MaxDiff(zero, carried):G4})");
        }
    }

    private static float[] Rows(ITensor t)
    {
        using (t) return new ReadOnlySpan<float>((float*)t.DataPointer, (int)t.Shape.ElementCount).ToArray();
    }

    [Fact]
    public void MoeHybrid_FreshCachePositionZero_StartsFromZeroRecurrentState()
    {
        using var fx = Fixture.Build(1717, Qt);
        int d = fx.MoeConfig.HiddenSize;
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(
            fx.MoeConfig, fx.MoeLayers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32, fx.OutputWeightPtr, Qt, Vocab, d);
        Check(m, m.AttentionLayerCount, (ids, first, kv, st) =>
            Rows(m.Forward(ids, Enumerable.Range(first, ids.Length).ToArray(), -1, kvCache: kv, gdnState: (IGdnState)st)));
    }

    [Fact]
    public void DenseHybrid_FreshCachePositionZero_StartsFromZeroRecurrentState()
    {
        using var fx = Fixture.Build(1717, Qt);
        using var m = Qwen3HybridDenseTransformerModel.BuildFromPrebuiltWeights(
            fx.DenseConfig, fx.DenseLayers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, Qt, Vocab, fx.DenseConfig.HiddenSize);
        Check(m, m.AttentionLayerCount, (ids, first, kv, st) =>
            Rows(m.Forward(ids, Enumerable.Range(first, ids.Length).ToArray(), -1, kvCache: kv, gdnState: (IGdnState)st)));
    }
}
