using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Lfm2Moe;
using DotLLM.Tests.Unit.Models.Lfm3;
using Xunit;
using Xunit.Abstractions;
using Fixture = DotLLM.Tests.Unit.Vulkan.VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture;

namespace DotLLM.Tests.Unit.Models;

/// <summary>
/// #2531 contract: a forward at <c>positions[0] == 0</c> on the model-owned recurrent state starts a new sequence even when the caller
/// supplies a (fresh) KV cache. Before the fix the hosts reset only when <c>kvCache is null</c>, so a harness giving each run a fresh cache
/// silently continued from the previous run's final GDN state (CUDA measured KL 0.6-1.4 between two identical runs). The same predicate
/// was copied across the CPU, Vulkan and CUDA hybrids; this guards every CPU copy that has a synthetic fixture: Qwen3MoeHybrid,
/// Qwen3HybridDense, Lfm2Moe, Lfm3, the CPU Clover block preview, and (in <c>NemotronHTransformerModelRecurrentBatchTests</c>, whose fixture is private to
/// the Nemotron-H suite) NemotronH. The GPU copies are covered by the opt-in real-model probe in the CUDA tests.
/// <para>The rule keys on the position, not on the cache: it must fire for a fresh cache and for the same cache rewound to 0, and it must
/// NOT fire for a continuation above 0, for the forward that follows a recurrent-checkpoint restore, or for a caller-threaded state
/// (the caller owns that container). Each arm below kills a different wrong predicate; see <c>IModel.ResetSequenceState</c>.</para>
/// </summary>
public sealed unsafe class FreshKvCacheResetsRecurrentStateTests(ITestOutputHelper output)
{
    /// <summary>Two runs that must agree (a split continuation against the one-shot run) agree to this. Measured: exactly 0 on all six hosts.</summary>
    internal const double SameStateTolerance = 1e-4;

    /// <summary>
    /// Two runs that must NOT agree (carried state against zero state) differ by at least this: 50x <see cref="SameStateTolerance"/>, so no
    /// wrong state can satisfy both bounds (#2539 review: the old pair was &lt; 2e-3 and &gt; 1e-3, which overlapped). Measured effects,
    /// written to the test output on every run: Qwen3 dense 1.6 / 1.2 (threaded), Qwen3 MoE 1.0 / 1.1, Lfm3 1.9 / 1.7, Lfm2Moe 0.21 / 0.0105,
    /// NemotronH 0.082, Clover preview 0.074. The floor sits under the weakest fixture (Lfm2's 8-wide, conv-only threaded arm).
    /// </summary>
    internal const double StateEffectFloor = 5e-3;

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

    private static void Check(IModel m, int attnLayers, Func<int[], int, SimpleKvCache, IRecurrentSequenceState, float[]>? threaded, Action<string>? log = null)
        => Check(m, () => new SimpleKvCache(attnLayers, KvHeads, HeadDim, MaxSeq), Vocab, threaded, log);

    /// <param name="Fresh">A new, empty KV cache for the host.</param>
    /// <param name="vocab">Logit row width (the split point of the continuation arm is a row count).</param>
    /// <param name="threaded">Forward through a caller-threaded state container (with the KV cache), or null when the host has none.</param>
    /// <param name="log">Receives the measured state effects, so a fixture that drifts towards the floor is visible before it fails.</param>
    internal static void Check(IModel m, Func<SimpleKvCache> Fresh, int vocab, Func<int[], int, SimpleKvCache, IRecurrentSequenceState, float[]>? threaded,
                               Action<string>? log = null)
    {
        m.ResetSequenceState();
        float[] r1, r2;
        using (var kv = Fresh()) r1 = Fwd(m, Ids, 0, kv);
        Assert.Equal(Ids.Length * vocab, r1.Length);   // every row: a last-row-only result would hide most of the state
        using (var kv = Fresh()) r2 = Fwd(m, Ids, 0, kv);   // fresh cache, position 0, NO ResetSequenceState: must not inherit r1's GDN state
        AssertBits(r1, r2, "two fresh-cache runs");

        // Continuation (same cache, position > 0) must still carry the state: split run == one-shot run on the last rows.
        int cut = 3, v = vocab;
        float[] whole = r1;
        float[] tail;
        using (var kv = Fresh())
        {
            _ = Fwd(m, Ids[..cut], 0, kv);
            tail = Fwd(m, Ids[cut..], cut, kv);
        }
        float[] wholeTail = whole[(cut * v)..];
        Assert.Equal(wholeTail.Length, tail.Length);
        Assert.True(MaxDiff(wholeTail, tail) < SameStateTolerance, $"continuation lost state: {MaxDiff(wholeTail, tail)}");

        // And the discriminator for the continuation arm: the same tail computed from zero state must differ, or the arm proves nothing.
        float[] noState;
        using (var kv = Fresh()) { m.ResetSequenceState(); noState = Fwd(m, Ids[cut..], 0, kv); }
        log?.Invoke($"{m.GetType().Name}: carried-vs-zero state effect {MaxDiff(wholeTail, noState):G4}, split-vs-whole {MaxDiff(wholeTail, tail):G4}");
        Assert.True(MaxDiff(wholeTail, noState) > StateEffectFloor,
            $"fixture cannot distinguish carried state from zero state: {MaxDiff(wholeTail, noState):G4} is not above {StateEffectFloor}");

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
            log?.Invoke($"{m.GetType().Name}: threaded carried-vs-zero state effect {MaxDiff(zero, carried):G4}");
            Assert.True(MaxDiff(zero, carried) > StateEffectFloor,
                $"a position-0 forward zeroed a caller-threaded state (max |diff| vs a zero state {MaxDiff(zero, carried):G4}, floor {StateEffectFloor})");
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
            Rows(m.Forward(ids, Enumerable.Range(first, ids.Length).ToArray(), -1, kvCache: kv, gdnState: (IGdnState)st)), output.WriteLine);
    }

    [Fact]
    public void DenseHybrid_FreshCachePositionZero_StartsFromZeroRecurrentState()
    {
        using var fx = Fixture.Build(1717, Qt);
        using var m = Qwen3HybridDenseTransformerModel.BuildFromPrebuiltWeights(
            fx.DenseConfig, fx.DenseLayers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, Qt, Vocab, fx.DenseConfig.HiddenSize);
        Check(m, m.AttentionLayerCount, (ids, first, kv, st) =>
            Rows(m.Forward(ids, Enumerable.Range(first, ids.Length).ToArray(), -1, kvCache: kv, gdnState: (IGdnState)st)), output.WriteLine);
    }

    [Fact]
    public void Lfm2Moe_FreshCachePositionZero_StartsFromZeroRecurrentState()
    {
        using var fx = new Lfm2TestFixture();
        var m = fx.Model;
        Check(m, () => new SimpleKvCache(m.AttentionLayerCount, fx.Config.NumKvHeads, fx.Config.HeadDim, fx.Config.MaxSequenceLength), fx.Config.VocabSize,
            (ids, first, kv, st) => Rows(m.Forward(ids, Enumerable.Range(first, ids.Length).ToArray(), -1, kvCache: kv, ssmState: (ISsmState)st)), output.WriteLine);
    }

    [Fact]
    public void Lfm3_FreshCachePositionZero_StartsFromZeroRecurrentState()
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-2531-lfm3-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Lfm3LoraTests.Build());
        try
        {
            using var gguf = GgufFile.Open(path);
            var cfg = Lfm3LoraTests.Config;
            using var m = Lfm3TransformerModel.LoadFromGguf(gguf, cfg);
            Check(m, () => new SimpleKvCache(m.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, cfg.MaxSequenceLength), cfg.VocabSize,
                (ids, first, kv, st) => Rows(m.Forward(ids, Enumerable.Range(first, ids.Length).ToArray(), -1, kv, (ISsmState)st)), output.WriteLine);
        }
        finally { File.Delete(path); }
    }

    /// <summary>
    /// The CPU Clover block preview carries its own copy of the predicate (<c>startPosition == 0</c> on the model-owned state). A preview
    /// reads the committed state and leaves it as found, so the arms are: a position-0 preview with a fresh cache after an unrelated
    /// model-owned sequence equals a cold preview bit for bit (dies when the reset needs <c>kvCache is null</c>); and a preview above 0
    /// still reads the model-owned prefix state, bit-identical to the same prefix threaded through a caller-owned container and far from
    /// the zero-state preview (dies when the reset fires above 0 or on every preview).
    /// </summary>
    [Fact]
    public void CloverPreview_FreshCachePositionZero_StartsFromZeroRecurrentState()
    {
        int[] prefix = [1, 3, 0, 2, 5, 4, 6, 3], block = [7, 3, 7, 7, 5, 7];   // 7 = <|mask|> in the fixture
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-2531-clover-{Guid.NewGuid():N}.gguf");
        SyntheticQwen35MoeGguf.Write(path, contextLength: 64, blockCount: 4, clover: SyntheticQwen35MoeGguf.CloverLayout.Official);
        try
        {
            using var gguf = GgufFile.Open(path);
            var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
            using var m = Assert.IsType<Qwen3MoeHybridTransformerModel>(DotLLM.Models.ModelLoader.CreateCpuModelFromGguf(gguf, cfg));
            Assert.True(m.SupportsBlockPreview);
            SimpleKvCache Fresh() => new(m.AttentionLayerCount, cfg.NumKvHeads, cfg.HeadDim, cfg.MaxSequenceLength);
            int[] Pos(int n) => Enumerable.Range(0, n).ToArray();

            m.ResetSequenceState();
            float[] cold, again;
            using (var kv = Fresh()) cold = Rows(m.ForwardBlockPreview(block, 0, kv, null, -1));
            float[] uncachedCold = Rows(m.ForwardBlockPreview(block, 0, null, null, -1));
            AssertBits(cold, uncachedCold, "cached vs uncached cold preview");

            // An unrelated model-owned sequence leaves GDN + conv state behind; a position-0 preview with a fresh cache must not read it.
            using (var kv = Fresh()) m.Forward(prefix, Pos(prefix.Length), -1, kv).Dispose();
            using (var kv = Fresh()) again = Rows(m.ForwardBlockPreview(block, 0, kv, null, -1));
            AssertBits(cold, again, "position-0 preview after another sequence");

            // Above 0 the preview reads the model-owned prefix state: same as the prefix threaded through a caller-owned container.
            float[] owned, threaded;
            using (var kv = Fresh())
            {
                m.Forward(prefix, Pos(prefix.Length), -1, kv).Dispose();
                owned = Rows(m.ForwardBlockPreview(block, prefix.Length, kv, null, -1));
            }
            using (var kv = Fresh())
            using (var gdn = m.CreateSequenceState()!)
            {
                m.Forward(prefix, Pos(prefix.Length), -1, kv, (IGdnState)gdn).Dispose();
                threaded = Rows(m.ForwardBlockPreview(block, prefix.Length, kv, (IGdnState)gdn, -1));
            }
            AssertBits(threaded, owned, "preview above 0 on the model-owned state");

            // Sensitivity of the arm above: the same block previewed after the same KV prefix but from a ZERO recurrent state is far away.
            float[] zeroState;
            using (var kv = Fresh())
            using (var gdn = m.CreateSequenceState()!)
            using (var blank = m.CreateSequenceState()!)
            {
                m.Forward(prefix, Pos(prefix.Length), -1, kv, (IGdnState)gdn).Dispose();
                zeroState = Rows(m.ForwardBlockPreview(block, prefix.Length, kv, (IGdnState)blank, -1));
            }
            double effect = MaxFiniteDiff(owned, zeroState);
            output.WriteLine($"Clover preview: carried-vs-zero state effect {effect:G4}");
            Assert.True(effect > StateEffectFloor, $"fixture cannot distinguish a carried preview state from a zero one: {effect:G4}");
        }
        finally { File.Delete(path); }
    }

    private static double MaxFiniteDiff(float[] a, float[] b)
    {
        double m = 0;
        for (int i = 0; i < a.Length; i++)
            if (float.IsFinite(a[i]) && float.IsFinite(b[i])) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }
}
