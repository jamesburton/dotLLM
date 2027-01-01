using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using Architecture = DotLLM.Core.Configuration.Architecture;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// CPU Nemotron-H per-sequence SSM-state threading (recurrent batched decode/prefill). Mirrors the
/// Mamba-3 / Qwen3-MoE pattern: the scheduler allocates one <see cref="ISsmState"/> per sequence and
/// threads it through <c>ForwardBatch</c>. The discriminating test runs concurrent <em>decode</em>
/// across two sequences — where a shared model-owned <c>_ssmCache</c> would corrupt the recurrent
/// state — and asserts per-seq parity. Uses a tiny synthetic SSM/FFN hybrid (no attention ⇒ no KV).
/// </summary>
public sealed unsafe class NemotronHTransformerModelRecurrentBatchTests(Xunit.Abstractions.ITestOutputHelper output)
{
    private const int HiddenSize = 16;
    private const int VocabSize = 8;
    private const int HeadDim = 8;
    private const int NumHeads = 2;
    private const int NumKvHeads = 2;
    private const int IntermediateSize = 24;
    private const int DInner = 16;
    private const int DConv = 4;
    private const int DState = 8;
    private const int NGroup = 2;
    private const int NHead = 2;
    private const int MaxSeqLen = 32;

    [Fact]
    public void Flags_And_Factory_ExposeThreadedSsmState()
    {
        var kinds = new[] { HybridLayerKind.Ssm, HybridLayerKind.Ffn, HybridLayerKind.Ssm };
        using var fix = NemotronHFixture.Build(kinds, seed: 7);
        using var model = Build(fix);

        Assert.True(model.RequiresPerSequenceState);
        Assert.True(model.SupportsThreadedSequenceState);

        using var state = model.CreateSequenceState();
        var ssm = Assert.IsAssignableFrom<ISsmState>(state);
        Assert.Equal(2, ssm.NumSsmLayers); // two SSM layers in the layout
        Assert.IsType<SsmStateCache>(state);
    }

    [Fact]
    public void ForwardBatch_TwoSeqsWithNullSsmState_Throws()
    {
        var kinds = new[] { HybridLayerKind.Ssm, HybridLayerKind.Ffn };
        using var fix = NemotronHFixture.Build(kinds, seed: 11);
        using var model = Build(fix);

        int[] tokensA = [2, 4, 6];
        int[] posA = [0, 1, 2];
        var requests = new[]
        {
            new SequenceForwardRequest { TokenIds = tokensA.AsMemory(), Positions = posA.AsMemory(), KvCache = null! },
            new SequenceForwardRequest { TokenIds = tokensA.AsMemory(), Positions = posA.AsMemory(), KvCache = null! },
        };
        Assert.Throws<ArgumentException>(() => model.ForwardBatch(requests, deviceId: -1));
    }

    [Fact]
    public void ForwardBatch_ConcurrentDecode_ThreadsPerSeqState_MatchesReference()
    {
        var kinds = new[] { HybridLayerKind.Ssm, HybridLayerKind.Ffn, HybridLayerKind.Ssm };
        using var fix = NemotronHFixture.Build(kinds, seed: 23);

        int[] tokensA = [2, 4, 6];
        int[] posA = [0, 1, 2];
        int[] tokensB = [1, 3, 5, 7];
        int[] posB = [0, 1, 2, 3];
        int[] decTokA = [3]; int[] decPosA = [3];
        int[] decTokB = [2]; int[] decPosB = [4];

        // Reference: each sequence prefilled + decoded alone on its own fresh model + state.
        float[] refA, refB;
        using (var model = Build(fix))
        {
            using var s = (SsmStateCache)model.CreateSequenceState()!;
            model.Forward(tokensA, posA, -1, null, s).Dispose();
            using var lg = model.Forward(decTokA, decPosA, -1, null, s);
            refA = CopyLastRow(lg);
        }
        using (var model = Build(fix))
        {
            using var s = (SsmStateCache)model.CreateSequenceState()!;
            model.Forward(tokensB, posB, -1, null, s).Dispose();
            using var lg = model.Forward(decTokB, decPosB, -1, null, s);
            refB = CopyLastRow(lg);
        }

        // Batched: one model, two per-seq states, interleaved prefill then a fused decode ForwardBatch.
        float[] batchA, batchB;
        using (var model = Build(fix))
        {
            using var sA = (SsmStateCache)model.CreateSequenceState()!;
            using var sB = (SsmStateCache)model.CreateSequenceState()!;
            model.Forward(tokensA, posA, -1, null, sA).Dispose();
            model.Forward(tokensB, posB, -1, null, sB).Dispose();

            var requests = new[]
            {
                new SequenceForwardRequest { TokenIds = decTokA.AsMemory(), Positions = decPosA.AsMemory(), KvCache = null!, SsmState = sA },
                new SequenceForwardRequest { TokenIds = decTokB.AsMemory(), Positions = decPosB.AsMemory(), KvCache = null!, SsmState = sB },
            };
            var results = model.ForwardBatch(requests, deviceId: -1);
            try
            {
                batchA = CopyLastRow(results[0]);
                batchB = CopyLastRow(results[1]);
            }
            finally { foreach (var t in results) t.Dispose(); }
        }

        // Per-seq threading ⇒ the batched concurrent decode equals the isolated reference. A shared
        // _ssmCache would let seq A's decode pollute seq B's SSM state and diverge here.
        AssertClose(refA, batchA, "seqA");
        AssertClose(refB, batchB, "seqB");
    }

    /// <summary>
    /// #839: the engine's default CPU cache (<c>KvGeometry.FromConfig</c>) holds slots for the attention layers only. An irregular
    /// layout (attention at layers 1 and 4, NOT every k-th) makes slot != layer index; logits must be bit-identical to the legacy
    /// one-slot-per-layer cache, and the cache must be smaller by exactly layers/attention.
    /// </summary>
    [Fact]
    public void HybridAwareKvGeometry_BitIdenticalToLegacyPerLayerCache_AndSmaller()
    {
        var kinds = new[] { HybridLayerKind.Ssm, HybridLayerKind.Attention, HybridLayerKind.Ssm, HybridLayerKind.Ffn, HybridLayerKind.Attention };
        using var fix = NemotronHFixture.Build(kinds, seed: 41);
        int[] tok = [2, 4, 6, 1, 3];
        int[] pos = [0, 1, 2, 3, 4];
        int[] decTok = [5]; int[] decPos = [5];

        float[] Run(Func<DotLLM.Engine.KvCache.SimpleKvCache> mk, out long bytes)
        {
            using var model = Build(fix);
            using var kv = mk();
            bytes = kv.AllocatedBytes;
            model.Forward(tok, pos, -1, kv).Dispose();
            using var lg = model.Forward(decTok, decPos, -1, kv);
            return CopyLastRow(lg);
        }

        var legacy = Run(() => new DotLLM.Engine.KvCache.SimpleKvCache(kinds.Length, NumKvHeads, HeadDim, MaxSeqLen), out long legacyBytes);
        var compact = Run(() => new DotLLM.Engine.KvCache.SimpleKvCache(DotLLM.Core.Attention.KvGeometry.FromConfig(fix.Config), MaxSeqLen), out long compactBytes);

        Assert.Equal(legacy, compact);                                  // bit-identical
        Assert.Equal(legacyBytes * 2 / kinds.Length, compactBytes);     // 2 attention layers of 5
        Assert.Equal(2, DotLLM.Core.Attention.KvGeometry.SlotCount(fix.Config));
    }

    /// <summary>
    /// Issue #1485: with the last-row hint the LM head runs over one row (<c>[1, vocab]</c>) and that row is bit-identical to the
    /// last row of the full-logits forward (the head is independent per row).
    /// </summary>
    [Fact]
    public void LastTokenLogitsOnly_ReturnsSingleRow_IdenticalToFullLastRow()
    {
        var kinds = new[] { HybridLayerKind.Ssm, HybridLayerKind.Ffn, HybridLayerKind.Ssm };
        using var fix = NemotronHFixture.Build(kinds, seed: 31);
        int n = NemotronHTransformerModel.RowByRowMaxTokens + 1;   // batched-GEMM path
        int[] tokens = Enumerable.Range(0, n).Select(i => i % VocabSize).ToArray();
        int[] pos = Enumerable.Range(0, n).ToArray();

        float[] full, last;
        int fullRows, lastRows;
        using (var model = Build(fix))
        using (var lg = model.Forward(tokens, pos, -1, null))
        {
            fullRows = lg.Shape[0];
            full = CopyLastRow(lg);
        }
        using (var model = Build(fix))
        using (var lg = ((IModel)model).Forward(tokens, pos, -1, null, lastTokenLogitsOnly: true))
        {
            lastRows = lg.Shape[0];
            last = CopyLastRow(lg);
        }

        Assert.Equal(n, fullRows);
        Assert.Equal(1, lastRows);
        Assert.Equal(full, last);
    }

    /// <summary>
    /// #1786: an uncached position-0 forward starts a new sequence: prompt B after prompt A through one model equals a fresh model's B
    /// on every row (SSM state AND conv history are dropped), while an uncached continuation (positions[0] &gt; 0) and a
    /// caller-threaded state still carry A's state. See <see cref="UncachedForwardRecurrentResetTests"/> for the other hosts.
    /// </summary>
    [Fact]
    public void UncachedPositionZero_ResetsDefaultState_ContinuationAndThreadedStateKeepIt()
    {
        var kinds = new[] { HybridLayerKind.Ssm, HybridLayerKind.Attention, HybridLayerKind.Ssm };
        using var fix = NemotronHFixture.Build(kinds, seed: 41);
        int[] a = [2, 4, 6, 1, 3];
        int[] b = [5, 1, 7, 2];
        int[] posA = Enumerable.Range(0, a.Length).ToArray();
        int[] posB = Enumerable.Range(0, b.Length).ToArray();
        int[] posCont = Enumerable.Range(a.Length, b.Length).ToArray();

        float[] freshB, freshCont;
        using (var fresh = Build(fix)) freshB = AllRows(fresh.Forward(b, posB, -1));
        using (var fresh = Build(fix)) freshCont = AllRows(fresh.Forward(b, posCont, -1));

        using (var used = Build(fix))
        {
            AllRows(used.Forward(a, posA, -1));
            float[] reused = AllRows(used.Forward(b, posB, -1));
            Assert.True(freshB.AsSpan().SequenceEqual(reused),
                $"prompt B after A differs from a fresh B (max |diff| {MaxAbsDiff(freshB, reused):G4}): the model-owned SSM state leaked (#1786).");
        }

        using (var used = Build(fix))
        {
            AllRows(used.Forward(a, posA, -1));
            Assert.True(MaxAbsDiff(freshCont, AllRows(used.Forward(b, posCont, -1))) > 1e-4f,
                "an uncached continuation (positions[0] > 0) matched a cold model: the state was reset on a continuing call.");
        }

        float[] defaultContinued;
        using (var used = Build(fix))
        {
            AllRows(used.Forward(a, posA, -1));
            defaultContinued = AllRows(used.Forward(b, posCont, -1));
        }

        using (var used = Build(fix))
        using (var state = used.CreateSequenceState()!)
        {
            AllRows(used.Forward(a, posA, -1));   // a model-owned sequence in flight...
            AllRows(used.Forward(a, posA, -1, kvCache: null, ssmState: (ISsmState)state));   // ...while a threaded one runs A then B
            float[] carried = AllRows(used.Forward(b, posB, -1, kvCache: null, ssmState: (ISsmState)state));
            Assert.True(MaxAbsDiff(freshB, carried) > 1e-4f,
                "a caller-threaded SSM state was zeroed by a position-0 forward: only the model-owned default may be reset.");
            float[] continued = AllRows(used.Forward(b, posCont, -1));
            Assert.True(defaultContinued.AsSpan().SequenceEqual(continued),
                "a threaded position-0 forward reset another sequence's model-owned default SSM state: the auto-reset must only " +
                "fire when no state container is passed.");
        }
    }

    private static float[] AllRows(ITensor logits)
    {
        using (logits)
            return new ReadOnlySpan<float>((float*)logits.DataPointer, (int)logits.ElementCount).ToArray();
    }

    private static float MaxAbsDiff(float[] x, float[] y)
    {
        Assert.Equal(x.Length, y.Length);
        float max = 0;
        for (int i = 0; i < x.Length; i++) max = MathF.Max(max, MathF.Abs(x[i] - y[i]));
        return max;
    }

    /// <summary>
    /// #2531: the same rule with a KV cache. A position-0 forward on the model-owned SSM state starts a new sequence even when the caller
    /// hands it a fresh (or rewound) KV cache; a continuation, a checkpoint restore and a caller-threaded state keep theirs. Shared arms:
    /// <see cref="DotLLM.Tests.Unit.Models.FreshKvCacheResetsRecurrentStateTests.Check(IModel, Func{DotLLM.Engine.KvCache.SimpleKvCache}, int, Func{int[], int, DotLLM.Engine.KvCache.SimpleKvCache, IRecurrentSequenceState, float[]}?, Action{string}?)"/>.
    /// </summary>
    [Fact]
    public void FreshCachePositionZero_StartsFromZeroRecurrentState()
    {
        var kinds = new[] { HybridLayerKind.Ssm, HybridLayerKind.Attention, HybridLayerKind.Ssm };
        using var fix = NemotronHFixture.Build(kinds, seed: 41);
        using var model = Build(fix);
        DotLLM.Tests.Unit.Models.FreshKvCacheResetsRecurrentStateTests.Check(model,
            () => new DotLLM.Engine.KvCache.SimpleKvCache(kinds.Length, NumKvHeads, HeadDim, MaxSeqLen), VocabSize,
            (ids, first, kv, st) => AllRows(model.Forward(ids, Enumerable.Range(first, ids.Length).ToArray(), -1, kv, (ISsmState)st)),
            output.WriteLine);
    }

    // ── Helpers ──

    private static NemotronHTransformerModel Build(NemotronHFixture f)
        => NemotronHTransformerModel.BuildFromPrebuiltWeights(
            f.Config, f.Layers, f.OutputNormWeight,
            f.TokenEmbedPtr, QuantizationType.F32,
            f.OutputWeightPtr, QuantizationType.F32, VocabSize, HiddenSize);

    private static float[] CopyLastRow(ITensor logits)
    {
        int rows = logits.Shape[0];
        var outp = new float[VocabSize];
        new Span<float>((float*)logits.DataPointer + (long)(rows - 1) * VocabSize, VocabSize).CopyTo(outp);
        return outp;
    }

    private static void AssertClose(float[] expected, float[] actual, string tag)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= 1e-4f,
                $"{tag}[{i}]: expected {expected[i]}, got {actual[i]}");
    }

    /// <summary>Tiny synthetic Nemotron-H weights (SSM/FFN/Attention kinds, F32). Owns the unmanaged
    /// weight buffers; disposed at end of test.</summary>
    private sealed class NemotronHFixture : IDisposable
    {
        private readonly List<nint> _allocs = new();
        public ModelConfig Config = null!;
        public NemotronHLayerWeights[] Layers = null!;
        public float[] OutputNormWeight = null!;
        public nint TokenEmbedPtr;
        public nint OutputWeightPtr;

        public static NemotronHFixture Build(HybridLayerKind[] kinds, int seed)
        {
            var f = new NemotronHFixture();
            f.BuildInternal(kinds, seed);
            return f;
        }

        private void BuildInternal(HybridLayerKind[] kinds, int seed)
        {
            int numLayers = kinds.Length;
            var rng = new Random(seed);

            var headCountKv = new int[numLayers];
            var ffnLength = new int[numLayers];
            for (int i = 0; i < numLayers; i++)
            {
                headCountKv[i] = kinds[i] == HybridLayerKind.Attention ? NumKvHeads : 0;
                ffnLength[i] = kinds[i] == HybridLayerKind.Ffn ? IntermediateSize : 0;
            }

            var layout = new HybridLayerLayout
            {
                LayerKind = kinds,
                HeadCountKv = headCountKv,
                FeedForwardLength = ffnLength,
            };
            var ssm = new MambaSsmConfig(DConv: DConv, DInner: DInner, DState: DState, NGroup: NGroup, NHead: NHead);

            Config = new ModelConfig
            {
                Architecture = Architecture.NemotronH,
                VocabSize = VocabSize,
                HiddenSize = HiddenSize,
                IntermediateSize = IntermediateSize,
                NumLayers = numLayers,
                NumAttentionHeads = NumHeads,
                NumKvHeads = NumKvHeads,
                HeadDim = HeadDim,
                MaxSequenceLength = MaxSeqLen,
                AttentionType = AttentionType.GQA,
                PositionEncodingType = PositionEncodingType.RoPE,
                RoPEConfig = new RoPEConfig(Theta: 10000.0f, DimensionCount: HeadDim, Type: RoPEType.Norm),
                ActivationFunction = ActivationFunction.SiLU,
                NormType = NormType.RMSNorm,
                NormEpsilon = 1e-5f,
                TiedEmbeddings = false,
                HybridLayout = layout,
                SsmConfig = ssm,
                ChatTemplate = null,
            };

            TokenEmbedPtr = Alloc(VocabSize * HiddenSize, rng, 0.05f);
            OutputNormWeight = Norm(HiddenSize, rng);
            OutputWeightPtr = Alloc(VocabSize * HiddenSize, rng, 0.05f);

            Layers = new NemotronHLayerWeights[numLayers];
            for (int i = 0; i < numLayers; i++)
            {
                Layers[i] = kinds[i] switch
                {
                    HybridLayerKind.Ssm => new NemotronHLayerWeights { AttnNormWeight = Norm(HiddenSize, rng), Ssm = BuildSsm(rng, ssm) },
                    HybridLayerKind.Attention => new NemotronHLayerWeights { AttnNormWeight = Norm(HiddenSize, rng), Attention = BuildAttn(rng) },
                    HybridLayerKind.Ffn => new NemotronHLayerWeights { AttnNormWeight = Norm(HiddenSize, rng), Ffn = BuildFfn(rng) },
                    _ => throw new InvalidOperationException(),
                };
            }
        }

        private NemotronHSsmWeights BuildSsm(Random rng, MambaSsmConfig ssm)
        {
            int convDim = ssm.ConvDim;
            int inProjDim = ssm.InputProjectionDim;
            var a = new float[ssm.NHead];
            for (int i = 0; i < a.Length; i++) a[i] = -((float)rng.NextDouble() * 0.1f + 0.05f); // negative ⇒ decay
            return new NemotronHSsmWeights
            {
                InWeight = Alloc(inProjDim * HiddenSize, rng, 0.05f),
                InQuantType = QuantizationType.F32, InInputDim = HiddenSize, InOutputDim = inProjDim,
                Conv1dWeight = Rand(ssm.DConv * convDim, rng, 0.1f),
                Conv1dBias = Rand(convDim, rng, 0.1f),
                A = a,
                D = Rand(ssm.NHead, rng, 0.1f),
                DtBias = Rand(ssm.NHead, rng, 0.1f),
                NormWeight = Norm(ssm.DInner, rng),
                OutWeight = Alloc(HiddenSize * ssm.DInner, rng, 0.05f),
                OutQuantType = QuantizationType.F32, OutInputDim = ssm.DInner, OutOutputDim = HiddenSize,
            };
        }

        private NemotronHAttentionWeights BuildAttn(Random rng)
        {
            int qOut = NumHeads * HeadDim, kvOut = NumKvHeads * HeadDim;
            return new NemotronHAttentionWeights
            {
                QWeight = Alloc(qOut * HiddenSize, rng, 0.05f), QQuantType = QuantizationType.F32, QInputDim = HiddenSize, QOutputDim = qOut,
                KWeight = Alloc(kvOut * HiddenSize, rng, 0.05f), KQuantType = QuantizationType.F32, KInputDim = HiddenSize, KOutputDim = kvOut,
                VWeight = Alloc(kvOut * HiddenSize, rng, 0.05f), VQuantType = QuantizationType.F32, VInputDim = HiddenSize, VOutputDim = kvOut,
                OWeight = Alloc(HiddenSize * qOut, rng, 0.05f), OQuantType = QuantizationType.F32, OInputDim = qOut, OOutputDim = HiddenSize,
                NumKvHeads = NumKvHeads,
            };
        }

        private NemotronHFfnWeights BuildFfn(Random rng) => new()
        {
            UpWeight = Alloc(IntermediateSize * HiddenSize, rng, 0.05f), UpQuantType = QuantizationType.F32, UpInputDim = HiddenSize, UpOutputDim = IntermediateSize,
            DownWeight = Alloc(HiddenSize * IntermediateSize, rng, 0.05f), DownQuantType = QuantizationType.F32, DownInputDim = IntermediateSize, DownOutputDim = HiddenSize,
            IntermediateSize = IntermediateSize,
        };

        private static float[] Rand(int n, Random rng, float amp)
        {
            var arr = new float[n];
            for (int i = 0; i < n; i++) arr[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * amp);
            return arr;
        }

        private static float[] Norm(int n, Random rng)
        {
            var arr = new float[n];
            for (int i = 0; i < n; i++) arr[i] = 1.0f + (float)((rng.NextDouble() * 2.0 - 1.0) * 0.05);
            return arr;
        }

        private nint Alloc(int n, Random rng, float amp)
        {
            nint ptr = (nint)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
            _allocs.Add(ptr);
            var dst = new Span<float>((void*)ptr, n);
            for (int i = 0; i < n; i++) dst[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * amp);
            return ptr;
        }

        public void Dispose()
        {
            foreach (var p in _allocs) NativeMemory.AlignedFree((void*)p);
            _allocs.Clear();
        }
    }
}
