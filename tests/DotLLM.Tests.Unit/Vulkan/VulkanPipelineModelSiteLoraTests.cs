using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkHarness;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Embedding + LM-head LoRA on the two-stage Vulkan pipeline host (#2333; both stages on the one Radeon 8060S, as the split-parity suite does): the first stage owns the embedding site, the last
/// the head (<see cref="LayerWindowLoraAdapter"/> ownsEmbedding / ownsHead). Merged-weights oracle over splits 1, 2 and 3 of a 4-layer, 301-row-vocabulary fixture; a parity arm
/// against the UNSPLIT dense host with the same adapter that also carries a layer site; per-stage proof counters (embedding on stage 0 only, head on stage 1 only); mutants; DoRA refusal.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanPipelineModelSiteLoraTests
{
    private const int Vocab = 301, Hidden = 32, Heads = 2, KvHeads = 1, HeadDim = 16, Inter = 32, Layers = 4;
    private static readonly int[] Ids = [3, 1, 300, 2, 299, 64];
    private static Site Half16(Site s) => s with { B = s.B.Select(v => (float)(Half)v).ToArray(), A = s.A.Select(v => (float)(Half)v).ToArray() };
    private static readonly Site Emb = Half16(MakeEmbedding(Vocab, Hidden, rank: 5, scale: 2.0f, seed: 91, amp: 0.4f)), Head = Half16(MakeHead(Vocab, Hidden, rank: 3, scale: 0.5f, seed: 92, amp: 0.4f));
    public static IEnumerable<object[]> Mutants() => MutantCases();
    public static IEnumerable<object[]> Splits() => [[1], [2], [3]];

    private static ModelConfig Config() => new()
    {
        Architecture = Architecture.Llama, VocabSize = Vocab, HiddenSize = Hidden, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = KvHeads, HeadDim = HeadDim,
        MaxSequenceLength = 16, AttentionType = AttentionType.GQA, PositionEncodingType = PositionEncodingType.RoPE,
        RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: 16, Type: RoPEType.NeoX), ActivationFunction = ActivationFunction.SiLU, NormType = NormType.RMSNorm, NormEpsilon = 1e-5f, TiedEmbeddings = false,
    };

    private sealed class Weights : IDisposable
    {
        private readonly List<nint> _allocs = [];
        public TransformerWeights W = null!;
        private nint Alloc(int n, Random rng, float amp) { nint p = (nint)NativeMemory.AlignedAlloc((nuint)((long)n * 4), 64); _allocs.Add(p); for (int i = 0; i < n; i++) ((float*)p)[i] = ((float)rng.NextDouble() * 2f - 1f) * amp; return p; }
        private nint Copy(float[] v) { nint p = (nint)NativeMemory.AlignedAlloc((nuint)((long)v.Length * 4), 64); _allocs.Add(p); v.CopyTo(new Span<float>((void*)p, v.Length)); return p; }
        private static float[] Norm(int n, Random rng) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = 1f + ((float)rng.NextDouble() * 2f - 1f) * 0.05f; return a; }
        public static Weights Build(float[] table, float[] head)
        {
            var w = new Weights(); var rng = new Random(42);
            int qOut = Heads * HeadDim, kvOut = KvHeads * HeadDim;
            var layers = new TransformerLayerWeights[Layers];
            for (int i = 0; i < Layers; i++)
                layers[i] = new TransformerLayerWeights(
                    attnNormWeight: Norm(Hidden, rng),
                    qWeight: w.Alloc(qOut * Hidden, rng, 0.2f), qQuantType: QuantizationType.F32, qOutputDim: qOut, qInputDim: Hidden,
                    kWeight: w.Alloc(kvOut * Hidden, rng, 0.2f), kQuantType: QuantizationType.F32, kOutputDim: kvOut, kInputDim: Hidden,
                    vWeight: w.Alloc(kvOut * Hidden, rng, 0.2f), vQuantType: QuantizationType.F32, vOutputDim: kvOut, vInputDim: Hidden,
                    oWeight: w.Alloc(Hidden * qOut, rng, 0.2f), oQuantType: QuantizationType.F32, oOutputDim: Hidden, oInputDim: qOut,
                    ffnNormWeight: Norm(Hidden, rng),
                    gateWeight: w.Alloc(Inter * Hidden, rng, 0.2f), gateQuantType: QuantizationType.F32, gateOutputDim: Inter, gateInputDim: Hidden,
                    upWeight: w.Alloc(Inter * Hidden, rng, 0.2f), upQuantType: QuantizationType.F32, upOutputDim: Inter, upInputDim: Hidden,
                    downWeight: w.Alloc(Hidden * Inter, rng, 0.2f), downQuantType: QuantizationType.F32, downOutputDim: Hidden, downInputDim: Inter);
            w.W = TransformerWeights.CreateFromSafetensors(tokenEmbedWeight: w.Copy(table), tokenEmbedQt: QuantizationType.F32, vocabSize: Vocab, hiddenSize: Hidden, layers: layers,
                outputNormWeight: Norm(Hidden, rng), outputWeight: w.Copy(head), outputQt: QuantizationType.F32, outputM: Vocab, outputK: Hidden, ownedAllocations: new List<nint>());
            return w;
        }
        public void Dispose() { W.Dispose(); foreach (var p in _allocs) NativeMemory.AlignedFree((void*)p); _allocs.Clear(); }
    }

    private static float[] Flat(ITensor t) { using (t) return new ReadOnlySpan<float>((void*)t.DataPointer, (int)t.Shape.ElementCount).ToArray(); }

    private sealed class Disposables(params IDisposable[] items) : IDisposable { public void Dispose() { for (int i = items.Length - 1; i >= 0; i--) items[i].Dispose(); } }

    private static Build Builder(string spv, int split, Action<VulkanPipelineTransformerModel>? capture = null) => (table, head) =>
    {
        var w = Weights.Build(table, head);
        var device = VulkanDevice.Create();
        var m = VulkanPipelineTransformerModel.BuildFromPrebuiltWeights(device, device, Config(), w.W, split, spv);
        capture?.Invoke(m);
        float[] Run(ILoraAdapter? ad)
        {
            using var kv = m.CreateKvCache(16);
            return Flat(m.Forward(Ids, Enumerable.Range(0, Ids.Length).ToArray(), 0, kv, ad));
        }
        return new HostRun(Run, mu => m.ModelSiteMutant = mu, new Disposables(w, device, m));
    };

    private static string Spv() { VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv); return spv; }

    [SkippableTheory]
    [MemberData(nameof(Splits))]
    public void EmbeddingAndHead_MatchMergedWeights_AtEverySplit(int split) => AssertOracle(Builder(Spv(), split), Vocab, Hidden, Emb, Head, $"pipeline split {split} embedding+head", 1e-4f, 1e-4f, tableAmp: 0.2f);

    [SkippableFact] public void EmbeddingOnly_MatchesMergedWeights() => AssertOracle(Builder(Spv(), 2), Vocab, Hidden, Emb, null, "pipeline embedding only", 1e-4f, 1e-4f, tableAmp: 0.2f);
    [SkippableFact] public void HeadOnly_MatchesMergedWeights() => AssertOracle(Builder(Spv(), 2), Vocab, Hidden, null, Head, "pipeline head only", 1e-4f, 1e-4f, tableAmp: 0.2f);
    [SkippableFact] public void ScaleZero_PerSite_IsBitIdentical() => AssertScaleZeroBitIdentical(Builder(Spv(), 2), Vocab, Hidden, Emb, Head, tableAmp: 0.2f);

    /// <summary>The embedding delta is recorded on stage 0 only and the head delta on stage 1 only (a window that carried the other site would double or misplace it).</summary>
    [SkippableFact]
    public void EmbeddingRunsOnStageZeroOnly_HeadOnStageOneOnly()
    {
        VulkanPipelineTransformerModel? model = null;
        var build = Builder(Spv(), 2, m => model = m);
        var rng = new Random(5);
        var h = build(Rnd(rng, Vocab * Hidden, 0.2f), Rnd(rng, Vocab * Hidden, 0.2f));
        using (h.Owner)
        {
            using var ad = ToAdapter("sites", 2, 4f, Emb, Head);
            h.Run(ad);
            var a = model!.ModelSiteApplied;
            Console.WriteLine($"stage0 {a.Stage0}, stage1 {a.Stage1}");
            Assert.True(a.Stage0.Embedding > 0 && a.Stage0.Head == 0, $"stage 0 must embed only: {a.Stage0}");
            Assert.True(a.Stage1.Embedding == 0 && a.Stage1.Head > 0, $"stage 1 must run the head only: {a.Stage1}");
        }
    }

    /// <summary>An adapter with a layer site on every layer (global indices across both stages) next to the model sites: the split model equals the unsplit dense host with the same adapter.</summary>
    [SkippableFact]
    public void ModelSitesBesideLayerSites_MatchTheUnsplitHost()
    {
        string spv = Spv();
        var rng = new Random(5);
        float[] table = Rnd(rng, Vocab * Hidden, 0.2f), head = Rnd(rng, Vocab * Hidden, 0.2f);
        using var ad = ToAdapter("both", 2, 4f, Emb, Head);
        int qOut = Heads * HeadDim;
        for (int l = 0; l < Layers; l++)
        {
            var q = Half16(new Site("q_proj", Hidden, qOut, 7, 1.0f, Rnd(new Random(100 + l), 7 * Hidden, 0.3f), Rnd(new Random(200 + l), qOut * 7, 0.3f)));
            nint b = LoraAdapter.AllocAligned(q.B.Length), a = LoraAdapter.AllocAligned(q.A.Length);
            q.B.CopyTo(new Span<float>((void*)b, q.B.Length)); q.A.CopyTo(new Span<float>((void*)a, q.A.Length));
            ad.AddLayerWeights(l, "q_proj", new LoraLayerWeights(a, b, q.In, q.Out, SiteRank: q.Rank, SiteScale: q.Scale));
        }
        float[] split, full, baseline;
        var h = Builder(spv, 2)(table, head);
        using (h.Owner) { baseline = h.Run(null); split = h.Run(ad); }
        using (var w = Weights.Build(table, head))
        using (var device = VulkanDevice.Create())
        using (var m = VulkanTransformerModel.BuildFromPrebuiltWeights(device, Config(), w.W, spv))
        {
            using var kv = m.CreateKvCache(16);
            full = Flat(m.Forward(Ids, Enumerable.Range(0, Ids.Length).ToArray(), 0, kv, ad));
        }
        float effect = Worst(full, baseline), err = Worst(full, split);
        Console.WriteLine($"pipeline vs unsplit with model + layer sites: {err:E3} (adapter effect {effect:E3})");
        Assert.True(effect > 1e-2f);
        Assert.True(err <= 1e-4f + 1e-4f * full.Max(MathF.Abs), $"split {err:E3} vs unsplit (effect {effect:E3})");
    }

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_BreaksTheMergedWeightsOracle(string mutant) => AssertMutantDies(Builder(Spv(), 2), Vocab, Hidden, Emb, Head, mutant, tableAmp: 0.2f);

    [SkippableTheory]
    [InlineData("embed_tokens")]
    [InlineData("lm_head")]
    public void ADoraMagnitudeOnAModelSite_IsRefusedByName(string site) => AssertDoraRefused(Builder(Spv(), 2), Vocab, Hidden, Emb, Head, site);
    [SkippableFact] public void Dora_MatchesTheMergedDoraModel() => AssertDoraOracle(Builder(Spv(), 2), Vocab, Hidden, Emb, Head, "pipeline", tolAbs: 1e-4f, tolRel: 1e-4f, tableAmp: 0.2f);
    [SkippableTheory]
    [MemberData(nameof(DoraMutantCasesData))]
    public void DoraMutant_BreaksTheMergedDoraOracle(string mutant, string site) => AssertDoraMutantDies(Builder(Spv(), 2), Vocab, Hidden, Emb, Head, mutant, site, tableAmp: 0.2f);
    public static IEnumerable<object[]> DoraMutantCasesData() => DoraMutantCases();
}
