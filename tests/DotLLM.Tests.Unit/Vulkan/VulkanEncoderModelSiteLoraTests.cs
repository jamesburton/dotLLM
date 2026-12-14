using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Token-embedding LoRA on the Vulkan embedding encoders (#2333; Radeon 8060S): <see cref="VulkanBertEncoderModel"/> (BERT, nomic-bert) and <see cref="VulkanGemmaEmbeddingModel"/> (EmbeddingGemma).
/// The embedding site is the ONLY model site of an encoder (no LM head): the delta row is added on the host to the looked-up row before the type / position add (BERT), the embedding scale
/// (Gemma) and the F16 / BF16 rounding of the stored activation. Oracle: the SAME fixture bytes with <c>W + scale * delta</c> in <c>token_embd.weight</c>, loaded as its own Vulkan model.
/// Vocabulary 48, hidden 64 (the encoder fixtures'), embedding rank 5 / scale 1.5, layer sites rank 7. An <c>lm_head</c> entry is refused by name.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanEncoderModelSiteLoraTests : IDisposable
{
    private const int V = SyntheticEncoderGguf.Vocab, H = SyntheticEncoderGguf.Hidden;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-enc-site-vk-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _owned = [];
    private int _n;
    public VulkanEncoderModelSiteLoraTests() => Directory.CreateDirectory(_dir);
    public void Dispose() { foreach (var d in Enumerable.Reverse(_owned)) d.Dispose(); try { Directory.Delete(_dir, true); } catch (IOException) { } }

    public static IEnumerable<object[]> Flavours() => [[nameof(SyntheticEncoderGguf.Bert)], [nameof(SyntheticEncoderGguf.NomicBert)], [nameof(SyntheticEncoderGguf.GemmaEmbedding)]];
    public static IEnumerable<object[]> FlavourMutants() =>
        Flavours().SelectMany(f => new[] { nameof(ModelSiteLoraMutant.DropEmbedding), nameof(ModelSiteLoraMutant.EmbeddingTokenPlusOne), nameof(ModelSiteLoraMutant.EmbeddingWrongStride), nameof(ModelSiteLoraMutant.EmbeddingDoubled) }
            .Select(m => new object[] { f[0], m }));
    private static SyntheticEncoderGguf.Dims DimsOf(string n) => n switch { nameof(SyntheticEncoderGguf.Bert) => SyntheticEncoderGguf.Bert, nameof(SyntheticEncoderGguf.NomicBert) => SyntheticEncoderGguf.NomicBert, _ => SyntheticEncoderGguf.GemmaEmbedding };

    private static readonly int[][] Docs = [[3, 7, 11, 5, 9, 14, 2], [20, 4, 33, 17], [8, 8, 29, 47, 6, 12, 19, 25, 30, 2, 5], [44, 1]];
    private static Site Half16(Site s) => s with { B = s.B.Select(v => (float)(Half)v).ToArray(), A = s.A.Select(v => (float)(Half)v).ToArray() };
    private static readonly Site Emb = Half16(MakeEmbedding(V, H, rank: 5, scale: 1.5f, seed: 101, amp: 0.5f));

    private IEmbeddingModel Load(SyntheticEncoderGguf.Dims d, Func<string, float[], float[]>? transform = null)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = Path.Combine(_dir, $"enc{_n++}.gguf");
        SyntheticEncoderGguf.Write(path, d, transform: transform, weightType: QuantizationType.F16);
        var gguf = GgufFile.Open(path);
        _owned.Add(gguf);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        IEmbeddingModel vk;
        if (d.Arch == "gemma-embedding") { var g = VulkanGemmaEmbeddingModel.LoadFromGguf(gguf, config, spv); g.RawHiddenForTests = true; vk = g; }
        else vk = VulkanBertEncoderModel.LoadFromGguf(gguf, config, spv);
        _owned.Add((IDisposable)vk);
        return vk;
    }

    private static void SetMutant(IEmbeddingModel m, ModelSiteLoraMutant mu)
    {
        if (m is VulkanBertEncoderModel b) b.EmbeddingLora.Mutant = mu; else ((VulkanGemmaEmbeddingModel)m).EmbeddingLora.Mutant = mu;
    }
    private static long Applied(IEmbeddingModel m) => m is VulkanBertEncoderModel b ? b.EmbeddingLora.AppliedRows : ((VulkanGemmaEmbeddingModel)m).EmbeddingLora.AppliedRows;

    private static float[] Hidden(IEmbeddingModel m, int[] tokens, ILoraAdapter? adapter)
    {
        using var t = m.ForwardHidden(tokens, Enumerable.Range(0, tokens.Length).ToArray(), 0, adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, tokens.Length * H).ToArray();
    }

    private static float[][] All(IEmbeddingModel m, ILoraAdapter? a) => Docs.Select(d => Hidden(m, d, a)).ToArray();
    private static float WorstAll(float[][] x, float[][] y) => x.Zip(y, (p, q) => Worst(p, q)).Max();
    private static Func<string, float[], float[]> EmbMerge(Site s, Func<string, float[], float[]>? inner = null) => (name, w) =>
    {
        if (inner is not null) w = inner(name, w);
        if (name != "token_embd.weight") return w;
        return ModelSiteLoraVkHarness.Merge((float[])w.Clone(), s, V, H);   // plain: W + s dW; DoRA: g (.) (W + s dW)
    };

    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void Embedding_MatchesMergedWeights(string flavour)
    {
        var d = DimsOf(flavour);
        var plain = Load(d);
        var merged = Load(d, EmbMerge(Emb));
        using var ad = ToAdapter("emb", 5, 7.5f, Emb);
        float[][] baseline = All(plain, null), oracle = All(merged, null), runtime = All(plain, ad);
        float effect = WorstAll(oracle, baseline), err = WorstAll(oracle, runtime);
        Console.WriteLine($"{flavour} embedding: runtime vs merged {err:E3} (adapter effect {effect:E3}, rows applied {Applied(plain)})");
        Assert.True(effect > 1e-2f, $"fixture too weak: effect {effect:E2}");
        Assert.True(Applied(plain) > 0, "the embedding hook never ran");
        Assert.True(err <= 0.02f * effect, $"{flavour}: runtime vs merged {err:E3} (effect {effect:E3})");
    }

    /// <summary>The embedding site beside layer sites (rank 7, other scale): both apply, against the merged-weights model carrying both.</summary>
    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void EmbeddingBesideLayerSites_MatchesMergedWeights(string flavour)
    {
        var d = DimsOf(flavour);
        var plain = Load(d);
        using var layers = SyntheticEncoderGguf.BuildAdapter(d, 7, alpha: 11f, seed: 77);
        var merged = Load(d, EmbMerge(Emb, SyntheticEncoderGguf.MergeTransform(layers, d)));
        using var both = SyntheticEncoderGguf.BuildAdapter(d, 7, alpha: 11f, seed: 77);
        AddModelSite(both, Emb);
        float[][] baseline = All(plain, null), oracle = All(merged, null), runtime = All(plain, both);
        float effect = WorstAll(oracle, baseline), err = WorstAll(oracle, runtime);
        Console.WriteLine($"{flavour} embedding + layer sites: runtime vs merged {err:E3} (effect {effect:E3})");
        Assert.True(effect > 1e-2f);
        Assert.True(err <= 0.05f * effect, $"{flavour}: runtime vs merged {err:E3} (effect {effect:E3})");
    }

    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void ScaleZero_IsBitIdentical(string flavour)
    {
        var plain = Load(DimsOf(flavour));
        using var zero = ToAdapter("z", 5, 7.5f, Emb with { Scale = 0f });
        var a = All(plain, null); var b = All(plain, zero);
        Assert.Equal(a.SelectMany(x => x).Select(BitConverter.SingleToInt32Bits), b.SelectMany(x => x).Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(0, Applied(plain));
    }

    [SkippableTheory]
    [MemberData(nameof(FlavourMutants))]
    public void Mutant_BreaksTheMergedWeightsOracle(string flavour, string mutantName)
    {
        var d = DimsOf(flavour);
        var plain = Load(d);
        var merged = Load(d, EmbMerge(Emb));
        using var ad = ToAdapter("emb", 5, 7.5f, Emb);
        float[][] oracle = All(merged, null), good = All(plain, ad);
        SetMutant(plain, Enum.Parse<ModelSiteLoraMutant>(mutantName));
        float[][] bad = All(plain, ad);
        SetMutant(plain, ModelSiteLoraMutant.None);
        float okErr = WorstAll(oracle, good), badErr = WorstAll(oracle, bad);
        Console.WriteLine($"{flavour} {mutantName}: real {okErr:E3}, mutant {badErr:E3}");
        Assert.True(badErr > 20f * Math.Max(okErr, 1e-5f) && badErr > 1e-2f, $"{mutantName}: not noticed (real {okErr:E3}, mutant {badErr:E3})");
    }

    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void AnLmHeadSite_IsRefusedByName_AnEncoderHasNoHead(string flavour)
    {
        var plain = Load(DimsOf(flavour));
        var head = Half16(MakeHead(V, H, rank: 3, scale: 0.5f, seed: 102));
        using var ad = ToAdapter("head", 3, 1.5f, head);
        var ex = Assert.Throws<LoraNotSupportedException>(() => Hidden(plain, Docs[0], ad));
        Assert.Contains("lm_head", ex.Message, StringComparison.Ordinal);
    }

    // ── DoRA at the embedding site (#2333 phase 2): g on the host row, before the type / position sum ──────────────

    private static readonly Site EmbD = Emb.WithMagnitude(V, H, 101);

    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void Dora_Embedding_MatchesTheMergedDoraModel(string flavour)
    {
        var d = DimsOf(flavour);
        var plain = Load(d);
        foreach (bool zero in new[] { false, true })
        {
            var site = zero ? EmbD with { Scale = 0f } : EmbD;
            var merged = Load(d, EmbMerge(site));
            using var ad = ToAdapter("dora", 5, 7.5f, site);
            float[][] baseline = All(plain, null), oracle = All(merged, null), runtime = All(plain, ad);
            float effect = WorstAll(oracle, baseline), err = WorstAll(oracle, runtime);
            Console.WriteLine($"{flavour} DoRA embedding scale0={zero}: runtime vs merged {err:E3} (effect {effect:E3}, rows {Applied(plain)})");
            Assert.True(effect > 1e-2f, $"fixture too weak (scale0={zero}): effect {effect:E2}");
            Assert.True(err <= 0.02f * effect, $"{flavour} scale0={zero}: runtime vs merged {err:E3} (effect {effect:E3})");
        }
        Assert.True(Applied(plain) > 0);
    }

    [SkippableTheory]
    [MemberData(nameof(FlavourDoraMutants))]
    public void DoraMutant_BreaksTheMergedDoraOracle(string flavour, string mutantName)
    {
        var d = DimsOf(flavour);
        var plain = Load(d);
        var merged = Load(d, EmbMerge(EmbD));
        using var ad = ToAdapter("dora", 5, 7.5f, EmbD);
        float[][] oracle = All(merged, null), good = All(plain, ad);
        SetMutant(plain, Enum.Parse<ModelSiteLoraMutant>(mutantName));
        float[][] bad = All(plain, ad);
        SetMutant(plain, ModelSiteLoraMutant.None);
        float okErr = WorstAll(oracle, good), badErr = WorstAll(oracle, bad);
        Console.WriteLine($"{flavour} DoRA {mutantName}: real {okErr:E3}, mutant {badErr:E3}");
        Assert.True(badErr > 20f * Math.Max(okErr, 1e-5f) && badErr > 1e-2f, $"{mutantName}: not noticed (real {okErr:E3}, mutant {badErr:E3})");
    }

    public static IEnumerable<object[]> FlavourDoraMutants() => Flavours().SelectMany(f => new[] { ModelSiteLoraMutant.DoraDropG, ModelSiteLoraMutant.DoraShiftedG }.Select(m => new object[] { f[0], m.ToString() }));

    [SkippableTheory]
    [MemberData(nameof(Flavours))]
    public void Dora_OnALayerSite_IsStillRefusedByName(string flavour)
    {
        var d = DimsOf(flavour);
        var plain = Load(d);
        using var ad = ToAdapter("mixed", 5, 7.5f, EmbD);
        nint a = LoraAdapter.AllocAligned(H * 2), b = LoraAdapter.AllocAligned(H * 2), mag = LoraAdapter.AllocAligned(H);
        new Span<float>((void*)a, H * 2).Fill(0.01f); new Span<float>((void*)b, H * 2).Fill(0.01f); new Span<float>((void*)mag, H).Fill(1f);
        ad.AddLayerWeights(0, "q_proj", new LoraLayerWeights(a, b, H, H, SiteRank: 2, SiteScale: 1f, MagnitudeHandle: mag));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Hidden(plain, Docs[0], ad));
        Assert.Contains("DoRA", ex.Message, StringComparison.Ordinal);
    }
}
