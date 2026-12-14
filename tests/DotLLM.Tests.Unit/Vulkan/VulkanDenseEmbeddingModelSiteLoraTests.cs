using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.SafeTensors;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Adapters on the dense host's embedding-extraction entries (<c>ForwardHidden</c> / <c>ForwardHiddenForPooling</c>, the Qwen3-Embedding route; #2333, Radeon 8060S): the layer sites and the token-embedding site
/// apply (merged-weights oracle over a table AND a q_proj rebuilt as <c>W + scale * delta</c>), for every pooling row selection (all / last / first); an <c>lm_head</c> entry is refused by name (these entries run no
/// head); a DoRA magnitude on the embedding site is refused by name; scale 0 is bit-identical. Vocab 301, hidden 32, embedding rank 5, q_proj rank 7.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanDenseEmbeddingModelSiteLoraTests : IDisposable
{
    private const int Vocab = 301, Hidden = 32, Heads = 2, HeadDim = 16, Inter = 48, Layers = 2;
    private static readonly int[][] Docs = [[1, 5, 9, 300, 299, 64], [63, 128, 3], [7, 7, 250, 2, 1, 4, 299]];
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-vk-embpool-{Guid.NewGuid():N}");
    public VulkanDenseEmbeddingModelSiteLoraTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { } }

    private static Site Half16(Site s) => s with { B = s.B.Select(v => (float)(Half)v).ToArray(), A = s.A.Select(v => (float)(Half)v).ToArray() };
    private static readonly Site Emb = Half16(MakeEmbedding(Vocab, Hidden, rank: 5, scale: 1.3f, seed: 111));
    private static readonly Site Q = Half16(new Site("q_proj", Hidden, Heads * HeadDim, 7, 1.0f, Rnd(new Random(112), 7 * Hidden, 0.3f), Rnd(new Random(113), Heads * HeadDim * 7, 0.3f)));

    private static ModelConfig Config(Architecture arch = Architecture.Llama) => new()
    {
        Architecture = arch, VocabSize = Vocab, HiddenSize = Hidden, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = Heads, HeadDim = HeadDim,
        MaxSequenceLength = 64, NormEpsilon = 1e-5f, TiedEmbeddings = false, RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: HeadDim, Type: RoPEType.Norm),
    };

    private string Write(float[]? embDelta, float[]? qDelta)
    {
        var rng = new Random(42);
        var b = new SafetensorsFixtureBuilder();
        float[] emb = Rnd(rng, Vocab * Hidden, 0.2f);
        if (embDelta is not null) for (int i = 0; i < emb.Length; i++) emb[i] += embDelta[i];
        b.AddFloat32("model.embed_tokens.weight", [Vocab, Hidden], emb);
        b.AddFloat32("model.norm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
        for (int l = 0; l < Layers; l++)
        {
            b.AddFloat32($"model.layers.{l}.input_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            b.AddFloat32($"model.layers.{l}.post_attention_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            foreach (var (n, o, i) in new[] { ("self_attn.q_proj", Heads * HeadDim, Hidden), ("self_attn.k_proj", Heads * HeadDim, Hidden), ("self_attn.v_proj", Heads * HeadDim, Hidden),
                                              ("self_attn.o_proj", Hidden, Heads * HeadDim), ("mlp.gate_proj", Inter, Hidden), ("mlp.up_proj", Inter, Hidden), ("mlp.down_proj", Hidden, Inter) })
            {
                float[] w = Rnd(rng, o * i, 0.15f);
                if (n == "self_attn.q_proj" && qDelta is not null) for (int k = 0; k < w.Length; k++) w[k] += qDelta[k];
                b.AddFloat32($"model.layers.{l}.{n}.weight", [o, i], w);
            }
        }
        b.AddFloat32("lm_head.weight", [Vocab, Hidden], Rnd(rng, Vocab * Hidden, 0.2f));
        string path = Path.Combine(_scratch, $"m-{Guid.NewGuid():N}.safetensors");
        b.WriteTo(path);
        return path;
    }

    private static float[] Pool(VulkanTransformerModel m, PoolingType pooling, ILoraAdapter? adapter)
    {
        var all = new List<float>();
        m.ForwardHiddenForPooling(Docs, pooling, (_, row) => all.AddRange(row.ToArray()), 0, adapter);
        return all.ToArray();
    }

    private LoraAdapter Adapter(bool emb, bool q)
    {
        var ad = new LoraAdapter("pool", 7, 7f, ["q_proj"]);
        if (emb) AddModelSite(ad, Emb);
        if (q)
            for (int l = 0; l < Layers; l++)
            {
                nint b = LoraAdapter.AllocAligned(Q.B.Length), a = LoraAdapter.AllocAligned(Q.A.Length);
                Q.B.CopyTo(new Span<float>((void*)b, Q.B.Length)); Q.A.CopyTo(new Span<float>((void*)a, Q.A.Length));
                ad.AddLayerWeights(l, "q_proj", new LoraLayerWeights(a, b, Q.In, Q.Out, SiteRank: Q.Rank, SiteScale: Q.Scale));
            }
        return ad;
    }

    public static IEnumerable<object[]> Poolings() => [[PoolingType.Mean], [PoolingType.Last], [PoolingType.Cls]];

    [SkippableTheory]
    [MemberData(nameof(Poolings))]
    public void EmbeddingAndLayerSite_MatchMergedWeights_ForEveryPoolingRowSelection(PoolingType pooling)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var ad = Adapter(emb: true, q: true);
        string basePath = Write(null, null), mergedPath = Write(Emb.MergedTable(Vocab, Hidden), Q.MergedTable(Heads * HeadDim, Hidden));
        float[] baseline, runtime, oracle;
        using (var sf = SafetensorsFile.Open(basePath))
        using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(), spv))
        {
            baseline = Pool(m, pooling, null);
            runtime = Pool(m, pooling, ad);
            Assert.True(m.ModelSiteApplied.Embedding > 0, "the embedding hook never ran on the extraction entry");
        }
        using (var sf = SafetensorsFile.Open(mergedPath))
        using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(), spv)) oracle = Pool(m, pooling, null);
        float effect = Worst(oracle, baseline), err = Worst(oracle, runtime);
        Console.WriteLine($"{pooling}: runtime vs merged {err:E3} (adapter effect {effect:E3})");
        Assert.True(effect > 1e-2f, $"fixture too weak: {effect:E2}");
        Assert.True(err <= 1e-4f * Math.Max(1f, oracle.Max(MathF.Abs)), $"{pooling}: runtime vs merged {err:E3} (effect {effect:E3})");
    }

    /// <summary>DoRA at the embedding site on the extraction entry (#2333 phase 2): g (.) (E + s dE) against the merged-DoRA table, every pooling; scale 0 still rescales; a dropped / shifted g is noticed.</summary>
    [SkippableTheory]
    [MemberData(nameof(Poolings))]
    public void DoraEmbedding_MatchesTheMergedDoraTable_ForEveryPoolingRowSelection(PoolingType pooling)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        float[] baseTable = Rnd(new Random(42), Vocab * Hidden, 0.2f);   // Write(): the first draw of the seed-42 stream is the embedding table
        foreach (bool zero in new[] { false, true })
        {
            var site = zero ? EmbD with { Scale = 0f } : EmbD;
            using var ad = new LoraAdapter("pool-dora", 5, 6.5f, ["q_proj"]);
            AddModelSite(ad, site);
            float[] merged = site.DoraMergedTable(baseTable, Vocab, Hidden), delta = merged.Select((v, i) => v - baseTable[i]).ToArray();
            string basePath = Write(null, null), mergedPath = Write(delta, null);
            float[] baseline, runtime, dropped, shifted, oracle;
            using (var sf = SafetensorsFile.Open(basePath))
            using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(), spv))
            {
                baseline = Pool(m, pooling, null);
                runtime = Pool(m, pooling, ad);
                m.ModelSiteMutant = ModelSiteLoraMutant.DoraDropG; dropped = Pool(m, pooling, ad);
                m.ModelSiteMutant = ModelSiteLoraMutant.DoraShiftedG; shifted = Pool(m, pooling, ad);
                m.ModelSiteMutant = ModelSiteLoraMutant.None;
                Assert.True(m.ModelSiteDoraApplied.Embedding > 0, "the embedding g never ran on the extraction entry");
            }
            using (var sf = SafetensorsFile.Open(mergedPath))
            using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(), spv)) oracle = Pool(m, pooling, null);
            float effect = Worst(oracle, baseline), err = Worst(oracle, runtime), dropErr = Worst(oracle, dropped), shiftErr = Worst(oracle, shifted);
            Console.WriteLine($"{pooling} DoRA scale0={zero}: runtime vs merged {err:E3} (effect {effect:E3}); dropped-g {dropErr:E3}, shifted-g {shiftErr:E3}");
            Assert.True(effect > 1e-2f);
            Assert.True(err <= 1e-4f * Math.Max(1f, oracle.Max(MathF.Abs)), $"{pooling} scale0={zero}: runtime vs merged {err:E3}");
            Assert.True(dropErr > 100f * Math.Max(err, 1e-6f) && dropErr > 1e-3f, $"dropped g not noticed ({dropErr:E3} vs {err:E3})");
            Assert.True(shiftErr > 100f * Math.Max(err, 1e-6f) && shiftErr > 1e-3f, $"shifted g not noticed ({shiftErr:E3} vs {err:E3})");
        }
    }

    private static readonly Site EmbD = Emb.WithMagnitude(Vocab, Hidden, 101);

    /// <summary>The packed multi-document forward runs with the adapter: its rows equal the same documents run one at a time under the same adapter.</summary>
    [SkippableFact]
    public void PackedDocuments_WithAdapter_MatchOneDocumentAtATime()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var ad = Adapter(emb: true, q: true);
        using var sf = SafetensorsFile.Open(Write(null, null));
        using var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(Architecture.Qwen), spv);   // the packed path is Qwen-only
        float[] packed = Pool(m, PoolingType.Mean, ad);
        Skip.If(m.PackedEmbedForwards == 0, "the packed path is not available on this device / fixture (coopmat flash attention)");
        var single = new List<float>();
        foreach (var d in Docs) m.ForwardHiddenForPooling([d], PoolingType.Mean, (_, row) => single.AddRange(row.ToArray()), 0, ad);
        float err = Worst(packed, single.ToArray());
        Console.WriteLine($"packed vs one-at-a-time under the adapter: {err:E3}");
        Assert.True(err <= 1e-4f, $"packed vs single {err:E3}");
    }

    [SkippableFact]
    public void ScaleZero_IsBitIdentical_AndAnLmHeadSite_IsRefusedByName()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var sf = SafetensorsFile.Open(Write(null, null));
        using var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(), spv);
        using var zero = ToAdapter("z", 5, 6.5f, Emb with { Scale = 0f });
        float[] a = Pool(m, PoolingType.Mean, null), b = Pool(m, PoolingType.Mean, zero);
        Assert.Equal(a.Select(BitConverter.SingleToInt32Bits), b.Select(BitConverter.SingleToInt32Bits));
        using var head = ToAdapter("h", 3, 3f, Half16(MakeHead(Vocab, Hidden, rank: 3, scale: 0.7f, seed: 114)));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Pool(m, PoolingType.Mean, head));
        Assert.Contains("lm_head", ex.Message, StringComparison.Ordinal);
    }
}
