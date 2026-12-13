using System.Text.Json;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Per-site rank and scale (#2172) on the MODEL-level sites of #2173 (<c>embed_tokens</c>, <c>lm_head</c>): an embedding or head site whose resolved rank or scale differs from
/// the adapter's must carry its own <c>SiteRank</c> / <c>SiteScale</c>, and one with the LARGEST rank must set the adapter-level maximum. Without it the embedding site would be
/// read at the adapter's rank (a mis-strided read of its factors) and scale.
/// </summary>
public sealed class ModelLevelSitesPerSiteRankTests : IDisposable
{
    private const int Vocab = 7, Hidden = 6;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-modelsite-rank-{Guid.NewGuid():N}");
    public ModelLevelSitesPerSiteRankTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { } }

    private static float[] Fill(int seed, int n) { var r = new System.Random(seed); return Enumerable.Range(0, n).Select(_ => (float)r.NextDouble() - 0.5f).ToArray(); }

    private string WritePeft(int globalRank, double alpha, int qRank, int embRank, int headRank, Dictionary<string, int>? rankPattern, Dictionary<string, double>? alphaPattern)
    {
        string dir = Path.Combine(_scratch, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(new Dictionary<string, object?>
        {
            ["r"] = globalRank, ["lora_alpha"] = alpha, ["target_modules"] = new[] { "q_proj", "embed_tokens", "lm_head" }, ["task_type"] = "CAUSAL_LM", ["use_rslora"] = false, ["use_dora"] = false,
            ["rank_pattern"] = rankPattern ?? new Dictionary<string, int>(), ["alpha_pattern"] = alphaPattern ?? new Dictionary<string, double>(),
        }));
        var b = new SafetensorsFixtureBuilder();
        b.AddFloat32("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", [qRank, Hidden], Fill(1, qRank * Hidden));
        b.AddFloat32("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", [Hidden, qRank], Fill(2, Hidden * qRank));
        b.AddFloat32("base_model.model.model.embed_tokens.lora_embedding_A", [embRank, Vocab], Fill(3, embRank * Vocab));
        b.AddFloat32("base_model.model.model.embed_tokens.lora_embedding_B", [Hidden, embRank], Fill(4, Hidden * embRank));
        b.AddFloat32("base_model.model.lm_head.lora_A.weight", [headRank, Hidden], Fill(5, headRank * Hidden));
        b.AddFloat32("base_model.model.lm_head.lora_B.weight", [Vocab, headRank], Fill(6, Vocab * headRank));
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    [Fact]
    public void Peft_EmbeddingAndHeadSites_CarryTheirOwnRankAndScale()
    {
        // Global r=4 / alpha 8 (scale 2). embed_tokens: rank 2 (scale 4); lm_head: rank 3 with alpha 9 (scale 3).
        string dir = WritePeft(4, 8, qRank: 4, embRank: 2, headRank: 3, new() { ["embed_tokens"] = 2, ["lm_head"] = 3 }, new() { ["lm_head"] = 9 });
        using var a = PeftAdapterLoader.LoadFromDirectory("p", dir);
        ILoraAdapter v = a;
        Assert.Equal(4, a.Rank);
        var q = a.GetLayerWeights(0, "q_proj")!.Value;
        var emb = a.GetLayerWeights(LoraAdapter.ModelLayerIndex, "embed_tokens")!.Value;
        var head = a.GetLayerWeights(LoraAdapter.ModelLayerIndex, "lm_head")!.Value;
        Assert.Equal((4, 2f), (v.RankFor(in q), v.ScaleFor(in q)));
        Assert.Equal((2, 4f), (v.RankFor(in emb), v.ScaleFor(in emb)));
        Assert.Equal((3, 3f), (v.RankFor(in head), v.ScaleFor(in head)));
    }

    [Fact]
    public void Peft_AnEmbeddingSiteWithTheLargestRank_SetsTheAdapterMaximum()
    {
        // Every linear site is rank 2; the embedding is rank 5 via rank_pattern. The adapter-level rank (the scratch size every host sizes from) must be 5, not 2.
        string dir = WritePeft(2, 4, qRank: 2, embRank: 5, headRank: 2, new() { ["embed_tokens"] = 5 }, null);
        using var a = PeftAdapterLoader.LoadFromDirectory("p", dir);
        Assert.Equal(5, a.Rank);
        ILoraAdapter v = a;
        var emb = a.GetLayerWeights(LoraAdapter.ModelLayerIndex, "embed_tokens")!.Value;
        var q = a.GetLayerWeights(0, "q_proj")!.Value;
        Assert.Equal(5, v.RankFor(in emb));
        Assert.Equal(2, v.RankFor(in q));
        Assert.Equal(0.8f, v.ScaleFor(in emb), 5);   // alpha 4 / rank 5
        Assert.Equal(2f, v.ScaleFor(in q));          // alpha 4 / rank 2
    }

    [Fact]
    public void Peft_AMismatchedEmbeddingRank_IsRefusedByName()
    {
        string dir = WritePeft(4, 8, qRank: 4, embRank: 3, headRank: 4, new() { ["embed_tokens"] = 2 }, null);   // tensors say 3, the pattern says 2
        var ex = Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("p", dir));
        Assert.Contains("embed_tokens", ex.Message, StringComparison.Ordinal);
    }
}
