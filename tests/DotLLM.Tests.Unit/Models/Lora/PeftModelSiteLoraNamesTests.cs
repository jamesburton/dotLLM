using System.Text.Json;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// The embedding / LM-head LoRA tensor NAMES of every architecture family (#2334, #2344). The fixture <c>peft_model_site_names.json</c> is written by the REAL peft
/// (<c>scripts/lora/peft_model_site_names.py</c>): real HF Mamba / LFM2 / Qwen3 / Gemma 3 / Bert modules where transformers ships them, module names read from the real checkpoint headers
/// (Olala, Inkling 2) or modeling code (Nemotron-H) otherwise. Every site must load as a model-level site of the right shape; a look-alike tensor no host can apply is refused BY NAME.
/// </summary>
public sealed class PeftModelSiteLoraNamesTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-lora-names-{Guid.NewGuid():N}");
    public PeftModelSiteLoraNamesTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { } }

    private static JsonDocument Fixture()
    {
        string? d = AppContext.BaseDirectory;
        while (d is not null && !Directory.Exists(Path.Combine(d, "scripts", "lora"))) d = Path.GetDirectoryName(d);
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(d!, "scripts", "lora", "fixtures", "peft_model_site_names.json")));
    }

    public static IEnumerable<object[]> Families() { using var d = Fixture(); foreach (var f in d.RootElement.GetProperty("families").EnumerateObject()) yield return [f.Name]; }

    private string Write(IEnumerable<(string Name, int[] Shape)> tensors)
    {
        string dir = Path.Combine(_scratch, Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), "{\"peft_type\":\"LORA\",\"r\":3,\"lora_alpha\":6,\"target_modules\":[\"embed_tokens\",\"lm_head\"],\"lora_dropout\":0.0}");
        var b = new SafetensorsFixtureBuilder();
        foreach (var (n, s) in tensors) b.AddFloat32(n, s, 0.01f);
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    private static List<(string Name, int[] Shape)> TensorsOf(string family, out int vocab, out int hidden)
    {
        using var d = Fixture();
        var f = d.RootElement.GetProperty("families").GetProperty(family);
        vocab = f.GetProperty("vocab").GetInt32(); hidden = f.GetProperty("hidden").GetInt32();
        return f.GetProperty("tensors").EnumerateObject().Select(t => (t.Name, t.Value.EnumerateArray().Select(x => x.GetInt32()).ToArray())).ToList();
    }

    [Theory]
    [MemberData(nameof(Families))]
    public void RealPeftNames_LoadAsModelSites_OfTheRightShape(string family)
    {
        var tensors = TensorsOf(family, out int vocab, out int hidden);
        using var adapter = PeftAdapterLoader.LoadFromDirectory(family, Write(tensors));
        bool hasEmb = tensors.Any(t => t.Name.Contains("lora_embedding_A", StringComparison.Ordinal));
        bool hasHead = tensors.Any(t => t.Name.Contains("lora_A", StringComparison.Ordinal));
        Assert.True(hasEmb);   // every family carries the embedding site
        var emb = adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite);
        var head = adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite);
        Assert.NotNull(emb);
        Assert.Equal((vocab, hidden), (emb!.Value.InputDim, emb.Value.OutputDim));
        Assert.Equal(hasHead, head is not null);
        if (head is { } h) Assert.Equal((hidden, vocab), (h.InputDim, h.OutputDim));
        // the frozen base tables peft saved next to the factors (transformers models) are not LoRA factors and not entries
        Assert.Equal(1 + (hasHead ? 1 : 0), adapter.EnumerateWeights()!.Count(e => e.Layer == LoraAdapter.ModelLayerIndex));
    }

    [Fact]
    public void FamiliesFixture_CoversEveryHostFamily()
    {
        using var d = Fixture();
        var names = d.RootElement.GetProperty("families").EnumerateObject().Select(p => p.Name).ToHashSet();
        foreach (string need in new[] { "mamba", "mamba3", "nemotron_h", "lfm2", "qwen3", "qwen35_multimodal", "olala", "inkling2", "bert", "gemma3_text_tower_bare" })
            Assert.Contains(need, names);
    }

    [Fact]
    public void BaseTableCopy_OfAResizedVocabulary_IsRefusedByName()
    {
        var tensors = TensorsOf("qwen3", out int vocab, out int hidden);
        for (int i = 0; i < tensors.Count; i++)
            if (tensors[i].Name.EndsWith("embed_tokens.base_layer.weight", StringComparison.Ordinal)) tensors[i] = (tensors[i].Name, [vocab + 1, hidden]);
        var ex = Assert.Throws<NotSupportedException>(() => PeftAdapterLoader.LoadFromDirectory("m", Write(tensors)));
        Assert.Contains("embed_tokens.base_layer.weight", ex.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("base_model.model.model.embed_tokens_per_layer.lora_embedding_A", new[] { 3, 40 })]       // Gemma 4 per-layer embeddings
    [InlineData("base_model.model.model.value_embedding.0.lora_embedding_A", new[] { 3, 23 })]            // Olala value embeddings
    [InlineData("base_model.model.embeddings.token_type_embeddings.lora_embedding_A", new[] { 3, 2 })]    // BERT token types
    [InlineData("base_model.model.model.output_layer.lora_A.weight", new[] { 3, 16 })]                     // a head no host has
    [InlineData("base_model.model.model.embedding.weight", new[] { 23, 10 })]                              // Olala replacement table
    [InlineData("base_model.model.backbone.embeddings.weight", new[] { 23, 10 })]                          // Mamba replacement table
    [InlineData("base_model.model.model.llm.unembed.weight", new[] { 23, 10 })]                            // Inkling 2 replacement head
    public void LookAlikeTensors_NoHostCanApply_AreRefusedByName(string name, int[] shape)
    {
        var tensors = TensorsOf("olala", out _, out _);
        tensors.Add((name, shape));
        var ex = Assert.ThrowsAny<Exception>(() => PeftAdapterLoader.LoadFromDirectory("m", Write(tensors)));
        Assert.True(ex is NotSupportedException or InvalidDataException, ex.GetType().Name);
        Assert.Contains(name, ex.Message, StringComparison.Ordinal);
    }
}
