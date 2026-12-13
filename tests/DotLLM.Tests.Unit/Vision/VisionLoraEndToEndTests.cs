using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Vision;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.Vision;
using DotLLM.Tokenizers;
using Xunit;
using Xunit.Abstractions;
using Fixture = DotLLM.Tests.Unit.Vulkan.VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture;

namespace DotLLM.Tests.Unit.Vision;

/// <summary>
/// An image request through <see cref="TextGenerator"/> on the CPU Qwen3.5 hybrid (a 2-layer synthetic Bonsai-shaped text model) with a synthetic Qwen3-VL
/// vision tower (issue #2170). The adapter is VISION-ONLY (no text site), so the only way its text output can change is through the image embeddings the
/// vision tower produced under it; and the embeddings' adapter identity must match the request's (the cache-isolation guard).
/// </summary>
public sealed class VisionLoraEndToEndTests(ITestOutputHelper output) : IDisposable
{
    private const int Placeholder = 7;
    private readonly List<string> _files = [];
    private readonly List<IDisposable> _disposables = [];

    public void Dispose()
    {
        foreach (var d in _disposables) d.Dispose();
        foreach (var f in _files) File.Delete(f);
    }

    private sealed class WordTokenizer : ITokenizer
    {
        public int[] Encode(string text) => text.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray();
        public string Decode(ReadOnlySpan<int> ids) => string.Join(' ', ids.ToArray());
        public string Decode(ReadOnlySpan<int> ids, bool strip) => Decode(ids);
        public string DecodeToken(int id) => id.ToString();
        public int BosTokenId => 1;
        public int EosTokenId => -1;
        public int VocabSize => 8;
        public int CountTokens(string text) => Encode(text).Length;
    }

    private sealed class Rig
    {
        public required Qwen3HybridDenseTransformerModel Model;
        public required TextGenerator Generator;
        public required SyntheticVisionTower Tower;
        public required QwenVlVisionEncoder Encoder;
        public required DecodedImage Image;
    }

    private Rig Build(int seed)
    {
        var fx = Fixture.Build(seed, QuantizationType.Q4_1);
        _disposables.Add(fx);
        var model = Qwen3HybridDenseTransformerModel.BuildFromPrebuiltWeights(
            fx.DenseConfig, fx.DenseLayers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32, fx.OutputWeightPtr, QuantizationType.Q4_1, 8, fx.DenseConfig.HiddenSize);
        _disposables.Add(model);
        var tower = SyntheticVisionTower.Qwen(seed + 1, projDim: fx.DenseConfig.HiddenSize);
        string path = tower.Write(); _files.Add(path);
        var encoder = QwenVlVisionEncoder.Load(path, ThreadingConfig.SingleThreaded, ImageOverLimit.Refuse, VisionEmbedPrecision.F32);
        _disposables.Add(encoder);
        var gen = new TextGenerator(model, new WordTokenizer(), kvCacheFactory: (cfg, size) => new SimpleKvCache(model.AttentionLayerCount, 2, 64, size));
        return new Rig { Model = model, Generator = gen, Tower = tower, Encoder = encoder, Image = SyntheticVisionTower.Image(64, 64) };
    }

    private static InferenceOptions Options(ImageEmbeddings emb) => new() { MaxTokens = 6, Temperature = 0, Images = [emb], ImagePlaceholderTokenId = Placeholder };

    [Fact]
    public void ImageRequest_TextChangesOnlyBecauseOfAVisionSideAdapter()
    {
        var rig = Build(2170);
        const string prompt = "3 7 4";
        using var adapter = rig.Tower.Adapter(5, rank: 4, strength: 0.4f);
        Assert.Empty(adapter.EnumerateWeights()!);   // vision-only: the text graph has nothing to apply

        using var baseEmb = rig.Encoder.Encode(rig.Image);
        using var adaptedEmb = rig.Encoder.Encode(rig.Image, adapter);
        Assert.True(ImageDiffers(baseEmb, adaptedEmb), "the adapter did not move the image embeddings");

        var baseOut = rig.Generator.Generate(prompt, Options(baseEmb));
        var baseAgain = rig.Generator.Generate(prompt, Options(baseEmb));
        var adapted = rig.Generator.Generate(prompt, Options(adaptedEmb), adapter: adapter);
        var adaptedAgain = rig.Generator.Generate(prompt, Options(adaptedEmb), adapter: adapter);
        output.WriteLine($"base: {baseOut.Text}   adapted: {adapted.Text}");
        Assert.Equal(baseOut.GeneratedTokenIds, baseAgain.GeneratedTokenIds);        // deterministic: the difference below is the adapter, not noise
        Assert.Equal(adapted.GeneratedTokenIds, adaptedAgain.GeneratedTokenIds);
        Assert.NotEqual(baseOut.GeneratedTokenIds, adapted.GeneratedTokenIds);

        // The text weights are untouched: the same prompt with no image never sees the adapter's effect (text-only request under the adapter == base).
        long textOnlyBefore = VisionLoraFallback.TextOnlyCount;
        var textBase = rig.Generator.Generate("3 4 5", new InferenceOptions { MaxTokens = 4, Temperature = 0 });
        var textUnder = rig.Generator.Generate("3 4 5", new InferenceOptions { MaxTokens = 4, Temperature = 0 }, adapter: adapter);
        Assert.Equal(textBase.GeneratedTokenIds, textUnder.GeneratedTokenIds);
        Assert.True(VisionLoraFallback.TextOnlyCount > textOnlyBefore, "a vision-only adapter on a text-only request answered from the base model with no warning");
    }

    [Fact]
    public void EmbeddingsFromAnotherAdapterOrTheBaseTower_AreRefusedForTheRequest()
    {
        var rig = Build(2171);
        using var a = rig.Tower.Adapter(5, rank: 2, strength: 0.4f);
        using var b = rig.Tower.Adapter(6, rank: 2, strength: 0.4f);
        using var baseEmb = rig.Encoder.Encode(rig.Image);
        using var aEmb = rig.Encoder.Encode(rig.Image, a);

        // adapter request, base-tower rows
        Assert.Contains("base vision tower", Assert.Throws<InvalidOperationException>(() => rig.Generator.Generate("3 7 4", Options(baseEmb), adapter: a)).Message, StringComparison.Ordinal);
        // base request, adapted rows
        Assert.Contains("encoded under a vision-tower LoRA adapter", Assert.Throws<InvalidOperationException>(() => rig.Generator.Generate("3 7 4", Options(aEmb))).Message, StringComparison.Ordinal);
        // adapter B request, adapter A rows
        Assert.Contains("different vision-tower", Assert.Throws<InvalidOperationException>(() => rig.Generator.Generate("3 7 4", Options(aEmb), adapter: b)).Message, StringComparison.Ordinal);
        // controls: the matching combinations run
        Assert.NotNull(rig.Generator.Generate("3 7 4", Options(baseEmb)));
        Assert.NotNull(rig.Generator.Generate("3 7 4", Options(aEmb), adapter: a));
        // a text-only adapter does not change the rows, so base rows are valid under it
        using var textOnly = new DotLLM.Core.Lora.LoraAdapter("text-only", 1, 1, ["o_proj"]);
        Assert.NotNull(rig.Generator.Generate("3 7 4", Options(baseEmb), adapter: textOnly));
    }

    /// <summary>A mixed adapter (an attention-layer text site plus vision sites): both halves act, and the text half alone is not the whole effect.</summary>
    [Fact]
    public unsafe void MixedAdapter_AppliesTheTextSiteAndTheVisionSites_Together()
    {
        var rig = Build(2172);
        using var visionOnly = rig.Tower.Adapter(5, rank: 2, strength: 0.4f);
        using var mixed = rig.Tower.Adapter(5, rank: 2, strength: 0.4f);   // identical vision factors
        int d = rig.Model.Config.NumAttentionHeads * rig.Model.Config.HeadDim;   // o_proj input; hidden is the output
        var rng = new Random(9);
        nint bH = DotLLM.Core.Lora.LoraAdapter.AllocAligned(2L * d), aH = DotLLM.Core.Lora.LoraAdapter.AllocAligned((long)rig.Model.Config.HiddenSize * 2);
        for (int i = 0; i < 2 * d; i++) ((float*)bH)[i] = (float)(rng.NextDouble() - 0.5) * 0.2f;
        for (int i = 0; i < rig.Model.Config.HiddenSize * 2; i++) ((float*)aH)[i] = (float)(rng.NextDouble() - 0.5) * 2f;
        mixed.AddLayerWeights(1, "o_proj", new LoraLayerWeights(aH, bH, d, rig.Model.Config.HiddenSize, LoraWeightDType.F32));
        using var e1 = rig.Encoder.Encode(rig.Image, visionOnly);
        using var e2 = rig.Encoder.Encode(rig.Image, mixed);
        var vOnly = rig.Generator.Generate("3 7 4", Options(e1), adapter: visionOnly);
        var both = rig.Generator.Generate("3 7 4", Options(e2), adapter: mixed);
        output.WriteLine($"vision-only: {vOnly.Text}   mixed: {both.Text}");
        Assert.NotEqual(vOnly.GeneratedTokenIds, both.GeneratedTokenIds);
        // the vision-only adapter and the mixed one carry the same vision factors, so their embeddings coincide row for row (the text site changed the text graph only)
        Assert.False(ImageDiffers(e1, e2));
    }

    private static bool ImageDiffers(ImageEmbeddings x, ImageEmbeddings y)
    {
        var a = x.Rows; var b = y.Rows;
        for (int i = 0; i < a.Length; i++) if (a[i] != b[i]) return true;
        return false;
    }

    [Fact]
    public void VisionOnlyAdapter_OnATextOnlyRequest_WarnsOncePerRequestAndNamesTheAdapter()
    {
        var sink = new StringWriter();
        long before = VisionLoraFallback.TextOnlyCount;
        VisionLoraFallback.WarnTextOnly("my-vision-lora", sink);
        Assert.Equal(before + 1, VisionLoraFallback.TextOnlyCount);
        string text = sink.ToString();
        Assert.StartsWith("warning: [vision]", text);
        Assert.Contains("'my-vision-lora'", text);
        Assert.Contains("no image", text);
        Assert.Single(text.Split('\n', StringSplitOptions.RemoveEmptyEntries));
    }
}
