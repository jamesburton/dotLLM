using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;
using DotLLM.Core.Vision;
using DotLLM.Engine;
using DotLLM.Models.Vision;
using DotLLM.Tests.Unit.Vision;
using DotLLM.Tokenizers;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using Fixture = DotLLM.Tests.Unit.Vulkan.VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// An image request with a vision-only LoRA adapter on a VULKAN text model (issue #2170): the 2-layer synthetic Qwen3.5 hybrid on <see cref="VulkanQwen3HybridDenseTransformerModel"/>,
/// the synthetic Qwen3-VL tower on the Vulkan ViT (<see cref="VulkanQwenVlVisionEncoder"/>: native deltas, no CPU substitution), through <see cref="TextGenerator"/>. The engine strips a vision-only
/// adapter from the text graph (the model never sees it), and the adapter's whole effect is in the image embeddings the Vulkan tower produced under it.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanVisionLoraEndToEndTests(ITestOutputHelper output) : IDisposable
{
    private const int Placeholder = 7;
    private readonly List<string> _files = [];
    private readonly List<IDisposable> _disposables = [];

    public void Dispose()
    {
        for (int i = _disposables.Count - 1; i >= 0; i--) _disposables[i].Dispose();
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
        public required VulkanQwen3HybridDenseTransformerModel Model;
        public required TextGenerator Generator;
        public required SyntheticVisionTower Tower;
        public required VulkanQwenVlVisionEncoder Encoder;
        public required DecodedImage Image;
    }

    private Rig Build(int seed)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var fx = Fixture.Build(seed, QuantizationType.Q4_1);
        _disposables.Add(fx);
        var device = VulkanDevice.Create();
        _disposables.Add(device);
        var model = VulkanQwen3HybridDenseTransformerModel.BuildFromPrebuiltWeights(
            device, fx.DenseConfig, fx.DenseLayers, fx.OutputNormWeight, fx.OutputWeightPtr, QuantizationType.Q4_1, 8, fx.DenseConfig.HiddenSize, fx.TokenEmbedPtr, QuantizationType.F32, spvDir);
        _disposables.Add(model);
        var tower = SyntheticVisionTower.Qwen(seed + 1, mid: 4608, projDim: fx.DenseConfig.HiddenSize);
        string path = tower.Write(SyntheticVisionTower.MatFormat.F16); _files.Add(path);
        var encoder = VulkanQwenVlVisionEncoder.Load(device, path, spvDir, ImageOverLimit.Refuse, VisionEmbedPrecision.F32);
        _disposables.Add(encoder);
        var gen = new TextGenerator(model, new WordTokenizer(), kvCacheFactory: (cfg, size) => model.CreateKvCache(size));
        return new Rig { Model = model, Generator = gen, Tower = tower, Encoder = encoder, Image = SyntheticVisionTower.Image(64, 64) };
    }

    private static InferenceOptions Options(ImageEmbeddings emb) => new() { MaxTokens = 6, Temperature = 0, Images = [emb], ImagePlaceholderTokenId = Placeholder };

    private static bool Differs(ImageEmbeddings x, ImageEmbeddings y)
    {
        var a = x.Rows; var b = y.Rows;
        for (int i = 0; i < a.Length; i++) if (a[i] != b[i]) return true;
        return false;
    }

    [SkippableFact]
    public void ImageRequest_OnAVulkanTextModel_ChangesOnlyBecauseOfAVisionSideAdapter_EncodedNatively()
    {
        var rig = Build(2270);
        long fallbacksBefore = VisionLoraFallback.Count;
        using var adapter = rig.Tower.Adapter(5, rank: 4, strength: 0.4f);
        Assert.Empty(adapter.EnumerateWeights()!);
        Assert.True(rig.Encoder.SupportsVisionLora);

        var hit = new List<string>();
        rig.Encoder.LoraTap = hit.Add;
        using var baseEmb = rig.Encoder.Encode(rig.Image);
        using var adaptedEmb = rig.Encoder.Encode(rig.Image, adapter);
        Assert.NotEmpty(hit);                                         // the Vulkan ViT applied the deltas itself
        Assert.Equal(fallbacksBefore, VisionLoraFallback.Count);      // and nothing was handed to the CPU tower
        Assert.True(Differs(baseEmb, adaptedEmb), "the adapter did not move the Vulkan image embeddings");

        rig.Model.ResetSequenceState();
        var baseOut = rig.Generator.Generate("3 7 4", Options(baseEmb));
        rig.Model.ResetSequenceState();
        var baseAgain = rig.Generator.Generate("3 7 4", Options(baseEmb));
        rig.Model.ResetSequenceState();
        var adapted = rig.Generator.Generate("3 7 4", Options(adaptedEmb), adapter: adapter);
        output.WriteLine($"base: {baseOut.Text}   adapted: {adapted.Text}");
        Assert.Equal(baseOut.GeneratedTokenIds, baseAgain.GeneratedTokenIds);
        Assert.NotEqual(baseOut.GeneratedTokenIds, adapted.GeneratedTokenIds);

        // the engine strips the vision-only adapter from the text graph: a text-only request under it is the base request (the Vulkan model never receives it)
        rig.Model.ResetSequenceState();
        var textBase = rig.Generator.Generate("3 4 5", new InferenceOptions { MaxTokens = 4, Temperature = 0 });
        rig.Model.ResetSequenceState();
        var textUnder = rig.Generator.Generate("3 4 5", new InferenceOptions { MaxTokens = 4, Temperature = 0 }, adapter: adapter);
        Assert.Equal(textBase.GeneratedTokenIds, textUnder.GeneratedTokenIds);
    }

    [SkippableFact]
    public void VulkanTextModel_RefusesEmbeddingsFromAnotherAdapterOrTheBaseTower()
    {
        var rig = Build(2271);
        using var a = rig.Tower.Adapter(5, rank: 2, strength: 0.4f);
        using var b = rig.Tower.Adapter(6, rank: 2, strength: 0.4f);
        using var baseEmb = rig.Encoder.Encode(rig.Image);
        using var aEmb = rig.Encoder.Encode(rig.Image, a);
        Assert.Contains("base vision tower", Assert.Throws<InvalidOperationException>(() => rig.Generator.Generate("3 7 4", Options(baseEmb), adapter: a)).Message, StringComparison.Ordinal);
        Assert.Contains("encoded under a vision-tower LoRA adapter", Assert.Throws<InvalidOperationException>(() => rig.Generator.Generate("3 7 4", Options(aEmb))).Message, StringComparison.Ordinal);
        Assert.Contains("different vision-tower", Assert.Throws<InvalidOperationException>(() => rig.Generator.Generate("3 7 4", Options(aEmb), adapter: b)).Message, StringComparison.Ordinal);
        rig.Model.ResetSequenceState();
        Assert.NotNull(rig.Generator.Generate("3 7 4", Options(aEmb), adapter: a));
    }
}
