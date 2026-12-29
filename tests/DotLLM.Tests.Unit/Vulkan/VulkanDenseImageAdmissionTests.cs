using System.Reflection;
using System.Runtime.CompilerServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Vision;
using DotLLM.Engine;
using DotLLM.Tokenizers;
using DotLLM.Vulkan;
using Xunit;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// The dense <see cref="VulkanTransformerModel"/> implements <see cref="IImageInputModel"/> for EVERY architecture it hosts (#2447) but takes images only for Muse Glimmer (the twin of
/// <c>GenericHostImageAdmissionTests</c> for the CPU host). No device is needed: the refusals must run before any state is touched, so an instance whose constructor never ran (only
/// <c>Config</c> set) answers them, and CI runs these.
/// </summary>
public sealed class VulkanDenseImageAdmissionTests
{
    private static VulkanTransformerModel Host(Architecture arch, MuseGlimmerConfig? glimmer = null)
    {
        var model = (VulkanTransformerModel)RuntimeHelpers.GetUninitializedObject(typeof(VulkanTransformerModel));
        typeof(VulkanTransformerModel).GetField("<Config>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)!.SetValue(model, new ModelConfig
        {
            Architecture = arch, VocabSize = 32, HiddenSize = 64, IntermediateSize = 128, NumLayers = 1, NumAttentionHeads = 4, NumKvHeads = 4, HeadDim = 16,
            MaxSequenceLength = 64, NormEpsilon = 1e-5f, MuseGlimmer = glimmer,
        });
        return model;
    }

    private static unsafe LoraLayerWeights Factors(int rank, int inDim, int outDim)
    {
        nint b = LoraAdapter.AllocAligned((long)rank * inDim), a = LoraAdapter.AllocAligned((long)outDim * rank);
        for (int i = 0; i < rank * inDim; i++) ((float*)b)[i] = 0.01f * (i + 1);
        for (int i = 0; i < outDim * rank; i++) ((float*)a)[i] = 0.01f * (i + 1);
        return new LoraLayerWeights(a, b, inDim, outDim, LoraWeightDType.F32);
    }

    private static LoraAdapter Adapter(bool text)
    {
        var ad = new LoraAdapter(text ? "text-and-vision" : "vision-only", 2, 2, text ? ["q_proj", VisionLoraSites.Mm2] : [VisionLoraSites.Mm2]);
        ad.AddVisionWeights(0, VisionLoraSites.Mm2, Factors(2, 8, 6));
        if (text) ad.AddLayerWeights(0, "q_proj", Factors(2, 64, 64));
        return ad;
    }

    [Theory]
    [InlineData(Architecture.Llama)]
    [InlineData(Architecture.Mistral)]
    [InlineData(Architecture.Qwen)]
    public void OtherArchitectures_RefuseImages_ByName(Architecture arch)
    {
        IImageInputModel model = Host(arch);
        var ex = Assert.Throws<NotSupportedException>(model.EnsureImagesSupported);
        Assert.Contains(arch.ToString(), ex.Message, StringComparison.Ordinal);
        Assert.Contains("vision support", ex.Message, StringComparison.Ordinal);
        Assert.False(model.SupportsImageLora);
        using var emb = new ImageEmbeddings(1, 1, 64, "x");
        Assert.Throws<NotSupportedException>(() => model.ForwardWithImages([1], [0], -1, [new ImageSpan(0, emb)], null, true));
    }

    /// <summary>The CPU PR's bug (#2444 review): interface membership was read as "takes images", so this adapter was admitted and silently did nothing.</summary>
    [Fact]
    public void VisionOnlyAdapter_OnLlamaHost_IsRefused_NamingTheSite()
    {
        var model = Host(Architecture.Llama);
        Assert.IsAssignableFrom<IImageInputModel>(model);
        using var adapter = Adapter(text: false);
        Assert.True(VisionLoraSites.IsVisionOnly(adapter));
        var ex = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, adapter));
        Assert.Contains("mm.2", ex.Message, StringComparison.Ordinal);
        Assert.Contains("vision-only", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TextAndVisionAdapter_OnLlamaHost_IsRefused_NamingTheVisionSite()
    {
        using var adapter = Adapter(text: true);
        var ex = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(Host(Architecture.Llama), adapter));
        Assert.Contains("mm.2", ex.Message, StringComparison.Ordinal);
    }

    /// <summary>A Muse Glimmer host whose injection kernel is missing refuses with that reason, not as an unsupported architecture: the architecture check passed.</summary>
    [Fact]
    public void MuseGlimmerHost_PassesTheArchitectureCheck_AndRefusesOnlyForTheMissingKernel()
    {
        IImageInputModel model = Host(Architecture.MuseGlimmer, new MuseGlimmerConfig { LogitScale = 3f });
        Assert.True(model.SupportsImageLora);
        var ex = Assert.Throws<NotSupportedException>(model.EnsureImagesSupported);
        Assert.Contains("embed_inject_f16_f32.spv", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ImageRequest_ToLlamaHost_IsRefused_BeforeAnyKvCacheOrForward()
    {
        var model = Host(Architecture.Llama);
        int kvAllocations = 0;
        var gen = new TextGenerator(model, new WordTokenizer(), kvCacheFactory: (_, _) => { kvAllocations++; throw new InvalidOperationException("a KV cache was allocated"); });
        using var emb = new ImageEmbeddings(1, 1, 64, "synthetic");
        var ex = Assert.Throws<NotSupportedException>(() => gen.Generate("3 5 4", new InferenceOptions { MaxTokens = 2, Temperature = 0, Images = [emb], ImagePlaceholderTokenId = 5 }));
        Assert.Contains("vision support", ex.Message, StringComparison.Ordinal);
        Assert.Equal(0, kvAllocations);
    }

    private sealed class WordTokenizer : ITokenizer
    {
        public int[] Encode(string text) => text.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray();
        public string Decode(ReadOnlySpan<int> ids) => string.Join(' ', ids.ToArray());
        public string Decode(ReadOnlySpan<int> ids, bool strip) => Decode(ids);
        public string DecodeToken(int id) => id.ToString();
        public int BosTokenId => 1;
        public int EosTokenId => -1;
        public int VocabSize => 32;
        public int CountTokens(string text) => Encode(text).Length;
    }
}
