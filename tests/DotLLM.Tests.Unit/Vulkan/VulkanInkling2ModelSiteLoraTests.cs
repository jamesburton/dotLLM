using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// The Vulkan Inkling 2 host does NOT yet apply the embedding / LM-head LoRA sites (#2333 remaining gap: it stages adapters in its own per-layer slab uploader,
/// <see cref="VulkanInkling2LoraAdapter"/>, with its own F16 / BF16 / F32 activation-format kernels, and has none of the model-site plumbing). Until it does, an adapter that targets either site is
/// REFUSED BY NAME at admission, before any state moves (never run as a layer-only adapter). This pins that refusal; delete it with the implementation.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanInkling2ModelSiteLoraTests : IDisposable
{
    private readonly List<IDisposable> _owned = [];
    private VulkanDevice? _dev;
    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); _dev?.Dispose(); }

    [SkippableTheory]
    [InlineData("embed_tokens")]
    [InlineData("lm_head")]
    public void ModelSites_AreRefusedByName_BeforeAnyStateMoves(string site)
    {
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        var fx = new Inkling2LoraFixture(q8Exact: false, grid: true, nvfp4Experts: false);
        _owned.Add(fx);
        var file = GgufFile.Open(fx.WriteGguf(q8: true));
        _owned.Add(file);
        _dev = VulkanDevice.Create();
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var vk = VulkanInkling2TransformerModel.BuildFromGguf(_dev, file, cfg, Inkling2VulkanTests.SpvDir(), new Inkling2VulkanOptions(MaxChunk: 128));
        _owned.Add(vk);
        var s = site == "embed_tokens" ? MakeEmbedding(cfg.VocabSize, cfg.HiddenSize, rank: 5, scale: 1.5f, seed: 401) : MakeHead(cfg.VocabSize, cfg.HiddenSize, rank: 3, scale: 0.5f, seed: 402);
        using var ad = ToAdapter("model-site", s.Rank, s.Rank * s.Scale, s);
        int[] tokens = [3, 5, 7, 2];
        var ex = Assert.Throws<LoraNotSupportedException>(() => ((IModel)vk).Forward(tokens, [0, 1, 2, 3], -1, null, ad));
        Assert.Contains(site, ex.Message, StringComparison.Ordinal);
        Assert.Equal(0, vk.Length);
    }
}
