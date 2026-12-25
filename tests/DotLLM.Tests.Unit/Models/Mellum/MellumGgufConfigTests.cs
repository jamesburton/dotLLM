using DotLLM.Core.Configuration;
using DotLLM.Core.PositionEncoding;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Models.Mellum;

/// <summary>
/// GGUF <c>mellum</c> metadata -> <see cref="DotLLM.Core.Models.ModelConfig"/> (#2504) with the exact key set of JetBrains' Thinking GGUF (read from its header, scaled
/// to 8 layers where noted). The per-layer window comes from the bool array <c>attention.sliding_window_pattern</c> (true = windowed), the SWA layers get plain RoPE at
/// <c>rope.freq_base_swa</c>, the full layers keep the YaRN table, and <c>yarn_attn_factor</c> (1.2773) must NOT be multiplied into the mscale again: llama.cpp's context
/// overrides it and ggml folds <c>1 + 0.1 ln(factor)</c> in itself.
/// </summary>
public sealed class MellumGgufConfigTests
{
    private static GgufMetadataValue U32(uint v) => new(GgufValueType.UInt32, v);
    private static GgufMetadataValue F32(float v) => new(GgufValueType.Float32, v);
    private static GgufMetadataValue Str(string v) => new(GgufValueType.String, v);

    private static Dictionary<string, GgufMetadataValue> RealKeys(int layers = 28, bool[]? pattern = null) => new()
    {
        ["general.architecture"] = Str("mellum"),
        ["mellum.block_count"] = U32((uint)layers),
        ["mellum.vocab_size"] = U32(98304),
        ["mellum.context_length"] = U32(131072),
        ["mellum.embedding_length"] = U32(2304),
        ["mellum.feed_forward_length"] = U32(7168),
        ["mellum.attention.head_count"] = U32(32),
        ["mellum.attention.head_count_kv"] = U32(4),
        ["mellum.rope.scaling.type"] = Str("yarn"),
        ["mellum.rope.scaling.factor"] = F32(16f),
        ["mellum.rope.scaling.original_context_length"] = U32(8192),
        ["mellum.rope.scaling.yarn_attn_factor"] = F32(1.2772589f),
        ["mellum.rope.scaling.yarn_beta_fast"] = F32(24f),   // deliberately not the default: the key spelling must be honoured
        ["mellum.rope.scaling.yarn_beta_slow"] = F32(2f),
        ["mellum.rope.freq_base"] = F32(500000f),
        ["mellum.rope.freq_base_swa"] = F32(10000f),         // the real file has 500000 on both; distinct here so a theta mix-up is visible
        ["mellum.attention.layer_norm_rms_epsilon"] = F32(1e-6f),
        ["mellum.expert_count"] = U32(64),
        ["mellum.expert_used_count"] = U32(8),
        ["mellum.attention.key_length"] = U32(128),
        ["mellum.attention.value_length"] = U32(128),
        ["mellum.expert_feed_forward_length"] = U32(896),
        ["mellum.attention.sliding_window"] = U32(1024),
        ["mellum.attention.sliding_window_pattern"] = new(GgufValueType.Array, pattern ?? Enumerable.Range(0, layers).Select(i => i % 4 != 3).ToArray()),
        ["tokenizer.ggml.model"] = Str("gpt2"),
    };

    [Fact]
    public void RealKeySet_MapsToMellum_WithSplitRopeAndPerLayerWindow()
    {
        var c = GgufModelConfigExtractor.Extract(new GgufMetadata(RealKeys()));
        Assert.Equal(Architecture.Mellum, c.Architecture);
        Assert.Equal((28, 2304, 32, 4, 128), (c.NumLayers, c.HiddenSize, c.NumAttentionHeads, c.NumKvHeads, c.HeadDim));
        Assert.Equal(RoPEType.NeoX, c.RoPEConfig!.Value.Type);
        for (int l = 0; l < 28; l++)
        {
            Assert.Equal(l % 4 == 3, c.IsFullAttentionLayer(l));
            Assert.Equal(l % 4 == 3 ? null : 1024, c.SlidingWindowOf(l));
        }
        // SWA layers: plain RoPE at freq_base_swa, no scaling at all.
        var local = c.RoPEConfig!.Value;
        Assert.Equal((10000f, RoPEScalingType.None, 1f), (local.Theta, local.ScalingType, local.ScalingFactor));
        Assert.False(local.IsDenseYarnActive);
        // Full layers: YaRN factor 16 over 8192 at freq_base, mscale = 1 + 0.1 ln 16 (the key's 1.2773 is NOT applied on top).
        var g = c.GlobalRoPEConfig!.Value;
        Assert.True(g.IsDenseYarnActive);
        Assert.Equal((500000f, 16f, 8192, 24f, 2f), (g.Theta, g.ScalingFactor, g.OrigMaxSeqLen, g.BetaFast, g.BetaSlow));
        Assert.Equal(1f, g.AttnFactor);
        Assert.Equal(1.2772589f, g.ComputeYarnMscaleMultiplier(Architecture.Mellum), 5);
        Assert.Equal((64, 8, 896, true), (c.Moe!.NumExperts, c.Moe.NumExpertsPerTok, c.Moe.MoeIntermediateSize, c.Moe.NormTopKProb));
        Assert.Null(c.Moe.SharedExpertIntermediateSize);
        Assert.Equal(0, c.Moe.NumSharedExperts);
    }

    /// <summary>
    /// The generic GPU hosts apply ONE rope table to every layer; Mellum needs YaRN on the full layers only. Running it there is silently wrong, so the GPU
    /// loaders refuse by name (Vulkan/CUDA are phases 2/3 of #2503) and the config-level guards must not let it through either.
    /// </summary>
    [Fact]
    public void GpuAndChunkReuseConsumers_RefuseMellum_InsteadOfRunningItWithOneRopeTable()
    {
        var c = GgufModelConfigExtractor.Extract(new GgufMetadata(RealKeys()));
        Assert.False(GpuOffloadPlanner.SupportsPartialOffload(Architecture.Mellum));
        string msg = DotLLM.Core.Models.ModelConfig.MellumUnsupportedMessage("Vulkan");
        Assert.Contains("Vulkan", msg, StringComparison.Ordinal);
        Assert.Contains("--device cpu", msg, StringComparison.Ordinal);
        // KV re-rotation reuses ONE plain table: a non-null GlobalRoPEConfig (YaRN on the full layers) must be refused, not re-rotated as plain.
        Assert.Throws<NotSupportedException>(() => DotLLM.ChunkReuse.RopeParameters.FromConfig(c));
    }

    [Fact]
    public void MissingFreqBaseSwa_DefaultsToFreqBase_NotGemmas10000()
    {
        var d = RealKeys();
        Assert.True(d.Remove("mellum.rope.freq_base_swa"));
        var c = GgufModelConfigExtractor.Extract(new GgufMetadata(d));
        Assert.Equal(500000f, c.RoPEConfig!.Value.Theta);
        Assert.Equal(500000f, c.GlobalRoPEConfig!.Value.Theta);
    }

    [Fact]
    public void Routing_DefaultsToSoftmaxRenormalised_AndReadsTheKeysWhenPresent()
    {
        Assert.True(GgufModelConfigExtractor.Extract(new GgufMetadata(RealKeys())).Moe!.NormTopKProb);
        var d = RealKeys();
        d["mellum.expert_weights_norm"] = new(GgufValueType.Bool, false);
        d["mellum.expert_gating_func"] = U32(1);
        Assert.False(GgufModelConfigExtractor.Extract(new GgufMetadata(d)).Moe!.NormTopKProb);
    }

    [Fact]
    public void NonSoftmaxGating_IsRefused()
    {
        var d = RealKeys();
        d["mellum.expert_gating_func"] = U32(2);
        var ex = Assert.Throws<InvalidDataException>(() => GgufModelConfigExtractor.Extract(new GgufMetadata(d)));
        Assert.Contains("expert_gating_func", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ExplicitBoolArray_WinsOverTheDefaultPattern()
    {
        // A non-periodic array: windowed except layers 1 and 6.
        bool[] pattern = [true, false, true, true, true, true, false, true];
        var c = GgufModelConfigExtractor.Extract(new GgufMetadata(RealKeys(8, pattern)));
        for (int l = 0; l < 8; l++) Assert.Equal(!pattern[l], c.IsFullAttentionLayer(l));
    }

    [Fact]
    public void MissingPatternKey_FallsBackToLlamaCppsPattern4()
    {
        var d = RealKeys(8);
        d.Remove("mellum.attention.sliding_window_pattern");
        var c = GgufModelConfigExtractor.Extract(new GgufMetadata(d));
        for (int l = 0; l < 8; l++) Assert.Equal(l % 4 == 3, c.IsFullAttentionLayer(l));   // load_swa_pattern(ml, 4): il % 4 < 3 windowed
    }

    [Fact]
    public void NoSlidingWindow_MeansPlainFullAttentionEverywhere()
    {
        var d = RealKeys(8);
        d.Remove("mellum.attention.sliding_window");
        var c = GgufModelConfigExtractor.Extract(new GgufMetadata(d));
        Assert.All(Enumerable.Range(0, 8), l => Assert.Null(c.SlidingWindowOf(l)));
    }

    /// <summary>The real Thinking GGUF's header maps to the same shape (skipped when the file is not in the model store).</summary>
    [SkippableFact]
    public void RealHeader_ExtractsAsDocumented()
    {
        var fx = TestFixtureResolver.ResolveFile("DOTLLM_MELLUM21_GGUF", "JetBrains", "Mellum2.1-12B-A2.5B-Thinking-GGUF", "Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf");
        Skip.IfNot(fx.Found, fx.SkipMessage("Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf"));
        var (md, _) = GgufHeaderOnly.Read(fx.Path!);
        var c = GgufModelConfigExtractor.Extract(md);
        Assert.Equal(Architecture.Mellum, c.Architecture);
        Assert.Equal(98304, c.VocabSize);
        Assert.Equal(Enumerable.Range(0, 28).Where(l => l % 4 == 3), Enumerable.Range(0, 28).Where(c.IsFullAttentionLayer));
        Assert.Equal((500000f, 500000f), (c.RoPEConfig!.Value.Theta, c.GlobalRoPEConfig!.Value.Theta));
        Assert.Equal((16f, 8192, 32f, 1f), (c.GlobalRoPEConfig!.Value.ScalingFactor, c.GlobalRoPEConfig.Value.OrigMaxSeqLen, c.GlobalRoPEConfig.Value.BetaFast, c.GlobalRoPEConfig.Value.BetaSlow));
        Assert.Equal(131072, c.MaxSequenceLength);
    }
}
