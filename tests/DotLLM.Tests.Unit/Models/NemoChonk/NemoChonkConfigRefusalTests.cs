using DotLLM.Core.Configuration;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Models.NemoChonk;

/// <summary>
/// nemochonk config contract (#2466): the extractor refuses what llama.cpp's <c>llama_model_nemochonk::load_arch_hparams</c> refuses, so a variant
/// never runs as a different model. Synthetic metadata, no files.
/// </summary>
public sealed class NemoChonkConfigRefusalTests
{
    private static Dictionary<string, GgufMetadataValue> Valid()
    {
        GgufMetadataValue U(uint v) => new(GgufValueType.UInt32, v);
        GgufMetadataValue A(params uint[] v) => new(GgufValueType.Array, v);
        GgufMetadataValue F(float v) => new(GgufValueType.Float32, v);
        return new Dictionary<string, GgufMetadataValue>
        {
            ["general.architecture"] = new(GgufValueType.String, "nemochonk"),
            ["nemochonk.vocab_size"] = U(96),
            ["nemochonk.embedding_length"] = U(64), ["nemochonk.block_count"] = U(2),
            ["nemochonk.attention.head_count"] = U(2), ["nemochonk.attention.head_count_kv"] = A(0, 1),
            ["nemochonk.attention.key_length"] = U(16), ["nemochonk.attention.value_length"] = U(16),
            ["nemochonk.feed_forward_length"] = A(0, 0), ["nemochonk.expert_feed_forward_length"] = A(16, 16),
            ["nemochonk.attention.layer_norm_rms_epsilon"] = F(1e-5f), ["nemochonk.attention.layer_norm_epsilon"] = F(1e-6f),
            ["nemochonk.ssm.conv_kernel"] = U(4), ["nemochonk.ssm.inner_size"] = U(128), ["nemochonk.ssm.state_size"] = U(128),
            ["nemochonk.ssm.time_step_rank"] = U(2), ["nemochonk.ssm.group_count"] = U(2),
            ["nemochonk.hyper_connection.count"] = U(3), ["nemochonk.expert_gating_func"] = U(2), ["nemochonk.expert_shared_count"] = U(1),
            ["nemochonk.attention.indexer.top_k"] = U(8), ["nemochonk.attention.indexer.head_count"] = U(1), ["nemochonk.attention.indexer.key_length"] = U(16),
            ["nemochonk.expert_count"] = U(4), ["nemochonk.expert_used_count"] = U(2), ["nemochonk.moe_latent_size"] = U(8),
            ["nemochonk.expert_weights_scale"] = F(3.16f), ["nemochonk.expert_weights_norm"] = new(GgufValueType.Bool, true),
            ["nemochonk.router_bias_space"] = new(GgufValueType.String, "score"),
        };
    }

    [Fact]
    public void ValidMetadata_Extracts()
    {
        var cfg = GgufModelConfigExtractor.Extract(new GgufMetadata(Valid()));
        Assert.Equal(Architecture.NemoChonk, cfg.Architecture);
        Assert.Equal(2, cfg.NemoChonk!.ExpertUsedCount);
        Assert.Equal(3.16f, cfg.NemoChonk.ExpertWeightsScale);
        Assert.True(cfg.NemoChonk.ExpertWeightsNorm);
    }

    /// <summary>llama.cpp reads both with a required get_key; defaulting them (scale 1, no norm) would silently run a different router.</summary>
    [Theory]
    [InlineData("nemochonk.expert_weights_scale")]
    [InlineData("nemochonk.expert_weights_norm")]
    public void MissingExpertWeightsKey_IsRefused_NotDefaulted(string key)
    {
        var d = Valid();
        Assert.True(d.Remove(key));
        var ex = Assert.Throws<InvalidDataException>(() => GgufModelConfigExtractor.Extract(new GgufMetadata(d)));
        Assert.Contains(key, ex.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(4u, false)]   // boundary: every expert active is allowed (llama.cpp: n_expert_used > n_expert refuses)
    [InlineData(5u, true)]
    public void ExpertUsedCount_AboveExpertCount_IsRefused(uint used, bool refused)
    {
        var d = Valid();
        d["nemochonk.expert_used_count"] = new(GgufValueType.UInt32, used);
        if (refused)
            Assert.Contains("expert_used_count", Assert.Throws<InvalidDataException>(() => GgufModelConfigExtractor.Extract(new GgufMetadata(d))).Message);
        else
            Assert.Equal((int)used, GgufModelConfigExtractor.Extract(new GgufMetadata(d)).NemoChonk!.ExpertUsedCount);
    }
}
