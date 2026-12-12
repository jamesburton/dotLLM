using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// The Qwen4-35B-A3B metadata (ggml-org tensor-less first shard) extracts to the 35B shape (#2229). Skipped when the shard is not in the HF cache.
/// </summary>
public sealed class Qwen4Exp35BConfigTests
{
    [SkippableFact]
    public void RealMetadata_ExtractsThe35BShape()
    {
        string? gguf = Tokenizers.Qwen4TokenizerParityTests.FindShard();
        Skip.If(gguf is null, "Qwen4-35B-A3B first shard not in the HF cache");
        var (md, _) = GgufHeaderOnly.Read(gguf!);
        var cfg = GgufModelConfigExtractor.Extract(md);
        Assert.Equal(Architecture.Qwen4Exp, cfg.Architecture);
        Assert.Equal(40, cfg.NumLayers);
        Assert.Equal(2048, cfg.HiddenSize);
        Assert.Equal(16, cfg.NumAttentionHeads);
        Assert.Equal(2, cfg.NumKvHeads);
        Assert.Equal(256, cfg.HeadDim);
        Assert.Equal(256, cfg.Moe!.NumExperts);
        Assert.Equal(8, cfg.Moe.NumExpertsPerTok);
        var q = cfg.Qwen4Exp!;
        Assert.Equal(4, q.HyperConnectionCount);
        Assert.Equal(256, q.HyperConnectionLowRank);
        Assert.Equal(4, q.IndexerHeadCount);
        Assert.Equal(128, q.IndexerKeyLength);
        Assert.Equal(2048, q.IndexerTopK);
        Assert.Equal(4, q.IndexerBlockSize);
        Assert.Equal(40, q.CompressRatios.Count);
        Assert.Equal(10, q.CompressRatios.Count(r => r != 0)); // every 4th layer
        Assert.Equal([11, 11, 10, 0], q.RopeSections);
        var ple = q.Ple!;
        Assert.Equal([1], ple.Layers);
        Assert.Equal(3, ple.NgramSize);
        Assert.Equal(8, ple.HeadsPerNgram);
        Assert.Equal(4, ple.ConvKernel);
        Assert.Equal(128, ple.RowDim);
        Assert.Equal(248044, ple.EosTokenId);
        Assert.Equal(248056, ple.ImageTokenId);
        Assert.Equal(248056, ple.PadTokenId);
    }

    [Fact]
    public void PleConfig_PadToken_FollowsLlamaCpp_ImageWhenPresentElseEos()
    {
        Assert.Equal(7, Make(imageTokenId: 7, eos: 9).PadTokenId);
        Assert.Equal(9, Make(imageTokenId: null, eos: 9).PadTokenId);
    }

    private static Qwen4ExpPleConfig Make(int? imageTokenId, int eos) => new()
    {
        Layers = [1], NgramSize = 3, HeadsPerNgram = 8, ConvKernel = 4, EosTokenId = eos, ImageTokenId = imageTokenId, RowDim = 128,
        LayerMultipliers = [], HeadOffsets = [], HeadVocabSizes = [],
    };
}
