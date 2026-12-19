using DotLLM.Core.Models;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Engine;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models;

/// <summary>
/// qwen35moe MTP self-speculation under a LoRA adapter on the CPU host (#2291): the same shared checks as qwen4exp (<see cref="Qwen4ExpMtpAdapterChecks"/>). The verify
/// runs the adapter-applied trunk, the head only proposes, so greedy output with MTP on equals plain decode under the same adapter, and a rejected round replays under the adapter.
/// This host used to throw for an MTP state with an adapter.
/// </summary>
public sealed class Qwen35MoeMtpAdapterTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("dotllm-q35moe-mtp-adapter-").FullName;
    private readonly ITestOutputHelper _out;

    public Qwen35MoeMtpAdapterTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ }
    }

    internal static LoadedQ4eMtp Load(string dir, string tag)
    {
        string path = SyntheticQwen35MoeGguf.Write(Path.Combine(dir, tag + ".gguf"), withMtp: true, contextLength: 128);
        var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var m = (Qwen3MoeHybridTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
        return new LoadedQ4eMtp(m, n => new SimpleKvCache(m.AttentionLayerCount, config.NumKvHeads, config.HeadDim, n), gguf);
    }

    [Fact]
    public void ClaimsMtpWithAdapter()
    {
        using var m = Load(_dir, "claim");
        Assert.True(m.Model.SupportsMtp);
        Assert.True(m.Model.SupportsMtpWithAdapter);
    }

    [Fact]
    public void CapturingForward_UnderAdapter_MatchesAdapterForward()
        => Qwen4ExpMtpAdapterChecks.CapturingForward_UnderAdapter_MatchesAdapterForward(_dir, Load, _out);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public Task GreedyUnderAdapter_MtpOn_EqualsMtpOff(bool streaming)
        => Qwen4ExpMtpAdapterChecks.GreedyUnderAdapter_MtpOn_EqualsMtpOff(_dir, Load, streaming, _out);

    [Fact]
    public void ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp()
        => Qwen4ExpMtpAdapterChecks.ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp(_dir, Load, _out);

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    public void DecoderRounds_UnderAdapter_MatchPlainAdapterGreedy(int k)
        => Qwen4ExpMtpAdapterChecks.DecoderRounds_UnderAdapter_MatchPlainAdapterGreedy(_dir, Load, k, _out);
}
