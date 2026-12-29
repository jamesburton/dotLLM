using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// <see cref="AdapterSpeculationChecks"/> on the CPU Qwen3.5 dense hybrid (#2143): the same checks the Vulkan and CUDA classes run, validated here
/// (each one carries its own failing arm, and the mutants in the PR were run against these).
/// </summary>
public sealed class Qwen3HybridDenseAdapterSpeculationTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("dotllm-hybrid-adapter-spec-").FullName;
    private readonly ITestOutputHelper _out;

    public Qwen3HybridDenseAdapterSpeculationTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ }
    }

    internal static (IModel, Func<int, IKvCache>) Cpu(GgufFile gguf, ModelConfig config)
    {
        var m = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config);
        return (m, size => new SimpleKvCache(m.AttentionLayerCount, config.NumKvHeads, config.HeadDim, size));
    }

    [Fact]
    public void MtpCapturingForward_UnderAdapter_MatchesAdapterForward()
        => AdapterSpeculationChecks.MtpCapturingForward_UnderAdapter_MatchesAdapterForward(_dir, Cpu, _out);

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public Task GreedyUnderAdapter_MtpOn_EqualsMtpOff(bool streaming)
        => AdapterSpeculationChecks.GreedyUnderAdapter_MtpOn_EqualsMtpOff(_dir, Cpu, streaming, _out);

    [Fact]
    public void ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp()
        => AdapterSpeculationChecks.ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp(_dir, Cpu, _out);

    [Fact]
    public void MtpDecoderRounds_UnderAdapter_MatchPlainAdapterGreedy()
        => AdapterSpeculationChecks.MtpDecoderRounds_UnderAdapter_MatchPlainAdapterGreedy(_dir, Cpu, _out);

    [Fact]
    public void VerifyAndReplayPrimitives_UnderAdapter()
        => AdapterSpeculationChecks.VerifyAndReplayPrimitives_UnderAdapter(_dir, Cpu, _out);

    private static readonly Qwen4ExpMtpAdapterChecks.FastHooks Hooks = new(
        (m, arm) => arm == FastArm.Snapshots ? ((Qwen3HybridDenseTransformerModel)m).AdapterSnapshotForwards : 0,
        (m, arm) => { if (arm == FastArm.Snapshots) ((Qwen3HybridDenseTransformerModel)m).DropAdapterInSnapshotForward = true; });

    /// <summary>#2291 fast: under an adapter a rejection restores a recorded row on the CPU hybrid, as without one.</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    public void RowSnapshotVerify_UnderAdapter_IsTaken_AndMatchesReplay(int k)
        => AdapterSpeculationChecks.FastPath_UnderAdapter_IsTaken_AndMatchesReplay(_dir, Cpu, k, FastArm.Snapshots, Hooks, _out);
}
