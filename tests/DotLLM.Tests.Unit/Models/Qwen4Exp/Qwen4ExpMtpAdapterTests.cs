using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Engine;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// qwen4exp MTP self-speculation under a LoRA adapter on the CPU host (#2291 phase 2): the verify forwards run the adapter-applied trunk, the head only
/// proposes, so greedy output equals plain decode under the same adapter and MTP engages (it used to decode plain under any adapter).
/// </summary>
public sealed class Qwen4ExpMtpAdapterTests : IDisposable
{
    private static readonly Q4eGeometry Geo = Qwen4ExpRandomGguf.Tiny with { Layers = 8 };
    private readonly string _dir = Directory.CreateTempSubdirectory("dotllm-q4e-mtp-adapter-").FullName;
    private readonly ITestOutputHelper _out;

    public Qwen4ExpMtpAdapterTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ }
    }

    internal static LoadedQ4eMtp Load(string dir, string tag)
    {
        string path = Path.Combine(dir, tag + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(Geo, Q4eQuant.F32));
        string head = Path.Combine(dir, tag + "-mtp.gguf");
        File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(Geo, Q4eQuant.F32));
        var (m, g, c) = ModelLoader.LoadFromGguf(path);
        ((Qwen4ExpTransformerModel)m).AttachMtpHead(head);
        return new LoadedQ4eMtp(m, n => new SimpleKvCache(KvGeometry.FromConfig(c), n), g);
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

    private static readonly Qwen4ExpMtpAdapterChecks.FastHooks Hooks = new(
        (m, arm) => arm == FastArm.Snapshots ? ((Qwen4ExpTransformerModel)m).AdapterSnapshotForwards : 0,
        (m, arm) => { if (arm == FastArm.Snapshots) ((Qwen4ExpTransformerModel)m).DropAdapterInSnapshotForward = true; });

    /// <summary>The CPU host has the row-snapshot forward only (no device argmax or draw): under an adapter it must be the path a rejection takes (#2291 fast).</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    public void RowSnapshotVerify_UnderAdapter_IsTaken_AndMatchesReplay(int k)
        => Qwen4ExpMtpAdapterChecks.FastPath_UnderAdapter_IsTaken_AndMatchesReplay(_dir, Load, k, FastArm.Snapshots, Hooks, _out);
}
