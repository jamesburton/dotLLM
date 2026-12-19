using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Engine;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// qwen4exp MTP self-speculation under a LoRA adapter on the Vulkan host (#2291 phase 2): the same checks as the CPU host
/// (<see cref="Qwen4ExpMtpAdapterChecks"/>), within this backend. MTP used to decode plain under any adapter on this host.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpMtpAdapterTests : IDisposable
{
    private static readonly Q4eGeometry Geo = Qwen4ExpRandomGguf.Tiny with { Layers = 8 };
    private readonly string _dir = Directory.CreateTempSubdirectory("dotllm-vk-q4e-mtp-adapter-").FullName;
    private readonly ITestOutputHelper _out;
    private string _spvDir = "";

    public VulkanQwen4ExpMtpAdapterTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ }
    }

    private void RequireVulkan() => VulkanMatMulF32KernelTests.SkipIfUnavailable(out _spvDir);

    private LoadedQ4eMtp Load(string dir, string tag)
    {
        string path = Path.Combine(dir, tag + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(Geo, Q4eQuant.F32));
        string head = Path.Combine(dir, tag + "-mtp.gguf");
        File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(Geo, Q4eQuant.F32));
        var gguf = GgufFile.Open(path);
        var device = VulkanDevice.Create();
        var m = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), _spvDir);
        m.AttachMtpHead(head);
        m.TrySetAllRowLogitsLimit(8);
        return new LoadedQ4eMtp(m, n => m.CreateKvCache(n), gguf, device);
    }

    [SkippableFact]
    public void ClaimsMtpWithAdapter()
    {
        RequireVulkan();
        using var m = Load(_dir, "claim");
        Assert.True(m.Model.SupportsMtp);
        Assert.True(m.Model.SupportsMtpWithAdapter);
    }

    [SkippableFact]
    public void CapturingForward_UnderAdapter_MatchesAdapterForward()
    {
        RequireVulkan();
        Qwen4ExpMtpAdapterChecks.CapturingForward_UnderAdapter_MatchesAdapterForward(_dir, Load, _out);
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task GreedyUnderAdapter_MtpOn_EqualsMtpOff(bool streaming)
    {
        RequireVulkan();
        await Qwen4ExpMtpAdapterChecks.GreedyUnderAdapter_MtpOn_EqualsMtpOff(_dir, Load, streaming, _out);
    }

    [SkippableFact]
    public void ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp()
    {
        RequireVulkan();
        Qwen4ExpMtpAdapterChecks.ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp(_dir, Load, _out);
    }

    [SkippableTheory]
    [InlineData(2)]
    [InlineData(4)]
    public void DecoderRounds_UnderAdapter_MatchPlainAdapterGreedy(int k)
    {
        RequireVulkan();
        Qwen4ExpMtpAdapterChecks.DecoderRounds_UnderAdapter_MatchPlainAdapterGreedy(_dir, Load, k, _out);
    }

    private static readonly Qwen4ExpMtpAdapterChecks.FastHooks Hooks = new(
        (m, arm) => { var v = (VulkanQwen4ExpTransformerModel)m; return arm switch { FastArm.Snapshots => v.AdapterSnapshotForwards, FastArm.DeviceGreedy => v.AdapterGreedyForwards, _ => v.AdapterGumbelForwards }; },
        (m, arm) => { var v = (VulkanQwen4ExpTransformerModel)m; switch (arm) { case FastArm.Snapshots: v.DropAdapterInSnapshotForward = true; break; case FastArm.DeviceGreedy: v.DropAdapterInGreedyForward = true; break; default: v.DropAdapterInGumbelForward = true; break; } });

    /// <summary>#2291 fast: under an adapter a rejection restores a row snapshot, with the device argmax or device Gumbel draw reducing the verify rows, exactly as without one.</summary>
    [SkippableTheory]
    [InlineData(FastArm.Snapshots, 2)]
    [InlineData(FastArm.Snapshots, 4)]
    [InlineData(FastArm.DeviceGreedy, 2)]
    [InlineData(FastArm.DeviceGreedy, 4)]
    [InlineData(FastArm.DeviceGumbel, 2)]
    [InlineData(FastArm.DeviceGumbel, 4)]
    public void FastPath_UnderAdapter_IsTaken_AndMatchesReplay(FastArm arm, int k)
    {
        RequireVulkan();
        Qwen4ExpMtpAdapterChecks.FastPath_UnderAdapter_IsTaken_AndMatchesReplay(_dir, Load, k, arm, Hooks, _out);
    }
}
