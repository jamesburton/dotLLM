using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Engine;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// qwen35moe MTP self-speculation under a LoRA adapter on the Vulkan host (#2291): the shared checks of <see cref="Qwen4ExpMtpAdapterChecks"/>, within this backend.
/// The host refused an MTP state with an adapter by name (<c>LoraNotSupportedException</c>). The head is opt-in on this host (<c>DOTLLM_VK_QWEN35MOE_MTP</c>), switched on here.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen35MoeMtpAdapterTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("dotllm-vk-q35moe-mtp-adapter-").FullName;
    private readonly string? _residentEnv = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_RESIDENT");
    private readonly ITestOutputHelper _out;
    private string _spvDir = "";

    public VulkanQwen35MoeMtpAdapterTests(ITestOutputHelper output)
    {
        _out = output;
        Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_RESIDENT", "1");   // the head needs resident banks
        VulkanQwen3MoeHybridTransformerModel.MtpOptIn = true;
    }

    public void Dispose()
    {
        Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_RESIDENT", _residentEnv);
        VulkanQwen3MoeHybridTransformerModel.MtpOptIn = Environment.GetEnvironmentVariable("DOTLLM_VK_QWEN35MOE_MTP") == "1";
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ }
    }

    private void RequireVulkan() => VulkanMatMulF32KernelTests.SkipIfUnavailable(out _spvDir);

    private LoadedQ4eMtp Load(string dir, string tag)
    {
        string path = SyntheticQwen35MoeGguf.Write(Path.Combine(dir, tag + ".gguf"), withMtp: true, contextLength: 128);
        var gguf = GgufFile.Open(path);
        var device = VulkanDevice.Create();
        var m = VulkanQwen3MoeHybridTransformerModel.BuildFromGguf(device, gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), _spvDir);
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
        (m, _) => ((VulkanQwen3MoeHybridTransformerModel)m).AdapterSnapshotForwards,
        (m, _) => ((VulkanQwen3MoeHybridTransformerModel)m).DropAdapterInSnapshotForward = true);

    /// <summary>#2291: under an adapter a rejection restores a row snapshot instead of replaying, proven by counters; dropping the adapter in that forward diverges.</summary>
    [SkippableTheory]
    [InlineData(2)]
    [InlineData(4)]
    public void SnapshotFastPath_UnderAdapter_IsTaken_AndMatchesReplay(int k)
    {
        RequireVulkan();
        Qwen4ExpMtpAdapterChecks.FastPath_UnderAdapter_IsTaken_AndMatchesReplay(_dir, Load, k, FastArm.Snapshots, Hooks, _out);
    }
}
