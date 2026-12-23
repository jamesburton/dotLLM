using DotLLM.Models.Gguf;
using DotLLM.Core.Models;
using DotLLM.Tests.Unit.Models;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// DFlash2 drafting for Muse Glimmer 1.5 on the generic Vulkan host (#2430, epic #2404): the shared synthetic gates of <see cref="MuseGlimmerDFlashKit"/>
/// (greedy identity with accepts and rejects, zeroed-fc, shifted taps). Needs a Vulkan device; takes the GPU like every Vulkan test.
/// </summary>
[Trait("Category", "GPU")]
public sealed class VulkanMuseGlimmerDFlashTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-muse-dflash-vk-{Guid.NewGuid():N}");

    public VulkanMuseGlimmerDFlashTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }
    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ } }

    private static string SpvDir()
    {
        string dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "spv"));
        if (!Directory.Exists(dir) || Directory.GetFiles(dir, "*.spv").Length == 0)
            dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"));
        return dir;
    }

    private static MuseGlimmerDFlashKit.Host Open(string trunk)
    {
        var gguf = GgufFile.Open(trunk);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var model = VulkanTransformerModel.LoadFromGguf(gguf, config, SpvDir());
        return new MuseGlimmerDFlashKit.Host(model, config, model.CreateKvCache(160), gguf);
    }

    [SkippableFact]
    public void SharedGates_Vulkan()
    {
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available");
        MuseGlimmerDFlashKit.AssertGates(Open, _dir, _out);
    }

    [SkippableFact]
    public void PauseAndResume_Vulkan()
    {
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available");
        MuseGlimmerDFlashKit.AssertPauseResume(Open, _dir, _out);
    }

    [SkippableFact]
    public void OpenRoundsInject_Vulkan()
    {
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available");
        MuseGlimmerDFlashKit.AssertOpenRoundsInject(Open, _dir, _out);
    }

    [SkippableFact]
    public void DraftsMatchTheCpuHost_Vulkan()
    {
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available");
        MuseGlimmerDFlashKit.AssertDraftsMatchCpu(Open, MuseGlimmerDFlashTests.Open, _dir, _out);
    }
}
