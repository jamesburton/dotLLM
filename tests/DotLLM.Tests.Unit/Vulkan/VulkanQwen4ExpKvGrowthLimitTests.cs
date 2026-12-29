using System.Reflection;
using System.Runtime.CompilerServices;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// GPU-free guard for the growth limit of the Vulkan Qwen4-Exp engine KV cache. A lazy <see cref="VulkanNemotronHKvCache"/> allocates nothing and
/// its <c>TryGrowTo</c> only raises a logical limit, so the real construction path (<c>VulkanQwen4ExpTransformerModel.CreateKvCache</c> through
/// <c>Q4CreateKvCache</c>) runs here against model objects built with <see cref="RuntimeHelpers.GetUninitializedObject"/> and a device that is
/// never touched. Without the limit a long prompt could not grow the cache and the request failed with <c>context_length_exceeded</c>
/// ("The KV cache could not grow to the 8626 positions this request needs ... it holds 8389") although the window was 65536.
/// Real-device coverage is <see cref="VulkanQwen4ExpKvGrowthTests"/>.
/// </summary>
[Collection(QwenMoeVulkanSwitchCollection.Name)]   // writes the process-wide LazyKv / KvStorage statics
public sealed class VulkanQwen4ExpKvGrowthLimitTests
{
    private const int Window = 4096;
    private const BindingFlags Any = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;

    private static void Set(object target, string field, object? value)
        => (target.GetType().GetField(field, Any) ?? throw new MissingFieldException(target.GetType().Name, field)).SetValue(target, value);

    /// <summary>A qwen4exp host whose cache-creation path is real and whose device is never used (lazy caches allocate nothing).</summary>
    private static VulkanQwen4ExpTransformerModel Host(out DotLLM.Core.Models.ModelConfig config)
    {
        string dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-growlimit-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string path = Path.Combine(dir, "q4e.gguf");
            File.WriteAllBytes(path, SyntheticQwen4ExpGguf.Build());
            using var gguf = GgufFile.Open(path);
            config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        }
        finally { try { Directory.Delete(dir, recursive: true); } catch (IOException) { } }

        var device = (VulkanDevice)RuntimeHelpers.GetUninitializedObject(typeof(VulkanDevice));
        var core = (VulkanQwen3MoeHybridTransformerModel)RuntimeHelpers.GetUninitializedObject(typeof(VulkanQwen3MoeHybridTransformerModel));
        Set(core, "_device", device);
        Set(core, "_kvSlotForLayer", new[] { 0 });
        Set(core, "_attentionLayerCount", 1);
        Set(core, "<Config>k__BackingField", config);
        var host = (VulkanQwen4ExpTransformerModel)RuntimeHelpers.GetUninitializedObject(typeof(VulkanQwen4ExpTransformerModel));
        Set(host, "_core", core);
        Set(host, "_kvCapacity", Window);
        return host;
    }

    private static void WithLazyF32(Action body)
    {
        bool oldLazy = VulkanQwen4ExpTransformerModel.LazyKv;
        var oldStorage = VulkanQwen4ExpTransformerModel.KvStorage;
        VulkanQwen4ExpTransformerModel.LazyKv = true;
        VulkanQwen4ExpTransformerModel.KvStorage = VulkanKvStorage.F32;
        try { body(); }
        finally { VulkanQwen4ExpTransformerModel.LazyKv = oldLazy; VulkanQwen4ExpTransformerModel.KvStorage = oldStorage; }
    }

    /// <summary>The cache a request gets grows from its initial size up to the served window and no further.</summary>
    [Fact]
    public void CreateKvCache_GrowsUpToTheServedWindow() => WithLazyF32(() =>
    {
        var host = Host(out _);
        using var kv = host.CreateKvCache(16);
        Assert.Equal(16, kv.MaxLength);

        Assert.True(kv.TryGrowTo(8));                       // already holds it
        Assert.True(kv.TryGrowTo(300));
        Assert.Equal(300, kv.MaxLength);
        Assert.True(kv.TryGrowTo(Window));
        Assert.Equal(Window, kv.MaxLength);
        Assert.False(kv.TryGrowTo(Window + 1));             // the window is the limit
        Assert.Equal(Window, kv.MaxLength);
    });
}
