using DotLLM.Core.Models;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// The engine KV cache the Vulkan Qwen4-Exp model hands out must be able to grow (<see cref="IKvCache.TryGrowTo"/>) up to the served context
/// window, as the Qwen3 hybrids' caches do (#1100, #1919). Without a growth limit a retained prefix whose next turn outgrew it could not be
/// extended, and a recurrent-prefix refill of a long prompt failed the request with <c>context_length_exceeded</c> ("The KV cache could not
/// grow to the 8626 positions this request needs ... it holds 8389") although the window was 65536.
/// </summary>
/// <remarks>
/// Needs a Vulkan device (the cache owns device buffers), so it is gated like the other Vulkan tests (<c>DOTLLM_GPU_TESTS=1</c> while holding the
/// GPU lock). Mutant: drop <c>growthLimit</c> from <c>CreateKvCache</c> and this test fails.
/// </remarks>
[Trait("Category", "GPU")]
[Collection(QwenMoeVulkanSwitchCollection.Name)]   // writes the process-wide LazyKv static
public sealed class VulkanQwen4ExpKvGrowthTests
{
    private const string ContextEnv = "DOTLLM_VK_QWEN4EXP_CONTEXT";
    private const int Window = 4096;

    /// <summary>Runs <paramref name="body"/> on a synthetic model served with a <see cref="Window"/>-token window and the given lazy setting.</summary>
    private static void WithRig(bool lazy, Action<Q4eRig> body)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        string? oldEnv = Environment.GetEnvironmentVariable(ContextEnv);
        bool oldLazy = VulkanQwen4ExpTransformerModel.LazyKv;
        Environment.SetEnvironmentVariable(ContextEnv, Window.ToString());
        VulkanQwen4ExpTransformerModel.LazyKv = lazy;
        try
        {
            using var rig = new Q4eRig(SyntheticQwen4ExpGguf.Build(), spvDir);
            Assert.Equal(Window, rig.Vk.ContextCapacity);
            body(rig);
        }
        finally
        {
            VulkanQwen4ExpTransformerModel.LazyKv = oldLazy;
            Environment.SetEnvironmentVariable(ContextEnv, oldEnv);
        }
    }

    /// <summary>A cache made for a short request grows to the window and not past it, in both the lazy and the eager format.</summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void CreateKvCache_GrowsUpToTheServedWindow(bool lazy) => WithRig(lazy, rig =>
    {
        using var kv = rig.Vk.CreateKvCache(16);
        Assert.Equal(16, kv.MaxLength);

        Assert.True(kv.TryGrowTo(300));
        Assert.Equal(300, kv.MaxLength);
        Assert.True(kv.TryGrowTo(100));                     // never shrinks
        Assert.Equal(300, kv.MaxLength);
        Assert.True(kv.TryGrowTo(Window));
        Assert.Equal(Window, kv.MaxLength);
        Assert.False(kv.TryGrowTo(Window + 1));             // the window is the limit
        Assert.Equal(Window, kv.MaxLength);
    });
}
