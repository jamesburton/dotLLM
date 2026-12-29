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
/// GPU lock). The synthetic checkpoint's window is its own <c>context_length</c> (<see cref="SyntheticQwen4ExpGguf.ContextLength"/>, 64), so the test
/// grows within <c>ContextCapacity</c> instead of assuming a size. GPU-free twin: <see cref="VulkanQwen4ExpKvGrowthLimitTests"/>.
/// Mutant: drop <c>growthLimit</c> from <c>CreateKvCache</c> and this test fails.
/// </remarks>
[Trait("Category", "GPU")]
[Collection(QwenMoeVulkanSwitchCollection.Name)]   // writes the process-wide LazyKv static
public sealed class VulkanQwen4ExpKvGrowthTests
{
    /// <summary>Runs <paramref name="body"/> on a synthetic model with the given lazy setting.</summary>
    private static void WithRig(bool lazy, Action<Q4eRig> body)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        bool oldLazy = VulkanQwen4ExpTransformerModel.LazyKv;
        VulkanQwen4ExpTransformerModel.LazyKv = lazy;
        try
        {
            using var rig = new Q4eRig(SyntheticQwen4ExpGguf.Build(), spvDir);
            body(rig);
        }
        finally { VulkanQwen4ExpTransformerModel.LazyKv = oldLazy; }
    }

    /// <summary>A cache made for a short request grows to the served window and not past it, in both the lazy and the eager format.</summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void CreateKvCache_GrowsUpToTheServedWindow(bool lazy) => WithRig(lazy, rig =>
    {
        int window = rig.Vk.ContextCapacity;
        Assert.True(window > 40, $"the synthetic window ({window}) must leave room to grow from 16 past 40");
        using var kv = rig.Vk.CreateKvCache(16);
        Assert.Equal(16, kv.MaxLength);

        Assert.True(kv.TryGrowTo(8));                       // already holds it
        Assert.True(kv.TryGrowTo(40));
        Assert.Equal(40, kv.MaxLength);
        Assert.True(kv.TryGrowTo(window));
        Assert.Equal(window, kv.MaxLength);
        Assert.False(kv.TryGrowTo(window + 1));             // the window is the limit
        Assert.Equal(window, kv.MaxLength);
    });
}
