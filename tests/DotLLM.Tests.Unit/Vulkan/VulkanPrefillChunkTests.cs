using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>Resolution of the default Vulkan prefill chunk (#1723): a long prompt must never reach the device as one forward by default (a 33.5K-token single forward lost the device on Strix, #2410).</summary>
public sealed class VulkanPrefillChunkTests
{
    [Theory]
    [InlineData(1, null, 512)]      // integrated GPU, no override
    [InlineData(2, null, 512)]      // discrete GPU
    [InlineData(1, "0", 0)]         // explicit single pass
    [InlineData(1, "1024", 1024)]
    [InlineData(2, "256", 256)]
    [InlineData(1, "-5", 512)]      // invalid falls back to the device default
    [InlineData(1, "abc", 512)]
    [InlineData(4, null, 512)]      // unknown device type gets the conservative value
    public void Resolve_PrefersEnvThenDeviceDefault(int deviceType, string? env, int expected)
        => Assert.Equal(expected, VulkanPrefillChunk.Resolve(deviceType, env));
}
