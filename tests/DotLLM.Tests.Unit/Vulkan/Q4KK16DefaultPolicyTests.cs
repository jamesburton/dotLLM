using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2471: pure policy tests (no device) for the Q4_K decode GEMV layout. Intel defaults to the 16-weights-per-lane (K16) shader;
/// AMD/NVIDIA keep the 8-per-lane shader; <c>DOTLLM_VULKAN_Q4K_MMVQ_K16</c> overrides in both directions; K16 is refused unless
/// the pipeline runs a single wave32 subgroup per 32-lane workgroup (its <c>subgroupAdd</c>/<c>subgroupElect</c> reduction).
/// </summary>
public sealed class Q4KK16DefaultPolicyTests
{
    [Theory]
    [InlineData(0x8086u, null, true)]     // Intel default: K16
    [InlineData(0x8086u, "", true)]
    [InlineData(0x8086u, "1", true)]
    [InlineData(0x8086u, "0", false)]     // forced back to the old kernel
    [InlineData(0x1002u, null, false)]    // AMD unchanged
    [InlineData(0x1002u, "1", true)]      // opt-in still works
    [InlineData(0x1002u, "0", false)]
    [InlineData(0x10DEu, null, false)]    // NVIDIA unchanged
    [InlineData(0x10DEu, "1", true)]
    [InlineData(0x10DEu, "0", false)]
    public void SixteenPerLane_Policy(uint vendor, string? env, bool expected) =>
        Assert.Equal(expected, MatMulQ4KMmvqKernel.ResolveSixteenPerLane(env, vendor));

    [Theory]
    [InlineData(0x8086u, null, null, true)]   // Intel: MMVQ stays on by default
    [InlineData(0x8086u, "0", null, false)]   // K-quant MMVQ off still wins
    [InlineData(0x1002u, null, null, false)]  // AMD default stays the F32-in GEMV
    [InlineData(0x1002u, null, "1", true)]
    public void Q4K_Mmvq_Routing_Unchanged(uint vendor, string? kQuant, string? k16, bool expected) =>
        Assert.Equal(expected, VulkanTransformerModel.ResolveQ4KMmvq(vendor, kQuant, k16));

    [Theory]
    [InlineData(32u, 16u, true)]    // pinned to wave32 on an Intel part whose default is 16
    [InlineData(32u, 8u, true)]
    [InlineData(0u, 32u, true)]     // unpinned but natively 32
    [InlineData(0u, 16u, false)]    // unpinned at 16 (DISABLE_WAVE32=1 on Intel): each half-workgroup would write y[m]
    [InlineData(0u, 8u, false)]
    [InlineData(0u, 64u, false)]    // wave64 unpinned: lanes 32..63 are outside the workgroup layout
    public void SixteenPerLane_RequiresWave32(uint pinned, uint native, bool expected) =>
        Assert.Equal(expected, MatMulQ4KMmvqKernel.CanRunSixteenPerLane(pinned, native));
}
