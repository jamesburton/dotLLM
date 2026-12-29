using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2480: pure policy tests (no device) for the dp4a Q4_K prefill GEMM form. Intel defaults to the llama.cpp-layout
/// <c>matmul_q4_k_mmq_l128</c>; AMD/NVIDIA keep <c>matmul_q4_k_mmq</c>; <c>DOTLLM_VULKAN_Q4K_MMQ_L128</c> overrides both ways.
/// </summary>
public sealed class Q4KMmqL128PolicyTests
{
    [Theory]
    [InlineData(0x8086u, null, true)]     // Intel default: l128
    [InlineData(0x8086u, "", true)]
    [InlineData(0x8086u, "1", true)]
    [InlineData(0x8086u, "0", false)]     // forced back to the 256-thread kernel
    [InlineData(0x1002u, null, false)]    // AMD unchanged
    [InlineData(0x1002u, "1", true)]      // opt-in still works
    [InlineData(0x1002u, "0", false)]
    [InlineData(0x10DEu, null, false)]    // NVIDIA unchanged
    [InlineData(0x10DEu, "1", true)]
    [InlineData(0x10DEu, "0", false)]
    public void L128_Policy(uint vendor, string? env, bool expected) =>
        Assert.Equal(expected, MatMulQ4KMmqKernel.ResolveL128(env, vendor));
}
