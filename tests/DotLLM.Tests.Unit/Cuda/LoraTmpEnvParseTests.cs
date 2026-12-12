using DotLLM.Cuda.Architectures;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary><c>DOTLLM_LORA_TMP</c>: unset or bf16 is BF16 (the default since 2026-12-03), f32 is F32 (the opt-out), anything else (fp32, f16, typos) is an error, never a silent default (#2110).</summary>
public sealed class LoraTmpEnvParseTests
{
    [Theory]
    [InlineData(null, true)]
    [InlineData("", true)]
    [InlineData("bf16", true)]
    [InlineData("BF16", true)]
    [InlineData("f32", false)]
    [InlineData("F32", false)]
    public void Valid_Values(string? v, bool bf16)
    {
        Assert.Equal(bf16, CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(v));
        Assert.Equal(bf16, VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(v));
    }

    [Theory]
    [InlineData("fp32")]
    [InlineData("f16")]
    [InlineData("bfloat16")]
    [InlineData("0")]
    public void Unknown_Values_AreRejected_OnBothBackends(string v)
    {
        Assert.Throws<ArgumentException>(() => CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(v));
        Assert.Throws<ArgumentException>(() => VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(v));
    }
}
