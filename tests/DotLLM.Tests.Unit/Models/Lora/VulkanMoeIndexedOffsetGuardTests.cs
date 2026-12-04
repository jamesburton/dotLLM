using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Device-free guard (#2143): the F32 / F16 scalar indexed MoE kernels address the bank by a u32 ELEMENT offset, so a routed bank of more than 2^32 elements is not served by
/// the scalar arm, and an expert adapter on it is refused at admission instead of reading another expert's weights through a wrapped offset. Block-quantised banks index
/// blocks and are not limited by this guard.
/// </summary>
public sealed class VulkanMoeIndexedOffsetGuardTests
{
    [Theory]
    [InlineData(QuantizationType.F16)]
    [InlineData(QuantizationType.F32)]
    public void ElementBanks_FitExactlyUpTo2Pow32Elements(QuantizationType qt)
    {
        Assert.True(VulkanTransformerModel.ScalarIndexedOffsetsFit(qt, 256, 1536, 4096));                 // a large real bank: 1.6e9 elements
        Assert.True(VulkanTransformerModel.ScalarIndexedOffsetsFit(qt, 4, 1, 1L << 30));                // 2^32 elements: the last index is u32 max
        Assert.False(VulkanTransformerModel.ScalarIndexedOffsetsFit(qt, 4, 1, (1L << 30) + 1));          // 4 more: the last expert's tail wraps
        Assert.True(VulkanTransformerModel.ScalarIndexedOffsetsFit(qt, 512, 2048, 4096));                // 2^32 exactly: fits
        Assert.False(VulkanTransformerModel.ScalarIndexedOffsetsFit(qt, 513, 2048, 4096));               // one expert more: expert 512 wraps to expert 0
        Assert.False(VulkanTransformerModel.ScalarIndexedOffsetsFit(qt, 384, 2048, 7168));               // DeepSeek-V3 sized F16 bank
    }

    [Theory]
    [InlineData(QuantizationType.Q8_0)]
    [InlineData(QuantizationType.Q4_K)]
    [InlineData(QuantizationType.Q4_0)]
    public void BlockQuantisedBanks_AreNotLimitedByTheElementOffsetGuard(QuantizationType qt)
        => Assert.True(VulkanTransformerModel.ScalarIndexedOffsetsFit(qt, 384, 2048, 7168));
}
