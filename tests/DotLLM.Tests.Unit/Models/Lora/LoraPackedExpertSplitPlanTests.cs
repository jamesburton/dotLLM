using DotLLM.Core.Lora;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// The Vulkan packed expert LoRA buffer plan (#2143), pure (no device): with no rank cap a (layer, projection) group can exceed <c>maxStorageBufferRange</c> (the old code hit
/// <c>checked((int)(bPer * count))</c> past 2^31 elements and never checked the device limit), so it is split into buffers of at most <see cref="VulkanLoraAdapter.SlotsPerPackedBuffer"/>
/// experts, one expert larger than the limit is a typed refusal, and the descriptor-set admission counts buffers.
/// </summary>
public sealed class LoraPackedExpertSplitPlanTests
{
    private const ulong FourGiB = uint.MaxValue;

    [Theory]
    [InlineData(256, 128, 7168, 2048, -1)]   // F32; a DeepSeek-class expert at rank 128, F32 (the dense host's format): 3.5 MiB per expert
    [InlineData(256, 128, 7168, 2048, 0)]    // F16
    [InlineData(256, 4096, 7168, 2048, 0)]   // F16, rank 4096: 56 MiB per expert
    public void Plan_KeepsEveryBufferWithinTheRange_AndCoversEveryExpert(int experts, int rank, int inDim, int outDim, int formatId)
    {
        var format = (VulkanLoraAdapter.FactorFormat)formatId;
        int per = VulkanLoraAdapter.SlotsPerPackedBuffer(rank, inDim, outDim, format, FourGiB);
        Assert.True(per >= 1);
        long bytesB = VulkanLoraAdapter.FactorBytes((long)Math.Min(per, experts) * rank * inDim, format);
        long bytesA = VulkanLoraAdapter.FactorBytes((long)Math.Min(per, experts) * outDim * rank, format);
        Assert.True((ulong)bytesB <= FourGiB && (ulong)bytesA <= FourGiB, $"{per} slots: B {bytesB}, A {bytesA} bytes exceed the range");
        long next = VulkanLoraAdapter.FactorBytes((long)(per + 1) * Math.Max(rank * (long)inDim, outDim * (long)rank), format);
        Assert.True((ulong)next > FourGiB - 4, $"{per} slots is not the largest count that fits");   // tight: one more slot would not fit
    }

    [Fact]
    public void Plan_SplitsAGroupPastTheRange()
    {
        // F32, rank 4096, 7168 x 2048: 117 MiB per expert, 36 per 4 GiB buffer: 256 experts take 8 buffers (the old code: checked((int)) overflow at upload, or an unbindable buffer).
        int per = VulkanLoraAdapter.SlotsPerPackedBuffer(4096, 7168, 2048, VulkanLoraAdapter.FactorFormat.F32, FourGiB);
        Assert.Equal(36, per);
        Assert.Equal(8, (256 + per - 1) / per);
    }

    [Fact]
    public void OneExpertAboveTheRange_IsATypedRefusal()
    {
        var e = Assert.Throws<LoraNotSupportedException>(() => VulkanLoraAdapter.SlotsPerPackedBuffer(1 << 20, 7168, 2048, VulkanLoraAdapter.FactorFormat.F16, FourGiB, layer: 3, kind: "up_proj"));
        Assert.Contains("maxStorageBufferRange", e.Message);
        Assert.Contains("layer 3", e.Message);
    }

    [Fact]
    public void UnreadableRange_FallsBackToTheShaderOffsetCeiling()
    {
        Assert.Equal((ulong)uint.MaxValue, VulkanLoraAdapter.EffectiveMaxRange(0));
        Assert.Equal((ulong)uint.MaxValue, VulkanLoraAdapter.EffectiveMaxRange(ulong.MaxValue));
        Assert.Equal(1UL << 27, VulkanLoraAdapter.EffectiveMaxRange(1UL << 27));   // Vulkan's floor
    }

    [Fact]
    public void FactorBytes_PadsSixteenBitToAWord_InLong()
    {
        Assert.Equal(12L, VulkanLoraAdapter.FactorBytes(3, VulkanLoraAdapter.FactorFormat.F32));
        Assert.Equal(8L, VulkanLoraAdapter.FactorBytes(3, VulkanLoraAdapter.FactorFormat.F16));
        Assert.Equal(4L * (1L << 31), VulkanLoraAdapter.FactorBytes(1L << 32, VulkanLoraAdapter.FactorFormat.BF16));   // 2^32 elements: no int overflow
    }

    private static LoraAdapter Experts(int layers, int experts, int rank, int inDim, int outDim)
    {
        var a = new LoraAdapter("experts", rank, rank, ["fixture"]);
        for (int l = 0; l < layers; l++)
            for (int e = 0; e < experts; e++)
                foreach (var kind in new[] { "gate_proj", "up_proj", "down_proj" })
                {
                    (int i, int o) = kind == "down_proj" ? (outDim, inDim) : (inDim, outDim);
                    a.AddLayerWeights(l, $"mlp.experts.{e}.{kind}",
                        new LoraLayerWeights(LoraAdapter.AllocAligned((long)o * rank), LoraAdapter.AllocAligned((long)rank * i), i, o));
                }
        return a;
    }

    [Fact]
    public void CountPackedBuffers_IsOnePerGroup_UntilTheRangeSplitsThem()
    {
        using var a = Experts(layers: 2, experts: 4, rank: 8, inDim: 16, outDim: 24);
        Assert.Equal(6, VulkanLoraAdapter.CountPackedBuffers(a, VulkanLoraAdapter.FactorFormat.F32, FourGiB));   // 2 layers x 3 projections
        // A range that holds exactly one expert's largest factor (8 x 24 F32 = 768 bytes, + the 4-byte pad): every expert gets its own buffer.
        Assert.Equal(24, VulkanLoraAdapter.CountPackedBuffers(a, VulkanLoraAdapter.FactorFormat.F32, 768 + 4));
        // Two experts per buffer.
        Assert.Equal(12, VulkanLoraAdapter.CountPackedBuffers(a, VulkanLoraAdapter.FactorFormat.F32, 2 * 768 + 4));
    }
}
