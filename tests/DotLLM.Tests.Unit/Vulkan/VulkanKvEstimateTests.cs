using DotLLM.Core.Attention;
using DotLLM.Engine.KvCache.Codecs;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2440: the shared KV estimate equals the device bytes a Vulkan ring cache really allocates (rings, tile-aligned capacities, compaction
/// scratch), per storage format. An estimate that ignored the window or left out the scratch would print and admit a different number.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanKvEstimateTests
{
    private static KvGeometry Pattern()
    {
        var strides = new int[12];
        var windows = new int[12];
        for (int i = 0; i < 12; i++) { strides[i] = 64; windows[i] = i % 4 == 3 ? 0 : 128; }
        return KvGeometry.PerLayerWithWindows(strides, windows);
    }

    [SkippableTheory]
    [InlineData(VulkanKvStorage.F32, 5000)]
    [InlineData(VulkanKvStorage.F16, 5000)]
    [InlineData(VulkanKvStorage.F16, 700)]
    [InlineData(VulkanKvStorage.Q8_0, 5000)]
    [InlineData(VulkanKvStorage.Q4_0, 5000)]
    public void Estimate_EqualsTheDeviceBytesOfTheRingCache(VulkanKvStorage storage, int ctx)
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device");
        var geom = Pattern();
        using var dev = VulkanDevice.Create();
        using var cache = new VulkanKvCache(dev, geom, ctx, storage);
        var e = VulkanKvCache.Estimate(geom, ctx, storage);
        Assert.Equal(cache.DeviceBytes, e.ResidentBytes);
        Assert.True(e.PersistentScratchBytes > 0 || ctx < 400);
    }

    [SkippableTheory]
    [InlineData(8, 5000)]
    [InlineData(4, 5000)]
    [InlineData(8, 700)]
    public void TurboQuantEstimate_EqualsTheDeviceBytesOfTheTqRingCache(int bits, int ctx)
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device");
        var geom = Pattern();                                       // stride 64 = 2 kv heads x 32
        var layout = new TurboQuantLayout(HeadDim: 32, NumKvHeads: 2, MseBits: bits, TurboQuantLayout.DefaultNorm);
        var k = new TurboQuantCodec(32, bits, 0x2440UL);
        var v = new TurboQuantCodec(32, bits, 0x2440UL ^ TurboQuantCodec.VSeedMask);
        using var dev = VulkanDevice.Create();
        using var cache = new VulkanKvCache(dev, geom, ctx, layout, k.Centroids, k.RotationSigns, v.RotationSigns, k.InvSqrtD);
        var e = VulkanKvCache.EstimateTq(geom, ctx, layout);
        Assert.Equal(cache.DeviceBytes, e.ResidentBytes);
    }
}
