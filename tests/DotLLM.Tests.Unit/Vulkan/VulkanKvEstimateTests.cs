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

    [SkippableFact]
    public void RingRegrow_IsAdmitted_ARefusalLeavesTheCacheUntouched_AndAnAdmittedGrowthIsWhatTheEstimateChargesAtMost()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device");
        var geom = Pattern();
        const int ctx = 9000;
        using var dev = VulkanDevice.Create();
        using var cache = new VulkanKvCache(dev, geom, ctx, VulkanKvStorage.F16);
        long before = cache.DeviceBytes;
        int[] positions = Enumerable.Range(0, 3000).ToArray();   // far past the ring's free part: every windowed layer must grow

        VulkanKvCache.GrowthAdmissionOverride = (_, _) => false;
        try
        {
            Assert.Throws<DotLLM.Core.Configuration.DeviceMemoryAdmissionException>(() => cache.EnsureWindowCapacity(positions));
            Assert.Equal(before, cache.DeviceBytes);                 // refused before any buffer was replaced
        }
        finally { VulkanKvCache.GrowthAdmissionOverride = null; }

        VulkanKvCache.GrowthAdmissionOverride = (_, _) => true;
        try { Assert.True(cache.EnsureWindowCapacity(positions)); }
        finally { VulkanKvCache.GrowthAdmissionOverride = null; }
        var e = VulkanKvCache.Estimate(geom, ctx, VulkanKvStorage.F16, appendRows: 3000);
        Assert.True(cache.DeviceBytes > before);
        Assert.True(cache.DeviceBytes <= e.ResidentBytes + e.ResizePeakExtraBytes, $"{cache.DeviceBytes} > estimate {e.ResidentBytes + e.ResizePeakExtraBytes}");
    }
}
