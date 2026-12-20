using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2440: a Vulkan ring that outgrows its buffer (an append past <see cref="SlidingWindowRows.MaxAppendWithoutGrowth"/>) is admitted like every other
/// growth, with the CUDA wording, instead of letting the driver spill into shared memory. Pure: the admission predicate is the test override.
/// </summary>
[Collection("VulkanKernels")]
public sealed class VulkanRingGrowthAdmissionTests
{
    private static KvGeometry MuseLike()
    {
        var strides = new int[52];
        var windows = new int[52];
        for (int i = 0; i < 52; i++) { strides[i] = 1024; windows[i] = i % 4 == 3 ? 0 : 2048; }
        return KvGeometry.PerLayerWithWindows(strides, windows);
    }

    [Fact]
    public void AdmitRingGrowth_ChargesTheGrowthPlusOneNewBuffer_AndRefusesWithTheCudaWording()
    {
        long seen = -1;
        VulkanKvCache.GrowthAdmissionOverride = (_, bytes) => { seen = bytes; return false; };
        try
        {
            var ex = Assert.Throws<DeviceMemoryAdmissionException>(() => VulkanKvCache.AdmitRingGrowth(null!, growthBytes: 700, largestNewBufferBytes: 300));
            Assert.Equal(1000, seen);   // 700 of growth + the 300-byte buffer alive beside its old one
            Assert.Contains("Not enough free GPU memory for the KV ring regrow", ex.Message, StringComparison.Ordinal);
            Assert.Contains("Refusing rather than letting the driver spill into shared system memory", ex.Message, StringComparison.Ordinal);
        }
        finally { VulkanKvCache.GrowthAdmissionOverride = null; }

        VulkanKvCache.GrowthAdmissionOverride = (_, bytes) => bytes <= 1000;
        try { VulkanKvCache.AdmitRingGrowth(null!, 700, 300); }   // exactly fits: admitted
        finally { VulkanKvCache.GrowthAdmissionOverride = null; }
    }

    [Fact]
    public void TheDefaultPrefillChunk_StaysUnderTheNoGrowthBound_WithTileAlignment_SoNothingRegrowsByDefault()
    {
        var geom = MuseLike();
        int bound = SlidingWindowRows.MaxAppendWithoutGrowth(geom);
        Assert.Equal(2111, bound);
        foreach (int chunk in new[] { VulkanPrefillChunk.IntegratedDefault, VulkanPrefillChunk.DiscreteDefault })
        {
            Assert.True(chunk <= bound, $"default chunk {chunk} > no-growth bound {bound}");
            var rows = new SlidingWindowRows(geom, 131_072, growOnly: true, baseAlignment: 256);   // Vulkan: grow-only, 256-row tiles
            int length = 0;
            for (int step = 0; step < 200; step++)
            {
                for (int l = 0; l < geom.LayerCount; l++)
                    if (rows.TryPlan(l, length, length + chunk - 1, length, out var m)) { Assert.False(m.Resize, $"chunk {chunk} regrew layer {l} at {length}"); rows.Commit(l, m); }
                length += chunk;
            }
        }
    }
}
