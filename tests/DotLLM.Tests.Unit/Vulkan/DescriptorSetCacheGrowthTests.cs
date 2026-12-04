using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2143: a kernel that needs more than <see cref="DescriptorSetCache.Capacity"/> distinct buffer tuples inside ONE command buffer (a LoRA adapter with thousands of
/// routed-expert sites) used to throw mid-recording. The cache now chains a device-owned overflow pool and grows; sets already recorded are never freed, so every
/// dispatch of the command buffer must still write its own output buffer.
/// </summary>
/// <remarks>
/// Fails against the pre-#2143 cache (the overflow guard throws at tuple Capacity + 1) and against a cache that keeps allocating from the kernel's own pool
/// (<c>vkAllocateDescriptorSets</c> returns VK_ERROR_OUT_OF_POOL_MEMORY). A cache that reset its pool on overflow instead would free sets already bound in the
/// recording: the per-buffer output check is the guard for that form.
/// </remarks>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class DescriptorSetCacheGrowthTests
{
    private const int N = 64;

    [SkippableFact]
    public void MoreTuplesThanOnePoolInOneCommandBuffer_GrowsIntoAnOverflowPool_AndEveryDispatchWritesItsOwnOutput()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);

        using var device = VulkanDevice.Create();
        using var kernel = AddKernel.Create(device, spvDir);
        using var a = device.Allocate(N * sizeof(float));
        using var b = device.Allocate(N * sizeof(float));
        var av = new float[N]; var bv = new float[N];
        for (int i = 0; i < N; i++) { av[i] = i; bv[i] = 1000f + 2 * i; }
        device.Upload(av, a);
        device.Upload(bv, b);

        int tuples = DescriptorSetCache.Capacity + 200;   // crosses into one overflow pool
        var outs = new List<VulkanDevice.Buffer>(tuples);
        var sentinel = Enumerable.Repeat(-1f, N).ToArray();
        try
        {
            for (int i = 0; i < tuples; i++)
            {
                var c = device.Allocate(N * sizeof(float));
                outs.Add(c);
                device.Upload(sentinel, c);
            }

            // Round 1: every tuple recorded into ONE command buffer.
            Record(device, kernel, a, b, outs);
            Assert.Equal(tuples, kernel.DescriptorCache.Count);
            Assert.Equal(1, kernel.DescriptorCache.OverflowPoolCount);
            AssertAllWritten(device, outs, av, bv, "round 1");

            // Round 2, after a Reset (what an adapter switch does): the overflow pool is reset and reused, not leaked or re-created.
            kernel.InvalidateDescriptorCache();
            foreach (var c in outs) device.Upload(sentinel, c);
            Record(device, kernel, a, b, outs);
            Assert.Equal(tuples, kernel.DescriptorCache.Count);
            Assert.Equal(1, kernel.DescriptorCache.OverflowPoolCount);
            AssertAllWritten(device, outs, av, bv, "round 2 (after Reset)");
        }
        finally
        {
            foreach (var c in outs) c.Dispose();
        }
    }

    private static void Record(VulkanDevice device, AddKernel kernel, VulkanDevice.Buffer a, VulkanDevice.Buffer b, List<VulkanDevice.Buffer> outs)
    {
        using var ctx = device.CreateSubmitContext();
        ctx.Begin();
        foreach (var c in outs) kernel.Record(ctx.CommandBuffer, a, b, c, N);
        ctx.SubmitAndWait();
    }

    private static void AssertAllWritten(VulkanDevice device, List<VulkanDevice.Buffer> outs, float[] av, float[] bv, string tag)
    {
        var got = new float[N];
        for (int i = 0; i < outs.Count; i++)
        {
            device.Download(outs[i], got);
            for (int j = 0; j < N; j++)
                Assert.True(got[j] == av[j] + bv[j], $"[{tag}] dispatch {i} (tuple {(i < DescriptorSetCache.Capacity ? "in the kernel's pool" : "in the overflow pool")}) element {j}: {got[j]} != {av[j] + bv[j]}");
        }
    }
}
