using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Issue #912: the fused activation + Q8_1 row quantize used between the routed-expert gate/up and down MMVQ must be BIT-IDENTICAL to the standalone
/// activation kernel (<see cref="SwiGluF32Kernel"/> / <c>VulkanGptOssKernels.RecordSwiGluOai</c>) followed by <see cref="QuantizeQ8_1RowsKernel"/>:
/// the fusion removes a dispatch and a barrier, it must not move a logit. xq and xds are compared exactly.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanSwiGluQuantizeRowsKernelTests
{
    [SkippableTheory]
    [InlineData(1536, 4, false, false)]    // GLM-4.7-Flash: top-4 rows of the 1536-wide expert intermediate
    [InlineData(2880, 4, true, false)]     // gpt-oss: clamped SwiGLU, 90 blocks per row
    [InlineData(2880, 1, true, false)]
    [InlineData(256, 15, false, false)]    // the arm's row ceiling x topK 1
    [InlineData(2880, 15, true, false)]
    [InlineData(32, 1, false, false)]      // single block
    // #2239 V4: the coalesced twin (8 lanes per block) over the same shapes plus the Qwen4-35B prefill shape (512 tokens x top-8, interm 512)
    [InlineData(1536, 4, false, true)]
    [InlineData(2880, 4, true, true)]
    [InlineData(2880, 1, true, true)]
    [InlineData(256, 15, false, true)]
    [InlineData(2880, 15, true, true)]
    [InlineData(32, 1, false, true)]
    [InlineData(512, 4096, false, true)]
    [InlineData(512, 4096, false, false)]
    [InlineData(32, 3, false, true)]       // 24 lanes: a workgroup that is not a whole number of clusters' worth of 64
    public void BitIdenticalToStandalonePair(int k, int rows, bool oai, bool coalesced)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var fused = SwiGluQuantizeRowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("swiglu_quantize_q8_1_rows.spv missing.");
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");
        using var swiglu = SwiGluF32Kernel.Create(device, spvDir);
        if (coalesced) Assert.True(fused.HasCoalesced, "swiglu_quantize_q8_1_rows_coal.spv did not load: the coalesced arm would silently test the original kernel.");
        using var gpt = VulkanGptOssKernels.Create(device, spvDir);

        int n = k * rows;
        var rng = new Random(0x912 + k + rows * 7 + (oai ? 1 : 0));
        float[] gate = new float[n], up = new float[n];
        for (int i = 0; i < n; i++)
        {
            gate[i] = (i % 89 == 0) ? 0f : (float)((rng.NextDouble() * 2 - 1) * (oai ? 12 : 1 + (i % 11)));   // oai: clamp region (|x| > 7) is exercised
            up[i] = (float)((rng.NextDouble() * 2 - 1) * (oai ? 12 : 0.7));
        }
        using var gBuf = device.Allocate((long)n * 4);
        using var uBuf = device.Allocate((long)n * 4);
        using var actBuf = device.Allocate((long)n * 4);
        using var xqRef = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(rows, k));
        using var xdsRef = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(rows, k));
        using var xqF = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(rows, k));
        using var xdsF = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(rows, k));
        device.Upload(gate, gBuf);
        device.Upload(up, uBuf);

        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            if (oai) gpt.RecordSwiGluOai(ctx.CommandBuffer, gBuf, uBuf, actBuf, n);
            else swiglu.Record(ctx.CommandBuffer, gBuf, uBuf, actBuf, n);
            KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
            quant.Record(ctx.CommandBuffer, actBuf, xqRef, xdsRef, rows, k);
            fused.Record(ctx.CommandBuffer, gBuf, uBuf, xqF, xdsF, n, oai, coalesced);
            ctx.SubmitAndWait();
        }
        uint[] a = Bits(device, xqRef, n / 4), b = Bits(device, xqF, n / 4);
        for (int i = 0; i < a.Length; i++) Assert.True(a[i] == b[i], $"xq[{i}] (k={k} rows={rows} oai={oai}): pair 0x{a[i]:X8} fused 0x{b[i]:X8}");
        float[] sa = new float[n / 16], sb = new float[n / 16];
        device.Download(xdsRef, sa);
        device.Download(xdsF, sb);
        for (int i = 0; i < sa.Length; i++) Assert.True(sa[i].Equals(sb[i]), $"xds[{i}] (k={k} rows={rows} oai={oai}): pair {sa[i]:G9} fused {sb[i]:G9}");
        Assert.Contains(a, w => w != 0u);   // not a vacuous all-zero comparison
    }

    private static uint[] Bits(VulkanDevice device, VulkanDevice.Buffer buf, int count)
    {
        float[] f = new float[count];
        device.Download(buf, f);
        return Array.ConvertAll(f, BitConverter.SingleToUInt32Bits);
    }
}

/// <summary>
/// #2239 V4: the coalesced SwiGLU-Q8_1 twin dispatches n/256 workgroups, 8x the one-thread kernel's n/2048. Above the device's
/// <c>maxComputeWorkGroupCount[0]</c> (spec minimum 65535) it must fall back; pure logic, no device needed.
/// </summary>
public sealed class SwiGluQuantizeRowsDispatchLimitTests
{
    [Fact]
    public void WorkgroupCounts_AreNOver256Coalesced_AndNOver2048OneThread()
    {
        Assert.Equal(8192, SwiGluQuantizeRowsKernel.Workgroups(512L * 4096, coalesced: true));
        Assert.Equal(1024, SwiGluQuantizeRowsKernel.Workgroups(512L * 4096, coalesced: false));
        Assert.Equal(1, SwiGluQuantizeRowsKernel.Workgroups(32, coalesced: true));    // 8 lanes round up to one group
        Assert.Equal(1, SwiGluQuantizeRowsKernel.Workgroups(32, coalesced: false));
    }

    [Theory]
    [InlineData(4095, true)]     // 4095 rows x (512 interm x top-8): 65520 groups
    [InlineData(4096, false)]    // 65536 groups: one over the spec-minimum limit
    [InlineData(8192, false)]
    public void CoalescedFits_FlipsAtTheSpecMinimumLimit(int rows, bool fits)
    {
        long n = (long)rows * 512 * 8;
        Assert.Equal(fits, SwiGluQuantizeRowsKernel.CoalescedFits(n, 65535));
        // The fallback kernel needs 8x fewer groups, so it still fits where the twin does not.
        Assert.True(SwiGluQuantizeRowsKernel.Workgroups(n, coalesced: false) <= 65535);
        // A device with a larger limit (NVIDIA/AMD report 2^31-1 or 2^32-1) keeps the twin.
        Assert.True(SwiGluQuantizeRowsKernel.CoalescedFits(n, uint.MaxValue));
    }
}
