using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2425 D3: the 16-weights-per-lane Q4_K MMVQ (<c>matmul_q4_k_mmvq_k16.comp</c>) against the validated 8-per-lane kernel on the same
/// Q8_1 activations and random Q4_K blocks (every scale / min bit pattern, both nibble halves, every sub-block). Same per-sub-block
/// arithmetic, different float summation order: the outputs must agree to float rounding (1e-5 of the output RMS), far below what a
/// wrong nibble half, scale unpack (sub-blocks 4..7), min share, activation offset or block-loop tail produces.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQ4KMmvqK16Tests
{
    [SkippableTheory]
    [InlineData(1, 256)]       // one super-block: only the first half-wave has work
    [InlineData(7, 512)]       // two super-blocks: one per half-wave, no unrolled step
    [InlineData(33, 768)]      // three: odd count, tail on half-wave 0
    [InlineData(64, 2816)]     // eleven: unrolled steps plus a tail
    [InlineData(300, 4096)]    // sixteen: even count, no tail
    [InlineData(257, 6656)]    // Glimmer hidden (26 super-blocks)
    [InlineData(65, 19968)]    // Glimmer FFN (78 super-blocks)
    public void K16_MatchesK8OnTheSameActivations(int m, int k)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasIntegerDotProduct, "no integer dot product");
        using var quant = QuantizeQ8_1Kernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1.spv missing");
        using var k8 = MatMulQ4KMmvqKernel.TryCreate(device, spvDir, sixteenPerLane: false) ?? throw new Xunit.Sdk.XunitException("k8 missing");
        using var k16 = MatMulQ4KMmvqKernel.TryCreate(device, spvDir, sixteenPerLane: true) ?? throw new Xunit.Sdk.XunitException("k16 missing");
        Assert.True(k16.SixteenPerLane);
        Assert.False(k8.SixteenPerLane);

        var rng = new Random(0x2425 + m * 31 + k);
        int blocks = m * (k / 256);
        byte[] w = new byte[blocks * 144];
        rng.NextBytes(w);
        for (int b = 0; b < blocks; b++)
        {
            BitConverter.TryWriteBytes(w.AsSpan(b * 144, 2), (Half)(0.001f + rng.NextSingle() * 0.003f));
            BitConverter.TryWriteBytes(w.AsSpan(b * 144 + 2, 2), (Half)(0.001f + rng.NextSingle() * 0.003f));
        }
        float[] x = new float[k];
        for (int i = 0; i < k; i++) x[i] = rng.NextSingle() * 2f - 1f;

        using var bufW = device.Allocate(w.Length);
        using var bufX = device.Allocate((long)k * 4);
        using var xq = device.Allocate(QuantizeQ8_1Kernel.PackedBytes(k));
        using var xds = device.Allocate(QuantizeQ8_1Kernel.ScaleBytes(k));
        using var y8 = device.Allocate((long)m * 4);
        using var y16 = device.Allocate((long)m * 4);
        device.Upload(new ReadOnlySpan<byte>(w), bufW);
        device.Upload(x, bufX);
        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            quant.Record(ctx.CommandBuffer, bufX, xq, xds, k);
            KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
            k8.Record(ctx.CommandBuffer, bufW, xq, xds, y8, m, k);
            k16.Record(ctx.CommandBuffer, bufW, xq, xds, y16, m, k);
            ctx.SubmitAndWait();
        }
        float[] a = new float[m], b16 = new float[m];
        device.Download(y8, a);
        device.Download(y16, b16);

        double ss = 0, maxDiff = 0;
        for (int i = 0; i < m; i++) { ss += (double)a[i] * a[i]; maxDiff = Math.Max(maxDiff, Math.Abs(a[i] - b16[i])); }
        double rms = Math.Sqrt(ss / m);
        Assert.True(rms > 1e-3, $"output RMS {rms} too small for the comparison to mean anything");
        Assert.True(maxDiff <= 1e-5 * rms + 1e-7, $"k16 vs k8: max |diff| {maxDiff:E3} against RMS {rms:E3} (m={m}, k={k})");
    }
}
