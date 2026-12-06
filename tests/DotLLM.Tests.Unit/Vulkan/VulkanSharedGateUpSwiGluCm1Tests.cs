using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 P4: the fused shared-expert gate + up + SwiGLU int8-coopmat dispatch against a double-precision reference over the SAME Q8_1 activations
/// the kernel reads. Gate and up carry DIFFERENT random weights (a swapped pair, a missing SiLU or a wrong activation scale each moves the output by
/// O(1) of its magnitude), and the shapes cover a partial 32-row pair tile, partial token tiles and several K steps.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanSharedGateUpSwiGluCm1Tests(ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData(77, 200, 352)]
    [InlineData(512, 512, 2048)]   // the Qwen4-35B-A3B shared expert at pp512
    [InlineData(130, 96, 1024)]
    [InlineData(3, 33, 64)]
    public void MatchesReferenceOnSameQ8_1Activations(int n, int m, int k)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var kernel = MatMulMmqCm1Kernel.TryCreateGateUpSwiGlu(device, spvDir);
        Skip.If(kernel is null, "int8-coopmat MMQ needs AMD + Sint8 16x16x16 coopmat + wave64 pinning.");
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");

        var rng = new Random(2239 + n * 7 + m * 3 + k);
        float[] wg = new float[m * k], wu = new float[m * k], b = new float[n * k];
        for (int i = 0; i < wg.Length; i++) { wg[i] = (float)(rng.NextDouble() * 2 - 1) * 0.1f; wu[i] = (float)(rng.NextDouble() * 2 - 1) * 0.1f; }
        for (int i = 0; i < b.Length; i++) b[i] = (float)(rng.NextDouble() * 2 - 1);
        byte[] gq = QuantizeRows(wg, m, k), uq = QuantizeRows(wu, m, k);
        float[] gd = Dequant(gq, m, k), ud = Dequant(uq, m, k);

        using var bufG = device.Allocate((gq.Length + 3) & ~3);
        using var bufU = device.Allocate((uq.Length + 3) & ~3);
        using var bufB = device.Allocate((long)n * k * sizeof(float));
        using var bufXq = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(n, k));
        using var bufXds = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(n, k));
        // Canary: the output buffer is padded and pre-filled; a dropped row / token store guard in the shader writes past the [n, m] extent (or over a valid
        // neighbour) and the padding or the compare catches it.
        const int Pad = 4096;
        const float Canary = 12345.678f;
        using var bufC = device.Allocate(((long)n * m + Pad) * sizeof(float));
        var canaryInit = new float[n * m + Pad];
        Array.Fill(canaryInit, Canary);
        device.Upload(canaryInit, bufC);
        device.Upload(gq, bufG);
        device.Upload(uq, bufU);
        device.Upload(b, bufB);
        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            quant.Record(ctx.CommandBuffer, bufB, bufXq, bufXds, n, k);
            KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
            kernel!.RecordGateUpSwiGlu(ctx.CommandBuffer, bufG, bufU, bufXq, bufXds, bufC, m, k, n);
            ctx.SubmitAndWait();
        }

        float[] xqF = new float[n * k / 4];
        device.Download(bufXq, xqF);
        sbyte[] xq = MemoryMarshal.Cast<float, sbyte>(xqF).ToArray();
        float[] xds = new float[n * (k / 32) * 2];
        device.Download(bufXds, xds);
        float[] c = new float[n * m + Pad];
        device.Download(bufC, c);
        for (int i = n * m; i < c.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(c[i]) == BitConverter.SingleToInt32Bits(Canary), $"store past the [n={n}, m={m}] output extent at float {i - n * m} of the padding");

        double worst = 0, scale = 0;
        for (int t = 0; t < n; t++)
            for (int r = 0; r < m; r++)
            {
                double g = 0, u = 0;
                for (int i = 0; i < k; i++)
                {
                    double x = xq[t * k + i] * (double)xds[(t * (k / 32) + i / 32) * 2];
                    g += gd[r * k + i] * x;
                    u += ud[r * k + i] * x;
                }
                double want = g / (1 + Math.Exp(-g)) * u;
                worst = Math.Max(worst, Math.Abs(want - c[t * m + r]));
                scale = Math.Max(scale, Math.Abs(want));
            }
        output.WriteLine($"n={n} m={m} k={k}: max|err|={worst:E3} max|ref|={scale:E3}");
        Assert.True(scale > 1e-3, "reference output is degenerate (would not discriminate)");
        Assert.True(worst <= 2e-4 * scale + 1e-5, $"max |ref - fused| = {worst:E3} against max |ref| {scale:E3}");
    }

    private static unsafe float[] Dequant(byte[] q, int rows, int k)
    {
        float[] d = new float[rows * k];
        long rowBytes = Dequantize.RowByteSize(k, QuantizationType.Q8_0);
        fixed (byte* p = q)
            for (int r = 0; r < rows; r++)
                Dequantize.ToFloat32((nint)(p + r * rowBytes), k, QuantizationType.Q8_0, d.AsSpan(r * k, k));
        return d;
    }

    private static byte[] QuantizeRows(float[] values, int rows, int cols)
    {
        long rowBytes = Dequantize.RowByteSize(cols, QuantizationType.Q8_0);
        byte[] bytes = new byte[rowBytes * rows];
        for (int r = 0; r < rows; r++)
            Quantize.FromFloat32(values.AsSpan(r * cols, cols), cols, QuantizationType.Q8_0, bytes.AsSpan((int)(r * rowBytes), (int)rowBytes));
        return bytes;
    }
}
