using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanMatMulQ4_0MmqKernelTests
{
    [SkippableFact]
    public void Dp4aMatchesQ8_1OracleAcrossOddQ4_0RowStrides()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var kernel = MatMulQ4_0MmqKernel.TryCreate(device, spvDir);
        Skip.If(kernel is null, "Q4_0 dp4a MMQ unavailable on this device.");
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir)
            ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");

        const int m = 3, n = 5, k = 96, blocks = k / 32;
        int rowBytes = blocks * QuantFormat.Q4_0BlockBytes;
        byte[] weights = new byte[m * rowBytes];
        var random = new Random(1447);
        for (int row = 0; row < m; row++)
        for (int block = 0; block < blocks; block++)
        {
            int offset = row * rowBytes + block * QuantFormat.Q4_0BlockBytes;
            float d = 0.015f * (block + 1) * (row + 1);
            BitConverter.TryWriteBytes(weights.AsSpan(offset, 2), (Half)d);
            random.NextBytes(weights.AsSpan(offset + 2, 16));
        }

        float[] input = new float[n * k];
        for (int i = 0; i < input.Length; i++) input[i] = (float)(random.NextDouble() * 1.8 - 0.9);
        using var bufW = device.Allocate(weights.Length);
        using var bufB = device.Allocate((long)input.Length * sizeof(float));
        using var bufXq = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(n, k));
        using var bufXds = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(n, k));
        using var bufC = device.Allocate((long)n * m * sizeof(float));
        device.Upload(weights, bufW);
        device.Upload(input, bufB);
        using (var context = device.CreateSubmitContext())
        {
            context.Begin();
            quant.Record(context.CommandBuffer, bufB, bufXq, bufXds, n, k);
            KernelSupport.ComputeToComputeBarrier(context.CommandBuffer);
            kernel!.Record(context.CommandBuffer, bufW, bufXq, bufXds, bufC, m, k, n);
            context.SubmitAndWait();
        }

        float[] packedX = new float[n * k / 4];
        device.Download(bufXq, packedX);
        sbyte[] xq = MemoryMarshal.Cast<float, sbyte>(packedX).ToArray();
        float[] xds = new float[n * blocks * 2];
        device.Download(bufXds, xds);
        float[] actual = new float[n * m];
        device.Download(bufC, actual);

        for (int token = 0; token < n; token++)
        for (int row = 0; row < m; row++)
        {
            float expected = 0;
            for (int block = 0; block < blocks; block++)
            {
                int offset = row * rowBytes + block * QuantFormat.Q4_0BlockBytes;
                float d = (float)BitConverter.ToHalf(weights.AsSpan(offset, 2));
                int dsOffset = (token * blocks + block) * 2;
                float dx = (float)(Half)xds[dsOffset];
                float sx = (float)(Half)xds[dsOffset + 1];
                int dot = 0;
                for (int i = 0; i < 32; i++)
                {
                    byte packed = weights[offset + 2 + (i & 15)];
                    int q = (i < 16 ? packed : packed >> 4) & 15;
                    dot += q * xq[token * k + block * 32 + i];
                }
                expected += MathF.FusedMultiplyAdd(d * dx, dot, (-8f * d) * sx);
            }
            Assert.InRange(MathF.Abs(actual[token * m + row] - expected), 0, 2e-5f * MathF.Max(1, MathF.Abs(expected)));
        }
    }
}
