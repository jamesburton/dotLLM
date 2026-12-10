using System.Diagnostics;
using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQ8_1ScaleContractBenchmark(ITestOutputHelper output)
{
    [SkippableFact]
    public void CompareQ4_0DecodeBaselineAndFp16Contract()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_VK_Q8_1_SCALE_BENCH") == "1", "opt-in GPU benchmark");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        string baselineDir = Environment.GetEnvironmentVariable("DOTLLM_VK_Q8_1_BASELINE_SPV") ?? "";
        Skip.If(string.IsNullOrWhiteSpace(baselineDir), "Set DOTLLM_VK_Q8_1_BASELINE_SPV to a directory containing baseline Q4_0 MMVQ SPIR-V.");

        using var device = VulkanDevice.Create();
        using var quant = QuantizeQ8_1Kernel.TryCreate(device, spvDir)
            ?? throw new Xunit.Sdk.XunitException("quantize_q8_1.spv missing.");
        var rng = new Random(12541);
        foreach (int k in new[] { 2048, 11776 })
        {
            const int m = 2048;
            int rowBytes = k / 32 * QuantFormat.Q4_0BlockBytes;
            byte[] weights = new byte[m * rowBytes];
            for (int row = 0; row < m; row++)
            for (int block = 0; block < k / 32; block++)
            {
                int offset = row * rowBytes + block * QuantFormat.Q4_0BlockBytes;
                BitConverter.TryWriteBytes(weights.AsSpan(offset, 2), (Half)(0.01f + rng.NextSingle() * 0.02f));
                rng.NextBytes(weights.AsSpan(offset + 2, 16));
            }
            float[] input = new float[k];
            for (int i = 0; i < k; i++) input[i] = rng.NextSingle() * 2f - 1f;
            using var bufW = device.AllocateDeviceLocal(weights.Length);
            using var bufX = device.AllocateDeviceLocal((long)k * sizeof(float));
            using var bufXq = device.AllocateDeviceLocal(QuantizeQ8_1Kernel.PackedBytes(k));
            using var bufXds = device.AllocateDeviceLocal(QuantizeQ8_1Kernel.ScaleBytes(k));
            using var bufY = device.AllocateDeviceLocal((long)m * sizeof(float));
            device.Upload(weights, bufW);
            device.Upload(input, bufX);
            using (var ctx = device.CreateSubmitContext())
            {
                ctx.Begin();
                quant.Record(ctx.CommandBuffer, bufX, bufXq, bufXds, k);
                ctx.SubmitAndWait();
            }

            foreach (bool v2 in new[] { false, true })
            {
                using var baseline = MatMulQ4_0MmvqKernel.TryCreate(device, baselineDir, v2, QuantizationType.Q4_0)
                    ?? throw new Xunit.Sdk.XunitException($"Baseline Q4_0 MMVQ V{(v2 ? 2 : 1)} SPIR-V missing.");
                using var candidate = MatMulQ4_0MmvqKernel.TryCreate(device, spvDir, v2, QuantizationType.Q4_0)
                    ?? throw new Xunit.Sdk.XunitException($"Candidate Q4_0 MMVQ V{(v2 ? 2 : 1)} SPIR-V missing.");

                double Measure(MatMulQ4_0MmvqKernel kernel)
                {
                    double[] samples = new double[7];
                    for (int trial = 0; trial < samples.Length; trial++)
                    {
                        using var ctx = device.CreateSubmitContext();
                        ctx.Begin();
                        for (int rep = 0; rep < 24; rep++)
                        {
                            kernel.Record(ctx.CommandBuffer, bufW, bufXq, bufXds, bufY, m, k);
                            KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
                        }
                        var sw = Stopwatch.StartNew();
                        ctx.SubmitAndWait();
                        samples[trial] = sw.Elapsed.TotalMilliseconds / 24;
                    }
                    Array.Sort(samples);
                    return samples[samples.Length / 2];
                }

                double oldMs = Measure(baseline);
                double newMs = Measure(candidate);
                output.WriteLine($"Q8_1 scale contract device={device.DeviceName} M={m} K={k} V{(v2 ? 2 : 1)}: baseline={oldMs:F4} ms, fp16-contract={newMs:F4} ms, ratio={newMs / oldMs:F3}x");
            }
        }
    }
}
