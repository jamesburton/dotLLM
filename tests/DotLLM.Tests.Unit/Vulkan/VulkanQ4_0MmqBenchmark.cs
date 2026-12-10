using System.Diagnostics;
using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQ4_0MmqBenchmark(ITestOutputHelper output)
{
    [SkippableFact]
    public void ProbeCurrentQ4_0PrefillBaseline()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_VK_Q4_0_MMQ_BENCH") == "1", "opt-in benchmark");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        var rng = new Random(1447);
        (int M, int K)[] shapes = [(2048, 2048), (11776, 2048), (2048, 11776)];
        int n = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_Q4_0_MMQ_BENCH_N"), out int parsed) ? parsed : 256;
        const int trials = 7;
        const int repetitions = 12;

        using var f32 = MatMulQ4_0GemmF32Kernel.Create(device, spvDir, QuantizationType.Q4_0);
        using var coopmat = MatMulQ4_0GemmCoopmatKernel.IsSupportedOn(device, spvDir, QuantizationType.Q4_0)
            ? MatMulQ4_0GemmCoopmatKernel.Create(device, spvDir, QuantizationType.Q4_0)
            : null;
        using var quantize = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir);
        using var mmq = MatMulQ4_0MmqKernel.TryCreate(device, spvDir);

        foreach (var (m, k) in shapes)
        {
            int rowBytes = k / 32 * 18;
            var weights = new byte[m * rowBytes];
            for (int row = 0; row < m; row++)
            {
                for (int block = 0; block < k / 32; block++)
                {
                    int offset = row * rowBytes + block * 18;
                    BitConverter.TryWriteBytes(weights.AsSpan(offset, 2), (Half)(0.01f + rng.NextSingle() * 0.02f));
                    rng.NextBytes(weights.AsSpan(offset + 2, 16));
                }
            }
            var input = new float[n * k];
            for (int i = 0; i < input.Length; i++) input[i] = rng.NextSingle() * 2f - 1f;

            using var weightBuffer = device.AllocateDeviceLocal(((long)weights.Length + 3) & ~3L);
            using var inputBuffer = device.AllocateDeviceLocal((long)input.Length * sizeof(float));
            using var outputBuffer = device.AllocateDeviceLocal((long)n * m * sizeof(float));
            using var xqBuffer = device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.PackedBytes(n, k));
            using var xdsBuffer = device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.ScaleBytes(n, k));
            device.Upload(weights, weightBuffer);
            device.Upload(input, inputBuffer);

            double Measure(Action<nint> record)
            {
                var samples = new double[trials];
                for (int trial = 0; trial < trials; trial++)
                {
                    using var context = device.CreateSubmitContext();
                    context.Begin();
                    for (int rep = 0; rep < repetitions; rep++)
                    {
                        record(context.CommandBuffer);
                        KernelSupport.ComputeToComputeBarrier(context.CommandBuffer);
                    }
                    var stopwatch = Stopwatch.StartNew();
                    context.SubmitAndWait();
                    samples[trial] = stopwatch.Elapsed.TotalMilliseconds / repetitions;
                }
                Array.Sort(samples);
                return samples[samples.Length / 2];
            }

            double f32Ms = Measure(command => f32.Record(command, weightBuffer, inputBuffer, outputBuffer, m, k, n));
            double? coopmatMs = coopmat is null
                ? null
                : Measure(command => coopmat.Record(command, weightBuffer, inputBuffer, outputBuffer, m, k, n));
            double? quantizeMs = quantize is null
                ? null
                : Measure(command => quantize.Record(command, inputBuffer, xqBuffer, xdsBuffer, n, k));
            double? mmqEndToEndMs = quantize is null || mmq is null
                ? null
                : Measure(command =>
                {
                    quantize.Record(command, inputBuffer, xqBuffer, xdsBuffer, n, k);
                    KernelSupport.ComputeToComputeBarrier(command);
                    mmq.Record(command, weightBuffer, xqBuffer, xdsBuffer, outputBuffer, m, k, n);
                });
            output.WriteLine($"Q4_0 median device={device.DeviceName} n={n} m={m} k={k} trials={trials} reps={repetitions}: " +
                $"F32 GEMM={f32Ms:F3} ms, F16 coopmat={(coopmatMs is null ? "n/a" : $"{coopmatMs.Value:F3} ms")}, " +
                $"Q8_1 quantize={(quantizeMs is null ? "n/a" : $"{quantizeMs.Value:F3} ms")}, " +
                $"Q4_0 Q8_1 MMQ end-to-end={(mmqEndToEndMs is null ? "n/a" : $"{mmqEndToEndMs.Value:F3} ms")}");
        }
    }
}
