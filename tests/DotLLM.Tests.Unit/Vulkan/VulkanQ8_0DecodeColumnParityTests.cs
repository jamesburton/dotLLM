using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2296: the Q8_0 projections of a 2..16-row forward must reproduce, bit for bit, the kernels one-token decode dispatches: the single
/// MMVQ (Q / K / V, LM head), the dual MMVQ (gate / up) and the residual-fused MMVQ (o / down). Greedy speculative output depends on it.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public class VulkanQ8_0DecodeColumnParityTests
{
    [SkippableTheory]
    [InlineData(2048, 2048)]    // Llama-3.2-1B q / o
    [InlineData(512, 2048)]     // k / v
    [InlineData(2048, 8192)]    // down
    [InlineData(40, 96)]        // K = 3 blocks: window tail
    public void MultiColumnGemv_IsBitIdenticalToEveryDecodeKernel(int m, int k)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasIntegerDotProduct, "No integer dot product.");
        const int maxRows = MatMulQ8_0MmvqMultiKernel.WideMaxColumns;
        var rng = new Random(0x2296 + m * 7 + k * 11);
        byte[] w = Quantize.FromFloat32(F16Bf16Fixture.RandomFloats(rng, m * k, 0.1f), (long)m * k, QuantizationType.Q8_0);
        float[] x = F16Bf16Fixture.RandomFloats(rng, maxRows * k, 1.0f);
        float[] residual = F16Bf16Fixture.RandomFloats(rng, m, 1.0f);

        using var multi = Require(MatMulQ8_0MmvqMultiKernel.TryCreate(device, spvDir));
        using var single = Require(MatMulQ8_0MmvqKernel.TryCreate(device, spvDir));
        using var dual = Require(MatMulQ8_0MmvqDualKernel.TryCreate(device, spvDir));
        using var fused = Require(MatMulQ8_0MmvqResidualKernel.TryCreate(device, spvDir));
        using var quantRows = Require(QuantizeQ8_1RowsKernel.TryCreate(device, spvDir));
        using var quantOne = Require(QuantizeQ8_1Kernel.TryCreate(device, spvDir));
        using var add = AddKernel.Create(device, spvDir);

        using var bw = device.Allocate(((long)w.Length + 3) & ~3L);
        using var bx = device.Allocate((long)maxRows * k * 4);
        using var bx1 = device.Allocate((long)k * 4);
        using var bxq = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(maxRows, k));
        using var bxds = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(maxRows, k));
        using var bxq1 = device.Allocate(QuantizeQ8_1Kernel.PackedBytes(k));
        using var bxds1 = device.Allocate(QuantizeQ8_1Kernel.ScaleBytes(k));
        using var by = device.Allocate((long)maxRows * m * 4);
        using var br = device.Allocate((long)maxRows * m * 4);
        using var bsum = device.Allocate((long)maxRows * m * 4);
        using var one = device.Allocate((long)m * 4);
        using var dualA = device.Allocate((long)m * 4);
        using var dualB = device.Allocate((long)m * 4);
        using var res1 = device.Allocate((long)m * 4);
        using var fusedOut = device.Allocate((long)m * 4);
        device.Upload(new ReadOnlySpan<byte>(w), bw);
        device.Upload(x, bx);
        device.Upload(residual, res1);
        var residualRows = new float[maxRows * m];
        for (int r = 0; r < maxRows; r++) residual.CopyTo(residualRows, r * m);
        device.Upload(residualRows, br);

        // Decode, one row at a time.
        var singles = new float[maxRows][];
        var fusedRows = new float[maxRows][];
        for (int c = 0; c < maxRows; c++)
        {
            device.Upload(x.AsSpan(c * k, k).ToArray(), bx1);
            Submit(device, cmd =>
            {
                quantOne.Record(cmd, bx1, bxq1, bxds1, k);
                KernelSupport.ComputeToComputeBarrier(cmd);
                single.Record(cmd, bw, bxq1, bxds1, one, m, k);
                dual.Record(cmd, bw, bw, bxq1, bxds1, dualA, dualB, mA: m, mB: m, k: k);
                fused.Record(cmd, bw, bxq1, bxds1, res1, fusedOut, m, k);
            });
            singles[c] = Read(device, one, m);
            AssertBits(singles[c], Read(device, dualA, m), $"dual A vs single, row {c}");
            AssertBits(singles[c], Read(device, dualB, m), $"dual B vs single, row {c}");
            fusedRows[c] = Read(device, fusedOut, m);
        }

        var failures = new List<string>();
        for (int n = 2; n <= maxRows; n++)
        {
            int rows = n;
            Submit(device, cmd =>
            {
                quantRows.Record(cmd, bx, bxq, bxds, rows, k);
                KernelSupport.ComputeToComputeBarrier(cmd);
                multi.Record(cmd, bw, bxq, bxds, by, m, k, rows);
                KernelSupport.ComputeToComputeBarrier(cmd);
                add.Record(cmd, br, by, bsum, rows * m);
            });
            float[] y = Read(device, by, rows * m), sum = Read(device, bsum, rows * m);
            int gemv = 0, residualDiff = 0;
            for (int c = 0; c < rows; c++)
                for (int i = 0; i < m; i++)
                {
                    if (BitConverter.SingleToInt32Bits(y[c * m + i]) != BitConverter.SingleToInt32Bits(singles[c][i])) gemv++;
                    if (BitConverter.SingleToInt32Bits(sum[c * m + i]) != BitConverter.SingleToInt32Bits(fusedRows[c][i])) residualDiff++;
                }
            if (gemv != 0 || residualDiff != 0)
                failures.Add($"n={rows}: {gemv} of {rows * m} GEMV outputs and {residualDiff} residual sums differ");
        }

        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    private static T Require<T>(T? kernel) where T : class
        => kernel ?? throw new Xunit.Sdk.XunitException($"{typeof(T).Name} unavailable");

    private static void Submit(VulkanDevice device, Action<nint> record)
    {
        using var ctx = device.CreateSubmitContext();
        ctx.Begin();
        record(ctx.CommandBuffer);
        ctx.SubmitAndWait();
    }

    private static float[] Read(VulkanDevice device, VulkanDevice.Buffer buffer, int count)
    {
        var result = new float[count];
        device.Download(buffer, result);
        return result;
    }

    private static void AssertBits(float[] expected, float[] actual, string what)
        => Assert.True(MemoryMarshal.AsBytes<float>(expected).SequenceEqual(MemoryMarshal.AsBytes<float>(actual)), what);
}
