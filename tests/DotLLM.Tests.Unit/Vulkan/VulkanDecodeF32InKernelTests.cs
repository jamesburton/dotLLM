using System.Runtime.InteropServices;
using DotLLM.Cpu.Kernels;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 D1 / D2: the two F32-activation decode kernels against a host reference over the SAME packed weight bytes.
/// <list type="bullet">
/// <item><see cref="MoeIndexedMatmulQ5KF32InSwigluKernel"/>: <c>y[n] = w[n] * dequant(bank[idx[n]]) . (silu(gate[n]) * up[n])</c>. The fixture gives every
/// row a different expert, a different routing weight and Q5_K blocks with non-zero scales, mins and high bits, so a wrong scale/min extraction, a dropped
/// router weight, or a fixed expert id all move the output well past the tolerance (checked by mutation, see the PR).</item>
/// <item><see cref="MatMulQ8_0F32InPairKernel"/>: rows <c>[0, m0)</c> from the first tensor and <c>[m0, m0 + m1)</c> from the second, into two outputs; an
/// inject-row offset error reads the wrong tensor or writes the wrong output.</item>
/// </list>
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanDecodeF32InKernelTests
{
    private const double Tol = 2e-4;   // F32 activation, F32 accumulation: reduction-order noise only (the int8-activation MMVQ needs 2e-2)

    [SkippableTheory]
    [InlineData(4, 8, 16, 2048, 512)]   // Qwen4-35B-A3B decode down: topK 8, M = hidden, K = expert intermediate
    [InlineData(2, 8, 16, 2048, 512)]
    [InlineData(1, 8, 16, 2048, 512)]
    [InlineData(4, 8, 16, 2048, 1024)]
    [InlineData(4, 5, 7, 12, 768)]      // odd expert count, K = 3 super-blocks
    [InlineData(4, 1, 3, 8, 256)]       // single row, single super-block
    public void Q5KDown_MatchesHostReference_WithSwigluAndRouterWeightFolded(int nr, int n, int numExperts, int m, int k)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var kernel = MoeIndexedMatmulQ5KF32InSwigluKernel.TryCreate(device, spvDir, nr)
            ?? throw new Xunit.Sdk.XunitException("moe_indexed_matmul_q5_k_f32in_swiglu.spv missing.");

        var rng = new Random(0x2239D1 + nr * 13 + n * 7 + m + k);
        var experts = Enumerable.Range(0, numExperts)
            .Select(_ => Q5KFixture.QuantizeRows(Q4KFixture.RandomFloats(rng, m * k, 0.1f), m, k)).ToArray();
        byte[] bank = experts.SelectMany(b => b).ToArray();
        float[] gate = Q4KFixture.RandomFloats(rng, n * k, 3f);
        float[] up = Q4KFixture.RandomFloats(rng, n * k, 1.5f);
        int[] indices = Enumerable.Range(0, n).Select(i => (i * 5 + 2) % numExperts).ToArray();
        float[] wts = Enumerable.Range(0, n).Select(i => 0.05f + 0.9f * (float)rng.NextDouble()).ToArray();

        using var bankBuf = device.Allocate(((long)bank.Length + 3) & ~3L);
        using var gateBuf = device.Allocate((long)gate.Length * sizeof(float));
        using var upBuf = device.Allocate((long)up.Length * sizeof(float));
        using var idxBuf = device.Allocate((long)n * sizeof(int));
        using var wBuf = device.Allocate((long)n * sizeof(float));
        using var yBuf = device.Allocate((long)n * m * sizeof(float));
        device.Upload(new ReadOnlySpan<byte>(bank), bankBuf);
        device.Upload(gate, gateBuf);
        device.Upload(up, upBuf);
        device.Upload(MemoryMarshal.AsBytes<int>(indices), idxBuf);
        device.Upload(wts, wBuf);
        kernel.Launch(bankBuf, gateBuf, upBuf, idxBuf, wBuf, yBuf, m, k, n, numExperts);
        float[] y = new float[(long)n * m];
        device.Download(yBuf, y);

        float maxAbs = 0;
        var expected = new float[(long)n * m];
        for (int r = 0; r < n; r++)
        {
            float[] x = new float[k];
            for (int i = 0; i < k; i++)
            {
                float g = gate[r * k + i];
                x[i] = g * (1.0f / (1.0f + MathF.Exp(-g))) * up[r * k + i];
            }
            float[] row = Q5KFixture.CpuGemmQ5K(experts[indices[r]], x, m, k, 1);
            for (int c = 0; c < m; c++) { expected[(long)r * m + c] = row[c] * wts[r]; maxAbs = MathF.Max(maxAbs, MathF.Abs(expected[(long)r * m + c])); }
        }
        Assert.True(maxAbs > 0, "the oracle is all zero - the comparison is vacuous");
        for (int i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - y[i]) <= Tol * maxAbs + 1e-6, $"cell {i} (row {i / m}, col {i % m}): expected {expected[i]:G7} got {y[i]:G7} (maxAbs {maxAbs:G6})");
    }

    [SkippableTheory]
    [InlineData(256, 4, 8192, 1, 4)]   // the gated-residual read: low-rank down + 4-row inject over K = S * H
    [InlineData(256, 4, 8192, 4, 1)]
    [InlineData(10, 4, 160, 1, 4)]     // short K (5 blocks): most lanes of the window idle
    [InlineData(7, 3, 224, 1, 4)]      // a row count that is not a multiple of anything
    public void PairGemv_RowsSplitAcrossTheTwoTensors_MatchHostReference(int m0, int m1, int k, int rows, int ksplit)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var kernel = MatMulQ8_0F32InPairKernel.TryCreate(device, spvDir, rows, ksplit);
        Skip.If(kernel is null, "the paired F32-activation GEMV needs the wave32 pin on this device.");

        var rng = new Random(0x2239D2 + m0 + k);
        float[] w0 = new float[m0 * k], w1 = new float[m1 * k], x = new float[k];
        for (int i = 0; i < w0.Length; i++) w0[i] = (float)((rng.NextDouble() * 2 - 1) * 0.1);
        for (int i = 0; i < w1.Length; i++) w1[i] = (float)((rng.NextDouble() * 2 - 1) * 0.3);   // different scale: swapped tensors are visible
        for (int i = 0; i < k; i++) x[i] = (float)((rng.NextDouble() * 2 - 1) * 1.0);
        byte[] q0 = QuantizeRows(w0, m0, k), q1 = QuantizeRows(w1, m1, k);

        using var b0 = device.Allocate(((long)q0.Length + 3) & ~3L);
        using var b1 = device.Allocate(((long)q1.Length + 3) & ~3L);
        using var bx = device.Allocate((long)k * sizeof(float));
        using var by0 = device.Allocate((long)m0 * sizeof(float));
        using var by1 = device.Allocate((long)m1 * sizeof(float));
        device.Upload(new ReadOnlySpan<byte>(q0), b0);
        device.Upload(new ReadOnlySpan<byte>(q1), b1);
        device.Upload(x, bx);
        kernel!.Launch(b0, b1, bx, by0, by1, m0, m1, k);
        float[] y0 = new float[m0], y1 = new float[m1];
        device.Download(by0, y0);
        device.Download(by1, y1);

        float[] e0 = Reference(q0, x, m0, k), e1 = Reference(q1, x, m1, k);
        float s0 = e0.Max(MathF.Abs), s1 = e1.Max(MathF.Abs);
        Assert.True(s0 > 0 && s1 > 0, "the oracle is all zero - the comparison is vacuous");
        for (int i = 0; i < m0; i++) Assert.True(MathF.Abs(e0[i] - y0[i]) <= Tol * s0 + 1e-6, $"down row {i}: expected {e0[i]:G7} got {y0[i]:G7}");
        for (int i = 0; i < m1; i++) Assert.True(MathF.Abs(e1[i] - y1[i]) <= Tol * s1 + 1e-6, $"inject row {i}: expected {e1[i]:G7} got {y1[i]:G7}");
    }

    /// <summary>Host Q8_0 GEMV over the packed bytes (fp16 scale + 32 int8 per block), double accumulation.</summary>
    private static float[] Reference(byte[] q, float[] x, int m, int k)
    {
        int blocks = k / 32, rowBytes = blocks * 34;
        var y = new float[m];
        for (int r = 0; r < m; r++)
        {
            double acc = 0;
            for (int b = 0; b < blocks; b++)
            {
                int o = r * rowBytes + b * 34;
                double d = (double)BitConverter.ToHalf(q, o);
                double s = 0;
                for (int i = 0; i < 32; i++) s += (sbyte)q[o + 2 + i] * (double)x[b * 32 + i];
                acc += d * s;
            }
            y[r] = (float)acc;
        }
        return y;
    }

    private static unsafe byte[] QuantizeRows(float[] src, int m, int k)
    {
        int rowBytes = k / 32 * 34;
        var dst = new byte[m * rowBytes];
        fixed (float* srcPtr = src)
        fixed (byte* dstPtr = dst)
            for (int row = 0; row < m; row++)
                MatMul.QuantizeF32ToQ8_0(srcPtr + (long)row * k, dstPtr + (long)row * rowBytes, k);
        return dst;
    }
}
