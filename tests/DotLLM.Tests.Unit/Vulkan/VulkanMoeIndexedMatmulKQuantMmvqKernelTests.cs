using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Parity of the generic indexed K-quant MMVQ decode GEMV (<see cref="MoeIndexedMatmulKQuantMmvqKernel"/>, Q4_K / Q5_K / Q6_K) -- what
/// Qwen3.6-35B-A3B runs for its routed experts at decode. Two assertions per quant: (1) agreement with a CPU GEMM over the same packed
/// bytes within the int8-activation tolerance; (2) the batched launch equals n single-row launches BIT-EXACTLY, which discriminates a
/// dropped expert stride or every row taking <c>indices[0]</c>.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanMoeIndexedMatmulKQuantMmvqKernelTests
{
    [SkippableTheory]
    [InlineData(MoeGroupedKQuant.Q4_K, 8, 16, 48, 512)]
    [InlineData(MoeGroupedKQuant.Q4_K, 8, 32, 2048, 512)]   // #1794: Clover's Q4_K routed DOWN shape (m = hidden 2048, k = interm 512)
    [InlineData(MoeGroupedKQuant.Q5_K, 8, 16, 96, 512)]
    [InlineData(MoeGroupedKQuant.Q5_K, 5, 7, 12, 768)]
    [InlineData(MoeGroupedKQuant.Q6_K, 8, 16, 96, 512)]
    [InlineData(MoeGroupedKQuant.Q6_K, 3, 4, 9, 1024)]
    public void MatchesCpuReferenceAndSingleRowLaunches(MoeGroupedKQuant quantType, int n, int numExperts, int m, int k)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasIntegerDotProduct, "integer-dot-product unavailable.");

        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir)
            ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");
        using var kernel = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, quantType)
            ?? throw new Xunit.Sdk.XunitException("indexed MMVQ spv missing or unsupported.");

        var rng = new Random(0x640 + n * 31 + numExperts * 17 + m * 11 + k * 7 + (int)quantType);
        var expertBytes = new byte[numExperts][];
        for (int e = 0; e < numExperts; e++)
        {
            float[] w = Q4KFixture.RandomFloats(rng, m * k, 0.1f);
            expertBytes[e] = quantType switch
            {
                MoeGroupedKQuant.Q4_K => Q4KFixture.QuantizeRows(w, m, k),
                MoeGroupedKQuant.Q5_K => Q5KFixture.QuantizeRows(w, m, k),
                _ => Q6KFixture.QuantizeRows(w, m, k),
            };
        }
        byte[] bank = expertBytes.SelectMany(b => b).ToArray();
        float[] x = Q4KFixture.RandomFloats(rng, n * k, 1f);
        int[] indices = new int[n];
        for (int i = 0; i < n; i++) indices[i] = (i * 3 + 1) % numExperts;

        float[] expected = new float[(long)n * m];
        for (int r = 0; r < n; r++)
        {
            float[] xr = x.AsSpan(r * k, k).ToArray();
            byte[] eb = expertBytes[indices[r]];
            float[] yr = quantType switch
            {
                MoeGroupedKQuant.Q4_K => Q4KFixture.CpuGemmQ4K(eb, xr, m, k, 1),
                MoeGroupedKQuant.Q5_K => Q5KFixture.CpuGemmQ5K(eb, xr, m, k, 1),
                _ => Q6KFixture.CpuGemmQ6K(eb, xr, m, k, 1),
            };
            yr.CopyTo(expected, (long)r * m);
        }

        float[] batched = Launch(device, quant, kernel, bank, x, indices, m, k, n, numExperts);
        float maxAbs = expected.Max(MathF.Abs);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - batched[i]) <= 0.03f * maxAbs,
                $"{quantType} cell {i}: expected {expected[i]:G6} got {batched[i]:G6} (maxAbs {maxAbs:G6}).");

        for (int r = 0; r < n; r++)
        {
            float[] single = Launch(device, quant, kernel, bank, x.AsSpan(r * k, k).ToArray(), new[] { indices[r] }, m, k, 1, numExperts);
            for (int c = 0; c < m; c++)
                Assert.True(batched[r * m + c].Equals(single[c]), $"{quantType} row {r} col {c}: batched != single-row launch.");
        }
    }

    /// <summary>
    /// The decode MoE path quantizes ONE activation row and has every topK slot read it (<c>xDiv = topK</c>): bit-exact against replicating that
    /// row topK times and launching with <c>xDiv = 1</c>.
    /// </summary>
    [SkippableTheory]
    [InlineData(MoeGroupedKQuant.Q4_K, 8, 16, 48, 512)]
    [InlineData(MoeGroupedKQuant.Q5_K, 8, 16, 96, 512)]
    [InlineData(MoeGroupedKQuant.Q6_K, 8, 16, 96, 1024)]
    public void BroadcastActivationRow_MatchesReplicatedRows(MoeGroupedKQuant quantType, int topK, int numExperts, int m, int k)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasIntegerDotProduct, "integer-dot-product unavailable.");
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");
        using var kernel = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, quantType) ?? throw new Xunit.Sdk.XunitException("spv missing.");

        var rng = new Random(0x647 + (int)quantType);
        byte[] bank = Enumerable.Range(0, numExperts).SelectMany(_ =>
        {
            float[] w = Q4KFixture.RandomFloats(rng, m * k, 0.1f);
            return quantType switch
            {
                MoeGroupedKQuant.Q4_K => Q4KFixture.QuantizeRows(w, m, k),
                MoeGroupedKQuant.Q5_K => Q5KFixture.QuantizeRows(w, m, k),
                _ => Q6KFixture.QuantizeRows(w, m, k),
            };
        }).ToArray();
        float[] row = Q4KFixture.RandomFloats(rng, k, 1f);
        float[] replicated = Enumerable.Range(0, topK).SelectMany(_ => row).ToArray();
        int[] indices = Enumerable.Range(0, topK).Select(i => (i * 5 + 2) % numExperts).ToArray();

        float[] viaBroadcast = Launch(device, quant, kernel, bank, row, indices, m, k, topK, numExperts, xDiv: topK);
        float[] viaReplicated = Launch(device, quant, kernel, bank, replicated, indices, m, k, topK, numExperts, xDiv: 1);
        for (int i = 0; i < viaBroadcast.Length; i++)
            Assert.True(viaBroadcast[i].Equals(viaReplicated[i]), $"{quantType} cell {i}: broadcast {viaBroadcast[i]:G9} != replicated {viaReplicated[i]:G9}.");
    }

    /// <summary>
    /// #1049: the multi-row Q5_K kernel (NR output rows per workgroup, shared activation loads) against the one-row kernel and the CPU
    /// reference, with the xDiv broadcast and with per-row inputs, at the Bolt down shape (M = latent 1024, K = expert width 2560) and a small one.
    /// </summary>
    [SkippableTheory]
    [InlineData(2, 9, 12, 1024, 2560, 9)]   // Bolt decode down: 9 routed rows of one token, xDiv = topK would not apply (per-row input)
    [InlineData(2, 9, 12, 1024, 2560, 1)]
    [InlineData(4, 6, 5, 96, 512, 3)]       // NR 4, broadcast rows
    [InlineData(2, 7, 5, 12, 768, 1)]
    public void Q5_KMultiRow_MatchesOneRowKernelAndCpu(int nr, int n, int numExperts, int m, int k, int xDiv)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasIntegerDotProduct, "integer-dot-product unavailable.");
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");
        using var one = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q5_K) ?? throw new Xunit.Sdk.XunitException("spv missing.");
        using var mr = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q5_K, rowsPerGroup: nr)
            ?? throw new Xunit.Sdk.XunitException("moe_indexed_matmul_q5_k_mmvq_mr.spv missing.");
        Assert.Equal(nr, mr.RowsPerGroup);

        var rng = new Random(0x1049 + nr * 7 + m);
        var experts = Enumerable.Range(0, numExperts).Select(_ => Q5KFixture.QuantizeRows(Q4KFixture.RandomFloats(rng, m * k, 0.1f), m, k)).ToArray();
        byte[] bank = experts.SelectMany(b => b).ToArray();
        int xRows = (n + xDiv - 1) / xDiv;
        float[] x = Q4KFixture.RandomFloats(rng, xRows * k, 1f);
        int[] indices = Enumerable.Range(0, n).Select(i => (i * 3 + 1) % numExperts).ToArray();

        float[] viaOne = Launch(device, quant, one, bank, x, indices, m, k, n, numExperts, xDiv);
        float[] viaMr = Launch(device, quant, mr, bank, x, indices, m, k, n, numExperts, xDiv);
        float scale = viaOne.Max(MathF.Abs);
        for (int i = 0; i < viaOne.Length; i++)
            Assert.True(MathF.Abs(viaOne[i] - viaMr[i]) <= 1e-5f * scale + 1e-6f,
                $"cell {i}: one-row {viaOne[i]:G9} vs multi-row {viaMr[i]:G9} (same accumulation order; only FMA contraction may differ)");

        // And against the CPU dequant reference (the int8 activations bound the error, as for the one-row kernel).
        for (int r = 0; r < n; r++)
        {
            float[] cpu = Q5KFixture.CpuGemmQ5K(experts[indices[r]], x.AsSpan((r / xDiv) * k, k).ToArray(), m, k, 1);
            for (int c = 0; c < m; c++)
                Assert.True(MathF.Abs(cpu[c] - viaMr[r * m + c]) <= 0.02f * scale + 1e-3f, $"row {r} col {c}: cpu {cpu[c]:G6} vs multi-row {viaMr[r * m + c]:G6}");
        }
    }

    /// <summary>
    /// #2239 V2: the multi-row Q6_K kernel (NR output rows per workgroup) against the one-row kernel and the CPU dequant reference, at the real
    /// Qwen4-35B-A3B shapes (gate/up M = 512, K = hidden 2048; down M = 2048, K = 512), with the xDiv broadcast and per-row inputs.
    /// </summary>
    [SkippableTheory]
    [InlineData(2, 8, 16, 512, 2048, 8)]    // layer 32-39 gate/up at decode (xDiv = topK)
    [InlineData(2, 8, 16, 2048, 512, 1)]    // layer 39 Q6_K down at decode
    [InlineData(2, 40, 16, 2048, 512, 1)]   // 5 verify rows x topK 8 down
    [InlineData(4, 24, 16, 512, 2048, 8)]   // NR 4, 3 verify rows
    public void Q6_KMultiRow_MatchesOneRowKernelAndCpu(int nr, int n, int numExperts, int m, int k, int xDiv)
        => MultiRowParity(MoeGroupedKQuant.Q6_K, nr, n, numExperts, m, k, xDiv);

    /// <summary>#2239 V2: Q5_K multi-row at the real shapes (the existing Q5_K case only covered the Bolt shapes).</summary>
    [SkippableTheory]
    [InlineData(2, 8, 16, 512, 2048, 8)]
    [InlineData(2, 40, 16, 2048, 512, 1)]
    [InlineData(4, 24, 16, 512, 2048, 8)]
    public void Q5_KMultiRow_RealShapes(int nr, int n, int numExperts, int m, int k, int xDiv)
        => MultiRowParity(MoeGroupedKQuant.Q5_K, nr, n, numExperts, m, k, xDiv);

    /// <summary>
    /// #2239 D3: the vectorised-read multi-row Q5_K shader (<c>moe_indexed_matmul_q5_k_mmvq_mr_v.comp</c>) is BIT-identical to the scalar-read one (same integer
    /// dots, same float expressions), at the real decode shapes (class C gate/up with the xDiv broadcast; the down with per-row inputs), NR 2 and 4, and over
    /// several super-blocks with nonzero high bits and all eight scale/min pairs (random weights exercise every j).
    /// </summary>
    [SkippableTheory]
    [InlineData(2, 8, 16, 512, 2048, 8)]    // class C gate/up at decode (xDiv = topK)
    [InlineData(2, 8, 16, 2048, 512, 1)]    // down at decode
    [InlineData(4, 24, 16, 512, 2048, 8)]
    [InlineData(2, 7, 5, 12, 768, 1)]
    public void Q5_KMultiRow_VectorisedReads_AreBitIdenticalToScalarReads(int nr, int n, int numExperts, int m, int k, int xDiv)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasIntegerDotProduct, "integer-dot-product unavailable.");
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");
        using var scalar = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q5_K, rowsPerGroup: nr)
            ?? throw new Xunit.Sdk.XunitException("moe_indexed_matmul_q5_k_mmvq_mr.spv missing.");
        using var vec = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, MoeGroupedKQuant.Q5_K, rowsPerGroup: nr, vectorized: true)
            ?? throw new Xunit.Sdk.XunitException("moe_indexed_matmul_q5_k_mmvq_mr_v.spv missing.");
        Assert.Equal(nr, vec.RowsPerGroup);

        var rng = new Random(0x2239D3 + nr * 7 + m);
        var experts = Enumerable.Range(0, numExperts).Select(_ => Q5KFixture.QuantizeRows(Q4KFixture.RandomFloats(rng, m * k, 0.1f), m, k)).ToArray();
        byte[] bank = experts.SelectMany(b => b).ToArray();
        int xRows = (n + xDiv - 1) / xDiv;
        float[] x = Q4KFixture.RandomFloats(rng, xRows * k, 1f);
        int[] indices = Enumerable.Range(0, n).Select(i => (i * 3 + 1) % numExperts).ToArray();

        float[] viaScalar = Launch(device, quant, scalar, bank, x, indices, m, k, n, numExperts, xDiv);
        float[] viaVec = Launch(device, quant, vec, bank, x, indices, m, k, n, numExperts, xDiv);
        Assert.True(viaScalar.Max(MathF.Abs) > 0);
        for (int i = 0; i < viaScalar.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(viaScalar[i]) == BitConverter.SingleToInt32Bits(viaVec[i]),
                $"cell {i}: scalar {viaScalar[i]:G9} vs vectorised {viaVec[i]:G9}");
    }

    private static void MultiRowParity(MoeGroupedKQuant quantType, int nr, int n, int numExperts, int m, int k, int xDiv)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasIntegerDotProduct, "integer-dot-product unavailable.");
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");
        using var one = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, quantType) ?? throw new Xunit.Sdk.XunitException("spv missing.");
        using var mr = MoeIndexedMatmulKQuantMmvqKernel.TryCreate(device, spvDir, quantType, rowsPerGroup: nr)
            ?? throw new Xunit.Sdk.XunitException("multi-row spv missing.");
        Assert.Equal(nr, mr.RowsPerGroup);

        var rng = new Random(0x2239 + nr * 7 + m + (int)quantType);
        var experts = Enumerable.Range(0, numExperts).Select(_ =>
        {
            float[] w = Q4KFixture.RandomFloats(rng, m * k, 0.1f);
            return quantType == MoeGroupedKQuant.Q6_K ? Q6KFixture.QuantizeRows(w, m, k) : Q5KFixture.QuantizeRows(w, m, k);
        }).ToArray();
        byte[] bank = experts.SelectMany(b => b).ToArray();
        int xRows = (n + xDiv - 1) / xDiv;
        float[] x = Q4KFixture.RandomFloats(rng, xRows * k, 1f);
        int[] indices = Enumerable.Range(0, n).Select(i => (i * 3 + 1) % numExperts).ToArray();

        float[] viaOne = Launch(device, quant, one, bank, x, indices, m, k, n, numExperts, xDiv);
        float[] viaMr = Launch(device, quant, mr, bank, x, indices, m, k, n, numExperts, xDiv);
        float scale = viaOne.Max(MathF.Abs);
        for (int i = 0; i < viaOne.Length; i++)
            Assert.True(MathF.Abs(viaOne[i] - viaMr[i]) <= 1e-5f * scale + 1e-6f,
                $"cell {i}: one-row {viaOne[i]:G9} vs multi-row {viaMr[i]:G9} (same accumulation order; only FMA contraction may differ)");

        for (int r = 0; r < n; r++)
        {
            float[] xr = x.AsSpan((r / xDiv) * k, k).ToArray();
            float[] cpu = quantType == MoeGroupedKQuant.Q6_K
                ? Q6KFixture.CpuGemmQ6K(experts[indices[r]], xr, m, k, 1)
                : Q5KFixture.CpuGemmQ5K(experts[indices[r]], xr, m, k, 1);
            for (int c = 0; c < m; c++)
                Assert.True(MathF.Abs(cpu[c] - viaMr[r * m + c]) <= 0.02f * scale + 1e-3f, $"row {r} col {c}: cpu {cpu[c]:G6} vs multi-row {viaMr[r * m + c]:G6}");
        }
    }

    private static float[] Launch(VulkanDevice device, QuantizeQ8_1RowsKernel quant, MoeIndexedMatmulKQuantMmvqKernel kernel,
        byte[] bank, float[] x, int[] indices, int m, int k, int n, int numExperts, int xDiv = 1)
    {
        int xRows = (n + xDiv - 1) / xDiv;
        using var bankBuf = device.Allocate(((long)bank.Length + 3) & ~3L);
        using var xBuf = device.Allocate((long)x.Length * sizeof(float));
        using var xqBuf = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(xRows, k));
        using var xdsBuf = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(xRows, k));
        using var idxBuf = device.Allocate((long)indices.Length * sizeof(int));
        using var yBuf = device.Allocate((long)n * m * sizeof(float));
        device.Upload(new ReadOnlySpan<byte>(bank), bankBuf);
        device.Upload(x, xBuf);
        device.Upload(MemoryMarshal.AsBytes<int>(indices), idxBuf);
        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            quant.Record(ctx.CommandBuffer, xBuf, xqBuf, xdsBuf, xRows, k);
            KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
            kernel.Record(ctx.CommandBuffer, bankBuf, xqBuf, xdsBuf, idxBuf, yBuf, m, k, n, numExperts, xDiv);
            ctx.SubmitAndWait();
        }
        float[] y = new float[(long)n * m];
        device.Download(yBuf, y);
        return y;
    }
}
