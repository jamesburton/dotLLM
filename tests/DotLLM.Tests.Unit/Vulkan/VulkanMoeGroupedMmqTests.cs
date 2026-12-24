using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Issue #1351: parity of the grouped dp4a MMQ MoE kernels (#986) against a CPU GEMM over the same packed bytes with UNQUANTIZED activations.
/// The kernel reads Q8_1 activations, so the expected gap is the 8-bit activation rounding (~0.5% relL2); a kernel or layout defect shows as
/// several percent. Ragged expert counts exercise the row bound and the per-expert weight slab for both row-tile variants.
/// </summary>
public sealed class VulkanMoeGroupedMmqTests
{
    [SkippableTheory]
    [InlineData(MoeGroupedKQuant.Q4_K, 32, 128, 256, "3,0,17,40", false)]
    [InlineData(MoeGroupedKQuant.Q4_K, 32, 128, 256, "3,0,17,40", true)]
    [InlineData(MoeGroupedKQuant.Q4_K, 32, 256, 512, "5,7,1,0,20", false)]
    [InlineData(MoeGroupedKQuant.Q4_K, 32, 256, 512, "5,7,1,0,20", true)]
    [InlineData(MoeGroupedKQuant.Q4_K, 64, 96, 256, "70,33,2", false)]
    [InlineData(MoeGroupedKQuant.Q4_K, 64, 96, 256, "70,33,2", true)]
    [InlineData(MoeGroupedKQuant.Q5_K, 32, 128, 256, "3,0,17,40", false)]
    [InlineData(MoeGroupedKQuant.Q5_K, 32, 128, 256, "3,0,17,40", true)]
    [InlineData(MoeGroupedKQuant.Q5_K, 64, 256, 768, "16,15,17,1", false)]
    [InlineData(MoeGroupedKQuant.Q5_K, 64, 256, 768, "16,15,17,1", true)]
    public void MatchesCpuReference(MoeGroupedKQuant quant, int tileN, int m, int k, string counts, bool indirect)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, quant), "MMQ SPIR-V unavailable.");
        using var quantRows = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir);
        Skip.If(quantRows is null, "quantize_q8_1_rows.spv unavailable.");
        using var kernel = MoeGroupedMatmulKQuantMmqKernel.Create(device, spvDir, quant);
        Skip.IfNot(kernel.IsAdaptive || kernel.SelectRowTile(1) == tileN, $"{tileN}-row variant not built.");

        int[] expertRows = Array.ConvertAll(counts.Split(','), int.Parse);
        int numExperts = expertRows.Length;
        uint[] offsets = new uint[numExperts + 1];
        int rows = 0;
        for (int e = 0; e < numExperts; e++) { offsets[e] = (uint)rows; rows += expertRows[e]; }
        offsets[numExperts] = (uint)rows;

        var rng = new Random(0x1351 + m * 31 + k + rows);
        var expertBytes = new byte[numExperts][];
        for (int e = 0; e < numExperts; e++)
        {
            float[] w = Q4KFixture.RandomFloats(rng, m * k, 0.5f);
            expertBytes[e] = quant == MoeGroupedKQuant.Q4_K ? Q4KFixture.QuantizeRows(w, m, k) : Q5KFixture.QuantizeRows(w, m, k);
        }
        byte[] bank = expertBytes.SelectMany(b => b).ToArray();
        float[] x = Q4KFixture.RandomFloats(rng, rows * k, 1f);

        float[] expected = new float[(long)rows * m];
        for (int e = 0; e < numExperts; e++)
        {
            int n = expertRows[e];
            if (n == 0) continue;
            float[] xe = x.AsSpan((int)offsets[e] * k, n * k).ToArray();
            float[] ye = quant == MoeGroupedKQuant.Q4_K ? Q4KFixture.CpuGemmQ4K(expertBytes[e], xe, m, k, n) : Q5KFixture.CpuGemmQ5K(expertBytes[e], xe, m, k, n);
            ye.CopyTo(expected, (long)offsets[e] * m);
        }

        using var bufW = device.Allocate(bank.Length);
        using var bufX = device.Allocate((long)rows * k * sizeof(float));
        using var bufXq = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(rows, k));
        using var bufXds = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(rows, k));
        using var bufOff = device.Allocate(Math.Max(offsets.Length, MoeBuildTileListKernel.OffsetsBufferUints(numExperts, rows)) * sizeof(uint));
        using var bufArgs = device.Allocate(64);
        using var bufY = device.Allocate((long)rows * m * sizeof(float));
        device.Upload(bank, bufW);
        device.Upload(x, bufX);
        device.Upload(System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(offsets), bufOff);
        // Pre-fill Y with a sentinel so a dispatch that never ran (or never wrote a cell) cannot pass as stale/NaN-by-luck memory (#2488).
        device.Upload(Enumerable.Repeat(12345f, rows * m).ToArray(), bufY);
        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            quantRows!.Record(ctx.CommandBuffer, bufX, bufXq, bufXds, rows, k);
            KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
            if (indirect)
            {
                using var build = MoeBuildTileListKernel.Create(device, spvDir);
                build.Record(ctx.CommandBuffer, bufOff, bufArgs, numExperts, kernel.MTiles(m), kernel.MTiles(m), tileRows: tileN);
                KernelSupport.ComputeToIndirectAndComputeBarrier(ctx.CommandBuffer);
                kernel.RecordIndirect(ctx.CommandBuffer, bufW, bufXq, bufXds, bufOff, bufY, bufArgs, 0, m, k, rows, numExperts, tileN);
                ctx.SubmitAndWait();
            }
            else
            {
                kernel.Record(ctx.CommandBuffer, bufW, bufXq, bufXds, bufOff, bufY, m, k, rows, numExperts, tileN, maxRowsPerExpert: expertRows.Max());
                ctx.SubmitAndWait();
            }
        }

        float[] actual = new float[(long)rows * m];
        device.Download(bufY, actual);
        double num = 0, den = 0;
        for (int i = 0; i < actual.Length; i++) { double d = actual[i] - expected[i]; num += d * d; den += (double)expected[i] * expected[i]; }
        double rel = Math.Sqrt(num / Math.Max(den, 1e-30));
        Assert.True(rel < 0.02, $"{quant} tile {tileN} counts={counts} indirect={indirect}: relL2 {rel:E3} vs unquantized-activation CPU GEMM");
    }

    /// <summary>
    /// #2239 V1: the grouped IQ4_XS dp4a MMQ kernel (qwen4exp layers 0-7 gate/up) over RANDOM IQ4_XS blocks (every byte feeds the result: a swapped nibble half,
    /// a wrong sub-block scale bit or a misplaced qs offset is O(1) wrong) against the production CPU dequant dotted in double with UNQUANTIZED activations.
    /// The only expected gap is the Q8_1 activation rounding. Expert row counts straddle the 32-row tile edge (0, 1, 15, 16, 17, 31, 32, 33, 40), m is not a
    /// multiple of the 64-row weight tile, and K covers one and several super-blocks (the kernel folds its partial sums every 4 super-blocks).
    /// </summary>
    [SkippableTheory]
    [InlineData(100, 256, "3,0,17,40,1,16,15,31,32,33", false)]
    [InlineData(100, 256, "3,0,17,40,1,16,15,31,32,33", true)]
    [InlineData(130, 2048, "5,7,1,0,20,32,33,64", false)]
    [InlineData(130, 2048, "5,7,1,0,20,32,33,64", true)]
    [InlineData(64, 1280, "16,15,17,1", true)]            // 5 super-blocks: crosses the flush interval
    public void Iq4Xs_MatchesCpuDequantOracle(int m, int k, string counts, bool indirect)
    {
        const int tileN = 32;
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, MoeGroupedKQuant.Iq4Xs), "IQ4_XS MMQ SPIR-V unavailable.");
        using var quantRows = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir);
        Skip.If(quantRows is null, "quantize_q8_1_rows.spv unavailable.");
        using var kernel = MoeGroupedMatmulKQuantMmqKernel.Create(device, spvDir, MoeGroupedKQuant.Iq4Xs);
        Assert.Equal(tileN, kernel.SelectRowTile(1));

        int[] expertRows = Array.ConvertAll(counts.Split(','), int.Parse);
        int numExperts = expertRows.Length;
        uint[] offsets = new uint[numExperts + 1];
        int rows = 0;
        for (int e = 0; e < numExperts; e++) { offsets[e] = (uint)rows; rows += expertRows[e]; }
        offsets[numExperts] = (uint)rows;

        const int blockBytes = 136;
        int rowBytes = k / 256 * blockBytes;
        var rng = new Random(0x2239 + m * 31 + k + rows);
        byte[] bank = new byte[(long)numExperts * m * rowBytes];
        rng.NextBytes(bank);
        for (long off = 0; off + blockBytes <= bank.Length; off += blockBytes)
            IqBlockScale.Set(bank, off, blockBytes, (Half)(0.002f + (float)rng.NextDouble() * 0.02f));
        float[] x = new float[(long)rows * k];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);

        float[] expected = new float[(long)rows * m];
        var w = new float[k];
        unsafe
        {
            fixed (byte* bankPtr = bank)
                for (int e = 0; e < numExperts; e++)
                    for (int mm = 0; mm < m && expertRows[e] > 0; mm++)
                    {
                        Dequantize.ToFloat32((nint)(bankPtr + ((long)e * m + mm) * rowBytes), k, QuantizationType.IQ4_XS, w);
                        for (int r = (int)offsets[e]; r < offsets[e + 1]; r++)
                        {
                            double acc = 0;
                            for (int i = 0; i < k; i++) acc += (double)w[i] * x[(long)r * k + i];
                            expected[(long)r * m + mm] = (float)acc;
                        }
                    }
        }

        using var bufW = device.Allocate(bank.Length);
        using var bufX = device.Allocate((long)rows * k * sizeof(float));
        using var bufXq = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(rows, k));
        using var bufXds = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(rows, k));
        using var bufOff = device.Allocate(Math.Max(offsets.Length, MoeBuildTileListKernel.OffsetsBufferUints(numExperts, rows)) * sizeof(uint));
        using var bufArgs = device.Allocate(64);
        using var bufY = device.Allocate((long)rows * m * sizeof(float));
        device.Upload(bank, bufW);
        device.Upload(x, bufX);
        device.Upload(System.Runtime.InteropServices.MemoryMarshal.AsBytes<uint>(offsets), bufOff);
        // Pre-fill Y with a sentinel so a dispatch that never ran (or never wrote a cell) cannot pass as stale/NaN-by-luck memory (#2488).
        device.Upload(Enumerable.Repeat(12345f, rows * m).ToArray(), bufY);
        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            quantRows!.Record(ctx.CommandBuffer, bufX, bufXq, bufXds, rows, k);
            KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
            if (indirect)
            {
                using var build = MoeBuildTileListKernel.Create(device, spvDir);
                build.Record(ctx.CommandBuffer, bufOff, bufArgs, numExperts, kernel.MTiles(m), kernel.MTiles(m), tileRows: tileN);
                KernelSupport.ComputeToIndirectAndComputeBarrier(ctx.CommandBuffer);
                kernel.RecordIndirect(ctx.CommandBuffer, bufW, bufXq, bufXds, bufOff, bufY, bufArgs, 0, m, k, rows, numExperts, tileN);
                // #2488: submit INSIDE the scope that owns `build`. Disposing it first destroys a pipeline / descriptor pool the recorded
                // command buffer still references (use-after-destroy): Intel silently skips the dispatches, leaving Y unwritten (NaN).
                ctx.SubmitAndWait();
            }
            else
            {
                kernel.Record(ctx.CommandBuffer, bufW, bufXq, bufXds, bufOff, bufY, m, k, rows, numExperts, tileN, maxRowsPerExpert: expertRows.Max());
                ctx.SubmitAndWait();
            }
        }

        float[] actual = new float[(long)rows * m];
        device.Download(bufY, actual);
        double num = 0, den = 0;
        for (int i = 0; i < actual.Length; i++) { double d = actual[i] - expected[i]; num += d * d; den += (double)expected[i] * expected[i]; }
        Assert.True(den > 1e-6, "reference output is degenerate: the comparison would be vacuous.");
        double rel = Math.Sqrt(num / den);
        Assert.True(rel < 0.02, $"IQ4_XS MMQ m={m} k={k} counts={counts} indirect={indirect}: relL2 {rel:E3} vs unquantized-activation CPU dequant GEMM");
    }
}
