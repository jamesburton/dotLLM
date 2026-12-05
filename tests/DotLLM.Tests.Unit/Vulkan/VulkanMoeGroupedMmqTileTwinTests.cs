using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 prefill-B: the 16-row grouped MMQ twins (Q4_K / Q5_K) and the Q4_K gate+up dispatch must be BIT-IDENTICAL to the shipped 32-row
/// single-projection kernel (each output cell runs the same operations in the same order; only the tiling of token rows or the number of
/// projections per workgroup changes), and the reference itself is held to the CPU GEMM. Expert row counts straddle every tile edge
/// (0, 1, 15, 16, 17, 31, 32, 33) so a dropped or duplicated row in a partial tile is visible.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanMoeGroupedMmqTileTwinTests
{
    private const string Counts = "3,0,17,40,1,16,15,31,32,33,0,64";

    [SkippableTheory]
    [InlineData(MoeGroupedKQuant.Q4_K, 128, 512)]
    [InlineData(MoeGroupedKQuant.Q5_K, 96, 256)]
    [InlineData(MoeGroupedKQuant.Q4_K, 64, 2048)]   // the class-B gate/up K
    public void SixteenRowAndGateUpTwins_BitIdenticalToN32(MoeGroupedKQuant quant, int m, int k)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, quant), "MMQ SPIR-V unavailable.");
        using var quantRows = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");
        using var kernel = MoeGroupedMatmulKQuantMmqKernel.Create(device, spvDir, quant);
        Assert.True(kernel.EnsureSixteenRow(spvDir), "16-row twin SPIR-V missing.");
        bool gateUp = quant == MoeGroupedKQuant.Q4_K;
        if (gateUp) Assert.True(kernel.EnsureGateUp(spvDir, 32) && kernel.EnsureGateUp(spvDir, 16), "gate+up SPIR-V missing.");
        using var build = MoeBuildTileListKernel.Create(device, spvDir);

        int[] expertRows = Array.ConvertAll(Counts.Split(','), int.Parse);
        int numExperts = expertRows.Length;
        uint[] offsets = new uint[numExperts + 1];
        int rows = 0;
        for (int e = 0; e < numExperts; e++) { offsets[e] = (uint)rows; rows += expertRows[e]; }
        offsets[numExperts] = (uint)rows;

        var rng = new Random(0x2239 + m + k);
        byte[] Bank(out byte[][] per)
        {
            per = new byte[numExperts][];
            for (int e = 0; e < numExperts; e++)
            {
                float[] w = Q4KFixture.RandomFloats(rng, m * k, 0.5f);
                per[e] = quant == MoeGroupedKQuant.Q4_K ? Q4KFixture.QuantizeRows(w, m, k) : Q5KFixture.QuantizeRows(w, m, k);
            }
            return per.SelectMany(b => b).ToArray();
        }
        byte[] bankA = Bank(out var perA), bankB = Bank(out _);
        float[] x = Q4KFixture.RandomFloats(rng, rows * k, 1f);

        using var bufA = device.Allocate(bankA.Length);
        using var bufB = device.Allocate(bankB.Length);
        using var bufX = device.Allocate((long)rows * k * 4);
        using var bufXq = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(rows, k));
        using var bufXds = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(rows, k));
        long offUints = MoeBuildTileListKernel.OffsetsBufferUints(numExperts, rows);
        using var off32 = device.Allocate(offUints * 4);
        using var off16 = device.Allocate(offUints * 4);
        using var args32 = device.Allocate(64);
        using var args16 = device.Allocate(64);
        using var offSp = device.Allocate(offUints * 4);
        using var argsSp = device.Allocate(MoeBuildTileListSplitKernel.ArgsBytes);
        using var split = MoeBuildTileListSplitKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("moe_build_tile_list_split.spv missing.");
        int baseB = MoeBuildTileListSplitKernel.ListBBase(numExperts);
        const int argB = 2 * MoeBuildTileListKernel.ArgsStrideBytes;
        var outs = Enumerable.Range(0, 10).Select(_ => device.Allocate((long)rows * m * 4)).ToArray();
        try
        {
            device.Upload(bankA, bufA);
            device.Upload(bankB, bufB);
            device.Upload(x, bufX);
            device.Upload(MemoryMarshal.AsBytes<uint>(offsets), off32);
            device.Upload(MemoryMarshal.AsBytes<uint>(offsets), off16);
            device.Upload(MemoryMarshal.AsBytes<uint>(offsets), offSp);
            using (var ctx = device.CreateSubmitContext())
            {
                ctx.Begin();
                var c = ctx.CommandBuffer;
                quantRows.Record(c, bufX, bufXq, bufXds, rows, k);
                build.Record(c, off32, args32, numExperts, kernel.MTiles(m), kernel.MTiles(m), tileRows: 32);
                build.Record(c, off16, args16, numExperts, kernel.MTiles(m), kernel.MTiles(m), tileRows: 16);
                split.Record(c, offSp, argsSp, numExperts, kernel.MTiles(m), kernel.MTiles(m));
                KernelSupport.ComputeToIndirectAndComputeBarrier(c);
                kernel.RecordIndirect(c, bufA, bufXq, bufXds, off32, outs[0], args32, 0, m, k, rows, numExperts, 32);   // reference A
                kernel.RecordIndirect(c, bufB, bufXq, bufXds, off32, outs[1], args32, 0, m, k, rows, numExperts, 32);   // reference B
                kernel.RecordIndirect(c, bufA, bufXq, bufXds, off16, outs[2], args16, 0, m, k, rows, numExperts, 16);   // 16-row twin
                // split lists: <= 16-row experts on the 16-row kernel, the rest on the 32-row kernel (disjoint rows, no barrier between)
                kernel.RecordIndirect(c, bufA, bufXq, bufXds, offSp, outs[7], argsSp, 0, m, k, rows, numExperts, 16);
                kernel.RecordIndirect(c, bufA, bufXq, bufXds, offSp, outs[7], argsSp, argB, m, k, rows, numExperts, 32, tileListBase: baseB);
                if (gateUp)
                {
                    kernel.RecordGateUpIndirect(c, bufA, bufB, bufXq, bufXds, offSp, outs[8], outs[9], argsSp, 0, m, k, rows, numExperts, 16);
                    kernel.RecordGateUpIndirect(c, bufA, bufB, bufXq, bufXds, offSp, outs[8], outs[9], argsSp, argB, m, k, rows, numExperts, 32, tileListBase: baseB);
                    kernel.RecordGateUpIndirect(c, bufA, bufB, bufXq, bufXds, off32, outs[3], outs[4], args32, 0, m, k, rows, numExperts, 32);
                    KernelSupport.ComputeToComputeBarrier(c);
                    kernel.RecordGateUpIndirect(c, bufA, bufB, bufXq, bufXds, off16, outs[5], outs[6], args16, 0, m, k, rows, numExperts, 16);
                }
                ctx.SubmitAndWait();
            }
            float[] Get(int i) { var a = new float[(long)rows * m]; device.Download(outs[i], a); return a; }
            float[] refA = Get(0), refB = Get(1);

            // the reference against the CPU GEMM (unquantized activations): the twins below inherit it through bit identity
            float[] expected = new float[(long)rows * m];
            for (int e = 0; e < numExperts; e++)
            {
                int n = expertRows[e];
                if (n == 0) continue;
                float[] xe = x.AsSpan((int)offsets[e] * k, n * k).ToArray();
                float[] ye = quant == MoeGroupedKQuant.Q4_K ? Q4KFixture.CpuGemmQ4K(perA[e], xe, m, k, n) : Q5KFixture.CpuGemmQ5K(perA[e], xe, m, k, n);
                ye.CopyTo(expected, (long)offsets[e] * m);
            }
            double num = 0, den = 0;
            for (int i = 0; i < refA.Length; i++) { double d = refA[i] - expected[i]; num += d * d; den += (double)expected[i] * expected[i]; }
            Assert.True(Math.Sqrt(num / den) < 0.02, $"n32 reference relL2 {Math.Sqrt(num / den):E3}");

            AssertBits(refA, Get(2), "16-row twin vs n32", m);
            AssertBits(refA, Get(7), "split lists (n16 + n32) vs n32", m);
            if (gateUp)
            {
                AssertBits(refA, Get(3), "gate+up n32 (gate) vs n32", m);
                AssertBits(refB, Get(4), "gate+up n32 (up) vs n32", m);
                AssertBits(refA, Get(5), "gate+up n16 (gate) vs n32", m);
                AssertBits(refB, Get(6), "gate+up n16 (up) vs n32", m);
                AssertBits(refA, Get(8), "gate+up split (gate) vs n32", m);
                AssertBits(refB, Get(9), "gate+up split (up) vs n32", m);
            }
        }
        finally { foreach (var b in outs) b.Dispose(); }
    }

    private static void AssertBits(float[] want, float[] got, string what, int m)
    {
        for (int i = 0; i < want.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(want[i]) == BitConverter.SingleToInt32Bits(got[i]),
                $"{what}: row {i / m} col {i % m}: want {want[i]:G9} got {got[i]:G9}");
    }
}
