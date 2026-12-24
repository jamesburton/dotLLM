using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 prefill-B: the 16-row grouped MMQ twins (Q4_K / Q5_K) and the two-list (16 / 32-row) split must agree with the shipped 32-row
/// single-projection kernel (each output cell sums the same terms in the same order; only the tiling of token rows changes), and the reference itself is held to the CPU GEMM. Expert row counts straddle every tile edge
/// (0, 1, 15, 16, 17, 31, 32, 33) so a dropped or duplicated row in a partial tile is visible.
/// <para>
/// "Agree" means BIT-IDENTICAL only for the l128 form. The shipped (non-l128) twins are separate shaders (TN=1 vs TN=2 register tiles) whose
/// <c>dsc * (dx * dot) - dmn * sx</c> the driver compiler contracts into FMA / mul+add differently per variant, so they differ by rounding
/// on ANY vendor (#2488): measured on AMD gfx1151 at 594160864 (before #2483/#2484/#2486, i.e. it was never bit-exact there) 50-75% of cells differ,
/// worst |diff| 7.6e-6 on max|ref| 31; on the Intel Arc with <c>DOTLLM_VULKAN_GROUPED_MMQ_L128=0</c> 28-55%, worst 5.7e-6. Substituting
/// <c>precise</c> on the accumulator made the Q4_K twins bit-identical on the Arc, which pins the cause. For every non-l128 form the assertion is
/// <c>|diff| &lt;= 2 * 2^-23 * sqrt(K/32) * max|ref|</c> (K/32 accumulation steps, each off by at most ~1 ulp, random-walk; measured worst is 0.13-0.6x of it),
/// while a dropped or duplicated row is O(1) wrong. The l128 form (the Intel default since #2486) is asserted bit-exact.
/// </para>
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
    public void SixteenRowTwinAndSplitLists_BitIdenticalToN32(MoeGroupedKQuant quant, int m, int k)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(MoeGroupedMatmulKQuantMmqKernel.IsSupportedOn(device, spvDir, quant), "MMQ SPIR-V unavailable.");
        using var quantRows = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1_rows.spv missing.");
        using var kernel = MoeGroupedMatmulKQuantMmqKernel.Create(device, spvDir, quant);
        Assert.True(kernel.EnsureSixteenRow(spvDir), "16-row twin SPIR-V missing.");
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
        var outs = Enumerable.Range(0, 8).Select(_ => device.Allocate((long)rows * m * 4)).ToArray();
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

            bool contractionMayDiffer = !(GroupedMmqL128Policy.SelectsL128(device, spvDir, quant, 16) && GroupedMmqL128Policy.SelectsL128(device, spvDir, quant, 32));
            double ulpBound = contractionMayDiffer ? 2.0 * Math.Pow(2, -23) * Math.Sqrt(k / 32.0) * refA.Max(Math.Abs) : 0.0;
            AssertTwin(refA, Get(2), "16-row twin vs n32", m, ulpBound);
            AssertTwin(refA, Get(7), "split lists (n16 + n32) vs n32", m, ulpBound);
        }
        finally { foreach (var b in outs) b.Dispose(); }
    }

    /// <summary>Bit identity when <paramref name="absBound"/> is 0, else an absolute rounding-level bound (see the class remarks).</summary>
    internal static void AssertTwin(float[] want, float[] got, string what, int m, double absBound)
    {
        for (int i = 0; i < want.Length; i++)
        {
            bool ok = absBound == 0.0
                ? BitConverter.SingleToInt32Bits(want[i]) == BitConverter.SingleToInt32Bits(got[i])
                : Math.Abs((double)want[i] - got[i]) <= absBound;
            Assert.True(ok, $"{what}: row {i / m} col {i % m}: want {want[i]:G9} got {got[i]:G9} (bound {absBound:E2}; 0 = bit-exact)");
        }
    }
}

/// <summary>Device-free guard that the Intel tolerance of <see cref="VulkanMoeGroupedMmqTileTwinTests"/> still rejects real errors (#2488).</summary>
public sealed class TileTwinToleranceTests
{
    private static float[] Ref() => Enumerable.Range(0, 64).Select(i => (i - 32) * 0.37f).ToArray();

    [Fact]
    public void BitExactMode_RejectsOneUlp()
    {
        var want = Ref(); var got = (float[])want.Clone();
        got[5] = BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(got[5]) + 1);
        Assert.ThrowsAny<Exception>(() => VulkanMoeGroupedMmqTileTwinTests.AssertTwin(want, got, "x", 8, 0.0));
    }

    [Fact]
    public void ToleranceMode_AcceptsRoundingNoise_RejectsDroppedOrWrongRow()
    {
        var want = Ref(); double bound = 2.0 * Math.Pow(2, -23) * Math.Sqrt(2048 / 32.0) * want.Max(Math.Abs);
        var noisy = (float[])want.Clone();
        for (int i = 0; i < noisy.Length; i++) noisy[i] += (float)(bound * 0.5 * (i % 2 == 0 ? 1 : -1));
        VulkanMoeGroupedMmqTileTwinTests.AssertTwin(want, noisy, "x", 8, bound);

        var dropped = (float[])want.Clone();
        for (int c = 0; c < 8; c++) dropped[8 + c] = 0f;   // a whole dropped row
        Assert.ThrowsAny<Exception>(() => VulkanMoeGroupedMmqTileTwinTests.AssertTwin(want, dropped, "x", 8, bound));
        var dup = (float[])want.Clone(); dup[3] = want[11];
        Assert.ThrowsAny<Exception>(() => VulkanMoeGroupedMmqTileTwinTests.AssertTwin(want, dup, "x", 8, bound));
    }
}
