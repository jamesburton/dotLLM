using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// The packed indexed expert LoRA kernel (#2121) against a scalar reference, on SPARSE adapted-expert subsets in NON-index order (so <c>slot != expert</c>, <c>numExperts != expert count</c>
/// and unadapted experts sit between the adapted ones). The model-level tests adapt every expert in index order, where <c>slotOf</c> is the identity and none of that is observable.
/// The slot table behind the kernel is sized larger than <c>numExperts</c> and its tail holds a VALID slot (0), so a shader that forgets the <c>numExperts</c> bound applies slot 0's delta to
/// an out-of-range expert instead of reading unmapped memory (which a robust-buffer-access device would turn into a silent 0). Three shader mutants must each fail it: the expert index
/// used as the slot, <c>slot := 0</c> replacing the <c>slot &lt; 0</c> early-out, and the <c>numExperts</c> bound removed.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanMoeIndexedLoraDeltaPackedKernelTests
{
    private const int InputDim = 40, OutputDim = 70, Rank = 3;   // neither a multiple of the 64-wide workgroup: tails on both

    /// <summary>(adapted experts in slot order, numExperts of the table, routed experts per row, slot-table length).</summary>
    public static IEnumerable<object[]> Cases()
    {
        // 4-expert layer, experts {3, 0} adapted with 3 first (slot 0 = expert 3, slot 1 = expert 0); 1 and 2 unadapted, plus a row routed beyond the table (expert 9).
        yield return [new[] { 3, 0 }, 4, new[] { 3, 1, 0, 2, 3, 0, 9, 2 }, 16, 0];
        // 256-expert layer, {200, 7} adapted: numExperts 201, slot-table tail valid (0); rows hit adapted, unadapted and out-of-table experts.
        yield return [new[] { 200, 7 }, 201, new[] { 200, 7, 100, 0, 255, 7, 200, 3 }, 256, 0];
        // same shapes through BF16 factors
        yield return [new[] { 3, 0 }, 4, new[] { 3, 1, 0, 2, 3, 0, 9, 2 }, 16, 1];
        // F32 factors
        yield return [new[] { 200, 7 }, 201, new[] { 200, 7, 100, 0, 255, 7, 200, 3 }, 256, 2];
    }

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void SparseNonIndexOrderSubset_MatchesTheScalarReference(int[] adapted, int numExperts, int[] routed, int slotTableLength, int fmt)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        int rows = routed.Length, slots = adapted.Length;
        var rng = new Random(2121 + fmt + numExperts);
        float R() => (float)(rng.NextDouble() * 2 - 1) * 0.4f;

        float[] x = new float[rows * InputDim]; for (int i = 0; i < x.Length; i++) x[i] = R();
        float[] y0 = new float[rows * OutputDim]; for (int i = 0; i < y0.Length; i++) y0[i] = R();
        float[] b = new float[slots * Rank * InputDim]; for (int i = 0; i < b.Length; i++) b[i] = Round(R(), fmt);
        float[] a = new float[slots * OutputDim * Rank]; for (int i = 0; i < a.Length; i++) a[i] = Round(R(), fmt);
        int[] slotOf = new int[slotTableLength];   // tail beyond numExperts holds a VALID slot (0), the trap for a missing numExperts bound
        for (int e = 0; e < numExperts; e++) slotOf[e] = -1;
        for (int s = 0; s < slots; s++) slotOf[adapted[s]] = s;

        float[] expected = (float[])y0.Clone();
        for (int row = 0; row < rows; row++)
        {
            int e = routed[row];
            if (e < 0 || e >= numExperts || slotOf[e] < 0) continue;   // not adapted: untouched
            int slot = slotOf[e];
            var tmp = new double[Rank];
            for (int r = 0; r < Rank; r++)
                for (int k = 0; k < InputDim; k++) tmp[r] += (double)b[(slot * Rank + r) * InputDim + k] * x[row * InputDim + k];
            for (int m = 0; m < OutputDim; m++)
            {
                double acc = 0;
                for (int r = 0; r < Rank; r++) acc += (double)a[(slot * OutputDim + m) * Rank + r] * tmp[r];
                expected[row * OutputDim + m] += (float)acc;
            }
        }

        using var device = VulkanDevice.Create();
        using var kernel = MoeIndexedLoraDeltaW16Kernel.Create(device, spvDir);
        using var xBuf = device.Allocate((long)x.Length * sizeof(float));
        using var idxBuf = device.Allocate((long)rows * sizeof(int));
        using var slotBuf = device.Allocate((long)slotOf.Length * sizeof(int));
        byte[] bBytes = Pack(b, fmt), aBytes = Pack(a, fmt);
        using var bBuf = device.Allocate(bBytes.Length);
        using var aBuf = device.Allocate(aBytes.Length);
        using var yBuf = device.Allocate((long)y0.Length * sizeof(float));
        device.Upload(x, xBuf);
        device.Upload(MemoryMarshal.AsBytes<int>(routed), idxBuf);
        device.Upload(MemoryMarshal.AsBytes<int>(slotOf), slotBuf);
        device.Upload(bBytes, bBuf);
        device.Upload(aBytes, aBuf);
        device.Upload(y0, yBuf);

        kernel.Launch(xBuf, idxBuf, slotBuf, bBuf, aBuf, yBuf, rows, InputDim, OutputDim, Rank, numExperts, fmt);

        float[] actual = new float[y0.Length];
        device.Download(yBuf, actual);
        float worst = 0;
        for (int i = 0; i < actual.Length; i++) worst = Math.Max(worst, Math.Abs(actual[i] - expected[i]));
        Assert.True(worst < 2e-4f, $"fmt {fmt}, adapted [{string.Join(',', adapted)}] of {numExperts}: worst |diff| {worst:E2} against the scalar reference");
        // the reference really changed rows (the case is not vacuous) and left the others alone
        int changed = 0; for (int row = 0; row < rows; row++) if (Enumerable.Range(0, OutputDim).Any(m => expected[row * OutputDim + m] != y0[row * OutputDim + m])) changed++;
        Assert.InRange(changed, 1, rows - 1);
    }

    private static float Round(float v, int fmt) => fmt switch
    {
        0 => (float)(Half)v,
        1 => BitConverter.UInt32BitsToSingle(((BitConverter.SingleToUInt32Bits(v) + 0x7FFFu + ((BitConverter.SingleToUInt32Bits(v) >> 16) & 1u)) >> 16) << 16),
        _ => v,
    };

    /// <summary>The device layout: F16 / BF16 as 16-bit words (two per uint), F32 as floats.</summary>
    private static byte[] Pack(float[] src, int fmt)
    {
        if (fmt == 2) return MemoryMarshal.AsBytes<float>(src).ToArray();
        var bytes = new byte[((src.Length + 1) / 2) * 4];
        var dst = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
        for (int i = 0; i < src.Length; i++)
            dst[i] = fmt == 0 ? BitConverter.HalfToUInt16Bits((Half)src[i]) : (ushort)(BitConverter.SingleToUInt32Bits(src[i]) >> 16);
        return bytes;
    }
}
