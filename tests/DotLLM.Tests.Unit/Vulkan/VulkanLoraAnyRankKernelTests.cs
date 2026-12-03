using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// No LoRA rank cap on any Vulkan delta kernel (#2143): the fused two-dispatch token-site kernel (F32 / F16 / BF16 factors, and the BF16-tmp variant) and the packed per-expert kernel (F16 / BF16 /
/// F32 factors), at ranks 1, 32 (the old cap), 33, 64, 128 and an odd 97 (rank is not a multiple of the shader's 32-rank tile), against a double-precision scalar reference fed the SAME (already narrowed)
/// factors. A case is only meaningful if it could fail: every rank above 32 also asserts that a reference which processes only the FIRST 32 ranks (the pre-#2143 behaviour a tile bug or a cap would give)
/// is far from the kernel's output, so the data discriminates (substitution check). The shader mutants (rank loops bounded by 32) are in the PR body.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanLoraAnyRankKernelTests
{
    private const int Rows = 3, InDim = 131, OutDim = 70;
    public static readonly int[] Ranks = [1, 32, 33, 64, 97, 128];

    public static IEnumerable<object[]> FusedCases()
    {
        foreach (int r in Ranks)
        {
            yield return [r, -1, false];   // F32 factors
            yield return [r, 0, false];    // F16
            yield return [r, 1, false];    // BF16
            yield return [r, 0, true];     // F16 factors, BF16 tmp
        }
    }

    public static IEnumerable<object[]> PackedCases()
    {
        foreach (int r in Ranks)
            for (int fmt = 0; fmt <= 2; fmt++)
                yield return [r, fmt];
    }

    private static float Round(float v, int fmt) => fmt switch
    {
        0 => (float)(Half)v,
        1 => Bf16(v),
        _ => v,
    };

    private static float Bf16(float v)
    {
        uint u = BitConverter.SingleToUInt32Bits(v);
        return BitConverter.UInt32BitsToSingle(((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) << 16);
    }

    /// <summary>The device layout: F16 / BF16 as 16-bit words (two per uint), F32 as floats.</summary>
    private static byte[] Pack(float[] src, int fmt)
    {
        if (fmt is 2 or < 0) return MemoryMarshal.AsBytes<float>(src).ToArray();
        var bytes = new byte[((src.Length + 1) / 2) * 4];
        var dst = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
        for (int i = 0; i < src.Length; i++)
            dst[i] = fmt == 0 ? BitConverter.HalfToUInt16Bits((Half)src[i]) : (ushort)(BitConverter.SingleToUInt32Bits(src[i]) >> 16);
        return bytes;
    }

    /// <summary>y += A (B x), processing only the first <paramref name="rankLimit"/> ranks; tmp optionally rounded to BF16 (the stage-1 storage of the w16t shaders).</summary>
    private static (float[] Y, double[] Mag) Reference(float[] x, float[] b, float[] a, float[] y0, int rows, int inDim, int outDim, int rank, int rankLimit, bool tmpBf16, int[]? rowSlot = null, int slots = 1)
    {
        var y = (float[])y0.Clone();
        var mag = new double[y.Length];
        for (int t = 0; t < rows; t++)
        {
            int slot = rowSlot is null ? 0 : rowSlot[t];
            if (slot < 0) continue;
            var tmp = new double[rank];
            for (int r = 0; r < Math.Min(rank, rankLimit); r++)
            {
                double s = 0;
                for (int k = 0; k < inDim; k++) s += (double)b[((long)slot * rank + r) * inDim + k] * x[t * inDim + k];
                tmp[r] = tmpBf16 ? Bf16((float)s) : s;
            }
            for (int m = 0; m < outDim; m++)
            {
                double acc = 0, mg = 0;
                for (int r = 0; r < Math.Min(rank, rankLimit); r++)
                {
                    double term = (double)a[((long)slot * outDim + m) * rank + r] * tmp[r];
                    acc += term; mg += Math.Abs(term);
                }
                y[t * outDim + m] += (float)acc;
                mag[t * outDim + m] = mg;
            }
        }
        return (y, mag);
    }

    private static float[] Rand(Random rng, int n, float amp) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * amp; return a; }

    private static void AssertClose(float[] got, float[] want, double[] mag, bool coarse, string what)
    {
        double eps = coarse ? 1.0 / 128 : 1.0 / (1 << 20);   // BF16 stage-1 tmp keeps 8 mantissa bits
        double worstRatio = 0;
        for (int i = 0; i < got.Length; i++)
        {
            double allowed = 4 * eps * mag[i] + 1e-6 + 2e-6 * Math.Abs(want[i]);
            worstRatio = Math.Max(worstRatio, Math.Abs(got[i] - want[i]) / allowed);
            Assert.True(float.IsFinite(got[i]) && Math.Abs(got[i] - want[i]) <= allowed, $"{what}: element {i} got {got[i]:G9} want {want[i]:G9} (allowed {allowed:E2})");
        }
    }

    /// <summary>The substitution check: a reference that drops every rank past 32 must be clearly different from the full-rank one (so a kernel that stops at 32 cannot pass).</summary>
    private static void AssertFirst32IsDistinguishable(float[] full, float[] first32, double[] mag, int rank, string what)
    {
        if (rank <= 32) return;
        double worst = 0;
        for (int i = 0; i < full.Length; i++) worst = Math.Max(worst, Math.Abs(full[i] - first32[i]));
        Assert.True(worst > 1e-3, $"{what}: a kernel that handled only the first 32 of {rank} ranks would differ by only {worst:E2}; the case cannot detect a rank cap");
    }

    [SkippableTheory]
    [MemberData(nameof(FusedCases))]
    public void FusedTokenSiteDelta_AnyRank_MatchesTheScalarReference(int rank, int fmt, bool tmpBf16)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var device = VulkanDevice.Create();
        Skip.If(tmpBf16 && !device.NumericFeatures.StorageBuffer16BitAccess, "no storageBuffer16BitAccess");
        var rng = new Random(2143 + rank * 13 + fmt * 7 + (tmpBf16 ? 1 : 0));
        float[] x = Rand(rng, Rows * InDim, 0.5f), y0 = Rand(rng, Rows * OutDim, 0.5f);
        float[] b = Rand(rng, rank * InDim, 0.3f), a = Rand(rng, OutDim * rank, 0.3f);
        for (int i = 0; i < b.Length; i++) b[i] = Round(b[i], fmt);
        for (int i = 0; i < a.Length; i++) a[i] = Round(a[i], fmt);
        var full = Reference(x, b, a, y0, Rows, InDim, OutDim, rank, int.MaxValue, tmpBf16);
        var first32 = Reference(x, b, a, y0, Rows, InDim, OutDim, rank, 32, tmpBf16);
        string what = $"rank {rank} fmt {fmt} bf16tmp {tmpBf16}";
        AssertFirst32IsDistinguishable(full.Y, first32.Y, full.Mag, rank, what);

        using var kernel = LoraDeltaGemvFusedF32Kernel.Create(device, spv, fmt, tmpBf16);
        byte[] bBytes = Pack(b, fmt), aBytes = Pack(a, fmt);
        using var xBuf = device.Allocate((long)x.Length * sizeof(float));
        using var bBuf = device.Allocate(bBytes.Length);
        using var aBuf = device.Allocate(aBytes.Length);
        using var yBuf = device.Allocate((long)y0.Length * sizeof(float));
        using var tmpBuf = device.Allocate(Math.Max(16, (long)Rows * rank * (tmpBf16 ? 2 : 4) + 4));
        device.Upload(x, xBuf); device.Upload(bBytes, bBuf); device.Upload(aBytes, aBuf); device.Upload(y0, yBuf);
        kernel.Launch(xBuf, bBuf, aBuf, yBuf, tmpBuf, Rows, InDim, OutDim, rank);
        var got = new float[y0.Length];
        device.Download(yBuf, got);
        AssertClose(got, full.Y, full.Mag, tmpBf16, what);
    }

    [SkippableTheory]
    [MemberData(nameof(PackedCases))]
    public void PackedExpertDelta_AnyRank_MatchesTheScalarReference(int rank, int fmt)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        const int numExperts = 9, rows = 6;
        int[] adapted = [7, 2, 4];                               // slot != expert, unadapted experts between
        int[] routed = [7, 0, 2, 4, 8, 7];                       // adapted, unadapted, adapted, adapted, out of the adapted set, adapted
        int[] slotOf = new int[numExperts]; Array.Fill(slotOf, -1);
        for (int s = 0; s < adapted.Length; s++) slotOf[adapted[s]] = s;
        int[] rowSlot = routed.Select(e => slotOf[e]).ToArray();
        var rng = new Random(2144 + rank * 13 + fmt);
        float[] x = Rand(rng, rows * InDim, 0.5f), y0 = Rand(rng, rows * OutDim, 0.5f);
        float[] b = Rand(rng, adapted.Length * rank * InDim, 0.3f), a = Rand(rng, adapted.Length * OutDim * rank, 0.3f);
        for (int i = 0; i < b.Length; i++) b[i] = Round(b[i], fmt);
        for (int i = 0; i < a.Length; i++) a[i] = Round(a[i], fmt);
        var full = Reference(x, b, a, y0, rows, InDim, OutDim, rank, int.MaxValue, false, rowSlot, adapted.Length);
        var first32 = Reference(x, b, a, y0, rows, InDim, OutDim, rank, 32, false, rowSlot, adapted.Length);
        string what = $"packed rank {rank} fmt {fmt}";
        AssertFirst32IsDistinguishable(full.Y, first32.Y, full.Mag, rank, what);

        using var device = VulkanDevice.Create();
        using var kernel = MoeIndexedLoraDeltaW16Kernel.Create(device, spv);
        byte[] bBytes = Pack(b, fmt), aBytes = Pack(a, fmt);
        using var xBuf = device.Allocate((long)x.Length * sizeof(float));
        using var idxBuf = device.Allocate((long)rows * sizeof(int));
        using var slotBuf = device.Allocate((long)numExperts * sizeof(int));
        using var bBuf = device.Allocate(bBytes.Length);
        using var aBuf = device.Allocate(aBytes.Length);
        using var yBuf = device.Allocate((long)y0.Length * sizeof(float));
        device.Upload(x, xBuf); device.Upload(MemoryMarshal.AsBytes<int>(routed), idxBuf); device.Upload(MemoryMarshal.AsBytes<int>(slotOf), slotBuf);
        device.Upload(bBytes, bBuf); device.Upload(aBytes, aBuf); device.Upload(y0, yBuf);
        kernel.Launch(xBuf, idxBuf, slotBuf, bBuf, aBuf, yBuf, rows, InDim, OutDim, rank, numExperts, fmt);
        var got = new float[y0.Length];
        device.Download(yBuf, got);
        AssertClose(got, full.Y, full.Mag, false, what);
        // rows routed to an expert the adapter does not target are bit-untouched
        for (int t = 0; t < rows; t++)
            if (rowSlot[t] < 0)
                for (int m = 0; m < OutDim; m++) Assert.Equal(y0[t * OutDim + m], got[t * OutDim + m]);
    }
}
