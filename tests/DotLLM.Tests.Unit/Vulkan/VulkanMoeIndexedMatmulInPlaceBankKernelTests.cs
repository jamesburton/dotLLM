using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Tests.Unit.Models.Flint;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Kernel-level parity for the in-place routed-bank indexed matmuls added for #2143: <c>moe_indexed_matmul_q4_0_f32</c> / <c>_q4_1_f32</c> (packed blocks, dequant in
/// registers) and the F16 twin of <c>moe_indexed_matmul_f32</c> (an F16 bank sized at TWO bytes per element: the old size check demanded four and threw). Reference:
/// <c>Dequantize.ToFloat32</c> of the same bytes, accumulated in double. Substitution arms show the fixture can tell a wrong decode: references built with the nibble
/// halves swapped, with Q4_1's min dropped, or with Q4_0's -8 offset dropped must miss the kernel output by far more than the tolerance. Several experts with a
/// non-identity index map, K across several blocks, M not a multiple of the 16-wide workgroup.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanMoeIndexedMatmulInPlaceBankKernelTests
{
    public static IEnumerable<object[]> Shapes()
    {
        foreach (var qt in new[] { QuantizationType.Q4_0, QuantizationType.Q4_1, QuantizationType.F16 })
        {
            yield return [qt, 3, 4, 8, 64, 3];
            yield return [qt, 40, 5, 33, 96, 4];
            yield return [qt, 7, 3, 17, 256, 3];
        }
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Launch_MatchesTheDequantisedReference_AndNotAWrongDecode(QuantizationType qt, int n, int numExperts, int m, int k, int activeExperts)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var rng = new Random(0x2143 + (int)qt * 1009 + n * 31 + m * 11 + k * 7);
        float[] bank = new float[numExperts * m * k];
        for (int i = 0; i < bank.Length; i++) bank[i] = (float)(rng.NextDouble() * 2 - 1) + (qt == QuantizationType.Q4_1 ? 0.4f : 0f);   // Q4_1: an offset so the min term matters
        float[] x = new float[n * k];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        int[] indices = Indices(rng, n, numExperts, activeExperts);

        byte[] bytes = qt switch
        {
            QuantizationType.Q4_0 => SyntheticFlintGguf.EncodeQ4_0(bank),
            QuantizationType.Q4_1 => SyntheticFlintGguf.EncodeQ4_1(bank),
            _ => MemoryMarshal.AsBytes(bank.Select(v => (Half)v).ToArray().AsSpan()).ToArray(),
        };
        float[] deq = Dequant(bytes, bank.Length, qt, Decode.Right);
        // The kernels read whole u32 words; a Q4_0 bank (18-byte blocks) can end mid-word, so the upload pads to 4 bytes as the production staging upload does (#361).
        // F16 banks are uploaded at exactly their size.
        byte[] upload = bytes.Length % 4 == 0 ? bytes : [.. bytes, .. new byte[4 - bytes.Length % 4]];
        double[] expected = Reference(deq, x, indices, m, k, n);

        using var device = VulkanDevice.Create();
        using var bankBuf = device.Allocate(upload.Length);   // the packed size (F16: exactly two bytes per element; the old F32-sized check refused it)
        using var xBuf = device.Allocate((long)x.Length * sizeof(float));
        using var idxBuf = device.Allocate((long)indices.Length * sizeof(int));
        using var yBuf = device.Allocate((long)expected.Length * sizeof(float));
        device.Upload(upload, bankBuf);
        device.Upload(x, xBuf);
        device.Upload(MemoryMarshal.AsBytes<int>(indices), idxBuf);
        if (qt == QuantizationType.F16)
        {
            using var kernel = MoeIndexedMatmulF32Kernel.TryCreateF16(device, spvDir) ?? throw new InvalidOperationException("moe_indexed_matmul_f16.spv missing");
            kernel.Launch(bankBuf, xBuf, idxBuf, yBuf, m, k, n, numExperts);
        }
        else
        {
            using var kernel = MoeIndexedMatmulQ8_0F32Kernel.TryCreateLegacy4Bit(device, spvDir, qt) ?? throw new InvalidOperationException($"{qt} indexed blob missing");
            kernel.Launch(bankBuf, xBuf, idxBuf, yBuf, m, k, n, numExperts);
        }
        float[] actual = new float[expected.Length];
        device.Download(yBuf, actual);

        double tol = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double bar = 1e-4 + 1e-4 * Math.Abs(expected[i]);
            tol = Math.Max(tol, bar);
            Assert.True(Math.Abs(expected[i] - actual[i]) <= bar, $"{qt} row={i / m} col={i % m}: ref={expected[i]:F6} vulkan={actual[i]:F6}");
        }

        // Substitution: a plausible wrong decode of the same bytes must miss by far more than the tolerance (else this fixture could not see that bug).
        if (qt != QuantizationType.F16)
            foreach (var wrong in qt == QuantizationType.Q4_1 ? new[] { Decode.SwappedHalves, Decode.NoMin } : new[] { Decode.SwappedHalves, Decode.NoOffset })
            {
                double[] bad = Reference(Dequant(bytes, bank.Length, qt, wrong), x, indices, m, k, n);
                double miss = 0;
                for (int i = 0; i < bad.Length; i++) miss = Math.Max(miss, Math.Abs(bad[i] - actual[i]));
                Assert.True(miss > 100 * tol, $"{qt}: the {wrong} decode is indistinguishable from the kernel (max miss {miss:E2}, tolerance {tol:E2})");
            }
    }

    private enum Decode { Right, SwappedHalves, NoMin, NoOffset }

    private static unsafe float[] Dequant(byte[] bytes, int count, QuantizationType qt, Decode how)
    {
        var f = new float[count];
        if (how == Decode.Right || qt == QuantizationType.F16)
        {
            fixed (byte* p = bytes) DotLLM.Cpu.Kernels.Dequantize.ToFloat32((nint)p, count, qt, f);
            return f;
        }
        int blockBytes = qt == QuantizationType.Q4_1 ? 20 : 18, qsOff = qt == QuantizationType.Q4_1 ? 4 : 2;
        for (int b = 0; b < count / 32; b++)
        {
            int o = b * blockBytes;
            float d = (float)BitConverter.ToHalf(bytes, o);
            float mn = qt == QuantizationType.Q4_1 && how != Decode.NoMin ? (float)BitConverter.ToHalf(bytes, o + 2) : 0f;
            float off = qt == QuantizationType.Q4_0 && how != Decode.NoOffset ? 8f : 0f;
            for (int j = 0; j < 16; j++)
            {
                int q = bytes[o + qsOff + j], lo = q & 0xF, hi = q >> 4;
                if (how == Decode.SwappedHalves) (lo, hi) = (hi, lo);
                f[b * 32 + j] = d * (lo - off) + mn;
                f[b * 32 + j + 16] = d * (hi - off) + mn;
            }
        }
        return f;
    }

    private static double[] Reference(float[] bank, float[] x, int[] indices, int m, int k, int n)
    {
        var y = new double[n * m];
        for (int r = 0; r < n; r++)
            for (int o = 0; o < m; o++)
            {
                double acc = 0;
                long w = ((long)indices[r] * m + o) * k;
                for (int j = 0; j < k; j++) acc += (double)bank[w + j] * x[r * k + j];
                y[r * m + o] = acc;
            }
        return y;
    }

    private static int[] Indices(Random rng, int n, int numExperts, int active)
    {
        var pool = Enumerable.Range(0, numExperts).OrderBy(_ => rng.Next()).Take(Math.Min(active, numExperts)).ToArray();
        var idx = new int[n];
        for (int i = 0; i < n; i++) idx[i] = pool[rng.Next(pool.Length)];
        if (n > 1 && idx.Distinct().Count() == 1) idx[0] = pool[(Array.IndexOf(pool, idx[0]) + 1) % pool.Length];   // never one expert for every row
        return idx;
    }
}
