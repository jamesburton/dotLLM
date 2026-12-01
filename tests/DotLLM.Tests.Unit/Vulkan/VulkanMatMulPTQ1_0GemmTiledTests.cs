using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Parity gates for the tiled 128x128 cooperative-matrix PTQ1_0 prefill GEMM (<c>matmul_ptq1_0_f32_gemm_coopmat128.comp</c>, #2096).
/// The scalar reference is built from the ternary matrix itself (the packer is the bit-exact-gated one the GEMV tests use), so a
/// shader that decodes some self-consistent but wrong layout cannot pass.
/// </summary>
/// <remarks>
/// Tolerance is derived, not fixed: the A operand (ternary x binary16 scale) is exact in F16, so the only loss is the F16 cast of the
/// activations, bounded by 2^-11 of each term's magnitude. The per-cell bound is therefore <c>2^-11 * sum|term| * 1.5</c> (+ F32
/// accumulation slack), which scales with the reduction length instead of being a constant that a wrong kernel could hide under.
/// </remarks>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public class VulkanMatMulPTQ1_0GemmTiledTests
{
    private const int GroupSize = QuantFormat.TernaryGroupSize;

    private sealed record Case(byte[] Weights, sbyte[] Ternary, Half[] Scales, float[] B, int M, int K, int N);

    private static Case Build(int m, int k, int n, int seed)
    {
        var rng = new Random(seed);
        int groups = k / GroupSize;
        sbyte[] ternary = new sbyte[m * k];
        for (int i = 0; i < ternary.Length; i++) ternary[i] = (sbyte)(rng.Next(3) - 1);

        // Per-(row, group) scales that differ in sign and magnitude, so a group/row index error cannot cancel.
        Half[] scales = new Half[m * groups];
        for (int i = 0; i < scales.Length; i++)
            scales[i] = (Half)((rng.NextSingle() * 0.2f + 0.005f) * (rng.Next(4) == 0 ? -1f : 1f));

        float[] b = new float[(long)n * k];
        for (int i = 0; i < b.Length; i++) b[i] = rng.NextSingle() * 2f - 1f;

        return new Case(VulkanMatMulPTQ1_0GemvF32KernelTests.PackPTQ1_0(ternary, scales, m, k), ternary, scales, b, m, k, n);
    }

    private static (double[] Expected, double[] AbsSum) Reference(Case c, int tokenBase, int tokenCount)
    {
        int groups = c.K / GroupSize;
        var exp = new double[(long)tokenCount * c.M];
        var abs = new double[(long)tokenCount * c.M];
        for (int t = 0; t < tokenCount; t++)
            for (int r = 0; r < c.M; r++)
            {
                double acc = 0, aacc = 0;
                for (int g = 0; g < groups; g++)
                {
                    double s = (float)c.Scales[r * groups + g];
                    for (int e = 0; e < GroupSize; e++)
                    {
                        double term = s * c.Ternary[r * c.K + g * GroupSize + e] * (double)c.B[(long)(tokenBase + t) * c.K + g * GroupSize + e];
                        acc += term;
                        aacc += Math.Abs(term);
                    }
                }
                exp[(long)t * c.M + r] = acc;
                abs[(long)t * c.M + r] = aacc;
            }
        return (exp, abs);
    }

    private static void AssertClose(double[] expected, double[] absSum, float[] actual, int actualOffset, string what)
    {
        for (int i = 0; i < expected.Length; i++)
        {
            double tol = (1.5 / 2048.0) * absSum[i] + 1e-5;
            double diff = Math.Abs(expected[i] - actual[actualOffset + i]);
            Assert.True(diff <= tol, $"{what}: index {i}: expected {expected[i]:G9}, got {actual[actualOffset + i]:G9}, |d|={diff:G9} > tol {tol:G9}");
        }
    }

    /// <summary>Full-tile, ragged-M, ragged-N, single-group and multi-group shapes; includes M and N that straddle the 128 tile.</summary>
    [SkippableTheory]
    [InlineData(128, 128, 128)]    // exactly one tile, direct-store path
    [InlineData(256, 384, 256)]    // 2x2 tiles, 3 groups
    [InlineData(200, 384, 130)]    // ragged M and N: staged boundary store
    [InlineData(5, 128, 9)]        // smaller than a tile in both
    [InlineData(129, 256, 257)]    // one past a tile boundary in both
    [InlineData(64, 1024, 33)]
    public void Tiled_MatchesScalarReference(int m, int k, int n)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var kernel = MatMulPTQ1_0GemmF32Kernel.Create(device, spvDir);
        Skip.IfNot(kernel.EnsureTiled(), "tiled PTQ1_0 GEMM needs cooperative matrix + native wave64");

        var c = Build(m, k, n, 0x2096 ^ (m * 7 + k * 11 + n * 13));
        var (expected, absSum) = Reference(c, 0, n);

        float[] actual = RunLaunch(device, kernel, c, forceUntiled: false);
        AssertClose(expected, absSum, actual, 0, $"tiled m={m} k={k} n={n}");
    }

    /// <summary>The slice path (tokenBase/tokenCount, as the split LM head uses): only the slice is written, nothing outside it is touched.</summary>
    [SkippableTheory]
    [InlineData(300, 70, 131)]
    [InlineData(512, 0, 200)]    // last slice tile ends inside N but past tokenEnd: must NOT take the unguarded store
    public unsafe void Tiled_TokenSlice_WritesOnlyItsSlice(int n, int tokenBase, int tokenCount)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var kernel = MatMulPTQ1_0GemmF32Kernel.Create(device, spvDir);
        Skip.IfNot(kernel.EnsureTiled(), "tiled PTQ1_0 GEMM needs cooperative matrix + native wave64");

        const int m = 150, k = 256;
        var c = Build(m, k, n, 0x20961);
        var (expected, absSum) = Reference(c, tokenBase, tokenCount);

        using var bufW = device.Allocate(((long)c.Weights.Length + 3) & ~3L);
        using var bufB = device.Allocate((long)n * k * sizeof(float));
        using var bufC = device.Allocate((long)n * m * sizeof(float));
        device.Upload(new ReadOnlySpan<byte>(c.Weights), bufW);
        device.Upload(c.B, bufB);
        float[] sentinel = new float[(long)n * m];
        Array.Fill(sentinel, 12345f);
        device.Upload(sentinel, bufC);

        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            kernel.Record(ctx.CommandBuffer, bufW, bufB, bufC, m, k, n, tokenBase, tokenCount);
            ctx.SubmitAndWait();
        }
        Assert.True(kernel.LastRecordWasTiled);

        float[] actual = new float[(long)n * m];
        device.Download(bufC, actual);

        AssertClose(expected, absSum, actual, tokenBase * m, "slice");
        for (long i = 0; i < (long)tokenBase * m; i++) Assert.Equal(12345f, actual[i]);
        for (long i = (long)(tokenBase + tokenCount) * m; i < actual.LongLength; i++) Assert.Equal(12345f, actual[i]);
    }

    /// <summary>Below <see cref="MatMulPTQ1_0GemmF32Kernel.TiledMinTokens"/> the untiled arm runs; both arms agree with the reference.</summary>
    [SkippableFact]
    public void SmallN_UsesUntiledArm_AndForceUntiledAgrees()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var kernel = MatMulPTQ1_0GemmF32Kernel.Create(device, spvDir);
        Skip.IfNot(kernel.EnsureTiled(), "tiled PTQ1_0 GEMM needs cooperative matrix + native wave64");

        var small = Build(40, 256, 3, 11);
        RunLaunch(device, kernel, small, forceUntiled: false);
        Assert.False(kernel.LastRecordWasTiled);

        var c = Build(70, 256, 20, 12);
        var (expected, absSum) = Reference(c, 0, 20);
        float[] untiled = RunLaunch(device, kernel, c, forceUntiled: true);
        Assert.False(kernel.LastRecordWasTiled);
        AssertClose(expected, absSum, untiled, 0, "untiled");
        float[] tiled = RunLaunch(device, kernel, c, forceUntiled: false);
        Assert.True(kernel.LastRecordWasTiled);
        AssertClose(expected, absSum, tiled, 0, "tiled");
    }

    /// <summary>
    /// A split LM head must be bit-identical to the unsplit one: the arm is chosen from the WHOLE problem (n = 200), so the 8-row tail slice
    /// (below <see cref="MatMulPTQ1_0GemmF32Kernel.TiledMinTokens"/> on its own) still runs the tiled kernel like the rows around it.
    /// </summary>
    [SkippableFact]
    public void SplitSlices_AreBitIdenticalToWholeProblem()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var kernel = MatMulPTQ1_0GemmF32Kernel.Create(device, spvDir);
        Skip.IfNot(kernel.EnsureTiled(), "tiled PTQ1_0 GEMM needs cooperative matrix + native wave64");

        const int m = 150, k = 256, n = 200;
        var c = Build(m, k, n, 0x20962);
        using var bufW = device.Allocate(((long)c.Weights.Length + 3) & ~3L);
        using var bufB = device.Allocate((long)n * k * sizeof(float));
        using var bufWhole = device.Allocate((long)n * m * sizeof(float));
        using var bufSplit = device.Allocate((long)n * m * sizeof(float));
        device.Upload(new ReadOnlySpan<byte>(c.Weights), bufW);
        device.Upload(c.B, bufB);
        device.Upload(new float[(long)n * m], bufSplit);   // zero: a slice that wrote the wrong rows cannot hide

        kernel.Launch(bufW, bufB, bufWhole, m, k, n);
        Assert.True(kernel.LastRecordWasTiled);

        int[] slices = [64, 64, 64, 8];
        int start = 0;
        foreach (int len in slices)
        {
            using var ctx = device.CreateSubmitContext();
            ctx.Begin();
            kernel.Record(ctx.CommandBuffer, bufW, bufB, bufSplit, m, k, n, start, len);
            ctx.SubmitAndWait();
            Assert.True(kernel.LastRecordWasTiled, $"slice [{start}, {start + len}) must take the same arm as the whole problem");
            start += len;
        }

        float[] whole = new float[(long)n * m], split = new float[(long)n * m];
        device.Download(bufWhole, whole);
        device.Download(bufSplit, split);
        for (int i = 0; i < whole.Length; i++)
            Assert.True(BitConverter.SingleToUInt32Bits(whole[i]) == BitConverter.SingleToUInt32Bits(split[i]),
                $"index {i} (row {i / m}): whole {whole[i]:G9} vs split {split[i]:G9}");
    }

    private static float[] RunLaunch(VulkanDevice device, MatMulPTQ1_0GemmF32Kernel kernel, Case c, bool forceUntiled)
    {
        using var bufW = device.Allocate(((long)c.Weights.Length + 3) & ~3L);
        using var bufB = device.Allocate((long)c.N * c.K * sizeof(float));
        using var bufC = device.Allocate((long)c.N * c.M * sizeof(float));
        device.Upload(new ReadOnlySpan<byte>(c.Weights), bufW);
        device.Upload(c.B, bufB);
        kernel.Launch(bufW, bufB, bufC, c.M, c.K, c.N, forceUntiled);
        float[] actual = new float[(long)c.N * c.M];
        device.Download(bufC, actual);
        return actual;
    }
}
