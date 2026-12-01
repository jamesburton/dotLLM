using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Issue #2094 — parity for the small-n (2..8 column) PTQ1_0 GEMV. Two oracles: the double-precision scalar
/// ternary reference (the weights are packed by the helper the one-column test already validates against the
/// CPU dequant), and the one-column decode kernel, which every column must match BIT FOR BIT so a verify row
/// reproduces the plain decode step (greedy identity). Columns carry different activations, so a kernel that
/// reads column 0 for every column, or writes the output transposed, cannot pass.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public class VulkanMatMulPTQ1_0GemvMultiF32KernelTests
{
    private const int GroupSize = QuantFormat.TernaryGroupSize;

    [SkippableTheory]
    [InlineData(2, 5, 256)]
    [InlineData(3, 8, 128)]
    [InlineData(4, 64, 768)]
    [InlineData(5, 33, 1024)]
    [InlineData(6, 16, 384)]
    [InlineData(7, 129, 512)]
    [InlineData(8, 200, 2560)]
    [InlineData(4, 1024, 5120)]   // a Bonsai-27B-like projection width
    public void Launch_EveryColumnMatchesScalarReferenceAndOneColumnKernel(int n, int m, int k)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);

        var rng = new Random(0x2094 ^ (n * 31 + m * 7 + k));
        int groups = k / GroupSize;

        sbyte[] ternary = new sbyte[m * k];
        for (int i = 0; i < ternary.Length; i++) ternary[i] = (sbyte)(rng.Next(3) - 1);
        Half[] scales = new Half[m * groups];
        for (int i = 0; i < scales.Length; i++) scales[i] = (Half)(rng.NextSingle() * 0.05f + 0.01f);
        float[] x = new float[n * k];
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextSingle() * 2f - 1f;

        byte[] weights = VulkanMatMulPTQ1_0GemvF32KernelTests.PackPTQ1_0(ternary, scales, m, k);

        using var device = VulkanDevice.Create();
        using var multi = MatMulPTQ1_0GemvMultiF32Kernel.Create(device, spvDir);
        using var single = MatMulPTQ1_0GemvF32Kernel.Create(device, spvDir);

        using var bufW = device.Allocate(((long)weights.Length + 3) & ~3L);
        using var bufX = device.Allocate((long)n * k * sizeof(float));
        using var bufY = device.Allocate((long)n * m * sizeof(float));
        using var bufX1 = device.Allocate((long)k * sizeof(float));
        using var bufY1 = device.Allocate((long)m * sizeof(float));
        device.Upload(new ReadOnlySpan<byte>(weights), bufW);
        device.Upload(x, bufX);

        multi.Launch(bufW, bufX, bufY, m, k, n);
        float[] actual = new float[n * m];
        device.Download(bufY, actual);

        for (int c = 0; c < n; c++)
        {
            device.Upload(x.AsSpan(c * k, k).ToArray(), bufX1);
            single.Launch(bufW, bufX1, bufY1, m, k);
            float[] one = new float[m];
            device.Download(bufY1, one);

            for (int r = 0; r < m; r++)
            {
                double acc = 0;
                for (int g = 0; g < groups; g++)
                {
                    double gs = (float)scales[r * groups + g], ga = 0;
                    for (int e = 0; e < GroupSize; e++)
                        ga += ternary[r * k + g * GroupSize + e] * (double)x[c * k + g * GroupSize + e];
                    acc += gs * ga;
                }
                float expected = (float)acc;
                float got = actual[c * m + r];
                Assert.True(MathF.Abs(expected - got) <= 5e-3f + 1e-3f * MathF.Abs(expected),
                    $"n={n} col {c} row {r}: expected {expected:G9}, got {got:G9}");
                Assert.True(BitConverter.SingleToInt32Bits(one[r]) == BitConverter.SingleToInt32Bits(got),
                    $"n={n} col {c} row {r}: not bit-identical to the one-column decode kernel ({one[r]:G9} vs {got:G9})");
            }
        }
    }

    [Fact]
    public void Select_RoutesByRowCountAndHonoursOptOut()
    {
        const MatMulPTQ1_0GemvMultiF32Kernel.Route G = MatMulPTQ1_0GemvMultiF32Kernel.Route.Gemv,
            M = MatMulPTQ1_0GemvMultiF32Kernel.Route.Multi, X = MatMulPTQ1_0GemvMultiF32Kernel.Route.Gemm;
        Assert.Equal(G, MatMulPTQ1_0GemvMultiF32Kernel.Select(1, 5120, true));
        Assert.Equal(G, MatMulPTQ1_0GemvMultiF32Kernel.Select(1, 5120, false));
        for (int n = 2; n <= 8; n++)
        {
            Assert.Equal(M, MatMulPTQ1_0GemvMultiF32Kernel.Select(n, 5120, true));
            Assert.Equal(X, MatMulPTQ1_0GemvMultiF32Kernel.Select(n, 5120, false));   // DOTLLM_VK_SMALLROW_GEMV=0
        }
        Assert.Equal(X, MatMulPTQ1_0GemvMultiF32Kernel.Select(9, 5120, true));
        Assert.Equal(X, MatMulPTQ1_0GemvMultiF32Kernel.Select(512, 5120, true));
        Assert.Equal(X, MatMulPTQ1_0GemvMultiF32Kernel.Select(4, 200, true));         // k not group-aligned
    }

    [Fact]
    public void Accepts_CoversExactlyTwoToEight()
    {
        Assert.False(MatMulPTQ1_0GemvMultiF32Kernel.Accepts(1, 256));
        for (int n = 2; n <= 8; n++) Assert.True(MatMulPTQ1_0GemvMultiF32Kernel.Accepts(n, 256));
        Assert.False(MatMulPTQ1_0GemvMultiF32Kernel.Accepts(9, 256));
        Assert.False(MatMulPTQ1_0GemvMultiF32Kernel.Accepts(4, 200));
    }
}
