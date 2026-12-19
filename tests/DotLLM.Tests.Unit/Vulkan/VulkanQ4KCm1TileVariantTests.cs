using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2425 lever-3 tile sweep: every dense Q4_K int8-coopmat tile variant must reproduce the default 64 x 64 kernel (same integer
/// dot products per 32-element block, same per-block float combine; only the tiling differs) on random Q4_K weights and Q8_1 rows,
/// with m and n not multiples of any tile, so the timings the probe reports are for a correct kernel.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQ4KCm1TileVariantTests
{
    [SkippableTheory]
    [InlineData(64, 128, false)]
    [InlineData(128, 64, false)]
    [InlineData(128, 128, false)]
    [InlineData(128, 128, true)]
    public void Variant_MatchesDefaultTile(int tileM, int tileN, bool t512)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var baseK = MatMulMmqCm1Kernel.TryCreate(device, spvDir, QuantizationType.Q4_K);
        Skip.If(baseK is null, "int8 coopmat unavailable");
        using var v = MatMulMmqCm1Kernel.TryCreateQ4KTileVariant(device, spvDir, tileM, tileN, t512)
            ?? throw new Xunit.Sdk.XunitException("variant spv missing");
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize missing");

        const int m = 333, k = 1536, n = 201;
        var rng = new Random(0x2425 + tileM + tileN);
        byte[] w = new byte[m * (k / 256) * 144];
        rng.NextBytes(w);
        for (int b = 0; b < w.Length / 144; b++)
        {
            BitConverter.TryWriteBytes(w.AsSpan(b * 144, 2), (Half)(0.001f + rng.NextSingle() * 0.003f));
            BitConverter.TryWriteBytes(w.AsSpan(b * 144 + 2, 2), (Half)(0.001f + rng.NextSingle() * 0.003f));
        }
        float[] x = new float[n * k];
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextSingle() * 2f - 1f;

        using var bw = device.Allocate((w.Length + 3) & ~3);
        using var bx = device.Allocate((long)x.Length * 4);
        using var xq = device.Allocate(QuantizeQ8_1RowsKernel.PackedBytes(n, k));
        using var xds = device.Allocate(QuantizeQ8_1RowsKernel.ScaleBytes(n, k));
        using var y0 = device.Allocate((long)n * m * 4);
        using var y1 = device.Allocate((long)n * m * 4);
        device.Upload(new ReadOnlySpan<byte>(w), bw);
        device.Upload(x, bx);
        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            quant.Record(ctx.CommandBuffer, bx, xq, xds, n, k);
            KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
            baseK.Record(ctx.CommandBuffer, bw, xq, xds, y0, m, k, n);
            v.Record(ctx.CommandBuffer, bw, xq, xds, y1, m, k, n);
            ctx.SubmitAndWait();
        }
        float[] a = new float[n * m], b1 = new float[n * m];
        device.Download(y0, a);
        device.Download(y1, b1);
        double ss = 0, maxDiff = 0;
        for (int i = 0; i < a.Length; i++) { ss += (double)a[i] * a[i]; maxDiff = Math.Max(maxDiff, Math.Abs(a[i] - b1[i])); }
        double rms = Math.Sqrt(ss / a.Length);
        Assert.True(rms > 1e-3, $"rms {rms}");
        Assert.True(maxDiff <= 1e-5 * rms, $"{tileM}x{tileN}{(t512 ? "t512" : "")}: max |diff| {maxDiff:E3}, rms {rms:E3}");
    }
}
