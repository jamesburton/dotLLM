using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 prefill-B: the fused gated-residual norm + inject kernel. <c>xn</c> must be BIT-IDENTICAL to the out-of-place group RMSNorm it replaces
/// (same per-group reduction order); the gains <c>2 * sigmoid((xn . W_inj[r]) / S)</c> are checked against a double-precision CPU reference over the
/// dequantized Q8_0 inject rows. The fixture gives every stream its own magnitude, gamma and inject row (with per-block scales), so a stream-index,
/// row-offset or dropped-partial bug moves a gain by far more than the tolerance.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpGrNormInjectKernelTests
{
    [SkippableTheory]
    [InlineData(4, 2048, 5)]     // Qwen4-35B-A3B (hidden 2048, 4 streams)
    [InlineData(4, 2560, 3)]     // Qwen3.8-Flash-Next width
    [InlineData(4, 64, 7)]       // H below the workgroup width: idle lanes
    [InlineData(3, 320, 2)]      // S < MaxStreams, H not a multiple of 256
    [InlineData(1, 512, 4)]
    [InlineData(4, 2048, 64)]
    public void XnBitIdentical_GainsMatchCpuReference(int S, int H, int T)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var fused = Qwen4ExpGrNormInjectKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("qwen4exp_gr_norm_inject_f32.spv missing.");
        using var oop = GroupRmsNormOopF32Kernel.Create(device, spvDir);

        int row = S * H;
        var rng = new Random(0x2239 + S * 131 + H + T * 7);
        var x = new float[T * row];
        for (int t = 0; t < T; t++)
            for (int s = 0; s < S; s++)
            {
                float mag = 0.25f + 1.5f * s + 0.1f * t;   // per-stream magnitude: a wrong rinv slot is visible
                for (int i = 0; i < H; i++) x[t * row + s * H + i] = (float)((rng.NextDouble() * 2 - 1) * mag);
            }
        var gamma = new float[row];
        for (int e = 0; e < row; e++) gamma[e] = 0.6f + 0.3f * (e / H) + (float)(rng.NextDouble() * 0.2);

        int blocks = row / 32;
        var inj = new byte[S * blocks * 34];
        var injF = new double[S * row];
        for (int r = 0; r < S; r++)
            for (int b = 0; b < blocks; b++)
            {
                int o = (r * blocks + b) * 34;
                Half d = (Half)(0.09 / Math.Sqrt(row) * (1 + 0.3 * r) * (1 + 0.2 * (b % 5)) * (r % 2 == 0 ? 1 : -1));   // raw dot ~ O(S): gains stay off saturation
                BitConverter.TryWriteBytes(inj.AsSpan(o, 2), d);
                for (int j = 0; j < 32; j++)
                {
                    sbyte q = (sbyte)rng.Next(-127, 128);
                    inj[o + 2 + j] = (byte)q;
                    injF[r * row + b * 32 + j] = (double)(float)d * q;
                }
            }

        using var xBuf = device.Allocate((long)x.Length * 4);
        using var gBuf = device.Allocate((long)row * 4);
        using var injBuf = device.Allocate(inj.Length);
        using var xnRef = device.Allocate((long)x.Length * 4);
        using var xnF = device.Allocate((long)x.Length * 4);
        using var gains = device.Allocate((long)T * S * 4);
        device.Upload(x, xBuf);
        device.Upload(gamma, gBuf);
        device.Upload(inj, injBuf);
        const float eps = 1e-6f;
        oop.Launch(xBuf, gBuf, xnRef, T, S, H, eps);
        fused.Launch(xBuf, gBuf, xnF, injBuf, gains, T, S, H, eps);

        var a = new float[x.Length]; var b2 = new float[x.Length];
        device.Download(xnRef, a);
        device.Download(xnF, b2);
        for (int i = 0; i < a.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b2[i]), $"xn[{i}] (S={S} H={H} T={T}): oop {a[i]:G9} fused {b2[i]:G9}");

        var g = new float[T * S];
        device.Download(gains, g);
        double maxErr = 0, spread = 0;
        for (int t = 0; t < T; t++)
            for (int r = 0; r < S; r++)
            {
                double dot = 0;
                for (int e = 0; e < row; e++) dot += (double)a[t * row + e] * injF[r * row + e];
                double want = 2.0 / (1.0 + Math.Exp(-dot / S));
                maxErr = Math.Max(maxErr, Math.Abs(want - g[t * S + r]));
                spread = Math.Max(spread, Math.Abs(want - 1.0));
                Assert.True(Math.Abs(want - g[t * S + r]) < 2e-5, $"gain[t={t}, r={r}] (S={S} H={H}): cpu {want:G9} gpu {g[t * S + r]:G9} (raw dot {dot:G6})");
            }
        Assert.True(spread > 0.05, $"gains too close to 1 ({spread:G3}): the fixture cannot discriminate a wrong dot");
    }
}
