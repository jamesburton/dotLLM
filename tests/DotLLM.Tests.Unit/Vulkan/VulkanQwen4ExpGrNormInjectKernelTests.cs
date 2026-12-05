using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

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
        // The fused kernel accumulates the K = S*H inject dot in F32 (the CPU reference is double): rounding error grows ~ sqrt(K), and the gain is
        // 2*sigmoid(dot/S) (slope <= 0.5/S). 2.2e-7 * sqrt(K) is the old fixed 2e-5 at the largest case (K = 8192) and tighter for every shorter row.
        double tol = 2.2e-7 * Math.Sqrt(row);
        for (int t = 0; t < T; t++)
            for (int r = 0; r < S; r++)
            {
                double dot = 0;
                for (int e = 0; e < row; e++) dot += (double)a[t * row + e] * injF[r * row + e];
                double want = 2.0 / (1.0 + Math.Exp(-dot / S));
                maxErr = Math.Max(maxErr, Math.Abs(want - g[t * S + r]));
                spread = Math.Max(spread, Math.Abs(want - 1.0));
                Assert.True(Math.Abs(want - g[t * S + r]) < tol, $"gain[t={t}, r={r}] (S={S} H={H}, tol {tol:G3}): cpu {want:G9} gpu {g[t * S + r]:G9} (raw dot {dot:G6})");
            }
        Assert.True(spread > 0.05, $"gains too close to 1 ({spread:G3}): the fixture cannot discriminate a wrong dot");
    }

    /// <summary>
    /// Run-to-run determinism: the kernel reduces with a fixed per-workgroup order (no atomics), so two launches on the same inputs must give
    /// BIT-EQUAL <c>gains</c> and <c>xn</c>. The second launch writes into buffers pre-filled with a sentinel, so a launch that skipped a write cannot pass.
    /// </summary>
    [SkippableTheory]
    [InlineData(4, 2048, 64)]
    [InlineData(3, 320, 17)]
    public void TwoLaunches_AreBitEqual(int S, int H, int T)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var fused = Qwen4ExpGrNormInjectKernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("qwen4exp_gr_norm_inject_f32.spv missing.");
        int row = S * H, blocks = row / 32;
        var rng = new Random(0x2239 + H + T);
        var x = new float[T * row];
        for (int i = 0; i < x.Length; i++) x[i] = (float)((rng.NextDouble() * 2 - 1) * (0.5 + (i / H) % 3));
        var gamma = new float[row];
        for (int e = 0; e < row; e++) gamma[e] = 0.6f + (float)(rng.NextDouble() * 0.5);
        var inj = new byte[S * blocks * 34];
        for (int o = 0; o < inj.Length; o += 34)
        {
            BitConverter.TryWriteBytes(inj.AsSpan(o, 2), (Half)(0.09 / Math.Sqrt(row) * (1 + rng.NextDouble())));
            for (int j = 0; j < 32; j++) inj[o + 2 + j] = (byte)(sbyte)rng.Next(-127, 128);
        }
        using var xBuf = device.Allocate((long)x.Length * 4);
        using var gBuf = device.Allocate((long)row * 4);
        using var injBuf = device.Allocate(inj.Length);
        device.Upload(x, xBuf); device.Upload(gamma, gBuf); device.Upload(inj, injBuf);

        (float[] xn, float[] gains) Run()
        {
            using var xn = device.Allocate((long)x.Length * 4);
            using var gains = device.Allocate((long)T * S * 4);
            device.Upload(Enumerable.Repeat(float.NaN, x.Length).ToArray(), xn);
            device.Upload(Enumerable.Repeat(float.NaN, T * S).ToArray(), gains);
            fused.Launch(xBuf, gBuf, xn, injBuf, gains, T, S, H, 1e-6f);
            var a = new float[x.Length]; var b = new float[T * S];
            device.Download(xn, a); device.Download(gains, b);
            return (a, b);
        }
        var (xn1, g1) = Run();
        var (xn2, g2) = Run();
        for (int i = 0; i < g1.Length; i++)
        {
            Assert.False(float.IsNaN(g1[i]), $"gains[{i}] never written");
            Assert.True(BitConverter.SingleToInt32Bits(g1[i]) == BitConverter.SingleToInt32Bits(g2[i]), $"gains[{i}] differs between launches: {g1[i]:G9} vs {g2[i]:G9}");
        }
        for (int i = 0; i < xn1.Length; i++)
        {
            Assert.False(float.IsNaN(xn1[i]), $"xn[{i}] never written");
            Assert.True(BitConverter.SingleToInt32Bits(xn1[i]) == BitConverter.SingleToInt32Bits(xn2[i]), $"xn[{i}] differs between launches: {xn1[i]:G9} vs {xn2[i]:G9}");
        }
    }
}

/// <summary>
/// #2239 prefill-B, model level: the default-on fused gr-norm + inject path (<c>GrNormInjectMinRows</c> = 17) inside the real forward. Variant 23 carries
/// Q8_0 GR down + inject like the released file. The enabled arm must RECORD the fused kernel (hook counter > 0), the disabled arm must not (== 0), and the
/// last-row logits must agree: the only numerical difference is F32 inject accumulation in place of the F16-staged coopmat GEMM, so top-1 is equal and the
/// distribution barely moves (KL / relL2 bounds below). The arms must also differ bitwise, or the fused path was not what ran.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpGrNormInjectModelTests
{
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpGrNormInjectModelTests(ITestOutputHelper output) => _out = output;

    [SkippableTheory]
    [InlineData(17)]    // the first row count that takes the fused path
    [InlineData(40)]
    public void FusedPrefill_RunsAndMatchesUnfusedLogits(int T)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        int prior = VulkanQwen4ExpTransformerModel.GrNormInjectMinRows;
        try
        {
            using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(23), spvDir);
            var ids = VulkanQwen4ExpParityTests.Ids(T, rig.Config.VocabSize, seed: 2239);
            var pos = Enumerable.Range(0, T).ToArray();
            float[] Run(int minRows, out long reads)
            {
                VulkanQwen4ExpTransformerModel.GrNormInjectMinRows = minRows;
                rig.Vk.PoisonScratchForTest();   // a skipped stage must surface as NaN, not as the previous arm's values
                long r0 = rig.Vk.GrNormInjectReads;
                var r = Q4eRig.Row(rig.Vk.Forward(ids, pos, -1), 0);
                reads = rig.Vk.GrNormInjectReads - r0;
                return r;
            }
            var off = Run(0, out long offReads);
            var on = Run(17, out long onReads);
            var on2 = Run(17, out _);
            Assert.Equal(0, offReads);
            Assert.True(onReads > 0, "the fused norm + inject kernel never ran in the enabled arm");
            _out.WriteLine($"T={T}: fused reads {onReads} (layers {rig.Config.NumLayers})");

            var (rel, kl, top1) = VulkanQwen4ExpParityTests.Compare(off, on);
            _out.WriteLine($"T={T}: fused vs unfused relL2 {rel:E3} KL {kl:E3} top1 {top1}");
            Assert.True(top1, "fused path flipped the top-1 token");
            Assert.True(rel < RelBound && kl < KlBound, $"fused vs unfused logits drifted: relL2 {rel:E3}, KL {kl:E3}");
            Assert.True(rel > 0, "arms are bit-identical: the fused path did not change the arithmetic (inert switch)");
            for (int i = 0; i < on.Length; i++)   // the fused path is itself deterministic
                Assert.True(BitConverter.SingleToInt32Bits(on[i]) == BitConverter.SingleToInt32Bits(on2[i]), $"fused logit {i} differs between runs");
        }
        finally { VulkanQwen4ExpTransformerModel.GrNormInjectMinRows = prior; }
    }

    private const double RelBound = 0.02, KlBound = 1e-3;
}
