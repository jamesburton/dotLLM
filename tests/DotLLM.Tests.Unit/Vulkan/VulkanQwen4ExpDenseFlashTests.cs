using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 P1 / #2254: the dense causal QSA flash kernel (<c>qsa_dense_flash_{f16kv,q8kv}</c>) against a double-precision CPU reference over the SAME stored
/// K/V values (F16-rounded or Q8_0-dequantised; exact F32 Q), and against the existing F16 gather kernel (the path it replaces). Released geometry (16 query
/// heads over 2 KV heads, head_dim 256), ragged query tiles, a second chunk (<c>firstPos &gt; 0</c>, so the causal offset matters), x16-amplitude scores
/// (where a plain f16 QK^T breaks on hd256) and a late dominant key (a key in a later tile far above every earlier score, which exercises the O rescale).
/// The bound per (query, head) is a relative L2 error that grows with sqrt(keys / 1024): the f16-input error of the P.V sum.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpDenseFlashTests
{
    private const int Heads = 16, KvHeads = 2, HeadDim = 256;
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpDenseFlashTests(ITestOutputHelper output) => _out = output;

    private static float[] Rand(Random rng, long n, float scale)
    {
        var a = new float[n];
        for (long i = 0; i < n; i++) a[i] = scale * (float)(rng.NextDouble() * 2 - 1);
        return a;
    }

    private static uint[] PackHalves(float[] x)
    {
        var w = new uint[x.Length / 2];
        for (int i = 0; i < w.Length; i++)
            w[i] = BitConverter.HalfToUInt16Bits((Half)x[2 * i]) | ((uint)BitConverter.HalfToUInt16Bits((Half)x[2 * i + 1]) << 16);
        return w;
    }

    /// <summary>Q8_0 blocks as <c>convert_f32_to_q8_0_kv_range</c> writes them ([f32 scale][32 x int8], scale = amax/127, round half to even); <paramref name="deq"/> gets the stored values.</summary>
    internal static uint[] PackQ8(float[] x, float[] deq)
    {
        int blocks = x.Length / 32;
        var w = new uint[blocks * 9];
        for (int b = 0; b < blocks; b++)
        {
            float amax = 0; for (int i = 0; i < 32; i++) amax = Math.Max(amax, Math.Abs(x[b * 32 + i]));
            float d = amax / 127f, id = d != 0 ? 1f / d : 0f;
            w[b * 9] = BitConverter.SingleToUInt32Bits(d);
            for (int i = 0; i < 32; i++)
            {
                int qv = Math.Clamp((int)MathF.Round(x[b * 32 + i] * id, MidpointRounding.ToEven), -127, 127);
                w[b * 9 + 1 + i / 4] |= ((uint)qv & 0xFF) << (8 * (i % 4));
                deq[b * 32 + i] = qv * d;
            }
        }
        return w;
    }

    private static void Run(VulkanDevice d, Action<nint> record)
    {
        using var ctx = d.CreateSubmitContext();
        ctx.Begin();
        KernelSupport.HostToComputeBarrier(ctx.CommandBuffer);
        record(ctx.CommandBuffer);
        KernelSupport.ComputeToHostBarrier(ctx.CommandBuffer);
        ctx.SubmitAndWait();
    }

    private static double[] Reference(float[] q, float[] k, float[] v, int T, int first)
    {
        int kvStride = KvHeads * HeadDim, group = Heads / KvHeads;
        var o = new double[T * Heads * HeadDim];
        double scale = 1.0 / Math.Sqrt(HeadDim);
        Parallel.For(0, T * Heads, rh =>
        {
            int r = rh / Heads, h = rh % Heads, hk = h / group, n = first + r + 1;
            var s = new double[n];
            double mx = double.NegativeInfinity;
            for (int j = 0; j < n; j++)
            {
                double acc = 0;
                for (int d = 0; d < HeadDim; d++) acc += (double)q[(r * Heads + h) * HeadDim + d] * k[(long)j * kvStride + hk * HeadDim + d];
                s[j] = acc * scale; mx = Math.Max(mx, s[j]);
            }
            double sum = 0;
            for (int j = 0; j < n; j++) { s[j] = Math.Exp(s[j] - mx); sum += s[j]; }
            for (int d = 0; d < HeadDim; d++)
            {
                double acc = 0;
                for (int j = 0; j < n; j++) acc += s[j] * v[(long)j * kvStride + hk * HeadDim + d];
                o[(r * Heads + h) * HeadDim + d] = acc / sum;
            }
        });
        return o;
    }

    private static double Tolerance(int keys) => 2.5e-3 * Math.Max(1.0, Math.Sqrt(keys / 1024.0));

    /// <summary>Worst (relL2 / tolerance) over (query, head), plus the worst raw relL2.</summary>
    private static (double ratio, double worst) Compare(double[] reference, float[] got, int T, int first)
    {
        double ratio = 0, worst = 0;
        for (int r = 0; r < T; r++)
            for (int h = 0; h < Heads; h++)
            {
                double n = 0, den = 0;
                for (int d = 0; d < HeadDim; d++)
                {
                    int i = (r * Heads + h) * HeadDim + d;
                    double e = reference[i] - got[i]; n += e * e; den += reference[i] * reference[i];
                }
                double rel = Math.Sqrt(n / Math.Max(den, 1e-30));
                if (double.IsNaN(rel)) rel = double.PositiveInfinity;
                worst = Math.Max(worst, rel);
                ratio = Math.Max(ratio, rel / Tolerance(first + r + 1));
            }
        return (ratio, worst);
    }

    public enum Shape { Plain, LargeAmplitude, LateDominantKey }

    [SkippableTheory]
    [InlineData("f16", 0, 200, Shape.Plain, 1)]
    [InlineData("f16", 300, 130, Shape.Plain, 1)]            // second chunk: causal offset
    [InlineData("f16", 0, 256, Shape.LateDominantKey, 1)]    // O rescale across tiles
    [InlineData("f16", 1500, 548, Shape.Plain, 1)]           // up to the dense limit (2048 keys)
    [InlineData("q8_0", 0, 200, Shape.Plain, 1)]
    [InlineData("q8_0", 300, 130, Shape.Plain, 1)]
    [InlineData("q8_0", 0, 256, Shape.LateDominantKey, 1)]
    [InlineData("f16", 0, 512, Shape.LargeAmplitude, 1)]     // hd256 score magnitudes, plain f16 QK^T
    [InlineData("f16", 0, 512, Shape.LargeAmplitude, 2)]     // hi/lo split variant at hd256 score magnitudes
    [InlineData("f16", 300, 130, Shape.Plain, 2)]
    [InlineData("f16", 0, 256, Shape.LateDominantKey, 4)]    // 32-key tiles
    [InlineData("q8_0", 300, 130, Shape.Plain, 2)]
    public void DenseFlash_MatchesTheDoubleReference(string format, int first, int T, Shape shape, int variant)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var k = Qwen4ExpQsaKernels.Create(device, spvDir);
        var storage = format == "q8_0" ? VulkanKvStorage.Q8_0 : VulkanKvStorage.F16;
        Skip.IfNot(k.DenseFlashSupported(storage), "dense flash kernel not available (needs cooperative matrices and subgroup size 64)");
        var (q, kStored, vStored, kBytes, vBytes) = MakeInputs(first, T, shape, storage, 2239 + first + T + (int)shape);
        int tokens = first + T;
        using var bQ = device.AllocateDeviceLocal(q.Length * 4L);
        using var bK = device.AllocateDeviceLocal(kBytes.Length * 4L);
        using var bV = device.AllocateDeviceLocal(vBytes.Length * 4L);
        using var bO = device.AllocateDeviceLocal((long)T * Heads * HeadDim * 4);
        device.Upload(q, bQ);
        device.Upload(MemoryMarshal.AsBytes<uint>(kBytes), bK);
        device.Upload(MemoryMarshal.AsBytes<uint>(vBytes), bV);
        long before = k.DenseFlashDispatches;
        Run(device, cmd => k.RecordDenseFlash(cmd, bQ, bK, bV, bO, 0, T, first, Heads, KvHeads, HeadDim, storage, variant));
        Assert.Equal(before + 1, k.DenseFlashDispatches);
        var got = new float[T * Heads * HeadDim];
        device.Download(bO, got);
        var reference = Reference(q, kStored, vStored, T, first);
        var (ratio, worst) = Compare(reference, got, T, first);
        _out.WriteLine($"{format} variant {variant} first {first} T {T} {shape}: worst relL2 {worst:E2}, worst relL2 / bound {ratio:F3} (bound {Tolerance(first + 1):E1}..{Tolerance(tokens):E1})");
        Assert.True(reference.Any(x => Math.Abs(x) > 1e-3), "control: the reference is all ~0, the comparison proves nothing");
        // The default variant feeds Q to the matrix cores as plain f16 (llama.cpp's form; KL-equivalent on the real model, see the PR): its QK^T input error
        // is relative to |q||k|, 64x larger in the x16 / x4 amplitude case, so that case gets sqrt(64) = 8x the bound. The hi/lo split variant (2) must
        // meet the unscaled bound there: the two together show what the split buys.
        double allowed = shape == Shape.LargeAmplitude && variant != 2 ? 8.0 : 1.0;
        Assert.True(ratio < allowed, $"dense flash diverges from the double reference: worst relL2 {worst:E2} ({ratio:F2} x the bound, allowed {allowed})");
    }

    /// <summary>
    /// #2246 / #2254: the Q8_0 read path rounds <c>q * d</c> to F16 to nearest-even (a plain <c>f16vec4()</c> truncates toward zero on gfx1151). The F16 and Q8_0 variants
    /// share one kernel body, so feeding the F16 variant the host-rounded <c>(Half)(q * d)</c> values must give a BIT-IDENTICAL output. Control: on this data truncation and RNE
    /// differ for a large share of the values, so a truncating dequantise cannot pass.
    /// </summary>
    [SkippableTheory]
    [InlineData(0, 200, 1)]
    [InlineData(300, 130, 1)]
    [InlineData(0, 128, 2)]
    public void DenseFlash_Q8ReadPathIsBitIdenticalToHostRoundedF16(int first, int T, int variant)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var k = Qwen4ExpQsaKernels.Create(device, spvDir);
        Skip.IfNot(k.DenseFlashSupported(VulkanKvStorage.Q8_0) && k.DenseFlashSupported(VulkanKvStorage.F16), "dense flash kernel not available");
        var (q, kDeq, vDeq, kQ8, vQ8) = MakeInputs(first, T, Shape.Plain, VulkanKvStorage.Q8_0, 2246 + first + T);
        int truncDiffers = 0;
        foreach (float x in kDeq)
            if (BitConverter.HalfToUInt16Bits((Half)x) != BitConverter.HalfToUInt16Bits(TruncateToHalf(x))) truncDiffers++;
        _out.WriteLine($"control: truncation differs from RNE on {truncDiffers} of {kDeq.Length} dequantised K values");
        Assert.True(truncDiffers > kDeq.Length / 4, "control: truncation and RNE barely differ on this data, so the test could not tell them apart");
        var kF16 = PackHalves(kDeq); var vF16 = PackHalves(vDeq);   // (Half)(q * d): host RNE
        using var bQ = device.AllocateDeviceLocal(q.Length * 4L);
        using var bK8 = device.AllocateDeviceLocal(kQ8.Length * 4L); using var bV8 = device.AllocateDeviceLocal(vQ8.Length * 4L);
        using var bK16 = device.AllocateDeviceLocal(kF16.Length * 4L); using var bV16 = device.AllocateDeviceLocal(vF16.Length * 4L);
        using var bO8 = device.AllocateDeviceLocal((long)T * Heads * HeadDim * 4); using var bO16 = device.AllocateDeviceLocal((long)T * Heads * HeadDim * 4);
        device.Upload(q, bQ);
        device.Upload(MemoryMarshal.AsBytes<uint>(kQ8), bK8); device.Upload(MemoryMarshal.AsBytes<uint>(vQ8), bV8);
        device.Upload(MemoryMarshal.AsBytes<uint>(kF16), bK16); device.Upload(MemoryMarshal.AsBytes<uint>(vF16), bV16);
        Run(device, cmd => k.RecordDenseFlash(cmd, bQ, bK8, bV8, bO8, 0, T, first, Heads, KvHeads, HeadDim, VulkanKvStorage.Q8_0, variant));
        Run(device, cmd => k.RecordDenseFlash(cmd, bQ, bK16, bV16, bO16, 0, T, first, Heads, KvHeads, HeadDim, VulkanKvStorage.F16, variant));
        var o8 = new float[T * Heads * HeadDim]; var o16 = new float[o8.Length];
        device.Download(bO8, o8); device.Download(bO16, o16);
        int mismatches = 0;
        for (int i = 0; i < o8.Length; i++) if (BitConverter.SingleToUInt32Bits(o8[i]) != BitConverter.SingleToUInt32Bits(o16[i])) mismatches++;
        Assert.True(o8.Any(x => Math.Abs(x) > 1e-3), "control: the output is all ~0");
        Assert.True(mismatches == 0, $"Q8_0 variant differs from the host-rounded F16 variant in {mismatches} of {o8.Length} outputs (the dequantise does not round to nearest even)");
    }

    /// <summary>F32 -> F16 rounding toward zero (what a plain GLSL <c>float16_t()</c> does on gfx1151): the F16 neighbour on the zero side.</summary>
    private static Half TruncateToHalf(float x)
    {
        Half h = (Half)x;
        if (Math.Abs((float)h) > Math.Abs(x)) h = x > 0 ? Half.BitDecrement(h) : Half.BitIncrement(h);
        return h;
    }

    /// <summary>The dense kernel against the existing F16 gather kernel (the path it replaces below the budget), on identical device inputs.</summary>
    [SkippableTheory]
    [InlineData(0, 300)]
    [InlineData(700, 200)]
    public void DenseFlash_TracksTheGatherKernel(int first, int T)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var k = Qwen4ExpQsaKernels.Create(device, spvDir);
        Skip.IfNot(k.DenseFlashSupported(VulkanKvStorage.F16) && k.F16Supported, "dense flash / F16 gather not available");
        const int blockSize = 4, budget = 512;   // the released QSA geometry: every query below 2051 tokens is dense
        var (q, kStored, _, kBytes, vBytes) = MakeInputs(first, T, Shape.Plain, VulkanKvStorage.F16, 77 + first);
        using var bQ = device.AllocateDeviceLocal(q.Length * 4L);
        using var bK = device.AllocateDeviceLocal(kBytes.Length * 4L);
        using var bV = device.AllocateDeviceLocal(vBytes.Length * 4L);
        using var bSel = device.AllocateDeviceLocal((long)T * budget * 4);
        int splits = 4;
        using var bPart = device.AllocateDeviceLocal((long)T * Heads * splits * HeadDim * 4);
        using var bMs = device.AllocateDeviceLocal((long)T * Heads * splits * 2 * 4);
        using var bG = device.AllocateDeviceLocal((long)T * Heads * HeadDim * 4);
        using var bD = device.AllocateDeviceLocal((long)T * Heads * HeadDim * 4);
        device.Upload(q, bQ);
        device.Upload(MemoryMarshal.AsBytes<uint>(kBytes), bK);
        device.Upload(MemoryMarshal.AsBytes<uint>(vBytes), bV);
        Run(device, cmd => k.RecordAttention(cmd, bQ, bK, bV, bSel, bPart, bMs, bG, 0, T, first, Heads, KvHeads, HeadDim, blockSize, budget, splits, VulkanKvStorage.F16));
        Run(device, cmd => k.RecordDenseFlash(cmd, bQ, bK, bV, bD, 0, T, first, Heads, KvHeads, HeadDim, VulkanKvStorage.F16));
        var g = new float[T * Heads * HeadDim]; var dd = new float[g.Length];
        device.Download(bG, g); device.Download(bD, dd);
        var (ratio, worst) = Compare(g.Select(x => (double)x).ToArray(), dd, T, first);
        _out.WriteLine($"dense flash vs F16 gather, first {first} T {T}: worst relL2 {worst:E2} ({ratio:F3} x the bound)");
        Assert.True(ratio < 1.0, $"dense flash diverges from the gather kernel: {worst:E2}");
        Assert.True(kStored.Length > 0);
    }

    /// <summary>Diagnostic: driver-reported VGPR / LDS / scratch of each dense flash variant (VK_AMD_shader_info).</summary>
    [SkippableFact]
    public void DenseFlash_ShaderStatistics()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasShaderInfoAmd, "VK_AMD_shader_info not available");
        using var k = Qwen4ExpQsaKernels.Create(device, spvDir);
        foreach (var n in Qwen4ExpQsaKernels.DenseFlashShaders)
        {
            nint p = k.OptionalPipelineHandle(n);
            if (p == 0) { _out.WriteLine($"| {n} | absent |"); continue; }
            var s = device.GetShaderStatisticsAmd(p);
            _out.WriteLine($"| {n} | VGPR {s.resourceUsage.numUsedVgprs} | SGPR {s.resourceUsage.numUsedSgprs} | LDS {s.resourceUsage.ldsUsageSizeInBytes} | scratch {s.resourceUsage.scratchMemUsageInBytes} |");
        }
    }

    private static (float[] q, float[] kStored, float[] vStored, uint[] kBytes, uint[] vBytes) MakeInputs(int first, int T, Shape shape, VulkanKvStorage storage, int seed)
    {
        var rng = new Random(seed);
        int tokens = first + T, kvStride = KvHeads * HeadDim;
        float qScale = shape == Shape.LargeAmplitude ? 16f : 1f, kScale = shape == Shape.LargeAmplitude ? 4f : 1f;
        var q = Rand(rng, (long)T * Heads * HeadDim, qScale);
        var kk = Rand(rng, (long)tokens * kvStride, kScale);
        var vv = Rand(rng, (long)tokens * kvStride, 2f);
        if (shape == Shape.LateDominantKey)
        {
            // Every query shares a direction u; one key at position 150 (tile 9 of 16-key tiles) is 6u: its score is ~+30 nats above every earlier key,
            // so each row's running max jumps long after the first tiles and the accumulated O must be rescaled (skipping it leaves the early tiles' mass).
            var u = Rand(rng, HeadDim, 1f);
            for (int r = 0; r < T; r++)
                for (int h = 0; h < Heads; h++)
                    for (int d = 0; d < HeadDim; d++) q[(r * Heads + h) * HeadDim + d] = 0.3f * q[(r * Heads + h) * HeadDim + d] + u[d];
            const int spike = 150;
            for (int hk = 0; hk < KvHeads; hk++)
                for (int d = 0; d < HeadDim; d++) kk[(long)spike * kvStride + hk * HeadDim + d] = 6f * u[d];
        }
        float[] kS = new float[kk.Length], vS = new float[vv.Length];
        uint[] kB, vB;
        if (storage == VulkanKvStorage.Q8_0) { kB = PackQ8(kk, kS); vB = PackQ8(vv, vS); }
        else
        {
            for (int i = 0; i < kk.Length; i++) { kS[i] = (float)(Half)kk[i]; vS[i] = (float)(Half)vv[i]; }
            kB = PackHalves(kk); vB = PackHalves(vv);
        }
        return (q, kS, vS, kB, vB);
    }
}
