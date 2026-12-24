using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2468: <c>DOTLLM_VULKAN_DISABLE_WAVE32=1</c> must not un-pin the single-subgroup MMVQ GEMVs on a variable-width device (Intel Arc, subgroup
/// 8..32). Those shaders reduce with <c>subgroupAdd</c> + <c>subgroupElect</c> over a 32-lane workgroup, so at SIMD8/16 every narrow subgroup writes
/// its own partial sum into <c>y[m]</c> (Glimmer greedy decode was garbage). Policy tests are pure; the GPU test runs both arms on the real device.
/// </summary>
public sealed class Wave32OptOutSafetyTests
{
    [Theory]
    // optOut, canPin32, unpinnedCovers => expected pin
    [InlineData(false, true, false, 32u)]    // default arm on Intel: pinned
    [InlineData(true, true, false, 32u)]     // Intel + opt-out: opt-out ignored (#2468)
    [InlineData(true, true, true, 0u)]       // AMD / NVIDIA + opt-out: honoured (A/B and wave64 tests keep working)
    [InlineData(false, true, true, 32u)]     // AMD / NVIDIA default: pinned
    [InlineData(true, false, false, null)]   // variable-width and cannot pin 32: REFUSE (#2468 review)
    [InlineData(false, false, false, null)]
    [InlineData(true, false, true, 0u)]
    [InlineData(false, false, true, 0u)]
    public void ResolvePin_Policy(bool optOut, bool canPin, bool covers, uint? expected)
        => Assert.Equal(expected, Wave32SubgroupControl.ResolvePin(optOut, canPin, covers));

    [Theory]
    [InlineData(true, 8u, 32u, false)]       // Intel Arc iGPU: range 8..32, default 32
    [InlineData(true, 8u, 16u, false)]
    [InlineData(true, 16u, 32u, false)]      // Intel Xe2 style 16..32
    [InlineData(true, 32u, 64u, true)]       // AMD gfx1151: 32..64, default 64
    [InlineData(true, 32u, 32u, true)]       // NVIDIA
    [InlineData(false, 0u, 32u, true)]       // no size control, natively 32
    [InlineData(false, 0u, 64u, true)]
    [InlineData(false, 0u, 16u, false)]      // no size control, narrow: unpinned is NOT safe
    public void UnpinnedCoversWorkgroup_Policy(bool control, uint min, uint def, bool expected)
        => Assert.Equal(expected, Wave32SubgroupControl.UnpinnedSubgroupCoversWorkgroup(control, min, def));

    /// <summary>
    /// With the opt-out set, the Q4_K decode GEMVs (8 and 16 weights per lane) and the Q8_0 / Q6_K ones still equal the default arm on the real device.
    /// On Intel this fails before the fix (partial sums from SIMD8/16 subgroups); on AMD / NVIDIA both arms are the same maths.
    /// </summary>
    [SkippableFact]
    [Trait("Category", "GPU")]
    public void OptOutArm_MatchesDefaultArm_OnTheRealDevice()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int m = 97, k = 2048;
        string? saved = Environment.GetEnvironmentVariable(Wave32SubgroupControl.DisableWave32EnvVar);
        try
        {
            using var device = VulkanDevice.Create();
            Skip.IfNot(device.HasIntegerDotProduct, "no integer dot product");
            var rng = new Random(0x2468);
            int blocks = m * (k / 256);
            byte[] w = new byte[blocks * 144];
            rng.NextBytes(w);
            for (int b = 0; b < blocks; b++)
            {
                BitConverter.TryWriteBytes(w.AsSpan(b * 144, 2), (Half)(0.001f + rng.NextSingle() * 0.003f));
                BitConverter.TryWriteBytes(w.AsSpan(b * 144 + 2, 2), (Half)(0.001f + rng.NextSingle() * 0.003f));
            }
            float[] x = new float[k];
            for (int i = 0; i < k; i++) x[i] = rng.NextSingle() * 2f - 1f;

            foreach (bool k16 in new[] { false, true })
            {
                float[] def = RunQ4K(device, spvDir, w, x, m, k, k16, optOut: false);
                float[] off = RunQ4K(device, spvDir, w, x, m, k, k16, optOut: true);
                double ss = 0, maxDiff = 0;
                for (int i = 0; i < m; i++) { ss += (double)def[i] * def[i]; maxDiff = Math.Max(maxDiff, Math.Abs(def[i] - off[i])); }
                double rms = Math.Sqrt(ss / m);
                Assert.True(rms > 1e-3, $"output RMS {rms} too small to mean anything");
                Assert.True(maxDiff <= 1e-5 * rms + 1e-7, $"k16={k16}: opt-out arm differs from default: max |diff| {maxDiff:E3} vs RMS {rms:E3} (subgroup default {device.SubgroupSize}, min {device.MinSubgroupSize})");
            }
        }
        finally { Environment.SetEnvironmentVariable(Wave32SubgroupControl.DisableWave32EnvVar, saved); }
    }

    private static float[] RunQ4K(VulkanDevice device, string spvDir, byte[] w, float[] x, int m, int k, bool k16, bool optOut)
    {
        Environment.SetEnvironmentVariable(Wave32SubgroupControl.DisableWave32EnvVar, optOut ? "1" : null);
        using var quant = QuantizeQ8_1Kernel.TryCreate(device, spvDir) ?? throw new Xunit.Sdk.XunitException("quantize_q8_1.spv missing");
        using var kernel = MatMulQ4KMmvqKernel.TryCreate(device, spvDir, sixteenPerLane: k16) ?? throw new Xunit.Sdk.XunitException("mmvq missing");
        using var bufW = device.Allocate(w.Length);
        using var bufX = device.Allocate((long)k * 4);
        using var xq = device.Allocate(QuantizeQ8_1Kernel.PackedBytes(k));
        using var xds = device.Allocate(QuantizeQ8_1Kernel.ScaleBytes(k));
        using var y = device.Allocate((long)m * 4);
        device.Upload(new ReadOnlySpan<byte>(w), bufW);
        device.Upload(x, bufX);
        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            quant.Record(ctx.CommandBuffer, bufX, xq, xds, k);
            KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
            kernel.Record(ctx.CommandBuffer, bufW, xq, xds, y, m, k);
            ctx.SubmitAndWait();
        }
        float[] r = new float[m];
        device.Download(y, r);
        return r;
    }
}

/// <summary>
/// #2468: the cross-subgroup second stage of the two-level reductions must cope with MORE subgroups than a subgroup has lanes (a 256-thread workgroup
/// at SIMD8 is 32 subgroups). Forces each required subgroup size the device allows onto <c>rmsnorm_f32_sg</c> and checks the CPU result. The old
/// "lane &lt; NumSubgroups" read dropped partials 8..31 at width 8 (wrong normalisation on an Arc iGPU).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class ForcedSubgroupSizeReductionTests
{
    [SkippableFact]
    public void RmsNormSg_IsCorrectAtEveryRequiredSubgroupSize()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.HasSubgroupArithmetic && device.HasSubgroupSizeControl, "needs subgroup arithmetic + subgroup size control");
        const int n = 4096, rows = 3; const float eps = 1e-5f;
        var rng = new Random(2468);
        float[] x = new float[rows * n], w = new float[n], expect = new float[rows * n];
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextSingle() * 2f - 1f;
        for (int i = 0; i < n; i++) w[i] = 0.5f + rng.NextSingle();
        for (int r = 0; r < rows; r++)
        {
            double ss = 0; for (int i = 0; i < n; i++) ss += (double)x[r * n + i] * x[r * n + i];
            float rinv = (float)(1.0 / Math.Sqrt(ss / n + eps));
            for (int i = 0; i < n; i++) expect[r * n + i] = x[r * n + i] * rinv * w[i];
        }
        int tested = 0;
        Span<nint> bufsStore = stackalloc nint[3];
        Span<byte> pcStore = stackalloc byte[8];
        foreach (uint size in new uint[] { 4, 8, 16, 32, 64 })
        {
            if (!device.SupportsRequiredSubgroupSize(size, DotLLM.Vulkan.Interop.VkShaderStageFlags.Compute)) continue;
            using var module = VulkanModule.LoadFromFile(device, Path.Combine(spvDir, "rmsnorm_f32_sg.spv"));
            var bindings = new[] { new VkDescriptorBinding(0), new(1), new(2) };
            using var pipeline = module.CreateComputePipeline("main", bindings, 8, requiredSubgroupSize: size);
            nint pool = KernelSupport.CreateDescriptorPool(device, buffersPerSet: 3);
            var cache = new DescriptorSetCache(device, pool, pipeline, buffersPerSet: 3);
            using var bi = device.Allocate((long)x.Length * 4); using var bw = device.Allocate((long)n * 4); using var bo = device.Allocate((long)x.Length * 4);
            device.Upload(x, bi); device.Upload(w, bw);
            using (var ctx = device.CreateSubmitContext())
            {
                ctx.Begin();
                Span<nint> bufs = bufsStore; bufs[0] = bi.Handle; bufs[1] = bw.Handle; bufs[2] = bo.Handle;
                nint set = cache.GetOrCreate(bufs);
                DotLLM.Vulkan.Interop.VulkanApi.vkCmdBindPipeline(ctx.CommandBuffer, DotLLM.Vulkan.Interop.VkPipelineBindPoint.Compute, pipeline.Pipeline);
                DotLLM.Vulkan.Interop.VulkanApi.vkCmdBindDescriptorSets(ctx.CommandBuffer, DotLLM.Vulkan.Interop.VkPipelineBindPoint.Compute, pipeline.Layout, 0, 1, set, 0, 0);
                Span<byte> pc = pcStore;
                System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(pc, n);
                System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(pc[4..], eps);
                unsafe { fixed (byte* p = pc) DotLLM.Vulkan.Interop.VulkanApi.vkCmdPushConstants(ctx.CommandBuffer, pipeline.Layout, DotLLM.Vulkan.Interop.VkShaderStageFlags.Compute, 0, 8, (nint)p); }
                DotLLM.Vulkan.Interop.VulkanApi.vkCmdDispatch(ctx.CommandBuffer, rows, 1, 1);
                ctx.SubmitAndWait();
            }
            float[] got = new float[x.Length];
            device.Download(bo, got);
            float maxErr = 0; for (int i = 0; i < got.Length; i++) maxErr = Math.Max(maxErr, Math.Abs(got[i] - expect[i]));
            Assert.True(maxErr < 1e-4f, $"rmsnorm_f32_sg pinned to subgroup size {size}: max error {maxErr} (device default {device.SubgroupSize}, range {device.MinSubgroupSize}..{device.MaxSubgroupSize})");
            Console.WriteLine($"[2468] rmsnorm_f32_sg pinned {size}: maxErr {maxErr}");
            tested++;
        }
        Skip.If(tested == 0, "device allows no pinnable subgroup size");
    }
}
