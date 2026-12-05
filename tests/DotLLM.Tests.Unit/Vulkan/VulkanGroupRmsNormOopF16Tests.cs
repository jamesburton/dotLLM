using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 V4: the F16 side-output twin of the out-of-place group RMSNorm. Its F32 output must be bit-identical to the F32-only kernel, and its F16 output
/// must be exactly <c>(Half)</c> of that F32 output (round to nearest even, F16 subnormals kept), because the F16-activation GEMM that reads it is only
/// bit-identical to the F32-activation GEMM when the producer rounds the way the GEMM's own staging cast does.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanGroupRmsNormOopF16Tests
{
    [SkippableTheory]
    [InlineData(1, 4, 2048)]
    [InlineData(160, 4, 512)]
    [InlineData(37, 3, 300)]     // groupDim not a multiple of the 256-thread workgroup
    public void F16Output_IsTheRoundedF32Output_AndF32IsUnchanged(int seqLen, int nGroup, int groupDim)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var k = GroupRmsNormOopF32Kernel.Create(device, spvDir);
        Assert.True(k.HasF16Output, "group_rmsnorm_oop_f32_h.spv did not load");
        int n = seqLen * nGroup * groupDim;
        var rng = new Random(0x2239 + n);
        float[] x = new float[n], w = new float[nGroup * groupDim];
        for (int i = 0; i < n; i++)
        {
            // Mixed magnitudes: most O(1), some tiny so the normalised value lands in the F16 subnormal range (< 6.1e-5), some exact ties.
            x[i] = (i % 97) switch { 0 => 1e-6f * (rng.NextSingle() - 0.5f), 1 => 3e-5f, _ => (rng.NextSingle() * 2 - 1) * (1 + i % 5) };
        }
        for (int i = 0; i < w.Length; i++) w[i] = 0.5f + rng.NextSingle();
        using var bx = device.Allocate((long)n * 4);
        using var bw = device.Allocate((long)w.Length * 4);
        using var o1 = device.Allocate((long)n * 4);
        using var o2 = device.Allocate((long)n * 4);
        using var oh = device.Allocate(((long)n * 2 + 3) & ~3L);
        device.Upload(x, bx);
        device.Upload(w, bw);
        using (var ctx = device.CreateSubmitContext())
        {
            ctx.Begin();
            k.Record(ctx.CommandBuffer, bx, bw, o1, seqLen, nGroup, groupDim, 1e-6f);
            k.RecordWithF16(ctx.CommandBuffer, bx, bw, o2, oh, seqLen, nGroup, groupDim, 1e-6f);
            ctx.SubmitAndWait();
        }
        float[] a = new float[n], b = new float[n];
        device.Download(o1, a);
        device.Download(o2, b);
        float[] hRaw = new float[(n + 1) / 2];
        device.Download(oh, hRaw);
        var h = System.Runtime.InteropServices.MemoryMarshal.Cast<float, ushort>(hRaw.AsSpan());
        int sub = 0;
        for (int i = 0; i < n; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(a[i]) == BitConverter.SingleToInt32Bits(b[i]), $"F32 output {i}: {a[i]:G9} vs {b[i]:G9}");
            ushort want = BitConverter.HalfToUInt16Bits((Half)a[i]);
            Assert.True(want == h[i], $"F16 output {i}: value {a[i]:G9} want 0x{want:X4} got 0x{h[i]:X4}");
            if ((want & 0x7C00) == 0 && (want & 0x3FF) != 0) sub++;
        }
        Assert.True(sub > 0, "no F16 subnormal was exercised");
    }
}
