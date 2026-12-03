using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// The <c>lora_delta_*_w16t</c> shaders store tmp as BF16 (#2110). With B = [1, 0] and A = [1] the delta is bf16(x0), so y equals the host
/// round-to-nearest-even of x0 bit for bit; a truncating store would differ on the tie / carry values (the control inside the test).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanLoraTmpBf16RoundingTests
{
    private static float Rne(float v)
    {
        if (float.IsNaN(v)) return v;
        uint u = BitConverter.SingleToUInt32Bits(v);
        if ((u & 0x7F800000u) == 0x7F800000u) return v;
        u += 0x7FFFu + ((u >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle(u & 0xFFFF0000u);
    }

    private static float Trunc(float v) => BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(v) & 0xFFFF0000u);

    [SkippableFact]
    public void W16tShaders_StoreRoundToNearestEvenBf16()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        Skip.IfNot(device.NumericFeatures.StorageBuffer16BitAccess, "device lacks storageBuffer16BitAccess");
        float[] v = [1f + 0.75f / 128f, 1f + 1f / 256f, 1f + 3f / 256f, 3.14159274f, -2.71828175f, 1e-3f, 12345.678f, 0.99999994f, -0.99999994f,
                     BitConverter.UInt32BitsToSingle(0x7F7FFFFFu), float.NaN];
        int n = v.Length;
        var x = new float[n * 2];
        for (int t = 0; t < n; t++) x[t * 2] = v[t];
        ushort[] b = [0x3C00, 0x0000];   // F16 [1, 0]
        ushort[] a = [0x3C00];           // F16 [1]
        var y0 = new float[n];
        using var kernel = LoraDeltaGemvFusedF32Kernel.Create(device, spvDir, fmt: 0, tmpBf16: true);
        using var bufX = device.Allocate((long)x.Length * sizeof(float));
        using var bufB = device.Allocate(8);
        using var bufA = device.Allocate(8);
        using var bufY = device.Allocate((long)n * sizeof(float));
        using var bufTmp = device.Allocate((long)n * sizeof(ushort) + 8);
        device.Upload(x, bufX);
        device.Upload(MemoryMarshal.AsBytes<ushort>(b), bufB);
        device.Upload(MemoryMarshal.AsBytes<ushort>(a), bufA);
        device.Upload(y0, bufY);
        kernel.Launch(bufX, bufB, bufA, bufY, bufTmp, seqLen: n, inputDim: 2, outputDim: 1, rank: 1);
        var got = new float[n];
        device.Download(bufY, got);
        int truncDiffers = 0;
        for (int t = 0; t < n; t++)
        {
            float want = Rne(v[t]);
            if (float.IsNaN(want)) { Assert.True(float.IsNaN(got[t]), "NaN must stay NaN"); continue; }
            Assert.Equal(BitConverter.SingleToUInt32Bits(want), BitConverter.SingleToUInt32Bits(got[t]));
            if (BitConverter.SingleToUInt32Bits(Trunc(v[t])) != BitConverter.SingleToUInt32Bits(want)) truncDiffers++;
        }
        Assert.True(truncDiffers >= 3, "the data must distinguish truncation from RNE");
    }
}
