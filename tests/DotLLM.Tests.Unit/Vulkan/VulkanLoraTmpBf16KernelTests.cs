using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2126 step 1: prove the Vulkan LoRA kernels really store the stage-1 <c>tmp</c> as BF16 (round to nearest even) when asked, rather than inferring it from a small KL. The fixture picks
/// <c>tmp</c> values whose low 16 float bits are in (0.55, 0.9) of a BF16 step, so round-to-nearest, truncation and F32 give three different deltas, and the assertion can fail
/// for an F32 tmp, a truncating shader, or a missing round. The fixture avoids exact ties, so it proves "rounds to nearest", not the tie-to-even rule (the shader implements it; a tie case would be needed to pin it).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanLoraTmpBf16KernelTests
{
    private static float Bf16Rne(float v)
    {
        uint bits = BitConverter.SingleToUInt32Bits(v);
        return BitConverter.UInt32BitsToSingle(((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16) << 16);
    }

    private static float Bf16Trunc(float v) => BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(v) & 0xFFFF0000u);

    [SkippableFact]
    public void Bf16Tmp_IsRoundedToNearest_F32Tmp_IsNot()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int seqLen = 3, inputDim = 5120, outputDim = 130, rank = 1;
        Half[] b = new Half[rank * inputDim];
        Half[] a = new Half[outputDim * rank];
        float[] x = new float[seqLen * inputDim];
        var tmpRef = new float[seqLen];

        for (int seed = 1; ; seed++)
        {
            if (seed > 5000) throw new InvalidOperationException("no fixture seed found");
            var rng = new Random(seed);
            for (int i = 0; i < b.Length; i++) b[i] = (Half)(float)((rng.NextDouble() * 2 - 1) * 0.05);
            for (int i = 0; i < a.Length; i++) a[i] = (Half)(float)(rng.NextDouble() * 2 - 1);
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
            bool ok = true;
            for (int t = 0; t < seqLen && ok; t++)
            {
                double acc = 0;
                for (int k = 0; k < inputDim; k++) acc += (double)(float)b[k] * x[t * inputDim + k];
                tmpRef[t] = (float)acc;
                double f = (BitConverter.SingleToUInt32Bits(tmpRef[t]) & 0xFFFFu) / 65536.0;
                ok = f is > 0.55 and < 0.9 && Bf16Rne(tmpRef[t]) != Bf16Trunc(tmpRef[t]);
            }
            if (ok) break;
        }

        float[] Run(bool tmpBf16)
        {
            using var device = VulkanDevice.Create();
            using var kernel = LoraDeltaGemvFusedF32Kernel.Create(device, spvDir, fmt: 0, tmpBf16: tmpBf16);
            using var bufX = device.Allocate((long)x.Length * sizeof(float));
            using var bufB = device.Allocate((long)b.Length * sizeof(ushort));
            using var bufA = device.Allocate((long)a.Length * sizeof(ushort));
            using var bufY = device.Allocate((long)seqLen * outputDim * sizeof(float));
            using var bufTmp = device.Allocate((long)seqLen * rank * (tmpBf16 ? sizeof(ushort) : sizeof(float)));
            device.Upload(x, bufX);
            device.Upload(MemoryMarshal.AsBytes<Half>(b), bufB);
            device.Upload(MemoryMarshal.AsBytes<Half>(a), bufA);
            device.Upload(new float[seqLen * outputDim], bufY);
            kernel.Launch(bufX, bufB, bufA, bufY, bufTmp, seqLen, inputDim, outputDim, rank);
            var y = new float[seqLen * outputDim];
            device.Download(bufY, y);
            return y;
        }

        float[] yBf = Run(true), yF32 = Run(false);
        double worstGap = 1;
        for (int t = 0; t < seqLen; t++)
            for (int m = 0; m < outputDim; m++)
            {
                double af = (float)a[m];
                if (Math.Abs(af) < 0.05) continue;   // a tiny A factor makes the relative checks meaningless
                double rne = af * Bf16Rne(tmpRef[t]), trunc = af * Bf16Trunc(tmpRef[t]), exact = af * tmpRef[t];
                double scale = Math.Abs(rne - trunc);   // one BF16 step of this output
                Assert.True(Math.Abs(yBf[t * outputDim + m] - rne) < 0.05 * scale, $"BF16-tmp kernel [{t},{m}] = {yBf[t * outputDim + m]}, RNE {rne}, truncated {trunc}, exact {exact}");
                Assert.True(Math.Abs(yF32[t * outputDim + m] - exact) < 0.05 * scale, $"F32-tmp kernel [{t},{m}] = {yF32[t * outputDim + m]}, exact {exact}");
                worstGap = Math.Min(worstGap, Math.Abs(yBf[t * outputDim + m] - yF32[t * outputDim + m]) / scale);
            }
        Assert.True(worstGap > 0.05, $"BF16 and F32 tmp must differ by a visible fraction of a BF16 step (worst {worstGap})");
    }
}
