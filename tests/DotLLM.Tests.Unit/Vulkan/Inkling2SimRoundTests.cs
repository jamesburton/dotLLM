using DotLLM.Models.Architectures;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2122: the study-only in-place rounding kernel (<c>inkling2_simround</c>) that lets the F32 activation arm simulate "this one store is F16 / BF16". If it rounded differently from real storage the per-store
/// attribution would measure the instrument, so it is checked against .NET <see cref="Half"/> and the engine's BF16 routine over the #2075 rounding fixture, and the all-stores arm is compared with the real F16 arm in the study.
/// </summary>
public sealed class Inkling2SimRoundTests : IDisposable
{
    private readonly VulkanDevice? _dev;
    public Inkling2SimRoundTests() { if (Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") != "1" && VulkanDevice.IsAvailable()) _dev = VulkanDevice.Create(); }
    public void Dispose() => _dev?.Dispose();

    private float[] Round(uint fmt, float[] x)
    {
        var dev = _dev!;
        using var k = new OlalaKernel(dev, Inkling2VulkanTests.SpvDir(), "inkling2_simround", 1, 4, [fmt]);
        var b = dev.AllocateDeviceLocal(x.Length * 4L); dev.Upload(x, b);
        using (var sub = dev.CreateSubmitContext())
        {
            sub.Begin();
            KernelSupport.HostToComputeBarrier(sub.CommandBuffer);
            k.Record(sub.CommandBuffer, [b], [(uint)x.Length, 0u, 0u, 0u], (uint)((x.Length + 255) / 256), 1, 1);
            sub.SubmitAndWait();
        }
        var r = new float[x.Length]; dev.Download(b, r); b.Dispose();
        return r;
    }

    private static float[] Fixture() => Inkling2F16RoundingTests.Inputs().Select(BitConverter.UInt32BitsToSingle).ToArray();

    [SkippableFact]
    public void F16_MatchesNetHalf()
    {
        Skip.If(_dev is null, "No Vulkan device");
        var x = Fixture(); var y = Round(1, x);
        int bad = 0;
        for (int i = 0; i < x.Length; i++)
        {
            float want = (float)(Half)x[i];
            bool ok = float.IsNaN(x[i]) ? float.IsNaN(y[i]) : BitConverter.SingleToUInt32Bits(y[i]) == BitConverter.SingleToUInt32Bits(want);
            if (!ok) bad++;
        }
        Assert.Equal(0, bad);
    }

    [SkippableFact]
    public void Bf16_MatchesEngineRounding()
    {
        Skip.If(_dev is null, "No Vulkan device");
        var x = Fixture(); var y = Round(2, x);
        int bad = 0;
        for (int i = 0; i < x.Length; i++)
        {
            float want = BitConverter.Int32BitsToSingle(Inkling2ConvState.ToBf16(x[i]) << 16);
            bool ok = float.IsNaN(x[i]) ? float.IsNaN(y[i]) : BitConverter.SingleToUInt32Bits(y[i]) == BitConverter.SingleToUInt32Bits(want);
            if (!ok) bad++;
        }
        Assert.Equal(0, bad);
    }
}
