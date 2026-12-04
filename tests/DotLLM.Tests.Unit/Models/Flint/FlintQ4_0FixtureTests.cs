using DotLLM.Core.Configuration;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Flint;

/// <summary>
/// CPU guard (no GPU) for the Q4_0 routed banks the Vulkan fast-arm LoRA tests use (#2143): the synthetic ggml block_q4_0 encoder round-trips within half a step (one step where ggml's asymmetric code range clips)
/// through the engine's own dequant, and the Q4_0 Flint fixture loads, forwards and is visibly moved by the expert adapter those tests apply (so their CPU hook is live).
/// </summary>
public sealed class FlintQ4_0FixtureTests
{
    [Fact]
    public unsafe void EncodeQ4_0_RoundTripsWithinHalfAStep_ThroughTheEngineDequant()
    {
        var rng = new Random(2143);
        var data = new float[32 * 9];
        for (int i = 0; i < data.Length; i++) data[i] = (float)(rng.NextDouble() * 4 - 2);
        data[40] = -3.5f;   // a block whose largest-magnitude value is negative (d > 0)
        byte[] bytes = SyntheticFlintGguf.EncodeQ4_0(data);
        Assert.Equal(data.Length / 32 * QuantFormat.Q4_0BlockBytes, bytes.Length);
        var deq = new float[data.Length];
        fixed (byte* p = bytes) DotLLM.Cpu.Kernels.Dequantize.ToFloat32((nint)p, data.Length, QuantizationType.Q4_0, deq);
        for (int b = 0; b < data.Length / 32; b++)
        {
            float d = MathF.Abs((float)BitConverter.ToHalf(bytes, b * QuantFormat.Q4_0BlockBytes));
            Assert.True(d > 0);
            for (int j = 0; j < 32; j++)
            {
                int i = b * 32 + j;
                // ggml's Q4_0 is asymmetric: d = (signed largest-magnitude value) / -8, so the codes span [-8d, 7d] and a value past 7d on the other side clips by up to one step.
                bool clipped = data[i] * MathF.Sign((float)BitConverter.ToHalf(bytes, b * QuantFormat.Q4_0BlockBytes)) > 7 * d;
                float bound = (clipped ? 1.0f : 0.5f) * d + 1e-3f * MathF.Abs(data[i]) + 1e-6f;
                Assert.True(MathF.Abs(deq[i] - data[i]) <= bound, $"element {i}: {data[i]} -> {deq[i]} (d {d}, clipped {clipped})");
            }
        }
    }

    [Fact]
    public void Q4_0FlintFixture_Forwards_AndTheExpertAdapterMovesIt()
    {
        using var fx = new FlintVulkanParityTests.Fixture(VulkanTransformerModelMoeFastArmLoraTests.Opts(QuantizationType.Q4_0));
        int[] ids = FlintVulkanParityTests.Ids(VulkanTransformerModelMoeFastArmLoraTests.Prefill + VulkanTransformerModelMoeFastArmLoraTests.Decode);
        using var adapter = VulkanTransformerModelMoeFastArmLoraTests.ExpertAdapter();
        float[] baseRows = VulkanTransformerModelMoeFastArmLoraTests.CpuRows(fx, ids, null);
        Assert.All(baseRows, v => Assert.True(float.IsFinite(v)));
        float effect = VulkanTransformerModelMoeFastArmLoraTests.Effect(VulkanTransformerModelMoeFastArmLoraTests.Sub(VulkanTransformerModelMoeFastArmLoraTests.CpuRows(fx, ids, adapter), baseRows));
        Assert.True(effect > VulkanTransformerModelMoeFastArmLoraTests.EffectMin * 10, $"the expert adapter barely moves the Q4_0 fixture on CPU ({effect:E2})");
    }

    /// <summary>
    /// The F16-bank fixture of the Vulkan F16 test (F16 routed banks, F32 dense and shared projections) and its F32-roundtrip twin forward on CPU, agree with each other
    /// (same values), and the expert adapter moves them: the CPU side of that Vulkan test is live. (Its Vulkan load faulted on the F32 shared projections, #2143.)
    /// </summary>
    [Fact]
    public void F16BankFixture_AndItsF32Twin_Forward_AndAgree()
    {
        var opts = VulkanTransformerModelMoeFastArmLoraTests.F16Opts();
        using var fx = new FlintVulkanParityTests.Fixture(opts);
        using var fx32 = new FlintVulkanParityTests.Fixture(opts with { F32Roundtrip = true });
        int[] ids = FlintVulkanParityTests.Ids(VulkanTransformerModelMoeFastArmLoraTests.Prefill + VulkanTransformerModelMoeFastArmLoraTests.Decode);
        using var adapter = VulkanTransformerModelMoeFastArmLoraTests.ExpertAdapter();
        float[] f16 = VulkanTransformerModelMoeFastArmLoraTests.CpuRows(fx, ids, adapter), f32 = VulkanTransformerModelMoeFastArmLoraTests.CpuRows(fx32, ids, adapter);
        float diff = 0, scale = 0;
        for (int i = 0; i < f16.Length; i++) { diff = MathF.Max(diff, MathF.Abs(f16[i] - f32[i])); scale = MathF.Max(scale, MathF.Abs(f32[i])); }
        Assert.True(diff <= 1e-2f * scale, $"the F16 fixture and its F32 twin disagree on CPU (max |diff| {diff:E2}, scale {scale:E2})");
        float effect = VulkanTransformerModelMoeFastArmLoraTests.Effect(VulkanTransformerModelMoeFastArmLoraTests.Sub(f16, VulkanTransformerModelMoeFastArmLoraTests.CpuRows(fx, ids, null)));
        Assert.True(effect > VulkanTransformerModelMoeFastArmLoraTests.EffectMin * 10, $"the expert adapter barely moves the F16 fixture on CPU ({effect:E2})");
    }
}