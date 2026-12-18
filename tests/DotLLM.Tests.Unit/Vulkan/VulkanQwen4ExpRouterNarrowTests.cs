using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 / #1107 rule 1: the router (<c>ffn_gate_inp</c>) is stored narrower than F32 (Q8_0 default). These tests run each candidate router beside the F32 one on the
/// SAME input at every MoE layer (the diagnostic shadow capture, <c>DOTLLM_VK_MOE_ROUTER_ALL=1</c>) and bound the logit error per format, at prefill and at 1-row decode
/// (the fused chain, which reads the Q8_1 row the norm already quantized).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpRouterNarrowTests
{
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpRouterNarrowTests(ITestOutputHelper output) => _out = output;

    // code, name, max relative L2 of (candidate - F32) logits. A wrong dispatch (garbage) or a truncating BF16 conversion is far outside.
    public static IEnumerable<object[]> Candidates() =>
    [
        [2, "q8_0 (Q8_1 activations)", 0.05],
        [5, "q8_0 (F32 activations)", 0.03],
        [3, "f16", 0.003],
        [4, "bf16", 0.02],
    ];

    [SkippableTheory]
    [MemberData(nameof(Candidates))]
    public void Candidate_RouterLogits_MatchF32_OnIdenticalInput(int code, string name, double bound)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL", "1");
        try
        {
            using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(21), spvDir);   // q35b-shaped, resident
            VulkanQwen3MoeMoeUpload.LayerBundle.RouterSelect = 1;                     // main flow = F32 router
            VulkanQwen3MoeHybridTransformerModel.RouterShadow = code;
            int V = rig.Config.VocabSize;
            foreach (int rows in new[] { 8, 1 })
            {
                var ids = VulkanQwen4ExpParityTests.Ids(rows, V, 13 + rows);
                rig.Vk.ResetSequenceState();
                rig.Vk.RouterShadowReset();
                using var t = rig.Vk.Forward(ids, Enumerable.Range(0, rows).ToArray(), -1);
                var (main, shadow, slots, r, e) = rig.Vk.RouterShadowTake();
                Assert.True(slots >= rig.Config.NumLayers, $"captured {slots} slots");
                Assert.Equal(rows, r);
                double worst = 0; int differing = 0;
                long n = (long)r * e;
                for (int s = 0; s < slots; s++)
                {
                    double num = 0, den = 0;
                    for (long i = 0; i < n; i++) { double d = main[s * n + i] - shadow[s * n + i]; num += d * d; den += (double)main[s * n + i] * main[s * n + i]; }
                    worst = Math.Max(worst, Math.Sqrt(num / den));
                    if (num > 0) differing++;
                }
                _out.WriteLine($"{name} rows={rows}: worst per-layer relL2 {worst:E3} ({differing}/{slots} layers differ from F32)");
                Assert.True(worst < bound, $"{name} rows={rows}: relL2 {worst:E3} >= {bound}");
                Assert.True(differing > 0, $"{name}: shadow identical to F32 - the candidate buffer was not read (inert control)");
            }
        }
        finally
        {
            VulkanQwen3MoeHybridTransformerModel.RouterShadow = 0;
            VulkanQwen3MoeMoeUpload.LayerBundle.RouterSelect = 0;
            Environment.SetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER_ALL", null);
        }
    }

    [Fact]
    public void ToBf16_RoundsToNearestEven()
    {
        // 1 + 2^-8 is exactly half way between two BF16 values (1.0 and 1 + 2^-7): ties-to-even keeps 1.0; 1 + 3*2^-9 rounds up.
        var b = VulkanQwen3MoeMoeUpload.ToBf16([1.0f + 1f / 256, 1.0f + 3f / 512, -2.5f], 3);
        Assert.Equal(0x3F80, b[0] | b[1] << 8);
        Assert.Equal(0x3F81, b[2] | b[3] << 8);
        Assert.Equal(0xC020, b[4] | b[5] << 8);
    }

    [SkippableFact]
    public void ResolveRouterQuantType_NoDataIsF32_Q8_0IsOptIn_AndOddWidthsStayF32()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_MOE_ROUTER") is not null || Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER") is not null, "router format set in the environment");
        Assert.Equal(QuantizationType.F32, VulkanQwen3MoeMoeUpload.ResolveRouterQuantType(2048));
        try
        {
            VulkanQwen3MoeMoeUpload.RouterFormatOverride = QuantizationType.Q8_0;
            Assert.Equal(QuantizationType.Q8_0, VulkanQwen3MoeMoeUpload.ResolveRouterQuantType(2048));
            Assert.Equal(QuantizationType.F32, VulkanQwen3MoeMoeUpload.ResolveRouterQuantType(48));
        }
        finally { VulkanQwen3MoeMoeUpload.RouterFormatOverride = null; }
        Assert.Equal(QuantizationType.F32, VulkanQwen3MoeMoeUpload.ResolveRouterQuantType(48));   // not a multiple of 32
    }

    /// <summary>
    /// #2239 / #1107: the DEFAULT router on Vulkan is BF16 when the F32 router is exactly BF16 (the Qwen4-35B GGUF), 2 bytes per element resident on the device (no F32 router buffer),
    /// with the exact bytes the CPU path holds; a router that would round keeps F32. The upload helper's BF16 encoder must agree with the CPU one bit for bit (two copies of one rule).
    /// </summary>
    [SkippableFact]
    public void DefaultRouter_IsBf16_ResidentAtTwoBytesPerElement_SameBytesAsTheCpu()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string _);
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_MOE_ROUTER") is not null || Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_ROUTER") is not null, "router format set in the environment");
        VulkanQwen3MoeMoeUpload.RouterFormatOverride = null;
        const int E = 64, H = 256;
        var rng = new Random(5); var inexact = new float[E * H];
        for (int i = 0; i < inexact.Length; i++) inexact[i] = (float)(rng.NextDouble() * 2 - 1) * 0.05f;
        var cpuBytes = DotLLM.Cpu.Kernels.MoeRouterNarrowing.ToBf16(inexact, inexact.Length);
        var exact = new float[inexact.Length];
        for (int i = 0; i < exact.Length; i++) exact[i] = BitConverter.UInt32BitsToSingle((uint)(cpuBytes[2 * i] | cpuBytes[2 * i + 1] << 8) << 16);
        Assert.Equal(cpuBytes, VulkanQwen3MoeMoeUpload.ToBf16(inexact, inexact.Length));   // the two encoders agree (round to nearest even), on data that is NOT already exact
        Assert.Equal(QuantizationType.BF16, VulkanQwen3MoeMoeUpload.ResolveRouterQuantType(H, exact));
        Assert.Equal(QuantizationType.F32, VulkanQwen3MoeMoeUpload.ResolveRouterQuantType(H, inexact));   // would round: stays F32
        using var device = VulkanDevice.Create();
        using var staging = VulkanStagingBuffer.Create(device, 4L * 1024 * 1024);
        using (var bf = new DeviceBuf(VulkanQwen3MoeMoeUpload.UploadRouter(device, staging, exact, E, H, QuantizationType.BF16)))
            Assert.Equal((long)E * H * 2, bf.Buffer.Size);          // 2 bytes/element: half of F32, no wider copy
        using (var f32 = new DeviceBuf(VulkanQwen3MoeMoeUpload.UploadRouter(device, staging, exact, E, H, QuantizationType.F32)))
            Assert.Equal((long)E * H * 4, f32.Buffer.Size);
    }

    private sealed class DeviceBuf(VulkanDevice.Buffer buffer) : IDisposable
    {
        public VulkanDevice.Buffer Buffer { get; } = buffer;
        public void Dispose() => (Buffer as IDisposable)?.Dispose();
    }
}
