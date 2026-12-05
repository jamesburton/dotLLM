using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239: <c>TokenGroupedFusedSwiGlu</c> (opt-in, <c>DOTLLM_VK_MOE_TG_SWIGLUQ=1</c>) replaces the token-grouped steps' SwiGLU + Q8_1 quantize pair with one
/// dispatch. It is documented as bit-identical to the pair; this is the host-level proof, on every row of 3- and 5-row steps. Flips a process-wide switch, so it
/// runs in the non-parallel switch collection.
/// </summary>
[Trait("Category", "GPU")]
[Collection(QwenMoeVulkanSwitchCollection.Name)]
public sealed class VulkanQwen4ExpTokenGroupedSwiGluTests
{
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpTokenGroupedSwiGluTests(ITestOutputHelper output) => _out = output;

    [SkippableTheory]
    [InlineData(3)]
    [InlineData(5)]
    public void FusedSwiGluQuantize_IsBitIdenticalToTheSeparatePair(int rows)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int Chunks = 4;
        var ids = VulkanQwen4ExpParityTests.Ids(rows * Chunks, 128, seed: 41);
        // variant 4: Q4_K gate/up AND Q4_K down at hidden = moe_inter = 256, so both token-grouped kernels and the fused SwiGLU-quantize are eligible
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(4), spvDir);
        Skip.IfNot(rig.Vk.TrySetAllRowLogitsLimit(rows), "all-row logits unavailable");
        long Fused() => rig.Vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.TokenGroupedSwiGluQuant);
        long TgDown() => rig.Vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.TokenGroupedDown);

        float[] Run(bool fused)
        {
            VulkanQwen3MoeHybridTransformerModel.TokenGroupedFusedSwiGlu = fused;
            rig.Vk.ResetSequenceState();
            var all = new List<float>();
            for (int c = 0; c < Chunks; c++)
            {
                using var t = rig.Vk.Forward(ids.AsSpan(c * rows, rows), Enumerable.Range(c * rows, rows).ToArray(), -1);
                for (int r = 0; r < rows; r++) all.AddRange(Q4eRig.Row(t, r));
            }
            return all.ToArray();
        }

        bool prior = VulkanQwen3MoeHybridTransformerModel.TokenGroupedFusedSwiGlu;
        bool priorTg = VulkanQwen3MoeHybridTransformerModel.TokenGroupedEnabled;
        try
        {
            VulkanQwen3MoeHybridTransformerModel.TokenGroupedEnabled = true;
            long f0 = Fused(), d0 = TgDown();
            var off = Run(false);
            Assert.Equal(f0, Fused());                       // off: the fused dispatch never recorded
            long d1 = TgDown();
            Assert.True(d1 > d0, "the token-grouped down never ran: the A/B would compare two identical paths");
            var on = Run(true);
            Assert.True(Fused() > f0, "the fused SwiGLU-quantize never ran with the switch on");
            Assert.True(TgDown() > d1);

            int diffs = 0;
            for (int i = 0; i < off.Length; i++) if (BitConverter.SingleToInt32Bits(off[i]) != BitConverter.SingleToInt32Bits(on[i])) diffs++;
            _out.WriteLine($"rows {rows}: {off.Length} logits, {diffs} differ; fused-dispatch layers {Fused() - f0}");
            Assert.Equal(0, diffs);
        }
        finally
        {
            VulkanQwen3MoeHybridTransformerModel.TokenGroupedFusedSwiGlu = prior;
            VulkanQwen3MoeHybridTransformerModel.TokenGroupedEnabled = priorTg;
        }
    }
}
