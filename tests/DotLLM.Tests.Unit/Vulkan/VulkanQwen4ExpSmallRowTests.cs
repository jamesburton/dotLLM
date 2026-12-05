using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// The 2..8-row fast paths of the Vulkan qwen4exp model (#876): the multi-column Q8_0 / F16 / F32 GEMVs for the dense projections and the
/// multi-row indexed MoE MMVQs. Fixture 11 is the released shape class: 512 experts / top-10 / intermediate 640 (not a multiple of 256),
/// Q4_K gate/up + Q5_1 down experts, Q8_0 projections, a GDN with NK = 2 != NV = 4 and a GQA ratio of 2 (no degenerate head counts).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpSmallRowTests
{
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpSmallRowTests(ITestOutputHelper output) => _out = output;

    private static float[] Chunked(Q4eRig rig, int[] ids, int rows)
    {
        using var state = rig.Vk.CreateState();
        float[] last = [];
        for (int i = 0; i < ids.Length; i += rows)
        {
            int n = Math.Min(rows, ids.Length - i);
            last = Q4eRig.Row(rig.Vk.Forward(ids.AsSpan(i, n), Enumerable.Range(i, n).ToArray(), -1, state), 0);
        }
        return last;
    }

    [SkippableTheory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(5)]
    [InlineData(8)]
    [InlineData(9)]
    public void ChunkedRows_TakeTheSmallRowPaths_AndStayOracleClose(int rows)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int T = 27;   // chunks of `rows` plus a ragged tail (27 = exactly 3 x 9, so the 9-row case has no short tail chunk)
        var ids = VulkanQwen4ExpParityTests.Ids(T, 128, seed: 33);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(11), spvDir);
        long F32() => rig.Vk.SmallRowPathCount(VulkanQwen3MoeHybridTransformerModel.SmallRowPath.F32Multi);
        long F16() => rig.Vk.SmallRowPathCount(VulkanQwen3MoeHybridTransformerModel.SmallRowPath.F16Multi);
        long Q8() => rig.Vk.SmallRowPathCount(VulkanQwen3MoeHybridTransformerModel.SmallRowPath.Q8Multi);
        long Q4() => rig.Vk.SmallRowPathCount(VulkanQwen3MoeHybridTransformerModel.SmallRowPath.MoeQ4KMr);
        long Q51() => rig.Vk.SmallRowPathCount(VulkanQwen3MoeHybridTransformerModel.SmallRowPath.MoeQ5_1Mr);
        long Tg() => rig.Vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.TokenGroupedGateUp);   // #2239: 2..8-row Q4_K gate/up

        var cpu = Q4eRig.Row(rig.Cpu.Forward(ids, Enumerable.Range(0, T).ToArray(), -1), T - 1);
        bool prior = VulkanQwen4ExpTransformerModel.SmallRowGemv;
        float[] fast, slow;
        try
        {
            VulkanQwen4ExpTransformerModel.SmallRowGemv = true;
            fast = Chunked(rig, ids, rows);
            long f32 = F32(), f16 = F16(), q8 = Q8(), q4 = Q4(), q51 = Q51(), tg = Tg();
            _out.WriteLine($"rows {rows}: F32Multi {f32} F16Multi {f16} Q8Multi {q8} MoeQ4KMr {q4} MoeQ5_1Mr {q51} TokenGroupedGateUp {tg}");
            if (rows == 1)
            {
                // single-token decode (#885): the dense multi-column GEMVs stay off (one row), the multi-row routed-MoE MMVQs are on
                Assert.Equal(0, f32 + f16 + q8);
                Assert.True(q4 > 0 && q51 > 0, "decode never took the multi-row MoE MMVQs");
            }
            else if (rows <= 8)
            {
                // #2239: the Q4_K gate/up of 2..8-row steps takes the token-grouped kernel (so MoeQ4KMr does not run here; the Q5_1 down keeps its multi-row MMVQ)
                Assert.True(f32 > 0 && q8 > 0 && tg > 0 && q51 > 0, "a 2..8-row fast path never ran");
                // #2239: the Q8_0 shared experts stay packed by default (rule 2), so their multi-row chain is Q8Multi and F16Multi must NOT run;
                // DOTLLM_VK_MOE_SHARED_PACKED=0 restores the F16 widening and with it the F16 multi GEMVs.
                if (VulkanQwen3MoeMoeUpload.SharedPackedEnabled(VulkanQwen4ExpTransformerModel.SharedPackedDefault))
                    Assert.True(f16 == 0, $"packed shared experts must not take the F16 multi GEMV (ran {f16}x)");
                else
                    Assert.True(f16 > 0, "the widened shared experts never took the F16 multi GEMV");
            }
            else
            {
                // 9 rows (#1374): the F32 / F16 multi GEMVs still stop at 8 (-> GEMM), the Q8_0 projections take the 9..16-column F32-activation
                // GEMV (the Q8_1 MMVQ multi stops at 8), and the routed-MoE multi-row MMVQ runs below the grouped threshold
                Assert.Equal(0, f32 + f16);
                Assert.True(q8 > 0, "the 9..16-column Q8_0 GEMV never ran at 9 rows");
                Assert.True(q4 > 0 && q51 > 0, "multi-row MoE MMVQ never ran at 9 rows");
            }

            VulkanQwen4ExpTransformerModel.SmallRowGemv = false;
            if (rows == 1)
            {
                // the decode opt-out switch itself must also turn the path off
                VulkanQwen4ExpTransformerModel.SmallRowGemv = true;
                VulkanQwen4ExpTransformerModel.DecodeMoeMr = false;
                long b1 = Q4() + Q51();
                Chunked(rig, ids, 1);
                Assert.Equal(b1, Q4() + Q51());
                VulkanQwen4ExpTransformerModel.DecodeMoeMr = true;
                VulkanQwen4ExpTransformerModel.SmallRowGemv = false;
            }
            long before = Q8() + F32() + F16() + Q4() + Q51();
            slow = Chunked(rig, ids, rows);
            Assert.Equal(before, Q8() + F32() + F16() + Q4() + Q51());   // disabled: nothing recorded
        }
        finally { VulkanQwen4ExpTransformerModel.SmallRowGemv = prior; }

        var (fastRel, fastKl, _) = VulkanQwen4ExpParityTests.Compare(cpu, fast);
        var (slowRel, slowKl, _) = VulkanQwen4ExpParityTests.Compare(cpu, slow);
        var (armRel, armKl, _) = VulkanQwen4ExpParityTests.Compare(slow, fast);
        _out.WriteLine($"rows {rows}: fast vs CPU relL2 {fastRel:E3} KL {fastKl:E3}; old path vs CPU relL2 {slowRel:E3} KL {slowKl:E3}; fast vs old relL2 {armRel:E3} KL {armKl:E3}");
        Assert.True(fastRel < 0.08 && fastKl < 0.02, $"fast path off the oracle: relL2 {fastRel:E3}, KL {fastKl:E3}");
        Assert.True(armRel < 0.05 && armKl < 0.01, $"fast path diverges from the previous multi-row path: relL2 {armRel:E3}, KL {armKl:E3}");
        if (rows >= 2)
            Assert.True(armRel > 0, "perturbation inert: the fast path produced bit-identical logits to the old kernels");
    }
}
