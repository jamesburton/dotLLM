using DotLLM.Vulkan;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Decode-step restructurings of the Vulkan qwen4exp model (#885): (1) the gated-residual read folds its residual copy into an out-of-place
/// norm and overlaps the inject GEMV with the down GEMV - same kernels and operands, so the logits must be EXACTLY equal to the unfused
/// sequence; (2) single-token MoE layers run on the fused chain (one quantize + xDiv-broadcast indexed MMVQ, SwiGLU fused with the down
/// quantize, shared expert in the routed barrier slots, 8 barriers instead of ~17) - oracle-close. Counters prove each new path ran, and a
/// switched-off run must record nothing.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpDecodeOverlapTests
{
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpDecodeOverlapTests(ITestOutputHelper output) => _out = output;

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
    [InlineData(3)]
    public void FusedGatedResidualRead_IsBitIdenticalToTheUnfusedSequence(int rows)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int T = 24;
        var ids = VulkanQwen4ExpParityTests.Ids(T, 128, seed: 57);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(11), spvDir);
        bool prior = VulkanQwen4ExpTransformerModel.GrFused;
        bool priorPair = VulkanQwen4ExpTransformerModel.GrDownInjectPairEnabled;
        try
        {
            VulkanQwen4ExpTransformerModel.GrDownInjectPairEnabled = false;   // #2239 D2 (F32-activation pair) is not bit-identical to the unfused Q8_1 sequence by design
            VulkanQwen4ExpTransformerModel.GrFused = true;
            long gr0 = rig.Vk.GrFusedReads;
            var fast = Chunked(rig, ids, rows);
            long gr = rig.Vk.GrFusedReads - gr0;
            _out.WriteLine($"rows {rows}: fused GR reads {gr}");
            Assert.True(gr > 0, "the fused gated-residual read never ran");

            VulkanQwen4ExpTransformerModel.GrFused = false;
            long gr1 = rig.Vk.GrFusedReads;
            var slow = Chunked(rig, ids, rows);
            Assert.Equal(gr1, rig.Vk.GrFusedReads);   // switched off: nothing recorded

            int differing = 0;
            for (int i = 0; i < slow.Length; i++) if (BitConverter.SingleToInt32Bits(slow[i]) != BitConverter.SingleToInt32Bits(fast[i])) differing++;
            Assert.True(differing == 0, $"{differing} of {slow.Length} logits differ between the fused and the unfused read (must be bit-identical)");
        }
        finally { VulkanQwen4ExpTransformerModel.GrFused = prior; VulkanQwen4ExpTransformerModel.GrDownInjectPairEnabled = priorPair; }
    }

    /// <summary>
    /// #2239: the gated-residual down and inject GEMVs read ONE Q8_1 quantize of xn (1 row: the inject reuses the wide down's row; 2..8 rows: one
    /// multi-row quantize for both) instead of each quantizing behind two extra barriers. Same bytes, same kernels: logits must be bit-identical.
    /// </summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(8)]
    public void SharedGatedResidualQuantize_IsBitIdenticalToPerGemvQuantize(int rows)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int T = 24;
        var ids = VulkanQwen4ExpParityTests.Ids(T, 128, seed: 59);
        // Q8_0 gated-residual down / up / inject, as in the real UD-Q4_K_M file (the default fixtures keep Q4_K down and an F32 inject, which never take the shared quantize)
        var quant = Q4eQuant.RealMixQ51 with { HcDown = DotLLM.Core.Configuration.QuantizationType.Q8_0, HcUp = DotLLM.Core.Configuration.QuantizationType.Q8_0, HcInject = DotLLM.Core.Configuration.QuantizationType.Q8_0 };
        using var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Real512x640, quant), spvDir);
        bool prior = VulkanQwen4ExpTransformerModel.GrShareQuant;
        bool priorPair = VulkanQwen4ExpTransformerModel.GrDownInjectPairEnabled;
        try
        {
            VulkanQwen4ExpTransformerModel.GrDownInjectPairEnabled = false;   // #2239 D2 replaces the one-row shared quantize with one F32-activation GEMV; this test pins the quantize route
            VulkanQwen4ExpTransformerModel.GrShareQuant = true;
            long s0 = rig.Vk.GrSharedQuantReads;
            var shared = Chunked(rig, ids, rows);
            long s = rig.Vk.GrSharedQuantReads - s0;
            _out.WriteLine($"rows {rows}: shared-quantize GR reads {s}");
            Assert.True(s > 0, "the shared gated-residual quantize never ran");

            VulkanQwen4ExpTransformerModel.GrShareQuant = false;
            long s1 = rig.Vk.GrSharedQuantReads;
            var separate = Chunked(rig, ids, rows);
            Assert.Equal(s1, rig.Vk.GrSharedQuantReads);   // switched off: nothing recorded

            int differing = 0;
            for (int i = 0; i < separate.Length; i++) if (BitConverter.SingleToInt32Bits(separate[i]) != BitConverter.SingleToInt32Bits(shared[i])) differing++;
            Assert.True(differing == 0, $"{differing} of {separate.Length} logits differ between the shared and the per-GEMV quantize (must be bit-identical)");
        }
        finally { VulkanQwen4ExpTransformerModel.GrShareQuant = prior; VulkanQwen4ExpTransformerModel.GrDownInjectPairEnabled = priorPair; }
    }

    /// <summary>
    /// #2239: Q8_0 GDN alpha / beta GEMVs (the real file's <c>ssm_beta_alpha</c>) read the Q8_1 row the qkv / gate GEMVs quantised instead of
    /// re-quantising it each. Same bytes, same kernels: logits must be bit-identical at 1 row (decode) and 3 / 8 rows (MTP verify).
    /// </summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(8)]
    public void SharedGdnAlphaBetaQuantize_IsBitIdenticalToPerGemvQuantize(int rows)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int T = 24;
        var ids = VulkanQwen4ExpParityTests.Ids(T, 128, seed: 61);
        var quant = Q4eQuant.RealMixQ51 with { GdnAlphaBeta = DotLLM.Core.Configuration.QuantizationType.Q8_0 };
        using var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Real512x640, quant), spvDir);
        bool prior = VulkanQwen3MoeHybridTransformerModel.GdnAlphaBetaShareQuant;
        try
        {
            VulkanQwen3MoeHybridTransformerModel.GdnAlphaBetaShareQuant = true;
            long s0 = rig.Vk.GdnAlphaBetaSharedQuantReads;
            var shared = Chunked(rig, ids, rows);
            long s = rig.Vk.GdnAlphaBetaSharedQuantReads - s0;
            _out.WriteLine($"rows {rows}: shared alpha/beta quantize reads {s}");
            Assert.True(s > 0, "the shared alpha/beta quantize never ran");

            VulkanQwen3MoeHybridTransformerModel.GdnAlphaBetaShareQuant = false;
            long s1 = rig.Vk.GdnAlphaBetaSharedQuantReads;
            var separate = Chunked(rig, ids, rows);
            Assert.Equal(s1, rig.Vk.GdnAlphaBetaSharedQuantReads);   // switched off: nothing recorded

            int differing = 0;
            for (int i = 0; i < separate.Length; i++) if (BitConverter.SingleToInt32Bits(separate[i]) != BitConverter.SingleToInt32Bits(shared[i])) differing++;
            Assert.True(differing == 0, $"{differing} of {separate.Length} logits differ between the shared and the per-GEMV alpha/beta quantize (must be bit-identical)");
        }
        finally { VulkanQwen3MoeHybridTransformerModel.GdnAlphaBetaShareQuant = prior; }
    }

    /// <summary>
    /// #2239: with non-Q8_0 qkv / gate projections nothing quantises the GDN input before alpha / beta, so the shared path must not fire (it would read
    /// the previous GEMV's stale Q8_1 row): no shared reads, logits bit-identical to the per-GEMV quantise.
    /// </summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(3)]
    public void SharedGdnAlphaBetaQuantize_DoesNotFireWithoutAQ8_0QkvGateQuantize(int rows)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int T = 12;
        var ids = VulkanQwen4ExpParityTests.Ids(T, 128, seed: 67);
        var quant = Q4eQuant.RealMixQ51 with { Proj = DotLLM.Core.Configuration.QuantizationType.F32, GdnAlphaBeta = DotLLM.Core.Configuration.QuantizationType.Q8_0 };
        using var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Real512x640, quant), spvDir);
        bool prior = VulkanQwen3MoeHybridTransformerModel.GdnAlphaBetaShareQuant;
        try
        {
            VulkanQwen3MoeHybridTransformerModel.GdnAlphaBetaShareQuant = true;
            long s0 = rig.Vk.GdnAlphaBetaSharedQuantReads;
            var on = Chunked(rig, ids, rows);
            Assert.Equal(s0, rig.Vk.GdnAlphaBetaSharedQuantReads);
            VulkanQwen3MoeHybridTransformerModel.GdnAlphaBetaShareQuant = false;
            var off = Chunked(rig, ids, rows);
            int differing = 0;
            for (int i = 0; i < off.Length; i++) if (BitConverter.SingleToInt32Bits(off[i]) != BitConverter.SingleToInt32Bits(on[i])) differing++;
            Assert.True(differing == 0, $"{differing} of {off.Length} logits differ with the share switch on although it must not fire");
        }
        finally { VulkanQwen3MoeHybridTransformerModel.GdnAlphaBetaShareQuant = prior; }
    }

    /// <summary>
    /// #2239 D2: a one-row forward on a Q8_0 down / up / inject fixture records every gated-residual read on the paired F32-activation down + inject GEMV
    /// (and none at 3 rows, which keep the shared-quantize route); switched off, nothing is recorded.
    /// </summary>
    [SkippableTheory]
    [InlineData(1, true)]
    [InlineData(3, false)]
    public void GatedResidualDownInjectPair_RunsAtOneRowOnly(int rows, bool expectPair)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var ids = VulkanQwen4ExpParityTests.Ids(rows, 128, seed: 63);
        var quant = Q4eQuant.RealMixQ51 with { HcDown = DotLLM.Core.Configuration.QuantizationType.Q8_0, HcUp = DotLLM.Core.Configuration.QuantizationType.Q8_0, HcInject = DotLLM.Core.Configuration.QuantizationType.Q8_0 };
        using var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Real512x640, quant), spvDir);
        bool prior = VulkanQwen4ExpTransformerModel.GrDownInjectPairEnabled;
        try
        {
            VulkanQwen4ExpTransformerModel.GrDownInjectPairEnabled = true;
            long p0 = rig.Vk.GrDownInjectPairReads;
            Chunked(rig, ids, rows);
            long on = rig.Vk.GrDownInjectPairReads - p0;
            Assert.Equal(expectPair, on > 0);
            VulkanQwen4ExpTransformerModel.GrDownInjectPairEnabled = false;
            long p1 = rig.Vk.GrDownInjectPairReads;
            Chunked(rig, ids, rows);
            Assert.Equal(p1, rig.Vk.GrDownInjectPairReads);
        }
        finally { VulkanQwen4ExpTransformerModel.GrDownInjectPairEnabled = prior; }
    }

    /// <summary>
    /// #2239: the two gated-residual inject optimisations cover disjoint row ranges and must stay that way: 2..8 rows share one Q8_1 quantize between
    /// the down and inject GEMVs (#2251), &gt;= <see cref="VulkanQwen4ExpTransformerModel.GrNormInjectMinRows"/> (17) fold the inject into the norm
    /// (#2250), and 9..16 rows take neither (the original per-GEMV path). Counts each arm per forward size on a Q8_0 down + inject fixture (both eligible).
    /// </summary>
    [SkippableTheory]
    [InlineData(3, true, false)]
    [InlineData(12, false, false)]
    [InlineData(24, false, true)]
    public void GatedResidualInjectRoute_DependsOnRowCount(int rows, bool expectShared, bool expectNormInject)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var ids = VulkanQwen4ExpParityTests.Ids(rows, 128, seed: 61);
        var quant = Q4eQuant.RealMixQ51 with { HcDown = DotLLM.Core.Configuration.QuantizationType.Q8_0, HcUp = DotLLM.Core.Configuration.QuantizationType.Q8_0, HcInject = DotLLM.Core.Configuration.QuantizationType.Q8_0 };
        using var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Real512x640, quant), spvDir);
        bool priorShare = VulkanQwen4ExpTransformerModel.GrShareQuant;
        int priorMin = VulkanQwen4ExpTransformerModel.GrNormInjectMinRows;
        try
        {
            VulkanQwen4ExpTransformerModel.GrShareQuant = true;
            VulkanQwen4ExpTransformerModel.GrNormInjectMinRows = 17;   // the shipped default, pinned against an env override
            long s0 = rig.Vk.GrSharedQuantReads, n0 = rig.Vk.GrNormInjectReads;
            Chunked(rig, ids, rows);   // one forward of `rows` rows
            long shared = rig.Vk.GrSharedQuantReads - s0, normInject = rig.Vk.GrNormInjectReads - n0;
            _out.WriteLine($"rows {rows}: shared-quantize GR reads {shared}, fused norm+inject GR reads {normInject}");
            Assert.Equal(expectShared, shared > 0);
            Assert.Equal(expectNormInject, normInject > 0);
        }
        finally
        {
            VulkanQwen4ExpTransformerModel.GrShareQuant = priorShare;
            VulkanQwen4ExpTransformerModel.GrNormInjectMinRows = priorMin;
        }
    }

    [SkippableTheory]
    [InlineData(1)]
    [InlineData(3)]
    public void SingleTokenMoeChain_RunsFused_AndStaysOracleClose(int rows)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int T = 24;
        var ids = VulkanQwen4ExpParityTests.Ids(T, 128, seed: 63);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(11), spvDir);
        var cpu = Q4eRig.Row(rig.Cpu.Forward(ids, Enumerable.Range(0, T).ToArray(), -1), T - 1);
        bool prior = VulkanQwen4ExpTransformerModel.MoeDecodeFused;
        float[] fast, slow;
        try
        {
            VulkanQwen4ExpTransformerModel.MoeDecodeFused = true;
            long f0 = rig.Vk.MoeFusedLayers;
            fast = Chunked(rig, ids, rows);
            long fused = rig.Vk.MoeFusedLayers - f0;
            _out.WriteLine($"rows {rows}: {fused} MoE layers on the fused chain");
            if (rows == 1) Assert.True(fused > 0, "the fused single-token MoE chain never ran on decode");
            else Assert.Equal(0, fused);   // several rows keep the general path

            VulkanQwen4ExpTransformerModel.MoeDecodeFused = false;
            long f1 = rig.Vk.MoeFusedLayers;
            slow = Chunked(rig, ids, rows);
            Assert.Equal(f1, rig.Vk.MoeFusedLayers);   // switched off: nothing recorded
        }
        finally { VulkanQwen4ExpTransformerModel.MoeDecodeFused = prior; }

        var (fRel, fKl, _) = VulkanQwen4ExpParityTests.Compare(cpu, fast);
        var (sRel, sKl, _) = VulkanQwen4ExpParityTests.Compare(cpu, slow);
        var (aRel, aKl, _) = VulkanQwen4ExpParityTests.Compare(slow, fast);
        _out.WriteLine($"rows {rows}: fused vs CPU relL2 {fRel:E3} KL {fKl:E3}; general vs CPU relL2 {sRel:E3} KL {sKl:E3}; fused vs general relL2 {aRel:E3} KL {aKl:E3}");
        Assert.True(fRel < 0.08 && fKl < 0.02, $"fused MoE chain off the oracle: relL2 {fRel:E3}, KL {fKl:E3}");
        Assert.True(aRel < 0.05 && aKl < 0.01, $"fused MoE chain diverges from the general path: relL2 {aRel:E3}, KL {aKl:E3}");
    }

    /// <summary>
    /// #2239 D1 at model level: on a Q5_K-down fixture with K = 512 (&lt;= 1024) a decode forward runs the routed down on the F32-activation kernel with the
    /// router weight folded in (the combine then adds the slot rows unweighted: <c>weightsFolded</c>). The counter proves the route ran and that switching
    /// it off records nothing; the logits must match the Q8_1 quantise + MMVQ route. They are NOT bit-identical by design (the old route rounds the SwiGLU
    /// row to Q8_1, the new one reads it as F32), so the bound is the activation-quantisation noise of the old route, pinned from the measured arm: both
    /// arms stay oracle-close to the CPU reference and the F32-in arm is no further from it than the Q8_1 arm. A combine that weighted the already
    /// weighted rows again (the top-k weights sum to 1, so each row would be scaled by about 1/topK) measured (double-weighting mutant): F32-in vs CPU relL2 7.2e-2 (KL 3.7e-3) against 1.0e-2 (KL 1.1e-4) shipped, F32-in vs Q8_1 7.1e-2 against 1.1e-2, so the mutant fails the oracle-relative and the Q8_1-agreement bounds.
    /// </summary>
    [SkippableFact]
    public void Q5KDownF32In_RunsAtDecode_WeightFoldedOnce_AndMatchesTheQ8_1Route()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int T = 24;
        var ids = VulkanQwen4ExpParityTests.Ids(T, 128, seed: 83);
        var quant = Q4eQuant.RealMixQ51 with { ExpertDown = DotLLM.Core.Configuration.QuantizationType.Q5_K };
        using var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.Inter512, quant), spvDir);
        var cpu = Q4eRig.Row(rig.Cpu.Forward(ids, Enumerable.Range(0, T).ToArray(), -1), T - 1);
        bool prior = VulkanQwen3MoeHybridTransformerModel.Q5KDownF32In;
        float[] f32In, q8;
        try
        {
            VulkanQwen3MoeHybridTransformerModel.Q5KDownF32In = true;
            long l0 = rig.Vk.Q5KDownF32InLayers;
            f32In = Chunked(rig, ids, 1);
            long used = rig.Vk.Q5KDownF32InLayers - l0;
            _out.WriteLine($"decode: {used} MoE layers on the F32-activation Q5_K down");
            Assert.True(used > 0, "the F32-activation Q5_K down never ran on decode");

            VulkanQwen3MoeHybridTransformerModel.Q5KDownF32In = false;
            long l1 = rig.Vk.Q5KDownF32InLayers;
            q8 = Chunked(rig, ids, 1);
            Assert.Equal(l1, rig.Vk.Q5KDownF32InLayers);   // switched off: nothing recorded
        }
        finally { VulkanQwen3MoeHybridTransformerModel.Q5KDownF32In = prior; }

        var (fRel, fKl, _) = VulkanQwen4ExpParityTests.Compare(cpu, f32In);
        var (qRel, qKl, _) = VulkanQwen4ExpParityTests.Compare(cpu, q8);
        var (aRel, aKl, _) = VulkanQwen4ExpParityTests.Compare(q8, f32In);
        _out.WriteLine($"F32-in vs CPU relL2 {fRel:E3} KL {fKl:E3}; Q8_1 route vs CPU relL2 {qRel:E3} KL {qKl:E3}; F32-in vs Q8_1 route relL2 {aRel:E3} KL {aKl:E3}");
        Assert.True(fRel < 0.08 && fKl < 0.02, $"F32-activation down off the oracle: relL2 {fRel:E3}, KL {fKl:E3}");
        Assert.True(fRel <= qRel * 1.25 + 1e-3, $"F32-activation down further from the oracle ({fRel:E3}) than the Q8_1 route it replaces ({qRel:E3})");
        Assert.True(aRel < 0.03 && aKl < 0.005, $"F32-activation down diverges from the Q8_1 route: relL2 {aRel:E3}, KL {aKl:E3}");
    }

    [SkippableFact]
    public void FusedCombine_IsBitIdenticalToScatterThenGatedAdd()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        const int T = 24;
        var ids = VulkanQwen4ExpParityTests.Ids(T, 128, seed: 71);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(11), spvDir);
        bool prior = VulkanQwen4ExpTransformerModel.CombineFused;
        try
        {
            VulkanQwen4ExpTransformerModel.CombineFused = true;
            long c0 = rig.Vk.CombineFusedLayers;
            var fast = Chunked(rig, ids, 1);
            long used = rig.Vk.CombineFusedLayers - c0;
            _out.WriteLine($"decode: {used} layers used the fused combine kernel");
            Assert.True(used > 0, "the fused scatter + gated-add kernel never ran on decode");

            VulkanQwen4ExpTransformerModel.CombineFused = false;
            long c1 = rig.Vk.CombineFusedLayers;
            var slow = Chunked(rig, ids, 1);
            Assert.Equal(c1, rig.Vk.CombineFusedLayers);   // switched off: nothing recorded

            int differing = 0;
            for (int i = 0; i < slow.Length; i++) if (BitConverter.SingleToInt32Bits(slow[i]) != BitConverter.SingleToInt32Bits(fast[i])) differing++;
            Assert.True(differing == 0, $"{differing} of {slow.Length} logits differ between the fused and the two-pass combine (must be bit-identical)");
        }
        finally { VulkanQwen4ExpTransformerModel.CombineFused = prior; }
    }
}
