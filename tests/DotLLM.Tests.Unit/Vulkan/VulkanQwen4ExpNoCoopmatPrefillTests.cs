using DotLLM.Core.Configuration;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2465: prefill of the MoE-hybrid host on a device WITHOUT cooperative matrix (Intel Arc / Meteor Lake), emulated on any integer-dot device with
/// <see cref="VulkanDevice.CreateWithoutCooperativeMatrix"/> (the per-device form of <c>DOTLLM_VULKAN_DISABLE_COOPMAT=1</c>).
/// <list type="bullet">
/// <item>T1: the grouped-expert glue kernels used to be created only inside the coopmat gate, so the dp4a grouped MMQ experts (#986) were never reached
/// and every routed row re-read its expert. The census must show every MoE layer on <see cref="VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedMmqPrefill"/>.</item>
/// <item>T2: the dense prefill projections used to take the tiled F32 GEMM; they now take the dp4a MMQ (Q8_1 rows, packed weights). Every MMQ-eligible
/// projection must be on it (scalar count 0) and the result must stay on the CPU oracle.</item>
/// </list>
/// The pre-#2465 path is the in-process control arm (both runtime switches off): it must also be on the oracle, and its logits must differ from the new
/// path's (otherwise the switches were inert and the arm proves nothing). Mutants applied for the PR: see <see cref="Mutants_AreCaught"/>.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpNoCoopmatPrefillTests
{
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpNoCoopmatPrefillTests(ITestOutputHelper output) => _out = output;

    /// <summary>160 rows over 16 experts x top-4: ~40 rows per expert, so every expert straddles the 32-row MMQ tile edge (a wrong row tile drops rows).</summary>
    private const int Rows = 160;

    private static Q4eRig Rig(int variant, string spvDir)
    {
        var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(variant), spvDir, noCoopmat: true);
        Assert.False(rig.Device.HasCooperativeMatrix, "CreateWithoutCooperativeMatrix still reports cooperative matrix: the seam is inert");
        Skip.IfNot(rig.Device.HasIntegerDotProduct, "the dp4a grouped / dense MMQ needs integer dot products");
        return rig;
    }

    private sealed record Run(float[] Logits, Dictionary<string, float[]> Trace, Dictionary<VulkanQwen3MoeHybridTransformerModel.MoePath, long> Paths, long DenseMmq, long DenseScalar, long ScratchDeclines);

    private static Run Forward(Q4eRig rig, int[] ids)
    {
        var pos = Enumerable.Range(0, ids.Length).ToArray();
        var trace = new Dictionary<string, float[]>();
        rig.Vk.Trace = (n, d, r, c) => trace[n] = d;
        var before = Enum.GetValues<VulkanQwen3MoeHybridTransformerModel.MoePath>().ToDictionary(p => p, p => rig.Vk.MoePathCount(p));
        long m0 = rig.Vk.DenseMmqPrefillDispatches, s0 = rig.Vk.DenseScalarPrefillDispatches, d0 = rig.Vk.DenseMmqPrefillScratchDeclines;
        rig.Vk.ResetSequenceState();
        var logits = Q4eRig.Row(rig.Vk.Forward(ids, pos, -1), 0);
        rig.Vk.Trace = null;
        return new Run(logits, trace, before.ToDictionary(kv => kv.Key, kv => rig.Vk.MoePathCount(kv.Key) - kv.Value),
            rig.Vk.DenseMmqPrefillDispatches - m0, rig.Vk.DenseScalarPrefillDispatches - s0, rig.Vk.DenseMmqPrefillScratchDeclines - d0);
    }

    private static (float[] Logits, Dictionary<string, float[]> Trace) Cpu(Q4eRig rig, int[] ids)
    {
        var trace = new Dictionary<string, float[]>();
        rig.Cpu.Trace = (n, d, r, c) => trace[n] = d.ToArray();
        var logits = Q4eRig.Row(rig.Cpu.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1), ids.Length - 1);
        rig.Cpu.Trace = null;
        return (logits, trace);
    }

    private static double LayerRel(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)a[i] * a[i]; }
        return Math.Sqrt(num / den);
    }

    /// <summary>Worst per-layer residual relL2 over all rows, and the last-row logits' relL2 / KL, against the CPU oracle.</summary>
    private (double WorstLayer, double Rel, double Kl) Score(string arm, Q4eRig rig, (float[] Logits, Dictionary<string, float[]> Trace) cpu, Run vk)
    {
        double worst = 0;
        for (int il = 0; il < rig.Config.NumLayers; il++)
            worst = Math.Max(worst, LayerRel(cpu.Trace[$"blk.{il}.l_out"], vk.Trace[$"blk.{il}.l_out"]));
        var (rel, kl, _) = VulkanQwen4ExpParityTests.Compare(cpu.Logits, vk.Logits);
        _out.WriteLine($"[{arm}] worst layer relL2 {worst:E3}; logits relL2 {rel:E3} KL {kl:E3}; dense MMQ {vk.DenseMmq} scalar {vk.DenseScalar} (scratch declines {vk.ScratchDeclines}); " +
                       string.Join(" ", vk.Paths.Where(kv => kv.Value != 0).Select(kv => $"{kv.Key}={kv.Value}")));
        return (worst, rel, kl);
    }

    /// <summary>
    /// Variant 4 (kq256-kquant): Q4_K gate/up + Q4_K down experts, Q8_0 projections, Q4_K gated-residual down (K = 4 x 256). Variant 22 (inter512, the real
    /// file's class A): IQ4_XS gate/up + Q5_K down, so the IQ4_XS grouped MMQ and its census counter are covered too. Variants 25 / 26 (#2467, class C):
    /// Q5_K gate/up + Q6_K down at expert width 768 (630-byte down rows, not uint-aligned) and 512 (the real file's shape); 27: Q6_K gate/up and down.
    /// </summary>
    [SkippableTheory]
    [InlineData(4)]
    [InlineData(22)]
    [InlineData(25)]
    [InlineData(26)]
    [InlineData(27)]
    public void NoCoopmat_Prefill_TakesGroupedAndDenseMmq_AndMatchesOracle(int variant)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        bool g0 = VulkanQwen3MoeHybridTransformerModel.GroupedMmqPrefillEnabled, d0 = VulkanQwen3MoeHybridTransformerModel.DenseMmqPrefillEnabled;
        try
        {
            using var rig = Rig(variant, spvDir);
            int layers = rig.Vk.ExpertBankDeviceTypes.Count;
            var ids = VulkanQwen4ExpParityTests.Ids(Rows, rig.Config.VocabSize, seed: 31);
            var cpu = Cpu(rig, ids);

            VulkanQwen3MoeHybridTransformerModel.GroupedMmqPrefillEnabled = true;
            VulkanQwen3MoeHybridTransformerModel.DenseMmqPrefillEnabled = true;
            var now = Forward(rig, ids);
            var (worst, rel, kl) = Score("new", rig, cpu, now);

            // The pre-#2465 dispatch on this capability set (in-process control arm).
            VulkanQwen3MoeHybridTransformerModel.GroupedMmqPrefillEnabled = false;
            VulkanQwen3MoeHybridTransformerModel.DenseMmqPrefillEnabled = false;
            var old = Forward(rig, ids);
            var (oWorst, oRel, oKl) = Score("old", rig, cpu, old);

            // T1: every MoE layer grouped on the dp4a MMQ, none per-row.
            Assert.Equal(layers, now.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedPrefill]);
            Assert.Equal(layers, now.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedMmqPrefill]);
            Assert.Equal(0, now.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.PerRowPrefillFallback]);
            if (variant == 22) Assert.Equal(layers, now.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedIqMmq]);
            // T2: every MMQ-eligible dense projection on the MMQ.
            Assert.True(now.DenseMmq > 0, "no dense projection took the dp4a MMQ");
            Assert.Equal(0, now.DenseScalar);
            // Control arm: nothing grouped, nothing on the dense MMQ (else the switches are inert).
            Assert.Equal(0, old.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedPrefill]);
            Assert.Equal(layers, old.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.PerRowPrefillFallback]);
            Assert.Equal(0, old.DenseMmq);
            Assert.True(old.DenseScalar > 0);

            Assert.True(worst < 0.02, $"new path: a layer residual is off the oracle (relL2 {worst:E3} >= 0.02)");
            Assert.True(rel < 0.08 && kl < 0.02, $"new path off the oracle: logits relL2 {rel:E3}, KL {kl:E3}");
            Assert.True(oWorst < 0.02 && oRel < 0.08 && oKl < 0.02, $"control arm off the oracle: worst layer {oWorst:E3}, relL2 {oRel:E3}, KL {oKl:E3}");
            var (armRel, _, _) = VulkanQwen4ExpParityTests.Compare(old.Logits, now.Logits);
            _out.WriteLine($"new vs old logits relL2 {armRel:E3}");
            Assert.True(armRel > 0, "substitution inert: the new and the pre-#2465 dispatch produced identical logits");
        }
        finally
        {
            VulkanQwen3MoeHybridTransformerModel.GroupedMmqPrefillEnabled = g0;
            VulkanQwen3MoeHybridTransformerModel.DenseMmqPrefillEnabled = d0;
        }
    }

    /// <summary>
    /// #2467: the grouped dp4a Q6_K MMQ against its own control arm, in one process: <see cref="VulkanQwen3MoeHybridTransformerModel.GroupedQ6KMmqEnabled"/>
    /// off restores the pre-#2467 per-row fallback of every Q6_K layer while the dense MMQ and everything else stay on, so the two arms differ ONLY in
    /// the Q6_K bank kernels. Both must be on the CPU oracle; the new arm must take the grouped MMQ on every layer (census) and its logits must differ
    /// from the control's (else the switch is inert). Variant 25: Q5_K gate/up + Q6_K down, 3-block (630-byte) down rows; 27: Q6_K gate/up (one
    /// 210-byte block per row) + Q6_K down. 160 rows over 16 experts x top-4 leaves ragged tails at the 32-row tile in every expert.
    /// </summary>
    [SkippableTheory]
    [InlineData(25)]
    [InlineData(27)]
    public void NoCoopmat_Q6KBanks_TakeGroupedMmq_VsPerRowControl(int variant)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        bool q0 = VulkanQwen3MoeHybridTransformerModel.GroupedQ6KMmqEnabled;
        try
        {
            using var rig = Rig(variant, spvDir);
            Assert.All(rig.Vk.ExpertBankDeviceTypes, t => Assert.Equal(QuantizationType.Q6_K, t.Down));
            int layers = rig.Vk.ExpertBankDeviceTypes.Count;
            var ids = VulkanQwen4ExpParityTests.Ids(Rows, rig.Config.VocabSize, seed: 31);
            var cpu = Cpu(rig, ids);

            VulkanQwen3MoeHybridTransformerModel.GroupedQ6KMmqEnabled = true;
            var now = Forward(rig, ids);
            var (worst, rel, kl) = Score("q6k grouped", rig, cpu, now);
            VulkanQwen3MoeHybridTransformerModel.GroupedQ6KMmqEnabled = false;
            var ctl = Forward(rig, ids);
            var (cWorst, cRel, cKl) = Score("q6k per-row", rig, cpu, ctl);

            Assert.Equal(layers, now.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedMmqPrefill]);
            Assert.Equal(0, now.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.PerRowPrefillFallback]);
            Assert.Equal(0, ctl.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedMmqPrefill]);
            Assert.Equal(layers, ctl.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.PerRowPrefillFallback]);
            Assert.True(now.DenseMmq > 0 && ctl.DenseMmq > 0, "the dense MMQ must be on in both arms (the arms differ only in the Q6_K expert kernels)");

            Assert.True(worst < 0.02, $"grouped Q6_K: a layer residual is off the oracle (relL2 {worst:E3} >= 0.02)");
            Assert.True(rel < 0.08 && kl < 0.02, $"grouped Q6_K off the oracle: logits relL2 {rel:E3}, KL {kl:E3}");
            Assert.True(cWorst < 0.02 && cRel < 0.08 && cKl < 0.02, $"control arm off the oracle: worst layer {cWorst:E3}, relL2 {cRel:E3}, KL {cKl:E3}");
            var (armRel, _, _) = VulkanQwen4ExpParityTests.Compare(ctl.Logits, now.Logits);
            _out.WriteLine($"grouped vs per-row logits relL2 {armRel:E3}");
            Assert.True(armRel > 0, "substitution inert: the grouped Q6_K and the per-row dispatch produced identical logits");
        }
        finally { VulkanQwen3MoeHybridTransformerModel.GroupedQ6KMmqEnabled = q0; }
    }

    /// <summary>
    /// #2467 bit-identity guard: WITH cooperative matrix, a class-C layer (Q6_K down) keeps the coopmat grouped kernels it took before #2467. The MMQ
    /// branch wins whenever both banks have an MMQ kernel, so an ungated Q6_K arm would move these layers onto the dp4a kernel and change the default's
    /// numerics. Census: every layer grouped, none on the MMQ.
    /// </summary>
    [SkippableFact]
    public void Coopmat_ClassC_KeepsCoopmatGroupedKernels()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(25), spvDir);
        Skip.IfNot(rig.Device.HasCooperativeMatrix, "needs a cooperative-matrix device (the no-coopmat route is covered above)");
        Assert.All(rig.Vk.ExpertBankDeviceTypes, t => Assert.Equal(QuantizationType.Q6_K, t.Down));
        int layers = rig.Vk.ExpertBankDeviceTypes.Count;
        var ids = VulkanQwen4ExpParityTests.Ids(Rows, rig.Config.VocabSize, seed: 31);
        var cpu = Cpu(rig, ids);
        var vk = Forward(rig, ids);
        var (worst, rel, kl) = Score("coopmat class C", rig, cpu, vk);
        Assert.Equal(layers, vk.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedPrefill]);
        Assert.Equal(0, vk.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedMmqPrefill]);
        Assert.Equal(0, vk.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.PerRowPrefillFallback]);
        Assert.True(worst < 0.08 && rel < 0.08 && kl < 0.02, $"coopmat class C off the oracle: worst layer {worst:E3}, relL2 {rel:E3}, KL {kl:E3}");
    }

    /// <summary>
    /// A layer whose down bank has no grouped dp4a kernel (here Q5_1) must fall back to the per-row indexed kernels, be counted
    /// as <see cref="VulkanQwen3MoeHybridTransformerModel.MoePath.PerRowPrefillFallback"/> (the census the Arc runner reads) and still match the oracle.
    /// </summary>
    [SkippableFact]
    public void NoCoopmat_DownBankWithoutGroupedMmq_FallsBackPerRow_Counted()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(Qwen4ExpRandomGguf.KQuant256, Q4eQuant.RealMixQ51), spvDir, noCoopmat: true);
        Assert.False(rig.Device.HasCooperativeMatrix);
        Skip.IfNot(rig.Device.HasIntegerDotProduct, "needs integer dot products");
        Assert.All(rig.Vk.ExpertBankDeviceTypes, t => Assert.Equal(QuantizationType.Q5_1, t.Down));
        int layers = rig.Vk.ExpertBankDeviceTypes.Count;
        var ids = VulkanQwen4ExpParityTests.Ids(Rows, rig.Config.VocabSize, seed: 31);
        var cpu = Cpu(rig, ids);
        var vk = Forward(rig, ids);
        var (worst, rel, kl) = Score("q4k-q51", rig, cpu, vk);
        Assert.Equal(0, vk.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.GroupedPrefill]);
        Assert.Equal(layers, vk.Paths[VulkanQwen3MoeHybridTransformerModel.MoePath.PerRowPrefillFallback]);
        Assert.True(worst < 0.08 && rel < 0.08 && kl < 0.02, $"per-row fallback off the oracle: worst layer {worst:E3}, relL2 {rel:E3}, KL {kl:E3}");
    }

    /// <summary>
    /// Prove the test can fail (#2465): each deliberate wrong dense-MMQ dispatch must break the oracle assertions of
    /// <see cref="NoCoopmat_Prefill_TakesGroupedAndDenseMmq_AndMatchesOracle"/> (worst layer relL2 &lt; 0.02, logits KL &lt; 0.02, relL2 &lt; 0.08).
    /// SkipQuantize: the GEMM reads whatever the shared rows scratch held (stale rows). ShortK: one block short (the weight row stride is wrong).
    /// RowsShort: the last row of every projection is not written. The T1 counter mutant (restoring the coopmat gate on the glue kernels) is a source
    /// mutant and is recorded in the PR.
    /// </summary>
    [SkippableTheory]
    [InlineData(1)]   // SkipQuantize
    [InlineData(2)]   // ShortK
    [InlineData(3)]   // RowsShort
    public void Mutants_AreCaught(int mutantId)
    {
        var mutant = (VulkanQwen3MoeHybridTransformerModel.DenseMmqMutantKind)mutantId;
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var saved = VulkanQwen3MoeHybridTransformerModel.DenseMmqMutant;
        try
        {
            using var rig = Rig(4, spvDir);
            var ids = VulkanQwen4ExpParityTests.Ids(Rows, rig.Config.VocabSize, seed: 31);
            var cpu = Cpu(rig, ids);
            VulkanQwen3MoeHybridTransformerModel.DenseMmqMutant = mutant;
            var vk = Forward(rig, ids);
            var (worst, rel, kl) = Score($"mutant {mutant}", rig, cpu, vk);
            Assert.True(vk.DenseMmq > 0, "the dense MMQ never ran, so the mutant was not exercised");
            Assert.False(worst < 0.02 && rel < 0.08 && kl < 0.02, $"mutant {mutant} SURVIVED: worst layer {worst:E3}, relL2 {rel:E3}, KL {kl:E3} pass the gate");
        }
        finally { VulkanQwen3MoeHybridTransformerModel.DenseMmqMutant = saved; }
    }
}
