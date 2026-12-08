using DotLLM.Core.Configuration;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cpu.Kernels;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The qwen4exp n-gram (PLE) branch on the CUDA device (#2239): the host hashes the ids and uploads the packed table rows; row decode, projections, norms + gate, dilated conv and the BF16
/// residual add run stream-ordered. Not bit-identical to <see cref="Qwen4ExpPleBranch.ApplyBf16"/> (reduction order, <c>expf</c>, F16 gathered rows and projections), so the gate
/// is a tolerance scaling with the reduction length; its mutants prove the gate can fail.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpPleDeviceTests
{
    private readonly ITestOutputHelper _out;
    public CudaQwen4ExpPleDeviceTests(ITestOutputHelper output) => _out = output;

    private static ushort Bf16(float f) => Qwen4ExpPleBranch_RoundBf16(f);
    private static ushort Qwen4ExpPleBranch_RoundBf16(float f)
    {
        uint u = BitConverter.SingleToUInt32Bits(f);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return (ushort)(u >> 16);
    }
    private static float Wide(ushort b) => BitConverter.Int32BitsToSingle(b << 16);

    private static ushort[] Residual(int n, int seed)
    {
        var rng = new Random(seed);
        var r = new ushort[n];
        for (int i = 0; i < n; i++)
        {
            double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
            r[i] = Bf16((float)(Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2)));
        }
        return r;
    }

    /// <summary>Largest |device - host| over a chunk as a multiple of the allowed error (F32-reorder + F16 rows / projections scaled by the PLE contribution, plus one BF16 ulp of the output); also the host contribution magnitude.</summary>
    private static double Worst(ushort[] host, ushort[] input, ushort[] dev, int n, int width, double rel, double bf, out double maxDelta)
    {
        double worst = 0; maxDelta = 0;
        for (int t = 0; t < n; t++)
        {
            double rowMax = 0, outMax = 0;
            for (int i = 0; i < width; i++)
            {
                rowMax = Math.Max(rowMax, Math.Abs(Wide(host[t * width + i]) - Wide(input[t * width + i])));
                outMax = Math.Max(outMax, Math.Abs(Wide(host[t * width + i])));
            }
            maxDelta = Math.Max(maxDelta, rowMax);
            double allowed = rel * rowMax + bf * outMax + 1e-5;
            for (int i = 0; i < width; i++)
                worst = Math.Max(worst, Math.Abs(Wide(dev[t * width + i]) - Wide(host[t * width + i])) / allowed);
        }
        return worst;
    }

    private double Run(byte[] gguf, int mutant, out int chunks)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        bool priorEnabled = CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled; int priorMutant = CudaQwen3MoeHybridTransformerModel.PleDeviceMutant;
        CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = true; CudaQwen3MoeHybridTransformerModel.PleDeviceMutant = mutant;
        try
        {
            using var rig = new Q4eCudaRig(gguf);
            using var m = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var g);
            using var _ = g;
            Skip.IfNot(m.PleDeviceResident(1), "the fixture's n-gram table is not mapped for the device kernels");
            var ple = m.Q4PleBranchForTests(1)!;
            int hidden = rig.Config.HiddenSize, width = rig.Config.Qwen4Exp!.HyperConnectionCount * hidden, eos = rig.Config.Qwen4Exp.Ple!.EosTokenId;
            int k = Math.Max(ple.NumHeads * rig.Config.Qwen4Exp.Ple.RowDim, hidden);
            var ids = VulkanQwen4ExpParityTests.Ids(40, rig.Config.VocabSize, seed: 91);
            for (int i = 0; i < ids.Length; i++) if (ids[i] == eos) ids[i] = (eos + 1) % rig.Config.VocabSize;
            ids[3] = eos; ids[9] = eos; ids[10] = eos;
            int[] plan = [7, 6, 1, 1, 1, 1, 4, 1, 1, 3];
            var hostState = ple.CreateState();
            double rel = 6 * Math.Sqrt(k) * Math.Pow(2, -24) + 16 * Math.Pow(2, -11), bf = Math.Pow(2, -8);   // the F16 gathered rows and F16 key / value projections (the conv input is F32 now, which left the worst case unchanged at 0.86x: it was never the dominant term); measured worst 13.8 * 2^-11 of this 16 * 2^-11 budget
            double worst = 0; int at = 0, seed = 5; chunks = plan.Length;
            foreach (int n in plan)
            {
                var tok = ids.AsSpan(at, n).ToArray();
                var input = Residual(n * width, seed++);
                var host = (ushort[])input.Clone();
                ple.ApplyBf16(tok, hostState, host);
                var dev = m.Q4PleDeviceApplyForTests(1, tok, input);
                double w = Worst(host, input, dev, n, width, rel, bf, out double maxDelta);
                worst = Math.Max(worst, w);
                Assert.True(maxDelta > 1e-2, $"the host PLE contribution is ~0 ({maxDelta:E2}); the fixture cannot distinguish right from wrong");
                at += n;
            }
            Assert.True(m.PleDeviceForwards(1) >= plan.Length);
            return worst;
        }
        finally { CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = priorEnabled; CudaQwen3MoeHybridTransformerModel.PleDeviceMutant = priorMutant; }
    }

    [SkippableTheory]
    [InlineData(1)]    // F16 table
    [InlineData(24)]   // IQ4_NL table (the real file's type)
    public void DeviceBranch_MatchesTheHostBranch_ToAToleranceScalingWithTheReductionLength(int variant)
    {
        double worst = Run(VulkanQwen4ExpParityTests.Build(variant), 0, out _);
        _out.WriteLine($"variant {variant}: worst {worst:F3} x allowed");
        Assert.True(worst <= 1.0, $"device PLE output off the host branch: {worst:F2} x the allowed error");
    }

    [SkippableTheory]
    [InlineData(1)]   // window one token off
    [InlineData(2)]   // wrong hash multiplier
    [InlineData(3)]   // stale previous-token ids (the window never advances)
    [InlineData(4)]   // wrong table row of one head
    [InlineData(6)]   // the ping-pong live pointer never flips
    [InlineData(7)]   // conv taps read with dilation - 1
    public void DeviceBranch_Mutants_AreKilledByTheParityGate(int mutant)
    {
        double worst = Run(VulkanQwen4ExpParityTests.Build(24), mutant, out _);
        _out.WriteLine($"MUTANT {mutant}: worst {worst:F1} x allowed");
        Assert.True(worst > 1.0, $"mutant {mutant} slipped through the parity gate ({worst:F3} x allowed)");
    }

    /// <summary>
    /// The device conv history through <c>CheckpointQwen4Exp</c> / <c>RestoreQwen4Exp</c> (the MTP verify rollback): forward A, checkpoint, forward a perturbing B (different tokens), restore, forward C;
    /// C must match the host branch that ran A then C only. Mutant 5 skips the device-history restore; mutants 6 / 7 break the flip and taps.
    /// </summary>
    private double RunCheckpoint(int mutant)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        bool priorEnabled = CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled; int priorMutant = CudaQwen3MoeHybridTransformerModel.PleDeviceMutant;
        CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = true; CudaQwen3MoeHybridTransformerModel.PleDeviceMutant = mutant;
        try
        {
            using var rig = new Q4eCudaRig(VulkanQwen4ExpParityTests.Build(24));
            using var m = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var g);
            using var _ = g;
            Skip.IfNot(m.PleDeviceResident(1), "the fixture's n-gram table is not mapped for the device kernels");
            var ple = m.Q4PleBranchForTests(1)!;
            int hidden = rig.Config.HiddenSize, width = rig.Config.Qwen4Exp!.HyperConnectionCount * hidden, eos = rig.Config.Qwen4Exp.Ple!.EosTokenId;
            int k = Math.Max(ple.NumHeads * rig.Config.Qwen4Exp.Ple.RowDim, hidden);
            var ids = VulkanQwen4ExpParityTests.Ids(60, rig.Config.VocabSize, seed: 91);
            for (int i = 0; i < ids.Length; i++) if (ids[i] == eos) ids[i] = (eos + 1) % rig.Config.VocabSize;
            double rel = 6 * Math.Sqrt(k) * Math.Pow(2, -24) + 16 * Math.Pow(2, -11), bf = Math.Pow(2, -8);
            var hostState = ple.CreateState();
            double worst = 0; int seed = 5, at = 0;
            double Step(int n, int tokAt, bool host)
            {
                var tok = ids.AsSpan(tokAt, n).ToArray();
                var input = Residual(n * width, seed++);
                var dev = m.Q4PleDeviceApplyForTests(1, tok, input);
                if (!host) return 0;
                var h = (ushort[])input.Clone();
                ple.ApplyBf16(tok, hostState, h);
                double w = Worst(h, input, dev, n, width, rel, bf, out double maxDelta);
                Assert.True(maxDelta > 1e-2, $"the host PLE contribution is ~0 ({maxDelta:E2})");
                return w;
            }
            foreach (int n in new[] { 7, 6 }) { worst = Math.Max(worst, Step(n, at, true)); at += n; }   // A: 13 rows of history, conv taps reach back through it
            object cp = m.Q4PleCheckpointForTests();
            try
            {
                foreach (int n in new[] { 1, 1, 4 }) Step(n, 30 + n, false);   // B: different tokens, advances device history + window
                m.Q4PleRestoreForTests(cp);
            }
            finally { ((IDisposable)cp).Dispose(); }
            foreach (int n in new[] { 1, 3, 1, 1 }) { worst = Math.Max(worst, Step(n, at, true)); at += n; }   // C: continues from A, host never saw B
            return worst;
        }
        finally { CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = priorEnabled; CudaQwen3MoeHybridTransformerModel.PleDeviceMutant = priorMutant; }
    }

    [SkippableFact]
    public void DeviceHistory_SurvivesCheckpointPerturbRestore_AndMatchesTheHostBranch()
    {
        double worst = RunCheckpoint(0);
        _out.WriteLine($"checkpoint/restore: worst {worst:F3} x allowed");
        Assert.True(worst <= 1.0, $"after restore the device branch is off the un-perturbed host branch: {worst:F2} x allowed");
    }

    [SkippableTheory]
    [InlineData(5)]   // the restore skips the device conv history
    [InlineData(6)]
    [InlineData(7)]
    public void CheckpointRestore_Mutants_AreKilled(int mutant)
    {
        double worst = RunCheckpoint(mutant);
        _out.WriteLine($"CHECKPOINT MUTANT {mutant}: worst {worst:F1} x allowed");
        Assert.True(worst > 1.0, $"mutant {mutant} slipped through the checkpoint gate ({worst:F3} x allowed)");
    }
}
