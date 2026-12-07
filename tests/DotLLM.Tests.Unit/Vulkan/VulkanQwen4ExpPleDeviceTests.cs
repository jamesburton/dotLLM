using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>Pins the HOST n-gram branch for a test that is about something else (host prefetch, host deferred gather, a LoRA site's cross-device number).</summary>
internal sealed class PleHostScope : IDisposable
{
    private readonly bool _prior = VulkanQwen4ExpTransformerModel.PleDevice;
    // DOTLLM_TEST_UNPIN_PLE=1 leaves the device branch on (the conv-format evaluation reads the pinned LoRA test with it)
    public PleHostScope() { if (Environment.GetEnvironmentVariable("DOTLLM_TEST_UNPIN_PLE") != "1") VulkanQwen4ExpTransformerModel.PleDevice = false; }
    public void Dispose() => VulkanQwen4ExpTransformerModel.PleDevice = _prior;
}

/// <summary>
/// The qwen4exp n-gram (PLE) branch on the device (#2239): the host hashes the ids and uploads the packed table rows; row decode, both projections, norms + gate, dilated conv
/// and the residual add run inside the forward's command buffer. Not bit-identical to the host branch (reduction order, <c>exp</c>, narrow conv-input storage when opted in), so the unit
/// gate is a tolerance that scales with the reduction length, and its mutants (a window one token off, a wrong hash multiplier or table row, a window that never
/// advances) are the proof it can fail.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpPleDeviceTests
{
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpPleDeviceTests(ITestOutputHelper output) => _out = output;

    private sealed class Scope : IDisposable
    {
        private readonly bool _dev; private readonly VulkanQwen4ExpTransformerModel.PleDevMutant _mut;
        public Scope(VulkanQwen4ExpTransformerModel.PleDevMutant mutant = VulkanQwen4ExpTransformerModel.PleDevMutant.None)
        {
            _dev = VulkanQwen4ExpTransformerModel.PleDevice; _mut = VulkanQwen4ExpTransformerModel.PleDeviceMutant;
            VulkanQwen4ExpTransformerModel.PleDevice = true; VulkanQwen4ExpTransformerModel.PleDeviceMutant = mutant;
        }
        public void Dispose() { VulkanQwen4ExpTransformerModel.PleDevice = _dev; VulkanQwen4ExpTransformerModel.PleDeviceMutant = _mut; }
    }

    private static float[] Residual(int rows, int width, int seed)
    {
        var rng = new Random(seed);
        var r = new float[rows * width];
        for (int i = 0; i < r.Length; i++)
        {
            double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
            r[i] = (float)(Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
        }
        return r;
    }

    /// <summary>Largest |device - host| / allowed over a chunk's PLE contribution (out - in), allowed scaling with the reduction length K.</summary>
    private static double Worst(float[] input, float[] dev, float[] host, int rows, int width, int k, out double hostMag)
    {
        // K = the longest reduction (projection input width / group width): F32 reorder error grows ~ sqrt(K) eps. A narrow conv input adds 4 taps x one half-ulp of its format
        // (F16 2^-11, BF16 / int8 2^-9); the F32 default adds nothing.
        double rel = 6 * Math.Sqrt(k) * Math.Pow(2, -24) + 4 * (VulkanQwen4ExpTransformerModel.PleConvStorage switch { PleConvFormat.F32 => 0.0, PleConvFormat.F16 => Math.Pow(2, -11), _ => Math.Pow(2, -9) });
        double worst = 0; hostMag = 0;
        for (int t = 0; t < rows; t++)
        {
            double rowMax = 0;
            for (int i = 0; i < width; i++) rowMax = Math.Max(rowMax, Math.Abs(host[t * width + i] - input[t * width + i]));
            hostMag = Math.Max(hostMag, rowMax);
            double allowed = rel * rowMax + 1e-5;   // a row whose PLE contribution is ~0 still has to match to 1e-5
            for (int i = 0; i < width; i++)
                worst = Math.Max(worst, Math.Abs((dev[t * width + i] - input[t * width + i]) - (host[t * width + i] - input[t * width + i])) / allowed);
        }
        return worst;
    }

    /// <summary>
    /// Prefill chunks (one containing the EOS id), consecutive 1-row decodes with distinct tokens, a 4-row verify with a rollback to row 1 and a continuation:
    /// the device branch's output must match <see cref="Qwen4ExpPleBranch.Apply"/> at every step. Returns the worst error as a multiple of the allowed one (&lt;= 1 passes).
    /// </summary>
    private double RunComponent(int variant, VulkanQwen4ExpTransformerModel.PleDevMutant mutant, out double hostMagnitude, out long deviceForwards)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var scope = new Scope(mutant);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(variant), spvDir);
        Skip.IfNot(rig.Vk.PleDeviceResident, "the fixture's n-gram table is not resident on the device");
        var ple = rig.Vk.PleBranchForTests!;
        int hidden = rig.Config.HiddenSize, width = rig.Config.Qwen4Exp!.HyperConnectionCount * hidden, eos = rig.Config.Qwen4Exp.Ple!.EosTokenId;
        int k = Math.Max(ple.NumHeads * rig.Config.Qwen4Exp.Ple.RowDim, hidden);
        var ids = VulkanQwen4ExpParityTests.Ids(48, rig.Config.VocabSize, seed: 91);
        ids[3] = eos; ids[9] = eos; ids[10] = eos;                       // EOS cuts the window mid-chunk, mid-sequence and back to back
        for (int i = 0; i < ids.Length; i++) if (ids[i] == eos && i != 3 && i != 9 && i != 10) ids[i] = (eos + 1) % rig.Config.VocabSize;
        // chunk plan: prefill 7 + 6 (conv history straddles), four 1-row decodes, a 4-row verify (rows recorded 3, rolled back to row 1), continuation 1,1,3
        int[] plan = [7, 6, 1, 1, 1, 1, 4, 1, 1, 3];
        using var devState = rig.Vk.CreateState();
        var hostState = ple.CreateState();
        double worst = 0; hostMagnitude = 0; int at = 0, seed = 5;
        for (int c = 0; c < plan.Length; c++)
        {
            int n = plan[c];
            bool verify = n == 4;
            var tok = ids.AsSpan(at, n);
            var input = Residual(n, width, seed++);
            if (verify) hostState.RecordRowCount = 3;
            var hostOut = (float[])input.Clone();
            ple.Apply(tok, hostState, hostOut);
            hostState.RecordRowCount = 0;
            var devOut = rig.Vk.PleDeviceApplyForTests(tok, devState, input, recordRows: verify ? 3 : 0);
            double w = Worst(input, devOut, hostOut, n, width, k, out double mag);
            _out.WriteLine($"variant {variant} chunk {c} ({n} rows): worst {w:F5} x allowed, host contribution max {mag:E2}");
            Assert.True(mag > 1e-2, $"chunk {c}: the host PLE contribution is ~0 ({mag:E2}); the fixture cannot distinguish right from wrong");
            hostMagnitude = Math.Max(hostMagnitude, mag);
            worst = Math.Max(worst, w);
            at += n;
            if (verify)
            {
                hostState.RestoreRow(1);
                rig.Vk.PleDeviceRestoreForTests(devState, 1);
                at -= 2;   // rows 2 and 3 were rejected: the continuation re-feeds them
            }
        }
        deviceForwards = rig.Vk.PleDeviceForwards;
        return worst;
    }

    [SkippableTheory]
    [InlineData(1)]    // tiny geometry, F16 table
    [InlineData(24)]   // IQ4_NL table (the real file's type), 2 blocks per row
    public void DeviceBranch_MatchesTheHostBranch_ToAToleranceScalingWithTheReductionLength(int variant)
    {
        double worst = RunComponent(variant, VulkanQwen4ExpTransformerModel.PleDevMutant.None, out _, out long forwards);
        _out.WriteLine($"variant {variant}: worst {worst:F5} x allowed over all chunks; {forwards} device forwards");
        Assert.True(forwards >= 10, $"the device path ran {forwards} times, expected one per chunk");
        Assert.True(worst <= 1.0, $"device PLE output off the host branch: {worst:F2} x the allowed error");
    }

    /// <summary>
    /// The rows of a multi-row forward must agree with the same tokens run one row at a time, on the device branch as tightly as on the host branch (the conv history crosses rows inside the
    /// chunk in one and through the carried history in the other). A device branch whose multi-row path differs from its 1-row path would show up as a larger gap than the host's.
    /// </summary>
    private (double Host, double Dev) MultiRowGaps(VulkanQwen4ExpTransformerModel.PleDevMutant mutant)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var scope = new Scope(mutant);
        using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(24), spvDir);
        var ids = VulkanQwen4ExpParityTests.Ids(30, rig.Config.VocabSize, seed: 17);
        double Gap(bool dev)
        {
            VulkanQwen4ExpTransformerModel.PleDevice = dev;
            using var kv = rig.Vk.CreateKvCache(64);
            rig.Vk.ResetSequenceState();
            rig.Vk.TrySetAllRowLogitsLimit(8);
            rig.Vk.Forward(ids.AsSpan(0, 20), Enumerable.Range(0, 20).ToArray(), -1, kv).Dispose();
            var one = new List<float[]>();
            for (int i = 0; i < 4; i++) one.Add(Q4eRig.Row(rig.Vk.Forward(ids.AsSpan(20 + i, 1), [20 + i], -1, kv), 0));
            rig.Vk.ResetSequenceState();
            using var kv2 = rig.Vk.CreateKvCache(64);
            rig.Vk.Forward(ids.AsSpan(0, 20), Enumerable.Range(0, 20).ToArray(), -1, kv2).Dispose();
            using var batch = rig.Vk.Forward(ids.AsSpan(20, 4), Enumerable.Range(20, 4).ToArray(), -1, kv2);
            double worst = 0;
            for (int r = 0; r < 4; r++) worst = Math.Max(worst, VulkanQwen4ExpParityTests.Compare(one[r], Q4eRig.Row(batch, r)).RelL2);
            return worst;
        }
        return (Gap(false), Gap(true));
    }

    /// <summary>
    /// The rows of a multi-row forward must agree with the same tokens run one row at a time, on the device branch as tightly as on the host branch (the conv history crosses rows inside the
    /// chunk in one and through the carried history in the other). Measured: host 2.6e-7, device 3.0e-7 (both pure F32 reorder noise), so the bound is 2x the host gap.
    /// </summary>
    [SkippableFact]
    public void DeviceBranch_MultiRowForward_AgreesWithOneRowForwards_AsTightlyAsTheHostBranch()
    {
        var (host, dev) = MultiRowGaps(VulkanQwen4ExpTransformerModel.PleDevMutant.None);
        _out.WriteLine($"multi-row vs 1-row relL2: host branch {host:E3}, device branch {dev:E3}");
        Assert.True(dev < 2 * host, $"device multi-row gap {dev:E3} vs host {host:E3}");
    }

    /// <summary>The tightened multi-row bound can fail: a device branch whose ping-pong never flips or whose window is off by one has a multi-row path that differs from its 1-row path.</summary>
    [SkippableTheory]
    [InlineData(VulkanQwen4ExpTransformerModel.PleDevMutant.SkipFlip)]
    [InlineData(VulkanQwen4ExpTransformerModel.PleDevMutant.WindowOffByOne)]
    public void DeviceBranch_MultiRowGap_Mutants_ExceedTheTightBound(VulkanQwen4ExpTransformerModel.PleDevMutant mutant)
    {
        var (host, dev) = MultiRowGaps(mutant);
        _out.WriteLine($"MULTIROW MUTANT {mutant}: device gap {dev:E3} vs bound {2 * host:E3}");
        Assert.True(dev >= 2 * host, $"mutant {mutant} stayed inside the multi-row bound ({dev:E3} < {2 * host:E3})");
    }

    [SkippableTheory]
    [InlineData(VulkanQwen4ExpTransformerModel.PleDevMutant.WindowOffByOne)]
    [InlineData(VulkanQwen4ExpTransformerModel.PleDevMutant.WrongSeed)]
    [InlineData(VulkanQwen4ExpTransformerModel.PleDevMutant.WrongRow)]
    [InlineData(VulkanQwen4ExpTransformerModel.PleDevMutant.StaleIds)]
    [InlineData(VulkanQwen4ExpTransformerModel.PleDevMutant.RestoreShiftOff)]   // rollback shifts by row, not row + 1 (device-side history copy)
    [InlineData(VulkanQwen4ExpTransformerModel.PleDevMutant.SkipFlip)]          // ping-pong live pointer never flips
    [InlineData(VulkanQwen4ExpTransformerModel.PleDevMutant.WrongTap)]          // conv taps read with dilation - 1
    public void DeviceBranch_Mutants_AreKilledByTheParityGate(VulkanQwen4ExpTransformerModel.PleDevMutant mutant)
    {
        double worst = RunComponent(24, mutant, out _, out _);
        _out.WriteLine($"MUTANT {mutant}: worst {worst:F1} x allowed");
        Assert.True(worst > 1.0, $"mutant {mutant} slipped through the parity gate ({worst:F3} x allowed)");
    }
}
