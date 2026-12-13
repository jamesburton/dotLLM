using System.Diagnostics;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 / #2257 split-trace review fixes. The first group is CPU-only: the gap / calibration math on synthetic stamps (1 GPU tick = 1 ns,
/// so a stamp of 1_000_000 is 1 ms). The second group runs a small fixture forward on the GPU.
/// </summary>
[Collection("VulkanKernels")]
public sealed class Qwen4ExpSplitTraceTests
{
    private readonly ITestOutputHelper _out;
    public Qwen4ExpSplitTraceTests(ITestOutputHelper output) => _out = output;

    private static long HostTicks(double ms) => (long)Math.Round(ms * Stopwatch.Frequency / 1000.0);

    private static Qwen4ExpSplitTrace Make(int n, int max = 16)
    {
        var t = new Qwen4ExpSplitTrace(max, nsPerTick: 1.0);
        t.BeginSynthetic(calBefore: 0, calAfter: 0, forwardStart: 0);
        for (int k = 0; k < n; k++)
            t.SetHost(k, k == 0 ? "first" : "half", open: HostTicks(k), close: HostTicks(k + 0.5), submitted: HostTicks(k + 0.6), released: HostTicks(k + 0.6));
        return t;
    }

    [Fact]
    public void NegativeGaps_AreCounted_ReportedWithTheMinimum_AndClamped()
    {
        var t = Make(3);
        // sub0 [0, 1.0] ms, sub1 [1.1, 2.0] (gap +0.10), sub2 [1.95, 3.0] (gap -0.05: its TOP_OF_PIPE stamp retired before sub1's last work)
        ulong[] ts = [0, 1_000_000, 1_100_000, 2_000_000, 1_950_000, 3_000_000];
        t.Accumulate(ts, cal: 0, end: HostTicks(4));
        Assert.Equal(1, t.NegativeGaps);
        Assert.Equal(-0.05, t.MinRawGapMs, 6);
        Assert.Equal(0.10, t.GapMs, 6);                   // clamped: an unclamped sum would be 0.05
        Assert.Equal(1.0 + 0.9 + 1.05, t.GpuBusyMs, 6);
        string report = t.TakeReport();
        Assert.Contains("1 of 2 boundaries had a negative raw gap", report);
        Assert.Contains("lower bound on idle", report);
        Assert.Equal(0, t.NegativeGaps);                  // TakeReport clears
    }

    [Fact]
    public void CalibrationStamp_IsPinnedToTheMidpointOfTheSpinWindow()
    {
        // The window is 0.4 ms wide (the measured range is 0.16-0.4 ms); sub0 starts 5 ms of GPU time after the calibration stamp.
        var t = new Qwen4ExpSplitTrace(8, nsPerTick: 1.0);
        t.BeginSynthetic(calBefore: HostTicks(10.0), calAfter: HostTicks(10.4), forwardStart: 0);
        t.SetHost(0, "first", 0, HostTicks(1), HostTicks(1), HostTicks(1));
        ulong cal = 7_000_000;
        t.Accumulate([cal + 5_000_000, cal + 6_000_000], cal, end: HostTicks(20));
        // midpoint 10.2 ms + 5 ms. Pinning to calAfter would give 15.4, to calBefore 15.0.
        Assert.Equal(15.2, t.FirstStartMs, 3);
        Assert.Contains("clock-sync window 400 us", t.TakeReport());
    }

    [Fact]
    public void HostLateAndSubmitLatency_PartitionTheClampedGap()
    {
        var t = Make(3);
        ulong[] ts = [0, 1_000_000, 1_500_000, 2_000_000, 1_900_000, 3_000_000];   // gaps +0.5 and -0.1 (clamped to 0)
        t.Accumulate(ts, 0, HostTicks(4));
        string report = t.TakeReport();
        Assert.Contains("not resolvable per boundary", report);
        // the aggregate row of the "half" boundaries: columns are label, subs, rec, submitcall, ringwait, busy, gap, late, lat
        var row = report.Split('\n').First(l => l.TrimStart().StartsWith("half "));
        var c = row.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        var ci = System.Globalization.CultureInfo.CurrentCulture;
        double gap = double.Parse(c[6], ci), late = double.Parse(c[7], ci), lat = double.Parse(c[8], ci);
        Assert.Equal(gap, late + lat, 1);
        Assert.True(late >= 0 && lat >= 0);
    }

    [Fact]
    public void Overflow_IsCountedAndNamedInTheReport_NotDroppedSilently()
    {
        var t = Make(2, max: 2);
        t.SetOverflow(7);
        t.Accumulate([0, 1_000_000, 1_200_000, 2_000_000], 0, HostTicks(3));
        Assert.Equal(2, t.LastForwardSubmissions);
        Assert.Equal(7, t.OverflowSubmissions);
        string report = t.TakeReport();
        Assert.Contains("OVERFLOW: 7 submissions in 1 forwards were NOT traced (cap 2 per forward)", report);
        Assert.Equal(0, t.OverflowSubmissions);

        // control: no overflow, no line
        var u = Make(2, max: 2);
        u.Accumulate([0, 1_000_000, 1_200_000, 2_000_000], 0, HostTicks(3));
        Assert.DoesNotContain("OVERFLOW", u.TakeReport());
    }

    [SkippableFact]
    [Trait("Category", "GPU")]
    public void TraceOff_CreatesNoTraceObject_AndNoQueryPool()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        bool priorOn = VulkanQwen4ExpTransformerModel.SplitTraceEnabled;
        int priorDepth = VulkanQwen4ExpTransformerModel.PipelinedSplitDepth, priorSplit = VulkanQwen4ExpTransformerModel.SplitAbove;
        try
        {
            VulkanQwen4ExpTransformerModel.SplitTraceEnabled = false;
            VulkanQwen4ExpTransformerModel.PipelinedSplitDepth = 3;
            VulkanQwen4ExpTransformerModel.SplitAbove = 16;
            using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(22), spvDir);
            long pools0 = Volatile.Read(ref Qwen4ExpSplitTrace.PoolsCreated);
            var ids = VulkanQwen4ExpParityTests.Ids(160, rig.Config.VocabSize, seed: 41);
            rig.Vk.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1);
            Assert.Null(rig.Vk.SplitTraceForTest);
            Assert.Equal(pools0, Volatile.Read(ref Qwen4ExpSplitTrace.PoolsCreated));
            Assert.Equal("split trace: not enabled", rig.Vk.TakeSplitTraceReport());
            Assert.False(VulkanDevice.SubmitContext.DiagTiming);   // the submit path reads no host clock
        }
        finally
        {
            VulkanQwen4ExpTransformerModel.SplitTraceEnabled = priorOn;
            VulkanQwen4ExpTransformerModel.PipelinedSplitDepth = priorDepth;
            VulkanQwen4ExpTransformerModel.SplitAbove = priorSplit;
        }
    }

    [SkippableTheory]
    [Trait("Category", "GPU")]
    [InlineData(1000)]   // default cap: every submission traced, no overflow
    [InlineData(4)]      // cap below the submission count: the overflow path
    public void TraceOn_ReportsEverySubmission_NonNegativeBusy_AndOverflow(int cap)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        bool priorOn = VulkanQwen4ExpTransformerModel.SplitTraceEnabled;
        int priorCap = VulkanQwen4ExpTransformerModel.SplitTraceMaxSubmissions;
        int priorDepth = VulkanQwen4ExpTransformerModel.PipelinedSplitDepth, priorSplit = VulkanQwen4ExpTransformerModel.SplitAbove;
        try
        {
            VulkanQwen4ExpTransformerModel.PipelinedSplitDepth = 3;
            VulkanQwen4ExpTransformerModel.SplitAbove = 16;
            VulkanQwen4ExpTransformerModel.SplitTraceMaxSubmissions = cap;
            VulkanQwen4ExpTransformerModel.SplitTraceEnabled = true;
            using var rig = new Q4eRig(VulkanQwen4ExpParityTests.Build(22), spvDir);
            long pools0 = Volatile.Read(ref Qwen4ExpSplitTrace.PoolsCreated);
            var ids = VulkanQwen4ExpParityTests.Ids(160, rig.Config.VocabSize, seed: 41);
            var pos = Enumerable.Range(0, ids.Length).ToArray();
            long s0 = rig.Vk.PipelinedHalfSplits;
            rig.Vk.Forward(ids, pos, -1);
            long total = rig.Vk.PipelinedHalfSplits - s0 + 1;   // every pipelined split closes one submission; the final submit closes the last
            Assert.True(total > 4, $"fixture too small to exercise the cap ({total} submissions)");

            var trace = rig.Vk.SplitTraceForTest;
            Assert.NotNull(trace);
            Assert.Equal(pools0 + 1, Volatile.Read(ref Qwen4ExpSplitTrace.PoolsCreated));
            // The forward may open more submissions than the pipelined splits + 1 (e.g. the non-pipelined PLE host-step submit): traced + overflowed is the real count.
            long all = trace!.LastForwardSubmissions + trace.OverflowSubmissions;
            Assert.True(all >= total, $"trace saw {all} submissions, fewer than the {total} splits + final");
            total = all;
            Assert.Equal((int)Math.Min(total, cap), trace.LastForwardSubmissions);
            Assert.True(trace.GpuBusyMs > 0, "traced forward reported no GPU busy time");
            Assert.True(trace.GapMs >= 0, $"clamped gap sum is negative: {trace.GapMs}");
            Assert.Equal(Math.Max(0, total - cap), trace.OverflowSubmissions);
            string report = rig.Vk.TakeSplitTraceReport();
            _out.WriteLine(report);
            Assert.Contains("split trace: 1 forwards", report);
            if (total > cap) Assert.Contains($"OVERFLOW: {total - cap} submissions", report);
            else Assert.DoesNotContain("OVERFLOW", report);
        }
        finally
        {
            VulkanQwen4ExpTransformerModel.SplitTraceEnabled = priorOn;
            VulkanQwen4ExpTransformerModel.SplitTraceMaxSubmissions = priorCap;
            VulkanQwen4ExpTransformerModel.PipelinedSplitDepth = priorDepth;
            VulkanQwen4ExpTransformerModel.SplitAbove = priorSplit;
        }
    }
}
