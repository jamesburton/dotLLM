using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Issue #2541: the Inkling 2 / Neutrino-2 Vulkan host bounds the GPU time of each prefill submission on discrete GPUs. CPU-only: the
/// policy is arithmetic plus the <see cref="VulkanPrefillSubmitBudget"/> calibration; the device is simulated by a per-visit time of
/// <c>a + b x rows</c>. The RTX 3060 figures are the issue's bracket (65-125 ms per 128-row visit, ~1.5 ms per one-row visit); it loses
/// the device on one submission of 1.5-2.3 s (#1760).
/// </summary>
public sealed class VulkanInkling2SubmitSplitTests
{
    private const int Visits = 48;          // Inkling-2-Mini: prelude + looped core passes + post
    private const int Vocab = 201_024, Hidden = 2304;
    private const double WatchdogSeconds = 1.5;

    /// <summary>Runs chunks through the host's loop (quota read at chunk start, submit at the quota, quota re-read) and returns each submission's true seconds.</summary>
    private static List<double> Simulate(VulkanInkling2SubmitSplit split, int rows, int chunks, double fixedSeconds, double secondsPerRow)
    {
        var submits = new List<double>();
        double perVisit = fixedSeconds + (secondsPerRow * rows);
        for (int c = 0; c < chunks; c++)
        {
            int quota = split.VisitsPerSubmission(rows), pending = 0;
            for (int v = 0; v < Visits; v++)
            {
                if (++pending < quota) continue;
                submits.Add(pending * perVisit);
                split.Observe(pending, rows, 0, pending * perVisit);
                pending = 0;
                quota = split.VisitsPerSubmission(rows);
            }
            if (pending > 0)
            {
                submits.Add(pending * perVisit);
                split.Observe(pending, rows, 0, pending * perVisit);
            }
        }
        return submits;
    }

    [Theory]
    [InlineData(0.0015, 0.0005)]    // 65 ms per 128-row visit
    [InlineData(0.0015, 0.0008)]    // 104 ms
    [InlineData(0.0015, 0.00097)]   // 125 ms
    public void Budget_KeepsEverySubmissionOfA128RowChunkUnderTheWatchdog(double fixedSeconds, double secondsPerRow)
    {
        var split = new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Budget);
        double unsplit = Visits * (fixedSeconds + (secondsPerRow * 128));
        Assert.True(unsplit > 2 * WatchdogSeconds, $"the case must be one the unsplit host fails: {unsplit:F2} s");

        var submits = Simulate(split, 128, chunks: 4, fixedSeconds, secondsPerRow);

        Assert.All(submits, s => Assert.True(s <= 1.25 * split.BudgetSeconds && s < WatchdogSeconds, $"submission of {s:F3} s against a {split.BudgetSeconds} s budget"));
        Assert.True(submits.Count >= 4 * 3, $"{submits.Count} submissions");
        // Calibrated, it must not over-split either: the last chunk packs at least half the budget into a full submission.
        Assert.True(submits[^2] >= 0.5 * split.BudgetSeconds || submits[^3] >= 0.5 * split.BudgetSeconds, $"steady submissions {submits[^3]:F3}, {submits[^2]:F3} s");
        Assert.Equal(submits.Max(), split.LongestObservedSeconds, 9);
    }

    [Fact]
    public void Budget_ColdFirstSubmissionIsSmall()
    {
        var split = new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Budget);
        // Priors: 4 ms + 128 x 0.18 GFLOP x 8 ms = 188.3 ms per visit, so 5 visits per 1 s.
        Assert.Equal(5, split.VisitsPerSubmission(128));
        Assert.Equal(10, new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Budget, 0, 2.0).VisitsPerSubmission(128));
    }

    [Fact]
    public void Budget_DecodeIsOneSubmission_AndDecodingDoesNotMakeTheNextPrefillOptimistic()
    {
        var split = new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Budget);
        Assert.True(split.VisitsPerSubmission(1) >= Visits, "a one-row step must stay one submission at the priors");

        // 200 decode steps at 1.5 ms per visit: every one is a single submission.
        var decode = Simulate(split, 1, chunks: 200, 0.0015, 0.0008);
        Assert.Equal(200, decode.Count);

        // The row-proportional rate was never exercised, so a 128-row chunk (104 ms per visit on this device) still starts conservatively.
        int first = split.VisitsPerSubmission(128);
        Assert.InRange(first, 1, 9);
        var prefill = Simulate(split, 128, chunks: 2, 0.0015, 0.0008);
        Assert.All(prefill, s => Assert.True(s < WatchdogSeconds, $"submission of {s:F3} s after a decode-only calibration"));
    }

    [Fact]
    public void Off_NeverSplits_AndIgnoresObservations()
    {
        var split = new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Off);
        Assert.Equal(int.MaxValue, split.VisitsPerSubmission(128));
        Assert.Single(Simulate(split, 128, 1, 0.0015, 0.0008));
        Assert.Equal(0, split.Observations);
        Assert.Equal(128, split.HeadRowsPerSubmission(128, 1000));
        Assert.False(split.SubmitBeforeHead(48, 128, 128, 1000));
    }

    [Fact]
    public void FixedVisits_SubmitsEveryK()
    {
        var split = new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.FixedVisits, 4);
        Assert.Equal(12, Simulate(split, 128, 1, 0.0015, 0.0008).Count);
        Assert.Equal(128, split.HeadRowsPerSubmission(128, 1000));
        Assert.Throws<ArgumentOutOfRangeException>(() => new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.FixedVisits, 0));
    }

    [Theory]
    [InlineData(null, true, Inkling2SubmitSplitMode.Budget, 0)]
    [InlineData(null, false, Inkling2SubmitSplitMode.Off, 0)]
    [InlineData("auto", true, Inkling2SubmitSplitMode.Budget, 0)]
    [InlineData("AUTO", false, Inkling2SubmitSplitMode.Off, 0)]
    [InlineData("off", true, Inkling2SubmitSplitMode.Off, 0)]
    [InlineData("0", true, Inkling2SubmitSplitMode.Off, 0)]
    [InlineData("budget", false, Inkling2SubmitSplitMode.Budget, 0)]
    [InlineData("on", false, Inkling2SubmitSplitMode.Budget, 0)]
    [InlineData("4", false, Inkling2SubmitSplitMode.FixedVisits, 4)]
    [InlineData(" 48 ", true, Inkling2SubmitSplitMode.FixedVisits, 48)]
    public void Resolve_MapsTheSwitchAndTheDeviceKind(string? value, bool discrete, Inkling2SubmitSplitMode mode, int fixedVisits)
    {
        var split = VulkanInkling2SubmitSplit.Resolve(value, discrete, null);
        Assert.Equal(mode, split.Mode);
        Assert.Equal(fixedVisits, split.FixedVisits);
        Assert.Equal(VulkanPrefillSubmitBudget.DefaultBudgetSeconds, split.BudgetSeconds);
    }

    [Fact]
    public void Resolve_ReadsTheBudget_AndRejectsABadValue()
    {
        Assert.Equal(0.25, VulkanInkling2SubmitSplit.Resolve(null, true, "250").BudgetSeconds);
        Assert.Equal(1.0, VulkanInkling2SubmitSplit.Resolve(null, true, "-5").BudgetSeconds);
        Assert.Throws<ArgumentException>(() => VulkanInkling2SubmitSplit.Resolve("sometimes", true, null));
        Assert.Throws<ArgumentException>(() => VulkanInkling2SubmitSplit.Resolve("-3", true, null));
    }

    [Fact]
    public void Head_RunsInRowGroupsWhenItDoesNotFitTheBudget()
    {
        double perRow = VulkanInkling2SubmitSplit.HeadGflopsPerRow(Vocab, Hidden);   // 0.926 GFLOP, 7.4 ms at the prior
        Assert.Equal(0.926, perRow, 3);

        // 128 rows are 0.95 s at the prior: one submission under 1 s, groups of 64 under 0.5 s, 32 under 0.25 s.
        Assert.Equal(128, new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Budget).HeadRowsPerSubmission(128, perRow));
        Assert.Equal(64, new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Budget, 0, 0.5).HeadRowsPerSubmission(128, perRow));
        Assert.Equal(32, new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Budget, 0, 0.25).HeadRowsPerSubmission(128, perRow));
        // Never below one quantum, never more than the rows, and a short head is left alone.
        Assert.Equal(16, new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Budget, 0, 0.001).HeadRowsPerSubmission(128, perRow));
        Assert.Equal(9, new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Budget, 0, 0.001).HeadRowsPerSubmission(9, perRow));

        var split = new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Budget, 0, 0.5);
        Assert.True(split.SubmitBeforeHead(3, 128, 128, perRow));    // 3 visits (0.56 s) + the first 16 head rows exceed 0.5 s
        Assert.False(split.SubmitBeforeHead(1, 128, 128, perRow));   // 0.19 s + 0.12 s fits
        Assert.False(split.SubmitBeforeHead(0, 128, 128, perRow));
    }

    [Theory]
    [InlineData(128, 64)]
    [InlineData(97, 32)]    // 32, 32, 33: the one-row tail is folded in
    [InlineData(33, 16)]    // 16, 17
    [InlineData(17, 16)]    // 17
    [InlineData(50, 16)]
    [InlineData(1, 16)]
    public void HeadGroups_CoverEveryRowOnce_OnQuantumBoundaries_WithNoOneRowTail(int rows, int group)
    {
        int r0 = 0, groups = 0;
        while (r0 < rows)
        {
            int n = VulkanInkling2SubmitSplit.HeadGroupRows(rows, r0, group);
            Assert.True(n >= 1 && r0 + n <= rows);
            Assert.Equal(0, r0 % VulkanInkling2SubmitSplit.HeadRowQuantum);   // a group starts where a column block of the unsplit dispatch starts
            if (rows > 1) Assert.True(n > 1, "a one-row group would select the single-row kernel variant");
            r0 += n; groups++;
        }
        Assert.Equal(rows, r0);
        Assert.True(groups <= (rows / group) + 1);
    }
}
