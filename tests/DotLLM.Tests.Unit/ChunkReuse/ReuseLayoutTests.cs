using DotLLM.ChunkReuse.Applied;
using Xunit;

namespace DotLLM.Tests.Unit.ChunkReuse;

/// <summary>
/// The applied-reuse planner (<see cref="ReuseLayout.Plan"/>): which verified hit spans of a prompt are placed, which positions of the
/// reuse region are holes (glue, misses), which rows are recomputed, and when the answer is "no reuse". Pure: no model, no cache.
/// </summary>
public sealed class ReuseLayoutTests
{
    private static int[] Ids(int n) => Enumerable.Range(0, n).Select(i => (i * 7 + 3) % 1000).ToArray();

    private static ReuseLayout Plan(int promptLength, int restored, ReuseSpan[] hits, double budget = 0.2, int minPlaced = 1)
        => ReuseLayout.Plan(promptLength, restored, hits, Ids(promptLength), budget, minPlaced);

    private static HashSet<int> Covered(ReuseLayout layout)
    {
        var set = new HashSet<int>();
        foreach (ChunkPlacement p in layout.Placements)
            for (int i = 0; i < p.Length; i++) set.Add(p.Position + i);
        return set;
    }

    [Fact]
    public void Plan_HolesAreAllSelected()
    {
        // restored 10 | glue 10..19 | hit 20..49 | miss/glue 50..59 | hit 60..89 | tail 90..99
        ReuseLayout layout = Plan(100, 10, [new(20, 30), new(60, 30)], budget: 0);

        Assert.True(layout.IsReuse);
        Assert.Equal(10, layout.RegionStart);
        Assert.Equal(90, layout.RegionEnd);
        int[] holes = [.. Enumerable.Range(10, 10), .. Enumerable.Range(50, 10)];
        Assert.Equal(holes, layout.Selection);
        Assert.Equal(20, layout.HoleRows);
        Assert.Equal(0, layout.ChunkRowsSelected);
        Assert.Equal([new ReuseSpan(10, 10), new ReuseSpan(50, 10)], layout.Holes);

        // With a budget the holes are still all there, plus chunk rows.
        ReuseLayout budgeted = Plan(100, 10, [new(20, 30), new(60, 30)], budget: 0.2);
        Assert.Superset(holes.ToHashSet(), budgeted.Selection.ToHashSet());
        Assert.Equal(20, budgeted.HoleRows);
        Assert.Equal(12, budgeted.ChunkRowsSelected);
        Assert.Equal(32, budgeted.Selection.Length);
    }

    [Fact]
    public void Plan_EveryRegionPositionIsPlacedOrSelectedHole()
    {
        ReuseLayout layout = Plan(100, 5, [new(8, 12), new(25, 40), new(70, 9)], budget: 0.1);
        HashSet<int> covered = Covered(layout);
        var selected = layout.Selection.ToHashSet();
        for (int p = layout.RegionStart; p < layout.RegionEnd; p++)
            Assert.True(covered.Contains(p) || selected.Contains(p), $"position {p} is neither placed nor selected");
        Assert.Equal(layout.RegionEnd - layout.RegionStart, layout.PlacedRows + layout.HoleRows);
        Assert.Equal(covered.Count, layout.PlacedRows);
        Assert.Equal(layout.Selection.Length, layout.HoleRows + layout.ChunkRowsSelected);
    }

    [Fact]
    public void Plan_SelectionAscendingWithinRegion()
    {
        ReuseLayout layout = Plan(200, 17, [new(30, 40), new(75, 50), new(130, 60)], budget: 0.3);
        Assert.NotEmpty(layout.Selection);
        for (int i = 0; i < layout.Selection.Length; i++)
        {
            Assert.InRange(layout.Selection[i], layout.RegionStart, layout.RegionEnd - 1);
            if (i > 0) Assert.True(layout.Selection[i] > layout.Selection[i - 1], $"selection not strictly ascending at {i}");
        }
    }

    [Fact]
    public void Plan_TailAlwaysAtLeastOneToken()
    {
        // The last hit ends exactly at the prompt end: placing it would leave no token to prefill (no first-token logits).
        ReuseLayout layout = Plan(100, 0, [new(10, 40), new(60, 40)], budget: 0);
        Assert.True(layout.RegionEnd < 100);
        Assert.Single(layout.Placements);
        Assert.Equal(0, layout.Placements[0].SpanIndex);
        Assert.Equal(50, layout.RegionEnd);

        // The only hit ends at the prompt end: nothing can be placed.
        ReuseLayout none = Plan(50, 0, [new(10, 40)], budget: 0);
        Assert.False(none.IsReuse);
        Assert.Equal(none.RegionStart, none.RegionEnd);
        Assert.Equal(ReuseLayout.Reasons.NoHits, none.Reason);
    }

    [Fact]
    public void HitStraddlingRestoredPrefix_NotPlaced()
    {
        // restored = 25. Hit 0 lies wholly inside the prefix, hit 1 straddles it (20..39), hit 2 starts at the boundary.
        ReuseLayout layout = Plan(120, 25, [new(0, 20), new(20, 20), new(25, 30), new(70, 30)], budget: 0);
        Assert.Equal([2, 3], layout.Placements.Select(p => p.SpanIndex));
        Assert.All(layout.Placements, p => Assert.True(p.Position >= 25));
        Assert.Equal(25, layout.RegionStart);
        Assert.Equal(25, layout.FirstApproxRow);

        // Only straddling / inside hits: no reuse, region empty at the restored length.
        ReuseLayout none = Plan(120, 25, [new(0, 20), new(20, 20)], budget: 0);
        Assert.False(none.IsReuse);
        Assert.Equal(25, none.RegionStart);
        Assert.Equal(25, none.RegionEnd);
        Assert.Null(none.FirstApproxRow);
        Assert.Empty(none.Selection);
    }

    [Fact]
    public void Plan_OverlappingHits_SecondDropped()
    {
        ReuseLayout layout = Plan(100, 0, [new(10, 30), new(30, 20), new(40, 10)], budget: 0);
        // Span 1 (30..49) overlaps span 0 (10..39); span 2 starts exactly at span 0's end and is kept.
        Assert.Equal([0, 2], layout.Placements.Select(p => p.SpanIndex));
        HashSet<int> covered = Covered(layout);
        Assert.Equal(40, covered.Count);
    }

    [Fact]
    public void Plan_UnsortedHits_PlacedInPositionOrder_SpanIndexKept()
    {
        ReuseLayout layout = Plan(100, 0, [new(60, 20), new(10, 20)], budget: 0);
        Assert.Equal([new ChunkPlacement(1, 10, 20), new ChunkPlacement(0, 60, 20)], layout.Placements);
        Assert.Equal(10, layout.FirstApproxRow);
    }

    [Fact]
    public void Plan_InvalidHits_Dropped()
    {
        // Empty, negative, past the prompt end.
        ReuseLayout layout = Plan(100, 0, [new(5, 0), new(-3, 10), new(95, 10), new(20, 30)], budget: 0);
        Assert.Equal([3], layout.Placements.Select(p => p.SpanIndex));
    }

    [Fact]
    public void Plan_BudgetCountsChunkRowsOnly()
    {
        // 1,000 placed rows in two chunks, 100 hole rows (glue between them), 20 % budget = 200 chunk rows, holes extra.
        ReuseLayout layout = ReuseLayout.Plan(1200, 50, [new(100, 500), new(650, 500)], Ids(1200), budget: 0.2, minPlacedTokens: 256);
        Assert.Equal(1000, layout.PlacedRows);
        Assert.Equal(200, layout.ChunkRowsSelected);
        Assert.Equal(100, layout.HoleRows);
        Assert.Equal(300, layout.Selection.Length);
        HashSet<int> covered = Covered(layout);
        Assert.Equal(200, layout.Selection.Count(covered.Contains));
    }

    [Theory]
    [InlineData(0.0, 0)]
    [InlineData(0.05, 50)]
    [InlineData(0.2, 200)]
    [InlineData(1.0, 1000)]
    public void Plan_BudgetRoundsOverPlacedRows(double budget, int expected)
    {
        ReuseLayout layout = ReuseLayout.Plan(1100, 0, [new(0, 400), new(400, 600)], Ids(1100), budget, minPlacedTokens: 256);
        Assert.Equal(expected, layout.ChunkRowsSelected);
        Assert.Equal(0, layout.HoleRows);
    }

    [Fact]
    public void Plan_BudgetOne_SelectsWholeRegion()
    {
        ReuseLayout layout = Plan(100, 10, [new(20, 30), new(60, 30)], budget: 1.0);
        Assert.Equal(Enumerable.Range(10, 80), layout.Selection);
    }

    [Fact]
    public void Plan_TooLittleReuse_NoRegion()
    {
        ReuseLayout layout = ReuseLayout.Plan(1000, 0, [new(100, 100), new(300, 155)], Ids(1000), budget: 0.2, minPlacedTokens: 256);
        Assert.False(layout.IsReuse);
        Assert.Equal(ReuseLayout.Reasons.TooLittleReuse, layout.Reason);
        Assert.Empty(layout.Placements);
        Assert.Empty(layout.Selection);

        // Exactly the minimum is enough.
        ReuseLayout enough = ReuseLayout.Plan(1000, 0, [new(100, 100), new(300, 156)], Ids(1000), budget: 0.2, minPlacedTokens: 256);
        Assert.True(enough.IsReuse);
        Assert.Null(enough.Reason);
        Assert.Equal(256, enough.PlacedRows);
    }

    [Fact]
    public void Plan_DefaultMinimumIs256()
    {
        Assert.False(ReuseLayout.Plan(1000, 0, [new(100, 255)], Ids(1000), 0.2).IsReuse);
        Assert.True(ReuseLayout.Plan(1000, 0, [new(100, 256)], Ids(1000), 0.2).IsReuse);
    }

    [Fact]
    public void Plan_NoHits_NoRegion()
    {
        ReuseLayout layout = Plan(100, 30, [], budget: 0.2);
        Assert.False(layout.IsReuse);
        Assert.Equal(ReuseLayout.Reasons.NoHits, layout.Reason);
        Assert.Equal(30, layout.RegionStart);
        Assert.Equal(30, layout.RegionEnd);
        Assert.Equal(0, layout.PlacedRows + layout.HoleRows + layout.ChunkRowsSelected);
    }

    [Fact]
    public void Plan_ChunkStartsAreEqualPrefixesPerChunk()
    {
        // Three placed chunks (300, 300, 400 rows), 20 % = 200 chunk rows: equal prefixes 67 / 67 / 66 (round robin by offset).
        ReuseLayout layout = ReuseLayout.Plan(1200, 0, [new(100, 300), new(420, 300), new(740, 400)], Ids(1200), 0.2, minPlacedTokens: 256);
        Assert.Equal(200, layout.ChunkRowsSelected);
        var selected = layout.Selection.ToHashSet();
        int[] perChunk = new int[3];
        foreach (ChunkPlacement p in layout.Placements)
        {
            int picked = Enumerable.Range(p.Position, p.Length).Count(selected.Contains);
            // A prefix: positions p .. p+picked-1 are all selected.
            Assert.All(Enumerable.Range(p.Position, picked), i => Assert.Contains(i, selected));
            perChunk[p.SpanIndex] = picked;
        }
        Assert.Equal([67, 67, 66], perChunk);
    }

    [Fact]
    public void Plan_FirstPlacedChunkIsStale_GetsItsShare()
    {
        // In the lab context chunk 0 sits at position 0 and is exact; in a prompt the first placed chunk follows the template
        // header and glue, so it is as stale as the others and must receive chunk-start rows too.
        ReuseLayout layout = Plan(100, 0, [new(0, 40), new(40, 40)], budget: 0.1);
        var selected = layout.Selection.ToHashSet();
        Assert.Equal(8, layout.ChunkRowsSelected);
        Assert.Equal([0, 1, 2, 3, 40, 41, 42, 43], layout.Selection);
        Assert.Contains(0, selected);
    }

    [Fact]
    public void Plan_ShiftDeltaIsTargetPosition()
    {
        ReuseLayout layout = Plan(100, 3, [new(7, 20), new(40, 30)], budget: 0);
        Assert.Equal([7, 40], layout.Placements.Select(p => p.ShiftDelta));
    }

    [Fact]
    public void Plan_FirstApproxRow_IsFirstPlacedRow_HolesBeforeItAreExact()
    {
        ReuseLayout layout = Plan(100, 10, [new(25, 30), new(60, 30)], budget: 0);
        Assert.Equal(25, layout.FirstApproxRow);
        // Holes before the first placement attend only exact rows: they are recomputed but not approximate.
        Assert.Contains(10, layout.Selection);
        Assert.Contains(24, layout.Selection);
    }

    [Fact]
    public void Plan_PromptIdsLengthMismatch_NoReuse()
    {
        ReuseLayout layout = ReuseLayout.Plan(100, 0, [new(10, 50)], Ids(99), 0.2, minPlacedTokens: 1);
        Assert.False(layout.IsReuse);
        Assert.Equal(ReuseLayout.Reasons.PromptLengthChanged, layout.Reason);
        Assert.Equal([new DroppedHit(0, ReuseLayout.Reasons.PromptLengthChanged)], layout.Dropped);
    }

    [Fact]
    public void Plan_ExpectedIdsDiffer_SameLength_NoReuse()
    {
        // Re-tokenised to the same length with one different id: only a comparison with the planned ids can see it.
        int[] planned = Ids(100);
        int[] actual = (int[])planned.Clone();
        actual[30] += 1;
        ReuseLayout layout = ReuseLayout.Plan(100, 0, [new(10, 50)], actual, 0.2, minPlacedTokens: 1, expectedPromptIds: planned);
        Assert.False(layout.IsReuse);
        Assert.Equal(ReuseLayout.Reasons.PromptIdsChanged, layout.Reason);
        Assert.Empty(layout.Selection);

        // Without the planned ids the plan checks the length only (placement re-checks the tokens).
        Assert.True(ReuseLayout.Plan(100, 0, [new(10, 50)], actual, 0.2, minPlacedTokens: 1).IsReuse);
        // Equal ids: reuse.
        Assert.True(ReuseLayout.Plan(100, 0, [new(10, 50)], planned, 0.2, minPlacedTokens: 1, expectedPromptIds: planned).IsReuse);
        // A different length of planned ids is a difference too.
        Assert.Equal(ReuseLayout.Reasons.PromptIdsChanged,
            ReuseLayout.Plan(100, 0, [new(10, 50)], planned, 0.2, minPlacedTokens: 1, expectedPromptIds: planned[..99]).Reason);
    }

    [Fact]
    public void Plan_DroppedHits_CarryReasons()
    {
        // restored 25, prompt 120: inside, straddling, kept, overlapping, invalid, at the end.
        ReuseLayout layout = Plan(120, 25, [new(0, 20), new(20, 20), new(30, 30), new(50, 20), new(5, 0), new(100, 20), new(70, 10)], budget: 0);
        Assert.Equal([2, 6], layout.Placements.Select(p => p.SpanIndex));
        Assert.Equal(
        [
            new DroppedHit(0, ReuseLayout.DropReasons.InsidePrefix),
            new DroppedHit(1, ReuseLayout.DropReasons.StraddlesPrefix),
            new DroppedHit(3, ReuseLayout.DropReasons.Overlap),
            new DroppedHit(4, ReuseLayout.DropReasons.Invalid),
            new DroppedHit(5, ReuseLayout.DropReasons.AtPromptEnd),
        ], layout.Dropped);
        // Out of range and negative are invalid too.
        ReuseLayout bad = Plan(100, 0, [new(95, 10), new(-3, 10), new(10, 40)], budget: 0);
        Assert.Equal([new DroppedHit(0, ReuseLayout.DropReasons.Invalid), new DroppedHit(1, ReuseLayout.DropReasons.Invalid)], bad.Dropped);
    }

    [Fact]
    public void Plan_TooLittleReuse_KeptHitsReportedWithLayoutReason()
    {
        ReuseLayout layout = ReuseLayout.Plan(1000, 0, [new(100, 100), new(150, 10), new(300, 155)], Ids(1000), 0.2, minPlacedTokens: 256);
        Assert.Equal(
        [
            new DroppedHit(0, ReuseLayout.Reasons.TooLittleReuse),
            new DroppedHit(1, ReuseLayout.DropReasons.Overlap),
            new DroppedHit(2, ReuseLayout.Reasons.TooLittleReuse),
        ], layout.Dropped);
    }

    [Fact]
    public void Plan_RestoredCoversPrompt_NoReuse()
    {
        // restoredRows >= promptLength cannot happen with a 1-token tail; be defensive: no region, nothing selected.
        ReuseLayout layout = Plan(100, 100, [new(10, 50)], budget: 0.2);
        Assert.False(layout.IsReuse);
        Assert.Equal(ReuseLayout.Reasons.PrefixCoversPrompt, layout.Reason);
        Assert.Empty(layout.Selection);
    }

    [Theory]
    [InlineData(-0.01)]
    [InlineData(1.01)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void Plan_InvalidBudget_Throws(double budget)
        => Assert.Throws<ArgumentOutOfRangeException>(() => ReuseLayout.Plan(100, 0, [new(10, 50)], Ids(100), budget, 1));

    [Fact]
    public void Plan_InvalidArguments_Throw()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => ReuseLayout.Plan(0, 0, [], Ids(0), 0.2));
        Assert.Throws<ArgumentOutOfRangeException>(() => ReuseLayout.Plan(100, -1, [], Ids(100), 0.2));
        Assert.Throws<ArgumentOutOfRangeException>(() => ReuseLayout.Plan(100, 0, [], Ids(100), 0.2, minPlacedTokens: -1));
        Assert.Throws<ArgumentNullException>(() => ReuseLayout.Plan(100, 0, null!, Ids(100), 0.2));
    }
}
