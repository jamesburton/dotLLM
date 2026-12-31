using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2292 step 3 review fixes, CPU only: how the expert MMQ groups experts (<see cref="CudaMoeFfn.PlanMmqGroup"/>) and when it refuses a layer up front
/// (<see cref="CudaMoeFfn.MmqRowsFit"/>). The launch takes the rows of a group's experts as ONE contiguous range cut at each member's first row, so a row inside the range
/// that belongs to a non-member is computed with the previous member's weights. The old code skipped one-row experts and then relied on the per-expert GEMV loop
/// running afterwards to overwrite those rows; the plan now makes such experts members, and the GEMV loop skips exactly the members.
/// </summary>
public sealed class CudaMoeMmqGroupPlanTests
{
    private static int[] Offsets(params int[] counts)
    {
        var off = new int[counts.Length + 1];
        for (int e = 0; e < counts.Length; e++) off[e + 1] = off[e] + counts[e];
        return off;
    }

    /// <summary>Plans every group over the whole range; returns the groups as lists of expert ids and the handled flags.</summary>
    private static (List<int[]> Groups, bool[] Handled) PlanAll(int[] offsets, int rowCap)
    {
        int E = offsets.Length - 1;
        var handled = new bool[E];
        var groups = new List<int[]>();
        Span<int> ids = stackalloc int[CudaKernels.MoeMmqMaxExperts];
        int e = 0;
        while (e < E)
        {
            int n = CudaMoeFfn.PlanMmqGroup(offsets, 0, ref e, E, rowCap, ids, handled, out _, out _);
            if (n == 0) { Assert.True(e >= E); break; }
            groups.Add(ids[..n].ToArray());
        }
        return (groups, handled);
    }

    /// <summary>The invariant the kernel needs: the rows between a group's first and last row all belong to its members.</summary>
    private static void AssertNoForeignRows(int[] offsets, List<int[]> groups)
    {
        foreach (var g in groups)
        {
            int first = offsets[g[0]], last = offsets[g[^1] + 1];
            int memberRows = 0;
            foreach (int e in g) memberRows += offsets[e + 1] - offsets[e];
            Assert.True(last - first == memberRows, $"group [{string.Join(',', g)}] spans {last - first} rows but its members own {memberRows}: a non-member's rows would use a member's weights");
        }
    }

    [Fact]
    public void InteriorOneRowExpert_IsAMember_SoItsRowIsNeverComputedWithAnotherExpertsWeights()
    {
        // expert 1 has one row and sits between two experts with several.
        var off = Offsets(5, 1, 7, 0, 3);
        var (groups, handled) = PlanAll(off, rowCap: 1000);
        Assert.Single(groups);
        Assert.Equal([0, 1, 2, 4], groups[0]);
        Assert.True(handled[1]);
        AssertNoForeignRows(off, groups);
    }

    [Fact]
    public void LeadingAndTrailingOneRowExperts_KeepTheGemv()
    {
        var off = Offsets(1, 4, 6, 1);
        var (groups, handled) = PlanAll(off, rowCap: 1000);
        Assert.Equal([[1, 2]], groups);
        Assert.False(handled[0]);
        Assert.False(handled[3]);
        AssertNoForeignRows(off, groups);
    }

    [Fact]
    public void DecodeShape_EveryExpertOneRow_LaunchesNothing()
    {
        var off = Offsets(1, 0, 1, 1, 0, 1);
        var (groups, handled) = PlanAll(off, rowCap: 1000);
        Assert.Empty(groups);
        Assert.All(handled, h => Assert.False(h));
    }

    [Fact]
    public void RowCap_SplitsGroups_AndMmqRowsFit_RefusesTheLayerUpFront()
    {
        var off = Offsets(30, 30, 30, 30);
        var (groups, _) = PlanAll(off, rowCap: 70);
        Assert.Equal([[0, 1], [2, 3]], groups);
        AssertNoForeignRows(off, groups);
        Assert.True(CudaMoeFfn.MmqRowsFit(off, 0, 4, 30));
        Assert.False(CudaMoeFfn.MmqRowsFit(off, 0, 4, 29));   // an expert with more rows than the scratch holds: the caller takes the widen path before launching anything
    }

    [Fact]
    public void RandomRouting_GroupsHoldTheInvariant_AndEveryMemberIsHandledOnce()
    {
        var rng = new Random(2292);
        for (int iter = 0; iter < 300; iter++)
        {
            int E = rng.Next(1, 70);
            var counts = new int[E];
            for (int e = 0; e < E; e++) counts[e] = rng.Next(4) == 0 ? 0 : rng.Next(5) == 0 ? 1 : rng.Next(2, 40);
            var off = Offsets(counts);
            int cap = Math.Max(counts.Max(), rng.Next(40, 400));
            var (groups, handled) = PlanAll(off, cap);
            AssertNoForeignRows(off, groups);
            var seen = new bool[E];
            foreach (var g in groups)
            {
                Assert.True(g.Length <= CudaKernels.MoeMmqMaxExperts);
                Assert.True(off[g[^1] + 1] - off[g[0]] <= cap);
                foreach (int e in g) { Assert.False(seen[e]); seen[e] = true; }
            }
            Assert.Equal(seen, handled);
            for (int e = 0; e < E; e++) if (counts[e] >= 2) Assert.True(handled[e], $"expert {e} with {counts[e]} rows was left to the GEMV");
        }
    }
}
