using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2292 step 2: the rows order of the GPU/CPU expert split (<see cref="CudaMoeExpertStream.PlanMaskByRows"/>). The GPU leg costs one link time per
/// expert with rows, the CPU leg one CPU time per assignment, so for any number of GPU experts the set with the most assignments is the best one; an
/// id prefix is one particular set of that size. CPU only.
/// </summary>
public sealed class MoeSplitMaskTests
{
    [Theory]
    [InlineData(null, false, false)]
    [InlineData("", false, false)]
    [InlineData("rows", false, false)]
    [InlineData("ID", true, false)]
    [InlineData("id", true, false)]
    [InlineData("idd", false, true)]
    [InlineData("row", false, true)]
    public void SplitOrderEnv_TypoWarnsInsteadOfSilentlyUsingRows(string? value, bool expectId, bool warns)
    {
        var warnings = new List<string>();
        Assert.Equal(expectId ? MoeSplitOrder.Id : MoeSplitOrder.Rows, CudaMoeExpertStream.ParseOrder(value, warnings.Add));
        Assert.Equal(warns ? 1 : 0, warnings.Count);
        if (warns) Assert.Contains(value!, warnings[0]);
    }

    private static int[] Offsets(int[] counts)
    {
        var off = new int[counts.Length + 1];
        for (int e = 0; e < counts.Length; e++) off[e + 1] = off[e] + counts[e];
        return off;
    }

    // max(link, CPU) of a GPU set.
    private static double Cost(int[] off, bool[] gpu, double expertMs, double cpuMs)
    {
        int active = 0, cpu = 0;
        for (int e = 0; e < gpu.Length; e++)
        {
            int rows = off[e + 1] - off[e];
            if (gpu[e]) { if (rows > 0) active++; }
            else cpu += rows;
        }
        return Math.Max(active * expertMs, cpu * cpuMs);
    }

    private static bool[] Prefix(int[] off, int n, int minSplit, double expertMs, double cpuMs)
    {
        int split = CudaMoeExpertStream.PlanSplit(off, n, minSplit, expertMs, cpuMs);
        return Enumerable.Range(0, n).Select(e => e < split).ToArray();
    }

    /// <summary>Routing like a 2048-row prefill over 256 experts, top-8: Zipf-like skew with a random expert order, so heavy experts are not a prefix.</summary>
    private static int[] Skewed(int seed, int experts = 256, int assignments = 2048 * 8)
    {
        var rng = new Random(seed);
        var weight = Enumerable.Range(1, experts).Select(r => 1.0 / Math.Pow(r, 0.8)).OrderBy(_ => rng.Next()).ToArray();
        double sum = weight.Sum();
        var counts = weight.Select(w => (int)(assignments * w / sum)).ToArray();
        for (int e = 0; e < experts; e += 17) counts[e] = 0;   // some idle experts
        return counts;
    }

    [Fact]
    public void Hand_case_takes_the_heaviest_experts_and_stops_where_the_legs_balance()
    {
        // Expert link 10 ms, CPU 1 ms per assignment. Rows: e0 1, e1 40, e2 0, e3 25, e4 3, e5 40.
        var off = Offsets([1, 40, 0, 25, 3, 40]);
        var mask = new bool[6];
        int active = CudaMoeExpertStream.PlanMaskByRows(off, 6, 0, 10, 1, mask);
        // All on CPU: 109. e1 (tie with e5, lower id first): max(10, 69) = 69. + e5: max(20, 29) = 29. + e3: max(30, 4) = 30 (worse): stop.
        Assert.Equal([false, true, false, false, false, true], mask);
        Assert.Equal(2, active);
    }

    [Fact]
    public void Prefetched_experts_stay_on_the_gpu_even_without_rows()
    {
        var off = Offsets([0, 0, 5, 0, 30, 30, 1, 0]);
        var mask = new bool[8];
        CudaMoeExpertStream.PlanMaskByRows(off, 8, 4, 10, 1, mask);
        Assert.True(mask[0] && mask[1] && mask[2] && mask[3], "experts [0, minSplit) must stay on the GPU");
        Assert.False(mask[6], "a one-row expert is not worth a link time here");
    }

    /// <summary>
    /// Over many skewed routings and cost ratios the rows plan is never worse than the id prefix, and on most it is strictly better. The mutant
    /// (ascending rows, i.e. the lightest experts streamed first) must lose to the prefix somewhere, so this comparison can fail.
    /// </summary>
    [Fact]
    public void Rows_plan_never_costs_more_than_the_id_prefix_and_usually_less()
    {
        int better = 0, cases = 0, mutantWorse = 0;
        foreach (int seed in Enumerable.Range(1, 40))
            foreach (double ratio in new[] { 2.0, 8.0, 30.0, 120.0 })   // link ms per expert / CPU ms per assignment
                foreach (int minSplit in new[] { 0, 64 })
                {
                    var off = Offsets(Skewed(seed));
                    var mask = new bool[256];
                    CudaMoeExpertStream.PlanMaskByRows(off, 256, minSplit, ratio, 1, mask);
                    double rows = Cost(off, mask, ratio, 1), prefix = Cost(off, Prefix(off, 256, minSplit, ratio, 1), ratio, 1);
                    Assert.True(rows <= prefix + 1e-9, $"seed {seed} ratio {ratio} minSplit {minSplit}: rows {rows} > prefix {prefix}");
                    if (rows < prefix - 1e-9) better++;
                    cases++;
                    if (Cost(off, AscendingMutant(off, 256, minSplit, ratio, 1), ratio, 1) > prefix + 1e-9) mutantWorse++;
                }
        Assert.True(better * 2 > cases, $"rows beat the prefix on only {better} of {cases} routings");
        Assert.True(mutantWorse > 0, "the ascending-rows mutant never lost to the prefix: the comparison cannot see a wrong order");
    }

    [Fact]
    public void Same_routing_and_costs_give_the_same_mask()
    {
        var off = Offsets(Skewed(7));
        var a = new bool[256]; var b = new bool[256];
        CudaMoeExpertStream.PlanMaskByRows(off, 256, 0, 20, 1, a);
        CudaMoeExpertStream.PlanMaskByRows(off, 256, 0, 20, 1, b);
        Assert.Equal(a, b);
    }

    // The wrong order: lightest experts first (same greedy stop rule).
    private static bool[] AscendingMutant(int[] off, int n, int minSplit, double expertMs, double cpuMs)
    {
        var mask = new bool[n];
        int active = 0, cpu = 0;
        var cand = new List<int>();
        for (int e = 0; e < n; e++)
        {
            int rows = off[e + 1] - off[e];
            if (e < minSplit) { mask[e] = true; if (rows > 0) active++; continue; }
            if (rows > 0) { cand.Add(e); cpu += rows; }
        }
        cand.Sort((x, y) => (off[x + 1] - off[x]).CompareTo(off[y + 1] - off[y]));
        double best = Math.Max(active * expertMs, cpu * cpuMs);
        int take = 0;
        for (int i = 0; i < cand.Count; i++)
        {
            cpu -= off[cand[i] + 1] - off[cand[i]];
            double c = Math.Max((active + i + 1) * expertMs, cpu * cpuMs);
            if (c < best) { best = c; take = i + 1; }
        }
        for (int i = 0; i < take; i++) mask[cand[i]] = true;
        return mask;
    }
}
