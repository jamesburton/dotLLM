using DotLLM.Core.Moe;
using Xunit;

namespace DotLLM.Tests.Unit.Moe;

/// <summary>Issue #1070: the expert-offload budget arithmetic, slot split, spill rule and options parsing. CPU only.</summary>
public sealed class MoeOffloadPlannerTests
{
    private const long MiB = 1024L * 1024, GiB = 1024 * MiB;

    [Fact]
    public void CacheBudget_IsFreeMinusReserveMinusEverythingElse_NeverNegative()
    {
        var other = new MoeOffloadPlanner.Reservations(AlwaysResidentWeights: 3 * GiB, ForwardState: 1 * GiB, KvCache: 512 * MiB, Scratch: 256 * MiB);
        Assert.Equal(4 * GiB + 768 * MiB, other.Total);
        Assert.Equal(10 * GiB - 512 * MiB - other.Total, MoeOffloadPlanner.CacheBudgetBytes(10 * GiB, 512 * MiB, other));
        Assert.Equal(0, MoeOffloadPlanner.CacheBudgetBytes(4 * GiB, 512 * MiB, other));
    }

    [Theory]
    [InlineData(null, 6144L, false)]    // auto: the whole budget
    [InlineData(2048L, 2048L, false)]   // below the budget: honoured
    [InlineData(9000L, 6144L, true)]    // above: clamped, with a warning
    public void ResolveCacheBytes_ClampsRequestsToTheBudget(long? requestMib, long expectMib, bool expectClamped)
    {
        long bytes = MoeOffloadPlanner.ResolveCacheBytes(6144 * MiB, requestMib, maxUsefulBytes: 100 * GiB, out bool clamped);
        Assert.Equal(expectMib * MiB, bytes);
        Assert.Equal(expectClamped, clamped);
    }

    [Fact]
    public void ResolveCacheBytes_NeverExceedsWhatCachesEveryExpert()
    {
        Assert.Equal(300 * MiB, MoeOffloadPlanner.ResolveCacheBytes(6 * GiB, null, 300 * MiB, out bool clamped));
        Assert.False(clamped);
        Assert.Equal(0, MoeOffloadPlanner.ResolveCacheBytes(0, 100, 300 * MiB, out clamped));
        Assert.True(clamped);
    }

    [Fact]
    public void SplitSlots_IsProportionalToEachLayoutsTotalBytes()
    {
        // Every layout caches the same fraction of its experts (here 50 %).
        Assert.Equal([5, 5], MoeOffloadPlanner.SplitSlots([100, 200], [10, 10], 1500));
        // Bolt-like: three layouts with 720 / 240 / 304 experts at about 25 % of the total bytes.
        long[] slotBytes = [2_621_440, 1_966_080, 2_949_120];
        int[] experts = [720, 240, 304];
        long total = slotBytes[0] * experts[0] + slotBytes[1] * experts[1] + slotBytes[2] * experts[2];
        int[] s = MoeOffloadPlanner.SplitSlots(slotBytes, experts, total / 4);
        for (int i = 0; i < 3; i++)
            Assert.InRange((double)s[i] / experts[i], 0.24, 0.26);
        Assert.True(s[0] * slotBytes[0] + s[1] * slotBytes[1] + s[2] * slotBytes[2] <= total / 4);
    }

    [Fact]
    public void SplitSlots_GivesRoundingRemainderToTheLowestCachedFraction_WithinBudget()
    {
        // f = 1650 / 3000 = 0.55 -> floor(5.5) = 5 each (1500 bytes); 150 left: one more 100-byte slot fits, a 200-byte one does not.
        Assert.Equal([6, 5], MoeOffloadPlanner.SplitSlots([100, 200], [10, 10], 1650));
        // 250 left after the floor: a 100-byte slot (tie at 0.5, lowest index), then the 200-byte layout no longer fits, so
        // the 100-byte layout takes another.
        Assert.Equal([7, 5], MoeOffloadPlanner.SplitSlots([100, 200], [10, 10], 1750));
        Assert.Equal([6, 6], MoeOffloadPlanner.SplitSlots([100, 200], [10, 10], 1800));
    }

    [Fact]
    public void SplitSlots_CapsAtTheExpertCount_AndHandlesEmptyInputs()
    {
        Assert.Equal([10, 10], MoeOffloadPlanner.SplitSlots([100, 200], [10, 10], long.MaxValue / 4));
        Assert.Equal([0, 0], MoeOffloadPlanner.SplitSlots([100, 200], [10, 10], 0));
        Assert.Equal([0, 2], MoeOffloadPlanner.SplitSlots([100, 200], [0, 10], 450));
        Assert.Throws<ArgumentException>(() => MoeOffloadPlanner.SplitSlots([100], [1, 2], 10));
        Assert.Throws<ArgumentException>(() => MoeOffloadPlanner.SplitSlots([0], [1], 10));
    }

    [Fact]
    public void ExpertLayout_AlignsTheDownMatrixAndTheSlot()
    {
        var l = new ExpertLayout(UpBytes: 1000, DownBytes: 1000);
        Assert.Equal(1024, l.DownOffset);
        Assert.Equal(2048, l.SlotBytes);
        Assert.Equal(new ExpertLayout(1000, 1000), l);   // equal byte sizes share a pool
    }

    private const long ProbeBytes = 64L << 20;
    private static (double, double) Round(double poolGBs, double refGBs) => (ProbeBytes / (poolGBs * 1e9), ProbeBytes / (refGBs * 1e9));

    [Fact]
    public void IsSpilled_AcceptsNoisyButResident_RefusesConsistentlySlow()
    {
        // #2235 evidence: cold rounds read 3.2 vs 17.2, 0.6 vs 8.3, 0.8 vs 6.2 GB/s on an idle card; later rounds ramp up.
        Assert.False(MoeOffloadPlanner.IsSpilled([Round(3.2, 17.2), Round(0.6, 8.3), Round(20, 17), Round(21, 18), Round(20, 19)], ProbeBytes));
        Assert.False(MoeOffloadPlanner.IsSpilled([Round(0.8, 6.2), Round(15, 17), Round(1.0, 8.0)], ProbeBytes));   // one healthy round is enough
        Assert.True(MoeOffloadPlanner.IsSpilled([Round(3.2, 17.2)], ProbeBytes));   // a single slow round alone refuses
        Assert.True(MoeOffloadPlanner.IsSpilled([Round(3.0, 17.2), Round(2.5, 16.0), Round(3.1, 18.0)], ProbeBytes));   // ...and so does consistently slow
        // First round slow, later rounds healthy: judging only the first round would refuse.
        Assert.False(MoeOffloadPlanner.IsSpilled([Round(1.0, 17.0), Round(16, 17), Round(17, 17)], ProbeBytes));
        Assert.False(MoeOffloadPlanner.IsSpilled([], ProbeBytes));
    }

    [Fact]
    public void IsSpilled_IgnoresRoundsTooShortToJudge()
        => Assert.False(MoeOffloadPlanner.IsSpilled([(1e-4, 1e-6), (1e-4, 1e-6)], 1 << 20));

    [Theory]
    [InlineData(1L << 20, 11L << 30, true)]      // 1 MiB cache, 11 GiB free: cannot spill
    [InlineData(4L << 30, 8L << 30, false)]      // 4 GiB cache, 8 GiB free: only 2x headroom, probe it
    [InlineData(1L << 20, 0L, false)]            // unknown free memory: probe
    [InlineData(1000L, 3999L, false)]            // just below 4x: probe
    [InlineData(1000L, 4000L, true)]             // exactly 4x: skip (>=)
    [InlineData(1000L, 4001L, true)]             // just above 4x: skip
    public void SpillProbeCanBeSkipped_OnlyWhenFarBelowFreeVram(long probed, long free, bool expect)
        => Assert.Equal(expect, MoeOffloadPlanner.SpillProbeCanBeSkipped(probed, free));

    [Theory]
    [InlineData(50.0, 300.0, true)]    // 6x slower: spilled
    [InlineData(70.0, 300.0, false)]   // 4.3x: within the 5x tolerance
    [InlineData(300.0, 0.0, false)]    // no reference measurement: never flags
    public void LooksSpilled_FlagsAFiveTimesBandwidthDrop(double pool, double reference, bool expect)
        => Assert.Equal(expect, MoeOffloadPlanner.LooksSpilled(pool, reference));

    [Fact]
    public void FitsPinBudget_UsesTheFractionOfPhysicalRam()
    {
        Assert.True(MoeOffloadPlanner.FitsPinBudget(16 * GiB, 36 * GiB, 0.45));    // NVIDIA Bolt file on T5500
        Assert.False(MoeOffloadPlanner.FitsPinBudget(40 * GiB, 32 * GiB, 0.45));   // Q4_K_M on the dev box
        Assert.False(MoeOffloadPlanner.FitsPinBudget(1, 0, 0.45));
    }

    [Fact]
    public void Options_FromCli_ExplicitValuesWin_UnsetValuesFallBackToEnvironment()
    {
        var env = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [MoeOffloadOptions.ModeEnvVar] = "on",
            [MoeOffloadOptions.CacheMibEnvVar] = "4096",
            [MoeOffloadOptions.PolicyEnvVar] = "lfu",
        };
        string? Get(string k) => env.TryGetValue(k, out var v) ? v : null;

        var fromEnv = MoeOffloadOptions.FromCli(null, null, null, getEnv: Get);
        Assert.Equal(MoeOffloadMode.On, fromEnv.Mode);
        Assert.Equal(4096, fromEnv.CacheMib);
        Assert.Equal(ExpertCachePolicy.Lfu, fromEnv.Policy);

        var explicitDefaults = MoeOffloadOptions.FromCli("auto", "auto", "slru", getEnv: Get);
        Assert.Equal(MoeOffloadMode.Auto, explicitDefaults.Mode);
        Assert.Null(explicitDefaults.CacheMib);
        Assert.Equal(ExpertCachePolicy.Slru, explicitDefaults.Policy);

        var lib = MoeOffloadOptions.WithEnvironmentFallback(null, Get);
        Assert.Equal(MoeOffloadMode.On, lib.Mode);
        Assert.Equal(ExpertCachePolicy.Lfu, lib.Policy);
        Assert.Equal(MoeOffloadMode.Off, MoeOffloadOptions.WithEnvironmentFallback(new() { Mode = MoeOffloadMode.Off }, Get).Mode);
    }

    [Theory]
    [InlineData("sometimes", null, null)]
    [InlineData(null, "0", null)]
    [InlineData(null, "-5", null)]
    [InlineData(null, null, "arc")]
    public void Options_Validate_RejectsUnknownValues(string? mode, string? mib, string? policy)
        => Assert.NotNull(MoeOffloadOptions.Validate(mode, mib, policy));

    [Fact]
    public void Options_Validate_AcceptsEveryDocumentedValue()
    {
        foreach (var m in new[] { "auto", "OFF", "on" })
            foreach (var p in new[] { "slru", "LRU", "lfu" })
                Assert.Null(MoeOffloadOptions.Validate(m, "512", p));
        Assert.Null(MoeOffloadOptions.Validate(null, "auto", null));
    }

    [Fact]
    public void TelemetrySummary_ReportsPerTokenRates()
    {
        var s = new MoeTelemetrySnapshot(Hits: 812, Misses: 188, Evictions: 150, BytesH2D: 713_000_000, CopyWaitMicros: 98_000,
            Tokens: 10, CacheSlots: 812, CacheBytes: (long)(6.1 * GiB), Policy: ExpertCachePolicy.Slru);
        Assert.Equal("MoE offload: cache 6.1 GiB (812 slots, SLRU), hit 81.2%, H2D 71.3 MB/token, copy wait 9.8 ms/token, evictions 150",
            s.FormatSummary());
        Assert.Null((s with { Policy = null }).FormatSummary());
        var d = s.Since(s with { Hits = 800, Tokens = 4 });
        Assert.Equal(12, d.Hits);
        Assert.Equal(6, d.Tokens);
        Assert.Equal(812, d.CacheSlots);
    }

    [Fact]
    public void IsSpilled_OneSlowReferenceRound_CannotHideARealSpill()
    {
        // Run 9 of #2237: a real spill (cache 0.1 GB/s every round) with ONE slow reference round (20 ms for 4 MiB).
        // Requiring every round to look slow let this pass; fastest-vs-fastest must refuse it.
        const long Bytes = 4L << 20;
        var rounds = new List<(double, double)>();
        for (int i = 0; i < 5; i++) rounds.Add((Bytes / 0.1e9, i == 2 ? 20e-3 : 1e-5));
        Assert.True(MoeOffloadPlanner.IsSpilled(rounds, Bytes));
    }

    [Fact]
    public void OverriddenCacheSeconds_IsDeterministic_AndOnlyReplacesTheCacheTiming()
    {
        const long Bytes = 4L << 20;
        var spilled = new List<(double, double)>();
        for (int i = 0; i < 5; i++) spilled.Add((MoeOffloadPlanner.OverriddenCacheSeconds(Bytes, 0.1e9), i == 2 ? 20e-3 : 1e-5));
        Assert.True(MoeOffloadPlanner.IsSpilled(spilled, Bytes));

        var resident = new List<(double, double)>();
        for (int i = 0; i < 5; i++) resident.Add((MoeOffloadPlanner.OverriddenCacheSeconds(Bytes, 1e12), 1e-5));
        Assert.False(MoeOffloadPlanner.IsSpilled(resident, Bytes));
    }
}
