using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// CPU-only tests of the PTQ1_0 submission-size safety logic (#2096). These decisions are what keep a cold or untiled prefill
/// submission under the iGPU device-loss threshold, so each one is pinned at both sides of its boundary.
/// </summary>
public class Ptq1PrefillPolicyTests
{
    [Theory]
    [InlineData(true, false, false, 1024, 128)]   // untiled PTQ1_0: the default 1024 chunk drops to 128
    [InlineData(true, false, false, 0, 128)]      // unchunked (0) is also capped
    [InlineData(true, false, false, 128, 128)]    // at the cap: unchanged
    [InlineData(true, false, false, 64, 64)]      // below the cap: unchanged, never raised
    [InlineData(true, false, true, 1024, 1024)]   // explicit DOTLLM_VULKAN_PREFILL_CHUNK wins
    [InlineData(true, true, false, 1024, 1024)]   // tiled arm: untouched
    [InlineData(false, false, false, 1024, 1024)] // not a PTQ1_0 model: untouched
    public void ChunkTokens_CapsOnlyTheUntiledPtq1Arm(bool hasPtq1, bool tiled, bool envSet, int chunk, int expected)
        => Assert.Equal(expected, Ptq1PrefillPolicy.ChunkTokens(hasPtq1, tiled, envSet, chunk));

    [Fact]
    public void SubmitBudget_IsNullForNonPtq1Models()
        => Assert.Null(Ptq1PrefillPolicy.SubmitBudget(false, true, null));

    [Fact]
    public void SubmitBudget_DefaultsAndPriorFollowTheArm()
    {
        var tiled = Ptq1PrefillPolicy.SubmitBudget(true, true, null)!.Value;
        var untiled = Ptq1PrefillPolicy.SubmitBudget(true, false, null)!.Value;
        Assert.Equal(0.6, tiled.BudgetSeconds);
        Assert.Equal(0.6, untiled.BudgetSeconds);
        Assert.Equal(5e-3, tiled.PriorSecondsPerGflop);
        Assert.Equal(1e-2, untiled.PriorSecondsPerGflop);
        Assert.True(untiled.PriorSecondsPerGflop > tiled.PriorSecondsPerGflop);
    }

    [Theory]
    [InlineData("250", 0.25)]
    [InlineData("1500", 1.5)]
    [InlineData("0", 0.6)]       // non-positive: ignored
    [InlineData("-5", 0.6)]
    [InlineData("abc", 0.6)]
    [InlineData(null, 0.6)]
    public void SubmitBudget_EnvOverrideNeedsAPositiveNumber(string? env, double expectedSeconds)
        => Assert.Equal(expectedSeconds, Ptq1PrefillPolicy.SubmitBudget(true, true, env)!.Value.BudgetSeconds, 9);

    [Theory]
    [InlineData(128, false, false, 64)]   // untiled: the 128 default halves
    [InlineData(64, false, false, 64)]
    [InlineData(32, false, false, 32)]    // never raised
    [InlineData(128, false, true, 128)]   // user chose a size
    [InlineData(128, true, false, 128)]   // tiled: untouched
    [InlineData(0, false, false, 0)]      // 0 = never split stays 0
    public void HeadRows_HalvesOnlyTheUntiledDefault(int rows, bool tiled, bool envSet, int expected)
        => Assert.Equal(expected, Ptq1PrefillPolicy.HeadRows(rows, tiled, envSet));

    [Theory]
    [InlineData(32, true, true, true)]     // short prompt, tiled: fuse all layers
    [InlineData(33, true, true, false)]    // past the fuse limit
    [InlineData(32, true, false, false)]   // untiled PTQ1_0: 9-32 rows over 64 layers is 1.2-4 s, never one submission
    [InlineData(9, true, false, false)]
    [InlineData(32, false, false, true)]   // not a PTQ1_0 model: unchanged
    public void FuseAllLayers_NeverOnTheUntiledPtq1Arm(int rows, bool hasPtq1, bool tiled, bool expected)
        => Assert.Equal(expected, Ptq1PrefillPolicy.FuseAllLayers(rows, 32, hasPtq1, tiled));

    [Theory]
    [InlineData(true, false, 200, 9, true)]
    [InlineData(true, false, 9, 9, true)]
    [InlineData(true, false, 8, 9, false)]   // below the minimum
    [InlineData(false, false, 200, 9, false)] // not available
    [InlineData(true, true, 200, 9, false)]  // forced untiled
    public void UseTiled_IsDecidedFromTheTotalRows(bool available, bool forceUntiled, int total, int min, bool expected)
        => Assert.Equal(expected, Ptq1PrefillPolicy.UseTiled(available, forceUntiled, total, min));

    /// <summary>The fitted dense rate can never fall below prior/64, whatever the observations say (an absurdly fast one must not zero it).</summary>
    [Fact]
    public void Budget_DenseRateFloorIsPriorOver64()
    {
        const double prior = 1e-2;
        var budget = new VulkanPrefillSubmitBudget(0.6, prior);
        for (int i = 0; i < 200; i++) budget.Observe(denseGflops: 500, attentionGflops: 0, seconds: 1e-9);
        Assert.Equal(prior / 64, budget.DenseSecondsPerGflop, 12);
    }

    /// <summary>A budget built from a slow prior starts there, so the first LayersInSubmission is conservative.</summary>
    [Fact]
    public void Budget_StartsFromTheGivenPrior()
    {
        var slow = new VulkanPrefillSubmitBudget(0.6, 1e-2);
        var generic = new VulkanPrefillSubmitBudget(0.6);
        Assert.Equal(1e-2, slow.DenseSecondsPerGflop);
        Assert.Equal(VulkanPrefillSubmitBudget.PriorDenseSecondsPerGflop, generic.DenseSecondsPerGflop);
        // 100 GFLOP per layer: 1 s at the slow prior (>0.6 s budget -> 1 layer), 0.1 s at the generic one (-> several layers).
        bool[] attn = new bool[64];
        Assert.Equal(1, slow.LayersInSubmission(attn, 0, 100, 0));
        Assert.True(generic.LayersInSubmission(attn, 0, 100, 0) > 1);
    }

    // ── #2109: untiled FFN GEMM slicing ─────────────────────────────────────────────────────────

    [Theory]
    [InlineData(256, false, 1024, 9, 256)]   // untiled, 1024 rows: 256 per submission
    [InlineData(256, false, 257, 9, 256)]    // one row over the cap splits
    [InlineData(256, false, 256, 9, 0)]      // at the cap: one dispatch
    [InlineData(256, false, 128, 9, 0)]      // the engine's 128-row chunk never splits
    [InlineData(256, true, 1024, 9, 0)]      // tiled arm: never split (it is ~20x faster per row)
    [InlineData(256, true, 8, 9, 0)]         // short problem under the cap
    [InlineData(0, false, 1024, 9, 0)]       // 0 = never split
    [InlineData(-1, false, 1024, 9, 0)]
    [InlineData(48, false, 200, 9, 48)]      // the GPU test's size
    public void GemmSliceRows_SplitsOnlyAnUntiledProblemOverTheCap(int configured, bool tiled, int rows, int min, int expected)
        => Assert.Equal(expected, Ptq1PrefillPolicy.GemmSliceRows(configured, tiled, rows, min));

    /// <summary>The arm is the WHOLE problem's: a tiled-capable device still runs the untiled kernel below the tiled minimum, and slices follow that, not the slice length.</summary>
    [Fact]
    public void GemmSliceRows_FollowsTheWholeProblemsArm_NotTheSlices()
    {
        // 20 rows >= min 9: tiled on a tiled-capable device, so no split even though a 16-row cap would cut it into 16 + 4 (the 4-row tail would be below the minimum).
        Assert.Equal(0, Ptq1PrefillPolicy.GemmSliceRows(16, tiledAvailable: true, rows: 20, tiledMinTokens: 9));
        // Same rows, untiled device: split.
        Assert.Equal(16, Ptq1PrefillPolicy.GemmSliceRows(16, tiledAvailable: false, rows: 20, tiledMinTokens: 9));
    }

    [Theory]
    [InlineData(1024, 256, 4)]
    [InlineData(1025, 256, 5)]
    [InlineData(256, 256, 1)]
    [InlineData(200, 48, 5)]
    [InlineData(1024, 0, 1)]
    public void GemmSliceCount_IsCeilingDivision(int rows, int per, int expected)
        => Assert.Equal(expected, Ptq1PrefillPolicy.GemmSliceCount(rows, per));

    /// <summary>The slices tile [0, rows) exactly once, in order, none above the cap. Iterates <see cref="Ptq1PrefillPolicy.GemmSlices"/>, the loop RecordSlicedMatmul runs.</summary>
    [Theory]
    [InlineData(1024, 256)]
    [InlineData(1025, 256)]
    [InlineData(257, 256)]
    [InlineData(200, 48)]
    [InlineData(9999, 256)]
    public void Slices_CoverTheRowsExactlyOnce_AndNeverExceedTheCap(int rows, int per)
    {
        int covered = 0, count = 0, longest = 0;
        foreach ((int start, int len) in Ptq1PrefillPolicy.GemmSlices(rows, per))
        {
            Assert.Equal(covered, start);
            Assert.True(len > 0);
            covered += len;
            count++;
            longest = Math.Max(longest, len);
        }
        Assert.Equal(rows, covered);
        Assert.Equal(Ptq1PrefillPolicy.GemmSliceCount(rows, per), count);
        Assert.True(longest <= per);
    }

    [Fact]
    public void Slices_WithNoCap_AreOneSliceOfEverything()
        => Assert.Equal([(0, 700)], Ptq1PrefillPolicy.GemmSlices(700, 0));

    [Theory]
    [InlineData(1024, false)]
    [InlineData(3072, false)]
    [InlineData(6144, false)]
    [InlineData(6145, true)]
    [InlineData(16384, true)]
    public void WarnsUnslicedMixer_AboveTheMixerThreshold(int rows, bool expected)
        => Assert.Equal(expected, Ptq1PrefillPolicy.WarnsUnslicedMixer(rows));

    [Theory]
    [InlineData(true, 256, false, 1024, true)]    // untiled PTQ1_0 over the cap: every layer submits alone
    [InlineData(true, 256, false, 128, false)]    // engine chunk: the budget's packing is unchanged
    [InlineData(true, 256, true, 1024, false)]    // tiled
    [InlineData(false, 256, false, 1024, false)]  // FFN not PTQ1_0 (a PTQ1_0 LM head alone does not slice layers)
    [InlineData(true, 0, false, 1024, false)]     // splitting off
    public void LayerPerSubmission_OnlyWhenTheFfnGemmsSplit(bool hasPtq1Ffn, int configured, bool tiled, int rows, bool expected)
        => Assert.Equal(expected, Ptq1PrefillPolicy.LayerPerSubmission(hasPtq1Ffn, configured, tiled, rows, 9));

    /// <summary>
    /// The default cap keeps one slice under the ~0.8 s target on the measured untiled rate (1.5 s for three GEMMs over 1024 rows is ~0.5 ms per row per GEMM),
    /// with room for a slower device; and it does not touch the 128-row engine chunk.
    /// </summary>
    [Fact]
    public void DefaultSliceCap_KeepsOneUntiledGemmSliceUnderTheTarget()
    {
        const double secondsPerRowPerGemm = 1.54 / 1024 / 3;
        Assert.True(Ptq1PrefillPolicy.UntiledGemmSliceRows * secondsPerRowPerGemm < 0.8 / 4, "a slice must leave 4x headroom under 0.8 s");
        Assert.True(Ptq1PrefillPolicy.UntiledGemmSliceRows >= Ptq1PrefillPolicy.UntiledChunkTokens);
    }
}
