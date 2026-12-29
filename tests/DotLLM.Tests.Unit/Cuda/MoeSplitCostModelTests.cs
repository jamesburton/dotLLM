using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>#2270: the GPU/CPU expert split must not depend on wall-clock timing by default (the CPU and GPU expert arithmetic differ, so a flipped expert changes logits).</summary>
public sealed class MoeSplitCostModelTests
{
    // 64 experts, ragged assignment counts (0, 1, tile-edge ...) so the split point is sensitive to the CPU cost.
    private static int[] Offsets()
    {
        int[] counts = new int[64];
        for (int e = 0; e < 64; e++) counts[e] = e % 5 == 0 ? 0 : e % 7 == 0 ? 1 : 1 + (e * 37) % 29;
        var off = new int[65];
        for (int e = 0; e < 64; e++) off[e + 1] = off[e] + counts[e];
        return off;
    }

    private static int Plan(MoeSplitCostModel m, long expertBytes = 1_800_000)
        => CudaMoeExpertStream.PlanSplit(Offsets(), 64, 0, expertBytes / m.LinkBytesPerMs, m.CpuMsPerAssignment);

    [Fact]
    public void Fixed_model_ignores_every_observation()
    {
        var m = new MoeSplitCostModel(MoeSplitMode.Fixed);
        int before = Plan(m);
        foreach (double ms in new[] { 0.001, 5.0, 400.0, 0.02 }) m.ObserveCpu(ms * 100, 100);
        m.ObserveLink(9e9);
        Assert.Equal(before, Plan(m));
        Assert.Equal(MoeSplitCostModel.PriorCpuMsPerAssignment, m.CpuMsPerAssignment);
        Assert.Equal(MoeSplitCostModel.PriorLinkBytesPerMs, m.LinkBytesPerMs);
        Assert.True(m.MeasuredCpuMsPerAssignment > 0 && m.MeasuredLinkBytesPerMs > 0, "measurements are still recorded for the log");
    }

    /// <summary>Control: the observations CAN move the split, so the fixed model's constancy is not a property of the fixture. This is also the mutant (adaptive on) that the determinism check must catch.</summary>
    [Fact]
    public void Adaptive_model_moves_the_split_with_observations()
    {
        var m = new MoeSplitCostModel(MoeSplitMode.Adaptive);
        int before = Plan(m);
        for (int i = 0; i < 20; i++) m.ObserveCpu(100 * 5.0, 100);    // CPU leg 5 ms per assignment: much slower than the prior
        int slow = Plan(m);
        Assert.NotEqual(before, slow);
        Assert.True(slow > before, "a slower CPU leg sends more experts to the GPU");
    }

    [Fact]
    public void Frozen_model_calibrates_on_prefill_sized_legs_then_stops_moving()
    {
        var m = new MoeSplitCostModel(MoeSplitMode.Frozen);
        for (int i = 0; i < 50; i++) m.ObserveCpu(1.0, 4);                     // decode-sized legs never calibrate
        Assert.False(m.Frozen);
        Assert.Equal(MoeSplitCostModel.PriorCpuMsPerAssignment, m.CpuMsPerAssignment);
        for (int i = 0; i < MoeSplitCostModel.CalibrationObservations; i++) m.ObserveCpu(100 * 0.5, 100);
        Assert.True(m.Frozen);
        double frozen = m.CpuMsPerAssignment;
        Assert.Equal(0.5, frozen, 6);
        int plan = Plan(m);
        foreach (double per in new[] { 0.001, 9.0, 0.3 }) m.ObserveCpu(per * 100, 100);
        m.ObserveLink(9e9);
        Assert.Equal(frozen, m.CpuMsPerAssignment);
        Assert.Equal(plan, Plan(m));
        Assert.NotEqual(frozen, m.MeasuredCpuMsPerAssignment);                  // still recorded for the log
    }

    /// <summary>
    /// #2270: the calibration count is what a repeat test must wait on. A ring whose layout has few CPU layers does not freeze after one prefill (one leg per layer
    /// per chunk), and legs with an empty or small CPU part count for nothing, so "one prefill has run" does not mean "frozen".
    /// </summary>
    [Fact]
    public void Calibration_counts_only_prefill_sized_legs_and_freezes_at_the_eighth()
    {
        var m = new MoeSplitCostModel(MoeSplitMode.Frozen);
        m.ObserveCpu(1.0, 0);                                                  // no CPU part
        m.ObserveCpu(1.0, MoeSplitCostModel.CalibrationMinAssignments - 1);    // under the minimum
        Assert.Equal(0, m.CalibratedObservations);
        for (int i = 1; i < MoeSplitCostModel.CalibrationObservations; i++)
        {
            m.ObserveCpu(MoeSplitCostModel.CalibrationMinAssignments * 0.2, MoeSplitCostModel.CalibrationMinAssignments);
            Assert.Equal(i, m.CalibratedObservations);
            Assert.False(m.Frozen);
        }
        m.ObserveCpu(MoeSplitCostModel.CalibrationMinAssignments * 0.2, MoeSplitCostModel.CalibrationMinAssignments);
        Assert.True(m.Frozen);
        Assert.Equal(MoeSplitCostModel.CalibrationObservations, m.CalibratedObservations);
    }

    /// <summary>Control: before it freezes the frozen model does move with timing (so the freeze, not the fixture, is what holds it still).</summary>
    [Fact]
    public void Frozen_model_moves_while_calibrating()
    {
        var m = new MoeSplitCostModel(MoeSplitMode.Frozen);
        int before = Plan(m);
        m.ObserveCpu(100 * 5.0, 100);
        Assert.NotEqual(before, Plan(m));
    }

    [Theory]
    [InlineData(null, 1)]          // James, 2026-12-13: frozen is the default
    [InlineData("", 1)]
    [InlineData("no-such-mode", 1)]
    [InlineData("Adaptive", 0)]
    [InlineData("frozen", 1)]
    [InlineData("FIXED", 2)]
    public void Env_value_selects_the_mode(string? v, int expected) => Assert.Equal((MoeSplitMode)expected, MoeSplitCostModel.Parse(v));   // 0 adaptive, 1 frozen, 2 fixed

    /// <summary>A model in the process default behaves as the default must: after calibration a slower CPU leg no longer moves the split (adaptive, the previous default, moves it), and the log names the mode.</summary>
    [Fact]
    public void Default_model_stops_following_timing_after_calibration()
    {
        static bool StopsMoving(MoeSplitCostModel m)
        {
            for (int i = 0; i < MoeSplitCostModel.CalibrationObservations; i++) m.ObserveCpu(100 * 0.05, 100);
            int plan = Plan(m);
            for (int i = 0; i < 20; i++) m.ObserveCpu(100 * 5.0, 100);
            return Plan(m) == plan;
        }
        Assert.True(StopsMoving(new MoeSplitCostModel(MoeSplitCostModel.Parse(null))));
        Assert.False(StopsMoving(new MoeSplitCostModel(MoeSplitMode.Adaptive)));
        Assert.Contains("frozen (default)", new MoeSplitCostModel(MoeSplitCostModel.Parse(null)).Describe());
        Assert.DoesNotContain("(default)", new MoeSplitCostModel(MoeSplitMode.Adaptive).Describe());
        Assert.DoesNotContain("(default)", new MoeSplitCostModel(MoeSplitMode.Fixed).Describe());
    }
}
