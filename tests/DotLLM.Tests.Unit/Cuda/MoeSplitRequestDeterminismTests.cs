using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2270, CPU only: which cost model a request plans its GPU/CPU expert split with. A greedy deterministic request (temperature 0) plans with constants, so its split
/// is a pure function of the routing and its logits repeat across processes; a sampled request keeps the timed (frozen) split. The 3060 measurement is the proof on
/// hardware (identical logits hashes across processes at temp 0); this guards the selection and that the constants really ignore timing.
/// </summary>
public sealed class MoeSplitRequestDeterminismTests
{
    private static readonly MoeSplitCostModel Fixed = new(MoeSplitMode.Fixed);

    [Fact]
    public void GreedyRequest_UsesTheFixedModel_UnderTheFrozenProcessMode()
    {
        var frozen = new MoeSplitCostModel(MoeSplitMode.Frozen);
        Assert.Same(Fixed, MoeSplitCostModel.ForRequest(frozen, Fixed, explicitByEnvironment: false, greedyDeterministic: true));
    }

    [Fact]
    public void SampledRequest_KeepsTheTimedSplit()
    {
        var frozen = new MoeSplitCostModel(MoeSplitMode.Frozen);
        var adaptive = new MoeSplitCostModel(MoeSplitMode.Adaptive);
        Assert.Same(frozen, MoeSplitCostModel.ForRequest(frozen, Fixed, false, greedyDeterministic: false));
        Assert.Same(adaptive, MoeSplitCostModel.ForRequest(adaptive, Fixed, false, greedyDeterministic: false));
    }

    [Fact]
    public void AnExplicitEnvironmentMode_WinsOverTheRequest()
    {
        var frozen = new MoeSplitCostModel(MoeSplitMode.Frozen);
        Assert.Same(frozen, MoeSplitCostModel.ForRequest(frozen, Fixed, explicitByEnvironment: true, greedyDeterministic: true));
        Assert.True(MoeSplitCostModel.IsExplicit("frozen") && MoeSplitCostModel.IsExplicit("FIXED") && MoeSplitCostModel.IsExplicit("adaptive"));
        Assert.False(MoeSplitCostModel.IsExplicit(null) || MoeSplitCostModel.IsExplicit("") || MoeSplitCostModel.IsExplicit("fast"));
    }

    [Fact]
    public void FixedModel_PlansTheSameSplit_WhateverTheTimedModelHasMeasured()
    {
        var offsets = new int[65];
        var rng = new Random(2270);
        for (int e = 0; e < 64; e++) offsets[e + 1] = offsets[e] + rng.Next(0, 40);
        var timed = new MoeSplitCostModel(MoeSplitMode.Frozen);
        const double expertBytes = 6e6;
        int Plan(MoeSplitCostModel m) => CudaMoeExpertStream.PlanSplit(offsets, 64, 0, expertBytes / m.LinkBytesPerMs, m.CpuMsPerAssignment);
        int before = Plan(Fixed);
        // The timed model is calibrated by wildly different measurements; the fixed one must not move.
        for (int i = 0; i < 12; i++) timed.ObserveCpu(ms: 400.0 * (i + 1), assignments: 100);
        timed.ObserveLink(1e5);
        Assert.NotEqual(Plan(Fixed), Plan(timed));   // premise: the measurements would have changed the split
        Assert.Equal(before, Plan(Fixed));
        var chosen = MoeSplitCostModel.ForRequest(timed, Fixed, false, true);
        Assert.Equal(before, Plan(chosen));
    }
}
