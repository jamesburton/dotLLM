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
        var m = new MoeSplitCostModel(adaptive: false);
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
        var m = new MoeSplitCostModel(adaptive: true);
        int before = Plan(m);
        for (int i = 0; i < 20; i++) m.ObserveCpu(100 * 5.0, 100);    // CPU leg 5 ms per assignment: much slower than the prior
        int slow = Plan(m);
        Assert.NotEqual(before, slow);
        Assert.True(slow > before, "a slower CPU leg sends more experts to the GPU");
    }

    [Fact]
    public void Default_is_fixed_unless_the_environment_asks()
    {
        Assert.Equal(string.Equals(Environment.GetEnvironmentVariable("DOTLLM_CUDA_MOE_SPLIT"), "adaptive", StringComparison.OrdinalIgnoreCase), MoeSplitCostModel.AdaptiveByDefault);
    }
}
