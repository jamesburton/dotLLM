using DotLLM.Vulkan.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// CPU-only tests of the PQ2_0 small-n routing decision (#2090). With <c>DOTLLM_VK_SMALLROW_GEMV=0</c> every projection of a hybrid forward must run ONE
/// GEMM route whatever the row count; the PQ2_0 arm used to ignore the switch, so a 5..12-row serial prefill ran the multi-column GEMV while the stacked
/// 67-row one ran the GEMM (a 2.5e-3 logits difference on Bonsai 2 2B where bit identity is required).
/// </summary>
public class PQ2_0SmallNDispatchSelectTests
{
    private const int MultiMax = 16, HostMax = int.MaxValue, Cols = 16, Loop = 4;

    private static PQ2_0SmallNDispatch.Route Select(int n, bool smallRow = true, int multiMax = MultiMax, int host = HostMax, int cols = Cols, int loop = Loop)
        => PQ2_0SmallNDispatch.Select(n, multiMax, host, cols, loop, smallRow);

    [Theory]
    [InlineData(1, PQ2_0SmallNDispatch.Route.Gemv)]
    [InlineData(2, PQ2_0SmallNDispatch.Route.MultiColumn)]
    [InlineData(5, PQ2_0SmallNDispatch.Route.MultiColumn)]
    [InlineData(16, PQ2_0SmallNDispatch.Route.MultiColumn)]
    [InlineData(17, PQ2_0SmallNDispatch.Route.Gemm)]
    [InlineData(67, PQ2_0SmallNDispatch.Route.Gemm)]
    public void Default_RoutesByRowCount(int n, PQ2_0SmallNDispatch.Route expected) => Assert.Equal(expected, Select(n));

    /// <summary>The #2090 contract: switch off, one GEMM route for every n above 1 (n = 1 stays the decode GEMV).</summary>
    [Theory]
    [InlineData(1, PQ2_0SmallNDispatch.Route.Gemv)]
    [InlineData(2, PQ2_0SmallNDispatch.Route.Gemm)]
    [InlineData(5, PQ2_0SmallNDispatch.Route.Gemm)]
    [InlineData(12, PQ2_0SmallNDispatch.Route.Gemm)]
    [InlineData(16, PQ2_0SmallNDispatch.Route.Gemm)]
    [InlineData(67, PQ2_0SmallNDispatch.Route.Gemm)]
    public void SmallRowSwitchOff_IsOneGemmRoute(int n, PQ2_0SmallNDispatch.Route expected) => Assert.Equal(expected, Select(n, smallRow: false));

    /// <summary>The GEMV loop is also a small-row route: with the switch off it must not be taken where the multi-column kernel is unavailable.</summary>
    [Theory]
    [InlineData(3, true, PQ2_0SmallNDispatch.Route.GemvLoop)]
    [InlineData(3, false, PQ2_0SmallNDispatch.Route.Gemm)]
    public void LoopRoute_FollowsTheSwitch(int n, bool smallRow, PQ2_0SmallNDispatch.Route expected)
        => Assert.Equal(expected, Select(n, smallRow, multiMax: 0));

    [Fact]
    public void HostAndKernelCaps_StillBoundTheMultiColumnRange()
    {
        Assert.Equal(PQ2_0SmallNDispatch.Route.Gemm, Select(9, host: 8));
        Assert.Equal(PQ2_0SmallNDispatch.Route.MultiColumn, Select(8, host: 8));
        Assert.Equal(PQ2_0SmallNDispatch.Route.Gemm, Select(9, cols: 8));
        Assert.Equal(PQ2_0SmallNDispatch.Route.Gemm, Select(9, multiMax: 8));
    }
}
