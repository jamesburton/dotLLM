using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The CUDA dense hosts' LoRA stage-1 scratch sizing policy (#2143), pure, so it runs without a GPU: <see cref="CudaForwardState.ChooseLoraRankCapacity"/> grows to exactly the staged rank (no cap), keeps
/// its columns for ordinary rank switches (no reallocation churn), and gives back the columns of a far larger adapter at the next regrow instead of paying capacity x maxRank x 2 bytes forever.
/// </summary>
public sealed class CudaLoraRankScratchSizingTests
{
    private const int D = CudaForwardState.DefaultLoraRank;

    [Theory]
    [InlineData(D, 1, D)]          // ordinary adapter: the default columns
    [InlineData(D, D, D)]
    [InlineData(D, 257, 257)]      // above the old cap: grows to exactly the rank
    [InlineData(D, 300, 300)]
    [InlineData(D, 4096, 4096)]
    [InlineData(300, 8, 300)]      // 300 then 8: 256 is not below 300/4, keep (no churn)
    [InlineData(300, 0, 300)]
    [InlineData(1024, 8, 1024)]    // 256 is not below 1024/4 = 256: keep
    [InlineData(1028, 8, D)]       // far larger than needed (256 < 1028/4 = 257): back to the default floor
    [InlineData(4096, 8, D)]
    [InlineData(4096, 0, D)]       // base-only traffic after a rank-4096 adapter (active rank reset to 0): the next regrow gives the columns back
    [InlineData(1028, 0, D)]
    [InlineData(4096, 600, 600)]   // shrink to the active rank when it is above the floor
    [InlineData(4096, 1100, 4096)] // 1100 is not below 4096/4 = 1024: keep
    [InlineData(4096, 5000, 5000)] // grow again
    public void ChooseLoraRankCapacity_GrowsExactly_ShrinksWithHysteresis(int current, int needed, int expected)
        => Assert.Equal(expected, CudaForwardState.ChooseLoraRankCapacity(current, needed));

    [Fact]
    public void ChooseLoraRankCapacity_NeverBelowTheActiveRankOrTheFloor()
    {
        foreach (int current in new[] { 1, 32, D, 300, 1000, 1025, 4096, 65536 })
            foreach (int needed in new[] { 0, 1, 8, 33, D, 257, 300, 1024, 4096, 70000 })
            {
                int c = CudaForwardState.ChooseLoraRankCapacity(current, needed);
                Assert.True(c >= needed, $"current {current}, needed {needed}: {c} columns cannot hold the active adapter");
                Assert.True(c >= Math.Min(current, D), $"current {current}, needed {needed}: {c} dropped below the floor");
                Assert.True(c == current || c == needed || c == D, $"current {current}, needed {needed}: {c} is none of current / needed / floor");
            }
    }

    [Fact]
    public void LoraTmpBytes_IsCapacityTimesRankHalves_In64Bit()
    {
        Assert.Equal(1L * 300 * 2, CudaForwardState.LoraTmpBytes(1, 300));
        Assert.Equal(16384L * 4096 * 2, CudaForwardState.LoraTmpBytes(16384, 4096));          // 128 MiB
        Assert.Equal(262144L * 65536 * 2, CudaForwardState.LoraTmpBytes(262144, 65536));      // 32 GiB: no int overflow
    }
}
