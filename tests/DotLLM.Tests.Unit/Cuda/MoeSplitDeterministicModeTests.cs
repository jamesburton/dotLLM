using DotLLM.Core.Configuration;
using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>#2369 / #2270: <c>DOTLLM_DETERMINISTIC=1</c> selects the cross-process-repeatable CUDA expert split (<c>fixed</c>); an explicit <c>DOTLLM_CUDA_MOE_SPLIT</c> wins. Pure parsing: no device.</summary>
public sealed class MoeSplitDeterministicModeTests
{
    [Fact]
    public void Default_IsFrozen_AndTheModePicksFixed_AndAnExplicitValueWins()
    {
        using (DeterministicMode.Override(false))
        {
            Assert.Equal(MoeSplitMode.Frozen, MoeSplitCostModel.Parse(null));
            Assert.Equal(MoeSplitMode.Fixed, MoeSplitCostModel.Parse("fixed"));
        }
        using (DeterministicMode.Override(true))
        {
            Assert.Equal(MoeSplitMode.Fixed, MoeSplitCostModel.Parse(null));
            Assert.Equal(MoeSplitMode.Fixed, MoeSplitCostModel.Parse(""));
            Assert.Equal(MoeSplitMode.Adaptive, MoeSplitCostModel.Parse("adaptive"));
            Assert.Equal(MoeSplitMode.Frozen, MoeSplitCostModel.Parse("frozen"));
        }
    }
}
