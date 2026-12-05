using Xunit;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// Test classes that flip process-wide <c>VulkanQwen3MoeHybridTransformerModel</c> static switches (<c>KQuantV2</c>, <c>TokenGroupedEnabled</c>, ...) join this
/// collection. <c>DisableParallelization</c> keeps the collection from running beside any other (including the <c>VulkanKernels</c> tests that assert on those
/// paths), so a mid-run flip cannot change what a concurrent test records (#2239).
/// </summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class QwenMoeVulkanSwitchCollection
{
    /// <summary>The collection name used by <c>[Collection(...)]</c>.</summary>
    public const string Name = "QwenMoeVulkanSwitches";
}
