using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2369: the rows per forward of the Vulkan qwen4exp scratch are 2048 only when free device memory admits them, and a prompt over 1024 tokens chunked at 1024
/// is not bit-identical to the same prompt chunked at 2048 (measured on Strix Halo, 3000 tokens: the very first prefill logits hash differs). So under
/// <see cref="DeterministicMode"/> the choice must not depend on free memory. Pure planning logic: no device.
/// </summary>
public sealed class Qwen4ExpDeterministicRowsTests
{
    private const long Gib = 1L << 30;

    [Fact]
    public void WithoutTheMode_AMachineWithRoomChoosesTheWideScratch()
    {
        // The control: with room to spare the default is 2048, so the pin below is a real change and the test can fail.
        using var _ = DeterministicMode.Override(false);
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_PLANNED_ROWS") is not null) return;   // an explicit override pins both arms; nothing to compare
        var (rows, _) = Qwen4ExpResidencyPlan.ChoosePlannedRows(Qwen4ExpResidencyPlan.PlannedRowsOverride(), 32768, 96 * Gib, 22 * Gib, 0, 0, 1 * Gib);
        Assert.Equal(Qwen4ExpResidencyPlan.WidePlannedRows, rows);
    }

    [Fact]
    public void WithTheMode_RoomOrNoRoom_TheRowsAreTheBase()
    {
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_PLANNED_ROWS") is not null) return;
        using var _ = DeterministicMode.Override(true);
        var roomy = Qwen4ExpResidencyPlan.ChoosePlannedRows(Qwen4ExpResidencyPlan.PlannedRowsOverride(), 32768, 96 * Gib, 22 * Gib, 0, 0, 1 * Gib);
        var tight = Qwen4ExpResidencyPlan.ChoosePlannedRows(Qwen4ExpResidencyPlan.PlannedRowsOverride(), 32768, 96 * Gib, 22 * Gib, 70 * Gib, 0, 1 * Gib);
        Assert.Equal(Qwen4ExpResidencyPlan.BasePlannedRows, roomy.Rows);
        Assert.Equal(roomy.Rows, tight.Rows);
        Assert.Equal(Qwen4ExpResidencyPlan.BasePlannedRows, Qwen4ExpResidencyPlan.PlannedRows(32768));
    }
}
