using DotLLM.Core.Configuration;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2428: <c>DOTLLM_VRAM_BUDGET_MB</c> on a unified-memory device. The measured free memory there also drops with host allocations (the CPU
/// tail of a split), so the baseline-delta charge refused every split; ledger mode charges only recorded device allocations. Runs without a GPU.
/// Serialised in the CUDA collection because it sets the process-wide budget variable.
/// </summary>
[Collection(CudaCollection.Name)]
public sealed class DeviceMemoryBudgetLedgerTests
{
    private const long GiB = 1L << 30;

    [Fact]
    public void LedgerArithmetic_IgnoresHostAllocations_TheBaselineDeltaDoesNot()
    {
        // A 12 GiB simulated card; the process holds 10 GiB of device weights and 16 GiB of host-side tail weights on a 64 GiB UMA machine.
        long baselineFree = 60 * GiB, freeNow = baselineFree - 10 * GiB - 16 * GiB;
        Assert.Equal(2 * GiB, DeviceMemoryBudget.SimulatedFreeFromLedger(12 * GiB, 10 * GiB, freeNow));
        // The old charge counts the host tail as device usage: 12 - 26 < 0, nothing is free, every split is refused.
        Assert.Equal(0, DeviceMemoryBudget.SimulatedFree(12 * GiB, baselineFree, freeNow));
    }

    [Fact]
    public void LedgerMode_ChargesRecordedAllocationsOnly_AndFreesGiveBack()
    {
        const int dev = 91;   // an ordinal no test hardware uses
        string? old = Environment.GetEnvironmentVariable(DeviceMemoryBudget.SimulatedBudgetEnvVar);
        try
        {
            Environment.SetEnvironmentVariable(DeviceMemoryBudget.SimulatedBudgetEnvVar, "12288");
            DeviceMemoryBudget.SetLedgerMode(dev, true);
            long free = 40 * GiB;   // measured free is irrelevant to the charge (host allocations move it), only the cap on it
            Assert.Equal(12 * GiB, DeviceMemoryBudget.ClampSimulatedFree(dev, free));
            DeviceMemoryBudget.RecordDeviceAllocation(dev, 9 * GiB);
            Assert.Equal(3 * GiB, DeviceMemoryBudget.ClampSimulatedFree(dev, free));
            Assert.Equal(3 * GiB, DeviceMemoryBudget.ClampSimulatedFree(dev, free - 20 * GiB));   // a 20 GiB host allocation changes nothing
            DeviceMemoryBudget.RecordDeviceAllocation(dev, -4 * GiB);
            Assert.Equal(7 * GiB, DeviceMemoryBudget.ClampSimulatedFree(dev, free));
            DeviceMemoryBudget.SetLedgerMode(dev, false);   // off: the baseline-delta path again
        }
        finally
        {
            DeviceMemoryBudget.SetLedgerMode(dev, false);
            Environment.SetEnvironmentVariable(DeviceMemoryBudget.SimulatedBudgetEnvVar, old);
        }
    }
}
