using DotLLM.Core.Configuration;
using DotLLM.Core.Moe;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// CPU-only checks of the Qwen4-Exp CUDA host's expert placement and pinning (#2184 review): admission before allocation in every offload mode, and the
/// merged page-locked runs. No GPU needed: the planner is a pure function of the byte counts.
/// </summary>
public sealed class CudaQwen4ExpPlacementTests
{
    private const long Gib = 1L << 30, Mib = 1L << 20;

    // The released Qwen4-35B-A3B UD-Q4_K_M on a 12 GB card: 40 layers, ~0.84 GiB of routed experts per layer, ~33.5 GB in all.
    private static long[] Routed35B() => Enumerable.Repeat(840 * Mib, 40).ToArray();
    private const long Weights35B = 33 * Gib + 512 * Mib, Free12G = 11 * Gib, Reserve = 512 * Mib + 512 * Mib;

    /// <summary>
    /// B1: <c>--moe-offload off</c> keeps every expert resident, so a model that does not fit is refused before any allocation, naming the offload switches,
    /// instead of spilling through WDDM or failing part-way through the upload.
    /// </summary>
    [Fact]
    public void Off_RefusesAModelThatDoesNotFit_NamingTheOffloadSwitches()
    {
        var ex = Assert.Throws<DeviceMemoryAdmissionException>(() =>
            CudaQwen3MoeHybridTransformerModel.PlanAndAdmit(new MoeOffloadOptions { Mode = MoeOffloadMode.Off }, Routed35B(), Weights35B, Free12G, Reserve, ringBytes: 0, out _));
        Assert.Contains("--cpu-moe", ex.Message);
        Assert.Contains("--n-cpu-moe", ex.Message);
        Assert.Contains("auto", ex.Message);
    }

    /// <summary>Every other mode is admitted too, but offloads first: auto and an explicit count place enough experts on the CPU to fit; a model that fits stays resident in off.</summary>
    [Fact]
    public void OtherModes_PlaceExpertsOnTheCpu_ToFit_AndOffKeepsAFittingModelResident()
    {
        int auto = CudaQwen3MoeHybridTransformerModel.PlanAndAdmit(MoeOffloadOptions.Default, Routed35B(), Weights35B, Free12G, Reserve, ringBytes: 0, out long kept);
        Assert.True(auto > 0 && kept > 0, "auto must move experts to the CPU");
        Assert.Equal(MoeOffloadOptions.AllLayers, CudaQwen3MoeHybridTransformerModel.PlanAndAdmit(
            new MoeOffloadOptions { CpuMoeLayers = MoeOffloadOptions.AllLayers }, Routed35B(), Weights35B, Free12G, Reserve, 0, out _));
        Assert.Equal(0, CudaQwen3MoeHybridTransformerModel.PlanAndAdmit(
            new MoeOffloadOptions { Mode = MoeOffloadMode.Off }, Routed35B(), Weights35B, 64 * Gib, Reserve, 0, out _));
    }

    /// <summary>An explicit CPU placement whose remaining device weights still do not fit is refused as well (the old guard only skipped off).</summary>
    [Fact]
    public void ExplicitPlacement_ThatStillDoesNotFit_IsRefused()
    {
        Assert.Throws<DeviceMemoryAdmissionException>(() =>
            CudaQwen3MoeHybridTransformerModel.PlanAndAdmit(new MoeOffloadOptions { CpuMoeLayers = 1 }, Routed35B(), Weights35B, Free12G, Reserve, 0, out _));
    }

    /// <summary>S2: banks of neighbouring layers share pages and merge into one run; a gap of unlocked tensors between them leaves two runs (not one envelope).</summary>
    [Fact]
    public void MergePageRuns_MergesTouchingBanks_AndKeepsGapsUnlocked()
    {
        const long P = 4096;
        var runs = CudaMoeExpertStream.MergePageRuns(
        [
            (10 * P + 100, 20 * P + 50),     // gate bank
            (20 * P + 50, 30 * P),           // up bank, shares page 20 with the gate bank
            (30 * P, 40 * P - 1),            // down bank, touches
            (100 * P + 7, 110 * P),          // next layer, far away (attention tensors in between)
        ]);
        Assert.Equal(2, runs.Count);
        Assert.Equal((10 * P, 40 * P), runs[0]);
        Assert.Equal((100 * P, 110 * P), runs[1]);
        long envelope = 110 * P - 10 * P, locked = runs.Sum(r => r.End - r.Start);
        Assert.True(locked < envelope, "the merged runs must lock less than the lowest-to-highest envelope");
        Assert.Empty(CudaMoeExpertStream.MergePageRuns([]));
    }
}
