using DotLLM.Core.Vision;
using DotLLM.Models.Vision;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vision;

/// <summary>
/// Load ledger of the Vulkan Qwen3-VL encoder (issue #2073, CLAUDE.md rule 3): which mmproj tensors reach the device through the model weight route
/// (<see cref="VulkanWeightImportPolicy"/>: DirectStorage or zero-copy import) and which are copied through the staging ring. Needs the <c>gpu</c> lock.
/// </summary>
[Collection(GpuCollection.Name)]
[Trait("Category", "Heavy")]
public sealed class BonsaiVulkanVisionLoadLedgerTests
{
    private readonly ITestOutputHelper _out;
    public BonsaiVulkanVisionLoadLedgerTests(ITestOutputHelper output) => _out = output;

    private (long Direct, int DirectN, long Imported, int ImportedN, long Staged, int StagedN, double Ms, string Reason, string Decline, long Weight, string Staged2) Measure(VisionEmbedPrecision arm)
    {
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        string mm = BonsaiVisionFixtures.ResolveMmproj();
        string spv = BonsaiVulkanVisionKernelTests.ResolveSpvDir() ?? "";
        Skip.If(spv.Length == 0, "Vulkan SPV directory not found.");
        using var dev = VulkanDevice.Create();
        VulkanWeightImportPolicy.Reset();
        VulkanWeightImportPolicy.BeginModelLoad();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var enc = VulkanQwenVlVisionEncoder.Load(dev, mm, spv, ImageOverLimit.Refuse, arm);
        double ms = sw.Elapsed.TotalMilliseconds;
        return (VulkanWeightImportPolicy.DirectBytes, VulkanWeightImportPolicy.DirectTensorCount, VulkanWeightImportPolicy.ImportedBytes, VulkanWeightImportPolicy.ImportedTensorCount,
            VulkanWeightImportPolicy.StagedBytes, VulkanWeightImportPolicy.StagedTensorCount, ms, VulkanWeightImportPolicy.LastFallbackReason, VulkanWeightImportPolicy.FirstDirectDecline, enc.WeightBytes,
            $"encoder: route {enc.DirectOrImportedBytes / 1048576.0:F2} MiB, staged {enc.StagedBytes / 1048576.0:F3} MiB in {enc.StagedTensors.Count} tensors: " +
            string.Join("; ", enc.StagedTensors.GroupBy(x => x.Reason).Select(g => $"{g.Count()} x [{g.Key}] = {g.Sum(x => x.Bytes) / 1024.0:F1} KiB")));
    }

    [SkippableFact]
    public void Report_LoadLedger()
    {
        // "forced staging" (DOTLLM_VULKAN_DISABLE_HOST_IMPORT=1: every tensor through the ring) is the all-copied baseline the weight route is compared with.
        foreach (bool forceStaging in new[] { true, false })
        foreach (var arm in new[] { VisionEmbedPrecision.BF16, VisionEmbedPrecision.F32 })
            for (int rep = 0; rep < 3; rep++)
            {
                Environment.SetEnvironmentVariable("DOTLLM_VULKAN_DISABLE_HOST_IMPORT", forceStaging ? "1" : null);
                (long Direct, int DirectN, long Imported, int ImportedN, long Staged, int StagedN, double Ms, string Reason, string Decline, long Weight, string Staged2) m;
                try { m = Measure(arm); } finally { Environment.SetEnvironmentVariable("DOTLLM_VULKAN_DISABLE_HOST_IMPORT", null); }
                _out.WriteLine($"LEDGER forceStaging={forceStaging} arm={arm} rep={rep}: load {m.Ms:F0} ms | direct {m.DirectN} tensors {m.Direct / 1048576.0:F2} MiB | imported {m.ImportedN} tensors {m.Imported / 1048576.0:F2} MiB | staged {m.StagedN} tensors {m.Staged / 1048576.0:F2} MiB | resident weights {m.Weight / 1048576.0:F2} MiB | last fallback '{m.Reason}' first direct decline '{m.Decline}' | {m.Staged2}");
            }
    }

    /// <summary>
    /// Rule 3 gate: where the weight route is live (DirectStorage on Windows UMA, or the zero-copy import), every mmproj tensor of 64 KiB or more goes through it and the only
    /// bytes copied through the staging ring are (a) the BF16-converted patch kernel (fold of two F32 kernels, 1.69 MiB) and position table (5.06 MiB), which are not the source
    /// bytes, and (b) the 221 F32 bias / norm vectors under <c>DirectMinTensorBytes</c> (1.56 MiB in total, every model's small vectors take that same policy path).
    /// Kills: a loader that stages the Q8_0 / F16 matrices (581.6 MiB).
    /// </summary>
    [SkippableFact]
    public void MmprojMatrices_TakeTheWeightRoute_NotTheStagingRing()
    {
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        string mm = BonsaiVisionFixtures.ResolveMmproj();
        string spv = BonsaiVulkanVisionKernelTests.ResolveSpvDir() ?? "";
        Skip.If(spv.Length == 0, "Vulkan SPV directory not found.");
        using var dev = VulkanDevice.Create();
        VulkanWeightImportPolicy.Reset();
        using var enc = VulkanQwenVlVisionEncoder.Load(dev, mm, spv, ImageOverLimit.Refuse, VisionEmbedPrecision.BF16);
        bool routeLive = VulkanWeightImportPolicy.DirectTierActive(dev) || VulkanWeightImportPolicy.ImportedTensorCount > 0;
        Skip.IfNot(routeLive, "neither DirectStorage nor the host import is available on this device: every tensor stages by policy.");
        _out.WriteLine($"route {enc.DirectOrImportedBytes / 1048576.0:F2} MiB, staged {enc.StagedBytes / 1048576.0:F3} MiB in {enc.StagedTensors.Count} tensors");
        Assert.True(enc.DirectOrImportedBytes >= 580L * 1048576, $"only {enc.DirectOrImportedBytes / 1048576.0:F1} MiB went through the weight route");
        Assert.All(enc.StagedTensors, t => Assert.True(t.Bytes < 65536 || t.Reason.Contains("not the source bytes", StringComparison.Ordinal), $"{t.Name} ({t.Bytes} B) staged: {t.Reason}"));
        Assert.True(enc.StagedBytes <= (long)(8.4 * 1048576), $"staged {enc.StagedBytes / 1048576.0:F2} MiB");
    }
}
