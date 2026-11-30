using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2082 on the real file: Bonsai 2.5 27B declares its 96 <c>ssm_alpha</c>/<c>ssm_beta</c> gates F32 although every value is exactly BF16. In every narrowing
/// mode (off, forced host narrowing, the Auto default that narrows a DirectStorage-loaded gate on the device) the logits must be BITWISE identical to the
/// F32-gate run; the byte accounting of each tier is asserted separately. Skips when the file (<c>DOTLLM_BONSAI_PQ2_0_GGUF</c> or the HF cache) is absent.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanBonsai25GdnGateNarrowingIdentityTests(ITestOutputHelper output)
{
    private static readonly int[] Prompt = [.. Enumerable.Range(0, 40).Select(i => 1000 + i * 37 % 5000)];

    private (float[] Logits, long LiveBytes, long StagedBytes, long Imported) Run(string path, bool narrow, bool auto = false)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var saved = VulkanQwen3MoeHybridWeights.GdnGateNarrowMode;
        VulkanQwen3MoeHybridWeights.GdnGateNarrowMode = auto ? DotLLM.Models.Architectures.GdnGateNarrowing.Mode.Auto : narrow ? DotLLM.Models.Architectures.GdnGateNarrowing.Mode.Force : DotLLM.Models.Architectures.GdnGateNarrowing.Mode.Off;
        try
        {
            using var gguf = GgufFile.Open(path);
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            using var device = VulkanDevice.Create();
            VulkanWeightImportPolicy.Reset();
            using var model = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spvDir);
            long live = device.TotalLiveBytes();
            long staged = VulkanWeightImportPolicy.StagedBytes;
            long imported = VulkanWeightImportPolicy.ImportedBytes + VulkanWeightImportPolicy.DirectBytes;   // zero-copy import or DirectStorage heap
            using var gdn = model.CreateGdnStateCache();
            var kv = model.CreateKvCache(Prompt.Length + 4);
            try
            {
                int[] pos = [.. Enumerable.Range(0, Prompt.Length)];
                using ITensor logits = model.Forward(Prompt, pos, -1, kv, gdn, mtpState: null);
                int rows = logits.Shape[0];
                var all = new float[rows * config.VocabSize];
                unsafe { new ReadOnlySpan<float>((float*)logits.DataPointer, all.Length).CopyTo(all); }
                return (all, live, staged, imported);
            }
            finally { (kv as IDisposable)?.Dispose(); }
        }
        finally { VulkanQwen3MoeHybridWeights.GdnGateNarrowMode = saved; }
    }

    [SkippableFact]
    public void NarrowedGates_GiveBitIdenticalLogits_AndAreAccountedStaged()
    {
        string? path = KnownTestFixtures.TernaryBonsai27B_Q2_0.Path;
        Skip.If(path is null, "Bonsai 2.5 27B PQ2_0-mtp GGUF not found.");
        var off = Run(path!, narrow: false);
        var on = Run(path!, narrow: true);
        output.WriteLine($"device live bytes: F32 gates {off.LiveBytes:N0}, narrowed {on.LiveBytes:N0}, saved {off.LiveBytes - on.LiveBytes:N0}");
        output.WriteLine($"staged source bytes: F32 gates {off.StagedBytes:N0}, narrowed {on.StagedBytes:N0}");
        Assert.Equal(off.Logits.Length, on.Logits.Length);
        for (int i = 0; i < off.Logits.Length; i++)
            Assert.True(BitConverter.SingleToUInt32Bits(off.Logits[i]) == BitConverter.SingleToUInt32Bits(on.Logits[i]), $"logit {i}: {off.Logits[i]:G9} vs {on.Logits[i]:G9}");
        // Accounting: every narrowed gate is a staged upload (NoteStaged with its F32 source size: 96 gates, 94,371,840 bytes on Bonsai 2.5), so the source-page
        // release (#438) sees it. Resident bytes depend on the import mode: with the zero-copy host import (default on UMA) the F32 gates alias the mapping and
        // narrowing ADDS a device-local copy (+47 MB); with DOTLLM_VULKAN_DISABLE_HOST_IMPORT=1 both arms stage and narrowing saves 47 MB. Printed above, not asserted.
        Assert.True(on.StagedBytes >= off.StagedBytes && on.StagedBytes >= 94_371_840, $"staged ledger {off.StagedBytes:N0} -> {on.StagedBytes:N0}");
        // Narrowed gates also halve the resident gate bytes when they are staged (47,185,920 on Bonsai 2.5); with the zero-copy import they cost that much extra.
        if (VulkanWeightImportPolicy.ImportedTensorCount == 0 && off.StagedBytes > 0 && on.StagedBytes == off.StagedBytes)
            Assert.Equal(47_185_920L, off.LiveBytes - on.LiveBytes);
    }

    /// <summary>
    /// The default policy against the REAL import decision: when the zero-copy import takes the F32 gates (default on this UMA box), Auto keeps the aliases, so
    /// the device holds exactly the bytes the opt-out run holds, with identical logits. When the import is unavailable it must narrow (saving 47,185,920).
    /// </summary>
    [SkippableFact]
    public void AutoMode_KeepsAliasedGates_WhenImportAccepts_AndCostsNoDeviceBytes()
    {
        string? path = KnownTestFixtures.TernaryBonsai27B_Q2_0.Path;
        Skip.If(path is null, "Bonsai 2.5 27B PQ2_0-mtp GGUF not found.");
        var off = Run(path!, narrow: false);
        var auto = Run(path!, narrow: false, auto: true);
        output.WriteLine($"imported bytes: off {off.Imported:N0}, auto {auto.Imported:N0}; live bytes: off {off.LiveBytes:N0}, auto {auto.LiveBytes:N0}; staged: off {off.StagedBytes:N0}, auto {auto.StagedBytes:N0}");
        for (int i = 0; i < off.Logits.Length; i++)
            Assert.True(BitConverter.SingleToUInt32Bits(off.Logits[i]) == BitConverter.SingleToUInt32Bits(auto.Logits[i]), $"logit {i}");
        if (off.Imported > 0)
        {
            Assert.Equal(off.LiveBytes, auto.LiveBytes);                 // alias kept: no extra device bytes
            Assert.Equal(off.StagedBytes, auto.StagedBytes);             // and nothing newly staged
        }
        else
            Assert.Equal(47_185_920L, off.LiveBytes - auto.LiveBytes);   // import unavailable: staged anyway, so Auto narrows
    }
}
