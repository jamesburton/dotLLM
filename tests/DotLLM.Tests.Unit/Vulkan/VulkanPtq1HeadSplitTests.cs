using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2081: the all-row LM head of a PTQ1_0 model is one un-budgeted submission on the untiled PTQ1_0 GEMM (~6 ms per row on a 248k vocabulary), which the
/// driver kills past ~1.5 s (VK_ERROR_DEVICE_LOST). The head is now split into row slices, one submission each. Skips when the Bonsai 2.5 27B PTQ1_0 file
/// (<c>DOTLLM_BONSAI25_27B_PTQ1_0_GGUF</c> or the HF cache) is absent. #2096: the head GEMM arm is chosen from the whole head, so the tiled arm is bit-identical split or not.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanPtq1HeadSplitTests(ITestOutputHelper output)
{
    private static readonly int[] Prompt = [.. Enumerable.Range(0, 200).Select(i => 1000 + i * 37 % 5000)];

    private static string? FindFile() =>
        TestFixtureResolver.ResolveFile("DOTLLM_BONSAI25_27B_PTQ1_0_GGUF", "prism-ml", "Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf").Path;

    private static unsafe float[] AllRows(VulkanQwen3HybridDenseTransformerModel model, int vocab, out int submissions)
    {
        model.ResetSequenceState();
        int[] pos = [.. Enumerable.Range(0, Prompt.Length)];
        using ITensor logits = model.Forward(Prompt, pos, -1, kvCache: null, gdnState: null, mtpState: null);
        submissions = model.LastHeadSubmissionsForTest;
        var all = new float[logits.Shape[0] * vocab];
        new ReadOnlySpan<float>((float*)logits.DataPointer, all.Length).CopyTo(all);
        return all;
    }

    [SkippableFact]
    public void SplitHead_IsBitIdenticalToUnsplit_AndUsesMoreSubmissions()
    {
        string? path = FindFile();
        Skip.If(path is null, "Bonsai 2.5 27B PTQ1_0 GGUF not found.");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        int savedRows = VulkanQwen3HybridDenseTransformerModel.Ptq1HeadRowsPerSubmit;
        try
        {
            using var gguf = GgufFile.Open(path!);
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            using var device = VulkanDevice.Create();
            using var model = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spvDir);
            Skip.IfNot(model.Weights.OutputDeviceQuantType == DotLLM.Core.Configuration.QuantizationType.PTQ1_0, "head is not PTQ1_0");
            Assert.True(model.TrySetAllRowLogitsLimit(Prompt.Length));

            // The logits buffer is reused between forwards, so a slice that wrote the wrong rows would be hidden by the previous run's correct values. Poison it
            // with a different prompt first, and run the SPLIT arm before the unsplit reference.
            VulkanQwen3HybridDenseTransformerModel.Ptq1HeadRowsPerSubmit = 0;
            var poison = Prompt.Select(t => t + 17).ToArray();
            model.ResetSequenceState();
            using (model.Forward(poison, [.. Enumerable.Range(0, poison.Length)], -1, kvCache: null, gdnState: null, mtpState: null)) { }

            VulkanQwen3HybridDenseTransformerModel.Ptq1HeadRowsPerSubmit = 64;      // 200 rows -> 64 + 64 + 64 + 8
            var split = AllRows(model, config.VocabSize, out int splitSubs);
            VulkanQwen3HybridDenseTransformerModel.Ptq1HeadRowsPerSubmit = 0;       // unsplit reference
            var whole = AllRows(model, config.VocabSize, out int wholeSubs);
            output.WriteLine($"head submissions: unsplit {wholeSubs}, split {splitSubs}");

            Assert.Equal(1, wholeSubs);
            Assert.Equal(4, splitSubs);     // a mutant that never splits stays at 1
            Assert.Equal(whole.Length, split.Length);
            for (int i = 0; i < whole.Length; i++)
                Assert.True(BitConverter.SingleToUInt32Bits(whole[i]) == BitConverter.SingleToUInt32Bits(split[i]), $"logit {i}: {whole[i]:G9} vs {split[i]:G9}");
        }
        finally { VulkanQwen3HybridDenseTransformerModel.Ptq1HeadRowsPerSubmit = savedRows; }
    }
}
