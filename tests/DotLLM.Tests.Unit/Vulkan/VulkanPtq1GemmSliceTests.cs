using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2109: on the untiled PTQ1_0 GEMM (no cooperative matrix / wave64, or <c>DOTLLM_VK_PTQ1_GEMM_LEGACY=1</c>) a direct all-row forward bypasses the engine's
/// 128-row prefill chunking, and a layer's three FFN GEMMs over 1024 rows were one ~1.5 s submission. They are now sliced across submissions. This runs the
/// untiled arm (the legacy switch is set for the model build) on a short prompt with a small slice size, so every submission stays well under a second, and
/// checks the sliced logits are bit-identical to the unsliced ones and that the slicing really happened. Skips when the Bonsai 2.5 27B PTQ1_0 file is absent.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanPtq1GemmSliceTests(ITestOutputHelper output)
{
    private static readonly int[] Prompt = [.. Enumerable.Range(0, 200).Select(i => 1000 + i * 37 % 5000)];

    private static string? FindFile() =>
        TestFixtureResolver.ResolveFile("DOTLLM_BONSAI25_27B_PTQ1_0_GGUF", "prism-ml", "Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf").Path;

    private static unsafe float[] AllRows(VulkanQwen3HybridDenseTransformerModel model, int vocab, int[] prompt, out long sliceSubs, out int layerSubs, out double longest)
    {
        model.ResetSequenceState();
        model.ResetLongestSubmissionForTest();
        long before = model.Ptq1GemmSliceSubmissions;
        int[] pos = [.. Enumerable.Range(0, prompt.Length)];
        using ITensor logits = model.Forward(prompt, pos, -1, kvCache: null, gdnState: null, mtpState: null);
        sliceSubs = model.Ptq1GemmSliceSubmissions - before;
        layerSubs = model.LastForwardLayerSubmissionsForTest;
        longest = model.LongestSubmissionSecondsForTest;
        var all = new float[logits.Shape[0] * vocab];
        new ReadOnlySpan<float>((float*)logits.DataPointer, all.Length).CopyTo(all);
        return all;
    }

    [SkippableFact]
    public void SlicedUntiledFfnGemms_AreBitIdenticalToUnsliced_AndSplitTheSubmissions()
    {
        string? path = FindFile();
        Skip.If(path is null, "Bonsai 2.5 27B PTQ1_0 GGUF not found.");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        int savedRows = VulkanQwen3HybridDenseTransformerModel.Ptq1GemmRowsPerSubmit;
        int savedHead = VulkanQwen3HybridDenseTransformerModel.Ptq1HeadRowsPerSubmit;
        string? savedLegacy = Environment.GetEnvironmentVariable("DOTLLM_VK_PTQ1_GEMM_LEGACY");
        try
        {
            Environment.SetEnvironmentVariable("DOTLLM_VK_PTQ1_GEMM_LEGACY", "1");   // read when the kernel is built: the untiled arm
            using var gguf = GgufFile.Open(path!);
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            using var device = VulkanDevice.Create();
            using var model = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spvDir);
            Skip.IfNot(model.Weights.OutputDeviceQuantType == DotLLM.Core.Configuration.QuantizationType.PTQ1_0, "head is not PTQ1_0");
            Assert.True(model.TrySetAllRowLogitsLimit(Prompt.Length));
            VulkanQwen3HybridDenseTransformerModel.Ptq1HeadRowsPerSubmit = 64;   // the head is already split (#2081); keep it small

            // Poison first with a different prompt, sliced arm before the unsliced reference, so a slice that wrote the wrong rows cannot hide behind the previous
            // run's correct buffer contents.
            VulkanQwen3HybridDenseTransformerModel.Ptq1GemmRowsPerSubmit = 0;
            var poison = Prompt.Select(t => t + 17).ToArray();
            AllRows(model, config.VocabSize, poison, out _, out _, out _);

            VulkanQwen3HybridDenseTransformerModel.Ptq1GemmRowsPerSubmit = 48;      // 200 rows -> 48 x 4 + 8, per projection
            var sliced = AllRows(model, config.VocabSize, Prompt, out long slicedSubs, out int slicedLayerSubs, out double slicedLongest);
            VulkanQwen3HybridDenseTransformerModel.Ptq1GemmRowsPerSubmit = 0;       // unsliced reference (~0.4 s per layer at 200 rows: under the cap)
            var whole = AllRows(model, config.VocabSize, Prompt, out long wholeSubs, out int wholeLayerSubs, out double wholeLongest);
            int layers = config.NumLayers;
            output.WriteLine($"slice submissions: unsliced {wholeSubs}, sliced {slicedSubs}; layer submissions: unsliced {wholeLayerSubs}, sliced {slicedLayerSubs}; " +
                             $"longest submission: unsliced {wholeLongest * 1000:F0} ms, sliced {slicedLongest * 1000:F0} ms");

            Assert.Equal(0, wholeSubs);
            // Every PTQ1_0 projection (FFN gate/up/down AND the token mixer's: GDN qkv/gate/out, attention q/k/v/o, #2123) is 5 submissions at 48 rows over 200:
            // one before the first slice + 4 between. A mutant that never slices is 0; one that slices only the FFN falls short by the mixer's share.
            long ptq1Gdn = 0, ptq1Attn = 0, ptq1Ffn = 0;
            var pt = DotLLM.Core.Configuration.QuantizationType.PTQ1_0;
            static int N(DotLLM.Core.Configuration.QuantizationType q, DotLLM.Core.Configuration.QuantizationType pt) => q == pt ? 1 : 0;
            foreach (var l in model.Weights.Layers)
            {
                ptq1Ffn += N(l.Ffn.GateDeviceQuantType, pt) + N(l.Ffn.UpDeviceQuantType, pt) + N(l.Ffn.DownDeviceQuantType, pt);
                if (l.Gdn is { } g) ptq1Gdn += N(g.QkvDeviceQuantType, pt) + N(g.GateDeviceQuantType, pt) + N(g.AlphaDeviceQuantType, pt) + N(g.BetaDeviceQuantType, pt) + N(g.OutDeviceQuantType, pt);
                if (l.Attention is { } a) ptq1Attn += N(a.QDeviceQuantType, pt) + N(a.KDeviceQuantType, pt) + N(a.VDeviceQuantType, pt) + N(a.ODeviceQuantType, pt);
            }
            output.WriteLine($"PTQ1_0 projections per forward: FFN {ptq1Ffn}, GDN {ptq1Gdn}, attention {ptq1Attn}");
            Assert.True(ptq1Gdn > 0, "no PTQ1_0 GDN projections: this test would not cover the GDN mixer");
            Assert.True(ptq1Attn > 0, "no PTQ1_0 attention projections: this test would not cover the attention mixer");
            Assert.Equal((ptq1Ffn + ptq1Gdn + ptq1Attn) * 5, slicedSubs);
            Assert.Equal(layers, slicedLayerSubs);            // sliced forwards run one layer per submission
            Assert.True(slicedLongest < 1.0, $"a sliced submission took {slicedLongest:F2} s");
            Assert.Equal(whole.Length, sliced.Length);
            for (int i = 0; i < whole.Length; i++)
                Assert.True(BitConverter.SingleToUInt32Bits(whole[i]) == BitConverter.SingleToUInt32Bits(sliced[i]), $"logit {i}: {whole[i]:G9} vs {sliced[i]:G9}");
        }
        finally
        {
            VulkanQwen3HybridDenseTransformerModel.Ptq1GemmRowsPerSubmit = savedRows;
            VulkanQwen3HybridDenseTransformerModel.Ptq1HeadRowsPerSubmit = savedHead;
            Environment.SetEnvironmentVariable("DOTLLM_VK_PTQ1_GEMM_LEGACY", savedLegacy);
        }
    }

    /// <summary>
    /// Opt-in ramp (<c>DOTLLM_PTQ1_SLICE_RAMP_ROWS</c>=N): one sliced all-row forward of N rows at the DEFAULT slice size on the untiled arm, reporting the longest
    /// single submission. Run it at 512, then 1024, with the GPU lock held; it asserts the 0.8 s target.
    /// </summary>
    [SkippableFact]
    public void SlicedUntiledForward_KeepsEverySubmissionUnderTheTarget_AtTheRampRows()
    {
        Skip.IfNot(int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_PTQ1_SLICE_RAMP_ROWS"), out int rows) && rows > 0, "DOTLLM_PTQ1_SLICE_RAMP_ROWS not set");
        string? path = FindFile();
        Skip.If(path is null, "Bonsai 2.5 27B PTQ1_0 GGUF not found.");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        string? savedLegacy = Environment.GetEnvironmentVariable("DOTLLM_VK_PTQ1_GEMM_LEGACY");
        try
        {
            Environment.SetEnvironmentVariable("DOTLLM_VK_PTQ1_GEMM_LEGACY", "1");
            using var gguf = GgufFile.Open(path!);
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            using var device = VulkanDevice.Create();
            using var model = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spvDir);
            Skip.IfNot(model.Weights.OutputDeviceQuantType == DotLLM.Core.Configuration.QuantizationType.PTQ1_0, "head is not PTQ1_0");
            Assert.True(model.TrySetAllRowLogitsLimit(rows));
            int[] prompt = [.. Enumerable.Range(0, rows).Select(i => 1000 + i * 37 % 5000)];
            AllRows(model, config.VocabSize, prompt, out long subs, out int layerSubs, out double longest);
            output.WriteLine($"rows {rows}: slice submissions {subs}, layer submissions {layerSubs}, longest submission {longest * 1000:F0} ms");
            Assert.True(longest < 0.8, $"longest submission {longest:F2} s");
        }
        finally { Environment.SetEnvironmentVariable("DOTLLM_VK_PTQ1_GEMM_LEGACY", savedLegacy); }
    }
}
