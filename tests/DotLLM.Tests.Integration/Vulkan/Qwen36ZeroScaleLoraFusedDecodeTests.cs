using DotLLM.Core.Lora;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;

namespace DotLLM.Tests.Integration.Vulkan;

/// <summary>
/// #2131 review: a zero-scale adapter on the Vulkan qwen35moe host must be bit-identical to the base model on the ROUTE a real model decodes through, the single-command-buffer fused decode, which
/// has no delta hooks (an active adapter bypasses it). The synthetic unit fixture only takes that route with resident banks on some devices, so this runs a real Qwen3.6-35B-A3B: prefill + greedy
/// decode with no adapter and with a weight-0 router adapter, logits compared bit for bit, the fused-decode counter moving the same and no bypass. Control: with the zero-scale early return disabled
/// (the pre-fix behaviour) the same adapter bypasses the fused decode. Skips without a Vulkan device or the model file. Take the GPU lock first.
/// </summary>
[Trait("Category", "GPU")]
[Collection(GpuCollection.Name)]
public sealed class Qwen36ZeroScaleLoraFusedDecodeTests
{
    private const int DecodeTokens = 6;

    private static unsafe LoraAdapter ZeroRouterAdapter(int layers, int hidden, int experts)
    {
        const int rank = 2;
        var a = new LoraAdapter("zero-router", rank, alpha: 0f, ["mlp.gate"]);
        for (int l = 0; l < layers; l++)
        {
            nint b = LoraAdapter.AllocAligned((long)rank * hidden), aw = LoraAdapter.AllocAligned((long)experts * rank);
            new Span<float>((float*)b, rank * hidden).Fill(0.01f);
            new Span<float>((float*)aw, experts * rank).Fill(0.01f);
            a.AddLayerWeights(l, Qwen3MoeHybridLora.RouterSite, new LoraLayerWeights(AHandle: aw, BHandle: b, InputDim: hidden, OutputDim: experts));
        }
        return a;
    }

    [SkippableFact]
    public unsafe void ZeroScaleAdapter_KeepsTheFusedDecode_AndIsBitIdentical()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device.");
        string? path = DotLLM.Tests.Integration.Fixtures.TestFixtureResolver.ResolveFile(
            "DOTLLM_QWEN36_A3B_Q4_K_M_GGUF", "unsloth", "Qwen3.6-35B-A3B-GGUF", "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf").Path;
        Skip.If(path is null, "Qwen3.6-35B-A3B UD-Q4_K_M not found (set DOTLLM_QWEN36_A3B_Q4_K_M_GGUF).");

        using var gguf = GgufFile.Open(path!);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var tokenizer = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        int[] prompt = tokenizer.Encode("The capital of France is");
        using var device = VulkanDevice.Create();
        var (m, mk) = VulkanModelLoader.CreateFromGguf(device, gguf, config, Path.Combine(AppContext.BaseDirectory, "spv"));
        using var disp = m as IDisposable;
        var core = (VulkanQwen3MoeHybridTransformerModel)m;
        int vocab = config.VocabSize;
        using var zero = ZeroRouterAdapter(config.NumLayers, config.HiddenSize, config.Moe!.NumExperts);

        (List<int[]> Bits, long Fused, long Bypass) Run(ILoraAdapter? adapter)
        {
            core.ResetSequenceState();
            using var cache = mk(prompt.Length + DecodeTokens + 1);
            long fused0 = core.FusedDecodeForwards, bypass0 = core.LoraFusedDecodeBypasses;
            var rows = new List<int[]>();
            int[] Row(DotLLM.Core.Tensors.ITensor t)
            {
                var span = new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab);
                var r = new int[vocab];
                for (int i = 0; i < vocab; i++) r[i] = BitConverter.SingleToInt32Bits(span[i]);
                return r;
            }
            int next;
            using (var t = core.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), 0, cache, adapter))
            {
                rows.Add(Row(t));
                next = ArgMax(t, vocab);
            }
            for (int i = 0; i < DecodeTokens; i++)
            {
                using var t = core.Forward([next], [prompt.Length + i], 0, cache, adapter);
                rows.Add(Row(t));
                next = ArgMax(t, vocab);
            }
            return (rows, core.FusedDecodeForwards - fused0, core.LoraFusedDecodeBypasses - bypass0);
        }

        Run(null);   // warm-up: resident bundles are built lazily
        var baseRun = Run(null);
        Skip.If(baseRun.Fused == 0, "this device / model does not take the fused single-token decode");
        var zeroRun = Run(zero);
        Assert.Equal(baseRun.Fused, zeroRun.Fused);
        Assert.Equal(0, zeroRun.Bypass);
        for (int i = 0; i < baseRun.Bits.Count; i++)
            Assert.True(baseRun.Bits[i].AsSpan().SequenceEqual(zeroRun.Bits[i]), $"row {i}: the zero-scale adapter is not bit-identical to the base model");

        core.ZeroScaleRunsBase = false;
        try
        {
            var mutant = Run(zero);
            Assert.True(mutant.Bypass > 0, "control: without the zero-scale early return the fused decode should be bypassed");
        }
        finally { core.ZeroScaleRunsBase = true; }
    }

    private static unsafe int ArgMax(DotLLM.Core.Tensors.ITensor t, int vocab)
    {
        float* p = (float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab;
        int best = 0;
        for (int i = 1; i < vocab; i++) if (p[i] > p[best]) best = i;
        return best;
    }
}
