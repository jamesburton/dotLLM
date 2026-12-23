using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2425, opt-in (<c>DOTLLM_DECODE_KL_OUT</c>): teacher-forced DECODE logits for a cross-engine KL. <c>dotllm perplexity</c> scores one
/// multi-row forward per window, so it never runs a single-row (decode) kernel. This prefills the unscored half of each window and then
/// steps the scored half one token at a time through the KV cache, writing rows [context/2, context-2] of every window in the layout of
/// <c>DOTLLM_PPL_LOGITS_DUMP_SCORED_ONLY=1</c> (<c>scripts/kld_compare.py --scored-only</c>).
/// Inputs: <c>DOTLLM_DECODE_KL_GGUF</c>, <c>DOTLLM_DECODE_KL_TOKENS</c> (space-separated ids, whole windows), <c>DOTLLM_DECODE_KL_CONTEXT</c>
/// (default 512), <c>DOTLLM_DECODE_KL_WINDOWS</c> (default all).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanDecodeKlProbe(ITestOutputHelper output)
{
    [SkippableFact]
    public unsafe void Dump_TeacherForcedDecodeLogits()
    {
        string? outPath = Environment.GetEnvironmentVariable("DOTLLM_DECODE_KL_OUT");
        Skip.If(string.IsNullOrEmpty(outPath), "set DOTLLM_DECODE_KL_OUT to run");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        int context = int.Parse(Environment.GetEnvironmentVariable("DOTLLM_DECODE_KL_CONTEXT") ?? "512");
        int[] ids = File.ReadAllText(Environment.GetEnvironmentVariable("DOTLLM_DECODE_KL_TOKENS")!)
            .Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray();
        int windows = Math.Min(ids.Length / context, int.Parse(Environment.GetEnvironmentVariable("DOTLLM_DECODE_KL_WINDOWS") ?? "9999"));

        using var gguf = GgufFile.Open(TestModelSizeCap.EnvPath("DOTLLM_DECODE_KL_GGUF")!);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        int bos = (int)gguf.Metadata.GetUInt32("tokenizer.ggml.bos_token_id");
        using var model = VulkanTransformerModel.LoadFromGguf(gguf, config, spvDir);
        output.WriteLine($"K-quant MMVQ decode active: {model.KQuantMmvqDecodeActive}; windows {windows} x {context}");
        using var file = new FileStream(outPath!, FileMode.Create, FileAccess.Write, FileShare.Read, 1 << 20);
        int first = context / 2;
        for (int w = 0; w < windows; w++)
        {
            int[] win = ids.AsSpan(w * context, context).ToArray();
            win[0] = bos;
            using var cache = model.CreateKvCache(maxSeqLen: context);
            using (model.Forward(win.AsSpan(0, first), Enumerable.Range(0, first).ToArray(), deviceId: -1, cache)) { }
            for (int i = first; i < context - 1; i++)
            {
                using ITensor t = model.Forward([win[i]], [i], deviceId: -1, cache);
                int vocab = config.VocabSize;
                var row = new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab);
                file.Write(System.Runtime.InteropServices.MemoryMarshal.AsBytes(row));
            }
        }
    }
}
