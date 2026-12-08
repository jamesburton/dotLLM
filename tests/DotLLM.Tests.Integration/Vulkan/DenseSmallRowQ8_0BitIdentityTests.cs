using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vulkan;

/// <summary>
/// #2296: greedy speculative decoding verifies K drafts in one K+1-row forward, so every row of a 2..16-row forward on a Q8_0
/// <see cref="VulkanTransformerModel"/> must be bit-identical to the one-token decode of that row (all logits, so Q/K/V, o, gate/up,
/// down and the LM head are all in the chain).
/// </summary>
[Trait("Category", "GPU")]
[Collection(GpuCollection.Name)]
public class DenseSmallRowQ8_0BitIdentityTests(ITestOutputHelper output)
{
    private const int Context = 40;

    [SkippableTheory]
    [InlineData("Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-Q8_0.gguf", "DOTLLM_LLAMA32_1B_Q8_0_GGUF")]
    [InlineData("Llama-3.2-3B-Instruct-GGUF", "Llama-3.2-3B-Instruct-Q8_0.gguf", "DOTLLM_LLAMA32_3B_Q8_0_GGUF")]
    public void Llama32_Q8_0_EveryRowOfAMultiRowForward_IsBitIdenticalToOneTokenDecode(string repo, string file, string envVar)
    {
        Skip.If(string.Equals(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN"), "1", StringComparison.Ordinal), "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan loader or physical device available on this host.");
        FixtureLocation fx = TestFixtureResolver.ResolveFile(envVar, "bartowski", repo, file);
        Skip.If(!fx.Found, fx.SkipMessage("GGUF"));
        Compare(fx.Path!);
    }

    private void Compare(string path)
    {
        using var gguf = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var vk = LoadWithOneAttentionKernel(gguf, cfg);
        vk.TrySetAllRowLogitsLimit(16);
        int vocab = cfg.VocabSize;
        int[] ids = Enumerable.Range(0, Context + 16).Select(i => (i * 131 + 17) % 5000 + 100).ToArray();
        int[] pos = Enumerable.Range(0, Context + 16).ToArray();
        using var cache = (VulkanKvCache)vk.CreateKvCache(256);
        using (vk.Forward(ids.AsSpan(0, Context), pos.AsSpan(0, Context), 0, cache)) { }
        var seq = new float[16][];
        for (int i = 0; i < 16; i++)
        {
            using ITensor t = vk.Forward(ids.AsSpan(Context + i, 1), pos.AsSpan(Context + i, 1), 0, cache);
            seq[i] = Copy(t);
        }

        var failures = new List<string>();
        foreach (int rows in new[] { 2, 3, 4, 5, 8, 9, 13, 16 })
        {
            cache.Rollback(Context);
            long q8Before = vk.SmallRowQ8Count;
            using ITensor t = vk.Forward(ids.AsSpan(Context, rows), pos.AsSpan(Context, rows), 0, cache);
            // Path proof: q, k, v, o, gate, up, down per layer plus the LM head all ran on the int8 multi-column GEMV.
            long q8 = vk.SmallRowQ8Count - q8Before, expected = 7L * cfg.NumLayers + 1;
            if (q8 != expected) failures.Add($"rows={rows}: {q8} int8 multi-column dispatches, expected {expected}");
            Assert.Equal(rows, (int)t.Shape[0]);
            float[] batched = Copy(t);
            int differing = 0, firstRow = -1;
            double max = 0;
            for (int r = 0; r < rows; r++)
                for (int v = 0; v < vocab; v++)
                {
                    float a = seq[r][v], b = batched[r * vocab + v];
                    if (BitConverter.SingleToInt32Bits(a) == BitConverter.SingleToInt32Bits(b)) continue;
                    differing++;
                    if (firstRow < 0) firstRow = r;
                    max = Math.Max(max, Math.Abs(a - b));
                }
            string line = $"rows={rows}: {differing} of {rows * vocab} logits differ (first row {firstRow}, max |diff| {max:E3})";
            output.WriteLine(line);
            if (differing != 0) failures.Add(line);
        }

        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    // One-row decode takes split-KV attention and multi-row forwards take the flash kernels, which are never bit-identical (#1926, out of
    // scope here). Both switches are read at load; with them off every row count runs the same per-(query, head) kernel, leaving the
    // projections, norms and activations as the only row-count-dependent dispatches.
    private static VulkanTransformerModel LoadWithOneAttentionKernel(GgufFile gguf, ModelConfig cfg)
    {
        string[] names = ["DOTLLM_VULKAN_DISABLE_SPLIT_DECODE", "DOTLLM_VULKAN_DISABLE_FLASH_ATTENTION"];
        string?[] saved = names.Select(Environment.GetEnvironmentVariable).ToArray();
        try
        {
            foreach (string name in names) Environment.SetEnvironmentVariable(name, "1");
            return VulkanTransformerModel.LoadFromGguf(gguf, cfg, VulkanModelLoader.ResolveSpvDir());
        }
        finally
        {
            for (int i = 0; i < names.Length; i++) Environment.SetEnvironmentVariable(names[i], saved[i]);
        }
    }

    private static unsafe float[] Copy(ITensor t)
    {
        var r = new float[t.ElementCount];
        new ReadOnlySpan<float>((void*)t.DataPointer, r.Length).CopyTo(r);
        return r;
    }
}
