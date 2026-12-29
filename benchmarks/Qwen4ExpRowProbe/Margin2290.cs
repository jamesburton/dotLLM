using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers.Bpe;

/// <summary>
/// #2290 identity classification: <c>margin2290 gguf prompt.txt plain.txt other.txt [label]</c>. Tokenizes prompt+plain and prompt+other, finds the first differing token, replays the common
/// prefix (prompt as one prefill, then ONE token per forward, the plain-decode shape) and prints the top-5 logits at the divergence with the logit gap between the two candidate tokens.
/// </summary>
internal static class Margin2290
{
    public static unsafe void Run(string[] args)
    {
        string ggufPath = args[1];
        string prompt = File.ReadAllText(args[2]);
        string plain = File.ReadAllText(args[3]), other = File.ReadAllText(args[4]);
        string label = args.Length > 5 ? args[5] : "";
        using var gguf = GgufFile.Open(ggufPath);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var tk = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        int[] pIds = tk.Encode(prompt).ToArray();
        int[] a = tk.Encode(prompt + plain).ToArray(), b = tk.Encode(prompt + other).ToArray();
        int d = 0;
        while (d < a.Length && d < b.Length && a[d] == b[d]) d++;
        if (d < pIds.Length) throw new InvalidOperationException("divergence inside the prompt?");
        using var dev = DotLLM.Vulkan.VulkanDevice.Create();
        var (model, kvFactory) = DotLLM.Vulkan.VulkanModelLoader.CreateFromGguf(dev, gguf, config, Path.Combine(AppContext.BaseDirectory, "spv"), 0);
        int vocab = config.VocabSize;
        using var cache = kvFactory(d + 8);
        float[] last = new float[vocab];
        int agree = 0, total = 0;
        using (ITensor t = model.Forward(pIds, Enumerable.Range(0, pIds.Length).ToArray(), 0, cache))
            new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab).CopyTo(last);
        int chunk = int.TryParse(Environment.GetEnvironmentVariable("MARG_CHUNK"), out int c) ? c : 1;   // >1: the last <chunk> tokens go through ONE multi-row forward (the verify shape)
        int tail = chunk > 1 ? Math.Min(chunk, d - pIds.Length) : 0;
        for (int i = pIds.Length; i < d - tail; i++)
        {
            total++; if (ArgMax(last) == a[i]) agree++;
            using ITensor t = model.Forward([a[i]], [i], 0, cache);
            new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab).CopyTo(last);
        }
        if (tail > 0)
        {
            int[] toks = a.AsSpan(d - tail, tail).ToArray();
            using ITensor t = model.Forward(toks, Enumerable.Range(d - tail, tail).ToArray(), 0, cache);
            new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab).CopyTo(last);
            Console.WriteLine($"  (last {tail} tokens through one multi-row forward)");
        }
        int[] top = Enumerable.Range(0, vocab).OrderByDescending(i => last[i]).Take(5).ToArray();
        string Dec(int id) => tk.Decode([id]).Replace("\n", "\\n");
        Console.WriteLine($"[{label}] first differing token index {d} (generated index {d - pIds.Length}); probe-vs-plain argmax agreement on the common prefix {agree}/{total}");
        Console.WriteLine($"  plain token {a[d]} '{Dec(a[d])}' logit {last[a[d]]:F4}   other token {b[d]} '{Dec(b[d])}' logit {last[b[d]]:F4}   gap {last[a[d]] - last[b[d]]:F4}");
        Console.WriteLine("  top5: " + string.Join("  ", top.Select(i => $"{i}'{Dec(i)}'={last[i]:F3}")));
        (model as IDisposable)?.Dispose();
    }

    private static int ArgMax(float[] x) { int b = 0; for (int i = 1; i < x.Length; i++) if (x[i] > x[b]) b = i; return b; }
}
