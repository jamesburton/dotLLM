using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.Speculation;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers.Bpe;
using DotLLM.Vulkan;

/// <summary>
/// #2290 decisive identity check: <c>vrows gguf mtp-head.gguf prompt.txt json|text tokens [schema.json]</c>. Runs plain greedy, then greedy MTP (SAM and forced off) with
/// <see cref="MtpSpeculativeDecoder.VerifyObserver"/> capturing the exact verify-row logits the decoder used, finds the first generated token where the two runs differ, and compares
/// the verify row's full logits vector with a fresh 1-row decode of the same context (KV format as the environment: DOTLLM_VK_QWEN4EXP_KV). Needs DOTLLM_DEVICE_GREEDY_VERIFY=0
/// (the device argmax path returns no logits). Output: top-5 of both, the gap, the max |delta| over the vocabulary and over the 20 largest logits, and the verify shape (rows, positions).
/// </summary>
internal static class VerifyRows
{
    public static unsafe void Run(string[] args)
    {
        string ggufPath = args[1], headPath = args[2];
        string prompt = File.ReadAllText(args[3]);
        bool json = args[4] == "json";
        int n = int.Parse(args[5]);
        string? schema = args.Length > 6 ? File.ReadAllText(args[6]) : null;
        if (Environment.GetEnvironmentVariable("DOTLLM_DEVICE_GREEDY_VERIFY") != "0") throw new InvalidOperationException("set DOTLLM_DEVICE_GREEDY_VERIFY=0");
        using var gguf = GgufFile.Open(ggufPath);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var tok = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        using var dev = VulkanDevice.Create();
        int tq = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_PROBE_TQ"), out int tqv) ? tqv : 0;   // 8 = the CLI default KV (in-place TurboQuant 8-bit); 0 = the env's KV storage
        var spv = Path.Combine(AppContext.BaseDirectory, "spv");
        var model = tq > 0 ? VulkanQwen4ExpTransformerModel.BuildFromGguf(dev, gguf, config, spv, tq) : VulkanQwen4ExpTransformerModel.BuildFromGguf(dev, gguf, config, spv);
        if (tq > 0)
        {
            var ck = new DotLLM.Engine.KvCache.Codecs.TurboQuantCodec(config.HeadDim, tq, 0x5DEECE66DUL);
            var cv = new DotLLM.Engine.KvCache.Codecs.TurboQuantCodec(config.HeadDim, tq, 0x5DEECE66DUL ^ DotLLM.Engine.KvCache.Codecs.TurboQuantCodec.VSeedMask);
            if (!model.TryUseInPlaceTurboQuantKv(ck.MseBits, ck.Centroids, ck.RotationSigns, cv.RotationSigns, ck.InvSqrtD)) throw new InvalidOperationException("TQ not available");
        }
        model.AttachMtpHead(headPath);
        int vocab = config.VocabSize;
        ResponseFormat? fmt = json ? new ResponseFormat.JsonSchema { Schema = schema! } : null;
        var options = new InferenceOptions { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = n, ResponseFormat = fmt };
        var off = new HybridDraftOptions(Forced: false, Suffix: false);

        int[] plain = new TextGenerator(model, tok, (c, s) => model.CreateKvCache(s), mtpEnabled: false, hybridDrafts: off).Generate(prompt, options).GeneratedTokenIds;

        var rounds = new List<(int G0, int[] Tokens, int[] Positions, float[] Rows)>();
        MtpSpeculativeDecoder.VerifyObserver = (gen, toks, pos, rows, v) => rounds.Add((gen.Count, toks.ToArray(), pos.ToArray(), rows.ToArray()));
        int[] mtp;
        try { mtp = new TextGenerator(model, tok, (c, s) => model.CreateKvCache(s), mtpEnabled: true, hybridDrafts: off).Generate(prompt, options).GeneratedTokenIds; }
        finally { MtpSpeculativeDecoder.VerifyObserver = null; }

        int d = 0;
        while (d < plain.Length && d < mtp.Length && plain[d] == mtp[d]) d++;
        Console.WriteLine($"plain {plain.Length} tokens, mtp {mtp.Length} tokens, {rounds.Count} verify rounds captured (host-logits path)");
        if (d == plain.Length && d == mtp.Length) { Console.WriteLine("IDENTICAL"); return; }
        Console.WriteLine($"first differing generated index {d}: plain {plain[d]} '{Dec(tok, plain[d])}' vs mtp {mtp[d]} '{Dec(tok, mtp[d])}'");

        // The verify round whose rows cover generated index d: row j predicts generated index G0 + j.
        var r = rounds.LastOrDefault(x => x.G0 <= d && d < x.G0 + x.Tokens.Length);
        if (r.Tokens is null) { Console.WriteLine("no captured round covers it (the divergence came from a non-verify path)"); return; }
        int j = d - r.G0;
        Console.WriteLine($"verify round: G0={r.G0}, {r.Tokens.Length} rows (tokens [{string.Join(",", r.Tokens)}], positions {r.Positions[0]}..{r.Positions[^1]}), divergent row j={j}");
        float[] verify = r.Rows.AsSpan(j * vocab, vocab).ToArray();

        // 1-row reference: prefill the prompt in one forward (the TextGenerator shape), then one token per forward through the plain generated ids.
        int[] pIds = tok.Encode(prompt);
        using var cache = model.CreateKvCache(pIds.Length + d + 8);
        float[] one = new float[vocab];
        using (ITensor t = model.Forward(pIds, Enumerable.Range(0, pIds.Length).ToArray(), 0, cache))
            new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab).CopyTo(one);
        for (int i = 0; i < d; i++)
        {
            using ITensor t = model.Forward([plain[i]], [pIds.Length + i], 0, cache);
            new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab).CopyTo(one);
        }
        double maxAll = 0; int argAll = 0;
        for (int i = 0; i < vocab; i++) { double x = Math.Abs(one[i] - verify[i]); if (x > maxAll) { maxAll = x; argAll = i; } }
        int[] top1 = Top(one, 20);
        double max20 = top1.Max(i => Math.Abs((double)one[i] - verify[i]));
        Console.WriteLine($"max |verify - 1row| over the vocabulary {maxAll:F4} (token {argAll}); over the 1-row top-20 {max20:F4}");
        Console.WriteLine("1-row  top5: " + string.Join("  ", Top(one, 5).Select(i => $"{i}'{Dec(tok, i)}'={one[i]:F3}")) + $"   gap {GapOf(one):F4}");
        Console.WriteLine("verify top5: " + string.Join("  ", Top(verify, 5).Select(i => $"{i}'{Dec(tok, i)}'={verify[i]:F3}")) + $"   gap {GapOf(verify):F4}");
        Console.WriteLine($"1-row argmax == plain token: {Top(one, 1)[0] == plain[d]};  verify argmax == mtp token: {Top(verify, 1)[0] == mtp[d]}");
        (model as IDisposable)?.Dispose();
    }

    private static string Dec(BpeTokenizer tok, int id) => tok.Decode([id]).Replace("\n", "\\n");
    private static int[] Top(float[] x, int k) => Enumerable.Range(0, x.Length).OrderByDescending(i => x[i]).Take(k).ToArray();
    private static double GapOf(float[] x) { var t = Top(x, 2); return x[t[0]] - x[t[1]]; }
}
