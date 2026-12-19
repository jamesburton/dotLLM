using System.Runtime.InteropServices;
using System.Text;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;

/// <summary>
/// #2369 determinism probe: <c>detdump gguf out.txt [promptIdx=1] [steps=64] [reps=1] [trace=0|1]</c>. Greedy-decodes <c>steps</c> tokens from the prompt on the
/// Vulkan qwen4exp model (fresh sequence state per rep, no MTP) and writes one line per forward: <c>rep fwd T hash(logits) token</c>. With trace=1 the per-layer
/// residual hash is written too (<c>L il hash</c>; note this splits the submission per layer). Diff two runs (or reps) with <c>cmp</c>/<c>diff</c>.
/// </summary>
internal static class DetDump
{
    public static unsafe void Run(string[] args, string[] prompts)
    {
        string path = args[1], outPath = args[2];
        int pi = args.Length > 3 ? int.Parse(args[3]) : 1, steps = args.Length > 4 ? int.Parse(args[4]) : 64, reps = args.Length > 5 ? int.Parse(args[5]) : 1;
        bool trace = args.Length > 6 && args[6] == "1";
        bool cli = args.Length > 7 && args[7] == "cli";   // drive it like TextGenerator: loader-built model, Forward(ids, pos, -1, kvCache, adapter: null), default state
        using var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        using var device = VulkanDevice.Create();
        string spv = Path.Combine(AppContext.BaseDirectory, "spv");
        VulkanQwen4ExpTransformerModel model; Func<int, DotLLM.Core.Attention.IKvCache>? kvFactory = null;
        if (cli) { var (m, f) = VulkanModelLoader.CreateFromGguf(device, file, cfg, spv, 0); model = (VulkanQwen4ExpTransformerModel)m; kvFactory = f; }
        else model = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, file, cfg, spv);
        using var _m = model;
        var tok = GgufTokenizerFactory.Load(file.Metadata);
        int vocab = cfg.VocabSize;
        var ids0 = tok.Encode(prompts[pi]).ToArray();
        if (Environment.GetEnvironmentVariable("DETDUMP_FILE") is { Length: > 0 } pf)   // a long prompt: reaches the grouped-MoE / split-submit / wide prefill paths
            ids0 = tok.Encode(File.ReadAllText(pf)).Take(int.TryParse(Environment.GetEnvironmentVariable("DETDUMP_TOKENS"), out int dt) ? dt : 2000).ToArray();
        Console.WriteLine($"[detdump] prompt {ids0.Length} tokens");
        using var w = new StreamWriter(outPath, false, Encoding.ASCII);
        string H(ReadOnlySpan<byte> b) => Convert.ToHexString(System.Security.Cryptography.SHA1.HashData(b))[..16];
        for (int rep = 0; rep < reps; rep++)
        {
            using var st = cli ? null : model.CreateState();
            using var kv = cli ? kvFactory!(ids0.Length + steps + 8) : null;
            int fwd = 0;
            if (trace) model.Trace = (name, data, t, row) => w.WriteLine($"L {rep} {fwd} {name} {H(MemoryMarshal.AsBytes(data.AsSpan(0, t * row)))}");
            int[] cur = ids0; int pos = 0;
            for (int s = 0; s < steps + 1; s++, fwd++)
            {
                var positions = Enumerable.Range(pos, cur.Length).ToArray();
                using var lg = cli ? model.Forward(cur, positions, -1, kv, (DotLLM.Core.Lora.ILoraAdapter?)null) : model.ForwardLastRowLogits(cur, positions, -1, st!);
                var span = new ReadOnlySpan<float>((void*)lg.DataPointer, vocab);
                int best = 0; for (int i = 1; i < vocab; i++) if (span[i] > span[best]) best = i;
                w.WriteLine($"F {rep} {fwd} {cur.Length} {H(MemoryMarshal.AsBytes(span))} {best}");
                pos += cur.Length; cur = [best];
            }
            model.Trace = null;
            w.Flush();
        }
    }
}
