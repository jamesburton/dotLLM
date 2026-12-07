using System.Diagnostics;
using System.Text;
using DotLLM.Core.Configuration;
using DotLLM.Engine;
using DotLLM.Engine.Speculation;
using DotLLM.Tokenizers;
using DotLLM.Vulkan;

// Diagnostics (not shipped), issue #2290: interleaved same-process A/B of grammar-forced + suffix-automaton drafting against MTP alone, through the real
// TextGenerator (so the engine loop under test is the shipped one). Needs a head attached first (`attach <mtp gguf>`).
//
//   hybab <workload> <tokens> <reps> <arm,arm,...>
//   workload: copy (code edit: the answer repeats the prompt), json (JSON-schema output), prose (free text)
//   arm:      plain | mtp | mtp+forced | mtp+sam | mtp+both, optional suffixes :m<minMatch> :w<window>   (e.g. mtp+both:m6:w7)
//
// Reps alternate the arm order (A B C, then C B A ...), every arm sees the same prompt, greedy. Each line reports decode tok/s (generated tokens over
// decode wall time), speculative drafts / accepted, the draft-source counters, and whether the token ids equal the plain arm's.
internal static class HybridAb
{
    private const string CodePrompt =
        "Here is a Python module:\n\n```python\n" +
        "import math\n\n" +
        "def mean(values):\n    total = 0.0\n    for v in values:\n        total += v\n    return total / len(values)\n\n" +
        "def variance(values):\n    m = mean(values)\n    total = 0.0\n    for v in values:\n        total += (v - m) ** 2\n    return total / len(values)\n\n" +
        "def stddev(values):\n    return math.sqrt(variance(values))\n\n" +
        "def zscores(values):\n    m = mean(values)\n    s = stddev(values)\n    return [(v - m) / s for v in values]\n" +
        "```\n\nRewrite the module exactly as it is, but rename `mean` to `average` everywhere.\n\n```python\n";

    private const string JsonPrompt =
        "Return a JSON inventory for a hardware store with exactly six products. Each product has an id, a name, a category, a price and a stock count.\n";

    private const string JsonSchema =
        """
        {"type":"object","properties":{"store":{"type":"string"},"products":{"type":"array","minItems":6,"maxItems":6,"items":{"type":"object","properties":{"id":{"type":"integer"},"name":{"type":"string"},"category":{"type":"string"},"price":{"type":"number"},"stock":{"type":"integer"}},"required":["id","name","category","price","stock"],"additionalProperties":false}}},"required":["store","products"],"additionalProperties":false}
        """;

    private const string ProsePrompt =
        "The French Revolution began in 1789 and transformed the political landscape of Europe. Key events included the storming of the Bastille, the Declaration of the Rights of Man, the Reign of Terror, and the rise of Napoleon. Explain in detail why it happened and what it changed.\n";

    public static void Run(VulkanQwen4ExpTransformerModel model, ITokenizer tok, string[] a, StringBuilder o)
    {
        string workload = a[1];
        int n = int.Parse(a[2]), reps = int.Parse(a[3]);
        string[] arms = a[4].Split(',');
        (string prompt, ResponseFormat? fmt) = workload switch
        {
            "copy" => (CodePrompt, (ResponseFormat?)null),
            "json" => (JsonPrompt, new ResponseFormat.JsonSchema { Schema = JsonSchema }),
            "prose" => (ProsePrompt, null),
            _ => throw new ArgumentException("workload: copy | json | prose"),
        };
        var options = new InferenceOptions { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = n, ResponseFormat = fmt };
        var results = new Dictionary<string, List<double>>();
        int[]? plainIds = null;

        // One warm-up of the longest arm so pipeline caches are warm before the first measured run.
        RunArm(model, tok, "mtp+both", prompt, new InferenceOptions { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = 24, ResponseFormat = fmt }, out _);

        for (int rep = 0; rep < reps; rep++)
        {
            var order = rep % 2 == 0 ? arms : arms.Reverse().ToArray();
            foreach (string arm in order)
            {
                var r = RunArm(model, tok, arm, prompt, options, out var planner);
                var t = r.Timings;
                double tps = t.DecodeTokensPerSec;
                if (!results.TryGetValue(arm, out var list)) results[arm] = list = [];
                list.Add(tps);
                if (arm == "plain" && plainIds is null) plainIds = r.GeneratedTokenIds;
                string same = plainIds is null ? "n/a" : r.GeneratedTokenIds.AsSpan().SequenceEqual(plainIds) ? "=plain" : $"DIFF@{FirstDiff(plainIds, r.GeneratedTokenIds)}";
                o.AppendLine($"{workload} rep{rep} {arm,-18} tokens={r.GeneratedTokenIds.Length,4} decode {tps,6:F2} tok/s  drafts={t.SpeculativeDraftTokens,4} accepted={t.SpeculativeAcceptedTokens,4} " +
                             $"steps={t.SpeculativeSteps,4} {same}  {(planner is null ? "" : planner.Describe())}");
            }
        }
        foreach (var kv in results)
        {
            var s = kv.Value.OrderBy(x => x).ToList();
            o.AppendLine($"  {workload} {kv.Key,-18} median {s[s.Count / 2]:F2} range {s[0]:F2}-{s[^1]:F2} tok/s (n={s.Count})");
        }
    }

    private static int FirstDiff(int[] a, int[] b)
    {
        int m = Math.Min(a.Length, b.Length);
        for (int i = 0; i < m; i++) if (a[i] != b[i]) return i;
        return m;
    }

    private static InferenceResponse RunArm(VulkanQwen4ExpTransformerModel model, ITokenizer tok, string arm, string prompt, InferenceOptions options, out HybridDraftPlanner? planner)
    {
        string[] parts = arm.Split(':');
        string kind = parts[0];
        int min = HybridDraftOptions.DefaultMinSuffixMatch, window = 0;
        foreach (string p in parts.Skip(1))
        {
            if (p.StartsWith('m')) min = int.Parse(p[1..]);
            else if (p.StartsWith('w')) window = int.Parse(p[1..]);
        }
        bool mtp = kind != "plain";
        HybridDraftOptions? hybrid = kind switch
        {
            "mtp+forced" => new HybridDraftOptions(Forced: true, Suffix: false, MinSuffixMatch: min, WindowTokens: window),
            "mtp+sam" => new HybridDraftOptions(Forced: false, Suffix: true, MinSuffixMatch: min, WindowTokens: window),
            "mtp+both" => new HybridDraftOptions(Forced: true, Suffix: true, MinSuffixMatch: min, WindowTokens: window),
            _ => null,
        };
        // hybridDrafts: null would read the environment; the A/B arms must not depend on it, so an explicit "off" is an options object with both sources off.
        var gen = new TextGenerator(model, tok, (cfg, size) => model.CreateKvCache(size), mtpEnabled: mtp, mtpAdaptive: false,
            hybridDrafts: hybrid ?? new HybridDraftOptions(Forced: false, Suffix: false));
        var response = gen.Generate(prompt, options);
        planner = gen.LastDraftPlanner;
        return response;
    }
}
