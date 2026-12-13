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
//   arm:      plain | mtp (SAM explicitly off) | mtp+def (shipped default) | mtp+forced | mtp+sam | mtp+both, optional suffixes :m<minMatch> :w<window> :r<minForcedRun>   (e.g. mtp+both:m6:w7)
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

    // New code with no source to copy from (#2294): the suffix source should find only self-repetition.
    private const string NewCodePrompt =
        "Write a Python class `LRUCache` with get and put methods, O(1) operations, a capacity argument, and a short docstring for every method. Then show a small usage example.\n";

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
            "code" => (NewCodePrompt, null),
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

    /// <summary>
    /// forcedscan &lt;tokens&gt;: how often the JSON-schema constraint leaves exactly one legal token along the model's own greedy output (the issue asks for the
    /// forced-token fraction to be measured first), and how long the runs are.
    /// </summary>
    public static void ForcedScan(VulkanQwen4ExpTransformerModel model, ITokenizer tok, string[] a, StringBuilder o)
    {
        int n = int.Parse(a[1]);
        var format = new ResponseFormat.JsonSchema { Schema = JsonSchema };
        var options = new InferenceOptions { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = n, ResponseFormat = format };
        var gen = new TextGenerator(model, tok, (cfg, size) => model.CreateKvCache(size), mtpEnabled: false, hybridDrafts: new HybridDraftOptions(Forced: false, Suffix: false));
        int[] ids = gen.Generate(JsonPrompt, options).GeneratedTokenIds;
        DotLLM.Core.Constraints.IDecodingConstraint c = new DotLLM.Engine.Constraints.JsonSchemaConstraint(tok, JsonSchema);
        int single = 0; var runs = new List<int>(); int run = 0; int steps = 0; var run2 = 0;
        Span<int> dst = stackalloc int[16];
        int forcedRunTokens = 0;
        foreach (int id in ids)
        {
            steps++;
            if (c.GetAllowedTokens().TryGetSingle(out _)) { single++; run++; } else { if (run > 0) runs.Add(run); run = 0; }
            int f = c.TryGetForcedTokens(dst);
            if (f >= 2) run2++;
            forcedRunTokens += f >= 2 ? 1 : 0;
            c.Advance(id);
            if (c.IsComplete()) break;
        }
        if (run > 0) runs.Add(run);
        o.AppendLine($"forcedscan: {steps} steps, {single} single-legal-token states ({100.0 * single / steps:F1}%), runs of 1+: {runs.Count}, longest {(runs.Count > 0 ? runs.Max() : 0)}, " +
                     $"steps starting a forced run of >=2: {run2}; text: {tok.Decode(ids.AsSpan(0, Math.Min(ids.Length, 60)))}");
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
        int min = HybridDraftOptions.DefaultMinSuffixMatch, window = 0, minRun = HybridDraftOptions.DefaultMinForcedRun;
        foreach (string p in parts.Skip(1))
        {
            if (p.StartsWith('m')) min = int.Parse(p[1..]);
            else if (p.StartsWith('w')) window = int.Parse(p[1..]);
            else if (p.StartsWith('r')) minRun = int.Parse(p[1..]);
        }
        bool mtp = kind != "plain";
        bool shippedDefault = kind == "mtp+def";   // #2294: hybridDrafts null = what the shipped TextGenerator does with no options (SAM on, DOTLLM_SPEC_SAM=0 turns it off)
        HybridDraftOptions? hybrid = kind switch
        {
            "mtp+forced" => new HybridDraftOptions(Forced: true, Suffix: false, MinSuffixMatch: min, MinForcedRun: minRun, WindowTokens: window),
            "mtp+sam" => new HybridDraftOptions(Forced: false, Suffix: true, MinSuffixMatch: min, MinForcedRun: minRun, WindowTokens: window),
            "mtp+both" => new HybridDraftOptions(Forced: true, Suffix: true, MinSuffixMatch: min, MinForcedRun: minRun, WindowTokens: window),
            _ => null,
        };
        // hybridDrafts: null would read the environment; the A/B arms must not depend on it, so an explicit "off" is an options object with both sources off.
        var gen = new TextGenerator(model, tok, (cfg, size) => model.CreateKvCache(size), mtpEnabled: mtp, mtpAdaptive: false,
            hybridDrafts: shippedDefault ? null : hybrid ?? new HybridDraftOptions(Forced: false, Suffix: false));
        var response = gen.Generate(prompt, options);
        planner = gen.LastDraftPlanner;
        return response;
    }
}
