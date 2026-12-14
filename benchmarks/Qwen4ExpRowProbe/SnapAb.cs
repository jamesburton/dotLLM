using System.Text;
using DotLLM.Core.Configuration;
using DotLLM.Engine;
using DotLLM.Engine.Speculation;
using DotLLM.Tokenizers;
using DotLLM.Vulkan;

// BENCH ONLY (branch bench/2291-ab, not merged): same-process interleaved A/B of the read-only verify + replay (#2291 phase 1) against the pre-#2291 per-row F32 state
// snapshots, through the real TextGenerator. Needs a head attached first (`attach <mtp gguf>`).
//
//   snapab <promptIdx|all> <tokens> <k> <reps> [arms=new,legacy,plain]
//
// Reps alternate the arm order, every arm sees the same prompt, greedy, suffix drafting off (the MTP loop alone is under test).
internal static class SnapAb
{
    public static void Run(VulkanQwen4ExpTransformerModel model, ITokenizer tok, string[] prompts, string[] a, StringBuilder o)
    {
        int n = int.Parse(a[2]), k = int.Parse(a[3]), reps = int.Parse(a[4]);
        string[] arms = (a.Length > 5 ? a[5] : "new,legacy,plain").Split(',');
        var options = new InferenceOptions { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = n };
        var results = new Dictionary<string, List<double>>();
        for (int pi = 0; pi < prompts.Length; pi++)
        {
            if (a[1] != "all" && a[1] != pi.ToString()) continue;
            foreach (string arm in new[] { "new", "legacy" })
            {
                VulkanQwen4ExpTransformerModel.LegacySnapshots = arm == "legacy";
                Run1(model, tok, "mtp", prompts[pi], new InferenceOptions { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = 24 }, k);   // warm-up per arm (allocates its scratch)
            }
            int[]? plainIds = null;
            for (int rep = 0; rep < reps; rep++)
            {
                foreach (string arm in rep % 2 == 0 ? arms : arms.Reverse().ToArray())
                {
                    VulkanQwen4ExpTransformerModel.LegacySnapshots = arm == "legacy";
                    var r = Run1(model, tok, arm == "plain" ? "plain" : "mtp", prompts[pi], options, k);
                    var t = r.Timings;
                    string key = $"p{pi} {arm}";
                    if (!results.TryGetValue(key, out var list)) results[key] = list = [];
                    list.Add(t.DecodeTokensPerSec);
                    if (arm == "plain" && plainIds is null) plainIds = r.GeneratedTokenIds;
                    string same = plainIds is null ? "n/a" : r.GeneratedTokenIds.AsSpan().SequenceEqual(plainIds) ? "=plain" : "DIFF";
                    o.AppendLine($"p{pi} rep{rep} {arm,-7} decode {t.DecodeTokensPerSec,6:F2} tok/s  drafts={t.SpeculativeDraftTokens,4} accepted={t.SpeculativeAcceptedTokens,4} steps={t.SpeculativeSteps,4} {same}");
                }
            }
        }
        VulkanQwen4ExpTransformerModel.LegacySnapshots = false;
        foreach (var kv in results)
        {
            var s = kv.Value.OrderBy(x => x).ToList();
            o.AppendLine($"  {kv.Key,-14} K={k} median {s[s.Count / 2]:F2} range {s[0]:F2}-{s[^1]:F2} tok/s (n={s.Count})");
        }
    }

    private static InferenceResponse Run1(VulkanQwen4ExpTransformerModel model, ITokenizer tok, string kind, string prompt, InferenceOptions options, int k)
    {
        bool mtp = kind == "mtp";
        var gen = new TextGenerator(model, tok, (cfg, size) => model.CreateKvCache(size), mtpEnabled: mtp, mtpAdaptive: false, speculativeCandidates: k,
            hybridDrafts: new HybridDraftOptions(Forced: false, Suffix: false));
        return gen.Generate(prompt, options);
    }
}
