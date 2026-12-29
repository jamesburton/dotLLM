using System.Text;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Engine;
using DotLLM.Engine.Speculation;
using DotLLM.Tokenizers;
using DotLLM.Vulkan;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;

// Diagnostics (not shipped), issue #2291 phase 2: interleaved same-process A/B of MTP under a LoRA adapter against plain decode under the same adapter, through the
// real TextGenerator. Needs a head attached first (`attach <mtp gguf>`).
//
//   lorab <promptIdx|all> <tokens> <reps> <arm,arm,...> [amp=0.02]
//   arm: plain | mtp (no adapter) | plain+lora | mtp+lora (ungated) | gate+lora (adaptive gate on, as the CLI / server ship it)        (the adapter targets the GDN and attention projections of every layer; rank 8)
//
// Reps alternate the arm order (A B C D, then D C B A ...), every arm sees the same prompt, greedy. Each line reports decode tok/s, drafts / accepted, and whether the ids equal
// the same-adapter plain arm's.
internal static class AdapterAb
{
    public static unsafe LoraAdapter Build(ModelConfig cfg, float amp, int rank = 8, float alpha = 16f)
    {
        var rng = new Random(11);
        int hidden = cfg.HiddenSize, nH = cfg.NumAttentionHeads, d = cfg.HeadDim;
        var gdn = cfg.GdnConfig!.Value;
        int convDim = (2 * gdn.NKHead + gdn.NVHead) * gdn.DState, vDim = gdn.NVHead * gdn.DState;
        var adapter = new LoraAdapter("probe-style", rank, alpha, ["q_proj"]);
        void Add(int layer, string proj, int inDim, int outDim)
        {
            nint b = LoraAdapter.AllocAligned((long)inDim * rank);
            nint a = LoraAdapter.AllocAligned((long)rank * outDim);
            var bs = new Span<float>((void*)b, inDim * rank);
            var asp = new Span<float>((void*)a, rank * outDim);
            for (int i = 0; i < bs.Length; i++) bs[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
            for (int i = 0; i < asp.Length; i++) asp[i] = (float)((rng.NextDouble() * 2 - 1) * amp);
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
        }
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            if (cfg.HybridLayout!.LayerKind[l] == HybridLayerKind.GatedDeltaNet)
            {
                Add(l, "in_proj_qkv", hidden, convDim);
                Add(l, "in_proj_z", hidden, vDim);
                Add(l, "out_proj", vDim, hidden);
            }
            else
            {
                int kv = cfg.HybridLayout.HeadCountKv[l] * d;
                Add(l, "q_proj", hidden, 2 * nH * d);
                Add(l, "v_proj", hidden, kv);
                Add(l, "o_proj", nH * d, hidden);
            }
        }
        return adapter;
    }

    public static void Run(VulkanQwen4ExpTransformerModel model, ITokenizer tok, string[] prompts, string[] a, StringBuilder o)
    {
        int n = int.Parse(a[2]), reps = int.Parse(a[3]);
        string[] arms = a[4].Split(',');
        float amp = a.Length > 5 ? float.Parse(a[5]) : 0.02f;
        using var adapter = Build(model.Config, amp);
        var options = new InferenceOptions { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = n };
        var results = new Dictionary<string, List<double>>();
        for (int pi = 0; pi < prompts.Length; pi++)
        {
            if (a[1] != "all" && a[1] != pi.ToString()) continue;
            int[]? plainLora = null, plainBase = null;
            // One warm-up of the longest arm so pipeline caches and the adapter's staged factors are warm before the first measured run.
            RunArm(model, tok, "mtp+lora", prompts[pi], new InferenceOptions { Temperature = 0f, RepetitionPenalty = 1f, MaxTokens = 24 }, adapter);
            for (int rep = 0; rep < reps; rep++)
            {
                foreach (string arm in rep % 2 == 0 ? arms : arms.Reverse().ToArray())
                {
                    var r = RunArm(model, tok, arm, prompts[pi], options, adapter);
                    var t = r.Timings;
                    string key = $"p{pi} {arm}";
                    if (!results.TryGetValue(key, out var list)) results[key] = list = [];
                    list.Add(t.DecodeTokensPerSec);
                    if (arm == "plain+lora" && plainLora is null) plainLora = r.GeneratedTokenIds;
                    if (arm == "plain" && plainBase is null) plainBase = r.GeneratedTokenIds;
                    int[]? refIds = arm.EndsWith("+lora") ? plainLora : arm == "plain" ? null : plainBase;
                    string refName = arm.EndsWith("+lora") ? "plain+lora" : "plain";
                    string same = refIds is null || (arm == "plain" || arm == "plain+lora") && ReferenceEquals(r.GeneratedTokenIds, refIds) ? "n/a"
                        : r.GeneratedTokenIds.AsSpan().SequenceEqual(refIds) ? "=" + refName
                        : "DIFF@" + FirstDiff(r.GeneratedTokenIds, refIds) + " vs " + refName;
                    o.AppendLine($"p{pi} rep{rep} {arm,-11} tokens={r.GeneratedTokenIds.Length,4} decode {t.DecodeTokensPerSec,6:F2} tok/s  drafts={t.SpeculativeDraftTokens,4} accepted={t.SpeculativeAcceptedTokens,4} steps={t.SpeculativeSteps,4} {same}");
                }
            }
        }
        foreach (var kv in results)
        {
            var s = kv.Value.OrderBy(x => x).ToList();
            o.AppendLine($"  {kv.Key,-18} median {s[s.Count / 2]:F2} range {s[0]:F2}-{s[^1]:F2} tok/s (n={s.Count})");
        }
    }

    private static int FirstDiff(int[] a, int[] b) { int n = Math.Min(a.Length, b.Length); for (int i = 0; i < n; i++) if (a[i] != b[i]) return i; return n; }

    private static TextGenerator? _gated;

    private static InferenceResponse RunArm(VulkanQwen4ExpTransformerModel model, ITokenizer tok, string arm, string prompt, InferenceOptions options, ILoraAdapter adapter)
    {
        bool mtp = arm.StartsWith("mtp") || arm.StartsWith("gate");
        bool gated = arm.StartsWith("gate");   // the shipped CLI / server setting: mtpAdaptive on, one generator reused so the gate keeps its statistics across requests
        if (gated && _gated is not null) return _gated.Generate(prompt, options, adapter: arm.EndsWith("+lora") ? adapter : null);
        var gen = new TextGenerator(model, tok, (cfg, size) => model.CreateKvCache(size), mtpEnabled: mtp, mtpAdaptive: gated,
            hybridDrafts: new HybridDraftOptions(Forced: false, Suffix: false));
        if (gated) _gated = gen;
        return gen.Generate(prompt, options, adapter: arm.EndsWith("+lora") ? adapter : null);
    }
}
