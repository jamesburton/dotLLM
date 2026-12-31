using System.Text;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Engine;
using DotLLM.Engine.Samplers;
using DotLLM.Tokenizers;
using DotLLM.Vulkan;

// Diagnostics (not shipped), issue #2291 phase 3 GATE: how often is the round's first draft rejected while the head's RUNNER-UP at that step equals the token the target emits? A budget-matched
// 2-branch verify ([anchor, A1..Ak-1, B1]) turns each such round from 1 emitted token into >= 2 (B1 plus the target's token after it), and costs the last draft of branch A (a round that accepts
// all K drafts loses its bonus: k+1 -> k tokens). Build only if the net gain >= 5% tokens per round at the same row count.
//
//   branchgate <promptIdx|all> <tokens> <k>     (needs `attach`; greedy, host-logits draft path so the head's top-2 is visible)
internal static class BranchGate
{
    public static void Run(VulkanQwen4ExpTransformerModel model, ITokenizer tok, string[] prompts, string[] a, StringBuilder o)
    {
        int n = int.Parse(a[2]), k = int.Parse(a[3]);
        int vocab = model.Config.VocabSize;
        long rounds = 0, tokens = 0, firstRejected = 0, runnerUpHit = 0, full = 0, top1Hit = 0;
        var hist = new SortedDictionary<int, int>();
        for (int pi = 0; pi < prompts.Length; pi++)
        {
            if (a[1] != "all" && a[1] != pi.ToString()) continue;
            int[] ids = tok.Encode(prompts[pi]).ToArray();
            model.ResetSequenceState();
            using var kv = model.CreateKvCache(Math.Min(ids.Length + n + 16, model.DenseContextLimit));
            using var st = model.CreateMtpState(kv.MaxLength)!;
            var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
            int top1 = -1, top2 = -1;
            var dec = new MtpSpeculativeDecoder(greedy: true)
            {
                FirstDraftLogitsHook = logits =>
                {
                    int b = 0; for (int i = 1; i < logits.Length; i++) if (logits[i] > logits[b]) b = i;
                    int s = b == 0 ? 1 : 0; for (int i = 0; i < logits.Length; i++) if (i != b && logits[i] > logits[s]) s = i;
                    top1 = b; top2 = s;
                },
            };
            var gen = new List<int>();
            float[] last = [];
            for (int p = 0; p < ids.Length; p += 512)
            {
                int m = Math.Min(512, ids.Length - p);
                using var t = model.Forward(ids.AsSpan(p, m), Enumerable.Range(p, m).ToArray(), -1, kv, null, st, true);
                unsafe { last = new ReadOnlySpan<float>((void*)(t.DataPointer + (nint)((long)(t.Shape[0] - 1) * vocab * 4)), vocab).ToArray(); }
            }
            int g0 = 0; for (int i = 1; i < last.Length; i++) if (last[i] > last[g0]) g0 = i;
            gen.Add(g0);
            var buf = new int[k + 1];
            while (gen.Count < n)
            {
                int pos = ids.Length + gen.Count - 1;
                int kk = Math.Min(k, n - gen.Count);
                top1 = top2 = -1;
                var r = dec.DraftAndVerify(model, kv, st, pipeline, gen, null, pos, vocab, kk, buf);
                if (kk != k) { for (int i = 0; i < r.AcceptedCount && gen.Count < n; i++) gen.Add(buf[i]); continue; }   // the tail round is shorter: not counted
                rounds++; tokens += r.AcceptedCount;
                hist[r.AcceptedCount] = hist.GetValueOrDefault(r.AcceptedCount) + 1;
                if (buf[0] == top1) top1Hit++;
                else { firstRejected++; if (buf[0] == top2) runnerUpHit++; }
                if (r.AcceptedCount == k + 1) full++;
                for (int i = 0; i < r.AcceptedCount && gen.Count < n; i++) gen.Add(buf[i]);
            }
        }
        double perRound = (double)tokens / rounds;
        double pA = (double)runnerUpHit / rounds, pFull = (double)full / rounds;
        o.AppendLine($"branchgate K={k}: {rounds} rounds, {perRound:F3} tokens/round, first draft accepted {100.0 * top1Hit / rounds:F1}%, rejected {100.0 * firstRejected / rounds:F1}%");
        o.AppendLine($"  rejected AND head runner-up == target token: {runnerUpHit} rounds = {100 * pA:F1}% of rounds ({(firstRejected > 0 ? 100.0 * runnerUpHit / firstRejected : 0):F1}% of rejected first drafts)");
        o.AppendLine($"  rounds accepting all K (lose their bonus when A is trimmed by one row): {full} = {100 * pFull:F1}%");
        o.AppendLine($"  tokens/round histogram: {string.Join(" ", hist.Select(kv2 => $"{kv2.Key}:{kv2.Value}"))}");
        o.AppendLine($"  predicted gain, B = one row, A trimmed by one (>= +1 token per hit, -1 per full round): {(pA - pFull) / perRound * 100:F1}% tokens/round; without the trim cost (an upper bound with an extra row): {pA / perRound * 100:F1}%");
        o.AppendLine("  gate: build only if the trimmed prediction >= +5%");
    }
}
