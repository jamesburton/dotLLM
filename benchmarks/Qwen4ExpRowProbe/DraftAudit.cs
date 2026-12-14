using System.Diagnostics;
using System.Text;
using DotLLM.Core.Configuration;
using DotLLM.Tokenizers;
using DotLLM.Engine;
using DotLLM.Engine.Samplers;
using DotLLM.Vulkan;

// #2239 round 2, M1 gate: record every MTP draft (full-head arg-max) with its accept outcome and the committed context, so the outside-rate of any
// candidate shortlist can be computed offline (python: draft_audit.py). The probe drafts the K tokens itself (ForwardMtpArgMax) and hands them to the
// decoder as external drafts, which are verified exactly like head drafts (same forward, same rollback), so the run IS a normal greedy MTP run.
//
// Output <dir>/<label>.draft.tsv: commitLen  step  draftToken  accepted     and <dir>/<label>.seq.i32 (prompt + every committed token, int32).
internal static class DraftAudit
{
    public static readonly (string Label, string Text)[] ExtraPrompts =
    {
        ("code2", "using System;\nusing System.Collections.Generic;\n\npublic sealed class LruCache<TKey, TValue> where TKey : notnull\n{\n    private readonly int _capacity;\n    private readonly Dictionary<TKey, LinkedListNode<(TKey Key, TValue Value)>> _map = new();\n    private readonly LinkedList<(TKey Key, TValue Value)> _list = new();\n\n    public LruCache(int capacity) => _capacity = capacity;\n\n    // Implement TryGet, Put (evicting the least recently used entry) and a Count property.\n"),
        ("german", "Die Geschichte der Stadt Berlin reicht bis ins 13. Jahrhundert zurück. Beschreibe ausführlich, wie sich die Stadt nach dem Zweiten Weltkrieg und nach dem Fall der Mauer im Jahr 1989 verändert hat, und nenne die wichtigsten Sehenswürdigkeiten."),
        ("chinese", "请详细介绍一下长城的历史，包括它是在哪些朝代修建的、主要的作用是什么，以及今天它对中国文化和旅游业有什么意义。"),
        ("chat", "<|im_start|>user\nWrite a short Python function that parses an ISO-8601 date string and returns the day of the week, then explain each line.<|im_end|>\n<|im_start|>assistant\n"),
    };

    /// <summary>M2 trace: draft through ForwardMtp (full row) and record top-1 probability + margin per draft.</summary>
    public static bool Confidence { get; set; }

    /// <summary>#2239 M2 probe: with <see cref="Confidence"/>, draft position 0 reads its pTop on the host (both arms pay it); a round whose pTop_0 is
    /// below this threshold verifies one draft instead of K. 0 = never truncate (the control arm). Later positions always use the device argmax.</summary>
    public static double GateTheta { get; set; }

    /// <summary>M2 A/B mode: confidence only at position 0 (equal cost in both arms), gate by <see cref="GateTheta"/>.</summary>
    public static bool GateMode { get; set; }

    public static unsafe void Run(VulkanQwen4ExpTransformerModel model, ITokenizer tok, string label, int[] ids, int n, int k, string dir, int vocab, StringBuilder o)
    {
        Directory.CreateDirectory(dir);
        int cap = Math.Min(ids.Length + n + 16, model.DenseContextLimit);
        model.ResetSequenceState();
        using var kv = model.CreateKvCache(cap);
        using var st = model.CreateMtpState(kv.MaxLength)!;
        var dec = new MtpSpeculativeDecoder(greedy: true);
        var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
        float[] last = Array.Empty<float>();
        for (int p = 0; p < ids.Length; p += 512)
        {
            int m = Math.Min(512, ids.Length - p);
            using var lg = model.Forward(ids.AsSpan(p, m), Enumerable.Range(p, m).ToArray(), -1, kv, null, st, true);
            unsafe { last = new ReadOnlySpan<float>((void*)(lg.DataPointer + (nint)((long)(lg.Shape[0] - 1) * vocab * 4)), vocab).ToArray(); }
        }
        var gen = new List<int> { IndexOfMax(last) };
        var buf = new int[k + 1];
        var drafts = new int[k];
        var pTop = new double[k]; var margin = new double[k];
        var tsv = new StringBuilder();
        int rounds = 0, steps = 0, acc = 0;
        var t0 = Stopwatch.GetTimestamp();
        while (gen.Count < n)
        {
            int pos = ids.Length + gen.Count - 1;
            int kk = Math.Min(k, n - gen.Count);
            int commitLen = ids.Length + gen.Count;
            int d = gen[^1];
            for (int i = 0; i < kk; i++)
            {
                if (!Confidence || (GateMode && i > 0)) { d = model.ForwardMtpArgMax(st, d, pos + i); drafts[i] = d; pTop[i] = double.NaN; margin[i] = double.NaN; continue; }
                // #2239 r2 M2: the full draft row -> top-1 probability and the top-1 / top-2 logit margin (same argmax as the device path, lowest id on ties)
                using var lg = model.ForwardMtp(st, d, pos + i);
                var row = new ReadOnlySpan<float>((void*)lg.DataPointer, vocab);
                int b = 0; for (int j = 1; j < row.Length; j++) if (row[j] > row[b]) b = j;
                float m1 = row[b], m2 = float.NegativeInfinity; double z = 0;
                for (int j = 0; j < row.Length; j++) { if (j != b && row[j] > m2) m2 = row[j]; z += Math.Exp(row[j] - m1); }
                d = b; drafts[i] = d; pTop[i] = 1.0 / z; margin[i] = m1 - m2;
                if (GateMode && i == 0 && pTop[0] < GateTheta) { kk = 1; break; }
            }
            var r = dec.DraftAndVerify(model, kv, st, pipeline, gen, null, pos, vocab, kk, buf, allowZeroDraft: false, adapter: null, externalDrafts: drafts.AsSpan(0, kk));
            int accepted = r.AcceptedCount - 1;   // drafts accepted (the last emitted token is the verify's own)
            for (int i = 0; i < kk; i++)
            {
                tsv.Append(commitLen).Append('\t').Append(i).Append('\t').Append(drafts[i]).Append('\t').Append(i < accepted ? 1 : 0);
                if (Confidence) tsv.Append('\t').Append(pTop[i].ToString("G6", System.Globalization.CultureInfo.InvariantCulture)).Append('\t').Append(margin[i].ToString("G6", System.Globalization.CultureInfo.InvariantCulture));
                tsv.Append('\n');
            }
            rounds++; steps += kk; acc += accepted;
            for (int i = 0; i < r.AcceptedCount && gen.Count < n; i++) gen.Add(buf[i]);
        }
        double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        File.WriteAllText(Path.Combine(dir, label + ".draft.tsv"), tsv.ToString());
        var seq = ids.Concat(gen).ToArray();
        File.WriteAllBytes(Path.Combine(dir, label + ".seq.i32"), System.Runtime.InteropServices.MemoryMarshal.AsBytes(seq.AsSpan()).ToArray());
        string text = tok.Decode(gen.ToArray());
        File.WriteAllText(Path.Combine(dir, label + ".gen.txt"), text);
        o.AppendLine($"draudit {label}: ctx={ids.Length} n={n} K={k} rounds {rounds} draft steps {steps} accepted {acc} ({100.0 * acc / Math.Max(steps, 1):F1}%), tokens/round {(double)(n - 1) / rounds:F2}, {ms:F0} ms");
    }

    private static int IndexOfMax(ReadOnlySpan<float> r) { int b = 0; for (int i = 1; i < r.Length; i++) if (r[i] > r[b]) b = i; return b; }
}
