using System.Diagnostics;
using System.Globalization;
using DotLLM.ChunkReuse;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.ChatTemplates;

namespace ChunkKvLab;

internal sealed record E8Options(
    string ModelPath, string TranscriptDir, string[] Edits, string[] Arms, int[] Budgets, int Seed, int MaxInstances, int Threads, string OutCsv);

/// <summary>
/// E8: chunk reuse of chat-history messages after the system prompt / tool list changed. One instance = one recorded transcript x
/// one edit. Output: one CSV row per arm and budget. Resumable: a rerun skips the (transcript, edit) instances already in the
/// CSV (the CSV is appended instance by instance; a provenance block is appended to <c>&lt;out&gt;.provenance.txt</c> at every start).
/// </summary>
internal static class E8Command
{
    private const string Header = "instance,transcript,edit,arm,pct,budget,selected,reused_tokens,prefix_old,prefix_new,context_tokens,forward_calls,recompute_ms,"
        + "mask_nll,cont_nll,mask_em,greedy_run,kl_cont,top1_cont,kl_mask,top1_mask,model_id,seed,query_tokens,continuation_tokens,mask_count,harness_prompt_tokens,server_prompt_tokens";

    public static int Run(E8Options o)
    {
        var total = Stopwatch.StartNew();
        var ci = CultureInfo.InvariantCulture;
        CultureInfo.CurrentCulture = ci;
        foreach (string e in o.Edits)
            if (!E8Edits.All.Contains(e, StringComparer.Ordinal)) throw new ArgumentException($"unknown edit '{e}'");
        string[] files = Directory.EnumerateFiles(o.TranscriptDir, "*.json").OrderBy(f => f, StringComparer.Ordinal).ToArray();
        if (files.Length == 0) throw new ArgumentException($"no *.json transcripts under {o.TranscriptDir}");
        if (o.MaxInstances > 0) files = files.Take(o.MaxInstances).ToArray();

        E8Core.DiagPrefixFromContext = Environment.GetEnvironmentVariable("E8_DIAG_PREFIX") == "1";
        using LabModel lab = LabModel.Load(o.ModelPath, o.Threads);
        JinjaChatTemplate? template = GgufChatTemplateFactory.TryCreate(lab.Metadata, lab.Tokenizer);
        if (template is null) throw new InvalidOperationException("the model has no chat template");

        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(o.OutCsv))!);
        var done = new HashSet<string>(StringComparer.Ordinal);
        bool exists = File.Exists(o.OutCsv);
        if (exists)
            foreach (string line in File.ReadLines(o.OutCsv).Skip(1))
            {
                string[] f = line.Split(',');
                if (f.Length > 2) done.Add(f[0]);
            }
        File.AppendAllText(o.OutCsv + ".provenance.txt",
            $"--- {DateTime.UtcNow:O}\nmodel {o.ModelPath}\nmodel id {lab.ModelId}\nfingerprint {lab.Fingerprint}\nargs edits={string.Join(',', o.Edits)} "
            + $"arms={string.Join(',', o.Arms)} budgets={string.Join(',', o.Budgets)} seed={o.Seed} instances={files.Length}\nresumed {done.Count} instances\n");
        using var csv = new StreamWriter(o.OutCsv, append: true) { AutoFlush = true };
        if (!exists) csv.WriteLine(Header);

        int ran = 0, skipped = 0, invalid = 0;
        foreach (string file in files)
        {
            E8Transcript t = E8Transcript.Load(file);
            foreach (string edit in o.Edits)
            {
                string instance = $"{t.Id}/{edit}";
                if (done.Contains(instance)) { skipped++; continue; }
                E8Case c;
                try { c = E8Context.BuildCase(template, lab.Tokenizer, t, edit); }
                catch (InvalidDataException ex)
                {
                    invalid++;
                    Console.WriteLine($"[e8] skip {instance}: {ex.Message}");
                    continue;
                }
                if (c.Chunks.Length == 0) { invalid++; Console.WriteLine($"[e8] skip {instance}: no history to reuse"); continue; }
                var sw = Stopwatch.StartNew();
                IReadOnlyList<E8Arm> arms = E8Core.Run(lab, c, ["naive", .. o.Arms.Where(a => a != "naive")], o.Budgets, o.Seed);
                int reused = c.Chunks.Sum(x => x.Length);
                foreach (E8Arm a in arms)
                {
                    E4Command.Eval e = a.Eval;
                    csv.WriteLine(string.Join(',', instance, t.Id, edit, a.Arm, a.Pct.ToString(ci), a.Budget.ToString(ci), a.Selected.ToString(ci),
                        reused.ToString(ci), c.OldPrefix.Length.ToString(ci), c.NewPrefix.Length.ToString(ci),
                        (c.NewPrefix.Length + reused).ToString(ci), a.ForwardCalls.ToString(ci), a.RecomputeMs.ToString("F1", ci),
                        e.MaskNll.ToString("G6", ci), e.ContNll.ToString("G6", ci), e.MaskEm ? "1" : "0", e.GreedyRun.ToString(ci),
                        e.KlCont.ToString("G6", ci), e.Top1Cont.ToString("G6", ci), e.KlMask.ToString("G6", ci), e.Top1Mask.ToString("G6", ci),
                        lab.ModelId, o.Seed.ToString(ci), c.Query.Length.ToString(ci), c.Continuation.Length.ToString(ci), c.MaskCount.ToString(ci),
                        (c.NewPrefix.Length + reused + c.Query.Length).ToString(ci), t.ServerPromptTokens?.ToString(ci) ?? ""));
                }
                ran++;
                if (edit == "none" && t.ServerPromptTokens is int sp)
                    Console.WriteLine($"[e8] {instance}: harness prompt {c.NewPrefix.Length + reused + c.Query.Length} tokens vs server {sp}");
                Console.WriteLine($"[e8] {instance}: reused {reused} tokens, new prefix {c.NewPrefix.Length}, {arms.Count} rows in {sw.Elapsed.TotalSeconds:F0} s");
            }
        }
        Console.WriteLine($"e8: {ran} instances run, {skipped} resumed, {invalid} skipped as invalid in {total.Elapsed.TotalMinutes:F1} min -> {o.OutCsv}");
        return 0;
    }
}
