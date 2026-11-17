using System.Diagnostics;
using System.Globalization;
using System.Text.RegularExpressions;
using DotLLM.ChunkReuse;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.ChatTemplates;

namespace ChunkKvLab;

internal sealed record E8Options(
    string ModelPath, string TranscriptDir, string[] Edits, string[] Arms, int[] Budgets, int Seed, int MaxInstances, int Threads, string OutCsv,
    int ShiftError = 0, int MaxReference = 96);

/// <summary>
/// E8: chunk reuse of chat-history messages after the system prompt / tool list changed. One instance = one recorded transcript x
/// one edit. Every arm is scored against the greedy output of a FULL prefill of the NEW context (not the recorded turn), so the
/// edit's own effect on the output is not charged to reuse; the recorded turn only gates the harness (under <c>none</c> the full
/// prefill must reproduce it). Output: one CSV row per arm, budget and seed. Resumable per row; a provenance block (model id,
/// fingerprint, harness commit, args) is appended to <c>&lt;out&gt;.provenance.txt</c> at every start.
/// </summary>
internal static class E8Command
{
    private const string Header = "instance,transcript,edit,arm,pct,budget,selected,reused_tokens,prefix_old,prefix_new,context_tokens,forward_calls,recompute_ms,"
        + "mask_nll,cont_nll,mask_em,greedy_run,kl_cont,top1_cont,kl_mask,top1_mask,model_id,seed,query_tokens,continuation_tokens,mask_count,"
        + "harness_prompt_tokens,server_prompt_tokens,ref_matches_recorded,full_prefill_ms,ref_gen_ms,shift_error,ref_first_diff,ref_margin_at_diff,ref_min_margin_mask";

    /// <summary>A logit gap at or below which a flipped greedy token counts as a knife-edge tie (numeric noise), not a harness fault.</summary>
    internal const float TieMargin = 0.25f;

    private static readonly Regex Turn = new(@"-t(\d+)$", RegexOptions.Compiled | RegexOptions.CultureInvariant);

    /// <summary>Deterministic selection: round-robin over task families (the transcript id without its turn suffix), deepest turn first
    /// inside a family, so a small <paramref name="max"/> does not take the first files alphabetically.</summary>
    internal static string[] Select(IEnumerable<string> files, int max)
    {
        static string Family(string f) => Turn.Replace(Path.GetFileNameWithoutExtension(f), "");
        static int TurnOf(string f) => Turn.Match(Path.GetFileNameWithoutExtension(f)) is { Success: true } m ? int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture) : 0;
        List<Queue<string>> families = files.GroupBy(Family, StringComparer.Ordinal).OrderBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => new Queue<string>(g.OrderByDescending(TurnOf).ThenBy(f => f, StringComparer.Ordinal))).ToList();
        var picked = new List<string>();
        while (families.Any(q => q.Count > 0) && (max <= 0 || picked.Count < max))
            foreach (Queue<string> q in families)
                if (q.Count > 0 && (max <= 0 || picked.Count < max)) picked.Add(q.Dequeue());
        return picked.ToArray();
    }

    /// <summary>The row keys (<c>arm|pct|seed</c>) a run with these arms and budgets writes for one instance, in addition to the full-prefill row.</summary>
    internal static int ExpectedRows(IEnumerable<string> arms, int budgets, bool randomSeeds = true) =>
        1 + arms.Distinct(StringComparer.Ordinal).Sum(a => a is "naive" or "split" ? 1 : a == "random" && randomSeeds ? 3 * budgets : budgets);

    private static string HarnessCommit()
    {
        try
        {
            using Process? p = Process.Start(new ProcessStartInfo("git", $"-C \"{AppContext.BaseDirectory}\" rev-parse HEAD")
            { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false });
            string o = p!.StandardOutput.ReadToEnd().Trim();
            p.WaitForExit(5000);
            return p.ExitCode == 0 && o.Length > 0 ? o : "unknown";
        }
        catch (Exception ex) when (ex is IOException or System.ComponentModel.Win32Exception or InvalidOperationException) { return "unknown"; }
    }

    public static int Run(E8Options o)
    {
        var total = Stopwatch.StartNew();
        var ci = CultureInfo.InvariantCulture;
        CultureInfo.CurrentCulture = ci;
        foreach (string e in o.Edits)
            if (!E8Edits.Every.Contains(e, StringComparer.Ordinal)) throw new ArgumentException($"unknown edit '{e}'");
        string[] files = Directory.EnumerateFiles(o.TranscriptDir, "*.json").OrderBy(f => f, StringComparer.Ordinal).ToArray();
        if (files.Length == 0) throw new ArgumentException($"no *.json transcripts under {o.TranscriptDir}");
        files = Select(files, o.MaxInstances);

        E8Core.DiagPrefixFromContext = Environment.GetEnvironmentVariable("E8_DIAG_PREFIX") == "1";
        using LabModel lab = LabModel.Load(o.ModelPath, o.Threads);
        JinjaChatTemplate? template = GgufChatTemplateFactory.TryCreate(lab.Metadata, lab.Tokenizer);
        if (template is null) throw new InvalidOperationException("the model has no chat template");

        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(o.OutCsv))!);
        var done = new HashSet<string>(StringComparer.Ordinal);
        bool exists = File.Exists(o.OutCsv);
        if (exists)
        {
            string[] lines = File.ReadAllLines(o.OutCsv);
            if (lines.Length > 0 && !string.Equals(lines[0], Header, StringComparison.Ordinal))
                throw new InvalidDataException($"{o.OutCsv} has a different column layout; write to a new file");
            foreach (string line in lines.Skip(1))
            {
                string[] f = line.Split(',');
                if (f.Length > 22) done.Add($"{f[0]}|{f[3]}|{f[4]}|{f[22]}");
            }
        }
        string commit = HarnessCommit();
        File.AppendAllText(o.OutCsv + ".provenance.txt",
            $"--- {DateTime.UtcNow:O}\nmodel {o.ModelPath}\nmodel id {lab.ModelId}\nfingerprint {lab.Fingerprint}\nharness commit {commit}\nargs edits={string.Join(',', o.Edits)} "
            + $"arms={string.Join(',', o.Arms)} budgets={string.Join(',', o.Budgets)} seed={o.Seed} instances={files.Length} shift_error={o.ShiftError}\nresumed rows {done.Count}\n");
        using var csv = new StreamWriter(o.OutCsv, append: true) { AutoFlush = true };
        if (!exists) csv.WriteLine(Header);

        string[] arms = ["naive", .. o.Arms.Where(a => a != "naive")];
        int expected = ExpectedRows(arms, o.Budgets.Length);
        int ran = 0, skipped = 0, invalid = 0, fidelityChecked = 0, fidelityFailed = 0, fidelityTies = 0;
        foreach (string file in files)
        {
            E8Transcript t = E8Transcript.Load(file);
            if (t.ModelId.Length > 0 && !string.Equals(t.ModelId, lab.ModelId, StringComparison.Ordinal))
                throw new InvalidDataException($"transcript '{t.Id}' was recorded on {t.ModelId}, not on the loaded model {lab.ModelId}");
            foreach (string edit in o.Edits)
            {
                string instance = $"{t.Id}/{edit}";
                if (done.Count(k => k.StartsWith(instance + "|", StringComparison.Ordinal)) >= expected) { skipped++; continue; }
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
                E8Result res = E8Core.Run(lab, c, arms, o.Budgets, o.Seed, o.ShiftError, generateReference: true, maxReference: o.MaxReference);
                int reused = c.Chunks.Sum(x => x.Length);
                // Where the full-prefill output and the recorded turn part ways, and how close that position was to a tie: a flip at a
                // near-tie is numeric noise between the server's and the harness's prefill, not a harness fault.
                int firstDiff = 0;
                while (firstDiff < res.RefContinuation.Length && firstDiff < c.Continuation.Length && res.RefContinuation[firstDiff] == c.Continuation[firstDiff]) firstDiff++;
                bool diverged = firstDiff < Math.Min(c.MaskCount, res.RefContinuation.Length);
                float marginAtDiff = diverged && firstDiff < res.RefMargins.Length ? res.RefMargins[firstDiff] : float.NaN;
                float minMargin = res.RefMargins.Length == 0 ? float.NaN : res.RefMargins.Take(res.RefMaskCount).Min();
                foreach (E8Arm a in res)
                {
                    if (!done.Add($"{instance}|{a.Arm}|{a.Pct.ToString(ci)}|{a.Seed.ToString(ci)}")) continue;
                    E4Command.Eval e = a.Eval;
                    csv.WriteLine(string.Join(',', instance, t.Id, edit, a.Arm, a.Pct.ToString(ci), a.Budget.ToString(ci), a.Selected.ToString(ci),
                        reused.ToString(ci), c.OldPrefix.Length.ToString(ci), c.NewPrefix.Length.ToString(ci),
                        (c.NewPrefix.Length + reused).ToString(ci), a.ForwardCalls.ToString(ci), a.RecomputeMs.ToString("F1", ci),
                        e.MaskNll.ToString("G6", ci), e.ContNll.ToString("G6", ci), e.MaskEm ? "1" : "0", e.GreedyRun.ToString(ci),
                        e.KlCont.ToString("G6", ci), e.Top1Cont.ToString("G6", ci), e.KlMask.ToString("G6", ci), e.Top1Mask.ToString("G6", ci),
                        lab.ModelId, a.Seed.ToString(ci), c.Query.Length.ToString(ci), res.RefContinuation.Length.ToString(ci), res.RefMaskCount.ToString(ci),
                        (c.NewPrefix.Length + reused + c.Query.Length).ToString(ci), t.ServerPromptTokens?.ToString(ci) ?? "",
                        res.RefMatchesRecorded ? "1" : "0", res.FullPrefillMs.ToString("F0", ci), res.RefGenMs.ToString("F0", ci), o.ShiftError.ToString(ci),
                        diverged ? firstDiff.ToString(ci) : "", float.IsNaN(marginAtDiff) ? "" : marginAtDiff.ToString("G4", ci), float.IsNaN(minMargin) ? "" : minMargin.ToString("G4", ci)));
                }
                ran++;
                if (Environment.GetEnvironmentVariable("E8_DUMP_DIR") is { Length: > 0 } dd)
                {
                    File.WriteAllText(Path.Combine(dd, $"{t.Id}.{edit}.ref.txt"), lab.Tokenizer.Decode(res.RefContinuation));
                    Console.WriteLine($"[e8] {instance}: ref and recorded turn first differ at token {firstDiff} (ref {res.RefContinuation.Length}, recorded {c.Continuation.Length}, mask {c.MaskCount})");
                }
                int harness = c.NewPrefix.Length + reused + c.Query.Length;
                if (edit == "none")
                {
                    fidelityChecked++;
                    bool tie = !res.RefMatchesRecorded && !float.IsNaN(marginAtDiff) && marginAtDiff <= TieMargin;
                    if (tie) fidelityTies++;
                    else if (!res.RefMatchesRecorded) fidelityFailed++;
                    Console.WriteLine($"[e8] {instance}: harness prompt {harness} tokens vs server {t.ServerPromptTokens?.ToString(ci) ?? "?"}; "
                        + $"full prefill reproduces the recorded turn: {(res.RefMatchesRecorded ? "yes" : tie ? $"no, but the first difference (token {firstDiff}) is a near-tie (margin {marginAtDiff:G3} <= {TieMargin})" : $"NO (fidelity failure; first difference at token {firstDiff}, margin {marginAtDiff:G3})")}");
                }
                Console.WriteLine($"[e8] {instance}: reused {reused} tokens, new prefix {c.NewPrefix.Length}, ref {res.RefContinuation.Length} tokens "
                    + $"(mask {res.RefMaskCount}, recorded-match {res.RefMatchesRecorded}), {res.Arms.Count} rows in {sw.Elapsed.TotalSeconds:F0} s");
            }
        }
        Console.WriteLine($"e8: {ran} instances run, {skipped} resumed, {invalid} skipped as invalid in {total.Elapsed.TotalMinutes:F1} min -> {o.OutCsv}");
        if (fidelityChecked > 0)
            Console.WriteLine($"e8: fidelity gate (edit none): {fidelityChecked - fidelityFailed - fidelityTies}/{fidelityChecked} full prefills reproduce the recorded turn, {fidelityTies} differ only at a near-tie, {fidelityFailed} fail");
        return fidelityFailed > 0 ? 3 : 0;
    }
}
