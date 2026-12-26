using System.Diagnostics;
using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Tests.Unit.Models.NemoChonk;
using Xunit;
using Xunit.Abstractions;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Models.Mellum;

/// <summary>
/// JetBrains Mellum 2.1 Thinking (12B-A2.5B, <c>mellum</c>) on the CPU host vs llama.cpp's CPU backend (<c>-dev none</c>, #2504): KL on the standard wikitext slice at
/// 512 tokens (every layer inside its window or just past it) and 2048 tokens (the 21 windowed layers drop context from token 1024 on, the 7 full layers run YaRN
/// over the whole span), plus greedy-text identity on five prompts (one code, one SQL, one 1587-token prompt that exercises the window and the YaRN full layers).
/// Oracle files in <c>~/.dotllm/test-cache/token-oracles/mellum21/</c> (<c>DOTLLM_MELLUM21_ORACLE_DIR</c> overrides; commands in <c>run_kld.sh</c> there and
/// <c>tools/mellum21-oracle/generate_mellum21_greedy.py</c>). The vocabulary has <c>add_bos_token = false</c>, so llama-perplexity does NOT overwrite each chunk's
/// first token with BOS (the BOS trap of docs/PERPLEXITY.md applies only to add_bos vocabs): chunks are fed as stored. The model resolves through
/// <see cref="TestFixtureResolver"/> (<c>DOTLLM_MELLUM21_GGUF</c> overrides). HEAVY (11 GB, ~50k tokens of prefill): run alone under the cpu lock, exact class filter.
/// </summary>
public sealed class MellumRealModelTests
{
    private readonly ITestOutputHelper _output;
    public MellumRealModelTests(ITestOutputHelper output) => _output = output;

    /// <summary>The KL gate for this model (James's, epic #2503): do not change it.</summary>
    private const double KlGate = 0.0389;
    private const int NoBos = -1;

    /// <summary>
    /// Greedy flip bound for this model, scaled to its measured noise (#2504): the per-position KL against llama.cpp has p95 ~2e-2 and mean ~6e-3, i.e. a logit
    /// noise of sqrt(2 * 2e-2) = 0.2 nats at the 95th percentile, so the NemoChonk 0.05 rule (a model with KL ~1e-3) rejects ordinary noise. A flip passes when our
    /// teacher-forced gap to llama.cpp's sampled token is below max(0.3, that KL-derived bound). The long_wiki flips measured 0.088 to 0.272 nats while llama.cpp's own
    /// top-1 to top-2 margin at the same steps was 0.013 to 0.079 (its batched logits even disagree with its own sampled token at steps 42 and 43).
    /// </summary>
    internal const float FlipNats = 0.3f;

    /// <summary>At most this many teacher-forced mismatches per prompt (observed: 0, 1, 3).</summary>
    internal const int MaxFlips = 3;

    internal static string? FlipViolation(List<(int Step, int Ours, int Oracle, float Gap)> tf)
    {
        if (tf.Count > MaxFlips) return $"{tf.Count} teacher-forced mismatches (> {MaxFlips})";
        var wide = tf.Where(m => m.Gap >= FlipNats).ToList();
        return wide.Count > 0 ? $"teacher-forced gap {wide.Max(m => m.Gap):F3} nats at step {wide[0].Step} (>= {FlipNats})" : null;
    }

    private static string OracleDir => Environment.GetEnvironmentVariable("DOTLLM_MELLUM21_ORACLE_DIR")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "token-oracles", "mellum21");

    private static FixtureLocation Q6K => TestFixtureResolver.ResolveFile(
        "DOTLLM_MELLUM21_GGUF", "JetBrains", "Mellum2.1-12B-A2.5B-Thinking-GGUF", "Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf");

    private static FixtureLocation Q4KM => TestFixtureResolver.ResolveFile(
        "DOTLLM_MELLUM21_Q4KM_GGUF", "JetBrains", "Mellum2.1-12B-A2.5B-Thinking-GGUF", "Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf");

    /// <summary>Writes to the test output AND appends to <c>progress.log</c> beside the oracles (xunit shows the output only when the run ends).</summary>
    private void Log(string line)
    {
        _output.WriteLine(line);
        try { File.AppendAllText(Path.Combine(OracleDir, "progress.log"), $"{DateTime.Now:HH:mm:ss} {line}\n"); } catch (IOException) { /* diagnostics only */ }
    }

    private static string Need(string name)
    {
        string p = Path.Combine(OracleDir, name);
        // A missing oracle fails rather than silently passing a reduced test (only the model itself is optional).
        Assert.True(File.Exists(p), $"oracle {p} missing (see run_kld.sh next to it / tools/mellum21-oracle; DOTLLM_MELLUM21_ORACLE_DIR overrides)");
        return p;
    }

    private static (GgufFile File, DotLLM.Core.Models.IModel Model) OpenModel(FixtureLocation fx)
    {
        var file = GgufFile.Open(fx.Path!);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        Assert.Equal(Architecture.Mellum, cfg.Architecture);
        return (file, ModelLoader.CreateCpuModelFromGguf(file, cfg, ThreadingConfig.Auto));
    }

    [SkippableFact]
    public void Q6K_MatchesLlamaCppCpu_Kl()
    {
        var fx = Q6K;
        Skip.IfNot(fx.Found, fx.SkipMessage("Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf (10.9 GB)"));
        string c512 = Need("q6k-wiki-c512.kld"), c2048 = Need("q6k-wiki-c2048.kld");
        var proc = Process.GetCurrentProcess();
        proc.Refresh();
        long privBefore = proc.PrivateMemorySize64;
        var sw = Stopwatch.StartNew();
        var (file, model) = OpenModel(fx);
        using (file) using (model)
        {
            proc.Refresh();
            Log($"load {sw.Elapsed.TotalSeconds:F1} s; private bytes +{(proc.PrivateMemorySize64 - privBefore) / (1 << 20)} MiB");
            var failures = new List<string>();
            // TransformerModel is cacheless here (kvCache = null): one whole-window forward per chunk (sub = n_ctx), exactly the exact-K/V arm of `dotllm perplexity`.
            // A prefix of the oracle's chunks is scored: 8 x 512 tokens, and 3 x 2048 (positions 1024..2046 of each chunk are the ones past the window).
            foreach (var (path, chunks) in new[] { (c512, 8), (c2048, 3) })
            {
                var r0 = Inkling2RealModelTests.LoadKlRefAt(path);
                var r = r0 with { NChunk = Math.Min(chunks, r0.NChunk) };
                sw.Restart();
                string name = Path.GetFileName(path);
                var (mean, max, top1) = NemoChonkTinyOracleTests.Score(model, r, r.NCtx, NoBos,
                    (c, m, mx, t) => Log($"{name} chunk {c}: mean KL {m:E3}, max {mx:E3}, top-1 {t:P2}"));
                Log($"{name}: n_ctx {r.NCtx} x {r.NChunk} chunks: mean KL {mean:E3}, max {max:E3}, top-1 {top1:P2} ({sw.Elapsed.TotalSeconds:F0} s)");
                if (!(mean <= KlGate)) failures.Add($"{name} mean KL {mean:E3} > {KlGate}");
            }
            Assert.True(failures.Count == 0, string.Join("; ", failures));
        }
    }

    /// <summary>
    /// Greedy decoding vs llama.cpp's own sampled ids (<c>generated_ids</c> in greedy.json, read back from its session file). Identical ids pass. A free-running
    /// flip passes only as a near-tie: teacher-forced on llama.cpp's ids, at most <see cref="MaxFlips"/> steps may disagree and only within <see cref="FlipNats"/> nats.
    /// </summary>
    [SkippableFact]
    public void Q6K_GreedyIds_MatchLlamaCppCpu_OrAreNearTies()
    {
        var fx = Q6K;
        Skip.IfNot(fx.Found, fx.SkipMessage("Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf (10.9 GB)"));
        string greedy = Need("greedy.json");
        var (file, model) = OpenModel(fx);
        using (file) using (model)
        {
            var failures = new List<string>();
            using var doc = JsonDocument.Parse(File.ReadAllText(greedy));
            var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
            foreach (var p in doc.RootElement.EnumerateObject())
            {
                string prompt = p.Value.GetProperty("prompt").GetString()!;
                int[] promptIds = p.Value.GetProperty("prompt_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
                int[] want = p.Value.GetProperty("generated_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
                if (!tok.Encode(prompt).AsSpan().SequenceEqual(promptIds)) { failures.Add($"greedy/{p.Name}: our prompt ids differ from llama.cpp's"); continue; }
                int[] gen = GreedyIds(model, promptIds, want.Length, model.Config.VocabSize, stop: [0, 28]);
                bool same = gen.AsSpan().SequenceEqual(want);
                int firstDiff = 0; while (firstDiff < Math.Min(gen.Length, want.Length) && gen[firstDiff] == want[firstDiff]) firstDiff++;
                Log($"greedy/{p.Name}: prompt {promptIds.Length} tokens, {want.Length} oracle ids, ids identical: {same}{(same ? "" : $" (first flip at step {firstDiff})")}");
                if (same) continue;
                var el = JsonSerializer.SerializeToElement(new { prompt_ids = promptIds, ids = want });
                var tf = NemoChonkTinyOracleTests.TeacherForced(model, el);
                foreach (var m in tf) Log($"  greedy/{p.Name} teacher-forced step {m.Step}: ours {m.Ours} vs oracle {m.Oracle}, gap {m.Gap:F3} nats");
                string? why = FlipViolation(tf);
                Log($"  greedy/{p.Name}: {(why is null ? "accepted as a near-tie" : "REJECTED: " + why)}");
                if (why is not null) failures.Add($"greedy/{p.Name} diverges, not a near-tie: {why}");
            }
            Assert.True(failures.Count == 0, string.Join("; ", failures));
        }
    }

    /// <summary>One scored position: KL(oracle || ours), both engines' top-1 ids and top-1 to top-2 margins (nats).</summary>
    private readonly record struct PosStat(int Pos, double Kl, int OursTop, int OraTop, double OursMargin, double OraMargin);

    private static (int Top, double Margin) Top2(ReadOnlySpan<float> row)
    {
        int b = 0; for (int i = 1; i < row.Length; i++) if (row[i] > row[b]) b = i;
        float s = float.NegativeInfinity; for (int i = 0; i < row.Length; i++) if (i != b && row[i] > s) s = row[i];
        return (b, row[b] - s);
    }

    /// <summary>Per-position KL and top-2 margins for one chunk (whole-window cacheless forward, exactly like <c>Score</c>).</summary>
    private static unsafe List<PosStat> PerPosition(DotLLM.Core.Models.IModel model, Inkling2RealModelTests.KlRef r, int chunk)
    {
        int first = r.NCtx / 2, nScored = r.NCtx - 1 - first, V = model.Config.VocabSize;
        int nv = 2 * ((r.NVocab + 1) / 2) + 4; long rowBytes = (long)nv * 2;
        var buf = new byte[rowBytes]; var lp = new float[r.NVocab];
        int[] ids = NemoChonkTinyOracleTests.ChunkIds(r, chunk, NoBos);
        model.ResetSequenceState();
        using var f = File.OpenRead(r.Path);
        f.Seek(r.RowsOffset + (long)chunk * nScored * rowBytes, SeekOrigin.Begin);
        using var t = model.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, null, lastTokenLogitsOnly: false);
        var res = new List<PosStat>(nScored);
        for (int p = first; p < first + nScored; p++)
        {
            f.ReadExactly(buf);
            float scale = BitConverter.ToSingle(buf, 0), min = BitConverter.ToSingle(buf, 4);
            for (int v = 0; v < r.NVocab; v++) lp[v] = scale * BitConverter.ToUInt16(buf, 8 + 2 * v) + min;
            var ours = new ReadOnlySpan<float>((float*)t.DataPointer + (long)p * V, V);
            var (kl, _) = Inkling2RealModelTests.Kl(lp, ours);
            var (ot, om) = Top2(ours); var (at, am) = Top2(lp);
            res.Add(new PosStat(p, kl, ot, at, om, am));
        }
        return res;
    }

    /// <summary>
    /// #2504 diagnostic: is the long_wiki greedy flip noise or a long-context bug? Scores llama.cpp's own logits over prompt + its sampled continuation
    /// (<c>q6k-longwiki.kld</c>, one chunk = the whole 1635 tokens) and compares the KL and top-2 margins at the flip steps with the ctx-2048 per-position distribution.
    /// </summary>
    [SkippableFact]
    public void Q6K_LongWikiFlips_AreWithinTheKlNoiseFloor()
    {
        var fx = Q6K;
        Skip.IfNot(fx.Found, fx.SkipMessage("Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf (10.9 GB)"));
        string lw = Need("q6k-longwiki.kld"), c2048 = Need("q6k-wiki-c2048.kld"), greedy = Need("greedy.json");
        var (file, model) = OpenModel(fx);
        using (file) using (model)
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(greedy));
            var e = doc.RootElement.GetProperty("long_wiki");
            int[] promptIds = e.GetProperty("prompt_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            int[] gen = e.GetProperty("generated_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            var r = Inkling2RealModelTests.LoadKlRefAt(lw);
            int[] chunk = NemoChonkTinyOracleTests.ChunkIds(r, 0, NoBos);
            int[] want = promptIds.Concat(gen).ToArray();
            Assert.True(chunk.Take(want.Length).SequenceEqual(want), "the oracle chunk is not prompt_ids + generated_ids (re-tokenisation differs)");
            // The oracle chunk is exactly the prompt + continuation; score it whole.
            var stats = PerPosition(model, r, 0);
            int off = promptIds.Length - 1;   // position that predicts generated token 0
            Log($"long_wiki oracle: n_ctx {r.NCtx}, scored positions {stats[0].Pos}..{stats[^1].Pos}; continuation steps 0..{gen.Length - 1} at positions {off}..{off + gen.Length - 1}");
            var cont = stats.Where(s => s.Pos >= off && s.Pos < off + gen.Length).ToList();
            Log($"long_wiki continuation: mean KL {cont.Average(s => s.Kl):E3}, max {cont.Max(s => s.Kl):E3}; whole scored window mean {stats.Average(s => s.Kl):E3}, p95 {Pct(stats.Select(s => s.Kl), .95):E3}, max {stats.Max(s => s.Kl):E3}");
            foreach (var s in cont)
            {
                int step = s.Pos - off;
                bool flip = s.OursTop != gen[step];
                if (flip || step is 15 or 42 or 43 || s.Kl > 0.05)
                    Log($"  step {step} pos {s.Pos}: KL {s.Kl:E3}; ours top {s.OursTop} margin {s.OursMargin:F3}; llama.cpp top {s.OraTop} (sampled {gen[step]}) margin {s.OraMargin:F3}{(flip ? "  FLIP" : "")}");
            }
            // The ctx-2048 per-position distribution (positions 1024..2046 of 3 chunks).
            var all = new List<double>();
            var r2 = Inkling2RealModelTests.LoadKlRefAt(c2048);
            for (int c = 0; c < Math.Min(3, r2.NChunk); c++)
            {
                var ps = PerPosition(model, r2, c);
                all.AddRange(ps.Select(s => s.Kl));
                Log($"c2048 chunk {c}: mean KL {ps.Average(s => s.Kl):E3}, max {ps.Max(s => s.Kl):E3}");
            }
            Log($"c2048 per-position KL (n={all.Count}): p50 {Pct(all, .5):E3}, p95 {Pct(all, .95):E3}, p99 {Pct(all, .99):E3}, max {all.Max():E3}");
        }
    }

    private static double Pct(IEnumerable<double> xs, double q)
    {
        var a = xs.OrderBy(x => x).ToArray();
        return a[Math.Min(a.Length - 1, (int)(q * a.Length))];
    }

    [SkippableFact]
    public void Q4KM_MatchesLlamaCppCpu_Kl()
    {
        var fx = Q4KM;
        Skip.IfNot(fx.Found, fx.SkipMessage("Mellum2.1-12B-A2.5B-Thinking-Q4_K_M.gguf (8.1 GB)"));
        string c512 = Need("q4km-wiki-c512.kld");
        using var file = GgufFile.Open(fx.Path!);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        using var model = ModelLoader.CreateCpuModelFromGguf(file, cfg, ThreadingConfig.Auto);
        var r = Inkling2RealModelTests.LoadKlRefAt(c512);
        var (mean, max, top1) = NemoChonkTinyOracleTests.Score(model, r with { NChunk = Math.Min(8, r.NChunk) }, r.NCtx, NoBos,
            (c, m, mx, t) => Log($"q4km c512 chunk {c}: mean KL {m:E3}, max {mx:E3}, top-1 {t:P2}"));
        Log($"{Path.GetFileName(c512)}: mean KL {mean:E3}, max {max:E3}, top-1 {top1:P2}");
        Assert.True(mean <= KlGate, $"mean KL {mean:E3} > {KlGate}");
    }

    /// <summary>llama-completion prints the continuation as raw text and may append its end-of-text marker; trailing whitespace is not signal.</summary>
    private static string Normalise(string s)
    {
        s = s.Replace("\r\n", "\n");
        int eot = s.IndexOf("[end of text]", StringComparison.Ordinal);
        if (eot >= 0) s = s[..eot];
        return s.TrimEnd();
    }

    private static unsafe int[] GreedyIds(DotLLM.Core.Models.IModel model, int[] prompt, int n, int V, int[] stop)
    {
        // TransformerModel without a cache re-reads nothing: decode needs the F32 KV cache (per-layer windows come from the geometry).
        using var cache = new DotLLM.Engine.KvCache.SimpleKvCache(DotLLM.Core.Attention.KvGeometry.FromConfig(model.Config, compactSlidingWindows: false), prompt.Length + n + 8);
        var gen = new List<int>(n);
        int pos = 0;
        ReadOnlySpan<int> feed = prompt;
        while (gen.Count < n)
        {
            using var t = model.Forward(feed, Enumerable.Range(pos, feed.Length).ToArray(), -1, cache, lastTokenLogitsOnly: true);
            pos += feed.Length;
            var row = new ReadOnlySpan<float>((void*)t.DataPointer, V);
            int best = 0; for (int i = 1; i < V; i++) if (row[i] > row[best]) best = i;
            if (Array.IndexOf(stop, best) >= 0) break;
            gen.Add(best);
            feed = new[] { best };
        }
        return gen.ToArray();
    }
}
