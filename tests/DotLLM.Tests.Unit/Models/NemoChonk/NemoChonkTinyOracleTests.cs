using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.NemoChonk;

/// <summary>
/// Op-level oracle for the nemochonk CPU host (#2466): a tiny random-weight nemochonk GGUF (<c>generate_nemochonk_tiny.py</c>) scored against llama.cpp
/// master's CPU <c>llama-perplexity --kl-divergence-base</c> on the same file. The tiny model makes every op observable where the real file cannot:
/// non-diagonal hyper-connection mixes, an indexer top_k of 8 (fires inside a 64-token chunk), FFN pre-activations large enough for the relu^2 clamp to bind,
/// all-F32 matrices with F16 embedding/output (llama.cpp's CPU Q8_0/MXFP4 matmuls round activations to Q8_0, which would swamp the op-level
/// comparison; the quantized path is covered by the real model). Every mutant (<see cref="NemoChonkKernelMutant"/>, <see cref="NemoChonkModelMutant"/>) must push KL well past the clean figure.
/// Skipped unless <c>~/.dotllm/test-cache/nemochonk-tiny/</c> holds the GGUF and <c>tiny-c64.kld</c> (or <c>DOTLLM_NEMOCHONK_TINY_DIR</c>).
/// <para>Regenerate (llama.cpp bbc3aab CPU build; leave NEMOCHONK_TINY_TOPK / NEMOCHONK_TINY_EXPERTS unset):
/// <c>python -I generate_nemochonk_tiny.py &lt;llama.cpp&gt; &lt;nemochonk-vocab-only.gguf&gt; nemochonk-tiny.gguf</c>;
/// corpus = the first 6000 bytes of <c>wiki.test.lf.raw</c> as <c>tiny-corpus.txt</c>;
/// <c>llama-perplexity -m nemochonk-tiny.gguf -f tiny-corpus.txt -c 64 --chunks 6 -b 64 -fa off -t 4 --kl-divergence-base tiny-c64.kld</c>;
/// <c>python -I generate_nemochonk_greedy.py llama-completion.exe nemochonk-tiny.gguf greedy.json 24 4</c>.</para>
/// </summary>
public sealed class NemoChonkTinyOracleTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkTinyOracleTests(ITestOutputHelper output) => _output = output;

    /// <summary>
    /// Clean KL gate. Measured 5.0e-4 mean (max 0.083 at one sparse-attention position, top-1 99.5%); the same model with the indexer off
    /// (top_k 4096) measures 0 (|KL| &lt; 1e-8, max 3.4e-5), so all of the remainder is indexer selection at near-tied scores (F16 indexer keys).
    /// </summary>
    private const double CleanGate = 0.005;

    /// <summary>A mutant must at least quadruple the clean gate.</summary>
    private const double MutantFloor = 4 * CleanGate;

    private static string Dir => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_DIR")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny");

    private static (GgufFile File, NemoChonkTransformerModel Model, Inkling2RealModelTests.KlRef Ref) Open()
    {
        string gguf = Path.Combine(Dir, "nemochonk-tiny.gguf"), kld = Path.Combine(Dir, "tiny-c64.kld");
        Skip.IfNot(File.Exists(gguf) && File.Exists(kld), $"tiny nemochonk oracle not generated ({Dir}); see generate_nemochonk_tiny.py");
        var file = GgufFile.Open(gguf);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var model = NemoChonkTransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.Auto);
        return (file, model, Inkling2RealModelTests.LoadKlRefAt(kld));
    }

    internal static unsafe float[] Logits(DotLLM.Core.Models.IModel model, int[] ids, int sub)
    {
        int V = model.Config.VocabSize;
        var got = new float[ids.Length * V];
        model.ResetSequenceState();
        for (int at = 0; at < ids.Length; at += sub)
        {
            int len = Math.Min(sub, ids.Length - at);
            using var part = model.Forward(ids.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1);
            new ReadOnlySpan<float>((void*)part.DataPointer, len * V).CopyTo(got.AsSpan(at * V));
        }
        return got;
    }

    /// <summary>
    /// The ids llama.cpp actually evaluated: the .kld file stores the ORIGINAL tokens, but llama-perplexity overwrites each chunk's first token with BOS
    /// before the eval and restores it after (add_bos vocab). Feeding the stored ids instead cost KL 0.04 here (measured) - the BOS trap of docs/PERPLEXITY.md.
    /// </summary>
    internal static int[] ChunkIds(Inkling2RealModelTests.KlRef r, int chunk, int bos = 1)
    {
        var ids = r.Tokens.AsSpan(chunk * r.NCtx, r.NCtx).ToArray();
        if (bos >= 0) ids[0] = bos;   // bos < 0: the vocab has add_bos_token = false (Mellum), llama-perplexity leaves the chunk untouched
        return ids;
    }

    /// <summary>
    /// Streams the KL score: each sub-chunk's logits are scored as they are produced and the oracle rows are read one at a time, so a 4096-token chunk
    /// over a 262,144-token vocabulary never materialises 4 GiB of logits or log-probs. Sub-chunks wholly before the scored half skip the LM head.
    /// </summary>
    internal static unsafe (double Mean, double Max, double Top1) Score(DotLLM.Core.Models.IModel model, Inkling2RealModelTests.KlRef r, int sub, int bos = 1, Action<int, double, double, double>? perChunk = null)
    {
        int first = r.NCtx / 2, nScored = r.NCtx - 1 - first, V = model.Config.VocabSize;
        Assert.Equal(r.NVocab, V);
        int nv = 2 * ((r.NVocab + 1) / 2) + 4;                 // uint16 slots per row (llama.cpp layout)
        long rowBytes = (long)nv * 2;
        var buf = new byte[rowBytes];
        var lp = new float[r.NVocab];
        using var f = File.OpenRead(r.Path);
        double sum = 0, max = 0; int top = 0, n = 0;
        for (int chunk = 0; chunk < r.NChunk; chunk++)
        {
            double cSum = 0, cMax = 0; int cTop = 0, cN = 0;
            int[] ids = ChunkIds(r, chunk, bos);
            model.ResetSequenceState();
            f.Seek(r.RowsOffset + (long)chunk * nScored * rowBytes, SeekOrigin.Begin);
            for (int at = 0; at < ids.Length; at += sub)
            {
                int len = Math.Min(sub, ids.Length - at);
                bool scored = at + len > first;
                using var part = model.Forward(ids.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1, null, lastTokenLogitsOnly: !scored);
                if (!scored) continue;
                for (int i = 0; i < len; i++)
                {
                    int p = at + i;
                    if (p < first || p >= first + nScored) continue;
                    f.ReadExactly(buf);
                    float scale = BitConverter.ToSingle(buf, 0), min = BitConverter.ToSingle(buf, 4);
                    for (int v = 0; v < r.NVocab; v++) lp[v] = scale * BitConverter.ToUInt16(buf, 8 + 2 * v) + min;
                    var (kl, same) = Inkling2RealModelTests.Kl(lp, new ReadOnlySpan<float>((float*)part.DataPointer + (long)i * V, V));
                    sum += kl; max = Math.Max(max, kl); if (same) top++; n++;
                    cSum += kl; cMax = Math.Max(cMax, kl); if (same) cTop++; cN++;
                }
            }
            perChunk?.Invoke(chunk, cSum / cN, cMax, (double)cTop / cN);
        }
        return (sum / n, max, (double)top / n);
    }

    [SkippableFact]
    public void Tiny_MatchesLlamaCppCpu_Kl()
    {
        var (file, model, r) = Open();
        using (file) using (model)
        {
            Assert.Equal(64, r.NCtx);
            foreach (int sub in new[] { 64, 20, 1 })
            {
                var (mean, max, top1) = Score(model, r, sub);
                _output.WriteLine($"sub-chunk {sub}: mean KL {mean:E3}, max {max:E3}, top-1 {top1:P1}");
                Assert.True(mean <= CleanGate, $"sub-chunk {sub}: mean KL {mean:E3} > {CleanGate}");
            }
        }
    }

    /// <summary>llama.cpp's own token ids for one greedy.json entry: the prompt (BOS included) and the generated continuation.</summary>
    internal static (int[] Prompt, int[] Ids) OracleIds(System.Text.Json.JsonElement c)
    {
        if (!c.TryGetProperty("ids", out var ids) || !c.TryGetProperty("prompt_ids", out var pids))
            throw new Xunit.Sdk.XunitException("greedy.json predates stored oracle ids; regenerate it with generate_nemochonk_greedy.py");
        return (pids.EnumerateArray().Select(e => e.GetInt32()).ToArray(), ids.EnumerateArray().Select(e => e.GetInt32()).ToArray());
    }

    /// <summary>
    /// Free-running greedy continuation from the oracle's prompt ids, compared id-for-id with llama.cpp's generated ids. Returns the oracle ids,
    /// ours, and the index of the first differing id (= length when identical).
    /// </summary>
    internal static unsafe (int[] Want, int[] Got, int Common) Greedy(DotLLM.Core.Models.IModel model, System.Text.Json.JsonElement c)
    {
        var (prompt, want) = OracleIds(c);
        int V = model.Config.VocabSize;
        var gen = new List<int>(want.Length);
        model.ResetSequenceState();
        int pos = 0;
        ReadOnlySpan<int> feed = prompt;
        while (gen.Count < want.Length)
        {
            using var t = model.Forward(feed, Enumerable.Range(pos, feed.Length).ToArray(), -1, null, lastTokenLogitsOnly: true);
            pos += feed.Length;
            var row = new ReadOnlySpan<float>((void*)t.DataPointer, V);
            int best = 0; for (int i = 1; i < V; i++) if (row[i] > row[best]) best = i;
            gen.Add(best);
            feed = new[] { best };
        }
        int common = 0; while (common < want.Length && want[common] == gen[common]) common++;
        return (want, gen.ToArray(), common);
    }

    /// <summary>
    /// Teacher-forced comparison: feeds llama.cpp's own ids (prompt + generated; never re-encoded text) and returns every step where our argmax is
    /// not the oracle's token, with <c>gap = logit(our argmax) - logit(oracle token)</c> in nats. A near-tie flip has a small gap; a broken op
    /// disagrees by whole nats or at many steps.
    /// </summary>
    internal static unsafe List<(int Step, int Ours, int Oracle, float Gap)> TeacherForced(DotLLM.Core.Models.IModel model, System.Text.Json.JsonElement c)
    {
        var (p, gen) = OracleIds(c);
        int[] all = [.. p, .. gen];
        int V = model.Config.VocabSize;
        var res = new List<(int, int, int, float)>();
        model.ResetSequenceState();
        using var t = model.Forward(all.AsSpan(0, all.Length - 1), Enumerable.Range(0, all.Length - 1).ToArray(), -1);
        for (int j = 0; j < gen.Length; j++)
        {
            var row = new ReadOnlySpan<float>((float*)t.DataPointer + (long)(p.Length - 1 + j) * V, V);
            int best = 0; for (int i = 1; i < V; i++) if (row[i] > row[best]) best = i;
            if (best != gen[j]) res.Add((j, best, gen[j], row[best] - row[gen[j]]));
        }
        return res;
    }

    /// <summary>
    /// Near-tie acceptance for a free-running greedy divergence (the real model's rule, #2470 review): teacher-forced on llama.cpp's ids, at most
    /// <see cref="NearTieMaxMismatches"/> step may disagree, and only within <see cref="NearTieNats"/> nats. Returns null when accepted, else the reason.
    /// </summary>
    internal static string? NearTieViolation(List<(int Step, int Ours, int Oracle, float Gap)> tf)
    {
        if (tf.Count > NearTieMaxMismatches) return $"{tf.Count} teacher-forced mismatches (> {NearTieMaxMismatches})";
        var wide = tf.Where(m => m.Gap >= NearTieNats).ToList();
        return wide.Count > 0 ? $"teacher-forced gap {wide.Max(m => m.Gap):F3} nats at step {wide[0].Step} (>= {NearTieNats})" : null;
    }

    /// <summary>
    /// Bound on the teacher-forced logit gap of an accepted near-tie flip. Set by the #2470 review; the one observed real-model flip
    /// ("story", step 17) measures 0.014 nats. <see cref="NearTieRule_RejectsWeakestMutants"/> proves the rule can fail.
    /// </summary>
    internal const float NearTieNats = 0.05f;

    /// <summary>At most this many teacher-forced mismatches per prompt.</summary>
    internal const int NearTieMaxMismatches = 1;

    private static string GreedyPath => Path.Combine(Dir, "greedy.json");

    [SkippableFact]
    public void Tiny_GreedyIds_MatchLlamaCompletion()
    {
        Skip.IfNot(File.Exists(GreedyPath), "greedy.json not generated (generate_nemochonk_greedy.py)");
        var (file, model, _) = Open();
        using (file) using (model)
        {
            var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(GreedyPath));
            var bad = new List<string>();
            foreach (var p in doc.RootElement.EnumerateObject())
            {
                // Our tokenizer must produce llama.cpp's prompt ids (BOS included) from the prompt text.
                Assert.Equal(OracleIds(p.Value).Prompt, tok.Encode(p.Value.GetProperty("prompt").GetString()!));
                var (want, got, common) = Greedy(model, p.Value);
                _output.WriteLine($"{p.Name}: {common}/{want.Length} ids identical");
                if (common != want.Length) bad.Add($"{p.Name}: diverges at id {common} (ours {got[common]}, oracle {want[common]})");
            }
            Assert.True(bad.Count == 0, string.Join("; ", bad));
        }
    }

    /// <summary>
    /// CLAUDE.md, Prove the Test Can Fail, for the real model's greedy near-tie rule: under each of the two weakest mutants (smallest tiny-model KL),
    /// teacher-forcing llama.cpp's tiny greedy ids must break <see cref="NearTieViolation"/> on at least one prompt.
    /// </summary>
    [SkippableTheory]
    [InlineData("m:MoeReadAfterMixer")]
    [InlineData("k:GdpScaleByValueDim")]
    public void NearTieRule_RejectsWeakestMutants(string mutant)
    {
        Skip.IfNot(File.Exists(GreedyPath), "greedy.json not generated (generate_nemochonk_greedy.py)");
        var (file, model, _) = Open();
        using (file) using (model)
        {
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(GreedyPath));
            foreach (var p in doc.RootElement.EnumerateObject())
                Assert.Null(NearTieViolation(TeacherForced(model, p.Value)));   // clean: no violation (control arm)
            try
            {
                if (mutant.StartsWith("k:")) NemoChonkOps.Mutant = Enum.Parse<NemoChonkKernelMutant>(mutant[2..]);
                else model.Mutant = Enum.Parse<NemoChonkModelMutant>(mutant[2..]);
                int violated = 0;
                foreach (var p in doc.RootElement.EnumerateObject())
                {
                    var tf = TeacherForced(model, p.Value);
                    string? why = NearTieViolation(tf);
                    _output.WriteLine($"{mutant} {p.Name}: {tf.Count} mismatches, max gap {(tf.Count > 0 ? tf.Max(m => m.Gap) : 0):F3} nats -> {why ?? "accepted"}");
                    if (why is not null) violated++;
                }
                Assert.True(violated > 0, $"{mutant} passes the near-tie rule on every prompt");
            }
            finally
            {
                NemoChonkOps.Mutant = NemoChonkKernelMutant.None;
                model.Mutant = NemoChonkModelMutant.None;
            }
        }
    }

    /// <summary>Chunked prefill must reproduce single-shot prefill: the conv/SSM state and the KV / indexer-K caches carry across calls.</summary>
    [SkippableFact]
    public void ChunkedPrefill_EqualsSingleShot()
    {
        var (file, model, r) = Open();
        using (file) using (model)
        {
            int[] ids = ChunkIds(r, 0);
            var a = Logits(model, ids, ids.Length);
            var b = Logits(model, ids, 7);
            double maxAbs = 0;
            for (int i = 0; i < a.Length; i++) maxAbs = Math.Max(maxAbs, Math.Abs(a[i] - b[i]));
            _output.WriteLine($"single-shot vs 7-token chunks: max |dlogit| {maxAbs:E3}");
            Assert.True(maxAbs < 1e-2, $"chunked prefill diverges from single-shot: {maxAbs:E3}");
        }
    }

    /// <summary>
    /// ForwardCore slices long prompts into <see cref="NemoChonkTransformerModel.PrefillSliceTokens"/> pieces; shrunk to 5 here so a 64-token
    /// forward crosses 13 slice boundaries, for both full-logits and last-row-only calls.
    /// </summary>
    [SkippableFact]
    public unsafe void InternalSlicing_EqualsSingleShot()
    {
        var (file, model, r) = Open();
        using (file) using (model)
        {
            int[] ids = ChunkIds(r, 0);
            int V = model.Config.VocabSize;
            var a = Logits(model, ids, ids.Length);
            float[] lastA = a.AsSpan((ids.Length - 1) * V, V).ToArray();
            model.PrefillSliceTokens = 5;
            try
            {
                var b = Logits(model, ids, ids.Length);
                model.ResetSequenceState();
                using var last = model.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, null, lastTokenLogitsOnly: true);
                Assert.Equal(1, last.Shape[0]);
                var lastB = new ReadOnlySpan<float>((void*)last.DataPointer, V);
                double maxAbs = 0, maxLast = 0;
                for (int i = 0; i < a.Length; i++) maxAbs = Math.Max(maxAbs, Math.Abs(a[i] - b[i]));
                for (int i = 0; i < V; i++) maxLast = Math.Max(maxLast, Math.Abs(lastA[i] - lastB[i]));
                _output.WriteLine($"single-shot vs 5-token internal slices: max |dlogit| {maxAbs:E3} (all rows), {maxLast:E3} (last-row-only call)");
                Assert.True(maxAbs < 1e-2 && maxLast < 1e-2, $"internal slicing diverges: {maxAbs:E3} / {maxLast:E3}");
            }
            finally
            {
                model.PrefillSliceTokens = 512;
            }
        }
    }

    public static TheoryData<string> Mutants()
    {
        var d = new TheoryData<string>();
        // IndexerTieDescending is not listed: random weights never score two keys bit-identically, so this oracle cannot see the tie order (measured: the
        // mutant's KL equals the clean figure here). Its guard is NemoChonkIndexerTieOrderTests, on inputs built to tie.
        foreach (var m in Enum.GetValues<NemoChonkKernelMutant>())
            if (m is not (NemoChonkKernelMutant.None or NemoChonkKernelMutant.IndexerTieDescending)) d.Add("k:" + m);
        foreach (var m in Enum.GetValues<NemoChonkModelMutant>()) if (m != NemoChonkModelMutant.None) d.Add("m:" + m);
        return d;
    }

    /// <summary>CLAUDE.md, Prove the Test Can Fail: each deliberately wrong implementation must fail the clean gate by a wide margin.</summary>
    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_IsDetected(string mutant)
    {
        var (file, model, r) = Open();
        using (file) using (model)
        {
            try
            {
                if (mutant.StartsWith("k:")) NemoChonkOps.Mutant = Enum.Parse<NemoChonkKernelMutant>(mutant[2..]);
                else model.Mutant = Enum.Parse<NemoChonkModelMutant>(mutant[2..]);
                var (mean, max, top1) = Score(model, r, 20);
                _output.WriteLine($"{mutant}: mean KL {mean:E3}, max {max:E3}, top-1 {top1:P1}");
                Assert.True(mean > MutantFloor, $"{mutant} survived: mean KL {mean:E3} <= {MutantFloor}");
            }
            finally
            {
                NemoChonkOps.Mutant = NemoChonkKernelMutant.None;
            }
        }
    }
}
