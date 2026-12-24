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
/// MXFP4 experts. Every mutant (<see cref="NemoChonkKernelMutant"/>, <see cref="NemoChonkModelMutant"/>) must push KL well past the clean figure.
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

    internal static unsafe float[] Logits(NemoChonkTransformerModel model, int[] ids, int sub)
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
        ids[0] = bos;
        return ids;
    }

    /// <summary>
    /// Streams the KL score: each sub-chunk's logits are scored as they are produced and the oracle rows are read one at a time, so a 4096-token chunk
    /// over a 262,144-token vocabulary never materialises 4 GiB of logits or log-probs. Sub-chunks wholly before the scored half skip the LM head.
    /// </summary>
    internal static unsafe (double Mean, double Max, double Top1) Score(NemoChonkTransformerModel model, Inkling2RealModelTests.KlRef r, int sub)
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
            int[] ids = ChunkIds(r, chunk);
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
                }
            }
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

    /// <summary>
    /// Free-running greedy continuation of <paramref name="prompt"/> (encoded WITH BOS, as llama-completion does), decoded to text, compared with the
    /// oracle's text. Returns the oracle text, ours, and the length of their common prefix in chars.
    /// </summary>
    internal static unsafe (string Want, string Got, int Common) Greedy(NemoChonkTransformerModel model, DotLLM.Tokenizers.ITokenizer tok, System.Text.Json.JsonElement c)
    {
        string prompt = c.GetProperty("prompt").GetString()!, want = c.GetProperty("text").GetString()!;
        int n = c.GetProperty("n_predict").GetInt32(), V = model.Config.VocabSize;
        int[] ids = tok.Encode(prompt);
        var gen = new List<int>(n);
        model.ResetSequenceState();
        int pos = 0;
        ReadOnlySpan<int> feed = ids;
        while (gen.Count < n)
        {
            using var t = model.Forward(feed, Enumerable.Range(pos, feed.Length).ToArray(), -1, null, lastTokenLogitsOnly: true);
            pos += feed.Length;
            var row = new ReadOnlySpan<float>((void*)t.DataPointer, V);
            int best = 0; for (int i = 1; i < V; i++) if (row[i] > row[best]) best = i;
            gen.Add(best);
            feed = new[] { best };
        }
        string got = tok.Decode(gen.ToArray());
        int common = 0; while (common < Math.Min(want.Length, got.Length) && want[common] == got[common]) common++;
        return (want, got, common);
    }

    /// <summary>
    /// Teacher-forced comparison against the oracle continuation: feeds the oracle's tokens (prompt + text re-encoded; null when that does not
    /// reproduce the prompt's ids as a prefix) and returns every step where our argmax is not the oracle's token, with
    /// <c>gap = logit(our argmax) - logit(oracle token)</c> in nats. A near-tie flip has a small gap; a broken op disagrees by whole nats.
    /// </summary>
    internal static unsafe List<(int Step, int Ours, int Oracle, float Gap)>? TeacherForced(NemoChonkTransformerModel model, DotLLM.Tokenizers.ITokenizer tok, System.Text.Json.JsonElement c)
    {
        string prompt = c.GetProperty("prompt").GetString()!, want = c.GetProperty("text").GetString()!;
        int[] p = tok.Encode(prompt), all = tok.Encode(prompt + want);
        if (all.Length <= p.Length || !all.AsSpan(0, p.Length).SequenceEqual(p)) return null;
        int V = model.Config.VocabSize, n = all.Length - p.Length;
        var res = new List<(int, int, int, float)>();
        model.ResetSequenceState();
        using var t = model.Forward(all.AsSpan(0, all.Length - 1), Enumerable.Range(0, all.Length - 1).ToArray(), -1);
        for (int j = 0; j < n; j++)
        {
            var row = new ReadOnlySpan<float>((float*)t.DataPointer + (long)(p.Length - 1 + j) * V, V);
            int best = 0; for (int i = 1; i < V; i++) if (row[i] > row[best]) best = i;
            int o = all[p.Length + j];
            if (best != o) res.Add((j, best, o, row[best] - row[o]));
        }
        return res;
    }

    [SkippableFact]
    public void Tiny_GreedyText_MatchesLlamaCompletion()
    {
        string greedy = Path.Combine(Dir, "greedy.json");
        Skip.IfNot(File.Exists(greedy), "greedy.json not generated (generate_nemochonk_greedy.py)");
        var (file, model, _) = Open();
        using (file) using (model)
        {
            var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(greedy));
            var bad = new List<string>();
            foreach (var p in doc.RootElement.EnumerateObject())
            {
                var (want, got, common) = Greedy(model, tok, p.Value);
                _output.WriteLine($"{p.Name}: {common}/{want.Length} chars identical");
                if (got != want) _output.WriteLine($"  want: {System.Text.Json.JsonSerializer.Serialize(want)}\n  got:  {System.Text.Json.JsonSerializer.Serialize(got)}");
                if (got != want) bad.Add($"{p.Name}: diverges at char {common}");
            }
            Assert.True(bad.Count == 0, string.Join("; ", bad));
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

    public static TheoryData<string> Mutants()
    {
        var d = new TheoryData<string>();
        foreach (var m in Enum.GetValues<NemoChonkKernelMutant>()) if (m != NemoChonkKernelMutant.None) d.Add("k:" + m);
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
