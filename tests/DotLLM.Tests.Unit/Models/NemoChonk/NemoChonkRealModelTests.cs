using System.Diagnostics;
using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.NemoChonk;

/// <summary>
/// Mistral 5 Nano 95B-A7B (<c>nemochonk</c>, MXFP4 experts + Q8_0 projections, 55 GB) on the CPU host vs llama.cpp master's CPU (#2466):
/// KL on the standard wikitext slice at a 512-token context (indexer dense: top_k 2048 is never exceeded) and at 4096 (indexer sparse from
/// token 2049), plus greedy-text identity, plus a no-expansion check (weights stay in the mmap, process private bytes stay small).
/// Oracle files: <c>~/.dotllm/test-cache/token-oracles/mistral5-nano/</c> (<c>wiki-c512.kld</c>, <c>wiki-c4096.kld</c>, <c>greedy.json</c>; see the
/// PR for the exact llama.cpp commands). The model resolves through <see cref="TestFixtureResolver"/> (<c>DOTLLM_NEMOCHONK_GGUF</c> overrides).
/// HEAVY: loads 55 GB and prefills ~8k tokens - run alone, under the cpu-bench lock, with an exact class filter.
/// </summary>
public sealed class NemoChonkRealModelTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkRealModelTests(ITestOutputHelper output) => _output = output;

    /// <summary>The KL gate for this model (James's, #2464): do not change it.</summary>
    private const double KlGate = 0.0389;

    // Greedy near-tie acceptance: NemoChonkTinyOracleTests.NearTieViolation (<= 1 teacher-forced mismatch per prompt, gap < 0.05 nats; the
    // observed "story" flip at step 17 measures 0.014 nats). The suspected cause - untested - is that dotLLM reads the MXFP4 experts'
    // activations in F32 where llama.cpp's CPU rounds them to Q8_0. NearTieRule_RejectsWeakestMutants proves the rule can fail.

    private static string OracleDir => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_ORACLE_DIR")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "token-oracles", "mistral5-nano");

    private static FixtureLocation Model => TestFixtureResolver.ResolveFile(
        "DOTLLM_NEMOCHONK_GGUF", "grokked-it", "Mistral-5-Nano-95B-A7B-Preview-GGUF", "Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf");

    [SkippableFact]
    public void Mxfp4Q8_MatchesLlamaCppCpu_KlAndGreedy_NoExpansion()
    {
        var fx = Model;
        Skip.IfNot(fx.Found, fx.SkipMessage("Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf (55 GB)"));
        string c512 = Path.Combine(OracleDir, "wiki-c512.kld"), c4096 = Path.Combine(OracleDir, "wiki-c4096.kld"), greedy = Path.Combine(OracleDir, "greedy.json");
        // A missing oracle fails rather than silently passing a reduced test (only the model itself is optional).
        foreach (var need in new[] { c512, c4096, greedy })
            Assert.True(File.Exists(need), $"oracle {need} missing (see the PR / generate_nemochonk_greedy.py; DOTLLM_NEMOCHONK_ORACLE_DIR overrides)");

        var proc = Process.GetCurrentProcess();
        proc.Refresh();
        long privBefore = proc.PrivateMemorySize64;
        var sw = Stopwatch.StartNew();
        using var file = GgufFile.Open(fx.Path!);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        using var model = NemoChonkTransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.Auto);
        proc.Refresh();
        long loadPriv = proc.PrivateMemorySize64 - privBefore;
        long fileBytes; using (var fs = File.OpenRead(fx.Path!)) fileBytes = fs.Length;   // FileInfo.Length is the link's, not the target's
        _output.WriteLine($"load {sw.Elapsed.TotalSeconds:F1} s; private bytes +{loadPriv / (1 << 20)} MiB (file {fileBytes / (1L << 30)} GiB)");

        var failures = new List<string>();
        foreach (var (path, sub) in new[] { (c512, 128), (c4096, 512) })
        {
            var r = Inkling2RealModelTests.LoadKlRefAt(path);
            sw.Restart();
            var (mean, max, top1) = NemoChonkTinyOracleTests.Score(model, r, sub);
            _output.WriteLine($"{Path.GetFileName(path)}: n_ctx {r.NCtx} x {r.NChunk} chunks, sub-chunk {sub}: mean KL {mean:E3}, max {max:E3}, top-1 {top1:P2} ({sw.Elapsed.TotalSeconds:F0} s)");
            if (!(mean <= KlGate)) failures.Add($"{Path.GetFileName(path)} mean KL {mean:E3} > {KlGate}");
        }

        proc.Refresh();
        long runPriv = proc.PrivateMemorySize64 - privBefore;
        _output.WriteLine($"after forward: private bytes +{runPriv / (1 << 20)} MiB, sequence state {model.ComputeMemoryBytes / (1 << 20)} MiB");
        // No expansion: weights are read in place from the mmap (file-backed, not private). A dequantized copy of even the Q8_0 projections
        // would add tens of GiB; 8 GiB covers the managed heap, scratch, and the 4096-token sequence state.
        if (runPriv > 8L << 30) failures.Add($"private bytes grew {runPriv / (1 << 20)} MiB: weights expanded?");

        {
            var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
            using var doc = JsonDocument.Parse(File.ReadAllText(greedy));
            foreach (var p in doc.RootElement.EnumerateObject())
            {
                var oracle = NemoChonkTinyOracleTests.OracleIds(p.Value);
                if (!tok.Encode(p.Value.GetProperty("prompt").GetString()!).AsSpan().SequenceEqual(oracle.Prompt))
                    failures.Add($"greedy/{p.Name}: our prompt ids differ from llama.cpp's");
                var (want, got, common) = NemoChonkTinyOracleTests.Greedy(model, p.Value);
                _output.WriteLine($"greedy/{p.Name}: {common}/{want.Length} ids identical");
                if (common == want.Length) continue;
                _output.WriteLine($"  want: {JsonSerializer.Serialize(tok.Decode(want))}\n  got:  {JsonSerializer.Serialize(tok.Decode(got))}");
                var tf = NemoChonkTinyOracleTests.TeacherForced(model, p.Value);
                foreach (var m in tf)
                    _output.WriteLine($"  teacher-forced step {m.Step}: ours {m.Ours} {JsonSerializer.Serialize(tok.Decode([m.Ours]))} vs oracle {m.Oracle} {JsonSerializer.Serialize(tok.Decode([m.Oracle]))}, gap {m.Gap:F3} nats");
                // A free-running flip must show up teacher-forced (else the divergence is not a logit near-tie at all).
                string? why = tf.Count == 0 ? "no teacher-forced mismatch explains it" : NemoChonkTinyOracleTests.NearTieViolation(tf);
                if (why is not null) failures.Add($"greedy/{p.Name} diverges at id {common}, not a near-tie: {why}");
            }
        }

        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }
}
