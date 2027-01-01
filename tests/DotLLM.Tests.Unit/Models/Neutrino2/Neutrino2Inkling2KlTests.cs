using System.Diagnostics;
using DotLLM.Core.Configuration;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Models.Neutrino2;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Neutrino2;

/// <summary>Shared model loading and scoring for the Neutrino-2 runtime-oracle tests (#2498).</summary>
internal static class Neutrino2Oracle
{
    /// <summary>Fermion-runtime oracle files: <c>$DOTLLM_N2_ORACLE_DIR</c>, else <c>~/.dotllm/test-cache/token-oracles/neutrino2/</c>.</summary>
    internal static string Dir => Environment.GetEnvironmentVariable("DOTLLM_N2_ORACLE_DIR")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "token-oracles", "neutrino2");

    internal readonly record struct KlStats(int N, double Mean, double Max, double Top1, double PplOurs, double PplRef, double Seconds);
    internal readonly record struct GreedyStats(int Agree, int N, int AgreeConf, int NConf, List<string> Lines);

    /// <summary>The Inkling 2 host with <paramref name="groups"/> swapped to Neutrino-2; skips when any input file is missing.</summary>
    internal sealed class Loaded : IDisposable
    {
        public required GgufFile File; public required Neutrino2Weights Mac, Srv; public required Inkling2TransformerModel Model; public required int Vocab;
        public void Dispose() { Model.Dispose(); Srv.Dispose(); Mac.Dispose(); File.Dispose(); }
    }

    /// <summary>
    /// <c>DOTLLM_N2_*</c> diagnostic switches that change the decode (every one except the oracle location). The gate tests skip
    /// when any is set, so a gate result always describes the shipped decode.
    /// </summary>
    internal static string[] DiagnosticSwitchesSet() =>
        Environment.GetEnvironmentVariables().Keys.Cast<string>()
            .Where(k => k.StartsWith("DOTLLM_N2_", StringComparison.OrdinalIgnoreCase)
                && !k.Equals("DOTLLM_N2_ORACLE_DIR", StringComparison.OrdinalIgnoreCase)
                && !string.IsNullOrEmpty(Environment.GetEnvironmentVariable(k)))
            .OrderBy(k => k, StringComparer.Ordinal).ToArray();

    internal static Loaded Load(Neutrino2Groups groups, ThreadingConfig? threading = null)
    {
        var g = TestFixtureResolver.ResolveFile("DOTLLM_INKLING2_NVFP4_GGUF", "ggml-org", "Inkling-2-Mini-GGUF", "Inkling-2-Mini-NVFP4.gguf");
        Skip.IfNot(g.Found, "Inkling-2-Mini-NVFP4.gguf not found");
        string? gguf = TestModelSizeCap.Gate(g.Path!);   // #2450
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        var s = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");
        Skip.IfNot(m.Found && s.Found, "Neutrino-2 containers not found");
        var file = GgufFile.Open(gguf!);
        var mac = Neutrino2Weights.Open(m.Path!);
        var srv = Neutrino2Weights.Open(s.Path!);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var model = Inkling2TransformerModel.LoadFromGguf(file, cfg, threading ?? ThreadingConfig.Auto, Inkling2Options.FromEnvironment());
        if (groups != Neutrino2Groups.None) model.ApplyNeutrino2(mac, srv, groups);
        return new Loaded { File = file, Mac = mac, Srv = srv, Model = model, Vocab = cfg.VocabSize };
    }

    internal static Neutrino2Groups ParseGroups(string spec)
    {
        var groups = Neutrino2Groups.None;
        foreach (var g in spec.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            groups |= Enum.Parse<Neutrino2Groups>(g, ignoreCase: true);
        return groups;
    }

    /// <summary>KL of the second half of every chunk of a llama.cpp <c>--kl-divergence-base</c> file; logits cached per token prefix.</summary>
    internal static KlStats ScoreKl(DotLLM.Core.Models.IModel model, Action reset, int V, string path, Dictionary<string, float[]> cache,
        int maxChunks = int.MaxValue, int maxScored = int.MaxValue)
    {
        var r = Inkling2RealModelTests.LoadKlRefAt(path);
        int first = r.NCtx / 2, nScored = Math.Min(r.NCtx - 1 - first, maxScored);
        double sum = 0, max = 0, nllOurs = 0, nllRef = 0; int top = 0, n = 0;
        var sw = Stopwatch.StartNew();
        for (int chunk = 0; chunk < Math.Min(r.NChunk, maxChunks); chunk++)
        {
            var ids = r.Tokens.AsSpan(chunk * r.NCtx, r.NCtx).ToArray();
            int upTo = first + nScored;
            string key = string.Join(',', ids.Take(upTo));
            if (!cache.TryGetValue(key, out var got))
            {
                reset();
                got = new float[upTo * V];
                for (int at = 0; at < upTo; at += 32)
                {
                    int len = Math.Min(32, upTo - at);
                    using var part = model.Forward(ids.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1);
                    unsafe { new ReadOnlySpan<float>((void*)part.DataPointer, len * V).CopyTo(got.AsSpan(at * V)); }
                }
                cache[key] = got;
            }
            var baseRows = Inkling2RealModelTests.ReadChunk(r, chunk);
            for (int i = 0; i < nScored; i++)
            {
                var row = got.AsSpan((first + i) * V, Math.Min(r.NVocab, V));
                var (kl, same) = Inkling2RealModelTests.Kl(baseRows[i].AsSpan(0, Math.Min(r.NVocab, V)), row);
                sum += kl; max = Math.Max(max, kl); if (same) top++; n++;
                // Perplexity of the next token over the same positions: ours from logits, the oracle's from its log-probs.
                int next = ids[first + i + 1];
                float mx = float.NegativeInfinity; foreach (float l in row) mx = Math.Max(mx, l);
                double se = 0; foreach (float l in row) se += Math.Exp(l - mx);
                nllOurs -= row[next] - mx - Math.Log(se);
                nllRef -= baseRows[i][next];
            }
        }
        return new KlStats(n, sum / n, max, (double)top / n, Math.Exp(nllOurs / n), Math.Exp(nllRef / n), sw.Elapsed.TotalSeconds);
    }

    internal static string Format(string path, KlStats k) =>
        $"{Path.GetFileName(path)}: n {k.N}, mean KL {k.Mean:F5}, max {k.Max:F4}, top-1 {k.Top1:P1}, PPL ours {k.PplOurs:F3} / oracle {k.PplRef:F3} ({k.Seconds:F0} s)";

    /// <summary>
    /// Teacher-forced greedy agreement with <c>fermion-greedy.json</c> (from <c>n2_greedy.py</c>): over prompt + the runtime's greedy
    /// tokens, so the first disagreement is also where a free-running greedy decode would diverge. Also counts the positions where
    /// the runtime's own top-1/top-2 margin is at least 1 (ties there are not evidence).
    /// </summary>
    internal static GreedyStats ScoreGreedy(DotLLM.Core.Models.IModel model, Action reset, int V, string json)
    {
        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(json));
        int agreeAll = 0, nAll = 0, agreeConf = 0, nConf = 0; var lines = new List<string>();
        foreach (var p in doc.RootElement.EnumerateObject())
        {
            int[] prompt = p.Value.GetProperty("prompt_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            int[] gen = p.Value.GetProperty("gen_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            double[] margins = p.Value.TryGetProperty("margins", out var mg) ? mg.EnumerateArray().Select(x => x.GetDouble()).ToArray() : [];
            int[] seq = [.. prompt, .. gen[..^1]];
            reset();
            var logits = new float[seq.Length * V];
            for (int at = 0; at < seq.Length; at += 32)
            {
                int len = Math.Min(32, seq.Length - at);
                using var part = model.Forward(seq.AsSpan(at, len), Enumerable.Range(at, len).ToArray(), -1);
                unsafe { new ReadOnlySpan<float>((void*)part.DataPointer, len * V).CopyTo(logits.AsSpan(at * V)); }
            }
            int firstDiff = -1, agree = 0;
            for (int i = 0; i < gen.Length; i++)
            {
                var row = logits.AsSpan((prompt.Length - 1 + i) * V, V);
                int am = 0; for (int v = 1; v < V; v++) if (row[v] > row[am]) am = v;
                bool same = am == gen[i];
                if (same) agree++; else if (firstDiff < 0) firstDiff = i;
                nAll++; if (same) agreeAll++;
                if (i < margins.Length && margins[i] >= 1.0) { nConf++; if (same) agreeConf++; }
            }
            lines.Add($"{p.Name}: identical prefix {(firstDiff < 0 ? gen.Length : firstDiff)}/{gen.Length}, teacher-forced top-1 {agree}/{gen.Length}");
        }
        lines.Add($"total teacher-forced top-1 {agreeAll}/{nAll} ({(double)agreeAll / nAll:P1}); margin>=1: {agreeConf}/{nConf} ({(double)agreeConf / Math.Max(1, nConf):P1})");
        return new GreedyStats(agreeAll, nAll, agreeConf, nConf, lines);
    }
}

/// <summary>
/// <b>Gate</b> (#2498): the full Neutrino-2 decode on the CPU Inkling 2 host against Fermion's runtime, on both oracle sets.
/// Mean KL must be at most 0.0389 on the passage set and on the held-out set, and teacher-forced greedy must agree at every
/// position where the runtime's top-1/top-2 margin is at least 1. Oracle files are written by <c>scripts/neutrino2/n2_kld.py</c> and
/// <c>n2_greedy.py</c> on the RTX 3060 into <see cref="Neutrino2Oracle.Dir"/>; every test skips when the model, the containers or the
/// oracle file is missing (CI never downloads them). HEAVY (scalar decoders, about 12 min per set): run alone under the cpu
/// lock with the exact class filter.
/// </summary>
public sealed class Neutrino2FermionGateTests
{
    /// <summary>The epic's KL gate against the fermion runtime.</summary>
    internal const double KlGate = 0.0389;

    private readonly ITestOutputHelper _out;
    public Neutrino2FermionGateTests(ITestOutputHelper output) => _out = output;

    [SkippableTheory]
    [InlineData("fermion-passage-c256.kld")]
    [InlineData("fermion-heldout-wiki-c256.kld")]
    public void Kl_AgainstFermionRuntime_IsWithinGate(string oracle)
    {
        string path = Path.Combine(Neutrino2Oracle.Dir, oracle);
        Skip.IfNot(File.Exists(path), $"oracle {path} not found (scripts/neutrino2/n2_kld.py)");
        var sw = Neutrino2Oracle.DiagnosticSwitchesSet();
        Skip.If(sw.Length > 0, $"gate refused: diagnostic switch(es) set ({string.Join(", ", sw)}); unset them to run the gate");
        using var m = Neutrino2Oracle.Load(Neutrino2Groups.All);
        var k = Neutrino2Oracle.ScoreKl(m.Model, m.Model.ResetSequenceState, m.Vocab, path, []);
        _out.WriteLine(Neutrino2Oracle.Format(path, k));
        Assert.True(k.N >= 200, $"only {k.N} scored positions");
        Assert.True(k.Mean <= KlGate, $"mean KL {k.Mean:F5} > {KlGate} on {oracle}");
    }

    [SkippableFact]
    public void Greedy_AgainstFermionRuntime_AgreesWhereConfident()
    {
        string path = Path.Combine(Neutrino2Oracle.Dir, "fermion-greedy.json");
        Skip.IfNot(File.Exists(path), $"oracle {path} not found (scripts/neutrino2/n2_greedy.py)");
        var sw = Neutrino2Oracle.DiagnosticSwitchesSet();
        Skip.If(sw.Length > 0, $"gate refused: diagnostic switch(es) set ({string.Join(", ", sw)}); unset them to run the gate");
        using var m = Neutrino2Oracle.Load(Neutrino2Groups.All);
        var g = Neutrino2Oracle.ScoreGreedy(m.Model, m.Model.ResetSequenceState, m.Vocab, path);
        foreach (var l in g.Lines) _out.WriteLine(l);
        Assert.True(g.NConf >= 100, $"only {g.NConf} confident positions (margins missing?)");
        Assert.Equal(g.NConf, g.AgreeConf);
    }
}

/// <summary>
/// Diagnostic arms (#2498): swap one weight group at a time from the Inkling-2-Mini NVFP4 GGUF to Neutrino-2 (<c>DOTLLM_N2_GROUPS</c>:
/// comma list of Experts, Attention, Side, Vocab, All or None) and report KL against <c>DOTLLM_N2_FERMION_KLD</c> and the llama.cpp
/// NVFP4 oracle. Reports only; <see cref="Neutrino2FermionGateTests"/> is the gate. HEAVY: run alone under the cpu lock.
/// </summary>
public sealed class Neutrino2Inkling2KlTests
{
    private readonly ITestOutputHelper _out;
    public Neutrino2Inkling2KlTests(ITestOutputHelper output) => _out = output;

    [SkippableFact]
    public void Arm_ReportsKl_AgainstOracles()
    {
        string armEnv = Environment.GetEnvironmentVariable("DOTLLM_N2_GROUPS") ?? "";
        Skip.If(armEnv.Length == 0, "set DOTLLM_N2_GROUPS (e.g. None, Experts, Attention,Side)");
        var groups = Neutrino2Oracle.ParseGroups(armEnv);
        var oracles = new List<string>();
        if (Environment.GetEnvironmentVariable("DOTLLM_N2_FERMION_KLD") is { Length: > 0 } fk && File.Exists(fk)) oracles.Add(fk);
        string ll = Path.Combine(Inkling2RealModelTests.OracleDirPath, "nvfp4-passage-c256-fa-off.kld");
        // DOTLLM_N2_NO_NVFP4=1 drops the llama.cpp passage oracle (a held-out fermion set has other tokens: a second forward).
        if (File.Exists(ll) && Environment.GetEnvironmentVariable("DOTLLM_N2_NO_NVFP4") != "1") oracles.Add(ll);
        Skip.If(oracles.Count == 0, "no oracle .kld files");
        int maxChunks = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_CHUNKS"), out int mc) ? mc : int.MaxValue;
        int maxScored = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_SCORED"), out int ms) ? ms : int.MaxValue;

        using var m = Neutrino2Oracle.Load(groups);
        // Diagnostic host variant (e.g. TwoPasses, NoFinalSoftcap) for the runtime-numerics sweep.
        if (Enum.TryParse<Inkling2Mutant>(Environment.GetEnvironmentVariable("DOTLLM_N2_MUTANT"), out var mut)) m.Model.Mutant = mut;
        _out.WriteLine($"arm {groups}");
        var cache = new Dictionary<string, float[]>();
        foreach (var path in oracles)
            _out.WriteLine(Neutrino2Oracle.Format(path, Neutrino2Oracle.ScoreKl(m.Model, m.Model.ResetSequenceState, m.Vocab, path, cache, maxChunks, maxScored)));
    }

    /// <summary>Greedy agreement report for an arm (<c>DOTLLM_N2_GREEDY_JSON</c>; <c>DOTLLM_N2_GROUPS</c>, default All).</summary>
    [SkippableFact]
    public void Greedy_ReportsAgreement_AgainstFermion()
    {
        string? gj = Environment.GetEnvironmentVariable("DOTLLM_N2_GREEDY_JSON");
        Skip.If(string.IsNullOrEmpty(gj) || !File.Exists(gj), "set DOTLLM_N2_GREEDY_JSON");
        var groups = Neutrino2Oracle.ParseGroups(Environment.GetEnvironmentVariable("DOTLLM_N2_GROUPS") ?? "All");
        using var m = Neutrino2Oracle.Load(groups);
        _out.WriteLine($"arm {groups}");
        foreach (var l in Neutrino2Oracle.ScoreGreedy(m.Model, m.Model.ResetSequenceState, m.Vocab, gj!).Lines) _out.WriteLine(l);
    }
}
