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

/// <summary>
/// Neutrino-2 on the CPU Inkling 2 host (#2498), scored by KL against llama.cpp-format logits files: the fermion runtime oracle
/// (<c>DOTLLM_N2_FERMION_KLD</c>, written by <c>n2_kld.py</c> on the RTX 3060) and the llama.cpp NVFP4 oracle. Arms swap one weight
/// group at a time from the Inkling-2-Mini NVFP4 GGUF to Neutrino-2 (<c>DOTLLM_N2_GROUPS</c>: comma list of Experts, Attention, Side,
/// Vocab, or None). Diagnostic, not a gate yet: it reports. HEAVY (scalar decoders): run alone under the cpu lock, exact class filter.
/// </summary>
public sealed class Neutrino2Inkling2KlTests
{
    private readonly ITestOutputHelper _out;
    public Neutrino2Inkling2KlTests(ITestOutputHelper output) => _out = output;

    [SkippableFact]
    public void Arm_ReportsKl_AgainstOracles()
    {
        string? gguf = Inkling2RealModelTests.FindGguf();
        Skip.If(gguf is null, "Inkling-2-Mini-NVFP4.gguf not found");
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        var s = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");
        Skip.IfNot(m.Found && s.Found, "Neutrino-2 containers not found");
        string armEnv = Environment.GetEnvironmentVariable("DOTLLM_N2_GROUPS") ?? "";
        Skip.If(armEnv.Length == 0, "set DOTLLM_N2_GROUPS (e.g. None, Experts, Attention,Side)");
        var groups = Neutrino2Groups.None;
        foreach (var g in armEnv.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            groups |= Enum.Parse<Neutrino2Groups>(g, ignoreCase: true);

        var oracles = new List<string>();
        if (Environment.GetEnvironmentVariable("DOTLLM_N2_FERMION_KLD") is { Length: > 0 } fk && File.Exists(fk)) oracles.Add(fk);
        string ll = Path.Combine(Inkling2RealModelTests.OracleDirPath, "nvfp4-passage-c256-fa-off.kld");
        // DOTLLM_N2_NO_NVFP4=1 drops the llama.cpp passage oracle (a held-out fermion set has other tokens: a second forward).
        if (File.Exists(ll) && Environment.GetEnvironmentVariable("DOTLLM_N2_NO_NVFP4") != "1") oracles.Add(ll);
        Skip.If(oracles.Count == 0, "no oracle .kld files");
        int maxChunks = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_CHUNKS"), out int mc) ? mc : int.MaxValue;
        int maxScored = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_SCORED"), out int ms) ? ms : int.MaxValue;

        using var file = GgufFile.Open(gguf!);
        using var mac = Neutrino2Weights.Open(m.Path!);
        using var srv = Neutrino2Weights.Open(s.Path!);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        using var model = Inkling2TransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.Auto, Inkling2Options.FromEnvironment());
        if (groups != Neutrino2Groups.None) model.ApplyNeutrino2(mac, srv, groups);
        // Diagnostic host variant (e.g. TwoPasses, NoFinalSoftcap) for the runtime-numerics sweep.
        if (Enum.TryParse<Inkling2Mutant>(Environment.GetEnvironmentVariable("DOTLLM_N2_MUTANT"), out var mut)) model.Mutant = mut;
        _out.WriteLine($"arm {groups}");

        // Logits of each distinct token sequence, computed once and scored against every oracle that shares it.
        var cache = new Dictionary<string, float[]>();
        foreach (var path in oracles)
        {
            var r = Inkling2RealModelTests.LoadKlRefAt(path);
            int first = r.NCtx / 2, nScored = Math.Min(r.NCtx - 1 - first, maxScored), V = cfg.VocabSize;
            double sum = 0, max = 0, nllOurs = 0, nllRef = 0; int top = 0, n = 0;
            var sw = Stopwatch.StartNew();
            for (int chunk = 0; chunk < Math.Min(r.NChunk, maxChunks); chunk++)
            {
                var ids = r.Tokens.AsSpan(chunk * r.NCtx, r.NCtx).ToArray();
                int upTo = first + nScored;
                string key = string.Join(',', ids.Take(upTo));
                if (!cache.TryGetValue(key, out var got))
                {
                    model.ResetSequenceState();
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
                    var (kl, same) = Inkling2RealModelTests.Kl(baseRows[i].AsSpan(0, Math.Min(r.NVocab, V)), got.AsSpan((first + i) * V, Math.Min(r.NVocab, V)));
                    sum += kl; max = Math.Max(max, kl); if (same) top++; n++;
                    // Perplexity of the next token over the same positions: ours from logits, the oracle's from its log-probs.
                    int next = ids[first + i + 1];
                    var row = got.AsSpan((first + i) * V, Math.Min(r.NVocab, V));
                    float mx = float.NegativeInfinity; foreach (float l in row) mx = Math.Max(mx, l);
                    double se = 0; foreach (float l in row) se += Math.Exp(l - mx);
                    nllOurs -= row[next] - mx - Math.Log(se);
                    nllRef -= baseRows[i][next];
                }
            }
            _out.WriteLine($"{Path.GetFileName(path)}: n {n}, mean KL {sum / n:F5}, max {max:F4}, top-1 {(double)top / n:P1}, PPL ours {Math.Exp(nllOurs / n):F3} / oracle {Math.Exp(nllRef / n):F3} ({sw.Elapsed.TotalSeconds:F0} s)");
        }
    }

    /// <summary>
    /// Greedy agreement with the fermion runtime (<c>DOTLLM_N2_GREEDY_JSON</c> = <c>fermion-greedy.json</c> from <c>n2_greedy.py</c>):
    /// teacher-forced over prompt + the runtime's 48 greedy tokens, so the first disagreement is also where a free-running greedy
    /// decode would diverge. Reports per prompt and in total; also the agreement over positions where the runtime's own top-1/top-2
    /// margin is at least 1 (ties there are not evidence). Same arm env as <see cref="Arm_ReportsKl_AgainstOracles"/>.
    /// </summary>
    [SkippableFact]
    public void Greedy_ReportsAgreement_AgainstFermion()
    {
        string? gguf = Inkling2RealModelTests.FindGguf();
        Skip.If(gguf is null, "Inkling-2-Mini-NVFP4.gguf not found");
        var m = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_MAC", "FermionResearch", "Neutrino-2", "neutrino-2-mac.weights");
        var s = TestFixtureResolver.ResolveFile("DOTLLM_NEUTRINO2_SERVER", "FermionResearch", "Neutrino-2", "neutrino-2-server.weights");
        Skip.IfNot(m.Found && s.Found, "Neutrino-2 containers not found");
        string? gj = Environment.GetEnvironmentVariable("DOTLLM_N2_GREEDY_JSON");
        Skip.If(string.IsNullOrEmpty(gj) || !File.Exists(gj), "set DOTLLM_N2_GREEDY_JSON");
        string armEnv = Environment.GetEnvironmentVariable("DOTLLM_N2_GROUPS") ?? "All";
        var groups = Neutrino2Groups.None;
        foreach (var g in armEnv.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            groups |= Enum.Parse<Neutrino2Groups>(g, ignoreCase: true);

        using var file = GgufFile.Open(gguf!);
        using var mac = Neutrino2Weights.Open(m.Path!);
        using var srv = Neutrino2Weights.Open(s.Path!);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        using var model = Inkling2TransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.Auto, Inkling2Options.FromEnvironment());
        if (groups != Neutrino2Groups.None) model.ApplyNeutrino2(mac, srv, groups);
        _out.WriteLine($"arm {groups}");

        using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(gj!));
        int V = cfg.VocabSize, agreeAll = 0, nAll = 0, agreeConf = 0, nConf = 0;
        foreach (var p in doc.RootElement.EnumerateObject())
        {
            int[] prompt = p.Value.GetProperty("prompt_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            int[] gen = p.Value.GetProperty("gen_ids").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            double[] margins = p.Value.TryGetProperty("margins", out var mg) ? mg.EnumerateArray().Select(x => x.GetDouble()).ToArray() : [];
            int[] seq = [.. prompt, .. gen[..^1]];
            model.ResetSequenceState();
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
            _out.WriteLine($"{p.Name}: identical prefix {(firstDiff < 0 ? gen.Length : firstDiff)}/{gen.Length}, teacher-forced top-1 {agree}/{gen.Length}");
        }
        _out.WriteLine($"total teacher-forced top-1 {agreeAll}/{nAll} ({(double)agreeAll / nAll:P1}); margin>=1: {agreeConf}/{nConf} ({(double)agreeConf / Math.Max(1, nConf):P1})");
    }
}
