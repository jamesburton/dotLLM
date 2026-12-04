using System.Text.Json;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers.Bpe;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Tokenizers;

/// <summary>
/// The Qwen4-35B-A3B tokenizer (<c>tokenizer.ggml.pre = qwen4</c>: QWEN35 pre-tokenizer plus <c>ignore_merges</c>, llama.cpp 74e7f446) built from the
/// real vocabulary of the tensor-less ggml-org first shard, against llama.cpp master's <c>llama-tokenize</c> on
/// <c>Fixtures/qwen4-tokenizer-cases.json</c> (#2229; regenerate with <c>Fixtures/generate_qwen4_tokenizer_cases.py</c>, which needs a copy of the
/// shard with <c>split.count</c> patched to 1 because llama-tokenize insists on finding every split).
/// The negative control rebuilds the tokenizer with the pre-tokenizer spelled <c>qwen35</c> (same regex, no ignore_merges) and requires at least one id to change.
/// Skipped when the shard is not in the HF cache.
/// </summary>
public sealed class Qwen4TokenizerParityTests
{
    private readonly ITestOutputHelper _output;
    public Qwen4TokenizerParityTests(ITestOutputHelper output) => _output = output;

    internal static string? FindShard()
    {
        string? env = Environment.GetEnvironmentVariable("DOTLLM_QWEN4_35B_VOCAB_GGUF");
        if (!string.IsNullOrEmpty(env) && File.Exists(env)) return env;
        string hub = Environment.GetEnvironmentVariable("HF_HUB_CACHE")
            ?? Path.Combine(Environment.GetEnvironmentVariable("HF_HOME") is { Length: > 0 } h ? h : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache", "huggingface"), "hub");
        string snaps = Path.Combine(hub, "models--ggml-org--Qwen4-35B-A3B-GGUF", "snapshots");
        if (!Directory.Exists(snaps)) return null;
        foreach (var d in Directory.GetDirectories(snaps))
        {
            string p = Path.Combine(d, "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf");
            if (File.Exists(p)) return p;
        }
        return null;
    }

    private static List<(string Name, string Text, int[] Ids)> LoadCases()
    {
        string json = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Tokenizers", "Fixtures", "qwen4-tokenizer-cases.json"));
        using var doc = JsonDocument.Parse(json);
        return doc.RootElement.EnumerateArray()
            .Select(c => (c.GetProperty("name").GetString()!, c.GetProperty("text").GetString()!,
                c.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray()))
            .ToList();
    }

    [SkippableFact]
    public void GgufTokenizer_MatchesLlamaTokenize()
    {
        string? gguf = FindShard();
        Skip.If(gguf is null, "Qwen4-35B-A3B first shard not in the HF cache");
        var (md, _) = GgufHeaderOnly.Read(gguf!); // metadata only: the tensor-less shard cannot be opened as a split set without its siblings
        var tok = GgufBpeTokenizerFactory.Load(md);
        var failures = new List<string>();
        foreach (var (name, text, want) in LoadCases())
        {
            int[] got = tok.EncodeRaw(text);
            if (!got.AsSpan().SequenceEqual(want))
            {
                int i = 0; while (i < Math.Min(got.Length, want.Length) && got[i] == want[i]) i++;
                failures.Add($"{name}: first difference at token {i} (got {got.Length}, llama.cpp {want.Length}): got {(i < got.Length ? got[i] : -1)} want {(i < want.Length ? want[i] : -1)}");
            }
            Assert.Equal(text, tok.Decode(want));
        }
        foreach (var f in failures) _output.WriteLine(f);
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    [SkippableFact]
    public void IgnoreMergesOff_ChangesAtLeastOneId_OnTheCorpus()
    {
        string? gguf = FindShard();
        Skip.If(gguf is null, "Qwen4-35B-A3B first shard not in the HF cache");
        var (md, _) = GgufHeaderOnly.Read(gguf!);
        Assert.Equal("qwen4", md.GetStringOrDefault("tokenizer.ggml.pre"));
        string[] tokens = md.GetStringArray("tokenizer.ggml.tokens");
        string[] merges = md.GetStringArray("tokenizer.ggml.merges");
        int[]? types = md.ContainsKey("tokenizer.ggml.token_type") ? md.GetInt32Array("tokenizer.ggml.token_type") : null;
        var mutant = BpeTokenizer.CreateTiktoken(tokens, merges, types, -1, -1, "qwen35"); // identical regex, ignore_merges off
        var real = GgufBpeTokenizerFactory.Load(md);
        var differing = LoadCases().Where(c => !mutant.EncodeRaw(c.Text).AsSpan().SequenceEqual(real.EncodeRaw(c.Text))).Select(c => c.Name).ToList();
        _output.WriteLine("cases whose ids change without ignore_merges: " + string.Join(", ", differing));
        Assert.NotEmpty(differing);
    }
}
