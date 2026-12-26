using DotLLM.Tests.Integration.Fixtures;
using System.Text.Json;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers.Bpe;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Tokenizers;

/// <summary>
/// The Mellum 2.1 tokenizer (<c>tokenizer.ggml.model = gpt2</c>, <c>tokenizer.ggml.pre = mellum2</c>: llama.cpp's StarCoder regex pair - single digits, then GPT-2 -,
/// <c>add_bos_token = false</c>) built from the real vocabulary header of the Thinking GGUF, against llama.cpp's own <c>llama-tokenize</c> on
/// <c>Fixtures/mellum21-tokenizer-cases.json</c> (#2504; regenerate with <c>Fixtures/generate_mellum21_tokenizer_cases.py</c>). The negative control rebuilds the
/// tokenizer with the pre-tokenizer spelled <c>llama-bpe</c> (digit triples, not single digits) and requires at least one id to change, so the digit cases provably observe the pipeline.
/// Skipped when the GGUF is not in the model store / HF cache.
/// </summary>
public sealed class Mellum21TokenizerParityTests
{
    private readonly ITestOutputHelper _output;
    public Mellum21TokenizerParityTests(ITestOutputHelper output) => _output = output;

    internal static string? FindShard()
        => TestFixtureResolver.ResolveFile("DOTLLM_MELLUM21_GGUF", "JetBrains", "Mellum2.1-12B-A2.5B-Thinking-GGUF", "Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf").Path;

    private static List<(string Name, string Text, int[] Ids)> LoadCases()
    {
        string json = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Tokenizers", "Fixtures", "mellum21-tokenizer-cases.json"));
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
        Skip.If(gguf is null, "Mellum2.1 Thinking GGUF not in the model store");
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
    public void Bos_IsNotAdded_BecauseAddBosTokenIsFalse()
    {
        string? gguf = FindShard();
        Skip.If(gguf is null, "Mellum2.1 Thinking GGUF not in the model store");
        var (md, _) = GgufHeaderOnly.Read(gguf!);
        var tok = GgufBpeTokenizerFactory.Load(md);
        Assert.False(md.GetBoolOrDefault("tokenizer.ggml.add_bos_token", true));
        Assert.True(tok.Encode("The capital of France is").AsSpan().SequenceEqual(tok.EncodeRaw("The capital of France is")));
        Assert.NotEqual(0, tok.Encode("The capital of France is")[0]);   // <|endoftext|> (BOS, id 0) is never prepended
    }

    [SkippableFact]
    public void PreTokenizerLlamaBpe_ChangesAtLeastOneId_OnTheCorpus()
    {
        string? gguf = FindShard();
        Skip.If(gguf is null, "Mellum2.1 Thinking GGUF not in the model store");
        var (md, _) = GgufHeaderOnly.Read(gguf!);
        Assert.Equal("mellum2", md.GetStringOrDefault("tokenizer.ggml.pre"));
        string[] tokens = md.GetStringArray("tokenizer.ggml.tokens");
        string[] merges = md.GetStringArray("tokenizer.ggml.merges");
        int[]? types = md.ContainsKey("tokenizer.ggml.token_type") ? md.GetInt32Array("tokenizer.ggml.token_type") : null;
        var mutant = BpeTokenizer.CreateTiktoken(tokens, merges, types, -1, -1, "llama-bpe");   // same vocabulary, digits grouped in threes instead of split singly
        var real = GgufBpeTokenizerFactory.Load(md);
        var differing = LoadCases().Where(c => !mutant.EncodeRaw(c.Text).AsSpan().SequenceEqual(real.EncodeRaw(c.Text))).Select(c => c.Name).ToList();
        _output.WriteLine("cases whose ids change under the llama-bpe pre-tokenizer: " + string.Join(", ", differing));
        Assert.NotEmpty(differing);
    }
}
