using System.Text.Json;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.Bpe;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Tokenizers;

/// <summary>
/// Nemotron-Labs Cascade-3 30B-A3B tokenizer (#2432): <c>tokenizer.ggml.pre = tekken</c>, <c>add_bos_token = true</c>, ChatML control tokens.
/// The vocabulary is the KV block of the community <c>cascade-3-Q4_K_M.gguf</c> with the tensors cut off (a vocab-only GGUF built from a ranged
/// request, see <c>Fixtures/generate_cascade3_tokenizer_cases.py</c>); the golden ids come from llama.cpp's <c>llama-tokenize</c> on that file
/// AND from the HF <c>tokenizer.json</c>. Skipped when the vocab-only GGUF is not on this machine
/// (<c>DOTLLM_CASCADE3_VOCAB_GGUF</c> or <c>~/.dotllm/test-cache/cascade3-vocab/cascade3-vocab-only.gguf</c>).
/// </summary>
public sealed class Cascade3TokenizerParityTests
{
    private readonly ITestOutputHelper _output;
    public Cascade3TokenizerParityTests(ITestOutputHelper output) => _output = output;

    private static FixtureLocation Fixture => TestFixtureResolver.ResolveFile(
        ["DOTLLM_CASCADE3_VOCAB_GGUF"], "nvidia", "Nemotron-Labs-Cascade-3-30B-A3B", ["cascade3-vocab-only.gguf"],
        [Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "cascade3-vocab")]);

    private static JsonDocument Cases() =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Tokenizers", "Fixtures", "cascade3-tokenizer-cases.json")));

    private static int[] Ids(JsonElement e) => e.EnumerateArray().Select(x => x.GetInt32()).ToArray();

    [SkippableFact]
    public void GgufTokenizer_MatchesLlamaTokenize_AndHf()
    {
        var fx = Fixture;
        Skip.IfNot(fx.Found, fx.SkipMessage("cascade3-vocab-only.gguf (7.9 MB vocab-only GGUF)"));
        using var file = GgufFile.Open(fx.Path!);
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        using var doc = Cases();
        var failures = new List<string>();
        foreach (var c in doc.RootElement.EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!, text = c.GetProperty("text").GetString()!;
            bool parseSpecial = c.GetProperty("parseSpecial").GetBoolean();
            int[] want = Ids(c.GetProperty("ids"));
            int[] wantBos = Ids(c.GetProperty("idsBos"));
            int[] wantParse = Ids(c.GetProperty("idsParse"));
            int[] hf = Ids(c.GetProperty("hfIds"));

            // llama-tokenize with control-token parsing on == EncodeRaw's scan-everything semantics == HF (which always splits added tokens).
            int[] raw = tok.EncodeRaw(text);
            if (!raw.AsSpan().SequenceEqual(wantParse)) failures.Add($"{name}: EncodeRaw vs llama.cpp --parse-special: {FirstDiff(raw, wantParse)}");
            if (!wantParse.AsSpan().SequenceEqual(hf)) failures.Add($"{name}: HF != llama.cpp --parse-special (fixture inconsistent)");

            if (parseSpecial) continue;

            string masked = Mask(tok, text);
            int[] plain = tok.EncodeRaw(masked);
            if (masked == text)
            {
                // No special spelling in the text: the guarded (chat-content) path must equal llama.cpp --no-parse-special, and Encode must add BOS.
                if (!plain.AsSpan().SequenceEqual(want)) failures.Add($"{name}: plain-text encode vs llama.cpp: {FirstDiff(plain, want)}");
                int[] withBos = tok.Encode(masked);
                if (!withBos.AsSpan().SequenceEqual(wantBos)) failures.Add($"{name}: Encode(with BOS) vs llama.cpp: {FirstDiff(withBos, wantBos)}");
                Assert.Equal(text, tok.Decode(want));
            }
            else
            {
                // dotLLM guards ALL special spellings in untrusted text (#1339); llama.cpp still matches USER_DEFINED ones (<think>, <tool_call>)
                // under --no-parse-special. Stricter by design: no control id may appear.
                if (plain.Any(id => id is >= 1 and <= 17)) failures.Add($"{name}: guarded text still produced a control token");
                Assert.Equal(text, tok.Decode(plain));
            }
        }
        foreach (var f in failures) _output.WriteLine(f);
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>Plain-text arm: special spellings in <paramref name="text"/> must stay plain text, like llama-tokenize --no-parse-special.</summary>
    private static string Mask(ITokenizer tok, string text) => tok.MarkUntrustedSpecials(text);

    private static string FirstDiff(int[] a, int[] b)
    {
        int i = 0; while (i < Math.Min(a.Length, b.Length) && a[i] == b[i]) i++;
        return $"token {i} (got {(i < a.Length ? a[i] : -1)} want {(i < b.Length ? b[i] : -1)})";
    }

    /// <summary>
    /// The fixture can tell pre-tokenizers apart: with the same vocabulary and merges, the pixtral (llama3 group) and default (GPT-2) pipelines
    /// produce different ids on the scripts/marks (pixtral) and camel/CRLF/code (default) cases. Without this a passing parity test could be a fixture without discriminating text.
    /// </summary>
    [SkippableFact]
    public void Fixture_DiscriminatesTekkenFromPixtralAndDefault()
    {
        var fx = Fixture;
        Skip.IfNot(fx.Found, fx.SkipMessage("cascade3-vocab-only.gguf"));
        using var file = GgufFile.Open(fx.Path!);
        Assert.Equal("tekken", file.Metadata.GetString("tokenizer.ggml.pre"));
        var real = GgufBpeTokenizerFactory.Load(file.Metadata);
        var pixtral = LoadWithPre(file.Metadata, "pixtral");
        var plain = LoadWithPre(file.Metadata, "default");
        using var doc = Cases();
        var differsFromPixtral = new List<string>();
        var differsFromDefault = new List<string>();
        foreach (var c in doc.RootElement.EnumerateArray())
        {
            if (c.GetProperty("parseSpecial").GetBoolean()) continue;
            string name = c.GetProperty("name").GetString()!, text = Mask(real, c.GetProperty("text").GetString()!);
            int[] t = real.EncodeRaw(text);
            if (!t.AsSpan().SequenceEqual(pixtral.EncodeRaw(text))) differsFromPixtral.Add(name);
            if (!t.AsSpan().SequenceEqual(plain.EncodeRaw(text))) differsFromDefault.Add(name);
        }
        _output.WriteLine("tekken != pixtral on: " + string.Join(", ", differsFromPixtral));
        _output.WriteLine("tekken != default on: " + string.Join(", ", differsFromDefault));
        // Measured, not assumed: the tekken vocabulary has only single-digit number tokens, so splitting digits one by one (tekken) or in groups of
        // three (pixtral/llama3) yields the SAME ids, and camel-case runs merge identically too. Tekken and pixtral differ here only where combining
        // marks / non-Latin scripts decide the split. The default (GPT-2) pipeline differs on code, CR/LF, punctuation and camel case.
        Assert.Contains("unicode_scripts", differsFromPixtral);
        Assert.Contains("combining_marks", differsFromPixtral);
        Assert.DoesNotContain("digits_groups", differsFromPixtral);
        Assert.Contains("camel_and_caps", differsFromDefault);
        Assert.Contains("crlf", differsFromDefault);
        Assert.Contains("code", differsFromDefault);
    }

    private static BpeTokenizer LoadWithPre(GgufMetadata md, string pre)
    {
        // Same vocabulary and merges, only tokenizer.ggml.pre swapped: the substitution control for the parity test.
        var entries = new Dictionary<string, GgufMetadataValue>();
        foreach (string k in md.Keys) { md.TryGetValue(k, out var v); entries[k] = v; }
        entries["tokenizer.ggml.pre"] = new GgufMetadataValue(GgufValueType.String, pre);
        return GgufBpeTokenizerFactory.Load(new GgufMetadata(entries));
    }

    [SkippableFact]
    public void Metadata_BosIsTrue_EosIsImEnd_AndControlIdsAreChatML()
    {
        var fx = Fixture;
        Skip.IfNot(fx.Found, fx.SkipMessage("cascade3-vocab-only.gguf"));
        using var file = GgufFile.Open(fx.Path!);
        Assert.True(GgufAddBosResolver.Resolve(file.Metadata));
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        Assert.Equal(1, tok.BosTokenId);
        Assert.Equal(11, tok.EosTokenId);             // <|im_end|>: the model's turn end, not </s> (2)
        Assert.Equal(131072, tok.VocabSize);
        Assert.Equal([1, 10], tok.Encode("<|im_start|>").Take(2).ToArray());   // exactly one BOS, then the ChatML control token
        Assert.Equal(tok.EncodeRaw("Hi"), tok.Encode("Hi").Skip(1).ToArray());
        foreach (var (text, id) in new[] { ("<|im_start|>", 10), ("<|im_end|>", 11), ("<think>", 12), ("</think>", 13), ("<tool_call>", 14), ("</tool_call>", 15), ("<tool_response>", 16), ("</tool_response>", 17) })
            Assert.Equal([id], tok.EncodeRaw(text));
    }
}
