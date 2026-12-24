using System.Text.Json;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.Bpe;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Tokenizers;

/// <summary>
/// Mistral 5 Nano (<c>nemochonk</c>, #2466) tokenizer: <c>tokenizer.ggml.pre = tekken-num3</c> (tekken words, digit runs split into right-aligned groups of
/// three), <c>add_bos_token = true</c>, Mistral control tokens. Golden ids from llama.cpp master's <c>llama-tokenize</c> on the real GGUF
/// (<c>Fixtures/generate_nemochonk_tokenizer_cases.py</c>). The vocabulary is read from a vocab-only GGUF the generator writes (every KV pair, no tensors)
/// or from the model itself; skipped when neither is on this machine (<c>DOTLLM_NEMOCHONK_VOCAB_GGUF</c>,
/// <c>~/.dotllm/test-cache/nemochonk-vocab/nemochonk-vocab-only.gguf</c>, or <c>DOTLLM_NEMOCHONK_GGUF</c>).
/// </summary>
public sealed class NemoChonkTokenizerParityTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkTokenizerParityTests(ITestOutputHelper output) => _output = output;

    internal static FixtureLocation Vocab
    {
        get
        {
            var v = TestFixtureResolver.ResolveFile(
                ["DOTLLM_NEMOCHONK_VOCAB_GGUF"], "grokked-it", "Mistral-5-Nano-95B-A7B-Preview-GGUF", ["nemochonk-vocab-only.gguf"],
                [Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-vocab")]);
            return v.Found ? v : TestFixtureResolver.ResolveFile("DOTLLM_NEMOCHONK_GGUF", "grokked-it", "Mistral-5-Nano-95B-A7B-Preview-GGUF", "Mistral-5-Nano-95B-A7B-MXFP4-Q8_0.gguf");
        }
    }

    private static JsonDocument Cases() =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Tokenizers", "Fixtures", "nemochonk-tokenizer-cases.json")));

    private static int[] Ids(JsonElement e) => e.EnumerateArray().Select(x => x.GetInt32()).ToArray();

    [SkippableFact]
    public void GgufTokenizer_MatchesLlamaTokenize()
    {
        var fx = Vocab;
        Skip.IfNot(fx.Found, fx.SkipMessage("nemochonk-vocab-only.gguf (19 MB vocab-only GGUF; generate_nemochonk_tokenizer_cases.py writes it)"));
        using var file = GgufFile.Open(fx.Path!);
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        using var doc = Cases();
        var failures = new List<string>();
        int n = 0;
        foreach (var c in doc.RootElement.EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!, text = c.GetProperty("text").GetString()!;
            bool parseSpecial = c.GetProperty("parseSpecial").GetBoolean();
            int[] want = Ids(c.GetProperty("ids")), wantBos = Ids(c.GetProperty("idsBos")), wantParse = Ids(c.GetProperty("idsParse"));
            n++;

            // llama-tokenize with control-token parsing on == EncodeRaw's scan-everything semantics.
            int[] raw = tok.EncodeRaw(text);
            if (!raw.AsSpan().SequenceEqual(wantParse)) failures.Add($"{name}: EncodeRaw vs llama.cpp --parse-special: {FirstDiff(raw, wantParse)}");
            if (parseSpecial) continue;

            string masked = tok.MarkUntrustedSpecials(text);
            int[] plain = tok.EncodeRaw(masked);
            if (masked == text)
            {
                if (!plain.AsSpan().SequenceEqual(want)) failures.Add($"{name}: plain-text encode vs llama.cpp: {FirstDiff(plain, want)}");
                int[] withBos = tok.Encode(masked);
                if (!withBos.AsSpan().SequenceEqual(wantBos)) failures.Add($"{name}: Encode(with BOS) vs llama.cpp: {FirstDiff(withBos, wantBos)}");
                Assert.Equal(text, tok.Decode(want));
            }
            else
            {
                // dotLLM guards every special spelling in untrusted text (#1339): stricter than llama.cpp by design, no control id may appear.
                if (plain.Any(id => id < 1000)) failures.Add($"{name}: guarded text still produced a control token");
                Assert.Equal(text, tok.Decode(plain));
            }
        }
        foreach (var f in failures) _output.WriteLine(f);
        Assert.True(n >= 20, "fixture lost its cases");
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>
    /// The fixture can tell the pre-tokenizers apart (CLAUDE.md, Prove the Test Can Fail; substitution on real data): with the same vocabulary and
    /// merges, swapping <c>tekken-num3</c> for <c>tekken</c> (one digit per pre-token) or <c>pixtral</c> (llama3: left-aligned triples) changes the ids on
    /// the digit-run cases. This vocabulary HAS multi-digit tokens (unlike Cascade-3's tekken vocab, where the digit swap was invisible), so a
    /// passing parity test is evidence about the digit rule.
    /// </summary>
    [SkippableFact]
    public void Fixture_DiscriminatesTekkenNum3FromTekkenAndPixtral()
    {
        var fx = Vocab;
        Skip.IfNot(fx.Found, fx.SkipMessage("nemochonk-vocab-only.gguf"));
        using var file = GgufFile.Open(fx.Path!);
        Assert.Equal("tekken-num3", file.Metadata.GetString("tokenizer.ggml.pre"));
        var real = GgufBpeTokenizerFactory.Load(file.Metadata);
        var tekken = LoadWithPre(file.Metadata, "tekken");
        var pixtral = LoadWithPre(file.Metadata, "pixtral");
        using var doc = Cases();
        var vsTekken = new List<string>();
        var vsPixtral = new List<string>();
        foreach (var c in doc.RootElement.EnumerateArray())
        {
            if (c.GetProperty("parseSpecial").GetBoolean()) continue;
            string name = c.GetProperty("name").GetString()!, text = real.MarkUntrustedSpecials(c.GetProperty("text").GetString()!);
            int[] t = real.EncodeRaw(text);
            if (!t.AsSpan().SequenceEqual(tekken.EncodeRaw(text))) vsTekken.Add(name);
            if (!t.AsSpan().SequenceEqual(pixtral.EncodeRaw(text))) vsPixtral.Add(name);
        }
        _output.WriteLine("tekken-num3 != tekken on: " + string.Join(", ", vsTekken));
        _output.WriteLine("tekken-num3 != pixtral on: " + string.Join(", ", vsPixtral));
        Assert.Contains("digit_runs_4_5_7", vsTekken);
        Assert.Contains("digit_runs_4_5_7", vsPixtral);   // right- vs left-aligned triples: "1234" is 1|234, not 123|4
        Assert.Contains("digit_runs_all", vsPixtral);
    }

    private static BpeTokenizer LoadWithPre(GgufMetadata md, string pre)
    {
        var entries = new Dictionary<string, GgufMetadataValue>();
        foreach (string k in md.Keys) { md.TryGetValue(k, out var v); entries[k] = v; }
        entries["tokenizer.ggml.pre"] = new GgufMetadataValue(GgufValueType.String, pre);
        return GgufBpeTokenizerFactory.Load(new GgufMetadata(entries));
    }

    [SkippableFact]
    public void Metadata_BosIsTrue_AndMistralControlTokensAreSingleIds()
    {
        var fx = Vocab;
        Skip.IfNot(fx.Found, fx.SkipMessage("nemochonk-vocab-only.gguf"));
        using var file = GgufFile.Open(fx.Path!);
        Assert.True(GgufAddBosResolver.Resolve(file.Metadata));
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        Assert.Equal(1, tok.BosTokenId);
        Assert.Equal(2, tok.EosTokenId);
        Assert.Equal(262144, tok.VocabSize);
        Assert.Equal(tok.EncodeRaw("Hi"), tok.Encode("Hi").Skip(1).ToArray());
        Assert.Equal(1, tok.Encode("Hi")[0]);
        Assert.Equal(1, tok.Encode("<s>[INST]Hi[/INST]").Count(id => id == 1));   // a rendered template's leading <s> is not doubled
        foreach (var (text, id) in new[] { ("[INST]", 3), ("[/INST]", 4), ("[SYSTEM_PROMPT]", 17), ("[/SYSTEM_PROMPT]", 18) })
            Assert.Equal([id], tok.EncodeRaw(text));
    }

    private static string FirstDiff(int[] a, int[] b)
    {
        int i = 0; while (i < Math.Min(a.Length, b.Length) && a[i] == b[i]) i++;
        return $"token {i} (got {(i < a.Length ? a[i] : -1)} want {(i < b.Length ? b[i] : -1)})";
    }
}
