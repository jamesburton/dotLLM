using System.Text.Json;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;

namespace DotLLM.Tests.Unit.Tokenizers;

/// <summary>
/// <c>tokenizer.ggml.add_bos_token</c> for the <c>nemotron_h</c> family (#2432). Nano-9B-v2 (tekken) and Nano-4B (pixtral) say true, Lightning says false; none of
/// the three chat templates renders a BOS, so <c>Encode</c> (the path the server, <c>run</c> and the scheduler use) must add exactly one <c>&lt;s&gt;</c> for the first two and
/// none for the last, equal to <c>llama-tokenize</c>. A prompt that already starts with the literal <c>&lt;s&gt;</c> must not get a second one. Vocab-only GGUFs
/// (<c>~/.dotllm/test-cache/nemotron-h-vocab/</c>, or <c>DOTLLM_NEMOTRON_H_VOCAB_DIR</c>); goldens from <c>Fixtures/generate_nemotron_h_bos_cases.py</c>.
/// </summary>
public sealed class NemotronHAddBosTests
{
    private static readonly string Dir = Environment.GetEnvironmentVariable("DOTLLM_NEMOTRON_H_VOCAB_DIR")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemotron-h-vocab");

    [SkippableTheory]
    [InlineData("nano9bv2", true)]
    [InlineData("nano4b", true)]
    [InlineData("lightning", false)]
    public void Encode_AddsBosExactlyAsLlamaCpp(string model, bool addBos)
    {
        string path = Path.Combine(Dir, model + "-vocab-only.gguf");
        Skip.IfNot(File.Exists(path), $"{path} not found (vocab-only GGUF built from the model's KV block)");
        using var gguf = GgufFile.Open(path);
        Assert.Equal(addBos, GgufAddBosResolver.Resolve(gguf.Metadata));
        var tok = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        int bos = tok.BosTokenId;

        using var doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Tokenizers", "Fixtures", "nemotron-h-bos-cases.json")));
        foreach (var c in doc.RootElement.GetProperty(model).EnumerateArray())
        {
            string text = c.GetProperty("text").GetString()!;
            int[] noBos = c.GetProperty("ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            int[] llama = c.GetProperty("idsDefault").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            int[] got = tok.Encode(text);
            if (text.StartsWith("<s>", StringComparison.Ordinal))
            {
                // literal BOS already leads the prompt: one BOS only (llama-tokenize itself would double it on raw text)
                Assert.Equal(noBos, got);
            }
            else
            {
                Assert.Equal(llama, got);
                Assert.Equal(addBos, got[0] == bos);
            }
            Assert.True(got.TakeWhile(i => i == bos).Count() <= 1, $"{model}: two leading BOS for '{text}'");
        }
    }
}
