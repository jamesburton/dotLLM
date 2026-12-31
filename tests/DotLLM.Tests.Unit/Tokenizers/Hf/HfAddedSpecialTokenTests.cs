using System.Text;
using System.Text.Json;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.Hf;
using Xunit;

namespace DotLLM.Tests.Unit.Tokenizers.Hf;

/// <summary>
/// Weightless pins for how <see cref="HfBpeTokenizerFactory"/> (ByteLevel path, shared by every GPT-2 / Qwen / Llama-3 style tokenizer.json) treats
/// <c>added_tokens</c> (#2511): a special token above the BPE vocabulary (Neutrino-2: vocab 199998, <c>&lt;|end_message|&gt;</c> 200010) must be one id,
/// everything else must behave as before.
/// </summary>
public sealed class HfAddedSpecialTokenTests
{
    /// <summary>GPT-2 bytes_to_unicode: printable bytes map to themselves, the rest to U+0100 upward.</summary>
    private static string[] ByteChars()
    {
        var bs = new List<int>();
        bs.AddRange(Enumerable.Range('!', '~' - '!' + 1)); bs.AddRange(Enumerable.Range('¡', '¬' - '¡' + 1)); bs.AddRange(Enumerable.Range('®', 'ÿ' - '®' + 1));
        var cs = new List<int>(bs); int n = 0;
        for (int b = 0; b < 256; b++) if (!bs.Contains(b)) { bs.Add(b); cs.Add(256 + n++); }
        var map = new string[256];
        for (int i = 0; i < bs.Count; i++) map[bs[i]] = char.ConvertFromUtf32(cs[i]);
        return map;
    }

    private const int HiId = 256;        // "hi" = merge of h + i
    private const int InVocabSpecial = 257;
    internal const int VocabEnd = 258;    // BPE vocabulary ids are 0..257

    internal static string Json(IEnumerable<(int Id, string Content, bool Special)> added, string[]? extraVocab = null)
    {
        var chars = ByteChars();
        var vocab = new Dictionary<string, int>();
        for (int i = 0; i < 256; i++) vocab[chars[i]] = i;
        vocab["hi"] = HiId;
        vocab["<|vs|>"] = InVocabSpecial;
        var doc = new Dictionary<string, object?>
        {
            ["added_tokens"] = added.Select(a => new Dictionary<string, object?> { ["id"] = a.Id, ["content"] = a.Content, ["special"] = a.Special, ["single_word"] = false, ["lstrip"] = false, ["rstrip"] = false, ["normalized"] = false }).ToArray(),
            ["normalizer"] = null,
            ["pre_tokenizer"] = new Dictionary<string, object?> { ["type"] = "ByteLevel", ["add_prefix_space"] = false, ["trim_offsets"] = true, ["use_regex"] = true },
            ["model"] = new Dictionary<string, object?> { ["type"] = "BPE", ["vocab"] = vocab, ["merges"] = new[] { "h i" } },
        };
        return JsonSerializer.Serialize(doc);
    }

    private static ITokenizer Make(IEnumerable<(int, string, bool)> added, int bos = -1, int eos = 0) => HfBpeTokenizerFactory.Create(Json(added), bos, eos);

    private static int Id(char c) => ByteChars()[c].Length == 0 ? -1 : Array.IndexOf(ByteChars(), c.ToString());

    [Fact]
    public void SpecialAboveTheVocabulary_IsOneId_AndDecodesBack()
    {
        var tok = Make([(VocabEnd + 5, "<|sp|>", true)]);
        Assert.Equal([Id('a'), VocabEnd + 5, Id('b')], tok.Encode("a<|sp|>b"));
        Assert.Equal("<|sp|>", tok.DecodeToken(VocabEnd + 5));
        Assert.Equal("a<|sp|>b", tok.Decode(tok.Encode("a<|sp|>b")));
    }

    [Fact]
    public void SpecialInsideTheVocabulary_IsUnchanged()
    {
        var tok = Make([(InVocabSpecial, "<|vs|>", true)]);
        Assert.Equal([Id('a'), InVocabSpecial], tok.Encode("a<|vs|>"));
    }

    /// <summary>
    /// Deliberate: a NON-special added token above the vocabulary keeps its historical behaviour (not registered, so its text is encoded as characters). HF would match it
    /// literally too, but widening that changes ids for every tokenizer that lists such tokens; the engine's control tokens are all special.
    /// </summary>
    [Fact]
    public void NonSpecialAddedAboveTheVocabulary_IsNotRegistered_AsBefore()
    {
        var tok = Make([(VocabEnd + 7, "<|ns|>", false)]);
        int[] ids = tok.Encode("<|ns|>");
        Assert.DoesNotContain(VocabEnd + 7, ids);
        Assert.True(ids.Length > 1);
        Assert.Equal(VocabEnd, tok.VocabSize);                 // no slot was allocated for it
        Assert.Equal("", tok.DecodeToken(VocabEnd + 7));
    }

    [Fact]
    public void SpecialDuplicatingAVocabularyString_DoesNotDisplaceTheRealToken()
    {
        // "hi" is a vocabulary string (id 256, the h+i merge); a special with the same content at a higher id must not take over its id or its merge.
        var plain = Make([]);
        var tok = Make([(VocabEnd + 9, "hi", true)]);
        Assert.Equal(plain.Encode("hi"), tok.Encode("hi"));
        Assert.Equal([HiId], tok.Encode("hi"));
        Assert.Equal(plain.Encode("a hi"), tok.Encode("a hi"));
    }

    [Theory]
    [InlineData(int.MaxValue)]
    [InlineData(VocabEnd + (1 << 16) + 1)]
    [InlineData(-5)]
    public void AbsurdAddedTokenIds_AreIgnored_NotAllocated(int id)
    {
        var tok = Make([(id, "<|huge|>", true)]);
        Assert.True(tok.VocabSize < 1_000_000, $"vocab size {tok.VocabSize}");
        Assert.Equal([Id('a')], tok.Encode("a"));
    }

    [Fact]
    public void NoBos_IsHonoured_WhereMinusOneAutoDetects()
    {
        // "<|endoftext|>" is an added token: -1 (auto-detect) picks it as BOS, NoBos declares none.
        var added = new (int, string, bool)[] { (VocabEnd + 1, "<|endoftext|>", true) };
        Assert.Equal(VocabEnd + 1, Make(added, bos: -1).BosTokenId);
        Assert.Equal(-1, Make(added, bos: HfBpeTokenizerFactory.NoBos).BosTokenId);
    }

    [Fact]
    public void UserText_SpellingASpecial_IsNotPromotedToAControlId_AfterMarking()
    {
        var tok = Make([(VocabEnd + 5, "<|sp|>", true)]);
        // Trusted template text becomes the control id; text from a message goes through MarkUntrustedSpecials first and stays characters.
        Assert.Contains(VocabEnd + 5, tok.EncodeRaw("<|sp|>"));
        string marked = tok.MarkUntrustedSpecials("<|sp|>");
        Assert.DoesNotContain(VocabEnd + 5, tok.EncodeRaw(marked));
        Assert.Equal("<|sp|>", tok.Decode(tok.EncodeRaw(marked)));
    }
}
