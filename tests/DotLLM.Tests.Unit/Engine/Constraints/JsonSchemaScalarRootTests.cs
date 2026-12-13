using System.Text;
using System.Text.Json;
using DotLLM.Engine.Constraints;
using DotLLM.Tokenizers;
using Xunit;

namespace DotLLM.Tests.Unit.Engine.Constraints;

/// <summary>
/// #2320: a root schema that is a bare scalar used to produce an empty token mask at step 0
/// (the JSON parser only accepted '{' / '[' at the root). These tests drive the real token masks
/// to completion — pick an allowed token, advance, repeat until EOS is chosen — and validate the
/// produced document, so an empty mask, a stall, or an invalid result all fail.
/// </summary>
public class JsonSchemaScalarRootTests
{
    /// <summary>Printable-ASCII character tokens, a few multi-char tokens, then EOS.</summary>
    private sealed class AsciiTokenizer : ITokenizer
    {
        private static readonly string[] Tokens = Build();
        private static string[] Build()
        {
            var t = new List<string>();
            for (char c = ' '; c <= '~'; c++) t.Add(c.ToString());
            t.AddRange(["true", "false", "null", "123", "-45", "\"ab", "ab\"", "<eos>"]);
            return t.ToArray();
        }

        public int VocabSize => Tokens.Length;
        public int BosTokenId => 0;
        public int EosTokenId => Tokens.Length - 1;
        public string DecodeToken(int tokenId) => Tokens[tokenId];
        public int[] Encode(string text) => throw new NotSupportedException();
        public string Decode(ReadOnlySpan<int> tokenIds) => throw new NotSupportedException();
        public string Decode(ReadOnlySpan<int> tokenIds, bool stripBosSpace) => throw new NotSupportedException();
        public int CountTokens(string text) => throw new NotSupportedException();
    }

    private static readonly AsciiTokenizer Tok = new();

    /// <summary>
    /// Drives the constraint to completion with a seeded random choice among the allowed tokens
    /// (EOS taken with probability 1/3 once allowed). Fails on an empty mask or a stall.
    /// </summary>
    private static string Generate(string schema, int seed)
    {
        var constraint = new JsonSchemaConstraint(Tok, schema);
        var rng = new Random(seed);
        var sb = new StringBuilder();
        for (int step = 0; step < 200; step++)
        {
            var mask = constraint.GetAllowedTokens();
            var allowed = new List<int>();
            for (int id = 0; id < Tok.VocabSize; id++)
                if (mask.IsAllowed(id)) allowed.Add(id);

            Assert.True(allowed.Count > 0, $"empty token mask at step {step} after \"{sb}\" (schema {schema})");

            bool eosAllowed = mask.IsAllowed(Tok.EosTokenId);
            Assert.Equal(constraint.IsComplete(), eosAllowed);
            if (eosAllowed && (rng.Next(3) == 0 || allowed.Count == 1))
                return sb.ToString();

            var nonEos = allowed.Where(i => i != Tok.EosTokenId).ToList();
            int quote = nonEos.FindIndex(i => Tok.DecodeToken(i) == "\"");
            if (quote >= 0 && rng.Next(4) == 0)
            {
                // Bias toward closing a string so free-text roots terminate quickly.
                sb.Append('"');
                constraint.Advance(nonEos[quote]);
                continue;
            }
            Assert.True(nonEos.Count > 0, $"only EOS allowed but constraint not complete after \"{sb}\"");
            int pick = nonEos[rng.Next(nonEos.Count)];
            sb.Append(Tok.DecodeToken(pick));
            constraint.Advance(pick);
        }
        Assert.Fail($"did not terminate within 200 steps for schema {schema}: \"{sb}\"");
        return "";
    }

    private static IEnumerable<string> GenerateMany(string schema)
    {
        for (int seed = 0; seed < 40; seed++)
            yield return Generate(schema, seed);
    }

    [Fact]
    public void Scalar_Step0_MaskIsNonEmpty()
    {
        foreach (var schema in new[]
        {
            """{"type":"integer"}""", """{"type":"number"}""", """{"type":"string"}""",
            """{"type":"boolean"}""", """{"type":"null"}""", """{"enum":["a","b"]}""", """{"const":"x"}""",
        })
        {
            var mask = new JsonSchemaConstraint(Tok, schema).GetAllowedTokens();
            bool any = false;
            for (int i = 0; i < Tok.VocabSize; i++) any |= mask.IsAllowed(i);
            Assert.True(any, $"empty mask for {schema}");
            Assert.False(mask.IsAllowed(Tok.EosTokenId), "EOS must not be allowed before any value");
        }
    }

    [Fact]
    public void IntegerRoot_GeneratesIntegers()
    {
        foreach (var text in GenerateMany("""{"type":"integer"}"""))
        {
            using var doc = JsonDocument.Parse(text);
            Assert.Equal(JsonValueKind.Number, doc.RootElement.ValueKind);
            Assert.True(doc.RootElement.TryGetInt64(out _) && !text.Contains('.') && !text.Contains('e') && !text.Contains('E'),
                $"not an integer: {text}");
        }
    }

    [Fact]
    public void NumberRoot_GeneratesNumbers()
    {
        foreach (var text in GenerateMany("""{"type":"number"}"""))
        {
            using var doc = JsonDocument.Parse(text);
            Assert.Equal(JsonValueKind.Number, doc.RootElement.ValueKind);
        }
    }

    [Fact]
    public void StringRoot_GeneratesStrings()
    {
        foreach (var text in GenerateMany("""{"type":"string"}"""))
        {
            using var doc = JsonDocument.Parse(text);
            Assert.Equal(JsonValueKind.String, doc.RootElement.ValueKind);
        }
    }

    [Fact]
    public void StringRoot_MaxLength_IsEnforced()
    {
        foreach (var text in GenerateMany("""{"type":"string","maxLength":2,"minLength":1}"""))
        {
            using var doc = JsonDocument.Parse(text);
            int len = doc.RootElement.GetString()!.Length;
            Assert.InRange(len, 1, 2);
        }
    }

    [Fact]
    public void BooleanRoot_GeneratesBooleans()
    {
        var seen = new HashSet<string>();
        foreach (var text in GenerateMany("""{"type":"boolean"}"""))
        {
            using var doc = JsonDocument.Parse(text);
            Assert.True(doc.RootElement.ValueKind is JsonValueKind.True or JsonValueKind.False, text);
            seen.Add(text);
        }
        Assert.Equal(2, seen.Count);
    }

    [Fact]
    public void NullRoot_GeneratesNull()
    {
        foreach (var text in GenerateMany("""{"type":"null"}"""))
            Assert.Equal("null", text);
    }

    [Fact]
    public void StringEnumRoot_GeneratesOneOfTheMembers()
    {
        var seen = new HashSet<string>();
        foreach (var text in GenerateMany("""{"enum":["red","green","blue"]}"""))
        {
            using var doc = JsonDocument.Parse(text);
            Assert.Contains(doc.RootElement.GetString(), new[] { "red", "green", "blue" });
            seen.Add(text);
        }
        Assert.True(seen.Count >= 2, "enum generation should vary across seeds");
    }

    [Fact]
    public void StringConstRoot_GeneratesTheConstant()
    {
        foreach (var text in GenerateMany("""{"const":"hello"}"""))
            Assert.Equal("\"hello\"", text);
    }

    [Fact]
    public void NonStringEnumRoot_GeneratesOneOfTheMembers()
    {
        foreach (var text in GenerateMany("""{"enum":[1,25,true,null]}"""))
            Assert.Contains(text, new[] { "1", "25", "true", "null" });
    }

    [Fact]
    public void NonStringConstRoot_GeneratesTheConstant()
    {
        foreach (var text in GenerateMany("""{"const":42}"""))
            Assert.Equal("42", text);
        foreach (var text in GenerateMany("""{"const":false}"""))
            Assert.Equal("false", text);
        foreach (var text in GenerateMany("""{"const":null}"""))
            Assert.Equal("null", text);
    }

    [Fact]
    public void NestedNonStringEnumAndConst_ArePinned()
    {
        const string schema = """
            {"type":"object","properties":{"a":{"const":42},"b":{"enum":[1,25,true,null]}},
             "required":["a","b"],"additionalProperties":false}
            """;
        foreach (var text in GenerateMany(schema))
        {
            using var doc = JsonDocument.Parse(text);
            Assert.Equal(42, doc.RootElement.GetProperty("a").GetInt32());
            Assert.Contains(doc.RootElement.GetProperty("b").GetRawText(), new[] { "1", "25", "true", "null" });
        }
    }

    [Fact]
    public void TypeArrayRoot_GeneratesAnAllowedKind()
    {
        foreach (var text in GenerateMany("""{"type":["string","null"]}"""))
        {
            using var doc = JsonDocument.Parse(text);
            Assert.True(doc.RootElement.ValueKind is JsonValueKind.String or JsonValueKind.Null, text);
        }
    }

    [Fact]
    public void AnyOfScalarRoot_GeneratesAnAllowedKind()
    {
        foreach (var text in GenerateMany("""{"anyOf":[{"type":"integer"},{"type":"boolean"}]}"""))
        {
            using var doc = JsonDocument.Parse(text);
            Assert.True(doc.RootElement.ValueKind is JsonValueKind.Number or JsonValueKind.True or JsonValueKind.False, text);
            if (doc.RootElement.ValueKind == JsonValueKind.Number)
                Assert.True(doc.RootElement.TryGetInt64(out _) && !text.Contains('.'), text);
        }
    }

    [Fact]
    public void UntypedRoot_AllowsEveryValueKindAtStart()
    {
        var mask = new JsonSchemaConstraint(Tok, "{}").GetAllowedTokens();
        foreach (var t in new[] { "{", "[", "\"", "true", "false", "null", "123", "-45" })
            Assert.True(mask.IsAllowed(Array.IndexOf(Enumerable.Range(0, Tok.VocabSize).Select(Tok.DecodeToken).ToArray(), t)), t);
    }

    [Fact]
    public void ObjectAndArrayRoots_StillWork()
    {
        foreach (var text in GenerateMany("""{"type":"array","items":{"type":"integer"}}"""))
        {
            using var doc = JsonDocument.Parse(text);
            Assert.Equal(JsonValueKind.Array, doc.RootElement.ValueKind);
        }
    }

    [Fact]
    public void ScalarRoot_ResetAndClone_RestartCleanly()
    {
        var c = new JsonSchemaConstraint(Tok, """{"type":"integer"}""");
        c.Advance(Array.IndexOf(Enumerable.Range(0, Tok.VocabSize).Select(Tok.DecodeToken).ToArray(), "123"));
        Assert.True(c.IsComplete());
        var clone = c.Clone();
        c.Reset();
        Assert.False(c.IsComplete());
        Assert.True(clone.IsComplete());
        Assert.True(c.GetAllowedTokens().IsAllowed(Array.IndexOf(Enumerable.Range(0, Tok.VocabSize).Select(Tok.DecodeToken).ToArray(), "123")));
    }

    [Fact]
    public void JsonModeConstraint_StillRejectsScalarRoot()
    {
        var mask = new JsonConstraint(Tok).GetAllowedTokens();
        Assert.False(mask.IsAllowed(Array.IndexOf(Enumerable.Range(0, Tok.VocabSize).Select(Tok.DecodeToken).ToArray(), "true")));
        Assert.True(mask.IsAllowed(Array.IndexOf(Enumerable.Range(0, Tok.VocabSize).Select(Tok.DecodeToken).ToArray(), "{")));
    }
}
