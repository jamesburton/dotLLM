using DotLLM.Core.Constraints;
using DotLLM.Engine.Constraints;
using DotLLM.Engine.Constraints.Schema;
using DotLLM.Tokenizers;
using Xunit;

namespace DotLLM.Tests.Unit.Engine.Constraints;

/// <summary>End-to-end decoding behaviour for recursive / cyclic schemas (#2316).</summary>
public class RecursiveSchemaConstraintTests
{
    /// <summary>One token per printable ASCII char (id = c - 32), then EOS.</summary>
    private sealed class CharTokenizer : ITokenizer
    {
        public int VocabSize => 96;
        public int BosTokenId => 0;
        public int EosTokenId => 95;
        public string DecodeToken(int id) => id is >= 0 and < 95 ? ((char)(id + 32)).ToString() : "";
        public int[] Encode(string text) => throw new NotSupportedException();
        public string Decode(ReadOnlySpan<int> tokenIds) => throw new NotSupportedException();
        public string Decode(ReadOnlySpan<int> tokenIds, bool stripBosSpace) => throw new NotSupportedException();
        public int CountTokens(string text) => throw new NotSupportedException();
    }

    private const string RootRefSchema = """
        { "type": "object",
          "properties": {
            "op": { "type": "string", "enum": ["add", "mul", "lit"] },
            "value": { "type": "number" },
            "left": { "$ref": "#" },
            "right": { "$ref": "#" } },
          "required": ["op"], "additionalProperties": false }
        """;

    private const string DefsSchema = """
        { "$defs": { "node": { "type": "object",
            "properties": {
              "op": { "type": "string", "enum": ["and", "or", "atom"] },
              "args": { "type": "array", "items": { "$ref": "#/$defs/node" } } },
            "required": ["op"], "additionalProperties": false } },
          "$ref": "#/$defs/node" }
        """;

    private static JsonSchemaConstraint Make(string schema) => new(new CharTokenizer(), schema);

    private static int Tok(char c) => c - 32;

    private static bool Allowed(JsonSchemaConstraint c, char ch) => c.GetAllowedTokens().IsAllowed(Tok(ch));

    private static void Feed(JsonSchemaConstraint c, string text, bool requireAllowed = true)
    {
        foreach (char ch in text)
        {
            if (requireAllowed)
                Assert.True(Allowed(c, ch), $"'{ch}' should be allowed while feeding \"{text}\"");
            c.Advance(Tok(ch));
        }
    }

    [Fact]
    public void RootRef_EnforcesKeysEnumAndRequired_AtDepthTwo()
    {
        var c = Make(RootRefSchema);
        Feed(c, "{\"left\":{\"right\":{\"");
        Assert.True(Allowed(c, 'o'), "'op' key must be reachable at depth 2");
        Assert.True(Allowed(c, 'l'));
        Assert.True(Allowed(c, 'v'));
        Assert.False(Allowed(c, 'z'), "unknown key must be rejected at depth 2");
        Assert.False(Allowed(c, 'x'));

        Feed(c, "op\":\"");
        Assert.True(Allowed(c, 'm'));
        Assert.False(Allowed(c, 'q'), "enum value outside {add,mul,lit} rejected at depth 2");
    }

    [Fact]
    public void RootRef_RequiredKey_BlocksEmptyObject_AtDepthTwo()
    {
        var c = Make(RootRefSchema);
        Feed(c, "{\"left\":{\"left\":{");
        Assert.False(Allowed(c, '}'), "required 'op' => cannot close an empty nested object");
        Feed(c, "\"op\":\"lit\"");
        Assert.True(Allowed(c, '}'));
    }

    [Fact]
    public void RootRef_FullDocument_Completes()
    {
        var c = Make(RootRefSchema);
        Feed(c, "{\"op\":\"add\",\"left\":{\"op\":\"lit\",\"value\":1},\"right\":{\"op\":\"mul\",\"left\":{\"op\":\"lit\"},\"right\":{\"op\":\"lit\"}}}");
        Assert.True(c.IsComplete());
        Assert.True(c.GetAllowedTokens().IsAllowed(95), "EOS allowed once complete");
    }

    [Fact]
    public void RootRef_Reset_RestoresCleanInitialState()
    {
        var c = Make(RootRefSchema);
        Feed(c, "{\"left\":{\"right\":{\"op\":\"lit\"");
        c.Reset();
        Assert.True(Allowed(c, '{'));
        Assert.False(Allowed(c, '['));
        Assert.False(Allowed(c, '"'));
        Feed(c, "{\"");
        Assert.True(Allowed(c, 'o'));
        Assert.False(Allowed(c, 'z'));
        c.Reset();
        Feed(c, "{\"op\":\"lit\"}");
        Assert.True(c.IsComplete());
    }

    [Fact]
    public void RootDefsRef_EnforcesAtDepthTwo_AndReset()
    {
        var c = Make(DefsSchema);
        Feed(c, "{\"op\":\"and\",\"args\":[{\"op\":\"or\",\"args\":[{\"");
        Assert.True(Allowed(c, 'o'));
        Assert.False(Allowed(c, 'z'));
        Feed(c, "op\":\"");
        Assert.True(Allowed(c, 'a'));
        Assert.False(Allowed(c, 'm'), "'mul' is not in this enum");

        c.Reset();
        Feed(c, "{\"op\":\"and\",\"args\":[{\"op\":\"atom\"},{\"op\":\"or\",\"args\":[{\"op\":\"atom\"}]}]}");
        Assert.True(c.IsComplete());
    }

    [Fact]
    public void Draft07Definitions_WithEscapedPointer_Decodes()
    {
        var c = Make("""
            { "definitions": { "a/b~c": { "type": "object",
                "properties": { "k": { "type": "string", "enum": ["yes"] }, "next": { "$ref": "#/definitions/a~1b~0c" } },
                "additionalProperties": false } },
              "$ref": "#/definitions/a~1b~0c" }
            """);
        Feed(c, "{\"next\":{\"next\":{\"");
        Assert.True(Allowed(c, 'k'));
        Assert.False(Allowed(c, 'z'));
        Feed(c, "k\":\"");
        Assert.True(Allowed(c, 'y'));
        Assert.False(Allowed(c, 'n'));
    }

    [Fact]
    public void CyclicAnyOf_AdvertisesObjectAndBoolean_AtBackEdge()
    {
        var c = Make("""
            { "$defs": { "expr": { "anyOf": [
                  { "type": "boolean" },
                  { "type": "object", "properties": { "l": { "$ref": "#/$defs/expr" } }, "additionalProperties": false } ] } },
              "$ref": "#/$defs/expr" }
            """);
        Assert.True(Allowed(c, '{'));
        Assert.False(Allowed(c, '"'));
        // At the back-edge (value of "l") the anyOf node's types must again be object|boolean.
        Feed(c, "{\"l\":");
        Assert.True(Allowed(c, '{'), "back-edge value may be an object");
        Assert.True(Allowed(c, 't'), "back-edge value may be a boolean");
        Assert.False(Allowed(c, '"'));
        Assert.False(Allowed(c, '['));
        Feed(c, "true}");
        Assert.True(c.IsComplete());
    }

    // ── MaxDepth ────────────────────────────────────────────────────────

    private const string NestedArrays = """{ "type": "array", "items": { "$ref": "#" } }""";

    [Fact]
    public void MaxDepth_MasksOpenBracket_AtLimit_ButAllowsClose()
    {
        var c = Make(NestedArrays);
        for (int i = 0; i < 63; i++) Feed(c, "[");
        Assert.True(Allowed(c, '['), "depth 63 -> 64 still allowed");
        Feed(c, "[");
        Assert.False(Allowed(c, '['), "at MaxDepth no further '[' may open");
        Assert.False(Allowed(c, '{'));
        Assert.True(Allowed(c, ']'), "closing remains legal");
        Feed(c, "]],");
        Assert.True(Allowed(c, '['), "after unwinding, nesting is legal again (no desync)");
        Feed(c, "[]");
        Feed(c, new string(']', 62));
        Assert.True(c.IsComplete());
    }

    [Fact]
    public void MaxDepth_TrackerRejectsOpen_Directly()
    {
        var schema = SchemaCompiler.Compile(NestedArrays);
        var parser = new JsonCharParser();
        var tracker = new SchemaTracker(schema);
        for (int i = 0; i < 64; i++)
        {
            Assert.True(tracker.IsCharAllowedBySchema('[', in parser), $"depth {i}");
            var pre = parser;
            Assert.True(parser.TryAdvance('['));
            tracker.OnCharAdvanced('[', in parser, in pre);
        }
        Assert.False(tracker.IsCharAllowedBySchema('[', in parser));
    }

    [Fact]
    public void MaxDepth_MaskCache_DoesNotLeakAcrossDepths()
    {
        // Same parser state / node / emitted bits at depth 3 and depth 64: only the depth-cap bit in
        // SchemaStateKey tells them apart. Build the capped mask first, then the shallow one (and back).
        var c = Make(NestedArrays);
        for (int i = 0; i < 64; i++) Feed(c, "[");
        Assert.False(Allowed(c, '['));      // caches the at-cap mask
        c.Reset();
        for (int i = 0; i < 3; i++) Feed(c, "[");
        Assert.True(Allowed(c, '['), "shallow state must not be served the at-cap mask");   // caches shallow mask
        c.Reset();
        for (int i = 0; i < 64; i++) Feed(c, "[", requireAllowed: false);
        Assert.False(Allowed(c, '['), "at-cap state must not be served the shallow mask");
    }

    [Fact]
    public void MaxDepth_MaskCache_DoesNotLeakAcrossDepths_WhenForked()
    {
        // anyOf of two array alternatives keeps two live branches, so the composite (hashed)
        // key path is used; it must also separate the depth-cap state from a shallow one.
        var c = Make("""
            { "anyOf": [ { "type": "array", "items": { "$ref": "#" } },
                         { "type": "array", "items": { "$ref": "#" }, "maxItems": 9 } ] }
            """);
        for (int i = 0; i < 64; i++) Feed(c, "[");
        Assert.False(Allowed(c, '['));
        c.Reset();
        for (int i = 0; i < 3; i++) Feed(c, "[");
        Assert.True(Allowed(c, '['), "shallow forked state must not be served the at-cap mask");
    }
}
