using DotLLM.Engine.Constraints.Schema;
using Xunit;

namespace DotLLM.Tests.Unit.Engine.Constraints.Schema;

/// <summary>Recursive / cyclic <c>$ref</c> compilation (#2316).</summary>
public class SchemaCompilerRecursionTests
{
    [Fact]
    public void RootHashRef_PointsBackAtIndexZero()
    {
        var schema = SchemaCompiler.Compile("""
            { "type": "object",
              "properties": { "left": { "$ref": "#" }, "right": { "$ref": "#" }, "op": { "type": "string" } },
              "required": ["op"], "additionalProperties": false }
            """);
        var root = schema.Nodes[0];
        Assert.Equal(0, root.Properties!["left"]);
        Assert.Equal(0, root.Properties["right"]);
        Assert.True(root.AdditionalPropertiesForbidden);
        Assert.All(schema.Nodes, n => Assert.NotEqual(JsonSchemaType.None, n.AllowedTypes));
    }

    [Fact]
    public void RootRef_ToCyclicDefs_PlacesTargetAtIndexZero()
    {
        var schema = SchemaCompiler.Compile("""
            { "$defs": { "node": { "type": "object",
                "properties": { "op": { "type": "string", "enum": ["and","or","atom"] },
                                "args": { "type": "array", "items": { "$ref": "#/$defs/node" } } },
                "required": ["op"], "additionalProperties": false } },
              "$ref": "#/$defs/node" }
            """);
        var root = schema.Nodes[0];
        Assert.True(root.AllowedTypes.HasFlag(JsonSchemaType.Object));
        Assert.NotNull(root.Properties);
        int args = root.Properties!["args"];
        Assert.Equal(0, schema.Nodes[args].ItemsNodeIndex);
    }

    [Fact]
    public void Draft07Definitions_Cyclic_Compiles()
    {
        var schema = SchemaCompiler.Compile("""
            { "definitions": { "n": { "type": "object", "properties": { "next": { "$ref": "#/definitions/n" } } } },
              "$ref": "#/definitions/n" }
            """);
        Assert.Equal(0, schema.Nodes[0].Properties!["next"]);
    }

    [Fact]
    public void Rfc6901Escapes_AreUnescaped()
    {
        var schema = SchemaCompiler.Compile("""
            { "$defs": { "a/b~c": { "type": "object", "properties": { "x": { "$ref": "#/$defs/a~1b~0c" } } } },
              "$ref": "#/$defs/a~1b~0c" }
            """);
        Assert.Equal(0, schema.Nodes[0].Properties!["x"]);
    }

    [Fact]
    public void Rfc6901Escapes_TildeOneIsLiteral_NotSlash()
    {
        // Name is literally "~1": pointer "~01". Unescaping ~0 before ~1 would turn it into "/".
        var schema = SchemaCompiler.Compile("""
            { "$defs": { "~1": { "type": "object", "properties": { "x": { "$ref": "#/$defs/~01" } } },
                         "/": { "type": "string" } },
              "$ref": "#/$defs/~01" }
            """);
        Assert.Equal(0, schema.Nodes[0].Properties!["x"]);
    }

    [Fact]
    public void MutuallyRecursiveDefs_Compile()
    {
        var schema = SchemaCompiler.Compile("""
            { "$defs": {
                "A": { "type": "object", "properties": { "b": { "$ref": "#/$defs/B" } } },
                "B": { "type": "object", "properties": { "a": { "$ref": "#/$defs/A" } } } },
              "$ref": "#/$defs/A" }
            """);
        int b = schema.Nodes[0].Properties!["b"];
        Assert.NotEqual(0, b);
        Assert.Equal(0, schema.Nodes[b].Properties!["a"]);
    }

    [Fact]
    public void CyclicAnyOf_PropagatesAllowedTypes_ViaFixedPoint()
    {
        // expr = anyOf[ integer, object{ l: expr } ]; the back-edge l -> expr is reached while expr's
        // own AllowedTypes is still the placeholder, so only the post-pass makes it correct.
        var schema = SchemaCompiler.Compile("""
            { "$defs": { "expr": { "anyOf": [
                  { "type": "integer" },
                  { "type": "object", "properties": { "l": { "$ref": "#/$defs/expr" } } } ] } },
              "$ref": "#/$defs/expr" }
            """);
        var types = schema.Nodes[0].AllowedTypes;
        Assert.True(types.HasFlag(JsonSchemaType.Integer));
        Assert.True(types.HasFlag(JsonSchemaType.Object));
        int lIdx = schema.Nodes[schema.Nodes[0].AnyOfNodeIndices![1]].Properties!["l"];
        Assert.Equal(0, lIdx);
        Assert.Equal(types, schema.Nodes[lIdx].AllowedTypes);
    }

    [Fact]
    public void AnyOfOfAnyOf_BackEdgeInner_PropagatesTypesTransitively()
    {
        // outer anyOf -> [ inner anyOf -> [ back-edge to outer, string ], integer ]
        var schema = SchemaCompiler.Compile("""
            { "$defs": { "o": { "anyOf": [
                  { "anyOf": [ { "$ref": "#/$defs/o" }, { "type": "string" } ] },
                  { "type": "boolean" } ] } },
              "$ref": "#/$defs/o" }
            """);
        var expected = JsonSchemaType.String | JsonSchemaType.Boolean;
        Assert.Equal(expected, schema.Nodes[0].AllowedTypes);
        Assert.Equal(expected, schema.Nodes[schema.Nodes[0].AnyOfNodeIndices![0]].AllowedTypes);
    }

    [Theory]
    [InlineData("""{ "$ref": "#" }""")]
    [InlineData("""{ "$defs": { "a": { "$ref": "#/$defs/b" }, "b": { "$ref": "#/$defs/a" } }, "$ref": "#/$defs/a" }""")]
    [InlineData("""{ "type": "object", "properties": { "x": { "$ref": "#/$defs/a" } }, "$defs": { "a": { "$ref": "#/$defs/b" }, "b": { "$ref": "#/$defs/a" } } }""")]
    [InlineData("""{ "$defs": { "a": { "$ref": "#/$defs/a" } }, "$ref": "#/$defs/a" }""")]
    public void UnguardedCycle_Throws(string json)
        => Assert.Throws<ArgumentException>(() => SchemaCompiler.Compile(json));

    [Theory]
    [InlineData("""{ "type": "object", "properties": { "x": { "$ref": "#/$defs/missing" } } }""")]
    [InlineData("""{ "type": "object", "properties": { "x": { "$ref": "#/definitions/missing" } } }""")]
    [InlineData("""{ "type": "object", "properties": { "x": { "$ref": "https://example.com/s.json" } } }""")]
    [InlineData("""{ "type": "object", "properties": { "x": { "$ref": "other.json#/$defs/a" } } }""")]
    [InlineData("""{ "type": "object", "properties": { "x": { "$ref": "#/properties/y" } } }""")]
    [InlineData("""{ "type": "object", "properties": { "x": { "$ref": 5 } } }""")]
    public void DanglingOrExternalRef_Throws(string json)
        => Assert.Throws<ArgumentException>(() => SchemaCompiler.Compile(json));
}
