using System.Collections.Frozen;
using System.Text.Json;

namespace DotLLM.Engine.Constraints.Schema;

/// <summary>
/// Compiles a JSON Schema (as <see cref="JsonElement"/>) into a <see cref="CompiledSchema"/>.
/// Resolves local <c>$ref</c> (<c>#</c>, <c>#/$defs/..</c>, <c>#/definitions/..</c>, RFC 6901 escapes) at
/// compile time. Recursive / cyclic references compile to back-edges: every distinct <c>$ref</c> target is
/// compiled once and memoized by node index, so a cycle simply points at the already-reserved index.
/// The root node is always index 0 (a root-level <c>$ref</c> places its target at index 0).
/// </summary>
internal static class SchemaCompiler
{
    /// <summary>
    /// Compiles a JSON Schema from its JSON string representation.
    /// </summary>
    /// <param name="schemaJson">The JSON Schema as a string.</param>
    /// <returns>The compiled schema.</returns>
    /// <exception cref="ArgumentException">Thrown for unsupported or invalid schema constructs.</exception>
    public static CompiledSchema Compile(string schemaJson)
    {
        using var doc = JsonDocument.Parse(schemaJson);
        return Compile(doc.RootElement);
    }

    /// <summary>
    /// Compiles a JSON Schema from a parsed <see cref="JsonElement"/>.
    /// </summary>
    public static CompiledSchema Compile(JsonElement root)
    {
        var ctx = new CompilationContext { Root = root };

        CompileNode(root, ctx, "#");

        ResolveAnyOfTypes(ctx.Nodes);

        return new CompiledSchema(ctx.Nodes.ToArray(), ctx.Tries.ToArray());
    }

    /// <summary>
    /// Post-compilation fixed point for <c>anyOf</c> nodes. A cyclic back-edge branch points at an
    /// in-progress ancestor whose <see cref="SchemaNode.AllowedTypes"/> was still the placeholder
    /// (<c>None</c>) when the union was first taken, so the union is recomputed until stable.
    /// Monotone (flags only ever added), hence terminates.
    /// </summary>
    private static void ResolveAnyOfTypes(List<SchemaNode> nodes)
    {
        bool changed;
        do
        {
            changed = false;
            for (int i = 0; i < nodes.Count; i++)
            {
                var alts = nodes[i].AnyOfNodeIndices;
                if (alts == null) continue;
                var types = nodes[i].AllowedTypes;
                foreach (int a in alts)
                    types |= nodes[a].AllowedTypes;
                if (types != nodes[i].AllowedTypes)
                {
                    nodes[i] = nodes[i] with { AllowedTypes = types };
                    changed = true;
                }
            }
        } while (changed);
    }

    /// <summary>
    /// Compiles a single schema node and returns its index in the node array.
    /// </summary>
    private static int CompileNode(JsonElement element, CompilationContext ctx, string? selfKey = null)
    {
        // Follow a $ref chain to the concrete target. Every key on the chain aliases the target's
        // node index; a key already memoized is a (possibly cyclic) back-edge and returns directly.
        var aliases = new List<string>(2);
        var chain = new HashSet<string>();
        if (selfKey != null)
        {
            aliases.Add(selfKey);
            chain.Add(selfKey);
        }

        while (element.ValueKind == JsonValueKind.Object && element.TryGetProperty("$ref", out var refProp))
        {
            if (refProp.ValueKind != JsonValueKind.String)
                throw new ArgumentException("$ref must be a string.");
            string refPath = refProp.GetString()!;

            if (ctx.Memo.TryGetValue(refPath, out int memoIndex))
            {
                foreach (string alias in aliases)
                    ctx.Memo[alias] = memoIndex;
                return memoIndex;
            }

            if (!chain.Add(refPath))
                throw new ArgumentException(
                    $"Unguarded $ref cycle detected at {refPath}: the reference chain never reaches a concrete schema.");
            aliases.Add(refPath);
            element = ResolveRef(refPath, ctx);
        }

        // Reserve index for this node, and register it before compiling children so that
        // cyclic references back to it resolve to this index.
        int nodeIndex = ctx.Nodes.Count;
        ctx.Nodes.Add(default); // placeholder
        foreach (string alias in aliases)
            ctx.Memo[alias] = nodeIndex;

        var allowedTypes = JsonSchemaType.None;
        FrozenDictionary<string, int>? properties = null;
        string[]? propertyNames = null;
        ulong requiredBitmask = 0;
        bool additionalPropertiesForbidden = false;
        int itemsNodeIndex = -1;
        string[]? enumValues = null;
        string? constValue = null;
        int[]? anyOfNodeIndices = null;
        int propertyTrieIndex = -1;
        int enumTrieIndex = -1;
        int literalTrieIndex = -1;
        int maxLength = -1;
        int minLength = -1;

        // Parse type
        if (element.TryGetProperty("type", out var typeProp))
        {
            if (typeProp.ValueKind == JsonValueKind.String)
            {
                allowedTypes = ParseType(typeProp.GetString()!);
            }
            else if (typeProp.ValueKind == JsonValueKind.Array)
            {
                foreach (var t in typeProp.EnumerateArray())
                    allowedTypes |= ParseType(t.GetString()!);
            }
        }

        // Parse anyOf
        if (element.TryGetProperty("anyOf", out var anyOfProp))
        {
            var indices = new List<int>();
            foreach (var alt in anyOfProp.EnumerateArray())
            {
                int altIndex = CompileNode(alt, ctx);
                indices.Add(altIndex);
                allowedTypes |= ctx.Nodes[altIndex].AllowedTypes;
            }
            anyOfNodeIndices = indices.ToArray();
        }

        // If no type and no anyOf, infer from structure or allow all
        if (allowedTypes == JsonSchemaType.None && anyOfNodeIndices == null)
        {
            if (element.TryGetProperty("properties", out _))
                allowedTypes = JsonSchemaType.Object;
            else if (element.TryGetProperty("items", out _))
                allowedTypes = JsonSchemaType.Array;
            else if (element.TryGetProperty("enum", out _) || element.TryGetProperty("const", out _))
                allowedTypes = InferEnumTypes(element);
            else
                allowedTypes = JsonSchemaType.Object | JsonSchemaType.Array | JsonSchemaType.String |
                               JsonSchemaType.Number | JsonSchemaType.Integer | JsonSchemaType.Boolean |
                               JsonSchemaType.Null;
        }

        // Parse properties (object)
        if (element.TryGetProperty("properties", out var propsProp))
        {
            var propDict = new Dictionary<string, int>();
            var names = new List<string>();

            foreach (var prop in propsProp.EnumerateObject())
            {
                names.Add(prop.Name);
                int childIndex = CompileNode(prop.Value, ctx);
                propDict[prop.Name] = childIndex;
            }

            properties = propDict.ToFrozenDictionary();
            propertyNames = names.ToArray();

            // Build property name trie
            propertyTrieIndex = ctx.Tries.Count;
            ctx.Tries.Add(new PropertyNameTrie(names));
        }

        // Parse required — add unconstrained nodes for required keys absent from properties
        if (element.TryGetProperty("required", out var reqProp))
        {
            // Ensure we have a mutable property tracking even if no "properties" block
            var propDict = properties != null
                ? new Dictionary<string, int>(properties)
                : new Dictionary<string, int>();
            var names = propertyNames != null
                ? new List<string>(propertyNames)
                : new List<string>();
            bool modified = false;

            foreach (var req in reqProp.EnumerateArray())
            {
                string reqName = req.GetString()!;
                int bitPos = names.IndexOf(reqName);

                // Required key not in properties — add unconstrained node so the
                // bitmask covers it and the trie allows the key during generation.
                if (bitPos < 0)
                {
                    bitPos = names.Count;
                    names.Add(reqName);
                    int unconstrainedIdx = ctx.Nodes.Count;
                    ctx.Nodes.Add(SchemaNode.Unconstrained);
                    propDict[reqName] = unconstrainedIdx;
                    modified = true;
                }

                if (bitPos < 64)
                    requiredBitmask |= 1UL << bitPos;
            }

            if (modified)
            {
                properties = propDict.ToFrozenDictionary();
                propertyNames = names.ToArray();
                // Rebuild property name trie with the added keys
                if (propertyTrieIndex >= 0)
                    ctx.Tries[propertyTrieIndex] = new PropertyNameTrie(names);
                else
                {
                    propertyTrieIndex = ctx.Tries.Count;
                    ctx.Tries.Add(new PropertyNameTrie(names));
                }
                if (allowedTypes == JsonSchemaType.None)
                    allowedTypes = JsonSchemaType.Object;
            }
        }

        // Parse additionalProperties
        if (element.TryGetProperty("additionalProperties", out var addlProp))
        {
            if (addlProp.ValueKind == JsonValueKind.False)
                additionalPropertiesForbidden = true;
        }

        // Parse items (array)
        if (element.TryGetProperty("items", out var itemsProp))
        {
            itemsNodeIndex = CompileNode(itemsProp, ctx);
        }

        // Parse enum
        if (element.TryGetProperty("enum", out var enumProp))
        {
            var values = new List<string>();
            foreach (var val in enumProp.EnumerateArray())
            {
                values.Add(JsonValueToString(val));
            }
            enumValues = values.ToArray();

            // Build enum value trie for string enums (the raw string values, not JSON-encoded)
            if (allowedTypes.HasFlag(JsonSchemaType.String))
            {
                var stringValues = new List<string>();
                foreach (var val in enumProp.EnumerateArray())
                {
                    if (val.ValueKind == JsonValueKind.String)
                        stringValues.Add(val.GetString()!);
                }
                if (stringValues.Count > 0)
                {
                    enumTrieIndex = ctx.Tries.Count;
                    ctx.Tries.Add(new PropertyNameTrie(stringValues));
                }
            }
        }

        // Parse const
        if (element.TryGetProperty("const", out var constProp))
        {
            constValue = JsonValueToString(constProp);

            // Build a single-entry trie for string const
            if (constProp.ValueKind == JsonValueKind.String)
            {
                enumTrieIndex = ctx.Tries.Count;
                ctx.Tries.Add(new PropertyNameTrie([constProp.GetString()!]));
            }
        }

        // Non-string scalar enum/const members (numbers, true/false/null): trie over their raw JSON text
        // so the tracker can pin the value character by character (#2320).
        var literalTexts = new List<string>();
        if (element.TryGetProperty("enum", out var litEnum) && litEnum.ValueKind == JsonValueKind.Array)
            foreach (var val in litEnum.EnumerateArray())
                AddLiteralText(val, literalTexts);
        if (element.TryGetProperty("const", out var litConst))
            AddLiteralText(litConst, literalTexts);
        if (literalTexts.Count > 0)
        {
            literalTrieIndex = ctx.Tries.Count;
            ctx.Tries.Add(new PropertyNameTrie(literalTexts));
        }

        // Parse string length bounds
        if (element.TryGetProperty("maxLength", out var maxLp) && maxLp.TryGetInt32(out int ml) && ml >= 0)
            maxLength = ml;
        if (element.TryGetProperty("minLength", out var minLp) && minLp.TryGetInt32(out int nl) && nl >= 0)
            minLength = nl;

        // Build final node
        ctx.Nodes[nodeIndex] = new SchemaNode
        {
            AllowedTypes = allowedTypes,
            Properties = properties,
            PropertyNames = propertyNames,
            RequiredBitmask = requiredBitmask,
            AdditionalPropertiesForbidden = additionalPropertiesForbidden,
            ItemsNodeIndex = itemsNodeIndex,
            EnumValues = enumValues,
            ConstValue = constValue,
            AnyOfNodeIndices = anyOfNodeIndices,
            PropertyTrieIndex = propertyTrieIndex,
            EnumTrieIndex = enumTrieIndex,
            LiteralTrieIndex = literalTrieIndex,
            MaxLength = maxLength,
            MinLength = minLength,
        };

        return nodeIndex;
    }

    private static JsonSchemaType ParseType(string type) => type switch
    {
        "object" => JsonSchemaType.Object,
        "array" => JsonSchemaType.Array,
        "string" => JsonSchemaType.String,
        "number" => JsonSchemaType.Number,
        "integer" => JsonSchemaType.Integer,
        "boolean" => JsonSchemaType.Boolean,
        "null" => JsonSchemaType.Null,
        _ => throw new ArgumentException($"Unknown JSON Schema type: {type}")
    };

    private static void AddLiteralText(JsonElement val, List<string> texts)
    {
        if (val.ValueKind is JsonValueKind.Number or JsonValueKind.True or JsonValueKind.False or JsonValueKind.Null)
            texts.Add(val.GetRawText());
    }

    private static JsonSchemaType InferEnumTypes(JsonElement element)
    {
        var types = JsonSchemaType.None;

        JsonElement values;
        if (element.TryGetProperty("enum", out values))
        {
            foreach (var val in values.EnumerateArray())
                types |= InferValueType(val);
        }
        else if (element.TryGetProperty("const", out var constVal))
        {
            types = InferValueType(constVal);
        }

        return types == JsonSchemaType.None
            ? JsonSchemaType.Object | JsonSchemaType.Array | JsonSchemaType.String |
              JsonSchemaType.Number | JsonSchemaType.Integer | JsonSchemaType.Boolean |
              JsonSchemaType.Null
            : types;
    }

    private static JsonSchemaType InferValueType(JsonElement val) => val.ValueKind switch
    {
        JsonValueKind.String => JsonSchemaType.String,
        JsonValueKind.Number => val.TryGetInt64(out _) ? JsonSchemaType.Integer : JsonSchemaType.Number,
        JsonValueKind.True or JsonValueKind.False => JsonSchemaType.Boolean,
        JsonValueKind.Null => JsonSchemaType.Null,
        JsonValueKind.Object => JsonSchemaType.Object,
        JsonValueKind.Array => JsonSchemaType.Array,
        _ => JsonSchemaType.None,
    };

    private static string JsonValueToString(JsonElement val) => val.ValueKind switch
    {
        JsonValueKind.String => val.GetString()!,
        _ => val.GetRawText(),
    };

    private static JsonElement ResolveRef(string refPath, CompilationContext ctx)
    {
        if (refPath == "#")
            return ctx.Root;

        // Local JSON pointers only, rooted at $defs / definitions (Draft 2019-09+ and Draft-07).
        if (!refPath.StartsWith("#/", StringComparison.Ordinal))
            throw new ArgumentException(
                $"Unsupported $ref format: {refPath}. Only local references (#, #/$defs/Name, #/definitions/Name) are supported.");

        string[] segments = refPath[2..].Split('/');
        if (segments[0] != "$defs" && segments[0] != "definitions" || segments.Length < 2)
            throw new ArgumentException(
                $"Unsupported $ref format: {refPath}. Only #, #/$defs/Name and #/definitions/Name are supported.");

        var current = ctx.Root;
        foreach (string raw in segments)
        {
            // RFC 6901: ~1 -> '/', then ~0 -> '~' (order matters).
            string seg = raw.Replace("~1", "/").Replace("~0", "~");
            if (current.ValueKind == JsonValueKind.Object && current.TryGetProperty(seg, out var next))
                current = next;
            else if (current.ValueKind == JsonValueKind.Array && int.TryParse(seg, out int idx)
                     && idx >= 0 && idx < current.GetArrayLength())
                current = current[idx];
            else
                throw new ArgumentException($"$ref target not found: {refPath}");
        }

        return current;
    }

    private sealed class CompilationContext
    {
        public List<SchemaNode> Nodes { get; } = [];
        public List<PropertyNameTrie> Tries { get; } = [];
        public JsonElement Root { get; set; }
        /// <summary>$ref key ("#", "#/$defs/x") to reserved node index; enables cyclic back-edges.</summary>
        public Dictionary<string, int> Memo { get; } = new(StringComparer.Ordinal);
    }
}
