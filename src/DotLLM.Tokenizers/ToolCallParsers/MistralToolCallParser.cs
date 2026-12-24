namespace DotLLM.Tokenizers.ToolCallParsers;

/// <summary>
/// Parses tool calls from Mistral Instruct format.
/// Supports two variants:
/// <list type="bullet">
/// <item>v3: <c>[TOOL_CALLS]funcname[ARGS]{json}</c></item>
/// <item>Legacy: <c>[TOOL_CALLS][{json array}]</c></item>
/// </list>
/// </summary>
public sealed class MistralToolCallParser : IToolCallParser
{
    private const string Marker = "[TOOL_CALLS]";
    private const string ArgsMarker = "[ARGS]";

    /// <inheritdoc/>
    public ToolCall[]? TryParse(string generatedText)
    {
        int markerIndex = generatedText.IndexOf(Marker, StringComparison.Ordinal);
        if (markerIndex < 0)
            return null;

        string afterMarker = generatedText[(markerIndex + Marker.Length)..].Trim();

        // v3 format: [TOOL_CALLS]funcname[ARGS]{json}, repeated once per call for parallel calls
        // ([TOOL_CALLS]a[ARGS]{..}[TOOL_CALLS]b[ARGS]{..}: Mistral 5 Nano's template, #2466).
        if (afterMarker.Contains(ArgsMarker, StringComparison.Ordinal))
        {
            var calls = new List<ToolCall>();
            string rest = afterMarker;
            while (true)
            {
                int argsIndex = rest.IndexOf(ArgsMarker, StringComparison.Ordinal);
                if (argsIndex < 0) break;
                string funcName = rest[..argsIndex].Trim();
                string argsJson = rest[(argsIndex + ArgsMarker.Length)..].TrimStart();
                int next = argsJson.IndexOf(Marker, StringComparison.Ordinal);
                // Extract balanced JSON for arguments; a non-object argument runs to the next marker.
                string balanced = argsJson.Length > 0 && argsJson[0] == '{'
                    ? ExtractFirstBalancedBraces(argsJson) ?? (next >= 0 ? argsJson[..next] : argsJson)
                    : (next >= 0 ? argsJson[..next] : argsJson);
                calls.Add(new ToolCall($"call_{calls.Count}", funcName, balanced.Trim()));
                int after = argsJson.IndexOf(Marker, balanced.Length, StringComparison.Ordinal);
                if (after < 0) break;
                rest = argsJson[(after + Marker.Length)..].TrimStart();
            }
            return calls.ToArray();
        }

        // Legacy format: [TOOL_CALLS][{json array}] or {json object}
        return ToolCallJsonHelper.ExtractAndParse(afterMarker, "call");
    }

    /// <inheritdoc/>
    public IReadOnlyList<string> StartMarkers { get; } = [Marker];

    /// <inheritdoc/>
    public bool IsToolCallStart(string text)
        => text.Contains(Marker, StringComparison.Ordinal);

    private static string? ExtractFirstBalancedBraces(string text)
    {
        int depth = 0;
        bool inString = false;
        bool escaped = false;

        for (int i = 0; i < text.Length; i++)
        {
            char c = text[i];
            if (escaped) { escaped = false; continue; }
            if (c == '\\' && inString) { escaped = true; continue; }
            if (c == '"') { inString = !inString; continue; }
            if (inString) continue;
            if (c == '{') depth++;
            else if (c == '}' && --depth == 0)
                return text[..(i + 1)];
        }
        return null;
    }
}
