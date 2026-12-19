namespace DotLLM.Tokenizers;

/// <summary>
/// Defines a tool/function that the model can call.
/// </summary>
/// <param name="Name">Function name.</param>
/// <param name="Description">Human-readable description of what the function does.</param>
/// <param name="ParametersSchema">JSON Schema describing the function parameters.</param>
public record ToolDefinition(string Name, string Description, string ParametersSchema)
{
    /// <summary>
    /// OpenAI function-level <c>strict</c> flag, or null when the client did not send one. Exposed to chat templates as
    /// <c>tool.function.strict</c> only when set, so templates that never mention it (and requests that omit it) render unchanged;
    /// templates with a generic extra-keys loop (Nemotron-3 family: <c>&lt;strict&gt;True&lt;/strict&gt;</c>) see what HF renders.
    /// </summary>
    public bool? Strict { get; init; }
}
