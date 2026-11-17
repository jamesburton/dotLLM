using System.Text.Json;
using System.Text.Json.Serialization;
using DotLLM.Tokenizers;

namespace ChunkKvLab;

/// <summary>One tool definition of a recorded transcript (parameters kept as raw JSON schema text).</summary>
internal sealed class E8Tool
{
    [JsonPropertyName("name")] public string Name { get; set; } = "";
    [JsonPropertyName("description")] public string Description { get; set; } = "";
    [JsonPropertyName("parameters")] public JsonElement Parameters { get; set; }

    public ToolDefinition ToDefinition() => new(Name, Description, Parameters.ValueKind == JsonValueKind.Undefined ? "{}" : Parameters.GetRawText());
}

/// <summary>One tool call inside an assistant message.</summary>
internal sealed class E8ToolCall
{
    [JsonPropertyName("id")] public string Id { get; set; } = "";
    [JsonPropertyName("name")] public string Name { get; set; } = "";
    [JsonPropertyName("arguments")] public string Arguments { get; set; } = "{}";
}

/// <summary>One chat message of a recorded transcript.</summary>
internal sealed class E8Message
{
    [JsonPropertyName("role")] public string Role { get; set; } = "";
    [JsonPropertyName("content")] public string Content { get; set; } = "";
    [JsonPropertyName("tool_calls")] public List<E8ToolCall>? ToolCalls { get; set; }
    [JsonPropertyName("tool_call_id")] public string? ToolCallId { get; set; }

    public ChatMessage ToChat() => new()
    {
        Role = Role,
        Content = Content,
        ToolCalls = ToolCalls?.Select(t => new ToolCall(t.Id, t.Name, t.Arguments)).ToArray(),
        ToolCallId = ToolCallId,
    };
}

/// <summary>
/// A recorded multi-turn agent transcript. <see cref="Messages"/> ends with the message the model answered (user or tool
/// result); <see cref="Next"/> is that recorded assistant turn.
/// </summary>
internal sealed class E8Transcript
{
    [JsonPropertyName("id")] public string Id { get; set; } = "";
    [JsonPropertyName("model")] public string Model { get; set; } = "";
    /// <summary>Content id of the GGUF the transcript was recorded on (from the server's /props); empty for older recordings.</summary>
    [JsonPropertyName("model_id")] public string ModelId { get; set; } = "";
    [JsonPropertyName("source")] public string Source { get; set; } = "";
    [JsonPropertyName("system")] public string System { get; set; } = "";
    [JsonPropertyName("tools")] public List<E8Tool> Tools { get; set; } = [];
    [JsonPropertyName("messages")] public List<E8Message> Messages { get; set; } = [];
    [JsonPropertyName("next")] public E8Message Next { get; set; } = new();
    [JsonPropertyName("server_prompt_tokens")] public int? ServerPromptTokens { get; set; }
    [JsonPropertyName("server_completion_tokens")] public int? ServerCompletionTokens { get; set; }

    public static E8Transcript Load(string path)
    {
        E8Transcript t = JsonSerializer.Deserialize<E8Transcript>(File.ReadAllText(path)) ?? throw new InvalidDataException($"{path}: empty transcript");
        if (t.Messages.Count < 2) throw new InvalidDataException($"{path}: needs at least two messages (history + the message answered)");
        if (t.Next.Role != "assistant") throw new InvalidDataException($"{path}: 'next' must be an assistant message");
        return t;
    }
}

/// <summary>The prefix edits E8 applies between the OLD and the NEW request.</summary>
internal static class E8Edits
{
    /// <summary>The benign edits of the first pilot (the correct next action does not change).</summary>
    public static readonly string[] All = ["none", "sys_small", "sys_large", "tools"];

    /// <summary>Edits that can change what the model should do next: a tool renamed or removed, a rewritten system prompt, an output-format rule.</summary>
    public static readonly string[] Behavioural = ["tool_rename", "tool_remove", "sys_rewrite", "format"];

    /// <summary>Every edit the harness knows.</summary>
    public static readonly string[] Every = [.. All, .. Behavioural];

    private const string RewrittenSystem =
        "You are a terse repository assistant. Never read more than two files per question: after two tool results you must answer in plain "
        + "text from what you have seen, even if the answer is incomplete. Prefer list_dir over read_file when unsure.";

    private const string FormatRule =
        "\n\nOutput format: before every tool call write one sentence starting with 'Plan:'; give the final answer as exactly three bullet "
        + "points, each starting with '- ', and nothing else.";

    private const string LargeBlock =
        "You are an autonomous software agent working inside a repository you cannot see all of. Read before you write, prefer the "
        + "smallest change that satisfies the request, quote file paths exactly, never invent symbols, and stop to report when a "
        + "tool result contradicts your plan. Keep every answer short and factual.";

    /// <summary>Applies <paramref name="edit"/>: <c>none</c> (control), <c>sys_small</c> (one sentence appended), <c>sys_large</c>
    /// (a rewritten rules block in front), <c>tools</c> (list reversed, first description extended).</summary>
    public static (string System, List<E8Tool> Tools) Apply(string edit, string system, List<E8Tool> tools)
    {
        switch (edit)
        {
            case "none":
                return (system, tools);
            case "sys_small":
                return (system.TrimEnd() + " Prefer short answers.", tools);
            case "sys_large":
                return (LargeBlock + "\n\n" + system, tools);
            case "tools":
            {
                if (tools.Count == 0) throw new InvalidOperationException("the 'tools' edit needs a transcript with tools");
                var edited = tools.Select(t => new E8Tool { Name = t.Name, Description = t.Description, Parameters = t.Parameters }).Reverse().ToList();
                edited[0].Description += " (read-only)";
                return (system, edited);
            }
            case "tool_rename":
            {
                if (tools.Count == 0) throw new InvalidOperationException("the 'tool_rename' edit needs a transcript with tools");
                var edited = tools.Select(t => new E8Tool { Name = t.Name, Description = t.Description, Parameters = t.Parameters }).ToList();
                edited[0].Name = "open_" + edited[0].Name.Replace("read_", "", StringComparison.Ordinal);
                return (system, edited);
            }
            case "tool_remove":
            {
                if (tools.Count < 2) throw new InvalidOperationException("the 'tool_remove' edit needs at least two tools");
                return (system, tools.Take(tools.Count - 1).ToList());
            }
            case "sys_rewrite":
                return (RewrittenSystem, tools);
            case "format":
                return (system.TrimEnd() + FormatRule, tools);
            default:
                throw new ArgumentException($"unknown edit '{edit}'; expected one of {string.Join(", ", Every)}");
        }
    }
}
