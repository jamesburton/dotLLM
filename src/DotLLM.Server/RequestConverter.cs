using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Engine;
using DotLLM.Server.Models;
using DotLLM.Tokenizers;

namespace DotLLM.Server;

/// <summary>
/// Converts between OpenAI-compatible DTOs and dotLLM engine types.
/// </summary>
public static class RequestConverter
{
    /// <summary>
    /// Converts chat message DTOs to engine ChatMessage records.
    /// </summary>
    public static ChatMessage[] ToMessages(ChatMessageDto[] dtos)
    {
        var result = new ChatMessage[dtos.Length];
        for (int i = 0; i < dtos.Length; i++)
        {
            var d = dtos[i];
            ToolCall[]? toolCalls = null;
            if (d.ToolCalls is { Length: > 0 })
            {
                toolCalls = new ToolCall[d.ToolCalls.Length];
                for (int j = 0; j < d.ToolCalls.Length; j++)
                {
                    var tc = d.ToolCalls[j];
                    toolCalls[j] = new ToolCall(tc.Id, tc.Function.Name, tc.Function.Arguments);
                }
            }

            result[i] = new ChatMessage
            {
                Role = d.Role,
                Content = d.Content?.Text ?? "",
                ContentParts = d.Content?.Parts is { } cp && cp.Any(x => x.Type == "image_url")
                    ? cp.Select(x => new ChatContentPart { Type = x.Type, Text = x.Text, ImageUrl = x.ImageUrl }).ToArray() : null,                ToolCalls = toolCalls,
                ToolCallId = d.ToolCallId,
                ReasoningContent = d.ReasoningContent ?? d.Reasoning,
            };
        }
        return result;
    }

    /// <summary>The <c>image_url</c> URLs of all messages, in prompt order (one per rendered image placeholder).</summary>
    public static List<string> ImageUrls(ChatMessageDto[] dtos)
    {
        var urls = new List<string>();
        foreach (var d in dtos)
            if (d.Content?.Parts is not null) urls.AddRange(d.Content.ImageUrls);
        return urls;
    }

    /// <summary>
    /// Converts tool definition DTOs to engine ToolDefinition records.
    /// </summary>
    public static ToolDefinition[]? ToTools(ToolDefinitionDto[]? dtos)
    {
        if (dtos is null) return null;
        var result = new ToolDefinition[dtos.Length];
        for (int i = 0; i < dtos.Length; i++)
        {
            var d = dtos[i];
            result[i] = new ToolDefinition(
                d.Function.Name,
                d.Function.Description ?? "",
                d.Function.Parameters?.GetRawText() ?? "{}") { Strict = d.Function.Strict };
        }
        return result;
    }

    /// <summary>
    /// Builds <see cref="InferenceOptions"/> from a chat completion request.
    /// </summary>
    public static InferenceOptions ToInferenceOptions(ChatCompletionRequest request,
        IReadOnlyList<string> stopSequences, SamplingDefaults defaults, ThreadingConfig threading)
    {
        var allStops = new List<string>(stopSequences);
        AddRequestStopSequences(allStops, request.Stop);
        if (defaults.StopSequences is { Count: > 0 } profileStops) allStops.AddRange(profileStops.Where(x => !allStops.Contains(x)));

        var options = new InferenceOptions
        {
            Temperature = request.Temperature ?? defaults.Temperature,
            TopK = request.TopK ?? defaults.TopK,
            TopP = request.TopP ?? defaults.TopP,
            MinP = request.MinP ?? defaults.MinP,
            RepetitionPenalty = request.RepetitionPenalty ?? defaults.RepetitionPenalty,
            FrequencyPenalty = request.FrequencyPenalty ?? 0f,
            PresencePenalty = request.PresencePenalty ?? 0f,
            LogitBias = ParseLogitBias(request.LogitBias),
            TopNSigma = request.TopNSigma ?? -1f,
            IgnoreEos = request.IgnoreEos ?? false,
            MinTokens = request.MinTokens ?? 0,
            MaxTokens = request.EffectiveMaxTokens ?? defaults.MaxTokens,
            Seed = request.Seed ?? defaults.Seed,
            StopSequences = allStops,
            ResponseFormat = ParseResponseFormat(request.ResponseFormat),
            Logprobs = request.Logprobs ?? false,
            TopLogprobs = Math.Clamp(request.TopLogprobs ?? 0, 0, 20),
            Threading = threading,
        };
        return ApplyDryOverrides(options, request.DryMultiplier, request.DryBase,
            request.DryAllowedLength, request.DryPenaltyLastN, request.DrySequenceBreakers);
    }

    /// <summary>
    /// Builds <see cref="InferenceOptions"/> from a raw completion request.
    /// </summary>
    public static InferenceOptions ToInferenceOptions(CompletionRequest request,
        SamplingDefaults defaults, ThreadingConfig threading)
    {
        var stops = new List<string>();
        AddRequestStopSequences(stops, request.Stop);
        if (defaults.StopSequences is { Count: > 0 } profileStops) stops.AddRange(profileStops.Where(x => !stops.Contains(x)));

        var options = new InferenceOptions
        {
            Temperature = request.Temperature ?? defaults.Temperature,
            TopK = request.TopK ?? defaults.TopK,
            TopP = request.TopP ?? defaults.TopP,
            MinP = request.MinP ?? defaults.MinP,
            RepetitionPenalty = request.RepetitionPenalty ?? defaults.RepetitionPenalty,
            FrequencyPenalty = request.FrequencyPenalty ?? 0f,
            PresencePenalty = request.PresencePenalty ?? 0f,
            LogitBias = ParseLogitBias(request.LogitBias),
            TopNSigma = request.TopNSigma ?? -1f,
            IgnoreEos = request.IgnoreEos ?? false,
            MinTokens = request.MinTokens ?? 0,
            MaxTokens = request.MaxTokens ?? defaults.MaxTokens,
            Seed = request.Seed ?? defaults.Seed,
            StopSequences = stops,
            ResponseFormat = ParseResponseFormat(request.ResponseFormat),
            Logprobs = request.Logprobs ?? false,
            TopLogprobs = Math.Clamp(request.TopLogprobs ?? 0, 0, 20),
            Threading = threading,
        };
        return ApplyDryOverrides(options, request.DryMultiplier, request.DryBase,
            request.DryAllowedLength, request.DryPenaltyLastN, request.DrySequenceBreakers);
    }

    /// <summary>
    /// Applies request-level DRY overrides on top of the <see cref="InferenceOptions"/> defaults
    /// (<see cref="InferenceOptions.DryBase"/>=1.75, <see cref="InferenceOptions.DryAllowedLength"/>=2,
    /// etc.) — every field is optional per request, absent fields keep the default.
    /// </summary>
    private static InferenceOptions ApplyDryOverrides(InferenceOptions options,
        float? dryMultiplier, float? dryBase, int? dryAllowedLength, int? dryPenaltyLastN,
        string[]? drySequenceBreakers)
    {
        if (dryMultiplier is null && dryBase is null && dryAllowedLength is null
            && dryPenaltyLastN is null && drySequenceBreakers is null)
            return options;

        return options with
        {
            DryMultiplier = dryMultiplier ?? options.DryMultiplier,
            DryBase = dryBase ?? options.DryBase,
            DryAllowedLength = dryAllowedLength ?? options.DryAllowedLength,
            DryPenaltyLastN = dryPenaltyLastN ?? options.DryPenaltyLastN,
            DrySequenceBreakers = drySequenceBreakers ?? options.DrySequenceBreakers,
        };
    }

    /// <summary>
    /// Parses the OpenAI-compatible <c>logit_bias</c> map (string token-id keys) into a
    /// token-id-keyed dictionary. Non-numeric keys are skipped. Returns null when empty/absent.
    /// </summary>
    public static IReadOnlyDictionary<int, float>? ParseLogitBias(Dictionary<string, float>? logitBias)
    {
        if (logitBias is null || logitBias.Count == 0)
            return null;

        var result = new Dictionary<int, float>(logitBias.Count);
        foreach (var (key, value) in logitBias)
        {
            if (int.TryParse(key, out int tokenId))
                result[tokenId] = value;
        }
        return result.Count > 0 ? result : null;
    }

    /// <summary>
    /// Parses the tool_choice JSON element into a <see cref="ToolChoice"/> record.
    /// </summary>
    public static ToolChoice ParseToolChoice(JsonElement? element)
    {
        if (element is null || element.Value.ValueKind == JsonValueKind.Undefined)
            return new ToolChoice.Auto();

        if (element.Value.ValueKind == JsonValueKind.String)
        {
            return element.Value.GetString() switch
            {
                "none" => new ToolChoice.None(),
                "required" => new ToolChoice.Required(),
                _ => new ToolChoice.Auto(),
            };
        }

        if (element.Value.ValueKind == JsonValueKind.Object &&
            element.Value.TryGetProperty("function", out var funcProp) &&
            funcProp.TryGetProperty("name", out var nameProp))
        {
            return new ToolChoice.Function(nameProp.GetString()!);
        }

        return new ToolChoice.Auto();
    }

    /// <summary>
    /// Parses the response_format JSON element into a <see cref="ResponseFormat"/> record.
    /// </summary>
    public static ResponseFormat? ParseResponseFormat(JsonElement? element)
    {
        if (element is null || element.Value.ValueKind != JsonValueKind.Object)
            return null;

        if (!element.Value.TryGetProperty("type", out var typeProp))
            return null;

        return typeProp.GetString() switch
        {
            "json_object" => new ResponseFormat.JsonObject(),
            "json_schema" when element.Value.TryGetProperty("json_schema", out var schemaProp) =>
                new ResponseFormat.JsonSchema
                {
                    Schema = schemaProp.TryGetProperty("schema", out var s)
                        ? s.GetRawText()
                        : schemaProp.GetRawText(),
                    Name = schemaProp.TryGetProperty("name", out var n) ? n.GetString() : null,
                },
            // Extensions for classifier-style callers (vLLM guided_regex / guided_choice analogues). The output is
            // exactly the matched text (no JSON quoting), and generation stops as soon as it is complete.
            "regex" when element.Value.TryGetProperty("pattern", out var patternProp)
                         && patternProp.ValueKind == JsonValueKind.String =>
                new ResponseFormat.Regex { Pattern = patternProp.GetString()! },
            "choice" when element.Value.TryGetProperty("choices", out var choicesProp)
                          && choicesProp.ValueKind == JsonValueKind.Array && choicesProp.GetArrayLength() > 0 =>
                new ResponseFormat.Regex { Pattern = BuildChoicePattern(choicesProp) },
            _ => null,
        };
    }

    /// <summary>Compiles <c>["A","B"]</c> to the alternation <c>(A|B)</c>, escaping regex metacharacters in each choice.</summary>
    internal static string BuildChoicePattern(JsonElement choices)
    {
        var alternatives = new List<string>();
        foreach (JsonElement c in choices.EnumerateArray())
        {
            string? text = c.ValueKind == JsonValueKind.String ? c.GetString() : c.GetRawText();
            if (string.IsNullOrEmpty(text))
                continue;
            alternatives.Add(EscapeRegexLiteral(text));
        }
        return "(" + string.Join("|", alternatives) + ")";
    }

    private const string RegexMetaCharacters = @"\.^$|?*+()[]{}";

    private static string EscapeRegexLiteral(string text)
    {
        var sb = new System.Text.StringBuilder(text.Length + 4);
        foreach (char ch in text)
        {
            if (RegexMetaCharacters.IndexOf(ch) >= 0)
                sb.Append('\\');
            sb.Append(ch);
        }
        return sb.ToString();
    }

    /// <summary>
    /// Converts a <see cref="FinishReason"/> to the OpenAI-compatible string.
    /// </summary>
    public static string ToFinishReasonString(FinishReason reason) => reason switch
    {
        FinishReason.Stop => "stop",
        FinishReason.Length => "length",
        FinishReason.ToolCalls => "tool_calls",
        _ => "stop",
    };

    /// <summary>
    /// Converts engine <see cref="ToolCall"/> records to DTOs.
    /// </summary>
    public static ToolCallDto[] ToToolCallDtos(ToolCall[] toolCalls)
    {
        var result = new ToolCallDto[toolCalls.Length];
        for (int i = 0; i < toolCalls.Length; i++)
        {
            var tc = toolCalls[i];
            result[i] = new ToolCallDto
            {
                Id = tc.Id,
                Function = new ToolCallFunctionDto
                {
                    Name = tc.FunctionName,
                    Arguments = tc.Arguments,
                }
            };
        }
        return result;
    }

    /// <summary>
    /// Converts engine tool calls to streaming deltas with distinct, zero-based indexes.
    /// </summary>
    public static StreamingToolCallDto[] ToStreamingToolCallDtos(ToolCall[] toolCalls, int indexOffset = 0)
    {
        var calls = ToToolCallDtos(toolCalls);
        var result = new StreamingToolCallDto[calls.Length];
        for (int i = 0; i < calls.Length; i++)
        {
            result[i] = new StreamingToolCallDto
            {
                Index = i + indexOffset,
                Id = calls[i].Id,
                Function = new StreamingToolCallFunctionDto { Name = calls[i].Function.Name, Arguments = calls[i].Function.Arguments },
            };
        }
        return result;
    }

    /// <summary>
    /// Generates a unique request ID in the OpenAI format.
    /// </summary>
    public static string GenerateRequestId() => $"chatcmpl-{Guid.NewGuid():N}";

    /// <summary>
    /// Converts a single engine <see cref="TokenLogprobInfo"/> to a DTO for one streaming token.
    /// </summary>
    public static LogprobsDto ToLogprobsDto(TokenLogprobInfo info)
    {
        return new LogprobsDto
        {
            Content = [ToTokenLogprobDto(info)]
        };
    }

    /// <summary>
    /// Converts an array of engine <see cref="TokenLogprobInfo"/> to a DTO for a non-streaming response.
    /// </summary>
    public static LogprobsDto ToLogprobsDto(TokenLogprobInfo[] infos)
    {
        var content = new TokenLogprobDto[infos.Length];
        for (int i = 0; i < infos.Length; i++)
            content[i] = ToTokenLogprobDto(infos[i]);
        return new LogprobsDto { Content = content };
    }

    private static TokenLogprobDto ToTokenLogprobDto(TokenLogprobInfo info)
    {
        TopLogprobDto[] topLogprobs;
        if (info.TopLogprobs is { Length: > 0 })
        {
            topLogprobs = new TopLogprobDto[info.TopLogprobs.Length];
            for (int i = 0; i < info.TopLogprobs.Length; i++)
            {
                var t = info.TopLogprobs[i];
                topLogprobs[i] = new TopLogprobDto
                {
                    Token = t.Token,
                    Logprob = t.Logprob,
                    Bytes = t.Bytes,
                };
            }
        }
        else
        {
            topLogprobs = [];
        }

        return new TokenLogprobDto
        {
            Token = info.Token,
            Logprob = info.Logprob,
            Bytes = info.Bytes,
            TopLogprobs = topLogprobs,
        };
    }

    private static void AddRequestStopSequences(List<string> target, JsonElement? stopElement)
    {
        if (stopElement is null || stopElement.Value.ValueKind == JsonValueKind.Undefined)
            return;

        if (stopElement.Value.ValueKind == JsonValueKind.String)
        {
            string? s = stopElement.Value.GetString();
            if (!string.IsNullOrEmpty(s))
                target.Add(s);
        }
        else if (stopElement.Value.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in stopElement.Value.EnumerateArray())
            {
                string? s = item.GetString();
                if (!string.IsNullOrEmpty(s))
                    target.Add(s);
            }
        }
    }
}
