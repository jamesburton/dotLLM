using System.Text.Json;
using System.Text.Json.Serialization;

namespace DotLLM.Server.Models;

/// <summary>
/// OpenAI-compatible chat completion request.
/// </summary>
public sealed record ChatCompletionRequest
{
    [JsonPropertyName("messages")]
    public required ChatMessageDto[] Messages { get; init; }

    [JsonPropertyName("model")]
    public string? Model { get; init; }

    [JsonPropertyName("temperature")]
    public float? Temperature { get; init; }

    [JsonPropertyName("top_p")]
    public float? TopP { get; init; }

    [JsonPropertyName("max_tokens")]
    public int? MaxTokens { get; init; }

    /// <summary>OpenAI's current name for <see cref="MaxTokens"/> (#1036); the OpenAI SDKs send only this one.</summary>
    [JsonPropertyName("max_completion_tokens")]
    public int? MaxCompletionTokens { get; init; }

    /// <summary>The request's output cap: <c>max_completion_tokens</c> when present, else <c>max_tokens</c>; null = the server default.</summary>
    [JsonIgnore]
    public int? EffectiveMaxTokens => MaxCompletionTokens ?? MaxTokens;

    [JsonPropertyName("stream")]
    public bool Stream { get; init; }

    /// <summary>
    /// Streaming options (#450). Today only <c>include_usage</c> is meaningful: it asks for a
    /// final usage-only chunk, which SDKs rely on for token accounting over a stream.
    /// </summary>
    [JsonPropertyName("stream_options")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public StreamOptionsDto? StreamOptions { get; init; }

    /// <summary>
    /// True when this request asked for the final <c>choices: []</c> usage chunk.
    /// </summary>
    [JsonIgnore]
    public bool WantsUsageChunk => StreamOptions?.IncludeUsage == true;

    /// <summary>
    /// When <c>false</c>, the assistant may emit at most one tool call per turn (#450). Null =
    /// OpenAI's default, i.e. parallel calls are allowed. The model is not constrained during
    /// decode, so this is enforced on the response.
    /// </summary>
    [JsonPropertyName("parallel_tool_calls")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? ParallelToolCalls { get; init; }

    /// <summary>
    /// End-user identifier for abuse tracking. Accepted and ignored — this server has no
    /// per-end-user concept, and a client that always sends it must not get a 400 (#450).
    /// </summary>
    [JsonPropertyName("user")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? User { get; init; }

    /// <summary>
    /// Whether to persist the completion for OpenAI's dashboard. Accepted and ignored — nothing
    /// is stored server-side here (#450).
    /// </summary>
    [JsonPropertyName("store")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? Store { get; init; }

    /// <summary>
    /// Latency tier hint. Accepted and ignored — there is one tier (#450).
    /// </summary>
    [JsonPropertyName("service_tier")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ServiceTier { get; init; }

    /// <summary>
    /// Reasoning-effort hint (#767). Passed to the chat template as <c>reasoning_effort</c>, so a
    /// template that understands it (Qwen3.x: <c>low</c>/<c>medium</c>/<c>xhigh</c>) honours it and one
    /// that rejects the value yields a 400. <c>none</c> is OpenAI's "do not reason" and maps to
    /// <c>enable_thinking=false</c> unless that was given explicitly. Templates with no such variable ignore it.
    /// </summary>
    [JsonPropertyName("reasoning_effort")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasoningEffort { get; init; }

    /// <summary>
    /// Turns the model's thinking on or off by setting the template's <c>enable_thinking</c> variable
    /// (vLLM / llama.cpp convention; Qwen3.x, Bonsai, GLM). Null = the template's default. Equivalent to
    /// <c>chat_template_kwargs.enable_thinking</c>, which it overrides.
    /// </summary>
    [JsonPropertyName("enable_thinking")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? EnableThinking { get; init; }

    /// <summary>
    /// Thinking budget in tokens (#1292, llama.cpp's per-request name): -1 unlimited, 0 end thinking at once, N &gt; 0 at
    /// most N thinking tokens, then the budget message and the close tag are forced. Null = the server's
    /// <c>--reasoning-budget</c>. <c>reasoning_budget_tokens</c> is accepted as an alias.
    /// </summary>
    [JsonPropertyName("thinking_budget_tokens")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? ThinkingBudgetTokens { get; init; }

    /// <summary>Alias of <see cref="ThinkingBudgetTokens"/> (the sampling-layer name llama.cpp forwards).</summary>
    [JsonPropertyName("reasoning_budget_tokens")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? ReasoningBudgetTokens { get; init; }

    /// <summary>
    /// Text forced before the close tag when the thinking budget runs out (#1292). Null = the server's
    /// <c>--reasoning-budget-message</c>.
    /// </summary>
    [JsonPropertyName("reasoning_budget_message")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasoningBudgetMessage { get; init; }

    /// <summary>
    /// Arbitrary extra variables for the chat template's Jinja context (vLLM / llama.cpp
    /// <c>chat_template_kwargs</c>), e.g. <c>{"enable_thinking": false, "preserve_thinking": true}</c>.
    /// They cannot replace <c>messages</c>, <c>tools</c>, <c>add_generation_prompt</c>, <c>bos_token</c>
    /// or <c>eos_token</c>.
    /// </summary>
    [JsonPropertyName("chat_template_kwargs")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public Dictionary<string, JsonElement>? ChatTemplateKwargs { get; init; }

    /// <summary>
    /// Per-request override of the server's <c>--reasoning-format</c>: <c>none</c>, <c>auto</c> or
    /// <c>deepseek</c> (#767). Null = the server setting.
    /// </summary>
    [JsonPropertyName("reasoning_format")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasoningFormat { get; init; }

    /// <summary>
    /// Opaque client key/value tags. Accepted and ignored (#450).
    /// </summary>
    [JsonPropertyName("metadata")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public JsonElement? Metadata { get; init; }

    [JsonPropertyName("stop")]
    public JsonElement? Stop { get; init; }

    [JsonPropertyName("tools")]
    public ToolDefinitionDto[]? Tools { get; init; }

    [JsonPropertyName("tool_choice")]
    public JsonElement? ToolChoice { get; init; }

    [JsonPropertyName("response_format")]
    public JsonElement? ResponseFormat { get; init; }

    [JsonPropertyName("seed")]
    public int? Seed { get; init; }

    [JsonPropertyName("frequency_penalty")]
    public float? FrequencyPenalty { get; init; }

    [JsonPropertyName("presence_penalty")]
    public float? PresencePenalty { get; init; }

    [JsonPropertyName("repetition_penalty")]
    public float? RepetitionPenalty { get; init; }

    [JsonPropertyName("top_k")]
    public int? TopK { get; init; }

    [JsonPropertyName("min_p")]
    public float? MinP { get; init; }

    /// <summary>
    /// Per-token additive logit bias (OpenAI API compatible): a map from token id (as a string key)
    /// to a bias value applied before sampling. Typical range is -100..100.
    /// </summary>
    [JsonPropertyName("logit_bias")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public Dictionary<string, float>? LogitBias { get; init; }

    /// <summary>llama.cpp <c>ignore_eos</c> (#1345): never stop on an end-of-generation token; run to <c>max_tokens</c> or a stop string.</summary>
    [JsonPropertyName("ignore_eos")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public bool? IgnoreEos { get; init; }

    /// <summary>vLLM/llama.cpp <c>min_tokens</c> (#1345): suppress end-of-generation tokens until this many tokens are generated.</summary>
    [JsonPropertyName("min_tokens")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public int? MinTokens { get; init; }

    /// <summary>Top-nσ sampling threshold (llama.cpp <c>--top-nsigma</c>). Negative = disabled.</summary>
    [JsonPropertyName("top_n_sigma")]
    public float? TopNSigma { get; init; }

    /// <summary>DRY repetition penalty multiplier. 0/absent = disabled.</summary>
    [JsonPropertyName("dry_multiplier")]
    public float? DryMultiplier { get; init; }

    /// <summary>DRY exponential base for the match-length penalty curve.</summary>
    [JsonPropertyName("dry_base")]
    public float? DryBase { get; init; }

    /// <summary>Minimum matched n-gram length before DRY starts penalizing.</summary>
    [JsonPropertyName("dry_allowed_length")]
    public int? DryAllowedLength { get; init; }

    /// <summary>Number of recent tokens considered for DRY matching. 0 = full history.</summary>
    [JsonPropertyName("dry_penalty_last_n")]
    public int? DryPenaltyLastN { get; init; }

    /// <summary>Token strings that reset DRY n-gram matching.</summary>
    [JsonPropertyName("dry_sequence_breakers")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string[]? DrySequenceBreakers { get; init; }

    [JsonPropertyName("logprobs")]
    public bool? Logprobs { get; init; }

    [JsonPropertyName("top_logprobs")]
    public int? TopLogprobs { get; init; }

    /// <summary>
    /// Number of choices to generate. Nullable rather than <c>= 1</c>: source-generated
    /// deserialization drops an initializer on a type with a <c>required</c> member (#462), so
    /// the old form arrived as <b>0</b>. Resolve the default through <see cref="ChoiceCount"/>,
    /// never by reading <c>N</c> directly.
    /// </summary>
    /// <remarks><c>n</c> is currently accepted and ignored — see #460.</remarks>
    [JsonPropertyName("n")]
    public int? N { get; init; }

    /// <summary>The effective number of choices: <see cref="N"/> when given, else 1.</summary>
    [JsonIgnore]
    public int ChoiceCount => N ?? 1;

    /// <summary>
    /// Optional LoRA adapter name (must already be registered with the server's
    /// <c>LoraAdapterRegistry</c>). When null/empty, the request runs against
    /// the base model with no adapter delta. Phase 4c additive field — does not
    /// alter behaviour for existing requests.
    /// </summary>
    [JsonPropertyName("lora_adapter")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? LoraAdapter { get; init; }

    /// <summary>
    /// Optional named prefix id registered via <c>POST /v1/prompt-cache/{id}</c>.
    /// When supplied the engine ensures the named prefix is honoured for this
    /// request (best-effort hint — the trie still does longest-prefix matching).
    /// </summary>
    [JsonPropertyName("prefix_id")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? PrefixId { get; init; }

    /// <summary>
    /// Optional diffusion-decode overrides. Honoured only when the loaded model
    /// is a diffusion model (its <c>ModelConfig.DiffusionConfig</c> is non-null);
    /// ignored entirely on the autoregressive path. When null, the model's
    /// verified <c>DiffusionConfig</c> defaults are used unchanged.
    /// </summary>
    [JsonPropertyName("diffusion")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public DiffusionOptionsDto? Diffusion { get; init; }

    /// <summary>
    /// Idle-unload duration in seconds for the target model (#369, ollama parity). Null = use the
    /// server-wide default. 0 = unload immediately after this request. Negative = never
    /// auto-unload. Combine with <see cref="Model"/> to route to (and keep resident) a specific
    /// model when the server has more than one loaded.
    /// </summary>
    [JsonPropertyName("keep_alive")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public double? KeepAlive { get; init; }

    /// <summary>
    /// The <c>chunk_cache</c> annotation manifest (chunk-level K/V reuse convention, <c>docs/CHUNK_CACHE.md</c>), kept
    /// raw. Read only with <c>--chunk-cache</c> on (<c>ChunkAnnotationParser</c>); otherwise ignored like any unknown
    /// field, so a body with or without it behaves the same.
    /// </summary>
    [JsonPropertyName("chunk_cache")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public JsonElement? ChunkCache { get; init; }
}

/// <summary>
/// OpenAI <c>stream_options</c> (#450). Shared by the chat and raw-completion requests.
/// </summary>
public sealed record StreamOptionsDto
{
    /// <summary>
    /// When true, the stream emits one extra chunk before <c>[DONE]</c> carrying <c>usage</c>
    /// and an empty <c>choices</c> array. SDKs use it to report token counts for a stream.
    /// </summary>
    [JsonPropertyName("include_usage")]
    public bool IncludeUsage { get; init; }
}

/// <summary>
/// Per-request diffusion-decode overrides (additive — only consulted on the
/// diffusion path). Every field is nullable; a null field falls back to the
/// model's <c>DiffusionConfig</c> default. <c>max_tokens</c> still maps to the
/// overall target length; these tune the canvas/schedule shape.
/// </summary>
public sealed record DiffusionOptionsDto
{
    /// <summary>Override the per-canvas length (<c>DiffusionConfig.CanvasLength</c>).</summary>
    [JsonPropertyName("canvas_length")]
    public int? CanvasLength { get; init; }

    /// <summary>Override the max denoise steps per canvas (<c>DiffusionConfig.MaxDenoisingSteps</c>).</summary>
    [JsonPropertyName("max_denoising_steps")]
    public int? MaxDenoisingSteps { get; init; }

    /// <summary>Override the upper bound of the linear temperature schedule (<c>t_max</c>).</summary>
    [JsonPropertyName("temperature_max")]
    public float? TemperatureMax { get; init; }

    /// <summary>Override the lower bound of the linear temperature schedule (<c>t_min</c>).</summary>
    [JsonPropertyName("temperature_min")]
    public float? TemperatureMin { get; init; }
}

/// <summary>
/// A chat message in the OpenAI format.
/// </summary>
public sealed record ChatMessageDto
{
    [JsonPropertyName("role")]
    public required string Role { get; init; }

    /// <summary>String, or an array of content parts (text / image_url, issue #2035); converts implicitly to and from string.</summary>
    [JsonPropertyName("content")]
    public MessageContent? Content { get; init; }

    [JsonPropertyName("tool_calls")]
    public ToolCallDto[]? ToolCalls { get; init; }

    [JsonPropertyName("tool_call_id")]
    public string? ToolCallId { get; init; }

    /// <summary>
    /// The assistant's reasoning, split from <see cref="Content"/> (#767). On a response it is the
    /// model's thinking; on a request it is replayed to the chat template (Qwen3.x renders it back into
    /// the history unless <c>preserve_thinking</c> is false). <c>reasoning</c> is accepted as an alias.
    /// </summary>
    [JsonPropertyName("reasoning_content")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasoningContent { get; init; }

    /// <summary>Request-side alias of <see cref="ReasoningContent"/> (OpenRouter / some clients).</summary>
    [JsonPropertyName("reasoning")]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? Reasoning { get; init; }
}

/// <summary>
/// Tool definition in the OpenAI format.
/// </summary>
public sealed record ToolDefinitionDto
{
    /// <summary>
    /// Constant discriminator. Read-only on purpose: an initialized settable property is
    /// silently dropped by source-generated deserialization on a type with a <c>required</c>
    /// member (#462), which made this arrive as <c>null</c> instead of <c>"function"</c>.
    /// Nothing may set it, so nothing can lose it.
    /// </summary>
    [JsonPropertyName("type")]
    public string Type => "function";

    [JsonPropertyName("function")]
    public required ToolFunctionDto Function { get; init; }
}

/// <summary>
/// Function definition within a tool.
/// </summary>
public sealed record ToolFunctionDto
{
    [JsonPropertyName("name")]
    public required string Name { get; init; }

    [JsonPropertyName("description")]
    public string? Description { get; init; }

    [JsonPropertyName("parameters")]
    public JsonElement? Parameters { get; init; }

    /// <summary>OpenAI <c>strict</c>; nullable (no initializer: source-generated JSON drops initializers on init properties).</summary>
    [JsonPropertyName("strict")]
    public bool? Strict { get; init; }
}

/// <summary>
/// A tool call made by the assistant.
/// </summary>
public sealed record ToolCallDto
{
    [JsonPropertyName("id")]
    public required string Id { get; init; }

    /// <inheritdoc cref="ToolDefinitionDto.Type"/>
    [JsonPropertyName("type")]
    public string Type => "function";

    [JsonPropertyName("function")]
    public required ToolCallFunctionDto Function { get; init; }
}

/// <summary>
/// Function invocation within a tool call.
/// </summary>
public sealed record ToolCallFunctionDto
{
    [JsonPropertyName("name")]
    public required string Name { get; init; }

    [JsonPropertyName("arguments")]
    public required string Arguments { get; init; }
}
