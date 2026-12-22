using System.Text;
using System.Text.Json;
using DotLLM.Engine;
using DotLLM.Engine.PromptCache;
using DotLLM.Server.ChunkCache;
using DotLLM.Server.Models;
using DotLLM.Server.RateLimiting;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.Reasoning;
using DotLLM.Tokenizers.ToolCallParsers;

namespace DotLLM.Server.Endpoints;

/// <summary>
/// POST /v1/chat/completions — OpenAI-compatible chat completion endpoint.
/// Supports both non-streaming (JSON response) and streaming (SSE).
/// </summary>
public static class ChatCompletionEndpoint
{
    private static readonly string[] CommonStopSequences =
        ["<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|end|>", "</s>", "</tool_call>"];

    public static void Map(WebApplication app) =>
        app.MapPost("/v1/chat/completions", HandleAsync);

    private static async Task HandleAsync(
        ChatCompletionRequest request,
        ServerState state,
        HttpContext httpContext)
    {
        // (#369) Activate the requested model — a cheap field-swap if it's already resident, a
        // lazy reload if it idled out, or a fresh load otherwise. No-op when request.Model is null
        // or already active.
        // (#1023) A streaming request may wait minutes here (a load in progress, or the lock). Keep-alive comments every ~10 s
        // tell the client it is queued, not dead; nothing is written when the wait is shorter, so the fast path is unchanged.
        await using var keepAlive = request.Stream ? SseKeepAlive.Start(httpContext, state.DescribeWait, state.KeepAliveInterval) : null;
        var activation = await state.ActivateForRequestAsync(request.Model, request.KeepAlive, httpContext.RequestAborted);
        var (activationError, activatedModelId, view) = activation;
        if (activationError is not null)
        {
            await WriteErrorAsync(httpContext, 400, ErrorResponse.InvalidRequest(activationError, param: "model", code: DotLLM.HuggingFace.AmbiguousModelReferenceException.CodeFor(activationError)), keepAlive);
            return;
        }

        if (!state.IsReady || state.Generator is null || view.ChatTemplate is null)
        {
            await WriteErrorAsync(httpContext, 503, ErrorResponse.Internal("No model loaded", code: "model_not_loaded"), keepAlive);
            return;
        }

        // Validate request structure
        var validationError = RequestValidator.ValidateChatRequest(request, view.Options.EffectiveMaxMessages);
        if (validationError is not null)
        {
            await WriteErrorAsync(httpContext, 400, ErrorResponse.InvalidRequest(validationError), keepAlive);
            return;
        }

        // chunk_cache (docs/CHUNK_CACHE.md): with --chunk-cache on and an annotated body only; otherwise null and nothing
        // below changes. The namespace is server-assigned (ChunkCacheAuth: the caller's API key's namespace, or the default for
        // a local caller); an unauthenticated caller is served normally but its chunks are never looked up.
        var chunkCache = view.Options.ChunkCache.Enabled
            ? BeginChunkCache(request, state, httpContext)
            : null;
        if (chunkCache?.Parsed.Error is { } chunkParseError)
        {
            await WriteChunkCacheErrorAsync(httpContext, chunkParseError, keepAlive);
            return;
        }

        // n is implemented for the non-streaming path only (#460). Streaming would need per-choice
        // index on every delta and an n-way interleave of the SSE stream; rather than silently
        // returning one choice -- the defect this closes -- say so.
        if (request.Stream && request.ChoiceCount != 1)
        {
            await WriteErrorAsync(httpContext, 400, ErrorResponse.InvalidRequest(
                    "n > 1 is not supported with stream: true. Request the choices without streaming, "
                    + "or issue n separate streaming requests.",
                    param: "n"), keepAlive);
            return;
        }

        var ct = httpContext.RequestAborted;
        var requestId = RequestConverter.GenerateRequestId();
        // (#2116) The id the activation returned (read under the gate), not view.Options.ModelId: a swap between the two would name another model.
        var modelId = activatedModelId;

        // Validate prefix_id reference (Step 37): must be registered if supplied.
        if (!string.IsNullOrWhiteSpace(request.PrefixId))
        {
            var mgr = state.PrefixTrieManager;
            if (mgr is null || mgr.InspectNamedPrefix(request.PrefixId) is null)
            {
                await WriteErrorAsync(httpContext, 400, ErrorResponse.InvalidRequest($"prefix_id '{request.PrefixId}' is not registered. POST /v1/prompt-cache/{request.PrefixId} first.", param: "prefix_id"), keepAlive);
                return;
            }
        }

        // Resolve LoRA adapter (if requested) — bad name → 400 with available list
        DotLLM.Core.Lora.LoraAdapterLease? adapterLease;
        try
        {
            adapterLease = LoraEndpoints.Resolve(request.LoraAdapter, state, view);
        }
        catch (Exception ex) when (ex is LoraAdapterNotFoundException or DotLLM.Core.Lora.LoraNotSupportedException or DotLLM.Core.Lora.LoraStateConflictException)
        {
            await WriteErrorAsync(httpContext, 400, ErrorResponse.InvalidRequest(ex.Message, param: "lora_adapter", code: ex is DotLLM.Core.Lora.LoraNotSupportedException ? DotLLM.Core.Lora.LoraNotSupportedException.ErrorCode : ex is DotLLM.Core.Lora.LoraStateConflictException ? DotLLM.Core.Lora.LoraStateConflictException.ErrorCode : null), keepAlive);
            return;
        }
        // #2143: the lease is held until this method returns, i.e. past the request's last forward on every path below (every early
        // return, streaming or not, a client disconnect, an exception), so an unload cannot dispose the adapter under the request.
        using var heldAdapterLease = adapterLease;
        DotLLM.Core.Lora.ILoraAdapter? adapter = adapterLease?.Adapter;

        if (!TryRender(request, state, out var rendered, out string? templateError, out string? templateParam, view))
        {
            await WriteErrorAsync(httpContext, 400, ErrorResponse.InvalidRequest(templateError!, param: templateParam), keepAlive);
            return;
        }
        var (engineMessages, messages, tools, toolChoice, constrained, templateOptions, prompt) = rendered;
        var plan = ReasoningSupport.Plan(view.Options.ReasoningFormat, request.ReasoningFormat, constrained, prompt, out string? planError, view.ChatTemplate);
        if (planError is not null)
        {
            await WriteErrorAsync(httpContext, 400, ErrorResponse.InvalidRequest(planError, param: "reasoning_format"), keepAlive);
            return;
        }

        // Validate prompt length against model context. A thinking budget raises max_tokens to leave room for the
        // answer (#1292); the context window still caps it below.
        int? thinkingBudget = plan.ThinkingBudget(request.ThinkingBudgetTokens ?? request.ReasoningBudgetTokens, view.Options.ReasoningBudget);
        int maxTokens = ReasoningSupport.WithAnswerReserve(
            request.EffectiveMaxTokens ?? state.EffectiveSamplingDefaultsFor(view).MaxTokens, thinkingBudget, view.Options.ReasoningAnswerReserve);
        var promptError = RequestValidator.ValidatePromptLength(
            prompt, view.Tokenizer!, view.Config!.MaxSequenceLength,
            maxTokens, out int effectiveMaxTokens, out int promptTokenCount);
        if (promptError is not null)
        {
            await WriteErrorAsync(httpContext, 400, ErrorResponse.InvalidRequest(promptError, param: "messages", code: "context_length_exceeded"), keepAlive);
            return;
        }

        // Build inference options with clamped max_tokens
        var stopSequences = plan.FilterStops(CommonStopSequences);
        var options = RequestConverter.ToInferenceOptions(request, stopSequences,
            state.EffectiveSamplingDefaultsFor(view),
            new DotLLM.Core.Configuration.ThreadingConfig(
                view.Options.Threads, view.Options.DecodeThreads));
        options = plan.Gate(options with { MaxTokens = effectiveMaxTokens }, ReasoningSupport.UngatedStops);
        options = plan.WithThinkingBudget(options, thinkingBudget, request.ReasoningBudgetMessage ?? view.Options.ReasoningBudgetMessage);
        // (#1093) Tell the engine where the generation prompt starts so the recurrent-prefix snapshot lands before it.
        // Set once here: every dispatch below (scheduler, Generate, streaming) carries these options.
        options = options with
        {
            GenerationPromptSuffix = ReasoningSupport.GenerationPromptSuffix(view.ChatTemplate, messages, templateOptions, prompt),
            // (#1654) And where its last user message starts: the conversation's save point for the agent-aware prefix policy.
            SavePointPrefix = view.Options.PromptCachePolicy == PrefixCachePolicy.Agent
                ? ReasoningSupport.SavePointPrefix(view.ChatTemplate, messages, templateOptions, prompt) : null,
        };

        // #456: tool_choice was parsed at the top of this method and then DISCARDED — the local
        // had exactly one reference, its own assignment — so required/none/named-function had no
        // effect on generation. The Anthropic surface has honoured it since #449; this shares
        // that implementation rather than forking a second one.
        var effectiveToolParser = ToolChoiceBinder.Apply(
            toolChoice, tools, view.ToolCallParser, ref options, out bool forcedToolCall);

        // chunk_cache: locate, verify and look up the annotated spans in the prompt exactly as rendered. Read-only: the
        // prompt, the options and the dispatch below are those of the unannotated request. A per-request adapter changes the
        // K/V, so it is part of the identity the chunks are looked up under (#1915); such a request never writes chunks.
        if (chunkCache?.Prepare(state, messages, messages.Length - engineMessages.Length, templateOptions, prompt, admit: true,
                requestAdapter: adapter) is { } chunkPlanError)
        {
            await WriteChunkCacheErrorAsync(httpContext, chunkPlanError, keepAlive);
            return;
        }

        // Image input (#2035): encode the request's images with the model's vision projector; the engine widens each rendered placeholder to the
        // image's token count. A request with images bypasses the batch scheduler (it carries token ids only) and reuses no prefix.
        System.Collections.Generic.List<DotLLM.Core.Vision.ImageEmbeddings>? imageEmbeddings = null;
        var imageUrls = RequestConverter.ImageUrls(request.Messages);
        if (imageUrls.Count > 0)
        {
            try
            {
                // A LoRA adapter rides the image prefill (#2097) on a model that applies it there; any other model would silently answer from the base model: refuse.
                if (adapter is not null && !DotLLM.Core.Lora.VisionLoraSites.IsVisionOnly(adapter) && state.Model is not DotLLM.Core.Vision.IImageInputModel { SupportsImageLora: true })
                    throw new ImageInputException("Image input cannot be combined with a LoRA adapter on this model: its image prefill does not apply the adapter.");
                var placeholder = view.Tokenizer!.Encode(DotLLM.Models.Vision.VisionSupport.ImagePlaceholderText(view.Config!.Architecture));
                if (placeholder.Length != 1) throw new ImageInputException("The tokenizer does not define the image placeholder token.");
                // Every image needs exactly one rendered placeholder (an image in a turn the template does not render would otherwise fail
                // in the engine after the encode): checked on the rendered prompt before anything is decoded or encoded.
                int renderedPlaceholders = 0;
                foreach (int id in view.Tokenizer.Encode(prompt)) if (id == placeholder[0]) renderedPlaceholders++;
                if (renderedPlaceholders != imageUrls.Count)
                    throw new ImageInputException($"The chat template rendered {renderedPlaceholders} image placeholder(s) for {imageUrls.Count} image(s); images are only supported where the template places them.");
                // The images widen the prompt (each placeholder becomes the image's token count): it must still fit the context with room for
                // one generated token, checked before the encode (ImageInput), and max_tokens is clamped to what is left after the widening.
                int ctx = view.Config!.MaxSequenceLength;
                imageEmbeddings = await ImageInput.EncodeAsync(state, imageUrls, ctx - promptTokenCount - 1, ct, adapter);
                int? imgStart = null, imgEnd = null;
                if (DotLLM.Models.Vision.VisionSupport.ImageBoundaryTexts(view.Config!.Architecture) is { } bounds)
                {
                    var st = view.Tokenizer.Encode(bounds.Start); var en = view.Tokenizer.Encode(bounds.End);
                    if (st.Length != 1 || en.Length != 1) throw new ImageInputException("The tokenizer does not define the image start / end tokens.");
                    imgStart = st[0]; imgEnd = en[0];
                }
                options = ImageInput.WithImages(options, imageEmbeddings, placeholder[0], ctx, promptTokenCount, imgStart, imgEnd);
            }
            catch (ImageInputException ex)
            {
                if (imageEmbeddings is not null) foreach (var e in imageEmbeddings) e.Dispose();
                await WriteErrorAsync(httpContext, 400, ErrorResponse.InvalidRequest(ex.Message, param: "messages", code: ex.Code), keepAlive);
                return;
            }
        }

        // Diffusion routing: when the loaded model is a masked text-diffusion model, generation runs
        // through DiffusionTextGenerator (canvas denoising) instead of the autoregressive TextGenerator.
        // AR models leave DiffusionGenerator null and fall through to the unchanged path below.
        if (state.DiffusionGenerator is { } diffusionGenerator)
        {
            if (keepAlive is not null) await keepAlive.StopAsync();
            // #2143: the adapter rides every denoise forward (and the prompt-KV prefill / decode when enabled). A model that cannot
            // apply it was already refused at admission above (LoraEndpoints.Resolve: 400 lora_not_supported), never run as the base model.
            // Per-request diffusion overrides (canvas length / steps / temperature schedule) build a
            // fresh generator over the same model with a tweaked DiffusionConfig; absent overrides reuse
            // the load-time generator (verified DiffusionConfig defaults). max_tokens → target length.
            var effective = ResolveDiffusionGenerator(diffusionGenerator, state, request.Diffusion);

            int targetLength = DiffusionTargetLength(request.EffectiveMaxTokens, state.EffectiveSamplingDefaultsFor(view).MaxTokens, effectiveMaxTokens);

            if (request.ChoiceCount != 1)
            {
                await WriteErrorAsync(httpContext, 400, ErrorResponse.InvalidRequest(
                        "n > 1 is not supported for diffusion models.", param: "n"), keepAlive);
                return;
            }

            if (request.Stream)
                await HandleDiffusionStreamingAsync(request, effective, state, httpContext,
                    prompt, targetLength, requestId, modelId, ct, adapter);
            else
                await HandleDiffusionNonStreamingAsync(request, effective, state, httpContext,
                    prompt, targetLength, requestId, modelId, ct, adapter);
            return;
        }

        try
        {
            if (request.Stream)
                await HandleStreamingAsync(request, state, httpContext, prompt, options,
                    requestId, modelId, tools, effectiveToolParser, adapterLease, plan, ct, forcedToolCall, keepAlive, chunkCache);
            else
                await HandleNonStreamingAsync(request, state, view.Tokenizer!, httpContext, prompt, options,
                    requestId, modelId, tools, effectiveToolParser, adapterLease, plan, ct, chunkCache);
        }
        finally
        {
            if (imageEmbeddings is not null) foreach (var e in imageEmbeddings) e.Dispose();
        }
    }

    /// <summary>A chat request rendered for the model: what generation and the chunk cache both work from.</summary>
    /// <param name="EngineMessages">The converter's messages (before a profile system prompt).</param>
    /// <param name="Messages">The messages exactly as rendered (profile system prompt prepended when active).</param>
    /// <param name="Tools">The request's tools.</param>
    /// <param name="ToolChoice">The parsed <c>tool_choice</c>.</param>
    /// <param name="Constrained">Whether decoding will be constrained (decided before the render, #767).</param>
    /// <param name="TemplateOptions">The template options of the render.</param>
    /// <param name="Prompt">The rendered prompt.</param>
    internal sealed record RenderedChat(ChatMessage[] EngineMessages, ChatMessage[] Messages, ToolDefinition[]? Tools,
        DotLLM.Core.Configuration.ToolChoice ToolChoice, bool Constrained, ChatTemplateOptions TemplateOptions, string Prompt);

    /// <summary>
    /// Converts and renders a chat request exactly as <c>/v1/chat/completions</c> does (shared with
    /// <c>POST /v1/chunk-cache/explain</c>, so explain sees the prompt generation would see).
    /// </summary>
    /// <returns>False with the template error (400) when the template refuses the request.</returns>
    internal static bool TryRender(ChatCompletionRequest request, ServerState state, out RenderedChat rendered,
        out string? templateError, out string? templateParam, ServerState.ModelView? view = null)
    {
        // Convert DTOs to engine types
        var engineMessages = RequestConverter.ToMessages(request.Messages);
        var profile = view is null ? state.ActiveProfile : view.Profile;
        var messages = ProfileSystemPrompt.Apply(profile?.System, engineMessages.ToArray());
        var tools = RequestConverter.ToTools(request.Tools);
        var toolChoice = RequestConverter.ParseToolChoice(request.ToolChoice);

        // (#767) Reasoning switches go into the template render. Whether decoding will be constrained
        // (response_format / grammar / forced tool_choice) is decided BEFORE rendering: a constraint cannot
        // coexist with an open <think> block, so such requests default thinking off.
        var parsedResponseFormat = RequestConverter.ParseResponseFormat(request.ResponseFormat);
        bool constrained = parsedResponseFormat is not (null or DotLLM.Core.Configuration.ResponseFormat.Text)
            || ReasoningSupport.ToolChoiceConstrains(toolChoice, tools, view is null ? state.ToolCallParser : view.ToolCallParser);
        var templateOptions = ReasoningSupport.BuildTemplateOptions(
            tools, request.EnableThinking, request.ReasoningEffort, request.ChatTemplateKwargs, constrained);
        bool ok = ReasoningSupport.TryApply(view?.ChatTemplate ?? state.ChatTemplate!, messages, templateOptions,
            out string prompt, out templateError, out templateParam);
        rendered = new RenderedChat(engineMessages, messages, tools, toolChoice, constrained, templateOptions, prompt);
        return ok;
    }

    /// <summary>
    /// Parses the request's annotations in the caller's namespace (flag on only). The caller is resolved (key lookup, SHA-256
    /// of the presented key) only once an annotation is found: an unannotated request pays nothing.
    /// </summary>
    private static ChunkCacheExchange? BeginChunkCache(ChatCompletionRequest request, ServerState state, HttpContext httpContext)
    {
        if (!ChunkAnnotationParser.HasAnnotation(request))
            return null;
        var caller = ChunkCacheAuth.ForInference(httpContext, state);
        return ChunkCacheExchange.Begin(ChunkAnnotationParser.Parse(request, state.Options.ChunkCache, caller.Namespace), caller);
    }

    /// <summary>A strict <c>chunk_cache</c> error: 400 <c>invalid_request_error</c> or 503 <c>api_error</c>, with its code.</summary>
    private static Task WriteChunkCacheErrorAsync(HttpContext ctx, ChunkCacheError error, SseKeepAlive? keepAlive) =>
        WriteErrorAsync(ctx, error.Status, error.Status == 400
            ? ErrorResponse.InvalidRequest(error.Message, param: "chunk_cache", code: error.Code)
            : ErrorResponse.Internal(error.Message, code: error.Code), keepAlive);

    private static async Task HandleNonStreamingAsync(
        ChatCompletionRequest request,
        ServerState state,
        DotLLM.Tokenizers.ITokenizer admittedTokenizer,   // (#2116) the admitted model's, for reasoning-token counting
        HttpContext httpContext,
        string prompt,
        DotLLM.Core.Configuration.InferenceOptions options,
        string requestId, string modelId,
        ToolDefinition[]? tools,
        IToolCallParser? toolParser,
        DotLLM.Core.Lora.LoraAdapterLease? adapterLease,
        ReasoningPlan plan,
        CancellationToken ct,
        ChunkCacheExchange? chunkCache = null)
    {
        var adapter = adapterLease?.Adapter;   // the handler holds the lease past this method; a scheduled sequence takes its own (#2143)
        int choiceCount = request.ChoiceCount;
        var results = new InferenceResponse[choiceCount];

        // Route through the continuous-batch scheduler when it's the right shape for it: no logprobs capture. A LoRA adapter rides the scheduler
        // (#2143): it is carried on every forward of the sequence, a mixed batch is grouped by adapter, and an adapter sequence never touches a prefix cache.
        // Multiple concurrent requests pipeline through one model dispatch per scheduler iteration.
        // (#2116) The scheduler (and tokenizer) of the model this request was admitted for, captured together under the gate.
        var binding = !options.Logprobs && options.Images is null
            ? await state.BindSchedulerAsync(modelId, ct)
            : null;
        if (binding is not null)
        {
            var scheduler = binding.Scheduler;
            int[] promptIds = binding.Tokenizer.Encode(prompt);
            var inFlight = new Task<InferenceResponse>[choiceCount];
            for (int i = 0; i < choiceCount; i++)
            {
                inFlight[i] = state.EnqueueTrackedAsync(scheduler, new InferenceRequest
                {
                    TokenIds = promptIds,
                    Options = SeedForChoice(options, i),
                    Adapter = adapter,
                    AdapterLease = adapterLease,   // the scheduler shares it at Submit and releases its share on its own thread (#2143)
                }, ct, modelId);
            }
            // All n submitted before awaiting any: the scheduler batches concurrent sequences into
            // one model dispatch per iteration, so n choices cost far less than n sequential runs.
            results = await Task.WhenAll(inFlight);
        }
        else
        {
            // The generator path is serialized by ExecuteAsync, so the choices run one at a time.
            for (int i = 0; i < choiceCount; i++)
            {
                var choiceOptions = SeedForChoice(options, i);
                InferenceResponse? one = null;
                // (#1023) The generator is the one current under the gate, not one captured before a queued swap.
                await state.ExecuteAsync(modelId, generator =>
                {
                    one = generator.Generate(prompt, choiceOptions, adapter: adapter, cancellationToken: ct);
                    return Task.CompletedTask;
                }, ct);
                results[i] = one!;
            }
        }

        var choices = new ChatChoiceDto[choiceCount];
        int reasoningTokens = 0;
        for (int i = 0; i < choiceCount; i++)
        {
            choices[i] = BuildChoice(request, options, tools, toolParser, plan, admittedTokenizer, results[i], i, out int rt);
            reasoningTokens += rt;
        }

        var usage = BuildMultiChoiceUsage(results) with
        {
            CompletionTokensDetails = ReasoningSupport.Details(reasoningTokens),
        };

        var response = new ChatCompletionResponse
        {
            Id = requestId,
            Model = modelId,
            Choices = choices,
            Usage = usage,
            // #1345: llama.cpp-shaped fields beside usage. One request's timings only; n > 1 runs n generations.
            Timings = choiceCount == 1 ? WithChunkTimings(TimingsDto.From(results[0].Timings), chunkCache) : null,
            ChunkCache = chunkCache?.Finish(results[0].PromptTokenCount, results[0].Timings),
        };

        // Report actuals to the rate-limit lease so unused token budget is refunded. Every choice
        // ran the prompt, so the metered cost is n prompts plus the summed completions -- which is
        // NOT what the reported usage says, because OpenAI counts the prompt once however many
        // choices it produced. The limiter meters real work; the response reports the convention.
        RateLimitMiddleware.GetLease(httpContext)
            ?.ReportActualTokens(results[0].PromptTokenCount * choiceCount
                + (usage.TotalTokens - usage.PromptTokens));

        httpContext.Response.ContentType = "application/json";
        await JsonSerializer.SerializeAsync(httpContext.Response.Body, response, ServerJsonContext.Default.ChatCompletionResponse, ct);
    }

    /// <summary>
    /// Turns one engine response into one choice: splits reasoning from the answer, detects tool calls and
    /// strips stop suffixes on the <b>answer only</b>, and reports the reasoning token count.
    /// </summary>
    internal static ChatChoiceDto BuildChoice(
        ChatCompletionRequest request,
        DotLLM.Core.Configuration.InferenceOptions options,
        ToolDefinition[]? tools,
        IToolCallParser? toolParser,
        ReasoningPlan plan,
        ITokenizer? tokenizer,
        InferenceResponse result,
        int index,
        out int reasoningTokens)
    {
        // (#767) Split reasoning from the answer FIRST: tool-call parsing and stop-suffix stripping
        // must see the answer only, never the thinking (a <tool_call> quoted while reasoning is not a call).
        var (reasoning, answer, reasoningTokenCount) = plan.SplitComplete(result.Text, tokenizer);
        reasoningTokens = reasoningTokenCount;
        result = result with { Text = answer };

        // Detect tool calls
        string text = result.Text;
        ToolCall[]? toolCalls = null;
        var finishReason = result.FinishReason;

        // #456: the EFFECTIVE parser, not state's. tool_choice:none yields null here so no tool
        // call is ever reported, and a forced choice yields the markerless parser that matches
        // the constrained output.
        if (toolParser is not null && tools is { Length: > 0 })
        {
            var enriched = ToolCallDetector.DetectToolCalls(result, toolParser, tools);
            text = enriched.Text;
            toolCalls = ApplyParallelToolCalls(enriched.ToolCalls, request.ParallelToolCalls);
            finishReason = enriched.FinishReason;
        }

        // Strip stop-sequence suffixes. Only when the engine did NOT report a match: since #459 it
        // trims the matched stop string itself, and stripping again would eat a second copy from
        // text that legitimately ends with a repeat ("wait!!" with stop "!" becoming "wait").
        if (result.MatchedStopSequence is null)
        {
            foreach (var seq in options.StopSequences)
            {
                if (text.EndsWith(seq, StringComparison.Ordinal))
                {
                    text = text[..^seq.Length];
                    break;
                }
            }
        }

        var message = new ChatMessageDto
        {
            Role = "assistant",
            Content = toolCalls is { Length: > 0 } ? null : text,
            ReasoningContent = reasoning,
            ToolCalls = toolCalls is { Length: > 0 }
                ? RequestConverter.ToToolCallDtos(toolCalls)
                : null,
        };

        var logprobsDto = result.Logprobs is { Length: > 0 }
            ? RequestConverter.ToLogprobsDto(result.Logprobs)
            : null;

        return new ChatChoiceDto
        {
            Index = index,
            Message = message,
            Logprobs = logprobsDto,
            FinishReason = RequestConverter.ToFinishReasonString(finishReason),
        };
    }

    /// <summary>
    /// Usage across the <c>n</c> choices of one request. OpenAI reports the prompt <b>once</b>
    /// however many choices were produced, and sums <c>completion_tokens</c> across them -- so
    /// <c>total_tokens</c> is not <c>n x</c> anything, and a client reconciling spend against it
    /// would be misled by any other arrangement.
    /// </summary>
    internal static UsageDto BuildMultiChoiceUsage(IReadOnlyList<InferenceResponse> results)
    {
        int promptTokens = results.Count > 0 ? results[0].PromptTokenCount : 0;
        int completionTokens = 0;
        for (int i = 0; i < results.Count; i++)
            completionTokens += results[i].GeneratedTokenCount;

        return new UsageDto
        {
            PromptTokens = promptTokens,
            CompletionTokens = completionTokens,
            TotalTokens = promptTokens + completionTokens,
            PromptTokensDetails = new PromptTokensDetailsDto
            {
                CachedTokens = results.Count == 0 ? 0 : Math.Clamp(results[0].Timings.CachedTokenCount, 0, promptTokens),
            },
        };
    }

    /// <summary>
    /// Per-choice sampling seed for <c>n &gt; 1</c>. Choice 0 keeps the caller's seed exactly, so
    /// single-choice behaviour and its determinism are unchanged; later choices offset it so a
    /// seeded request does not return n identical completions. An unseeded request already varies
    /// (the pipeline builds a fresh <c>Random</c>) and is left alone.
    /// </summary>
    internal static DotLLM.Core.Configuration.InferenceOptions SeedForChoice(
        DotLLM.Core.Configuration.InferenceOptions options, int index)
        => index == 0 || options.Seed is null
            ? options
            : options with { Seed = unchecked(options.Seed.Value + index) };

    private static async Task HandleStreamingAsync(
        ChatCompletionRequest request,
        ServerState state,
        HttpContext httpContext,
        string prompt,
        DotLLM.Core.Configuration.InferenceOptions options,
        string requestId, string modelId,
        ToolDefinition[]? tools,
        IToolCallParser? toolParser,
        DotLLM.Core.Lora.LoraAdapterLease? adapterLease,
        ReasoningPlan plan,
        CancellationToken ct,
        bool forcedToolCall,
        SseKeepAlive? keepAlive,
        ChunkCacheExchange? chunkCache = null)
    {
        var adapter = adapterLease?.Adapter;   // the handler holds the lease past this method; a scheduled sequence takes its own (#2143)
        // (#1266) Same routing as the non-streaming path: on the scheduler, with no gate or model lease.
        // (#2116) Bound to the admitted model's scheduler under the gate (re-activating it if a swap replaced it).
        var binding = !options.Logprobs && options.Images is null
            ? await state.BindSchedulerAsync(modelId, ct)
            : null;
        if (binding is not null)
        {
            await WriteChatStreamAsync(
                request, httpContext,
                ServerState.SchedulerStream(state, binding.Scheduler, httpContext, binding.Tokenizer.Encode(prompt), options, modelId, adapterLease),
                ServerState.WithoutGate,
                requestId, modelId, tools, toolParser, plan, ct, forcedToolCall,
                keepAlive, state.DescribeWait, state.KeepAliveInterval, chunkCache);
            return;
        }

        // (#1023) The generator is resolved under the gate (re-activating the admitted model if a queued swap replaced it), so the
        // token source reads it only once the gate is held.
        TextGenerator? current = null;
        await WriteChatStreamAsync(
            request, httpContext,
            innerCt => current!.GenerateStreamingTokensAsync(prompt, options, innerCt, adapter),
            (work, gateCt) => state.ExecuteAsync(modelId, generator => { current = generator; return work(); }, gateCt),
            requestId, modelId, tools, toolParser, plan, ct, forcedToolCall,
            keepAlive, state.DescribeWait, state.KeepAliveInterval, chunkCache);
    }

    /// <summary>
    /// Emits the OpenAI SSE stream for one request. The token source and the model gate are injected
    /// (as in <see cref="MessagesEndpoint.WriteMessageStreamAsync"/>) so the emitted chunks, including
    /// the reasoning/content split and tool-call suppression, can be asserted without a loaded model.
    /// </summary>
    internal static async Task WriteChatStreamAsync(
        ChatCompletionRequest request,
        HttpContext httpContext,
        Func<CancellationToken, IAsyncEnumerable<GenerationToken>> tokenSource,
        Func<Func<Task>, CancellationToken, Task> execute,
        string requestId, string modelId,
        ToolDefinition[]? tools,
        IToolCallParser? toolParser,
        ReasoningPlan plan,
        CancellationToken ct,
        bool forcedToolCall = false,
        SseKeepAlive? keepAlive = null,
        Func<string>? waitReason = null,
        TimeSpan? keepAliveInterval = null,
        ChunkCacheExchange? chunkCache = null)
    {
        // (#1023 review) Stop the activation-phase keep-alive BEFORE touching headers: it commits them itself, and setting them while it
        // writes threw "headers are read-only". The gate-phase keep-alive below starts afresh.
        if (keepAlive is not null) await keepAlive.StopAsync();
        await SseKeepAlive.StopForAsync(httpContext);

        // No Connection header: it is connection-specific and illegal over HTTP/2+. See SseResponse.
        SseResponse.ApplyHeaders(httpContext);

        // (#1023) While the gate is contended, ": waiting for ..." comments every ~10 s; they stop before the first real chunk.
        execute = SseKeepAlive.Wrap(httpContext, execute, waitReason ?? (() => "the server"), keepAliveInterval);

        // First chunk: role. Written only once the request holds the gate (#1023): a role chunk and response id sent before a long
        // silent wait made a queued request indistinguishable from a dead one.
        var roleChunk = new ChatCompletionChunk
        {
            Id = requestId,
            Model = modelId,
            Choices = [new ChatChunkChoiceDto
            {
                Delta = new ChatDeltaDto { Role = "assistant" },
            }],
        };

        // `sb` accumulates the ANSWER only (#767): tool-call detection below must not see reasoning.
        var sb = new StringBuilder();
        FinishReason finishReason = FinishReason.Length;
        InferenceTimings? timings = null;
        int completionTokens = 0;
        int reasoningTokens = 0;
        var splitter = plan.NewSplitter();

        // Tool-call markup must not ALSO go out as delta.content: the same payload would be reported
        // twice (as text, then as the final chunk's tool_calls) and a client would print raw
        // `<tool_call>...` / `<|tool_call>call:...` at the user. Prose streams up to the first complete
        // start marker of the active parser; only a tail that could still grow into a marker is held
        // (#1287). This covers every parser, incl. a forced tool_choice and the generic heuristic one
        // (marker `{`): text held back that never parses into a call is delivered at the end.
        bool hasTools = toolParser is not null && tools is { Length: > 0 };
        var suppressor = hasTools ? new StreamingToolCallAccumulator(toolParser!) : null;
        int emittedLength = 0;

        // (#1342) The first Qwen-XML call streams its id, name and arguments as deltas instead of arriving whole in the
        // final chunk. Other parsers keep the hold-back-then-emit path.
        var toolStreamer = hasTools && toolParser is QwenXmlToolCallParser ? new QwenXmlToolCallStreamer(tools) : null;

        async Task WriteToolDeltasAsync(List<ToolCallStreamDelta> deltas)
        {
            foreach (var d in deltas)
            {
                await WriteSseChunk(httpContext, new ChatCompletionChunk
                {
                    Id = requestId,
                    Model = modelId,
                    Choices = [new ChatChunkChoiceDto
                    {
                        Delta = new ChatDeltaDto
                        {
                            ToolCalls = [new StreamingToolCallDto
                            {
                                Index = d.Index,
                                Id = d.Id,
                                Function = new StreamingToolCallFunctionDto { Name = d.Name, Arguments = d.ArgumentsFragment },
                            }],
                        },
                    }],
                }, ct);
            }
        }

        async Task EmitAsync(ReasoningChunk chunk, LogprobsDto? logprobs)
        {
            // Reasoning and answer text go out as separate deltas, reasoning first. A token that only fed
            // the splitter's holdback (a partial tag) produces nothing, unless it carries logprobs.
            if (chunk.Reasoning.Length > 0)
            {
                await WriteSseChunk(httpContext, new ChatCompletionChunk
                {
                    Id = requestId,
                    Model = modelId,
                    Choices = [new ChatChunkChoiceDto
                    {
                        Delta = new ChatDeltaDto { ReasoningContent = chunk.Reasoning },
                        Logprobs = chunk.Content.Length == 0 ? logprobs : null,
                    }],
                }, ct);
            }
            if (chunk.Content.Length > 0 || (chunk.Reasoning.Length == 0 && logprobs is not null))
            {
                sb.Append(chunk.Content);

                // Tool-call markup (answer text only: reasoning never reaches the suppressor) is held back.
                string content = chunk.Content.Length > 0 && suppressor is not null
                    ? suppressor.AppendStreamable(chunk.Content)
                    : chunk.Content;
                var toolDeltas = toolStreamer is not null && chunk.Content.Length > 0 ? toolStreamer.Feed(chunk.Content) : null;
                if (chunk.Content.Length > 0 && content.Length == 0)
                {
                    if (toolDeltas is { Count: > 0 })
                        await WriteToolDeltasAsync(toolDeltas);
                    return;
                }
                emittedLength += content.Length;
                await WriteSseChunk(httpContext, new ChatCompletionChunk
                {
                    Id = requestId,
                    Model = modelId,
                    Choices = [new ChatChunkChoiceDto
                    {
                        Delta = new ChatDeltaDto { Content = content.Length > 0 ? content : null },
                        Logprobs = logprobs,
                    }],
                }, ct);
                if (toolDeltas is { Count: > 0 })
                    await WriteToolDeltasAsync(toolDeltas);
            }
        }

        try
        {
        await execute(async () =>
        {
            await WriteSseChunk(httpContext, roleChunk, ct);
            // (#1025) Keep-alive comments while the prefill runs, until the first token.
            await foreach (var token in SseKeepAlive.UntilFirstItem(httpContext, tokenSource(ct), keepAliveInterval, ct))
            {
                if (token.Text.Length > 0)
                {
                    completionTokens++;
                    var tokenLogprobs = token.Logprobs.HasValue
                        ? RequestConverter.ToLogprobsDto(token.Logprobs.Value)
                        : null;
                    if (splitter is null)
                    {
                        await EmitAsync(new ReasoningChunk("", token.Text), tokenLogprobs);
                    }
                    else
                    {
                        bool was = splitter.InReasoning;
                        var chunk = splitter.Feed(token.Text);
                        if (ReasoningSupport.IsReasoningToken(was, splitter))
                            reasoningTokens++;
                        await EmitAsync(chunk, tokenLogprobs);
                    }
                }

                if (token.FinishReason.HasValue)
                {
                    finishReason = token.FinishReason.Value;
                    timings = token.Timings;
                }

                // Authoritative count: tokens whose text was held back (or empty) were generated too.
                if (token.GeneratedTokenCount is int generated)
                    completionTokens = generated;
            }

            // Release whatever the splitter held back (a partial tag that never completed).
            if (splitter is not null)
                await EmitAsync(splitter.Finish(), logprobs: null);
        }, ct);
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not ModelUnavailableException
                                   and not DotLLM.Core.Configuration.DeviceMemoryAdmissionException and not DotLLM.Core.Lora.LoraNotSupportedException && !ct.IsCancellationRequested)
        {
            // #1324: a fault after the SSE response has started (a model that cannot continue) used to escape as an unhandled Kestrel
            // exception and a truncated stream. A GPU-memory/context refusal still goes to UseModelUnavailableHandler (400
            // context_length_exceeded); anything else is reported in-stream, as /v1/completions and /v1/messages do.
            ServerLog.Info($"chat stream failed: {ex.Message}");
            await SseResponse.WriteOpenAiErrorAsync(httpContext, 500, ErrorResponse.Internal(ex.Message));
            return;
        }

        // Detect tool calls in the accumulated answer
        string text = sb.ToString();
        ToolCall[]? toolCalls = null;
        bool streamedCallZero = false;
        // #456: see the non-streaming path — the effective parser honours tool_choice.
        if (toolParser is not null && tools is { Length: > 0 })
        {
            toolCalls = ApplyParallelToolCalls(toolParser.TryParse(text, tools), request.ParallelToolCalls);
            if (toolStreamer is { Started: true })
            {
                // (#1342) Call 0 already went out as deltas: only the calls after it remain, indexed from 1. A call cut off
                // mid-arguments (max_tokens, abort) leaves the real finish reason: the client saw a prefix, never `tool_calls`.
                toolCalls = toolCalls is { Length: > 1 } ? toolCalls[1..] : null;
                streamedCallZero = true;
                if (toolStreamer.Completed)
                    finishReason = FinishReason.ToolCalls;
            }
            if (toolCalls is { Length: > 0 })
                finishReason = FinishReason.ToolCalls;
        }

        // Text held back as "probably a tool call" that did not parse into one (a truncated call,
        // a forced choice that ran out of tokens) is still the model's answer: deliver it.
        if (toolCalls is not { Length: > 0 } && !streamedCallZero && emittedLength < text.Length)
        {
            await WriteSseChunk(httpContext, new ChatCompletionChunk
            {
                Id = requestId,
                Model = modelId,
                Choices = [new ChatChunkChoiceDto { Delta = new ChatDeltaDto { Content = text[emittedLength..] } }],
            }, ct);
        }

        // Final chunk with finish_reason
        var finalDelta = toolCalls is { Length: > 0 }
            ? new ChatDeltaDto { ToolCalls = RequestConverter.ToStreamingToolCallDtos(toolCalls, streamedCallZero ? 1 : 0) }
            : new ChatDeltaDto();

        int promptTokens = timings?.PrefillTokenCount ?? 0;

        // Report actuals to the rate-limit lease so unused token budget is refunded.
        RateLimitMiddleware.GetLease(httpContext)
            ?.ReportActualTokens(promptTokens + completionTokens);

        var finalChunk = new ChatCompletionChunk
        {
            Id = requestId,
            Model = modelId,
            Choices = [new ChatChunkChoiceDto
            {
                Delta = finalDelta,
                FinishReason = RequestConverter.ToFinishReasonString(finishReason),
            }],
            // #450/#453: OpenAI puts usage in a DEDICATED final chunk (choices: []) and ONLY
            // when stream_options.include_usage was requested. Carrying it on the last content
            // chunk as well produced two usage-bearing chunks when requested and one when not
            // — the conformance rows openai/usage.stream{,.unrequested} caught both.
            // Timings stays: it is our own extension and no OpenAI client looks for it.
            Timings = timings.HasValue ? WithChunkTimings(TimingsDto.From(timings.Value), chunkCache) : null,
            // chunk_cache: the report rides on this finish-reason chunk, beside timings (not on the usage-only chunk below).
            ChunkCache = chunkCache?.Finish(promptTokens, timings),
        };
        await WriteSseChunk(httpContext, finalChunk, ct);

        // stream_options.include_usage (#450): OpenAI closes the stream with a usage-only chunk
        // (choices: []). The finish_reason chunk above also carries usage as a long-standing
        // dotLLM extension; this adds the shape the SDKs actually look for, without removing it.
        if (request.WantsUsageChunk)
            await WriteSseChunk(httpContext, BuildUsageChunk(requestId, modelId, promptTokens, completionTokens, reasoningTokens, timings?.CachedTokenCount ?? 0), ct);

        // [DONE] sentinel
        await httpContext.Response.WriteAsync("data: [DONE]\n\n", ct);
        await httpContext.Response.Body.FlushAsync(ct);
    }

    /// <summary>The timings of an annotated <c>--chunk-cache</c> request carry <c>chunk_n</c> / <c>chunk_recomputed_n</c>; others are unchanged.</summary>
    private static TimingsDto WithChunkTimings(TimingsDto timings, ChunkCacheExchange? chunkCache) =>
        chunkCache is null ? timings : ChunkCacheExchange.WithChunkTimings(timings)!;

    /// <summary>
    /// Builds OpenAI's final usage chunk (#450): <c>usage</c> populated, <c>choices</c> empty.
    /// SDKs tell it apart from a content chunk by exactly that empty array, so the shape is
    /// load-bearing and not merely cosmetic.
    /// </summary>
    internal static ChatCompletionChunk BuildUsageChunk(
        string requestId, string modelId, int promptTokens, int completionTokens, int reasoningTokens = 0, int cachedTokens = 0) =>
        new()
        {
            Id = requestId,
            Model = modelId,
            Choices = [],
            Usage = new UsageDto
            {
                PromptTokens = promptTokens,
                CompletionTokens = completionTokens,
                TotalTokens = promptTokens + completionTokens,
                CompletionTokensDetails = ReasoningSupport.Details(reasoningTokens),
                PromptTokensDetails = new PromptTokensDetailsDto { CachedTokens = Math.Clamp(cachedTokens, 0, promptTokens) },
            },
        };

    /// <summary>
    /// Enforces <c>parallel_tool_calls: false</c> (#450) by keeping at most the first detected
    /// call. Nothing constrains the model during decode, so the cap is applied on the way out.
    /// Null/true (the OpenAI default) passes the calls through untouched.
    /// </summary>
    internal static ToolCall[]? ApplyParallelToolCalls(ToolCall[]? toolCalls, bool? parallelToolCalls) =>
        parallelToolCalls == false && toolCalls is { Length: > 1 } ? [toolCalls[0]] : toolCalls;

    /// <summary>
    /// Writes an error: the usual status + JSON body, or - when a keep-alive already committed an SSE response (#1023) - an
    /// in-stream <c>data: {"error":...}</c> event and <c>data: [DONE]</c>.
    /// </summary>
    private static Task WriteErrorAsync(HttpContext ctx, int status, ErrorResponse error, SseKeepAlive? keepAlive) =>
        SseResponse.WriteOpenAiErrorAsync(ctx, status, error);   // stops the request's keep-alive (incl. keepAlive) first

    private static async Task WriteSseChunk(HttpContext ctx, ChatCompletionChunk chunk, CancellationToken ct)
    {
        await ctx.Response.WriteAsync("data: ", ct);
        await JsonSerializer.SerializeAsync(ctx.Response.Body, chunk, ServerJsonContext.Default.ChatCompletionChunk, ct);
        await ctx.Response.WriteAsync("\n\n", ct);
        await ctx.Response.Body.FlushAsync(ct);
    }

    // ─────────────────────────── Diffusion decode path ───────────────────────────

    /// <summary>
    /// Returns the diffusion generator to use for this request. When the request carries no diffusion
    /// overrides the load-time generator (verified <see cref="DotLLM.Core.Models.DiffusionConfig"/>
    /// defaults) is reused as-is. When any override is present a per-request generator is built over the
    /// same model/tokenizer with a <see cref="DotLLM.Core.Models.DiffusionConfig"/> patched from the
    /// overrides — every unset field falls back to the model default.
    /// </summary>
    internal static DiffusionTextGenerator ResolveDiffusionGenerator(
        DiffusionTextGenerator loadTime, ServerState state, DiffusionOptionsDto? overrides)
    {
        if (overrides is null ||
            (overrides.CanvasLength is null && overrides.MaxDenoisingSteps is null &&
             overrides.TemperatureMax is null && overrides.TemperatureMin is null))
        {
            return loadTime;
        }

        var baseConfig = state.Config!.DiffusionConfig!;
        var patched = baseConfig with
        {
            CanvasLength = overrides.CanvasLength is > 0 ? overrides.CanvasLength.Value : baseConfig.CanvasLength,
            MaxDenoisingSteps = overrides.MaxDenoisingSteps is > 0 ? overrides.MaxDenoisingSteps.Value : baseConfig.MaxDenoisingSteps,
            TemperatureMax = overrides.TemperatureMax ?? baseConfig.TemperatureMax,
            TemperatureMin = overrides.TemperatureMin ?? baseConfig.TemperatureMin,
        };
        return new DiffusionTextGenerator(state.Model!, state.Tokenizer!, sampler: null, patched);
    }

    /// <summary>
    /// Runs a diffusion generation, mapping the canvas-streaming hook to progressive decoded-text
    /// deltas (the SSE content fragments). Appends each newly-revealed suffix of the committed leading
    /// run to <paramref name="deltas"/>, per canvas (multi-canvas runs concatenate). Exposed at
    /// assembly scope so the routing/streaming mapping can be unit-tested without an HTTP pipeline.
    /// </summary>
    /// <returns>The completed diffusion result.</returns>
    internal static DiffusionResult RunDiffusionStreaming(
        DiffusionTextGenerator generator, string prompt, int targetLength, List<string> deltas,
        DotLLM.Core.Lora.ILoraAdapter? adapter = null)
    {
        string emittedForCanvas = string.Empty;
        int lastCanvasIndex = -1;

        return generator.Generate(prompt, targetLength: targetLength, adapter: adapter, onCanvasStep: snapshot =>
        {
            if (snapshot.CanvasIndex != lastCanvasIndex)
            {
                lastCanvasIndex = snapshot.CanvasIndex;
                emittedForCanvas = string.Empty;
            }

            // PartialText is the decoded leading contiguous run of committed tokens for this canvas.
            // Emit only its growth beyond what we already streamed for this canvas.
            string partial = snapshot.PartialText;
            if (partial.Length > emittedForCanvas.Length &&
                partial.StartsWith(emittedForCanvas, StringComparison.Ordinal))
            {
                deltas.Add(partial[emittedForCanvas.Length..]);
                emittedForCanvas = partial;
            }
        });
    }

    /// <summary>
    /// A diffusion model treats the cap as the length to generate, not as a ceiling, so the large built-in default would
    /// make every uncapped request run that long. Without a request cap or a configured default it stays at 2,048.
    /// </summary>
    internal static int DiffusionTargetLength(int? requested, int serverDefault, int effectiveMaxTokens)
        => requested is null && serverDefault == SamplingDefaults.DefaultMaxTokens
            ? Math.Min(effectiveMaxTokens, DiffusionDefaultTargetLength)
            : effectiveMaxTokens;

    private const int DiffusionDefaultTargetLength = 2048;

    /// <summary>
    /// Non-streaming chat completion for a masked text-diffusion model. Runs the full denoise loop
    /// under the request gate and returns the final decoded text + usage. <c>max_tokens</c> maps to
    /// the overall diffusion target length.
    /// </summary>
    private static async Task HandleDiffusionNonStreamingAsync(
        ChatCompletionRequest request,
        DiffusionTextGenerator generator,
        ServerState state,
        HttpContext httpContext,
        string prompt,
        int targetLength,
        string requestId, string modelId,
        CancellationToken ct,
        DotLLM.Core.Lora.ILoraAdapter? adapter = null)
    {
        DiffusionResult? result = null;
        await state.ExecuteAsync(() =>
        {
            result = generator.Generate(prompt, targetLength: targetLength, adapter: adapter);
            return Task.CompletedTask;
        }, ct);

        var message = new ChatMessageDto { Role = "assistant", Content = result!.Text };

        var response = new ChatCompletionResponse
        {
            Id = requestId,
            Model = modelId,
            Choices = [new ChatChoiceDto
            {
                Index = 0,
                Message = message,
                FinishReason = RequestConverter.ToFinishReasonString(result.FinishReason),
            }],
            Usage = new UsageDto
            {
                PromptTokens = result.PromptTokenCount,
                CompletionTokens = result.GeneratedTokenCount,
                TotalTokens = result.PromptTokenCount + result.GeneratedTokenCount,
            },
        };

        RateLimitMiddleware.GetLease(httpContext)
            ?.ReportActualTokens(result.PromptTokenCount + result.GeneratedTokenCount);

        httpContext.Response.ContentType = "application/json";
        await JsonSerializer.SerializeAsync(httpContext.Response.Body, response,
            ServerJsonContext.Default.ChatCompletionResponse, ct);
    }

    /// <summary>
    /// Streaming chat completion for a masked text-diffusion model. Maps the diffusion canvas hook to
    /// SSE deltas: each denoise step that grows the committed (leading, unmasked) text prefix emits the
    /// newly-decoded suffix as a content delta — analogous to HF's <c>TextDiffusionStreamer</c>. A final
    /// usage chunk + <c>[DONE]</c> close the stream.
    /// </summary>
    private static async Task HandleDiffusionStreamingAsync(
        ChatCompletionRequest request,
        DiffusionTextGenerator generator,
        ServerState state,
        HttpContext httpContext,
        string prompt,
        int targetLength,
        string requestId, string modelId,
        CancellationToken ct,
        DotLLM.Core.Lora.ILoraAdapter? adapter = null)
    {
        httpContext.Response.ContentType = "text/event-stream";
        httpContext.Response.Headers.CacheControl = "no-cache";
        httpContext.Response.Headers.Connection = "keep-alive";

        var roleChunk = new ChatCompletionChunk
        {
            Id = requestId,
            Model = modelId,
            Choices = [new ChatChunkChoiceDto { Delta = new ChatDeltaDto { Role = "assistant" } }],
        };
        await WriteSseChunk(httpContext, roleChunk, ct);

        // The canvas hook fires synchronously on the generation thread. Buffer the decoded-text deltas
        // it produces (see RunDiffusionStreaming) and flush them to the SSE stream after generation
        // completes — the denoise loop is a single blocking call.
        var deltas = new List<string>();

        DiffusionResult? result = null;
        await state.ExecuteAsync(() =>
        {
            result = RunDiffusionStreaming(generator, prompt, targetLength, deltas, adapter);
            return Task.CompletedTask;
        }, ct);

        int streamedChars = 0;
        foreach (var delta in deltas)
        {
            if (delta.Length == 0)
                continue;
            streamedChars += delta.Length;
            var contentChunk = new ChatCompletionChunk
            {
                Id = requestId,
                Model = modelId,
                Choices = [new ChatChunkChoiceDto { Delta = new ChatDeltaDto { Content = delta } }],
            };
            await WriteSseChunk(httpContext, contentChunk, ct);
        }

        // The canvas-prefix deltas only cover the leading contiguous committed run per canvas. If the
        // finished text contains more than was streamed progressively (interior positions committed
        // out of order), emit the remainder so the streamed text matches the non-streaming result.
        string finalText = result!.Text;
        if (finalText.Length > streamedChars && finalText.Length > 0)
        {
            var tailChunk = new ChatCompletionChunk
            {
                Id = requestId,
                Model = modelId,
                Choices = [new ChatChunkChoiceDto { Delta = new ChatDeltaDto { Content = finalText[streamedChars..] } }],
            };
            await WriteSseChunk(httpContext, tailChunk, ct);
        }

        RateLimitMiddleware.GetLease(httpContext)
            ?.ReportActualTokens(result.PromptTokenCount + result.GeneratedTokenCount);

        var finalChunk = new ChatCompletionChunk
        {
            Id = requestId,
            Model = modelId,
            Choices = [new ChatChunkChoiceDto
            {
                Delta = new ChatDeltaDto(),
                FinishReason = RequestConverter.ToFinishReasonString(result.FinishReason),
            }],
            Usage = new UsageDto
            {
                PromptTokens = result.PromptTokenCount,
                CompletionTokens = result.GeneratedTokenCount,
                TotalTokens = result.PromptTokenCount + result.GeneratedTokenCount,
            },
        };
        await WriteSseChunk(httpContext, finalChunk, ct);

        // stream_options.include_usage (#450) — same closing shape as the autoregressive path.
        if (request.WantsUsageChunk)
        {
            await WriteSseChunk(httpContext, BuildUsageChunk(
                requestId, modelId, result.PromptTokenCount, result.GeneratedTokenCount), ct);
        }

        await httpContext.Response.WriteAsync("data: [DONE]\n\n", ct);
        await httpContext.Response.Body.FlushAsync(ct);
    }
}
