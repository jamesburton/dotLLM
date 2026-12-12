using System.Buffers.Binary;
using System.Text.Json;
using DotLLM.Core.Models;
using DotLLM.Engine.Embeddings;
using DotLLM.Server.Models;

namespace DotLLM.Server.Endpoints;

/// <summary>
/// POST /v1/embeddings — OpenAI-compatible embeddings endpoint (issue #451).
/// </summary>
/// <remarks>
/// <para><b>Backend coverage: CPU only.</b> The pooled hidden state comes from
/// <see cref="IEmbeddingModel.ForwardHidden(ReadOnlySpan{int}, ReadOnlySpan{int}, int)"/>, which only the CPU <c>TransformerModel</c>
/// implements. When a Vulkan or CUDA model is loaded this endpoint returns <c>501 Not
/// Implemented</c> rather than silently producing an unvalidated vector. A GPU path is a
/// follow-on.</para>
/// <para>Each input item is its own forward pass with positions <c>0..n-1</c>; sequences are not
/// packed into one batch, because the CPU forward has no per-sequence attention mask.</para>
/// <para>The model's scratch buffers (and its compute thread pool) are shared mutable state, so
/// the request holds <b>both</b> locks that guard the model: <see cref="ServerState.ExecuteAsync(Func{Task}, CancellationToken)"/>
/// against the direct-generator path, and — when a continuous-batch scheduler is active —
/// <c>ContinuousBatchSchedulerService.AcquireModelAsync</c> against its run loop, which drives
/// forward passes outside the request gate by design.</para>
/// </remarks>
public static class EmbeddingsEndpoint
{
    public static void Map(WebApplication app) =>
        app.MapPost("/v1/embeddings", HandleAsync);

    private static async Task HandleAsync(
        EmbeddingRequest request,
        ServerState state,
        HttpContext httpContext)
    {
        var ct = httpContext.RequestAborted;
        var result = await ComputeAsync(state, request, ct);
        if (result.Error is not null)
        {
            await WriteErrorAsync(httpContext, result.Status, result.Error, result.Param, result.Code);
            return;
        }

        bool base64 = result.Base64;
        var data = new EmbeddingData[result.Vectors!.Length];
        for (int i = 0; i < data.Length; i++)
            data[i] = new EmbeddingData
            {
                Index = i,
                Embedding = base64 ? EncodeBase64(result.Vectors[i]) : EncodeFloats(result.Vectors[i]),
            };
        int promptTokens = result.PromptTokens;
        var response = new EmbeddingResponse
        {
            Data = data,
            Model = state.Options.ModelId,
            Usage = new EmbeddingUsage { PromptTokens = promptTokens, TotalTokens = promptTokens },
        };

        await httpContext.Response.WriteAsJsonAsync(
            response, ServerJsonContext.Default.EmbeddingResponse, contentType: null, ct);
    }


    /// <summary>Outcome of <see cref="ComputeAsync"/>: either an HTTP error or the embedding vectors.</summary>
    internal sealed record EmbedResult(int Status, string? Error, float[][]? Vectors, int PromptTokens, bool Base64, string? Param = null, string? Code = null)
    {
        public static EmbedResult Fail(int status, string message, string? param = null, string? code = null) => new(status, message, null, 0, false, param, code);
    }

    /// <summary>
    /// Shared embedding core for <c>/v1/embeddings</c> and ollama's <c>/api/embed</c>: model activation,
    /// validation, pooling, truncation and normalisation. Returns errors rather than writing them so
    /// each surface can use its own error envelope.
    /// </summary>
    internal static async Task<EmbedResult> ComputeAsync(ServerState state, EmbeddingRequest request, CancellationToken ct)
    {
        var (activationError, admittedModelId, view) = await state.ActivateForRequestAsync(request.Model, keepAliveOverride: null, ct);
        if (activationError is not null)
        {
            return EmbedResult.Fail(400, activationError);
        }

        if (!state.IsReady || view.Model is null || view.Tokenizer is null || view.Config is null)
        {
            return EmbedResult.Fail(503, "No model loaded");
        }

        if (view.Model is not IEmbeddingModel preGateModel)
        {
            return EmbedResult.Fail(501, $"The loaded model ({view.Model.GetType().Name}) does not support embedding extraction. "
                + "POST /v1/embeddings is implemented for the CPU backend and, for decoder embedders (Qwen3-Embedding), Vulkan (#1406); "
                + "run the server with --device cpu or --device vulkan to use it.");
        }

        // (#2163) Resolve the request's LoRA adapter exactly as chat does: unknown name or a model that cannot apply adapters -> 400 (lora_not_supported), never the base model's vector.
        DotLLM.Core.Lora.LoraAdapterLease? adapterLease;
        try
        {
            adapterLease = LoraEndpoints.Resolve(request.LoraAdapter, state, view);   // includes LoraAdmission.EnsureSupported: SupportsRuntimeLora + the model's per-site RequireAdapterAcceptable, before any compute
        }
        catch (Exception ex) when (ex is LoraAdapterNotFoundException or DotLLM.Core.Lora.LoraNotSupportedException or DotLLM.Core.Lora.LoraStateConflictException)
        {
            return EmbedResult.Fail(400, ex.Message, "lora_adapter", ex is DotLLM.Core.Lora.LoraNotSupportedException ? DotLLM.Core.Lora.LoraNotSupportedException.ErrorCode : null);
        }
        // #2143: the lease is held until this method returns, i.e. past the last embedding forward on every path below, so an unload cannot dispose the adapter under the request.
        using var heldAdapterLease = adapterLease;
        DotLLM.Core.Lora.ILoraAdapter? adapter = adapterLease?.Adapter;

        // (#2116) admittedModelId and the model/config/tokenizer below are the activated model's, captured together under the gate.
        var config = view.Config;
        int outDims = config.HiddenSize;
        if (request.Dimensions is { } dims)
        {
            if (dims < 1 || dims > config.HiddenSize)
            {
                return EmbedResult.Fail(400, $"'dimensions' must be between 1 and the model's hidden size ({config.HiddenSize}), got {dims}.");
            }
            outDims = dims;
        }

        bool base64;
        switch (request.EncodingFormat)
        {
            case null or "" or "float":
                base64 = false;
                break;
            case "base64":
                base64 = true;
                break;
            default:
                return EmbedResult.Fail(400, $"'encoding_format' must be 'float' or 'base64', got '{request.EncodingFormat}'.");
        }

        PoolingType? requestedPooling = null;
        if (!string.IsNullOrEmpty(request.Pooling))
        {
            requestedPooling = request.Pooling.ToLowerInvariant() switch
            {
                "last" => PoolingType.Last,
                "mean" => PoolingType.Mean,
                "cls" => PoolingType.Cls,
                _ => null,
            };
            if (requestedPooling is null)
            {
                return EmbedResult.Fail(400, $"'pooling' must be 'last', 'mean' or 'cls', got '{request.Pooling}'.");
            }
        }

        var pooling = EmbeddingPooler.Resolve(requestedPooling, preGateModel.DeclaredPoolingType);
        if (pooling is PoolingType.None or PoolingType.Rank)
        {
            return EmbedResult.Fail(400, $"The loaded checkpoint declares pooling type '{pooling}', which this endpoint cannot represent. "
                + "Pass \"pooling\": \"last\" (or \"mean\"/\"cls\") explicitly.");
        }

        var tokenizer = view.Tokenizer;
        // #1398: decoder embedders pooled on the last token need the EOS appended to text inputs.
        var parsed = EmbeddingInputParser.Parse(
            request.Input,
            text => EmbeddingPooler.AppendEos(
                tokenizer.Encode(text).ToArray(), preGateModel.DeclaredPoolingType, preGateModel.AppendsEosForLastPooling, tokenizer.EosTokenId, request.AddEos),
            config.VocabSize);
        if (!parsed.Ok)
        {
            return EmbedResult.Fail(400, parsed.Error!);
        }

        var sequences = parsed.Sequences!;
        int maxSeq = config.MaxSequenceLength;
        for (int i = 0; i < sequences.Count; i++)
        {
            if (sequences[i].Length > maxSeq)
            {
                return EmbedResult.Fail(400, $"'input[{i}]' is {sequences[i].Length} tokens, which exceeds the model's context length of {maxSeq}.");
            }
        }

        bool normalize = request.Normalize ?? true;
        int hiddenSize = config.HiddenSize;

        int promptTokens = 0;
        foreach (var seq in sequences) promptTokens += seq.Length;

        float[][] vectors;
        try
        {
            // (#1405) Requests are coalesced by the batcher: one gate acquisition per batch, sequences run in parallel
            // across cores where the backend supports it. The gate/scheduler-lease/model re-validation rules from
            // ExecuteOnModelAsync (#1023, #461) are unchanged; they are taken once per batch inside the batcher.
            var job = new EmbeddingBatcher.Job(admittedModelId, sequences, pooling, hiddenSize, outDims, normalize, ct, adapter);
            await state.Embeddings.RunAsync(job);
            vectors = job.Vectors;
        }
        catch (NotSupportedException ex)
        {
            return ex is DotLLM.Core.Lora.LoraNotSupportedException
                ? EmbedResult.Fail(400, ex.Message, "lora_adapter", DotLLM.Core.Lora.LoraNotSupportedException.ErrorCode)
                : EmbedResult.Fail(400, ex.Message);
        }
        catch (ModelUnavailableException ex)
        {
            return EmbedResult.Fail(503, ex.Message);
        }

        return new EmbedResult(200, null, vectors, promptTokens, base64);
    }

    /// <summary>Views an f32 CPU tensor's payload as a span. The tensor stays alive for the call.</summary>
    private static unsafe ReadOnlySpan<float> AsSpan(Core.Tensors.ITensor tensor, int length)
        => new((void*)tensor.DataPointer, length);

    private static JsonElement EncodeFloats(float[] vector)
        => JsonSerializer.SerializeToElement(vector, ServerJsonContext.Default.SingleArray);

    /// <summary>
    /// OpenAI's <c>base64</c> encoding is the raw little-endian IEEE-754 float32 payload,
    /// base64-encoded — what <c>numpy.frombuffer(base64.b64decode(s), dtype="float32")</c> reads.
    /// </summary>
    private static JsonElement EncodeBase64(float[] vector)
    {
        var bytes = new byte[vector.Length * sizeof(float)];
        for (int i = 0; i < vector.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * sizeof(float)), vector[i]);

        return JsonSerializer.SerializeToElement(Convert.ToBase64String(bytes), ServerJsonContext.Default.String);
    }

    /// <summary>
    /// Maps an HTTP status onto the matching <see cref="ErrorResponse"/> factory (#452), so the
    /// envelope's <c>error.type</c> agrees with the status code rather than defaulting to one
    /// class for every failure.
    /// </summary>
    private static ErrorResponse ErrorForStatus(int statusCode, string message) => statusCode switch
    {
        StatusCodes.Status404NotFound => ErrorResponse.NotFound(message),
        StatusCodes.Status429TooManyRequests => ErrorResponse.RateLimit(message),
        >= 500 => ErrorResponse.Internal(message),
        _ => ErrorResponse.InvalidRequest(message),
    };

    private static Task WriteErrorAsync(HttpContext httpContext, int statusCode, string message, string? param = null, string? code = null)
    {
        httpContext.Response.StatusCode = statusCode;
        return httpContext.Response.WriteAsJsonAsync(
            param is not null
                ? ErrorResponse.InvalidRequest(message, param: param, code: code)
                : DotLLM.HuggingFace.AmbiguousModelReferenceException.IsMessage(message)
                ? ErrorResponse.InvalidRequest(message, param: "model", code: DotLLM.HuggingFace.AmbiguousModelReferenceException.ErrorCode)
                : DotLLM.HuggingFace.ModelVariantException.CodeForMessage(message) is { } variantCode
                    ? ErrorResponse.InvalidRequest(message, param: "model", code: variantCode)
                    : ErrorForStatus(statusCode, message),
            ServerJsonContext.Default.ErrorResponse,
            contentType: null,
            httpContext.RequestAborted);
    }
}
