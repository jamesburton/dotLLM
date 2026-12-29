using System.Text.Json.Serialization;

namespace DotLLM.Cli.Commands;

/// <summary>
/// JSON output DTO for <c>dotllm run --json</c>.
/// Replaces anonymous type to enable AOT-compatible source-generated serialization.
/// </summary>
internal sealed record RunJsonResult
{
    public required string Text { get; init; }
    public required string Prompt { get; init; }
    public required string Model { get; init; }
    public required string Architecture { get; init; }
    public required string FinishReason { get; init; }
    public RunToolCallDto[]? ToolCalls { get; init; }
    public required RunUsageDto Usage { get; init; }
    public required RunTimingsDto Timings { get; init; }
    public required RunMemoryDto Memory { get; init; }
    public RunBackendDto? Backend { get; init; }
}

/// <summary>Backend/decode-path diagnostics: which sampler path ran and CUDA decode-graph status.</summary>
internal sealed record RunBackendDto
{
    public required string SamplerPath { get; init; }

    /// <summary>CUDA decode-graph state (GPU models only); null on CPU/hybrid.</summary>
    public string? DecodeGraph { get; init; }

    /// <summary>The <c>--device</c> value as given (default <c>auto</c>).</summary>
    public string? RequestedDevice { get; init; }

    /// <summary>Device the model actually ran on (<c>cpu</c>, <c>vulkan</c>, <c>gpu:N</c>) - never inferred from the request.</summary>
    public string? ResolvedDevice { get; init; }

    /// <summary>Non-null when <c>auto</c> ended on the CPU (why, and the cost).</summary>
    public string? DeviceWarning { get; init; }
}

/// <summary>Detected tool call in generated output.</summary>
internal sealed record RunToolCallDto
{
    public required string Id { get; init; }
    public required string FunctionName { get; init; }
    public required string Arguments { get; init; }
}

/// <summary>Token usage statistics.</summary>
internal sealed record RunUsageDto
{
    public int PromptTokens { get; init; }
    public int GeneratedTokens { get; init; }
}

/// <summary>Inference timing breakdown.</summary>
internal sealed record RunTimingsDto
{
    public double LoadMs { get; init; }
    public double PrefillMs { get; init; }
    public double DecodeMs { get; init; }
    public double SamplingMs { get; init; }
    public double TotalMs { get; init; }
    public double PrefillTokS { get; init; }
    public double DecodeTokS { get; init; }
    public int GeneratedTokens { get; init; }
    public int SpeculativeDraftTokens { get; init; }
    public int SpeculativeAcceptedTokens { get; init; }
    public float SpeculativeAcceptanceRate { get; init; }

    /// <summary>Per-source counters of the forced / suffix-automaton draft sources (#2290); null when neither source built a planner for the request.</summary>
    public RunDraftSourcesDto? SpeculativeSources { get; init; }
}

/// <summary>Rounds, drafted and accepted draft tokens of the forced and suffix-automaton sources (#2290); the MTP head's own drafts are the remainder of the speculative totals.</summary>
internal sealed record RunDraftSourcesDto
{
    public int ForcedRounds { get; init; }
    public int ForcedDrafted { get; init; }
    public int ForcedAccepted { get; init; }
    public int SuffixRounds { get; init; }
    public int SuffixDrafted { get; init; }
    public int SuffixAccepted { get; init; }
}

/// <summary>Memory usage breakdown.</summary>
internal sealed record RunMemoryDto
{
    public long WeightsBytes { get; init; }

    /// <summary>
    /// Committed bytes holding R4-interleaved copies of the weights. This is memory in addition
    /// to <see cref="WeightsBytes"/> (which is memory-mapped), not a subset of it. 0 when the
    /// model's weights are not repackable.
    /// </summary>
    public long RepackedBytes { get; init; }

    public long ComputeBytes { get; init; }
    public long KvCacheBytes { get; init; }
    public long TotalBytes { get; init; }
}
