namespace DotLLM.Cli.Commands;

/// <summary>JSON output DTO for <c>dotllm list --json</c> / <c>dotllm model list --json</c>.</summary>
internal sealed record ModelListJsonResult
{
    public required int Version { get; init; }
    public required ModelListJsonModel[] Models { get; init; }
    public required ModelListJsonProfile[] Profiles { get; init; }
    /// <summary>"Base + LoRA adapter" variants (#2111) whose base file and adapter are both on disk and verified; each is a servable model id that exists as no single file.</summary>
    public ModelListJsonAdapterVariant[]? AdapterVariants { get; init; }
}

/// <summary>A downloaded "base + LoRA adapter" variant: the stock base file plus an adapter GGUF applied at runtime.</summary>
internal sealed record ModelListJsonAdapterVariant
{
    /// <summary>The model id to serve/request (the stock base's id plus the variant suffix; never the stock id).</summary>
    public required string Id { get; init; }
    /// <summary>Variant tag, <c>tag</c> or <c>tag:source</c>.</summary>
    public required string Variant { get; init; }
    /// <summary>Base model repo the adapter applies to.</summary>
    public required string Base { get; init; }
    /// <summary>Quant of the base file.</summary>
    public required string Quant { get; init; }
    /// <summary>Path of the stock base file.</summary>
    public required string BasePath { get; init; }
    /// <summary>Path of the adapter GGUF.</summary>
    public required string AdapterPath { get; init; }
    /// <summary>Default adapter scale.</summary>
    public required double Scale { get; init; }
}

/// <summary>One locally available GGUF file.</summary>
internal sealed record ModelListJsonModel
{
    public required string Repo { get; init; }
    public required string Filename { get; init; }
    /// <summary>Quantization parsed from the file name, or <c>-</c> when it carries none.</summary>
    public required string Quant { get; init; }
    public required long SizeBytes { get; init; }
    public required string Path { get; init; }
    /// <summary>Last-write time of the file, ISO 8601.</summary>
    public required string DownloadedAt { get; init; }
    /// <summary>Variant tag (e.g. <c>abliterated</c>, or <c>abliterated:kelsey</c>) recorded when the file was pulled with --variant; null for a stock file.</summary>
    public string? Variant { get; init; }
}

/// <summary>One model profile (<c>dotllm model create</c>).</summary>
internal sealed record ModelListJsonProfile
{
    public required string Name { get; init; }
    public string? From { get; init; }
    public string? Device { get; init; }
}
