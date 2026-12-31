using DotLLM.HuggingFace;
using Spectre.Console;

namespace DotLLM.Cli.Commands;

/// <summary>
/// Resolves a GGUF file argument to a local file path. Accepts either a direct file path,
/// a HuggingFace repo ID (e.g., "Qwen/Qwen3-0.6B-GGUF"), or a repo ID with filename
/// (e.g., "bartowski/Llama-3.2-3B-Instruct-GGUF/Llama-3.2-3B-Instruct-Q8_0.gguf").
/// </summary>
internal static class GgufFileResolver
{
    /// <summary>
    /// Resolves the argument to a local .gguf file path via <see cref="ModelResolver"/>: a path, <c>owner/repo[:tag]</c>,
    /// <c>owner/repo/file.gguf</c>, <c>hf.co/...</c> or a bare local name; models in the Hugging Face hub cache are found too.
    /// When nothing local matches and <paramref name="allowPull"/> is set, a Hub reference is downloaded (resumable, with progress).
    /// Returns null and prints an error if resolution fails.
    /// </summary>
    /// <param name="fileArg">File path, repo ID (optionally with :tag or /filename), or local model name.</param>
    /// <param name="quant">Optional quantization filter (e.g., "Q8_0"); equivalent to a <c>:tag</c>.</param>
    /// <param name="allowPull">Download a missing Hub model instead of failing (ollama-style <c>run</c> behaviour).</param>
    /// <param name="variant">
    /// Variant tag from the model variants index (<c>--variant</c>, #2105). When set, <paramref name="fileArg"/> names the BASE model and the
    /// pinned variant file is resolved instead (verified, downloaded when <paramref name="allowPull"/>); a missing variant is an error, never stock.
    /// </param>
    public static string? Resolve(string fileArg, string? quant = null, bool allowPull = false, string? variant = null)
    {
        if (!string.IsNullOrWhiteSpace(variant))
            return ResolveVariant(fileArg, quant, variant, allowPull);

        // Neutrino-2 (#2511): a directory, a .weights container, or the Hub id of Fermion's release resolves to its directory (no GGUF, never a download).
        if (DotLLM.Models.Neutrino2.Neutrino2Resolver.TryResolve(fileArg, out var neutrino, out string? neutrinoError))
        {
            if (neutrino is not null) return neutrino.Directory;
            AnsiConsole.MarkupLine($"[red]{Markup.Escape(neutrinoError!)}[/]");
            return null;
        }

        if (File.Exists(fileArg))
            return Path.GetFullPath(fileArg);

        string? local;
        try
        {
            local = ModelResolver.ResolveLocal(fileArg, quant, includeOllama: true);
        }
        catch (AmbiguousModelReferenceException ex)
        {
            // (#1021) Several local models share this name: list them rather than load whichever is largest.
            PrintAmbiguous(ex);
            return null;
        }

        if (local is not null)
            return local;

        var reference = ModelResolver.Parse(fileArg);
        if (reference.IsRepo && allowPull)
        {
            try
            {
                return PullWithProgress(reference, quant);
            }
            catch (Exception ex) when (ex is HttpRequestException or InvalidOperationException or IOException)
            {
                AnsiConsole.MarkupLine($"[red]Could not pull {fileArg.EscapeMarkup()}:[/] {ex.Message.EscapeMarkup()}");
                return null;
            }
        }

        if (!reference.IsRepo && allowPull && OllamaRef.TryParse(fileArg) is { } ollamaRef)
        {
            try { return PullOllamaWithProgress(ollamaRef); }
            catch (Exception ex) when (ex is HttpRequestException or InvalidOperationException or IOException)
            {
                AnsiConsole.MarkupLine($"[red]Could not pull {fileArg.EscapeMarkup()}:[/] {ex.Message.EscapeMarkup()}");
                return null;
            }
        }

        AnsiConsole.MarkupLine($"[red]Model not found locally:[/] {fileArg.EscapeMarkup()}");
        AnsiConsole.MarkupLine(reference.IsRepo
            ? $"[grey]Download it with:[/] dotllm model pull {fileArg.EscapeMarkup()}"
            : "[grey]Pass a .gguf path, an 'owner/repo' or 'owner/repo:quant' Hugging Face reference, or the name of a model from 'dotllm model list'.[/]");
        return null;
    }

    /// <summary>
    /// Resolves <paramref name="baseReference"/> + <paramref name="variant"/> through the variants index to the verified local file (downloading
    /// and sha256-checking it when <paramref name="allowPull"/>). Prints the failure and returns null when the variant does not exist.
    /// A "base + LoRA adapter" variant is two files, so this path-only form refuses it (it would silently run stock): use
    /// <see cref="ResolveVariantFull"/>.
    /// </summary>
    internal static string? ResolveVariant(string baseReference, string? quant, string variant, bool allowPull)
    {
        var r = ResolveVariantFull(baseReference, quant, variant, allowPull);
        if (r is null) return null;
        if (r.AdapterPath is not null)
        {
            AnsiConsole.MarkupLine($"[red]Variant '{r.Entry.Spec.EscapeMarkup()}' is the stock base plus a LoRA adapter; this command takes a single model file and would run the stock model without the adapter.[/]");
            return null;
        }
        return r.ModelPath;
    }

    /// <summary>
    /// <see cref="ResolveVariant"/> for commands that can apply an adapter: the file to load, plus the adapter file for a "base + adapter"
    /// variant (both verified against their pins).
    /// </summary>
    internal static ResolvedVariant? ResolveVariantFull(string baseReference, string? quant, string variant, bool allowPull)
    {
        try
        {
            var v = ModelVariantIndex.SelectFor(baseReference, quant, variant);
            AnsiConsole.MarkupLine($"[grey]Variant[/] [bold]{v.Spec.EscapeMarkup()}[/] [grey]of {v.Base.EscapeMarkup()} ({v.Quant.EscapeMarkup()}): {v.Repo.EscapeMarkup()}/{v.File.EscapeMarkup()} @ {v.Revision[..8]}, {v.License.EscapeMarkup()}[/]");
            if (v.Adapter is { } ad)
                AnsiConsole.MarkupLine($"[grey]  + LoRA adapter {ad.Repo.EscapeMarkup()}/{ad.File.EscapeMarkup()} @ {ad.Revision[..8]}, {ad.License.EscapeMarkup()}, scale {ad.Scale.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture)} (applied at runtime, never merged)[/]");
            foreach (string flag in v.Flags)
                AnsiConsole.MarkupLine($"[yellow]Flag {flag.EscapeMarkup()}:[/] {(v.Notes ?? "see the variants index").EscapeMarkup()}");

            if (ModelVariantStore.FindResolvedLocal(v) is { } local) return local;
            if (!allowPull)
                throw new ModelVariantNotDownloadedException($"Variant '{v.Spec}' of '{v.Base}' is not downloaded. Download it with `dotllm model pull {v.Base}:{v.Quant} --variant {v.Spec}`.");

            string? warning = null;
            var resolved = AnsiConsole.Progress()
                .AutoClear(false)
                .Columns(new TaskDescriptionColumn(), new ProgressBarColumn(), new PercentageColumn(), new TransferSpeedColumn(), new RemainingTimeColumn())
                .Start(ctx =>
                {
                    var task = ctx.AddTask("[green]downloading[/]", maxValue: 100);
                    long? lastTotal = null;
                    var progress = new Progress<(long bytesDownloaded, long? totalBytes)>(p =>
                    {
                        if (!p.totalBytes.HasValue) return;
                        if (lastTotal != p.totalBytes.Value) { task.MaxValue = p.totalBytes.Value; lastTotal = p.totalBytes.Value; }
                        task.Value = p.bytesDownloaded;
                    });
                    return ModelVariantStore.EnsureResolvedAsync(v, allowPull: true, null, progress, CancellationToken.None, warn: w => warning = w).GetAwaiter().GetResult();
                });
            if (warning is not null) AnsiConsole.MarkupLine($"[bold yellow]WARNING:[/] {warning.EscapeMarkup()}");
            AnsiConsole.MarkupLine($"[green]Verified sha256[/] [grey]{v.Sha256.EscapeMarkup()}[/]" + (v.Adapter is { } a ? $" [grey](adapter {a.Sha256.EscapeMarkup()})[/]" : ""));
            return resolved;
        }
        catch (Exception ex) when (ex is ModelVariantException or HttpRequestException or IOException or InsufficientDiskSpaceException)
        {
            AnsiConsole.MarkupLine($"[red]{ex.Message.EscapeMarkup()}[/]");
            return null;
        }
    }

    /// <summary>Prints an ambiguous-name error with one candidate id per line (#1021).</summary>
    internal static void PrintAmbiguous(AmbiguousModelReferenceException ex)
    {
        AnsiConsole.MarkupLine($"[red]Model name '{ex.Reference.EscapeMarkup()}' is ambiguous[/] - it matches {ex.Candidates.Count} local models. Use one of:");
        foreach (string id in ex.Candidates)
            AnsiConsole.MarkupLine($"  {id.EscapeMarkup()}");
    }

    internal static string PullOllamaWithProgress(OllamaRef reference)
    {
        using var registry = new OllamaRegistry();
        AnsiConsole.MarkupLine($"[grey]Not found locally - pulling[/] [bold]{reference.ToString().EscapeMarkup()}[/] [grey]from the ollama registry[/]");
        return AnsiConsole.Progress()
            .AutoClear(false)
            .Columns(new TaskDescriptionColumn(), new ProgressBarColumn(), new PercentageColumn(), new TransferSpeedColumn(), new RemainingTimeColumn())
            .Start(ctx =>
            {
                var task = ctx.AddTask("[green]downloading[/]", maxValue: 100);
                long? lastTotal = null;
                var progress = new Progress<(long bytesDownloaded, long? totalBytes)>(p =>
                {
                    if (!p.totalBytes.HasValue) return;
                    if (lastTotal != p.totalBytes.Value) { task.MaxValue = p.totalBytes.Value; lastTotal = p.totalBytes.Value; }
                    task.Value = p.bytesDownloaded;
                });
                return ModelResolver.PullOllamaAsync(reference, registry, progress, CancellationToken.None).GetAwaiter().GetResult();
            });
    }

    private static string PullWithProgress(ModelReference reference, string? quant)
    {
        using var client = new HuggingFaceClient();
        using var downloader = new HuggingFaceDownloader();
        string tag = (quant ?? reference.Tag) is { } t ? ":" + t : "";
        AnsiConsole.MarkupLine($"[grey]Not found locally - pulling[/] [bold]{(reference.RepoId + tag).EscapeMarkup()}[/]");
        return AnsiConsole.Progress()
            .AutoClear(false)
            .Columns(new TaskDescriptionColumn(), new ProgressBarColumn(), new PercentageColumn(), new TransferSpeedColumn(), new RemainingTimeColumn())
            .Start(ctx =>
            {
                var task = ctx.AddTask("[green]downloading[/]", maxValue: 100);
                long? lastTotal = null;
                var progress = new Progress<(long bytesDownloaded, long? totalBytes)>(p =>
                {
                    if (!p.totalBytes.HasValue) return;
                    if (lastTotal != p.totalBytes.Value) { task.MaxValue = p.totalBytes.Value; lastTotal = p.totalBytes.Value; }
                    task.Value = p.bytesDownloaded;
                });
                return ModelResolver.PullAsync(reference, quant, client, downloader, progress, CancellationToken.None).GetAwaiter().GetResult();
            });
    }

    /// <summary>
    /// Tries to resolve an "owner/repo/file.gguf" path to a local file.
    /// Returns null if the argument doesn't match this form or the file doesn't exist.
    /// </summary>
    private static string? TryResolveRepoFile(string modelsDir, string fileArg)
    {
        // Need at least 3 segments: owner / repo / filename
        var parts = fileArg.Split('/');
        if (parts.Length < 3)
            return null;

        // owner/repo is the first two segments, the rest is the filename (could contain /).
        string owner = parts[0];
        string repo = parts[1];
        string fileName = string.Join(Path.DirectorySeparatorChar.ToString(), parts[2..]);

        string candidatePath = Path.Combine(modelsDir, owner, repo, fileName);
        return File.Exists(candidatePath) ? Path.GetFullPath(candidatePath) : null;
    }
}
