using System.ComponentModel;
using DotLLM.HuggingFace;
using Spectre.Console;
using Spectre.Console.Cli;

namespace DotLLM.Cli.Commands;

/// <summary><c>dotllm model variants</c>: lists the curated model variants index (#2105) and which entries are already downloaded.</summary>
internal sealed class ModelVariantsCommand : Command<ModelVariantsCommand.Settings>
{
    public sealed class Settings : CommandSettings
    {
        [CommandArgument(0, "[base]")]
        [Description("Only the variants of this base model (e.g. 'prism-ml/Ternary-Bonsai-2.5-27B-GGUF'). Omit to list every indexed base.")]
        public string? Base { get; set; }
    }

    public override int Execute(CommandContext context, Settings s)
    {
        ModelVariantIndex index;
        try { index = ModelVariantIndex.Load(); }
        catch (ModelVariantException ex)
        {
            AnsiConsole.MarkupLine($"[red]{ex.Message.EscapeMarkup()}[/]");
            return 1;
        }

        var entries = string.IsNullOrWhiteSpace(s.Base) ? index.Entries : index.For(ModelResolver.Parse(s.Base).RepoId ?? s.Base);
        if (entries.Count == 0)
        {
            AnsiConsole.MarkupLine($"[yellow]{index.Describe(s.Base ?? "").EscapeMarkup()}[/]");
            return string.IsNullOrWhiteSpace(s.Base) ? 0 : 1;
        }

        var table = new Table().Border(TableBorder.Rounded);
        table.AddColumn("Base"); table.AddColumn("Quant"); table.AddColumn("--variant"); table.AddColumn("Source repo");
        table.AddColumn("Licence"); table.AddColumn("Local"); table.AddColumn("Flags");
        foreach (var e in entries)
        {
            string local = ModelVariantStore.TryFindRecordedResolved(e) is not null ? "verified" : "-";
            // An adapter entry is the stock base plus a LoRA adapter, applied at runtime (never merged): say so in the source column.
            string source = e.Adapter is { } ad ? $"base + LoRA {ad.Repo} (x{ad.Scale.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture)})" : e.Repo;
            string licence = e.Adapter is { } ad2 ? ad2.License : e.License;
            table.AddRow(e.Base.EscapeMarkup(), e.Quant.EscapeMarkup(), $"[bold]{e.Spec.EscapeMarkup()}[/]", source.EscapeMarkup(),
                licence.EscapeMarkup(), local, string.Join(", ", e.Flags).EscapeMarkup());
        }
        AnsiConsole.Write(table);
        foreach (var e in entries.Where(e => e.Notes is not null))
            AnsiConsole.MarkupLine($"[grey]{e.Spec.EscapeMarkup()} ({(e.Adapter?.Repo ?? e.Repo).EscapeMarkup()}):[/] {e.Notes!.EscapeMarkup()}");
        AnsiConsole.MarkupLine($"[grey]Override or extend the index with {ModelVariantIndex.OverridePath.EscapeMarkup()}. Stock is always the default; a variant is used only when you ask for it.[/]");
        return 0;
    }
}
