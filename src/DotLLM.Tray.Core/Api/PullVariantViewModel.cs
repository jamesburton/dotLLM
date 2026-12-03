namespace DotLLM.Tray.Api;

/// <summary>One choice in the pull dialog's variant dropdown (#2105).</summary>
/// <param name="Spec">The variant spec to send (<c>abliterated</c>, <c>abliterated:kelsey</c>), or null for stock.</param>
/// <param name="Label">The text shown in the dropdown.</param>
/// <param name="Quant">Quant / file family of the base the entry replaces, or null for stock.</param>
/// <param name="Warning">A flag/notes line to show under the dropdown when this choice is selected, or null.</param>
public sealed record PullVariantChoice(string? Spec, string Label, string? Quant, string? Warning)
{
    /// <summary>True for the always-first "stock" choice.</summary>
    public bool IsStock => Spec is null;
}

/// <summary>
/// The pull dialog's variant dropdown, as plain logic (testable without WinForms): builds the choices from the server's variants index and turns the
/// dialog's fields plus the selection into the <c>POST /v1/models/pull</c> request. Stock is always first and is the default; a variant is
/// never selected implicitly.
/// </summary>
public static class PullVariantViewModel
{
    /// <summary>The label of the stock choice.</summary>
    public const string StockLabel = "Stock (no variant)";

    /// <summary>
    /// The dropdown choices: stock first, then each index entry in index order (the preferred producer first). A null or empty list (the server
    /// has none for this base, or could not be reached) leaves only stock.
    /// </summary>
    /// <param name="variants">The entries of <c>GET /v1/models/variants?base=...</c>.</param>
    public static IReadOnlyList<PullVariantChoice> BuildChoices(IEnumerable<TrayVariantInfo>? variants)
    {
        var list = new List<PullVariantChoice> { new(null, StockLabel, null, null) };
        foreach (var v in variants ?? [])
        {
            if (string.IsNullOrWhiteSpace(v.Variant)) continue;
            // A base + LoRA adapter variant (#2111) is the stock base plus a small adapter applied at runtime: the label says so and the adapter's licence is the one shown.
            string label = (v.Adapter is { } ad ? $"{v.Variant} - {v.Quant}, base + LoRA {ad.Repo} x{ad.Scale?.ToString("0.###", System.Globalization.CultureInfo.InvariantCulture)}, {ad.License}"
                    : $"{v.Variant} - {v.Quant}, {v.License}")
                + (v.Downloaded == true ? " (downloaded)" : "")
                + (v.Flags is { Length: > 0 } ? " [!]" : "");
            string? warning = v.Flags is { Length: > 0 }
                ? "Flags: " + string.Join(", ", v.Flags) + (string.IsNullOrWhiteSpace(v.Notes) ? "" : ". " + v.Notes)
                : null;
            list.Add(new PullVariantChoice(v.Variant, label, v.Quant, warning));
        }
        return list;
    }

    /// <summary>
    /// Builds the pull request. Stock needs a repo and a filename (as before); a variant needs only the BASE repo - the file is pinned by the
    /// index, so no filename or revision is ever sent with it.
    /// </summary>
    /// <param name="repoText">The repo box.</param>
    /// <param name="filenameText">The filename box (ignored for a variant).</param>
    /// <param name="choice">The selected dropdown choice; null means stock.</param>
    /// <param name="request">The request, when valid.</param>
    /// <param name="error">Why the fields are not enough, when not.</param>
    /// <returns>True when <paramref name="request"/> can be sent.</returns>
    public static bool TryBuildRequest(string? repoText, string? filenameText, PullVariantChoice? choice,
        out TrayPullRequest? request, out string? error)
    {
        request = null;
        string repo = repoText?.Trim() ?? "";
        if (choice is null || choice.IsStock)
        {
            string file = filenameText?.Trim() ?? "";
            if (repo.Length == 0 || file.Length == 0) { error = "Both a repo id and a filename are required."; return false; }
            request = new TrayPullRequest { RepoId = repo, Filename = file };
            error = null;
            return true;
        }

        if (repo.Length == 0) { error = "A variant needs the base model's repo id."; return false; }
        request = new TrayPullRequest { RepoId = repo, Variant = choice.Spec, Quant = choice.Quant };
        error = null;
        return true;
    }
}
