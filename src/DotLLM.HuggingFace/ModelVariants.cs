using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace DotLLM.HuggingFace;

// Model variants index (#2105): a curated, pinned list of alternative builds of a base model (e.g. an "abliterated" Bonsai 2.5).
// A variant is never chosen implicitly: it is requested by tag (--variant / a profile's `variant` / the pull request's `variant`), it is
// selected by the entry's pinned repo + filename + revision (never by the quant-substring heuristic of ModelResolver.ChooseRemoteFile),
// and the downloaded bytes are checked against the entry's sha256.

/// <summary>Base class of every variant failure; <see cref="Code"/> is the stable machine-readable error code.</summary>
public class ModelVariantException : Exception
{
    /// <summary>Creates the exception.</summary>
    /// <param name="code">Stable error code (<c>variant_not_found</c>, ...).</param>
    /// <param name="message">Human-readable message.</param>
    public ModelVariantException(string code, string message) : base(message) => Code = code;

    /// <summary>Stable machine-readable error code.</summary>
    public string Code { get; }

    /// <summary>
    /// The error code of a variant failure that only survives as a message string (the server's activation path returns strings, not exceptions),
    /// or null when <paramref name="message"/> is not a variant message. The messages of this family start with fixed prefixes.
    /// </summary>
    /// <param name="message">An activation error message.</param>
    public static string? CodeForMessage(string? message)
    {
        if (message is null) return null;
        if (message.StartsWith("No variant", StringComparison.Ordinal) || message.StartsWith("--variant ", StringComparison.Ordinal)) return "variant_not_found";
        if (message.StartsWith("sha256 mismatch for variant", StringComparison.Ordinal)) return "variant_checksum_mismatch";
        if (message.StartsWith("The variants index", StringComparison.Ordinal) || message.StartsWith("Cannot read the variants override", StringComparison.Ordinal)) return "variant_index_invalid";
        return null;
    }
}

/// <summary>The index (embedded or the user's override) is malformed.</summary>
public sealed class ModelVariantIndexException(string message) : ModelVariantException("variant_index_invalid", message);

/// <summary>The requested variant is not in the index for that base model / quant. The message lists what is available.</summary>
public sealed class ModelVariantNotFoundException(string message) : ModelVariantException("variant_not_found", message);

/// <summary>A variant file's sha256 differs from the pinned one.</summary>
public sealed class ModelVariantChecksumException(string message) : ModelVariantException("variant_checksum_mismatch", message);

/// <summary>The variant is indexed but not on disk, and this call may not download it.</summary>
public sealed class ModelVariantNotDownloadedException(string message) : ModelVariantException("model_not_found", message);

/// <summary>One validated index entry: a pinned file of a variant of a base model.</summary>
public sealed record ModelVariant
{
    /// <summary>Base model repo (the stock model this is a variant of), e.g. <c>prism-ml/Ternary-Bonsai-2.5-27B-GGUF</c>.</summary>
    public required string Base { get; init; }

    /// <summary>Quant / file family of the base this entry replaces, e.g. <c>PQ2_0-mtp</c>.</summary>
    public required string Quant { get; init; }

    /// <summary>Variant tag, e.g. <c>abliterated</c>.</summary>
    public required string Tag { get; init; }

    /// <summary>Short name of the producer when several entries share a tag (<c>heretic</c>, <c>kelsey</c>); empty when unique.</summary>
    public required string Source { get; init; }

    /// <summary>Repo the file is downloaded from.</summary>
    public required string Repo { get; init; }

    /// <summary>Exact file name in <see cref="Repo"/>.</summary>
    public required string File { get; init; }

    /// <summary>Pinned git revision (commit) of <see cref="Repo"/>.</summary>
    public required string Revision { get; init; }

    /// <summary>Pinned sha256 (lower-case hex) of the file.</summary>
    public required string Sha256 { get; init; }

    /// <summary>File size in bytes when known.</summary>
    public long? SizeBytes { get; init; }

    /// <summary>SPDX-style licence id.</summary>
    public required string License { get; init; }

    /// <summary>How the variant was made (free text), or null.</summary>
    public string? Method { get; init; }

    /// <summary>Free-text notes shown next to the entry, or null.</summary>
    public string? Notes { get; init; }

    /// <summary>Short machine flags (e.g. <c>empty-greedy-replies</c>) shown as warnings.</summary>
    public IReadOnlyList<string> Flags { get; init; } = [];

    /// <summary><c>tag</c> or <c>tag:source</c>: the spec that selects exactly this entry.</summary>
    public string Spec => Source.Length == 0 ? Tag : Tag + ":" + Source;

    /// <summary>Identity within an index (used to merge an override).</summary>
    internal string Key => $"{Base}|{Quant}|{Tag}|{Source}".ToLowerInvariant();
}

/// <summary>JSON shape of one index entry. Every member is nullable with no initialiser (source-generated JSON drops them on <c>init</c>).</summary>
public sealed record ModelVariantDto
{
    /// <summary>Base model repo.</summary>
    [JsonPropertyName("base")] public string? Base { get; init; }
    /// <summary>Quant / file family.</summary>
    [JsonPropertyName("quant")] public string? Quant { get; init; }
    /// <summary>Variant tag.</summary>
    [JsonPropertyName("variant")] public string? Variant { get; init; }
    /// <summary>Producer short name (optional).</summary>
    [JsonPropertyName("source")] public string? Source { get; init; }
    /// <summary>Download repo.</summary>
    [JsonPropertyName("repo")] public string? Repo { get; init; }
    /// <summary>File name.</summary>
    [JsonPropertyName("file")] public string? File { get; init; }
    /// <summary>Pinned revision.</summary>
    [JsonPropertyName("revision")] public string? Revision { get; init; }
    /// <summary>Pinned sha256.</summary>
    [JsonPropertyName("sha256")] public string? Sha256 { get; init; }
    /// <summary>Size in bytes.</summary>
    [JsonPropertyName("size_bytes")] public long? SizeBytes { get; init; }
    /// <summary>Licence.</summary>
    [JsonPropertyName("license")] public string? License { get; init; }
    /// <summary>Method.</summary>
    [JsonPropertyName("method")] public string? Method { get; init; }
    /// <summary>Notes.</summary>
    [JsonPropertyName("notes")] public string? Notes { get; init; }
    /// <summary>Flags.</summary>
    [JsonPropertyName("flags")] public string[]? Flags { get; init; }
}

/// <summary>JSON shape of the index file.</summary>
public sealed record ModelVariantIndexFile
{
    /// <summary>Schema version (1).</summary>
    [JsonPropertyName("version")] public int? Version { get; init; }
    /// <summary>The entries, most-preferred first within a (base, quant, variant).</summary>
    [JsonPropertyName("variants")] public ModelVariantDto[]? Variants { get; init; }
}

/// <summary>
/// The sidecar written next to a downloaded variant (<c>{mirror path}.dotllm.json</c>): what the file is and the sha256 it was verified
/// against, so listings can show the variant and later loads need not re-hash 7 GB.
/// </summary>
public sealed record ModelVariantRecord
{
    /// <summary>Base model repo.</summary>
    [JsonPropertyName("base")] public string? Base { get; init; }
    /// <summary>Quant / file family.</summary>
    [JsonPropertyName("quant")] public string? Quant { get; init; }
    /// <summary>Variant tag.</summary>
    [JsonPropertyName("variant")] public string? Variant { get; init; }
    /// <summary>Producer short name.</summary>
    [JsonPropertyName("source")] public string? Source { get; init; }
    /// <summary>Repo.</summary>
    [JsonPropertyName("repo")] public string? Repo { get; init; }
    /// <summary>File.</summary>
    [JsonPropertyName("file")] public string? File { get; init; }
    /// <summary>Pinned revision.</summary>
    [JsonPropertyName("revision")] public string? Revision { get; init; }
    /// <summary>The verified sha256.</summary>
    [JsonPropertyName("sha256")] public string? Sha256 { get; init; }
    /// <summary>File size when verified.</summary>
    [JsonPropertyName("size_bytes")] public long? SizeBytes { get; init; }
    /// <summary>Licence.</summary>
    [JsonPropertyName("license")] public string? License { get; init; }
    /// <summary>Flags of the index entry at verification time.</summary>
    [JsonPropertyName("flags")] public string[]? Flags { get; init; }
    /// <summary>When it was verified (ISO 8601).</summary>
    [JsonPropertyName("verified_at")] public string? VerifiedAt { get; init; }

    /// <summary><c>tag</c> or <c>tag:source</c>, or null for a record without a variant.</summary>
    [JsonIgnore]
    public string? Spec => string.IsNullOrEmpty(Variant) ? null : string.IsNullOrEmpty(Source) ? Variant : Variant + ":" + Source;
}

[JsonSourceGenerationOptions(WriteIndented = true, DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull, PropertyNameCaseInsensitive = true,
    ReadCommentHandling = JsonCommentHandling.Skip, AllowTrailingCommas = true)]
[JsonSerializable(typeof(ModelVariantIndexFile))]
[JsonSerializable(typeof(ModelVariantRecord))]
internal partial class ModelVariantJsonContext : JsonSerializerContext;

/// <summary>The curated variants index: embedded in the build, overridable by <c>~/.dotllm/variants.json</c>.</summary>
public sealed class ModelVariantIndex
{
    /// <summary>Name of the embedded resource.</summary>
    internal const string ResourceName = "model-variants.json";

    /// <summary>All entries, in preference order.</summary>
    public IReadOnlyList<ModelVariant> Entries { get; }

    /// <summary>Creates an index over validated entries.</summary>
    /// <param name="entries">The entries.</param>
    public ModelVariantIndex(IReadOnlyList<ModelVariant> entries) => Entries = entries;

    /// <summary>The user override path: <c>DOTLLM_VARIANTS_FILE</c>, else <c>~/.dotllm/variants.json</c>.</summary>
    public static string OverridePath
    {
        get
        {
            string? env = Environment.GetEnvironmentVariable("DOTLLM_VARIANTS_FILE");
            return !string.IsNullOrWhiteSpace(env) ? env
                : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "variants.json");
        }
    }

    /// <summary>The index built into this assembly.</summary>
    public static ModelVariantIndex Embedded()
    {
        using var s = typeof(ModelVariantIndex).Assembly.GetManifestResourceStream(ResourceName)
            ?? throw new ModelVariantIndexException($"The embedded '{ResourceName}' is missing from the build.");
        using var r = new StreamReader(s, Encoding.UTF8);
        return Parse(r.ReadToEnd(), "embedded " + ResourceName);
    }

    /// <summary>
    /// The effective index: the embedded one, with the override file (when it exists) merged over it. An override entry with the same
    /// base, quant, tag and source replaces the embedded one; others are appended. A malformed override is an error, never ignored.
    /// </summary>
    /// <param name="overridePath">Override file; <see cref="OverridePath"/> when null.</param>
    /// <param name="embeddedJson">Replaces the embedded resource (tests).</param>
    /// <exception cref="ModelVariantIndexException">An index is malformed.</exception>
    public static ModelVariantIndex Load(string? overridePath = null, string? embeddedJson = null)
    {
        var embedded = embeddedJson is null ? Embedded() : Parse(embeddedJson, "embedded index");
        string path = overridePath ?? OverridePath;
        if (!File.Exists(path)) return embedded;
        string text;
        try { text = File.ReadAllText(path); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        { throw new ModelVariantIndexException($"Cannot read the variants override '{path}': {ex.Message}"); }
        return Merge(embedded, Parse(text, path));
    }

    /// <summary>Merges <paramref name="user"/> over <paramref name="baseIndex"/> (replace by key, in place; new keys appended).</summary>
    public static ModelVariantIndex Merge(ModelVariantIndex baseIndex, ModelVariantIndex user)
    {
        var list = baseIndex.Entries.ToList();
        foreach (var u in user.Entries)
        {
            int i = list.FindIndex(e => e.Key == u.Key);
            if (i >= 0) list[i] = u; else list.Add(u);
        }
        RequireUnambiguousSpecs(list, "merged variants index (embedded + override)");
        return new ModelVariantIndex(list);
    }

    /// <summary>Parses and validates an index document.</summary>
    /// <param name="json">The JSON text.</param>
    /// <param name="origin">Where it came from, for error messages.</param>
    /// <exception cref="ModelVariantIndexException">Malformed JSON, an unknown version, or an invalid entry.</exception>
    public static ModelVariantIndex Parse(string json, string origin)
    {
        ModelVariantIndexFile? file;
        try { file = JsonSerializer.Deserialize(json, ModelVariantJsonContext.Default.ModelVariantIndexFile); }
        catch (JsonException ex) { throw new ModelVariantIndexException($"The variants index '{origin}' is not valid JSON: {ex.Message}"); }
        if (file is null) throw new ModelVariantIndexException($"The variants index '{origin}' is empty.");
        if (file.Version is not 1) throw new ModelVariantIndexException($"The variants index '{origin}' has unsupported version {file.Version?.ToString() ?? "(none)"}; expected 1.");

        var entries = new List<ModelVariant>();
        var seen = new HashSet<string>();
        int n = 0;
        foreach (var d in file.Variants ?? [])
        {
            n++;
            string at = $"entry #{n} of '{origin}'";
            string Req(string? v, string name) => string.IsNullOrWhiteSpace(v)
                ? throw new ModelVariantIndexException($"{at} has no '{name}'.") : v.Trim();
            string sha = Req(d.Sha256, "sha256").ToLowerInvariant();
            if (sha.Length != 64 || !sha.All(Uri.IsHexDigit))
                throw new ModelVariantIndexException($"{at}: sha256 must be 64 hex characters.");
            string rev = Req(d.Revision, "revision").ToLowerInvariant();
            if (!CommitRx.IsMatch(rev))
                throw new ModelVariantIndexException($"{at}: revision '{rev}' must be a pinned 40-character lower-case hex commit (not a branch name or a path).");
            string tag = Req(d.Variant, "variant");
            if (tag.Contains(':') || tag.Contains(' ')) throw new ModelVariantIndexException($"{at}: variant '{tag}' must not contain ':' or spaces.");
            string source = d.Source?.Trim() ?? "";
            if (source.Contains(':') || source.Contains(' ')) throw new ModelVariantIndexException($"{at}: source '{source}' must not contain ':' or spaces.");
            string file1 = Req(d.File, "file");
            if (!IsSafeRepoFile(file1))
                throw new ModelVariantIndexException($"{at}: file '{file1}' must be '/'-separated names of letters, digits, '.', '_' and '-' only (no '..', drive, stream or empty segments).");
            string baseRepo = Req(d.Base, "base"), repo = Req(d.Repo, "repo");
            if (!IsSafeRepoId(baseRepo)) throw new ModelVariantIndexException($"{at}: base '{baseRepo}' is not a Hugging Face repo id (owner/name).");
            if (!IsSafeRepoId(repo)) throw new ModelVariantIndexException($"{at}: repo '{repo}' is not a Hugging Face repo id (owner/name).");
            var v = new ModelVariant
            {
                Base = baseRepo, Quant = Req(d.Quant, "quant"), Tag = tag, Source = source,
                Repo = repo, File = file1, Revision = rev, Sha256 = sha, SizeBytes = d.SizeBytes,
                License = Req(d.License, "license"), Method = d.Method, Notes = d.Notes, Flags = d.Flags ?? [],
            };
            if (!seen.Add(v.Key)) throw new ModelVariantIndexException($"{at} duplicates an earlier entry (same base, quant, variant and source).");
            entries.Add(v);
        }
        RequireUnambiguousSpecs(entries, origin);
        return new ModelVariantIndex(entries);
    }

    private static readonly System.Text.RegularExpressions.Regex CommitRx = new("^[0-9a-f]{40}$", System.Text.RegularExpressions.RegexOptions.Compiled, TimeSpan.FromSeconds(2));
    private static readonly System.Text.RegularExpressions.Regex RepoIdRx = new(@"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$", System.Text.RegularExpressions.RegexOptions.Compiled, TimeSpan.FromSeconds(2));
    private static readonly System.Text.RegularExpressions.Regex FileSegmentRx = new(@"^[A-Za-z0-9_][A-Za-z0-9_.-]*$", System.Text.RegularExpressions.RegexOptions.Compiled, TimeSpan.FromSeconds(2));

    /// <summary>True for an <c>owner/name</c> Hugging Face repo id with no <c>..</c> (the id becomes folder names under the model stores).</summary>
    internal static bool IsSafeRepoId(string id) => RepoIdRx.IsMatch(id) && !id.Contains("..", StringComparison.Ordinal);

    /// <summary>True for a repo-relative file path of '/'-separated plain segments (no <c>..</c>, drive letters, NTFS <c>:stream</c> or backslashes).</summary>
    internal static bool IsSafeRepoFile(string file) =>
        file.Split('/').All(seg => seg.Length > 0 && FileSegmentRx.IsMatch(seg) && !seg.Contains("..", StringComparison.Ordinal));

    /// <summary>
    /// Entries that share base, quant and tag must each name a <c>source</c>: a source-less entry's spec would be the bare tag, which selects the
    /// first entry of the group instead, so the source-less one could never be chosen (and would silently shadow its siblings' order).
    /// </summary>
    private static void RequireUnambiguousSpecs(IReadOnlyList<ModelVariant> entries, string origin)
    {
        foreach (var g in entries.GroupBy(e => $"{e.Base}|{e.Quant}|{e.Tag}".ToLowerInvariant()))
        {
            if (g.Count() > 1 && g.Any(e => e.Source.Length == 0))
                throw new ModelVariantIndexException(
                    $"The variants index '{origin}' has {g.Count()} entries for {g.First().Base} / {g.First().Quant} / '{g.First().Tag}' and one has no 'source': " +
                    "give every entry of a shared tag its own 'source' so each can be selected as tag:source.");
        }
    }

    /// <summary>Entries for a base repo (case-insensitive), in index order.</summary>
    public IReadOnlyList<ModelVariant> For(string baseRepo) =>
        Entries.Where(e => e.Base.Equals(baseRepo, StringComparison.OrdinalIgnoreCase)).ToList();

    /// <summary>
    /// Selects the entry for <paramref name="variantSpec"/> (<c>tag</c> or <c>tag:source</c>) on <paramref name="baseRepo"/>, restricted to
    /// <paramref name="quant"/> when given. When several entries match, the first in index order wins (the index lists the preferred one first).
    /// </summary>
    /// <exception cref="ModelVariantNotFoundException">Nothing matches; the message lists the variants that exist for the base.</exception>
    public ModelVariant Select(string baseRepo, string? quant, string variantSpec)
    {
        string spec = variantSpec.Trim();
        int colon = spec.IndexOf(':');
        string tag = colon < 0 ? spec : spec[..colon];
        string? source = colon < 0 ? null : spec[(colon + 1)..];
        var hits = For(baseRepo).Where(e => e.Tag.Equals(tag, StringComparison.OrdinalIgnoreCase)
            && (quant is null || e.Quant.Equals(quant, StringComparison.OrdinalIgnoreCase))
            && (source is null || e.Source.Equals(source, StringComparison.OrdinalIgnoreCase))).ToList();
        if (hits.Count > 0) return hits[0];
        throw new ModelVariantNotFoundException(
            $"No variant '{variantSpec}' for '{baseRepo}'" + (quant is null ? "" : $" in quant '{quant}'") + ". " + Describe(baseRepo));
    }

    /// <summary>Human-readable list of the variants known for <paramref name="baseRepo"/> (or a note that there are none).</summary>
    public string Describe(string baseRepo)
    {
        var list = For(baseRepo);
        if (list.Count == 0)
        {
            var bases = Entries.Select(e => e.Base).Distinct(StringComparer.OrdinalIgnoreCase).ToList();
            return $"No variants are indexed for '{baseRepo}'." + (bases.Count == 0 ? "" : " Models with variants: " + string.Join(", ", bases) + ".");
        }
        var sb = new StringBuilder("Available variants for '").Append(baseRepo).Append("': ");
        sb.Append(string.Join("; ", list.Select(e =>
            $"--variant {e.Spec} (quant {e.Quant}, from {e.Repo}, {e.License}" + (e.Flags.Count > 0 ? ", flags: " + string.Join("/", e.Flags) : "") + ")")));
        return sb.Append('.').ToString();
    }

    /// <summary>
    /// Selects a variant for a model reference string (<c>owner/repo[:quant]</c>), as the CLI, the profile resolver and the server do.
    /// An explicit file in the reference, or a reference that is not a Hub repo, cannot take a variant.
    /// </summary>
    /// <param name="reference">The base model reference.</param>
    /// <param name="quant">Quant override (the <c>--quant</c> option); the reference's own tag otherwise.</param>
    /// <param name="variantSpec">The variant tag.</param>
    /// <param name="index">The index; <see cref="Load"/> when null.</param>
    /// <exception cref="ModelVariantException">No such variant, or the reference cannot take one.</exception>
    public static ModelVariant SelectFor(string reference, string? quant, string variantSpec, ModelVariantIndex? index = null)
    {
        var r = ModelResolver.Parse(reference);
        if (!r.IsRepo)
            throw new ModelVariantNotFoundException($"--variant needs a Hugging Face base model reference ('owner/repo'), not '{reference}'.");
        if (r.Filename is not null)
            throw new ModelVariantNotFoundException($"--variant cannot be combined with an explicit file ('{reference}'): a variant pins its own file.");
        return (index ?? Load()).Select(r.RepoId!, quant ?? r.Tag, variantSpec);
    }
}

/// <summary>Finding, verifying, downloading and recording variant files.</summary>
public static class ModelVariantStore
{
    /// <summary>Sidecar suffix appended to the mirror path of the GGUF.</summary>
    public const string SidecarSuffix = ".dotllm.json";

    /// <summary>Where the sidecar of <paramref name="repo"/>/<paramref name="file"/> lives (next to its mirror entry; never inside the HF hub cache).</summary>
    public static string SidecarPath(string repo, string file, string? modelsDir = null) =>
        HubCache.MirrorPath(repo, file, modelsDir) + SidecarSuffix;

    /// <summary>Reads a sidecar, or null when there is none or it is unreadable.</summary>
    public static ModelVariantRecord? ReadRecord(string repo, string file, string? modelsDir = null)
    {
        try
        {
            string p = SidecarPath(repo, file, modelsDir);
            return File.Exists(p) ? JsonSerializer.Deserialize(File.ReadAllText(p), ModelVariantJsonContext.Default.ModelVariantRecord) : null;
        }
        catch (Exception ex) when (ex is IOException or JsonException or UnauthorizedAccessException) { return null; }
    }

    /// <summary>The variant a local model is, from its sidecar; null for a stock file.</summary>
    public static ModelVariantRecord? ReadRecord(LocalModel model, string? modelsDir = null) =>
        ReadRecord(model.RepoId, model.Filename, modelsDir) is { Variant.Length: > 0 } r ? r : null;

    /// <summary>Writes the sidecar for a verified file.</summary>
    public static void WriteRecord(ModelVariant v, long sizeBytes, string? modelsDir = null)
    {
        string p = SidecarPath(v.Repo, v.File, modelsDir);
        Directory.CreateDirectory(Path.GetDirectoryName(p)!);
        var rec = new ModelVariantRecord
        {
            Base = v.Base, Quant = v.Quant, Variant = v.Tag, Source = v.Source.Length == 0 ? null : v.Source, Repo = v.Repo, File = v.File,
            Revision = v.Revision, Sha256 = v.Sha256, SizeBytes = sizeBytes, License = v.License,
            Flags = v.Flags.Count == 0 ? null : v.Flags.ToArray(), VerifiedAt = DateTimeOffset.UtcNow.ToString("O"),
        };
        string tmp = p + ".tmp";
        File.WriteAllText(tmp, JsonSerializer.Serialize(rec, ModelVariantJsonContext.Default.ModelVariantRecord));
        File.Move(tmp, p, overwrite: true);
    }

    /// <summary>Lower-case hex sha256 of a file (follows symlinks).</summary>
    public static string Sha256Hex(string path, CancellationToken ct = default)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, FileOptions.SequentialScan);
        using var h = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buf = new byte[1 << 20];
        int n;
        while ((n = fs.Read(buf, 0, buf.Length)) > 0) { ct.ThrowIfCancellationRequested(); h.AppendData(buf, 0, n); }
        return Convert.ToHexStringLower(h.GetHashAndReset());
    }

    private static ModelVariantChecksumException Mismatch(ModelVariant v, string actual, string path, string? advice = null) => new(
        $"sha256 mismatch for variant '{v.Spec}' ({v.Repo}/{v.File}): expected {v.Sha256}, got {actual} ({path}). The file is not the pinned build." + (advice is null ? "" : " " + advice));

    private static bool IsHex64(string s) => s.Length == 64 && s.All(Uri.IsHexDigit);

    /// <summary>
    /// The verified local copy of a variant, or null when it is not on disk. A copy whose sidecar already records the pinned sha256
    /// (and size) is trusted. Otherwise the candidates are hashed (the pinned revision's hub-cache snapshot first, then every other local
    /// copy of that repo/file, so a newer snapshot of another revision cannot hide a valid pinned one); the first match is adopted: hardlinked
    /// into the dotLLM model store (never copied) and recorded, so it is not hashed again.
    /// </summary>
    /// <exception cref="ModelVariantChecksumException">Local copies exist but none is the pinned file.</exception>
    public static string? FindVerifiedLocal(ModelVariant v, string? modelsDir = null, string? cacheRoot = null, CancellationToken ct = default)
    {
        string mirror = HubCache.MirrorPath(v.Repo, v.File, modelsDir);
        var rec = ReadRecord(v.Repo, v.File, modelsDir);
        if (rec is { Sha256: { } recSha } && recSha.Equals(v.Sha256, StringComparison.OrdinalIgnoreCase)
            && File.Exists(mirror) && rec.SizeBytes == ModelResolver.FileLength(mirror))
            return mirror;

        var candidates = new List<string>();
        void Add(string path)
        {
            string full = Path.GetFullPath(path);
            if (File.Exists(full) && !candidates.Contains(full, StringComparer.OrdinalIgnoreCase)) candidates.Add(full);
        }
        Add(HubCache.SnapshotFilePath(v.Repo, v.Revision, v.File, cacheRoot));
        foreach (var m in ModelResolver.EnumerateLocal(modelsDir, cacheRoot))
            if (m.RepoId.Equals(v.Repo, StringComparison.OrdinalIgnoreCase)
                && (m.Filename.Equals(v.File, StringComparison.OrdinalIgnoreCase) || Path.GetFileName(m.Filename).Equals(v.File, StringComparison.OrdinalIgnoreCase)))
                Add(m.FullPath);
        if (candidates.Count == 0) return null;

        string? firstBad = null, firstActual = null;
        foreach (string c in candidates)
        {
            string actual = Sha256Hex(c, ct);
            if (actual.Equals(v.Sha256, StringComparison.OrdinalIgnoreCase)) return Adopt(v, c, mirror, modelsDir, ct);
            firstBad ??= c;
            firstActual ??= actual;
        }
        throw Mismatch(v, firstActual!, firstBad!, "Remove that copy (or pull the variant again) to continue.");
    }

    /// <summary>
    /// The local copy of a variant WITHOUT hashing: only when its sidecar already records the pinned sha256 (for listings, which must stay cheap).
    /// Null when it is not recorded as verified.
    /// </summary>
    public static string? TryFindRecorded(ModelVariant v, string? modelsDir = null)
    {
        string mirror = HubCache.MirrorPath(v.Repo, v.File, modelsDir);
        var rec = ReadRecord(v.Repo, v.File, modelsDir);
        return rec is { Sha256: { } s } && s.Equals(v.Sha256, StringComparison.OrdinalIgnoreCase) && File.Exists(mirror) ? mirror : null;
    }

    /// <summary>
    /// The variant spec of a model id as the server lists it: a profile id gives its merged <c>variant</c>; an <c>owner/repo/file.gguf</c> id
    /// gives the sidecar's. Null for stock (and for anything unknown).
    /// </summary>
    public static string? VariantOfModelId(string? id, string? modelsDir = null)
    {
        if (string.IsNullOrWhiteSpace(id)) return null;
        if (ModelProfileStore.Resolve(id) is { } r) return ModelProfileStore.Merge(r.Chain).Variant;
        var p = ModelResolver.Parse(id);
        return p is { RepoId: { } repo, Filename: { } file } ? ReadRecord(repo, file, modelsDir) is { Variant.Length: > 0 } rec ? rec.Spec : null : null;
    }

    /// <summary>
    /// Makes a verified file the dotLLM store entry of the variant and records it. An existing store entry is kept only when it is
    /// itself the pinned file; a hardlink is never replaced by a copy (when none is possible the verified file is used in place, unrecorded).
    /// </summary>
    private static string Adopt(ModelVariant v, string verifiedPath, string mirror, string? modelsDir, CancellationToken ct)
    {
        long size = ModelResolver.FileLength(verifiedPath);
        if (File.Exists(mirror))
        {
            if (!string.Equals(Path.GetFullPath(mirror), Path.GetFullPath(verifiedPath), StringComparison.OrdinalIgnoreCase)
                && !Sha256Hex(mirror, ct).Equals(v.Sha256, StringComparison.OrdinalIgnoreCase))
                return verifiedPath;   // a different file sits at the store path (an older stock pull): leave it, use the verified copy
            WriteRecord(v, size, modelsDir);
            return mirror;
        }
        if (!HubCache.TryCreateHardLink(ModelResolver.ResolveLinks(verifiedPath), mirror)) return verifiedPath;
        WriteRecord(v, size, modelsDir);
        return mirror;
    }

    /// <summary>
    /// Checks a freshly downloaded variant against the pinned sha256 and records the sidecar. The blob is hashed, and so is a store entry that
    /// existed before the download (<paramref name="mirrorPreExisted"/>): the downloader keeps a same-size file already at that path, which may be
    /// an older stock pull, so it is replaced by a link to the verified blob (the old file is moved aside, never deleted).
    /// </summary>
    /// <remarks>
    /// On a mismatch: when the blob does not match its own content-hash name it is corrupt, so blob, snapshot link, store entry and any old
    /// sidecar are removed and a retry downloads again; otherwise the Hub serves bytes other than the pinned ones (the index is stale), nothing is
    /// recorded, a store entry created by this pull is removed, and the error names the files to remove.
    /// </remarks>
    /// <exception cref="ModelVariantChecksumException">The bytes are not the pinned file.</exception>
    /// <param name="v">The pinned entry.</param>
    /// <param name="r">The download result.</param>
    /// <param name="modelsDir">Model store root.</param>
    /// <param name="ct">Cancels hashing.</param>
    /// <param name="mirrorPreExisted">The store entry existed before this download.</param>
    /// <param name="warn">Receives a one-time warning when an older file was moved aside (path, size, safe to delete).</param>
    /// <returns>
    /// The path actually to use: the store entry (a hardlink of the blob), or, when no hardlink was possible (another volume), the hub-cache
    /// snapshot/blob in place - a full copy is never made or kept. Only a store-entry result is recorded in a sidecar.
    /// </returns>
    public static string VerifyDownloaded(ModelVariant v, HuggingFaceDownloader.HubCacheDownloadResult r, string? modelsDir = null,
        CancellationToken ct = default, bool mirrorPreExisted = false, Action<string>? warn = null)
    {
        string actual = Sha256Hex(r.BlobPath, ct);
        if (!actual.Equals(v.Sha256, StringComparison.OrdinalIgnoreCase))
        {
            string blobName = Path.GetFileName(r.BlobPath);
            DeleteRecord(v.Repo, v.File, modelsDir);
            if (IsHex64(blobName) && !blobName.Equals(actual, StringComparison.OrdinalIgnoreCase))
            {
                foreach (string p in new[] { r.SnapshotPath, r.BlobPath, r.ModelPath })
                    try { if (File.Exists(p)) File.Delete(p); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
                throw Mismatch(v, actual, r.BlobPath, "The cached copy was corrupt (it does not match its own checksum) and was removed; pull again.");
            }
            if (!mirrorPreExisted)
                try { if (File.Exists(r.ModelPath)) File.Delete(r.ModelPath); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
            throw Mismatch(v, actual, r.BlobPath,
                $"The Hub serves other bytes at the pinned revision than the index records; update the index. To retry from scratch remove {r.SnapshotPath} and {r.BlobPath}.");
        }

        // The path to hand out when the store entry cannot be (or stay) a link to the verified blob: the hub cache's own file, in place.
        string inPlace = File.Exists(r.SnapshotPath) ? r.SnapshotPath : r.BlobPath;

        if (mirrorPreExisted && File.Exists(r.ModelPath)
            && !Sha256Hex(r.ModelPath, ct).Equals(v.Sha256, StringComparison.OrdinalIgnoreCase))
        {
            // An older same-size file at the store path (the downloader keeps those): move it aside, link the verified blob in its place.
            string stale = r.ModelPath + ".stale-" + DateTime.UtcNow.ToString("yyyyMMddHHmmss", System.Globalization.CultureInfo.InvariantCulture);
            File.Move(r.ModelPath, stale);
            if (!HubCache.TryCreateHardLink(r.BlobPath, r.ModelPath))
            {
                File.Move(stale, r.ModelPath);   // no hardlink possible (another volume): never copy 7 GB, leave things as they were
                return inPlace;
            }
            warn?.Invoke($"An older file of the same size sat at the model-store path of this variant and was moved aside to '{stale}' " +
                         $"({ModelResolver.FileLength(stale) / (1024.0 * 1024 * 1024):0.0} GiB). It is not the pinned file and is safe to delete; it is not used and is not hardlinked, so it holds that much disk until you do.");
        }
        else if (!r.Hardlinked && !mirrorPreExisted)
        {
            // The downloader fell back to copying into the store (hardlink impossible): drop that second copy, use the cache file in place.
            try { if (File.Exists(r.ModelPath)) File.Delete(r.ModelPath); } catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
            return inPlace;
        }
        WriteRecord(v, r.SizeBytes, modelsDir);
        return r.ModelPath;
    }

    /// <summary>Downloads a variant by its pinned repo, file and revision, verifies its sha256 and records it. Returns the mirror path.</summary>
    /// <exception cref="ModelVariantChecksumException">The downloaded bytes are not the pinned file.</exception>
    public static async Task<string> PullAsync(ModelVariant v, HuggingFaceDownloader downloader,
        IProgress<(long bytesDownloaded, long? totalBytes)>? progress, CancellationToken ct, string? cacheRoot = null, string? modelsDir = null,
        Action<string>? warn = null)
    {
        bool preExisted = File.Exists(HubCache.MirrorPath(v.Repo, v.File, modelsDir));
        var r = await downloader.DownloadToHubCacheAsync(v.Repo, v.File, v.Revision, cacheRoot, modelsDir, progress, ct).ConfigureAwait(false);
        return VerifyDownloaded(v, r, modelsDir, ct, preExisted, warn);
    }

    /// <summary>
    /// The path of a variant: its verified local copy, else (when <paramref name="allowPull"/>) a verified download.
    /// </summary>
    /// <exception cref="ModelVariantNotDownloadedException">Not on disk and <paramref name="allowPull"/> is false.</exception>
    public static async Task<string> EnsureAsync(ModelVariant v, bool allowPull, Func<HuggingFaceDownloader>? downloaderFactory,
        IProgress<(long bytesDownloaded, long? totalBytes)>? progress, CancellationToken ct, string? cacheRoot = null, string? modelsDir = null,
        Action<string>? warn = null)
    {
        if (FindVerifiedLocal(v, modelsDir, cacheRoot, ct) is { } local) return local;
        if (!allowPull)
            throw new ModelVariantNotDownloadedException(
                $"Variant '{v.Spec}' of '{v.Base}' is not downloaded. Download it with `dotllm model pull {v.Base}:{v.Quant} --variant {v.Spec}`.");
        using var d = (downloaderFactory ?? (() => new HuggingFaceDownloader()))();
        return await PullAsync(v, d, progress, ct, cacheRoot, modelsDir, warn).ConfigureAwait(false);
    }

    /// <summary>Removes the sidecar of a deleted model (no-op when there is none).</summary>
    public static void DeleteRecord(string repo, string file, string? modelsDir = null)
    {
        try { string p = SidecarPath(repo, file, modelsDir); if (File.Exists(p)) File.Delete(p); }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
    }
}
