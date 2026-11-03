using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace DotLLM.ChunkReuse.Store;

/// <summary>The parts of an index file name <c>index-&lt;chunker&gt;.&lt;model12&gt;.&lt;ns-or-default&gt;.json</c>.</summary>
/// <param name="Chunker">Chunker name (<see cref="ChunkIndex.IsValidChunkerName"/>).</param>
/// <param name="ModelTag">First 12 hex digits of SHA-256 of the content model id (<see cref="ChunkIndex.ModelTag"/>).</param>
/// <param name="Namespace">The namespace (<see cref="ChunkNamespace.Default"/> for the literal <c>default</c>).</param>
public sealed record IndexFileName(string Chunker, string ModelTag, string Namespace);

/// <summary>What <see cref="ChunkIndex.MigrateLegacyIndex"/> did.</summary>
/// <param name="IndexPath">The index file to use: <see cref="ChunkIndex.DefaultPath(string, string, string, string)"/>.</param>
/// <param name="MigratedFrom">The legacy file renamed to <paramref name="IndexPath"/>, or null when nothing was renamed.</param>
/// <param name="LeftBehind">Legacy files of this chunker that were not renamed (other producer, unreadable, or the new file
/// already exists), each with the reason. They stay on disk as indexes (their keys stay protected from eviction) until
/// someone deletes them.</param>
public sealed record IndexMigration(string IndexPath, string? MigratedFrom, IReadOnlyList<string> LeftBehind);

public sealed partial class ChunkIndex
{
    /// <summary>The file name component for <see cref="ChunkNamespace.Default"/> (reserved: no namespace may be called that).</summary>
    public const string DefaultNamespaceFileTag = ChunkNamespace.ReservedDefaultName;

    /// <summary>Length of <see cref="ModelTag"/>, in hex digits.</summary>
    public const int ModelTagLength = 12;

    /// <summary>Longest chunker name usable in an index file name.</summary>
    public const int MaxChunkerNameLength = 64;

    /// <summary>
    /// Whether <paramref name="name"/> can name a chunker in an index file name: 1-64 characters of <c>[a-z0-9_-]</c> (no
    /// <c>.</c>, which separates the name's parts), e.g. <c>symbol-512</c>, <c>lines-512</c>.
    /// </summary>
    /// <param name="name">Candidate.</param>
    /// <returns>Whether it is valid.</returns>
    public static bool IsValidChunkerName(string? name)
    {
        if (string.IsNullOrEmpty(name) || name.Length > MaxChunkerNameLength) return false;
        foreach (char c in name)
            if (c is not ((>= 'a' and <= 'z') or (>= '0' and <= '9') or '_' or '-')) return false;
        return true;
    }

    /// <summary>
    /// The model component of an index file name: the first <see cref="ModelTagLength"/> lowercase hex digits of SHA-256 over
    /// the UTF-8 bytes of the content model id (<c>GgufIdentity.ModelId</c> form, e.g. the server's model identity), so a
    /// renamed GGUF keeps its index and a re-quantised one gets another.
    /// </summary>
    /// <param name="modelId">The content model id; not empty.</param>
    /// <returns>12 hex digits.</returns>
    public static string ModelTag(string modelId)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelId);
        Span<byte> digest = stackalloc byte[SHA256.HashSizeInBytes];
        SHA256.HashData(Encoding.UTF8.GetBytes(modelId), digest);
        return Convert.ToHexStringLower(digest)[..ModelTagLength];
    }

    /// <summary>
    /// The index file of one chunker, model and namespace (integration spec L9):
    /// <c>&lt;storeRoot&gt;/index-&lt;chunker&gt;.&lt;model12&gt;.&lt;ns-or-default&gt;.json</c>, where <c>model12</c> is
    /// <see cref="ModelTag"/> and the last part is the namespace, or <c>default</c> for <see cref="ChunkNamespace.Default"/>.
    /// Two models, two chunkers or two namespaces sharing a store root therefore never share (and clobber) an index.
    /// </summary>
    /// <param name="storeRoot">Store directory.</param>
    /// <param name="chunkerName">Chunker name (<see cref="IsValidChunkerName"/>).</param>
    /// <param name="modelId">Content model id (<see cref="ModelTag"/>).</param>
    /// <param name="ns">Namespace, validated with <see cref="ChunkNamespace.Validate"/> before it reaches the file name.</param>
    /// <returns>The path.</returns>
    /// <exception cref="ArgumentException">A part is not valid.</exception>
    /// <remarks>
    /// The other producer fields (tokenizer, RoPE, backend, dtype) are not in the name: an index saved by another producer at
    /// the same name loads empty (<see cref="Load"/>). Writers that can differ in them (e.g. a CPU and a Vulkan producer of one
    /// model) must check <see cref="ProducerOf"/> before saving over a file (see <see cref="IndexMigration"/> and the store
    /// README).
    /// </remarks>
    public static string DefaultPath(string storeRoot, string chunkerName, string modelId, string ns)
    {
        ArgumentException.ThrowIfNullOrEmpty(storeRoot);
        return Path.Combine(Path.GetFullPath(storeRoot), FileNameOf(chunkerName, modelId, ns));
    }

    /// <summary>The file name of <see cref="DefaultPath(string, string, string, string)"/> (no directory).</summary>
    private static string FileNameOf(string chunkerName, string modelId, string ns)
    {
        if (!IsValidChunkerName(chunkerName))
            throw new ArgumentException($"Chunker name '{chunkerName}' is not 1-{MaxChunkerNameLength} characters of [a-z0-9_-].", nameof(chunkerName));
        string model = ModelTag(modelId);
        ChunkNamespace.Validate(ns, nameof(ns));
        string nsTag = ns.Length == 0 ? DefaultNamespaceFileTag : ns;
        return $"{IndexFilePrefix}{chunkerName}.{model}.{nsTag}{IndexFileSuffix}";
    }

    /// <summary>
    /// Parses a file name of the <see cref="DefaultPath(string, string, string, string)"/> form. Legacy names
    /// (<c>index-&lt;chunker&gt;.json</c>, <c>index-&lt;chunker&gt;.&lt;producer12&gt;.json</c>) and anything else return false.
    /// </summary>
    /// <param name="fileName">A file name (no directory).</param>
    /// <param name="parts">The parts when it parses.</param>
    /// <returns>Whether it is an index file name of the current form.</returns>
    public static bool TryParseIndexFileName(string? fileName, out IndexFileName parts)
    {
        parts = null!;
        if (fileName is null || !fileName.StartsWith(IndexFilePrefix, StringComparison.Ordinal) || !fileName.EndsWith(IndexFileSuffix, StringComparison.Ordinal))
            return false;
        string body = fileName[IndexFilePrefix.Length..^IndexFileSuffix.Length];
        int dot = body.IndexOf('.', StringComparison.Ordinal);
        if (dot <= 0 || body.Length < dot + 1 + ModelTagLength + 2 || body[dot + 1 + ModelTagLength] != '.') return false;
        string chunker = body[..dot];
        string model = body.Substring(dot + 1, ModelTagLength);
        string nsTag = body[(dot + 2 + ModelTagLength)..];
        if (!IsValidChunkerName(chunker) || !model.All(char.IsAsciiHexDigitLower) || nsTag.Length == 0) return false;
        string ns = nsTag == DefaultNamespaceFileTag ? ChunkNamespace.Default : nsTag;
        if (ns.Length > 0 && !ChunkNamespace.IsValid(ns)) return false;
        parts = new IndexFileName(chunker, model, ns);
        return true;
    }

    /// <summary>
    /// The lock file of the index of one chunker, model and namespace: <see cref="DefaultPath(string, string, string, string)"/>
    /// with <see cref="IndexLockSuffix"/>, e.g. <c>index-symbol-512.0123456789ab.default.lock</c>.
    /// </summary>
    /// <param name="storeRoot">The store directory.</param>
    /// <param name="chunkerName">Chunker name.</param>
    /// <param name="modelId">Content model id.</param>
    /// <param name="ns">Namespace.</param>
    /// <returns>The path.</returns>
    public static string IndexLockPath(string storeRoot, string chunkerName, string modelId, string ns) =>
        LockPathOf(DefaultPath(storeRoot, chunkerName, modelId, ns));

    /// <summary>
    /// Takes the writer lock of one index (<see cref="IndexLockPath"/>): exclusive like the store lock, but per index (chunker,
    /// model and namespace), so index-only updates (load, <see cref="Update"/>, <see cref="Save"/> of an index without
    /// encoding) of different indexes never block each other, and never wait for the store lock (a server's put batches, an
    /// eviction pass). Every process that saves an index must hold its index lock from <see cref="Load"/> through
    /// <see cref="Save"/>, or two writers lose each other's updates (the last rename wins).
    /// </summary>
    /// <param name="storeRoot">The store directory (created if missing).</param>
    /// <param name="chunkerName">Chunker name.</param>
    /// <param name="modelId">Content model id.</param>
    /// <param name="ns">Namespace.</param>
    /// <param name="timeout">How long to wait for another holder; <see cref="TimeSpan.Zero"/> tries once.</param>
    /// <returns>The lock; dispose to release (idempotent).</returns>
    /// <exception cref="ChunkStoreLockTimeoutException">Another holder kept this index's lock for <paramref name="timeout"/>.</exception>
    /// <exception cref="InvalidOperationException">The current flow holds the store lock: the lock order is index lock first,
    /// then the store lock, never the reverse (a store-lock holder waiting for an index lock whose holder waits for the store
    /// lock is a deadlock). Refused at once, without waiting.</exception>
    public static IDisposable AcquireIndexLock(string storeRoot, string chunkerName, string modelId, string ns, TimeSpan timeout) =>
        AcquireIndexLockAt(IndexLockPath(storeRoot, chunkerName, modelId, ns), timeout);

    /// <summary>
    /// The producer identity recorded in an index file (the key of no tokens it was saved with), or null when the file is
    /// missing, unreadable or has none. Compare it with <c>keyOf([]).Hex</c> before saving over a file another producer
    /// (e.g. another backend of the same model) may have written.
    /// </summary>
    /// <param name="indexPath">An index file.</param>
    /// <returns>The producer hex, or null.</returns>
    public static string? ProducerOf(string indexPath)
    {
        ArgumentException.ThrowIfNullOrEmpty(indexPath);
        try
        {
            using FileStream stream = OpenForRead(indexPath);
            return JsonSerializer.Deserialize(stream, ChunkIndexJsonContext.Default.IndexDocument)?.Producer;
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>
    /// Legacy names of one chunker's index that <see cref="MigrateLegacyIndex"/> considers, in order: the library's
    /// <c>index-&lt;chunker&gt;.json</c> (<see cref="DefaultPath(string, string)"/>) and the Phase S CLI's
    /// <c>index-&lt;chunker&gt;.&lt;producer12&gt;.json</c>.
    /// </summary>
    private static IEnumerable<string> LegacyPaths(string root, string chunkerName, string producer)
    {
        yield return DefaultPath(root, chunkerName);
        yield return DefaultPath(root, chunkerName + "." + producer[..ModelTagLength]);
    }

    /// <summary>
    /// Test hook: runs inside <see cref="MigrateLegacyIndex"/> under the store lock, after the rename, before the registry save.
    /// </summary>
    internal static Action? AfterMigrationRename { get; set; }

    /// <summary>
    /// Migrates a pre-L9 index of this chunker, model and namespace to <see cref="DefaultPath(string, string, string, string)"/>,
    /// once: when the new file does not exist and a legacy file (<c>index-&lt;chunker&gt;.json</c>, then
    /// <c>index-&lt;chunker&gt;.&lt;producer12&gt;.json</c>) was saved by this producer (<paramref name="keyOf"/>), the legacy
    /// file is renamed to the new name (no copy, so its keys never lose protection) and its store-registry row, if any, is
    /// moved with it. A legacy file of another producer, or an unreadable one, is left where it is: it is still an index
    /// (eviction keeps its keys) until someone deletes it. Afterwards the legacy name is gone, so it is read once.
    /// </summary>
    /// <param name="storeRoot">The store directory.</param>
    /// <param name="chunkerName">Chunker name.</param>
    /// <param name="modelId">Content model id.</param>
    /// <param name="ns">Namespace.</param>
    /// <param name="keyOf">This producer's key function.</param>
    /// <param name="lockTimeout">How long to wait for the store lock (taken for the rename and the registry save).</param>
    /// <returns>What happened.</returns>
    /// <remarks>Call it holding the new index's lock (<see cref="AcquireIndexLock(string, string, string, string, TimeSpan)"/>),
    /// before <see cref="Load"/>; it takes the store lock itself (lock order: index lock, then store lock). Legacy writers held
    /// the store lock for their whole run, so the rename never interleaves with one.</remarks>
    public static IndexMigration MigrateLegacyIndex(string storeRoot, string chunkerName, string modelId, string ns, ChunkKeyFunction keyOf, TimeSpan lockTimeout)
    {
        ArgumentNullException.ThrowIfNull(keyOf);
        string target = DefaultPath(storeRoot, chunkerName, modelId, ns);
        string root = Path.GetDirectoryName(target)!;
        string producer = keyOf([]).Hex;
        var left = new List<string>();
        if (!Directory.Exists(root)) return new IndexMigration(target, null, left);
        string[] candidates = LegacyPaths(root, chunkerName, producer).Where(File.Exists).ToArray();
        if (candidates.Length == 0) return new IndexMigration(target, null, left);

        using IDisposable held = AcquireStoreLock(root, lockTimeout);
        string? from = null;
        foreach (string legacy in candidates)
        {
            if (!File.Exists(legacy)) continue;
            string? p = ProducerOf(legacy);
            if (from is not null || File.Exists(target)) left.Add($"{Path.GetFileName(legacy)} (the current index {Path.GetFileName(target)} already exists)");
            else if (p is null) left.Add($"{Path.GetFileName(legacy)} (unreadable or no producer)");
            else if (!string.Equals(p, producer, StringComparison.Ordinal)) left.Add($"{Path.GetFileName(legacy)} (another producer)");
            else
            {
                StoreRegistry registry = StoreRegistry.Load(root);
                File.Move(legacy, target, overwrite: false);
                from = legacy;
                AfterMigrationRename?.Invoke();
                registry.Rename(Path.GetFileName(legacy), Path.GetFileName(target), chunkerName, modelId, ns, producer);
                registry.Save();
            }
        }
        return new IndexMigration(target, from, left);
    }

    /// <summary>
    /// The index file a read-only caller should open for this chunker, model and namespace: the current name when it exists,
    /// else a not-yet-migrated legacy file of this producer, else the current name (which then loads empty). Never renames.
    /// </summary>
    /// <param name="storeRoot">The store directory.</param>
    /// <param name="chunkerName">Chunker name.</param>
    /// <param name="modelId">Content model id.</param>
    /// <param name="ns">Namespace.</param>
    /// <param name="keyOf">This producer's key function.</param>
    /// <returns>The path to load.</returns>
    public static string ResolveIndexPath(string storeRoot, string chunkerName, string modelId, string ns, ChunkKeyFunction keyOf)
    {
        ArgumentNullException.ThrowIfNull(keyOf);
        string target = DefaultPath(storeRoot, chunkerName, modelId, ns);
        if (File.Exists(target)) return target;
        string producer = keyOf([]).Hex;
        foreach (string legacy in LegacyPaths(Path.GetDirectoryName(target)!, chunkerName, producer))
            if (File.Exists(legacy) && string.Equals(ProducerOf(legacy), producer, StringComparison.Ordinal)) return legacy;
        return target;
    }

    /// <summary>Whether the current execution flow holds the store lock (<see cref="AcquireStoreLock"/>).</summary>
    internal static bool StoreLockHeldByThisFlow => s_storeLocksHeld.Value > 0;
}
