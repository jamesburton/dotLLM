using System.Security.Cryptography;
using System.Text;
using DotLLM.ChunkReuse.Store;

namespace DotLLM.Server.ChunkCache;

/// <summary>
/// The API keys of <c>--chunk-cache-api-keys &lt;file&gt;</c>: who may use the chunk-cache control plane
/// (<c>/v1/chunk-cache/*</c>) and in which store namespace (<see cref="ChunkNamespace.ForApiKey"/>). Holds SHA-256 digests
/// of the keys only, never the key text, and never prints either.
/// </summary>
/// <remarks>
/// <para>
/// <b>File format.</b> UTF-8 text, one key per line. Blank lines and lines starting with <c>#</c> are skipped. Each line is
/// trimmed (spaces and tabs). A line is <c>&lt;key&gt;</c>, or <c>&lt;key&gt; admin</c> for an admin key (store-wide
/// figures and operations, from a later task). A key is printable ASCII (<c>!</c> to <c>~</c>); any other character on a
/// line (a non-ASCII letter, a control character, a no-break space) refuses the file. Errors name the file and the line
/// number, never the key. A key shorter than <see cref="RecommendedMinLength"/> characters is accepted with a warning.
/// Duplicate keys and a file with no key are refused.
/// </para>
/// <para>
/// <b>Matching</b> (<see cref="TryMatch"/>) is constant-time in the key text: the presented key is hashed and its digest is
/// compared with every configured digest by <see cref="CryptographicOperations.FixedTimeEquals"/>, without stopping at a
/// match, so neither the position of a matching key nor a common prefix shows in the time taken.
/// </para>
/// </remarks>
public sealed class ChunkCacheKeys
{
    /// <summary>Keys shorter than this many characters are accepted with a startup warning.</summary>
    public const int RecommendedMinLength = 16;

    /// <summary>The role word that marks an admin key.</summary>
    public const string AdminRole = "admin";

    private readonly byte[][] _digests;
    private readonly bool[] _admin;

    private ChunkCacheKeys(byte[][] digests, bool[] admin, IReadOnlyList<string> warnings)
    {
        _digests = digests;
        _admin = admin;
        Warnings = warnings;
    }

    /// <summary>Configured keys.</summary>
    public int Count => _digests.Length;

    /// <summary>Configured admin keys.</summary>
    public int AdminCount => _admin.Count(a => a);

    /// <summary>Startup warnings (short keys), naming line numbers only.</summary>
    public IReadOnlyList<string> Warnings { get; }

    /// <summary>Reads and parses a keys file.</summary>
    /// <param name="path">The file.</param>
    /// <returns>The keys.</returns>
    /// <exception cref="ArgumentException">The file cannot be read, or a line is invalid (the message names the line, never a key).</exception>
    public static ChunkCacheKeys Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        string[] lines;
        try
        {
            lines = File.ReadAllLines(path, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: false));
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or NotSupportedException or System.Security.SecurityException)
        {
            throw new ArgumentException($"--chunk-cache-api-keys: cannot read '{path}' ({ex.GetType().Name}).", nameof(path), ex);
        }
        return Parse(lines, path);
    }

    /// <summary>Parses the lines of a keys file (see the class remarks for the format).</summary>
    /// <param name="lines">The file's lines.</param>
    /// <param name="source">The file name, for messages.</param>
    /// <returns>The keys.</returns>
    /// <exception cref="ArgumentException">A line is invalid, a key repeats, or there is no key.</exception>
    public static ChunkCacheKeys Parse(IReadOnlyList<string> lines, string source)
    {
        ArgumentNullException.ThrowIfNull(lines);
        var digests = new List<byte[]>();
        var admin = new List<bool>();
        var warnings = new List<string>();
        for (int i = 0; i < lines.Count; i++)
        {
            int lineNo = i + 1;
            string raw = lines[i] ?? "";
            // Refuse before trimming: a non-ASCII space (U+00A0, U+3000) must not be trimmed away silently.
            foreach (char c in raw)
            {
                if (c != '\t' && (c < 0x20 || c > 0x7E))
                    throw new ArgumentException($"--chunk-cache-api-keys: {source}, line {lineNo}: a key must be printable ASCII; this line has another character (the key is not shown).");
            }
            string line = raw.Trim(' ', '\t');
            if (line.Length == 0 || line[0] == '#')
                continue;

            string[] fields = line.Split([' ', '\t'], StringSplitOptions.RemoveEmptyEntries);
            bool isAdmin = fields.Length == 2 && string.Equals(fields[1], AdminRole, StringComparison.Ordinal);
            if (fields.Length > 2 || (fields.Length == 2 && !isAdmin))
                throw new ArgumentException($"--chunk-cache-api-keys: {source}, line {lineNo}: expected '<key>' or '<key> {AdminRole}' (a key contains no spaces).");

            string key = fields[0];
            byte[] digest = Digest(key);
            if (digests.Any(d => CryptographicOperations.FixedTimeEquals(d, digest)))
                throw new ArgumentException($"--chunk-cache-api-keys: {source}, line {lineNo}: repeats an earlier key.");
            if (key.Length < RecommendedMinLength)
                warnings.Add($"--chunk-cache-api-keys: {source}, line {lineNo}: key shorter than {RecommendedMinLength} characters (guessable; namespaces derive from keys).");
            digests.Add(digest);
            admin.Add(isAdmin);
        }
        if (digests.Count == 0)
            throw new ArgumentException($"--chunk-cache-api-keys: {source} contains no key.");
        return new ChunkCacheKeys([.. digests], [.. admin], warnings);
    }

    /// <summary>
    /// Whether <paramref name="presented"/> (trimmed) is a configured key. Constant-time in the key text (see the class
    /// remarks).
    /// </summary>
    /// <param name="presented">The key from the request.</param>
    /// <param name="isAdmin">Whether the matching key is an admin key.</param>
    /// <returns>Whether it matches.</returns>
    public bool TryMatch(string presented, out bool isAdmin)
    {
        ArgumentNullException.ThrowIfNull(presented);
        byte[] digest = Digest(presented.Trim(' ', '\t'));
        int match = -1;
        for (int i = 0; i < _digests.Length; i++)
        {
            bool equal = CryptographicOperations.FixedTimeEquals(_digests[i], digest);
            match = equal ? i : match;
        }
        isAdmin = match >= 0 && _admin[match];
        return match >= 0;
    }

    private static byte[] Digest(string key) => SHA256.HashData(Encoding.UTF8.GetBytes(key));

    /// <inheritdoc />
    public override string ToString() => $"ChunkCacheKeys {{ Count = {Count}, AdminCount = {AdminCount} }}";
}
