using System.Security.Cryptography;
using System.Text;

namespace DotLLM.ChunkReuse.Store;

/// <summary>
/// Store partitions (<see cref="ChunkKey.Create"/>'s <c>namespace</c>). The namespace is hashed into every key, so entries written in
/// one namespace are never hits in another, and an index (whose producer identity is the key of no tokens) saved under one
/// namespace loads empty under another. A server with any API key, or more than one client, uses one namespace per key
/// (<see cref="ForApiKey"/>); a namespace-free store (<see cref="Default"/>) is for single-user local servers only.
/// </summary>
public static class ChunkNamespace
{
    /// <summary>The single-user namespace. It is hashed like any other (an empty length-prefixed string), not skipped.</summary>
    public const string Default = "";

    private const int DigestHexChars = 16;

    /// <summary>
    /// The namespace of an API key: <c>"k-"</c> + the first 16 lowercase hex characters of SHA-256 over the key's UTF-8 bytes.
    /// It holds a digest, never the key, is stable across processes, and never equals <see cref="Default"/>.
    /// </summary>
    /// <param name="apiKey">The caller's API key; not empty (a caller without a key uses <see cref="Default"/>).</param>
    /// <returns>The namespace, e.g. <c>k-e0dbaa0c6455768b</c>.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="apiKey"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="apiKey"/> is empty.</exception>
    public static string ForApiKey(string apiKey)
    {
        ArgumentException.ThrowIfNullOrEmpty(apiKey);
        Span<byte> digest = stackalloc byte[SHA256.HashSizeInBytes];
        SHA256.HashData(Encoding.UTF8.GetBytes(apiKey), digest);
        return "k-" + Convert.ToHexStringLower(digest[..(DigestHexChars / 2)]);
    }
}
