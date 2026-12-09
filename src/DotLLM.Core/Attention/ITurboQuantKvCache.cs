namespace DotLLM.Core.Attention;

/// <summary>
/// A quantized KV cache whose K and V history is stored as TurboQuant codes plus a per-head-vector norm and is read in place:
/// attention decodes <c>norm * centroid[code]</c> per tile in registers and never builds a decoded history (#1892).
/// The code buffers returned by <see cref="IQuantizedKvCache.GetQuantizedKeysPtr"/> / <see cref="IQuantizedKvCache.GetQuantizedValuesPtr"/>
/// follow <see cref="Layout"/>: per (position, kv head), <see cref="TurboQuantLayout.CodeUintsPerVec"/> little-endian words of packed codes.
/// </summary>
public interface ITurboQuantKvCache : IQuantizedKvCache
{
    /// <summary>The shared storage geometry (head dim, kv heads, MSE bits, norm format).</summary>
    TurboQuantLayout Layout { get; }

    /// <summary>Norm buffer of the key side for <paramref name="layer"/>: <c>[position, kvHead]</c> norms in <see cref="TurboQuantLayout.Norm"/> format.</summary>
    nint GetKeyNormsPtr(int layer);

    /// <summary>Norm buffer of the value side for <paramref name="layer"/>.</summary>
    nint GetValueNormsPtr(int layer);

    /// <summary>The Lloyd-Max centroids (already scaled by <c>1/sqrt(headDim)</c>), ascending, <c>1 &lt;&lt; Layout.MseBits</c> entries.</summary>
    ReadOnlySpan<float> Centroids { get; }

    /// <summary>The K-side rotation signs (+1 / -1), length <c>headDim</c>; used to rotate the query into code space.</summary>
    ReadOnlySpan<sbyte> SignsK { get; }

    /// <summary>The V-side rotation signs (+1 / -1), length <c>headDim</c>; used to rotate the attention output back.</summary>
    ReadOnlySpan<sbyte> SignsV { get; }

    /// <summary>KV layers (slots) this cache holds. Default: not supported by the implementation.</summary>
    int LayerCount => throw new NotSupportedException($"{GetType().Name} does not report a layer count.");

    /// <summary>Resident bytes of the permanent store (codes, guard words and norms, K and V, every layer). Default 0 (not tracked by the implementation).</summary>
    long AllocatedBytes => 0;

    /// <summary>
    /// Whether <paramref name="other"/> stores codes that mean the same thing: identical layout (head dim, kv heads, bits, norm format) and the same centroid
    /// table and K / V sign vectors (the codec seed). Codes from another seed decode to plausible garbage, so every raw copy checks this first (#2299).
    /// </summary>
    /// <param name="other">The cache to compare with.</param>
    /// <returns>True when a raw code / norm copy between the two is meaningful.</returns>
    bool HasSameCodec(ITurboQuantKvCache other)
        => Layout == other.Layout && Centroids.SequenceEqual(other.Centroids)
           && SignsK.SequenceEqual(other.SignsK) && SignsV.SequenceEqual(other.SignsV);

    /// <summary>
    /// A new, empty cache with this cache's codec (bits, seed, norm format, geometry) but its own <paramref name="numLayers"/> and
    /// <paramref name="maxSeqLen"/>: the MTP head's cells and a prefix snapshot are built this way, so they share the trunk's codec configuration by
    /// construction (#2299). Default: not supported by the implementation.
    /// </summary>
    /// <param name="numLayers">KV layers of the new cache.</param>
    /// <param name="maxSeqLen">Positions of the new cache.</param>
    /// <returns>The new cache.</returns>
    ITurboQuantKvCache CreateCompanion(int numLayers, int maxSeqLen)
        => throw new NotSupportedException($"{GetType().Name} cannot build a companion cache.");

    /// <summary>
    /// Copies positions <c>[0, rows)</c> of every shared layer from <paramref name="source"/> as stored (codes and norms, byte for byte: nothing is decoded or
    /// re-encoded), and makes <see cref="IKvCache.CurrentLength"/> equal <paramref name="rows"/>. This is how a prefix snapshot is taken and restored (#2299).
    /// </summary>
    /// <param name="source">The cache to copy from; must satisfy <see cref="HasSameCodec"/> and hold at least <paramref name="rows"/> positions.</param>
    /// <param name="rows">Positions to copy.</param>
    /// <exception cref="InvalidOperationException">The codecs differ.</exception>
    void CopyPrefixFrom(ITurboQuantKvCache source, int rows)
        => throw new NotSupportedException($"{GetType().Name} cannot adopt a raw prefix.");
}
