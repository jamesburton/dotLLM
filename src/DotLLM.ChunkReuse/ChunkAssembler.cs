using DotLLM.ChunkReuse.Backends;
using DotLLM.Core.Attention;
using DotLLM.Core.Models;

namespace DotLLM.ChunkReuse;

/// <summary>
/// Writes cached chunks into a KV-cache, re-rotating each chunk's keys from its encoded positions <c>0..n-1</c> to its new position
/// (<see cref="RopeShift"/>); values are copied unchanged. <see cref="Assemble(IKvCache, IReadOnlyList{ChunkKvEntry}, string)"/> places
/// chunks back to back from the cache's current length: the E1 "naive concatenation" cache (per-chunk KV with correct positions but no
/// cross-chunk attention). <see cref="AssembleAt(IKvCache, IReadOnlyList{ChunkKvEntry}, ReadOnlySpan{int}, string, ReadOnlySpan{int})"/>
/// places them at given positions, leaving holes (glue, misses) for a later recompute: the applied-reuse form.
/// </summary>
/// <remarks>
/// The assembler is storage-agnostic: every row moves through the <see cref="IChunkBackend"/> (host F32 rows in and out, stored in whatever
/// element type the destination uses; <see cref="IPositionedHostKvCache"/> on Vulkan). Which destinations are accepted is the backend's
/// decision (<see cref="IChunkBackend.RequireCache"/>).
/// </remarks>
public sealed class ChunkAssembler
{
    private readonly ModelConfig _config;
    private readonly RopeParameters _rope;
    private readonly IChunkBackend _backend;

    /// <summary>Creates a CPU assembler (<see cref="CpuChunkBackend"/>) for chunks produced by a model with <paramref name="config"/>.</summary>
    /// <param name="config">The model configuration (RoPE parameters, head dim, NoPE layers).</param>
    /// <exception cref="NotSupportedException">The model's RoPE variant cannot be re-rotated (see <see cref="RopeParameters.FromConfig"/>).</exception>
    public ChunkAssembler(ModelConfig config)
        : this(config, new CpuChunkBackend(config ?? throw new ArgumentNullException(nameof(config))))
    {
    }

    /// <summary>Creates an assembler that places chunks through <paramref name="backend"/>.</summary>
    /// <param name="config">The model configuration (RoPE parameters, head dim, NoPE layers).</param>
    /// <param name="backend">Where the destination cache lives; only entries carrying its <see cref="IChunkBackend.Tag"/> are placed.</param>
    /// <exception cref="NotSupportedException">The model's RoPE variant cannot be re-rotated (see <see cref="RopeParameters.FromConfig"/>).</exception>
    public ChunkAssembler(ModelConfig config, IChunkBackend backend)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(backend);
        _config = config;
        _rope = RopeParameters.FromConfig(config);
        // A backend bound to other RoPE parameters would refuse the first shift after a chunk was already written: refuse up front.
        if (backend.Rope is RopeParameters bound && bound != _rope)
            throw new ArgumentException(
                $"The backend shifts with RoPE parameters {bound}, but this assembler's config gives {_rope}; they must be the same model.",
                nameof(backend));
        _backend = backend;
    }

    /// <summary>The RoPE parameters keys are re-rotated with.</summary>
    public RopeParameters Rope => _rope;

    /// <summary>The backend chunks are placed through.</summary>
    public IChunkBackend Backend => _backend;

    /// <summary>
    /// Appends <paramref name="chunks"/> to <paramref name="destination"/> in list order at running offsets: each chunk's rows are
    /// written at its offset and its keys are then re-rotated in the cache by that offset. The destination is vetted by the backend
    /// and every chunk is validated before anything is written, so a rejected call leaves the cache unchanged; a failure while writing
    /// (device or allocation error) rolls the cache back to its start length. Entries are not modified, so the same entry may appear
    /// several times.
    /// </summary>
    /// <param name="destination">A cache the backend accepts (<see cref="IChunkBackend.RequireCache"/>).</param>
    /// <param name="chunks">Chunks to place, in order.</param>
    /// <param name="expectedFingerprint">Fingerprint every chunk must carry (ordinal comparison).</param>
    /// <exception cref="NotSupportedException">The backend cannot write the destination, or the layer map differs.</exception>
    /// <exception cref="ArgumentException">A chunk has the wrong fingerprint or backend, is empty, has the wrong shape, or the chunks do not fit.</exception>
    public void Assemble(IKvCache destination, IReadOnlyList<ChunkKvEntry> chunks, string expectedFingerprint)
        => PlaceHost(destination, chunks, ReadOnlySpan<int>.Empty, explicitPositions: false, expectedFingerprint, ReadOnlySpan<int>.Empty);

    /// <summary>
    /// As <see cref="Assemble(IKvCache, IReadOnlyList{ChunkKvEntry}, string)"/>, for chunks still held in their encode caches: the rows
    /// are copied cache to cache (<see cref="IChunkBackend.CopyRows"/>; on Vulkan device to device), then the keys are re-rotated by the
    /// offset. Fingerprint, backend tag, capacity, disposal and the source caches' type, layers, strides and lengths are validated before
    /// anything is written. A source cache on another device cannot be detected up front (no public device identity on
    /// <c>VulkanKvCache</c>); it, and any device error, fails during the copy and the destination is rolled back to its start length.
    /// </summary>
    /// <param name="destination">A cache the backend accepts.</param>
    /// <param name="chunks">Resident chunks to place, in order; they are not modified.</param>
    /// <param name="expectedFingerprint">Fingerprint every chunk must carry (ordinal comparison).</param>
    /// <exception cref="NotSupportedException">The backend cannot write the destination or read a source, or the layer map differs.</exception>
    /// <exception cref="ArgumentException">A chunk has the wrong fingerprint or backend, the wrong shape, or the chunks do not fit.</exception>
    public void Assemble(IKvCache destination, IReadOnlyList<ResidentChunkKvEntry> chunks, string expectedFingerprint)
        => PlaceResident(destination, chunks, ReadOnlySpan<int>.Empty, explicitPositions: false, expectedFingerprint, ReadOnlySpan<int>.Empty);

    /// <summary>
    /// Places one chunk at <paramref name="position"/> (see <see cref="AssembleAt(IKvCache, IReadOnlyList{ChunkKvEntry}, ReadOnlySpan{int}, string, ReadOnlySpan{int})"/>).
    /// </summary>
    /// <param name="destination">A cache the backend accepts.</param>
    /// <param name="position">Target position of the chunk's first row; at least <see cref="IKvCache.CurrentLength"/>.</param>
    /// <param name="entry">The chunk.</param>
    /// <param name="expectedFingerprint">Fingerprint the chunk must carry (ordinal comparison).</param>
    /// <param name="promptTokens">Required, not empty: the destination sequence's token ids by position; the chunk's tokens must equal
    /// <c>promptTokens[position .. position + n)</c>.</param>
    /// <exception cref="NotSupportedException">The backend cannot write the destination, or the layer map differs.</exception>
    /// <exception cref="ArgumentException">The chunk is refused (fingerprint, backend, shape, tokens), the position is below the current
    /// length, or the chunk does not fit. Nothing is written.</exception>
    public void AssembleAt(IKvCache destination, int position, ChunkKvEntry entry, string expectedFingerprint, ReadOnlySpan<int> promptTokens)
        => PlaceHost(destination, [entry], [position], explicitPositions: true, expectedFingerprint, promptTokens);

    /// <summary>
    /// Places one resident chunk at <paramref name="position"/> (see
    /// <see cref="AssembleAt(IKvCache, IReadOnlyList{ResidentChunkKvEntry}, ReadOnlySpan{int}, string, ReadOnlySpan{int})"/>).
    /// </summary>
    /// <param name="destination">A cache the backend accepts.</param>
    /// <param name="position">Target position of the chunk's first row; at least <see cref="IKvCache.CurrentLength"/>.</param>
    /// <param name="entry">The resident chunk; not modified.</param>
    /// <param name="expectedFingerprint">Fingerprint the chunk must carry (ordinal comparison).</param>
    /// <param name="promptTokens">Required, not empty: the destination sequence's token ids by position, checked against the chunk's tokens.</param>
    /// <exception cref="NotSupportedException">The backend cannot write the destination or read the source, or the layer map differs.</exception>
    /// <exception cref="ArgumentException">The chunk is refused, the position is below the current length, or the chunk does not fit.</exception>
    /// <exception cref="ObjectDisposedException">The entry was disposed.</exception>
    public void AssembleAt(IKvCache destination, int position, ResidentChunkKvEntry entry, string expectedFingerprint, ReadOnlySpan<int> promptTokens)
        => PlaceResident(destination, [entry], [position], explicitPositions: true, expectedFingerprint, promptTokens);

    /// <summary>
    /// Places <paramref name="chunks"/> at <paramref name="positions"/>, leaving the rows between them (holes) unwritten: chunk <c>c</c>'s rows
    /// go to <c>[positions[c], positions[c] + n_c)</c> and its keys are re-rotated by <c>positions[c]</c> (entries are encoded at
    /// <c>0..n-1</c>). Positions must be ascending and non-overlapping, and the first at least <see cref="IKvCache.CurrentLength"/>: rows
    /// already in the cache are never overwritten, and rows in <c>[CurrentLength, positions[0])</c> and in every hole keep their previous
    /// content. On success <c>CurrentLength = positions[^1] + n_last</c>; holes below it are stale until the caller recomputes them.
    /// </summary>
    /// <remarks>
    /// Atomic: the prompt tokens (required), the destination, every chunk (fingerprint, backend tag, shape, tokens) and every position are validated before the first
    /// write, so a refused call leaves the cache unchanged, and only rows inside each entry are read. A failure while writing (device or
    /// allocation error) rolls the cache back to its start length; rows at or above it may then hold partial data but are outside the cache.
    /// </remarks>
    /// <param name="destination">A cache the backend accepts.</param>
    /// <param name="chunks">Chunks to place, ascending by position.</param>
    /// <param name="positions">Target position of each chunk's first row; same count as <paramref name="chunks"/>.</param>
    /// <param name="expectedFingerprint">Fingerprint every chunk must carry (ordinal comparison).</param>
    /// <param name="promptTokens">Required, not empty: the destination sequence's token ids by position; every chunk's tokens must equal
    /// <c>promptTokens[positions[c] .. positions[c] + n_c)</c>, so a chunk never lands on other text (an empty span is refused).</param>
    /// <exception cref="NotSupportedException">The backend cannot write the destination, or the layer map differs.</exception>
    /// <exception cref="ArgumentException">A chunk is refused, the positions are not ascending and disjoint from each other and from the
    /// cached rows, or the chunks do not fit. Nothing is written.</exception>
    public void AssembleAt(IKvCache destination, IReadOnlyList<ChunkKvEntry> chunks, ReadOnlySpan<int> positions, string expectedFingerprint,
        ReadOnlySpan<int> promptTokens)
        => PlaceHost(destination, chunks, positions, explicitPositions: true, expectedFingerprint, promptTokens);

    /// <summary>
    /// As <see cref="AssembleAt(IKvCache, IReadOnlyList{ChunkKvEntry}, ReadOnlySpan{int}, string, ReadOnlySpan{int})"/>, for resident chunks:
    /// rows are copied cache to cache (<see cref="IChunkBackend.CopyRows"/>; on Vulkan device to device), then the keys are re-rotated.
    /// </summary>
    /// <param name="destination">A cache the backend accepts.</param>
    /// <param name="chunks">Resident chunks to place, ascending by position; they are not modified.</param>
    /// <param name="positions">Target position of each chunk's first row.</param>
    /// <param name="expectedFingerprint">Fingerprint every chunk must carry (ordinal comparison).</param>
    /// <param name="promptTokens">Required, not empty: the destination sequence's token ids by position, checked against every chunk's tokens.</param>
    /// <exception cref="NotSupportedException">The backend cannot write the destination or read a source, or the layer map differs.</exception>
    /// <exception cref="ArgumentException">A chunk is refused, the positions are invalid, or the chunks do not fit. Nothing is written.</exception>
    /// <exception cref="ObjectDisposedException">An entry was disposed. Nothing is written.</exception>
    public void AssembleAt(IKvCache destination, IReadOnlyList<ResidentChunkKvEntry> chunks, ReadOnlySpan<int> positions, string expectedFingerprint,
        ReadOnlySpan<int> promptTokens)
        => PlaceResident(destination, chunks, positions, explicitPositions: true, expectedFingerprint, promptTokens);

    private void PlaceHost(IKvCache destination, IReadOnlyList<ChunkKvEntry> chunks, ReadOnlySpan<int> positions, bool explicitPositions,
        string expectedFingerprint, ReadOnlySpan<int> promptTokens)
    {
        ArgumentNullException.ThrowIfNull(chunks);
        RequirePromptTokens(explicitPositions, promptTokens);
        (IPerLayerKvCache perLayer, int start, int[] at) = Validate(destination, chunks.Count, expectedFingerprint, c =>
        {
            ChunkKvEntry chunk = chunks[c] ?? throw new ArgumentException($"Chunk {c} is null.", nameof(chunks));
            return (chunk.ModelFingerprint, chunk.Backend, chunk.TokenIds?.Length ?? 0);
        }, positions, explicitPositions);
        int layers = perLayer.LayerCount;
        for (int c = 0; c < chunks.Count; c++)
        {
            ChunkKvEntry chunk = chunks[c];
            int n = chunk.TokenIds.Length;
            if (chunk.KeysPerLayer is null || chunk.ValuesPerLayer is null
                || chunk.KeysPerLayer.Length != layers || chunk.ValuesPerLayer.Length != layers)
                throw new ArgumentException($"Chunk {c} does not carry K/V for the destination's {layers} layers.", nameof(chunks));
            for (int l = 0; l < layers; l++)
            {
                long expected = (long)n * perLayer.KvStrideOf(l);
                if (chunk.KeysPerLayer[l]?.Length != expected || chunk.ValuesPerLayer[l]?.Length != expected)
                    throw new ArgumentException(
                        $"Chunk {c} layer {l}: expected {expected} K and V floats ({n} tokens x stride {perLayer.KvStrideOf(l)}).", nameof(chunks));
            }
            CheckTokens(c, at[c], chunk.TokenIds, promptTokens);
        }

        try
        {
            for (int c = 0; c < chunks.Count; c++)
            {
                ChunkKvEntry chunk = chunks[c];
                int offset = at[c], n = chunk.TokenIds.Length;
                for (int l = 0; l < layers; l++)
                    _backend.WriteRows(destination, l, offset, chunk.KeysPerLayer[l], chunk.ValuesPerLayer[l]);
                // Keys were encoded at 0..n-1; rotate the placed rows by the offset (NoPE layers are skipped by the backend).
                if (offset != 0)
                    _backend.ShiftKeys(destination, offset, n, offset, _rope);
            }
        }
        catch
        {
            // Row writes advance the cache length as they go: never leave a partly assembled, partly unshifted cache behind.
            destination.Rollback(start);
            throw;
        }
    }

    private void PlaceResident(IKvCache destination, IReadOnlyList<ResidentChunkKvEntry> chunks, ReadOnlySpan<int> positions, bool explicitPositions,
        string expectedFingerprint, ReadOnlySpan<int> promptTokens)
    {
        ArgumentNullException.ThrowIfNull(chunks);
        RequirePromptTokens(explicitPositions, promptTokens);
        (IPerLayerKvCache perLayer, int start, int[] at) = Validate(destination, chunks.Count, expectedFingerprint, c =>
        {
            ResidentChunkKvEntry chunk = chunks[c] ?? throw new ArgumentException($"Chunk {c} is null.", nameof(chunks));
            ObjectDisposedException.ThrowIf(chunk.IsDisposed, chunk);
            return (chunk.ModelFingerprint, chunk.Backend, chunk.Length);
        }, positions, explicitPositions);
        int layers = perLayer.LayerCount;
        for (int c = 0; c < chunks.Count; c++)
        {
            ResidentChunkKvEntry chunk = chunks[c];
            if (ReferenceEquals(chunk.Cache, destination))
                throw new ArgumentException($"Chunk {c}'s own cache is the destination; assemble into a separate cache.", nameof(destination));
            _backend.RequireCache(chunk.Cache);
            if (chunk.Cache is not IPerLayerKvCache src || src.LayerCount != layers)
                throw new ArgumentException($"Chunk {c}'s cache does not hold the destination's {layers} layers.", nameof(chunks));
            for (int l = 0; l < layers; l++)
            {
                if (src.KvStrideOf(l) != perLayer.KvStrideOf(l))
                    throw new ArgumentException(
                        $"Chunk {c} layer {l}: stride {src.KvStrideOf(l)}, destination {perLayer.KvStrideOf(l)}.", nameof(chunks));
            }
            if (chunk.Cache.CurrentLength < chunk.Length)
                throw new ArgumentException($"Chunk {c}'s cache holds {chunk.Cache.CurrentLength} rows for {chunk.Length} tokens.", nameof(chunks));
            CheckTokens(c, at[c], chunk.TokenIds, promptTokens);
        }

        try
        {
            for (int c = 0; c < chunks.Count; c++)
            {
                ResidentChunkKvEntry chunk = chunks[c];
                int offset = at[c], n = chunk.Length;
                for (int l = 0; l < layers; l++)
                    _backend.CopyRows(chunk.Cache, l, 0, destination, offset, n);
                if (offset != 0)
                    _backend.ShiftKeys(destination, offset, n, offset, _rope);
            }
        }
        catch
        {
            destination.Rollback(start);
            throw;
        }
    }

    // Placement at explicit positions is only safe against the prompt's own tokens: the check is mandatory there.
    private static void RequirePromptTokens(bool explicitPositions, ReadOnlySpan<int> promptTokens)
    {
        if (explicitPositions && promptTokens.IsEmpty)
            throw new ArgumentException(
                "AssembleAt needs the destination sequence's token ids (promptTokens) to check every chunk against the prompt; got none.",
                nameof(promptTokens));
    }

    // A chunk placed over a prompt must be the prompt's own tokens at that position (else it is other text: never placed).
    private static void CheckTokens(int c, int position, ReadOnlySpan<int> chunkTokens, ReadOnlySpan<int> promptTokens)
    {
        if (promptTokens.IsEmpty)
            return;
        if ((long)position + chunkTokens.Length > promptTokens.Length)
            throw new ArgumentException(
                $"Chunk {c} at position {position} ({chunkTokens.Length} tokens) runs past the {promptTokens.Length} prompt tokens.", "chunks");
        if (!chunkTokens.SequenceEqual(promptTokens.Slice(position, chunkTokens.Length)))
            throw new ArgumentException($"Chunk {c}'s token ids differ from the prompt's tokens at position {position}.", "chunks");
    }

    // Checks shared by every form: the backend vets the destination; the layer map and strides; per chunk the fingerprint, the backend tag
    // (a mismatch is a miss, never a silent cross-backend placement) and non-emptiness; the positions (running offsets from the current
    // length, or explicit ones that are ascending, disjoint and at or after the current length); the capacity.
    private (IPerLayerKvCache PerLayer, int Start, int[] Positions) Validate(IKvCache destination, int count, string expectedFingerprint,
        Func<int, (string Fingerprint, string Backend, int Tokens)> describe, ReadOnlySpan<int> positions, bool explicitPositions)
    {
        ArgumentNullException.ThrowIfNull(destination);
        ArgumentNullException.ThrowIfNull(expectedFingerprint);
        _backend.RequireCache(destination);
        if (destination is not IPerLayerKvCache perLayer)
            throw new NotSupportedException($"Chunk assembly needs per-layer KV strides; {destination.GetType().Name} has none.");

        int layers = perLayer.LayerCount;
        if (layers != _config.NumLayers)
            throw new NotSupportedException(
                $"The destination holds {layers} KV layers for a {_config.NumLayers}-layer model (shared-KV layer map); not supported.");
        int headDim = _config.HeadDim;
        for (int l = 0; l < layers; l++)
        {
            if (perLayer.KvStrideOf(l) % headDim != 0)
                throw new ArgumentException($"Layer {l} KV stride {perLayer.KvStrideOf(l)} is not a multiple of head dim {headDim}.", nameof(destination));
        }
        if (explicitPositions && positions.Length != count)
            throw new ArgumentException($"{positions.Length} positions for {count} chunks.", nameof(positions));

        int start = destination.CurrentLength;
        int[] at = new int[count];
        long next = start; // the first position the next chunk may use
        for (int c = 0; c < count; c++)
        {
            (string fingerprint, string backend, int n) = describe(c);
            if (!string.Equals(fingerprint, expectedFingerprint, StringComparison.Ordinal))
                throw new ArgumentException($"Chunk {c} has model fingerprint '{fingerprint}', expected '{expectedFingerprint}'.", "chunks");
            if (!string.Equals(backend, _backend.Tag, StringComparison.Ordinal))
                throw new ArgumentException(
                    $"Chunk {c} was encoded by backend '{backend}', but this assembler places through backend '{_backend.Tag}'; "
                    + "convert it explicitly or treat it as a miss.", "chunks");
            if (n == 0)
                throw new ArgumentException($"Chunk {c} is empty.", "chunks");
            long position = next;
            if (explicitPositions)
            {
                position = positions[c];
                if (position < next)
                    throw new ArgumentException(c == 0
                        ? $"Chunk 0 position {position} is below the destination's current length {start}; cached rows are never overwritten."
                        : $"Chunk {c} position {position} overlaps or precedes chunk {c - 1}, which ends at {next}.", nameof(positions));
            }
            at[c] = (int)position;
            next = position + n;
        }
        if (next > destination.MaxLength)
            throw new ArgumentException($"Chunks need positions up to {next - 1} but the destination holds {destination.MaxLength}.", "chunks");
        return (perLayer, start, at);
    }
}
