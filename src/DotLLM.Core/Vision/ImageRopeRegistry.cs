using System.Runtime.CompilerServices;

namespace DotLLM.Core.Vision;

/// <summary>The geometry of one image in a sequence, kept (without its embeddings) so later forwards can place text after it (issue #2073).</summary>
/// <param name="Start">Absolute slot of the first image row.</param>
/// <param name="Tokens">Image rows.</param>
/// <param name="GridWidth">Merged grid width.</param>
/// <param name="GridHeight">Merged grid height.</param>
public readonly record struct ImageGeometry(int Start, int Tokens, int GridWidth, int GridHeight)
{
    /// <summary>One past the last slot of the image.</summary>
    public int End => Start + Tokens;

    /// <summary>How far the image makes the logical position trail the slot (<see cref="MropePositions.Delta(int, int, int)"/>).</summary>
    public int Delta => MropePositions.Delta(Tokens, GridWidth, GridHeight);
}

/// <summary>
/// Slot-scoped rope bookkeeping for the sequences that hold images (issue #2073), shared by the CPU, Vulkan and CUDA Qwen3.5 hybrid models so they cannot drift.
/// </summary>
/// <remarks>
/// The registry keeps, per KV cache, the geometry of the images the sequence holds. A forward without images asks it for the logical (rope) position of each of its
/// slots: <c>slot - (sum of the deltas of the images that END at or before the slot)</c>. Because the shift is a function of the slot and not one number for the whole
/// sequence, a <c>Rollback</c> below an image, or a restart at slot 0, cannot leave a stale delta applied to text that no longer follows the image: a forward that begins at or
/// before an image's first slot drops that image (it is no longer in the cache), and a forward that begins inside an image is refused (its rows cannot be re-fed as text).
/// </remarks>
public sealed class ImageRopeRegistry
{
    private sealed class Entry { public ImageGeometry[] Images = []; }

    private readonly ConditionalWeakTable<object, Entry> _entries = new();

    /// <summary>Records the images of the sequence <paramref name="key"/> (replacing what was recorded; a prefill chunk passes the whole request's spans every call).</summary>
    public void Register(object key, IReadOnlyList<ImageSpan> images)
    {
        var geo = new ImageGeometry[images.Count];
        for (int i = 0; i < geo.Length; i++)
        {
            var e = images[i].Embeddings;
            geo[i] = new ImageGeometry(images[i].Start, e.Tokens, e.GridWidth, e.GridHeight);
        }
        _entries.AddOrUpdate(key, new Entry { Images = geo });
    }

    /// <summary>Forgets the images of <paramref name="key"/>.</summary>
    public void Clear(object key) => _entries.Remove(key);

    /// <summary>Total delta of the images currently recorded for <paramref name="key"/> (0 when none; a test seam and the MTP guard's input).</summary>
    public int DeltaFor(object key)
    {
        if (!_entries.TryGetValue(key, out var e)) return 0;
        int d = 0;
        foreach (var g in e.Images) d += g.Delta;
        return d;
    }

    /// <summary>
    /// Logical positions for a forward that carries no images. Drops the images that start at or after the first slot (a restart or a rollback below them), then fills
    /// <paramref name="logical"/> and returns <see langword="true"/> when an image remains in front of the slots (the forward needs the shifted positions); returns
    /// <see langword="false"/> (and leaves <paramref name="logical"/> untouched) when nothing shifts them. A refused forward leaves the registry exactly as it was.
    /// </summary>
    /// <exception cref="InvalidOperationException">A slot lies inside a recorded image: the image rows would have to be re-fed as text.</exception>
    public bool TryLogicalPositions(object key, ReadOnlySpan<int> slots, Span<int> logical)
    {
        if (slots.Length == 0 || !_entries.TryGetValue(key, out var e)) return false;
        int keep = KeptImages(e, slots);
        bool shifts = keep > 0 && Fill(e, keep, slots, logical);   // may throw: nothing has been truncated yet
        if (keep < e.Images.Length) e.Images = e.Images[..keep];   // the rest are no longer in the cache
        if (keep == 0) _entries.Remove(key);
        return shifts;
    }

    /// <summary>
    /// <see cref="TryLogicalPositions"/> without any side effect (a test seam and a query for callers that must not change the sequence): the logical positions the forward over
    /// <paramref name="slots"/> WOULD use, with the same drop rule applied to a copy.
    /// </summary>
    /// <exception cref="InvalidOperationException">A slot lies inside a recorded image.</exception>
    public bool PeekLogicalPositions(object key, ReadOnlySpan<int> slots, Span<int> logical)
    {
        if (slots.Length == 0 || !_entries.TryGetValue(key, out var e)) return false;
        int keep = KeptImages(e, slots);
        return keep > 0 && Fill(e, keep, slots, logical);
    }

    private static int KeptImages(Entry e, ReadOnlySpan<int> slots)
    {
        int first = slots[0];
        foreach (int s in slots) if (s < first) first = s;
        int keep = 0;
        while (keep < e.Images.Length && e.Images[keep].Start < first) keep++;
        return keep;
    }

    private static bool Fill(Entry e, int keep, ReadOnlySpan<int> slots, Span<int> logical)
    {
        for (int i = 0; i < slots.Length; i++)
        {
            int p = slots[i], shift = 0;
            for (int k = 0; k < keep; k++)
            {
                var g = e.Images[k];
                if (p >= g.End) shift += g.Delta;
                else if (p >= g.Start)
                    throw new InvalidOperationException($"slot {p} lies inside an image of this sequence (slots {g.Start}..{g.End - 1}): the image rows cannot be re-fed as text.");
            }
            logical[i] = p - shift;
        }
        return true;
    }
}
