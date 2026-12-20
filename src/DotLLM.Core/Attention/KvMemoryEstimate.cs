namespace DotLLM.Core.Attention;

/// <summary>How a backend keeps the rows of a windowed layer while it compacts (what the estimate must add on top of the rings).</summary>
public enum KvMoveScratch
{
    /// <summary>Moves are done in place (the CPU cache moves with an overlap-safe memmove).</summary>
    None,

    /// <summary>One scratch allocated with the cache and kept for its lifetime: K and V of the largest kept range (Vulkan).</summary>
    Persistent,

    /// <summary>A staging buffer allocated for the duration of one overlapping move, then freed (CUDA): the peak is charged, not the steady state.</summary>
    Transient,
}

/// <summary>
/// A backend's byte layout of one cache layer, the only per-backend input of <see cref="KvMemoryEstimate"/>. Each backend supplies the SAME
/// function its cache allocates with, so the estimate cannot drift from the allocation: F32 / F16 rows, Q8_0 / Q4_0 blocks, or TurboQuant
/// codes + norms with their guard word and word rounding.
/// </summary>
/// <param name="LayerBytes">Bytes of the K and V buffers of one layer that holds <c>rows</c> positions: <c>(layer, rows) =&gt; bytes</c>, including any
/// per-buffer guard word and rounding the cache adds. Must be non-decreasing in <c>rows</c>.</param>
/// <param name="RowBytes">Bytes of one position of the layer's K and V (what a compaction moves per kept row).</param>
/// <param name="FixedBytes">Bytes the cache holds besides its layers (TurboQuant centroid and sign tables).</param>
public sealed record KvLayout(Func<int, int, long> LayerBytes, Func<int, long> RowBytes, long FixedBytes = 0);

/// <summary>
/// One shared calculation of KV-cache device/host memory that honours sliding-window rings (issue #2440). Everything that prints, plans or
/// admits KV bytes (the CLI memory line, the dense context fit, the layer split, the admission check) uses this instead of
/// <c>slots x context x row</c>, which charged full-length rows to windowed layers and so refused contexts that fit.
/// </summary>
/// <remarks>
/// It never under-counts: <see cref="KvEstimate.SteadyBytes"/> is the rings' own allocation (the same <see cref="SlidingWindowRows"/> arithmetic the
/// caches use), <see cref="KvEstimate.ScratchBytes"/> the compaction scratch, and <see cref="KvEstimate.ResizePeakExtraBytes"/> the extra the
/// biggest regrow holds while the old and the new buffer are both alive. <see cref="KvEstimate.PeakBytes"/> is the figure an admission check
/// must be charged.
/// </remarks>
public static class KvMemoryEstimate
{
    /// <summary>Estimates a cache of <paramref name="maxSeqLen"/> positions.</summary>
    /// <param name="geometry">Per-layer geometry; its sliding windows decide which layers are rings (build it with compact windows when the cache will).</param>
    /// <param name="maxSeqLen">Positions the cache holds.</param>
    /// <param name="layout">The backend's byte layout.</param>
    /// <param name="scratch">How the backend stages overlapping compaction moves.</param>
    /// <param name="baseAlignment">The cache's <see cref="SlidingWindowRows"/> base alignment (Vulkan 256, CPU / CUDA 1).</param>
    /// <param name="growOnly">The cache's <c>growOnly</c> flag (Vulkan true).</param>
    /// <param name="appendRows">Rows of the largest append (the prefill chunk): a ring grows when one append exceeds its free half. 0 charges no growth.</param>
    /// <returns>The estimate.</returns>
    public static KvEstimate Estimate(KvGeometry geometry, int maxSeqLen, KvLayout layout, KvMoveScratch scratch,
        int baseAlignment = 1, bool growOnly = false, int appendRows = 0)
    {
        ArgumentNullException.ThrowIfNull(layout);
        ArgumentOutOfRangeException.ThrowIfNegative(maxSeqLen);
        var rows = geometry.HasSlidingWindows ? new SlidingWindowRows(geometry, maxSeqLen, growOnly, baseAlignment) : null;
        long steady = 0, scratchBytes = 0, growthSum = 0, oldestMoving = 0;
        for (int l = 0; l < geometry.LayerCount; l++)
        {
            int cap = rows?.CapacityOf(l) ?? maxSeqLen;
            steady += layout.LayerBytes(l, cap);
            if (rows is null || !rows.IsWindowed(l)) continue;

            if (scratch != KvMoveScratch.None)
                scratchBytes = Math.Max(scratchBytes, rows.MaxKeptRows(l) * layout.RowBytes(l));

            // The largest ring one append can ask for (SlidingWindowRows.TryPlan: capacity = maxPos - newBase + 1). EVERY windowed layer regrows in the
            // same forward and keeps the bigger buffer (CUDA until a later compaction shrinks it, Vulkan for good), so the growth of all of them adds up.
            int w = geometry.SlidingWindowOf(l);
            long grown = Math.Min(maxSeqLen, (long)appendRows + (w - 1 + SlidingWindowRows.Margin) + (baseAlignment - 1));
            if (appendRows > 0 && grown > cap)
            {
                growthSum += layout.LayerBytes(l, (int)grown) - layout.LayerBytes(l, cap);
                // The layer being moved holds its old and its new buffer at once. Its old buffer may already be a grown one (appends after a growth), so
                // the bound is the grown size, not the base capacity.
                oldestMoving = Math.Max(oldestMoving, layout.LayerBytes(l, (int)grown));
            }
        }

        steady += layout.FixedBytes;
        long resizeExtra = growthSum > 0 ? growthSum + oldestMoving : 0;
        return new KvEstimate(steady, scratch == KvMoveScratch.Persistent ? scratchBytes : 0, scratch == KvMoveScratch.Transient ? scratchBytes : 0, resizeExtra);
    }

    /// <summary>
    /// The estimate as <c>fixed + perToken x context</c>, the shape the context fits take (<see cref="Configuration.DeviceMemoryBudget.MaxFittingContext"/>):
    /// rings cost the same at every context past their capacity (fixed), full layers cost per token. Valid for contexts of at least
    /// <see cref="KvLinearEstimate.MinContext"/>; below it the cache is smaller than the model says, so charging it is conservative.
    /// </summary>
    /// <param name="geometry">Per-layer geometry (compact windows).</param>
    /// <param name="layout">Byte layout.</param>
    /// <param name="scratch">Scratch kind.</param>
    /// <param name="baseAlignment">Base alignment.</param>
    /// <param name="growOnly">Grow-only rings.</param>
    /// <param name="appendRows">Largest append.</param>
    /// <returns>The linear model.</returns>
    public static KvLinearEstimate Linear(KvGeometry geometry, KvLayout layout, KvMoveScratch scratch,
        int baseAlignment = 1, bool growOnly = false, int appendRows = 0)
    {
        // Two probe contexts past every ring give the per-token slope and the fixed part exactly (layer bytes are linear in rows for full layers).
        int minContext = 1;
        for (int l = 0; l < geometry.LayerCount; l++)
        {
            int w = geometry.SlidingWindowOf(l);
            if (geometry.HasSlidingWindows && w > 0)
                minContext = Math.Max(minContext, 2 * (w - 1 + SlidingWindowRows.Margin) + baseAlignment - 1 + Math.Max(0, appendRows));
        }

        // Slope: only full layers grow with the context (a ring costs the same at every context past its capacity); RowBytes is exact.
        long perToken = 0;
        for (int l = 0; l < geometry.LayerCount; l++)
            if (geometry.SlidingWindowOf(l) <= 0) perToken += layout.RowBytes(l);

        // Fixed part: what the full estimate holds beyond the slope, taken at two contexts so a guard word or a norm round-up that
        // moves with the row count can only raise it. Never negative, never below either probe.
        int a = minContext, b = minContext + 4096;
        long fixedBytes = Math.Max(0, Math.Max(
            Estimate(geometry, a, layout, scratch, baseAlignment, growOnly, appendRows).PeakBytes - perToken * a,
            Estimate(geometry, b, layout, scratch, baseAlignment, growOnly, appendRows).PeakBytes - perToken * b));
        return new KvLinearEstimate(fixedBytes, perToken, minContext);
    }
}

/// <summary>A KV memory estimate for one cache.</summary>
/// <param name="SteadyBytes">Bytes of every layer's K and V buffers once allocated.</param>
/// <param name="PersistentScratchBytes">Compaction scratch allocated with the cache (Vulkan).</param>
/// <param name="TransientScratchBytes">Largest staging buffer a compaction allocates for a moment (CUDA).</param>
/// <param name="ResizePeakExtraBytes">Extra bytes alive while the biggest regrow holds both the old and the new buffer.</param>
public readonly record struct KvEstimate(long SteadyBytes, long PersistentScratchBytes, long TransientScratchBytes, long ResizePeakExtraBytes)
{
    /// <summary>Scratch that is part of the cache (not a transient peak).</summary>
    public long ScratchBytes => PersistentScratchBytes;

    /// <summary>Bytes held once the cache exists.</summary>
    public long ResidentBytes => SteadyBytes + PersistentScratchBytes;

    /// <summary>The most the cache holds at any moment: resident, plus the larger of a transient staging buffer and a regrow's extra.</summary>
    public long PeakBytes => ResidentBytes + Math.Max(TransientScratchBytes, ResizePeakExtraBytes);
}

/// <summary>The linear form of <see cref="KvMemoryEstimate"/> for context fits: <c>FixedBytes + PerTokenBytes x context</c>.</summary>
/// <param name="FixedBytes">Bytes independent of the context (rings, scratch, guard words, resize peak).</param>
/// <param name="PerTokenBytes">Bytes per context token (full layers).</param>
/// <param name="MinContext">Smallest context for which the model is exact; smaller contexts are over-charged.</param>
public readonly record struct KvLinearEstimate(long FixedBytes, long PerTokenBytes, int MinContext)
{
    /// <summary>Bytes at <paramref name="context"/> positions (peak).</summary>
    /// <param name="context">Context tokens.</param>
    /// <returns>Bytes.</returns>
    public long BytesAt(long context) => FixedBytes + PerTokenBytes * context;
}

/// <summary>The <see cref="KvLayout"/> every backend shares for the formats whose layout is plain arithmetic.</summary>
public static class KvLayouts
{
    /// <summary>Dense rows of <paramref name="bytesPerElement"/> bytes (F32 4, F16 2): K and V of <c>rows x stride</c> elements.</summary>
    /// <param name="geometry">Per-layer geometry.</param>
    /// <param name="bytesPerElement">Bytes per stored element.</param>
    /// <returns>The layout.</returns>
    public static KvLayout Dense(KvGeometry geometry, int bytesPerElement)
    {
        var g = geometry;
        return new KvLayout((l, rows) => 2L * rows * g.KvStrideOf(l) * bytesPerElement, l => 2L * g.KvStrideOf(l) * bytesPerElement);
    }

    /// <summary>
    /// TurboQuant codes + norms (the in-place cache of every backend): per side, the codes plus the 4-byte guard word of the straddle read, and
    /// the norms rounded up to a whole word.
    /// </summary>
    /// <param name="layout">The TurboQuant layout (uniform geometry).</param>
    /// <returns>The layout.</returns>
    public static KvLayout TurboQuant(TurboQuantLayout layout)
    {
        var l = layout;
        // Centroid table (2^bits floats) and the K and V rotation signs (head dim floats each), which the device caches upload once.
        long fixedBytes = (1L << l.MseBits) * sizeof(float) + 2L * l.HeadDim * sizeof(float);
        return new KvLayout(
            (_, rows) => 2 * (l.CodeBytesPerLayer(rows) + (l.NormBytesPerLayer(rows) + 3) / 4 * 4),
            _ => 2L * l.NumKvHeads * (l.CodeUintsPerVec * 4L + l.NormBytes),
            fixedBytes);
    }
}
