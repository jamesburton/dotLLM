using DotLLM.ChunkReuse.Selectors;

namespace DotLLM.ChunkReuse.Applied;

/// <summary>A verified chunk hit in a prompt: the chunk's tokens are <c>promptIds[TokenStart .. TokenStart + TokenCount)</c>.</summary>
/// <param name="TokenStart">Prompt position of the chunk's first token.</param>
/// <param name="TokenCount">Number of tokens (the stored entry's length).</param>
public readonly record struct ReuseSpan(int TokenStart, int TokenCount);

/// <summary>
/// One stored chunk placed in the destination cache: entry rows <c>0..Length-1</c> go to positions
/// <c>[Position, Position + Length)</c>, keys re-rotated by <see cref="ShiftDelta"/>.
/// </summary>
/// <param name="SpanIndex">Index of the hit in the list given to <see cref="ReuseLayout.Plan"/>.</param>
/// <param name="Position">Target position of the chunk's first row.</param>
/// <param name="Length">Rows placed (the whole entry).</param>
public readonly record struct ChunkPlacement(int SpanIndex, int Position, int Length)
{
    /// <summary>The RoPE shift the keys need: entries are encoded at positions <c>0..n-1</c>, so the delta is the target position.</summary>
    public int ShiftDelta => Position;
}

/// <summary>
/// The plan for seeding a prompt's KV cache from stored chunks (applied reuse, policies <c>balanced</c> / <c>fast</c>): which hits are
/// placed where, which positions of the reuse region are <b>holes</b> (glue text, misses, any non-placed token), and which positions are
/// recomputed. The caller restores <see cref="RegionStart"/> exact rows, places every <see cref="Placements"/> entry
/// (<see cref="ChunkAssembler.AssembleAt(DotLLM.Core.Attention.IKvCache, IReadOnlyList{ChunkKvEntry}, ReadOnlySpan{int}, string, ReadOnlySpan{int})"/>),
/// recomputes <see cref="Selection"/> in ascending order over <c>promptIds[0 .. RegionEnd)</c> (<c>SelectiveRecomputer.Recompute</c>), and
/// prefills <c>[RegionEnd, promptLength)</c> normally.
/// </summary>
/// <remarks>
/// <para>
/// <b>Invariants</b> (when <see cref="IsReuse"/>): <c>RegionStart ≤ first placement</c>; placements ascending, disjoint, inside
/// <c>[RegionStart, RegionEnd)</c>, the last one ending at <see cref="RegionEnd"/>; <c>RegionEnd &lt; promptLength</c> (at least one tail
/// token is prefilled, which yields the first-token logits); <see cref="Selection"/> strictly ascending, inside the region, and a
/// superset of every hole. Every region position is placed or a hole: <c>PlacedRows + HoleRows = RegionEnd − RegionStart</c>.
/// </para>
/// <para>
/// <b>Holes are always recomputed.</b> A hole row is never written by assembly, so it holds whatever the cache held before; selecting it
/// makes the recompute write it before any later row reads it (ascending order, and a forward writes a layer's rows before that layer's
/// attention). Holes before the first placement attend only to exact rows, so they come out exact: the lineage boundary
/// <see cref="FirstApproxRow"/> is the first placed position.
/// </para>
/// <para>
/// <b>Chunk rows</b> are picked by <see cref="ChunkStartsSelector"/> over a context of the placed chunks: equal-length prefixes of each
/// placed chunk, round robin by offset. In the lab's context chunk 0 sits at position 0 and is exact; in a prompt every placed chunk follows
/// the restored prefix or glue and is stale, so a one-token stand-in for the rows before the region takes chunk 0's role (ranked last,
/// never picked).
/// </para>
/// <para>Anything the plan cannot vouch for degrades to "no reuse" (<see cref="RegionEnd"/> == <see cref="RegionStart"/>) with a
/// <see cref="Reason"/>; the caller then prefills normally.</para>
/// </remarks>
/// <param name="RegionStart">First position of the reuse region: the restored prefix length.</param>
/// <param name="RegionEnd">End (exclusive) of the region: the end of the last placement. Equal to <see cref="RegionStart"/> means no reuse.</param>
/// <param name="Placements">Placed chunks, ascending by position.</param>
/// <param name="Selection">Positions to recompute, strictly ascending: every hole plus the chunk-start rows.</param>
/// <param name="PlacedRows">Rows written from stored entries (the report's <c>chunk_reused</c>).</param>
/// <param name="ChunkRowsSelected">Placed rows that are recomputed (<c>chunk_recomputed</c>, a subset of <see cref="PlacedRows"/>).</param>
/// <param name="HoleRows">Region rows not placed; all recomputed (they count as <c>prefilled</c>).</param>
public sealed record ReuseLayout(int RegionStart, int RegionEnd, IReadOnlyList<ChunkPlacement> Placements, int[] Selection,
    int PlacedRows, int ChunkRowsSelected, int HoleRows)
{
    /// <summary>Default minimum placed rows for reuse to be worth its overhead.</summary>
    public const int DefaultMinPlacedTokens = 256;

    /// <summary>Stable reason strings for "no reuse" (the server reports them).</summary>
    public static class Reasons
    {
        /// <summary>No hit can be placed (none given, all inside or straddling the restored prefix, invalid, or ending at the prompt end).</summary>
        public const string NoHits = "no_hits";

        /// <summary>Fewer placed rows than the minimum.</summary>
        public const string TooLittleReuse = "too_little_reuse";

        /// <summary>The prompt ids do not have the planned length (the prompt was re-tokenised differently).</summary>
        public const string PromptIdsChanged = "prompt_ids_changed";
    }

    /// <summary>Why there is no reuse; null when <see cref="IsReuse"/>.</summary>
    public string? Reason { get; init; }

    /// <summary>The holes as maximal runs of consecutive positions, ascending (the gap token runs the recompute fills).</summary>
    public IReadOnlyList<ReuseSpan> Holes { get; init; } = [];

    /// <summary>True when at least one chunk is placed.</summary>
    public bool IsReuse => RegionEnd > RegionStart;

    /// <summary>
    /// The first approximate row (lineage handoff, e.g. <c>PrefixCache.Store(..., firstApproxRow)</c>): every row at or after the first
    /// placed position is approximate; rows below it are exact. Null when there is no reuse.
    /// </summary>
    public int? FirstApproxRow => IsReuse ? Placements[0].Position : null;

    /// <summary>
    /// Plans the reuse of <paramref name="hits"/> in a prompt whose first <paramref name="restoredRows"/> rows are already in the cache.
    /// Hits are taken in position order; a hit is dropped when it is empty or out of range, starts below <paramref name="restoredRows"/>
    /// (inside or straddling the restored prefix: those rows are exact already), overlaps an earlier kept hit, or ends at the prompt end
    /// (no tail token would remain).
    /// </summary>
    /// <param name="promptLength">Prompt tokens; at least 1.</param>
    /// <param name="restoredRows">Rows already in the cache (exact or restored prefix); at least 0. At or past the prompt end: no reuse.</param>
    /// <param name="hits">Verified hits (any order); <see cref="ChunkPlacement.SpanIndex"/> refers to this list.</param>
    /// <param name="promptIds">The prompt's token ids; a length other than <paramref name="promptLength"/> means no reuse
    /// (<see cref="Reasons.PromptIdsChanged"/>).</param>
    /// <param name="budget">Fraction of placed rows to recompute, in <c>[0, 1]</c> (<c>balanced</c> 0.20, <c>fast</c> 0.05, naive 0).
    /// Rounded half away from zero; holes are extra.</param>
    /// <param name="minPlacedTokens">Fewer placed rows than this means no reuse (<see cref="Reasons.TooLittleReuse"/>).</param>
    /// <returns>The layout; check <see cref="IsReuse"/>.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="hits"/> is null.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A length or count is out of range, or the budget is not a finite value in <c>[0, 1]</c>.</exception>
    public static ReuseLayout Plan(int promptLength, int restoredRows, IReadOnlyList<ReuseSpan> hits, ReadOnlySpan<int> promptIds,
        double budget, int minPlacedTokens = DefaultMinPlacedTokens)
    {
        ArgumentNullException.ThrowIfNull(hits);
        ArgumentOutOfRangeException.ThrowIfLessThan(promptLength, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(restoredRows);
        ArgumentOutOfRangeException.ThrowIfNegative(minPlacedTokens);
        if (!double.IsFinite(budget) || budget < 0 || budget > 1)
            throw new ArgumentOutOfRangeException(nameof(budget), budget, "The recompute budget must be a finite fraction in [0, 1].");

        if (promptIds.Length != promptLength)
            return None(restoredRows, Reasons.PromptIdsChanged);
        if (restoredRows >= promptLength)
            return None(restoredRows, Reasons.NoHits);

        // Kept hits in position order (ties: list order), first come first kept.
        int[] order = Enumerable.Range(0, hits.Count).OrderBy(i => hits[i].TokenStart).ThenBy(i => i).ToArray();
        var placements = new List<ChunkPlacement>();
        int end = restoredRows;
        foreach (int i in order)
        {
            ReuseSpan h = hits[i];
            if (h.TokenCount <= 0 || h.TokenStart < restoredRows || h.TokenStart < end)
                continue;
            long hitEnd = (long)h.TokenStart + h.TokenCount;
            if (hitEnd >= promptLength) // past the end, or no tail token left
                continue;
            placements.Add(new ChunkPlacement(i, h.TokenStart, h.TokenCount));
            end = (int)hitEnd;
        }
        if (placements.Count == 0)
            return None(restoredRows, Reasons.NoHits);
        int placedRows = placements.Sum(p => p.Length);
        if (placedRows < minPlacedTokens)
            return None(restoredRows, Reasons.TooLittleReuse);

        // Holes: region positions not covered by a placement.
        var holes = new List<ReuseSpan>();
        var selection = new List<int>();
        int cursor = restoredRows;
        foreach (ChunkPlacement p in placements)
        {
            if (p.Position > cursor)
            {
                holes.Add(new ReuseSpan(cursor, p.Position - cursor));
                for (int pos = cursor; pos < p.Position; pos++) selection.Add(pos);
            }
            cursor = p.Position + p.Length;
        }
        int holeRows = selection.Count;

        // Chunk rows: chunk-start prefixes of every placed chunk, the stand-in chunk 0 ranked last and never taken.
        int chunkRows = (int)Math.Round(budget * placedRows, MidpointRounding.AwayFromZero);
        if (chunkRows > 0)
        {
            var chunkIds = new List<int[]>(placements.Count + 1) { new[] { 0 } };
            foreach (ChunkPlacement p in placements) chunkIds.Add(promptIds.Slice(p.Position, p.Length).ToArray());
            var context = new ChunkedContext(chunkIds, ReadOnlySpan<int>.Empty);
            int[] rank = new ChunkStartsSelector().Rank(context, seed: 0);
            int[] starts = context.ChunkStarts;
            for (int r = 0; r < chunkRows; r++)
            {
                int index = rank[r];
                int c = context.ChunkOf(index);
                if (c == 0)
                    throw new InvalidOperationException("The chunk-starts ranking reached the stand-in chunk before the budget was spent.");
                selection.Add(placements[c - 1].Position + (index - starts[c]));
            }
        }
        int[] sorted = selection.ToArray();
        Array.Sort(sorted);

        return new ReuseLayout(restoredRows, end, placements, sorted, placedRows, chunkRows, holeRows) { Holes = holes };
    }

    private static ReuseLayout None(int restoredRows, string reason)
        => new(restoredRows, restoredRows, [], [], 0, 0, 0) { Reason = reason };
}
