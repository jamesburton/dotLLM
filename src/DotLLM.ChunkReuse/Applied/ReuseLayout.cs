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

/// <summary>A hit the plan did not place, and why (<see cref="ReuseLayout.DropReasons"/>, or the layout's own reason when nothing is placed).</summary>
/// <param name="SpanIndex">Index of the hit in the list given to <see cref="ReuseLayout.Plan"/>.</param>
/// <param name="Reason">Stable reason string.</param>
public readonly record struct DroppedHit(int SpanIndex, string Reason);

/// <summary>
/// The plan for seeding a prompt's KV cache from stored chunks (applied reuse, policies <c>balanced</c> / <c>fast</c>): which hits are
/// placed where, which positions of the reuse region are <b>holes</b> (glue text, misses, any non-placed token), and which positions are
/// recomputed. The caller restores <see cref="RegionStart"/> rows, places every <see cref="Placements"/> entry
/// (<see cref="ChunkAssembler.AssembleAt(DotLLM.Core.Attention.IKvCache, IReadOnlyList{ChunkKvEntry}, ReadOnlySpan{int}, string, ReadOnlySpan{int})"/>,
/// which checks each entry's token ids against the prompt), recomputes <see cref="Selection"/> in ascending order over
/// <c>promptIds[0 .. RegionEnd)</c> (<c>SelectiveRecomputer.Recompute</c>), and prefills <c>[RegionEnd, promptLength)</c> normally.
/// </summary>
/// <remarks>
/// <para>
/// <b>Invariants</b> (when <see cref="IsReuse"/>): <c>RegionStart ≤ first placement</c>; placements ascending, disjoint, inside
/// <c>[RegionStart, RegionEnd)</c>, the last one ending at <see cref="RegionEnd"/>; <c>RegionEnd &lt; promptLength</c> (at least one tail
/// token is prefilled, which yields the first-token logits); <see cref="Selection"/> strictly ascending, inside the region, and a
/// superset of every hole. Every region position is placed or a hole: <c>PlacedRows + HoleRows = RegionEnd − RegionStart</c>.
/// </para>
/// <para>
/// <b>Holes are always recomputed.</b> A hole row is never written by assembly, so it holds whatever the cache held before (possibly
/// uninitialised memory); selecting it makes the recompute write it before any later row reads it (ascending order, and a forward writes a
/// layer's rows before that layer's attention).
/// </para>
/// <para>
/// <b>Hits are taken greedily in position order:</b> of two overlapping hits the one that starts first is kept, even if it is shorter.
/// </para>
/// <para>
/// <b>Budget.</b> <c>round(budget × PlacedRows)</c> chunk rows, picked by <see cref="ChunkStartsSelector"/> over a context of the placed
/// chunks: equal-length prefixes of each placed chunk, round robin by offset. In the lab's context chunk 0 sits at position 0 and is exact;
/// in a prompt every placed chunk follows the restored prefix or glue and is stale, so a one-token stand-in for the rows before the region
/// takes chunk 0's role (ranked last, never picked). This differs from the E4 / G2b lab budget, which is a fraction of the whole context
/// <i>including</i> the exact chunk 0: per placed chunk, <c>budget = 0.20</c> here recomputes <c>(N−1)/N</c> of the lab's prefix depth at the
/// same nominal budget (about 94 % with ~16 symbol chunks, 83–88 % with 6–8 fixed 512-token chunks), and every hole is recomputed on top.
/// </para>
/// <para>
/// <b>Re-planning.</b> The plan is pure. If a placed entry turns out to be unusable (missing at load, wrong header), the caller must
/// <b>re-plan without that hit</b> rather than leave its rows unwritten: only a re-plan selects the new hole and moves
/// <see cref="FirstApproxRow"/>.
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
        /// <summary>No hit can be placed (none given, or every hit was dropped: see <see cref="Dropped"/>).</summary>
        public const string NoHits = "no_hits";

        /// <summary>Fewer placed rows than the minimum.</summary>
        public const string TooLittleReuse = "too_little_reuse";

        /// <summary>The prompt ids do not have the planned length. Only the length is compared here unless the caller passes the
        /// planned ids (<c>expectedPromptIds</c>); token identity of every placed chunk is checked again at placement by
        /// <see cref="ChunkAssembler.AssembleAt(DotLLM.Core.Attention.IKvCache, IReadOnlyList{ChunkKvEntry}, ReadOnlySpan{int}, string, ReadOnlySpan{int})"/>.</summary>
        public const string PromptLengthChanged = "prompt_length_changed";

        /// <summary>The prompt ids differ from the planned ids (<c>expectedPromptIds</c>) at some position.</summary>
        public const string PromptIdsChanged = "prompt_ids_changed";

        /// <summary>The restored prefix already covers the whole prompt: nothing after it to place.</summary>
        public const string PrefixCoversPrompt = "prefix_covers_prompt";
    }

    /// <summary>Stable reason strings for a single dropped hit (<see cref="DroppedHit"/>).</summary>
    public static class DropReasons
    {
        /// <summary>Empty, negative start, or past the prompt end.</summary>
        public const string Invalid = "invalid";

        /// <summary>Wholly inside the restored prefix: its rows are already restored (report as <c>prefix</c>).</summary>
        public const string InsidePrefix = "inside_prefix";

        /// <summary>Starts inside the restored prefix and ends after it: not placed, its tail is prefilled.</summary>
        public const string StraddlesPrefix = "straddles_prefix";

        /// <summary>Overlaps an earlier kept hit.</summary>
        public const string Overlap = "overlap";

        /// <summary>Ends exactly at the prompt end: no tail token would remain.</summary>
        public const string AtPromptEnd = "at_prompt_end";
    }

    /// <summary>Why there is no reuse; null when <see cref="IsReuse"/>.</summary>
    public string? Reason { get; init; }

    /// <summary>The holes as maximal runs of consecutive positions, ascending (the gap token runs the recompute fills).</summary>
    public IReadOnlyList<ReuseSpan> Holes { get; init; } = [];

    /// <summary>
    /// Every hit that was not placed, in list order, with its reason. When nothing is placed for a layout-level reason
    /// (<see cref="Reason"/> other than <see cref="Reasons.NoHits"/>), every hit not dropped for its own reason carries the layout's reason.
    /// Used for the report's <c>chunks{prefix, hit, miss}</c> counts.
    /// </summary>
    public IReadOnlyList<DroppedHit> Dropped { get; init; } = [];

    /// <summary>True when at least one chunk is placed.</summary>
    public bool IsReuse => RegionEnd > RegionStart;

    /// <summary>
    /// The placement-side lineage bound: the first placed position. Every row at or after it is approximate. Rows below it are as exact
    /// as the restored prefix they attend to: exact only if the restored rows are exact. The caller therefore stores
    /// <c>min(restored entry's FirstApproxRow, this)</c> (e.g. <c>PrefixCache.Store(..., firstApproxRow)</c>). Null when there is no reuse.
    /// </summary>
    public int? FirstApproxRow => IsReuse ? Placements[0].Position : null;

    /// <summary>
    /// Plans the reuse of <paramref name="hits"/> in a prompt whose first <paramref name="restoredRows"/> rows are already in the cache.
    /// Hits are taken in position order; a hit is dropped (<see cref="Dropped"/>) when it is empty or out of range, starts below
    /// <paramref name="restoredRows"/> (inside or straddling the restored prefix), overlaps an earlier kept hit, or ends at the prompt end
    /// (no tail token would remain).
    /// </summary>
    /// <param name="promptLength">Prompt tokens; at least 1.</param>
    /// <param name="restoredRows">Rows already in the cache (exact or restored prefix); at least 0. At or past the prompt end: no reuse.</param>
    /// <param name="hits">Verified hits (any order); <see cref="ChunkPlacement.SpanIndex"/> refers to this list.</param>
    /// <param name="promptIds">The prompt's token ids as the generator will run them; a length other than <paramref name="promptLength"/>
    /// means no reuse (<see cref="Reasons.PromptLengthChanged"/>).</param>
    /// <param name="budget">Fraction of placed rows to recompute, in <c>[0, 1]</c> (<c>balanced</c> 0.20, <c>fast</c> 0.05, naive 0).
    /// Rounded half away from zero; holes are extra.</param>
    /// <param name="minPlacedTokens">Fewer placed rows than this means no reuse (<see cref="Reasons.TooLittleReuse"/>).</param>
    /// <param name="expectedPromptIds">When not empty: the ids the hits were located in (the plan's tokenisation). Any difference from
    /// <paramref name="promptIds"/> means no reuse (<see cref="Reasons.PromptIdsChanged"/>).</param>
    /// <returns>The layout; check <see cref="IsReuse"/>.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="hits"/> is null.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A length or count is out of range, or the budget is not a finite value in <c>[0, 1]</c>.</exception>
    public static ReuseLayout Plan(int promptLength, int restoredRows, IReadOnlyList<ReuseSpan> hits, ReadOnlySpan<int> promptIds,
        double budget, int minPlacedTokens = DefaultMinPlacedTokens, ReadOnlySpan<int> expectedPromptIds = default)
    {
        ArgumentNullException.ThrowIfNull(hits);
        ArgumentOutOfRangeException.ThrowIfLessThan(promptLength, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(restoredRows);
        ArgumentOutOfRangeException.ThrowIfNegative(minPlacedTokens);
        if (!double.IsFinite(budget) || budget < 0 || budget > 1)
            throw new ArgumentOutOfRangeException(nameof(budget), budget, "The recompute budget must be a finite fraction in [0, 1].");

        if (promptIds.Length != promptLength)
            return None(restoredRows, Reasons.PromptLengthChanged, AllDropped(hits.Count, Reasons.PromptLengthChanged));
        if (!expectedPromptIds.IsEmpty && !expectedPromptIds.SequenceEqual(promptIds))
            return None(restoredRows, Reasons.PromptIdsChanged, AllDropped(hits.Count, Reasons.PromptIdsChanged));
        if (restoredRows >= promptLength)
            return None(restoredRows, Reasons.PrefixCoversPrompt, AllDropped(hits.Count, Reasons.PrefixCoversPrompt));

        // Kept hits in position order (ties: list order), first come first kept.
        int[] order = Enumerable.Range(0, hits.Count).OrderBy(i => hits[i].TokenStart).ThenBy(i => i).ToArray();
        var placements = new List<ChunkPlacement>();
        var dropped = new List<DroppedHit>();
        int end = restoredRows;
        foreach (int i in order)
        {
            ReuseSpan h = hits[i];
            long hitEnd = (long)h.TokenStart + h.TokenCount;
            string? drop =
                h.TokenCount <= 0 || h.TokenStart < 0 || hitEnd > promptLength ? DropReasons.Invalid
                : hitEnd <= restoredRows ? DropReasons.InsidePrefix
                : h.TokenStart < restoredRows ? DropReasons.StraddlesPrefix
                : h.TokenStart < end ? DropReasons.Overlap
                : hitEnd == promptLength ? DropReasons.AtPromptEnd
                : null;
            if (drop is not null)
            {
                dropped.Add(new DroppedHit(i, drop));
                continue;
            }
            placements.Add(new ChunkPlacement(i, h.TokenStart, h.TokenCount));
            end = (int)hitEnd;
        }
        if (placements.Count == 0)
            return None(restoredRows, Reasons.NoHits, Sorted(dropped));
        int placedRows = placements.Sum(p => p.Length);
        if (placedRows < minPlacedTokens)
        {
            foreach (ChunkPlacement p in placements) dropped.Add(new DroppedHit(p.SpanIndex, Reasons.TooLittleReuse));
            return None(restoredRows, Reasons.TooLittleReuse, Sorted(dropped));
        }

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

        return new ReuseLayout(restoredRows, end, placements, sorted, placedRows, chunkRows, holeRows) { Holes = holes, Dropped = Sorted(dropped) };
    }

    private static List<DroppedHit> Sorted(List<DroppedHit> dropped)
    {
        dropped.Sort((a, b) => a.SpanIndex.CompareTo(b.SpanIndex));
        return dropped;
    }

    private static DroppedHit[] AllDropped(int count, string reason)
        => Enumerable.Range(0, count).Select(i => new DroppedHit(i, reason)).ToArray();

    private static ReuseLayout None(int restoredRows, string reason, IReadOnlyList<DroppedHit> dropped)
        => new(restoredRows, restoredRows, [], [], 0, 0, 0) { Reason = reason, Dropped = dropped };
}
