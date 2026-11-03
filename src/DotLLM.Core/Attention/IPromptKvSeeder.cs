using DotLLM.Core.Models;

namespace DotLLM.Core.Attention;

/// <summary>
/// Lets a request's prefill start from K/V rows written by someone other than the prefill itself (for example rows
/// assembled from stored, position-independent chunk entries and partly recomputed). Supplied per request through
/// <see cref="Configuration.InferenceOptions.KvSeeder"/>; <c>TextGenerator</c> calls it once, after the prefix cache restored
/// its rows and before the prefill, then prefills only the positions the seeder did not fill.
/// </summary>
/// <remarks>
/// <para><b>Experimental:</b> this seam serves chunk-cache applied reuse (#1542) and may change in a later release without
/// a deprecation period.</para>
/// <para><b>Contract.</b> On entry <c>cache.CurrentLength == restoredRows</c>. The seeder may write rows at positions
/// <c>&gt;= restoredRows</c> only. On success it returns <see cref="PromptSeedResult.SeededRows"/> with
/// <c>restoredRows &lt;= SeededRows &lt; promptIds.Length</c> (at least one prompt token is always left to the prefill, which
/// produces the first token's logits), leaves <c>cache.CurrentLength == SeededRows</c> and rows <c>[0, SeededRows)</c> valid.
/// A result that breaks this, a <see cref="PromptSeedResult.FallbackReason"/>, or an exception makes the generator discard
/// everything at or above the exact restored rows (and any approximate restored rows) and prefill as if no seeder were set.
/// Cancellation through the token propagates and ends the request.</para>
/// <para><b>Lineage.</b> Rows from <see cref="PromptSeedResult.FirstApproxRow"/> (default: <c>restoredRows</c>) onwards are
/// approximate: the prefix cache stores them tagged, so a later exact request never restores them, and they are never
/// counted as cached tokens. By setting the tag the seeder <b>promises that every seeded row below it is exact</b> (bit for
/// bit what the prefill would have written); the engine cannot check this and stores those rows as exact. Set it only when
/// <c>SeededRows &gt; restoredRows</c>; every seeded row exact is not expressible (seed fewer rows instead).</para>
/// <para><b>KV dtype.</b> The generator never reads, copies or converts the rows: they go into the request's own cache through
/// that cache's write path (<see cref="IKvCache.Update(Tensors.TensorRef, Tensors.TensorRef, ReadOnlySpan{int}, int)"/>, a
/// model forward, or <see cref="IPositionedHostKvCache"/>), so they are stored in that cache's dtype (F32, F16, quantised).
/// Nothing here assumes F32 or <see cref="IKvCache.SupportsExactF32PrefixCopy"/>; a seeder that cannot write the cache it
/// is given returns a <see cref="PromptSeedResult.FallbackReason"/>.</para>
/// <para>The seeder is never called on the recurrent, hybrid-strategy, MTP, draft-model, LoRA-adapter or shared-block
/// (prefix trie) paths, nor when the restored prefix already covers the whole prompt.</para>
/// </remarks>
public interface IPromptKvSeeder
{
    /// <summary>
    /// True when the seeder accepts a prefix-cache restore that includes approximate rows (from an earlier seeded request).
    /// Those rows are then restored too and reported separately from the exact cached rows. False: exact rows only.
    /// </summary>
    bool AcceptsApproximatePrefix { get; }

    /// <summary>Writes K/V rows for prompt positions <c>[restoredRows, SeededRows)</c> into <paramref name="cache"/>.</summary>
    /// <param name="model">The request's model.</param>
    /// <param name="cache">The request's KV cache, holding <paramref name="restoredRows"/> rows.</param>
    /// <param name="promptIds">The whole prompt as the generator tokenised it.</param>
    /// <param name="restoredRows">Rows restored by the prefix cache (exact, plus approximate ones when accepted).</param>
    /// <param name="cancellationToken">The request's cancellation token.</param>
    PromptSeedResult Seed(IModel model, IKvCache cache, ReadOnlySpan<int> promptIds, int restoredRows,
        CancellationToken cancellationToken);
}

/// <summary>
/// Outcome of <see cref="IPromptKvSeeder.Seed"/>: only what the generator reads. A seeder's own diagnostics (assembly and
/// recompute times, forward counts) stay on the seeder object. Named, init-only properties, so fields can be added later
/// without breaking callers. Experimental, like <see cref="IPromptKvSeeder"/>.
/// </summary>
public readonly record struct PromptSeedResult
{
    /// <summary>Rows valid after seeding; the prefill starts here.</summary>
    public int SeededRows { get; init; }

    /// <summary>
    /// First approximate row among the seeded rows; the seeder vouches that the seeded rows below it are exact. <c>null</c> =
    /// every seeded row is approximate. Must lie in <c>[restoredRows, SeededRows)</c> when set.
    /// </summary>
    public int? FirstApproxRow { get; init; }

    /// <summary>Rows taken from stored entries, surfaced as <c>InferenceTimings.ChunkReusedTokens</c>.</summary>
    public int ChunkRows { get; init; }

    /// <summary>Of <see cref="ChunkRows"/>, rows recomputed, surfaced as <c>InferenceTimings.ChunkRecomputedTokens</c>.</summary>
    public int ChunkRowsRecomputed { get; init; }

    /// <summary>
    /// Non-null: nothing usable was seeded and the generator runs the plain prefill. A short machine-readable code
    /// (<c>[A-Za-z0-9_.:-]</c>, at most 64 characters; anything else is reported as <c>seeder_fallback</c>).
    /// </summary>
    public string? FallbackReason { get; init; }

    /// <summary>A result that asks the generator for the plain prefill.</summary>
    public static PromptSeedResult Fallback(string reason) => new() { FallbackReason = reason };
}
