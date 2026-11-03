namespace DotLLM.Engine;

/// <summary>
/// Timing measurements captured during inference (prefill, decode, sampling).
/// </summary>
public readonly record struct InferenceTimings
{
    /// <summary>Time spent on the prefill forward pass, in milliseconds.</summary>
    public double PrefillTimeMs { get; init; }

    /// <summary>Time spent on decode forward passes, in milliseconds.</summary>
    public double DecodeTimeMs { get; init; }

    /// <summary>Time spent on sampling, in milliseconds.</summary>
    public double SamplingTimeMs { get; init; }

    /// <summary>Number of prompt tokens processed during prefill.</summary>
    public int PrefillTokenCount { get; init; }

    /// <summary>Number of decode forward passes (generated tokens minus 1, since the first token comes from prefill).</summary>
    public int DecodeTokenCount { get; init; }

    /// <summary>Actual bytes allocated for the KV-cache (reflects quantization compression).</summary>
    public long KvCacheBytes { get; init; }

    /// <summary>Number of prompt tokens served from the prefix cache (skipped during prefill).</summary>
    public int CachedTokenCount { get; init; }

    // The six seeder fields below are experimental (chunk-cache applied reuse, #1542; see IPromptKvSeeder) and may change.

    /// <summary>
    /// Approximate prompt rows restored from the prefix cache (an earlier seeded request's rows, restored only for a
    /// <see cref="Core.Attention.IPromptKvSeeder"/> that accepts them). Not part of <see cref="CachedTokenCount"/>.
    /// </summary>
    public int ApproxPrefixTokens { get; init; }

    /// <summary>Prompt rows written by the request's <see cref="Core.Attention.IPromptKvSeeder"/> (skipped by the prefill). 0 when none.</summary>
    public int SeededTokens { get; init; }

    /// <summary>The seeder's reported rows taken from stored chunk entries (<see cref="Core.Attention.PromptSeedResult.ChunkRows"/>).</summary>
    public int ChunkReusedTokens { get; init; }

    /// <summary>The seeder's reported recomputed chunk rows (<see cref="Core.Attention.PromptSeedResult.ChunkRowsRecomputed"/>).</summary>
    public int ChunkRecomputedTokens { get; init; }

    /// <summary>Wall time of the seeder call (successful or not), in milliseconds; not included in <see cref="PrefillTimeMs"/>.</summary>
    public double SeedMilliseconds { get; init; }

    /// <summary>
    /// Why the seeder's rows were not used (the seeder's code, <c>seeder_exception:&lt;type&gt;</c>, <c>invalid_seed_result</c>),
    /// or null when the seeder succeeded or did not run. The request then ran as a plain prefill.
    /// </summary>
    public string? SeedFallbackReason { get; init; }

    /// <summary>Snapshot storage tier used by the prefix hit, or null for a miss.</summary>
    public string? CacheTier { get; init; }

    /// <summary>Wall time spent restoring a cached prefix, in milliseconds.</summary>
    public double CacheRestoreMilliseconds { get; init; }

    /// <summary>Total draft tokens proposed during speculative decoding. 0 when not using speculative decoding.</summary>
    public int SpeculativeDraftTokens { get; init; }

    /// <summary>
    /// Draft tokens that the target model accepted and that made it into the final output (#1243). Always
    /// <c>&lt;= <see cref="SpeculativeDraftTokens"/></c>. The one target-model token every verify round also emits
    /// (the bonus token when all drafts match, otherwise the correction) is NOT counted here; it is
    /// <see cref="SpeculativeSteps"/> tokens in total. Tokens discarded by stop conditions are excluded.
    /// </summary>
    public int SpeculativeAcceptedTokens { get; init; }

    /// <summary>Draft-and-verify rounds run during speculative decoding (#1288). 0 when not speculating.</summary>
    public int SpeculativeSteps { get; init; }

    /// <summary>
    /// Mean tokens emitted per speculative verify round: accepted drafts plus the round's one target-model token
    /// (bonus or correction), i.e. <c>(accepted + steps) / steps</c>; 0 when no speculation ran.
    /// </summary>
    public double SpeculativeMeanAcceptedLength => SpeculativeSteps > 0 ? (double)(SpeculativeAcceptedTokens + SpeculativeSteps) / SpeculativeSteps : 0;

    /// <summary>
    /// Draft acceptance rate: proportion of draft tokens that matched the target model.
    /// Clamped to [0, 1] — bonus tokens (produced when all K drafts are accepted) are not counted
    /// as "accepted drafts" since they come from the target model directly.
    /// </summary>
    public float SpeculativeAcceptanceRate => SpeculativeDraftTokens > 0
        ? Math.Min(1f, (float)SpeculativeAcceptedTokens / SpeculativeDraftTokens) : 0f;

    /// <summary>
    /// Prompt tokens the prefill actually computed: the prompt minus the exact cached rows, the approximate restored rows and
    /// the seeded rows (none of which ran through <see cref="PrefillTimeMs"/>).
    /// </summary>
    public int ComputedPromptTokenCount => Math.Max(0, PrefillTokenCount - CachedTokenCount - ApproxPrefixTokens - SeededTokens);

    /// <summary>Prefill throughput in tokens per second over <see cref="ComputedPromptTokenCount"/>.</summary>
    public double PrefillTokensPerSec => ComputedPromptTokenCount > 0 && PrefillTimeMs > 0
        ? ComputedPromptTokenCount / (PrefillTimeMs / 1000.0) : 0;

    /// <summary>Decode throughput in tokens per second.</summary>
    public double DecodeTokensPerSec => DecodeTokenCount > 0 && DecodeTimeMs > 0
        ? DecodeTokenCount / (DecodeTimeMs / 1000.0) : 0;
}
