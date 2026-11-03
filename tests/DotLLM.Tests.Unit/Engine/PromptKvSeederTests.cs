using System.Globalization;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.PromptCache;
using DotLLM.Engine.Strategies;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers;
using Xunit;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// The <see cref="IPromptKvSeeder"/> seam of <see cref="TextGenerator"/> (chunk-cache applied reuse, engine part): a
/// request's prefill may start from K/V rows an external seeder wrote for positions <c>[restored, seeded)</c>. Plain requests
/// are untouched, seeded rows are tagged approximate in the prefix cache (snapshot lineage), and any seeder failure falls back
/// to the plain prefill of the exact restored rows. Runs a deterministic random-weight dense qwen3 model on the CPU, so
/// "same output as plain" is a real check: wrong K/V rows change the greedy continuation (asserted as a precondition).
/// </summary>
public sealed class PromptKvSeederTests : IClassFixture<PromptKvSeederTests.TinyQwen>
{
    private const int MaxTokens = 6;
    private readonly TinyQwen _tiny;

    public PromptKvSeederTests(TinyQwen tiny) => _tiny = tiny;

    // ── prompts ──────────────────────────────────────────────────────────────────────────────────

    /// <summary>24 tokens.</summary>
    private static readonly int[] PromptA = Ids(24, seed: 3);

    /// <summary>Shares the first 12 tokens with <see cref="PromptA"/>, then diverges.</summary>
    private static readonly int[] PromptC = [.. PromptA[..12], .. Ids(12, seed: 11)];

    /// <summary>Shares the first 20 tokens with <see cref="PromptA"/>, then 4 new tokens.</summary>
    private static readonly int[] PromptA2 = [.. PromptA[..20], .. Ids(4, seed: 29)];

    private static int[] Ids(int count, int seed)
    {
        var ids = new int[count];
        for (int i = 0; i < count; i++) ids[i] = 2 + (seed * 7 + i * 13) % (TinyQwen.Vocab - 2);
        return ids;
    }

    private static string Text(int[] ids) => string.Join(",", ids.Select(i => i.ToString(CultureInfo.InvariantCulture)));

    private static InferenceOptions Opts(IPromptKvSeeder? seeder = null, bool logprobs = false) => new()
    {
        Temperature = 0f,
        MaxTokens = MaxTokens,
        KvSeeder = seeder,
        Logprobs = logprobs,
    };

    // ── harness ──────────────────────────────────────────────────────────────────────────────────

    private RecordingModel Model(bool recurrent = false, bool headDim32 = false)
        => new(headDim32 ? _tiny.Model32 : _tiny.Model, recurrent);

    private static TextGenerator Generator(IModel model, PrefixCache? prefixCache = null, IModel? draft = null,
        PrefixTrieManager? trie = null, HybridPrefillDecodeStrategy? hybrid = null,
        Func<ModelConfig, int, IKvCache>? kvCacheFactory = null)
        => new(model, new IdsTokenizer(TinyQwen.Vocab), kvCacheFactory: kvCacheFactory, prefixCache: prefixCache, draftModel: draft,
            prefixTrieManager: trie, hybridStrategy: hybrid);

    private static async Task<(int[] Ids, InferenceTimings Timings)> Run(TextGenerator gen, int[] prompt, InferenceOptions options,
        bool stream, ILoraAdapter? adapter = null, CancellationToken ct = default)
    {
        if (!stream)
        {
            var r = gen.Generate(Text(prompt), options, adapter: adapter, cancellationToken: ct);
            return (r.GeneratedTokenIds, r.Timings);
        }

        var ids = new List<int>();
        InferenceTimings? timings = null;
        await foreach (var t in gen.GenerateStreamingTokensAsync(Text(prompt), options, ct, adapter))
        {
            ids.Add(t.TokenId);
            if (t.Timings is { } tm) timings = tm;
        }
        return (ids.ToArray(), timings!.Value);
    }

    /// <summary>The plain continuation of <paramref name="prompt"/>: a fresh generator, no prefix cache, no seeder.</summary>
    private int[] Plain(int[] prompt)
    {
        using var m = Model();
        return Generator(m).Generate(Text(prompt), Opts()).GeneratedTokenIds;
    }

    /// <summary>Runs the real model over <c>tokens[from..to)</c> at their positions, writing those K/V rows.</summary>
    private static void ForwardRows(IModel model, IKvCache cache, int[] tokens, int from, int to)
    {
        if (to <= from) return;
        var positions = Enumerable.Range(from, to - from).ToArray();
        using var _ = model.Forward(tokens.AsSpan(from, to - from), positions, deviceId: -1, cache);
    }

    /// <summary>Tokens shifted by one: K/V rows written from these are wrong for the real prompt.</summary>
    private static int[] Wrong(int[] prompt) => prompt.Select(t => 2 + (t - 2 + 1) % (TinyQwen.Vocab - 2)).ToArray();

    private static PromptSeedResult Seeded(int rows, int? firstApproxRow, int chunkRows = 0, int recomputed = 0) => new()
    {
        SeededRows = rows,
        FirstApproxRow = firstApproxRow,
        ChunkRows = chunkRows,
        ChunkRowsRecomputed = recomputed,
    };

    /// <summary>A seeder that writes exact rows <c>[restored, seededTo)</c> (the prefill's own forward) and reports them.</summary>
    private static FakeSeeder ExactSeeder(int seededTo) => new((model, cache, ids, restored, _) =>
    {
        ForwardRows(model, cache, ids, restored, seededTo);
        return Seeded(seededTo, restored, chunkRows: seededTo - restored, recomputed: 1);
    });

    /// <summary>
    /// A seeder that writes exact rows <c>[restored, approxFrom)</c>, then WRONG rows <c>[approxFrom, seededTo)</c> (stand-in for
    /// assembled approximate K/V), tagged approximate from <paramref name="approxFrom"/>.
    /// </summary>
    private static FakeSeeder ApproxSeeder(int approxFrom, int seededTo, bool acceptsApprox = false)
        => new((model, cache, ids, restored, _) =>
        {
            ForwardRows(model, cache, ids, restored, approxFrom);
            ForwardRows(model, cache, Wrong(ids), approxFrom, seededTo);
            return Seeded(seededTo, approxFrom, seededTo - approxFrom, 0);
        }) { AcceptsApproximatePrefix = acceptsApprox };

    private static (int Exact, int Matched) StoredLineage(PrefixCache cache, int[] prompt, int[] generated)
    {
        int[] full = [.. prompt, .. generated];
        var (_, exact) = cache.FindMatch(full);
        var (_, matched) = cache.FindMatch(full, allowApprox: true, out _);
        return (exact, matched);
    }

    // ── tests ────────────────────────────────────────────────────────────────────────────────────

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task NoSeeder_BehaviourAndTokensUnchanged(bool stream)
    {
        int[] plainA = Plain(PromptA), plainA2 = Plain(PromptA2);
        using var m = Model();
        using var prefix = new PrefixCache();
        var gen = Generator(m, prefix);

        var (a, ta) = await Run(gen, PromptA, Opts(), stream);
        m.Prefills.Clear();
        var (a2, ta2) = await Run(gen, PromptA2, Opts(), stream);

        Assert.Equal(plainA, a);
        Assert.Equal(plainA2, a2);
        Assert.Equal(0, ta.CachedTokenCount);
        Assert.Equal(20, ta2.CachedTokenCount);              // common prefix of A+generated with A2
        Assert.Equal((20, 4), m.Prefills[0]);                 // prefill starts at the restored rows, as before
        foreach (var t in new[] { ta, ta2 })
        {
            Assert.Equal(0, t.ApproxPrefixTokens);
            Assert.Equal(0, t.SeededTokens);
            Assert.Equal(0, t.ChunkReusedTokens);
            Assert.Equal(0, t.ChunkRecomputedTokens);
            Assert.Equal(0, t.SeedMilliseconds);
            Assert.Null(t.SeedFallbackReason);
        }
        Assert.Equal((PromptA2.Length + MaxTokens, PromptA2.Length + MaxTokens), StoredLineage(prefix, PromptA2, a2));
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task Seeder_PrefillStartsAtSeededRows(bool withPrefixCache, bool stream)
    {
        int[] plain = Plain(PromptA);
        using var m = Model();
        using var prefix = withPrefixCache ? new PrefixCache() : null;
        var seeder = ExactSeeder(seededTo: 16);

        var (ids, t) = await Run(Generator(m, prefix), PromptA, Opts(seeder), stream);

        Assert.Equal(plain, ids);                             // exact rows seeded: same greedy output as plain
        Assert.Equal(new[] { (0, PromptA.Length, 0) }, seeder.Calls);  // called once: restored 0, cache length 0 on entry
        Assert.Equal((16, PromptA.Length - 16), m.Prefills[^1]); // the generator's prefill covers only the tail
        Assert.Equal(16, t.SeededTokens);
        Assert.Equal(16, t.ChunkReusedTokens);
        Assert.Equal(1, t.ChunkRecomputedTokens);
        Assert.Equal(0, t.CachedTokenCount);
        Assert.Null(t.SeedFallbackReason);
        Assert.True(t.SeedMilliseconds > 0);
        // Throughput and the timing log count only the rows the prefill computed (the tail), never the seeded ones.
        Assert.Equal(PromptA.Length - 16, t.ComputedPromptTokenCount);
        Assert.Equal((PromptA.Length - 16) / (t.PrefillTimeMs / 1000.0), t.PrefillTokensPerSec, 6);
        Assert.Contains($"/ {PromptA.Length - 16} tokens (", RequestTimingLog.Format(t));
    }

    /// <summary>
    /// The seam is KV-dtype agnostic: the engine hands the seeder the request's own cache and never reads, copies or converts
    /// rows. Rows written through the cache's own write path (here the model's forward into a quantised cache) are stored in
    /// that cache's dtype, so a seeded request equals the plain request on the same cache type bit for bit.
    /// </summary>
    [Theory]
    [InlineData(KvCacheDType.Q8_0)]
    [InlineData(KvCacheDType.Q4_0)]
    public async Task Seeder_IsKvDtypeAgnostic_QuantizedCache_SameTokensAsPlainOnSameDtype(KvCacheDType dtype)
    {
        Func<ModelConfig, int, IKvCache> factory = (c, len) => new QuantizedKvCache(c.NumLayers, c.NumKvHeads, c.HeadDim, len, dtype, dtype, 0);
        // Quantised KV blocks hold 32 elements: this test uses the head-dim-32 variant of the model.
        using var pm = Model(headDim32: true);
        int[] plain = Generator(pm, kvCacheFactory: factory).Generate(Text(PromptA), Opts()).GeneratedTokenIds;
        using var m = Model(headDim32: true);
        var seeder = ExactSeeder(seededTo: 16);
        IKvCache? seen = null;
        var spy = new FakeSeeder((model, cache, ids, restored, ct) => { seen = cache; return seeder.Seed(model, cache, ids, restored, ct); });

        var (ids, t) = await Run(Generator(m, kvCacheFactory: factory), PromptA, Opts(spy), stream: false);

        Assert.IsType<QuantizedKvCache>(seen);
        Assert.Equal(plain, ids);
        Assert.Equal(16, t.SeededTokens);
        Assert.Equal((16, PromptA.Length - 16), m.Prefills[^1]);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Seeder_Throws_FallsBackToPlainPrefill_SameTokens(bool stream)
    {
        int[] plain = Plain(PromptA);
        using var m = Model();
        using var prefix = new PrefixCache();
        var seeder = new FakeSeeder((model, cache, ids, restored, _) =>
        {
            ForwardRows(model, cache, Wrong(ids), restored, 16);   // half-written before the failure
            throw new InvalidOperationException("secret prompt text 7f3a");
        });

        var (ids, t) = await Run(Generator(m, prefix), PromptA, Opts(seeder), stream);

        Assert.Equal(plain, ids);
        Assert.Single(seeder.Calls);
        Assert.Equal((0, PromptA.Length), m.Prefills[^1]);
        Assert.Equal("seeder_exception:InvalidOperationException", t.SeedFallbackReason);
        Assert.DoesNotContain("7f3a", t.SeedFallbackReason);
        Assert.Equal(0, t.SeededTokens);
        // Nothing approximate was stored: the whole sequence is exact.
        Assert.Equal((PromptA.Length + MaxTokens, PromptA.Length + MaxTokens), StoredLineage(prefix, PromptA, ids));
    }

    [Fact]
    public async Task Seeder_FallbackReason_TruncatesToRestored()
    {
        int[] plainA = Plain(PromptA);
        using var m = Model();
        using var prefix = new PrefixCache();
        var gen = Generator(m, prefix);
        await Run(gen, PromptC, Opts(), stream: false);       // stores C: A shares 12 rows with it

        var seeder = new FakeSeeder((model, cache, ids, restored, _) =>
        {
            ForwardRows(model, cache, Wrong(ids), restored, 20);   // wrong rows past the restored prefix
            return PromptSeedResult.Fallback("too_little_reuse");
        });
        m.Prefills.Clear();
        var (ids, t) = await Run(gen, PromptA, Opts(seeder), stream: false);

        Assert.Equal(plainA, ids);
        Assert.Equal(new[] { (12, PromptA.Length, 12) }, seeder.Calls);
        Assert.Equal((12, PromptA.Length - 12), m.Prefills[^1]);  // prefill from the restored rows, not the seeded length
        Assert.Equal(12, t.CachedTokenCount);
        Assert.Equal("too_little_reuse", t.SeedFallbackReason);
        Assert.Equal(0, t.SeededTokens);
        Assert.Equal((PromptA.Length + MaxTokens, PromptA.Length + MaxTokens), StoredLineage(prefix, PromptA, ids));
    }

    [Fact]
    public async Task Seeder_StoresFirstApproxRowInPrefixCache()
    {
        using var m = Model();
        using var prefix = new PrefixCache();
        var (ids, t) = await Run(Generator(m, prefix), PromptA, Opts(ApproxSeeder(approxFrom: 10, seededTo: 16)), stream: false);

        Assert.Equal(16, t.SeededTokens);
        var (exact, matched) = StoredLineage(prefix, PromptA, ids);
        Assert.Equal(10, exact);                                // exact lookups stop at the first approximate row
        Assert.Equal(PromptA.Length + MaxTokens, matched);       // the rows are still there for approximate lookups
    }

    [Fact]
    public async Task Seeder_WithoutFirstApproxRow_TagsEverySeededRow()
    {
        using var m = Model();
        using var prefix = new PrefixCache();
        var gen = Generator(m, prefix);
        await Run(gen, PromptC, Opts(), stream: false);        // restored 12 for A
        var seeder = new FakeSeeder((model, cache, ids, restored, _) =>
        {
            ForwardRows(model, cache, ids, restored, 16);
            return Seeded(16, null, 4, 0);
        });

        var (ids, t) = await Run(gen, PromptA, Opts(seeder), stream: false);

        Assert.Equal(4, t.SeededTokens);
        Assert.Equal(12, StoredLineage(prefix, PromptA, ids).Exact);   // null tag = approximate from the restored rows
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Exact_AfterBalanced_SameSlot_RestoresExactRowsOnly(bool stream)
    {
        int[] plainA = Plain(PromptA);
        using var m = Model();
        using var prefix = new PrefixCache();
        var gen = Generator(m, prefix);

        var (balanced, _) = await Run(gen, PromptA, Opts(ApproxSeeder(approxFrom: 10, seededTo: 16)), stream);
        Assert.NotEqual(plainA, balanced);                       // precondition: the wrong rows are observable

        m.Prefills.Clear();
        var (exact, t) = await Run(gen, PromptA, Opts(), stream);

        Assert.Equal(plainA, exact);
        Assert.Equal(10, t.CachedTokenCount);
        Assert.Equal(0, t.ApproxPrefixTokens);
        Assert.Equal((10, PromptA.Length - 10), m.Prefills[0]);
        // The exact recompute replaced the approximate snapshot: stored all exact.
        Assert.Equal(PromptA.Length + MaxTokens, StoredLineage(prefix, PromptA, exact).Exact);
    }

    [Fact]
    public async Task CachedTokens_CountExactRowsOnly_WhenApproxRestored()
    {
        using var m = Model();
        using var prefix = new PrefixCache();
        var gen = Generator(m, prefix);
        await Run(gen, PromptA, Opts(ApproxSeeder(approxFrom: 10, seededTo: 16)), stream: false);

        // A2 shares 20 rows with the balanced snapshot: 10 exact + 10 approximate.
        var noOp = new FakeSeeder((_, cache, _, restored, _) => Seeded(restored, null, 0, 0))
        { AcceptsApproximatePrefix = true };
        m.Prefills.Clear();
        var (ids, t) = await Run(gen, PromptA2, Opts(noOp), stream: false);

        Assert.Equal(new[] { (20, PromptA2.Length, 20) }, noOp.Calls);   // approximate rows restored for an opted-in seeder
        Assert.Equal(10, t.CachedTokenCount);                    // cached_tokens: exact rows only
        Assert.Equal(10, t.ApproxPrefixTokens);
        Assert.Equal(PromptA2.Length - 20, t.ComputedPromptTokenCount);   // approximate restored rows were not computed
        Assert.Equal((20, PromptA2.Length - 20), m.Prefills[0]);
        Assert.Equal(10, StoredLineage(prefix, PromptA2, ids).Exact);   // lineage carried forward from the restored entry
    }

    [Fact]
    public async Task ApproxRows_NotRestored_ForSeederWithoutOptIn()
    {
        using var m = Model();
        using var prefix = new PrefixCache();
        var gen = Generator(m, prefix);
        await Run(gen, PromptA, Opts(ApproxSeeder(approxFrom: 10, seededTo: 16)), stream: false);

        var noOp = new FakeSeeder((_, cache, _, restored, _) => Seeded(restored, null, 0, 0));
        var (_, t) = await Run(gen, PromptA2, Opts(noOp), stream: false);

        Assert.Equal(new[] { (10, PromptA2.Length, 10) }, noOp.Calls);
        Assert.Equal(10, t.CachedTokenCount);
        Assert.Equal(0, t.ApproxPrefixTokens);
    }

    [Fact]
    public async Task Fallback_AfterApproxRestore_TruncatesToExactRows()
    {
        int[] plainA2 = Plain(PromptA2);
        using var m = Model();
        using var prefix = new PrefixCache();
        var gen = Generator(m, prefix);
        await Run(gen, PromptA, Opts(ApproxSeeder(approxFrom: 10, seededTo: 16)), stream: false);

        var failing = new FakeSeeder((_, _, _, _, _) => PromptSeedResult.Fallback("no_hits")) { AcceptsApproximatePrefix = true };
        m.Prefills.Clear();
        var (ids, t) = await Run(gen, PromptA2, Opts(failing), stream: false);

        Assert.Equal(new[] { (20, PromptA2.Length, 20) }, failing.Calls);
        Assert.Equal(plainA2, ids);                              // the fallback is the plain request: no approximate rows used
        Assert.Equal((10, PromptA2.Length - 10), m.Prefills[0]);
        Assert.Equal(10, t.CachedTokenCount);
        Assert.Equal(0, t.ApproxPrefixTokens);
        Assert.Equal("no_hits", t.SeedFallbackReason);
        Assert.Equal(PromptA2.Length + MaxTokens, StoredLineage(prefix, PromptA2, ids).Exact);
    }

    [Theory]
    [InlineData("seeded_past_prompt")]
    [InlineData("seeded_below_restored")]
    [InlineData("length_mismatch")]
    [InlineData("approx_row_out_of_range")]
    public async Task InvalidSeedResult_FallsBackToPlainPrefill(string kind)
    {
        int[] plain = Plain(PromptA);
        using var m = Model();
        using var prefix = new PrefixCache();
        var seeder = new FakeSeeder((model, cache, ids, restored, _) =>
        {
            ForwardRows(model, cache, Wrong(ids), restored, 16);
            return kind switch
            {
                "seeded_past_prompt" => Seeded(ids.Length, restored, 0, 0),
                "seeded_below_restored" => Seeded(-1, null, 0, 0),
                "length_mismatch" => Seeded(15, restored, 0, 0),
                _ => Seeded(16, 16, 0, 0),
            };
        });

        var (ids, t) = await Run(Generator(m, prefix), PromptA, Opts(seeder), stream: false);

        Assert.Equal(plain, ids);
        Assert.Equal("invalid_seed_result", t.SeedFallbackReason);
        Assert.Equal((0, PromptA.Length), m.Prefills[^1]);
        Assert.Equal(PromptA.Length + MaxTokens, StoredLineage(prefix, PromptA, ids).Exact);
    }

    [Fact]
    public async Task Fallback_WhenCacheCannotReturnToExactRows_UsesFreshCache()
    {
        int[] plainA = Plain(PromptA), plainC = Plain(PromptC);
        using var m = Model();
        using var prefix = new PrefixCache();
        var gen = Generator(m, prefix);
        await Run(gen, PromptC, Opts(), stream: false);

        var seeder = new FakeSeeder((_, cache, _, _, _) =>
        {
            cache.Rollback(0);                                   // below the exact rows: they can no longer be trusted
            throw new InvalidOperationException();
        });
        m.Prefills.Clear();
        var (ids, t) = await Run(gen, PromptA, Opts(seeder), stream: false);

        Assert.Equal(plainA, ids);
        Assert.Equal((0, PromptA.Length), m.Prefills[0]);
        Assert.Equal(0, t.CachedTokenCount);
        // The untrusted cache's entry was dropped (not kept as a dead most-recently-used entry next to the fresh one).
        Assert.Equal(1, prefix.EntryCount);
        var (again, _) = await Run(gen, PromptC, Opts(), stream: false);
        Assert.Equal(plainC, again);
    }

    [Fact]
    public async Task Seeder_Cancelled_Propagates_AndLeavesNoStaleRows()
    {
        int[] plainC = Plain(PromptC);
        using var m = Model();
        using var prefix = new PrefixCache();
        var gen = Generator(m, prefix);
        await Run(gen, PromptC, Opts(), stream: false);        // C is stored; A restores 12 of its rows

        using var cts = new CancellationTokenSource();
        var seeder = new FakeSeeder((model, cache, ids, restored, ct) =>
        {
            ForwardRows(model, cache, Wrong(ids), restored, 20);   // overwrites C's rows 12..19 in the shared cache
            cts.Cancel();
            ct.ThrowIfCancellationRequested();
            return default;
        });

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Run(gen, PromptA, Opts(seeder), stream: false, ct: cts.Token));

        // C again: the snapshot must not claim C's rows past the 12 that were still valid.
        var (again, t) = await Run(gen, PromptC, Opts(), stream: false);
        Assert.Equal(plainC, again);
        Assert.True(t.CachedTokenCount <= 12);
    }

    /// <summary>
    /// A cancelled seeder after an approximate restore leaves the entry narrowed to the restored rows R (exact E plus the
    /// approximate ones, tagged): cancellation is not a fallback, so a later opted-in request still restores R.
    /// </summary>
    [Fact]
    public async Task Seeder_CancelledAfterApproxRestore_KeepsRestoredRows_ForLaterOptedInRequest()
    {
        using var m = Model();
        using var prefix = new PrefixCache();
        var gen = Generator(m, prefix);
        await Run(gen, PromptA, Opts(ApproxSeeder(approxFrom: 10, seededTo: 16)), stream: false);

        using var cts = new CancellationTokenSource();
        var cancelling = new FakeSeeder((_, _, _, _, ct) => { cts.Cancel(); ct.ThrowIfCancellationRequested(); return default; })
        { AcceptsApproximatePrefix = true };
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Run(gen, PromptA2, Opts(cancelling), stream: false, ct: cts.Token));
        Assert.Equal(new[] { (20, PromptA2.Length, 20) }, cancelling.Calls);

        var noOp = new FakeSeeder((_, _, _, restored, _) => Seeded(restored, null)) { AcceptsApproximatePrefix = true };
        var (_, t) = await Run(gen, PromptA2, Opts(noOp), stream: false);

        Assert.Equal(new[] { (20, PromptA2.Length, 20) }, noOp.Calls);
        Assert.Equal(10, t.CachedTokenCount);
        Assert.Equal(10, t.ApproxPrefixTokens);
    }

    /// <summary>The OpenTelemetry prefill-token counter counts only computed rows (seeded rows excluded).</summary>
    [Fact]
    public async Task Seeder_PrefillTokenMetric_CountsComputedRowsOnly()
    {
        var mine = new AsyncLocal<bool> { Value = true };
        long recorded = 0;
        using var listener = new System.Diagnostics.Metrics.MeterListener();
        listener.InstrumentPublished = (inst, l) =>
        {
            if (ReferenceEquals(inst, DotLLM.Telemetry.EngineTelemetry.PrefillTokens)) l.EnableMeasurementEvents(inst);
        };
        listener.SetMeasurementEventCallback<long>((_, value, _, _) =>
        {
            if (mine.Value) Interlocked.Add(ref recorded, value);   // parallel tests share the static meter
        });
        listener.Start();

        using var m = Model();
        await Run(Generator(m), PromptA, Opts(ExactSeeder(seededTo: 16)), stream: false);

        Assert.Equal(PromptA.Length - 16, Interlocked.Read(ref recorded));
    }

    /// <summary>A fatal exception from the seeder is not turned into a fallback.</summary>
    [Fact]
    public async Task Seeder_OutOfMemory_IsNotSwallowed()
    {
        using var m = Model();
#pragma warning disable MA0012 // the test raises the reserved fatal type on purpose
        var seeder = new FakeSeeder((_, _, _, _, _) => throw new OutOfMemoryException());
#pragma warning restore MA0012

        await Assert.ThrowsAsync<OutOfMemoryException>(() => Run(Generator(m), PromptA, Opts(seeder), stream: false));
    }

    [Fact]
    public async Task Seeder_FallbackReason_WithFreeText_IsNotPassedThrough()
    {
        using var m = Model();
        var seeder = new FakeSeeder((_, _, _, _, _) => PromptSeedResult.Fallback("prompt said: hello world"));

        var (_, t) = await Run(Generator(m), PromptA, Opts(seeder), stream: false);

        Assert.Equal("seeder_fallback", t.SeedFallbackReason);
    }

    [Fact]
    public async Task Seeder_NotCalled_WhenPromptFullyRestored()
    {
        using var m = Model();
        using var prefix = new PrefixCache();
        var gen = Generator(m, prefix);
        await Run(gen, PromptA, Opts(), stream: false);
        int[] longer = PromptA[..22];                            // fully inside the stored sequence
        var seeder = ExactSeeder(seededTo: 0);

        var (_, t) = await Run(gen, longer, Opts(seeder), stream: false);

        Assert.Empty(seeder.Calls);
        Assert.Equal(longer.Length, t.CachedTokenCount);
        Assert.Null(t.SeedFallbackReason);
    }

    [Theory]
    [InlineData("draft")]
    [InlineData("adapter")]
    [InlineData("trie")]
    [InlineData("recurrent")]
    [InlineData("hybrid")]
    public async Task SeederNotCalled_OnHybridMtpDraftAdapterPaths(string path)
    {
        int[] plain = Plain(PromptA);
        using var m = Model(recurrent: path == "recurrent");
        using var draft = path == "draft" ? Model() : null;
        using var trie = path == "trie"
            ? new PrefixTrieManager(new PagedKvCacheFactory(_tiny.Config.NumLayers, _tiny.Config.NumKvHeads, _tiny.Config.HeadDim, 4, 512))
            : null;
        var hybrid = path == "hybrid"
            ? new HybridPrefillDecodeStrategy(m, m, (_, _) => throw new InvalidOperationException("never runs"), crossoverTokens: 1)
            : null;
        var seeder = ExactSeeder(seededTo: 16);

        foreach (bool stream in new[] { false, true })
        {
            var gen = Generator(m, draft: draft, trie: trie, hybrid: hybrid);
            var (ids, t) = await Run(gen, PromptA, Opts(seeder), stream, adapter: path == "adapter" ? new NullAdapter() : null);
            Assert.Empty(seeder.Calls);
            Assert.Equal(0, t.SeededTokens);
            Assert.Null(t.SeedFallbackReason);
            if (path != "recurrent")   // the recurrent wrapper is only a flag here: the dense model has no per-sequence state
                Assert.Equal(plain, ids);
        }
    }

    [Fact]
    public void SeederIgnored_WhenMtpWouldRun()
    {
        using var m = new RecordingModel(_tiny.Model, recurrent: false) { Mtp = true };
        var gen = Generator(m);
        var seeder = ExactSeeder(seededTo: 16);

        Assert.Null(gen.SeederFor(Opts(seeder), adapter: null, captureLogprobs: false));          // MTP decodes this request
        Assert.Same(seeder, gen.SeederFor(Opts(seeder, logprobs: true), adapter: null, captureLogprobs: true)); // no MTP with logprobs
    }

    [Fact]
    public async Task Streaming_And_Blocking_BothCallSeeder()
    {
        int[] plain = Plain(PromptA);
        foreach (bool stream in new[] { false, true })
        {
            using var m = Model();
            using var prefix = new PrefixCache();
            var seeder = ExactSeeder(seededTo: 16);
            var (ids, t) = await Run(Generator(m, prefix), PromptA, Opts(seeder), stream);
            Assert.Single(seeder.Calls);
            Assert.Equal(plain, ids);
            Assert.Equal(16, t.SeededTokens);
            Assert.Equal(0, StoredLineage(prefix, PromptA, ids).Exact);   // ExactSeeder tags from the restored row (0)
        }
    }

    // ── fakes ────────────────────────────────────────────────────────────────────────────────────

    internal delegate PromptSeedResult SeedBody(IModel model, IKvCache cache, int[] promptIds, int restoredRows, CancellationToken ct);

    /// <summary>Records every call (restored rows, prompt length, cache length on entry) and runs the body.</summary>
    internal sealed class FakeSeeder(SeedBody body) : IPromptKvSeeder
    {
        public bool AcceptsApproximatePrefix { get; init; }

        public List<(int Restored, int PromptLength, int CacheLength)> Calls { get; } = [];

        public PromptSeedResult Seed(IModel model, IKvCache cache, ReadOnlySpan<int> promptIds, int restoredRows,
            CancellationToken cancellationToken)
        {
            Calls.Add((restoredRows, promptIds.Length, cache.CurrentLength));
            return body(model, cache, promptIds.ToArray(), restoredRows, cancellationToken);
        }
    }

    /// <summary>Forwards to the real model and records every multi-token (prefill) forward as (first position, length).</summary>
    internal sealed class RecordingModel(TransformerModel inner, bool recurrent) : IModel
    {
        public List<(int Start, int Length)> Prefills { get; } = [];

        public bool Mtp { get; init; }

        public ModelConfig Config => inner.Config;
        public long ComputeMemoryBytes => inner.ComputeMemoryBytes;
        public bool RequiresPerSequenceState => recurrent;
        public bool SupportsMtp => Mtp;
        public void ResetSequenceState() { }

        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
            => Forward(tokenIds, positions, deviceId, null);

        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        {
            if (tokenIds.Length > 1) Prefills.Add((positions[0], tokenIds.Length));
            return inner.Forward(tokenIds, positions, deviceId, kvCache);
        }

        public void Dispose() { }   // the fixture owns the real model
    }

    private sealed class NullAdapter : ILoraAdapter
    {
        public string Name => "null";
        public int Rank => 1;
        public float Alpha => 1f;
        public IReadOnlyList<string> TargetModules => [];
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => null;
        public bool IsCompatible(ModelConfig baseConfig) => true;
        public void Dispose() { }
    }

    /// <summary>Prompts are comma-separated token ids; no EOS, so every request generates <see cref="MaxTokens"/> tokens.</summary>
    private sealed class IdsTokenizer(int vocabSize) : ITokenizer
    {
        public int VocabSize => vocabSize;
        public int BosTokenId => 1;
        public int EosTokenId => -1;
        public int[] Encode(string text) => text.Split(',').Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToArray();
        public int CountTokens(string text) => Encode(text).Length;
        public string Decode(ReadOnlySpan<int> ids) => string.Join(",", ids.ToArray());
        public string Decode(ReadOnlySpan<int> ids, bool stripBosSpace) => Decode(ids);
        public string DecodeToken(int id) => id.ToString(CultureInfo.InvariantCulture);
    }

    /// <summary>
    /// Deterministic random-weight dense qwen3 (3 layers, GQA 4:2, head dim 16 or 32, RoPE base 100, F32), built in memory: every
    /// layer above 0 depends on attention, so a wrong K/V row changes later rows and the logits.
    /// </summary>
    public sealed class TinyQwen : IDisposable
    {
        public const int Hidden = 64, Layers = 3, Heads = 4, Kv = 2, Ff = 96, Vocab = 48, Context = 64;

        private readonly string _dir;
        private readonly GgufFile _gguf, _gguf32;

        public TinyQwen()
        {
            _dir = Path.Combine(Path.GetTempPath(), "dotllm-seeder-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(_dir);
            (_gguf, Config, Model) = Load(_dir, headDim: 16);
            (_gguf32, _, Model32) = Load(_dir, headDim: 32);
        }

        private static (GgufFile, ModelConfig, TransformerModel) Load(string dir, int headDim)
        {
            string path = Path.Combine(dir, $"qwen3-hd{headDim}.gguf");
            File.WriteAllBytes(path, Build(headDim));
            var gguf = GgufFile.Open(path);
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            return (gguf, config, TransformerModel.LoadFromGguf(gguf, config, ThreadingConfig.SingleThreaded));
        }

        public ModelConfig Config { get; }

        /// <summary>Head dim 16 (8 rotation pairs per head).</summary>
        public TransformerModel Model { get; }

        /// <summary>Head dim 32: rows fill whole 32-element blocks, as the quantised KV caches require.</summary>
        public TransformerModel Model32 { get; }

        public void Dispose()
        {
            Model.Dispose();
            Model32.Dispose();
            _gguf.Dispose();
            _gguf32.Dispose();
            try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
        }

        private static byte[] Build(int headDim)
        {
            const string arch = "qwen3";
            var rng = new Random(20261103);
            var w = new GgufWriter();
            w.AddString("general.architecture", arch);
            w.AddUInt32("general.alignment", 32);
            w.AddUInt32($"{arch}.context_length", Context);
            w.AddUInt32($"{arch}.embedding_length", Hidden);
            w.AddUInt32($"{arch}.block_count", Layers);
            w.AddUInt32($"{arch}.feed_forward_length", Ff);
            w.AddUInt32($"{arch}.attention.head_count", Heads);
            w.AddUInt32($"{arch}.attention.head_count_kv", Kv);
            w.AddUInt32($"{arch}.attention.key_length", (uint)headDim);
            w.AddUInt32($"{arch}.attention.value_length", (uint)headDim);
            w.AddFloat32($"{arch}.rope.freq_base", 100f);
            w.AddFloat32($"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
            var tokens = new string[Vocab];
            for (int i = 0; i < Vocab; i++) tokens[i] = "t" + i.ToString(CultureInfo.InvariantCulture);
            w.AddString("tokenizer.ggml.model", "gpt2");
            w.AddStringArray("tokenizer.ggml.tokens", tokens);
            w.AddInt32Array("tokenizer.ggml.token_type", Enumerable.Repeat(1, Vocab).ToArray());
            w.AddStringArray("tokenizer.ggml.merges", []);

            Matrix(w, rng, "token_embd.weight", Hidden, Vocab, 0.6f);
            Norm(w, rng, "output_norm.weight", Hidden);
            Matrix(w, rng, "output.weight", Hidden, Vocab, 0.25f);
            float sh = 1.4f / MathF.Sqrt(Hidden);
            for (int i = 0; i < Layers; i++)
            {
                string p = $"blk.{i}";
                Norm(w, rng, $"{p}.attn_norm.weight", Hidden);
                Matrix(w, rng, $"{p}.attn_q.weight", Hidden, Heads * headDim, sh);
                Matrix(w, rng, $"{p}.attn_k.weight", Hidden, Kv * headDim, sh);
                Matrix(w, rng, $"{p}.attn_v.weight", Hidden, Kv * headDim, sh);
                Matrix(w, rng, $"{p}.attn_output.weight", Heads * headDim, Hidden, 1.4f / MathF.Sqrt(Heads * headDim));
                Norm(w, rng, $"{p}.attn_q_norm.weight", headDim);
                Norm(w, rng, $"{p}.attn_k_norm.weight", headDim);
                Norm(w, rng, $"{p}.ffn_norm.weight", Hidden);
                Matrix(w, rng, $"{p}.ffn_gate.weight", Hidden, Ff, sh);
                Matrix(w, rng, $"{p}.ffn_up.weight", Hidden, Ff, sh);
                Matrix(w, rng, $"{p}.ffn_down.weight", Ff, Hidden, 1.4f / MathF.Sqrt(Ff));
            }
            return w.Build();
        }

        private static double Gauss(Random r)
        {
            double u1 = 1.0 - r.NextDouble(), u2 = r.NextDouble();
            return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
        }

        private static void Matrix(GgufWriter w, Random rng, string name, int inK, int outM, float std)
        {
            var f = new float[inK * outM];
            for (int i = 0; i < f.Length; i++) f[i] = (float)(Gauss(rng) * std);
            w.AddTensor(name, [inK, outM], (uint)QuantizationType.F32, MemoryMarshal.AsBytes(f.AsSpan()).ToArray());
        }

        private static void Norm(GgufWriter w, Random rng, string name, int n)
        {
            var f = new float[n];
            for (int i = 0; i < n; i++) f[i] = 1.0f + 0.2f * (float)Gauss(rng);
            w.AddTensor(name, [n], (uint)QuantizationType.F32, MemoryMarshal.AsBytes(f.AsSpan()).ToArray());
        }
    }
}
