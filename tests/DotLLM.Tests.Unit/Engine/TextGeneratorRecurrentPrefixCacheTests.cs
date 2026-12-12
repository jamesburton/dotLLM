using System.Globalization;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Tokenizers;
using Xunit;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// The recurrent prefix cache snapshots (KV + recurrent state) at the prefix two consecutive requests share, then serves
/// later requests that start with it by restoring the state, rolling the KV back and prefilling only the suffix.
/// The fake model's next token is a function of its WHOLE history (a running hash), so a missed restore, a stale state or
/// a wrongly positioned suffix shows up as different tokens, and the recorded forward lengths show what was skipped.
/// </summary>
public sealed class TextGeneratorRecurrentPrefixCacheTests
{
    private const int Vocab = 64;
    private const int HiddenSize = 8, NumKvHeads = 1, HeadDim = 4, MaxSeqLen = 8192;
    private const int PrefixLen = 20;

    private static string Prompt(params int[] suffix)
        => string.Join(",", Enumerable.Range(2, PrefixLen).Concat(suffix));

    private static InferenceOptions Opts => new() { Temperature = 0f, MaxTokens = 4 };

    private static (TextGenerator Cached, TextGenerator Plain, HistoryModel Model) Build(bool sharedStorage = false, DotLLM.Engine.PromptCache.RecurrentPrefixCacheOptions? snapshots = null)
    {
        var model = new HistoryModel();
        var tok = new CsvTokenizer();
        Func<ModelConfig, int, IKvCache> kv = sharedStorage
            ? (cfg, size) => new SharedStorageKv(new SimpleKvCache(KvGeometry.FromConfig(cfg), size))
            : (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg), size);
        return (new TextGenerator(model, tok, kv, recurrentPrefixCache: true, recurrentPrefixCacheOptions: snapshots),
                new TextGenerator(model, tok, kv), model);
    }

    /// <summary>The prompt grown by <paramref name="count"/> distinct tokens starting at <paramref name="from"/>: an agent step appending output and tool results.</summary>
    private static int[] Run(int from, int count) => [.. Enumerable.Range(from, count)];

    private static InferenceResponse Check(TextGenerator cached, TextGenerator plain, HistoryModel model, string prompt)
    {
        var want = plain.Generate(prompt, Opts);
        model.Calls.Clear();
        var got = cached.Generate(prompt, Opts);
        Assert.Equal(want.GeneratedTokenIds, got.GeneratedTokenIds);
        Assert.Empty(model.KvLengthMismatches);
        return got;
    }

    [Fact]
    public void LongerFollowUp_BeyondTheKvHeadroom_StillReusesTheSnapshot_ByGrowingTheKv()
    {
        // Issue #1025: the snapshot's KV was sized for its own request + 256 tokens, and a later prompt needing more was a
        // full re-prefill, even though it starts with the snapshot. An agent step adds more than 256 tokens, so in an
        // agent loop every request missed. The KV now grows (rows kept) instead.
        var (cached, plain, model) = Build();
        Check(cached, plain, model, Prompt(30));
        Check(cached, plain, model, Prompt(31));                     // snapshot at PrefixLen, KV for ~281 positions

        var got = Check(cached, plain, model, Prompt([31, .. Run(100, 300)]));

        Assert.Equal(PrefixLen, got.Timings.CachedTokenCount);
    }

    [Fact]
    public void Hit_MovesTheSnapshotForward_SoAnAgentLoopPrefillsOnlyItsNewTurn()
    {
        // Issue #1025: a hit never re-snapshotted, so every later request re-prefilled everything since the FIRST snapshot.
        // Issue #1080: the snapshot then sat at what a prompt shared with the previous one, so each hit reused the prompt from
        // two turns back and re-prefilled the last two turns. A prompt that extends the whole previous one is an agent loop:
        // the snapshot goes at its own end (one token short, to produce logits), and the next turn prefills only its new part.
        // Each step's prompt extends the previous one by 20 tokens.
        var (cached, plain, model) = Build();
        int[] turn = [30, 31];
        Check(cached, plain, model, Prompt(turn));                    // r1: nothing to share yet
        turn = [.. turn, .. Run(100, 20)];
        Check(cached, plain, model, Prompt(turn));                    // r2 extends r1: snapshot at |r2| - 1 = 41
        turn = [.. turn, .. Run(200, 20)];
        Assert.Equal(PrefixLen + 21, Check(cached, plain, model, Prompt(turn)).Timings.CachedTokenCount);   // r3 hits 41, moves it to |r3| - 1 = 61
        turn = [.. turn, .. Run(300, 20)];

        var r4 = Check(cached, plain, model, Prompt(turn));

        Assert.Equal(PrefixLen + 41, r4.Timings.CachedTokenCount);
        Assert.Equal(21, model.Calls.Take(2).Sum());                  // only r4's new turn ran, plus the token held back for logits
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FirstPrompt_SnapshotsAtItsEnd_SoTheSecondAgentTurnHits(bool sharedStorage)
    {
        // Issue #1088 (turn 1 of the #1087 replay): the first prompt had no previous one to share with, so nothing was
        // snapshotted and the second agent turn re-prefilled everything. With no snapshot held, there is nothing to evict:
        // snapshot the prompt's own end, betting that the next prompt extends it.
        var (cached, plain, model) = Build(sharedStorage);
        int[] turn = [30, 31];
        Assert.Equal(0, Check(cached, plain, model, Prompt(turn)).Timings.CachedTokenCount);
        turn = [.. turn, .. Run(100, 20)];

        var r2 = Check(cached, plain, model, Prompt(turn));

        Assert.Equal(PrefixLen + 1, r2.Timings.CachedTokenCount);    // |r1| - 1
        Assert.Equal(21, model.Calls.Take(2).Sum());                 // r2's 20 new tokens plus r1's last, which r1 held back for its logits
    }

    [Fact]
    public void UnrelatedPrompt_OnSharedStorage_StartsANewConversation_ThatItsNextTurnHits()
    {
        // On a model-owned KV a miss drops the snapshot, so an unrelated prompt (a new conversation) evicts nothing by
        // snapshotting its own end, and that conversation's second turn hits.
        var (cached, plain, model) = Build(sharedStorage: true);
        Check(cached, plain, model, Prompt(30));
        Check(cached, plain, model, Prompt(31));
        int[] other = [.. Enumerable.Range(40, 25)];
        Assert.Equal(0, Check(cached, plain, model, string.Join(",", other)).Timings.CachedTokenCount);

        var next = Check(cached, plain, model, string.Join(",", [.. other, .. Run(100, 10)]));

        Assert.Equal(other.Length - 1, next.Timings.CachedTokenCount);
    }

    [Fact]
    public void NewConversation_SharingOnlyATemplateHeader_StillSnapshotsItsEnd()
    {
        // A real chat template starts every conversation with the same few tokens (BOS, the system role header). A new
        // conversation that shares only those with the previous prompt, fewer than RecurrentPrefixMinTokens, must still snapshot
        // its own end, or its second turn re-prefills everything (PR #1091 review: "shares nothing" means "nothing usable").
        var (cached, plain, model) = Build(sharedStorage: true);
        Check(cached, plain, model, Prompt(30));
        Check(cached, plain, model, Prompt(31));
        int[] other = [2, 3, 4, .. Enumerable.Range(40, 25)];          // Prompt() starts 2, 3, 4, ...
        Assert.Equal(0, Check(cached, plain, model, string.Join(",", other)).Timings.CachedTokenCount);

        var next = Check(cached, plain, model, string.Join(",", [.. other, .. Run(100, 10)]));

        Assert.Equal(other.Length - 1, next.Timings.CachedTokenCount);
    }

    [Fact]
    public void PromptThatDoesNotExtendThePreviousOne_StillSnapshotsTheSharedPrefix()
    {
        // The classifier shape (issue #1025's first case): a fixed system prompt and a different question each time. Snapshotting
        // at a prompt's end would never hit; the shared prefix does.
        var (cached, plain, model) = Build();
        Check(cached, plain, model, Prompt(30, 31));
        Check(cached, plain, model, Prompt(40, 41));                  // shares PrefixLen with the previous prompt but does not extend it

        var got = Check(cached, plain, model, Prompt(50, 51));

        Assert.Equal(PrefixLen, got.Timings.CachedTokenCount);
        Assert.Equal(2, model.Calls[0]);
    }

    [Fact]
    public void ClassifierOnSharedStorage_KeepsTheSharedPrefixBoundary_AfterTheFirstPromptsEndSnapshotMisses()
    {
        // Issue #1088: the first prompt snapshots its end, and on a model-owned KV the second (a different question) misses
        // and drops it. That leaves no snapshot, but the second prompt does share the system prompt with the first, so it
        // must snapshot there, not at its own end, or the third question misses too.
        var (cached, plain, model) = Build(sharedStorage: true);
        Check(cached, plain, model, Prompt(30, 31));
        Assert.Equal(0, Check(cached, plain, model, Prompt(40, 41)).Timings.CachedTokenCount);

        var got = Check(cached, plain, model, Prompt(50, 51));

        Assert.Equal(PrefixLen, got.Timings.CachedTokenCount);
    }

    [Fact]
    public void SharedKvStorage_DropsTheSnapshot_WhenAnotherRequestRunsInBetween()
    {
        // Issue #1025: a model-owned KV (the CUDA hybrid's length-only handle) is overwritten by any other request's
        // forwards. A later hit on the old snapshot would attend over that request's rows, so the snapshot has to go.
        var (cached, plain, model) = Build(sharedStorage: true);
        Check(cached, plain, model, Prompt(30));
        Check(cached, plain, model, Prompt(31));                      // snapshot
        Assert.Equal(PrefixLen, Check(cached, plain, model, Prompt(32)).Timings.CachedTokenCount);

        Check(cached, plain, model, string.Join(",", Enumerable.Range(40, 25)));   // unrelated: drops the snapshot (and takes its own)

        Assert.Equal(0, Check(cached, plain, model, Prompt(33)).Timings.CachedTokenCount);
    }

    [Fact]
    public void FailedRequest_DropsTheSnapshot_SoTheNextRequestDoesNotRetryTheSameFailure()
    {
        // PR #1026 re-review: a hit that grew its handle and then failed (a real OOM after the free-VRAM admission, say) left
        // the snapshot holding a handle whose MaxLength was already raised. The next same-prefix request then skipped the
        // admission and retried the same allocation, failing on every agent step. A failed request now drops the snapshot.
        var (cached, plain, model) = Build();
        Check(cached, plain, model, Prompt(30));
        Check(cached, plain, model, Prompt(31));                     // snapshot
        Assert.Equal(PrefixLen, Check(cached, plain, model, Prompt(32)).Timings.CachedTokenCount);

        model.FailNextForward = true;
        Assert.Throws<InvalidOperationException>(() => cached.Generate(Prompt(33), Opts));

        var after = Check(cached, plain, model, Prompt(34));
        Assert.Equal(0, after.Timings.CachedTokenCount);
    }

    [Fact]
    public async Task FailedStreamingRequest_DropsTheSnapshot()
    {
        var (cached, plain, model) = Build();
        Check(cached, plain, model, Prompt(30));
        Check(cached, plain, model, Prompt(31));

        model.FailNextForward = true;
        await Assert.ThrowsAsync<InvalidOperationException>(async () =>
        {
            await foreach (var _ in cached.GenerateStreamingTokensAsync(Prompt(33), Opts)) { }
        });

        Assert.Equal(0, Check(cached, plain, model, Prompt(34)).Timings.CachedTokenCount);
    }

    [Fact]
    public async Task CompletedStreamingRequest_KeepsTheSnapshot()
    {
        var (cached, plain, model) = Build();
        Check(cached, plain, model, Prompt(30));
        Check(cached, plain, model, Prompt(31));

        await foreach (var _ in cached.GenerateStreamingTokensAsync(Prompt(33), Opts)) { }

        Assert.Equal(PrefixLen, Check(cached, plain, model, Prompt(34)).Timings.CachedTokenCount);
    }

    [Fact]
    public void ExclusiveKvStorage_KeepsTheSnapshot_AcrossAnUnrelatedRequest()
    {
        var (cached, plain, model) = Build();
        Check(cached, plain, model, Prompt(30));
        Check(cached, plain, model, Prompt(31));
        Check(cached, plain, model, string.Join(",", Enumerable.Range(40, 25)));

        Assert.Equal(PrefixLen, Check(cached, plain, model, Prompt(33)).Timings.CachedTokenCount);
    }

    [Fact]
    public void SharedPrefix_IsSkippedOnLaterRequests_AndTokensMatchTheUncachedRun()
    {
        var (cached, plain, model) = Build();
        int[][] suffixes = [[30, 31], [40, 41, 42], [50], [30, 31], [60, 61]];

        for (int i = 0; i < suffixes.Length; i++)
        {
            string prompt = Prompt(suffixes[i]);
            var want = plain.Generate(prompt, Opts);
            model.Calls.Clear();
            var got = cached.Generate(prompt, Opts);

            Assert.Equal(want.GeneratedTokenIds, got.GeneratedTokenIds);
            Assert.Empty(model.KvLengthMismatches);

            int prefilled = model.Calls[0];
            if (i >= 2)
            {
                // request 0 has no previous prompt, request 1 takes the snapshot, request 2 onwards hit it
                Assert.Equal(PrefixLen, got.Timings.CachedTokenCount);
                Assert.Equal(suffixes[i].Length, prefilled);          // only the suffix ran through the model
            }
            else
            {
                Assert.Equal(0, got.Timings.CachedTokenCount);
            }
        }
    }

    [Fact]
    public void NonMatchingPrompt_FallsBackToAFullPrefill_AndStaysCorrect()
    {
        var (cached, plain, model) = Build();
        foreach (int[] s in new[] { new[] { 30 }, new[] { 31 }, new[] { 32 } })
            cached.Generate(Prompt(s), Opts);                       // establishes the snapshot

        string other = string.Join(",", Enumerable.Range(40, 25));   // different prefix entirely
        var want = plain.Generate(other, Opts);
        model.Calls.Clear();
        var got = cached.Generate(other, Opts);

        Assert.Equal(want.GeneratedTokenIds, got.GeneratedTokenIds);
        Assert.Equal(0, got.Timings.CachedTokenCount);
        Assert.Equal(25, model.Calls[0]);
    }

    [Fact]
    public void PromptEqualToTheSnapshotPrefix_IsNotReused_BecauseASuffixTokenMustProduceLogits()
    {
        var (cached, plain, model) = Build();
        foreach (int[] s in new[] { new[] { 30 }, new[] { 31 }, new[] { 32 } })
            cached.Generate(Prompt(s), Opts);

        string exactlyThePrefix = Prompt();                          // 20 tokens == snapshot length
        var want = plain.Generate(exactlyThePrefix, Opts);
        var got = cached.Generate(exactlyThePrefix, Opts);

        Assert.Equal(want.GeneratedTokenIds, got.GeneratedTokenIds);
        Assert.Equal(0, got.Timings.CachedTokenCount);
    }

    [Fact]
    public void ClearRecurrentPrefixCache_ForcesAFullPrefillAgain()
    {
        var (cached, _, model) = Build();
        foreach (int[] s in new[] { new[] { 30 }, new[] { 31 }, new[] { 32 } })
            cached.Generate(Prompt(s), Opts);
        Assert.Equal(PrefixLen, cached.Generate(Prompt(33), Opts).Timings.CachedTokenCount);

        cached.ClearRecurrentPrefixCache();
        model.Calls.Clear();
        var after = cached.Generate(Prompt(34), Opts);

        Assert.Equal(0, after.Timings.CachedTokenCount);
        // The whole prompt ran again. It runs as two forwards (split where the new first-prompt snapshot is taken, #1088),
        // then 3 one-token decode steps for the 4 generated tokens.
        Assert.Equal(PrefixLen + 1 + 3, model.Calls.Sum());
    }

    [Fact]
    public void WithoutTheFlag_NothingIsCached()
    {
        var (_, plain, _) = Build();
        for (int i = 0; i < 4; i++)
            Assert.Equal(0, plain.Generate(Prompt(30 + i), Opts).Timings.CachedTokenCount);
    }

    [Fact]
    public void MultiSlot_AlternatingUnrelatedConversationsWarmOnFirstSightAndMatchColdReplay()
    {
        var (cached, plain, model) = Build(sharedStorage: true, snapshots: new() { MaxEntries = 2, HostBudgetBytes = 100000 });
        string a = Prompt(30), b = string.Join(",", Enumerable.Range(35, PrefixLen + 1));
        Assert.Equal(0, Check(cached, plain, model, a).Timings.CachedTokenCount);
        Assert.Equal(0, Check(cached, plain, model, b).Timings.CachedTokenCount);
        for (int i = 0; i < 3; i++)
        {
            var gotA = Check(cached, plain, model, a); Assert.Equal(PrefixLen, gotA.Timings.CachedTokenCount);
            var gotB = Check(cached, plain, model, b); Assert.Equal(PrefixLen, gotB.Timings.CachedTokenCount);
        }
        Assert.Equal(2, cached.RecurrentPrefixStatistics.Entries);
        Assert.Equal(6, cached.RecurrentPrefixStatistics.HostHits);
        cached.ClearRecurrentPrefixCache();
    }
    [Fact]
    public void MultiSlot_AlternatingGrowingConversationsReplaceTheirOwnBoundary()
    {
        var (cached, plain, model) = Build(snapshots: new() { MaxEntries = 2, HostBudgetBytes = 100000 });
        int[] a = Enumerable.Range(2, PrefixLen + 1).ToArray(), b = Enumerable.Range(35, PrefixLen + 1).ToArray();
        Check(cached, plain, model, string.Join(",", a)); Check(cached, plain, model, string.Join(",", b));
        for (int turn = 0; turn < 3; turn++)
        {
            int oldA = a.Length, oldB = b.Length;
            a = [.. a, .. Enumerable.Repeat(20 + turn, 20)];
            b = [.. b, .. Enumerable.Repeat(40 + turn, 20)];
            Assert.Equal(oldA - 1, Check(cached, plain, model, string.Join(",", a)).Timings.CachedTokenCount);
            Assert.Equal(oldB - 1, Check(cached, plain, model, string.Join(",", b)).Timings.CachedTokenCount);
        }
        cached.ClearRecurrentPrefixCache();
    }

    // ── generation-prompt boundary (issue #1093) ──

    /// <summary>The chat template's generation prompt G, as the text the server passes and the tokens it encodes to.</summary>
    private const string GenerationSuffix = "90,91";
    private static readonly int[] G = [90, 91];

    /// <summary>The first user turn: the fixed prefix plus a short user message.</summary>
    private static readonly int[] P1 = [.. Enumerable.Range(2, PrefixLen), 30, 31];

    private static InferenceOptions HintedOpts => Opts with { GenerationPromptSuffix = GenerationSuffix };

    private static TextGenerator BuildCached(HistoryModel model, bool tiered) =>
        new(model, new CsvTokenizer(), (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg), size), recurrentPrefixCache: true,
            recurrentPrefixCacheOptions: tiered ? new() { MaxEntries = 2, HostBudgetBytes = 100000 } : null);

    private static InferenceResponse CheckHinted(TextGenerator cached, TextGenerator plain, HistoryModel model, int[] prompt)
    {
        string text = string.Join(",", prompt);
        var want = plain.Generate(text, Opts);
        model.Calls.Clear();
        var got = cached.Generate(text, HintedOpts);
        Assert.Equal(want.GeneratedTokenIds, got.GeneratedTokenIds);
        Assert.Empty(model.KvLengthMismatches);
        return got;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DivergingHistory_WithSuffixHint_HitsTheWholePreviousTurn(bool tiered)
    {
        // Bonsai's template with the client dropping reasoning: turn N renders as H + G, and turn N+1 re-renders turn N's
        // reply as R, which differs from G at its first token. Snapshotting at a prompt's end (or one short of it) includes G
        // and never matches again; the snapshot must sit just before G, and advance every turn.
        using var model = new HistoryModel();
        var cached = BuildCached(model, tiered);
        var plain = new TextGenerator(model, new CsvTokenizer(), (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg), size));
        int[] h2 = [.. P1, .. Run(100, 20), .. Run(150, 20)];      // P1 + R1 + U2
        int[] h3 = [.. h2, .. Run(200, 20), .. Run(250, 20)];      // + R2 + U3

        Assert.Equal(0, CheckHinted(cached, plain, model, [.. P1, .. G]).Timings.CachedTokenCount);
        var turn2 = CheckHinted(cached, plain, model, [.. h2, .. G]);
        var turn3 = CheckHinted(cached, plain, model, [.. h3, .. G]);

        Assert.Equal(P1.Length, turn2.Timings.CachedTokenCount);
        Assert.Equal(h2.Length, turn3.Timings.CachedTokenCount);
        cached.ClearRecurrentPrefixCache();
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ExactExtension_StillSnapshotsAtPromptEnd_WithSuffixHint(bool tiered)
    {
        // ChatML, or reasoning sent back: each prompt extends the whole previous one, G included. The later boundary wins,
        // so the snapshot still sits one token short of the prompt's end, as without the hint.
        using var model = new HistoryModel();
        var cached = BuildCached(model, tiered);
        var plain = new TextGenerator(model, new CsvTokenizer(), (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg), size));
        int[] t1 = [.. P1, .. G];
        int[] t2 = [.. t1, .. Run(100, 20), .. Run(150, 20), .. G];
        int[] t3 = [.. t2, .. Run(200, 20), .. Run(250, 20), .. G];

        CheckHinted(cached, plain, model, t1);
        Assert.Equal(P1.Length, CheckHinted(cached, plain, model, t2).Timings.CachedTokenCount);   // turn 1 snapshotted before G
        var turn3 = CheckHinted(cached, plain, model, t3);

        Assert.Equal(t2.Length - 1, turn3.Timings.CachedTokenCount);
        cached.ClearRecurrentPrefixCache();
    }

    [Fact]
    public void Classifier_WithSuffixHint_StillSnapshotsTheSharedPrefix()
    {
        // A fixed system prompt and a different question each time, through a chat template. The prompt does not continue
        // the previous one, so the generation-prompt boundary must not displace the shared-prefix one: it would never hit.
        var (cached, plain, model) = Build();
        CheckHinted(cached, plain, model, [.. Enumerable.Range(2, PrefixLen), 30, 31, .. G]);
        CheckHinted(cached, plain, model, [.. Enumerable.Range(2, PrefixLen), 40, 41, .. G]);

        var got = CheckHinted(cached, plain, model, [.. Enumerable.Range(2, PrefixLen), 50, 51, .. G]);

        Assert.Equal(PrefixLen, got.Timings.CachedTokenCount);
    }

    // ── refused growth (issue #1093) ──

    /// <summary>A generator whose KVs refuse to grow past <paramref name="limit"/>, and the KVs it has created.</summary>
    private static (TextGenerator Cached, TextGenerator Plain, HistoryModel Model, List<LimitedGrowthKv> Kvs) BuildLimited(int limit)
    {
        var model = new HistoryModel();
        var kvs = new List<LimitedGrowthKv>();
        var cached = new TextGenerator(model, new CsvTokenizer(), (cfg, size) =>
        {
            var kv = new LimitedGrowthKv(new SimpleKvCache(KvGeometry.FromConfig(cfg), size), limit);
            kvs.Add(kv);
            return kv;
        }, recurrentPrefixCache: true);
        var plain = new TextGenerator(model, new CsvTokenizer(), (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg), size));
        return (cached, plain, model, kvs);
    }

    [Fact]
    public void RefusedHeadroomGrowth_RetriesExactSize_AndKeepsTheHit()
    {
        // The measured defect: at 112k the hit asked for needed + an eighth of headroom, the admission refused that, and the
        // hit became a miss that re-prefilled everything (916 s). The exact size fits, so the hit must ask for it before missing.
        // r1 = 21 tokens snapshots its end (20) in a KV of 21 + 4 + 256 = 281; r2 = 421 tokens needs 425; headroom asks 681.
        int[] r2 = [30, .. Run(100, 400)];
        int needed = PrefixLen + r2.Length + Opts.MaxTokens;
        var (cached, plain, model, kvs) = BuildLimited(limit: needed);
        Check(cached, plain, model, Prompt(30));

        var got = Check(cached, plain, model, Prompt(r2));

        Assert.Equal(PrefixLen, got.Timings.CachedTokenCount);
        Assert.Equal(r2.Length, model.Calls.Take(2).Sum());           // only the suffix ran (split where it snapshots)
        Assert.Equal(new[] { needed + 256, needed }, kvs[0].GrowthRequests);
    }

    [Fact]
    public void RefusedExactGrowth_OnALongPrompt_ThrowsDeviceMemoryAdmission()
    {
        // Re-prefilling a long prompt instead of growing is the silent 15-minute turn. When even the exact size is refused the
        // request fails with the context error (HTTP 400 context_length_exceeded), and nothing has run.
        int[] head = Run(100, 4080);                                  // r1 = 4100 tokens: KV of 4100 + 4 + 256 = 4360
        int[] r2 = [.. head, .. Run(5000, 400)];                      // 4500 tokens: needs 4504
        var (cached, plain, model, kvs) = BuildLimited(limit: 4503);
        Check(cached, plain, model, Prompt(head));
        model.Calls.Clear();

        var ex = Assert.Throws<DeviceMemoryAdmissionException>(() => cached.Generate(Prompt(r2), Opts));

        Assert.Empty(model.Calls);
        Assert.Contains("4504", ex.Message, StringComparison.Ordinal);
        Assert.Contains("4360", ex.Message, StringComparison.Ordinal);
        Assert.Equal(4504, kvs[0].GrowthRequests[^1]);

        // The refusal changed nothing (the KV did not grow), so the snapshot stays: a request that fits still hits it rather
        // than re-prefilling 4k tokens.
        var fits = Check(cached, plain, model, Prompt([.. head, .. Run(5000, 200)]));
        Assert.Equal(PrefixLen + head.Length - 1, fits.Timings.CachedTokenCount);
    }

    [Fact]
    public void RefusedExactGrowth_OnAShortPrompt_FallsBackToAMiss()
    {
        // Below RecurrentPrefixRefillMissMaxTokens a re-prefill is cheap, so a refused growth still misses, as before.
        int[] r2 = [30, .. Run(100, 400)];
        var (cached, plain, model, _) = BuildLimited(limit: 300);
        Check(cached, plain, model, Prompt(30));

        var got = Check(cached, plain, model, Prompt(r2));

        Assert.Equal(0, got.Timings.CachedTokenCount);
    }

    [Fact]
    public void RefusedRestoreAdmission_OnTheTieredPath_ThrowsDeviceMemoryAdmission()
    {
        // The tiered path never grows: it restores into a fresh KV, which the provider admits. A refusal used to count as a
        // failed restore, a miss, and a full prefill. A cold prefill needs the same storage, so it is the context error, and
        // the snapshot (whose copy never started) stays for the next request.
        var (cached, plain, model) = Build(snapshots: new() { MaxEntries = 2, HostBudgetBytes = 100000 });
        Check(cached, plain, model, Prompt(30));
        Assert.Equal(PrefixLen, Check(cached, plain, model, Prompt(31)).Timings.CachedTokenCount);
        model.RefuseNextRestore = true;
        model.Calls.Clear();

        Assert.Throws<DeviceMemoryAdmissionException>(() => cached.Generate(Prompt(32), Opts));

        Assert.Empty(model.Calls);
        Assert.Equal(PrefixLen, Check(cached, plain, model, Prompt(33)).Timings.CachedTokenCount);
        cached.ClearRecurrentPrefixCache();
    }

    // ── mid-history step checkpoints (issue #1286) ──

    /// <summary>A 200-token history: steps of 32 land at 32 .. 192, and the first request's own boundary at 199.</summary>
    private static readonly int[] History = Run(1000, 200);

    /// <summary><see cref="History"/> with the token at <paramref name="at"/> changed: it shares exactly <paramref name="at"/> tokens.</summary>
    private static int[] DivergedAt(int at) { int[] p = [.. History]; p[at] = 9999; return p; }

    private static (TextGenerator Cached, TextGenerator Plain, HistoryModel Model) BuildSteps(int step, int keep = 8, long budget = 0, long checkpointBytes = 4)
    {
        var model = new HistoryModel { CheckpointBytes = checkpointBytes };
        Func<ModelConfig, int, IKvCache> kv = (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg), size);
        return (new TextGenerator(model, new CsvTokenizer(), kv, recurrentPrefixCache: true,
                    recurrentPrefixCacheOptions: new() { StepTokens = step, MaxStepCheckpoints = keep, StepBudgetBytes = budget }),
                new TextGenerator(model, new CsvTokenizer(), kv), model);
    }

    private static InferenceResponse Check(TextGenerator cached, TextGenerator plain, HistoryModel model, int[] prompt)
        => Check(cached, plain, model, string.Join(",", prompt));

    /// <summary>Prompt tokens the last cached request ran through the model (its forwards minus the one-token decode steps).</summary>
    private static int Prefilled(HistoryModel model) => model.Calls.Sum() - (Opts.MaxTokens - 1);

    [Theory]
    [InlineData(10, 0)]      // before the first step: nothing to resume from, a full prefill
    [InlineData(100, 96)]    // between two steps: the deepest one before the divergence
    [InlineData(96, 96)]     // exactly at a step: the step itself (it consumed only shared tokens)
    [InlineData(195, 192)]   // after the last step, before the boundary at 199
    public void DivergingPrompt_ResumesFromTheDeepestStepBeforeTheDivergence(int divergeAt, int resumeAt)
    {
        var (cached, plain, model) = BuildSteps(step: 32);
        Check(cached, plain, model, History);

        var got = Check(cached, plain, model, DivergedAt(divergeAt));

        Assert.Equal(resumeAt, got.Timings.CachedTokenCount);
        Assert.Equal(History.Length - resumeAt, Prefilled(model));
    }

    [Fact]
    public void ExtendingPrompt_StillResumesFromTheBoundary_PastTheLastStep()
    {
        var (cached, plain, model) = BuildSteps(step: 32);
        Check(cached, plain, model, History);

        var got = Check(cached, plain, model, [.. History, .. Run(3000, 10)]);

        Assert.Equal(History.Length - 1, got.Timings.CachedTokenCount);
    }

    [Fact]
    public void Resume_InvalidatesTheCheckpointsPastTheDivergence()
    {
        // The diverged request overwrites the KV rows past 96. Were the original history's checkpoints at 128 .. 199 kept, the
        // original prompt would resume at 199 over the diverged rows; it must resume at 96 again and match a cold prefill.
        var (cached, plain, model) = BuildSteps(step: 32);
        Check(cached, plain, model, History);
        Assert.Equal(96, Check(cached, plain, model, DivergedAt(100)).Timings.CachedTokenCount);

        var back = Check(cached, plain, model, History);

        Assert.Equal(96, back.Timings.CachedTokenCount);
    }

    [Fact]
    public void Steps_KeepOnlyTheNewestCount_SoAnEarlyDivergenceMisses()
    {
        var (cached, plain, model) = BuildSteps(step: 16, keep: 3);
        Check(cached, plain, model, History);                      // steps 16 .. 192: only 160, 176, 192 kept
        Assert.Equal(3, cached.RecurrentPrefixStatistics.StepCheckpoints);

        Assert.Equal(176, Check(cached, plain, model, DivergedAt(180)).Timings.CachedTokenCount);
        Assert.Equal(0, Check(cached, plain, model, DivergedAt(100)).Timings.CachedTokenCount);
        Assert.True(cached.RecurrentPrefixStatistics.StepCheckpoints <= 3);
    }

    [Fact]
    public void Steps_HonourTheByteBudget()
    {
        var (cached, plain, model) = BuildSteps(step: 16, budget: 250, checkpointBytes: 100);
        Check(cached, plain, model, History);

        var stats = cached.RecurrentPrefixStatistics;
        Assert.Equal(2, stats.StepCheckpoints);
        Assert.Equal(200, stats.StepCheckpointBytes);
        Assert.Equal(176, Check(cached, plain, model, DivergedAt(180)).Timings.CachedTokenCount);
        Assert.True(cached.RecurrentPrefixStatistics.StepCheckpointBytes <= 250);
    }

    [Fact]
    public void Steps_LargerThanTheBudget_AreNotTaken()
    {
        var (cached, plain, model) = BuildSteps(step: 16, budget: 50, checkpointBytes: 100);
        Check(cached, plain, model, History);

        Assert.Equal(0, cached.RecurrentPrefixStatistics.StepCheckpoints);
        Assert.Equal(0, Check(cached, plain, model, DivergedAt(100)).Timings.CachedTokenCount);
    }

    [Fact]
    public void Steps_NeedAKnownCheckpointSize()
    {
        var (cached, plain, model) = BuildSteps(step: 16, checkpointBytes: 0);
        Check(cached, plain, model, History);

        Assert.Equal(0, cached.RecurrentStepCheckpointBytes);
        Assert.Equal(0, Check(cached, plain, model, DivergedAt(100)).Timings.CachedTokenCount);
    }

    [Fact]
    public void WithSteps_ARetriedTurn_ResumesAtThePreviousBoundary()
    {
        // Issue #1090: turn 2 extends turn 1 and moves the snapshot to its own end; a retry of turn 2 shares only turn 1. With
        // steps on, the boundary the hit moved past is kept as a step, so the retry resumes there instead of re-prefilling.
        var (cached, plain, model) = BuildSteps(step: 64);
        int[] t1 = Run(1000, 40), t2 = [.. t1, .. Run(2000, 40)], retry = [.. t1, .. Run(3000, 40)];
        Check(cached, plain, model, t1);
        Assert.Equal(t1.Length - 1, Check(cached, plain, model, t2).Timings.CachedTokenCount);

        var got = Check(cached, plain, model, retry);

        Assert.Equal(t1.Length - 1, got.Timings.CachedTokenCount);
    }

    [Fact]
    public async Task Streaming_ResumesMidHistory_AndMatchesAColdPrefill()
    {
        var (cached, plain, model) = BuildSteps(step: 32);
        Check(cached, plain, model, History);
        string prompt = string.Join(",", DivergedAt(100));
        var want = plain.Generate(prompt, Opts);

        var text = new System.Text.StringBuilder();
        InferenceTimings? timings = null;
        await foreach (var token in cached.GenerateStreamingTokensAsync(prompt, Opts))
        {
            text.Append(token.Text);
            timings = token.Timings ?? timings;
        }

        Assert.Equal(want.Text, text.ToString());
        Assert.Equal(96, timings!.Value.CachedTokenCount);
    }

    // ── agent-aware policy (issue #1654) ──

    private static DotLLM.Engine.PromptCache.RecurrentPrefixCacheOptions WithPolicy(DotLLM.Engine.PromptCache.PrefixCachePolicy policy)
        => new() { Policy = policy };

    private static InferenceResponse CheckWith(TextGenerator cached, TextGenerator plain, HistoryModel model, int[] prompt, InferenceOptions opts)
    {
        string text = string.Join(",", prompt);
        var want = plain.Generate(text, opts with { GenerationPromptSuffix = null, SavePointPrefix = null });
        model.Calls.Clear();
        var got = cached.Generate(text, opts);
        Assert.Equal(want.GeneratedTokenIds, got.GeneratedTokenIds);
        Assert.Empty(model.KvLengthMismatches);
        return got;
    }

    /// <summary>A 200-token agent conversation and a 50-token side request that shares its first 20 tokens (a system prompt).</summary>
    private static readonly int[] Conversation = Run(1000, 200);
    private static readonly int[] SideRequest = [.. Run(1000, 20), .. Run(5000, 30)];

    [Theory]
    [InlineData(DotLLM.Engine.PromptCache.PrefixCachePolicy.Lru, 20)]
    [InlineData(DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent, 199)]
    public void Agent_ASideRequest_RunsCold_AndTheConversationsNextTurnStillHits(DotLLM.Engine.PromptCache.PrefixCachePolicy policy, int expectedNextTurnCached)
    {
        // Under LRU the side request misses and REPLACES the single slot with a snapshot at the 20 shared tokens, so the
        // conversation's next turn reuses 20 tokens and re-prefills 180. Under the agent policy the side request runs cold and
        // the slot keeps the conversation (its own length, 200, of other tokens has not been read), so the next turn reuses 199.
        var (cached, plain, model) = Build(snapshots: WithPolicy(policy));
        Check(cached, plain, model, Conversation);

        var side = Check(cached, plain, model, SideRequest);
        int[] turn2 = [.. Conversation, .. Run(3000, 30)];   // 30: a turn shorter than RecurrentPrefixMinTokens never moves the snapshot
        var next = Check(cached, plain, model, turn2);
        // The protected request must not become "the previous prompt" either: the conversation's turn after next still finds
        // its snapshot moved to the end of turn 2 (229), as if the side request had never happened. Under LRU the side request
        // is the previous prompt, turn 2 shares only 20 tokens with it, and the snapshot stays at 20.
        var afterNext = Check(cached, plain, model, [.. turn2, .. Run(4000, 10)]);

        Assert.Equal(0, side.Timings.CachedTokenCount);
        Assert.Equal(expectedNextTurnCached, next.Timings.CachedTokenCount);
        Assert.Equal(policy == DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent ? turn2.Length - 1 : 20, afterNext.Timings.CachedTokenCount);
        Assert.Equal(policy == DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent ? 1 : 0, cached.RecurrentPrefixStatistics.ProtectedMisses);
        Assert.Equal(policy.ToString(), cached.RecurrentPrefixStatistics.Policy);
    }

    [Fact]
    public void Agent_SideTraffic_TakesTheSlot_OnceTheConversationsOwnLengthHasBeenRead()
    {
        // 60-token side requests: after three (180 tokens read since the conversation's last use) it is still protected; the
        // fourth (240 >= 200) finds it expired and takes the slot, as under LRU.
        var (cached, plain, model) = Build(snapshots: WithPolicy(DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent));
        Check(cached, plain, model, Conversation);
        int[] side = [.. Run(1000, 20), .. Run(5000, 40)];

        for (int i = 0; i < 4; i++) Check(cached, plain, model, side);
        var next = Check(cached, plain, model, [.. Conversation, .. Run(3000, 10)]);

        Assert.Equal(3, cached.RecurrentPrefixStatistics.ProtectedMisses);
        Assert.Equal(20, next.Timings.CachedTokenCount);   // the side request's snapshot at the shared system prompt
    }

    [Theory]
    [InlineData(DotLLM.Engine.PromptCache.PrefixCachePolicy.Lru, 0)]
    [InlineData(DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent, 150)]
    public void SavePoint_ABranchOfTheSameConversation_ResumesAtTheLastUserMessage(DotLLM.Engine.PromptCache.PrefixCachePolicy policy, int expectedCached)
    {
        // The server passes the prompt up to the last user message (H). The agent policy checkpoints there, so a retry, an edited
        // message or a side request over the same history (H + U' + G) resumes at H instead of re-prefilling it; without the policy
        // the only checkpoint sits before G and the branch misses.
        var (cached, plain, model) = Build(snapshots: WithPolicy(policy));
        int[] h = Run(1000, 150);
        var opts = HintedOpts with { SavePointPrefix = string.Join(",", h) };
        CheckWith(cached, plain, model, [.. h, .. Run(2000, 40), .. G], opts);

        var branch = CheckWith(cached, plain, model, [.. h, .. Run(3000, 40), .. G], opts);

        Assert.Equal(expectedCached, branch.Timings.CachedTokenCount);
    }

    [Fact]
    public void SavePoint_DoesNotMakeAnUnrelatedRequest_TheSameConversation()
    {
        // A request sharing less than the save point is another conversation: protected as before.
        var (cached, plain, model) = Build(snapshots: WithPolicy(DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent));
        int[] h = Run(1000, 150);
        var opts = HintedOpts with { SavePointPrefix = string.Join(",", h) };
        CheckWith(cached, plain, model, [.. h, .. Run(2000, 40), .. G], opts);

        var other = CheckWith(cached, plain, model, [.. Run(1000, 100), .. Run(4000, 40), .. G], HintedOpts);

        Assert.Equal(0, other.Timings.CachedTokenCount);
        Assert.Equal(1, cached.RecurrentPrefixStatistics.ProtectedMisses);
    }

    [Theory]
    [InlineData(DotLLM.Engine.PromptCache.PrefixCachePolicy.Lru, 199)]
    [InlineData(DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent, 219)]
    public void EndOfReply_TheNextTurnResumesAfterTheReply_NotBeforeIt(DotLLM.Engine.PromptCache.PrefixCachePolicy policy, int expectedCached)
    {
        // A 20-token reply: 19 of its tokens were forwarded (the last sampled one never is), so the KV holds 219 rows. The next
        // turn repeats the reply; the agent policy's end-of-reply checkpoint lets it resume at 219 instead of the prompt-end
        // boundary at 199, saving the reply's prefill.
        var (cached, plain, model) = Build(snapshots: WithPolicy(policy));
        var opts = Opts with { MaxTokens = 20 };
        var turn1 = CheckWith(cached, plain, model, Conversation, opts);
        Assert.Equal(20, turn1.GeneratedTokenIds.Length);

        var turn2 = CheckWith(cached, plain, model, [.. Conversation, .. turn1.GeneratedTokenIds, .. Run(3000, 10)], opts);

        Assert.Equal(expectedCached, turn2.Timings.CachedTokenCount);
    }

    [Fact]
    public void EndOfReply_IsNotCheckpointed_ForAShortReply()
    {
        var (cached, plain, model) = Build(snapshots: WithPolicy(DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent));
        var turn1 = CheckWith(cached, plain, model, Conversation, Opts);   // 4 tokens: below RecurrentPrefixMinTokens

        Assert.Equal(0, cached.RecurrentPrefixStatistics.StepCheckpoints);
        var turn2 = CheckWith(cached, plain, model, [.. Conversation, .. turn1.GeneratedTokenIds, .. Run(3000, 10)], Opts);
        Assert.Equal(199, turn2.Timings.CachedTokenCount);
    }

    [Theory]
    [InlineData(DotLLM.Engine.PromptCache.PrefixCachePolicy.Lru, 0)]
    [InlineData(DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent, 99)]
    public void MultiSlot_Agent_EvictsTheShortStaleEntry_Lru_TheLongConversation(DotLLM.Engine.PromptCache.PrefixCachePolicy policy, int expectedCached)
    {
        // Two slots: a 100-token conversation (captured at clock 100), a 25-token request (clock 125), then another 25-token
        // request (clock 150) that needs a slot. LRU evicts the conversation; the agent policy evicts the 25-token entry, which
        // is more than its own length old, and the conversation's next turn hits.
        var (cached, plain, model) = Build(snapshots: new() { MaxEntries = 2, HostBudgetBytes = 100000, Policy = policy });
        int[] a = Run(1000, 100);
        Check(cached, plain, model, a);
        Check(cached, plain, model, Run(2000, 25));
        Check(cached, plain, model, Run(3000, 25));

        var next = Check(cached, plain, model, [.. a, .. Run(1500, 10)]);

        Assert.Equal(expectedCached, next.Timings.CachedTokenCount);
        Assert.Equal(policy.ToString(), cached.RecurrentPrefixStatistics.Policy);
        cached.ClearRecurrentPrefixCache();
    }

    [Fact]
    public void FromSavePointPrefix_AcceptsOnlyAnExactTokenPrefix_LeavingATokenToRun()
    {
        var tok = new CsvTokenizer();
        int[] prompt = [2, 3, 4, 5, 6];
        Assert.Equal(3, RecurrentSnapshotBoundary.FromSavePointPrefix(prompt, tok, "2,3,4", minTokens: 1));
        Assert.Equal(-1, RecurrentSnapshotBoundary.FromSavePointPrefix(prompt, tok, "2,3,4", minTokens: 4));
        Assert.Equal(-1, RecurrentSnapshotBoundary.FromSavePointPrefix(prompt, tok, "2,3,4,5,6", minTokens: 1));   // nothing left to run
        Assert.Equal(-1, RecurrentSnapshotBoundary.FromSavePointPrefix(prompt, tok, "2,9", minTokens: 1));
        Assert.Equal(-1, RecurrentSnapshotBoundary.FromSavePointPrefix(prompt, tok, null, minTokens: 1));
    }

    [Fact]
    public void Telemetry_CountsLookups_ByResultAndTier()
    {
        // #1505 / #1654: one lookup per request, tagged miss / protected / hit and by tier.
        var counts = new System.Collections.Concurrent.ConcurrentDictionary<string, long>();
        using var listener = new System.Diagnostics.Metrics.MeterListener();
        listener.InstrumentPublished = (inst, l) => { if (inst.Name == "dotllm.engine.prefix_cache.lookups") l.EnableMeasurementEvents(inst); };
        listener.SetMeasurementEventCallback<long>((inst, value, tags, _) =>
        {
            string? result = null, tier = null;
            foreach (var t in tags) { if (t.Key == "result") result = t.Value?.ToString(); else if (t.Key == "tier") tier = t.Value?.ToString(); }
            counts.AddOrUpdate($"{result}/{tier}", value, (_, v) => v + value);
        });
        listener.Start();
        var (cached, plain, model) = Build(snapshots: WithPolicy(DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent));

        Check(cached, plain, model, Conversation);                              // miss
        Check(cached, plain, model, SideRequest);                               // protected
        Check(cached, plain, model, [.. Conversation, .. Run(3000, 10)]);      // hit, vram

        Assert.True(counts.GetValueOrDefault("miss/none") >= 1, string.Join(" ", counts));
        Assert.True(counts.GetValueOrDefault("protected/none") >= 1, string.Join(" ", counts));
        Assert.True(counts.GetValueOrDefault("hit/vram") >= 1, string.Join(" ", counts));
    }

    // ── fakes ──

    /// <summary>A KV whose storage another cache's forwards overwrite, like the CUDA hybrid's model-owned handle.</summary>
    private sealed class SharedStorageKv(SimpleKvCache inner) : IKvCache
    {
        public int CurrentLength => inner.CurrentLength;
        public int MaxLength => inner.MaxLength;
        public bool HasExclusiveStorage => false;
        public void Update(ITensor keys, ITensor values, ReadOnlySpan<int> positions, int layerIndex) => inner.Update(keys, values, positions, layerIndex);
        public void Update(TensorRef keys, TensorRef values, ReadOnlySpan<int> positions, int layerIndex) => inner.Update(keys, values, positions, layerIndex);
        public ITensor GetKeys(int layerIndex) => inner.GetKeys(layerIndex);
        public ITensor GetValues(int layerIndex) => inner.GetValues(layerIndex);
        public TensorRef GetKeysRef(int layerIndex) => inner.GetKeysRef(layerIndex);
        public TensorRef GetValuesRef(int layerIndex) => inner.GetValuesRef(layerIndex);
        public void Rollback(int length) => inner.Rollback(length);
        public void Dispose() => inner.Dispose();
    }

    /// <summary>An exclusive-storage KV that reports its disposal once (the admission test counts the live ones).</summary>
    private sealed class CountedKv(SimpleKvCache inner, Action onDispose) : IKvCache
    {
        private bool _disposed;
        public int CurrentLength => inner.CurrentLength;
        public int MaxLength => inner.MaxLength;
        public void Update(ITensor keys, ITensor values, ReadOnlySpan<int> positions, int layerIndex) => inner.Update(keys, values, positions, layerIndex);
        public void Update(TensorRef keys, TensorRef values, ReadOnlySpan<int> positions, int layerIndex) => inner.Update(keys, values, positions, layerIndex);
        public ITensor GetKeys(int layerIndex) => inner.GetKeys(layerIndex);
        public ITensor GetValues(int layerIndex) => inner.GetValues(layerIndex);
        public TensorRef GetKeysRef(int layerIndex) => inner.GetKeysRef(layerIndex);
        public TensorRef GetValuesRef(int layerIndex) => inner.GetValuesRef(layerIndex);
        public void Rollback(int length) => inner.Rollback(length);
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            inner.Dispose();
            onDispose();
        }
    }

    // ── adapter variants (#2111): a model served as "base + adapter" applies its adapter on every path, and leaves nothing a base request could reuse ──

    private sealed class StubAdapter : ILoraAdapter
    {
        public string Name => "stub";
        public int Rank => 1;
        public float Alpha => 1f;
        public IReadOnlyList<string> TargetModules => ["down_proj"];
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => null;
        public bool IsCompatible(ModelConfig baseConfig) => true;
        public IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>? EnumerateWeights() => [];   // enumerable (no sites): its content digest is defined (#2143 provenance)
        public void Dispose() { }
    }

    [Fact]
    public void DefaultAdapter_IsAppliedToEveryForward_OfBothGenerationPaths_AndNeverWithoutOne()
    {
        var (cached, plain, model) = Build();
        var adapter = new StubAdapter();
        cached.DefaultAdapter = adapter;

        cached.Generate(Prompt(30), Opts);
        Assert.NotEmpty(model.Adapters);
        Assert.All(model.Adapters, a => Assert.Same(adapter, a));

        model.Adapters.Clear();
        var streamed = cached.GenerateStreamingTokensAsync(Prompt(31), Opts).ToBlockingEnumerable().ToList();
        Assert.NotEmpty(streamed);
        Assert.NotEmpty(model.Adapters);
        Assert.All(model.Adapters, a => Assert.Same(adapter, a));

        // The control: the same model through a generator that was NOT given a default adapter carries none (so the assertions above can fail).
        model.Adapters.Clear();
        plain.Generate(Prompt(32), Opts);
        Assert.NotEmpty(model.Adapters);
        Assert.All(model.Adapters, Assert.Null);
    }

    [Fact]
    public async Task DefaultAdapter_IsAppliedToEveryForward_OfAGenerationSession()
    {
        // #2143: a session no longer refuses an adapter; every forward it makes (the prefill, then each decode step) carries it, and the model served with a default
        // adapter applies it to its sessions too, so a session can never answer from the base model.
        var (cached, plain, model) = Build();
        var adapter = new StubAdapter();
        cached.DefaultAdapter = adapter;
        var tag = new DotLLM.Engine.CacheProvenanceTag("m", "t", "p", "a", "k");

        await using (var session = cached.CreateSession(Opts, tag.WithLora(adapter)))   // #2143: the tag must cover the variant's adapter
        {
            Assert.Same(adapter, session.Adapter);
            await session.PrefillAsync(Run(5, 12));
            await session.GenerateUntilBoundaryAsync(new DotLLM.Engine.Samplers.StopConditions.MaxTokensStopCondition(3));
        }
        Assert.NotEmpty(model.Adapters);
        Assert.All(model.Adapters, a => Assert.Same(adapter, a));

        // An explicit session adapter on a generator with no default; the control session on the plain generator carries none.
        model.Adapters.Clear();
        await using (var session = plain.CreateSession(Opts, tag.WithLora(adapter), adapter: adapter))
        {
            await session.PrefillAsync(Run(5, 12));
            await session.GenerateUntilBoundaryAsync(new DotLLM.Engine.Samplers.StopConditions.MaxTokensStopCondition(3));
        }
        Assert.NotEmpty(model.Adapters);
        Assert.All(model.Adapters, a => Assert.Same(adapter, a));
        model.Adapters.Clear();
        await using (var session = plain.CreateSession(Opts, tag))
        {
            await session.PrefillAsync(Run(5, 12));
            await session.GenerateUntilBoundaryAsync(new DotLLM.Engine.Samplers.StopConditions.MaxTokensStopCondition(3));
        }
        Assert.All(model.Adapters, Assert.Null);
    }

    [Fact]
    public void AnAdapterRequest_FilesItsCheckpointsUnderItsOwnAdapter_SoABaseRequestNeverRestoresThem_AndTheBaseEntriesSurvive()
    {
        // #2143: the recurrent prefix cache is keyed on adapter identity. State computed WITH an adapter is not the base model's state for the same tokens, so it lives
        // in the adapter's own partition: a base request never restores it, another adapter never restores it, the same adapter does, and the adapter request
        // does not evict the base entry (it used to clear it).
        var (cached, _, model) = Build(snapshots: WithPolicy(DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent));
        int[] h = Run(1000, 150);
        var opts = HintedOpts with { SavePointPrefix = string.Join(",", h) };
        string Text(int from) => string.Join(",", [.. h, .. Run(from, 40), .. G]);
        var a = new StubAdapter();
        var b = new StubAdapter();

        cached.Generate(Text(2000), opts);                                                           // base files the 150-token save point
        Assert.True(cached.Generate(Text(3000), opts).Timings.CachedTokenCount > 0);                // control: base reuses it

        Assert.Equal(0, cached.Generate(Text(4000), opts, adapter: a).Timings.CachedTokenCount);    // an adapter request does not restore base state ...
        Assert.True(cached.Generate(Text(5000), opts, adapter: a).Timings.CachedTokenCount > 0);    // ... but reuses what the SAME adapter filed
        Assert.Equal(0, cached.Generate(Text(6000), opts, adapter: b).Timings.CachedTokenCount);    // another adapter does not restore a's state

        Assert.True(cached.Generate(Text(7000), opts).Timings.CachedTokenCount > 0);                // the base entry survived both adapters
        Assert.Equal(0, cached.Generate(Text(8000), opts, adapter: a).Timings.CachedTokenCount);    // and a's partition was dropped when b took the adapter slot
    }

    // ── #2143 review: a parked partition's single-slot entry must never outlive the storage it points into ──
    //
    // On shared KV storage (the CUDA Qwen3.5/3.6 hybrids: one model-owned slot behind every handle) a request in the OTHER partition writes its K/V
    // into the very rows the parked entry would restore. The fake's rows are not physically shared (each handle wraps its own buffer), so the
    // generated tokens cannot tell a wrong restore from a right one here: CachedTokenCount is the discriminating assertion.

    private static string Unrelated => string.Join(",", Enumerable.Range(40, 25));

    [Theory]
    [InlineData(true, 0)]     // shared storage: the adapter request overwrote the rows the base entry points into, so it must be gone
    [InlineData(false, PrefixLen)]   // the control: exclusive storage keeps the base entry across the adapter request (so the 0 above can fail)
    public void BaseEntry_AfterAnUnrelatedAdapterRequest_IsRestoredOnlyWhenItsStorageIsExclusive(bool sharedStorage, int expectedCached)
    {
        var (cached, plain, model) = Build(sharedStorage);
        Check(cached, plain, model, Prompt(30));                                       // base: snapshots its end
        cached.Generate(Unrelated, Opts, adapter: new StubAdapter());                  // an adapter request on an unrelated prompt

        Assert.Equal(expectedCached, Check(cached, plain, model, Prompt(31)).Timings.CachedTokenCount);
    }

    [Theory]
    [InlineData(true, 0)]
    [InlineData(false, PrefixLen)]
    public void AdapterEntry_AfterAnUnrelatedBaseRequest_IsRestoredOnlyWhenItsStorageIsExclusive(bool sharedStorage, int expectedCached)
    {
        // The reverse direction: the adapter's partition is parked while a base request writes the shared slot.
        var (cached, _, _) = Build(sharedStorage);
        var a = new StubAdapter();
        cached.Generate(Prompt(30), Opts, adapter: a);
        cached.Generate(Unrelated, Opts);

        Assert.Equal(expectedCached, cached.Generate(Prompt(31), Opts, adapter: a).Timings.CachedTokenCount);
    }

    [Theory]
    [InlineData(true, 0)]
    [InlineData(false, PrefixLen)]
    public async Task BaseEntry_AfterAGenerationSession_IsRestoredOnlyWhenItsStorageIsExclusive(bool sharedStorage, int expectedCached)
    {
        // A session allocates its KV from the same factory: on shared storage its prefill overwrites the entry's rows too (with or without an adapter).
        var (cached, plain, model) = Build(sharedStorage);
        Check(cached, plain, model, Prompt(30));
        await using (var session = cached.CreateSession(Opts, new DotLLM.Engine.CacheProvenanceTag("m", "t", "p", "a", "k")))
            await session.PrefillAsync(Run(40, 25));

        Assert.Equal(expectedCached, Check(cached, plain, model, Prompt(31)).Timings.CachedTokenCount);
    }

    [Fact]
    public void Agent_ProtectedEntry_OnSharedStorage_IsDropped_ByTheColdSideRequest()
    {
        // The agent policy runs a side request cold to protect the conversation's entry, but on shared storage the cold run writes the
        // very rows that entry would restore: the protection cannot hold there, and the next turn must re-prefill (the exclusive-storage
        // case reuses 199, Agent_ASideRequest_RunsCold_AndTheConversationsNextTurnStillHits).
        var (cached, plain, model) = Build(sharedStorage: true, snapshots: WithPolicy(DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent));
        Check(cached, plain, model, Conversation);
        Check(cached, plain, model, SideRequest);

        Assert.Equal(0, Check(cached, plain, model, [.. Conversation, .. Run(3000, 30)]).Timings.CachedTokenCount);
    }

    [Fact]
    public void Tiered_AdapterEntries_NeverMatchAcrossPartitions_AndShareTheBaseEntriesBudget()
    {
        // #2143 review: the tiered cache is ONE cache whose entries carry their partition. Isolation: the same tokens never match across partitions.
        // One budget: the adapter's entry counts against the same MaxEntries as the base ones (two caches used to double it).
        var (cached, plain, model) = Build(snapshots: new() { MaxEntries = 2, HostBudgetBytes = 100000 });
        var a = new StubAdapter();

        Check(cached, plain, model, Prompt(30));                                                       // base files the 20-token prefix
        Assert.Equal(0, cached.Generate(Prompt(31), Opts, adapter: a).Timings.CachedTokenCount);      // a: base's entry is not a's
        Assert.Equal(PrefixLen, cached.Generate(Prompt(32), Opts, adapter: a).Timings.CachedTokenCount);   // a reuses its own
        Assert.Equal(PrefixLen, Check(cached, plain, model, Prompt(33)).Timings.CachedTokenCount);     // base's survived a
        Assert.Equal(2, cached.RecurrentPrefixStatistics.Entries);

        Check(cached, plain, model, Unrelated);                                                        // a third entry: the LRU one (a's) goes
        Assert.Equal(2, cached.RecurrentPrefixStatistics.Entries);
        Assert.Equal(0, cached.Generate(Prompt(34), Opts, adapter: a).Timings.CachedTokenCount);
    }

    [Fact]
    public void AnAdapterTheRegistryReleased_LosesItsPartition_AtTheNextRequest()
    {
        // #2143: when the registry disposes an adapter (its last lease released) the generator is told (LoraAdapterLifetime) and drops that adapter's
        // partition under its gate at the next request, so a released adapter's checkpoints do not hold host / device memory until evicted.
        var (cached, plain, model) = Build(snapshots: new() { MaxEntries = 4, HostBudgetBytes = 100000 });
        var a = new StubAdapter();
        Check(cached, plain, model, Prompt(30));                                   // base entry
        cached.Generate(Unrelated, Opts, adapter: a);                              // a's entry
        Assert.Equal(2, cached.RecurrentPrefixStatistics.Entries);

        LoraAdapterLifetime.NotifyReleased(a);                                      // what LoraAdapterRegistry does before it disposes a
        Assert.Equal(PrefixLen, Check(cached, plain, model, Prompt(31)).Timings.CachedTokenCount);   // the base entry is untouched ...
        Assert.Equal(1, cached.RecurrentPrefixStatistics.Entries);                 // ... and a's is gone
    }

    [Theory]
    [InlineData(1, 0)]           // room for one KV: the parked base entry yields its KV to the adapter request, which then runs (it used to be refused)
    [InlineData(2, PrefixLen)]   // the control: with room for both, the parked base entry is kept and restored afterwards
    public void SingleSlot_ParkedEntry_YieldsItsKv_WhenTheActiveRequestsAllocationIsRefused(int kvsThatFit, int expectedBaseCached)
    {
        // #2143 review: the parked partition's entry is a second resident KV that nothing admitted. It must yield to the active request rather than make it fail.
        int live = 0;
        Func<ModelConfig, int, IKvCache> kv = (cfg, size) =>
        {
            if (live >= kvsThatFit) throw new DeviceMemoryAdmissionException($"only {kvsThatFit} KV cache(s) fit");
            live++;
            return new CountedKv(new SimpleKvCache(KvGeometry.FromConfig(cfg), size), () => live--);
        };
        var cached = new TextGenerator(new HistoryModel(), new CsvTokenizer(), kv, recurrentPrefixCache: true);
        cached.Generate(Prompt(30), Opts);                                                             // the base entry keeps its KV

        var withAdapter = cached.Generate(Unrelated, Opts, adapter: new StubAdapter());
        Assert.NotEmpty(withAdapter.GeneratedTokenIds);
        Assert.Equal(expectedBaseCached, cached.Generate(Prompt(31), Opts).Timings.CachedTokenCount);
    }

    [Theory]
    [InlineData(false, 0)]           // the growth fits only with one KV live: the parked base entry yields, the adapter request still resumes its entry
    [InlineData(true, PrefixLen)]    // the control: the growth fits beside the parked entry, which is kept and restored afterwards
    public void SingleSlot_ParkedEntry_YieldsItsKv_WhenTheActiveEntrysGrowthIsRefused(bool growthFitsBesideTheParkedEntry, int expectedBaseCached)
    {
        // #2143 review: the same yield as above for a refused GROWTH (EnsureRecurrentPrefixKvCapacity) of the active partition's resumed entry.
        int live = 0;
        Func<ModelConfig, int, IKvCache> kv = (cfg, size) =>
        {
            live++;
            return new GrowableCountedKv(new SimpleKvCache(KvGeometry.FromConfig(cfg), size), () => live--,
                () => growthFitsBesideTheParkedEntry || live <= 1);
        };
        var cached = new TextGenerator(new HistoryModel(), new CsvTokenizer(), kv, recurrentPrefixCache: true);
        var adapter = new StubAdapter();
        cached.Generate(Prompt(30), Opts);                                                             // the base entry
        var first = cached.Generate(Unrelated, Opts, adapter: adapter);                               // the adapter entry; the base entry is parked
        Assert.Equal(2, live);

        // The adapter conversation continues with a reply long enough that its entry's KV must grow.
        string next = string.Join(",", Unrelated.Split(',').Concat(first.GeneratedTokenIds.Select(t => t.ToString(System.Globalization.CultureInfo.InvariantCulture))).Append("7"));
        var resumed = cached.Generate(next, Opts with { MaxTokens = 6000 }, adapter: adapter);
        Assert.True(resumed.Timings.CachedTokenCount > 0, "the adapter request must resume its own entry (the growth must not be given up)");
        Assert.Equal(expectedBaseCached, cached.Generate(Prompt(31), Opts).Timings.CachedTokenCount);
    }

    /// <summary><see cref="CountedKv"/> whose growth is admitted by <c>fits</c> (a stand-in for free device memory).</summary>
    private sealed class GrowableCountedKv(SimpleKvCache inner, Action onDispose, Func<bool> fits) : IKvCache
    {
        private bool _disposed;
        public int CurrentLength => inner.CurrentLength;
        public int MaxLength => inner.MaxLength;
        public bool TryGrowTo(int maxLength) => maxLength <= inner.MaxLength || (fits() && inner.TryGrowTo(maxLength));
        public void Update(ITensor keys, ITensor values, ReadOnlySpan<int> positions, int layerIndex) => inner.Update(keys, values, positions, layerIndex);
        public void Update(TensorRef keys, TensorRef values, ReadOnlySpan<int> positions, int layerIndex) => inner.Update(keys, values, positions, layerIndex);
        public ITensor GetKeys(int layerIndex) => inner.GetKeys(layerIndex);
        public ITensor GetValues(int layerIndex) => inner.GetValues(layerIndex);
        public TensorRef GetKeysRef(int layerIndex) => inner.GetKeysRef(layerIndex);
        public TensorRef GetValuesRef(int layerIndex) => inner.GetValuesRef(layerIndex);
        public void Rollback(int length) => inner.Rollback(length);
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            inner.Dispose();
            onDispose();
        }
    }

    [Fact]
    public void WithoutAnAdapter_TheSameSavePointRequest_DoesLeaveACheckpoint_SoTheAdapterTestAboveCanFail()
    {
        // The control for the test above: the identical scenario with no adapter DOES reuse the save point (150 tokens), so "0 cached" there
        // is the adapter guard at work and not an artefact of the fixture.
        var (cached, _, model) = Build(snapshots: WithPolicy(DotLLM.Engine.PromptCache.PrefixCachePolicy.Agent));
        int[] h = Run(1000, 150);
        var opts = HintedOpts with { SavePointPrefix = string.Join(",", h) };

        cached.Generate(string.Join(",", [.. h, .. Run(2000, 40), .. G]), opts);
        var branch = cached.Generate(string.Join(",", [.. h, .. Run(3000, 40), .. G]), opts);

        Assert.True(branch.Timings.CachedTokenCount > 0);
    }

    [Fact]
    public void DefaultAdapter_RefusesADifferentAdapter_AndAcceptsItsOwn_OnBothGenerationPaths()
    {
        // A request that raced a model swap can arrive carrying an adapter resolved against ANOTHER model: it must never replace or stack on the variant's own.
        var (cached, _, model) = Build();
        var own = new StubAdapter();
        cached.DefaultAdapter = own;

        Assert.Throws<InvalidOperationException>(() => cached.Generate(Prompt(30), Opts, adapter: new StubAdapter()));
        Assert.Throws<InvalidOperationException>(() => cached.GenerateStreamingTokensAsync(Prompt(30), Opts, adapter: new StubAdapter()).ToBlockingEnumerable().ToList());
        Assert.Empty(model.Adapters);                                              // nothing was forwarded

        cached.Generate(Prompt(31), Opts, adapter: own);                          // the same instance is fine
        Assert.All(model.Adapters, a => Assert.Same(own, a));
    }

    private static (TextGenerator Gen, HistoryModel Model, DotLLM.Engine.PromptCache.PrefixCache Cache) BuildDense()
    {
        var model = new HistoryModel { Recurrent = false };
        var cache = new DotLLM.Engine.PromptCache.PrefixCache(4, DotLLM.Engine.PromptCache.PrefixCachePolicy.Lru);
        Func<ModelConfig, int, IKvCache> kv = (cfg, size) => new SimpleKvCache(KvGeometry.FromConfig(cfg), size);
        return (new TextGenerator(model, new CsvTokenizer(), kv, cache), model, cache);
    }

    [Fact]
    public void DensePrefixCache_AnAdapterRequest_NeverLooksUp_AndNeverStores()
    {
        // The dense caches are keyed by tokens only: KV computed under an adapter must not be served to a request without it, nor base KV to one with it.
        var (gen, _, cache) = BuildDense();
        using var _c = cache;
        gen.Generate(Prompt(30), Opts);
        Assert.True(gen.Generate(Prompt(31), Opts).Timings.CachedTokenCount > 0);   // control: without an adapter the shared prefix IS reused

        var withAdapter = gen.Generate(Prompt(32), Opts, adapter: new StubAdapter());
        Assert.Equal(0, withAdapter.Timings.CachedTokenCount);                      // no lookup

        var (gen2, _, cache2) = BuildDense();
        using var _c2 = cache2;
        gen2.Generate(Prompt(30), Opts, adapter: new StubAdapter());                // an adapter request ...
        Assert.Equal(0, gen2.Generate(Prompt(31), Opts).Timings.CachedTokenCount);  // ... leaves nothing a base request could reuse
    }

    [Fact]
    public void BackendPerplexityModel_ForwardsItsAdapter_AndWithoutOneForwardsNone()
    {
        var model = new HistoryModel();
        var adapter = new StubAdapter();
        int[] tokens = [2, 3, 4], positions = [0, 1, 2];

        using (new DotLLM.Models.Evaluation.BackendPerplexityModel(model, -1, true, null, adapter).Forward(tokens, positions)) { }
        Assert.Same(adapter, Assert.Single(model.Adapters));

        model.Adapters.Clear();
        using (new DotLLM.Models.Evaluation.BackendPerplexityModel(model, -1, true).Forward(tokens, positions)) { }
        Assert.Empty(model.Adapters);                                              // the control: no adapter given, none forwarded
        Assert.False(DotLLM.Server.ServerStartup.ModelAppliesRuntimeAdapters(model));   // a model outside the capability list is refused by perplexity --lora
    }

    private sealed class CsvTokenizer : ITokenizer
    {
        public int VocabSize => Vocab;
        public int BosTokenId => 1;
        public int EosTokenId => Vocab - 1;
        public int[] Encode(string text)
            => text.Split(',', StringSplitOptions.RemoveEmptyEntries).Select(x => int.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        public string Decode(ReadOnlySpan<int> tokenIds) => string.Join(",", tokenIds.ToArray());
        public string Decode(ReadOnlySpan<int> tokenIds, bool stripBosSpace) => Decode(tokenIds);
        public string DecodeToken(int tokenId) => tokenId.ToString(CultureInfo.InvariantCulture);
        public int CountTokens(string text) => Encode(text).Length;
    }

    /// <summary>
    /// A recurrent model: state S = (S * 31 + token + 1) mod 9973 after every token; the next-token logits are one-hot on
    /// S mod (Vocab - 1) (never EOS). Supports checkpoint/restore like the GDN hybrids.
    /// </summary>
    private sealed class HistoryModel : IModel, IRecurrentPrefixSnapshotProvider
    {
        private int _state;

        /// <summary>Token count of every Forward call, in order.</summary>
        public List<int> Calls { get; } = [];

        /// <summary>When set, the next Forward throws (and clears the flag), like an OOM mid-request.</summary>
        public bool FailNextForward { get; set; }

        /// <summary>When set, the next prefix-snapshot restore is refused by the device-memory admission (and clears the flag).</summary>
        public bool RefuseNextRestore { get; set; }

        /// <summary>Forwards whose KV cache length differed from their first position (a stale or un-rolled-back KV).</summary>
        public List<string> KvLengthMismatches { get; } = [];

        public ModelConfig Config => new()
        {
            VocabSize = Vocab, NumLayers = 1, NumAttentionHeads = NumKvHeads, NumKvHeads = NumKvHeads,
            HiddenSize = HiddenSize, IntermediateSize = HiddenSize * 4, HeadDim = HeadDim,
            MaxSequenceLength = MaxSeqLen, Architecture = DotLLM.Core.Configuration.Architecture.Llama,
        };

        public long ComputeMemoryBytes => 0;
        public void Dispose() { }

        /// <summary>False makes the fake a dense (KV-only) model, for the dense prefix-cache tests.</summary>
        public bool Recurrent { get; set; } = true;
        public bool RequiresPerSequenceState => Recurrent;
        public bool SupportsRuntimeLora => true;   // #2108: the fake applies (records) adapters
        public void ResetSequenceState() => _state = 0;
        public bool SupportsRecurrentStateCheckpoint => true;
        public object? CheckpointRecurrentState() => _state;
        public void RestoreRecurrentState(object? checkpoint) { if (checkpoint is int s) _state = s; }

        /// <summary>What one checkpoint reports it holds (issue #1286's byte budget reads it at generator construction).</summary>
        public long CheckpointBytes { get; set; } = 4;
        public long RecurrentStateCheckpointBytes => CheckpointBytes;

        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d) => Core(t, p, d, null);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv) => Core(t, p, d, kv);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, bool last) => Core(t, p, d, kv);
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? a) { Adapters.Add(a); return Core(t, p, d, kv); }
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? a, IMtpState? m) { Adapters.Add(a); return Core(t, p, d, kv); }
        public ITensor Forward(ReadOnlySpan<int> t, ReadOnlySpan<int> p, int d, IKvCache? kv, ILoraAdapter? a, IMtpState? m, bool last) { Adapters.Add(a); return Core(t, p, d, kv); }

        /// <summary>The adapter each adapter-carrying Forward received (null = none), in order.</summary>
        public List<ILoraAdapter?> Adapters { get; } = [];

        public string PrefixSnapshotIdentity => "history-model-fixed-config";
        public bool SupportsPrefixSnapshotStorage(RecurrentPrefixSnapshotStorage storage) => storage == RecurrentPrefixSnapshotStorage.Host;
        public long EstimatePrefixSnapshotBytes(IKvCache kvCache, int prefixLength) => 4 + prefixLength * 4L * 8;
        public IRecurrentPrefixSnapshot CapturePrefixSnapshot(IKvCache kvCache, int prefixLength, RecurrentPrefixSnapshotStorage storage)
        {
            var copy = new SimpleKvCache(1, 1, 4, prefixLength);
            var keys = kvCache.GetKeysRef(0); var values = kvCache.GetValuesRef(0);
            copy.Update(new TensorRef(prefixLength, 4, DType.Float32, -1, keys.DataPointer),
                new TensorRef(prefixLength, 4, DType.Float32, -1, values.DataPointer), Enumerable.Range(0, prefixLength).ToArray(), 0);
            return new PrefixSnapshot(copy, _state, prefixLength, PrefixSnapshotIdentity);
        }
        public IRecurrentPrefixSnapshot TransferPrefixSnapshot(IRecurrentPrefixSnapshot source, RecurrentPrefixSnapshotStorage storage) => throw new NotSupportedException();
        public void RestorePrefixSnapshot(IRecurrentPrefixSnapshot snapshot, IKvCache kvCache)
        {
            if (RefuseNextRestore)
            {
                RefuseNextRestore = false;
                throw new DeviceMemoryAdmissionException("injected restore refusal");
            }
            var snap = (PrefixSnapshot)snapshot;
            kvCache.Rollback(0);
            kvCache.Update(snap.Kv.GetKeysRef(0), snap.Kv.GetValuesRef(0), Enumerable.Range(0, snap.PrefixLength).ToArray(), 0);
            _state = snap.State;
        }
        private sealed class PrefixSnapshot(SimpleKvCache kv, int state, int length, string identity) : IRecurrentPrefixSnapshot
        {
            public SimpleKvCache Kv => kv;
            public int State => state;
            public int PrefixLength => length;
            public long ByteCount => 4 + length * 4L * 8;
            public string Identity => identity;
            public RecurrentPrefixSnapshotStorage Storage => RecurrentPrefixSnapshotStorage.Host;
            public void Dispose() => kv.Dispose();
        }
        private unsafe ITensor Core(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        {
            int seqLen = tokenIds.Length;
            if (FailNextForward)
            {
                FailNextForward = false;
                throw new InvalidOperationException("injected forward failure");
            }
            Calls.Add(seqLen);
            if (kvCache is not null && kvCache.CurrentLength != positions[0])
                KvLengthMismatches.Add($"kv length {kvCache.CurrentLength} but forward starts at position {positions[0]}");

            // Each KV row's first key element is its token (+1), and the logits also depend on a digest of every row the KV holds,
            // as attention would: a resume whose KV rows belong to another history (stale rows past a divergence) changes tokens.
            int kvDigest = 0;
            if (kvCache is not null)
            {
                int kvStride = NumKvHeads * HeadDim;
                nuint bytes = (nuint)(seqLen * kvStride * sizeof(float));
                nint kPtr = (nint)NativeMemory.AlignedAlloc(bytes, 64);
                nint vPtr = (nint)NativeMemory.AlignedAlloc(bytes, 64);
                NativeMemory.Clear((void*)kPtr, bytes);
                NativeMemory.Clear((void*)vPtr, bytes);
                for (int r = 0; r < seqLen; r++)
                    ((float*)kPtr)[(long)r * kvStride] = tokenIds[r] + 1;
                kvCache.Update(new TensorRef(seqLen, kvStride, DType.Float32, -1, kPtr),
                               new TensorRef(seqLen, kvStride, DType.Float32, -1, vPtr), positions, 0);
                NativeMemory.AlignedFree((void*)kPtr);
                NativeMemory.AlignedFree((void*)vPtr);

                var keys = kvCache.GetKeysRef(0);
                for (int i = 0; i < kvCache.CurrentLength; i++)
                    kvDigest = (kvDigest * 7 + (int)((float*)keys.DataPointer)[(long)i * kvStride]) % 9973;
            }

            nint ptr = (nint)NativeMemory.AlignedAlloc((nuint)((long)seqLen * Vocab * sizeof(float)), 64);
            float* dst = (float*)ptr;
            for (int r = 0; r < seqLen; r++)
            {
                _state = (_state * 31 + tokenIds[r] + 1) % 9973;
                var row = new Span<float>(dst + (long)r * Vocab, Vocab);
                row.Fill(-10f);
                row[(_state + kvDigest) % (Vocab - 1)] = 10f;
            }

            return new UnmanagedTensor(new TensorShape(seqLen, Vocab), DType.Float32, deviceId, ptr);
        }
    }
}
