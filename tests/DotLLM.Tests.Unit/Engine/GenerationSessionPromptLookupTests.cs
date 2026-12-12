using System.Globalization;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Constraints;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Sampling;
using DotLLM.Core.Tensors;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Tokenizers;
using Xunit;
using static DotLLM.Tests.Unit.Engine.GenerationSessionFixture;
using TinyQwen = DotLLM.Tests.Unit.Engine.PrefixCacheFailedRequestTests.TinyQwen;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// #2317: prompt-lookup speculation inside <see cref="GenerationSession.GenerateUntilBoundaryAsync"/>. Every arm compares against a plain greedy session
/// running the same script (token for token, position, KV length, pending logits), and requires that speculation really ran (drafted / accepted counters),
/// so an inert path cannot pass. The model is the tiny CPU Qwen3 fixture: its greedy output is full of short repeats, which is what lookup feeds on.
/// </summary>
public sealed class GenerationSessionPromptLookupTests : IClassFixture<TinyQwen>
{
    private readonly TinyQwen _tiny;
    public GenerationSessionPromptLookupTests(TinyQwen tiny) => _tiny = tiny;

    private static readonly int[] Prompt = [5, 11, 23, 7, 5, 11, 23, 7, 5, 11, 23, 7];
    private static readonly int[] Observation = [9, 14, 9, 14, 9, 14, 9, 14];

    private static IKvCache Kv(ModelConfig cfg, int size) => new SimpleKvCache(KvGeometry.FromConfig(cfg, false), size);

    private TextGenerator Gen(IModel? model = null, PromptLookupOptions? inherited = null)
        => new(model ?? _tiny.Model, new Ids(), Kv, promptLookup: inherited);

    private static PromptLookupOptions Lookup(int draft = 4, int ngram = 3) => PromptLookupOptions.Create(draft, ngram);

    /// <summary>Everything observable at a pause that speculation must leave exactly as plain decoding does.</summary>
    private sealed record Pause(int[] Tokens, FinishReason Finish, int Position, int KvLength, float[] Logits);

    private static async Task<Pause> Segment(GenerationSession s, IStopCondition stop)
    {
        var r = await s.GenerateUntilBoundaryAsync(stop);
        var logits = new float[s.VocabSize];
        s.CopyNextLogits(logits);
        return new Pause(r.TokenIds.ToArray(), r.FinishReason, s.CurrentPosition, s.KvLength, logits);
    }

    private static void AssertSamePause(Pause plain, Pause spec, string what)
    {
        Assert.Equal(plain.Tokens, spec.Tokens);
        Assert.Equal(plain.Finish, spec.Finish);
        Assert.Equal(plain.Position, spec.Position);
        Assert.Equal(plain.KvLength, spec.KvLength);
        Assert.Equal(spec.Position, spec.KvLength);
        float max = 0, scale = 1;
        for (int i = 0; i < plain.Logits.Length; i++)
        {
            max = Math.Max(max, Math.Abs(plain.Logits[i] - spec.Logits[i]));
            scale = Math.Max(scale, Math.Abs(plain.Logits[i]));
        }
        // A multi-row verify forward and a one-row decode forward sum in different orders: ULP-level drift, never a wrong row (which differs by O(scale)).
        Assert.True(max <= 2e-3f * scale, $"{what}: the pending logits differ from plain decoding by {max:E3} (scale {scale:F2})");
    }

    /// <summary>The multi-turn script every arm runs: prefill, segment, observation, segment, rollback to the middle, segment.</summary>
    private static async Task<List<Pause>> Script(GenerationSession s, int firstSegment = 30, int secondSegment = 24, int thirdSegment = 17)
    {
        var pauses = new List<Pause>();
        await s.PrefillAsync(Prompt);
        pauses.Add(await Segment(s, new StopAfter(firstSegment)));
        await s.AppendObservationTokensAsync(Observation);
        pauses.Add(await Segment(s, new StopAfter(secondSegment)));
        s.RollbackTo(Prompt.Length + 6);
        pauses.Add(await Segment(s, new StopAfter(thirdSegment)));
        return pauses;
    }

    [Theory]
    [InlineData(1, 2)]
    [InlineData(3, 3)]
    [InlineData(4, 3)]
    [InlineData(8, 6)]
    public async Task LookupSession_MatchesPlainGreedy_TokenForToken_AcrossObservationAndRollback(int draftTokens, int maxNgram)
    {
        var gen = Gen();
        await using var plain = gen.CreateSession(Greedy(200), Tag());
        var expected = await Script(plain);

        await using var spec = gen.CreateSession(Greedy(200), Tag(), promptLookup: Lookup(draftTokens, maxNgram));
        Assert.NotNull(spec.PromptLookup);
        var actual = await Script(spec);

        for (int i = 0; i < expected.Count; i++) AssertSamePause(expected[i], actual[i], $"segment {i}");
        // Control: the speculative path must have run, and must have accepted real drafts, or the equalities above prove nothing.
        Assert.True(spec.LookupRounds > 0, "no speculative round ran");
        Assert.True(spec.LookupDraftedTokens > 0, "nothing was drafted");
        Assert.True(spec.LookupAcceptedTokens > 0, "no draft was ever accepted: the acceptance path is untested");
        Assert.True(spec.LookupAcceptedTokens < spec.LookupDraftedTokens, "every draft was accepted: the rejection path is untested");
        Assert.Equal(0, plain.LookupRounds);
    }

    /// <summary>Each stop kind ending a segment at every offset (inside an accepted run, on a draft, on the first token): the pause is plain decoding's.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(5)]
    [InlineData(9)]
    [InlineData(14)]
    [InlineData(23)]
    public async Task StopInclude_EndingInsideAnAcceptedRun_PausesExactlyWherePlainDecodingDoes(int n)
    {
        var gen = Gen();
        await using var plain = gen.CreateSession(Greedy(200), Tag());
        await plain.PrefillAsync(Prompt);
        var expected = await Segment(plain, new StopAfter(n));

        await using var spec = gen.CreateSession(Greedy(200), Tag(), promptLookup: Lookup());
        await spec.PrefillAsync(Prompt);
        var actual = await Segment(spec, new StopAfter(n));
        AssertSamePause(expected, actual, $"StopAfter({n})");
        Assert.Equal(n, actual.Tokens.Length);

        // and the session resumes cleanly from that pause
        var more = await Segment(spec, new StopAfter(11));
        var moreExpected = await Segment(plain, new StopAfter(11));
        AssertSamePause(moreExpected, more, "resumed");
    }

    private sealed class StopOnToken(int token) : IStopCondition
    {
        public StopResult ShouldStop(int tokenId, IReadOnlyList<int> generatedTokens, string decodedText)
            => tokenId == token ? StopResult.Stop : StopResult.Continue;
    }

    /// <summary>An EOS-like stop token is dropped (not committed) even when it sat inside an accepted draft run; the logits that predicted it stay pending.</summary>
    [Fact]
    public async Task StopToken_InsideADraftRun_IsNotCommitted_AndItsLogitsStayPending()
    {
        var gen = Gen();
        // Find a token of the plain continuation whose first occurrence lies deep in the run.
        await using var probe = gen.CreateSession(Greedy(200), Tag());
        await probe.PrefillAsync(Prompt);
        int[] run = (await Segment(probe, new StopAfter(40))).Tokens;
        int stopIndex = Enumerable.Range(8, 25).First(i => Array.IndexOf(run, run[i]) == i);

        await using var plain = gen.CreateSession(Greedy(200), Tag());
        await plain.PrefillAsync(Prompt);
        var expected = await Segment(plain, new StopOnToken(run[stopIndex]));
        Assert.Equal(stopIndex, expected.Tokens.Length);
        Assert.Equal(FinishReason.Stop, expected.Finish);

        await using var spec = gen.CreateSession(Greedy(200), Tag(), promptLookup: Lookup(8, 3));
        await spec.PrefillAsync(Prompt);
        var actual = await Segment(spec, new StopOnToken(run[stopIndex]));
        AssertSamePause(expected, actual, "stop token");
        Assert.True(spec.LookupAcceptedTokens > 0, "no draft was accepted before the stop");
    }

    /// <summary>MaxTokens cuts a round short: drafts are capped to what the segment may still emit, and the pause is plain decoding's.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(7)]
    [InlineData(10)]
    public async Task MaxTokens_CapsTheDraftsOfARound(int max)
    {
        var gen = Gen();
        await using var plain = gen.CreateSession(Greedy(max), Tag());
        await plain.PrefillAsync(Prompt);
        var expected = await Segment(plain, new StopAfter(1000));

        await using var spec = gen.CreateSession(Greedy(max), Tag(), promptLookup: Lookup(8, 3));
        await spec.PrefillAsync(Prompt);
        var actual = await Segment(spec, new StopAfter(1000));
        AssertSamePause(expected, actual, $"MaxTokens {max}");
        Assert.Equal(max, actual.Tokens.Length);
    }

    // ── observations seed the index ──────────────────────────────────────────────────────────────────────────────────────────────────────

    private static readonly int[] Periodic = [20, 21, 22, 20, 21, 22, 20, 21];

    /// <summary>Tokens injected by AppendObservationTokensAsync after the index exists are draftable at once (the index mirrors the whole committed history, not only sampled tokens).</summary>
    [Fact]
    public async Task ObservationTokens_AppendedAfterAnEarlierRound_SeedTheIndex()
    {
        await using var s = Gen().CreateSession(Greedy(200), Tag(), promptLookup: Lookup());
        await s.PrefillAsync(new[] { 1, 2, 3, 4, 6, 8, 10, 12 });
        await s.GenerateUntilBoundaryAsync(new StopAfter(3));   // builds the index
        await s.AppendObservationTokensAsync(Periodic);
        Assert.Equal([22, 20, 21, 22], s.PeekLookupDraftsForTest(4));
    }

    /// <summary>The same history reached by prefill, by observation and by sampling gives the same drafts, and a lookup session over it still equals plain decoding.</summary>
    [Fact]
    public async Task ObservedHistory_DraftsLikePrefilledHistory_AndMatchesPlainGreedy()
    {
        var gen = Gen();
        int[] head = [1, 2, 3, 4, 6, 8, 10, 12];

        await using var plain = gen.CreateSession(Greedy(200), Tag());
        await plain.PrefillAsync(head);
        var first = await plain.GenerateUntilBoundaryAsync(new StopAfter(3));
        await plain.AppendObservationTokensAsync(Periodic);
        var expected = await Segment(plain, new StopAfter(30));

        await using var observed = gen.CreateSession(Greedy(200), Tag(), promptLookup: Lookup());
        await observed.PrefillAsync(head);
        await observed.GenerateUntilBoundaryAsync(new StopAfter(3));
        await observed.AppendObservationTokensAsync(Periodic);
        int[] drafts = observed.PeekLookupDraftsForTest(4);
        var actual = await Segment(observed, new StopAfter(30));
        AssertSamePause(expected, actual, "after the observation");

        await using var prefilled = gen.CreateSession(Greedy(200), Tag(), promptLookup: Lookup());
        await prefilled.PrefillAsync(head.Concat(first.TokenIds.ToArray()).Concat(Periodic).ToArray());
        Assert.Equal(drafts, prefilled.PeekLookupDraftsForTest(4));
    }

    /// <summary>A rollback drops the index with the history it mirrored: after it the drafts come from the history that is there now, never from the discarded tokens.</summary>
    [Fact]
    public async Task Rollback_DropsTheIndex_SoDraftsNeverComeFromDiscardedTokens()
    {
        await using var s = Gen().CreateSession(Greedy(200), Tag(), promptLookup: Lookup());
        await s.PrefillAsync(new[] { 1, 2, 3, 4, 6, 8, 10, 12 });
        await s.GenerateUntilBoundaryAsync(new StopAfter(6));   // builds the index over 14 tokens
        s.RollbackTo(10);
        await s.AppendObservationTokensAsync(new[] { 20, 21, 30, 31, 32, 33, 34, 20, 21 });   // history is 19 tokens, 9 new: the repeated pair opens it
        Assert.Equal([30, 31, 32, 33], s.PeekLookupDraftsForTest(4));
    }

    // ── the constraint is never run ahead of acceptance ──────────────────────────────────────────────────────────────────────────────────

    /// <summary>
    /// A constraint whose allowed set depends on its whole history and which throws on a disallowed Advance: a speculative Advance (over a draft
    /// that is later rejected) either throws or leaves a wrong state, and the Advance log proves what it was fed.
    /// </summary>
    private sealed class ModConstraint(int vocab) : IDecodingConstraint
    {
        private int _state;
        public List<int> Log { get; } = [];
        public List<int> MaskedRows { get; } = [];

        private bool Allowed(int token) => (token * 3 + _state) % 5 != 0;

        public void Advance(int tokenId)
        {
            if (!Allowed(tokenId)) throw new InvalidOperationException($"token {tokenId} is not allowed in state {_state}");
            Log.Add(tokenId);
            _state = (_state * 7 + tokenId + 1) % 97;
        }

        public TokenMask GetAllowedTokens()
        {
            var mask = new TokenMask(vocab);
            for (int t = 0; t < vocab; t++) if (Allowed(t)) mask.Allow(t);
            return mask;
        }

        public bool IsComplete() => false;
        public IDecodingConstraint Clone() => new ModConstraint(vocab) { _state = _state };
        public void Reset() { _state = 0; }
    }

    [Theory]
    [InlineData(3, 2)]
    [InlineData(4, 3)]
    [InlineData(8, 4)]
    public async Task Constraint_IsAdvancedOnlyOverAcceptedTokens_AndLookupMatchesConstrainedPlainDecoding(int draftTokens, int maxNgram)
    {
        var gen = Gen();
        var plainConstraint = new ModConstraint(TinyQwen.Vocab);
        await using var plain = gen.CreateSession(Greedy(200), Tag());
        await plain.PrefillAsync(Prompt);
        plain.SetConstraint(plainConstraint);
        var expected = new List<Pause> { await Segment(plain, new StopAfter(30)), await Segment(plain, new StopAfter(25)) };

        var specConstraint = new ModConstraint(TinyQwen.Vocab);
        await using var spec = gen.CreateSession(Greedy(200), Tag(), promptLookup: Lookup(draftTokens, maxNgram));
        await spec.PrefillAsync(Prompt);
        spec.SetConstraint(specConstraint);
        var actual = new List<Pause> { await Segment(spec, new StopAfter(30)), await Segment(spec, new StopAfter(25)) };

        for (int i = 0; i < expected.Count; i++) AssertSamePause(expected[i], actual[i], $"constrained segment {i}");
        int[] committed = [.. actual[0].Tokens, .. actual[1].Tokens];
        Assert.Equal(committed, specConstraint.Log);          // exactly the committed tokens, once each, in order: never a rejected draft
        Assert.Equal(plainConstraint.Log, specConstraint.Log);
        Assert.True(spec.LookupAcceptedTokens > 0, "no draft was accepted under the constraint");
        Assert.True(spec.LookupAcceptedTokens < spec.LookupDraftedTokens, "no draft was rejected under the constraint: the mask path is untested");
    }

    // ── fall back / fail closed ──────────────────────────────────────────────────────────────────────────────────────────────────────────

    /// <summary>Forwards to the real model, with the capabilities and row behaviour a test dials in.</summary>
    private sealed class Dial(IModel inner, bool recurrent = false, int rowLimit = int.MaxValue, bool returnLastRowOnly = false, bool adapterVerify = true) : IModel
    {
        public ModelConfig Config => inner.Config;
        public long ComputeMemoryBytes => 0;
        public bool RequiresPerSequenceState => recurrent;
        public bool SupportsRuntimeLora => true;
        public bool SupportsSpeculativeVerifyWithAdapter => adapterVerify;
        public int MaxAllRowLogitsLength => rowLimit;
        public bool TrySetAllRowLogitsLimit(int maxSeqLen) => rowLimit >= maxSeqLen;
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId) => Shrink(inner.Forward(tokenIds, positions, deviceId));
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
            => Shrink(inner.Forward(tokenIds, positions, deviceId, kvCache));
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
            => Shrink(inner.Forward(tokenIds, positions, deviceId, kvCache, adapter));
        public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter,
            IMtpState? mtpState, bool lastTokenLogitsOnly)
            => Shrink(inner.Forward(tokenIds, positions, deviceId, kvCache, adapter, mtpState, lastTokenLogitsOnly: false));

        public void ResetSequenceState() { }

        // A backend that claims every row but hands back only the last one.
        private unsafe ITensor Shrink(ITensor full)
        {
            if (!returnLastRowOnly || full.Shape[0] == 1) return full;
            int vocab = full.Shape[1];
            var last = UnmanagedTensor.Allocate(new TensorShape(1, vocab), DType.Float32);
            new ReadOnlySpan<float>((float*)full.DataPointer + (long)(full.Shape[0] - 1) * vocab, vocab).CopyTo(new Span<float>((float*)last.DataPointer, vocab));
            full.Dispose();
            return last;
        }

        public void Dispose() { }
    }

    [Fact]
    public async Task TemperatureAboveZero_DecodesSingleToken_ExplicitOrInherited()
    {
        var sampled = new InferenceOptions { Temperature = 0.8f, Seed = 7, MaxTokens = 20, IgnoreEos = true };

        await using var explicitly = Gen().CreateSession(sampled, Tag(), promptLookup: Lookup());
        Assert.Null(explicitly.PromptLookup);
        await explicitly.PrefillAsync(Prompt);
        await explicitly.GenerateUntilBoundaryAsync(new StopAfter(20));
        Assert.Equal(0, explicitly.LookupRounds);

        await using var inherited = Gen(inherited: Lookup()).CreateSession(sampled, Tag());
        Assert.Null(inherited.PromptLookup);

        // control: the same generator default does speculate when sampling is greedy
        await using var greedy = Gen(inherited: Lookup()).CreateSession(Greedy(), Tag());
        Assert.NotNull(greedy.PromptLookup);
    }

    [Fact]
    public async Task RecurrentModel_ExplicitLookup_Throws_InheritedLookup_FallsBack()
    {
        var recurrent = new Dial(_tiny.Model, recurrent: true);
        Assert.Throws<NotSupportedException>(() => Gen(recurrent).CreateSession(Greedy(), Tag(), promptLookup: Lookup()));
        await using var s = Gen(recurrent, inherited: Lookup()).CreateSession(Greedy(), Tag());
        Assert.Null(s.PromptLookup);
        // control: the same wrapper without the recurrent flag accepts the request
        await using var ok = Gen(new Dial(_tiny.Model), inherited: null).CreateSession(Greedy(), Tag(), promptLookup: Lookup());
        Assert.NotNull(ok.PromptLookup);
    }

    [Fact]
    public void ExplicitLookup_OnARecurrentModel_Throws_EvenWhenSamplingWouldDecodePlain()
    {
        var recurrent = new Dial(_tiny.Model, recurrent: true);
        Assert.Throws<NotSupportedException>(() => Gen(recurrent).CreateSession(
            new InferenceOptions { Temperature = 0.7f, MaxTokens = 4 }, Tag(), promptLookup: Lookup()));
    }

    [Fact]
    public async Task LastRowOnlyBackend_ExplicitLookup_Throws_InheritedLookup_FallsBack()
    {
        var oneRow = new Dial(_tiny.Model, rowLimit: 1);
        var ex = Assert.Throws<NotSupportedException>(() => Gen(oneRow).CreateSession(Greedy(), Tag(), promptLookup: Lookup()));
        Assert.Contains("last row", ex.Message);
        await using var s = Gen(oneRow, inherited: Lookup()).CreateSession(Greedy(), Tag());
        Assert.Null(s.PromptLookup);
    }

    /// <summary>A backend that claims per-row logits and returns one row: the verify forward is undone and refused, the session is left at its pause.</summary>
    [Fact]
    public async Task BackendReturningFewerRowsThanItClaims_FailsClosed_AfterRollingTheKvBack()
    {
        var liar = new Dial(_tiny.Model, returnLastRowOnly: true);
        await using var s = Gen(liar).CreateSession(Greedy(200), Tag(), promptLookup: Lookup(4, 3));
        await s.PrefillAsync(Prompt);
        int pos = s.CurrentPosition;
        var before = new float[s.VocabSize];
        s.CopyNextLogits(before);

        // the plain steps before the first draft are fine; the first verify forward throws
        var ex = await Assert.ThrowsAsync<NotSupportedException>(async () => await s.GenerateUntilBoundaryAsync(new StopAfter(60)));
        Assert.Contains("logits of shape", ex.Message);
        Assert.Equal(s.CurrentPosition, s.KvLength);           // the session is at a clean pause: KV length == position
        Assert.True(s.CurrentPosition >= pos);
        var after = new float[s.VocabSize];
        s.CopyNextLogits(after);                                // and its pending logits are still readable
        Assert.Equal(after.Length, before.Length);
        s.RollbackTo(pos);                                      // the session stays usable
        Assert.Equal(pos, s.KvLength);
    }

    [Fact]
    public async Task LoraAdapter_WithLookup_MatchesPlainGreedyUnderTheSameAdapter()
    {
        using var adapter = SyntheticLoraAdapters.Dense(_tiny.Config, "lookup-a", seed: 5, amp: 0.15f);
        var gen = Gen();
        var tag = Tag().WithLora(adapter);

        await using var plain = gen.CreateSession(Greedy(200), tag, adapter: adapter);
        var expected = await Script(plain);

        await using var spec = gen.CreateSession(Greedy(200), tag, adapter: adapter, promptLookup: Lookup());
        var actual = await Script(spec);
        for (int i = 0; i < expected.Count; i++) AssertSamePause(expected[i], actual[i], $"adapter segment {i}");
        Assert.True(spec.LookupAcceptedTokens > 0, "no draft was accepted under the adapter");

        // control: the adapter changes the output, so "matches plain under the adapter" is not "matches the base model"
        await using var baseSession = gen.CreateSession(Greedy(200), Tag());
        var baseline = await Script(baseSession);
        Assert.NotEqual(baseline[0].Tokens, expected[0].Tokens);
    }

    [Fact]
    public async Task LoraAdapter_OnATargetThatDoesNotClaimAdapterVerify_ExplicitLookupThrows()
    {
        using var adapter = SyntheticLoraAdapters.Dense(_tiny.Config, "lookup-b", seed: 6);
        var target = new Dial(_tiny.Model, adapterVerify: false);
        Assert.Throws<NotSupportedException>(() => Gen(target).CreateSession(Greedy(), Tag().WithLora(adapter), adapter: adapter, promptLookup: Lookup()));
        await using var s = Gen(target, inherited: Lookup()).CreateSession(Greedy(), Tag().WithLora(adapter), adapter: adapter);
        Assert.Null(s.PromptLookup);
    }

    [Fact]
    public void InvalidLookupOptions_AreRefusedAtCreateSession()
        => Assert.Throws<ArgumentOutOfRangeException>(() => Gen().CreateSession(Greedy(), Tag(), promptLookup: new PromptLookupOptions(0, 3, 2)));

    private sealed class Ids : ITokenizer
    {
        public int VocabSize => TinyQwen.Vocab;
        public int BosTokenId => 1;
        public int EosTokenId => -1;
        public int[] Encode(string text) => text.Split(',').Select(s => int.Parse(s, CultureInfo.InvariantCulture)).ToArray();
        public int CountTokens(string text) => Encode(text).Length;
        public string Decode(ReadOnlySpan<int> ids) => string.Join(",", ids.ToArray());
        public string Decode(ReadOnlySpan<int> ids, bool stripBosSpace) => Decode(ids);
        public string DecodeToken(int id) => id.ToString(CultureInfo.InvariantCulture);
    }
}
