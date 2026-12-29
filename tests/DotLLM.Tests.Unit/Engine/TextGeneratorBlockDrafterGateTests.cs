using System.Globalization;
using System.Text;
using DotLLM.Core.Configuration;
using DotLLM.Engine;
using DotLLM.Tokenizers;
using Xunit;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// A block drafter's context survives zero-draft rounds (<see cref="DotLLM.Core.Models.IMtpState.KeepsContextWhilePlain"/>, DFlash), so a request that
/// is losing pauses drafting and probes it again later instead of giving it up for the rest of the request (#2430, the shared gate of #906 / #2095).
/// The mock drafter stands in for the block drafter: its drafts are wrong for a stretch of the run and right after it (and the reverse in the second test).
/// A virtual clock (as in <see cref="TextGeneratorMtpGateTests"/>) makes the gate's millisecond figures independent of the machine.
/// </summary>
public sealed class TextGeneratorBlockDrafterGateTests : IDisposable
{
    // #2479: greedy requests pin the MTP gate unless DOTLLM_DETERMINISTIC=0; these tests drive the adaptive gate with greedy requests, so they run as =0.
    private readonly IDisposable _adaptiveGreedy = DeterministicMode.Override(false);

    private const int Vocab = 16;
    private const int MaxTokens = 200;

    private static int Next(int t) => t >= 13 ? 2 : t + 1;   // never the EOS id (15)

    [ThreadStatic] private static long t_virtualTicks;
    private readonly IDisposable _clock;

    public TextGeneratorBlockDrafterGateTests()
    {
        t_virtualTicks = 0;
        _clock = EngineClock.Override(() => t_virtualTicks);
    }

    public void Dispose()
    {
        _clock.Dispose();
        _adaptiveGreedy.Dispose();
    }

    [ThreadStatic] private static double t_heat;   // multiplies every virtual cost: a throttled machine runs everything slower, plain decode included

    private static void Spin(int ms) => t_virtualTicks += (long)(ms * (t_heat > 0 ? t_heat : 1.0) * System.Diagnostics.Stopwatch.Frequency / 1000);

    /// <summary>Drafts are right while <paramref name="goodAt"/> says so for the number of trunk forwards so far. A wrong K=1 round costs 23 ms for one token, a right one 11.5 ms a token, plain decode 20.</summary>
    private static MtpSpeculativeDecoderTests.MockMtpModel NewModel(Func<int, bool> goodAt, bool keepsContext, int[]? forwards = null, Func<int, double>? heatAt = null)
    {
        int count = 0;
        var model = new MtpSpeculativeDecoderTests.MockMtpModel(Next, t => goodAt(count) ? Next(t) : (Next(t) + 4) % 14 + 2, supportsMtp: true)
        {
            ComputeMemoryBytes = 8L << 30,
            KeepsContextWhilePlain = keepsContext,
            OnTrunkForward = rows => { count++; if (heatAt is not null) t_heat = heatAt(count); if (forwards is not null) forwards[0] = count; Spin(rows == 1 ? 20 : 14 + 2 * rows); },
            OnDraftStep = () => Spin(5),
        };
        return model;
    }

    private static string Reference()
    {
        using var plain = NewModel(_ => true, keepsContext: false);
        return new TextGenerator(plain, new Tok(), mtpEnabled: false).Generate("p", new InferenceOptions { MaxTokens = MaxTokens, Temperature = 0f }).Text;
    }

    private static InferenceResponse Run(Func<int, bool> goodAt, bool keepsContext, Func<int, double>? heatAt = null, int maxTokens = MaxTokens)
    {
        t_heat = 0;
        using var model = NewModel(goodAt, keepsContext, heatAt: heatAt);
        var gen = new TextGenerator(model, new Tok(), mtpEnabled: true, mtpAdaptive: true, speculativeCandidates: 3,
            hybridDrafts: new DotLLM.Engine.Speculation.HybridDraftOptions(Forced: false, Suffix: false));   // the suffix source would draft the cyclic text by itself
        gen.MtpGate!.RecordSegment(usedMtp: false, decodeTokens: 40, decodeMs: 40 * 20.0);   // plain reference: 20 ms / token
        return gen.Generate("p", new InferenceOptions { MaxTokens = maxTokens, Temperature = 0f });
    }

    private static int[] ForwardsPerRequest(bool keepsContext, int requests, out string[] texts)
    {
        var rows = new List<int>();
        var marks = new List<int>();
        t_heat = 0;
        using var model = new MtpSpeculativeDecoderTests.MockMtpModel(Next, t => Next(t), supportsMtp: true)
        {
            ComputeMemoryBytes = 8L << 30,
            KeepsContextWhilePlain = keepsContext,
            OnTrunkForward = r => { rows.Add(r); Spin(r == 1 ? 20 : 14 + 2 * r); },
            OnDraftStep = () => Spin(5),
        };
        var gen = new TextGenerator(model, new Tok(), mtpEnabled: true, mtpAdaptive: true, speculativeCandidates: 3,
            hybridDrafts: new DotLLM.Engine.Speculation.HybridDraftOptions(Forced: false, Suffix: false));
        gen.MtpGate!.RecordSegment(usedMtp: false, decodeTokens: 40, decodeMs: 40 * 20.0);
        texts = new string[requests];
        for (int i = 0; i < requests; i++)
        {
            marks.Add(rows.Count);
            texts[i] = gen.Generate("p", new InferenceOptions { MaxTokens = 40, Temperature = 0f }).Text;
        }
        marks.Add(rows.Count);
        var counts = new int[requests];
        for (int i = 0; i < requests; i++) counts[i] = marks[i + 1] - marks[i];
        return counts;
    }

    [Fact]
    public void BlockDrafter_IsWarmedOnce_WithAVerifyShapedForward_BeforeTheFirstRound()
    {
        // The same prompt twice on one model: the first request runs one throw-away K+1 row forward more than the second (the second finds the model warm).
        var counts = ForwardsPerRequest(keepsContext: true, requests: 2, out var texts);
        Assert.Equal(counts[1] + 1, counts[0]);
        // The throw-away rows are rolled back: both requests decode the same text as a request on a model that never warmed.
        Assert.Equal(texts[0], texts[1]);
        Assert.Equal(Reference().Substring(0, texts[0].Length), texts[0]);
    }

    [Fact]
    public void WarmUp_RollsTheThrowAwayRowsBackOutOfTheKvCache()
    {
        t_heat = 0;
        using var kv = new DotLLM.Engine.KvCache.SimpleKvCache(1, 1, 4, 64);
        using var model = new MtpSpeculativeDecoderTests.MockMtpModel(Next, t => Next(t), supportsMtp: true)
        {
            ComputeMemoryBytes = 8L << 30,
            KeepsContextWhilePlain = true,
            OnTrunkForward = rows =>
            {
                // The forward writes its rows into the cache as a real model does.
                using var k = DotLLM.Core.Tensors.UnmanagedTensor.Allocate(new DotLLM.Core.Tensors.TensorShape(rows, 4), DotLLM.Core.Tensors.DType.Float32, -1);
                var pos = new int[rows];
                for (int i = 0; i < rows; i++) pos[i] = kv.CurrentLength + i;
                kv.Update(k, k, pos, 0);
            },
        };
        using var state = model.CreateMtpState()!;
        Assert.Equal(0, kv.CurrentLength);
        Assert.True(MtpWarmUp.EnsureWarm(model, kv, state, drafts: 3));
        Assert.Equal(0, kv.CurrentLength);
        Assert.False(MtpWarmUp.EnsureWarm(model, kv, state, drafts: 3));   // once per model
    }

    [Fact]
    public void Control_NonBlockDrafter_IsNotWarmed_SoTheWarmUpTestCanFail()
    {
        var counts = ForwardsPerRequest(keepsContext: false, requests: 2, out _);
        Assert.Equal(counts[1], counts[0]);
    }

    [Fact]
    public void ShortRequest_ALosingDrafter_IsPausedAfterThreeRounds()
    {
        // A 12-token reply the drafter loses (the French translation of #2430: 1.4 tokens a round, 0.7x plain): the trial may not outlast three rounds of K=3 (nine drafts).
        // With the one-way rule's five rounds it drafted 15 tokens.
        var resp = Run(_ => false, keepsContext: true, maxTokens: 12);
        Assert.True(resp.Timings.SpeculativeDraftTokens <= 12, $"the loser drafted {resp.Timings.SpeculativeDraftTokens} tokens: the pause came too late");
    }

    [Fact]
    public void DraftsThatLoseThenWin_PausedThenResumed_TextIdenticalToPlain()
    {
        string reference = Reference();
        var resp = Run(forwardsSoFar => forwardsSoFar > 40, keepsContext: true);   // wrong drafts for the first ~40 forwards, right after
        Assert.Equal(reference, resp.Text);
        // It resumed: the tail (some 150 tokens) was drafted. Without a reopen only the few probe rounds could be accepted.
        Assert.True(resp.Timings.SpeculativeAcceptedTokens >= 60, $"drafting never resumed after the text became predictable: {resp.Timings.SpeculativeAcceptedTokens} accepted");
        // It also paused: the opening stretch did not draft at full K every round.
        Assert.True(resp.Timings.SpeculativeDraftTokens < MaxTokens, "a paused gate drafts far fewer tokens than one draft per decoded token");
    }

    [Fact]
    public void Control_WithoutContextKeeping_TheLossIsFinal_SoTheResumeTestCanFail()
    {
        string reference = Reference();
        var resp = Run(forwardsSoFar => forwardsSoFar > 40, keepsContext: false);   // the old one-way fall-back
        Assert.Equal(reference, resp.Text);
        Assert.True(resp.Timings.SpeculativeAcceptedTokens < 30, $"the one-way fall-back was expected to stay on plain decode, accepted {resp.Timings.SpeculativeAcceptedTokens}");
    }

    [Fact]
    public void DraftsThatWinThenLose_Pause_AndTheTailStaysPlainWithIdenticalText()
    {
        string reference = Reference();
        var resp = Run(forwardsSoFar => forwardsSoFar <= 30, keepsContext: true);   // right first, wrong after
        Assert.Equal(reference, resp.Text);
        // A gate that never closes keeps one wrong draft round (33 ms, 1 token) per token for ~170 tokens: ~4 drafts each, > 500 drafted tokens.
        Assert.True(resp.Timings.SpeculativeDraftTokens < 400, $"the gate never closed: {resp.Timings.SpeculativeDraftTokens} drafted tokens");
    }

    [Fact]
    public void PausedRounds_CostPlainDecode_NotARoundEach()
    {
        // Everything wrong from the start: after the warm-up the request must run at about plain speed (20 ms/token) plus the sparse probes.
        t_virtualTicks = 0;
        var resp = Run(_ => false, keepsContext: true);
        double ms = t_virtualTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        double perToken = ms / MaxTokens;
        Assert.True(perToken < 20 * 1.15, $"a losing drafter slowed the request to {perToken:F1} ms/token against 20 plain");
        Assert.Equal(Reference(), resp.Text);
    }

    [Fact]
    public void WinningDrafter_WhenTheMachineThrottlesMidRequest_StaysOpen()
    {
        // Every cost triples after 10 forwards (heat). The plain reference taken at the start (20 ms) is now stale: judged against it a winning drafter
        // (about 11.5 ms a token cool, 34 hot) looks like a loser. A gate that compares against the stale figure closes and stays closed.
        string reference = Reference();
        t_virtualTicks = 0;
        var resp = Run(_ => true, keepsContext: true, heatAt: n => n > 10 ? 3.0 : 1.0);
        double perToken = t_virtualTicks * 1000.0 / System.Diagnostics.Stopwatch.Frequency / MaxTokens;
        Assert.Equal(reference, resp.Text);
        // Hot, the drafter runs at ~28 ms/token and plain at 60. A close taken on the stale 20 ms reference must be withdrawn after two paused rounds, not held for a probe interval.
        Assert.True(perToken < 27, $"throttled winner ran at {perToken:F1} ms/token (60 plain hot; 24.8 with the confirmation, 29.2 without): the stale-reference close was held");
        Assert.True(resp.Timings.SpeculativeAcceptedTokens >= 100, $"the gate closed on a stale plain reference and stayed closed: {resp.Timings.SpeculativeAcceptedTokens} accepted");
    }

    [Fact]
    public void LosingDrafter_WhenTheMachineThrottles_StillPauses()
    {
        // The mirror: a drafter that loses cool must not look like a winner once everything (the stale reference included) is slower.
        string reference = Reference();
        var resp = Run(_ => false, keepsContext: true, heatAt: n => n > 10 ? 3.0 : 1.0);
        Assert.Equal(reference, resp.Text);
        Assert.True(resp.Timings.SpeculativeDraftTokens < 400, $"the gate never closed under throttling: {resp.Timings.SpeculativeDraftTokens} drafted tokens");
    }

    private sealed class Tok(int promptTokens = 1) : ITokenizer
    {
        public int VocabSize => Vocab;
        public int BosTokenId => 1;
        public int EosTokenId => 15;
        public int[] Encode(string text) => Enumerable.Repeat(3, promptTokens).ToArray();
        public string Decode(ReadOnlySpan<int> tokenIds)
        {
            var sb = new StringBuilder();
            foreach (int id in tokenIds) sb.Append(DecodeToken(id));
            return sb.ToString();
        }
        public string Decode(ReadOnlySpan<int> tokenIds, bool stripBosSpace) => Decode(tokenIds);
        public string DecodeToken(int tokenId) => "t" + tokenId.ToString(CultureInfo.InvariantCulture) + " ";
        public int CountTokens(string text) => 1;
    }
}
