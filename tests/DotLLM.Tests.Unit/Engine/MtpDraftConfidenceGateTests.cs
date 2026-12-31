using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Engine;
using DotLLM.Engine.KvCache;
using DotLLM.Engine.Samplers;
using DotLLM.Models.Architectures;
using Xunit;
using MockMtpModel = DotLLM.Tests.Unit.Engine.MtpSpeculativeDecoderTests.MockMtpModel;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// #2239 M2: the confidence-gated MTP draft length. The decoder consults an <see cref="IMtpDraftContinuation"/> after each device-argmax head draft and
/// stops the round early when the next draft is not worth its cost; <see cref="MtpRoundController"/> implements the stop rule from its cost model.
/// </summary>
public sealed class MtpDraftConfidenceGateTests
{
    private const int VocabSize = 16, HiddenSize = 8, NumKvHeads = 2, HeadDim = 4, MtpNumKvHeads = 2, MtpHeadDim = 4, MaxSeqLen = 256;
    private static int Successor(int t) => (t + 1) % VocabSize;

    private sealed class Stub(Func<int, float, int, bool> f) : IMtpDraftContinuation
    {
        public int Calls;
        public bool ContinueDrafting(int draftIndex, float topProb, int maxK) { Calls++; return f(draftIndex, topProb, maxK); }
    }

    private static MockMtpModel Model(float conf, bool argMax = true, bool withConfidence = true)
        => new(Successor, Successor, supportsMtp: true, supportsArgMax: argMax) { DraftConfidence = withConfidence ? _ => conf : null };

    private static SpeculativeResult Round(MockMtpModel model, MtpSpeculativeDecoder decoder, int k, int[]? external, out int[] tokens)
    {
        var pipeline = new SamplerPipeline(new InferenceOptions { Temperature = 0f });
        var generated = new List<int> { 1 };
        using var kv = new SimpleKvCache(1, NumKvHeads, HeadDim, MaxSeqLen);
        using var mtp = new CpuMtpState(HiddenSize, MtpNumKvHeads, MtpHeadDim, maxSteps: MaxSeqLen);
        var buf = new int[k + 2];
        var r = decoder.DraftAndVerify(model, kv, mtp, pipeline, generated, null, 0, VocabSize, k, buf, allowZeroDraft: false, adapter: null,
            externalDrafts: external ?? default);
        tokens = buf.AsSpan(0, r.AcceptedCount).ToArray();
        return r;
    }

    [Theory]
    [InlineData(0.5f, false)]   // 0.5^2 / 1.5 against a row cost of 0.3: not worth a second row
    [InlineData(0.9f, true)]
    public void FixedRule_FirstDraft_StopsOnLowConfidenceOnly(float p, bool expectContinue)
        => Assert.Equal(expectContinue, new MtpFixedDraftRule().ContinueDrafting(0, p, 3));

    [Fact]
    public void FixedRule_IsAPureFunctionOfTheConfidences_AcrossRoundsAndInstances()
    {
        float[][] rounds = [[0.95f, 0.9f], [0.6f, 0.9f], [0.99f, 0.5f], [0.3f, 0.3f]];
        List<bool> Decisions(MtpFixedDraftRule rule)
        {
            var d = new List<bool>();
            foreach (var r in rounds)
                for (int i = 0; i < r.Length; i++) { Thread.Sleep(1); d.Add(rule.ContinueDrafting(i, r[i], 3)); }
            return d;
        }
        var first = Decisions(new MtpFixedDraftRule());
        Assert.Equal(first, Decisions(new MtpFixedDraftRule()));
        var reused = new MtpFixedDraftRule();
        Assert.Equal(first, Decisions(reused));
        Assert.Equal(first, Decisions(reused));   // the chain restarts at draft 0: a reused instance repeats
        Assert.Contains(true, first);
        Assert.Contains(false, first);
    }

    [Fact]
    public void FixedRule_GateTruncatesTheDecoder_LikeAnyContinuation()
    {
        using var model = Model(0.3f);
        var dec = new MtpSpeculativeDecoder { DraftContinuation = new MtpFixedDraftRule(), UseDraftConfidenceGate = true };
        var r = Round(model, dec, 3, null, out _);
        Assert.Equal(1, r.DraftedCount);
        Assert.Equal(1, dec.GatedTruncations);
    }

    [Fact]
    public void LowConfidence_TruncatesTheRound_AndTheVerifyHasFewerRows()
    {
        using var model = Model(0.3f);
        var stub = new Stub((i, p, k) => p >= 0.8f);
        var dec = new MtpSpeculativeDecoder { DraftContinuation = stub, UseDraftConfidenceGate = true };
        var r = Round(model, dec, 3, null, out var tokens);
        Assert.Equal(1, r.DraftedCount);
        Assert.Equal(1, dec.GatedTruncations);
        Assert.Equal(1, model.ConfDraftCalls);
        Assert.Equal(new[] { 2, 3 }, tokens);   // same tokens plain greedy would emit: the draft held, plus the bonus
    }

    [Fact]
    public void HighConfidence_DoesNotTruncate_AndTheLastDraftIsNeverConsulted()
    {
        using var model = Model(0.95f);
        var stub = new Stub((i, p, k) => p >= 0.8f);
        var dec = new MtpSpeculativeDecoder { DraftContinuation = stub, UseDraftConfidenceGate = true };
        var r = Round(model, dec, 3, null, out var tokens);
        Assert.Equal(3, r.DraftedCount);
        Assert.Equal(0, dec.GatedTruncations);
        Assert.Equal(2, stub.Calls);   // after drafts 0 and 1 only: draft 2 is the K the round was given
        Assert.Equal(new[] { 2, 3, 4, 5 }, tokens);
    }

    [Fact]
    public void ExternalDrafts_AreNeverGated()
    {
        using var model = Model(0.01f);
        var stub = new Stub((i, p, k) => throw new InvalidOperationException("an external draft must not be gated"));
        var dec = new MtpSpeculativeDecoder { DraftContinuation = stub, UseDraftConfidenceGate = true };
        var r = Round(model, dec, 3, [2, 3, 4], out _);
        Assert.Equal(3, r.DraftedCount);
        Assert.Equal(0, stub.Calls);
        Assert.Equal(0, model.ConfDraftCalls);
    }

    [Fact]
    public void GateSwitchedOff_OrModelWithoutConfidence_OrNoPolicy_NeverTruncates()
    {
        using var model = Model(0.01f);
        var never = new Stub((i, p, k) => false);
        var off = new MtpSpeculativeDecoder { DraftContinuation = never, UseDraftConfidenceGate = false };
        Assert.Equal(3, Round(model, off, 3, null, out _).DraftedCount);
        Assert.Equal(0, model.ConfDraftCalls);   // the plain argmax overload ran

        using var noConf = Model(0.01f, withConfidence: false);
        var on = new MtpSpeculativeDecoder { DraftContinuation = never, UseDraftConfidenceGate = true };
        Assert.Equal(3, Round(noConf, on, 3, null, out _).DraftedCount);

        using var m3 = Model(0.01f);
        var noPolicy = new MtpSpeculativeDecoder { UseDraftConfidenceGate = true };
        Assert.Equal(3, Round(m3, noPolicy, 3, null, out _).DraftedCount);
        Assert.Equal(0, noPolicy.GatedTruncations);
    }

    // ── the stop rule ──

    [Theory]
    [InlineData(0.6, false)]   // 40*(1+1.8p) > 55*(1+p)  <=>  p > 15/22 = 0.682
    [InlineData(0.9, true)]
    public void ShouldExtend_HandComputed(double p, bool expected)
    {
        double e = 1 + p;
        Assert.Equal(expected, MtpRoundController.ShouldExtend(e, p, nextAcceptance: 0.8, costCurrent: 40, costNext: 55));
    }

    [Fact]
    public void ShouldExtend_UnknownCost_NeverStops()
    {
        Assert.True(MtpRoundController.ShouldExtend(1.1, 0.1, 0.8, 0, 55));
        Assert.True(MtpRoundController.ShouldExtend(1.1, 0.1, 0.8, 40, 0));
    }

    /// <summary>acc(1)=1, acc(2)=0.5, round ms K=1: 40, K=2: 48.</summary>
    private static MtpCostModel SeededModel()
    {
        var m = new MtpCostModel();
        m.RecordRound(2, 2, 48); m.RecordRound(2, 2, 48);   // the first round of a model is cold (time dropped)
        m.RecordRound(2, 1, 48); m.RecordRound(2, 1, 48);
        m.RecordRound(1, 1, 40); m.RecordRound(1, 1, 40);
        Assert.Equal(40, m.PredictRoundMs(1), 6);
        Assert.Equal(48, m.PredictRoundMs(2), 6);
        Assert.Equal(0.5, m.Acceptance(2), 6);
        return m;
    }

    [Theory]
    [InlineData(0.5f, false)]   // (1+1.5p)/48 > (1+p)/40  <=>  p > 2/3 with acc(2)=0.5; Acceptance(1) would give p > 0.25
    [InlineData(0.8f, true)]
    public void Controller_AppliesTheRuleWithTheNextPositionsAcceptance(float p, bool expected)
    {
        var ctl = new MtpRoundController(SeededModel(), configuredK: 2);
        Assert.Equal(expected, ctl.ContinueDrafting(0, p, 2));
    }

    [Fact]
    public void Controller_ChainAccumulatesWithinARound_AndResetsAtDraftZero()
    {
        var ctl = new MtpRoundController(SeededModel(), configuredK: 2);
        Assert.False(ctl.ContinueDrafting(0, 0.5f, 2));
        Assert.True(ctl.ContinueDrafting(0, 0.8f, 2));   // a new round: the earlier 0.5 must not leak in
        Assert.True(ctl.ContinueDrafting(0, float.NaN, 2));   // unknown confidence never stops a round
    }

    [Fact]
    public void RealController_TruncatesTheRound_AndRecordsTheActualK()
    {
        var model = SeededModel();
        var ctl = new MtpRoundController(model, configuredK: 2);
        using var mock = Model(0.5f);
        var dec = new MtpSpeculativeDecoder { DraftContinuation = ctl, UseDraftConfidenceGate = true };
        var r = Round(mock, dec, 2, null, out _);
        Assert.Equal(1, r.DraftedCount);
        Assert.Equal(1, dec.GatedTruncations);
        int before1 = model.RoundsAt(1), before2 = model.RoundsAt(2);
        ctl.Record(r.DraftedCount, r.AcceptedCount, 41);   // what TextGenerator feeds back
        Assert.Equal(before1 + 1, model.RoundsAt(1));
        Assert.Equal(before2, model.RoundsAt(2));

        using var confident = Model(0.8f);
        var r2 = Round(confident, new MtpSpeculativeDecoder { DraftContinuation = ctl, UseDraftConfidenceGate = true }, 2, null, out _);
        Assert.Equal(2, r2.DraftedCount);
    }
}
