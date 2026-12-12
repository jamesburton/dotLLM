using DotLLM.Engine;
using Xunit;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// First-use rounds (#2239). On qwen4exp Vulkan the first round at each verify row count costs 250-330 ms against 35-55 ms warm. Recorded as a cost
/// sample it made every K but the opening one look 5-8x too slow, so the controller stayed on K=4 (acceptance at positions 3-4 is 0.3 / 0.15, so K=2
/// is the best length) and the fall-back, which judged a 12-token stretch containing two such rounds, dropped MTP at 76 ms/token against a real 33.
/// The synthetic costs below are those measurements.
/// </summary>
public sealed class MtpFirstUseCostTests
{
    private const double PlainMs = 23.4;   // calibrated plain decode, ms per token
    private const double FirstUseMs = 300; // extra cost of a first round at a new row count

    private static double WarmRoundMs(int k) => 21 + 7.4 * k;   // K=2 35.8, K=3 43.2, K=4 50.6 (measured 35 / 43.5 / 50)
    private static readonly double[] Acceptance = { 0.80, 0.77, 0.32, 0.14 };   // per draft position (prompt 1, measured)

    /// <summary>Runs one request of <paramref name="tokens"/> tokens with the first MTP round at each K paying <see cref="FirstUseMs"/>.</summary>
    private static (double TotalMs, List<int> Ks, bool FellBack) Simulate(MtpCostModel model, int configuredK, int tokens)
    {
        var ctl = new MtpRoundController(model, configuredK);
        var rng = new Random(7);
        var ran = new HashSet<int>();
        var ks = new List<int>();
        double total = 0; int made = 0;
        while (made < tokens)
        {
            if (ctl.ShouldFallBack(PlainMs)) return (total + (tokens - made) * PlainMs, ks, true);
            int k = ctl.NextK(tokens - made);
            ks.Add(k);
            int acc = 0;
            while (acc < k && rng.NextDouble() < Acceptance[acc]) acc++;
            double ms = WarmRoundMs(k) + (ran.Add(k) ? FirstUseMs : 0);
            ctl.Record(k, acc + 1, ms);
            total += ms; made += acc + 1;
        }
        return (total, ks, false);
    }

    [Fact]
    public void FirstRoundAtANewK_FarAbovePrediction_IsDroppedAsFirstUse_ThenTheSecondOneIsMeasured()
    {
        var m = new MtpCostModel();
        m.RecordRound(4, 2, 500);                     // the model's very first round (cold)
        for (int i = 0; i < 4; i++) m.RecordRound(4, 2, 50);
        Assert.True(m.RecordRound(2, 2, 299));        // first use of K=2: 6x the prediction
        Assert.Equal(0, m.RoundsAt(2));
        Assert.True(m.HasRun(2));
        Assert.False(m.RecordRound(2, 2, 35));
        Assert.Equal(35, m.PredictRoundMs(2), 1);     // not 299 and not a blend
    }

    [Fact]
    public void AKThatReallyIsSlow_IsRecordedOnItsSecondRound_NotDroppedForever()
    {
        var m = new MtpCostModel();
        m.RecordRound(4, 2, 500);
        for (int i = 0; i < 4; i++) m.RecordRound(4, 2, 50);
        m.RecordRound(2, 1, 400);                     // dropped once
        m.RecordRound(2, 1, 400);                     // the same again: this K is simply that slow
        Assert.Equal(400, m.PredictRoundMs(2), 1);
    }

    [Fact]
    public void FirstUse_ClosePrediction_IsAnOrdinarySample()
    {
        var m = new MtpCostModel();
        m.RecordRound(4, 2, 500);
        for (int i = 0; i < 4; i++) m.RecordRound(4, 2, 50);
        Assert.False(m.RecordRound(3, 2, 70));        // predicted ~50-60: well under FirstUseFactor
        Assert.Equal(70, m.PredictRoundMs(3), 1);
    }

    [Fact]
    public void Controller_FindsTheBestShorterK_DespiteFirstUseRounds()
    {
        var model = new MtpCostModel();
        var (_, ks, _) = Simulate(model, configuredK: 4, tokens: 600);
        // K=2 is the best length by the measured acceptance; after the opening the controller must live there, not stay on the K=4 that paid its first use first.
        var late = ks.Skip(ks.Count / 2).ToList();
        Assert.True(late.Count(k => k == 2) > late.Count * 0.7, $"late Ks: {string.Join(',', late)}");
    }

    [Fact]
    public void FirstUseRounds_DoNotDropAWinningConfiguration_AndTheRequestBeatsPlain()
    {
        var model = new MtpCostModel();
        var (total, _, fellBack) = Simulate(model, configuredK: 4, tokens: 400);
        Assert.False(fellBack);
        Assert.True(total < 400 * PlainMs, $"{total:F0} ms against plain {400 * PlainMs:F0} ms");
    }

    [Fact]
    public void FallBack_IgnoresFirstUseRoundsInTheWindow()
    {
        var model = new MtpCostModel();
        var ctl = new MtpRoundController(model, 4);
        ctl.Record(4, 1, 346);                         // the model's very first round
        for (int i = 0; i < 3; i++) ctl.Record(4, 3, 50);   // 16.7 ms/token against plain 23.4
        ctl.Record(2, 3, 299);                         // first use of K=2 (6x prediction)
        Assert.False(ctl.ShouldFallBack(PlainMs));
    }

    [Fact]
    public void FallBack_StillDropsAGenuineLoser_WithFirstUseRoundsPresent()
    {
        var model = new MtpCostModel();
        var ctl = new MtpRoundController(model, 4);
        ctl.Record(4, 1, 346);
        for (int i = 0; i < 30; i++) ctl.Record(4, 1, 52);   // every draft rejected: 52 ms/token against 23.4 (a full window judges the point estimate)
        Assert.True(ctl.ShouldFallBack(PlainMs));
    }

    [Fact]
    public void ShortRequest_DoesNotExploreAKThatHasNeverRun()
    {
        var model = new MtpCostModel();
        var ctl = new MtpRoundController(model, 4);
        var ks = new List<int>();
        for (int r = 0; r < 40; r++)
        {
            int k = ctl.NextK(MtpRoundController.ExploreUnseenMinRemaining - 1);
            ks.Add(k);
            ctl.Record(k, 1 + k, WarmRoundMs(k));      // every draft accepted: K=4 stays the best
        }
        Assert.All(ks, k => Assert.Equal(4, k));
    }

    [Fact]
    public void LongRequest_ExploresAnUnseenNeighbour()
    {
        var model = new MtpCostModel();
        var ctl = new MtpRoundController(model, 4);
        var ks = new List<int>();
        for (int r = 0; r < 40; r++)
        {
            int k = ctl.NextK(10_000);
            ks.Add(k);
            ctl.Record(k, 1 + k, WarmRoundMs(k));
        }
        Assert.Contains(ks, k => k != 4);
    }

    [Fact]
    public void FallBack_WindowOpinion_ExcludesAFirstUseRound_WhenTheModelAlreadyThinksMtpLoses()
    {
        // The model carries 40 bad rounds from an earlier request (K=4, every draft rejected): its point estimate says "loss".
        var model = new MtpCostModel();
        for (int i = 0; i < 40; i++) model.RecordRound(4, 0, 52);
        var ctl = new MtpRoundController(model, 4);
        for (int i = 0; i < 5; i++) ctl.Record(4, 4, 50);   // this request is winning: 12.5 ms/token
        ctl.Record(2, 1, 299);                               // first use of K=2 (far above the prediction): not what the next rounds cost
        // Against a 14 ms plain step: with the one-off in the window it reads 26 ms/token and agrees with the stale model; without it, 12.5.
        Assert.False(ctl.ShouldFallBack(14.0));
    }

    [Fact]
    public void ShortRequest_StaysOnTheKThatRan_WhenTheModelPrefersAnUnseenShorterOne()
    {
        var model = new MtpCostModel();
        var ctl = new MtpRoundController(model, 4);
        for (int i = 0; i < 6; i++) ctl.Record(4, 1, 52);   // every draft rejected: the model's best K is now the unseen K=1
        Assert.Equal(1, model.BestK(4).K);
        Assert.False(model.HasRun(1));
        Assert.Equal(4, ctl.NextK(MtpRoundController.ExploreUnseenMinRemaining - 1));
        Assert.Equal(1, ctl.NextK(10_000));   // plenty of tokens left: the first-use round is worth paying
    }
}
