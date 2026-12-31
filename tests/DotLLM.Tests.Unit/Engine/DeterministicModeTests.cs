using System.Globalization;
using System.Text;
using DotLLM.Core.Configuration;
using DotLLM.Engine;
using DotLLM.Tokenizers;
using Xunit;

namespace DotLLM.Tests.Unit.Engine;

/// <summary>
/// <c>DOTLLM_DETERMINISTIC=1</c> (#2369, #2270): the speculation decisions that follow wall-clock timings are off, so a greedy request commits the same
/// tokens and drafts the same rounds whatever the latencies of that particular run were. The MTP gate (arm choice, calibration round, cost-model draft length,
/// mid-request fall-back) is the part of the Vulkan qwen4exp default that differed from process to process: with it on, two runs of the same prompt took different
/// accept patterns, and the verify rows are not bit-identical to single-row decode (#909), so the text differed. Plain greedy decode itself repeats across processes.
/// </summary>
public sealed class DeterministicModeTests : IDisposable
{
    private const int Vocab = 16;
    private static int Next(int t) => t >= 13 ? 2 : t + 1;

    // Two latency profiles of the SAME model: drafts are always right in both, only the simulated cost differs. A gate that follows the clock behaves
    // differently on them (MTP wins on the cheap one, loses on the costly one).
    private static MtpSpeculativeDecoderTests.MockMtpModel NewModel(bool costly, long modelBytes = 8L << 30)
        => new(Next, Next, supportsMtp: true)
        {
            ComputeMemoryBytes = modelBytes,   // default a "big" model: the gate's prior tries MTP first
            OnTrunkForward = rows => Spin(rows == 1 ? 2 : (costly ? 6 + 6 * rows : 1 + rows / 4)),
            OnDraftStep = () => Spin(costly ? 3 : 1),
        };

    private static void Spin(int ms) => t_virtualTicks += ms * System.Diagnostics.Stopwatch.Frequency / 1000;

    [ThreadStatic] private static long t_virtualTicks;
    private readonly IDisposable _clock;

    public DeterministicModeTests()
    {
        t_virtualTicks = 0;
        _clock = EngineClock.Override(() => t_virtualTicks);
    }

    public void Dispose() => _clock.Dispose();

    private static (string Text, int Drafts, int Steps, bool HadGate) Run(bool costly, bool sampled = false, long modelBytes = 8L << 30, int maxTokens = 64)
    {
        using var model = NewModel(costly, modelBytes);
        var gen = new TextGenerator(model, new Tok(), mtpEnabled: true, mtpAdaptive: true, speculativeCandidates: 3);
        gen.MtpGate?.RecordSegment(usedMtp: false, decodeTokens: 40, decodeMs: 40 * 2.0);   // a plain reference of 2 ms / token, as the gate tests seed it
        gen.MtpGateSampled?.RecordSegment(usedMtp: false, decodeTokens: 40, decodeMs: 40 * 2.0);
        // Sampled: stochastic pipeline, but top_k=1 keeps the result deterministic, so only the gate can make the two profiles differ.
        var opts = sampled ? new InferenceOptions { MaxTokens = maxTokens, Temperature = 0.8f, TopK = 1, Seed = 7 } : new InferenceOptions { MaxTokens = maxTokens, Temperature = 0f };
        var resp = gen.Generate("p", opts);
        return (resp.Text, resp.Timings.SpeculativeDraftTokens, resp.Timings.SpeculativeSteps, gen.MtpGate is not null);
    }

    // #2479: with DOTLLM_DETERMINISTIC unset, greedy requests take the timing-free decision and sampled requests keep the adaptive gate.

    [Fact]
    public void Unset_Greedy_IsPinned_SoTheTwoProfilesTakeTheSameRounds()
    {
        using var _ = DeterministicMode.Override(null);
        var cheap = Run(costly: false);
        var costly = Run(costly: true);
        Assert.True(cheap.HadGate && costly.HadGate, "premise: the gate exists (sampled requests still use it)");
        Assert.True(cheap.Drafts > 0, "a big model with a long budget speculates at the fixed draft length");
        Assert.Equal((cheap.Drafts, cheap.Steps), (costly.Drafts, costly.Steps));
        Assert.Equal(cheap.Text, costly.Text);
    }

    // #2239 M2 x #2479: the confidence gate also applies to pinned greedy requests, through the clock-free rule, so greedy text and round shapes still repeat.

    private static (string Text, int Drafts, int Steps) RunConf(bool costly, float conf, bool gateOn, int maxTokens = 64)
    {
        using var model = new MtpSpeculativeDecoderTests.MockMtpModel(Next, Next, supportsMtp: true, supportsArgMax: true)
        {
            ComputeMemoryBytes = 8L << 30,
            DraftConfidence = _ => conf,
            OnTrunkForward = rows => Spin(rows == 1 ? 2 : (costly ? 6 + 6 * rows : 1 + rows / 4)),
            OnDraftStep = () => Spin(costly ? 3 : 1),
        };
        var gen = new TextGenerator(model, new Tok(), mtpEnabled: true, mtpAdaptive: true, speculativeCandidates: 3);
        var decoderOff = gateOn ? null : "0";
        string? prior = Environment.GetEnvironmentVariable(MtpSpeculativeDecoder.DisableConfidenceGateEnvVar);
        Environment.SetEnvironmentVariable(MtpSpeculativeDecoder.DisableConfidenceGateEnvVar, decoderOff);
        try
        {
            var resp = gen.Generate("p", new InferenceOptions { MaxTokens = maxTokens, Temperature = 0f });
            return (resp.Text, resp.Timings.SpeculativeDraftTokens, resp.Timings.SpeculativeSteps);
        }
        finally { Environment.SetEnvironmentVariable(MtpSpeculativeDecoder.DisableConfidenceGateEnvVar, prior); }
    }

    [Fact]
    public void Unset_Greedy_ConfidenceGate_Applies_IdenticallyOnBothLatencyProfiles_AndAcrossRepeats()
    {
        using var _ = DeterministicMode.Override(null);
        var ungated = RunConf(costly: false, conf: 0.3f, gateOn: false);
        var runs = new[] { RunConf(false, 0.3f, true), RunConf(true, 0.3f, true), RunConf(false, 0.3f, true), RunConf(true, 0.3f, true) };
        Assert.True(ungated.Drafts > 0, "premise: the request speculates");
        foreach (var r in runs)
        {
            Assert.True(r.Drafts < ungated.Drafts, $"low confidence must cut the drafts ({r.Drafts} vs {ungated.Drafts} ungated): the rule never ran for a pinned greedy request");
            Assert.Equal((runs[0].Drafts, runs[0].Steps, runs[0].Text), (r.Drafts, r.Steps, r.Text));   // no clock, so the cheap and costly profile and every repeat agree
        }
        Assert.Equal(ungated.Text, runs[0].Text);   // the emitted tokens are still the trunk's own greedy picks
    }

    [Fact]
    public void Unset_Greedy_ConfidenceGate_HighConfidence_KeepsTheFullRound()
    {
        using var _ = DeterministicMode.Override(null);
        var ungated = RunConf(costly: false, conf: 0.97f, gateOn: false);
        var gated = RunConf(costly: false, conf: 0.97f, gateOn: true);
        Assert.Equal((ungated.Drafts, ungated.Steps, ungated.Text), (gated.Drafts, gated.Steps, gated.Text));
    }

    [Theory]
    [InlineData(4L << 30, 64)]   // below the 6 GiB size prior: small models lose with MTP (Tev1-4B 0.5x)
    [InlineData(8L << 30, 8)]    // under MinMaxTokens: too short to amortise the absorb
    public void Unset_Greedy_KeepsTheTimingFreeGuards_AndRunsPlain(long modelBytes, int maxTokens)
    {
        using var _ = DeterministicMode.Override(null);
        Assert.Equal(0, Run(costly: false, modelBytes: modelBytes, maxTokens: maxTokens).Drafts);
        Assert.Equal(0, Run(costly: true, modelBytes: modelBytes, maxTokens: maxTokens).Drafts);
    }

    [Fact]
    public void Unset_Sampled_KeepsTheAdaptiveGate_SoTheTwoProfilesDiffer()
    {
        using var _ = DeterministicMode.Override(null);
        var cheap = Run(costly: false, sampled: true);
        var costly = Run(costly: true, sampled: true);
        Assert.NotEqual((cheap.Drafts, cheap.Steps), (costly.Drafts, costly.Steps));
    }

    // #2270: the generator tells the model per request whether it is greedy-deterministic (CUDA then plans its expert split with constants).
    [Theory]
    [InlineData(false, null, true)]    // greedy, unset: deterministic
    [InlineData(true, null, false)]    // sampled, unset: timed
    [InlineData(false, false, false)]  // greedy with DOTLLM_DETERMINISTIC=0: timed
    public void GeneratorReportsTheRequestDeterminismToTheModel(bool sampled, bool? mode, bool expected)
    {
        using var _ = DeterministicMode.Override(mode);
        using var model = NewModel(costly: false);
        var gen = new TextGenerator(model, new Tok(), mtpEnabled: true, mtpAdaptive: true, speculativeCandidates: 3);
        var opts = sampled ? new InferenceOptions { MaxTokens = 8, Temperature = 0.8f, TopK = 1, Seed = 7 } : new InferenceOptions { MaxTokens = 8, Temperature = 0f };
        gen.Generate("p", opts);
        Assert.Equal(expected, model.LastRequestDeterminism);
    }

    [Fact]
    public void Explicit1_PinsSampledRequestsToo()
    {
        using var _ = DeterministicMode.Override(true);
        var cheap = Run(costly: false, sampled: true);
        var costly = Run(costly: true, sampled: true);
        Assert.False(cheap.HadGate);
        Assert.True(cheap.Drafts > 0, "premise: the request must speculate");
        Assert.Equal((cheap.Drafts, cheap.Steps), (costly.Drafts, costly.Steps));
    }

    [Fact]
    public void Explicit1_Greedy_IgnoresTheSizePrior_LiteralFixedK()
    {
        // =1 keeps its meaning from #2369: no gate at all, MTP whenever enabled, even on a model the timing-free decision would run plain.
        using var _ = DeterministicMode.Override(true);
        Assert.True(Run(costly: false, modelBytes: 4L << 30).Drafts > 0);
    }

    // Explicit 0 (#2479): greedy requests get the adaptive gate back.
    [Fact]
    public void WithoutDeterministicMode_TheGateFollowsTheClock_SoTheTwoProfilesDifferInTheirRounds()
    {
        // The control arm: it must be able to disagree, or the deterministic assertion below proves nothing (#2369: "a control must be sensitive").
        using var _ = DeterministicMode.Override(false);
        var cheap = Run(costly: false);
        var costly = Run(costly: true);
        Assert.True(cheap.HadGate && costly.HadGate);
        Assert.NotEqual((cheap.Drafts, cheap.Steps), (costly.Drafts, costly.Steps));
    }

    [Fact]
    public void WithDeterministicMode_NoTimingReachesTheRounds_AndTheTextIsTheSame()
    {
        using var _ = DeterministicMode.Override(true);
        var cheap = Run(costly: false);
        var costly = Run(costly: true);
        Assert.False(cheap.HadGate);                     // no gate object at all: nothing can consult the cost model
        Assert.False(costly.HadGate);
        Assert.True(cheap.Drafts > 0, "premise: the request must speculate (MTP stays at its fixed draft length)");
        Assert.Equal((cheap.Drafts, cheap.Steps), (costly.Drafts, costly.Steps));
        Assert.Equal(cheap.Text, costly.Text);
    }

    [Fact]
    public void Override_IsPerThread_AndRestores()
    {
        bool before = DeterministicMode.Enabled;
        using (DeterministicMode.Override(!before))
        {
            Assert.Equal(!before, DeterministicMode.Enabled);
            bool other = true;
            var t = new Thread(() => other = DeterministicMode.Enabled);   // another thread sees the process setting, not this override
            t.Start(); t.Join();
            Assert.Equal(DeterministicMode.IsOn(Environment.GetEnvironmentVariable(DeterministicMode.EnvVar)), other);
        }
        Assert.Equal(before, DeterministicMode.Enabled);
    }

    [Theory]
    [InlineData("1", true)]
    [InlineData("true", true)]
    [InlineData("TRUE", true)]
    [InlineData("0", false)]
    [InlineData("", false)]
    [InlineData(null, false)]
    public void EnvValue_Parses(string? value, bool expected) => Assert.Equal(expected, DeterministicMode.IsOn(value));

    [Theory]
    [InlineData("1", true)]
    [InlineData("TRUE", true)]
    [InlineData("0", false)]
    [InlineData("false", false)]
    [InlineData("", null)]
    [InlineData(null, null)]
    [InlineData("yes", null)]
    public void EnvValue_ParsesTriState(string? value, bool? expected) => Assert.Equal(expected, DeterministicMode.Parse(value));

    [Fact]
    public void PinsGreedy_UnlessExplicitlyOff()
    {
        using (DeterministicMode.Override(null)) Assert.True(DeterministicMode.PinsGreedyMtpGate);
        using (DeterministicMode.Override(true)) Assert.True(DeterministicMode.PinsGreedyMtpGate);
        using (DeterministicMode.Override(false)) Assert.False(DeterministicMode.PinsGreedyMtpGate);
    }

    private sealed class Tok : ITokenizer
    {
        public int VocabSize => Vocab;
        public int BosTokenId => 1;
        public int EosTokenId => 15;
        public int[] Encode(string text) => [3];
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
