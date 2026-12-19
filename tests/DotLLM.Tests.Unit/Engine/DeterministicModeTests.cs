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
    private static MtpSpeculativeDecoderTests.MockMtpModel NewModel(bool costly)
        => new(Next, Next, supportsMtp: true)
        {
            ComputeMemoryBytes = 8L << 30,   // a "big" model: the gate's prior tries MTP first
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

    private static (string Text, int Drafts, int Steps, bool HadGate) Run(bool costly)
    {
        using var model = NewModel(costly);
        var gen = new TextGenerator(model, new Tok(), mtpEnabled: true, mtpAdaptive: true, speculativeCandidates: 3);
        gen.MtpGate?.RecordSegment(usedMtp: false, decodeTokens: 40, decodeMs: 40 * 2.0);   // a plain reference of 2 ms / token, as the gate tests seed it
        var resp = gen.Generate("p", new InferenceOptions { MaxTokens = 64, Temperature = 0f });
        return (resp.Text, resp.Timings.SpeculativeDraftTokens, resp.Timings.SpeculativeSteps, gen.MtpGate is not null);
    }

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
