using DotLLM.Core.Configuration;
using DotLLM.Core.Sampling;
using DotLLM.Engine.Samplers.StopConditions;
using DotLLM.Server;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.ChatTemplates;
using DotLLM.Tokenizers.Reasoning;
using Xunit;

namespace DotLLM.Tests.Unit.Server;

/// <summary>#2527: Inkling 2 / Neutrino-2 thinking markers through the reasoning plan and the engine stop gate.</summary>
public sealed class Inkling2ReasoningTests
{
    private const int Eos = 200006, EndMessage = 200010, Thinking = 200020, Other = 7;

    private static readonly JinjaChatTemplate InklingTemplate =
        new("{{ '<|message_model|><|content_thinking|>' ~ '<|end_message|>' }}", "", "");

    private const string InklingPrompt = "<|message_user|><|content_text|>hi<|end_message|>";

    private static ReasoningPlan Plan(bool constrained = false, ReasoningFormat f = ReasoningFormat.Auto, string? requestFormat = null)
        => ReasoningSupport.Plan(f, requestFormat, constrained, InklingPrompt, out _, InklingTemplate);

    [Fact]
    public void Plan_UsesTheInklingSplitter_AndSplitsAThinkingReply()
    {
        var plan = Plan();
        Assert.Equal(ReasoningMarkup.Inkling2Message, plan.Markup);
        Assert.True(plan.Enabled);
        Assert.IsType<Inkling2Splitter>(plan.NewSplitter());

        var (reasoning, content, tokens) = plan.SplitComplete(
            "<|message_model|><|content_thinking|>Paris.<|end_message|><|message_model|><|content_text|>Paris<|end_message|>", null);
        Assert.Equal("Paris.", reasoning);
        Assert.Equal("Paris", content);
        Assert.Equal(0, tokens);   // no tokenizer: the count is skipped
    }

    [Fact]
    public void ReasoningFormatNone_StillSetsTheTokenGate_ButDoesNotSplit()
    {
        var plan = Plan(f: ReasoningFormat.None);
        Assert.False(plan.Enabled);
        var o = plan.Gate(new InferenceOptions(), ReasoningSupport.UngatedStops);
        Assert.Equal(new TokenStopGate("<|end_message|>", "<|content_thinking|>"), o.TokenStopGate);
        Assert.Null(o.ReasoningStopGate);
    }

    [Fact]
    public void Gate_SetsTheTokenGate_ForInkling_AndOnlyForInkling()
    {
        var o = Plan().Gate(new InferenceOptions(), ReasoningSupport.UngatedStops);
        Assert.NotNull(o.TokenStopGate);
        Assert.NotNull(o.ReasoningStopGate);

        var think = ReasoningSupport.Plan(ReasoningFormat.Auto, null, false, "<think>\n", out _, new JinjaChatTemplate("{{ '<think>' }}", "", ""));
        Assert.Null(think.Gate(new InferenceOptions(), ReasoningSupport.UngatedStops).TokenStopGate);
    }

    [Fact]
    public void ThinkingBudget_IsNotOffered_ForInkling()
        => Assert.Null(Plan().ThinkingBudget(100, -1));

    // ---- engine side: <|end_message|> stops only outside the thinking message ----

    private static GatedTokenStopCondition Cond() => new([Eos, EndMessage], EndMessage, Thinking);

    private static StopResult Run(GatedTokenStopCondition c, params int[] ids)
    {
        var r = StopResult.Continue;
        var seen = new List<int>();
        foreach (int id in ids)
        {
            seen.Add(id);
            r = c.ShouldStop(id, seen, "");
            if (r == StopResult.Stop) break;
        }
        return r;
    }

    [Fact]
    public void EndMessageAfterThinking_Continues_ThenAfterTheAnswerStops()
    {
        var c = Cond();
        Assert.Equal(StopResult.Continue, Run(c, Thinking, Other, Other, EndMessage));
        Assert.Equal(StopResult.Stop, Run(c, Other, EndMessage));
    }

    [Fact]
    public void EndMessageWithoutThinking_Stops()
        => Assert.Equal(StopResult.Stop, Run(Cond(), Other, EndMessage));

    [Fact]
    public void Eos_StopsEvenInsideThinking()
        => Assert.Equal(StopResult.Stop, Run(Cond(), Thinking, Other, Eos));

    [Fact]
    public void CreateStopCondition_WithGate_ContinuesThroughTheThinkingTerminator_AndWithoutItStops()
    {
        var tok = new FakeTokenizer();
        var gated = EndOfGenerationTokens.CreateStopCondition(tok,
            new InferenceOptions { TokenStopGate = new TokenStopGate("<|end_message|>", "<|content_thinking|>") });
        Assert.Equal(StopResult.Continue, gated.ShouldStop(Thinking, [Thinking], ""));
        Assert.Equal(StopResult.Continue, gated.ShouldStop(EndMessage, [Thinking, EndMessage], ""));
        Assert.Equal(StopResult.Stop, gated.ShouldStop(EndMessage, [Thinking, EndMessage, Other, EndMessage], ""));

        var plain = EndOfGenerationTokens.CreateStopCondition(tok, new InferenceOptions());
        Assert.Equal(StopResult.Stop, plain.ShouldStop(EndMessage, [EndMessage], ""));
    }

    [Fact]
    public void CreateStopCondition_GateWhoseTokensAreNotInTheVocabulary_FallsBackToPlainStops()
    {
        var c = EndOfGenerationTokens.CreateStopCondition(new FakeTokenizer(),
            new InferenceOptions { TokenStopGate = new TokenStopGate("<|nope|>", "<|nada|>") });
        Assert.Equal(StopResult.Stop, c.ShouldStop(EndMessage, [EndMessage], ""));
    }

    private sealed class FakeTokenizer : ITokenizer
    {
        public int[] Encode(string text) => [];
        public string Decode(ReadOnlySpan<int> tokenIds) => string.Concat(tokenIds.ToArray().Select(DecodeToken));
        public string DecodeToken(int tokenId) => tokenId switch
        {
            EndMessage => "<|end_message|>",
            Thinking => "<|content_thinking|>",
            Eos => "<|content_model_end_sampling|>",
            _ => "x",
        };
        public int BosTokenId => -1;
        public int EosTokenId => Eos;
        public IReadOnlyList<int> ExtraEndOfGenerationTokenIds => [EndMessage];
        public int VocabSize => 200_100;
        public int CountTokens(string text) => 0;
    }
}
