using System.Text;
using DotLLM.Tokenizers.ChatTemplates;
using DotLLM.Tokenizers.Reasoning;
using Xunit;

namespace DotLLM.Tests.Unit.Tokenizers.Reasoning;

/// <summary>#2526: Inkling 2 / Neutrino-2 message-stream splitting (thinking message vs text message).</summary>
public class Inkling2SplitterTests
{
    private const string ThinkThenAnswer =
        "<|message_model|><|content_thinking|>The capital of France is Paris.<|end_message|>"
        + "<|message_model|><|content_text|>Paris<|end_message|>";

    private static (string Reasoning, string Content) Streamed(string text, int piece)
    {
        var s = new Inkling2Splitter();
        var r = new StringBuilder();
        var c = new StringBuilder();
        for (int i = 0; i < text.Length; i += piece)
        {
            var chunk = s.Feed(text.Substring(i, Math.Min(piece, text.Length - i)));
            r.Append(chunk.Reasoning);
            c.Append(chunk.Content);
        }
        var fin = s.Finish();
        r.Append(fin.Reasoning);
        c.Append(fin.Content);
        return (r.ToString(), c.ToString());
    }

    [Fact]
    public void EmptyFeed_ReturnsEmptyStringsNotNull()
    {
        // Special tokens decode to "" and the chat client feeds every token: a default chunk had null strings and threw in dotllm chat.
        foreach (IReasoningSplitter s in new IReasoningSplitter[] { new Inkling2Splitter(), new HarmonySplitter() })
        {
            var chunk = s.Feed("");
            Assert.Equal("", chunk.Reasoning);
            Assert.Equal("", chunk.Content);
            Assert.True(chunk.IsEmpty);
        }
    }

    [Fact]
    public void ThinkingGoesToReasoning_TextToContent_NoMarkerLeaks()
    {
        var (r, c, s) = Inkling2Splitter.Split(ThinkThenAnswer);
        Assert.Equal("The capital of France is Paris.", r);
        Assert.Equal("Paris", c);
        Assert.True(s.SawReasoning);
        Assert.DoesNotContain("<|", r + c);
    }

    [Fact]
    public void ReasoningRawLength_CoversThinkingMessageThroughItsTerminator()
    {
        var (_, _, s) = Inkling2Splitter.Split(ThinkThenAnswer);
        int expected = ("<|message_model|><|content_thinking|>The capital of France is Paris.<|end_message|>").Length;
        Assert.Equal(expected, s.ReasoningRawLength);
    }

    [Fact]
    public void TextOnly_AsWhenThePromptOpenedTheTextMessage_IsPlainContent()
    {
        // thinking off: the prompt ends <|message_model|><|content_text|>, the stop gate ends the turn at <|end_message|> (excluded from the text)
        var (r, c, s) = Inkling2Splitter.Split("Paris");
        Assert.Equal("", r);
        Assert.Equal("Paris", c);
        Assert.False(s.SawReasoning);
        Assert.Equal(-1, s.ReasoningRawLength);
    }

    [Fact]
    public void TextOnly_WithHeader_StripsTheHeader()
    {
        var (r, c, _) = Inkling2Splitter.Split("<|message_model|><|content_text|>Paris<|end_message|>");
        Assert.Equal("", r);
        Assert.Equal("Paris", c);
    }

    [Fact]
    public void UnclosedThinking_IsAllReasoning_ContentEmpty()
    {
        var (r, c, s) = Inkling2Splitter.Split("<|message_model|><|content_thinking|>hmm, let me think");
        Assert.Equal("hmm, let me think", r);
        Assert.Equal("", c);
        Assert.True(s.SawReasoning);
        Assert.True(s.ReasoningRawLength > 0);
    }

    [Fact]
    public void ThinkingTerminatedButAnswerNotStarted_IsReasoningOnly()
    {
        // what a generation that ended right after the thinking message (max_tokens) looks like
        var (r, c, _) = Inkling2Splitter.Split("<|message_model|><|content_thinking|>done<|end_message|>");
        Assert.Equal("done", r);
        Assert.Equal("", c);
    }

    [Fact]
    public void ToolCallMessage_IsPassedRawToContent()
    {
        const string call = "<|message_model|><|content_xml|>{\"name\":\"f\",\"args\":{}}<|end_message|>";
        var (r, c, _) = Inkling2Splitter.Split("<|message_model|><|content_thinking|>need f<|end_message|>" + call);
        Assert.Equal("need f", r);
        Assert.Equal(call, c);
    }

    [Fact]
    public void SeveralThinkingMessages_AreJoinedWithABlankLine()
    {
        var (r, c, _) = Inkling2Splitter.Split(
            "<|message_model|><|content_thinking|>one<|end_message|><|message_model|><|content_thinking|>two<|end_message|>"
            + "<|message_model|><|content_text|>x<|end_message|>");
        Assert.Equal("one\n\ntwo", r);
        Assert.Equal("x", c);
    }

    [Fact]
    public void EdgeWhitespaceOfABodyIsDropped_InteriorKept()
    {
        var (r, c, _) = Inkling2Splitter.Split(
            "<|message_model|><|content_thinking|>\n a  b \n<|end_message|><|message_model|><|content_text|>\n\nline1\nline2\n<|end_message|>");
        Assert.Equal("a  b", r);
        Assert.Equal("line1\nline2", c);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(5)]
    [InlineData(7)]
    [InlineData(16)]
    public void Streamed_EqualsOneShot_AnyChunking(int piece)
    {
        foreach (string text in new[]
                 {
                     ThinkThenAnswer,
                     "Paris",
                     "<|message_model|><|content_thinking|>\n a <b> b \n<|end_message|><|message_model|><|content_text|>\n\nl1\nl2 \n<|end_message|>",
                     "<|message_model|><|content_thinking|>one<|end_message|><|message_model|><|content_xml|>{\"a\":1}<|end_message|>",
                     "<|message_model|><|content_thinking|>cut off <|end_",
                 })
        {
            var (er, ec, _) = Inkling2Splitter.Split(text);
            var (r, c) = Streamed(text, piece);
            Assert.Equal(er, r);
            Assert.Equal(ec, c);
        }
    }

    [Fact]
    public void Streaming_NeverEmitsPartOfAMarker()
    {
        var s = new Inkling2Splitter();
        var all = new StringBuilder();
        foreach (char ch in ThinkThenAnswer)
        {
            var chunk = s.Feed(ch.ToString());
            all.Append(chunk.Reasoning).Append(chunk.Content);
            Assert.DoesNotContain('<', chunk.Reasoning + chunk.Content);
        }
        all.Append(s.Finish().Content);
        Assert.Equal("The capital of France is Paris.Paris", all.ToString());
    }

    [Fact]
    public void InReasoning_TracksTheThinkingMessage()
    {
        var s = new Inkling2Splitter();
        s.Feed("<|message_model|><|content_thinking|>abc");
        Assert.True(s.InReasoning);
        s.Feed("<|end_message|>");
        Assert.False(s.InReasoning);
    }

    [Fact]
    public void Detect_ReadsTheInklingTemplate_AndNotOtherFamilies()
    {
        const string inkling = "{{ rtok ~ '<|content_thinking|>' ~ r ~ '<|end_message|>' }}";
        Assert.Equal(ReasoningMarkup.Inkling2Message, ReasoningMarkups.Detect(inkling));
        Assert.Equal(ReasoningMarkup.Think, ReasoningMarkups.Detect("{{ '<think>' }}"));
        Assert.Equal(ReasoningMarkup.Inkling2Message, new JinjaChatTemplate(inkling, "", "").ReasoningMarkup);
        Assert.Equal("<|content_thinking|>", ReasoningMarkup.Inkling2Message.OpenTag());
        Assert.Equal("<|end_message|>", ReasoningMarkup.Inkling2Message.CloseTag());
    }
}
