using DotLLM.Tokenizers.ToolCallParsers;
using Xunit;

namespace DotLLM.Tests.Unit.Tokenizers.ToolCallParsers;

public class MistralToolCallParserTests
{
    private readonly MistralToolCallParser _parser = new();

    [Fact]
    public void TryParse_SingleElementArray()
    {
        const string text = """[TOOL_CALLS][{"name": "get_weather", "arguments": {"location": "Paris"}}]""";

        var calls = _parser.TryParse(text);

        Assert.NotNull(calls);
        Assert.Single(calls);
        Assert.Equal("get_weather", calls![0].FunctionName);
        Assert.Contains("Paris", calls[0].Arguments, StringComparison.Ordinal);
    }

    [Fact]
    public void TryParse_MultipleElements_ParallelCalls()
    {
        const string text = """
            [TOOL_CALLS][
              {"name": "get_weather", "arguments": {"location": "Paris"}},
              {"name": "get_time", "arguments": {"timezone": "CET"}}
            ]
            """;

        var calls = _parser.TryParse(text);

        Assert.NotNull(calls);
        Assert.Equal(2, calls!.Length);
        Assert.Equal("get_weather", calls[0].FunctionName);
        Assert.Equal("get_time", calls[1].FunctionName);
    }

    [Fact]
    public void TryParse_WithLeadingText()
    {
        const string text = """Sure, I'll check that. [TOOL_CALLS][{"name": "search", "arguments": {"q": "dotnet"}}]""";

        var calls = _parser.TryParse(text);

        Assert.NotNull(calls);
        Assert.Single(calls);
        Assert.Equal("search", calls![0].FunctionName);
    }

    [Fact]
    public void TryParse_NoMarker_ReturnsNull()
    {
        const string text = """[{"name": "get_weather", "arguments": {"location": "Paris"}}]""";

        var calls = _parser.TryParse(text);

        Assert.Null(calls);
    }

    [Fact]
    public void TryParse_NoToolCall_ReturnsNull()
    {
        const string text = "The weather is sunny today.";

        var calls = _parser.TryParse(text);

        Assert.Null(calls);
    }

    [Fact]
    public void TryParse_MalformedJson_ReturnsNull()
    {
        const string text = """[TOOL_CALLS]not json""";

        var calls = _parser.TryParse(text);

        Assert.Null(calls);
    }

    [Fact]
    public void IsToolCallStart_WithMarker_ReturnsTrue()
    {
        Assert.True(_parser.IsToolCallStart("Some text [TOOL_CALLS]"));
    }

    [Fact]
    public void IsToolCallStart_WithoutMarker_ReturnsFalse()
    {
        Assert.False(_parser.IsToolCallStart("Regular text"));
    }

    [Fact]
    public void TryParse_V3Format_FuncNameAndArgs()
    {
        // Mistral v3 format: [TOOL_CALLS]funcname[ARGS]{json}
        const string text = """[TOOL_CALLS]get_weather[ARGS]{"location": "Paris", "unit": "celsius"}""";

        var calls = _parser.TryParse(text);

        Assert.NotNull(calls);
        Assert.Single(calls);
        Assert.Equal("get_weather", calls![0].FunctionName);
        Assert.Contains("Paris", calls[0].Arguments, StringComparison.Ordinal);
    }

    [Fact]
    public void TryParse_V3Format_WithLeadingText()
    {
        const string text = """Sure, let me check. [TOOL_CALLS]get_time[ARGS]{"timezone": "CET"}""";

        var calls = _parser.TryParse(text);

        Assert.NotNull(calls);
        Assert.Single(calls);
        Assert.Equal("get_time", calls![0].FunctionName);
        Assert.Contains("CET", calls[0].Arguments, StringComparison.Ordinal);
    }

    // ── v3 parallel calls ([TOOL_CALLS]name[ARGS]{json} repeated; Mistral 5 Nano, #2466) ──

    [Fact]
    public void TryParse_V3_NonObjectArgument_ThenSecondCall()
    {
        const string text = """[TOOL_CALLS]echo[ARGS]"hello"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}""";

        var calls = _parser.TryParse(text);

        Assert.NotNull(calls);
        Assert.Equal(2, calls!.Length);
        Assert.Equal(("echo", "\"hello\"", "call_0"), (calls[0].FunctionName, calls[0].Arguments, calls[0].Id));
        Assert.Equal(("get_weather", """{"city": "Paris"}""", "call_1"), (calls[1].FunctionName, calls[1].Arguments, calls[1].Id));
    }

    [Fact]
    public void TryParse_V3_TextBetweenCalls_IsSkipped()
    {
        const string text = """[TOOL_CALLS]a[ARGS]{"k": 1} and then [TOOL_CALLS]b[ARGS]{"k": {"n": 2}}""";

        var calls = _parser.TryParse(text);

        Assert.NotNull(calls);
        Assert.Equal(2, calls!.Length);
        Assert.Equal(("a", """{"k": 1}"""), (calls[0].FunctionName, calls[0].Arguments));
        Assert.Equal(("b", """{"k": {"n": 2}}"""), (calls[1].FunctionName, calls[1].Arguments));
    }

    [Fact]
    public void TryParse_V3_MarkerInsideJsonString_IsNotASecondCall()
    {
        const string text = """[TOOL_CALLS]note[ARGS]{"text": "type [TOOL_CALLS]x[ARGS]{} to call \"x\" }"}""";

        var calls = _parser.TryParse(text);

        Assert.NotNull(calls);
        var call = Assert.Single(calls!);
        Assert.Equal("note", call.FunctionName);
        Assert.Equal("""{"text": "type [TOOL_CALLS]x[ARGS]{} to call \"x\" }"}""", call.Arguments);
    }

    [Fact]
    public void TryParse_V3_MarkerInsideJsonString_ThenRealSecondCall()
    {
        const string text = """[TOOL_CALLS]note[ARGS]{"text": "[TOOL_CALLS]"}[TOOL_CALLS]b[ARGS]{}""";

        var calls = _parser.TryParse(text);

        Assert.NotNull(calls);
        Assert.Equal(2, calls!.Length);
        Assert.Equal(("note", """{"text": "[TOOL_CALLS]"}"""), (calls[0].FunctionName, calls[0].Arguments));
        Assert.Equal(("b", "{}"), (calls[1].FunctionName, calls[1].Arguments));
    }
}
