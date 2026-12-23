using System.Text.Json;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Tokenizers;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.ChatTemplates;
using DotLLM.Tokenizers.ToolCallParsers;
using Xunit;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Tokenizers.ChatTemplates;

/// <summary>
/// Mistral 5 Nano (<c>nemochonk</c>, #2466) chat template (<c>nemochonk-chat-template.jinja</c>: the GGUF's embedded template, byte-identical to
/// llama.cpp's <c>mistralai-NemoChonk.jinja</c>) against transformers' compiler (<c>Fixtures/generate_nemochonk_render_cases.py</c>). Two arms: the raw
/// Jinja evaluator over the HF context, and <see cref="JinjaChatTemplate.Apply"/> over <see cref="ChatMessage"/> (what the server renders). Plus: the
/// rendered prompt carries its own <c>&lt;s&gt;</c> and the tokenizer does not add a second; tool calls the template renders parse back.
/// </summary>
public class JinjaNemoChonkReferenceRenderTests
{
    private const string Template = "nemochonk-chat-template.jinja";
    private const string Cases = "nemochonk-render-cases.json";

    public static IEnumerable<object[]> CaseNames() => ReferenceRenderCases.Names(Cases);

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void Evaluator_MatchesTransformers(string caseName) => ReferenceRenderCases.AssertMatches(Template, Cases, caseName, viaChatTemplate: true);

    /// <summary>The server path, for every case <see cref="ChatMessage"/> can express (string content, reasoning_content, tool calls/results, effort).</summary>
    [Theory]
    [InlineData("user_default")]
    [InlineData("system_user")]
    [InlineData("effort_low")]
    [InlineData("effort_max")]
    [InlineData("multi_turn")]
    [InlineData("consecutive_users_merge")]
    [InlineData("consecutive_systems")]
    [InlineData("assistant_reasoning_content")]
    [InlineData("tools_plain")]
    [InlineData("tools_only_first_user")]
    [InlineData("tool_call_roundtrip")]
    [InlineData("tool_call_parallel_results_reordered")]
    [InlineData("tool_call_unicode_args")]
    [InlineData("tool_call_then_answer")]
    public void Apply_MatchesTransformers(string caseName)
    {
        var c = Case(caseName);
        var (messages, options) = ToApi(c.GetProperty("context"));
        var t = new JinjaChatTemplate(ReferenceRenderCases.Fixture(Template), "<s>", "</s>");
        Assert.Equal(c.GetProperty("expected").GetString(), t.Apply(messages, options));
    }

    /// <summary>
    /// The template renders <c>&lt;s&gt;</c> itself and the vocab says add_bos: <see cref="ITokenizer.Encode"/> must not prepend a second BOS, and the
    /// control tokens of a rendered prompt must be single ids (llama.cpp parity on the same strings is in <see cref="NemoChonkTokenizerParityTests"/>).
    /// </summary>
    [SkippableFact]
    public void RenderedPrompt_HasExactlyOneBos_AndControlTokensAreSingleIds()
    {
        var fx = NemoChonkTokenizerParityTests.Vocab;
        Skip.IfNot(fx.Found, fx.SkipMessage("nemochonk-vocab-only.gguf"));
        using var gguf = GgufFile.Open(fx.Path!);
        var tok = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        var t = new JinjaChatTemplate(ReferenceRenderCases.Fixture(Template), "<s>", "</s>", tok);
        var (messages, options) = ToApi(Case("tool_call_roundtrip").GetProperty("context"));
        int[] ids = tok.Encode(t.Apply(messages, options));
        Assert.Equal(1, ids[0]);
        Assert.Equal(1, ids.Count(id => id == 1));
        foreach (string control in new[] { "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "</s>" })
        {
            int[] one = tok.EncodeRaw(control);
            Assert.True(one.Length == 1 && one[0] < 1000, $"{control} is not a single control id: [{string.Join(",", one)}]");
            Assert.Contains(one[0], ids);
        }
    }

    [Fact]
    public void ToolParser_IsMistral_AndReadsTheRenderedCallsBack()
    {
        var parser = ToolCallParserFactory.Create(Architecture.NemoChonk, ReferenceRenderCases.Fixture(Template));
        Assert.IsType<MistralToolCallParser>(parser);

        var (messages, options) = ToApi(Case("tool_call_parallel_results_reordered").GetProperty("context"));
        string text = new JinjaChatTemplate(ReferenceRenderCases.Fixture(Template), "<s>", "</s>").Apply(messages, options);
        // The assistant turn as the model emits it: after the last [/INST] up to </s>.
        int start = text.IndexOf("[/INST]", StringComparison.Ordinal) + "[/INST]".Length;
        string turn = text[start..text.IndexOf("</s>", start, StringComparison.Ordinal)];
        var calls = parser.TryParse(turn, options.Tools)?.ToArray();
        Assert.NotNull(calls);
        Assert.Equal(2, calls!.Length);
        Assert.All(calls, c => Assert.Equal("get_weather", c.FunctionName));
        using var a0 = JsonDocument.Parse(calls[0].Arguments);
        using var a1 = JsonDocument.Parse(calls[1].Arguments);
        Assert.Equal("Paris", a0.RootElement.GetProperty("city").GetString());
        Assert.Equal("Rome", a1.RootElement.GetProperty("city").GetString());
        Assert.Equal(2, a1.RootElement.GetProperty("days").GetInt32());
    }

    private static JsonElement Case(string name)
    {
        var doc = JsonDocument.Parse(ReferenceRenderCases.Fixture(Cases));
        return doc.RootElement.EnumerateArray().Single(e => e.GetProperty("name").GetString() == name).Clone();
    }

    /// <summary>Maps a fixture context (HF shape) to the server-side request types.</summary>
    private static (List<ChatMessage> Messages, ChatTemplateOptions Options) ToApi(JsonElement ctx)
    {
        var messages = new List<ChatMessage>();
        foreach (var m in ctx.GetProperty("messages").EnumerateArray())
        {
            ToolCall[]? calls = null;
            if (m.TryGetProperty("tool_calls", out var tcs))
                calls = tcs.EnumerateArray().Select(tc => new ToolCall(tc.GetProperty("id").GetString()!, tc.GetProperty("function").GetProperty("name").GetString()!,
                    tc.GetProperty("function").GetProperty("arguments").GetRawText())).ToArray();
            messages.Add(new ChatMessage
            {
                Role = m.GetProperty("role").GetString()!,
                Content = m.GetProperty("content").GetString() ?? "",
                ToolCalls = calls,
                ToolCallId = m.TryGetProperty("tool_call_id", out var id) ? id.GetString() : null,
                ReasoningContent = m.TryGetProperty("reasoning_content", out var rc) ? rc.GetString() : null,
            });
        }
        ToolDefinition[]? tools = null;
        if (ctx.TryGetProperty("tools", out var ts) && ts.GetArrayLength() > 0)
            tools = ts.EnumerateArray().Select(t =>
            {
                var f = t.GetProperty("function");
                return new ToolDefinition(f.GetProperty("name").GetString()!, f.GetProperty("description").GetString()!, f.GetProperty("parameters").GetRawText());
            }).ToArray();
        return (messages, new ChatTemplateOptions
        {
            Tools = tools,
            ReasoningEffort = ctx.TryGetProperty("reasoning_effort", out var e) ? e.GetString() : null,
        });
    }
}
