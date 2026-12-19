using System.Text.Json;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.ChatTemplates;
using DotLLM.Tokenizers.Reasoning;
using DotLLM.Tokenizers.ToolCallParsers;
using Xunit;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Tokenizers.ChatTemplates;

/// <summary>
/// Nemotron-Labs Cascade-3 30B-A3B chat template (#2432; <c>chat_template.jinja</c>, byte-identical to the community GGUF's embedded one) against
/// transformers' <c>apply_chat_template</c> (<c>Fixtures/generate_cascade3_render_cases.py</c>). Two arms: the raw Jinja evaluator over the HF context, and
/// <see cref="JinjaChatTemplate.Apply"/> over <see cref="ChatMessage"/>/<see cref="ToolDefinition"/> (what the server renders, including the JSON-string
/// tool arguments to dict step). Plus: the template names the Qwen3-Coder XML tool format, and dotLLM selects the parser that reads it.
/// </summary>
public class JinjaCascade3ReferenceRenderTests
{
    private const string Template = "cascade3-chat-template.jinja";
    private const string Cases = "cascade3-render-cases.json";
    private const string StrictCase = "tools_function_level_extra_key_strict";

    public static IEnumerable<object[]> CaseNames() => ReferenceRenderCases.Names(Cases);

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void Evaluator_MatchesTransformers(string caseName) => ReferenceRenderCases.AssertMatches(Template, Cases, caseName, viaChatTemplate: true);

    [SkippableTheory]
    [MemberData(nameof(CaseNames))]
    public void Apply_MatchesTransformers(string caseName)
    {
        // ToolDefinition carries name/description/parameters only; a function-level `strict` (OpenAI) is dropped before the template sees it.
        Skip.If(caseName == StrictCase, "ToolDefinition has no function-level extra keys");
        var c = Case(caseName);
        var ctx = c.GetProperty("context");
        var (messages, options) = ToApi(ctx);
        var t = new JinjaChatTemplate(ReferenceRenderCases.Fixture(Template), "<s>", "<|im_end|>");
        Assert.Equal(c.GetProperty("expected").GetString(), t.Apply(messages, options));
    }

    [Fact]
    public void Template_RendersNoBos_SoTheTokenizerAddsTheOnlyOne()
    {
        var t = new JinjaChatTemplate(ReferenceRenderCases.Fixture(Template), "<s>", "<|im_end|>");
        string s = t.Apply([new ChatMessage { Role = "user", Content = "Hi" }], new ChatTemplateOptions { AddGenerationPrompt = true });
        Assert.DoesNotContain("<s>", s, StringComparison.Ordinal);
        Assert.StartsWith("<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>", s, StringComparison.Ordinal);
    }

    /// <summary>
    /// The rendered prompt tokenizes (with the real vocabulary) to exactly HF's <c>apply_chat_template(tokenize=True)</c> ids, and
    /// <see cref="ITokenizer.Encode"/> adds one BOS in front of them (never two).
    /// </summary>
    [SkippableFact]
    public void RenderedPrompt_TokenizesLikeHf_WithExactlyOneBos()
    {
        var fx = TestFixtureResolver.ResolveFile(
            ["DOTLLM_CASCADE3_VOCAB_GGUF"], "nvidia", "Nemotron-Labs-Cascade-3-30B-A3B", ["cascade3-vocab-only.gguf"],
            [Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "cascade3-vocab")]);
        Skip.IfNot(fx.Found, fx.SkipMessage("cascade3-vocab-only.gguf"));
        using var gguf = GgufFile.Open(fx.Path!);
        var tok = GgufBpeTokenizerFactory.Load(gguf.Metadata);
        // the real factory path: guard tokenizer attached, as the server does
        var t = new JinjaChatTemplate(ReferenceRenderCases.Fixture(Template), "<s>", "<|im_end|>", tok);
        using var doc = JsonDocument.Parse(ReferenceRenderCases.Fixture(Cases));
        int checkedCases = 0;
        foreach (var c in doc.RootElement.EnumerateArray())
        {
            string name = c.GetProperty("name").GetString()!;
            if (name is "user_text_with_special_spellings" or StrictCase) continue; // guarded on purpose, covered by ChatControlTokenInjectionTests
            var (messages, options) = ToApi(c.GetProperty("context"));
            int[] want = c.GetProperty("expectedIds").EnumerateArray().Select(e => e.GetInt32()).ToArray();
            int[] got = tok.Encode(t.Apply(messages, options));
            Assert.True(got.Length == want.Length + 1 && got[0] == 1 && got.AsSpan(1).SequenceEqual(want), $"{name}: ids differ from HF (got {got.Length}, HF {want.Length} + BOS)");
            Assert.Equal(1, got.Count(id => id == 1));
            checkedCases++;
        }
        Assert.True(checkedCases >= 36);
    }

    [Fact]
    public void ToolParser_IsQwenXml_ForTheTemplate_OnNemotronHMoe()
    {
        var parser = ToolCallParserFactory.Create(Architecture.NemotronHMoe, ReferenceRenderCases.Fixture(Template));
        Assert.IsType<QwenXmlToolCallParser>(parser);
    }

    /// <summary>
    /// Whatever the template renders for an assistant's tool calls (the format it also asks the model to emit) is read back by the selected parser to
    /// the same call names and typed arguments: single, parallel, nested object/array arguments, multi-line strings, unicode, numbers and booleans.
    /// </summary>
    [Theory]
    [InlineData("tool_call_roundtrip")]
    [InlineData("tool_call_no_content")]
    [InlineData("tool_call_multiple_parallel")]
    [InlineData("tool_call_nested_args")]
    [InlineData("tool_call_unicode_args")]
    public void RenderedToolCalls_ParseBackToTheSameCalls(string caseName)
    {
        var ctx = Case(caseName).GetProperty("context");
        var (messages, options) = ToApi(ctx);
        var t = new JinjaChatTemplate(ReferenceRenderCases.Fixture(Template), "<s>", "<|im_end|>");
        string text = t.Apply(messages, options);

        var original = messages.Where(m => m.ToolCalls is not null).SelectMany(m => m.ToolCalls!).ToArray();
        // The assistant turn as the model would have produced it: everything after "<|im_start|>assistant\n" up to <|im_end|>.
        string turn = text[(text.IndexOf("<|im_start|>assistant\n", StringComparison.Ordinal) + "<|im_start|>assistant\n".Length)..];
        turn = turn[..turn.IndexOf("<|im_end|>", StringComparison.Ordinal)];
        var parser = ToolCallParserFactory.Create(Architecture.NemotronHMoe, ReferenceRenderCases.Fixture(Template));
        var parsed = parser.TryParse(turn, options.Tools)?.ToArray();
        Assert.NotNull(parsed);
        Assert.Equal(original.Length, parsed!.Length);
        for (int i = 0; i < original.Length; i++)
        {
            Assert.Equal(original[i].FunctionName, parsed[i].FunctionName);
            using var want = JsonDocument.Parse(original[i].Arguments);
            using var got = JsonDocument.Parse(parsed[i].Arguments);
            Assert.True(JsonEquals(want.RootElement, got.RootElement), $"call {i}: wanted {original[i].Arguments}, parser gave {parsed[i].Arguments}");
        }
    }

    /// <summary>
    /// Thinking is on by default: the generation prompt ends in an open <c>&lt;think&gt;</c>, so the server's splitter starts in reasoning; with
    /// <c>enable_thinking=false</c> the prompt ends in <c>&lt;think&gt;&lt;/think&gt;</c> and the output is all content. A tool call that follows the
    /// reasoning lands in content and parses.
    /// </summary>
    [Theory]
    [InlineData("user_default", true)]
    [InlineData("user_thinking_explicit_on", true)]
    [InlineData("user_thinking_off", false)]
    [InlineData("tool_call_single_result_gen", true)]
    [InlineData("tools_thinking_off", false)]
    public void ReasoningSplit_FollowsTheGenerationPrompt(string caseName, bool opensThinking)
    {
        string prompt = Case(caseName).GetProperty("expected").GetString()!;
        Assert.Equal(opensThinking, ReasoningFormats.PromptOpensThinking(prompt));
        Assert.Equal(ReasoningMarkup.Think, ReasoningMarkups.Detect(ReferenceRenderCases.Fixture(Template)));

        const string call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        string output = (opensThinking ? "need the weather</think>\n\n" : "") + "Checking.\n" + call;
        var (reasoning, content, _) = ReasoningSplitter.Split(output, startInReasoning: opensThinking);
        Assert.Equal(opensThinking ? "need the weather" : "", reasoning);
        Assert.StartsWith("Checking.", content, StringComparison.Ordinal);
        var parsed = ToolCallParserFactory.Create(Architecture.NemotronHMoe, ReferenceRenderCases.Fixture(Template)).TryParse(content);
        var one = Assert.Single(parsed!);
        Assert.Equal("get_weather", one.FunctionName);
        Assert.Contains("Paris", one.Arguments, StringComparison.Ordinal);
    }

    /// <summary>
    /// A function-level <c>strict</c> in an OpenAI request survives the real server path (JSON, source-generated context, <c>RequestConverter</c>) and renders as HF
    /// does; a request without it renders no <c>strict</c> element.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Strict_ReachesTheTemplate_ThroughTheServerPath(bool withStrict)
    {
        var c = Case(StrictCase);
        string tools = c.GetProperty("context").GetProperty("tools").GetRawText();
        if (!withStrict) tools = tools.Replace("\"strict\":true", "\"x\":1", StringComparison.Ordinal).Replace("\"strict\": true", "\"x\": 1", StringComparison.Ordinal);
        string json = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":" + tools + "}";
        var req = System.Text.Json.JsonSerializer.Deserialize(json, DotLLM.Server.ServerJsonContext.Default.ChatCompletionRequest)!;
        var defs = DotLLM.Server.RequestConverter.ToTools(req.Tools)!;
        Assert.Equal(withStrict ? true : (bool?)null, defs[0].Strict);

        var t = new JinjaChatTemplate(ReferenceRenderCases.Fixture(Template), "<s>", "<|im_end|>");
        string rendered = t.Apply([new ChatMessage { Role = "user", Content = "x" }], new ChatTemplateOptions { AddGenerationPrompt = true, Tools = defs });
        if (withStrict)
            Assert.Equal(c.GetProperty("expected").GetString(), rendered);
        else
            Assert.DoesNotContain("<strict>", rendered, StringComparison.Ordinal);
    }

    private static bool JsonEquals(JsonElement a, JsonElement b)
    {
        if (a.ValueKind != b.ValueKind)
            return a.ValueKind is JsonValueKind.True or JsonValueKind.False && b.ValueKind is JsonValueKind.True or JsonValueKind.False && a.GetBoolean() == b.GetBoolean();
        return a.ValueKind switch
        {
            JsonValueKind.Object => a.EnumerateObject().Count() == b.EnumerateObject().Count()
                && a.EnumerateObject().All(p => b.TryGetProperty(p.Name, out var o) && JsonEquals(p.Value, o)),
            JsonValueKind.Array => a.GetArrayLength() == b.GetArrayLength() && a.EnumerateArray().Zip(b.EnumerateArray()).All(z => JsonEquals(z.First, z.Second)),
            JsonValueKind.Number => a.GetDouble() == b.GetDouble(),
            JsonValueKind.String => a.GetString() == b.GetString(),
            _ => true,
        };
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
            string? content = m.GetProperty("content").ValueKind == JsonValueKind.Null ? "" : m.GetProperty("content").GetString();
            messages.Add(new ChatMessage
            {
                Role = m.GetProperty("role").GetString()!,
                Content = content!,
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
        var kwargs = new Dictionary<string, JsonElement>();
        foreach (string k in new[] { "truncate_history_thinking", "render_tool_as_user" })
            if (ctx.TryGetProperty(k, out var v)) kwargs[k] = v.Clone();
        return (messages, new ChatTemplateOptions
        {
            AddGenerationPrompt = ctx.TryGetProperty("add_generation_prompt", out var g) && g.GetBoolean(),
            Tools = tools,
            EnableThinking = ctx.TryGetProperty("enable_thinking", out var et) ? et.GetBoolean() : null,
            TemplateKwargs = kwargs,
        });
    }
}
