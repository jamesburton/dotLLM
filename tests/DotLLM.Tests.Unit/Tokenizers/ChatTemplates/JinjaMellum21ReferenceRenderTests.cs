using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tokenizers;
using DotLLM.Tokenizers.ChatTemplates;
using Xunit;

namespace DotLLM.Tests.Unit.Tokenizers.ChatTemplates;

/// <summary>
/// The JetBrains Mellum 2.1 Thinking chat template (ChatML + Hermes tool calls + <c>enable_thinking</c>; the GGUF's <c>tokenizer.chat_template</c>, verbatim)
/// against transformers' own renderer (<c>Fixtures/generate_mellum21_render_cases.py</c>, #2504). The template uses <c>namespace</c>, <c>messages[::-1]</c>,
/// string methods (<c>split/rstrip/lstrip/strip/startswith/endswith</c>), <c>is iterable</c>/<c>is mapping</c> tests and a macro; a parse failure
/// silently falls back to the plain transcript in the CLI, so the real-GGUF test also checks the factory returns a Jinja template.
/// </summary>
public class JinjaMellum21ReferenceRenderTests
{
    private const string Template = "mellum21-chat-template.jinja";
    private const string Cases = "mellum21-render-cases.json";

    public static IEnumerable<object[]> CaseNames() => ReferenceRenderCases.Names(Cases);

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void Render_MatchesTransformers(string caseName) => ReferenceRenderCases.AssertMatches(Template, Cases, caseName, viaChatTemplate: true);

    [Fact]
    public void Template_RendersNoBos_AddBosTokenIsFalse()
    {
        var t = new JinjaChatTemplate(ReferenceRenderCases.Fixture(Template), "<|endoftext|>", "<|im_end|>");
        string s = t.Apply([new ChatMessage { Role = "user", Content = "Hi" }], new ChatTemplateOptions { AddGenerationPrompt = true });
        Assert.DoesNotContain("<|endoftext|>", s, StringComparison.Ordinal);
        Assert.Equal("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", s);
    }

    [Fact]
    public void EnableThinkingFalse_ClosesAnEmptyThinkBlock_ThroughApply()
    {
        var t = new JinjaChatTemplate(ReferenceRenderCases.Fixture(Template), "<|endoftext|>", "<|im_end|>");
        string off = t.Apply([new ChatMessage { Role = "user", Content = "Hi" }], new ChatTemplateOptions { AddGenerationPrompt = true, EnableThinking = false });
        Assert.EndsWith("<|im_start|>assistant\n<think>\n\n</think>\n\n", off, StringComparison.Ordinal);
        string unset = t.Apply([new ChatMessage { Role = "user", Content = "Hi" }], new ChatTemplateOptions { AddGenerationPrompt = true });
        Assert.EndsWith("<|im_start|>assistant\n", unset, StringComparison.Ordinal);
    }

    /// <summary>The real GGUF's embedded template parses (a failure silently falls back to the plain transcript) and renders like the fixture.</summary>
    [SkippableFact]
    public void RealGguf_TemplateParses_AndMatchesFixtureRender()
    {
        var fx = TestFixtureResolver.ResolveFile("DOTLLM_MELLUM21_GGUF", "JetBrains", "Mellum2.1-12B-A2.5B-Thinking-GGUF", "Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf");
        Skip.IfNot(fx.Found, fx.SkipMessage("Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf (10.9 GB)"));
        var (md, _) = GgufHeaderOnly.Read(fx.Path!);
        var tok = GgufBpeTokenizerFactory.Load(md);
        var t = GgufChatTemplateFactory.TryCreate(md, tok, DotLLM.Core.Configuration.Architecture.Mellum);
        Assert.NotNull(t);
        Assert.IsType<JinjaChatTemplate>(t);
        Assert.Equal("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            t.Apply([new ChatMessage { Role = "user", Content = "Hi" }], new ChatTemplateOptions { AddGenerationPrompt = true, EnableThinking = false }));
    }

    /// <summary>Python <c>strip(chars)</c> trims the character SET only: before #2504 the argument was ignored and every whitespace was trimmed.</summary>
    [Theory]
    [InlineData("{{ x.strip('\\n') }}", "\n a \n", " a ")]
    [InlineData("{{ x.lstrip('\\n') }}", "\n a \n", " a \n")]
    [InlineData("{{ x.rstrip('\\n') }}", "\n a \n", "\n a ")]
    [InlineData("{{ x.strip('ab') }}", "abxba", "x")]
    [InlineData("{{ x.strip() }}", " \n a \n ", "a")]
    [InlineData("{{ x.strip('') }}", " a ", " a ")]
    public void StripWithChars_TrimsOnlyThatSet(string src, string x, string expected)
    {
        var ast = new JinjaParser(new JinjaLexer(src).Tokenize()).Parse();
        Assert.Equal(expected, new JinjaEvaluator(new Dictionary<string, object?> { ["x"] = x }).Evaluate(ast));
    }
}
