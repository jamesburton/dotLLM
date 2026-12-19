using DotLLM.Tokenizers.ChatTemplates;
using Xunit;

namespace DotLLM.Tests.Unit.Tokenizers.ChatTemplates;

/// <summary>
/// Renders the Muse Glimmer 1.5 chat template (the GGUF's <c>tokenizer.chat_template</c>, verbatim) and compares it with transformers' own
/// renderer (<c>Fixtures/generate_muse_glimmer_render_cases.py</c>, #2405). The template uses the Jinja <c>sameas</c> test with an unparenthesised
/// argument (<c>d is sameas false</c>), which the parser rejected before #2405, so the load silently fell back to the plain transcript.
/// </summary>
public class JinjaMuseGlimmerReferenceRenderTests
{
    private const string Template = "muse-glimmer-chat-template.jinja";
    private const string Cases = "muse-glimmer-render-cases.json";

    public static IEnumerable<object[]> CaseNames() => ReferenceRenderCases.Names(Cases);

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void Render_MatchesTransformers(string caseName) => ReferenceRenderCases.AssertMatches(Template, Cases, caseName, viaChatTemplate: true);

    [Theory]
    [InlineData("{{ ['b','A','a','b'] | unique | join(',') }}", "b,A")]                          // case-insensitive by default, first wins
    [InlineData("{{ ['b','A','a','b'] | unique(case_sensitive=true) | join(',') }}", "b,A,a")]
    public void Unique_KeepsFirstOccurrences(string src, string expected)
    {
        var ast = new JinjaParser(new JinjaLexer(src).Tokenize()).Parse();
        Assert.Equal(expected, new JinjaEvaluator(new Dictionary<string, object?>()).Evaluate(ast));
    }

    [Theory]
    [InlineData("{{ x is sameas false }}", "true", "False")]
    [InlineData("{{ x is sameas false }}", "false", "True")]
    [InlineData("{{ x is not sameas false }}", "false", "False")]
    [InlineData("{{ x is sameas true }}", "false", "False")]
    [InlineData("{{ y is sameas none }}", "false", "True")]
    public void SameAs_IsIdentityOnSingletons(string src, string xJson, string expected)
    {
        var ctx = new Dictionary<string, object?> { ["x"] = xJson == "true", ["y"] = null };
        var ast = new JinjaParser(new JinjaLexer(src).Tokenize()).Parse();
        Assert.Equal(expected, new JinjaEvaluator(ctx).Evaluate(ast));
    }
}
