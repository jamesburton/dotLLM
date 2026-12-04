using DotLLM.Models.Gguf;
using DotLLM.Tokenizers.ChatTemplates;
using Xunit;

namespace DotLLM.Tests.Unit.Tokenizers.ChatTemplates;

/// <summary>
/// The Jinja <c>sort</c> filter that Qwen4-35B-A3B's chat template uses (<c>order.pending | sort(attribute='position')</c>); without it every chat request
/// answered "Unknown filter: sort" (#2229).
/// </summary>
public class JinjaSortFilterTests
{
    private static string Eval(string template, Dictionary<string, object?>? vars = null)
    {
        var ast = new JinjaParser(new JinjaLexer(template).Tokenize()).Parse();
        return new JinjaEvaluator(vars ?? new Dictionary<string, object?>(StringComparer.Ordinal)).Evaluate(ast);
    }

    [Theory]
    [InlineData("{{ [3,1,2] | sort | join(',') }}", "1,2,3")]
    [InlineData("{{ [3,1,2] | sort(reverse=true) | join(',') }}", "3,2,1")]
    [InlineData("{{ ['b','A','c'] | sort | join(',') }}", "A,b,c")]
    [InlineData("{{ ['b','A','c'] | sort(case_sensitive=true) | join(',') }}", "A,b,c")]
    [InlineData("{{ ['b','B','a'] | sort | join(',') }}", "a,b,B")]   // case-insensitive, stable: b before B
    [InlineData("{% for x in [{'position': 2, 'm': 'c'}, {'position': 0, 'm': 'a'}, {'position': 1, 'm': 'b'}] | sort(attribute='position') %}{{ x.m }}{% endfor %}", "abc")]
    [InlineData("{% for x in [{'position': 1, 'm': 'first'}, {'position': 1, 'm': 'second'}, {'position': 0, 'm': 'zero'}] | sort(attribute='position') %}{{ x.m }} {% endfor %}", "zero first second ")]
    public void Sort_OrdersLikeJinja(string template, string expected) => Assert.Equal(expected, Eval(template));

    [SkippableFact]
    public void Qwen4_ChatTemplate_FromTheRealGguf_RendersAUserTurn()
    {
        string? gguf = Qwen4TokenizerParityTests.FindShard();
        Skip.If(gguf is null, "Qwen4-35B-A3B first shard not in the HF cache");
        var (md, _) = GgufHeaderOnly.Read(gguf!);
        string template = md.GetStringOrDefault("tokenizer.chat_template");
        Assert.NotEmpty(template);
        var vars = new Dictionary<string, object?>(StringComparer.Ordinal)
        {
            ["messages"] = new List<object?> { new Dictionary<string, object?> { ["role"] = "user", ["content"] = "Hi" } },
            ["add_generation_prompt"] = true,
        };
        string text = Eval(template, vars);
        Assert.Contains("<|im_start|>user\nHi<|im_end|>", text);
        Assert.Contains("<|im_start|>assistant", text);
    }
}
