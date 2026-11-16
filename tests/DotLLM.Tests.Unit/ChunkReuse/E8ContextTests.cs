using System.Text;
using System.Text.Json;
using ChunkKvLab;
using DotLLM.Tokenizers;
using Xunit;

namespace DotLLM.Tests.Unit.ChunkReuse;

/// <summary>E8 transcript segmentation and prefix edits, on a fake append-only chat template and the char tokenizer.</summary>
public sealed class E8ContextTests
{
    /// <summary>Renders <c>&lt;|role|&gt;content&lt;|end|&gt;</c> per message; the tool block is part of the system message.</summary>
    private sealed class FakeTemplate(bool appendOnly = true) : IChatTemplate
    {
        public string Apply(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options)
        {
            var sb = new StringBuilder();
            if (!appendOnly && messages.Count >= 4) sb.Append("[long conversation]"); // rewrites the start once the history grows
            foreach (ChatMessage m in messages)
            {
                sb.Append("<|").Append(m.Role).Append("|>").Append(m.Content);
                if (m.Role == "system" && options.Tools is { Length: > 0 })
                    sb.Append("\nTOOLS:").Append(string.Join(';', options.Tools.Select(t => t.Name + "=" + t.Description)));
                if (m.ToolCalls is { Length: > 0 })
                    sb.Append(string.Join("", m.ToolCalls.Select(c => $"CALL {c.FunctionName}{{{c.Arguments}}}")));
                sb.Append("<|end|>");
            }
            if (options.AddGenerationPrompt) sb.Append("<|assistant|>");
            return sb.ToString();
        }
    }

    private static E8Transcript Transcript() => new()
    {
        Id = "t1",
        System = "You are an agent.",
        Tools = [new E8Tool { Name = "read_file", Description = "Reads a file", Parameters = JsonDocument.Parse("{}").RootElement.Clone() },
                 new E8Tool { Name = "grep", Description = "Searches", Parameters = JsonDocument.Parse("{}").RootElement.Clone() }],
        Messages =
        [
            new E8Message { Role = "user", Content = "find Foo" },
            new E8Message { Role = "assistant", Content = "", ToolCalls = [new E8ToolCall { Id = "1", Name = "grep", Arguments = "{\"q\":\"Foo\"}" }] },
            new E8Message { Role = "tool", Content = "a.cs:3: class Foo", ToolCallId = "1" },
        ],
        Next = new E8Message { Role = "assistant", Content = "", ToolCalls = [new E8ToolCall { Id = "2", Name = "read_file", Arguments = "{\"p\":\"a.cs\"}" }] },
    };

    [Fact]
    public void Build_SplitsPrefixHistoryQueryAndContinuation_AndConcatenatesToTheFullRender()
    {
        var tok = new CharTokenizer();
        E8Transcript t = Transcript();
        E8Parts p = E8Context.Build(new FakeTemplate(), tok, t.System, t.Tools, t);

        Assert.StartsWith("<|system|>You are an agent.", tok.Decode(p.Prefix), StringComparison.Ordinal);
        Assert.Contains("TOOLS:read_file=Reads a file;grep=Searches", tok.Decode(p.Prefix), StringComparison.Ordinal);
        Assert.Equal(2, p.Messages.Count); // user + assistant call are history; the tool result is the query
        Assert.Equal("<|user|>find Foo<|end|>", tok.Decode(p.Messages[0].Tokens));
        Assert.Contains("CALL grep", tok.Decode(p.Messages[1].Tokens), StringComparison.Ordinal);
        Assert.Equal("<|tool|>a.cs:3: class Foo<|end|><|assistant|>", tok.Decode(p.Query));
        Assert.Contains("CALL read_file", tok.Decode(p.Continuation), StringComparison.Ordinal);
        Assert.True(p.MaskCount >= 1 && p.MaskCount <= p.Continuation.Length);
        // The mask ends at the closing brace of the arguments (the template end token is not part of it).
        Assert.EndsWith("}", tok.Decode(p.Continuation.AsSpan(0, p.MaskCount)), StringComparison.Ordinal);

        string all = tok.Decode(p.Prefix) + string.Concat(p.Messages.Select(m => tok.Decode(m.Tokens))) + tok.Decode(p.Query);
        string full = new FakeTemplate().Apply(
            [new ChatMessage { Role = "system", Content = t.System }, .. t.Messages.Select(m => m.ToChat())],
            new ChatTemplateOptions { AddGenerationPrompt = true, Tools = t.Tools.Select(x => x.ToDefinition()).ToArray() });
        Assert.Equal(full, all);
    }

    [Fact]
    public void Build_TemplateThatRewritesEarlierText_Throws()
    {
        E8Transcript t = Transcript();
        Assert.Throws<InvalidDataException>(() => E8Context.Build(new FakeTemplate(appendOnly: false), new CharTokenizer(), t.System, t.Tools, t));
    }

    /// <summary>Like Qwen3-Instruct-2507: an assistant message carries an empty think block only while it is the LAST message.</summary>
    private sealed class QwenLikeTemplate : IChatTemplate
    {
        public string Apply(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options)
        {
            var sb = new StringBuilder();
            for (int i = 0; i < messages.Count; i++)
            {
                ChatMessage m = messages[i];
                sb.Append("<|").Append(m.Role).Append("|>");
                if (m.Role == "assistant" && i == messages.Count - 1) sb.Append("<think>\n\n</think>\n\n");
                sb.Append(m.Content);
                if (m.ToolCalls is { Length: > 0 }) sb.Append(string.Join("", m.ToolCalls.Select(c => $"CALL {c.FunctionName}{{{c.Arguments}}}")));
                sb.Append("<|end|>");
            }
            if (options.AddGenerationPrompt) sb.Append("<|assistant|>");
            return sb.ToString();
        }
    }

    [Fact]
    public void Build_TemplateThatDropsAnEarlierThinkBlock_StillConcatenatesToTheRealRender_AndCountsTheRewrite()
    {
        var tok = new CharTokenizer();
        E8Transcript t = Transcript();
        E8Parts p = E8Context.Build(new QwenLikeTemplate(), tok, t.System, t.Tools, t);

        string full = new QwenLikeTemplate().Apply(
            [new ChatMessage { Role = "system", Content = t.System }, .. t.Messages.Select(m => m.ToChat())],
            new ChatTemplateOptions { AddGenerationPrompt = true, Tools = t.Tools.Select(x => x.ToDefinition()).ToArray() });
        string all = tok.Decode(p.Prefix) + string.Concat(p.Messages.Select(m => tok.Decode(m.Tokens))) + tok.Decode(p.Query);
        Assert.Equal(full, all);
        Assert.DoesNotContain("<think>", all, StringComparison.Ordinal); // the real request render has no think block here
        Assert.True(p.RewrittenCuts > 0, "the rewrite was not detected");
        Assert.All(p.Messages, m => Assert.NotEmpty(m.Tokens));
    }

    [Fact]
    public void Build_TheTemplateAddedEmptyThinkBlockOfTheLastTurn_IsNotPartOfTheScoredContinuation()
    {
        var tok = new CharTokenizer();
        E8Transcript t = Transcript();
        E8Parts p = E8Context.Build(new QwenLikeTemplate(), tok, t.System, t.Tools, t);
        string cont = tok.Decode(p.Continuation);
        Assert.DoesNotContain("<think>", cont, StringComparison.Ordinal); // the model never emitted it
        Assert.StartsWith("CALL", cont, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("none", false)]
    [InlineData("sys_small", true)]
    [InlineData("sys_large", true)]
    [InlineData("tools", true)]
    public void BuildCase_PrefixEditChangesOnlyThePrefix(string edit, bool prefixChanges)
    {
        E8Transcript t = Transcript();
        E8Case c = E8Context.BuildCase(new FakeTemplate(), new CharTokenizer(), t, edit);
        Assert.Equal(prefixChanges, !c.OldPrefix.AsSpan().SequenceEqual(c.NewPrefix));
        Assert.Equal(2, c.Chunks.Length);
        Assert.NotEmpty(c.Query);
        Assert.NotEmpty(c.Continuation);
    }

    /// <summary>A template whose message text depends on the system prompt (the prefix leaks into the history).</summary>
    private sealed class LeakyTemplate : IChatTemplate
    {
        public string Apply(IReadOnlyList<ChatMessage> messages, ChatTemplateOptions options)
        {
            string sys = messages[0].Content;
            var sb = new StringBuilder();
            foreach (ChatMessage m in messages)
                sb.Append("<|").Append(m.Role).Append("|>").Append(m.Role == "system" ? m.Content : $"[{sys.Length}]{m.Content}").Append("<|end|>");
            if (options.AddGenerationPrompt) sb.Append("<|assistant|>");
            return sb.ToString();
        }
    }

    [Fact]
    public void BuildCase_HistoryThatChangesWithThePrefix_IsRejected_AndAnUnchangedPrefixIsAccepted()
    {
        E8Transcript t = Transcript();
        Assert.Throws<InvalidDataException>(() => E8Context.BuildCase(new LeakyTemplate(), new CharTokenizer(), t, "sys_small"));
        E8Case control = E8Context.BuildCase(new LeakyTemplate(), new CharTokenizer(), t, "none"); // same prefix: nothing leaks
        Assert.Equal(2, control.Chunks.Length);
    }

    [Fact]
    public void ToolsEdit_ReversesTheList_AndExtendsTheFirstDescription_WithoutMutatingTheInput()
    {
        E8Transcript t = Transcript();
        (string sys, List<E8Tool> tools) = E8Edits.Apply("tools", t.System, t.Tools);
        Assert.Equal(t.System, sys);
        Assert.Equal(["grep", "read_file"], tools.Select(x => x.Name));
        Assert.Equal("Searches (read-only)", tools[0].Description);
        Assert.Equal("Searches", t.Tools[1].Description); // original untouched
    }

    [Fact]
    public void LongMessage_IsSubChunkedAt512Tokens_AndStillConcatenates()
    {
        E8Transcript t = Transcript();
        t.Messages[2].Content = string.Join("\n", Enumerable.Range(0, 400).Select(i => $"line {i} of the tool result"));
        var tok = new CharTokenizer();
        E8Parts p = E8Context.Build(new FakeTemplate(), tok, t.System, t.Tools, t);
        // history = user + assistant call; the long tool result is the query here, so move it into history by adding a user turn.
        t.Messages.Add(new E8Message { Role = "user", Content = "next" });
        p = E8Context.Build(new FakeTemplate(), tok, t.System, t.Tools, t);
        Assert.Equal(512, E8Context.SubChunkTokens);
        Assert.All(p.Messages, m => Assert.True(m.Tokens.Length <= 512));
        Assert.True(p.Messages.Count(m => m.Message == 3) > 1, "the long tool result was not split");
        string rebuilt = string.Concat(p.Messages.Where(m => m.Message == 3).Select(m => tok.Decode(m.Tokens)));
        Assert.Equal("<|tool|>" + t.Messages[2].Content + "<|end|>", rebuilt);
    }
}
