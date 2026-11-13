using DotLLM.ChunkReuse;
using DotLLM.ChunkReuse.CodeCorpus;
using DotLLM.Tokenizers;

namespace ChunkKvLab;

/// <summary>A transcript rendered into token segments under one prefix.</summary>
/// <param name="Prefix">System message (with the tool block when the template puts it there).</param>
/// <param name="Messages">History message chunks in order (message index, token ids); a long message is sub-chunked at 512 tokens.</param>
/// <param name="Query">Fresh tail: the last message plus the generation prompt.</param>
/// <param name="Continuation">The recorded assistant turn as the template renders it.</param>
/// <param name="MaskCount">Leading continuation tokens that count as the tool call / answer proper.</param>
internal sealed record E8Parts(int[] Prefix, IReadOnlyList<(int Message, int[] Tokens)> Messages, int[] Query, int[] Continuation, int MaskCount);

/// <summary>Renders a transcript with the model's chat template into per-message token segments.</summary>
internal static class E8Context
{
    public const int SubChunkTokens = 512;
    private const int MaskCapForPlainAnswers = 32;

    /// <exception cref="InvalidDataException">The template is not append-only (a later render changes an earlier one), so message
    /// boundaries are not well defined for this transcript.</exception>
    public static E8Parts Build(IChatTemplate template, ITokenizer tokenizer, string system, IReadOnlyList<E8Tool> tools, E8Transcript t)
    {
        ArgumentNullException.ThrowIfNull(template);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(t);
        ToolDefinition[]? defs = tools.Count == 0 ? null : tools.Select(x => x.ToDefinition()).ToArray();
        var all = new List<ChatMessage> { new() { Role = "system", Content = system } };
        all.AddRange(t.Messages.Select(m => m.ToChat()));
        int n = all.Count;

        string Render(IReadOnlyList<ChatMessage> msgs, bool genPrompt) =>
            template.Apply(msgs, new ChatTemplateOptions { AddGenerationPrompt = genPrompt, Tools = defs });

        var cut = new string[n + 1]; // cut[i] = render of the first i messages (no generation prompt); cut[0] = ""
        cut[0] = "";
        for (int i = 1; i <= n; i++)
        {
            cut[i] = Render(all.Take(i).ToList(), genPrompt: false);
            if (!cut[i].StartsWith(cut[i - 1], StringComparison.Ordinal))
                throw new InvalidDataException($"chat template is not append-only at message {i} of '{t.Id}'");
        }
        string withPrompt = Render(all, genPrompt: true);
        if (!withPrompt.StartsWith(cut[n], StringComparison.Ordinal))
            throw new InvalidDataException($"generation prompt is not appended to the render of '{t.Id}'");
        var full = new List<ChatMessage>(all) { t.Next.ToChat() };
        string afterNext = Render(full, genPrompt: false);
        if (!afterNext.StartsWith(withPrompt, StringComparison.Ordinal))
            throw new InvalidDataException($"the assistant turn is not appended after the generation prompt in '{t.Id}'");

        int[] Tok(string text) => text.Length == 0 ? [] : ChunkTokenization.Encode(tokenizer, text);
        int[] prefix = Tok(cut[1]);
        var chunker = new LinesChunker(tokenizer, SubChunkTokens);
        var messages = new List<(int, int[])>();
        for (int i = 2; i <= n - 1; i++) // messages 1..n-2 of the transcript (all[1..n-2]); the last message is the query
        {
            string seg = cut[i][cut[i - 1].Length..];
            foreach (Chunk ch in chunker.Chunk(new SourceFile($"m{i - 1}", seg)))
                messages.Add((i - 1, ch.TokenIds));
        }
        int[] query = Tok(withPrompt[cut[n - 1].Length..]);
        string contText = afterNext[withPrompt.Length..];
        int[] continuation = Tok(contText);
        int mask;
        if (t.Next.ToolCalls is { Count: > 0 })
        {
            int end = contText.LastIndexOf('}');
            mask = end < 0 ? continuation.Length : Math.Min(continuation.Length, Tok(contText[..(end + 1)]).Length);
        }
        else
        {
            mask = Math.Min(continuation.Length, MaskCapForPlainAnswers);
        }
        return new E8Parts(prefix, messages, query, continuation, Math.Max(mask, 1));
    }

    /// <summary>Builds the E8 case for one transcript: OLD parts under the recorded prefix, NEW parts under the edited one.
    /// Throws <see cref="InvalidDataException"/> when the history tokens differ between the two (the template mixes the prefix
    /// into message text), so only genuinely reusable instances are scored.</summary>
    public static E8Case BuildCase(IChatTemplate template, ITokenizer tokenizer, E8Transcript t, string edit)
    {
        E8Parts old = Build(template, tokenizer, t.System, t.Tools, t);
        (string sys, List<E8Tool> tools) = E8Edits.Apply(edit, t.System, t.Tools);
        E8Parts edited = Build(template, tokenizer, sys, tools, t);
        if (old.Messages.Count != edited.Messages.Count
            || old.Messages.Zip(edited.Messages).Any(p => !p.First.Tokens.AsSpan().SequenceEqual(p.Second.Tokens)))
            throw new InvalidDataException($"history tokens of '{t.Id}' change with the prefix edit '{edit}'");
        return new E8Case($"{t.Id}/{edit}", old.Prefix, edited.Prefix, edited.Messages.Select(m => m.Tokens).ToArray(), edited.Query,
            edited.Continuation, edited.MaskCount);
    }
}
