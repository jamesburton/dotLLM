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
internal sealed record E8Parts(int[] Prefix, IReadOnlyList<(int Message, int[] Tokens)> Messages, int[] Query, int[] Continuation, int MaskCount, int RewrittenCuts = 0);

/// <summary>Renders a transcript with the model's chat template into per-message token segments.</summary>
internal static class E8Context
{
    public const int SubChunkTokens = 512;
    private const int MaskCapForPlainAnswers = 32;
    private const string EmptyThink = "<think>\n\n</think>\n\n";

    private static int CommonPrefix(string a, string b)
    {
        int d = 0;
        while (d < a.Length && d < b.Length && a[d] == b[d]) d++;
        return d;
    }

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
            template.Apply(msgs, new ChatTemplateOptions { AddGenerationPrompt = genPrompt, Tools = defs, EnableThinking = Environment.GetEnvironmentVariable("E8_ENABLE_THINKING") is { } et ? bool.Parse(et) : null });

        // Boundaries come from the request's own render (with generation prompt): bound[i] = how far the render of the first i
        // messages agrees with it. Templates may rewrite a message once later ones exist (Qwen3 drops the empty think block of an
        // assistant message that is no longer last): the rewritten tail then belongs to the NEXT segment, so every segment is a
        // slice of the real render and the pieces concatenate to it exactly.
        string withPrompt = Render(all, genPrompt: true);
        var bound = new int[n + 1];
        int rewritten = 0;
        for (int i = 1; i <= n; i++)
        {
            string cutI = Render(all.Take(i).ToList(), genPrompt: false);
            int d = CommonPrefix(cutI, withPrompt);
            if (d < cutI.Length) rewritten++;
            // Qwen3 templates add an empty think block to the assistant message while it is the LAST one. A tool call starts with the
            // same "<t" as "<think>", so the plain diff would stop inside "<tool_call>": drop the template-added block first, so the
            // boundary falls after the whole message.
            if (d < cutI.Length && all[i - 1].Role == "assistant")
            {
                int th = cutI.IndexOf(EmptyThink, Math.Max(0, d - EmptyThink.Length), StringComparison.Ordinal);
                if (th >= 0 && th <= d)
                {
                    cutI = cutI.Remove(th, EmptyThink.Length);
                    d = CommonPrefix(cutI, withPrompt);
                }
            }
            bound[i] = Math.Max(bound[i - 1], d);
            if (i < n && bound[i] == bound[i - 1])
                throw new InvalidDataException($"message boundary {i} of '{t.Id}' is ill-defined: the template rewrites the render from char {d} on");
        }
        var full = new List<ChatMessage>(all) { t.Next.ToChat() };
        string afterNext = Render(full, genPrompt: false);
        if (!afterNext.StartsWith(withPrompt, StringComparison.Ordinal))
            throw new InvalidDataException($"the assistant turn is not appended after the generation prompt in '{t.Id}'");

        // The rendered prompt carries the template's own control tokens (<|im_start|> ...): encode them as the server does. The production
        // chunk encoder (ChunkTokenization) neutralises specials in untrusted text, which here would inflate the prompt ~4% and shift every position.
        int[] Tok(string text) => text.Length == 0 ? [] : tokenizer.EncodeRaw(text);
        int[] prefix = Tok(withPrompt[..bound[1]]);
        var messages = new List<(int, int[])>();
        for (int i = 2; i <= n - 1; i++) // messages 1..n-2 of the transcript (all[1..n-2]); the last message is the query
        {
            string seg = withPrompt[bound[i - 1]..bound[i]];
            int[] segIds = Tok(seg);
            for (int s0 = 0; s0 < segIds.Length; s0 += SubChunkTokens)
                messages.Add((i - 1, segIds[s0..Math.Min(segIds.Length, s0 + SubChunkTokens)]));
        }
        int[] query = Tok(withPrompt[bound[n - 1]..]);
        string contText = afterNext[withPrompt.Length..];
        // Qwen3 templates prepend an empty think block to the LAST assistant message; the model never generated it (the generation prompt
        // does not contain it), so scoring it would add a forced, impossible prefix. Score what the model actually emitted.
        if (!(t.Next.Content ?? "").Contains("<think>", StringComparison.Ordinal) && contText.StartsWith(EmptyThink, StringComparison.Ordinal))
            contText = contText[EmptyThink.Length..];
        // Templates close a turn with "<|im_end|>" plus a newline, but the model stops at <|im_end|>: the newline is template layout it never emits (TwIL).
        if (contText.EndsWith("<|im_end|>\n", StringComparison.Ordinal)) contText = contText[..^1];
        int[] continuation = Tok(contText);
        if (Environment.GetEnvironmentVariable("E8_DUMP_DIR") is { Length: > 0 } dd)
        {
            File.WriteAllText(Path.Combine(dd, t.Id + ".prompt.txt"), withPrompt);
            File.WriteAllText(Path.Combine(dd, t.Id + ".cont.txt"), contText);
            File.WriteAllText(Path.Combine(dd, t.Id + ".counts.txt"), $"whole={Tok(withPrompt).Length} parts={prefix.Length + messages.Sum(x => x.Item2.Length) + query.Length}");
        }
        // The pieces must tokenize exactly like the whole render, otherwise the harness prompt is not the prompt the server sees
        // (a boundary inside a multi-char token, or a token spanning two messages): refuse the instance rather than score it.
        int[] whole = Tok(withPrompt);
        int partsLen = prefix.Length + messages.Sum(x => x.Item2.Length) + query.Length;
        if (partsLen != whole.Length || !prefix.Concat(messages.SelectMany(x => x.Item2)).Concat(query).SequenceEqual(whole))
            throw new InvalidDataException($"the per-message token pieces of '{t.Id}' ({partsLen} tokens) do not equal the tokenization of the whole render ({whole.Length} tokens)");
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
        return new E8Parts(prefix, messages, query, continuation, Math.Max(mask, 1), rewritten);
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
