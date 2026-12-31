using System.Text;

namespace DotLLM.Tokenizers.Reasoning;

/// <summary>
/// Incremental splitter for the Inkling 2 / Neutrino-2 message stream (#2526). A reply is a sequence of messages, each
/// <c>&lt;|message_model|&gt;</c> (optionally followed by a name) <c>&lt;|content_KIND|&gt;</c> body <c>&lt;|end_message|&gt;</c>:
/// <list type="bullet">
/// <item><c>&lt;|content_thinking|&gt;</c> bodies go to the reasoning stream;</item>
/// <item><c>&lt;|content_text|&gt;</c> bodies go to the content stream;</item>
/// <item>any other kind (<c>&lt;|content_xml|&gt;</c> tool calls, ...) is passed <b>raw</b> to the content stream, header and terminator
/// included, so a downstream tool-call parser sees what it would on an unsplit output;</item>
/// <item>output that does not start with a header at all (the template already opened a text message, as it does with thinking off) is plain content.</item>
/// </list>
/// Like <see cref="ReasoningSplitter"/> it never emits part of a marker, drops whitespace at the edges of a message body, joins consecutive
/// messages of one stream with a blank line, and gives the same concatenation however the text is chunked.
/// </summary>
public sealed class Inkling2Splitter : IReasoningSplitter
{
    /// <summary>The message header token.</summary>
    public const string MessageHeader = "<|message_model|>";

    private const string HeaderPrefix = "<|message_";
    private const string ContentPrefix = "<|content_";
    private const string ThinkingKind = "thinking";
    private const string TextKind = "text";

    private enum Mode { Idle, Header, Body }
    private enum Kind { Content, Reasoning, Raw }

    private readonly StringBuilder _buf = new();
    private readonly StringBuilder _reasoningOut = new();
    private readonly StringBuilder _contentOut = new();
    private readonly StringBuilder _pendingWs = new();
    private Mode _mode = Mode.Idle;
    private Kind _kind;
    private bool _skipWs;
    private bool _anyOutput;
    private bool _sepReasoning, _sepContent;
    private bool _emittedReasoning, _emittedContent;
    private long _removed;                 // chars consumed from the front of _buf so far
    private long _reasoningRawEnd = -1;
    private bool _everInReasoning;

    /// <inheritdoc/>
    public bool InReasoning
        => (_mode == Mode.Body && _kind == Kind.Reasoning)
           || (_mode == Mode.Header && _buf.ToString().Contains(ContentPrefix + ThinkingKind + "|>", StringComparison.Ordinal));

    /// <inheritdoc/>
    public bool SawReasoning => _everInReasoning;

    /// <inheritdoc/>
    public long ReasoningRawLength => _reasoningRawEnd;

    /// <inheritdoc/>
    public ReasoningChunk Feed(string text)
    {
        if (text.Length == 0)
            return new ReasoningChunk("", "");
        _buf.Append(text);
        Process(final: false);
        return Drain();
    }

    /// <inheritdoc/>
    public ReasoningChunk Finish()
    {
        Process(final: true);
        return Drain();
    }

    /// <summary>One-shot split of a complete output.</summary>
    /// <param name="text">The generated text, markers included.</param>
    /// <returns>The reasoning, the content, and the finished splitter.</returns>
    public static (string Reasoning, string Content, Inkling2Splitter State) Split(string text)
    {
        var s = new Inkling2Splitter();
        var a = s.Feed(text);
        var b = s.Finish();
        return (a.Reasoning + b.Reasoning, a.Content + b.Content, s);
    }

    private ReasoningChunk Drain()
    {
        string r = _reasoningOut.Length == 0 ? "" : _reasoningOut.ToString();
        string c = _contentOut.Length == 0 ? "" : _contentOut.ToString();
        _reasoningOut.Clear();
        _contentOut.Clear();
        return new ReasoningChunk(r, c);
    }

    private void Consume(int count)
    {
        _buf.Remove(0, count);
        _removed += count;
    }

    private void Process(bool final)
    {
        while (true)
        {
            bool again = _mode switch
            {
                Mode.Idle => ProcessIdle(final),
                Mode.Header => ProcessHeader(final),
                _ => ProcessBody(final),
            };
            if (!again)
                return;
        }
    }

    private bool ProcessIdle(bool final)
    {
        string s = _buf.ToString();
        string t = s.TrimStart();
        if (t.Length == 0)
        {
            if (!final)
                return false;                       // undecided
            if (!_anyOutput)
                _contentOut.Append(s);              // whitespace-only generation: keep it, as the think splitter does
            Consume(s.Length);
            return false;
        }

        if (t.StartsWith(HeaderPrefix, StringComparison.Ordinal))
        {
            Consume(s.Length - t.Length);
            _mode = Mode.Header;
            return true;
        }

        if (!final && t.Length < HeaderPrefix.Length && HeaderPrefix.StartsWith(t, StringComparison.Ordinal))
            return false;                           // could still become a header

        // Not a message header (the template opened a text message itself, or a bare completion): plain answer text.
        Consume(s.Length - t.Length);
        BeginMessage(Kind.Content);
        return true;
    }

    // Header: <|message_model|>[name]<|content_KIND|>. Buffered until the content token completes, so no marker splits.
    private bool ProcessHeader(bool final)
    {
        string s = _buf.ToString();
        int c = s.IndexOf(ContentPrefix, StringComparison.Ordinal);
        int end = c < 0 ? -1 : s.IndexOf("|>", c + ContentPrefix.Length, StringComparison.Ordinal);
        int term = s.IndexOf(ReasoningMarkups.Inkling2EndMessage, StringComparison.Ordinal);

        // A terminator before any content token: an empty / aborted header. Drop it.
        if (term >= 0 && (c < 0 || term < c))
        {
            Consume(term + ReasoningMarkups.Inkling2EndMessage.Length);
            _mode = Mode.Idle;
            return true;
        }

        if (end < 0)
        {
            if (final)
                Consume(s.Length);                  // header never completed (cut off): nothing to route
            return false;
        }

        string kind = s.Substring(c + ContentPrefix.Length, end - c - ContentPrefix.Length);
        string header = s.Substring(0, end + 2);
        Consume(end + 2);
        Kind k = kind == ThinkingKind ? Kind.Reasoning : kind == TextKind ? Kind.Content : Kind.Raw;
        BeginMessage(k);
        if (k == Kind.Raw)
        {
            // Raw: everything from the header on, verbatim, so a tool-call parser sees the unsplit text.
            _contentOut.Append(header);
            _emittedContent = true;
            _anyOutput = true;
        }
        return true;
    }

    private void BeginMessage(Kind kind)
    {
        _mode = Mode.Body;
        _kind = kind;
        _skipWs = kind != Kind.Raw;
        _pendingWs.Clear();
        if (kind == Kind.Reasoning)
        {
            _everInReasoning = true;
            _sepReasoning = _emittedReasoning;
        }
        else if (kind == Kind.Content)
        {
            _sepContent = _emittedContent;
        }
    }

    private bool ProcessBody(bool final)
    {
        string s = _buf.ToString();
        int term = s.IndexOf(ReasoningMarkups.Inkling2EndMessage, StringComparison.Ordinal);
        int next = s.IndexOf(HeaderPrefix, StringComparison.Ordinal);       // a header with no terminator before it
        int stop = term >= 0 && (next < 0 || term < next) ? term : next;
        bool consumeTerm = stop >= 0 && stop == term;

        string body;
        if (stop >= 0)
        {
            body = s.Substring(0, stop);
        }
        else
        {
            int hold = final ? 0 : PartialMarkerSuffix(s);
            body = s.Substring(0, s.Length - hold);
        }

        EmitBody(body);

        if (stop >= 0)
        {
            int termLen = consumeTerm ? ReasoningMarkups.Inkling2EndMessage.Length : 0;
            Consume(stop + termLen);
            EndMessage(terminated: true, wroteTerminator: consumeTerm);
            _mode = Mode.Idle;
            return true;
        }

        Consume(body.Length);
        if (final)
        {
            EndMessage(terminated: false, wroteTerminator: false);
            _mode = Mode.Idle;
        }
        return false;
    }

    // Length of the longest suffix of s that is a proper prefix of a marker the body scan looks for.
    private static int PartialMarkerSuffix(string s)
    {
        int max = Math.Min(s.Length, ReasoningMarkups.Inkling2EndMessage.Length - 1);
        for (int len = max; len > 0; len--)
        {
            var tail = s.AsSpan(s.Length - len);
            if (ReasoningMarkups.Inkling2EndMessage.AsSpan().StartsWith(tail, StringComparison.Ordinal)
                || HeaderPrefix.AsSpan().StartsWith(tail, StringComparison.Ordinal))
                return len;
        }
        return 0;
    }

    private void EmitBody(string body)
    {
        if (body.Length == 0)
            return;
        if (_kind == Kind.Raw)
        {
            _contentOut.Append(body);
            return;
        }

        var sb = _kind == Kind.Reasoning ? _reasoningOut : _contentOut;
        foreach (char ch in body)
        {
            if (char.IsWhiteSpace(ch))
            {
                if (!_skipWs)
                    _pendingWs.Append(ch);          // cannot be un-sent: held until a non-whitespace char or dropped at the end
                continue;
            }
            if (_kind == Kind.Reasoning ? _sepReasoning : _sepContent)
            {
                sb.Append("\n\n");
                if (_kind == Kind.Reasoning) _sepReasoning = false; else _sepContent = false;
            }
            _skipWs = false;
            if (_pendingWs.Length > 0)
            {
                sb.Append(_pendingWs);
                _pendingWs.Clear();
            }
            sb.Append(ch);
            if (_kind == Kind.Reasoning) _emittedReasoning = true; else _emittedContent = true;
            _anyOutput = true;
        }
    }

    private void EndMessage(bool terminated, bool wroteTerminator)
    {
        if (_kind == Kind.Raw)
        {
            if (wroteTerminator)
                _contentOut.Append(ReasoningMarkups.Inkling2EndMessage);
        }
        else if (!terminated && _kind == Kind.Content)
        {
            _contentOut.Append(_pendingWs);         // a cut-off answer keeps the whitespace it had reached
        }
        _pendingWs.Clear();

        if (_kind == Kind.Reasoning)
        {
            // Raw length through the terminator (or everything fed when cut off), for counting reasoning tokens.
            _reasoningRawEnd = _removed + (terminated ? 0 : _buf.Length);
        }
    }
}
