using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using DotLLM.Server.Models;
using DotLLM.Tokenizers;

namespace DotLLM.Server.ChunkCache;

/// <summary>
/// Parses and validates the <c>chunk_cache</c> annotations of a chat request (spec §5.1–5.3, §5.8; contract
/// <c>docs/contracts/chunk-cache-v1</c>). It reads only the request: no store, no tokenizer, no reuse. Every accepted
/// span is checked against the text the server received (UTF-8 byte range on character boundaries, hash recomputed
/// over the decoded text) and mapped to the engine message it lands in.
/// </summary>
/// <remarks>
/// <para>
/// <b>Surfaces (ruling 19).</b> OpenAI: string <c>content</c> only, through the manifest (<c>part: 0</c>); array
/// content never reaches the parser (model binding refuses it). Anthropic: an inline <c>chunk</c> on a <c>text</c> block
/// (also on a text block inside a <c>tool_result</c>'s content array) and the manifest (a top-level <c>text</c> block,
/// or a <c>tool_result</c> with string content). Engine positions come from
/// <see cref="AnthropicConverter"/> itself (<see cref="AnthropicTextOrigins"/>), so the <c>'\n'</c> joins and the
/// <c>tool_result</c> split are the converter's, not a copy.
/// </para>
/// <para>
/// <b>Defects.</b> Each dropped annotation records one defect (the first found). Non-strict: a warning per code with a
/// count, and the span is plain text. Strict: <see cref="ParsedChunkRequest.Error"/> is the first defect in document
/// order (ruling 4), request-level defects first. Warnings-only codes never become errors.
/// </para>
/// </remarks>
public static class ChunkAnnotationParser
{
    /// <summary>Parses an OpenAI <c>/v1/chat/completions</c> request.</summary>
    /// <param name="request">The bound request.</param>
    /// <param name="options">The server's chunk-cache options.</param>
    /// <param name="ns">
    /// The caller's store namespace, server-assigned (API key, else <see cref="ChunkCacheWire.DefaultNamespace"/>; no
    /// authentication exists yet, so callers pass the default). A body <c>chunk_cache.namespace</c> other than this one is
    /// ignored with <c>chunk_namespace_ignored</c>. Its format is validated where it is assigned, not here.
    /// </param>
    /// <returns>Null when the flag is off or the request carries no annotation; otherwise the parse.</returns>
    public static ParsedChunkRequest? Parse(ChatCompletionRequest request, ChunkCacheOptions options, string ns = ChunkCacheWire.DefaultNamespace)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(options);
        if (!options.Enabled || IsAbsent(request.ChunkCache))
            return null; // an inline `chunk` cannot occur on this surface (string content only)

        var wire = new WireMessage[request.Messages.Length];
        for (int i = 0; i < wire.Length; i++)
        {
            var dto = request.Messages[i];
            wire[i] = new WireMessage(dto.Role,
                dto.Content is null ? [] : [new WirePart(true, dto.Content, null, i, 0)]);
        }
        return ParseCore(wire, RequestConverter.ToMessages(request.Messages), request.ChunkCache, options, ns);
    }

    /// <summary>Parses an Anthropic <c>/v1/messages</c> request.</summary>
    /// <param name="request">The bound request.</param>
    /// <param name="options">The server's chunk-cache options.</param>
    /// <param name="ns">
    /// The caller's store namespace, server-assigned (API key, else <see cref="ChunkCacheWire.DefaultNamespace"/>; no
    /// authentication exists yet, so callers pass the default). A body <c>chunk_cache.namespace</c> other than this one is
    /// ignored with <c>chunk_namespace_ignored</c>. Its format is validated where it is assigned, not here.
    /// </param>
    /// <returns>Null when the flag is off or the request carries no annotation; otherwise the parse.</returns>
    public static ParsedChunkRequest? Parse(AnthropicMessagesRequest request, ChunkCacheOptions options, string ns = ChunkCacheWire.DefaultNamespace)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(options);
        if (!options.Enabled)
            return null;

        var origins = new AnthropicTextOrigins();
        var engine = AnthropicConverter.ToMessages(request, origins);
        var wire = new WireMessage[request.Messages.Length];
        for (int m = 0; m < wire.Length; m++)
            wire[m] = AnthropicMessage(request.Messages[m], m, origins);

        if (IsAbsent(request.ChunkCache) && !HasInline(wire))
            return null;
        return ParseCore(wire, engine, request.ChunkCache, options, ns);
    }

    private static WireMessage AnthropicMessage(AnthropicMessageDto msg, int m, AnthropicTextOrigins origins)
    {
        var content = msg.Content;
        if (content.ValueKind == JsonValueKind.String)
            return new WireMessage(msg.Role, [TextPart(content.GetString() ?? "", null, origins, m, 0, -1)]);
        if (content.ValueKind != JsonValueKind.Array)
            return new WireMessage(msg.Role, []);

        var parts = new List<WirePart>();
        int b = 0;
        foreach (var block in content.EnumerateArray())
        {
            JsonElement? inline = InlineOf(block);
            string? type = block.ValueKind == JsonValueKind.Object && block.TryGetProperty("type", out var t)
                && t.ValueKind == JsonValueKind.String ? t.GetString() : null;

            if (type == "text" && block.TryGetProperty("text", out var txt) && txt.ValueKind == JsonValueKind.String)
            {
                parts.Add(TextPart(txt.GetString()!, inline, origins, m, b, -1));
            }
            else if (type == "tool_result" && block.TryGetProperty("content", out var rc) && rc.ValueKind == JsonValueKind.String)
            {
                parts.Add(TextPart(rc.GetString()!, inline, origins, m, b, -1));
            }
            else if (type == "tool_result" && block.TryGetProperty("content", out var arr) && arr.ValueKind == JsonValueKind.Array)
            {
                // Inner blocks are reachable inline only: the manifest's `at` has no inner index.
                var inner = new List<WirePart>();
                int k = 0;
                foreach (var item in arr.EnumerateArray())
                {
                    JsonElement? innerInline = InlineOf(item);
                    inner.Add(item.ValueKind == JsonValueKind.Object && item.TryGetProperty("text", out var it)
                              && it.ValueKind == JsonValueKind.String
                        ? TextPart(it.GetString()!, innerInline, origins, m, b, k)
                        : new WirePart(false, null, innerInline, -1, 0));
                    k++;
                }
                parts.Add(new WirePart(false, null, inline, -1, 0, inner));
            }
            else
            {
                parts.Add(new WirePart(false, null, inline, -1, 0));
            }
            b++;
        }
        return new WireMessage(msg.Role, parts);
    }

    private static WirePart TextPart(string text, JsonElement? inline, AnthropicTextOrigins origins, int m, int b, int k) =>
        origins.TryGet(m, b, k, out int engineMessage, out int offset)
            ? new WirePart(true, text, inline, engineMessage, offset)
            : new WirePart(true, text, inline, -1, 0);

    private static JsonElement? InlineOf(JsonElement block) =>
        block.ValueKind == JsonValueKind.Object && block.TryGetProperty("chunk", out var c) && c.ValueKind != JsonValueKind.Null
            ? c
            : null;

    private static bool IsAbsent(JsonElement? e) => e is null || e.Value.ValueKind is JsonValueKind.Null or JsonValueKind.Undefined;

    private static bool HasInline(IReadOnlyList<WireMessage> wire)
    {
        foreach (var m in wire)
            foreach (var p in m.Parts)
                if (p.Inline is not null || (p.Inner?.Any(x => x.Inline is not null) ?? false))
                    return true;
        return false;
    }

    // ------------------------------------------------------------------------------------------------ core

    /// <summary>One content part of a wire message, as the parser sees it.</summary>
    /// <param name="IsText">Whether a span may address this part.</param>
    /// <param name="Text">The decoded text (text parts only).</param>
    /// <param name="Inline">The part's inline <c>chunk</c> object, if any.</param>
    /// <param name="EngineMessage">The engine message holding the text; -1 when the converter does not carry it.</param>
    /// <param name="EngineOffset">Char offset of the text's first char in that engine message.</param>
    /// <param name="Inner">Anthropic <c>tool_result</c> array content: its blocks (inline placement only).</param>
    internal sealed record WirePart(bool IsText, string? Text, JsonElement? Inline, int EngineMessage, int EngineOffset,
        IReadOnlyList<WirePart>? Inner = null);

    /// <summary>A wire message: its role and content parts (string content is one part).</summary>
    internal sealed record WireMessage(string Role, IReadOnlyList<WirePart> Parts);

    private readonly record struct Annotation(JsonElement Chunk, bool Inline, int Message, int Part, int Inner, WirePart? Target);

    /// <summary>The surface-independent parse over a wire view, its engine messages and the raw <c>chunk_cache</c>.</summary>
    internal static ParsedChunkRequest? ParseCore(IReadOnlyList<WireMessage> messages, IReadOnlyList<ChatMessage> engine,
        JsonElement? chunkCache, ChunkCacheOptions options, string ns)
    {
        if (!options.Enabled)
            return null;

        var inline = new List<Annotation>();
        for (int m = 0; m < messages.Count; m++)
        {
            var parts = messages[m].Parts;
            for (int p = 0; p < parts.Count; p++)
            {
                if (parts[p].Inline is { } c)
                    inline.Add(new Annotation(c, true, m, p, -1, parts[p]));
                if (parts[p].Inner is { } inner)
                    for (int k = 0; k < inner.Count; k++)
                        if (inner[k].Inline is { } ic)
                            inline.Add(new Annotation(ic, true, m, p, k, inner[k]));
            }
        }

        bool hasCc = !IsAbsent(chunkCache);
        if (!hasCc && inline.Count == 0)
            return null;

        var acc = new Accumulator();
        JsonElement cc = hasCc ? chunkCache!.Value : default;
        bool ccObject = hasCc && cc.ValueKind == JsonValueKind.Object;

        // Request-level options. `strict` is read first: it decides whether defects are errors.
        bool strict = ccObject && cc.TryGetProperty("strict", out var st) && st.ValueKind == JsonValueKind.True;
        var policy = ChunkPolicy.Exact;
        string report = "summary";
        int minChunkTokens = ChunkCacheWire.DefaultMinChunkTokens;
        string onMiss = "prefill";
        string? query = null;
        bool dropAll = false;
        JsonElement manifest = default;
        bool hasManifest = false;

        if (hasCc && !ccObject)
        {
            acc.Request(ChunkCacheCodes.VersionUnsupported, "chunk_cache must be an object");
            dropAll = true;
        }
        else if (ccObject)
        {
            if (cc.TryGetProperty("v", out var v) && !(v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int vi) && vi == ChunkCacheWire.Version))
            {
                acc.Request(ChunkCacheCodes.VersionUnsupported, $"chunk_cache.v {v.GetRawText()} is not supported; this server speaks v1");
                dropAll = true;
            }

            if (cc.TryGetProperty("policy", out var pol))
            {
                ChunkPolicy? parsedPolicy = pol.ValueKind == JsonValueKind.String ? PolicyOf(pol.GetString()) : null;
                if (parsedPolicy is { } pp)
                    policy = pp;
                else
                    acc.Request(ChunkCacheCodes.PolicyUnavailable, $"chunk_cache.policy {pol.GetRawText()} is not a known policy; exact applies");
            }

            // The namespace is server-assigned (§5.2); a body value is only ever compared with the caller's own.
            if (cc.TryGetProperty("namespace", out var bodyNs) && bodyNs.ValueKind != JsonValueKind.Null
                && !(bodyNs.ValueKind == JsonValueKind.String && string.Equals(bodyNs.GetString(), ns, StringComparison.Ordinal)))
                acc.Request(ChunkCacheCodes.NamespaceIgnored, "chunk_cache.namespace is assigned by the server; the body value was ignored");

            if (cc.TryGetProperty("report", out var rep) && rep.ValueKind == JsonValueKind.String
                && rep.GetString() is "none" or "summary" or "per_chunk")
                report = rep.GetString()!;
            if (cc.TryGetProperty("min_chunk_tokens", out var mct) && mct.ValueKind == JsonValueKind.Number
                && mct.TryGetInt32(out int mctv) && mctv >= 0)
                minChunkTokens = mctv;
            if (cc.TryGetProperty("on_miss", out var om) && om.ValueKind == JsonValueKind.String && om.GetString() is "prefill" or "encode")
                onMiss = om.GetString()!;
            query = QueryOf(cc, messages);

            if (cc.TryGetProperty("chunks", out var chunks) && chunks.ValueKind != JsonValueKind.Null)
            {
                if (chunks.ValueKind == JsonValueKind.Array)
                {
                    manifest = chunks;
                    hasManifest = chunks.GetArrayLength() > 0;
                }
                else if (!dropAll)
                {
                    acc.Request(ChunkCacheCodes.SpanInvalid, "chunk_cache.chunks must be an array");
                    dropAll = true;
                }
            }
        }

        // Both placements (ruling 2: an options-only chunk_cache is not a conflict): served as unannotated.
        int annotated = inline.Count + (hasManifest ? manifest.GetArrayLength() : 0);
        if (!dropAll && inline.Count > 0 && hasManifest)
        {
            acc.Request(ChunkCacheCodes.ManifestConflict, "inline chunk annotations and chunk_cache.chunks in one request");
            dropAll = true;
        }

        var all = new List<Annotation>(inline);
        if (hasManifest)
            foreach (var entry in manifest.EnumerateArray())
                all.Add(new Annotation(entry, false, -1, -1, -1, null));

        if (!dropAll && all.Count > options.MaxChunks)
        {
            acc.Request(ChunkCacheCodes.TooMany, $"{all.Count} chunk annotations; at most {options.MaxChunks} per request",
                all.Count - options.MaxChunks);
            all.RemoveRange(options.MaxChunks, all.Count - options.MaxChunks);
        }

        var spans = new List<ChunkSpanRef>();
        if (!dropAll)
        {
            var taken = new Dictionary<(int, int, int), List<(int Start, int End)>>();
            for (int i = 0; i < all.Count; i++)
            {
                var span = Validate(i, all[i], messages, engine, taken, acc);
                if (span is not null)
                    spans.Add(span);
            }
        }

        return new ParsedChunkRequest(policy, spans, query ?? LastUserText(engine), strict, report, ns, acc.Warnings,
            strict ? acc.FirstError : null)
        {
            Annotated = annotated,
            MinChunkTokens = minChunkTokens,
            OnMiss = onMiss,
            Defects = acc.Defects,
        };
    }

    private static ChunkSpanRef? Validate(int index, Annotation a, IReadOnlyList<WireMessage> messages,
        IReadOnlyList<ChatMessage> engine, Dictionary<(int, int, int), List<(int Start, int End)>> taken, Accumulator acc)
    {
        var ch = a.Chunk;
        if (ch.ValueKind != JsonValueKind.Object)
            return acc.Drop(index, ChunkCacheCodes.SpanInvalid, "malformed", "a chunk annotation must be an object");

        // v: required inline (ruling 12); a manifest entry inherits chunk_cache.v but may restate it.
        bool hasV = ch.TryGetProperty("v", out var v);
        if ((a.Inline && !hasV) || (hasV && !(v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int vi) && vi == ChunkCacheWire.Version)))
            return acc.Drop(index, ChunkCacheCodes.VersionUnsupported, "version", "chunk.v must be 1");

        if (!ch.TryGetProperty("id", out var idEl) || idEl.ValueKind != JsonValueKind.String
            || idEl.GetString() is not { Length: > 0 } id || CountRunes(id) > ChunkCacheWire.MaxIdLength)
            return acc.Drop(index, ChunkCacheCodes.SpanInvalid, "id_invalid", $"id must be a string of 1..{ChunkCacheWire.MaxIdLength} characters");

        if (ch.TryGetProperty("positioning", out var pos) && !(pos.ValueKind == JsonValueKind.String && pos.GetString() == "isolated"))
            return acc.Drop(index, ChunkCacheCodes.VersionUnsupported, "positioning", "v1 accepts only positioning \"isolated\"");

        // Location: the part itself (inline) or `at` (manifest).
        int message = a.Message, part = a.Part, inner = a.Inner;
        WirePart? target = a.Target;
        int? start = null, end = null;
        if (!a.Inline)
        {
            if (!ch.TryGetProperty("at", out var at) || at.ValueKind != JsonValueKind.Object
                || !TryInt(at, "message", required: true, out int? mi) || !TryInt(at, "part", required: true, out int? pi)
                || !TryInt(at, "start", required: false, out start) || !TryInt(at, "end", required: false, out end))
                return acc.Drop(index, ChunkCacheCodes.SpanInvalid, "malformed", "at must be {message, part[, start, end]} with integer values");

            message = mi!.Value;
            part = pi!.Value;
            if (message < 0 || message >= messages.Count || part < 0 || part >= messages[message].Parts.Count)
                return acc.Drop(index, ChunkCacheCodes.SpanInvalid, "part_out_of_range", $"at {{message {message}, part {part}}} is out of range");
            target = messages[message].Parts[part];
        }

        if (target is not { IsText: true, Text: { } text })
            return acc.Drop(index, ChunkCacheCodes.SpanInvalid, "non_text", "a chunk span must lie in a text part");

        byte[] bytes = Encoding.UTF8.GetBytes(text);
        int s = start ?? 0, e = end ?? bytes.Length;
        if (!(0 <= s && s < e && e <= bytes.Length))
            return acc.Drop(index, ChunkCacheCodes.SpanInvalid, "range_invalid", $"byte range [{s}, {e}) is empty or outside the part's {bytes.Length} bytes");
        if (!OnBoundary(bytes, s) || !OnBoundary(bytes, e))
            return acc.Drop(index, ChunkCacheCodes.SpanInvalid, "multibyte_boundary", $"byte range [{s}, {e}) is not on UTF-8 character boundaries");

        // Overlap: the later span (document order) is dropped (ruling 1). A span that fails later checks still holds
        // its range, as in the contract's reference parse.
        var key = (message, part, inner);
        if (!taken.TryGetValue(key, out var ranges))
            taken[key] = ranges = [];
        foreach (var (rs, re) in ranges)
            if (s < re && rs < e)
                return acc.Drop(index, ChunkCacheCodes.SpanInvalid, "overlap", $"byte range [{s}, {e}) overlaps an earlier span");
        ranges.Add((s, e));

        string hash = ChunkCacheWire.HashPrefix + Convert.ToHexStringLower(SHA256.HashData(bytes.AsSpan(s, e - s)));
        if (!ch.TryGetProperty("hash", out var h) || h.ValueKind != JsonValueKind.String || !string.Equals(h.GetString(), hash, StringComparison.Ordinal))
            return acc.Drop(index, ChunkCacheCodes.HashMismatch, "hash_mismatch", "hash does not match the received text");

        string? chunker = null;
        if (ch.TryGetProperty("chunker", out var ck) && ck.ValueKind != JsonValueKind.Null)
        {
            chunker = ck.ValueKind == JsonValueKind.String ? ck.GetString() : null;
            if (chunker is null || !ChunkCacheWire.WireChunkers.Contains(chunker))
                return acc.Drop(index, ChunkCacheCodes.NotWireEligible, "not_wire_eligible", $"chunker {ck.GetRawText()} is not wire-eligible (text-first)");
        }

        // Byte offsets to char offsets: on boundaries, the UTF-8 prefix decodes to exactly the text's prefix (a lone
        // surrogate encodes as U+FFFD, one char either way).
        int startChar = Encoding.UTF8.GetCharCount(bytes, 0, s);
        int endChar = startChar + Encoding.UTF8.GetCharCount(bytes, s, e - s);
        string spanText = text[startChar..endChar];

        if (target.EngineMessage < 0 || target.EngineMessage >= engine.Count)
            return acc.Drop(index, ChunkCacheCodes.SpanInvalid, "not_carried", "the part is not carried into the prompt as text");
        var engineSpan = new EngineSpan(target.EngineMessage, target.EngineOffset + startChar, target.EngineOffset + endChar);
        string engineContent = engine[engineSpan.EngineMessage].Content;
        if (engineSpan.EndChar > engineContent.Length
            || !engineContent.AsSpan(engineSpan.StartChar, engineSpan.EndChar - engineSpan.StartChar).SequenceEqual(spanText))
            return acc.Drop(index, ChunkCacheCodes.SpanInvalid, "not_carried", "the span is not where the converter put the part's text");

        bool isVolatile = ch.TryGetProperty("stability", out var stab) && stab.ValueKind == JsonValueKind.String && stab.GetString() == "volatile";
        bool noStore = ch.TryGetProperty("no_store", out var ns) && ns.ValueKind == JsonValueKind.True;
        return new ChunkSpanRef(message, part, s, e, id, hash, chunker, isVolatile, noStore, spanText, engineSpan, inner);
    }

    private static bool TryInt(JsonElement obj, string name, bool required, out int? value)
    {
        value = null;
        if (!obj.TryGetProperty(name, out var p) || p.ValueKind == JsonValueKind.Null)
            return !required;
        if (p.ValueKind != JsonValueKind.Number || !p.TryGetInt32(out int v))
            return false;
        value = v;
        return true;
    }

    private static bool OnBoundary(byte[] bytes, int i) => i == 0 || i == bytes.Length || (bytes[i] & 0xC0) != 0x80;

    private static int CountRunes(string s)
    {
        int n = 0;
        foreach (var _ in s.EnumerateRunes())
            n++;
        return n;
    }

    private static ChunkPolicy? PolicyOf(string? s) => s switch
    {
        "exact" => ChunkPolicy.Exact,
        "shadow" => ChunkPolicy.Shadow,
        "balanced" => ChunkPolicy.Balanced,
        "fast" => ChunkPolicy.Fast,
        "auto" => ChunkPolicy.Auto,
        _ => null,
    };

    /// <summary><c>query.text</c>, or the text parts of wire message <c>query.message</c>; null for the default.</summary>
    private static string? QueryOf(JsonElement cc, IReadOnlyList<WireMessage> messages)
    {
        if (!cc.TryGetProperty("query", out var q) || q.ValueKind != JsonValueKind.Object)
            return null;
        if (q.TryGetProperty("text", out var t) && t.ValueKind == JsonValueKind.String)
            return t.GetString();
        if (q.TryGetProperty("message", out var m) && m.ValueKind == JsonValueKind.Number && m.TryGetInt32(out int mi)
            && mi >= 0 && mi < messages.Count)
            return string.Join('\n', messages[mi].Parts.Where(p => p.IsText).Select(p => p.Text));
        return null;
    }

    /// <summary>The last engine message with role <c>user</c> (Anthropic tool results are <c>tool</c> messages there).</summary>
    private static string? LastUserText(IReadOnlyList<ChatMessage> engine)
    {
        for (int i = engine.Count - 1; i >= 0; i--)
            if (engine[i].Role == "user")
                return engine[i].Content;
        return null;
    }

    /// <summary>Warnings (code → count, first-occurrence order), defects, and the first error in document order.</summary>
    private sealed class Accumulator
    {
        private readonly List<ChunkWarning> _warnings = [];
        private readonly List<ChunkDefect> _defects = [];

        public IReadOnlyList<ChunkWarning> Warnings => _warnings;

        public IReadOnlyList<ChunkDefect> Defects => _defects;

        public ChunkCacheError? FirstError { get; private set; }

        public void Request(string code, string message, int count = 1) => Add(code, message, count);

        public ChunkSpanRef? Drop(int index, string code, string kind, string message)
        {
            _defects.Add(new ChunkDefect(index, code, kind));
            Add(code, $"chunk {index}: {message}", 1);
            return null;
        }

        private void Add(string code, string message, int count)
        {
            int i = _warnings.FindIndex(w => w.Code == code);
            if (i < 0)
                _warnings.Add(new ChunkWarning(code, count));
            else
                _warnings[i] = _warnings[i] with { Count = _warnings[i].Count + count };
            if (FirstError is null && !ChunkCacheCodes.IsWarningOnly(code))
                FirstError = ChunkCacheCodes.ErrorFor(code, message);
        }
    }
}
