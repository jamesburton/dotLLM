using DotLLM.ChunkReuse.CodeCorpus;
using DotLLM.ChunkReuse.Store;
using DotLLM.Tokenizers;

namespace DotLLM.Server.ChunkCache;

/// <summary>A located, token-verified chunk: where its ids sit in the prompt's ids, and whether the store holds it.</summary>
/// <param name="TokenStart">Index of the chunk's first id in the whole-prompt ids.</param>
/// <param name="TokenCount">Its id count (<c>ChunkTokenization.Encode(text).Length</c>).</param>
/// <param name="Hit">Whether the store holds an entry under the chunk's key.</param>
internal readonly record struct PlannedSpan(int TokenStart, int TokenCount, bool Hit);

/// <summary>What <see cref="ChunkCachePipeline.Apply"/> decided for one request, before generation.</summary>
/// <param name="Requested">The requested policy.</param>
/// <param name="Reason">Why the applied policy (always exact) differs from the requested one, or null.</param>
/// <param name="Shadow">Whether a shadow plan is reported.</param>
/// <param name="Annotated">Annotations in the request.</param>
/// <param name="Spans">The verified chunks (hit or miss; <c>prefix</c> is decided once the restored prefix is known).</param>
/// <param name="Warnings">Parser, locator and pipeline warnings, merged per code in order of first occurrence.</param>
/// <param name="Error">With <c>strict</c>: the error for the first defect; else null.</param>
/// <param name="Report">The requested report level (<c>none</c>, <c>summary</c>, <c>per_chunk</c>).</param>
/// <param name="Backend">The backend tag the cost model is chosen by.</param>
/// <param name="PromptTokens">Ids of the whole rendered prompt (the plain request's tokenisation).</param>
internal sealed record ChunkCachePlan(
    ChunkPolicy Requested, string? Reason, bool Shadow, int Annotated, IReadOnlyList<PlannedSpan> Spans,
    IReadOnlyList<ChunkWarning> Warnings, ChunkCacheError? Error, string Report, string Backend, int PromptTokens);

/// <summary>
/// Runs <c>exact</c> / <c>shadow</c> for one annotated request (spec §5.5, §5.9; Phase I Task 13). Nothing here changes
/// what the engine computes: the prompt is tokenised exactly as a plain request (§5.3 item 7), and annotations only
/// produce counts and, under <c>shadow</c>, a plan.
/// </summary>
/// <remarks>
/// <para>
/// <b>Per located span</b> (Task 11), in prompt order: its ids are <c>ChunkTokenization.Encode(text)</c> (ruling 21, Task
/// 5b); shorter than <c>min_chunk_tokens</c> is <c>chunk_ignored_too_short</c>; then the <b>token check</b>: equal text is
/// not equal tokens at a span's edges (BPE merges with the text around it, a SentencePiece leading space, a live reasoning
/// tag in assistant content), so a span counts only when its ids occur in the whole-prompt ids exactly where its
/// characters are, else <c>chunk_template_altered</c>; then the store lookup under
/// <see cref="ServerModelIdentity.KeyOf"/> in the caller's (server-assigned) namespace.
/// </para>
/// <para>
/// <b>The token check</b> walks the prompt once. With a known token boundary at the end of the previous verified span, the
/// glue up to the next span is encoded alone (<c>EncodeRaw</c>) and must match the prompt's ids there; otherwise the
/// prefix up to the span is encoded (<c>Encode</c>, as the prompt) and must be a prefix of the prompt's ids. Either way
/// the prompt's ids before the span are proven to encode exactly the text before it, so the span's ids at that index are
/// the ids the span occupies. Prefix encodes are capped (<see cref="PrefixBudgetFactor"/> × the prompt length), so the
/// work is linear in the prompt whatever the number or layout of spans; spans past the cap are unverified (ignored).
/// </para>
/// <para>
/// <b>Strict mode</b>: the error is the first of the request-level defects (<c>chunk_model_unsupported</c>,
/// <c>chunk_policy_unavailable</c>, <c>chunk_store_unavailable</c>) and then the span-level ones (locator, token check).
/// <c>chunk_ignored_too_short</c> is a warning only. Parser errors were returned before the prompt was rendered.
/// </para>
/// </remarks>
internal static class ChunkCachePipeline
{
    /// <summary>Prefix encodes for the token check stop after this many times the prompt length (plus a constant).</summary>
    internal const int PrefixBudgetFactor = 4;

    private const int PrefixBudgetConstant = 64 * 1024;

    /// <summary>Builds the plan.</summary>
    /// <param name="parsed">The parser's result (Task 10).</param>
    /// <param name="located">The locator's result (Task 11); null when not run (unsupported model, no accepted span).</param>
    /// <param name="identity">The served model's identity.</param>
    /// <param name="tokenizer">The model's tokenizer.</param>
    /// <param name="prompt">The rendered prompt.</param>
    /// <param name="promptIds">The prompt's ids exactly as the plain request tokenises it (<c>tokenizer.Encode(prompt)</c>).</param>
    /// <param name="store">The chunk store, or null when none is configured or usable.</param>
    /// <param name="storeUnavailable">A store is configured but unusable: misses plus <c>chunk_store_unavailable</c>.</param>
    /// <returns>The plan.</returns>
    public static ChunkCachePlan Apply(ParsedChunkRequest parsed, LocatedSpans? located, ServerModelIdentity identity,
        ITokenizer tokenizer, string prompt, IReadOnlyList<int> promptIds, IChunkStore? store, bool storeUnavailable)
    {
        ArgumentNullException.ThrowIfNull(parsed);
        ArgumentNullException.ThrowIfNull(identity);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(promptIds);

        var warnings = new WarningList(parsed.Warnings);
        var requestErrors = new List<string>();   // request-level codes, in precedence order
        var spanErrors = new List<string>();      // span-level codes, in order
        var spans = new List<PlannedSpan>();
        bool shadow = parsed.Requested == ChunkPolicy.Shadow;
        string? reason = null;
        string backend = identity.Supported ? identity.Backend : "cpu";

        if (!identity.Supported)
        {
            // Every policy degrades to exact; every annotation is plain text.
            warnings.Add(ChunkCacheCodes.ModelUnsupported, 1);
            requestErrors.Add(ChunkCacheCodes.ModelUnsupported);
            if (parsed.Requested != ChunkPolicy.Exact)
                reason = ChunkCacheCodes.ModelUnsupported;
            shadow = false;
        }
        else
        {
            if (parsed.Requested is ChunkPolicy.Balanced or ChunkPolicy.Fast or ChunkPolicy.Auto)
            {
                // Applied reuse arrives in Phase I5: parse, then serve exact with the reason.
                reason = ChunkCacheCodes.PolicyUnavailable;
                warnings.Add(ChunkCacheCodes.PolicyUnavailable, 1);
                requestErrors.Add(ChunkCacheCodes.PolicyUnavailable);
            }

            if (located is not null)
            {
                foreach (var w in located.Warnings)
                {
                    warnings.Add(w.Code, w.Count);
                    if (!ChunkCacheCodes.IsWarningOnly(w.Code))
                        spanErrors.Add(w.Code);
                }
                PlanSpans(parsed, located, identity, tokenizer, prompt, promptIds, store, storeUnavailable, spans, warnings,
                    spanErrors, out bool lookedUp);
                if (storeUnavailable && lookedUp)
                {
                    warnings.Add(ChunkCacheCodes.StoreUnavailable, 1);
                    requestErrors.Add(ChunkCacheCodes.StoreUnavailable);
                }
            }
        }

        ChunkCacheError? error = null;
        if (parsed.Strict && (requestErrors.Count > 0 || spanErrors.Count > 0))
        {
            string code = requestErrors.Count > 0 ? requestErrors[0] : spanErrors[0];
            error = ChunkCacheCodes.ErrorFor(code, MessageFor(code));
        }

        return new ChunkCachePlan(parsed.Requested, reason, shadow, parsed.Annotated, spans, warnings.ToList(), error,
            parsed.Report, backend, promptIds.Count);
    }

    private static void PlanSpans(ParsedChunkRequest parsed, LocatedSpans located, ServerModelIdentity identity,
        ITokenizer tokenizer, string prompt, IReadOnlyList<int> promptIds, IChunkStore? store, bool storeUnavailable,
        List<PlannedSpan> spans, WarningList warnings, List<string> spanErrors, out bool lookedUp)
    {
        lookedUp = false;
        var order = located.Located
            .Where(l => l.RenderedStartChar >= 0 && l.RenderedStartChar < l.RenderedEndChar && l.RenderedEndChar <= prompt.Length)
            .OrderBy(l => l.RenderedStartChar)
            .ToList();
        var checker = new TokenChecker(tokenizer, prompt, promptIds);
        foreach (var l in order)
        {
            int[] ids = ChunkTokenization.Encode(tokenizer, l.Span.Text);
            if (ids.Length == 0 || ids.Length < parsed.MinChunkTokens)
            {
                warnings.Add(ChunkCacheCodes.IgnoredTooShort, 1);
                continue;
            }

            int start = checker.Locate(l.RenderedStartChar, l.RenderedEndChar, ids);
            if (start < 0)
            {
                warnings.Add(ChunkCacheCodes.TemplateAltered, 1);
                spanErrors.Add(ChunkCacheCodes.TemplateAltered);
                continue;
            }

            bool hit = false;
            if (store is not null || storeUnavailable)
            {
                lookedUp = true;
                if (store is not null && !storeUnavailable)
                    hit = Contains(store, identity, ids, parsed.Namespace);
            }
            spans.Add(new PlannedSpan(start, ids.Length, hit));
        }
    }

    // A store failure is a miss (spec 5.7), never an exception on the request path.
    private static bool Contains(IChunkStore store, ServerModelIdentity identity, int[] ids, string ns)
    {
        try
        {
            return store.Contains(identity.KeyOf(ids, ns));
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or InvalidOperationException)
        {
            return false;
        }
    }

    private static string MessageFor(string code) => code switch
    {
        ChunkCacheCodes.ModelUnsupported => "chunk_cache: the served model or backend cannot reuse chunks (recurrent, hybrid or without chunk assembly)",
        ChunkCacheCodes.PolicyUnavailable => "chunk_cache: only the exact and shadow policies are available on this server",
        ChunkCacheCodes.StoreUnavailable => "chunk_cache: the chunk store is unavailable",
        ChunkCacheCodes.TemplateAltered => "chunk_cache: a chunk span is not reproduced verbatim (characters and token ids) in the rendered prompt",
        ChunkCacheCodes.SpanInvalid => "chunk_cache: a chunk span is not where its position says",
        _ => "chunk_cache: " + code,
    };

    /// <summary>The token check (see the class remarks).</summary>
    private sealed class TokenChecker(ITokenizer tokenizer, string prompt, IReadOnlyList<int> promptIds)
    {
        private readonly long _budget = (long)PrefixBudgetFactor * prompt.Length + PrefixBudgetConstant;
        private long _spent;
        private int _syncChar = -1; // a char position of the prompt with a proven token boundary ...
        private int _syncToken = -1; // ... at this index of the prompt's ids

        /// <summary>The index of <paramref name="ids"/> in the prompt's ids for the span at chars [start, end), or -1.</summary>
        public int Locate(int start, int end, int[] ids)
        {
            int at = -1;
            if (_syncChar >= 0 && _syncChar <= start)
            {
                int[] glue = start > _syncChar ? tokenizer.EncodeRaw(prompt.Substring(_syncChar, start - _syncChar)) : [];
                if (Matches(_syncToken, glue))
                    at = _syncToken + glue.Length;
            }
            if (at < 0 && _spent + start <= _budget)
            {
                _spent += start;
                int[] prefix = start > 0 ? tokenizer.Encode(prompt[..start]) : [];
                if (Matches(0, prefix))
                    at = prefix.Length;
            }
            if (at >= 0 && Matches(at, ids))
            {
                _syncChar = end;
                _syncToken = at + ids.Length;
                return at;
            }
            _syncChar = -1;
            return -1;
        }

        private bool Matches(int offset, int[] ids)
        {
            if (offset < 0 || offset + ids.Length > promptIds.Count)
                return false;
            for (int i = 0; i < ids.Length; i++)
                if (promptIds[offset + i] != ids[i])
                    return false;
            return true;
        }
    }

    /// <summary>Warning codes with summed counts, in order of first occurrence.</summary>
    private sealed class WarningList
    {
        private readonly List<string> _order = [];
        private readonly Dictionary<string, int> _counts = new(StringComparer.Ordinal);

        public WarningList(IEnumerable<ChunkWarning> initial)
        {
            foreach (var w in initial)
                Add(w.Code, w.Count);
        }

        public void Add(string code, int count)
        {
            if (_counts.TryGetValue(code, out int c))
            {
                _counts[code] = (int)Math.Min(int.MaxValue, (long)c + count);
                return;
            }
            _order.Add(code);
            _counts[code] = count;
        }

        public List<ChunkWarning> ToList() => _order.Select(c => new ChunkWarning(c, _counts[c])).ToList();
    }
}
