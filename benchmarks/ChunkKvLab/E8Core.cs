using System.Diagnostics;
using DotLLM.ChunkReuse;
using DotLLM.ChunkReuse.CodeCorpus;
using DotLLM.ChunkReuse.Selectors;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;

namespace ChunkKvLab;

/// <summary>One E8 instance: the same chat history under an OLD and a NEW prefix (system prompt + tool block).</summary>
/// <param name="Id">Instance id.</param>
/// <param name="OldPrefix">Token ids of the prefix the stored rows were computed under.</param>
/// <param name="NewPrefix">Token ids of the edited prefix the request arrives with (may equal <paramref name="OldPrefix"/>: the control).</param>
/// <param name="Chunks">The reused history, one entry per message chunk (token ids, identical under both prefixes).</param>
/// <param name="Query">Fresh tokens after the history (last user/tool message + generation prompt); at least one.</param>
/// <param name="Continuation">The recorded next assistant turn.</param>
/// <param name="MaskCount">Leading continuation tokens that form the tool call (exact-match / mask NLL).</param>
internal sealed record E8Case(string Id, int[] OldPrefix, int[] NewPrefix, int[][] Chunks, int[] Query, int[] Continuation, int MaskCount);

/// <summary>One scored arm of one instance.</summary>
internal sealed record E8Arm(string Arm, int Pct, int Budget, int Selected, int ForwardCalls, double RecomputeMs, E4Command.Eval Eval, int Seed = 0);

/// <summary>The arms of one instance plus what the harness learned about the reference (full-prefill) run.</summary>
/// <param name="refContinuation">The reference continuation every arm is teacher-forced on and compared with: the greedy output of a FULL prefill of the NEW context.</param>
/// <param name="refMaskCount">Leading reference tokens that form the scored mask (tool call up to the closing brace, else the first 32 tokens).</param>
/// <param name="refMatchesRecorded">The reference's mask-length prefix equals the recorded turn's mask tokens (fidelity gate; only a failure under the <c>none</c> edit is a harness problem).</param>
/// <param name="fullPrefillMs">Wall time of the full prefill of the NEW context (the TTFT baseline).</param>
/// <param name="refGenMs">Wall time of the greedy reference generation.</param>
/// <param name="arms">The scored arms.</param>
internal sealed class E8Result(IReadOnlyList<E8Arm> arms, int[] refContinuation, int refMaskCount, bool refMatchesRecorded, double fullPrefillMs, double refGenMs,
    float[]? refMargins = null)
    : IReadOnlyList<E8Arm>
{
    public IReadOnlyList<E8Arm> Arms { get; } = arms;
    public int[] RefContinuation { get; } = refContinuation;
    public int RefMaskCount { get; } = refMaskCount;
    public bool RefMatchesRecorded { get; } = refMatchesRecorded;
    public double FullPrefillMs { get; } = fullPrefillMs;
    public double RefGenMs { get; } = refGenMs;
    /// <summary>Per reference token: logit of the chosen token minus the runner-up (small = a knife-edge tie that any tiny numeric difference can flip).</summary>
    public float[] RefMargins { get; } = refMargins ?? [];
    public E8Arm this[int index] => Arms[index];
    public int Count => Arms.Count;
    public IEnumerator<E8Arm> GetEnumerator() => Arms.GetEnumerator();
    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
}

/// <summary>
/// E8 core: rows computed in context under an OLD prefix are stored in position-independent form (keys de-rotated to position
/// zero), moved behind a NEW prefix, selectively recomputed, and scored against a full prefill of the NEW context. Unlike E4 the
/// stored rows are NOT encoded in isolation: they carry the old prefix's influence, which is what a server would have stored.
/// </summary>
internal static class E8Core
{
    /// <summary>NEW prefix followed by the history chunks.</summary>
    public static int[] NewContext(E8Case c) => [.. c.NewPrefix, .. c.Chunks.SelectMany(x => x)];

    /// <summary>
    /// Prefills OLD prefix + chunks once and returns each chunk's rows in position-independent form (keys de-rotated by minus the
    /// chunk's old start). <paramref name="shiftError"/> deliberately mis-rotates (harness control).
    /// </summary>
    public static ChunkKvEntry[] StoreFromOldContext(LabModel lab, E8Case c, int shiftError = 0)
    {
        ArgumentNullException.ThrowIfNull(lab);
        ArgumentNullException.ThrowIfNull(c);
        int[] oldContext = [.. c.OldPrefix, .. c.Chunks.SelectMany(x => x)];
        using SimpleKvCache cache = lab.NewCache(oldContext.Length + 2);
        lab.Prefill(cache, oldContext, 0, 512);
        RopeParameters rope = RopeParameters.FromConfig(lab.Config);
        int layers = lab.Geometry.LayerCount;
        var entries = new ChunkKvEntry[c.Chunks.Length];
        int start = c.OldPrefix.Length;
        for (int i = 0; i < c.Chunks.Length; i++)
        {
            int n = c.Chunks[i].Length;
            var keys = new float[layers][];
            var values = new float[layers][];
            for (int l = 0; l < layers; l++)
            {
                int elems = n * lab.Geometry.KvStrideOf(l);
                keys[l] = new float[elems];
                values[l] = new float[elems];
                lab.Backend.ReadRows(cache, l, start, n, keys[l], values[l]);
                RopeShift.Apply(keys[l], lab.Config.HeadDim, -start + shiftError, in rope);
            }
            entries[i] = new ChunkKvEntry(lab.Fingerprint, c.Chunks[i], keys, values, lab.Backend.Tag);
            start += n;
        }
        return entries;
    }

    /// <summary>Scores every arm at every budget against a full prefill of the NEW context.</summary>
    /// <remarks>
    /// Budgets are a percentage of the REUSED tokens (the history), not of the whole context: the new prefix is recomputed in any
    /// case. Arms: <c>naive</c> (no recompute), <c>chunk_starts</c>, <c>query</c> (query-relevance), <c>random</c> (control).
    /// The new prefix is chunk 0 of the selector context, so selectors never pick it.
    /// </remarks>
    public static E8Result Run(LabModel lab, E8Case c, IReadOnlyList<string> arms, IReadOnlyList<int> budgetsPct, int seed, int shiftError = 0,
        bool generateReference = false, int maxReference = 96)
    {
        ArgumentNullException.ThrowIfNull(lab);
        ArgumentNullException.ThrowIfNull(c);
        ArgumentNullException.ThrowIfNull(arms);
        ArgumentNullException.ThrowIfNull(budgetsPct);
        if (c.Query.Length == 0) throw new ArgumentException("The query must have at least one token.", nameof(c));
        var tm = lab.Model as TransformerModel ?? throw new NotSupportedException("E8 needs the CPU TransformerModel.");
        int vocab = lab.Config.VocabSize;
        int[] context = NewContext(c);
        int L = context.Length;
        int reused = L - c.NewPrefix.Length;
        int capacity = L + c.Query.Length + Math.Max(c.Continuation.Length, generateReference ? maxReference : 0) + 2;

        // Reference: full prefill of the NEW context.
        using SimpleKvCache full = lab.NewCache(capacity);
        var fullSw = Stopwatch.StartNew();
        lab.Prefill(full, context, 0, 512);
        double fullMs = fullSw.Elapsed.TotalMilliseconds;
        // What every arm is scored against: the greedy output a full prefill of the NEW context gives (generateReference), so the
        // edit's own effect on the output is not charged to reuse. Otherwise the recorded turn is teacher-forced (unit tests).
        int[] refCont = c.Continuation;
        float[]? margins = null;
        int refMask = c.MaskCount;
        double genMs = 0;
        if (generateReference)
        {
            var genSw = Stopwatch.StartNew();
            (refCont, margins) = GreedyContinuation(lab, full, L, c.Query, maxReference);
            genMs = genSw.Elapsed.TotalMilliseconds;
            refMask = MaskCount(lab.Tokenizer, refCont);
        }
        bool matches = refCont.Length >= c.MaskCount && refCont.AsSpan(0, c.MaskCount).SequenceEqual(c.Continuation.AsSpan(0, c.MaskCount));
        var task = new CodeTask("", "", [], [])
        {
            PrefixTokenIds = c.Query,
            ContinuationTokenIds = refCont,
            MaskTokenCount = refMask,
        };
        float[] refRows = E4Command.ForwardTask(lab, full, L, task);

        // Stored rows (OLD context) + the exact new prefix; assembled behind it.
        ChunkKvEntry[] stored = StoreFromOldContext(lab, c, shiftError);
        var encoder = new ChunkEncoder(lab.Fingerprint);
        // Diagnostic (E8_DIAG_PREFIX=1, only meaningful when the prefix is unchanged): take the prefix rows from the old in-context
        // prefill instead of an isolated encode, to separate batching noise in the prefix from everything else.
        ChunkKvEntry prefixEntry = DiagPrefixFromContext && c.OldPrefix.AsSpan().SequenceEqual(c.NewPrefix)
            ? PrefixFromOldContext(lab, c)
            : encoder.Encode(lab.Model, c.NewPrefix);
        ChunkKvEntry[] entries = [prefixEntry, .. stored];
        int[][] chunkIds = [c.NewPrefix, .. c.Chunks];
        var assembler = new ChunkAssembler(lab.Config, lab.Backend);
        using SimpleKvCache stale = lab.NewCache(capacity);
        assembler.Assemble(stale, entries, lab.Fingerprint);
        using SimpleKvCache work = lab.NewCache(capacity);
        if (DiagPrefixFromContext) // E8_DIAG_PREFIX=1: also report how far the assembled (shifted) rows are from the full-prefill rows
        {
            int p0 = c.NewPrefix.Length, n = L - p0;
            for (int l = 0; l < lab.Geometry.LayerCount; l += Math.Max(1, lab.Geometry.LayerCount / 6))
            {
                int stride = lab.Geometry.KvStrideOf(l);
                var fk = new float[n * stride]; var fv = new float[n * stride]; var sk = new float[n * stride]; var sv = new float[n * stride];
                lab.Backend.ReadRows(full, l, p0, n, fk, fv);
                lab.Backend.ReadRows(stale, l, p0, n, sk, sv);
                static double Rel(float[] a, float[] b)
                {
                    double d = 0, r = 0;
                    for (int i = 0; i < a.Length; i++) { double x = a[i] - b[i]; d += x * x; r += (double)a[i] * a[i]; }
                    return Math.Sqrt(d / Math.Max(r, 1e-30));
                }
                Console.WriteLine($"[e8 diag] layer {l}: keys rel L2 {Rel(fk, sk):E2}, values rel L2 {Rel(fv, sv):E2} (unchanged-prefix control: 0 means no rows differ)");
            }
        }

        var ctxBase = new ChunkedContext(chunkIds, []);
        var ctxQuery = new ChunkedContext(chunkIds, c.Query);
        QueryAttentionSource? qr = null;

        var results = new List<E8Arm>();
        // Reference row: full prefill scored against itself (reference NLL; exact-match by construction).
        results.Add(new E8Arm("full", 100, reused, reused, 0, 0, E4Command.Score(refRows, refRows, task, vocab, 0)));
        foreach (string arm in arms)
        {
            if (arm == "split")
            {
                // Batching-noise floor: the same NEW context prefilled in different blocks (no reuse at all).
                using SimpleKvCache alt = lab.NewCache(capacity);
                lab.Prefill(alt, context, 0, 257);
                var ss = Stopwatch.StartNew();
                float[] altRows = E4Command.ForwardTask(lab, alt, L, task);
                results.Add(new E8Arm("split", 0, 0, 0, 0, 0, E4Command.Score(altRows, refRows, task, vocab, ss.Elapsed.TotalMilliseconds)));
                continue;
            }
            foreach (int pct in arm == "naive" ? new[] { 0 } : budgetsPct.ToArray())
            {
              foreach (int sd in arm == "random" ? new[] { seed, seed + 1, seed + 2 } : new[] { seed })
              {
                int budget = (int)Math.Round(reused * pct / 100.0, MidpointRounding.AwayFromZero);
                int[] selection;
                switch (arm)
                {
                    case "naive":
                        selection = [];
                        break;
                    case "chunk_starts":
                        selection = new ChunkStartsSelector().Select(ctxBase, budget, sd);
                        break;
                    case "random":
                        selection = new RandomSelector().Select(ctxBase, budget, sd);
                        break;
                    case "query":
                        if (qr is null)
                        {
                            qr = new QueryAttentionSource(tm, stale);
                            qr.Score(ctxQuery);
                        }
                        selection = new QueryRelevanceSelector(qr).Select(ctxQuery, budget, 0);
                        break;
                    default:
                        throw new ArgumentException($"Unknown arm '{arm}'.", nameof(arms));
                }
                CopyContext(stale, work, L);
                var sw = Stopwatch.StartNew();
                SelectiveRecomputeResult rr = SelectiveRecomputer.Run(lab.Model, work, entries, selection);
                double recomputeMs = sw.Elapsed.TotalMilliseconds;
                var es = Stopwatch.StartNew();
                float[] rows = E4Command.ForwardTask(lab, work, L, task);
                E4Command.Eval eval = E4Command.Score(rows, refRows, task, vocab, es.Elapsed.TotalMilliseconds);
                results.Add(new E8Arm(arm, pct, budget, selection.Length, rr.ForwardCalls, recomputeMs, eval, sd));
              }
            }
        }
        return new E8Result(results, refCont, refMask, matches, fullMs, genMs, margins);
    }

    /// <summary>Greedy decode of up to <paramref name="max"/> tokens after the context <c>[0, L)</c> in <paramref name="cache"/> and the
    /// <paramref name="query"/>; stops after an end-of-turn token. The cache is rolled back to <c>L</c>.</summary>
    internal static (int[] Tokens, float[] Margins) GreedyContinuation(LabModel lab, SimpleKvCache cache, int L, int[] query, int max)
    {
        var generated = new List<int>();
        var margins = new List<float>();
        try
        {
            lab.Prefill(cache, query.AsSpan(0, query.Length - 1), L, 512);
            int token = query[^1], pos = L + query.Length - 1;
            for (int i = 0; i < max; i++)
            {
                float[] logits = lab.ForwardLogits(cache, [token], pos++, allRows: false);
                token = Metrics.ArgMax(logits);
                float second = float.NegativeInfinity;
                for (int v = 0; v < logits.Length; v++)
                    if (v != token && logits[v] > second) second = logits[v];
                margins.Add(logits[token] - second);
                generated.Add(token);
                string piece = lab.Tokenizer.DecodeToken(token);
                if (token == lab.Tokenizer.EosTokenId || piece.Contains("<|im_end|>", StringComparison.Ordinal)
                    || piece.Contains("<|end_of_text|>", StringComparison.Ordinal)) break;
            }
        }
        finally { cache.Rollback(L); }
        return (generated.ToArray(), margins.ToArray());
    }

    /// <summary>Tokens that count as the answer proper: a tool call up to its closing brace, else the first 32 tokens (at least 1).</summary>
    internal static int MaskCount(DotLLM.Tokenizers.ITokenizer tokenizer, int[] tokens)
    {
        if (tokens.Length == 0) return 1;
        string text = tokenizer.Decode(tokens);
        int end = text.Contains("<tool_call>", StringComparison.Ordinal) ? text.LastIndexOf('}') : -1;
        if (end < 0) return Math.Min(tokens.Length, 32);
        for (int m = 1; m <= tokens.Length; m++)
            if (tokenizer.Decode(tokens.AsSpan(0, m)).Length >= end + 1) return m;
        return tokens.Length;
    }

    /// <summary>Set by <c>E8_DIAG_PREFIX=1</c>: see <see cref="Run"/>.</summary>
    public static bool DiagPrefixFromContext { get; set; }

    private static ChunkKvEntry PrefixFromOldContext(LabModel lab, E8Case c)
    {
        int[] oldContext = [.. c.OldPrefix, .. c.Chunks.SelectMany(x => x)];
        using SimpleKvCache cache = lab.NewCache(oldContext.Length + 2);
        lab.Prefill(cache, oldContext, 0, 512);
        int layers = lab.Geometry.LayerCount, n = c.OldPrefix.Length;
        var keys = new float[layers][];
        var values = new float[layers][];
        for (int l = 0; l < layers; l++)
        {
            int elems = n * lab.Geometry.KvStrideOf(l);
            keys[l] = new float[elems];
            values[l] = new float[elems];
            lab.Backend.ReadRows(cache, l, 0, n, keys[l], values[l]);
        }
        return new ChunkKvEntry(lab.Fingerprint, c.OldPrefix, keys, values, lab.Backend.Tag);
    }

    private static void CopyContext(SimpleKvCache src, SimpleKvCache dst, int L)
    {
        dst.Rollback(0);
        int[] positions = Enumerable.Range(0, L).ToArray();
        for (int l = 0; l < src.NumLayers; l++)
        {
            int stride = src.KvStrideOf(l);
            TensorRef k = src.GetKeysRef(l), v = src.GetValuesRef(l);
            dst.Update(new TensorRef(L, stride, DType.Float32, -1, k.DataPointer), new TensorRef(L, stride, DType.Float32, -1, v.DataPointer), positions, l);
        }
    }
}
