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
internal sealed record E8Arm(string Arm, int Pct, int Budget, int Selected, int ForwardCalls, double RecomputeMs, E4Command.Eval Eval);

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
    public static IReadOnlyList<E8Arm> Run(LabModel lab, E8Case c, IReadOnlyList<string> arms, IReadOnlyList<int> budgetsPct, int seed, int shiftError = 0)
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
        var task = new CodeTask("", "", [], [])
        {
            PrefixTokenIds = c.Query,
            ContinuationTokenIds = c.Continuation,
            MaskTokenCount = c.MaskCount,
        };
        int capacity = L + c.Query.Length + c.Continuation.Length + 2;

        // Reference: full prefill of the NEW context.
        using SimpleKvCache full = lab.NewCache(capacity);
        lab.Prefill(full, context, 0, 512);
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
        // Reference row: full prefill scored against itself (reference NLL and exact-match of the recorded turn).
        results.Add(new E8Arm("full", 100, reused, reused, 0, 0, E4Command.Score(refRows, refRows, task, vocab, 0)));
        foreach (string arm in arms)
        {
            foreach (int pct in arm == "naive" ? new[] { 0 } : budgetsPct.ToArray())
            {
                int budget = (int)Math.Round(reused * pct / 100.0, MidpointRounding.AwayFromZero);
                int[] selection;
                switch (arm)
                {
                    case "naive":
                        selection = [];
                        break;
                    case "chunk_starts":
                        selection = new ChunkStartsSelector().Select(ctxBase, budget, seed);
                        break;
                    case "random":
                        selection = new RandomSelector().Select(ctxBase, budget, seed);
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
                results.Add(new E8Arm(arm, pct, budget, selection.Length, rr.ForwardCalls, recomputeMs, eval));
            }
        }
        return results;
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
