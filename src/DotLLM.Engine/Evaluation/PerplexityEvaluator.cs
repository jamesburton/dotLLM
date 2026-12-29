using DotLLM.Core.Evaluation;
using DotLLM.Core.Tensors;

namespace DotLLM.Engine.Evaluation;

/// <summary>
/// Computes perplexity over a token sequence using an <see cref="IPerplexityModel"/>.
/// </summary>
/// <remarks>
/// The evaluator never loads weights — callers pass an already-constructed model. On unified-memory
/// parts a large VRAM carve-out leaves host RAM scarce, and perplexity (a long run of full-context
/// prefills) is the workload most punished by holding a second host-side copy of the weights.
/// </remarks>
public static class PerplexityEvaluator
{
    /// <summary>
    /// Per-window callback. Intended for diagnosis — differencing per-window figures against
    /// another implementation localizes a disagreement to specific corpus content, which an
    /// aggregate figure cannot.
    /// </summary>
    /// <param name="windowIndex">Zero-based index of the window just scored.</param>
    /// <param name="windowPerplexity">Perplexity over that window's scored targets alone.</param>
    /// <param name="scoredInWindow">Number of targets scored in that window.</param>
    public delegate void WindowObserver(int windowIndex, double windowPerplexity, int scoredInWindow);

    /// <summary>Scores <paramref name="tokens"/> and returns the aggregate result.</summary>
    /// <param name="model">An already-constructed model. Not owned; not disposed here.</param>
    /// <param name="tokens">Token ids to score.</param>
    /// <param name="options">Mode and window geometry.</param>
    /// <param name="onWindow">Optional per-window diagnostic callback.</param>
    public static PerplexityResult Evaluate(
        IPerplexityModel model, ReadOnlySpan<int> tokens, PerplexityOptions options,
        WindowObserver? onWindow = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (tokens.Length < 2)
            throw new ArgumentException("At least two tokens are required to score one target.", nameof(tokens));

        int context = Math.Min(options.ContextLength, model.MaxContextLength);
        if (context < 2)
            throw new ArgumentException("Context length must be at least 2.", nameof(options));

        return options.Mode switch
        {
            PerplexityMode.TeacherForced => EvaluateTeacherForced(model, tokens, context),
            PerplexityMode.SlidingWindow => EvaluateSlidingWindow(
                model, tokens, context, options.Stride, options.UnscoredPrefix, options.BosTokenId, onWindow),
            _ => throw new NotSupportedException($"Unknown mode {options.Mode}."),
        };
    }

    /// <summary>
    /// Streaming mean and variance of the per-token NLL, by Welford's algorithm.
    /// </summary>
    /// <remarks>
    /// Deliberately not the textbook <c>E[x²] - E[x]²</c>: the per-token NLL of a converged model is
    /// tightly clustered about a mean of a few nats, so the two terms agree to most of their
    /// significant digits and their difference is mostly rounding error. On a constant NLL that form
    /// returns ~1e-6 where the true variance is 0 — small in absolute terms, but it is the whole
    /// signal. Welford accumulates the deviation directly and stays exact there, while agreeing with
    /// the closed form (and so with llama.cpp's figure) everywhere else.
    /// </remarks>
    private struct NllAccumulator
    {
        private double _mean;
        private double _sumSquaredDeviation;

        public int Count { get; private set; }

        public double Mean => _mean;

        public void Add(double value)
        {
            Count++;
            double delta = value - _mean;
            _mean += delta / Count;
            _sumSquaredDeviation += delta * (value - _mean);
        }

        /// <summary>
        /// One standard error of <c>exp(Mean)</c>: the standard error of the mean NLL, carried
        /// through <c>exp</c> by the delta method. Matches llama.cpp's <c>+/-</c> figure.
        /// </summary>
        public readonly double StandardErrorOfPerplexity(double perplexity)
        {
            if (Count < 2)
                return 0;
            double variance = _sumSquaredDeviation / Count;
            return variance > 0 ? Math.Sqrt(variance / (Count - 1)) * perplexity : 0;
        }
    }

    /// <summary>Builds the result from the accumulated per-token NLL statistics.</summary>
    /// <param name="nll">Accumulated per-token NLL statistics.</param>
    /// <param name="windows">Number of forward windows evaluated.</param>
    private static PerplexityResult Summarize(in NllAccumulator nll, int windows)
    {
        double perplexity = Math.Exp(nll.Mean);
        return new PerplexityResult(
            perplexity, nll.Mean, nll.Count, windows, nll.StandardErrorOfPerplexity(perplexity));
    }

    private static PerplexityResult EvaluateTeacherForced(
        IPerplexityModel model, ReadOnlySpan<int> tokens, int context)
        => model.ReturnsAllRows
            ? TeacherForcedSinglePass(model, tokens, context)
            : TeacherForcedGrowingPrefix(model, tokens, context);

    // The row that predicts the next token. A "last row only" backend may still return every row of a short batch (a bounded
    // all-row limit, #2030), so index by the tensor's size rather than assuming it holds one row.
    private static unsafe ReadOnlySpan<float> LastRow(ITensor logits, int vocab)
        => new((void*)(logits.DataPointer + (nint)((logits.Shape.ElementCount / vocab - 1) * vocab * sizeof(float))), vocab);

    // Backend returns only the final row, so each target needs its own prefill over the growing
    // prefix. O(n^2) in forward passes — unavoidable, and the reason the CUDA harnesses that
    // originated this methodology carry a stride.
    private static unsafe PerplexityResult TeacherForcedGrowingPrefix(
        IPerplexityModel model, ReadOnlySpan<int> tokens, int context)
    {
        int length = Math.Min(tokens.Length, context);
        int vocab = model.VocabSize;
        var positions = new int[length];
        for (int i = 0; i < length; i++) positions[i] = i;

        var accumulator = new NllAccumulator();
        for (int prefix = 1; prefix < length; prefix++)
        {
            // Each prefix is scored as its own sequence from position 0, so any recurrent state the
            // previous prefix left in the model must go — see IPerplexityModel.ResetState (#261).
            model.ResetState();
            using ITensor logits = model.Forward(tokens[..prefix], positions.AsSpan(0, prefix));
            accumulator.Add(-LogProb.OfTarget(LastRow(logits, vocab), tokens[prefix]));
        }

        return Summarize(accumulator, windows: accumulator.Count);
    }

    // Window w starts at w*Stride and covers [start, start + L); it scores the absolute targets
    // [start + prefix, start + L), where `prefix` tokens serve as context only.
    //
    // Advance (Stride) and scored span (L - prefix) are INDEPENDENT. llama.cpp advances by the
    // full window yet scores only its second half, so its scored ranges have gaps; a scheme with
    // one knob cannot express that, and collapsing them yields the same scored-token *count* over
    // a different token *set* — a figure that looks comparable and is not. Verified the hard way
    // against llama.cpp build 8683: contiguous tiling gave 24.88 where llama.cpp gave 24.01.
    //
    // Targets before the first window's scored range are never scored; llama.cpp skips them too,
    // and "fixing" that would break the comparability this mode exists to provide.
    private static unsafe PerplexityResult EvaluateSlidingWindow(
        IPerplexityModel model, ReadOnlySpan<int> tokens, int context, int stride, int unscoredPrefix,
        int bosTokenId, WindowObserver? onWindow)
    {
        // Geometry is validated and enumerated by the shared plan, not by a loop local to this
        // method: layer-cycling replays the identical corpus enumeration per GPU layer window and
        // indexes its boundary activations by window position, so a second copy of the loop is the
        // one thing that could silently desynchronise the two (see PerplexityWindowPlan).
        var plan = PerplexityWindowPlan.Create(
            new PerplexityOptions(PerplexityMode.SlidingWindow, context, stride, 0, unscoredPrefix, bosTokenId),
            tokens.Length, context);
        int prefix = plan.UnscoredPrefix;

        int vocab = model.VocabSize;
        var positions = new int[context];
        var accumulator = new NllAccumulator();
        int windows = 0;

        // Positions restart at 0 for every window: each is an independent sequence, exactly as
        // llama.cpp evaluates each chunk. This is also what lets a corpus longer than the model's
        // max sequence length be scored at all.
        for (int i = 0; i < context; i++) positions[i] = i;

        // When a BOS id is supplied, each window's first token is replaced by it, mirroring
        // llama.cpp's perplexity: every chunk is a fresh sequence and is given a sequence start.
        // The substituted slot sits inside the unscored prefix, so no scored target is altered.
        // The plan applies the substitution so that the cycling driver cannot disagree about it.
        var windowBuffer = new int[context];

        // Debug aid (#737): DOTLLM_PPL_NLL_DUMP=<path> writes one "window pos token nll" line per scored
        // token, for per-token diffing against llama.cpp's --kl-divergence-base log-probs.
        string? nllDumpPath = Environment.GetEnvironmentVariable("DOTLLM_PPL_NLL_DUMP");
        using StreamWriter? nllDump = string.IsNullOrEmpty(nllDumpPath) ? null : new StreamWriter(nllDumpPath);

        // Debug aid (#862): DOTLLM_PPL_LOGITS_DUMP=<path> appends every window's raw float32 logits (all rows,
        // [context][vocab], row i predicts token i+1) so a cross-engine KL can be computed offline over the
        // FULL vocabulary (not a top-k truncation). Multi-GB for long windows: point it at scratch.
        string? logitsDumpPath = Environment.GetEnvironmentVariable("DOTLLM_PPL_LOGITS_DUMP");
        // DOTLLM_PPL_LOGITS_DUMP_SCORED_ONLY=1 writes only the rows llama.cpp's --kl-divergence-base stores (rows [context/2, context-2], one half
        // window) so a long-context (4096) cross-engine KL fits on a tight disk; scripts/kld_compare.py takes --scored-only for that layout (#2405).
        bool dumpScoredOnly = Environment.GetEnvironmentVariable("DOTLLM_PPL_LOGITS_DUMP_SCORED_ONLY") == "1";
        using FileStream? logitsDump = string.IsNullOrEmpty(logitsDumpPath)
            ? null : new FileStream(logitsDumpPath, FileMode.Create, FileAccess.Write, FileShare.Read, 1 << 20);

        for (int w = 0; w < plan.WindowCount; w++)
        {
            int start = plan.StartOf(w);
            plan.CopyWindow(tokens, w, windowBuffer);
            ReadOnlySpan<int> window = windowBuffer;

            // Every window is an independent sequence (positions restart at 0), so the previous
            // window's recurrent state must not carry into this one — see #261.
            if (!model.ReturnsAllRows)
            {
                // Last-row-only backend (#793): each scored target t gets its own prefill over window[..t-start]
                // (positions 0..), whose final row predicts it. Same targets, geometry and BOS substitution as the
                // all-rows path, so per-window PPL stays pairable with llama-perplexity. O(n^2) forwards, but only
                // the scored half of the window is replayed.
                windows++;
                double gpNll = 0;
                int gpScored = 0;
                for (int t = start + prefix; t < start + context; t++)
                {
                    model.ResetState();
                    using ITensor lastRow = model.Forward(window[..(t - start)], positions.AsSpan(0, t - start));
                    double nll = -LogProb.OfTarget(LastRow(lastRow, vocab), tokens[t]);
                    gpNll += nll;
                    gpScored++;
                    accumulator.Add(nll);
                    if (nllDump is not null)
                        nllDump.WriteLine(FormattableString.Invariant($"{windows - 1} {t - start} {tokens[t]} {nll:R}"));
                }
                onWindow?.Invoke(windows - 1, Math.Exp(gpNll / gpScored), gpScored);
                continue;
            }

            model.ResetState();
            using ITensor logits = model.Forward(window, positions);
            windows++;
            if (logitsDump is not null)
            {
                long firstRow = dumpScoredOnly ? context / 2 : 0;
                long rowCount = dumpScoredOnly ? context - 1 - firstRow : context;
                long bytes = rowCount * vocab * sizeof(float);
                long baseOff = firstRow * vocab * sizeof(float);
                for (long off = 0; off < bytes; off += 1 << 30)
                    logitsDump.Write(new ReadOnlySpan<byte>((void*)(logits.DataPointer + (nint)(baseOff + off)), (int)Math.Min(1 << 30, bytes - off)));
            }

            double windowNll = 0;
            int windowScored = 0;

            // Absolute targets [start + prefix, start + context); row for target t is t-start-1.
            for (int t = start + prefix; t < start + context; t++)
            {
                int row = t - start - 1;
                var span = new ReadOnlySpan<float>(
                    (void*)(logits.DataPointer + (nint)row * vocab * sizeof(float)), vocab);
                double nll = -LogProb.OfTarget(span, tokens[t]);
                windowNll += nll;
                windowScored++;
                accumulator.Add(nll);
                if (nllDump is not null)
                    nllDump.WriteLine(FormattableString.Invariant($"{windows - 1} {t - start} {tokens[t]} {nll:R}"));
            }

            onWindow?.Invoke(windows - 1, Math.Exp(windowNll / windowScored), windowScored);
        }

        if (accumulator.Count == 0)
            throw new ArgumentException(
                $"Corpus of {tokens.Length} tokens is shorter than one context window of {context}.", nameof(tokens));

        return Summarize(accumulator, windows);
    }

    // Backend returns every row, so one forward pass scores every target: row i predicts token i+1.
    private static unsafe PerplexityResult TeacherForcedSinglePass(
        IPerplexityModel model, ReadOnlySpan<int> tokens, int context)
    {
        int length = Math.Min(tokens.Length, context);
        Span<int> positions = length <= 512 ? stackalloc int[length] : new int[length];
        for (int i = 0; i < length; i++) positions[i] = i;

        var accumulator = new NllAccumulator();

        // One window, but the model may still be carrying recurrent state from an earlier caller
        // (notably BackendPerplexityModel.Probe's throwaway forward) — see #261.
        model.ResetState();
        using ITensor logits = model.Forward(tokens[..length], positions);
        int vocab = model.VocabSize;
        // Row i predicts token i+1, so the final row has no target within the window.
        for (int i = 0; i < length - 1; i++)
        {
            var row = new ReadOnlySpan<float>(
                (void*)(logits.DataPointer + (nint)i * vocab * sizeof(float)), vocab);
            accumulator.Add(-LogProb.OfTarget(row, tokens[i + 1]));
        }

        return Summarize(accumulator, windows: 1);
    }
}
