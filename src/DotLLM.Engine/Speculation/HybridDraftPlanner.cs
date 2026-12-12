using DotLLM.Core.Constraints;

namespace DotLLM.Engine.Speculation;

/// <summary>Where a round's draft tokens came from (issue #2290).</summary>
public enum DraftSource
{
    /// <summary>No external draft: the MTP head drafts (or the round decodes plainly).</summary>
    None = 0,
    /// <summary>The decoding constraint allows exactly one token at each of these steps.</summary>
    Forced,
    /// <summary>The suffix automaton matched the recent history against earlier text.</summary>
    Suffix,
}

/// <summary>
/// Switches for the grammar-forced and suffix-automaton draft sources (issue #2290). Both are lossless: every draft is verified by the target in
/// the same forward as an MTP draft would be.
/// </summary>
/// <param name="Forced">Propose the run of constraint-forced tokens.</param>
/// <param name="Suffix">Propose the continuation of an earlier occurrence of the recent suffix.</param>
/// <param name="MinSuffixMatch">Shortest suffix match that may replace the MTP head's draft (the mix threshold).</param>
/// <param name="MinForcedRun">Shortest forced run proposed (a single forced token is cheaper left to the head).</param>
/// <param name="WindowTokens">Most drafts per round from these sources; 0 = the decoder's own draft depth K. Above K the host grows its snapshot scratch.</param>
public sealed record HybridDraftOptions(
    bool Forced = true,
    bool Suffix = true,
    int MinSuffixMatch = HybridDraftOptions.DefaultMinSuffixMatch,
    int MinForcedRun = HybridDraftOptions.DefaultMinForcedRun,
    int WindowTokens = 0)
{
    /// <summary>Env switch: <c>DOTLLM_SPEC_FORCED=1</c> turns grammar-forced speculative drafting on (#2290): a run of tokens the response-format constraint allows exactly one of is drafted without a model call. Off by default.</summary>
    public const string ForcedEnvVar = "DOTLLM_SPEC_FORCED";

    /// <summary>Env switch: <c>DOTLLM_SPEC_SAM=1</c> turns suffix-automaton speculative drafting on (#2290): the continuation of an earlier occurrence of the recent prompt + output suffix is drafted. Off by default.</summary>
    public const string SuffixEnvVar = "DOTLLM_SPEC_SAM";

    /// <summary>Env: shortest suffix match (tokens) before a suffix-automaton draft replaces the MTP head's (default 8; DOTLLM_SPEC_SAM, #2290).</summary>
    public const string MinMatchEnvVar = "DOTLLM_SPEC_SAM_MIN_MATCH";

    /// <summary>Env: shortest run of constraint-forced tokens drafted (default 2; DOTLLM_SPEC_FORCED, #2290).</summary>
    public const string MinForcedEnvVar = "DOTLLM_SPEC_FORCED_MIN_RUN";

    /// <summary>Env: most drafts per round from the forced / suffix-automaton sources (default = MTP depth K, max 15; #2290). Above K a Vulkan / CUDA hybrid host grows its recurrent-snapshot scratch.</summary>
    public const string WindowEnvVar = "DOTLLM_SPEC_DRAFT_WINDOW";

    /// <summary>Default mix threshold: a match this long copies text far more reliably than the head predicts it.</summary>
    public const int DefaultMinSuffixMatch = 8;

    /// <summary>Default shortest forced run.</summary>
    public const int DefaultMinForcedRun = 2;

    /// <summary>Largest window: bounds the verify batch and the per-round buffers.</summary>
    public const int MaxWindow = 15;

    /// <summary>The options the environment asks for, or null when neither source is switched on.</summary>
    /// <returns>The options, or null.</returns>
    public static HybridDraftOptions? FromEnvironment()
    {
        bool forced = Flag(ForcedEnvVar), suffix = Flag(SuffixEnvVar);
        if (!forced && !suffix) return null;
        return new HybridDraftOptions(forced, suffix,
            Math.Max(1, IntVar(MinMatchEnvVar, DefaultMinSuffixMatch)),
            Math.Max(1, IntVar(MinForcedEnvVar, DefaultMinForcedRun)),
            Math.Clamp(IntVar(WindowEnvVar, 0), 0, MaxWindow));
    }

    private static bool Flag(string name) => Environment.GetEnvironmentVariable(name) is "1" or "true" or "TRUE" or "on";

    private static int IntVar(string name, int fallback)
        => int.TryParse(Environment.GetEnvironmentVariable(name), out int v) ? v : fallback;
}

/// <summary>
/// Per-request draft arbitration for a speculative round (issue #2290). In priority order: a run of tokens the decoding constraint forces; the
/// continuation of an earlier occurrence of the recent suffix, when the match clears <see cref="HybridDraftOptions.MinSuffixMatch"/> and this
/// source's acceptance still pays; otherwise nothing, and the MTP head drafts as before. The planner proposes tokens only. The verify forward still
/// runs every one of them through the target (and the constraint), so a wrong proposal costs a row, never correctness.
/// </summary>
public sealed class HybridDraftPlanner
{
    // The suffix source backs off when its measured acceptance falls under this EMA, probing again every few rounds.
    private const double MinSuffixAcceptance = 0.25;
    private const int ProbeEvery = 8;

    private readonly HybridDraftOptions _options;
    private readonly TokenSuffixAutomaton? _sam;
    private readonly int[] _stopTokens;
    private double _suffixEma = 0.6;
    private int _suffixSkipped;

    /// <summary>Creates a planner over the prompt and the tokens generated so far.</summary>
    /// <param name="options">Source switches and thresholds.</param>
    /// <param name="prompt">Prompt tokens (indexed so the output can copy from them).</param>
    /// <param name="generated">Tokens generated so far.</param>
    /// <param name="stopTokens">Token ids at which a draft ends (end-of-sequence): a draft never runs across one.</param>
    public HybridDraftPlanner(HybridDraftOptions options, ReadOnlySpan<int> prompt, ReadOnlySpan<int> generated, ReadOnlySpan<int> stopTokens = default)
    {
        _options = options;
        _stopTokens = stopTokens.ToArray();
        if (options.Suffix)
        {
            _sam = new TokenSuffixAutomaton(initialCapacity: Math.Max(1024, (prompt.Length + generated.Length) * 2));
            _sam.Append(prompt);
            _sam.Append(generated);
        }
    }

    /// <summary>The options this planner was built with.</summary>
    public HybridDraftOptions Options => _options;

    /// <summary>The suffix automaton, or null when the suffix source is off.</summary>
    public TokenSuffixAutomaton? Automaton => _sam;

    /// <summary>Rounds that drafted from a forced run.</summary>
    public int ForcedRounds { get; private set; }

    /// <summary>Forced tokens proposed.</summary>
    public int ForcedDrafted { get; private set; }

    /// <summary>Forced tokens the verify accepted.</summary>
    public int ForcedAccepted { get; private set; }

    /// <summary>Rounds that drafted from a suffix match.</summary>
    public int SuffixRounds { get; private set; }

    /// <summary>Suffix tokens proposed.</summary>
    public int SuffixDrafted { get; private set; }

    /// <summary>Suffix tokens the verify accepted.</summary>
    public int SuffixAccepted { get; private set; }

    /// <summary>Records a committed token (after the verify, in order).</summary>
    /// <param name="token">The token.</param>
    public void Append(int token) => _sam?.Append(token);

    /// <summary>
    /// Chooses this round's external draft. Forced first, then suffix; otherwise 0 and the caller's own drafter runs.
    /// </summary>
    /// <param name="constraint">The request's constraint at its committed state (not advanced past the drafts), or null.</param>
    /// <param name="maxDrafts">Most drafts this round (the window, capped by the tokens still wanted).</param>
    /// <param name="dst">Destination, at least <paramref name="maxDrafts"/> long.</param>
    /// <param name="source">Which source drafted.</param>
    /// <returns>Drafts written.</returns>
    public int Plan(IDecodingConstraint? constraint, int maxDrafts, Span<int> dst, out DraftSource source)
    {
        source = DraftSource.None;
        maxDrafts = Math.Min(maxDrafts, dst.Length);
        if (maxDrafts <= 0) return 0;

        if (_options.Forced && constraint is not null)
        {
            int n = constraint.TryGetForcedTokens(dst.Slice(0, maxDrafts));
            n = TrimAtStop(dst, n);
            if (n >= _options.MinForcedRun)
            {
                source = DraftSource.Forced;
                return n;
            }
        }

        if (_sam is not null && _sam.MatchLength >= _options.MinSuffixMatch && SuffixPays())
        {
            int n = _sam.Draft(dst.Slice(0, maxDrafts), _options.MinSuffixMatch, out _);
            n = TrimAtStop(dst, n);
            if (constraint is not null) n = TrimToConstraint(constraint, dst, n);
            if (n >= 1)
            {
                source = DraftSource.Suffix;
                return n;
            }
        }
        return 0;
    }

    /// <summary>Feeds back one round's outcome.</summary>
    /// <param name="source">The source <see cref="Plan"/> reported.</param>
    /// <param name="drafted">Drafts proposed.</param>
    /// <param name="acceptedDrafts">Drafts the verify accepted (the round's own correction or bonus token excluded).</param>
    public void Record(DraftSource source, int drafted, int acceptedDrafts)
    {
        switch (source)
        {
            case DraftSource.Forced:
                ForcedRounds++; ForcedDrafted += drafted; ForcedAccepted += acceptedDrafts;
                break;
            case DraftSource.Suffix:
                SuffixRounds++; SuffixDrafted += drafted; SuffixAccepted += acceptedDrafts;
                if (drafted > 0) _suffixEma = 0.7 * _suffixEma + 0.3 * ((double)acceptedDrafts / drafted);
                _suffixSkipped = 0;
                break;
        }
    }

    /// <summary>One-line counters for <c>DOTLLM_MTP_TRACE</c>.</summary>
    /// <returns>The summary.</returns>
    public string Describe()
        => $"[spec-src] forced rounds={ForcedRounds} drafted={ForcedDrafted} accepted={ForcedAccepted} | " +
           $"suffix rounds={SuffixRounds} drafted={SuffixDrafted} accepted={SuffixAccepted} ema={_suffixEma:F2}";

    private bool SuffixPays()
    {
        if (_suffixEma >= MinSuffixAcceptance) return true;
        // Backed off: spend a probe round every few eligible matches so a copy-heavy stretch that starts later is still noticed.
        if (++_suffixSkipped >= ProbeEvery) { _suffixSkipped = 0; return true; }
        return false;
    }

    /// <summary>A draft ends at (and includes) the first stop token.</summary>
    private int TrimAtStop(Span<int> dst, int n)
    {
        if (_stopTokens.Length == 0) return n;
        for (int i = 0; i < n; i++)
            if (_stopTokens.AsSpan().Contains(dst[i])) return i + 1;
        return n;
    }

    /// <summary>A draft ends before the first token the constraint would not allow: the verify would reject it anyway, after spending the row.</summary>
    private static int TrimToConstraint(IDecodingConstraint constraint, Span<int> dst, int n)
    {
        if (n == 0) return 0;
        IDecodingConstraint probe = constraint.Clone();
        for (int i = 0; i < n; i++)
        {
            if (probe.IsComplete() || !probe.GetAllowedTokens().IsAllowed(dst[i])) return i;
            probe.Advance(dst[i]);
        }
        return n;
    }
}
