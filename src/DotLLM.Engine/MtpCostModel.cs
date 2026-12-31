namespace DotLLM.Engine;

/// <summary>
/// Online cost/acceptance model of one model's MTP rounds (issue #900): per-position draft acceptance and the wall time of a round as a
/// function of its draft length K. From those it predicts the throughput (generated tokens per millisecond) of every K and picks the best,
/// and says whether even the best K is slower than plain decode.
/// </summary>
/// <remarks>
/// <para><b>Why K is a lever.</b> A round drafts K tokens (K sequential head steps), verifies K+1 rows in one trunk forward and commits
/// <c>1 + accepted</c> tokens. On a mixture-of-experts trunk every verify row reads its own experts, so round time grows roughly linearly with K
/// while the expected tokens per round flatten (acceptance multiplies down the chain): the K that is right for a bandwidth-bound 60 GiB file is
/// too long for a 37 GiB one, where measured K=4 rounds lost to plain decode at every acceptance seen. The model therefore measures instead of
/// assuming: acceptance per draft position (EMA of P(position i accepted | positions below accepted)) and round milliseconds per K (EMA).</para>
/// <para><b>Unmeasured K.</b> Interpolated/extrapolated linearly from the nearest measured Ks; with a single measured K a proportional guess
/// (<c>K + 1 + <see cref="FixedRows"/></c> rows) is used. The guess is only ever a reason to try a K once: the round that follows replaces it with a
/// measurement (see <see cref="MtpRoundController"/>, which also re-measures neighbouring Ks periodically).</para>
/// <para>Thread-safe; one instance lives in the <see cref="MtpAdaptiveGate"/> of a generator and so persists across requests (acceptance moves with
/// content, hence the decay).</para>
/// </remarks>
public sealed class MtpCostModel
{
    /// <summary>Largest draft length the model tracks.</summary>
    public const int MaxK = 8;

    /// <summary>EMA weight of a new observation.</summary>
    private const double Alpha = 0.25;

    /// <summary>Smallest EMA weight of an acceptance observation (about the last 30 rounds count).</summary>
    private const double AcceptanceAlphaFloor = 0.03;

    /// <summary>Acceptance assumed for a draft position that has never been observed (the K=4 mean seen on the released head is ~0.7).</summary>
    public const double PriorAcceptance = 0.7;

    /// <summary>Row-equivalents of fixed per-round cost (head absorb, state restore, argmax readbacks) assumed by the one-point extrapolation.</summary>
    public const double FixedRows = 1.5;

    private readonly object _lock = new();
    private readonly double[] _acc = new double[MaxK + 1];
    private readonly int[] _accN = new int[MaxK + 1];
    private readonly double[] _cost = new double[MaxK + 1];
    private readonly int[] _costN = new int[MaxK + 1];
    private readonly bool[] _coldDropped = new bool[MaxK + 1];
    private readonly bool[] _ran = new bool[MaxK + 1];
    private bool _firstRoundSeen;

    /// <summary>
    /// A first round at a draft length that takes more than this multiple of the model's prediction for it is a first-use round (new verify row count:
    /// pipeline / descriptor creation) and its time is not a cost sample. Measured on qwen4exp Vulkan (#2239): 250-330 ms against 35-55 ms warm,
    /// once per row count per process (K=1 248 ms, K=2 299 ms, K=3 322 ms, K=4 first 346 ms); recorded as costs, they made every K but the
    /// opening one look 5-8x too slow, and since a K that looks slow is never chosen, nothing ever corrected the estimate.
    /// </summary>
    public const double FirstUseFactor = 2.0;

    /// <summary>Forgets every observation (see <see cref="MtpAdaptiveGate.Reset"/>).</summary>
    public void Reset()
    {
        lock (_lock)
        {
            Array.Clear(_acc); Array.Clear(_accN); Array.Clear(_cost); Array.Clear(_costN);
            _firstRoundSeen = false;
            Array.Clear(_coldDropped); Array.Clear(_ran);
        }
    }

    /// <summary>Records one finished round: draft length <paramref name="k"/>, <paramref name="accepted"/> drafts accepted (0..k), wall milliseconds.</summary>
    /// <returns><see langword="true"/> when the round was treated as cold (its time was not recorded): the model's very first round, or the first round at a
    /// draft length that took more than <see cref="FirstUseFactor"/> times the prediction. Callers keep such rounds out of their own timing windows too.</returns>
    public bool RecordRound(int k, int accepted, double roundMs)
    {
        if (k < 1 || k > MaxK || roundMs <= 0) return false;
        accepted = Math.Clamp(accepted, 0, k);
        lock (_lock)
        {
            // The very first round of a model pays for cold pages / clock ramp (1.3-2x slow on this box): keep its acceptance, drop its time.
            bool coldRound = !_firstRoundSeen;
            _firstRoundSeen = true;
            // Likewise the first round at a draft length that was never measured and is far slower than the neighbours predict it (one drop per K:
            // a K that really is that slow is recorded the second time).
            if (!coldRound && _costN[k] == 0 && !_coldDropped[k])
            {
                double predicted = PredictRoundMsLocked(k);
                if (predicted > 0 && roundMs > FirstUseFactor * predicted) { coldRound = true; _coldDropped[k] = true; }
            }
            _ran[k] = true;
            if (!coldRound)
            {
                _cost[k] = _costN[k] == 0 ? roundMs : _cost[k] + Alpha * (roundMs - _cost[k]);
                _costN[k]++;
            }
            // Position i was "reached" when positions 1..i-1 were all accepted, i.e. accepted >= i-1; it was accepted when accepted >= i.
            for (int i = 1; i <= k && accepted >= i - 1; i++)
            {
                double hit = accepted >= i ? 1.0 : 0.0;
                // Acceptance is a Bernoulli rate: a running mean first (1/n), then a slow EMA, so one lucky round does not move the best K.
                _accN[i]++;
                _acc[i] = _accN[i] == 1 ? hit : _acc[i] + Math.Max(1.0 / _accN[i], AcceptanceAlphaFloor) * (hit - _acc[i]);
            }
            return coldRound;
        }
    }

    /// <summary>True once a round at draft length <paramref name="k"/> has run (measured or dropped as cold): a K that has never run costs a first-use round.</summary>
    public bool HasRun(int k) { lock (_lock) return (uint)k <= MaxK && _ran[k]; }

    /// <summary>Rounds recorded for draft length <paramref name="k"/>.</summary>
    public int RoundsAt(int k) { lock (_lock) return (uint)k <= MaxK ? _costN[k] : 0; }

    /// <summary>Total rounds recorded.</summary>
    public int TotalRounds { get { lock (_lock) { int n = 0; for (int k = 1; k <= MaxK; k++) n += _costN[k]; return n; } } }

    /// <summary>Expected tokens a round of draft length <paramref name="k"/> commits: 1 (the correction/bonus) plus the expected accepted drafts.</summary>
    public double ExpectedTokens(int k)
    {
        lock (_lock) return ExpectedTokensLocked(k);
    }

    // z > 0 swaps each observed acceptance for its Wilson upper bound (an optimistic estimate that tightens as observations accumulate).
    private double ExpectedTokensLocked(int k, double z = 0)
    {
        double prior = PriorLocked(z);
        double chain = 1.0, tokens = 1.0;
        for (int i = 1; i <= Math.Min(k, MaxK); i++)
        {
            chain *= _accN[i] > 0 ? AcceptanceLocked(i, z) : prior;
            tokens += chain;
        }
        return tokens;
    }

    /// <summary>Observations after which a position's acceptance EMA stops tightening (its weight floor is <see cref="AcceptanceAlphaFloor"/>).</summary>
    private const int MaxEffectiveSamples = 33;   // the EMA's weight floor: the Wilson bound stops tightening here

    private double AcceptanceLocked(int i, double z)
    {
        double p = _acc[i];
        if (z <= 0) return p;
        double n = Math.Min(_accN[i], MaxEffectiveSamples), z2 = z * z;
        return Math.Min(1.0, (p + z2 / (2 * n) + z * Math.Sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / (1 + z2 / n));
    }

    // A position never observed inherits the observed positions' mean, so a long K that has only run short rounds is not judged on a fixed prior.
    private double PriorLocked(double z = 0)
    {
        double sum = 0; int n = 0;
        for (int i = 1; i <= MaxK; i++) if (_accN[i] > 0) { sum += AcceptanceLocked(i, z); n++; }
        return n > 0 ? sum / n : PriorAcceptance;
    }

    /// <summary>Predicted wall milliseconds of a round of draft length <paramref name="k"/>; 0 when nothing has been measured yet.</summary>
    public double PredictRoundMs(int k)
    {
        lock (_lock) return PredictRoundMsLocked(k);
    }

    private double PredictRoundMsLocked(int k)
    {
        if (_costN[k] > 0) return _cost[k];
        int lo = 0, hi = 0;
        for (int j = 1; j <= MaxK; j++)
        {
            if (_costN[j] == 0) continue;
            if (j < k) lo = j;                       // nearest measured below
            else if (j > k && hi == 0) hi = j;       // nearest measured above
        }
        if (lo > 0 && hi > 0)
            return _cost[lo] + (_cost[hi] - _cost[lo]) * (k - lo) / (hi - lo);
        if (lo > 0 || hi > 0)
        {
            int a = lo > 0 ? lo : hi;
            // A second measured point on the same side gives a slope; otherwise a proportional guess.
            int b = 0;
            for (int j = 1; j <= MaxK; j++) if (_costN[j] > 0 && j != a && (b == 0 || Math.Abs(j - a) < Math.Abs(b - a))) b = j;
            if (b > 0)
                return Math.Max(_cost[a] + (_cost[b] - _cost[a]) * (k - a) / (b - a), _cost[a] * 0.25);
            return _cost[a] * (k + 1 + FixedRows) / (a + 1 + FixedRows);
        }
        return 0;
    }

    /// <summary>
    /// The draft length in 1..<paramref name="maxK"/> with the lowest predicted milliseconds per generated token, and that figure.
    /// Returns <c>(maxK, 0)</c> while nothing has been measured.
    /// </summary>
    public (int K, double MsPerToken) BestK(int maxK)
    {
        maxK = Math.Clamp(maxK, 1, MaxK);
        lock (_lock)
        {
            int best = maxK; double bestMs = 0;
            for (int k = 1; k <= maxK; k++)
            {
                double c = PredictRoundMsLocked(k);
                if (c <= 0) continue;
                double perTok = c / ExpectedTokensLocked(k);
                if (bestMs == 0 || perTok < bestMs) { bestMs = perTok; best = k; }
            }
            return (best, bestMs);
        }
    }

    /// <summary>Like <see cref="BestK"/> over only the draft lengths that have already run (no first-use round); <c>(0, 0)</c> when none has.</summary>
    public (int K, double MsPerToken) BestRunK(int maxK)
    {
        maxK = Math.Clamp(maxK, 1, MaxK);
        lock (_lock)
        {
            int best = 0; double bestMs = 0;
            for (int k = 1; k <= maxK; k++)
            {
                if (!_ran[k]) continue;
                double c = PredictRoundMsLocked(k);
                if (c <= 0) continue;
                double perTok = c / ExpectedTokensLocked(k);
                if (bestMs == 0 || perTok < bestMs) { bestMs = perTok; best = k; }
            }
            return (best, bestMs);
        }
    }

    /// <summary>
    /// Like <see cref="BestK"/> but with every observed acceptance replaced by its Wilson upper bound at <paramref name="z"/> standard errors: the best
    /// ms per token MTP could plausibly reach given the evidence so far. A handful of rounds leaves the bound wide, so a request cannot be judged a
    /// loser on one unlucky stretch of drafts (#2095: 3 of 13 drafts accepted in the first rounds of a run that accepts 64%).
    /// </summary>
    public (int K, double MsPerToken) OptimisticBestK(int maxK, double z)
    {
        maxK = Math.Clamp(maxK, 1, MaxK);
        lock (_lock)
        {
            int best = maxK; double bestMs = 0;
            for (int k = 1; k <= maxK; k++)
            {
                double c = PredictRoundMsLocked(k);
                if (c <= 0) continue;
                double perTok = c / ExpectedTokensLocked(k, z);
                if (bestMs == 0 || perTok < bestMs) { bestMs = perTok; best = k; }
            }
            return (best, bestMs);
        }
    }

    /// <summary>Predicted ms per generated token at draft length <paramref name="k"/>; 0 when unknown.</summary>
    public double MsPerToken(int k)
    {
        lock (_lock)
        {
            double c = PredictRoundMsLocked(Math.Clamp(k, 1, MaxK));
            return c <= 0 ? 0 : c / ExpectedTokensLocked(k);
        }
    }

    /// <summary>One-line state for the per-round trace: acceptance per position and the round ms measured per K (<c>-</c> = unmeasured).</summary>
    public string Describe(int maxK)
    {
        lock (_lock)
        {
            var sb = new System.Text.StringBuilder("acc=");
            for (int i = 1; i <= maxK; i++) sb.Append(_accN[i] > 0 ? $"{_acc[i]:F2}/{_accN[i]} " : "-/0 ");
            sb.Append("cost=");
            for (int k = 1; k <= maxK; k++) sb.Append(_costN[k] > 0 ? $"{_cost[k]:F1}/{_costN[k]} " : "-/0 ");
            return sb.ToString().TrimEnd();
        }
    }

    /// <summary>Observed acceptance of draft position <paramref name="i"/> (1-based), or the prior when never observed.</summary>
    public double Acceptance(int i)
    {
        lock (_lock) return (uint)(i - 1) < MaxK && _accN[i] > 0 ? _acc[i] : PriorLocked();
    }
}

/// <summary>
/// Decides, after each head draft step, whether a round keeps drafting (#2239 M2). Implemented by <see cref="MtpRoundController"/>.
/// </summary>
public interface IMtpDraftContinuation
{
    /// <summary>
    /// Called after draft <paramref name="draftIndex"/> (0-based) was made with softmax probability <paramref name="topProb"/> of its token, while a longer
    /// round (up to <paramref name="maxK"/> drafts) is still allowed. Returns true to draft one more token.
    /// </summary>
    bool ContinueDrafting(int draftIndex, float topProb, int maxK);
}

/// <summary>
/// The confidence stop rule for pinned-greedy (temperature 0, #2479) requests: the same inequality as <see cref="MtpRoundController.ShouldExtend"/>, but with NO clock.
/// The round cost is the fixed model <c>cost(k) = 1 + rowCost * k</c> (one base step plus a constant per drafted row) and the next position's acceptance is taken
/// to be the draft just made (<c>pTop</c>, persistence). Everything is a function of the draft confidences of the round, so the same model, prompt and
/// arguments give the same truncations in every run and every process (the measured controller's cost model moves with the machine and cannot offer that).
/// Stateless across rounds (the chain restarts at draft 0), so one instance per request is safe to reuse.
/// </summary>
public sealed class MtpFixedDraftRule : IMtpDraftContinuation
{
    /// <summary>Relative cost of one more drafted row (head step plus a verify row) against a base round: a default, not a fit to one machine (override <c>DOTLLM_MTP_CONF_GATE_ROWCOST</c>).</summary>
    public const double DefaultRowCost = 0.3;

    private readonly double _rowCost;
    private double _chain = 1, _expected = 1;

    /// <summary>Creates the rule with <paramref name="rowCost"/> (the default when null or not a positive finite number).</summary>
    public MtpFixedDraftRule(double? rowCost = null)
        => _rowCost = rowCost is { } c && double.IsFinite(c) && c > 0 ? c : DefaultRowCost;

    /// <summary>The rule configured from <c>DOTLLM_MTP_CONF_GATE_ROWCOST</c> (a positive number; anything else is the default).</summary>
    public static MtpFixedDraftRule FromEnvironment()
        => new(double.TryParse(Environment.GetEnvironmentVariable("DOTLLM_MTP_CONF_GATE_ROWCOST"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double v) ? v : null);

    /// <inheritdoc/>
    public bool ContinueDrafting(int draftIndex, float topProb, int maxK)
    {
        if (draftIndex == 0) { _chain = 1; _expected = 1; }
        if (!float.IsFinite(topProb)) return true;
        _chain *= Math.Clamp(topProb, 0f, 1f);
        _expected += _chain;
        int drafted = draftIndex + 1;
        if (drafted + 1 > Math.Min(maxK, MtpCostModel.MaxK)) return true;
        return MtpRoundController.ShouldExtend(_expected, _chain, Math.Clamp(topProb, 0f, 1f), 1 + _rowCost * drafted, 1 + _rowCost * (drafted + 1));
    }
}

/// <summary>
/// Per-request MTP round policy on top of an <see cref="MtpCostModel"/>: warms up at the configured K, then follows the model's best K, re-measures
/// a neighbouring K now and then so the model cannot go stale, and says when the request should drop to plain decode because MTP is measurably slower.
/// </summary>
public sealed class MtpRoundController : IMtpDraftContinuation
{
    /// <summary>Rounds at the configured K before the model is trusted (the first round also pays for clock ramp / cold pages).</summary>
    public const int WarmupRounds = 3;

    /// <summary>Every this many rounds one round runs a neighbouring K to refresh its cost estimate.</summary>
    public const int ExploreEvery = 16;

    /// <summary>Rounds before a fall-back to plain decode is considered.</summary>
    public const int MinRoundsForFallback = 5;

    /// <summary>MTP must be this much slower per token than plain before the request drops it (hysteresis against noise).</summary>
    public const double FallbackMargin = 0.04;

    /// <summary>
    /// Confidence (standard errors of a Wilson upper bound on each draft position's acceptance) used while the request is young: until its
    /// <see cref="FallbackWindowRounds"/>-round window is full the fall-back acts on the OPTIMISTIC cost, so only a loss that survives the benefit of the
    /// doubt drops MTP (a 3-of-13 opening must not condemn a run that accepts 64%). The bound cannot be left on for good: the cost model persists across
    /// requests and its acceptance EMA stops tightening at about 33 observations, so a permanent optimism would hide a moderate (1.10-1.15x) loser
    /// indefinitely. Once the window is full the rule is the plain point estimate AND the window's measured ms/token.
    /// </summary>
    public const double FallbackConfidenceZ = 1.28;

    /// <summary>
    /// Diagnostic override of <see cref="FallbackConfidenceZ"/> (<c>DOTLLM_MTP_FALLBACK_Z</c>): <c>0</c> reproduces the pre-#2095 point-estimate fall-back, so a
    /// same-session A/B of old against new gate needs no second build. Not a tuning knob.
    /// </summary>
    public static double FallbackZ { get; } = ParseFallbackZ(Environment.GetEnvironmentVariable("DOTLLM_MTP_FALLBACK_Z"));

    /// <summary>Parses the override; anything that is not a finite number &gt;= 0 (empty, garbage, NaN, Infinity, negative) yields <see cref="FallbackConfidenceZ"/>.</summary>
    public static double ParseFallbackZ(string? text)
        => double.TryParse(text, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var z) && double.IsFinite(z) && z >= 0
            ? z : FallbackConfidenceZ;

    /// <summary>
    /// Zero-draft calibration rounds a request runs when its gate has no plain-decode sample yet (#906). The first <see cref="CalibrationColdRounds"/> are cold
    /// (clock ramp, first-use pipelines, cold n-gram pages: 140-260 ms against 45 ms warm on UD-IQ4_XS in a fresh process) and are not counted; the median of
    /// the rest is the request's plain reference and the gate's first plain sample.
    /// </summary>
    public const int CalibrationRounds = 8;

    /// <summary>Leading calibration rounds that are discarded as cold.</summary>
    public const int CalibrationColdRounds = 2;

    /// <summary>
    /// A request calibrates only when it is long enough for the calibration to matter: the rounds run at plain speed, so a request must have enough tokens
    /// left for a win to repay them, and a short one could not amortise a speculative start anyway.
    /// </summary>
    public const int MinTokensToCalibrate = 48;

    /// <summary>
    /// A draft length that has never run in this process costs a first-use round (250-330 ms on qwen4exp Vulkan: roughly a dozen plain decode steps) before
    /// it can show any gain of its own, of about 6% at best on that model (K=1 and K=2 differ by that much), so exploring one pays back only over some 180 further tokens. A request with fewer
    /// tokens left stays on draft lengths that already ran.
    /// </summary>
    public const int ExploreUnseenMinRemaining = 192;

    private readonly MtpCostModel _model;
    private readonly int _configuredK;
    private int _round;
    private int _roundsThisRequest;
    private readonly Queue<(double Ms, int Tokens)> _window = new();
    private double _windowMs;
    private int _windowTokens;

    /// <summary>Rounds of this request whose measured time and tokens back the fall-back (the model's prediction alone can be skewed by one stall).</summary>
    public const int FallbackWindowRounds = 24;
    private int _calibrationLeft;
    private int _calibrationSeen;
    private readonly List<double> _calibrationSamples = new();
    private readonly MtpAdaptiveGate? _gate;

    /// <param name="model">Shared cost model.</param>
    /// <param name="configuredK">The K the caller asked for; also the upper bound.</param>
    /// <param name="calibratePlain">Start with <see cref="CalibrationRounds"/> zero-draft rounds that measure plain decode inside this request. Set when the gate has
    /// no plain sample: without a reference a losing configuration cannot be detected, and the first request would run entirely on MTP.</param>
    /// <param name="gate">The gate that receives the calibrated plain reference as its first plain sample (null in unit tests of the controller alone).</param>
    /// <param name="keepContextWhenClosed">The drafter's state stays current through zero-draft rounds (<see cref="DotLLM.Core.Models.IMtpState.KeepsContextWhilePlain"/>): a losing request then
    /// pauses drafting (<see cref="Closed"/>) and re-probes it now and then, instead of dropping it for the rest of the request.</param>
    public MtpRoundController(MtpCostModel model, int configuredK, bool calibratePlain = false, MtpAdaptiveGate? gate = null, bool keepContextWhenClosed = false)
    {
        KeepsContextWhenClosed = keepContextWhenClosed;
        _gate = gate;
        _model = model;
        _configuredK = Math.Clamp(configuredK, 1, MtpCostModel.MaxK);
        _calibrationLeft = calibratePlain ? CalibrationRounds : 0;
    }

    /// <summary>True when this request pauses and re-probes drafting (see the constructor) rather than falling back for good.</summary>
    public bool KeepsContextWhenClosed { get; }

    /// <summary>True while drafting is paused: rounds are zero-draft steps except for a probe now and then.</summary>
    public bool Closed => _closed;

    /// <summary>Zero-draft rounds before the first probe of a closed gate.</summary>
    public const int ProbeIntervalInitial = 8;

    /// <summary>Longest gap between probes (rounds): each failed probe doubles the gap up to this.</summary>
    public const int ProbeIntervalMax = 128;

    /// <summary>Drafting rounds of one probe (the verdict is the probe's own ms per token against the closed rounds').</summary>
    public const int ProbeRounds = 2;

    /// <summary>Rounds a reopened gate runs before the close rule is consulted again (hysteresis: the persistent model lags the probe).</summary>
    public const int MinOpenRounds = 3;

    /// <summary>Rounds a context-keeping (block) drafter runs before its close may be decided.</summary>
    public const int BlockDrafterMinRoundsForClose = 3;

    private bool _closed, _probing, _probeEvalPending, _everClosed;
    private int _closedRounds, _probeLeft, _probeInterval = ProbeIntervalInitial, _openRounds;
    private double _closedMsPerToken, _preCloseMsPerToken, _freshPlain;
    private bool _confirmPending;
    /// <summary>Paused rounds a fresh close runs before it is confirmed against a plain figure measured now (heat moves the plain reference under a request).</summary>
    public const int ConfirmRounds = 2;

    /// <summary>Number of times this request closed the gate (diagnostics and tests).</summary>
    public int CloseCount { get; private set; }

    /// <summary>Number of times this request reopened it after a probe (diagnostics and tests).</summary>
    public int ReopenCount { get; private set; }

    /// <summary>
    /// For a controller that keeps context: decides, before a round, whether drafting is paused. Closes on the fall-back rule; while closed, a finished
    /// probe reopens it when its own measured ms per token beat the closed rounds' (plain step plus context injection), else the next probe is twice as far away.
    /// </summary>
    public void UpdateClosedState(double plainMsPerToken)
    {
        if (!KeepsContextWhenClosed) return;
        if (!_closed)
        {
            if (_openRounds < MinOpenRounds || !ShouldFallBack(_freshPlain > 0 ? _freshPlain : plainMsPerToken)) return;   // the plain figure measured at the last confirmation outranks the gate's older one
            _closed = true;
            _closedRounds = 0;
            _probeLeft = 0;
            _probing = false;
            CloseCount++;
            _preCloseMsPerToken = _windowTokens > 0 ? _windowMs / _windowTokens : 0;
            _closedMsPerToken = 0;       // measured fresh by the next paused rounds
            _confirmPending = true;
            _window.Clear(); _windowMs = 0; _windowTokens = 0;   // the probe's verdict is judged on its own rounds, not on the losing stretch before it
            if (!_everClosed) RecordFallback();                   // the gate remembers the loss once per request, as a fall-back would
            _everClosed = true;
            if (MtpAdaptiveGate.TraceEnabled) Console.Error.WriteLine($"[mtp] drafting paused (close #{CloseCount}), next probe in {_probeInterval} rounds");
            return;
        }
        if (_confirmPending)
        {
            // The close rested on a plain reference taken earlier (a throttling machine slows everything, so a cool reference makes a winning drafter look like a loser).
            // Two paused rounds give a plain figure from NOW: when the drafter's own recent figure beats it, the close was a mistake and drafting resumes at once.
            if (_closedRounds < ConfirmRounds) return;
            _confirmPending = false;
            if (_closedMsPerToken > 0) _freshPlain = _closedMsPerToken;
            if (_preCloseMsPerToken > 0 && _closedMsPerToken > 0 && _preCloseMsPerToken < _closedMsPerToken)
            {
                _closed = false;
                _openRounds = 0;
                ReopenCount++;
                if (MtpAdaptiveGate.TraceEnabled) Console.Error.WriteLine($"[mtp] close withdrawn: drafting {_preCloseMsPerToken:F1} ms/token beats plain measured now {_closedMsPerToken:F1}");
                return;
            }
        }
        if (!_probeEvalPending) return;
        _probeEvalPending = false;
        _probing = false;
        double reference = _closedMsPerToken > 0 ? _closedMsPerToken : plainMsPerToken > 0 ? plainMsPerToken : CalibratedPlainMsPerToken;
        double probe = _windowTokens > 0 ? _windowMs / _windowTokens : double.MaxValue;
        if (reference > 0 && probe < reference)
        {
            _closed = false;
            _openRounds = 0;
            ReopenCount++;
            if (MtpAdaptiveGate.TraceEnabled) Console.Error.WriteLine($"[mtp] drafting resumed: probe {probe:F1} ms/token vs closed {reference:F1}");
        }
        else
        {
            _probeInterval = Math.Min(_probeInterval * 2, ProbeIntervalMax);
            if (MtpAdaptiveGate.TraceEnabled) Console.Error.WriteLine($"[mtp] probe lost ({probe:F1} vs {reference:F1} ms/token); next in {_probeInterval} rounds");
        }
    }

    private double _gateChain = 1, _gateExpected = 1;

    /// <summary>
    /// The confidence stop rule (#2239 M2), parameter-free: with <c>E(K')</c> the expected tokens of the round as drafted so far (<c>1 + sum_m prod_{j&lt;=m} p_j</c>)
    /// and <c>X</c> the extension's extra expected tokens (the chain probability times the model's acceptance of the next position), draft one more only when
    /// <c>(E + X) / cost(K'+1) &gt; E / cost(K')</c>. Unmeasured costs, a non-finite confidence, or a K beyond the model's range never stop a round.
    /// </summary>
    public bool ContinueDrafting(int draftIndex, float topProb, int maxK)
    {
        if (draftIndex == 0) { _gateChain = 1; _gateExpected = 1; }
        if (!float.IsFinite(topProb)) return true;   // unknown confidence: ungated
        _gateChain *= Math.Clamp(topProb, 0f, 1f);
        _gateExpected += _gateChain;
        int drafted = draftIndex + 1;
        if (drafted + 1 > Math.Min(maxK, MtpCostModel.MaxK)) return true;
        return ShouldExtend(_gateExpected, _gateChain, _model.Acceptance(drafted + 1), _model.PredictRoundMs(drafted), _model.PredictRoundMs(drafted + 1));
    }

    /// <summary>The stop rule's inequality on plain numbers: <c>(E + chain * nextAcceptance) / costNext &gt; E / costCurrent</c>; true when either cost is unknown (&lt;= 0).</summary>
    public static bool ShouldExtend(double expectedTokens, double chain, double nextAcceptance, double costCurrent, double costNext)
    {
        if (costCurrent <= 0 || costNext <= 0) return true;
        return (expectedTokens + chain * nextAcceptance) / costNext > expectedTokens / costCurrent;
    }

    /// <summary>True while zero-draft calibration rounds remain.</summary>
    public bool Calibrating => _calibrationLeft > 0;

    /// <summary>Plain-decode milliseconds per token measured by this request's calibration rounds (median of the counted ones); 0 until one counted round ran.</summary>
    public double CalibratedPlainMsPerToken
    {
        get
        {
            if (_calibrationSamples.Count == 0) return 0;
            var sorted = _calibrationSamples.OrderBy(x => x).ToList();
            return sorted[sorted.Count / 2];
        }
    }

    /// <summary>
    /// Draft length for the next round, never above <paramref name="remainingTokens"/> or the configured K. Returns 0 for a calibration round (no draft,
    /// one committed token; see <see cref="MtpSpeculativeDecoder"/>).
    /// </summary>
    public int NextK(int remainingTokens)
    {
        if (_calibrationLeft > 0)
            return 0;
        if (_closed)
        {
            if (_probeLeft > 0) { _probeLeft--; _probing = true; }
            else if (_closedRounds >= _probeInterval) { _closedRounds = 0; _probeLeft = ProbeRounds - 1; _probing = true; }
            else return 0;
        }
        int cap = Math.Min(_configuredK, Math.Max(remainingTokens, 1));
        int k;
        if (_roundsThisRequest < WarmupRounds && _model.RoundsAt(_configuredK) < WarmupRounds)
            k = cap;
        else
        {
            k = _model.BestK(_configuredK).K;
            bool affordUnseen = remainingTokens >= ExploreUnseenMinRemaining;
            if (!affordUnseen && !_model.HasRun(k) && _model.BestRunK(_configuredK).K is > 0 and var ran) k = ran;
            if (_round > 0 && _round % ExploreEvery == 0)
            {
                // Refresh the less-measured neighbour of the current best (an unseen one only when enough tokens remain to repay its first-use round).
                int up = Math.Min(k + 1, _configuredK), down = Math.Max(k - 1, 1);
                int pick = _model.RoundsAt(up) <= _model.RoundsAt(down) ? up : down;
                if (affordUnseen || _model.HasRun(pick)) k = pick;
            }
        }
        _round++;
        return Math.Clamp(k, 1, cap);
    }

    /// <summary>Feeds back a finished round (<paramref name="emitted"/> = tokens committed, i.e. accepted drafts + 1). <paramref name="k"/> 0 is a calibration round.</summary>
    public void Record(int k, int emitted, double roundMs, double draftMs = 0, double verifyMs = 0)
    {
        if (MtpAdaptiveGate.RoundTraceEnabled)
            Console.Error.WriteLine($"[mtp-round] n={_calibrationSeen + _roundsThisRequest + 1} K={k} emitted={emitted} round={roundMs:F1} draft={draftMs:F1} verify={verifyMs:F1} ms{(_calibrationLeft > 0 ? " (calibration)" : "")} | before: {_model.Describe(_configuredK)} bestK={_model.BestK(_configuredK).K}");
        if (k == 0 && _closed && _calibrationLeft == 0)
        {
            // A paused round: a plain step plus its context injection. Its cost is what staying closed costs, the figure a probe has to beat.
            _closedRounds++;
            if (roundMs > 0 && emitted > 0)
            {
                double ms = roundMs / emitted;
                _closedMsPerToken = _closedMsPerToken <= 0 ? ms : _closedMsPerToken + 0.3 * (ms - _closedMsPerToken);
            }
            return;
        }
        if (k == 0)
        {
            if (_calibrationLeft > 0) _calibrationLeft--;
            bool cold = _calibrationSeen++ < CalibrationColdRounds;
            if (MtpAdaptiveGate.TraceEnabled)
                Console.Error.WriteLine($"[mtp] calibration round {_calibrationSeen}/{CalibrationRounds}: {roundMs:F1} ms{(cold ? " (cold, not counted)" : "")}");
            if (!cold && roundMs > 0 && emitted > 0) _calibrationSamples.Add(roundMs / emitted);
            if (_calibrationLeft == 0 && _calibrationSamples.Count > 0)
            {
                _gate?.AdoptPlainReference(CalibratedPlainMsPerToken);
                if (MtpAdaptiveGate.TraceEnabled)
                    Console.Error.WriteLine($"[mtp] calibrated plain reference: {CalibratedPlainMsPerToken:F1} ms/token ({_calibrationSamples.Count} counted rounds)");
            }
            return;
        }
        _roundsThisRequest++;
        if (!_closed) _openRounds++;
        else if (_probing && _probeLeft == 0) _probeEvalPending = true;
        bool firstUse = _model.RecordRound(k, emitted - 1, roundMs);
        // A first-use round is a one-off (pipeline creation for a new row count), not what the next rounds will cost: it stays out of the window the
        // fall-back judges, or one 346 ms round in a 12-token stretch reads as 76 ms/token and drops a configuration that runs at 33 (#2239).
        if (!firstUse)
        {
            _window.Enqueue((roundMs, emitted)); _windowMs += roundMs; _windowTokens += emitted;
            if (_window.Count > FallbackWindowRounds) { var old = _window.Dequeue(); _windowMs -= old.Ms; _windowTokens -= old.Tokens; }
        }
        if (MtpAdaptiveGate.TraceEnabled && _roundsThisRequest <= MinRoundsForFallback + 3)
            Console.Error.WriteLine($"[mtp] round {_roundsThisRequest}: K={k} emitted={emitted} {roundMs:F1} ms{(firstUse ? " (first-use, not counted)" : "")}; best K now {_model.BestK(_configuredK).K}");
    }

    /// <summary>
    /// Hands the gate the figure a fall-back was decided on (this request's measured ms per generated token over its last <see cref="FallbackWindowRounds"/> rounds) as this context band's MTP sample, so the
    /// loss is remembered and later requests stop retrying MTP (#2018): the fall-back floor leaves too few tokens for the gate's own minimum sample.
    /// </summary>
    public void RecordFallback()
    {
        // The figure the decision rested on: what this request measured over its recent rounds (the model's best-K estimate when there are none).
        double perTok = _windowTokens > 0 ? _windowMs / _windowTokens : _model.BestK(_configuredK).MsPerToken;
        _gate?.RecordFallback(perTok);
        if (MtpAdaptiveGate.TraceEnabled)
            Console.Error.WriteLine($"[mtp] fell back after {_roundsThisRequest} rounds: recent-rounds MTP {perTok:F1} ms/token recorded as the MTP sample");
    }

    /// <summary>
    /// True when the model's best K is slower per generated token than plain decode (<paramref name="plainMsPerToken"/> &gt; 0, else this request's own
    /// calibration) by more than <see cref="FallbackMargin"/>, after enough rounds in this request to trust it.
    /// </summary>
    public bool ShouldFallBack(double plainMsPerToken)
    {
        if (plainMsPerToken <= 0) plainMsPerToken = CalibratedPlainMsPerToken;
        // A drafter that keeps its context while paused can be resumed for the price of two plain rounds, so its close is reversible and may rest on less evidence:
        // three rounds and half the optimism, where a one-way fall-back needs five (#2430: a 20-token reply that the drafter loses cannot afford a long trial).
        int minRounds = KeepsContextWhenClosed ? BlockDrafterMinRoundsForClose : MinRoundsForFallback;
        if (plainMsPerToken <= 0 || _roundsThisRequest < minRounds) return false;
        if (KeepsContextWhenClosed)
        {
            // Judged on what ran, not on what the cost model thinks a draft length it never tried would do: a short request stays on the draft lengths that already ran
            // (ExploreUnseenMinRemaining), so the model's "best K" can be a length that is never played, and its optimism kept a losing drafter open for the whole reply.
            return _window.Count >= 2 && _windowTokens > 0 && _windowMs / _windowTokens > plainMsPerToken * (1.0 + FallbackMargin);
        }
        // Optimism only while the window is still filling; afterwards point estimate AND window (see FallbackConfidenceZ).
        var (_, perTok) = _model.OptimisticBestK(_configuredK, _window.Count >= FallbackWindowRounds ? 0 : (KeepsContextWhenClosed ? 0.5 * FallbackZ : FallbackZ));
        if (!(perTok > 0 && perTok > plainMsPerToken * (1.0 + FallbackMargin))) return false;
        // Second opinion from what this request actually measured over its last rounds: after 140 good rounds (45 ms/token against 54 plain) one
        // stalled stretch skewed the model to 71 ms/token and dropped a winning run (#2095). FallbackZ 0 keeps the old, model-only rule.
        return FallbackZ <= 0 || _windowTokens <= 0 || _windowMs / _windowTokens > plainMsPerToken * (1.0 + FallbackMargin);
    }
}
