using System.Globalization;

namespace DotLLM.Vulkan;

/// <summary>How the Inkling 2 / Neutrino-2 Vulkan host splits one chunk's command buffer (issue #2541).</summary>
internal enum Inkling2SubmitSplitMode
{
    /// <summary>One submission per chunk (the behaviour before #2541; the default on integrated / UMA devices).</summary>
    Off,

    /// <summary>Split at layer-visit boundaries so the estimated GPU time of each submission stays within the budget (the default on discrete devices).</summary>
    Budget,

    /// <summary>Split after a fixed number of layer visits (diagnostic: separates submit duration from a kernel fault).</summary>
    FixedVisits,
}

/// <summary>
/// Submission-split policy of the Inkling 2 / Neutrino-2 Vulkan host (issue #2541). The host used to record a whole prefill chunk (48 layer
/// visits over up to 128 rows, then the LM head) as one command buffer; on the RTX 3060 that is 3-6 s, past the 1.5-2.3 s at which that card
/// loses the device on a single submission (#1760 / #1761). This class decides after how many layer visits the host submits, and how many
/// LM-head rows go into one submission. Only submission boundaries move: the dispatch sequence, and so every result, is unchanged.
/// </summary>
/// <remarks>
/// <para>
/// <b>Cost model.</b> A layer visit costs <c>a + b x rows</c>: a fixed part (48 visits of a one-row decode step still take ~70 ms) and a part
/// proportional to the rows. Both are fitted from measured submit times by <see cref="VulkanPrefillSubmitBudget"/>, whose "dense" regressor
/// carries the row-proportional work (in nominal GFLOPs, <see cref="NominalGflopsPerRowVisit"/> per row and visit, plus the LM head's
/// <c>2 x vocab x hidden</c> per row) and whose "attention" regressor carries one unit per visit. A kind of work not observed yet stays at
/// its slow prior, so a model that has only decoded still splits its first long chunk conservatively.
/// </para>
/// <para>
/// <b>Priors.</b> 8e-3 s per nominal GFLOP (184 ms per 128-row visit; the 3060 is estimated at 65-125 ms, Strix measures ~63 ms on
/// Neutrino-2) and 4 ms per visit. The cold first submission of a 128-row chunk therefore holds 5 visits.
/// </para>
/// </remarks>
internal sealed class VulkanInkling2SubmitSplit
{
    /// <summary>Environment variable that selects the mode.</summary>
    internal const string EnvName = "DOTLLM_INKLING2_VK_SUBMIT_SPLIT";

    /// <summary>Nominal row-proportional work of one layer visit, GFLOPs per row (about 0.55 T weight-products per 48 visits x 128 rows). Only its ratio to the prior matters: the rate is fitted.</summary>
    internal const double NominalGflopsPerRowVisit = 0.18;

    /// <summary>Prior for the row-proportional rate, seconds per nominal GFLOP.</summary>
    internal const double PriorSecondsPerGflop = 8e-3;

    /// <summary>LM-head rows per submission are a multiple of this, so every kernel's column block (4, 8 or 16 columns) starts where it does in the unsplit dispatch.</summary>
    internal const int HeadRowQuantum = 16;

    private readonly VulkanPrefillSubmitBudget _budget;

    /// <summary>Creates a policy.</summary>
    /// <param name="mode">Split mode.</param>
    /// <param name="fixedVisits">Visits per submission for <see cref="Inkling2SubmitSplitMode.FixedVisits"/> (at least 1).</param>
    /// <param name="budgetSeconds">Target GPU time per submission for <see cref="Inkling2SubmitSplitMode.Budget"/>.</param>
    public VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode mode, int fixedVisits = 0, double budgetSeconds = VulkanPrefillSubmitBudget.DefaultBudgetSeconds)
    {
        if (mode == Inkling2SubmitSplitMode.FixedVisits) ArgumentOutOfRangeException.ThrowIfLessThan(fixedVisits, 1);
        Mode = mode;
        FixedVisits = fixedVisits;
        _budget = new VulkanPrefillSubmitBudget(budgetSeconds, PriorSecondsPerGflop);
    }

    /// <summary>The split mode.</summary>
    public Inkling2SubmitSplitMode Mode { get; }

    /// <summary>Visits per submission in <see cref="Inkling2SubmitSplitMode.FixedVisits"/> mode.</summary>
    public int FixedVisits { get; }

    /// <summary>Target GPU time per submission, seconds.</summary>
    public double BudgetSeconds => _budget.BudgetSeconds;

    /// <summary>Longest observed submission, seconds (diagnostics).</summary>
    public double LongestObservedSeconds => _budget.LongestObservedSeconds;

    /// <summary>Submissions observed.</summary>
    public int Observations => _budget.Observations;

    /// <summary>
    /// The policy for a device. <c>DOTLLM_INKLING2_VK_SUBMIT_SPLIT</c> selects how the Inkling 2 / Neutrino-2 Vulkan host splits a prefill
    /// chunk into submissions: <c>auto</c> (default: <c>budget</c> on a discrete GPU, <c>off</c> on an integrated one), <c>off</c> / <c>0</c>
    /// (one submission per chunk), <c>budget</c> / <c>on</c> (split by measured GPU time against <c>DOTLLM_VK_SUBMIT_BUDGET_MS</c>, default
    /// 1000 ms, on any device), or a positive integer (submit after that many layer visits; diagnostic). Results are identical in every mode.
    /// </summary>
    /// <param name="value">Raw value of <c>DOTLLM_INKLING2_VK_SUBMIT_SPLIT</c>, or null.</param>
    /// <param name="discreteGpu">True when the device is a discrete GPU (subject to the per-submission watchdog, #1760).</param>
    /// <param name="budgetEnvMs">Raw value of <c>DOTLLM_VK_SUBMIT_BUDGET_MS</c>, or null.</param>
    /// <returns>The policy.</returns>
    public static VulkanInkling2SubmitSplit Resolve(string? value, bool discreteGpu, string? budgetEnvMs)
        => Resolve(value, discreteGpu, double.TryParse(budgetEnvMs, NumberStyles.Float, CultureInfo.InvariantCulture, out double ms) && ms > 0
            ? ms / 1000
            : VulkanPrefillSubmitBudget.DefaultBudgetSeconds);

    /// <summary><see cref="Resolve(string?, bool, string?)"/> with the budget already in seconds.</summary>
    /// <param name="value">Raw value of the mode switch, or null.</param>
    /// <param name="discreteGpu">True when the device is a discrete GPU.</param>
    /// <param name="budget">Target GPU time per submission, seconds.</param>
    /// <returns>The policy.</returns>
    public static VulkanInkling2SubmitSplit Resolve(string? value, bool discreteGpu, double budget)
    {
        string v = (value ?? string.Empty).Trim().ToLowerInvariant();
        switch (v)
        {
            case "" or "auto":
                return new VulkanInkling2SubmitSplit(discreteGpu ? Inkling2SubmitSplitMode.Budget : Inkling2SubmitSplitMode.Off, 0, budget);
            case "off" or "0":
                return new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Off, 0, budget);
            case "budget" or "on":
                return new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.Budget, 0, budget);
        }
        if (int.TryParse(v, NumberStyles.None, CultureInfo.InvariantCulture, out int k) && k >= 1)
            return new VulkanInkling2SubmitSplit(Inkling2SubmitSplitMode.FixedVisits, k, budget);
        throw new ArgumentException($"{EnvName}='{value}': expected auto, off, budget or a positive number of layer visits.");
    }

    /// <summary>
    /// <c>DOTLLM_INKLING2_VK_SUBMIT_SPLIT</c>=auto|off|budget|N: how the Inkling 2 / Neutrino-2 Vulkan host splits a prefill chunk into
    /// submissions (#2541). auto (default) = budget on a discrete GPU, off on an integrated one; budget = by measured GPU time against
    /// <c>DOTLLM_VK_SUBMIT_BUDGET_MS</c>; N = every N layer visits (diagnostic). Results are identical in every mode (<see cref="Resolve(string?, bool, string?)"/>).
    /// </summary>
    /// <param name="discreteGpu">True when the device is a discrete GPU.</param>
    /// <returns>The policy.</returns>
    public static VulkanInkling2SubmitSplit FromEnvironment(bool discreteGpu)
        => Resolve(Environment.GetEnvironmentVariable("DOTLLM_INKLING2_VK_SUBMIT_SPLIT"), discreteGpu, VulkanPrefillSubmitBudget.FromEnvironment().BudgetSeconds);

    /// <summary>Nominal GFLOPs of one LM-head row.</summary>
    /// <param name="vocab">Vocabulary size.</param>
    /// <param name="hidden">Hidden size.</param>
    /// <returns>GFLOPs per row.</returns>
    public static double HeadGflopsPerRow(int vocab, int hidden) => 2.0 * vocab * hidden / 1e9;

    /// <summary>Estimated seconds of <paramref name="visits"/> layer visits over <paramref name="rows"/> rows plus <paramref name="headGflops"/> of LM head.</summary>
    /// <param name="visits">Layer visits.</param>
    /// <param name="rows">Rows in the chunk.</param>
    /// <param name="headGflops">LM-head work (0 when none).</param>
    /// <returns>Seconds.</returns>
    public double EstimateSeconds(int visits, int rows, double headGflops = 0)
        => _budget.EstimateSeconds(((double)visits * rows * NominalGflopsPerRowVisit) + headGflops, visits);

    /// <summary>
    /// Layer visits the next submission of a <paramref name="rows"/>-row chunk may hold: <see cref="int.MaxValue"/> when the mode is off, the
    /// fixed count, or the most visits whose estimate fits the budget (at least 1).
    /// </summary>
    /// <param name="rows">Rows in the chunk.</param>
    /// <returns>Visits (1 or more).</returns>
    public int VisitsPerSubmission(int rows)
    {
        switch (Mode)
        {
            case Inkling2SubmitSplitMode.Off: return int.MaxValue;
            case Inkling2SubmitSplitMode.FixedVisits: return FixedVisits;
        }
        double one = EstimateSeconds(1, Math.Max(1, rows));
        double n = Math.Floor(BudgetSeconds / one);
        return n >= int.MaxValue ? int.MaxValue : Math.Max(1, (int)n);
    }

    /// <summary>
    /// True when the submission that already holds <paramref name="pendingVisits"/> visits must be submitted before the LM head of
    /// <paramref name="headRows"/> rows is recorded (budget mode only): together they would exceed the budget.
    /// </summary>
    /// <param name="pendingVisits">Visits recorded and not yet submitted.</param>
    /// <param name="rows">Rows in the chunk.</param>
    /// <param name="headRows">Rows the head computes.</param>
    /// <param name="headGflopsPerRow">LM-head work per row.</param>
    /// <returns>True to submit first.</returns>
    public bool SubmitBeforeHead(int pendingVisits, int rows, int headRows, double headGflopsPerRow)
        => Mode == Inkling2SubmitSplitMode.Budget && pendingVisits > 0 && headRows > 0
           && EstimateSeconds(pendingVisits, Math.Max(1, rows), Math.Min(headRows, HeadRowQuantum) * headGflopsPerRow) > BudgetSeconds;

    /// <summary>
    /// LM-head rows per submission: <paramref name="headRows"/> when the whole head fits the budget (or the mode is not
    /// <see cref="Inkling2SubmitSplitMode.Budget"/>), else the largest multiple of <see cref="HeadRowQuantum"/> that fits (at least one quantum).
    /// </summary>
    /// <param name="headRows">Rows the head computes.</param>
    /// <param name="headGflopsPerRow">LM-head work per row.</param>
    /// <returns>Rows per submission (1 .. <paramref name="headRows"/>).</returns>
    public int HeadRowsPerSubmission(int headRows, double headGflopsPerRow)
    {
        if (Mode != Inkling2SubmitSplitMode.Budget || headRows <= HeadRowQuantum) return headRows;
        double perRow = _budget.EstimateSeconds(headGflopsPerRow, 0);
        if (headRows * perRow <= BudgetSeconds) return headRows;
        long fit = (long)Math.Floor(BudgetSeconds / perRow) / HeadRowQuantum * HeadRowQuantum;
        return (int)Math.Clamp(fit, HeadRowQuantum, headRows);
    }

    /// <summary>
    /// Rows of the LM-head group that starts at row <paramref name="row0"/> for a group size of <paramref name="group"/>: the group, or the
    /// rest; a one-row tail is folded into this group, because a one-row head selects a different kernel variant than a multi-row one.
    /// </summary>
    /// <param name="headRows">Rows the head computes.</param>
    /// <param name="row0">First row of the group.</param>
    /// <param name="group">Rows per submission.</param>
    /// <returns>Rows in this group.</returns>
    public static int HeadGroupRows(int headRows, int row0, int group)
    {
        int n = Math.Min(Math.Max(1, group), headRows - row0);
        return headRows - row0 - n == 1 ? n + 1 : n;
    }

    /// <summary>Feeds back one submission's measured wall time. Ignored when the mode is off or the submission held no work.</summary>
    /// <param name="visits">Layer visits the submission held.</param>
    /// <param name="rows">Rows in the chunk.</param>
    /// <param name="headGflops">LM-head work the submission held.</param>
    /// <param name="seconds">Measured wall time.</param>
    public void Observe(int visits, int rows, double headGflops, double seconds)
    {
        if (Mode == Inkling2SubmitSplitMode.Off) return;
        _budget.Observe(((double)visits * Math.Max(1, rows) * NominalGflopsPerRowVisit) + headGflops, visits, seconds);
    }
}
