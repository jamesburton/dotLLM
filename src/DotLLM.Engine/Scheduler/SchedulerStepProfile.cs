using System.Diagnostics;
using System.Text;

namespace DotLLM.Engine.Scheduler;

/// <summary>
/// Opt-in (<c>DOTLLM_SCHED_PROFILE=1</c>) per-step breakdown of the scheduler run loop (#2575): where the wall time between batched forwards goes,
/// and the distribution of decode batch sizes actually formed. Off = one static-readonly bool test per site, no allocation. The scheduler thread is
/// the only writer; <see cref="Report"/> is called by that thread when the drain loop goes idle.
/// </summary>
internal static class SchedulerStepProfile
{
    // DOTLLM_SCHED_PROFILE: 1 prints, each time the scheduler run loop goes idle, the per-step breakdown (wall, gap between steps, admit + prefill, decode forward, post-forward sampling / commit) and the decode batch sizes formed (#2575). Off by default.
    /// <summary>True when <c>DOTLLM_SCHED_PROFILE=1</c>.</summary>
    internal static readonly bool Enabled = Environment.GetEnvironmentVariable("DOTLLM_SCHED_PROFILE") == "1";

    private static long _steps, _wall, _gap, _sweepAdmitPrefill, _decodePhase, _forward, _post, _sampler, _gumbelSteps;
    private static long _prefillPhaseSteps, _prefillPhaseMax;
    private static readonly long[] Hist = new long[65];
    private static long _prevEnd;

    /// <summary>Current timestamp, or 0 when profiling is off.</summary>
    internal static long Now() => Enabled ? Stopwatch.GetTimestamp() : 0;

    /// <summary>Records one <c>Step()</c> call bounded by <paramref name="t0"/>/<paramref name="t1"/>; the gap is the time since the previous step ended.</summary>
    internal static void StepDone(long t0, long t1)
    {
        if (!Enabled) return;
        _steps++;
        _wall += t1 - t0;
        if (_prevEnd != 0) _gap += t0 - _prevEnd;
        _prevEnd = t1;
    }

    /// <summary>Adds the admit + prefill phase time of one step.</summary>
    internal static void AddPrefillPhase(long ticks)
    {
        if (!Enabled) return;
        _sweepAdmitPrefill += ticks;
        if (ticks > _prefillPhaseMax) _prefillPhaseMax = ticks;
        if (ticks > Stopwatch.Frequency / 200) _prefillPhaseSteps++;   // a step whose admit/prefill phase took more than 5 ms
    }

    /// <summary>Adds one decode phase: its total time, forward time, and post-forward (sample, commit, emit) time.</summary>
    internal static void AddDecode(long phase, long forward, long post, int rows, bool gumbel)
    {
        if (!Enabled) return;
        _decodePhase += phase;
        _forward += forward;
        _post += post;
        if (gumbel) _gumbelSteps++;
        Hist[Math.Min(rows, 64)]++;
    }

    /// <summary>Adds host sampling time (logits path).</summary>
    internal static void AddSampler(long ticks) { if (Enabled) _sampler += ticks; }

    /// <summary>Called when the run loop drains to idle: prints and resets the counters if any step ran.</summary>
    internal static void Report()
    {
        if (!Enabled || _steps == 0) return;
        double ms = 1000.0 / Stopwatch.Frequency;
        double n = _steps;
        var sb = new StringBuilder();
        sb.Append($"[dotllm sched-profile] steps {_steps}  per step ms: wall {_wall * ms / n:F2}  gap-between-steps {_gap * ms / n:F3}  admit+prefill {_sweepAdmitPrefill * ms / n:F2}  decode {_decodePhase * ms / n:F2} " +
                  $"(forward {_forward * ms / n:F2}, post {_post * ms / n:F2}, of which host sampling {_sampler * ms / n:F3})  device-gumbel steps {_gumbelSteps}  " +
                  $"prefill steps >5ms {_prefillPhaseSteps} (max {_prefillPhaseMax * ms:F0} ms)  batch sizes:");
        for (int i = 0; i < Hist.Length; i++) if (Hist[i] > 0) sb.Append($" {i}x{Hist[i]}");
        Console.Error.WriteLine(sb.ToString());
        _steps = _wall = _gap = _sweepAdmitPrefill = _decodePhase = _forward = _post = _sampler = _gumbelSteps = _prefillPhaseSteps = _prefillPhaseMax = 0;
        Array.Clear(Hist);
        _prevEnd = 0;
    }
}
