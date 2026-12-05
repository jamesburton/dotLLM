using System.Diagnostics;
using System.Text;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan;

/// <summary>
/// Diagnostic (#2239 split-gap, #2257): per-submission host and GPU timeline of one qwen4exp forward. Every submission gets a TOP_OF_PIPE
/// timestamp when it opens and a BOTTOM_OF_PIPE one before it is submitted; the host side records when recording of the submission
/// opened, when it closed, when <c>vkQueueSubmit</c> returned and how long the pipelined ring blocked. A spin-synchronised timestamp
/// before the forward maps the GPU clock onto <see cref="Stopwatch"/> ticks. Off by default; nothing is recorded unless
/// <see cref="VulkanQwen4ExpTransformerModel.SplitTraceEnabled"/> is set.
/// <para>
/// <b>Reading the columns.</b> The GPU gap (start of submission k minus end of k-1) uses GPU-clock stamps only, so it does not depend on
/// the clock mapping. It is a <b>lower bound on idle</b>: a submission's TOP_OF_PIPE stamp has no barrier before it, so the stamp can
/// retire before the previous submission's last work has finished (the previous BOTTOM_OF_PIPE stamp is the later of the two). That is
/// why raw gaps can be negative; they are counted, the minimum is reported, and the value is clamped to 0 before it is summed.
/// </para>
/// <para>
/// <b>Host-late and submit-latency cannot be resolved per boundary.</b> They split the gap at the host's submit time, which needs the
/// GPU-to-host clock mapping. That mapping is one spin-synchronised stamp whose window (submit + fence poll) is 0.16-0.4 ms wide, so the
/// stamp is only known to within about half that. The mean gap is ~43 us per boundary, several times smaller than the mapping error: the
/// two columns are therefore an indication in aggregate at best, and any one boundary's split is noise. The midpoint of the window is used
/// (an unbiased estimate; the window's end would bias every mapped GPU time late by up to the whole window).
/// </para>
/// </summary>
internal sealed class Qwen4ExpSplitTrace : IDisposable
{
    internal const int DefaultMaxSubmissions = 1000;

    /// <summary>Test hook: query pools created by traces since process start (0 when tracing was never on).</summary>
    internal static long PoolsCreated;

    private readonly VulkanDevice? _device;
    private readonly nint _pool;
    private readonly int _max;
    private readonly uint _calibQuery;
    private readonly double _nsPerTick;

    private readonly string[] _label;
    private readonly long[] _open, _close, _submitted, _released, _ringWait, _descWrites, _dispatches;
    private int _n;
    private bool _open0;
    private long _calBefore, _calAfter, _forwardStart, _forwardOverflow;
    private long _ringWaitAtOpen, _descAtOpen, _dispAtOpen;

    /// <summary>Accumulated per-boundary-kind rows over every traced forward since the last <see cref="TakeReport"/>.</summary>
    private readonly Dictionary<string, double[]> _agg = new();
    private int _forwards, _overflowForwards;
    private double _wallMs, _gpuBusyMs, _firstStartMs, _calErrMs, _tailMs, _minGapMs;
    private long _negativeGaps, _boundaries, _overflowSubmissions;

    /// <summary>True when the queue family can produce full-width (64-bit) timestamps; otherwise <paramref name="reason"/> says why tracing is refused.</summary>
    internal static bool IsSupported(VulkanDevice device, out string reason)
    {
        uint bits = device.QueueTimestampValidBits;
        if (bits < 64)
        {
            reason = $"split trace refused: the compute queue family reports timestampValidBits = {bits} (< 64); the trace subtracts raw stamps and needs full-width ones.";
            return false;
        }
        if (device.TimestampPeriodNs <= 0)
        {
            reason = "split trace refused: the device reports no usable timestampPeriod.";
            return false;
        }
        reason = "";
        return true;
    }

    public Qwen4ExpSplitTrace(VulkanDevice device, int maxSubmissions = DefaultMaxSubmissions)
        : this(maxSubmissions, device.TimestampPeriodNs)
    {
        if (!IsSupported(device, out string why)) throw new NotSupportedException(why);
        _device = device;
        var qci = new VkQueryPoolCreateInfo { sType = 11, queryType = 2, queryCount = (uint)(2 * maxSubmissions + 1) };
        VulkanApi.vkCreateQueryPool(device.Handle, qci, 0, out _pool).ThrowOnError("vkCreateQueryPool split trace");
        Interlocked.Increment(ref PoolsCreated);
    }

    /// <summary>Device-free instance for the CPU-side math tests: feed host stamps with <see cref="SetHost"/> and GPU stamps to <see cref="Accumulate"/>.</summary>
    internal Qwen4ExpSplitTrace(int maxSubmissions, double nsPerTick)
    {
        if (maxSubmissions < 1) throw new ArgumentOutOfRangeException(nameof(maxSubmissions));
        _max = maxSubmissions;
        _calibQuery = (uint)(2 * maxSubmissions);
        _nsPerTick = nsPerTick;
        _label = new string[maxSubmissions];
        _open = new long[maxSubmissions]; _close = new long[maxSubmissions]; _submitted = new long[maxSubmissions];
        _released = new long[maxSubmissions]; _ringWait = new long[maxSubmissions];
        _descWrites = new long[maxSubmissions]; _dispatches = new long[maxSubmissions];
        _minGapMs = double.PositiveInfinity;
    }

    /// <summary>Submissions recorded in the most recent forward (kept across <see cref="TakeReport"/>).</summary>
    internal int LastForwardSubmissions { get; private set; }

    /// <summary>GPU busy ms summed over the traced forwards since the last <see cref="TakeReport"/>.</summary>
    internal double GpuBusyMs => _gpuBusyMs;

    /// <summary>Submissions that were not traced because a forward exceeded the cap, since the last <see cref="TakeReport"/>.</summary>
    internal long OverflowSubmissions => _overflowSubmissions;

    /// <summary>Boundaries whose raw GPU gap was negative (clamped to 0), since the last <see cref="TakeReport"/>.</summary>
    internal long NegativeGaps => _negativeGaps;

    /// <summary>Smallest raw (unclamped) gap in ms, since the last <see cref="TakeReport"/>; +inf before any boundary.</summary>
    internal double MinRawGapMs => _minGapMs;

    /// <summary>Mapped host ms (from the forward start) of the first GPU stamp, summed over the traced forwards since the last <see cref="TakeReport"/>.</summary>
    internal double FirstStartMs => _firstStartMs;

    /// <summary>Sum of the clamped gaps in ms (every boundary kind), since the last <see cref="TakeReport"/>.</summary>
    internal double GapMs { get { double s = 0; foreach (var a in _agg.Values) s += a[5]; return s; } }

    /// <summary>Call before the forward records anything.</summary>
    public void BeginForward(VulkanDevice.SubmitContext submit)
    {
        var (before, after) = submit.SyncTimestamp(_pool, _calibQuery);
        BeginSynthetic(before, after, Stopwatch.GetTimestamp());
    }

    /// <summary>Starts a forward from an already-measured calibration window (also the device-free test seam).</summary>
    internal void BeginSynthetic(long calBefore, long calAfter, long forwardStart)
    {
        _calBefore = calBefore; _calAfter = calAfter; _forwardStart = forwardStart;
        _n = 0;
        _open0 = true;
        _forwardOverflow = 0;
    }

    /// <summary>A submission's recording just opened on <paramref name="cmd"/>.</summary>
    public void Open(nint cmd, VulkanDevice.SubmitContext submit, string label)
    {
        if (_n >= _max) { _forwardOverflow++; return; }   // counted and reported, never dropped silently
        if (_open0) { VulkanApi.vkCmdResetQueryPool(cmd, _pool, 0, (uint)(2 * _max)); _open0 = false; }
        _label[_n] = label;
        _open[_n] = Stopwatch.GetTimestamp();
        _ringWaitAtOpen = submit.DiagRingWaitTicks;
        _descAtOpen = ProfileCounters.DescriptorWrites;
        _dispAtOpen = ProfileCounters.Dispatches;
        VulkanApi.vkCmdWriteTimestamp(cmd, VkPipelineStageFlags.TopOfPipe, _pool, (uint)(2 * _n));
    }

    /// <summary>The submission recorded on <paramref name="cmd"/> is about to be ended and submitted.</summary>
    public void Close(nint cmd)
    {
        if (_n >= _max) return;
        VulkanApi.vkCmdWriteTimestamp(cmd, VkPipelineStageFlags.BottomOfPipe, _pool, (uint)(2 * _n + 1));
        _close[_n] = Stopwatch.GetTimestamp();
        _descWrites[_n] = ProfileCounters.DescriptorWrites - _descAtOpen;
        _dispatches[_n] = ProfileCounters.Dispatches - _dispAtOpen;
    }

    /// <summary>The submit call (and any ring / fence wait it does) returned.</summary>
    public void Submitted(VulkanDevice.SubmitContext submit)
    {
        if (_n >= _max) return;
        _submitted[_n] = submit.DiagLastSubmitTicks;
        _released[_n] = Stopwatch.GetTimestamp();
        _ringWait[_n] = submit.DiagRingWaitTicks - _ringWaitAtOpen;
        _n++;
    }

    /// <summary>Test seam: records submission <paramref name="k"/>'s host stamps as <see cref="Open"/> / <see cref="Close"/> / <see cref="Submitted"/> would.</summary>
    internal void SetHost(int k, string label, long open, long close, long submitted, long released, long ringWait = 0, long descWrites = 0, long dispatches = 0)
    {
        _label[k] = label; _open[k] = open; _close[k] = close; _submitted[k] = submitted; _released[k] = released;
        _ringWait[k] = ringWait; _descWrites[k] = descWrites; _dispatches[k] = dispatches;
        _n = Math.Max(_n, k + 1);
    }

    /// <summary>Test seam: marks <paramref name="count"/> submissions of the current forward as dropped by the cap.</summary>
    internal void SetOverflow(long count) => _forwardOverflow = count;

    /// <summary>After the final fence of the forward: read the stamps back and accumulate the rows.</summary>
    public unsafe void EndForward()
    {
        long end = Stopwatch.GetTimestamp();
        int n = _n;
        if (n == 0) return;
        var ts = new ulong[2 * n];
        ulong calRaw;
        fixed (ulong* p = ts)
            VulkanApi.vkGetQueryPoolResults(_device!.Handle, _pool, 0, (uint)(2 * n), (nuint)(ts.Length * 8), (nint)p, 8, flags: 0x1 | 0x2).ThrowOnError("split trace results");
        VulkanApi.vkGetQueryPoolResults(_device.Handle, _pool, _calibQuery, 1, 8, (nint)(&calRaw), 8, flags: 0x1 | 0x2).ThrowOnError("split trace calib");
        Accumulate(ts, calRaw, end);
    }

    /// <summary>
    /// The gap / calibration math, separated from the Vulkan read-back so it can be tested with synthetic stamps. <paramref name="ts"/> holds
    /// start/end GPU ticks per submission (2 * n), <paramref name="cal"/> the GPU stamp taken inside the host window
    /// [calBefore, calAfter], <paramref name="end"/> the host tick after the final fence.
    /// </summary>
    internal void Accumulate(ReadOnlySpan<ulong> ts, ulong cal, long end)
    {
        int n = ts.Length / 2;
        if (n == 0) return;
        double tick = 1000.0 / Stopwatch.Frequency, nsPer = _nsPerTick;
        // GPU stamp -> host ms relative to the forward start. The calibration stamp lies somewhere in [_calBefore, _calAfter]: pin it to the
        // MIDPOINT of that window (pinning it to either end biases every mapped GPU time by up to the whole window).
        double calMid = (_calBefore + _calAfter) * 0.5;
        double G(ulong g) => (calMid - _forwardStart) * tick + ((long)g - (long)cal) * nsPer / 1e6;
        double H(long h) => (h - _forwardStart) * tick;

        _forwards++;
        LastForwardSubmissions = n;
        _detail.Clear();
        if (_forwardOverflow > 0) { _overflowSubmissions += _forwardOverflow; _overflowForwards++; }
        _wallMs += H(end);
        _calErrMs += (_calAfter - _calBefore) * tick;
        _firstStartMs += G(ts[0]);
        _tailMs += H(end) - G(ts[2 * n - 1]);
        for (int k = 0; k < n; k++)
        {
            double gs = G(ts[2 * k]), ge = G(ts[2 * k + 1]);
            _gpuBusyMs += ge - gs;
            double rec = H(_close[k]) - H(_open[k]);
            double subCall = H(_submitted[k]) - H(_close[k]);
            double ring = _ringWait[k] * tick;
            double gap = 0, late = 0, lat = 0, hostBetween = 0;
            if (k > 0)
            {
                double prevEnd = G(ts[2 * k - 1]);
                double sub = H(_submitted[k]);
                double rawGap = gs - prevEnd;
                _boundaries++;
                if (rawGap < _minGapMs) _minGapMs = rawGap;
                if (rawGap < 0) _negativeGaps++;
                gap = Math.Max(0, rawGap);                                          // lower bound on idle: clamp, see the type remarks
                late = Math.Min(gap, Math.Max(0, Math.Min(gs, sub) - prevEnd));     // GPU idle before the host had submitted this buffer (not resolvable per boundary)
                lat = gap - late;                                                   // the rest of the gap: submitted, not yet started (not resolvable per boundary)
                hostBetween = H(_open[k]) - H(_released[k - 1]);                    // host time outside any recording (PLE host step, fence wake, downloads)
                _detail.Add((k, _label[k], gs, gap, late, lat, rec, subCall, ring, ge - gs));
            }
            string key = _label[k];
            if (!_agg.TryGetValue(key, out var a)) _agg[key] = a = new double[11];
            a[0] += 1; a[1] += rec; a[2] += subCall; a[3] += ring; a[4] += ge - gs; a[5] += gap; a[6] += late; a[7] += lat; a[8] += hostBetween;
            a[9] += _descWrites[k]; a[10] += _dispatches[k];
        }
    }

    private readonly Dictionary<string, double> _notes = new();
    private readonly List<(int K, string Label, double Start, double Gap, double Late, double Lat, double Rec, double Sub, double Ring, double Busy)> _detail = new();

    /// <summary>Charges host-measured ms to a named host step (reported per forward).</summary>
    public void Note(string name, double ms) => _notes[name] = _notes.GetValueOrDefault(name) + ms;

    /// <summary>Formats and clears the accumulated rows (per forward averages).</summary>
    public string TakeReport()
    {
        if (_forwards == 0) return "split trace: no traced forwards";
        double f = _forwards;
        var sb = new StringBuilder();
        sb.AppendLine($"split trace: {_forwards} forwards, per forward: wall {_wallMs / f:F1} ms, GPU busy {_gpuBusyMs / f:F1} ms, first GPU start at {_firstStartMs / f:F2} ms, " +
                      $"last GPU end -> host return {_tailMs / f:F2} ms, clock-sync window {_calErrMs / f * 1000:F0} us (mapping error bound; the GPU gap does not depend on it, host-late / sub-lat do)");
        if (_overflowSubmissions > 0)
            sb.AppendLine($"   OVERFLOW: {_overflowSubmissions} submissions in {_overflowForwards} forwards were NOT traced (cap {_max} per forward); busy, gaps and tail below cover only the first {_max} of each affected forward");
        sb.AppendLine($"   gap = lower bound on idle (TOP_OF_PIPE stamp has no barrier before it): {_negativeGaps} of {_boundaries} boundaries had a negative raw gap, min {(double.IsPositiveInfinity(_minGapMs) ? 0 : _minGapMs):F4} ms; clamped to 0");
        sb.AppendLine("   opened-by      subs  rec(host) submitcall ringwait  GPUbusy  GPUgap  host-late  sub-lat  host-between  descW  disp   (ms per forward; per-sub = /subs; host-late + sub-lat are not resolvable per boundary)");
        foreach (var (k, a) in _agg.OrderByDescending(x => x.Value[5]))
            sb.AppendLine($"   {k,-12} {a[0] / f,6:F0} {a[1] / f,9:F2} {a[2] / f,9:F2} {a[3] / f,8:F2} {a[4] / f,8:F2} {a[5] / f,7:F2} {a[6] / f,9:F2} {a[7] / f,8:F2} {a[8] / f,12:F2} {a[9] / f,6:F0} {a[10] / f,5:F0}");
        sb.AppendLine("   last forward, 12 largest gaps: k label start gap late sublat rec(k) submitcall(k) ringwait(k) busy(k) [ms]");
        foreach (var d in _detail.OrderByDescending(x => x.Gap).Take(12))
            sb.AppendLine($"     {d.K,3} {d.Label,-8} {d.Start,8:F2} {d.Gap,6:F2} {d.Late,6:F2} {d.Lat,6:F2} {d.Rec,6:F2} {d.Sub,6:F2} {d.Ring,6:F2} {d.Busy,6:F2}");
        foreach (var (k, v) in _notes) sb.AppendLine($"   host step {k,-20} {v / f,8:F2} ms");
        _notes.Clear();
        _agg.Clear(); _forwards = _overflowForwards = 0; _wallMs = _gpuBusyMs = _firstStartMs = _calErrMs = _tailMs = 0;
        _negativeGaps = _boundaries = _overflowSubmissions = 0; _minGapMs = double.PositiveInfinity;
        return sb.ToString();
    }

    public void Dispose() { if (_pool != 0 && _device is not null) VulkanApi.vkDestroyQueryPool(_device.Handle, _pool, 0); }
}
