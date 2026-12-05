using System.Diagnostics;
using System.Text;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan;

/// <summary>
/// Diagnostic (#2239 split-gap): per-submission host and GPU timeline of one qwen4exp forward. Every submission gets a TOP_OF_PIPE
/// timestamp when it opens and a BOTTOM_OF_PIPE one before it is submitted; the host side records when recording of the submission
/// opened, when it closed, when <c>vkQueueSubmit</c> returned and how long the pipelined ring blocked. A spin-synchronised timestamp
/// before the forward maps the GPU clock onto <see cref="Stopwatch"/> ticks, so each GPU idle gap can be split into "the host had not
/// submitted the next buffer yet" (host-bound) and "submitted, but the GPU had not started it" (submission latency).
/// Off by default; nothing is recorded unless <see cref="VulkanQwen4ExpTransformerModel.SplitTraceEnabled"/> is set.
/// </summary>
internal sealed class Qwen4ExpSplitTrace : IDisposable
{
    private const int MaxSubmissions = 1000;
    private readonly VulkanDevice _device;
    private readonly nint _pool;
    private readonly uint _calibQuery = 2 * MaxSubmissions;

    private readonly string[] _label = new string[MaxSubmissions];
    private readonly long[] _open = new long[MaxSubmissions], _close = new long[MaxSubmissions], _submitted = new long[MaxSubmissions],
                            _released = new long[MaxSubmissions], _ringWait = new long[MaxSubmissions];
    private readonly long[] _descWrites = new long[MaxSubmissions], _dispatches = new long[MaxSubmissions];
    private int _n;
    private bool _open0;
    private long _calBefore, _calAfter, _forwardStart;
    private long _ringWaitAtOpen, _descAtOpen, _dispAtOpen;

    /// <summary>Accumulated per-boundary-kind rows over every traced forward since the last <see cref="TakeReport"/>.</summary>
    private readonly Dictionary<string, double[]> _agg = new();
    private int _forwards;
    private double _wallMs, _gpuBusyMs, _firstStartMs, _calErrMs, _tailMs;

    public Qwen4ExpSplitTrace(VulkanDevice device)
    {
        _device = device;
        var qci = new VkQueryPoolCreateInfo { sType = 11, queryType = 2, queryCount = (uint)(2 * MaxSubmissions + 1) };
        VulkanApi.vkCreateQueryPool(device.Handle, qci, 0, out _pool).ThrowOnError("vkCreateQueryPool split trace");
    }

    /// <summary>Call before the forward records anything.</summary>
    public void BeginForward(VulkanDevice.SubmitContext submit)
    {
        (_calBefore, _calAfter) = submit.SyncTimestamp(_pool, _calibQuery);
        _n = 0;
        _open0 = true;
        _forwardStart = Stopwatch.GetTimestamp();
    }

    /// <summary>A submission's recording just opened on <paramref name="cmd"/>.</summary>
    public void Open(nint cmd, VulkanDevice.SubmitContext submit, string label)
    {
        if (_n >= MaxSubmissions) return;
        if (_open0) { VulkanApi.vkCmdResetQueryPool(cmd, _pool, 0, 2 * MaxSubmissions); _open0 = false; }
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
        if (_n >= MaxSubmissions) return;
        VulkanApi.vkCmdWriteTimestamp(cmd, VkPipelineStageFlags.BottomOfPipe, _pool, (uint)(2 * _n + 1));
        _close[_n] = Stopwatch.GetTimestamp();
        _descWrites[_n] = ProfileCounters.DescriptorWrites - _descAtOpen;
        _dispatches[_n] = ProfileCounters.Dispatches - _dispAtOpen;
    }

    /// <summary>The submit call (and any ring / fence wait it does) returned.</summary>
    public void Submitted(VulkanDevice.SubmitContext submit)
    {
        if (_n >= MaxSubmissions) return;
        _submitted[_n] = submit.DiagLastSubmitTicks;
        _released[_n] = Stopwatch.GetTimestamp();
        _ringWait[_n] = submit.DiagRingWaitTicks - _ringWaitAtOpen;
        _n++;
    }

    /// <summary>After the final fence of the forward: read the stamps back and accumulate the rows.</summary>
    public unsafe void EndForward()
    {
        long end = Stopwatch.GetTimestamp();
        int n = _n;
        if (n == 0) return;
        var ts = new ulong[2 * n];
        ulong calRaw;
        fixed (ulong* p = ts)
            VulkanApi.vkGetQueryPoolResults(_device.Handle, _pool, 0, (uint)(2 * n), (nuint)(ts.Length * 8), (nint)p, 8, flags: 0x1 | 0x2).ThrowOnError("split trace results");
        VulkanApi.vkGetQueryPoolResults(_device.Handle, _pool, _calibQuery, 1, 8, (nint)(&calRaw), 8, flags: 0x1 | 0x2).ThrowOnError("split trace calib");
        ulong cal = calRaw;
        double tick = 1000.0 / Stopwatch.Frequency, nsPer = _device.TimestampPeriodNs;
        // GPU stamp -> host ms relative to the forward start. The calibration stamp lies in [_calBefore, _calAfter]; take the upper bound.
        double G(ulong g) => (_calAfter - _forwardStart) * tick + ((long)g - (long)cal) * nsPer / 1e6;
        double H(long h) => (h - _forwardStart) * tick;

        _forwards++;
        _detail.Clear();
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
                gap = gs - prevEnd;
                late = Math.Max(0, Math.Min(gs, sub) - prevEnd);   // GPU idle before the host had submitted this buffer
                lat = gap - late;                                   // the rest of the gap: submitted, not yet started
                hostBetween = H(_open[k]) - H(_released[k - 1]);    // host time outside any recording (PLE host step, fence wake, downloads)
            }
            if (k > 0) _detail.Add((k, _label[k], gs, gap, late, lat, rec, subCall, ring, ge - gs));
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
                      $"last GPU end -> host return {_tailMs / f:F2} ms, clock-sync window {_calErrMs / f * 1000:F0} us (mapping error bound)");
        sb.AppendLine("   opened-by      subs  rec(host) submitcall ringwait  GPUbusy  GPUgap  host-late  sub-lat  host-between  descW  disp   (ms per forward; per-sub = /subs)");
        foreach (var (k, a) in _agg.OrderByDescending(x => x.Value[5]))
            sb.AppendLine($"   {k,-12} {a[0] / f,6:F0} {a[1] / f,9:F2} {a[2] / f,9:F2} {a[3] / f,8:F2} {a[4] / f,8:F2} {a[5] / f,7:F2} {a[6] / f,9:F2} {a[7] / f,8:F2} {a[8] / f,12:F2} {a[9] / f,6:F0} {a[10] / f,5:F0}");
        sb.AppendLine("   last forward, 12 largest gaps: k label start gap late sublat rec(k) submitcall(k) ringwait(k) busy(k) [ms]");
        foreach (var d in _detail.OrderByDescending(x => x.Gap).Take(12))
            sb.AppendLine($"     {d.K,3} {d.Label,-8} {d.Start,8:F2} {d.Gap,6:F2} {d.Late,6:F2} {d.Lat,6:F2} {d.Rec,6:F2} {d.Sub,6:F2} {d.Ring,6:F2} {d.Busy,6:F2}");
        foreach (var (k, v) in _notes) sb.AppendLine($"   host step {k,-20} {v / f,8:F2} ms");
        _notes.Clear();
        _agg.Clear(); _forwards = 0; _wallMs = _gpuBusyMs = _firstStartMs = _calErrMs = _tailMs = 0;
        return sb.ToString();
    }

    public void Dispose() { if (_pool != 0) VulkanApi.vkDestroyQueryPool(_device.Handle, _pool, 0); }
}
