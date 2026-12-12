namespace DotLLM.Cuda;

/// <summary>How the GPU/CPU expert split of a CPU-expert layer gets its costs (#2270).</summary>
internal enum MoeSplitMode
{
    /// <summary>Measured costs, updated for the life of the process (link probe at ring build, CPU ms per assignment as an EMA of every leg). Fastest; the split follows timing, so logits can differ run to run.</summary>
    Adaptive,
    /// <summary>Measured like <see cref="Adaptive"/> until the first <see cref="MoeSplitCostModel.CalibrationObservations"/> prefill-sized CPU legs have been seen, then frozen: after that the split is a pure function of the routing within the process.</summary>
    Frozen,
    /// <summary>Constants only: the split is a pure function of the routing, bit-identical within and across processes.</summary>
    Fixed,
}

/// <summary>
/// The cost model behind the GPU/CPU expert split of a CPU-expert layer (<see cref="CudaMoeExpertStream.PlanSplit(System.ReadOnlySpan{int}, int)"/>): link time per streamed expert and CPU time per routed assignment.
/// <para>
/// The GPU and CPU expert arithmetic differ (the CPU kernels quantize activations to Q8_K), so an expert that changes leg changes its output digits, and the quantized model digitises that into different greedy
/// text. A split chosen from wall-clock measurements therefore makes the same input give different logits from run to run. <see cref="MoeSplitMode.Adaptive"/> (default, fastest) accepts that;
/// <see cref="MoeSplitMode.Frozen"/> measures during the first prefill and then stops; <see cref="MoeSplitMode.Fixed"/> never measures. Select with <c>DOTLLM_CUDA_MOE_SPLIT=adaptive|frozen|fixed</c>.
/// The measured values are always recorded for the log.
/// </para>
/// </summary>
internal sealed class MoeSplitCostModel
{
    /// <summary>Prior CPU time per routed assignment (ms).</summary>
    internal const double PriorCpuMsPerAssignment = 0.15;

    /// <summary>Prior link rate (bytes per ms; 2.2 GB/s, the Thunderbolt eGPU's gen3 x4 measured in #2292 step 0 at 2.26).</summary>
    internal const double PriorLinkBytesPerMs = 2.2e6;

    /// <summary>Frozen mode: a CPU leg counts toward calibration only with at least this many routed assignments (prefill-sized; decode legs are too small and too noisy).</summary>
    internal const int CalibrationMinAssignments = 32;

    /// <summary>Frozen mode: calibrating legs seen before the costs freeze.</summary>
    internal const int CalibrationObservations = 8;

    private double _cpuMsPerAssignment = PriorCpuMsPerAssignment;
    private double _linkBytesPerMs = PriorLinkBytesPerMs;
    private int _calibrated;

    /// <summary>The mode.</summary>
    internal MoeSplitMode Mode { get; }

    /// <summary>True when the split follows measurements for the whole process (<c>adaptive</c>).</summary>
    internal bool Adaptive => Mode == MoeSplitMode.Adaptive;

    /// <summary>Frozen mode only: true once calibration is complete and the costs no longer move.</summary>
    internal bool Frozen => Mode == MoeSplitMode.Frozen && _calibrated >= CalibrationObservations;

    /// <summary>Process default from <c>DOTLLM_CUDA_MOE_SPLIT</c>: adaptive unless it says <c>frozen</c> or <c>fixed</c>.</summary>
    internal static MoeSplitMode ModeByDefault { get; set; } = Parse(Environment.GetEnvironmentVariable("DOTLLM_CUDA_MOE_SPLIT"));

    /// <summary>Parses the env value (null / unknown = adaptive).</summary>
    internal static MoeSplitMode Parse(string? v) =>
        string.Equals(v, "fixed", StringComparison.OrdinalIgnoreCase) ? MoeSplitMode.Fixed
        : string.Equals(v, "frozen", StringComparison.OrdinalIgnoreCase) ? MoeSplitMode.Frozen
        : MoeSplitMode.Adaptive;

    /// <summary>Last probed link rate (bytes per ms), 0 before a probe; logged.</summary>
    internal double MeasuredLinkBytesPerMs { get; private set; }

    /// <summary>Last observed CPU ms per assignment (EMA), 0 before an observation; logged.</summary>
    internal double MeasuredCpuMsPerAssignment { get; private set; }

    /// <summary>A model in <paramref name="mode"/>.</summary>
    internal MoeSplitCostModel(MoeSplitMode mode) => Mode = mode;

    /// <summary>CPU time per routed assignment the split plans with (ms).</summary>
    internal double CpuMsPerAssignment => Mode == MoeSplitMode.Fixed ? PriorCpuMsPerAssignment : _cpuMsPerAssignment;

    /// <summary>Link rate the split plans with (bytes per ms).</summary>
    internal double LinkBytesPerMs => Mode == MoeSplitMode.Fixed ? PriorLinkBytesPerMs : _linkBytesPerMs;

    /// <summary>Records a link probe (the ring build probes once; a frozen model keeps the first probe's last value).</summary>
    internal void ObserveLink(double bytesPerMs)
    {
        MeasuredLinkBytesPerMs = bytesPerMs;
        if (!Frozen) _linkBytesPerMs = bytesPerMs;
    }

    /// <summary>Records a CPU leg run (<paramref name="ms"/> for <paramref name="assignments"/> routed assignments).</summary>
    internal void ObserveCpu(double ms, int assignments)
    {
        if (assignments <= 0) return;
        double per = ms / assignments;
        MeasuredCpuMsPerAssignment = MeasuredCpuMsPerAssignment == 0 ? per : 0.7 * MeasuredCpuMsPerAssignment + 0.3 * per;
        if (Frozen) return;
        if (Mode == MoeSplitMode.Frozen)
        {
            if (assignments < CalibrationMinAssignments) return;   // too small to calibrate on: keep the prior until a prefill-sized leg arrives
            // First calibrating leg replaces the prior outright (it is a guess, not a measurement); later ones average in.
            _cpuMsPerAssignment = _calibrated == 0 ? per : 0.7 * _cpuMsPerAssignment + 0.3 * per;
            _calibrated++;
            return;
        }
        _cpuMsPerAssignment = 0.7 * _cpuMsPerAssignment + 0.3 * per;
    }
}
