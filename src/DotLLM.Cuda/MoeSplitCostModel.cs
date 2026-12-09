namespace DotLLM.Cuda;

/// <summary>
/// The cost model behind the GPU/CPU expert split of a CPU-expert layer (<see cref="CudaMoeExpertStream.PlanSplit(System.ReadOnlySpan{int}, int)"/>): link time per streamed expert and CPU time per routed assignment.
/// <para>
/// <b>Fixed by default (#2270).</b> The GPU and CPU expert arithmetic differ (the CPU kernels quantize activations to Q8_K), so an expert that changes leg changes its output digits, and the quantized model
/// digitises that into different greedy text. A split chosen from wall-clock measurements therefore makes the same input give different logits from run to run. The default model uses only constants, so the
/// split is a pure function of the routing counts, the bank sizes and the ring: bit-identical logits in one process and across processes. <c>DOTLLM_CUDA_MOE_SPLIT=adaptive</c> restores the measured model
/// (link rate probed when the ring is built, CPU ms per assignment as an EMA of observed legs) for throughput experiments; the measured values are always recorded for the log.
/// </para>
/// </summary>
internal sealed class MoeSplitCostModel
{
    /// <summary>Prior CPU time per routed assignment (ms).</summary>
    internal const double PriorCpuMsPerAssignment = 0.15;

    /// <summary>Prior link rate (bytes per ms; 2.2 GB/s, the Thunderbolt eGPU's gen3 x4 measured in #2292 step 0 at 2.26).</summary>
    internal const double PriorLinkBytesPerMs = 2.2e6;

    private double _cpuMsPerAssignment = PriorCpuMsPerAssignment;
    private double _linkBytesPerMs = PriorLinkBytesPerMs;

    /// <summary>True when the split follows measurements (<c>DOTLLM_CUDA_MOE_SPLIT=adaptive</c>).</summary>
    internal bool Adaptive { get; }

    /// <summary>Process default: <see langword="false"/> unless <c>DOTLLM_CUDA_MOE_SPLIT=adaptive</c>.</summary>
    internal static bool AdaptiveByDefault { get; set; } = string.Equals(Environment.GetEnvironmentVariable("DOTLLM_CUDA_MOE_SPLIT"), "adaptive", StringComparison.OrdinalIgnoreCase);

    /// <summary>Last probed link rate (bytes per ms), 0 before a probe; logged, and used only when <see cref="Adaptive"/>.</summary>
    internal double MeasuredLinkBytesPerMs { get; private set; }

    /// <summary>Last observed CPU ms per assignment (EMA), 0 before an observation; logged, and used only when <see cref="Adaptive"/>.</summary>
    internal double MeasuredCpuMsPerAssignment { get; private set; }

    /// <summary>A model that follows measurements iff <paramref name="adaptive"/>.</summary>
    internal MoeSplitCostModel(bool adaptive) => Adaptive = adaptive;

    /// <summary>CPU time per routed assignment the split plans with (ms).</summary>
    internal double CpuMsPerAssignment => Adaptive ? _cpuMsPerAssignment : PriorCpuMsPerAssignment;

    /// <summary>Link rate the split plans with (bytes per ms).</summary>
    internal double LinkBytesPerMs => Adaptive ? _linkBytesPerMs : PriorLinkBytesPerMs;

    /// <summary>Records a link probe.</summary>
    internal void ObserveLink(double bytesPerMs) { MeasuredLinkBytesPerMs = bytesPerMs; _linkBytesPerMs = bytesPerMs; }

    /// <summary>Records a CPU leg run (<paramref name="ms"/> for <paramref name="assignments"/> routed assignments).</summary>
    internal void ObserveCpu(double ms, int assignments)
    {
        if (assignments <= 0) return;
        double per = ms / assignments;
        MeasuredCpuMsPerAssignment = MeasuredCpuMsPerAssignment == 0 ? per : 0.7 * MeasuredCpuMsPerAssignment + 0.3 * per;
        _cpuMsPerAssignment = 0.7 * _cpuMsPerAssignment + 0.3 * per;
    }
}
