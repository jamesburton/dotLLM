using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Gguf;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Routed experts on the CPU for the hybrid host (#2184 Qwen4Exp, #2261 Qwen3.5 / 3.6 MoE hybrid): <c>--cpu-moe</c> / <c>--n-cpu-moe</c>, or <c>auto</c> when the expert banks do not
/// fit the device. A CPU-expert layer keeps its banks in the mmap'd GGUF (no device copy, no pinned or host second copy of the weights) and runs them
/// through the generic CUDA MoE host's CPU leg (<see cref="CudaMoeHostExperts"/>, #1187): only activations cross the link. The router, the shared
/// expert, attention / GDN and everything else stay on the device. Multi-token calls stream part of the experts to the device through
/// <see cref="CudaMoeExpertStream"/> (#1202) when every CPU layer has the same bank layout. Runtime LoRA on the CPU-expert layers runs the expert
/// deltas on the CPU leg (the same path the dense MoE host uses).
/// </summary>
public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel
{
    private CudaMoeHostExperts? _moeHostLeg;

    /// <summary>Leading layers whose routed experts run on the CPU (0 = all resident).</summary>
    public int CpuMoeLayers { get; private set; }

    /// <summary>Routed experts computed by the CPU leg so far.</summary>
    public long CpuMoeExpertsComputed => _moeHostLeg?.ExpertsComputed ?? 0;

    /// <summary>Routed experts of CPU layers streamed to the device for multi-token calls so far.</summary>
    public long CpuMoeExpertsStreamed
    {
        get
        {
            // One stream per bank layout; the leg's current stream is only the last layout selected (#2184 review S7), so sum over all of them.
            long total = 0;
            foreach (var s in _moeStreams.Values) total += s?.ExpertsStreamed ?? 0;
            return _moeStreams.Count > 0 ? total : _moeHostLeg?.Stream?.ExpertsStreamed ?? 0;
        }
    }

    /// <summary>
    /// Test observable (#2270): true when no expert split of this model still follows timing: every streaming ring's cost model is fixed, adaptive-by-choice, or a
    /// frozen one that has completed its calibration. There is one ring, with its own cost model and its own calibration, per bank layout, so a layout with few CPU layers
    /// takes several prefills to collect <see cref="MoeSplitCostModel.CalibrationObservations"/> legs. Until this is true a repeat of the same prompt can differ.
    /// </summary>
    internal bool MoeSplitCalibrated => SplitCosts().All(c => c.Mode != MoeSplitMode.Frozen || c.Frozen);

    /// <summary>Per streaming ring: "calibration legs counted/needed" for the frozen split (test log), e.g. <c>5/8 8/8</c>; empty without a frozen ring.</summary>
    internal string MoeSplitCalibrationStatus => string.Join(' ', SplitCosts().Where(c => c.Mode == MoeSplitMode.Frozen)
        .Select(c => $"{Math.Min(c.CalibratedObservations, MoeSplitCostModel.CalibrationObservations)}/{MoeSplitCostModel.CalibrationObservations}"));

    private volatile bool _greedyDeterministic;

    /// <inheritdoc/>
    public void SetRequestDeterminism(bool greedyDeterministic) => _greedyDeterministic = greedyDeterministic;

    /// <summary>The per-request flag the streaming rings read (test observable).</summary>
    internal bool GreedyDeterministicRequest => _greedyDeterministic;

    private void BindRequestDeterminism(CudaMoeExpertStream? stream)
    {
        if (stream is not null) stream.GreedyRequestSource = () => _greedyDeterministic;
    }

    private IEnumerable<MoeSplitCostModel> SplitCosts()
    {
        if (_moeStreams.Count > 0) return _moeStreams.Values.Where(s => s is not null).Select(s => s!.Cost);
        return _moeHostLeg?.Stream is { } one ? new[] { one.Cost } : [];
    }

    /// <summary>The load-time placement decision (for logs and tests), or null when no offload was considered.</summary>
    public string? MoeOffloadSummary { get; private set; }

    /// <summary>The placement plan's measured free device bytes (at planning, after the PTX modules loaded) and its estimate of the device weights it then uploaded, for checking the estimate against the real upload; null without a plan.</summary>
    internal (long FreeBytes, long DeviceBytes)? PlannedDeviceBytes { get; private set; }

    /// <summary>Bytes of each layer's routed expert banks (gate + up + down) as stored in the file.</summary>
    internal static long[] RoutedBytesPerLayer(IReadOnlyDictionary<string, GgufTensorDescriptor> tensors, int numLayers)
    {
        var bytes = new long[numLayers];
        for (int l = 0; l < numLayers; l++)
            foreach (string p in new[] { "gate", "up", "down" })
                if (tensors.TryGetValue($"blk.{l}.ffn_{p}_exps.weight", out var t))
                    bytes[l] += Dequantize.RowByteSize(t.Shape[0], t.QuantizationType) * (t.Shape.ElementCount / t.Shape[0]);
        return bytes;
    }

    /// <summary>
    /// Device bytes of the trunk with every expert resident: the file's tensors of the <paramref name="config"/> layers and the globals, without the
    /// n-gram table (host) and the MTP block; the router is F32. The shared expert stays in its file quantization on the Qwen4Exp host (#2184) but is uploaded as F32 on the Qwen3.5 / 3.6 host (#2261), which the estimate counts at 4 bytes per element.
    /// </summary>
    internal static long EstimateDeviceWeightBytes(GgufFile gguf, ModelConfig config, bool qwen4Exp = true, bool routerOnHost = false)
    {
        long total = 0;
        foreach (var t in gguf.Tensors)
        {
            string n = t.Name;
            if (n.StartsWith("nextn.", StringComparison.Ordinal) || n.Contains("per_layer_token_embd", StringComparison.Ordinal)) continue;
            if (n.StartsWith("blk.", StringComparison.Ordinal))
            {
                int dot = n.IndexOf('.', 4);
                if (dot < 0 || !int.TryParse(n.AsSpan(4, dot - 4), out int layer) || layer >= config.NumLayers) continue;
                if (n.Contains("ffn_gate_inp.", StringComparison.Ordinal))
                {
                    if (routerOnHost) continue;   // #2183: the Edge0 BF16 router is read in place on the host, never uploaded
                    total += t.Shape.ElementCount * sizeof(float);   // the router is F32 on the device
                    continue;
                }
                if (!qwen4Exp && n.Contains("_shexp.weight", StringComparison.Ordinal))
                {
                    total += t.Shape.ElementCount * sizeof(float);   // #2261: the Qwen3.5 / 3.6 host widens the shared expert to F32 (UploadMoeLayer sharedRaw: false)
                    continue;
                }
            }
            total += Dequantize.RowByteSize(t.Shape[0], t.QuantizationType) * (t.Shape.ElementCount / t.Shape[0]);
        }
        return total;
    }

    /// <summary>
    /// The KV bytes the CPU-expert planner reserves for <paramref name="tokens"/> tokens (#2299, #2309): for Qwen4Exp a TurboQuant request is charged codes + norms, a
    /// <c>--cache-type</c> q8_0 / f16 request its own rows (the flag winning over <c>DOTLLM_CUDA_QWEN4EXP_KV</c>), and no request the environment's format; every other
    /// architecture is charged F16.
    /// </summary>
    internal static long PlannerKvBytes(ModelConfig config, int attentionLayers, int tokens, MoeOffloadOptions options)
        => PlannedKvBytes(config, attentionLayers, tokens, config.Architecture == Architecture.Qwen4Exp ? options.KvRequest : null,
            config.Architecture == Architecture.Qwen4Exp && Q4eKvQ8For(options.KvRequest));

    /// <summary>
    /// Device bytes kept free by the placement (#2357): the reserve (default 512 MiB), the K/V cache of the served context and, for qwen4exp, <paramref name="floorScratchBytes"/>
    /// (<see cref="Q4FloorScratchBytes"/>), the scratch of the smallest prefill chunk. Without that last term a card the weights nearly fill was planned with no CPU-expert layers,
    /// loaded, and then threw <see cref="DeviceMemoryAdmissionException"/> at the chunk floor in the middle of the first long prefill.
    /// </summary>
    internal static long PlannerReserveBytes(MoeOffloadOptions options, long kvBytes, long floorScratchBytes)
        => (options.ReserveMib ?? 512) * 1048576L + kvBytes + floorScratchBytes;

    /// <summary>
    /// What a qwen4exp forward at the chunk floor (128 rows) allocates beyond the weights and the K/V cache, estimated from the file (#2357, sized after the shared stage arena of #2349):
    /// the row scratch (at most <c>175 KiB</c> per row at hidden 2048, the bound <c>CudaQwen4ExpScratchBytesTests</c> pins from the live allocations; scaled by hidden size) for 128 rows, plus the
    /// F16 weight-dequant scratch of the widest non-routed projection of the file (2 bytes per element; 32 MiB on the 35B), plus a stated margin of 25 % and 32 MiB for the
    /// streaming rings' CPU-leg staging, the one-row LM head and the indexer pools. <c>CudaQwen4ExpLoadProofTests</c> compares it with the live allocations at 128 rows. The load then
    /// proves the floor by allocating it (<see cref="ProveMinimumForward"/>), so an under-estimate is a clear refusal at load, never a failure mid-prefill.
    /// </summary>
    internal static long Q4FloorScratchBytes(GgufFile gguf, ModelConfig config)
    {
        long rowBytes = Q4AutoChunkFloor * (175L * 1024 * config.HiddenSize / 2048);
        long dequantElems = 0;
        foreach (var t in gguf.Tensors)
        {
            string n = t.Name;
            if (!n.StartsWith("blk.", StringComparison.Ordinal) || n.Contains("_exps.", StringComparison.Ordinal) || n.Contains("ffn_gate_inp.", StringComparison.Ordinal) || t.Shape.Rank != 2) continue;
            dequantElems = Math.Max(dequantElems, t.Shape.ElementCount);
        }
        return (rowBytes + dequantElems * sizeof(ushort)) * 5 / 4 + (32L << 20);
    }

    /// <summary>
    /// Decides the CPU-expert layers before any upload (#2184). Explicit <c>--cpu-moe</c> / <c>--n-cpu-moe</c> win; <c>auto</c> keeps the fewest leading
    /// layers' experts on the CPU that bring the device weights plus the reserve (default 512 MiB) plus an F16 KV cache for the served context (default
    /// 4096 tokens, attention layers only) under the free device memory, and leaves room for the GPU leg's expert ring once any layer is on the CPU.
    /// </summary>
    private static (int CpuLayers, string Summary, long FreeBytes, long DeviceBytes) PlanHybridCpuMoe(MoeOffloadOptions options, GgufFile gguf, ModelConfig config, int attentionLayers, bool qwen4Exp = true)
    {
        long[] routed = RoutedBytesPerLayer(gguf.TensorsByName, config.NumLayers);
        long weightBytes = EstimateDeviceWeightBytes(gguf, config, qwen4Exp);
        CudaDriverApi.cuMemGetInfo_v2(out nuint free, out _).ThrowOnError();
        int ctx = Math.Min(options.ContextTokens ?? 4096, config.MaxSequenceLength);
        long kvBytes = PlannerKvBytes(config, attentionLayers, ctx, options);
        long reserve = PlannerReserveBytes(options, kvBytes, qwen4Exp ? Q4FloorScratchBytes(gguf, config) : 0);
        long ringBytes = CudaTransformerModel.StreamCpuExperts && config.Moe is { NumExperts: > 0 } moe
            ? CudaMoeExpertStream.RingBytes(routed.Max() / moe.NumExperts) * DistinctMoeLayouts(gguf.TensorsByName, config.NumLayers)
            : 0;
        // Plan and admission in one pure step (every mode is admitted, off included; see PlanAndAdmit).
        int cpu = PlanAndAdmit(options, routed, weightBytes, (long)free, reserve, ringBytes, out long kept, HostLabel(qwen4Exp));
        int n = 0;
        for (int l = 0; l < routed.Length; l++)
            if (l < cpu && routed[l] > 0)
            {
                n++;
                // The CPU leg reads quantized banks from the mapping; this host skips the F32 copies of F32 banks (synthetic checkpoints only), so it refuses them by name.
                foreach (string p in new[] { "gate", "up", "down" })
                    if (gguf.TensorsByName.TryGetValue($"blk.{l}.ffn_{p}_exps.weight", out var t) && t.QuantizationType is QuantizationType.F32)
                        throw new NotSupportedException($"{HostLabel(qwen4Exp)} CUDA: routed experts on the CPU leg (--cpu-moe / --n-cpu-moe / auto) need quantized banks; blk.{l}.ffn_{p}_exps.weight is F32.");
            }
        string summary = $"MoE experts on CPU: {n} of {config.NumLayers} layer(s) (--n-cpu-moe {(cpu == MoeOffloadOptions.AllLayers ? "all" : cpu.ToString())}), "
            + $"{kept / 1048576} MiB read from the mmap'd GGUF; {(weightBytes - kept) / 1048576} MiB device weights, {(long)free / 1048576} MiB free, "
            + $"{reserve / 1048576} MiB reserved (KV for {ctx} tokens included).";
        return (cpu, summary, (long)free, weightBytes - kept);
    }

    /// <summary>
    /// The pure core of the hybrid host's placement (#2184): the CPU-expert layer count for the given budget (leaving room for the streaming ring of
    /// <paramref name="ringBytes"/> once any layer is on the CPU), then the admission of the device weights that remain. #1848: weights that still do not
    /// fit are refused before the first allocation, never spilled by WDDM into shared memory; every offload mode is admitted, <c>off</c> included (it keeps
    /// every expert resident, so the full model has to fit).
    /// </summary>
    /// <param name="options">Resolved offload options.</param>
    /// <param name="routed">Bytes of each layer's routed banks.</param>
    /// <param name="weightBytes">Device bytes of the trunk with every expert resident.</param>
    /// <param name="free">Measured free device memory.</param>
    /// <param name="reserve">Bytes to leave free (reserve + KV cache).</param>
    /// <param name="ringBytes">Streaming ring bytes (0 when the GPU leg is off).</param>
    /// <param name="kept">Bytes of routed banks left on the CPU.</param>
    /// <param name="hostLabel">Host name for the refusal message.</param>
    /// <returns>Layers whose index is below the result keep their experts on the CPU.</returns>
    /// <exception cref="DeviceMemoryAdmissionException">The device weights plus the reserve do not fit the free memory.</exception>
    internal static int PlanAndAdmit(MoeOffloadOptions options, long[] routed, long weightBytes, long free, long reserve, long ringBytes, out long kept, string hostLabel = "Qwen4Exp")
    {
        int cpu = CudaTransformerModel.PlanCpuMoeLayers(options, routed, autoEligible: true, weightBytes, free, reserve);
        if (cpu > 0 && ringBytes > 0)
            cpu = CudaTransformerModel.PlanCpuMoeLayers(options, routed, autoEligible: true, weightBytes, free, reserve + ringBytes + CudaMoeExpertStream.RingMarginBytes);
        kept = 0;
        for (int l = 0; l < routed.Length; l++)
            if (l < cpu && routed[l] > 0) kept += routed[l];
        AdmitDeviceWeights(free, weightBytes - kept, reserve, options.Mode, hostLabel);
        return cpu;
    }

    /// <summary>
    /// Admission before allocation (#2184): throws <see cref="DeviceMemoryAdmissionException"/> when <paramref name="deviceBytes"/> plus
    /// <paramref name="reserve"/> do not fit <paramref name="free"/>. Runs in every offload mode, <c>off</c> included.
    /// </summary>
    internal static void AdmitDeviceWeights(long free, long deviceBytes, long reserve, MoeOffloadMode mode, string hostLabel = "Qwen4Exp")
    {
        if (DeviceMemoryBudget.Fits(free, deviceBytes, reserve)) return;
        string hint = mode == MoeOffloadMode.Off
            ? "--moe-offload off keeps every expert on the device: use --cpu-moe (all experts) or --n-cpu-moe N, or --moe-offload auto, or pass a smaller --ctx-size, or free GPU memory"
            : "pass a smaller --ctx-size, put every expert on the CPU with --cpu-moe, or free GPU memory";
        throw new DeviceMemoryAdmissionException(DeviceMemoryBudget.DescribeRefusal($"{hostLabel} device weights (routed experts on the CPU where planned)",
            deviceBytes, free, reserve, hint));
    }

    /// <summary>Host name for refusal messages.</summary>
    private static string HostLabel(bool qwen4Exp) => qwen4Exp ? "Qwen4Exp" : "Qwen3.5/3.6 MoE hybrid";

    /// <summary>True when <paramref name="layer"/> runs its routed experts on the CPU leg.</summary>
    private bool IsCpuMoeLayer(in DeviceLayer layer) => _moeHostLeg is not null && layer.Moe.GateExpsDevice == 0 && layer.MoeHost is not null;

    // GPU streaming legs of the CPU-expert layers, one per bank layout (the released UD-Q4_K_M mixes IQ4_XS / Q4_K / Q5_K gate+up and Q5_K / Q6_K
    // down across layers; one stream serves one layout), all reading one shared page-locked span of the mapped file.
    private readonly Dictionary<(QuantizationType, QuantizationType, QuantizationType, int, int, int), CudaMoeExpertStream?> _moeStreams = [];
    private CudaMoeExpertStream.RegisteredSpan? _moeStreamSpan;

    private static (QuantizationType, QuantizationType, QuantizationType, int, int, int) MoeLayout(DotLLM.Models.Architectures.MoeLayerWeights m)
        => (m.GateExpsRawQt, m.UpExpsRawQt, m.DownExpsRawQt, m.HiddenSize, m.IntermediateSize, m.NumExperts);

    /// <summary>Distinct routed-bank layouts among the first <paramref name="layers"/> layers (each needs its own streaming ring).</summary>
    internal static int DistinctMoeLayouts(IReadOnlyDictionary<string, GgufTensorDescriptor> tensors, int layers)
    {
        var set = new HashSet<(QuantizationType, QuantizationType, QuantizationType)>();
        for (int l = 0; l < layers; l++)
            if (tensors.TryGetValue($"blk.{l}.ffn_gate_exps.weight", out var g) && tensors.TryGetValue($"blk.{l}.ffn_up_exps.weight", out var u)
                && tensors.TryGetValue($"blk.{l}.ffn_down_exps.weight", out var dn))
                set.Add((g.QuantizationType, u.QuantizationType, dn.QuantizationType));
        return Math.Max(1, set.Count);
    }

    /// <summary>Attaches the CPU leg (and, when possible, one GPU streaming leg per bank layout) to a freshly built model.</summary>
    private void AttachCpuMoeLeg(CudaMoeHostExperts leg, int cpuLayers, string summary, Action<string> log)
    {
        _moeHostLeg = leg;
        CpuMoeLayers = cpuLayers;
        MoeOffloadSummary = summary;
        if (!CudaTransformerModel.StreamCpuExperts) return;
        var hostLayers = new List<DotLLM.Models.Architectures.MoeLayerWeights>();
        foreach (var l in _layers)
            if (IsCpuMoeLayer(l)) hostLayers.Add(l.MoeHost);
        if (hostLayers.Count == 0) return;
        var groups = hostLayers.GroupBy(MoeLayout).ToList();
        if (groups.Count == 1)
        {
            leg.Stream = CudaMoeExpertStream.TryCreate(hostLayers, log);
            BindRequestDeterminism(leg.Stream);
            _moeStreams[groups[0].Key] = leg.Stream;
            _spillMonitor.ExcludeExpectedSharedBytes(leg.Stream?.RegisteredBytes ?? 0);   // page-locked on purpose: not a spill
            return;
        }
        _moeStreamSpan = CudaMoeExpertStream.RegisterSpan(hostLayers, log, out long locked);
        if (_moeStreamSpan is null) return;
        // WDDM reports page-locked host memory as the process's shared GPU usage as the pages get locked; measured on the RTX 3060 box, the spill monitor
        // warned "16670 MiB above its post-load level" for exactly the 16656 MiB span. It is not a spill.
        // Limitation: the baseline is raised by the whole span at once, not as the pages are locked, so a real spill that happens during the
        // registration window of this one call is masked by the allowance. Acceptable: the span is registered in a single call at load.
        _spillMonitor.ExcludeExpectedSharedBytes(locked);
        foreach (var g in groups)
        {
            _moeStreams[g.Key] = CudaMoeExpertStream.TryCreate(g.ToList(), log, _moeStreamSpan);
            BindRequestDeterminism(_moeStreams[g.Key]);
        }
        log($"MoE expert streaming: {groups.Count} bank layouts among the CPU-expert layers, one streaming ring each (allocated on first prefill).");
    }

    /// <summary>Points the CPU leg at the streaming ring of <paramref name="layer"/>'s bank layout (null = that layer's prefill stays on the CPU).</summary>
    private void SelectMoeStream(in DeviceLayer layer)
    {
        if (_moeHostLeg is { } leg && _moeStreams.Count > 1)
            leg.Stream = _moeStreams.TryGetValue(MoeLayout(layer.MoeHost), out var s) ? s : null;
    }

    /// <summary>Disposes every streaming ring and the shared page-locked span (the leg itself is disposed by the caller).</summary>
    private void DisposeMoeStreams()
    {
        bool shared = _moeStreamSpan is not null || _moeStreams.Count > 1;   // several layouts: the streams borrow our span and the leg does not own them
        if (_moeHostLeg is { } leg && shared) leg.Stream = null;   // the leg disposes only its current stream; these are ours
        if (shared)
            foreach (var s in _moeStreams.Values) s?.Dispose();
        _moeStreams.Clear();
        CudaMoeExpertStream.UnregisterSpan(_moeStreamSpan);
        _moeStreamSpan = null;
    }
}
