using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Gguf;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Routed experts on the CPU for the hybrid host (#2184, Qwen4Exp): <c>--cpu-moe</c> / <c>--n-cpu-moe</c>, or <c>auto</c> when the expert banks do not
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
    public long CpuMoeExpertsStreamed => _moeHostLeg?.Stream?.ExpertsStreamed ?? 0;

    /// <summary>The load-time placement decision (for logs and tests), or null when no offload was considered.</summary>
    public string? MoeOffloadSummary { get; private set; }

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
    /// n-gram table (host) and the MTP block; the shared expert stays in its file quantization (#2184), the router is F32.
    /// </summary>
    internal static long EstimateDeviceWeightBytes(GgufFile gguf, ModelConfig config)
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
                    total += t.Shape.ElementCount * sizeof(float);   // the router is F32 on the device
                    continue;
                }
            }
            total += Dequantize.RowByteSize(t.Shape[0], t.QuantizationType) * (t.Shape.ElementCount / t.Shape[0]);
        }
        return total;
    }

    /// <summary>
    /// Decides the CPU-expert layers before any upload (#2184). Explicit <c>--cpu-moe</c> / <c>--n-cpu-moe</c> win; <c>auto</c> keeps the fewest leading
    /// layers' experts on the CPU that bring the device weights plus the reserve (default 512 MiB) plus an F16 KV cache for the served context (default
    /// 4096 tokens, attention layers only) under the free device memory, and leaves room for the GPU leg's expert ring once any layer is on the CPU.
    /// </summary>
    private static (int CpuLayers, string Summary) PlanHybridCpuMoe(MoeOffloadOptions options, GgufFile gguf, ModelConfig config, int attentionLayers)
    {
        long[] routed = RoutedBytesPerLayer(gguf.TensorsByName, config.NumLayers);
        long weightBytes = EstimateDeviceWeightBytes(gguf, config);
        CudaDriverApi.cuMemGetInfo_v2(out nuint free, out _).ThrowOnError();
        int ctx = Math.Min(options.ContextTokens ?? 4096, config.MaxSequenceLength);
        long kvBytes = (long)ctx * attentionLayers * 2 * config.NumKvHeads * config.HeadDim * sizeof(ushort);
        long reserve = (options.ReserveMib ?? 512) * 1048576L + kvBytes;
        int cpu = CudaTransformerModel.PlanCpuMoeLayers(options, routed, autoEligible: true, weightBytes, (long)free, reserve);
        if (cpu > 0 && CudaTransformerModel.StreamCpuExperts && config.Moe is { NumExperts: > 0 } moe)
        {
            long ring = CudaMoeExpertStream.RingBytes(routed.Max() / moe.NumExperts) * DistinctMoeLayouts(gguf.TensorsByName, config.NumLayers);
            cpu = CudaTransformerModel.PlanCpuMoeLayers(options, routed, autoEligible: true, weightBytes, (long)free, reserve + ring + CudaMoeExpertStream.RingMarginBytes);
        }
        long kept = 0;
        int n = 0;
        for (int l = 0; l < routed.Length; l++)
            if (l < cpu && routed[l] > 0)
            {
                kept += routed[l]; n++;
                // The CPU leg reads quantized banks from the mapping; this host skips the F32 copies of F32 banks (synthetic checkpoints only), so it refuses them by name.
                foreach (string p in new[] { "gate", "up", "down" })
                    if (gguf.TensorsByName.TryGetValue($"blk.{l}.ffn_{p}_exps.weight", out var t) && t.QuantizationType is QuantizationType.F32)
                        throw new NotSupportedException($"Qwen4Exp CUDA: routed experts on the CPU leg (--cpu-moe / --n-cpu-moe / auto) need quantized banks; blk.{l}.ffn_{p}_exps.weight is F32.");
            }
        string summary = $"MoE experts on CPU: {n} of {config.NumLayers} layer(s) (--n-cpu-moe {(cpu == MoeOffloadOptions.AllLayers ? "all" : cpu.ToString())}), "
            + $"{kept / 1048576} MiB read from the mmap'd GGUF; {(weightBytes - kept) / 1048576} MiB device weights, {(long)free / 1048576} MiB free, "
            + $"{reserve / 1048576} MiB reserved (KV for {ctx} tokens included).";
        // #1848: weights that still do not fit are refused before the upload, never spilled by WDDM into shared memory.
        if (options.Mode != MoeOffloadMode.Off && !DeviceMemoryBudget.Fits((long)free, weightBytes - kept, reserve))
            throw new DeviceMemoryAdmissionException(DeviceMemoryBudget.DescribeRefusal("Qwen4Exp device weights (routed experts on the CPU where planned)",
                weightBytes - kept, (long)free, reserve, "pass a smaller --ctx-size, put every expert on the CPU with --cpu-moe, or free GPU memory"));
        return (cpu, summary);
    }

    /// <summary>True when <paramref name="layer"/> runs its routed experts on the CPU leg.</summary>
    private bool IsCpuMoeLayer(in DeviceLayer layer) => _moeHostLeg is not null && layer.Moe.GateExpsDevice == 0 && layer.MoeHost is not null;

    // GPU streaming legs of the CPU-expert layers, one per bank layout (the released UD-Q4_K_M mixes IQ4_XS / Q4_K / Q5_K gate+up and Q5_K / Q6_K
    // down across layers; one stream serves one layout), all reading one shared page-locked span of the mapped file.
    private readonly Dictionary<(QuantizationType, QuantizationType, QuantizationType, int, int, int), CudaMoeExpertStream?> _moeStreams = [];
    private nint _moeStreamSpan;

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
            _moeStreams[groups[0].Key] = leg.Stream;
            _spillMonitor.ExcludeExpectedSharedBytes(leg.Stream?.RegisteredBytes ?? 0);   // page-locked on purpose: not a spill
            return;
        }
        _moeStreamSpan = CudaMoeExpertStream.RegisterSpan(hostLayers, log, out long locked);
        if (_moeStreamSpan == 0) return;
        // WDDM reports page-locked host memory as the process's shared GPU usage as the pages get locked; measured on the RTX 3060 box, the spill monitor
        // warned "16670 MiB above its post-load level" for exactly the 16656 MiB span. It is not a spill.
        _spillMonitor.ExcludeExpectedSharedBytes(locked);
        foreach (var g in groups) _moeStreams[g.Key] = CudaMoeExpertStream.TryCreate(g.ToList(), log, _moeStreamSpan);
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
        if (_moeHostLeg is { } leg && _moeStreams.Count > 1) leg.Stream = null;   // the leg disposes only its current stream; these are ours
        if (_moeStreams.Count > 1)
            foreach (var s in _moeStreams.Values) s?.Dispose();
        _moeStreams.Clear();
        CudaMoeExpertStream.UnregisterSpan(_moeStreamSpan);
        _moeStreamSpan = 0;
    }
}
