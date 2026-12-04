using System.Collections.Concurrent;
using System.Reflection;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;

namespace DotLLM.Cuda;

/// <summary>
/// Runtime LoRA for a CUDA layer window that runs the plain dense FP16 layer loop (a pipeline stage, or the CUDA half of the Vulkan+CUDA hybrid) (#2143).
/// The window's adapter has layer indices local to the window (a <see cref="LayerWindowLoraAdapter"/>); its F16 factors are staged on THIS device only, so each
/// GPU holds just the factors of the layers it runs. The delta <c>y += scale (x B) A</c> is added after q/k/v/o and dense gate/up/down, like <see cref="CudaTransformerModel"/>.
/// </summary>
/// <remarks>
/// <para>
/// Three phases, each on its own thread discipline:
/// <list type="bullet">
/// <item><see cref="Validate"/> (admission): read-only, safe on any thread. Shapes, sites, region, DoRA, and the rank the dev delta scratch can hold.</item>
/// <item><see cref="Prepare"/> (the forward thread, before ANY device of the split model runs, with no work of this device in flight): stages every window the
/// forward or batch will use, admitted against free VRAM, and sizes the delta scratch for their largest rank. A refusal here leaves every device's KV untouched.</item>
/// <item><see cref="Select"/> / <see cref="Apply"/> (mid-forward): a pointer flip and the GEMMs; nothing is checked, staged or allocated.</item>
/// </list>
/// </para>
/// <para>
/// Staged copies are keyed by the window instance (a window is stable per adapter, <see cref="LoraLayerWindows"/>; a <see cref="ScaledLoraAdapter"/> view has its own
/// scale, so it is its own entry) and kept until the adapter is released (<see cref="Release"/>, matched by <see cref="LoraAdapterIdentity.Root"/>) or until VRAM is
/// short, when copies the current forward does not use are evicted first.
/// </para>
/// </remarks>
internal sealed unsafe class CudaWindowLora : IDisposable
{
    private readonly Dictionary<ILoraAdapter, CudaLoraWeights> _staged = new(ReferenceEqualityComparer.Instance);
    private readonly ConcurrentQueue<ILoraAdapter> _released = new();
    private CudaLoraWeights? _active;

    /// <summary>True while a forward runs with the adapter.</summary>
    public bool Active => _active is not null;

    /// <summary>Number of staged windows (diagnostics and tests).</summary>
    internal int StagedCount => _staged.Count;

    /// <summary>
    /// Stages every window in <paramref name="windows"/> that is not staged yet and sizes the delta scratch for their largest rank. Call on the forward thread before
    /// any device of the split model runs, with no work of this device in flight (staged copies a previous forward used may be evicted here).
    /// </summary>
    /// <param name="windows">The windows the coming forward(s) will select (window-local layer indices).</param>
    /// <param name="config">Model config (staging walks its layer count).</param>
    /// <param name="kernels">This device's kernels.</param>
    /// <param name="stream">This device's stream.</param>
    /// <param name="state">This device's forward state (its delta scratch).</param>
    /// <exception cref="LoraNotSupportedException">A factor cannot be staged (dtype, F16 range).</exception>
    /// <exception cref="DotLLM.Core.Configuration.DeviceMemoryAdmissionException">The factors or the scratch do not fit in free VRAM.</exception>
    public void Prepare(IReadOnlyList<ILoraAdapter> windows, ModelConfig config, CudaKernels kernels, nint stream, CudaForwardState state)
    {
        _active = null;
        if (!_released.IsEmpty) DrainReleased();
        int maxRank = 0;
        foreach (var w in windows)
        {
            maxRank = Math.Max(maxRank, w.Rank);
            if (!_staged.ContainsKey(w)) StageOne(w, windows, config, kernels, stream);
        }
        if (maxRank > 0)
            state.EnsureLoraRank(maxRank);   // #2140 seam: CudaForwardState's own entry point once #2140 merges; CudaLoraRankSeam until then
    }

    /// <summary>
    /// <see cref="Prepare(IReadOnlyList{ILoraAdapter}, ModelConfig, CudaKernels, nint, CudaForwardState)"/> for one window: the per-token path, which allocates nothing
    /// once the window is staged.
    /// </summary>
    /// <param name="window">The window the coming forward will select.</param>
    /// <param name="config">Model config.</param>
    /// <param name="kernels">This device's kernels.</param>
    /// <param name="stream">This device's stream.</param>
    /// <param name="state">This device's forward state.</param>
    public void PrepareOne(ILoraAdapter window, ModelConfig config, CudaKernels kernels, nint stream, CudaForwardState state)
    {
        _active = null;
        if (!_released.IsEmpty) DrainReleased();
        if (!_staged.ContainsKey(window)) StageOne(window, [window], config, kernels, stream);
        state.EnsureLoraRank(window.Rank);   // #2140 seam (see Prepare above)
    }

    private void StageOne(ILoraAdapter window, IReadOnlyList<ILoraAdapter> keep, ModelConfig config, CudaKernels kernels, nint stream)
    {
        long bytes = EstimateStagingBytes(window);
        if (!CudaAdmission.TryFit(bytes, out _))
        {
            // Short of VRAM: drop the copies this forward does not use (re-staged on their next use), then admit for real.
            foreach (var key in _staged.Keys.Where(k => !keep.Contains(k, ReferenceEqualityComparer.Instance)).ToArray())
            {
                _staged[key].Dispose();
                _staged.Remove(key);
            }
        }
        CudaAdmission.EnsureFits($"LoRA adapter '{window.Name}' factors (F16, this device's layers)", bytes,
            remedies: "Use a lower-rank adapter, fewer adapted modules, or free GPU memory");
        CudaLoraWeights staged;
        try { staged = CudaLoraWeights.Stage(window, config, kernels, stream); }
        catch (LoraNotSupportedException) { throw; }
        catch (Exception ex) when (ex is NotSupportedException or ArgumentException)
        {
            // A factor dtype or value this device cannot hold (e.g. BF16 / Q8_0 factors, an F16 overflow): typed, so the server answers 4xx, not 500.
            throw new LoraNotSupportedException($"LoRA adapter '{window.Name}' cannot be staged on this CUDA device: {ex.Message}");
        }
        _staged[window] = staged;
    }

    /// <summary>Peak device bytes <see cref="CudaLoraWeights.Stage"/> allocates for <paramref name="window"/>: the resident F16 factors plus the transient F32 upload scratch.</summary>
    /// <param name="window">The window.</param>
    /// <returns>The bytes.</returns>
    internal static long EstimateStagingBytes(ILoraAdapter window)
    {
        long rank = window.Rank, total = 0;
        foreach (var (_, _, _, w) in window.EnumerateWeights() ?? [])
        {
            long a = (long)w.OutputDim * rank, b = rank * w.InputDim;
            total += (a + b) * sizeof(ushort);
            if (w.ResolvedAWeightDType == LoraWeightDType.F32) total += a * sizeof(float);
            if (w.WeightDType == LoraWeightDType.F32) total += b * sizeof(float);
        }
        return total;
    }

    /// <summary>Selects a window <see cref="Prepare"/>d for this forward (a pointer flip), or stops applying one when null.</summary>
    /// <param name="window">The adapter window (window-local layer indices), or null.</param>
    /// <exception cref="InvalidOperationException">The window was not prepared (a host bug: staging must never happen mid-forward).</exception>
    public void Select(ILoraAdapter? window)
    {
        if (window is null) { _active = null; return; }
        _active = _staged.TryGetValue(window, out var s) ? s
            : throw new InvalidOperationException($"LoRA window of '{window.Name}' was not prepared before the forward (#2143).");
    }

    /// <summary>
    /// Queues the release of every staged copy of <paramref name="adapter"/>'s root (any thread). The copies are freed at the next <see cref="Prepare"/>, on the forward
    /// thread, when no work of this device is in flight.
    /// </summary>
    /// <param name="adapter">The released adapter, or any view of it.</param>
    public void Release(ILoraAdapter adapter) => _released.Enqueue(LoraAdapterIdentity.Root(adapter));

    private void DrainReleased()
    {
        while (_released.TryDequeue(out var root))
            foreach (var key in _staged.Keys.Where(k => ReferenceEquals(LoraAdapterIdentity.Root(k), root)).ToArray())
            {
                _staged[key].Dispose();
                _staged.Remove(key);
            }
    }

    /// <summary>Refuses, before any compute, a window entry with no hook, outside the window's layers, a shape that differs from the base projection, or a rank the delta scratch cannot hold.</summary>
    /// <param name="window">The adapter window.</param>
    /// <param name="layerCount">Layers on this device.</param>
    /// <param name="weights">This device's weights (per-layer projection dims).</param>
    public static void Validate(ILoraAdapter window, int layerCount, CudaWeights weights)
    {
        DotLLM.Core.Lora.LoraDora.RequireNone(window, nameof(CudaWindowLora));   // #2171: the window forwards HasDora; the delta kernels have no per-output scale
        CudaLoraRankSeam.RequireRankFits(window);
        var entries = window.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"LoRA adapter '{window.Name}' cannot enumerate its sites; the layer window validates every site before compute.");
        foreach (var (layer, proj, region, w) in entries)
        {
            if (region != LoraRegion.Any || layer < 0 || layer >= layerCount)
                throw new LoraNotSupportedException($"LoRA adapter '{window.Name}': entry (layer {layer}, '{proj}', {region}) is outside this device's {layerCount} layers.");
            ref readonly var lw = ref weights.Layers[layer];
            (int i, int o) = proj switch
            {
                "q_proj" => (lw.QInputDim, lw.QOutputDim), "k_proj" => (lw.KInputDim, lw.KOutputDim), "v_proj" => (lw.VInputDim, lw.VOutputDim),
                "o_proj" => (lw.OInputDim, lw.OOutputDim), "gate_proj" => (lw.GateInputDim, lw.GateOutputDim),
                "up_proj" => (lw.UpInputDim, lw.UpOutputDim), "down_proj" => (lw.DownInputDim, lw.DownOutputDim),
                _ => throw new LoraNotSupportedException($"LoRA adapter '{window.Name}': '{proj}' has no hook on this CUDA layer loop (q/k/v/o and dense gate/up/down only)."),
            };
            if (w.InputDim != i || w.OutputDim != o)
                throw new LoraNotSupportedException($"LoRA adapter '{window.Name}': layer {layer} '{proj}' is {w.InputDim}x{w.OutputDim}, the base projection is {i}x{o}.");
        }
    }

    /// <summary>Adds the delta of (<paramref name="layer"/>, <paramref name="proj"/>) to <paramref name="yDev"/> when the selected window targets it.</summary>
    /// <param name="layer">Window-local layer.</param>
    /// <param name="proj">Projection name.</param>
    /// <param name="xDev">FP16 input [seqLen, inputDim].</param>
    /// <param name="yDev">FP16 output [seqLen, outputDim] accumulated into.</param>
    /// <param name="seqLen">Rows.</param>
    /// <param name="state">This device's forward state (the FP16 tmp, sized for this rank by <see cref="Prepare"/>).</param>
    /// <param name="stream">This device's stream.</param>
    /// <param name="cublas">This device's cuBLAS handle.</param>
    public void Apply(int layer, string proj, nint xDev, nint yDev, int seqLen, CudaForwardState state, nint stream, nint cublas)
    {
        var weights = _active;
        if (weights is null) return;
        if (!weights.TryGet(layer, proj, out nint aF16, out nint bF16, out int inputDim, out int outputDim)) return;
        int rank = weights.Rank;
        float scale = weights.Scale;
        nint tmp = state.LoraTmp;   // [seqLen, rank] FP16, row stride = rank
        if (seqLen == 1)
        {
            CudaGemm.GemvF16(cublas, bF16, xDev, tmp, rank, inputDim, stream);
            CudaGemm.GemvF16Accum(cublas, aF16, tmp, yDev, outputDim, rank, scale, stream);
        }
        else
        {
            CudaGemm.LinearF16(cublas, xDev, bF16, tmp, seqLen, inputDim, rank, stream);
            CudaGemm.LinearF16Accum(cublas, tmp, aF16, yDev, seqLen, rank, outputDim, scale, stream);
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _active = null;
        foreach (var s in _staged.Values) s.Dispose();
        _staged.Clear();
    }
}

/// <summary>
/// The seam between this branch and #2140 (which removes <c>CudaForwardState.MaxLoraRank</c> and sizes the delta scratch per adapter with an instance
/// <c>CudaForwardState.EnsureLoraRank(int)</c>). Written so the code compiles and is correct whichever merges first:
/// <list type="bullet">
/// <item>Before #2140: <see cref="EnsureLoraRank"/> below is the method <c>state.EnsureLoraRank(rank)</c> binds to; the scratch has a fixed rank width, read here by
/// reflection (no compile-time reference to the constant), and a wider adapter is refused at admission (<see cref="RequireRankFits"/>), not mid-forward.</item>
/// <item>After #2140: C# binds <c>state.EnsureLoraRank(rank)</c> to the instance method (an instance method always wins over an extension), the constant is gone,
/// <see cref="FixedRankColumns"/> is null and nothing is refused for rank. This class is then dead and can be deleted.</item>
/// </list>
/// </summary>
internal static class CudaLoraRankSeam
{
    /// <summary>The fixed rank width of the dev delta scratch, or null once the scratch is sized per adapter (#2140).</summary>
    internal static readonly int? FixedRankColumns =
        typeof(CudaForwardState).GetField("MaxLoraRank", BindingFlags.Static | BindingFlags.NonPublic | BindingFlags.Public) is { IsLiteral: true } f
            ? f.GetRawConstantValue() as int?
            : null;

    /// <summary>Admission: refuses a rank the delta scratch cannot hold (only while the scratch has a fixed width).</summary>
    /// <param name="adapter">The adapter or window.</param>
    /// <exception cref="LoraNotSupportedException">The rank exceeds the fixed scratch width.</exception>
    internal static void RequireRankFits(ILoraAdapter adapter)
    {
        if (FixedRankColumns is int cap && adapter.Rank > cap)
            throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}': rank {adapter.Rank} exceeds the CUDA delta scratch width ({cap}) on this build; the scratch is sized per adapter once #2140 lands.");
    }

    /// <summary>Pre-#2140 stand-in for <c>CudaForwardState.EnsureLoraRank</c>: the scratch already holds every admitted rank.</summary>
    /// <param name="state">The forward state.</param>
    /// <param name="rank">The largest rank about to be applied.</param>
    internal static void EnsureLoraRank(this CudaForwardState state, int rank)
    {
        if (FixedRankColumns is not int cap)
            throw new InvalidOperationException("CudaForwardState has neither a fixed LoRA scratch width nor EnsureLoraRank (#2140); the delta scratch cannot be sized.");
        if (rank > cap)
            throw new LoraNotSupportedException($"LoRA rank {rank} exceeds the CUDA delta scratch width ({cap}) on this build.");
    }
}
