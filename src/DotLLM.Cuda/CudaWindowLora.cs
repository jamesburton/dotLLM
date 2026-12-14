using System.Collections.Concurrent;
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
/// <item><see cref="Validate"/> (admission): read-only, safe on any thread. Shapes, sites, region and DoRA (no rank cap: the delta scratch grows to the adapter, #2140).</item>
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
    private CudaModelSiteLora? _site;          // #2332: the window's embedding (first window) / LM-head (last window) LoRA, staged apart from the layer factors
    private CudaLoraWeightsF16? _activeSite;   // the selected window's model-site factors, null when it has none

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
    /// <param name="siteRows">Rows of the largest embedding / head call of the coming forward(s) (sizes the model-site scratch; 1 for a head-only window).</param>
    public void Prepare(IReadOnlyList<ILoraAdapter> windows, ModelConfig config, CudaKernels kernels, nint stream, CudaForwardState state, int siteRows = 1)
    {
        _active = null; _activeSite = null;
        if (!_released.IsEmpty) DrainReleased();
        int maxRank = 0;
        foreach (var w in windows) maxRank = Math.Max(maxRank, w.Rank);
        if (maxRank == 0) return;
        // #2140's order: the rank scratch first (no rank cap; a growth is admitted and allocated before the old buffer is freed), then the factors (CudaLoraWeights.Stage
        // admits them). A refusal at either step leaves the active rank cleared, so it cannot size the next regrow.
        state.EnsureLoraRank(maxRank);
        try
        {
            foreach (var w in windows)
            {
                if (!_staged.ContainsKey(w)) StageOne(w, windows, config, kernels, stream);
                StageSites(w, kernels, siteRows);
            }
        }
        catch
        {
            state.NoteNoActiveAdapter();
            throw;
        }
    }

    /// <summary>
    /// <see cref="Prepare(IReadOnlyList{ILoraAdapter}, ModelConfig, CudaKernels, nint, CudaForwardState, int)"/> for one window: the per-token path, which allocates nothing
    /// once the window is staged.
    /// </summary>
    /// <param name="window">The window the coming forward will select.</param>
    /// <param name="config">Model config.</param>
    /// <param name="kernels">This device's kernels.</param>
    /// <param name="stream">This device's stream.</param>
    /// <param name="state">This device's forward state.</param>
    /// <param name="siteRows">Rows of the coming embedding / head call (sizes the model-site scratch).</param>
    public void PrepareOne(ILoraAdapter window, ModelConfig config, CudaKernels kernels, nint stream, CudaForwardState state, int siteRows = 1)
    {
        _active = null; _activeSite = null;
        if (!_released.IsEmpty) DrainReleased();
        state.EnsureLoraRank(window.Rank);   // #2140's order (see Prepare above)
        try
        {
            if (!_staged.ContainsKey(window)) StageOne(window, [window], config, kernels, stream);
            StageSites(window, kernels, siteRows);
        }
        catch
        {
            state.NoteNoActiveAdapter();
            throw;
        }
    }

    private void StageOne(ILoraAdapter window, IReadOnlyList<ILoraAdapter> keep, ModelConfig config, CudaKernels kernels, nint stream)
    {
        if (!CudaAdmission.TryFit(CudaLoraWeights.PlannedBytes(window, config), out _))
        {
            // Short of VRAM: drop the copies this forward does not use (re-staged on their next use); CudaLoraWeights.Stage then admits for real (#2140).
            foreach (var key in _staged.Keys.Where(k => !keep.Contains(k, ReferenceEqualityComparer.Instance)).ToArray())
            {
                _staged[key].Dispose();
                _staged.Remove(key);
            }
        }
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

    /// <summary>Selects a window <see cref="Prepare"/>d for this forward (a pointer flip), or stops applying one when null.</summary>
    /// <param name="window">The adapter window (window-local layer indices), or null.</param>
    /// <exception cref="InvalidOperationException">The window was not prepared (a host bug: staging must never happen mid-forward).</exception>
    public void Select(ILoraAdapter? window)
    {
        if (window is null) { _active = null; _activeSite = null; return; }
        _active = _staged.TryGetValue(window, out var s) ? s
            : throw new InvalidOperationException($"LoRA window of '{window.Name}' was not prepared before the forward (#2143).");
        _activeSite = LoraModelSites.HasAny(window) ? _site?.Lookup(window) ?? throw new InvalidOperationException($"The model-site LoRA factors of '{window.Name}' were not staged before the forward (#2332).") : null;
    }

    /// <summary>Stages the window's embedding / LM-head factors (admitted against free VRAM) and sizes their F32 scratch; a no-op for a window without model-level sites.</summary>
    private void StageSites(ILoraAdapter window, CudaKernels kernels, int rows)
    {
        if (!LoraModelSites.HasAny(window)) return;
        _site ??= new CudaModelSiteLora(kernels) { DoraTables = DoraTables };
        _site.RequireKernels(nameof(CudaWindowLora), f16Activations: true);
        _site.Stage(window, rows);
    }

    /// <summary>The host's base tables for the DoRA norms of the model sites this window owns (#2333); null refuses a model-site magnitude by name.</summary>
    internal Func<string, CudaModelSiteLora.DoraTable?>? DoraTables { get; set; }

    /// <summary>Test seam: the model-site applier (mutants, launch count); null until a window with model-level sites was prepared.</summary>
    internal CudaModelSiteLora? ModelSiteForTest => _site;

    /// <summary>Adds the selected window's embedding delta to the F16 rows just gathered (#2332); a no-op when the window has no embedding site or at scale 0.</summary>
    /// <param name="tokenIdsDevice">Device int32 token ids.</param>
    /// <param name="hiddenF16">Device F16 hidden rows holding the base embeddings.</param>
    /// <param name="rows">Row count.</param>
    /// <param name="stream">This device's stream.</param>
    public void ApplyEmbedding(nint tokenIdsDevice, nint hiddenF16, int rows, nint stream)
    {
        if (_activeSite is { } w) _site!.ApplyEmbedding(w, tokenIdsDevice, hiddenF16, hiddenIsF16: true, rows, stream);
    }

    /// <summary>Adds the selected window's LM-head delta to the raw F16 logits (#2332); a no-op when the window has no head site or at scale 0.</summary>
    /// <param name="normedRows">Device F16 final-normed rows.</param>
    /// <param name="logitsF16">Device F16 logits rows.</param>
    /// <param name="rows">Row count.</param>
    /// <param name="stream">This device's stream.</param>
    public void ApplyHead(nint normedRows, nint logitsF16, int rows, nint stream)
    {
        if (_activeSite is { } w) _site!.ApplyHead(w, normedRows, logitsF16, f16: true, rows, stream);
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
        {
            _site?.Release(root);
            foreach (var key in _staged.Keys.Where(k => ReferenceEquals(LoraAdapterIdentity.Root(k), root)).ToArray())
            {
                _staged[key].Dispose();
                _staged.Remove(key);
            }
        }
    }

    /// <summary>Refuses, before any compute, a window entry with no hook, outside the window's layers, or a shape that differs from the base projection (no rank cap, #2140).</summary>
    /// <param name="window">The adapter window.</param>
    /// <param name="layerCount">Layers on this device.</param>
    /// <param name="weights">This device's weights (per-layer projection dims).</param>
    /// <param name="vocab">Vocabulary size when this window applies the model-level sites (<paramref name="hidden"/> too); -1 (the default) keeps refusing them by name.</param>
    /// <param name="hidden">Hidden size, with <paramref name="vocab"/>.</param>
    public static void Validate(ILoraAdapter window, int layerCount, CudaWeights weights, int vocab = -1, int hidden = -1)
    {
        if (vocab > 0 && hidden > 0)
            LoraModelSites.Require(window, nameof(CudaWindowLora), vocab, hidden, ModelSiteSupport.BothWithDora);   // #2332: shapes, F16-stageable dtypes; DoRA g at the two sites (#2333)
        DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(window, nameof(CudaWindowLora), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // #2171: the window forwards HasDora; the delta kernels have no per-output scale
        var entries = window.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"LoRA adapter '{window.Name}' cannot enumerate its sites; the layer window validates every site before compute.");
        foreach (var (layer, proj, region, w) in entries)
        {
            if (vocab > 0 && hidden > 0 && LoraModelSites.IsModelSiteEntry(layer)) continue;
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
        if (!weights.TryGet(layer, proj, out nint aF16, out nint bF16, out int inputDim, out int outputDim, out int rank, out float scale)) return;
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
        _active = null; _activeSite = null;
        _site?.Dispose();
        foreach (var s in _staged.Values) s.Dispose();
        _staged.Clear();
    }
}
