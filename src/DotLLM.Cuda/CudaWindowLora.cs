using DotLLM.Core.Lora;
using DotLLM.Core.Models;

namespace DotLLM.Cuda;

/// <summary>
/// Runtime LoRA for a CUDA layer window that runs the plain dense FP16 layer loop (a pipeline stage, or the CUDA half of the Vulkan+CUDA hybrid) (#2143).
/// The window's adapter has layer indices local to the window (a <see cref="LayerWindowLoraAdapter"/>); its F16 factors are staged on THIS device only, so each
/// GPU holds just the factors of the layers it runs. The delta <c>y += scale (x B) A</c> is added after q/k/v/o and dense gate/up/down, like <see cref="CudaTransformerModel"/>.
/// </summary>
internal sealed unsafe class CudaWindowLora : IDisposable
{
    private CudaLoraWeights? _weights;

    /// <summary>True while a forward runs with the adapter.</summary>
    public bool Active { get; private set; }

    /// <summary>Selects <paramref name="window"/> for the next forwards on this device (staging its factors on a change), or stops applying one when null.</summary>
    /// <param name="window">The adapter window (window-local layer indices), or null.</param>
    /// <param name="config">Model config (staging walks its layer count).</param>
    /// <param name="kernels">This device's kernels.</param>
    /// <param name="stream">This device's stream.</param>
    public void Select(ILoraAdapter? window, ModelConfig config, CudaKernels kernels, nint stream)
    {
        if (window is null) { Active = false; return; }
        if (!ReferenceEquals(_weights?.Source, window))
        {
            var staged = CudaLoraWeights.Stage(window, config, kernels, stream);   // stage first: a throw leaves the previous factors live
            var old = _weights;
            _weights = staged;
            old?.Dispose();
        }
        Active = true;
    }

    /// <summary>Refuses, before any compute, a window entry with no hook, outside the window's layers, or with a shape that differs from the base projection.</summary>
    /// <param name="window">The adapter window.</param>
    /// <param name="layerCount">Layers on this device.</param>
    /// <param name="weights">This device's weights (per-layer projection dims).</param>
    public static void Validate(ILoraAdapter window, int layerCount, CudaWeights weights)
    {
        DotLLM.Core.Lora.LoraDora.RequireNone(window, nameof(CudaWindowLora));   // #2171: the window forwards HasDora; the delta kernels have no per-output scale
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

    /// <summary>Adds the delta of (<paramref name="layer"/>, <paramref name="proj"/>) to <paramref name="yDev"/> when the window targets it.</summary>
    /// <param name="layer">Window-local layer.</param>
    /// <param name="proj">Projection name.</param>
    /// <param name="xDev">FP16 input [seqLen, inputDim].</param>
    /// <param name="yDev">FP16 output [seqLen, outputDim] accumulated into.</param>
    /// <param name="seqLen">Rows.</param>
    /// <param name="state">This device's forward state (the FP16 tmp).</param>
    /// <param name="stream">This device's stream.</param>
    /// <param name="cublas">This device's cuBLAS handle.</param>
    public void Apply(int layer, string proj, nint xDev, nint yDev, int seqLen, CudaForwardState state, nint stream, nint cublas)
    {
        if (!Active || _weights is null) return;
        if (!_weights.TryGet(layer, proj, out nint aF16, out nint bF16, out int inputDim, out int outputDim)) return;
        int rank = _weights.Rank;
        if (rank > CudaForwardState.MaxLoraRank)
            throw new InvalidOperationException($"LoRA rank {rank} exceeds the device delta rank cap ({CudaForwardState.MaxLoraRank}).");
        float scale = _weights.Scale;
        nint tmp = state.LoraTmp;   // [seqLen, MaxLoraRank] FP16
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
        _weights?.Dispose();
        _weights = null;
    }
}
