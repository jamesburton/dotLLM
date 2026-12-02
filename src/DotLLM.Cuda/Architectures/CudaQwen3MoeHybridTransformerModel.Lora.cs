using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Runtime LoRA for the CUDA Qwen3.5 / 3.6 MoE hybrid (#2108), matching the CPU <see cref="Qwen3MoeHybridTransformerModel"/> exactly: only the routed-expert
/// projections <c>mlp.experts.{j}.{gate,up,down}_proj</c> carry an adapter, scale <c>alpha / rank</c>, delta added to each expert's gate / up GEMM output
/// (before SwiGLU) and down GEMM output; the shared expert, router, GDN and attention are not adaptable and an adapter with any such entry is refused whole
/// (<see cref="Qwen3MoeHybridLora.RequireExpertSitesOnly"/>, #2121). Factors are resident as F16 (<see cref="CudaLoraWeightsF16"/>, the #2101 approach) and the
/// delta is two F32 cuBLAS GEMMs per site (<see cref="CudaMoeLoraHook"/>); it can move to the fused low-rank kernel later without changing this contract.
/// While an adapter is active the MoE layer takes the per-expert loop (no device-routed decode, no bucketed prefill, no grouped GEMV). There is no decode graph.
/// <b>Build-verified only on the dev host (no NVIDIA GPU).</b>
/// </summary>
public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel
{
    private CudaMoeLoraHook? _moeLora;          // the active adapter's hook while a forward runs; null otherwise
    private CudaMoeLoraHook? _moeLoraStaged;    // cached staging of the last adapter (re-used while the same adapter object is passed)

    /// <summary>Applies a routed-expert runtime LoRA adapter (#2108); any other target is refused.</summary>
    public bool SupportsRuntimeLora => true;

    /// <summary>Test seam: a deliberately wrong delta (mutants); <see cref="CudaMoeLoraHook.Mutant.None"/> in production.</summary>
    internal CudaMoeLoraHook.Mutant LoraMutation { get; set; }

    /// <summary>The staged hook of the last adapter, for tests (mutants, applied-site counts); null before the first adapter forward.</summary>
    internal CudaMoeLoraHook? StagedLoraHook => _moeLoraStaged;

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, adapter, lastTokenLogitsOnly: false);

    private ITensor ForwardWithAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
        ILoraAdapter? adapter, bool lastTokenLogitsOnly)
    {
        if (adapter is null) return Forward(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly);
        ObjectDisposedException.ThrowIf(_disposed, this);
        ValidateLoraAdapter(adapter);   // before any device work or state change
        _context.MakeCurrent();
        if (!ReferenceEquals(_moeLoraStaged?.Source, adapter))
        {
            _moeLoraStaged?.Dispose();
            _moeLoraStaged = null;
            _moeLoraStaged = new CudaMoeLoraHook(adapter, MoeNumExperts());
        }
        _moeLora = _moeLoraStaged;
        try { return Forward(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly); }
        finally { _moeLora = null; }
    }

    private int MoeNumExperts()
    {
        for (int i = 0; i < _layers.Length; i++)
            if (_layers[i].Moe.NumExperts > 0) return _layers[i].Moe.NumExperts;
        throw new InvalidOperationException("The model has no routed-expert layer to adapt.");
    }

    /// <summary>
    /// Every entry must be a routed-expert site that exists on its layer with the expert projection's shape, checked before anything is staged or enqueued
    /// (an adapter with any other target is refused whole, naming the sites).
    /// </summary>
    private void ValidateLoraAdapter(ILoraAdapter adapter)
    {
        Qwen3MoeHybridLora.RequireExpertSitesOnly(adapter, nameof(CudaQwen3MoeHybridTransformerModel));
        if (adapter.Rank <= 0) throw new ArgumentException("LoRA rank must be positive.", nameof(adapter));
        int hidden = Config.HiddenSize;
        foreach (var (layer, proj, region, w) in adapter.EnumerateWeights()!)
        {
            string site = $"LoRA '{adapter.Name}' layer {layer} '{proj}'";
            if (region != LoraRegion.Any) throw new NotSupportedException($"{site}: region-scoped entries are not supported.");
            if ((uint)layer >= (uint)_layers.Length) throw new ArgumentException($"{site}: the model has {_layers.Length} layers.");
            ref readonly DeviceMoe moe = ref _layers[layer].Moe;
            if (moe.NumExperts == 0) throw new ArgumentException($"{site}: layer {layer} has no routed experts.");
            Qwen3MoeHybridLora.TryParseExpertSite(proj, out int expert, out string kind);
            if (expert >= moe.NumExperts) throw new ArgumentException($"{site}: expert {expert} is outside the layer's {moe.NumExperts} experts.");
            (int inDim, int outDim) = kind == "down_proj" ? (moe.IntermediateSize, hidden) : (hidden, moe.IntermediateSize);
            if (w.InputDim != inDim || w.OutputDim != outDim)
                throw new ArgumentException($"{site}: factor shape {w.InputDim}x{w.OutputDim} differs from the expert projection {inDim}x{outDim}.");
        }
    }

    private void DisposeLora()
    {
        _moeLoraStaged?.Dispose();
        _moeLoraStaged = null;
        _moeLora = null;
    }
}
