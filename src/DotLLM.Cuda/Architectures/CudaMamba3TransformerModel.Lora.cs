using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Runtime LoRA for the CUDA Mamba-3 host (#2164, epic #2143), matching the CPU <see cref="Mamba3TransformerModel"/> exactly (site contract <see cref="Mamba3Lora"/>): the delta
/// <c>y += (alpha / rank) A (B x)</c> joins the F32 <c>in_proj</c> GEMM output (before the host split, dt / B / C preprocessing, data RoPE and the scan) and the <c>out_proj</c> GEMM output.
/// Factors are resident as F16 (<see cref="CudaLoraWeightsF16"/>) and read directly by the fused low-rank kernel (<see cref="CudaKernels.LaunchLoraDeltaF16"/>, #2110): widened in registers,
/// F32 accumulate, F32 stage-1 tmp by default (<c>DOTLLM_LORA_TMP=bf16</c> opts in), through the shared <see cref="CudaMoeLoraHook.ApplySite"/>; no F32 widen scratch, no host sync, the
/// base weights untouched. Recurrent state is the caller's <see cref="CudaMamba3StateCache"/> or an ephemeral one; the adapter is never part of it. This model has no decode CUDA graph.
/// <b>Build-verified only on the dev host (no NVIDIA GPU).</b>
/// </summary>
public sealed unsafe partial class CudaMamba3TransformerModel
{
    private CudaMoeLoraHook? _lora;          // the active adapter's hook while a forward runs
    private CudaMoeLoraHook? _loraStaged;    // cached staging of the last adapter (re-used while the same adapter object is passed)
    private ILoraAdapter? _loraValidated;

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <summary>Test seam: a deliberately wrong delta (mutants); <see cref="CudaMoeLoraHook.Mutant.None"/> in production.</summary>
    internal CudaMoeLoraHook.Mutant LoraMutation { get; set; }

    /// <summary>Test seam (mutant): a site name (<c>in_proj</c> or <c>out_proj</c>) whose delta is skipped on every layer; null in production.</summary>
    internal string? LoraSkipSite { get; set; }

    /// <summary>Test seam: stage-1 tmp storage (true = BF16, false = F32); null follows <c>DOTLLM_LORA_TMP</c>.</summary>
    internal bool? LoraTmpBf16Override { get; set; }

    /// <summary>The staged hook of the last adapter, for tests (applied-site counts); null before the first adapter forward.</summary>
    internal CudaMoeLoraHook? StagedLoraHook => _loraStaged;

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        LoraDora.RequireNone(adapter, nameof(CudaMamba3TransformerModel));   // DoRA is not additive: refused by name, first, before any field is read (#2171)
        if (ReferenceEquals(adapter, _loraValidated)) return;
        Mamba3Lora.Validate(adapter, nameof(CudaMamba3TransformerModel), _numLayers,
            proj => proj == "in_proj" ? (Config.HiddenSize, _m3.InputProjectionDim) : (_m3.DInner, Config.HiddenSize));
        _loraValidated = adapter;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => adapter is null ? Forward(tokenIds, positions, deviceId, kvCache) : ForwardWithAdapter(tokenIds, positions, deviceId, state: null, adapter);

    /// <summary>
    /// Forward over an optional caller-owned recurrent state (null = a fresh ephemeral sequence) with an optional adapter, admitted whole before any device work. A state advanced
    /// here belongs to the adapter that advanced it; the engine never shares one across requests.
    /// </summary>
    public ITensor ForwardWithAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, CudaMamba3StateCache? state, ILoraAdapter? adapter)
    {
        if (adapter is null)
            return state is null ? Forward(tokenIds, positions, deviceId, kvCache: null) : Forward(tokenIds, positions, deviceId, state);
        ObjectDisposedException.ThrowIf(_disposed, this);
        RequireAdapterAcceptable(adapter);   // before any device work or state change (cached per adapter)
        _context.MakeCurrent();
        if (!_kernels.HasLoraDeltaF16)
            throw new NotSupportedException("CUDA Mamba-3: lora_delta_f16.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        if (!ReferenceEquals(_loraStaged?.Source, adapter))
        {
            _loraStaged?.Dispose();
            _loraStaged = null;
            _loraStaged = new CudaMoeLoraHook(adapter, numExperts: 1);
        }
        _loraStaged.TmpBf16Override = LoraTmpBf16Override;
        _loraStaged.Mutation = LoraMutation;
        _lora = _loraStaged;
        try { return state is null ? Forward(tokenIds, positions, deviceId, kvCache: null) : Forward(tokenIds, positions, deviceId, state); }
        finally { _lora = null; }
    }

    /// <summary>Adds the active adapter's delta for (<paramref name="layer"/>, <paramref name="proj"/>) to <paramref name="y"/> after its base GEMM; a no-op without an adapter.</summary>
    private void ApplyLoraSite(int layer, string proj, nint x, nint y, int rows)
    {
        if (_lora is not { } lora || proj == LoraSkipSite) return;
        lora.Layer = layer;
        lora.ApplySite(_kernels, _stream.Handle, proj, x, y, rows);
    }

    private void DisposeLora()
    {
        _loraStaged?.Dispose();
        _loraStaged = null;
        _lora = null;
        _loraValidated = null;
    }
}
