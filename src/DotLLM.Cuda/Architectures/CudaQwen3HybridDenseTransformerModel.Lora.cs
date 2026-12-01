using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Runtime LoRA for the CUDA Qwen3.5 hybrid (Bonsai 2 / 2.5), issue #2097; the mirror of the CPU and Vulkan models. Factors are resident as F16
/// (<see cref="CudaLoraWeightsF32"/>), widened per site into a small F32 scratch; the delta is two F32 cuBLAS GEMMs (F32 accumulate) after the
/// base projection of each adapted site, on the activation before any Hadamard rotation; the packed base weights are untouched. A scale of 0 leaves <c>y</c>
/// bit-identical (cuBLAS <c>beta = 1</c>, <c>alpha = 0</c>). Anything that would bypass the delta is disabled while an adapter is active: the decode CUDA graph
/// (<c>DecodeGraphEligible</c>) and the MTP/DFlash speculation (the engine does not speculate with an adapter, and a verify here refuses one).
/// <b>Build-verified only on the dev host (no NVIDIA GPU); run the CUDA tests listed in the PR before merging.</b>
/// </summary>
public sealed unsafe partial class CudaQwen3HybridDenseTransformerModel
{
    private ILoraAdapter? _lora;
    private CudaLoraWeightsF32? _loraWeights;
    private nint _loraTmp;            // [rows, rank] F32
    private long _loraTmpFloats;
    private nint _loraWidenA, _loraWidenB;   // F32 widen scratch of ONE site's factors: rank * MaxDim floats each
    private long _loraWidenFloats;
    private ILoraAdapter? _loraValidated;

    private ITensor ForwardWithAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
        ILoraAdapter? adapter, IMtpState? mtpState, bool lastTokenLogitsOnly)
    {
        if (adapter is null) return ForwardCore(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly, mtpState);
        if (mtpState is not null)
            throw new NotSupportedException("CUDA Qwen3.5 hybrid: the MTP/DFlash verify forwards do not apply a LoRA adapter; run the request without MTP.");
        _context.MakeCurrent();
        ValidateLoraAdapter(adapter);
        if (!ReferenceEquals(_loraWeights?.Source, adapter))
        {
            _loraWeights?.Dispose();
            _loraWeights = CudaLoraWeightsF32.Stage(adapter);
        }
        long need = (long)tokenIds.Length * adapter.Rank;
        if (_loraTmp == 0 || _loraTmpFloats < need)
        {
            if (_loraTmp != 0) CudaDriverApi.cuMemFree_v2(_loraTmp);
            CudaDriverApi.cuMemAlloc_v2(out _loraTmp, (nuint)(need * sizeof(float))).ThrowOnError();
            _loraTmpFloats = need;
        }
        long widen = (long)adapter.Rank * _loraWeights.MaxDim;
        if (_loraWidenA == 0 || _loraWidenFloats < widen)
        {
            if (_loraWidenA != 0) { CudaDriverApi.cuMemFree_v2(_loraWidenA); CudaDriverApi.cuMemFree_v2(_loraWidenB); }
            CudaDriverApi.cuMemAlloc_v2(out _loraWidenA, (nuint)(widen * sizeof(float))).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out _loraWidenB, (nuint)(widen * sizeof(float))).ThrowOnError();
            _loraWidenFloats = widen;
        }
        _lora = adapter;
        try { return ForwardCore(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly, mtpState: null); }
        finally { _lora = null; }
    }

    /// <summary>Every adapted site must exist on that layer kind with the base projection's shape (checked before anything is enqueued).</summary>
    private void ValidateLoraAdapter(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _loraValidated)) return;
        var entries = adapter.EnumerateWeights()
            ?? throw new NotSupportedException($"LoRA adapter '{adapter.Name}' cannot enumerate its sites; the Qwen3.5 hybrid validates every site before compute.");
        var kinds = _layout.LayerKind;
        foreach (var (layer, proj, region, w) in entries)
        {
            if (region != LoraRegion.Any)
                throw new NotSupportedException($"LoRA adapter '{adapter.Name}': region-scoped entries ('{proj}', {region}) are not supported by the Qwen3.5 hybrid.");
            if ((uint)layer >= (uint)_layers.Length)
                throw new ArgumentException($"LoRA adapter '{adapter.Name}' targets layer {layer}; the model has {_layers.Length} layers.");
            ref readonly DeviceLayer lw = ref _layers[layer];
            bool gdn = kinds[layer] == HybridLayerKind.GatedDeltaNet;
            (int inDim, int outDim) = proj switch
            {
                "in_proj_qkv" when gdn => (lw.Gdn!.Value.QkvInputDim, lw.Gdn.Value.QkvOutputDim),
                "in_proj_z" when gdn => (lw.Gdn!.Value.GateInputDim, lw.Gdn.Value.GateOutputDim),
                "in_proj_a" when gdn => (lw.Gdn!.Value.AlphaInputDim, lw.Gdn.Value.AlphaOutputDim),
                "in_proj_b" when gdn => (lw.Gdn!.Value.BetaInputDim, lw.Gdn.Value.BetaOutputDim),
                "out_proj" when gdn => (lw.Gdn!.Value.OutInputDim, lw.Gdn.Value.OutOutputDim),
                "q_proj" when !gdn => (lw.FullAttn!.Value.QInputDim, lw.FullAttn.Value.QOutputDim),
                "k_proj" when !gdn => (lw.FullAttn!.Value.KInputDim, lw.FullAttn.Value.KOutputDim),
                "v_proj" when !gdn => (lw.FullAttn!.Value.VInputDim, lw.FullAttn.Value.VOutputDim),
                "o_proj" when !gdn => (lw.FullAttn!.Value.OInputDim, lw.FullAttn.Value.OOutputDim),
                "gate_proj" => (lw.GateInputDim, lw.GateOutputDim),
                "up_proj" => (lw.UpInputDim, lw.UpOutputDim),
                "down_proj" => (lw.DownInputDim, lw.DownOutputDim),
                _ => throw new NotSupportedException(
                    $"LoRA adapter '{adapter.Name}': '{proj}' is not an adaptable site on layer {layer} ({(gdn ? "Gated DeltaNet" : "full attention")}) of the Qwen3.5 hybrid."),
            };
            if (w.InputDim != inDim || w.OutputDim != outDim)
                throw new ArgumentException(
                    $"LoRA adapter '{adapter.Name}' layer {layer} '{proj}' is {w.InputDim}x{w.OutputDim}; the base projection is {inDim}x{outDim}.");
        }
        _loraValidated = adapter;
    }

    /// <summary><c>y += scale * (x B^T) A^T</c> for one site when the active adapter targets it (all operands F32 on device, stream-ordered after the base projection).</summary>
    private void ApplyLoraF32(int layer, string proj, nint x, nint y, int seqLen)
    {
        if (_lora is null || _loraWeights is null) return;
        if (!_loraWeights.TryGet(layer, proj, out nint a, out nint b, out int inDim, out int outDim)) return;
        int rank = _loraWeights.Rank;
        nint s = _stream.Handle;
        int passes = LoraMutCuda == LoraMutantCuda.ApplyTwice ? 2 : 1;
        if (LoraMutCuda == LoraMutantCuda.SkipAll) return;
        for (int p = 0; p < passes; p++)
        {
            _kernels.LaunchConvertF16ToF32(b, _loraWidenB, rank * inDim, s);                                            // widen this site's F16 factors
            _kernels.LaunchConvertF16ToF32(a, _loraWidenA, outDim * rank, s);
            CudaGemm.LinearF32(_cublas.Handle, x, _loraWidenB, _loraTmp, seqLen, inDim, rank, s);                      // tmp[seqLen, rank] = x B^T
            CudaGemm.LinearF32Accum(_cublas.Handle, _loraTmp, _loraWidenA, y, seqLen, rank, outDim, _loraWeights.Scale, s);   // y += scale * tmp A^T
        }
    }

    /// <summary>Test seam (mutants), default none.</summary>
    internal enum LoraMutantCuda { None, ApplyTwice, SkipAll }

    internal LoraMutantCuda LoraMutCuda { get; set; }

    private void DisposeLora()
    {
        _loraWeights?.Dispose();
        if (_loraTmp != 0) { CudaDriverApi.cuMemFree_v2(_loraTmp); _loraTmp = 0; }
        if (_loraWidenA != 0) { CudaDriverApi.cuMemFree_v2(_loraWidenA); CudaDriverApi.cuMemFree_v2(_loraWidenB); _loraWidenA = _loraWidenB = 0; }
    }
}
