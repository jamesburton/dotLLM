using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// Runtime LoRA on the CUDA F32 dense forward (<c>ForwardGemmaF32</c>: Gemma 1 / 2 / 3, OLMo 2, SmolLM3, Granite with non-foldable scalars), issue #2160.
/// The factors are resident as F16 (<see cref="CudaLoraWeightsF16"/>) and read directly by the fused two-stage low-rank kernel
/// (<see cref="CudaKernels.LaunchLoraDeltaF16"/>, #2110) against the F32 activations: widened in registers, F32 accumulate, no F32 widen scratch of the factors, any rank.
/// The delta joins each projection output before the QK-norm, RoPE, GeGLU / SwiGLU, post-norm and residual scale (the same place as the CPU model).
/// This forward has no CUDA graph and no fused decode route, so there is nothing to bypass while an adapter is active.
/// <b>Build-verified only on the dev host (no NVIDIA GPU); run the CUDA tests listed in the PR.</b>
/// </summary>
public sealed unsafe partial class CudaTransformerModel
{
    private CudaLoraWeightsF16? _loraF16;
    private nint _loraTmpF32Dense;          // [rows, rank], F32 or BF16 (DOTLLM_LORA_TMP)
    private long _loraTmpF32DenseBytes;
    private static bool? s_loraTmpBf16Dense;

    /// <summary>Same parser and variable as the Qwen3.5 hybrid (<c>DOTLLM_LORA_TMP</c>), so a default change there applies here.</summary>
    private static bool LoraTmpBf16Dense => s_loraTmpBf16Dense ??=
        Architectures.CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP"));

    /// <summary>Test seam: store the stage-1 tmp as BF16 (true) or F32 (false); null follows <c>DOTLLM_LORA_TMP</c>.</summary>
    internal bool? LoraTmpBf16DenseOverride { get; set; }

    /// <summary>Test seam (mutants), default none.</summary>
    internal enum LoraMutantF32Dense { None, SkipAll, SkipOProj, WrongLayer, DropScale }

    internal LoraMutantF32Dense LoraMutF32Dense { get; set; }

    /// <summary>Every adapted site must be q/k/v/o or gate/up/down on a layer of the model with the base projection's shape; checked before anything is enqueued.</summary>
    private void ValidateF32DenseAdapter(ILoraAdapter adapter)
    {
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}' cannot enumerate its sites, so it cannot be checked against this model; refusing it rather than risk dropping entries.");
        List<string>? bad = null;
        foreach (var (layer, proj, region, w) in entries)
        {
            if (LoraModelSites.IsModelSiteEntry(layer)) continue;   // the embedding / LM-head sites: admitted by LoraModelSites.Require, applied by CudaModelSiteLora (#2332)
            string? why = null;
            if (region != LoraRegion.Any) why = "region-scoped entries are not supported";
            else if ((uint)layer >= (uint)_weights.Layers.Length) why = $"the model has {_weights.Layers.Length} layers";
            else
            {
                ref readonly var lw = ref _weights.Layers[layer];
                (int inDim, int outDim)? dims = proj switch
                {
                    "q_proj" => (lw.QInputDim, lw.QOutputDim),
                    "k_proj" => (lw.KInputDim, lw.KOutputDim),
                    "v_proj" => (lw.VInputDim, lw.VOutputDim),
                    "o_proj" => (lw.OInputDim, lw.OOutputDim),
                    "gate_proj" => (lw.GateInputDim, lw.GateOutputDim),
                    "up_proj" => (lw.UpInputDim, lw.UpOutputDim),
                    "down_proj" => (lw.DownInputDim, lw.DownOutputDim),
                    _ => null,
                };
                if (dims is null) why = "not an adaptable projection on the CUDA F32 dense forward (q/k/v/o and gate/up/down only)";
                else if (w.InputDim != dims.Value.inDim || w.OutputDim != dims.Value.outDim)
                    why = $"factor shape {w.InputDim}x{w.OutputDim} differs from the base projection {dims.Value.inDim}x{dims.Value.outDim} (input x output)";
            }
            if (why is not null) (bad ??= []).Add($"layer {layer} '{proj}' ({why})");
        }
        if (bad is not null)
            throw new LoraNotSupportedException(
                $"LoRA '{adapter.Name}': {nameof(CudaTransformerModel)} cannot apply these adapter sites: {string.Join("; ", bad.Take(8))}{(bad.Count > 8 ? $"; and {bad.Count - 8} more" : "")}. "
                + "The adapter is refused rather than partly applied.");
    }

    /// <summary>Stages the F16 factors (replacing the previous adapter's only after the new ones are live) and sizes the stage-1 tmp for <paramref name="rows"/> rows.</summary>
    private void StageF32DenseLora(ILoraAdapter adapter, int rows)
    {
        if (!_kernels.HasLoraDeltaF16)
            throw new NotSupportedException("CUDA F32 dense forward LoRA: lora_delta_f16.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        if (_loraReleased is { IsEmpty: false }) DrainReleasedLora();   // #2143: a released adapter's copy goes first, on this model's thread
        if (!ReferenceEquals(_loraF16?.Source, adapter))
        {
            var staged = CudaLoraWeightsF16.Stage(adapter, static p => !CudaModelSiteLora.IsModelSite(p));   // the model-level sites are staged once by CudaModelSiteLora (#2332); if it throws, the previous adapter is still live
            var old = _loraF16;
            _loraF16 = staged;
            old?.Dispose();
            _loraReleased?.Watch(adapter);   // #2143: freed when the registry releases it
        }
        long needBytes = (long)rows * adapter.Rank * ((LoraTmpBf16DenseOverride ?? LoraTmpBf16Dense) ? sizeof(ushort) : sizeof(float));
        if (_loraTmpF32Dense == 0 || _loraTmpF32DenseBytes < needBytes)
        {
            CudaAdmission.EnsureFits($"LoRA rank-{adapter.Rank} stage-1 scratch for {rows} tokens", needBytes,
                remedies: "Use a lower-rank adapter, a shorter prompt, or free GPU memory");   // #2143: no rank cap, so refused before the old tmp is touched
            if (_loraTmpF32Dense != 0) CudaDriverApi.cuMemFree_v2(_loraTmpF32Dense);
            _loraTmpF32Dense = 0; _loraTmpF32DenseBytes = 0;
            CudaDriverApi.cuMemAlloc_v2(out _loraTmpF32Dense, (nuint)needBytes).ThrowOnError();
            _loraTmpF32DenseBytes = needBytes;
        }
    }

    /// <summary>
    /// Admits the device memory a batch's adapters need on the F32 dense forward before any of its requests runs (#2131 review; the twin of <c>AdmitBatchLora</c>). The
    /// requests run one at a time and <see cref="StageF32DenseLora"/> stages a new adapter's factors BEFORE releasing the previous one's, so the factor peak is walked in
    /// request order; the stage-1 tmp is counted at its largest size when it has to grow. A refusal leaves every request of the batch un-run.
    /// </summary>
    private void AdmitBatchF32DenseLora(IReadOnlyList<SequenceForwardRequest> requests)
    {
        int tmpElem = (LoraTmpBf16DenseOverride ?? LoraTmpBf16Dense) ? sizeof(ushort) : sizeof(float);
        ILoraAdapter? staged = _loraF16?.Source;
        long stagedBytes = _loraF16?.DeviceBytes ?? 0, extra = 0, peak = 0, tmp = 0;
        int adapters = 0;
        foreach (var r in requests)
        {
            if (r.Adapter is not { } a || LoraScale.IsZero(a)) continue;   // a zero-scale adapter runs the base forward: nothing is staged
            adapters++;
            tmp = Math.Max(tmp, (long)r.TokenIds.Length * a.Rank * tmpElem);
            if (ReferenceEquals(staged, a)) continue;
            long bytes = CudaLoraWeightsF16.PlannedBytes(a, static p => !CudaModelSiteLora.IsModelSite(p));
            extra += bytes;                 // the new factors, while the previous adapter's are still resident
            peak = Math.Max(peak, extra);
            extra -= stagedBytes;           // then the previous adapter's are released
            staged = a; stagedBytes = bytes;
        }
        if (adapters == 0) return;
        long tmpGrowth = tmp > _loraTmpF32DenseBytes ? tmp : 0;
        CudaAdmission.EnsureFits($"LoRA staging of a {adapters}-request adapter batch (F32 dense forward)", peak + tmpGrowth,
            remedies: "Use lower-rank adapters, fewer distinct adapters per batch, or free GPU memory");
    }

    /// <summary><c>y += scale * (x B^T) A^T</c> for one site when the active adapter targets it, stream-ordered after the base projection.</summary>
    private void ApplyLoraF32(int layer, string proj, nint x, nint y, int seqLen)
    {
        if (_loraF16 is null || LoraMutF32Dense == LoraMutantF32Dense.SkipAll) return;
        if (LoraMutF32Dense == LoraMutantF32Dense.SkipOProj && proj == "o_proj") return;
        int siteLayer = LoraMutF32Dense == LoraMutantF32Dense.WrongLayer ? layer ^ 1 : layer;
        if (!_loraF16.TryGet(siteLayer, proj, out nint a, out nint b, out int inDim, out int outDim, out int rank, out float scale)) return;
        if (scale == 0f) return;   // y stays bit-identical (y + 0 would turn -0 into +0)
        if (LoraMutF32Dense == LoraMutantF32Dense.DropScale) scale = 1f;
        _kernels.LaunchLoraDeltaF16(x, b, a, _loraTmpF32Dense, y, seqLen, inDim, outDim, rank, scale, _stream.Handle,
            rank, LoraTmpBf16DenseOverride ?? LoraTmpBf16Dense);
    }

    private void DisposeF32DenseLora()
    {
        _loraF16?.Dispose();
        _loraF16 = null;
        if (_loraTmpF32Dense != 0) { CudaDriverApi.cuMemFree_v2(_loraTmpF32Dense); _loraTmpF32Dense = 0; }
    }
}
