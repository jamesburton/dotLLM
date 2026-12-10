using DotLLM.Core.Lora;

namespace DotLLM.Cuda;

/// <summary>Runtime LoRA on the CUDA MLA attention path (#2143): the per-adapter hook and the per-site admission check. See <see cref="CudaMlaLoraHook"/>.</summary>
public sealed unsafe partial class CudaTransformerModel
{
    private CudaMlaLoraHook? _mlaLora;

    /// <summary>Test seam (mutants) applied to the MLA LoRA hook of every forward; <see cref="CudaMlaLoraHook.Mutant.None"/> in production.</summary>
    internal CudaMlaLoraHook.Mutant MlaLoraMutation { get; set; }

    /// <summary>Test seam: overrides the stage-1 tmp storage of the MLA LoRA hook (true = BF16); null follows <c>DOTLLM_LORA_TMP</c>.</summary>
    internal bool? MlaLoraTmpBf16Override { get; set; }

    /// <summary>The MLA LoRA hook of the last adapter forward (null before one, and on non-MLA models). Lets a test prove the hook was reached.</summary>
    internal CudaMlaLoraHook? MlaLoraHook => _mlaLora;

    /// <summary>The hook for <paramref name="adapter"/> (staged as F16 factors on first use, re-staged when the adapter changes).</summary>
    private CudaMlaLoraHook GetMlaLoraHook(ILoraAdapter adapter)
    {
        if (_mlaLora is null || !ReferenceEquals(_mlaLora.Source, adapter))
        {
            _mlaLora?.Dispose();
            _mlaLora = new CudaMlaLoraHook(adapter);
        }
        _mlaLora.Mutation = MlaLoraMutation;
        _mlaLora.TmpBf16Override = MlaLoraTmpBf16Override;
        return _mlaLora;
    }

    private static bool IsMlaAttentionProj(string proj)
        => proj is "q_proj" or "k_proj" or "v_proj" or "o_proj" || CudaMlaLoraHook.IsSite(proj);

    /// <summary>Why an adapter entry <paramref name="proj"/> of <paramref name="layer"/> has no apply site on THIS model's MLA attention (or null when it has one); see <see cref="CudaMlaLoraHook.SiteRefusal"/>.</summary>
    private string? MlaSiteRefusal(int layer, string proj, int inputDim, int outputDim)
    {
        if (_kernels is { HasLoraDeltaF16Io: false }) return "the F16-activation LoRA kernel (lora_delta_f16io.ptx) is not in the PTX directory: rebuild the PTX";
        var mla = _weights.MlaLayers!;
        if ((uint)layer >= (uint)mla.Length) return "no such MLA layer";
        ref readonly var l = ref mla[layer];
        return CudaMlaLoraHook.SiteRefusal(proj, inputDim, outputDim, l.HiddenSize, l.QLoraRank, l.QTotalElems, l.KvLoraRank, l.KvAOutElems, l.KvBOutElems, l.OInputDim);
    }
}
