using DotLLM.Core.Lora;

namespace DotLLM.Cuda;

/// <summary>Runtime LoRA on the CUDA MLA attention path (#2143): the per-adapter hook and the per-site admission check. See <see cref="CudaMlaLoraHook"/>.</summary>
public sealed unsafe partial class CudaTransformerModel
{
    private CudaMlaLoraHook? _mlaLora;                             // the hook of the last adapter forward (a view of the cache below)
    private const int MlaLoraCacheSize = 4;                        // staged adapters kept, so adapters alternating in a batch do not re-stage on every switch
    private readonly List<CudaMlaLoraHook> _mlaLoraCache = [];     // most recent last

    /// <summary>Test seam (mutants) applied to the MLA LoRA hook of every forward; <see cref="CudaMlaLoraHook.Mutant.None"/> in production.</summary>
    internal CudaMlaLoraHook.Mutant MlaLoraMutation { get; set; }

    /// <summary>Test seam: overrides the stage-1 tmp storage of the MLA LoRA hook (true = BF16, false = F32); null follows <c>DOTLLM_LORA_TMP</c> (BF16 unless it is <c>f32</c>).</summary>
    internal bool? MlaLoraTmpBf16Override { get; set; }

    /// <summary>The MLA LoRA hook of the last adapter forward (null before one, and on non-MLA models). Lets a test prove the hook was reached.</summary>
    internal CudaMlaLoraHook? MlaLoraHook => _mlaLora;

    /// <summary>Number of MLA hook stagings so far (a cache miss each): lets a test prove that alternating adapters do not re-stage.</summary>
    internal long MlaLoraStagings { get; private set; }

    /// <summary>
    /// The hook for <paramref name="adapter"/>: its MLA attention sites staged as F16 factors on first use and kept for the next <see cref="MlaLoraCacheSize"/> distinct adapters
    /// (least recently used evicted), so requests that alternate adapters in a batch reuse their staging. The cache holds the adapter object, so an unloaded adapter stays alive
    /// until it is evicted or the model is disposed.
    /// </summary>
    private CudaMlaLoraHook GetMlaLoraHook(ILoraAdapter adapter)
    {
        int at = _mlaLoraCache.FindIndex(h => ReferenceEquals(h.Source, adapter));
        if (at < 0)
        {
            _mlaLoraCache.Add(new CudaMlaLoraHook(adapter));
            _loraReleased.Watch(adapter);   // #2143: freed when the registry releases it
            MlaLoraStagings++;
            if (_mlaLoraCache.Count > MlaLoraCacheSize)
            {
                _stream.Synchronize();   // a batch defers its sync: queued launches of an earlier request may still read the evicted hook's factors and tmp
                _mlaLoraCache[0].Dispose();
                _mlaLoraCache.RemoveAt(0);
            }
        }
        else if (at != _mlaLoraCache.Count - 1)
        {
            var hit = _mlaLoraCache[at]; _mlaLoraCache.RemoveAt(at); _mlaLoraCache.Add(hit);
        }
        _mlaLora = _mlaLoraCache[^1];
        _mlaLora.Mutation = MlaLoraMutation;
        _mlaLora.TmpBf16Override = MlaLoraTmpBf16Override;
        return _mlaLora;
    }

    /// <summary>Test seam: sites the dense path staged for the last adapter (on an MLA model: the dense FFN sites only, the attention sites live in the MLA hook).</summary>
    internal int DenseLoraSiteCount => _cudaLora?.SiteCount ?? 0;

    private void DisposeMlaLora()
    {
        foreach (var h in _mlaLoraCache) h.Dispose();
        _mlaLoraCache.Clear();
        _mlaLora = null;
    }

    /// <summary>
    /// Stages the sites of <paramref name="adapter"/> the dense path applies (<see cref="ApplyLoraDeltaDevice"/>). On an MLA model the attention names (q_proj, o_proj) belong
    /// to <see cref="CudaMlaLoraHook"/> and are staged there only, so no factor is resident twice.
    /// </summary>
    private CudaLoraWeights StageDenseLora(ILoraAdapter adapter)
        => CudaLoraWeights.Stage(adapter, Config, _kernels, _stream.Handle, _weights.MlaLayers is null ? null : static p => !CudaMlaLoraHook.IsSite(p));

    private static bool IsMlaAttentionProj(string proj)
        => proj is "q_proj" or "k_proj" or "v_proj" or "o_proj" || CudaMlaLoraHook.IsSite(proj);

    /// <summary>Why an adapter entry <paramref name="proj"/> of <paramref name="layer"/> has no apply site on THIS model's MLA attention (or null when it has one); see <see cref="CudaMlaLoraHook.SiteRefusal"/>.</summary>
    private string? MlaSiteRefusal(int layer, string proj, int inputDim, int outputDim)
    {
        var mla = _weights.MlaLayers!;
        if ((uint)layer >= (uint)mla.Length) return "no such MLA layer";
        ref readonly var l = ref mla[layer];
        return CudaMlaLoraHook.SiteRefusal(proj, inputDim, outputDim, l.HiddenSize, l.QLoraRank, l.QTotalElems, l.KvLoraRank, l.KvAOutElems, l.KvBOutElems, l.OInputDim);
    }
}
