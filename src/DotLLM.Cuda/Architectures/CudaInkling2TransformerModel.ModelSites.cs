using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// The two MODEL-level LoRA sites of the CUDA Inkling 2 host (embedding and LM head; #2165, #2332 / #2333 / #2334), applied through the shared <see cref="CudaModelSiteLora"/> like every other CUDA host. The CPU reference
/// (<c>Inkling2TransformerModel</c>) and the Vulkan host define the order this host reproduces: the embedding delta joins the table row BEFORE the gain-ed token norm, the head delta joins the RAW F32 logits BEFORE the
/// final logit soft-cap. The factors are the model-site entries of the already-staged <see cref="CudaInkling2LoraAdapter.Weights"/> (resident F16, any rank, each site at its own rank and scale); a site whose scale is 0
/// launches nothing, so such an adapter runs the exact base kernels (bit-identical). DoRA at these sites (#2516) applies g = m / ||W0 + s B A|| (<see cref="CudaModelSiteLora.EnsureDora"/>, streamed from the GGUF table read in place, F16 on device) after the delta join, before the token norm (embedding) / before the soft-cap (head), as on the CPU host.
/// </summary>
public sealed unsafe partial class CudaInkling2TransformerModel
{
    private string? _ptxDir;
    private CudaKernels? _siteKernels;
    private CudaModelSiteLora? _modelSite;

    /// <summary>Test seam: the model-site applier (null until an adapter with a model site was staged). Its <see cref="CudaModelSiteLora.Mutation"/> selects a deliberately wrong delta.</summary>
    internal CudaModelSiteLora? ModelSiteLoraForTest => _modelSite;

    /// <summary>
    /// Builds the model-site applier and sizes its scratch for the adapter about to run, before the forward enqueues anything (a refusal never lands between two launches). A no-op for an adapter without a model site.
    /// The full <see cref="CudaKernels"/> table is created lazily and only here: a base-only or layer-site-only run never loads it.
    /// </summary>
    private void PrepareModelSites(ILoraAdapter adapter)
    {
        if (!LoraModelSites.HasAny(adapter)) return;
        if (_modelSite is null)
        {
            if (_ptxDir is null) throw new InvalidOperationException("CUDA Inkling 2: the PTX directory of the load is unknown (model-site LoRA needs it).");
            _context.MakeCurrent();
            _siteKernels = new CudaKernels(_ptxDir);
            _modelSite = new CudaModelSiteLora(_siteKernels) { DoraTables = CudaModelSiteLora.TablesFromGguf(_gguf) };
        }
        _modelSite.RequireKernels(nameof(CudaInkling2TransformerModel), f16Activations: true);
        if (_nu2 is null && !_siteKernels!.HasEmbeddingLookup(QuantizationType.Q8_0, _H))
            throw new NotSupportedException("CUDA Inkling 2: embedding LoRA needs the Q8_0 per-row embedding lookup kernel (embedding.ptx is stale); rebuild native/ptx.");
        _modelSite.EnsureScratch(adapter, _chunk);
    }

    /// <summary>True when the active adapter has the model site <paramref name="site"/> at a non-zero scale (a zero-scale site keeps the base kernel, bit-identical).</summary>
    private bool ModelSiteLive(string site)
        => _lora is not null && _modelSite is not null
           && _lora.Weights.TryGet(LoraAdapter.ModelLayerIndex, site, out _, out _, out _, out _, out _, out float s) && (s != 0f || _modelSite.HasDoraG(_lora.Weights.Source, site));

    /// <summary>
    /// The embedding of a chunk with the embedding LoRA live: the table rows are gathered RAW into the F16 residual rows, the delta <c>scale * A * B[:, token]</c> joins them, and only then the gain-ed token norm runs
    /// (the base <c>i2_embed</c> kernel fuses gather and norm, so the delta could not join it). The raw rows are F16 here, one rounding more than the fused kernel's F32 row; the norm output is F16 either way.
    /// </summary>
    private void RecordEmbeddingWithLora(int Tc, int H)
    {
        if (_nu2 is not null) RecordN2Embed(Tc, norm: false);   // #2510: the tiered row, decoded and un-rotated, raw
        else _siteKernels!.LaunchEmbeddingLookup(_embed.Ptr, QuantizationType.Q8_0, _ids, _x0, Tc, H, _stream.Handle);
        _modelSite!.ApplyEmbedding(_lora!.Weights, _ids, _x0, hiddenIsF16: true, Tc, _stream.Handle);
        _k.RmsNorm(_x0, _tokEmbNorm, _x0, H, _eps, Tc, _stream.Handle);
    }

    /// <summary>The LM-head delta on the raw F32 logits of <paramref name="rows"/> rows, before the final soft-cap. No-op without a live head site.</summary>
    private void ApplyModelHead(nint x, int rows)
    {
        if (_modelSite is not null && ModelSiteLive(LoraAdapter.LmHeadSite))
            _modelSite.ApplyHeadF16RowsF32Logits(_lora!.Weights, x, _logits, rows, _stream.Handle);
    }

    private void DisposeModelSites()
    {
        _modelSite?.Dispose(); _modelSite = null;
        _siteKernels?.Dispose(); _siteKernels = null;
    }
}
