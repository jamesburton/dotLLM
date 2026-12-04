using DotLLM.Core.Lora;

namespace DotLLM.Cuda;

/// <summary>
/// Runtime LoRA on the CUDA Gemma 4 / DiffusionGemma forward (<c>ForwardGemma4</c>, #2159). The forward keeps its activations in F32, so the adapter is staged as F16 factors
/// (<see cref="CudaLoraWeightsF16"/>, half the F32 bytes, widened in registers) and each site runs the fused two-launch low-rank kernel (<see cref="CudaKernels.LaunchLoraDeltaF16"/>,
/// F32 accumulate, any rank) through <see cref="CudaMoeLoraHook.ApplySite"/> right after the base projection, before the per-head norms / RoPE for q/k/v, after the o projection and
/// before the GeGLU for gate/up, after the down projection for down: the CPU <c>RunGemma4Layer</c> / <c>Gemma4DenseFfn</c> order. The packed weights are never merged, expanded or touched.
/// The stage-1 tmp is F32 unless <c>DOTLLM_LORA_TMP=bf16</c> (same parser as the Qwen3.5 hybrid).
/// Sites: q/k/v/o and the dense (shared) gate/up/down. The routed experts (fused gate_up bank, per-expert down scale), region-scoped entries and the self-conditioning module have no hook
/// here and are refused by name. The CUDA Gemma 4 forward is autoregressive only (no diffusion canvas forward), so the diffusion region split never arises.
/// <b>Build-verified only on the dev host (no NVIDIA GPU); the CUDA tests listed in the PR must run on the RTX 3060.</b>
/// </summary>
public sealed unsafe partial class CudaTransformerModel
{
    private CudaMoeLoraHook? _g4Lora;

    /// <summary>Test seam (mutants), default none: a deliberately wrong application of the Gemma 4 sites that the tests must catch.</summary>
    internal CudaMoeLoraHook.Mutant Gemma4LoraMutation { get; set; }

    /// <summary>Test seam: BF16 stage-1 tmp (true), F32 (false) or the environment (null).</summary>
    internal bool? Gemma4LoraTmpBf16Override { get; set; }

    /// <summary>Stage-1 tmp format the last Gemma 4 site used (true = BF16, false = F32), for the test diagnostics that record which kernel variant each arm ran.</summary>
    internal bool? Gemma4LoraLastTmpBf16 { get; private set; }

    /// <summary>Number of Gemma 4 sites the last-staged adapter ran (lets a test prove the hook was reached).</summary>
    internal long Gemma4LoraAppliedSites => _g4Lora?.AppliedSites ?? 0;

    /// <summary>Admits every request's adapter (and its route) before any request of a per-sequence batch runs, so a refusal never follows an earlier request's KV advance.</summary>
    private void ValidateBatchAdapters(IReadOnlyList<DotLLM.Core.Models.SequenceForwardRequest> requests)
    {
        for (int i = 0; i < requests.Count; i++)
            if (requests[i].Adapter is { } ra) { RequireAdapterAcceptable(ra); RequireLoraRoute(requests[i].KvCache); }
    }

    /// <summary>Per-site admission of the Gemma 4 forward: names every entry that has no hook, so nothing is uploaded and then skipped.</summary>
    private void RequireGemma4AdapterAcceptable(ILoraAdapter adapter)
    {
        var entries = adapter.EnumerateWeights()
            ?? throw new DotLLM.Core.Lora.LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}' cannot enumerate its sites, so it cannot be checked against this model's Gemma 4 layers; refusing it rather than risk dropping entries.");
        var g4 = _weights.Gemma4Layers!;
        List<string>? bad = null;
        foreach (var (layer, proj, region, _) in entries)
        {
            string? why;
            if (region != LoraRegion.Any) why = "region-scoped (diffusion encoder / decoder) entries have no CUDA hook: the CUDA Gemma 4 forward is autoregressive only";
            else if (layer == LoraAdapter.SelfConditioningLayerIndex) why = "the diffusion self-conditioning module has no CUDA forward (the CPU model applies it)";
            else if ((uint)layer >= (uint)g4.Length) why = $"the model has {g4.Length} layers";
            else
                why = proj switch
                {
                    "q_proj" or "o_proj" or "gate_proj" or "up_proj" or "down_proj" => null,
                    "k_proj" => Config.LayerHasOwnKv(layer) ? null : "shared-KV layer: no K projection",
                    "v_proj" => !Config.LayerHasOwnKv(layer) ? "shared-KV layer: no V projection"
                        : g4[layer]!.VFromK ? "V-less global layer: V is the raw K projection, there is no v_proj weight" : null,
                    _ => DotLLM.Models.Architectures.Qwen3MoeHybridLora.TryParseExpertSite(proj, out _, out _)
                        ? "Gemma 4 routed experts have no LoRA hook on CUDA (fused gate_up bank, per-expert down scale; the CPU model applies them)"
                        : "no apply site for this projection on the Gemma 4 backbone",
                };
            if (why is not null) (bad ??= []).Add($"layer {layer} '{proj}' ({why})");
        }
        if (bad is not null)
            throw new DotLLM.Core.Lora.LoraNotSupportedException(
                $"LoRA '{adapter.Name}': {nameof(CudaTransformerModel)} (Gemma 4) cannot apply these adapter sites: {string.Join("; ", bad.Take(8))}{(bad.Count > 8 ? $"; and {bad.Count - 8} more" : "")}. "
                + "The adapter is refused rather than partly applied.");
        if (!adapter.IsCompatible(Config))
            throw new DotLLM.Core.Lora.LoraNotSupportedException(
                $"LoRA adapter '{adapter.Name}' is not compatible with the loaded model (layer count, hidden size, or per-projection dimensions mismatch).");
    }

    /// <summary>Stages <paramref name="adapter"/> as F16 factors for the Gemma 4 forward (once per adapter instance).</summary>
    private void StageGemma4Lora(ILoraAdapter adapter)
    {
        if (_g4Lora is not null && ReferenceEquals(_g4Lora.Source, adapter)) return;
        _g4Lora?.Dispose();
        _g4Lora = null;
        _g4Lora = new CudaMoeLoraHook(adapter, numExperts: 0);
    }

    /// <summary>Applies the active adapter's delta for one (layer, proj) site of the Gemma 4 forward: <c>y += scale * A (B x)</c> on the F32 rows. No-op without an adapter or a site.</summary>
    private void Gemma4LoraSite(int layer, string proj, nint x, nint y, int seqLen)
    {
        if (_currentAdapter is null) return;
        var hook = _g4Lora;
        if (hook is null || !ReferenceEquals(hook.Source, _currentAdapter))
            throw new InvalidOperationException("A Gemma 4 LoRA forward ran without its adapter staged.");
        hook.Layer = layer;
        hook.Mutation = Gemma4LoraMutation;
        hook.TmpBf16Override = Gemma4LoraTmpBf16Override;
        Gemma4LoraLastTmpBf16 = Gemma4LoraTmpBf16Override ?? Architectures.CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP"));
        hook.ApplySite(_kernels, _stream.Handle, proj, x, y, seqLen);
    }
}
