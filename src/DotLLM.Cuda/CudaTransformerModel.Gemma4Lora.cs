using DotLLM.Core.Lora;

namespace DotLLM.Cuda;

/// <summary>
/// Runtime LoRA on the CUDA Gemma 4 / DiffusionGemma forward (<c>ForwardGemma4</c>, #2159). The forward keeps its activations in F32, so the adapter is staged as F16 factors
/// (<see cref="CudaLoraWeightsF16"/>, half the F32 bytes, widened in registers) and each site runs the fused two-launch low-rank kernel (<see cref="CudaKernels.LaunchLoraDeltaF16"/>,
/// F32 accumulate, any rank) through <see cref="CudaMoeLoraHook.ApplySite"/> right after the base projection, before the per-head norms / RoPE for q/k/v, after the o projection and
/// before the GeGLU for gate/up, after the down projection for down: the CPU <c>RunGemma4Layer</c> / <c>Gemma4DenseFfn</c> order. The packed weights are never merged, expanded or touched.
/// The stage-1 tmp is BF16 by default and F32 with <c>DOTLLM_LORA_TMP=f32</c> (same parser and default as the Qwen3.5 hybrid, #2142); it is sized and admitted at staging for the forward's row count, never grown mid-forward.
/// Sites: q/k/v/o and the dense (shared) gate/up/down. The routed experts (fused gate_up bank, per-expert down scale), region-scoped entries and the self-conditioning module have no hook
/// here and are refused by name. The CUDA Gemma 4 forward is autoregressive only (no diffusion canvas forward), so the diffusion region split never arises.
/// <b>Validated on the RTX 3060 runner at PR head 7aee0349 (13/13 CudaGemma4LoraTests); the host-rule tests added afterwards (batch admission, stage-then-release, tmp sized at staging, zero scale) are build-verified here and await the runner.</b>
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

    /// <summary>Source adapter of the staged Gemma 4 hook (null when none): lets a test prove a refused switch kept the previous adapter.</summary>
    internal ILoraAdapter? Gemma4LoraStagedSource => _g4Lora?.Source;

    /// <summary>Stage-1 tmp bytes the staged Gemma 4 hook holds (0 when none), for the staging-time sizing tests.</summary>
    internal long Gemma4LoraTmpCapacityBytes => _g4Lora?.TmpCapacityBytes ?? 0;

    /// <summary>Count of Gemma 4 site entries with an adapter active (incremented before the delta launch): zero growth across a refused forward proves no compute was reached.</summary>
    internal long Gemma4LoraSiteEntries { get; private set; }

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
            if (DotLLM.Core.Lora.LoraModelSites.IsModelSiteEntry(layer)) continue;   // admitted by LoraModelSites.Require, applied by CudaModelSiteLora (#2332)
            string? why;
            if (region != LoraRegion.Any) why = "region-scoped (diffusion encoder / decoder) entries have no CUDA hook: the CUDA Gemma 4 forward is autoregressive only; to be filled, #2236";
            else if (layer == LoraAdapter.SelfConditioningLayerIndex) why = "the diffusion self-conditioning module has no CUDA forward (the CPU model applies it; to be filled, #2236)";
            else if ((uint)layer >= (uint)g4.Length) why = $"the model has {g4.Length} layers";
            else
                why = proj switch
                {
                    "q_proj" or "o_proj" or "gate_proj" or "up_proj" or "down_proj" => null,
                    "k_proj" => Config.LayerHasOwnKv(layer) ? null : "shared-KV layer: no K projection",
                    "v_proj" => !Config.LayerHasOwnKv(layer) ? "shared-KV layer: no V projection"
                        : g4[layer]!.VFromK ? "V-less global layer: V is the raw K projection, there is no v_proj weight" : null,
                    _ => DotLLM.Models.Architectures.Qwen3MoeHybridLora.TryParseExpertSite(proj, out _, out _)
                        ? "Gemma 4 routed experts have no LoRA hook on CUDA (fused gate_up bank, per-expert down scale; the CPU model applies them; to be filled, #2236)"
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

    /// <summary>
    /// Stages <paramref name="adapter"/> as F16 factors for the Gemma 4 forward (once per adapter instance) and sizes its stage-1 tmp for <paramref name="rows"/> rows, before any
    /// compute of the forward (#2143 review). The new factors are staged BEFORE the previous adapter's are released (as <c>StageF32DenseLora</c>): a refused switch (factors or tmp)
    /// disposes only what it just built and leaves the previous adapter staged and usable.
    /// </summary>
    private void StageGemma4Lora(ILoraAdapter adapter, int rows)
    {
        if (_g4Lora is not null && ReferenceEquals(_g4Lora.Source, adapter))
        {
            _g4Lora.TmpBf16Override = Gemma4LoraTmpBf16Override;
            _g4Lora.ReserveTmp(rows);   // a longer prompt than the last: admitted here, the old tmp stays valid on a refusal
            return;
        }
        var staged = new CudaMoeLoraHook(adapter, numExperts: 0, include: static p => !CudaModelSiteLora.IsModelSite(p));   // throws (admission) with the previous adapter still live
        try
        {
            staged.TmpBf16Override = Gemma4LoraTmpBf16Override;
            staged.ReserveTmp(rows);
        }
        catch { staged.Dispose(); throw; }
        var old = _g4Lora;
        _g4Lora = staged;
        old?.Dispose();
        _loraReleased.Watch(adapter);   // #2143: freed when the registry releases it
    }

    /// <summary>
    /// Admits the device memory a batch's adapters need on the Gemma 4 forward before any request runs (#2143 review; the twin of <c>AdmitBatchF32DenseLora</c>). The requests run
    /// one at a time and <see cref="StageGemma4Lora"/> stages a new adapter's factors and tmp BEFORE releasing the previous hook, so the peak is walked in request order; a same-adapter
    /// request that needs a bigger tmp allocates the grown one before freeing the old. A refusal leaves every request of the batch un-run.
    /// </summary>
    private void AdmitBatchGemma4Lora(IReadOnlyList<DotLLM.Core.Models.SequenceForwardRequest> requests)
    {
        bool bf16 = Gemma4LoraTmpBf16Override ?? Architectures.CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP"));
        ILoraAdapter? staged = _g4Lora?.Source;
        long stagedFactors = _g4Lora?.DeviceBytes ?? 0, stagedTmp = _g4Lora?.TmpCapacityBytes ?? 0, delta = 0, peak = 0;
        int adapters = 0;
        foreach (var r in requests)
        {
            if (r.Adapter is not { } a || LoraScale.IsZero(a)) continue;   // a zero-scale adapter runs the base forward: nothing is staged
            adapters++;
            long tmp = CudaMoeLoraHook.TmpBytesFor(r.TokenIds.Length, a.Rank, bf16);
            if (ReferenceEquals(staged, a))
            {
                if (tmp > stagedTmp) { peak = Math.Max(peak, delta + tmp); delta += tmp - stagedTmp; stagedTmp = tmp; }
                continue;
            }
            long factors = CudaLoraWeightsF16.PlannedBytes(a, static p => !CudaModelSiteLora.IsModelSite(p));
            peak = Math.Max(peak, delta + factors + tmp);          // the new hook (factors + its own tmp) while the previous one is still resident
            delta += factors + tmp - (stagedFactors + stagedTmp);  // then the previous hook is released
            staged = a; stagedFactors = factors; stagedTmp = tmp;
        }
        if (adapters == 0) return;
        CudaAdmission.EnsureFits($"LoRA staging of a {adapters}-request adapter batch (Gemma 4 forward)", peak,
            remedies: "Use lower-rank adapters, fewer distinct adapters per batch, a shorter prompt, or free GPU memory");
    }

    /// <summary>Applies the active adapter's delta for one (layer, proj) site of the Gemma 4 forward: <c>y += scale * A (B x)</c> on the F32 rows. No-op without an adapter or a site.</summary>
    private void Gemma4LoraSite(int layer, string proj, nint x, nint y, int seqLen)
    {
        if (_currentAdapter is null) return;
        var hook = _g4Lora;
        if (hook is null || !ReferenceEquals(hook.Source, _currentAdapter))
            throw new InvalidOperationException("A Gemma 4 LoRA forward ran without its adapter staged.");
        Gemma4LoraSiteEntries++;
        hook.Layer = layer;
        hook.Mutation = Gemma4LoraMutation;
        hook.TmpBf16Override = Gemma4LoraTmpBf16Override;
        Gemma4LoraLastTmpBf16 = Gemma4LoraTmpBf16Override ?? Architectures.CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP"));
        hook.ApplySite(_kernels, _stream.Handle, proj, x, y, seqLen);
    }
}
