using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Runtime LoRA for the CUDA Qwen3.5 / 3.6 MoE hybrid (#2108, #2121), matching the CPU <see cref="Qwen3MoeHybridTransformerModel"/> exactly (the site contract is
/// <see cref="Qwen3MoeHybridLora"/>): routed experts <c>mlp.experts.{j}.{gate,up,down}_proj</c> (delta added to each expert's gate / up GEMM output before SwiGLU and down
/// GEMM output), Gated-DeltaNet <c>in_proj_qkv / in_proj_z / in_proj_a / in_proj_b / out_proj</c>, full-attention <c>q_proj</c> (the fused <c>[q | gate]</c>) <c>/ k_proj / v_proj / o_proj</c>
/// and the shared expert <c>mlp.shared_expert.{gate,up,down}_proj</c>, scale <c>alpha / rank</c>; the router <c>mlp.gate</c> (the delta joins the logits before softmax / top-k) and the shared-expert gate vector (the delta joins the gate logit before the sigmoid) (#2131); a target with no hook is refused whole
/// (<see cref="Qwen3MoeHybridLora.RequireKnownSites"/>). Factors are resident as F16 (<see cref="CudaLoraWeightsF16"/>, the #2101 approach) and the
/// delta is the fused low-rank kernel (<see cref="CudaKernels.LaunchLoraDeltaF16"/>, #2110) per expert site with an F32 stage-1 tmp by default, BF16 opt-in (<see cref="CudaMoeLoraHook"/>); no F32 widen scratch.
/// While an adapter is active the MoE layer takes the per-expert loop (no device-routed decode, no bucketed prefill, no grouped GEMV). There is no decode graph.
/// </summary>
public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel
{
    private CudaMoeLoraHook? _moeLora;          // the active adapter's hook while a forward runs; null otherwise (this model has no decode graph, so no capture is keyed on it)
    private CudaModelSiteLora? _modelSite;  // #2332: embedding / LM-head LoRA (factors: the hook's (ModelLayerIndex, site) entries; the hook stages every entry of the adapter)

    /// <summary>Test seam: the embedding / LM-head LoRA applier (mutants, launch count).</summary>
    internal CudaModelSiteLora? ModelSiteLoraForTest => _modelSite;

    private CudaMoeLoraHook? _moeLoraStaged;    // cached staging of the last adapter (re-used while the same adapter object is passed)

    /// <summary>Applies a runtime LoRA adapter (#2108, #2121): experts, GDN, attention and the shared expert; a target with no hook is refused.</summary>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    /// <remarks>
    /// #2290: every multi-row <c>Forward(..., adapter)</c> applies the adapter to all returned rows, and a rejected round restores <see cref="CheckpointRecurrentState"/>
    /// (GDN state + conv windows, and on qwen4exp the indexers' partial-block tails and counts and the n-gram state; the KV rows are the caller's rollback) before replaying the
    /// accepted prefix through the same adapter-carrying forward. Shared by qwen35moe, qwen4exp and Edge0 (Edge0's MoE sites refuse an adapter by name). Covered by
    /// <c>CudaQwen4ExpSpeculationTests</c> and the qwen35moe case there.
    /// </remarks>
    public bool SupportsSpeculativeVerifyWithAdapter => true;

    /// <inheritdoc/>
    /// <remarks>
    /// #2291: on a qwen4exp trunk with an attached head, <c>Forward(..., adapter, mtpState)</c> runs the adapter-applied trunk and the head absorbs its residual rows (the head is the base head: it only
    /// proposes). qwen35moe and Edge0 have no head on this host, so the flag is moot there (<see cref="SupportsMtp"/> is false). Covered by <c>CudaQwen4ExpMtpTests</c>.
    /// </remarks>
    public bool SupportsMtpWithAdapter => true;

    /// <summary>Test seam: a deliberately wrong delta (mutants); <see cref="CudaMoeLoraHook.Mutant.None"/> in production.</summary>
    internal CudaMoeLoraHook.Mutant LoraMutation { get; set; }

    /// <summary>Test seam: stage-1 tmp storage (true = BF16, false = F32); null follows <c>DOTLLM_LORA_TMP</c> (BF16 by default, <c>f32</c> opts out; as the Qwen3.5 hybrid).</summary>
    internal bool? LoraTmpBf16Override { get; set; }

    /// <summary>Test seam (#2228): stage-1 tmp storage including q8_0 (wins over <see cref="LoraTmpBf16Override"/> and the env); null = unchanged.</summary>
    internal CudaMoeLoraHook.TmpStorage? LoraTmpStorageOverride { get; set; }

    /// <summary>The staged hook of the last adapter, for tests (mutants, applied-site counts); null before the first adapter forward.</summary>
    internal CudaMoeLoraHook? StagedLoraHook => _moeLoraStaged;

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, adapter, lastTokenLogitsOnly: false);

    private ITensor ForwardWithAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
        ILoraAdapter? adapter, bool lastTokenLogitsOnly)
    {
        if (_loraReleased is { IsEmpty: false }) DrainReleasedLora();   // #2143: on this model's thread, before anything of this forward is enqueued
        if (adapter is null || (AdapterOnSingleRowOnlyMutant && tokenIds.Length > 1)) return Forward(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly);
        ObjectDisposedException.ThrowIf(_disposed, this);
        RequireAdapterAcceptable(adapter);   // before any device work or state change (cached per adapter)
        // #2131 / #2168: a zero-scale adapter adds exactly nothing, so it takes the un-adapted path (for qwen4exp: the MoE grouped / bucketed kernels, whose summation order
        // differs from the per-expert loop an active adapter forces): logits are bit-identical to no adapter. It is still validated above, so a bad zero-scale adapter is refused.
        if (LoraScale.IsZero(adapter))
            return Forward(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly);
        _context.MakeCurrent();
        if (!_kernels.HasLoraDeltaF16)
            throw new NotSupportedException("CUDA Qwen3.5 MoE hybrid: lora_delta_f16.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        if (!ReferenceEquals(_moeLoraStaged?.Source, adapter))
        {
            _moeLoraStaged?.Dispose();
            _moeLoraStaged = null;
            try { _moeLoraStaged = new CudaMoeLoraHook(adapter, MoeNumExperts(), _edge0 is null ? null : static p => !IsEdge0HostSite(p), allowQ8Tmp: _q4 is not null); }
            catch (DeviceMemoryAdmissionException) when (_q4Scratch?.Yield() == true)   // #2292: the prefill scratch makes room for an adapter; the forward below re-allocates what then fits
            { _moeLoraStaged = new CudaMoeLoraHook(adapter, MoeNumExperts(), _edge0 is null ? null : static p => !IsEdge0HostSite(p), allowQ8Tmp: _q4 is not null); }   // #2228: q8_0 stage-1 tmp is Qwen4-Exp only; other hosts ignore DOTLLM_LORA_TMP=q8_0 with a one-time warning
            _loraReleased?.Watch(adapter);   // #2143: freed when the registry releases it
        }
        _modelSite ??= new CudaModelSiteLora(_kernels) { DoraTables = site => new CudaModelSiteLora.DoraTable(site == LoraAdapter.EmbedTokensSite ? _tokenEmbedDevice : _outputDevice, site == LoraAdapter.EmbedTokensSite ? _tokenEmbedQt : _outputQt, OnDevice: true) };   // the raw device tables the forward reads
        _modelSite.RequireKernels(nameof(CudaQwen3MoeHybridTransformerModel), f16Activations: false);
        _modelSite.EnsureScratch(adapter, tokenIds.Length);   // #2332: embedding gather / head stage-1 scratch, admitted before the forward
        // #2168: the stage-1 tmp defaults to BF16 (owner decision 2026-12-03; DOTLLM_LORA_TMP=f32 opts out), resolved once by the hook at staging (no per-forward environment read).
        _moeLoraStaged.TmpBf16Override = LoraTmpBf16Override;
        _moeLoraStaged.TmpStorageOverride = LoraTmpStorageOverride;
        _moeLora = _moeLoraStaged;
        try { return Forward(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly); }
        finally { _moeLora = null; }
    }

    /// <inheritdoc/>
    /// <remarks>#2143: frees what this model staged for adapters the registry released; called by the server under the model's gate when an adapter goes,
    /// so an idle model (or one serving only base requests) does not hold a deleted adapter's device memory.</remarks>
    public void DrainReleasedLoraAdapters() { if (_loraReleased is { IsEmpty: false }) DrainReleasedLora(); }

    /// <summary>The base forwards' drain: only outside an adapter forward (which drained at its own start, before staging its adapter).</summary>
    private void DrainReleasedLoraOnBasePath() { if (_loraReleased is { IsEmpty: false } && _moeLora is null) DrainReleasedLora(); }

    // Adapters the registry released (#2143): their staged factors are freed at this model's next forward, on its own thread (LoraAdapterLifetime).
    private readonly LoraReleaseInbox _loraReleased = new();

    private void DrainReleasedLora()
    {
        while (_loraReleased is not null && _loraReleased.TryTake(out var released))
        {
            if (DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(_validatedAdapter, released)) _validatedAdapter = null;
            if (_moeLoraStaged is not null && DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(_moeLoraStaged.Source, released))
            {
                _context.MakeCurrent();
                _moeLoraStaged.Dispose();
                _moeLoraStaged = null;
            }
        }
    }

    private int MoeNumExperts()
    {
        for (int i = 0; i < _layers.Length; i++)
            if (_layers[i].Moe.NumExperts > 0) return _layers[i].Moe.NumExperts;
        throw new InvalidOperationException("The model has no routed-expert layer to adapt.");
    }

    private ILoraAdapter? _validatedAdapter;   // last adapter that passed validation: the per-forward check is one reference compare

    /// <inheritdoc/>
    /// <remarks>
    /// Every entry must be a routed-expert site that exists on its layer with the expert projection's shape, checked before anything is staged or enqueued (an
    /// adapter with any other target is refused whole, naming the sites). Cached per adapter instance.
    /// </remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _validatedAdapter)) return;
        if (_q4 is not null)
        {
            // #2168 / #2252: the CPU model's admission (DoRA, names, layer kinds, shapes, the model-level head mixer), every refusal a LoraNotSupportedException naming the site
            // (server 400 lora_not_supported). The Qwen3.5 name check below does not know the gated-residual mixers (they are not Qwen3.5 sites: adding them there would let the
            // Qwen3.5 hosts admit a site they have no hook for), so a qwen4exp trunk stops here after confirming the device layers really hold the MoE sites it admitted.
            // An Edge0 skeleton loads on this host (#2183): its routed experts and router run on the host (the CPU model's own kernels at the latent width, #2260; the device staging skips those sites) and its shared expert / gate take the ordinary device hooks.
            LoraDora.RequireNoLayerSiteDora(adapter, nameof(CudaQwen3MoeHybridTransformerModel), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // layer-level / head-mixer DoRA stays refused (#2375); embed_tokens + lm_head apply it (#2333)
            Qwen4ExpLoraContext.RequireAcceptable(adapter, Config, nameof(CudaQwen3MoeHybridTransformerModel), _edge0?.Pack.Latent ?? 0, ModelSiteSupport.BothWithDora);   // #2332: embedding + LM head applied (DoRA too, #2333)
            if (adapter.EnumerateWeights() is { } entries)
                foreach (var (layer, proj, _, _) in entries)
                    if (Qwen4ExpLoraSites.IsMoeNonExpert(proj) && NonExpertSiteShape(layer, proj) is null)
                        throw new LoraNotSupportedException(
                            $"LoRA adapter '{adapter.Name}' layer {layer} '{proj}': this CUDA qwen4exp layer has no such resident projection (shared expert / router / shared-expert gate); the adapter is refused rather than half applied.");
            _validatedAdapter = adapter;
            return;
        }
        DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, nameof(CudaQwen3MoeHybridTransformerModel), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // #2171; the two model sites apply DoRA (#2333), layer sites stay refused (#2375)
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(CudaQwen3MoeHybridTransformerModel), Config.VocabSize, Config.HiddenSize, ModelSiteSupport.BothWithDora);   // #2332
        Qwen3MoeHybridLora.RequireKnownSites(adapter, nameof(CudaQwen3MoeHybridTransformerModel), modelSitesApplied: true);
        Qwen3MoeHybridLora.RequireFit(adapter, nameof(CudaQwen3MoeHybridTransformerModel), _layers.Length, Config.HiddenSize,
            layer => (_layers[layer].Moe.NumExperts, _layers[layer].Moe.IntermediateSize), NonExpertSiteShape, modelSitesApplied: true);
        _validatedAdapter = adapter;
    }

    /// <summary>Base-projection (input, output) dims of a non-expert LoRA site, or null when the layer has no such projection (the CPU model's twin).</summary>
    private (int In, int Out)? NonExpertSiteShape(int layer, string proj)
    {
        ref readonly DeviceLayer lw = ref _layers[layer];
        var kind = Qwen3MoeHybridLora.Classify(proj);
        if (kind == Qwen3MoeHybridLora.SiteKind.Router) return lw.Moe.NumExperts > 0 ? (Config.HiddenSize, lw.Moe.NumExperts) : null;   // #2131
        if (kind == Qwen3MoeHybridLora.SiteKind.SharedGateVector)
            return lw.Moe.SharedGateDevice is { Length: 1 } && lw.Moe.SharedExpertGateDevice != 0 ? (Config.HiddenSize, 1) : null;   // #2131
        if (kind == Qwen3MoeHybridLora.SiteKind.Shared)
        {
            int sI = lw.Moe.SharedIntermediateSize;
            if (sI <= 0 || lw.Moe.SharedGateDevice is not { Length: 1 }) return null;
            return proj == Qwen3MoeHybridLora.SharedDownProj ? (sI, Config.HiddenSize) : (Config.HiddenSize, sI);
        }
        if (lw.Gdn is { } g)
            return proj switch
            {
                "in_proj_qkv" => (g.QkvInputDim, g.QkvOutputDim),
                "in_proj_z" => (g.GateInputDim, g.GateOutputDim),
                "in_proj_a" => (g.AlphaInputDim, g.AlphaOutputDim),
                "in_proj_b" => (g.BetaInputDim, g.BetaOutputDim),
                "out_proj" => (g.OutInputDim, g.OutOutputDim),
                _ => null,
            };
        if (lw.FullAttn is { } a)
            return proj switch
            {
                "q_proj" => (a.QInputDim, a.QOutputDim),
                "k_proj" => (a.KInputDim, a.KOutputDim),
                "v_proj" => (a.VInputDim, a.VOutputDim),
                "o_proj" => (a.OInputDim, a.OOutputDim),
                _ => null,
            };
        return null;
    }

    /// <summary>Adds the active adapter's delta for (<see cref="CudaMoeLoraHook.Layer"/>, <paramref name="proj"/>) to <paramref name="y"/> after its base projection; a no-op without an adapter or without that site.</summary>
    private void ApplyLoraSite(string proj, nint x, nint y, int rows)
    {
        if (_moeLora is { } lora) lora.ApplySite(_kernels, _stream.Handle, proj, x, y, rows);
    }

    /// <summary>Embedding LoRA on the F32 rows just gathered into HiddenState (#2332); a no-op without an active adapter / the site / at scale 0.</summary>
    private void ApplyModelEmbedding(int rows)
    {
        if (_moeLora is { } l) _modelSite!.ApplyEmbedding(l.Weights, _state.TokenIdsDevice, _state.HiddenState, hiddenIsF16: false, rows, _stream.Handle);
    }

    /// <summary>LM-head LoRA on the raw F32 logits from the final-normed rows <paramref name="x"/> (#2332).</summary>
    private void ApplyModelHead(nint x, int rows)
    {
        if (_moeLora is { } l) _modelSite!.ApplyHead(l.Weights, x, _state.Logits, f16: false, rows, _stream.Handle);
    }

    private void DisposeLora()
    {
        _modelSite?.Dispose();
        _modelSite = null;
        _moeLoraStaged?.Dispose();
        _moeLoraStaged = null;
        _moeLora = null;
        _validatedAdapter = null;
    }
}
