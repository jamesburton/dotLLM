using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Runtime LoRA on the CUDA LFM2 / LFM2.5 MoE host (#2210, epic #2143), the mirror of the CPU <see cref="Lfm2MoeTransformerModel"/> and the Vulkan model (the site contract is <see cref="Lfm2Lora"/>):
/// short-conv <c>in_proj</c> / <c>out_proj</c>, attention <c>q</c> / <c>k</c> / <c>v</c> / <c>o</c> (q / k / v before QK-norm and RoPE), the dense layers' <c>gate</c> / <c>up</c> (before SwiGLU) / <c>down</c>, the
/// router <c>mlp.gate</c> (its delta joins the raw logits BEFORE the sigmoid, the selection bias and the top-k, so it can change the selected experts) and the routed experts
/// <c>mlp.experts.{j}.{gate,up,down}_proj</c> (per-expert loop, down delta before the router weight scales the rows). The delta is the fused F16-factor low-rank kernel
/// (<see cref="CudaKernels.LaunchLoraDeltaF16"/>, <see cref="CudaMoeLoraHook"/>): F16 factors widened in registers, F32 accumulate, BF16 stage-1 tmp by default (#2142; F32 with <c>DOTLLM_LORA_TMP=f32</c>), any rank. It runs
/// after the base projection on whatever kernel produced it (packed Q4_0 x Q8_1, Q8_0, F32), so no quantized weight is expanded for the adapter. While an adapter is active every MoE layer takes the per-expert loop
/// (no device-routed decode, no bucketed prefill). The model's single-slot conv state and KV are bound to the adapter that wrote them (<see cref="LoraOwnership"/>): continuing either under another adapter or under
/// the base model throws <see cref="LoraStateConflictException"/>, a restart at position 0 resets the stale conv state.
/// <b>Build-verified only on the dev host (no NVIDIA GPU); the CUDA tests listed in the PR run on the RTX 3060.</b>
/// </summary>
public sealed unsafe partial class CudaLfm2MoeTransformerModel
{
    private CudaMoeLoraHook? _lora;          // the active adapter's hook while a forward runs; null otherwise (no decode graph on this host)
    private CudaMoeLoraHook? _loraStaged;    // cached staging of the last adapter (re-used while the same adapter object is passed)
    private CudaModelSiteLora? _modelSite;   // #2332: embedding / LM-head LoRA (factors: the hook's (ModelLayerIndex, site) entries)

    /// <summary>Test seam: the embedding / LM-head LoRA applier (mutants, launch count).</summary>
    internal CudaModelSiteLora? ModelSiteLoraForTest => _modelSite;
    private bool[]? _loraExpertLayers;   // per layer: the staged adapter targets routed experts there (only those layers leave the fast MoE routes for the per-expert loop)
    private readonly object _stateOwnerToken = new();   // holder of the model's single-slot conv state in LoraOwnership

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <summary>Test seam: a deliberately wrong delta (mutants); <see cref="CudaMoeLoraHook.Mutant.None"/> in production.</summary>
    internal CudaMoeLoraHook.Mutant LoraMutation { get; set; }

    /// <summary>Test seam (mutant): every site consults the adapter entry of the NEXT layer that has the same site (a swap, not a drop).</summary>
    internal bool LoraSwapLayersMutant { get; set; }

    /// <summary>Test seam (mutant): skips the adapter-ownership guard on the conv state and KV.</summary>
    internal bool LoraOwnershipGuardDisabled { get; set; }

    /// <summary>Test seam: stage-1 tmp storage (true = BF16, false = F32); null follows <c>DOTLLM_LORA_TMP</c> (BF16 when unset, #2142).</summary>
    internal bool? LoraTmpBf16Override { get; set; }

    /// <summary>The staged hook of the last adapter, for tests (applied-site counts); null before the first adapter forward.</summary>
    internal CudaMoeLoraHook? StagedLoraHook => _loraStaged;

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
    {
        if (adapter is null) return Forward(tokenIds, positions, deviceId, kvCache);
        ObjectDisposedException.ThrowIf(_disposed, this);
        RequireAdapterAcceptable(adapter);   // before any device work or state change (cached per adapter)
        // #2140: a zero-scale adapter is exactly a no-adapter request (validated above, so one this model cannot run is still refused): nothing is staged or launched, and
        // the conv state and KV it writes are the base model's, so they are bound to the base.
        if (LoraScale.IsZero(adapter)) return Forward(tokenIds, positions, deviceId, kvCache);
        _context.MakeCurrent();
        if (!_kernels.HasLoraDeltaF16)
            throw new NotSupportedException("CUDA LFM2 LoRA: lora_delta_f16.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        if (!ReferenceEquals(_loraStaged?.Source, adapter))
        {
            _loraStaged?.Dispose();
            _loraStaged = null;
            _loraStaged = new CudaMoeLoraHook(adapter, Config.Moe!.NumExperts);
            // Which layers the adapter targets with routed experts: computed once per staged adapter (an admitted adapter cannot change, see AlreadyAdmitted).
            _loraExpertLayers ??= new bool[_layers.Length];
            Array.Clear(_loraExpertLayers);
            foreach (var (layer, proj, _, _) in adapter.EnumerateWeights()!)
                if (proj.StartsWith("mlp.experts.", StringComparison.Ordinal)) _loraExpertLayers[layer] = true;
        }
        _loraStaged.TmpBf16Override = LoraTmpBf16Override;
        _loraStaged.Mutation = LoraMutation;
        _modelSite ??= new CudaModelSiteLora(_kernels) { DoraTables = CudaModelSiteLora.TablesFromHostTables(() => _cpu.TokenEmbed, () => (_cpu.Output.Ptr, _cpu.Output.Qt)) };
        _modelSite.RequireKernels(nameof(CudaLfm2MoeTransformerModel), f16Activations: false);
        _modelSite.EnsureScratch(adapter, tokenIds.Length);   // #2332: embedding gather / head stage-1 scratch, admitted before the forward
        _loraStaged.ReserveTmp(tokenIds.Length);   // the stage-1 tmp is admitted and sized before the forward: nothing is allocated between launches
        _lora = _loraStaged;
        try { return Forward(tokenIds, positions, deviceId, kvCache); }
        finally { _lora = null; }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Whole-adapter admission before anything is staged or enqueued (<see cref="Lfm2Lora.Validate"/>: sites, layer kinds, expert indices, shapes, regions), all as
    /// <see cref="LoraNotSupportedException"/>. Any rank. Admitted once per adapter instance; an adapter that changed after admission is refused (typed), as its staged factors are cached per instance.
    /// </remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (AlreadyAdmitted(adapter, nameof(CudaLfm2MoeTransformerModel))) return;
        // #2332: the embedding / LM-head sites are admitted once here and applied by CudaModelSiteLora; the per-layer contract sees the layer sites only.
        LoraDora.RequireNoLayerSiteDora(adapter, nameof(CudaLfm2MoeTransformerModel), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // layer-site DoRA stays refused (#2375); the two model sites apply it (#2333)
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(CudaLfm2MoeTransformerModel), Config.VocabSize, Config.HiddenSize, ModelSiteSupport.BothWithDora);
        Lfm2Lora.Validate(new CudaDoraFreeLayerView(new LayerWindowLoraAdapter(adapter, 0, Config.NumLayers)), Config, host: nameof(CudaLfm2MoeTransformerModel));
        MarkAdmitted(adapter);
    }

    /// <summary>
    /// Adapters this host has admitted, with their entry count at admission. The device upload is cached per adapter INSTANCE, so an adapter that gains entries after it was
    /// admitted would run its stale upload: it is refused, typed, instead (load the changed adapter as a new adapter). Weakly keyed: a dropped adapter leaves no entry.
    /// </summary>
    private System.Runtime.CompilerServices.ConditionalWeakTable<ILoraAdapter, System.Runtime.CompilerServices.StrongBox<int>>? _admittedLora;   // created on first admission

    /// <summary>True when <paramref name="adapter"/> was admitted before and is unchanged; throws when it changed after admission (its cached upload would be stale).</summary>
    private bool AlreadyAdmitted(ILoraAdapter adapter, string host)
    {
        if (_admittedLora is null || !_admittedLora.TryGetValue(adapter, out var admitted)) return false;
        int now = LoraAdapter.EntryCountOf(adapter);
        if (now == admitted.Value) return true;
        throw new LoraNotSupportedException(
            $"LoRA '{adapter.Name}' changed after it was first admitted on {host} ({admitted.Value} -> {now} entries): its device upload is cached per adapter instance, "
            + "so it would run the stale upload. Load the changed adapter as a new adapter.");
    }

    private void MarkAdmitted(ILoraAdapter adapter) => (_admittedLora ??= new()).AddOrUpdate(adapter, new System.Runtime.CompilerServices.StrongBox<int>(LoraAdapter.EntryCountOf(adapter)));


    /// <summary>Binds the single-slot conv state and the KV handle to the adapter of the forward about to run; resets a stale conv state when the sequence restarts.</summary>
    private void BindLoraOwners(IKvCache? cache, int firstPosition)
    {
        if (LoraOwnershipGuardDisabled) return;
        object? owner = _lora?.Source;
        bool continuing = firstPosition > 0;
        if (cache is not null) LoraOwnership.Bind(cache, owner, continuing, hasHistory: cache.CurrentLength > 0, "KV cache");
        if (LoraOwnership.Bind(_stateOwnerToken, owner, continuing, hasHistory: true, "LFM2 conv state")) ResetSequenceState();
        LoraOwnership.Bind(_stateOwnerToken, owner, false, false, "LFM2 conv state");   // a reset cleared the owner: rebind
    }

    /// <summary>Adds the active adapter's delta for (<paramref name="layer"/>, <paramref name="proj"/>) to <paramref name="y"/> after its base projection; a no-op without an adapter or without that site.</summary>
    private void LoraSite(int layer, string proj, nint x, nint y, int rows)
    {
        if (_lora is not { } lora) return;
        lora.Layer = LoraSwapLayersMutant ? NextLayerWithSite(layer, proj) : layer;
        lora.ApplySite(_kernels, _stream.Handle, proj, x, y, rows);
    }

    private int NextLayerWithSite(int layer, string proj)
    {
        for (int d = 1; d < _layers.Length; d++)
        {
            int l = (layer + d) % _layers.Length;
            bool conv = _layers[l]!.ConvState != 0;
            bool has = proj is "in_proj" or "out_proj" ? conv : proj is "q_proj" or "k_proj" or "v_proj" or "o_proj" ? !conv : proj == "mlp.gate" ? _layers[l]!.Moe is not null : _layers[l]!.Moe is null;
            if (has) return l;
        }
        return layer;
    }

    private void DisposeLora()
    {
        _modelSite?.Dispose();
        _modelSite = null;
        _loraStaged?.Dispose();
        _loraStaged = null;
        _lora = null;
        _loraExpertLayers = null;
    }
}
