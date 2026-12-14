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
/// F32 accumulate, BF16 stage-1 tmp by default since #2142 (<c>DOTLLM_LORA_TMP=f32</c> opts out), through the shared <see cref="CudaMoeLoraHook.ApplySite"/>; no F32 widen scratch, no host sync, the
/// base weights untouched. Recurrent state is the caller's <see cref="CudaMamba3StateCache"/> or an ephemeral one; the adapter is never part of it. This model has no decode CUDA graph.
/// <b>Build-verified only on the dev host (no NVIDIA GPU).</b>
/// </summary>
public sealed unsafe partial class CudaMamba3TransformerModel
{
    private CudaMoeLoraHook? _lora;          // the active adapter's hook while a forward runs
    private CudaMoeLoraHook? _loraStaged;    // cached staging of the last adapter (re-used while the same adapter object is passed)
    private ILoraAdapter? _loraValidated;
    private CudaModelSiteLora? _modelSite;   // #2344: embedding / LM-head LoRA (factors: the hook's (ModelLayerIndex, site) entries)

    /// <summary>Test seam: the embedding / LM-head LoRA applier (mutants, launch count).</summary>
    internal CudaModelSiteLora? ModelSiteLoraForTest => _modelSite;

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
        LoraDora.RequireNoLayerSiteDora(adapter, nameof(CudaMamba3TransformerModel), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // DoRA is not additive: a layer-level magnitude is refused by name, first, before any field is read (#2171, #2375); the two model sites apply it (#2333)
        if (ReferenceEquals(adapter, _loraValidated)) return;
        // #2344: the embedding / LM-head sites are admitted once by LoraModelSites.Require and applied by CudaModelSiteLora; the per-layer contract sees in_proj / out_proj only.
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(CudaMamba3TransformerModel), Config.VocabSize, Config.HiddenSize, ModelSiteSupport.BothWithDora);
        Mamba3Lora.Validate(new CudaDoraFreeLayerView(new LayerWindowLoraAdapter(adapter, 0, _numLayers)), nameof(CudaMamba3TransformerModel), _numLayers,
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
        // #2164 review: a zero scale makes every delta zero (and adding it would turn -0 into +0): the base forward is the bit-identical answer, with no staging.
        if (LoraScale.IsZero(adapter))
            return state is null ? Forward(tokenIds, positions, deviceId, kvCache: null) : Forward(tokenIds, positions, deviceId, state);
        state?.AdapterBinding.RequireCanBind(adapter, nameof(CudaMamba3StateCache));   // a foreign-bound state is refused before any staging
        _context.MakeCurrent();
        if (!_kernels.HasLoraDeltaF16)
            throw new NotSupportedException("CUDA Mamba-3: lora_delta_f16.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        if (!ReferenceEquals(_loraStaged?.Source, adapter))
        {
            // #2164 review: stage (admitted inside CudaLoraWeightsF16.Stage) BEFORE releasing the previous adapter's factors, so a refusal or a failed allocation leaves the
            // previous staging intact instead of a freed one.
            var fresh = new CudaMoeLoraHook(adapter, numExperts: 1);
            _loraStaged?.Dispose();
            _loraStaged = fresh;
        }
        _loraStaged.TmpBf16Override = LoraTmpBf16Override;
        _loraStaged.Mutation = LoraMutation;
        _modelSite ??= new CudaModelSiteLora(_kernels) { DoraTables = site => new CudaModelSiteLora.DoraTable(site == LoraAdapter.EmbedTokensSite ? _tokenEmbedDevice : _lmHeadDevice, DotLLM.Core.Configuration.QuantizationType.F32, OnDevice: true) };   // F32 device tables (a tied head aliases the embedding)
        _modelSite.RequireKernels(nameof(CudaMamba3TransformerModel), f16Activations: false);
        _modelSite.EnsureScratch(adapter, tokenIds.Length);   // #2344: embedding gather / head stage-1 scratch, admitted before the forward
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

    /// <summary>
    /// Whole-batch admission (#2164 review), before ANY request runs:
    /// <list type="bullet">
    /// <item>every adapter is admitted;</item>
    /// <item>every state is a <see cref="CudaMamba3StateCache"/>;</item>
    /// <item>every state can be bound to its request's effective adapter (a zero-scale adapter runs the base forward);</item>
    /// <item>every adapter (re)staging the batch will do fits in free VRAM, walked in request order with the new factors allocated before the previous ones are freed.</item>
    /// </list>
    /// A refusal leaves every state untouched and runs no request.
    /// </summary>
    internal void AdmitBatch(IReadOnlyList<SequenceForwardRequest> requests)
    {
        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            if (r.MambaState is not null and not CudaMamba3StateCache)
                throw new ArgumentException($"CudaMamba3TransformerModel requires a CudaMamba3StateCache; request[{i}] has {r.MambaState.GetType().Name}.", nameof(requests));
            if (r.Adapter is { } a) RequireAdapterAcceptable(a);
        }
        static ILoraAdapter? Effective(ILoraAdapter? a) => a is not null && !LoraScale.IsZero(a) ? a : null;
        RecurrentAdapterBinding.RequireBatch(requests.Select((r, i) => ((r.MambaState as CudaMamba3StateCache)?.AdapterBinding, Effective(r.Adapter), $"request[{i}]'s {nameof(CudaMamba3StateCache)}")));

        ILoraAdapter? current = _loraStaged?.Source;
        long heldInitial = _loraStaged?.DeviceBytes ?? 0, heldCurrent = heldInitial;
        for (int i = 0; i < requests.Count; i++)
        {
            if (Effective(requests[i].Adapter) is not { } a || ReferenceEquals(a, current)) continue;
            long need = CudaLoraWeightsF16.PlannedBytes(a) + (long)requests[i].TokenIds.Length * a.Rank * sizeof(float);   // factors + the worst-case (F32) stage-1 tmp
            // The staging being replaced is still held while the new one is allocated; what earlier steps of the walk already released counts as free.
            CudaAdmission.EnsureFits($"LoRA adapter '{a.Name}' (rank {a.Rank}) for batch request[{i}]", need, releasedBytes: heldInitial - heldCurrent,
                remedies: "Use a lower-rank adapter, fewer distinct adapters per batch, or free GPU memory");
            current = a;
            heldCurrent = need;
        }
    }

    private void DisposeLora()
    {
        _modelSite?.Dispose();
        _modelSite = null;
        _loraStaged?.Dispose();
        _loraStaged = null;
        _lora = null;
        _loraValidated = null;
    }
}
