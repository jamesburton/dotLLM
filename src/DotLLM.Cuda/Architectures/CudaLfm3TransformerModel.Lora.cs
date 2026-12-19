using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Runtime LoRA for the CUDA LFM3 host (#2169, epic #2143): the ten sites of the shared contract <see cref="Lfm3LoraSites"/> (conv <c>in_proj</c> / <c>out_proj</c>, attention
/// <c>q_proj</c> / <c>k_proj</c> / <c>v_proj</c> / <c>attn_gate</c> / <c>o_proj</c>, dense <c>gate_proj</c> / <c>up_proj</c> / <c>down_proj</c>), the mirror of the CPU reference
/// <see cref="DotLLM.Models.Architectures.Lfm3TransformerModel"/> (#2199). The delta runs after the base projection of each adapted site, on the F32 activation scratch, through the fused
/// low-rank kernel (<see cref="CudaKernels.LaunchLoraDeltaF16"/>, #2110): F16 factors read directly (widened in registers, F32 accumulate), no widened copy of any weight. The packed base
/// weights are never touched or expanded. The attention-gate delta joins the gate LOGITS: the attention kernel applies the sigmoid, so adding the delta to the logit buffer is "before the sigmoid".
/// Any rank (the kernel loops), each site at its own rank and scale (<c>RankFor</c> / <c>ScaleFor</c>, #2207); a null adapter, or a site whose own scale is 0, launches no delta kernel, so the base kernels run exactly and the logits are bit-identical.
/// The conv state and the F16 K/V are adapter-dependent, so each is bound to its adapter through <see cref="LoraOwnership"/>: continuing either under another adapter (or under the base model) throws.
/// <b>Build-verified only on the dev host (no NVIDIA GPU).</b>
/// </summary>
public sealed unsafe partial class CudaLfm3TransformerModel
{
    private CudaLoraWeightsF16? _loraWeights;
    private ILoraAdapter? _activeLora;       // the adapter of the forward in flight (null = base)
    private nint _loraTmp;                   // [rows, rank], F32 or BF16
    private long _loraTmpBytes;
    private ILoraAdapter? _loraValidated;
    private CudaModelSiteLora? _modelSite;   // #2332: embedding / LM-head LoRA (the factors are _loraWeights' (ModelLayerIndex, site) entries)

    /// <summary>Test seam: the embedding / LM-head LoRA applier (mutants, launch count).</summary>
    internal CudaModelSiteLora? ModelSiteLoraForTest => _modelSite;
    private readonly object _stateOwner = new();   // identity of the model-owned conv state for LoraOwnership

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    /// <remarks>Whole-adapter admission through the shared contract; touches no device state.</remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        if (ReferenceEquals(adapter, _loraValidated)) return;
        // #2332: the embedding / LM-head sites are admitted once by LoraModelSites.Require and applied by CudaModelSiteLora; the per-layer contract sees the layer sites only.
        LoraDora.RequireNoLayerSiteDora(adapter, nameof(CudaLfm3TransformerModel), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // layer-site DoRA stays refused (#2375); the two model sites apply it (#2333)
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(CudaLfm3TransformerModel), Config.VocabSize, Config.HiddenSize, ModelSiteSupport.BothWithDora);
        Lfm3LoraSites.Validate(new CudaDoraFreeLayerView(new LayerWindowLoraAdapter(adapter, 0, Config.NumLayers)), nameof(CudaLfm3TransformerModel), Config);
        _loraValidated = adapter;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardCore(tokenIds, positions, deviceId, kvCache, tokenIds.Length > _allRowLogitsLimit, adapter);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState, bool lastTokenLogitsOnly)
        => ForwardCore(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly, adapter);

    /// <summary>Stages the adapter's F16 factors and sizes the stage-1 scratch for <paramref name="maxRows"/> rows. Called before any state is touched; a failure leaves the previous adapter live.</summary>
    private void PrepareLora(ILoraAdapter adapter, int maxRows)
    {
        RequireAdapterAcceptable(adapter);
        if (!_kernels.HasLoraDeltaF16)
            throw new NotSupportedException("CUDA LFM3 LoRA: lora_delta_f16.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        _context.MakeCurrent();
        if (!ReferenceEquals(_loraWeights?.Source, adapter))
        {
            _stream.Synchronize();    // the previous forward is complete; its factors may be freed
            long factorBytes = CudaLoraWeightsF16.PlannedBytes(adapter);   // each site at its own rank (#2207)
            AdmitGrowth(factorBytes, $"LFM3 LoRA factors '{adapter.Name}'");
            var staged = CudaLoraWeightsF16.Stage(adapter);    // if this throws the previous adapter's factors are still live
            var old = _loraWeights;
            _loraWeights = staged;
            old?.Dispose();
        }
        _modelSite ??= new CudaModelSiteLora(_kernels) { DoraTables = CudaModelSiteLora.TablesFromHostTables(() => _cpu.TokenEmbed, () => (_cpu.Output.Ptr, _cpu.Output.Qt)) };
        _modelSite.RequireKernels(nameof(CudaLfm3TransformerModel), f16Activations: false);
        _modelSite.EnsureScratch(adapter, maxRows);   // #2332: embedding gather / head stage-1 scratch, admitted before the forward
        int maxRank = 1;
        foreach (var (_, _, _, w) in adapter.EnumerateWeights()!) maxRank = Math.Max(maxRank, adapter.RankFor(in w));   // the stage-1 scratch holds the widest site
        long needBytes = Math.Max((long)maxRows * maxRank * (LoraTmpBf16 ? sizeof(ushort) : sizeof(float)), 4);
        if (_loraTmp == 0 || _loraTmpBytes < needBytes)
        {
            _stream.Synchronize();
            if (_loraTmp != 0) CudaDriverApi.cuMemFree_v2(_loraTmp);
            _loraTmp = 0; _loraTmpBytes = 0;
            AdmitGrowth(needBytes, "LFM3 LoRA stage-1 scratch");
            CudaDriverApi.cuMemAlloc_v2(out _loraTmp, (nuint)needBytes).ThrowOnError();
            _loraTmpBytes = needBytes;
        }
    }

    /// <summary>
    /// Binds the conv state and the KV handle to <paramref name="adapter"/> (null = base): continuing either under a different owner throws before anything is enqueued.
    /// A new sequence (position 0) restarts a state another owner left behind (the caller has already reset it).
    /// </summary>
    private void BindOwnership(IKvCache? cache, ILoraAdapter? adapter, int firstPosition)
    {
        if (LoraMutCuda == LoraMutantCuda.NoOwnershipGuard) return;
        bool continuing = firstPosition > 0;
        if (cache is not null) LoraOwnership.Bind(cache, adapter, continuing, hasHistory: cache.CurrentLength > 0, "KV cache");
        LoraOwnership.Bind(_stateOwner, adapter, continuing, hasHistory: true, "LFM3 conv state");
    }

    /// <summary><c>y += scale * (x B^T) A^T</c> for one site when the active adapter targets it, stream-ordered after the base projection.</summary>
    private void ApplyLora(int layer, string proj, nint x, nint y, int rows)
    {
        if (_activeLora is null || _loraWeights is null) return;
        switch (LoraMutCuda)
        {
            case LoraMutantCuda.SkipConv when proj is Lfm3LoraSites.InProj or Lfm3LoraSites.OutProj: return;
            case LoraMutantCuda.SkipAttention when proj is Lfm3LoraSites.QProj or Lfm3LoraSites.KProj or Lfm3LoraSites.VProj or Lfm3LoraSites.OProj: return;
            case LoraMutantCuda.SkipAttnGate when proj is Lfm3LoraSites.AttnGate: return;
            case LoraMutantCuda.SkipDense when proj is Lfm3LoraSites.GateProj or Lfm3LoraSites.UpProj or Lfm3LoraSites.DownProj: return;
            case LoraMutantCuda.WrongLayer: layer = (layer + 2) % Config.NumLayers; break;
        }
        if (!_loraWeights.TryGet(layer, proj, out nint a, out nint b, out int inDim, out int outDim, out int rank, out float scale)) return;   // this site's own rank and scale (#2207)
        if (scale == 0f) return;   // this site at scale 0 keeps the base kernel: y stays bit-identical (y + 0 would turn -0 into +0)
        if (LoraMutCuda == LoraMutantCuda.DropScale) scale = 1f;
        if (LoraMutCuda == LoraMutantCuda.GateDeltaAfterSigmoid && proj == Lfm3LoraSites.AttnGate) { ApplyGateDeltaAfterSigmoid(x, y, rows, inDim, outDim, rank, a, b, scale); return; }
        _kernels.LaunchLoraDeltaF16(x, b, a, _loraTmp, y, rows, inDim, outDim, rank, scale, _stream.Handle, tmpBf16: LoraTmpBf16, truncateTmpMutant: LoraTruncateTmpMutant);
    }

    /// <summary>
    /// Test mutant only: the gate delta joins the gate AFTER the sigmoid, <c>sigmoid(g) + d</c> instead of <c>sigmoid(g + d)</c>. The attention kernel applies the sigmoid itself, so the
    /// wrong value is fed through it as the logit <c>logit(sigmoid(g) + d)</c> (computed on the host: slow, test-only).
    /// </summary>
    private void ApplyGateDeltaAfterSigmoid(nint x, nint gate, int rows, int inDim, int outDim, int rank, nint a, nint b, float scale)
    {
        long n = (long)rows * outDim;
        nint delta = Scratch("lora_gate_mutant_delta", n * sizeof(float));
        CudaDriverApi.cuMemsetD8_v2(delta, 0, (nuint)(n * sizeof(float))).ThrowOnError();
        _kernels.LaunchLoraDeltaF16(x, b, a, _loraTmp, delta, rows, inDim, outDim, rank, scale, _stream.Handle, tmpBf16: LoraTmpBf16, truncateTmpMutant: LoraTruncateTmpMutant);
        _stream.Synchronize();
        var g = new float[n]; var d = new float[n];
        fixed (float* pg = g) CudaDriverApi.cuMemcpyDtoH_v2((nint)pg, gate, (nuint)(n * sizeof(float))).ThrowOnError();
        fixed (float* pd = d) CudaDriverApi.cuMemcpyDtoH_v2((nint)pd, delta, (nuint)(n * sizeof(float))).ThrowOnError();
        for (long i = 0; i < n; i++)
        {
            double p = 1.0 / (1.0 + Math.Exp(-g[i])) + d[i];
            p = Math.Clamp(p, 1e-6, 1 - 1e-6);
            g[i] = (float)Math.Log(p / (1 - p));
        }
        fixed (float* pg = g) CudaDriverApi.cuMemcpyHtoD_v2(gate, (nint)pg, (nuint)(n * sizeof(float))).ThrowOnError();
    }

    // Stage-1 tmp[rows, rank] storage: the same mode and strict parser as the Qwen3.5 hybrids (#2110; docs/PRECISION.md E22): BF16 by default since #2126 (the F32 exception was withdrawn),
    // DOTLLM_LORA_TMP=f32 opts out; any other value is an error.
    private static bool? s_loraTmpBf16Env;   // true (BF16) when unset

    private bool LoraTmpBf16 => LoraTmpBf16Override ?? (s_loraTmpBf16Env ??= CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));

    /// <summary>Test seam: stage-1 tmp storage (true = BF16, false = F32); null follows <c>DOTLLM_LORA_TMP</c> (BF16 when unset).</summary>
    internal bool? LoraTmpBf16Override { get; set; }

    /// <summary>Test mutant only (#2169): the BF16 stage-1 tmp is stored by truncation instead of round-to-nearest-even. No effect on the F32 tmp.</summary>
    internal bool LoraTruncateTmpMutant { get; set; }

    /// <summary>Test hook: the staged adapter and whether its device factors are still live.</summary>
    internal (ILoraAdapter? Source, bool Live) LoraWeightsStateForTest => (_loraWeights?.Source, _loraWeights is { IsDisposed: false });

    /// <summary>Test seam (mutants), default none; each must be caught by the GPU parity tests.</summary>
    internal enum LoraMutantCuda { None, SkipConv, SkipAttention, SkipAttnGate, SkipDense, WrongLayer, GateDeltaAfterSigmoid, DropScale, NoOwnershipGuard }

    internal LoraMutantCuda LoraMutCuda { get; set; }

    /// <summary>The identity object the conv state is bound to in <see cref="LoraOwnership"/> (test seam).</summary>
    internal object StateOwnerForTest => _stateOwner;

    private void DisposeLora()
    {
        _modelSite?.Dispose();
        _loraWeights?.Dispose();
        if (_loraTmp != 0) { CudaDriverApi.cuMemFree_v2(_loraTmp); _loraTmp = 0; }
    }
}
