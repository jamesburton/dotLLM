using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Runtime LoRA for the CUDA Qwen3.5 hybrid (Bonsai 2 / 2.5), issue #2097; the mirror of the CPU and Vulkan models. Factors are resident as F16
/// (<see cref="CudaLoraWeightsF16"/>) and read directly by the fused low-rank kernel (<see cref="CudaKernels.LaunchLoraDeltaF16"/>, #2110): widened in registers,
/// F32 accumulate, no per-site F32 widen scratch. The delta runs after the base projection of each adapted site, on the activation before any Hadamard
/// rotation; the packed base weights are untouched. A scale of 0 skips the launch, so <c>y</c> is bit-identical. The kernel launches are stream-ordered
/// with no allocation or sync, so the decode CUDA graph stays engaged under an adapter: the graph is captured per step with the adapter's pointers baked in,
/// and a capture-ahead step is keyed on the adapter identity (<c>_aheadLora</c>) so it can never replay under a different adapter or none. Only the MTP/DFlash
/// speculation is refused (the engine does not speculate with an adapter, and a verify here refuses one).
/// <b>Build-verified only on the dev host (no NVIDIA GPU); run the CUDA tests listed in the PR before merging.</b>
/// </summary>
public sealed unsafe partial class CudaQwen3HybridDenseTransformerModel
{
    private ILoraAdapter? _lora;
    private CudaLoraWeightsF16? _loraWeights;
    private nint _loraTmp;            // [rows, rank], BF16 (default) or F32
    private long _loraTmpBytes;
    private ILoraAdapter? _loraValidated;
    private CudaModelSiteLora? _modelSite;   // #2332: LM-head LoRA (factors: _loraWeights' (ModelLayerIndex, lm_head) entry); the embedding delta is added to the host rows

    /// <summary>Test seam: the embedding / LM-head LoRA applier (mutants, launch count).</summary>
    internal CudaModelSiteLora? ModelSiteLoraForTest => _modelSite;

    private ITensor ForwardWithAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache,
        ILoraAdapter? adapter, IMtpState? mtpState, bool lastTokenLogitsOnly)
    {
        if (_loraReleased is { IsEmpty: false }) DrainReleasedLora();   // #2143: on this model's thread, before anything of this forward is enqueued
        if (adapter is null) return ForwardCore(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly, mtpState);
        // The whole-model forward validates (single-slot memo); only the split host's head window skips it (ForwardHead, admitted by the host).
        ValidateLoraAdapter(adapter);
        // #2131: a zero delta would still turn -0 into +0 at every site; the base forward is bit-identical. It is exactly a no-adapter request, so the MTP state goes through
        // (its hidden-row capture must happen, or the next draft seeds from stale rows).
        if (LoraScale.IsZero(adapter))
            return ForwardCore(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly, mtpState);
        StageLora(adapter, tokenIds.Length);
        _lora = adapter;
        try { return ForwardCore(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly, mtpState); }
        finally { _lora = null; }
    }

    /// <summary>
    /// <c>ForwardHead</c> with a LoRA adapter (a <see cref="LayerWindowLoraAdapter"/> over the head's layers, #2143): stages the factors on THIS device as F16 and runs
    /// the head's layers with the adapter applied, like the whole-model forward.
    /// </summary>
    internal ITensor ForwardHead(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, IKvCache? kvCache, ILoraAdapter? adapter, bool resetSequence = false)
    {
        if (adapter is null || LoraScale.IsZero(adapter)) return ForwardHead(tokenIds, positions, kvCache, resetSequence);   // #2131: a zero delta is the base forward, bit-identical
        StageLora(adapter, tokenIds.Length);   // admitted before the head's state is reset (#2539)
        _lora = adapter;
        try { return ForwardHead(tokenIds, positions, kvCache, resetSequence); }
        finally { _lora = null; }
    }

    /// <summary>Validates the adapter against this model's layers (before any compute).</summary>
    internal void ValidateHeadAdapter(ILoraAdapter adapter) => ValidateLoraAdapter(adapter);

    /// <summary>
    /// Stages <paramref name="adapter"/>'s factors on this device (F16) and sizes the stage-1 tmp for <paramref name="rows"/> tokens, both admitted against free VRAM
    /// (<see cref="CudaAdmission"/>, like <c>CudaWindowLora</c>): a shortfall is a <see cref="DotLLM.Core.Configuration.DeviceMemoryAdmissionException"/>, a factor dtype or
    /// value the device cannot hold a <see cref="LoraNotSupportedException"/>. Nothing is allocated before admission, and on a refusal the previous adapter's factors stay
    /// live. Steady state (same adapter, tmp large enough) checks nothing and allocates nothing.
    /// </summary>
    private void StageLora(ILoraAdapter adapter, int rows)
    {
        _context.MakeCurrent();
        if (!_kernels.HasLoraDeltaF16)
            throw new NotSupportedException("CUDA Qwen3.5 hybrid: lora_delta_f16.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        if (!_loraReleasedRoots.IsEmpty) DrainReleasedHeadLora();
        if (_loraReleased is { IsEmpty: false }) DrainReleasedLora();
        // No ValidateLoraAdapter here: the split host admitted this window (ValidateHeadAdapter, cached per adapter), and the head's single-slot validation cache
        // would re-walk the adapter on every step of interleaved requests with different adapters (#2152 review item 5).
        if (!ReferenceEquals(_loraWeights?.Source, adapter))
        {
            // Stage (CudaLoraWeightsF16.Stage admits its F16 factors against free VRAM before allocating, #2140): if it throws the previous adapter's factors are still
            // live (they are freed only once the new ones exist, so they count as used).
            CudaLoraWeightsF16 staged;
            try { staged = CudaLoraWeightsF16.Stage(adapter); }
            catch (LoraNotSupportedException) { throw; }
            catch (Exception ex) when (ex is NotSupportedException or ArgumentException)
            {
                // A factor dtype or value this device cannot hold (e.g. Q8_0 factors, an F16 overflow): typed, so the server answers 4xx, not 500.
                throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' cannot be staged on this CUDA device: {ex.Message}");
            }
            var old = _loraWeights;
            _loraWeights = staged;
            DeviceAllocEpoch++;   // a graph captured ahead baked the old factor pointers
            old?.Dispose();
            _loraReleased?.Watch(adapter);   // #2143: freed when the registry releases it
        }
        if (LoraModelSites.Head(adapter) is not null || adapter.HasDora)
        {
            // DoRA g (#2333): the embedding table is read in place from the mapped GGUF the host rows decode from, the head from its raw quantized device copy. A Hadamard-latent table (Bonsai) stores
            // rotated rows, but the adapter and peft's norms live in the original basis (the vocabulary-axis norm is not rotation-invariant, and dW is not rotated): each stored row is streamed through the
            // inverse Hadamard and folded into the norms in one pass (CudaModelSiteLora.ComputeGInPrimalBasis); no rotated or merged table is built.
            _modelSite ??= new CudaModelSiteLora(_kernels) { DoraTables = site =>
            {
                CudaModelSiteLora.RowBasis? primal = _hadamard is { } h ? (rows, count, width) => h.RotateInverseInPlaceHost(rows, count, width) : null;
                return site == LoraAdapter.EmbedTokensSite ? new CudaModelSiteLora.DoraTable(_embedDataBase + (nint)_embedDataOffset, _tokenEmbedQt, ToPrimal: primal)
                    : new CudaModelSiteLora.DoraTable(_outputDevice, _outputQt, OnDevice: true, ToPrimal: primal);
            } };
            _modelSite.RequireKernels(nameof(CudaQwen3HybridDenseTransformerModel), f16Activations: false);
            _modelSite.EnsureScratch(adapter, rows);   // #2332: LM-head stage-1 scratch, admitted before the forward (the embedding delta is added to the host rows)
        }
        long needBytes = (long)rows * adapter.Rank * (LoraTmpBf16 ? sizeof(ushort) : sizeof(float));
        if (_loraTmp == 0 || _loraTmpBytes < needBytes)
        {
            CudaAdmission.EnsureFits($"LoRA delta scratch for {rows} rows x rank {adapter.Rank}", needBytes, releasedBytes: _loraTmpBytes,
                remedies: "Use a lower-rank adapter, a shorter prompt chunk, or free GPU memory");
            if (_loraTmp != 0) CudaDriverApi.cuMemFree_v2(_loraTmp);
            _loraTmp = 0; _loraTmpBytes = 0;   // freed: nothing may use the old pointer even if the allocation below fails
            DeviceAllocEpoch++;                // a graph captured ahead baked the old tmp pointer
            CudaDriverApi.cuMemAlloc_v2(out _loraTmp, (nuint)needBytes).ThrowOnError();
            _loraTmpBytes = needBytes;
        }
    }

    /// <inheritdoc/>
    /// <remarks>#2143: frees what this model staged for adapters the registry released; called by the server under the model's gate when an adapter goes,
    /// so an idle model (or one serving only base requests) does not hold a deleted adapter's device memory.</remarks>
    public void DrainReleasedLoraAdapters() { if (_loraReleased is { IsEmpty: false }) DrainReleasedLora(); }

    /// <summary>The base forwards' drain: only outside an adapter forward (which drained at its own start, before staging its adapter).</summary>
    private void DrainReleasedLoraOnBasePath() { if (_loraReleased is { IsEmpty: false } && _lora is null) DrainReleasedLora(); }

    // Adapters the registry released (#2143): their staged factors are freed at this model's next forward, on its own thread (LoraAdapterLifetime).
    private readonly LoraReleaseInbox _loraReleased = new();

    private void DrainReleasedLora()
    {
        while (_loraReleased is not null && _loraReleased.TryTake(out var released))
        {
            if (DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(_loraValidated, released)) _loraValidated = null;
            if (_loraWeights is not null && DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(_loraWeights.Source, released))
            {
                _context.MakeCurrent();
                DeviceAllocEpoch++;   // a graph captured ahead baked these factor pointers
                _loraWeights.Dispose();
                _loraWeights = null;
            }
        }
    }

    // Adapters released by their owner (#2143), as roots: the staged factors of a view of one (the split host's head window) go with it. Drained on the forward thread.
    private readonly System.Collections.Concurrent.ConcurrentQueue<ILoraAdapter> _loraReleasedRoots = new();

    /// <summary>Queues the release of this head's staged factors when they belong to <paramref name="adapter"/> or a view of it; freed at the next adapter forward. Any thread.</summary>
    /// <param name="adapter">The released adapter.</param>
    internal void ReleaseAdapter(ILoraAdapter adapter) => _loraReleasedRoots.Enqueue(LoraAdapterIdentity.Root(adapter));

    private void DrainReleasedHeadLora()
    {
        while (_loraReleasedRoots.TryDequeue(out var root))
        {
            if (_loraValidated is { } v && ReferenceEquals(LoraAdapterIdentity.Root(v), root)) _loraValidated = null;
            _modelSite?.Release(root);
            _tailSite?.Release(root);
            if (_loraWeights is { } staged && ReferenceEquals(LoraAdapterIdentity.Root(staged.Source), root))
            {
                _loraWeights = null;
                DeviceAllocEpoch++;   // a graph captured ahead baked these factor pointers
                staged.Dispose();
            }
        }
    }

    /// <inheritdoc/>
    /// <remarks>Admission surface: the forward's own site / shape validation, reported as a refusal before any request runs (#2143). Device staging (F16 range, VRAM) is checked when the factors are staged.</remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        try { ValidateLoraAdapter(adapter); }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException and not LoraNotSupportedException)
        { throw new LoraNotSupportedException(ex.Message); }
    }

    /// <summary>Every adapted site must exist on that layer kind with the base projection's shape (checked before anything is enqueued).</summary>
    private void ValidateLoraAdapter(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _loraValidated)) return;
        DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, nameof(CudaQwen3HybridDenseTransformerModel), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // #2171; layer-site DoRA stays refused (#2375), the two model sites apply it (#2333)
        var entries = adapter.EnumerateWeights()
            ?? throw new NotSupportedException($"LoRA adapter '{adapter.Name}' cannot enumerate its sites; the Qwen3.5 hybrid validates every site before compute.");
        var kinds = _layout.LayerKind;
        // #2332: the embedding / LM-head sites are admitted once (a head-only instance, the first layers of a split model, has no LM head); applied by CudaModelSiteLora / the host embedding rows.
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(CudaQwen3HybridDenseTransformerModel), Config.VocabSize, Config.HiddenSize, new ModelSiteSupport(Embedding: true, Head: !_isHeadOnly, Dora: true));
        foreach (var (layer, proj, region, w) in entries)
        {
            if (LoraModelSites.IsModelSiteEntry(layer)) continue;
            if (region != LoraRegion.Any)
                throw new NotSupportedException($"LoRA adapter '{adapter.Name}': region-scoped entries ('{proj}', {region}) are not supported by the Qwen3.5 hybrid.");
            if ((uint)layer >= (uint)_layers.Length)
                throw new ArgumentException($"LoRA adapter '{adapter.Name}' targets layer {layer}; the model has {_layers.Length} layers.");
            ref readonly DeviceLayer lw = ref _layers[layer];
            bool gdn = kinds[layer] == HybridLayerKind.GatedDeltaNet;
            (int inDim, int outDim) = proj switch
            {
                "in_proj_qkv" when gdn && lw.Gdn is not null => (lw.Gdn.Value.QkvInputDim, lw.Gdn.Value.QkvOutputDim),
                "in_proj_z" when gdn && lw.Gdn is not null => (lw.Gdn.Value.GateInputDim, lw.Gdn.Value.GateOutputDim),
                "in_proj_a" when gdn && lw.Gdn is not null => (lw.Gdn.Value.AlphaInputDim, lw.Gdn.Value.AlphaOutputDim),
                "in_proj_b" when gdn && lw.Gdn is not null => (lw.Gdn.Value.BetaInputDim, lw.Gdn.Value.BetaOutputDim),
                "out_proj" when gdn && lw.Gdn is not null => (lw.Gdn.Value.OutInputDim, lw.Gdn.Value.OutOutputDim),
                "q_proj" when !gdn && lw.FullAttn is not null => (lw.FullAttn.Value.QInputDim, lw.FullAttn.Value.QOutputDim),
                "k_proj" when !gdn && lw.FullAttn is not null => (lw.FullAttn.Value.KInputDim, lw.FullAttn.Value.KOutputDim),
                "v_proj" when !gdn && lw.FullAttn is not null => (lw.FullAttn.Value.VInputDim, lw.FullAttn.Value.VOutputDim),
                "o_proj" when !gdn && lw.FullAttn is not null => (lw.FullAttn.Value.OInputDim, lw.FullAttn.Value.OOutputDim),
                "gate_proj" => (lw.GateInputDim, lw.GateOutputDim),
                "up_proj" => (lw.UpInputDim, lw.UpOutputDim),
                "down_proj" => (lw.DownInputDim, lw.DownOutputDim),
                _ => throw new NotSupportedException(
                    $"LoRA adapter '{adapter.Name}': '{proj}' is not an adaptable site on layer {layer} ({(gdn ? "Gated DeltaNet" : "full attention")}) of the Qwen3.5 hybrid."),
            };
            if (w.InputDim != inDim || w.OutputDim != outDim)
                throw new ArgumentException(
                    $"LoRA adapter '{adapter.Name}' layer {layer} '{proj}' is {w.InputDim}x{w.OutputDim}; the base projection is {inDim}x{outDim}.");
        }
        _loraValidated = adapter;
    }

    /// <summary><c>y += scale * (x B^T) A^T</c> for one site when the active adapter targets it: the fused F16-factor kernel, stream-ordered after the base projection.</summary>
    private void ApplyLoraF32(int layer, string proj, nint x, nint y, int seqLen)
    {
        if (_lora is null || _loraWeights is null) return;
        if (!_loraWeights.TryGet(layer, proj, out nint a, out nint b, out int inDim, out int outDim, out int rank, out float scale)) return;
        if (LoraMutCuda == LoraMutantCuda.SkipAll || scale == 0f) return;   // scale 0: y stays bit-identical (y + 0 would turn -0 into +0)
        if (LoraMutCuda == LoraMutantCuda.DropScale) scale = 1f;
        int passes = LoraMutCuda == LoraMutantCuda.ApplyTwice ? 2 : 1;
        int rankA = LoraMutCuda == LoraMutantCuda.RankOffByOne && rank > 1 ? rank - 1 : rank;
        for (int p = 0; p < passes; p++)
            _kernels.LaunchLoraDeltaF16(x, b, a, _loraTmp, y, seqLen, inDim, outDim, rank, scale, _stream.Handle, rankA, LoraTmpBf16);
    }

    // LoRA stage-1 tmp[rows, rank] storage (#2110): BF16 by default since 2026-12-03 (docs/PRECISION.md E22: the F32 exception was withdrawn; the CUDA KL 1e-3 that motivated it is the W2A8 int8-activation noise floor,
    // not the rounding's cost). DOTLLM_LORA_TMP=f32 opts out to F32 tmp (4 bytes); bf16 is also accepted (2 bytes, widened on read, F32 accumulate).
    private static bool? s_loraTmpBf16Env;

    /// <summary>Test hook: the staged adapter and whether its device factors are still live (a failed re-staging must leave the previous adapter intact).</summary>
    internal (ILoraAdapter? Source, bool Live) LoraWeightsStateForTest => (_loraWeights?.Source, _loraWeights is { IsDisposed: false });

    /// <summary>Parses <c>DOTLLM_LORA_TMP</c> once (throws an <see cref="ArgumentException"/> naming the bad value); called at model load so a typo never surfaces mid-decode.</summary>
    internal static void ValidateLoraTmpEnv() => _ = LoraTmpBf16FromEnv();

    private static bool LoraTmpBf16FromEnv() => s_loraTmpBf16Env ??= ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP"));

    /// <summary>Unset or <c>bf16</c> means BF16 (the default since 2026-12-03, docs/PRECISION.md E22), <c>f32</c> means F32 (the opt-out); any other value (for example <c>fp32</c>) is an error rather than a silent default.</summary>
    internal static bool ParseLoraTmpEnv(string? v) => CudaMoeLoraHook.ParseTmpEnv(v, allowQ8: false) == CudaMoeLoraHook.TmpStorage.Bf16;   // q8_0 (Qwen4-Exp only, #2228) is ignored with a one-time warning here, never an error mid-forward

    /// <summary>
    /// Store the stage-1 <c>tmp[rows, rank]</c> as BF16 (2 bytes, widened on read, F32 accumulate) instead of F32 (#2110). Default on (BF16);
    /// <c>DOTLLM_LORA_TMP=f32</c> or this override (tests) turns it off. Part of the captured graph body, so a change takes effect on the next capture
    /// (the ahead capture is invalidated when it flips).
    /// </summary>
    internal bool? LoraTmpBf16Override { get; set; }

    private bool LoraTmpBf16 => LoraTmpBf16Override ?? LoraTmpBf16FromEnv();

    /// <summary>The tmp mode as part of the decode-graph key: irrelevant (false) when no adapter is active, so a plain decode never reads the env.</summary>
    private bool GraphTmpBf16 => _lora is not null && LoraTmpBf16;

    /// <summary>Test seam (mutants), default none.</summary>
    internal enum LoraMutantCuda { None, ApplyTwice, SkipAll, DropScale, RankOffByOne, StaleGraphKey }

    internal LoraMutantCuda LoraMutCuda { get; set; }

    private CudaModelSiteLora? _tailSite;   // #2333: the split host's CPU-tail LM-head DoRA g (host F16 read by the tail; this model owns the CUDA context its device copy needs)

    /// <summary>
    /// Split host only (#2333): builds, once per adapter, the F16 DoRA g of the CPU tail's LM head from the tail's base table (<paramref name="headTable"/>: host pointer, quant type, and for a
    /// Hadamard-folded head the row restore to the original basis). Call before the head half runs, so a refusal leaves both halves untouched. A no-op for plain LoRA.
    /// </summary>
    /// <param name="tailWindow">The tail's adapter window (the head site, no embedding).</param>
    /// <param name="headTable">The tail's lm_head table.</param>
    internal void PrepareTailHeadDora(ILoraAdapter tailWindow, CudaModelSiteLora.DoraTable headTable)
    {
        if (!tailWindow.HasDora) return;
        _context.MakeCurrent();
        _tailSite ??= new CudaModelSiteLora(_kernels);
        _tailSite.DoraTables = site => site == LoraAdapter.LmHeadSite ? headTable : null;
        _tailSite.EnsureDora(tailWindow);
    }

    /// <summary>The host F16 g of the tail's LM head for <paramref name="tailWindow"/> (the tail applies it), 0 for plain LoRA.</summary>
    internal nint TailHeadDoraG(ILoraAdapter tailWindow) => _tailSite?.HostHeadG(tailWindow) ?? 0;

    /// <summary>Test seam: the tail's DoRA site (mutants, the bounce counter).</summary>
    internal CudaModelSiteLora? TailSiteForTest => _tailSite;

    private void DisposeLora()
    {
        _tailSite?.Dispose();
        _tailSite = null;
        _modelSite?.Dispose();
        _modelSite = null;
        _loraWeights?.Dispose();
        if (_loraTmp != 0) { CudaDriverApi.cuMemFree_v2(_loraTmp); _loraTmp = 0; }
    }
}
