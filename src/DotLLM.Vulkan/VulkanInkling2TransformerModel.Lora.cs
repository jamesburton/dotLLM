using DotLLM.Models.Neutrino2;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan Inkling 2 model (#2143): the mirror of the CPU reference and the same site contract (<see cref="Inkling2Lora"/>). Every projection is an adapter site: the dense
/// projections, the router, the routed experts (gate / up / down) and the loop controllers. Factors are resident F16 (BF16 / F32 by <c>DOTLLM_VK_LORA_FACTORS</c>) with <c>alpha / rank</c> folded into
/// <c>B</c>, packed per layer (<see cref="VulkanInkling2LoraAdapter"/>), widened in registers with F32 accumulate; <b>no rank cap and no site-count cap</b>. The delta of a site is two dispatches
/// recorded in the chunk's command buffer right after the base projection (<c>inkling2_lora_b</c>: <c>tmp = B x</c>; <c>inkling2_lora_a</c>: <c>y += A tmp</c>, one rounding to the activation type),
/// in the same activation format as the rest of the chunk (BF16 / F16 / F32 arms).
/// <para>
/// The fused MoE kernels cannot be post-added to (the router's logits, the gate / up SITU and the routing-weighted down sum are inside them), so while an adapter has the site the model runs their LoRA variants:
/// <c>inkling2_route_lora</c> adds a router-logit delta before the sigmoid and top-k; <c>inkling2_moe_gate_up_lora_*</c> adds the per-(token, slot) gate / up delta after the per-expert scale and before SITU;
/// <c>inkling2_moe_down_lora_*</c> adds the down delta after the scale and before the routing weight. The per-(token, slot) deltas come from the indexed form of the two delta kernels: the routed expert
/// of every row picks its factors from the layer's expert-to-unit table, and an expert the adapter does not target contributes zero. Quantized weights are never widened or merged.
/// </para>
/// </summary>
public sealed unsafe partial class VulkanInkling2TransformerModel
{
    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    public bool SupportsImageLora => true;

    /// <summary>
    /// The site names this host's LoRA admission accepts (#2215; routed experts as <c>mlp.experts.0.*</c> samples of the <c>mlp.experts.{j}.*</c> pattern). Admission asserts every
    /// accepted site is one of them (<see cref="IsVulkanLoraSiteName"/>, exactly <see cref="Inkling2Lora.Classify"/> != None), and the uploader (<see cref="VulkanInkling2LoraAdapter"/>,
    /// its own per-layer slabs) stages every entry under <see cref="LoraSiteContract"/>: nothing is skipped by name.
    /// </summary>
    internal static readonly string[] VulkanLoraSiteNames =
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_attn", "attn_sink_proj", "rel_proj", "k_conv_proj", "v_conv_proj", Inkling2Lora.Router,
         .. Inkling2Lora.ControllerKinds.SelectMany(k => Inkling2Lora.ControllerMats.Select(m => $"controllers.{k}.{m}")),
         "mlp.experts.0.gate_proj", "mlp.experts.0.up_proj", "mlp.experts.0.down_proj"];

    /// <summary>True when <paramref name="proj"/> is a site this host admits (the predicate admission uses).</summary>
    internal static bool IsVulkanLoraSiteName(string proj) => Inkling2Lora.Classify(proj) != Inkling2Lora.SiteKind.None;

    /// <summary>This host's uploader contract (#2215): every admitted site is staged by its own uploader (experts as indexed per-layer units); nothing is applied elsewhere.</summary>
    internal static readonly VulkanLoraAdapter.SiteContract LoraSiteContract = new(nameof(VulkanInkling2TransformerModel));

    private ILoraAdapter? _loraValidated;
    private VulkanLoraAdapter.FactorFormat _loraValidatedFormat;
    private VulkanInkling2LoraAdapter? _loraCached;
    private VulkanInkling2LoraAdapter? _lora;   // the adapter of the forward in flight
    private VulkanDevice.Buffer? _loraTmp;
    private long _loraTmpElems;
    private readonly Dictionary<Inkling2ActFormat, (VulkanDevice.Buffer Router, VulkanDevice.Buffer GateUp, VulkanDevice.Buffer Down)> _loraDeltas = new();

    /// <summary>Test seam (mutants): the deliberate defect to apply (default none).</summary>
    internal enum LoraMutantVk
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>Skips the site named by <see cref="LoraMutSite"/> (a trailing <c>*</c> matches a prefix).</summary>
        SkipSite,
        /// <summary>Consults the adapter of another layer of the same kind (<c>(layer + 2) % layers</c>).</summary>
        WrongLayer,
        /// <summary>Applies on the first pass only.</summary>
        Pass0Only,
        /// <summary>The expert gate and up deltas swap halves.</summary>
        SwapGateUp,
        /// <summary>The image prefill runs the base model.</summary>
        DropOnImages,
        /// <summary>Shader placement (spec constant): the expert gate / up / down delta joins BEFORE the per-expert scale instead of after it.</summary>
        DeltaBeforeExpertScale,
        /// <summary>Shader placement (spec constant): the expert down delta joins AFTER the routing weight (unweighted) instead of before it.</summary>
        DownDeltaAfterRoutingWeight,
    }

    internal LoraMutantVk LoraMut { get; set; }

    /// <summary>
    /// Stage-1 <c>tmp[rows, rank]</c> storage: BF16 by default (2 bytes, F32 accumulate, one rounding on store; precision rule 1, #2142), F32 with <c>DOTLLM_LORA_TMP=f32</c> or this override (tests),
    /// and always F32 with F32 factors (the measurement control). Any other env value is an error. Needs the 16-bit storage the Inkling 2 activation arms already require.
    /// </summary>
    internal bool? LoraTmpBf16Override { get; set; }

    private static bool? s_tmpBf16Env;
    private bool Tmp16 => (_loraCached?.Format ?? VulkanLoraAdapter.FactorFormat.F16) != VulkanLoraAdapter.FactorFormat.F32
                          && (LoraTmpBf16Override ?? (s_tmpBf16Env ??= VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP"))));
    private string TmpName => Tmp16 ? "_t16" : "";
    private string TmpKey => Tmp16 ? "|t16" : "";
    private long TmpElemBytes => Tmp16 ? sizeof(ushort) : sizeof(float);

    internal string? LoraMutSite { get; set; }

    /// <summary>Test seam: the factor storage format of the next adapter upload (null = <c>DOTLLM_VK_LORA_FACTORS</c>, F16 by default).</summary>
    internal VulkanLoraAdapter.FactorFormat? FactorFormatOverride { get; set; }

    /// <summary>Delta stage dispatches recorded (proof hook: the hooks ran), dense and expert-indexed.</summary>
    internal long LoraDenseDispatches { get; private set; }
    internal long LoraExpertDispatches { get; private set; }

    /// <summary>Device bytes of the factors of the adapter last used.</summary>
    internal long LastLoraDeviceBytes => _loraCached?.DeviceBytes ?? 0;

    /// <inheritdoc/>
    /// <remarks>Whole-adapter admission before any device work (<see cref="Inkling2Lora.Validate"/>); there is no rank or site-count limit.</remarks>
    /// <remarks>
    /// Also admits what the upload would otherwise only discover at the first forward (#2143), each as <see cref="LoraNotSupportedException"/>: a bad <c>DOTLLM_VK_LORA_FACTORS</c> /
    /// <c>DOTLLM_LORA_TMP</c>, a factor value outside the F16 storage range, a layer slab over the device's storage-buffer range (<see cref="VulkanInkling2LoraAdapter.Admit"/>).
    /// </remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(VulkanInkling2TransformerModel), _vocab, _H, VulkanModelSiteSupport.BothDora);   // #2333: first; DoRA on embed_tokens / lm_head applies (g on the host), any other magnitude is refused by name
        VulkanLoraAdapter.FactorFormat format;
        try
        {
            format = FactorFormatOverride ?? VulkanLoraAdapter.FormatFromEnvironment();
            if (format != VulkanLoraAdapter.FactorFormat.F32 && LoraTmpBf16Override is null) s_tmpBf16Env ??= VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP"));
        }
        catch (ArgumentException e) { throw new LoraNotSupportedException($"LoRA '{adapter.Name}': {e.Message}"); }
        if (ReferenceEquals(adapter, _loraValidated) && format == _loraValidatedFormat && (!adapter.HasDora || _doraKeyValidated == LoraAdapterMath.ScaleKey(adapter))) return;
        Inkling2Lora.Validate(adapter, Config, nameof(VulkanInkling2TransformerModel), VulkanModelSiteSupport.BothDora, appliesDora: true);   // #2516: layer-site DoRA applies (g epilogues / MoE shader variants)
        foreach (var (layerIx, proj, _, _) in adapter.EnumerateWeights()!)
            if (!LoraModelSites.IsModelSiteEntry(layerIx) && !IsVulkanLoraSiteName(proj))   // #2215: an admitted site must be a declared site name (the uploader contract test relies on it)
                throw new InvalidOperationException($"{nameof(VulkanInkling2TransformerModel)} admitted LoRA site '{proj}', which is missing from {nameof(VulkanLoraSiteNames)}.");
        VulkanInkling2LoraAdapter.Admit(adapter, format, _nPhys, VulkanInkling2LoraAdapter.SlabRange(_device));
        PrepareLayerDora(adapter);   // g of every layer-site magnitude on the host, refusing by name what cannot be applied
        _loraValidated = adapter;
        _loraValidatedFormat = format;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
    {
        if (adapter is null) return Forward(tokenIds, positions, deviceId, kvCache);
        return ForwardCore(tokenIds, positions, deviceId, lastOnly: false, adapter: adapter);
    }

    /// <summary>
    /// <see cref="ForwardWithImages(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IReadOnlyList{ImageSpan}, IKvCache?, bool)"/> with a runtime LoRA adapter: the delta applies to every row of the text graph
    /// (image-embedding rows included), never to the vision encoder.
    /// </summary>
    public ITensor ForwardWithImages(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IReadOnlyList<ImageSpan> images, IKvCache? kvCache, bool lastTokenLogitsOnly,
                                     ILoraAdapter? adapter)
    {
        if (adapter is null) return ForwardWithImages(tokenIds, positions, deviceId, images, kvCache, lastTokenLogitsOnly);
        ArgumentNullException.ThrowIfNull(images);
        for (int i = 0; i < images.Count; i++)
            if (images[i].Embeddings.Dimension != _H)
                throw new ArgumentException($"image embeddings are {images[i].Embeddings.Dimension}-wide, the model hidden size is {_H}.", nameof(images));
        return ForwardCore(tokenIds, positions, deviceId, lastTokenLogitsOnly, images, adapter: LoraMut == LoraMutantVk.DropOnImages ? null : adapter);
    }

    // ───────────────────────────── adapter lifetime ─────────────────────────────

    /// <summary>Makes <paramref name="adapter"/> the active adapter of the next forward: admits it whole, uploads it (cached for the last adapter used) and sizes the delta scratch.</summary>
    private void BeginLora(ILoraAdapter adapter)
    {
        RequireAdapterAcceptable(adapter);
        var wanted = _loraValidatedFormat;   // admitted (and parsed) by RequireAdapterAcceptable just above
        if (!ReferenceEquals(_loraCached?.Source, adapter) || _loraCached!.Format != wanted)
        {
            // A forward is synchronous (the submission is waited on before it returns), so nothing in flight still reads the previous adapter's buffers.
            if (_loraCached is { } old) { _deviceBytes -= old.DeviceBytes; old.Dispose(); }
            _loraCached = null;
            foreach (var k in _kernels.Values)
                if (k.Name.StartsWith("inkling2_lora_", StringComparison.Ordinal) || k.Name.StartsWith("inkling2_dora_", StringComparison.Ordinal) || k.Name.StartsWith("inkling2_moe_", StringComparison.Ordinal)
                    || k.Name.StartsWith("n2_moe_", StringComparison.Ordinal) || k.Name.StartsWith("inkling2_route_", StringComparison.Ordinal)) k.InvalidateDescriptorCache();   // a recycled buffer handle must not bind a stale set
            _loraCached = VulkanInkling2LoraAdapter.Upload(_device, adapter, wanted, _nPhys, _experts, adapter.HasDora ? (layer, proj) => DoraGOf(adapter, layer, proj) : null);
            _deviceBytes += _loraCached.DeviceBytes;
        }
        var vk = _loraCached!;
        long rows = (long)_chunk * Math.Max(1, _topk);
        long need = rows * vk.Rank * TmpElemBytes;   // bytes: the element size follows the tmp mode
        if (_loraTmp is null || _loraTmpElems < need)
        {
            if (_loraTmp is { } oldTmp) { _deviceBytes -= oldTmp.Size; oldTmp.Dispose(); }
            _loraTmp = _device.AllocateDeviceLocal(Math.Max(16, need));
            _deviceBytes += _loraTmp.Size;
            _loraTmpElems = need;
            foreach (var k in _kernels.Values)
                if (k.Name.StartsWith("inkling2_lora_", StringComparison.Ordinal)) k.InvalidateDescriptorCache();
        }
        _lora = vk;
        StageModelSites(adapter, wanted);
    }

    // ───────────────────────────── model sites (#2333) ─────────────────────────────

    /// <summary>Test seam (#2333): a mutant of the embedding / LM-head sites (the enum shared with the other Vulkan hosts); default none.</summary>
    internal ModelSiteLoraMutant ModelSiteMutant { get; set; }

    /// <summary>Proof hooks (#2333): chunks whose embedding / head delta was recorded.</summary>
    internal (long Embedding, long Head) ModelSiteApplied => (_msEmbedding, _msHead);
    private long _msEmbedding, _msHead;

    /// <summary>The embed_tokens / lm_head factors of the adapter in flight (null: none, or no forward in flight). Staged by <see cref="VulkanLoraAdapter"/> (own rank and scale per site, the format of the layer slabs).</summary>
    private VulkanLoraAdapter? _msCur, _msCache;
    private VulkanDevice.Buffer? _msTmp, _msTokens;
    private static readonly VulkanLoraAdapter.SiteContract ModelSiteContract = new(nameof(VulkanInkling2TransformerModel), OnlyModelSites: true, ModelSiteDora: true);

    private VulkanModelSiteLora? _msDora;

    /// <summary>The DoRA machinery shared with the other Vulkan hosts; base tables are the GGUF's Q8_0 token_embd / output rows.</summary>
    private VulkanModelSiteLora ModelSiteDoraHelper => _msDora ??= new VulkanModelSiteLora(_device, _spvDir)
    {
        TableProvider = embedding =>
        {
            if (_n2m is { HasVocab: true }) return null;   // the tiered vocabulary has no dense table: rows stream through RowProvider
            var d = _gguf!.TensorsByName[embedding ? Inkling2Tensors.TokenEmbd : Inkling2Tensors.Output];
            return new ModelSiteTable(_gguf.TensorDataPointer(d), d.QuantizationType, _vocab, _H);
        },
        RowProvider = embedding =>
        {
            if (_n2m is not { HasVocab: true } n2) return null;
            var v = n2.HostVocab ??= new Neutrino2Vocab(n2.Src.Mac, n2.Src.Srv);
            return (embedding ? v.EmbedRow : v.HeadRow, _vocab, _H);
        },
    };

    private void StageModelSites(ILoraAdapter adapter, VulkanLoraAdapter.FactorFormat format)
    {
        _msCur = null;
        if (!LoraModelSites.HasAny(adapter))
        {
            if (_msCache is not null) { _deviceBytes -= _msCache.DeviceBytes; _msCache.Dispose(); _msCache = null; }
            return;
        }
        if (_msCache is null || !ReferenceEquals(_msCache.Source, adapter) || _msCache.Format != format)
        {
            if (_msCache is not null) { _deviceBytes -= _msCache.DeviceBytes; _msCache.Dispose(); _msCache = null; }
            _msCache = VulkanLoraAdapter.UploadAs(_device, adapter, format, ModelSiteContract);
            _deviceBytes += _msCache.DeviceBytes;
            foreach (var k in _kernels.Values)
                if (k.Name.StartsWith("inkling2_embed_lora", StringComparison.Ordinal) || k.Name.StartsWith("n2_embed_lora", StringComparison.Ordinal) || k.Name.StartsWith("inkling2_head_lora", StringComparison.Ordinal)) k.InvalidateDescriptorCache();
        }
        _msCur = _msCache;
        if (VulkanModelSiteLora.HasMagnitude(_msCur, LoraAdapter.EmbedTokensSite) || VulkanModelSiteLora.HasMagnitude(_msCur, LoraAdapter.LmHeadSite))
            ModelSiteDoraHelper.PrepareDora(_msCur);   // g per DoRA site on the host from the Q8_0 base table, once per staged adapter
        int rank = Math.Max(1, _msCur.MaxModelSiteRank);
        long need = (long)_chunk * rank * sizeof(float);
        if (_msTmp is null || _msTmp.Size < need)
        {
            if (_msTmp is not null) { _deviceBytes -= _msTmp.Size; _msTmp.Dispose(); }
            _msTmp = _device.AllocateDeviceLocal(Math.Max(16, need));
            _deviceBytes += _msTmp.Size;
            foreach (var k in _kernels.Values)
                if (k.Name.StartsWith("inkling2_head_lora", StringComparison.Ordinal)) k.InvalidateDescriptorCache();
        }
    }

    /// <summary>
    /// The embedding gather with the delta joined to the table row BEFORE <c>token_embd_norm</c> (the CPU reference's order: <c>RmsNorm(E[id] + delta) * gamma</c>, so the result is a merged table).
    /// Returns false (the plain gather runs) when the adapter has no live embedding site. Image rows overwrite their rows afterwards (they are not token lookups).
    /// </summary>
    private bool RecordEmbeddingWithLora(ReadOnlySpan<int> ids)
    {
        if (ModelSiteMutant == ModelSiteLoraMutant.DropEmbedding) return false;
        if (VulkanModelSiteLora.ActiveEmbedding(_msCur) is not { } w) return false;
        bool embDora = VulkanModelSiteLora.HasMagnitude(_msCur, LoraAdapter.EmbedTokensSite);
        if (w.InputDim != _vocab || w.OutputDim != _H)
            throw new InvalidOperationException($"LoRA embed_tokens factors {w.InputDim}x{w.OutputDim} do not match the embedding table {_vocab}x{_H}.");
        int Tc = ids.Length;
        var dids = _ids;
        if (ModelSiteMutant == ModelSiteLoraMutant.EmbeddingTokenPlusOne)
        {
            _msTokens ??= _device.Allocate(Math.Max(16, (long)_chunk * sizeof(int)));
            var shifted = new int[Tc];
            for (int i = 0; i < Tc; i++) shifted[i] = (ids[i] + 1) % _vocab;
            _device.Upload(MemoryMarshal.AsBytes(shifted.AsSpan()), _msTokens);
            KernelSupport.HostToComputeBarrier(_cmd);
            dids = _msTokens;
        }
        uint vstride = ModelSiteMutant == ModelSiteLoraMutant.EmbeddingWrongStride ? (uint)w.Rank : (uint)_vocab;
        float dscale = ModelSiteMutant == ModelSiteLoraMutant.EmbeddingDoubled ? 2f : 1f;
        if (_msCur!.Source.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite) is { } ew && _msCur.Source.ScaleFor(in ew) == 0f) dscale = 0f;   // scale 0 + DoRA: only g applies
        var g = embDora ? ModelSiteDoraHelper.GBuffer(_msCur, LoraAdapter.EmbedTokensSite) : null;
        uint gMode = g is null || ModelSiteMutant == ModelSiteLoraMutant.DoraDropG ? 0u : ModelSiteMutant == ModelSiteLoraMutant.DoraShiftedG ? 2u : 1u;
        if (_n2m is { HasVocab: true })
        {
            RecordN2Embed(Tc, w.A, w.B, dids, g, (uint)w.Rank, FactorCode(_msCur!), vstride, dscale, gMode);
            _msEmbedding++;
            return true;
        }
        var k = Kernel("embl", "inkling2_embed_lora", 8, 8);
        Run(k, 1u << 3, [(uint)_H, (uint)_vocab, F(_eps), (uint)w.Rank, FactorCode(_msCur!), vstride, F(dscale), gMode], (uint)Tc, 1, 1, _embedMat.Buf, _ids, _tokEmbNorm, _x0, w.A, w.B, dids, g ?? _dummy);
        _msEmbedding++;
        return true;
    }

    private static uint FactorCode(VulkanLoraAdapter a) => a.Format == VulkanLoraAdapter.FactorFormat.F32 ? 2u : (uint)a.Format;

    /// <summary>The LM-head delta on the raw F32 logits (before the final soft-cap): <c>logits += A (B x)</c>, x the final normed rows from element <paramref name="xOff"/>, F32 tmp.</summary>
    private void RecordHeadLora(VulkanDevice.Buffer x, VulkanDevice.Buffer logits, int rows, long xOff)
    {
        if (ModelSiteMutant == ModelSiteLoraMutant.DropHead) return;
        if (VulkanModelSiteLora.ActiveHead(_msCur) is not { } w) return;
        if (w.InputDim != _H || w.OutputDim != _vocab)
            throw new InvalidOperationException($"LoRA lm_head factors {w.InputDim}x{w.OutputDim} do not match the head {_H}x{_vocab}.");
        var kb = Kernel("headb", "inkling2_head_lora_b", 3, 5);
        var ka = Kernel("heada", "inkling2_head_lora_a", 3, 4, false);
        bool headDelta = !(_msCur!.Source.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite) is { } hw && _msCur.Source.ScaleFor(in hw) == 0f);
        for (int rep = headDelta ? (ModelSiteMutant == ModelSiteLoraMutant.HeadDoubled ? 2 : 1) : 0; rep > 0; rep--)
        {
            Run(kb, 1u << 2, [(uint)_H, (uint)w.Rank, (uint)rows, FactorCode(_msCur!), (uint)xOff], (uint)w.Rank, (uint)rows, 1, x, w.B, _msTmp!);
            Run(ka, 1u << 2, [(uint)_vocab, (uint)w.Rank, (uint)rows, FactorCode(_msCur!)], (uint)((_vocab + 63) / 64), (uint)rows, 1, _msTmp!, w.A, logits);
        }
        if (VulkanModelSiteLora.HasMagnitude(_msCur, LoraAdapter.LmHeadSite))
        {
            // DoRA head: logits = g (.) (W h + s A B h) per vocab row, on the raw logits before the soft-cap; the helper's own barriers order it after the delta.
            ModelSiteDoraHelper.Mutant = ModelSiteMutant;
            ModelSiteDoraHelper.ApplyG(_cmd, _msCur!, LoraAdapter.LmHeadSite, logits, rows, _vocab);
            _pendingW.Clear(); _pendingR.Clear();
        }
        _msHead++;
    }

    private (VulkanDevice.Buffer Router, VulkanDevice.Buffer GateUp, VulkanDevice.Buffer Down) LoraDeltaScratch()
    {
        if (_loraDeltas.TryGetValue(_act, out var s)) return s;
        s = (Own(_device.AllocateDeviceLocal(Math.Max(16, (long)_chunk * _experts * ActBytes))),
             Own(_device.AllocateDeviceLocal(Math.Max(16, (long)_chunk * _topk * 2 * _ff * ActBytes))),
             Own(_device.AllocateDeviceLocal(Math.Max(16, (long)_chunk * _topk * _H * ActBytes))));
        _deviceBytes += s.Router.Size + s.GateUp.Size + s.Down.Size;
        _loraDeltas[_act] = s;
        return s;
    }

    // ───────────────────────────── site lookup ─────────────────────────────

    private static bool SiteMatches(string site, string? pattern)
        => pattern is not null && (pattern.EndsWith('*') ? site.StartsWith(pattern.AsSpan(0, pattern.Length - 1), StringComparison.Ordinal) : site == pattern);

    /// <summary>The layer slab consulted for this visit (null when the site is skipped by a mutant or the adapter has nothing on the layer).</summary>
    private VulkanInkling2LoraAdapter.LayerSlab? LoraSlab(int slotIx, int ip, string site)
    {
        if (_lora is null) return null;
        switch (LoraMut)
        {
            case LoraMutantVk.SkipSite when SiteMatches(site, LoraMutSite): return null;
            case LoraMutantVk.WrongLayer: ip = (ip + 2) % _nPhys; break;
            case LoraMutantVk.Pass0Only when slotIx >= _nPhys: return null;
        }
        return _lora.Layers[ip];
    }

    private bool LoraDenseSite(int slotIx, int ip, string site, out VulkanInkling2LoraAdapter.LayerSlab slab, out int unit)
    {
        unit = 0; slab = null!;
        if (LoraSlab(slotIx, ip, site) is not { } s || !s.Dense.TryGetValue(site, out unit)) return false;
        slab = s;
        return true;
    }

    private bool LoraExpertGroup(int slotIx, int ip, string kind, out VulkanInkling2LoraAdapter.LayerSlab slab, out int tabOff)
    {
        tabOff = 0; slab = null!;
        if (LoraSlab(slotIx, ip, "mlp.experts.*." + kind) is not { } s || !s.Groups.TryGetValue(kind, out tabOff)) return false;
        slab = s;
        return true;
    }

    // ───────────────────────────── delta dispatches ─────────────────────────────

    /// <summary>
    /// Dense site: <c>y[t, :] (+)= (alpha / rank) A (B x[t, :])</c> for the <paramref name="rows"/> rows of <paramref name="x"/> ([rows, inDim], activation type). <paramref name="mode"/> 0 accumulates into
    /// <paramref name="y"/>, 1 overwrites it (the router delta buffer). No-op when the adapter has no entry for (<paramref name="ip"/>, <paramref name="site"/>).
    /// </summary>
    private void LoraDense(int slotIx, int ip, string site, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int rows, int inDim, int outDim, uint mode = 0)
    {
        if (!LoraDenseSite(slotIx, ip, site, out var slab, out int unit)) return;
        var vk = _lora!;
        var kb = Kernel("lorab" + TmpKey, "inkling2_lora_b" + TmpName, 6, 8);
        Run(kb, 1u << 5, [(uint)inDim, (uint)vk.Rank, (uint)rows, vk.FormatCode, 0u, (uint)unit, 0u, 1u], (uint)vk.Rank, (uint)rows, 1, x, _dummy, _dummy, slab.Units, slab.B, _loraTmp!);
        var ka = Kernel("loraa" + TmpKey, "inkling2_lora_a" + TmpName, 6, 9);
        Run(ka, 1u << 5, [(uint)outDim, (uint)vk.Rank, (uint)rows, vk.FormatCode, mode, (uint)unit, 0u, (uint)outDim, 0u], (uint)((outDim + 63) / 64), (uint)rows, 1, _loraTmp!, _dummy, _dummy, slab.Units, slab.A, y);
        LoraDenseDispatches += 2;
        if (mode == 0) DoraEpilogue(slab, unit, y, rows, outDim);
    }

    /// <summary>
    /// Expert group: for each of the <paramref name="rows"/> (token, slot) rows the routed expert (<c>_sel</c>) picks its factors; <c>y[row, yOff + m] = (alpha / rank) A_e (B_e x[row / xDiv])</c>, zero for an expert
    /// the adapter does not target. With <paramref name="slab"/> null the columns are zero-filled (the half of the fused row whose projection the adapter does not adapt).
    /// </summary>
    private void LoraExpert(VulkanInkling2LoraAdapter.LayerSlab? slab, int tabOff, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int rows, int inDim, int outDim, int xDiv, int yStride, int yOff)
    {
        var vk = _lora!;
        var ka = Kernel("loraa" + TmpKey, "inkling2_lora_a" + TmpName, 6, 9);
        if (slab is null)
        {
            Run(ka, 1u << 5, [(uint)outDim, (uint)vk.Rank, (uint)rows, vk.FormatCode, 3u, 0u, 0u, (uint)yStride, (uint)yOff], (uint)((outDim + 63) / 64), (uint)rows, 1, _loraTmp!, _dummy, _dummy, _dummy, _dummy, y);
            return;
        }
        var kb = Kernel("lorab" + TmpKey, "inkling2_lora_b" + TmpName, 6, 8);
        Run(kb, 1u << 5, [(uint)inDim, (uint)vk.Rank, (uint)rows, vk.FormatCode, 1u, 0u, (uint)tabOff, (uint)xDiv], (uint)vk.Rank, (uint)rows, 1, x, _sel, slab.Tab, slab.Units, slab.B, _loraTmp!);
        Run(ka, 1u << 5, [(uint)outDim, (uint)vk.Rank, (uint)rows, vk.FormatCode, 2u, 0u, (uint)tabOff, (uint)yStride, (uint)yOff], (uint)((outDim + 63) / 64), (uint)rows, 1, _loraTmp!, _sel, slab.Tab, slab.Units, slab.A, y);
        LoraExpertDispatches += 2;
    }
}
