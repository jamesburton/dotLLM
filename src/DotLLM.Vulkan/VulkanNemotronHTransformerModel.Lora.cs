using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan Nemotron-H / Nemotron-H MoE model (#2143), the mirror of the CPU <see cref="NemotronHTransformerModel"/> with the same site contract (<see cref="NemotronHLora"/>):
/// Mamba2 in / out, attention q / k / v / o, dense FFN up / down, the router, routed experts, the shared expert and the LatentMoE projections. Activations are F32 on this model, so the delta kernels
/// are the ones of the other Vulkan LoRA hosts: <see cref="LoraDeltaGemvFusedF32Kernel"/> (two dispatches, <c>y += (alpha / rank) A (B x)</c>) for the token-level sites and the packed indexed
/// <see cref="MoeIndexedLoraDeltaW16Kernel"/> (one dispatch per (layer, projection), the shader picks each expanded row's expert) for the routed experts, recorded right after the base projection;
/// factors are resident F16 (BF16 / F32 by <c>DOTLLM_VK_LORA_FACTORS</c>) with <c>alpha / rank</c> folded into <c>B</c>. While an adapter is active the MoE layer takes the indexed (non-grouped,
/// no xDiv) expert path, whose expanded rows the delta hooks into; the grouped coopmat / MMQ prefill has no delta hook and is bypassed, never silently skipped.
/// No rank cap (#2140: the delta kernels walk the rank in tiles). Uploads and the stage-1 scratch are admitted against free device memory before they are
/// allocated, and a grown scratch is allocated before the old one is released; a batch admits every upload before any request runs.
/// </summary>
public sealed partial class VulkanNemotronHTransformerModel
{
    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    private VulkanLoraAdapter.FactorFormat? _loraDefaultFormat;
    private VulkanLoraAdapterCache? _loraCache;
    private VulkanLoraAdapter? _currentLora;
    private ILoraAdapter? _loraCachesFor;
    private ILoraAdapter? _loraValidated;
    // Delta kernels SHARDED by site ordinal (#2143 review): one kernel instance owns one descriptor pool of DescriptorSetCache.Capacity sets, and every
    // (layer, site) takes one set per stage, so site s records through shard s / Capacity. No site count is refused (a real Bolt adapter has ~312 token-level
    // sites; a large adapter can exceed one pool). [format variant][shard].
    private readonly List<LoraDeltaGemvFusedF32Kernel?>[] _loraKernels = [[], [], [], [], [], []];
    private readonly List<MoeIndexedLoraDeltaW16Kernel> _moeLoraPacked = [];
    private Dictionary<(int Layer, string Proj), int> _loraSiteShard = new();
    private Dictionary<(int Layer, string Kind, int Chunk), int> _loraPackedShard = new();
    private VulkanDevice.Buffer? _loraTmp;
    private long _loraTmpBytes;

    /// <summary>Test seam (mutants).</summary>
    internal enum LoraMutantVk
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>Skips the site(s) named by <see cref="LoraMutSite"/> (a trailing <c>*</c> matches a prefix).</summary>
        SkipSite,
        /// <summary>Consults the adapter of the next layer (<c>(layer + 1) % layers</c>).</summary>
        WrongLayer,
    }

    internal LoraMutantVk LoraMut { get; set; }
    internal string? LoraMutSite { get; set; }
    internal VulkanLoraAdapter.FactorFormat? FactorFormatOverride { get; set; }
    internal bool? LoraTmpBf16Override { get; set; }
    internal long LoraSiteDispatches { get; private set; }
    internal long LoraExpertDispatches { get; private set; }

    private static bool? s_loraTmpBf16Env;
    private bool LoraTmpBf16 => LoraTmpBf16Override ?? (s_loraTmpBf16Env ??= VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));
    private bool Bf16TmpUsable(VulkanLoraAdapter.FactorFormat f) => LoraTmpBf16 && f != VulkanLoraAdapter.FactorFormat.F32 && _device.NumericFeatures.StorageBuffer16BitAccess;
    private int LoraTmpElemBytes(VulkanLoraAdapter.FactorFormat f) => Bf16TmpUsable(f) ? sizeof(ushort) : sizeof(float);

    private LoraDeltaGemvFusedF32Kernel LoraKernel(VulkanLoraAdapter.FactorFormat f, int shard = 0)
    {
        int i = f == VulkanLoraAdapter.FactorFormat.F32 ? 0 : (int)f + 1;
        bool tmp16 = Bf16TmpUsable(f);
        if (tmp16) i += 3;
        var shards = _loraKernels[i];
        while (shards.Count <= shard) shards.Add(null);
        return shards[shard] ??= LoraDeltaGemvFusedF32Kernel.TryCreate(_device, _spvDir, (int)f, tmp16)
            ?? throw new NotSupportedException($"Vulkan LoRA ({f} factors) needs the lora_delta_* shaders, which are missing from this build.");
    }

    private MoeIndexedLoraDeltaW16Kernel PackedKernel(int shard)
    {
        while (_moeLoraPacked.Count <= shard) _moeLoraPacked.Add(MoeIndexedLoraDeltaW16Kernel.Create(_device, _spvDir));
        return _moeLoraPacked[shard];
    }

    /// <summary>Assigns every token-level site and every packed expert chunk of <paramref name="vk"/> a descriptor shard (ordinal / Capacity) and creates the kernels it needs.</summary>
    private void ShardLoraSites(ILoraAdapter adapter, VulkanLoraAdapter vk)
    {
        var sites = new Dictionary<(int, string), int>();
        int n = 0;
        foreach (var (layer, proj, _, _) in adapter.EnumerateWeights()!)
            if (layer != LoraAdapter.ModelLayerIndex && !NemotronHLora.TryParseExpertSite(proj, out _, out _)) sites[(layer, proj)] = n++ / LoraSitesPerShard;   // model sites use the helper's own kernels (#2333)
        var packed = new Dictionary<(int, string, int), int>();
        int m = 0;
        for (int l = 0; l < Config.NumLayers; l++)
            foreach (string kind in (ReadOnlySpan<string>)["up_proj", "down_proj"])
                if (vk.GetExperts(l, kind) is { } chunks)
                    for (int c = 0; c < chunks.Length; c++) packed[(l, kind, c)] = m++ / LoraSitesPerShard;
        _loraSiteShard = sites;
        _loraPackedShard = packed;
        int siteShards = (n + LoraSitesPerShard - 1) / LoraSitesPerShard;
        for (int s = 0; s < siteShards; s++) LoraKernel(vk.Format, s);
        if (m > 0) PackedKernel((m - 1) / LoraSitesPerShard);
        LoraSiteShards = Math.Max(1, siteShards);
    }

    /// <summary>Sites (and packed chunks) per descriptor shard: the pool capacity; tests lower it to force several shards.</summary>
    internal static int LoraSitesPerShard { get; set; } = DescriptorSetCache.Capacity;

    /// <summary>Delta-kernel shards the current adapter's token-level sites need (test hook).</summary>
    internal int LoraSiteShards { get; private set; }

    private void InvalidateLoraCaches()
    {
        foreach (var list in _loraKernels) foreach (var k in list) k?.InvalidateDescriptorCache();
        foreach (var k in _moeLoraPacked) k.InvalidateDescriptorCache();
    }

    private VulkanModelSiteLora? _modelSite;

    /// <summary>The embedding / LM-head LoRA helper (#2333), created on first use.</summary>
    private VulkanModelSiteLora ModelSite => _modelSite ??= new VulkanModelSiteLora(_device, _spvDir)
    {
        // DoRA's g is computed from the host-readable base tables (#2333 phase 2); a tied head reads the embedding table (the loader gives the head that pointer).
        TableProvider = embedding => embedding ? _weights.SiteEmbedTable : _weights.SiteHeadTable,
    };

    /// <summary>Test seam: the model-site mutant of this host's helper.</summary>
    internal ModelSiteLoraMutant ModelSiteMutant { get => ModelSite.Mutant; set => ModelSite.Mutant = value; }

    /// <summary>Embedding / head delta chains recorded (proof hooks).</summary>
    internal (long Embedding, long Head) ModelSiteApplied => (_modelSite?.AppliedEmbedding ?? 0, _modelSite?.AppliedHead ?? 0);

    private void DisposeLoraKernels()
    {
        _modelSite?.Dispose();
        foreach (var list in _loraKernels) { foreach (var k in list) k?.Dispose(); list.Clear(); }
        foreach (var k in _moeLoraPacked) k.Dispose();
        _moeLoraPacked.Clear();
    }

    /// <summary>The site names this host's admission accepts (#2215; routed experts as <c>mlp.experts.0.*</c> samples of <c>mlp.experts.{j}.*</c>).</summary>
    internal static readonly string[] VulkanLoraSiteNames =
        ["in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", NemotronHLora.Router, NemotronHLora.SharedUp, NemotronHLora.SharedDown,
         NemotronHLora.LatentDown, NemotronHLora.LatentUp, "mlp.experts.0.up_proj", "mlp.experts.0.down_proj"];

    /// <summary>True when <paramref name="proj"/> is a site this host admits: exactly <see cref="NemotronHLora.Classify"/> != None, which admission uses.</summary>
    internal static bool IsVulkanLoraSiteName(string proj) => NemotronHLora.Classify(proj) != NemotronHLora.SiteKind.None;

    /// <summary>This host's uploader contract (#2215): routed experts packed per (layer, projection), every other admitted site staged.</summary>
    internal static readonly VulkanLoraAdapter.SiteContract LoraSiteContract = new(nameof(VulkanNemotronHTransformerModel), PackExperts: true, ModelSiteDora: true, LayerSiteDora: true);

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(VulkanNemotronHTransformerModel), Config.VocabSize, Config.HiddenSize, VulkanModelSiteSupport.BothDora);   // #2333: a DoRA magnitude on a model site is refused by site name
        if (ReferenceEquals(adapter, _loraValidated)) return;
        NemotronHLora.Validate(adapter, nameof(VulkanNemotronHTransformerModel), Config.NumLayers, LoraSiteShape, VulkanModelSiteSupport.BothDora, Config.VocabSize, Config.HiddenSize, appliesDora: true);
        EnsureDora(adapter);   // #2375: g once per (adapter, scale), from the host-resident base weights read in place; refuses by name what cannot be applied
        _loraValidated = adapter;
    }

    private (int In, int Out)? LoraSiteShape(int layer, string proj)
    {
        ref readonly var lw = ref _weights.Layers[layer];
        int h = Config.HiddenSize;
        if (NemotronHLora.TryParseExpertSite(proj, out int e, out string kind))
        {
            if (lw.Moe is not { } m || e >= m.NumExperts) return null;
            int ed = m.HasLatent ? m.LatentSize : h;
            return kind == "up_proj" ? (ed, m.MoeIntermediateSize) : (m.MoeIntermediateSize, ed);
        }
        switch (proj)
        {
            case "in_proj": return lw.Ssm is { } s ? (s.InInputDim, s.InOutputDim) : null;
            case "out_proj": return lw.Ssm is { } s2 ? (s2.OutInputDim, s2.OutOutputDim) : null;
            case "q_proj": return lw.Attention is { } a ? (a.QInputDim, a.QOutputDim) : null;
            case "k_proj": return lw.Attention is { } a2 ? (a2.KInputDim, a2.KOutputDim) : null;
            case "v_proj": return lw.Attention is { } a3 ? (a3.VInputDim, a3.VOutputDim) : null;
            case "o_proj": return lw.Attention is { } a4 ? (a4.OInputDim, a4.OOutputDim) : null;
            case "up_proj": return lw.Ffn is { } f ? (f.UpInputDim, f.UpOutputDim) : null;
            case "down_proj": return lw.Ffn is { } f2 ? (f2.DownInputDim, f2.DownOutputDim) : null;
            case NemotronHLora.Router: return lw.Moe is { } m1 ? (h, m1.NumExperts) : null;
            case NemotronHLora.LatentDown: return lw.Moe is { HasLatent: true } m2 ? (h, m2.LatentSize) : null;
            case NemotronHLora.LatentUp: return lw.Moe is { HasLatent: true } m3 ? (m3.LatentSize, h) : null;
            case NemotronHLora.SharedUp: return lw.Moe is { } m4 ? (h, m4.SharedIntermediateSize) : null;
            case NemotronHLora.SharedDown: return lw.Moe is { } m5 ? (m5.SharedIntermediateSize, h) : null;
            default: return null;
        }
    }

    /// <summary>Uploads / selects <paramref name="adapter"/>, sizes the tmp scratch and returns the previous active adapter for the caller to restore.</summary>
    private VulkanLoraAdapter? BeginLora(ILoraAdapter adapter, int maxRows)
    {
        RequireAdapterAcceptable(adapter);
        if (DotLLM.Core.Lora.LoraScale.IsZero(adapter))
        {
            // Every site's effective scale is 0: the base forward, bit for bit (no upload, no dispatch, no bypassed grouped-expert route).
            var prev0 = _currentLora;
            _currentLora = null;
            return prev0;
        }
        _loraCache ??= new VulkanLoraAdapterCache(_device);
        long before = _loraCache.Epoch;   // an eviction + upload keeps Count but frees buffers: compare the epoch
        var vk = _loraCache.GetOrAdd(adapter, FactorFormatOverride ?? (_loraDefaultFormat ??= VulkanLoraAdapter.FormatFromEnvironment()), LoraSiteContract);
        LoraKernel(vk.Format);
        bool doraAdded = PrepareLayerDora(vk);   // #2375: F16 g buffers of the layer sites, owned by the staged adapter
        long needed = (long)maxRows * Math.Max(vk.Rank, vk.MaxLayerSiteRank) * LoraTmpElemBytes(vk.Format);   // a site's own rank can exceed the adapter default (#2172)
        bool changed = _loraCache.Epoch != before || doraAdded;
        if (_loraTmp is null || _loraTmpBytes < needed)
        {
            // Admitted and allocated before the old tmp is released: a refusal or a failed allocation leaves the old (smaller, still valid) tmp in place.
            long bytes = Math.Max(16, needed);
            VulkanLoraAdmission.EnsureFits(_device, $"LoRA rank-{vk.Rank} stage-1 scratch for {maxRows} rows", bytes);
            var grown = _device.AllocateDeviceLocal(bytes);
            _loraTmp?.Dispose();
            _loraTmp = grown;
            _loraTmpBytes = needed;
            changed = true;
        }
        if (VulkanModelSiteLora.AnyActive(vk)) ModelSite.Prepare(vk, maxRows);   // #2333: the model sites' own F32 tmp, before anything is recorded
        if (changed || !ReferenceEquals(_loraCachesFor, adapter))
        {
            ShardLoraSites(adapter, vk);
            InvalidateKernelCaches(); InvalidateLoraCaches(); _loraCachesFor = adapter;
        }
        var prev = _currentLora;
        _currentLora = vk;
        return prev;
    }

    /// <summary>Layer key consulted for <paramref name="layer"/> (mutants), or -1 to skip the site.</summary>
    private int LoraLayerKey(int layer, string proj)
    {
        switch (LoraMut)
        {
            case LoraMutantVk.SkipSite when LoraSiteMatches(proj, LoraMutSite): return -1;
            case LoraMutantVk.WrongLayer: return (layer + 1) % Config.NumLayers;
            default: return layer;
        }
    }

    private static bool LoraSiteMatches(string proj, string? pattern)
        => pattern is not null && (pattern.EndsWith('*') ? proj.StartsWith(pattern.AsSpan(0, pattern.Length - 1), StringComparison.Ordinal) : proj == pattern);

    /// <summary>Records the delta of a token-level site into <paramref name="y"/> (the base projection's output), after it; no-op without an adapter or without that site.</summary>
    private void ApplyLoraVk(nint cmdBuf, int layer, string proj, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int seqLen, int inputDim, int outputDim)
    {
        if (_currentLora is not { } lora) return;
        int key = LoraLayerKey(layer, proj);
        if (key < 0 || lora.Get(key, proj) is not { } w) return;
        if (w.InputDim != inputDim || w.OutputDim != outputDim)
            throw new InvalidOperationException($"LoRA layer {key} '{proj}' is {w.InputDim}x{w.OutputDim}; the base projection is {inputDim}x{outputDim}.");
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        LoraKernel(lora.Format, _loraSiteShard.GetValueOrDefault((key, proj))).Record(cmdBuf, x, w.B, w.A, y, _loraTmp!, seqLen: seqLen, inputDim: inputDim, outputDim: outputDim, rank: w.Rank);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        LoraSiteDispatches++;
        RecordDoraEpilogue(cmdBuf, lora, key, proj, y, seqLen, outputDim);   // DoRA (#2375): y = g (.) (base + delta)
    }

    /// <summary>Records the delta of every adapted routed expert of (<paramref name="layer"/>, <paramref name="kind"/>) into the expanded rows <paramref name="y"/>: one packed dispatch, the shader picks each row's expert.</summary>
    private void ApplyExpertLoraVk(nint cmdBuf, int layer, string kind, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int rows, int inputDim, int outputDim)
    {
        if (_currentLora is not { } lora) return;
        int key = LoraLayerKey(layer, "mlp.experts.*." + kind);
        if (key < 0 || lora.GetExperts(key, kind) is not { } chunks) return;
        // A group larger than maxStorageBufferRange is split into several buffers (#2140), each slot table naming only its own experts: every row is touched by exactly one dispatch.
        for (int ci = 0; ci < chunks.Length; ci++)
        {
            var pe = chunks[ci];
            if (pe.InputDim != inputDim || pe.OutputDim != outputDim)
                throw new InvalidOperationException($"LoRA layer {key} expert '{kind}' is {pe.InputDim}x{pe.OutputDim}; the expert projection is {inputDim}x{outputDim}.");
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            PackedKernel(_loraPackedShard.GetValueOrDefault((key, kind, ci))).Record(cmdBuf, x, _state.MoeTopkIndices!, pe.SlotOf, pe.B, pe.A, y, rows: rows, inputDim: inputDim, outputDim: outputDim, rank: pe.Rank, numExperts: pe.NumExperts,
                fmt: lora.Format == VulkanLoraAdapter.FactorFormat.F32 ? 2 : (int)lora.Format);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            LoraExpertDispatches++;
        }
        RecordDoraExpertEpilogue(cmdBuf, lora, key, kind, y, rows, outputDim);   // DoRA (#2375): one scale per (expert, output) after the packed delta
    }

    /// <summary>LoRA-aware forward (#2143): the adapter is admitted whole before any device work.</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardAdapted(tokenIds, positions, deviceId, kvCache, ssmState: null, adapter);

    internal ITensor ForwardAdapted(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ISsmState? ssmState, ILoraAdapter? adapter)
    {
        if (adapter is null) return Forward(tokenIds, positions, deviceId, kvCache, ssmState);
        if (tokenIds.Length == 0) throw new ArgumentException("tokenIds must be non-empty.", nameof(tokenIds));
        var prev = BeginLora(adapter, Math.Max(tokenIds.Length, 1) * Math.Max(1, MaxTopK()));
        try { return Forward(tokenIds, positions, deviceId, kvCache, ssmState); }
        finally { _currentLora = prev; }
    }

    // ── Test seam: the routed experts each MoE layer selected in the last forward (#2143), so a test can assert the selections of two runs equal before comparing them. ──

    /// <summary>When true, every forward copies each MoE layer's top-k indices to a host-readable buffer (one copy per MoE layer; off by default, a bool check).</summary>
    internal bool CaptureRouting { get; set; }
    private VulkanDevice.Buffer?[]? _routingCapture;
    private int _routingCaptureSeqLen;
    private bool _routingCaptureIncomplete;

    /// <summary>Sizes the capture buffers before recording (an allocation can recycle a freed handle the kernels key descriptor sets on, so caches are invalidated).</summary>
    private void EnsureRoutingCapture(int seqLen)
    {
        _routingCaptureSeqLen = seqLen;
        _routingCaptureIncomplete = false;
        if (!CaptureRouting) return;
        _routingCapture ??= new VulkanDevice.Buffer?[Config.NumLayers];
        bool allocated = false;
        for (int l = 0; l < Config.NumLayers; l++)
        {
            if (_weights.Layers[l].Moe is not { } m) continue;
            long bytes = (long)seqLen * m.NumExpertsPerTok * sizeof(int);
            if (_routingCapture[l] is { } b && b.Size >= bytes) continue;
            _routingCapture[l]?.Dispose();
            _routingCapture[l] = _device.AllocateHostReadback(Math.Max(16, bytes));
            allocated = true;
        }
        if (allocated) InvalidateKernelCaches();
    }

    private void RecordRoutingCapture(nint cmdBuf, int layer, int seqLen, int topK)
    {
        if (!CaptureRouting || _routingCapture?[layer] is not { } dst) return;
        long bytes = (long)seqLen * topK * sizeof(int);
        if (seqLen != _routingCaptureSeqLen || dst.Size < bytes) { _routingCaptureIncomplete = true; return; }   // a recording outside RunForwardCore's sizing: never overrun
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        RecordCopyBufferRange(cmdBuf, _state.MoeTopkIndices!, dst, 0, 0, (ulong)((long)seqLen * topK * sizeof(int)));
        KernelSupport.TransferToComputeBarrier(cmdBuf);
    }

    /// <summary>The <c>[seqLen, topK]</c> experts MoE layer <paramref name="layer"/> selected in the last forward with <see cref="CaptureRouting"/> on.</summary>
    internal int[] CapturedRouting(int layer)
    {
        var buf = _routingCapture?[layer] ?? throw new InvalidOperationException($"no routing captured for layer {layer} (set CaptureRouting before the forward).");
        if (_routingCaptureIncomplete) throw new InvalidOperationException("the last forward recorded a MoE layer the capture was not sized for; its routing was not captured.");
        int n = _routingCaptureSeqLen * _weights.Layers[layer].Moe!.Value.NumExpertsPerTok;
        var raw = new float[n];
        _device.Download(buf, raw);
        return System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(raw).ToArray();
    }

    private void DisposeRoutingCapture()
    {
        if (_routingCapture is null) return;
        foreach (var b in _routingCapture) b?.Dispose();
        _routingCapture = null;
    }

    /// <summary>Admits every upload (and the largest stage-1 scratch) a batch still needs before any of its requests runs (#2140).</summary>
    private void AdmitBatchLoraUploads(IReadOnlyList<SequenceForwardRequest> requests)
    {
        var fmt = FactorFormatOverride ?? (_loraDefaultFormat ??= VulkanLoraAdapter.FormatFromEnvironment());
        long tmp = 0;
        foreach (var r in requests)
            if (r.Adapter is { } a && !LoraScale.IsZero(a)) tmp = Math.Max(tmp, (long)Math.Max(r.TokenIds.Length, 1) * Math.Max(1, MaxTopK()) * a.Rank * LoraTmpElemBytes(fmt));
        VulkanLoraAdmission.AdmitBatch(_device, _loraCache, requests.Select(r => r.Adapter), fmt, LoraSiteContract, scratchBytes: tmp > _loraTmpBytes ? tmp : 0);   // a grown tmp is allocated before the old one is released: its FULL size must fit
    }

    /// <summary>Test seam: drop one of the two state-ownership guards (#2143).</summary>
    internal NemotronHLora.OwnerMutant LoraOwnerMutant { get; set; }

    private static NemotronHLora.KvOwnerView? KvView(IKvCache? kv) => kv is null ? null : new NemotronHLora.KvOwnerView(kv, kv.CurrentLength);

    private static (bool Bound, object? Owner) KvOwner(object kv)
        => kv is VulkanNemotronHKvCache vk ? vk.LoraOwnerState : DotLLM.Core.Lora.LoraOwnership.Get(kv);

    private void CheckLoraOwners(IKvCache? kvCache, VulkanSsmStateCache state, ILoraAdapter? applied, bool continuing)
        => NemotronHLora.CheckOwners(KvView(kvCache), KvOwner, state, applied, continuing, LoraOwnerMutant);

    /// <summary>
    /// Binds the KV cache (its own owner field, shared with the other Vulkan hosts) and the recurrent state (model-owned or threaded) to the adapter this forward
    /// applies (#2143). A foreign continuation throws <see cref="LoraStateConflictException"/> before anything is recorded; another owner's stale state at position 0
    /// is reset (a new sequence).
    /// </summary>
    private void BindLoraOwners(IKvCache? kvCache, bool continuing)
    {
        var state = _activeSsm ?? _ssmCache;
        var applied = _currentLora?.Source;
        CheckLoraOwners(kvCache, state, applied, continuing);
        if (LoraOwnerMutant != NemotronHLora.OwnerMutant.SkipKv)
        {
            if (kvCache is VulkanNemotronHKvCache vk) vk.BindLoraOwner(applied, continuing);
            else if (kvCache is not null) DotLLM.Core.Lora.LoraOwnership.Bind(kvCache, applied, continuing, kvCache.CurrentLength > 0, "KV cache");
        }
        if (LoraOwnerMutant != NemotronHLora.OwnerMutant.SkipState
            && NemotronHLora.BindOwners(null, state, applied, continuing))
        {
            state.Reset();   // another owner's stale history at position 0: a new sequence
            NemotronHLora.RebindState(state, applied);
        }
    }

    private int MaxTopK()
    {
        int k = 1;
        foreach (var l in _weights.Layers) if (l.Moe is { } m) k = Math.Max(k, m.NumExpertsPerTok);
        return k;
    }
}
