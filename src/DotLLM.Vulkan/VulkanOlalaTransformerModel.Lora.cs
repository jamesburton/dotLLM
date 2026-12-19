using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>Receives the routed-expert selection <c>sel[T, topk]</c> of one layer right after its router ran (test seam: selections are asserted identical before logits are compared).</summary>
internal delegate void OlalaVkSelectionSink(int layer, uint[] selection, int tokens, int topk);

/// <summary>Deliberately wrong LoRA implementations of <see cref="VulkanOlalaTransformerModel"/> that prove the tests can fail (CLAUDE.md "Prove the Test Can Fail"). Test-only.</summary>
internal enum VulkanOlalaLoraMutant
{
    /// <summary>The real implementation.</summary>
    None,
    /// <summary>The site(s) named by <see cref="VulkanOlalaTransformerModel.LoraMutantSite"/> are skipped (a trailing <c>*</c> matches a prefix).</summary>
    SkipSite,
    /// <summary>The factors of the next layer of the same kind (M or V) are applied.</summary>
    WrongLayer,
    /// <summary>The router delta reaches only the routing weights: the top-k selection is made on the base scores.</summary>
    RouterDeltaAfterTopK,
    /// <summary>The shared and routed up deltas join after the ReLU^2 instead of before it.</summary>
    UpDeltaAfterActivation,
    /// <summary>The routed-expert down delta is added without its routing weight (weight 1).</summary>
    DownDeltaUnweighted,
    /// <summary>Each routed expert gets the factors of expert <c>(e + 1) % E</c>.</summary>
    WrongExpert,
}

/// <summary>
/// Runtime LoRA on the Vulkan Olala forward (#2166, epic #2143), on the shared site contract <see cref="OlalaLoraSites"/>: every linear projection, including the F32 router,
/// the latent projections, the shared expert and the routed experts. Never merged into the weights; quantized weights stay quantized.
/// </summary>
/// <remarks>
/// <para><b>Kernels.</b> Factors are resident as F16 (BF16 / F32 by <c>DOTLLM_VK_LORA_FACTORS</c>) with <c>alpha / rank</c> folded into <c>B</c>, widened in registers, F32 accumulate.
/// A dense site is two dispatches recorded right after its base projection: <c>olala_lora_b</c> (<c>tmp = B x</c>, x = the stored BF16 activation read in place) and
/// <c>olala_lora_a</c> (<c>y += A tmp</c> on the stored BF16 output, in place). The stage-1 <c>tmp[rows, rank]</c> is BF16 by default (<c>DOTLLM_LORA_TMP=f32</c> opts into F32), never F16.
/// Any rank: stage 1 tiles the rank axis by 8 per workgroup, stage 2 loops over it.</para>
/// <para><b>Fused kernels.</b> Three kernels consume their projection inside the kernel, so an ADAPTED site switches to a variant (an unadapted site keeps the fused kernel):
/// the router runs <c>olala_moe_route_lora</c>, which adds <c>A tmp</c> to the F32 logit in registers before the sigmoid, the selection bias and the top-k; the shared up runs its GEMV
/// without the fused ReLU^2 and stage 2 applies it after the delta; the routed up runs <c>olala_moe_up_preact</c> and the expert-indexed stage 2 adds the delta and applies ReLU^2 to every
/// (token, slot) row. The routed down delta is expert-indexed per (token, slot) and summed per token with the routing weight, like the expert output. Expert factors are packed one buffer
/// pair per (layer, up/down) with a <c>slotOf[expert]</c> table: one descriptor set per (layer, projection) however many experts are adapted.</para>
/// <para><b>Device features.</b> Every Olala kernel stores activations through 16-bit storage buffers, so <see cref="VulkanOlalaTransformerModel.BuildFromGguf(VulkanDevice, DotLLM.Models.Gguf.GgufFile, ModelConfig, string)"/>
/// refuses a device without <c>storageBuffer16BitAccess</c>; the delta kernels need nothing more (the factors and tmp are read as 32-bit words), so no fallback path is reachable or needed.</para>
/// <para><b>State.</b> The recurrent state and the K/V history are bound to the adapter that advanced them (<see cref="RecurrentAdapterBinding"/>): continuing a sequence under a different adapter
/// (or none) throws; a forward at position 0 starts a new sequence. A zero scale (<c>alpha = 0</c>) records no delta and keeps every fused kernel, so its logits are bit-identical to the base forward.</para>
/// </remarks>
public sealed unsafe partial class VulkanOlalaTransformerModel
{
    private ILoraAdapter? _loraValidated;
    private VulkanLoraAdapter? _loraStaged;
    private bool _loraOn;                       // true while recording a forward under a non-zero-scale adapter
    private VulkanDevice.Buffer? _loraTmp;
    private long _loraTmpBytes;
    private VulkanDevice.Buffer? _loraOnes;     // DownDeltaUnweighted mutant: routing weights of 1
    private readonly Dictionary<(int Layer, string Kind, int Chunk), VulkanDevice.Buffer> _loraWrongSlots = new();
    private bool _loraModelSites;                                // the staged adapter carries an embed_tokens / lm_head entry (F32 stage-1 tmp for them, #2333)
    private int _loraMaxRank;                                    // the largest site rank staged: sizes the stage-1 tmp (a site's own rank is LayerBuffers.Rank / PackedExperts.Rank, #2207)
    private HashSet<(int Layer, string Site)> _loraZeroDense = new();   // dense sites at scale 0 keep the base kernels (bit-identical to no adapter)
    private HashSet<(int Layer, string Kind)> _loraZeroExperts = new(); // routed-expert groups at scale 0 keep the fused base kernels
    private readonly RecurrentAdapterBinding _binding = new();
    private (string[] Up, string[] Down)? _expertNames;

    /// <summary>The site names this host's LoRA admission can accept (#2215; routed experts as the <c>.0</c> sample of <c>ffn_{up,down}_exps.{j}</c>): every <see cref="OlalaLoraSites"/> site.</summary>
    internal static readonly string[] VulkanLoraSiteNames =
    [
        OlalaLoraSites.SsmIn, OlalaLoraSites.SsmInDyn, OlalaLoraSites.AttnOutput, OlalaLoraSites.AttnQ, OlalaLoraSites.AttnWaK, OlalaLoraSites.AttnWaV, OlalaLoraSites.AttnWbK,
        OlalaLoraSites.AttnWbV, OlalaLoraSites.AttnShiftK, OlalaLoraSites.AttnShiftV, OlalaLoraSites.AttnLambda, OlalaLoraSites.AttnGate, OlalaLoraSites.Router,
        OlalaLoraSites.LatentDown, OlalaLoraSites.LatentUp, OlalaLoraSites.SharedUp, OlalaLoraSites.SharedDown, OlalaLoraSites.ExpertUpPrefix + "0", OlalaLoraSites.ExpertDownPrefix + "0",
    ];

    /// <summary>True when <paramref name="proj"/> is an Olala LoRA site (any expert index).</summary>
    internal static bool IsVulkanLoraSiteName(string proj) => OlalaLoraSites.Classify(proj) != OlalaLoraSites.SiteKind.None;

    /// <summary>
    /// This host's uploader contract (#2215): every dense site is staged as its own pair, the routed experts (<c>ffn_{up,down}_exps.{j}</c>) are packed per (layer, up / down).
    /// What the host accepts is decided by <see cref="OlalaLoraSites.Validate"/> before the upload; the uploader has no name list of its own.
    /// </summary>
    internal static readonly VulkanLoraAdapter.SiteContract LoraSiteContract = new(nameof(VulkanOlalaTransformerModel), PackExperts: true, ExpertNaming: VulkanLoraAdapter.ExpertSiteNaming.Olala, ModelSiteDora: true);

    /// <summary>Test seam (mutants), default none.</summary>
    internal VulkanOlalaLoraMutant LoraMutant { get; set; }

    /// <summary>Site name (or prefix ending in <c>*</c>) skipped by <see cref="VulkanOlalaLoraMutant.SkipSite"/>.</summary>
    internal string? LoraMutantSite { get; set; }

    /// <summary>Test seam: the factor storage format of the next upload (null = <c>DOTLLM_VK_LORA_FACTORS</c>, F16 by default).</summary>
    internal VulkanLoraAdapter.FactorFormat? FactorFormatOverride { get; set; }

    /// <summary>Test seam: store the stage-1 tmp as F32 (true) or BF16 (false); null follows <c>DOTLLM_LORA_TMP</c> (BF16 by default).</summary>
    internal bool? LoraTmpF32Override { get; set; }

    /// <summary>Test seam: receives every layer's expert selection (null = off; setting it splits the forward into a submission per layer).</summary>
    internal OlalaVkSelectionSink? SelectionSink { get; set; }

    /// <summary>Device bytes of the staged adapter (factors, packed expert tables).</summary>
    internal long LoraDeviceBytes => _loraStaged?.DeviceBytes ?? 0;

    /// <summary>Packed routed-expert buffers of the staged adapter (a group is one buffer unless it exceeds the device's storage-buffer range; test proof of the split).</summary>
    internal int LoraPackedBuffers => _loraStaged?.PackedGroupCount ?? 0;

    /// <summary>Delta dispatches recorded since construction: dense-site stages, router stage 1, expert stages (proof hooks: the hooks ran).</summary>
    internal long LoraDenseDispatches { get; private set; }
    internal long LoraRouterDispatches { get; private set; }
    internal long LoraExpertDispatches { get; private set; }

    private static bool? s_loraTmpF32Env;

    /// <summary>Unset or <c>bf16</c> is BF16 (false, the default), <c>f32</c> is F32 (true); anything else is an error rather than a silent default.</summary>
    internal static bool ParseLoraTmpEnv(string? v) => string.IsNullOrWhiteSpace(v) || v.Trim().Equals("bf16", StringComparison.OrdinalIgnoreCase) ? false
        : v.Trim().Equals("f32", StringComparison.OrdinalIgnoreCase) ? true
        : throw new ArgumentException($"DOTLLM_LORA_TMP='{v}' is not one of f32, bf16.");

    private bool LoraTmpF32 => LoraTmpF32Override ?? (s_loraTmpF32Env ??= ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        if (ReferenceEquals(adapter, _loraValidated)) return;
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(VulkanOlalaTransformerModel), _vocab, _hidden, VulkanModelSiteSupport.BothDora);   // #2333: embed_tokens / lm_head apply, DoRA on them too (a layer-site magnitude is refused by name)
        OlalaLoraSites.Validate(adapter, nameof(VulkanOlalaTransformerModel), Config, VulkanModelSiteSupport.BothDora);
        _loraValidated = adapter;
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false, adapter);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
        => ForwardCore(tokenIds, positions, deviceId, lastOnly: false, adapter);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState,
                           bool lastTokenLogitsOnly)
        => ForwardCore(tokenIds, positions, deviceId, lastTokenLogitsOnly, adapter);

    /// <summary>Stages <paramref name="adapter"/> on the device unless it already is; the previous adapter is released only once the new one is up.</summary>
    private void StageAdapter(ILoraAdapter adapter)
    {
        var fmt = FactorFormatOverride ?? VulkanLoraAdapter.FormatFromEnvironment();
        if (_loraStaged is { } cur && ReferenceEquals(cur.Source, adapter) && cur.Format == fmt) return;
        var fresh = VulkanLoraAdapter.UploadAs(_device, adapter, fmt, LoraSiteContract);
        // Every validated entry must have landed on the device: a dropped site would silently run the base projection.
        int uploaded = fresh.SiteCount, expected = 0, expertEntries = 0;
        foreach (var (_, proj, _, _) in adapter.EnumerateWeights()!)
        {
            if (OlalaLoraSites.TryParseExpertSite(proj, out _, out _)) expertEntries++; else expected++;
        }
        int packedSlots = 0;
        for (int l = 0; l < _layers.Length; l++)
            foreach (string kind in new[] { "up", "down" })
                if (fresh.GetExperts(l, kind) is { } chunks) foreach (var pe in chunks) packedSlots += pe.Slots;
        if (uploaded != expected || packedSlots != expertEntries)
        {
            fresh.Dispose();
            throw new InvalidOperationException($"LoRA '{adapter.Name}': {uploaded} of {expected} dense sites and {packedSlots} of {expertEntries} expert sites reached the device; refusing to run a partial adapter.");
        }
        // Per-site facts the forward consults (#2207): the largest rank (tmp sizing) and the sites / expert groups whose own scale is 0 (they keep the base kernels).
        int maxRank = 1;
        var zeroDense = new HashSet<(int, string)>();
        var groupHasLive = new Dictionary<(int, string), bool>();
        foreach (var (layer, proj, _, w) in adapter.EnumerateWeights()!)
        {
            maxRank = Math.Max(maxRank, adapter.RankFor(in w));
            bool zero = adapter.ScaleFor(in w) == 0f;
            if (OlalaLoraSites.TryParseExpertSite(proj, out _, out bool up))
            {
                var gk = (layer, up ? "up" : "down");
                groupHasLive[gk] = groupHasLive.GetValueOrDefault(gk) || !zero;
            }
            else if (zero) zeroDense.Add((layer, proj));
        }
        var zeroGroups = new HashSet<(int, string)>(groupHasLive.Where(kv => !kv.Value).Select(kv => kv.Key));
        var old = _loraStaged;
        _loraStaged = fresh;
        _loraMaxRank = maxRank; _loraZeroDense = zeroDense; _loraZeroExperts = zeroGroups;
        _loraModelSites = LoraModelSites.HasAny(adapter);
        old?.Dispose();
        foreach (var b in _loraWrongSlots.Values) b.Dispose();
        _loraWrongSlots.Clear();
        // A different adapter starts from empty descriptor caches (its buffers are new; the destroyed ones are evicted by the device's destroy log as well).
        foreach (var (key, k) in _kernels)
            if (key.StartsWith("lora", StringComparison.Ordinal)) k.InvalidateDescriptorCache();
    }

    /// <summary>Called by the forward once the adapter is admitted and the state bound: stages it and sizes the tmp scratch for one chunk.</summary>
    private void BeginLora(ILoraAdapter? adapter)
    {
        _loraOn = false;
        if (adapter is null || LoraScale.IsZero(adapter)) return;   // every site at scale 0: no delta is recorded and every fused kernel stays (bit-identical to the base forward)
        StageAdapter(adapter);
        int rows = _chunk * Math.Max(1, _topk);
        // The model sites' stage-1 tmp is F32 (the embedding gather is an exact copy; the head is one small GEMV): the buffer is sized for F32 whenever the adapter carries one.
        long words = LoraTmpF32 || _loraModelSites ? _loraMaxRank : (_loraMaxRank + 1) / 2;
        long need = Math.Max(16, (long)rows * words * 4);
        if (_loraTmp is null || _loraTmpBytes < need)
        {
            _loraTmp?.Dispose();
            _loraTmp = _device.AllocateDeviceLocal(need);
            _loraTmpBytes = need;
        }
        if (_loraModelSites && (VulkanModelSiteLora.HasMagnitude(_loraStaged, LoraAdapter.EmbedTokensSite) || VulkanModelSiteLora.HasMagnitude(_loraStaged, LoraAdapter.LmHeadSite)))
            ModelSiteDoraHelper.PrepareDora(_loraStaged!);   // #2333: g per DoRA site, on the host from the base table, once per staged adapter
        _loraOn = true;
    }

    private int LoraFmt => _loraStaged!.Format switch
    {
        VulkanLoraAdapter.FactorFormat.F16 => 0,
        VulkanLoraAdapter.FactorFormat.BF16 => 1,
        _ => 2,
    };

    private static bool SiteMatches(string site, string? pattern)
        => pattern is not null && (pattern.EndsWith('*') ? site.StartsWith(pattern.AsSpan(0, pattern.Length - 1), StringComparison.Ordinal) : site == pattern);

    private int LoraLayerKey(int layer)
    {
        if (LoraMutant != VulkanOlalaLoraMutant.WrongLayer) return layer;
        for (int d = 1; d < _layers.Length; d++)
        {
            int j = (layer + d) % _layers.Length;
            if (_layers[j].IsSsm == _layers[layer].IsSsm) return j;
        }
        return layer;
    }

    /// <summary>The device factors of (<paramref name="layer"/>, <paramref name="site"/>) when the active adapter targets it.</summary>
    private bool TryLoraSite(int layer, string site, int inDim, int outDim, out VulkanLoraAdapter.LayerBuffers lb)
    {
        lb = default;
        if (!_loraOn) return false;
        if (LoraMutant == VulkanOlalaLoraMutant.SkipSite && SiteMatches(site, LoraMutantSite)) return false;
        if (_loraZeroDense.Contains((layer, site))) return false;   // this site's own scale is 0: the base kernel (per site, never the adapter-wide scale, #2207)
        if (_loraStaged!.Get(LoraLayerKey(layer), site) is not { } b) return false;
        if (b.InputDim != inDim || b.OutputDim != outDim) return false;   // WrongLayer onto a layer whose site has other dimensions: skip rather than read past the factors
        lb = b;
        return true;
    }

    /// <summary>
    /// The packed expert buffers of (<paramref name="layer"/>, up / down) when the active adapter targets any expert of it: usually one, several when the group exceeds the device's
    /// <c>maxStorageBufferRange</c> (each chunk has its own slot table, experts outside it are -1, so every routed row is touched by exactly one chunk).
    /// </summary>
    private bool TryLoraExperts(int layer, bool up, out (VulkanLoraAdapter.PackedExperts Pe, VulkanDevice.Buffer SlotOf)[] chunks)
    {
        chunks = [];
        if (!_loraOn) return false;
        var names = _expertNames ??= OlalaLoraSites.ExpertSiteNames(_experts);
        if (LoraMutant == VulkanOlalaLoraMutant.SkipSite && SiteMatches(up ? names.Up[0] : names.Down[0], LoraMutantSite)) return false;
        int key = LoraLayerKey(layer);
        string kind = up ? "up" : "down";
        if (_loraZeroExperts.Contains((layer, kind))) return false;   // the whole group is at scale 0: the fused base kernels (#2207)
        if (_loraStaged!.GetExperts(key, kind) is not { } staged) return false;
        chunks = new (VulkanLoraAdapter.PackedExperts, VulkanDevice.Buffer)[staged.Length];
        for (int c = 0; c < staged.Length; c++)
        {
            var p = staged[c];
            var slotOf = p.SlotOf;
            if (LoraMutant == VulkanOlalaLoraMutant.WrongExpert)
            {
                if (!_loraWrongSlots.TryGetValue((key, kind, c), out var wrong))
                {
                    int n = p.NumExperts > 0 ? _experts : 0;
                    var host = new int[Math.Max(1, n)];
                    for (int e = 0; e < n; e++) { int src = (e + 1) % n; host[e] = src < p.NumExperts ? p.HostSlotOf![src] : -1; }
                    wrong = _device.AllocateDeviceLocal(host.Length * sizeof(int));
                    using (var staging = _device.Allocate(host.Length * sizeof(int)))
                        _device.UploadToDeviceLocal(System.Runtime.InteropServices.MemoryMarshal.AsBytes(host.AsSpan()), staging, wrong);
                    _loraWrongSlots[(key, kind, c)] = wrong;
                }
                slotOf = wrong;
                p = p with { NumExperts = _experts };
            }
            chunks[c] = (p, slotOf);
        }
        return true;
    }

    private static uint RankGroups(int rank) => (uint)((rank + 7) / 8);

    /// <summary>Stage 1, <c>tmp[rows, rank] = B x</c>; <paramref name="mode"/> 0 dense, 1 expert up input (x row = p / topk), 2 expert down input (x row = p).</summary>
    private void LoraStage1(VulkanDevice.Buffer x, VulkanDevice.Buffer b, int rank, int rows, int inDim, int mode, VulkanDevice.Buffer? sel = null, VulkanDevice.Buffer? slotOf = null, int numExperts = 0,
                            bool forceTmpF32 = false, long xOff = 0)
    {
        uint tmpF32 = LoraTmpF32 || forceTmpF32 ? 1u : 0u;
        var k = Kernel($"lorab|{mode}|{tmpF32}", "olala_lora_b", 5, 7, tmpF32, (uint)mode);
        Run(k, 1u << 2, [(uint)inDim, (uint)rank, (uint)rows, (uint)_topk, (uint)numExperts, (uint)LoraFmt, (uint)xOff], RankGroups(rank), (uint)rows, 1,
            x, b, _loraTmp!, sel ?? _dummy, slotOf ?? _dummy);
    }

    /// <summary>Stage 2, the delta into the stored output <paramref name="y"/>; <paramref name="mode"/> 0 dense, 1 expert rows, 2 expert routing-weighted per token; <paramref name="epi"/> 1 = ReLU^2.</summary>
    private void LoraStage2(VulkanDevice.Buffer a, VulkanDevice.Buffer y, int rank, int rows, int outDim, int mode, int epi, VulkanDevice.Buffer? sel = null, VulkanDevice.Buffer? slotOf = null,
                            VulkanDevice.Buffer? selW = null, int numExperts = 0, bool forceTmpF32 = false, bool yIsF32 = false)
    {
        uint tmpF32 = LoraTmpF32 || forceTmpF32 ? 1u : 0u;
        // yIsF32: the LM-head logits are F32 whatever the activation arm, so they take the F32-activation variant of the kernel (its y is a float[]).
        var k = yIsF32 ? KernelExact($"loraa|{mode}|{epi}|{tmpF32}|y32", "olala_lora_a_f32act", 6, 6, tmpF32, (uint)mode, (uint)epi)
                       : Kernel($"loraa|{mode}|{epi}|{tmpF32}", "olala_lora_a", 6, 6, tmpF32, (uint)mode, (uint)epi);
        Run(k, 1u << 2, [(uint)outDim, (uint)rank, (uint)rows, (uint)_topk, (uint)numExperts, (uint)LoraFmt], (uint)((outDim + 63) / 64), (uint)rows, 1,
            _loraTmp!, a, y, sel ?? _dummy, slotOf ?? _dummy, selW ?? _dummy);
    }

    /// <summary>Test seam (#2333): a mutant of the embedding / LM-head sites (the same enum as the other Vulkan hosts); default none.</summary>
    internal ModelSiteLoraMutant ModelSiteMutant { get; set; }

    /// <summary>Proof hooks (#2333): chunks whose embedding delta / head delta were recorded.</summary>
    internal (long Embedding, long Head) ModelSiteApplied => (_msEmbedding, _msHead);
    private long _msEmbedding, _msHead;
    private VulkanDevice.Buffer? _msTokens;

    private VulkanModelSiteLora? _msDora;

    /// <summary>The DoRA machinery shared with the other Vulkan hosts (g on the host, the per-column scale shader); the base tables are read from the GGUF the model was built from.</summary>
    private VulkanModelSiteLora ModelSiteDoraHelper => _msDora ??= new VulkanModelSiteLora(_device, _spvDir)
    {
        TableProvider = embedding =>
        {
            string name = !embedding && _gguf.TensorsByName.ContainsKey(OlalaTensors.Output) ? OlalaTensors.Output : OlalaTensors.TokenEmbd;
            var d = _gguf.TensorsByName[name];
            return new ModelSiteTable(_gguf.TensorDataPointer(d), d.QuantizationType, _vocab, _hidden);
        },
    };

    /// <summary>The device factors of an active model site (<c>embed_tokens</c> / <c>lm_head</c>); null when the adapter has none, or its own scale is 0 (and it has no DoRA magnitude, which still rescales at scale 0).</summary>
    private VulkanLoraAdapter.LayerBuffers? ModelSiteBuffers(string site, int inDim, int outDim)
    {
        if (!_loraOn || (_loraZeroDense.Contains((LoraAdapter.ModelLayerIndex, site)) && !VulkanModelSiteLora.HasMagnitude(_loraStaged, site))) return null;
        if (_loraStaged!.Get(LoraAdapter.ModelLayerIndex, site) is not { } w) return null;
        if (w.InputDim != inDim || w.OutputDim != outDim)
            throw new InvalidOperationException($"LoRA adapter '{_loraStaged.Source.Name}' {site} factors {w.InputDim}x{w.OutputDim} do not match the base {inDim}x{outDim}.");
        return w;
    }

    /// <summary>
    /// Embedding site (#2333): the embedding gather with the delta joined to the table row BEFORE Olala's L2 normalisation (<c>normalize_embeddings_ngpt</c> is part of the lookup, so the result
    /// equals a merged table <c>unit(E + delta)</c>; a delta added to the normalised row would not). Returns false (the plain gather runs) when the adapter has no live embedding site.
    /// One dispatch: <c>res[t] = unit(E[id] + A B[:, id])</c>, the delta computed in F32 per element straight from the factors (no tmp, no scratch row).
    /// </summary>
    private bool RecordEmbeddingWithLora(ReadOnlySpan<int> ids)
    {
        if (ModelSiteMutant == ModelSiteLoraMutant.DropEmbedding) return false;
        if (ModelSiteBuffers(LoraAdapter.EmbedTokensSite, _vocab, _hidden) is not { } w) return false;
        int Tc = ids.Length;
        var dids = _ids;
        if (ModelSiteMutant == ModelSiteLoraMutant.EmbeddingTokenPlusOne)
        {
            _msTokens ??= _device.Allocate((long)_chunk * sizeof(int));
            var shifted = new int[Tc];
            for (int i = 0; i < Tc; i++) shifted[i] = (ids[i] + 1) % _vocab;
            _device.Upload(MemoryMarshal.AsBytes(shifted.AsSpan()), _msTokens);
            KernelSupport.HostToComputeBarrier(_cmd);
            dids = _msTokens;
        }
        uint vstride = ModelSiteMutant == ModelSiteLoraMutant.EmbeddingWrongStride ? (uint)w.Rank : (uint)_vocab;
        float dscale = ModelSiteMutant == ModelSiteLoraMutant.EmbeddingDoubled ? 2f : 1f;
        if (_loraZeroDense.Contains((LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite))) dscale = 0f;   // scale 0 + DoRA: only g applies (peft rescales at scale 0)
        var g = VulkanModelSiteLora.HasMagnitude(_loraStaged, LoraAdapter.EmbedTokensSite) ? ModelSiteDoraHelper.GBuffer(_loraStaged!, LoraAdapter.EmbedTokensSite) : null;
        uint gMode = g is null || ModelSiteMutant == ModelSiteLoraMutant.DoraDropG ? 0u : ModelSiteMutant == ModelSiteLoraMutant.DoraShiftedG ? 2u : 1u;
        var k = Kernel("embl", "olala_embed_lora_" + Wt(_embed.Qt), 7, 7);
        Run(k, 1u << 2, [(uint)_hidden, (uint)_vocab, (uint)w.Rank, (uint)LoraFmt, vstride, F(dscale), gMode], (uint)Tc, 1, 1, _embed.Buf, _ids, _res, w.A, w.B, dids, g ?? _dummy);
        _msEmbedding++;
        return true;
    }

    /// <summary>
    /// LM-head site (#2333): <c>logits += A (B x)</c> on the final rows of the residual stream (x row <paramref name="xOff"/> / hidden onward), straight into the F32 logits, right after the base
    /// head GEMV. Olala applies no soft-cap or divisor to the logits, so the delta is the last thing added.
    /// </summary>
    private void RecordHeadLora(VulkanDevice.Buffer logits, int rows, long xOff)
    {
        if (ModelSiteMutant == ModelSiteLoraMutant.DropHead) return;
        if (ModelSiteBuffers(LoraAdapter.LmHeadSite, _hidden, _vocab) is not { } w) return;
        bool delta = !_loraZeroDense.Contains((LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite));
        for (int rep = delta ? (ModelSiteMutant == ModelSiteLoraMutant.HeadDoubled ? 2 : 1) : 0; rep > 0; rep--)
        {
            LoraStage1(_res, w.B, w.Rank, rows, _hidden, 0, forceTmpF32: true, xOff: xOff);
            LoraStage2(w.A, logits, w.Rank, rows, _vocab, 0, 0, forceTmpF32: true, yIsF32: true);
        }
        if (VulkanModelSiteLora.HasMagnitude(_loraStaged, LoraAdapter.LmHeadSite))
        {
            // DoRA head: logits = g (.) (W h + s A B h) per vocab row (Olala applies no soft-cap). The helper's own barriers order it after the delta stages.
            ModelSiteDoraHelper.Mutant = ModelSiteMutant;
            ModelSiteDoraHelper.ApplyG(_cmd, _loraStaged!, LoraAdapter.LmHeadSite, logits, rows, _vocab);
            _pendingW.Clear(); _pendingR.Clear();
        }
        _msHead++;
    }

    /// <summary>Adds the delta of (layer, site) to <paramref name="y"/> when the adapter targets it (<paramref name="epi"/> 1 applies ReLU^2 after the delta); false when it does not.</summary>
    private bool LoraDense(int layer, string site, Mat w, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int T, int epi = 0)
    {
        if (!TryLoraSite(layer, site, w.In, w.Out, out var lb)) return false;
        LoraStage1(x, lb.B, lb.Rank, T, w.In, 0);
        LoraStage2(lb.A, y, lb.Rank, T, w.Out, 0, epi);
        LoraDenseDispatches += 2;
        return true;
    }

    /// <summary>The routing weights of 1 the <see cref="VulkanOlalaLoraMutant.DownDeltaUnweighted"/> mutant uses.</summary>
    private VulkanDevice.Buffer OnesSelW()
    {
        if (_loraOnes is not null) return _loraOnes;
        int n = _chunk * _topk;
        var bytes = new byte[Math.Max(16, ((n * _actBytes) + 3) / 4 * 4)];
        for (int i = 0; i < n; i++)
        {
            if (_actBytes == 4) BitConverter.TryWriteBytes(bytes.AsSpan(i * 4, 4), 1f);
            else BitConverter.TryWriteBytes(bytes.AsSpan(i * 2, 2), (ushort)0x3F80);   // BF16 1.0
        }
        _loraOnes = _device.AllocateDeviceLocal(bytes.Length);
        using (var staging = _device.Allocate(bytes.Length)) _device.UploadToDeviceLocal(bytes, staging, _loraOnes);
        return _loraOnes;
    }

    private void EmitSelection(int layer, int T)
    {
        if (SelectionSink is null) return;
        Flush();
        var raw = new float[Math.Max(4, T * _topk)];
        _device.Download(_sel, raw.AsSpan(0, T * _topk));
        var sel = new uint[T * _topk];
        for (int i = 0; i < sel.Length; i++) sel[i] = BitConverter.SingleToUInt32Bits(raw[i]);
        SelectionSink(layer, sel, T, _topk);
    }

    private void DisposeLora()
    {
        _loraStaged?.Dispose(); _loraStaged = null;
        _loraTmp?.Dispose(); _loraTmp = null;
        _loraOnes?.Dispose(); _loraOnes = null;
        _msTokens?.Dispose(); _msTokens = null;
        _msDora?.Dispose(); _msDora = null;
        foreach (var b in _loraWrongSlots.Values) b.Dispose();
        _loraWrongSlots.Clear();
    }
}
