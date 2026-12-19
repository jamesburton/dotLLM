using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan LFM2 / LFM2.5-MoE model (#2167, epic #2143), the mirror of the CPU <see cref="Lfm2MoeTransformerModel"/> and its site contract (<see cref="Lfm2Lora"/>):
/// gated short-conv <c>in_proj</c> (the fused B/C/X output, before the gate and the depthwise conv) and <c>out_proj</c> (takes the gated conv output); attention <c>q_proj</c> / <c>k_proj</c> /
/// <c>v_proj</c> (before QK-norm and RoPE) and <c>o_proj</c>; dense-layer FFN <c>gate_proj</c> / <c>up_proj</c> (before SwiGLU) and <c>down_proj</c>. The delta is added to the output of
/// whatever in-place kernel runs the base projection (packed Q4_0, Q8_0 or F32), so no quantized weight is ever expanded; factors are F16 with <c>alpha / rank</c> folded into <c>B</c> and the
/// stage-1 tmp follows <c>DOTLLM_LORA_TMP</c>, via the layer-less host's fused delta kernels (<see cref="VulkanQwen3MoeHybridTransformerModel.LfmApplyLora"/>).
/// <para>
/// Recurrent state and KV are bound to the adapter that wrote them: a conv state or KV prefix is never continued under another adapter or under the base model (the history is
/// adapter-projected); see <see cref="VulkanLfm2ConvStateCache.BindLoraOwner"/>.
/// <para>
/// Routed experts and the router (#2210): the router delta joins the raw logits BEFORE the selection bias, the sigmoid and the top-k (so it can change the selected experts, as llama.cpp's adapted router does); the experts'
/// gate / up deltas join the rows before SwiGLU and the down delta before the router weight scales them, through the host's packed indexed delta kernel (one dispatch per (layer, projection)). A MoE layer whose adapter
/// has no router / expert sites keeps its fast routes; one that has takes the adapter-aware routes (no grouped coopmat experts, no fused single-token layer).
/// </para>
/// </para>
/// </summary>
public sealed unsafe partial class VulkanLfm2MoeTransformerModel
{
    private VulkanLoraAdapter? _lora;   // the adapter active for the forward in flight (null = base)

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <summary>Test seam (mutants): the deliberate defect to apply (default none).</summary>
    internal enum LoraMutantVk
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>The short-conv sites (<c>in_proj</c>, <c>out_proj</c>) are dropped.</summary>
        SkipConv,
        /// <summary>The attention sites (q / k / v / o) are dropped.</summary>
        SkipAttention,
        /// <summary>The dense FFN sites (gate / up / down) are dropped.</summary>
        SkipDense,
        /// <summary>Every site consults the adapter entry of the NEXT layer that has the same site (cyclic), so cross-layer factor mix-ups are applied, not dropped.</summary>
        WrongLayer,
        /// <summary>The adapter-ownership guard on conv state and KV is skipped (a state written under one adapter is continued under another).</summary>
        NoStateGuard,
        /// <summary>The router delta is dropped (#2210).</summary>
        SkipRouter,
        /// <summary>Every routed-expert delta is dropped (#2210).</summary>
        SkipExperts,
        /// <summary>Only the routed experts' down-projection delta is dropped (#2210).</summary>
        SkipExpertDown,
        /// <summary>The delta is applied correctly, but every adapted site also allocates (and keeps) a widened F16 copy of its base projection: the expansion precision rule 2 forbids.</summary>
        ExpandBase,
    }

    private LoraMutantVk _loraMut;

    internal LoraMutantVk LoraMut
    {
        get => _loraMut;
        set
        {
            _loraMut = value;
            _host.LfmHostMutant = value switch
            {
                LoraMutantVk.SkipRouter => VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipRouter,
                LoraMutantVk.SkipExperts => VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipExperts,
                LoraMutantVk.SkipExpertDown => VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.SkipExpertDown,
                _ => VulkanQwen3MoeHybridTransformerModel.LoraMutantVk.None,
            };
        }
    }

    /// <summary>Delta dispatches recorded (proof hook: the hooks ran).</summary>
    internal long LoraSiteDispatches => _host.LfmLoraSiteDispatches;

    /// <summary>Packed expert-delta dispatches recorded (proof hook).</summary>
    internal long LoraExpertDispatches => _host.LfmLoraExpertDispatches;

    /// <summary>Test seam: the model-site mutant of the shared host's embedding / LM-head helper (#2333).</summary>
    internal ModelSiteLoraMutant ModelSiteMutant { get => _host.ModelSite.Mutant; set => _host.ModelSite.Mutant = value; }

    /// <summary>Embedding / head delta chains recorded (proof hook, #2333).</summary>
    internal (long Embedding, long Head) ModelSiteApplied => (_host.ModelSite.AppliedEmbedding, _host.ModelSite.AppliedHead);

    /// <inheritdoc/>
    /// <remarks>
    /// Whole-adapter admission before any device work or state change: every entry must be a site this model applies (<see cref="Lfm2Lora.Validate"/>: layer kind, shape; routed experts
    /// on dense layers or outside the model refused), and the sites must fit the delta kernels' descriptor caches. Any rank (#2143: the delta kernel has no rank limit; the device
    /// memory of the factors and the stage-1 tmp is admitted when they are staged, before any state is touched). Admitted once per adapter instance; an adapter that changed after admission is refused (typed).
    /// </remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(VulkanLfm2MoeTransformerModel), Config.VocabSize, Config.HiddenSize, VulkanModelSiteSupport.BothDora);   // #2333: a DoRA magnitude on a model site is refused by site name
        if (AlreadyAdmitted(adapter, nameof(VulkanLfm2MoeTransformerModel))) return;
        Lfm2Lora.Validate(adapter, Config, host: nameof(VulkanLfm2MoeTransformerModel), modelSites: VulkanModelSiteSupport.BothDora);
        foreach (var (layer, proj, _, _) in adapter.EnumerateWeights()!)   // #2215: every admitted site is a declared one, so the uploader stages it
            if (!LoraModelSites.IsModelSiteEntry(layer) && !IsVulkanLoraSiteName(proj))
                throw new LoraNotSupportedException($"LoRA '{adapter.Name}': site '{proj}' passed LFM2 validation but is not a declared VulkanLfm2MoeTransformerModel site; refused rather than skipped.");
        // Descriptor-set budget: every token-level site (router included) takes one set in each delta stage's cache, every packed expert BUFFER one in the packed kernel's
        // (one per (layer, projection) unless a group exceeds maxStorageBufferRange and is split, #2143; counted as the Qwen3.5 MoE host does).
        int tokenSites = 0;
        foreach (var (layer, proj, _, _) in adapter.EnumerateWeights()!)
            if (!LoraModelSites.IsModelSiteEntry(layer) && !proj.StartsWith("mlp.experts.", StringComparison.Ordinal)) tokenSites++;
        int expertBuffers = _host.LfmCountPackedLoraBuffers(adapter);
        if (tokenSites > DescriptorSetCache.Capacity || expertBuffers > DescriptorSetCache.Capacity)
            throw new LoraNotSupportedException(
                $"LoRA '{adapter.Name}': {tokenSites} token-level sites and {expertBuffers} packed expert buffers exceed the {DescriptorSetCache.Capacity} descriptor sets one Vulkan delta kernel can hold; refused rather than failing mid-forward.");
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

    /// <summary>
    /// The site names this host's LoRA admission accepts (#2215): the short-conv, attention and dense-FFN sites, the router <c>mlp.gate</c> and the routed experts
    /// (<c>mlp.experts.0.*</c> stand for the <c>mlp.experts.{j}.*</c> pattern). Admission asserts every accepted site is declared, and the uploader stages each under
    /// <see cref="LoraSiteContract"/> (routed experts packed per (layer, projection)).
    /// </summary>
    internal static readonly string[] VulkanLoraSiteNames =
        ["in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", Lfm2Lora.Router,
         "mlp.experts.0.gate_proj", "mlp.experts.0.up_proj", "mlp.experts.0.down_proj"];

    /// <summary>True when <paramref name="proj"/> is a declared site: one of <see cref="VulkanLoraSiteNames"/> or a routed expert <c>mlp.experts.{j}.{gate,up,down}_proj</c>.</summary>
    internal static bool IsVulkanLoraSiteName(string proj)
        => Array.IndexOf(VulkanLoraSiteNames, proj) >= 0 || System.Text.RegularExpressions.Regex.IsMatch(proj, @"^mlp\.experts\.\d+\.(gate|up|down)_proj$");

    /// <summary>This host's uploader contract (#2215): routed experts packed per (layer, projection), every other admitted site staged; nothing applied elsewhere.</summary>
    internal static readonly VulkanLoraAdapter.SiteContract LoraSiteContract = new(nameof(VulkanLfm2MoeTransformerModel), PackExperts: true, ModelSiteDora: true);

    /// <summary>Records the delta of (<paramref name="layer"/>, <paramref name="proj"/>) into <paramref name="y"/> when the active adapter targets the site.</summary>
    private void LoraSite(nint cmd, int layer, string proj, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int seqLen, int inputDim, int outputDim)
    {
        if (_lora is { } lora)
        {
            int at = layer;
            bool skip = LoraMut switch
            {
                LoraMutantVk.SkipConv => proj is "in_proj" or "out_proj",
                LoraMutantVk.SkipAttention => proj is "q_proj" or "k_proj" or "v_proj" or "o_proj",
                LoraMutantVk.SkipDense => proj is "gate_proj" or "up_proj" or "down_proj",
                _ => false,
            };
            if (LoraMut == LoraMutantVk.WrongLayer) at = NextLayerWithSite(layer, proj);
            if (!skip && _host.LfmApplyLora(cmd, lora, at, proj, x, y, seqLen, inputDim, outputDim) && LoraMut == LoraMutantVk.ExpandBase)
                ExpandBaseMutant(layer, proj, inputDim, outputDim);
        }
        Probe(cmd, layer, proj, y, (long)seqLen * outputDim);   // the projection output with its delta, before anything downstream reads it
    }

    // ── Test probes (#2167): copy an intermediate buffer out of the forward, so an oracle can compare where it is exact ──────────

    /// <summary>
    /// Test seam: intermediate points to capture on every forward. A point is <c>(layer, name)</c> where <c>name</c> is a LoRA site (<c>in_proj</c>, <c>out_proj</c>, <c>q_proj</c>, ...,
    /// <c>down_proj</c>: that projection's output right after its delta, before anything reads it), <c>operator</c> (the hidden state after the conv / attention residual add) or
    /// <c>ffn</c> (after the FFN residual add). Each captured point is appended, per forward, to <see cref="ProbeRows"/>. Null (the default) records nothing.
    /// </summary>
    internal (int Layer, string Point)[]? ProbesForTest { get; set; }

    /// <summary>Captured rows per probe point, one array per forward in call order (row-major <c>[T, width]</c>).</summary>
    internal Dictionary<(int Layer, string Point), List<float[]>> ProbeRows { get; } = new();

    private readonly Dictionary<(int, string), (VulkanDevice.Buffer Buf, long Floats)> _probeHits = new();

    private void Probe(nint cmd, int layer, string point, VulkanDevice.Buffer src, long floats)
    {
        if (ProbesForTest is not { } probes || Array.IndexOf(probes, (layer, point)) < 0) return;
        var buf = _device.AllocateDeviceLocal(floats * sizeof(float));
        _probeHits[(layer, point)] = (buf, floats);
        Fb(cmd);
        VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, src, buf, 0, 0, (ulong)(floats * sizeof(float)));
        Fb(cmd);
    }

    /// <summary>After the forward's final wait: downloads every probe hit into <see cref="ProbeRows"/> and frees its buffer.</summary>
    private void CollectProbes()
    {
        foreach (var (key, (buf, floats)) in _probeHits)
        {
            var rows = new float[floats];
            _device.Download(buf, rows.AsSpan());
            buf.Dispose();
            if (!ProbeRows.TryGetValue(key, out var list)) ProbeRows[key] = list = [];
            list.Add(rows);
        }
        _probeHits.Clear();
    }

    private void DropProbes()
    {
        foreach (var (buf, _) in _probeHits.Values) buf.Dispose();
        _probeHits.Clear();
    }

    // ── ExpandBase mutant: the defect the packed-base footprint check exists to catch ──────────────────────────────────────────────

    private readonly List<VulkanDevice.Buffer> _expandMutantBuffers = [];

    /// <summary>
    /// The deliberately wrong implementation for <see cref="LoraMutantVk.ExpandBase"/>: the first time a site is adapted, a device copy of its base projection widened to F16
    /// (<c>in * out * 2</c> bytes) is allocated and kept, as an implementation that dequantised the packed weight to add the delta would do. Never runs outside the mutant.
    /// </summary>
    private void ExpandBaseMutant(int layer, string proj, int inputDim, int outputDim)
    {
        if (_expandMutantBuffers.Count >= Config.NumLayers * 8) return;
        _expandMutantBuffers.Add(_device.AllocateDeviceLocal((long)inputDim * outputDim * sizeof(ushort)));
    }

    private void DisposeLoraTestState()
    {
        DropProbes();
        foreach (var b in _expandMutantBuffers) b.Dispose();
        _expandMutantBuffers.Clear();
    }

    // ── Footprint seams (packed-base arm): the base weights' bytes and storage types, and the adapter factor allocations ──────

    /// <summary>Device bytes of the model's weights (projections, norms, conv kernels, routed banks, head), as uploaded. Never changes after load.</summary>
    internal long DeviceWeightBytes => _deviceWeightBytes;

    /// <summary>Storage type of every projection of every layer as resident on the device (null for a projection the layer does not have).</summary>
    internal QuantizationType?[][] ProjectionStorageTypes => _layers.Select(l => new QuantizationType?[]
    {
        l.InProj is null ? null : l.InProjQt, l.OutProj is null ? null : l.OutProjQt,
        l.Q is null ? null : l.QQt, l.K is null ? null : l.KQt, l.V is null ? null : l.VQt, l.O is null ? null : l.OQt,
        l.Gate is null ? null : l.GateQt, l.Up is null ? null : l.UpQt, l.Down is null ? null : l.DownQt,
    }).ToArray();

    /// <summary>Requested bytes of the factor buffers of the adapter last prepared (F16 factors: <c>2 * rank * (in + out)</c> per site).</summary>
    internal long LastLoraDeviceBytes => _host.LastLoraDeviceBytes;

    /// <summary>Allocated device bytes (<c>VkMemoryRequirements.size</c>) of the factor buffers of the adapter last prepared.</summary>
    internal long LastLoraAllocatedBytes => _host.LastLoraAllocatedBytes;

    /// <summary>Test seam: the host's LoRA stage-1 tmp format (<c>true</c> = BF16, <c>false</c> = F32, null = <c>DOTLLM_LORA_TMP</c>). The merged-weights oracle is exact only for the F32 tmp.</summary>
    internal bool? LoraTmpBf16Override { get => _host.LoraTmpBf16Override; set => _host.LoraTmpBf16Override = value; }

    /// <summary>The device this model lives on (test seam: live-allocation accounting).</summary>
    internal VulkanDevice DeviceForTest => _device;

    /// <summary>Mutant helper: the next layer (cyclically) that has the same site, so a wrong-layer delta is APPLIED (swapped), not dropped.</summary>
    private int NextLayerWithSite(int layer, string proj)
    {
        for (int d = 1; d < Config.NumLayers; d++)
        {
            int l = (layer + d) % Config.NumLayers;
            bool conv = _layout.LayerKind[l] == HybridLayerKind.ShortConv;
            bool has = proj is "in_proj" or "out_proj" ? conv : proj is "q_proj" or "k_proj" or "v_proj" or "o_proj" ? !conv : !Config.Moe!.IsMoeLayer(l);
            if (has) return l;
        }
        return layer;
    }

    /// <summary>Binds the conv state and the KV cache to the adapter of the forward about to run (<see cref="VulkanLfm2ConvStateCache.BindLoraOwner"/>).</summary>
    private void BindLoraOwners(ILoraAdapter? adapter, VulkanLfm2ConvStateCache state, IKvCache? kvCache, bool continuing)
    {
        if (LoraMut == LoraMutantVk.NoStateGuard) return;
        if (kvCache is VulkanNemotronHKvCache kv) kv.BindLoraOwner(adapter, continuing);
        state.BindLoraOwner(adapter, continuing);
    }

    /// <summary>Test seam: the binding of the model-owned default state.</summary>
    internal (bool Set, object? Owner) DefaultStateOwnerForTest => _defaultState.LoraOwnerForTest;
}
