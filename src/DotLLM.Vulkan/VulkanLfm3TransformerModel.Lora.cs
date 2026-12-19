using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Runtime LoRA on the Vulkan LFM3 model (#2204, epic #2143): the shared site contract <see cref="Lfm3LoraSites"/> (conv in / out, attention q / k / v / attn_gate / o, dense gate / up / down), the delta added to the
/// output of whatever in-place kernel runs the base projection (packed Q4_0 / Q8_0 / F32; nothing is expanded), F16 factors and the stage-1 tmp of <c>DOTLLM_LORA_TMP</c> through the layer-less host's fused delta kernels
/// (<see cref="VulkanQwen3MoeHybridTransformerModel.LfmApplyLora"/>). The conv state and the KV cache are bound to the adapter that wrote them (<see cref="VulkanLfm2ConvStateCache.BindLoraOwner"/>).
/// </summary>
public sealed unsafe partial class VulkanLfm3TransformerModel
{
    private VulkanLoraAdapter? _lora;   // the adapter active for the forward in flight (null = base)

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    /// <summary>Test seam (mutants): the deliberate defect to apply (default none).</summary>
    internal enum LoraMutantVk
    {
        None, SkipConv, SkipAttention, SkipAttnGate, SkipDense, WrongLayer, NoStateGuard,
        /// <summary>The delta is applied correctly, but every adapted site also allocates (and keeps) a widened F16 copy of its base projection: the expansion precision rule 2 forbids.</summary>
        ExpandBase,
    }

    internal LoraMutantVk LoraMut { get; set; }

    /// <summary>Delta dispatches recorded (proof hook: the hooks ran).</summary>
    internal long LoraSiteDispatches => _host.LfmLoraSiteDispatches;

    /// <summary>Test seam: the model-site mutant of the shared host's embedding / LM-head helper (#2333).</summary>
    internal ModelSiteLoraMutant ModelSiteMutant { get => _host.ModelSite.Mutant; set => _host.ModelSite.Mutant = value; }

    /// <summary>Embedding / head delta chains recorded (proof hook, #2333).</summary>
    internal (long Embedding, long Head) ModelSiteApplied => (_host.ModelSite.AppliedEmbedding, _host.ModelSite.AppliedHead);

    /// <inheritdoc/>
    /// <remarks>
    /// Whole-adapter admission before any device work or state change: <see cref="Lfm3LoraSites.Validate"/> (sites, layer kinds, shapes, regions), the declared site contract
    /// and the delta kernels' descriptor budget. Any rank (#2140: the delta kernels have no rank limit; the device memory of the factors and the stage-1 tmp is admitted when they
    /// are staged, and for a batch before any of its requests runs, before any state is touched). Admitted once per adapter instance; an adapter that changed after admission is refused (typed).
    /// </remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(VulkanLfm3TransformerModel), Config.VocabSize, Config.HiddenSize, VulkanModelSiteSupport.BothDora);   // #2333: a DoRA magnitude on a model site is refused by site name
        if (AlreadyAdmitted(adapter, nameof(VulkanLfm3TransformerModel))) return;
        Lfm3LoraSites.Validate(adapter, nameof(VulkanLfm3TransformerModel), Config, VulkanModelSiteSupport.BothDora);
        foreach (var (layer, proj, _, _) in adapter.EnumerateWeights()!)   // #2215: every admitted site is a declared one, so the uploader stages it
            if (!LoraModelSites.IsModelSiteEntry(layer) && !IsVulkanLoraSiteName(proj))
                throw new LoraNotSupportedException($"LoRA '{adapter.Name}': site '{proj}' passed LFM3 validation but is not a declared VulkanLfm3TransformerModel site; refused rather than skipped.");
        int sites = 0;
        foreach (var (layer, _, _, _) in adapter.EnumerateWeights()!) if (!LoraModelSites.IsModelSiteEntry(layer)) sites++;
        if (sites > DescriptorSetCache.Capacity)
            throw new LoraNotSupportedException(
                $"LoRA '{adapter.Name}': {sites} sites exceed the {DescriptorSetCache.Capacity} descriptor sets one Vulkan delta kernel can hold; refused rather than failing mid-forward.");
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
    /// The site names this host's LoRA admission accepts (#2215): the whole <see cref="Lfm3LoraSites"/> contract, including <c>attn_gate</c>, which the old uploader
    /// allow-list did not contain (the gate delta was silently never uploaded: runtime == base at that site on the first Radeon run). Admission asserts every
    /// accepted site is declared, and the uploader stages each under <see cref="LoraSiteContract"/>.
    /// </summary>
    internal static readonly string[] VulkanLoraSiteNames = [.. Lfm3LoraSites.AllSites];

    /// <summary>True when <paramref name="proj"/> is one of <see cref="VulkanLoraSiteNames"/>.</summary>
    internal static bool IsVulkanLoraSiteName(string proj) => Lfm3LoraSites.IsSite(proj);

    /// <summary>This host's uploader contract (#2215): every admitted site is staged as a factor pair; no packed experts, nothing applied elsewhere.</summary>
    internal static readonly VulkanLoraAdapter.SiteContract LoraSiteContract = new(nameof(VulkanLfm3TransformerModel), ModelSiteDora: true);

    private void LoraSite(nint cmd, int layer, string proj, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int seqLen, int inputDim, int outputDim)
    {
        if (_lora is { } lora)
        {
            int at = layer;
            bool skip = LoraMut switch
            {
                LoraMutantVk.SkipConv => proj is Lfm3LoraSites.InProj or Lfm3LoraSites.OutProj,
                LoraMutantVk.SkipAttention => proj is Lfm3LoraSites.QProj or Lfm3LoraSites.KProj or Lfm3LoraSites.VProj or Lfm3LoraSites.OProj,
                LoraMutantVk.SkipAttnGate => proj is Lfm3LoraSites.AttnGate,
                LoraMutantVk.SkipDense => proj is Lfm3LoraSites.GateProj or Lfm3LoraSites.UpProj or Lfm3LoraSites.DownProj,
                _ => false,
            };
            if (LoraMut == LoraMutantVk.WrongLayer) at = (layer + 2) % Config.NumLayers;
            if (!skip && _host.LfmApplyLora(cmd, lora, at, proj, x, y, seqLen, inputDim, outputDim) && LoraMut == LoraMutantVk.ExpandBase
                && _expandMutantBuffers.Count < Config.NumLayers * 10)
                _expandMutantBuffers.Add(_device.AllocateDeviceLocal((long)inputDim * outputDim * sizeof(ushort)));
        }
        Probe(cmd, layer, proj, y, (long)seqLen * outputDim);   // the projection output with its delta, before anything downstream reads it
    }

    // ── Test probes: copy an intermediate buffer out of the forward, so an oracle can compare where it is exact ──────────

    /// <summary>
    /// Test seam: intermediate points to capture. A point is <c>(layer, name)</c>: a LoRA site (that projection's output right after its delta, before anything reads it),
    /// <c>operator</c> (the hidden state after the conv / attention residual add) or <c>ffn</c> (after the FFN residual add). Each captured point is appended, per
    /// submitted forward, to <see cref="ProbeRows"/>. Null (the default) records nothing.
    /// </summary>
    internal (int Layer, string Point)[]? ProbesForTest { get; set; }

    /// <summary>Captured rows per probe point, one array per forward (or row slice) in call order (row-major <c>[T, width]</c>).</summary>
    internal Dictionary<(int Layer, string Point), List<float[]>> ProbeRows { get; } = new();

    private readonly List<((int, string) Key, VulkanDevice.Buffer Buf, long Floats)> _probeHits = [];

    private void Probe(nint cmd, int layer, string point, VulkanDevice.Buffer src, long floats)
    {
        if (ProbesForTest is not { } probes || Array.IndexOf(probes, (layer, point)) < 0) return;
        var buf = _device.AllocateDeviceLocal(floats * sizeof(float));
        _probeHits.Add(((layer, point), buf, floats));
        Fb(cmd);
        VulkanQwen3MoeHybridTransformerModel.Q4Copy(cmd, src, buf, 0, 0, (ulong)(floats * sizeof(float)));
        Fb(cmd);
    }

    /// <summary>After a submission's final wait: downloads every probe hit into <see cref="ProbeRows"/> and frees its buffer.</summary>
    private void CollectProbes()
    {
        foreach (var (key, buf, floats) in _probeHits)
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
        foreach (var (_, buf, _) in _probeHits) buf.Dispose();
        _probeHits.Clear();
    }

    private readonly List<VulkanDevice.Buffer> _expandMutantBuffers = [];

    private void DisposeLoraTestState()
    {
        DropProbes();
        foreach (var b in _expandMutantBuffers) b.Dispose();
        _expandMutantBuffers.Clear();
    }

    // ── Footprint seams (packed-base arm): the base weights' bytes and storage types, and the adapter factor allocations ──────

    /// <summary>Device bytes of the model's weights as uploaded. Never changes after load.</summary>
    internal long DeviceWeightBytes => _deviceWeightBytes;

    /// <summary>Storage type of every projection of every layer as resident on the device (null for a projection the layer does not have).</summary>
    internal QuantizationType?[][] ProjectionStorageTypes => _layers.Select(l => new QuantizationType?[]
    {
        l.InProj is null ? null : l.InProjQt, l.OutProj is null ? null : l.OutProjQt,
        l.Q is null ? null : l.QQt, l.K is null ? null : l.KQt, l.V is null ? null : l.VQt, l.O is null ? null : l.OQt, l.AttnGate is null ? null : l.AttnGateQt,
        l.Gate is null ? null : l.GateQt, l.Up is null ? null : l.UpQt, l.Down is null ? null : l.DownQt,
    }).ToArray();

    /// <summary>Requested bytes of the factor buffers of the adapter last prepared (F16 factors: <c>2 * rank * (in + out)</c> per site).</summary>
    internal long LastLoraDeviceBytes => _host.LastLoraDeviceBytes;

    /// <summary>Allocated device bytes (<c>VkMemoryRequirements.size</c>) of the factor buffers of the adapter last prepared.</summary>
    internal long LastLoraAllocatedBytes => _host.LastLoraAllocatedBytes;

    /// <summary>Test seam: the host's LoRA stage-1 tmp format (<c>true</c> = BF16, <c>false</c> = F32, null = <c>DOTLLM_LORA_TMP</c>, BF16 by default since #2142). The merged-weights oracle is exact only for the F32 tmp.</summary>
    internal bool? LoraTmpBf16Override { get => _host.LoraTmpBf16Override; set => _host.LoraTmpBf16Override = value; }

    /// <summary>The device this model lives on (test seam: live-allocation accounting).</summary>
    internal VulkanDevice DeviceForTest => _device;

    private void BindLoraOwners(ILoraAdapter? adapter, VulkanLfm2ConvStateCache state, IKvCache? kvCache, bool continuing)
    {
        if (LoraMut == LoraMutantVk.NoStateGuard) return;
        if (kvCache is VulkanNemotronHKvCache kv) kv.BindLoraOwner(adapter, continuing);
        state.BindLoraOwner(adapter, continuing);
    }

    /// <summary>Test seam: the binding of the model-owned default state.</summary>
    internal (bool Set, object? Owner) DefaultStateOwnerForTest => _defaultState.LoraOwnerForTest;
}
