using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Runtime LoRA for the Vulkan Qwen3.5 hybrid (Bonsai 2 / 2.5), issue #2097; the mirror of <c>Qwen3HybridDenseTransformerModel.Lora.cs</c>. The delta
/// <c>y += (x B) A</c> (scale <c>alpha / rank</c> pre-folded into <c>B</c> at upload) runs as the fused two-dispatch LoRA-delta kernel in the same command
/// buffer, right after the base projection of each adapted site, on the activation BEFORE any Hadamard rotation. The base weights stay packed (no merge, no
/// expansion). A scale of 0 uploads <c>B = 0</c>, so the delta adds exactly 0 and the output is bit-identical to no adapter. Fast paths that would bypass the
/// delta (the F16-activation down projection) are skipped while an adapter is active; the stacked batch forward refuses adapters (<c>ValidateBatch</c>).
/// </summary>
public sealed partial class VulkanQwen3HybridDenseTransformerModel
{
    private VulkanLoraAdapter.FactorFormat? _loraDefaultFormat;   // read from the environment on first adapter use (a bad value must not fail a model load without an adapter); 16-bit by default (precision rule 1)
    private VulkanLoraAdapterCache? _loraCache;
    private VulkanLoraAdapter? _currentLora;
    private readonly LoraDeltaGemvFusedF32Kernel?[] _loraKernels = new LoraDeltaGemvFusedF32Kernel?[6];   // by factor format (F32, F16, BF16), then the same three with BF16 tmp

    private LoraDeltaGemvFusedF32Kernel LoraKernel(VulkanLoraAdapter.FactorFormat f)
    {
        int i = f == VulkanLoraAdapter.FactorFormat.F32 ? 0 : (int)f + 1;
        bool tmp16 = Bf16TmpUsable(f);
        if (tmp16) i += 3;
        return _loraKernels[i] ??= LoraDeltaGemvFusedF32Kernel.TryCreate(_device, _spvDir!, (int)f, tmp16)
            ?? throw new NotSupportedException($"Vulkan LoRA ({f} factors) needs the lora_delta_* shaders, which are missing from this build.");
    }

    // LoRA stage-1 tmp[rows, rank] storage (#2110): BF16 by default since 2026-12-03 (docs/PRECISION.md E22: the F32 exception was withdrawn; the CUDA KL 1e-3 that motivated it is the W2A8 int8-activation
    // noise floor, Vulkan measures 5e-7). DOTLLM_LORA_TMP=f32 opts out to F32 tmp; bf16 is also accepted. The device needs storageBuffer16BitAccess and F16/BF16 factors, otherwise F32 tmp is used (Bf16TmpUsable).
    private static bool? s_loraTmpBf16Env;

    private static bool LoraTmpBf16FromEnv() => s_loraTmpBf16Env ??= ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP"));

    /// <summary>Unset or <c>bf16</c> means BF16 (the default since 2026-12-03, docs/PRECISION.md E22), <c>f32</c> means F32 (the opt-out); any other value (for example <c>fp32</c>) is an error rather than a silent default.</summary>
    internal static bool ParseLoraTmpEnv(string? v) => string.IsNullOrWhiteSpace(v) || v.Equals("bf16", StringComparison.OrdinalIgnoreCase) ? true
        : v.Equals("f32", StringComparison.OrdinalIgnoreCase) ? false
        : throw new ArgumentException($"DOTLLM_LORA_TMP='{v}' is not one of f32, bf16.");

    /// <summary>
    /// Store the LoRA stage-1 <c>tmp[rows, rank]</c> intermediate as BF16 (2 bytes, widened on read, F32 accumulate) instead of F32 (#2110).
    /// Default on (BF16); needs F16/BF16 factors (F32 factors keep F32 tmp) and the device's <c>storageBuffer16BitAccess</c> (without it the F32 tmp is used). <c>DOTLLM_LORA_TMP=f32</c> or this override (tests) turns it off.
    /// </summary>
    internal bool? LoraTmpBf16Override { get; set; }

    private bool LoraTmpBf16 => LoraTmpBf16Override ?? LoraTmpBf16FromEnv();

    /// <summary>Bytes per tmp element for an adapter stored as <paramref name="f"/> under the current mode.</summary>
    private int LoraTmpElemBytes(VulkanLoraAdapter.FactorFormat f) => Bf16TmpUsable(f) ? sizeof(ushort) : sizeof(float);

    /// <summary>BF16 tmp needs 16-bit factors (the _w16t shaders) and the device's <c>storageBuffer16BitAccess</c> (the shaders use a <c>uint16_t</c> SSBO); otherwise F32 tmp with the _w16 shaders.</summary>
    private bool Bf16TmpUsable(VulkanLoraAdapter.FactorFormat f) => LoraTmpBf16 && f != VulkanLoraAdapter.FactorFormat.F32 && (Storage16BitOverride ?? _device.NumericFeatures.StorageBuffer16BitAccess);

    /// <summary>Test seam: simulates a device with (true) or without (false) <c>storageBuffer16BitAccess</c>; null reads the device.</summary>
    internal bool? Storage16BitOverride { get; set; }

    /// <summary>Device bytes of the factors of the adapter last used (test / reporting seam).</summary>
    internal long LastLoraDeviceBytes { get; private set; }
    private VulkanDevice.Buffer? _loraTmp;
    private long _loraTmpBytes;
    private ILoraAdapter? _loraValidated;
    private ILoraAdapter? _loraCachesFor;   // the adapter whose descriptor sets the delta kernels' caches hold

    /// <inheritdoc/>
    /// <remarks>#2143: frees what this model staged for adapters the registry released; called by the server under the model's gate when an adapter goes,
    /// so an idle model (or one serving only base requests) does not hold a deleted adapter's device memory.</remarks>
    public void DrainReleasedLoraAdapters() { if (_loraReleased is { IsEmpty: false }) DrainReleasedLora(); }

    /// <summary>The base forwards' drain: only outside an adapter forward (which drained at its own start, before staging its adapter).</summary>
    private void DrainReleasedLoraOnBasePath() { if (_loraReleased is { IsEmpty: false } && _currentLora is null) DrainReleasedLora(); }

    // Adapters the registry released (#2143, LoraAdapterLifetime): their uploads are dropped at this model's next forward, on its own thread.
    private readonly LoraReleaseInbox _loraReleased = new();

    private void DrainReleasedLora()
    {
        bool dropped = false;
        while (_loraReleased is not null && _loraReleased.TryTake(out var released))
        {
            if (DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(_loraValidated, released)) _loraValidated = null;
            dropped |= _loraCache is not null && _loraCache.Remove(released) > 0;
        }
        // A freed buffer handle can be recycled by the next allocation: no descriptor set may still name one (as when the cache grows below).
        if (dropped) { InvalidateDescriptorCaches(); foreach (var k in _loraKernels) k?.InvalidateDescriptorCache(); _loraCachesFor = null; }
    }

    /// <summary>Descriptor sets cached by the LoRA delta kernels (test seam: after an adapter switch only the new adapter's sets remain).</summary>
    internal int LoraCachedSets => _loraKernels.Sum(k => k?.CachedSets ?? 0);

    /// <summary>Times the delta kernels' caches were reset because a different adapter became active (test seam).</summary>
    internal int LoraCacheSwitchResets { get; private set; }

    /// <inheritdoc/>
    /// <remarks>Admission surface (server 400 / CLI one line): the same validation the forward runs, reported as a refusal.</remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        try { ValidateLoraAdapter(adapter); }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException and not LoraNotSupportedException)
        { throw new LoraNotSupportedException(ex.Message); }
    }

    private ITensor ForwardWithAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState, IGdnState? gdnState = null)
    {
        if (_loraReleased is { IsEmpty: false }) DrainReleasedLora();
        if (adapter is null) return Forward(tokenIds, positions, deviceId, kvCache, gdnState: gdnState, mtpState: mtpState);
        ValidateLoraAdapter(adapter);
        // #2131: a zero scale makes every delta zero, but dispatching it still turns -0 into +0; the base forward is the bit-identical answer. Every per-request state goes through
        // unchanged (a batch request's own GDN state, an MTP state's hidden-row capture): a zero-scale request is exactly a no-adapter request.
        if (LoraScale.IsZero(adapter)) return Forward(tokenIds, positions, deviceId, kvCache, gdnState: gdnState, mtpState: mtpState);
        _loraCache ??= new VulkanLoraAdapterCache(_device);
        long before = _loraCache.Epoch;   // an eviction + upload keeps Count but frees buffers: compare the epoch
        var vk = _loraCache.GetOrAdd(adapter, FactorFormatOverride ?? (_loraDefaultFormat ??= VulkanLoraAdapter.FormatFromEnvironment()), LoraSiteContract);
        _loraReleased?.Watch(adapter);   // #2143
        LoraKernel(vk.Format);
        LastLoraDeviceBytes = vk.DeviceBytes;
        long needed = (long)tokenIds.Length * Math.Max(vk.Rank, vk.MaxLayerSiteRank);   // a site's own rank can exceed the adapter default (#2172)
        bool changed = _loraCache.Epoch != before;
        long neededBytes = needed * LoraTmpElemBytes(vk.Format);
        if (_loraTmp is null || _loraTmpBytes < neededBytes)
        {
            // Admitted and allocated before the old tmp is released: a refusal or a failed allocation leaves the old (smaller, still valid) tmp in place, never a disposed one.
            VulkanLoraAdmission.EnsureFits(_device, $"LoRA rank-{vk.Rank} stage-1 scratch for {tokenIds.Length} tokens", neededBytes);
            var grown = _device.AllocateDeviceLocal(neededBytes);
            _loraTmp?.Dispose();
            _loraTmp = grown;
            _loraTmpBytes = neededBytes;
            changed = true;
        }
        if (VulkanModelSiteLora.AnyActive(vk)) ModelSite.Prepare(vk, tokenIds.Length);   // #2333: the model sites' own F32 tmp, before anything is recorded
        bool switched = _loraCachesFor is not null && !ReferenceEquals(_loraCachesFor, adapter);
        if (changed) { InvalidateDescriptorCaches(); foreach (var k in _loraKernels) k?.InvalidateDescriptorCache(); _loraCachesFor = null; }   // a recycled buffer handle must not bind a stale set
        // The delta kernels' caches hold 1024 sets and never evict: a different adapter's sites are dead weight, so a switch starts them empty (about 3-4 cached adapters used to overflow them, #2121 review).
        if (!ReferenceEquals(_loraCachesFor, adapter)) { foreach (var k in _loraKernels) k?.InvalidateDescriptorCache(); _loraCachesFor = adapter; }
        if (switched) LoraCacheSwitchResets++;
        _currentLora = vk;
        try { return Forward(tokenIds, positions, deviceId, kvCache, gdnState: gdnState, mtpState: mtpState); }
        finally { _currentLora = null; }
    }

    /// <summary>
    /// The site names this host's LoRA admission can accept (#2215; routed experts as <c>mlp.experts.0.*</c> samples of the <c>mlp.experts.{j}.*</c> pattern). Admission
    /// asserts every site it accepts is in this set (<see cref="IsVulkanLoraSiteName"/>), and the uploader stages every entry under <see cref="LoraSiteContract"/>, so a
    /// device-free test can check that each admitted site is staged, never skipped.
    /// </summary>
    internal static readonly string[] VulkanLoraSiteNames =
        ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

    /// <summary>True when <paramref name="proj"/> is one of <see cref="VulkanLoraSiteNames"/>.</summary>
    internal static bool IsVulkanLoraSiteName(string proj) => Array.IndexOf(VulkanLoraSiteNames, proj) >= 0;

    /// <summary>This host's uploader contract (#2215): every admitted site is staged; nothing is applied elsewhere.</summary>
    internal static readonly VulkanLoraAdapter.SiteContract LoraSiteContract = new(nameof(VulkanQwen3HybridDenseTransformerModel), ModelSiteDora: true);

    /// <summary>
    /// The per-site half of admission, device-free (#2219, so a CPU test pins the typed refusals): every entry must be region-free, on a layer of the model, a site of that
    /// layer's kind (<paramref name="siteShape"/> returns null otherwise) with the base projection's shape, and a declared site name. Every refusal is a
    /// <see cref="LoraNotSupportedException"/> naming the adapter and the site.
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="kinds">Per-layer kind (Gated DeltaNet or full attention).</param>
    /// <param name="siteShape">(layer, site, isGdnLayer) to the base projection's (input, output) dims, or null when the layer has no such site.</param>
    internal static void ValidateLoraSites(ILoraAdapter adapter, IReadOnlyList<HybridLayerKind> kinds, Func<int, string, bool, (int In, int Out)?> siteShape)
    {
        var entries = adapter.EnumerateWeights()
            ?? throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' cannot enumerate its sites; the Qwen3.5 hybrid validates every site before compute.");
        foreach (var (layer, proj, region, w) in entries)
        {
            if (LoraModelSites.IsModelSiteEntry(layer)) continue;   // #2333: embed_tokens / lm_head belong to no layer (admitted by LoraModelSites.Require)
            if (region != LoraRegion.Any)
                throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}': region-scoped entries ('{proj}', {region}) are not supported by the Qwen3.5 hybrid.");
            if ((uint)layer >= (uint)kinds.Count)
                throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' targets layer {layer}; the model has {kinds.Count} layers.");
            bool gdn = kinds[layer] == HybridLayerKind.GatedDeltaNet;
            var shape = siteShape(layer, proj, gdn)
                ?? throw new LoraNotSupportedException(
                    $"LoRA adapter '{adapter.Name}': '{proj}' is not an adaptable site on layer {layer} ({(gdn ? "Gated DeltaNet" : "full attention")}) of the Qwen3.5 hybrid.");
            if (w.InputDim != shape.In || w.OutputDim != shape.Out)
                throw new LoraNotSupportedException(
                    $"LoRA adapter '{adapter.Name}' layer {layer} '{proj}' is {w.InputDim}x{w.OutputDim}; the base projection is {shape.In}x{shape.Out}.");
            if (!IsVulkanLoraSiteName(proj))   // #2215: an admitted site must be a declared site name (the uploader contract test relies on it)
                throw new InvalidOperationException($"{nameof(VulkanQwen3HybridDenseTransformerModel)} admitted LoRA site '{proj}', which is missing from {nameof(VulkanLoraSiteNames)}.");
        }
    }

    /// <summary>Every adapted site must be one the model has on that layer kind, with the base projection's shape (checked before any command buffer opens). Every refusal is a
    /// <see cref="LoraNotSupportedException"/> naming the site (#2219: was NotSupportedException / ArgumentException).</summary>
    /// <remarks>
    /// Every refusal that can occur for an adapter is made HERE, before any request of a batch runs and before any device upload: the shaders / factor-format needed, then
    /// region / layer / site / shape (there is no rank limit, #2143; device-memory admission of the upload happens in <c>VulkanLoraAdapter.UploadAs</c>, see <c>ForwardBatch</c>). A refusal in <c>ForwardWithAdapter</c> (after the upload) would leave
    /// earlier requests of a batch advanced.
    /// </remarks>
    internal void ValidateLoraAdapter(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _loraValidated)) return;
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(VulkanQwen3HybridDenseTransformerModel), Config.VocabSize, Config.HiddenSize, VulkanModelSiteSupport.BothDora);   // #2333
        DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, nameof(VulkanQwen3HybridDenseTransformerModel), VulkanModelSiteSupport.BothDora);   // #2171
        LoraKernel(FactorFormatOverride ?? (_loraDefaultFormat ??= VulkanLoraAdapter.FormatFromEnvironment()));   // missing shaders / a bad DOTLLM_VK_LORA_FACTORS surface now, not mid-batch
        var kinds = _layout.LayerKind;
        ValidateLoraSites(adapter, kinds, (layer, proj, gdn) =>
        {
            ref readonly var lb = ref _weights.Layers[layer];
            return proj switch
            {
                "in_proj_qkv" when gdn && lb.Gdn is not null => (lb.Gdn.Value.QkvInputDim, lb.Gdn.Value.QkvOutputDim),
                "in_proj_z" when gdn && lb.Gdn is not null => (lb.Gdn.Value.GateInputDim, lb.Gdn.Value.GateOutputDim),
                "in_proj_a" when gdn && lb.Gdn is not null => (lb.Gdn.Value.AlphaInputDim, lb.Gdn.Value.AlphaOutputDim),
                "in_proj_b" when gdn && lb.Gdn is not null => (lb.Gdn.Value.BetaInputDim, lb.Gdn.Value.BetaOutputDim),
                "out_proj" when gdn && lb.Gdn is not null => (lb.Gdn.Value.OutInputDim, lb.Gdn.Value.OutOutputDim),
                "q_proj" when !gdn && lb.Attention is not null => (lb.Attention.Value.QInputDim, lb.Attention.Value.QOutputDim),
                "k_proj" when !gdn && lb.Attention is not null => (lb.Attention.Value.KInputDim, lb.Attention.Value.KOutputDim),
                "v_proj" when !gdn && lb.Attention is not null => (lb.Attention.Value.VInputDim, lb.Attention.Value.VOutputDim),
                "o_proj" when !gdn && lb.Attention is not null => (lb.Attention.Value.OInputDim, lb.Attention.Value.OOutputDim),
                "gate_proj" => (lb.Ffn.GateInputDim, lb.Ffn.GateOutputDim),
                "up_proj" => (lb.Ffn.UpInputDim, lb.Ffn.UpOutputDim),
                "down_proj" => (lb.Ffn.DownInputDim, lb.Ffn.DownOutputDim),
                _ => ((int, int)?)null,
            };
        });
        _loraValidated = adapter;
    }

    /// <summary>
    /// Records the delta of <paramref name="proj"/> at <paramref name="layer"/> into <paramref name="y"/> (the base projection output) when the active adapter
    /// targets it. A leading barrier orders it after the base projection's write of <paramref name="y"/>; a trailing one orders the shared tmp scratch and the
    /// RMW of <paramref name="y"/> before the next dispatch.
    /// </summary>
    private void ApplyLoraVk(nint cmdBuf, int layer, string proj, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int seqLen, int inputDim, int outputDim)
    {
        if (_currentLora?.Get(layer, proj) is not { } w) return;
        if (w.InputDim != inputDim || w.OutputDim != outputDim)
            throw new InvalidOperationException($"LoRA layer {layer} '{proj}' is {w.InputDim}x{w.OutputDim}; the base projection is {inputDim}x{outputDim}.");
        var kernel = LoraKernel(_currentLora.Format);
        int passes = LoraMut == LoraMutantVk.ApplyTwice ? 2 : 1;
        if (LoraMut == LoraMutantVk.SkipAll) return;
        if (LoraMut == LoraMutantVk.SkipInputSide && proj is "q_proj" or "k_proj" or "v_proj" or "in_proj_qkv" or "in_proj_z" or "in_proj_a" or "in_proj_b" or "gate_proj" or "up_proj") return;
        for (int p = 0; p < passes; p++)
        {
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            kernel.Record(cmdBuf, x, w.B, w.A, y, _loraTmp!, seqLen: seqLen, inputDim: inputDim, outputDim: outputDim, rank: w.Rank);
        }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
    }

    /// <summary>Test seam (mutants): the deliberate defect to apply (default none). Image-row and text-row selectivity is covered on the CPU model.</summary>
    internal enum LoraMutantVk { None, ApplyTwice, SkipAll, SkipInputSide }

    internal LoraMutantVk LoraMut { get; set; }

    /// <summary>Test seam: the factor storage format for the next adapter upload (null = the model's default, <c>DOTLLM_VK_LORA_FACTORS</c>).</summary>
    internal VulkanLoraAdapter.FactorFormat? FactorFormatOverride { get; set; }

    private VulkanModelSiteLora? _modelSite;

    /// <summary>The embedding / LM-head LoRA helper (#2333), created on first use.</summary>
    private VulkanModelSiteLora ModelSite => _modelSite ??= new VulkanModelSiteLora(_device, _spvDir ?? throw new InvalidOperationException("The SPIR-V directory of this model is unknown."))
    {
        // DoRA's g is computed from the host-readable base tables (#2333 phase 2); a tied head reads the embedding table (the loader gives the head that pointer).
        TableProvider = embedding => embedding ? _weights.SiteEmbedTable : _weights.SiteHeadTable,
    };

    /// <summary>Test seam: the model-site mutant of this host's helper.</summary>
    internal ModelSiteLoraMutant ModelSiteMutant { get => ModelSite.Mutant; set => ModelSite.Mutant = value; }

    /// <summary>Embedding / head delta chains recorded (proof hooks).</summary>
    internal (long Embedding, long Head) ModelSiteApplied => (_modelSite?.AppliedEmbedding ?? 0, _modelSite?.AppliedHead ?? 0);

    private void DisposeLora()
    {
        _modelSite?.Dispose();
        foreach (var k in _loraKernels) k?.Dispose();
        _loraTmp?.Dispose();
        _loraCache?.Dispose();
    }
}
