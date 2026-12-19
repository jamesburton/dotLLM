using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Runtime LoRA for the Vulkan Qwen3.5 / 3.6 MoE hybrid (#2121), the mirror of the CPU <see cref="Qwen3MoeHybridTransformerModel"/> and the CUDA model with the same
/// site contract (<see cref="Qwen3MoeHybridLora"/>): routed experts, Gated-DeltaNet, full attention (the fused <c>[q | gate]</c> <c>q_proj</c>) and the shared expert; the router
/// (<c>mlp.gate</c>, delta on the logits before softmax / top-k) and the shared-expert gate vector (<c>mlp.shared_expert_gate</c>, delta on the gate logit before the sigmoid) are applied too (#2131);
/// anything else is refused whole before any device work. Factors are resident as F16 (BF16 / F32 by <c>DOTLLM_VK_LORA_FACTORS</c>) with
/// <c>alpha / rank</c> folded into <c>B</c>, widened in registers, F32 accumulate; the delta of a token-level site is the two-dispatch fused kernel of the dense hybrid
/// (<see cref="LoraDeltaGemvFusedF32Kernel"/>, F32 stage-1 tmp by default, BF16 opt-in behind <c>storageBuffer16BitAccess</c>) and the delta of an expert site is the indexed
/// kernel (<see cref="MoeIndexedLoraDeltaW16Kernel"/>: one packed factor buffer and one dispatch per (layer, projection); F16, BF16 or the F32-factor control), both recorded in the same command buffer right after
/// the base projection. The packed expert and projection weights are never merged or expanded.
/// <para>
/// While an adapter is active, every route that has no delta hook is bypassed to one that has, never silently skipped: the single-token fused decode command buffer
/// (<c>ForwardDecodeFused</c>), the fused single-token MoE decode (<c>RecordMoeDecodeFast</c>), the grouped coopmat prefill experts and the overlapped shared-expert chain all fall back to the
/// per-layer submission with the indexed expert kernels and the serial shared expert; the CPU-placed MoE layers run the adapter through <c>MoeSwiGluMlp</c>. Tiered experts (slot-rewritten ids: the delta reads a copy of the expert ids taken before the rewrite) and Edge0 latent
/// experts (gate / up read the gathered latent row, down writes the latent row; #2162) apply the packed expert delta; the MTP/DFlash verify forwards have no hook and refuse an adapter.
/// </para>
/// </summary>
public sealed partial class VulkanQwen3MoeHybridTransformerModel
{
    /// <summary>Applies a runtime LoRA adapter (#2121): experts, GDN, attention and the shared expert; a target with no hook is refused whole.</summary>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    /// <remarks>
    /// #2290: the multi-row <c>Forward(..., adapter)</c> applies the adapter to every returned row (every route without a delta hook is bypassed), and a rejected round restores
    /// the GDN state + conv checkpoint (<c>Checkpoint.cs</c>; the KV rows are the caller's rollback) and replays the accepted prefix through the same adapter-carrying forward.
    /// Covered by <c>VulkanQwen35MoeSpeculationTests</c> (greedy identity under an adapter that changes the output, a restore-skipping mutant). The qwen4exp host is its own class
    /// (<c>VulkanQwen4ExpTransformerModel</c>) and claims the flag separately.
    /// </remarks>
    public bool SupportsSpeculativeVerifyWithAdapter => true;

    /// <inheritdoc/>
    /// <remarks>
    /// #2291: <c>Forward(..., adapter, mtpState)</c> records the adapter-applied trunk and captures its post-final-norm rows; the head's absorb and draft steps are the base head (it only proposes)
    /// and run outside the adapter scope. The head is opt-in on this host (<c>DOTLLM_VK_QWEN35MOE_MTP=1</c>); the flag is moot without it. A rejected round restores the checkpoint and replays under the adapter.
    /// </remarks>
    public bool SupportsMtpWithAdapter => true;

    /// <inheritdoc/>
    /// <remarks>#2291: the row-snapshot verify forward carries the adapter (this host has no device argmax or Gumbel verify).</remarks>
    public bool SupportsVerifyFastPathsWithAdapter => true;

    private VulkanLoraAdapter.FactorFormat? _loraDefaultFormat;   // read from the environment on first adapter use (a bad value must not fail a model load without an adapter)
    private VulkanLoraAdapterCache? _loraCache;
    private VulkanLoraAdapter? _currentLora;
    private ILoraAdapter? _currentLoraSource;
    private readonly LoraDeltaGemvFusedF32Kernel?[] _loraKernels = new LoraDeltaGemvFusedF32Kernel?[6];   // by factor format (F32, F16, BF16), then the same three with BF16 tmp
    private MoeIndexedLoraDeltaW16Kernel? _moeLoraPacked;
    private ILoraAdapter? _loraCachesFor;   // the adapter whose descriptor sets the LoRA kernels' caches hold; a different adapter starts from empty caches
    private VulkanDevice.Buffer? _loraTmp;
    private long _loraTmpBytes;
    private ILoraAdapter? _loraValidated;
    private int _loraLayer;   // the layer whose MoE FFN is being recorded (set by RunGpuPlacedMoeLayer)

    /// <summary>Test seam (mutants): the deliberate defect to apply (default none).</summary>
    internal enum LoraMutantVk
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>Skips every non-expert site (GDN, attention, shared expert): the pre-#2121 behaviour.</summary>
        SkipNonExpert,
        /// <summary>Applies a non-expert site's delta of the OTHER layer of the pair (<c>layer ^ 1</c>; fixtures pair 0/1 and 2/3, so the kind matches).</summary>
        WrongLayer,
        /// <summary>Applies nothing at the routed experts (the expert hooks are dropped).</summary>
        SkipExperts,
        /// <summary>Takes the fused single-token decode / fast MoE routes as if no adapter were active (a fused-path drop: the adapter is silently not applied there).</summary>
        FusedPathDrop,
        /// <summary>Applies the shared expert's delta nowhere (the shared hooks are dropped).</summary>
        SkipShared,
        /// <summary>Drops the router delta (#2210).</summary>
        SkipRouter,
        /// <summary>A tiered layer's packed delta reads the slot-rewritten ids as if they were expert ids (#2162: the pre-rewrite copy is ignored).</summary>
        TierSlotIds,
        /// <summary>An Edge0 layer applies the other layer of the pair's expert factors (<c>layer ^ 1</c>, #2162).</summary>
        Edge0WrongLayer,
        /// <summary>An Edge0 layer applies the gate factors to up and the up factors to gate (#2162).</summary>
        Edge0SwapGateUp,
        /// <summary>An Edge0 layer applies no expert delta at all (#2162).</summary>
        Edge0Skip,
        /// <summary>Drops only the routed experts' down-projection delta (#2210).</summary>
        SkipExpertDown,
        /// <summary>qwen4exp (#2161): every site (token-level and expert) takes the factors of the layer four later (modulo the layer count): the same layer KIND on a model whose kinds repeat every four layers.</summary>
        WrongLayerStride4,
        /// <summary>The expert hooks swap the gate and up factors (a wrong projection / slot table).</summary>
        SwapGateUp,
        /// <summary>qwen4exp (#2252): drops the shared-expert gate vector's delta (<c>mlp.shared_expert_gate</c>) only.</summary>
        SkipSharedGateVector,
        /// <summary>qwen4exp (#2252): drops every gated-residual mixer <c>input_mix_weight_down</c> delta.</summary>
        SkipHcDown,
        /// <summary>qwen4exp (#2252): drops every gated-residual mixer <c>input_mix_weight_up</c> delta.</summary>
        SkipHcUp,
        /// <summary>qwen4exp (#2252): drops every gated-residual <c>block_inject_weight</c> delta.</summary>
        SkipHcInject,
        /// <summary>qwen4exp (#2252): drops the model-level head mixer's deltas only.</summary>
        SkipHeadMixer,
        /// <summary>qwen4exp (#2252): drops the token-mixer-side gated-residual mixer (<c>attn_hyper_connection.*</c>) only.</summary>
        SkipAttnHc,
        /// <summary>qwen4exp (#2252): drops the MoE-side gated-residual mixer (<c>mlp_hyper_connection.*</c>) only.</summary>
        SkipMlpHc,
        /// <summary>qwen4exp (#2252): wrong scale, every token-level delta is applied twice (2x alpha / rank).</summary>
        ApplyTwice,
        /// <summary>Drops the router and shared-gate-vector sites only (the pre-#2131 behaviour for them).</summary>
        SkipRouting,
        /// <summary>Applies the router delta to the logits AFTER the top-k kernel consumed them (selection and weights ignore it).</summary>
        RouterAfterTopk,
        /// <summary>Chooses the decomposed gate path for an adapted gate vector but drops its apply (#2219: the read-tracking check must catch it; the probe is non-counting).</summary>
        SkipGateVectorApply,
        /// <summary>qwen4exp (#2252): keeps the fused norm + inject kernel (#2250, Q8_0 inject, prefill rows) on while the adapter targets that read's <c>block_inject_weight</c>, so the
        /// inject delta lands AFTER the inject-gain activation the fused kernel already applied (the merge hazard the host's bypass removes).</summary>
        InjectAfterActivation,
    }

    /// <summary>The layer whose factors a token-level site of <paramref name="layer"/> reads: the layer itself, or the wrong-layer mutants' substitute (shared by the apply and the non-counting probes).</summary>
    private int LoraLayerOf(int layer) => LoraMut switch
    {
        LoraMutantVk.WrongLayer => layer ^ 1,
        LoraMutantVk.WrongLayerStride4 => (layer + 4) % Config.NumLayers,
        _ => layer,
    };

    internal LoraMutantVk LoraMut { get; set; }

    /// <summary>Test seam (mutant): false dispatches a zero-scale adapter's deltas like any other (the pre-fix behaviour); true (production) runs the base forward.</summary>
    internal bool ZeroScaleRunsBase { get; set; } = true;

    /// <summary>Test seam: the factor storage format for the next adapter upload (null = <c>DOTLLM_VK_LORA_FACTORS</c>, F16 by default).</summary>
    internal VulkanLoraAdapter.FactorFormat? FactorFormatOverride { get; set; }

    /// <summary>
    /// Store the LoRA stage-1 <c>tmp[rows, rank]</c> as BF16 (2 bytes) instead of F32 (#2110). Default on (BF16, 2026-12-03); needs 16-bit factors and the device's <c>storageBuffer16BitAccess</c>
    /// (checked here: without it the F32 tmp is used). <c>DOTLLM_LORA_TMP=f32</c> or this override turns it off; any other env value is an error.
    /// </summary>
    internal bool? LoraTmpBf16Override { get; set; }

    private static bool? s_loraTmpBf16Env;
    private bool LoraTmpBf16 => LoraTmpBf16Override ?? (s_loraTmpBf16Env ??= VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));
    private bool Bf16TmpUsable(VulkanLoraAdapter.FactorFormat f) => LoraTmpBf16 && f != VulkanLoraAdapter.FactorFormat.F32 && (Storage16BitOverride ?? _device.NumericFeatures.StorageBuffer16BitAccess);

    /// <summary>Test seam: simulates a device with (true) or without (false) <c>storageBuffer16BitAccess</c>; null reads the device.</summary>
    internal bool? Storage16BitOverride { get; set; }
    private int LoraTmpElemBytes(VulkanLoraAdapter.FactorFormat f) => Bf16TmpUsable(f) ? sizeof(ushort) : sizeof(float);

    /// <summary>Device bytes of the factors of the adapter last used (test / reporting seam).</summary>
    internal long LastLoraDeviceBytes { get; private set; }

    /// <summary>Allocated device bytes of the factor buffers of the adapter last used (<see cref="VulkanLoraAdapter.DeviceAllocatedBytes"/>; test seam).</summary>
    internal long LastLoraAllocatedBytes { get; private set; }

    /// <summary>Forwards (single-token decode) that would have been one fused command buffer but took the per-layer adapter-aware route instead (proof hook).</summary>
    internal long LoraFusedDecodeBypasses { get; private set; }

    /// <summary>Delta dispatches recorded, token-level sites and expert sites (proof hooks: the hooks ran).</summary>
    internal long LoraSiteDispatches { get; private set; }
    internal long LoraExpertDispatches { get; private set; }

    /// <summary>qwen4exp single-token MoE layers that would have taken the fused decode chain but took the adapter-aware indexed chain (proof hook, #2161).</summary>
    internal long LoraSingleTokenMoeBypasses { get; private set; }

    private LoraDeltaGemvFusedF32Kernel LoraKernel(VulkanLoraAdapter.FactorFormat f)
    {
        int i = f == VulkanLoraAdapter.FactorFormat.F32 ? 0 : (int)f + 1;
        bool tmp16 = Bf16TmpUsable(f);
        if (tmp16) i += 3;
        return _loraKernels[i] ??= LoraDeltaGemvFusedF32Kernel.TryCreate(_device, _kernels.SpvDir, (int)f, tmp16)
            ?? throw new NotSupportedException($"Vulkan LoRA ({f} factors) needs the lora_delta_* shaders, which are missing from this build.");
    }

    /// <summary>Descriptor sets cached by the LoRA delta kernels (test seam: an adapter switch must leave only the new adapter's).</summary>
    internal int LoraCachedSets => _loraKernels.Sum(k => k?.CachedSets ?? 0) + (_moeLoraPacked?.CachedSets ?? 0);

    /// <summary>Adapter uploads this model holds (test seam, #2143: a released adapter's go at the next forward or drain).</summary>
    internal int LoraCachedUploads => _loraCache?.Count ?? 0;

    /// <summary>Times the delta kernels' caches were reset because a different adapter became active (test seam).</summary>
    internal int LoraCacheSwitchResets { get; private set; }

    private void InvalidateLoraCaches()
    {
        foreach (var k in _loraKernels) k?.InvalidateDescriptorCache();
        _moeLoraPacked?.InvalidateDescriptorCache();
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardAdapter(tokenIds, positions, deviceId, kvCache, gdnState: null, adapter, mtpState: null);

    /// <summary>
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IGdnState?, IMtpState?)"/> with an optional runtime LoRA adapter (#2121); a null adapter is the base path.
    /// The adapter is admitted whole before any device work, uploaded once (cached per adapter), and consulted for this call only.
    /// </summary>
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
        // A freed buffer handle can be recycled by the next allocation: no descriptor set may still name one (as when the cache grows).
        if (dropped) { _kernels.InvalidateAll(); _iqF16Prefill?.InvalidateDescriptorCache(); InvalidateLoraCaches(); _loraCachesFor = null; }
    }

    internal ITensor ForwardAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, IGdnState? gdnState,
        ILoraAdapter? adapter, IMtpState? mtpState)
    {
        if (_loraReleased is { IsEmpty: false }) DrainReleasedLora();
        if (adapter is null) return Forward(tokenIds, positions, deviceId, kvCache, gdnState, mtpState);
        RequireAdapterAcceptable(adapter);
        // #2131: a zero scale makes every delta zero, but dispatching it still turns -0 into +0 and bypasses the fused routes; the base forward is the bit-identical answer.
        if (ZeroScaleRunsBase && LoraScale.IsZero(adapter)) return Forward(tokenIds, positions, deviceId, kvCache, gdnState, mtpState);
        if (tokenIds.Length == 0) throw new ArgumentException("tokenIds must be non-empty.", nameof(tokenIds));

        // #2291: with an MTP state the adapter-applied trunk runs and the hidden rows are captured; the head's absorb (the base head) runs outside the adapter scope.
        LoraBegin(adapter, tokenIds.Length);
        try { return Forward(tokenIds, positions, deviceId, kvCache, gdnState, mtpState); }
        finally { LoraEnd(); }
    }

    /// <summary>
    /// Stages <paramref name="adapter"/> on the device (cached per adapter), sizes the stage-1 scratch for <paramref name="rows"/> rows and makes it the adapter every delta hook of the
    /// next recordings applies, until <see cref="LoraEnd"/>. The caller has admitted the adapter whole (<see cref="RequireAdapterAcceptable"/> or <see cref="Q4RequireLoraDeviceFit"/>). Shared by
    /// <see cref="ForwardAdapter"/> and the qwen4exp host (#2161), which drives this model's layer recorders from its own forward.
    /// </summary>
    /// <param name="adapter">The admitted adapter.</param>
    /// <param name="rows">Rows of the forward the stage-1 scratch is sized for.</param>
    /// <param name="contract">The calling host's uploader site contract (#2215): this model's own <see cref="LoraSiteContract"/>, or the qwen4exp host's (null = this model's).</param>
    internal void LoraBegin(ILoraAdapter adapter, int rows, VulkanLoraAdapter.SiteContract? contract = null)
    {
        var vk = PrepareLoraAdapter(adapter, rows, contract ?? LoraSiteContract);
        _currentLora = vk;
        _currentLoraSource = adapter;
    }

    /// <summary>Ends the adapter scope opened by <see cref="LoraBegin"/>: the following recordings are the base model's.</summary>
    internal void LoraEnd() { _currentLora = null; _currentLoraSource = null; }

    /// <summary>The device factors of the adapter scope opened by <see cref="LoraBegin"/> (null outside one): read by a host whose model-level sites are recorded after it ended the scope (#2333).</summary>
    internal VulkanLoraAdapter? CurrentVkLora => _currentLora;

    /// <summary>
    /// Uploads (cached per adapter) the factors of <paramref name="adapter"/>, creates the delta kernel for their format, sizes the shared stage-1 tmp for <paramref name="rows"/> rows,
    /// and drops every descriptor cache that could hold a stale set (a recycled buffer handle, or a different adapter). Shared by this model's own forward and by the layer-less host
    /// users (<see cref="VulkanLfm2MoeTransformerModel"/>, #2167). Does not make the adapter active.
    /// </summary>
    /// <param name="adapter">The adapter to stage.</param>
    /// <param name="rows">Rows of the forward about to run (sizes the stage-1 tmp).</param>
    /// <param name="contract">The calling host's uploader site contract (#2215): this model's own <see cref="LoraSiteContract"/>, or the layer-less host user's.</param>
    internal VulkanLoraAdapter PrepareLoraAdapter(ILoraAdapter adapter, int rows, VulkanLoraAdapter.SiteContract contract)
    {
        _loraCache ??= new VulkanLoraAdapterCache(_device);
        long before = _loraCache.Epoch;   // an eviction + upload keeps Count but frees buffers: compare the epoch
        var vk = _loraCache.GetOrAdd(adapter, FactorFormatOverride ?? (_loraDefaultFormat ??= VulkanLoraAdapter.FormatFromEnvironment()), contract);
        _loraReleased?.Watch(adapter);   // #2143
        LoraKernel(vk.Format);
        if (vk.PackedGroupCount > 0) _moeLoraPacked ??= MoeIndexedLoraDeltaW16Kernel.Create(_device, _kernels.SpvDir);
        LastLoraDeviceBytes = vk.DeviceBytes;
        LastLoraAllocatedBytes = vk.DeviceAllocatedBytes;
        long neededBytes = (long)rows * Math.Max(vk.Rank, vk.MaxLayerSiteRank) * LoraTmpElemBytes(vk.Format);   // a site's own rank can exceed the adapter default (#2172)
        bool changed = _loraCache.Epoch != before;
        if (_loraTmp is null || _loraTmpBytes < neededBytes)
        {
            // Admitted and allocated before the old tmp is released: a refusal or a failed allocation leaves the old (smaller, still valid) tmp in place, never a disposed one.
            VulkanLoraAdmission.EnsureFits(_device, $"LoRA rank-{vk.Rank} stage-1 scratch for {rows} tokens", neededBytes);
            var grown = _device.AllocateDeviceLocal(neededBytes);
            _loraTmp?.Dispose();
            _loraTmp = grown;
            _loraTmpBytes = neededBytes;
            changed = true;
        }
        if (VulkanModelSiteLora.AnyActive(vk)) ModelSite.Prepare(vk, rows);   // #2333: the model sites' own F32 tmp, before anything is recorded
        bool switched = _loraCachesFor is not null && !ReferenceEquals(_loraCachesFor, adapter);
        if (changed) { _kernels.InvalidateAll(); _iqF16Prefill?.InvalidateDescriptorCache(); InvalidateLoraCaches(); }   // a recycled buffer handle must not bind a stale set
        // The delta kernels' descriptor-set caches hold 1024 sets each and never evict (an overflow throws MID-forward, after the recurrent state advanced). One adapter's sites fit (admission
        // checks it); the sets of a previous adapter are dead weight, so switching adapters starts from empty caches (~4 cached adapters used to overflow them).
        if (!ReferenceEquals(_loraCachesFor, adapter)) { InvalidateLoraCaches(); _loraCachesFor = adapter; }
        if (switched) LoraCacheSwitchResets++;
        return vk;
    }

    /// <summary>
    /// The site names this host's LoRA admission can accept (#2215; routed experts as <c>mlp.experts.0.*</c> samples of the <c>mlp.experts.{j}.*</c> pattern). Admission
    /// asserts every site it accepts is in this set (<see cref="IsVulkanLoraSiteName"/>), and the uploader stages every entry under <see cref="LoraSiteContract"/>, so a
    /// device-free test can check that each admitted site is staged, never skipped.
    /// </summary>
    internal static readonly string[] VulkanLoraSiteNames =
        ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj",
         Qwen3MoeHybridLora.SharedGateProj, Qwen3MoeHybridLora.SharedUpProj, Qwen3MoeHybridLora.SharedDownProj, Qwen3MoeHybridLora.RouterSite, Qwen3MoeHybridLora.SharedGateVectorSite,
         "mlp.experts.0.gate_proj", "mlp.experts.0.up_proj", "mlp.experts.0.down_proj"];

    /// <summary>True when <paramref name="proj"/> is a site this host admits: exactly <see cref="Qwen3MoeHybridLora.Classify"/> != None, which admission uses.</summary>
    internal static bool IsVulkanLoraSiteName(string proj) => Qwen3MoeHybridLora.Classify(proj) != Qwen3MoeHybridLora.SiteKind.None;

    /// <summary>This host's uploader contract (#2215): routed experts packed per (layer, projection), every other admitted site staged; nothing is applied elsewhere.</summary>
    internal static readonly VulkanLoraAdapter.SiteContract LoraSiteContract = new(nameof(VulkanQwen3MoeHybridTransformerModel), PackExperts: true, ModelSiteDora: true);

    /// <inheritdoc/>
    /// <remarks>
    /// Whole-adapter admission before any device work: every entry must be a site this model applies (<see cref="Qwen3MoeHybridLora.RequireKnownSites"/>, stateless), on a layer of the
    /// right kind, with the base projection's shape (Edge0 experts at the latent width) and any rank; an Edge0 layer's router / shared sites are refused (#2162).
    /// Cached per adapter instance.
    /// </remarks>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (ReferenceEquals(adapter, _loraValidated)) return;
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(VulkanQwen3MoeHybridTransformerModel), Config.VocabSize, Config.HiddenSize, VulkanModelSiteSupport.BothDora);   // #2333
        DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, nameof(VulkanQwen3MoeHybridTransformerModel), VulkanModelSiteSupport.BothDora);   // #2171
        Qwen3MoeHybridLora.RequireKnownSites(adapter, nameof(VulkanQwen3MoeHybridTransformerModel), modelSitesApplied: true);
        RequireDeviceFit(adapter, "Qwen3.5 MoE hybrid", _residentMoeBundles, FactorFormatOverride ?? (_loraDefaultFormat ??= VulkanLoraAdapter.FormatFromEnvironment()), _device);
        var moe = Config.Moe!;
        Qwen3MoeHybridLora.RequireFit(adapter, nameof(VulkanQwen3MoeHybridTransformerModel), Config.NumLayers, Config.HiddenSize,
            layer => moe.IsMoeLayer(layer) ? (moe.NumExperts, moe.MoeIntermediateSize) : (0, 0),
            NonExpertSiteShape,
            expertWidth: layer => (uint)layer < (uint)_residentMoeBundles.Length && _residentMoeBundles[layer]?.Edge0 is { } e0 ? e0.Latent : Config.HiddenSize,   // Edge0 experts run at the latent width (#2162)
            modelSitesApplied: true);
        _loraValidated = adapter;
    }

    /// <summary>
    /// The device half of admission (descriptor-set budget, expert layout; any rank), shared with the qwen4exp host (#2161), whose site names and shapes its own
    /// <c>Qwen4ExpLoraContext.RequireAcceptable</c> has already checked: <paramref name="bundles"/> are that host's routed-expert layers.
    /// </summary>
    internal void Q4RequireLoraDeviceFit(ILoraAdapter adapter, string host, IReadOnlyList<VulkanQwen3MoeMoeUpload.LayerBundle?> bundles)
        => RequireDeviceFit(adapter, host, bundles, FactorFormatOverride ?? (_loraDefaultFormat ??= VulkanLoraAdapter.FormatFromEnvironment()), _device);

    private static void RequireDeviceFit(ILoraAdapter adapter, string host, IReadOnlyList<VulkanQwen3MoeMoeUpload.LayerBundle?> bundles, VulkanLoraAdapter.FactorFormat format, VulkanDevice device)
    {
        // Descriptor-set budget: every token-level site takes one set in each of the two delta stages' caches, every (layer, projection) expert group one in the packed kernel's; each cache holds
        // DescriptorSetCache.Capacity sets. Refuse here what could not fit, instead of throwing mid-forward after the recurrent state advanced.
        int tokenSites = 0;
        foreach (var (_, proj, _, _) in adapter.EnumerateWeights()!)
            if (!Qwen3MoeHybridLora.TryParseExpertSite(proj, out _, out _)) tokenSites++;
        // One set per packed expert BUFFER: one per (layer, projection) unless a group exceeds maxStorageBufferRange (#2143).
        int expertBuffers = VulkanLoraAdapter.CountPackedBuffers(adapter, format, VulkanLoraAdapter.PackedRange(device));
        if (tokenSites > DescriptorSetCache.Capacity || expertBuffers > DescriptorSetCache.Capacity)
            throw new LoraNotSupportedException($"LoRA '{adapter.Name}': {tokenSites} token-level sites and {expertBuffers} packed expert buffers exceed the {DescriptorSetCache.Capacity} descriptor sets one Vulkan delta kernel can hold; the adapter is refused rather than failing mid-forward.");
        // Tiered layers (#2162) apply the packed expert delta from a copy of the expert ids; Edge0 latent-MoE layers apply the expert delta at the latent width, the router before the top-k and the
        // shared expert / shared-expert gate through the ordinary shared-expert hooks (#2260): nothing on the trunk is refused here.
    }

    /// <summary>True while the active adapter targets a MoE site (routed experts, shared expert, router, shared-expert gate) of <paramref name="layer"/> (the Edge0 record's safety net).</summary>
    private bool LoraTargetsMoeSiteOf(int layer, bool includeExperts = true)
    {
        if (_currentLoraSource?.EnumerateWeights() is not { } entries) return _currentLora is not null;   // cannot enumerate: assume it does (refuse, never drop)
        foreach (var (l, proj, _, _) in entries)
            if (l == layer && Qwen4ExpLoraSites.IsMoeSite(proj) && (includeExperts || !Qwen3MoeHybridLora.TryParseExpertSite(proj, out _, out _))) return true;
        return false;
    }

    /// <summary>Base-projection (input, output) dims of a non-expert LoRA site, or null when the layer has no such projection (the CPU / CUDA models' twin).</summary>
    private (int In, int Out)? NonExpertSiteShape(int layer, string proj)
    {
        var siteKind = Qwen3MoeHybridLora.Classify(proj);
        if (siteKind == Qwen3MoeHybridLora.SiteKind.Router) return _cpuLayers[layer].Moe.NumExperts > 0 ? (Config.HiddenSize, _cpuLayers[layer].Moe.NumExperts) : null;   // #2131
        if (siteKind == Qwen3MoeHybridLora.SiteKind.SharedGateVector)
            return _cpuLayers[layer].Moe is { HasSharedExpert: true, SharedExpertGate.Length: > 0 } ? (Config.HiddenSize, 1) : null;   // #2131
        if (siteKind == Qwen3MoeHybridLora.SiteKind.Shared)
        {
            var m = _cpuLayers[layer].Moe;
            if (!m.HasSharedExpert || m.NumSharedExperts != 1) return null;
            int sI = m.SharedIntermediateSize;
            return proj == Qwen3MoeHybridLora.SharedDownProj ? (sI, Config.HiddenSize) : (Config.HiddenSize, sI);
        }
        ref readonly var lb = ref _weights.Layers[layer];
        if (lb.Gdn is { } g)
            return proj switch
            {
                "in_proj_qkv" => (g.QkvInputDim, g.QkvOutputDim),
                "in_proj_z" => (g.GateInputDim, g.GateOutputDim),
                "in_proj_a" => (g.AlphaInputDim, g.AlphaOutputDim),
                "in_proj_b" => (g.BetaInputDim, g.BetaOutputDim),
                "out_proj" => (g.OutInputDim, g.OutOutputDim),
                _ => null,
            };
        if (lb.Attention is { } a)
            return proj switch
            {
                "q_proj" => (a.QInputDim, a.QOutputDim),
                "k_proj" => (a.KInputDim, a.KOutputDim),
                "v_proj" => (a.VInputDim, a.VOutputDim),
                "o_proj" => (a.OInputDim, a.OOutputDim),
                _ => null,
            };
        return null;
    }

    /// <summary>
    /// Records the delta of a token-level site (<paramref name="proj"/>: GDN, attention or shared expert) at <paramref name="layer"/> into <paramref name="y"/> (the base projection
    /// output) when the active adapter targets it. A leading barrier orders it after the base projection's write of <paramref name="y"/>; a trailing one orders the shared tmp scratch and
    /// the RMW of <paramref name="y"/> before the next dispatch.
    /// </summary>
    private void ApplyLoraVk(nint cmdBuf, int layer, string proj, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int seqLen, int inputDim, int outputDim)
    {
        if (_currentLora is not { } lora) return;
        if (LoraMut == LoraMutantVk.SkipRouter && proj == "mlp.gate") return;
        var kind = Qwen3MoeHybridLora.Classify(proj);
        if (LoraMut == LoraMutantVk.SkipNonExpert || (LoraMut == LoraMutantVk.SkipShared && kind == Qwen3MoeHybridLora.SiteKind.Shared)) return;
        if (LoraMut == LoraMutantVk.SkipRouting && kind is Qwen3MoeHybridLora.SiteKind.Router or Qwen3MoeHybridLora.SiteKind.SharedGateVector) return;
        layer = LoraLayerOf(layer);
        if (LoraMut switch
            {
                LoraMutantVk.SkipSharedGateVector => proj == Qwen3MoeHybridLora.SharedGateVectorSite,
                LoraMutantVk.SkipHcDown => proj.EndsWith(".input_mix_weight_down", StringComparison.Ordinal),
                LoraMutantVk.SkipHcUp => proj.EndsWith(".input_mix_weight_up", StringComparison.Ordinal),
                LoraMutantVk.SkipHcInject => proj.EndsWith(".block_inject_weight", StringComparison.Ordinal),
                LoraMutantVk.SkipHeadMixer => proj.StartsWith(Qwen4ExpLoraSites.HeadHc, StringComparison.Ordinal),
                LoraMutantVk.SkipAttnHc => proj.StartsWith(Qwen4ExpLoraSites.AttnHc, StringComparison.Ordinal),
                LoraMutantVk.SkipMlpHc => proj.StartsWith(Qwen4ExpLoraSites.MlpHc, StringComparison.Ordinal),
                _ => false,
            }) return;
        if (lora.Get(layer, proj) is not { } w) return;
        if (w.InputDim != inputDim || w.OutputDim != outputDim)
            throw new InvalidOperationException($"LoRA layer {layer} '{proj}' is {w.InputDim}x{w.OutputDim}; the base projection is {inputDim}x{outputDim}.");
        var kernel = LoraKernel(lora.Format);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        kernel.Record(cmdBuf, x, w.B, w.A, y, _loraTmp!, seqLen: seqLen, inputDim: inputDim, outputDim: outputDim, rank: w.Rank);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (LoraMut == LoraMutantVk.ApplyTwice)
        {
            kernel.Record(cmdBuf, x, w.B, w.A, y, _loraTmp!, seqLen: seqLen, inputDim: inputDim, outputDim: outputDim, rank: w.Rank);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }
        LoraSiteDispatches++;
    }

    /// <summary>
    /// Records the delta of every routed expert <c>mlp.experts.{e}.{kind}</c> the adapter targets at <paramref name="layer"/> into the expanded rows <paramref name="y"/> (ONE
    /// packed dispatch for all of them: the shader picks each row's expert; rows routed to other experts are untouched). <paramref name="x"/> is the F32 input of those rows (the broadcast activation for gate / up,
    /// the SwiGLU output for down).
    /// </summary>
    private void ApplyExpertLoraVk(nint cmdBuf, int layer, string kind, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int rows, int inputDim, int outputDim)
    {
        if (_currentLora is not { } lora || LoraMut == LoraMutantVk.SkipExperts || (LoraMut == LoraMutantVk.SkipExpertDown && kind == "down_proj")) return;
        if (LoraMut == LoraMutantVk.WrongLayerStride4) layer = (layer + 4) % Config.NumLayers;
        if (LoraMut == LoraMutantVk.SwapGateUp) kind = kind switch { "gate_proj" => "up_proj", "up_proj" => "gate_proj", _ => kind };
        if (lora.GetExperts(layer, kind) is not { } chunks) return;
        // ONE dispatch for every adapted expert of this (layer, projection): the shader picks the expert per row from the routing indices. A group larger than maxStorageBufferRange is
        // split into several buffers (#2143), each slot table naming only its own experts, so every row is still touched by exactly one dispatch.
        foreach (var pe in chunks)
        {
            if (pe.InputDim != inputDim || pe.OutputDim != outputDim)
                throw new InvalidOperationException($"LoRA layer {layer} expert '{kind}' is {pe.InputDim}x{pe.OutputDim}; the expert projection is {inputDim}x{outputDim}.");
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            _moeLoraPacked!.Record(cmdBuf, x, LoraIdsOverride ?? _state.MoeTopkIndices, pe.SlotOf, pe.B, pe.A, y, rows: rows, inputDim: inputDim, outputDim: outputDim, rank: pe.Rank, numExperts: pe.NumExperts,
                fmt: lora.Format == VulkanLoraAdapter.FactorFormat.F32 ? 2 : (int)lora.Format);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            LoraExpertDispatches++;
        }
    }

    /// <summary>
    /// The route decisions an active adapter forces, as pure predicates so a test can pin each one without a quantized-bank fixture (the grouped coopmat experts, the overlapped shared chain and the
    /// fused single-token MoE layer only exist on resident K-quant / Q8_0 banks): every one must say "not this route" while an adapter is active, because none of them has a delta hook.
    /// </summary>
    internal static class LoraRoutes
    {
        /// <summary>The expert-grouped coopmat prefill path: enough tokens, and no adapter (it has no per-expert delta hook).</summary>
        internal static bool GroupedExperts(int seqLen, int groupedMinTokens, bool adapterBypass) => seqLen >= groupedMinTokens && !adapterBypass;

        /// <summary>The shared-expert chain that rides the routed chain's barrier epochs: not with an adapter (the shared deltas need the serial chain).</summary>
        internal static bool OverlappedShared(bool adapterBypass) => !adapterBypass;

        /// <summary>The fused single-token MoE layer and the single-command-buffer decode: not with an adapter.</summary>
        internal static bool FusedSingleToken(bool adapterBypass) => !adapterBypass;
    }

    /// <summary>True while an adapter is active and this route must take the adapter-aware path (false under the <see cref="LoraMutantVk.FusedPathDrop"/> mutant, which models a fused path that forgets it).</summary>
    private bool LoraBypassesFusedRoutes => _currentLora is not null && LoraMut != LoraMutantVk.FusedPathDrop;

    /// <summary>
    /// Admits the uploads (and the largest stage-1 scratch) a batch still needs before any of its requests runs (#2131 review). <paramref name="contract"/> is the uploader
    /// contract the batch's forwards will pass to <see cref="PrepareLoraAdapter"/>: this model's own, or the layer-less host user's (<see cref="VulkanLfm2MoeTransformerModel"/>).
    /// </summary>
    internal void AdmitBatchLoraUploads(IReadOnlyList<SequenceForwardRequest> requests, VulkanLoraAdapter.SiteContract? contract = null)
    {
        var fmt = FactorFormatOverride ?? (_loraDefaultFormat ??= VulkanLoraAdapter.FormatFromEnvironment());
        long tmp = 0;
        foreach (var r in requests)
            if (r.Adapter is { } a && !LoraScale.IsZero(a)) tmp = Math.Max(tmp, (long)r.TokenIds.Length * a.Rank * LoraTmpElemBytes(fmt));
        VulkanLoraAdmission.AdmitBatch(_device, _loraCache, requests.Select(r => r.Adapter), fmt, contract ?? LoraSiteContract, scratchBytes: Math.Max(0, tmp - _loraTmpBytes));
    }

    private VulkanModelSiteLora? _modelSite;

    /// <summary>The embedding / LM-head LoRA helper (#2333), created on first use.</summary>
    internal VulkanModelSiteLora ModelSite => _modelSite ??= new VulkanModelSiteLora(_device, _kernels.SpvDir)
    {
        // DoRA's g is computed from the host-readable base tables (#2333 phase 2); a tied head reads the embedding table (the loader gives the head that pointer).
        TableProvider = embedding => embedding ? _weights.SiteEmbedTable : _weights.SiteHeadTable,
    };

    /// <summary>Test seam: the model-site mutant of this host's helper.</summary>
    internal ModelSiteLoraMutant ModelSiteMutant { get => ModelSite.Mutant; set => ModelSite.Mutant = value; }

    /// <summary>Embedding / head delta chains recorded (proof hooks).</summary>
    internal (long Embedding, long Head) ModelSiteApplied => (_modelSite?.AppliedEmbedding ?? 0, _modelSite?.AppliedHead ?? 0);

    // #2162: tiered layers rewrite MoeTopkIndices with slot numbers after the top-k; the adapter's expert-to-slot table is keyed by EXPERT id, so a tiered layer copies the ids into
    // this (topK-int) buffer first and the packed delta reads it. Null outside a tiered layer.
    private VulkanDevice.Buffer? _loraExpertIds;
    private int _loraExpertIdsCount;
    private VulkanDevice.Buffer? _loraIdsOverride;
    private VulkanDevice.Buffer? LoraIdsOverride => LoraMut == LoraMutantVk.TierSlotIds ? null : _loraIdsOverride;

    private VulkanDevice.Buffer LoraExpertIds(int count)
    {
        if (_loraExpertIds is null || _loraExpertIdsCount < count)
        {
            _loraExpertIds?.Dispose();
            _loraExpertIds = _device.AllocateDeviceLocal((long)count * sizeof(int));
            _loraExpertIdsCount = count;
            _moeLoraPacked?.InvalidateDescriptorCache();   // a recycled handle must not bind a stale set
        }
        return _loraExpertIds;
    }

    private void DisposeLora()
    {
        _modelSite?.Dispose();
        _loraExpertIds?.Dispose();
        foreach (var k in _loraKernels) k?.Dispose();
        _moeLoraPacked?.Dispose();
        _loraTmp?.Dispose();
        _loraCache?.Dispose();
    }
}
