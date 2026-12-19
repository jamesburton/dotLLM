using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// Runtime LoRA for the Vulkan Mamba-3 host (#2164, epic #2143), matching the CPU <see cref="Mamba3TransformerModel"/> (site contract <see cref="Mamba3Lora"/>): the delta
/// <c>y += (x B) A</c> (scale <c>alpha / rank</c> pre-folded into <c>B</c> at upload) runs as the fused two-dispatch LoRA-delta kernel in the same command buffer right after
/// the <c>in_proj</c> matmul (before the host split / scan) and right after the <c>out_proj</c> matmul. The base in_proj / out_proj stay packed in whatever format they are
/// resident in (no merge, no expansion). F16 factors by default (<c>DOTLLM_VK_LORA_FACTORS</c>), BF16 stage-1 tmp by default (#2142; <c>DOTLLM_LORA_TMP=f32</c> opts out); any
/// rank (#2140: the delta kernels loop over the rank, no cap). A scale of 0 uploads <c>B = 0</c>. Uploads go through the shared LRU cache, which admits them against free device
/// memory and evicts least-recently-used uploads of other adapters (#2140); the descriptor caches are reset when its <c>Epoch</c> moves.
/// <para>
/// <b>Recurrent state.</b> A state advanced under an adapter is conditioned on it. Every <see cref="VulkanMamba3State"/> (the model-owned one included) is bound to the adapter, or the base
/// model, that first advanced it (<see cref="RecurrentAdapterBinding"/>); a forward that would continue it under a different adapter (or none) is refused until the state is reset
/// (<see cref="ResetSequenceState"/>, or a position-0 uncached forward). The engine also files no recurrent prefix checkpoint for an adapter request.
/// </para>
/// </summary>
public sealed partial class VulkanMamba3TransformerModel
{
    /// <summary>The largest rank over the adapter's entries (layer and model sites): sizes the stage-1 tmp of a batched admission (#2333).</summary>
    private static int MaxSiteRank(ILoraAdapter a)
    {
        int r = a.Rank;
        if (a.EnumerateWeights() is { } e) foreach (var (_, _, _, w) in e) r = Math.Max(r, a.RankFor(in w));
        return r;
    }

    private string? _spvDir;
    private VulkanLoraAdapter.FactorFormat? _loraDefaultFormat;
    private VulkanLoraAdapterCache? _loraCache;
    private VulkanLoraAdapter? _currentLora;
    private ILoraAdapter? _activeAdapter;            // the adapter of the forward in flight (bound to the recurrent state that it advances)
    private readonly LoraDeltaGemvFusedF32Kernel?[] _loraKernels = new LoraDeltaGemvFusedF32Kernel?[6];
    private VulkanDevice.Buffer? _loraTmp;
    private long _loraTmpBytes;
    private ILoraAdapter? _loraValidated;
    private HashSet<(int Layer, string Proj)>? _zeroScaleSites;   // sites whose own scale is 0 under the active adapter: they keep the base projection (#2207)
    private ILoraAdapter? _zeroScaleSitesFor;
    private ILoraAdapter? _loraCachesFor;
    private static bool? s_loraTmpBf16Env;

    /// <summary>Test seam (mutants): the deliberate defect to apply (default none).</summary>
    internal enum LoraMutantVk { None, SkipIn, SkipOut, WrongLayer, ApplyTwice }

    internal LoraMutantVk LoraMut { get; set; }

    /// <summary>Test seam: the factor storage format for the next adapter upload (null = <c>DOTLLM_VK_LORA_FACTORS</c>, F16 by default).</summary>
    internal VulkanLoraAdapter.FactorFormat? FactorFormatOverride { get; set; }

    /// <summary>Test seam: store the stage-1 tmp as BF16 (true) or F32 (false); null follows <c>DOTLLM_LORA_TMP</c>.</summary>
    internal bool? LoraTmpBf16Override { get; set; }

    /// <summary>Device bytes of the factors of the adapter last used (test / reporting seam).</summary>
    internal long LastLoraDeviceBytes { get; private set; }

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    private bool LoraTmpBf16 => LoraTmpBf16Override ?? (s_loraTmpBf16Env ??= VulkanQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));

    private bool Bf16TmpUsable(VulkanLoraAdapter.FactorFormat f) => LoraTmpBf16 && f != VulkanLoraAdapter.FactorFormat.F32 && _device.NumericFeatures.StorageBuffer16BitAccess;

    private LoraDeltaGemvFusedF32Kernel LoraKernel(VulkanLoraAdapter.FactorFormat f)
    {
        int i = f == VulkanLoraAdapter.FactorFormat.F32 ? 0 : (int)f + 1;
        bool tmp16 = Bf16TmpUsable(f);
        if (tmp16) i += 3;
        return _loraKernels[i] ??= LoraDeltaGemvFusedF32Kernel.TryCreate(_device, _spvDir ?? throw new InvalidOperationException("Vulkan Mamba-3 was built without a SPIR-V directory."), (int)f, tmp16)
            ?? throw new NotSupportedException($"Vulkan LoRA ({f} factors) needs the lora_delta_* shaders, which are missing from this build.");
    }

    /// <inheritdoc/>
    public void RequireAdapterAcceptable(ILoraAdapter adapter)
    {
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(VulkanMamba3TransformerModel), Config.VocabSize, Config.HiddenSize, VulkanModelSiteSupport.BothDora);   // #2344: a DoRA magnitude on a model site is refused by site name
        LoraDora.RequireNoLayerSiteDora(adapter, nameof(VulkanMamba3TransformerModel), VulkanModelSiteSupport.BothDora);   // DoRA is not additive: refused by name, first, before any field is read (#2171)
        if (ReferenceEquals(adapter, _loraValidated)) return;
        Mamba3Lora.Validate(adapter, nameof(VulkanMamba3TransformerModel), Config.NumLayers, proj =>
        {
            ref readonly var lw = ref _weights.Layers[0];
            return proj == "in_proj" ? (lw.InProjInputDim, lw.InProjOutputDim) : (lw.OutProjInputDim, lw.OutProjOutputDim);
        }, VulkanModelSiteSupport.BothDora, Config.VocabSize, Config.HiddenSize);
        _loraValidated = adapter;
    }

    /// <summary>LoRA-aware forward on the model-owned recurrent state (#2164).</summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, mambaState: null, adapter);

    /// <summary>Forward over an optional caller-owned recurrent state with an optional adapter, admitted whole before any state is touched.</summary>
    public ITensor ForwardWithAdapter(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, IMambaState? mambaState, ILoraAdapter? adapter)
    {
        if (adapter is null)
        {
            _activeAdapter = null;
            return Forward(tokenIds, positions, deviceId, kvCache, mambaState);
        }
        RequireAdapterAcceptable(adapter);
        // #2164 review: a zero scale makes every delta zero (and adding it would turn -0 into +0): the base forward is the bit-identical answer, with no upload.
        if (LoraScale.IsZero(adapter))
        {
            _activeAdapter = null;
            return Forward(tokenIds, positions, deviceId, kvCache, mambaState);
        }
        BindingTarget(kvCache, mambaState, positions)?.RequireCanBind(adapter, "This Mamba-3 recurrent state");   // a foreign-bound state is refused before any upload
        _loraCache ??= new VulkanLoraAdapterCache(_device);
        long before = _loraCache.Epoch;   // an eviction + upload keeps Count but frees buffers: compare the epoch (#2140)
        var vk = _loraCache.GetOrAdd(adapter, FactorFormatOverride ?? (_loraDefaultFormat ??= VulkanLoraAdapter.FormatFromEnvironment()), LoraSiteContract);
        RequireEverySiteUploaded(adapter, vk);
        LoraKernel(vk.Format);
        LastLoraDeviceBytes = vk.DeviceBytes;
        bool changed = _loraCache.Epoch != before;
        long neededBytes = (long)tokenIds.Length * Math.Max(vk.Rank, vk.MaxLayerSiteRank) * (Bf16TmpUsable(vk.Format) ? sizeof(ushort) : sizeof(float));
        if (_loraTmp is null || _loraTmpBytes < neededBytes)
        {
            // Admitted and allocated before the old tmp is released (#2140): a refusal or a failed allocation leaves the old, still valid tmp in place.
            VulkanLoraAdmission.EnsureFits(_device, $"LoRA rank-{vk.Rank} stage-1 scratch for {tokenIds.Length} tokens", neededBytes);
            var grown = _device.AllocateDeviceLocal(neededBytes);
            _loraTmp?.Dispose();
            _loraTmp = grown;
            _loraTmpBytes = neededBytes;
            changed = true;
        }
        if (VulkanModelSiteLora.AnyActive(vk)) ModelSite.Prepare(vk, tokenIds.Length);   // #2344: the model sites' own F32 tmp, before anything is recorded
        if (changed) { InvalidateKernelCaches(); foreach (var k in _loraKernels) k?.InvalidateDescriptorCache(); _loraCachesFor = null; }   // a recycled buffer handle must not bind a stale set
        if (!ReferenceEquals(_loraCachesFor, adapter)) { foreach (var k in _loraKernels) k?.InvalidateDescriptorCache(); _loraCachesFor = adapter; }
        if (!ReferenceEquals(_zeroScaleSitesFor, adapter))
        {
            _zeroScaleSites = null;
            foreach (var (layer, proj, _, sw) in adapter.EnumerateWeights()!)
                if (adapter.ScaleFor(in sw) == 0f) (_zeroScaleSites ??= []).Add((layer, proj));
            _zeroScaleSitesFor = adapter;
        }
        _currentLora = vk;
        _activeAdapter = adapter;
        try { return Forward(tokenIds, positions, deviceId, kvCache, mambaState); }
        finally { _currentLora = null; _activeAdapter = null; }
    }

    /// <summary>
    /// The binding the forward will bind: a caller-owned <see cref="VulkanMamba3State"/>, or the model-owned state. It is null when the forward resets the model-owned state
    /// first (an uncached position-0 forward starts a new sequence), and for a state of the wrong type (the forward refuses that itself).
    /// </summary>
    private RecurrentAdapterBinding? BindingTarget(IKvCache? kvCache, IMambaState? mambaState, ReadOnlySpan<int> positions)
        => mambaState is VulkanMamba3State vk ? vk.AdapterBinding
            : mambaState is null && !(kvCache is null && positions.Length > 0 && positions[0] == 0) ? _recurrent.AdapterBinding
            : null;

    /// <summary>
    /// Whole-batch admission (#2164 review), before ANY request runs:
    /// <list type="bullet">
    /// <item>every adapter is admitted;</item>
    /// <item>every state is a <see cref="VulkanMamba3State"/>;</item>
    /// <item>every state can be bound to its request's effective adapter (a zero-scale adapter runs the base forward);</item>
    /// <item>every upload the batch still needs, plus the largest stage-1 scratch growth, fits in device memory, counting LRU eviction of other adapters' uploads (#2140).</item>
    /// </list>
    /// A refusal leaves every state untouched and runs no request.
    /// </summary>
    internal void AdmitBatch(IReadOnlyList<SequenceForwardRequest> requests)
    {
        bool anyAdapter = false;
        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            if (r.MambaState is not null and not VulkanMamba3State)
                throw new ArgumentException($"VulkanMamba3TransformerModel requires a VulkanMamba3State; request[{i}] has {r.MambaState.GetType().Name}.", nameof(requests));
            if (r.Adapter is { } a) { RequireAdapterAcceptable(a); anyAdapter = true; }
        }
        static ILoraAdapter? Effective(ILoraAdapter? a) => a is not null && !LoraScale.IsZero(a) ? a : null;
        RecurrentAdapterBinding.RequireBatch(requests.Select((r, i) => (BindingTarget(r.KvCache, r.MambaState, r.Positions.Span), Effective(r.Adapter), $"request[{i}]'s Mamba-3 recurrent state")));
        if (!anyAdapter) return;
        var fmt = FactorFormatOverride ?? (_loraDefaultFormat ??= VulkanLoraAdapter.FormatFromEnvironment());
        long tmp = 0;
        foreach (var r in requests)
            if (Effective(r.Adapter) is { } a) tmp = Math.Max(tmp, (long)r.TokenIds.Length * MaxSiteRank(a) * (Bf16TmpUsable(fmt) ? sizeof(ushort) : sizeof(float)));
        VulkanLoraAdmission.AdmitBatch(_device, _loraCache, requests.Select(r => r.Adapter), fmt, LoraSiteContract, scratchBytes: Math.Max(0, tmp - _loraTmpBytes));
    }

    /// <summary>The site names this host's admission accepts (#2215 contract; <see cref="Mamba3Lora.IsSite"/>).</summary>
    internal static readonly string[] VulkanLoraSiteNames = ["in_proj", "out_proj"];

    /// <summary>True when <paramref name="proj"/> is a Mamba-3 LoRA site (what admission accepts).</summary>
    internal static bool IsVulkanLoraSiteName(string proj) => Mamba3Lora.IsSite(proj);

    /// <summary>This host's uploader contract (#2215): every admitted site is staged as its own pair; nothing is packed or applied elsewhere.</summary>
    internal static readonly VulkanLoraAdapter.SiteContract LoraSiteContract = new(nameof(VulkanMamba3TransformerModel), ModelSiteDora: true);

    /// <summary>
    /// Defence in depth over the #2215 uploader contract: every admitted site must have staged device factors before the forward records anything, so a site the
    /// uploader did not stage (the first Vulkan run of #2164 lost every <c>in_proj</c> delta to the old name allow-list) is refused, never dropped. Refuses before any
    /// state is touched.
    /// </summary>
    private static void RequireEverySiteUploaded(ILoraAdapter adapter, VulkanLoraAdapter vk)
    {
        foreach (var (layer, proj, _, _) in adapter.EnumerateWeights()!)
            if (vk.Get(layer, proj) is null)
                throw new LoraNotSupportedException($"LoRA '{adapter.Name}' layer {layer} '{proj}': the Vulkan uploader staged no factors for this site; refusing rather than silently dropping it.");
    }

    /// <summary>Records the delta of <paramref name="proj"/> at <paramref name="layer"/> into <paramref name="y"/> (the base projection output) when the active adapter targets it.</summary>
    private void ApplyLoraVk(nint cmdBuf, int layer, string proj, VulkanDevice.Buffer x, VulkanDevice.Buffer y, int seqLen, int inputDim, int outputDim)
    {
        if (_currentLora is null) return;
        if (LoraMut == LoraMutantVk.SkipIn && proj == "in_proj") return;
        if (LoraMut == LoraMutantVk.SkipOut && proj == "out_proj") return;
        int key = LoraMut == LoraMutantVk.WrongLayer ? (layer + 1) % Config.NumLayers : layer;
        if (_currentLora.Get(key, proj) is not { } w) return;
        if (_zeroScaleSites is { } zero && zero.Contains((key, proj))) return;   // this site's own scale is 0: the base projection stands, bit for bit
        if (w.InputDim != inputDim || w.OutputDim != outputDim)
            throw new InvalidOperationException($"LoRA layer {key} '{proj}' is {w.InputDim}x{w.OutputDim}; the base projection is {inputDim}x{outputDim}.");
        var kernel = LoraKernel(_currentLora.Format);
        int passes = LoraMut == LoraMutantVk.ApplyTwice ? 2 : 1;
        for (int p = 0; p < passes; p++)
        {
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            kernel.Record(cmdBuf, x, w.B, w.A, y, _loraTmp!, seqLen: seqLen, inputDim: inputDim, outputDim: outputDim, rank: w.Rank);
        }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
    }

    private VulkanModelSiteLora? _modelSite;

    /// <summary>The embedding / LM-head LoRA helper (#2344), created on first use.</summary>
    private VulkanModelSiteLora ModelSite => _modelSite ??= new VulkanModelSiteLora(_device, _spvDir ?? throw new InvalidOperationException("Vulkan Mamba-3 was built without a SPIR-V directory."))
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
