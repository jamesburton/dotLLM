using System.Diagnostics;
using DotLLM.Core.Lora;
using DotLLM.Core.Diagnostics;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using Architecture = DotLLM.Core.Configuration.Architecture;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Architectures.DFlash;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan.Interop;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// End-to-end Vulkan forward pass for the Qwen3HybridDense architecture
/// (GGUF <c>qwen35</c> — Gated DeltaNet recurrence interleaved with full GQA
/// attention, plus a <b>dense</b> SwiGLU FFN on every layer). Mirrors the verified
/// CPU reference in <see cref="Qwen3HybridDenseTransformerModel"/> step-for-step
/// at the command-buffer level.
/// </summary>
/// <remarks>
/// <para>
/// <b>Relationship to the MoE hybrid.</b> This is the sibling of
/// <see cref="VulkanQwen3MoeHybridTransformerModel"/>; the CPU weight record says
/// the two differ only in the FFN sublayer (<see cref="Qwen3HybridDenseLayerWeights"/>:
/// "the only structural difference from the MoE hybrid is the FFN sublayer").
/// The token-mixing recording (<c>RecordGdnLayer</c> / <c>RecordFullAttnLayer</c>)
/// is therefore the same graph, and the same
/// <see cref="VulkanQwen3MoeHybridKernels"/> bundle and
/// <see cref="VulkanNemotronHKvCache"/> / <see cref="VulkanGdnStateCache"/> serve
/// both. The MoE-only kernels in that bundle are created but never dispatched here
/// — a handful of unused pipelines, which is cheaper than forking the bundle.
/// </para>
/// <para>
/// <b>Submission boundaries.</b> <b>One</b> submission per layer, unlike the MoE
/// hybrid's two. The MoE host needs a mid-layer submit because routed experts
/// require a host dequant + upload between token mixing and the FFN; a dense FFN
/// is fully device-resident, so the whole layer records into one command buffer.
/// </para>
/// <para>
/// <b>MTP ("NextN").</b> Implemented (issue #435): a <c>qwen35</c> checkpoint carrying an MTP
/// block gets <see cref="SupportsMtp"/>, <see cref="CreateMtpState(int)"/> and
/// <see cref="ForwardMtp"/>, mirroring the CPU reference's <c>ForwardMtpCore</c> step for step,
/// so <c>MtpSpeculativeDecoder</c> drives this model with no backend-specific branch of its own.
/// </para>
/// </remarks>
public sealed partial class VulkanQwen3HybridDenseTransformerModel : IModel, IContextLimitable, IVulkanResidualModifierHost
{
    /// <summary>Applies a runtime LoRA adapter (#2108).</summary>
    public bool SupportsRuntimeLora => true;

    /// <inheritdoc/>
    public bool SupportsMtpWithAdapter => true;

    /// <inheritdoc/>
    /// <remarks>#2143: draft-model and prompt-lookup verify / replay carry the adapter; covered by <c>AdapterSpeculationCases</c> (identity under an adapter, drop-the-adapter arm).</remarks>
    public bool SupportsSpeculativeVerifyWithAdapter => true;

    private readonly VulkanDevice _device;
    internal VulkanDevice Device => _device;
    private readonly bool _ownsDevice;
    private readonly GgufFile? _gguf;

    // The CPU model retains the GGUF mmap that every device-resident weight was
    // uploaded from, plus the dequantised F32 norm arrays. Keeping it alive for
    // the lifetime of the Vulkan model is mandatory.
    private readonly Qwen3HybridDenseTransformerModel? _cpuModel;

    private readonly VulkanQwen3HybridDenseWeights _weights;
    private readonly VulkanQwen3HybridDenseForwardState _state;

    // PrismML Hadamard fold (prism.hadamard.*) — null outside the Bonsai 2 family; every rotation
    // site below is a no-op when it is null.
    private readonly VulkanHadamardRotation? _hadamard;

    // Compute-dispatch gather for a token-embedding table kept packed on the device; null when the
    // table was widened to F32 and the vkCmdCopyBuffer row copy applies.
    private readonly EmbedGatherF32Kernel? _embedGather;
    private readonly VulkanGdnStateCache _gdnCache;
    private readonly VulkanQwen3MoeHybridKernels _kernels;
    private readonly MatMulQuantGemvMultiKernel? _q4kDecode;   // #1220: Q4_K decode on the verify kernel (see Q4KDecodeOnRows)
    private readonly MatMulQ8_0GemvMultiKernel? _q8Decode;     // #1220: Q8_0 decode on the verify kernel (see Q8DecodeOnRows)

    // MTP ("NextN") head — issue #435. Null for every checkpoint without a nextn.* tensor group,
    // which is the overwhelming majority; SupportsMtp and every MTP member below key off it.
    private VulkanQwen3HybridDenseMtpWeights? _mtpHead; // set at build (embedded head) or by AttachMtpHead (#1185)
    private MtpScratch? _mtpScratch;
    private VulkanMtpState? _lastMtpState;

    // Lazily-grown [rows, vocab] logits buffer for the all-row LM head (see MaxAllRowLogitsSeqLen).
    private VulkanDevice.Buffer? _multiRowLogits;
    private int _multiRowLogitsRows;

    // Host staging for the MTP pre-final-norm hidden capture (issue #435). Grown on demand.
    private float[] _mtpCaptureScratch = [];

    // Host copy of output_norm.weight for the post-norm MTP capture; downloaded on first use.
    private float[] _outputNormHost = [];

    private readonly HybridLayerLayout _layout;
    private readonly GatedDeltaNetConfig _gdn;
    private readonly int[] _kvSlotForLayer;
    private readonly int _attentionLayerCount;
    private readonly int[] _gdnLayerOrdinal;

    private readonly int _ropeDim;
    private readonly float _ropeTheta;

    private readonly VulkanDevice.SubmitContext _submit;

    /// <inheritdoc/>
    public ModelConfig Config { get; private set; }

    /// <inheritdoc/>
    public int NativeMaxSequenceLength { get; }

    /// <summary>
    /// Lowers the served context window (<c>--ctx-size</c>, issue #1101): <see cref="Config"/>'s <c>MaxSequenceLength</c> then
    /// bounds every position and the growth limit of each KV cache created afterwards. With YaRN the native window is
    /// factor × original (about 1M for Bonsai-2), far more F32 KV than a device holds, so the server applies the user's cap.
    /// </summary>
    /// <param name="maxSequenceLength">The new window, 1..<see cref="NativeMaxSequenceLength"/>.</param>
    public void LimitContextLength(int maxSequenceLength)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSequenceLength);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(maxSequenceLength, NativeMaxSequenceLength);
        Config = Config with { MaxSequenceLength = maxSequenceLength };
    }

    /// <inheritdoc/>
    public long ComputeMemoryBytes =>
        _state.AllocatedBytes + _weights.AllocatedBytes + _gdnCache.AllocatedBytes;

    /// <summary>
    /// Device bytes the MTP head's own tensors occupy (<see cref="VulkanQwen3HybridDenseMtpWeights.AllocatedBytes"/>), 0 when the model has no head.
    /// Not part of <see cref="ComputeMemoryBytes"/>. Exposed so a test can prove the head stays in its packed on-disk format (#2083, precision rule 2).
    /// </summary>
    internal long MtpHeadWeightBytes => _mtpHead?.AllocatedBytes ?? 0;

    /// <summary>Number of full-attention layers — the matching sparse KV-cache slot count.</summary>
    public int AttentionLayerCount => _attentionLayerCount;

    /// <summary>
    /// Creates a sparse, lazily allocated <see cref="VulkanNemotronHKvCache"/> for this model. It may grow up to the context window
    /// (<see cref="IKvCache.TryGrowTo"/>, issue #1100), so a growing session keeps its recurrent-prefix hit; the forward allocates the
    /// rows it writes (<see cref="VulkanNemotronHKvCache.PrepareForForward"/>).
    /// </summary>
    /// <param name="maxSeqLen">Initial logical capacity in positions (capped at the context window).</param>
    /// <returns>The new cache.</returns>
    public VulkanNemotronHKvCache CreateKvCache(int maxSeqLen)
        => new(_device, _kvSlotForLayer, _attentionLayerCount,
               Config.NumKvHeads, Config.HeadDim, Math.Min(maxSeqLen, Config.MaxSequenceLength), _kvStorage, lazy: true,
               growthLimit: Config.MaxSequenceLength);

    // F16 by default (#1102, #1107: no F32 KV on hot paths). The F16 kernels are built on first use.
    private VulkanKvStorage _kvStorage = VulkanKvStorage.F16;

    /// <summary>
    /// Element format of the caches <see cref="CreateKvCache"/> makes: F16 unless configured (issue #1102). F32 exists as the explicit
    /// A/B and parity baseline only.
    /// </summary>
    public VulkanKvStorage KvStorage => _kvStorage;

    /// <summary>Device bytes one cached position costs across every attention layer, K and V, in <see cref="KvStorage"/>.</summary>
    public long KvBytesPerPosition => 2L * _attentionLayerCount * Config.NumKvHeads * Config.HeadDim * _kvStorage.ElementBytes();

    /// <summary>
    /// Selects the element format of the caches <see cref="CreateKvCache"/> makes from now on (issue #1102). F16 halves the KV
    /// (Bonsai 2: 64 instead of 128 KiB per token) and the bytes every decoded token reads; its attention kernels read the halves in
    /// place, with no F32 copy of the history. Caches created earlier keep their format; the forward picks kernels per cache.
    /// </summary>
    /// <param name="storage">The storage format.</param>
    /// <exception cref="NotSupportedException">This build lacks the F16 attention SPIR-V.</exception>
    public void ConfigureKvStorage(VulkanKvStorage storage)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (storage != VulkanKvStorage.F32)
            _kernels.EnsureNarrowKv(storage, Config.HeadDim);
        _kvStorage = storage;
    }

    /// <summary><see cref="VulkanNemotronHKvCache.BufferEpoch"/> when this model last dropped its descriptor caches.</summary>
    private long _seenKvBufferEpoch = -1;

    /// <summary>
    /// Before recording a forward: see <see cref="VulkanNemotronHKvCache.PrepareForForward"/>. True when the descriptor caches must be
    /// dropped because a KV buffer was freed. A multi-row forward grows with a quantum of headroom, so the decode token after a prefill that
    /// ends on the allocation edge does not re-create every layer's K/V (issue #1770).
    /// </summary>
    /// <param name="kvCache">The forward's cache, or null.</param>
    /// <param name="positions">The forward's positions.</param>
    /// <returns><see langword="true"/> when descriptor caches must be dropped.</returns>
    private bool PrepareKvCache(IKvCache? kvCache, ReadOnlySpan<int> positions)
    {
        if (!VulkanNemotronHKvCache.PrepareForForward(kvCache, VulkanNemotronHKvCache.PositionsEnd(positions), ref _seenKvBufferEpoch,
                growthHeadroom: VulkanNemotronHKvCache.ForwardGrowthHeadroom(positions.Length)))
            return false;
        KvBufferInvalidationsForTest++;
        return true;
    }

    /// <summary>
    /// Test hook (issue #1100): forwards that dropped the descriptor caches because a KV buffer was freed. Not every driver recycles a
    /// freed handle fast enough for a stale set to show in the logits, so the tests pin the invalidation itself.
    /// </summary>
    internal int KvBufferInvalidationsForTest { get; private set; }

    /// <summary>Test hook (issue #1102): forces the GQA-grouped split-KV decode pass on or off.</summary>
    /// <param name="on">Whether the grouped pass may run.</param>
    internal void SetGqaDecodeForTest(bool on) => _kernels.SetGqaDecodeForTest(on);

    /// <summary>Test hook (issue #1102): F32-to-F16 convert dispatches recorded for F16 KV rows.</summary>
    internal long F16KvRowWritesForTest => _kernels.NarrowKv?.Writer.Dispatches ?? 0;

    /// <summary>Test hook (issue #441): GQA-grouped tiled prefill dispatches so far, both KV formats.</summary>
    internal long GqaFlashDispatchesForTest => _kernels.GqaFlashDispatches;

    /// <summary>Test hook (issue #441): route prefill attention around the GQA-grouped kernel (the pre-#441 path), for A/B parity.</summary>
    internal bool GqaFlashDisabledForTest
    {
        get => _kernels.GqaFlashDisabled;
        set => _kernels.GqaFlashDisabled = value;
    }

    /// <summary>Drops every kernel's handle-keyed descriptor cache (after any buffer they may name was re-created or freed).</summary>
    /// <summary>
    /// Optional device-side in-place modifier of the residual stream after each layer (<c>HookPoint.PostLayer</c>), e.g. a
    /// <see cref="VulkanTernaryResidualModifier"/> (#1711). Applied after every layer (GDN and full-attention) in the single-sequence
    /// forward and the fused batch forward (rows are independent, so the stacked rows are modified in one dispatch). Null costs one
    /// branch per layer. Single-threaded per model instance.
    /// </summary>
    public IVulkanResidualModifier? ResidualModifier { get; set; }

    VulkanDevice IVulkanResidualModifierHost.ResidualDevice => _device;

    private void InvalidateDescriptorCaches()
    {
        // A pool reset would free descriptor sets the drafter's recorded-but-unsubmitted commands still use (#1193).
        _dflashGpu?.Flush();
        _kernels.InvalidateAll();
        ResidualModifier?.InvalidateDescriptorCache();
        _hadamard?.InvalidateDescriptorCache();
        _embedGather?.InvalidateDescriptorCache();
        _iqF16Prefill?.InvalidateDescriptorCache();
        _gumbelKernel?.InvalidateDescriptorCache();
        _gumbelRowsKernel?.InvalidateDescriptorCache();
        _mropeKernel?.InvalidateDescriptorCache();
        _injectKernel?.InvalidateDescriptorCache();
    }

    /// <summary>
    /// Creates a fresh per-sequence <see cref="VulkanGdnStateCache"/> sized for this
    /// model's GDN-layer count. The scheduler / multi-seq dispatcher should allocate
    /// one per active sequence and pass it via <see cref="SequenceForwardRequest.GdnState"/>;
    /// without that, multi-seq dispatch leaks recurrent state across sequences.
    /// </summary>
    public VulkanGdnStateCache CreateGdnStateCache()
        => new(_device, _gdn, _gdnCache.NumGdnLayers);

    private VulkanQwen3HybridDenseTransformerModel(
        VulkanDevice device, bool ownsDevice,
        ModelConfig config,
        GgufFile? gguf,
        Qwen3HybridDenseTransformerModel? cpuModel,
        VulkanQwen3HybridDenseWeights weights,
        VulkanQwen3HybridDenseForwardState state,
        VulkanGdnStateCache gdnCache,
        VulkanQwen3MoeHybridKernels kernels,
        int[] kvSlotForLayer, int attentionLayerCount,
        int[] gdnLayerOrdinal,
        int ropeDim, float ropeTheta,
        VulkanHadamardRotation? hadamard,
        EmbedGatherF32Kernel? embedGather,
        VulkanQwen3HybridDenseMtpWeights? mtpHead)
    {
        _mtpHead = mtpHead;
        _device = device;
        _ownsDevice = ownsDevice;
        Config = config;
        NativeMaxSequenceLength = config.MaxSequenceLength;
        _gguf = gguf;
        _cpuModel = cpuModel;
        _weights = weights;
        _state = state;
        _gdnCache = gdnCache;
        _kernels = kernels;
        _q4kDecode = kernels.Q4KDecodeOnRows;
        _q8Decode = kernels.Q8DecodeOnRows;

        // Issue #1102: Bonsai 2's 24 query heads share 4 KV heads; the grouped decode pass reads each cached row once, not 6 times.
        _kernels.EnableGqaDecode();
        _layout = config.HybridLayout!;
        _gdn = config.GdnConfig!.Value;
        _kvSlotForLayer = kvSlotForLayer;
        _attentionLayerCount = attentionLayerCount;
        _gdnLayerOrdinal = gdnLayerOrdinal;
        _ropeDim = ropeDim;
        ConfigurePtq1SubmitBudget();
        _ropeTheta = ropeTheta;
        _hadamard = hadamard;
        _embedGather = embedGather;

        _submit = device.CreateSubmitContext();
    }

    /// <summary>
    /// Loads the Qwen3HybridDense model from a GGUF file onto a Vulkan device.
    /// Reuses the CPU loader for tensor-name mapping (so the <c>qwen35</c> naming
    /// quirks — fused Q+gate, GDN layers with no <c>attn_output.weight</c> — live
    /// in one place), then uploads every weight to the device.
    /// </summary>
    /// <param name="device">Vulkan device. Not owned; the caller disposes it.</param>
    /// <param name="gguf">Source GGUF file. Must outlive the returned model.</param>
    /// <param name="config">Model configuration extracted from <paramref name="gguf"/>.</param>
    /// <param name="spvDir">Directory containing compiled SPIR-V shaders.</param>
    public static VulkanQwen3HybridDenseTransformerModel BuildFromGguf(
        VulkanDevice device, GgufFile gguf, ModelConfig config, string spvDir)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(spvDir);

        ValidateConfig(config, nameof(config));

        var cpuModel = Qwen3HybridDenseTransformerModel.LoadFromGguf(gguf, config);
        var cpuLayers = ExtractCpuLayers(cpuModel);
        var outputNormWeight = ExtractOutputNormWeight(cpuModel);
        var (tokenEmbedPtr, tokenEmbedQt) = ExtractTokenEmbed(cpuModel);
        var (outputPtr, outputQt, outputM, outputK) = ExtractOutput(cpuModel);

        return Build(device, ownsDevice: false, config, gguf, cpuModel,
            cpuLayers, outputNormWeight,
            tokenEmbedPtr, tokenEmbedQt, outputPtr, outputQt, outputM, outputK, spvDir);
    }

    /// <summary>
    /// Builds a Vulkan Qwen3HybridDense model from caller-owned, pre-built
    /// <see cref="Qwen3HybridDenseLayerWeights"/> — for synthetic-fixture parity
    /// tests that bypass the GGUF loader. The caller retains ownership of every
    /// unmanaged pointer.
    /// </summary>
    internal static VulkanQwen3HybridDenseTransformerModel BuildFromPrebuiltWeights(
        VulkanDevice device,
        ModelConfig config,
        Qwen3HybridDenseLayerWeights[] cpuLayers,
        float[] outputNormWeight,
        nint outputWeight, QuantizationType outputQt, int outputM, int outputK,
        nint tokenEmbedWeight, QuantizationType tokenEmbedQt,
        string spvDir)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(cpuLayers);
        ArgumentNullException.ThrowIfNull(outputNormWeight);
        ArgumentNullException.ThrowIfNull(spvDir);

        ValidateConfig(config, nameof(config));
        if (cpuLayers.Length != config.NumLayers)
            throw new ArgumentException(
                $"cpuLayers length {cpuLayers.Length} != config.NumLayers {config.NumLayers}.", nameof(cpuLayers));

        return Build(device, ownsDevice: false, config, gguf: null, cpuModel: null,
            cpuLayers, outputNormWeight,
            tokenEmbedWeight, tokenEmbedQt, outputWeight, outputQt, outputM, outputK, spvDir);
    }

    private static void ValidateConfig(ModelConfig config, string paramName)
    {
        if (config.Architecture != Architecture.Qwen3HybridDense)
            throw new ArgumentException(
                $"VulkanQwen3HybridDenseTransformerModel requires Architecture.Qwen3HybridDense, got {config.Architecture}.",
                paramName);
        if (config.HybridLayout is null)
            throw new ArgumentException("Qwen3HybridDense config must have HybridLayout populated.", paramName);
        if (config.GdnConfig is null)
            throw new ArgumentException("Qwen3HybridDense config must have GdnConfig populated.", paramName);
    }

    private static VulkanQwen3HybridDenseTransformerModel Build(
        VulkanDevice device, bool ownsDevice,
        ModelConfig config, GgufFile? gguf, Qwen3HybridDenseTransformerModel? cpuModel,
        Qwen3HybridDenseLayerWeights[] cpuLayers, float[] outputNormWeight,
        nint tokenEmbedPtr, QuantizationType tokenEmbedQt,
        nint outputPtr, QuantizationType outputQt, int outputM, int outputK,
        string spvDir)
    {
        var layout = config.HybridLayout!;
        var gdn = config.GdnConfig!.Value;

        var kvSlotForLayer = new int[config.NumLayers];
        var gdnLayerOrdinal = new int[config.NumLayers];
        int attentionLayerCount = 0;
        int gdnOrdinal = 0;
        for (int i = 0; i < config.NumLayers; i++)
        {
            if (layout.LayerKind[i] == HybridLayerKind.Attention)
            {
                kvSlotForLayer[i] = attentionLayerCount++;
                gdnLayerOrdinal[i] = -1;
            }
            else
            {
                kvSlotForLayer[i] = -1;
                gdnLayerOrdinal[i] = gdnOrdinal++;
            }
        }

        int ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
        float ropeTheta = config.RoPEConfig?.Theta ?? 10000.0f;
        if (attentionLayerCount > 0)
        {
            if ((ropeDim & 1) != 0)
                throw new InvalidDataException(
                    $"Qwen3HybridDense rope_dim={ropeDim} must be even for pair-wise rotation.");
            if (ropeDim > config.HeadDim)
                throw new InvalidDataException(
                    $"Qwen3HybridDense rope_dim={ropeDim} exceeds head_dim={config.HeadDim}.");
        }

        var weights = VulkanQwen3HybridDenseWeights.Upload(device, config, cpuLayers, outputNormWeight,
            tokenEmbedPtr, tokenEmbedQt, outputPtr, outputQt, outputM, outputK,
            keepEmbedPacked: EmbedGatherF32Kernel.IsSupported(tokenEmbedQt, config.HiddenSize, spvDir));
        weights.SiteEmbedTable = new ModelSiteTable(tokenEmbedPtr, tokenEmbedQt, config.VocabSize, config.HiddenSize); weights.SiteHeadTable = new ModelSiteTable(outputPtr, outputQt, config.VocabSize, config.HiddenSize);   // #2333: DoRA g reads these

        var state = new VulkanQwen3HybridDenseForwardState(device, config, gdn, initialSeqLen: 1);
        var gdnCache = new VulkanGdnStateCache(device, gdn, gdnOrdinal);
        var kernels = VulkanQwen3MoeHybridKernels.Create(device, spvDir, config.HeadDim, config.Architecture);
        // #1226: Q8_1 activation scratch for the int8-coopmat prefill GEMMs (RDNA3/3.5 only).
        state.Cm1ScratchEnabled = kernels.QuantizeQ8_1RowsCm1 is not null || kernels.QuantizeQ8_1RowsMmq is not null;   // #1226 / #1149 share the Q8_1 rows scratch
        // Issue #1101: --rope-scaling yarn. Every RoPE call site goes through kernels.RecordRopeNeoX, which uses this when attached.
        if (attentionLayerCount > 0)
            kernels.AttachYarnRope(VulkanDenseYarnRope.TryCreate(device, spvDir, config, ropeDim));

        var hadamard = config.HadamardFold is { } fold
            ? VulkanHadamardRotation.Create(device, spvDir, fold, gdn)
            : null;

        var embedGather = weights.TokenEmbeddingQuantType != QuantizationType.F32
            ? EmbedGatherF32Kernel.Create(device, spvDir, weights.TokenEmbeddingQuantType)
            : null;

        // MTP head (issue #435). Only the GGUF path can carry one: the prebuilt-weights entry
        // point takes trunk layers only, so a fixture built that way simply gets null here.
        var mtpHead = cpuModel is not null && ExtractMtpHead(cpuModel) is { } cpuMtp
            ? VulkanQwen3HybridDenseMtpWeights.Upload(device, config, cpuMtp)
            : null;

        if (mtpHead is not null)
            RejectFoldedMtpHead(config);

        var model = new VulkanQwen3HybridDenseTransformerModel(
            device, ownsDevice,
            config, gguf, cpuModel, weights, state, gdnCache, kernels,
            kvSlotForLayer, attentionLayerCount, gdnLayerOrdinal,
            ropeDim, ropeTheta, hadamard, embedGather, mtpHead);
        {
            long hidden = config.HiddenSize;
            long maxLayerElements = Math.Max((long)config.IntermediateSize * hidden, 4L * hidden * hidden);
            model._iqF16Prefill = IqF16PrefillMatmul.TryCreate(device, spvDir, kernels.MatMulF16GemmCoopmat, maxLayerElements);
        }
        model._spvDir = spvDir;
        return model;
    }

    // ── CPU-model accessors (we share the CPU loader; reach into its layers) ─
    // Same reflection approach as VulkanQwen3MoeHybridTransformerModel /
    // VulkanNemotronHTransformerModel: the alternative is widening DotLLM.Models'
    // public API for a single internal consumer.

    private static T GetPrivateField<T>(Qwen3HybridDenseTransformerModel m, string name)
    {
        var fi = typeof(Qwen3HybridDenseTransformerModel)
            .GetField(name, System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException($"Qwen3HybridDenseTransformerModel.{name} field missing.");
        return (T)fi.GetValue(m)!;
    }

    private static Qwen3HybridDenseLayerWeights[] ExtractCpuLayers(Qwen3HybridDenseTransformerModel m)
        => GetPrivateField<Qwen3HybridDenseLayerWeights[]>(m, "_layers");

    private static float[] ExtractOutputNormWeight(Qwen3HybridDenseTransformerModel m)
        => GetPrivateField<float[]>(m, "_outputNormWeight");

    private static (nint ptr, QuantizationType qt) ExtractTokenEmbed(Qwen3HybridDenseTransformerModel m)
        => (GetPrivateField<nint>(m, "_tokenEmbedWeight"),
            GetPrivateField<QuantizationType>(m, "_tokenEmbedQuantType"));

    private static MtpHeadWeights? ExtractMtpHead(Qwen3HybridDenseTransformerModel m)
        => GetPrivateFieldOrNull<MtpHeadWeights>(m, "_mtpHead");

    private static T? GetPrivateFieldOrNull<T>(Qwen3HybridDenseTransformerModel m, string name)
        where T : class
    {
        var fi = typeof(Qwen3HybridDenseTransformerModel)
            .GetField(name, System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException($"Qwen3HybridDenseTransformerModel.{name} field missing.");
        return fi.GetValue(m) as T;
    }

    private static (nint ptr, QuantizationType qt, int outputDim, int inputDim) ExtractOutput(
        Qwen3HybridDenseTransformerModel m)
        => (GetPrivateField<nint>(m, "_outputWeight"),
            GetPrivateField<QuantizationType>(m, "_outputQuantType"),
            GetPrivateField<int>(m, "_outputOutputDim"),
            GetPrivateField<int>(m, "_outputInputDim"));

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => Forward(tokenIds, positions, deviceId, kvCache: null, gdnState: null);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        => Forward(tokenIds, positions, deviceId, kvCache, gdnState: null);

    /// <summary>
    /// Runs a forward pass with optional KV-cache (for the GQA layers) and optional
    /// per-sequence GDN recurrent state (for the GDN layers). When
    /// <paramref name="gdnState"/> is <see langword="null"/>, falls back to the
    /// model-owned default cache — safe only for single-sequence dispatch.
    /// </summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                           IKvCache? kvCache, IGdnState? gdnState)
        => Forward(tokenIds, positions, deviceId, kvCache, gdnState, mtpState: null);

    /// <inheritdoc/>
    /// <remarks>
    /// The plain adapter overload (#2097). Without this override the <see cref="IModel"/> default drops the adapter silently, which is exactly what the engine's
    /// decode steps call (<c>Forward(ids, pos, dev, kv, adapter)</c>).
    /// </remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
        => ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, adapter, mtpState: null);

    /// <inheritdoc/>
    /// <remarks>
    /// MTP (issues #253 / #435): when <paramref name="mtpState"/> is a <see cref="VulkanMtpState"/>
    /// on a model with <see cref="SupportsMtp"/> true, this call additionally downloads the trunk's
    /// pre-final-norm hidden state — one row per input position — into that state, so a subsequent
    /// <see cref="ForwardMtp"/> can seed the MTP head from a hidden state the trunk actually
    /// produced. The capture is a pure side effect: the returned logits are identical either way.
    /// </remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
    {
        return ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, adapter, mtpState);
    }

    /// <summary>
    /// Full forward with optional KV-cache, per-sequence GDN state and MTP hidden capture.
    /// </summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                           IKvCache? kvCache, IGdnState? gdnState, IMtpState? mtpState)
        => ForwardTapped(tokenIds, positions, deviceId, kvCache, gdnState, mtpState)
           ?? throw new ForwardAbortedException(_tapAbort);

    private ITensor? ForwardCore(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                           IKvCache? kvCache, IGdnState? gdnState, IMtpState? mtpState)
    {
        DrainReleasedLoraOnBasePath();   // #2143: a released adapter's staged copy goes under base-only traffic too
        var taps = _tapSnap;
        var tapState = _tapState;
        ForwardAbortInfo tapAbortAt = default;
        if (mtpState is not null && mtpState is not VulkanMtpState && !(_dflash is not null && mtpState is DFlashMtpState))
            throw new ArgumentException(
                $"VulkanQwen3HybridDenseTransformerModel requires a VulkanMtpState; got {mtpState.GetType().Name}.",
                nameof(mtpState));

        VulkanGdnStateCache gdnCache;
        if (gdnState is null)
        {
            gdnCache = _gdnCache;
        }
        else if (gdnState is VulkanGdnStateCache vk)
        {
            if (vk.NumGdnLayers != _gdnCache.NumGdnLayers)
                throw new ArgumentException(
                    $"GdnState NumGdnLayers ({vk.NumGdnLayers}) does not match model GDN-layer count ({_gdnCache.NumGdnLayers}).",
                    nameof(gdnState));
            gdnCache = vk;
        }
        else
        {
            throw new ArgumentException(
                $"VulkanQwen3HybridDenseTransformerModel requires a VulkanGdnStateCache; got {gdnState.GetType().Name}.",
                nameof(gdnState));
        }

        if (tokenIds.Length != positions.Length)
            throw new ArgumentException("tokenIds and positions must have the same length.");
        int seqLen = tokenIds.Length;
        if (seqLen == 0) throw new ArgumentException("tokenIds must be non-empty.", nameof(tokenIds));

        int hiddenSize = Config.HiddenSize;
        int intermediateSize = Config.IntermediateSize;
        int vocabSize = Config.VocabSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        float eps = Config.NormEpsilon;
        int maxSeq = Config.MaxSequenceLength;
        for (int i = 0; i < positions.Length; i++)
        {
            if ((uint)positions[i] >= (uint)maxSeq)
                throw new ArgumentOutOfRangeException(nameof(positions),
                    $"Position {positions[i]} at index {i} exceeds max sequence length {maxSeq}.");
        }

        // Rows the LM head will cover — see MaxAllRowLogitsSeqLen. Resolved HERE, before any
        // recording, because EnsureMultiRowLogits may reallocate and therefore invalidate every
        // kernel's descriptor cache. That path calls vkResetDescriptorPool, which frees sets an
        // already-recorded dispatch still references (DescriptorSetCache's own remarks document
        // exactly this hazard), so it must never run against an open command buffer.
        int headRows = seqLen <= _allRowLogitsLimit && !_lastRowOnly ? seqLen : 1;

        // A tile too deep for one attention layer to fit the submission budget runs as row slices (issue #1100).
        if (ForwardInRowSlices(tokenIds, positions, deviceId, kvCache, gdnState, mtpState) is { } sliced)
            return sliced;

        bool resized = _state.EnsureCapacity(seqLen);
        resized |= PrepareKvCache(kvCache, positions);
        if (taps is not null) resized |= tapState!.Begin(taps, seqLen);
        if (resized)
        {
            // Every kernel (the FWHT one included) keeps a handle-keyed descriptor cache, and a freed buffer handle can be
            // recycled into the new scratch or KV allocation — which would bind the stale set.
            InvalidateDescriptorCaches();
        }

        var logitsBuf = headRows == 1 ? SingleRowLogits : EnsureMultiRowLogits(headRows, vocabSize);

        // DFlash (#1175): the drafter conditions on these layers' inputs; only the rows its context ring can hold are copied.
        var dflashTaps = _dflash is not null ? mtpState as DFlashMtpState : null;
        int tapFirst = dflashTaps is null ? 0 : Math.Max(0, seqLen - dflashTaps.RingCapacity);
        int tapRows = seqLen - tapFirst;
        if (dflashTaps is not null) EnsureDFlashTapBuffer(tapRows);

        // #1786: a forward that starts at position 0 on the model-owned state is a new sequence (with or without a KV cache, #2531): drop the previous prompt's model-owned
        // GDN + conv state and any pending verify rows (ResetSequenceState) before recording. Mirrors the CPU host. Only here, after the argument checks, the row-slice
        // split (whose first slice resets on its own), the scratch, K/V, multi-row logits and DFlash growth above (#2539): a refused forward leaves the state as it was.
        // Before the pending-commit read below, which the reset zeroes.
        if (gdnState is null && positions[0] == 0)
            ResetSequenceState();

        // #1194: the last read-only verify left the model-owned GDN state untouched; its accepted rows (all, unless a rollback said
        // otherwise) are replayed at the head of this forward's first command buffer. ForwardWithRecurrentSnapshots re-validates after.
        int commitRows = _pendingCommitRows;
        _pendingCommitRows = 0;
        _rowSnapshotValidRows = 0;

        PrepareRopeAndImages(positions, kvCache, mtpState);   // #2073: image rows, M-RoPE / rope-delta positions

        var kinds = _layout.LayerKind;

        ProfBeginForward(seqLen);

        // Short forwards (decode, MTP verify) record the WHOLE pass into one command buffer: one submit per layer cost a host round trip
        // (fence wait + re-record + submit) with the GPU idle in between, ~3 of ~18 ms per Tev1-4B decode token. Long prefills keep one
        // submission per layer (the round trip is noise there, and one multi-hundred-ms buffer would risk the GPU watchdog). The profiler
        // needs per-layer submissions for its per-submit stamps, so it also takes the old path.
        // Longer prefills pack layers into submissions up to a GPU-time budget (issue #1100; see SubmitSchedule).
        int kvEnd = kvCache is VulkanNemotronHKvCache ? VulkanNemotronHKvCache.PositionsEnd(positions) : seqLen;
        var schedule = BeginSubmitSchedule(seqLen,
            VulkanPrefillSubmitBudget.AttentionGflops(VulkanPrefillSubmitBudget.EffectiveRows(seqLen), kvEnd, numHeads, headDim), slicesMixer: true);
        bool fuse = schedule.Fuse;
        bool open = false;   // a command buffer is currently being recorded (not yet submitted)
        VulkanMtpState? mtpCapture = _mtpHead is not null ? mtpState as VulkanMtpState : null;

        // ── 1. Token embedding (single submission) ────────────────────────────
        _submit.Begin();
        open = true;
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);
        ProfBeginSubmit(cmdBuf);
        if (commitRows > 0) RecordCommitRows(cmdBuf, commitRows);
        RecordEmbeddingGather(cmdBuf, tokenIds);
        // #2333: the embed_tokens delta joins the gathered rows in the primal basis (after the packed gather's inverse Hadamard), BEFORE an image row replaces its token row.
        if (_currentLora is not null) ModelSite.ApplyEmbedding(cmdBuf, _currentLora, tokenIds, _state.HiddenState, Config.VocabSize, hiddenSize);
        if (_injectCount > 0) RecordImageInject(cmdBuf, seqLen);   // #2073: image rows replace the token rows (primal basis)
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        if (!fuse)
        {
            ProfBeforeSubmit(cmdBuf);
            _submit.SubmitAndWait();
            ProfAfterSubmit();
            open = false;
        }

        // ── 2. Per-layer body — ONE submission per layer. Unlike the MoE hybrid
        //      there is no host round-trip between token mixing and the FFN, so
        //      both sublayers record into the same command buffer. ─────────────
        long hiddenRowBytes = (long)hiddenSize * sizeof(float);
        var residualModifier = ResidualModifier;
        for (int layer = 0; layer < kinds.Length; layer++)
        {
            ref readonly var layerBuf = ref _weights.Layers[layer];
            schedule.LayerStarted(layer);

            if (open)
            {
                KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            }
            else
            {
                _submit.Begin();
                open = true;
                cmdBuf = _submit.CommandBuffer;
                KernelSupport.HostToComputeBarrier(cmdBuf);
                ProfBeginSubmit(cmdBuf);
            }

            if (taps is not null && layer == 0
                && !TapAt(HookPoint.PostEmbedding, -1, _state.HiddenState, seqLen - 1, ref cmdBuf, positions, out tapAbortAt))
                return FinishTapAbort(tapAbortAt, kvCache, gdnState);

            if (dflashTaps is not null)
                RecordDFlashTap(cmdBuf, layer, tapFirst, tapRows);

            // ── 2a. Token mixing ────────────────────────────────────────────
            RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.Residual,
                0, 0, (ulong)((long)seqLen * hiddenRowBytes));
            KernelSupport.TransferToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Resid);

            _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, layerBuf.AttnNormWeight, _state.NormOutput,
                rowCount: seqLen, n: hiddenSize, eps: eps);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Norm);

            if (kinds[layer] == HybridLayerKind.GatedDeltaNet)
            {
                RecordGdnLayer(ref cmdBuf, layer, layerBuf.Gdn!.Value, seqLen, eps, gdnCache, sliceProj: true);
            }
            else
            {
                RecordFullAttnLayer(ref cmdBuf, layer, layerBuf.Attention!.Value, seqLen, positions,
                    numHeads, numKvHeads, headDim, kvCache, sliceProj: true);
            }
            KernelSupport.ComputeToComputeBarrier(cmdBuf);

            // First residual add: HiddenState = Residual + NormOutput.
            _kernels.Add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.AddScratch,
                seqLen * hiddenSize);
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Resid);

            // ── 2b. Dense SwiGLU FFN ────────────────────────────────────────
            // Post-norm → gate/up → SwiGLU → down → residual add. Mirrors
            // Qwen3HybridDenseTransformerModel.ForwardDenseFfnBody.
            //
            // Both HiddenState and the FFN's residual snapshot are fanned out
            // from AddScratch rather than chaining HiddenState → Residual.
            // Chaining would be a transfer-write followed by a transfer-read of
            // the same buffer inside one command buffer, and the barrier
            // vocabulary here has no TRANSFER→TRANSFER edge (only
            // TransferToCompute, which does not order a later transfer read).
            // The MoE hybrid sibling never hits this because its two sublayers
            // are separated by a submit; a dense FFN needs no host round-trip,
            // so this host records the whole layer into one command buffer.
            RecordCopyBufferRange(cmdBuf, _state.AddScratch, _state.HiddenState,
                0, 0, (ulong)((long)seqLen * hiddenRowBytes));
            RecordCopyBufferRange(cmdBuf, _state.AddScratch, _state.Residual,
                0, 0, (ulong)((long)seqLen * hiddenRowBytes));
            KernelSupport.TransferToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Resid);

            _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, layerBuf.PostAttnNormWeight, _state.NormOutput,
                rowCount: seqLen, n: hiddenSize, eps: eps);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Norm);

            RecordDenseFfn(ref cmdBuf, layer, layerBuf.Ffn, seqLen, intermediateSize);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);

            _kernels.Add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.AddScratch,
                seqLen * hiddenSize);
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.AddScratch, _state.HiddenState,
                0, 0, (ulong)((long)seqLen * hiddenRowBytes));
            if (residualModifier is not null && residualModifier.AppliesTo(layer))
            {
                // PostLayer residual modifier (#1711): in place on the device HiddenState, after the final copy has landed.
                KernelSupport.ComputeTransferFullBarrier(cmdBuf);
                residualModifier.Record(cmdBuf, _state.HiddenState, layer, seqLen, hiddenSize);
            }
            if (taps is not null
                && !TapAt(HookPoint.PostLayer, layer, _state.HiddenState, seqLen - 1, ref cmdBuf, positions, out tapAbortAt))
                return FinishTapAbort(tapAbortAt, kvCache, gdnState);
            KernelSupport.ComputeToHostBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Resid);
            if (schedule.SubmitAfter(layer))
            {
                ProfBeforeSubmit(cmdBuf);
                long submitStart = Stopwatch.GetTimestamp();
                _submit.SubmitAndWait();
                schedule.Submitted(Stopwatch.GetElapsedTime(submitStart).TotalSeconds);
                ProfAfterSubmit();
                open = false;
            }
        }

        schedule.Finish(kvEnd);

        // The MTP capture below reads HiddenState on the host, so an open buffer must complete first.
        if (open && mtpCapture is not null)
        {
            _submit.SubmitAndWait();
            open = false;
        }

        // ── 2c. MTP hidden capture (issues #435, #469) ───────────────────────
        // The head consumes llama.cpp's `h_nextn`: the hidden state AFTER output_norm, for every
        // position. The device final norm below only covers the rows that get logits (the last
        // row of a long prefill), so the rows are normalised on the host with the same RMSNorm
        // the CPU reference uses. A pure side effect on the MTP state.
        if (mtpCapture is not null)
        {
            int captureElems = checked(seqLen * hiddenSize);
            if (_mtpCaptureScratch.Length < captureElems)
                _mtpCaptureScratch = new float[captureElems];
            var rows = _mtpCaptureScratch.AsSpan(0, captureElems);
            _device.Download(_state.HiddenState, rows);
            if (_outputNormHost.Length == 0)
            {
                _outputNormHost = new float[hiddenSize];
                _device.Download(_weights.OutputNormWeight, _outputNormHost);
            }
            for (int r = 0; r < seqLen; r++)
            {
                var row = rows.Slice(r * hiddenSize, hiddenSize);
                DotLLM.Cpu.Kernels.RmsNorm.Execute(row, _outputNormHost, eps, row);
            }
            mtpCapture.SetCapturedRows(rows, seqLen);
        }

        // ── 3. Final norm + LM head (single submission) ───────────────────────
        // Rows: the IModel contract is [seq, vocab], but running a 248k-row LM head over a
        // 2048-token prefill would both dominate prefill time and produce a 2 GB logits tensor
        // no caller reads. So the head runs over every row for a SHORT batch — which is exactly
        // the speculative verify-batch regime MtpSpeculativeDecoder needs, and which it indexes
        // row-by-row — and stays last-row-only above that. See MaxAllRowLogitsSeqLen.
        long headSrcOffset = (long)(seqLen - headRows) * hiddenRowBytes;

        if (open)
        {
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        }
        else
        {
            _submit.Begin();
            open = true;
            cmdBuf = _submit.CommandBuffer;
            KernelSupport.HostToComputeBarrier(cmdBuf);
            ProfBeginSubmit(cmdBuf);
        }

        if (dflashTaps is not null)
            RecordDFlashTap(cmdBuf, kinds.Length, tapFirst, tapRows);
        if (taps is not null)
        {
            if (!TapAt(HookPoint.PreFinalNorm, -1, _state.HiddenState, seqLen - 1, ref cmdBuf, positions, out tapAbortAt))
                return FinishTapAbort(tapAbortAt, kvCache, gdnState);
            // PreLmHead with several rows: a dedicated all-row final norm into the NormOutput scratch (the head below overwrites it).
            if (tapState!.Rows(HookPoint.PreLmHead, -1) > 1)
            {
                KernelSupport.ComputeTransferFullBarrier(cmdBuf);
                _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, _weights.OutputNormWeight, _state.NormOutput,
                    rowCount: seqLen, n: hiddenSize, eps: eps);
                if (!TapAt(HookPoint.PreLmHead, -1, _state.NormOutput, 0, ref cmdBuf, positions, out tapAbortAt))
                    return FinishTapAbort(tapAbortAt, kvCache, gdnState);
            }
        }
        RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.NormOutput,
            srcOffset: (ulong)headSrcOffset, dstOffset: 0, size: (ulong)((long)headRows * hiddenRowBytes));
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Resid);

        _kernels.RmsNorm.Record(cmdBuf, _state.NormOutput, _weights.OutputNormWeight, _state.NormOutput,
            rowCount: headRows, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Norm);
        if (taps is not null && tapState!.Rows(HookPoint.PreLmHead, -1) == 1
            && !TapAt(HookPoint.PreLmHead, -1, _state.NormOutput, headRows - 1, ref cmdBuf, positions, out tapAbortAt))
            return FinishTapAbort(tapAbortAt, kvCache, gdnState);

        var headIn = _state.NormOutput;
        if (_hadamard is { } headRot)
        {
            headIn = _state.HadamardScratch!;
            headRot.RecordForward(cmdBuf, _state.NormOutput, headIn, headRows, _weights.OutputInputDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Hadamard);
        }

        RecordHeadMatmul(ref cmdBuf, headIn, logitsBuf, headRows);
        // #2333: the lm_head delta reads the PRE-rotation final-normed rows (NormOutput; the Hadamard only feeds the rotated base head) and joins the raw logits.
        if (_currentLora is not null) ModelSite.ApplyHead(cmdBuf, _currentLora, _state.NormOutput, logitsBuf, headRows, hiddenSize, vocabSize);
        // #1382: draw the verify rows' Gumbel-max samples on the device, reading the logits in place; only the ids are read back.
        var gumbelReq = _pendingGumbel;
        _pendingGumbel = null;
        bool gumbelOnDevice = gumbelReq is not null && headRows == seqLen && _gumbelKernel is not null && _gumbelIds is not null;
        if (gumbelOnDevice)
        {
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            if (gumbelReq!.Value.Filter.IsNone)
                _gumbelKernel!.Record(cmdBuf, logitsBuf, _gumbelIds!, headRows, vocabSize, vocabSize,
                    gumbelReq.Value.Seed, gumbelReq.Value.FirstTokenIndex, gumbelReq.Value.InvTemperature);
            else
            {
                // #1435: top-k / min-p restricted draw through the per-row kernel (one parameter record per verify row).
                var gr = gumbelReq.Value;
                var packedRows = new uint[headRows * 8];
                for (int r = 0; r < headRows; r++)
                    GumbelArgMaxRowsKernel.PackRow(packedRows.AsSpan(r * 8, 8), gr.Seed, gr.FirstTokenIndex + r, gr.InvTemperature, gr.Filter.TopK, gr.Filter.MinP);
                _device.Upload(MemoryMarshal.AsBytes(packedRows.AsSpan()), _gumbelRowParams!);
                _gumbelRowsKernel!.Record(cmdBuf, logitsBuf, _gumbelRowIds!, _gumbelRowParams!, headRows, vocabSize, vocabSize);
            }
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.LmHead);
        }
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        if (dflashTaps is not null)
            KernelSupport.TransferToHostBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.LmHead);
        ProfBeforeSubmit(cmdBuf);
        long headStart = Stopwatch.GetTimestamp();
        _submit.SubmitAndWait();
        if (SubmitLogEnabled && headRows > 1)
            Console.Error.WriteLine($"[vk-prefill] lm-head submission rows={headRows} quant={_weights.OutputDeviceQuantType} ms={Stopwatch.GetElapsedTime(headStart).TotalMilliseconds:F0} (not covered by the layer budget)");
        ProfAfterSubmit();

        // ── 4. Download logits (or, when the device drew the samples, just the ids) ─────────
        ITensor result;
        if (gumbelOnDevice)
        {
            if (_gumbelHost.Length < headRows) _gumbelHost = new int[Math.Max(headRows, 32)];
            _device.Download(gumbelReq!.Value.Filter.IsNone ? _gumbelIds! : _gumbelRowIds!, System.Runtime.InteropServices.MemoryMarshal.Cast<int, float>(_gumbelHost.AsSpan(0, headRows)));
            _gumbelHostRows = headRows;
            result = UnmanagedTensor.Allocate(new TensorShape(1, 1), DType.Float32, deviceId: -1);   // placeholder: no logits were read back
        }
        else
        {
            var shape = new TensorShape(headRows, vocabSize);
            result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
            unsafe
            {
                var dest = new Span<float>((void*)result.DataPointer, headRows * vocabSize);
                _device.Download(logitsBuf, dest);
            }
        }

        ProfEndForward();

        if (mtpCapture is not null)
            AbsorbMtp(_mtpHead!, mtpCapture, tokenIds, positions);
        if (dflashTaps is not null)
            FinishDFlashTaps(dflashTaps, positions.Slice(tapFirst), tapRows);

        if (taps is not null && !tapState!.Immediate)
        {
            try { tapState.DeliverDeferred(positions); }
            catch { result.Dispose(); throw; }
        }
        return result;
    }

    /// <summary>
    /// Runs the MTP head over every token of a trunk batch, without logits, so its KV-cache holds
    /// the whole sequence — llama.cpp's <c>draft-mtp</c> <c>process()</c> (issue #469). Token
    /// <c>i</c> pairs with the trunk hidden state of the previous position: the carried row for
    /// <c>i == 0</c>, captured row <c>i - 1</c> otherwise. Mirrors the CPU reference.
    /// </summary>
    private void AbsorbMtp(VulkanQwen3HybridDenseMtpWeights mtpHead, VulkanMtpState state,
                           ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions)
    {
        BindMtpState(state);
        if (!MtpAbsorbDispatch.UsePerToken && MtpAbsorbDispatch.IsContiguous(positions))
        {
            AbsorbMtpBatched(mtpHead, state, tokenIds, positions[0]);
            state.SeedFromCapturedRow(tokenIds.Length - 1);
            return;
        }
        for (int i = 0; i < tokenIds.Length; i++)
        {
            if (i == 0) state.SetPendingFromCarry();
            else state.SetPendingFromCapturedRow(i - 1);
            ForwardMtpCore(mtpHead, state, tokenIds[i], positions[i], computeLogits: false);
        }
        state.SeedFromCapturedRow(tokenIds.Length - 1);
    }

    /// <summary>
    /// S-row device scratch for <see cref="AbsorbMtpBatched"/>, grown to the largest batch seen.
    /// <see cref="Pair"/> is host-visible: the pairing rows come from host-side captured rows.
    /// </summary>
    private sealed class MtpAbsorbScratch : IDisposable
    {
        public required int Rows { get; init; }
        public required VulkanDevice.Buffer Pair { get; init; }    // [rows, hidden], host-visible
        public required VulkanDevice.Buffer ENorm { get; init; }   // [rows, hidden]
        public required VulkanDevice.Buffer HNorm { get; init; }   // [rows, hidden]
        public required VulkanDevice.Buffer Concat { get; init; }  // [rows, 2 * hidden]
        public required VulkanDevice.Buffer Cur { get; init; }     // [rows, hidden]
        public required VulkanDevice.Buffer Normed { get; init; }  // [rows, hidden]

        public static MtpAbsorbScratch Allocate(VulkanDevice device, int rows, int hiddenSize)
        {
            long h = (long)rows * hiddenSize * sizeof(float);
            return new MtpAbsorbScratch
            {
                Rows = rows,
                Pair = device.Allocate(h),
                ENorm = device.AllocateDeviceLocal(h),
                HNorm = device.AllocateDeviceLocal(h),
                Concat = device.AllocateDeviceLocal(2 * h),
                Cur = device.AllocateDeviceLocal(h),
                Normed = device.AllocateDeviceLocal(h),
            };
        }

        public void Dispose()
        {
            Pair.Dispose(); ENorm.Dispose(); HNorm.Dispose();
            Concat.Dispose(); Cur.Dispose(); Normed.Dispose();
        }
    }

    private MtpAbsorbScratch? _mtpAbsorbScratch;

    /// <summary>
    /// Batched, KV-only absorb of S contiguous positions in ONE submit (issue #472) — see
    /// <see cref="MtpAbsorbDispatch"/>. Computes exactly the K/V rows <see cref="ForwardMtpCore"/>
    /// writes per token, for all S rows at once, and nothing past them: an absorbed step's output
    /// hidden is discarded, so its attention, O-projection and FFN are dead compute. Mirrors the CPU
    /// reference <c>Qwen3HybridDenseTransformerModel.AbsorbMtpBatched</c>.
    /// </summary>
    private void AbsorbMtpBatched(VulkanQwen3HybridDenseMtpWeights mtpHead, VulkanMtpState state,
                                  ReadOnlySpan<int> tokenIds, int firstPosition)
    {
        int s = tokenIds.Length;
        int hiddenSize = Config.HiddenSize;
        int numKvHeads = mtpHead.Attention.NumKvHeads;
        int headDim = Config.HeadDim;
        int kvStride = numKvHeads * headDim;
        float eps = Config.NormEpsilon;
        var attnW = mtpHead.Attention;

        state.BeginAbsorb(firstPosition, s);

        // Every (re)allocation happens BEFORE recording: a grow must invalidate the handle-keyed
        // descriptor caches, and that resets pools an open command buffer may still reference.
        bool resized = _state.EnsureCapacity(s);
        if (_mtpAbsorbScratch is null || _mtpAbsorbScratch.Rows < s)
        {
            _mtpAbsorbScratch?.Dispose();
            _mtpAbsorbScratch = MtpAbsorbScratch.Allocate(_device, s, hiddenSize);
            resized = true;
        }
        if (resized)
        {
            InvalidateDescriptorCaches();
        }
        var sc = _mtpAbsorbScratch;

        // Pairing (#469): token i goes with h_{p-1} — the carry for i == 0, captured row i-1 otherwise.
        int pairElems = checked(s * hiddenSize);
        if (_mtpCaptureScratch.Length < pairElems)
            _mtpCaptureScratch = new float[pairElems];
        var pair = _mtpCaptureScratch.AsSpan(0, pairElems);
        state.CopyAbsorbPairingRows(s, pair);
        _device.Upload((ReadOnlySpan<float>)pair, sc.Pair);

        Span<int> pos = s <= 256 ? stackalloc int[s] : new int[s];
        for (int i = 0; i < s; i++) pos[i] = firstPosition + i;
        UploadPositions(pos);

        long hiddenRowBytes = (long)hiddenSize * sizeof(float);

        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);

        // ── 1. Embed all S tokens into HiddenState rows [0, S) ──────────────
        if (mtpHead.EmbedTokensWeight is { } headEmbed)
        {
            // Head-local table: plain F32 row copies, NOT Hadamard-latent.
            for (int i = 0; i < s; i++)
                headEmbed.RecordRowCopy(cmdBuf, tokenIds[i], _state.HiddenState, (long)i * hiddenRowBytes);
        }
        else
        {
            // Trunk table: its gather handles packed PQ2_0 and the inverse Hadamard rotation.
            RecordEmbeddingGather(cmdBuf, tokenIds);
        }
        KernelSupport.TransferToComputeBarrier(cmdBuf);

        // ── 2. enorm / hnorm over S rows, interleaved into concat rows [e_i, h_i] ──
        _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, mtpHead.EnormWeight, sc.ENorm,
            rowCount: s, n: hiddenSize, eps: eps);
        _kernels.RmsNorm.Record(cmdBuf, sc.Pair, mtpHead.HnormWeight, sc.HNorm,
            rowCount: s, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToTransferBarrier(cmdBuf);

        for (int i = 0; i < s; i++)
        {
            ulong rowOff = (ulong)((long)i * hiddenRowBytes);
            ulong catOff = (ulong)((long)i * 2 * hiddenRowBytes);
            RecordCopyBufferRange(cmdBuf, sc.ENorm, sc.Concat, rowOff, catOff, (ulong)hiddenRowBytes);
            RecordCopyBufferRange(cmdBuf, sc.HNorm, sc.Concat, rowOff, catOff + (ulong)hiddenRowBytes,
                (ulong)hiddenRowBytes);
        }
        KernelSupport.TransferToComputeBarrier(cmdBuf);

        // ── 3. cur = eh_proj @ concat; normed = attn_norm(cur) ──────────────
        RecordMatmul(cmdBuf, mtpHead.EhProjWeight, mtpHead.EhProjDeviceQuantType,
            sc.Concat, sc.Cur,
            outputDim: mtpHead.EhProjOutputDim, inputDim: mtpHead.EhProjInputDim, seqLen: s);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        _kernels.RmsNorm.Record(cmdBuf, sc.Cur, mtpHead.AttnNormWeight, sc.Normed,
            rowCount: s, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        // ── 4. K/V projections, K-norm, RoPE on K ───────────────────────────
        RecordMatmul(cmdBuf, attnW.KWeight, attnW.KDeviceQuantType,
            sc.Normed, _state.K,
            outputDim: attnW.KOutputDim, inputDim: attnW.KInputDim, seqLen: s);
        RecordMatmul(cmdBuf, attnW.VWeight, attnW.VDeviceQuantType,
            sc.Normed, _state.V,
            outputDim: attnW.VOutputDim, inputDim: attnW.VInputDim, seqLen: s);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        _kernels.RmsNorm.Record(cmdBuf, _state.K, attnW.KNormWeight, _state.K,
            rowCount: s * numKvHeads, n: headDim, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        // The RoPE kernel always rotates a Q operand too; give it one head of the (dead) Q scratch.
        _kernels.RecordRopeNeoX(cmdBuf, _state.Q, _state.K, _state.PositionsBuffer,
            s, 1, numKvHeads, headDim, _ropeDim, _ropeTheta);

        // ── 5. One slab store into cache slots [firstPosition, firstPosition + S), in the head's KV format (#1141) ──
        RecordMtpKvStore(cmdBuf, state, firstPosition, s, kvStride, endOfSubmit: true);
        _submit.SubmitAndWait();

        state.EndAbsorb(firstPosition + s);
    }

    /// <summary>
    /// Stores <paramref name="rows"/> F32 K/V rows from the model's scratch (<c>_state.K</c> / <c>_state.V</c>) into the head's cache at
    /// rows <c>[firstRow, +rows)</c> in the head's storage (issue #1141): a plain copy for the F32 reference arm, else the F32 to F16
    /// convert kernel the trunk's own F16 cache is written with (so stored rows equal <see cref="Half"/>'s conversion). Includes the
    /// barriers on both sides; <paramref name="endOfSubmit"/> widens the trailing one to every consumer (absorb ends its submit).
    /// </summary>
    private void RecordMtpKvStore(nint cmdBuf, VulkanMtpState state, int firstRow, int rows, int kvStride, bool endOfSubmit)
    {
        if (state.Storage == VulkanKvStorage.F32)
        {
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            ulong rowBytes = (ulong)state.KvRowBytes;
            RecordCopyBufferRange(cmdBuf, _state.K, state.KeyCache, 0, (ulong)firstRow * rowBytes, (ulong)rows * rowBytes);
            RecordCopyBufferRange(cmdBuf, _state.V, state.ValueCache, 0, (ulong)firstRow * rowBytes, (ulong)rows * rowBytes);
            if (endOfSubmit) TransferToAllBarrier(cmdBuf); else KernelSupport.TransferToComputeBarrier(cmdBuf);
            return;
        }

        var writer = _kernels.EnsureNarrowKv(VulkanKvStorage.F16, Config.HeadDim).Writer;
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        long first = (long)firstRow * kvStride, count = (long)rows * kvStride;
        writer.RecordF32ToF16(cmdBuf, _state.K, state.KeyCache, first, count);
        writer.RecordF32ToF16(cmdBuf, _state.V, state.ValueCache, first, count);
        if (endOfSubmit) ComputeToAllBarrier(cmdBuf); else KernelSupport.ComputeToComputeBarrier(cmdBuf);
    }

    /// <summary><c>SHADER_WRITE → SHADER_READ | TRANSFER_READ | HOST_READ</c>: the F16 twin of <see cref="TransferToAllBarrier"/>.</summary>
    private static unsafe void ComputeToAllBarrier(nint cmdBuf)
    {
        var barrier = new VkMemoryBarrier
        {
            sType = VkStructureType.MemoryBarrier,
            srcAccessMask = VkAccessFlags.ShaderWrite,
            dstAccessMask = VkAccessFlags.ShaderRead | VkAccessFlags.TransferRead | VkAccessFlags.TransferWrite | VkAccessFlags.HostRead,
        };
        VulkanApi.vkCmdPipelineBarrier(
            cmdBuf,
            srcStageMask: VkPipelineStageFlags.ComputeShader,
            dstStageMask: VkPipelineStageFlags.ComputeShader | VkPipelineStageFlags.Transfer | VkPipelineStageFlags.Host,
            dependencyFlags: 0,
            memoryBarrierCount: 1, pMemoryBarriers: barrier,
            bufferMemoryBarrierCount: 0, pBufferMemoryBarriers: 0,
            imageMemoryBarrierCount: 0, pImageMemoryBarriers: 0);
    }

    /// <summary>
    /// <c>TRANSFER_WRITE → SHADER_READ | TRANSFER_READ | HOST_READ</c>: the absorb's last commands are
    /// the slab copies into the head's KV-cache, which the next draft step's attention reads (and a
    /// later absorb may overwrite). <see cref="KernelSupport"/> has no transfer-sourced edge to the host.
    /// </summary>
    private static unsafe void TransferToAllBarrier(nint cmdBuf)
    {
        var barrier = new VkMemoryBarrier
        {
            sType = VkStructureType.MemoryBarrier,
            srcAccessMask = VkAccessFlags.TransferWrite,
            dstAccessMask = VkAccessFlags.ShaderRead | VkAccessFlags.TransferRead | VkAccessFlags.TransferWrite | VkAccessFlags.HostRead,
        };
        VulkanApi.vkCmdPipelineBarrier(
            cmdBuf,
            srcStageMask: VkPipelineStageFlags.Transfer,
            dstStageMask: VkPipelineStageFlags.ComputeShader | VkPipelineStageFlags.Transfer | VkPipelineStageFlags.Host,
            dependencyFlags: 0,
            memoryBarrierCount: 1, pMemoryBarriers: barrier,
            bufferMemoryBarrierCount: 0, pBufferMemoryBarriers: 0,
            imageMemoryBarrierCount: 0, pImageMemoryBarriers: 0);
    }

    // A previously-disposed state's buffer handles can be recycled into this one's; invalidate the
    // kernels' descriptor caches once per new state (belt and braces alongside #467's eviction).
    private void BindMtpState(VulkanMtpState mtp)
    {
        if (ReferenceEquals(_lastMtpState, mtp))
            return;
        InvalidateDescriptorCaches();
        _lastMtpState = mtp;
    }

    /// <summary>
    /// Batch length up to which the LM head runs over <em>every</em> row, so <c>Forward</c> honours
    /// the <see cref="IModel"/> <c>[seq, vocab]</c> contract. Sized to
    /// <see cref="MtpDefaultMaxDraftSteps"/>: an MTP verify batch is K+1 rows (the last token plus
    /// K drafts) and needs a logit row per position, while a real prefill is orders of magnitude longer and only
    /// ever has its last row read.
    /// </summary>
    public const int MaxAllRowLogitsSeqLen = MtpDefaultMaxDraftSteps;

    /// <inheritdoc/>
    /// <remarks>
    /// The honest declaration of the deviation documented on <see cref="MaxAllRowLogitsSeqLen"/>.
    /// Without it, a caller that decides "does this backend return all rows?" from a short probe
    /// forward gets <see langword="true"/> here and then indexes rows that do not exist at real
    /// context lengths.
    /// </remarks>
    public int MaxAllRowLogitsLength => _allRowLogitsLimit;

    // Instance bound; defaults to the MTP verify-batch length and is widened on request (#564).
    private int _allRowLogitsLimit = MaxAllRowLogitsSeqLen;

    /// <inheritdoc/>
    public bool TrySetAllRowLogitsLimit(int maxSeqLen)
    {
        if (maxSeqLen > _allRowLogitsLimit)
            _allRowLogitsLimit = maxSeqLen;
        return _allRowLogitsLimit >= maxSeqLen;
    }

    /// <summary>
    /// Test hook for a same-process A/B (#471): when <see langword="true"/>, single-row logits
    /// (decode and MTP draft steps) go through a plain, write-combined host-visible buffer, the
    /// memory type used before #471, instead of the HOST_CACHED <c>_state.Logits</c>.
    /// </summary>
    internal static bool LogitsWriteCombinedOverride { get; set; }

    private VulkanDevice.Buffer? _wcLogits;

    /// <summary>The single-row logits buffer: <c>_state.Logits</c> unless the #471 A/B hook says otherwise.</summary>
    private VulkanDevice.Buffer SingleRowLogits
    {
        get
        {
            if (!LogitsWriteCombinedOverride)
                return _state.Logits;
            if (_wcLogits is null)
            {
                _wcLogits = _device.Allocate((long)Config.VocabSize * sizeof(float));
                // Same reasoning as EnsureMultiRowLogits: a recycled handle must not hit a stale set.
                InvalidateDescriptorCaches();
            }
            return _wcLogits;
        }
    }

    /// <summary>Lazily (re)allocates the multi-row logits buffer for <paramref name="rows"/> x <paramref name="vocab"/>.</summary>
    private VulkanDevice.Buffer EnsureMultiRowLogits(int rows, int vocab)
    {
        if (_multiRowLogits is not null && _multiRowLogitsRows >= rows)
            return _multiRowLogits;

        _multiRowLogits?.Dispose();
        _multiRowLogits = _device.AllocateHostReadback((long)rows * vocab * sizeof(float));
        _multiRowLogitsRows = rows;
        // A freed buffer handle can be recycled into this allocation, and every kernel here keys
        // its descriptor sets on the handle — invalidate all three caches so no stale set survives
        // into a dispatch that now means a different buffer. The FWHT and embed-gather kernels are
        // included even though neither binds this buffer: the handle we just freed could equally be
        // recycled into one of THEIR buffers on a later allocation.
        InvalidateDescriptorCaches();
        return _multiRowLogits;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Re-zeroes the model-owned Gated-DeltaNet state cache used by every forward that
    /// does not carry a caller-supplied per-sequence state container. Callers treating
    /// each forward as an independent sequence (perplexity windows) must call this
    /// between sequences — see issue #261.
    /// </remarks>
    public void ResetSequenceState()
    {
        _gdnCache.Reset();
        _rowSnapshotValidRows = 0;   // issue #473: snapshots no longer describe the state
        _pendingCommitRows = 0;      // #1194: nor is a read-only verify's commit owed to a state that is gone
    }

    /// <inheritdoc/>
    public bool RequiresPerSequenceState => true;

    /// <inheritdoc/>
    public bool SupportsThreadedSequenceState => true;

    /// <inheritdoc/>
    public IRecurrentSequenceState? CreateSequenceState() => CreateGdnStateCache();

    /// <inheritdoc/>
    public bool SupportsSequencePrefixSnapshot => true;

    /// <summary>KV prefix + GDN state copy captured by <see cref="SnapshotSequencePrefix"/>.</summary>
    private sealed class SequencePrefixSnapshot(VulkanNemotronHKvCache kv, VulkanGdnStateCache gdn, int length) : IDisposable
    {
        public VulkanNemotronHKvCache Kv { get; } = kv;
        public VulkanGdnStateCache Gdn { get; } = gdn;
        public int Length { get; } = length;
        public void Dispose() { Kv.Dispose(); Gdn.Dispose(); }
    }

    /// <inheritdoc/>
    public IDisposable? SnapshotSequencePrefix(IKvCache kvCache, IRecurrentSequenceState? state, int prefixLen)
    {
        if (kvCache is not VulkanNemotronHKvCache kv || state is not VulkanGdnStateCache gdn) return null;
        if (ReferenceEquals(gdn, _gdnCache)) FlushPendingCommit();
        var kvCopy = kv.SnapshotPrefix(prefixLen);
        return new SequencePrefixSnapshot(kvCopy, gdn.Clone(), prefixLen);
    }

    /// <inheritdoc/>
    public void RestoreSequencePrefix(IDisposable snapshot, IKvCache kvCache, IRecurrentSequenceState? state)
    {
        if (snapshot is not SequencePrefixSnapshot snap || kvCache is not VulkanNemotronHKvCache kv || state is not VulkanGdnStateCache gdn)
            throw new ArgumentException("Snapshot / KV cache / state are not this model's types.");
        kv.RestorePrefixFrom(snap.Kv, snap.Length);
        snap.Gdn.CopyTo(gdn);
        if (ReferenceEquals(gdn, _gdnCache))
            _rowSnapshotValidRows = _pendingCommitRows = 0;   // #1194: a pending verify commit belongs to the overwritten state
    }

    /// <summary>
    /// Admits every request's adapter before anything runs (#2143: each request is served with its own adapter, so a refusal never leaves earlier requests' recurrent state advanced),
    /// and rejects multi-sequence batches whose requests do not each carry their own GDN state.
    /// </summary>
    private void ValidateBatchRequests(IReadOnlyList<SequenceForwardRequest> requests)
    {
        for (int i = 0; i < requests.Count; i++)
        {
            if (requests[i].Adapter is { } requestAdapter)
                ValidateLoraAdapter(requestAdapter);
        }

        // Multi-seq dispatch without per-seq GDN state would silently corrupt the
        // model-owned recurrent state across sequences. Fail loudly instead.
        if (requests.Count >= 2)
        {
            for (int i = 0; i < requests.Count; i++)
            {
                if (requests[i].GdnState is null)
                    throw new ArgumentException(
                        $"Multi-seq ForwardBatch requires each SequenceForwardRequest to carry " +
                        $"its own GdnState (request index {i} has GdnState=null). The " +
                        "model-owned VulkanGdnStateCache is shared across all calls into this " +
                        "model instance, so a null slot in a multi-seq batch would leak GDN " +
                        "recurrent state across sequences. Construct one VulkanGdnStateCache " +
                        "per active sequence and assign it via SequenceForwardRequest.GdnState.",
                        nameof(requests));
            }
        }

    }

    /// <summary>
    /// Per-sequence <c>ForwardBatch</c>. Mirrors
    /// <see cref="VulkanQwen3MoeHybridTransformerModel.ForwardBatch"/>: the GDN scan
    /// threads one sequence's recurrent state through tokens in order and cannot
    /// share a dispatch across sequences, so this loops the per-seq
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IGdnState?)"/>
    /// using each request's own <see cref="SequenceForwardRequest.GdnState"/>.
    /// </summary>
    public IReadOnlyList<ITensor> ForwardBatch(
        IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        DrainReleasedLoraOnBasePath();   // #2143: a released adapter's staged copy goes under base-only traffic too
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0) return Array.Empty<ITensor>();

        ValidateBatchRequests(requests);

        var batchTaps = _tapState?.Registry.Current;
        AbortableTapKvGuard.RefuseAbortableBatch(batchTaps);   // abort of request i would leave 0..i-1 committed (#1920 I-6)
        bool tapped = batchTaps is not null;
        // The stacked batch forward has no adapter hook (the delta needs each row's own factors): a batch with any adapter-bearing request runs the serial per-sequence loop below,
        // whose Forward applies that request's adapter. Adapter-free batches keep the stacked path.
        bool anyAdapter = false;
        for (int i = 0; i < requests.Count; i++) anyAdapter |= requests[i].Adapter is not null;
        if (anyAdapter)
        {
            // #2131 review: the device memory of every upload the batch still needs (and the largest stage-1 scratch) is admitted before ANY request runs.
            var fmt = FactorFormatOverride ?? (_loraDefaultFormat ??= VulkanLoraAdapter.FormatFromEnvironment());
            long tmp = 0;
            foreach (var r in requests)
                if (r.Adapter is { } a && !LoraScale.IsZero(a)) tmp = Math.Max(tmp, (long)r.TokenIds.Length * a.Rank * LoraTmpElemBytes(fmt));
            VulkanLoraAdmission.AdmitBatch(_device, _loraCache, requests.Select(r => r.Adapter), fmt, LoraSiteContract, scratchBytes: Math.Max(0, tmp - _loraTmpBytes));
        }
        if (!anyAdapter && requests.Count >= 2 && BatchFuseEnabled && _prof is null && TotalRows(requests) >= BatchFuseMinRows)
        {
            // A hidden-state tap needs each sequence's own rows: the fused batched loop has no tap sites (#1920).
            if (!tapped) return ForwardBatchFused(requests);
            HiddenStateTapRegistry.PathCounters.AddPackedBatchFallback();
            VulkanHiddenStateTaps.LogOnce("fused-batch", "a hidden-state tap is attached: ForwardBatch runs per sequence instead of the fused batch.");
        }

        var results = new ITensor[requests.Count];
        int done = 0;
        try
        {
            for (int i = 0; i < requests.Count; i++)
            {
                var r = requests[i];
                if (tapped) _tapState!.SeqId = i;
                try
                {
                    results[i] = r.Adapter is null
                        ? Forward(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.GdnState)
                        : ForwardWithAdapter(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.Adapter, mtpState: null, gdnState: r.GdnState);
                    done++;
                }
                finally
                {
                    if (tapped) _tapState!.SeqId = 0;
                }
            }
        }
        catch
        {
            for (int d = 0; d < done; d++) results[d].Dispose();   // do not leak the completed requests' logits
            throw;
        }
        return results;
    }

    /// <summary>Opt-out for the fused batched forward (<c>DOTLLM_VK_BATCH_FUSE=0</c>): falls back to the serial per-sequence loop, which is the bit-identity oracle.</summary>
    private static bool BatchFuseEnabled =>
        !string.Equals(Environment.GetEnvironmentVariable("DOTLLM_VK_BATCH_FUSE"), "0", StringComparison.Ordinal);

    /// <summary>
    /// Smallest total row count worth stacking. Measured on Tev1-4B decode (one row per sequence, same-window interleaved, reference-checked):
    /// stacked vs the serial loop = 0.56x at 2 sequences, 0.79x at 3, 1.00x at 4, 1.18x at 5, 1.35x at 6, 1.71x at 8 -- below 5 rows the serial
    /// GEMVs win. Prefill rows always favour stacking (GEMM).
    /// </summary>
    private static int BatchFuseMinRows =>
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_BATCH_FUSE_MIN_ROWS"), out int mr) && mr > 0 ? mr : 5;

    private static int TotalRows(IReadOnlyList<SequenceForwardRequest> requests)
    {
        int n = 0;
        for (int i = 0; i < requests.Count; i++) n += requests[i].TokenIds.Length;
        return n;
    }

    // Stacked activations of the fused batch forward: the post-norm / token-mixing rows of every sequence (rows = sum of lengths).
    private VulkanDevice.Buffer? _batchNorm;
    private int _batchNormRows;
    private VulkanDevice.Buffer? _batchPositions;
    private int _batchPositionsRows;

    // Stacked GDN projection results (#689): [rows, convDim] qkv, [rows, vDim] z / scan output, [rows, nVHead] alpha / beta.
    private VulkanDevice.Buffer? _batchGdnQkv, _batchGdnZ, _batchGdnAlpha, _batchGdnBeta, _batchGdnOut;
    private int _batchGdnRows;

    /// <summary>Opt-out for stacking the GDN projections (<c>DOTLLM_VK_BATCH_FUSE_GDN=0</c>); the stacked FFN stays on.</summary>
    private static bool BatchFuseGdnEnabled =>
        !string.Equals(Environment.GetEnvironmentVariable("DOTLLM_VK_BATCH_FUSE_GDN"), "0", StringComparison.Ordinal);

    /// <summary>
    /// Fused batched forward (#687): the rows of every sequence are stacked so each dense-FFN GEMM streams its weights once for the whole
    /// batch instead of once per sequence (the Tev1-4B FFN is ~half of a prefill, and its GEMMs run at n = 61 when serial vs n = 488
    /// stacked). Token mixing stays per sequence: each GDN / attention layer copies its sequence's rows into the model's working
    /// <c>NormOutput</c>, runs the unchanged single-sequence recording against that sequence's own KV cache / GDN state, and copies the
    /// result back. Row-wise ops (norms, residual adds, FFN) run once over all rows. Every output row is computed by the same kernels as
    /// the serial path except the FFN GEMMs, whose n differs, so the result is equivalent rather than bit-identical.
    /// </summary>
    private IReadOnlyList<ITensor> ForwardBatchFused(IReadOnlyList<SequenceForwardRequest> requests)
    {
        int n = requests.Count;
        int hiddenSize = Config.HiddenSize;
        int intermediateSize = Config.IntermediateSize;
        int vocabSize = Config.VocabSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        float eps = Config.NormEpsilon;
        int maxSeq = Config.MaxSequenceLength;

        var offsets = new int[n + 1];
        var gdnCaches = new VulkanGdnStateCache[n];
        for (int i = 0; i < n; i++)
        {
            var r = requests[i];
            int len = r.TokenIds.Length;
            if (len == 0 || r.Positions.Length != len)
                throw new ArgumentException($"Request {i}: tokenIds must be non-empty and match positions.", nameof(requests));
            for (int j = 0; j < len; j++)
            {
                if ((uint)r.Positions.Span[j] >= (uint)maxSeq)
                    throw new ArgumentOutOfRangeException(nameof(requests), $"Position {r.Positions.Span[j]} exceeds max sequence length {maxSeq}.");
            }
            if (r.GdnState is not VulkanGdnStateCache vk || vk.NumGdnLayers != _gdnCache.NumGdnLayers)
                throw new ArgumentException($"Request {i}: GdnState must be a VulkanGdnStateCache of this model.", nameof(requests));
            gdnCaches[i] = vk;
            offsets[i + 1] = offsets[i] + len;
        }
        int sumN = offsets[n];

        // Head rows per sequence, exactly as the serial forward decides them.
        var headRowsOf = new int[n];
        int headTotal = 0;
        for (int i = 0; i < n; i++)
        {
            int len = offsets[i + 1] - offsets[i];
            headRowsOf[i] = len <= _allRowLogitsLimit ? len : 1;
            headTotal += headRowsOf[i];
        }

        // Every (re)allocation happens BEFORE recording: a grow invalidates the handle-keyed descriptor caches (resets pools an open
        // command buffer may still reference).
        bool resized = _state.EnsureCapacity(sumN);
        for (int i = 0; i < n; i++)
            resized |= PrepareKvCache(requests[i].KvCache, requests[i].Positions.Span);
        if (_batchNorm is null || _batchNormRows < sumN)
        {
            _batchNorm?.Dispose();
            _batchNorm = _device.AllocateDeviceLocal((long)sumN * hiddenSize * sizeof(float));
            _batchNormRows = sumN;
            resized = true;
        }
        if (_batchPositions is null || _batchPositionsRows < sumN)
        {
            _batchPositions?.Dispose();
            _batchPositions = _device.Allocate((long)sumN * sizeof(int));
            _batchPositionsRows = sumN;
            resized = true;
        }
        bool stackGdn = _hadamard is null && BatchFuseGdnEnabled;
        if (stackGdn && (_batchGdnQkv is null || _batchGdnRows < sumN))
        {
            _batchGdnQkv?.Dispose(); _batchGdnZ?.Dispose(); _batchGdnAlpha?.Dispose(); _batchGdnBeta?.Dispose(); _batchGdnOut?.Dispose();
            int convDimAll = (2 * _gdn.NKHead + _gdn.NVHead) * _gdn.DState;
            int vDimAll = _gdn.NVHead * _gdn.DState;
            _batchGdnQkv = _device.AllocateDeviceLocal((long)sumN * convDimAll * sizeof(float));
            _batchGdnZ = _device.AllocateDeviceLocal((long)sumN * vDimAll * sizeof(float));
            _batchGdnAlpha = _device.AllocateDeviceLocal((long)sumN * _gdn.NVHead * sizeof(float));
            _batchGdnBeta = _device.AllocateDeviceLocal((long)sumN * _gdn.NVHead * sizeof(float));
            _batchGdnOut = _device.AllocateDeviceLocal((long)sumN * vDimAll * sizeof(float));
            _batchGdnRows = sumN;
            resized = true;
        }
        if (resized)
            InvalidateDescriptorCaches();
        var logitsBuf = headTotal == 1 ? SingleRowLogits : EnsureMultiRowLogits(headTotal, vocabSize);
        var batchNorm = _batchNorm!;

        // Stacked token ids and positions.
        // Member arrays of exactly sumN ints (reallocated only when the stacked row count changes: a steady decode batch allocates nothing per step).
        if (_batchHostTokens.Length != sumN) { _batchHostTokens = new int[sumN]; _batchHostPositions = new int[sumN]; _batchHostRope = new int[sumN]; }
        var tokens = _batchHostTokens;
        var positionsAll = _batchHostPositions;
        for (int i = 0; i < n; i++)
        {
            requests[i].TokenIds.Span.CopyTo(tokens.AsSpan(offsets[i]));
            requests[i].Positions.Span.CopyTo(positionsAll.AsSpan(offsets[i]));
        }
        // #2073: rope positions are slot - the sequence's image rope delta (KV placement and attention masks keep the slot positions).
        var ropePositionsAll = _batchHostRope;
        for (int i = 0; i < n; i++)
            FillBatchRopePositions(requests[i].Positions.Span, requests[i].KvCache, ropePositionsAll.AsSpan(offsets[i], offsets[i + 1] - offsets[i]));
        _ropeMropeActive = false;
        _injectCount = 0;
        _device.Upload(MemoryMarshal.AsBytes(ropePositionsAll.AsSpan()), _batchPositions!);
        // #1434: a pending batched Gumbel draw replaces the logits readback with one token id per sequence (single-token rows only).
        var gumbelBatch = _pendingGumbelBatch;
        _pendingGumbelBatch = null;
        if (gumbelBatch is not null)
        {
            if (gumbelBatch.Length != n || headTotal != n || _gumbelRowsKernel is null || _gumbelRowIds is null || _gumbelRowParams is null)
                throw new InvalidOperationException("Batched device Gumbel draw requires one single-token request per draw and preallocated draw buffers.");
            var packed = new uint[n * 8];
            for (int i = 0; i < n; i++)
                GumbelArgMaxRowsKernel.PackRow(packed.AsSpan(i * 8, 8), gumbelBatch[i].Seed, gumbelBatch[i].TokenIndex, gumbelBatch[i].InvTemperature,
                    gumbelBatch[i].TopK, gumbelBatch[i].MinP);
            _device.Upload(MemoryMarshal.AsBytes(packed.AsSpan()), _gumbelRowParams);
        }

        var kinds = _layout.LayerKind;
        double batchAttentionGflops = 0;
        int batchKvEnd = 0;
        for (int i = 0; i < n; i++)
        {
            int len = offsets[i + 1] - offsets[i];
            int end = VulkanNemotronHKvCache.PositionsEnd(positionsAll.AsSpan(offsets[i], len));
            // Per sequence at its own length: a batch of short sequences still fills the GPU as a whole.
            batchAttentionGflops += VulkanPrefillSubmitBudget.AttentionGflops(len, end, numHeads, headDim);
            batchKvEnd = Math.Max(batchKvEnd, end);
        }
        var schedule = BeginSubmitSchedule(sumN, batchAttentionGflops);
        bool fuse = schedule.Fuse;
        bool open;
        long hiddenRowBytes = (long)hiddenSize * sizeof(float);

        // ── 1. Embedding of every row ─────────────────────────────────────────
        _submit.Begin();
        open = true;
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);
        RecordEmbeddingGather(cmdBuf, tokens);
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        if (!fuse) { _submit.SubmitAndWait(); open = false; }

        // ── 2. Layers ─────────────────────────────────────────────────────────
        var residualModifier = ResidualModifier;
        for (int layer = 0; layer < kinds.Length; layer++)
        {
            ref readonly var layerBuf = ref _weights.Layers[layer];
            schedule.LayerStarted(layer);
            if (open)
            {
                KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            }
            else
            {
                _submit.Begin();
                open = true;
                cmdBuf = _submit.CommandBuffer;
                KernelSupport.HostToComputeBarrier(cmdBuf);
            }

            // 2a. Stacked residual snapshot + attention-norm.
            RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.Residual, 0, 0, (ulong)((long)sumN * hiddenRowBytes));
            KernelSupport.TransferToComputeBarrier(cmdBuf);
            _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, layerBuf.AttnNormWeight, batchNorm,
                rowCount: sumN, n: hiddenSize, eps: eps);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);

            // 2b-pre. Stacked GDN projections: the four input GEMMs run once over every sequence's rows.
            bool gdnStacked = stackGdn && kinds[layer] == HybridLayerKind.GatedDeltaNet;
            if (gdnStacked)
            {
                var gw = layerBuf.Gdn!.Value;
                RecordMatmul(cmdBuf, gw.QkvWeight, gw.QkvDeviceQuantType, batchNorm, _batchGdnQkv!,
                    outputDim: gw.QkvOutputDim, inputDim: gw.QkvInputDim, seqLen: sumN);
                RecordMatmul(cmdBuf, gw.GateWeight, gw.GateDeviceQuantType, batchNorm, _batchGdnZ!,
                    outputDim: gw.GateOutputDim, inputDim: gw.GateInputDim, seqLen: sumN);
                RecordMatmul(cmdBuf, gw.AlphaWeight, gw.AlphaDeviceQuantType, batchNorm, _batchGdnAlpha!,
                    outputDim: gw.AlphaOutputDim, inputDim: gw.AlphaInputDim, seqLen: sumN);
                RecordMatmul(cmdBuf, gw.BetaWeight, gw.BetaDeviceQuantType, batchNorm, _batchGdnBeta!,
                    outputDim: gw.BetaOutputDim, inputDim: gw.BetaInputDim, seqLen: sumN);
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
            }

            // 2b. Token mixing, one sequence at a time against the model's working NormOutput.
            for (int i = 0; i < n; i++)
            {
                var r = requests[i];
                int len = offsets[i + 1] - offsets[i];
                ulong rowOff = (ulong)((long)offsets[i] * hiddenRowBytes);
                ulong bytes = (ulong)((long)len * hiddenRowBytes);

                KernelSupport.ComputeTransferFullBarrier(cmdBuf);
                if (gdnStacked)
                {
                    // This sequence's slices of the stacked projections become the single-sequence working buffers.
                    int convDimB = (2 * _gdn.NKHead + _gdn.NVHead) * _gdn.DState, vDimB = _gdn.NVHead * _gdn.DState;
                    int nvB = _gdn.NVHead, o = offsets[i];
                    RecordCopyBufferRange(cmdBuf, _batchGdnQkv!, _state.GdnQkvBuf,
                        (ulong)((long)o * convDimB * sizeof(float)), 0, (ulong)((long)len * convDimB * sizeof(float)));
                    RecordCopyBufferRange(cmdBuf, _batchGdnZ!, _state.GdnZBuf,
                        (ulong)((long)o * vDimB * sizeof(float)), 0, (ulong)((long)len * vDimB * sizeof(float)));
                    RecordCopyBufferRange(cmdBuf, _batchGdnAlpha!, _state.GdnAlphaBuf,
                        (ulong)((long)o * nvB * sizeof(float)), 0, (ulong)((long)len * nvB * sizeof(float)));
                    RecordCopyBufferRange(cmdBuf, _batchGdnBeta!, _state.GdnBetaBuf,
                        (ulong)((long)o * nvB * sizeof(float)), 0, (ulong)((long)len * nvB * sizeof(float)));
                }
                else
                {
                    RecordCopyBufferRange(cmdBuf, batchNorm, _state.NormOutput, rowOff, 0, bytes);
                }
                if (kinds[layer] != HybridLayerKind.GatedDeltaNet)
                {
                    // Rope reads the working PositionsBuffer; take this sequence's slice of the stacked positions.
                    RecordCopyBufferRange(cmdBuf, _batchPositions!, _state.PositionsBuffer,
                        (ulong)((long)offsets[i] * sizeof(int)), 0, (ulong)((long)len * sizeof(int)));
                }
                KernelSupport.TransferToComputeBarrier(cmdBuf);

                // The fused batch never slices its mixer (sliceProj stays false, so nothing submits mid-layer there and batchCmd cannot change); its FFN does slice.
                nint batchCmd = cmdBuf;
                if (kinds[layer] == HybridLayerKind.GatedDeltaNet)
                    RecordGdnLayer(ref batchCmd, layer, layerBuf.Gdn!.Value, len, eps, gdnCaches[i],
                        projectionsDone: gdnStacked, skipOutProj: gdnStacked);
                else
                    RecordFullAttnLayer(ref batchCmd, layer, layerBuf.Attention!.Value, len, r.Positions.Span,
                        numHeads, numKvHeads, headDim, r.KvCache);
                System.Diagnostics.Debug.Assert(batchCmd == cmdBuf, "the fused batch mixer must not submit mid-layer");

                KernelSupport.ComputeToTransferBarrier(cmdBuf);
                if (gdnStacked)
                {
                    int vDimB = _gdn.NVHead * _gdn.DState;
                    RecordCopyBufferRange(cmdBuf, _state.GdnOut, _batchGdnOut!, 0,
                        (ulong)((long)offsets[i] * vDimB * sizeof(float)), (ulong)((long)len * vDimB * sizeof(float)));
                }
                else
                {
                    RecordCopyBufferRange(cmdBuf, _state.NormOutput, batchNorm, 0, rowOff, bytes);
                }
            }
            KernelSupport.TransferToComputeBarrier(cmdBuf);
            if (gdnStacked)
            {
                // Stacked ssm_out projection back into the stacked token-mixing result.
                var gw = layerBuf.Gdn!.Value;
                RecordMatmul(cmdBuf, gw.OutWeight, gw.OutDeviceQuantType, _batchGdnOut!, batchNorm,
                    outputDim: gw.OutOutputDim, inputDim: gw.OutInputDim, seqLen: sumN);
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
            }

            // First residual add, then fan out to HiddenState and the FFN residual snapshot (same shape as the serial path).
            _kernels.Add.Record(cmdBuf, _state.Residual, batchNorm, _state.AddScratch, sumN * hiddenSize);
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.AddScratch, _state.HiddenState, 0, 0, (ulong)((long)sumN * hiddenRowBytes));
            RecordCopyBufferRange(cmdBuf, _state.AddScratch, _state.Residual, 0, 0, (ulong)((long)sumN * hiddenRowBytes));
            KernelSupport.TransferToComputeBarrier(cmdBuf);

            // 2c. Stacked dense FFN.
            _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, layerBuf.PostAttnNormWeight, batchNorm,
                rowCount: sumN, n: hiddenSize, eps: eps);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            RecordDenseFfn(ref cmdBuf, layer, layerBuf.Ffn, sumN, intermediateSize, batchNorm);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            _kernels.Add.Record(cmdBuf, _state.Residual, batchNorm, _state.AddScratch, sumN * hiddenSize);
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.AddScratch, _state.HiddenState, 0, 0, (ulong)((long)sumN * hiddenRowBytes));
            if (residualModifier is not null && residualModifier.AppliesTo(layer))
            {
                KernelSupport.ComputeTransferFullBarrier(cmdBuf);
                residualModifier.Record(cmdBuf, _state.HiddenState, layer, sumN, hiddenSize);
            }
            KernelSupport.ComputeToHostBarrier(cmdBuf);
            if (schedule.SubmitAfter(layer))
            {
                long submitStart = Stopwatch.GetTimestamp();
                _submit.SubmitAndWait();
                schedule.Submitted(Stopwatch.GetElapsedTime(submitStart).TotalSeconds);
                open = false;
            }
        }

        schedule.Finish(batchKvEnd);

        // ── 3. Final norm + LM head over each sequence's head rows ────────────
        if (open)
        {
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        }
        else
        {
            _submit.Begin();
            cmdBuf = _submit.CommandBuffer;
            KernelSupport.HostToComputeBarrier(cmdBuf);
        }
        int dstRow = 0;
        for (int i = 0; i < n; i++)
        {
            int srcRow = offsets[i + 1] - headRowsOf[i];
            RecordCopyBufferRange(cmdBuf, _state.HiddenState, batchNorm,
                (ulong)((long)srcRow * hiddenRowBytes), (ulong)((long)dstRow * hiddenRowBytes), (ulong)((long)headRowsOf[i] * hiddenRowBytes));
            dstRow += headRowsOf[i];
        }
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        _kernels.RmsNorm.Record(cmdBuf, batchNorm, _weights.OutputNormWeight, batchNorm,
            rowCount: headTotal, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        var headIn = batchNorm;
        if (_hadamard is { } headRot)
        {
            headIn = _state.HadamardScratch!;
            headRot.RecordForward(cmdBuf, batchNorm, headIn, headTotal, _weights.OutputInputDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }
        RecordHeadMatmul(ref cmdBuf, headIn, logitsBuf, headTotal);
        if (gumbelBatch is not null)
        {
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            _gumbelRowsKernel!.Record(cmdBuf, logitsBuf, _gumbelRowIds!, _gumbelRowParams!, n, vocabSize, vocabSize);
        }
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _submit.SubmitAndWait();

        if (gumbelBatch is not null)
        {
            if (_gumbelBatchHost.Length < n) _gumbelBatchHost = new int[Math.Max(n, 32)];
            _device.Download(_gumbelRowIds!, MemoryMarshal.Cast<int, float>(_gumbelBatchHost.AsSpan(0, n)));
            _gumbelBatchHostRows = n;
            return Array.Empty<ITensor>();
        }

        // ── 4. Download and split the logits ──────────────────────────────────
        var all = new float[checked(headTotal * vocabSize)];
        _device.Download(logitsBuf, all);
        var results = new ITensor[n];
        int row = 0;
        for (int i = 0; i < n; i++)
        {
            var t = UnmanagedTensor.Allocate(new TensorShape(headRowsOf[i], vocabSize), DType.Float32, deviceId: -1);
            unsafe
            {
                var dest = new Span<float>((void*)t.DataPointer, headRowsOf[i] * vocabSize);
                all.AsSpan(row * vocabSize, headRowsOf[i] * vocabSize).CopyTo(dest);
            }
            row += headRowsOf[i];
            results[i] = t;
        }
        return results;
    }

    // ── Dense SwiGLU FFN ─────────────────────────────────────────────────────

    /// <summary>Smallest prefill length that takes the F16-activation ffn-down path (the activation matrix must outgrow the cache).</summary>
    private static readonly int F16ActMinSeqLen =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_F16_ACT_MIN_N"), out int v) && v > 0 ? v : 384;

    /// <summary>The F16-activation GEMM for a down-projection quant, or null when that quant has none (or it needs a non-coopmat path).</summary>
    private CoopmatF16Gemm? F16ActivationGemmFor(QuantizationType qt, int inputDim)
        => Cm1For(qt, inputDim) is not null ? null : qt switch
        {
            QuantizationType.Q4_K when (inputDim % 256) == 0 => _kernels.MatMulQ4KGemmCoopmat?.F16Activation,
            QuantizationType.Q5_K when (inputDim % 256) == 0 => _kernels.MatMulQ5KGemmCoopmat?.F16Activation,
            QuantizationType.Q6_K when (inputDim % 256) == 0 => _kernels.MatMulQ6KGemmCoopmat?.F16Activation,
            QuantizationType.Q8_0 when (inputDim % 32) == 0 => _kernels.MatMulQ8GemmCoopmat?.F16Activation,
            _ => null,
        };

    /// <summary>
    /// Records the dense FFN for one layer, reading the post-FFN-norm activations
    /// from <c>NormOutput</c> and writing the down-projection back into it — the
    /// device mirror of <c>Qwen3HybridDenseTransformerModel.ForwardDenseFfnBody</c>.
    /// </summary>
    private void RecordDenseFfn(
        ref nint cmdBuf, int layer, in VulkanQwen3HybridDenseWeights.DenseFfnLayerBuffers ffn,
        int seqLen, int intermediateSize, VulkanDevice.Buffer? normIo = null)
    {
        // normIo: the stacked activation buffer of a fused batch forward (#687); null = the model's NormOutput.
        var nio = normIo ?? _state.NormOutput;
        // ffn_gate and ffn_up are both folded and share this input — one rotation serves both.
        var ffnIn = nio;
        if (_hadamard is { } ffnRot)
        {
            ffnIn = _state.HadamardScratch!;
            ffnRot.RecordForward(cmdBuf, nio, ffnIn, seqLen, ffn.GateInputDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Hadamard);
        }

        RecordSlicedMatmul(ref cmdBuf, ffn.GateWeight, ffn.GateDeviceQuantType,
            ffnIn, _state.FfnGate,
            outputDim: ffn.GateOutputDim, inputDim: ffn.GateInputDim, seqLen: seqLen);
        RecordSlicedMatmul(ref cmdBuf, ffn.UpWeight, ffn.UpDeviceQuantType,
            ffnIn, _state.FfnUp,
            outputDim: ffn.UpOutputDim, inputDim: ffn.UpInputDim, seqLen: seqLen);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (_currentLora is not null)   // LoRA (#2097): the adapter's input is the unrotated post-attn-norm activation
        {
            ApplyLoraVk(cmdBuf, layer, "gate_proj", nio, _state.FfnGate, seqLen, ffn.GateInputDim, ffn.GateOutputDim);
            ApplyLoraVk(cmdBuf, layer, "up_proj", nio, _state.FfnUp, seqLen, ffn.UpInputDim, ffn.UpOutputDim);
        }
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjFfn);

        // Wide-K down projection with large n: produce the SwiGLU result as F16 (half the activation traffic; numerically equivalent: the
        // GEMM stages B as F16 anyway) and run the F16-activation GEMM. See CoopmatF16Gemm for the measurements.
        int actElems = checked(seqLen * intermediateSize);
        if (_hadamard is null && _currentLora is null && seqLen >= F16ActMinSeqLen && ffn.DownInputDim >= CoopmatF16Gemm.MinK
            && (ffn.DownInputDim & 3) == 0 && _kernels.SwiGlu.HasF16Out
            && F16ActivationGemmFor(ffn.DownDeviceQuantType, ffn.DownInputDim) is { } downF16)
        {
            _kernels.SwiGlu.RecordF16Out(cmdBuf, _state.FfnGate, _state.FfnUp, _state.FfnSilu, actElems);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.FfnAct);
            if (_prof is not null) ProfNoteMatmul(ffn.DownDeviceQuantType, ffn.DownOutputDim, ffn.DownInputDim, seqLen);
            downF16.Record(cmdBuf, ffn.DownWeight, _state.FfnSilu, nio,
                m: ffn.DownOutputDim, k: ffn.DownInputDim, n: seqLen);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjFfn);
            return;
        }

        _kernels.SwiGlu.Record(cmdBuf, _state.FfnGate, _state.FfnUp, _state.FfnSilu,
            n: checked(seqLen * intermediateSize));
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.FfnAct);

        // Reusing the scratch is safe: the gate/up rotation above has been consumed by both GEMMs.
        var downIn = _state.FfnSilu;
        if (_hadamard is { } downRot)
        {
            downIn = _state.HadamardScratch!;
            downRot.RecordForward(cmdBuf, _state.FfnSilu, downIn, seqLen, ffn.DownInputDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Hadamard);
        }

        RecordSlicedMatmul(ref cmdBuf, ffn.DownWeight, ffn.DownDeviceQuantType,
            downIn, nio,
            outputDim: ffn.DownOutputDim, inputDim: ffn.DownInputDim, seqLen: seqLen);
        if (_currentLora is not null) ApplyLoraVk(cmdBuf, layer, "down_proj", _state.FfnSilu, nio, seqLen, ffn.DownInputDim, ffn.DownOutputDim);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjFfn);
    }

    // ── Token-mixing path: Gated DeltaNet ────────────────────────────────────

    /// <summary>
    /// Records the GDN token-mixing forward for one layer. Identical graph to
    /// <see cref="VulkanQwen3MoeHybridTransformerModel"/>'s — the two architectures
    /// share the token-mixing sublayer verbatim. Mirrors the CPU
    /// <c>Qwen3HybridDenseTransformerModel.ForwardGdnBody</c>.
    /// </summary>
    private void RecordGdnLayer(
        ref nint cmdBuf, int absoluteLayerIdx, VulkanQwen3MoeHybridWeights.GdnLayerBuffers gdnW,
        int seqLen, float eps, VulkanGdnStateCache gdnCache, bool projectionsDone = false, bool skipOutProj = false, bool sliceProj = false)
    {
        // projectionsDone / skipOutProj (#689): the fused batch forward runs the four input projections and the output projection ONCE over
        // the stacked rows of every sequence, and copies this sequence's slices into GdnQkvBuf / GdnZBuf / GdnAlphaBuf / GdnBetaBuf before
        // the call; with skipOutProj the gated scan output is left in GdnOut for the caller to stack.
        int nVHead = _gdn.NVHead;
        int nKHead = _gdn.NKHead;
        int dState = _gdn.DState;
        int dConv = _gdn.DConv;
        int convDim = (2 * nKHead + nVHead) * dState;
        int vDim = nVHead * dState;
        int kDim = nKHead * dState;
        int gdnOrdinal = _gdnLayerOrdinal[absoluteLayerIdx];

        var convStateBuf = gdnCache.GetConvStateBuffer(gdnOrdinal);
        var gdnStateBuf = gdnCache.GetGdnStateBuffer(gdnOrdinal);

        // Issue #473/#1194: a read-only verify (every row recorded; the GDN and conv state are left to the commit).
        int snapRows = _rowSnapshotRequestRows > 0 && ReferenceEquals(gdnCache, _gdnCache)
            ? Math.Min(_rowSnapshotRequestRows, seqLen)
            : 0;

        if (!projectionsDone)
        {
            // ── 1. Projections ───────────────────────────────────────────────────
            // Only attn_qkv and attn_gate are folded; ssm_alpha and ssm_beta below deliberately keep
            // reading the UNROTATED NormOutput, which is why the rotation goes to a separate buffer.
            var gdnProjIn = _state.NormOutput;
            if (_hadamard is { } gdnRot)
            {
                gdnProjIn = _state.HadamardScratch!;
                gdnRot.RecordForward(cmdBuf, _state.NormOutput, gdnProjIn, seqLen, gdnW.QkvInputDim);
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
                ProfMark(cmdBuf, VulkanOpProfiler.Cat.Hadamard);
            }

            RecordMixerMatmul(ref cmdBuf, sliceProj, gdnW.QkvWeight, gdnW.QkvDeviceQuantType,
                gdnProjIn, _state.GdnQkvBuf,
                outputDim: gdnW.QkvOutputDim, inputDim: gdnW.QkvInputDim, seqLen: seqLen);
            RecordMixerMatmul(ref cmdBuf, sliceProj, gdnW.GateWeight, gdnW.GateDeviceQuantType,
                gdnProjIn, _state.GdnZBuf,
                outputDim: gdnW.GateOutputDim, inputDim: gdnW.GateInputDim, seqLen: seqLen);
            RecordMixerMatmul(ref cmdBuf, sliceProj, gdnW.AlphaWeight, gdnW.AlphaDeviceQuantType,
                _state.NormOutput, _state.GdnAlphaBuf,
                outputDim: gdnW.AlphaOutputDim, inputDim: gdnW.AlphaInputDim, seqLen: seqLen);
            RecordMixerMatmul(ref cmdBuf, sliceProj, gdnW.BetaWeight, gdnW.BetaDeviceQuantType,
                _state.NormOutput, _state.GdnBetaBuf,
                outputDim: gdnW.BetaOutputDim, inputDim: gdnW.BetaInputDim, seqLen: seqLen);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            if (_currentLora is not null)   // LoRA (#2097): the adapter's input is the unrotated attn_norm output
            {
                ApplyLoraVk(cmdBuf, absoluteLayerIdx, "in_proj_qkv", _state.NormOutput, _state.GdnQkvBuf, seqLen, gdnW.QkvInputDim, gdnW.QkvOutputDim);
                ApplyLoraVk(cmdBuf, absoluteLayerIdx, "in_proj_z", _state.NormOutput, _state.GdnZBuf, seqLen, gdnW.GateInputDim, gdnW.GateOutputDim);
                ApplyLoraVk(cmdBuf, absoluteLayerIdx, "in_proj_a", _state.NormOutput, _state.GdnAlphaBuf, seqLen, gdnW.AlphaInputDim, gdnW.AlphaOutputDim);
                ApplyLoraVk(cmdBuf, absoluteLayerIdx, "in_proj_b", _state.NormOutput, _state.GdnBetaBuf, seqLen, gdnW.BetaInputDim, gdnW.BetaOutputDim);
            }
        }
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjGdn);

        // ── 2. Fused on-device decay g and sigmoid(β) ─────────────────────────
        _kernels.GdnDecay.Record(cmdBuf, _state.GdnAlphaBuf, gdnW.DtBiasDevice, gdnW.ADevice,
            seqLen: seqLen, nVHead: nVHead);
        _kernels.SigmoidInplace.Record(cmdBuf, _state.GdnBetaBuf, n: seqLen * nVHead);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.GdnPre);

        // ── 3. Conv1d + SiLU ────────────────────────────────────────────────────
        long convStateBytes = (long)(dConv - 1) * convDim * sizeof(float);
        long convDimBytes = (long)convDim * sizeof(float);
        // Issue #695: for real prefills (>= 8 rows) one fused pass reads the conv state and the qkv rows directly (no [state | qkv]
        // concatenation copy), applies SiLU, and writes GdnConvInput; the new conv state is the last (dConv-1) qkv rows. Bit-identical to the
        // copy + conv + SiLU chain below, which short forwards (decode, verify) and DOTLLM_VK_GDN_CONV_FUSED=0 keep.
        var convOut = _state.GdnQkvBuf;
        if (_kernels.GdnConvSilu is { } fusedConv && seqLen >= 8 && dConv >= 2 && dConv <= GdnConvSiluF32Kernel.MaxConvWidth && snapRows == 0)
        {
            fusedConv.Record(cmdBuf, convStateBuf, _state.GdnQkvBuf, gdnW.Conv1dWeight, gdnW.Conv1dBias, _state.GdnConvInput,
                dConv: dConv, channels: convDim, seqLen: seqLen);
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.GdnQkvBuf, convStateBuf,
                srcOffset: (ulong)((long)(seqLen - (dConv - 1)) * convDimBytes), dstOffset: 0, size: (ulong)convStateBytes);
            KernelSupport.TransferToComputeBarrier(cmdBuf);
            convOut = _state.GdnConvInput;
        }
        else
        {
            // ConvInput = [convState (DConv-1 rows) | qkvBuf (seqLen rows)]
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            if (convStateBytes > 0)
            {
                RecordCopyBufferRange(cmdBuf, convStateBuf, _state.GdnConvInput,
                    srcOffset: 0, dstOffset: 0, size: (ulong)convStateBytes);
            }
            // The qkv rows are contiguous in both buffers, so the whole [seqLen, convDim] block is one copy (was seqLen copies).
            RecordCopyBufferRange(cmdBuf, _state.GdnQkvBuf, _state.GdnConvInput,
                srcOffset: 0, dstOffset: (ulong)((long)(dConv - 1) * convDimBytes), size: (ulong)((long)seqLen * convDimBytes));
            KernelSupport.TransferToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.CopyFanout);
            ProfNote("copy_gdn_conv_input", m: convDim, k: dConv, n: seqLen);

            _kernels.Conv1dCausal.Record(cmdBuf, _state.GdnConvInput, gdnW.Conv1dWeight, gdnW.Conv1dBias,
                _state.GdnQkvBuf, dConv: dConv, channels: convDim, seqLen: seqLen);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);

            _kernels.SiluInplace.Record(cmdBuf, _state.GdnQkvBuf, n: seqLen * convDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.GdnPre);

            // Save the trailing (dConv-1) rows of the PRE-SiLU ConvInput back to
            // convState — same offset pattern as the MoE hybrid and VulkanNemotronH.
            if (convStateBytes > 0)
            {
                KernelSupport.ComputeToTransferBarrier(cmdBuf);
                ulong saveSrc = (ulong)((long)seqLen * convDimBytes);
                if (snapRows == 0)   // a read-only verify leaves the conv state to the commit
                {
                    RecordCopyBufferRange(cmdBuf, _state.GdnConvInput, convStateBuf,
                        srcOffset: saveSrc, dstOffset: 0, size: (ulong)convStateBytes);
                }
                // Issue #473/#1194: the conv window after row t is ConvInput rows t+1 .. t+dConv-1, so all of them lie in rows
                // 1 .. snapRows+dConv-2: one copy.
                if (snapRows > 0)
                {
                    RecordCopyBufferRange(cmdBuf, _state.GdnConvInput, _rowSnapConv!,
                        srcOffset: (ulong)convDimBytes, dstOffset: (ulong)RowSnapConvOffset(gdnOrdinal, 0),
                        size: (ulong)((long)RowSnapConvRows(snapRows) * convDimBytes));
                }
                KernelSupport.TransferToComputeBarrier(cmdBuf);
            }

        }

        // ── 4. De-interleave Q/K/V and L2-normalise Q and K ──────────────────
        // GdnQkvBuf layout per token: [Q(kDim) | K(kDim) | V(vDim)]
        if (_kernels.GdnQkvSplit is { } qkvSplit)
        {
            qkvSplit.RecordGdnQkvSplit(cmdBuf, convOut, _state.GdnQBuf, _state.GdnKBuf, _state.GdnVBuf, seqLen, kDim, vDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }
        else
        {
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        long kDimBytes = (long)kDim * sizeof(float);
        long vDimBytes = (long)vDim * sizeof(float);
        for (int t = 0; t < seqLen; t++)
        {
            ulong rowBase = (ulong)((long)t * convDimBytes);
            RecordCopyBufferRange(cmdBuf, convOut, _state.GdnQBuf,
                srcOffset: rowBase, dstOffset: (ulong)((long)t * kDimBytes), size: (ulong)kDimBytes);
            RecordCopyBufferRange(cmdBuf, convOut, _state.GdnKBuf,
                srcOffset: rowBase + (ulong)kDimBytes, dstOffset: (ulong)((long)t * kDimBytes), size: (ulong)kDimBytes);
            RecordCopyBufferRange(cmdBuf, convOut, _state.GdnVBuf,
                srcOffset: rowBase + (ulong)(2 * kDimBytes), dstOffset: (ulong)((long)t * vDimBytes), size: (ulong)vDimBytes);
        }
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        }
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.CopyFanout);
        ProfNote("copy_gdn_qkv_split", m: kDim, k: vDim, n: seqLen);

        _kernels.GdnL2Normalize.Record(cmdBuf, _state.GdnQBuf, totalHeads: seqLen * nKHead, dState: dState, eps: 1e-6f);
        _kernels.GdnL2Normalize.Record(cmdBuf, _state.GdnKBuf, totalHeads: seqLen * nKHead, dState: dState, eps: 1e-6f);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.GdnPre);

        // ── 5. GDN scan — single multi-token dispatch ────────────────────────
        if (snapRows > 0)
        {
            // Issue #1194: record the scan inputs the commit replays into the untouched live state.
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            RecordRowRecs(cmdBuf, gdnOrdinal, snapRows, toRecord: true);
            KernelSupport.TransferToComputeBarrier(cmdBuf);
        }
        _kernels.GdnScanMultiToken.Record(cmdBuf,
            state: gdnStateBuf,
            q: _state.GdnQBuf, k: _state.GdnKBuf, v: _state.GdnVBuf,
            g: _state.GdnAlphaBuf, beta: _state.GdnBetaBuf,
            output: _state.GdnOut,
            seqLen: seqLen, nVHead: nVHead, nKHead: nKHead, dState: dState, writeState: snapRows == 0);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.GdnScanCore);   // #445 sub-bucket
        ProfNote("gdn_scan_multitoken", m: nVHead, k: dState, n: seqLen);

        // ── 6. Per-head RMSNorm × silu(z) gate (fused) ───────────────────────
        _kernels.GdnPostScanGate.Record(cmdBuf,
            gdnOut: _state.GdnOut, z: _state.GdnZBuf, ssmNormWeight: gdnW.SsmNormWeight,
            seqLen: seqLen, nVHead: nVHead, dState: dState, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.GdnPostGate);   // #445 sub-bucket

        if (skipOutProj) return;

        // ── 7. ssm_out projection back into NormOutput ───────────────────────
        // The one site taking the value-head permutation: the fold was computed in grouped
        // [dState, rep, nKHead] order while the scan emits tiled order.
        var ssmOutIn = _state.GdnOut;
        if (_hadamard is { } outRot)
        {
            ssmOutIn = _state.HadamardScratch!;
            outRot.RecordForward(cmdBuf, _state.GdnOut, ssmOutIn, seqLen, gdnW.OutInputDim,
                permuteGdnValueHeads: true);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Hadamard);
        }

        RecordMixerMatmul(ref cmdBuf, sliceProj, gdnW.OutWeight, gdnW.OutDeviceQuantType,
            ssmOutIn, _state.NormOutput,
            outputDim: gdnW.OutOutputDim, inputDim: gdnW.OutInputDim, seqLen: seqLen);
        if (_currentLora is not null) ApplyLoraVk(cmdBuf, absoluteLayerIdx, "out_proj", _state.GdnOut, _state.NormOutput, seqLen, gdnW.OutInputDim, gdnW.OutOutputDim);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjGdn);
    }

    // ── Token-mixing path: full GQA attention ────────────────────────────────

    /// <summary>
    /// Records the full-attention forward for one layer. Q+Gate are fused in
    /// <c>attn_q</c> at output width <c>2 * nQ * headDim</c>; we de-interleave per
    /// head before QK-norm, RoPE and attention.
    /// </summary>
    private void RecordFullAttnLayer(
        ref nint cmdBuf, int absoluteLayerIdx, VulkanQwen3MoeHybridWeights.FullAttnLayerBuffers attnW,
        int seqLen, ReadOnlySpan<int> positions,
        int numHeads, int numKvHeads, int headDim, IKvCache? kvCache, bool sliceProj = false)
    {
        int qElems = numHeads * headDim;
        int qgElems = 2 * qElems;

        // 1. Fused Q+Gate projection.
        // attn_q / attn_k / attn_v are all folded and share this input, so one rotation serves the
        // three. HadamardScratch is untouched between here and the K/V projections below.
        var attnProjIn = _state.NormOutput;
        if (_hadamard is { } attnRot)
        {
            attnProjIn = _state.HadamardScratch!;
            attnRot.RecordForward(cmdBuf, _state.NormOutput, attnProjIn, seqLen, attnW.QInputDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Hadamard);
        }

        RecordMixerMatmul(ref cmdBuf, sliceProj, attnW.QWeight, attnW.QDeviceQuantType,
            attnProjIn, _state.QGateScratch,
            outputDim: attnW.QOutputDim, inputDim: attnW.QInputDim, seqLen: seqLen);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (_currentLora is not null) ApplyLoraVk(cmdBuf, absoluteLayerIdx, "q_proj", _state.NormOutput, _state.QGateScratch, seqLen, attnW.QInputDim, attnW.QOutputDim);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjAttn);

        // 2. De-interleave per head into Q and Gate scratch buffers.
        //    Per token row: [Q_h0, Gate_h0, Q_h1, Gate_h1, ...] each headDim wide.
        if (_kernels.QGateDeinterleave is { } qgSplit)
        {
            qgSplit.RecordQGateDeinterleave(cmdBuf, _state.QGateScratch, _state.Q, _state.GateScratch, seqLen, numHeads, headDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }
        else
        {
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        long headBytes = (long)headDim * sizeof(float);
        long qRowBytes = (long)qElems * sizeof(float);
        long qgRowBytes = (long)qgElems * sizeof(float);
        for (int t = 0; t < seqLen; t++)
        {
            ulong qgRowBase = (ulong)((long)t * qgRowBytes);
            ulong qRowBase = (ulong)((long)t * qRowBytes);
            for (int h = 0; h < numHeads; h++)
            {
                ulong qgHeadOff = qgRowBase + (ulong)(h * 2 * headBytes);
                ulong qHeadOff = qRowBase + (ulong)(h * headBytes);
                RecordCopyBufferRange(cmdBuf, _state.QGateScratch, _state.Q,
                    srcOffset: qgHeadOff, dstOffset: qHeadOff, size: (ulong)headBytes);
                RecordCopyBufferRange(cmdBuf, _state.QGateScratch, _state.GateScratch,
                    srcOffset: qgHeadOff + (ulong)headBytes, dstOffset: qHeadOff, size: (ulong)headBytes);
            }
        }
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        }
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.CopyFanout);
        ProfNote("copy_qgate_deinterleave", m: numHeads, k: headDim, n: seqLen);

        // 3. K and V projections.
        RecordMixerMatmul(ref cmdBuf, sliceProj, attnW.KWeight, attnW.KDeviceQuantType,
            attnProjIn, _state.K,
            outputDim: attnW.KOutputDim, inputDim: attnW.KInputDim, seqLen: seqLen);
        RecordMixerMatmul(ref cmdBuf, sliceProj, attnW.VWeight, attnW.VDeviceQuantType,
            attnProjIn, _state.V,
            outputDim: attnW.VOutputDim, inputDim: attnW.VInputDim, seqLen: seqLen);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (_currentLora is not null)
        {
            ApplyLoraVk(cmdBuf, absoluteLayerIdx, "k_proj", _state.NormOutput, _state.K, seqLen, attnW.KInputDim, attnW.KOutputDim);
            ApplyLoraVk(cmdBuf, absoluteLayerIdx, "v_proj", _state.NormOutput, _state.V, seqLen, attnW.VInputDim, attnW.VOutputDim);
        }
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjAttn);

        // 4. QK-norm — per-head RMSNorm with attn_q_norm / attn_k_norm weights.
        _kernels.RmsNorm.Record(cmdBuf, _state.Q, attnW.QNormWeight, _state.Q,
            rowCount: seqLen * numHeads, n: headDim, eps: Config.NormEpsilon);
        _kernels.RmsNorm.Record(cmdBuf, _state.K, attnW.KNormWeight, _state.K,
            rowCount: seqLen * numKvHeads, n: headDim, eps: Config.NormEpsilon);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Norm);

        // 5. RoPE — NeoX pair pattern over the first ropeDim of each head, mirroring
        //    the CPU reference's choice so device output matches CPU output.
        if (_ropeMropeActive)   // #2073: prefill rows that include image rows rotate on their (t, y, x) grid positions
            _mropeKernel!.Record(cmdBuf, _state.Q, _state.K, _mropePos!, _mropeAxisBuf!, seqLen, numHeads, numKvHeads, headDim, _ropeDim, _ropeTheta);
        else
            _kernels.RecordRopeNeoX(cmdBuf, _state.Q, _state.K, _state.PositionsBuffer,
                seqLen, numHeads, numKvHeads, headDim, _ropeDim, _ropeTheta);

        // 6. Attention.
        VulkanDevice.Buffer kSrc, vSrc;
        int seqKv, positionOffset;
        VulkanNarrowKvAttentionKernels? narrow = null;   // issue #1102: a narrow cache is read by its own kernel twins
        if (kvCache is VulkanNemotronHKvCache vkCache)
        {
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.AttnRope);      // #445 sub-bucket
            narrow = vkCache.Storage == VulkanKvStorage.F32 ? null : _kernels.EnsureNarrowKv(vkCache.Storage, headDim);
            vkCache.RecordUpdate(cmdBuf, _state.K, _state.V, positions, seqLen, absoluteLayerIdx, narrow?.Writer);
            if (narrow is null) KernelSupport.TransferToComputeBarrier(cmdBuf);
            else KernelSupport.ComputeToComputeBarrier(cmdBuf);   // the F16 rows are written by a compute kernel
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.AttnKvUpdate);  // #445 sub-bucket
            kSrc = vkCache.GetKeysBuffer(absoluteLayerIdx);
            vSrc = vkCache.GetValuesBuffer(absoluteLayerIdx);
            seqKv = vkCache.CurrentLength;
            positionOffset = positions[0];
        }
        else
        {
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.AttnRope);      // #445 sub-bucket
            kSrc = _state.K;
            vSrc = _state.V;
            seqKv = seqLen;
            positionOffset = 0;
        }

        var splitKvAttention = narrow is null ? _kernels.SplitKvAttention : narrow.SplitKvAttention;
        var flashAttentionCoopmat = narrow is null ? _kernels.FlashAttentionCoopmat : narrow.FlashAttentionCoopmat;
        var flashAttention = narrow is null ? _kernels.FlashAttention : narrow.FlashAttention;
        var attention = narrow is null ? _kernels.Attention : narrow.Attention;
        var gqaFlash = seqLen > 1 ? _kernels.EnsureGqaFlash(narrow?.Storage ?? VulkanKvStorage.F32, headDim) : null;
        if (splitKvAttention is not null && seqLen == 1
            && headDim <= VulkanSplitKvAttentionKernel.MaxHeadDim
            && VulkanSplitKvAttentionKernel.WouldSplit(seqKv, numHeads))
        {
            // Decode: split the KV range across many workgroups (Flash-Decoding).
            // Engages from seqKv >= 17 with the shipping heuristic (issue #331);
            // only seqKv <= 16 falls through to the per-token kernel.
            ProfNote("attn_splitkv", m: numHeads, k: headDim, n: seqKv);
            splitKvAttention.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0);
        }
        else if (gqaFlash is not null && gqaFlash.CanDispatch(headDim, numHeads, numKvHeads))
        {
            // Issue #441: GQA-grouped tiled prefill (one K/V tile load per KV head for all its query heads).
            ProfNote(gqaFlash.IsCoopmat ? "attn_flash_gqa_cm" : "attn_flash_gqa", m: numHeads, k: headDim, n: seqKv);
            gqaFlash.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset);
        }
        else if (flashAttentionCoopmat is not null && seqLen > 1 && headDim <= flashAttentionCoopmat.SupportedMaxHeadDim)
        {
            ProfNote("attn_flash_cm", m: numHeads, k: headDim, n: seqKv);
            flashAttentionCoopmat.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0);
        }
        else if (flashAttention is not null && seqLen > 1 && headDim <= flashAttention.SupportedMaxHeadDim)
        {
            ProfNote("attn_flash", m: numHeads, k: headDim, n: seqKv);
            flashAttention.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0);
        }
        else
        {
            ProfNote("attn_naive", m: numHeads, k: headDim, n: seqKv);
            if (seqLen > 1)
                VulkanAttentionFallbackDiagnostics.ReportNaivePrefill("Qwen3HybridDense", seqLen, seqKv, headDim);
            attention.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0);
        }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.AttnCore);      // #445 sub-bucket

        // 7. Apply sigmoid(gate) element-wise to attention output.
        _kernels.SigmoidGateMul.Record(cmdBuf, _state.AttnOutput, _state.GateScratch,
            nTotal: seqLen * qElems);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.AttnGate);      // #445 sub-bucket

        // 8. Output projection.
        // Shares the 6144 sign vector with ssm_out but takes NO value-head permutation.
        var oProjIn = _state.AttnOutput;
        if (_hadamard is { } oRot)
        {
            oProjIn = _state.HadamardScratch!;
            oRot.RecordForward(cmdBuf, _state.AttnOutput, oProjIn, seqLen, attnW.OInputDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Hadamard);
        }

        RecordMixerMatmul(ref cmdBuf, sliceProj, attnW.OWeight, attnW.ODeviceQuantType,
            oProjIn, _state.NormOutput,
            outputDim: attnW.OOutputDim, inputDim: attnW.OInputDim, seqLen: seqLen);
        if (_currentLora is not null) ApplyLoraVk(cmdBuf, absoluteLayerIdx, "o_proj", _state.AttnOutput, _state.NormOutput, seqLen, attnW.OInputDim, attnW.OOutputDim);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjAttn);
    }

    // ── Recurrent-state checkpoint (issue #287 / #435) ───────────────────────

    /// <inheritdoc/>
    /// <remarks>
    /// Needed by speculative decoding: the batched verify forward advances the Gated-DeltaNet
    /// recurrence for every drafted token before accept/reject is known, and a pure sequential
    /// recurrence has no position addressing to undo a rejected token's contribution the way
    /// <see cref="IKvCache"/> rollback does. Without this pair, MTP self-speculation on Vulkan
    /// would silently corrupt the trunk's GDN state on every partial rejection — the acceptance
    /// rate would look healthy while the output drifted away from greedy decoding.
    /// </remarks>
    public bool SupportsRecurrentStateCheckpoint => true;

    /// <inheritdoc/>
    /// <remarks>
    /// Snapshots are pooled (one spare): a speculative decoder takes one per round, and allocating
    /// a fresh set of per-layer device buffers each time (96 on Bonsai 2) cost more than the copy.
    /// Disposing the returned checkpoint hands its buffers back for the next round.
    /// </remarks>
    public object? CheckpointRecurrentState()
    {
        FlushPendingCommit();
        VulkanGdnStateCache snapshot = Interlocked.Exchange(ref _spareGdnCheckpoint, null)
            ?? _gdnCache.CloneGeometry();
        _gdnCache.CopyTo(snapshot);
        return new PooledGdnCheckpoint(this, snapshot);
    }

    /// <inheritdoc/>
    public void RestoreRecurrentState(object? checkpoint)
    {
        switch (checkpoint)
        {
            case null:
                return;
            case PooledGdnCheckpoint pooled:
                pooled.Snapshot.CopyTo(_gdnCache);
                _rowSnapshotValidRows = _pendingCommitRows = 0;   // issue #473 / #1194
                return;
            case VulkanGdnStateCache snapshot:
                snapshot.CopyTo(_gdnCache);
                _rowSnapshotValidRows = _pendingCommitRows = 0;   // issue #473 / #1194
                return;
            default:
                throw new ArgumentException(
                    $"{GetType().Name}.RestoreRecurrentState expects a checkpoint from CheckpointRecurrentState; " +
                    $"got {checkpoint.GetType().Name}.",
                    nameof(checkpoint));
        }
    }

    /// <inheritdoc/>
    public long RecurrentStateCheckpointBytes => _gdnCache.AllocatedBytes;

    private VulkanGdnStateCache? _spareGdnCheckpoint;
    private bool _disposed;

    /// <summary>A pooled GDN snapshot; disposing returns its buffers to the owning model.</summary>
    private sealed class PooledGdnCheckpoint(VulkanQwen3HybridDenseTransformerModel owner, VulkanGdnStateCache snapshot)
        : IDisposable
    {
        private VulkanGdnStateCache? _snapshot = snapshot;

        public VulkanGdnStateCache Snapshot
            => _snapshot ?? throw new ObjectDisposedException(nameof(PooledGdnCheckpoint));

        public void Dispose()
        {
            var s = Interlocked.Exchange(ref _snapshot, null);
            if (s is null) return;
            if (owner._disposed || Interlocked.CompareExchange(ref owner._spareGdnCheckpoint, s, null) is not null)
                s.Dispose();
        }
    }

    // ── Per-row recurrent snapshots (issue #473) ─────────────────────────────


    /// <summary>IQ1/IQ2/IQ3 prefill: dequantise to F16 scratch + F16 coopmat GEMM (#621). Null when disabled or unsupported.</summary>
    private IqF16PrefillMatmul? _iqF16Prefill;
    // Issue #1194: no copy of the GDN state at all. The verify's scan reads the live state and never writes it (nor the conv state);
    // _rowRec keeps the scan inputs of every verify row ([layer][q | k | v | g | beta][row]) and _rowSnapConv the ConvInput rows every
    // row's conv window lies in ([layer][rows + dConv - 2][convDim]). The accepted rows are replayed into the live state in place, at
    // the head of the next forward's command buffer (no extra submit).
    private VulkanDevice.Buffer? _rowRec;
    private VulkanDevice.Buffer? _rowSnapConv;
    private int _rowSnapCapacity;
    private int _rowSnapshotRequestRows;   // > 0 only while ForwardWithRecurrentSnapshots runs
    private int _rowSnapshotValidRows;     // rows the last such forward recorded that a rollback may still pick; 0 = none
    private int _pendingCommitRows;        // rows of the last read-only verify still to replay into the live state; 0 = none

    /// <summary>Device bytes currently held by the per-row snapshot scratch (issues #473, #1194).</summary>
    public long RecurrentRowSnapshotBytes => _rowSnapCapacity == 0 ? 0 : RowSnapshotBytes(_rowSnapCapacity).Total;

    /// <inheritdoc/>
    /// <remarks>
    /// Read-only verify (#1194): the verify forward leaves the GDN and conv state untouched and records each row's scan inputs and the
    /// conv windows. A rollback to row r (or, without one, every row) is replayed into the live state in place by the shipping
    /// multi-token scan at the head of the next forward, so the state is bit-identical to the one the scan itself would have left. No
    /// state copy; ~2 MiB per row on Bonsai 2 27B. Needs a scan arm that holds the state in registers or LDS (the default).
    /// </remarks>
    public bool SupportsRecurrentRowSnapshots => _gdnCache.NumGdnLayers > 0 && _kernels.GdnScanMultiToken.SupportsReadOnly;

    /// <inheritdoc/>
    public ITensor ForwardWithRecurrentSnapshots(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                                                 int deviceId, IKvCache? kvCache, IMtpState? mtpState)
        => ForwardWithRecurrentSnapshots(tokenIds, positions, deviceId, kvCache, adapter: null, mtpState);

    /// <inheritdoc/>
    public bool SupportsVerifyFastPathsWithAdapter => true;

    /// <summary>Test mutants (#2291): true drops the adapter in that verify forward (row snapshots / device Gumbel). Always false in production.</summary>
    internal bool DropAdapterInSnapshotForward { get; set; }
    /// <inheritdoc cref="DropAdapterInSnapshotForward"/>
    internal bool DropAdapterInGumbelForward { get; set; }

    /// <summary>Counters (#2291): verify forwards of each fast kind that ran under a non-null adapter.</summary>
    internal int AdapterSnapshotForwards { get; private set; }
    /// <inheritdoc cref="AdapterSnapshotForwards"/>
    internal int AdapterGumbelForwards { get; private set; }

    /// <inheritdoc/>
    /// <remarks>#2291: the adapter-applied trunk's scan inputs and conv windows are what is recorded, so the replay at the next forward (or on a rollback) commits the adapted state.</remarks>
    public ITensor ForwardWithRecurrentSnapshots(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                                                 int deviceId, IKvCache? kvCache, ILoraAdapter? adapter, IMtpState? mtpState)
    {
        if (adapter is not null) AdapterSnapshotForwards++;
        if (DropAdapterInSnapshotForward) adapter = null;
        if (!SupportsRecurrentRowSnapshots)
            throw new NotSupportedException($"{GetType().Name}: the GDN scan arm cannot run read-only (SupportsRecurrentRowSnapshots=false).");
        int rows = tokenIds.Length;
        // Before Forward opens any command buffer: growing the scratch invalidates descriptor sets (and frees the pending records).
        if (rows > _rowSnapCapacity) FlushPendingCommit();
        EnsureRowSnapshotCapacity(rows);
        _rowSnapshotRequestRows = rows;
        ITensor logits;
        try
        {
            logits = ForwardWithAdapter(tokenIds, positions, deviceId, kvCache, adapter, mtpState);
        }
        finally
        {
            _rowSnapshotRequestRows = 0;
        }
        _rowSnapshotValidRows = rows;
        _pendingCommitRows = rows;   // every row accepted unless a rollback says otherwise
        return logits;
    }

    /// <inheritdoc/>
    public void RestoreRecurrentStateToRow(int row)
    {
        if ((uint)row >= (uint)_rowSnapshotValidRows)
            throw new InvalidOperationException(
                $"No recurrent snapshot for row {row}: the last ForwardWithRecurrentSnapshots recorded " +
                $"{_rowSnapshotValidRows} row(s), or a later forward invalidated them.");
        _pendingCommitRows = row + 1;   // replayed at the next forward's head
        _rowSnapshotValidRows = 0;
    }

    /// <summary>
    /// Records the replay of the first <paramref name="rows"/> recorded verify rows into the untouched live state: each GDN layer's conv
    /// window after row <c>rows - 1</c>, then the shipping multi-token scan over the staged inputs (its output is scratch).
    /// </summary>
    private void RecordCommitRows(nint cmdBuf, int rows)
    {
        long convBytes = (long)_gdnCache.ConvStateElements * sizeof(float);
        int nVHead = _gdn.NVHead, nKHead = _gdn.NKHead, dState = _gdn.DState;
        KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        if (convBytes > 0)
        {
            for (int l = 0; l < _gdnCache.NumGdnLayers; l++)
                RecordCopyBufferRange(cmdBuf, _rowSnapConv!, _gdnCache.GetConvStateBuffer(l),
                    srcOffset: (ulong)RowSnapConvOffset(l, rows - 1), dstOffset: 0, size: (ulong)convBytes);
        }
        for (int l = 0; l < _gdnCache.NumGdnLayers; l++)
        {
            if (l > 0) KernelSupport.ComputeToTransferBarrier(cmdBuf);   // the previous layer's scan has read the staging buffers
            RecordRowRecs(cmdBuf, l, rows, toRecord: false);
            KernelSupport.TransferToComputeBarrier(cmdBuf);
            _kernels.GdnScanMultiToken.Record(cmdBuf,
                state: _gdnCache.GetGdnStateBuffer(l),
                q: _state.GdnQBuf, k: _state.GdnKBuf, v: _state.GdnVBuf,
                g: _state.GdnAlphaBuf, beta: _state.GdnBetaBuf,
                output: _state.GdnOut,
                seqLen: rows, nVHead: nVHead, nKHead: nKHead, dState: dState);
        }
        KernelSupport.ComputeTransferFullBarrier(cmdBuf);
    }

    /// <summary>Runs a pending read-only verify commit in its own submit (for callers that read the state outside a forward).</summary>
    private void FlushPendingCommit()
    {
        if (_pendingCommitRows == 0) return;
        int rows = _pendingCommitRows;
        _pendingCommitRows = 0;
        _rowSnapshotValidRows = 0;
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        RecordCommitRows(ctx.CommandBuffer, rows);
        ctx.SubmitAndWait();
    }

    private void EnsureRowSnapshotCapacity(int rows)
    {
        if (rows <= _rowSnapCapacity) return;
        FreeRowSnapshots();
        var bytes = RowSnapshotBytes(rows);
        _rowRec = _device.AllocateDeviceLocal(Math.Max(bytes.Rec, 4));
        _rowSnapConv = _device.AllocateDeviceLocal(Math.Max(bytes.Conv, 4));
        _rowSnapCapacity = rows;
        // Freed handles can be recycled into the new buffers (or into any kernel's later
        // allocations) — invalidate every cache, as EnsureMultiRowLogits does. No command buffer
        // is open here.
        InvalidateDescriptorCaches();
    }

    private void FreeRowSnapshots()
    {
        _rowRec?.Dispose();
        _rowSnapConv?.Dispose();
        _rowRec = _rowSnapConv = null;
        _rowSnapCapacity = 0;
        _rowSnapshotValidRows = 0;
        _pendingCommitRows = 0;
    }

    /// <summary>Device bytes of each snapshot buffer for <paramref name="rows"/> recorded rows.</summary>
    private (long Rec, long Conv, long Total) RowSnapshotBytes(int rows)
    {
        int layers = _gdnCache.NumGdnLayers;
        long r = (long)layers * rows * RowRecFloatsPerRow * sizeof(float);
        long c = (long)layers * RowSnapConvRows(rows) * RowConvDim * sizeof(float);
        return (r, c, r + c);
    }

    private int RowConvDim => (2 * _gdn.NKHead + _gdn.NVHead) * _gdn.DState;

    /// <summary>ConvInput rows the conv windows of <paramref name="rows"/> snapshot rows span: rows 1 .. rows + dConv - 2.</summary>
    private int RowSnapConvRows(int rows) => _gdn.DConv > 1 ? rows + _gdn.DConv - 2 : 0;

    /// <summary>Byte offset in <see cref="_rowSnapConv"/> of GDN layer <paramref name="gdnOrdinal"/>'s conv window after row <paramref name="row"/>.</summary>
    private long RowSnapConvOffset(int gdnOrdinal, int row)
        => ((long)gdnOrdinal * RowSnapConvRows(_rowSnapCapacity) + row) * RowConvDim * sizeof(float);

    private int RowRecFloatsPerRow => 2 * _gdn.NKHead * _gdn.DState + _gdn.NVHead * _gdn.DState + 2 * _gdn.NVHead;

    /// <summary>
    /// Records copies between the forward's scan-input buffers (q, k, v, g, beta) and GDN layer <paramref name="gdnOrdinal"/>'s
    /// region of <see cref="_rowRec"/>, rows 0 .. <paramref name="rows"/>-1: into the record, or back out of it for a replay.
    /// </summary>
    private void RecordRowRecs(nint cmdBuf, int gdnOrdinal, int rows, bool toRecord)
    {
        int kDim = _gdn.NKHead * _gdn.DState, vDim = _gdn.NVHead * _gdn.DState, nV = _gdn.NVHead;
        long off = (long)gdnOrdinal * _rowSnapCapacity * RowRecFloatsPerRow * sizeof(float);
        Span<(VulkanDevice.Buffer Buf, int Width)> parts =
        [
            (_state.GdnQBuf, kDim), (_state.GdnKBuf, kDim), (_state.GdnVBuf, vDim), (_state.GdnAlphaBuf, nV), (_state.GdnBetaBuf, nV),
        ];
        foreach (var (buf, width) in parts)
        {
            ulong size = (ulong)((long)rows * width * sizeof(float));
            if (toRecord)
                RecordCopyBufferRange(cmdBuf, buf, _rowRec!, srcOffset: 0, dstOffset: (ulong)off, size: size);
            else
                RecordCopyBufferRange(cmdBuf, _rowRec!, buf, srcOffset: (ulong)off, dstOffset: 0, size: size);
            off += (long)_rowSnapCapacity * width * sizeof(float);
        }
    }

    // ── MTP ("NextN") self-speculative decoding — issue #435 ─────────────────

    /// <inheritdoc/>
    public bool SupportsMtp => _mtpHead is not null || _dflash is not null;

    /// <summary>
    /// Default MTP KV-cache depth, matching the CPU and CUDA hosts so a state created here holds
    /// the same number of autoregressive draft steps.
    /// </summary>
    public const int MtpDefaultMaxDraftSteps = 16;

    /// <inheritdoc/>
    /// <remarks>
    /// Sized for the MTP head's own attention — the MTP block is a normal full-attention layer —
    /// with a device-resident, position-indexed KV-cache of <see cref="MtpDefaultMaxSequenceLength"/>
    /// positions (issue #469).
    /// </remarks>
    public IMtpState? CreateMtpState() => CreateMtpState(MtpDefaultMaxSequenceLength);

    /// <inheritdoc/>
    public IMtpState? CreateMtpState(int maxSequenceLength)
    {
        if (_dflash is not null)
            return new DFlashMtpState(_dflash);   // an attached DFlash drafter takes the MTP slot (#1175)
        if (_mtpHead is null)
            return null;
        return new VulkanMtpState(_device,
            hiddenSize: Config.HiddenSize,
            numKvHeads: _mtpHead.Attention.NumKvHeads,
            headDim: Config.HeadDim,
            maxSteps: maxSequenceLength);   // F16 head KV (the trunk's own default; never F32 unless DOTLLM_VULKAN_MTP_KV=f32, #1141)
    }

    /// <summary>
    /// Default MTP KV-cache depth, in sequence positions, for <see cref="CreateMtpState()"/> —
    /// the head's cache is indexed by position and absorbs the whole sequence (issue #469).
    /// </summary>
    public const int MtpDefaultMaxSequenceLength = 4096;

    /// <inheritdoc/>
    public ITensor ForwardMtp(IMtpState state, int tokenId, int position)
    {
        ArgumentNullException.ThrowIfNull(state);
        if (state is DFlashMtpState dflash)
            return ForwardDFlashDraft(dflash, tokenId, position);
        if (_mtpHead is not { } mtpHead)
            throw new NotSupportedException(
                $"{nameof(VulkanQwen3HybridDenseTransformerModel)} has no MTP head loaded (SupportsMtp=false).");
        if (state is not VulkanMtpState mtp)
            throw new ArgumentException(
                $"VulkanQwen3HybridDenseTransformerModel requires a VulkanMtpState; got {state.GetType().Name}.",
                nameof(state));
        if ((uint)tokenId >= (uint)Config.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(tokenId), $"Token id {tokenId} is out of range.");
        if ((uint)position >= (uint)Config.MaxSequenceLength)
            throw new ArgumentOutOfRangeException(nameof(position),
                $"Position {position} exceeds max sequence length {Config.MaxSequenceLength}.");

        BindMtpState(mtp);
        return ForwardMtpCore(mtpHead, mtp, tokenId, position, computeLogits: true)!;
    }

    /// <summary>
    /// Lazily-allocated device scratch for <see cref="ForwardMtpCore"/> — one row each, since the
    /// MTP head always runs a single token per call. Everything wider (Q/K/V, the FFN triple) is
    /// borrowed from the trunk's own forward scratch, which is sized for at least one row and is
    /// never live across an <c>ForwardMtp</c> call (the trunk re-gathers its embeddings at the
    /// start of every <c>Forward</c>).
    /// </summary>
    private sealed class MtpScratch : IDisposable
    {
        public required VulkanDevice.Buffer ENorm { get; init; }       // [hidden]
        public required VulkanDevice.Buffer HNorm { get; init; }       // [hidden]
        public required VulkanDevice.Buffer Concat { get; init; }      // [2 * hidden]
        public required VulkanDevice.Buffer Cur { get; init; }         // [hidden]
        public required VulkanDevice.Buffer Residual { get; init; }    // [hidden]
        public required VulkanDevice.Buffer Normed { get; init; }      // [hidden]
        public required VulkanDevice.Buffer AddOut { get; init; }      // [hidden]
        public required VulkanDevice.Buffer NormedHead { get; init; }  // [hidden]

        public static MtpScratch Allocate(VulkanDevice device, int hiddenSize)
        {
            long h = (long)hiddenSize * sizeof(float);
            return new MtpScratch
            {
                ENorm = device.AllocateDeviceLocal(h),
                HNorm = device.AllocateDeviceLocal(h),
                Concat = device.AllocateDeviceLocal(2 * h),
                Cur = device.AllocateDeviceLocal(h),
                Residual = device.AllocateDeviceLocal(h),
                Normed = device.AllocateDeviceLocal(h),
                AddOut = device.AllocateDeviceLocal(h),
                NormedHead = device.AllocateDeviceLocal(h),
            };
        }

        public void Dispose()
        {
            ENorm.Dispose(); HNorm.Dispose(); Concat.Dispose(); Cur.Dispose();
            Residual.Dispose(); Normed.Dispose(); AddOut.Dispose(); NormedHead.Dispose();
        }
    }

    /// <summary>
    /// Records one MTP head autoregressive draft step. Operation order mirrors the CPU reference
    /// (<c>Qwen3HybridDenseTransformerModel.ForwardMtpCore</c>) exactly:
    /// <list type="number">
    ///   <item><c>h_norm = RMSNorm(pendingHidden, nextn.hnorm)</c>, <c>e_norm = RMSNorm(embed(tokenId), nextn.enorm)</c>.</item>
    ///   <item><c>cur = eh_proj @ concat(e_norm, h_norm)</c> — this is the attention sub-block's residual.</item>
    ///   <item>Gated full attention over the MTP head's OWN tiny KV-cache (seqQ=1, seqKv=step+1), residual-added.</item>
    ///   <item>Dense SwiGLU FFN, residual-added — the result seeds this state's NEXT call.</item>
    ///   <item><c>shared_head_norm</c> (or the trunk's <c>output_norm</c>) then <c>shared_head_head</c>
    ///         (or the trunk's own LM head) to logits.</item>
    /// </list>
    /// </summary>
    /// <remarks>
    /// <b>Hadamard fold.</b> The MTP block's own projections are never rotated (validated at load —
    /// they are absent from <c>prism.hadamard.weight_names</c>). The two FALLBACK tensors are a
    /// different matter: the trunk's <c>token_embd.weight</c> is Hadamard-latent and its
    /// <c>output.weight</c> is folded, so when the checkpoint ships no head-local
    /// <c>nextn.embed_tokens</c> / <c>nextn.shared_head_head</c> — which is what Bonsai 2's MTP
    /// pack does — those two sites take the same rotations the trunk's own embedding lookup and
    /// lm_head take. Getting this wrong is silent: the draft tokens come out plausible but
    /// uncorrelated, and the acceptance rate collapses to noise.
    /// </remarks>
    private ITensor? ForwardMtpCore(VulkanQwen3HybridDenseMtpWeights mtpHead, VulkanMtpState state,
                                    int tokenId, int position, bool computeLogits)
    {
        int hiddenSize = Config.HiddenSize;
        int vocabSize = Config.VocabSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = mtpHead.Attention.NumKvHeads;
        int headDim = Config.HeadDim;
        int qElems = numHeads * headDim;
        int kvStride = numKvHeads * headDim;
        int intermediateSize = mtpHead.Ffn.GateOutputDim;
        float eps = Config.NormEpsilon;

        // Position-indexed head KV-cache (issue #469): slot p holds the pair (h_{p-1}, x_p).
        if (state.CurrentLength > position)
            state.Rollback(position);
        else if (state.CurrentLength < position)
            throw new InvalidOperationException(
                $"MTP step at position {position} but the MTP KV-cache only covers {state.CurrentLength} " +
                "positions. Every trunk Forward of the sequence must pass the MTP state so the head " +
                "absorbs it (prefill included).");
        int step = position;
        if (step >= state.MaxSteps)
            throw new InvalidOperationException(
                $"VulkanMtpState KV-cache exhausted at position {position} (MaxSteps={state.MaxSteps}). " +
                "Create the state with CreateMtpState(maxSequenceLength) covering the whole sequence.");

        _state.EnsureCapacity(1);
        _mtpScratch ??= MtpScratch.Allocate(_device, hiddenSize);
        var sc = _mtpScratch;

        long hiddenRowBytes = (long)hiddenSize * sizeof(float);
        var attnW = mtpHead.Attention;

        // RoPE reads the position from the shared positions buffer.
        Span<int> posOne = stackalloc int[1];
        posOne[0] = position;
        // Resolved before recording: the A/B hook may allocate and invalidate descriptor caches.
        var logitsBuf = computeLogits ? SingleRowLogits : null;
        if (computeLogits) ProfBeginMtpStep();
        UploadPositions(posOne);

        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);
        ProfBeginSubmit(cmdBuf);

        // ── 1. Embed the predicted-from token into HiddenState row 0 ─────────
        if (mtpHead.EmbedTokensWeight is { } headEmbed)
        {
            // Head-local table: plain F32 row copy, and NOT Hadamard-latent.
            headEmbed.RecordRowCopy(cmdBuf, tokenId, _state.HiddenState, 0);
            KernelSupport.TransferToComputeBarrier(cmdBuf);
        }
        else
        {
            // Trunk table — reuse the trunk's own gather, which already handles both the packed
            // PQ2_0 dispatch and the inverse Hadamard rotation a latent table needs.
            Span<int> oneToken = stackalloc int[1];
            oneToken[0] = tokenId;
            RecordEmbeddingGather(cmdBuf, oneToken);
            KernelSupport.TransferToComputeBarrier(cmdBuf);
        }
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Embed);

        // ── 2. enorm / hnorm, concatenated ───────────────────────────────────
        _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, mtpHead.EnormWeight, sc.ENorm,
            rowCount: 1, n: hiddenSize, eps: eps);
        _kernels.RmsNorm.Record(cmdBuf, state.PendingHidden, mtpHead.HnormWeight, sc.HNorm,
            rowCount: 1, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Norm);

        RecordCopyBufferRange(cmdBuf, sc.ENorm, sc.Concat, 0, 0, (ulong)hiddenRowBytes);
        RecordCopyBufferRange(cmdBuf, sc.HNorm, sc.Concat, 0, (ulong)hiddenRowBytes, (ulong)hiddenRowBytes);
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Resid);

        // ── 3. cur = eh_proj @ concat — the attention sub-block's residual ────
        RecordMatmul(cmdBuf, mtpHead.EhProjWeight, mtpHead.EhProjDeviceQuantType,
            sc.Concat, sc.Cur,
            outputDim: mtpHead.EhProjOutputDim, inputDim: mtpHead.EhProjInputDim, seqLen: 1);
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.MtpEhProj);
        RecordCopyBufferRange(cmdBuf, sc.Cur, sc.Residual, 0, 0, (ulong)hiddenRowBytes);
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Resid);

        // ── 4. Attention sub-block (seqQ=1 against the head's own KV-cache) ───
        _kernels.RmsNorm.Record(cmdBuf, sc.Cur, mtpHead.AttnNormWeight, sc.Normed,
            rowCount: 1, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Norm);

        RecordMatmul(cmdBuf, attnW.QWeight, attnW.QDeviceQuantType,
            sc.Normed, _state.QGateScratch,
            outputDim: attnW.QOutputDim, inputDim: attnW.QInputDim, seqLen: 1);
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjAttn);

        // De-interleave the fused Q+Gate row: [Q_h0, Gate_h0, Q_h1, Gate_h1, ...].
        long headBytes = (long)headDim * sizeof(float);
        for (int h = 0; h < numHeads; h++)
        {
            ulong qgHeadOff = (ulong)(h * 2 * headBytes);
            ulong qHeadOff = (ulong)(h * headBytes);
            RecordCopyBufferRange(cmdBuf, _state.QGateScratch, _state.Q, qgHeadOff, qHeadOff, (ulong)headBytes);
            RecordCopyBufferRange(cmdBuf, _state.QGateScratch, _state.GateScratch,
                qgHeadOff + (ulong)headBytes, qHeadOff, (ulong)headBytes);
        }
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.CopyFanout);

        RecordMatmul(cmdBuf, attnW.KWeight, attnW.KDeviceQuantType,
            sc.Normed, _state.K,
            outputDim: attnW.KOutputDim, inputDim: attnW.KInputDim, seqLen: 1);
        RecordMatmul(cmdBuf, attnW.VWeight, attnW.VDeviceQuantType,
            sc.Normed, _state.V,
            outputDim: attnW.VOutputDim, inputDim: attnW.VInputDim, seqLen: 1);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjAttn);

        _kernels.RmsNorm.Record(cmdBuf, _state.Q, attnW.QNormWeight, _state.Q,
            rowCount: numHeads, n: headDim, eps: eps);
        _kernels.RmsNorm.Record(cmdBuf, _state.K, attnW.KNormWeight, _state.K,
            rowCount: numKvHeads, n: headDim, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Norm);

        _kernels.RecordRopeNeoX(cmdBuf, _state.Q, _state.K, _state.PositionsBuffer,
            1, numHeads, numKvHeads, headDim, _ropeDim, _ropeTheta);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.AttnRope);

        // Append this step's K/V into the MTP head's own tiny cache (in its F16 / F32-reference format, #1141), then attend
        // causally over everything drafted so far in this round — NOT the trunk's KV-cache.
        RecordMtpKvStore(cmdBuf, state, step, 1, kvStride, endOfSubmit: false);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.AttnKvUpdate);

        var headAttention = state.Storage == VulkanKvStorage.F32
            ? _kernels.Attention : _kernels.EnsureNarrowKv(VulkanKvStorage.F16, headDim).Attention;
        headAttention.Record(cmdBuf, _state.Q, state.KeyCache, state.ValueCache, _state.AttnOutput,
            seqQ: 1, seqKv: step + 1,
            numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
            positionOffset: step, slidingWindow: 0);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.AttnCore);

        _kernels.SigmoidGateMul.Record(cmdBuf, _state.AttnOutput, _state.GateScratch, nTotal: qElems);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.AttnGate);

        RecordMatmul(cmdBuf, attnW.OWeight, attnW.ODeviceQuantType,
            _state.AttnOutput, sc.Cur,
            outputDim: attnW.OOutputDim, inputDim: attnW.OInputDim, seqLen: 1);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjAttn);

        _kernels.Add.Record(cmdBuf, sc.Residual, sc.Cur, sc.AddOut, hiddenSize);
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        RecordCopyBufferRange(cmdBuf, sc.AddOut, sc.Residual, 0, 0, (ulong)hiddenRowBytes);
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Resid);

        // ── 5. Dense SwiGLU FFN sub-layer ────────────────────────────────────
        _kernels.RmsNorm.Record(cmdBuf, sc.AddOut, mtpHead.PostAttnNormWeight, sc.Normed,
            rowCount: 1, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Norm);

        RecordMatmul(cmdBuf, mtpHead.Ffn.GateWeight, mtpHead.Ffn.GateDeviceQuantType,
            sc.Normed, _state.FfnGate,
            outputDim: mtpHead.Ffn.GateOutputDim, inputDim: mtpHead.Ffn.GateInputDim, seqLen: 1);
        RecordMatmul(cmdBuf, mtpHead.Ffn.UpWeight, mtpHead.Ffn.UpDeviceQuantType,
            sc.Normed, _state.FfnUp,
            outputDim: mtpHead.Ffn.UpOutputDim, inputDim: mtpHead.Ffn.UpInputDim, seqLen: 1);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjFfn);

        _kernels.SwiGlu.Record(cmdBuf, _state.FfnGate, _state.FfnUp, _state.FfnSilu, n: intermediateSize);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.FfnAct);

        RecordMatmul(cmdBuf, mtpHead.Ffn.DownWeight, mtpHead.Ffn.DownDeviceQuantType,
            _state.FfnSilu, sc.Cur,
            outputDim: mtpHead.Ffn.DownOutputDim, inputDim: mtpHead.Ffn.DownInputDim, seqLen: 1);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.ProjFfn);

        _kernels.Add.Record(cmdBuf, sc.Residual, sc.Cur, sc.AddOut, hiddenSize);

        if (!computeLogits)
        {
            // Absorb: only the KV row mattered; the caller seeds the next step from a trunk row.
            KernelSupport.ComputeToHostBarrier(cmdBuf);
            _submit.SubmitAndWait();
            state.Advance();
            return null;
        }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Resid);

        // ── 6. Shared LM head ────────────────────────────────────────────────
        var headNormWeight = mtpHead.SharedHeadNormWeight ?? _weights.OutputNormWeight;
        _kernels.RmsNorm.Record(cmdBuf, sc.AddOut, headNormWeight, sc.NormedHead,
            rowCount: 1, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Norm);

        // The next chained draft step pairs this step's hidden state with the token it predicts.
        // llama.cpp chains the head's `h_nextn` — AFTER shared_head_norm (issue #469).
        RecordCopyBufferRange(cmdBuf, sc.NormedHead, state.PendingHidden, 0, 0, (ulong)hiddenRowBytes);
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Resid);

        VulkanDevice.Buffer headWeight;
        QuantizationType headQt;
        int headOutputDim, headInputDim;
        if (mtpHead.SharedHeadHeadWeight is { } localHead)
        {
            headWeight = localHead;
            headQt = mtpHead.SharedHeadHeadDeviceQuantType;
            headOutputDim = mtpHead.SharedHeadHeadOutputDim;
            headInputDim = mtpHead.SharedHeadHeadInputDim;
        }
        else
        {
            headWeight = _weights.OutputWeight;
            headQt = _weights.OutputDeviceQuantType;
            headOutputDim = _weights.OutputOutputDim;
            headInputDim = _weights.OutputInputDim;
        }

        var headIn = sc.NormedHead;
        // Only the TRUNK lm_head is folded; a head-local shared_head_head is not.
        if (mtpHead.UsesTrunkLmHead && _hadamard is { } mtpHeadRot)
        {
            headIn = _state.HadamardScratch!;
            mtpHeadRot.RecordForward(cmdBuf, sc.NormedHead, headIn, 1, headInputDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Hadamard);
        }

        RecordMatmul(cmdBuf, headWeight, headQt, headIn, logitsBuf!,
            outputDim: headOutputDim, inputDim: headInputDim, seqLen: 1);
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        ProfMark(cmdBuf, VulkanOpProfiler.Cat.LmHead);
        ProfBeforeSubmit(cmdBuf);
        _submit.SubmitAndWait();
        ProfAfterSubmit();

        state.Advance();

        var shape = new TensorShape(1, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
        ProfMtpTailStart();
        unsafe
        {
            var dest = new Span<float>((void*)result.DataPointer, vocabSize);
            _device.Download(logitsBuf!, dest);
        }
        ProfEndMtpStep();
        return result;
    }

    // ── Matmul dispatch ──────────────────────────────────────────────────────

    /// <summary>
    /// Quantises the single decode row <paramref name="input"/> to Q8_1 into the cm1 rows scratch (#921: the Q4_0 / Q4_1 dp4a MMVQs read the
    /// <see cref="QuantizeQ8_1Kernel"/> layout, which the rows kernel produces for n = 1) and records the barrier that makes it readable.
    /// False (nothing recorded) when the quantizer or scratch is absent or too small, or K is not a whole number of blocks.
    /// </summary>
    private bool TryQuantizeDecodeRowQ8_1(nint cmdBuf, VulkanDevice.Buffer input, int k)
    {
        if (_kernels.QuantizeQ8_1RowsCm1 is not { } quant || _state.Cm1Xq is not { } xq || _state.Cm1Xds is not { } xds || (k & 31) != 0
            || xq.Size < QuantizeQ8_1RowsKernel.PackedBytes(1, k) || xds.Size < QuantizeQ8_1RowsKernel.ScaleBytes(1, k))
            return false;
        // The scratch is shared with the cm1 prefill GEMMs: order this quantize after any GEMM still reading it.
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        quant.Record(cmdBuf, input, xq, xds, 1, k);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        return true;
    }

    /// <summary>
    /// The int8-coopmat GEMM (#1226) for a <paramref name="qt"/> weight of input width <paramref name="inputDim"/> over
    /// <paramref name="seqLen"/> rows (0 = skip the scratch-size check), or null.
    /// </summary>
    private MatMulMmqCm1Kernel? Cm1For(QuantizationType qt, int inputDim, int seqLen = 0)
    {
        var k = qt switch
        {
            QuantizationType.Q8_0 => _kernels.MatMulQ8MmqCm1,
            QuantizationType.Q4_K => _kernels.MatMulQ4KMmqCm1,
            _ => null,
        };
        // A fused batch forward can stack more rows than the state's capacity; those GEMMs keep the F16 coopmat path.
        return k is not null && _state.Cm1Xq is { } xq && k.SupportsK(inputDim)
            && xq.Size >= QuantizeQ8_1RowsKernel.PackedBytes(seqLen, inputDim) ? k : null;
    }

    /// <summary>Prefill projections that ran on the dp4a MMQ (#1149; test hook).</summary>
    internal long MmqPrefillDispatchCount { get; private set; }

    /// <summary>Whether this device has the f16 coopmat prefill GEMM for <paramref name="qt"/> at input width <paramref name="inputDim"/> (#1149; test hook).</summary>
    internal bool HasCoopmatPrefillFor(QuantizationType qt, int inputDim) => _kernels.HasCoopmatPrefill(qt, inputDim);

    /// <summary>
    /// The prefill GEMM path <see cref="RecordMatmul"/> takes for a <paramref name="qt"/> weight of input width <paramref name="inputDim"/> at
    /// <paramref name="seqLen"/> rows once the small-row GEMVs and the int8-coopmat arm have declined (#1149; test hook mirroring the dispatch).
    /// </summary>
    internal DensePrefillGemmPath PrefillGemmPathFor(QuantizationType qt, int inputDim, int seqLen)
    {
        int align = _kernels.MmqPrefillAlignment(qt);
        bool hasMmq = align > 0 && (inputDim % align) == 0 && _state.Cm1Xq is { } xq
            && xq.Size >= QuantizeQ8_1RowsKernel.PackedBytes(seqLen, inputDim);
        // Q8_0 stays coopmat-first on this host (#1150 open: the F32-accumulate coopmat measured 1.10-1.25x the MMQ).
        bool hasCoopmat = _kernels.HasCoopmatPrefill(qt, inputDim);
        if (qt == QuantizationType.Q8_0 && hasCoopmat) return DensePrefillGemmPath.Coopmat;
        return VulkanDensePrefillGemmPolicy.Select(qt, seqLen, hasCoopmat, hasMmq);
    }

    /// <summary>
    /// #1149: the dense host's dp4a MMQ prefill for the dense projections: quantize the activation rows to Q8_1, then the integer-dot GEMM on
    /// the packed weights. Taken when <see cref="VulkanDensePrefillGemmPolicy"/> picks MMQ for this (format, row count) given the kernels this
    /// device has; false (nothing recorded) otherwise, so the caller falls through to the coopmat / scalar arms.
    /// </summary>
    private bool TryRecordMmqPrefill(
        nint cmdBuf, VulkanDevice.Buffer weights, QuantizationType weightQt,
        VulkanDevice.Buffer input, VulkanDevice.Buffer output, int outputDim, int inputDim, int seqLen)
    {
        if (_kernels.QuantizeQ8_1RowsMmq is not { } quantize) return false;
        if (PrefillGemmPathFor(weightQt, inputDim, seqLen) != DensePrefillGemmPath.Mmq) return false;
        // The rows scratch is shared: order this quantize after any GEMM still reading it (gate and up are recorded back to back).
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        quantize.Record(cmdBuf, input, _state.Cm1Xq!, _state.Cm1Xds!, seqLen, inputDim);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        _kernels.RecordMmqPrefill(cmdBuf, weightQt, weights, _state.Cm1Xq!, _state.Cm1Xds!, output, m: outputDim, k: inputDim, n: seqLen);
        MmqPrefillDispatchCount++;
        ProfNote($"matmul_{weightQt.ToString().ToLowerInvariant()}_mmq", outputDim, inputDim, seqLen);
        return true;
    }

    /// <summary>The device-resident weights (test hook: on-device quant types per projection).</summary>
    internal VulkanQwen3HybridDenseWeights Weights => _weights;

    /// <summary>#921: projections that ran on the packed legacy-quant arms (Q4_0 / Q4_1 / Q5_0 / Q5_1); test / proof hook.</summary>
    internal long LegacyQuantDispatchCount { get; private set; }

    /// <summary>#2094: PTQ1_0 projections that took the multi-column GEMV (test / proof hook).</summary>
    internal long Ptq1MultiDispatchCount { get; private set; }

    /// <summary>#921: legacy-quant decode GEMVs that took the dp4a MMVQ (Q8_1 activations) rather than the F32-in GEMV; test / proof hook.</summary>
    internal long LegacyQuantMmvqDispatchCount { get; private set; }

    /// <summary>
    /// PTQ1_0 LM-head rows per submission (#2081; <c>DOTLLM_VK_PTQ1_HEAD_ROWS</c>, 0 = never split). The PTQ1_0 prefill GEMM is the untiled
    /// one-workgroup-per-(row, token) kernel, ~6 ms per head row on a 248k-row vocabulary (Strix, Bonsai 2 27B: 128 rows 0.80 s, 256 rows 1.57 s,
    /// 1024 rows 6.3 s), and the all-row head is ONE submission the layer budget (<see cref="VulkanPrefillSubmitBudget"/>) never sees. Past ~1.5 s
    /// the driver loses the device: ctx-1024 perplexity windows lost it 1/1, ctx-512 about half the time, ctx 128/256 never. 128 rows keeps each
    /// slice at ~0.8 s. Other head formats run tiled coopmat GEMMs two orders faster and are not split.
    /// </summary>
    internal static int Ptq1HeadRowsPerSubmit { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_PTQ1_HEAD_ROWS"), out int ptq1HeadRows) && ptq1HeadRows >= 0 ? ptq1HeadRows : 128;

    /// <summary>Test hook: submissions the last LM head used (1 = unsplit).</summary>
    internal int LastHeadSubmissionsForTest { get; private set; }

    /// <summary>
    /// Records the LM-head projection. A PTQ1_0 head over more than <see cref="Ptq1HeadRowsPerSubmit"/> rows is split into row slices, one
    /// submission each (the command buffer is submitted, waited on and re-opened between slices; <paramref name="cmdBuf"/> is updated). Rows are
    /// independent and every slice runs the same GEMM kernel, so the logits are bit-identical to the unsplit head.
    /// </summary>
    private void RecordHeadMatmul(ref nint cmdBuf, VulkanDevice.Buffer headIn, VulkanDevice.Buffer logitsBuf, int headRows)
    {
        LastHeadSubmissionsForTest = 1;
        int per = Ptq1HeadRowsPerSubmit;
        // #2096: untiled head slices cost ~6 ms per row (128 rows = 0.8 s); halve them unless the user chose a size.
        per = Ptq1PrefillPolicy.HeadRows(per, _kernels.MatMulPTQ1_0Gemm.HasTiledPipeline,
            Environment.GetEnvironmentVariable("DOTLLM_VK_PTQ1_HEAD_ROWS") is not null);
        if (_weights.OutputDeviceQuantType != QuantizationType.PTQ1_0 || per <= 0 || headRows <= per)
        {
            RecordMatmul(cmdBuf, _weights.OutputWeight, _weights.OutputDeviceQuantType, headIn, logitsBuf,
                outputDim: _weights.OutputOutputDim, inputDim: _weights.OutputInputDim, seqLen: headRows);
            return;
        }
        for (int r0 = 0; r0 < headRows; r0 += per)
        {
            int len = Math.Min(per, headRows - r0);
            _kernels.MatMulPTQ1_0Gemm.Record(cmdBuf, _weights.OutputWeight, headIn, logitsBuf,
                m: _weights.OutputOutputDim, k: _weights.OutputInputDim, n: headRows, tokenBase: r0, tokenCount: len);
            if (r0 + len >= headRows) break;
            KernelSupport.ComputeToHostBarrier(cmdBuf);
            long headSubmitStart = Stopwatch.GetTimestamp();
            _submit.SubmitAndWait();
            NoteSubmissionSeconds(Stopwatch.GetElapsedTime(headSubmitStart).TotalSeconds);
            _submit.Begin();
            cmdBuf = _submit.CommandBuffer;
            KernelSupport.HostToComputeBarrier(cmdBuf);
            LastHeadSubmissionsForTest++;
        }
    }

    /// <summary>
    /// Rows per submission of the untiled PTQ1_0 FFN and token-mixer projection GEMMs (#2109, #2123; <c>DOTLLM_VK_PTQ1_GEMM_ROWS</c>, 0 = never split). Floor 16 so a slice is always on the GEMM route
    /// (the multi-column GEMV takes 2..8 rows). A direct all-row forward (perplexity) bypasses the engine's 128-row prefill chunking, and a layer's three untiled
    /// FFN GEMMs over 1024 rows were one 1.5 s submission, at the device-loss threshold.
    /// </summary>
    internal static int Ptq1GemmRowsPerSubmit { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_PTQ1_GEMM_ROWS"), out int ptq1GemmRows) && ptq1GemmRows >= 0
            ? (ptq1GemmRows == 0 ? 0 : Math.Max(16, ptq1GemmRows)) : Ptq1PrefillPolicy.UntiledGemmSliceRows;

    /// <summary>Test / proof hook: mid-GEMM submissions made so far by <see cref="RecordSlicedMatmul"/> (0 = every GEMM stayed one dispatch).</summary>
    internal long Ptq1GemmSliceSubmissions { get; private set; }

    /// <summary>
    /// Records one FFN or token-mixer projection. An untiled PTQ1_0 GEMM over more than <see cref="Ptq1GemmRowsPerSubmit"/> rows is split into token slices, one submission each
    /// (submitted, waited on and re-opened between slices; <paramref name="cmdBuf"/> is updated), exactly like the split LM head. Tokens are independent and every
    /// slice runs the arm the WHOLE problem selects, so the result is bit-identical to the unsplit GEMM. Everything else is <see cref="RecordMatmul"/>.
    /// </summary>
    private void RecordSlicedMatmul(ref nint cmdBuf, VulkanDevice.Buffer weights, QuantizationType weightQt,
        VulkanDevice.Buffer input, VulkanDevice.Buffer output, int outputDim, int inputDim, int seqLen)
    {
        int per = weightQt == QuantizationType.PTQ1_0 && _prof is null
            && MatMulPTQ1_0GemvMultiF32Kernel.Select(seqLen, inputDim, SmallRowGemvEnabled) == MatMulPTQ1_0GemvMultiF32Kernel.Route.Gemm
            ? Ptq1PrefillPolicy.GemmSliceRows(Ptq1GemmRowsPerSubmit, _kernels.MatMulPTQ1_0Gemm.HasTiledPipeline, seqLen,
                DotLLM.Vulkan.Kernels.MatMulPTQ1_0GemmF32Kernel.TiledMinTokens)
            : 0;
        if (per == 0)
        {
            RecordMatmul(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen);
            return;
        }

        if (Ptq1PrefillPolicy.WarnsUnslicedMixer(seqLen)) WarnUnslicedMixer(seqLen);
        foreach ((int r0, int len) in Ptq1PrefillPolicy.GemmSlices(seqLen, per))
        {
            // Submit what is already recorded before the first slice too (the norm / scan / attention before this projection, or the previous projection's last
            // slice), so a slice never rides in a submission that already holds other work.
            if (r0 == 0) SubmitAndReopen(ref cmdBuf);
            _kernels.MatMulPTQ1_0Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen, tokenBase: r0, tokenCount: len);
            if (r0 + len >= seqLen) break;
            SubmitAndReopen(ref cmdBuf);
        }
    }

    /// <summary>A token-mixer projection: sliced across submissions like an FFN GEMM when <paramref name="slice"/> (the main forward), else <see cref="RecordMatmul"/>.</summary>
    private void RecordMixerMatmul(ref nint cmdBuf, bool slice, VulkanDevice.Buffer weights, QuantizationType weightQt,
        VulkanDevice.Buffer input, VulkanDevice.Buffer output, int outputDim, int inputDim, int seqLen)
    {
        if (slice) RecordSlicedMatmul(ref cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen);
        else RecordMatmul(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen);
    }

    private void SubmitAndReopen(ref nint cmdBuf)
    {
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        long submitStart = Stopwatch.GetTimestamp();
        _submit.SubmitAndWait();
        NoteSubmissionSeconds(Stopwatch.GetElapsedTime(submitStart).TotalSeconds);
        _submit.Begin();
        cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);
        Ptq1GemmSliceSubmissions++;
    }

    /// <summary>
    /// Dispatches the GEMV (<paramref name="seqLen"/> == 1) or GEMM variant for the
    /// weight's on-device quantization. Same policy table as
    /// <see cref="VulkanQwen3MoeHybridTransformerModel"/>.
    /// </summary>
    private void RecordMatmul(
        nint cmdBuf,
        VulkanDevice.Buffer weights, QuantizationType weightQt,
        VulkanDevice.Buffer input, VulkanDevice.Buffer output,
        int outputDim, int inputDim, int seqLen)
    {
        // 2..8-row verify batches (MTP, #1185): the multi-column GEMVs read each weight once for all rows; the coopmat GEMM tile below
        // costs ~4.5 single-row forwards even at 2 rows on Strix (Qwen3.8-27B Q4_K_M: 105 ms at 1 row, 480 ms at 2..8).
        if (seqLen > 1 && TryRecordSmallRowMatmul(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen))
        {
            if (_prof is not null) ProfNoteMatmul(weightQt, outputDim, inputDim, seqLen);
            return;
        }

        // #1226: int8-coopmat MMQ (RDNA3/3.5) for Q8_0 / Q4_K: quantize the activations to Q8_1, then int8 WMMA on the packed weights.
        // The barrier in front orders the quantize after any earlier GEMM still reading the shared scratch (gate and up are recorded
        // back to back without one).
        if (seqLen > 1 && Cm1For(weightQt, inputDim, seqLen) is { } cm1)
        {
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            _kernels.QuantizeQ8_1RowsCm1!.Record(cmdBuf, input, _state.Cm1Xq!, _state.Cm1Xds!, seqLen, inputDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            cm1.Record(cmdBuf, weights, _state.Cm1Xq!, _state.Cm1Xds!, output, m: outputDim, k: inputDim, n: seqLen);
            ProfNote($"matmul_{weightQt.ToString().ToLowerInvariant()}_mmq_cm1", outputDim, inputDim, seqLen);
            return;
        }

        // #1149: the dense host's dp4a MMQ for K-quants / IQ4_XS below their coopmat crossover and for IQ4_NL always (no coopmat GEMM), and
        // for every format the device cannot run on coopmat (Arc: K-quants were on the scalar F32 GEMM, Tev1-4B Q4_K_M prefill 3.7 tok/s).
        // Notes its own census entry: the generic ProfNoteMatmul below would name the GEMM this arm replaced.
        if (seqLen > 1 && TryRecordMmqPrefill(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen))
            return;

        if (_prof is not null) ProfNoteMatmul(weightQt, outputDim, inputDim, seqLen);

        // IQ1/IQ2/IQ3 prefill: dequant to F16 scratch + coopmat GEMM instead of the scalar tiled GEMM (#621).
        if (seqLen > 1 && _iqF16Prefill is not null
            && _iqF16Prefill.TryRecord(cmdBuf, weightQt, weights, input, output, outputDim, inputDim, seqLen))
            return;

        switch (weightQt)
        {
            case QuantizationType.Q8_0:
                if (seqLen == 1 && _q8Decode is { } q8Rows)
                    q8Rows.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: 1);   // #1220: same kernel as the verify rows
                else if (seqLen == 1)
                    _kernels.MatMulQ8.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulQ8GemmCoopmat is not null)
                    _kernels.MatMulQ8GemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulQ8Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            // #921: the legacy 32-element-block quants VulkanQwen3MoeHybridWeights now keeps packed (shared with the MoE-hybrid host, whose
            // RecordMatmul carries the same four arms). Decode: Q4_0 / Q4_1 take the dp4a MMVQ against a Q8_1 row quantised into the cm1
            // scratch (same layout for n = 1), else every format runs its F32-in GEMV. Prefill: coopmat GEMM where the device has it, else
            // the tiled F32 GEMM. A keep-packed arm in the loader without an arm here would reach `default` and reinterpret the blocks as F32.
            case QuantizationType.Q4_0:
                LegacyQuantDispatchCount++;
                if (seqLen == 1 && _kernels.MatMulQ4_0Mmvq is { } q40Mmvq && TryQuantizeDecodeRowQ8_1(cmdBuf, input, inputDim))
                {
                    LegacyQuantMmvqDispatchCount++;
                    q40Mmvq.Record(cmdBuf, weights, _state.Cm1Xq!, _state.Cm1Xds!, output, m: outputDim, k: inputDim);
                }
                else if (seqLen == 1)
                    (_kernels.MatMulQ4_0Gemv ?? throw new InvalidOperationException("Q4_0 weights are device-resident but the Q4_0 GEMV kernel was not created."))
                        .Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulQ4_0GemmCoopmat is not null)
                    _kernels.MatMulQ4_0GemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    (_kernels.MatMulQ4_0Gemm ?? throw new InvalidOperationException("Q4_0 weights are device-resident but the Q4_0 GEMM kernel was not created."))
                        .Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q2_0:
                // #2074: upstream ggml Q2_0 (18 B per 64 weights; kept packed by VulkanQwen3MoeHybridWeights.KeepQ2_0). F32-in GEMV for decode, the 128x128x4
                // coopmat GEMM for prefill where the device has it, else the tiled F32 GEMM. Weights are read packed; nothing is widened.
                if (_kernels.MatMulQ2_0Gemv is null || _kernels.MatMulQ2_0Gemm is null)
                    throw new InvalidOperationException("Q2_0 weights are device-resident but the Q2_0 kernels were not created.");
                LegacyQuantDispatchCount++;
                if (seqLen == 1)
                    _kernels.MatMulQ2_0Gemv.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulQ2_0GemmCoopmat is not null)
                    _kernels.MatMulQ2_0GemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulQ2_0Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q4_1:
                if (_kernels.MatMulQ4_1Gemv is null || _kernels.MatMulQ4_1Gemm is null)
                    throw new InvalidOperationException("Q4_1 weights are device-resident but the Q4_1 kernels were not created.");
                LegacyQuantDispatchCount++;
                if (seqLen == 1 && _kernels.MatMulQ4_1Mmvq is { } q41Mmvq && TryQuantizeDecodeRowQ8_1(cmdBuf, input, inputDim))
                {
                    LegacyQuantMmvqDispatchCount++;
                    q41Mmvq.Record(cmdBuf, weights, _state.Cm1Xq!, _state.Cm1Xds!, output, m: outputDim, k: inputDim);
                }
                else if (seqLen == 1)
                    _kernels.MatMulQ4_1Gemv.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulQ4_1GemmCoopmat is not null)
                    _kernels.MatMulQ4_1GemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulQ4_1Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q5_0:
                if (_kernels.MatMulQ5_0Gemv is null || _kernels.MatMulQ5_0Gemm is null)
                    throw new InvalidOperationException("Q5_0 weights are device-resident but the Q5_0 kernels were not created.");
                LegacyQuantDispatchCount++;
                if (seqLen == 1)
                    _kernels.MatMulQ5_0Gemv.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulQ5_0GemmCoopmat is not null)
                    _kernels.MatMulQ5_0GemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulQ5_0Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q5_1:
                if (_kernels.MatMulQ5_1Gemv is null || _kernels.MatMulQ5_1Gemm is null)
                    throw new InvalidOperationException("Q5_1 weights are device-resident but the Q5_1 kernels were not created.");
                LegacyQuantDispatchCount++;
                if (seqLen == 1)
                    _kernels.MatMulQ5_1Gemv.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else
                    _kernels.MatMulQ5_1Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q2_K:
                if (seqLen == 1)
                    _kernels.MatMulQ2K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulQ2KGemmCoopmat is not null && (inputDim % 256) == 0)
                    _kernels.MatMulQ2KGemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulQ2KGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q3_K:
                if (seqLen == 1)
                    _kernels.MatMulQ3K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulQ3KGemmCoopmat is not null && (inputDim % 256) == 0)
                    _kernels.MatMulQ3KGemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulQ3KGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q4_K:
                if (seqLen == 1 && _q4kDecode is { } q4kRows)
                    q4kRows.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: 1);   // #1220: same kernel as the verify rows
                else if (seqLen == 1)
                    _kernels.MatMulQ4K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulQ4KGemmCoopmat is not null && (inputDim % 256) == 0)
                    _kernels.MatMulQ4KGemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulQ4KGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q5_K:
                if (seqLen == 1)
                    _kernels.MatMulQ5K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulQ5KGemmCoopmat is not null && (inputDim % 256) == 0)
                    _kernels.MatMulQ5KGemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulQ5KGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q6_K:
                if (seqLen == 1 && _kernels.MatMulQ6KRows is { } q6Rows)
                    q6Rows.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: 1);   // #1220: same kernel as the verify rows
                else if (seqLen == 1)
                    _kernels.MatMulQ6K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulQ6KGemmCoopmat is not null && (inputDim % 256) == 0)
                    _kernels.MatMulQ6KGemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulQ6KGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.IQ4_NL:
                if (seqLen == 1)
                    _kernels.MatMulIq4Nl.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else
                    _kernels.MatMulIq4NlGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.IQ4_XS:
                if (seqLen == 1)
                    _kernels.MatMulIq4Xs.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulIq4XsGemmCoopmat is not null && (inputDim % 256) == 0)
                    _kernels.MatMulIq4XsGemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulIq4XsGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.IQ2_XXS:
                if (seqLen == 1)
                    _kernels.MatMulIq2Xxs.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else
                    _kernels.MatMulIq2XxsGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.IQ2_XS:
                if (seqLen == 1)
                    _kernels.MatMulIq2Xs.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else
                    _kernels.MatMulIq2XsGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.IQ2_S:
                if (seqLen == 1)
                    _kernels.MatMulIq2S.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else
                    _kernels.MatMulIq2SGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.IQ3_XXS:
                if (seqLen == 1)
                    _kernels.MatMulIq3Xxs.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else
                    _kernels.MatMulIq3XxsGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.IQ3_S:
                if (seqLen == 1)
                    _kernels.MatMulIq3S.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else
                    _kernels.MatMulIq3SGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.IQ1_S:
                if (seqLen == 1)
                    _kernels.MatMulIq1S.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else
                    _kernels.MatMulIq1SGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.PQ2_0:
                // PQ2_0 (PrismML Bonsai ternary): 128-element group alignment, enforced upload-side
                // by VulkanQwen3MoeHybridWeights.KeepPQ2_0. Each group carries its own fp16 scale,
                // read and applied in-shader. Widening this to F32 instead is what used to make
                // Bonsai 2 27B ask for ~108 GB of device-local memory.
                // #446/#470: the kernel choice is PQ2_0SmallNDispatch's, not a bare
                // seqLen == 1 test -- 2-8 token verify batches go to the multi-column GEMV,
                // which reads the weights once for all of them; the 128x128 GEMM tile costs
                // 4-6 single-token GEMVs even at n = 2.
                PQ2_0SmallNDispatch.Record(cmdBuf, _kernels.MatMulPQ2_0, _kernels.MatMulPQ2_0Gemm,
                    weights, input, output, m: outputDim, k: inputDim, n: seqLen, smallRowGemv: SmallRowGemvEnabled);   // #2090: DOTLLM_VK_SMALLROW_GEMV=0 means one GEMM route
                break;
            case QuantizationType.PTQ1_0:
                // PTQ1_0 (PrismML Bonsai dense-trit ternary, type 143): 128-element group
                // alignment, enforced upload-side by VulkanQwen3MoeHybridWeights.KeepPTQ1_0.
                // 28 bytes per group against PQ2_0's 34, with the fp16 scale at the END of the
                // block. Prefill goes through the untiled correctness-first GEMM (#436) — slow,
                // but present, so no sequence length reaches the default and throws.
                switch (MatMulPTQ1_0GemvMultiF32Kernel.Select(seqLen, inputDim, SmallRowGemvEnabled))
                {
                    case MatMulPTQ1_0GemvMultiF32Kernel.Route.Gemv:
                        _kernels.MatMulPTQ1_0.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                        break;
                    case MatMulPTQ1_0GemvMultiF32Kernel.Route.Multi:   // #2094: 2..8 verify rows read the packed trits once
                        Ptq1MultiDispatchCount++;
                        _kernels.MatMulPTQ1_0Multi.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                        break;
                    default:
                        if (!_kernels.MatMulPTQ1_0Gemm.HasTiledPipeline && seqLen > 2 * Ptq1PrefillPolicy.UntiledChunkTokens)
                            WarnUntiledLargeForward(seqLen);
                        _kernels.MatMulPTQ1_0Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                        break;
                }
                break;
            case QuantizationType.F16:
                if (seqLen == 1)
                    _kernels.MatMulF16.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulF16GemmCoopmat is not null)
                    _kernels.MatMulF16GemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulF16Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.BF16:
                if (seqLen == 1)
                    _kernels.MatMulBf16.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (SmallRowGemvEnabled && seqLen <= (SmallRowWideEnabled ? MatMulBf16GemvMultiF32Kernel.WideMaxColumns : MatMulBf16GemvMultiF32Kernel.MaxColumns) && _kernels.MatMulBf16Multi is { } bf16Multi)
                    bf16Multi.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);   // #706/#1365: thin BF16 projections at 2..16 rows
                else
                    _kernels.MatMulBf16Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            default:
                _kernels.MatMul.Record(cmdBuf, weights, input, output, outputDim, inputDim, seqLen);
                break;
        }
    }

    // ── Plumbing ─────────────────────────────────────────────────────────────

    private static void RecordCopyBufferRange(
        nint cmdBuf, VulkanDevice.Buffer src, VulkanDevice.Buffer dst,
        ulong srcOffset, ulong dstOffset, ulong size)
    {
        var region = new VkBufferCopy { srcOffset = srcOffset, dstOffset = dstOffset, size = size };
        VulkanApi.vkCmdCopyBuffer(cmdBuf, src.Handle, dst.Handle, 1, region);
    }

    private void RecordEmbeddingGather(nint cmdBuf, ReadOnlySpan<int> tokenIds)
    {
        int hiddenSize = Config.HiddenSize;

        // Packed table (PQ2_0, PTQ1_0, ...): gather + dequantize as a compute dispatch. The widened F32 form of
        // Bonsai 2's token_embd is 5.08 GB, over Vulkan's 4 GiB maxStorageBufferRange, so this is
        // the only way the table can be resident at all.
        if (_embedGather is { } gather)
        {
            _device.Upload(System.Runtime.InteropServices.MemoryMarshal.AsBytes(tokenIds), _state.TokenIdsBuffer!);
            KernelSupport.HostToComputeBarrier(cmdBuf);
            gather.Record(cmdBuf, _weights.TokenEmbedding!, _state.TokenIdsBuffer!, _state.HiddenState,
                nTokens: tokenIds.Length, hidden: hiddenSize, vocabSize: Config.VocabSize);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Embed);

            if (_hadamard is { } packedEmbRot)
            {
                packedEmbRot.RecordInverseInPlace(cmdBuf, _state.HiddenState, tokenIds.Length, hiddenSize);
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
                ProfMark(cmdBuf, VulkanOpProfiler.Cat.Hadamard);
            }
            return;
        }

        long rowBytes = (long)hiddenSize * sizeof(float);
        var rows = _weights.TokenEmbeddingRows!;
        for (int t = 0; t < tokenIds.Length; t++)
        {
            int id = tokenIds[t];
            if ((uint)id >= (uint)Config.VocabSize)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token id {id} is out of range");
            rows.RecordRowCopy(cmdBuf, id, _state.HiddenState, (long)t * rowBytes);
        }

        ProfMark(cmdBuf, VulkanOpProfiler.Cat.Embed);

        // A Hadamard-latent embedding table stores rotated rows, so restore the primal basis right
        // after the lookup. Note the INVERSE order — rotation then signs — which is the opposite of
        // every folded-weight site. In place is safe here: without the permute each workgroup reads
        // only the block it writes.
        if (_hadamard is { } embRot)
        {
            KernelSupport.TransferToComputeBarrier(cmdBuf);
            embRot.RecordInverseInPlace(cmdBuf, _state.HiddenState, tokenIds.Length, hiddenSize);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            ProfMark(cmdBuf, VulkanOpProfiler.Cat.Hadamard);
        }
    }

    private void UploadPositions(ReadOnlySpan<int> positions)
    {
        var posBytes = MemoryMarshal.AsBytes(positions);
        _device.Upload(posBytes, _state.PositionsBuffer);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        // First: the drafter records with the trunk's kernels and buffers.
        DisposeDFlash();
        Interlocked.Exchange(ref _spareGdnCheckpoint, null)?.Dispose();
        _tapState?.Dispose();
        Interlocked.Exchange(ref _tapSpareClone, null)?.Dispose();
        FreeRowSnapshots();
        _iqF16Prefill?.Dispose();
        // Before _device: the profiler owns a query pool on it.
        _profiler?.Dispose();
        _profiler = null;
        _submit.Dispose();
        _state.Dispose();
        _weights.Dispose();
        _gdnCache.Dispose();
        _hadamard?.Dispose();
        DisposeVision();
        _embedGather?.Dispose();
        _gumbelKernel?.Dispose();
        _gumbelIds?.Dispose();
        _gumbelRowsKernel?.Dispose();
        _gumbelRowIds?.Dispose();
        _gumbelRowParams?.Dispose();
        _mtpHead?.Dispose();
        _mtpScratch?.Dispose();
        _mtpAbsorbScratch?.Dispose();
        _multiRowLogits?.Dispose();
        _wcLogits?.Dispose();
        _kernels.Dispose();
        // Frees the CPU model's dequantised norm arrays and detaches it from the
        // GgufFile. The GgufFile itself is caller-owned.
        _cpuModel?.Dispose();
        if (_ownsDevice) _device.Dispose();
    }
}
