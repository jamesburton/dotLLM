using DotLLM.Core.Diagnostics;
using System.Buffers;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using Architecture = DotLLM.Core.Configuration.Architecture;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan.Interop;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// End-to-end Vulkan forward pass for the Qwen3MoeHybrid architecture
/// (Gated DeltaNet recurrence + sparse MoE FFN — 40 layers, every fourth
/// layer is full GQA attention). Mirrors the verified CPU reference in
/// <see cref="Qwen3MoeHybridTransformerModel"/> step-for-step at the
/// command-buffer level so the tensor-dump parity rig can validate.
/// </summary>
/// <remarks>
/// <para>
/// <b>Scope.</b> Token-mixing (GDN / full-attn) runs fully on device through
/// the SSM/GQA kernel set plus the six GDN-specific kernels (L2-normalize-heads,
/// scan-step, multi-token scan, post-scan gate, sigmoid-gate-mul, gdn_decay,
/// sigmoid-inplace). MoE routed experts default to streaming (re-uploaded
/// every forward — correctness-first, fits any model size); set
/// <c>DOTLLM_VK_MOE_RESIDENT=1</c> to opt in to per-layer resident caching.
/// Resident mode auto-detects uniformly Q6_K or Q4_K source banks at upload
/// time and keeps them on device as raw quant blocks (≈25 GB Q6_K, or
/// smaller still for Q4_K, at qwen35moe-A3B scale on a 128 GB Strix Halo
/// unified-memory host — fits) dispatching through
/// <see cref="DotLLM.Vulkan.Kernels.MoeIndexedMatmulQ6_KF32Kernel"/> or
/// <see cref="DotLLM.Vulkan.Kernels.MoeIndexedMatmulQ4_KF32Kernel"/>
/// respectively. Other source quants (or mixed-quant layers) fall back to
/// F32 dequant + upload — fits when the model is small enough that ≈4×
/// expansion stays under device-memory bounds; at Qwen3.6-35B-A3B scale
/// (256 experts × 40 layers × 3 matrices × ~1M elems) the fully-F32
/// resident layout would consume ~120 GB and would NOT fit, so the
/// Q6_K/Q4_K-resident paths are the only resident options at that scale
/// (Q4_K is what the cached UD-Q4_K_XL checkpoint actually uses).
/// </para>
/// <para>
/// <b>Submission boundaries.</b> Two submissions per layer × 40 layers + a
/// final submission for the LM head. The previous per-GDN-layer mid-body
/// submit/wait (from the host-side decay+sigmoid path) has been removed by
/// the on-device gdn_decay_f32 + sigmoid_inplace_f32 fusion.
/// </para>
/// <para>
/// <b>Bit-parity targets.</b> Every dispatch path keeps the same FP32
/// rounding order as the CPU reference. New shaders are documented in
/// <c>native/vulkan/shaders/gdn_*.comp</c> with their parity invariants;
/// transcendental kernels (decay / sigmoid) target ≤4 ULP drift.
/// </para>
/// </remarks>
public sealed partial class VulkanQwen3MoeHybridTransformerModel : IModel, IVulkanResidualModifierHost
{
    private readonly VulkanDevice _device;
    internal VulkanDevice Device => _device;
    private readonly bool _ownsDevice;
    private readonly GgufFile? _gguf;

    // The CPU model retains the GGUF mmap and the raw quant views consumed by
    // VulkanQwen3MoeMoeUpload on every forward — keeping it alive for the
    // lifetime of the Vulkan model is mandatory.
    private readonly Qwen3MoeHybridTransformerModel? _cpuModel;

    // Per-layer device-resident weights for the token-mixing path. MoE
    // weights live on the CPU side (as Qwen3MoeLayerWeights[].Moe) and are
    // uploaded on demand per layer per forward — see _moeLayerBuffersSlot.
    private readonly VulkanQwen3MoeHybridWeights _weights;
    private readonly Qwen3MoeLayerWeights[] _cpuLayers;
    private readonly VulkanQwen3MoeHybridForwardState _state;
    private readonly VulkanGdnStateCache _gdnCache;
    private readonly VulkanQwen3MoeHybridKernels _kernels;
    private readonly MatMulQuantGemvMultiKernel? _q4kDecode;   // #1220: Q4_K decode on the verify kernel (see Q4KDecodeOnRows)

    // Hybrid layout: kind per layer + sparse KV-slot mapping for attention layers only.
    private readonly HybridLayerLayout _layout;
    private readonly GatedDeltaNetConfig _gdn;
    private readonly int[] _kvSlotForLayer;
    private readonly int _attentionLayerCount;
    private readonly int[] _gdnLayerOrdinal;

    // RoPE precomputed tables; uploaded once into device buffers shared across
    // every attention layer.
    private readonly int _ropeDim;
    private readonly float _ropeTheta;

    private readonly VulkanDevice.SubmitContext _submit;

    // Per-layer resident MoE bundles. When `_residentMoeEnabled` is true (the raw-quant banks fit the device, see ResolveResidentMoe;
    // DOTLLM_VK_MOE_RESIDENT=1/0 forces it), BuildFromGguf uploads every GPU-placed layer's routed experts at load (#1224) and keeps them
    // for the life of the model; prebuilt-weight fixtures fill them on first use. Otherwise each forward streams (re-uploads) the layer.
    private readonly VulkanQwen3MoeMoeUpload.LayerBundle?[] _residentMoeBundles;
    private readonly bool _residentMoeEnabled;
    /// <summary>#849: [numExperts] of 1.0f - the Q5_1 indexed kernels take a per-expert output scale (Gemma-4 ffn_down_exps.scale); routed
    /// banks here have none, so they get the identity. Null for synthetic fixtures without an MoE config.</summary>
    private readonly VulkanDevice.Buffer? _moeUnitScale;

    /// <summary>Which routed-MoE fast paths were RECORDED (test hook: proves a branch was taken, not merely that a kernel exists).</summary>
    internal enum MoePath { GroupedPrefill, GroupedGateUpNotQ4K, GroupedLegacyDown, GroupedMmqPrefill, MmvqDown, MmvqLegacyDown, FusedDecode, IqMmvqGateUp, IqMmvqDown, GroupedIqGateUp, GroupedIqDown, SharedOverlap, GroupedIqMmq, IndexedMmqDown, GroupedCm1GateUp, KQuantMmvqGateUp, TokenGroupedGateUp, TokenGroupedDown, TokenGroupedSwiGluQuant, TokenGroupedDownF32In, PerRowPrefillFallback }
    internal readonly long[] MoePathCounts = new long[Enum.GetValues<MoePath>().Length];

    /// <summary>Record-time counters for the 2..8-row fast paths (#876): prove a fast path ran by counting, not by IsSupported.</summary>
    internal enum SmallRowPath { F32Multi, F16Multi, Q8Multi, MoeQ4KMr, MoeQ5_1Mr, QuantMulti, Ptq1Multi, MoeQ5KMr, MoeQ6KMr }
    internal readonly long[] SmallRowPathCounts = new long[Enum.GetValues<SmallRowPath>().Length];
    private void CountSmallRow(SmallRowPath p) => SmallRowPathCounts[(int)p]++;
    private void CountMoePath(MoePath p) => MoePathCounts[(int)p]++;
    private static bool IsLegacyQuant(QuantizationType qt) => qt is QuantizationType.Q5_1 or QuantizationType.Q8_0;

    /// <summary>#823: true for the IQ-family expert-bank types served by <see cref="MoeIndexedMatmulIqMmvqKernel"/>.</summary>
    private static bool IsIqBankQuant(QuantizationType qt) => MoeIqFormats.FromQuantizationType(qt) is not null;

    // #383: opt-in dp4a indexed-matmul MMQ for Q4_K-resident gate/up banks —
    // see the constructor assignment for rollout rationale.
    private readonly bool _moeIndexedMmqEnabled;

    // CPU/GPU per-layer MoE expert placement (#370, llama.cpp `--n-cpu-moe`
    // shorthand equivalent): _cpuMoeLayer[i] == true means layer i's routed
    // expert compute runs entirely on the CPU (Cpu/Kernels/MoeSwiGluMlp.cs)
    // against the raw GGUF quant view — no GPU bank is EVER uploaded for
    // that layer, so device memory is actually reduced, not just deferred.
    // Dense/attention weights stay GPU-resident regardless (repo-wide
    // "device placement always explicit" rule — CLAUDE.md). Layer selection
    // is uniform-per-layer (v1 simplification the issue accepts): the first
    // <see cref="NCpuMoeLayers"/> layers by index, matching llama.cpp's
    // "-ncmoe N: keep the MoE weights of the first N layers in the CPU".
    private readonly bool[] _cpuMoeLayer;

    /// <summary>Number of layers (from layer 0) whose routed MoE experts are CPU-placed.</summary>
    public int NCpuMoeLayers { get; }

    /// <summary>
    /// Rough device-memory bytes NOT allocated because of CPU-placed layers —
    /// each CPU-placed layer's three routed banks (W1/W2/W3) at the
    /// streaming-F32 sizing (the default, non-resident upload cost every
    /// forward would otherwise pay). Q6_K-resident mode would save
    /// proportionally less (~25% of this estimate) per layer; this property
    /// reports the F32-streaming baseline since that's the default policy
    /// CPU-offload is most valuable against.
    /// </summary>
    public long EstimatedCpuOffloadVramSavedBytes { get; }

    /// <summary>
    /// Resolves the CPU-MoE-offload layer count: an explicit
    /// <paramref name="nCpuMoeLayers"/> &gt;= 0 wins; otherwise falls back to
    /// the <c>DOTLLM_N_CPU_MOE</c> environment variable (default 0 — no
    /// offload, fully GPU-resident/streaming, matching pre-#370 behaviour).
    /// </summary>
    private static int ResolveNCpuMoeLayers(int nCpuMoeLayers)
    {
        if (nCpuMoeLayers >= 0) return nCpuMoeLayers;
        string? raw = Environment.GetEnvironmentVariable("DOTLLM_N_CPU_MOE");
        return int.TryParse(raw, out int n) && n > 0 ? n : 0;
    }

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes =>
        _state.AllocatedBytes + _weights.AllocatedBytes + _gdnCache.AllocatedBytes;

    /// <summary>Number of full-attention layers — the matching sparse KV-cache slot count.</summary>
    public int AttentionLayerCount => _attentionLayerCount;

    /// <summary>Resident MoE layers whose shared-expert gate/up/down stay packed Q8_0 on the device (#987); 0 with <c>DOTLLM_VK_MOE_SHARED_PACKED=0</c>.</summary>
    /// <summary>Layers whose resident routed banks exist (test hook, #1224: <c>BuildFromGguf</c> fills them at load, before any forward).</summary>
    internal int ResidentMoeLayerCount => _residentMoeBundles.Count(b => b is not null);

    internal int SharedExpertPackedLayerCount => _residentMoeBundles.Count(b => b is { HasSharedExpert: true, SharedQuantType: QuantizationType.Q8_0 });

    /// <summary>Device bytes held by the resident layers' shared-expert gate/up/down buffers (each distinct buffer once).</summary>
    internal long SharedExpertBufferBytes
    {
        get
        {
            long total = 0;
            foreach (var b in _residentMoeBundles)
            {
                if (b is null) continue;
                var seen = new HashSet<VulkanDevice.Buffer>(ReferenceEqualityComparer.Instance as IEqualityComparer<VulkanDevice.Buffer>);
                foreach (var buf in new[] { b.SharedGate, b.SharedUp, b.SharedDown, b.SharedGateQ8, b.SharedUpQ8 })
                    if (buf is not null && seen.Add(buf)) total += (long)buf.Size;
            }
            return total;
        }
    }

    /// <summary><see cref="VulkanNemotronHKvCache.BufferEpoch"/> when this model last dropped its descriptor caches.</summary>
    private long _seenKvBufferEpoch = -1;

    /// <summary>Creates a sparse <see cref="VulkanNemotronHKvCache"/> sized for this model.</summary>
    public VulkanNemotronHKvCache CreateKvCache(int maxSeqLen)
        => new(_device, _kvSlotForLayer, _attentionLayerCount,
               Config.NumKvHeads, Config.HeadDim, maxSeqLen,
               growthLimit: Config.MaxSequenceLength);   // may grow to the context window, admitted against free memory (#1919)

    /// <summary>Creates a sparse KV cache with an explicit element format and (optionally) lazy growth (Qwen4-Exp, issue #437).</summary>
    /// <param name="maxSeqLen">Initial logical capacity in positions.</param>
    /// <param name="storage">Element format of the K/V rows.</param>
    /// <param name="lazy">Allocate on demand (the forward must call <see cref="VulkanNemotronHKvCache.PrepareForForward"/>).</param>
    /// <param name="growthLimit">Largest capacity <see cref="IKvCache.TryGrowTo"/> may reach (issue #1100); 0 = never grows.</param>
    /// <returns>The new cache.</returns>
    internal VulkanNemotronHKvCache CreateKvCache(int maxSeqLen, VulkanKvStorage storage, bool lazy, int growthLimit = 0)
        => new(_device, _kvSlotForLayer, _attentionLayerCount,
               Config.NumKvHeads, Config.HeadDim, maxSeqLen, storage, lazy, growthLimit);

    /// <summary>Creates an in-place TurboQuant KV cache (#2299) with the given codec constants.</summary>
    internal VulkanNemotronHKvCache CreateKvCache(int maxSeqLen, VulkanTqConstants tq, bool lazy, int growthLimit = 0)
        => new(_device, _kvSlotForLayer, _attentionLayerCount,
               Config.NumKvHeads, Config.HeadDim, maxSeqLen, tq, lazy, growthLimit);

    /// <summary>
    /// Creates a fresh per-sequence <see cref="VulkanGdnStateCache"/> sized for this
    /// model's GDN-layer count. The scheduler / multi-seq dispatcher should
    /// allocate one of these per active sequence and pass it via
    /// <see cref="SequenceForwardRequest.GdnState"/>; without that, multi-seq
    /// dispatch leaks recurrent state across sequences.
    /// </summary>
    public VulkanGdnStateCache CreateGdnStateCache()
        => new(_device, _gdn, _gdnCache.NumGdnLayers);

    /// <summary>
    /// Resident (device-local, packed-quant) MoE banks versus per-layer transient upload. The transient path measured 0.09 tok/s
    /// decode on Qwen3.6-35B-A3B Q4_K_M (3.25 tok/s prefill) against 13-18 / 23-75 tok/s resident (#635), so resident is the default
    /// whenever the GGUF payload (+15% headroom for KV, scratch and bank re-packing) fits the device's resident capacity (device-local heap, plus the GTT heaps on a UMA iGPU - #812: on the 512 MB BIOS split the 68 GiB device-local heap alone made 122B fall to the 0.01 tok/s transient path). <c>DOTLLM_VK_MOE_RESIDENT</c>
    /// =1 forces it on, =0 forces it off. Synthetic fixtures (no GGUF) keep the transient path.
    /// </summary>
    private static bool ResolveResidentMoe(VulkanDevice device, GgufFile? gguf)
    {
        string? env = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_RESIDENT");
        if (env == "1") return true;
        if (env == "0" || gguf is null) return false;
        return gguf.DataSectionLength * 1.15 < device.ResidentCapacityBytes();
    }

    private VulkanQwen3MoeHybridTransformerModel(
        VulkanDevice device, bool ownsDevice,
        ModelConfig config,
        GgufFile? gguf,
        Qwen3MoeHybridTransformerModel? cpuModel,
        Qwen3MoeLayerWeights[] cpuLayers,
        VulkanQwen3MoeHybridWeights weights,
        VulkanQwen3MoeHybridForwardState state,
        VulkanGdnStateCache gdnCache,
        VulkanQwen3MoeHybridKernels kernels,
        int[] kvSlotForLayer, int attentionLayerCount,
        int[] gdnLayerOrdinal,
        int ropeDim, float ropeTheta,
        int nCpuMoeLayers)
    {
        _device = device;
        _ownsDevice = ownsDevice;
        Config = config;
        _gguf = gguf;
        _cpuModel = cpuModel;
        _cpuLayers = cpuLayers;
        _weights = weights;
        _state = state;
        _gdnCache = gdnCache;
        _kernels = kernels;
        _q4kDecode = kernels.Q4KDecodeOnRows;

        // Issue #1686: Qwen3.5/3.6 MoE full-attention layers (Qwen3.6-35B-A3B: 16 query heads over 2 KV heads, head_dim 256) take the
        // GQA-grouped split-KV decode pass, reading each cached row once per (KV head, sub-group) instead of once per query head.
        // Qwen3MoeHybrid only: qwen4exp (#818) and the LFM2-MoE host reuse this class and stay on the per-head pass (qwen4exp was
        // refuted at <= 2K, #885). DOTLLM_VULKAN_SPLITKV_GQA=0 restores the per-head pass.
        if (config.Architecture == Architecture.Qwen3MoeHybrid)
            _kernels.EnableGqaDecode();
        // Issue #1794: Clover's official Q4_K_M keeps layer 0's routed banks in Q8_0. Off the grouped path that ONE layer took the F32-in
        // indexed kernels and ~1.3 s of a 1.7 s pp512 (the other 39 layers group). Opt both Q8_0 gate/up switches in, as the LFM2-MoE host
        // does (#1015); other Qwen3MoeHybrid files keep their previous path. DOTLLM_VK_CLOVER_Q8_GROUPED=0 restores it for A/B.
        if (config.Clover is not null && Environment.GetEnvironmentVariable("DOTLLM_VK_CLOVER_Q8_GROUPED") != "0")
        {
            Q8GroupedGateUp = true;
            Q8GateUpMmvq = true;
        }
        _layout = config.HybridLayout!;
        _gdn = config.GdnConfig ?? default;   // null for the LFM2-MoE headless host (#1015)
        _kvSlotForLayer = kvSlotForLayer;
        _attentionLayerCount = attentionLayerCount;
        _gdnLayerOrdinal = gdnLayerOrdinal;
        _ropeDim = ropeDim;
        _ropeTheta = ropeTheta;

        _submit = device.CreateSubmitContext();

        _residentMoeEnabled = ResolveResidentMoe(device, gguf);
        if (config.Moe is { } moeCfg)
        {
            _moeUnitScale = device.AllocateDeviceLocal((long)moeCfg.NumExperts * sizeof(float));
            float[] ones = new float[moeCfg.NumExperts];
            Array.Fill(ones, 1f);
            device.Upload(ones, _moeUnitScale);
        }
        _residentMoeBundles = new VulkanQwen3MoeMoeUpload.LayerBundle?[cpuLayers.Length];
        // #383/#633: dp4a indexed-matmul MMQ for Q4_K-resident gate/up (+ Q5_K down) banks. Default-on after real-model validation
        // (Qwen3.6-35B-A3B Q4_K_M, Strix Halo: pp128 23 -> 75, tg 13.3 -> 18.1 tok/s, PPL within noise); DOTLLM_VK_MOE_INDEXED_MMQ=0 opts out.
        _moeIndexedMmqEnabled =
            !string.Equals(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_INDEXED_MMQ"), "0", StringComparison.Ordinal);   // default-on (#633); =0 opts out

        int n = Math.Clamp(nCpuMoeLayers, 0, cpuLayers.Length);
        NCpuMoeLayers = n;
        _cpuMoeLayer = new bool[cpuLayers.Length];
        long savedBytes = 0;
        int hiddenSize = config.HiddenSize;
        for (int i = 0; i < n; i++)
        {
            _cpuMoeLayer[i] = true;
            var m = cpuLayers[i].Moe;
            long w1Elems = (long)m.IntermediateSize * hiddenSize;
            long w2Elems = (long)hiddenSize * m.IntermediateSize;
            long perExpertBytes = (2 * w1Elems + w2Elems) * sizeof(float);
            savedBytes += perExpertBytes * m.NumExperts;
        }
        EstimatedCpuOffloadVramSavedBytes = savedBytes;
    }

    /// <summary>
    /// Loads the Qwen3MoeHybrid model from a GGUF file onto a Vulkan device.
    /// Token-mixing weights upload immediately; MoE routed experts stay on
    /// the host (as raw quant views inside <see cref="Qwen3MoeLayerWeights.Moe"/>)
    /// and are streamed to the GPU on demand per layer.
    /// </summary>
    /// <param name="device">Vulkan device.</param>
    /// <param name="gguf">Source GGUF file.</param>
    /// <param name="config">Model configuration.</param>
    /// <param name="spvDir">Directory containing compiled SPIR-V shaders.</param>
    /// <param name="nCpuMoeLayers">
    /// CPU/GPU expert placement (#370, llama.cpp <c>--n-cpu-moe</c> shorthand
    /// equivalent): the first <paramref name="nCpuMoeLayers"/> layers (by
    /// index) run their routed MoE expert compute on the CPU instead of
    /// uploading a GPU bank — trading decode/prefill throughput for reduced
    /// device memory. Negative (default) falls back to the
    /// <c>DOTLLM_N_CPU_MOE</c> environment variable (0 when unset — no
    /// offload, identical to pre-#370 behaviour). Clamped to
    /// <c>[0, config.NumLayers]</c>.
    /// </param>
    public static VulkanQwen3MoeHybridTransformerModel BuildFromGguf(
        VulkanDevice device, GgufFile gguf, ModelConfig config, string spvDir,
        int nCpuMoeLayers = -1)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(spvDir);

        if (config.Architecture != Architecture.Qwen3MoeHybrid)
            throw new ArgumentException(
                $"VulkanQwen3MoeHybridTransformerModel requires Architecture.Qwen3MoeHybrid, got {config.Architecture}.",
                nameof(config));
        if (config.HybridLayout is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have HybridLayout populated.", nameof(config));
        if (config.GdnConfig is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have GdnConfig populated.", nameof(config));
        if (config.Moe is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have Moe populated.", nameof(config));

        // Reuse the CPU loader to derive Qwen3MoeLayerWeights[] (which holds the
        // raw quant view of routed experts and the small F32 norm/conv vectors).
        // The CPU model owns dispose of the GgufFile mmap; we keep it alive too.
        var cpuModel = Qwen3MoeHybridTransformerModel.LoadFromGguf(gguf, config);
        var cpuLayers = ExtractCpuLayers(cpuModel);
        var outputNormWeight = ExtractOutputNormWeight(cpuModel);
        var (tokenEmbedPtr, tokenEmbedQt) = ExtractTokenEmbed(cpuModel);
        var (outputPtr, outputQt, outputM, outputK) = ExtractOutput(cpuModel);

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
                    $"Qwen3MoeHybrid rope_dim={ropeDim} must be even for pair-wise rotation.");
            if (ropeDim > config.HeadDim)
                throw new InvalidDataException(
                    $"Qwen3MoeHybrid rope_dim={ropeDim} exceeds head_dim={config.HeadDim}.");
        }

        // Upload all token-mixing weights (norm, GDN per-layer, full-attn per-layer,
        // token embedding, output norm, LM head). Routed MoE banks follow after the
        // model is built: resident at load when they fit (#1224), else streamed per layer.
        var weights = VulkanQwen3MoeHybridWeights.Upload(device, config, cpuLayers, outputNormWeight,
            tokenEmbedPtr, tokenEmbedQt, outputPtr, outputQt, outputM, outputK);
        weights.SiteEmbedTable = new ModelSiteTable(tokenEmbedPtr, tokenEmbedQt, config.VocabSize, config.HiddenSize); weights.SiteHeadTable = new ModelSiteTable(outputPtr, outputQt, config.VocabSize, config.HiddenSize);   // #2333

        var state = new VulkanQwen3MoeHybridForwardState(device, config, gdn, initialSeqLen: 1);
        var gdnCache = new VulkanGdnStateCache(device, gdn, gdnOrdinal);

        var kernels = VulkanQwen3MoeHybridKernels.Create(device, spvDir, config.HeadDim, config.Architecture);

        var model = new VulkanQwen3MoeHybridTransformerModel(
            device, ownsDevice: false,
            config, gguf, cpuModel, cpuLayers, weights, state, gdnCache, kernels,
            kvSlotForLayer, attentionLayerCount, gdnLayerOrdinal,
            ropeDim, ropeTheta, ResolveNCpuMoeLayers(nCpuMoeLayers));
        model._iqF16Prefill = CreateIqF16Prefill(device, spvDir, config, kernels);
        model._cloverSpvDir = spvDir;   // #1815: the block-preview kernels load lazily on the first preview
        try
        {
            model.UploadResidentMoeBanks();   // #1224: at load, not inside the first forward
        }
        catch
        {
            model.Dispose();
            throw;
        }
        model.UploadMtpHeadIfPresent();   // #1188: null without a head (or without resident MoE)
        if (gdnOrdinal > 0 && gdn.DState <= 128 && GdnScanMultiTokenSnapshotF32Kernel.IsAvailable(spvDir))
            model._rowSnapScan = GdnScanMultiTokenSnapshotF32Kernel.Create(device, spvDir, kernels.GdnScanMultiToken.ActiveVariant, gdn.DState);   // #1220: mirror decode
        return model;
    }

    /// <summary>
    /// Builds a Vulkan Qwen3MoeHybrid model from caller-owned, pre-built
    /// <see cref="Qwen3MoeLayerWeights"/> — used by synthetic-fixture parity tests
    /// that bypass the GGUF loader. The caller retains ownership of every
    /// unmanaged pointer (token embed, output, plus every projection inside
    /// <paramref name="cpuLayers"/>, including routed MoE expert banks).
    /// </summary>
    /// <remarks>
    /// Mirrors the signature of <see cref="VulkanNemotronHTransformerModel"/>'s
    /// <c>BuildFromPrebuiltWeights</c>. The constructed Vulkan model holds
    /// <see langword="null"/> for both the <c>gguf</c> and <c>cpuModel</c> slots —
    /// disposal frees only device-side weights, forward scratch, the GDN state
    /// cache, and kernels; weight memory belongs to the caller.
    /// </remarks>
    internal static VulkanQwen3MoeHybridTransformerModel BuildFromPrebuiltWeights(
        VulkanDevice device,
        ModelConfig config,
        Qwen3MoeLayerWeights[] cpuLayers,
        float[] outputNormWeight,
        nint outputWeight, QuantizationType outputQt, int outputM, int outputK,
        nint tokenEmbedWeight, QuantizationType tokenEmbedQt,
        string spvDir,
        int nCpuMoeLayers = -1,
        bool hostTokenEmbedding = false)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(cpuLayers);
        ArgumentNullException.ThrowIfNull(outputNormWeight);
        ArgumentNullException.ThrowIfNull(spvDir);

        // Qwen4Exp (#818) reuses this class as its GDN / full-attention / MoE building-block set (VulkanQwen4ExpTransformerModel).
        if (config.Architecture is not (Architecture.Qwen3MoeHybrid or Architecture.Qwen4Exp))
            throw new ArgumentException(
                $"VulkanQwen3MoeHybridTransformerModel requires Architecture.Qwen3MoeHybrid, got {config.Architecture}.",
                nameof(config));
        if (config.HybridLayout is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have HybridLayout populated.", nameof(config));
        if (config.GdnConfig is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have GdnConfig populated.", nameof(config));
        if (config.Moe is null)
            throw new ArgumentException("Qwen3MoeHybrid config must have Moe populated.", nameof(config));
        if (cpuLayers.Length != config.NumLayers)
            throw new ArgumentException(
                $"cpuLayers length {cpuLayers.Length} != config.NumLayers {config.NumLayers}.", nameof(cpuLayers));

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
                throw new ArgumentException(
                    $"Qwen3MoeHybrid rope_dim={ropeDim} must be even for pair-wise rotation.", nameof(config));
            if (ropeDim > config.HeadDim)
                throw new ArgumentException(
                    $"Qwen3MoeHybrid rope_dim={ropeDim} exceeds head_dim={config.HeadDim}.", nameof(config));
        }

        // Upload token-mixing weights (norm, GDN per-layer, full-attn per-layer,
        // token embedding, output norm, LM head). Routed MoE banks stay on host
        // inside cpuLayers[*].Moe and stream per layer in the forward pass — same
        // policy as BuildFromGguf.
        var weights = VulkanQwen3MoeHybridWeights.Upload(device, config, cpuLayers, outputNormWeight,
            tokenEmbedWeight, tokenEmbedQt, outputWeight, outputQt, outputM, outputK, hostTokenEmbedding);
        weights.SiteEmbedTable = new ModelSiteTable(tokenEmbedWeight, tokenEmbedQt, config.VocabSize, config.HiddenSize); weights.SiteHeadTable = new ModelSiteTable(outputWeight, outputQt, config.VocabSize, config.HiddenSize);   // #2333

        var state = new VulkanQwen3MoeHybridForwardState(device, config, gdn, initialSeqLen: 1);
        var gdnCache = new VulkanGdnStateCache(device, gdn, gdnOrdinal);

        var kernels = VulkanQwen3MoeHybridKernels.Create(device, spvDir, config.HeadDim, config.Architecture);

        var model = new VulkanQwen3MoeHybridTransformerModel(
            device, ownsDevice: false,
            config, gguf: null, cpuModel: null, cpuLayers, weights, state, gdnCache, kernels,
            kvSlotForLayer, attentionLayerCount, gdnLayerOrdinal,
            ropeDim, ropeTheta, ResolveNCpuMoeLayers(nCpuMoeLayers));
        model._iqF16Prefill = CreateIqF16Prefill(device, spvDir, config, kernels);
        model._cloverSpvDir = spvDir;   // #1815: the block-preview kernels load lazily on the first preview
        return model;
    }

    // ── CPU-model accessors (we share the CPU loader; reach into its layers) ─

    private static Qwen3MoeLayerWeights[] ExtractCpuLayers(Qwen3MoeHybridTransformerModel m)
    {
        // The CPU model holds `_layers` privately. Surface it via reflection — the
        // alternative is plumbing a public accessor through DotLLM.Models, which
        // would widen the public API for a single internal consumer.
        var fi = typeof(Qwen3MoeHybridTransformerModel)
            .GetField("_layers", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException("Qwen3MoeHybridTransformerModel._layers field missing.");
        return (Qwen3MoeLayerWeights[])fi.GetValue(m)!;
    }

    private static float[] ExtractOutputNormWeight(Qwen3MoeHybridTransformerModel m)
    {
        var fi = typeof(Qwen3MoeHybridTransformerModel)
            .GetField("_outputNormWeight", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
        return (float[])fi.GetValue(m)!;
    }

    private static (nint ptr, QuantizationType qt) ExtractTokenEmbed(Qwen3MoeHybridTransformerModel m)
    {
        var t = typeof(Qwen3MoeHybridTransformerModel);
        var ptr = (nint)t.GetField("_tokenEmbedWeight", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(m)!;
        var qt = (QuantizationType)t.GetField("_tokenEmbedQuantType", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(m)!;
        return (ptr, qt);
    }

    private static (nint ptr, QuantizationType qt, int outputDim, int inputDim) ExtractOutput(Qwen3MoeHybridTransformerModel m)
    {
        var t = typeof(Qwen3MoeHybridTransformerModel);
        var ptr = (nint)t.GetField("_outputWeight", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(m)!;
        var qt = (QuantizationType)t.GetField("_outputQuantType", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(m)!;
        var outDim = (int)t.GetField("_outputOutputDim", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(m)!;
        var inDim = (int)t.GetField("_outputInputDim", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!.GetValue(m)!;
        return (ptr, qt, outDim, inDim);
    }

    // Coarse env-gated prefill profiler (DOTLLM_VULKAN_MOE_PREFILL_PROFILE=1), mirroring
    // VulkanTransformerModel's per-category profiler but at per-layer-submission
    // granularity (2a token-mixing vs 2b MoE FFN) since this model already issues one
    // SubmitAndWait per phase per layer -- no extra mid-command-buffer splits needed.
    private static readonly bool MoePrefillProfileEnabled =
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_MOE_PREFILL_PROFILE") == "1";
    // Per-STAGE split-submit timing inside the routed-MoE prefill layer (DOTLLM_VULKAN_MOE_STAGE_PROFILE=1): after each stage the
    // command buffer is submitted and waited, so the stage's wall time is attributed to it (sync cost ~50 us per stage is included).
    // Diagnostic only; the totals are printed next to the coarse profile.
    private static bool MoeStageProfileEnabled =
        Environment.GetEnvironmentVariable("DOTLLM_VULKAN_MOE_STAGE_PROFILE") == "1";
    /// <summary>Runtime switch for the split-submit stage timing (#876 probe; also on at startup via the env var). When on, token-mixing stages are timed at 1 row too.</summary>
    internal static bool StageProfileEnabled { get => MoeStageProfileEnabled; set => MoeStageProfileEnabled = value; }
    /// <summary>Accumulated per-stage wall ms since the last <see cref="TakeStageTimes"/>.</summary>
    internal Dictionary<string, double> TakeStageTimes()
    {
        if (_tsCount > 1) CollectStageTimestamps();
        var d = new Dictionary<string, double>(_moeStageMs); _moeStageMs.Clear(); return d;
    }
    internal void Q4Stage(string name) => MoeStage(name == "moe_total" && Q4MoeClassLast is not null ? name + Q4MoeClassLast : name);
    /// <summary>Charges host-measured ms to a stage label (#885 diagnostic; only while stage profiling is on).</summary>
    internal void Q4AddStageMs(string name, double ms) { if (MoeStageProfileEnabled) _moeStageMs[name] = _moeStageMs.GetValueOrDefault(name) + ms; }
    internal bool Q4StageProfiling => MoeStageProfileEnabled;
    internal void Q4StageBegin() { if (StageTimestamps && MoeStageProfileEnabled) TsBegin(); else MoeStageBegin(); }
    private readonly Dictionary<string, double> _moeStageMs = new();
    private long _moeStageLast;

    // GPU-timestamp stage mode (#885): DOTLLM_VK_STAGE_TS=1 or StageTimestamps=true. Instead of submit+wait per stage (which pays ~50 us of
    // fence round trip each and distorts a 2000-dispatch decode), each stage writes a BOTTOM_OF_PIPE timestamp into the one command buffer
    // and the delta to the previous stamp is charged to the stage label. The run keeps its real submission structure.
    internal static bool StageTimestamps { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_STAGE_TS") == "1";
    private const int TsMax = 32768;   // #2239 P2: row-blocked GR reads stamp per block (pp2048 at 64-row blocks needs ~11K)
    private nint _tsPool;
    private int _tsCount;
    private readonly string[] _tsLabels = new string[TsMax];
    private readonly ulong[] _tsScratch = new ulong[TsMax];

    private void TsStamp(string label)
    {
        if (_tsPool == 0 || _tsCount >= TsMax) return;
        _tsLabels[_tsCount] = label;
        VulkanApi.vkCmdWriteTimestamp(_submit.CommandBuffer, VkPipelineStageFlags.BottomOfPipe, _tsPool, (uint)_tsCount++);
    }

    private unsafe void CollectStageTimestamps()
    {
        int n = _tsCount; _tsCount = 0;
        fixed (ulong* p = _tsScratch)
        {
            if (VulkanApi.vkGetQueryPoolResults(_device.Handle, _tsPool, 0, (uint)n, (nuint)(n * sizeof(ulong)), (nint)p, sizeof(ulong), flags: 0x1 | 0x2) < 0) return;
        }
        double toMs = _device.TimestampPeriodNs / 1_000_000.0;
        for (int i = 1; i < n; i++)
            _moeStageMs[_tsLabels[i]] = _moeStageMs.GetValueOrDefault(_tsLabels[i]) + (_tsScratch[i] - _tsScratch[i - 1]) * toMs;
    }

    private void MoeStageBegin()
    {
        if (!MoeStageProfileEnabled || StageTimestamps) return;
        _moeStageLast = System.Diagnostics.Stopwatch.GetTimestamp();
    }

    private void TsBegin()
    {
        {
            if (_tsPool == 0)
            {
                var qci = new VkQueryPoolCreateInfo { sType = 11, queryType = 2, queryCount = TsMax };
                if (VulkanApi.vkCreateQueryPool(_device.Handle, qci, 0, out _tsPool) < 0) { _tsPool = 0; return; }
            }
            if (_tsCount > 1) CollectStageTimestamps();
            _tsCount = 0;
            VulkanApi.SkipDispatches = false;
            VulkanApi.vkCmdResetQueryPool(_submit.CommandBuffer, _tsPool, 0, TsMax);
            TsStamp("~begin");
        }
    }

    /// <summary>Token-mixing stage marker: only meaningful on the per-layer-submit prefill path (never inside the fused decode buffer).</summary>
    private void TmStage(string name, int seqLen)
    {
        if (MoeStageProfileEnabled) MoeStage(name);
    }

    /// <summary>Perturbation probe (#1362, diagnostic only): "scatter" / "shared" makes the routed-MoE layer skip that dispatch (output is garbage; timing only).</summary>
    internal static string? PerturbSkip { get; set; }

    /// <summary>Perturbation (#1334): <c>DOTLLM_VK_PERTURB=target=after1|after2</c> suppresses every dispatch recorded between the stage marker named in <c>after</c> and the marker <c>target</c> (timing attribution only; needs stage profiling on).</summary>
    internal static string? PerturbTarget { get; set; }
    internal static string[] PerturbAfter { get; set; } = [];
    static VulkanQwen3MoeHybridTransformerModel()
    {
        if (Environment.GetEnvironmentVariable("DOTLLM_VK_PERTURB") is { Length: > 0 } pv && pv.Split('=', 2) is [var t, var af]) { PerturbTarget = t; PerturbAfter = af.Split('|'); }
    }

    private void MoeStage(string name)
    {
        if (PerturbTarget is not null)
        {
            if (name == PerturbTarget) VulkanApi.SkipDispatches = false;
            else if (Array.IndexOf(PerturbAfter, name) >= 0) VulkanApi.SkipDispatches = true;
        }
        if (!MoeStageProfileEnabled) return;
        if (Q4MoeClass is not null) name += Q4MoeClass;   // #2239 S0: class-suffixed MoE rows (only set inside Q4RecordMoe)
        if (StageTimestamps) { TsStamp(name); return; }
        KernelSupport.ComputeToHostBarrier(_submit.CommandBuffer);
        _submit.SubmitAndWait();
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        double ms = (now - _moeStageLast) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        _moeStageMs[name] = _moeStageMs.GetValueOrDefault(name) + ms;
        _submit.Begin();
        KernelSupport.HostToComputeBarrier(_submit.CommandBuffer);
        _moeStageLast = System.Diagnostics.Stopwatch.GetTimestamp();
    }

    private double _profAttnMs;
    private double _profMoeMs;
    private double _profEmbedMs;
    private double _profHeadMs;

    private static double ProfElapsedMs(ref long lastTicks)
    {
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        double ms = (now - lastTicks) * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        lastTicks = now;
        return ms;
    }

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
    /// model-owned default cache — safe only for single-sequence dispatch from a
    /// freshly-constructed model. Multi-seq batched dispatch via
    /// <see cref="ForwardBatch"/> supplies a fresh per-seq
    /// <see cref="VulkanGdnStateCache"/> for each request to keep recurrent state
    /// isolated.
    /// </summary>
    /// <param name="tokenIds">Input token IDs.</param>
    /// <param name="positions">Position indices for each token.</param>
    /// <param name="deviceId">Target device for the returned tensor.</param>
    /// <param name="kvCache">Optional per-seq KV-cache for the GQA layers.</param>
    /// <param name="gdnState">
    /// Optional per-seq GDN recurrent state container. Must be a
    /// <see cref="VulkanGdnStateCache"/> sized for this model's GDN-layer count.
    /// </param>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId,
                           IKvCache? kvCache, IGdnState? gdnState)
        => Forward(tokenIds, positions, deviceId, kvCache, gdnState, mtpState: null);

    /// <summary>
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IGdnState?)"/> that also feeds the MTP head (#1188) when
    /// <paramref name="mtpState"/> is a <see cref="VulkanMtpState"/> on a model with a head: captures the post-final-norm rows and absorbs the
    /// batch into the head's KV. Logits are unaffected.
    /// </summary>
    /// <param name="tokenIds">Input token IDs.</param>
    /// <param name="positions">Position of each token.</param>
    /// <param name="deviceId">Ignored (logits are returned on the host).</param>
    /// <param name="kvCache">Trunk KV cache.</param>
    /// <param name="gdnState">Per-sequence GDN state, or null for the model-owned one.</param>
    /// <param name="mtpState">The sequence's MTP state, or null.</param>
    /// <returns>Logits, one row per input position for a short batch (see <see cref="MaxAllRowLogitsSeqLen"/>), else the last row.</returns>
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
        var mtpCapture = _mtpHead is not null ? mtpState as VulkanMtpState : null;
        // Resolve per-seq GDN state container; model-owned _gdnCache is the
        // backwards-compat fallback for single-seq Forward callers.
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
                $"VulkanQwen3MoeHybridTransformerModel requires a VulkanGdnStateCache; got {gdnState.GetType().Name}.",
                nameof(gdnState));
        }

        if (tokenIds.Length != positions.Length)
            throw new ArgumentException("tokenIds and positions must have the same length.");
        int seqLen = tokenIds.Length;
        if (seqLen == 0) throw new ArgumentException("tokenIds must be non-empty.", nameof(tokenIds));

        int hiddenSize = Config.HiddenSize;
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

        bool resized = _state.EnsureCapacity(seqLen);
        // An eager KV growth between forwards (a session's TryGrowTo, issue #1919) frees and re-creates the K/V buffers: drop the
        // handle-keyed descriptor caches, a recycled handle would otherwise bind a set naming the freed buffer and read zeros.
        resized |= VulkanNemotronHKvCache.PrepareForForward(null, 0, ref _seenKvBufferEpoch);
        if (resized) { _kernels.InvalidateAll(); _iqF16Prefill?.InvalidateDescriptorCache(); ResidualModifier?.InvalidateDescriptorCache(); InvalidateLoraCaches(); }

        // Rows the LM head covers (#1188): every row of a short batch (a speculative verify is K+1 rows and is indexed row by row), the last
        // row of a long prefill. Resolved before any recording: growing the buffer invalidates the descriptor caches.
        int headRows = seqLen <= _allRowLogitsLimit ? seqLen : 1;
        var logitsBuf = headRows == 1 ? _state.Logits : EnsureMultiRowLogits(headRows, vocabSize);

        // #1786: a forward that starts at position 0 on the model-owned state is a new sequence (with or without a KV cache, #2531): drop the previous prompt's model-owned
        // GDN + conv state before recording. Mirrors the CPU host; a caller-threaded state is never touched. Only here, after the argument checks and the scratch, K/V and
        // multi-row logits growth above (#2539): a refused forward leaves the state as it was. Before the fused single-token decode below, which a position-0 forward can take.
        if (gdnState is null && positions[0] == 0)
            ResetSequenceState();

        // Any other forward moves the model-owned GDN state on, so earlier row snapshots no longer describe it (#1188).
        if (ReferenceEquals(gdnCache, _gdnCache) && _rowSnaps is not { Rows: > 0 })
            _rowSnapValid = 0;

        UploadPositions(positions);

        var kinds = _layout.LayerKind;
        bool profActive = MoePrefillProfileEnabled && seqLen > 1;
        if (profActive) { _profAttnMs = _profMoeMs = _profEmbedMs = _profHeadMs = 0; }
        long profT0 = profActive ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;

        // Single-token decode with resident fast-path banks in every layer: the whole forward is ONE command buffer (see ForwardDecodeFused).
        if (seqLen == 1 && mtpCapture is null && ResidualModifier is null && FuseDecodeEnabled && LoraBypassesFusedRoutes && CanFuseMoeDecode(hiddenSize))
            LoraFusedDecodeBypasses++;   // #2121: the single command buffer has no delta hooks; an adapter takes the per-layer route below
        if (seqLen == 1 && mtpCapture is null && ResidualModifier is null && FuseDecodeEnabled && LoraRoutes.FusedSingleToken(LoraBypassesFusedRoutes) && CanFuseMoeDecode(hiddenSize))
        {
            if (taps is null)
                return ForwardDecodeFused(tokenIds, positions, gdnCache, kvCache, kinds, hiddenSize, vocabSize, numHeads, numKvHeads, headDim, eps);
            // A hidden-state tap needs the layer boundaries the single fused command buffer does not have: take the per-layer loop (#1920).
            HiddenStateTapRegistry.PathCounters.AddVulkanFusedDecodeBypassed();
            VulkanHiddenStateTaps.LogOnce("fused-decode", "a hidden-state tap is attached: single-token MoE decode uses the per-layer path instead of the fused decode.");
        }
        if (taps is not null) tapState!.BeginSynchronous(taps, seqLen);

        // ── 1. Token embedding (single submission) ────────────────────────────
        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);
        RecordEmbeddingGather(cmdBuf, tokenIds);
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        if (_currentLora is not null) ModelSite.ApplyEmbedding(cmdBuf, _currentLora, tokenIds, _state.HiddenState, Config.VocabSize, hiddenSize);   // #2333
        _submit.SubmitAndWait();
        if (profActive) { _profEmbedMs += ProfElapsedMs(ref profT0); }
        if (taps is not null
            && !tapState!.DeliverFromDevice(HookPoint.PostEmbedding, -1, _state.HiddenState, seqLen - 1, positions, out tapAbortAt))
            return FinishTapAbort(tapAbortAt, kvCache, gdnState);

        // ── 2. Per-layer body. Two submissions per layer: one for the
        //      token-mixing path, one for the MoE FFN (which needs a host
        //      dequant + upload of the routed experts in between). ────────────
        var residualModifier = ResidualModifier;
        for (int layer = 0; layer < _cpuLayers.Length; layer++)
        {
            var lw = _cpuLayers[layer];
            ref readonly var layerBuf = ref _weights.Layers[layer];

            // ── 2a. Token-mixing submission ─────────────────────────────────
            _submit.Begin();
            cmdBuf = _submit.CommandBuffer;
            MoeStageBegin();
            KernelSupport.HostToComputeBarrier(cmdBuf);
            RecordMoeHybridTokenMixing(cmdBuf, layer, layerBuf, kinds, seqLen, hiddenSize, eps, positions, gdnCache, kvCache, numHeads, numKvHeads, headDim);
            KernelSupport.ComputeToHostBarrier(cmdBuf);
            _submit.SubmitAndWait();
            if (profActive) { _profAttnMs += ProfElapsedMs(ref profT0); }

            // ── 2b. MoE submission. Per-layer CPU/GPU expert placement (#370,
            //        `DOTLLM_N_CPU_MOE` / explicit nCpuMoeLayers): layers
            //        0..N-1 route their routed-expert compute entirely
            //        through the CPU (never uploading a GPU bank for that
            //        layer — VRAM saved, not just deferred); remaining
            //        layers keep the existing resident/streaming GPU path.
            if (_cpuMoeLayer[layer])
            {
                RunCpuPlacedMoeLayer(layer, layerBuf, seqLen, hiddenSize, eps);
            }
            else
            {
                RunGpuPlacedMoeLayer(layer, lw, layerBuf, seqLen, hiddenSize, eps);
            }
            if (profActive) { _profMoeMs += ProfElapsedMs(ref profT0); }
            // Device-side PostLayer residual modifier (#1919 seam, as the dense hosts): its own submission, in place on the
            // post-layer HiddenState. Null (the default) costs this one branch per layer; a set modifier also bypasses ForwardDecodeFused.
            if (residualModifier is not null && residualModifier.AppliesTo(layer))
            {
                _submit.Begin();
                nint modBuf = _submit.CommandBuffer;
                KernelSupport.HostToComputeBarrier(modBuf);
                residualModifier.Record(modBuf, _state.HiddenState, layer, seqLen, hiddenSize);
                KernelSupport.ComputeToHostBarrier(modBuf);
                _submit.SubmitAndWait();
            }
            if (taps is not null
                && !tapState!.DeliverFromDevice(HookPoint.PostLayer, layer, _state.HiddenState, seqLen - 1, positions, out tapAbortAt))
                return FinishTapAbort(tapAbortAt, kvCache, gdnState);
        }

        if (mtpCapture is not null)
            CaptureMtpRows(mtpCapture, seqLen);

        if (taps is not null
            && (!tapState!.DeliverFromDevice(HookPoint.PreFinalNorm, -1, _state.HiddenState, seqLen - 1, positions, out tapAbortAt)
                || !TapPreLmHead(seqLen, hiddenSize, eps, positions, out tapAbortAt)))
            return FinishTapAbort(tapAbortAt, kvCache, gdnState);

        // ── 3. Final norm + LM head (single submission, headRows trailing rows) ─
        _submit.Begin();
        cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);

        long rowBytes = (long)hiddenSize * sizeof(float);
        long headSrcOffset = (long)(seqLen - headRows) * rowBytes;
        RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.NormOutput,
            srcOffset: (ulong)headSrcOffset, dstOffset: 0, size: (ulong)(headRows * rowBytes));
        KernelSupport.TransferToComputeBarrier(cmdBuf);

        _kernels.RmsNorm.Record(cmdBuf, _state.NormOutput, _weights.OutputNormWeight, _state.NormOutput,
            rowCount: headRows, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        RecordMatmul(cmdBuf, _weights.OutputWeight, _weights.OutputDeviceQuantType,
            _state.NormOutput, logitsBuf,
            outputDim: _weights.OutputOutputDim, inputDim: _weights.OutputInputDim, seqLen: headRows);
        if (_currentLora is not null) ModelSite.ApplyHead(cmdBuf, _currentLora, _state.NormOutput, logitsBuf, headRows, hiddenSize, vocabSize);   // #2333
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _submit.SubmitAndWait();
        if (profActive)
        {
            _profHeadMs += ProfElapsedMs(ref profT0);
            double total = _profEmbedMs + _profAttnMs + _profMoeMs + _profHeadMs;
            Console.Error.WriteLine(
                $"[moe-prefill-profile] seqLen={seqLen} layers={_cpuLayers.Length} total_ms={total:F1}  " +
                $"embed={_profEmbedMs:F1}ms({_profEmbedMs / total * 100:F1}%)  " +
                $"attn(2a)={_profAttnMs:F1}ms({_profAttnMs / total * 100:F1}%)  " +
                $"moe(2b)={_profMoeMs:F1}ms({_profMoeMs / total * 100:F1}%)  " +
                $"head={_profHeadMs:F1}ms({_profHeadMs / total * 100:F1}%)");
            if (MoeStageProfileEnabled && _moeStageMs.Count > 0)
            {
                Console.Error.WriteLine("[moe-stage-profile] " + string.Join("  ",
                    _moeStageMs.OrderByDescending(kv => kv.Value).Select(kv => $"{kv.Key}={kv.Value:F1}ms")));
                _moeStageMs.Clear();
            }
        }

        // ── 4. Download logits ─────────────────────────────────────────────────
        var shape = new TensorShape(headRows, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
        unsafe
        {
            var dest = new Span<float>((void*)result.DataPointer, headRows * vocabSize);
            _device.Download(logitsBuf, dest);
        }
        if (mtpCapture is not null)
        {
            // #2291: the head is the base head: its absorb must not see the adapter scope of an adapter-applied trunk.
            var savedLora = _currentLora; var savedSource = _currentLoraSource;
            _currentLora = null; _currentLoraSource = null;
            try { AbsorbMtp(mtpCapture, tokenIds, positions); }
            finally { _currentLora = savedLora; _currentLoraSource = savedSource; }
        }
        return result;
    }

    /// <summary>
    /// Optional device-side in-place modifier of the residual stream after each layer (<c>HookPoint.PostLayer</c>), the seam the dense
    /// Vulkan hosts have (#1711/#1919). A set modifier takes the per-layer-submission forward (never <c>ForwardDecodeFused</c>); null costs
    /// one branch per layer. Single-threaded per model instance.
    /// </summary>
    public IVulkanResidualModifier? ResidualModifier { get; set; }

    VulkanDevice IVulkanResidualModifierHost.ResidualDevice => _device;

    /// <inheritdoc/>
    /// <remarks>
    /// Re-zeroes the model-owned Gated-DeltaNet state cache used by every forward that does not carry a caller-supplied
    /// per-sequence state container. Callers that treat each forward as an independent sequence
    /// (perplexity windows) must call this between sequences — see issue #261.
    /// </remarks>
    public void ResetSequenceState()
    {
        _gdnCache.Reset();
        _rowSnapValid = 0;   // row snapshots no longer describe the (zeroed) state
    }

    /// <inheritdoc/>
    public bool RequiresPerSequenceState => true;

    /// <inheritdoc/>
    public bool SupportsThreadedSequenceState => true;

    /// <inheritdoc/>
    public IRecurrentSequenceState? CreateSequenceState() => CreateGdnStateCache();

    /// <summary>
    /// Phase 5f mirror — Qwen3MoeHybrid <c>ForwardBatch</c> override. Loops per-seq
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, IGdnState?)"/>
    /// using each request's caller-supplied <see cref="SequenceForwardRequest.GdnState"/>
    /// so multi-sequence dispatch keeps GDN recurrent state isolated across sequences.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Why no per-layer batched fusion (yet).</b> Every Qwen3MoeHybrid layer is
    /// either a GDN layer (per-token recurrent associative-memory scan that must
    /// thread one sequence's state through tokens in order) or a full-attention
    /// layer wrapped in MoE FFN. The GDN scan cannot share a dispatch across
    /// sequences. MoE routing produces a per-token expert mask that varies across
    /// tokens / sequences, so the indexed-expert matmuls cannot batch at the
    /// <c>seqLen = Σ N_i</c> granularity the dense host uses. The surrounding
    /// matmuls (RMSNorm, projections in / out of the scan) <i>could</i> in
    /// principle batch across sequences within a single seqLen=Σ row stack, but
    /// the win is bounded by Amdahl on the per-seq scan + MoE dispatch — left as
    /// a future workstream (DOTLLM-NN). lm_head fan-out is the same story: it
    /// could batch across simple seqs, but those seqs still need their own GDN
    /// state through every preceding layer, so the per-seq Forward loop already
    /// dispatches lm_head N times anyway.
    /// </para>
    /// <para>
    /// <b>Falling back to model-owned state.</b> Single-seq requests with a null
    /// <see cref="SequenceForwardRequest.GdnState"/> delegate to the per-seq Forward
    /// overload that pre-dates the per-seq state plumbing — the model-owned
    /// <see cref="VulkanGdnStateCache"/> is used as the fallback. This keeps the
    /// shape compatible with the existing single-seq Forward callers and tests.
    /// Multi-seq requests with a null GdnState would silently share the model-owned
    /// cache (corrupting state) — those throw with a clear diagnostic to surface
    /// the misuse loudly.
    /// </para>
    /// </remarks>
    public IReadOnlyList<ITensor> ForwardBatch(
        IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        DrainReleasedLoraOnBasePath();   // #2143: a released adapter's staged copy goes under base-only traffic too
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0) return Array.Empty<ITensor>();

        // #2121: every request carries its own adapter (this host loops the requests, there is no stacked batch): admit all of them before anything runs,
        // so a refusal never leaves earlier requests' recurrent state advanced.
        bool anyAdapter = false;
        for (int i = 0; i < requests.Count; i++)
            if (requests[i].Adapter is { } requestAdapter)
            {
                RequireAdapterAcceptable(requestAdapter);
                anyAdapter = true;
            }
        if (anyAdapter) AdmitBatchLoraUploads(requests);   // #2131 review: device memory too, before any request runs

        // Multi-seq dispatch without per-seq GDN state would silently corrupt the
        // model-owned recurrent state across sequences. Detect this misuse before
        // running anything and emit a diagnostic that names the missing slot.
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

        var results = new ITensor[requests.Count];
        var batchTaps = _tapState?.Registry.Current;
        DotLLM.Core.Diagnostics.AbortableTapKvGuard.RefuseAbortableBatch(batchTaps);   // abort of request i would leave 0..i-1 committed (#1920 I-6)
        bool tapped = batchTaps is not null;
        int done = 0;
        try
        {
            for (int i = 0; i < requests.Count; i++)
            {
                var r = requests[i];
                if (tapped) _tapState!.SeqId = i;
                try
                {
                    results[i] = ForwardAdapter(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.GdnState, r.Adapter, mtpState: null);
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

    // ── Token-mixing path: Gated DeltaNet ────────────────────────────────────

    /// <summary>
    /// Records the GDN token-mixing forward for one layer. Mirrors the CPU
    /// <c>Qwen3MoeHybridTransformerModel.ForwardGdnBody</c>:
    /// (1) project QKV / gate / alpha / beta; (2) decay g = exp(softplus(α+dt)·A) +
    /// sigmoid(β) — fused into a small fixup kernel; (3) Conv1d + SiLU on the
    /// QKV concat; (4) de-interleave Q/K/V, L2-normalise Q and K; (5) seqLen
    /// dispatches of GdnScanStep advancing the state; (6) per-head RMSNorm
    /// + silu(z) gate via the fused post-scan kernel; (7) ssm_out projection
    /// back into NormOutput.
    /// </summary>
    private unsafe void RecordGdnLayer(
        nint cmdBuf, int absoluteLayerIdx, VulkanQwen3MoeHybridWeights.GdnLayerBuffers gdnW,
        int seqLen, float eps, VulkanGdnStateCache gdnCache, GdnPostScanGateF32Kernel? postScanGateOverride = null,
        Q4GdnRowSnapshots? snap = null, Q4GdnReplayRecord? rec = null)
    {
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

        Q4Tap(cmdBuf, "gdn.in_norm", absoluteLayerIdx, _state.NormOutput, seqLen, Config.HiddenSize);   // #2290 test-only taps
        // ── 1. Projections ───────────────────────────────────────────────────
        bool gdnXq = (seqLen == 1 || SmallRowQ8(seqLen)) && gdnW.QkvDeviceQuantType == QuantizationType.Q8_0 && gdnW.GateDeviceQuantType == QuantizationType.Q8_0
            && gdnW.QkvInputDim == gdnW.GateInputDim && TryPrepareQ8Activations(cmdBuf, _state.NormOutput, gdnW.QkvInputDim, seqLen);
        RecordMatmul(cmdBuf, gdnW.QkvWeight, gdnW.QkvDeviceQuantType,
            _state.NormOutput, _state.GdnQkvBuf,
            outputDim: gdnW.QkvOutputDim, inputDim: gdnW.QkvInputDim, seqLen: seqLen, xqReady: gdnXq);
        RecordMatmul(cmdBuf, gdnW.GateWeight, gdnW.GateDeviceQuantType,
            _state.NormOutput, _state.GdnZBuf,
            outputDim: gdnW.GateOutputDim, inputDim: gdnW.GateInputDim, seqLen: seqLen, xqReady: gdnXq);
        // #2239: Q8_0 alpha / beta (the real files' ssm_beta_alpha) read the Q8_1 row the qkv / gate GEMVs just quantised instead of each re-quantising it
        // behind its own barrier (2 of the 263 one-row quantises per decode forward, x30 GDN layers). Same bytes, same kernels: bit-identical.
        bool abXq = GdnAlphaBetaShareQuant && gdnXq && gdnW.AlphaDeviceQuantType == QuantizationType.Q8_0 && gdnW.BetaDeviceQuantType == QuantizationType.Q8_0
            && gdnW.AlphaInputDim == gdnW.QkvInputDim && gdnW.BetaInputDim == gdnW.QkvInputDim;
        if (abXq) GdnAlphaBetaSharedQuantReads++;
        RecordMatmul(cmdBuf, gdnW.AlphaWeight, gdnW.AlphaDeviceQuantType,
            _state.NormOutput, _state.GdnAlphaBuf,
            outputDim: gdnW.AlphaOutputDim, inputDim: gdnW.AlphaInputDim, seqLen: seqLen, xqReady: abXq);
        RecordMatmul(cmdBuf, gdnW.BetaWeight, gdnW.BetaDeviceQuantType,
            _state.NormOutput, _state.GdnBetaBuf,
            outputDim: gdnW.BetaOutputDim, inputDim: gdnW.BetaInputDim, seqLen: seqLen, xqReady: abXq);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (_currentLora is not null)   // #2121: the adapter's input is the post-attn-norm activation; the deltas land before the decay / sigmoid / conv
        {
            ApplyLoraVk(cmdBuf, absoluteLayerIdx, "in_proj_qkv", _state.NormOutput, _state.GdnQkvBuf, seqLen, gdnW.QkvInputDim, gdnW.QkvOutputDim);
            ApplyLoraVk(cmdBuf, absoluteLayerIdx, "in_proj_z", _state.NormOutput, _state.GdnZBuf, seqLen, gdnW.GateInputDim, gdnW.GateOutputDim);
            ApplyLoraVk(cmdBuf, absoluteLayerIdx, "in_proj_a", _state.NormOutput, _state.GdnAlphaBuf, seqLen, gdnW.AlphaInputDim, gdnW.AlphaOutputDim);
            ApplyLoraVk(cmdBuf, absoluteLayerIdx, "in_proj_b", _state.NormOutput, _state.GdnBetaBuf, seqLen, gdnW.BetaInputDim, gdnW.BetaOutputDim);
        }
        Q4Tap(cmdBuf, "gdn.qkv_proj", absoluteLayerIdx, _state.GdnQkvBuf, seqLen, convDim);
        Q4Tap(cmdBuf, "gdn.z_proj", absoluteLayerIdx, _state.GdnZBuf, seqLen, vDim);
        Q4Tap(cmdBuf, "gdn.alpha_proj", absoluteLayerIdx, _state.GdnAlphaBuf, seqLen, nVHead);
        Q4Tap(cmdBuf, "gdn.beta_proj", absoluteLayerIdx, _state.GdnBetaBuf, seqLen, nVHead);
        TmStage("gdn_proj", seqLen);

        // ── 2. Fused on-device decay g and sigmoid(β) ─────────────────────────
        // gdn_decay_f32 fuses (alpha + dt_bias) → softplus → * A → exp into one
        // dispatch over GdnAlphaBuf, then sigmoid_inplace_f32 maps the β
        // projection to the write-gate. Together they replace the previous
        // ComputeDecayAndBetaOnHost roundtrip — eliminating a D2H/H2D pair
        // plus a mid-layer submit/wait per GDN layer (30 GDN layers per forward
        // at qwen35moe-Q35B-A3B scale).
        _kernels.GdnDecay.Record(cmdBuf, _state.GdnAlphaBuf, gdnW.DtBiasDevice, gdnW.ADevice,
            seqLen: seqLen, nVHead: nVHead);
        _kernels.SigmoidInplace.Record(cmdBuf, _state.GdnBetaBuf, n: seqLen * nVHead);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        Q4Tap(cmdBuf, "gdn.decay_g", absoluteLayerIdx, _state.GdnAlphaBuf, seqLen, nVHead);
        Q4Tap(cmdBuf, "gdn.beta_sigmoid", absoluteLayerIdx, _state.GdnBetaBuf, seqLen, nVHead);
        TmStage("gdn_decay", seqLen);

        // ── 3. Conv1d + SiLU ────────────────────────────────────────────────────
        long convStateBytes = (long)(dConv - 1) * convDim * sizeof(float);
        long convDimBytes = (long)convDim * sizeof(float);
        // Issue #695: for real prefills (>= 8 rows) one fused pass reads the conv state and the qkv rows directly (no [state | qkv]
        // concatenation copy), applies SiLU, and writes GdnConvInput; the new conv state is the last (dConv-1) qkv rows. Bit-identical to the
        // copy + conv + SiLU chain below, which short forwards (decode, verify) and DOTLLM_VK_GDN_CONV_FUSED=0 keep.
        var convOut = _state.GdnQkvBuf;
        if (_kernels.GdnConvSilu is { } fusedConv && seqLen >= 8 && snap is null && rec is null && dConv >= 2 && dConv <= GdnConvSiluF32Kernel.MaxConvWidth)
        {
            fusedConv.Record(cmdBuf, convStateBuf, _state.GdnQkvBuf, gdnW.Conv1dWeight, gdnW.Conv1dBias, _state.GdnConvInput,
                dConv: dConv, channels: convDim, seqLen: seqLen);
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.GdnQkvBuf, convStateBuf,
                srcOffset: (ulong)((long)(seqLen - (dConv - 1)) * convDimBytes), dstOffset: 0, size: (ulong)convStateBytes);
            KernelSupport.TransferToComputeBarrier(cmdBuf);
            convOut = _state.GdnConvInput;
            TmStage("gdn_conv_fused", seqLen);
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

            _kernels.Conv1dCausal.Record(cmdBuf, _state.GdnConvInput, gdnW.Conv1dWeight, gdnW.Conv1dBias,
                _state.GdnQkvBuf, dConv: dConv, channels: convDim, seqLen: seqLen);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            TmStage("gdn_conv", seqLen);

            _kernels.SiluInplace.Record(cmdBuf, _state.GdnQkvBuf, n: seqLen * convDim);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            TmStage("gdn_silu", seqLen);

            // Save the trailing (dConv-1) rows of ConvInput back to convState.
            // The CPU reference reads from rows seqLen..(seqLen+dConv-2) of the
            // pre-SiLU ConvInput (NOT the convolved output). Same offset pattern
            // as VulkanNemotronH SSM forward.
            if (convStateBytes > 0)
            {
                KernelSupport.ComputeToTransferBarrier(cmdBuf);
                ulong saveSrc = (ulong)((long)seqLen * convDimBytes);
                // A read-only verify (#2291) leaves the conv state to the commit: the windows of every row are recorded instead.
                if (rec is null)
                    RecordCopyBufferRange(cmdBuf, _state.GdnConvInput, convStateBuf,
                        srcOffset: saveSrc, dstOffset: 0, size: (ulong)convStateBytes);
                // Read-only verify (#2291): the conv window after row t is ConvInput rows t+1 .. t+dConv-1, so all of them lie in rows 1 .. rows+dConv-2: one copy.
                if (rec is not null && rec.Rows > 0)
                    RecordCopyBufferRange(cmdBuf, _state.GdnConvInput, rec.ConvRows,
                        srcOffset: (ulong)convDimBytes, dstOffset: (ulong)rec.ConvOffset(gdnOrdinal, 0),
                        size: (ulong)((long)rec.ConvRowCount(rec.Rows) * convDimBytes));
                // Speculative verify (#820): the conv window after row r is ConvInput rows [r+1, r+dConv-1] (ConvInput = [state | qkv rows]).
                if (snap is not null)
                    for (int r = 0; r < snap.Rows; r++)
                        RecordCopyBufferRange(cmdBuf, _state.GdnConvInput, snap.Conv[gdnOrdinal],
                            srcOffset: (ulong)((long)(r + 1) * convDimBytes), dstOffset: (ulong)(r * convStateBytes), size: (ulong)convStateBytes);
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

        _kernels.GdnL2Normalize.Record(cmdBuf, _state.GdnQBuf, totalHeads: seqLen * nKHead, dState: dState, eps: 1e-6f);
        _kernels.GdnL2Normalize.Record(cmdBuf, _state.GdnKBuf, totalHeads: seqLen * nKHead, dState: dState, eps: 1e-6f);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        Q4Tap(cmdBuf, "gdn.q_l2", absoluteLayerIdx, _state.GdnQBuf, seqLen, kDim);
        Q4Tap(cmdBuf, "gdn.k_l2", absoluteLayerIdx, _state.GdnKBuf, seqLen, kDim);
        Q4Tap(cmdBuf, "gdn.v", absoluteLayerIdx, _state.GdnVBuf, seqLen, vDim);
        TmStage("gdn_split_l2", seqLen);

        // ── 5. GDN scan — single multi-token dispatch ────────────────────────
        // GdnScanMultiToken walks the seqLen loop INSIDE the shader, mutating
        // the per-sequence state matrix between tokens. Replaces the previous
        // host-driven O(seqLen) per-token dispatch + 6 D2D copies per token.
        // Same bit-parity guarantees as the per-token shader, by construction.
        if (rec is not null && rec.Rows > 0)
        {
            // Read-only verify (#2291): record the scan inputs the commit replays into the untouched live state, then scan without writing the state.
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            RecordGdnRowRecs(cmdBuf, rec, gdnOrdinal, rec.Rows, toRecord: true);
            KernelSupport.TransferToComputeBarrier(cmdBuf);
            _kernels.GdnScanMultiToken.Record(cmdBuf,
                state: gdnStateBuf,
                q: _state.GdnQBuf, k: _state.GdnKBuf, v: _state.GdnVBuf,
                g: _state.GdnAlphaBuf, beta: _state.GdnBetaBuf,
                output: _state.GdnOut,
                seqLen: seqLen, nVHead: nVHead, nKHead: nKHead, dState: dState, writeState: Q4MutantVerifyWritesState);
        }
        else
        if (snap is not null && snap.Rows > 0)
            snap.Kernel.Record(cmdBuf,
                state: gdnStateBuf,
                q: _state.GdnQBuf, k: _state.GdnKBuf, v: _state.GdnVBuf,
                g: _state.GdnAlphaBuf, beta: _state.GdnBetaBuf,
                output: _state.GdnOut,
                snapshots: snap.Gdn[gdnOrdinal], snapRows: snap.Rows,
                seqLen: seqLen, nVHead: nVHead, nKHead: nKHead, dState: dState);
        else
        _kernels.GdnScanMultiToken.Record(cmdBuf,
            state: gdnStateBuf,
            q: _state.GdnQBuf, k: _state.GdnKBuf, v: _state.GdnVBuf,
            g: _state.GdnAlphaBuf, beta: _state.GdnBetaBuf,
            output: _state.GdnOut,
            seqLen: seqLen, nVHead: nVHead, nKHead: nKHead, dState: dState);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        Q4Tap(cmdBuf, "gdn.scan_out", absoluteLayerIdx, _state.GdnOut, seqLen, vDim);
        TmStage("gdn_scan", seqLen);

        // ── 6. Per-head RMSNorm × silu(z) gate (fused) ───────────────────────
        // postScanGateOverride: Qwen4-Exp gates with sigmoid(z) where Qwen3.5/3.6 gate with silu(z) (the shipped kernel).
        (postScanGateOverride ?? _kernels.GdnPostScanGate).Record(cmdBuf,
            gdnOut: _state.GdnOut, z: _state.GdnZBuf, ssmNormWeight: gdnW.SsmNormWeight,
            seqLen: seqLen, nVHead: nVHead, dState: dState, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        Q4Tap(cmdBuf, "gdn.postgate", absoluteLayerIdx, _state.GdnOut, seqLen, vDim);
        TmStage("gdn_postgate", seqLen);

        // ── 7. ssm_out projection back into NormOutput ───────────────────────
        RecordMatmul(cmdBuf, gdnW.OutWeight, gdnW.OutDeviceQuantType,
            _state.GdnOut, _state.NormOutput,
            outputDim: gdnW.OutOutputDim, inputDim: gdnW.OutInputDim, seqLen: seqLen);
        if (_currentLora is not null) ApplyLoraVk(cmdBuf, absoluteLayerIdx, "out_proj", _state.GdnOut, _state.NormOutput, seqLen, gdnW.OutInputDim, gdnW.OutOutputDim);   // #2121: input is the gated scan output
        Q4Tap(cmdBuf, "gdn.outproj", absoluteLayerIdx, _state.NormOutput, seqLen, Config.HiddenSize);
        TmStage("gdn_outproj", seqLen);
    }

    // ── Token-mixing path: full GQA attention ────────────────────────────────

    /// <summary>
    /// TEST SEAM (#2299), null in production: when set, a TurboQuant cache is NOT attended in place. The delegate records a decode of the layer's codes into F32
    /// (original space) and returns the K / V it wrote; the unchanged F32 attention then runs on them with the unrotated query and no output rotation. The decode
    /// (the full-history expansion rule 2 forbids) lives in the TEST assembly; production only carries this delegate, so no scratch, kernel or allocation of the
    /// expansion exists here. The test must allocate its scratch BEFORE a forward records (re-creating a descriptor-cached buffer mid-recording resets sets the
    /// open command buffer already names) and drop the descriptor caches after (<see cref="Q4InvalidateCaches"/>).
    /// </summary>
    internal Func<nint, VulkanNemotronHKvCache, int, int, (VulkanDevice.Buffer K, VulkanDevice.Buffer V)>? Q4TqOracleDecode { get; set; }

    private bool Q4TqScratchOracle => Q4TqOracleDecode is not null;

    /// <summary>
    /// Records the full-attention forward for one layer (every fourth layer
    /// at qwen35moe interval=4). Q+Gate are fused in <c>attn_q</c> at output
    /// width <c>2 * nQ * headDim</c>; we de-interleave per head before
    /// QK-norm, RoPE and attention.
    /// </summary>
    private unsafe void RecordFullAttnLayer(
        nint cmdBuf, int absoluteLayerIdx, VulkanQwen3MoeHybridWeights.FullAttnLayerBuffers attnW,
        int seqLen, ReadOnlySpan<int> positions,
        int numHeads, int numKvHeads, int headDim, IKvCache? kvCache, bool bidirectionalBlock = false)
    {
        int qElems = numHeads * headDim;
        int qgElems = 2 * qElems;
        int kvStride = numKvHeads * headDim;

        // 1. Fused Q+Gate projection.
        bool attnXq = (seqLen == 1 || SmallRowQ8(seqLen)) && attnW.QDeviceQuantType == QuantizationType.Q8_0 && attnW.KDeviceQuantType == QuantizationType.Q8_0
            && attnW.VDeviceQuantType == QuantizationType.Q8_0 && attnW.QInputDim == attnW.KInputDim && attnW.QInputDim == attnW.VInputDim
            && TryPrepareQ8Activations(cmdBuf, _state.NormOutput, attnW.QInputDim, seqLen);
        RecordMatmul(cmdBuf, attnW.QWeight, attnW.QDeviceQuantType,
            _state.NormOutput, _state.QGateScratch,
            outputDim: attnW.QOutputDim, inputDim: attnW.QInputDim, seqLen: seqLen, xqReady: attnXq);
        // #2239 P9: K, V (and the QSA indexer key / query projections) read the same NormOutput and write buffers of their own, so they issue in the q projection's
        // barrier window instead of behind it: the small K / V / indexer GEMMs (m = 512 / 512 / 128) only fill a fraction of the CUs, the big q GEMM hides them.
        // Same kernels, same inputs -> bit-identical. Not when a projection quantises into / dequantises through the shared scratch the q projection reads.
        bool kvOverlap = AttnProjOverlap && Q4AttentionHook is not null && !bidirectionalBlock
            && (attnXq || (seqLen > 16 && !IsScratchQuant(attnW.QDeviceQuantType) && !IsScratchQuant(attnW.KDeviceQuantType) && !IsScratchQuant(attnW.VDeviceQuantType)));
        if (kvOverlap)
        {
            RecordMatmul(cmdBuf, attnW.KWeight, attnW.KDeviceQuantType,
                _state.NormOutput, _state.K,
                outputDim: attnW.KOutputDim, inputDim: attnW.KInputDim, seqLen: seqLen, xqReady: attnXq);
            RecordMatmul(cmdBuf, attnW.VWeight, attnW.VDeviceQuantType,
                _state.NormOutput, _state.V,
                outputDim: attnW.VOutputDim, inputDim: attnW.VInputDim, seqLen: seqLen, xqReady: attnXq);
            if (kvCache is VulkanNemotronHKvCache) Q4AttentionHook!.RecordIndexerProjection(cmdBuf, absoluteLayerIdx, seqLen, positions);
        }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (_currentLora is not null) ApplyLoraVk(cmdBuf, absoluteLayerIdx, "q_proj", _state.NormOutput, _state.QGateScratch, seqLen, attnW.QInputDim, attnW.QOutputDim);   // #2121: on the FUSED [q | gate] output, before the de-interleave
        TmStage("attn_qproj", seqLen);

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

        // 3. K and V projections (already issued with the q projection when kvOverlap).
        if (!kvOverlap)
        {
            RecordMatmul(cmdBuf, attnW.KWeight, attnW.KDeviceQuantType,
                _state.NormOutput, _state.K,
                outputDim: attnW.KOutputDim, inputDim: attnW.KInputDim, seqLen: seqLen, xqReady: attnXq);
            RecordMatmul(cmdBuf, attnW.VWeight, attnW.VDeviceQuantType,
                _state.NormOutput, _state.V,
                outputDim: attnW.VOutputDim, inputDim: attnW.VInputDim, seqLen: seqLen, xqReady: attnXq);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }
        if (_currentLora is not null)   // #2121: before QK-norm / RoPE, as the base k and v
        {
            ApplyLoraVk(cmdBuf, absoluteLayerIdx, "k_proj", _state.NormOutput, _state.K, seqLen, attnW.KInputDim, attnW.KOutputDim);
            ApplyLoraVk(cmdBuf, absoluteLayerIdx, "v_proj", _state.NormOutput, _state.V, seqLen, attnW.VInputDim, attnW.VOutputDim);
        }
        TmStage("attn_kvproj_deint", seqLen);

        // 4. QK-norm — per-head RMSNorm with attn_q_norm / attn_k_norm weights.
        //    Reshape as [seqLen * numHeads, headDim] rows for the RMSNorm kernel.
        _kernels.RmsNorm.Record(cmdBuf, _state.Q, attnW.QNormWeight, _state.Q,
            rowCount: seqLen * numHeads, n: headDim, eps: Config.NormEpsilon);
        _kernels.RmsNorm.Record(cmdBuf, _state.K, attnW.KNormWeight, _state.K,
            rowCount: seqLen * numKvHeads, n: headDim, eps: Config.NormEpsilon);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        TmStage("attn_qknorm", seqLen);

        // 5. RoPE — NeoX pair pattern over the first ropeDim of each head.
        //    NOTE: the CPU reference flags this as UNVERIFIED for qwen35moe;
        //    we mirror its choice (NeoX) so device output matches CPU output.
        _kernels.Rope.Record(cmdBuf, _state.Q, _state.K, _state.PositionsBuffer,
            seqLen: seqLen, numHeads: numHeads, numKvHeads: numKvHeads,
            headDim: headDim, ropeDim: _ropeDim, theta: _ropeTheta,
            variant: RopeF32Kernel.Variant.NeoX);
        TmStage("ar_rope", seqLen);

        // 6. Attention.
        VulkanDevice.Buffer kSrc, vSrc;
        int seqKv, positionOffset;
        // #2299 / D6: a narrow cache (TurboQuant codes, or an F16 head cache) that no QSA hook serves is read by its own kernel twins; the TurboQuant
        // encode / rotation kernels live in the same set. The QSA hook (trunk) reads its TurboQuant cache through its own gather twin.
        VulkanNarrowKvAttentionKernels? narrow = null;
        Kernels.TqKvOperands? tqOps = null;
        bool tqKv = false;
        if (kvCache is VulkanNemotronHKvCache vkCache)
        {
            tqKv = vkCache.Storage == VulkanKvStorage.Tq;
            if (tqKv || (vkCache.Storage == VulkanKvStorage.F16 && Q4AttentionHook is null))
                narrow = _kernels.EnsureNarrowKv(vkCache.Storage, headDim, vkCache.TurboQuantLayout);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            if (tqKv)
            {
                // The attention reads K in K code space: rotate the (post-RoPE, post-LoRA) query into it, in place. Q is dead after attention.
                tqOps = vkCache.TqOperands(absoluteLayerIdx);
                if (!Q4TqScratchOracle) narrow!.Rotate!.RecordQuery(cmdBuf, _state.Q, seqLen, numHeads, headDim, vkCache.TqSignsK);
            }
            // The encode reads the final K / V (after every LoRA delta, QK-norm and RoPE).
            vkCache.RecordUpdate(cmdBuf, _state.K, _state.V, positions, seqLen, absoluteLayerIdx,
                tqKv ? null : (Kernels.IVulkanKvF16Writer?)Q4AttentionHook?.F16Writer ?? (narrow is { } nw ? nw.Writer : null), tqKv ? narrow!.Encode : null);
            if (vkCache.Storage != VulkanKvStorage.F32) KernelSupport.ComputeToComputeBarrier(cmdBuf);   // the F16 / Q8_0 / TurboQuant writers are compute kernels
            else KernelSupport.TransferToComputeBarrier(cmdBuf);
            TmStage("ar_kvwrite", seqLen);
            kSrc = vkCache.GetKeysBuffer(absoluteLayerIdx);
            vSrc = vkCache.GetValuesBuffer(absoluteLayerIdx);
            seqKv = vkCache.CurrentLength;
            positionOffset = positions[0];
            if (tqKv && Q4TqScratchOracle)
            {
                // TEST ORACLE ONLY (#2299): decode the layer's codes to F32 in the ORIGINAL space and run the unchanged F32 attention on them with the
                // unrotated query and no output rotation. The in-place path must agree with this to reduction noise; it is never taken in production.
                (kSrc, vSrc) = Q4TqOracleDecode!(cmdBuf, vkCache, absoluteLayerIdx, seqKv);
                narrow = null; tqOps = null;
            }
        }
        else
        {
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            kSrc = _state.K;
            vSrc = _state.V;
            seqKv = seqLen;
            positionOffset = 0;
        }

        // qwen4exp QSA hook (#819): maintains the indexer key cache and, past the dense limit, replaces the dense dispatch below.
        // Null for every other architecture and for the MTP draft head, so their path is untouched.
        bool hookHandled = !bidirectionalBlock && Q4AttentionHook is { } hook && kvCache is VulkanNemotronHKvCache
            && hook.RecordAttention(cmdBuf, absoluteLayerIdx, seqLen, positions, kSrc, vSrc,
                tqKv && Q4TqScratchOracle ? VulkanKvStorage.F32 : ((VulkanNemotronHKvCache)kvCache).Storage, tqOps);

        if (!hookHandled && kvCache is VulkanNemotronHKvCache { Storage: VulkanKvStorage.Q8_0 })
            throw new InvalidOperationException("A Q8_0 KV cache can only be attended by the QSA kernels (the dense kernels read F32); " +
                                                "the QSA hook is missing or disabled for this forward.");
        if (!hookHandled && narrow is null && !(tqKv && Q4TqScratchOracle) && kvCache is VulkanNemotronHKvCache { Storage: not VulkanKvStorage.F32 })
            throw new InvalidOperationException("A non-F32 KV cache can only be attended by the QSA kernels or the narrow-KV kernel twins (the dense kernels read F32); " +
                                                "the QSA hook is missing or disabled for this forward.");

        var splitKvAttention = narrow is null ? _kernels.SplitKvAttention : narrow.SplitKvAttention;
        var flashAttentionCoopmat = narrow is null ? _kernels.FlashAttentionCoopmat : narrow.FlashAttentionCoopmat;
        var flashAttention = narrow is null ? _kernels.FlashAttention : narrow.FlashAttention;
        var attention = narrow is null ? _kernels.Attention : narrow.Attention;

        if (hookHandled)
        {
            // AttnOutput written by the hook.
        }
        else if (bidirectionalBlock)
        {
            if (narrow is not null)
                throw new InvalidOperationException("The Clover bidirectional block attention reads F32 K/V; a TurboQuant or F16 narrow cache cannot be attended through it.");
            // Clover block preview (#1815): every block row attends the whole prefix and the whole block.
            _kernels.Attention.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0, maskMode: AttentionMaskMode.Bidirectional);
        }
        else if (splitKvAttention is not null && seqLen == 1
            && headDim <= VulkanSplitKvAttentionKernel.MaxHeadDim
            && VulkanSplitKvAttentionKernel.WouldSplit(seqKv, numHeads))
        {
            // Decode: split the KV range across many workgroups (Flash-Decoding).
            // Engages from seqKv >= 17 with the shipping heuristic (issue #331);
            // only seqKv <= 16 falls through to the per-token kernel.
            // Real-GGUF e2e split-KV coverage exists as a test
            // (VulkanSplitDecodeMoeParityTests, issue #331) but is BLOCKED on this
            // box by issue #356 (descriptor-cache overflow in the streaming-F32
            // shared-expert matmul, unrelated to split-KV). Until #356 lands this
            // architecture ships on the shared kernel's CPU-oracle parity plus
            // synthetic-weight forward tests, like Nemotron-H.
            splitKvAttention.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0, tq: tqOps);
        }
        else if (narrow is null && Q4SplitKvRows && Q4AttentionHook is not null && _kernels.SplitKvRowsAttention is { } rowsKernel && positions.Length == seqLen
            && headDim <= VulkanSplitKvAttentionKernel.MaxHeadDim && VulkanSplitKvRowsAttentionKernel.CanServe(seqLen, positionOffset, numHeads)
            && IsConsecutive(positions))
        {
            // Speculative verify rows (#909 follow-up): per-row split-KV, each row the 1-row decode kernel's computation at its own length.
            rowsKernel.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput, seqLen, numHeads, numKvHeads, headDim, positionOffset);
        }
        else if (flashAttentionCoopmat is not null && seqLen > 1 && headDim <= flashAttentionCoopmat.SupportedMaxHeadDim)
        {
            flashAttentionCoopmat.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0, tq: tqOps);
        }
        else if (flashAttention is not null && seqLen > 1 && headDim <= flashAttention.SupportedMaxHeadDim)
        {
            flashAttention.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0, tq: tqOps);
        }
        else
        {
            attention.Record(cmdBuf, _state.Q, kSrc, vSrc, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv,
                numHeads: numHeads, numKvHeads: numKvHeads, headDim: headDim,
                positionOffset: positionOffset, slidingWindow: 0, tq: tqOps);
        }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (tqKv && !Q4TqScratchOracle)
        {
            // The attention accumulated in V code space: rotate the output back to the original space BEFORE the sigmoid gate below (the gate is
            // elementwise in the original space and does not commute with the rotation) and before o_proj reads it.
            narrow!.Rotate!.RecordOutput(cmdBuf, _state.AttnOutput, seqLen, numHeads, headDim, ((VulkanNemotronHKvCache)kvCache!).TqSignsV);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }
        TmStage("attn_rope_core", seqLen);

        // 7. Apply sigmoid(gate) element-wise to attention output.
        _kernels.SigmoidGateMul.Record(cmdBuf, _state.AttnOutput, _state.GateScratch,
            nTotal: seqLen * qElems);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        TmStage("attn_sigmul", seqLen);

        // 8. Output projection.
        RecordMatmul(cmdBuf, attnW.OWeight, attnW.ODeviceQuantType,
            _state.AttnOutput, _state.NormOutput,
            outputDim: attnW.OOutputDim, inputDim: attnW.OInputDim, seqLen: seqLen);
        if (_currentLora is not null) ApplyLoraVk(cmdBuf, absoluteLayerIdx, "o_proj", _state.AttnOutput, _state.NormOutput, seqLen, attnW.OInputDim, attnW.OOutputDim);   // #2121: input is the sigmoid-gated attention output
        TmStage("attn_oproj", seqLen);   // #2239 P0: profile-only stamp, no barrier (the unprofiled command stream is unchanged); was charged to the caller's next stamp
    }

    // ── MoE FFN ──────────────────────────────────────────────────────────────

    /// <summary>Single-token decode as one command buffer (<c>DOTLLM_VK_FUSE_FORWARD=0</c> at startup turns it off; settable for in-process A/B).</summary>
    internal static bool FuseDecodeEnabled { get; set; } =
        !string.Equals(Environment.GetEnvironmentVariable("DOTLLM_VK_FUSE_FORWARD"), "0", StringComparison.Ordinal);

    /// <summary>
    /// #1814, on by default (DOTLLM_VK_FUSE_MIXED_MOE=0 restores the per-layer path): single-token decode stays one command buffer when some
    /// layers' resident banks miss <see cref="RecordMoeDecodeFast"/> (Clover's Q8_0 layer 0), recording the general device-resident MoE layer
    /// for them in the same buffer instead of dropping the WHOLE token onto the per-layer path (two fence round trips per layer). Default for
    /// every Qwen3MoeHybrid file (user decision, #1817); the logits are bit-identical to the per-layer path.
    /// </summary>
    internal static bool FuseMixedMoeDecode { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_FUSE_MIXED_MOE") != "0";

    // Latched once every layer's resident bundle exists (BuildFromGguf uploads them at load; prebuilt fixtures fill them lazily in the first
    // forwards, which take the per-layer-submission path): 1 = every layer takes RecordMoeDecodeFast, 2 = some layers need the general
    // device-resident MoE layer (fusable with FuseMixedMoeDecode), -1 = not fusable (CPU-placed or tiered layers). 0 re-checks.
    private int _fuseDecodeLatch;
    private bool[]? _fuseGeneralLayer;

    /// <summary>Single-token forwards that ran as one command buffer (#1814 proof hook), and how many general MoE layers they carried.</summary>
    internal long FusedDecodeForwards { get; private set; }
    internal long FusedDecodeGeneralLayers { get; private set; }

    private bool CanFuseMoeDecode(int hiddenSize)
    {
        if (_fuseDecodeLatch == 0)
        {
            if (!_residentMoeEnabled) return false;
            var general = new bool[_cpuLayers.Length];
            int state = 1;
            for (int l = 0; l < _cpuLayers.Length; l++)
            {
                if (_cpuMoeLayer[l]) { state = -1; break; }
                var b = _residentMoeBundles[l];
                if (b is null) return false;
                if (CanRecordMoeDecodeFast(b, 1, hiddenSize)) continue;
                if (b.Tier is not null) { state = -1; break; }   // tiering ends the command buffer for host work after top-k
                general[l] = true; state = 2;
            }
            _fuseGeneralLayer = general;
            _fuseDecodeLatch = state;
        }
        return _fuseDecodeLatch == 1 || (_fuseDecodeLatch == 2 && FuseMixedMoeDecode);
    }

    /// <summary>
    /// Single-token forward recorded into ONE command buffer. The per-layer path submits twice per layer (~80 fence round trips per token) and
    /// the GPU idles during each host turnaround (the dense hybrid model measured 3 of 18 ms/token from exactly this: Tev1-4B 55 -> 63 tok/s).
    /// Everything here is device-resident (resident expert banks, GPU top-k), so no host work is needed between layers.
    /// </summary>
    private ITensor ForwardDecodeFused(
        ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, VulkanGdnStateCache gdnCache, IKvCache? kvCache,
        HybridLayerKind[] kinds, int hiddenSize, int vocabSize, int numHeads, int numKvHeads, int headDim, float eps)
    {
        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);
        RecordEmbeddingGather(cmdBuf, tokenIds);
        KernelSupport.TransferToComputeBarrier(cmdBuf);

        for (int layer = 0; layer < _cpuLayers.Length; layer++)
        {
            ref readonly var layerBuf = ref _weights.Layers[layer];
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            RecordMoeHybridTokenMixing(cmdBuf, layer, layerBuf, kinds, 1, hiddenSize, eps, positions, gdnCache, kvCache, numHeads, numKvHeads, headDim);
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            if (_fuseGeneralLayer is { } gen && gen[layer])
            {
                // #1814: the general device-resident MoE layer, exactly as RunGpuPlacedMoeLayer records it, minus its submit.
                FusedDecodeGeneralLayers++;
                RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.Residual, 0, 0, (ulong)((long)hiddenSize * sizeof(float)));
                KernelSupport.TransferToComputeBarrier(cmdBuf);
                _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, layerBuf.PostAttnNormWeight, _state.NormOutput, rowCount: 1, n: hiddenSize, eps: eps);
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
                RecordMoeLayer(cmdBuf, _residentMoeBundles[layer]!, layerBuf.PostAttnNormWeight, 1, hiddenSize, eps);
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
                _kernels.Add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.HiddenState, hiddenSize);
            }
            else
                RecordMoeDecodeFast(cmdBuf, _residentMoeBundles[layer]!, layerBuf, hiddenSize, eps);
        }
        FusedDecodeForwards++;

        KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        long rowBytes = (long)hiddenSize * sizeof(float);
        RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.NormOutput, srcOffset: 0, dstOffset: 0, size: (ulong)rowBytes);
        KernelSupport.TransferToComputeBarrier(cmdBuf);
        _kernels.RmsNorm.Record(cmdBuf, _state.NormOutput, _weights.OutputNormWeight, _state.NormOutput, rowCount: 1, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (PerturbSkip != "head")   // #1814 perturbation: timing attribution only, logits are stale
            RecordMatmul(cmdBuf, _weights.OutputWeight, _weights.OutputDeviceQuantType, _state.NormOutput, _state.Logits,
                outputDim: _weights.OutputOutputDim, inputDim: _weights.OutputInputDim, seqLen: 1);
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _submit.SubmitAndWait();

        var result = UnmanagedTensor.Allocate(new TensorShape(1, vocabSize), DType.Float32, deviceId: -1);
        unsafe
        {
            _device.Download(_state.Logits, new Span<float>((void*)result.DataPointer, vocabSize));
        }
        return result;
    }

    /// <summary>
    /// Records one layer's token-mixing half (residual snapshot, attn-norm, GDN or full attention, first residual add into HiddenState)
    /// into <paramref name="cmdBuf"/>. Shared by the per-layer-submission path and the fused single-token decode path.
    /// </summary>
    private void RecordMoeHybridTokenMixing(
        nint cmdBuf, int layer, in VulkanQwen3MoeHybridWeights.LayerBuffers layerBuf, HybridLayerKind[] kinds,
        int seqLen, int hiddenSize, float eps, ReadOnlySpan<int> positions, VulkanGdnStateCache gdnCache, IKvCache? kvCache,
        int numHeads, int numKvHeads, int headDim, bool cloverPreview = false)
    {

        // Snapshot hidden → residual (HiddenState aliases the residual slot
        // in the ping-pong; we use a dedicated explicit copy for clarity at
        // the cost of one extra device copy per layer — bit-identical and
        // simpler than the rotate-slot trick in NemotronH).
        RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.Residual,
            0, 0, (ulong)((long)seqLen * hiddenSize * sizeof(float)));
        KernelSupport.TransferToComputeBarrier(cmdBuf);

        _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, layerBuf.AttnNormWeight, _state.NormOutput,
            rowCount: seqLen, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        TmStage("tm_copy_norm", seqLen);

        if (cloverPreview && kinds[layer] == HybridLayerKind.GatedDeltaNet)
        {
            RecordGdnPreviewLayer(cmdBuf, layer, layerBuf.Gdn!.Value, seqLen, eps, gdnCache);   // #1815: reads the state, never writes it
        }
        else if (kinds[layer] == HybridLayerKind.GatedDeltaNet)
        {
            RecordGdnLayer(cmdBuf, layer, layerBuf.Gdn!.Value, seqLen, eps, gdnCache,
                snap: _rowSnaps is { Rows: > 0 } rs && ReferenceEquals(gdnCache, _gdnCache) ? rs : null);   // #1188 verify row snapshots
        }
        else
        {
            RecordFullAttnLayer(cmdBuf, layer, layerBuf.Attention!.Value, seqLen, positions,
                numHeads, numKvHeads, headDim, kvCache, bidirectionalBlock: cloverPreview);
        }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        TmStage(kinds[layer] == HybridLayerKind.GatedDeltaNet ? "tm_gdn_total" : "tm_attn_total", seqLen);

        // First residual add: HiddenState = Residual + NormOutput (token-mixing output).
        //   AddScratch is reused later as MoE intermediates; here it just receives the sum
        //   so we can copy it back into HiddenState in one transfer.
        _kernels.Add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.HiddenState,
            seqLen * hiddenSize);
    }

    /// <summary>Test seam (#2131): called after each GPU-placed MoE layer's submission (not the fused single-token layer) with the layer and the selected expert ids <c>[seqLen * topK]</c>; null (default) = off.</summary>
    internal Action<int, int[]>? RoutingTap { get; set; }

    /// <summary>
    /// Runs one GPU-placed layer's MoE FFN: the existing resident/streaming
    /// indexed-matmul path, unchanged from pre-#370 behaviour.
    /// </summary>
    private void RunGpuPlacedMoeLayer(
        int layer, Qwen3MoeLayerWeights lw,
        in VulkanQwen3MoeHybridWeights.LayerBuffers layerBuf,
        int seqLen, int hiddenSize, float eps, float blockCoresetTopP = 0f)
    {
        // Resolve this layer's routed experts: either fetch a resident bundle
        // (opt-in) or upload fresh and dispose after the layer (default —
        // safe for any model size). When resident-mode is on, the upload
        // also opts into a resident-quant bank (Q6_K or Q4_K) when the
        // source allows (~25 GB Q6_K, or smaller for Q4_K, vs ~120 GB F32 at
        // qwen35moe-A3B scale — the only way the resident layout fits on a
        // 128 GB Strix Halo unified-memory host).
        _loraLayer = layer;   // #2121: the delta hooks of this layer's MoE record address it
        VulkanQwen3MoeMoeUpload.LayerBundle moeBuf;
        bool disposeAfterLayer;
        if (_residentMoeEnabled)
        {
            // BuildFromGguf uploads every bank at load (#1224); prebuilt-weight fixtures still fill them lazily here. Retained for the life
            // of the model.
            bool firstUpload = _residentMoeBundles[layer] is null;
            moeBuf = _residentMoeBundles[layer]
                ?? (_residentMoeBundles[layer] = VulkanQwen3MoeMoeUpload.UploadLayer(
                    _device, lw.Moe, hiddenSize, residentQuant: true));
            if (firstUpload && layer == 0) ReportResidentBankTypes(moeBuf, lw.Moe);
            disposeAfterLayer = false;
        }
        else
        {
            moeBuf = VulkanQwen3MoeMoeUpload.UploadLayer(_device, lw.Moe, hiddenSize);
            disposeAfterLayer = true;
        }

        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);

        // The fused single-token layer has no coreset hook: a Clover preview (#1828) always takes RecordMoeLayer.
        if (blockCoresetTopP <= 0f && LoraRoutes.FusedSingleToken(LoraBypassesFusedRoutes) && CanRecordMoeDecodeFast(moeBuf, seqLen, hiddenSize))   // #2121: the fused single-token layer has no delta hooks
        {
            RecordMoeDecodeFast(cmdBuf, moeBuf, layerBuf, hiddenSize, eps);
            KernelSupport.ComputeToHostBarrier(cmdBuf);
            _submit.SubmitAndWait();
            if (disposeAfterLayer) moeBuf.Dispose();
            return;
        }

        // Second residual snapshot (HiddenState now holds the updated activations).
        RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.Residual,
            0, 0, (ulong)((long)seqLen * hiddenSize * sizeof(float)));
        KernelSupport.TransferToComputeBarrier(cmdBuf);

        _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, layerBuf.PostAttnNormWeight, _state.NormOutput,
            rowCount: seqLen, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        RecordMoeLayer(cmdBuf, moeBuf, layerBuf.PostAttnNormWeight, seqLen, hiddenSize, eps, blockCoresetTopP);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        // Second residual add (straight into HiddenState: it is not an input of the add).
        _kernels.Add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.HiddenState,
            seqLen * hiddenSize);
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _submit.SubmitAndWait();
        if (RoutingTap is { } tap)   // test seam (#2131): the experts this layer selected, per (token, slot); one null check when off
        {
            var picked = new int[seqLen * moeBuf.NumExpertsPerTok];
            _device.Download(_state.MoeTopkIndices!, System.Runtime.InteropServices.MemoryMarshal.Cast<int, float>(picked.AsSpan()));
            tap(layer, picked);
        }

        // In streaming mode, free this layer's transient banks before
        // moving to the next layer. In resident mode the bundle is kept
        // alive on _residentMoeBundles and only disposed at model Dispose.
        if (disposeAfterLayer) moeBuf.Dispose();
    }

    /// <summary>
    /// Uploads every GPU-placed layer's routed banks resident, at load (#1224). The lazy upload in <see cref="RunGpuPlacedMoeLayer"/> made
    /// the first forward of a process pay a ~19 GiB serial page-in (Qwen3.6-35B-A3B on Strix: a 313-token prompt "prefilled" at 11 tok/s
    /// against 1,443 tok/s warm). No-op when resident MoE is off.
    /// </summary>
    private void UploadResidentMoeBanks()
    {
        if (!_residentMoeEnabled) return;
        var layers = new MoeLayerWeights?[_cpuLayers.Length];
        for (int l = 0; l < layers.Length; l++)
            if (!_cpuMoeLayer[l]) layers[l] = _cpuLayers[l].Moe;
        VulkanQwen3MoeMoeUpload.UploadResidentLayers(_device, layers, Config.HiddenSize, (l, b) => _residentMoeBundles[l] = b);
        int first = Array.FindIndex(layers, m => m is not null);
        if (first >= 0) ReportResidentBankTypes(_residentMoeBundles[first]!, layers[first]!);
    }

    // One-line diagnostic that makes the chosen bank storage type observable (#371): the only place that knows whether the resident-quant
    // overlay engaged or silently fell back to F32.
    private static void ReportResidentBankTypes(VulkanQwen3MoeMoeUpload.LayerBundle b, MoeLayerWeights moe)
        => Console.Error.WriteLine(
            $"[dotLLM] Vulkan resident-MoE bank quant types: gate={b.W1QuantType} up={b.W3QuantType} down={b.W2QuantType} " +
            $"(source: gate={moe.GateExpsRawQt}, up={moe.UpExpsRawQt}, down={moe.DownExpsRawQt})");

    private static readonly bool MoeDecodeFastEnabled =
        !string.Equals(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_DECODE_FUSED"), "0", StringComparison.Ordinal);

    /// <summary>
    /// True when the single-token MoE layer can take <see cref="RecordMoeDecodeFast"/>: resident Q4_K gate/up + Q5_K/Q6_K down with the
    /// indexed MMVQ kernels, a sigmoid-gated shared expert, and the fused norm/SwiGLU + quantize kernels.
    /// </summary>
    private bool CanRecordMoeDecodeFast(VulkanQwen3MoeMoeUpload.LayerBundle moeW, int seqLen, int hidden)
        => MoeDecodeFastEnabled && seqLen == 1
            && _kernels.RmsNormQuantizeFused is not null && _kernels.SwiGluQuantizeFused is not null
            && _kernels.MoeMmvqQ4K is not null
            && moeW.W1QuantType == QuantizationType.Q4_K && moeW.W3QuantType == QuantizationType.Q4_K
            // K-quant down only: the legacy Q5_1 / Q8_0 down banks (#849) take the general MMVQ path in RecordMoeLayer. The fused single-token
            // layer is not exercised by any Q5_1 / Q8_0 fixture (qwen4exp has no post-attention norm and never enters it), so it is not widened blind.
            // #1794: Q4_K down (Clover's Q4_K_M has 20 such layers) rides the same Q4_K MMVQ kernel the gate/up already use.
            && (moeW.W2QuantType is QuantizationType.Q5_K or QuantizationType.Q6_K || (moeW.W2QuantType == QuantizationType.Q4_K && Q4KDownMmvqEnabled))
            && DownMmvqFits(moeW.W2QuantType, moeW.IntermediateSize)
            && moeW.HasSharedExpert && moeW.SharedExpertGate is not null
            && (hidden % 256) == 0;

    /// <summary>
    /// Q4_K routed down banks take the dp4a MMVQ decode kernel (#1794). Before, no Qwen3MoeHybrid file in use had a Q4_K down bank, so the
    /// type was missing and decode fell to the one-thread-per-cell F32-in indexed kernel. <c>DOTLLM_VK_MOE_Q4K_DOWN_MMVQ=0</c> restores it.
    /// </summary>
    private static readonly bool Q4KDownMmvqEnabled = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_Q4K_DOWN_MMVQ") != "0";

    /// <summary>
    /// True when the down bank of quant <paramref name="qt"/> with input width <paramref name="interm"/> has an MMVQ decode kernel. K-quants
    /// need K % 256 == 0 (super-block); the legacy Q5_1 / Q8_0 banks (#849) need only K % 32 == 0, which is what lets the real qwen4exp
    /// file (intermediate 640) take the fast decode path.
    /// </summary>
    private bool DownMmvqFits(QuantizationType qt, int interm) => qt switch
    {
        QuantizationType.Q4_K => Q4KDownMmvqEnabled && _kernels.MoeMmvqQ4K is not null && (interm % 256) == 0,
        QuantizationType.Q5_K => _kernels.MoeMmvqQ5K is not null && (interm % 256) == 0,
        QuantizationType.Q6_K => _kernels.MoeMmvqQ6K is not null && (interm % 256) == 0,
        QuantizationType.Q5_1 => _kernels.MoeMmvqQ5_1 is not null && _moeUnitScale is not null && (interm % 32) == 0,
        QuantizationType.Q8_0 => _kernels.MoeMmvqQ8_0 is not null && (interm % 32) == 0,
        _ when IsIqBankQuant(qt) => _kernels.MoeMmvqIq(qt) is { } iq && (interm % iq.GroupSize) == 0,
        _ => false,
    };

    /// <summary>
    /// #2239 D3: the multi-row Q5_K indexed MMVQ (one-row decode: class C gate/up and the Q8_1 down) reads each super-block as uvec4s and unpacks word-parallel
    /// (<c>moe_indexed_matmul_q5_k_mmvq_mr_v.comp</c>, bit-identical to the scalar-read shader, the one-row analogue of D5). <c>DOTLLM_VK_MOE_Q5K_MR_VEC=0</c> or
    /// setting this (A/B) restores the scalar reads.
    /// </summary>
    internal static bool Q5KMrVec { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_Q5K_MR_VEC") != "0";

    /// <summary>
    /// The Q5_K / Q6_K indexed MMVQ for <paramref name="qt"/>: the multi-row variant (NR output rows per workgroup, #2239 V2) when
    /// <paramref name="multiRow"/> and it exists and divides <paramref name="m"/>, else the one-row kernel. Counts the multi-row pick.
    /// </summary>
    private MoeIndexedMatmulKQuantMmvqKernel PickKQuantMmvq(QuantizationType qt, bool multiRow, int m)
    {
        bool q5 = qt == QuantizationType.Q5_K;
        if (multiRow && KQuantMrEnabled && (q5 ? (Q5KMrVec ? _kernels.MoeMmvqQ5KMrVec ?? _kernels.MoeMmvqQ5KMr : _kernels.MoeMmvqQ5KMr) : _kernels.MoeMmvqQ6KMr) is { } mr && (m % mr.RowsPerGroup) == 0)
        {
            CountSmallRow(q5 ? SmallRowPath.MoeQ5KMr : SmallRowPath.MoeQ6KMr);
            return mr;
        }
        return (q5 ? _kernels.MoeMmvqQ5K : _kernels.MoeMmvqQ6K)!;
    }

    /// <summary>
    /// #2239 multi-row experts: the token-grouped expert kernels serve 2..<see cref="TokenGroupedMaxRows"/>-row steps (MTP verify) of resident banks
    /// without LoRA or tiering. <c>DOTLLM_VK_MOE_TG=0</c> (or setting this false) keeps the per-row kernels.
    /// </summary>
    internal static bool TokenGroupedEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_TG") != "0";

    /// <summary>
    /// Token grouping on every hybrid-MoE host (Qwen3.5/3.6, LFM2-MoE, ...), not only qwen4exp. Off by default until those hosts have a non-LoRA
    /// 2..8-row test that asserts the path (their current suites run it only under LoRA, which disables it). <c>DOTLLM_VK_MOE_TG_ALL=1</c> opts in.
    /// </summary>
    internal static bool TokenGroupedAllHosts { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_TG_ALL") == "1";

    /// <summary>Largest row count the token-grouped kernels take.</summary>
    internal static int TokenGroupedMaxRows { get; set; } = 8;

    /// <summary>Output rows per workgroup of the token-grouped gate/up kernels (0 = the default instance). Runtime A/B knob.</summary>
    internal static int TokenGroupedGateUpRows { get; set; } = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_TG_GU_NR"), out int gnr) ? gnr : 0;

    /// <summary>Output rows per workgroup of the token-grouped down kernels (0 = the default instance). Runtime A/B knob.</summary>
    internal static int TokenGroupedDownRows { get; set; } = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_TG_DN_NR"), out int dnr) ? dnr : 0;

    /// <summary>
    /// Token-grouped steps fuse SwiGLU with the down projection's Q8_1 quantize (bit-identical, <c>VulkanMoeTokenGroupedMmvqTests</c>). Off by default: it measured
    /// perf-neutral on Qwen4-35B-A3B, so it is not worth a second code path in every build. <c>DOTLLM_VK_MOE_TG_SWIGLUQ=1</c> opts in.
    /// </summary>
    internal static bool TokenGroupedFusedSwiGlu { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_TG_SWIGLUQ") == "1";

    /// <summary>
    /// #2239 D4: a token-grouped Q5_K routed down (2..8-row verify steps) reads the F32 gate/up rows with the SwiGLU fused into the load, the way the one-row D1 does
    /// (llama.cpp's K &lt; 2048 rule on AMD): no SwiGLU dispatch, no Q8_1 quantize. OFF by default: measured perf-neutral to slightly negative at 2/3/5 rows on Qwen4-35B-A3B (the dp4a token-grouped down is already near its weight-read floor); <c>DOTLLM_VK_MOE_TG_DOWN_F32IN=1</c> or setting this opts in.
    /// </summary>
    internal static bool TokenGroupedDownF32In { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_TG_DOWN_F32IN") == "1";

    /// <summary>
    /// #2239 D5: the Q5_K token-grouped MMVQ (class C gate/up, the Q8_1 down) reads each super-block as uvec4s and unpacks nibbles / high bits word-parallel
    /// (<c>moe_indexed_matmul_q5_k_mmvq_tg_v.comp</c>, bit-identical to the scalar-read shader). On by default; <c>DOTLLM_VK_MOE_TG_Q5K_VEC=0</c> or setting this (A/B) restores the scalar reads.
    /// </summary>
    internal static bool TokenGroupedQ5KVec { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_TG_Q5K_VEC") != "0";

    /// <summary>Output rows per workgroup of the F32-activation token-grouped down (0 = 2). Runtime A/B knob (<c>DOTLLM_VK_MOE_TG_DOWN_F32IN_NR</c>).</summary>
    internal static int TokenGroupedDownF32InRows { get; set; } = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_TG_DOWN_F32IN_NR"), out int fnr) ? fnr : 0;

    private bool TokenGroupedRows(int seqLen, int topK, bool lora, VulkanQwen3MoeMoeUpload.LayerBundle moeW)
        => TokenGroupedEnabled && seqLen >= 2 && seqLen <= TokenGroupedMaxRows && seqLen < GroupedMinTokens
           && seqLen * topK <= MoeIndexedMatmulTokenGroupedKernel.MaxRows
           && !lora && moeW.Tier is null && _kernels.QuantizeQ8_1RowsActivations is not null;

    /// <summary>True when gate AND up are one K-quant type with a dp4a MMVQ kernel (Q5_K / Q6_K, #2239 V2) and K = hidden fits the super-block.</summary>
    private bool GateUpKQuantMmvqOk(VulkanQwen3MoeMoeUpload.LayerBundle moeW, int hidden)
        => moeW.W1QuantType == moeW.W3QuantType && (hidden % 256) == 0 && KQuantGateUpMmvqEnabled
            && moeW.W1QuantType switch
            {
                QuantizationType.Q5_K => _kernels.MoeMmvqQ5K is not null,
                QuantizationType.Q6_K => _kernels.MoeMmvqQ6K is not null,
                _ => false,
            };

    /// <summary>#2239 V2: Q5_K / Q6_K multi-row MMVQ picks (down and gate/up). Off = one-row kernels (in-process A/B). <c>DOTLLM_VK_MOE_KMR=0</c> removes the kernels instead.</summary>
    internal static bool KQuantMrEnabled { get; set; } = true;

    /// <summary>A/B convenience for the probe (#2239 V2): sets <see cref="KQuantGateUpMmvqEnabled"/> and <see cref="KQuantMrEnabled"/> together; false = the pre-V2 behaviour.</summary>
    internal static bool KQuantV2 { get => KQuantGateUpMmvqEnabled && KQuantMrEnabled; set { KQuantGateUpMmvqEnabled = value; KQuantMrEnabled = value; } }

    /// <summary>
    /// #2255: opt the non-qwen4exp hosts (Qwen3.5/3.6 MoE, LFM2-MoE: those with a post-attention norm) into the V2 Q5_K/Q6_K gate/up MMVQ and multi-row down.
    /// Default off until they have per-model tests (<c>DOTLLM_VK_MOE_KQUANT_ALL_HOSTS=1</c>).
    /// </summary>
    internal static bool KQuantAllHosts { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_KQUANT_ALL_HOSTS") == "1";

    /// <summary>#2239 V2: Q5_K / Q6_K routed gate/up on the dp4a MMVQ at decode / verify rows. <c>DOTLLM_VK_MOE_KQUANT_GATEUP_MMVQ=0</c> restores the scalar F32-in kernels (A/B).</summary>
    internal static bool KQuantGateUpMmvqEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_KQUANT_GATEUP_MMVQ") != "0";

    /// <summary>Records the down-projection MMVQ for <paramref name="qt"/> (Q5_1 passes the identity expert scale).</summary>
    private void RecordDownMmvq(nint cmdBuf, QuantizationType qt, VulkanQwen3MoeMoeUpload.LayerBundle moeW, int hidden, int interm, int n, int numE, bool multiRow = false)
    {
        switch (qt)
        {
            case QuantizationType.Q4_K:
                _kernels.MoeMmvqQ4K!.Record(cmdBuf, moeW.W2Bank, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                    _state.MoeTopkIndices, _state.MoeDownRows, m: hidden, k: interm, n: n, numExperts: numE);
                break;
            case QuantizationType.Q5_K:
            case QuantizationType.Q6_K:
                PickKQuantMmvq(qt, multiRow, hidden).Record(cmdBuf, moeW.W2Bank, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                    _state.MoeTopkIndices, _state.MoeDownRows, m: hidden, k: interm, n: n, numExperts: numE);
                break;
            case QuantizationType.Q5_1:
                if (multiRow && _kernels.MoeMmvqQ5_1Mr is { } q51Mr && (hidden % q51Mr.RowsPerGroup) == 0)
                {
                    CountSmallRow(SmallRowPath.MoeQ5_1Mr);
                    q51Mr.Record(cmdBuf, moeW.W2Bank, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                        _state.MoeTopkIndices, _state.MoeDownRows, _moeUnitScale!, m: hidden, k: interm, n: n, numExperts: numE);
                    break;
                }
                _kernels.MoeMmvqQ5_1!.Record(cmdBuf, moeW.W2Bank, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                    _state.MoeTopkIndices, _state.MoeDownRows, _moeUnitScale!, m: hidden, k: interm, n: n, numExperts: numE);
                break;
            case QuantizationType.Q8_0:
                _kernels.MoeMmvqQ8_0!.Record(cmdBuf, moeW.W2Bank, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                    _state.MoeTopkIndices, _state.MoeDownRows, m: hidden, k: interm, n: n, numExperts: numE);
                break;
            case var _ when IsIqBankQuant(qt):
                _kernels.MoeMmvqIq(qt)!.Record(cmdBuf, moeW.W2Bank, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                    _state.MoeTopkIndices, _state.MoeDownRows, m: hidden, k: interm, n: n, numExperts: numE);
                break;
            default:
                throw new InvalidOperationException($"No MMVQ down kernel for {qt}.");
        }
    }

    /// <summary>
    /// Single-token MoE layer with the dependent chain compressed (issue #647): the shared expert is independent of the routed experts, so its
    /// matmuls ride the same barrier phases (no re-derived RMSNorm: the routed scatter lands in NormOutput only after every NormOutput reader
    /// is done); the broadcast + Q8_1 quantize collapse into the norm (one row, indexed MMVQ reads it for all topK slots); SwiGLU is fused with
    /// the down-projection quantize; the final add writes HiddenState directly. 7 barriers / 16 dispatches instead of ~17 / 22, ~13 us each on gfx1151.
    /// </summary>
    private void RecordMoeDecodeFast(
        nint cmdBuf, VulkanQwen3MoeMoeUpload.LayerBundle moeW,
        in VulkanQwen3MoeHybridWeights.LayerBuffers layerBuf, int hidden, float eps)
    {
        int interm = moeW.IntermediateSize;
        int numE = moeW.NumExperts;
        int topK = moeW.NumExpertsPerTok;
        int sharedI = moeW.SharedIntermediateSize;

        CountMoePath(MoePath.FusedDecode);
        // Phase 0: residual snapshot (transfer) alongside norm + quantize of the single row (compute).
        RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.Residual, 0, 0, (ulong)((long)hidden * sizeof(float)));
        _kernels.RmsNormQuantizeFused!.Record(cmdBuf, _state.HiddenState, layerBuf.PostAttnNormWeight, _state.NormOutput,
            _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, n: hidden, eps: eps);
        KernelSupport.ComputeAndTransferToComputeBarrier(cmdBuf);

        // Phase 1: router + the three shared-expert matmuls that read NormOutput.
        RecordRouterMatmul(cmdBuf, moeW, numE, hidden, seqLen: 1, xqReady: true);   // the fused norm above already quantized the row into Xq/Xds (a Q8_0 router reads it)
        // Q8_0 raw gate/up (decode only) read the row the fused norm already quantized into MoeExpandedInputXq/Xds.
        if (moeW.SharedGateQ8 is not null && moeW.SharedUpQ8 is not null && _kernels.MatMulQ8Mmvq is not null)
        {
            RecordMatmul(cmdBuf, moeW.SharedGateQ8, QuantizationType.Q8_0, _state.NormOutput, _state.MoeSharedGate,
                outputDim: sharedI, inputDim: hidden, seqLen: 1, xqReady: true);
            RecordMatmul(cmdBuf, moeW.SharedUpQ8, QuantizationType.Q8_0, _state.NormOutput, _state.MoeSharedUp,
                outputDim: sharedI, inputDim: hidden, seqLen: 1, xqReady: true);
        }
        else
        {
            RecordMatmul(cmdBuf, moeW.SharedGate!, moeW.SharedQuantType, _state.NormOutput, _state.MoeSharedGate,
                outputDim: sharedI, inputDim: hidden, seqLen: 1);
            RecordMatmul(cmdBuf, moeW.SharedUp!, moeW.SharedQuantType, _state.NormOutput, _state.MoeSharedUp,
                outputDim: sharedI, inputDim: hidden, seqLen: 1);
        }
        RecordMatmul(cmdBuf, moeW.SharedExpertGate!, QuantizationType.F32, _state.NormOutput, _state.MoeSharedGateLogits,
            outputDim: 1, inputDim: hidden, seqLen: 1);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        // Phase 2: top-k routing + shared SwiGLU.
        _kernels.MoeTopkSoftmax.Record(cmdBuf, _state.MoeRouterLogits, _state.MoeTopkIndices, _state.MoeTopkWeights,
            seqLen: 1, numExperts: numE, k: topK, normTopKProb: moeW.NormTopKProb);
        _kernels.SwiGlu.Record(cmdBuf, _state.MoeSharedGate, _state.MoeSharedUp, _state.MoeSharedSilu, n: sharedI);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        // Phase 3: routed gate/up (one activation row broadcast to the topK slots) + shared down.
        _kernels.MoeMmvqQ4K!.Record(cmdBuf, moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
            _state.MoeTopkIndices, _state.MoeGateInter, m: interm, k: hidden, n: topK, numExperts: numE, xDiv: topK);
        _kernels.MoeMmvqQ4K.Record(cmdBuf, moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
            _state.MoeTopkIndices, _state.MoeUpInter, m: interm, k: hidden, n: topK, numExperts: numE, xDiv: topK);
        // #987: a packed (Q8_0) shared down quantises MoeSharedSilu into MoeExpandedInputXq, which the routed MMVQs above are still reading;
        // it runs after this barrier (Phase 4) instead. F16/F32 shared down has no quantise and stays here.
        bool sharedDownLate = moeW.SharedQuantType is not (QuantizationType.F16 or QuantizationType.F32);
        if (!sharedDownLate)
            RecordMatmul(cmdBuf, moeW.SharedDown!, moeW.SharedQuantType, _state.MoeSharedSilu, _state.MoeSharedSumA,
                outputDim: hidden, inputDim: sharedI, seqLen: 1);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (sharedDownLate)
            RecordMatmul(cmdBuf, moeW.SharedDown!, moeW.SharedQuantType, _state.MoeSharedSilu, _state.MoeSharedSumA,
                outputDim: hidden, inputDim: sharedI, seqLen: 1);

        // Phase 4: SwiGLU fused with the Q8_1 quantize feeding the down projection (topK rows of interm are one contiguous run of 32-blocks).
        _kernels.SwiGluQuantizeFused!.Record(cmdBuf, _state.MoeGateInter, _state.MoeUpInter, _state.MoeSiluInter,
            _state.MoeSiluInterXq, _state.MoeSiluInterXds, n: topK * interm);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        // Phase 5: routed down.
        RecordDownMmvq(cmdBuf, moeW.W2QuantType, moeW, hidden, interm, topK, numE);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);

        // Phase 6: weighted scatter into NormOutput (all its readers finished in phases 1-2), shared sigmoid-gated add, residual add.
        _kernels.MoeWeightedScatter.Record(cmdBuf, _state.MoeDownRows, _state.MoeTopkWeights, _state.NormOutput,
            seqLen: 1, topK: topK, hiddenSize: hidden);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        _kernels.MoeSigmoidGatedAdd.Record(cmdBuf,
            output: _state.NormOutput, b: _state.MoeSharedSumA, gateLogits: _state.MoeSharedGateLogits,
            seqLen: 1, hiddenSize: hidden);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        _kernels.Add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.HiddenState, hidden);
    }

    /// <summary>
    /// Runs one CPU-placed layer's MoE FFN (#370): the post-attn-normed
    /// hidden state is computed on the GPU as usual, then downloaded, run
    /// through <see cref="MoeSwiGluMlp"/> on the CPU against the layer's raw
    /// GGUF quant-view weight pointers (identical routing/GEMM path the
    /// pure-CPU <c>Qwen3MoeHybridTransformerModel</c> uses), and re-uploaded
    /// in place — no GPU expert bank is EVER allocated for this layer.
    /// Dense/attention compute for the layer (already recorded in the 2a
    /// submission before this is called) stays fully on GPU, matching the
    /// repo's "device placement always explicit" rule.
    /// </summary>
    private void RunCpuPlacedMoeLayer(
        int layer, in VulkanQwen3MoeHybridWeights.LayerBuffers layerBuf,
        int seqLen, int hiddenSize, float eps, float blockCoresetTopP = 0f)
    {
        // ── GPU half: residual snapshot + post-attn RMSNorm → NormOutput. ──
        _submit.Begin();
        nint cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);

        RecordCopyBufferRange(cmdBuf, _state.HiddenState, _state.Residual,
            0, 0, (ulong)((long)seqLen * hiddenSize * sizeof(float)));
        KernelSupport.TransferToComputeBarrier(cmdBuf);

        _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, layerBuf.PostAttnNormWeight, _state.NormOutput,
            rowCount: seqLen, n: hiddenSize, eps: eps);
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _submit.SubmitAndWait();

        // ── Host round trip: download, run the CPU MoE kernel in place, upload. ──
        int elemCount = seqLen * hiddenSize;
        float[] hostBuf = ArrayPool<float>.Shared.Rent(elemCount);
        try
        {
            var hostSpan = hostBuf.AsSpan(0, elemCount);
            _device.Download(_state.NormOutput, hostSpan);
            RunMoeLayerOnCpu(_cpuLayers[layer].Moe, seqLen, hiddenSize, hostSpan, blockCoresetTopP, _currentLoraSource, layer);   // #2121: the CPU kernel applies the experts' and the shared expert's deltas
            _device.Upload(hostSpan, _state.NormOutput);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(hostBuf);
        }

        // ── GPU half: residual add + copy back into HiddenState. ──
        _submit.Begin();
        cmdBuf = _submit.CommandBuffer;
        KernelSupport.HostToComputeBarrier(cmdBuf);

        _kernels.Add.Record(cmdBuf, _state.Residual, _state.NormOutput, _state.AddScratch,
            seqLen * hiddenSize);
        KernelSupport.ComputeToTransferBarrier(cmdBuf);
        RecordCopyBufferRange(cmdBuf, _state.AddScratch, _state.HiddenState,
            0, 0, (ulong)((long)seqLen * hiddenSize * sizeof(float)));
        KernelSupport.ComputeToHostBarrier(cmdBuf);
        _submit.SubmitAndWait();
    }

    /// <summary>
    /// Runs one layer's MoE SwiGLU FFN entirely on the CPU, in place over
    /// <paramref name="normOut"/>. Calls the exact same
    /// <see cref="MoeSwiGluMlp.Route"/> / <see cref="MoeSwiGluMlp.ExecuteRoutedFromAssignments"/>
    /// pair — against the same raw-quant-view weight pointers — that the
    /// pure-CPU <c>Qwen3MoeHybridTransformerModel.ForwardMoeBody</c> uses, so
    /// output is bit-identical to running the whole model on CPU for this
    /// layer. With <paramref name="adapter"/> the routed experts, the shared
    /// expert, the router and the shared-expert gate vector take the runtime
    /// LoRA delta through the same CPU kernels (#2121, #2131); null = base.
    /// </summary>
    private static unsafe void RunMoeLayerOnCpu(MoeLayerWeights moe, int seqLen, int hiddenSize, Span<float> normOut, float blockCoresetTopP = 0f,
        ILoraAdapter? adapter = null, int adapterLayer = -1)
    {
        int numExperts = moe.NumExperts;
        int numExpertsPerTok = moe.NumExpertsPerTok;
        int intermediate = moe.IntermediateSize;
        int totalAssignments = seqLen * numExpertsPerTok;

        int[] assignExpert = ArrayPool<int>.Shared.Rent(totalAssignments);
        float[] assignWeight = ArrayPool<float>.Shared.Rent(totalAssignments);
        int[] bucketCursors = ArrayPool<int>.Shared.Rent(numExperts + 1);
        int[] bucketTokens = ArrayPool<int>.Shared.Rent(totalAssignments);
        int[] bucketSlots = ArrayPool<int>.Shared.Rent(totalAssignments);
        int[] uniqueExperts = ArrayPool<int>.Shared.Rent(numExperts);
        try
        {
            int uniqueCount = MoeSwiGluMlp.Route(
                hidden: normOut,
                gateWeights: moe.Gate,
                assignExpert: assignExpert.AsSpan(0, totalAssignments),
                assignWeight: assignWeight.AsSpan(0, totalAssignments),
                bucketCursors: bucketCursors.AsSpan(0, numExperts + 1),
                bucketTokens: bucketTokens.AsSpan(0, totalAssignments),
                bucketSlots: bucketSlots.AsSpan(0, totalAssignments),
                uniqueExperts: uniqueExperts.AsSpan(0, numExperts),
                numExperts: numExperts,
                numExpertsPerTok: numExpertsPerTok,
                hiddenSize: hiddenSize,
                seqLen: seqLen,
                normTopKProb: moe.NormTopKProb,
                blockCoresetTopP: blockCoresetTopP,
                loraAdapter: adapter, loraLayer: adapterLayer, routerLora: adapter is not null,   // #2131: router LoRA on a CPU-placed layer
                gateWeightsQ8: moe.GateQ8(numExperts, hiddenSize), gateWeightsBf16: moe.GateBf16(numExperts, hiddenSize));   // #2239: the CPU-placed layers narrow too (same decision as the device layers)

            ReadOnlySpan<float> sharedGateSpan = moe.SharedExpertGate is not null
                ? moe.SharedExpertGate.AsSpan()
                : ReadOnlySpan<float>.Empty;

            bool useRawQuantView = moe.HasRawQuantView;
            nint gateBase = useRawQuantView ? moe.GateExpsRaw : 0;
            nint upBase = useRawQuantView ? moe.UpExpsRaw : 0;
            nint downBase = useRawQuantView ? moe.DownExpsRaw : 0;
            QuantizationType gateQt = useRawQuantView ? moe.GateExpsRawQt : QuantizationType.F32;
            QuantizationType upQt = useRawQuantView ? moe.UpExpsRawQt : QuantizationType.F32;
            QuantizationType downQt = useRawQuantView ? moe.DownExpsRawQt : QuantizationType.F32;

            // Per-expert byte stride into the fused gate/up/down tensors — the
            // slice for expert e is at base + e * RowByteSize(M*K, qt), i.e.
            // M * RowByteSize(K, qt) for valid quant data. Mirrors
            // Qwen3MoeHybridTransformerModel.ForwardMoeBody exactly.
            long gateRowBytes = useRawQuantView
                ? Dequantize.RowByteSize((long)intermediate * hiddenSize, gateQt) : 0;
            long upRowBytes = useRawQuantView
                ? Dequantize.RowByteSize((long)intermediate * hiddenSize, upQt) : 0;
            long downRowBytes = useRawQuantView
                ? Dequantize.RowByteSize((long)hiddenSize * intermediate, downQt) : 0;

            ReadOnlySpan<nint> gateF32Ptrs = useRawQuantView ? ReadOnlySpan<nint>.Empty : moe.W1;
            ReadOnlySpan<nint> upF32Ptrs = useRawQuantView ? ReadOnlySpan<nint>.Empty : moe.W3;
            ReadOnlySpan<nint> downF32Ptrs = useRawQuantView ? ReadOnlySpan<nint>.Empty : moe.W2;

            MoeSwiGluMlp.ExecuteRoutedFromAssignments(
                hidden: normOut,
                gateExpsRawBase: gateBase, gateExpsQt: gateQt, gateExpsRowBytes: gateRowBytes, gateExpsF32Ptrs: gateF32Ptrs,
                upExpsRawBase: upBase, upExpsQt: upQt, upExpsRowBytes: upRowBytes, upExpsF32Ptrs: upF32Ptrs,
                downExpsRawBase: downBase, downExpsQt: downQt, downExpsRowBytes: downRowBytes, downExpsF32Ptrs: downF32Ptrs,
                assignExpert: assignExpert.AsSpan(0, totalAssignments),
                assignWeight: assignWeight.AsSpan(0, totalAssignments),
                bucketCursors: bucketCursors.AsSpan(0, numExperts + 1),
                bucketTokens: bucketTokens.AsSpan(0, totalAssignments),
                bucketSlots: bucketSlots.AsSpan(0, totalAssignments),
                uniqueExperts: uniqueExperts.AsSpan(0, numExperts),
                uniqueExpertCount: uniqueCount,
                output: normOut,
                numExperts: numExperts,
                numExpertsPerTok: numExpertsPerTok,
                hiddenSize: hiddenSize,
                intermediateSize: intermediate,
                seqLen: seqLen,
                sharedGateProj: moe.SharedGateProj,
                sharedUpProj: moe.SharedUpProj,
                sharedDownProj: moe.SharedDownProj,
                sharedIntermediateSize: moe.SharedIntermediateSize,
                sharedExpertGate: sharedGateSpan,
                loraAdapter: adapter,
                loraLayer: adapter is null ? -1 : adapterLayer,
                threadPool: null,
                sharedLora: adapter is not null);
        }
        finally
        {
            ArrayPool<int>.Shared.Return(assignExpert);
            ArrayPool<float>.Shared.Return(assignWeight);
            ArrayPool<int>.Shared.Return(bucketCursors);
            ArrayPool<int>.Shared.Return(bucketTokens);
            ArrayPool<int>.Shared.Return(bucketSlots);
            ArrayPool<int>.Shared.Return(uniqueExperts);
        }
    }

    /// <summary>#2239 V1: how a layer with an IQ gate/up bank and a K-quant down bank is served at prefill (<c>DOTLLM_VK_Q4E_CLASSA_ACT</c> at startup, or <see cref="ClassAModeSetting"/> per call to A/B).</summary>
    internal enum ClassAActivation
    {
        /// <summary>Exactly the pre-#2239 selection: IQ4_XS gate/up on the indexed MMVQ, the Q5_K down on the indexed MMQ (the wave64 32-row Q5_K down kernel never fits the 16-row IQ tile list).</summary>
        Off,
        /// <summary>Default: dp4a grouped MMQ on Q8_1 activations (IQ4_XS gate/up + Q4_K/Q5_K down): the cluster these layers ran in before, and the one llama.cpp uses.</summary>
        Q8,
        /// <summary>f16 cooperative-matrix grouped kernels (IQ coopmat gate/up + the 16-row K-quant twin down): F32 activations rounded to f16 in the tile load.</summary>
        F16,
    }

    internal static ClassAActivation ParseClassA(string? v) => v?.ToLowerInvariant() switch
    {
        "off" or "0" => ClassAActivation.Off,
        "f16" => ClassAActivation.F16,
        _ => ClassAActivation.Q8,
    };

    /// <summary>#2239 V1: the class-A prefill activation (<c>DOTLLM_VK_Q4E_CLASSA_ACT</c>). Read ONCE at startup (it is consulted per IQ4_XS layer call); set it per call to A/B.</summary>
    internal static ClassAActivation ClassAModeSetting { get; set; } = ParseClassA(Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_CLASSA_ACT"));

    internal static ClassAActivation ClassAMode() => ClassAModeSetting;

    /// <summary>
    /// #2465: runtime switch for the dp4a grouped MMQ expert prefill (#986), read per layer record so one process can A/B it (the probe's
    /// <c>set VulkanQwen3MoeHybridTransformerModel.GroupedMmqPrefillEnabled 0</c>). Off: a layer the MMQ path would serve falls to the coopmat grouped
    /// kernels where the device has them, else to the per-row indexed kernels (the pre-#2465 path on a device without cooperative matrix).
    /// <c>DOTLLM_VK_MOE_GROUPED_MMQ=0</c> is the load-time form (the kernels are not created).
    /// </summary>
    internal static bool GroupedMmqPrefillEnabled { get; set; } = true;

    /// <summary>
    /// #2467: runtime switch for the dp4a grouped Q6_K MMQ (read per layer record, so the probe can A/B it in one process:
    /// <c>set VulkanQwen3MoeHybridTransformerModel.GroupedQ6KMmqEnabled 0</c> restores the per-row fallback of a Q6_K layer).
    /// <c>DOTLLM_VK_MOE_Q6K_MMQ=0</c> sets the initial value (for an end-to-end <c>dotllm bench</c> A/B in one binary).
    /// </summary>
    internal static bool GroupedQ6KMmqEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_Q6K_MMQ") != "0";

    /// <summary>
    /// #2467: the grouped Q6_K MMQ serves a Q6_K bank only where the device has NO cooperative-matrix grouped Q6_K kernel. With coopmat, a layer with
    /// a Q6_K bank keeps the coopmat grouped kernels it took before (the MMQ branch is preferred whenever both banks have an MMQ kernel, so an
    /// unconditional arm would silently move those layers off coopmat and change the default's numerics).
    /// </summary>
    private MoeGroupedMatmulKQuantMmqKernel? GroupedQ6KMmq => GroupedQ6KMmqEnabled && _kernels.MoeGroupedQ6K is null ? _kernels.MoeGroupedQ6KMmq : null;

    private MoeGroupedMatmulKQuantMmqKernel? GroupedGateUpMmqKernel(QuantizationType qt) => !GroupedMmqPrefillEnabled ? null : qt switch
    {
        QuantizationType.Q4_K => _kernels.MoeGroupedQ4KMmq,
        QuantizationType.Q5_K => _kernels.MoeGroupedQ5KMmq,
        QuantizationType.Q6_K => GroupedQ6KMmq,
        QuantizationType.IQ4_XS when ClassAMode() == ClassAActivation.Q8 => _kernels.MoeGroupedIq4XsMmq,
        _ => null,
    };

    private MoeGroupedMatmulKQuantMmqKernel? GroupedDownMmqKernel(QuantizationType qt) => !GroupedMmqPrefillEnabled ? null : qt switch
    {
        QuantizationType.Q4_K => _kernels.MoeGroupedQ4KMmq,
        QuantizationType.Q5_K => _kernels.MoeGroupedQ5KMmq,
        QuantizationType.Q6_K => GroupedQ6KMmq,
        _ => null,
    };

    /// <summary>
    /// Grouped coopmat K-quant down kernel. <paramref name="sixteenRow"/> asks for the 16-row twin (#2239 V1): a layer whose gate/up kernel is 16-row only
    /// (IQ / legacy quants) shares its tile list with the down projection, but on wave64 <c>MoeGroupedQ5K</c> is the 32-row <c>m64r2</c> form.
    /// Only consulted in the <see cref="ClassAActivation.F16"/> mode (the default Q8 mode serves the layer through the MMQ branch); falls back to the default kernel when no twin exists (Q6_K has none).
    /// </summary>
    private MoeGroupedMatmulKQuantCoopmatKernel? GroupedDownKernel(QuantizationType qt, bool sixteenRow = false) => qt switch
    {
        QuantizationType.Q5_K => sixteenRow && ClassAMode() == ClassAActivation.F16 && _kernels.MoeGroupedQ5K16 is not null ? _kernels.MoeGroupedQ5K16 : _kernels.MoeGroupedQ5K,
        QuantizationType.Q6_K => _kernels.MoeGroupedQ6K,
        _ => null,
    };

    /// <summary>
    /// Grouped coopmat kernel for a gate/up bank of type <paramref name="qt"/> (#821): Q4_K plus the Q5_K/Q6_K kernels the down projection already
    /// uses (UD-Q4_K_XL layer 2 has Q5_K gate/up and used to fall off the grouped path onto the scalar indexed kernels - half the prefill time).
    /// <paramref name="sixteenRow"/> selects the 16-row twin a legacy-quant down (16-row tiles only) shares its tile list with; null when none exists.
    /// </summary>
    private MoeGroupedMatmulKQuantCoopmatKernel? GroupedGateUpKernel(QuantizationType qt, bool sixteenRow)
    {
        var k = qt switch
        {
            QuantizationType.Q4_K => sixteenRow && _kernels.MoeGroupedQ4K16 is not null ? _kernels.MoeGroupedQ4K16 : _kernels.MoeGroupedQ4K,
            QuantizationType.Q5_K => sixteenRow && _kernels.MoeGroupedQ5K16 is not null ? _kernels.MoeGroupedQ5K16 : _kernels.MoeGroupedQ5K,
            QuantizationType.Q6_K => _kernels.MoeGroupedQ6K,
            _ => null,
        };
        return k;
    }

    /// <summary>
    /// Grouped coopmat kernel for a LEGACY-quant gate/up bank (#1015). Only Q8_0: the LFM2.5 Q4_0 banks are served as exact Q8_0 and every other
    /// Q8_0/Q5_1 gate/up bank kept its indexed F32-in kernels (the coopmat path rounds activations to F16, so widening it is a numeric change
    /// for those models that this change deliberately does not make).
    /// </summary>
    private MoeGroupedMatmulLegacyQuantCoopmatKernel? LegacyGateUpKernel(QuantizationType qt)
        => Q8GroupedGateUp && qt == QuantizationType.Q8_0 ? GroupedLegacyDownKernel(qt) : null;

    /// <summary>
    /// Opt-in (LFM2-MoE, #1015): Q8_0 gate/up banks take the grouped coopmat prefill path. Off by default so every other host (Qwen3.x hybrids,
    /// qwen4exp) keeps its previous Q8_0 gate/up path bit-for-bit (before this flag existed, such banks were never grouped).
    /// </summary>
    internal bool Q8GroupedGateUp { get; set; }

    private MoeGroupedMatmulLegacyQuantCoopmatKernel? GroupedLegacyDownKernel(QuantizationType qt) => qt switch
    {
        QuantizationType.Q5_1 => _kernels.MoeGroupedQ5_1,
        QuantizationType.Q8_0 => _kernels.MoeGroupedQ8_0,
        _ => null,
    };

    /// <summary>
    /// True when the grouped coopmat prefill path has a down kernel for <paramref name="qt"/> at input width <paramref name="interm"/>:
    /// K-quants need K % 256 == 0; the legacy Q5_1 / Q8_0 kernels (#849) stage two 32-blocks per round, so K % 64 == 0 (intermediate 640 is fine).
    /// </summary>
    private bool GroupedDownFits(QuantizationType qt, int interm)
        => GroupedDownKernel(qt) is not null ? (interm % 256) == 0
            : GroupedLegacyDownKernel(qt) is not null && _moeUnitScale is not null && (interm % MoeGroupedMatmulLegacyQuantCoopmatKernel.KGroup) == 0;

    /// <summary>#823: the grouped coopmat kernel for an IQ-family bank of type <paramref name="qt"/> (16-row tiles only), or null.</summary>
    private MoeGroupedMatmulIqCoopmatKernel? GroupedIqKernel(QuantizationType qt) => _kernels.MoeGroupedIq(qt);

    /// <summary>
    /// #1348/#1353: the grouped IQ MoE kernels run 64 tokens per workgroup (<c>n64diet</c>; <c>n32diet</c> selectable) on layers where gate/up and down both have that variant, and the
    /// 16-token kernels elsewhere. <c>DOTLLM_VK_MOE_IQ_VARIANT=off</c> (or <c>0</c>) restores the 16-token kernels; any other value names a variant suffix.
    /// Read per layer call so one process can A/B it.
    /// </summary>
    private static string? MoeIqVariant()
        => Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_IQ_VARIANT") switch
        {
            null or "" => "n64diet",
            "off" or "0" => null,
            var v => v,
        };

    /// <summary>
    /// True when the layer's three banks all have a grouped coopmat kernel that agree on one tile list (#823 extends #849/#821 to IQ banks).
    /// IQ and legacy-quant kernels are 16-row only, so any layer containing one needs 16-row kernels everywhere; a K-quant down kernel that
    /// came out as the 32-row row-pair form cannot share the list with an IQ gate/up, and such a layer simply stays on MMVQ.
    /// </summary>
    private bool GroupedKernelsFit(VulkanQwen3MoeMoeUpload.LayerBundle moeW, int hidden, int interm)
    {
        if (moeW.W1QuantType != moeW.W3QuantType) return false;
        // #986: dp4a MMQ grouped path (adaptive 32/64-row tiles, Q8_1 activations). Both gate/up AND down must have
        // MMQ kernels so the tile list row-tile is shared. Also needs the Q8_1 quantizer.
        if (GroupedGateUpMmqKernel(moeW.W1QuantType) is not null && GroupedDownMmqKernel(moeW.W2QuantType) is not null
            && _kernels.QuantizeQ8_1RowsActivations is not null && (interm % 256) == 0)
            return true;
        bool sixteen = GroupedLegacyDownKernel(moeW.W2QuantType) is not null || GroupedIqKernel(moeW.W2QuantType) is not null;
        if (IsIqBankQuant(moeW.W1QuantType))
        {
            if (GroupedIqKernel(moeW.W1QuantType) is not { } iqGu || (hidden % iqGu.KGroup) != 0) return false;
            if (GroupedIqKernel(moeW.W2QuantType) is { } iqd) return (interm % iqd.KGroup) == 0;
            if (GroupedLegacyDownKernel(moeW.W2QuantType) is not null) return GroupedDownFits(moeW.W2QuantType, interm);
            return GroupedDownKernel(moeW.W2QuantType, sixteenRow: true) is { RowTile: 16 } && GroupedDownFits(moeW.W2QuantType, interm);   // #2239: the 16-row Q5_K twin, not the wave64 32-row form
        }
        // Legacy-quant (Q8_0 / Q5_1) gate/up banks (#1015): the same 16-row packed-bank grouped kernel serves them (K = hidden, % 64 == 0).
        if (LegacyGateUpKernel(moeW.W1QuantType) is not null)
            return sixteen && _moeUnitScale is not null && (hidden % MoeGroupedMatmulLegacyQuantCoopmatKernel.KGroup) == 0 && GroupedDownFits(moeW.W2QuantType, interm);
        if (GroupedGateUpKernel(moeW.W1QuantType, sixteenRow: sixteen) is not { } gu || (sixteen && gu.RowTile != 16)) return false;
        if (GroupedIqKernel(moeW.W2QuantType) is { } iqDown) return (interm % iqDown.KGroup) == 0;
        return GroupedDownFits(moeW.W2QuantType, interm);
    }

    /// <summary>
    /// #2239 P8: Q4_K gate/up banks on the grouped MMQ path run the int8 cooperative-matrix GEMM instead of dp4a. Unset
    /// (<c>DOTLLM_VK_MOE_CM1_GATEUP</c>), this is ON for the qwen4exp host only (32/32 interleaved blocks favoured it there, pp512 1.009-1.085); an explicit
    /// <c>1</c>/<c>0</c> applies to every host (opt-in for Qwen3.5/3.6-style hosts, opt-out for qwen4exp). Set per call to A/B (kernels must exist: they are created at load
    /// for qwen4exp, or on any host when the env is explicitly <c>1</c>). See <see cref="Cm1GateUpExplicit"/>.
    /// </summary>
    internal static bool Cm1GateUp { get; set; } = VulkanQwen3MoeHybridKernels.ParseCm1GateUp(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_CM1_GATEUP")).On;

    /// <summary>True when <c>DOTLLM_VK_MOE_CM1_GATEUP</c> was set to a valid 0/1: the value then applies to every host, not only qwen4exp.</summary>
    internal static bool Cm1GateUpExplicit { get; set; } = VulkanQwen3MoeHybridKernels.ParseCm1GateUp(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_CM1_GATEUP")).Explicit;

    /// <summary>Test seam (#2239 P8): deliberate wrong dispatches of the int8-coopmat grouped gate/up, each of which the KL gate must catch. <see cref="None"/> in production.</summary>
    internal enum Cm1MutantKind { None, UpFromGateBank, ExpertsShort }

    /// <summary>Test seam (#2239 P8): the active <see cref="Cm1MutantKind"/>; read once per grouped layer record.</summary>
    internal static Cm1MutantKind Cm1Mutant { get; set; }

    /// <summary>Whether the int8-coopmat gate/up is in force for a host: qwen4exp gets <see cref="Cm1GateUp"/>; others only when explicit.</summary>
    internal static bool Cm1GateUpFor(bool qwen4Host) => (qwen4Host || Cm1GateUpExplicit) && Cm1GateUp;

    /// <summary>
    /// #2239 prefill-B: grouped dp4a MMQ layers at the 32-row tile give experts owning &lt;= 16 rows the 16-row kernels (two work lists; bit-identical).
    /// Measured NEUTRAL in the model (pp512 0.994-1.028, pp2048 0.965-1.010 block ratios) although 7% faster kernel-only; off by default,
    /// <c>DOTLLM_VK_MOE_TILE_SPLIT=1</c> at startup turns it on (the 16-row kernels and the split builder are only created then; setting this per call afterwards A/Bs).
    /// </summary>
    internal static bool MoeTileSplit { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_TILE_SPLIT") == "1";

    /// <summary>Test hook (#2239 prefill-B): grouped MMQ layers recorded on the two-list (16 / 32-row) split.</summary>
    internal long MoeTileSplitLayers { get; private set; }

    private readonly HashSet<int> _perRowFallbackLogged = new();

    /// <summary>
    /// #2465 / #2467: a prefill-sized MoE layer that did NOT take the grouped path although the device runs grouped prefill (the glue kernels exist):
    /// its banks have no grouped kernel here (on a device without cooperative matrix, e.g. a Q5_1 down bank, which has no grouped dp4a MMQ), so every
    /// routed row re-reads its expert. Counted as <see cref="MoePath.PerRowPrefillFallback"/> and logged once per layer.
    /// </summary>
    private void NotePerRowPrefillFallback(VulkanQwen3MoeMoeUpload.LayerBundle moeW, int seqLen, int hidden, int interm, bool loraRoutes)
    {
        if (!LoraRoutes.GroupedExperts(seqLen, GroupedMinTokens, loraRoutes) || moeW.Tier is not null
            || _kernels.MoeExpertOffsets is null || _kernels.MoeExpandGroupByExpert is null || _kernels.MoeUngroupScatter is null) return;
        CountMoePath(MoePath.PerRowPrefillFallback);
        if (!_perRowFallbackLogged.Add(_loraLayer)) return;
        Console.Error.WriteLine(
            $"[vulkan-moe] layer {_loraLayer}: routed experts gate/up {moeW.W1QuantType}/{moeW.W3QuantType} + down {moeW.W2QuantType} (hidden {hidden}, expert width {interm}) " +
            $"have no grouped prefill kernel on this device (cooperative matrix: {(_device.HasCooperativeMatrix ? "yes" : "no")}{(GroupedMmqPrefillEnabled ? "" : "; grouped MMQ switched off")}); this layer's prefill runs the per-row " +
            "indexed expert kernels (every routed row re-reads its expert). Grouped dp4a MMQ covers Q4_K / Q5_K / Q6_K / IQ4_XS gate/up with a Q4_K / Q5_K / Q6_K down (#2467).");
    }

    private static readonly int GroupedMinTokensDefault =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_GROUPED_MIN_TOKENS"), out int g) && g > 0 ? g : 16;

    /// <summary>Smallest token count that takes the expert-grouped coopmat MoE path; per instance so the qwen4exp wrapper can lower it (#876).</summary>
    internal int GroupedMinTokens { get; set; } = GroupedMinTokensDefault;

    /// <summary>
    /// True when this host can serve packed Q4_0 weights natively: dense decode MMVQ, portable or cooperative-matrix GEMM and indexed-MoE MMVQ
    /// exist (integer-dot-product, SPIR-V present, <c>DOTLLM_VK_Q4_0_NATIVE</c> not 0). The grouped coopmat prefill bank kernel is
    /// optional (without it prefill rides the indexed MMVQ).
    /// </summary>
    internal bool SupportsNativeQ4_0
        => VulkanQwen3MoeMoeUpload.Q4_0NativeEnabled && _kernels.MatMulQ4_0Mmvq is not null
           && (_kernels.MatMulQ4_0GemmCoopmat is not null || _kernels.MatMulQ4_0Gemm is not null)
           && _kernels.MoeMmvqIq(QuantizationType.Q4_0) is not null && _kernels.QuantizeQ8_1RowsActivations is not null;

    /// <summary>Opt-in (LFM2-MoE, #1015): decode-sized Q8_0 gate/up banks use the dp4a MMVQ kernel instead of the F32-in indexed kernel.</summary>
    internal bool Q8GateUpMmvq { get; set; }

    /// <summary>
    /// Profile-only (#2239 P0): the grouped-MoE tile and rows-per-expert COUNT rows (<c>tiles(count,not ms)</c>, <c>tilesT*</c>, <c>activeExperts</c>,
    /// <c>expertsWithRows[*]</c>). Each one is a synchronous device download in the middle of the forward: in GPU-timestamp mode it drains the queue
    /// while the host is still recording, which fabricated ~60 ms of <c>~split_gap</c> per pp512 forward and made the profiled wall ~60 ms longer than
    /// the plain one. Off by default, also while stage profiling; <c>DOTLLM_VK_MOE_PROFILE_COUNTS=1</c> at startup or setting this turns it on (counts only,
    /// never read the stage milliseconds of such a run).
    /// </summary>
    internal static bool MoeProfileCounts { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_PROFILE_COUNTS") == "1";

    /// <summary>
    /// Profile-only (#1334/#1349): reads the per-expert group offsets back and accumulates how many tiles each candidate token-tile width
    /// would need (sum of ceil(rows/T) over experts), the active-expert count and a rows-per-expert histogram, so the token-tile roofline
    /// uses the real routing distribution. Keys are counts, not milliseconds. Never runs outside <c>MoeStageProfileEnabled</c>.
    /// </summary>
    private void ProfileRoutingDistribution(int numE)
    {
        Span<float> raw = numE + 1 <= 4096 ? stackalloc float[numE + 1] : new float[numE + 1];
        _device.Download(_state.MoeGroupOffsets!, raw);
        void Add(string key, long v) => _moeStageMs[key] = _moeStageMs.GetValueOrDefault(key) + v;
        foreach (int t in new[] { 16, 32, 48, 64, 128 })
        {
            long tiles = 0;
            for (int e = 0; e < numE; e++)
            {
                uint c = BitConverter.SingleToUInt32Bits(raw[e + 1]) - BitConverter.SingleToUInt32Bits(raw[e]);
                tiles += (c + (uint)t - 1) / (uint)t;
            }
            Add($"tilesT{t}(count,not ms)", tiles);
        }
        for (int e = 0; e < numE; e++)
        {
            uint c = BitConverter.SingleToUInt32Bits(raw[e + 1]) - BitConverter.SingleToUInt32Bits(raw[e]);
            if (c > 0) Add("activeExperts(count,not ms)", 1);
            string bin = c == 0 ? "0" : c <= 4 ? "1-4" : c <= 8 ? "5-8" : c <= 16 ? "9-16" : c <= 32 ? "17-32" : c <= 64 ? "33-64" : c <= 128 ? "65-128" : "129+";
            Add($"expertsWithRows[{bin}](count,not ms)", 1);
        }
        Add("tileLists(count,not ms)", 1);
    }

    /// <summary>
    /// Grouped-by-expert routed FFN (issue #637). Buffer reuse: MoeExpandedInput (broadcast rows) -> packed rows in MoeDownRows ->
    /// gate/up into MoeGateInter/MoeUpInter (packed order) -> SwiGLU -> grouped down into MoeExpandedInput (dead by now) -> ungroup into
    /// MoeDownRows in the original row order, which the weighted scatter then consumes unchanged.
    /// </summary>
    private void RecordGroupedExperts(nint cmdBuf, VulkanQwen3MoeMoeUpload.LayerBundle moeW, int seqLen, int hidden, int interm, int numE, int expandedRows,
        bool fusedGlue, int topK)
    {
        // Resolve kernel availability early so the gather step can be skipped for quantize-once.
        var legacyDown = GroupedLegacyDownKernel(moeW.W2QuantType);
        var iqDown = GroupedIqKernel(moeW.W2QuantType);          // #823
        var iqGateUp = GroupedIqKernel(moeW.W1QuantType);        // #823
        // #1348: 32-token tiles when gate/up AND down both have a wide variant (they share one tile list); otherwise the layer stays at 16.
        if (iqGateUp is not null && iqDown is not null && MoeIqVariant() is { } iqVar
            && _kernels.MoeGroupedIqVariant(moeW.W1QuantType, iqVar) is { } varGu && _kernels.MoeGroupedIqVariant(moeW.W2QuantType, iqVar) is { } varDn
            && varGu.RowTile == varDn.RowTile)
        {
            iqGateUp = varGu;
            iqDown = varDn;
        }
        // #1354: a Q8_0 down bank (5 of 48 qwen4exp layers) has its own 32-token kernel, so those layers join the 32-token tile list too.
        else if (iqGateUp is not null && legacyDown is not null && moeW.W2QuantType == QuantizationType.Q8_0 && MoeIqVariant() is { } iqVarQ8
            && Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_Q8_DOWN_WIDE") != "0"   // A/B / kill switch for the Q8_0 32-token down kernel only
            && _kernels.MoeGroupedIqVariant(moeW.W1QuantType, iqVarQ8) is { } varGuQ8 && _kernels.MoeGroupedQ8_0Wide(iqVarQ8) is { } q8Wide
            && varGuQ8.RowTile == q8Wide.RowTile)
        {
            iqGateUp = varGuQ8;
            legacyDown = q8Wide;
        }
        // #2239 V1 (default): an IQ4_XS gate/up bank with a K-quant down rides the dp4a grouped MMQ path on Q8_1 activations like the Q4_K layers.
        if (iqGateUp is not null && iqDown is null && legacyDown is null && IsIqBankQuant(moeW.W1QuantType)
            && GroupedGateUpMmqKernel(moeW.W1QuantType) is not null && GroupedDownMmqKernel(moeW.W2QuantType) is not null
            && _kernels.QuantizeQ8_1RowsActivations is not null && (interm % 256) == 0)
        {
            iqGateUp = null;
            CountMoePath(MoePath.GroupedIqMmq);
        }
        var gateUpMmq = (iqGateUp is null && legacyDown is null && iqDown is null) ? GroupedGateUpMmqKernel(moeW.W1QuantType) : null;
        var downMmq = (gateUpMmq is not null) ? GroupedDownMmqKernel(moeW.W2QuantType) : null;
        bool useMmq = gateUpMmq is not null && downMmq is not null
            && _kernels.QuantizeQ8_1RowsActivations is not null && (interm % 256) == 0;
        bool useQuantizeOnce = useMmq && fusedGlue && _kernels.MoeExpandGatherGroupQ8_1 is not null;
        // #2465: without cooperative matrix there is no grouped IQ kernel, so the V1 block above never ran; an IQ4_XS gate/up layer still takes the MMQ path.
        if (useMmq && IsIqBankQuant(moeW.W1QuantType) && GroupedIqKernel(moeW.W1QuantType) is null) CountMoePath(MoePath.GroupedIqMmq);

        _kernels.MoeExpertOffsets!.Record(cmdBuf, _state.MoeTopkIndices, _state.MoeGroupCounts, _state.MoeGroupOffsets, _state.MoeGroupCounters,
            rows: expandedRows, numExperts: numE);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        MoeStage("expert_offsets");

        if (useQuantizeOnce)
        {
            // Quantize-once: quantize compact [seqLen] NormOutput to Q8_1, then Q8_1 gather into expert order.
            // Saves topK× quantize work + gathers Q8_1 (~1 B/elem) instead of F32 (4 B/elem).
            _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf, _state.NormOutput, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                n: seqLen, k: hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            MoeStage("quantize_q8_compact");

            _kernels.MoeExpandGatherGroupQ8_1!.Record(cmdBuf, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                _state.MoeTopkIndices, _state.MoeGroupOffsets, _state.MoeGroupCounters,
                _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeGroupPerm, _state.MoeGroupInvPerm,
                rows: expandedRows, k: hidden, numExperts: numE, topK: topK);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            MoeStage("q8_gather_group");
        }
        else
        {
            if (fusedGlue)
                _kernels.MoeExpandGatherGroup!.Record(cmdBuf, _state.NormOutput, _state.MoeTopkIndices, _state.MoeGroupOffsets,
                    _state.MoeGroupCounters, _state.MoeDownRows, _state.MoeGroupPerm, _state.MoeGroupInvPerm,
                    rows: expandedRows, hidden: hidden, numExperts: numE, topK: topK);
            else
                _kernels.MoeExpandGroupByExpert!.Record(cmdBuf, _state.MoeExpandedInput, _state.MoeTopkIndices, _state.MoeGroupOffsets,
                    _state.MoeGroupCounters, _state.MoeDownRows, _state.MoeGroupPerm, rows: expandedRows, hidden: hidden, numExperts: numE);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            MoeStage("expand_group");
        }

        // Launch only the (expert, 16-row tile) pairs that exist. The legacy grid (every expert x every possible row tile; a token routes
        // to an expert at most once, so no expert owns more than seqLen rows) launched ~30x more workgroups than there was work and the
        // early-out workgroups alone cost ~100 ms of a 512-token prefill. DOTLLM_VK_MOE_INDIRECT_TILES=0 restores it.
        // A legacy-quant down kernel only exists for 16-row tiles, so when gate/up would be the 32-row row-pair form the layer's gate/up
        // drops to the 16-row Q4_K kernel to share one tile list (the tile list is rebuilt per layer).
        CountMoePath(MoePath.GroupedPrefill);
        if (legacyDown is not null) CountMoePath(MoePath.GroupedLegacyDown);
        if (iqGateUp is not null) CountMoePath(MoePath.GroupedIqGateUp);
        if (iqDown is not null) CountMoePath(MoePath.GroupedIqDown);
        if (moeW.W1QuantType != QuantizationType.Q4_K) CountMoePath(MoePath.GroupedGateUpNotQ4K);

        // #986: dp4a grouped MMQ path — Q8_1 activations, preferred over coopmat for K-quant-only layers.
        // Both gate/up AND down must have MMQ kernels so the tile list shares one row-tile (32 or 64).
        if (useMmq)
        {
            CountMoePath(MoePath.GroupedMmqPrefill);
            // One tile list serves gate/up and down, so the row tile must exist in both (#2467: the Q6_K kernel ships the 32-row tile only).
            int mmqTileN = Math.Min(gateUpMmq!.SelectRowTile(seqLen), downMmq!.SelectRowTile(seqLen));
            if (!useQuantizeOnce)
            {
                _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf, _state.MoeDownRows, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                    n: expandedRows, k: hidden);
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
                MoeStage("quantize_q8_gate_up");
            }

            var tileBuildMmq = _kernels.MoeBuildTileList;
            // #2239 prefill-B: per-expert tile height. Experts with <= 16 rows (most of them at pp512) run the 16-row kernels, the rest the 32-row
            // kernels, from two work lists built in one pass; both read the same expert-sorted rows and write disjoint ones (bit-identical outputs).
            var splitBuild = tileBuildMmq is not null && MoeTileSplit && mmqTileN == 32 && !Cm1GateUpFor(Config.Architecture == Architecture.Qwen4Exp) && gateUpMmq.HasSixteenRow && downMmq!.HasSixteenRow
                ? _kernels.MoeBuildTileListSplit : null;
            int splitBaseB = MoeBuildTileListSplitKernel.ListBBase(numE);
            const int splitArgsB = 2 * MoeBuildTileListKernel.ArgsStrideBytes;
            if (splitBuild is not null)
            {
                MoeTileSplitLayers++;
                splitBuild.Record(cmdBuf, _state.MoeGroupOffsets, _state.MoeGroupDispatchArgs, numE, gateUpMmq.MTiles(interm), downMmq!.MTiles(hidden));
                KernelSupport.ComputeToIndirectAndComputeBarrier(cmdBuf);
                MoeStage("tile_list_build");
                foreach (var (tn, argOff, listBase) in new[] { (16, 0, -1), (32, splitArgsB, splitBaseB) })
                {
                    gateUpMmq.RecordIndirect(cmdBuf, moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeGroupOffsets,
                        _state.MoeGateInter, _state.MoeGroupDispatchArgs, argOff, m: interm, k: hidden, rows: expandedRows, numExperts: numE, tileN: tn, tileListBase: listBase);
                    gateUpMmq.RecordIndirect(cmdBuf, moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeGroupOffsets,
                        _state.MoeUpInter, _state.MoeGroupDispatchArgs, argOff, m: interm, k: hidden, rows: expandedRows, numExperts: numE, tileN: tn, tileListBase: listBase);
                }
            }
            else if (tileBuildMmq is not null)
            {
                tileBuildMmq.Record(cmdBuf, _state.MoeGroupOffsets, _state.MoeGroupDispatchArgs, numE,
                    gateUpMmq.MTiles(interm), downMmq!.MTiles(hidden), tileRows: mmqTileN);
                KernelSupport.ComputeToIndirectAndComputeBarrier(cmdBuf);
                if (MoeStageProfileEnabled)
                {
                    MoeStage("tile_list_build");
                    if (MoeProfileCounts)
                    {
                        Span<float> raw = stackalloc float[6];
                        _device.Download(_state.MoeGroupDispatchArgs, raw);
                        _moeStageMs["tiles(count,not ms)"] = _moeStageMs.GetValueOrDefault("tiles(count,not ms)") + BitConverter.SingleToUInt32Bits(raw[1]);
                        _moeStageLast = System.Diagnostics.Stopwatch.GetTimestamp();
                    }
                }
                // #2239 V4: Q4_K gate/up on the int8 cooperative-matrix grouped GEMM (same Q8_1 activations, same tile list) when switched on.
                var cm1 = Cm1GateUpFor(Config.Architecture == Architecture.Qwen4Exp) && moeW.W1QuantType == QuantizationType.Q4_K
                    ? (mmqTileN == 32 ? _kernels.MoeGroupedQ4KCm1N32 : _kernels.MoeGroupedQ4KCm1N64) : null;
                if (cm1 is not null && cm1.MTiles(interm) == gateUpMmq.MTiles(interm) && cm1.SupportsK(hidden))
                {
                    CountMoePath(MoePath.GroupedCm1GateUp);
                    var cm1Mut = Cm1Mutant;   // test seam (#2239 P8): None in production
                    cm1.RecordGroupedIndirect(cmdBuf, moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeGroupOffsets,
                        _state.MoeGateInter, _state.MoeGroupDispatchArgs, 0, m: interm, k: hidden,
                        rows: expandedRows,
                        numExperts: cm1Mut == Cm1MutantKind.ExpertsShort ? numE - 1 : numE);
                    cm1.RecordGroupedIndirect(cmdBuf, cm1Mut == Cm1MutantKind.UpFromGateBank ? moeW.W1Bank : moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeGroupOffsets,
                        _state.MoeUpInter, _state.MoeGroupDispatchArgs, 0, m: interm, k: hidden, rows: expandedRows, numExperts: numE);
                }
                else
                {
                gateUpMmq.RecordIndirect(cmdBuf, moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeGroupOffsets,
                    _state.MoeGateInter, _state.MoeGroupDispatchArgs, 0, m: interm, k: hidden, rows: expandedRows, numExperts: numE, tileN: mmqTileN);
                gateUpMmq.RecordIndirect(cmdBuf, moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeGroupOffsets,
                    _state.MoeUpInter, _state.MoeGroupDispatchArgs, 0, m: interm, k: hidden, rows: expandedRows, numExperts: numE, tileN: mmqTileN);
                }
            }
            else
            {
                gateUpMmq.Record(cmdBuf, moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeGroupOffsets,
                    _state.MoeGateInter, m: interm, k: hidden, rows: expandedRows, numExperts: numE, tileN: mmqTileN, maxRowsPerExpert: seqLen);
                gateUpMmq.Record(cmdBuf, moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeGroupOffsets,
                    _state.MoeUpInter, m: interm, k: hidden, rows: expandedRows, numExperts: numE, tileN: mmqTileN, maxRowsPerExpert: seqLen);
            }
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            MoeStage("grouped_gate_up");

            if (_kernels.SwiGluQuantizeRows is { } swiGluQuant)
            {
                swiGluQuant.Record(cmdBuf, _state.MoeGateInter, _state.MoeUpInter, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                    n: expandedRows * interm, oai: false);
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
                MoeStage("swiglu_quantize_fused");
            }
            else
            {
                _kernels.SwiGlu.Record(cmdBuf, _state.MoeGateInter, _state.MoeUpInter, _state.MoeSiluInter, n: expandedRows * interm);
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
                MoeStage("swiglu");

                _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf, _state.MoeSiluInter, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                    n: expandedRows, k: interm);
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
                MoeStage("quantize_q8_down");
            }

            if (splitBuild is not null)
            {
                downMmq!.RecordIndirect(cmdBuf, moeW.W2Bank, _state.MoeSiluInterXq, _state.MoeSiluInterXds, _state.MoeGroupOffsets,
                    _state.MoeExpandedInput, _state.MoeGroupDispatchArgs, MoeBuildTileListKernel.ArgsStrideBytes, m: hidden, k: interm, rows: expandedRows, numExperts: numE, tileN: 16);
                downMmq.RecordIndirect(cmdBuf, moeW.W2Bank, _state.MoeSiluInterXq, _state.MoeSiluInterXds, _state.MoeGroupOffsets,
                    _state.MoeExpandedInput, _state.MoeGroupDispatchArgs, 3 * MoeBuildTileListKernel.ArgsStrideBytes, m: hidden, k: interm, rows: expandedRows, numExperts: numE, tileN: 32,
                    tileListBase: splitBaseB);
            }
            else if (tileBuildMmq is not null)
                downMmq!.RecordIndirect(cmdBuf, moeW.W2Bank, _state.MoeSiluInterXq, _state.MoeSiluInterXds, _state.MoeGroupOffsets,
                    _state.MoeExpandedInput, _state.MoeGroupDispatchArgs, MoeBuildTileListKernel.ArgsStrideBytes, m: hidden, k: interm, rows: expandedRows, numExperts: numE, tileN: mmqTileN);
            else
                downMmq!.Record(cmdBuf, moeW.W2Bank, _state.MoeSiluInterXq, _state.MoeSiluInterXds, _state.MoeGroupOffsets,
                    _state.MoeExpandedInput, m: hidden, k: interm, rows: expandedRows, numExperts: numE, tileN: mmqTileN, maxRowsPerExpert: seqLen);
        }
        else
        {
        var legacyGateUp = iqGateUp is null ? LegacyGateUpKernel(moeW.W1QuantType) : null;   // #1015: Q8_0 gate/up banks
        var gateUpKernel = iqGateUp is null && legacyGateUp is null ? GroupedGateUpKernel(moeW.W1QuantType, sixteenRow: legacyDown is not null || iqDown is not null)! : null;
        var downKernel = GroupedDownKernel(moeW.W2QuantType, sixteenRow: iqGateUp is not null || legacyGateUp is not null);
        int downMTiles = downKernel?.MTiles(hidden) ?? legacyDown?.MTiles(hidden) ?? iqDown!.MTiles(hidden);
        int gateUpMTiles = iqGateUp?.MTiles(interm) ?? legacyGateUp?.MTiles(interm) ?? gateUpKernel!.MTiles(interm);
        var tileBuild = _kernels.MoeBuildTileList;
        if (tileBuild is not null)
        {
            tileBuild.Record(cmdBuf, _state.MoeGroupOffsets, _state.MoeGroupDispatchArgs, numE,
                gateUpMTiles, downMTiles, tileRows: iqGateUp?.RowTile ?? legacyGateUp?.RowTile ?? gateUpKernel!.RowTile);
            KernelSupport.ComputeToIndirectAndComputeBarrier(cmdBuf);
            if (MoeStageProfileEnabled)
            {
                MoeStage("tile_list_build");
                if (MoeProfileCounts)
                {
                    Span<float> raw = stackalloc float[6];
                    _device.Download(_state.MoeGroupDispatchArgs, raw);   // uint triples reinterpreted as float bits
                    _moeStageMs["tiles(count,not ms)"] = _moeStageMs.GetValueOrDefault("tiles(count,not ms)") + BitConverter.SingleToUInt32Bits(raw[1]);
                    ProfileRoutingDistribution(numE);
                    _moeStageLast = System.Diagnostics.Stopwatch.GetTimestamp();
                }
            }
            if (iqGateUp is not null)
            {
                iqGateUp.RecordIndirect(cmdBuf, moeW.W1Bank, _state.MoeDownRows, _state.MoeGroupOffsets, _state.MoeGateInter,
                    _state.MoeGroupDispatchArgs, 0, m: interm, k: hidden, rows: expandedRows, numExperts: numE);
                iqGateUp.RecordIndirect(cmdBuf, moeW.W3Bank, _state.MoeDownRows, _state.MoeGroupOffsets, _state.MoeUpInter,
                    _state.MoeGroupDispatchArgs, 0, m: interm, k: hidden, rows: expandedRows, numExperts: numE);
            }
            else if (legacyGateUp is not null)
            {
                legacyGateUp.RecordIndirect(cmdBuf, moeW.W1Bank, _state.MoeDownRows, _state.MoeGroupOffsets, _state.MoeGateInter, _moeUnitScale!,
                    applyScale: false, _state.MoeGroupDispatchArgs, 0, m: interm, k: hidden, rows: expandedRows, numExperts: numE);
                legacyGateUp.RecordIndirect(cmdBuf, moeW.W3Bank, _state.MoeDownRows, _state.MoeGroupOffsets, _state.MoeUpInter, _moeUnitScale!,
                    applyScale: false, _state.MoeGroupDispatchArgs, 0, m: interm, k: hidden, rows: expandedRows, numExperts: numE);
            }
            else
            {
                gateUpKernel!.RecordIndirect(cmdBuf, moeW.W1Bank, _state.MoeDownRows, _state.MoeGroupOffsets, _state.MoeGateInter,
                    _state.MoeGroupDispatchArgs, 0, m: interm, k: hidden, rows: expandedRows, numExperts: numE);
                gateUpKernel.RecordIndirect(cmdBuf, moeW.W3Bank, _state.MoeDownRows, _state.MoeGroupOffsets, _state.MoeUpInter,
                    _state.MoeGroupDispatchArgs, 0, m: interm, k: hidden, rows: expandedRows, numExperts: numE);
            }
        }
        else
        {
            if (iqGateUp is not null)
            {
                iqGateUp.Record(cmdBuf, moeW.W1Bank, _state.MoeDownRows, _state.MoeGroupOffsets, _state.MoeGateInter,
                    m: interm, k: hidden, rows: expandedRows, numExperts: numE, maxRowsPerExpert: seqLen);
                iqGateUp.Record(cmdBuf, moeW.W3Bank, _state.MoeDownRows, _state.MoeGroupOffsets, _state.MoeUpInter,
                    m: interm, k: hidden, rows: expandedRows, numExperts: numE, maxRowsPerExpert: seqLen);
            }
            else if (legacyGateUp is not null)
            {
                legacyGateUp.Record(cmdBuf, moeW.W1Bank, _state.MoeDownRows, _state.MoeGroupOffsets, _state.MoeGateInter, _moeUnitScale!,
                    applyScale: false, m: interm, k: hidden, rows: expandedRows, numExperts: numE, maxRowsPerExpert: seqLen);
                legacyGateUp.Record(cmdBuf, moeW.W3Bank, _state.MoeDownRows, _state.MoeGroupOffsets, _state.MoeUpInter, _moeUnitScale!,
                    applyScale: false, m: interm, k: hidden, rows: expandedRows, numExperts: numE, maxRowsPerExpert: seqLen);
            }
            else
            {
                gateUpKernel!.Record(cmdBuf, moeW.W1Bank, _state.MoeDownRows, _state.MoeGroupOffsets, _state.MoeGateInter,
                    m: interm, k: hidden, rows: expandedRows, numExperts: numE, maxRowsPerExpert: seqLen);
                gateUpKernel.Record(cmdBuf, moeW.W3Bank, _state.MoeDownRows, _state.MoeGroupOffsets, _state.MoeUpInter,
                    m: interm, k: hidden, rows: expandedRows, numExperts: numE, maxRowsPerExpert: seqLen);
            }
        }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        MoeStage("grouped_gate_up");

        _kernels.SwiGlu.Record(cmdBuf, _state.MoeGateInter, _state.MoeUpInter, _state.MoeSiluInter, n: expandedRows * interm);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        MoeStage("swiglu");

        if (iqDown is not null)
        {
            if (tileBuild is not null)
                iqDown.RecordIndirect(cmdBuf, moeW.W2Bank, _state.MoeSiluInter, _state.MoeGroupOffsets, _state.MoeExpandedInput,
                    _state.MoeGroupDispatchArgs, MoeBuildTileListKernel.ArgsStrideBytes, m: hidden, k: interm, rows: expandedRows, numExperts: numE);
            else
                iqDown.Record(cmdBuf, moeW.W2Bank, _state.MoeSiluInter, _state.MoeGroupOffsets, _state.MoeExpandedInput,
                    m: hidden, k: interm, rows: expandedRows, numExperts: numE, maxRowsPerExpert: seqLen);
        }
        else if (legacyDown is not null)
        {
            // The legacy kernels take a (never applied here) per-expert scale buffer in the same binding slot.
            if (tileBuild is not null)
                legacyDown.RecordIndirect(cmdBuf, moeW.W2Bank, _state.MoeSiluInter, _state.MoeGroupOffsets, _state.MoeExpandedInput, _moeUnitScale!,
                    applyScale: false, _state.MoeGroupDispatchArgs, MoeBuildTileListKernel.ArgsStrideBytes, m: hidden, k: interm, rows: expandedRows, numExperts: numE);
            else
                legacyDown.Record(cmdBuf, moeW.W2Bank, _state.MoeSiluInter, _state.MoeGroupOffsets, _state.MoeExpandedInput, _moeUnitScale!,
                    applyScale: false, m: hidden, k: interm, rows: expandedRows, numExperts: numE, maxRowsPerExpert: seqLen);
        }
        else if (tileBuild is not null)
            downKernel!.RecordIndirect(cmdBuf, moeW.W2Bank, _state.MoeSiluInter, _state.MoeGroupOffsets, _state.MoeExpandedInput,
                _state.MoeGroupDispatchArgs, MoeBuildTileListKernel.ArgsStrideBytes, m: hidden, k: interm, rows: expandedRows, numExperts: numE);
        else
            downKernel!.Record(cmdBuf, moeW.W2Bank, _state.MoeSiluInter, _state.MoeGroupOffsets, _state.MoeExpandedInput,
                m: hidden, k: interm, rows: expandedRows, numExperts: numE, maxRowsPerExpert: seqLen);
        } // end else (!useMmq)
        // Shared by the MMQ and coopmat arms (#1351): the barrier that publishes the down output and the unfused ungroup used to sit INSIDE
        // the coopmat else-block (a merge-resolution slip, bcfb6804), so the MMQ arm raced the combine and skipped the ungroup.
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        MoeStage("grouped_down");
        if (!fusedGlue)
        {
            _kernels.MoeUngroupScatter!.Record(cmdBuf, _state.MoeExpandedInput, _state.MoeGroupPerm, _state.MoeDownRows, rows: expandedRows, hidden: hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            MoeStage("ungroup");
        }
    }

    /// <summary>
    /// Records the routed-MoE SwiGLU FFN dispatch using the per-layer banks
    /// uploaded by <see cref="VulkanQwen3MoeMoeUpload.UploadLayer"/>. Mirrors
    /// the routed path of <see cref="VulkanTransformerModel"/>'s
    /// <c>RecordMoeLayer</c> and folds in the optional Qwen1.5-MoE-style
    /// sigmoid-gated shared expert.
    /// </summary>
    private unsafe void RecordMoeLayer(
        nint cmdBuf, VulkanQwen3MoeMoeUpload.LayerBundle moeW,
        VulkanDevice.Buffer? postAttnNormWeight, int seqLen, int hidden, float eps, float blockCoresetTopP = 0f)
    {
        if (_currentLora is not null && moeW.Edge0Mtp is not null && LoraTargetsMoeSiteOf(_loraLayer))
            throw new LoraNotSupportedException("A LoRA adapter cannot run on an Edge0 MTP head layer (the head stays the base drafter; no delta hook).");   // unreachable through admission (the MTP block is no adapter layer); a safety net
        if (moeW.Edge0 is not null) { RecordEdge0MoeLayer(cmdBuf, moeW, seqLen); return; }   // Edge0 latent MoE (G3, #1981)
        if (moeW.Edge0Mtp is not null) { RecordEdge0MtpMoeLayer(cmdBuf, moeW, seqLen); return; }   // Edge0 MTP head experts (G6, #1990)
        int interm = moeW.IntermediateSize;
        int numE = moeW.NumExperts;
        int topK = moeW.NumExpertsPerTok;
        int expandedRows = seqLen * topK;
        bool lora = _currentLora is not null;
        // #2255: the Q5_K/Q6_K gate/up MMVQ and the multi-row Q5_K/Q6_K down (#2239 V2) are tested on qwen4exp only (no post-attention norm), so
        // Qwen3.5/3.6 and LFM2-MoE keep the pre-V2 kernels until they get per-model tests. DOTLLM_VK_MOE_KQUANT_ALL_HOSTS=1 opts them in.
        bool kqHost = postAttnNormWeight is null || KQuantAllHosts;
        bool loraRoutes = LoraBypassesFusedRoutes;   // #2121: the grouped coopmat experts and the overlapped shared chain have no delta hooks
        MoeStageBegin();

        // qwen4exp (no post-attention norm): the block input is already in NormOutput. Single-token decode on the fused indexed-MMVQ chain (#885);
        // everything else stages a copy for the serial shared expert (the routed scatter overwrites NormOutput).
        if (postAttnNormWeight is null)
        {
            if (CanRecordMoeDecodeQ4E(moeW, seqLen, hidden))
            {
                if (LoraRoutes.FusedSingleToken(loraRoutes)) { RecordMoeDecodeQ4E(cmdBuf, moeW, hidden); return; }
                LoraSingleTokenMoeBypasses++;   // #2161: the fused decode chain has no delta hooks; the indexed chain below applies them
            }
            RecordCopyBufferRange(cmdBuf, _state.NormOutput, _state.MoeSharedInput, 0, 0, (ulong)((long)seqLen * hidden * sizeof(float)));
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
        }

        // #1452: the shared-expert chain has no dependency on the routed experts until the final gated add, so (2..8 rows, packed Q8_0 shared
        // weights) its steps ride the routed chain's barrier epochs instead of running as ~11 serial barrier epochs after the scatter.
        _ovNext = -1;
        bool ovShared = LoraRoutes.OverlappedShared(loraRoutes) && CanOverlapShared(moeW, seqLen, hidden);
        if (ovShared) OvBegin(moeW, postAttnNormWeight, seqLen, hidden, eps);

        // 1. Router gate logits.
        RecordRouterMatmul(cmdBuf, moeW, numE, hidden, seqLen);
        OvPoint(cmdBuf);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        // #2131: router LoRA, llama.cpp placement: the delta joins the raw logits BEFORE the top-k (an adapter can change the selected experts).
        // Also the LFM2-MoE router hook (#2210): the delta lands before the selection bias + sigmoid top-k as well (one hook for both hosts; it used to be applied twice).
        if (_currentLora is not null && LoraMut != LoraMutantVk.RouterAfterTopk)
            ApplyLoraVk(cmdBuf, _loraLayer, Qwen3MoeHybridLora.RouterSite, _state.NormOutput, _state.MoeRouterLogits, seqLen, hidden, numE);
        Q4Tap(cmdBuf, "moe.router_logits", _q4RouteLayer, _state.MoeRouterLogits, seqLen, numE);
        MoeStage("router");

        // 1b. Clover block expert coreset (preview forwards only, #1828): mask the router logits before the top-k.
        if (blockCoresetTopP > 0f)
        {
            if (moeW.SigmoidGating) throw new NotSupportedException("The Clover block coreset is defined for softmax routing only.");
            _cloverKernels!.RecordCoreset(cmdBuf, _state.MoeRouterLogits, seqLen, numE, topK, blockCoresetTopP);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }

        // 2. Top-k: softmax (Qwen), or sigmoid + selection bias (LFM2-MoE, #1015).
        if (moeW.SigmoidGating)
        {
            _kernels.MoeTopkSigmoid!.Record(cmdBuf,
                _state.MoeRouterLogits, moeW.SelectionBias!, _state.MoeTopkIndices, _state.MoeTopkWeights,
                seqLen: seqLen, numExperts: numE, k: topK, normTopKProb: moeW.NormTopKProb, weightsScale: moeW.WeightsScale);
        }
        else
        _kernels.MoeTopkSoftmax.Record(cmdBuf,
            _state.MoeRouterLogits, _state.MoeTopkIndices, _state.MoeTopkWeights,
            seqLen: seqLen, numExperts: numE, k: topK, normTopKProb: moeW.NormTopKProb);
        OvPoint(cmdBuf);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (_currentLora is not null && LoraMut == LoraMutantVk.RouterAfterTopk)   // mutant: the delta lands after the selection was made
            ApplyLoraVk(cmdBuf, _loraLayer, Qwen3MoeHybridLora.RouterSite, _state.NormOutput, _state.MoeRouterLogits, seqLen, hidden, numE);
        MoeStage("topk");
        if (Q4RouteDebug != 0 && seqLen >= 2 && postAttnNormWeight is null) RecordRouteDebug(cmdBuf, seqLen, topK);   // #2239 diagnostics, off by default
        // #939 expert tiering: the host makes the selected experts resident (ends this command buffer, loads misses, reopens one) and rewrites the ids
        // as slot numbers; the expert kernels below then bound-check against the SLOT count. Null tier (resident, the default) records nothing extra.
        if (moeW.Tier is { } tier)
        {
            if (seqLen != 1) throw new NotSupportedException("Tiered routed experts support single-row forwards only (prototype, #939).");
            if (lora)
            {
                // #2162: the tier rewrites MoeTopkIndices in place with SLOT numbers; the adapter's expert-to-slot table is keyed by expert id, so keep a copy of the ids.
                KernelSupport.ComputeTransferFullBarrier(cmdBuf);
                RecordCopyBufferRange(cmdBuf, _state.MoeTopkIndices, LoraExpertIds(topK), 0, 0, (ulong)(topK * sizeof(int)));
                KernelSupport.ComputeTransferFullBarrier(cmdBuf);
                _loraIdsOverride = _loraExpertIds;
            }
            cmdBuf = tier.AfterTopk(moeW.TierLayer, cmdBuf, _state.MoeTopkIndices);
            numE = moeW.BankExperts;
        }
        else _loraIdsOverride = null;

        // Issue #637: prefill batches group the routed rows by expert and run each expert's weights through a coopmat GEMM once per
        // 16-row tile (the indexed kernels below re-read an expert's weights for every routed row). Resident Q4_K gate/up + Q5_K/Q6_K down only (UD-Q4_K_M mixes both down types).
        bool grouped = LoraRoutes.GroupedExperts(seqLen, GroupedMinTokens, loraRoutes)
            && GroupedKernelsFit(moeW, hidden, interm)
            && _kernels.MoeExpertOffsets is not null && _kernels.MoeExpandGroupByExpert is not null && _kernels.MoeUngroupScatter is not null
            && (hidden % 256) == 0;
        if (!grouped) NotePerRowPrefillFallback(moeW, seqLen, hidden, interm, loraRoutes);
        // Fused glue: gather the token rows straight into expert order (no broadcast pass) and combine straight from the grouped down
        // output (no ungroup pass). DOTLLM_VK_MOE_FUSED_GLUE=0 restores broadcast + expand + ungroup + scatter.
        bool fusedGlue = grouped && _kernels.MoeExpandGatherGroup is not null && _kernels.MoeWeightedScatterGrouped is not null
            && (hidden & 3) == 0;
        // #2239 multi-row experts: 2..8-row steps read each selected expert's weights once for all the tokens that selected it.
        // qwen4exp (no post-attention norm) by default: the other hybrid-MoE hosts have no non-LoRA 2..8-row test asserting this path yet (DOTLLM_VK_MOE_TG_ALL=1 opts them in).
        bool tgHost = postAttnNormWeight is null || TokenGroupedAllHosts;
        var tgGateUp = !grouped && tgHost && TokenGroupedRows(seqLen, topK, lora, moeW) && moeW.W1QuantType == moeW.W3QuantType
            && _kernels.MoeTg(moeW.W1QuantType, TokenGroupedGateUpRows) is { } tgu && (interm % tgu.RowsPerGroup) == 0 && (hidden % 256) == 0 ? tgu : null;
        var tgDown = !grouped && tgHost && TokenGroupedRows(seqLen, topK, lora, moeW)
            && _kernels.MoeTg(moeW.W2QuantType, TokenGroupedDownRows) is { } tgd && (hidden % tgd.RowsPerGroup) == 0 && (interm % 256) == 0 ? tgd : null;
        // ... and SwiGLU + the down projection's Q8_1 quantize in one dispatch (bit-identical to the pair; the F32 activation is only read by LoRA).
        // #2239 D4: Q5_K down at a small intermediate: SwiGLU fused into an F32-activation token-grouped down (supersedes the Q8_1 variants below).
        MoeIndexedMatmulQ5KF32InSwigluTokenGroupedKernel? tgDownF32 = null;
        if (tgDown is not null && TokenGroupedDownF32In && _currentLora is null && moeW.W2QuantType == QuantizationType.Q5_K && interm <= Q5KDownF32InMaxK
            && _kernels.MoeTgQ5KDownF32In(TokenGroupedDownF32InRows) is { } tgf && (hidden % tgf.RowsPerGroup) == 0)
            tgDownF32 = tgf;
        bool tgSwiGluQuant = tgDown is not null && tgDownF32 is null && TokenGroupedFusedSwiGlu && _kernels.SwiGluQuantizeRows is not null && (interm % 32) == 0;
        if (!fusedGlue && tgGateUp is null)   // the token-grouped gate/up reads the per-token rows (xDiv = topK): no broadcast
        {
            // 3. Broadcast NormOutput[seqLen, hidden] → MoeExpandedInput[seqLen*topK, hidden].
            _kernels.MoeBroadcast.Record(cmdBuf,
                _state.NormOutput, _state.MoeExpandedInput,
                seqLen: seqLen, topK: topK, hidden: hidden);
            OvPoint(cmdBuf);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            MoeStage("broadcast");
        }
        if (grouped)
        {
            RecordGroupedExperts(cmdBuf, moeW, seqLen, hidden, interm, numE, expandedRows, fusedGlue, topK);
        }
        else
        {
        // 4. Indexed expert matmuls. All paths share the same buffer contract
        //    (bank/x/indices/y) and the same shape (m, k, n, numExperts) —
        //    only the dequant differs, and each bank picks its OWN kernel
        //    independently via its own resolved quant type (#372):
        //       F32 banks  → MoeIndexedMatmul (plain F32 dot)
        //       Q6_K/Q4_K/Q5_K banks → the matching per-row-dequant kernel
        //    See VulkanQwen3MoeMoeUpload remarks for the residency caveat.
        //
        // #383: when both gate/up banks are Q4_K-resident and the dp4a MMQ kernel
        // is available, quantize MoeExpandedInput to Q8_1 ONCE (gate and up share
        // the same activation row + K=hidden) and route both through the dp4a
        // indexed matmul instead of the scalar per-element kernel. Down (K=
        // intermediate, a different activation buffer) isn't covered by this pass
        // — it stays on its own resolved-bank kernel (Q5_K for the cached
        // UD-Q4_K_XL checkpoint, no MMQ variant wired for that bank yet).
        bool decodeMmvq = seqLen < GroupedMinTokens;
        bool useGateUpMmq = tgGateUp is null && _moeIndexedMmqEnabled
            && _kernels.MoeIndexedMatmulQ4KMmq is not null
            && moeW.W1QuantType == QuantizationType.Q4_K
            && moeW.W3QuantType == QuantizationType.Q4_K
            && (hidden % MoeIndexedMatmulQ4KMmqKernel.Q4_KGroupSize) == 0;
        if (tgGateUp is not null)
        {
            _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf, _state.NormOutput, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, n: seqLen, k: hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            CountMoePath(MoePath.TokenGroupedGateUp);
            int tpp = Math.Min(seqLen, MoeIndexedMatmulTokenGroupedKernel.MaxTokensPerPass);
            tgGateUp.Record(cmdBuf, moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeTopkIndices, _state.MoeGateInter,
                m: interm, k: hidden, n: expandedRows, numExperts: numE, tokensPerPass: tpp, xDiv: topK, vectorized: TokenGroupedQ5KVec);
            tgGateUp.Record(cmdBuf, moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeTopkIndices, _state.MoeUpInter,
                m: interm, k: hidden, n: expandedRows, numExperts: numE, tokensPerPass: tpp, xDiv: topK, vectorized: TokenGroupedQ5KVec);
        }
        else if (useGateUpMmq)
        {
            _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf,
                _state.MoeExpandedInput, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                n: expandedRows, k: hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            // Decode-sized batches: the coalesced subgroup-per-cell MMVQ GEMV instead of the one-thread-per-cell MMQ.
            var gateUpMmvq = decodeMmvq ? _kernels.MoeMmvqQ4K : null;
            // #876: 2..15-token steps use the multi-row variant (same per-row accumulation order, NR output rows per workgroup; a few ULP from the one-row kernel).
            if (gateUpMmvq is not null && EffMoeMrMinRows > 0 && seqLen >= EffMoeMrMinRows && SmallRowGemvEnabled && _kernels.MoeMmvqQ4KMr is { } q4Mr && (interm % q4Mr.RowsPerGroup) == 0)
            { gateUpMmvq = q4Mr; CountSmallRow(SmallRowPath.MoeQ4KMr); }
            if (gateUpMmvq is not null)
            {
                gateUpMmvq.Record(cmdBuf,
                    moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                    _state.MoeTopkIndices, _state.MoeGateInter,
                    m: interm, k: hidden, n: expandedRows, numExperts: numE);
                gateUpMmvq.Record(cmdBuf,
                    moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                    _state.MoeTopkIndices, _state.MoeUpInter,
                    m: interm, k: hidden, n: expandedRows, numExperts: numE);
            }
            else
            {
            _kernels.MoeIndexedMatmulQ4KMmq!.Record(cmdBuf,
                moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeTopkIndices, _state.MoeGateInter,
                m: interm, k: hidden, n: expandedRows, numExperts: numE);
            _kernels.MoeIndexedMatmulQ4KMmq!.Record(cmdBuf,
                moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeTopkIndices, _state.MoeUpInter,
                m: interm, k: hidden, n: expandedRows, numExperts: numE);
            }
        }
        else if (Q8GateUpMmvq && decodeMmvq && moeW.W1QuantType == QuantizationType.Q8_0 && moeW.W3QuantType == QuantizationType.Q8_0
            && _kernels.MoeMmvqQ8_0 is not null && _kernels.QuantizeQ8_1RowsActivations is not null && (hidden % 32) == 0)
        {
            // #1015: decode-sized Q8_0 gate/up banks read the Q8_1-quantized activation through the dp4a MMVQ kernel (the down projection already does)
            // instead of the one-thread-per-cell F32-in indexed kernel: LFM2.5 decode gate/up measured ~42 GB/s there vs ~190 GB/s on the MMVQ.
            _kernels.QuantizeQ8_1RowsActivations.Record(cmdBuf,
                _state.MoeExpandedInput, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                n: expandedRows, k: hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            _kernels.MoeMmvqQ8_0.Record(cmdBuf, moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeTopkIndices, _state.MoeGateInter, m: interm, k: hidden, n: expandedRows, numExperts: numE);
            _kernels.MoeMmvqQ8_0.Record(cmdBuf, moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeTopkIndices, _state.MoeUpInter, m: interm, k: hidden, n: expandedRows, numExperts: numE);
        }
        else if (decodeMmvq && kqHost && GateUpKQuantMmvqOk(moeW, hidden) && _kernels.QuantizeQ8_1RowsActivations is not null)
        {
            // #2239 V2: decode / verify-sized Q5_K / Q6_K gate/up (UD-Q4_K_M layers 32-39) read the Q8_1-quantized activation through the dp4a
            // MMVQ (one quantize shared by gate and up) instead of the one-thread-per-cell F32-in kernel (3.3-3.55 ms vs 0.55 ms in llama.cpp at 1 row).
            _kernels.QuantizeQ8_1RowsActivations.Record(cmdBuf,
                _state.MoeExpandedInput, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                n: expandedRows, k: hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            CountMoePath(MoePath.KQuantMmvqGateUp);
            var kGu = PickKQuantMmvq(moeW.W1QuantType, EffMoeMrMinRows > 0 && seqLen >= EffMoeMrMinRows && SmallRowGemvEnabled, interm);
            kGu.Record(cmdBuf, moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeTopkIndices, _state.MoeGateInter, m: interm, k: hidden, n: expandedRows, numExperts: numE);
            kGu.Record(cmdBuf, moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeTopkIndices, _state.MoeUpInter, m: interm, k: hidden, n: expandedRows, numExperts: numE);
        }
        else if (IsIqBankQuant(moeW.W1QuantType) || IsIqBankQuant(moeW.W3QuantType))
        {
            // #823: IQ-family gate/up banks have only a dp4a MMVQ kernel (no scalar F32-in one), so any row count that is not served by
            // the grouped coopmat path takes it. The expanded activation is quantized to Q8_1 once for both banks (same row, K = hidden).
            _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf,
                _state.MoeExpandedInput, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                n: expandedRows, k: hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            CountMoePath(MoePath.IqMmvqGateUp);
            RecordGateUpBank(cmdBuf, moeW.W1QuantType, moeW.W1Bank, _state.MoeGateInter, interm, hidden, expandedRows, numE);
            RecordGateUpBank(cmdBuf, moeW.W3QuantType, moeW.W3Bank, _state.MoeUpInter, interm, hidden, expandedRows, numE);
        }
        else
        {
            RecordIndexedMoeMatmul(cmdBuf, moeW.W1QuantType,
                moeW.W1Bank, _state.MoeExpandedInput, _state.MoeTopkIndices, _state.MoeGateInter,
                m: interm, k: hidden, n: expandedRows, numExperts: numE);
            RecordIndexedMoeMatmul(cmdBuf, moeW.W3QuantType,
                moeW.W3Bank, _state.MoeExpandedInput, _state.MoeTopkIndices, _state.MoeUpInter,
                m: interm, k: hidden, n: expandedRows, numExperts: numE);
        }
        OvPoint(cmdBuf);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        MoeStage("gate_up");
        if (lora)   // #2121: per-expert deltas on the gate / up rows, before SwiGLU (the F32 broadcast activation is the input on every route above)
        {
            ApplyExpertLoraVk(cmdBuf, _loraLayer, "gate_proj", _state.MoeExpandedInput, _state.MoeGateInter, expandedRows, hidden, interm);
            ApplyExpertLoraVk(cmdBuf, _loraLayer, "up_proj", _state.MoeExpandedInput, _state.MoeUpInter, expandedRows, hidden, interm);
        }

        // 5. SwiGLU: silu(gate) * up
        if (tgDownF32 is not null) { }   // fused into the F32-activation down below
        else if (tgSwiGluQuant)
        {
            CountMoePath(MoePath.TokenGroupedSwiGluQuant);
            _kernels.SwiGluQuantizeRows!.Record(cmdBuf, _state.MoeGateInter, _state.MoeUpInter, _state.MoeSiluInterXq, _state.MoeSiluInterXds, n: expandedRows * interm, oai: false);
        }
        else
        _kernels.SwiGlu.Record(cmdBuf, _state.MoeGateInter, _state.MoeUpInter, _state.MoeSiluInter,
            n: expandedRows * interm);
        OvPoint(cmdBuf);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        MoeStage("swiglu");

        // 6. Indexed down matmul. #383 follow-up: same dp4a swap as gate/up, for the
        // Q5_K-resident down bank (K=intermediate, MoeSiluInter as input — a
        // different activation buffer than gate/up's, so its own quantize pass).
        bool downMmvq = tgDown is null && (decodeMmvq || IsIqBankQuant(moeW.W2QuantType)) && _kernels.QuantizeQ8_1RowsActivations is not null && DownMmvqFits(moeW.W2QuantType, interm);
        bool useDownMmq = _moeIndexedMmqEnabled
            && _kernels.MoeIndexedMatmulQ5KMmq is not null
            && moeW.W2QuantType == QuantizationType.Q5_K
            && (interm % MoeIndexedMatmulQ5KMmqKernel.Q5_KGroupSize) == 0;
        if (tgDownF32 is not null)
        {
            CountMoePath(MoePath.TokenGroupedDown);
            CountMoePath(MoePath.TokenGroupedDownF32In);
            tgDownF32.Record(cmdBuf, moeW.W2Bank, _state.MoeGateInter, _state.MoeUpInter, _state.MoeTopkIndices, _state.MoeDownRows,
                m: hidden, k: interm, n: expandedRows, numExperts: numE, tokensPerPass: Math.Min(seqLen, MoeIndexedMatmulTokenGroupedKernel.MaxTokensPerPass));
        }
        else if (tgDown is not null)
        {
            if (!tgSwiGluQuant)
            {
                _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf, _state.MoeSiluInter, _state.MoeSiluInterXq, _state.MoeSiluInterXds, n: expandedRows, k: interm);
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
            }
            CountMoePath(MoePath.TokenGroupedDown);
            tgDown.Record(cmdBuf, moeW.W2Bank, _state.MoeSiluInterXq, _state.MoeSiluInterXds, _state.MoeTopkIndices, _state.MoeDownRows,
                m: hidden, k: interm, n: expandedRows, numExperts: numE, tokensPerPass: Math.Min(seqLen, MoeIndexedMatmulTokenGroupedKernel.MaxTokensPerPass), vectorized: TokenGroupedQ5KVec);
        }
        else if (downMmvq)
        {
            _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf,
                _state.MoeSiluInter, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                n: expandedRows, k: interm);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            CountMoePath(MoePath.MmvqDown);
            if (IsLegacyQuant(moeW.W2QuantType)) CountMoePath(MoePath.MmvqLegacyDown);
            if (IsIqBankQuant(moeW.W2QuantType)) CountMoePath(MoePath.IqMmvqDown);
            RecordDownMmvq(cmdBuf, moeW.W2QuantType, moeW, hidden, interm, expandedRows, numE,
                multiRow: EffMoeMrMinRows > 0 && seqLen >= EffMoeMrMinRows && SmallRowGemvEnabled
                    && (kqHost || moeW.W2QuantType is not (QuantizationType.Q5_K or QuantizationType.Q6_K)));   // K-quant multi-row down: qwen4exp only (#2255)
        }
        else if (useDownMmq)
        {
            CountMoePath(MoePath.IndexedMmqDown);   // #2239: the uncounted arm S0 found serving class A's down projection
            _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf,
                _state.MoeSiluInter, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                n: expandedRows, k: interm);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            _kernels.MoeIndexedMatmulQ5KMmq!.Record(cmdBuf,
                moeW.W2Bank, _state.MoeSiluInterXq, _state.MoeSiluInterXds,
                _state.MoeTopkIndices, _state.MoeDownRows,
                m: hidden, k: interm, n: expandedRows, numExperts: numE);
        }
        else
        {
            RecordIndexedMoeMatmul(cmdBuf, moeW.W2QuantType,
                moeW.W2Bank, _state.MoeSiluInter, _state.MoeTopkIndices, _state.MoeDownRows,
                m: hidden, k: interm, n: expandedRows, numExperts: numE);
        }
        OvPoint(cmdBuf);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        MoeStage("down");
        if (lora) ApplyExpertLoraVk(cmdBuf, _loraLayer, "down_proj", _state.MoeSiluInter, _state.MoeDownRows, expandedRows, interm, hidden);   // #2121: before the router weight scales the rows

        }

        // 7. Weighted scatter into NormOutput.
        if (_ovNext >= 0) OvFlush(cmdBuf);   // grouped / other routed variants reach fewer epochs: finish the shared chain before the scatter
        if (PerturbSkip == "scatter") { }
        else if (fusedGlue)
            _kernels.MoeWeightedScatterGrouped!.Record(cmdBuf,
                _state.MoeExpandedInput, _state.MoeGroupInvPerm, _state.MoeTopkWeights, _state.NormOutput,
                seqLen: seqLen, topK: topK, hiddenSize: hidden);
        else
            _kernels.MoeWeightedScatter.Record(cmdBuf,
                _state.MoeDownRows, _state.MoeTopkWeights, _state.NormOutput,
                seqLen: seqLen, topK: topK, hiddenSize: hidden);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        MoeStage("weighted_scatter");

        // 8. Shared-expert branch (Qwen1.5-MoE sigmoid-gated convention).
        if (_ovNext >= 0)
        {
            OvFinish(cmdBuf);
            MoeStage("shared_expert");
        }
        else if (moeW.HasSharedExpert && PerturbSkip != "shared")
        {
            RecordSharedExpert(cmdBuf, moeW, postAttnNormWeight, seqLen, hidden, eps);
            MoeStage("shared_expert");
        }
    }

    /// <summary>
    /// Gate/up bank matmul for a layer that has an IQ-family bank (#823): an IQ bank reads the Q8_1 activation through its MMVQ kernel;
    /// a non-IQ sibling bank (never seen in the real files, which keep gate and up on one type) falls back to its F32-in indexed kernel.
    /// </summary>
    private void RecordGateUpBank(nint cmdBuf, QuantizationType qt, VulkanDevice.Buffer bank, VulkanDevice.Buffer y, int interm, int hidden, int rows, int numE)
    {
        if (IsIqBankQuant(qt))
            (_kernels.MoeMmvqIq(qt) ?? throw new InvalidOperationException($"No indexed MMVQ kernel for resident {qt} banks (integer-dot-product missing?)."))
                .Record(cmdBuf, bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeTopkIndices, y,
                    m: interm, k: hidden, n: rows, numExperts: numE);
        else
            RecordIndexedMoeMatmul(cmdBuf, qt, bank, _state.MoeExpandedInput, _state.MoeTopkIndices, y, m: interm, k: hidden, n: rows, numExperts: numE);
    }

    /// <summary>#2239 V7 diagnostic: with timestamp stage profiling on, serialise the fused decode MoE router phase into router_gemv / shared_gate_up_gemv / topk_only / shared_swiglu rows (adds barriers; timing attribution only).</summary>
    internal static bool Q4SplitRouterStages { get; set; }

    /// <summary>
    /// qwen4exp single-token MoE decode on the fused chain (#885), the no-post-attention-norm twin of <see cref="RecordMoeDecodeFast"/>.
    /// On by default; <c>DOTLLM_VK_Q4E_MOE_FUSED=0</c> (or setting this) restores the general serial path.
    /// </summary>
    internal static bool Q4MoeDecodeFused { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_MOE_FUSED") != "0";

    /// <summary>Single-token fused scatter + shared-gate add in the qwen4exp decode chain (#885). <c>DOTLLM_VK_Q4E_COMBINE_FUSED=0</c> (or setting this) restores the two dispatches.</summary>
    internal static bool Q4CombineFused { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_COMBINE_FUSED") != "0";

    /// <summary>Test hook (#885): decode MoE layers that used the fused combine kernel.</summary>
    internal long Q4CombineFusedLayers { get; private set; }

    /// <summary>
    /// #2239 D1: a Q5_K routed down at one decode row runs on the F32 activation (SwiGLU fused into the read, router weight folded in), the way llama.cpp does
    /// below K = 2048 on AMD, instead of quantize-to-Q8_1 + dp4a MMVQ. On by default; <c>DOTLLM_VK_Q4E_DOWN_F32IN=0</c> at startup or setting this (A/B) restores the MMVQ.
    /// </summary>
    internal static bool Q5KDownF32In { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_Q4E_DOWN_F32IN") != "0";

    /// <summary>Largest expert intermediate (the K of the down) taken by the F32-activation Q5_K down (#2239 D1); llama.cpp's K &lt; 2048 rule, bounded by the 4 KiB-per-slot activation read.</summary>
    internal static int Q5KDownF32InMaxK { get; set; } = 1024;

    /// <summary>Test hook (#2239 D1): decode MoE layers whose routed down ran on the F32-activation Q5_K kernel.</summary>
    internal long Q5KDownF32InLayers { get; private set; }

    /// <summary>Test hook (#885): MoE layers recorded on the fused qwen4exp decode chain.</summary>
    internal long Q4MoeFusedLayers { get; private set; }

    /// <summary>
    /// One decode row, resident Q4_K gate/up (indexed MMVQ with the broadcast folded in as xDiv), any MMVQ-capable down bank (K-quants and the
    /// legacy Q5_1 / Q8_0 of the real file), and a sigmoid-gated shared expert. Layers outside that (UD-Q4_K_XL layer 2 has Q5_K gate/up) keep the general path.
    /// </summary>
    /// <summary>
    /// Gate/up banks the fused qwen4exp decode chain can read with <c>xDiv</c>: Q4_K (as before), or one IQ-family type on both banks (#823; the
    /// indexed IQ MMVQ kernels take the same <c>xDiv</c> broadcast). A mixed pair stays on the general path.
    /// </summary>
    private bool FusedDecodeGateUpOk(VulkanQwen3MoeMoeUpload.LayerBundle moeW, int hidden)
    {
        if (moeW.W1QuantType == QuantizationType.Q4_K && moeW.W3QuantType == QuantizationType.Q4_K) return _kernels.MoeMmvqQ4K is not null;
        if (GateUpKQuantMmvqOk(moeW, hidden)) return true;   // #2239 V2: Q5_K / Q6_K gate/up (UD-Q4_K_M layers 32-39) join the fused chain
        return IsIqBankQuant(moeW.W1QuantType) && moeW.W1QuantType == moeW.W3QuantType
            && _kernels.MoeMmvqIq(moeW.W1QuantType) is { } iq && (hidden % iq.GroupSize) == 0;
    }

    private bool CanRecordMoeDecodeQ4E(VulkanQwen3MoeMoeUpload.LayerBundle moeW, int seqLen, int hidden)
        => Q4MoeDecodeFused && seqLen == 1 && seqLen < GroupedMinTokens
            && _kernels.QuantizeQ8_1RowsActivations is not null && _kernels.SwiGluQuantizeFused is not null
            && FusedDecodeGateUpOk(moeW, hidden)
            && DownMmvqFits(moeW.W2QuantType, moeW.IntermediateSize)
            && moeW.HasSharedExpert && moeW.SharedExpertGate is not null && moeW.SharedGate is not null && moeW.SharedUp is not null && moeW.SharedDown is not null
            && (hidden % 256) == 0 && (moeW.IntermediateSize % 32) == 0
            && QuantizeQ8_1RowsKernel.PackedBytes(moeW.NumExpertsPerTok, moeW.IntermediateSize) <= _state.MoeSiluInterXq.Size;

    private void RecordMoeDecodeQ4E(nint cmdBuf, VulkanQwen3MoeMoeUpload.LayerBundle moeW, int hidden)
    {
        int interm = moeW.IntermediateSize;
        int numE = moeW.NumExperts;
        int topK = moeW.NumExpertsPerTok;
        int sharedI = moeW.SharedIntermediateSize;
        Q4MoeFusedLayers++;
        CountMoePath(MoePath.FusedDecode);
        MoeStageBegin();

        // Phase 0: quantize the single block-input row once (the indexed MMVQ reads it for every topK slot via xDiv).
        _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf, _state.NormOutput, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, n: 1, k: hidden);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        MoeStage("quantize_x");

        // Phase 1: router + the shared-expert gate/up (Q8_0 raw copies read the quantized row; otherwise the F32/F16 matmul reads NormOutput) + gate logit.
        RecordRouterMatmul(cmdBuf, moeW, numE, hidden, seqLen: 1, xqReady: true);   // #2239: Xq/Xds hold this row (shared Q8_0 gate/up read them too)
        // #2239 V7 diagnostic: serialise the phase so the router GEMV, shared gate/up and (below) top-k / shared SwiGLU each get their own stage row.
        bool splitRouterStages = Q4SplitRouterStages && MoeStageProfileEnabled && StageTimestamps;
        if (splitRouterStages) { KernelSupport.ComputeToComputeBarrier(cmdBuf); MoeStage("router_gemv"); }
        if (moeW.SharedGateQ8 is not null && moeW.SharedUpQ8 is not null && _kernels.MatMulQ8Mmvq is not null)
        {
            RecordMatmul(cmdBuf, moeW.SharedGateQ8, QuantizationType.Q8_0, _state.NormOutput, _state.MoeSharedGate,
                outputDim: sharedI, inputDim: hidden, seqLen: 1, xqReady: true);
            RecordMatmul(cmdBuf, moeW.SharedUpQ8, QuantizationType.Q8_0, _state.NormOutput, _state.MoeSharedUp,
                outputDim: sharedI, inputDim: hidden, seqLen: 1, xqReady: true);
        }
        else
        {
            RecordMatmul(cmdBuf, moeW.SharedGate!, moeW.SharedQuantType, _state.NormOutput, _state.MoeSharedGate, outputDim: sharedI, inputDim: hidden, seqLen: 1);
            RecordMatmul(cmdBuf, moeW.SharedUp!, moeW.SharedQuantType, _state.NormOutput, _state.MoeSharedUp, outputDim: sharedI, inputDim: hidden, seqLen: 1);
        }
        RecordMatmul(cmdBuf, moeW.SharedExpertGate!, QuantizationType.F32, _state.NormOutput, _state.MoeSharedGateLogits, outputDim: 1, inputDim: hidden, seqLen: 1);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        MoeStage(splitRouterStages ? "shared_gate_up_gemv" : "router");

        // Phase 2: top-k routing + shared SwiGLU.
        _kernels.MoeTopkSoftmax.Record(cmdBuf, _state.MoeRouterLogits, _state.MoeTopkIndices, _state.MoeTopkWeights,
            seqLen: 1, numExperts: numE, k: topK, normTopKProb: moeW.NormTopKProb);
        if (splitRouterStages) { KernelSupport.ComputeToComputeBarrier(cmdBuf); MoeStage("topk_only"); }
        _kernels.SwiGlu.Record(cmdBuf, _state.MoeSharedGate, _state.MoeSharedUp, _state.MoeSharedSilu, n: sharedI);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        MoeStage(splitRouterStages ? "shared_swiglu" : "topk");
        // #939 expert tiering: the host makes the selected experts resident (ends this command buffer, loads misses, reopens one) and rewrites the ids
        // as slot numbers; the expert kernels below then bound-check against the SLOT count. Null tier (resident, the default) records nothing extra.
        if (moeW.Tier is { } tier)
        {
            if (1 != 1) throw new NotSupportedException("Tiered routed experts support single-row forwards only (prototype, #939).");
            cmdBuf = tier.AfterTopk(moeW.TierLayer, cmdBuf, _state.MoeTopkIndices);
            numE = moeW.BankExperts;
        }

        // Phase 3: routed gate/up + shared down. The multi-row variant (2 output rows per workgroup) is the measured decode win (#885).
        bool mr = EffMoeMrMinRows > 0 && 1 >= EffMoeMrMinRows && SmallRowGemvEnabled;   // one decode row
        if (IsIqBankQuant(moeW.W1QuantType))
        {
            // #823: IQ gate/up (UD-IQ4_XS, ISTA GSQ-RCO files) on the same fused chain; the IQ MMVQ kernels take the xDiv broadcast.
            var iqGu = _kernels.MoeMmvqIq(moeW.W1QuantType)!;
            CountMoePath(MoePath.IqMmvqGateUp);
            iqGu.Record(cmdBuf, moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeTopkIndices, _state.MoeGateInter, m: interm, k: hidden, n: topK, numExperts: numE, xDiv: topK);
            iqGu.Record(cmdBuf, moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeTopkIndices, _state.MoeUpInter, m: interm, k: hidden, n: topK, numExperts: numE, xDiv: topK);
        }
        else if (moeW.W1QuantType is QuantizationType.Q5_K or QuantizationType.Q6_K)
        {
            // #2239 V2: K-quant (Q5_K / Q6_K) gate/up on the same chain; the MMVQ kernels take the xDiv broadcast.
            var kGu = PickKQuantMmvq(moeW.W1QuantType, mr, interm);
            CountMoePath(MoePath.KQuantMmvqGateUp);
            kGu.Record(cmdBuf, moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeTopkIndices, _state.MoeGateInter, m: interm, k: hidden, n: topK, numExperts: numE, xDiv: topK);
            kGu.Record(cmdBuf, moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeTopkIndices, _state.MoeUpInter, m: interm, k: hidden, n: topK, numExperts: numE, xDiv: topK);
        }
        else
        {
            var gateUp = _kernels.MoeMmvqQ4K!;
            if (mr && _kernels.MoeMmvqQ4KMr is { } q4Mr && (interm % q4Mr.RowsPerGroup) == 0)
            { gateUp = q4Mr; CountSmallRow(SmallRowPath.MoeQ4KMr); }
            gateUp.Record(cmdBuf, moeW.W1Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeTopkIndices, _state.MoeGateInter, m: interm, k: hidden, n: topK, numExperts: numE, xDiv: topK);
            gateUp.Record(cmdBuf, moeW.W3Bank, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeTopkIndices, _state.MoeUpInter, m: interm, k: hidden, n: topK, numExperts: numE, xDiv: topK);
        }
        // #987: see the Q4E-fused decode path - a packed shared down must not quantise into MoeExpandedInputXq while the routed MMVQs read it.
        bool sharedDownLate = moeW.SharedQuantType is not (QuantizationType.F16 or QuantizationType.F32);
        if (!sharedDownLate)
            RecordMatmul(cmdBuf, moeW.SharedDown!, moeW.SharedQuantType, _state.MoeSharedSilu, _state.MoeSharedSumA, outputDim: hidden, inputDim: sharedI, seqLen: 1);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        MoeStage("gate_up");
        if (sharedDownLate)
            RecordMatmul(cmdBuf, moeW.SharedDown!, moeW.SharedQuantType, _state.MoeSharedSilu, _state.MoeSharedSumA, outputDim: hidden, inputDim: sharedI, seqLen: 1);

        // #2239 D1: a Q5_K down at a small intermediate reads the gate/up rows as F32, SwiGLU in the load, router weight in the epilogue (llama.cpp's
        // K < 2048 rule: no Q8_1 quantise, no SwiGLU dispatch). Anything else keeps the quantize + dp4a MMVQ below.
        bool f32Down = Q5KDownF32In && _currentLora is null && moeW.W2QuantType == QuantizationType.Q5_K && interm <= Q5KDownF32InMaxK && (interm % 256) == 0
            && _kernels.MoeQ5KDownF32In is { } f32Kernel && (hidden % f32Kernel.RowsPerGroup) == 0
            && Q4CombineFused && _kernels.MoeScatterGatedAddDecode is not null;   // the folded router weight needs the combine that adds the slot rows unweighted
        if (f32Down)
        {
            // Phase 4+5: SwiGLU + routed down in one dispatch (no Q8_1 scratch, no extra barrier).
            CountMoePath(MoePath.MmvqDown);
            Q5KDownF32InLayers++;
            _kernels.MoeQ5KDownF32In!.Record(cmdBuf, moeW.W2Bank, _state.MoeGateInter, _state.MoeUpInter, _state.MoeTopkIndices, _state.MoeTopkWeights,
                _state.MoeDownRows, m: hidden, k: interm, n: topK, numExperts: numE);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            MoeStage("down");
        }
        else
        {
            // Phase 4: routed SwiGLU fused with the Q8_1 quantize feeding the down projection.
            _kernels.SwiGluQuantizeFused!.Record(cmdBuf, _state.MoeGateInter, _state.MoeUpInter, _state.MoeSiluInter,
                _state.MoeSiluInterXq, _state.MoeSiluInterXds, n: topK * interm);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            MoeStage("swiglu");

            // Phase 5: routed down.
            CountMoePath(MoePath.MmvqDown);
            if (IsLegacyQuant(moeW.W2QuantType)) CountMoePath(MoePath.MmvqLegacyDown);
            if (IsIqBankQuant(moeW.W2QuantType)) CountMoePath(MoePath.IqMmvqDown);
            RecordDownMmvq(cmdBuf, moeW.W2QuantType, moeW, hidden, interm, topK, numE, multiRow: mr);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            MoeStage("down");
        }

        // Phase 6: combine into NormOutput (every NormOutput reader finished in phase 1): weighted scatter of the topK rows + the shared sigmoid-gated add.
        if (_kernels.MoeScatterGatedAddDecode is { } fusedCombine && Q4CombineFused)
        {
            fusedCombine.Record(cmdBuf, _state.MoeDownRows, _state.MoeTopkWeights, _state.MoeSharedSumA, _state.MoeSharedGateLogits, _state.NormOutput,
                topK: topK, hiddenSize: hidden, weightsFolded: f32Down);
            Q4CombineFusedLayers++;
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            MoeStage("weighted_scatter");
        }
        else
        {
            _kernels.MoeWeightedScatter.Record(cmdBuf, _state.MoeDownRows, _state.MoeTopkWeights, _state.NormOutput, seqLen: 1, topK: topK, hiddenSize: hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            MoeStage("weighted_scatter");
            _kernels.MoeSigmoidGatedAdd.Record(cmdBuf, output: _state.NormOutput, b: _state.MoeSharedSumA, gateLogits: _state.MoeSharedGateLogits,
                seqLen: 1, hiddenSize: hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            MoeStage("shared_expert");
        }
    }

    /// <summary>
    /// Per-bank-quant-type dispatcher for a routed-expert indexed matmul. Each
    /// bank's storage type is resolved independently at upload time (#372,
    /// see <see cref="VulkanQwen3MoeMoeUpload.LayerBundle.W1QuantType"/> /
    /// <c>W2QuantType</c> / <c>W3QuantType</c>); the caller passes the
    /// specific bank's own quant type here so this helper stays oblivious to
    /// whether the layer is F32-streaming or resident, and whether sibling
    /// banks share its quant type or not.
    /// </summary>
    private void RecordIndexedMoeMatmul(
        nint cmdBuf, QuantizationType bankQuantType,
        VulkanDevice.Buffer bank, VulkanDevice.Buffer x,
        VulkanDevice.Buffer indices, VulkanDevice.Buffer y,
        int m, int k, int n, int numExperts)
    {
        switch (bankQuantType)
        {
            case QuantizationType.Q6_K:
                _kernels.MoeIndexedMatmulQ6K.Record(cmdBuf, bank, x, indices, y,
                    m: m, k: k, n: n, numExperts: numExperts);
                break;
            case QuantizationType.Q4_K:
                _kernels.MoeIndexedMatmulQ4K.Record(cmdBuf, bank, x, indices, y,
                    m: m, k: k, n: n, numExperts: numExperts);
                break;
            case QuantizationType.Q5_K:
                _kernels.MoeIndexedMatmulQ5K.Record(cmdBuf, bank, x, indices, y,
                    m: m, k: k, n: n, numExperts: numExperts);
                break;
            case QuantizationType.Q5_1:
                (_kernels.MoeIndexedMatmulQ5_1 ?? throw new InvalidOperationException("moe_indexed_matmul_q5_1_f32.spv missing."))
                    .Record(cmdBuf, bank, x, indices, y, _moeUnitScale!, m: m, k: k, n: n, numExperts: numExperts);
                break;
            case QuantizationType.Q8_0:
                (_kernels.MoeIndexedMatmulQ8_0 ?? throw new InvalidOperationException("moe_indexed_matmul_q8_0_f32.spv missing."))
                    .Record(cmdBuf, bank, x, indices, y, m: m, k: k, n: n, numExperts: numExperts);
                break;
            case QuantizationType.F32:
                _kernels.MoeIndexedMatmul.Record(cmdBuf, bank, x, indices, y,
                    m: m, k: k, n: n, numExperts: numExperts);
                break;
            default:
                // Other quant types aren't wired through the resident-bank
                // upload path yet — UploadLayer falls back to F32, so we
                // should never see them here. Defensive throw catches a
                // future upload-side regression that introduces a new bank
                // quant type without updating this dispatch site.
                throw new InvalidOperationException(
                    $"Unsupported MoE bank quant type: {bankQuantType}. " +
                    "Add a kernel dispatch arm and an upload-side branch in " +
                    "VulkanQwen3MoeMoeUpload.UploadLayer.");
        }
    }

    // ── Shared-expert overlap (#1452) ────────────────────────────────────────

    /// <summary>
    /// Runtime switch for overlapping the 2..8-row shared-expert chain with the routed-expert chain (#1452);
    /// <c>DOTLLM_VK_SHARED_OVERLAP=0</c> at startup disables (A/B and diagnostics).
    /// </summary>
    internal static bool SharedOverlapEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_SHARED_OVERLAP") != "0";

    private const int SharedOverlapSteps = 6;
    private int _ovNext = -1;   // next shared-chain step to record into the current routed barrier epoch; -1 = overlap inactive for this layer
    private VulkanQwen3MoeMoeUpload.LayerBundle? _ovMoe;
    private VulkanDevice.Buffer? _ovNorm;
    private int _ovSeqLen, _ovHidden;
    private float _ovEps;

    /// <summary>
    /// True when the shared-expert chain of this layer can ride the routed chain's barrier epochs: packed Q8_0 shared weights at 2..8 rows
    /// (the multi-column MMVQ GEMV), the fused gated add, and a dedicated Q8_1 activation scratch (the routed gate/up own
    /// <c>MoeExpandedInputXq/Xds</c>). Same kernels and inputs as the serial chain, so results are bit-identical.
    /// </summary>
    private bool CanOverlapShared(VulkanQwen3MoeMoeUpload.LayerBundle moeW, int seqLen, int hidden)
        => SharedOverlapEnabled && moeW.HasSharedExpert && PerturbSkip != "shared"
           && moeW.SharedQuantType == QuantizationType.Q8_0 && moeW.SharedExpertGate is not null
           && moeW.SharedGate is not null && moeW.SharedUp is not null && moeW.SharedDown is not null
           && moeW.Tier is null
           && seqLen >= 2 && seqLen <= VulkanQwen3MoeHybridForwardState.SharedOverlapMaxRows && SmallRowQ8(seqLen)
           && _kernels.MoeSharedGateAdd is not null && (hidden & 31) == 0 && (moeW.SharedIntermediateSize & 31) == 0
           && _state.SharedXq is not null && _state.SharedXds is not null && _state.SharedSiluXq is not null && _state.SharedSiluXds is not null;

    private static readonly (int Mode, bool Explicit) s_sharedCm1Env = VulkanQwen3MoeHybridKernels.ParseSharedCm1(Environment.GetEnvironmentVariable("DOTLLM_VK_SHARED_CM1"));

    /// <summary>
    /// #2239 P4 switch (<c>DOTLLM_VK_SHARED_CM1</c>, strict 0 / 1 / 2): the prefill shared-expert gate/up run as int8-coopmat GEMMs on Q8_1 rows
    /// (1 = two GEMMs + SwiGLU pass, 2 = one fused gate+up+SwiGLU dispatch, 0 = the F16-coopmat GEMMs of before). Unset, mode 2 applies on the qwen4exp host only
    /// (the one host it was measured on, Qwen4-35B-A3B; Qwen3.5/3.6 follow the measurement issue); an explicit 0/1/2 applies to every host. See <see cref="SharedCm1Explicit"/>.
    /// </summary>
    internal static int SharedCm1 { get; set; } = s_sharedCm1Env.Mode;

    /// <summary>True when <c>DOTLLM_VK_SHARED_CM1</c> was set to a valid mode: the mode then applies to every host, not only qwen4exp.</summary>
    internal static bool SharedCm1Explicit { get; set; } = s_sharedCm1Env.Explicit;

    /// <summary>The mode in force for a host: qwen4exp (no post-attention norm, same predicate as <c>kqHost</c> / <c>tgHost</c>) gets <see cref="SharedCm1"/>; others only when explicit.</summary>
    private static int SharedCm1For(bool qwen4Host) => qwen4Host || SharedCm1Explicit ? SharedCm1 : 0;

    /// <summary>Record-time count of shared-expert gate/up pairs that took any int8-coopmat path (fused or two GEMMs) (proof hook).</summary>
    internal long SharedCm1Dispatches { get; private set; }

    /// <summary>Record-time count of shared-expert gate/up/SwiGLU triples that took the FUSED single-dispatch path (proof hook).</summary>
    internal long SharedFusedDispatches { get; private set; }

    private bool CanSharedCm1(VulkanQwen3MoeMoeUpload.LayerBundle moeW, int seqLen, int hidden, bool qwen4Host)
    {
        var k = _kernels.SharedQ8MmqCm1 ?? _kernels.MatMulQ8MmqCm1;
        return SharedCm1For(qwen4Host) >= 1 && k is not null && moeW.SharedQuantType == QuantizationType.Q8_0 && seqLen > SmallRowMaxRows
               && _kernels.QuantizeQ8_1RowsActivations is not null && k.SupportsK(hidden)
               && _state.MoeExpandedInputXq.Size >= QuantizeQ8_1RowsKernel.PackedBytes(seqLen, hidden)
               && _state.MoeExpandedInputXds.Size >= QuantizeQ8_1RowsKernel.ScaleBytes(seqLen, hidden);
    }

    /// <summary>
    /// True when the fused gate+up+SwiGLU dispatch can run for this layer. It cannot take a LoRA delta between the projections and the SwiGLU, so an adapter
    /// that targets the shared gate or up projection anywhere (conservative: any layer) forces the unfused path, where <c>ApplyLoraVk</c> adds the deltas
    /// to the F32 gate/up outputs as before. #2258 extends the shared sites; it keys the same way on <c>Has(SharedGateProj / SharedUpProj)</c>.
    /// </summary>
    private bool CanSharedFused(VulkanQwen3MoeMoeUpload.LayerBundle moeW, int seqLen, int hidden, bool qwen4Host)
    {
        if (SharedCm1For(qwen4Host) < 2 || _kernels.SharedGateUpSwiGluCm1 is not { } fused || !CanSharedCm1(moeW, seqLen, hidden, qwen4Host)) return false;
        if (_currentLora is { } lora && (lora.Has(Qwen3MoeHybridLora.SharedGateProj) || lora.Has(Qwen3MoeHybridLora.SharedUpProj))) return false;
        return moeW.SharedGate is not null && moeW.SharedUp is not null && moeW.SharedIntermediateSize > 0;
    }

    private void OvBegin(VulkanQwen3MoeMoeUpload.LayerBundle moeW, VulkanDevice.Buffer? norm, int seqLen, int hidden, float eps)
    {
        _ovMoe = moeW; _ovNorm = norm; _ovSeqLen = seqLen; _ovHidden = hidden; _ovEps = eps;
        _ovNext = norm is null ? 1 : 0;   // qwen4exp pre-staged MoeSharedInput: no norm step
    }

    /// <summary>Records the next shared-chain step into the routed epoch that is about to close (call just before its barrier). No-op when inactive or done.</summary>
    private void OvPoint(nint cmdBuf)
    {
        if (_ovNext < 0 || _ovNext >= SharedOverlapSteps) return;
        var moeW = _ovMoe!; int seqLen = _ovSeqLen, hidden = _ovHidden, sharedI = moeW.SharedIntermediateSize;
        switch (_ovNext++)
        {
            case 0:
                _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, _ovNorm!, _state.MoeSharedInput, rowCount: seqLen, n: hidden, eps: _ovEps);
                break;
            case 1:
                _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf, _state.MoeSharedInput, _state.SharedXq!, _state.SharedXds!, n: seqLen, k: hidden);
                break;
            case 2:
                CountSmallRow(SmallRowPath.Q8Multi); CountSmallRow(SmallRowPath.Q8Multi);
                _kernels.MatMulQ8MmvqMulti!.Record(cmdBuf, moeW.SharedGate!, _state.SharedXq!, _state.SharedXds!, _state.MoeSharedGate, m: sharedI, k: hidden, n: seqLen);
                _kernels.MatMulQ8MmvqMulti.Record(cmdBuf, moeW.SharedUp!, _state.SharedXq!, _state.SharedXds!, _state.MoeSharedUp, m: sharedI, k: hidden, n: seqLen);
                break;
            case 3:
                _kernels.SwiGlu.Record(cmdBuf, _state.MoeSharedGate, _state.MoeSharedUp, _state.MoeSharedSilu, n: seqLen * sharedI);
                break;
            case 4:
                _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf, _state.MoeSharedSilu, _state.SharedSiluXq!, _state.SharedSiluXds!, n: seqLen, k: sharedI);
                break;
            case 5:
                CountSmallRow(SmallRowPath.Q8Multi);
                _kernels.MatMulQ8MmvqMulti!.Record(cmdBuf, moeW.SharedDown!, _state.SharedSiluXq!, _state.SharedSiluXds!, _state.MoeSharedSumA, m: hidden, k: sharedI, n: seqLen);
                break;
        }
    }

    /// <summary>Records any shared-chain steps the routed path did not reach (other routed variants hit fewer epochs), each in its own epoch.</summary>
    private void OvFlush(nint cmdBuf)
    {
        while (_ovNext >= 0 && _ovNext < SharedOverlapSteps)
        {
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            OvPoint(cmdBuf);
        }
    }

    /// <summary>Closes the overlapped chain after the routed weighted scatter: the gated add into <c>NormOutput</c> (one fused pass).</summary>
    private void OvFinish(nint cmdBuf)
    {
        CountMoePath(MoePath.SharedOverlap);
        _kernels.MoeSharedGateAdd!.Record(cmdBuf, output: _state.NormOutput, b: _state.MoeSharedSumA, x: _state.MoeSharedInput,
            gateWeight: _ovMoe!.SharedExpertGate!, seqLen: _ovSeqLen, hiddenSize: _ovHidden);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        _ovNext = -1; _ovMoe = null; _ovNorm = null;
    }

    /// <summary>
    /// Records the optional Qwen1.5-MoE shared-expert branch: SwiGLU MLP over
    /// the same RMSNormed hidden state, with a per-token sigmoid gate folding
    /// the output into <c>NormOutput</c> via <see cref="MoeSigmoidGatedAddF32Kernel"/>.
    /// </summary>
    private void RecordSharedExpert(
        nint cmdBuf, VulkanQwen3MoeMoeUpload.LayerBundle moeW,
        VulkanDevice.Buffer? postAttnNormWeight, int seqLen, int hidden, float eps)
    {
        int sharedI = moeW.SharedIntermediateSize;
        int sharedInterElems = seqLen * sharedI;

        // Shared input = the same RMSNormed hidden state we used for the routed
        // path. The routed scatter overwrote NormOutput so we re-derive it.
        // A null norm weight means the caller (Qwen4-Exp: the gated-residual read already produced the block input, there is no
        // post-attention norm) pre-staged the shared input in MoeSharedInput before the router ran.
        if (postAttnNormWeight is not null)
        {
            _kernels.RmsNorm.Record(cmdBuf, _state.HiddenState, postAttnNormWeight, _state.MoeSharedInput,
                rowCount: seqLen, n: hidden, eps: eps);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }
        MoeStage("shx_norm");

        // Shared expert gate/up matmuls share the input.
        bool fusedSwiGlu = false;
        bool qwen4Host = postAttnNormWeight is null;   // same host predicate as kqHost / tgHost (#2240, #2251)
        if (CanSharedFused(moeW, seqLen, hidden, qwen4Host))
        {
            // #2239 P4: gate, up and SwiGLU in ONE int8-coopmat dispatch; MoeSharedSilu is written directly (no F32 gate/up round trip, no SwiGLU pass).
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf, _state.MoeSharedInput, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, n: seqLen, k: hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            SharedCm1Dispatches++; SharedFusedDispatches++;
            _kernels.SharedGateUpSwiGluCm1!.RecordGateUpSwiGlu(cmdBuf, moeW.SharedGate!, moeW.SharedUp!, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds,
                _state.MoeSharedSilu, m: sharedI, k: hidden, n: seqLen);
            fusedSwiGlu = true;
        }
        else if (CanSharedCm1(moeW, seqLen, hidden, qwen4Host))
        {
            // #2239 P4: one Q8_1 quantise of the shared input, then gate and up as int8-coopmat GEMMs reading the packed Q8_0 weights in place,
            // concurrent (no barrier between: they read the same Xq/Xds and write different outputs).
            var cm1 = _kernels.SharedQ8MmqCm1 ?? _kernels.MatMulQ8MmqCm1!;
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            _kernels.QuantizeQ8_1RowsActivations!.Record(cmdBuf, _state.MoeSharedInput, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, n: seqLen, k: hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            SharedCm1Dispatches++;
            cm1.Record(cmdBuf, moeW.SharedGate!, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeSharedGate, m: sharedI, k: hidden, n: seqLen);
            cm1.Record(cmdBuf, moeW.SharedUp!, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, _state.MoeSharedUp, m: sharedI, k: hidden, n: seqLen);
        }
        else
        {
        RecordMatmul(cmdBuf, moeW.SharedGate!, moeW.SharedQuantType,
            _state.MoeSharedInput, _state.MoeSharedGate,
            outputDim: sharedI, inputDim: hidden, seqLen: seqLen);
        // #987: packed gate/up both quantise the same input into the shared Q8_1 scratch on the small-row path (#952 race).
        if (moeW.SharedQuantType is not (QuantizationType.F16 or QuantizationType.F32)) KernelSupport.ComputeToComputeBarrier(cmdBuf);
        RecordMatmul(cmdBuf, moeW.SharedUp!, moeW.SharedQuantType,
            _state.MoeSharedInput, _state.MoeSharedUp,
            outputDim: sharedI, inputDim: hidden, seqLen: seqLen);
        }
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (_currentLora is not null && !fusedSwiGlu)   // #2121: after the base projections, before SwiGLU
        {
            ApplyLoraVk(cmdBuf, _loraLayer, Qwen3MoeHybridLora.SharedGateProj, _state.MoeSharedInput, _state.MoeSharedGate, seqLen, hidden, sharedI);
            ApplyLoraVk(cmdBuf, _loraLayer, Qwen3MoeHybridLora.SharedUpProj, _state.MoeSharedInput, _state.MoeSharedUp, seqLen, hidden, sharedI);
        }
        MoeStage("shx_gateup");

        if (!fusedSwiGlu)
        {
            _kernels.SwiGlu.Record(cmdBuf, _state.MoeSharedGate, _state.MoeSharedUp, _state.MoeSharedSilu,
                n: sharedInterElems);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }
        MoeStage("shx_swiglu");

        RecordMatmul(cmdBuf, moeW.SharedDown!, moeW.SharedQuantType,
            _state.MoeSharedSilu, _state.MoeSharedSumA,
            outputDim: hidden, inputDim: sharedI, seqLen: seqLen);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (_currentLora is not null) ApplyLoraVk(cmdBuf, _loraLayer, Qwen3MoeHybridLora.SharedDownProj, _state.MoeSharedSilu, _state.MoeSharedSumA, seqLen, sharedI, hidden);   // before the sigmoid shared-expert gate scales the row
        MoeStage("shx_down");

        if (moeW.SharedExpertGate is not null)
        {
            // #2131: the fused gate-logit + sigmoid + add cannot take a delta; while the adapter targets the gate vector of this layer the decomposed path runs (logit GEMV, delta, sigmoid-gated add).
            bool gateVectorLora = _currentLora?.Has(LoraLayerOf(_loraLayer), Qwen3MoeHybridLora.SharedGateVectorSite) == true && _currentLora.Scale != 0f;   // #2219: a non-counting probe (the apply below is the read); zero scale keeps the fused path; honours the wrong-layer mutants like ApplyLoraVk
            if (seqLen > 1 && (hidden & 3) == 0 && !gateVectorLora && _kernels.MoeSharedGateAdd is { } fusedGate)
            {
                // Issue #693: gate logit (a 1 x hidden dot per token) + sigmoid + gated add in ONE pass. The M = 1 F32 GEMM below launched a
                // 64-workgroup grid (~0.5 ms/layer at 2048 tokens) and the scalar gated add another ~1 ms/layer.
                fusedGate.Record(cmdBuf, output: _state.NormOutput, b: _state.MoeSharedSumA, x: _state.MoeSharedInput,
                    gateWeight: moeW.SharedExpertGate, seqLen: seqLen, hiddenSize: hidden);
                KernelSupport.ComputeToComputeBarrier(cmdBuf);
                return;
            }

            // gateLogits[t] = SharedExpertGate[1, hidden] @ MoeSharedInput[t, :].
            RecordMatmul(cmdBuf, moeW.SharedExpertGate, QuantizationType.F32,
                _state.MoeSharedInput, _state.MoeSharedGateLogits,
                outputDim: 1, inputDim: hidden, seqLen: seqLen);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
            if (gateVectorLora && LoraMut != LoraMutantVk.SkipGateVectorApply)
                ApplyLoraVk(cmdBuf, _loraLayer, Qwen3MoeHybridLora.SharedGateVectorSite, _state.MoeSharedInput, _state.MoeSharedGateLogits, seqLen, hidden, 1);   // before the sigmoid
        MoeStage("shx_gatelogit");

            _kernels.MoeSigmoidGatedAdd.Record(cmdBuf,
                output: _state.NormOutput, b: _state.MoeSharedSumA, gateLogits: _state.MoeSharedGateLogits,
                seqLen: seqLen, hiddenSize: hidden);
            KernelSupport.ComputeToComputeBarrier(cmdBuf);
        }
        else
        {
            // Plain add into NormOutput via a ping-pong destination.
            _kernels.Add.Record(cmdBuf, _state.NormOutput, _state.MoeSharedSumA, _state.MoeSharedSumB,
                seqLen * hidden);
            KernelSupport.ComputeToTransferBarrier(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.MoeSharedSumB, _state.NormOutput,
                0, 0, (ulong)((long)seqLen * hidden * sizeof(float)));
            KernelSupport.TransferToComputeBarrier(cmdBuf);
        }
    }

    // ── Matmul dispatcher (mirrors VulkanNemotronHTransformerModel.RecordMatmul) ─

    /// <summary>
    /// Per-quant-type matmul dispatcher. Routes Q8_0 / Q2_K / Q3_K / Q4_K / Q5_K
    /// / Q6_K / F16 / BF16 / F32 weights through the matching kernel selected by
    /// the device storage type recorded at upload time.
    /// </summary>
    /// <summary>IQ1/IQ2/IQ3 prefill: dequantise to F16 scratch + F16 coopmat GEMM (#621). Null when disabled or unsupported.</summary>
    private IqF16PrefillMatmul? _iqF16Prefill;

    private static IqF16PrefillMatmul? CreateIqF16Prefill(VulkanDevice device, string spvDir, ModelConfig config, VulkanQwen3MoeHybridKernels kernels)
    {
        long hidden = config.HiddenSize;
        return IqF16PrefillMatmul.TryCreate(device, spvDir, kernels.MatMulF16GemmCoopmat, 4L * hidden * hidden);
    }

    /// <summary>
    /// Quantizes the single decode row <paramref name="input"/> to Q8_1 into the MoE expanded-input scratch (idle outside the routed
    /// gate/up section) so the dp4a Q8_0 MMVQ GEMV can read it; one quantize serves every Q8_0 projection that shares the input
    /// (pass <c>xqReady</c> to <see cref="RecordMatmul"/>). False when the kernels are unavailable or the row does not fit the scratch.
    /// </summary>
    private bool TryPrepareQ8Activations(nint cmdBuf, VulkanDevice.Buffer input, int k, int n = 1)
    {
        if ((_kernels.MatMulQ8Mmvq is null && _kernels.MatMulQ4_0Mmvq is null && _kernels.MatMulQ4_1Mmvq is null)
            || _kernels.QuantizeQ8_1RowsActivations is null || (k & 31) != 0) return false;
        if (QuantizeQ8_1RowsKernel.PackedBytes(n, k) > _state.MoeExpandedInputXq.Size
            || QuantizeQ8_1RowsKernel.ScaleBytes(n, k) > _state.MoeExpandedInputXds.Size) return false;
        _kernels.QuantizeQ8_1RowsActivations.Record(cmdBuf, input, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, n: n, k: k);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        return true;
    }

    /// <summary>Runtime switch for the 2..8-row multi-column GEMVs (#876); <c>DOTLLM_VK_SMALLROW_GEMV=0</c> at startup disables (A/B and diagnostics).</summary>
    internal static bool SmallRowGemvEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_SMALLROW_GEMV") != "0";

    /// <summary>
    /// <c>DOTLLM_VK_SMALLROW_WIDE=0</c> caps the multi-column GEMVs at 8 rows again (#1374: A/B and diagnostics; 9..16 rows then take the GEMM
    /// path). Pair it with <c>DOTLLM_VK_PQ2_0_MULTICOL_MAX_N=8</c> for PQ2_0 weights (<see cref="PQ2_0SmallNDispatch"/>).
    /// </summary>
    internal static bool SmallRowWideEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_SMALLROW_WIDE") != "0";

    /// <summary>Largest row count the Q4_K / Q6_K_Rows / Q8_0 / BF16 multi-column GEMVs serve here: 16 (#1374), or 8 with <see cref="SmallRowWideEnabled"/> off.</summary>
    internal static int SmallRowMaxRows => SmallRowWideEnabled ? MatMulQuantGemvMultiKernel.WideMaxColumns : MatMulQuantGemvMultiKernel.MaxColumns;

    /// <summary>
    /// qwen4exp opt-in (#885): single-token decode takes the multi-row routed-MoE MMVQs (Q4_K gate/up NR=2, Q5_1 down NR=4) - 56.7 -> 52.5 ms per 1-row
    /// forward on the real UD-Q4_K_XL file (interleaved same-process A/B). Other MoE models keep the static default (not measured there).
    /// </summary>
    internal bool Q4DecodeMr { get; set; }
    private int EffMoeMrMinRows => MoeMrMinRows > 0 && Q4DecodeMr ? 1 : MoeMrMinRows;

    /// <summary>Smallest token count that takes the multi-row routed-MoE MMVQ variants (#876); 0 = never (A/B). Default 2 leaves single-token decode on the proven kernels (DOTLLM_VK_MOE_MR_MIN_ROWS=1 opts decode in: -9% 1-row forward on the real qwen4exp file).</summary>
    internal static int MoeMrMinRows { get; set; } =
        int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_VK_MOE_MR_MIN_ROWS"), out int mrMin) && mrMin >= 0 ? mrMin : 2;

    /// <summary>True for 2..8-row forwards that have the Q8_0 multi-column MMVQ GEMV (#876).</summary>
    private bool SmallRowQ8(int seqLen)
        => SmallRowGemvEnabled && seqLen >= 2 && MatMulQ8_0MmvqMultiKernel.Accepts(seqLen, 32) && _kernels.MatMulQ8MmvqMulti is not null
           && _kernels.QuantizeQ8_1RowsActivations is not null;

    /// <summary>The device-resident weights (test hook: on-device quant types per projection).</summary>
    internal VulkanQwen3MoeHybridWeights Weights => _weights;

    /// <summary>#921: projections that ran on the packed legacy-quant arms (Q4_0 / Q4_1 / Q5_0 / Q5_1); test / proof hook.</summary>
    internal long LegacyQuantDispatchCount { get; private set; }

    /// <summary>#921: legacy-quant decode GEMVs that took the dp4a MMVQ (Q8_1 activations) rather than the F32-in GEMV; test / proof hook.</summary>
    internal long LegacyQuantMmvqDispatchCount { get; private set; }

    /// <summary>#2239 P9: <c>DOTLLM_VK_ATTN_PROJ_OVERLAP=0</c> at startup (or the property at run time, for in-process A/B) issues K / V / indexer projections after the q projection's barrier again.</summary>
    internal static bool AttnProjOverlap { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_ATTN_PROJ_OVERLAP") != "0";

    /// <summary>True for quant types whose prefill GEMM goes through a shared dequant scratch (the IQ-to-F16 path), so two of them cannot run unsynchronised.</summary>
    private static bool IsScratchQuant(QuantizationType qt) => qt is QuantizationType.IQ2_XXS or QuantizationType.IQ2_XS or QuantizationType.IQ2_S or QuantizationType.IQ3_XXS or QuantizationType.IQ3_S or QuantizationType.IQ1_S or QuantizationType.IQ4_NL or QuantizationType.IQ4_XS;

    /// <summary>
    /// #2465 (T2): runtime switch for the dp4a MMQ on the dense prefill projections (Q8_1 activation rows, weights read packed in place), read per call
    /// so one process can A/B it (<c>set VulkanQwen3MoeHybridTransformerModel.DenseMmqPrefillEnabled 0</c>). It only ever replaces the tiled F32 GEMM,
    /// i.e. where no cooperative-matrix GEMM exists for the projection; a device with coopmat keeps its coopmat path unchanged.
    /// <c>DOTLLM_VK_HYBRID_PREFILL_MMQ=0</c> is the load-time form (the MMQ kernels are not created).
    /// </summary>
    internal static bool DenseMmqPrefillEnabled { get; set; } = true;

    /// <summary>#2465: dense prefill projections recorded on the dp4a MMQ (test / proof hook).</summary>
    internal long DenseMmqPrefillDispatches { get; private set; }

    /// <summary>#2465: dense prefill projections (Q8_0 / K-quants / IQ4_XS) that fell to the tiled F32 GEMM with no coopmat GEMM and no usable MMQ (test / proof hook).</summary>
    internal long DenseScalarPrefillDispatches { get; private set; }

    /// <summary>#2465: of <see cref="DenseScalarPrefillDispatches"/>, those that had an MMQ kernel but the Q8_1 rows scratch was too small for the rows.</summary>
    internal long DenseMmqPrefillScratchDeclines { get; private set; }

    /// <summary>Test seam (#2465): deliberate wrong dense-MMQ dispatches the regression test must catch. <see cref="DenseMmqMutantKind.None"/> in production.</summary>
    internal enum DenseMmqMutantKind { None, SkipQuantize, ShortK, RowsShort }

    /// <summary>Test seam (#2465): the active <see cref="DenseMmqMutantKind"/>.</summary>
    internal static DenseMmqMutantKind DenseMmqMutant { get; set; }

    /// <summary>
    /// #2465 (T2): records a dense prefill projection on the dp4a MMQ (the HybridDense host's #1149 path): quantize the activation rows to Q8_1 into the
    /// shared rows scratch, then the integer-dot GEMM on the packed weights. Called only where the caller would otherwise take the tiled F32 GEMM, so a
    /// coopmat device is unchanged. False (nothing recorded) when switched off, when there is no MMQ for the format or the input width is not a whole number
    /// of its blocks, or when the scratch cannot hold the rows; the caller then records the tiled GEMM.
    /// </summary>
    private bool TryRecordDenseMmqPrefill(nint cmdBuf, VulkanDevice.Buffer weights, QuantizationType qt, VulkanDevice.Buffer input,
        VulkanDevice.Buffer output, int outputDim, int inputDim, int seqLen)
    {
        int align = _kernels.MmqPrefillAlignment(qt);
        if (!DenseMmqPrefillEnabled || seqLen <= 1 || _kernels.QuantizeQ8_1RowsMmq is not { } quantize || align == 0 || (inputDim % align) != 0)
        {
            if (seqLen > 1) DenseScalarPrefillDispatches++;
            return false;
        }
        if (QuantizeQ8_1RowsKernel.PackedBytes(seqLen, inputDim) > _state.MoeExpandedInputXq.Size
            || QuantizeQ8_1RowsKernel.ScaleBytes(seqLen, inputDim) > _state.MoeExpandedInputXds.Size)
        {
            DenseScalarPrefillDispatches++; DenseMmqPrefillScratchDeclines++;
            return false;
        }
        var mut = DenseMmqMutant;
        // The rows scratch is shared (routed experts, shared expert, small-row GEMVs, the next projection): order this quantize after anything still
        // reading it (q / k / v are recorded back to back, #2239 P9) and the GEMM after the quantize. Always re-quantized: at > 16 rows no caller's
        // xqReady holds these rows (those are the 1-row and 2..8-row paths).
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        if (mut != DenseMmqMutantKind.SkipQuantize)
            quantize.Record(cmdBuf, input, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, seqLen, inputDim);
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        _kernels.RecordMmqPrefill(cmdBuf, qt, weights, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, output, m: outputDim,
            k: mut == DenseMmqMutantKind.ShortK ? Math.Max(align, inputDim - align) : inputDim,
            n: mut == DenseMmqMutantKind.RowsShort ? seqLen - 1 : seqLen);
        DenseMmqPrefillDispatches++;
        return true;
    }

    private void RecordMatmul(
        nint cmdBuf,
        VulkanDevice.Buffer weights, QuantizationType weightQt,
        VulkanDevice.Buffer input, VulkanDevice.Buffer output,
        int outputDim, int inputDim, int seqLen, bool xqReady = false)
    {
        // IQ1/IQ2/IQ3 prefill: dequant to F16 scratch + coopmat GEMM instead of the scalar tiled GEMM (#621).
        if (seqLen > 1 && _iqF16Prefill is not null
            && _iqF16Prefill.TryRecord(cmdBuf, weightQt, weights, input, output, outputDim, inputDim, seqLen))
            return;

        switch (weightQt)
        {
            case QuantizationType.Q8_0:
                if (seqLen == 1 && _kernels.MatMulQ8Mmvq is not null && (xqReady || TryPrepareQ8Activations(cmdBuf, input, inputDim)))
                    _kernels.MatMulQ8Mmvq.Record(cmdBuf, weights, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, output, m: outputDim, k: inputDim);
                else if (seqLen == 1)
                    _kernels.MatMulQ8.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (SmallRowQ8(seqLen) && (inputDim & 31) == 0 && SmallRowQ8Prepare(cmdBuf, input, inputDim, seqLen, xqReady))
                {
                    CountSmallRow(SmallRowPath.Q8Multi);
                    _kernels.MatMulQ8MmvqMulti!.Record(cmdBuf, weights, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, output,
                        m: outputDim, k: inputDim, n: seqLen);
                }   // #876: 2..8 rows read the weights once instead of the 128x128 coopmat GEMM
                else if (SmallRowGemvEnabled && seqLen <= SmallRowMaxRows && _kernels.MatMulQ8Multi is not null && MatMulQ8_0GemvMultiKernel.AcceptsWide(seqLen, inputDim))
                {
                    CountSmallRow(SmallRowPath.Q8Multi);
                    _kernels.MatMulQ8Multi.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);   // #1374: 9..16 rows, F32 activations (the MMVQ multi stops at 8)
                }
                else if (_kernels.MatMulQ8GemmCoopmat is not null)
                    _kernels.MatMulQ8GemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else if (!TryRecordDenseMmqPrefill(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen))
                    _kernels.MatMulQ8Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q4_0:
                // Keep packed weights on devices without wave64 cooperative matrices.
                LegacyQuantDispatchCount++;
                if (seqLen == 1 && _kernels.MatMulQ4_0Mmvq is not null && (xqReady || TryPrepareQ8Activations(cmdBuf, input, inputDim)))
                {
                    LegacyQuantMmvqDispatchCount++;
                    _kernels.MatMulQ4_0Mmvq.Record(cmdBuf, weights, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, output, m: outputDim, k: inputDim);
                }
                else if (seqLen == 1 && _kernels.MatMulQ4_0Gemv is not null)
                    _kernels.MatMulQ4_0Gemv.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);   // #921: no dp4a -> F32-in GEMV
                else if (_kernels.MatMulQ4_0GemmCoopmat is not null)
                    _kernels.MatMulQ4_0GemmCoopmat
                        .Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    (_kernels.MatMulQ4_0Gemm ?? throw new InvalidOperationException("Native Q4_0 projection without a Q4_0 GEMM kernel."))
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
                // #921: kept packed by VulkanQwen3MoeHybridWeights.KeepQ4_1 (20-byte blocks, value d * nibble + m). Decode on the dp4a MMVQ
                // against the shared Q8_1 row, else the F32-in GEMV; prefill on the 128x128x4 coopmat GEMM, else the tiled F32 GEMM.
                if (_kernels.MatMulQ4_1Gemv is null || _kernels.MatMulQ4_1Gemm is null)
                    throw new InvalidOperationException("Q4_1 weights are device-resident but the Q4_1 kernels were not created.");
                LegacyQuantDispatchCount++;
                if (seqLen == 1 && _kernels.MatMulQ4_1Mmvq is not null && (xqReady || TryPrepareQ8Activations(cmdBuf, input, inputDim)))
                {
                    LegacyQuantMmvqDispatchCount++;
                    _kernels.MatMulQ4_1Mmvq.Record(cmdBuf, weights, _state.MoeExpandedInputXq, _state.MoeExpandedInputXds, output, m: outputDim, k: inputDim);
                }
                else if (seqLen == 1)
                    _kernels.MatMulQ4_1Gemv.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulQ4_1GemmCoopmat is not null)
                    _kernels.MatMulQ4_1GemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulQ4_1Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q5_0:
                // #921: kept packed by VulkanQwen3MoeHybridWeights.KeepQ5_0 (22-byte blocks). F32-in GEMV at decode; the coopmat GEMM at
                // prefill where the device has it (the tiled F32 GEMM is 4-33x slower even at p=16, #592), else that tiled GEMM.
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
                // #921: kept packed by VulkanQwen3MoeHybridWeights.KeepQ5_1 (24-byte blocks, value d * q + m). The #1600 F32-in pair; the
                // dp4a MMVQ / int8-coopmat MMQ of #1613 land on the dense host first and can be wired here once both are on dev.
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
                else if (!TryRecordDenseMmqPrefill(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen))
                    _kernels.MatMulQ2KGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q3_K:
                if (seqLen == 1)
                    _kernels.MatMulQ3K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (_kernels.MatMulQ3KGemmCoopmat is not null && (inputDim % 256) == 0)
                    _kernels.MatMulQ3KGemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else if (!TryRecordDenseMmqPrefill(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen))
                    _kernels.MatMulQ3KGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q4_K:
                if (seqLen == 1 && _q4kDecode is { } q4kRows)
                    q4kRows.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: 1);   // #1220: same kernel as the verify rows
                else if (seqLen == 1)
                    _kernels.MatMulQ4K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (SmallRowGemvEnabled && seqLen <= SmallRowMaxRows && _kernels.MatMulQ4KMulti is { } multiQ4K && multiQ4K.AcceptsColumns(seqLen, inputDim))
                { CountSmallRow(SmallRowPath.QuantMulti); multiQ4K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen); }   // #902; 9..16 rows: #1374
                else if (_kernels.MatMulQ4KGemmCoopmat is not null && (inputDim % 256) == 0)
                    _kernels.MatMulQ4KGemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else if (!TryRecordDenseMmqPrefill(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen))
                    _kernels.MatMulQ4KGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q5_K:
                if (seqLen == 1)
                    _kernels.MatMulQ5K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (SmallRowGemvEnabled && seqLen <= SmallRowMaxRows && _kernels.MatMulQ5KMulti is { } multiQ5K && multiQ5K.AcceptsColumns(seqLen, inputDim))
                { CountSmallRow(SmallRowPath.QuantMulti); multiQ5K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen); }   // #902
                else if (_kernels.MatMulQ5KGemmCoopmat is not null && (inputDim % 256) == 0)
                    _kernels.MatMulQ5KGemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else if (!TryRecordDenseMmqPrefill(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen))
                    _kernels.MatMulQ5KGemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.Q6_K:
                if (seqLen == 1)
                    _kernels.MatMulQ6K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (SmallRowGemvEnabled && seqLen <= SmallRowMaxRows && (seqLen <= MatMulQuantGemvMultiKernel.MaxColumns || _kernels.MatMulQ6KRows is null) && _kernels.MatMulQ6KMulti is { } multiQ6K && multiQ6K.AcceptsColumns(seqLen, inputDim))
                { CountSmallRow(SmallRowPath.QuantMulti); multiQ6K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen); }   // #902
                else if (SmallRowGemvEnabled && seqLen <= SmallRowMaxRows && _kernels.MatMulQ6KRows is { } rowsQ6K && rowsQ6K.AcceptsColumns(seqLen, inputDim))
                { CountSmallRow(SmallRowPath.QuantMulti); rowsQ6K.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen); }   // #1374: 9..16 rows (the deterministic NR-parameterised kernel)
                else if (_kernels.MatMulQ6KGemmCoopmat is not null && (inputDim % 256) == 0)
                    _kernels.MatMulQ6KGemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else if (!TryRecordDenseMmqPrefill(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen))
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
                else if (SmallRowGemvEnabled && seqLen <= SmallRowMaxRows && _kernels.MatMulIq4XsMulti is { } multiIq4Xs && multiIq4Xs.AcceptsColumns(seqLen, inputDim))
                { CountSmallRow(SmallRowPath.QuantMulti); multiIq4Xs.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen); }   // #902
                else if (_kernels.MatMulIq4XsGemmCoopmat is not null && (inputDim % 256) == 0)
                    _kernels.MatMulIq4XsGemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else if (!TryRecordDenseMmqPrefill(cmdBuf, weights, weightQt, input, output, outputDim, inputDim, seqLen))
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
                else if (SmallRowGemvEnabled && seqLen <= SmallRowMaxRows && _kernels.MatMulIq3SMulti is { } multiIq3S && multiIq3S.AcceptsColumns(seqLen, inputDim))
                { CountSmallRow(SmallRowPath.QuantMulti); multiIq3S.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen, codebook: _kernels.MatMulIq3S.GridBuffer); }   // #902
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
                // Shares VulkanQwen3MoeHybridWeights.KeepPQ2_0 with the dense hybrid model, so the
                // dispatch has to match: a weights-side keep-packed arm with no matching kernel arm
                // here would reach the default and throw.
                // #446/#470: the kernel choice is PQ2_0SmallNDispatch's, not a bare
                // seqLen == 1 test -- 2-8 token verify batches go to the multi-column GEMV,
                // which reads the weights once for all of them; the 128x128 GEMM tile costs
                // 4-6 single-token GEMVs even at n = 2.
                PQ2_0SmallNDispatch.Record(cmdBuf, _kernels.MatMulPQ2_0, _kernels.MatMulPQ2_0Gemm,
                    weights, input, output, m: outputDim, k: inputDim, n: seqLen, hostMaxColumns: PQ2_0SmallNDispatch.UnvalidatedHostMaxColumns, smallRowGemv: SmallRowGemvEnabled);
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
                        CountSmallRow(SmallRowPath.Ptq1Multi);
                        _kernels.MatMulPTQ1_0Multi.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                        break;
                    default:
                        _kernels.MatMulPTQ1_0Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                        break;
                }
                break;
            case QuantizationType.F16:
                if (seqLen == 1)
                    _kernels.MatMulF16.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (SmallRowGemvEnabled && _kernels.MatMulF16Multi is { } f16Multi && MatMulF16GemvMultiKernel.Accepts(seqLen, inputDim))
                { CountSmallRow(SmallRowPath.F16Multi); f16Multi.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen); }   // #876
                else if (_kernels.MatMulF16GemmCoopmat is not null)
                    _kernels.MatMulF16GemmCoopmat.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                else
                    _kernels.MatMulF16Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            case QuantizationType.BF16:
                if (seqLen == 1)
                    _kernels.MatMulBf16.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim);
                else if (SmallRowGemvEnabled && seqLen <= (SmallRowWideEnabled ? MatMulBf16GemvMultiF32Kernel.WideMaxColumns : MatMulBf16GemvMultiF32Kernel.MaxColumns) && _kernels.MatMulBf16Multi is { } bf16Multi)
                    bf16Multi.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);   // #706: thin BF16 projections at 2..8 rows
                else
                    _kernels.MatMulBf16Gemm.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen);
                break;
            default:
                if (SmallRowGemvEnabled && weightQt == QuantizationType.F32 && _kernels.MatMulF32Multi is { } f32Multi && MatMulF32GemvMultiKernel.Accepts(seqLen, inputDim))
                { CountSmallRow(SmallRowPath.F32Multi); f32Multi.Record(cmdBuf, weights, input, output, m: outputDim, k: inputDim, n: seqLen); }   // #876
                else
                    _kernels.MatMul.Record(cmdBuf, weights, input, output, outputDim, inputDim, seqLen);
                break;
        }
    }

    /// <summary>
    /// #2239: Q8_0 GDN alpha / beta GEMVs (1..8 rows) reuse the Q8_1 activation quantised for the qkv / gate GEMVs. On by default;
    /// <c>DOTLLM_VK_GDN_AB_SHAREQ=0</c> restores the per-GEMV quantise.
    /// </summary>
    internal static bool GdnAlphaBetaShareQuant { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_VK_GDN_AB_SHAREQ") != "0";

    /// <summary>GDN layers whose alpha / beta GEMVs read the shared Q8_1 row (#2239); test evidence that the path ran.</summary>
    internal long GdnAlphaBetaSharedQuantReads { get; private set; }

    /// <summary>
    /// Quantizes the <paramref name="n"/> activation rows for the multi-column Q8_0 GEMV. The shared scratch may still be read by the
    /// previous matmul, so a barrier precedes the quantize unless the caller already quantized this input (<paramref name="xqReady"/>).
    /// </summary>
    private bool SmallRowQ8Prepare(nint cmdBuf, VulkanDevice.Buffer input, int k, int n, bool xqReady)
    {
        if (xqReady) return true;
        if (QuantizeQ8_1RowsKernel.PackedBytes(n, k) > _state.MoeExpandedInputXq.Size
            || QuantizeQ8_1RowsKernel.ScaleBytes(n, k) > _state.MoeExpandedInputXds.Size) return false;
        KernelSupport.ComputeToComputeBarrier(cmdBuf);
        return TryPrepareQ8Activations(cmdBuf, input, k, n);
    }


    // ── Router (ffn_gate_inp) matmul, #2239 / #1107 rule 1 ────────────────────

    /// <summary>
    /// The router GEMV/GEMM: reads <see cref="VulkanQwen3MoeMoeUpload.LayerBundle.Gate"/> in its stored type (Q8_0 by default; F32 accumulation in every kernel).
    /// With <c>RouterSelect == 5</c> (diagnostic) a Q8_0 router reads the F32 activations instead of the Q8_1 row. With <see cref="RouterShadow"/> set it also computes
    /// the candidate router's logits from the SAME input and captures both, so selection identity is measured without propagated drift.
    /// </summary>
    private void RecordRouterMatmul(nint cmdBuf, VulkanQwen3MoeMoeUpload.LayerBundle moeW, int numE, int hidden, int seqLen, bool xqReady = false)
    {
        if (moeW.GateQuantType == QuantizationType.Q8_0 && VulkanQwen3MoeMoeUpload.LayerBundle.RouterSelect != 2)
            RecordRouterQ8F32(cmdBuf, moeW.Gate, _state.MoeRouterLogits, numE, hidden, seqLen);   // the default: F32 activations at EVERY row count (one contract across rows and devices)
        else
            RecordMatmul(cmdBuf, moeW.Gate, moeW.GateQuantType, _state.NormOutput, _state.MoeRouterLogits, outputDim: numE, inputDim: hidden, seqLen: seqLen, xqReady: xqReady);
        if (RouterCapture && RouterShadow == 0 && seqLen <= RsMaxRows && _rsSlot < RsMaxSlots)
        {
            // Default-path capture (no side-by-side copies needed): the router input row(s) and the logits the MAIN router produced, per layer.
            _rsCap ??= _device.AllocateDeviceLocal((long)RsMaxSlots * 2 * RsMaxRows * numE * sizeof(float));
            _rsIn ??= _device.AllocateDeviceLocal((long)RsMaxSlots * RsMaxRows * hidden * sizeof(float));
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _state.MoeRouterLogits, _rsCap, 0, (ulong)((long)_rsSlot * 2 * RsMaxRows * numE * sizeof(float)), (ulong)((long)seqLen * numE * sizeof(float)));
            RecordCopyBufferRange(cmdBuf, _state.NormOutput, _rsIn, 0, (ulong)((long)_rsSlot * RsMaxRows * hidden * sizeof(float)), (ulong)((long)seqLen * hidden * sizeof(float)));
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            _rsSlot++; _rsRows = seqLen; _rsE = numE; _rsH = hidden;
        }
        if (RouterShadow != 0 && moeW.GateAlt is { } alt && alt.TryGetValue(RouterShadow == 5 ? 2 : RouterShadow, out var shadowBuf) && seqLen <= RsMaxRows)
        {
            var qt = RouterShadow switch { 1 => QuantizationType.F32, 2 or 5 => QuantizationType.Q8_0, 3 => QuantizationType.F16, _ => QuantizationType.BF16 };
            _rsLogits ??= _device.AllocateDeviceLocal((long)RsMaxRows * numE * sizeof(float));
            _rsCap ??= _device.AllocateDeviceLocal((long)RsMaxSlots * 2 * RsMaxRows * numE * sizeof(float));
            if (_rsSlot >= RsMaxSlots) return;
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            long span = (long)seqLen * numE * sizeof(float), slotBase = (long)_rsSlot * 2 * RsMaxRows * numE * sizeof(float);
            RecordCopyBufferRange(cmdBuf, _state.MoeRouterLogits, _rsCap, 0, (ulong)slotBase, (ulong)span);
            if (RouterShadow == 5) RecordRouterQ8F32(cmdBuf, shadowBuf, _rsLogits, numE, hidden, seqLen);
            else RecordMatmul(cmdBuf, shadowBuf, qt, _state.NormOutput, _rsLogits, outputDim: numE, inputDim: hidden, seqLen: seqLen, xqReady: false);
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            RecordCopyBufferRange(cmdBuf, _rsLogits, _rsCap, 0, (ulong)(slotBase + (long)RsMaxRows * numE * sizeof(float)), (ulong)span);
            KernelSupport.ComputeTransferFullBarrier(cmdBuf);
            _rsSlot++; _rsRows = seqLen; _rsE = numE;
        }
    }

    /// <summary>
    /// Q8_0 router GEMV/GEMM with F32 activations at every row count (#2239): 1 row = the F32-in GEMV, 2..16 rows = the multi-row F32-in GEMV, above that the tiled F32-in GEMM
    /// (never the coopmat GEMM, which stages F16 activations). Weights are read in place; accumulation is F32. This is the contract CUDA and the CPU follow too, so one token
    /// gets the same router arithmetic whatever the batch shape (a draft step, a verify batch and a one-shot prefill agree).
    /// </summary>
    private void RecordRouterQ8F32(nint cmdBuf, VulkanDevice.Buffer weights, VulkanDevice.Buffer output, int numE, int hidden, int seqLen)
    {
        if (seqLen == 1)
            _kernels.MatMulQ8.Record(cmdBuf, weights, _state.NormOutput, output, m: numE, k: hidden);
        else if (SmallRowGemvEnabled && seqLen <= SmallRowMaxRows && _kernels.MatMulQ8Multi is not null && MatMulQ8_0GemvMultiKernel.AcceptsWide(seqLen, hidden))
            _kernels.MatMulQ8Multi.Record(cmdBuf, weights, _state.NormOutput, output, m: numE, k: hidden, n: seqLen);
        else
            _kernels.MatMulQ8Gemm.Record(cmdBuf, weights, _state.NormOutput, output, m: numE, k: hidden, n: seqLen);
    }

    /// <summary>Diagnostic (probe/tests only): selector code of a candidate router to run beside the main one on identical inputs; 0 = off (2 = Q8_0 read with Q8_1 activations, 5 = Q8_0 with F32 activations = the DOTLLM_MOE_ROUTER=q8_0 path). Needs <c>DOTLLM_VK_MOE_ROUTER_ALL=1</c>.</summary>
    internal static int RouterShadow { get; set; }
    /// <summary>Diagnostic (tests only): capture the router input and the MAIN router's logits at every router site of the next forwards (see <see cref="RouterCaptureTake"/>); works on the default Q8_0 path.</summary>
    internal static bool RouterCapture { get; set; }
    private VulkanDevice.Buffer? _rsIn;
    private int _rsH;
    /// <summary>The captured router inputs <c>[slot][row][hidden]</c> and logits <c>[slot][row][expert]</c> of the last forward (after <see cref="RouterShadowReset"/>).</summary>
    internal (float[] Input, float[] Logits, int Slots, int Rows, int Experts, int Hidden) RouterCaptureTake()
    {
        if (_rsCap is null || _rsIn is null || _rsSlot == 0) return (Array.Empty<float>(), Array.Empty<float>(), 0, 0, 0, 0);
        var cap = new float[(long)RsMaxSlots * 2 * RsMaxRows * _rsE]; _device.Download(_rsCap, cap);
        var inp = new float[(long)RsMaxSlots * RsMaxRows * _rsH]; _device.Download(_rsIn, inp);
        long perL = (long)RsMaxRows * _rsE, nL = (long)_rsRows * _rsE, perI = (long)RsMaxRows * _rsH, nI = (long)_rsRows * _rsH;
        var lg = new float[_rsSlot * nL]; var ip = new float[_rsSlot * nI];
        for (int s = 0; s < _rsSlot; s++) { Array.Copy(cap, s * 2 * perL, lg, s * nL, nL); Array.Copy(inp, s * perI, ip, s * nI, nI); }
        return (ip, lg, _rsSlot, _rsRows, _rsE, _rsH);
    }
    private const int RsMaxRows = 64, RsMaxSlots = 48;
    private VulkanDevice.Buffer? _rsLogits, _rsCap;
    private int _rsSlot, _rsRows, _rsE;
    /// <summary>Starts a shadow capture: the next forward's router sites fill slots 0.. in layer order.</summary>
    internal void RouterShadowReset() => _rsSlot = 0;
    /// <summary>The captured (main, shadow) router logits of the last forward: <c>[slot][row][expert]</c>; empty when nothing was captured.</summary>
    internal (float[] Main, float[] Shadow, int Slots, int Rows, int Experts) RouterShadowTake()
    {
        if (_rsCap is null || _rsSlot == 0) return (Array.Empty<float>(), Array.Empty<float>(), 0, 0, 0);
        var all = new float[(long)RsMaxSlots * 2 * RsMaxRows * _rsE];
        _device.Download(_rsCap, all);
        long per = (long)RsMaxRows * _rsE, n = (long)_rsRows * _rsE;
        var m = new float[_rsSlot * n]; var sh = new float[_rsSlot * n];
        for (int s = 0; s < _rsSlot; s++)
        {
            Array.Copy(all, s * 2 * per, m, s * n, n);
            Array.Copy(all, s * 2 * per + per, sh, s * n, n);
        }
        return (m, sh, _rsSlot, _rsRows, _rsE);
    }

    // ── Plumbing ─────────────────────────────────────────────────────────────

    private static void RecordCopyBufferRange(
        nint cmdBuf, VulkanDevice.Buffer src, VulkanDevice.Buffer dst,
        ulong srcOffset, ulong dstOffset, ulong size)
    {
        var region = new VkBufferCopy { srcOffset = srcOffset, dstOffset = dstOffset, size = size };
        VulkanApi.vkCmdCopyBuffer(cmdBuf, src.Handle, dst.Handle, 1, region);
    }

    private static void CopyTokenRow(
        nint cmdBuf, VulkanDevice.Buffer src, VulkanDevice.Buffer dst,
        int t, int rowElems)
    {
        long rowBytes = (long)rowElems * sizeof(float);
        var region = new VkBufferCopy
        {
            srcOffset = (ulong)((long)t * rowBytes),
            dstOffset = 0,
            size = (ulong)rowBytes,
        };
        VulkanApi.vkCmdCopyBuffer(cmdBuf, src.Handle, dst.Handle, 1, region);
    }

    private unsafe void RecordEmbeddingGather(nint cmdBuf, ReadOnlySpan<int> tokenIds)
    {
        int hiddenSize = Config.HiddenSize;
        long rowBytes = (long)hiddenSize * sizeof(float);
        var rows = _weights.TokenEmbeddingRows;
        for (int t = 0; t < tokenIds.Length; t++)
        {
            int id = tokenIds[t];
            if ((uint)id >= (uint)Config.VocabSize)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token id {id} is out of range");
            rows.RecordRowCopy(cmdBuf, id, _state.HiddenState, (long)t * rowBytes);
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
        _rsLogits?.Dispose(); _rsCap?.Dispose(); _rsIn?.Dispose();
        _gumbelHostDrawer?.Dispose();
        _tapState?.Dispose();
        Interlocked.Exchange(ref _tapSpareClone, null)?.Dispose();
        CloseCheckpoints();
        DisposeMtp();
        _submit.Dispose();
        DisposeLora();
        // Resident MoE bundles outlive single forwards in the default mode;
        // free them here before kernels and the device go away.
        for (int i = 0; i < _residentMoeBundles.Length; i++)
        {
            _residentMoeBundles[i]?.Dispose();
            _residentMoeBundles[i] = null;
        }
        FreeEdge0Scratch();
        _edge0Kernels?.Dispose();
        _mtpPlanar?.Dispose();
        _draftRows?.Dispose();
        _moeUnitScale?.Dispose();
        _q4RouteCapture?.Dispose();
        _state.Dispose();
        _weights.Dispose();
        _gdnCache.Dispose();
        _iqF16Prefill?.Dispose();
        DisposeCloverPreview();
        _kernels.Dispose();
        // Disposing the CPU model frees its NormWeight / DequantizeF32 native
        // allocations and detaches it from the GgufFile. The GgufFile itself
        // is owned by the caller (BuildFromGguf parameter) so we don't dispose
        // it here.
        _cpuModel?.Dispose();
        if (_ownsDevice) _device.Dispose();
    }
}
