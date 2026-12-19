using System.Runtime.CompilerServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;

namespace DotLLM.Cuda;

/// <summary>
/// Hybrid Vulkan+CUDA transformer model: first N layers run on the Vulkan iGPU
/// (any vendor, FP32 activations), remaining layers run on the CUDA eGPU
/// (FP16 activations, cuBLAS GEMM/GEMV). The hidden-state boundary transfer
/// (Vulkan → host FP32 → CUDA FP16) is a synchronous H2D copy.
/// </summary>
/// <remarks>
/// <para>
/// Intended deployment scenario: AMD/Intel iGPU (Arc, RDNA) runs the first N
/// transformer layers via Vulkan; an NVIDIA dGPU runs the remaining layers plus
/// the final RMSNorm and LM head via CUDA. The VRAM split lets the iGPU's
/// shared system memory absorb early layers while the eGPU handles the
/// numerically-intensive second half.
/// </para>
/// <para>
/// SYNC WARNING: The CUDA layer loop (Phase 3) replicates logic from
/// <c>CudaTransformerModel.Forward</c> and the Phase 1 embedding + Vulkan
/// layer loop replicates logic from <c>VulkanTransformerModel.Forward</c>.
/// Bug fixes to attention, FFN, or norm logic may need to be applied in all
/// three locations.
/// </para>
/// <para>
/// M1 scope: standard GQA (no MLA / MoE / graph-capture / profiling). Those
/// paths are follow-up work once the basic layer-split machinery is validated.
/// </para>
/// </remarks>
public sealed unsafe class HybridVulkanCudaTransformerModel : IModel
{
    // #1848 / #1834: WDDM sysmem-fallback detector for this CUDA host. Created with the model object (baseline: this process's shared usage then,
    // so later growth past dedicated VRAM warns); polls in the background, never on the inference thread. No-op off Windows.
    private readonly GpuSpillMonitor _spillMonitor = new(() => "HybridVulkanCudaTransformerModel");

    /// <summary>Whether the WDDM spill monitor is attached (tests; #1848).</summary>
    internal bool HasSpillMonitor => _spillMonitor is not null;

    // ── Vulkan resources (Phase 1) ──
    private readonly VulkanTransformerModel _vulkanModel;
    private readonly int _numVulkanLayers;

    // ── CUDA resources (Phase 3) ──
    private readonly CudaWeights _cudaWeights;
    private readonly CudaForwardState _cudaState;
    private readonly CudaStream _stream;
    private readonly CudaCublasHandle _cublas;
    private readonly CudaContext _context;
    private readonly CudaKernels _kernels;
    private readonly int _cudaDeviceId;
    private readonly float _ropeTheta;
    private readonly int _ropeDim;
    private readonly int _ropeType;

    // Persistent device FP32 staging buffer for the Vulkan→CUDA boundary upload.
    // Grown on demand (power-of-2) and reused across forwards to avoid a per-call
    // cuMemAlloc/cuMemFree on the hot path. Required by the pipelined path: the
    // synchronous H2D fills it before each EnqueueCudaPhase returns, so a single
    // buffer is safe (CUDA(i-1) is synced before CUDA(i) reuses it).
    private nint _tempF32Device;
    private long _tempF32Capacity; // in bytes

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _cudaState.AllocatedBytes;

    /// <summary>Number of transformer layers running on the Vulkan device.</summary>
    public int NumVulkanLayers => _numVulkanLayers;

    private HybridVulkanCudaTransformerModel(
        ModelConfig config,
        VulkanTransformerModel vulkanModel, int numVulkanLayers,
        CudaWeights cudaWeights, CudaForwardState cudaState,
        CudaStream stream, CudaCublasHandle cublas, CudaContext context,
        CudaKernels kernels, int cudaDeviceId,
        float ropeTheta, int ropeDim, int ropeType)
    {
        Config = config;
        _vulkanModel = vulkanModel;
        _numVulkanLayers = numVulkanLayers;
        _cudaWeights = cudaWeights;
        _cudaState = cudaState;
        _stream = stream;
        _cublas = cublas;
        _context = context;
        _kernels = kernels;
        _cudaDeviceId = cudaDeviceId;
        _ropeTheta = ropeTheta;
        _ropeDim = ropeDim;
        _ropeType = ropeType;
        _lora.DoraTables = CudaModelSiteLora.TablesFromWeights(cudaWeights, null);   // #2333: the CUDA half's LM-head norms (g) come from its device head table
    }

    /// <summary>
    /// Loads a hybrid Vulkan+CUDA transformer model from an opened GGUF file.
    /// The Vulkan device is selected by the standard env-var rules
    /// (e.g. <c>DOTLLM_VULKAN_DEVICE_VENDOR</c>).
    /// </summary>
    /// <param name="gguf">Opened GGUF file (must remain alive for model lifetime).</param>
    /// <param name="config">Model configuration extracted from GGUF metadata.</param>
    /// <param name="numVulkanLayers">
    /// Number of layers to run on the Vulkan iGPU (1 ≤ N &lt; config.NumLayers).
    /// </param>
    /// <param name="cudaDeviceId">CUDA GPU device ordinal (0-based).</param>
    /// <param name="spvDir">
    /// SPIR-V shader directory for the Vulkan model. Null auto-detects from
    /// <c>AppContext.BaseDirectory/spv/</c>.
    /// </param>
    /// <param name="ptxDir">
    /// PTX kernel directory for the CUDA model. Null auto-detects from
    /// <c>AppContext.BaseDirectory/ptx/</c>.
    /// </param>
    public static HybridVulkanCudaTransformerModel LoadFromGguf(
        GgufFile gguf, ModelConfig config, int numVulkanLayers,
        int cudaDeviceId = 0, string? spvDir = null, string? ptxDir = null)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);
        CudaTransformerModel.RejectGemmaForCompositeHost(config, nameof(HybridVulkanCudaTransformerModel));
        // #1038: NVFP4 runs only on the Nemotron-H paths, not on this dense Vulkan|CUDA split; refuse before any upload.
        Nvfp4Support.RejectAny(gguf.TensorsByName, "Vulkan/CUDA hybrid");
        QuantSupport.RejectAny(gguf.TensorsByName, QuantizationType.PTQ1_0, "Vulkan/CUDA hybrid", 1280); // the CUDA side has no PTQ1_0 kernels
        // #737: VulkanTransformerModel.LoadFromGguf now accepts gpt-oss (single-device only); the hybrid
        // split does not wire its sinks/YaRN across the Vulkan|CUDA boundary, so refuse here explicitly.
        if (config.Architecture == DotLLM.Core.Configuration.Architecture.GptOss)
            throw new NotSupportedException(VulkanTransformerModel.GptOssUnsupportedMessage);
        if (numVulkanLayers <= 0 || numVulkanLayers >= config.NumLayers)
            throw new ArgumentOutOfRangeException(nameof(numVulkanLayers),
                $"numVulkanLayers must be between 1 and {config.NumLayers - 1}. " +
                $"Use VulkanTransformerModel for pure Vulkan or CudaTransformerModel for pure CUDA.");

        // 1. Load Vulkan model for the first N layers only.
        //    config with { NumLayers = N } restricts weight upload to N layers.
        // #383: `vulkanModel` and `cpuWeights` are each created before CreateFromWeights'
        // (CUDA-side) resources exist, so CreateFromWeights' own try/catch can't reach them —
        // if it throws, this method must dispose whichever of these it already created.
        var vulkanConfig = config with { NumLayers = numVulkanLayers };
        var vulkanModel = VulkanTransformerModel.LoadFromGguf(gguf, vulkanConfig, spvDir);
        try
        {
            // 2. Load CPU weights for CUDA upload (full model).
            var cpuWeights = TransformerWeights.LoadFromGguf(gguf, config);
            try
            {
                return CreateFromWeights(config, vulkanModel, numVulkanLayers,
                    cpuWeights, cudaDeviceId, ptxDir);
            }
            catch
            {
                // #383 review follow-up: TransformerWeights.Dispose() releases host allocations
                // and can itself throw — that would replace the original exception (the reason
                // we're in this catch at all) with an unrelated teardown failure. Swallow it, same
                // as the stream-drain guard idiom used elsewhere for this class of hazard.
                try { cpuWeights.Dispose(); } catch { /* don't mask the original exception */ }
                throw;
            }
        }
        catch
        {
            // #383 review follow-up: VulkanTransformerModel.Dispose() tears down real GPU
            // resources and can itself throw — see the cpuWeights.Dispose() note above.
            try { vulkanModel.Dispose(); } catch { /* don't mask the original exception */ }
            throw;
        }
    }

    /// <summary>
    /// Test-only factory that wires a Vulkan+CUDA hybrid model around
    /// already-built <see cref="TransformerWeights"/>. Mirrors the structure of
    /// <see cref="HybridTransformerModel.BuildFromPrebuiltWeights"/>. Caller
    /// retains ownership of the host weight pointers.
    /// </summary>
    /// <param name="cpuWeights">Already-built weight bundle (host F32 pointers).</param>
    /// <param name="config">Full model configuration.</param>
    /// <param name="numVulkanLayers">
    /// Number of layers to run on Vulkan (1 ≤ N &lt; config.NumLayers).
    /// </param>
    /// <param name="vulkanDevice">
    /// Vulkan device to use for the first N layers.
    /// The caller retains ownership (not disposed by this model).
    /// </param>
    /// <param name="cudaDeviceId">CUDA GPU device ordinal (0-based).</param>
    /// <param name="spvDir">SPIR-V shader directory.</param>
    /// <param name="ptxDir">PTX kernel directory. Null auto-detects.</param>
    internal static HybridVulkanCudaTransformerModel BuildFromPrebuiltWeights(
        TransformerWeights cpuWeights, ModelConfig config,
        int numVulkanLayers, VulkanDevice vulkanDevice,
        int cudaDeviceId = 0, string? spvDir = null, string? ptxDir = null)
    {
        ArgumentNullException.ThrowIfNull(cpuWeights);
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(vulkanDevice);
        if (config.Architecture == DotLLM.Core.Configuration.Architecture.GptOss)
            throw new NotSupportedException(VulkanTransformerModel.GptOssUnsupportedMessage);
        if (numVulkanLayers <= 0 || numVulkanLayers >= config.NumLayers)
            throw new ArgumentOutOfRangeException(nameof(numVulkanLayers),
                $"numVulkanLayers must be between 1 and {config.NumLayers - 1}.");

        spvDir ??= Path.Combine(AppContext.BaseDirectory, "spv");

        // Load Vulkan model for N layers (device not owned — caller retains it).
        // #383: `vulkanModel` is created before CreateFromWeights' (CUDA-side) resources exist,
        // so CreateFromWeights' own try/catch can't reach it — if it throws, this method must
        // dispose the vulkanModel it already created. `cpuWeights` stays caller-owned (per this
        // method's doc) — never disposed here, on success or failure.
        var vulkanConfig = config with { NumLayers = numVulkanLayers };
        var vulkanModel = VulkanTransformerModel.BuildFromPrebuiltWeights(
            vulkanDevice, vulkanConfig, cpuWeights, spvDir);
        try
        {
            // Repack CPU weights for CUDA upload (idempotent).
            cpuWeights.RepackWeights();

            return CreateFromWeights(config, vulkanModel, numVulkanLayers,
                cpuWeights, cudaDeviceId, ptxDir);
        }
        catch
        {
            // #383 review follow-up: see LoadFromGguf's identical guard above — Dispose() can
            // itself throw and must not replace the original exception.
            try { vulkanModel.Dispose(); } catch { /* don't mask the original exception */ }
            throw;
        }
    }

    private static HybridVulkanCudaTransformerModel CreateFromWeights(
        ModelConfig config, VulkanTransformerModel vulkanModel, int numVulkanLayers,
        TransformerWeights cpuWeights, int cudaDeviceId, string? ptxDir)
    {
        // #484: validate the PTX deployment BEFORE any CUDA resource exists. A bad or
        // incomplete ptxDir is by far the most common way this factory throws, and doing the
        // check up front means it can no longer orphan a context/stream/cuBLAS handle,
        // whatever the unwind path does (see CudaKernels.ResolveAndValidatePtxDirectory).
        ptxDir = CudaKernels.ResolveAndValidatePtxDirectory(ptxDir);

        // Initialize CUDA. #383: context creation cannot leak on its own throw (nothing
        // allocated yet), so it stays outside the try/catch — everything created from here on
        // is disposed on any failure before rethrowing. This method does NOT own
        // `vulkanModel`/`cpuWeights` — both callers (LoadFromGguf, BuildFromPrebuiltWeights) are
        // responsible for those.
        var context = CudaContext.Create(cudaDeviceId);
        CudaStream? stream = null;
        CudaCublasHandle? cublas = null;
        CudaKernels? kernels = null;
        CudaWeights? cudaWeights = null;
        CudaForwardState? cudaState = null;
        try
        {
            stream = CudaStream.Create();
            cublas = CudaCublasHandle.Create();
            cublas.SetStream(stream);

            kernels = new CudaKernels(ptxDir);

            // Upload only the CUDA-resident layers to CUDA VRAM. Layers 0..numVulkanLayers-1
            // are handled by Vulkan; no need to pay for them in CUDA VRAM.
            // firstLayer skips the Vulkan slice; numGpuLayers = L-V covers the rest + output norm/LM head.
            // skipTokenEmbed: the embedding gather happens on the Vulkan side, so the CUDA phase never
            // reads the table — don't pay vocab × hidden of CUDA VRAM for it (#123).
            int numCudaOnlyLayers = config.NumLayers - numVulkanLayers;
            cudaWeights = CudaWeights.LoadFromGguf(cpuWeights, config, kernels, stream.Handle,
                numGpuLayers: numCudaOnlyLayers, firstLayer: numVulkanLayers, skipTokenEmbed: true);

            // CUDA scratch activations (same sizing as CudaTransformerModel).
            cudaState = new CudaForwardState(
                config.HiddenSize, config.NumAttentionHeads, config.NumKvHeads,
                config.HeadDim, config.IntermediateSize, config.VocabSize);

            // RoPE config (same translation as CudaTransformerModel and HybridTransformerModel).
            int ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
            if (ropeDim == 0) ropeDim = config.HeadDim;
            float ropeTheta = config.RoPEConfig?.Theta ?? 10000.0f;
            int ropeType = CudaKernels.ToCudaRopeType(config.RoPEConfig?.Type ?? RoPEType.Norm);

            return new HybridVulkanCudaTransformerModel(
                config, vulkanModel, numVulkanLayers,
                cudaWeights, cudaState, stream, cublas, context, kernels,
                cudaDeviceId, ropeTheta, ropeDim, ropeType);
        }
        catch
        {
            cudaState?.Dispose();
            cudaWeights?.Dispose();
            kernels?.Dispose();
            cublas?.Dispose();
            stream?.Dispose();
            // CudaContext.Create (above) makes the context current on THIS thread, and this
            // catch runs synchronously on the same thread — no MakeCurrent() call is needed
            // here (matches #368's convention).
            context.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates a <see cref="HybridVulkanCudaKvCache"/> sized for this model's layer split.
    /// The Vulkan cache holds <see cref="NumVulkanLayers"/> FP32 per-layer KV tables;
    /// the CUDA cache holds <c>Config.NumLayers - NumVulkanLayers</c> FP16 tables.
    /// </summary>
    /// <param name="maxSeqLen">Maximum sequence length for both sub-caches.</param>
    public HybridVulkanCudaKvCache CreateKvCache(int maxSeqLen)
    {
        _context.MakeCurrent();
        int numCudaLayers = Config.NumLayers - _numVulkanLayers;
        return new HybridVulkanCudaKvCache(
            _vulkanModel.CreateKvCache(maxSeqLen),
            new CudaKvCache(numCudaLayers, Config.NumKvHeads, Config.HeadDim, maxSeqLen),
            _numVulkanLayers);
    }

    /// <inheritdoc/>
    /// <remarks>Every forward returns the last position's row alone (#2030).</remarks>
    public int MaxAllRowLogitsLength => 1;

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => Forward(tokenIds, positions, deviceId, kvCache: null);

    /// <inheritdoc/>
    /// <remarks>
    /// Three-phase forward pass:
    /// <list type="number">
    /// <item><description>
    /// Phase 1 — Vulkan: embedding lookup + layers 0..<see cref="NumVulkanLayers"/>-1.
    /// Output is the FP32 hidden state downloaded via a staging buffer.
    /// </description></item>
    /// <item><description>
    /// Phase 2 — Transfer: host FP32 → CUDA device FP32 → CUDA device FP16.
    /// </description></item>
    /// <item><description>
    /// Phase 3 — CUDA: layers <see cref="NumVulkanLayers"/>..N-1 (standard GQA,
    /// no MLA/MoE) + final RMSNorm + LM head. Returns host FP32 logits.
    /// </description></item>
    /// </list>
    /// </remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache)
        => ForwardWindows(tokenIds, positions, kvCache, null, null);

    /// <inheritdoc/>
    public bool SupportsRuntimeLora => true;

    // The Vulkan half and the CUDA half each see the adapter through a window of ITS layers (local indices); each device stages the factors it needs (#2143).
    // Windows and the admission verdict are cached per adapter in a weak table (thread-safe; admission never writes forward state).
    private DotLLM.Core.Lora.LoraLayerWindows? _loraWindows;
    private DotLLM.Core.Lora.LoraLayerWindows LoraWindows => Volatile.Read(ref _loraWindows) ?? InitLoraWindows();   // no delegate per access

    private DotLLM.Core.Lora.LoraLayerWindows InitLoraWindows()
    {
        Interlocked.CompareExchange(ref _loraWindows, new DotLLM.Core.Lora.LoraLayerWindows(0, _numVulkanLayers, Config.NumLayers), null);
        return _loraWindows!;
    }
    private readonly CudaWindowLora _lora = new();

    /// <summary>Test seam (#2333): the Vulkan half, to drive its model-site mutant seam and read its DoRA counters.</summary>
    internal VulkanTransformerModel VulkanHalfForTest => _vulkanModel;

    /// <inheritdoc/>
    /// <remarks>#2143: hands each adapter the registry released (watched by root when it was admitted) to this host's release, which queues the free of every device copy of
    /// it (any view) for that device's forward thread; the copies go at the device's next adapter forward. Also runs at every admission. Thread-safe.</remarks>
    public void DrainReleasedLoraAdapters()
    {
        if (LoraWindows.HasReleased) LoraWindows.DrainReleased(ReleaseAdapter);
    }

    /// <inheritdoc/>
    /// <remarks>Read-only and cached per adapter: the Vulkan half's per-site check of its window and the CUDA half's sites, shapes and rank.</remarks>
    public void RequireAdapterAcceptable(DotLLM.Core.Lora.ILoraAdapter adapter)
    {
        DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, nameof(HybridVulkanCudaTransformerModel), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // #2171: first; embedding (Vulkan half) / LM-head (CUDA half) DoRA applies (#2333), a layer-site magnitude is refused by name (#2375)
        DrainReleasedLoraAdapters();   // #2143: adapters the registry released since (LoraAdapterLifetime); queues the frees only, so any thread
        if (LoraWindows.IsAdmitted(adapter)) return;   // the decode hot path: one table lookup
        LoraWindows.Admit(adapter, w =>
        {
            _vulkanModel.RequireAdapterAcceptable(w[0]);
            CudaWindowLora.Validate(w[1], Config.NumLayers - _numVulkanLayers, _cudaWeights, Config.VocabSize, Config.HiddenSize);   // #2332: the CUDA half runs the LM head
        });
    }

    /// <inheritdoc/>
    /// <remarks>Both halves' factors are uploaded / staged (CUDA admitted against free VRAM) before the Vulkan half runs: a refusal leaves both KV caches untouched.</remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, DotLLM.Core.Lora.ILoraAdapter? adapter)
    {
        if (adapter is null) return Forward(tokenIds, positions, deviceId, kvCache);
        RequireAdapterAcceptable(adapter);
        var applied = KvAdapterOwnership.Applied(adapter);   // a zero-scale adapter is the base model's cache owner (#2359)
        if (!LoraOwnershipGuardDisabled) KvAdapterOwnership.Require(kvCache, applied, positions);   // before either half uploads or stages anything
        var w = LoraWindows.Applied(adapter);   // null where the adapter has no entry on a half's layers: that half runs its base path
        if (w[0] is { } vw) _vulkanModel.PrepareAdapter(vw, tokenIds.Length);
        if (w[1] is { } cw)
        {
            _context.MakeCurrent();
            _lora.PrepareOne(cw, Config, _kernels, _stream.Handle, _cudaState);
        }
        return ForwardWindows(tokenIds, positions, kvCache, w[0], w[1], applied);   // the owner is an argument: a split host holds no adapter field
    }

    /// <summary>Test seam (#2359 mutant): turns the KV-cache adapter-ownership guard off.</summary>
    internal bool LoraOwnershipGuardDisabled { get; set; }

    /// <inheritdoc/>
    /// <remarks>#2359: every cache of the batch is checked against its request's adapter before any request runs, then each request runs its own forward.</remarks>
    public IReadOnlyList<ITensor> ForwardBatch(IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0) return Array.Empty<ITensor>();
        if (!LoraOwnershipGuardDisabled) KvAdapterOwnership.RequireBatch(requests);
        var results = new ITensor[requests.Count];
        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            results[i] = r.LastTokenLogitsOnly
                ? ((IModel)this).Forward(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.Adapter, mtpState: null, lastTokenLogitsOnly: true)
                : Forward(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.Adapter);
        }
        return results;
    }

    /// <summary>
    /// Before ANY device runs (#2143): uploads each Vulkan window (and sizes its scratch for its rows) and stages every CUDA window, admitted against free VRAM. The CUDA
    /// stream must be idle (the previous forward finished), since staged copies the coming forwards do not use may be evicted.
    /// </summary>
    private void PrepareAdapters(IReadOnlyList<DotLLM.Core.Lora.ILoraAdapter> cudaWindows,
        IReadOnlyList<(DotLLM.Core.Lora.ILoraAdapter Window, int Rows)> vulkanWindows)
    {
        // The Vulkan half pins every window of the batch, so one request's upload never evicts another's under memory pressure (#2131 LRU eviction).
        HashSet<DotLLM.Core.Lora.ILoraAdapter>? keep = vulkanWindows.Count > 0 ? new(ReferenceEqualityComparer.Instance) : null;
        foreach (var (vw, _) in vulkanWindows) keep!.Add(vw);
        foreach (var (vw, rows) in vulkanWindows) _vulkanModel.PrepareAdapter(vw, rows, keep);
        if (cudaWindows.Count == 0) return;
        _context.MakeCurrent();
        _lora.Prepare(cudaWindows, Config, _kernels, _stream.Handle, _cudaState);
    }

    /// <summary>
    /// Frees both halves' copies of <paramref name="adapter"/> (any view; matched by <see cref="DotLLM.Core.Lora.LoraAdapterIdentity.Root"/>) at the next adapter
    /// forward, on the forward thread. Any thread. The hook for the registry's release notification (#2175).
    /// </summary>
    /// <param name="adapter">The released adapter.</param>
    internal void ReleaseAdapter(DotLLM.Core.Lora.ILoraAdapter adapter)
    {
        _lora.Release(adapter);
        _vulkanModel.ReleaseAdapterUploads(adapter);
    }

    private ITensor ForwardWindows(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, IKvCache? kvCache,
        DotLLM.Core.Lora.ILoraAdapter? vulkanWindow, DotLLM.Core.Lora.ILoraAdapter? cudaWindow, DotLLM.Core.Lora.ILoraAdapter? owner = null)
    {
        var vulkanCudaCache = kvCache as HybridVulkanCudaKvCache;
        int seqLen = tokenIds.Length;
        // #2359: the cache holds adapter-dependent K/V on both halves: bound to the adapter that wrote it before either half touches it (position 0 rebinds).
        if (!LoraOwnershipGuardDisabled) KvAdapterOwnership.Bind(kvCache, owner, positions);

        // ── PHASE 1: Vulkan (embedding + layers 0..V-1), host download ──
        using var vulkanHiddenTensor = RunVulkanPhase(tokenIds, positions, vulkanCudaCache, vulkanWindow);

        // ── PHASE 2+3: CUDA enqueue (async on the stream), then finish (sync + DtoH) ──
        EnqueueCudaPhase(vulkanHiddenTensor.DataPointer, positions, seqLen, vulkanCudaCache, cudaWindow);
        try { return FinishCudaPhase(); }
        finally { _lora.Select(null); }
    }

    /// <summary>
    /// Pipelined batched forward over <paramref name="requests"/> independent
    /// streams (sequences). Overlaps the Vulkan stage of stream <c>i</c> with the
    /// in-flight CUDA stage of stream <c>i-1</c>: while the CUDA eGPU consumes
    /// stream <c>i-1</c>'s activations, the Vulkan iGPU computes stream <c>i</c>'s
    /// early layers. This fills the pipeline bubble inherent to a 2-device
    /// layer split and is the M3 throughput win for the batched / multi-stream /
    /// multi-turn serving path.
    /// </summary>
    /// <param name="requests">
    /// Per-stream inputs: token ids, positions, and the stream's own KV cache.
    /// Each request is decoded independently (one forward each); the KV caches
    /// must be distinct per stream.
    /// </param>
    /// <returns>
    /// One logits tensor (<c>[1, vocabSize]</c>, host FP32) per request, in input
    /// order. Caller owns disposal of each.
    /// </returns>
    /// <remarks>
    /// <para>
    /// The overlap is cross-device: the two GPUs touch disjoint scratch
    /// (<c>_cudaState</c> is CUDA-only, the Vulkan model's scratch is Vulkan-only)
    /// and per-stream KV caches, so the shared single scratch on each device is
    /// safe. CUDA work is stream-ordered on one stream, so CUDA(i) is enqueued
    /// only after CUDA(i-1) has been synced — making the persistent staging
    /// buffers safe to reuse without a double-buffer ring.
    /// </para>
    /// <para>
    /// The Vulkan→CUDA handoff routes through host RAM (the synchronous
    /// <c>cuMemcpyHtoD</c> fully consumes the host hidden buffer before
    /// <see cref="EnqueueCudaPhase"/> returns). The original M3 plan gated the
    /// CUDA stage with an imported Vulkan semaphore
    /// (<c>cuWaitExternalSemaphoresAsync</c>); on this Intel-Arc-iGPU +
    /// NVIDIA-3060-eGPU box that cross-API import is blocked by CUDA's
    /// same-adapter (UUID/LUID) requirement (see the M3 interop smoke tests).
    /// Host-pipelining delivers the same overlap because, per
    /// <c>offload-partitioning-strategy.md</c>, the cross-API wait would only
    /// have hidden the &lt;1%-of-compute handoff term; the dominant win is
    /// serial→pipelined, captured here without it.
    /// </para>
    /// <para>
    /// <c>requests.Count == 1</c> degenerates to the synchronous serial path
    /// (Vulkan → enqueue → finish), so single-stream batch=1 decode is neutral.
    /// </para>
    /// </remarks>
    public ITensor[] ForwardBatchedPipelined(IReadOnlyList<PipelinedRequest> requests)
    {
        ArgumentNullException.ThrowIfNull(requests);
        int n = requests.Count;
        if (n == 0) return [];

        var results = new ITensor[n];

        // Software pipeline, depth 1: Vulkan(i) ∥ CUDA(i-1).
        //
        //   Vulkan(0) ; Enqueue(0)
        //   for i in 1..n-1:  Vulkan(i)  [overlaps in-flight CUDA(i-1)]
        //                     Finish(i-1) ; Enqueue(i)
        //   Finish(n-1)
        //
        // The host blocks inside Vulkan(i) on the iGPU fence while the eGPU runs
        // CUDA(i-1) — that wait is the overlap window.

        // Every request carries its own adapter (#2143): admitted for both halves, and every distinct window uploaded / staged on its device, before anything runs.
        // The CUDA half then only flips a pointer per request, so CUDA(i-1) in flight never loses the factors it reads.
        List<DotLLM.Core.Lora.ILoraAdapter>? cudaWindows = null;
        List<(DotLLM.Core.Lora.ILoraAdapter, int)>? vulkanWindows = null;
        foreach (var r in requests)
        {
            if (r.Adapter is not { } ra) continue;
            RequireAdapterAcceptable(ra);
            var rw = LoraWindows.Applied(ra);
            if (rw[1] is { } cw) (cudaWindows ??= []).Add(cw);
            if (rw[0] is { } vw) (vulkanWindows ??= []).Add((vw, r.TokenIds.Length));
        }
        // #2359: every cache of the batch must be continuable by its request before any device runs; each is then bound as its request starts.
        if (!LoraOwnershipGuardDisabled)
        {
            var firstOwner = new Dictionary<IKvCache, DotLLM.Core.Lora.ILoraAdapter?>(ReferenceEqualityComparer.Instance);
            foreach (var r in requests)
            {
                var ap = KvAdapterOwnership.Applied(r.Adapter);
                KvAdapterOwnership.Require(r.KvCache, ap, r.Positions);
                if (r.KvCache is null) continue;
                if (firstOwner.TryGetValue(r.KvCache, out var seen) && !ReferenceEquals(seen, ap))
                    throw new LoraStateConflictException("The KV cache is used by two requests of one batch under different LoRA adapters (or one under the base model): sequence state is never shared across adapters.");
                firstOwner[r.KvCache] = ap;
            }
        }
        if (cudaWindows is not null || vulkanWindows is not null) PrepareAdapters(cudaWindows ?? [], vulkanWindows ?? []);
        if (!LoraOwnershipGuardDisabled)
            foreach (var r in requests) KvAdapterOwnership.Bind(r.KvCache, KvAdapterOwnership.Applied(r.Adapter), r.Positions);

        var first = requests[0];
        var firstW = first.Adapter is { } fa ? LoraWindows.Applied(fa) : null;
        var hiddenCurrent = RunVulkanPhase(first.TokenIds, first.Positions, AsHybridCache(first.KvCache), firstW?[0]);
        EnqueueCudaPhase(hiddenCurrent.DataPointer, first.Positions, first.TokenIds.Length,
            AsHybridCache(first.KvCache), firstW?[1]);

        for (int i = 1; i < n; i++)
        {
            var req = requests[i];
            // Vulkan stage for stream i — runs on the iGPU while CUDA(i-1) is in flight on the eGPU.
            var reqW = req.Adapter is { } qa ? LoraWindows.Applied(qa) : null;
            var hiddenNext = RunVulkanPhase(req.TokenIds, req.Positions, AsHybridCache(req.KvCache), reqW?[0]);

            // Drain CUDA(i-1): sync + read its logits. Its scratch/staging are now free.
            results[i - 1] = FinishCudaPhase();
            hiddenCurrent.Dispose();
            hiddenCurrent = hiddenNext;

            // Enqueue CUDA(i) (synchronous H2D consumes hiddenCurrent, then async kernels).
            EnqueueCudaPhase(hiddenCurrent.DataPointer, req.Positions, req.TokenIds.Length,
                AsHybridCache(req.KvCache), reqW?[1]);
        }

        results[n - 1] = FinishCudaPhase();
        hiddenCurrent.Dispose();
        return results;
    }

    private static HybridVulkanCudaKvCache? AsHybridCache(IKvCache? kvCache)
        => kvCache as HybridVulkanCudaKvCache;

    // ── Phase helpers (shared by serial Forward and pipelined batched forward) ──

    /// <summary>
    /// Runs the Vulkan stage (embedding + layers 0..V-1) for one sequence and
    /// downloads the boundary hidden state to host FP32. Blocks the host on the
    /// Vulkan fence — that host wait is what overlaps in-flight CUDA work in the
    /// pipelined path.
    /// </summary>
    private ITensor RunVulkanPhase(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                                   HybridVulkanCudaKvCache? vulkanCudaCache, DotLLM.Core.Lora.ILoraAdapter? window = null)
    {
        using var vulkanLogits = window is null
            ? _vulkanModel.Forward(tokenIds, positions, deviceId: -1, kvCache: vulkanCudaCache?.VulkanCache)
            : _vulkanModel.Forward(tokenIds, positions, deviceId: -1, vulkanCudaCache?.VulkanCache, window);
        return _vulkanModel.DownloadHiddenState(tokenIds.Length);
    }

    /// <summary>
    /// Enqueues the CUDA stage (boundary upload + layers V..L-1 + final norm + LM
    /// head) on the CUDA stream <b>without synchronising</b>. The host FP32
    /// hidden state at <paramref name="hostHiddenPtr"/> is fully consumed by the
    /// synchronous H2D before this returns, so the caller may overwrite it
    /// (e.g. dispose the Vulkan tensor) once this method returns. The CUDA
    /// kernels run asynchronously; call <see cref="FinishCudaPhase"/> to drain.
    /// </summary>
    private void EnqueueCudaPhase(nint hostHiddenPtr, ReadOnlySpan<int> positions, int seqLen,
                                  HybridVulkanCudaKvCache? vulkanCudaCache, DotLLM.Core.Lora.ILoraAdapter? cudaWindow = null)
    {
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        int intermediateSize = Config.IntermediateSize;
        int vocabSize = Config.VocabSize;
        float eps = Config.NormEpsilon;
        int h = sizeof(ushort); // FP16 element size

        _context.MakeCurrent();
        _cudaState.EnsureCapacity(seqLen);
        // Select the CUDA-half window (staged by PrepareAdapters before any device ran; a pointer flip, nothing is staged or freed here, #2143).
        _lora.Select(cudaWindow);

        nint s = _stream.Handle;
        nint cublasH = _cublas.Handle;

        int transferElems = seqLen * hiddenSize;
        long fp32Bytes = (long)transferElems * sizeof(float);
        long hiddenFp16Bytes = (long)transferElems * h;
        int totalLayers = Config.NumLayers;

        EnsureTempF32Capacity(fp32Bytes);

        // Synchronous H2D upload — fully drains hostHiddenPtr into device memory,
        // so the caller may free/overwrite the host buffer once this returns.
        CudaDriverApi.cuMemcpyHtoD_v2(_tempF32Device, hostHiddenPtr, (nuint)fp32Bytes).ThrowOnError();

        // Device FP32 → FP16 (async, on the CUDA stream).
        _kernels.LaunchConvertF32ToF16(_tempF32Device, _cudaState.HiddenState, transferElems, s);

        // Upload positions to device (required by LaunchRoPE in the layer loop below).
        fixed (int* posPtr = positions)
            CudaDriverApi.cuMemcpyHtoD_v2(_cudaState.PositionsDevice, (nint)posPtr,
                (nuint)(seqLen * sizeof(int))).ThrowOnError();

        // Layer 0 of CUDA phase (= global layer _numVulkanLayers, local CUDA index 0).
        CudaDriverApi.cuMemcpyDtoDAsync_v2(_cudaState.Residual, _cudaState.HiddenState,
            (nuint)hiddenFp16Bytes, s).ThrowOnError();
        _kernels.LaunchRmsNorm(_cudaState.HiddenState, _cudaWeights.Layers[0].AttnNormWeight,
            _cudaState.NormOutput, hiddenSize, eps, seqLen, s);

        var cudaKvCache = vulkanCudaCache?.CudaCache;
        for (int layer = _numVulkanLayers; layer < totalLayers; layer++)
        {
            int localLayer = layer - _numVulkanLayers; // 0-based for both CudaWeights and CudaCache
            ref readonly var lw = ref _cudaWeights.Layers[localLayer];
            int cacheLayer = localLayer;

            // Per-layer window: gpt-oss alternates window/dense (pattern=2), Gemma-3 uses
            // pattern=6; uniform-window and no-window models resolve identically to the old
            // hoisted value. 0 = dense (kernel convention). Mirrors CPU GetLayerSlidingWindow.
            // `layer` is the absolute (global) index (CUDA phase = global layers
            // _numVulkanLayers..totalLayers-1).
            int slidingWindow = CudaSlidingWindowResolver.Resolve(
                Config.SlidingWindowSize, Config.SlidingWindowPattern,
                Config.PerLayerSlidingWindow, layer);

            // ── ATTENTION BLOCK ──
            Project(lw.QQuant, lw.QQuantType, lw.Q, _cudaState.NormOutput, _cudaState.Q,
                lw.QOutputDim, lw.QInputDim, seqLen, s, cublasH);
            Project(lw.KQuant, lw.KQuantType, lw.K, _cudaState.NormOutput, _cudaState.K,
                lw.KOutputDim, lw.KInputDim, seqLen, s, cublasH);
            Project(lw.VQuant, lw.VQuantType, lw.V, _cudaState.NormOutput, _cudaState.V,
                lw.VOutputDim, lw.VInputDim, seqLen, s, cublasH);
            if (_lora.Active)   // #2143
            {
                _lora.Apply(localLayer, "q_proj", _cudaState.NormOutput, _cudaState.Q, seqLen, _cudaState, s, cublasH);
                _lora.Apply(localLayer, "k_proj", _cudaState.NormOutput, _cudaState.K, seqLen, _cudaState, s, cublasH);
                _lora.Apply(localLayer, "v_proj", _cudaState.NormOutput, _cudaState.V, seqLen, _cudaState, s, cublasH);
            }

            if (lw.QBias != 0) _kernels.LaunchBiasAdd(_cudaState.Q, lw.QBias, lw.QOutputDim, seqLen, s);
            if (lw.KBias != 0) _kernels.LaunchBiasAdd(_cudaState.K, lw.KBias, lw.KOutputDim, seqLen, s);
            if (lw.VBias != 0) _kernels.LaunchBiasAdd(_cudaState.V, lw.VBias, lw.VOutputDim, seqLen, s);

            if (lw.QNormWeight != 0)
                _kernels.LaunchPerHeadRmsNorm(_cudaState.Q, lw.QNormWeight, eps, numHeads, headDim, seqLen, s);
            if (lw.KNormWeight != 0)
                _kernels.LaunchPerHeadRmsNorm(_cudaState.K, lw.KNormWeight, eps, numKvHeads, headDim, seqLen, s);

            // Dense-YaRN scaling (#366) rides on the weights bundle; (0, 1.0f) when inactive.
            _kernels.LaunchRoPE(_cudaState.Q, _cudaState.K, _cudaState.PositionsDevice,
                seqLen, numHeads, numKvHeads, headDim, _ropeDim, _ropeTheta, _ropeType, s,
                _cudaWeights.RopeYarnInvFreqDevice, _cudaWeights.RopeYarnMscale);

            if (cudaKvCache is not null)
            {
                cudaKvCache.UpdateDevice(_cudaState.K, _cudaState.V, positions, seqLen, cacheLayer, s);
                int seqKv = cudaKvCache.CurrentLength;
                // lw.AttnSinksDevice (#365): 0 unless the GGUF carried `attn_sinks.weight`, so this
                // is bit-identical for every model that has no sinks. Plumbed for the same reason
                // as HybridTransformerModel's pair — sink loading is tensor-driven, not
                // architecture-gated, so a future dense sinks model reaching this split path must
                // not drop them silently.
                _kernels.LaunchAttention(_cudaState.Q, cudaKvCache.GetKeysPtr(cacheLayer),
                    cudaKvCache.GetValuesPtr(cacheLayer), _cudaState.AttnOutput,
                    seqLen, seqKv, numHeads, numKvHeads, headDim, positions[0], slidingWindow, s,
                    lw.AttnSinksDevice);
            }
            else
            {
                _kernels.LaunchAttention(_cudaState.Q, _cudaState.K, _cudaState.V, _cudaState.AttnOutput,
                    seqLen, seqLen, numHeads, numKvHeads, headDim, 0, slidingWindow, s,
                    lw.AttnSinksDevice);
            }

            Project(lw.OQuant, lw.OQuantType, lw.O, _cudaState.AttnOutput, _cudaState.NormOutput,
                lw.OOutputDim, lw.OInputDim, seqLen, s, cublasH);
            if (_lora.Active) _lora.Apply(localLayer, "o_proj", _cudaState.AttnOutput, _cudaState.NormOutput, seqLen, _cudaState, s, cublasH);
            if (lw.OBias != 0) _kernels.LaunchBiasAdd(_cudaState.NormOutput, lw.OBias, lw.OOutputDim, seqLen, s);

            _kernels.LaunchFusedAddRmsNorm(_cudaState.Residual, _cudaState.NormOutput,
                lw.FfnNormWeight, _cudaState.NormOutput, hiddenSize, eps, seqLen, s);

            // ── FFN BLOCK ──
            Project(lw.GateQuant, lw.GateQuantType, lw.Gate, _cudaState.NormOutput, _cudaState.FfnGate,
                lw.GateOutputDim, lw.GateInputDim, seqLen, s, cublasH);
            Project(lw.UpQuant, lw.UpQuantType, lw.Up, _cudaState.NormOutput, _cudaState.FfnUp,
                lw.UpOutputDim, lw.UpInputDim, seqLen, s, cublasH);
            if (_lora.Active)
            {
                _lora.Apply(localLayer, "gate_proj", _cudaState.NormOutput, _cudaState.FfnGate, seqLen, _cudaState, s, cublasH);
                _lora.Apply(localLayer, "up_proj", _cudaState.NormOutput, _cudaState.FfnUp, seqLen, _cudaState, s, cublasH);
            }

            if (lw.GateBias != 0) _kernels.LaunchBiasAdd(_cudaState.FfnGate, lw.GateBias, lw.GateOutputDim, seqLen, s);
            if (lw.UpBias != 0) _kernels.LaunchBiasAdd(_cudaState.FfnUp, lw.UpBias, lw.UpOutputDim, seqLen, s);

            _kernels.LaunchSwiGLU(_cudaState.FfnGate, _cudaState.FfnUp, _cudaState.SiluOutput,
                intermediateSize, seqLen, s);

            Project(lw.DownQuant, lw.DownQuantType, lw.Down, _cudaState.SiluOutput, _cudaState.NormOutput,
                lw.DownOutputDim, lw.DownInputDim, seqLen, s, cublasH);
            if (_lora.Active) _lora.Apply(localLayer, "down_proj", _cudaState.SiluOutput, _cudaState.NormOutput, seqLen, _cudaState, s, cublasH);
            if (lw.DownBias != 0) _kernels.LaunchBiasAdd(_cudaState.NormOutput, lw.DownBias, lw.DownOutputDim, seqLen, s);

            if (layer < totalLayers - 1)
            {
                ref readonly var nextLw = ref _cudaWeights.Layers[localLayer + 1];
                _kernels.LaunchFusedAddRmsNorm(_cudaState.Residual, _cudaState.NormOutput,
                    nextLw.AttnNormWeight, _cudaState.NormOutput, hiddenSize, eps, seqLen, s);
            }
            else
            {
                _kernels.LaunchAdd(_cudaState.Residual, _cudaState.NormOutput, _cudaState.HiddenState,
                    seqLen * hiddenSize, s);
            }
        }

        // ── Final RMSNorm + LM Head (last token only) ──
        nint lastHidden = _cudaState.HiddenState + (nint)((long)(seqLen - 1) * hiddenSize * h);
        _kernels.LaunchRmsNorm(lastHidden, _cudaWeights.OutputNormWeight, _cudaState.NormOutput,
            hiddenSize, eps, 1, s);

        Project(_cudaWeights.OutputWeightQuant, _cudaWeights.OutputQuantType, _cudaWeights.OutputWeight,
            _cudaState.NormOutput, _cudaState.LogitsF16,
            _cudaWeights.OutputOutputDim, _cudaWeights.OutputInputDim, 1, s, cublasH);
        _lora.ApplyHead(_cudaState.NormOutput, _cudaState.LogitsF16, 1, s);   // #2332: LM-head LoRA on the raw logits (no-op without a selected window / the site)

        _kernels.LaunchConvertF16ToF32(_cudaState.LogitsF16, _cudaState.LogitsF32, vocabSize, s);
    }

    /// <summary>
    /// Drains the CUDA stream from a prior <see cref="EnqueueCudaPhase"/>: blocks
    /// until all enqueued work completes, then copies the FP32 logits back to a
    /// freshly-allocated host tensor. After this returns the CUDA scratch and the
    /// persistent staging buffer are free for the next enqueue.
    /// </summary>
    private ITensor FinishCudaPhase()
    {
        int vocabSize = Config.VocabSize;
        _stream.Synchronize();

        var shape = new TensorShape(1, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
        CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer, _cudaState.LogitsF32,
            (nuint)(vocabSize * sizeof(float))).ThrowOnError();
        return result;
    }

    /// <summary>
    /// Ensures <see cref="_tempF32Device"/> holds at least <paramref name="bytes"/>,
    /// growing it (power-of-2) and freeing the old allocation when necessary.
    /// </summary>
    private void EnsureTempF32Capacity(long bytes)
    {
        if (bytes <= _tempF32Capacity) return;

        long newCapacity = 1;
        while (newCapacity < bytes) newCapacity <<= 1;

        if (_tempF32Device != 0)
            CudaDriverApi.cuMemFree_v2(_tempF32Device).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out _tempF32Device, (nuint)newCapacity).ThrowOnError();
        _tempF32Capacity = newCapacity;
    }

    // ── Private helpers ──

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Project(nint quantWeight, QuantizationType qt, nint fp16Weight,
                         nint input, nint output, int outputDim, int inputDim,
                         int seqLen, nint stream, nint cublasHandle)
    {
        if (seqLen > 1)
        {
            nint w = fp16Weight;
            if (w == 0)
            {
                _kernels.LaunchDequantToF16(quantWeight, qt, _cudaState.DequantScratch,
                    outputDim * inputDim, stream);
                w = _cudaState.DequantScratch;
            }
            CudaGemm.LinearF16(cublasHandle, input, w, output, seqLen, inputDim, outputDim, stream);
        }
        else if (quantWeight != 0 && _kernels.HasQuantizedGemvKernel(qt))
        {
            _kernels.LaunchQuantizedGemv(quantWeight, qt, input, output, outputDim, inputDim, stream);
        }
        else
        {
            nint w = fp16Weight;
            if (w == 0)
            {
                _kernels.LaunchDequantToF16(quantWeight, qt, _cudaState.DequantScratch,
                    outputDim * inputDim, stream);
                w = _cudaState.DequantScratch;
            }
            CudaGemm.GemvF16(cublasHandle, w, input, output, outputDim, inputDim, stream);
        }
    }

    /// <summary>Releases all Vulkan, CUDA, and host resources owned by this model.</summary>
    public void Dispose()
    {
        _spillMonitor.Dispose();
        _context.MakeCurrent();
        _lora.Dispose();
        if (_tempF32Device != 0)
        {
            CudaDriverApi.cuMemFree_v2(_tempF32Device);
            _tempF32Device = 0;
        }
        _vulkanModel.Dispose();
        _cudaWeights.Dispose();
        _cudaState.Dispose();
        _stream.Dispose();
        _cublas.Dispose();
        _context.Dispose();
    }
}

/// <summary>
/// One stream's inputs for <see cref="HybridVulkanCudaTransformerModel.ForwardBatchedPipelined"/>.
/// Each request is decoded independently with its own KV cache; the pipelined
/// scheduler overlaps the Vulkan stage of one request with the CUDA stage of the
/// previous one.
/// </summary>
public sealed class PipelinedRequest
{
    /// <summary>The request's own LoRA adapter (#2143), or null for the base model.</summary>
    public DotLLM.Core.Lora.ILoraAdapter? Adapter { get; init; }

    /// <summary>Token ids for this forward pass (decode: a single token).</summary>
    public required int[] TokenIds { get; init; }

    /// <summary>Absolute positions matching <see cref="TokenIds"/>.</summary>
    public required int[] Positions { get; init; }

    /// <summary>
    /// This stream's own KV cache (a <see cref="HybridVulkanCudaKvCache"/>), or
    /// <c>null</c> for a stateless (no-cache) forward. Must be distinct per stream.
    /// </summary>
    public IKvCache? KvCache { get; init; }
}
