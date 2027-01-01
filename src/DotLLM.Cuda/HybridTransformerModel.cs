using System.Buffers;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Cuda.Interop;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;

namespace DotLLM.Cuda;

/// <summary>
/// Hybrid CPU/GPU transformer model: first N layers run on GPU (FP16, cuBLAS/PTX kernels),
/// remaining layers run on CPU (FP32, SIMD kernels). Hidden state is transferred D2H at
/// the layer boundary with FP16-to-FP32 conversion. Useful when a model doesn't fully fit
/// in VRAM.
/// </summary>
public sealed unsafe class HybridTransformerModel : IModel
{
    /// <summary>Applies a runtime LoRA adapter (#2108).</summary>
    public bool SupportsRuntimeLora => true;

    // #1848 / #1834: WDDM sysmem-fallback detector for this CUDA host. Created with the model object (baseline: this process's shared usage then,
    // so later growth past dedicated VRAM warns); polls in the background, never on the inference thread. No-op off Windows.
    private readonly GpuSpillMonitor _spillMonitor = new(() => "HybridTransformerModel");

    /// <summary>Whether the WDDM spill monitor is attached (tests; #1848).</summary>
    internal bool HasSpillMonitor => _spillMonitor is not null;

    /// <summary>Reads the spill counter now; shared GPU memory above the post-load level, in bytes (tests; #1851).</summary>
    internal long CheckSpill(string context)
    {
        _spillMonitor.Check(context);
        return _spillMonitor.SpilledBytes;
    }

    private const int Q8_0BlockBytes = QuantFormat.Q8_0BlockBytes;
    private const int Q8_0GroupSize = QuantFormat.LegacyGroupSize;
    private const int Q8_1GroupSize = QuantFormat.LegacyGroupSize;
    private const int InterleavedMinRowBytes = 1024;

    // ── GPU resources ──
    private readonly CudaWeights _gpuWeights;
    private readonly CudaForwardState _gpuState;
    private readonly CudaStream _stream;
    private readonly CudaCublasHandle _cublas;
    private readonly CudaContext _context;
    private readonly CudaKernels _kernels;

    // ── CPU resources ──
    private readonly TransformerWeights _cpuWeights;
    private readonly TransformerForwardState _cpuState;
    private readonly ComputeThreadPool? _threadPool;
    private readonly bool _ownsThreadPool;

    // ── Shared ──
    private readonly GgufFile? _gguf;
    private readonly int _numGpuLayers;
    private readonly int _deviceId;
    private readonly float _ropeTheta;
    private readonly int _ropeDim;
    private readonly int _gpuRopeType;
    private readonly RoPEType _cpuRopeType;
    private readonly int? _slidingWindowSize;
    // Test-only mutants (#2424): each breaks one Muse semantic on one half; the parity test must see the output leave its band.
    internal static bool MuseHybridRowBaseMutant, MuseCpuGateOffMutant, MuseGpuGateOffMutant, MuseCpuNopeAsRopeMutant, MuseGpuNopeAsRopeMutant, MuseHeadOrderMutant, MuseCpuGlobalWindowMutant;
    private readonly bool _isMuse;   // #2424: gated attention, sandwich post-norms, embedding norm, NoPE layers, scale-then-softcap head

    /// <summary>
    /// Split-host embedding switch: <c>1</c> = upload the table to the GPU, <c>0</c> = gather rows on the host for any architecture, unset = host
    /// gather on Muse Glimmer only (#2538). #2411: with the host gather the table stays in the host mmap and only the gathered rows are uploaded
    /// (F16, 2 * hidden bytes per token), so its device bytes (721 MiB for Muse Glimmer INT4, about three layers) go to layers instead. A table
    /// whose rows cannot be decoded alone (I2_S) is always uploaded. Read once per load through <see cref="HybridSplitPolicy"/>, which the
    /// planner (<see cref="CudaAutoSplit"/>) and the load admission also use.
    /// </summary>
    internal static bool? DeviceEmbeddingTable = HybridSplitPolicy.ParseSwitch(Environment.GetEnvironmentVariable("DOTLLM_CUDA_HYBRID_DEVICE_EMBED"));

    /// <summary>
    /// Split-host decode GEMV switch: <c>1</c> = floating-point GEMV, <c>0</c> = dp4a MMQ GEMV for any architecture, unset = MMQ on Muse Glimmer
    /// only (#2538). #2411: with MMQ, decode projections on the GPU half take the dp4a MMQ GEMV (as <see cref="CudaTransformerModel"/> does) where
    /// one is loaded for the type. Read once per load through <see cref="HybridSplitPolicy"/>.
    /// </summary>
    internal static bool? LegacyDecodeGemv = HybridSplitPolicy.ParseSwitch(Environment.GetEnvironmentVariable("DOTLLM_CUDA_HYBRID_LEGACY_GEMV"));
    private readonly bool _legacyDecodeGemv;   // resolved at load, so a sibling test flipping the switch cannot change a live model

    // #2411: DOTLLM_CUDA_HYBRID_PROFILE=1 prints, at dispose, the wall time of each phase (GPU half incl. the stream sync, boundary transfer, CPU tail,
    // head) summed over the decode (1-token) forwards and over the prefill forwards. Off: one predictable branch per phase.
    private static readonly bool s_profile = Environment.GetEnvironmentVariable("DOTLLM_CUDA_HYBRID_PROFILE") == "1";
    private readonly long[] _profTicks = new long[8];   // [decode: gpu, xfer, cpu, head | prefill: gpu, xfer, cpu, head]
    private long _profDecodeCalls, _profPrefillTokens;

    /// <summary>Test seam (#2411): forwards whose embedding rows were gathered on the host / decode projections that took the MMQ GEMV.</summary>
    internal long HostEmbeddingForwards, MmqDecodeProjections;
    /// <summary>Test seam (#2411): what the GPU half's forward state allocates per token of capacity, and its not-yet-allocated lazy scratch.</summary>
    internal long GpuActivationBytesPerToken => _gpuState.ActivationBytesPerToken;
    /// <inheritdoc cref="GpuActivationBytesPerToken"/>
    internal long GpuPendingLazyScratchBytes => _gpuState.PendingLazyScratchBytes;
    /// <summary>Test seam (#2411): whether a device copy of the token-embedding table exists.</summary>
    internal bool HasDeviceEmbeddingTable => _gpuWeights.TokenEmbedDevice != 0;
    /// <summary>Test-only mutant (#2411): the host gather reads the row of token id + 1.</summary>
    internal static bool HostEmbedRowOffByOneMutant;
    /// <summary>Test-only mutant (#2411): the MMQ decode GEMV reads the pre-quantized activation scratch without refreshing it.</summary>
    internal static bool MmqStalePreQuantMutant;
    private readonly float _cpuQPrescale;
    private int _f16TailLogged;
    private nint _fp16TransferBuffer;
    private int _fp16TransferCapacity; // in elements

    // ── LoRA adapter staging (GPU phase) ──
    // Set by the 5-arg Forward overload; read in the GPU layer loop to apply the
    // per-projection device delta. Mirrors CudaTransformerModel's M2 fields. The CPU
    // phase delta (Task 2) will read _currentAdapter separately. Null → adapter-less
    // path is byte-identical to the 4-arg Forward.
    private ILoraAdapter? _currentAdapter;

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
    private CudaLoraWeights? _cudaLora;
    private CudaModelSiteLora? _modelSite;   // #2332: GPU-side embedding LoRA (factors staged separately: CudaLoraWeights holds layer sites only); the LM head is the CPU phase's, via the shared ModelSiteLora

    /// <summary>Test seam: the embedding LoRA applier (mutants, launch count).</summary>
    internal CudaModelSiteLora? ModelSiteLoraForTest => _modelSite;
    private readonly LoraReleaseInbox _loraReleased = new();   // #2143: adapters the registry released, freed at the next adapter forward

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _gpuState.AllocatedBytes + _cpuState.AllocatedBytes;

    /// <inheritdoc/>
    public long RepackedWeightBytes => _cpuWeights.RepackedBytes;

    /// <summary>Non-null when GPU-side weights exceed available VRAM.</summary>
    public string? VramWarning { get; }

    /// <summary>Number of transformer layers running on GPU.</summary>
    public int NumGpuLayers => _numGpuLayers;

    /// <summary>Debug: limit the number of transformer layers processed. 0 = all layers (default). -1 = skip all layers.</summary>
    internal int DebugMaxLayers { get; set; }

    private HybridTransformerModel(
        ModelConfig config, CudaWeights gpuWeights, CudaForwardState gpuState,
        CudaStream stream, CudaCublasHandle cublas, CudaContext context,
        CudaKernels kernels, TransformerWeights cpuWeights, TransformerForwardState cpuState,
        ComputeThreadPool? threadPool, bool ownsPool, GgufFile? gguf,
        int numGpuLayers, int deviceId, float ropeTheta, int ropeDim,
        int gpuRopeType, RoPEType cpuRopeType, int? slidingWindowSize,
        string? vramWarning)
    {
        Config = config;
        _gpuWeights = gpuWeights;
        _gpuState = gpuState;
        _stream = stream;
        _cublas = cublas;
        _context = context;
        _kernels = kernels;
        _cpuWeights = cpuWeights;
        _cpuState = cpuState;
        _threadPool = threadPool;
        _ownsThreadPool = ownsPool;
        _gguf = gguf;
        _numGpuLayers = numGpuLayers;
        _deviceId = deviceId;
        _ropeTheta = ropeTheta;
        _ropeDim = ropeDim;
        _gpuRopeType = gpuRopeType;
        _cpuRopeType = cpuRopeType;
        _slidingWindowSize = slidingWindowSize;
        _isMuse = config.MuseGlimmer is not null;
        _legacyDecodeGemv = HybridSplitPolicy.UseLegacyDecodeGemv(config, LegacyDecodeGemv);
        if (_isMuse && !_kernels.HasMuseGlimmerKernels)
            throw new InvalidOperationException("Muse Glimmer on the hybrid host needs muse_glimmer.ptx.");
        VramWarning = vramWarning;
        // #1851: a Granite attention multiplier that folds into RoPE (TwIL-8B). The GPU half gets it from the RoPE mscale
        // (CudaWeights); the CPU tail's attention kernels hard-code 1/sqrt(headDim), so Q is pre-scaled there, as on the CPU host.
        _cpuQPrescale = config.GraniteScalarsFoldIntoRope
            ? config.AttentionScoreScale(config.HeadDim) * MathF.Sqrt(config.HeadDim)
            : 1f;

        // Initial transfer buffer for decode (1 token)
        _fp16TransferCapacity = config.HiddenSize;
        _fp16TransferBuffer = (nint)NativeMemory.AlignedAlloc(
            (nuint)(_fp16TransferCapacity * sizeof(ushort)), 64);
    }

    /// <summary>
    /// Loads a hybrid transformer model from an opened GGUF file.
    /// </summary>
    /// <param name="gguf">Opened GGUF file (must remain alive for model lifetime).</param>
    /// <param name="config">Model configuration extracted from GGUF metadata.</param>
    /// <param name="numGpuLayers">Number of layers to run on GPU (must be &gt; 0 and &lt; config.NumLayers).</param>
    /// <param name="deviceId">GPU device ordinal (0-based).</param>
    /// <param name="threading">CPU threading configuration for CPU-side layers.</param>
    public static HybridTransformerModel LoadFromGguf(
        GgufFile gguf, ModelConfig config, int numGpuLayers,
        int deviceId, ThreadingConfig threading)
    {
        CudaTransformerModel.RejectGemmaForCompositeHost(config, nameof(HybridTransformerModel), allowFoldedGraniteScalars: true, allowMuseGlimmer: true);
        if (numGpuLayers <= 0 || numGpuLayers >= config.NumLayers)
            throw new ArgumentOutOfRangeException(nameof(numGpuLayers),
                $"numGpuLayers must be between 1 and {config.NumLayers - 1} for hybrid mode. " +
                $"Use TransformerModel for pure CPU or CudaTransformerModel for pure GPU.");

        // 1. Load CPU weights (mmap references only). #383: this is created before any GPU
        // resource, so a failure below must dispose it explicitly — it isn't reachable from
        // any partially-built model instance.
        var cpuWeights = TransformerWeights.LoadFromGguf(gguf, config, allowMuseGlimmerCpu: config.MuseGlimmer is not null);
        try
        {
            cpuWeights.RepackWeights();

            // #484: validate the PTX deployment BEFORE any CUDA resource exists. A bad or
            // incomplete ptxDir is by far the most common way this factory throws, and doing the
            // check up front means it can no longer orphan a context/stream/cuBLAS handle,
            // whatever the unwind path does (see CudaKernels.ResolveAndValidatePtxDirectory).
            string ptxDir = CudaKernels.ResolveAndValidatePtxDirectory(null);

            // 2. Initialize CUDA. Context creation cannot leak on its own throw (nothing
            // allocated yet), so it stays outside the inner try/catch — everything created
            // from here on is disposed on any failure before rethrowing.
            var context = CudaContext.Create(deviceId);
            CudaStream? stream = null;
            CudaCublasHandle? cublas = null;
            CudaKernels? kernels = null;
            CudaWeights? gpuWeights = null;
            CudaForwardState? gpuState = null;
            TransformerForwardState? cpuState = null;
            ComputeThreadPool? pool = null;
            try
            {
                stream = CudaStream.Create();
                cublas = CudaCublasHandle.Create();
                cublas.SetStream(stream);

                kernels = new CudaKernels(ptxDir);

                // 3. Upload only GPU layers to VRAM. #1851: admitted first, like the whole-model load (#1848), so a --gpu-layers N
                //    that does not fit is refused with the numbers instead of being backed by shared system memory.
                var (estLayers, estEmbedding, _) = CudaAutoSplit.EstimateWeightBytes(gguf, config, kernels);
                // #2411/#2538: where the policy says so the table stays in the host mmap (Muse Glimmer by default; never a type the gather cannot decode).
                bool deviceEmbed = HybridSplitPolicy.UseDeviceEmbeddingTable(config, cpuWeights.TokenEmbedQuantType, DeviceEmbeddingTable);
                long gpuWeightBytes = deviceEmbed ? estEmbedding : 0;
                for (int l = 0; l < numGpuLayers; l++) gpuWeightBytes += estLayers[l];
                CudaAdmission.EnsureFits($"model weights for {numGpuLayers} of {config.NumLayers} GPU layers (~{gpuWeightBytes >> 20} MiB)",
                    gpuWeightBytes, remedies: GpuLayersRemedies);
                gpuWeights = CudaWeights.LoadFromGguf(cpuWeights, config, kernels, stream.Handle, numGpuLayers, skipTokenEmbed: !deviceEmbed);

                // 4. VRAM estimation and warning
                string? vramWarning = null;
                if (CudaDriverApi.cuMemGetInfo_v2(out nuint freeAfter, out nuint totalVram) == 0
                    && totalVram > 0)
                {
                    // Rough check: if less than 10% free after loading, warn
                    double freePercent = (double)freeAfter / totalVram;
                    if (freePercent < 0.10)
                    {
                        long freeMb = (long)freeAfter / (1024 * 1024);
                        long totalMb = (long)totalVram / (1024 * 1024);
                        vramWarning = $"VRAM nearly full after loading {numGpuLayers}/{config.NumLayers} layers " +
                                      $"({freeMb}/{totalMb} MB free). Consider reducing --gpu-layers.";
                    }
                }

                // 5. GPU scratch buffers. BitNet's residual stream exceeds FP16 range in deep
                //    layers, so it carries the residual in FP32 (overflow→NaN otherwise). Mirrors
                //    CudaTransformerModel.LoadFromGguf.
                gpuState = new CudaForwardState(
                    config.HiddenSize, config.NumAttentionHeads, config.NumKvHeads,
                    config.HeadDim, config.IntermediateSize, config.VocabSize,
                    useFp32Residual: config.Architecture == DotLLM.Core.Configuration.Architecture.BitNet,
                f32Activations: false);   // #2411: the split host reads no F32 activation twin (only ResidualF32, for BitNet), so none is allocated or planned for

                // 6. CPU scratch buffers (with RoPE tables)
                int ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
                if (ropeDim == 0) ropeDim = config.HeadDim;
                float ropeTheta = config.RoPEConfig?.Theta ?? 10000.0f;
                RoPEType cpuRopeType = config.RoPEConfig?.Type ?? RoPEType.Norm;
                // Translate the public RoPEType enum (Norm=0, NeoX=2) to the CUDA
                // kernel's encoding (Norm=0, NeoX=1). The CPU half of this hybrid
                // model still consumes the enum directly via cpuRopeType; only the
                // GPU dispatch needs the kernel-side integer encoding.
                int gpuRopeType = CudaKernels.ToCudaRopeType(cpuRopeType);

                cpuState = new TransformerForwardState(
                    config.HiddenSize, config.NumAttentionHeads, config.NumKvHeads,
                    config.HeadDim, config.IntermediateSize, config.VocabSize,
                    config.MaxSequenceLength, ropeDim, ropeTheta,
                    ropeFreqFactors: DotLLM.Models.Architectures.DenseRopeFreqFactors.Select(config, cpuWeights.RopeFreqFactors, ropeDim));

                // 7. ComputeThreadPool for CPU layers
                if (threading.IsParallel)
                {
                    int effectiveThreads = threading.EffectiveThreadCount;
                    if (threading.EnableNumaPinning || threading.EnablePCorePinning)
                    {
                        var topology = NumaTopology.Detect();
                        if (threading.EnablePCorePinning && topology.IsHybrid)
                            effectiveThreads = Math.Min(effectiveThreads, topology.PerformanceCoreIds.Count);
                        pool = new ComputeThreadPool(effectiveThreads, topology, threading);
                    }
                    else
                    {
                        pool = new ComputeThreadPool(effectiveThreads, topology: null, threading);
                    }
                }

                return new HybridTransformerModel(
                    config, gpuWeights, gpuState, stream, cublas, context, kernels,
                    cpuWeights, cpuState, pool, ownsPool: pool is not null, gguf,
                    numGpuLayers, deviceId, ropeTheta, ropeDim, gpuRopeType, cpuRopeType,
                    config.SlidingWindowSize, vramWarning);
            }
            catch
            {
                // #383 review follow-up: ComputeThreadPool.Dispose() joins worker threads and can
                // itself throw — that would replace the original exception (the reason we're in
                // this catch at all) with an unrelated teardown failure, losing the real
                // diagnostic. Swallow it, same as the stream-drain guard elsewhere in this file.
                try { pool?.Dispose(); } catch { /* don't mask the original exception */ }
                cpuState?.Dispose();
                gpuState?.Dispose();
                gpuWeights?.Dispose();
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
        catch
        {
            // #383 review follow-up: TransformerWeights.Dispose() releases host allocations and
            // can itself throw — see the ComputeThreadPool.Dispose() note above for why this must
            // not be allowed to replace the original exception.
            try { cpuWeights.Dispose(); } catch { /* don't mask the original exception */ }
            throw;
        }
    }

    /// <summary>
    /// Test-only factory that wires a hybrid CPU/GPU model around an already-built
    /// <see cref="TransformerWeights"/> bundle — used by synthetic parity fixtures
    /// that do not have a GGUF file. Mirrors
    /// <see cref="CudaTransformerModel.BuildFromPrebuiltWeights(TransformerWeights, ModelConfig, int, string?)"/>
    /// and the production <see cref="LoadFromGguf"/> path on every plumbing step
    /// (RepackWeights, CudaWeights.LoadFromGguf, RoPE-type translation via
    /// <see cref="CudaKernels.ToCudaRopeType"/>, CPU/GPU scratch buffers); the
    /// only differences are: no GGUF anchor (the model carries <c>null</c> for
    /// the gguf reference) and no VRAM-availability warning emission.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Ownership: caller retains the underlying host F32 weight allocations. The
    /// model's <see cref="Dispose"/> still calls <c>_cpuWeights.Dispose()</c> —
    /// for synthetic fixtures that pass an empty <c>ownedAllocations</c> list to
    /// <see cref="TransformerWeights.CreateFromSafetensors"/> this is benign
    /// (double-Dispose only nulls the already-nulled <c>RepackedLayers</c>),
    /// mirroring the contract of
    /// <see cref="CudaTransformerModel.BuildFromPrebuiltWeights(TransformerWeights, ModelConfig, int, string?)"/>.
    /// </para>
    /// </remarks>
    /// <param name="cpuWeights">Already-built weight bundle (host F32 pointers OK).</param>
    /// <param name="config">Matching model configuration.</param>
    /// <param name="numGpuLayers">Number of layers to run on GPU (must be &gt; 0 and &lt; <c>config.NumLayers</c>).</param>
    /// <param name="deviceId">GPU device ordinal (0-based).</param>
    /// <param name="threading">CPU threading configuration for CPU-side layers. Null → <see cref="ThreadingConfig.SingleThreaded"/>.</param>
    /// <param name="ptxDir">Directory containing compiled PTX files. Null auto-detects.</param>
    internal static HybridTransformerModel BuildFromPrebuiltWeights(
        TransformerWeights cpuWeights, ModelConfig config, int numGpuLayers,
        int deviceId = 0, ThreadingConfig? threading = null, string? ptxDir = null)
    {
        ArgumentNullException.ThrowIfNull(cpuWeights);
        ArgumentNullException.ThrowIfNull(config);
        CudaTransformerModel.RejectGemmaForCompositeHost(config, nameof(HybridTransformerModel), allowFoldedGraniteScalars: true, allowMuseGlimmer: true);
        if (numGpuLayers <= 0 || numGpuLayers >= config.NumLayers)
            throw new ArgumentOutOfRangeException(nameof(numGpuLayers),
                $"numGpuLayers must be between 1 and {config.NumLayers - 1} for hybrid mode. " +
                $"Use TransformerModel for pure CPU or CudaTransformerModel for pure GPU.");

        ThreadingConfig effectiveThreading = threading ?? ThreadingConfig.SingleThreaded;

        // 1. Repack CPU weights — idempotent for F32/F16 (TryRepack returns
        //    default for non-block-structured types), so safe even if the same
        //    TransformerWeights instance has already been threaded through
        //    TransformerModel.BuildFromPrebuiltWeights earlier in the test.
        cpuWeights.RepackWeights();

        // 2. Initialize CUDA — mirror LoadFromGguf in every step except the
        //    PTX dir defaulting (caller-supplied for parity tests so the test
        //    can locate native/ptx/ from its output directory). #383: context creation
        //    cannot leak on its own throw (nothing allocated yet), so it stays outside the
        //    try/catch — everything created from here on is disposed on any failure before
        //    rethrowing. `cpuWeights` is caller-owned (see this method's doc) — never disposed
        //    here. #484: the PTX deployment is validated BEFORE the context exists, so a bad or
        //    incomplete ptxDir — the most common way this factory throws — can no longer orphan
        //    a context/stream/cuBLAS handle whatever the unwind path does.
        ptxDir = CudaKernels.ResolveAndValidatePtxDirectory(ptxDir);
        var context = CudaContext.Create(deviceId);
        CudaStream? stream = null;
        CudaCublasHandle? cublas = null;
        CudaKernels? kernels = null;
        CudaWeights? gpuWeights = null;
        CudaForwardState? gpuState = null;
        TransformerForwardState? cpuState = null;
        ComputeThreadPool? pool = null;
        try
        {
            stream = CudaStream.Create();
            cublas = CudaCublasHandle.Create();
            cublas.SetStream(stream);

            kernels = new CudaKernels(ptxDir);

            // 3. Upload only GPU layers to VRAM
            gpuWeights = CudaWeights.LoadFromGguf(cpuWeights, config, kernels, stream.Handle, numGpuLayers,
                skipTokenEmbed: !HybridSplitPolicy.UseDeviceEmbeddingTable(config, cpuWeights.TokenEmbedQuantType, DeviceEmbeddingTable));

            // 4. Skip the VRAM-pressure warning — synthetic fixtures are tiny and
            //    the cuMemGetInfo probe would just clutter the test output.

            // 5. GPU scratch buffers. BitNet's residual stream exceeds FP16 range in deep
            //    layers, so it carries the residual in FP32 (overflow→NaN otherwise). Mirrors
            //    CudaTransformerModel.LoadFromGguf / the production LoadFromGguf above.
            gpuState = new CudaForwardState(
                config.HiddenSize, config.NumAttentionHeads, config.NumKvHeads,
                config.HeadDim, config.IntermediateSize, config.VocabSize,
                useFp32Residual: config.Architecture == DotLLM.Core.Configuration.Architecture.BitNet,
                f32Activations: false);   // #2411: the split host reads no F32 activation twin (only ResidualF32, for BitNet), so none is allocated or planned for

            // 6. CPU scratch buffers (with RoPE tables)
            int ropeDim = config.RoPEConfig?.DimensionCount ?? config.HeadDim;
            if (ropeDim == 0) ropeDim = config.HeadDim;
            float ropeTheta = config.RoPEConfig?.Theta ?? 10000.0f;
            RoPEType cpuRopeType = config.RoPEConfig?.Type ?? RoPEType.Norm;
            // Translate the public RoPEType enum (Norm=0, NeoX=2) to the CUDA
            // kernel's encoding (Norm=0, NeoX=1). Same translation site as
            // LoadFromGguf — fixed in #36; the parity test built on top of this
            // factory pins that fix for the hybrid split.
            int gpuRopeType = CudaKernels.ToCudaRopeType(cpuRopeType);

            cpuState = new TransformerForwardState(
                config.HiddenSize, config.NumAttentionHeads, config.NumKvHeads,
                config.HeadDim, config.IntermediateSize, config.VocabSize,
                config.MaxSequenceLength, ropeDim, ropeTheta,
                    ropeFreqFactors: DotLLM.Models.Architectures.DenseRopeFreqFactors.Select(config, cpuWeights.RopeFreqFactors, ropeDim));

            // 7. ComputeThreadPool for CPU layers — mirror the LoadFromGguf branch
            if (effectiveThreading.IsParallel)
            {
                int effectiveThreads = effectiveThreading.EffectiveThreadCount;
                if (effectiveThreading.EnableNumaPinning || effectiveThreading.EnablePCorePinning)
                {
                    var topology = NumaTopology.Detect();
                    if (effectiveThreading.EnablePCorePinning && topology.IsHybrid)
                        effectiveThreads = Math.Min(effectiveThreads, topology.PerformanceCoreIds.Count);
                    pool = new ComputeThreadPool(effectiveThreads, topology, effectiveThreading);
                }
                else
                {
                    pool = new ComputeThreadPool(effectiveThreads, topology: null, effectiveThreading);
                }
            }

            return new HybridTransformerModel(
                config, gpuWeights, gpuState, stream, cublas, context, kernels,
                cpuWeights, cpuState, pool, ownsPool: pool is not null, gguf: null,
                numGpuLayers, deviceId, ropeTheta, ropeDim, gpuRopeType, cpuRopeType,
                config.SlidingWindowSize, vramWarning: null);
        }
        catch
        {
            // #383 review follow-up: see LoadFromGguf's identical guard above — Dispose() joining
            // worker threads can itself throw, which must not replace the original exception.
            try { pool?.Dispose(); } catch { /* don't mask the original exception */ }
            cpuState?.Dispose();
            gpuState?.Dispose();
            gpuWeights?.Dispose();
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

    /// <summary>Remedies for a <c>--gpu-layers N</c> whose weights do not fit (#1851).</summary>
    internal const string GpuLayersRemedies =
        "Lower --gpu-layers, let dotllm choose the count with --gpu-layers auto, use a smaller quantization, or free GPU memory";

    /// <summary>KV storage type of the CPU tail (#1851): Q8_0 blocks, read in place by the CPU attention (rule 1: no FP32 KV).</summary>
    internal const KvCacheDType CpuTailKvDType = KvCacheDType.Q8_0;

    /// <summary>
    /// Whether the CPU tail can store Q8_0 for this head dimension (#1851): a Q8_0 block must not straddle two heads, because the
    /// quantized attention decodes one head at a time. Otherwise the tail is F16 (<see cref="HybridF16TailKvCache"/>), never FP32.
    /// </summary>
    public static bool TailUsesQ8_0(int headDim) => headDim % QuantFormat.LegacyGroupSize == 0;

    /// <summary>
    /// Whether the compacting ring can be used for this model (#2428): the CPU half's ring is a Q8_0 <see cref="QuantizedKvCache"/>, which needs
    /// <see cref="TailUsesQ8_0"/>. A Muse model whose head_dim is not a multiple of 32 keeps full-history rows on both halves (F16 tail) instead of
    /// handing the quantized attention a half block (which threw on a worker thread and killed the process).
    /// </summary>
    internal static bool CanCompactMuseWindows(bool isMuse, bool compactRequested, int headDim)
        => isMuse && compactRequested && TailUsesQ8_0(headDim);

    /// <summary>Test control (#1851): the pre-#1851 FP32 tail KV, to separate the Q8_0 tail's error from the split's.</summary>
    internal HybridKvCache CreateKvCacheWithF32TailForTests(int maxSeqLen)
    {
        _context.MakeCurrent();
        return new HybridKvCache(
            new CudaKvCache(_numGpuLayers, Config.NumKvHeads, Config.HeadDim, maxSeqLen),
            new SimpleKvCache(Config.NumLayers - _numGpuLayers, Config.NumKvHeads, Config.HeadDim, maxSeqLen),
            _numGpuLayers);
    }

    /// <summary>
    /// Creates a <see cref="HybridKvCache"/> for this model: F16 device KV for the GPU layers and Q8_0 host KV for the CPU tail
    /// (#1851; the tail was an FP32 <see cref="SimpleKvCache"/>, 4x the bytes, against rule 1).
    /// </summary>
    public HybridKvCache CreateKvCache(int maxSeqLen) => CreateKvCache(maxSeqLen, compactWindows: _isMuse);

    /// <summary>
    /// <see cref="CreateKvCache(int)"/> with the sliding-window rows of both halves compacted (#2428, <c>docs/KV_CACHE.md</c> "Muse Glimmer ring contract"):
    /// the GPU head is a <see cref="CudaKvCache"/> and the CPU tail a <see cref="QuantizedKvCache"/> over the matching slice of the model's windowed geometry.
    /// <paramref name="compactWindows"/> false keeps full-history rows on both halves (the test control).
    /// </summary>
    internal HybridKvCache CreateKvCache(int maxSeqLen, bool compactWindows)
    {
        _context.MakeCurrent();
        if (CanCompactMuseWindows(_isMuse, compactWindows, Config.HeadDim))
        {
            var geom = Core.Attention.KvGeometry.FromConfig(Config, compactSlidingWindows: true);
            var gpuRing = new CudaKvCache(geom.Slice(0, _numGpuLayers), maxSeqLen, _context);
            try
            {
                var tailRing = new QuantizedKvCache(geom.Slice(_numGpuLayers, Config.NumLayers - _numGpuLayers), maxSeqLen, CpuTailKvDType, CpuTailKvDType, windowSize: 0);
                return new HybridKvCache(gpuRing, tailRing, _numGpuLayers);
            }
            catch { gpuRing.Dispose(); throw; }
        }
        var gpu = new CudaKvCache(_numGpuLayers, Config.NumKvHeads, Config.HeadDim, maxSeqLen);
        try
        {
            int tailLayers = Config.NumLayers - _numGpuLayers;
            IKvCache tail;
            if (TailUsesQ8_0(Config.HeadDim))
            {
                tail = new QuantizedKvCache(tailLayers, Config.NumKvHeads, Config.HeadDim, maxSeqLen, CpuTailKvDType, CpuTailKvDType, windowSize: 0);
            }
            else
            {
                // TODO(#1870): temporary F16 fallback for head_dim % 32 != 0; remove when quantized KV supports it
                if (Interlocked.Exchange(ref _f16TailLogged, 1) == 0)
                {
                    long stride = (long)Config.NumKvHeads * Config.HeadDim;
                    long f16 = 2 * tailLayers * stride * sizeof(ushort);
                    long q8 = 2 * tailLayers * (stride / QuantFormat.LegacyGroupSize) * QuantFormat.Q8_0BlockBytes;
                    Console.Error.WriteLine($"[dotllm] CPU-tail KV is F16, not q8_0: head_dim {Config.HeadDim} is not a multiple of " +
                        $"{QuantFormat.LegacyGroupSize} ({f16} bytes per token over {tailLayers} tail layers, ~{q8} at q8_0). Temporary; see #1870.");
                }
                tail = new HybridF16TailKvCache(tailLayers, Config.NumKvHeads, Config.HeadDim, maxSeqLen);
            }
            return new HybridKvCache(gpu, tail, _numGpuLayers);
        }
        catch
        {
            gpu.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    /// <remarks>Every forward returns the last position's row alone (#2030).</remarks>
    public int MaxAllRowLogitsLength => 1;

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => Forward(tokenIds, positions, deviceId, kvCache: null);

    /// <summary>Frees the staged factors of adapters the registry released (#2143); a no-op inside an adapter forward.</summary>
    /// <remarks>#2143: frees what this model staged for adapters the registry released; called by the server under the model's gate when an adapter goes,
    /// so an idle model (or one serving only base requests) does not hold a deleted adapter's device memory.</remarks>
    public void DrainReleasedLoraAdapters()
    {
        if (_loraReleased is not { IsEmpty: false } || _currentAdapter is not null) return;
        _context.MakeCurrent();
        DrainReleasedLora();
    }

    private void DrainReleasedLora()
    {
        while (_loraReleased is not null && _loraReleased.TryTake(out var released))
        {
            if (DotLLM.Core.Lora.LoraAdapterLifetime.SameAdapter(_cudaLora?.Source, released)) { _cudaLora!.Dispose(); _cudaLora = null; }
            _modelSite?.Release(released);
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Implements <see cref="IModel"/>'s default 5-arg overload. When
    /// <paramref name="adapter"/> is null this delegates to the 4-arg
    /// <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>,
    /// reproducing the adapter-less forward byte-for-byte. Otherwise it stages the
    /// adapter onto the GPU (identity-cached on <see cref="CudaLoraWeights.Source"/>),
    /// then runs the 4-arg forward with <see cref="_currentAdapter"/> set so the GPU
    /// layer loop applies the per-projection delta. The CPU-phase delta is added by a
    /// separate task; the GPU-phase delta lands here.
    /// </remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ILoraAdapter? adapter)
    {
        if (adapter is null)
            return Forward(tokenIds, positions, deviceId, kvCache); // byte-equivalent
        // Validated BEFORE the zero-scale shortcut (#2131 review): an adapter this model cannot run is refused at weight 0 too, never silently accepted.
        DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, nameof(HybridTransformerModel), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // layer-site DoRA stays refused (#2375); the two model sites apply it (#2333)
        if (!adapter.IsCompatible(Config))
            throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' is not compatible with the loaded model (layer count, hidden size, or per-projection dimensions mismatch).");
        if (!LoraOwnershipGuardDisabled) KvAdapterOwnership.Require(kvCache, KvAdapterOwnership.Applied(adapter), positions);   // #2359: before the adapter is staged
        if (LoraScale.IsZero(adapter))
            return Forward(tokenIds, positions, deviceId, kvCache); // a zero-scale delta would still turn -0 into +0 (#2131): the base forward is bit-identical

        // #2332: the embedding and LM-head sites are applied (the GPU embedding rows / the CPU head); both are admitted once, by shape, with the per-layer check below.
        if (DotLLM.Core.Lora.LoraModelSites.HasModelEntries(adapter)) LoraModelSites.Require(adapter, nameof(HybridTransformerModel), Config.VocabSize, Config.HiddenSize, ModelSiteSupport.BothWithDora);
        _context.MakeCurrent();
        // #2143: a staged adapter the registry has since released is freed here, on this model's thread (LoraAdapterLifetime).
        if (_loraReleased is { IsEmpty: false }) DrainReleasedLora();
        if (LoraModelSites.Embedding(adapter) is not null || adapter.HasDora)
        {
            _modelSite ??= new CudaModelSiteLora(_kernels) { DoraTables = CudaModelSiteLora.TablesFromCpu(_cpuWeights) };
            _modelSite.RequireKernels(nameof(HybridTransformerModel), f16Activations: true);
            _modelSite.EnsureDora(adapter);   // #2333: g from the host tables, before anything is enqueued
            _modelSite.Stage(adapter, tokenIds.Length);   // admitted against free VRAM before anything is enqueued
            _loraReleased?.Watch(adapter);
        }
        // #2143: grow the rank scratch first (admitted, allocate-then-free: a refusal leaves the previous adapter staged and usable), then replace a different adapter's
        // factors, forgetting the old ones BEFORE staging so a staging failure leaves no adapter staged rather than a disposed one whose Source still matches.
        _gpuState.EnsureLoraRank(adapter.Rank);
        if (!ReferenceEquals(_cudaLora?.Source, adapter))
        {
            var old = _cudaLora;
            _cudaLora = null;
            old?.Dispose();
            try { _cudaLora = CudaLoraWeights.Stage(adapter, Config, _kernels, _stream.Handle); }
            catch
            {
                _gpuState.NoteNoActiveAdapter();   // a refused / failed staging must not size (or refuse) the next regrow with this adapter's rank
                throw;
            }
            _loraReleased?.Watch(adapter);
        }

        _currentAdapter = adapter;
        try
        {
            return Forward(tokenIds, positions, deviceId, kvCache);
        }
        finally
        {
            _currentAdapter = null;
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// SYNC WARNING: The GPU phase (layers 0..N-1) replicates logic from
    /// CudaTransformerModel.Forward and the CPU phase (layers N..L-1) replicates logic
    /// from TransformerModel.Forward. Bug fixes to attention, FFN, or norm logic may
    /// need to be applied in all three locations.
    /// </remarks>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache)
    {
        DrainReleasedLoraAdapters();   // #2143: a released adapter's staged copy goes under base-only traffic too (no-op inside an adapter forward)
        // #2359: the cache holds adapter-dependent K/V on both halves: bound to the adapter that wrote it before anything of this forward touches it (position 0 rebinds).
        // _currentAdapter is set only for an APPLIED adapter (a zero-scale one runs the base forward).
        if (!LoraOwnershipGuardDisabled) KvAdapterOwnership.Bind(kvCache, _currentAdapter, positions);
        _context.MakeCurrent();
        int maxSeq = Config.MaxSequenceLength;
        for (int i = 0; i < positions.Length; i++)
        {
            if ((uint)positions[i] >= (uint)maxSeq)
                throw new ArgumentOutOfRangeException(nameof(positions),
                    $"Position {positions[i]} at index {i} exceeds max sequence length {maxSeq}.");
        }

        int seqLen = tokenIds.Length;
        int hiddenSize = Config.HiddenSize;
        int numHeads = Config.NumAttentionHeads;
        int numKvHeads = Config.NumKvHeads;
        int headDim = Config.HeadDim;
        int intermediateSize = Config.IntermediateSize;
        int vocabSize = Config.VocabSize;
        int kvStride = numKvHeads * headDim;
        float eps = Config.NormEpsilon;
        int h = sizeof(ushort); // FP16 element size

        int totalLayers = Config.NumLayers;
        int numLayers = DebugMaxLayers switch
        {
            < 0 => 0,
            0 => totalLayers,
            _ => Math.Min(DebugMaxLayers, totalLayers)
        };

        int gpuLayers = Math.Min(_numGpuLayers, numLayers);
        int cpuLayers = numLayers - gpuLayers;

        var hybridKvCache = kvCache as HybridKvCache;

        // ═══════════════════════════════════════════════════
        //  PHASE 1: GPU — Embedding + Layers 0..gpuLayers-1
        // ═══════════════════════════════════════════════════

        nint s = _stream.Handle;
        nint cublasH = _cublas.Handle;

        // BitNet's residual stream exceeds FP16's ~65504 ceiling in deep layers, so it
        // carries the residual in FP32 (overflow→NaN/zero logits otherwise). Mirrors
        // CudaTransformerModel.Forward. ResidualF32 is always allocated, so isBitNet gates.
        bool isBitNet = Config.Architecture == DotLLM.Core.Configuration.Architecture.BitNet;
        bool fp32Res = _gpuState.ResidualF32 != 0 && isBitNet;

        if (_currentAdapter is null) _gpuState.NoteNoActiveAdapter();   // #2131 review: base traffic gives a large adapter's LoRA columns back at this regrow
        _gpuState.EnsureCapacity(seqLen);

        // 1. Upload tokenIds + positions
        fixed (int* tokenPtr = tokenIds)
            CudaDriverApi.cuMemcpyHtoD_v2(_gpuState.TokenIdsDevice, (nint)tokenPtr,
                (nuint)(seqLen * sizeof(int))).ThrowOnError();
        fixed (int* posPtr = positions)
            CudaDriverApi.cuMemcpyHtoD_v2(_gpuState.PositionsDevice, (nint)posPtr,
                (nuint)(seqLen * sizeof(int))).ThrowOnError();

        long profT0 = s_profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        int profBase = seqLen == 1 ? 0 : 4;

        // 2. Embedding rows → FP16 HiddenState: gathered on the device from the uploaded table, or (#2411, the default) dequantized on the host from
        //    the mmap'd table and uploaded as F16 rows, so the table takes no device memory.
        if (_gpuWeights.TokenEmbedDevice != 0)
            _kernels.LaunchEmbeddingLookup(
                _gpuWeights.TokenEmbedDevice, _gpuWeights.TokenEmbedQuantType,
                _gpuState.TokenIdsDevice, _gpuState.HiddenState,
                seqLen, hiddenSize, s);
        else if (gpuLayers > 0)
            UploadHostEmbeddingRows(tokenIds, hiddenSize);
        // #2332: embedding LoRA on the F16 rows, before the residual copy and the first norm read them (no-op without an adapter / the site / at scale 0).
        if (_currentAdapter is not null)
            _modelSite?.ApplyEmbedding(_modelSite.Lookup(_currentAdapter), _gpuState.TokenIdsDevice, _gpuState.HiddenState, hiddenIsF16: true, seqLen, s);
        // Muse Glimmer (#2424): unscaled, weightless RMS-norm of the embedding row (a unit gain here), as CudaTransformerModel does.
        if (_isMuse && gpuLayers > 0)
            _kernels.LaunchRmsNorm(_gpuState.HiddenState, _gpuWeights.MuseEmbedUnitGain, _gpuState.HiddenState, hiddenSize, eps, seqLen, s);

        // 3. Layer 0 setup: copy hidden→residual, RmsNorm→NormOutput
        long hiddenBytes = (long)seqLen * hiddenSize * h;

        if (gpuLayers > 0)
        {
            // BitNet carries the residual in FP32 (widen the FP16 embedding into ResidualF32).
            if (fp32Res)
                _kernels.LaunchCopyF16ToF32(_gpuState.HiddenState, _gpuState.ResidualF32, seqLen * hiddenSize, s);
            else
                CudaDriverApi.cuMemcpyDtoDAsync_v2(_gpuState.Residual, _gpuState.HiddenState,
                    (nuint)hiddenBytes, s).ThrowOnError();
            _kernels.LaunchRmsNorm(_gpuState.HiddenState, _gpuWeights.Layers[0].AttnNormWeight,
                _gpuState.NormOutput, hiddenSize, eps, seqLen, s);
        }

        // 4. GPU layer loop
        for (int layer = 0; layer < gpuLayers; layer++)
        {
            ref readonly var lw = ref _gpuWeights.Layers[layer];

            // Per-layer window: gpt-oss alternates window/dense (pattern=2), Gemma-3 uses
            // pattern=6; uniform-window and no-window models resolve identically to the old
            // hoisted value. 0 = dense (kernel convention). Mirrors CPU GetLayerSlidingWindow.
            // `layer` is the absolute (global) index (GPU phase = global layers 0..gpuLayers-1).
            int slidingWindow = CudaSlidingWindowResolver.Resolve(
                Config.SlidingWindowSize, Config.SlidingWindowPattern,
                Config.PerLayerSlidingWindow, layer);

            // ── ATTENTION BLOCK ──
            ProjectGpu(lw.QQuant, lw.QQuantType, lw.Q, _gpuState.NormOutput, _gpuState.Q,
                lw.QOutputDim, lw.QInputDim, seqLen);
            ProjectGpu(lw.KQuant, lw.KQuantType, lw.K, _gpuState.NormOutput, _gpuState.K,
                lw.KOutputDim, lw.KInputDim, seqLen);
            ProjectGpu(lw.VQuant, lw.VQuantType, lw.V, _gpuState.NormOutput, _gpuState.V,
                lw.VOutputDim, lw.VInputDim, seqLen);

            // Muse Glimmer (#2424): the attention output gate, computed on the normed layer input (consumed after attention).
            if (_isMuse)
                ProjectGpu(lw.AttnGateQuant, lw.AttnGateQuantType, lw.AttnGateF16, _gpuState.NormOutput, _gpuState.FfnGate,
                    lw.AttnGateOutputDim, lw.AttnGateInputDim, seqLen);
            // Gate LoRA (#2428): the delta joins the pre-sigmoid gate logits, where the merged-weights model has it (CudaTransformerModel, #2418).
            if (_isMuse && _currentAdapter is not null)
                ApplyLoraDeltaDeviceGpu(layer, "attn_gate", _gpuState.NormOutput, _gpuState.FfnGate, seqLen);

            if (lw.QBias != 0) _kernels.LaunchBiasAdd(_gpuState.Q, lw.QBias, lw.QOutputDim, seqLen, s);
            if (lw.KBias != 0) _kernels.LaunchBiasAdd(_gpuState.K, lw.KBias, lw.KOutputDim, seqLen, s);
            if (lw.VBias != 0) _kernels.LaunchBiasAdd(_gpuState.V, lw.VBias, lw.VOutputDim, seqLen, s);

            // LoRA delta (q/k/v): y += scale · (NormOutput · B) · A. Applied AFTER bias and
            // BEFORE QK-norm + RoPE — mirrors CudaTransformerModel.ApplyLoraDeltaDevice (M2)
            // and the CPU oracle (TransformerModel.cs). x = NormOutput (projection input),
            // y = Q/K/V. No-op for projections the adapter does not target (TryGet returns false).
            // `layer` is the absolute index (GPU phase = global layers 0..gpuLayers-1).
            if (_currentAdapter is not null)
            {
                ApplyLoraDeltaDeviceGpu(layer, "q_proj", _gpuState.NormOutput, _gpuState.Q, seqLen);
                ApplyLoraDeltaDeviceGpu(layer, "k_proj", _gpuState.NormOutput, _gpuState.K, seqLen);
                ApplyLoraDeltaDeviceGpu(layer, "v_proj", _gpuState.NormOutput, _gpuState.V, seqLen);
            }

            if (lw.QNormWeight != 0)
                _kernels.LaunchPerHeadRmsNorm(_gpuState.Q, lw.QNormWeight, eps, numHeads, headDim, seqLen, s);
            if (lw.KNormWeight != 0)
                _kernels.LaunchPerHeadRmsNorm(_gpuState.K, lw.KNormWeight, eps, numKvHeads, headDim, seqLen, s);

            // Dense-YaRN scaling (#366) rides on the weights bundle; (0, 1.0f) when inactive.
            if (!Config.IsNoRopeLayer(layer) || MuseGpuNopeAsRopeMutant)   // NoPE layers (Muse global layers) rotate nothing
                _kernels.LaunchRoPE(_gpuState.Q, _gpuState.K, _gpuState.PositionsDevice,
                    seqLen, numHeads, numKvHeads, headDim, _ropeDim, _ropeTheta, _gpuRopeType, s,
                    _gpuWeights.RopeYarnInvFreqDevice, _gpuWeights.RopeYarnMscale);

            // KV-cache update + Attention
            var gpuKvCache = hybridKvCache?.GpuCache;
            if (gpuKvCache != null)
            {
                gpuKvCache.UpdateDevice(_gpuState.K, _gpuState.V, positions, seqLen, layer, s);
                int rowBase = MuseHybridRowBaseMutant ? 0 : gpuKvCache.BaseOf(layer);   // compact ring (#2428): row 0 holds position rowBase
                int seqKv = gpuKvCache.CurrentLength - rowBase;
                // lw.AttnSinksDevice (#365): 0 unless the GGUF carried `attn_sinks.weight`, so this
                // is bit-identical for every model that has no sinks. See the else branch for why
                // this class cannot currently reach a sink-bearing model in practice.
                _kernels.LaunchAttention(_gpuState.Q, gpuKvCache.GetKeysPtr(layer),
                    gpuKvCache.GetValuesPtr(layer), _gpuState.AttnOutput,
                    seqLen, seqKv, numHeads, numKvHeads, headDim, positions[0] - rowBase, slidingWindow, s,
                    lw.AttnSinksDevice);
            }
            else
            {
                // gpt-oss (the model #365 targets) is MoE and this class has no MoE FFN branch, so
                // it cannot complete a valid forward here today. Sinks are plumbed anyway because
                // `attn_sinks.weight` loading is tensor-driven, not architecture-gated
                // (TransformerWeights.cs LoadOptionalBias) — a future DENSE sinks-bearing model
                // would run through this partial-offload path (`--gpu-layers N`) and would
                // otherwise drop its sinks silently, with no error.
                // NOTE: this class's CPU half (the Attention.Execute calls in the CPU layer loop)
                // is still sink-unaware — a pre-existing gap, out of scope here, analogous to the
                // #366 hybrid CPU-tail YaRN gap. A dense sinks model on this path would need that
                // fixed too before it were correct end to end.
                _kernels.LaunchAttention(_gpuState.Q, _gpuState.K, _gpuState.V, _gpuState.AttnOutput,
                    seqLen, seqLen, numHeads, numKvHeads, headDim, 0, slidingWindow, s,
                    lw.AttnSinksDevice);
            }

            if (_isMuse && !MuseGpuGateOffMutant)
                _kernels.LaunchSigmoidGateMulF16(_gpuState.AttnOutput, _gpuState.FfnGate, seqLen * numHeads * headDim, s);

            // Optional attention Sub-LN (BitNet): RMSNorm over the attention output before o_proj.
            if (lw.AttnSubNormWeight != 0)
                _kernels.LaunchRmsNorm(_gpuState.AttnOutput, lw.AttnSubNormWeight, _gpuState.AttnOutput,
                    numHeads * headDim, eps, seqLen, s);

            // O projection → NormOutput
            ProjectGpu(lw.OQuant, lw.OQuantType, lw.O, _gpuState.AttnOutput, _gpuState.NormOutput,
                lw.OOutputDim, lw.OInputDim, seqLen);
            if (lw.OBias != 0) _kernels.LaunchBiasAdd(_gpuState.NormOutput, lw.OBias, lw.OOutputDim, seqLen, s);

            // LoRA delta (o_proj): y += scale · (AttnOutput · B) · A. x = _gpuState.AttnOutput,
            // which holds the Sub-LN'd attention output when AttnSubNormWeight ran in place above —
            // the exact O-projection input the CPU oracle uses. y = NormOutput (the O output).
            // Applied after the O bias and BEFORE the fused residual add. Mirrors M2.
            if (_currentAdapter is not null)
                ApplyLoraDeltaDeviceGpu(layer, "o_proj", _gpuState.AttnOutput, _gpuState.NormOutput, seqLen);
            if (_isMuse)   // sandwich post-attention norm (epsilon 1e-8), before the residual add
                _kernels.LaunchRmsNorm(_gpuState.NormOutput, lw.PostAttnNormWeight, _gpuState.NormOutput, hiddenSize,
                    MuseGlimmerConfig.PostNormEpsilon, seqLen, s);

            // ── FUSED: attention residual + FFN norm ──
            // BitNet carries the residual in FP32 to avoid FP16 overflow.
            if (fp32Res)
                _kernels.LaunchFusedAddRmsNormF32Res(_gpuState.ResidualF32, _gpuState.NormOutput,
                    lw.FfnNormWeight, _gpuState.NormOutput, hiddenSize, eps, seqLen, s);
            else
                _kernels.LaunchFusedAddRmsNorm(_gpuState.Residual, _gpuState.NormOutput,
                    lw.FfnNormWeight, _gpuState.NormOutput, hiddenSize, eps, seqLen, s);

            // ── FFN BLOCK ──
            ProjectGpu(lw.GateQuant, lw.GateQuantType, lw.Gate, _gpuState.NormOutput, _gpuState.FfnGate,
                lw.GateOutputDim, lw.GateInputDim, seqLen);
            ProjectGpu(lw.UpQuant, lw.UpQuantType, lw.Up, _gpuState.NormOutput, _gpuState.FfnUp,
                lw.UpOutputDim, lw.UpInputDim, seqLen);

            if (lw.GateBias != 0) _kernels.LaunchBiasAdd(_gpuState.FfnGate, lw.GateBias, lw.GateOutputDim, seqLen, s);
            if (lw.UpBias != 0) _kernels.LaunchBiasAdd(_gpuState.FfnUp, lw.UpBias, lw.UpOutputDim, seqLen, s);

            // LoRA delta (gate/up): y += scale · (NormOutput · B) · A. x = NormOutput (FFN-normed
            // input), y = FfnGate/FfnUp (raw projection outputs). Applied after biases and BEFORE
            // the GLU activation below — mirrors M2 and the CPU oracle.
            if (_currentAdapter is not null)
            {
                ApplyLoraDeltaDeviceGpu(layer, "gate_proj", _gpuState.NormOutput, _gpuState.FfnGate, seqLen);
                ApplyLoraDeltaDeviceGpu(layer, "up_proj", _gpuState.NormOutput, _gpuState.FfnUp, seqLen);
            }

            // BitNet's relu(gate)²·up intermediate overflows FP16; fuse activation + Sub-LN RMSNorm
            // (kept in FP32) when the Sub-LN weight is present. See CudaTransformerModel for rationale.
            if (Config.ActivationFunction == ActivationFunction.ReluSquared && lw.FfnSubNormWeight != 0)
            {
                _kernels.LaunchReLU2GluRmsNorm(_gpuState.FfnGate, _gpuState.FfnUp, lw.FfnSubNormWeight,
                    _gpuState.SiluOutput, intermediateSize, eps, seqLen, s);
            }
            else
            {
                if (Config.ActivationFunction == ActivationFunction.ReluSquared)
                    _kernels.LaunchReLU2(_gpuState.FfnGate, _gpuState.FfnUp, _gpuState.SiluOutput,
                        intermediateSize, seqLen, s);
                else
                    _kernels.LaunchSwiGLU(_gpuState.FfnGate, _gpuState.FfnUp, _gpuState.SiluOutput,
                        intermediateSize, seqLen, s);

                if (lw.FfnSubNormWeight != 0)
                    _kernels.LaunchRmsNorm(_gpuState.SiluOutput, lw.FfnSubNormWeight, _gpuState.SiluOutput,
                        intermediateSize, eps, seqLen, s);
            }

            ProjectGpu(lw.DownQuant, lw.DownQuantType, lw.Down, _gpuState.SiluOutput, _gpuState.NormOutput,
                lw.DownOutputDim, lw.DownInputDim, seqLen);
            if (lw.DownBias != 0) _kernels.LaunchBiasAdd(_gpuState.NormOutput, lw.DownBias, lw.DownOutputDim, seqLen, s);

            // LoRA delta (down_proj): y += scale · (SiluOutput · B) · A. x = SiluOutput (the
            // post-GLU, possibly FFN-Sub-LN'd, down-projection input), y = NormOutput (down
            // output). Applied after the down bias and BEFORE the FFN residual add. Mirrors M2.
            if (_currentAdapter is not null)
                ApplyLoraDeltaDeviceGpu(layer, "down_proj", _gpuState.SiluOutput, _gpuState.NormOutput, seqLen);
            if (_isMuse)   // sandwich post-FFN norm
                _kernels.LaunchRmsNorm(_gpuState.NormOutput, lw.PostFfnNormWeight, _gpuState.NormOutput, hiddenSize,
                    MuseGlimmerConfig.PostNormEpsilon, seqLen, s);

            // ── FUSED: FFN residual + next layer setup ──
            if (layer < gpuLayers - 1)
            {
                // Not last GPU layer: FusedAddRmsNorm for next GPU layer.
                // BitNet carries the residual in FP32 to avoid FP16 overflow.
                ref readonly var nextLw = ref _gpuWeights.Layers[layer + 1];
                if (fp32Res)
                    _kernels.LaunchFusedAddRmsNormF32Res(_gpuState.ResidualF32, _gpuState.NormOutput,
                        nextLw.AttnNormWeight, _gpuState.NormOutput, hiddenSize, eps, seqLen, s);
                else
                    _kernels.LaunchFusedAddRmsNorm(_gpuState.Residual, _gpuState.NormOutput,
                        nextLw.AttnNormWeight, _gpuState.NormOutput, hiddenSize, eps, seqLen, s);
            }
            else
            {
                // Last GPU layer: add residual + FFN output. For BitNet, accumulate into the
                // FP32 residual (ResidualF32 holds the boundary-transfer source — the un-normed
                // residual the CPU phase resumes from — never truncated to FP16). For non-BitNet
                // the FP16 HiddenState is the boundary source (unchanged).
                if (fp32Res)
                    _kernels.LaunchAddF32F16(_gpuState.ResidualF32, _gpuState.NormOutput, _gpuState.ResidualF32,
                        seqLen * hiddenSize, s);
                else
                    _kernels.LaunchAdd(_gpuState.Residual, _gpuState.NormOutput, _gpuState.HiddenState,
                        seqLen * hiddenSize, s);
            }
        }

        // ═══════════════════════════════════════════════════
        //  PHASE 2: Boundary Transfer (GPU → CPU)
        // ═══════════════════════════════════════════════════

        if (gpuLayers > 0 && cpuLayers > 0)
        {
            _stream.Synchronize();
            if (s_profile) ProfMark(ref profT0, profBase);

            int transferElements = seqLen * hiddenSize;
            _cpuState.EnsureCapacity(seqLen);

            if (fp32Res)
            {
                // BitNet: the un-normalized residual at the boundary overflows FP16, so the last
                // GPU layer accumulated it into ResidualF32 (fix above). Transfer that FP32 buffer
                // straight into the host-side CPU hidden state — skip the FP16 buffer + conversion.
                CudaDriverApi.cuMemcpyDtoH_v2(_cpuState.HiddenState, _gpuState.ResidualF32,
                    (nuint)((long)transferElements * sizeof(float))).ThrowOnError();
            }
            else
            {
                // D2H: HiddenState [seqLen, hiddenSize] as FP16, then widen to FP32 CPU state.
                EnsureTransferCapacity(transferElements);
                long transferBytes = (long)transferElements * h;
                CudaDriverApi.cuMemcpyDtoH_v2(_fp16TransferBuffer, _gpuState.HiddenState,
                    (nuint)transferBytes).ThrowOnError();
                ConvertFp16ToFp32(_fp16TransferBuffer, _cpuState.HiddenState, transferElements);
            }
        }

        // ═══════════════════════════════════════════════════
        //  PHASE 3: CPU — Layers gpuLayers..totalLayers-1
        //           + Final Norm + LM Head
        // ═══════════════════════════════════════════════════

        if (cpuLayers > 0)
        {
            _cpuState.EnsureCapacity(seqLen);
            if (s_profile) ProfMark(ref profT0, profBase + 1);

            // Adaptive dispatch mode
            _threadPool?.SetDispatchMode(seqLen == 1 ? DispatchMode.SpinWait : DispatchMode.EventBased);

            float* hidden = (float*)_cpuState.HiddenState;
            float* residual = (float*)_cpuState.Residual;
            float* normOut = (float*)_cpuState.NormOutput;
            float* q = (float*)_cpuState.Q;
            float* k = (float*)_cpuState.K;
            float* v = (float*)_cpuState.V;
            float* attnOut = (float*)_cpuState.AttnOutput;
            float* ffnGate = (float*)_cpuState.FfnGate;
            float* ffnUp = (float*)_cpuState.FfnUp;
            float* siluOut = (float*)_cpuState.SiluOutput;
            float* logits = (float*)_cpuState.Logits;

            // If no GPU layers, we need to do embedding lookup on CPU
            if (gpuLayers == 0)
            {
                EmbeddingLookupCpu(tokenIds, hidden, hiddenSize);
                if (_isMuse)
                    for (int t = 0; t < seqLen; t++)
                        RmsNorm.ExecuteUnit(new Span<float>(hidden + t * hiddenSize, hiddenSize), eps, new Span<float>(hidden + t * hiddenSize, hiddenSize));
                if (_currentAdapter is not null) DotLLM.Models.Architectures.ModelSiteLora.AddEmbeddingRows(_currentAdapter, tokenIds, hidden, hiddenSize, _modelSite?.HostEmbeddingG(_currentAdapter) ?? 0);   // #2332
            }

            var repackedLayers = _cpuWeights.RepackedLayers;

            for (int layer = gpuLayers; layer < numLayers; layer++)
            {
                ref readonly var lw = ref _cpuWeights.Layers[layer];
                var rl = repackedLayers?[layer];
                int cpuCacheLayer = layer; // HybridKvCache handles remapping

                // When a LoRA adapter is active the F32 LoRA delta reads the normed
                // projection input (normOut for Q/K/V and gate/up). The fused
                // RmsNormQuantize decode fast-path skips materialising normOut (it
                // writes only the quantised bytes), so force the unfused (prefill-
                // style) path in both the attention and FFN blocks below — exactly
                // as TransformerModel does. Adapter-less path keeps the fused fast
                // path → byte-identical to the 4-arg Forward.
                bool adapterActive = _currentAdapter is not null || _isMuse;   // Muse: the gate GEMM reads the materialised normOut
                int? layerWindow = _isMuse && !MuseCpuGlobalWindowMutant ? Config.SlidingWindowOf(layer) : _slidingWindowSize;

                // a. Copy hiddenState → residual
                new Span<float>(hidden, seqLen * hiddenSize)
                    .CopyTo(new Span<float>(residual, seqLen * hiddenSize));

                // b. RMSNorm + Pre-quantize + Q/K/V projections
                byte* inputQ8Scratch = (byte*)_cpuState.InputQ8Scratch;

                // Only formats with a dedicated fused decode kernel take the fused path; the rest
                // (ternary, IQ formats, BF16, MXFP4, …) route through the standard unfused
                // projection path below. Capability-driven via MatMul.SupportsFusedDecode so this
                // tracks the kernel's own dispatch tables. Mirrors TransformerModel's Q/K/V gate.
                if (seqLen == 1 && _threadPool != null && !adapterActive
                    && MatMul.SupportsFusedDecode(lw.QQuantType)
                    && MatMul.SupportsFusedDecode(lw.KQuantType)
                    && MatMul.SupportsFusedDecode(lw.VQuantType))
                {
                    // Decode path: try fused RmsNorm+Quantize
                    byte* preQuantNorm = null;
                    if (IsCompatiblePreQuant(lw.QQuantType, lw.KQuantType)
                        && IsCompatiblePreQuant(lw.QQuantType, lw.VQuantType))
                    {
                        preQuantNorm = FusedOps.RmsNormQuantize(hidden, lw.AttnNormWeight, eps,
                            inputQ8Scratch, hiddenSize, lw.QQuantType);
                    }

                    if (preQuantNorm == null)
                    {
                        RmsNorm.Execute(
                            new ReadOnlySpan<float>(hidden, hiddenSize),
                            lw.AttnNormWeight, eps,
                            new Span<float>(normOut, hiddenSize));
                        preQuantNorm = QuantizeInput(normOut, inputQ8Scratch, hiddenSize, 1, lw.QQuantType);
                    }

                    FusedQkvDecode(in lw, normOut, preQuantNorm, q, k, v);
                }
                else
                {
                    // Prefill path: unfused
                    for (int t = 0; t < seqLen; t++)
                    {
                        RmsNorm.Execute(
                            new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                            lw.AttnNormWeight, eps,
                            new Span<float>(normOut + t * hiddenSize, hiddenSize));
                    }

                    byte* preQuantNorm = QuantizeInput(normOut, inputQ8Scratch, hiddenSize, seqLen, lw.QQuantType);

                    var rwQ = rl?.Q ?? default;
                    var rwK = rl?.K ?? default;
                    var rwV = rl?.V ?? default;
                    GemmInterleaved(lw.QWeight, lw.QQuantType, normOut, q, lw.QOutputDim, lw.QInputDim, seqLen,
                        preQuantNorm, in rwQ);
                    GemmInterleaved(lw.KWeight, lw.KQuantType, normOut, k, lw.KOutputDim, lw.KInputDim, seqLen,
                        IsCompatiblePreQuant(lw.QQuantType, lw.KQuantType) ? preQuantNorm : null, in rwK);
                    GemmInterleaved(lw.VWeight, lw.VQuantType, normOut, v, lw.VOutputDim, lw.VInputDim, seqLen,
                        IsCompatiblePreQuant(lw.QQuantType, lw.VQuantType) ? preQuantNorm : null, in rwV);
                    if (lw.AttnGateWeight != 0 && !MuseCpuGateOffMutant)   // Muse gate: sigmoid(W_gate . normOut), multiplied into the attention output below
                    {
                        var rwGate = rl?.AttnGate ?? default;
                        GemmInterleaved(lw.AttnGateWeight, lw.AttnGateQuantType, normOut, ffnGate, lw.AttnGateOutputDim, lw.AttnGateInputDim, seqLen,
                            IsCompatiblePreQuant(lw.QQuantType, lw.AttnGateQuantType) ? preQuantNorm : null, in rwGate);
                        if (_currentAdapter is not null)   // gate LoRA on the pre-sigmoid logits (#2428)
                            ApplyLoraDeltaCpu(layer, "attn_gate", normOut, ffnGate, seqLen, lw.AttnGateInputDim, lw.AttnGateOutputDim);
                        TensorPrimitives.Sigmoid(new ReadOnlySpan<float>(ffnGate, seqLen * lw.AttnGateOutputDim),
                                                 new Span<float>(ffnGate, seqLen * lw.AttnGateOutputDim));
                    }
                }

                // Optional bias
                AddBias(lw.QBias, q, lw.QOutputDim, seqLen);
                AddBias(lw.KBias, k, lw.KOutputDim, seqLen);
                AddBias(lw.VBias, v, lw.VOutputDim, seqLen);

                // LoRA delta (q/k/v): y += scale · (normOut · B) · A. Applied AFTER
                // bias and BEFORE QK-norm / RoPE — mirrors TransformerModel and the
                // GPU phase. x = normOut (F32, materialised by the !adapterActive
                // gate above), y = q/k/v. `layer` is the absolute (global) index.
                if (_currentAdapter is not null)
                {
                    ApplyLoraDeltaCpu(layer, "q_proj", normOut, q, seqLen, lw.QInputDim, lw.QOutputDim);
                    ApplyLoraDeltaCpu(layer, "k_proj", normOut, k, seqLen, lw.KInputDim, lw.KOutputDim);
                    ApplyLoraDeltaCpu(layer, "v_proj", normOut, v, seqLen, lw.VInputDim, lw.VOutputDim);
                }

                // Optional QK-norms
                if (lw.QNormWeight is not null)
                    ApplyPerHeadNorm(lw.QNormWeight, q, numHeads, headDim, seqLen, eps);
                if (lw.KNormWeight is not null)
                    ApplyPerHeadNorm(lw.KNormWeight, k, numKvHeads, headDim, seqLen, eps);

                // RoPE (NoPE layers rotate nothing)
                if (!Config.IsNoRopeLayer(layer) || MuseCpuNopeAsRopeMutant)
                    RoPE.Execute(
                        new Span<float>(q, seqLen * numHeads * headDim),
                        new Span<float>(k, seqLen * kvStride),
                        positions, numHeads, numKvHeads, headDim, _ropeDim,
                        _cpuState.CosTable, _cpuState.SinTable, _cpuRopeType);

                // Non-default score scale (#1851, folded Granite multiplier): the CPU attention kernels use 1/sqrt(headDim).
                if (_cpuQPrescale != 1f)
                    TensorPrimitives.Multiply(new Span<float>(q, seqLen * numHeads * headDim), _cpuQPrescale,
                        new Span<float>(q, seqLen * numHeads * headDim));

                // Attention with KV-cache
                if (hybridKvCache is not null)
                {
                    var kRef = new TensorRef(seqLen, kvStride, DType.Float32, -1, (nint)k);
                    var vRef = new TensorRef(seqLen, kvStride, DType.Float32, -1, (nint)v);
                    int cpuLocalLayer = cpuCacheLayer - _numGpuLayers;
                    hybridKvCache.Update(kRef, vRef, positions, cpuCacheLayer);

                    int seqKv = hybridKvCache.CpuCache.CurrentLength;

                    if (hybridKvCache.CpuCache is HybridF16TailKvCache f16Tail)
                    {
                        // head_dim not a multiple of 32 (#1851): F16 rows read in place.
                        Attention.ExecuteContiguousRows(q, f16Tail.KeysOf(cpuLocalLayer), f16Tail.ValuesOf(cpuLocalLayer),
                            Attention.KvRowFormat.F16, f16Tail.RowBytes, attnOut, seqLen, seqKv, numHeads, numKvHeads, headDim,
                            positions[0], _threadPool, layerWindow);
                    }
                    else if (hybridKvCache.CpuCache is IQuantizedKvCache qkvCache)
                    {
                        Attention.Execute(q, qkvCache, cpuLocalLayer, attnOut,
                            seqLen, seqKv, numHeads, numKvHeads, headDim, positions[0], _threadPool,
                            layerWindow);
                    }
                    else
                    {
                        var cachedK = hybridKvCache.CpuCache.GetKeysRef(cpuLocalLayer);
                        var cachedV = hybridKvCache.CpuCache.GetValuesRef(cpuLocalLayer);

                        Attention.Execute(q, (float*)cachedK.DataPointer, (float*)cachedV.DataPointer, attnOut,
                            seqLen, seqKv, numHeads, numKvHeads, headDim, positions[0], _threadPool,
                            layerWindow);
                    }
                }
                else
                {
                    Attention.Execute(q, k, v, attnOut,
                        seqLen, seqLen, numHeads, numKvHeads, headDim, 0, _threadPool,
                        layerWindow);
                }

                if (lw.AttnGateWeight != 0 && !MuseCpuGateOffMutant)   // gated attention: attnOut *= sigmoid(gate) before o_proj
                    TensorPrimitives.Multiply(new ReadOnlySpan<float>(attnOut, seqLen * numHeads * headDim),
                        new ReadOnlySpan<float>(ffnGate, seqLen * lw.AttnGateOutputDim), new Span<float>(attnOut, seqLen * numHeads * headDim));

                // Optional attention Sub-LN (BitNet): RMSNorm over the attention output before o_proj.
                if (lw.AttnSubNormWeight is not null)
                {
                    int attnDim = numHeads * headDim;
                    for (int t = 0; t < seqLen; t++)
                    {
                        var sp = new Span<float>(attnOut + t * attnDim, attnDim);
                        RmsNorm.Execute(sp, lw.AttnSubNormWeight, eps, sp);
                    }
                }

                // O projection
                byte* preQuantAttn = QuantizeInput(attnOut, inputQ8Scratch, numHeads * headDim, seqLen, lw.OQuantType);
                var rwO = rl?.O ?? default;
                GemmInterleaved(lw.OWeight, lw.OQuantType, attnOut, normOut, lw.OOutputDim, lw.OInputDim, seqLen,
                    preQuantAttn, in rwO);
                AddBias(lw.OBias, normOut, lw.OOutputDim, seqLen);

                // LoRA delta (o_proj): y += scale · (attnOut · B) · A. x = attnOut,
                // which holds the Sub-LN'd attention output (the optional Sub-LN above
                // ran in-place into attnOut) — the exact O-projection input. y = normOut
                // (the O output). Applied after the O bias and BEFORE the residual add.
                if (_currentAdapter is not null)
                    ApplyLoraDeltaCpu(layer, "o_proj", attnOut, normOut, seqLen, lw.OInputDim, lw.OOutputDim);

                if (lw.PostAttnNormWeight is float[] postAttnNorm)   // Muse sandwich norm (epsilon 1e-8)
                    for (int t = 0; t < seqLen; t++)
                        RmsNorm.Execute(new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize), postAttnNorm,
                            MuseGlimmerConfig.PostNormEpsilon, new Span<float>(normOut + t * hiddenSize, hiddenSize));

                // Residual add
                for (int t = 0; t < seqLen; t++)
                {
                    Add.Execute(
                        new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                        new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                        new Span<float>(hidden + t * hiddenSize, hiddenSize));
                }

                // Copy hiddenState → residual
                new Span<float>(hidden, seqLen * hiddenSize)
                    .CopyTo(new Span<float>(residual, seqLen * hiddenSize));

                // FFN: RMSNorm + Pre-quantize + Gate/Up projections.
                // Force the unfused path when an adapter is active so normOut (F32)
                // is materialised for the gate/up LoRA delta — same trap as Q/K/V.
                // Same capability gate as Q/K/V: formats without a fused decode kernel take the
                // standard unfused projection path instead of failing.
                if (seqLen == 1 && _threadPool != null && !adapterActive
                    && MatMul.SupportsFusedDecode(lw.GateQuantType)
                    && MatMul.SupportsFusedDecode(lw.UpQuantType))
                {
                    byte* preQuantFfn = null;
                    if (IsCompatiblePreQuant(lw.GateQuantType, lw.UpQuantType))
                    {
                        preQuantFfn = FusedOps.RmsNormQuantize(hidden, lw.FfnNormWeight, eps,
                            inputQ8Scratch, hiddenSize, lw.GateQuantType);
                    }

                    if (preQuantFfn == null)
                    {
                        RmsNorm.Execute(
                            new ReadOnlySpan<float>(hidden, hiddenSize),
                            lw.FfnNormWeight, eps,
                            new Span<float>(normOut, hiddenSize));
                        preQuantFfn = QuantizeInput(normOut, inputQ8Scratch, hiddenSize, 1, lw.GateQuantType);
                    }

                    FusedGateUpDecode(in lw, normOut, preQuantFfn, ffnGate, ffnUp);
                }
                else
                {
                    for (int t = 0; t < seqLen; t++)
                    {
                        RmsNorm.Execute(
                            new ReadOnlySpan<float>(hidden + t * hiddenSize, hiddenSize),
                            lw.FfnNormWeight, eps,
                            new Span<float>(normOut + t * hiddenSize, hiddenSize));
                    }

                    byte* preQuantFfn = QuantizeInput(normOut, inputQ8Scratch, hiddenSize, seqLen, lw.GateQuantType);

                    var rwGate = rl?.Gate ?? default;
                    var rwUp = rl?.Up ?? default;
                    GemmInterleaved(lw.GateWeight, lw.GateQuantType, normOut, ffnGate, lw.GateOutputDim, lw.GateInputDim, seqLen,
                        preQuantFfn, in rwGate);
                    GemmInterleaved(lw.UpWeight, lw.UpQuantType, normOut, ffnUp, lw.UpOutputDim, lw.UpInputDim, seqLen,
                        IsCompatiblePreQuant(lw.GateQuantType, lw.UpQuantType) ? preQuantFfn : null, in rwUp);
                }
                AddBias(lw.GateBias, ffnGate, lw.GateOutputDim, seqLen);
                AddBias(lw.UpBias, ffnUp, lw.UpOutputDim, seqLen);

                // LoRA delta (gate/up): y += scale · (normOut · B) · A. x = normOut
                // (FFN-normed input, F32, materialised by the !adapterActive gate
                // above), y = ffnGate/ffnUp. Applied after biases and BEFORE the GLU
                // activation below — mirrors TransformerModel and the GPU phase.
                if (_currentAdapter is not null)
                {
                    ApplyLoraDeltaCpu(layer, "gate_proj", normOut, ffnGate, seqLen, lw.GateInputDim, lw.GateOutputDim);
                    ApplyLoraDeltaCpu(layer, "up_proj", normOut, ffnUp, seqLen, lw.UpInputDim, lw.UpOutputDim);
                }

                // Gated activation: SwiGLU (default) or squared-ReLU GLU (BitNet b1.58).
                bool useReluSquared = Config.ActivationFunction == ActivationFunction.ReluSquared;
                for (int t = 0; t < seqLen; t++)
                {
                    var gateSpan = new ReadOnlySpan<float>(ffnGate + t * intermediateSize, intermediateSize);
                    var upSpan = new ReadOnlySpan<float>(ffnUp + t * intermediateSize, intermediateSize);
                    var outSpan = new Span<float>(siluOut + t * intermediateSize, intermediateSize);
                    if (useReluSquared)
                        FusedOps.ReLU2GLU(gateSpan, upSpan, outSpan);
                    else
                        FusedOps.SwiGLU(gateSpan, upSpan, outSpan);
                }

                // Optional FFN Sub-LN (BitNet): RMSNorm over the gated intermediate before ffn_down.
                if (lw.FfnSubNormWeight is not null)
                {
                    for (int t = 0; t < seqLen; t++)
                    {
                        var sp = new Span<float>(siluOut + t * intermediateSize, intermediateSize);
                        RmsNorm.Execute(sp, lw.FfnSubNormWeight, eps, sp);
                    }
                }

                // Down projection
                byte* preQuantSilu = QuantizeInput(siluOut, inputQ8Scratch, intermediateSize, seqLen, lw.DownQuantType);
                var rwDown = rl?.Down ?? default;
                GemmInterleaved(lw.DownWeight, lw.DownQuantType, siluOut, normOut, lw.DownOutputDim, lw.DownInputDim, seqLen,
                    preQuantSilu, in rwDown);
                AddBias(lw.DownBias, normOut, lw.DownOutputDim, seqLen);

                // LoRA delta (down_proj): y += scale · (siluOut · B) · A. x = siluOut
                // (the post-GLU, possibly FFN-Sub-LN'd, down-projection input), y = normOut
                // (down output). Applied after the down bias and BEFORE the FFN residual add.
                if (_currentAdapter is not null)
                    ApplyLoraDeltaCpu(layer, "down_proj", siluOut, normOut, seqLen, lw.DownInputDim, lw.DownOutputDim);

                if (lw.PostFfnNormWeight is float[] postFfnNorm)
                    for (int t = 0; t < seqLen; t++)
                        RmsNorm.Execute(new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize), postFfnNorm,
                            MuseGlimmerConfig.PostNormEpsilon, new Span<float>(normOut + t * hiddenSize, hiddenSize));

                // Residual add
                for (int t = 0; t < seqLen; t++)
                {
                    Add.Execute(
                        new ReadOnlySpan<float>(residual + t * hiddenSize, hiddenSize),
                        new ReadOnlySpan<float>(normOut + t * hiddenSize, hiddenSize),
                        new Span<float>(hidden + t * hiddenSize, hiddenSize));
                }
            }

            if (s_profile) ProfMark(ref profT0, profBase + 2);

            // Final RMSNorm
            for (int t = 0; t < seqLen; t++)
            {
                float* hiddenT = hidden + t * hiddenSize;
                float* normOutT = normOut + t * hiddenSize;
                RmsNorm.Execute(
                    new ReadOnlySpan<float>(hiddenT, hiddenSize),
                    _cpuWeights.OutputNormWeight, eps,
                    new Span<float>(normOutT, hiddenSize));
                new Span<float>(normOutT, hiddenSize).CopyTo(new Span<float>(hiddenT, hiddenSize));
            }

            // LM Head — last token only
            float* lastHidden = hidden + (seqLen - 1) * hiddenSize;
            {
                // #1851: since #1137 the logits buffer is allocated on demand for the rows the head computes, and this host never
                // asked for it, so the head wrote through a null pointer (AccessViolation in the LM-head GEMV on every split).
                _cpuState.EnsureLogitsCapacity(1);
                logits = (float*)_cpuState.Logits;
                var rwOutput = _cpuWeights.RepackedOutput ?? default;
                GemvInterleaved(_cpuWeights.OutputWeight, _cpuWeights.OutputQuantType,
                    lastHidden, logits, _cpuWeights.OutputOutputDim, _cpuWeights.OutputInputDim, in rwOutput);
                // #2332: LM-head LoRA on the raw logits of the final-normed last row (the shared CPU reference; no-op without the site / at scale 0).
                if (_currentAdapter is not null)
                    DotLLM.Models.Architectures.ModelSiteLora.ApplyHead(_currentAdapter, lastHidden, logits, 1, hiddenSize, vocabSize, _threadPool, _modelSite?.HostHeadG(_currentAdapter) ?? 0);
                if (_isMuse && Config.MuseGlimmer is { } muse)
                {
                    // logits *= logit_scale BEFORE the soft-cap (llama.cpp order), then cap * tanh(x / cap).
                    var lg = new Span<float>(logits, vocabSize);
                    float cap0 = Config.FinalLogitSoftcap is float c0 && c0 > 0f ? c0 : 0f;
                    if (MuseHeadOrderMutant && cap0 > 0f)   // soft-cap before the scale: wrong order
                    {
                        TensorPrimitives.Multiply(lg, 1f / cap0, lg); TensorPrimitives.Tanh(lg, lg); TensorPrimitives.Multiply(lg, cap0, lg);
                        TensorPrimitives.Multiply(lg, muse.LogitScale, lg);
                    }
                    else
                    {
                        TensorPrimitives.Multiply(lg, muse.LogitScale, lg);
                        if (cap0 > 0f)
                        {
                            TensorPrimitives.Multiply(lg, 1f / cap0, lg);
                            TensorPrimitives.Tanh(lg, lg);
                            TensorPrimitives.Multiply(lg, cap0, lg);
                        }
                    }
                }
            }

            if (s_profile)
            {
                ProfMark(ref profT0, profBase + 3);
                if (seqLen == 1) _profDecodeCalls++; else _profPrefillTokens += seqLen;
            }

            // Return [1, vocabSize]
            var shape = new TensorShape(1, vocabSize);
            var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId: -1);
            new Span<float>(logits, vocabSize).CopyTo(
                new Span<float>((void*)result.DataPointer, vocabSize));

            return result;
        }
        else
        {
            // All layers on GPU, no CPU layers — but this shouldn't happen
            // (constructor validates numGpuLayers < totalLayers).
            // Handle gracefully: sync GPU, produce logits from GPU.
            throw new InvalidOperationException(
                "HybridTransformerModel requires at least one CPU layer. " +
                "Use CudaTransformerModel for full GPU execution.");
        }
    }

    // ═══════════════════════════════════════════════════
    //  GPU helper: Project (same as CudaTransformerModel.Project)
    // ═══════════════════════════════════════════════════

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ProjectGpu(nint quantWeight, QuantizationType qt, nint fp16Weight,
                            nint input, nint output, int outputDim, int inputDim, int seqLen)
    {
        nint s = _stream.Handle;

        if (seqLen > 1)
        {
            nint w = fp16Weight;
            if (w == 0)
            {
                // Ragged K (issue #206) — see CudaTransformerModel.Project for the full rationale:
                // the aligned dequant/GEMV kernels assume k % 128 == 0 and silently drop tail
                // elements (dequant) or read misaligned memory (GEMV) otherwise.
                if (qt == QuantizationType.I2_S && inputDim % 128 != 0)
                    _kernels.LaunchDequantI2_SToF16Ragged(quantWeight, _gpuState.DequantScratch, outputDim, inputDim, s);
                else if (qt == QuantizationType.I2_S)
                    _kernels.LaunchDequantI2_SToF16(quantWeight, _gpuState.DequantScratch, outputDim, inputDim, s);
                else
                    _kernels.LaunchDequantToF16(quantWeight, qt, _gpuState.DequantScratch,
                        outputDim * inputDim, s);
                w = _gpuState.DequantScratch;
            }
            CudaGemm.LinearF16(_cublas.Handle, input, w, output, seqLen, inputDim, outputDim, s);
        }
        else if (quantWeight != 0 && qt == QuantizationType.I2_S && inputDim % 128 != 0)
        {
            _kernels.LaunchI2_SGemvF16InRagged(quantWeight, input, output, outputDim, inputDim, s);
        }
        else if (quantWeight != 0 && qt == QuantizationType.I2_S)
        {
            _kernels.LaunchI2_SGemvF16In(quantWeight, input, output, outputDim, inputDim, s);
        }
        else if (quantWeight != 0 && !_legacyDecodeGemv && _kernels.HasMmq(qt) && !CudaKernels.ForceDirectGemv)
        {
            // #2411: dp4a MMQ GEMV over the quantized blocks, the decode path of CudaTransformerModel.Project. The activation row is quantized to
            // Q8_1 once per projection when the pre-quantized kernel variant applies (large K), else inside the kernel.
            nint scratch = 0;
            if (_kernels.HasPreQ8_1 && _gpuState.PreQ8_1Scratch != 0 && inputDim <= _gpuState.PreQ8_1ScratchK && (inputDim & 31) == 0
                && inputDim >= CudaKernels.MmvqLargeKThreshold)
            {
                if (!MmqStalePreQuantMutant) _kernels.LaunchQuantizeXToQ8_1(input, _gpuState.PreQ8_1Scratch, inputDim, s);
                scratch = _gpuState.PreQ8_1Scratch;
            }
            _kernels.LaunchQuantizedGemvMmq(quantWeight, qt, input, output, outputDim, inputDim, scratch, s);
            MmqDecodeProjections++;
        }
        else if (quantWeight != 0 && _kernels.HasQuantizedGemvKernel(qt))
        {
            _kernels.LaunchQuantizedGemv(quantWeight, qt, input, output, outputDim, inputDim, s);
        }
        else
        {
            nint w = fp16Weight;
            if (w == 0)
            {
                _kernels.LaunchDequantToF16(quantWeight, qt, _gpuState.DequantScratch,
                    outputDim * inputDim, s);
                w = _gpuState.DequantScratch;
            }
            CudaGemm.GemvF16(_cublas.Handle, w, input, output, outputDim, inputDim, s);
        }
    }

    /// <summary>
    /// #2411: gathers the embedding rows of <paramref name="tokenIds"/> from the host table (the GGUF mmap; quantized rows are decoded one at a time)
    /// into the F16 transfer buffer and uploads them to the device hidden state. Replaces the device table + gather kernel on the split host.
    /// </summary>
    private void UploadHostEmbeddingRows(ReadOnlySpan<int> tokenIds, int hiddenSize)
    {
        int n = tokenIds.Length;
        EnsureTransferCapacity(checked(n * hiddenSize));
        nint embPtr = _cpuWeights.TokenEmbedWeight;
        var qt = _cpuWeights.TokenEmbedQuantType;
        float[] row = System.Buffers.ArrayPool<float>.Shared.Rent(hiddenSize);   // one decoded row; the staged rows are F16
        try
        {
            var rowSpan = row.AsSpan(0, hiddenSize);
            for (int t = 0; t < n; t++)
            {
                int id = tokenIds[t] + (HostEmbedRowOffByOneMutant ? 1 : 0);
                if ((uint)id >= (uint)Config.VocabSize) throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token id {id} is outside the vocabulary ({Config.VocabSize}).");
                var dst = new Span<Half>((void*)(_fp16TransferBuffer + (nint)((long)t * hiddenSize * sizeof(ushort))), hiddenSize);
                if (qt == QuantizationType.F16)
                    new ReadOnlySpan<Half>((void*)(embPtr + (nint)((long)id * hiddenSize * sizeof(ushort))), hiddenSize).CopyTo(dst);
                else
                {
                    // #2538: addressed by element, so a row that is not a whole number of blocks (K-quant, hidden % 256 != 0) decodes correctly.
                    // Types without self-contained rows (I2_S) never reach here: HybridSplitPolicy keeps their table on the device.
                    EmbeddingRowDecoder.DecodeRow(embPtr, qt, hiddenSize, id, rowSpan);
                    TensorPrimitives.ConvertToHalf(rowSpan, dst);
                }
            }
        }
        finally { System.Buffers.ArrayPool<float>.Shared.Return(row); }
        CudaDriverApi.cuMemcpyHtoD_v2(_gpuState.HiddenState, _fp16TransferBuffer, (nuint)((long)n * hiddenSize * sizeof(ushort))).ThrowOnError();
        HostEmbeddingForwards++;
    }

    private void ProfMark(ref long t0, int slot)
    {
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        _profTicks[slot] += now - t0;
        t0 = now;
    }

    private void ProfReport()
    {
        static double Ms(long ticks) => ticks * 1000.0 / System.Diagnostics.Stopwatch.Frequency;
        double d = Math.Max(1, _profDecodeCalls);
        Console.Error.WriteLine($"[dotllm] hybrid profile ({_numGpuLayers} GPU + {Config.NumLayers - _numGpuLayers} CPU layers): decode {_profDecodeCalls} tokens, per token " +
            $"gpu {Ms(_profTicks[0]) / d:F1} ms, transfer {Ms(_profTicks[1]) / d:F2} ms, cpu layers {Ms(_profTicks[2]) / d:F1} ms, head {Ms(_profTicks[3]) / d:F1} ms; " +
            $"prefill {_profPrefillTokens} tokens: gpu {Ms(_profTicks[4]):F0} ms, transfer {Ms(_profTicks[5]):F0} ms, cpu layers {Ms(_profTicks[6]):F0} ms, head {Ms(_profTicks[7]):F0} ms");
    }

    /// <summary>
    /// Applies the GPU-phase LoRA delta for one projection: <c>y += scale · (x · B) · A</c>,
    /// using the staged FP16 factors (<c>B[rank, inputDim]</c>, <c>A[outputDim, rank]</c>) via
    /// the shared <c>_gpuState.LoraTmp</c> scratch. Mirrors
    /// <c>CudaTransformerModel.ApplyLoraDeltaDevice</c> (M2): decode (seqLen==1) uses two GEMVs,
    /// prefill (seqLen&gt;1) uses two batched GEMMs. Early-returns when no adapter is staged or
    /// the adapter does not target <paramref name="proj"/> at this layer.
    /// </summary>
    private void ApplyLoraDeltaDeviceGpu(int layer, string proj, nint xDev, nint yDev, int seqLen)
    {
        if (_cudaLora is null)
            return;
        if (!_cudaLora.TryGet(layer, proj, out nint aF16, out nint bF16, out int inputDim, out int outputDim, out int rank, out float scale))
            return;

        // No rank cap (#2143): LoraTmp was grown to this adapter's rank when it was staged (EnsureLoraRank).

        nint tmp = _gpuState.LoraTmp;  // [seqLen, LoraRankCapacity >= rank] FP16
        nint s = _stream.Handle;
        nint cublasH = _cublas.Handle;

        if (seqLen == 1)
        {
            // Decode path — two GEMVs.
            // Step 1: tmp[rank] = B[rank, inputDim] · x[inputDim]  (overwrites tmp)
            CudaGemm.GemvF16(cublasH, bF16, xDev, tmp, rank, inputDim, s);

            // Step 2: y[outputDim] += scale · A[outputDim, rank] · tmp[rank]
            CudaGemm.GemvF16Accum(cublasH, aF16, tmp, yDev, outputDim, rank, scale, s);
        }
        else
        {
            // Prefill path — two batched GEMMs.
            // Step 1: tmp[seqLen, rank] = X[seqLen, inputDim] × B^T  (overwrites tmp)
            CudaGemm.LinearF16(cublasH, xDev, bF16, tmp, seqLen, inputDim, rank, s);

            // Step 2: Y[seqLen, outputDim] += scale · tmp[seqLen, rank] × A^T
            CudaGemm.LinearF16Accum(cublasH, tmp, aF16, yDev, seqLen, rank, outputDim, scale, s);
        }
    }

    /// <summary>
    /// Applies the CPU-phase LoRA delta for one projection: <c>y += scale · (x · B) · A</c>,
    /// delegating to the shared full dtype-aware <see cref="LoraProjection.Apply"/>. This gives the
    /// hybrid CPU-resident layers identical adapter-dtype support to the full-CPU
    /// <c>TransformerModel</c> path — F32 / F16 / BF16 / Q8_0 adapter weights plus the Phase-4d.6
    /// outer-product stage-2 fast path. Early-returns (inside the shared helper) when no adapter is
    /// staged or the adapter does not target <paramref name="proj"/> at this layer.
    /// The hybrid CPU loop does not pre-quantise x for the LoRA path, so <c>preQuantX</c> is null
    /// (the dequant-once F32 fallback handles every dtype). <paramref name="layer"/> is the
    /// absolute (global) layer index.
    /// </summary>
    private void ApplyLoraDeltaCpu(int layer, string proj, float* x, float* y,
                                   int seqLen, int inputDim, int outputDim)
    {
        LoraProjection.Apply(_currentAdapter!, layer, proj, x, y,
                             seqLen, inputDim, outputDim, _threadPool,
                             preQuantX: null, preQuantXType: QuantizationType.F32);
    }

    // ═══════════════════════════════════════════════════
    //  CPU helpers (same as TransformerModel private methods)
    // ═══════════════════════════════════════════════════

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Gemv(nint weights, QuantizationType qt, float* x, float* y, int m, int k)
    {
        if (qt == QuantizationType.Q8_0)
            MatMul.GemvQ8_0((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.Q5_0)
            MatMul.GemvQ5_0((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.Q4_K)
            MatMul.GemvQ4_K((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.Q5_K)
            MatMul.GemvQ5_K((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.Q6_K)
            MatMul.GemvQ6_K((byte*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.F32)
            MatMul.GemvF32((float*)weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.F16)
            MatMul.GemvF16(weights, x, y, m, k, _threadPool);
        else if (qt == QuantizationType.I2_S)
            // BitNet b1.58 ternary: per-tensor scale at the tensor tail (NOT per-row), so the
            // generic per-row dequant fallback reads garbage. Dispatch the dedicated I2_S GEMV.
            // Mirrors TransformerModel.cs:2772.
            MatMul.GemvI2_S((byte*)weights, x, y, m, k, _threadPool);
        else
            GemvDequantFallback(weights, qt, x, y, m, k);
    }

    private static void GemvDequantFallback(nint weights, QuantizationType qt, float* x, float* y, int m, int k)
    {
        long rowBytes = Dequantize.RowByteSize(k, qt);
        float[] rowBuf = ArrayPool<float>.Shared.Rent(k);
        try
        {
            var rowSpan = rowBuf.AsSpan(0, k);
            var xSpan = new ReadOnlySpan<float>(x, k);
            for (int i = 0; i < m; i++)
            {
                Dequantize.ToFloat32(weights + i * (nint)rowBytes, k, qt, rowSpan);
                y[i] = TensorPrimitives.Dot(new ReadOnlySpan<float>(rowBuf, 0, k), xSpan);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rowBuf);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Gemm(nint weights, QuantizationType qt, float* b, float* c,
                      int m, int k, int n, byte* preQuantizedInput = null)
    {
        if (qt == QuantizationType.Q8_0)
            MatMul.GemmQ8_0((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.Q5_0)
            MatMul.GemmQ5_0((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.Q4_K)
            MatMul.GemmQ4_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.Q5_K)
            MatMul.GemmQ5_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.Q6_K)
            MatMul.GemmQ6_K((byte*)weights, b, c, m, k, n, _threadPool, preQuantizedInput);
        else if (qt == QuantizationType.F32)
            MatMul.GemmF32((float*)weights, b, c, m, k, n, _threadPool);
        else if (qt == QuantizationType.F16)
            MatMul.GemmF16(weights, b, c, m, k, n, _threadPool);
        else if (qt == QuantizationType.I2_S)
            // BitNet b1.58 ternary: per-tensor scale at the tensor tail (NOT per-row), so the
            // generic per-row dequant fallback reads garbage. Dispatch the dedicated I2_S GEMM.
            // Mirrors TransformerModel.cs:2825.
            MatMul.GemmI2_S((byte*)weights, b, c, m, k, n, _threadPool);
        else
            GemmDequantFallback(weights, qt, b, c, m, k, n);
    }

    private static void GemmDequantFallback(nint weights, QuantizationType qt, float* b, float* c,
                                            int m, int k, int n)
    {
        for (int t = 0; t < n; t++)
            GemvDequantFallback(weights, qt, b + t * k, c + t * m, m, k);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void GemvInterleaved(nint origWeights, QuantizationType qt, float* x, float* y,
                                 int m, int k, in WeightRepacking.RepackedWeight rw)
    {
        if (rw.Ptr == 0 || rw.RowBytes < InterleavedMinRowBytes)
        {
            Gemv(origWeights, qt, x, y, m, k);
            return;
        }

        byte* inputQ8Scratch = (byte*)_cpuState.InputQ8Scratch;
        if (qt == QuantizationType.Q8_0)
        {
            int blockCount = k / Q8_0GroupSize;
            int xQ8Bytes = blockCount * Q8_0BlockBytes;
            byte* xQ8 = (byte*)(_threadPool?.GetWorkerScratch(0, xQ8Bytes) ?? (nint)inputQ8Scratch);
            MatMul.QuantizeF32ToQ8_0(x, xQ8, k);
            MatMul.ComputeRowsQ8_0Interleaved((byte*)rw.Ptr, xQ8, y, rw.FullGroupCount, rw.TailRows, blockCount, _threadPool);
        }
        else if (qt == QuantizationType.Q5_0)
        {
            int blockCount = k / Q8_0GroupSize;
            int xQ8Bytes = blockCount * MatMul.Q8_1BlockBytes;
            byte* xQ8 = (byte*)(_threadPool?.GetWorkerScratch(0, xQ8Bytes) ?? (nint)inputQ8Scratch);
            MatMul.QuantizeF32ToQ8_1(x, xQ8, k);
            MatMul.ComputeRowsQ5_0Interleaved((byte*)rw.Ptr, xQ8, y, rw.FullGroupCount, rw.TailRows, blockCount, _threadPool);
        }
        else if (qt is QuantizationType.Q4_K or QuantizationType.Q5_K or QuantizationType.Q6_K)
        {
            int superBlockCount = k / 256;
            int xQ8KBytes = superBlockCount * MatMul.Q8_K_BlockBytes;
            byte* xQ8K = (byte*)(_threadPool?.GetWorkerScratch(0, xQ8KBytes) ?? (nint)inputQ8Scratch);
            MatMul.QuantizeF32ToQ8_K(x, xQ8K, k);
            if (qt == QuantizationType.Q4_K)
                MatMul.ComputeRowsQ4_KInterleaved((byte*)rw.Ptr, xQ8K, y, rw.FullGroupCount, rw.TailRows, superBlockCount, _threadPool);
            else if (qt == QuantizationType.Q5_K)
                MatMul.ComputeRowsQ5_KInterleaved((byte*)rw.Ptr, xQ8K, y, rw.FullGroupCount, rw.TailRows, superBlockCount, _threadPool);
            else
                MatMul.ComputeRowsQ6_KInterleaved((byte*)rw.Ptr, xQ8K, y, rw.FullGroupCount, rw.TailRows, superBlockCount, _threadPool);
        }
        else
        {
            Gemv(origWeights, qt, x, y, m, k);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void GemmInterleaved(nint origWeights, QuantizationType qt, float* b, float* c,
                                 int m, int k, int n, byte* preQuantizedInput,
                                 in WeightRepacking.RepackedWeight rw)
    {
        if (rw.Ptr == 0 || rw.RowBytes < InterleavedMinRowBytes)
        {
            Gemm(origWeights, qt, b, c, m, k, n, preQuantizedInput);
            return;
        }

        if (n > 1)
        {
            // #530: the multi-token arm must run the same repacked kernels as the n == 1 arm,
            // otherwise a row's output depends on how many tokens shared the forward pass.
            switch (qt)
            {
                case QuantizationType.Q8_0:
                    MatMul.GemmR4TiledQ8_0((byte*)rw.Ptr, b, preQuantizedInput, c,
                        rw.FullGroupCount, rw.TailRows, k / 32, m, k, n, _threadPool);
                    return;
                case QuantizationType.Q5_0:
                    MatMul.GemmR4TiledQ5_0((byte*)rw.Ptr, b, preQuantizedInput, c,
                        rw.FullGroupCount, rw.TailRows, k / 32, m, k, n, _threadPool);
                    return;
                case QuantizationType.Q4_K:
                    MatMul.GemmR4TiledQ4_K((byte*)rw.Ptr, b, preQuantizedInput, c,
                        rw.FullGroupCount, rw.TailRows, k / 256, m, k, n, _threadPool);
                    return;
                case QuantizationType.Q5_K:
                    MatMul.GemmR4TiledQ5_K((byte*)rw.Ptr, b, preQuantizedInput, c,
                        rw.FullGroupCount, rw.TailRows, k / 256, m, k, n, _threadPool);
                    return;
                case QuantizationType.Q6_K:
                    MatMul.GemmR4TiledQ6_K((byte*)rw.Ptr, b, preQuantizedInput, c,
                        rw.FullGroupCount, rw.TailRows, k / 256, m, k, n, _threadPool);
                    return;
            }

            Gemm(origWeights, qt, b, c, m, k, n, preQuantizedInput);
            return;
        }

        if (preQuantizedInput != null)
        {
            DispatchInterleavedComputeRows(qt, (byte*)rw.Ptr, preQuantizedInput, c,
                rw.FullGroupCount, rw.TailRows, k);
            return;
        }

        GemvInterleaved(origWeights, qt, b, c, m, k, in rw);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void DispatchInterleavedComputeRows(QuantizationType qt, byte* repackedWeights,
        byte* preQuantInput, float* result, int fullGroups, int tailRows, int k)
    {
        if (qt == QuantizationType.Q8_0)
            MatMul.ComputeRowsQ8_0Interleaved(repackedWeights, preQuantInput, result,
                fullGroups, tailRows, k / 32, _threadPool);
        else if (qt == QuantizationType.Q5_0)
            MatMul.ComputeRowsQ5_0Interleaved(repackedWeights, preQuantInput, result,
                fullGroups, tailRows, k / 32, _threadPool);
        else if (qt == QuantizationType.Q4_K)
            MatMul.ComputeRowsQ4_KInterleaved(repackedWeights, preQuantInput, result,
                fullGroups, tailRows, k / 256, _threadPool);
        else if (qt == QuantizationType.Q5_K)
            MatMul.ComputeRowsQ5_KInterleaved(repackedWeights, preQuantInput, result,
                fullGroups, tailRows, k / 256, _threadPool);
        else if (qt == QuantizationType.Q6_K)
            MatMul.ComputeRowsQ6_KInterleaved(repackedWeights, preQuantInput, result,
                fullGroups, tailRows, k / 256, _threadPool);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsCompatiblePreQuant(QuantizationType preQuantSource, QuantizationType target)
    {
        if (preQuantSource == target) return true;
        bool sourceIsKQuant = preQuantSource is QuantizationType.Q4_K or QuantizationType.Q5_K or QuantizationType.Q6_K;
        bool targetIsKQuant = target is QuantizationType.Q4_K or QuantizationType.Q5_K or QuantizationType.Q6_K;
        if (sourceIsKQuant && targetIsKQuant) return true;
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte* QuantizeInput(float* input, byte* scratch, int dim, int seqLen, QuantizationType qt)
    {
        if (qt == QuantizationType.Q4_K || qt == QuantizationType.Q5_K || qt == QuantizationType.Q6_K)
        {
            int blockCount = dim / 256;
            int q8kRowBytes = blockCount * MatMul.Q8_K_BlockBytes;
            for (int t = 0; t < seqLen; t++)
                MatMul.QuantizeF32ToQ8_K(input + t * dim, scratch + t * q8kRowBytes, dim);
            return scratch;
        }
        if (qt == QuantizationType.Q5_0)
        {
            int blockCount = dim / Q8_1GroupSize;
            int q8_1RowBytes = blockCount * MatMul.Q8_1BlockBytes;
            for (int t = 0; t < seqLen; t++)
                MatMul.QuantizeF32ToQ8_1(input + t * dim, scratch + t * q8_1RowBytes, dim);
            return scratch;
        }
        if (qt == QuantizationType.Q8_0)
        {
            int blockCount = dim / Q8_0GroupSize;
            int q8RowBytes = blockCount * Q8_0BlockBytes;
            for (int t = 0; t < seqLen; t++)
                MatMul.QuantizeF32ToQ8_0(input + t * dim, scratch + t * q8RowBytes, dim);
            return scratch;
        }
        return null;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplyPerHeadNorm(float[] normWeight, float* qk,
        int numHeads, int headDim, int seqLen, float eps)
    {
        int stride = numHeads * headDim;
        for (int t = 0; t < seqLen; t++)
            for (int hh = 0; hh < numHeads; hh++)
            {
                float* head = qk + t * stride + hh * headDim;
                RmsNorm.Execute(new ReadOnlySpan<float>(head, headDim), normWeight, eps,
                    new Span<float>(head, headDim));
            }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddBias(float[]? bias, float* output, int outputDim, int seqLen)
    {
        if (bias is null) return;
        for (int t = 0; t < seqLen; t++)
        {
            var row = new Span<float>(output + t * outputDim, outputDim);
            TensorPrimitives.Add((ReadOnlySpan<float>)row, bias, row);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void FusedQkvDecode(ref readonly TransformerLayerWeights lw,
        float* normOut, byte* preQuantNorm, float* q, float* k, float* v)
    {
        MatMul.FusedDecodeGemv3(
            (byte*)lw.QWeight, lw.QQuantType, q, lw.QOutputDim,
            (byte*)lw.KWeight, lw.KQuantType, k, lw.KOutputDim,
            (byte*)lw.VWeight, lw.VQuantType, v, lw.VOutputDim,
            normOut, preQuantNorm, lw.QInputDim, _threadPool!);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void FusedGateUpDecode(ref readonly TransformerLayerWeights lw,
        float* normOut, byte* preQuantFfn, float* ffnGate, float* ffnUp)
    {
        MatMul.FusedDecodeGemv2(
            (byte*)lw.GateWeight, lw.GateQuantType, ffnGate, lw.GateOutputDim,
            (byte*)lw.UpWeight, lw.UpQuantType, ffnUp, lw.UpOutputDim,
            normOut, preQuantFfn, lw.GateInputDim, _threadPool!);
    }

    /// <summary>
    /// CPU embedding lookup — used only when gpuLayers == 0 (shouldn't happen in practice
    /// since the constructor validates numGpuLayers > 0, but kept for completeness).
    /// </summary>
    private void EmbeddingLookupCpu(ReadOnlySpan<int> tokenIds, float* hidden, int hiddenSize)
    {
        nint embPtr = _cpuWeights.TokenEmbedWeight;
        var qt = _cpuWeights.TokenEmbedQuantType;

        for (int t = 0; t < tokenIds.Length; t++)
        {
            int tokenId = tokenIds[t];
            float* dest = hidden + t * hiddenSize;
            var destSpan = new Span<float>(dest, hiddenSize);

            if (qt == QuantizationType.F32)
            {
                float* src = (float*)embPtr + (long)tokenId * hiddenSize;
                new ReadOnlySpan<float>(src, hiddenSize).CopyTo(destSpan);
            }
            else if (EmbeddingRowDecoder.Supports(qt))
            {
                EmbeddingRowDecoder.DecodeRow(embPtr, qt, hiddenSize, tokenId, destSpan);   // #2538: by element, not by RowByteSize(hidden)
            }
            else
            {
                long rowBytes = Dequantize.RowByteSize(hiddenSize, qt);
                nint rowPtr = embPtr + (nint)((long)tokenId * rowBytes);
                Dequantize.ToFloat32(rowPtr, hiddenSize, qt, destSpan);
            }
        }
    }

    // ═══════════════════════════════════════════════════
    //  Boundary transfer helpers
    // ═══════════════════════════════════════════════════

    /// <summary>Ensures the FP16 transfer buffer can hold at least <paramref name="elements"/> Half values.</summary>
    private void EnsureTransferCapacity(int elements)
    {
        if (elements <= _fp16TransferCapacity) return;

        // Power-of-2 growth
        int newCapacity = (int)BitOperations.RoundUpToPowerOf2((uint)elements);
        if (_fp16TransferBuffer != 0)
            NativeMemory.AlignedFree((void*)_fp16TransferBuffer);
        _fp16TransferBuffer = (nint)NativeMemory.AlignedAlloc(
            (nuint)(newCapacity * sizeof(ushort)), 64);
        _fp16TransferCapacity = newCapacity;
    }

    /// <summary>
    /// Converts FP16 data to FP32 on the CPU using vectorized TensorPrimitives.
    /// Executed once per forward pass at the GPU/CPU boundary.
    /// </summary>
    private static void ConvertFp16ToFp32(nint srcFp16, nint dstFp32, int count)
    {
        var src = new ReadOnlySpan<Half>((Half*)srcFp16, count);
        var dst = new Span<float>((float*)dstFp32, count);
        TensorPrimitives.ConvertToSingle(src, dst);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (s_profile) ProfReport();
        _spillMonitor.Dispose();
        _context.MakeCurrent();
        _cudaLora?.Dispose();
        _modelSite?.Dispose();
        _gpuState.Dispose();
        _gpuWeights.Dispose();
        _kernels.Dispose();
        _cublas.Dispose();
        _stream.Dispose();
        _context.Dispose();

        // #1927: free this thread's CPU kernel scratch (attention tiles, split-KV partials, Q4_K row-lane tile); an owned pool trims its
        // workers when it is disposed.
        DotLLM.Cpu.Kernels.CpuKernelScratch.Trim(null);
        if (_ownsThreadPool)
            _threadPool?.Dispose();
        _cpuState.Dispose();
        _cpuWeights.Dispose();

        if (_fp16TransferBuffer != 0)
        {
            NativeMemory.AlignedFree((void*)_fp16TransferBuffer);
            _fp16TransferBuffer = 0;
        }
    }
}
