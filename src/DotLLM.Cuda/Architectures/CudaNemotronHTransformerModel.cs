// src/DotLLM.Cuda/Architectures/CudaNemotronHTransformerModel.cs
using System.Runtime.CompilerServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// CUDA implementation of the NemotronH (<c>nemotron_h</c>) hybrid Mamba2-SSM + Transformer
/// model — e.g. NVIDIA's Nemotron-3-Nano-4B. F32 activations throughout, mirrors
/// <c>DotLLM.Models.Architectures.NemotronHTransformerModel</c> (CPU) and
/// <see cref="DotLLM.Vulkan.VulkanNemotronHTransformerModel"/> on the GPU.
/// </summary>
/// <remarks>
/// Each of the <c>config.NumLayers</c> layers is exactly one of Mamba2 SSM, GQA attention, or
/// squared-ReLU FFN (<see cref="ModelConfig.HybridLayout"/>'s <c>LayerKind</c> per layer), with a
/// single pre-sublayer RMSNorm and one residual add shared by all three kinds — see
/// <c>NemotronHTransformerModel.Forward</c> (CPU) for the authoritative per-layer sequence this
/// class's <c>Forward</c> (Task 11) mirrors.
/// </remarks>
public sealed unsafe partial class CudaNemotronHTransformerModel : IModel
{
    // #1848 / #1834: WDDM sysmem-fallback detector for this CUDA host. Created with the model object (baseline: this process's shared usage then,
    // so later growth past dedicated VRAM warns); polls in the background, never on the inference thread. No-op off Windows.
    private readonly GpuSpillMonitor _spillMonitor = new(() => "CudaNemotronHTransformerModel");

    /// <summary>Whether the WDDM spill monitor is attached (tests; #1848).</summary>
    internal bool HasSpillMonitor => _spillMonitor is not null;

    private readonly CudaNemotronHForwardState _state;
    private readonly CudaNemotronHSsmStateCache _ssmCache;
    private readonly CudaStream _stream;
    private readonly CudaCublasHandle _cublas;
    private readonly CudaContext _context;
    private readonly CudaKernels _kernels;
    private readonly int _deviceId;

    private readonly DeviceLayer[] _layers;

    // NOT device memory — the embedding LOOKUP is done as a per-call host-side row dequant in
    // Embed() (Task 8), reading directly from this retained HOST pointer (mmap'd GGUF data, or
    // a synthetic fixture's unmanaged host buffer), then H2D-copying only the seqLen rows
    // actually needed per call. This mirrors CudaQwen3HybridDenseTransformerModel's identical
    // "_embedDataBase" pattern and its documented rationale (only ever need seqLen rows, never
    // the whole vocab table) — see Task 8 for the full design note. Uniformly covers every GGUF
    // quant type (F32/F16/Q8_0/Q4_K/Q5_K/Q6_K/...) with one code path instead of a device-kernel
    // fast path for 3 formats plus a host fallback for the rest.
    private readonly nint _tokenEmbedHostPtr;
    private readonly QuantizationType _tokenEmbedQt;
    private readonly long _tokenEmbedRowBytes;
    private readonly nint _outputNormDevice;   // F32 [hiddenSize]
    private readonly nint _outputDevice;       // lm_head raw quant bytes (may alias _tokenEmbedDevice)
    private readonly QuantizationType _outputQt;
    private readonly int _outputOutputDim;     // vocab size
    private readonly int _outputInputDim;      // hidden size
    private readonly bool _ownsOutputDevice;

    private readonly HybridLayerLayout _layout;
    private readonly MambaSsmConfig _ssm;
    private readonly int[] _kvSlotForLayer;
    private readonly int _attentionLayerCount;
    private readonly int[] _ssmLayerOrdinal;
    private readonly int _numSsmLayers;


    // Prefill dequant-to-F16 + cuBLAS-HGEMM scratch, shared by every projection whose weight
    // has no native F32 CUDA kernel — see Task 8's Gemm dispatcher.
    private nint _dequantScratchF16Weight;
    // #1099: elements the scratch holds — the widest LAYER projection, no longer the LM head, which a
    // multi-row forward now dequantizes in tiles of at most this size (GemmLmHead).
    private long _dequantScratchElems;
    private int _lmHeadDequantTiles;    // #1099 (LmHeadDequantTiles)
    private bool _warnedLmHeadTiled;
    private nint _activF16InScratch;
    private long _activF16InScratchElems;
    private nint _activF16OutScratch;
    private long _activF16OutScratchElems;

    // NVFP4 dp4a decode (#1061): the token's activations quantized to int8 (permuted) plus one
    // { scale bits, sum } pair per 32 elements, sized for the largest k seen.
    private nint _nvfp4XQ8Scratch;
    private nint _nvfp4XMetaScratch;
    private long _nvfp4XQ8ScratchElems;

    // Caller-supplied per-sequence SSM state for the in-flight Forward — see Task 11.
    private CudaNemotronHSsmStateCache? _activeSsm;

    /// <summary>The CPU model <see cref="LoadFromGguf"/> reused to resolve GGUF tensor names;
    /// disposed with this model so its dequantised F32 norm arrays are released. The
    /// <see cref="GgufFile"/> itself stays caller-owned (mirrors
    /// <see cref="DotLLM.Vulkan.VulkanNemotronHTransformerModel"/>'s identical field). Null on
    /// the <see cref="BuildFromPrebuiltWeights"/> (synthetic-fixture) path.</summary>
    private NemotronHTransformerModel? _cpuModel;

    private bool _disposed;

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _state.AllocatedBytes + _ssmCache.AllocatedBytes;

    /// <summary>Number of attention layers — the matching sparse KV-cache slot count.</summary>
    public int AttentionLayerCount => _attentionLayerCount;

    /// <summary>Creates a <see cref="CudaNemotronHKvCache"/> sized for this model.</summary>
    public CudaNemotronHKvCache CreateKvCache(int maxSeqLen)
    {
        _context.MakeCurrent();
        return new(_attentionLayerCount, Config.NumKvHeads, Config.HeadDim, maxSeqLen, _deviceId);
    }

    // ── Device-side per-layer weight structs ────────────────────────────────

    private readonly struct DeviceSsm
    {
        public required nint InWeight { get; init; }
        public required QuantizationType InQt { get; init; }
        public required int InInputDim { get; init; }
        public required int InOutputDim { get; init; }
        public required nint Conv1dWeightDevice { get; init; }  // F32 [dConv, convDim]
        public required nint Conv1dBiasDevice { get; init; }    // F32 [convDim]
        public required nint ADevice { get; init; }             // F32 [nHead]
        public required nint DDevice { get; init; }             // F32 [nHead]
        public required nint DtBiasDevice { get; init; }        // F32 [nHead]
        public required nint NormWeightDevice { get; init; }    // F32 [dInner]
        public required nint OutWeight { get; init; }
        public required QuantizationType OutQt { get; init; }
        public required int OutInputDim { get; init; }
        public required int OutOutputDim { get; init; }
        /// <summary>Per-tensor ssm_in / ssm_out output scales (#1038; 1 when the GGUF has none).</summary>
        public required float InScale { get; init; }
        public required float OutScale { get; init; }
    }

    private readonly struct DeviceAttn
    {
        public required nint QWeight { get; init; }
        public required QuantizationType QQt { get; init; }
        public required int QInputDim { get; init; }
        public required int QOutputDim { get; init; }
        public required nint KWeight { get; init; }
        public required QuantizationType KQt { get; init; }
        public required int KInputDim { get; init; }
        public required int KOutputDim { get; init; }
        public required nint VWeight { get; init; }
        public required QuantizationType VQt { get; init; }
        public required int VInputDim { get; init; }
        public required int VOutputDim { get; init; }
        public required nint OWeight { get; init; }
        public required QuantizationType OQt { get; init; }
        public required int OInputDim { get; init; }
        public required int OOutputDim { get; init; }
        public required int NumKvHeads { get; init; }
    }

    private readonly struct DeviceFfn
    {
        public required nint UpWeight { get; init; }
        public required QuantizationType UpQt { get; init; }
        public required int UpInputDim { get; init; }
        public required int UpOutputDim { get; init; }
        public required nint DownWeight { get; init; }
        public required QuantizationType DownQt { get; init; }
        public required int DownInputDim { get; init; }
        public required int DownOutputDim { get; init; }
    }

    private readonly struct DeviceLayer
    {
        public required nint AttnNormWeightDevice { get; init; } // F32 [hiddenSize]
        public required HybridLayerKind Kind { get; init; }
        public DeviceSsm? Ssm { get; init; }
        public DeviceAttn? Attention { get; init; }
        public DeviceFfn? Ffn { get; init; }
        /// <summary>Routed-MoE weights (nemotron_h_moe, #403); set instead of <see cref="Ffn"/> on an MoE FFN layer.</summary>
        public DeviceMoe? Moe { get; init; }
    }

    private CudaNemotronHTransformerModel(
        ModelConfig config,
        DeviceLayer[] layers,
        nint tokenEmbedHostPtr, QuantizationType tokenEmbedQt, long tokenEmbedRowBytes,
        nint outputNormDevice,
        nint outputDevice, QuantizationType outputQt, int outputOutputDim, int outputInputDim,
        bool ownsOutputDevice,
        int[] kvSlotForLayer, int attentionLayerCount,
        CudaNemotronHForwardState state, CudaNemotronHSsmStateCache ssmCache,
        CudaStream stream, CudaCublasHandle cublas, CudaContext context, CudaKernels kernels,
        int deviceId, nint dequantScratchDevice)
    {
        Config = config;
        _layers = layers;
        _tokenEmbedHostPtr = tokenEmbedHostPtr;
        _tokenEmbedQt = tokenEmbedQt;
        _tokenEmbedRowBytes = tokenEmbedRowBytes;
        _outputNormDevice = outputNormDevice;
        _outputDevice = outputDevice;
        _outputQt = outputQt;
        _outputOutputDim = outputOutputDim;
        _outputInputDim = outputInputDim;
        _ownsOutputDevice = ownsOutputDevice;
        _layout = config.HybridLayout!;
        _ssm = config.SsmConfig!.Value;
        _kvSlotForLayer = kvSlotForLayer;
        _attentionLayerCount = attentionLayerCount;
        _state = state;
        _ssmCache = ssmCache;
        _stream = stream;
        _cublas = cublas;
        _context = context;
        _kernels = kernels;
        _deviceId = deviceId;
        _dequantScratchF16Weight = dequantScratchDevice;

        _ssmLayerOrdinal = new int[config.NumLayers];
        int ssmOrdinal = 0;
        for (int i = 0; i < config.NumLayers; i++)
        {
            _ssmLayerOrdinal[i] = _layout.LayerKind[i] == HybridLayerKind.Ssm
                ? ssmOrdinal++
                : -1;
        }
        _numSsmLayers = ssmOrdinal;
    }

    /// <summary>
    /// Loads a NemotronH model from an opened GGUF file onto the given CUDA device. Reuses
    /// <c>NemotronHTransformerModel.LoadFromGguf</c> (CPU) for all GGUF tensor-name
    /// resolution and shape validation, then uploads the resulting weights to device memory —
    /// see this task's "Design decision" note for why.
    /// </summary>
    /// <param name="gguf">Opened GGUF file; must outlive the model (offloaded experts are read from its mapping).</param>
    /// <param name="config">Model configuration extracted from <paramref name="gguf"/>.</param>
    /// <param name="deviceId">CUDA device ordinal.</param>
    /// <param name="ptxDir">PTX directory, or null to auto-detect.</param>
    /// <param name="moeOffload">Routed-expert offload options for <c>nemotron_h_moe</c> (#1070); null = defaults plus the
    /// <c>DOTLLM_MOE_*</c> environment variables.</param>
    public static CudaNemotronHTransformerModel LoadFromGguf(
        GgufFile gguf, ModelConfig config, int deviceId = 0, string? ptxDir = null, MoeOffloadOptions? moeOffload = null)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);
        if (config.Architecture is not (Architecture.NemotronH or Architecture.NemotronHMoe))
            throw new ArgumentException(
                $"CudaNemotronHTransformerModel requires Architecture.NemotronH/NemotronHMoe, got {config.Architecture}.",
                nameof(config));
        if (config.HybridLayout is null)
            throw new ArgumentException("NemotronH config must have HybridLayout populated.", nameof(config));
        if (config.SsmConfig is null)
            throw new ArgumentException("NemotronH config must have SsmConfig populated.", nameof(config));

        // #1071: the model file keys the cold-expert calibration cache.
        var moeOptions = moeOffload ?? MoeOffloadOptions.WithEnvironmentFallback(null);
        moeOffload = moeOptions with { ModelPath = moeOptions.ModelPath ?? gguf.ShardPaths[0] };

        var cpuModel = NemotronHTransformerModel.LoadFromGguf(gguf, config);
        try
        {
            var cpuLayers = ExtractCpuLayers(cpuModel);
            var outputNormWeight = ExtractOutputNormWeight(cpuModel);
            var (tokenEmbedPtr, tokenEmbedQt) = ExtractTokenEmbed(cpuModel);
            var (outputPtr, outputQt, outputM, outputK) = ExtractOutput(cpuModel);

            var model = BuildFromPrebuiltWeights(
                config, cpuLayers, outputNormWeight,
                outputPtr, outputQt, outputM, outputK,
                tokenEmbedPtr, tokenEmbedQt,
                deviceId, ptxDir, moeOffload);
            model._cpuModel = cpuModel;
            return model;
        }
        catch
        {
            cpuModel.Dispose();
            throw;
        }
    }

    // ── CPU-model field extraction via reflection (mirrors VulkanNemotronHTransformerModel's
    // identical Field()/Extract* helpers — the fields are `private`, not `internal`, so
    // InternalsVisibleTo alone doesn't expose them). ─────────────────────────────────────────

    private static NemotronHLayerWeights[] ExtractCpuLayers(NemotronHTransformerModel m)
        => (NemotronHLayerWeights[])Field("_layers").GetValue(m)!;

    private static float[] ExtractOutputNormWeight(NemotronHTransformerModel m)
        => (float[])Field("_outputNormWeight").GetValue(m)!;

    private static (nint ptr, QuantizationType qt) ExtractTokenEmbed(NemotronHTransformerModel m)
        => ((nint)Field("_tokenEmbedWeight").GetValue(m)!,
            (QuantizationType)Field("_tokenEmbedQuantType").GetValue(m)!);

    private static (nint ptr, QuantizationType qt, int outputDim, int inputDim) ExtractOutput(
        NemotronHTransformerModel m)
        => ((nint)Field("_outputWeight").GetValue(m)!,
            (QuantizationType)Field("_outputQuantType").GetValue(m)!,
            (int)Field("_outputOutputDim").GetValue(m)!,
            (int)Field("_outputInputDim").GetValue(m)!);

    private static System.Reflection.FieldInfo Field(string name)
        => typeof(NemotronHTransformerModel).GetField(
               name,
               System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
           ?? throw new InvalidOperationException($"NemotronHTransformerModel.{name} field missing.");

    /// <inheritdoc/>
    public void Dispose()
    {
        _spillMonitor.Dispose();
        if (_disposed) return;
        _context.MakeCurrent();
        _state.Dispose();
        _ssmCache.Dispose();
        FreeIfNonZero(ref _dequantScratchF16Weight);
        FreeIfNonZero(ref _activF16InScratch);
        FreeIfNonZero(ref _activF16OutScratch);
        FreeIfNonZero(ref _nvfp4XQ8Scratch);
        FreeIfNonZero(ref _nvfp4XMetaScratch);
        DisposeMoe();
        DisposeNemLora();

        for (int i = 0; i < _layers.Length; i++)
            FreeLayer(_layers[i]);

        // _tokenEmbedHostPtr is a borrowed host pointer (mmap'd GGUF data or a caller-owned
        // fixture buffer) — never device memory, never freed here. See its field doc.
        nint outputNorm = _outputNormDevice;
        FreeIfNonZero(ref outputNorm);
        if (_ownsOutputDevice)
        {
            nint outputDevice = _outputDevice;
            FreeIfNonZero(ref outputDevice);
        }

        _kernels.Dispose();
        _cublas.Dispose();
        _stream.Dispose();
        _context.Dispose();
        _cpuModel?.Dispose();

        _disposed = true;
        GC.SuppressFinalize(this);
    }

    private static void FreeLayer(in DeviceLayer layer)
    {
        nint p = layer.AttnNormWeightDevice; FreeIfNonZero(ref p);
        if (layer.Ssm is { } s)
        {
            nint a = s.InWeight; FreeIfNonZero(ref a);
            nint b = s.Conv1dWeightDevice; FreeIfNonZero(ref b);
            nint c = s.Conv1dBiasDevice; FreeIfNonZero(ref c);
            nint d = s.ADevice; FreeIfNonZero(ref d);
            nint e = s.DDevice; FreeIfNonZero(ref e);
            nint f = s.DtBiasDevice; FreeIfNonZero(ref f);
            nint g = s.NormWeightDevice; FreeIfNonZero(ref g);
            nint h = s.OutWeight; FreeIfNonZero(ref h);
        }
        if (layer.Attention is { } at)
        {
            nint q = at.QWeight; FreeIfNonZero(ref q);
            nint k = at.KWeight; FreeIfNonZero(ref k);
            nint v = at.VWeight; FreeIfNonZero(ref v);
            nint o = at.OWeight; FreeIfNonZero(ref o);
        }
        if (layer.Ffn is { } ff)
        {
            nint up = ff.UpWeight; FreeIfNonZero(ref up);
            nint down = ff.DownWeight; FreeIfNonZero(ref down);
        }
        if (layer.Moe is { } moe) FreeMoe(moe);
    }

    // ── Shared device-upload primitives (reused by BuildFromPrebuiltWeights, Task 8) ────────
    //
    // #383: every allocator below takes the caller's `allocs` ledger and appends the fresh
    // device pointer to it immediately after cuMemAlloc succeeds (before the H2D copy) — so
    // BuildFromPrebuiltWeights' catch block can free every buffer allocated so far on a
    // mid-load throw, including ones that never made it into a DeviceLayer/DeviceSsm/DeviceAttn/
    // DeviceFfn record because the throw happened before that record's constructor returned.

    private static nint AllocDevice(long bytes, List<nint> allocs)
    {
        CudaDriverApi.cuMemAlloc_v2(out nint ptr, (nuint)bytes).ThrowOnError();
        allocs.Add(ptr);
        return ptr;
    }

    private static void CopyHtoD(nint dst, nint src, long bytes)
    {
        CudaDriverApi.cuMemcpyHtoD_v2(dst, src, (nuint)bytes).ThrowOnError();
    }

    private static void FreeIfNonZero(ref nint ptr)
    {
        if (ptr != 0) { CudaDriverApi.cuMemFree_v2(ptr); ptr = 0; }
    }

    /// <summary>Uploads a projection's raw quantized (or F32/F16) bytes from a host pointer
    /// (mmap'd GGUF data, or a synthetic fixture's unmanaged buffer) to a fresh device buffer.
    /// No PQ2_0 repack (unlike <c>CudaQwen3HybridDenseTransformerModel.UploadRawTensor</c>) —
    /// NemotronH GGUFs never carry PQ2_0 tensors.</summary>
    private static nint UploadRawTensorFromHost(nint hostPtr, QuantizationType qt, int outputDim, int inputDim, List<nint> allocs)
    {
        long bytes = Dequantize.RowByteSize(inputDim, qt) * outputDim;
        nint device = AllocDevice(bytes, allocs);
        CopyHtoD(device, hostPtr, bytes);
        return device;
    }

    /// <summary>Uploads an already-dequantised managed float array (e.g. <c>NormWeight</c>,
    /// <c>Conv1dWeight</c>, <c>AttnNormWeight</c> — every small per-layer F32 array
    /// <see cref="NemotronHLayerWeights"/>'s CPU loader already materialised) to device memory.</summary>
    private static nint UploadF32ArrayFrom(float[] data, List<nint> allocs)
    {
        long bytes = (long)data.Length * sizeof(float);
        nint device = AllocDevice(bytes, allocs);
        fixed (float* p = data)
        {
            CopyHtoD(device, (nint)p, bytes);
        }
        return device;
    }

    /// <summary>
    /// Builds a NemotronH CUDA model from caller-owned, pre-built <see cref="NemotronHLayerWeights"/> —
    /// the shared entry point for <see cref="LoadFromGguf"/> (Task 7) and the synthetic-fixture
    /// parity test (Task 13). Caller retains ownership of every host <see cref="nint"/> pointer
    /// (token embed, output, plus every projection inside <paramref name="cpuLayers"/>) — this
    /// method only reads from them to build fresh device buffers plus the retained
    /// <c>_tokenEmbedHostPtr</c> for per-call embedding dequant.
    /// </summary>
    internal static CudaNemotronHTransformerModel BuildFromPrebuiltWeights(
        ModelConfig config,
        NemotronHLayerWeights[] cpuLayers,
        float[] outputNormWeight,
        nint outputWeight, QuantizationType outputQt, int outputOutputDim, int outputInputDim,
        nint tokenEmbedWeight, QuantizationType tokenEmbedQt,
        int deviceId = 0, string? ptxDir = null, MoeOffloadOptions? moeOffload = null)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(cpuLayers);
        ArgumentNullException.ThrowIfNull(outputNormWeight);
        if (config.Architecture is not (Architecture.NemotronH or Architecture.NemotronHMoe))
            throw new ArgumentException(
                $"CudaNemotronHTransformerModel requires Architecture.NemotronH/NemotronHMoe, got {config.Architecture}.",
                nameof(config));
        if (config.HybridLayout is null)
            throw new ArgumentException("NemotronH config must have HybridLayout populated.", nameof(config));
        if (config.SsmConfig is null)
            throw new ArgumentException("NemotronH config must have SsmConfig populated.", nameof(config));
        if (cpuLayers.Length != config.NumLayers)
            throw new ArgumentException(
                $"cpuLayers length {cpuLayers.Length} != config.NumLayers {config.NumLayers}.", nameof(cpuLayers));

        var layout = config.HybridLayout!;
        var ssm = config.SsmConfig!.Value;
        int hiddenSize = config.HiddenSize;

        // #484: validate the PTX deployment BEFORE any CUDA resource exists. A bad or
        // incomplete ptxDir is by far the most common way this factory throws, and doing the
        // check up front means it can no longer orphan a context/stream/cuBLAS handle,
        // whatever the unwind path does (see CudaKernels.ResolveAndValidatePtxDirectory).
        ptxDir = CudaKernels.ResolveAndValidatePtxDirectory(ptxDir);

        // #383: context creation cannot leak on its own throw (nothing allocated yet), so it
        // stays outside the try/catch — everything created from here on is disposed on any
        // failure before rethrowing. `allocs` is the ledger every UploadXxx/AllocDevice call
        // below appends to the instant its cuMemAlloc succeeds, so a throw mid-layer-upload
        // (device OOM, or any future guard) leaves nothing unrecoverable, even for buffers that
        // never made it into a DeviceSsm/DeviceAttn/DeviceFfn/DeviceLayer record.
        var context = CudaContext.Create(deviceId);
        CudaStream? stream = null;
        CudaCublasHandle? cublas = null;
        CudaKernels? kernels = null;
        CudaNemotronHForwardState? state = null;
        CudaNemotronHSsmStateCache? ssmCache = null;
        var allocs = new List<nint>();
        try
        {
            stream = CudaStream.Create();
            cublas = CudaCublasHandle.Create();
            cublas.SetStream(stream);

            kernels = new CudaKernels(ptxDir);

            // nemotron_h_moe (#403): check the whole device footprint against free VRAM before uploading anything, and
            // size the routed scratch once for the largest prefill block (#1063 addendum: WDDM spills, it does not fail).
            // #1070: a model that does not fit (or --moe-offload on) keeps its routed experts on the host instead.
            bool hasMoe = cpuLayers.Any(l => l.Moe is not null);
            int moeBlock = Math.Max(1, Math.Min(MoeBlockTokens, config.MaxSequenceLength));
            var moeOptions = moeOffload ?? MoeOffloadOptions.WithEnvironmentFallback(null);
            bool offloadExperts = false;
            long gemmMaxK = 0, gemmMaxM = 0;
            if (hasMoe)
            {
                var estimate = EstimateDeviceBytes(config, cpuLayers, outputQt, outputOutputDim, outputInputDim,
                    planTokens: moeBlock, moeBlockTokens: moeBlock, out gemmMaxK, out gemmMaxM);
                offloadExperts = DecideMoeOffload(estimate, moeOptions);
            }

            long maxTileFloats = 0;

            // Output norm — always F32 [hiddenSize].
            nint outputNormDevice = UploadF32ArrayFrom(outputNormWeight, allocs);

            // lm_head — always uploaded as its own fresh device buffer (no tied-embedding aliasing
            // optimization; NemotronH's CPU loader already resolves the tied case at the host-pointer
            // level, so outputWeight here is already the correct source regardless).
            nint outputDevice = UploadRawTensorFromHost(outputWeight, outputQt, outputOutputDim, outputInputDim, allocs);
            // #1099: the LM head no longer sizes the dequant scratch (it was ~1 GiB of F16 for a 131k x 4096
            // head, held for the model's lifetime); GemmLmHead tiles it through the layer-sized scratch.

            long tokenEmbedRowBytes = Dequantize.RowByteSize(hiddenSize, tokenEmbedQt);

            // Per-layer upload.
            var layers = new DeviceLayer[config.NumLayers];
            var kvSlotForLayer = new int[config.NumLayers];
            int attentionLayerCount = 0;
            int numSsmLayers = 0;
            int maxIntermediate = 0;
            for (int i = 0; i < config.NumLayers; i++)
            {
                var cpuLayer = cpuLayers[i];
                nint attnNormDevice = UploadF32ArrayFrom(cpuLayer.AttnNormWeight, allocs);

                DeviceSsm? ssmDev = null;
                DeviceAttn? attnDev = null;
                DeviceFfn? ffnDev = null;
                DeviceMoe? moeDev = null;

                switch (layout.LayerKind[i])
                {
                    case HybridLayerKind.Ssm:
                        ssmDev = UploadDeviceSsmLayer(cpuLayer.Ssm!, ref maxTileFloats, allocs);
                        numSsmLayers++;
                        break;
                    case HybridLayerKind.Attention:
                        attnDev = UploadDeviceAttentionLayer(cpuLayer.Attention!, ref maxTileFloats, allocs);
                        kvSlotForLayer[i] = attentionLayerCount++;
                        break;
                    case HybridLayerKind.Ffn when cpuLayer.Moe is not null:
                        moeDev = UploadDeviceMoeLayer(cpuLayer.Moe, i, hiddenSize, ref maxTileFloats, allocs, offloadExperts);
                        break;
                    case HybridLayerKind.Ffn:
                        ffnDev = UploadDeviceFfnLayer(cpuLayer.Ffn!, ref maxTileFloats, allocs);
                        if (cpuLayer.Ffn!.UpOutputDim > maxIntermediate) maxIntermediate = cpuLayer.Ffn.UpOutputDim;
                        break;
                    default:
                        throw new InvalidOperationException(
                            $"Unknown HybridLayerKind {layout.LayerKind[i]} at layer {i}.");
                }
                if (layout.LayerKind[i] != HybridLayerKind.Attention) kvSlotForLayer[i] = -1;

                layers[i] = new DeviceLayer
                {
                    AttnNormWeightDevice = attnNormDevice,
                    Kind = layout.LayerKind[i],
                    Ssm = ssmDev,
                    Attention = attnDev,
                    Ffn = ffnDev,
                    Moe = moeDev,
                };
            }
            if (maxIntermediate == 0) maxIntermediate = hiddenSize;

            // Any RoPEConfig is ignored — nemotron_h applies no position encoding on
            // attention (issue #372); mirrors the CPU model.

            state = new CudaNemotronHForwardState(
                hiddenSize: hiddenSize,
                maxIntermediateSize: maxIntermediate,
                vocabSize: config.VocabSize,
                qElems: config.NumAttentionHeads * config.HeadDim,
                kvElems: config.NumKvHeads * config.HeadDim,
                inputProjectionDim: ssm.InputProjectionDim,
                convDim: ssm.ConvDim,
                dConv: ssm.DConv,
                dInner: ssm.DInner,
                nHead: ssm.NHead,
                nGroup: ssm.NGroup,
                dState: ssm.DState,
                maxSeqLen: config.MaxSequenceLength);

            ssmCache = new CudaNemotronHSsmStateCache(ssm, numSsmLayers);

            UpdateMaxTile(ref maxTileFloats, maxIntermediate); // dequant scratch floor for tiny models
            nint dequantScratchDevice = AllocDevice(maxTileFloats * sizeof(ushort), allocs);

            var model = new CudaNemotronHTransformerModel(
                config, layers,
                tokenEmbedWeight, tokenEmbedQt, tokenEmbedRowBytes,
                outputNormDevice,
                outputDevice, outputQt, outputOutputDim, outputInputDim, ownsOutputDevice: true,
                kvSlotForLayer, attentionLayerCount,
                state, ssmCache, stream, cublas, context, kernels, deviceId, dequantScratchDevice);
            model._dequantScratchElems = maxTileFloats;
            model._moeSpec = ComputeMoeSpec(layers, hiddenSize);
            if (hasMoe)
            {
                model.AllocateMoeScratch(moeBlock, coldLeg: offloadExperts && moeOptions.MayUseCpuLeg);

                // #1063 addendum / #1070: every lazily grown buffer is grown to its worst case for one block now, so a long
                // prompt cannot push the process over the budget mid-run (and the offload budget below measures it).
                model._state.EnsureCapacity(moeBlock);
                model.EnsureActivF16InScratch(moeBlock * gemmMaxK);
                model.EnsureActivF16OutScratch(moeBlock * gemmMaxM);
                model._gemmMaxK = gemmMaxK;
                model._gemmMaxM = gemmMaxM;
                if (offloadExperts) model.InitializeMoeOffload(cpuLayers, moeOptions);
            }
            // #1107 rule 2: prefill GEMMs over Q8_0/Q5_0/... dense projections expand ONE projection at a time into this F16
            // scratch (a bounded, load-time-admitted allocation: cuMemAlloc above throws if it does not fit, never spills).
            // Say so, with the byte cost, instead of leaving it implicit (#2432).
            Console.Error.WriteLine(
                $"[dotLLM.Cuda] nemotron_h prefill expands one dense projection at a time to F16: weight scratch " +
                $"{maxTileFloats * sizeof(ushort) >> 20} MiB" +
                (hasMoe ? $" + activation scratch {(long)moeBlock * (gemmMaxK + gemmMaxM) * sizeof(ushort) >> 20} MiB (admitted at load)" : "") +
                " (known expansion, #495/#1107).");
            return model;
        }
        catch
        {
            // Every upload above is a synchronous H2D copy (CopyHtoD -> cuMemcpyHtoD_v2, not
            // the *Async family Mamba3's loader uses) — no in-flight copy to drain first.
            state?.Dispose();
            ssmCache?.Dispose();

            for (int i = allocs.Count - 1; i >= 0; i--)
                FreeIfNonZeroValue(allocs[i]);

            kernels?.Dispose();
            cublas?.Dispose();
            stream?.Dispose();
            // CudaContext.Create (above) makes the context current on THIS thread, and this
            // catch runs synchronously on the same thread — no MakeCurrent() call is needed
            // here (matches #368's convention: only cross-thread entry points need an explicit
            // rebind before touching CUDA state).
            context.Dispose();
            throw;
        }
    }

    private static void FreeIfNonZeroValue(nint ptr)
    {
        if (ptr != 0) CudaDriverApi.cuMemFree_v2(ptr);
    }

    private static void UpdateMaxTile(ref long max, long candidate)
    {
        if (candidate > max) max = candidate;
    }

    private static DeviceSsm UploadDeviceSsmLayer(NemotronHSsmWeights w, ref long maxTileFloats, List<nint> allocs)
    {
        nint inDevice = UploadRawTensorFromHost(w.InWeight, w.InQuantType, w.InOutputDim, w.InInputDim, allocs);
        nint outDevice = UploadRawTensorFromHost(w.OutWeight, w.OutQuantType, w.OutOutputDim, w.OutInputDim, allocs);
        UpdateMaxTile(ref maxTileFloats, (long)w.InOutputDim * w.InInputDim);
        UpdateMaxTile(ref maxTileFloats, (long)w.OutOutputDim * w.OutInputDim);

        return new DeviceSsm
        {
            InWeight = inDevice, InQt = w.InQuantType, InInputDim = w.InInputDim, InOutputDim = w.InOutputDim,
            Conv1dWeightDevice = UploadF32ArrayFrom(w.Conv1dWeight, allocs),
            Conv1dBiasDevice = UploadF32ArrayFrom(w.Conv1dBias, allocs),
            ADevice = UploadF32ArrayFrom(w.A, allocs),
            DDevice = UploadF32ArrayFrom(w.D, allocs),
            DtBiasDevice = UploadF32ArrayFrom(w.DtBias, allocs),
            NormWeightDevice = UploadF32ArrayFrom(w.NormWeight, allocs),
            OutWeight = outDevice, OutQt = w.OutQuantType, OutInputDim = w.OutInputDim, OutOutputDim = w.OutOutputDim,
            InScale = w.InScale, OutScale = w.OutScale,
        };
    }

    private static DeviceAttn UploadDeviceAttentionLayer(NemotronHAttentionWeights w, ref long maxTileFloats, List<nint> allocs)
    {
        nint qDevice = UploadRawTensorFromHost(w.QWeight, w.QQuantType, w.QOutputDim, w.QInputDim, allocs);
        nint kDevice = UploadRawTensorFromHost(w.KWeight, w.KQuantType, w.KOutputDim, w.KInputDim, allocs);
        nint vDevice = UploadRawTensorFromHost(w.VWeight, w.VQuantType, w.VOutputDim, w.VInputDim, allocs);
        nint oDevice = UploadRawTensorFromHost(w.OWeight, w.OQuantType, w.OOutputDim, w.OInputDim, allocs);
        UpdateMaxTile(ref maxTileFloats, (long)w.QOutputDim * w.QInputDim);
        UpdateMaxTile(ref maxTileFloats, (long)w.KOutputDim * w.KInputDim);
        UpdateMaxTile(ref maxTileFloats, (long)w.VOutputDim * w.VInputDim);
        UpdateMaxTile(ref maxTileFloats, (long)w.OOutputDim * w.OInputDim);

        return new DeviceAttn
        {
            QWeight = qDevice, QQt = w.QQuantType, QInputDim = w.QInputDim, QOutputDim = w.QOutputDim,
            KWeight = kDevice, KQt = w.KQuantType, KInputDim = w.KInputDim, KOutputDim = w.KOutputDim,
            VWeight = vDevice, VQt = w.VQuantType, VInputDim = w.VInputDim, VOutputDim = w.VOutputDim,
            OWeight = oDevice, OQt = w.OQuantType, OInputDim = w.OInputDim, OOutputDim = w.OOutputDim,
            NumKvHeads = w.NumKvHeads,
        };
    }

    private static DeviceFfn UploadDeviceFfnLayer(NemotronHFfnWeights w, ref long maxTileFloats, List<nint> allocs)
    {
        nint upDevice = UploadRawTensorFromHost(w.UpWeight, w.UpQuantType, w.UpOutputDim, w.UpInputDim, allocs);
        nint downDevice = UploadRawTensorFromHost(w.DownWeight, w.DownQuantType, w.DownOutputDim, w.DownInputDim, allocs);
        UpdateMaxTile(ref maxTileFloats, (long)w.UpOutputDim * w.UpInputDim);
        UpdateMaxTile(ref maxTileFloats, (long)w.DownOutputDim * w.DownInputDim);

        return new DeviceFfn
        {
            UpWeight = upDevice, UpQt = w.UpQuantType, UpInputDim = w.UpInputDim, UpOutputDim = w.UpOutputDim,
            DownWeight = downDevice, DownQt = w.DownQuantType, DownInputDim = w.DownInputDim, DownOutputDim = w.DownOutputDim,
        };
    }

    /// <summary>
    /// Dispatches one linear projection <c>Y[seqLen,m] = X[seqLen,k] @ W[m,k]^T</c> by quant
    /// type. F32 weights go straight through cuBLAS. Q8_0 decode (seqLen==1) uses the direct
    /// F32-in/F32-out quantized GEMV kernel. Every other quant format (F16, K-quants, IQ-quants)
    /// funnels through an F16 dequant-then-cuBLAS-HGEMM round trip. Verbatim copy of
    /// <c>CudaQwen3HybridDenseTransformerModel.Gemm</c> minus its I2_S/PQ2_0 branches (NemotronH
    /// GGUFs never carry ternary/PQ2_0 tensors).
    /// </summary>
    /// <summary>
    /// <c>y[seqLen, m] = scale · (x[seqLen, k] @ W[m, k]ᵀ)</c>. <paramref name="scale"/> is the weight's
    /// per-tensor <c>X.scale</c> (#1038), applied to the output as llama.cpp's <c>build_lora_mm</c> does.
    /// </summary>
    private void Gemm(nint weight, QuantizationType qt, nint x, nint y, int m, int k, int seqLen, float scale = 1.0f)
    {
        GemmUnscaled(weight, qt, x, y, m, k, seqLen, scale, out bool scaleApplied);
        if (!scaleApplied && scale != 1.0f)
            _kernels.LaunchScaleF32Inplace(y, checked(seqLen * m), scale, _stream.Handle);
    }

    private void GemmUnscaled(nint weight, QuantizationType qt, nint x, nint y, int m, int k, int seqLen,
                              float scale, out bool scaleApplied)
    {
        nint streamH = _stream.Handle;
        scaleApplied = false;

        if (qt == QuantizationType.NVFP4 && seqLen == 1)
        {
            // #1061: quantize the token to int8 once (the CPU's Q8_0 activation quantizer, byte for byte),
            // then the dp4a GEMV; #1038's FP32-activation GEMV for small (launch-bound) weights or when the
            // dp4a kernels are not loaded. Either way the per-tensor scale is folded into the kernel.
            if (_kernels.UseNvfp4Dp4a(m, k))
            {
                EnsureNvfp4Q8Scratch(k);
                _kernels.LaunchPQ2_0Dp4aQuantizeX(x, _nvfp4XQ8Scratch, _nvfp4XMetaScratch, k, streamH);
                _kernels.LaunchNvfp4GemvQ8(weight, _nvfp4XQ8Scratch, _nvfp4XMetaScratch, y, m, k, scale, streamH);
            }
            else
            {
                _kernels.LaunchNvfp4GemvF32(weight, x, y, m, k, scale, streamH);
            }
            scaleApplied = true;
            return;
        }

        if (qt == QuantizationType.F32)
        {
            CudaGemm.LinearF32(_cublas.Handle, x, weight, y, seqLen, k, m, streamH);
            return;
        }

        if (seqLen == 1)
        {
            if (qt == QuantizationType.Q8_0)
            {
                _kernels.LaunchQuantizedGemvF32In(weight, x, y, m, k, streamH);
                return;
            }

            if (qt == QuantizationType.F16
                || _kernels.HasMmq(qt)
                || _kernels.HasQuantizedGemvKernel(qt))
            {
                EnsureActivF16InScratch(k);
                EnsureActivF16OutScratch(m);
                _kernels.LaunchConvertF32ToF16(x, _activF16InScratch, k, streamH);

                if (qt == QuantizationType.F16)
                {
                    CudaGemm.GemvF16(_cublas.Handle, weight, _activF16InScratch,
                        _activF16OutScratch, m, k, streamH);
                }
                else if (_kernels.HasMmq(qt) && !CudaKernels.ForceDirectGemv)
                {
                    _kernels.LaunchQuantizedGemvMmq(weight, qt,
                        _activF16InScratch, _activF16OutScratch, m, k, preqScratch: 0, streamH);
                }
                else
                {
                    _kernels.LaunchQuantizedGemv(weight, qt,
                        _activF16InScratch, _activF16OutScratch, m, k, streamH);
                }

                _kernels.LaunchConvertF16ToF32(_activF16OutScratch, y, m, streamH);
                return;
            }
        }

        // Prefill (seqLen > 1) and decode fallback for any quant format without a direct path.
        long totalElems = (long)m * k;
        int totalElemsI = checked((int)totalElems);
        int activInElems = checked((int)((long)seqLen * k));
        int activOutElems = checked((int)((long)seqLen * m));
        EnsureActivF16InScratch(activInElems);
        EnsureActivF16OutScratch(activOutElems);

        _kernels.LaunchDequantToF16(weight, qt, _dequantScratchF16Weight, totalElemsI, streamH);
        _kernels.LaunchConvertF32ToF16(x, _activF16InScratch, activInElems, streamH);

        if (qt == QuantizationType.NVFP4)
        {
            // #1038: the product before X.scale (~1e-4 in Bolt) is ~10^4 x the real output and overflows an
            // FP16 output or FP16 accumulation (NaN logits). Accumulate and write FP32; Gemm then scales.
            CudaGemm.LinearF16InF32Out(_cublas.Handle, _activF16InScratch, _dequantScratchF16Weight,
                y, seqLen, k, m, streamH);
            return;
        }

        CudaGemm.LinearF16(_cublas.Handle, _activF16InScratch, _dequantScratchF16Weight,
            _activF16OutScratch, seqLen, k, m, streamH);
        _kernels.LaunchConvertF16ToF32(_activF16OutScratch, y, activOutElems, streamH);
    }

    /// <summary>
    /// The LM head over <paramref name="seqLen"/> rows (issue #1099). This host has no packed multi-row
    /// kernel, and every prefill computes all rows' logits, so a multi-row head goes through dequant +
    /// cuBLAS in output-row tiles that fit the layer-sized scratch (<see cref="CudaWideProjection"/>)
    /// instead of a whole <c>[vocab, hidden]</c> F16 copy.
    /// </summary>
    private void GemmLmHead(nint weight, QuantizationType qt, nint x, nint y, int m, int k, int seqLen)
    {
        if (seqLen == 1 || (long)m * k <= _dequantScratchElems || !CudaWideProjection.SupportsRowTiles(qt))
        {
            Gemm(weight, qt, x, y, m, k, seqLen);
            return;
        }

        int tileRows = CudaWideProjection.TileRows(m, k, _dequantScratchElems);
        if (!_warnedLmHeadTiled)
        {
            _warnedLmHeadTiled = true;
            Console.Error.WriteLine(
                $"[dotLLM.Cuda] LM head ({qt}) has no packed multi-row kernel: {seqLen}-row logits dequantize it in " +
                $"{(m + tileRows - 1) / tileRows} tiles of {(long)tileRows * k * sizeof(ushort) >> 20} MiB F16 " +
                $"instead of one {(long)m * k * sizeof(ushort) >> 20} MiB copy (issue #1099).");
        }
        nint streamH = _stream.Handle;
        int activInElems = checked(seqLen * k);
        int activOutElems = checked(seqLen * m);
        EnsureActivF16InScratch(activInElems);
        _kernels.LaunchConvertF32ToF16(x, _activF16InScratch, activInElems, streamH);
        if (qt == QuantizationType.NVFP4)
        {
            // #1038: NVFP4's pre-scale product overflows FP16, so accumulate and write FP32 (as Gemm does).
            _lmHeadDequantTiles += CudaWideProjection.RunTiled(_kernels, _cublas.Handle, weight, qt,
                _activF16InScratch, y, f32Out: true, m, k, seqLen, _dequantScratchF16Weight, tileRows, streamH);
            return;
        }
        EnsureActivF16OutScratch(activOutElems);
        _lmHeadDequantTiles += CudaWideProjection.RunTiled(_kernels, _cublas.Handle, weight, qt,
            _activF16InScratch, _activF16OutScratch, f32Out: false, m, k, seqLen,
            _dequantScratchF16Weight, tileRows, streamH);
        _kernels.LaunchConvertF16ToF32(_activF16OutScratch, y, activOutElems, streamH);
    }

    /// <summary>Test hook (issue #1099): LM-head dequant tiles launched since the model was created.</summary>
    internal int LmHeadDequantTiles => _lmHeadDequantTiles;

    private void EnsureActivF16InScratch(long halfs)
    {
        if (halfs <= _activF16InScratchElems) return;
        FreeIfNonZero(ref _activF16InScratch);
        CudaDriverApi.cuMemAlloc_v2(out _activF16InScratch, (nuint)(halfs * sizeof(ushort))).ThrowOnError();
        _activF16InScratchElems = halfs;
    }

    private void EnsureNvfp4Q8Scratch(long elems)
    {
        if (elems <= _nvfp4XQ8ScratchElems) return;
        FreeIfNonZero(ref _nvfp4XQ8Scratch);
        FreeIfNonZero(ref _nvfp4XMetaScratch);
        CudaDriverApi.cuMemAlloc_v2(out _nvfp4XQ8Scratch, (nuint)elems).ThrowOnError();
        CudaDriverApi.cuMemAlloc_v2(out _nvfp4XMetaScratch,
            (nuint)(elems / CudaKernels.Pq2_0Dp4aQuantBlock * 8)).ThrowOnError();
        _nvfp4XQ8ScratchElems = elems;
    }

    private void EnsureActivF16OutScratch(long halfs)
    {
        if (halfs <= _activF16OutScratchElems) return;
        FreeIfNonZero(ref _activF16OutScratch);
        CudaDriverApi.cuMemAlloc_v2(out _activF16OutScratch, (nuint)(halfs * sizeof(ushort))).ThrowOnError();
        _activF16OutScratchElems = halfs;
    }

    /// <summary>
    /// Embedding lookup via per-call host-side row dequant (see this task's design note) —
    /// writes <paramref name="tokenIds"/>.Length rows of <paramref name="hiddenSize"/> floats
    /// each into the device buffer <paramref name="hiddenDevice"/>. Mirrors
    /// <c>NemotronHTransformerModel.EmbedTokens</c> (CPU) exactly: F32 straight copy, F16
    /// widened via <c>TensorPrimitives.ConvertToSingle</c>, everything else via
    /// <c>Dequantize.ToFloat32</c>.
    /// </summary>
    private void Embed(ReadOnlySpan<int> tokenIds, nint hiddenDevice, int hiddenSize)
    {
        int seqLen = tokenIds.Length;
        float[] hostRows = new float[seqLen * hiddenSize];

        for (int t = 0; t < seqLen; t++)
        {
            int tokenId = tokenIds[t];
            if ((uint)tokenId >= (uint)Config.VocabSize)
                throw new ArgumentOutOfRangeException(nameof(tokenIds),
                    $"Token ID {tokenId} at position {t} is out of range [0, {Config.VocabSize}).");

            Span<float> dst = hostRows.AsSpan(t * hiddenSize, hiddenSize);
            nint rowPtr = _tokenEmbedHostPtr + (nint)((long)tokenId * _tokenEmbedRowBytes);

            if (_tokenEmbedQt == QuantizationType.F32)
            {
                new ReadOnlySpan<float>((float*)rowPtr, hiddenSize).CopyTo(dst);
            }
            else if (_tokenEmbedQt == QuantizationType.F16)
            {
                var src = new ReadOnlySpan<Half>((Half*)rowPtr, hiddenSize);
                System.Numerics.Tensors.TensorPrimitives.ConvertToSingle(src, dst);
            }
            else
            {
                Dequantize.ToFloat32(rowPtr, hiddenSize, _tokenEmbedQt, dst);
            }
        }

        fixed (float* p = hostRows)
        {
            // #2332: the embedding LoRA on the host rows (this host embeds on the CPU and uploads), the shared CPU reference; a null / zero-scale adapter is a no-op
            if (_nemLora is { } embLora) DotLLM.Models.Architectures.ModelSiteLora.AddEmbeddingRows(embLora.Source, tokenIds, p, hiddenSize, _modelSite?.HostEmbeddingG(embLora.Source) ?? 0);
            CopyHtoD(hiddenDevice, (nint)p, (long)hostRows.Length * sizeof(float));
        }
    }

    /// <summary>
    /// Mamba2 SSM sub-layer forward — reads pre-normed activations from
    /// <c>_state.NormOutput</c> and writes the ssm_out projection back into the same buffer.
    /// Advances the per-layer conv/SSM recurrent state in place. See this task's reference note
    /// for how this 11-operation CUDA sequence maps onto the CPU/Vulkan 12-step numbering (two
    /// steps are fused into the Task 1 scan kernel).
    /// </summary>
    private void ForwardSsmBody(in DeviceSsm ssmW, int absoluteLayerIndex, int seqLen, int hiddenSize, float eps)
    {
        int dInner = _ssm.DInner;
        int dConv = _ssm.DConv;
        int nHead = _ssm.NHead;
        int headDim = _ssm.HeadDim;
        int dState = _ssm.DState;
        int nGroup = _ssm.NGroup;
        int convDim = _ssm.ConvDim;
        int groupDim = dInner / nGroup;
        int inProjDim = _ssm.InputProjectionDim;
        int bcDim = nGroup * dState;
        int dtOffset = 2 * dInner + 2 * nGroup * dState;
        nint streamH = _stream.Handle;

        int ssmOrdinal = _ssmLayerOrdinal[absoluteLayerIndex];
        var activeSsm = _activeSsm ?? _ssmCache;
        nint convStatePtr = activeSsm.GetConvStatePtr(ssmOrdinal);
        nint ssmStatePtr = activeSsm.GetSsmStatePtr(ssmOrdinal);

        // 1. ssm_in GEMM: NormOutput[seqLen, hiddenSize] -> Zxbcdt[seqLen, inProjDim].
        Gemm(ssmW.InWeight, ssmW.InQt, _state.NormOutput, _state.Zxbcdt, inProjDim, hiddenSize, seqLen, ssmW.InScale);
        ApplyNemLora("in_proj", _state.NormOutput, _state.Zxbcdt, seqLen);   // after the per-tensor scale (#2143)

        // 2. ConvInput = concat(conv_state, xBC rows sliced out of Zxbcdt).
        long convDimBytes = (long)convDim * sizeof(float);
        long inProjRowBytes = (long)inProjDim * sizeof(float);
        if (dConv > 1)
        {
            long convStateBytes = (long)(dConv - 1) * convDim * sizeof(float);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.ConvInput, convStatePtr, (nuint)convStateBytes, streamH).ThrowOnError();
        }
        for (int t = 0; t < seqLen; t++)
        {
            nint src = _state.Zxbcdt + (nint)((long)t * inProjRowBytes + (long)dInner * sizeof(float));
            nint dst = _state.ConvInput + (nint)((long)(dConv - 1 + t) * convDimBytes);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(dst, src, (nuint)convDimBytes, streamH).ThrowOnError();
        }

        // 3. Conv1d causal -> XBC. Reuses the existing generic conv1d_causal_f32 kernel as-is.
        _kernels.LaunchConv1dCausalF32(_state.ConvInput, ssmW.Conv1dWeightDevice, ssmW.Conv1dBiasDevice, _state.XBC,
            dConv, convDim, seqLen, streamH);

        // 4. SiLU on XBC in place.
        _kernels.LaunchSiluF32(_state.XBC, (long)seqLen * convDim, streamH);

        // 5. Save the trailing (dConv-1) rows of ConvInput (pre-SiLU) back into conv_state.
        if (dConv > 1)
        {
            long convStateBytes = (long)(dConv - 1) * convDim * sizeof(float);
            nint src = _state.ConvInput + (nint)((long)seqLen * convDimBytes);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(convStatePtr, src, (nuint)convStateBytes, streamH).ThrowOnError();
        }

        // 6. Extract the RAW dt slice (bias-add + guarded softplus are fused into the scan
        // kernel launched in step 8 — see Task 1).
        long dtRowBytes = (long)nHead * sizeof(float);
        for (int t = 0; t < seqLen; t++)
        {
            nint src = _state.Zxbcdt + (nint)((long)t * inProjRowBytes + (long)dtOffset * sizeof(float));
            nint dst = _state.DtBuffer + (nint)((long)t * dtRowBytes);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(dst, src, (nuint)dtRowBytes, streamH).ThrowOnError();
        }

        // 7. Split XBC[t,:] = [x | B | C] into SsmX / SsmB / SsmC.
        long xRowBytes = (long)dInner * sizeof(float);
        long bcRowBytes = (long)bcDim * sizeof(float);
        for (int t = 0; t < seqLen; t++)
        {
            nint rowBase = _state.XBC + (nint)((long)t * convDimBytes);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.SsmX + (nint)((long)t * xRowBytes), rowBase,
                (nuint)xRowBytes, streamH).ThrowOnError();
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.SsmB + (nint)((long)t * bcRowBytes), rowBase + (nint)xRowBytes,
                (nuint)bcRowBytes, streamH).ThrowOnError();
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.SsmC + (nint)((long)t * bcRowBytes),
                rowBase + (nint)(xRowBytes + bcRowBytes), (nuint)bcRowBytes, streamH).ThrowOnError();
        }

        // 8. Mamba2 selective scan — dt bias-add, guarded softplus, decay, and the D-skip term
        // are ALL fused into this one launch (see Task 1's kernel documentation).
        _kernels.LaunchMamba2SelectiveScanF32(
            ssmStatePtr, _state.SsmX, _state.DtBuffer, ssmW.DtBiasDevice, ssmW.ADevice, ssmW.DDevice,
            _state.SsmB, _state.SsmC, _state.SsmY,
            nHead, headDim, dState, nGroup, seqLen, streamH);

        // 9. Extract z = Zxbcdt[t, 0..dInner) into SsmZ (strided source row, contiguous dest).
        for (int t = 0; t < seqLen; t++)
        {
            nint src = _state.Zxbcdt + (nint)((long)t * inProjRowBytes);
            nint dst = _state.SsmZ + (nint)((long)t * xRowBytes);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(dst, src, (nuint)xRowBytes, streamH).ThrowOnError();
        }

        // 10. SwiGLU gating in place: SsmY = SiLU(SsmZ) * SsmY. Safe to alias up==output — see
        // this task's reference note.
        _kernels.LaunchSwiGLUF32(_state.SsmZ, _state.SsmY, _state.SsmY, dInner, seqLen, streamH);

        // 11. Group RMSNorm on SsmY in place.
        _kernels.LaunchGroupRmsNormF32(_state.SsmY, ssmW.NormWeightDevice, eps, seqLen, nGroup, groupDim, streamH);

        // 12. ssm_out projection into NormOutput.
        Gemm(ssmW.OutWeight, ssmW.OutQt, _state.SsmY, _state.NormOutput, hiddenSize, dInner, seqLen, ssmW.OutScale);
        ApplyNemLora("out_proj", _state.SsmY, _state.NormOutput, seqLen);
    }

    /// <summary>
    /// GQA attention sub-layer forward — reads pre-normed activations from
    /// <c>_state.NormOutput</c> and writes the o_proj result back into the same buffer.
    /// <paramref name="positions"/> is the HOST-side position span (needed by
    /// <see cref="IKvCache.Update(DotLLM.Core.Tensors.TensorRef, DotLLM.Core.Tensors.TensorRef, ReadOnlySpan{int}, int)"/>'s
    /// signature); <c>_state.PositionsDevice</c> (uploaded once
    /// per <c>Forward</c> call by Task 11) is the device-side copy RoPE reads from.
    /// </summary>
    private void ForwardAttentionBody(
        in DeviceAttn attn, int absoluteLayerIndex, int seqLen, ReadOnlySpan<int> positions,
        int numHeads, int numKvHeads, int headDim, IKvCache? kvCache)
    {
        int kvStride = numKvHeads * headDim;
        nint streamH = _stream.Handle;

        Gemm(attn.QWeight, attn.QQt, _state.NormOutput, _state.QScratch, attn.QOutputDim, attn.QInputDim, seqLen);
        Gemm(attn.KWeight, attn.KQt, _state.NormOutput, _state.KScratch, attn.KOutputDim, attn.KInputDim, seqLen);
        Gemm(attn.VWeight, attn.VQt, _state.NormOutput, _state.VScratch, attn.VOutputDim, attn.VInputDim, seqLen);
        ApplyNemLora("q_proj", _state.NormOutput, _state.QScratch, seqLen);
        ApplyNemLora("k_proj", _state.NormOutput, _state.KScratch, seqLen);
        ApplyNemLora("v_proj", _state.NormOutput, _state.VScratch, seqLen);

        // NO position encoding here (issue #372): llama.cpp's nemotron-h.cpp and HF's
        // NemotronHAttention rotate nothing — position information comes entirely
        // from the Mamba2 layers. Mirrors the CPU model's ForwardAttentionBody.

        if (kvCache is not null)
        {
            int kvSlot = _kvSlotForLayer[absoluteLayerIndex];
            if (kvSlot < 0)
                throw new InvalidOperationException(
                    $"Layer {absoluteLayerIndex} has no KV-cache slot (not an attention layer).");

            var kRef = new TensorRef(seqLen, kvStride, DType.Float32, _deviceId, _state.KScratch);
            var vRef = new TensorRef(seqLen, kvStride, DType.Float32, _deviceId, _state.VScratch);
            if (kvCache is CudaNemotronHKvCache cudaKvCache)
                cudaKvCache.UpdateDevice(kRef, vRef, positions, kvSlot, streamH);
            else
                kvCache.Update(kRef, vRef, positions, kvSlot);

            int seqKv = kvCache.CurrentLength;
            TensorRef cachedK = kvCache.GetKeysRef(kvSlot);
            TensorRef cachedV = kvCache.GetValuesRef(kvSlot);

            _kernels.LaunchAttentionF32(_state.QScratch, cachedK.DataPointer, cachedV.DataPointer, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqKv, numHeads, numKvHeads, headDim,
                positionOffset: positions[0], slidingWindow: 0, streamH);
        }
        else
        {
            _kernels.LaunchAttentionF32(_state.QScratch, _state.KScratch, _state.VScratch, _state.AttnOutput,
                seqQ: seqLen, seqKv: seqLen, numHeads, numKvHeads, headDim,
                positionOffset: 0, slidingWindow: 0, streamH);
        }

        Gemm(attn.OWeight, attn.OQt, _state.AttnOutput, _state.NormOutput, attn.OOutputDim, attn.OInputDim, seqLen);
        ApplyNemLora("o_proj", _state.AttnOutput, _state.NormOutput, seqLen);
    }

    /// <summary>Squared-ReLU FFN sub-layer forward (no gate) — up -> relu² -> down, reads/writes
    /// <c>_state.NormOutput</c>. Matches <c>NemotronHTransformerModel.ForwardFfnBody</c> exactly.</summary>
    private void ForwardFfnBody(in DeviceFfn ffn, int seqLen, int hiddenSize)
    {
        int intermediateSize = ffn.UpOutputDim;
        nint streamH = _stream.Handle;

        Gemm(ffn.UpWeight, ffn.UpQt, _state.NormOutput, _state.FfnIntermediate, ffn.UpOutputDim, ffn.UpInputDim, seqLen);
        ApplyNemLora("up_proj", _state.NormOutput, _state.FfnIntermediate, seqLen);
        _kernels.LaunchReluSquaredInplaceF32(_state.FfnIntermediate, seqLen * intermediateSize, streamH);
        Gemm(ffn.DownWeight, ffn.DownQt, _state.FfnIntermediate, _state.NormOutput, ffn.DownOutputDim, ffn.DownInputDim, seqLen);
        ApplyNemLora("down_proj", _state.FfnIntermediate, _state.NormOutput, seqLen);
    }

    /// <summary>Uploads the current call's host position span to <c>_state.PositionsDevice</c>
    /// (RoPE reads positions from device memory; <c>Embed</c> reads token ids from the host span
    /// directly, no upload needed there).</summary>
    /// <remarks>Unlike every other per-call buffer in <see cref="CudaNemotronHForwardState"/>,
    /// <c>PositionsDevice</c> is fixed-size (allocated once at <c>maxSeqLen</c> ints, never grown
    /// by <see cref="CudaNemotronHForwardState.EnsureCapacity"/>) — so a caller passing
    /// <c>positions.Length</c> greater than that fixed capacity would otherwise write past the
    /// buffer with no diagnostic. The per-element range check in <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?)"/>
    /// only catches monotonically-increasing overruns (a position value &gt;= maxSeq), not this
    /// case (e.g. duplicate/non-monotonic positions with <c>seqLen &gt; maxSeqLen</c>), so this
    /// guard checks the buffer's real allocated capacity directly instead.</remarks>
    private void UploadPositions(ReadOnlySpan<int> positions)
    {
        if (positions.Length > _state.MaxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(positions),
                $"positions.Length {positions.Length} exceeds the fixed PositionsDevice capacity " +
                $"{_state.MaxSeqLen}.");

        fixed (int* p = positions)
        {
            CudaDriverApi.cuMemcpyHtoD_v2(_state.PositionsDevice, (nint)p,
                (nuint)(positions.Length * sizeof(int))).ThrowOnError();
        }
    }

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId)
        => Forward(tokenIds, positions, deviceId, kvCache: null);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache)
    {
        int seqLen = tokenIds.Length;
        if (seqLen == 0 || seqLen != positions.Length)
            throw new ArgumentException("tokenIds and positions must have equal, non-zero length.");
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

        // Argument checks and device-memory admission come first (#2539): a refused forward leaves the model-owned state (and its adapter owner) as it was.
        _context.MakeCurrent();
        if (_offload is not null) AdmitOffloadForwardGrowth(seqLen);
        _state.EnsureCapacity(seqLen);

        // #1786: a forward on the model-owned SSM state that starts at position 0 is a new sequence (with or without a KV cache, #2531): drop the
        // previous prompt's conv history and SSM state (mirrors the CPU host). Threaded state is never touched. The reset comes before the owner bind below.
        if (_activeSsm is null && positions[0] == 0)
            ResetSequenceState();
        // #2143: the SSM / conv state and the cached K/V are functions of the adapter that wrote them; never continue them under another (or the base model).
        {
            var bound = _activeSsm ?? _ssmCache;
            var applied = _nemLora?.Source;
            if (NemotronHLora.BindOwners(kvCache is null ? null : new NemotronHLora.KvOwnerView(kvCache, kvCache.CurrentLength), bound, applied, positions[0] > 0, LoraOwnerMutant))
            {
                _context.MakeCurrent();
                bound.Reset();   // another owner's stale history at position 0: a new sequence
                NemotronHLora.RebindState(bound, applied);
            }
        }

        _context.MakeCurrent();
        nint streamH = _stream.Handle;
        if (_offload is not null)
        {
            MoeTelemetry.RecordTokens(seqLen);
            _offload.BeginForward(seqLen);   // promote-only admission's copy budget for this forward (#1071)
        }

        UploadPositions(positions);
        Embed(tokenIds, _state.HiddenState, hiddenSize);

        for (int layer = 0; layer < _layers.Length; layer++)
        {
            var lw = _layers[layer];
            if (_nemLora is { } nemHook) nemHook.Layer = layer;

            // Save residual snapshot, then pre-sublayer RMSNorm into NormOutput — shared by all
            // three sub-layer kinds.
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.Residual, _state.HiddenState,
                (nuint)((long)seqLen * hiddenSize * sizeof(float)), streamH).ThrowOnError();
            _kernels.LaunchRmsNormF32(_state.HiddenState, lw.AttnNormWeightDevice, _state.NormOutput,
                hiddenSize, eps, seqLen, streamH);

            switch (lw.Kind)
            {
                case HybridLayerKind.Ffn when lw.Moe is not null:
                    ForwardMoeBody(lw.Moe, seqLen, hiddenSize);
                    break;
                case HybridLayerKind.Ffn:
                    ForwardFfnBody(lw.Ffn!.Value, seqLen, hiddenSize);
                    break;
                case HybridLayerKind.Attention:
                    ForwardAttentionBody(lw.Attention!.Value, layer, seqLen, positions,
                        numHeads, numKvHeads, headDim, kvCache);
                    break;
                case HybridLayerKind.Ssm:
                    ForwardSsmBody(lw.Ssm!.Value, layer, seqLen, hiddenSize, eps);
                    break;
                default:
                    throw new InvalidOperationException(
                        $"Unknown HybridLayerKind {lw.Kind} at layer {layer}.");
            }

            // Residual add: HiddenState = Residual + NormOutput (NormOutput holds this
            // sub-layer's output — every ForwardXBody writes back into NormOutput).
            _kernels.LaunchAddF32(_state.Residual, _state.NormOutput, _state.HiddenState,
                seqLen * hiddenSize, streamH);
        }

        // Final RMSNorm over every row (matches the CPU host, which normalizes all seqLen rows
        // before the lm_head GEMM — unlike Qwen3HybridDense's optional lastTokenLogitsOnly this
        // model does not need since NemotronH's realistic vocab sizes don't hit the VRAM ceiling
        // that optimization exists for).
        _kernels.LaunchRmsNormF32(_state.HiddenState, _outputNormDevice, _state.HiddenState,
            hiddenSize, eps, seqLen, streamH);

        GemmLmHead(_outputDevice, _outputQt, _state.HiddenState, _state.Logits,
             _outputOutputDim, _outputInputDim, seqLen);
        if (_nemLora is { } headLora) _modelSite!.ApplyHead(headLora.Weights, _state.HiddenState, _state.Logits, f16: false, seqLen, streamH);   // #2332: LM-head LoRA on the raw logits

        // cuMemcpyDtoH_v2 does not implicitly wait for this model's non-default _stream —
        // synchronize first (mirrors CudaQwen3HybridDenseTransformerModel's identical D2H tail).
        _stream.Synchronize();
        _offload?.HarvestCopyWait();
        _offload?.EndForward(seqLen);

        var shape = new TensorShape(seqLen, vocabSize);
        var result = UnmanagedTensor.Allocate(shape, DType.Float32, deviceId);
        CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer, _state.Logits,
            (nuint)((long)seqLen * vocabSize * sizeof(float))).ThrowOnError();

        return result;
    }

    /// <summary>
    /// Forward with a caller-supplied per-sequence SSM state (the per-token recurrent state the
    /// continuous-batch scheduler threads so concurrent sequences don't share the model-owned
    /// default). Null falls back to the model-owned <c>_ssmCache</c> (single-sequence behaviour).
    /// Attention layers use <paramref name="kvCache"/> as usual. Mirrors
    /// <c>NemotronHTransformerModel.Forward(..., ISsmState?)</c> exactly.
    /// </summary>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions,
                           int deviceId, IKvCache? kvCache, ISsmState? ssmState)
    {
        _context.MakeCurrent();
        CudaNemotronHSsmStateCache? prev = _activeSsm;
        _activeSsm = ResolveSsm(ssmState);
        try { return Forward(tokenIds, positions, deviceId, kvCache); }
        finally { _activeSsm = prev; }
    }

    private CudaNemotronHSsmStateCache? ResolveSsm(ISsmState? ssmState)
    {
        if (ssmState is null) return null; // use _ssmCache
        if (ssmState is CudaNemotronHSsmStateCache cache)
        {
            if (cache.NumSsmLayers != _numSsmLayers)
                throw new ArgumentException(
                    $"SsmState covers {cache.NumSsmLayers} SSM layers but this model has {_numSsmLayers}.",
                    nameof(ssmState));
            return cache;
        }
        throw new ArgumentException(
            $"CudaNemotronHTransformerModel requires a {nameof(CudaNemotronHSsmStateCache)} for its " +
            $"SSM state; got {ssmState.GetType().Name}.",
            nameof(ssmState));
    }

    /// <inheritdoc/>
    /// <remarks>Re-zeroes the model-owned SSM cache (conv history + hidden state) used by every
    /// forward that does not carry a caller-supplied <see cref="ISsmState"/>. Callers that treat
    /// each forward as an independent sequence (perplexity windows, growing-context reprefill
    /// parity tests — see Task 14) must call this between sequences.</remarks>
    public void ResetSequenceState()
    {
        _context.MakeCurrent();
        _ssmCache.Reset();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// With offloaded experts (#1070) the device budget is planned for one MoE block of prompt tokens, so an engine with no
    /// chunk size of its own prefills in blocks of that size and the forward state never grows past what the cache budget
    /// left free. Resident models prefill in one pass (0).
    /// </remarks>
    public int PreferredPrefillChunkTokens => _offload is null ? 0 : _moeScratchTokens;

    /// <inheritdoc/>
    public bool RequiresPerSequenceState => true;

    /// <inheritdoc/>
    public bool SupportsThreadedSequenceState => true;

    /// <inheritdoc/>
    public IRecurrentSequenceState? CreateSequenceState()
    {
        _context.MakeCurrent();
        return new CudaNemotronHSsmStateCache(_ssm, _numSsmLayers);
    }

    /// <summary>
    /// Batched forward across sequences. NemotronH SSM state is per-token recurrent, so this
    /// threads each request's per-seq <see cref="SequenceForwardRequest.SsmState"/> through a
    /// per-sequence <see cref="Forward(ReadOnlySpan{int}, ReadOnlySpan{int}, int, IKvCache?, ISsmState?)"/>
    /// call (no cross-sequence fusion). For 2+ requests every entry must supply a per-seq
    /// <c>SsmState</c> (a null would silently share the model-owned default and corrupt
    /// concurrent decode). A request's LoRA adapter is applied (#2143). Mirrors
    /// <c>NemotronHTransformerModel.ForwardBatch</c> exactly.
    /// </summary>
    public IReadOnlyList<ITensor> ForwardBatch(IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count == 0) return Array.Empty<ITensor>();

        // Admit every request's adapter BEFORE touching the CUDA context (#2108): a refusal does no device work.
        for (int i = 0; i < requests.Count; i++)
            if (requests[i].Adapter is { } ra) RequireAdapterAcceptable(ra);
        // ... and every request's state ownership (#2143): a foreign continuation is refused before the first request runs.
        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            var st = ResolveSsm(r.SsmState) ?? _ssmCache;
            NemotronHLora.CheckOwners(r.KvCache is null ? null : new NemotronHLora.KvOwnerView(r.KvCache, r.KvCache.CurrentLength), null, st,
                NemotronHLora.Applied(r.Adapter), r.Positions.Span[0] > 0, LoraOwnerMutant);
        }

        _context.MakeCurrent();

        AdmitBatchNemLora(requests);   // #2140: the staging peak walked in request order, plus tmp and expert-path scratch growth, before any request runs

        if (requests.Count >= 2)
        {
            for (int i = 0; i < requests.Count; i++)
            {
                if (requests[i].SsmState is null)
                    throw new ArgumentException(
                        $"CudaNemotronHTransformerModel.ForwardBatch with {requests.Count} requests requires " +
                        $"every request to supply a per-seq SsmState; request[{i}] has none.",
                        nameof(requests));
            }
        }

        var results = new ITensor[requests.Count];
        for (int i = 0; i < requests.Count; i++)
        {
            var r = requests[i];
            if (r.Adapter is { } ra)
            {
                var prevLora = BeginNemLora(ra, r.TokenIds.Length);
                try { results[i] = Forward(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.SsmState); }
                finally { _nemLora = prevLora; }
            }
            else results[i] = Forward(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.SsmState);
        }
        return results;
    }
}
