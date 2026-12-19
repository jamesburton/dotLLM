using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// CUDA host for Liquid AI LFM3 (<c>lfm3</c>, issue #2169): per layer two residual sub-layers with sandwich norms,
/// <c>x += post_operator_norm(mixer(operator_norm(x)))</c> and <c>x += post_ffn_norm(ffn(ffn_norm(x)))</c>. The mixer is a gated short convolution
/// (<c>L_cache = 7</c>), a sliding-window GQA layer (window 256, theta 1e4, full rotary) or a global GQA layer (theta 1e6, only the first
/// <c>rope_freqs.weight == 1</c> pairs rotate), both with per-head QK RMS norm, NeoX RoPE and a per-head sigmoid output gate; the FFN is a dense SwiGLU.
/// The CPU model (<see cref="Lfm3TransformerModel"/>) supplies the weight views and RoPE tables (the Vulkan host does the same) and is the numerical oracle.
/// <b>Build-verified only on the dev host (no NVIDIA GPU).</b>
/// </summary>
/// <remarks>
/// <para>
/// <b>Storage (CLAUDE.md "Precision &amp; Expansion Rules").</b> K/V live in F16 (full history for sliding layers too, as on CPU, so a position rollback is valid) and are
/// read in place by <c>lfm3_attention_f16kv</c> (no widened copy). Quantized weights stay raw on the device and are read by the packed GEMV paths. The conv state is F32 (the
/// recurrent-state exemption; #1571 tracks its precision). Activations are F32 scratch (#1138), as in every CUDA hybrid host here; a prefill GEMM of a type without a packed
/// multi-row kernel dequantizes the weight tile to an F16 scratch (bounded, admitted against free VRAM, grown only).
/// </para>
/// <para>
/// <b>#2032.</b> The host reports <see cref="SupportsRecurrentStateCheckpoint"/>: <see cref="CheckpointRecurrentState"/> copies every conv layer's state (13 x 6 x hidden F32 on
/// the 1.7B model) and <see cref="RestoreRecurrentState"/> puts it back; the attention history is rolled back by position (<see cref="CudaHybridKvCacheHandle.Rollback"/>).
/// A rejected speculative draft therefore leaves no trace, unlike the CPU and Vulkan hosts the issue describes.
/// </para>
/// <para>
/// <b>LoRA</b> (#2169, epic #2143): all ten sites of the shared contract <see cref="Lfm3LoraSites"/>, admitted whole through <see cref="Lfm3LoraSites.Validate"/> and applied through the
/// fused F16-factor delta kernel; see the <c>Lora</c> partial. The conv state and the K/V are bound to their adapter (<see cref="LoraOwnership"/>).
/// </para>
/// </remarks>
public sealed unsafe partial class CudaLfm3TransformerModel : IModel
{
    private readonly GpuSpillMonitor _spillMonitor = new(() => "CudaLfm3TransformerModel");
    private readonly CudaContext _context;
    private readonly CudaStream _stream;
    private readonly CudaCublasHandle _cublas;
    private readonly CudaKernels _kernels;
    private readonly CudaLfm2Kernels _lfm2;
    private readonly CudaLfm3Kernels _lfm3;
    private readonly Lfm3TransformerModel _cpu;
    private readonly List<nint> _weights = [];
    private readonly Dictionary<string, (nint Ptr, long Bytes)> _scratch = [];
    private readonly Layer[] _layers;
    private readonly int[] _kvSlot;
    private readonly int _lCache;
    private Proj _embed, _output;
    private nint _outputNorm, _invLocal, _invGlobal;
    private bool _disposed;
    private long _weightBytes;
    private int _allRowLogitsLimit;
    private static readonly long VramReserveBytes = DeviceMemoryBudget.ResolveReserveBytes(Environment.GetEnvironmentVariable(DeviceMemoryBudget.ReserveEnvVar));

    // F16 K/V per attention slot: [capacity, kvElems]. Model-owned (the KV handle is length-only), grown with row preservation.
    private nint[] _kc = [], _vc = [];
    private int _kvCapacity;
    private IKvCache? _cacheOwner;
    private int _kvLength;
    private long _weightTileBytes;      // largest F16 weight tile the dequant fallback has needed (for the one-time log)

    // Rows per internal chunk (bounds the F32 activation scratch); test seam, DOTLLM_LFM3_CUDA_CHUNK overrides the default.
    private static readonly int s_chunkRows = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_LFM3_CUDA_CHUNK"), out int c) && c > 0 ? c : 512;

    private readonly record struct Proj(nint Ptr, QuantizationType Qt, int In, int Out);

    private sealed class Layer
    {
        public nint OperatorNorm, FfnNorm, PostOperatorNorm, PostFfnNorm, ConvWeight, ConvState, QNorm, KNorm;
        public Proj In, Out, Q, K, V, O, Gate, Up, Down, AttnGate;
        public int KvHeads, Window;      // Window 0 = global
        public bool IsConv, IsSliding;
    }

    private CudaLfm3TransformerModel(ModelConfig config, CudaContext context, CudaStream stream, CudaCublasHandle cublas, CudaKernels kernels,
        CudaLfm2Kernels lfm2, CudaLfm3Kernels lfm3, Lfm3TransformerModel cpu)
    {
        Config = config; _context = context; _stream = stream; _cublas = cublas; _kernels = kernels; _lfm2 = lfm2; _lfm3 = lfm3; _cpu = cpu;
        _layers = new Layer[config.NumLayers];
        _kvSlot = cpu.KvSlotForLayer;
        _lCache = config.ShortConvCacheLength;
    }

    /// <inheritdoc/>
    public ModelConfig Config { get; }

    /// <inheritdoc/>
    public long ComputeMemoryBytes => _scratch.Values.Sum(b => b.Bytes) + KvBytes;

    /// <summary>Bytes allocated for resident weights and the conv state.</summary>
    public long DeviceWeightBytes => _weightBytes;

    /// <summary>Bytes of F16 K/V storage currently allocated (both sides, every attention layer).</summary>
    public long KvBytes => _kc.Length == 0 ? 0 : (long)_kvCapacity * KvElemsTotal * sizeof(ushort) * 2;

    private long KvElemsTotal => _layers.Where(l => !l.IsConv).Sum(l => (long)l.KvHeads * Config.HeadDim);

    /// <summary>Number of attention layers (the sparse KV slot count).</summary>
    public int AttentionLayerCount => _cpu.AttentionLayerCount;

    /// <inheritdoc/>
    public bool RequiresPerSequenceState => true;

    /// <inheritdoc/>
    public bool SupportsRecurrentStateCheckpoint => true;

    /// <summary>Rows per internal chunk of a forward (test seam).</summary>
    internal int ChunkRows { get; set; } = s_chunkRows;

    /// <summary>Deliberately wrong behaviours the GPU tests apply to prove their assertions can fail (test seam; <see cref="Lfm3Mutant.None"/> in production).</summary>
    internal enum Lfm3Mutant
    {
        /// <summary>The shipping behaviour.</summary>
        None,
        /// <summary>Sliding layers attend the whole history (the window is ignored).</summary>
        SlidingAsGlobal,
        /// <summary>Global layers use the sliding layers' RoPE table (theta 1e4, every pair rotating).</summary>
        GlobalRopeAsLocal,
        /// <summary>The sandwich post-norms are skipped.</summary>
        NoPostNorms,
        /// <summary>The conv state is zeroed at the start of every chunk after the first (a lost chunk-boundary carry-over).</summary>
        DropConvCarry,
        /// <summary>K/V rows of every chunk after the first are stored one row too late (a KV append misindexed by one).</summary>
        KvOffByOne,
    }

    /// <summary>Test seam, see <see cref="Lfm3Mutant"/>.</summary>
    internal Lfm3Mutant Mutation { get; set; }

    /// <summary>Creates a length-only handle for this model's private F16 K/V buffers.</summary>
    public CudaHybridKvCacheHandle CreateKvCache(int maxSeqLen) => new(maxSeqLen);

    /// <summary>
    /// Rejects KV storage settings the model-owned F16 cache cannot honour. F32 is the "not given" default of the CLI / server options, so it is accepted (the host stores F16, which
    /// is narrower); an explicit quantized type, another float type or a cache window is refused by name rather than silently ignored.
    /// </summary>
    public static void ValidateKvStorage(KvCacheDType key, KvCacheDType value, int cacheWindow = 0)
    {
        if (key != KvCacheDType.F32 || value != KvCacheDType.F32 || cacheWindow != 0)
            throw new NotSupportedException("CUDA LFM3 owns an F16 K/V cache; quantized or other KV storage types (--cache-type-k/-v, --kv-quant) and mixed-precision cache windows are not supported (q8_0 K/V evaluation: #2189).");
    }

    /// <summary>Bytes of one conv-state checkpoint (<see cref="CheckpointRecurrentState"/>).</summary>
    public long RecurrentStateCheckpointBytes => (long)_cpu.ConvLayerCount * (_lCache - 1) * Config.HiddenSize * sizeof(float);

    /// <summary>Loads an LFM3 GGUF on a CUDA device. The GGUF must outlive the returned model.</summary>
    public static CudaLfm3TransformerModel LoadFromGguf(GgufFile gguf, ModelConfig config, int deviceId = 0, string? ptxDir = null)
    {
        ArgumentNullException.ThrowIfNull(gguf); ArgumentNullException.ThrowIfNull(config);
        if (config.Architecture != Architecture.Lfm3 || config.HybridLayout is null || config.ShortConvCacheLength < 2 || config.PerLayerSlidingWindow is null)
            throw new ArgumentException("CUDA LFM3 requires an Lfm3 hybrid configuration (HybridLayout, PerLayerSlidingWindow, ShortConvCacheLength).", nameof(config));
        if (config.HeadDim % 32 != 0 || config.HeadDim > 256)
            throw new NotSupportedException($"CUDA LFM3 attention needs head_dim a multiple of 32 and at most 256 (got {config.HeadDim}).");
        ptxDir = CudaKernels.ResolveAndValidatePtxDirectory(ptxDir);
        foreach (string f in new[] { "lfm2.ptx", "lfm3.ptx" })
            if (!File.Exists(Path.Combine(ptxDir, f))) throw new FileNotFoundException($"CUDA LFM3 requires native/ptx/{f} (stale PTX directory: rebuild native/ptx).");
        CudaContext? context = null; CudaStream? stream = null; CudaCublasHandle? cublas = null; CudaKernels? kernels = null;
        CudaLfm2Kernels? lfm2 = null; CudaLfm3Kernels? lfm3 = null; Lfm3TransformerModel? cpu = null; CudaLfm3TransformerModel? model = null;
        try
        {
            context = CudaContext.Create(deviceId); stream = CudaStream.Create();
            cublas = CudaCublasHandle.Create(); cublas.SetStream(stream);
            kernels = new CudaKernels(ptxDir); lfm2 = new CudaLfm2Kernels(ptxDir); lfm3 = new CudaLfm3Kernels(ptxDir);
            cpu = Lfm3TransformerModel.LoadFromGguf(gguf, config);
            model = new(config, context, stream, cublas, kernels, lfm2, lfm3, cpu);
            model.Upload();
            return model;
        }
        catch
        {
            if (model is not null) model.Dispose();
            else { cpu?.Dispose(); lfm3?.Dispose(); lfm2?.Dispose(); kernels?.Dispose(); cublas?.Dispose(); stream?.Dispose(); context?.Dispose(); }
            throw;
        }
    }

    // ───────────────────────────── upload ─────────────────────────────

    private nint UploadBytes(nint source, long bytes)
    {
        AdmitGrowth(bytes, "LFM3 weights");
        CudaDriverApi.cuMemAlloc_v2(out nint ptr, (nuint)bytes).ThrowOnError();
        _weights.Add(ptr); _weightBytes += bytes;
        CudaDriverApi.cuMemcpyHtoD_v2(ptr, source, (nuint)bytes).ThrowOnError();
        return ptr;
    }

    private nint UploadFloats(ReadOnlySpan<float> values)
    {
        fixed (float* p = values) return UploadBytes((nint)p, (long)values.Length * sizeof(float));
    }

    private Proj UploadProj(nint ptr, QuantizationType qt, int input, int output)
    {
        if (qt == QuantizationType.Q4_0 && input % 32 != 0) throw new InvalidDataException("CUDA Q4_0 rows require a multiple-of-32 input dimension.");
        return new(UploadBytes(ptr, Dequantize.RowByteSize(input, qt) * output), qt, input, output);
    }

    private Proj UploadProj(Lfm3TransformerModel.Lfm3Proj p) => UploadProj(p.Ptr, p.Qt, p.InDim, p.OutDim);

    private void Upload()
    {
        var emb = _cpu.TokenEmbed; var head = _cpu.Output;
        _embed = UploadProj(emb.Ptr, emb.Qt, Config.HiddenSize, Config.VocabSize);
        _output = head.Ptr == emb.Ptr ? _embed : UploadProj(head.Ptr, head.Qt, head.InDim, head.OutDim);
        _outputNorm = UploadFloats(_cpu.OutputNormWeight);
        _invLocal = UploadFloats(_cpu.InvFreqLocal);
        _invGlobal = UploadFloats(_cpu.InvFreqGlobal);
        var layout = Config.HybridLayout!;
        for (int i = 0; i < _layers.Length; i++)
        {
            var src = _cpu.LayerWeights[i]; var dst = new Layer(); _layers[i] = dst;
            dst.OperatorNorm = UploadFloats(src.OperatorNorm); dst.FfnNorm = UploadFloats(src.FfnNorm);
            if (src.PostOperatorNorm is not null) dst.PostOperatorNorm = UploadFloats(src.PostOperatorNorm);
            if (src.PostFfnNorm is not null) dst.PostFfnNorm = UploadFloats(src.PostFfnNorm);
            dst.Gate = UploadProj(src.DenseGate); dst.Up = UploadProj(src.DenseUp); dst.Down = UploadProj(src.DenseDown);
            if (layout.LayerKind[i] == HybridLayerKind.ShortConv)
            {
                dst.IsConv = true;
                dst.In = UploadProj(src.InProj); dst.Out = UploadProj(src.OutProj); dst.ConvWeight = UploadFloats(src.ConvWeightT!);
                long bytes = (long)(_lCache - 1) * Config.HiddenSize * sizeof(float);
                AdmitGrowth(bytes, "LFM3 conv state");
                CudaDriverApi.cuMemAlloc_v2(out dst.ConvState, (nuint)bytes).ThrowOnError(); _weights.Add(dst.ConvState); _weightBytes += bytes;
                CudaDriverApi.cuMemsetD8_v2(dst.ConvState, 0, (nuint)bytes).ThrowOnError();
            }
            else
            {
                var a = src.Attn!;
                dst.KvHeads = a.NumKvHeads; dst.Window = src.Window ?? 0; dst.IsSliding = src.Window is not null;
                dst.Q = UploadProj(a.QWeight, a.QQuantType, a.QInputDim, a.QOutputDim);
                dst.K = UploadProj(a.KWeight, a.KQuantType, a.KInputDim, a.KOutputDim);
                dst.V = UploadProj(a.VWeight, a.VQuantType, a.VInputDim, a.VOutputDim);
                dst.O = UploadProj(a.OWeight, a.OQuantType, a.OInputDim, a.OOutputDim);
                dst.QNorm = UploadFloats(a.QNormWeight!); dst.KNorm = UploadFloats(a.KNormWeight!);
                dst.AttnGate = UploadProj(src.AttnGate);
            }
        }
        _stream.Synchronize();
    }

    // ───────────────────────────── memory ─────────────────────────────

    private void AdmitGrowth(long bytes, string what)
    {
        _context.MakeCurrent();
        CudaDriverApi.cuMemGetInfo_v2(out nuint free, out _).ThrowOnError();
        if (DeviceMemoryBudget.Fits((long)free, bytes, VramReserveBytes)) return;
        string message = DeviceMemoryBudget.DescribeRefusal(what, bytes, (long)free, VramReserveBytes);
        Console.Error.WriteLine($"[dotllm] ERROR: {message}");
        throw new DeviceMemoryAdmissionException(message);
    }

    private nint Scratch(string key, long bytes)
    {
        bytes = Math.Max(bytes, 4);
        if (_scratch.TryGetValue(key, out var old))
        {
            if (old.Bytes >= bytes) return old.Ptr;
            _stream.Synchronize();
            _scratch.Remove(key); CudaDriverApi.cuMemFree_v2(old.Ptr).ThrowOnError();
        }
        AdmitGrowth(bytes, $"LFM3 scratch '{key}'");
        CudaDriverApi.cuMemAlloc_v2(out nint ptr, (nuint)bytes).ThrowOnError();
        _scratch[key] = (ptr, bytes);
        return ptr;
    }

    private void Copy(nint dst, nint src, long bytes) => CudaDriverApi.cuMemcpyDtoDAsync_v2(dst, src, (nuint)bytes, _stream.Handle).ThrowOnError();

    /// <summary>Grows the model-owned F16 K/V storage to <paramref name="rows"/> rows per attention layer, keeping the first <paramref name="keepRows"/>.</summary>
    private void EnsureKv(int rows, int keepRows)
    {
        if (_kc.Length != 0 && rows <= _kvCapacity) return;
        int slots = _cpu.AttentionLayerCount;
        long per = 0;
        foreach (var l in _layers) if (!l.IsConv) per += (long)l.KvHeads * Config.HeadDim;
        AdmitGrowth(per * rows * sizeof(ushort) * 2, $"F16 K/V for {rows} tokens");
        var nk = new nint[slots]; var nv = new nint[slots];
        try
        {
            for (int i = 0; i < _layers.Length; i++)
            {
                if (_layers[i].IsConv) continue;
                int s = _kvSlot[i];
                long bytes = (long)rows * _layers[i].KvHeads * Config.HeadDim * sizeof(ushort);
                CudaDriverApi.cuMemAlloc_v2(out nk[s], (nuint)bytes).ThrowOnError();
                CudaDriverApi.cuMemAlloc_v2(out nv[s], (nuint)bytes).ThrowOnError();
                if (_kc.Length != 0 && keepRows > 0)
                {
                    long keep = (long)Math.Min(keepRows, _kvCapacity) * _layers[i].KvHeads * Config.HeadDim * sizeof(ushort);
                    Copy(nk[s], _kc[s], keep); Copy(nv[s], _vc[s], keep);
                }
            }
            _stream.Synchronize();
        }
        catch
        {
            foreach (nint p in nk) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
            foreach (nint p in nv) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
            throw;
        }
        FreeKv();
        _kc = nk; _vc = nv; _kvCapacity = rows;
    }

    private void FreeKv()
    {
        foreach (nint p in _kc) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        foreach (nint p in _vc) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        _kc = []; _vc = []; _kvCapacity = 0;
    }

    // ───────────────────────────── projections ─────────────────────────────

    /// <summary>
    /// <c>y[rows, out] = x[rows, in] W^T</c> over a raw-quantized weight: F32 via cuBLAS, Q4_0 via the packed Q8_1 kernels, single-row decode through the packed GEMV kernels,
    /// otherwise a bounded F16 tile dequant + HGEMM (the weight tile is the only expansion, admitted against free VRAM and grown only).
    /// </summary>
    private void Project(Proj w, nint input, nint output, int rows)
    {
        nint streamH = _stream.Handle;
        if (w.Qt == QuantizationType.F32) { CudaGemm.LinearF32(_cublas.Handle, input, w.Ptr, output, rows, w.In, w.Out, streamH); return; }
        if (w.Qt == QuantizationType.Q4_0)
        {
            int blocks = checked(rows * (w.In / 32));
            nint quant = Scratch("q4_activation_q8_1", (long)blocks * 36);
            _lfm2.QuantizeQ8(input, quant, blocks, streamH);
            _lfm2.GemmQ4Q8(w.Ptr, quant, output, w.Out, w.In, rows, streamH);
            return;
        }
        if (rows == 1)
        {
            if (w.Qt == QuantizationType.Q8_0) { _kernels.LaunchQuantizedGemvF32In(w.Ptr, input, output, w.Out, w.In, streamH); return; }
            if (w.Qt == QuantizationType.F16 || _kernels.HasMmq(w.Qt) || _kernels.HasQuantizedGemvKernel(w.Qt))
            {
                nint in16 = Scratch("gemv_in16", (long)w.In * 2), out16 = Scratch("gemv_out16", (long)w.Out * 2);
                _kernels.LaunchConvertF32ToF16(input, in16, w.In, streamH);
                if (w.Qt == QuantizationType.F16) CudaGemm.GemvF16(_cublas.Handle, w.Ptr, in16, out16, w.Out, w.In, streamH);
                else if (_kernels.HasMmq(w.Qt) && !CudaKernels.ForceDirectGemv) _kernels.LaunchQuantizedGemvMmq(w.Ptr, w.Qt, in16, out16, w.Out, w.In, preqScratch: 0, streamH);
                else _kernels.LaunchQuantizedGemv(w.Ptr, w.Qt, in16, out16, w.Out, w.In, streamH);
                _kernels.LaunchConvertF16ToF32(out16, output, w.Out, streamH);
                return;
            }
        }
        long tileBytes = (long)w.In * w.Out * 2;
        if (tileBytes > _weightTileBytes)
        {
            // CLAUDE.md rule 2: a bounded expansion fallback is logged with its byte cost (once per growth). BF16 has no packed GEMV on CUDA, so a BF16 model takes this path for every
            // projection including the tied head, at decode too.
            _weightTileBytes = tileBytes;
            Console.Error.WriteLine($"[dotllm] CUDA LFM3: {w.Qt} projection {w.Out} x {w.In} has no packed kernel for {rows} row(s): dequantizing it to an F16 scratch tile of {tileBytes / (1024.0 * 1024.0):F1} MiB per call (bounded; grown only; admitted against free VRAM).");
        }
        nint weight16 = Scratch("weight16", tileBytes);
        nint input16 = Scratch("input16", (long)rows * w.In * 2), output16 = Scratch("output16", (long)rows * w.Out * 2);
        _kernels.LaunchDequantToF16(w.Ptr, w.Qt, weight16, checked(w.In * w.Out), streamH);
        _kernels.LaunchConvertF32ToF16(input, input16, checked(rows * w.In), streamH);
        CudaGemm.LinearF16(_cublas.Handle, input16, weight16, output16, rows, w.In, w.Out, streamH);
        _kernels.LaunchConvertF16ToF32(output16, output, checked(rows * w.Out), streamH);
    }

    // ───────────────────────────── state ─────────────────────────────

    /// <inheritdoc/>
    public void ResetSequenceState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _context.MakeCurrent(); _stream.Synchronize();
        foreach (var l in _layers) if (l.IsConv)
            CudaDriverApi.cuMemsetD8_v2(l.ConvState, 0, (nuint)((long)(_lCache - 1) * Config.HiddenSize * sizeof(float))).ThrowOnError();
        LoraOwnership.Clear(_stateOwner);   // a zero state belongs to nobody (the next forward binds it)
    }

    private sealed class ConvCheckpoint(nint[] states) : IDisposable
    {
        private bool _disposed;
        public nint[] States { get; } = states;
        /// <summary>True once <see cref="Dispose"/> has freed the device snapshots; restoring from one would read freed memory.</summary>
        public bool IsDisposed => _disposed;
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            foreach (nint p in States) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        }
    }

    /// <inheritdoc/>
    public object? CheckpointRecurrentState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _context.MakeCurrent(); _stream.Synchronize();
        long bytes = (long)(_lCache - 1) * Config.HiddenSize * sizeof(float);
        var states = new nint[_layers.Length];
        try
        {
            for (int i = 0; i < _layers.Length; i++)
            {
                if (!_layers[i].IsConv) continue;
                AdmitGrowth(bytes, "LFM3 conv-state checkpoint");
                CudaDriverApi.cuMemAlloc_v2(out states[i], (nuint)bytes).ThrowOnError();
                Copy(states[i], _layers[i].ConvState, bytes);
            }
            _stream.Synchronize();
        }
        catch { foreach (nint p in states) if (p != 0) CudaDriverApi.cuMemFree_v2(p); throw; }
        var checkpoint = new ConvCheckpoint(states);
        LoraOwnership.Copy(_stateOwner, checkpoint);   // the snapshot is the adapter's history, not the base model's
        return checkpoint;
    }

    /// <inheritdoc/>
    public void RestoreRecurrentState(object? checkpoint)
    {
        if (checkpoint is null) return;
        if (checkpoint is not ConvCheckpoint cp)
            throw new ArgumentException($"{nameof(CudaLfm3TransformerModel)}.{nameof(RestoreRecurrentState)} expects a checkpoint from {nameof(CheckpointRecurrentState)}; got {checkpoint.GetType().Name}.", nameof(checkpoint));
        ObjectDisposedException.ThrowIf(_disposed, this);
        ObjectDisposedException.ThrowIf(cp.IsDisposed, cp);   // its device snapshots are freed: the copy below would read freed memory
        _context.MakeCurrent(); _stream.Synchronize();
        long bytes = (long)(_lCache - 1) * Config.HiddenSize * sizeof(float);
        for (int i = 0; i < _layers.Length; i++)
            if (_layers[i].IsConv) Copy(_layers[i].ConvState, cp.States[i], bytes);
        _stream.Synchronize();
        LoraOwnership.Copy(cp, _stateOwner);
    }

    /// <inheritdoc/>
    public int MaxAllRowLogitsLength => Math.Max(1, _allRowLogitsLimit);

    /// <inheritdoc/>
    public bool TrySetAllRowLogitsLimit(int maxSeqLen) { _allRowLogitsLimit = Math.Max(_allRowLogitsLimit, maxSeqLen); return true; }

    // ───────────────────────────── forward ─────────────────────────────

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId) => Forward(tokenIds, positions, deviceId, null);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache)
        => ForwardCore(tokenIds, positions, deviceId, kvCache, tokenIds.Length > _allRowLogitsLimit, null);

    /// <inheritdoc/>
    public ITensor Forward(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, bool lastTokenLogitsOnly)
        => ForwardCore(tokenIds, positions, deviceId, kvCache, lastTokenLogitsOnly, null);

    /// <summary>
    /// One request at a time against the one model-owned recurrent state (as the LFM2 host): several interleaved sequences would corrupt the conv state, so they are refused by name.
    /// Each request carries its own adapter (or none), admitted whole through <see cref="RequireAdapterAcceptable"/>.
    /// </summary>
    public IReadOnlyList<ITensor> ForwardBatch(IReadOnlyList<SequenceForwardRequest> requests, int deviceId)
    {
        ArgumentNullException.ThrowIfNull(requests);
        if (requests.Count > 1 || requests.Any(r => r.SsmState is not null))
            throw new NotSupportedException("CUDA LFM3 supports one model-owned recurrent sequence at a time: a ForwardBatch of several sequences (or one carrying its own SsmState) is not supported.");
        foreach (var r in requests) if (r.Adapter is not null) RequireAdapterAcceptable(r.Adapter);
        return requests.Select(r => ForwardCore(r.TokenIds.Span, r.Positions.Span, deviceId, r.KvCache, r.LastTokenLogitsOnly, r.Adapter)).ToArray();
    }

    private ITensor ForwardCore(ReadOnlySpan<int> ids, ReadOnlySpan<int> positions, int deviceId, IKvCache? cache, bool lastOnly, ILoraAdapter? adapter)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int T = ids.Length, H = Config.HiddenSize, V = Config.VocabSize;
        if (T == 0 || T != positions.Length) throw new ArgumentException("Token IDs and positions must have equal, nonzero lengths.");
        for (int i = 0; i < T; i++)
        {
            if ((uint)ids[i] >= (uint)V) throw new ArgumentOutOfRangeException(nameof(ids), $"Token ID {ids[i]} at index {i} is out of range [0, {V}).");
            if ((uint)positions[i] >= (uint)Config.MaxSequenceLength) throw new ArgumentOutOfRangeException(nameof(positions), $"Position {positions[i]} exceeds max sequence length {Config.MaxSequenceLength}.");
            if (i > 0 && positions[i] != positions[i - 1] + 1) throw new ArgumentOutOfRangeException(nameof(positions), "CUDA LFM3 forwards need consecutive positions.");
        }
        if (cache is not null && cache is not CudaHybridKvCacheHandle) throw new ArgumentException("CUDA LFM3 needs the KV handle from CreateKvCache.", nameof(cache));
        if (cache is null && positions[0] != 0)
            throw new NotSupportedException("CUDA LFM3: an uncached forward must start at position 0 (an independent window); pass the KV handle from CreateKvCache to continue a sequence.");
        if (cache is not null && (positions[0] != cache.CurrentLength || positions[T - 1] >= cache.MaxLength))
            throw new ArgumentException("CUDA LFM3 cached forwards must append contiguous positions at the handle's length, within its capacity.", nameof(positions));
        if (cache is not null && !ReferenceEquals(cache, _cacheOwner) && cache.CurrentLength > 0)
            throw new NotSupportedException("CUDA LFM3 cannot resume another handle's K/V: the storage is model-owned and was overwritten.");
        if (adapter is not null) RequireAdapterAcceptable(adapter);   // whole-adapter admission (Lfm3LoraSites.Validate) before any device work
        _context.MakeCurrent();
        int chunk = Math.Min(T, Math.Max(1, ChunkRows));
        // Whole-adapter admission and staging before any state is touched (a refusal or a failed staging leaves the model exactly as it was).
        if (adapter is not null) PrepareLora(adapter, chunk);

        // A forward at position 0 is a new sequence, with or without a KV handle: drop the conv history first (#1786 contract).
        if (positions[0] == 0) ResetSequenceState();
        // The conv state and the K/V depend on the adapter that produced them: never continue one adapter's (or the base model's) under another.
        BindOwnership(cache, adapter, positions[0]);

        if (cache is not null)
        {
            _cacheOwner = cache;
            EnsureKv(cache.MaxLength, positions[0] == 0 ? 0 : _kvLength);
            _kvLength = positions[0];
        }

        if (Mutation == Lfm3Mutant.KvOffByOne && cache is null) throw new InvalidOperationException("The KvOffByOne mutant needs a KV handle (it would write past the uncached window).");
        int totalRows = lastOnly ? 1 : T;
        var result = UnmanagedTensor.Allocate(new TensorShape(totalRows, V), DType.Float32, deviceId);
        _activeLora = adapter;
        try
        {
            // Uncached window: K/V of every attention layer for the whole call (a later chunk reads its own layer's earlier rows).
            nint[]? ukc = null, uvc = null;
            if (cache is null)
            {
                ukc = new nint[_cpu.AttentionLayerCount]; uvc = new nint[_cpu.AttentionLayerCount];
                for (int i = 0; i < _layers.Length; i++)
                {
                    if (_layers[i].IsConv) continue;
                    int s = _kvSlot[i];
                    long bytes = (long)T * _layers[i].KvHeads * Config.HeadDim * sizeof(ushort);
                    ukc[s] = Scratch($"uncached_k_{s}", bytes); uvc[s] = Scratch($"uncached_v_{s}", bytes);
                }
            }
            for (int c0 = 0; c0 < T; c0 += chunk)
            {
                int rows = Math.Min(chunk, T - c0);
                bool last = c0 + rows == T;
                int headRows = lastOnly ? (last ? 1 : 0) : rows;
                if (Mutation == Lfm3Mutant.DropConvCarry && c0 > 0)
                    { _stream.Synchronize(); foreach (var cl in _layers) if (cl.IsConv) CudaDriverApi.cuMemsetD8_v2(cl.ConvState, 0, (nuint)((long)(_lCache - 1) * Config.HiddenSize * sizeof(float))).ThrowOnError(); }
                ForwardChunk(ids.Slice(c0, rows), positions.Slice(c0, rows), rows, headRows, lastOnly ? 0 : c0, result, ukc ?? _kc, uvc ?? _vc);
            }
            _stream.Synchronize();
        }
        catch { result.Dispose(); throw; }
        finally { _activeLora = null; }
        if (cache is CudaHybridKvCacheHandle handle) { handle.Advance(positions[T - 1] + 1); _kvLength = positions[T - 1] + 1; }
        return result;
    }

    private void ForwardChunk(ReadOnlySpan<int> ids, ReadOnlySpan<int> positions, int R, int headRows, int resultRow, UnmanagedTensor result, nint[] kc, nint[] vc)
    {
        nint streamH = _stream.Handle;
        int H = Config.HiddenSize, F = _layers[0].Gate.Out;
        float eps = Config.NormEpsilon;
        long hb = (long)R * H * sizeof(float);
        nint hidden = Scratch("hidden", hb), residual = Scratch("residual", hb), norm = Scratch("norm", hb);
        nint proj = Scratch("proj", (long)R * 3 * H * sizeof(float));
        nint mix = Scratch("mix", (long)R * Math.Max(H, Config.NumAttentionHeads * Config.HeadDim) * sizeof(float));
        nint gate = Scratch("ffn_gate", (long)R * F * sizeof(float)), up = Scratch("ffn_up", (long)R * F * sizeof(float));
        nint idDev = Scratch("ids", (long)R * sizeof(int)), posDev = Scratch("positions", (long)R * sizeof(int));
        fixed (int* p = ids) CudaDriverApi.cuMemcpyHtoDAsync_v2(idDev, (nint)p, (nuint)(R * sizeof(int)), streamH).ThrowOnError();
        fixed (int* p = positions) CudaDriverApi.cuMemcpyHtoDAsync_v2(posDev, (nint)p, (nuint)(R * sizeof(int)), streamH).ThrowOnError();
        EmbedRows(ids, idDev, hidden, R);
        if (_activeLora is not null) _modelSite!.ApplyEmbedding(_loraWeights, idDev, hidden, hiddenIsF16: false, R, streamH);   // #2332: before the tap, no embedding scale on this model
        Tap("embed", positions[0], hidden, R * H);

        for (int i = 0; i < _layers.Length; i++)
        {
            var l = _layers[i];
            Copy(residual, hidden, hb);
            _kernels.LaunchRmsNormF32(hidden, l.OperatorNorm, norm, H, eps, R, streamH);
            if (l.IsConv)
            {
                Project(l.In, norm, proj, R);
                ApplyLora(i, Lfm3LoraSites.InProj, norm, proj, R);
                Tap($"L{i}.in_proj", positions[0], proj, R * 3 * H);
                _lfm2.Conv(l.ConvState, proj, l.ConvWeight, mix, _lCache, H, R, streamH);
                Tap($"L{i}.conv", positions[0], mix, R * H);
                Project(l.Out, mix, norm, R);
                ApplyLora(i, Lfm3LoraSites.OutProj, mix, norm, R);
            }
            else Attention(l, i, R, positions, posDev, norm, kc, vc);
            Tap($"L{i}.mixer", positions[0], norm, R * H);
            if (l.PostOperatorNorm != 0 && Mutation != Lfm3Mutant.NoPostNorms) _kernels.LaunchRmsNormF32(norm, l.PostOperatorNorm, norm, H, eps, R, streamH);
            _kernels.LaunchAddF32(residual, norm, hidden, R * H, streamH);
            Tap($"L{i}.res1", positions[0], hidden, R * H);

            Copy(residual, hidden, hb);
            _kernels.LaunchRmsNormF32(hidden, l.FfnNorm, norm, H, eps, R, streamH);
            Project(l.Gate, norm, gate, R); Project(l.Up, norm, up, R);
            Tap($"L{i}.ffn_gate", positions[0], gate, R * F);
            ApplyLora(i, Lfm3LoraSites.GateProj, norm, gate, R); ApplyLora(i, Lfm3LoraSites.UpProj, norm, up, R);   // before SwiGLU
            _kernels.LaunchSwiGLUF32(gate, up, gate, F, R, streamH);
            Tap($"L{i}.swiglu", positions[0], gate, R * F);
            Project(l.Down, gate, norm, R);
            ApplyLora(i, Lfm3LoraSites.DownProj, gate, norm, R);   // takes the SwiGLU output
            if (l.PostFfnNorm != 0 && Mutation != Lfm3Mutant.NoPostNorms) _kernels.LaunchRmsNormF32(norm, l.PostFfnNorm, norm, H, eps, R, streamH);
            _kernels.LaunchAddF32(residual, norm, hidden, R * H, streamH);
            Tap($"L{i}.res2", positions[0], hidden, R * H);
        }

        if (headRows <= 0) return;
        nint headIn = hidden + (nint)((long)(R - headRows) * H * sizeof(float));
        _kernels.LaunchRmsNormF32(headIn, _outputNorm, headIn, H, eps, headRows, streamH);
        nint logits = Scratch("logits", (long)headRows * Config.VocabSize * sizeof(float));
        Project(_output, headIn, logits, headRows);
        if (_activeLora is not null) _modelSite!.ApplyHead(_loraWeights, headIn, logits, f16: false, headRows, streamH);   // #2332: on the raw logits
        _stream.Synchronize();
        CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer + (nint)((long)resultRow * Config.VocabSize * sizeof(float)), logits, (nuint)((long)headRows * Config.VocabSize * sizeof(float))).ThrowOnError();
    }

    /// <summary>Test seam (diagnosis only, null in production): called with a stage name, the chunk's first position and a host copy of that stage's F32 rows; each call synchronises the stream.</summary>
    internal Action<string, int, float[]>? StageTap { get; set; }

    private void Tap(string stage, int firstPosition, nint device, int floats)
    {
        if (StageTap is null) return;
        _stream.Synchronize();
        var host = new float[floats];
        fixed (float* p = host) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, device, (nuint)((long)floats * sizeof(float))).ThrowOnError();
        StageTap(stage, firstPosition, host);
    }

    /// <summary>As <see cref="Tap"/> for stored F16 K/V rows: the raw 16-bit patterns, widened to float (exact), so a test can count differing elements and the ulp distance between two runs.</summary>
    private void TapF16(string stage, int firstPosition, nint device, int elements)
    {
        if (StageTap is null) return;
        _stream.Synchronize();
        var raw = new ushort[elements];
        fixed (ushort* p = raw) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, device, (nuint)((long)elements * sizeof(ushort))).ThrowOnError();
        var host = new float[elements];
        for (int i = 0; i < elements; i++) host[i] = raw[i];
        StageTap(stage, firstPosition, host);
    }

    private void EmbedRows(ReadOnlySpan<int> ids, nint idDev, nint hidden, int R)
    {
        nint streamH = _stream.Handle;
        int H = Config.HiddenSize;
        if (_embed.Qt is QuantizationType.F32 or QuantizationType.F16 or QuantizationType.Q8_0)
        {
            _kernels.LaunchEmbeddingLookupF32(_embed.Ptr, _embed.Qt, idDev, hidden, R, H, streamH);
            return;
        }
        if (_embed.Qt == QuantizationType.Q4_0) { _lfm2.EmbeddingQ4(_embed.Ptr, idDev, hidden, H, R, streamH); return; }
        // Block-quantized or BF16 table: dequantize only the looked-up rows to F16 and widen (no F32 / F16 copy of the vocab table).
        long rowBytes = Dequantize.RowByteSize(H, _embed.Qt);
        nint rows16 = Scratch("embed_rows16", (long)R * H * sizeof(ushort));
        for (int t = 0; t < R; t++)
            _kernels.LaunchDequantToF16(_embed.Ptr + (nint)(ids[t] * rowBytes), _embed.Qt, rows16 + (nint)((long)t * H * sizeof(ushort)), H, streamH);
        _kernels.LaunchConvertF16ToF32(rows16, hidden, R * H, streamH);
    }

    private void Attention(Layer l, int layerIndex, int R, ReadOnlySpan<int> positions, nint posDev, nint norm, nint[] kc, nint[] vc)
    {
        nint streamH = _stream.Handle;
        int nh = Config.NumAttentionHeads, nkv = l.KvHeads, hd = Config.HeadDim;
        int qE = nh * hd, kvE = nkv * hd;
        float eps = Config.NormEpsilon;
        nint q = Scratch("q", (long)R * qE * sizeof(float)), k = Scratch("k", (long)R * kvE * sizeof(float)), v = Scratch("v", (long)R * kvE * sizeof(float));
        nint gate = Scratch("attn_gate", (long)R * nh * sizeof(float)), attnOut = Scratch("attn_out", (long)R * qE * sizeof(float));
        Project(l.Q, norm, q, R); Project(l.K, norm, k, R); Project(l.V, norm, v, R); Project(l.AttnGate, norm, gate, R);
        Tap($"L{layerIndex}.q", positions[0], q, R * qE); Tap($"L{layerIndex}.k", positions[0], k, R * kvE); Tap($"L{layerIndex}.v", positions[0], v, R * kvE); Tap($"L{layerIndex}.gate", positions[0], gate, R * nh);
        // q / k / v deltas join before QK-norm and RoPE; the gate delta joins the gate LOGITS (the attention kernel applies the sigmoid).
        ApplyLora(layerIndex, Lfm3LoraSites.QProj, norm, q, R); ApplyLora(layerIndex, Lfm3LoraSites.KProj, norm, k, R);
        ApplyLora(layerIndex, Lfm3LoraSites.VProj, norm, v, R); ApplyLora(layerIndex, Lfm3LoraSites.AttnGate, norm, gate, R);
        _kernels.LaunchRmsNormF32(q, l.QNorm, q, hd, eps, R * nh, streamH);
        _kernels.LaunchRmsNormF32(k, l.KNorm, k, hd, eps, R * nkv, streamH);
        // Sliding layers rotate every pair with theta 1e4; global layers use theta 1e6 and rotate only the first rope_freqs pairs (the zero-frequency tail is the identity).
        nint invFreq = l.IsSliding || Mutation == Lfm3Mutant.GlobalRopeAsLocal ? _invLocal : _invGlobal;
        _kernels.LaunchRoPEF32(q, k, posDev, R, nh, nkv, hd, hd, 10000f, 1, streamH, ropeInvFreq: invFreq);

        int slot = _kvSlot[layerIndex];
        nint stage = Scratch("kv_stage16", (long)R * kvE * sizeof(ushort));
        long rowBytes = (long)kvE * sizeof(ushort);
        _kernels.LaunchConvertF32ToF16(k, stage, R * kvE, streamH);
        long kvRow = positions[0] + (Mutation == Lfm3Mutant.KvOffByOne && positions[0] > 0 ? 1 : 0);
        Copy(kc[slot] + (nint)(kvRow * rowBytes), stage, R * rowBytes);
        _kernels.LaunchConvertF32ToF16(v, stage, R * kvE, streamH);
        Copy(vc[slot] + (nint)(kvRow * rowBytes), stage, R * rowBytes);
        TapF16($"L{layerIndex}.k_f16", positions[0], kc[slot] + (nint)(positions[0] * rowBytes), R * kvE);
        TapF16($"L{layerIndex}.v_f16", positions[0], vc[slot] + (nint)(positions[0] * rowBytes), R * kvE);

        _lfm3.Attention(q, kc[slot], vc[slot], gate, posDev, attnOut, R, nh, nkv, hd, Mutation == Lfm3Mutant.SlidingAsGlobal ? 0 : l.Window, 1.0f / MathF.Sqrt(hd), streamH);
        Tap($"L{layerIndex}.attn_out", positions[0], attnOut, R * qE);
        Project(l.O, attnOut, norm, R);
        ApplyLora(layerIndex, Lfm3LoraSites.OProj, attnOut, norm, R);   // takes the sigmoid-gated attention output
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _spillMonitor.Dispose();
        if (_disposed) return;
        _disposed = true;
        CudaDriverApi.cuCtxSetCurrent(_context.Handle);
        CudaDriverApi.cuStreamSynchronize(_stream.Handle);
        FreeKv();
        DisposeLora();
        foreach (var b in _scratch.Values) CudaDriverApi.cuMemFree_v2(b.Ptr);
        foreach (nint p in _weights) CudaDriverApi.cuMemFree_v2(p);
        _scratch.Clear(); _weights.Clear();
        _cpu.Dispose(); _lfm3.Dispose(); _lfm2.Dispose(); _kernels.Dispose(); _cublas.Dispose(); _stream.Dispose(); _context.Dispose();
    }
}

/// <summary>The <c>lfm3.ptx</c> attention kernel (issue #2169).</summary>
internal sealed unsafe class CudaLfm3Kernels : IDisposable
{
    private readonly CudaModule _module;
    private readonly nint _attention;

    public CudaLfm3Kernels(string ptxDir)
    {
        _module = CudaModule.LoadFromFile(Path.Combine(ptxDir, "lfm3.ptx"));
        try { _attention = _module.GetFunction("lfm3_attention_f16kv"); }
        catch { _module.Dispose(); throw; }
    }

    /// <summary>GQA attention over the F16 K/V cache with an optional sliding window (0 = global) and the per-head sigmoid gate; <paramref name="gate"/> holds the raw logits <c>[rows, heads]</c>.</summary>
    public void Attention(nint q, nint kCache, nint vCache, nint gate, nint positions, nint output, int rows, int heads, int kvHeads, int headDim, int window, float scale, nint stream)
    {
        nint a0 = q, a1 = kCache, a2 = vCache, a3 = gate, a4 = positions, a5 = output; int a6 = heads, a7 = kvHeads, a8 = headDim, a9 = window; float a10 = scale;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10 };
        CudaDriverApi.cuLaunchKernel(_attention, (uint)rows, (uint)heads, 1, 128, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    public void Dispose() => _module.Dispose();
}
