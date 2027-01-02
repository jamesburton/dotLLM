using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cuda.Interop;
using DotLLM.Engine.KvCache.Codecs;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// TurboQuant K/V in place for the Qwen4-Exp CUDA host (#2299, step U1/U2): the QSA layers' K/V live as Lloyd-Max codes plus one F16 norm per head vector, written by
/// the shared codec encode kernel and read in code space by <c>q4e_qsa_attention_tq</c>; the query is rotated into K code space after RoPE and the attention output
/// is rotated back with the V signs BEFORE the sigmoid gate (the gate is elementwise in the original space). The user-facing capability is on since the flip step (F1):
/// <see cref="TryPrepareInPlaceTurboQuantKv"/> calls <see cref="PrepareTurboQuantKv"/>.
/// </summary>
public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel
{
    /// <summary>Codec constants and layout of one TurboQuant K/V request on this instance (device centroids and both sign vectors).</summary>
    internal sealed class Q4eTqState : IDisposable
    {
        public KvCacheConfig Kv { get; }
        public TurboQuantLayout Layout { get; }
        public int Bits => Layout.MseBits;
        public int Levels => 1 << Layout.MseBits;
        public int CodeUintsPerVec => Layout.CodeUintsPerVec;
        public float InvSqrtD { get; }
        public nint Centroids { get; private set; }
        public nint SignsK { get; private set; }
        public nint SignsV { get; private set; }
        /// <summary>Bytes of one position's codes (all KV heads), one side.</summary>
        public long CodeRowBytes => (long)Layout.NumKvHeads * CodeUintsPerVec * sizeof(uint);
        /// <summary>Bytes of one position's norms (all KV heads), one side.</summary>
        public long NormRowBytes => (long)Layout.NumKvHeads * Layout.NormBytes;
        /// <summary>Codes plus norms of one position, one side.</summary>
        public long RowBytes => CodeRowBytes + NormRowBytes;
        /// <summary>Device bytes of the codec constants.</summary>
        public long ConstantBytes => sizeof(float) * (Levels + 2L * Layout.HeadDim);
        private readonly Action<nint> _free;

        public Q4eTqState(KvCacheConfig kv, int headDim, int numKvHeads, Func<long, nint> alloc, Action<nint> free)
        {
            Kv = kv;
            Layout = new TurboQuantLayout(headDim, numKvHeads, kv.TurboQuantBits, TurboQuantLayout.DefaultNorm);
            _free = free;
            var codecK = new TurboQuantCodec(headDim, kv.TurboQuantBits, kv.TurboQuantSeed);
            var codecV = new TurboQuantCodec(headDim, kv.TurboQuantBits, kv.TurboQuantSeed ^ TurboQuantCodec.VSeedMask);
            InvSqrtD = codecK.InvSqrtD;
            try
            {
                Centroids = Upload(codecK.Centroids, alloc);
                SignsK = Upload(codecK.RotationSigns, alloc);
                SignsV = Upload(codecV.RotationSigns, alloc);
            }
            catch { Dispose(); throw; }
        }

        private static nint Upload(ReadOnlySpan<float> src, Func<long, nint> alloc)
        {
            nint p = alloc(src.Length * sizeof(float));
            fixed (float* s = src) CudaDriverApi.cuMemcpyHtoD_v2(p, (nint)s, (nuint)(src.Length * sizeof(float))).ThrowOnError();
            return p;
        }

        public bool Matches(KvCacheConfig kv) => kv.TurboQuantBits == Kv.TurboQuantBits && kv.TurboQuantSeed == Kv.TurboQuantSeed;

        public void Dispose()
        {
            foreach (nint p in new[] { Centroids, SignsK, SignsV }) if (p != 0) _free(p);
            Centroids = SignsK = SignsV = 0;
        }
    }

    private Q4eTqState? _q4eTq;
    private nint[]? _tqKNorm, _tqVNorm;
    private nint _tqMutScratch;
    private long _tqMutScratchBytes;

    /// <summary>True when the QSA K/V are TurboQuant codes + norms on this instance.</summary>
    internal bool Q4eTqActive => _q4eTq is not null;

    /// <summary>Launches of the grouped TurboQuant gather this instance has made (tests: prove the grouped kernel, not the scalar fallback, served a run).</summary>
    internal long Q4eGqaTqLaunches => _kernels.Qwen4ExpGqaTqLaunches;

    /// <summary>The active TurboQuant state (tests), or null.</summary>
    internal Q4eTqState? Q4eTq => _q4eTq;

    /// <summary>Test seam: kernel mutant passed to the code-space gather (see <see cref="CudaKernels.LaunchQ4eQsaAttentionTq"/>); 0 in production.</summary>
    internal int Q4TqKernelMutant { get; set; }

    /// <summary>True when this host can hold TurboQuant K/V for <paramref name="kv"/>: a Qwen4Exp trunk, an eligible geometry and every kernel loaded.</summary>
    internal bool CanRunTurboQuantKv(KvCacheConfig kv)
        => _q4 is not null && Config.Architecture == Architecture.Qwen4Exp && _edge0 is null && TurboQuantInPlaceSupport.Eligible(kv, Config) && _kernels.HasQwen4ExpTq;

    /// <summary>
    /// Prepares this instance to hold its QSA K/V as TurboQuant codes (#2299). Idempotent: the same request again is a no-op that answers true; an ineligible request
    /// (not a Qwen4Exp trunk, geometry or kernels missing) answers false and changes nothing; a DIFFERENT request once K/V storage exists throws, because rows written in
    /// another format or seed would decode to plausible garbage. A request made before any storage exists replaces the format. No process-wide state is touched.
    /// </summary>
    /// <param name="kv">The TurboQuant request (both sides MSE TurboQuant).</param>
    /// <returns>Whether the instance now runs the request in place.</returns>
    /// <exception cref="InvalidOperationException">K/V storage is already allocated in another format.</exception>
    internal bool PrepareTurboQuantKv(KvCacheConfig kv)
    {
        if (!CanRunTurboQuantKv(kv)) return false;
        if (_q4eTq is { } cur && cur.Matches(kv)) return true;
        if (KvInUse)
            throw new InvalidOperationException(
                "Qwen4Exp CUDA: the K/V storage (a cache handle, or an MTP state) already exists in another format; a different TurboQuant request cannot be applied after first use. Create a new model instance.");
        _context.MakeCurrent();
        _q4eTq?.Dispose();
        _q4eTq = new Q4eTqState(kv, Config.HeadDim, Config.NumKvHeads, b => { AdmitDeviceGrowth(b, "TurboQuant codec constants"); return AllocDevice(b); }, p => CudaDriverApi.cuMemFree_v2(p));
        _q4eKvQ8 = false;
        return true;
    }

    /// <summary>Public per-instance entry for a TurboQuant K/V request (tests and the flip step): <see cref="PrepareTurboQuantKv"/>.</summary>
    /// <param name="kv">The TurboQuant request.</param>
    /// <returns>Whether the instance runs the request in place.</returns>
    public bool ConfigureKvStorageTurboQuant(KvCacheConfig kv) => PrepareTurboQuantKv(kv);

    /// <summary>MTP states created in TurboQuant mode and not yet disposed (a format change is refused while any lives).</summary>
    private int _mtpTqStatesLive;
    internal void MtpTqStateCreated() => Interlocked.Increment(ref _mtpTqStatesLive);
    internal void MtpTqStateDisposed() => Interlocked.Decrement(ref _mtpTqStatesLive);

    /// <summary>Device bytes the planner reserves for <paramref name="tokens"/> tokens of QSA K/V on <paramref name="attentionLayers"/> layers: TurboQuant codes plus norms for a TurboQuant request, else Q8_0 or F16 rows.</summary>
    internal static long PlannedKvBytes(ModelConfig config, int attentionLayers, int tokens, KvCacheConfig? kvRequest, bool q8)
    {
        long row;
        if (kvRequest is { } kv && kv.IsTurboQuantAny && TurboQuantInPlaceSupport.Eligible(kv, config))
        {
            var layout = new TurboQuantLayout(config.HeadDim, config.NumKvHeads, kv.TurboQuantBits, TurboQuantLayout.DefaultNorm);
            row = (long)layout.CodeUintsPerVec * 4 * config.NumKvHeads + layout.NormBytes * config.NumKvHeads;
        }
        else if (q8) row = CudaKernels.Q8KvRowBytes(config.NumKvHeads * config.HeadDim);
        else row = (long)config.NumKvHeads * config.HeadDim * sizeof(ushort);
        return (long)tokens * attentionLayers * 2 * row;
    }

    private void FreeTqKvNorms()
    {
        FreeF16KvStorage(_tqKNorm, _tqVNorm);
        _tqKNorm = null; _tqVNorm = null;
    }

    /// <summary>
    /// TurboQuant arm of <c>EnsureF16KvCache</c>: per layer and side one zeroed code buffer (<c>[position, kvHead, codeUintsPerVec]</c> words plus a trailing guard word)
    /// and one zeroed F16 norm buffer (rounded to a whole word). Growth copies the live rows of codes and norms only: the guard word is re-created zero at the end of the
    /// NEW allocation, never copied from the old end.
    /// </summary>
    private void EnsureTqKvCache(int maxSeqLen)
    {
        var t = _q4eTq!;
        if (_f16KCache is not null && maxSeqLen <= _f16CacheMaxSeqLen) return;
        int keepRows = _f16KCache is null ? 0 : Math.Min(_f16CacheCurrentLength, _f16CacheMaxSeqLen);
        long codeBytes = (long)maxSeqLen * t.CodeRowBytes + 4;
        long normBytes = ((long)maxSeqLen * t.NormRowBytes + 3) / 4 * 4;
        if (keepRows == 0)
        {
            FreeF16KvStorage(_f16KCache, _f16VCache); FreeTqKvNorms();
            _f16KCache = null; _f16VCache = null;
            _f16CacheMaxSeqLen = 0; _f16CacheCurrentLength = 0;
        }
        AdmitDeviceGrowth((codeBytes + normBytes) * 2L * _attentionLayerCount, $"TurboQuant KV cache (tq{t.Bits}) for {maxSeqLen} tokens");
        var newK = new nint[_attentionLayerCount]; var newV = new nint[_attentionLayerCount];
        var newKn = new nint[_attentionLayerCount]; var newVn = new nint[_attentionLayerCount];
        nint streamH = _stream.Handle;
        try
        {
            for (int i = 0; i < _attentionLayerCount; i++)
            {
                newK[i] = AllocZeroed(codeBytes); newV[i] = AllocZeroed(codeBytes);
                newKn[i] = AllocZeroed(normBytes); newVn[i] = AllocZeroed(normBytes);
            }
            if (keepRows > 0)
            {
                long keepCode = (long)keepRows * t.CodeRowBytes, keepNorm = (long)keepRows * t.NormRowBytes;
                for (int i = 0; i < _attentionLayerCount; i++)
                {
                    CudaDriverApi.cuMemcpyDtoDAsync_v2(newK[i], _f16KCache![i], (nuint)keepCode, streamH).ThrowOnError();
                    CudaDriverApi.cuMemcpyDtoDAsync_v2(newV[i], _f16VCache![i], (nuint)keepCode, streamH).ThrowOnError();
                    CudaDriverApi.cuMemcpyDtoDAsync_v2(newKn[i], _tqKNorm![i], (nuint)keepNorm, streamH).ThrowOnError();
                    CudaDriverApi.cuMemcpyDtoDAsync_v2(newVn[i], _tqVNorm![i], (nuint)keepNorm, streamH).ThrowOnError();
                }
                _stream.Synchronize();
            }
        }
        catch
        {
            try { _stream.Synchronize(); } catch { /* a faulted stream: free regardless */ }
            FreeF16KvStorage(newK, newV); FreeF16KvStorage(newKn, newVn);
            throw;
        }
        FreeF16KvStorage(_f16KCache, _f16VCache); FreeTqKvNorms();
        _f16KCache = newK; _f16VCache = newV; _tqKNorm = newKn; _tqVNorm = newVn;
        _f16CacheMaxSeqLen = maxSeqLen;
        _f16CacheCurrentLength = keepRows;
    }

    private static nint AllocZeroed(long bytes)
    {
        nint p = AllocDevice(bytes);
        CudaDriverApi.cuMemsetD8_v2(p, 0, (nuint)bytes).ThrowOnError();
        return p;
    }

    /// <summary>
    /// Encodes the F32 K and V rows of one QSA layer into the TurboQuant slot (the codec encode kernel shared with the dense host: byte-exact with the CPU codec).
    /// K rows use the K signs, V rows the V signs (an independent seed). Contiguous positions are one launch per side; scattered positions one per row.
    /// </summary>
    private void WriteTqKvRows(int layerSlot, nint kSrcF32, nint vSrcF32, ReadOnlySpan<int> positions)
    {
        var t = _q4eTq!;
        int seqLen = positions.Length;
        bool contiguous = seqLen > 0;
        int maxPos = positions[0];
        for (int i = 0; i < seqLen; i++)
        {
            int p = positions[i];
            if ((uint)p >= (uint)_f16CacheMaxSeqLen)
                throw new ArgumentOutOfRangeException(nameof(positions), $"Position {p} at index {i} exceeds TurboQuant KV cache capacity {_f16CacheMaxSeqLen}.");
            if (p > maxPos) maxPos = p;
            if (i > 0 && positions[i] != positions[i - 1] + 1) contiguous = false;
        }
        EncodeTqRows(t, kSrcF32, _f16KCache![layerSlot], _tqKNorm![layerSlot], t.SignsK, positions, contiguous);
        EncodeTqRows(t, vSrcF32, _f16VCache![layerSlot], _tqVNorm![layerSlot], t.SignsV, positions, contiguous);
        int newLength = maxPos + 1;
        if (newLength > _f16CacheCurrentLength) _f16CacheCurrentLength = newLength;
    }

    private void EncodeTqRows(Q4eTqState t, nint src, nint codes, nint norms, nint signs, ReadOnlySpan<int> positions, bool contiguous)
    {
        int d = Config.HeadDim, nKv = Config.NumKvHeads, kvElems = nKv * d;
        nint streamH = _stream.Handle;
        if (contiguous)
        {
            _kernels.LaunchTurboQuantEncodeF32(src, t.Centroids, signs, codes, norms, positions.Length, d, nKv, t.Bits, t.CodeUintsPerVec, t.Levels, positions[0], t.InvSqrtD, streamH, TqNormFormat.F16);
            return;
        }
        for (int i = 0; i < positions.Length; i++)
            _kernels.LaunchTurboQuantEncodeF32(src + (nint)((long)i * kvElems * sizeof(float)), t.Centroids, signs, codes, norms, 1, d, nKv, t.Bits, t.CodeUintsPerVec, t.Levels, positions[i], t.InvSqrtD, streamH, TqNormFormat.F16);
    }

    /// <summary>Test hook: the cached TurboQuant K (or V) codes and F16 norms of attention slot <paramref name="slot"/>, rows <c>[0, rows)</c>, as raw bytes (codes then norms).</summary>
    internal (byte[] Codes, byte[] Norms) DebugReadTqKvRowsForTest(int slot, int rows, bool value)
    {
        var t = _q4eTq ?? throw new InvalidOperationException("The model does not hold a TurboQuant K/V cache.");
        if (_f16KCache is null || rows <= 0) return ([], []);
        _context.MakeCurrent();
        _stream.Synchronize();
        var codes = new byte[rows * t.CodeRowBytes + (rows == _f16CacheMaxSeqLen ? 4 : 0)];   // the whole buffer also returns the trailing guard word
        var norms = new byte[rows * t.NormRowBytes];
        fixed (byte* c = codes) CudaDriverApi.cuMemcpyDtoH_v2((nint)c, (value ? _f16VCache : _f16KCache)![slot], (nuint)codes.Length).ThrowOnError();
        fixed (byte* n = norms) CudaDriverApi.cuMemcpyDtoH_v2((nint)n, (value ? _tqVNorm : _tqKNorm)![slot], (nuint)norms.Length).ThrowOnError();
        return (codes, norms);
    }

    /// <summary>Device bytes the TurboQuant K/V cache holds now (codes, guard words, norms, both sides, every QSA layer) plus the codec constants.</summary>
    internal long TqKvAllocatedBytes
    {
        get
        {
            if (_q4eTq is not { } t) return 0;
            long constants = t.ConstantBytes;
            if (_f16KCache is null) return constants;
            long codeBytes = (long)_f16CacheMaxSeqLen * t.CodeRowBytes + 4, normBytes = ((long)_f16CacheMaxSeqLen * t.NormRowBytes + 3) / 4 * 4;
            return (codeBytes + normBytes) * 2L * _attentionLayerCount + constants;
        }
    }

    /// <summary>Device pointers of one TurboQuant K/V slot (tests: direct kernel launches over the model's own buffers).</summary>
    internal (nint KCodes, nint VCodes, nint KNorm, nint VNorm) TqSlotPointers(int slot) => (_f16KCache![slot], _f16VCache![slot], _tqKNorm![slot], _tqVNorm![slot]);

    /// <summary>
    /// The QSA gather launch of a TurboQuant slot (#2299 S1): the grouped code-space gather (one block per (row, KV head), each K / V vector decoded once for all its query
    /// heads) where <see cref="Q4TqUsesGrouped"/> holds, else the scalar twin over one (row, head) per block, which stays the reference and the fallback.
    /// </summary>
    private void LaunchQsaAttentionTq(nint q, nint kc, nint vc, nint kn, nint vn, nint sel, nint attnOut, int row0, int rows, int nH, int nKv, int d, int bs, int budget, float scale)
    {
        var t = _q4eTq!;
        if (Q4TqUsesGrouped(t.Bits, Q4QsaGqa, _kernels, Q4TqKernelMutant, nH, nKv, d, bs, budget))
        {
            _kernels.LaunchQ4eQsaAttentionGqaTq(q, kc, vc, kn, vn, t.Centroids, sel, _state.PositionsDevice, attnOut, row0, rows, nH, nKv, d, bs, budget, scale, t.Bits, t.CodeUintsPerVec, 0, _stream.Handle);
            return;
        }
        _kernels.LaunchQ4eQsaAttentionTq(q, kc, vc, kn, vn, t.Centroids, sel, _state.PositionsDevice, attnOut, row0, rows, nH, nKv, d, bs, budget, scale, t.Bits, t.CodeUintsPerVec, Q4TqKernelMutant, _stream.Handle);
    }

    /// <summary>
    /// Whether a TurboQuant QSA gather launch takes the grouped kernel: the shared switch (<c>DOTLLM_CUDA_QSA_GQA</c> / <see cref="Q4QsaGqa"/>) is on, no scalar-kernel mutant is
    /// armed (those live in the scalar twin), the shape is served (4 / 8-bit codes, head_dim 64 or 256, 2..8 query heads per KV head), the entry is in the loaded PTX and the
    /// working set fits the shared-memory window.
    /// </summary>
    internal static bool Q4TqUsesGrouped(int bits, bool enabled, CudaKernels kernels, int scalarMutant, int nH, int nKv, int d, int bs, int budget)
        => enabled && scalarMutant == 0 && CudaKernels.Qwen4ExpGqaTqSupports(bits, nH, nKv, d) && kernels.HasQwen4ExpGqaTq(bits, d)
           && CudaKernels.Qwen4ExpGqaTqSharedBytes(bits, bs, budget) <= CudaKernels.Qwen4ExpMaxDynamicSharedBytes;
}
