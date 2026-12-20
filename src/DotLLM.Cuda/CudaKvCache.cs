using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Tensors;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// GPU-resident KV-cache storing FP16 key and value vectors per layer.
/// Layout: [maxSeqLen, numKvHeads * headDim] per layer, FP16.
/// </summary>
/// <remarks>
/// Prefix reuse (issue #1594): the cache owns its buffers and keeps its rows after a request ends, so the engine's live
/// <c>PrefixCache</c> retains it and a later request cuts it back (<see cref="Rollback"/>) to the common prompt prefix
/// (<see cref="IPrefixReusableKvCache"/>), grows it when the next turn is longer (<see cref="TryGrowTo"/>), or seeds a fresh cache
/// from a protected entry's shared rows (<see cref="TrySeedPrefixFrom"/>). Growth and seeding copy F16 rows device to device.
/// </remarks>
public sealed class CudaKvCache : IKvCache, IPerLayerKvCache, IHostStagedKvCache, IPrefixReusableKvCache, IKvPrefixSeedable,
    IDeviceResidentKvCache
{
    private readonly nint[] _keys;
    private readonly nint[] _values;
    private readonly int _numLayers;
    private readonly KvGeometry _geom;     // per-layer KV row width (numKvHeads(l) * headDim(l))
    private readonly bool _uniform;        // _geom.IsUniform, hoisted for the hot path
    private readonly int _uniformStride;   // _geom.UniformStride when _uniform; else 0
    private int _maxSeqLen;                // raised by TryGrowTo (issue #1594)
    private int _currentLength;
    private int _generation;               // bumped whenever a layer's device buffers are replaced (TryGrowTo)
    // CUDA context this cache's buffers live on. Non-null only for explicit multi-device placement
    // (e.g. the cross-device handoff): host↔device staging makes this current first so a copy targets
    // the right GPU. Null = legacy single-device callers operate on the ambient current context.
    private readonly CudaContext? _context;
    // Compact sliding-window rows (#2414, docs/KV_CACHE.md "Muse Glimmer ring contract"). Null unless the geometry carries windows.
    // A windowed layer holds 2*(W-1+Margin) rows, row 0 = position BaseOf(layer); a position p lives in row p - BaseOf(layer).
    private readonly SlidingWindowRows? _rows;

    /// <inheritdoc/>
    public int CurrentLength => _currentLength;

    /// <inheritdoc/>
    public int MaxLength => _maxSeqLen;

    /// <inheritdoc/>
    public long DeviceBytes => _rows is null ? BytesFor(_geom, _maxSeqLen) : _rows.AllocatedBytes(l => 2L * Stride(l) * sizeof(ushort));

    /// <inheritdoc/>
    int IPerLayerKvCache.LayerCount => _numLayers;

    /// <summary>
    /// Changes whenever a layer's device buffers are replaced (<see cref="TryGrowTo"/>). A captured decode graph bakes those pointers
    /// in, so <see cref="CudaTransformerModel"/> keys its graphs on the cache AND this value and recaptures when it moves.
    /// </summary>
    internal int Generation => _generation;

    /// <inheritdoc/>
    public int KvStrideOf(int layerIndex) => _geom.KvStrideOf(layerIndex);

    /// <summary>Per-layer KV row width (FP16 elements); scalar shortcut hoisted when uniform.</summary>
    private int Stride(int layerIndex) => _uniform ? _uniformStride : _geom.KvStrideOf(layerIndex);

    /// <summary>
    /// Allocates GPU KV-cache buffers for all layers with a single uniform
    /// <c>numKvHeads * headDim</c> stride. Byte-identical to the per-layer constructor
    /// with <see cref="KvGeometry.Uniform"/>.
    /// </summary>
    /// <param name="numLayers">Number of transformer layers.</param>
    /// <param name="numKvHeads">Number of KV attention heads.</param>
    /// <param name="headDim">Dimension per head.</param>
    /// <param name="maxSeqLen">Maximum sequence length.</param>
    /// <param name="context">Optional CUDA context for explicit multi-device placement; null uses the current context.</param>
    public CudaKvCache(int numLayers, int numKvHeads, int headDim, int maxSeqLen, CudaContext? context = null)
        : this(KvGeometry.Uniform(numLayers, numKvHeads, headDim), maxSeqLen, context)
    {
    }

    /// <summary>
    /// Allocates GPU KV-cache buffers from a Core <see cref="KvGeometry"/> descriptor.
    /// Uniform for every dense/GQA/MoE model (byte-identical to the scalar constructor);
    /// per-layer for Gemma-4. NOTE: the Gemma-4 CUDA attention path is currently cacheless,
    /// so this per-layer support is the constructor/buffer-sizing surface only — it unblocks
    /// a future CUDA Gemma-4 decode path without shipping one here.
    /// </summary>
    public CudaKvCache(KvGeometry geometry, int maxSeqLen, CudaContext? context = null)
    {
        _numLayers = geometry.LayerCount;
        _geom = geometry;
        _uniform = geometry.IsUniform;
        _uniformStride = geometry.IsUniform ? geometry.UniformStride : 0;
        _maxSeqLen = maxSeqLen;
        _context = context;
        _keys = new nint[_numLayers];
        _values = new nint[_numLayers];
        if (geometry.HasSlidingWindows) _rows = new SlidingWindowRows(geometry, maxSeqLen);

        // Bind the target device before allocating so the buffers land on this cache's GPU.
        _context?.MakeCurrent();

        // #1848: admitted against free VRAM before anything is allocated. Under WDDM a cache past dedicated VRAM is not refused by
        // the driver, it lands in shared system memory and every attention read crosses PCIe. The refusal names the remedies; the
        // engine evicts retained prefix entries and retries before it gives up (TextGenerator.AllocateKvCache).
        CudaAdmission.EnsureFits($"KV cache (f16) for {maxSeqLen} tokens", EstimateKv(geometry, maxSeqLen, SlidingWindowRows.MaxAppendWithoutGrowth(geometry)).PeakBytes);   // rings + the compaction staging peak (#2440)

        for (int i = 0; i < _numLayers; i++)
        {
            long bytesPerLayer = (long)(_rows?.CapacityOf(i) ?? maxSeqLen) * geometry.KvStrideOf(i) * sizeof(ushort); // FP16
            CudaDriverApi.cuMemAlloc_v2(out _keys[i], (nuint)bytesPerLayer).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out _values[i], (nuint)bytesPerLayer).ThrowOnError();
        }
    }

    /// <summary>
    /// Device bytes a cache of <paramref name="maxSeqLen"/> positions allocates (#1848): FP16 K and V rows for every layer.
    /// </summary>
    /// <param name="geometry">Per-layer KV row widths.</param>
    /// <param name="maxSeqLen">Positions.</param>
    /// <returns>Bytes.</returns>
    internal static long BytesFor(KvGeometry geometry, int maxSeqLen) => EstimateKv(geometry, maxSeqLen).SteadyBytes;

    /// <summary>
    /// The shared KV estimate (#2440) of an F16 cache: rings for windowed layers, and the staging buffer an overlapping compaction allocates
    /// for a moment (<see cref="KvMoveScratch.Transient"/>) plus the old and new buffer a regrow holds together, in <see cref="KvEstimate.PeakBytes"/>.
    /// </summary>
    /// <param name="geometry">Per-layer geometry (compact windows when the cache will be).</param>
    /// <param name="maxSeqLen">Positions.</param>
    /// <param name="appendRows">Largest append (the prefill chunk); 0 charges no regrow.</param>
    /// <returns>The estimate.</returns>
    internal static KvEstimate EstimateKv(KvGeometry geometry, int maxSeqLen, int appendRows = 0)
        => KvMemoryEstimate.Estimate(geometry, maxSeqLen, KvLayouts.Dense(geometry, sizeof(ushort)), KvMoveScratch.Transient, appendRows: appendRows);

    /// <summary><see cref="EstimateKv"/> as <c>fixed + perToken x context</c> for the dense context fit.</summary>
    /// <param name="geometry">Per-layer geometry (compact windows when the cache will be).</param>
    /// <param name="appendRows">Largest append.</param>
    /// <returns>The linear model.</returns>
    internal static KvLinearEstimate LinearKv(KvGeometry geometry, int appendRows = 0)
        => KvMemoryEstimate.Linear(geometry, KvLayouts.Dense(geometry, sizeof(ushort)), KvMoveScratch.Transient, appendRows: appendRows);

    /// <summary>Test-only mutant: the compaction copies one row too few (drops the newest kept row).</summary>
    internal static bool CompactCopyMutant;

    /// <summary>True when windowed layers keep only their recent rows (compact ring, #2414).</summary>
    internal bool HasSlidingWindows => _rows is not null;

    /// <summary>True when writing position <paramref name="position"/> would compact or reallocate any windowed layer.</summary>
    internal bool WouldCompact(int position)
    {
        if (_rows is null) return false;
        for (int l = 0; l < _numLayers; l++)
            if (_rows.TryPlan(l, position, position, _currentLength, out _)) return true;
        return false;
    }

    /// <summary>Position held in row 0 of <paramref name="layerIndex"/> (0 for a full layer or a cache without windows).</summary>
    /// <param name="layerIndex">Layer index.</param>
    /// <returns>The row base: attention kernels get <c>positionOffset - base</c> and <c>seqKv - base</c>.</returns>
    internal int BaseOf(int layerIndex) => _rows?.BaseOf(layerIndex) ?? 0;

    /// <summary>
    /// Makes positions <c>[minPos, maxPos]</c> of a windowed layer addressable: compacts the kept rows to the front of the layer's
    /// buffers (staging copy when the ranges overlap) or reallocates them, then records the new base. No-op without windows.
    /// Must run before a write at those positions; rows are then written at <c>pos - BaseOf(layer)</c>.
    /// </summary>
    internal void PrepareRows(int layer, int minPos, int maxPos)
    {
        if (_rows is null || !_rows.TryPlan(layer, minPos, maxPos, _currentLength, out var m)) return;
        _context?.MakeCurrent();
        long rowBytes = (long)Stride(layer) * sizeof(ushort);
        MoveRows(ref _keys[layer], m, rowBytes);
        MoveRows(ref _values[layer], m, rowBytes);
        if (m.Resize) _generation++;
        _rows.Commit(layer, m);
    }

    // Moves m.Keep rows from row m.Shift to row 0, into a fresh buffer of m.Capacity rows when m.Resize. Legacy-stream copies wait on
    // the model's (blocking) stream, so no earlier write on the old rows is still in flight.
    private static void MoveRows(ref nint buffer, in WindowMove m, long rowBytes)
    {
        nuint keep = (nuint)((long)(m.Keep - (CompactCopyMutant && m.Keep > 0 ? 1 : 0)) * rowBytes);   // mutant: copy range one row short
        nint src = buffer + (nint)((long)m.Shift * rowBytes);
        if (m.Resize)
        {
            // A ring that outgrows its buffer (an append past MaxAppendWithoutGrowth) is admitted here, so it is refused instead of spilling into system memory (#2440).
            CudaAdmission.EnsureFits("KV ring regrow", (long)m.Capacity * rowBytes);
            CudaDriverApi.cuMemAlloc_v2(out nint nb, (nuint)((long)m.Capacity * rowBytes)).ThrowOnError();
            if (keep > 0) CudaDriverApi.cuMemcpyDtoD_v2(nb, src, keep).ThrowOnError();
            CudaDriverApi.cuMemFree_v2(buffer);
            buffer = nb;
        }
        else if (keep > 0 && m.Shift > 0)
        {
            if (m.Shift >= m.Keep)
                CudaDriverApi.cuMemcpyDtoD_v2(buffer, src, keep).ThrowOnError();   // disjoint
            else
            {
                CudaDriverApi.cuMemAlloc_v2(out nint tmp, keep).ThrowOnError();   // overlapping: stage
                try
                {
                    CudaDriverApi.cuMemcpyDtoD_v2(tmp, src, keep).ThrowOnError();
                    CudaDriverApi.cuMemcpyDtoD_v2(buffer, tmp, keep).ThrowOnError();
                }
                finally { CudaDriverApi.cuMemFree_v2(tmp); }
            }
        }
    }

    /// <summary>
    /// Updates KV-cache from device pointers (used by <see cref="CudaTransformerModel"/>).
    /// </summary>
    /// <param name="keysDevice">Device pointer to new K data [seqLen, kvStride] FP16.</param>
    /// <param name="valuesDevice">Device pointer to new V data [seqLen, kvStride] FP16.</param>
    /// <param name="positions">Host-side positions for updating _currentLength.</param>
    /// <param name="seqLen">Number of new tokens.</param>
    /// <param name="layerIndex">Layer index.</param>
    /// <param name="stream">CUDA stream (currently unused — copies are synchronous).</param>
    internal void UpdateDevice(nint keysDevice, nint valuesDevice,
                                 ReadOnlySpan<int> positions, int seqLen,
                                 int layerIndex, nint stream)
    {
        long rowBytes = (long)Stride(layerIndex) * sizeof(ushort); // FP16 KV-cache

        if (_rows is not null && seqLen > 0)
        {
            int lo = positions[0], hi = positions[0];
            for (int i = 1; i < seqLen; i++) { if (positions[i] < lo) lo = positions[i]; if (positions[i] > hi) hi = positions[i]; }
            PrepareRows(layerIndex, lo, hi);
        }
        int rowBase = BaseOf(layerIndex);

        // Detect contiguous positions for bulk copy (common case: prefill or sequential decode)
        bool contiguous = seqLen > 0;
        for (int i = 0; i < seqLen; i++)
        {
            if ((uint)positions[i] >= (uint)_maxSeqLen)
                throw new ArgumentOutOfRangeException(nameof(positions),
                    $"Position {positions[i]} at index {i} exceeds max KV-cache length {_maxSeqLen}.");
            if (i > 0 && positions[i] != positions[i - 1] + 1)
                contiguous = false;
        }

        if (contiguous && seqLen > 1)
        {
            // Bulk copy: single D2D transfer for all positions
            long bulkBytes = (long)seqLen * rowBytes;
            nint kDst = _keys[layerIndex] + (nint)((long)(positions[0] - rowBase) * rowBytes);
            nint vDst = _values[layerIndex] + (nint)((long)(positions[0] - rowBase) * rowBytes);
            CudaDriverApi.cuMemcpyDtoDAsync_v2(kDst, keysDevice, (nuint)bulkBytes, stream).ThrowOnError();
            CudaDriverApi.cuMemcpyDtoDAsync_v2(vDst, valuesDevice, (nuint)bulkBytes, stream).ThrowOnError();
        }
        else
        {
            // Per-position copy (non-contiguous positions, e.g., prompt cache partial reuse)
            for (int i = 0; i < seqLen; i++)
            {
                int pos = positions[i];
                nint kDst = _keys[layerIndex] + (nint)((long)(pos - rowBase) * rowBytes);
                nint vDst = _values[layerIndex] + (nint)((long)(pos - rowBase) * rowBytes);
                nint kSrc = keysDevice + (nint)(i * rowBytes);
                nint vSrc = valuesDevice + (nint)(i * rowBytes);
                CudaDriverApi.cuMemcpyDtoDAsync_v2(kDst, kSrc, (nuint)rowBytes, stream).ThrowOnError();
                CudaDriverApi.cuMemcpyDtoDAsync_v2(vDst, vSrc, (nuint)rowBytes, stream).ThrowOnError();
            }
        }

        // Update length
        int maxPos = positions[seqLen - 1];
        for (int i = 0; i < seqLen; i++)
        {
            if (positions[i] > maxPos) maxPos = positions[i];
        }
        int newLength = maxPos + 1;
        if (newLength > _currentLength)
            _currentLength = newLength;
    }

    internal void UpdateDevicePositioned(nint keysDevice, nint valuesDevice,
                                           ReadOnlySpan<int> positions, int seqLen,
                                           int layerIndex, nint stream, CudaKernels kernels,
                                           nint positionsDevice)
    {
        if (seqLen != 1)
        {
            UpdateDevice(keysDevice, valuesDevice, positions, seqLen, layerIndex, stream);
            return;
        }

        int pos = positions[0];
        if ((uint)pos >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(positions),
                $"Position {pos} exceeds max KV-cache length {_maxSeqLen}.");

        if (_rows is not null)
        {
            // The kernel indexes by the device position, which is absolute; a rebased row needs the host-known base.
            UpdateDevice(keysDevice, valuesDevice, positions, seqLen, layerIndex, stream);
            return;
        }
        kernels.LaunchKvCacheUpdatePos(
            keysDevice, valuesDevice, _keys[layerIndex], _values[layerIndex],
            positionsDevice, Stride(layerIndex), stream);

        int newLength = pos + 1;
        if (newLength > _currentLength)
            _currentLength = newLength;
    }

    /// <summary>Returns device pointer to cached keys for the given layer.</summary>
    internal nint GetKeysPtr(int layerIndex) => _keys[layerIndex];

    /// <summary>Returns device pointer to cached values for the given layer.</summary>
    internal nint GetValuesPtr(int layerIndex) => _values[layerIndex];

    /// <summary>
    /// Single-token KV-cache write where the destination row index is read from a
    /// device-resident int. Used by the CUDA Graphs decode replay path: under graph
    /// capture, host-computed addresses (as in <see cref="UpdateDevice"/>) get baked
    /// into the graph at instantiate time and the next replay would clobber the
    /// same row. Writing through a device-side index keeps the graph topology
    /// invariant while still landing each token at the correct position.
    /// </summary>
    /// <param name="newKeyDevice">Device pointer to new K row (FP16, kvStride elements).</param>
    /// <param name="newValueDevice">Device pointer to new V row (FP16, kvStride elements).</param>
    /// <param name="layerIndex">Layer index.</param>
    /// <param name="posPtrDevice">Device pointer to a 4-byte int holding the absolute row index.</param>
    /// <param name="stream">CUDA stream.</param>
    /// <param name="kernels">Kernel dispatcher.</param>
    internal void UpdateDeviceSingleDevicePos(
        nint newKeyDevice, nint newValueDevice,
        int layerIndex, nint posPtrDevice, nint stream, CudaKernels kernels)
    {
        if (_rows is not null)
            throw new NotSupportedException("Device-scalar graph KV writes are not supported over compact sliding-window rows (#2414).");
        int stride = Stride(layerIndex);
        kernels.LaunchKvWriteOneF16(newKeyDevice, _keys[layerIndex], stride, posPtrDevice, stream);
        kernels.LaunchKvWriteOneF16(newValueDevice, _values[layerIndex], stride, posPtrDevice, stream);
    }

    /// <summary>
    /// Updates the host-side <see cref="CurrentLength"/> after a graph-launched
    /// decode step. The graph itself wrote to the cache at the device-side index;
    /// this just keeps the metadata in sync so subsequent prefill / non-graph
    /// callers see the right length.
    /// </summary>
    internal void AdvanceLengthForGraphDecode(int newLength)
    {
        if (newLength > _currentLength) _currentLength = newLength;
    }

    /// <summary>
    /// Decode-step fused RoPE + KV-cache write. Replaces a separate
    /// <see cref="CudaKernels.LaunchRoPE"/> followed by two
    /// <c>cuMemcpyDtoDAsync</c>s with a single launch.
    /// Q is rotated in place on <paramref name="qSrc"/>; rotated K is written to
    /// <c>K_cache[layer] + position * kvStride</c>; V is plain-copied to
    /// <c>V_cache[layer] + position * kvStride</c>. Updates host-side length.
    /// </summary>
    /// <param name="qSrc">Device pointer to Q (in-place rotation target).</param>
    /// <param name="kSrc">Device pointer to K projection scratch.</param>
    /// <param name="vSrc">Device pointer to V projection scratch.</param>
    /// <param name="positionsDevice">Device int[1] holding the RoPE position.</param>
    /// <param name="position">Host-side absolute position (used for cache row + length update).</param>
    /// <param name="layerIndex">Layer index.</param>
    /// <param name="numHeads">Number of Q heads.</param>
    /// <param name="numKvHeads">Number of KV heads.</param>
    /// <param name="headDim">Per-head dimension.</param>
    /// <param name="ropeDim">RoPE rotation width (≤ headDim).</param>
    /// <param name="ropeTheta">RoPE base.</param>
    /// <param name="ropeType">0 = standard pairs, 1 = NeoX split halves.</param>
    /// <param name="stream">CUDA stream.</param>
    /// <param name="kernels">Kernel dispatcher.</param>
    /// <param name="ropeInvFreq">Dense-YaRN ramped inverse-frequency device buffer
    /// (<c>ropeDim/2</c> floats), or 0 for the kernel's in-kernel <c>powf(theta, ...)</c>. See #366.</param>
    /// <param name="ropeMscale">Dense-YaRN cos/sin multiplier, or 1.0f when inactive. See #366.</param>
    internal void FusedRopeAndUpdateDevice(
        nint qSrc, nint kSrc, nint vSrc,
        nint positionsDevice, int position,
        int layerIndex,
        int numHeads, int numKvHeads, int headDim,
        int ropeDim, float ropeTheta, int ropeType,
        nint stream, CudaKernels kernels,
        nint ropeInvFreq = 0, float ropeMscale = 1.0f)
    {
        if ((uint)position >= (uint)_maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(position),
                $"Position {position} exceeds max KV-cache length {_maxSeqLen}.");

        PrepareRows(layerIndex, position, position);
        kernels.LaunchFusedRopeKvWriteF16(
            qSrc, kSrc, vSrc,
            _keys[layerIndex], _values[layerIndex],
            positionsDevice, position - BaseOf(layerIndex),
            numHeads, numKvHeads, headDim,
            ropeDim, Stride(layerIndex), ropeTheta, ropeType,
            stream, ropeInvFreq, ropeMscale);

        int newLength = position + 1;
        if (newLength > _currentLength)
            _currentLength = newLength;
    }

    /// <summary>
    /// Returns true when the fused-RoPE+KV-write kernel is loaded on
    /// <paramref name="kernels"/>. Used to gate the fused decode path.
    /// </summary>
    internal static bool SupportsFusedRopeAndUpdate(CudaKernels kernels) =>
        kernels.HasFusedRopeKvWriteKernel;

    // ── IKvCache interface implementation ─────────────────────────────

    /// <inheritdoc/>
    public void Update(ITensor keys, ITensor values, ReadOnlySpan<int> positions, int layerIndex)
    {
        throw new NotSupportedException("CudaKvCache.Update(ITensor) not supported. Use UpdateDevice().");
    }

    /// <inheritdoc/>
    public void Update(TensorRef keys, TensorRef values, ReadOnlySpan<int> positions, int layerIndex)
    {
        throw new NotSupportedException("CudaKvCache.Update(TensorRef) not supported. Use UpdateDevice().");
    }

    /// <inheritdoc/>
    public ITensor GetKeys(int layerIndex)
    {
        throw new NotSupportedException("CudaKvCache.GetKeys(ITensor) not supported. Use GetKeysPtr().");
    }

    /// <inheritdoc/>
    public ITensor GetValues(int layerIndex)
    {
        throw new NotSupportedException("CudaKvCache.GetValues(ITensor) not supported. Use GetValuesPtr().");
    }

    /// <inheritdoc/>
    public TensorRef GetKeysRef(int layerIndex) =>
        new(_currentLength, Stride(layerIndex), DType.Float16, 0, _keys[layerIndex]);

    /// <inheritdoc/>
    public TensorRef GetValuesRef(int layerIndex) =>
        new(_currentLength, Stride(layerIndex), DType.Float16, 0, _values[layerIndex]);

    /// <inheritdoc/>
    public void Rollback(int length)
    {
        if ((uint)length > (uint)_currentLength)
            throw new ArgumentOutOfRangeException(nameof(length));
        _currentLength = length;
        if (length == 0) _rows?.Reset();
        WasRolledBack = true;
    }

    /// <summary>
    /// Set on the first <see cref="Rollback"/> call against this cache (speculative verify, prefix reuse). Informational only: a
    /// captured decode graph reads the write row and the attended length from device scalars uploaded before every replay
    /// (<c>ForwardDecodeGraph</c>), so a rollback leaves it valid (issue #1594: the old throw on this flag killed the first decode
    /// of every reused turn). Buffer replacement is what invalidates a graph; see <see cref="Generation"/>.
    /// </summary>
    public bool WasRolledBack { get; private set; }

    /// <inheritdoc/>
    /// <remarks>Every layer holds the full history, so any cut within <see cref="CurrentLength"/> leaves the rows below it intact.</remarks>
    public bool CanTruncateTo(int length) => (uint)length <= (uint)_currentLength && (_rows?.CanTruncateTo(length) ?? true);

    /// <summary>
    /// Raises <see cref="MaxLength"/> to <paramref name="maxLength"/> keeping the <see cref="CurrentLength"/> committed rows (issue
    /// #1594, the CUDA side of #1781), so a retained prefix-cache entry serves a longer next turn instead of re-prefilling the whole
    /// conversation. Layer by layer it allocates larger K and V, copies only the live F16 rows device to device and frees the old
    /// pair; the peak extra memory (<see cref="CudaKvGrowth.PeakGrowthBytes"/>: the growth plus one old layer in transit) is admitted
    /// against free VRAM before anything is allocated, so a growth never pushes the card into WDDM's shared-memory spill. A refusal
    /// or an allocation failure returns <see langword="false"/> and leaves the cache valid at its old <see cref="MaxLength"/> (the
    /// caller then misses). Must not run while a forward is in flight on this cache.
    /// </summary>
    /// <param name="maxLength">Positions the cache must hold.</param>
    /// <returns><see langword="true"/> when <see cref="MaxLength"/> is now at least <paramref name="maxLength"/>.</returns>
    public bool TryGrowTo(int maxLength)
    {
        if (maxLength <= _maxSeqLen) return true;
        _context?.MakeCurrent();
        if (_rows is not null) return TryGrowWindowed(maxLength);

        long[] rowBytes = new long[_numLayers]; // planning path, once per growth
        for (int i = 0; i < _numLayers; i++) rowBytes[i] = 2L * Stride(i) * sizeof(ushort); // K + V, FP16
        if (!CudaKvGrowth.Admit(CudaKvGrowth.PeakGrowthBytes(rowBytes, _maxSeqLen, maxLength)))
            return false;

        // The legacy-stream copies below wait for the model's stream (created blocking), so no forward's writes are in flight.
        for (int layer = 0; layer < _numLayers; layer++)
        {
            long strideBytes = (long)Stride(layer) * sizeof(ushort);
            nuint bytes = (nuint)((long)maxLength * strideBytes);
            nuint keep = (nuint)((long)_currentLength * strideBytes);
            nint nk = 0, nv = 0;
            int rc = CudaDriverApi.cuMemAlloc_v2(out nk, bytes);
            if (rc == 0) rc = CudaDriverApi.cuMemAlloc_v2(out nv, bytes);
            if (rc == 0 && keep > 0) rc = CudaDriverApi.cuMemcpyDtoD_v2(nk, _keys[layer], keep);
            if (rc == 0 && keep > 0) rc = CudaDriverApi.cuMemcpyDtoD_v2(nv, _values[layer], keep);
            if (rc != 0)
            {
                if (nk != 0) CudaDriverApi.cuMemFree_v2(nk);
                if (nv != 0) CudaDriverApi.cuMemFree_v2(nv);
                // Layers below `layer` already hold maxLength rows; the rest keep the old size, so the cache stays at the old one.
                if (layer > 0) _generation++;
                Console.Error.WriteLine($"[dotLLM.Cuda] KV growth to {maxLength} positions failed at layer {layer} (CUresult {rc}); keeping {_maxSeqLen}.");
                return false;
            }
            CudaDriverApi.cuMemFree_v2(_keys[layer]);
            CudaDriverApi.cuMemFree_v2(_values[layer]);
            _keys[layer] = nk;
            _values[layer] = nv;
        }
        _maxSeqLen = maxLength;
        _generation++;
        CudaKvGrowth.RecordGrowth();
        return true;
    }

    // Windowed layers keep their ring; only the full layers (window 0) reallocate to the new length.
    private bool TryGrowWindowed(int maxLength)
    {
        for (int layer = 0; layer < _numLayers; layer++)
        {
            if (_rows!.IsWindowed(layer)) continue;
            long strideBytes = (long)Stride(layer) * sizeof(ushort);
            nuint bytes = (nuint)((long)maxLength * strideBytes);
            nuint keep = (nuint)((long)_currentLength * strideBytes);
            long extra = 2L * ((long)maxLength - _maxSeqLen) * strideBytes + 2L * (long)_currentLength * strideBytes;
            if (!CudaKvGrowth.Admit(extra)) return false;
            CudaDriverApi.cuMemAlloc_v2(out nint nk, bytes).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out nint nv, bytes).ThrowOnError();
            if (keep > 0)
            {
                CudaDriverApi.cuMemcpyDtoD_v2(nk, _keys[layer], keep).ThrowOnError();
                CudaDriverApi.cuMemcpyDtoD_v2(nv, _values[layer], keep).ThrowOnError();
            }
            CudaDriverApi.cuMemFree_v2(_keys[layer]);
            CudaDriverApi.cuMemFree_v2(_values[layer]);
            _keys[layer] = nk;
            _values[layer] = nv;
        }
        _maxSeqLen = maxLength;
        _rows!.SetFullCapacity(maxLength);
        _generation++;
        CudaKvGrowth.RecordGrowth();
        return true;
    }

    /// <summary>
    /// Copies rows <c>[0, rows)</c> of every layer from another <see cref="CudaKvCache"/> of the same geometry into this cache, device
    /// to device in F16 (the #1780 protected-entry seed on CUDA, issue #1594), and sets <see cref="CurrentLength"/> to
    /// <paramref name="rows"/>. The source is not modified. False, with this cache unchanged, for another cache type, geometry or
    /// context, too few source rows, or too little room here.
    /// </summary>
    /// <param name="source">The cache whose leading rows to copy.</param>
    /// <param name="rows">Rows to copy.</param>
    /// <returns>Whether the rows were copied.</returns>
    public bool TrySeedPrefixFrom(IKvCache source, int rows)
    {
        if (source is not CudaKvCache src || ReferenceEquals(src, this) || _rows is not null || src._rows is not null) return false;
        if (rows <= 0 || rows > src._currentLength || rows > _maxSeqLen) return false;
        if (src._numLayers != _numLayers || !ReferenceEquals(src._context, _context)) return false;
        for (int i = 0; i < _numLayers; i++)
            if (src.Stride(i) != Stride(i)) return false;

        _context?.MakeCurrent();
        for (int i = 0; i < _numLayers; i++)
        {
            nuint bytes = (nuint)((long)rows * Stride(i) * sizeof(ushort));
            CudaDriverApi.cuMemcpyDtoD_v2(_keys[i], src._keys[i], bytes).ThrowOnError();
            CudaDriverApi.cuMemcpyDtoD_v2(_values[i], src._values[i], bytes).ThrowOnError();
        }
        _currentLength = rows;
        DotLLM.Core.Lora.LoraOwnership.Copy(src, this);   // the seeded rows carry the adapter that wrote them (#2359)
        return true;
    }

    // ── IHostStagedKvCache: device↔host staging for cross-device KV handoff ──
    // DownloadLayer reads this cache's FP16 K/V to host (→FP32); UploadLayer converts FP32 host data back
    // to FP16 and writes it to this cache's device. With a second cache on another device, the
    // StagedKvHandoffTransfer drives the device→host→device handoff dual GPUs require when they lack P2P.

    /// <inheritdoc/>
    public int StagedLayerElementCount(int layerIndex)
    {
        if ((uint)layerIndex >= (uint)_numLayers)
            throw new ArgumentOutOfRangeException(nameof(layerIndex));
        if (_rows is not null) throw new NotSupportedException("Host staging is not supported over compact sliding-window rows (#2414).");
        return _currentLength * Stride(layerIndex);
    }

    /// <inheritdoc/>
    public unsafe void DownloadLayer(int layerIndex, Span<float> keys, Span<float> values)
    {
        if ((uint)layerIndex >= (uint)_numLayers)
            throw new ArgumentOutOfRangeException(nameof(layerIndex));
        if (_rows is not null) throw new NotSupportedException("Host staging is not supported over compact sliding-window rows (#2414).");
        int count = _currentLength * Stride(layerIndex);
        if (count == 0) return;
        if (keys.Length < count || values.Length < count)
            throw new ArgumentException($"keys/values must hold at least currentLength × kvStride = {count} floats.");

        _context?.MakeCurrent(); // bind the source GPU before the device→host copy
        long bytes = (long)count * sizeof(ushort); // FP16 device storage
        ushort[] host = ArrayPool<ushort>.Shared.Rent(count);
        try
        {
            fixed (ushort* hp = host)
            {
                CudaDriverApi.cuMemcpyDtoH_v2((nint)hp, _keys[layerIndex], (nuint)bytes).ThrowOnError();
                TensorPrimitives.ConvertToSingle(MemoryMarshal.Cast<ushort, Half>(host.AsSpan(0, count)), keys); // vectorized; the scalar cast is a managed call (#1119)
                CudaDriverApi.cuMemcpyDtoH_v2((nint)hp, _values[layerIndex], (nuint)bytes).ThrowOnError();
                TensorPrimitives.ConvertToSingle(MemoryMarshal.Cast<ushort, Half>(host.AsSpan(0, count)), values); // vectorized; the scalar cast is a managed call (#1119)
            }
        }
        finally
        {
            ArrayPool<ushort>.Shared.Return(host);
        }
    }

    /// <inheritdoc/>
    public unsafe void UploadLayer(int layerIndex, int length, ReadOnlySpan<float> keys, ReadOnlySpan<float> values)
    {
        if ((uint)layerIndex >= (uint)_numLayers)
            throw new ArgumentOutOfRangeException(nameof(layerIndex));
        if (_rows is not null) throw new NotSupportedException("Host staging is not supported over compact sliding-window rows (#2414).");
        if (length <= 0) return;
        if (length > _maxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(length), $"length {length} exceeds cache MaxLength {_maxSeqLen}.");
        int stride = Stride(layerIndex);
        int count = length * stride;
        if (keys.Length < count || values.Length < count)
            throw new ArgumentException($"keys/values must contain at least length × kvStride = {count} floats.");

        _context?.MakeCurrent(); // bind the destination GPU before the host→device copy
        long bytes = (long)count * sizeof(ushort);
        ushort[] host = ArrayPool<ushort>.Shared.Rent(count);
        try
        {
            fixed (ushort* hp = host)
            {
                for (int i = 0; i < count; i++) host[i] = BitConverter.HalfToUInt16Bits((Half)keys[i]);
                CudaDriverApi.cuMemcpyHtoD_v2(_keys[layerIndex], (nint)hp, (nuint)bytes).ThrowOnError();
                for (int i = 0; i < count; i++) host[i] = BitConverter.HalfToUInt16Bits((Half)values[i]);
                CudaDriverApi.cuMemcpyHtoD_v2(_values[layerIndex], (nint)hp, (nuint)bytes).ThrowOnError();
            }
        }
        finally
        {
            ArrayPool<ushort>.Shared.Return(host);
        }
        if (length > _currentLength) _currentLength = length;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _context?.MakeCurrent();
        for (int i = 0; i < _numLayers; i++)
        {
            if (_keys[i] != 0) { CudaDriverApi.cuMemFree_v2(_keys[i]); _keys[i] = 0; }
            if (_values[i] != 0) { CudaDriverApi.cuMemFree_v2(_values[i]); _values[i] = 0; }
        }
    }
}
