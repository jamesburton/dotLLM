using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Vulkan.Interop;

namespace DotLLM.Vulkan;

/// <summary>Element format of a <see cref="VulkanNemotronHKvCache"/>'s K/V rows.</summary>
public enum VulkanKvStorage
{
    /// <summary>IEEE binary32 (the default; every attention kernel reads it).</summary>
    F32 = 0,

    /// <summary>
    /// IEEE binary16 (two per 32-bit word), written by a convert kernel. Read in place by the Qwen4-Exp QSA gather and, since issue
    /// #1102, by the <c>_kvf16</c> twins of the split-KV, flash (F32 and coopmat) and naive attention kernels, which the dense hybrid
    /// (Bonsai 2) host selects. Any other kernel would misread the bytes: a model must route every layer to one of those.
    /// </summary>
    F16 = 1,

    /// <summary>
    /// Q8_0, 36-byte blocks of 32 elements (<c>[float scale][32 x int8]</c>, 1.125 bytes per element), written by
    /// <c>convert_f32_to_q8_0_kv_range</c> and read in place (dequantised in the load) by the <c>_kvq8</c> twins of the split-KV decode
    /// attention and the coopmat sink flash prefill. Only Flint's sink-attention route creates those twins; opt-in
    /// (<see cref="VulkanKvStorageExtensions.EnvVar"/> = <c>q8_0</c>). Rows must be a multiple of 32 elements.
    /// </summary>
    Q8_0 = 2,

    /// <summary>
    /// Q4_0 (issue #1884), 20-byte blocks of 32 elements (<c>[float scale][16 bytes]</c>, 0.625 bytes per element) in the CPU / CUDA KV
    /// convention (adjacent-pair nibbles, value = (nibble - 8) * scale, scale = amax / 7), written by <c>convert_f32_to_q4_0_kv_range</c> and
    /// read in place by the <c>_kvq4</c> twins. Rows must be a multiple of 32 elements.
    /// </summary>
    Q4_0 = 3,

    /// <summary>Mixed block KV (issue #1884): K in <see cref="Q8_0"/>, V in <see cref="Q4_0"/> (<c>--cache-type-k q8_0 --cache-type-v q4_0</c>).</summary>
    Q8_0K_Q4_0V = 4,

    /// <summary>Mixed block KV (issue #1884): K in <see cref="Q4_0"/>, V in <see cref="Q8_0"/>.</summary>
    Q4_0K_Q8_0V = 5,

    /// <summary>
    /// TurboQuant on both sides (issue #1892): per-head-vector Lloyd-Max codes plus a norm, read in place in code space (the query is
    /// rotated by <c>tq_rotate_q</c> and the output by <c>tq_rotate_o</c>). It has no element size or block size: rows are sized by the
    /// TurboQuant layout, so <see cref="VulkanKvStorageExtensions.ElementBytes"/> and <see cref="VulkanKvStorageExtensions.RowBytes"/>
    /// refuse it rather than guess. Its attention twins are the <c>_kvtq</c> shaders.
    /// </summary>
    Tq = 6,
}

/// <summary>Per-format facts the attention kernels and the KV cache share (issue #1102).</summary>
public static class VulkanKvStorageExtensions
{
    /// <summary>Bytes per cached element: 4 for <see cref="VulkanKvStorage.F32"/>, 2 for <see cref="VulkanKvStorage.F16"/>.</summary>
    /// <param name="storage">The storage format.</param>
    /// <returns>Bytes per element.</returns>
    public static int ElementBytes(this VulkanKvStorage storage) => storage switch
    {
        VulkanKvStorage.F32 => 4,
        VulkanKvStorage.F16 => 2,
        _ => throw new ArgumentOutOfRangeException(nameof(storage)),
    };

    /// <summary>The per-side format pair this storage denotes (the combinations are expressed as a pair, #1892).</summary>
    /// <param name="storage">The storage format.</param>
    /// <returns>The K and V side formats.</returns>
    public static DotLLM.Core.Attention.KvFormatPair ToFormatPair(this VulkanKvStorage storage) => storage switch
    {
        VulkanKvStorage.F32 => DotLLM.Core.Attention.KvFormatPair.Both(DotLLM.Core.Attention.KvSideFormat.F32),
        VulkanKvStorage.F16 => DotLLM.Core.Attention.KvFormatPair.Both(DotLLM.Core.Attention.KvSideFormat.F16),
        VulkanKvStorage.Q8_0 => DotLLM.Core.Attention.KvFormatPair.Both(DotLLM.Core.Attention.KvSideFormat.Q8_0),
        VulkanKvStorage.Q4_0 => DotLLM.Core.Attention.KvFormatPair.Both(DotLLM.Core.Attention.KvSideFormat.Q4_0),
        VulkanKvStorage.Q8_0K_Q4_0V => new(DotLLM.Core.Attention.KvSideFormat.Q8_0, DotLLM.Core.Attention.KvSideFormat.Q4_0),
        VulkanKvStorage.Q4_0K_Q8_0V => new(DotLLM.Core.Attention.KvSideFormat.Q4_0, DotLLM.Core.Attention.KvSideFormat.Q8_0),
        VulkanKvStorage.Tq => DotLLM.Core.Attention.KvFormatPair.Both(DotLLM.Core.Attention.KvSideFormat.Tq),
        _ => throw new ArgumentOutOfRangeException(nameof(storage)),
    };

    /// <summary>The storage a format pair maps onto, or throws when no Vulkan storage holds that combination.</summary>
    /// <param name="pair">The K and V side formats.</param>
    /// <returns>The matching storage.</returns>
    /// <exception cref="NotSupportedException">The combination has no Vulkan storage (mixed TurboQuant is step 6).</exception>
    public static VulkanKvStorage FromFormatPair(DotLLM.Core.Attention.KvFormatPair pair)
    {
        foreach (VulkanKvStorage st in Enum.GetValues<VulkanKvStorage>())
            if (st.ToFormatPair() == pair) return st;
        throw new NotSupportedException($"No Vulkan KV storage holds K={pair.K}, V={pair.V}.");
    }

    /// <summary>Elements per Q8_0 KV block.</summary>
    public const int Q8BlockElements = 32;

    /// <summary>Bytes per Q8_0 KV block: a 4-byte F32 scale plus 32 int8 (see <c>kv_load.glsl</c>).</summary>
    public const int Q8BlockBytes = 36;

    /// <summary>Bytes per Q4_0 KV block: a 4-byte F32 scale plus 16 bytes of adjacent-pair nibbles (see <c>kv_load.glsl</c>, #1884).</summary>
    public const int Q4BlockBytes = 20;

    /// <summary>True for the 32-element block formats (Q8_0, Q4_0): rows are sized by <see cref="RowBytes"/>, there is no element size.</summary>
    /// <param name="storage">The storage format.</param>
    /// <returns>Whether the format is block-quantised.</returns>
    public static bool IsBlockQuantized(this VulkanKvStorage storage)
        => storage is VulkanKvStorage.Q8_0 or VulkanKvStorage.Q4_0 or VulkanKvStorage.Q8_0K_Q4_0V or VulkanKvStorage.Q4_0K_Q8_0V;

    /// <summary>True when K and V are stored in different formats (#1884): sizes and copies must go per side.</summary>
    /// <param name="storage">The storage format.</param>
    /// <returns>Whether the format is mixed.</returns>
    public static bool IsMixed(this VulkanKvStorage storage) => storage is VulkanKvStorage.Q8_0K_Q4_0V or VulkanKvStorage.Q4_0K_Q8_0V;

    /// <summary>The format the K side is stored in (the storage itself unless it is mixed).</summary>
    /// <param name="storage">The storage format.</param>
    /// <returns>The K format.</returns>
    public static VulkanKvStorage KeyFormat(this VulkanKvStorage storage) => storage switch
    {
        VulkanKvStorage.Q8_0K_Q4_0V => VulkanKvStorage.Q8_0,
        VulkanKvStorage.Q4_0K_Q8_0V => VulkanKvStorage.Q4_0,
        _ => storage,
    };

    /// <summary>The format the V side is stored in (the storage itself unless it is mixed).</summary>
    /// <param name="storage">The storage format.</param>
    /// <returns>The V format.</returns>
    public static VulkanKvStorage ValueFormat(this VulkanKvStorage storage) => storage switch
    {
        VulkanKvStorage.Q8_0K_Q4_0V => VulkanKvStorage.Q4_0,
        VulkanKvStorage.Q4_0K_Q8_0V => VulkanKvStorage.Q8_0,
        _ => storage,
    };

    /// <summary>Bytes of one cached K row of <paramref name="stride"/> elements.</summary>
    /// <param name="storage">The storage format.</param>
    /// <param name="stride">Elements per row.</param>
    /// <returns>Row bytes.</returns>
    public static long KeyRowBytes(this VulkanKvStorage storage, long stride) => storage.KeyFormat().RowBytes(stride);

    /// <summary>Bytes of one cached V row of <paramref name="stride"/> elements.</summary>
    /// <param name="storage">The storage format.</param>
    /// <param name="stride">Elements per row.</param>
    /// <returns>Row bytes.</returns>
    public static long ValueRowBytes(this VulkanKvStorage storage, long stride) => storage.ValueFormat().RowBytes(stride);

    /// <summary>Bytes of one cached row of <paramref name="stride"/> elements in this format (Q8_0 needs a multiple of 32).</summary>
    /// <param name="storage">The storage format.</param>
    /// <param name="stride">Elements per row.</param>
    /// <returns>Row bytes.</returns>
    public static long RowBytes(this VulkanKvStorage storage, long stride) => storage.IsMixed()
        ? throw new ArgumentException($"{storage} stores K and V in different formats; use KeyRowBytes / ValueRowBytes.", nameof(storage))
        : storage.IsBlockQuantized()
        ? (stride % Q8BlockElements == 0
            ? stride / Q8BlockElements * (storage == VulkanKvStorage.Q8_0 ? Q8BlockBytes : Q4BlockBytes)
            : throw new ArgumentException($"A {storage} KV row must be a multiple of {Q8BlockElements} elements; got {stride}.", nameof(stride)))
        : stride * storage.ElementBytes();

    /// <summary>
    /// The SPIR-V name of the attention shader <paramref name="f32ShaderName"/> (no extension) compiled for this KV format: the name
    /// itself for F32, <c>{name}_kvf16</c> for F16 (the wrapper that includes the same body with <c>KV_F16</c> defined).
    /// </summary>
    /// <param name="storage">The storage format.</param>
    /// <param name="f32ShaderName">The F32 shader's base name, e.g. <c>attention_f32_splitkv</c>.</param>
    /// <returns>The base name of the matching shader.</returns>
    public static string ShaderName(this VulkanKvStorage storage, string f32ShaderName) => storage switch
    {
        VulkanKvStorage.F32 => f32ShaderName,
        VulkanKvStorage.F16 => f32ShaderName + "_kvf16",
        VulkanKvStorage.Q8_0 => f32ShaderName + "_kvq8",
        VulkanKvStorage.Q4_0 => f32ShaderName + "_kvq4",
        VulkanKvStorage.Q8_0K_Q4_0V => f32ShaderName + "_kvq8q4",
        VulkanKvStorage.Q4_0K_Q8_0V => f32ShaderName + "_kvq4q8",
        VulkanKvStorage.Tq => f32ShaderName + "_kvtq",   // #1892: the body with kv_load.glsl's KV_TQ loader
        _ => throw new ArgumentOutOfRangeException(nameof(storage)),
    };

    /// <summary>
    /// Resolves the <c>--cache-type-k/-v</c> (<c>--kv-quant-k/-v</c>) values for a Vulkan host whose cache has one format for K and V
    /// (issue #1102). A null or empty side is unspecified and follows the other side. Both unspecified falls back to
    /// <see cref="EnvVar"/> and then to F16, the default (#1107: no F32 KV on hot paths; F32 is the explicit A/B baseline only).
    /// </summary>
    /// <param name="key">The key-side value as given, or null.</param>
    /// <param name="value">The value-side value as given, or null.</param>
    /// <param name="allowQ8">Accept <c>q8_0</c> (Flint's opt-in Q8_0 KV; every other host refuses it).</param>
    /// <returns>The storage both sides resolve to.</returns>
    /// <exception cref="NotSupportedException">A value is not f32 / f16, or the two sides disagree.</exception>
    public static VulkanKvStorage ParseOptions(string? key, string? value, bool allowQ8 = false)
    {
        VulkanKvStorage? k = ParseOne(key, allowQ8), v = ParseOne(value, allowQ8);
        if (k is not null && v is not null && k != v)
            throw new NotSupportedException(
                $"The Vulkan KV cache stores K and V in one format; got K {key} and V {value}. Pass the same value for both.");
        return k ?? v ?? ParseOne(Environment.GetEnvironmentVariable(EnvVar), allowQ8) ?? VulkanKvStorage.F16;
    }

    /// <summary>
    /// Environment fallback for the Vulkan KV storage when no flag is given (<c>f16</c>, or <c>f32</c> for an explicit A/B baseline,
    /// e.g. on the server, whose option default cannot say "f32" on purpose).
    /// </summary>
    public const string EnvVar = "DOTLLM_VK_KV";

    private static VulkanKvStorage? ParseOne(string? raw, bool allowQ8)
    {
        string? s = raw?.Trim().ToLowerInvariant();
        return s switch
        {
            null or "" => null,
            "f32" or "fp32" => VulkanKvStorage.F32,
            "f16" or "fp16" => VulkanKvStorage.F16,
            "q8_0" or "q8" when allowQ8 => VulkanKvStorage.Q8_0,
            "q4_0" or "q4" when allowQ8 => VulkanKvStorage.Q4_0,   // #1884: hosts with in-place block KV (allowQ8 = block formats)
            _ => throw new NotSupportedException(
                $"KV storage '{raw}' is not available on Vulkan for this model; use f16 (half the KV of the f32 default)."),
        };
    }
}

/// <summary>
/// Sparse KV cache for the Vulkan NemotronH path. Mirrors
/// <see cref="VulkanKvCache"/> but only allocates per-layer K/V buffers for layers whose
/// <c>HybridLayerKind</c> is <c>Attention</c> — SSM and FFN layers don't need a KV cache.
/// </summary>
/// <remarks>
/// The internal physical layout is a dense array indexed by KV-slot in
/// <c>[0, attentionLayerCount)</c>. <c>kvSlotForLayer[absoluteLayerIndex]</c> maps
/// model-level layer indices into slot indices; a value of <c>-1</c> indicates a
/// non-attention layer and the cache rejects requests against that index.
/// </remarks>
public sealed class VulkanNemotronHKvCache : IKvCache, IKvLengthRollback
{
    private readonly VulkanDevice _device;
    private readonly VulkanDevice.Buffer[] _keys;
    private readonly VulkanDevice.Buffer[] _values;
    private readonly int[] _kvSlotForLayer;
    private readonly int _attentionLayerCount;
    private readonly int _numKvHeads;
    private readonly int _headDim;
    private readonly int _growthLimit;
    private int _maxSeqLen;
    private readonly int _kvStride;
    private readonly VulkanKvStorage _storage;
    private readonly int _elemBytes;
    private readonly long _rowBytes;   // bytes of one cached position's K (or V) row of one layer
    private readonly bool _lazy;

    // TurboQuant storage (#2299): _keys / _values hold the packed codes (+ one guard word at the end of each layer buffer), these hold the norms and the codec
    // constants. Codes and norms are position-indexed and every head vector is self-contained, so a rollback is a length change like every other format.
    private readonly TurboQuantLayout? _tq;
    private readonly VulkanTqConstants? _tqConst;
    private readonly VulkanDevice.Buffer[]? _keyNorms;
    private readonly VulkanDevice.Buffer[]? _valueNorms;
    private readonly VulkanDevice.Buffer? _tqCentroids, _tqSignsK, _tqSignsV;
    private readonly long _normRowBytes;   // TurboQuant: norm bytes of one position (numKvHeads x NormBytes); 0 otherwise
    private int _allocLength;
    private int _currentLength;
    private bool _disposed;

    /// <summary>Smallest step a lazy cache grows by (positions); growth is otherwise 25% of what is held, rounded up to this.</summary>
    internal static int LazyGrowthQuantum { get; set; } = 1024;

    /// <summary>
    /// Growth headroom for a forward of <paramref name="rows"/> rows (issues #1741, #1770): one <see cref="LazyGrowthQuantum"/> for a multi-row
    /// forward, none for a single row. A prefill whose end lands exactly on the allocation edge would otherwise make the first decode token
    /// re-create and copy every layer's K/V and drop every descriptor cache. A forward that already leaves that much slack grows nothing.
    /// </summary>
    /// <param name="rows">Rows the forward writes.</param>
    /// <returns>Positions of headroom to pass to <see cref="EnsureCapacity"/> / <see cref="PrepareForForward"/>.</returns>
    internal static int ForwardGrowthHeadroom(int rows) => rows > 1 ? LazyGrowthQuantum : 0;

    private static long s_bufferEpoch;

    /// <summary>
    /// Bumped whenever any cache of this type frees device buffers (a growth re-creating them, or a dispose). Vulkan recycles a
    /// freed buffer handle into later allocations, so a kernel's handle-keyed descriptor cache can then bind a set that names the
    /// freed buffer and silently read zeros. A model that records against these caches drops its descriptor caches when the epoch
    /// it last saw has moved (issue #1100).
    /// </summary>
    internal static long BufferEpoch => Interlocked.Read(ref s_bufferEpoch);

    /// <summary>Element format of the K/V rows.</summary>
    public VulkanKvStorage Storage => _storage;

    /// <summary>Bytes per cached element (4 for F32, 2 for F16; 0 for the Q8_0 block format, whose rows are sized by blocks).</summary>
    public int ElementBytes => _elemBytes;

    /// <summary>Positions the device buffers can hold right now (equals <see cref="MaxLength"/> unless the cache is lazy).</summary>
    public int AllocatedLength => _allocLength;

    /// <summary>Device bytes currently held by the K/V buffers (TurboQuant: codes, guard words and norms).</summary>
    public long AllocatedBytes => 2L * _attentionLayerCount * (_allocLength * (_rowBytes + _normRowBytes) + (_tq is null ? 0 : GuardBytes));

    /// <summary>Device bytes per cached position across all layers (K and V; TurboQuant: codes plus norms, the guard word is a fixed per-layer cost).</summary>
    public long BytesPerPosition => 2L * _attentionLayerCount * (_rowBytes + _normRowBytes);

    private const int GuardBytes = 4;

    /// <summary>The TurboQuant layout of a <see cref="VulkanKvStorage.Tq"/> cache; null for every other storage.</summary>
    public TurboQuantLayout? TurboQuantLayout => _tq;

    /// <summary>The codec constants of a TurboQuant cache (null otherwise).</summary>
    internal VulkanTqConstants? TqConstants => _tqConst;

    /// <summary>The norm and centroid buffers a <c>_kvtq</c> attention twin binds for the (absolute) layer.</summary>
    internal Kernels.TqKvOperands TqOperands(int absoluteLayerIndex)
    {
        RequireTq();
        int slot = RequireSlot(absoluteLayerIndex);
        return new(_keyNorms![slot], _valueNorms![slot], _tqCentroids!);
    }

    /// <summary>K rotation signs (the query is rotated with these, <c>tq_rotate_q</c>).</summary>
    internal VulkanDevice.Buffer TqSignsK { get { RequireTq(); return _tqSignsK!; } }

    /// <summary>V rotation signs (the output is rotated back with these, <c>tq_rotate_o</c>).</summary>
    internal VulkanDevice.Buffer TqSignsV { get { RequireTq(); return _tqSignsV!; } }

    private void RequireTq()
    {
        if (_tq is null) throw new InvalidOperationException($"This KV cache stores {_storage}, not TurboQuant.");
    }

    /// <summary>Test hook: the stored code words of an attention layer side (<c>CodeUintsPerVec</c> per head vector, then the guard word).</summary>
    internal void DownloadTqCodes(int absoluteLayerIndex, bool values, Span<uint> destination)
    {
        RequireTq();
        var tmp = new float[destination.Length];
        _device.Download((values ? _values : _keys)[RequireSlot(absoluteLayerIndex)], tmp);
        System.Runtime.InteropServices.MemoryMarshal.Cast<float, uint>(tmp.AsSpan()).CopyTo(destination);
    }

    /// <summary>Test hook: the stored norm bytes of an attention layer side, in the layout's norm format.</summary>
    internal void DownloadTqNormBytes(int absoluteLayerIndex, bool values, Span<byte> destination)
    {
        RequireTq();
        var tmp = new float[(destination.Length + 3) / 4];
        _device.Download((values ? _valueNorms! : _keyNorms!)[RequireSlot(absoluteLayerIndex)], tmp.AsSpan());
        System.Runtime.InteropServices.MemoryMarshal.AsBytes(tmp.AsSpan())[..destination.Length].CopyTo(destination);
    }

    /// <inheritdoc/>
    public int CurrentLength => _currentLength;

    /// <inheritdoc/>
    public int MaxLength => _maxSeqLen;

    /// <summary>Number of attention layers (KV slots).</summary>
    public int AttentionLayerCount => _attentionLayerCount;

    /// <summary>
    /// Creates the per-attention-layer K/V buffers. <paramref name="kvSlotForLayer"/> is the
    /// physical-layer-index -> slot mapping (<c>-1</c> for non-attention layers); the
    /// <c>attentionLayerCount</c> is derived as the maximum slot + 1.
    /// </summary>
    /// <remarks>
    /// <c>storage</c>: element format; <see cref="VulkanKvStorage.F16"/> halves the footprint but needs the QSA hook (see the enum).
    /// <c>lazy</c>: allocate nothing up front and grow with <see cref="EnsureCapacity"/> (the caller must call it, before recording, for every
    /// forward and then drop every descriptor cache that may name the old buffers); <see cref="MaxLength"/> stays the logical limit.
    /// <c>growthLimit</c>: the largest <see cref="MaxLength"/> <see cref="TryGrowTo"/> may raise the cache to (the model's context window);
    /// at most <c>maxSeqLen</c>, the default, means the cache never grows.
    /// </remarks>
    public VulkanNemotronHKvCache(VulkanDevice device, int[] kvSlotForLayer, int attentionLayerCount,
        int numKvHeads, int headDim, int maxSeqLen, VulkanKvStorage storage = VulkanKvStorage.F32, bool lazy = false,
        int growthLimit = 0)
        : this(device, kvSlotForLayer, attentionLayerCount, numKvHeads, headDim, maxSeqLen, storage, lazy, growthLimit, tqConst: null)
    {
    }

    /// <summary>
    /// Creates an in-place TurboQuant cache (#2299): per attention layer the packed codes (plus one guard word) and the norms of K and V in
    /// <paramref name="tq"/>'s layout, and the codec's centroids and sign vectors (K and V seeds differ). Rows are written by
    /// <see cref="Kernels.TurboQuantEncodeF32Kernel"/> and read in place, in code space, by the <c>_kvtq</c> attention twins; the same lazy growth,
    /// snapshot and rollback rules as the other formats apply. Bytes per position and layer: <c>2 x numKvHeads x (4 x CodeUintsPerVec + NormBytes)</c>.
    /// </summary>
    internal VulkanNemotronHKvCache(VulkanDevice device, int[] kvSlotForLayer, int attentionLayerCount,
        int numKvHeads, int headDim, int maxSeqLen, VulkanTqConstants tq, bool lazy = false, int growthLimit = 0)
        : this(device, kvSlotForLayer, attentionLayerCount, numKvHeads, headDim, maxSeqLen, VulkanKvStorage.Tq, lazy, growthLimit, tq)
    {
    }

    private VulkanNemotronHKvCache(VulkanDevice device, int[] kvSlotForLayer, int attentionLayerCount,
        int numKvHeads, int headDim, int maxSeqLen, VulkanKvStorage storage, bool lazy, int growthLimit, VulkanTqConstants? tqConst)
    {
        ArgumentNullException.ThrowIfNull(device);
        ArgumentNullException.ThrowIfNull(kvSlotForLayer);
        if (attentionLayerCount < 0) throw new ArgumentOutOfRangeException(nameof(attentionLayerCount));
        if (numKvHeads <= 0) throw new ArgumentOutOfRangeException(nameof(numKvHeads));
        if (headDim <= 0) throw new ArgumentOutOfRangeException(nameof(headDim));
        if (maxSeqLen <= 0) throw new ArgumentOutOfRangeException(nameof(maxSeqLen));

        _device = device;
        _kvSlotForLayer = kvSlotForLayer;
        _attentionLayerCount = attentionLayerCount;
        _numKvHeads = numKvHeads;
        _headDim = headDim;
        _maxSeqLen = maxSeqLen;
        _growthLimit = Math.Max(maxSeqLen, growthLimit);
        _kvStride = numKvHeads * headDim;
        _storage = storage;
        if (storage == VulkanKvStorage.Tq)
        {
            if (tqConst is null) throw new ArgumentException("A TurboQuant KV cache needs its codec constants.", nameof(tqConst));
            var l = tqConst.Layout;
            if (l.HeadDim != headDim || l.NumKvHeads != numKvHeads) throw new ArgumentException("TurboQuant layout geometry mismatch.", nameof(tqConst));
            Kernels.TqKvTwin.Require(VulkanKvStorage.Tq, l);
            // Two F16 / BF16 norms share a word and the encode owns one half per workgroup: with an odd head count a position would share a word with its
            // neighbour, so a rewritten (rolled-back) position and a kept one could race. The qwen4exp geometry (2 KV heads) never does; refuse the rest.
            if (l.NormBytes < 4 && (numKvHeads & 1) != 0)
                throw new NotSupportedException("A TurboQuant KV cache with 2-byte norms needs an even KV head count (a position's norms must fill whole words).");
            _tq = l; _tqConst = tqConst;
            _elemBytes = 0;
            _rowBytes = (long)numKvHeads * l.CodeUintsPerVec * sizeof(uint);
            _normRowBytes = (long)numKvHeads * l.NormBytes;
        }
        else
        {
            if (storage is not (VulkanKvStorage.F32 or VulkanKvStorage.F16 or VulkanKvStorage.Q8_0))
                throw new ArgumentException($"The hybrid KV cache stores F32, F16 or Q8_0 rows, not {storage}.", nameof(storage));
            _elemBytes = storage == VulkanKvStorage.Q8_0 ? 0 : storage.ElementBytes();
            _rowBytes = storage.RowBytes(_kvStride);   // Q8_0: throws unless the row is a multiple of 32 elements
        }
        _lazy = lazy;
        if (storage == VulkanKvStorage.F16 && (_kvStride & 1) != 0)
            throw new ArgumentException("An F16 KV cache needs an even row width.", nameof(numKvHeads));

        _keys = new VulkanDevice.Buffer[attentionLayerCount];
        _values = new VulkanDevice.Buffer[attentionLayerCount];
        if (_tq is not null)
        {
            _keyNorms = new VulkanDevice.Buffer[attentionLayerCount];
            _valueNorms = new VulkanDevice.Buffer[attentionLayerCount];
            try
            {
                _tqCentroids = device.Allocate((long)tqConst!.Centroids.Length * sizeof(float));
                _tqSignsK = device.Allocate((long)headDim * sizeof(float));
                _tqSignsV = device.Allocate((long)headDim * sizeof(float));
                device.Upload(tqConst.Centroids, _tqCentroids);
                device.Upload(tqConst.SignsK, _tqSignsK);
                device.Upload(tqConst.SignsV, _tqSignsV);
            }
            catch { DisposeTqConstants(); throw; }
        }

        if (attentionLayerCount == 0) { _allocLength = maxSeqLen; return; }
        if (lazy) return;

        try
        {
            for (int i = 0; i < attentionLayerCount; i++) AllocateLayer(i, maxSeqLen);
        }
        catch { Dispose(); throw; }
        _allocLength = maxSeqLen;
    }

    private void DisposeTqConstants() { _tqCentroids?.Dispose(); _tqSignsK?.Dispose(); _tqSignsV?.Dispose(); }

    /// <summary>Allocates one layer's K and V (and TurboQuant norm) buffers for <paramref name="positions"/>; TurboQuant guard words are zeroed.</summary>
    private void AllocateLayer(int i, int positions)
    {
        var (k, v, kn, vn) = NewLayerBuffers(positions);
        _keys[i] = k; _values[i] = v;
        if (_tq is not null) { _keyNorms![i] = kn!; _valueNorms![i] = vn!; }
    }

    private (VulkanDevice.Buffer K, VulkanDevice.Buffer V, VulkanDevice.Buffer? KN, VulkanDevice.Buffer? VN) NewLayerBuffers(int positions)
    {
        var made = new List<VulkanDevice.Buffer>(4);
        try
        {
            long codeBytes = (long)positions * _rowBytes + (_tq is null ? 0 : GuardBytes);
            var k = _device.AllocateDeviceLocal(codeBytes); made.Add(k);
            var v = _device.AllocateDeviceLocal(codeBytes); made.Add(v);
            if (_tq is null) return (k, v, null, null);
            long normBytes = Kernels.TqKvTwin.NormBufferBytes((long)positions * _numKvHeads, _tq.Value.Norm);
            var kn = _device.AllocateDeviceLocal(normBytes); made.Add(kn);
            var vn = _device.AllocateDeviceLocal(normBytes); made.Add(vn);
            // The shader's tqCode / tqGroup4 / kvTqK8 ALWAYS read word w+1, so the last vector of a layer reads the guard word (its value is masked out of the
            // code, but a read of an uninitialised word is not a contract). Zero ONLY the guard: every code word below it is written by the encode before any
            // read, and the lazy-vs-eager growth test (new buffers poisoned with NaN patterns) proves nothing else is read unwritten. One submit for K and V.
            _device.FillBufferRangesSynchronous([k, v], (ulong)positions * (ulong)_rowBytes, GuardBytes, 0u);
            return (k, v, kn, vn);
        }
        catch { foreach (var b in made) b.Dispose(); throw; }
    }

    /// <summary>
    /// Lazy caches only: makes the device buffers hold at least <paramref name="positions"/> positions, preserving the first
    /// <see cref="CurrentLength"/> rows. Returns true when buffers were re-created - the caller MUST then drop every descriptor cache that may
    /// name the old handles (freed handles are recycled into the new buffers; a stale cached set silently reads zeros). Call BEFORE recording.
    /// Growth is 25% (at least <see cref="LazyGrowthQuantum"/>) so the transient cost is one layer's K and V, copied layer by layer.
    /// </summary>
    /// <param name="positions">Positions the forward needs.</param>
    /// <param name="headroom">
    /// Positions of slack to leave beyond <paramref name="positions"/>, clamped to the cache limit: the buffers grow whenever fewer than
    /// <c>positions + headroom</c> are allocated. A multi-row prefill passes one growth quantum so the first decode token after it does not land
    /// exactly on the allocation edge and pay a full copy-and-reallocate of the whole prompt's KV plus a descriptor-cache rebuild (issue #1741).
    /// The slack is checked even when <paramref name="positions"/> already fit: a prefill run as row slices can end inside the buffer
    /// but closer to the edge than one quantum, leaving the edge to the decode token (issue #1770).
    /// </param>
    internal bool EnsureCapacity(int positions, int headroom = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (positions > _maxSeqLen) throw new ArgumentOutOfRangeException(nameof(positions), $"{positions} exceeds the cache limit {_maxSeqLen}.");
        int needed = (int)Math.Min(_maxSeqLen, (long)positions + Math.Max(0, headroom));
        if (needed <= _allocLength) return false;
        int target = Math.Max(needed, _allocLength + Math.Max(LazyGrowthQuantum, _allocLength / 4));
        target = (int)Math.Min(_maxSeqLen, ((long)target + LazyGrowthQuantum - 1) / LazyGrowthQuantum * LazyGrowthQuantum);
        long epoch = BufferEpoch;
        try { GrowTo(target); }
        catch (VulkanException e) when (needed > positions && IsOutOfMemory(e))
        {
            // The headroom is best-effort (issue #1770): never refuse a forward the cache could hold without it. A partial growth left every
            // layer at least _allocLength long and bumped the epoch for each buffer it freed.
            if (positions > _allocLength) EnsureCapacity(positions);
            return BufferEpoch != epoch;
        }
        return true;
    }

    /// <summary>True for <c>VK_ERROR_OUT_OF_DEVICE_MEMORY</c> / <c>VK_ERROR_OUT_OF_HOST_MEMORY</c>.</summary>
    /// <param name="e">The failure.</param>
    /// <returns>Whether it is an out-of-memory error.</returns>
    internal static bool IsOutOfMemory(VulkanException e) => e.ErrorCode is VulkanOutOfDeviceMemory or VulkanOutOfHostMemory;

    /// <summary>
    /// Raises <see cref="MaxLength"/> to <paramref name="maxLength"/>, up to the growth limit the cache was created with (issue #1100), so a
    /// recurrent-prefix hit keeps its rows instead of re-prefilling. A lazy cache only raises the limit: the forward grows its buffers before
    /// recording. An eager cache re-creates its buffers now, copying the live rows layer by layer; the caller's descriptor caches then go stale
    /// (see <see cref="BufferEpoch"/>). Returns <see langword="false"/> above the limit or when the device cannot hold the larger buffers,
    /// leaving the cache as it was.
    /// </summary>
    /// <param name="maxLength">Positions the cache must hold.</param>
    /// <returns><see langword="true"/> when <see cref="MaxLength"/> is now at least <paramref name="maxLength"/>.</returns>
    public bool TryGrowTo(int maxLength)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (maxLength <= _maxSeqLen) return true;
        if (maxLength > _growthLimit) return false;
        if (!_lazy && _attentionLayerCount > 0)
        {
            if (!AdmitEagerGrowth(maxLength)) return false;
            try { GrowTo(maxLength); }
            catch (VulkanException e) when (e.ErrorCode is VulkanOutOfDeviceMemory or VulkanOutOfHostMemory)
            {
                return false;
            }
        }
        else if (_attentionLayerCount == 0)
        {
            _allocLength = maxLength;
        }

        _maxSeqLen = maxLength;
        return true;
    }

    /// <summary>
    /// Admission for an eager growth (issue #1919): the new K/V buffers must fit in the device's free resident capacity (capacity minus
    /// this process's live bytes minus other processes' GPU memory) beside the reserve, BEFORE any buffer is allocated, so a refused growth
    /// leaves the cache untouched. The refusal is printed with its numbers (never silent). Where the free figure cannot be read the
    /// allocation attempt (and its out-of-memory catch) is the admission.
    /// </summary>
    private bool AdmitEagerGrowth(int newLength)
    {
        long perLayerNew = 2L * newLength * (_rowBytes + _normRowBytes);
        // Net growth once every layer is swapped, plus one layer's new buffers alive while its old ones are still held.
        long required = 2L * _attentionLayerCount * (newLength - _allocLength) * (_rowBytes + _normRowBytes) + perLayerNew;
        long capacity = _device.ResidentCapacityBytes();
        long other = 0;
        try { other = _device.ReadOtherProcessPressure()?.OtherBytes ?? 0; } catch (Exception) { /* diagnostics only */ }
        long free = capacity - _device.ResidentLiveBytes() - other;
        long reserve = Core.Configuration.DeviceMemoryBudget.ResolveReserveBytes(
            Environment.GetEnvironmentVariable(Core.Configuration.DeviceMemoryBudget.ReserveEnvVar));
        if (Core.Configuration.DeviceMemoryBudget.Fits(free, required, reserve)) return true;
        Console.Error.WriteLine("[dotllm] ERROR: " + Core.Configuration.DeviceMemoryBudget.DescribeRefusal(
            $"the KV cache grown to {newLength} positions", required, free, reserve));
        return false;
    }

    /// <summary>
    /// Call before recording a forward (issue #1100): grows a lazy <paramref name="kvCache"/> to hold <paramref name="positionsEnd"/>
    /// positions, mapping a device allocation failure to <see cref="Core.Configuration.DeviceMemoryAdmissionException"/>. Returns
    /// <see langword="true"/> when any cache of this type freed device buffers since <paramref name="seenEpoch"/> (this growth, another
    /// cache's, a restore or a dispose); the caller must then drop its kernels' descriptor caches, because a recycled handle would bind a
    /// set naming the freed buffer.
    /// </summary>
    /// <param name="kvCache">The forward's cache; anything but a <see cref="VulkanNemotronHKvCache"/> is only checked for the epoch.</param>
    /// <param name="positionsEnd">One past the largest position the forward writes.</param>
    /// <param name="seenEpoch">The caller's last seen <see cref="BufferEpoch"/>; updated.</param>
    /// <param name="growthHeadroom">Positions of slack to keep allocated beyond <paramref name="positionsEnd"/> (see <see cref="EnsureCapacity"/>).</param>
    /// <returns><see langword="true"/> when descriptor caches must be dropped.</returns>
    internal static bool PrepareForForward(IKvCache? kvCache, int positionsEnd, ref long seenEpoch, int growthHeadroom = 0)
    {
        if (kvCache is VulkanNemotronHKvCache vk)
        {
            try { vk.EnsureCapacity(positionsEnd, growthHeadroom); }
            catch (VulkanException e) when (e.ErrorCode is VulkanOutOfDeviceMemory or VulkanOutOfHostMemory)
            {
                throw new Core.Configuration.DeviceMemoryAdmissionException(
                    $"Out of device memory growing the KV cache to {positionsEnd} positions " +
                    $"({vk.BytesPerPosition * (long)positionsEnd / (1024 * 1024)} MiB). Shorten the conversation or lower --ctx-size. " +
                    $"({e.Message})");
            }
        }

        long epoch = BufferEpoch;
        if (epoch == seenEpoch) return false;
        seenEpoch = epoch;
        return true;
    }

    /// <summary>Largest value in <paramref name="positions"/> plus one: the KV length a forward over them needs.</summary>
    /// <param name="positions">The forward's positions (non-empty; need not be ascending).</param>
    /// <returns>One past the largest position.</returns>
    internal static int PositionsEnd(ReadOnlySpan<int> positions)
    {
        int max = positions[0];
        for (int i = 1; i < positions.Length; i++) if (positions[i] > max) max = positions[i];
        return max + 1;
    }

    /// <summary><c>VK_ERROR_OUT_OF_DEVICE_MEMORY</c>.</summary>
    internal const int VulkanOutOfDeviceMemory = -2;

    /// <summary><c>VK_ERROR_OUT_OF_HOST_MEMORY</c>.</summary>
    internal const int VulkanOutOfHostMemory = -1;

    private void GrowTo(int newLength)
    {
        ulong keep = (ulong)_currentLength * (ulong)_rowBytes;
        ulong keepNorm = (ulong)_currentLength * (ulong)_normRowBytes;   // TurboQuant: whole words (even KV head count, checked at construction)
        for (int i = 0; i < _attentionLayerCount; i++)
        {
            var (nk, nv, nkn, nvn) = NewLayerBuffers(newLength);   // the TurboQuant guard word is zeroed at the NEW end, never copied from the old one
            if (keep > 0 && _keys[i] is not null)
            {
                using var ctx = _device.CreateSubmitContext();
                ctx.Begin();
                nint cmdBuf = ctx.CommandBuffer;
                Kernels.KernelSupport.ComputeToTransferBarrier(cmdBuf);
                var region = new VkBufferCopy { srcOffset = 0, dstOffset = 0, size = keep };
                VulkanApi.vkCmdCopyBuffer(cmdBuf, _keys[i].Handle, nk.Handle, 1, region);
                VulkanApi.vkCmdCopyBuffer(cmdBuf, _values[i].Handle, nv.Handle, 1, region);
                if (_tq is not null && keepNorm > 0)
                {
                    var nregion = new VkBufferCopy { srcOffset = 0, dstOffset = 0, size = keepNorm };
                    VulkanApi.vkCmdCopyBuffer(cmdBuf, _keyNorms![i].Handle, nkn!.Handle, 1, nregion);
                    VulkanApi.vkCmdCopyBuffer(cmdBuf, _valueNorms![i].Handle, nvn!.Handle, 1, nregion);
                }
                Kernels.KernelSupport.TransferToComputeBarrier(cmdBuf);
                ctx.SubmitAndWait();
            }
            _keys[i]?.Dispose();
            _values[i]?.Dispose();
            _keys[i] = nk;
            _values[i] = nv;
            if (_tq is not null)
            {
                _keyNorms![i]?.Dispose(); _valueNorms![i]?.Dispose();
                _keyNorms[i] = nkn!; _valueNorms[i] = nvn!;
            }

            // Per layer, so a later layer's failed allocation still leaves the epoch past the handles freed so far.
            Interlocked.Increment(ref s_bufferEpoch);
        }
        _allocLength = newLength;
    }

    private int RequireSlot(int absoluteLayerIndex)
    {
        if ((uint)absoluteLayerIndex >= (uint)_kvSlotForLayer.Length)
            throw new ArgumentOutOfRangeException(nameof(absoluteLayerIndex));
        int slot = _kvSlotForLayer[absoluteLayerIndex];
        if (slot < 0)
            throw new InvalidOperationException(
                $"Layer {absoluteLayerIndex} is not an attention layer; no KV-cache slot exists.");
        return slot;
    }

    /// <summary>Returns the device buffer holding cached keys for the given (absolute) layer index.</summary>
    internal VulkanDevice.Buffer GetKeysBuffer(int absoluteLayerIndex) => _keys[RequireSlot(absoluteLayerIndex)];

    /// <summary>Returns the device buffer holding cached values for the given (absolute) layer index.</summary>
    internal VulkanDevice.Buffer GetValuesBuffer(int absoluteLayerIndex) => _values[RequireSlot(absoluteLayerIndex)];

    internal void ValidateSnapshotLayout(VulkanDevice device, ReadOnlySpan<HybridLayerKind> layerKinds, int numKvHeads, int headDim)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        // Any storage: a snapshot copies whole rows byte for byte, so F16 rows (issue #1102) round-trip exactly.
        if (!ReferenceEquals(_device, device) ||
            _numKvHeads != numKvHeads || _headDim != headDim || _kvSlotForLayer.Length != layerKinds.Length)
            throw new ArgumentException("KV snapshot device, storage or geometry mismatch.");
        int slot = 0;
        for (int i = 0; i < layerKinds.Length; i++)
        {
            int expected = layerKinds[i] == HybridLayerKind.Attention ? slot++ : -1;
            if (_kvSlotForLayer[i] != expected)
                throw new ArgumentException("KV snapshot layer mapping mismatch.");
        }
        if (slot != _attentionLayerCount)
            throw new ArgumentException("KV snapshot attention layer count mismatch.");
    }

    /// <summary>
    /// Appends K/V copy commands onto the supplied <paramref name="cmdBuf"/>. Caller is
    /// responsible for the <c>TRANSFER → COMPUTE_SHADER</c> barrier before the next attention
    /// dispatch reads from the cache.
    /// </summary>
    internal unsafe void RecordUpdate(
        nint cmdBuf,
        VulkanDevice.Buffer kDev, VulkanDevice.Buffer vDev,
        ReadOnlySpan<int> positions, int seqLen, int absoluteLayerIndex,
        Kernels.IVulkanKvF16Writer? f16Writer = null, Kernels.TurboQuantEncodeF32Kernel? tqWriter = null)
    {
        if (positions.Length != seqLen)
            throw new ArgumentException("positions.Length must equal seqLen", nameof(positions));

        int slot = RequireSlot(absoluteLayerIndex);
        long rowBytes = _rowBytes;
        int maxPos = ValidateAndFindMaxPos(positions, seqLen);
        bool contiguous = IsContiguousAscending(positions);

        if (_storage == VulkanKvStorage.Tq)
        {
            // TurboQuant rows (#2299) are encoded on the device from the F32 projections (AFTER every LoRA delta: the caller passes the final K / V), K with
            // the K signs and V with the V signs (a different seed). The encode owns its head vectors' words; positions must be contiguous.
            if (!contiguous || tqWriter is null)
                throw new InvalidOperationException("A TurboQuant KV cache is written by the encode kernel from contiguous positions only; pass the writer.");
            var l = _tq!.Value;
            tqWriter.Record(cmdBuf, kDev, _tqCentroids!, _tqSignsK!, _keys[slot], _keyNorms![slot],
                seqLen, l.HeadDim, l.NumKvHeads, l.MseBits, l.CodeUintsPerVec, positions[0], _tqConst!.InvSqrtD, l.Norm);
            tqWriter.Record(cmdBuf, vDev, _tqCentroids!, _tqSignsV!, _values[slot], _valueNorms![slot],
                seqLen, l.HeadDim, l.NumKvHeads, l.MseBits, l.CodeUintsPerVec, positions[0], _tqConst.InvSqrtD, l.Norm);
            if (maxPos + 1 > _currentLength) _currentLength = maxPos + 1;
            return;
        }
        if (_storage == VulkanKvStorage.F16)
        {
            // The F32 rows the projections produced are converted on the device; there is no copy-engine path for F16.
            if (!contiguous || f16Writer is null)
                throw new InvalidOperationException("An F16 KV cache is written by the convert kernel from contiguous positions only.");
            long elemOffset = (long)positions[0] * _kvStride, count = (long)seqLen * _kvStride;
            f16Writer.RecordF32ToF16(cmdBuf, kDev, _keys[slot], elemOffset, count);
            f16Writer.RecordF32ToF16(cmdBuf, vDev, _values[slot], elemOffset, count);
            if (maxPos + 1 > _currentLength) _currentLength = maxPos + 1;
            return;
        }
        if (_storage == VulkanKvStorage.Q8_0)
        {
            // Q8_0 rows (#2254) are quantised on the device from the F32 projections, block by block; the row width is a multiple of 32.
            if (!contiguous || f16Writer is not Kernels.IVulkanBlockKvQ8Writer q8Writer)
                throw new InvalidOperationException("A Q8_0 KV cache is written by the Q8_0 convert kernel from contiguous positions only.");
            long blockOffset = (long)positions[0] * _kvStride / VulkanKvStorageExtensions.Q8BlockElements;
            long blocks = (long)seqLen * _kvStride / VulkanKvStorageExtensions.Q8BlockElements;
            q8Writer.RecordF32ToQ8_0(cmdBuf, kDev, _keys[slot], blockOffset, blocks);
            q8Writer.RecordF32ToQ8_0(cmdBuf, vDev, _values[slot], blockOffset, blocks);
            if (maxPos + 1 > _currentLength) _currentLength = maxPos + 1;
            return;
        }

        // The copies below read what RoPE (a compute shader) just wrote; a COMPUTE->COMPUTE barrier does not order a TRANSFER read (races on Intel Arc, #1249).
        Kernels.KernelSupport.ComputeToTransferBarrier(cmdBuf);

        if (contiguous)
        {
            int startPos = positions[0];
            var region = new VkBufferCopy
            {
                srcOffset = 0,
                dstOffset = (ulong)((long)startPos * rowBytes),
                size = (ulong)rowBytes * (ulong)seqLen,
            };
            VulkanApi.vkCmdCopyBuffer(cmdBuf, kDev.Handle, _keys[slot].Handle, 1, region);
            VulkanApi.vkCmdCopyBuffer(cmdBuf, vDev.Handle, _values[slot].Handle, 1, region);
        }
        else
        {
            for (int i = 0; i < seqLen; i++)
            {
                int pos = positions[i];
                var region = new VkBufferCopy
                {
                    srcOffset = (ulong)((long)i * rowBytes),
                    dstOffset = (ulong)((long)pos * rowBytes),
                    size = (ulong)rowBytes,
                };
                VulkanApi.vkCmdCopyBuffer(cmdBuf, kDev.Handle, _keys[slot].Handle, 1, region);
                VulkanApi.vkCmdCopyBuffer(cmdBuf, vDev.Handle, _values[slot].Handle, 1, region);
            }
        }

        int newLength = maxPos + 1;
        if (newLength > _currentLength)
            _currentLength = newLength;
    }

    private int ValidateAndFindMaxPos(ReadOnlySpan<int> positions, int seqLen)
    {
        int maxPos = -1;
        for (int i = 0; i < seqLen; i++)
        {
            int pos = positions[i];
            if ((uint)pos >= (uint)_allocLength)
                throw new ArgumentOutOfRangeException(nameof(positions),
                    $"Position {pos} exceeds the {(_lazy ? "allocated" : "max")} cache length {_allocLength} (limit {_maxSeqLen}).");
            if (pos > maxPos) maxPos = pos;
        }
        return maxPos;
    }

    private static bool IsContiguousAscending(ReadOnlySpan<int> positions)
    {
        for (int i = 1; i < positions.Length; i++)
        {
            if (positions[i] != positions[i - 1] + 1)
                return false;
        }
        return true;
    }

    /// <inheritdoc/>
    public void Update(TensorRef keys, TensorRef values, ReadOnlySpan<int> positions, int layerIndex)
        => throw new NotSupportedException(
            "VulkanNemotronHKvCache is updated via RecordUpdate from the Vulkan forward pass.");

    /// <inheritdoc/>
    public void Update(ITensor keys, ITensor values, ReadOnlySpan<int> positions, int layerIndex)
        => throw new NotSupportedException(
            "VulkanNemotronHKvCache is updated via RecordUpdate from the Vulkan forward pass.");

    /// <inheritdoc/>
    public TensorRef GetKeysRef(int layerIndex)
        => throw new NotSupportedException("VulkanNemotronHKvCache exposes device buffers, not TensorRef.");

    /// <inheritdoc/>
    public TensorRef GetValuesRef(int layerIndex)
        => throw new NotSupportedException("VulkanNemotronHKvCache exposes device buffers, not TensorRef.");

    /// <inheritdoc/>
    public ITensor GetKeys(int layerIndex)
        => throw new NotSupportedException("VulkanNemotronHKvCache does not materialise cached keys as CPU tensors.");

    /// <inheritdoc/>
    public ITensor GetValues(int layerIndex)
        => throw new NotSupportedException("VulkanNemotronHKvCache does not materialise cached values as CPU tensors.");

    // Adapter that produced the cached K/V (#2167): the attention K/V of an adapted model are adapter-dependent, so a prefix written under one adapter (or the
    // base model) must not be continued under another. Tracked by reference; copied by snapshot / restore; cleared when the cache empties.
    private object? _loraOwner;
    private bool _loraOwnerSet;

    /// <summary>The owner this cache records (for a check that must not bind, e.g. a batch admitted before any request runs).</summary>
    internal (bool Bound, object? Owner) LoraOwnerState => (_loraOwnerSet, _loraOwner);

    /// <summary>
    /// Binds this cache to the adapter (null = base) of the forward that is about to run. Continuing (<paramref name="continuing"/>: position &gt; 0) a non-empty cache that
    /// another owner wrote is refused; a forward at position 0 rebinds.
    /// </summary>
    internal void BindLoraOwner(object? adapter, bool continuing)
    {
        if (_loraOwnerSet && !ReferenceEquals(_loraOwner, adapter) && continuing && _currentLength > 0)
            throw new DotLLM.Core.Lora.LoraStateConflictException(
                "The KV cache holds K/V written by " + (_loraOwner is null ? "the base model" : "another LoRA adapter") + " and cannot be continued under "
                + (adapter is null ? "the base model" : "this LoRA adapter") + ": cached K/V are never shared across adapters. Start a new sequence (position 0) or use a fresh cache.");
        _loraOwner = adapter;
        _loraOwnerSet = true;
    }

    /// <inheritdoc/>
    public void Rollback(int length)
    {
        if ((uint)length > (uint)_currentLength)
            throw new ArgumentOutOfRangeException(nameof(length));
        _currentLength = length;
        if (length == 0) { _loraOwner = null; _loraOwnerSet = false; }
    }

    /// <inheritdoc/>
    /// <remarks>Every attention layer holds the full history; a cut only lowers the visible length and later writes overwrite the rows past it.</remarks>
    public bool CanTruncateTo(int length) => (uint)length <= (uint)_currentLength;

    /// <summary>
    /// Device-to-device copy of the first <paramref name="length"/> positions into a new, independent cache sized exactly
    /// <paramref name="length"/> (one submission for every layer). Layout is <c>[position][kvStride]</c> in the cache's element format
    /// (F32 or F16), so each layer's prefix is one contiguous byte range and the copy keeps the format.
    /// </summary>
    internal VulkanNemotronHKvCache SnapshotPrefix(int length)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)length > (uint)_currentLength || length == 0) throw new ArgumentOutOfRangeException(nameof(length));
        var copy = _tqConst is not null
            ? new VulkanNemotronHKvCache(_device, _kvSlotForLayer, _attentionLayerCount, _numKvHeads, _headDim, length, _tqConst)
            : new VulkanNemotronHKvCache(_device, _kvSlotForLayer, _attentionLayerCount, _numKvHeads, _headDim, length, _storage);
        copy.CopyPrefixFrom(this, length);
        copy._currentLength = length;
        copy._loraOwner = _loraOwner;
        copy._loraOwnerSet = _loraOwnerSet;
        return copy;
    }

    /// <summary>
    /// Overwrites this cache's first <paramref name="length"/> positions with <paramref name="source"/>'s and sets the visible
    /// length to <paramref name="length"/> (the restore half of <see cref="SnapshotPrefix"/>).
    /// </summary>
    internal void RestorePrefixFrom(VulkanNemotronHKvCache source, int length)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (length > _maxSeqLen) throw new ArgumentOutOfRangeException(nameof(length));
        if (source._storage != _storage) throw new ArgumentException("KV storage mismatch.", nameof(source));
        // Codes from another seed, bit width, norm format or centroid table decode to plausible garbage: refuse, never copy them.
        if (_tqConst is not null && !_tqConst.SameCodec(source._tqConst))
            throw new ArgumentException("TurboQuant codec mismatch (bits, norm format, centroids or rotation seeds differ): the stored codes cannot be read by this cache.", nameof(source));
        EnsureCapacity(length);   // lazy destinations only grow here; the caller drops its descriptor caches when it restores into one
        CopyPrefixFrom(source, length);
        _currentLength = length;
        _loraOwner = source._loraOwner;
        _loraOwnerSet = source._loraOwnerSet;
    }

    private void CopyPrefixFrom(VulkanNemotronHKvCache source, int length)
    {
        if (source._attentionLayerCount != _attentionLayerCount || source._kvStride != _kvStride || source._rowBytes != _rowBytes
            || source._normRowBytes != _normRowBytes)
            throw new ArgumentException("KV cache geometry mismatch.", nameof(source));
        if (_attentionLayerCount == 0 || length == 0) return;
        ulong bytes = (ulong)length * (ulong)_rowBytes;
        ulong normBytes = (ulong)length * (ulong)_normRowBytes;
        using var ctx = _device.CreateSubmitContext();
        ctx.Begin();
        nint cmdBuf = ctx.CommandBuffer;
        Kernels.KernelSupport.ComputeToTransferBarrier(cmdBuf);
        var region = new Interop.VkBufferCopy { srcOffset = 0, dstOffset = 0, size = bytes };
        for (int i = 0; i < _attentionLayerCount; i++)
        {
            Interop.VulkanApi.vkCmdCopyBuffer(cmdBuf, source._keys[i].Handle, _keys[i].Handle, 1, region);
            Interop.VulkanApi.vkCmdCopyBuffer(cmdBuf, source._values[i].Handle, _values[i].Handle, 1, region);
            if (_tq is not null)
            {
                var nregion = new Interop.VkBufferCopy { srcOffset = 0, dstOffset = 0, size = normBytes };
                Interop.VulkanApi.vkCmdCopyBuffer(cmdBuf, source._keyNorms![i].Handle, _keyNorms![i].Handle, 1, nregion);
                Interop.VulkanApi.vkCmdCopyBuffer(cmdBuf, source._valueNorms![i].Handle, _valueNorms![i].Handle, 1, nregion);
            }
        }
        Kernels.KernelSupport.TransferToComputeBarrier(cmdBuf);
        ctx.SubmitAndWait();
    }

    /// <summary>Resets the visible length. Used when starting a new sequence.</summary>
    public void Reset() { _currentLength = 0; _loraOwner = null; _loraOwnerSet = false; }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        for (int i = 0; i < _attentionLayerCount; i++)
        {
            _keys[i]?.Dispose();
            _values[i]?.Dispose();
            _keyNorms?[i]?.Dispose();
            _valueNorms?[i]?.Dispose();
        }
        DisposeTqConstants();
        Interlocked.Increment(ref s_bufferEpoch);
    }
}

/// <summary>
/// The codec constants of an in-place TurboQuant cache on the Vulkan qwen4exp host (#2299): layout, centroids (already scaled by 1/sqrt(d)), the K and V
/// rotation sign vectors (distinct seeds) and the exact 1/sqrt(headDim). The Vulkan project does not depend on the Engine codec, so the caller supplies them.
/// </summary>
/// <param name="Layout">Code and norm layout.</param>
/// <param name="Centroids">The <c>2^mseBits</c> centroids.</param>
/// <param name="SignsK">K rotation signs (+-1).</param>
/// <param name="SignsV">V rotation signs (+-1).</param>
/// <param name="InvSqrtD">The codec's 1/sqrt(headDim).</param>
internal sealed record VulkanTqConstants(TurboQuantLayout Layout, float[] Centroids, float[] SignsK, float[] SignsV, float InvSqrtD)
{
    /// <summary>True when <paramref name="other"/> encodes and decodes identically: same layout, centroids, both sign vectors and scale.</summary>
    public bool SameCodec(VulkanTqConstants? other)
        => other is not null && Layout == other.Layout && InvSqrtD == other.InvSqrtD
           && Centroids.AsSpan().SequenceEqual(other.Centroids) && SignsK.AsSpan().SequenceEqual(other.SignsK) && SignsV.AsSpan().SequenceEqual(other.SignsV);
}
