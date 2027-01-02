using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda.Architectures;

/// <summary>Deliberate mistakes of the paged K/V store for its tests (none in production).</summary>
internal enum Q4ePageMutant : byte
{
    None,
    /// <summary>A new page gets no norm pages of its own: its norms are read from the first page's (the norms of a grown cache are not carried).</summary>
    NormsNotCarried,
    /// <summary>Admission charges a page at its F16 bytes whatever the K/V format is.</summary>
    AdmitF16Bytes,
}

/// <summary>
/// Paged K/V storage of the Qwen4-Exp CUDA host (#2299 S2). The QSA layers' K and V (F16 rows, Q8_0 blocks, or TurboQuant codes plus F16 norms) live in pages of
/// <see cref="Q4ePageTokens"/> positions (1,024 in production) that are allocated when a forward first needs them, each admitted against free device memory on its own, so a
/// refused page ends that forward with a host-answered <see cref="DeviceMemoryAdmissionException"/> at that context depth and nothing is ever copied to grow: the eager
/// whole-window allocation and the old + new peak of a growth are gone. The gather kernels index through a device table of page base addresses per (side, layer)
/// (<c>q4e_page_row</c> in <c>qwen4exp_pages.cuh</c>): one cached 8-byte load plus a shift and a mask per key. The MTP head's own cells are a separate store and are not paged here.
/// </summary>
/// <remarks>
/// <b>Contiguous mode</b> (<see cref="Q4ePageTokens"/> = 0, or <c>DOTLLM_Q4E_CUDA_KV_PAGE=0</c>): one page that holds the whole window, allocated up front as before; it is the reference of
/// the bit-identity tests and the fallback if paging has a measurable decode cost. <b>Bytes per page</b> (10 QSA layers, 2 KV heads, head_dim 256, 1,024 positions, K and V of every layer):
/// F16 20.0 MiB, Q8_0 10.6 MiB, tq8 10.1 MiB, tq4 5.1 MiB (+ one guard word per code page).
/// </remarks>
public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel
{
    private const int KindK = 0, KindV = 1, KindKNorm = 2, KindVNorm = 3;
    /// <summary>Smallest and largest page size <c>DOTLLM_Q4E_CUDA_KV_PAGE</c> accepts (tests may use smaller pages through <see cref="Q4ePageTokens"/>).</summary>
    internal const int MinEnvPageTokens = 256, MaxEnvPageTokens = 65536;

    /// <summary>
    /// Parses <c>DOTLLM_Q4E_CUDA_KV_PAGE</c>: unset or empty gives 1,024; otherwise 0 (contiguous) or a power of two in [<see cref="MinEnvPageTokens"/>, <see cref="MaxEnvPageTokens"/>].
    /// Anything else (a value that is not a number, not a power of two, or outside the range) is refused with the allowed values named, instead of being rounded to a page size nobody asked for.
    /// </summary>
    /// <exception cref="ArgumentException">The value is not an allowed page size.</exception>
    internal static int ParseQ4ePageTokens(string? value)
    {
        if (string.IsNullOrWhiteSpace(value)) return 1024;
        if (int.TryParse(value.Trim(), System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out int n)
            && (n == 0 || (n >= MinEnvPageTokens && n <= MaxEnvPageTokens && (n & (n - 1)) == 0)))
            return n;
        throw new ArgumentException(
            $"The K/V page size '{value}' (DOTLLM_Q4E_CUDA_KV_PAGE) is not allowed: use 0 (one contiguous page, the reference layout) or a power of two from {MinEnvPageTokens} to {MaxEnvPageTokens} positions (default 1024).");
    }

    /// <summary>
    /// DOTLLM_Q4E_CUDA_KV_PAGE = 0 or a power of two from 256 to 65536 (default 1024): positions per K/V page of the qwen4exp CUDA host (#2299). Pages are allocated as a forward reaches them and
    /// admitted one by one; 0 keeps the whole window in one contiguous page allocated up front (the reference layout of the bit-identity tests, and the fallback). Any other value is refused when the model loads.
    /// </summary>
    internal static int EnvPageTokens() => ParseQ4ePageTokens(Environment.GetEnvironmentVariable("DOTLLM_Q4E_CUDA_KV_PAGE"));

    /// <summary>The environment's page size for a model that is constructed (a bad value falls back to the default here; the load path refuses it first, see <see cref="EnvPageTokens"/>).</summary>
    private static int EnvPageTokensOrDefault()
    {
        try { return EnvPageTokens(); }
        catch (ArgumentException) { return 1024; }
    }

    private int _q4ePageTokens = EnvPageTokensOrDefault();

    /// <summary>
    /// Positions per K/V page: a power of two (1,024 in production), or 0 for contiguous mode (one page of the whole window). Tests set a small page so sparse selections cross pages;
    /// setting it frees any allocated K/V (call it between sequences, before first use).
    /// </summary>
    internal int Q4ePageTokens
    {
        get => _q4ePageTokens;
        set
        {
            if (value < 0 || (value != 0 && (value & (value - 1)) != 0)) throw new ArgumentOutOfRangeException(nameof(value), "Page tokens must be 0 (contiguous) or a power of two.");
            if (value == _q4ePageTokens) return;
            if (_pgList is not null) { _context.MakeCurrent(); _stream.Synchronize(); FreeQ4ePages(); }
            _q4ePageTokens = value;
        }
    }

    /// <summary>Test seam (none in production).</summary>
    internal Q4ePageMutant Q4ePageMutation { get; set; }

    /// <summary>Test seam (null in production): called with the page index after a page's buffers exist and before it is registered, so a test can make the table upload fail.</summary>
    internal Action<int>? Q4ePageRegisterFault { get; set; }

    /// <summary>Test seam: a cap on the bytes pages may be charged in total (null = the device's free memory decides alone); a page over it is refused like a full card.</summary>
    internal long? Q4ePageChargeCap { get; set; }

    /// <summary>Pages allocated, and the bytes admission was charged for them (tests: prove a page is charged its real bytes).</summary>
    internal long Q4ePagesAllocated { get; private set; }
    internal long Q4ePageChargedBytes { get; private set; }

    private List<nint>[]? _pgList;     // [kind * layers + slot] -> page base addresses
    private int _pgKinds, _pgShift, _pgMaxPages, _pgCount, _pgWindow, _pgHandleWindow;   // _pgWindow: capacity of the contiguous page; _pgHandleWindow: the window of the handle of the forward in progress
    private nint _pgTable;             // [kind][slot][maxPages] x 8 bytes
    private ulong[]? _pgMirror;

    /// <summary>Page index shift of the tables handed to the kernels (30 for the contiguous mode and for uncached slabs: one page).</summary>
    internal int KvPageShift => _pgShift;

    /// <summary>True while K/V pages exist (the K/V format is fixed).</summary>
    private bool PagedKvLive => _pgList is not null;

    private bool Q4eContiguousPages => _pgShift >= 30;

    /// <summary>Device address of the page table of <paramref name="kind"/> (K, V, K norm, V norm) of attention slot <paramref name="slot"/>.</summary>
    internal nint KvPageTable(int kind, int slot) => _pgTable + (nint)(((long)kind * _attentionLayerCount + slot) * _pgMaxPages * sizeof(ulong));

    /// <summary>Device bytes of one page of <paramref name="kind"/> in the current format, for a page of <paramref name="rows"/> positions.</summary>
    private long PageKindBytes(int kind, long rows)
    {
        if (_q4eTq is { } t)
            return kind < KindKNorm ? rows * t.CodeRowBytes + 4 : (rows * t.NormRowBytes + 3) / 4 * 4;
        return rows * KvRowBytes(Config.NumKvHeads * Config.HeadDim);
    }

    /// <summary>Device bytes one page costs across every kind and QSA layer in the current format.</summary>
    internal long KvPageBytes(long rows)
    {
        int kinds = _q4eTq is not null ? 4 : 2;
        long sum = 0;
        for (int k = 0; k < kinds; k++) sum += PageKindBytes(k, rows);
        return sum * _attentionLayerCount;
    }

    /// <summary>Bytes of one full page (<see cref="Q4ePageTokens"/> positions) in the current format: what admission is charged per page.</summary>
    internal long KvBytesPerPage => KvPageBytes(Q4ePageTokens == 0 ? 1024 : Q4ePageTokens);

    /// <summary>Allocated page count (tests).</summary>
    internal int KvPagesLive => _pgCount;

    /// <summary>
    /// Makes the pages that hold positions <c>[0, neededTokens)</c> exist, admitting each on its own, and the tables big enough for a window of <paramref name="windowTokens"/> positions.
    /// A refusal leaves every page already held as it was.
    /// </summary>
    private void EnsureQ4ePages(int windowTokens, int neededTokens)
    {
        if (neededTokens > windowTokens)
            throw new ArgumentOutOfRangeException(nameof(neededTokens), $"Position {neededTokens - 1} exceeds the KV cache capacity {windowTokens}.");
        int kinds = _q4eTq is not null ? 4 : 2;
        _context.MakeCurrent();
        if (_pgList is null)
        {
            _pgKinds = kinds;
            _pgList = new List<nint>[kinds * _attentionLayerCount];
            for (int i = 0; i < _pgList.Length; i++) _pgList[i] = [];
            _pgShift = _q4ePageTokens == 0 ? 30 : System.Numerics.BitOperations.TrailingZeroCount(_q4ePageTokens);
            _pgWindow = windowTokens;
            _pgMaxPages = 0;
            _pgCount = 0;
        }
        else if (kinds != _pgKinds) throw new InvalidOperationException("Qwen4Exp CUDA: the K/V format changed while pages exist.");
        bool contiguous = Q4eContiguousPages;
        if (contiguous && windowTokens > _pgWindow && _pgCount > 0) GrowContiguousPage(windowTokens);   // the reference layout grows by copying, as the cache did before paging
        _pgHandleWindow = windowTokens;
        int pageTokens = contiguous ? windowTokens : 1 << _pgShift;
        int maxPages = contiguous ? 1 : (windowTokens + pageTokens - 1) / pageTokens;
        if (maxPages > _pgMaxPages) GrowQ4ePageTable(maxPages);
        int need = contiguous ? 1 : (neededTokens + pageTokens - 1) / pageTokens;
        while (_pgCount < need) AddQ4ePage(pageTokens, windowTokens);
        if (windowTokens > _f16CacheMaxSeqLen) _f16CacheMaxSeqLen = windowTokens;
    }

    /// <summary>Device bytes of the page tables (one 8-byte entry per page, kind and QSA layer) for a window of <paramref name="maxPages"/> pages.</summary>
    private long PageTableBytes(int kinds, int maxPages) => (long)kinds * _attentionLayerCount * maxPages * sizeof(ulong);

    /// <summary>
    /// Admission for a handle growing to <paramref name="maxLength"/> positions (<see cref="CudaHybridKvCacheHandle.TryGrowTo"/>): the K/V pages are admitted one by one as a forward reaches them, so what a
    /// growth costs is the page table and the indexer buffers of the scratch (both scale with the window), and the window may not pass the model's own maximum sequence length.
    /// </summary>
    private bool CanGrowQ4eWindowTo(int maxLength)
    {
        if (maxLength > Config.MaxSequenceLength) return false;
        int kinds = _q4eTq is not null ? 4 : 2;
        long pages = Q4eContiguousPages ? 1 : (maxLength + (long)_q4ePageTokens - 1) / _q4ePageTokens;
        long table = PageTableBytes(kinds, (int)pages);
        var q4 = _q4!;
        long indexers = 0;
        long cap = Math.Max(1024, ((long)maxLength / q4.IndexerBlockSize + 1 + 1023) / 1024 * 1024);
        foreach (var ix in q4.Indexers) if (ix is not null) indexers += cap * q4.Q4.IndexerKeyLength * q4.IndexerBytesPerElement;
        return DeviceMemoryBudget.Fits(QueryFreeDeviceBytes(), table + indexers, VramReserveBytes);
    }

    private void GrowQ4ePageTable(int maxPages)
    {
        long tableBytes = PageTableBytes(_pgKinds, maxPages);
        AdmitDeviceGrowth(tableBytes, $"KV page table ({maxPages} pages)");
        nint fresh = AllocDevice(tableBytes);
        var mirror = new ulong[(long)_pgKinds * _attentionLayerCount * maxPages];
        for (int ks = 0; ks < _pgList!.Length; ks++)
            for (int p = 0; p < _pgList[ks].Count; p++) mirror[(long)ks * maxPages + p] = (ulong)_pgList[ks][p];
        try { fixed (ulong* m = mirror) CudaDriverApi.cuMemcpyHtoD_v2(fresh, (nint)m, (nuint)(mirror.Length * sizeof(ulong))).ThrowOnError(); }
        catch { CudaDriverApi.cuMemFree_v2(fresh); throw; }
        nint old = _pgTable;
        _pgTable = fresh; _pgMirror = mirror; _pgMaxPages = maxPages;
        if (old != 0) { _stream.Synchronize(); CudaDriverApi.cuMemFree_v2(old); }
    }

    /// <summary>
    /// Makes device room for <paramref name="bytes"/> of K/V before they are admitted: the prefill scratch fills what the first long forward found free (#2292), so without this a decode that
    /// crosses a page edge later finds the card full of scratch and is refused for a context the load proof promised. The scratch is handed back, and re-allocated around the
    /// bytes at the largest chunk that fits (down to the floor chunk the load proof allocated beside the whole planned K/V). Nothing to do while scratch is in use or when none is held.
    /// </summary>
    private void MakeRoomForKv(long bytes, int windowTokens)
    {
        if (_q4 is null) return;
        _q4KvTokens = Math.Max(windowTokens, 1);   // the indexer buffers of the scratch are sized for this handle's window
        Q4Scratch.TryMakeRoom(() => DeviceMemoryBudget.Fits(QueryFreeDeviceBytes(), bytes, VramReserveBytes) ? CudaAdmission.Hold(bytes) : null);
    }

    private void AddQ4ePage(int pageTokens, int windowTokens)
    {
        int L = _attentionLayerCount, idx = _pgCount;
        long real = KvPageBytes(pageTokens);
        long charged = Q4ePageMutation == Q4ePageMutant.AdmitF16Bytes ? 2L * L * pageTokens * Config.NumKvHeads * Config.HeadDim * sizeof(ushort) : real;
        string what = $"KV cache page {idx} ({pageTokens} tokens, {KvStorageLabelOrTq})";
        if (Q4ePageChargeCap is { } cap && Q4ePageChargedBytes + charged > cap)
        {
            string message = $"Not enough device memory for {what}: needs {charged:N0} bytes, {cap - Q4ePageChargedBytes:N0} left of the page cap.";
            throw new DeviceMemoryAdmissionException(message);
        }
        MakeRoomForKv(charged, windowTokens);
        AdmitDeviceGrowth(charged, what);
        var added = AllocPageBuffers(pageTokens, idx);
        try
        {
            // Registration is all or nothing: the device table is written and uploaded before any list or the count changes, so a failure leaves the store as it was (a retry writes the same slot).
            foreach (var a in added) _pgMirror![(long)a.ks * _pgMaxPages + idx] = (ulong)a.ptr;
            Q4ePageRegisterFault?.Invoke(idx);
            UploadPageTable();
        }
        catch
        {
            foreach (var a in added) { _pgMirror![(long)a.ks * _pgMaxPages + idx] = 0; if (a.owned) CudaDriverApi.cuMemFree_v2(a.ptr); }
            throw;
        }
        foreach (var a in added) _pgList![a.ks].Add(a.ptr);
        if (Q4eContiguousPages) _pgWindow = pageTokens;
        _pgCount++;
        Q4ePagesAllocated++;
        Q4ePageChargedBytes += charged;
    }

    /// <summary>Allocates one page of every kind and QSA layer (zeroed for TurboQuant); frees what it took if one allocation fails.</summary>
    private List<(int ks, nint ptr, bool owned)> AllocPageBuffers(int pageTokens, int idx)
    {
        int L = _attentionLayerCount;
        bool tq = _q4eTq is not null;
        var added = new List<(int ks, nint ptr, bool owned)>();
        try
        {
            for (int kind = 0; kind < _pgKinds; kind++)
                for (int slot = 0; slot < L; slot++)
                {
                    int ks = kind * L + slot;
                    if (kind >= KindKNorm && idx > 0 && Q4ePageMutation == Q4ePageMutant.NormsNotCarried)
                    {
                        added.Add((ks, _pgList![ks][0], false));   // the mutant: the first page's norms stand in
                        continue;
                    }
                    long bytes = PageKindBytes(kind, pageTokens);
                    nint p = tq ? AllocZeroed(bytes) : AllocDevice(bytes);
                    added.Add((ks, p, true));
                }
        }
        catch
        {
            foreach (var a in added) if (a.owned) CudaDriverApi.cuMemFree_v2(a.ptr);
            throw;
        }
        return added;
    }

    private void UploadPageTable()
    {
        fixed (ulong* m = _pgMirror) CudaDriverApi.cuMemcpyHtoD_v2(_pgTable, (nint)m, (nuint)(_pgMirror!.Length * sizeof(ulong))).ThrowOnError();
    }

    /// <summary>Bytes of one position's row of <paramref name="kind"/> in the current format.</summary>
    private long KindRowBytes(int kind)
        => _q4eTq is { } t ? (kind < KindKNorm ? t.CodeRowBytes : t.NormRowBytes) : KvRowBytes(Config.NumKvHeads * Config.HeadDim);

    /// <summary>
    /// Contiguous mode (<c>DOTLLM_Q4E_CUDA_KV_PAGE=0</c>), a handle with a larger window than the one page holds: the page is replaced by one of the new window with the rows copied, exactly as
    /// the single contiguous cache grew before paging (the new and the old page coexist for the copy, so the new one is admitted beside the old, after making room).
    /// </summary>
    private void GrowContiguousPage(int windowTokens)
    {
        int L = _attentionLayerCount, oldTokens = _pgWindow;
        long charged = KvPageBytes(windowTokens);
        string what = $"contiguous KV cache ({windowTokens} tokens, {KvStorageLabelOrTq}) grown from {oldTokens} tokens";
        MakeRoomForKv(charged, windowTokens);
        AdmitDeviceGrowth(charged, what);
        var fresh = new nint[_pgList!.Length];
        try
        {
            for (int kind = 0; kind < _pgKinds; kind++)
                for (int slot = 0; slot < L; slot++)
                {
                    int ks = kind * L + slot;
                    long bytes = PageKindBytes(kind, windowTokens);
                    fresh[ks] = _q4eTq is not null ? AllocZeroed(bytes) : AllocDevice(bytes);
                    CudaDriverApi.cuMemcpyDtoDAsync_v2(fresh[ks], _pgList[ks][0], (nuint)(oldTokens * KindRowBytes(kind)), _stream.Handle).ThrowOnError();
                }
            _stream.Synchronize();
        }
        catch
        {
            foreach (nint p in fresh) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
            throw;
        }
        for (int ks = 0; ks < fresh.Length; ks++)
        {
            CudaDriverApi.cuMemFree_v2(_pgList[ks][0]);
            _pgList[ks][0] = fresh[ks];
            _pgMirror![(long)ks * _pgMaxPages] = (ulong)fresh[ks];
        }
        UploadPageTable();
        _pgWindow = windowTokens;
        Q4ePageChargedBytes += charged - KvPageBytes(oldTokens);
    }

    private string KvStorageLabelOrTq => _q4eTq is { } t ? $"tq{t.Bits}" : KvStorageLabel;

    /// <summary>Frees every page and the tables (the stream must be idle).</summary>
    private void FreeQ4ePages()
    {
        if (_pgList is null) return;
        var freed = new HashSet<nint>();
        foreach (var list in _pgList) foreach (nint p in list) if (p != 0 && freed.Add(p)) CudaDriverApi.cuMemFree_v2(p);
        if (_pgTable != 0) CudaDriverApi.cuMemFree_v2(_pgTable);
        _pgList = null; _pgTable = 0; _pgMirror = null; _pgMaxPages = 0; _pgCount = 0; _pgWindow = 0; _pgHandleWindow = 0;
        _f16CacheMaxSeqLen = 0; _f16CacheCurrentLength = 0;
        Q4ePageChargedBytes = 0;
    }

    /// <summary>Device address of position <paramref name="pos"/>'s row of <paramref name="kind"/> in slot <paramref name="slot"/> (rowBytes per position).</summary>
    private nint PagedRow(int kind, int slot, int pos, long rowBytes)
    {
        int page = pos >> _pgShift;
        if ((uint)page >= (uint)_pgCount) throw new InvalidOperationException($"Qwen4Exp CUDA: position {pos} is not in an allocated K/V page.");
        return _pgList![kind * _attentionLayerCount + slot][page] + (nint)((long)(pos & ((1 << _pgShift) - 1)) * rowBytes);
    }

    /// <summary>Runs <paramref name="write"/> over every maximal run of consecutive positions that lies in one page: (index in <paramref name="positions"/>, run length, first position).</summary>
    private void ForEachPageRun(ReadOnlySpan<int> positions, Action<int, int, int> write)
    {
        int i = 0, n = positions.Length;
        int mask = (1 << _pgShift) - 1;
        while (i < n)
        {
            int j = i + 1;
            while (j < n && positions[j] == positions[j - 1] + 1 && (positions[j] & mask) != 0) j++;
            write(i, j - i, positions[i]);
            i = j;
        }
    }

    private void CheckPagedWrite(ReadOnlySpan<int> positions, string format, out int maxPos)
    {
        maxPos = positions[0];
        for (int i = 0; i < positions.Length; i++)
        {
            int p = positions[i];
            if ((uint)p >= (uint)_pgHandleWindow)
                throw new ArgumentOutOfRangeException(nameof(positions), $"Position {p} at index {i} exceeds {format} KV cache capacity {_pgHandleWindow} of this handle.");
            if (p > maxPos) maxPos = p;
        }
    }

    /// <summary>F16 arm of the K/V write: the F32 rows are converted into the staging buffer, then copied page run by page run into the K and V pages.</summary>
    private void WriteF16KvRowsPaged(int slot, nint kSrcF32, nint vSrcF32, ReadOnlySpan<int> positions, int kvElems)
    {
        nint streamH = _stream.Handle;
        int seqLen = positions.Length;
        long rowBytes = (long)kvElems * sizeof(ushort);
        CheckPagedWrite(positions, "F16", out int maxPos);
        EnsureF16KvWriteStaging(seqLen, kvElems);
        nint staging = _f16KvWriteStaging;
        foreach (var (src, kind) in new[] { (kSrcF32, KindK), (vSrcF32, KindV) })
        {
            _kernels.LaunchConvertF32ToF16(src, staging, seqLen * kvElems, streamH);
            ForEachPageRun(positions, (i0, n, p0) =>
                CudaDriverApi.cuMemcpyDtoDAsync_v2(PagedRow(kind, slot, p0, rowBytes), staging + (nint)(i0 * rowBytes), (nuint)(n * rowBytes), streamH).ThrowOnError());
        }
        if (maxPos + 1 > _f16CacheCurrentLength) _f16CacheCurrentLength = maxPos + 1;
    }

    private void WriteQ8KvRowsPaged(int slot, nint kSrcF32, nint vSrcF32, ReadOnlySpan<int> positions, int kvElems)
    {
        nint streamH = _stream.Handle;
        long rowBytes = CudaKernels.Q8KvRowBytes(kvElems), rowBlocks = kvElems / 32;
        CheckPagedWrite(positions, "Q8_0", out int maxPos);
        int mutant = Q4Mutation == Q4Mutant.Q8Truncate ? 2 : 0;
        ForEachPageRun(positions, (i0, n, p0) =>
        {
            long srcOff = (long)i0 * kvElems * sizeof(float);
            _kernels.LaunchQ4eQuantQ8Kv(kSrcF32 + (nint)srcOff, PagedRow(KindK, slot, p0, rowBytes), n * rowBlocks, mutant, streamH);
            _kernels.LaunchQ4eQuantQ8Kv(vSrcF32 + (nint)srcOff, PagedRow(KindV, slot, p0, rowBytes), n * rowBlocks, mutant, streamH);
            Q8KvQuantLaunches += 2;
        });
        if (maxPos + 1 > _f16CacheCurrentLength) _f16CacheCurrentLength = maxPos + 1;
    }

    private void WriteTqKvRowsPaged(int slot, nint kSrcF32, nint vSrcF32, ReadOnlySpan<int> positions)
    {
        var t = _q4eTq!;
        CheckPagedWrite(positions, "TurboQuant", out int maxPos);
        int d = Config.HeadDim, nKv = Config.NumKvHeads, kvElems = nKv * d;
        nint streamH = _stream.Handle;
        int mask = (1 << _pgShift) - 1;
        ForEachPageRun(positions, (i0, n, p0) =>
        {
            nint srcK = kSrcF32 + (nint)((long)i0 * kvElems * sizeof(float)), srcV = vSrcF32 + (nint)((long)i0 * kvElems * sizeof(float));
            int local = p0 & mask, page = p0 >> _pgShift;
            if ((uint)page >= (uint)_pgCount) throw new InvalidOperationException($"Qwen4Exp CUDA: position {p0} is not in an allocated K/V page.");
            nint kc = _pgList![KindK * _attentionLayerCount + slot][page], vc = _pgList[KindV * _attentionLayerCount + slot][page];
            nint kn = _pgList[KindKNorm * _attentionLayerCount + slot][page], vn = _pgList[KindVNorm * _attentionLayerCount + slot][page];
            _kernels.LaunchTurboQuantEncodeF32(srcK, t.Centroids, t.SignsK, kc, kn, n, d, nKv, t.Bits, t.CodeUintsPerVec, t.Levels, local, t.InvSqrtD, streamH, TqNormFormat.F16);
            _kernels.LaunchTurboQuantEncodeF32(srcV, t.Centroids, t.SignsV, vc, vn, n, d, nKv, t.Bits, t.CodeUintsPerVec, t.Levels, local, t.InvSqrtD, streamH, TqNormFormat.F16);
        });
        if (maxPos + 1 > _f16CacheCurrentLength) _f16CacheCurrentLength = maxPos + 1;
    }

    /// <summary>The cached K (or V) rows <c>[0, rows)</c> of <paramref name="kind"/> as raw bytes; rows in pages that do not exist read as zeros.</summary>
    private byte[] ReadPagedRowsForTest(int kind, int slot, int rows, long rowBytes)
    {
        _context.MakeCurrent();
        _stream.Synchronize();
        var all = new byte[rows * rowBytes];
        if (_pgList is null) return all;
        int pageTokens = Q4eContiguousPages ? _pgWindow : 1 << _pgShift;
        for (int p0 = 0; p0 < rows; p0 += pageTokens)
        {
            int page = p0 / pageTokens;
            if (page >= _pgCount) break;
            long n = Math.Min(pageTokens, rows - p0) * rowBytes;
            fixed (byte* dst = &all[p0 * rowBytes]) CudaDriverApi.cuMemcpyDtoH_v2((nint)dst, _pgList[kind * _attentionLayerCount + slot][page], (nuint)n).ThrowOnError();
        }
        return all;
    }

    /// <summary>Single-page tables for the uncached window's slabs (test and window path): one entry per (kind, slot).</summary>
    private nint _q4UncachedTables;

    /// <summary>Allocates the one-entry tables (called with the fixed scratch, so no allocation happens inside a layer).</summary>
    private void EnsureQ4UncachedTables()
    {
        if (_q4UncachedTables == 0) _q4UncachedTables = AllocDevice((long)4 * _attentionLayerCount * sizeof(ulong));
    }

    /// <summary>Points the one-entry tables of <paramref name="slot"/> at the uncached slabs and returns their device addresses (K, V, K norm, V norm).</summary>
    private (nint K, nint V, nint KNorm, nint VNorm) UncachedPageTables(int slot, nint k, nint v, nint kn, nint vn)
    {
        EnsureQ4UncachedTables();
        ulong* e = stackalloc ulong[4] { (ulong)k, (ulong)v, (ulong)kn, (ulong)vn };
        nint baseAddr = _q4UncachedTables + (nint)((long)slot * 4 * sizeof(ulong));
        CudaDriverApi.cuMemcpyHtoDAsync_v2(baseAddr, (nint)e, (nuint)(4 * sizeof(ulong)), _stream.Handle).ThrowOnError();
        return (baseAddr, baseAddr + 8, baseAddr + 16, baseAddr + 24);
    }

    /// <summary>The shift of a one-page table: every position indexes entry 0.</summary>
    internal const int UncachedPageShift = 30;
}
