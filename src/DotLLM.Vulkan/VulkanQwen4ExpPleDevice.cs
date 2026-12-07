using System.Numerics;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Vulkan.Interop;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>
/// The n-gram (PLE) table of a qwen4exp file resident on the device as row-chunk buffers (#2239): the bytes of the GGUF tensor
/// (IQ4_NL / F16 / BF16 / F32 rows), NOT a widened copy. The device gather kernel decodes a row in registers.
/// </summary>
internal sealed class VulkanQwen4ExpPleTable : IDisposable
{
    /// <summary>Chunk bindings the gather shader declares.</summary>
    public const int MaxChunks = 6;

    private readonly VulkanDevice.Buffer[] _chunks;

    /// <summary>Shader table kind: 0 = F32, 1 = F16, 2 = BF16, 3 = IQ4_NL.</summary>
    public uint Kind { get; }
    public long Rows { get; }
    public int RowDim { get; }
    public uint RowBytes { get; }
    /// <summary>Table rows per chunk buffer (the last chunk may hold fewer).</summary>
    public uint RowsPerChunk { get; }
    /// <summary>Device bytes held (the table's packed bytes plus uint padding).</summary>
    public long Bytes { get; }

    private VulkanQwen4ExpPleTable(VulkanDevice.Buffer[] chunks, uint kind, long rows, int rowDim, uint rowBytes, uint rowsPerChunk, long bytes)
    {
        _chunks = chunks; Kind = kind; Rows = rows; RowDim = rowDim; RowBytes = rowBytes; RowsPerChunk = rowsPerChunk; Bytes = bytes;
    }

    /// <summary>Why a table of this type / size cannot be gathered on the device; null when it can.</summary>
    public static string? Unsupported(QuantizationType qt, int rowDim, long rows, ulong maxStorageBufferRange)
    {
        uint? kind = KindOf(qt);
        if (kind is null) return $"the table type {qt} has no device gather kernel (F32, F16, BF16, IQ4_NL only)";
        if (qt == QuantizationType.IQ4_NL && rowDim % 32 != 0) return $"IQ4_NL rows of {rowDim} elements are not a whole number of 32-element blocks";
        long rowBytes = Dequantize.RowByteSize(rowDim, qt);
        long rpc = PlanRowsPerChunk(rowBytes, maxStorageBufferRange);
        if (rpc < 1) return "a table row does not fit one storage buffer";
        long chunks = (rows + rpc - 1) / rpc;
        if (chunks > MaxChunks) return $"the table needs {chunks} chunks of {rpc} rows, the gather shader binds {MaxChunks}";
        return null;
    }

    private static uint? KindOf(QuantizationType qt) => qt switch
    {
        QuantizationType.F32 => 0u, QuantizationType.F16 => 1u, QuantizationType.BF16 => 2u, QuantizationType.IQ4_NL => 3u, _ => null,
    };

    /// <summary>Largest row count per chunk: byte offsets inside a chunk stay below 2^31 (the shader indexes with uint words) and inside the storage-buffer range.</summary>
    private static long PlanRowsPerChunk(long rowBytes, ulong maxStorageBufferRange)
    {
        ulong cap = 1UL << 31;
        if (maxStorageBufferRange != 0 && maxStorageBufferRange < cap) cap = maxStorageBufferRange;
        return (long)(cap / (ulong)rowBytes);
    }

    /// <summary>Uploads the table's packed bytes as row chunks. Throws when <see cref="Unsupported"/> would return a reason.</summary>
    public static unsafe VulkanQwen4ExpPleTable Upload(VulkanDevice device, nint src, QuantizationType qt, int rowDim, long rows)
    {
        string? why = Unsupported(qt, rowDim, rows, device.MaxStorageBufferRange);
        if (why is not null) throw new NotSupportedException(why);
        long rowBytes = Dequantize.RowByteSize(rowDim, qt);
        long rpc = PlanRowsPerChunk(rowBytes, device.MaxStorageBufferRange);
        int count = (int)((rows + rpc - 1) / rpc);
        var chunks = new VulkanDevice.Buffer[count];
        long total = 0;
        using var staging = VulkanStagingBuffer.Create(device, 64L << 20);
        try
        {
            for (int c = 0; c < count; c++)
            {
                long first = c * rpc, n = Math.Min(rpc, rows - first);
                chunks[c] = VulkanWeights.AllocateAndUploadPacked(device, staging, src + (nint)(first * rowBytes), n * rowBytes);
                total += chunks[c].Size;
            }
        }
        catch
        {
            foreach (var b in chunks) b?.Dispose();
            throw;
        }
        return new VulkanQwen4ExpPleTable(chunks, KindOf(qt)!.Value, rows, rowDim, (uint)rowBytes, (uint)rpc, total);
    }

    /// <summary>Chunk <paramref name="i"/>, or chunk 0 for an unused binding slot.</summary>
    public VulkanDevice.Buffer Chunk(int i) => _chunks[i < _chunks.Length ? i : 0];

    public void Dispose() { foreach (var b in _chunks) b.Dispose(); }
}

/// <summary>Per-sequence device state of the PLE conv history (#2239): a ping-pong pair of <c>[(K-1)*dilation, hc*hidden]</c> F16 buffers.</summary>
internal sealed class VulkanQwen4ExpPleSeqState : IDisposable
{
    public VulkanDevice.Buffer A { get; }
    public VulkanDevice.Buffer B { get; }
    /// <summary>0 = <see cref="A"/> holds the live history, 1 = <see cref="B"/>.</summary>
    public int Cur { get; set; }
    /// <summary>True until both buffers were zero-filled on the GPU (start of sequence).</summary>
    public bool NeedsZero { get; set; } = true;
    public VulkanDevice.Buffer Live => Cur == 0 ? A : B;
    public VulkanDevice.Buffer Other => Cur == 0 ? B : A;

    public VulkanQwen4ExpPleSeqState(VulkanDevice device, long bytes) { A = device.Allocate(bytes); B = device.Allocate(bytes); }
    public void Dispose() { A.Dispose(); B.Dispose(); }
}

/// <summary>
/// Device side of the whole qwen4exp n-gram branch (#2239): hash + table gather + dequant (<c>q4e_ple_gather</c>), the residual-dependent step
/// (<c>q4e_ple_apply_a</c> norms + gate, <c>q4e_ple_apply_b</c> dilated conv + residual add) and the conv-history advance (<c>q4e_ple_hist</c>),
/// recorded straight into the forward's command buffer: no download, no host step, no upload. The key / value projections stay
/// <see cref="VulkanQwen4ExpPleGpu"/>'s. Token ids (with the carried hash window) are uploaded once per forward.
/// </summary>
internal sealed class VulkanQwen4ExpPleDevice : IDisposable
{
    private sealed class Pipe : IDisposable
    {
        private readonly VulkanDevice _device;
        private readonly VulkanModule _module;
        private readonly ComputePipeline _pipeline;
        private readonly nint _pool;
        private readonly DescriptorSetCache _cache;
        private readonly int _pushBytes, _buffers;

        public Pipe(VulkanDevice device, string spvDir, string name, int buffers, int pushWords)
        {
            _device = device; _buffers = buffers; _pushBytes = pushWords * 4;
            string path = Path.Combine(spvDir, name + ".spv");
            if (!File.Exists(path)) throw new FileNotFoundException($"Vulkan SPIR-V not found: {path}. Run native/vulkan/build.ps1.");
            _module = VulkanModule.LoadFromFile(device, path);
            try
            {
                Span<VkDescriptorBinding> bindings = stackalloc VkDescriptorBinding[buffers];
                for (uint i = 0; i < buffers; i++) bindings[(int)i] = new VkDescriptorBinding(i);
                _pipeline = _module.CreateComputePipeline("main", bindings, (uint)_pushBytes);
            }
            catch { _module.Dispose(); throw; }
            _pool = KernelSupport.CreateDescriptorPool(device, (uint)buffers);
            _cache = new DescriptorSetCache(device, _pool, _pipeline, buffersPerSet: buffers);
        }

        public void Reset() => _cache.Reset();

        public unsafe void Record(nint cmd, ReadOnlySpan<nint> buffers, ReadOnlySpan<uint> push, uint gx, uint gy)
        {
            nint set = _cache.GetOrCreate(buffers);
            VulkanApi.vkCmdBindPipeline(cmd, VkPipelineBindPoint.Compute, _pipeline.Pipeline);
            VulkanApi.vkCmdBindDescriptorSets(cmd, VkPipelineBindPoint.Compute, _pipeline.Layout, 0, 1, set, 0, 0);
            fixed (uint* p = push)
                VulkanApi.vkCmdPushConstants(cmd, _pipeline.Layout, VkShaderStageFlags.Compute, 0, (uint)_pushBytes, (nint)p);
            VulkanApi.vkCmdDispatch(cmd, gx, gy, 1);
        }

        public void Dispose()
        {
            if (_pool != 0) VulkanApi.vkDestroyDescriptorPool(_device.Handle, _pool, 0);
            _pipeline.Dispose(); _module.Dispose();
        }
    }

    private readonly VulkanDevice _device;
    private readonly Pipe _gather, _applyA, _applyB, _hist;
    private readonly VulkanQwen4ExpPleTable _table;
    private readonly VulkanDevice.Buffer _par, _gamma, _tap;
    private VulkanDevice.Buffer _ids = null!, _normed = null!, _gate = null!;
    private readonly int _numHeads, _headsPerNgram, _eos, _hc, _hidden, _row, _kernel, _dilation, _rowDim;
    private readonly float _eps;
    private int _maxRows;

    /// <summary>Rows of conv history, <c>(kernel-1)*dilation</c>.</summary>
    public int HistRows { get; }
    /// <summary>Bytes of one sequence's conv history buffer.</summary>
    public long HistBytes => (long)HistRows * _row * 2;
    /// <summary>The device table (bytes held, kind, chunking).</summary>
    public VulkanQwen4ExpPleTable Table => _table;

    /// <summary>Test hook: sequence-state device buffers this object has handed out.</summary>
    public int StatesCreated { get; private set; }

    /// <summary>Why the branch cannot run on the device (a shape the shaders do not cover); null when it can.</summary>
    public static string? Unsupported(Qwen4ExpPleBranch ple, VulkanDevice device)
    {
        if (ple.NgramSize != 3) return $"n-gram order {ple.NgramSize} (the device hash is the 3-gram form)";
        if (ple.Hidden % 2 != 0) return "odd hidden size";
        for (int h = 0; h < ple.NumHeads; h++)
        {
            long off = ple.HeadOffsets[h], voc = ple.HeadVocabSizes[h];
            if (voc <= 0 || voc >= (1L << 31) || off < 0 || off + voc > uint.MaxValue) return $"head {h} range [{off}, {off + voc}) does not fit 32-bit rows";
        }
        return VulkanQwen4ExpPleTable.Unsupported(ple.TableQuantType, ple.RowDim, ple.TableRows, device.MaxStorageBufferRange);
    }

    public VulkanQwen4ExpPleDevice(VulkanDevice device, string spvDir, Qwen4ExpPleBranch ple, VulkanQwen4ExpPleTable table, int maxRows)
    {
        _device = device; _table = table;
        _numHeads = ple.NumHeads; _headsPerNgram = ple.HeadsPerNgram; _eos = ple.EosTokenId; _hc = ple.Hc; _hidden = ple.Hidden; _row = _hc * _hidden;
        _kernel = ple.ConvKernel; _dilation = ple.NgramSize; _rowDim = ple.RowDim; _eps = ple.Eps;
        HistRows = (_kernel - 1) * _dilation;
        _gather = new Pipe(device, spvDir, "q4e_ple_gather", 9, 8);
        _applyA = new Pipe(device, spvDir, "q4e_ple_apply_a", 6, 4);
        _applyB = new Pipe(device, spvDir, "q4e_ple_apply_b", 6, 6);
        _hist = new Pipe(device, spvDir, "q4e_ple_hist", 3, 3);

        // hash constants: [m0 lo/hi, m1 lo/hi, m2 lo/hi | offsets | vocabs | 2^64 mod vocab]
        var par = new uint[6 + 3 * _numHeads];
        for (int i = 0; i < 3; i++) { ulong m = unchecked((ulong)ple.Multipliers[i]); par[2 * i] = (uint)m; par[2 * i + 1] = (uint)(m >> 32); }
        if (VulkanQwen4ExpTransformerModel.PleDeviceMutant == VulkanQwen4ExpTransformerModel.PleDevMutant.WrongSeed) par[0] += 2;   // mutant: a wrong hash multiplier on the device only
        for (int h = 0; h < _numHeads; h++)
        {
            par[6 + h] = checked((uint)ple.HeadOffsets[h]) + (VulkanQwen4ExpTransformerModel.PleDeviceMutant == VulkanQwen4ExpTransformerModel.PleDevMutant.WrongRow && h == 3 ? 1u : 0u);
            par[6 + _numHeads + h] = checked((uint)ple.HeadVocabSizes[h]);
            par[6 + 2 * _numHeads + h] = (uint)((BigInteger.One << 64) % ple.HeadVocabSizes[h]);
        }
        _par = device.Allocate(par.Length * 4L);
        device.Upload(System.Runtime.InteropServices.MemoryMarshal.AsBytes(par.AsSpan()), _par);
        var g = new float[3 * _row];
        ple.NormKey.CopyTo(g, 0); ple.NormQuery.CopyTo(g, _row); ple.NormConv.CopyTo(g, 2 * _row);
        _gamma = device.Allocate(g.Length * 4L); device.Upload(g, _gamma);
        _tap = device.Allocate(ple.ConvTapMajor.Length * 4L); device.Upload(ple.ConvTapMajor, _tap);
        AllocateRows(maxRows);
    }

    private void AllocateRows(int maxRows)
    {
        _maxRows = maxRows;
        _ids = _device.Allocate((long)(2 + maxRows) * 4);
        _normed = _device.Allocate((long)maxRows * _row * 2);
        _gate = _device.Allocate((long)maxRows * _hc * 4);
    }

    /// <summary>Bytes of per-row scratch (ids, F16 normed rows, gates) per planned row.</summary>
    public long RowBytes => 4L + (long)_row * 2 + _hc * 4L;

    /// <summary>Re-creates the row scratch for <paramref name="maxRows"/> rows (load time only); drop the descriptor caches afterwards.</summary>
    public void GrowRows(int maxRows)
    {
        if (maxRows <= _maxRows) return;
        _ids.Dispose(); _normed.Dispose(); _gate.Dispose();
        AllocateRows(maxRows);
        InvalidateDescriptorCache();
    }

    public void InvalidateDescriptorCache() { _gather.Reset(); _applyA.Reset(); _applyB.Reset(); _hist.Reset(); }

    /// <summary>Allocates the conv history of one sequence.</summary>
    public VulkanQwen4ExpPleSeqState CreateSeqState() { StatesCreated++; return new VulkanQwen4ExpPleSeqState(_device, HistBytes); }

    /// <summary>Uploads the hash window and token ids of this forward (the ONLY host-to-device PLE traffic besides the one-off constants).</summary>
    public void UploadIds(ReadOnlySpan<int> window, ReadOnlySpan<int> tokens)
    {
        int[] ids = System.Buffers.ArrayPool<int>.Shared.Rent(window.Length + tokens.Length);
        try
        {
            window.CopyTo(ids); tokens.CopyTo(ids.AsSpan(window.Length));
            _device.Upload(System.Runtime.InteropServices.MemoryMarshal.AsBytes(ids.AsSpan(0, window.Length + tokens.Length)), _ids);
        }
        finally { System.Buffers.ArrayPool<int>.Shared.Return(ids); }
    }

    /// <summary>Records the hash + gather + dequant of <paramref name="rows"/> tokens into <paramref name="emb"/> (the projection input).</summary>
    public void RecordGather(nint cmd, VulkanDevice.Buffer emb, int rows)
    {
        Span<nint> b = stackalloc nint[9];
        b[0] = _ids.Handle; b[1] = _par.Handle; b[2] = emb.Handle;
        for (int c = 0; c < VulkanQwen4ExpPleTable.MaxChunks; c++) b[3 + c] = _table.Chunk(c).Handle;
        Span<uint> pc = stackalloc uint[8]
        {
            (uint)rows, (uint)_rowDim, (uint)_numHeads, (uint)_headsPerNgram, (uint)_eos, _table.RowsPerChunk, _table.Kind, _table.RowBytes,
        };
        _gather.Record(cmd, b, pc, (uint)_numHeads, (uint)rows);
    }

    /// <summary>
    /// Records the residual-dependent step on <paramref name="res"/> in place: part A, part B, then the history advance into the state's other buffer
    /// (the live pointer flips). The caller puts compute barriers between the stages through <paramref name="barrier"/>.
    /// </summary>
    public void RecordApply(nint cmd, Action barrier, VulkanDevice.Buffer res, VulkanDevice.Buffer key, VulkanDevice.Buffer value,
                            VulkanQwen4ExpPleSeqState st, int rows)
    {
        Span<nint> a = stackalloc nint[6] { key.Handle, res.Handle, value.Handle, _gamma.Handle, _normed.Handle, _gate.Handle };
        Span<uint> pa = stackalloc uint[4] { (uint)_hc, (uint)_hidden, (uint)rows, BitConverter.SingleToUInt32Bits(_eps) };
        _applyA.Record(cmd, a, pa, (uint)_hc, (uint)rows);
        barrier();
        Span<nint> bb = stackalloc nint[6] { res.Handle, value.Handle, _gate.Handle, _normed.Handle, st.Live.Handle, _tap.Handle };
        Span<uint> pb = stackalloc uint[6] { (uint)_hc, (uint)_hidden, (uint)rows, (uint)_kernel, (uint)_dilation, (uint)HistRows };
        _applyB.Record(cmd, bb, pb, (uint)((_row / 2 + 255) / 256), (uint)rows);
        barrier();
        RecordHistory(cmd, st.Live, st.Other, rows);
        st.Cur ^= 1;
    }

    /// <summary>Records <c>dst = rows [shift, shift+HistRows) of [src ; normed]</c>: the advance (<paramref name="shift"/> = rows of the chunk) or a rollback (<c>row + 1</c>).</summary>
    public void RecordHistory(nint cmd, VulkanDevice.Buffer src, VulkanDevice.Buffer dst, int shift)
    {
        Span<nint> b = stackalloc nint[3] { src.Handle, _normed.Handle, dst.Handle };
        Span<uint> pc = stackalloc uint[3] { (uint)(_row / 2), (uint)HistRows, (uint)shift };
        _hist.Record(cmd, b, pc, (uint)((_row / 2 + 255) / 256), (uint)HistRows);
    }

    /// <summary>Records the zero-fill of a fresh / reset sequence's history buffers (both of the ping-pong pair).</summary>
    public static void RecordZero(nint cmd, VulkanQwen4ExpPleSeqState st)
    {
        VulkanApi.vkCmdFillBuffer(cmd, st.A.Handle, 0, (ulong)st.A.Size, 0);
        VulkanApi.vkCmdFillBuffer(cmd, st.B.Handle, 0, (ulong)st.B.Size, 0);
        st.NeedsZero = false;
    }

    public void Dispose()
    {
        _gather.Dispose(); _applyA.Dispose(); _applyB.Dispose(); _hist.Dispose();
        _table.Dispose(); _par.Dispose(); _gamma.Dispose(); _tap.Dispose(); _ids.Dispose(); _normed.Dispose(); _gate.Dispose();
    }
}
