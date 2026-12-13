using System.Numerics;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Vulkan.Interop;
using DotLLM.Vulkan.Kernels;

namespace DotLLM.Vulkan;

/// <summary>Storage of the PLE dilated-conv input and its history on the device (#2239): F32 (default, signed-off rule-1 exception, PRECISION.md E23), or the opt-ins F16, BF16, int8 with one F32 scale per (row, stream) group.</summary>
public enum PleConvFormat
{
    /// <summary>Half precision pairs.</summary>
    F16 = 0,
    /// <summary>Brain-float pairs.</summary>
    Bf16 = 1,
    /// <summary>Signed 8-bit with a scale per (row, stream) group of the hidden width.</summary>
    Q8 = 2,
    /// <summary>Single precision, one word per element (the default; a narrow <c>DOTLLM_VK_Q4E_PLE_CONV</c> at startup sizes the buffers too small for it).</summary>
    F32 = 3,
}

/// <summary>Per-sequence device state of the PLE conv history (#2239): a ping-pong pair of <c>[(K-1)*dilation, hc*hidden]</c> buffers in the sequence's <see cref="Fmt"/>.</summary>
internal sealed class VulkanQwen4ExpPleSeqState : IDisposable
{
    public VulkanDevice.Buffer A { get; }
    public VulkanDevice.Buffer B { get; }
    /// <summary>0 = <see cref="A"/> holds the live history, 1 = <see cref="B"/>.</summary>
    public int Cur { get; set; }
    /// <summary>The conv storage format this sequence runs (fixed at its first forward: the history is stored in it).</summary>
    public PleConvFormat Fmt { get; set; }
    /// <summary>True until both buffers were zero-filled on the GPU (start of sequence).</summary>
    public bool NeedsZero { get; set; } = true;
    public VulkanDevice.Buffer Live => Cur == 0 ? A : B;
    public VulkanDevice.Buffer Other => Cur == 0 ? B : A;

    public VulkanQwen4ExpPleSeqState(VulkanDevice device, long bytes) { A = device.Allocate(bytes); B = device.Allocate(bytes); }
    public void Dispose() { A.Dispose(); B.Dispose(); }
}

/// <summary>
/// Device side of the qwen4exp n-gram (PLE) branch (#2239), llama.cpp style: the host hashes the token ids BEFORE the forward and copies only the needed table rows in their
/// PACKED form out of the GGUF mapping (<see cref="Qwen4ExpPleBranch.GatherRawRows"/>: no dequant, no table residency, no pinned table); those rows are uploaded with the forward and
/// the device does the rest inside the command buffer: row dequant (<c>q4e_ple_gather</c>), both projections (<see cref="VulkanQwen4ExpPleGpu"/>), norms + gate
/// (<c>q4e_ple_apply_a</c>), dilated conv + residual add (<c>q4e_ple_apply_b</c>) and the conv-history advance (<c>q4e_ple_hist</c>). No download, no mid-forward host step.
/// </summary>
/// <remarks>Per-forward host-to-device bytes (rule 3: this IS a host bounce, of the gathered rows only): <see cref="RowBytesPerToken"/> per token (1152 B on Qwen4-35B-A3B: 16 heads x 72 B IQ4_NL).</remarks>
internal sealed class VulkanQwen4ExpPleDevice : IDisposable
{
    private sealed class Pipe : IDisposable
    {
        private readonly VulkanDevice _device;
        private readonly VulkanModule _module;
        private readonly ComputePipeline _pipeline;
        private readonly nint _pool;
        private readonly DescriptorSetCache _cache;
        private readonly int _pushBytes;

        public Pipe(VulkanDevice device, string spvDir, string name, int buffers, int pushWords)
        {
            _device = device; _pushBytes = pushWords * 4;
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
    private readonly Pipe _dequant, _applyA, _applyB, _hist;
    private readonly VulkanDevice.Buffer _gamma, _tap;
    private VulkanDevice.Buffer _rows = null!, _normed = null!, _gate = null!;
    private readonly int _numHeads, _hc, _hidden, _row, _kernel, _dilation, _rowDim;
    private readonly uint _kind;
    private readonly float _eps;
    private int _maxRows;

    /// <summary>Rows of conv history, <c>(kernel-1)*dilation</c>.</summary>
    public int HistRows { get; }
    /// <summary>Bytes of one sequence's conv history buffer.</summary>
    public long HistBytes => (long)HistRows * _row * ElemBytes + (long)HistRows * _hc * 4;   // data region sized for the widest enabled format + per-(row, stream) scales (int8 only)
    /// <summary>Bytes per element of the widest conv storage this process can run: 4 by default (F32), 2 only when a narrow <c>DOTLLM_VK_Q4E_PLE_CONV</c> (f16 / bf16 / q8) was set at startup.</summary>
    public static int ElemBytes => VulkanQwen4ExpTransformerModel.PleConvWide ? 4 : 2;
    /// <summary>Packed table bytes copied to the device per token (<c>numHeads * rowBytes</c>).</summary>
    public long RowBytesPerToken { get; }
    /// <summary>Packed bytes of one table row.</summary>
    public long TableRowBytes { get; }

    /// <summary>Why the branch cannot run on the device (a shape the shaders do not cover); null when it can.</summary>
    public static string? Unsupported(Qwen4ExpPleBranch ple)
    {
        if (KindOf(ple.TableQuantType) is null) return $"the table type {ple.TableQuantType} has no device row decoder (F32, F16, BF16, IQ4_NL only)";
        if (ple.Hidden % 2 != 0) return "odd hidden size";
        if (VulkanQwen4ExpTransformerModel.PleConvStorage == PleConvFormat.Q8 && ple.Hidden % 4 != 0) return "the int8 conv storage packs four values per word: hidden % 4 != 0";
        if (ple.TableQuantType == QuantizationType.IQ4_NL && ple.RowDim % 32 != 0) return "IQ4_NL rows are not a whole number of 32-element blocks";
        return null;
    }

    private static uint? KindOf(QuantizationType qt) => qt switch
    {
        QuantizationType.F32 => 0u, QuantizationType.F16 => 1u, QuantizationType.BF16 => 2u, QuantizationType.IQ4_NL => 3u, _ => null,
    };

    public VulkanQwen4ExpPleDevice(VulkanDevice device, string spvDir, Qwen4ExpPleBranch ple, int maxRows)
    {
        _device = device;
        _numHeads = ple.NumHeads; _hc = ple.Hc; _hidden = ple.Hidden; _row = _hc * _hidden;
        _kernel = ple.ConvKernel; _dilation = ple.NgramSize; _rowDim = ple.RowDim; _eps = ple.Eps;
        _kind = KindOf(ple.TableQuantType)!.Value;
        TableRowBytes = Dequantize.RowByteSize(ple.RowDim, ple.TableQuantType);
        RowBytesPerToken = TableRowBytes * _numHeads;
        HistRows = (_kernel - 1) * _dilation;
        _dequant = new Pipe(device, spvDir, "q4e_ple_gather", 2, 4);
        _applyA = new Pipe(device, spvDir, "q4e_ple_apply_a", 6, 6);
        _applyB = new Pipe(device, spvDir, "q4e_ple_apply_b", 6, 9);
        _hist = new Pipe(device, spvDir, "q4e_ple_hist", 3, 7);
        var g = new float[3 * _row];
        ple.NormKey.CopyTo(g, 0); ple.NormQuery.CopyTo(g, _row); ple.NormConv.CopyTo(g, 2 * _row);
        _gamma = device.Allocate(g.Length * 4L); device.Upload(g, _gamma);
        _tap = device.Allocate(ple.ConvTapMajor.Length * 4L); device.Upload(ple.ConvTapMajor, _tap);
        AllocateRows(maxRows);
    }

    private void AllocateRows(int maxRows)
    {
        _maxRows = maxRows;
        _rows = _device.Allocate(Math.Max(16, RowBytesPerToken * maxRows));
        _normed = _device.Allocate((long)maxRows * _row * ElemBytes + (long)maxRows * _hc * 4);
        _gate = _device.Allocate((long)maxRows * _hc * 4);
    }

    /// <summary>Bytes of per-row scratch (packed rows, normed rows at <see cref="ElemBytes"/>, gates) per planned row.</summary>
    public long RowBytes => RowBytesPerToken + (long)_row * ElemBytes + _hc * 8L;

    /// <summary>Re-creates the row scratch for <paramref name="maxRows"/> rows (load time only); drop the descriptor caches afterwards.</summary>
    public void GrowRows(int maxRows)
    {
        if (maxRows <= _maxRows) return;
        _rows.Dispose(); _normed.Dispose(); _gate.Dispose();
        AllocateRows(maxRows);
        InvalidateDescriptorCache();
    }

    public void InvalidateDescriptorCache() { _dequant.Reset(); _applyA.Reset(); _applyB.Reset(); _hist.Reset(); }

    /// <summary>Allocates the conv history of one sequence.</summary>
    public VulkanQwen4ExpPleSeqState CreateSeqState() => new(_device, HistBytes);

    /// <summary>Uploads the packed rows gathered on the host for this forward (<see cref="RowBytesPerToken"/> per token).</summary>
    public void UploadRows(ReadOnlySpan<byte> packedRows) => _device.Upload(packedRows, _rows);

    /// <summary>Records the dequant of <paramref name="tokens"/> tokens' packed rows into <paramref name="emb"/> (the projection input).</summary>
    public void RecordDequant(nint cmd, VulkanDevice.Buffer emb, int tokens)
    {
        Span<nint> b = stackalloc nint[2] { _rows.Handle, emb.Handle };
        Span<uint> pc = stackalloc uint[4] { (uint)_rowDim, (uint)TableRowBytes, _kind, 0 };
        _dequant.Record(cmd, b, pc, (uint)(tokens * _numHeads), 1);
    }

    /// <summary>
    /// Records the residual-dependent step on <paramref name="res"/> in place: part A, part B, then the history advance into the state's other buffer
    /// (the live pointer flips). The caller puts compute barriers between the stages through <paramref name="barrier"/>.
    /// </summary>
    public void RecordApply(nint cmd, Action barrier, VulkanDevice.Buffer res, VulkanDevice.Buffer key, VulkanDevice.Buffer value,
                            VulkanQwen4ExpPleSeqState st, int rows)
    {
        Span<nint> a = stackalloc nint[6] { key.Handle, res.Handle, value.Handle, _gamma.Handle, _normed.Handle, _gate.Handle };
        Span<uint> pa = stackalloc uint[6] { (uint)_hc, (uint)_hidden, (uint)rows, BitConverter.SingleToUInt32Bits(_eps), (uint)st.Fmt, NormScaleBase };
        _applyA.Record(cmd, a, pa, (uint)_hc, (uint)rows);
        barrier();
        Span<nint> bb = stackalloc nint[6] { res.Handle, value.Handle, _gate.Handle, _normed.Handle, st.Live.Handle, _tap.Handle };
        Span<uint> pb = stackalloc uint[9] { (uint)_hc, (uint)_hidden, (uint)rows, (uint)_kernel, (uint)(VulkanQwen4ExpTransformerModel.PleDeviceMutant == VulkanQwen4ExpTransformerModel.PleDevMutant.WrongTap ? _dilation - 1 : _dilation), (uint)HistRows, (uint)st.Fmt, NormScaleBase, HistScaleBase };
        _applyB.Record(cmd, bb, pb, (uint)((_row / 2 + 255) / 256), (uint)rows);
        barrier();
        RecordHistory(cmd, st.Live, st.Other, rows, st.Fmt);
        if (VulkanQwen4ExpTransformerModel.PleDeviceMutant != VulkanQwen4ExpTransformerModel.PleDevMutant.SkipFlip) st.Cur ^= 1;   // mutant: the ping-pong never flips
    }

    /// <summary>The history shift of a rollback to "after verify row <paramref name="row"/>" (<c>row + 1</c>; one test mutant uses <c>row</c>).</summary>
    public static int RestoreShift(int row) => VulkanQwen4ExpTransformerModel.PleDeviceMutant == VulkanQwen4ExpTransformerModel.PleDevMutant.RestoreShiftOff ? row : row + 1;

    private uint NormScaleBase => (uint)((long)_maxRows * _row * ElemBytes / 4);
    private uint HistScaleBase => (uint)((long)HistRows * _row * ElemBytes / 4);

    /// <summary>Records <c>dst = rows [shift, shift+HistRows) of [src ; normed]</c>: the advance (<paramref name="shift"/> = rows of the chunk) or a rollback (<c>row + 1</c>).</summary>
    public void RecordHistory(nint cmd, VulkanDevice.Buffer src, VulkanDevice.Buffer dst, int shift, PleConvFormat fmt)
    {
        Span<nint> b = stackalloc nint[3] { src.Handle, _normed.Handle, dst.Handle };
        uint words = (uint)(fmt == PleConvFormat.F32 ? _row : fmt == PleConvFormat.Q8 ? _row / 4 : _row / 2);
        Span<uint> pc = stackalloc uint[7] { words, (uint)HistRows, (uint)shift, (uint)fmt, (uint)_hc, HistScaleBase, NormScaleBase };
        _hist.Record(cmd, b, pc, (uint)((Math.Max(words, (uint)_hc) + 255) / 256), (uint)HistRows);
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
        _dequant.Dispose(); _applyA.Dispose(); _applyB.Dispose(); _hist.Dispose();
        _gamma.Dispose(); _tap.Dispose(); _rows.Dispose(); _normed.Dispose(); _gate.Dispose();
    }
}
