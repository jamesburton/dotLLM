using System.Numerics.Tensors;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures.DFlash;

namespace DotLLM.Cuda;

/// <summary>The pieces of a CUDA trunk the DFlash drafter backend runs on: its stream, kernels, and a fallback F32-in / F32-out projection for weight types without a multi-row K-quant GEMV.</summary>
internal interface ICudaDFlashHost
{
    /// <summary>The trunk's stream.</summary>
    CudaStream Stream { get; }

    /// <summary>The trunk's kernels.</summary>
    CudaKernels Kernels { get; }

    /// <summary><c>y[rows, m] = x[rows, k] . w^T</c> on F32 rows with a device weight of <paramref name="qt"/>, in place of the stored blocks where the trunk can.</summary>
    void DFlashGemm(nint weight, QuantizationType qt, nint x, nint y, int m, int k, int rows);
}

/// <summary>
/// The DFlash drafter on this model's device and stream (issue #1175). Weights are uploaded as stored and run through the
/// trunk's own projection dispatcher one row at a time (the quantised GEMV: no F16 expansion of the drafter's weights);
/// norms, RoPE, SwiGLU and adds reuse the trunk's kernels; the convolution and the ring attention are
/// <c>dflash_f32.ptx</c>.
/// </summary>
internal sealed unsafe class CudaDFlashBackend(ICudaDFlashHost m, CudaDFlashKernels k) : IDFlashBackend
{
    private readonly Dictionary<nint, nint> _weights = new();                          // host mmap ptr -> device
    private readonly Dictionary<float[], nint> _vec32 = new(ReferenceEqualityComparer.Instance);
    private readonly List<nint> _owned = [];
    private DFlashDrafter _d = null!;
    private nint _positions;          // device int[cap]
    private int _positionsCap;
    private int _uploadedFirst = -1, _uploadedRows;
    private nint _stage;              // pinned F32 staging for tap uploads
    private long _stageFloats;

    /// <summary>Device bytes held by the drafter's weights.</summary>
    public long WeightBytes { get; private set; }

    public void Bind(DFlashDrafter drafter)
    {
        _d = drafter;
        foreach (var w in drafter.DeviceMatrices)
        {
            if (_weights.ContainsKey(w.Ptr)) continue;
            long bytes = Dequantize.RowByteSize(w.In, w.Qt) * w.Out;
            nint dev = Upload((void*)w.Ptr, bytes);
            _weights[w.Ptr] = dev;
            WeightBytes += bytes;
        }
        foreach (var v in drafter.DeviceVectors)
        {
            fixed (float* p = v) _vec32[v] = Upload(p, (long)v.Length * sizeof(float));
        }
    }

    private nint Upload(void* src, long bytes)
    {
        CudaDriverApi.cuMemAlloc_v2(out nint dev, (nuint)bytes).ThrowOnError();
        _owned.Add(dev);
        CudaDriverApi.cuMemcpyHtoD_v2(dev, (nint)src, (nuint)bytes).ThrowOnError();
        return dev;
    }

    public nint Alloc(long floats)
    {
        CudaDriverApi.cuMemAlloc_v2(out nint dev, (nuint)(Math.Max(floats, 1) * sizeof(float))).ThrowOnError();
        return dev;
    }

    public nint AllocHalf(long halves)
    {
        CudaDriverApi.cuMemAlloc_v2(out nint dev, (nuint)(Math.Max(halves, 1) * sizeof(ushort))).ThrowOnError();
        CudaDriverApi.cuMemsetD8_v2(dev, 0, (nuint)(Math.Max(halves, 1) * sizeof(ushort))).ThrowOnError();
        return dev;
    }

    public void Free(nint buffer) { if (buffer != 0) CudaDriverApi.cuMemFree_v2(buffer); }

    public void Download(nint src, float* dst, int count)
    {
        m.Stream.Synchronize();
        CudaDriverApi.cuMemcpyDtoH_v2((nint)dst, src, (nuint)((long)count * sizeof(float))).ThrowOnError();
    }

    public void LoadTaps(Half* taps, int count, nint dst)
    {
        if (_stageFloats < count)
        {
            if (_stage != 0) { m.Stream.Synchronize(); CudaDriverApi.cuMemFreeHost(_stage); }
            CudaDriverApi.cuMemHostAlloc(out _stage, (nuint)((long)count * sizeof(float)), 0).ThrowOnError();
            _stageFloats = count;
        }
        m.Stream.Synchronize();   // the previous chunk's upload may still read the staging rows
        TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>(taps, count), new Span<float>((void*)_stage, count));
        CudaDriverApi.cuMemcpyHtoDAsync_v2(dst, _stage, (nuint)((long)count * sizeof(float)), m.Stream.Handle).ThrowOnError();
    }

    public void Gemm(in DFlashDrafter.Matrix w, nint x, nint y, int rows)
    {
        if (w.Scale != 1f)
            throw new NotSupportedException("The CUDA DFlash drafter does not apply per-tensor weight scales (X.scale) yet.");
        nint dev = _weights[w.Ptr];
        long xRow = (long)w.In * sizeof(float), yRow = (long)w.Out * sizeof(float);
        if (CudaDFlashKernels.HasGemvMulti(w.Qt))
        {
            // K-quants and the 16-bit types (BF16 / F16, widened in registers): every weight read once per 8 rows, straight from the stored bytes.
            for (int r = 0; r < rows; r += CudaDFlashKernels.MaxGemvColumns)
                k.LaunchGemvMulti(w.Qt, dev, x + (nint)(r * xRow), y + (nint)(r * yRow), w.Out, w.In,
                    Math.Min(CudaDFlashKernels.MaxGemvColumns, rows - r), m.Stream.Handle);
            return;
        }
        // Anything else one row at a time: the quantised GEMV reads the stored blocks directly, where a multi-row call
        // would dequantize the whole matrix to F16 first (#495).
        for (int r = 0; r < rows; r++)
            m.DFlashGemm(dev, w.Qt, x + (nint)(r * xRow), y + (nint)(r * yRow), w.Out, w.In, 1);
    }

    public void RmsNorm(nint src, nint dst, int rows, float[] weight)
        => m.Kernels.LaunchRmsNormF32(src, _vec32[weight], dst, weight.Length, _d.Eps, rows, m.Stream.Handle);

    public void NormRopeHeads(nint x, int heads, float[] norm, ReadOnlySpan<int> positions)
    {
        int rows = positions.Length;
        if (_positionsCap < rows)
        {
            if (_positions != 0) { m.Stream.Synchronize(); CudaDriverApi.cuMemFree_v2(_positions); }
            _uploadedFirst = -1;
            CudaDriverApi.cuMemAlloc_v2(out _positions, (nuint)(Math.Max(rows, 64) * sizeof(int))).ThrowOnError();
            _positionsCap = Math.Max(rows, 64);
        }
        // q and k of a block (and every layer) share the positions: upload once per distinct run.
        if (positions[0] != _uploadedFirst || rows != _uploadedRows || positions[rows - 1] != positions[0] + rows - 1)
        {
            fixed (int* p = positions)
                CudaDriverApi.cuMemcpyHtoD_v2(_positions, (nint)p, (nuint)(rows * sizeof(int))).ThrowOnError();
            bool contiguous = positions[rows - 1] == positions[0] + rows - 1;
            _uploadedFirst = contiguous ? positions[0] : -1;
            _uploadedRows = rows;
        }
        nint s = m.Stream.Handle;
        m.Kernels.LaunchPerHeadRmsNormF32(x, _vec32[norm],   // the kernel's weight is F32 despite the parameter name
            _d.Eps, heads, _d.HeadDim, rows, s);
        m.Kernels.LaunchRoPEF32PartialNeoX(x, x, _positions, rows, heads, 0, _d.HeadDim, _d.HeadDim / 2, _d.RopeTheta, s);
    }

    public void Conv(nint src, nint dyn, float[] baseKernel, int side, int rows, nint dst)
        => k.LaunchConv(src, dyn, _vec32[baseKernel], dst, rows, _d.HiddenSize, _d.ConvKernel, _d.ConvGroup, side, m.Stream.Handle);

    public void SwiGlu(nint gate, nint up, int n) => m.Kernels.LaunchSwiGLUF32(gate, up, gate, n, 1, m.Stream.Handle);

    public void Add(nint x, nint y, int n) => m.Kernels.LaunchAddF32(x, y, x, n, m.Stream.Handle);

    public void WriteRing(nint ringK, nint ringV, int capacity, ReadOnlySpan<int> positions, nint kRows, nint vRows)
    {
        int kvDim = _d.NumKvHeads * _d.HeadDim;
        long rowHalf = (long)kvDim * sizeof(ushort), rowF = (long)kvDim * sizeof(float);
        // Runs of consecutive slots convert in one launch.
        for (int i = 0; i < positions.Length;)
        {
            int slot = positions[i] % capacity, j = i + 1;
            while (j < positions.Length && positions[j] % capacity == slot + (j - i)) j++;
            int n = (j - i) * kvDim;
            m.Kernels.LaunchConvertF32ToF16(kRows + (nint)(i * rowF), ringK + (nint)(slot * rowHalf), n, m.Stream.Handle);
            m.Kernels.LaunchConvertF32ToF16(vRows + (nint)(i * rowF), ringV + (nint)(slot * rowHalf), n, m.Stream.Handle);
            i = j;
        }
    }

    public void Copy(nint src, nint dst, int floats)
        => CudaDriverApi.cuMemcpyDtoDAsync_v2(dst, src, (nuint)((long)floats * sizeof(float)), m.Stream.Handle).ThrowOnError();

    public void Attend(nint ringK, nint ringV, int capacity, int lo, int start, int b, nint q, nint kb, nint vb, nint output, float[]? sinks)
    {
        if (sinks is not null) throw new NotSupportedException("The CUDA DFlash drafter has no attention sinks yet.");
        k.LaunchAttention(q, kb, vb, ringK, ringV, output, b, _d.NumHeads, _d.NumKvHeads, _d.HeadDim,
            capacity, lo, start, _d.Window, 1f / MathF.Sqrt(_d.HeadDim), m.Stream.Handle);
    }

    public void Dispose()
    {
        m.Stream.Synchronize();
        foreach (nint p in _owned) CudaDriverApi.cuMemFree_v2(p);
        _owned.Clear();
        if (_positions != 0) CudaDriverApi.cuMemFree_v2(_positions);
        if (_stage != 0) CudaDriverApi.cuMemFreeHost(_stage);
        _positions = _stage = 0;
        k.Dispose();
    }
}
