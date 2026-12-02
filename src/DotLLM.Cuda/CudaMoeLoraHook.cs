using DotLLM.Core.Lora;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// Per-expert runtime LoRA for the CUDA routed-MoE path (#2108), the CUDA mirror of the CPU <c>MoeSwiGluMlp.ApplyLoraDelta</c>: for the expert being run, the
/// delta <c>y += scale * (x B^T) A^T</c> (scale <c>alpha / rank</c>) is added to that expert's gate / up GEMM output before SwiGLU and to its down GEMM output.
/// Factors are resident as F16 (<see cref="CudaLoraWeightsF16"/>, the #2101 staging); the sites of ONE expert projection are widened into a small F32
/// scratch right before two F32 cuBLAS GEMMs (F32 accumulate), because the MoE activations are F32. The packed expert weights are never touched or expanded.
/// A later change can swap the widen + two GEMMs for the fused low-rank kernel without changing this contract.
/// <b>Build-verified only on the dev host (no NVIDIA GPU); the CUDA tests listed in the PR must run on the RTX 3060.</b>
/// </summary>
public sealed unsafe class CudaMoeLoraHook : IDisposable
{
    /// <summary>Test seam (mutants), default none.</summary>
    public enum Mutant
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>Adds expert <c>(e + 1) % E</c>'s delta instead of expert <c>e</c>'s.</summary>
        WrongExpert,
        /// <summary>Drops the <c>alpha / rank</c> scale (applies it as 1).</summary>
        DropScale,
        /// <summary>Applies nothing.</summary>
        SkipAll,
        /// <summary>Swaps the site's input and output dims (invisible when hidden == expert intermediate).</summary>
        SwapDims,
    }

    private readonly CudaLoraWeightsF16 _weights;
    private readonly int _numExperts;
    private nint _tmp;                 // [rows, rank] F32
    private long _tmpFloats;
    private nint _widenA, _widenB;     // F32 widen scratch of ONE site's factors
    private long _widenFloats;
    private bool _disposed;

    /// <summary>The adapter this hook was staged from.</summary>
    public ILoraAdapter Source => _weights.Source;

    /// <summary>Layer whose experts the next <see cref="Apply"/> calls address (set by the model before each MoE layer).</summary>
    public int Layer { get; set; }

    /// <summary>Mutation for the test suite; <see cref="Mutant.None"/> in production.</summary>
    public Mutant Mutation { get; set; }

    /// <summary>Number of <see cref="Apply"/> calls that found a site and ran the delta (lets a test prove the hook was reached).</summary>
    public long AppliedSites { get; private set; }

    /// <summary>Resident device bytes of the staged F16 factors.</summary>
    public long DeviceBytes => _weights.DeviceBytes;

    /// <summary>Stages <paramref name="adapter"/> on the device as F16 factors.</summary>
    /// <param name="adapter">The adapter (every site must already be validated as a routed-expert site).</param>
    /// <param name="numExperts">Routed experts per layer.</param>
    public CudaMoeLoraHook(ILoraAdapter adapter, int numExperts)
    {
        _weights = CudaLoraWeightsF16.Stage(adapter);
        _numExperts = numExperts;
    }

    /// <summary>
    /// Adds the adapter's delta for expert <paramref name="expert"/>'s <paramref name="proj"/> (<c>gate_proj</c>, <c>up_proj</c> or <c>down_proj</c>) of
    /// <see cref="Layer"/> to <paramref name="y"/>, from the F32 input rows <paramref name="x"/> (<paramref name="rows"/> x in). No-op when the adapter does
    /// not target that site.
    /// </summary>
    /// <param name="cublas">cuBLAS handle.</param>
    /// <param name="kernels">Kernel launcher (F16 to F32 widen).</param>
    /// <param name="stream">Stream the base projection ran on; the delta is stream-ordered after it.</param>
    /// <param name="expert">Expert index within the layer.</param>
    /// <param name="proj">Projection kind.</param>
    /// <param name="x">Device F32 input rows.</param>
    /// <param name="y">Device F32 output rows to accumulate into.</param>
    /// <param name="rows">Row count (tokens routed to this expert).</param>
    public void Apply(nint cublas, CudaKernels kernels, nint stream, int expert, string proj, nint x, nint y, int rows)
    {
        if (Mutation == Mutant.SkipAll || rows <= 0) return;
        int e = Mutation == Mutant.WrongExpert ? (expert + 1) % _numExperts : expert;
        if (!_weights.TryGet(Layer, $"mlp.experts.{e}.{proj}", out nint a, out nint b, out int inDim, out int outDim)) return;
        int rank = _weights.Rank;
        EnsureScratch(rows, rank);
        float scale = Mutation == Mutant.DropScale ? 1f : _weights.Scale;
        // The widen always reads the staged factor's real extent (never past the F16 buffers); only the GEMM dims are swapped by the SwapDims mutant.
        kernels.LaunchConvertF16ToF32(b, _widenB, rank * inDim, stream);
        kernels.LaunchConvertF16ToF32(a, _widenA, outDim * rank, stream);
        if (Mutation == Mutant.SwapDims) (inDim, outDim) = (outDim, inDim);
        CudaGemm.LinearF32(cublas, x, _widenB, _tmp, rows, inDim, rank, stream);                 // tmp[rows, rank] = x B^T
        CudaGemm.LinearF32Accum(cublas, _tmp, _widenA, y, rows, rank, outDim, scale, stream);    // y += scale * tmp A^T
        AppliedSites++;
    }

    private void EnsureScratch(int rows, int rank)
    {
        long tmp = (long)rows * rank;
        if (_tmp == 0 || _tmpFloats < tmp)
        {
            if (_tmp != 0) CudaDriverApi.cuMemFree_v2(_tmp);
            CudaDriverApi.cuMemAlloc_v2(out _tmp, (nuint)(tmp * sizeof(float))).ThrowOnError();
            _tmpFloats = tmp;
        }
        long widen = (long)rank * _weights.MaxDim;
        if (_widenA == 0 || _widenFloats < widen)
        {
            if (_widenA != 0) { CudaDriverApi.cuMemFree_v2(_widenA); CudaDriverApi.cuMemFree_v2(_widenB); }
            CudaDriverApi.cuMemAlloc_v2(out _widenA, (nuint)(widen * sizeof(float))).ThrowOnError();
            CudaDriverApi.cuMemAlloc_v2(out _widenB, (nuint)(widen * sizeof(float))).ThrowOnError();
            _widenFloats = widen;
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _weights.Dispose();
        if (_tmp != 0) { CudaDriverApi.cuMemFree_v2(_tmp); _tmp = 0; }
        if (_widenA != 0) { CudaDriverApi.cuMemFree_v2(_widenA); CudaDriverApi.cuMemFree_v2(_widenB); _widenA = _widenB = 0; }
    }
}
