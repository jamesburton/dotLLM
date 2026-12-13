using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// In-place MoE expert prefill GEMM on int8 tensor cores (<c>moe_mmq_kquant.ptx</c>, #2292 step 3): Q4_K / Q5_K / Q6_K / IQ4_XS expert
/// blocks are decoded inside the tile load, activations are quantized to q8 per 32 values, so the per-expert dequant-to-F16-then-F32
/// scratch and the cuBLAS F32 GEMM of <c>CudaMoeFfn.ProjectF32OrQuant</c> are not needed (CLAUDE.md rule 2).
/// </summary>
public sealed unsafe partial class CudaKernels
{
    /// <summary>Experts per launch (<c>MOE_MMQ_MAX_EXPERTS</c>).</summary>
    internal const int MoeMmqMaxExperts = 16;

    /// <summary>Output rows per block tile (<c>MMQ_BM</c>).</summary>
    internal const int MoeMmqTileRows = 64;

    /// <summary>Tokens per block tile (<c>MMQ_BN</c>).</summary>
    internal const int MoeMmqTileTokens = 32;

    private const int MoeMmqThreads = 128;

    private CudaModule? _moeMmqModule;
    private nint _moeMmqQ4KFunc, _moeMmqQ5KFunc, _moeMmqQ6KFunc, _moeMmqIq4XsFunc, _moeMmqQuantizeFunc;
    private nint _moeMmqQ4KDp4a, _moeMmqQ5KDp4a, _moeMmqQ6KDp4a, _moeMmqIq4XsDp4a;
    private nint _moeMmqQ8_0Func, _moeMmqQ8_0Dp4a;

    /// <summary>
    /// True when the tensor-core entry points did not compile on this device (e.g. under ZLUDA) and the bit-identical shuffle + dp4a emulation of the
    /// m16n8k16 product runs instead (same decode, same in-place reads; slower).
    /// </summary>
    internal bool MoeMmqEmulated { get; private set; }

    /// <summary>Test seam: run the dp4a entry points even where the tensor-core ones load (they must agree bit for bit).</summary>
    internal static bool TestMoeMmqForceDp4a { get; set; }

    /// <summary>Why the in-place expert GEMM is unavailable (null when loaded).</summary>
    internal string? MoeMmqUnavailableReason { get; private set; }

    /// <summary>
    /// Test seam (mutants of the weight decode, #2292), 0 in production: 1 drops the Q4_K / Q5_K min term, 2 drops the Q5_K fifth bit, 3 skips
    /// the Q6_K -32 offset, 4 gives IQ4_XS sub-block <c>j</c> the scale of <c>j ^ 1</c>, 5 gives Q8_0 block <c>j</c> the scale of <c>j ^ 1</c>.
    /// </summary>
    internal static int TestMoeMmqMutant { get; set; }

    /// <summary><c>DOTLLM_CUDA_MOE_MMQ=0</c> keeps the widen fallback (A/B, diagnosis).</summary>
    public static bool DisableMoeMmq { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_CUDA_MOE_MMQ") == "0";

    private void LoadMoeMmq(string ptxDir)
    {
        string path = Path.Combine(ptxDir, "moe_mmq_kquant.ptx");
        if (!File.Exists(path)) { MoeMmqUnavailableReason = $"moe_mmq_kquant.ptx not found in {ptxDir}"; return; }
        try
        {
            _moeMmqModule = CudaModule.LoadFromFile(path);
            _moeMmqQ4KFunc = _moeMmqModule.TryGetFunction("moe_mmq_q4_k_f32");
            _moeMmqQ5KFunc = _moeMmqModule.TryGetFunction("moe_mmq_q5_k_f32");
            _moeMmqQ6KFunc = _moeMmqModule.TryGetFunction("moe_mmq_q6_k_f32");
            _moeMmqIq4XsFunc = _moeMmqModule.TryGetFunction("moe_mmq_iq4_xs_f32");
            _moeMmqQuantizeFunc = _moeMmqModule.TryGetFunction("moe_mmq_quantize_rows_f32");
            _moeMmqQ4KDp4a = _moeMmqModule.TryGetFunction("moe_mmq_q4_k_f32_dp4a");
            _moeMmqQ5KDp4a = _moeMmqModule.TryGetFunction("moe_mmq_q5_k_f32_dp4a");
            _moeMmqQ6KDp4a = _moeMmqModule.TryGetFunction("moe_mmq_q6_k_f32_dp4a");
            _moeMmqIq4XsDp4a = _moeMmqModule.TryGetFunction("moe_mmq_iq4_xs_f32_dp4a");
            _moeMmqQ8_0Func = _moeMmqModule.TryGetFunction("moe_mmq_q8_0_f32");
            _moeMmqQ8_0Dp4a = _moeMmqModule.TryGetFunction("moe_mmq_q8_0_f32_dp4a");
            bool mma = _moeMmqQ4KFunc != 0 && _moeMmqQ5KFunc != 0 && _moeMmqQ6KFunc != 0 && _moeMmqIq4XsFunc != 0;
            bool dp4a = _moeMmqQ4KDp4a != 0 && _moeMmqQ5KDp4a != 0 && _moeMmqQ6KDp4a != 0 && _moeMmqIq4XsDp4a != 0;
            if (_moeMmqQuantizeFunc == 0) MoeMmqUnavailableReason = "moe_mmq_kquant.ptx loaded without moe_mmq_quantize_rows_f32 (stale PTX?)";
            else if (!mma && !dp4a) MoeMmqUnavailableReason = "moe_mmq_kquant.ptx loaded without its tensor-core or dp4a expert GEMMs (stale PTX?)";
            else if (!mma)
            {
                MoeMmqEmulated = true;
                Console.Error.WriteLine("[dotLLM.Cuda] moe_mmq_kquant: int8 mma.sync entry points did not compile on this device; MoE expert prefill uses the dp4a emulation (in place, slower) (#2292).");
            }
        }
        catch (CudaException ex)
        {
            _moeMmqQ4KFunc = _moeMmqQ5KFunc = _moeMmqQ6KFunc = _moeMmqIq4XsFunc = _moeMmqQuantizeFunc = 0;
            _moeMmqQ4KDp4a = _moeMmqQ5KDp4a = _moeMmqQ6KDp4a = _moeMmqIq4XsDp4a = 0;
            _moeMmqQ8_0Func = _moeMmqQ8_0Dp4a = 0;   // pre-sm_80: the compute_86 PTX does not JIT
            MoeMmqUnavailableReason = $"moe_mmq_kquant.ptx did not load (needs sm_86+: {ex.Message})";
        }
    }

    private nint MoeMmqFunc(QuantizationType qt)
    {
        bool dp4a = MoeMmqEmulated || TestMoeMmqForceDp4a;
        return qt switch
        {
            QuantizationType.Q4_K => dp4a ? _moeMmqQ4KDp4a : _moeMmqQ4KFunc,
            QuantizationType.Q5_K => dp4a ? _moeMmqQ5KDp4a : _moeMmqQ5KFunc,
            QuantizationType.Q6_K => dp4a ? _moeMmqQ6KDp4a : _moeMmqQ6KFunc,
            QuantizationType.IQ4_XS => dp4a ? _moeMmqIq4XsDp4a : _moeMmqIq4XsFunc,
            QuantizationType.Q8_0 => dp4a ? _moeMmqQ8_0Dp4a : _moeMmqQ8_0Func,
            _ => 0,
        };
    }

    /// <summary>True when an in-place expert GEMM exists and is loaded for <paramref name="qt"/> (any K that is a multiple of 256).</summary>
    public bool HasMoeMmq(QuantizationType qt) => !DisableMoeMmq && _moeMmqQuantizeFunc != 0 && MoeMmqFunc(qt) != 0;

    /// <summary>Shapes the MMQ tiles exactly: M in 64-row blocks (grid <c>m / 64</c>), K in 256-value superblocks. No tail handling in the kernel.</summary>
    internal static bool MoeMmqShapeOk(int m, int k) => m > 0 && m % 64 == 0 && k > 0 && k % 256 == 0;

    /// <summary>Scratch bytes <see cref="LaunchMmqSingle"/> needs for <paramref name="rows"/> activation rows of width <paramref name="k"/>.</summary>
    internal static long MmqSingleScratchBytes(int rows, int k) => (long)rows * (k + k / 32 * 4);

    /// <summary>
    /// <c>y[rows, m] = x[rows, k] * W[m, k]^T</c> for one quantized matrix read in place (#2292: the qwen4exp shared expert): the F32 rows are
    /// quantized to q8 into <paramref name="scratch"/> (<see cref="MmqSingleScratchBytes"/>), then one launch over every row.
    /// </summary>
    internal void LaunchMmqSingle(QuantizationType qt, nint weight, nint x, nint y, int m, int k, int rows, nint scratch, nint stream)
    {
        if (rows <= 0) return;
        nint xmeta = scratch + (nint)((long)rows * k);
        LaunchMoeMmqQuantizeRows(x, scratch, xmeta, k, rows, stream);
        var g = new MoeMmqGroup();
        g.W[0] = (ulong)weight;
        g.RowStart[0] = 0;
        g.RowStart[1] = rows;
        LaunchMoeMmq(qt, g, 1, rows, scratch, xmeta, y, m, k, stream);
    }

    /// <summary>Kernel argument of one launch: the group's expert weight pointers and row ranges, passed by value (mirrors <c>MoeMmqGroup</c>).</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct MoeMmqGroup
    {
        public fixed ulong W[MoeMmqMaxExperts];
        public fixed int RowStart[MoeMmqMaxExperts + 1];
    }

    /// <summary>
    /// Quantizes <paramref name="rows"/> F32 rows of width <paramref name="k"/> to q8 per 32 values: <paramref name="xq"/> <c>[rows, k]</c> int8 and
    /// <paramref name="xmeta"/> <c>[rows, k / 32]</c> words of <c>{ half d, int16 sum(q) }</c>. <paramref name="k"/> must be a multiple of 32.
    /// </summary>
    public void LaunchMoeMmqQuantizeRows(nint x, nint xq, nint xmeta, int k, int rows, nint stream)
    {
        if (rows <= 0) return;
        if ((k & 31) != 0) throw new ArgumentException($"k must be a multiple of 32, got {k}.", nameof(k));
        nint a = x, b = xq, c = xmeta;
        int kk = k;
        void** args = stackalloc void*[] { &a, &b, &c, &kk };
        CudaDriverApi.cuLaunchKernel(_moeMmqQuantizeFunc, (uint)(((k >> 5) + 7) / 8), (uint)rows, 1, 32, 8, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// One launch over the experts of <paramref name="group"/>: <c>y[(rowStart[z] + t) * m + r] = sum_k W_z[r, k] * x[rowStart[z] + t, k]</c>, the activations
    /// read from <paramref name="xq"/> / <paramref name="xmeta"/> (quantized by <see cref="LaunchMoeMmqQuantizeRows"/>, indexed from <c>rowStart[0]</c>).
    /// </summary>
    /// <param name="qt">Expert weight type (<see cref="HasMoeMmq"/>).</param>
    /// <param name="group">Experts (at most <see cref="MoeMmqMaxExperts"/>) and their row ranges.</param>
    /// <param name="experts">Experts in the group.</param>
    /// <param name="maxRows">Largest row count of any expert of the group (sizes the grid).</param>
    /// <param name="xq">Quantized activations.</param>
    /// <param name="xmeta">Their per-32 meta.</param>
    /// <param name="y">F32 output, row stride <paramref name="m"/>.</param>
    /// <param name="m">Output rows of each expert matrix.</param>
    /// <param name="k">Contraction length, a multiple of 256.</param>
    /// <param name="stream">CUDA stream.</param>
    internal void LaunchMoeMmq(QuantizationType qt, in MoeMmqGroup group, int experts, int maxRows, nint xq, nint xmeta, nint y, int m, int k, nint stream)
    {
        if (experts <= 0 || maxRows <= 0) return;
        if (experts > MoeMmqMaxExperts) throw new ArgumentOutOfRangeException(nameof(experts));
        if (k % 256 != 0) throw new ArgumentException($"k must be a multiple of 256, got {k}.", nameof(k));
        nint func = MoeMmqFunc(qt);
        if (func == 0) throw new InvalidOperationException($"No in-place MoE MMQ kernel for {qt} ({MoeMmqUnavailableReason ?? "not loaded"}).");
        var g = group;
        nint b = xq, c = xmeta, d = y;
        int mm = m, kk = k, mut = TestMoeMmqMutant;
        void** args = stackalloc void*[] { &g, &b, &c, &d, &mm, &kk, &mut };
        CudaDriverApi.cuLaunchKernel(func, (uint)((m + MoeMmqTileRows - 1) / MoeMmqTileRows), (uint)((maxRows + MoeMmqTileTokens - 1) / MoeMmqTileTokens),
            (uint)experts, MoeMmqThreads, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }
}
