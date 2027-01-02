using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// Qwen4-Exp (Qwen3.8-Flash-Next) kernels from <c>qwen4exp.ptx</c> (issue #2168): the 4-stream gated residual, the QSA indexer
/// (pool / tail / score / top-k) and the QSA gather attention. CPU references: <c>Qwen4ExpGatedResidual</c> and <c>Qwen4ExpQsa</c>.
/// </summary>
/// <remarks>
/// Every storage-bearing kernel has two instantiations selected by the <c>reference</c> flag: the default ("compact": BF16 residual streams,
/// F16 indexer state and scores, F16 per-chunk scratch: group-norm output, low-rank buffer, mix, write gains, indexer q / k rows) and an F32 reference arm that exists for parity tests (CLAUDE.md "Precision &amp; Expansion Rules": reference
/// comparisons are the standing exception). The module is optional at load: <see cref="HasQwen4Exp"/> is false on a stale PTX directory.
/// </remarks>
public sealed unsafe partial class CudaKernels
{
    private CudaModule? _q4eModule;
    private nint _q4eBroadcastF32, _q4eBroadcastBf16, _q4eGroupNormF32, _q4eGroupNormBf16, _q4eWriteF32, _q4eWriteBf16;
    private nint _q4eResToF32F32, _q4eResToF32Bf16, _q4eResFromF32F32, _q4eResFromF32Bf16;
    private nint _q4eActivateF32, _q4eActivateF16, _q4eMixAndMeanF32, _q4eMixAndMeanF16, _q4eInjectF32, _q4eInjectF16, _q4eIdxQPrepF16, _q4eFakeQ8F16;
    private nint _q4eIdxPoolF32, _q4eIdxPoolF16, _q4eIdxTailF32, _q4eIdxTailF16, _q4eIdxScoreF32, _q4eIdxScoreF16, _q4eSelectF32, _q4eSelectF16;
    private nint _q4eQsaAttention, _q4eSplitQGate, _q4eQsaAttentionQ8, _q4eQuantQ8Kv, _q4eQsaAttentionGqa, _q4eQsaMerge;
    private nint _q4eQsaAttentionTq, _q4eDenseWindowAttentionTq;   // #2299
    private readonly Dictionary<string, nint> _q4eGqaTqFns = [];   // #2299 S1: grouped TurboQuant gather entries by name (0 = not in this PTX)
    private long _q4eGqaTqLaunches;
    private nint _q4ePleGather, _q4ePleAF32, _q4ePleABf16, _q4ePleBF32, _q4ePleBBf16, _q4ePleHist;
    private nint _q4eMtpCatF32, _q4eMtpCatBf16, _q4eMtpToResF32, _q4eMtpToResBf16, _q4eDenseWindowAttention;

    /// <summary>Largest dynamic shared memory the Qwen4-Exp kernels request without the opt-in attribute.</summary>
    internal const int Qwen4ExpMaxDynamicSharedBytes = 48 * 1024;

    /// <summary>True when <c>qwen4exp.ptx</c> is loaded (the Qwen4-Exp CUDA forward needs it).</summary>
    public bool HasQwen4Exp => _q4eQsaAttention != 0;

    private void LoadQwen4ExpModule(string ptxDir)
    {
        string path = Path.Combine(ptxDir, "qwen4exp.ptx");
        if (!File.Exists(path)) return;
        var m = _q4eModule = CudaModule.LoadFromFile(path);
        _q4eBroadcastF32 = m.GetFunction("q4e_broadcast_f32");
        _q4eBroadcastBf16 = m.GetFunction("q4e_broadcast_bf16");
        _q4eGroupNormF32 = m.GetFunction("q4e_group_rmsnorm_f32");
        _q4eGroupNormBf16 = m.GetFunction("q4e_group_rmsnorm_bf16");
        _q4eWriteF32 = m.GetFunction("q4e_write_f32");
        _q4eWriteBf16 = m.GetFunction("q4e_write_bf16");
        _q4eResToF32F32 = m.GetFunction("q4e_res_to_f32_f32");
        _q4eResToF32Bf16 = m.GetFunction("q4e_res_to_f32_bf16");
        _q4eResFromF32F32 = m.GetFunction("q4e_res_from_f32_f32");
        _q4eResFromF32Bf16 = m.GetFunction("q4e_res_from_f32_bf16");
        _q4eActivateF32 = m.GetFunction("q4e_activate_low_rank_f32");
        _q4eActivateF16 = m.GetFunction("q4e_activate_low_rank_f16");
        _q4eMixAndMeanF32 = m.GetFunction("q4e_mix_and_mean_f32");
        _q4eMixAndMeanF16 = m.GetFunction("q4e_mix_and_mean_f16");
        _q4eInjectF32 = m.GetFunction("q4e_inject_gains_f32");
        _q4eInjectF16 = m.GetFunction("q4e_inject_gains_f16");
        _q4eIdxQPrepF16 = m.GetFunction("q4e_idx_qprep_f16");
        _q4eFakeQ8F16 = m.GetFunction("q4e_fake_q8_f16");
        _q4eIdxPoolF32 = m.GetFunction("q4e_idx_pool_f32");
        _q4eIdxPoolF16 = m.GetFunction("q4e_idx_pool_f16");
        _q4eIdxTailF32 = m.GetFunction("q4e_idx_tail_f32");
        _q4eIdxTailF16 = m.GetFunction("q4e_idx_tail_f16");
        _q4eIdxScoreF32 = m.GetFunction("q4e_idx_score_f32");
        _q4eIdxScoreF16 = m.GetFunction("q4e_idx_score_f16");
        _q4eSelectF32 = m.GetFunction("q4e_qsa_select_f32");
        _q4eSelectF16 = m.GetFunction("q4e_qsa_select_f16");
        _q4eQsaAttention = m.GetFunction("q4e_qsa_attention");
        _q4eQsaAttentionQ8 = TryFunction(m, "q4e_qsa_attention_q8");
        _q4eQuantQ8Kv = TryFunction(m, "q4e_quant_q8_kv");
        _q4eSplitQGate = m.GetFunction("q4e_split_qgate");
        // #2239 (GQA-grouped gather); an older PTX directory lacks them: HasQwen4ExpQsaGqa is then false and the per-head gather runs.
        _q4eQsaAttentionGqa = m.TryGetFunction("q4e_qsa_attention_gqa");
        _q4eQsaMerge = m.TryGetFunction("q4e_qsa_merge");
        // #2299 (TurboQuant K/V in place); an older PTX directory lacks them: HasQwen4ExpTq is then false and a TurboQuant request is refused.
        _q4eQsaAttentionTq = m.TryGetFunction("q4e_qsa_attention_tq");
        _q4eDenseWindowAttentionTq = m.TryGetFunction("q4e_dense_window_attention_tq");
        _q4eGqaTqFns.Clear();
        // #2239 (n-gram branch on the device); an older PTX directory lacks them: HasQwen4ExpPleDevice is then false and the host branch runs.
        _q4ePleGather = m.TryGetFunction("q4e_ple_gather");
        if (_q4ePleGather != 0)
        {
            _q4ePleAF32 = m.GetFunction("q4e_ple_a_f32"); _q4ePleABf16 = m.GetFunction("q4e_ple_a_bf16");
            _q4ePleBF32 = m.GetFunction("q4e_ple_b_f32"); _q4ePleBBf16 = m.GetFunction("q4e_ple_b_bf16");
            _q4ePleHist = m.GetFunction("q4e_ple_hist");
        }
        // #2185 (MTP head); a PTX directory older than that lacks them: HasQwen4ExpMtp is then false and the head is refused by name.
        _q4eDenseWindowAttention = m.TryGetFunction("q4e_dense_window_attention");
        if (_q4eDenseWindowAttention != 0)
        {
            _q4eMtpCatF32 = m.GetFunction("q4e_mtp_cat_f32");
            _q4eMtpCatBf16 = m.GetFunction("q4e_mtp_cat_bf16");
            _q4eMtpToResF32 = m.GetFunction("q4e_mtp_to_res_f32");
            _q4eMtpToResBf16 = m.GetFunction("q4e_mtp_to_res_bf16");
        }
    }

    /// <summary>De-interleaves the fused <c>[q | gate]</c> projection <c>[tokens, heads, 2 * headDim]</c> into <paramref name="q"/> and <paramref name="gate"/> (<c>[tokens, heads, headDim]</c>).</summary>
    public void LaunchQ4eSplitQGate(nint qg, nint q, nint gate, int tokens, int heads, int headDim, nint stream)
    {
        nint a0 = qg, a1 = q, a2 = gate; int a3 = tokens, a4 = heads, a5 = headDim;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5 };
        CudaDriverApi.cuLaunchKernel(_q4eSplitQGate, Grid1D((long)tokens * heads * headDim), 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    private void DisposeQwen4ExpModule() { _q4eMutantModule?.Dispose(); _q4eMutantModule = null; _q4eModule?.Dispose(); }

    private CudaModule? _q4eMutantModule;

    /// <summary>
    /// Test seam (#2299): loads <c>qwen4exp_mutants.ptx</c> (the grouped TurboQuant gather's deliberately wrong entries, built from <c>native/test_kernels</c> to
    /// <c>native/ptx_test</c> and copied to the test output only) so the mutant tests can launch them. The shipped <c>qwen4exp.ptx</c> carries none of them.
    /// </summary>
    internal void LoadQwen4ExpTestMutants(string path)
    {
        lock (_q4eGqaTqFns)
        {
            if (_q4eMutantModule is not null) return;
            _q4eMutantModule = CudaModule.LoadFromFile(path);
            foreach (string stale in _q4eGqaTqFns.Where(e => e.Key.Contains("_mut")).Select(e => e.Key).ToList()) _q4eGqaTqFns.Remove(stale);
        }
    }

    /// <summary>True when the n-gram branch kernels (<c>q4e_ple_*</c>, #2239) are in the loaded <c>qwen4exp.ptx</c>.</summary>
    public bool HasQwen4ExpPleDevice => _q4ePleGather != 0;

    /// <summary>
    /// Dequant of the host-gathered PACKED n-gram table rows (<paramref name="rows"/>, <c>tokens * numHeads</c> rows of <paramref name="rowBytes"/>) into the F16 projection input
    /// <paramref name="emb"/> (<c>[tokens, numHeads * rowDim]</c>); kind 0 F32, 1 F16, 2 BF16, 3 IQ4_NL.
    /// </summary>
    public void LaunchQ4ePleGather(nint rows, nint emb, int tokens, int numHeads, int rowDim, int kind, long rowBytes, nint stream)
    {
        nint a0 = rows, a1 = emb; int a2 = rowDim, a3 = kind; long a4 = rowBytes;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4 };
        CudaDriverApi.cuLaunchKernel(_q4ePleGather, (uint)(tokens * numHeads), 1, 1, 128, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>n-gram part A (norms + gate + the F32 conv input), see <c>q4e_ple_a</c>.</summary>
    public void LaunchQ4ePleA(bool reference, nint key, nint res, nint value, nint gamma, nint normed, nint gate, int tokens, int hc, int hidden, float eps, nint stream)
    {
        nint a0 = key, a1 = res, a2 = value, a3 = gamma, a4 = normed, a5 = gate; int a6 = hc, a7 = hidden; float a8 = eps;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4ePleAF32 : _q4ePleABf16, (uint)hc, (uint)tokens, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>n-gram part B (dilated conv + SiLU + residual add), see <c>q4e_ple_b</c>.</summary>
    public void LaunchQ4ePleB(bool reference, nint res, nint value, nint gate, nint normed, nint hist, nint tap, int tokens, int hc, int hidden, int kernelSize, int dilation, int histRows, nint stream)
    {
        nint a0 = res, a1 = value, a2 = gate, a3 = normed, a4 = hist, a5 = tap; int a6 = hc, a7 = hidden, a8 = kernelSize, a9 = dilation, a10 = histRows;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4ePleBF32 : _q4ePleBBf16, (uint)((hc * hidden + 255) / 256), (uint)tokens, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary><c>dst = rows [shift, shift + histRows) of [src ; normed]</c> (conv-history advance or rollback), see <c>q4e_ple_hist</c>.</summary>
    public void LaunchQ4ePleHist(nint src, nint normed, nint dst, int row, int histRows, int shift, nint stream)
    {
        nint a0 = src, a1 = normed, a2 = dst; int a3 = row, a4 = histRows, a5 = shift;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5 };
        CudaDriverApi.cuLaunchKernel(_q4ePleHist, (uint)((row + 255) / 256), (uint)histRows, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    private static uint Grid1D(long n, int block = BlockSize) => (uint)Math.Max(1L, Math.Min(65535L * 4, (n + block - 1) / block));

    /// <summary><c>res[t, s, :] = emb[t, :]</c> (Qwen4ExpGatedResidual.Broadcast); <paramref name="res"/> is BF16, or F32 for the reference arm.</summary>
    public void LaunchQ4eBroadcast(bool reference, nint emb, nint res, int tokens, int streams, int hidden, nint stream)
    {
        nint a0 = emb, a1 = res; int a2 = tokens, a3 = streams, a4 = hidden;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eBroadcastF32 : _q4eBroadcastBf16, Grid1D((long)tokens * streams * hidden), 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Per-stream RMS norm of <paramref name="rows"/> = tokens * streams rows of <paramref name="hidden"/> channels (Qwen4ExpGatedResidual.GroupRmsNorm); gamma is <c>[streams * hidden]</c> F32, <paramref name="xn"/> is F16 (F32 for the reference arm).</summary>
    public void LaunchQ4eGroupRmsNorm(bool reference, nint res, nint gamma, nint xn, int rows, int streams, int hidden, float eps, nint stream)
    {
        nint a0 = res, a1 = gamma, a2 = xn; int a3 = streams, a4 = hidden; float a5 = eps;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eGroupNormF32 : _q4eGroupNormBf16, (uint)rows, 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>In place <c>v = silu(v / streams)</c> (Qwen4ExpGatedResidual.ActivateLowRank).</summary>
    public void LaunchQ4eActivateLowRank(bool reference, nint v, long n, int streams, nint stream)
    {
        nint a0 = v; nuint a1 = (nuint)n; int a2 = streams;
        void** args = stackalloc void*[] { &a0, &a1, &a2 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eActivateF32 : _q4eActivateF16, Grid1D(n), 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary><c>h[t, :] = mean_s(sigmoid(up[t, s, :]) * xn[t, s, :])</c> (Qwen4ExpGatedResidual.MixAndMean).</summary>
    public void LaunchQ4eMixAndMean(bool reference, nint up, nint xn, nint h, int tokens, int streams, int hidden, nint stream)
    {
        nint a0 = up, a1 = xn, a2 = h; int a3 = streams, a4 = hidden;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eMixAndMeanF32 : _q4eMixAndMeanF16, (uint)tokens, 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>In place <c>g = 2 * sigmoid(g / streams)</c> (Qwen4ExpGatedResidual.InjectGains).</summary>
    public void LaunchQ4eInjectGains(bool reference, nint g, long n, int streams, nint stream)
    {
        nint a0 = g; nuint a1 = (nuint)n; int a2 = streams;
        void** args = stackalloc void*[] { &a0, &a1, &a2 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eInjectF32 : _q4eInjectF16, Grid1D(n), 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary><c>res[t, s, :] += gains[t, s] * y[t, :]</c> (Qwen4ExpGatedResidual.Write).</summary>
    public void LaunchQ4eWrite(bool reference, nint res, nint y, nint gains, int tokens, int streams, int hidden, nint stream)
    {
        nint a0 = res, a1 = y, a2 = gains; int a3 = tokens, a4 = streams, a5 = hidden;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eWriteF32 : _q4eWriteBf16, Grid1D((long)tokens * streams * hidden), 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Compact arm: indexer query prep in place on the F16 rows <c>[tokens, heads, dim]</c> (RMS norm with the F32 <paramref name="gamma"/>, then NeoX rope at each
    /// row's position over the first <paramref name="ropeDim"/> channels). The reference arm runs the host's F32 RMS norm and rope kernels instead.
    /// </summary>
    public void LaunchQ4eIdxQPrepF16(nint iq, nint gamma, nint positions, int tokens, int heads, int dim, float eps, int ropeDim, float theta, nint stream)
    {
        nint a0 = iq, a1 = gamma, a2 = positions; int a3 = heads, a4 = dim; float a5 = eps; int a6 = ropeDim; float a7 = theta;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7 };
        CudaDriverApi.cuLaunchKernel(_q4eIdxQPrepF16, (uint)(tokens * heads), 1, 1, BlockSize, 1, 1, (uint)((dim + 32) * sizeof(float)), stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Evaluation arm only: round-trips the F16 rows <c>[rows, rowLen]</c> through q8_0 in place (32-element blocks along each row, F16 scale).</summary>
    public void LaunchQ4eFakeQ8F16(nint x, int rows, int rowLen, nint stream)
    {
        long blocks = (long)rows * ((rowLen + 31) / 32);
        nint a0 = x; int a1 = rows, a2 = rowLen;
        void** args = stackalloc void*[] { &a0, &a1, &a2 };
        CudaDriverApi.cuLaunchKernel(_q4eFakeQ8F16, (uint)((blocks + 7) / 8), 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Widens <paramref name="n"/> residual elements to F32 (the PLE layer's host round trip, test readback).</summary>
    public void LaunchQ4eResidualToF32(bool reference, nint src, nint dst, long n, nint stream)
    {
        nint a0 = src, a1 = dst; nuint a2 = (nuint)n;
        void** args = stackalloc void*[] { &a0, &a1, &a2 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eResToF32F32 : _q4eResToF32Bf16, Grid1D(n), 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Narrows <paramref name="n"/> F32 values into the residual storage type.</summary>
    public void LaunchQ4eResidualFromF32(bool reference, nint src, nint dst, long n, nint stream)
    {
        nint a0 = src, a1 = dst; nuint a2 = (nuint)n;
        void** args = stackalloc void*[] { &a0, &a1, &a2 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eResFromF32F32 : _q4eResFromF32Bf16, Grid1D(n), 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Pools every indexer block that completes inside this chunk (mean of the raw keys, RMS norm, NeoX rope at the block's first position).
    /// <paramref name="completedBlocks"/> = <c>(first + tokens) / bs - first / bs</c>; no-op when 0. <paramref name="chunkKeys"/> (the chunk's raw keys) is in the indexer element type.
    /// </summary>
    public void LaunchQ4eIdxPool(bool reference, nint chunkKeys, nint tail, nint pooled, nint gamma, int first, int completedBlocks, int blockSize, int dim,
                                 float eps, int ropeDim, float theta, nint stream)
    {
        if (completedBlocks <= 0) return;
        nint a0 = chunkKeys, a1 = tail, a2 = pooled, a3 = gamma; int a4 = first, a5 = blockSize, a6 = dim; float a7 = eps; int a8 = ropeDim; float a9 = theta;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eIdxPoolF32 : _q4eIdxPoolF16, (uint)completedBlocks, 1, 1, BlockSize, 1, 1, (uint)((dim + 32) * sizeof(float)), stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Rewrites the partial-block tail after the chunk (one block, <c>blockSize * dim</c> floats of shared memory).</summary>
    public void LaunchQ4eIdxTail(bool reference, nint chunkKeys, nint tail, int first, int tokens, int blockSize, int dim, nint stream)
    {
        long shared = (long)blockSize * dim * sizeof(float);
        if (shared > Qwen4ExpMaxDynamicSharedBytes)
            throw new NotSupportedException($"Qwen4Exp CUDA: the indexer tail ({blockSize} x {dim} floats = {shared} bytes) exceeds the {Qwen4ExpMaxDynamicSharedBytes}-byte shared-memory window of q4e_idx_tail.");
        nint a0 = chunkKeys, a1 = tail; int a2 = first, a3 = tokens, a4 = blockSize, a5 = dim;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eIdxTailF32 : _q4eIdxTailF16, 1, 1, 1, BlockSize, 1, 1, (uint)shared, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>
    /// Scores the visible pooled blocks of <paramref name="rows"/> query rows starting at row <paramref name="row0"/> (rows whose visible blocks fit the budget are skipped).
    /// <paramref name="scores"/> is <c>[rows, scoreStride]</c> in the indexer element type.
    /// </summary>
    public void LaunchQ4eIdxScore(bool reference, nint iq, nint pooled, nint scores, nint positions, int row0, int rows, int heads, int dim, int blockSize,
                                  int budgetBlocks, int maxBlocks, long scoreStride, nint stream)
    {
        long shared = (long)heads * dim * sizeof(float);
        if (shared > Qwen4ExpMaxDynamicSharedBytes)
            throw new NotSupportedException($"Qwen4Exp CUDA: the indexer query ({heads} x {dim} floats) exceeds the shared-memory window of q4e_idx_score.");
        nint a0 = iq, a1 = pooled, a2 = scores, a3 = positions; int a4 = row0, a5 = heads, a6 = dim, a7 = blockSize, a8 = budgetBlocks; nuint a9 = (nuint)scoreStride;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eIdxScoreF32 : _q4eIdxScoreF16, (uint)((maxBlocks + 7) / 8), (uint)rows, 1, BlockSize, 1, 1, (uint)shared, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Top-<paramref name="budgetBlocks"/> block selection per sparse row, emitted in ascending block order into <paramref name="sel"/> (<c>[rows, budgetBlocks]</c> int32).</summary>
    public void LaunchQ4eQsaSelect(bool reference, nint scores, nint sel, nint positions, int row0, int rows, int blockSize, int budgetBlocks, long scoreStride, nint stream)
    {
        nint a0 = scores, a1 = sel, a2 = positions; int a3 = row0, a4 = blockSize, a5 = budgetBlocks; nuint a6 = (nuint)scoreStride;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eSelectF32 : _q4eSelectF16, (uint)rows, 1, 1, 1024, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    private static nint TryFunction(CudaModule m, string name)
    {
        try { return m.GetFunction(name); } catch (Exception) { return 0; }   // a stale PTX directory predates the Q8_0 kernels (#2254)
    }

    /// <summary>True when the Q8_0 K/V kernels (<c>q4e_qsa_attention_q8</c>, <c>q4e_quant_q8_kv</c>) are in the loaded PTX (#2254).</summary>
    public bool HasQwen4ExpQ8Kv => _q4eQsaAttentionQ8 != 0 && _q4eQuantQ8Kv != 0;

    /// <summary>Bytes of a Q8_0 K or V row of <paramref name="kvElems"/> elements: 34-byte blocks (F16 scale + 32 int8).</summary>
    public static long Q8KvRowBytes(int kvElems)
    {
        if (kvElems % 32 != 0) throw new NotSupportedException($"A Q8_0 K/V row needs a multiple of 32 elements (got {kvElems}).");
        return (long)kvElems / 32 * 34;
    }

    /// <summary>
    /// Quantises <paramref name="blocks"/> consecutive 32-element F32 blocks from <paramref name="src"/> into Q8_0 blocks at <paramref name="dst"/> (#2254;
    /// round half away from zero). <paramref name="mutant"/> is the test seam (2 = truncate); 0 in production.
    /// </summary>
    public void LaunchQ4eQuantQ8Kv(nint src, nint dst, long blocks, int mutant, nint stream)
    {
        if (_q4eQuantQ8Kv == 0) throw new InvalidOperationException("qwen4exp.ptx has no q4e_quant_q8_kv (stale PTX directory).");
        if (blocks <= 0) return;
        nint a0 = src, a1 = dst; long a2 = blocks; int a3 = mutant;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3 };
        CudaDriverApi.cuLaunchKernel(_q4eQuantQ8Kv, (uint)((blocks + 7) / 8), 1, 1, 256, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Q8_0-cache twin of <see cref="LaunchQ4eQsaAttention"/> (<paramref name="mutant"/>: 1 wrong scale index, 3 V read with K's scale; 0 in production).</summary>
    public void LaunchQ4eQsaAttentionQ8(nint q, nint kCache, nint vCache, nint sel, nint positions, nint output, int row0, int rows, int numHeads, int numKvHeads,
                                        int headDim, int blockSize, int budgetBlocks, float scale, int mutant, int pageShift, nint stream)
    {
        if (_q4eQsaAttentionQ8 == 0) throw new InvalidOperationException("qwen4exp.ptx has no q4e_qsa_attention_q8 (stale PTX directory).");
        long shared = Qwen4ExpAttentionSharedBytes(headDim, blockSize, budgetBlocks);
        if (shared > Qwen4ExpMaxDynamicSharedBytes)
            throw new NotSupportedException($"Qwen4Exp CUDA: the QSA attention working set ({shared} bytes: budget {budgetBlocks} blocks x {blockSize}) exceeds the {Qwen4ExpMaxDynamicSharedBytes}-byte shared-memory window.");
        nint a0 = q, a1 = kCache, a2 = vCache, a3 = sel, a4 = positions, a5 = output; int a6 = row0, a7 = numHeads, a8 = numKvHeads, a9 = headDim, a10 = blockSize, a11 = budgetBlocks; float a12 = scale; int a13 = mutant, a14 = pageShift;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10, &a11, &a12, &a13, &a14 };
        CudaDriverApi.cuLaunchKernel(_q4eQsaAttentionQ8, (uint)rows, (uint)numHeads, 1, 128, 1, 1, (uint)shared, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Bytes of dynamic shared memory <see cref="LaunchQ4eQsaAttention"/> needs.</summary>
    public static int Qwen4ExpAttentionSharedBytes(int headDim, int blockSize, int budgetBlocks) => (budgetBlocks * blockSize + blockSize - 1 + headDim) * sizeof(float);

    /// <summary>
    /// QSA gather attention over the F16 K/V cache slot (<paramref name="kCache"/> / <paramref name="vCache"/>, <c>[maxLen, numKvHeads * headDim]</c>) for
    /// <paramref name="rows"/> rows starting at <paramref name="row0"/>; dense below the block budget, otherwise the selected blocks plus the partial tail.
    /// </summary>
    public void LaunchQ4eQsaAttention(nint q, nint kCache, nint vCache, nint sel, nint positions, nint output, int row0, int rows, int numHeads, int numKvHeads,
                                      int headDim, int blockSize, int budgetBlocks, float scale, int pageShift, nint stream)
    {
        long shared = Qwen4ExpAttentionSharedBytes(headDim, blockSize, budgetBlocks);
        if (shared > Qwen4ExpMaxDynamicSharedBytes)
            throw new NotSupportedException($"Qwen4Exp CUDA: the QSA attention working set ({shared} bytes: budget {budgetBlocks} blocks x {blockSize}) exceeds the {Qwen4ExpMaxDynamicSharedBytes}-byte shared-memory window.");
        nint a0 = q, a1 = kCache, a2 = vCache, a3 = sel, a4 = positions, a5 = output; int a6 = row0, a7 = numHeads, a8 = numKvHeads, a9 = headDim, a10 = blockSize, a11 = budgetBlocks; float a12 = scale; int a13 = pageShift;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10, &a11, &a12, &a13 };
        CudaDriverApi.cuLaunchKernel(_q4eQsaAttention, (uint)rows, (uint)numHeads, 1, 128, 1, 1, (uint)shared, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>True when the GQA-grouped QSA gather kernels (#2239) are in the loaded <c>qwen4exp.ptx</c>.</summary>
    public bool HasQwen4ExpQsaGqa => _q4eQsaAttentionGqa != 0 && _q4eQsaMerge != 0;

    /// <summary>Most rows the grouped gather serves per launch (decode plus MTP verify rows); more rows keep the per-head kernel.</summary>
    internal const int Qwen4ExpGqaMaxRows = 15;
    /// <summary>Thread blocks the grouped gather aims to launch (KV heads x splits x rows); fewer splits when the key list is short.</summary>
    internal const int Qwen4ExpGqaTargetBlocks = 128;
    private const int GqaMinKeysPerSplit = 64, GqaMaxSplits = 64, GqaHeadDim = 256, GqaMaxGroup = 8;

    /// <summary>True when the grouped gather can serve this shape: head_dim 256, 2..8 query heads per KV head, 1..<see cref="Qwen4ExpGqaMaxRows"/> rows.</summary>
    public static bool Qwen4ExpGqaSupports(int rows, int numHeads, int numKvHeads, int headDim)
        => headDim == GqaHeadDim && numKvHeads > 0 && numHeads % numKvHeads == 0 && numHeads / numKvHeads is >= 2 and <= GqaMaxGroup && rows is >= 1 and <= Qwen4ExpGqaMaxRows;

    /// <summary>Key-range splits of the grouped gather for <paramref name="rows"/> rows whose longest key list is <paramref name="maxKeys"/>.</summary>
    public static int Qwen4ExpGqaSplits(int rows, int numKvHeads, int maxKeys)
        => Math.Clamp(Math.Min(Qwen4ExpGqaTargetBlocks / Math.Max(1, rows * numKvHeads), maxKeys / GqaMinKeysPerSplit), 1, GqaMaxSplits);

    /// <summary>Dynamic shared bytes of the grouped gather: per-key scores for 8 heads and the cache position, plus the slot-reduction buffer and (m, l).</summary>
    public static int Qwen4ExpGqaSharedBytes(int chunkMax) => (chunkMax * 9 + 3 * GqaHeadDim + 16) * sizeof(float);

    /// <summary>Bytes of the per-split partial states the grouped gather hands its merge: the normalised O in F16 (<c>256</c> halves) then <c>m</c>, <c>l</c> in F32 (the signed-off split-KV pattern, docs/PRECISION.md E21).</summary>
    public static long Qwen4ExpGqaPartialBytes(int rows, int numHeads, int splits) => (long)rows * numHeads * splits * (GqaHeadDim * sizeof(ushort) + 2 * sizeof(float));

    /// <summary>
    /// GQA-grouped QSA gather (#2239): the same attention as <see cref="LaunchQ4eQsaAttention"/> for 1..15 rows on the F16 K/V cache, but each K / V row is read once per
    /// KV head instead of once per query head. <paramref name="maxKeys"/> is the longest key list among the rows (it sizes the splits and the shared memory);
    /// <paramref name="partial"/> holds <see cref="Qwen4ExpGqaPartialBytes"/> bytes (the F16 O partials first, then the F32 m / l pairs).
    /// </summary>
    public void LaunchQ4eQsaAttentionGqa(nint q, nint kCache, nint vCache, nint sel, nint positions, nint output, nint partial, int row0, int rows, int numHeads, int numKvHeads,
                                         int headDim, int blockSize, int budgetBlocks, float scale, int maxKeys, int pageShift, nint stream)
    {
        if (!Qwen4ExpGqaSupports(rows, numHeads, numKvHeads, headDim)) throw new NotSupportedException($"Qwen4Exp CUDA: the grouped QSA gather does not serve {rows} rows, {numHeads}/{numKvHeads} heads, head_dim {headDim}.");
        int splits = Qwen4ExpGqaSplits(rows, numKvHeads, maxKeys);
        int chunkMax = (Math.Max(1, (maxKeys + splits - 1) / splits) + 3) & ~3;   // x4: the kernel's slot-reduction buffer after the per-key rows is read as float4
        long shared = Qwen4ExpGqaSharedBytes(chunkMax);
        if (shared > Qwen4ExpMaxDynamicSharedBytes)
            throw new NotSupportedException($"Qwen4Exp CUDA: the grouped QSA gather working set ({shared} bytes: {chunkMax} keys per split) exceeds the {Qwen4ExpMaxDynamicSharedBytes}-byte shared-memory window.");
        nint partO = partial, partMs = partial + (nint)((long)rows * numHeads * splits * GqaHeadDim * sizeof(ushort));
        nint a0 = q, a1 = kCache, a2 = vCache, a3 = sel, a4 = positions, a5 = partO, a6 = partMs; int a7 = row0, a8 = numHeads, a9 = numKvHeads, a10 = blockSize, a11 = budgetBlocks, a12 = splits, a13 = chunkMax; float a14 = scale; int a15 = pageShift;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10, &a11, &a12, &a13, &a14, &a15 };
        CudaDriverApi.cuLaunchKernel(_q4eQsaAttentionGqa, (uint)(numKvHeads * splits), (uint)rows, 1, 256, 1, 1, (uint)shared, stream, (nint)args, 0).ThrowOnError();
        nint m0 = partO, m1 = partMs, m2 = output; int m3 = row0, m4 = numHeads, m5 = headDim, m6 = splits;
        void** margs = stackalloc void*[] { &m0, &m1, &m2, &m3, &m4, &m5, &m6 };
        CudaDriverApi.cuLaunchKernel(_q4eQsaMerge, (uint)numHeads, (uint)rows, 1, 256, 1, 1, 0, stream, (nint)margs, 0).ThrowOnError();
    }

    /// <summary>
    /// True when everything a TurboQuant QSA K/V cache needs is loaded (#2299): the code-space gather twins in <c>qwen4exp.ptx</c>, the codec encode
    /// (<c>turboquant.ptx</c>) and the F32 query / output rotations (<c>turboquant_rotate.ptx</c>).
    /// </summary>
    public bool HasQwen4ExpTq => _q4eQsaAttentionTq != 0 && _q4eDenseWindowAttentionTq != 0 && TurboQuantAvailable && TqRotateQF32Available && TqRotateAvailable;

    /// <summary>
    /// Code-space QSA gather over the TurboQuant K/V slot (#2299): <paramref name="q"/> is already rotated into K code space, the F32 output is in V code space
    /// (the caller rotates it back with the V signs). Codes are <c>[maxLen, numKvHeads, codeUintsPerVec]</c> words, norms <c>[maxLen, numKvHeads]</c> F16.
    /// <paramref name="mutant"/> is the test seam (1 K norm dropped, 2 V norm in the softmax sum, 3 head h % numKvHeads, 4 bit offset + 1, 5 key i for sparse rows; 0 in production).
    /// </summary>
    public void LaunchQ4eQsaAttentionTq(nint q, nint kCodes, nint vCodes, nint kNorm, nint vNorm, nint centroids, nint sel, nint positions, nint output, int row0, int rows,
                                        int numHeads, int numKvHeads, int headDim, int blockSize, int budgetBlocks, float scale, int bits, int codeUintsPerVec, int mutant, int pageShift, nint stream)
    {
        if (_q4eQsaAttentionTq == 0) throw new InvalidOperationException("qwen4exp.ptx has no q4e_qsa_attention_tq (stale PTX directory).");
        // The key list (one int per key) lives in shared memory beside the scores and the query; a budget whose list would not fit the window keeps the recompute.
        int keyList = 1;
        long shared = Qwen4ExpAttentionTqSharedBytes(headDim, blockSize, budgetBlocks, keyList != 0);
        if (shared > Qwen4ExpMaxDynamicSharedBytes) { keyList = 0; shared = Qwen4ExpAttentionSharedBytes(headDim, blockSize, budgetBlocks); }
        if (shared > Qwen4ExpMaxDynamicSharedBytes)
            throw new NotSupportedException($"Qwen4Exp CUDA: the QSA attention working set ({shared} bytes: budget {budgetBlocks} blocks x {blockSize}) exceeds the {Qwen4ExpMaxDynamicSharedBytes}-byte shared-memory window.");
        nint a0 = q, a1 = kCodes, a2 = vCodes, a3 = kNorm, a4 = vNorm, a5 = centroids, a6 = sel, a7 = positions, a8 = output;
        int a9 = row0, a10 = numHeads, a11 = numKvHeads, a12 = headDim, a13 = blockSize, a14 = budgetBlocks; float a15 = scale; int a16 = bits, a17 = codeUintsPerVec, a18 = mutant, a19 = keyList, a20 = pageShift;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10, &a11, &a12, &a13, &a14, &a15, &a16, &a17, &a18, &a19, &a20 };
        CudaDriverApi.cuLaunchKernel(_q4eQsaAttentionTq, (uint)rows, (uint)numHeads, 1, 128, 1, 1, (uint)shared, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Bytes of dynamic shared memory the scalar TurboQuant gather needs: scores and the query, plus one int per key when the key list is kept in shared memory.</summary>
    public static int Qwen4ExpAttentionTqSharedBytes(int headDim, int blockSize, int budgetBlocks, bool keyList)
        => Qwen4ExpAttentionSharedBytes(headDim, blockSize, budgetBlocks) + (keyList ? (budgetBlocks * blockSize + blockSize - 1) * sizeof(int) : 0);

    /// <summary>Key positions per tile of the grouped TurboQuant gather's online softmax (<c>Q4E_GTQ_TILE</c>).</summary>
    internal const int Qwen4ExpGqaTqTile = 64;

    /// <summary>
    /// True when the grouped TurboQuant gather (#2299 S1) can serve this shape: 4 / 8-bit codes, head_dim 64 or 256, 2..8 query heads per KV head. Anything else keeps the
    /// scalar code-space twin.
    /// </summary>
    public static bool Qwen4ExpGqaTqSupports(int bits, int numHeads, int numKvHeads, int headDim)
        => bits is 4 or 8 && headDim is 64 or 256 && numKvHeads > 0 && numHeads % numKvHeads == 0 && numHeads / numKvHeads is >= 2 and <= GqaMaxGroup;

    /// <summary>Dynamic shared bytes of the grouped TurboQuant gather: centroids, the tile's 8-head scores, the slot-reduction buffer, (m, l, alpha) and the key list.</summary>
    public static int Qwen4ExpGqaTqSharedBytes(int bits, int blockSize, int budgetBlocks)
        => ((1 << bits) + Qwen4ExpGqaTqTile * 8 + 1024 + 24 + (budgetBlocks * blockSize + blockSize - 1)) * sizeof(float);

    /// <summary>
    /// Channel slices of the grouped TurboQuant gather's grid (1 = one decode of every K vector per KV head; more = K decoded that many times, no reduction). Null = automatic
    /// (<see cref="Qwen4ExpGqaTqAutoSlices"/>); bench / test seam.
    /// </summary>
    internal int? Qwen4ExpGqaTqSlices { get; set; }

    /// <summary>
    /// Automatic slice count, from the RTX 3060 sweep at the released geometry (#2299 S1): a single decode row launches only 2 blocks at 1 slice, so 8 slices (16 blocks) wins
    /// (tq4 263 -> 154 us, tq8 330 -> 205 us); 2..15 verify rows do best at 4 (5 rows, tq8: 372 -> 255 us, while 8 slices regresses to 465 us); prefill chunks already fill the device at 1.
    /// </summary>
    internal static int Qwen4ExpGqaTqAutoSlices(int rows) => rows == 1 ? 8 : rows <= 15 ? 4 : 1;

    /// <summary>Launches of the grouped TurboQuant gather so far (a test proves it, not the scalar fallback, served a run).</summary>
    internal long Qwen4ExpGqaTqLaunches => Interlocked.Read(ref _q4eGqaTqLaunches);

    private nint GqaTqFunction(int bits, int headDim, int mutant)
    {
        string name = $"q4e_qsa_attention_gqa_tq{bits}_d{headDim}" + (mutant == 0 ? "" : $"_mut{mutant}");
        var module = mutant == 0 ? _q4eModule : _q4eMutantModule;   // mutant entries live only in the test-only PTX (LoadQwen4ExpTestMutants)
        if (module is null) return 0;
        lock (_q4eGqaTqFns)
        {
            if (!_q4eGqaTqFns.TryGetValue(name, out nint f)) _q4eGqaTqFns[name] = f = module.TryGetFunction(name);
            return f;
        }
    }

    /// <summary>True when the grouped TurboQuant gather entry for <paramref name="bits"/> / <paramref name="headDim"/> is in the loaded <c>qwen4exp.ptx</c>.</summary>
    public bool HasQwen4ExpGqaTq(int bits, int headDim) => GqaTqFunction(bits, headDim, 0) != 0;

    /// <summary>
    /// Grouped TurboQuant QSA gather (#2299 S1): the same attention as <see cref="LaunchQ4eQsaAttentionTq"/> (q already rotated into K code space, F32 code-space output),
    /// one block per (row, KV head, channel slice): every K / V head vector is decoded once per KV head and used for all its query heads. Any row count.
    /// <paramref name="mutant"/> selects a test-only entry (1 group index dropped, 2 h % nKV grouping, 3 V norm in the softmax sum, 4 neighbour row's key list, 5 K norm dropped;
    /// only the tq4 / hd 64 and tq8 / hd 256 entries exist, in the test-only <c>qwen4exp_mutants.ptx</c>); 0 is the production entry.
    /// </summary>
    public void LaunchQ4eQsaAttentionGqaTq(nint q, nint kCodes, nint vCodes, nint kNorm, nint vNorm, nint centroids, nint sel, nint positions, nint output, int row0, int rows,
                                           int numHeads, int numKvHeads, int headDim, int blockSize, int budgetBlocks, float scale, int bits, int codeUintsPerVec, int mutant, int pageShift, nint stream)
    {
        if (!Qwen4ExpGqaTqSupports(bits, numHeads, numKvHeads, headDim)) throw new NotSupportedException($"Qwen4Exp CUDA: the grouped TurboQuant gather does not serve tq{bits}, {numHeads}/{numKvHeads} heads, head_dim {headDim}.");
        nint fn = GqaTqFunction(bits, headDim, mutant);
        if (fn == 0) throw new InvalidOperationException($"qwen4exp.ptx has no grouped TurboQuant gather entry (tq{bits}, head_dim {headDim}, mutant {mutant}; stale PTX directory{(mutant != 0 ? ", or LoadQwen4ExpTestMutants was not called" : "")}).");
        int slices = Qwen4ExpGqaTqSlices ?? Qwen4ExpGqaTqAutoSlices(rows);
        if (slices is not (1 or 2 or 4 or 8)) throw new ArgumentOutOfRangeException(nameof(slices), "slices must be 1, 2, 4 or 8");
        long shared = Qwen4ExpGqaTqSharedBytes(bits, blockSize, budgetBlocks);
        if (shared > Qwen4ExpMaxDynamicSharedBytes)
            throw new NotSupportedException($"Qwen4Exp CUDA: the grouped TurboQuant gather working set ({shared} bytes: budget {budgetBlocks} blocks x {blockSize}) exceeds the {Qwen4ExpMaxDynamicSharedBytes}-byte shared-memory window.");
        nint a0 = q, a1 = kCodes, a2 = vCodes, a3 = kNorm, a4 = vNorm, a5 = centroids, a6 = sel, a7 = positions, a8 = output;
        int a9 = row0, a10 = numHeads, a11 = numKvHeads, a12 = blockSize, a13 = budgetBlocks; float a14 = scale; int a15 = codeUintsPerVec, a16 = slices, a17 = pageShift;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10, &a11, &a12, &a13, &a14, &a15, &a16, &a17 };
        CudaDriverApi.cuLaunchKernel(fn, (uint)numKvHeads, (uint)rows, (uint)slices, 256, 1, 1, (uint)shared, stream, (nint)args, 0).ThrowOnError();
        Interlocked.Increment(ref _q4eGqaTqLaunches);
    }

    /// <summary>MTP head twin of <see cref="LaunchQ4eQsaAttentionTq"/> (#2299): dense over the head's own TurboQuant cells, trailing <paramref name="window"/> cells.</summary>
    public void LaunchQ4eDenseWindowAttentionTq(nint q, nint kCodes, nint vCodes, nint kNorm, nint vNorm, nint centroids, nint positions, nint output, int row0, int rows,
                                                int numHeads, int numKvHeads, int headDim, int window, float scale, int bits, int codeUintsPerVec, int mutant, nint stream)
    {
        if (_q4eDenseWindowAttentionTq == 0) throw new InvalidOperationException("qwen4exp.ptx has no q4e_dense_window_attention_tq (stale PTX directory).");
        long shared = Qwen4ExpDenseWindowSharedBytes(headDim, window);
        if (shared > Qwen4ExpMaxDynamicSharedBytes)
            throw new NotSupportedException($"Qwen4Exp CUDA MTP head: the attention window of {window} cells needs {shared} bytes of shared memory (limit {Qwen4ExpMaxDynamicSharedBytes}).");
        nint a0 = q, a1 = kCodes, a2 = vCodes, a3 = kNorm, a4 = vNorm, a5 = centroids, a6 = positions, a7 = output;
        int a8 = row0, a9 = numHeads, a10 = numKvHeads, a11 = headDim, a12 = window; float a13 = scale; int a14 = bits, a15 = codeUintsPerVec, a16 = mutant;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10, &a11, &a12, &a13, &a14, &a15, &a16 };
        CudaDriverApi.cuLaunchKernel(_q4eDenseWindowAttentionTq, (uint)rows, (uint)numHeads, 1, 128, 1, 1, (uint)shared, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>True when the MTP-head kernels (#2185) are in the loaded <c>qwen4exp.ptx</c>.</summary>
    public bool HasQwen4ExpMtp => _q4eDenseWindowAttention != 0 && _q4eMtpCatF32 != 0;

    /// <summary>
    /// MTP head front (#2185): <c>cat[(t * S + s), 0:H) = e[t, :]</c> and <c>cat[(t * S + s), H:2H) = hn[(t * S + s), :]</c> over <paramref name="rows"/> = tokens * streams rows
    /// (<paramref name="e"/> is the F32 normed token embedding, <paramref name="hn"/> and <paramref name="cat"/> the per-chunk scratch: F16, F32 in the reference arm).
    /// </summary>
    public void LaunchQ4eMtpCat(bool reference, nint e, nint hn, nint cat, long rows, int streams, int hidden, nint stream)
    {
        nint a0 = e, a1 = hn, a2 = cat; nuint a3 = (nuint)rows; int a4 = streams, a5 = hidden;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eMtpCatF32 : _q4eMtpCatBf16, Grid1D(rows * hidden), 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>MTP head front (#2185): converts the <c>eh_proj</c> output scratch (F16 / F32) into residual storage (BF16 / F32), <c>dst[i] = (RT) src[i]</c>.</summary>
    public void LaunchQ4eMtpToResidual(bool reference, nint src, nint dst, long n, nint stream)
    {
        nint a0 = src, a1 = dst; nuint a2 = (nuint)n;
        void** args = stackalloc void*[] { &a0, &a1, &a2 };
        CudaDriverApi.cuLaunchKernel(reference ? _q4eMtpToResF32 : _q4eMtpToResBf16, Grid1D(n), 1, 1, BlockSize, 1, 1, 0, stream, (nint)args, 0).ThrowOnError();
    }

    /// <summary>Bytes of dynamic shared memory <see cref="LaunchQ4eDenseWindowAttention"/> needs.</summary>
    public static int Qwen4ExpDenseWindowSharedBytes(int headDim, int window) => (window + headDim) * sizeof(float);

    /// <summary>The widest window <see cref="LaunchQ4eDenseWindowAttention"/> takes in the default shared-memory window.</summary>
    public static int Qwen4ExpMaxDenseWindow(int headDim) => Qwen4ExpMaxDynamicSharedBytes / sizeof(float) - headDim;

    /// <summary>
    /// MTP head attention (#2185): dense over the head's own F16 K/V cells (<c>[cells, numKvHeads * headDim]</c>), reading the trailing <paramref name="window"/> cells up to each row's
    /// cell position (<paramref name="positions"/>). Exact while <c>position + 1 &lt;= window</c>.
    /// </summary>
    public void LaunchQ4eDenseWindowAttention(nint q, nint kCells, nint vCells, nint positions, nint output, int row0, int rows, int numHeads, int numKvHeads,
                                              int headDim, int window, float scale, nint stream)
    {
        long shared = Qwen4ExpDenseWindowSharedBytes(headDim, window);
        if (shared > Qwen4ExpMaxDynamicSharedBytes)
            throw new NotSupportedException($"Qwen4Exp CUDA MTP head: the attention window of {window} cells needs {shared} bytes of shared memory (limit {Qwen4ExpMaxDynamicSharedBytes}).");
        nint a0 = q, a1 = kCells, a2 = vCells, a3 = positions, a4 = output; int a5 = row0, a6 = numHeads, a7 = numKvHeads, a8 = headDim, a9 = window; float a10 = scale;
        void** args = stackalloc void*[] { &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10 };
        CudaDriverApi.cuLaunchKernel(_q4eDenseWindowAttention, (uint)rows, (uint)numHeads, 1, 128, 1, 1, (uint)shared, stream, (nint)args, 0).ThrowOnError();
    }
}
