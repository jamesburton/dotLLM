using DotLLM.Core.Configuration;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda.Architectures;

/// <summary>Weight storage types the Inkling 2 CUDA kernels read in place.</summary>
internal enum I2Wt
{
    /// <summary>ggml Q8_0 (34-byte blocks of 32).</summary>
    Q8_0,
    /// <summary>bfloat16 (the loop controllers).</summary>
    Bf16,
    /// <summary>NVFP4 (36-byte blocks of 64 with UE4M3 scales).</summary>
    Nvfp4,
}

/// <summary>
/// Typed launchers of <c>native/kernels/inkling2.cu</c> (and the F16-activation entry points of <c>lora_delta_f16.cu</c>) for the CUDA Inkling 2 host (#2165). Every method only enqueues work on the stream it is given;
/// nothing synchronises. Pointers are device addresses; element counts are <c>int</c> where the kernels take <c>int</c>.
/// </summary>
internal sealed unsafe class CudaInkling2Kernels : IDisposable
{
    /// <summary>Largest depth-mix state count (stored blocks + the current state) the kernel holds in registers.</summary>
    public const int MaxMixStates = 8;

    private readonly CudaModule _mod;
    private readonly CudaModule? _loraMod;
    private readonly nint _ctrlInB, _ctrlOutB;
    private readonly nint _embed, _rms, _mix, _ctrlIn, _ctrlOut, _conv, _qkprep, _attn, _route, _softcap, _zero, _doraEpi, _doraExpand;
    private readonly nint _gemmQ8N1, _gemmQ8N8, _gemmBfN1, _gemmBfN8, _gemmNvN1, _gemmNvN8;
    private readonly nint _guQ8, _guNv, _dnQ8, _dnNv;
    private readonly nint _loraB, _loraA, _loraBix, _loraAix;

    /// <summary>Loads <c>inkling2.ptx</c> and <c>lora_delta_f16.ptx</c> from <paramref name="ptxDir"/>.</summary>
    public CudaInkling2Kernels(string ptxDir)
    {
        string path = Path.Combine(ptxDir, "inkling2.ptx");
        if (!File.Exists(path)) throw new FileNotFoundException($"CUDA Inkling 2 requires '{path}'. Rebuild the native PTX (native/build_ptx.bat).", path);
        _mod = CudaModule.LoadFromFile(path);
        try
        {
            _embed = _mod.GetFunction("i2_embed"); _rms = _mod.GetFunction("i2_rmsnorm"); _mix = _mod.GetFunction("i2_mix");
            _ctrlIn = _mod.GetFunction("i2_ctrl_in"); _ctrlOut = _mod.GetFunction("i2_ctrl_out");
            _ctrlInB = _mod.GetFunction("i2_ctrl_in_b"); _ctrlOutB = _mod.GetFunction("i2_ctrl_out_b"); _conv = _mod.GetFunction("i2_conv");
            _qkprep = _mod.GetFunction("i2_qkprep"); _attn = _mod.GetFunction("i2_attn"); _route = _mod.GetFunction("i2_route");
            _softcap = _mod.GetFunction("i2_softcap"); _zero = _mod.GetFunction("i2_zero");
            _doraEpi = _mod.GetFunction("i2_dora_epi"); _doraExpand = _mod.GetFunction("i2_dora_expand");
            _gemmQ8N1 = _mod.GetFunction("i2_gemm_q8_0_n1"); _gemmQ8N8 = _mod.GetFunction("i2_gemm_q8_0_n8");
            _gemmBfN1 = _mod.GetFunction("i2_gemm_bf16_n1"); _gemmBfN8 = _mod.GetFunction("i2_gemm_bf16_n8");
            _gemmNvN1 = _mod.GetFunction("i2_gemm_nvfp4_n1"); _gemmNvN8 = _mod.GetFunction("i2_gemm_nvfp4_n8");
            _guQ8 = _mod.GetFunction("i2_moe_gate_up_q8_0"); _guNv = _mod.GetFunction("i2_moe_gate_up_nvfp4");
            _dnQ8 = _mod.GetFunction("i2_moe_down_q8_0"); _dnNv = _mod.GetFunction("i2_moe_down_nvfp4");
        }
        catch { _mod.Dispose(); throw; }

        // The LoRA entry points are optional at load (a base-only run never needs them); HasLora reports whether a stale PTX directory lacks them.
        string loraPath = Path.Combine(ptxDir, "lora_delta_f16.ptx");
        if (File.Exists(loraPath))
        {
            _loraMod = CudaModule.LoadFromFile(loraPath);
            _loraB = _loraMod.TryGetFunction("lora_delta_b_reduce_f16_h");
            _loraA = _loraMod.TryGetFunction("lora_delta_a_apply_f16_h");
            _loraBix = _loraMod.TryGetFunction("lora_delta_b_reduce_ix_h");
            _loraAix = _loraMod.TryGetFunction("lora_delta_a_apply_ix_h");
        }
    }

    /// <summary>True when the F16-activation LoRA delta kernels (dense and routed-expert indexed) are loaded.</summary>
    public bool HasLora => _loraB != 0 && _loraA != 0 && _loraBix != 0 && _loraAix != 0;

    /// <summary>Diagnostic: kernel launches issued by the Inkling 2 / Neutrino-2 launchers since process start (the stage profile reports per-stage deltas). A plain increment: one host thread drives a model.</summary>
    internal static long LaunchCount;

    private static void Launch(nint fn, uint gx, uint gy, uint gz, uint bx, nint stream, void** args)
    { LaunchCount++; CudaDriverApi.cuLaunchKernel(fn, gx, gy, gz, bx, 1, 1, 0, stream, (nint)args, 0).ThrowOnError(); }

    /// <summary>y[t] = rmsnorm(dequant(Q8_0 emb[ids[t]])) * gamma, T tokens.</summary>
    public void Embed(nint emb, nint ids, nint gamma, nint y, int H, int vocab, float eps, int T, nint stream)
    {
        void** a = stackalloc void*[] { &emb, &ids, &gamma, &y, &H, &vocab, &eps };
        Launch(_embed, (uint)T, 1, 1, 256, stream, a);
    }

    /// <summary>y = x / sqrt(mean(x^2) + eps) [* gamma] over <paramref name="rows"/> rows (gamma = 0: none; x and y may alias).</summary>
    public void RmsNorm(nint x, nint gamma, nint y, int H, float eps, int rows, nint stream)
    {
        void** a = stackalloc void*[] { &x, &gamma, &y, &H, &eps };
        Launch(_rms, (uint)rows, 1, 1, 256, stream, a);
    }

    /// <summary><c>y[T, M] = W[M, K] x[T, K]</c> over an in-place weight; y is F16, or F32 when <paramref name="outF32"/>. T tokens: whole tiles of 8 through the 8-column kernel, the rest through the 1-column one.</summary>
    public void Gemm(I2Wt wt, nint w, nint x, nint y, int M, int K, int T, bool outF32, nint stream)
    {
        if ((K & 7) != 0) throw new ArgumentException($"CUDA Inkling 2 GEMM needs K to be a multiple of 8, got {K}.", nameof(K));
        nint n1 = wt switch { I2Wt.Q8_0 => _gemmQ8N1, I2Wt.Bf16 => _gemmBfN1, _ => _gemmNvN1 };
        nint n8 = wt switch { I2Wt.Q8_0 => _gemmQ8N8, I2Wt.Bf16 => _gemmBfN8, _ => _gemmNvN8 };
        int of = outF32 ? 1 : 0;
        long yElem = outF32 ? sizeof(float) : sizeof(ushort);
        int full = T / 8 * 8, rest = T - full;
        uint gx = (uint)((M + 7) / 8);
        if (full > 0)
        {
            void** a = stackalloc void*[] { &w, &x, &y, &M, &K, &of };
            Launch(n8, gx, (uint)(full / 8), 1, 256, stream, a);
        }
        if (rest > 0)
        {
            nint xr = x + (nint)((long)full * K * sizeof(ushort)), yr = y + (nint)((long)full * M * yElem);
            void** a = stackalloc void*[] { &w, &xr, &yr, &M, &K, &of };
            Launch(n1, gx, (uint)rest, 1, 256, stream, a);
        }
    }

    /// <summary>Depth mix of <paramref name="cur"/> against the stored blocks <paramref name="slots"/> (slot ids into <paramref name="blocks"/>, <paramref name="slotStride"/> elements apart). Output <c>[nq][T][H]</c>.</summary>
    public void Mix(nint blocks, nint cur, nint query, nint outp, int H, int T, int nq, ReadOnlySpan<int> slots, long slotStride, float eps, bool queryBf16, nint stream)
    {
        if (slots.Length + 1 > MaxMixStates) throw new NotSupportedException($"CUDA Inkling 2 depth mix supports up to {MaxMixStates - 1} stored blocks, got {slots.Length}.");
        if (nq < 1 || nq > 4) throw new ArgumentOutOfRangeException(nameof(nq));
        int nb = slots.Length, qb = queryBf16 ? 1 : 0;
        nuint stride = (nuint)slotStride;
        var s = new I2Slots();
        for (int i = 0; i < slots.Length; i++) s.V[i] = slots[i];
        void** a = stackalloc void*[] { &blocks, &cur, &query, &outp, &H, &T, &nq, &nb, &stride, &eps, &qb, &s };
        Launch(_mix, (uint)T, 1, 1, 256, stream, a);
    }

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    private unsafe struct I2Slots
    {
        public fixed int V[MaxMixStates];
    }

    /// <summary><c>out[t] = [rms(cur[t]); rms(msg[t])]</c>, the 2H input of ctrl_down.</summary>
    public void CtrlIn(nint cur, nint msg, nint outp, int H, float eps, int T, nint stream)
    {
        void** a = stackalloc void*[] { &cur, &msg, &outp, &H, &eps };
        Launch(_ctrlIn, (uint)T, 1, 1, 256, stream, a);
    }

    /// <summary><c>y = rmsnorm((cur - tanh(forget) cur) + tanh(gain) msg) * gamma</c>.</summary>
    public void CtrlOut(nint cur, nint msg, nint gainPre, nint forgetPre, nint gamma, nint y, int H, float eps, int T, nint stream)
    {
        void** a = stackalloc void*[] { &cur, &msg, &gainPre, &forgetPre, &gamma, &y, &H, &eps };
        Launch(_ctrlOut, (uint)T, 1, 1, 256, stream, a);
    }

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    private unsafe struct CtrlInB { public fixed long Cur[4]; public fixed long Msg[4]; public fixed long Out[4]; }

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    private unsafe struct CtrlOutB { public fixed long Cur[4]; public fixed long Msg[4]; public fixed long Gain[4]; public fixed long Forget[4]; public fixed long Gamma[4]; public fixed long Y[4]; }

    /// <summary><see cref="CtrlIn"/> for <paramref name="n"/> (1..4) controllers of one visit in one launch (single-row only; bit-identical to n launches). <paramref name="mutant"/>: every controller reads controller 0's operands (test mutant).</summary>
    public void CtrlInBatched(ReadOnlySpan<nint> cur, ReadOnlySpan<nint> msg, ReadOnlySpan<nint> outp, int H, float eps, nint stream, bool mutant = false)
    {
        int n = cur.Length, mut = mutant ? 1 : 0;
        var p = new CtrlInB();
        for (int i = 0; i < n; i++) { p.Cur[i] = cur[i]; p.Msg[i] = msg[i]; p.Out[i] = outp[i]; }
        void** a = stackalloc void*[] { &p, &H, &eps, &mut };
        Launch(_ctrlInB, 1, 1, (uint)n, 256, stream, a);
    }

    /// <summary><see cref="CtrlOut"/> for <paramref name="n"/> (1..4) controllers in one launch (single-row only; bit-identical to n launches).</summary>
    public void CtrlOutBatched(ReadOnlySpan<nint> cur, ReadOnlySpan<nint> msg, ReadOnlySpan<nint> gain, ReadOnlySpan<nint> forget, ReadOnlySpan<nint> gamma, ReadOnlySpan<nint> y, int H, float eps, nint stream, bool mutant = false)
    {
        int n = cur.Length, mut = mutant ? 1 : 0;
        var p = new CtrlOutB();
        for (int i = 0; i < n; i++) { p.Cur[i] = cur[i]; p.Msg[i] = msg[i]; p.Gain[i] = gain[i]; p.Forget[i] = forget[i]; p.Gamma[i] = gamma[i]; p.Y[i] = y[i]; }
        void** a = stackalloc void*[] { &p, &H, &eps, &mut };
        Launch(_ctrlOutB, 1, 1, (uint)n, 256, stream, a);
    }

    /// <summary>One 4-tap causal short convolution with carried state (see the kernel); <paramref name="dyn"/>, <paramref name="add"/> may be 0.</summary>
    public void Conv(nint x, nint w, nint dyn, nint state, nint add, nint y, int C, int T, int heads, bool stateF16, bool roundHistory, nint stream)
    {
        int sf = stateF16 ? 1 : 0, rh = roundHistory ? 1 : 0;
        void** a = stackalloc void*[] { &x, &w, &dyn, &state, &add, &y, &C, &T, &heads, &sf, &rh };
        Launch(_conv, (uint)((C + 63) / 64), 1, 1, 64, stream, a);
    }

    /// <summary>Q / K / V / relative-position clipping and the K / V cache store (see the kernel).</summary>
    public void QkPrep(nint q, nint rel, nint kin, nint vin, nint qclip, nint relclip, nint kc, nint vc, int T, int pos0, int ringCap, bool isGlobal,
                       float qkClip, float relClip, float eps, float logFloor, float logAlpha, int nh, int nkv, int relLen, nint stream, nint posDev = 0)
    {
        int g = isGlobal ? 1 : 0;
        void** a = stackalloc void*[] { &q, &rel, &kin, &vin, &qclip, &relclip, &kc, &vc, &T, &pos0, &ringCap, &g, &qkClip, &relClip, &eps, &logFloor, &logAlpha, &nh, &nkv, &relLen, &posDev };
        Launch(_qkprep, (uint)(nh + 2 * nkv + nh), (uint)T, 1, 128, stream, a);
    }

    /// <summary>Attention of T tokens over the slot's K/V history (see the kernel).</summary>
    public void Attention(nint q, nint rel, nint sink, nint gate, nint kcache, nint vcache, nint relBias, nint outp, int T, int pos0, int nh, int nkv,
                          bool isLocal, int window, int ringCap, int extent, nint stream, nint posDev = 0)
    {
        int l = isLocal ? 1 : 0;
        void** a = stackalloc void*[] { &q, &rel, &sink, &gate, &kcache, &vcache, &relBias, &outp, &T, &pos0, &nh, &nkv, &l, &window, &ringCap, &extent, &posDev };
        Launch(_attn, (uint)nkv, (uint)T, 1, 256, stream, a);
    }

    /// <summary>MoE router + top-k (see the kernel); <paramref name="rdelta"/> is the optional router-logit LoRA delta [T, E] (0 = none).</summary>
    public void Route(nint rw, nint x, nint ebias, nint rdelta, nint sel, nint selw, int H, int E, int topk, float scale, int T, nint stream, nint rg = 0, int gshift = 0)
    {
        void** a = stackalloc void*[] { &rw, &x, &ebias, &rdelta, &sel, &selw, &H, &E, &topk, &scale, &rg, &gshift };
        Launch(_route, (uint)T, 1, 1, 256, stream, a);
    }

    /// <summary>Routed-expert gate / up + SITU over P = T * topk (token, slot) pairs. <paramref name="escale"/> and <paramref name="ldelta"/> may be 0.</summary>
    public void MoeGateUp(I2Wt wt, nint bank, nint x, nint sel, nint escale, nint ldelta, nint h, int ff, int K, int topk, float beta, float lb, int mut, int pairs, nint stream, nint gtab = 0)
    {
        nint fn = wt == I2Wt.Nvfp4 ? _guNv : wt == I2Wt.Q8_0 ? _guQ8 : throw new NotSupportedException($"CUDA Inkling 2 expert banks are NVFP4 or Q8_0, not {wt}.");
        void** a = stackalloc void*[] { &bank, &x, &sel, &escale, &ldelta, &gtab, &h, &ff, &K, &topk, &beta, &lb, &mut };
        Launch(fn, (uint)((ff + 7) / 8), (uint)pairs, 1, 256, stream, a);
    }

    /// <summary>Routed-expert down projection with the routing-weighted sum over the slots, T tokens.</summary>
    public void MoeDown(I2Wt wt, nint bank, nint hin, nint sel, nint selw, nint escale, nint ldelta, nint outp, int N, int K, int topk, int mut, int T, nint stream, nint gtab = 0)
    {
        nint fn = wt == I2Wt.Nvfp4 ? _dnNv : wt == I2Wt.Q8_0 ? _dnQ8 : throw new NotSupportedException($"CUDA Inkling 2 expert banks are NVFP4 or Q8_0, not {wt}.");
        void** a = stackalloc void*[] { &bank, &hin, &sel, &selw, &escale, &ldelta, &gtab, &outp, &N, &K, &topk, &mut };
        Launch(fn, (uint)((N + 7) / 8), (uint)T, 1, 256, stream, a);
    }

    /// <summary>Layer-site DoRA (#2516): <c>y[row, m] *= g[(m + shift) % outDim]</c> in place on the F16 projection output (<paramref name="g"/> the unit's F16 table).</summary>
    public void DoraEpilogue(nint y, nint g, int rows, int outDim, int shift, nint stream)
    {
        long n = (long)rows * outDim;
        void** a = stackalloc void*[] { &y, &g, &rows, &outDim, &shift };
        Launch(_doraEpi, (uint)((n + 255) / 256), 1, 1, 256, stream, a);
    }

    /// <summary>
    /// Layer-site DoRA (#2516), routed experts: <c>out[row * stride + yOff + m] = g of row's routed expert</c> (F16, 1.0 for an expert without a table; a null <paramref name="gtab"/> writes ones) for
    /// <paramref name="rows"/> (token, slot) rows. <paramref name="gtab"/> is an <c>[experts]</c> device array of the experts' g table addresses.
    /// </summary>
    public void DoraExpand(nint gtab, nint sel, nint outp, int rows, int outDim, int stride, int yOff, int shift, nint stream)
    {
        void** a = stackalloc void*[] { &gtab, &sel, &outp, &outDim, &stride, &yOff, &shift };
        Launch(_doraExpand, (uint)((outDim + 255) / 256), (uint)rows, 1, 256, stream, a);
    }

    /// <summary>x = tanh(x / cap) cap over <paramref name="n"/> F32 values.</summary>
    public void Softcap(nint x, long n, float cap, nint stream)
    {
        nuint cnt = (nuint)n;
        void** a = stackalloc void*[] { &x, &cnt, &cap };
        Launch(_softcap, (uint)((n + 255) / 256), 1, 1, 256, stream, a);
    }

    /// <summary>Zero-fills <paramref name="bytes"/> (a multiple of 4) at <paramref name="p"/> on the stream.</summary>
    public void Zero(nint p, long bytes, nint stream)
    {
        if (bytes <= 0) return;
        nuint words = (nuint)(bytes / 4);
        void** a = stackalloc void*[] { &p, &words };
        Launch(_zero, (uint)Math.Min((bytes / 4 + 255) / 256, 65535), 1, 1, 256, stream, a);
    }

    /// <summary>Dense F16-activation LoRA delta: <c>y[t, :] += scale A (B x[t, :])</c> (two stream-ordered launches through <paramref name="tmp"/> [rows, rank], F32 or BF16).</summary>
    public void LoraDense(nint x, nint bF16, nint aF16, nint tmp, nint y, int rows, int inDim, int outDim, int rank, float scale, bool tmpBf16, nint stream, bool truncateTmpMutant = false)
    {
        if (!HasLora) throw new NotSupportedException("CUDA Inkling 2 LoRA: lora_delta_f16.ptx lacks the F16-activation entry points (stale PTX directory); rebuild native/ptx.");
        int tb = tmpBf16 ? (truncateTmpMutant ? 2 : 1) : 0;   // 2 = the test mutant that truncates instead of rounding the BF16 tmp
        const int ROWS = 4;
        void** a = stackalloc void*[] { &x, &bF16, &tmp, &inDim, &rank, &rows, &tb };
        Launch(_loraB, (uint)rank, (uint)((rows + ROWS - 1) / ROWS), 1, 128, stream, a);
        void** b = stackalloc void*[] { &tmp, &aF16, &y, &outDim, &rank, &rows, &scale, &tb };
        Launch(_loraA, (uint)((outDim + 127) / 128), (uint)((rows + ROWS - 1) / ROWS), 1, 128, stream, b);
    }

    /// <summary>
    /// Routed-expert (indexed) F16-activation LoRA delta over <paramref name="rows"/> rows: row p picks the factors of expert <c>sel[p]</c> from the device pointer tables, reads x row
    /// <c>p / xDiv</c>, and WRITES <c>scale A_e (B_e x)</c> to <c>y[p * yStride + yOff + m]</c> (zero for an expert the adapter does not target).
    /// </summary>
    public void LoraIndexed(nint x, nint sel, nint bTab, nint aTab, nint tmp, nint y, int rows, int inDim, int outDim, int rank, float scale, int xDiv, int yStride, int yOff, bool tmpBf16, nint stream, bool truncateTmpMutant = false)
    {
        if (!HasLora) throw new NotSupportedException("CUDA Inkling 2 LoRA: lora_delta_f16.ptx lacks the F16-activation entry points (stale PTX directory); rebuild native/ptx.");
        int tb = tmpBf16 ? (truncateTmpMutant ? 2 : 1) : 0;   // 2 = the test mutant that truncates instead of rounding the BF16 tmp
        void** a = stackalloc void*[] { &x, &sel, &bTab, &tmp, &inDim, &rank, &rows, &xDiv, &tb };
        Launch(_loraBix, (uint)rank, (uint)rows, 1, 128, stream, a);
        void** b = stackalloc void*[] { &tmp, &sel, &aTab, &y, &outDim, &rank, &rows, &scale, &yStride, &yOff, &tb };
        Launch(_loraAix, (uint)((outDim + 127) / 128), (uint)rows, 1, 128, stream, b);
    }

    /// <inheritdoc/>
    public void Dispose() { _mod.Dispose(); _loraMod?.Dispose(); }
}
