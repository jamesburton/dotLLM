using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda.Architectures;

/// <summary>Weight storage kinds the Olala kernels read in place (never widened).</summary>
internal enum OlalaWeightKind
{
    /// <summary>Q8_0: 34-byte blocks of 32 (F16 scale + int8).</summary>
    Q8_0,
    /// <summary>Q6_K: 210-byte superblocks of 256.</summary>
    Q6_K,
    /// <summary>BF16.</summary>
    BF16,
    /// <summary>F32 (router).</summary>
    F32,
}

/// <summary>Launch wrappers over <c>native/ptx/olala.ptx</c> (<c>native/kernels/olala.cu</c>); activations are BF16, state is F32.</summary>
internal sealed unsafe class CudaOlalaKernels : IDisposable
{
    private readonly CudaModule _module;
    private readonly nint[] _gemv1 = new nint[4], _gemv8 = new nint[4], _moeUp = new nint[4], _moeDown = new nint[4], _embed = new nint[4], _embedRaw = new nint[4];
    private readonly nint _route, _geodesic, _mamba, _tpaKv, _tpaCarry, _attn, _combine;
    private readonly nint _loraB, _loraA, _loraMoeB, _loraMoeUp, _loraMoeDown, _loraEmbedGather, _loraAF32y, _l2NormRows, _scaleCols, _scaleColsF32y;

    private static readonly string[] Suffix = ["q8_0", "q6_k", "bf16", "f32"];

    /// <param name="ptxDir">PTX directory.</param>
    /// <param name="f32Activations">Diagnostic arm: load <c>olala_f32act.ptx</c> (F32 stored activations) instead of the shipped BF16 module.</param>
    public CudaOlalaKernels(string ptxDir, bool f32Activations = false)
    {
        _module = CudaModule.LoadFromFile(Path.Combine(ptxDir, f32Activations ? "olala_f32act.ptx" : "olala.ptx"));
        try
        {
            for (int i = 0; i < 4; i++)
            {
                _gemv1[i] = _module.GetFunction($"olala_gemv_{Suffix[i]}_t1");
                _gemv8[i] = _module.GetFunction($"olala_gemv_{Suffix[i]}_t8");
                _moeUp[i] = _module.GetFunction($"olala_moe_up_{Suffix[i]}");
                _moeDown[i] = _module.GetFunction($"olala_moe_down_{Suffix[i]}");
                if (i != (int)OlalaWeightKind.Q6_K) { _embed[i] = _module.GetFunction($"olala_embed_{Suffix[i]}"); _embedRaw[i] = _module.GetFunction($"olala_embed_{Suffix[i]}_raw"); }
            }
            _route = _module.GetFunction("olala_route");
            _geodesic = _module.GetFunction("olala_geodesic");
            _mamba = _module.GetFunction("olala_mamba3_mimo");
            _tpaKv = _module.GetFunction("olala_tpa_kv");
            _tpaCarry = _module.GetFunction("olala_tpa_carry");
            _attn = _module.GetFunction("olala_attn");
            _combine = _module.GetFunction("olala_attn_combine");
            _loraB = _module.GetFunction("olala_lora_b_reduce");
            _loraA = _module.GetFunction("olala_lora_a_apply");
            _loraEmbedGather = _module.GetFunction("olala_lora_embed_gather");   // #2332
            _loraAF32y = _module.GetFunction("olala_lora_a_apply_f32y");
            _l2NormRows = _module.GetFunction("olala_l2norm_rows");
            _scaleCols = _module.GetFunction("olala_lora_scale_cols");   // #2333
            _scaleColsF32y = _module.GetFunction("olala_lora_scale_cols_f32y");
            _loraMoeB = _module.GetFunction("olala_lora_moe_b_reduce");
            _loraMoeUp = _module.GetFunction("olala_lora_moe_up_apply");
            _loraMoeDown = _module.GetFunction("olala_lora_moe_down_apply");
        }
        catch { _module.Dispose(); throw; }
    }

    private static void Launch(nint f, uint gx, uint gy, uint bx, uint smem, nint stream, void** args)
        => CudaDriverApi.cuLaunchKernel(f, gx, gy, 1, bx, 1, 1, smem, stream, (nint)args, 0).ThrowOnError();

    /// <summary>Row byte size of <paramref name="inDim"/> elements of <paramref name="kind"/>.</summary>
    public static long RowBytes(OlalaWeightKind kind, int inDim) => kind switch
    {
        OlalaWeightKind.Q8_0 => inDim / 32L * 34,
        OlalaWeightKind.Q6_K => inDim / 256L * 210,
        OlalaWeightKind.BF16 => inDim * 2L,
        _ => inDim * 4L,
    };

    /// <summary>Whether a row of <paramref name="inDim"/> elements can be read by the kernels (block / vector granularity).</summary>
    public static bool SupportsInDim(OlalaWeightKind kind, int inDim) => kind switch
    {
        OlalaWeightKind.Q8_0 => inDim % 32 == 0,
        OlalaWeightKind.Q6_K => inDim % 256 == 0,
        _ => inDim % 8 == 0,
    };

    /// <summary><c>Y[t][row] = W[row] . X[t]</c>. <paramref name="epi"/>: 0 store, 1 ReLU^2, 2 add <paramref name="aux"/> (BF16 [t][row]).</summary>
    public void Gemv(OlalaWeightKind kind, nint w, int inDim, int outDim, nint x, nint y, int tokens, bool outF32, int epi, nint aux, nint stream)
    {
        ulong rowBytes = (ulong)RowBytes(kind, inDim);
        int f32 = outF32 ? 1 : 0;
        bool single = tokens == 1;
        nint fn = single ? _gemv1[(int)kind] : _gemv8[(int)kind];
        void** args = stackalloc void*[] { &w, &rowBytes, &x, &y, &inDim, &outDim, &tokens, &f32, &epi, &aux };
        Launch(fn, (uint)((outDim + 7) / 8), single ? 1u : (uint)((tokens + 7) / 8), 256, 0, stream, args);
    }

    /// <summary>
    /// Routed-expert up projection: <c>Y[t*K+s] = relu(Up[e_ts] . X[t])^2</c>; <paramref name="relu2"/> false stores the pre-activation (a LoRA delta joins before the
    /// activation, then <see cref="LoraMoeUpApply"/> finishes it).
    /// </summary>
    public void MoeUp(OlalaWeightKind kind, nint bank, long expertBytes, int inDim, int outDim, nint idx, nint x, nint y, int tokens, int k, nint stream, bool relu2 = true)
    {
        ulong eb = (ulong)expertBytes, rb = (ulong)RowBytes(kind, inDim);
        int epi = relu2 ? 1 : 0;
        void** args = stackalloc void*[] { &bank, &eb, &rb, &idx, &x, &y, &inDim, &outDim, &k, &epi };
        Launch(_moeUp[(int)kind], (uint)((outDim + 7) / 8), (uint)(tokens * k), 256, 0, stream, args);
    }

    /// <summary>Routed-expert down projection with the routing-weight sum: <c>Y[t] = sum_s w[t][s] Down[e_ts] . Hid[t*K+s]</c>.</summary>
    public void MoeDown(OlalaWeightKind kind, nint bank, long expertBytes, int inDim, int outDim, nint idx, nint wts, nint hid, nint y, int tokens, int k, nint stream)
    {
        ulong eb = (ulong)expertBytes, rb = (ulong)RowBytes(kind, inDim);
        void** args = stackalloc void*[] { &bank, &eb, &rb, &idx, &wts, &hid, &y, &inDim, &outDim, &k };
        Launch(_moeDown[(int)kind], (uint)((outDim + 7) / 8), (uint)tokens, 256, 0, stream, args);
    }

    /// <summary>
    /// Router + sigmoid + top-K of (score + bias) + renormalisation, fused so scores are never rounded. With a router LoRA site, <paramref name="loraTmp"/> is the
    /// stage-1 <c>tmp[tokens, loraRank]</c> and <paramref name="loraA"/> the F16 A factor <c>[experts, loraRank]</c>; the delta joins each logit in registers before the sigmoid.
    /// <paramref name="loraRank"/> 0 is the unadapted router, unchanged.
    /// </summary>
    public void Route(nint router, nint bias, nint x, nint idx, nint wts, int hidden, int experts, int k, float scale, int tokens, nint stream,
                      nint loraTmp = 0, nint loraA = 0, int loraRank = 0, float loraScale = 0f, int loraMode = 0)
    {
        void** args = stackalloc void*[] { &router, &bias, &x, &idx, &wts, &hidden, &experts, &k, &scale, &loraTmp, &loraA, &loraRank, &loraScale, &loraMode };
        Launch(_route, (uint)tokens, 1, 256, (uint)((hidden + 2 * experts) * 4), stream, args);
    }

    /// <summary>Geodesic residual update <c>x &lt;- rotate(x, g)</c>, in place.</summary>
    public void Geodesic(nint x, nint g, int hidden, float scale, float bias, int layer, int tokens, nint stream)
    {
        void** args = stackalloc void*[] { &x, &g, &hidden, &scale, &bias, &layer };
        Launch(_geodesic, (uint)tokens, 1, 256, 0, stream, args);
    }

    /// <summary>Embedding lookup + L2 normalisation.</summary>
    public void Embed(OlalaWeightKind kind, nint w, int hidden, nint ids, nint output, int tokens, nint stream)
    {
        ulong rb = (ulong)RowBytes(kind, hidden);
        void** args = stackalloc void*[] { &w, &rb, &ids, &output, &hidden };
        Launch(_embed[(int)kind], (uint)tokens, 1, 256, (uint)(hidden * 4), stream, args);
    }

    /// <summary>The raw (un-normalised) lookup rows, for the embedding LoRA (#2332): the delta joins, then <see cref="L2NormRows"/> finishes what <see cref="Embed"/> does in one kernel.</summary>
    public void EmbedRaw(OlalaWeightKind kind, nint w, int hidden, nint ids, nint output, int tokens, nint stream)
    {
        ulong rb = (ulong)RowBytes(kind, hidden);
        void** args = stackalloc void*[] { &w, &rb, &ids, &output, &hidden };
        Launch(_embedRaw[(int)kind], (uint)tokens, 1, 256, (uint)(hidden * 4), stream, args);
    }

    /// <summary>In-place per-row L2 normalisation of the stored rows.</summary>
    public void L2NormRows(nint x, int hidden, int rows, nint stream)
    {
        void** args = stackalloc void*[] { &x, &hidden };
        Launch(_l2NormRows, (uint)rows, 1, 256, 0, stream, args);
    }

    /// <summary>Mamba-3 MIMO step over <paramref name="tokens"/> tokens, one block per head; F32 state updated in place.</summary>
    public void Mamba(nint zxdt, nint dyn, int tokens, nint ssm, nint angle, nint kst, nint vst, nint bnorm, nint cnorm, nint bbias, nint cbias,
                      nint dtbias, nint dskip, nint mimoX, nint mimoZ, nint mimoO, nint y, int heads, int headDim, int state, int rank, int angles,
                      float eps, nint stream)
    {
        void** args = stackalloc void*[] { &zxdt, &dyn, &tokens, &ssm, &angle, &kst, &vst, &bnorm, &cnorm, &bbias, &cbias, &dtbias, &dskip,
                                           &mimoX, &mimoZ, &mimoO, &y, &heads, &headDim, &state, &rank, &angles, &eps };
        Launch(_mamba, (uint)heads, 1, 512, (uint)((3 * rank * state + 3 * angles) * 4), stream, args);
    }

    /// <summary>TPA K/V reconstruction, token shift, K RMSNorm and BF16 cache write.</summary>
    public void TpaKv(nint ak, nint av, nint bk, nint bv, nint sk, nint sv, nint lastK, nint lastV, nint kcache, nint vcache, nint kgain,
                      int posBase, int tokens, int kvHeads, int rank, int headDim, float eps, nint stream)
    {
        void** args = stackalloc void*[] { &ak, &av, &bk, &bv, &sk, &sv, &lastK, &lastV, &kcache, &vcache, &kgain, &posBase, &tokens, &kvHeads, &rank, &headDim, &eps };
        Launch(_tpaKv, (uint)kvHeads, (uint)tokens, 128, 0, stream, args);
    }

    /// <summary>Stores the last token's raw K/V as the F32 token-shift carry.</summary>
    public void TpaCarry(nint ak, nint av, nint bk, nint bv, nint lastK, nint lastV, int tokens, int kvHeads, int rank, int headDim, nint stream)
    {
        void** args = stackalloc void*[] { &ak, &av, &bk, &bv, &lastK, &lastV, &tokens, &kvHeads, &rank, &headDim };
        Launch(_tpaCarry, (uint)kvHeads, 1, 128, 0, stream, args);
    }

    /// <summary>Attention of <paramref name="tokens"/> new tokens over the BF16 history.</summary>
    public void Attention(nint q, nint kc, nint vc, nint output, nint qgain, nint scaler, int posBase, int tokens, int qHeads, int kvHeads, int headDim,
                          int window, float softcap, float eps, nint stream)
    {
        void** args = stackalloc void*[] { &q, &kc, &vc, &output, &qgain, &scaler, &posBase, &qHeads, &kvHeads, &headDim, &window, &softcap, &eps };
        Launch(_attn, (uint)qHeads, (uint)tokens, 256, 0, stream, args);
    }

    /// <summary>Differential combine and output gate.</summary>
    public void Combine(nint attn, nint lam, nint gate, nint output, int tokens, int kvHeads, int group, int headDim, float gateBias, nint stream)
    {
        void** args = stackalloc void*[] { &attn, &lam, &gate, &output, &kvHeads, &group, &headDim, &gateBias };
        Launch(_combine, (uint)tokens, 1, 256, 0, stream, args);
    }

    /// <summary>Rows of tokens served by one block of the dense LoRA kernels (must match <c>LORA_ROWS</c> in olala.cu).</summary>
    private const int LoraRows = 4;

    /// <summary>
    /// Dense LoRA delta <c>y[t,:] = epi(y[t,:] + scale * A (B x[t,:]))</c> on stored activations (<paramref name="relu2"/>: ReLU^2 of the sum, for the sites whose
    /// base GEMV ran without its fused activation). F16 factors <paramref name="b"/> <c>[rank, inDim]</c>, <paramref name="a"/> <c>[outDim, rank]</c>; two stream-ordered launches
    /// through <paramref name="tmp"/> <c>[rows, rank]</c> (F32, or BF16 per <paramref name="tmpMode"/>: 1 round-to-nearest-even, 2 truncation = test mutant).
    /// </summary>
    public void LoraDelta(nint x, nint b, nint a, nint tmp, nint y, int rows, int inDim, int outDim, int rank, float scale, int tmpMode, bool relu2, nint stream, int rankA = -1)
    {
        if (rankA < 0) rankA = rank;
        uint tiles = (uint)((rows + LoraRows - 1) / LoraRows);
        int epi = relu2 ? 1 : 0;
        void** a1 = stackalloc void*[] { &x, &b, &tmp, &inDim, &rank, &rows, &tmpMode };
        Launch(_loraB, (uint)rank, tiles, 128, 0, stream, a1);
        void** a2 = stackalloc void*[] { &tmp, &a, &y, &outDim, &rankA, &rows, &scale, &tmpMode, &epi };
        Launch(_loraA, (uint)((outDim + 127) / 128), tiles, 128, 0, stream, a2);
    }

    /// <summary>DoRA (#2333): <c>x[row, c] *= g[c]</c> on the stored activations (<paramref name="f32y"/> false) or on F32 rows (the logits). <paramref name="mutant"/>: 1 shifted g, 2 reversed g.</summary>
    public void LoraScaleCols(nint x, nint g, int rows, int cols, bool f32y, nint stream, int mutant = 0)
    {
        void** a = stackalloc void*[] { &x, &g, &rows, &cols, &mutant };
        long n = (long)rows * cols;
        Launch(f32y ? _scaleColsF32y : _scaleCols, (uint)Math.Min(65535L, (n + 255) / 256), 1, 256, 0, stream, a);
    }

    /// <summary>Embedding-LoRA stage 1 (#2332): <c>tmp[t, r] = B[r, token_t]</c> (F32 tmp, exact copy of the F16 factor). <paramref name="mutant"/>: 1 token + 1, 2 row-major.</summary>
    public void LoraEmbedGather(nint ids, nint b, nint tmp, int vocab, int rank, int rows, nint stream, int mutant = 0)
    {
        void** a = stackalloc void*[] { &ids, &b, &tmp, &vocab, &rank, &rows, &mutant };
        Launch(_loraEmbedGather, (uint)Math.Min(65535, (rank + 127) / 128), (uint)rows, 128, 0, stream, a);
    }

    /// <summary>Stage 2 alone on the stored activations (#2332): <c>y = y + scale * A tmp</c> over F32 <paramref name="tmp"/> (mode 0), no epilogue.</summary>
    public void LoraApplyStage2(nint tmp, nint a, nint y, int rows, int outDim, int rank, float scale, int tmpMode, nint stream)
    {
        uint tiles = (uint)((rows + LoraRows - 1) / LoraRows);
        int epi = 0;
        void** a2 = stackalloc void*[] { &tmp, &a, &y, &outDim, &rank, &rows, &scale, &tmpMode, &epi };
        Launch(_loraA, (uint)((outDim + 127) / 128), tiles, 128, 0, stream, a2);
    }

    /// <summary>Stage 2 into F32 rows (#2332, the logits): <c>y += scale * A tmp</c>.</summary>
    public void LoraApplyStage2F32(nint tmp, nint a, nint y, int rows, int outDim, int rank, float scale, int tmpMode, nint stream)
    {
        uint tiles = (uint)((rows + LoraRows - 1) / LoraRows);
        void** a2 = stackalloc void*[] { &tmp, &a, &y, &outDim, &rank, &rows, &scale, &tmpMode };
        Launch(_loraAF32y, (uint)((outDim + 127) / 128), tiles, 128, 0, stream, a2);
    }

    /// <summary>Stage 1 only (the router LoRA: <paramref name="tmp"/> <c>[rows, rank]</c> is consumed by <see cref="Route"/>).</summary>
    public void LoraStage1(nint x, nint b, nint tmp, int rows, int inDim, int rank, int tmpMode, nint stream)
    {
        uint tiles = (uint)((rows + LoraRows - 1) / LoraRows);
        void** a1 = stackalloc void*[] { &x, &b, &tmp, &inDim, &rank, &rows, &tmpMode };
        Launch(_loraB, (uint)rank, tiles, 128, 0, stream, a1);
    }

    /// <summary>Routed-expert LoRA stage 1: <c>tmp[a] = B_e(a) x[row(a)]</c> over the per-expert factor pointer table <paramref name="bTable"/>.</summary>
    public void LoraMoeStage1(nint x, nint bTable, nint idx, nint tmp, int inDim, int rank, int k, bool perSlotInput, int rows, int tmpMode, nint stream)
    {
        int perSlot = perSlotInput ? 1 : 0;
        void** args = stackalloc void*[] { &x, &bTable, &idx, &tmp, &inDim, &rank, &k, &perSlot, &tmpMode };
        Launch(_loraMoeB, (uint)rank, (uint)rows, 128, 0, stream, args);
    }

    /// <summary>Routed-expert up LoRA stage 2 and the ReLU^2 of every (token, slot) row (the base up ran without it).</summary>
    public void LoraMoeUpApply(nint tmp, nint aTable, nint idx, nint y, int outDim, int rank, float scale, int tmpMode, int rows, nint stream)
    {
        void** args = stackalloc void*[] { &tmp, &aTable, &idx, &y, &outDim, &rank, &scale, &tmpMode };
        Launch(_loraMoeUp, (uint)((outDim + 127) / 128), (uint)rows, 128, 0, stream, args);
    }

    /// <summary>Routed-expert down LoRA stage 2: adds the routing-weighted delta to the already summed output.</summary>
    public void LoraMoeDownApply(nint tmp, nint aTable, nint idx, nint wts, nint y, int outDim, int rank, int k, float scale, int tmpMode, int tokens, nint stream)
    {
        void** args = stackalloc void*[] { &tmp, &aTable, &idx, &wts, &y, &outDim, &rank, &k, &scale, &tmpMode };
        Launch(_loraMoeDown, (uint)((outDim + 127) / 128), (uint)tokens, 128, 0, stream, args);
    }

    public void Dispose() => _module.Dispose();
}
