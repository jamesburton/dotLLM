using System.Runtime.InteropServices;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda.Architectures;

/// <summary>Test-only defects of the Neutrino-2 CUDA kernels (the <c>mut</c> parameters of <c>native/kernels/neutrino2.cu</c>; CLAUDE.md "Prove the Test Can Fail"). Production passes <see cref="None"/>.</summary>
[Flags]
internal enum N2KernelMutant
{
    /// <summary>The real kernels.</summary>
    None = 0,
    /// <summary>Trellis: the codeword is rotated one element further.</summary>
    TrellisRotationPlusOne = 1,
    /// <summary>Trellis: the sign bit of element 0 is ignored.</summary>
    TrellisSignBitDropped = 2,
    /// <summary>Trellis: the state window ends one bit early.</summary>
    TrellisWindowShifted = 4,
    /// <summary>Trellis: the per-row alpha of the next row is used.</summary>
    TrellisAlphaNextRow = 8,
    /// <summary>nf: adjacent levels are swapped.</summary>
    NfLevelsSwapped = 1 << 8,
    /// <summary>nf: the EoRA epilogue is dropped.</summary>
    EoraDropped = 1 << 9,
    /// <summary>r51: the sign vector is ignored.</summary>
    R51SignsDropped = 1 << 10,
    /// <summary>r51: Q and its transpose are swapped.</summary>
    R51QTransposed = 1 << 11,
    /// <summary>q8_g64: the scale of the next group is used.</summary>
    Q8G64WrongScaleIndex = 1 << 12,
    /// <summary>LM head: the logit is written at the sorted position (the head permutation is ignored).</summary>
    HeadPermutationDropped = 1 << 13,
}

/// <summary>
/// Typed launchers of <c>native/kernels/neutrino2.cu</c> (#2510): the Neutrino-2 decoders of the CUDA Inkling 2 host. Every method only enqueues work on the stream it is given; nothing synchronises.
/// Pointers are device addresses. <see cref="Mutant"/> is a test seam (default none).
/// </summary>
internal sealed unsafe class CudaNeutrino2Kernels : IDisposable
{
    /// <summary>File name of the kernel module.</summary>
    public const string PtxName = "neutrino2.ptx";

    private readonly CudaModule _mod;
    private readonly nint _q8N1B;
    private readonly nint _r51, _nf4N1, _nf4N8, _nf5N1, _nf5N8, _f16N1, _f16N8, _q8N1, _q8N8, _route, _gu, _dn, _embed, _headN1, _headN4;
    private readonly nint _guR1, _dnR1;
    private readonly int _r1Blocks;

    /// <summary>Test seam: the deliberate kernel defect(s) to apply (default none).</summary>
    public N2KernelMutant Mutant { get; set; }

    /// <summary>Loads <c>neutrino2.ptx</c> from <paramref name="ptxDir"/>.</summary>
    public CudaNeutrino2Kernels(string ptxDir)
    {
        string path = Path.Combine(ptxDir, PtxName);
        if (!File.Exists(path)) throw new FileNotFoundException($"CUDA Neutrino-2 requires '{path}'. Rebuild the native PTX (native/build_ptx.bat).", path);
        _mod = CudaModule.LoadFromFile(path);
        try
        {
            _r51 = _mod.GetFunction("n2_r51");
            _nf4N1 = _mod.GetFunction("n2_nf_gemm_b4_n1"); _nf4N8 = _mod.GetFunction("n2_nf_gemm_b4_n8");
            _nf5N1 = _mod.GetFunction("n2_nf_gemm_b5_n1"); _nf5N8 = _mod.GetFunction("n2_nf_gemm_b5_n8");
            _f16N1 = _mod.GetFunction("n2_gemm_f16_n1"); _f16N8 = _mod.GetFunction("n2_gemm_f16_n8");
            _q8N1 = _mod.GetFunction("n2_gemm_q8g64_n1"); _q8N1B = _mod.GetFunction("n2_gemm_q8g64_n1_b"); _q8N8 = _mod.GetFunction("n2_gemm_q8g64_n8");
            _route = _mod.GetFunction("n2_route_q8g64");
            _gu = _mod.GetFunction("n2_moe_gate_up"); _dn = _mod.GetFunction("n2_moe_down");
            _embed = _mod.GetFunction("n2_embed");
            (_guR1, _dnR1, _r1Blocks) = LoadSingleRow(_mod);
            _headN1 = _mod.GetFunction("n2_head_n1"); _headN4 = _mod.GetFunction("n2_head_n4");
        }
        catch { _mod.Dispose(); throw; }
    }

    /// <summary>Dynamic shared memory of the single-row trellis kernels (<c>N2R1_SMEM_BYTES</c>: 47,104 state-table entries, the 1024-word LUT and the down kernel's combine buffer).</summary>
    internal const int SingleRowSmemBytes = 47104 * 2 + 4096 + 1024;

    /// <summary>
    /// Whether the single-row (T = 1) trellis gate / up and down kernels are used when their scope holds (#2542). They are bit-identical to the general kernels (same per-lane order, same warp
    /// reduction), so the default is <see cref="SingleRowDefault"/>; a host or a test sets it per instance. False also when the device cannot give a block <see cref="SingleRowSmemBytes"/>.
    /// </summary>
    public bool SingleRowTrellis { get; set; }

    /// <summary>The environment default of <see cref="SingleRowTrellis"/>: <c>DOTLLM_N2_CUDA_TRELLIS_R1</c> (only <c>0</c> turns it off).</summary>
    internal static bool SingleRowDefault => Environment.GetEnvironmentVariable("DOTLLM_N2_CUDA_TRELLIS_R1") is not "0";

    /// <summary>False when the PTX or the device cannot run the single-row kernels (the launchers then use the general kernels).</summary>
    public bool SingleRowAvailable => _guR1 != 0;

    /// <summary>Number of single-row trellis launches issued (test observation).</summary>
    public long SingleRowLaunches { get; private set; }

    private static (nint Gu, nint Dn, int Blocks) LoadSingleRow(CudaModule mod)
    {
        nint gu = 0, dn = 0;
        try { gu = mod.GetFunction("n2_moe_gate_up_r1"); dn = mod.GetFunction("n2_moe_down_r1"); } catch { return (0, 0, 0); }   // an older PTX without them
        if (CudaDriverApi.cuCtxGetDevice(out int dev) != 0) return (0, 0, 0);
        if (CudaDriverApi.cuDeviceGetAttribute(out int optin, CudaDriverApi.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev) != 0 || optin < SingleRowSmemBytes) return (0, 0, 0);
        if (CudaDriverApi.cuDeviceGetAttribute(out int sms, CudaDriverApi.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != 0 || sms <= 0) return (0, 0, 0);
        foreach (nint f in new[] { gu, dn })
        {
            if (CudaDriverApi.cuFuncSetAttribute(f, CudaDriverApi.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, SingleRowSmemBytes) != 0) return (0, 0, 0);
            CudaDriverApi.cuFuncSetAttribute(f, CudaDriverApi.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
        }
        return (gu, dn, sms);
    }

    private static void Launch(nint fn, uint gx, uint gy, uint bx, nint stream, void** args, uint smem = 0)
    { CudaInkling2Kernels.LaunchCount++; CudaDriverApi.cuLaunchKernel(fn, gx, gy, 1, bx, 1, 1, smem, stream, (nint)args, 0).ThrowOnError(); }

    private int TrellisMut => (int)Mutant & 15;
    private int NfMut => (Mutant.HasFlag(N2KernelMutant.NfLevelsSwapped) ? 1 : 0) | (Mutant.HasFlag(N2KernelMutant.EoraDropped) ? 2 : 0);
    private int R51Mut => (Mutant.HasFlag(N2KernelMutant.R51SignsDropped) ? 1 : 0) | (Mutant.HasFlag(N2KernelMutant.R51QTransposed) ? 2 : 0);
    private int Q8Mut => Mutant.HasFlag(N2KernelMutant.Q8G64WrongScaleIndex) ? 1 : 0;

    /// <summary>r51 rotation of <paramref name="rows"/> F16 rows of width <paramref name="n"/>: <c>y = T x</c>, or <c>T^T x</c> with <paramref name="inverse"/>. x and y may alias.</summary>
    public void R51(nint x, nint sg, nint q, nint y, int n, int k, bool inverse, int rows, nint stream)
    {
        if (n > 4096 || n % k != 0 || ((n / k) & (n / k - 1)) != 0) throw new ArgumentException($"r51: n = {n}, k = {k} (n <= 4096, n / k a power of two).");
        int inv = inverse ? 1 : 0, mut = R51Mut;
        void** a = stackalloc void*[] { &x, &sg, &q, &y, &n, &k, &inv, &mut };
        Launch(_r51, (uint)rows, 1, 256, stream, a);
    }

    /// <summary>
    /// nf projection <c>y[T, M] = W'[M, K] xr[T, K]</c> (+ EoRA <c>A[M, rank] bx[T, rank]</c> when <paramref name="rank"/> &gt; 0), W' read in place (server row-major layout, <paramref name="bits"/> 4 or 5).
    /// </summary>
    public void NfGemm(int bits, nint w, nint sc, nint eoraA, nint bx, nint xr, nint y, int M, int K, int rank, int T, nint stream)
    {
        int g = bits == 4 ? 128 : bits == 5 ? 64 : throw new NotSupportedException($"nf {bits}-bit is not supported by the CUDA kernel (4 and 5 are).");
        if (K % g != 0) throw new ArgumentException($"nf{bits}: K = {K} is not a multiple of the scale group {g}.", nameof(K));
        nint n1 = bits == 4 ? _nf4N1 : _nf5N1, n8 = bits == 4 ? _nf4N8 : _nf5N8;
        int mut = NfMut;
        int full = T / 8 * 8, rest = T - full;
        uint gx = (uint)((M + 7) / 8);
        if (full > 0)
        {
            void** a = stackalloc void*[] { &w, &sc, &eoraA, &bx, &xr, &y, &M, &K, &rank, &mut };
            Launch(n8, gx, (uint)(full / 8), 256, stream, a);
        }
        if (rest > 0)
        {
            nint xo = xr + (nint)((long)full * K * sizeof(ushort)), yo = y + (nint)((long)full * M * sizeof(ushort)), bo = bx == 0 ? 0 : bx + (nint)((long)full * rank * sizeof(ushort));
            void** a = stackalloc void*[] { &w, &sc, &eoraA, &bo, &xo, &yo, &M, &K, &rank, &mut };
            Launch(n1, gx, (uint)rest, 256, stream, a);
        }
    }

    /// <summary><c>y[T, M] = W[M, K] x[T, K]</c>, F16 out: W is f16 (<paramref name="q8g64"/> false: the EoRA B factor) or a q8_g64 blob (codes, then f16 scales per 64).</summary>
    public void Gemm(bool q8g64, nint w, nint x, nint y, int M, int K, int T, nint stream)
    {
        if ((K & 7) != 0 || (q8g64 && K % 64 != 0)) throw new ArgumentException($"Neutrino-2 GEMM: K = {K} (multiple of 8; of 64 for q8_g64).", nameof(K));
        nint n1 = q8g64 ? _q8N1 : _f16N1, n8 = q8g64 ? _q8N8 : _f16N8;
        int mut = q8g64 ? Q8Mut : 0;
        int full = T / 8 * 8, rest = T - full;
        uint gx = (uint)((M + 7) / 8);
        if (full > 0)
        {
            void** a = stackalloc void*[] { &w, &x, &y, &M, &K, &mut };
            Launch(n8, gx, (uint)(full / 8), 256, stream, a);
        }
        if (rest > 0)
        {
            nint xo = x + (nint)((long)full * K * sizeof(ushort)), yo = y + (nint)((long)full * M * sizeof(ushort));
            void** a = stackalloc void*[] { &w, &xo, &yo, &M, &K, &mut };
            Launch(n1, gx, (uint)rest, 256, stream, a);
        }
    }

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    private struct GemmB { public unsafe fixed long W[6]; public unsafe fixed long X[6]; public unsafe fixed long Y[6]; }

    /// <summary>
    /// Up to six single-row q8_g64 GEMVs sharing (M, K) in one launch (grid z = matrix; the single-matrix block body, so bit-identical to separate <see cref="Gemm"/> launches at T = 1).
    /// <paramref name="mutant"/>: every matrix reads matrix 0's weights and input (test mutant).
    /// </summary>
    public void GemmQ8Batched(ReadOnlySpan<nint> w, ReadOnlySpan<nint> x, ReadOnlySpan<nint> y, int M, int K, nint stream, bool mutant = false)
    {
        if ((K & 7) != 0 || K % 64 != 0 || w.Length is < 1 or > 6) throw new ArgumentException($"Neutrino-2 batched GEMM: K = {K}, {w.Length} matrices.");
        var p = new GemmB();
        for (int i = 0; i < w.Length; i++) { p.W[i] = w[i]; p.X[i] = x[i]; p.Y[i] = y[i]; }
        int mut = Q8Mut | (mutant ? 2 : 0);
        void** a = stackalloc void*[] { &p, &M, &K, &mut };
        CudaInkling2Kernels.LaunchCount++;
        CudaDriverApi.cuLaunchKernel(_q8N1B, (uint)((M + 7) / 8), 1, (uint)w.Length, 256, 1, 1, 0, stream, (nint)a, 0).ThrowOnError();
    }

    /// <summary>MoE router + top-k over a q8_g64 router blob <c>[E, H]</c> (see <c>n2_route_q8g64</c>); <paramref name="rdelta"/> is the optional router-logit LoRA delta (0 = none).</summary>
    public void Route(nint rw, nint x, nint ebias, nint rdelta, nint sel, nint selw, int H, int E, int topk, float scale, int T, nint stream, nint rg = 0, int gshift = 0)
    {
        if (H > 4096 || H % 64 != 0 || E > 1024 || topk > 16) throw new ArgumentException($"Neutrino-2 router: H {H}, E {E}, top-{topk}.");
        int mut = Q8Mut;
        void** a = stackalloc void*[] { &rw, &x, &ebias, &rdelta, &sel, &selw, &H, &E, &topk, &scale, &rg, &gshift, &mut };
        Launch(_route, (uint)T, 1, 256, stream, a);
    }

    /// <summary>
    /// The composite codeword table of a LUT: for each of the 65,536 trellis states the four final int8 elements of <c>codeword(map[state])</c> (rotation and signs applied), element 0 in the low byte.
    /// Null when the LUT holds -128 (its negation does not fit int8): the kernels then take the two-table path.
    /// </summary>
    public static uint[]? CompositeCodewords(ReadOnlySpan<sbyte> lut, ReadOnlySpan<ushort> map)
    {
        if (lut.Length != 4096 || map.Length != 65536) throw new ArgumentException("the LUT must be 1024 x 4 int8 and the state table 65,536 codes.");
        if (lut.Contains((sbyte)-128)) return null;
        var t = new uint[65536];
        Span<int> c = stackalloc int[4];
        for (int s = 0; s < 65536; s++)
        {
            int code = map[s], j = code & 1023, r = code >> 14, sg = (code >> 10) & 15;
            for (int e = 0; e < 4; e++)
            {
                int v = lut[j * 4 + ((e + r) & 3)];          // rotate left by r elements
                c[e] = (sg & (8 >> e)) != 0 ? -v : v;          // sign bit (3 - e) negates element e
            }
            t[s] = (uint)(byte)(sbyte)c[0] | ((uint)(byte)(sbyte)c[1] << 8) | ((uint)(byte)(sbyte)c[2] << 16) | ((uint)(byte)(sbyte)c[3] << 24);
        }
        return t;
    }

    /// <summary>Trellis routed-expert gate / up + SITU over <paramref name="pairs"/> (token, slot) pairs. <paramref name="reg"/>: alpha then payloads; <paramref name="etab"/>: per expert (payload offset, rate); <c>cwt</c>: the optional composite codeword table (one gather per step).</summary>
    public void MoeGateUp(nint reg, nint etab, nint lut, nint tab, nint x, nint sel, nint ldelta, nint gtab, nint h, int ff, int K, int topk, float beta, float lb, float cbNorm, int lmut, int pairs, nint stream, nint cwt = 0)
    {
        if (K % 576 != 0) throw new ArgumentException($"trellis K = {K} is not a multiple of 576.", nameof(K));
        int mut = TrellisMut;
        if (SingleRowTrellis && _guR1 != 0 && cwt == 0 && pairs == topk && (mut & 4) == 0 && (K / 576 == 2 || K / 576 == 4))
        {
            void** r = stackalloc void*[] { &reg, &etab, &lut, &tab, &x, &sel, &ldelta, &gtab, &h, &ff, &K, &topk, &beta, &lb, &cbNorm, &mut, &lmut };
            SingleRowLaunches++;
            Launch(_guR1, (uint)_r1Blocks, 1, 512, stream, r, SingleRowSmemBytes);
            return;
        }
        void** a = stackalloc void*[] { &reg, &etab, &lut, &tab, &x, &sel, &ldelta, &gtab, &h, &ff, &K, &topk, &beta, &lb, &cbNorm, &mut, &lmut, &cwt };
        Launch(_gu, (uint)((ff + 7) / 8), (uint)pairs, 256, stream, a);
    }

    /// <summary>Trellis routed-expert down projection with the routing-weighted sum over the slots, T tokens.</summary>
    public void MoeDown(nint reg, nint etab, nint lut, nint tab, nint hin, nint sel, nint selw, nint ldelta, nint gtab, nint outp, int N, int K, int topk, float cbNorm, int lmut, int T, nint stream, nint cwt = 0)
    {
        if (K % 576 != 0) throw new ArgumentException($"trellis K = {K} is not a multiple of 576.", nameof(K));
        int mut = TrellisMut;
        if (SingleRowTrellis && _dnR1 != 0 && cwt == 0 && T == 1 && topk == 8 && (mut & 4) == 0 && (K / 576 == 2 || K / 576 == 4))
        {
            void** r = stackalloc void*[] { &reg, &etab, &lut, &tab, &hin, &sel, &selw, &ldelta, &gtab, &outp, &N, &K, &topk, &cbNorm, &mut, &lmut };
            SingleRowLaunches++;
            Launch(_dnR1, (uint)_r1Blocks, 1, 512, stream, r, SingleRowSmemBytes);
            return;
        }
        void** a = stackalloc void*[] { &reg, &etab, &lut, &tab, &hin, &sel, &selw, &ldelta, &gtab, &outp, &N, &K, &topk, &cbNorm, &mut, &lmut, &cwt };
        Launch(_dn, (uint)((N + 7) / 8), (uint)T, 256, stream, a);
    }

    /// <summary>Device pointers of the embedding entries (the kernel's <c>N2Embed</c>).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct EmbedPtrs
    {
        /// <summary>Tier of each token (u8), row of each token inside its tier (u32), then per tier: nf4 codes / scales, nf3 codes / scales, trellis payload / alpha, plain f32 rows.</summary>
        public nint Tier, RowOf, Q4, S4, Q3, S3, Tail, TailAl, T0;
    }

    /// <summary>Token embedding from the tiered vocabulary: <c>y[t] = rmsnorm(E[ids[t]]) * gamma</c>, or the raw row when <paramref name="norm"/> is false.</summary>
    public void Embed(in EmbedPtrs e, nint ids, nint gamma, nint y, nint sg, nint q, nint lut, nint tab, int H, int vocab, float eps, int k, float cbNorm, bool norm, int T, nint stream)
    {
        if (H > 4096 || H % 576 != 0 || H % 128 != 0) throw new ArgumentException($"Neutrino-2 embedding: H = {H}.", nameof(H));
        EmbedPtrs ep = e;
        int nm = norm ? 1 : 0, mut = TrellisMut | (Mutant.HasFlag(N2KernelMutant.NfLevelsSwapped) ? 16 : 0);
        void** a = stackalloc void*[] { &ep, &ids, &gamma, &y, &sg, &q, &lut, &tab, &H, &vocab, &eps, &k, &cbNorm, &nm, &mut };
        Launch(_embed, (uint)T, 1, 256, stream, a);
    }

    /// <summary>Device pointers and tier sizes of the LM head (the kernel's <c>N2Head</c>).</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct HeadPtrs
    {
        /// <summary>Tier payloads / scales, the trellis alpha, the plain f16 rows and the head permutation (token -> sorted position).</summary>
        public nint T1q, T1s, T2q, T2s, T3, T3al, T0, InvPerm;
        /// <summary>Tier row counts and the first plain row's position.</summary>
        public int N1, N2, N3, Vb;
    }

    /// <summary>LM head over the tiered vocabulary: F32 <c>logits[rows, NV]</c> from the rotated (<paramref name="xr"/>) and unrotated (<paramref name="xu"/>) final hidden rows.</summary>
    public void Head(in HeadPtrs hd, nint lut, nint tab, nint xr, nint xu, nint y, int NV, int C, float cbNorm, int rows, nint stream)
    {
        if (C % 576 != 0 || C % 128 != 0) throw new ArgumentException($"Neutrino-2 head: C = {C}.", nameof(C));
        HeadPtrs hp = hd;
        int mut = TrellisMut | (Mutant.HasFlag(N2KernelMutant.NfLevelsSwapped) ? 16 : 0) | (Mutant.HasFlag(N2KernelMutant.HeadPermutationDropped) ? 32 : 0);
        int full = rows / 4 * 4, rest = rows - full;
        uint gx = (uint)((NV + 7) / 8);
        if (full > 0)
        {
            void** a = stackalloc void*[] { &hp, &lut, &tab, &xr, &xu, &y, &NV, &C, &cbNorm, &mut };
            Launch(_headN4, gx, (uint)(full / 4), 256, stream, a);
        }
        if (rest > 0)
        {
            nint xro = xr + (nint)((long)full * C * sizeof(ushort)), xuo = xu + (nint)((long)full * C * sizeof(ushort)), yo = y + (nint)((long)full * NV * sizeof(float));
            void** a = stackalloc void*[] { &hp, &lut, &tab, &xro, &xuo, &yo, &NV, &C, &cbNorm, &mut };
            Launch(_headN1, gx, (uint)rest, 256, stream, a);
        }
    }

    /// <inheritdoc/>
    public void Dispose() => _mod.Dispose();
}
