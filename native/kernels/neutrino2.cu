// Neutrino-2 (Fermion Research's compressed Inkling-2-Mini) CUDA decoders (issue #2510, epic #2494).
//
// The CUDA counterparts of native/vulkan/shaders/n2_*.glsl; the semantics are those of the CPU reference decoders (Neutrino2Codecs, docs/NEUTRINO2_FORMAT.md), which every
// kernel is tested against. They plug into the CUDA Inkling 2 host (inkling2.cu) and follow its conventions.
// Precision (CLAUDE.md "Precision & Expansion Rules"):
//   * Every stored activation is F16 (`half`); every kernel accumulates and reduces in F32 registers / shared memory and rounds once, on the store. The logits are F32.
//   * The compressed weights are read IN PLACE from the container bytes: nf (3 / 4 / 5-bit Lloyd-Max codes with f16 group scales), q8_g64 (uint8 codes with f16 scales per 64),
//     trellis (hyb_l16_tb: an MSB-first bitstream whose 16-bit sliding windows index the measured state -> code table and the 1024 x 4 int8 LUT), bf16 / f16 natives.
//     Nothing is expanded to a wider stored copy; a codeword exists only in registers.
// All pointer arithmetic that can exceed 2^31 uses size_t (CUDA `long` is 32-bit on Windows).
// The `mut` parameters are TEST-ONLY deliberate defects (CLAUDE.md "Prove the Test Can Fail"); production passes 0.
//
// NOT compiled with --use_fast_math (SITU uses tanhf / expf).

#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>

// ───────────────────────────── helpers ─────────────────────────────

__device__ __forceinline__ float n2_h2f(half h) { return __half2float(h); }
__device__ __forceinline__ half n2_f2h(float f) { return __float2half_rn(f); }
__device__ __forceinline__ float n2_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float n2_tanh(float x) { return tanhf(fminf(fmaxf(x, -20.0f), 20.0f)); }

__device__ __forceinline__ float n2_warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Block sum of one float per thread of a 256-thread block; every thread receives the total. Ends with a barrier.
__device__ __forceinline__ float n2_block_sum(float v, float* part /* [8] shared */)
{
    v = n2_warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < 8; i++) t += part[i];
    __syncthreads();
    return t;
}

// 8 halves of a 16-byte load -> floats.
__device__ __forceinline__ void n2_unpack8(const uint4& u, float* f)
{
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; i++) { float2 p = __half22float2(h[i]); f[2 * i] = p.x; f[2 * i + 1] = p.y; }
}

// SITU, the MoE activation (Inkling2Ops.Situ).
__device__ __forceinline__ float n2_situ(float g, float u, float beta, float lb)
{
    float act = n2_tanh(g * (1.0f / beta)) * beta;
    act *= n2_sigmoid(g);
    if (lb > 0.0f) u = n2_tanh(u * (1.0f / lb)) * lb;
    return act * u;
}

// ───────────────────────────── nf level tables (Lloyd-Max, Neutrino2Codecs.Nf{3,4,5}Levels) ─────────────────────────────

__device__ __constant__ float n2_nf3[8] = { -2.1519f, -1.3439f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3439f, 2.1519f };
__device__ __constant__ float n2_nf4[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f };
__device__ __constant__ float n2_nf5[32] = {
    -3.2604f, -2.6907f, -2.3173f, -2.0283f, -1.7868f, -1.5758f, -1.3859f, -1.2114f,
    -1.0484f, -0.8942f, -0.7468f, -0.6046f, -0.4665f, -0.3312f, -0.1979f, -0.0659f,
     0.0659f,  0.1979f,  0.3312f,  0.4665f,  0.6046f,  0.7468f,  0.8942f,  1.0484f,
     1.2114f,  1.3859f,  1.5758f,  1.7868f,  2.0283f,  2.3173f,  2.6907f,  3.2604f };

#define N2_MUT_NF_LEVELS 1      // nf: adjacent levels swapped (code ^ 1)
#define N2_MUT_TR_ROT 1         // trellis: codeword rotated one element further
#define N2_MUT_TR_SIGN 2        // trellis: the sign bit of element 0 is ignored
#define N2_MUT_TR_WINDOW 4      // trellis: the state window ends one bit early
#define N2_MUT_TR_ALPHA 8       // trellis: the per-row alpha of the NEXT row is used
#define N2_MUT_R51_SIGNS 1      // r51: the sign vector is ignored
#define N2_MUT_R51_QT 2         // r51: Q and Q^T swapped
#define N2_MUT_Q8_SCALE 1       // q8_g64: the scale of the next group is used
#define N2_MUT_HEAD_NF 16       // head / embed: nf levels swapped (trellis bits 1 / 2 / 4 keep their meaning)
#define N2_MUT_HEAD_PERM 32     // head: the logit is written at the sorted position instead of the token (inv_perm ignored)
#define N2_MUT_EORA 2           // nf: the EoRA epilogue is dropped

// ───────────────────────────── r51 rotation of a row held in shared memory ─────────────────────────────
// Forward: x <- (Q (x) H_m/sqrt(m)) diag(sg) x ; inverse: x <- diag(sg) (Q^T (x) H_m/sqrt(m)) x   (Neutrino2Codecs.ApplyR51 / ApplyR51Inverse).
// `r` is the row in shared memory (n <= 4096, n = k * m with m a power of two); 256 threads. Every function leaves the row consistent behind a barrier.

__device__ __forceinline__ void n2_r51_fwht(float* r, const int n, const int m)
{
    const int tid = threadIdx.x, hm = m >> 1;
    for (int h = 1; h < m; h <<= 1)
    {
        for (int idx = tid; idx < (n >> 1); idx += 256)
        {
            const int a = idx / hm, j = idx - a * hm;
            const int p = a * m + (j / h) * (2 * h) + (j % h), q = p + h;
            const float u = r[p], v = r[q];
            r[p] = u + v; r[q] = u - v;
        }
        __syncthreads();
    }
}

// Q (or Q^T) mix across the k blocks, with the 1/sqrt(m) of the Hadamard folded in.
__device__ __forceinline__ void n2_r51_qmix(float* r, const float* __restrict__ qm, const int n, const int k, const int m, const int transpose)
{
    const int tid = threadIdx.x;
    const float inv = 1.0f / sqrtf((float)m);
    float tmp[16];   // n / 256 <= 16
    int c = 0;
    for (int o = tid; o < n; o += 256, ++c)
    {
        const int a = o / m, b = o - a * m;
        float s = 0.0f;
        for (int j = 0; j < k; j++) s = fmaf(transpose ? qm[j * k + a] : qm[a * k + j], r[j * m + b], s);
        tmp[c] = s * inv;
    }
    __syncthreads();
    c = 0;
    for (int o = tid; o < n; o += 256, ++c) r[o] = tmp[c];
    __syncthreads();
}

__device__ __forceinline__ void n2_r51_signs(float* r, const float* __restrict__ sg, const int n, const int mut)
{
    if (!(mut & N2_MUT_R51_SIGNS))
        for (int i = threadIdx.x; i < n; i += 256) r[i] *= sg[i];
    __syncthreads();
}

__device__ __forceinline__ void n2_r51_apply(float* r, const float* __restrict__ sg, const float* __restrict__ qm, const int n, const int k, const int inverse, const int mut)
{
    const int m = n / k;
    const int tq = (mut & N2_MUT_R51_QT) ? 1 : 0;
    if (!inverse)
    {
        n2_r51_signs(r, sg, n, mut);
        n2_r51_fwht(r, n, m);
        n2_r51_qmix(r, qm, n, k, m, tq);
    }
    else
    {
        n2_r51_qmix(r, qm, n, k, m, 1 - tq);
        n2_r51_fwht(r, n, m);
        n2_r51_signs(r, sg, n, mut);
    }
}

// y[t, :] = T x[t, :] (inverse = 0: the input transform of every quantised linear) or T^T x[t, :] (inverse = 1). One 256-thread block per row; x and y may alias.
extern "C" __global__ void __launch_bounds__(256) n2_r51(
    const half* __restrict__ x, const float* __restrict__ sg, const float* __restrict__ qm, half* y, const int n, const int k, const int inverse, const int mut)
{
    __shared__ float row[4096];
    const size_t base = (size_t)blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += 256) row[i] = n2_h2f(x[base + i]);
    __syncthreads();
    n2_r51_apply(row, sg, qm, n, k, inverse, mut);
    for (int i = threadIdx.x; i < n; i += 256) y[base + i] = n2_f2h(row[i]);
}

// ───────────────────────────── nf projection (attention q / k / v / og / rel / o) ─────────────────────────────
// y[t, m] = sum_k W'[m, k] xr[t, k] (+ EoRA: sum_r A[m, r] bx[t, r]). W' is read in place from the server container (row-major [M, K]; 4-bit: two codes per byte, even
// column in the low nibble, f16 scale per 128 columns; 5-bit: LSB-first bitstream, f16 scale per 64 columns); xr = the r51-rotated activation. w = scale[group] * level[code].
// One 256-thread block = 8 warps = 8 weight rows x NC tokens; grid (ceil(M / 8), tiles). K % 128 == 0 (4-bit) / K % 64 == 0 (5-bit); the 4-bit payload is 4-byte aligned.

template <int BITS, int NC>
__device__ __forceinline__ void n2_nf_gemm_body(const unsigned char* __restrict__ W, const half* __restrict__ sc, const half* __restrict__ eoraA, const half* __restrict__ bx,
                                                const half* __restrict__ x, half* __restrict__ y, const int M, const int K, const int rank, const int mut)
{
    // The level table lives in shared memory: a data-dependent index into __constant__ memory serialises across the warp's lanes (up to 16 / 32 distinct addresses), which made the
    // single-row decode kernel decoder-bound (#2542). 16 / 32 floats in distinct banks: conflict-free. Values are bit-identical to the constant tables.
    constexpr int NLV = BITS == 4 ? 16 : 32;
    __shared__ float s_lv[NLV];
    if (threadIdx.x < NLV) s_lv[threadIdx.x] = BITS == 4 ? n2_nf4[threadIdx.x & 15] : n2_nf5[threadIdx.x & 31];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    const int t0 = blockIdx.y * NC;
    if (row >= M) return;
    float acc[NC];
#pragma unroll
    for (int n = 0; n < NC; n++) acc[n] = 0.0f;
    const half* xp = x + (size_t)t0 * K;
    const int nw = K >> 3;
    const int lx = (mut & N2_MUT_NF_LEVELS) ? 1 : 0;
    const int G = BITS == 4 ? 128 : 64;
    const half* scRow = sc + (size_t)row * (K / G);
    for (int wi = lane; wi < nw; wi += 32)
    {
        const int k0 = wi * 8;
        float lv[8];
        if (BITS == 4)
        {
            const uint32_t u = reinterpret_cast<const uint32_t*>(W)[(size_t)row * nw + wi];
#pragma unroll
            for (int j = 0; j < 8; j++) lv[j] = s_lv[((u >> (4 * j)) & 15u) ^ lx];
        }
        else
        {
            const unsigned char* b = W + (size_t)row * ((size_t)K * 5 / 8) + (size_t)wi * 5;
            const uint64_t v = (uint64_t)b[0] | ((uint64_t)b[1] << 8) | ((uint64_t)b[2] << 16) | ((uint64_t)b[3] << 24) | ((uint64_t)b[4] << 32);
#pragma unroll
            for (int j = 0; j < 8; j++) lv[j] = s_lv[((uint32_t)(v >> (5 * j)) & 31u) ^ lx];
        }
        const float s = n2_h2f(scRow[k0 / G]);
#pragma unroll
        for (int n = 0; n < NC; n++)
        {
            const uint4 xv = *reinterpret_cast<const uint4*>(xp + (size_t)n * K + k0);
            float xf[8];
            n2_unpack8(xv, xf);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; i++) d = fmaf(lv[i], xf[i], d);
            acc[n] = fmaf(s, d, acc[n]);
        }
    }
#pragma unroll
    for (int n = 0; n < NC; n++) acc[n] = n2_warp_sum(acc[n]);
    if (lane == 0)
    {
#pragma unroll
        for (int n = 0; n < NC; n++)
        {
            float tot = acc[n];
            if (rank > 0 && !(mut & N2_MUT_EORA))
            {
                float e = 0.0f;
                for (int r = 0; r < rank; r++) e = fmaf(n2_h2f(eoraA[(size_t)row * rank + r]), n2_h2f(bx[(size_t)(t0 + n) * rank + r]), e);
                tot += e;
            }
            y[(size_t)(t0 + n) * M + row] = n2_f2h(tot);
        }
    }
}

#define N2_NF_KERNEL(NAME, BITS, NC) \
    extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned char* __restrict__ W, const half* __restrict__ sc, const half* __restrict__ eoraA, \
        const half* __restrict__ bx, const half* __restrict__ x, half* __restrict__ y, const int M, const int K, const int rank, const int mut) \
    { n2_nf_gemm_body<BITS, NC>(W, sc, eoraA, bx, x, y, M, K, rank, mut); }

N2_NF_KERNEL(n2_nf_gemm_b4_n1, 4, 1)
N2_NF_KERNEL(n2_nf_gemm_b4_n8, 4, 8)
N2_NF_KERNEL(n2_nf_gemm_b5_n1, 5, 1)
N2_NF_KERNEL(n2_nf_gemm_b5_n8, 5, 8)

// ───────────────────────────── dense F16 and q8_g64 GEMM (EoRA B, loop message gates) ─────────────────────────────
// y[t, m] = sum_k W[m, k] x[t, k], F16 out. WT 0: W is f16 [M, K] (the EoRA B factor, applied to the UNROTATED input). WT 1: q8_g64, uint8 codes [M, K] then one f16 scale per
// 64 codes, w = (q - 128) * scale[(m K + k) / 64] (K % 64 == 0, so a group never straddles rows). Same tiling as the nf kernel. K % 8 == 0.

template <int WT, int NC>
__device__ __forceinline__ void n2_gemm_body(const unsigned char* __restrict__ W, const half* __restrict__ x, half* __restrict__ y, const int M, const int K, const int mut)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    const int t0 = blockIdx.y * NC;
    if (row >= M) return;
    float acc[NC];
#pragma unroll
    for (int n = 0; n < NC; n++) acc[n] = 0.0f;
    const half* xp = x + (size_t)t0 * K;
    const half* q8sc = reinterpret_cast<const half*>(W + (size_t)M * K);
    const size_t groups = (size_t)M * (K >> 6);
    for (int k0 = lane * 8; k0 < K; k0 += 256)
    {
        float w[8];
        float s = 1.0f;
        if (WT == 0)
        {
            const uint4 wv = *reinterpret_cast<const uint4*>(reinterpret_cast<const half*>(W) + (size_t)row * K + k0);
            n2_unpack8(wv, w);
        }
        else
        {
            const uint2 qv = *reinterpret_cast<const uint2*>(W + (size_t)row * K + k0);
            const unsigned char* qb = reinterpret_cast<const unsigned char*>(&qv);
#pragma unroll
            for (int i = 0; i < 8; i++) w[i] = (float)((int)qb[i] - 128);
            size_t gi = (size_t)row * (K >> 6) + (k0 >> 6);
            if (mut & N2_MUT_Q8_SCALE) gi = (gi + 1) % groups;
            s = n2_h2f(q8sc[gi]);
        }
#pragma unroll
        for (int n = 0; n < NC; n++)
        {
            const uint4 xv = *reinterpret_cast<const uint4*>(xp + (size_t)n * K + k0);
            float xf[8];
            n2_unpack8(xv, xf);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; i++) d = fmaf(w[i], xf[i], d);
            acc[n] = fmaf(s, d, acc[n]);
        }
    }
#pragma unroll
    for (int n = 0; n < NC; n++) acc[n] = n2_warp_sum(acc[n]);
    if (lane == 0)
    {
#pragma unroll
        for (int n = 0; n < NC; n++) y[(size_t)(t0 + n) * M + row] = n2_f2h(acc[n]);
    }
}

#define N2_GEMM_KERNEL(NAME, WT, NC) \
    extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned char* __restrict__ W, const half* __restrict__ x, half* __restrict__ y, const int M, const int K, const int mut) \
    { n2_gemm_body<WT, NC>(W, x, y, M, K, mut); }

N2_GEMM_KERNEL(n2_gemm_f16_n1, 0, 1)
N2_GEMM_KERNEL(n2_gemm_f16_n8, 0, 8)
N2_GEMM_KERNEL(n2_gemm_q8g64_n1, 1, 1)
N2_GEMM_KERNEL(n2_gemm_q8g64_n8, 1, 8)

// #2542: up to six single-row q8_g64 GEMVs that share (M, K) in one launch (grid z = matrix; each block is the single-matrix body, so the result is bit-identical to separate launches).
struct N2GemmB { const unsigned char* W[6]; const half* x[6]; half* y[6]; };
extern "C" __global__ void __launch_bounds__(256) n2_gemm_q8g64_n1_b(const N2GemmB p, const int M, const int K, const int mut)
{
    const int z = blockIdx.z;
    const int zi = (mut & 2) ? 0 : z;   // bit 1 (test mutant): every matrix reads matrix 0's weights and input
    n2_gemm_body<1, 1>(p.W[zi], p.x[zi], p.y[z], M, K, mut & 1);
}

// ───────────────────────────── router (q8_g64) ─────────────────────────────
// The Inkling 2 router (i2_route) over a q8_g64 router blob [E, H]: logits = x Wr^T [+ rdelta], s = sigmoid(logits), top-k of s + expert_bias (ties -> lower index),
// w = s[sel] / (sum s[sel] + 1e-20) * scale. One 256-thread block per token. H <= 4096 (H % 64 == 0), E <= 1024, topk <= 16.
extern "C" __global__ void __launch_bounds__(256) n2_route_q8g64(
    const unsigned char* __restrict__ rw, const half* __restrict__ x, const float* __restrict__ ebias, const half* __restrict__ rdelta, int* __restrict__ sel, half* __restrict__ selw,
    const int H, const int E, const int topk, const float scale, const half* __restrict__ rg, const int gshift, const int mut)
{
    __shared__ float sx[4096];
    __shared__ float sig[1024];
    __shared__ float scored[1024];
    __shared__ float redv[8];
    __shared__ int redi[8];
    __shared__ int chosen[16];
    const int tid = threadIdx.x, t = blockIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int k = tid; k < H; k += 256) sx[k] = n2_h2f(x[(size_t)t * H + k]);
    __syncthreads();
    const half* rsc = reinterpret_cast<const half*>(rw + (size_t)E * H);
    const size_t groups = (size_t)E * (H >> 6);
    for (int e = warp; e < E; e += 8)
    {
        const unsigned char* wr = rw + (size_t)e * H;
        float a = 0.0f;
        for (int k0 = lane * 8; k0 < H; k0 += 256)
        {
            const uint2 qv = *reinterpret_cast<const uint2*>(wr + k0);
            const unsigned char* qb = reinterpret_cast<const unsigned char*>(&qv);
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; i++) d = fmaf((float)((int)qb[i] - 128), sx[k0 + i], d);
            size_t gi = (size_t)e * (H >> 6) + (k0 >> 6);
            if (mut & N2_MUT_Q8_SCALE) gi = (gi + 1) % groups;
            a = fmaf(n2_h2f(rsc[gi]), d, a);
        }
        a = n2_warp_sum(a);
        if (lane == 0)
        {
            if (rdelta) a += n2_h2f(rdelta[(size_t)t * E + e]);
            if (rg) a *= n2_h2f(rg[(e + gshift) % E]);   // layer-site DoRA: logit = g[e] (W x + delta); gshift is a TEST-ONLY mutant (0 in production)
            const float s = n2_sigmoid(a);
            sig[e] = s;
            scored[e] = s + ebias[e];
        }
    }
    __syncthreads();
    for (int r = 0; r < topk; r++)
    {
        // Total selection (#2543): only scores strictly above -inf compete (NaN and -inf never do), and a chosen entry is marked -inf, so a claimed expert can never be picked again.
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        for (int e = tid; e < E; e += 256)
        {
            const float v = scored[e];
            if (v > -INFINITY && (v > best || (v == best && e < bi))) { best = v; bi = e; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0) { redv[warp] = best; redi[warp] = bi; }
        __syncthreads();
        if (tid == 0)
        {
            float gm = redv[0]; int gi = redi[0];
            for (int i = 1; i < 8; i++) if (redv[i] > gm || (redv[i] == gm && redi[i] < gi)) { gm = redv[i]; gi = redi[i]; }
            if (gi == 0x7FFFFFFF)
            {
                // Every remaining score is NaN or -inf: take the lowest expert not chosen yet and make its weight NaN, so the NaN reaches the logits and the host's non-finite refusal fires
                // (the CPU hosts' and the Vulkan route shaders' rule). Never taken for finite scores, whose selection is unchanged.
                int pick = 0;
                for (int q = 0; q < E; q++)
                {
                    bool used = false;
                    for (int c = 0; c < r; c++) if (chosen[c] == q) used = true;
                    if (!used) { pick = q; break; }
                }
                sig[pick] = __int_as_float(0x7FC00000);
                gi = pick;
            }
            chosen[r] = gi;
            scored[gi] = -INFINITY;
        }
        __syncthreads();
    }
    if (tid == 0)
    {
        float sum = 0.0f;
        for (int i = 0; i < topk; i++) sum += sig[chosen[i]];
        for (int i = 0; i < topk; i++)
        {
            sel[(size_t)t * topk + i] = chosen[i];
            selw[(size_t)t * topk + i] = n2_f2h(sig[chosen[i]] / (sum + 1e-20f) * scale);
        }
    }
}

// ───────────────────────────── trellis (hyb_l16_tb) ─────────────────────────────
// A block is 576 weights = 144 steps of 4 weights: an MSB-first bitstream of 144 * rate bits (rate 4..8). Step t's 16-bit state is the cyclic window that ENDS at bit
// (t + 1) * rate (tail-biting). code = tab[state] (the measured state -> code table, 65,536 u16); the codeword is LUT row (code & 1023) (four int8), rotated left by
// (code >> 14) elements, element e negated when bit (3 - e) of ((code >> 10) & 15) is set, divided by 32; w = alpha[row] * (32 / rms(lut)) * codeword.

// `len` (<= 16) bits MSB-first starting at bit `pos` of the byte stream. Reads bytes pos/8 .. pos/8 + 2 (the third only matters when the window reaches it).
__device__ __forceinline__ uint32_t n2_bits(const unsigned char* __restrict__ p, const int pos, const int len)
{
    const unsigned char* b = p + (pos >> 3);
    const uint32_t v = ((uint32_t)b[0] << 16) | ((uint32_t)b[1] << 8) | (uint32_t)b[2];
    return (v >> (24 - (pos & 7) - len)) & ((1u << len) - 1u);
}

__device__ __forceinline__ uint32_t n2_state(const unsigned char* __restrict__ blk, const int rate, const int t, const int mut)
{
    int end = (t + 1) * rate;
    if (mut & N2_MUT_TR_WINDOW) end = end > 16 ? end - 1 : end;
    if (end >= 16) return n2_bits(blk, end - 16, 16);
    const int nHi = 16 - end;   // the first nHi bits of the state are the LAST bits of the block (tail-biting)
    const uint32_t hi = n2_bits(blk, 144 * rate - nHi, nHi);
    const uint32_t lo = n2_bits(blk, 0, end);
    return (hi << end) | lo;
}

// The four elements of codeword(code), with the 1 / 32 left to the caller.
struct N2Cw { float c0, c1, c2, c3; };

// The codeword from the already-fetched LUT word w = lut[code & 1023] (the single-row kernels fetch it from shared memory).
__device__ __forceinline__ N2Cw n2_cw_w(uint32_t w, const uint32_t code, const int mut)
{
    uint32_t r = code >> 14, sg = (code >> 10) & 15u;
    if (mut & N2_MUT_TR_ROT) r = (r + 1u) & 3u;
    if (mut & N2_MUT_TR_SIGN) sg &= 7u;
    if (r) w = (w >> (8u * r)) | (w << (32u - 8u * r));
    N2Cw c;
    c.c0 = (float)(int8_t)(w & 0xFFu); c.c1 = (float)(int8_t)((w >> 8) & 0xFFu); c.c2 = (float)(int8_t)((w >> 16) & 0xFFu); c.c3 = (float)(int8_t)(w >> 24);
    if (sg & 8u) c.c0 = -c.c0;
    if (sg & 4u) c.c1 = -c.c1;
    if (sg & 2u) c.c2 = -c.c2;
    if (sg & 1u) c.c3 = -c.c3;
    return c;
}

__device__ __forceinline__ N2Cw n2_cw(const uint32_t* __restrict__ lut, const uint32_t code, const int mut)
{
    return n2_cw_w(lut[code & 1023u], code, mut);
}

// The codeword of a trellis state. With the composite table `cwt` (65,536 x u32: the four final int8 elements of codeword(tab[state]), rotation and signs applied, element 0 in the low
// byte) it is ONE gather; without it, the state -> code table and the LUT (two dependent gathers + the rotate / sign arithmetic). The composite is a derived codebook table built once at
// load (256 KB per LUT), not a weight expansion. The test mutants act on whichever path is live: on the composite, "rotation + 1" rotates the fetched word one element further and
// "sign dropped" forces element 0 positive.
__device__ __forceinline__ N2Cw n2_cw_state(const uint32_t* __restrict__ lut, const unsigned short* __restrict__ tab, const uint32_t* __restrict__ cwt, const uint32_t state, const int mut)
{
    if (!cwt) return n2_cw(lut, tab[state], mut);
    uint32_t w = cwt[state];
    if (mut & N2_MUT_TR_ROT) w = (w >> 8) | (w << 24);
    N2Cw c;
    c.c0 = (float)(int8_t)(w & 0xFFu); c.c1 = (float)(int8_t)((w >> 8) & 0xFFu); c.c2 = (float)(int8_t)((w >> 16) & 0xFFu); c.c3 = (float)(int8_t)(w >> 24);
    if (mut & N2_MUT_TR_SIGN) c.c0 = fabsf(c.c0);
    return c;
}

// acc[n] += codeword . x[n * xStride + 0..3] for NC activation rows.
template <int NC>
__device__ __forceinline__ void n2_cw_acc(const N2Cw c, const half* __restrict__ x, const size_t xStride, float* acc)
{
#pragma unroll
    for (int n = 0; n < NC; n++)
    {
        const uint2 xv = *reinterpret_cast<const uint2*>(x + (size_t)n * xStride);
        const __half2* hx = reinterpret_cast<const __half2*>(&xv);
        const float2 a = __half22float2(hx[0]), b = __half22float2(hx[1]);
        float d = c.c0 * a.x;
        d = fmaf(c.c1, a.y, d); d = fmaf(c.c2, b.x, d); d = fmaf(c.c3, b.y, d);
        acc[n] += d;
    }
}

__device__ __forceinline__ uint32_t n2_bswap(uint32_t v) { return (v >> 24) | ((v >> 8) & 0xFF00u) | ((v << 8) & 0xFF0000u) | (v << 24); }

// One lane's PARTIAL dots of a trellis row (bpr blocks of 144 steps, `pay` = the row's payload) with NC activation rows x + n * xStride (bpr * 576 halves each): the warp sum
// of all 32 lanes is the row dot before alpha. Fast path (bpr * 144 divisible by 32 and a lane's run inside one block: bpr 2 -> 9 steps per lane, bpr 4 -> 18): the lane walks a
// CONTIGUOUS run of steps with a 64-bit shift register refilled by aligned 32-bit loads, so each step costs one table and one LUT gather. Otherwise lanes stride the steps and
// extract every window from bytes. The loads may touch up to 3 bytes past the row's last byte: every payload buffer is padded by the host.
template <int NC>
__device__ __forceinline__ void n2_trellis_lane(const unsigned char* __restrict__ pay, const int rate, const int bpr, const half* __restrict__ x, const size_t xStride,
                                                const uint32_t* __restrict__ lut, const unsigned short* __restrict__ tab, const uint32_t* __restrict__ cwt, const int lane, const int mut, float* acc)
{
    const int bb = 18 * rate, nsteps = bpr * 144;
    const int spl = nsteps >> 5;
    if (!(mut & N2_MUT_TR_WINDOW) && (nsteps & 31) == 0 && spl > 0 && 144 % spl == 0)
    {
        const int s0 = lane * spl;
        const int b = s0 / 144, t0 = s0 - b * 144;
        const unsigned char* blk = pay + (size_t)b * bb;
        const half* xb = x + (size_t)b * 576 + (size_t)t0 * 4;
        uint32_t state = n2_state(blk, rate, t0, 0);
        // bit reader positioned at bit (t0 + 1) * rate of the block
        const int sbit = (t0 + 1) * rate;
        const size_t addr = (size_t)(blk + (sbit >> 3));
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(addr & ~(size_t)3);
        const int skip = (int)(addr & 3) * 8 + (sbit & 7);
        uint64_t buf = 0;
        int have = 0;
        if (spl > 1) { buf = (uint64_t)n2_bswap(*wp++) << (32 + skip); have = 32 - skip; }
        for (int i = 0; i < spl; i++)
        {
            if (i > 0)
            {
                if (have < rate) { buf |= (uint64_t)n2_bswap(*wp++) << (32 - have); have += 32; }
                const uint32_t nb = (uint32_t)(buf >> (64 - rate));
                buf <<= rate; have -= rate;
                state = ((state << rate) | nb) & 0xFFFFu;
            }
            n2_cw_acc<NC>(n2_cw_state(lut, tab, cwt, state, mut), xb + (size_t)i * 4, xStride, acc);
        }
    }
    else
    {
        int b = lane / 144, t = lane - b * 144;
        for (int s = lane; s < nsteps; s += 32)
        {
            const uint32_t state = n2_state(pay + (size_t)b * bb, rate, t, mut);
            n2_cw_acc<NC>(n2_cw_state(lut, tab, cwt, state, mut), x + (size_t)b * 576 + (size_t)t * 4, xStride, acc);
            t += 32;
            if (t >= 144) { t -= 144; b++; }
        }
    }
}

// Per-expert table entry: byte offset of the expert's payload inside the bank range, and its rate.
struct N2Et { uint32_t off; uint32_t rate; };

// Routed-expert gate / up projection + SITU (the trellis counterpart of i2_moe_gate_up). For every (token, slot) pair p = t * topk + s with expert e = sel[p]:
//   g = Wgu[e, j, :] . xr[t],  u = Wgu[e, ff + j, :] . xr[t]   (xr = the token's MoE input rotated by the layer's r51 `gu` space; merged bank, gate rows first)
//   [+ the runtime-LoRA gate / up deltas ldelta[p, 0..2ff)] [* the layer-site DoRA g table gtab[p, 0..2ff)]   h[p, j] = SITU(g, u).
// `reg` is the bank range: f16 alpha [E, 2ff] first, then the payloads; etab[e] = (payload byte offset in reg, rate). K % 576 == 0. Grid (ceil(ff / 8), P): one warp per row j.
// lmut (test mutant): 1 = the delta is doubled.
extern "C" __global__ void __launch_bounds__(256) n2_moe_gate_up(
    const unsigned char* __restrict__ reg, const N2Et* __restrict__ etab, const uint32_t* __restrict__ lut, const unsigned short* __restrict__ tab,
    const half* __restrict__ x, const int* __restrict__ sel, const half* __restrict__ ldelta, const half* __restrict__ gtab, half* __restrict__ h,
    const int ff, const int K, const int topk, const float beta, const float lb, const float cbNorm, const int mut, const int lmut, const uint32_t* __restrict__ cwt)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * 8 + warp;
    const int p = blockIdx.y;
    if (j >= ff) return;
    const int e = sel[p];
    const N2Et et = etab[e];
    const int rate = (int)et.rate, bpr = K / 576;
    const size_t rowBytes = (size_t)bpr * 18 * rate;
    const half* xr = x + (size_t)(p / topk) * K;
    const unsigned char* gRow = reg + et.off + (size_t)j * rowBytes;
    const unsigned char* uRow = gRow + (size_t)ff * rowBytes;
    float g = 0.0f, u = 0.0f;
    n2_trellis_lane<1>(gRow, rate, bpr, xr, 0, lut, tab, cwt, lane, mut, &g);
    n2_trellis_lane<1>(uRow, rate, bpr, xr, 0, lut, tab, cwt, lane, mut, &u);
    g = n2_warp_sum(g);
    u = n2_warp_sum(u);
    if (lane == 0)
    {
        const half* al = reinterpret_cast<const half*>(reg) + (size_t)e * 2 * ff;
        const int am = (mut & N2_MUT_TR_ALPHA) ? 1 : 0;
        const float s = cbNorm * (1.0f / 32.0f);
        g *= n2_h2f(al[(j + am) % (2 * ff)]) * s;
        u *= n2_h2f(al[(ff + j + am) % (2 * ff)]) * s;
        if (ldelta)
        {
            float dg = n2_h2f(ldelta[(size_t)p * 2 * ff + j]), du = n2_h2f(ldelta[(size_t)p * 2 * ff + ff + j]);
            if (lmut & 1) { dg *= 2.0f; du *= 2.0f; }
            g += dg; u += du;
        }
        if (gtab) { g *= n2_h2f(gtab[(size_t)p * 2 * ff + j]); u *= n2_h2f(gtab[(size_t)p * 2 * ff + ff + j]); }
        h[(size_t)p * ff + j] = n2_f2h(n2_situ(g, u, beta, lb));
    }
}

// Routed-expert down projection with the routing-weighted sum over the topk slots (the trellis counterpart of i2_moe_down):
//   out[t, m] = sum_s w[t, s] ( Wdown[e_s, m, :] . hr[t * topk + s] [+ ldelta[p, m]] ) [* gtab],   hr = the SITU output rotated by the layer's r51 `dn` space, [T * topk, K].
// Grid (ceil(N / 8), T): one warp per output row m. lmut (test mutant): 1 = the delta joins AFTER the routing weight.
extern "C" __global__ void __launch_bounds__(256) n2_moe_down(
    const unsigned char* __restrict__ reg, const N2Et* __restrict__ etab, const uint32_t* __restrict__ lut, const unsigned short* __restrict__ tab,
    const half* __restrict__ hin, const int* __restrict__ sel, const half* __restrict__ selw, const half* __restrict__ ldelta, const half* __restrict__ gtab, half* __restrict__ out,
    const int N, const int K, const int topk, const float cbNorm, const int mut, const int lmut, const uint32_t* __restrict__ cwt)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int m = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (m >= N) return;
    const int bpr = K / 576;
    const float cs = cbNorm * (1.0f / 32.0f);
    const int am = (mut & N2_MUT_TR_ALPHA) ? 1 : 0;
    float total = 0.0f;
    for (int s = 0; s < topk; s++)
    {
        const size_t p = (size_t)t * topk + s;
        const int e = sel[p];
        const N2Et et = etab[e];
        const int rate = (int)et.rate;
        const unsigned char* wrow = reg + et.off + (size_t)m * ((size_t)bpr * 18 * rate);
        float d = 0.0f;
        n2_trellis_lane<1>(wrow, rate, bpr, hin + p * K, 0, lut, tab, cwt, lane, mut, &d);
        d = n2_warp_sum(d);
        if (lane == 0)
        {
            d *= n2_h2f(reinterpret_cast<const half*>(reg)[(size_t)e * N + (m + am) % N]) * cs;
            const float dl = ldelta ? n2_h2f(ldelta[p * N + m]) : 0.0f;
            const float w = n2_h2f(selw[p]);
            if (lmut & 1) { total = fmaf(w, d, total); total += dl; }
            else { d += dl; if (gtab) d *= n2_h2f(gtab[p * N + m]); total = fmaf(w, d, total); }
        }
    }
    if (lane == 0) out[(size_t)t * N + m] = n2_f2h(total);
}

// ───────────────────────────── single-row (T = 1) routed experts (#2542) ─────────────────────────────
// At T = 1 the trellis kernels above are bound by the L1 (ncu, RTX 3060: l1tex throughput 91% / 77%, about 21 sectors per global load request): each step of a lane gathers its codeword from the
// 128 KB state table and the 4 KB LUT at random addresses (one wavefront per distinct line), and re-reads its activation slice. The single-row kernels below do the SAME arithmetic in the SAME
// order (bit-identical) with the data in cheaper places:
//   * persistent blocks (one per SM, 512 threads, 1 block per SM) that copy the LUT and the first N2R1_NS entries of the state table into shared memory once; a step whose state is below N2R1_NS
//     gathers from shared memory (bank conflicts instead of one wavefront per line), the others from global memory;
//   * a lane's whole run of steps is decoded in two phases (all states first, then the gathers), so the gathers are independent loads the scheduler can overlap;
//   * the activation slice of a lane (9 or 18 steps of 4 halves) is held in registers across all the rows the warp decodes (gate / up: the token's one row; down: one slot's row per warp).
// Only the lane -> steps assignment, the per-lane accumulation order and the warp reduction of n2_trellis_lane are kept, so the result equals the general kernel's bit for bit. Scope: one token
// (pairs == topk), bpr = K / 576 in {2, 4}, no composite table, the window mutant off; the host falls back to the general kernels otherwise.
#define N2R1_THREADS 512
#define N2R1_WARPS 16
#define N2R1_NS 47104
#define N2R1_SMEM_BYTES (N2R1_NS * 2 + 4096 + 1024)

// n2_cw_w with fewer instructions, for the single-row kernels: the same four values, bit for bit. int8 -> float goes through the 2^23 + 2^22 magic number (a byte placed in the low mantissa bits,
// biased by 128 so the field is unsigned, then one exact FADD) instead of I2F (a quarter-rate conversion); the rotation is one funnel shift; a sign bit negates by XOR on the float's sign bit
// (the same as the unary minus, including for zero).
__device__ __forceinline__ N2Cw n2_cw_fast(uint32_t w, const uint32_t code, const int mut)
{
    uint32_t r = code >> 14, sg = (code >> 10) & 15u;
    if (mut & N2_MUT_TR_ROT) r = (r + 1u) & 3u;
    if (mut & N2_MUT_TR_SIGN) sg &= 7u;
    w = __funnelshift_r(w, w, 8u * r) ^ 0x80808080u;
    const float kb = -12583040.0f;   // -(2^23 + 2^22 + 128)
    N2Cw c;
    c.c0 = __uint_as_float(__byte_perm(w, 0x4B400000u, 0x7640u)) + kb;
    c.c1 = __uint_as_float(__byte_perm(w, 0x4B400000u, 0x7641u)) + kb;
    c.c2 = __uint_as_float(__byte_perm(w, 0x4B400000u, 0x7642u)) + kb;
    c.c3 = __uint_as_float(__byte_perm(w, 0x4B400000u, 0x7643u)) + kb;
    c.c0 = __uint_as_float(__float_as_uint(c.c0) ^ ((sg << 28) & 0x80000000u));
    c.c1 = __uint_as_float(__float_as_uint(c.c1) ^ ((sg << 29) & 0x80000000u));
    c.c2 = __uint_as_float(__float_as_uint(c.c2) ^ ((sg << 30) & 0x80000000u));
    c.c3 = __uint_as_float(__float_as_uint(c.c3) ^ ((sg << 31) & 0x80000000u));
    return c;
}

// The 16-bit trellis states of one lane's run of SPL steps (the run starts at step lane * SPL; SPL = 9 or 18, 144 % SPL == 0): the bit reader of n2_trellis_lane.
template <int SPL>
__device__ __forceinline__ void n2_r1_states(const unsigned char* __restrict__ pay, const int rate, const int lane, uint32_t (&st)[SPL])
{
    const int bb = 18 * rate;
    const int s0 = lane * SPL;
    const int b = s0 / 144, t0 = s0 - b * 144;
    const unsigned char* blk = pay + (size_t)b * bb;
    uint32_t state = n2_state(blk, rate, t0, 0);
    const int sbit = (t0 + 1) * rate;
    const size_t addr = (size_t)(blk + (sbit >> 3));
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(addr & ~(size_t)3);
    const int skip = (int)(addr & 3) * 8 + (sbit & 7);
    uint64_t buf = (uint64_t)n2_bswap(*wp++) << (32 + skip);
    int have = 32 - skip;
    st[0] = state;
#pragma unroll
    for (int i = 1; i < SPL; i++)
    {
        if (have < rate) { buf |= (uint64_t)n2_bswap(*wp++) << (32 - have); have += 32; }
        const uint32_t nb = (uint32_t)(buf >> (64 - rate));
        buf <<= rate; have -= rate;
        state = ((state << rate) | nb) & 0xFFFFu;
        st[i] = state;
    }
}

// One step's dot: the codeword of `state` (state table: shared memory below N2R1_NS, global above) against four activations. The same operation order as n2_cw_acc.
__device__ __forceinline__ float n2_r1_term(const uint32_t state, const uint2 xv, const unsigned short* __restrict__ stab, const uint32_t* __restrict__ slut,
                                            const unsigned short* __restrict__ tab, const int mut)
{
    const uint32_t code = state < (uint32_t)N2R1_NS ? (uint32_t)stab[state] : (uint32_t)tab[state];
    const N2Cw c = n2_cw_fast(slut[code & 1023u], code, mut);
    const __half2* hx = reinterpret_cast<const __half2*>(&xv);
    const float2 a = __half22float2(hx[0]), bq = __half22float2(hx[1]);
    float d = c.c0 * a.x;
    d = fmaf(c.c1, a.y, d); d = fmaf(c.c2, bq.x, d); d = fmaf(c.c3, bq.y, d);
    return d;
}

// One lane's partial dot of a trellis row, the activation run in registers.
template <int SPL>
__device__ __forceinline__ float n2_lane_r1(const unsigned char* __restrict__ pay, const int rate, const uint2 (&xv)[SPL], const unsigned short* __restrict__ stab,
                                            const uint32_t* __restrict__ slut, const unsigned short* __restrict__ tab, const int lane, const int mut)
{
    uint32_t st[SPL];
    n2_r1_states<SPL>(pay, rate, lane, st);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < SPL; i++) acc += n2_r1_term(st[i], xv[i], stab, slut, tab, mut);
    return acc;
}

// The gate row and the up row of one output together: two independent chains per step, so the scheduler has twice the instruction-level parallelism per warp (each accumulator still sums its own
// steps in order, so both results equal n2_lane_r1's).
template <int SPL>
__device__ __forceinline__ void n2_lane_r1_pair(const unsigned char* __restrict__ payA, const unsigned char* __restrict__ payB, const int rate, const uint2 (&xv)[SPL],
                                                const unsigned short* __restrict__ stab, const uint32_t* __restrict__ slut, const unsigned short* __restrict__ tab,
                                                const int lane, const int mut, float& accA, float& accB)
{
    uint32_t sa[SPL], sb[SPL];
    n2_r1_states<SPL>(payA, rate, lane, sa);
    n2_r1_states<SPL>(payB, rate, lane, sb);
    float a = 0.0f, b = 0.0f;
#pragma unroll
    for (int i = 0; i < SPL; i++)
    {
        a += n2_r1_term(sa[i], xv[i], stab, slut, tab, mut);
        b += n2_r1_term(sb[i], xv[i], stab, slut, tab, mut);
    }
    accA = a; accB = b;
}

// Warms L2 with the payload bytes of the row a warp is about to decode (each lane's first and last word of its run). The single-row kernels issue this one row / item ahead: the bit reader's
// refill loads are serial (each waits for the shift that consumes the previous one), so a cold row costs several DRAM latencies; a prefetched one costs L2 latencies.
template <int SPL>
__device__ __forceinline__ void n2_r1_prefetch(const unsigned char* __restrict__ pay, const int rate, const int lane)
{
    const int s0 = lane * SPL, b = s0 / 144, t0 = s0 - b * 144;
    const unsigned char* blk = pay + (size_t)b * 18 * rate;
    const size_t a0 = (size_t)(blk + (((t0 + 1) * rate) >> 3));
    const size_t a1 = a0 + (size_t)(((SPL - 1) * rate + 7) >> 3) + 4;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(a0));
    asm volatile("prefetch.global.L2 [%0];" :: "l"(a1));
}

// Shared-memory prologue of the single-row kernels: the first N2R1_NS state-table entries (u16) then the 1024-word LUT.
__device__ __forceinline__ void n2_r1_fill(unsigned char* sm, const uint32_t* __restrict__ lut, const unsigned short* __restrict__ tab)
{
    uint4* st = reinterpret_cast<uint4*>(sm);
    const uint4* tg = reinterpret_cast<const uint4*>(tab);
    for (int i = threadIdx.x; i < N2R1_NS / 8; i += N2R1_THREADS) st[i] = tg[i];
    uint32_t* sl = reinterpret_cast<uint32_t*>(sm + N2R1_NS * 2);
    for (int i = threadIdx.x; i < 1024; i += N2R1_THREADS) sl[i] = lut[i];
    __syncthreads();
}

template <int SPL>
__device__ __forceinline__ void n2_gate_up_r1_body(
    unsigned char* sm, const unsigned char* __restrict__ reg, const N2Et* __restrict__ etab, const unsigned short* __restrict__ tab, const half* __restrict__ x,
    const int* __restrict__ sel, const half* __restrict__ ldelta, const half* __restrict__ gtab, half* __restrict__ h,
    const int ff, const int K, const int topk, const float beta, const float lb, const float cbNorm, const int mut, const int lmut, const int pairs)
{
    const unsigned short* stab = reinterpret_cast<const unsigned short*>(sm);
    const uint32_t* slut = reinterpret_cast<const uint32_t*>(sm + N2R1_NS * 2);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int bpr = K / 576;
    uint2 xv[SPL];
    {
        const int s0 = lane * SPL, b = s0 / 144, t0 = s0 - b * 144;
        const half* xb = x + (size_t)b * 576 + (size_t)t0 * 4;   // the token's row: (p / topk) == 0 for every pair at T = 1
#pragma unroll
        for (int i = 0; i < SPL; i++) xv[i] = *reinterpret_cast<const uint2*>(xb + (size_t)i * 4);
    }
    const int nw = gridDim.x * N2R1_WARPS;
    const int total = pairs * ff;
    {
        const int item0 = blockIdx.x * N2R1_WARPS + warp;
        if (item0 < total)
        {
            const int p0 = item0 / ff, j0 = item0 - p0 * ff;
            const N2Et et0 = etab[sel[p0]];
            const size_t rb0 = (size_t)bpr * 18 * et0.rate;
            const unsigned char* g0 = reg + et0.off + (size_t)j0 * rb0;
            n2_r1_prefetch<SPL>(g0, (int)et0.rate, lane);
            n2_r1_prefetch<SPL>(g0 + (size_t)ff * rb0, (int)et0.rate, lane);
        }
    }
    for (int item = blockIdx.x * N2R1_WARPS + warp; item < total; item += nw)
    {
        if (item + nw < total)
        {
            const int pn = (item + nw) / ff, jn = (item + nw) - pn * ff;
            const N2Et etn = etab[sel[pn]];
            const size_t rbn = (size_t)bpr * 18 * etn.rate;
            const unsigned char* gn = reg + etn.off + (size_t)jn * rbn;
            n2_r1_prefetch<SPL>(gn, (int)etn.rate, lane);
            n2_r1_prefetch<SPL>(gn + (size_t)ff * rbn, (int)etn.rate, lane);
        }
        const int p = item / ff, j = item - p * ff;
        const int e = sel[p];
        const N2Et et = etab[e];
        const int rate = (int)et.rate;
        const size_t rowBytes = (size_t)bpr * 18 * rate;
        const unsigned char* gRow = reg + et.off + (size_t)j * rowBytes;
        const unsigned char* uRow = gRow + (size_t)ff * rowBytes;
        float g, u;
        n2_lane_r1_pair<SPL>(gRow, uRow, rate, xv, stab, slut, tab, lane, mut, g, u);
        g = n2_warp_sum(g);
        u = n2_warp_sum(u);
        if (lane == 0)
        {
            const half* al = reinterpret_cast<const half*>(reg) + (size_t)e * 2 * ff;
            const int am = (mut & N2_MUT_TR_ALPHA) ? 1 : 0;
            const float s = cbNorm * (1.0f / 32.0f);
            g *= n2_h2f(al[(j + am) % (2 * ff)]) * s;
            u *= n2_h2f(al[(ff + j + am) % (2 * ff)]) * s;
            if (ldelta)
            {
                float dg = n2_h2f(ldelta[(size_t)p * 2 * ff + j]), du = n2_h2f(ldelta[(size_t)p * 2 * ff + ff + j]);
                if (lmut & 1) { dg *= 2.0f; du *= 2.0f; }
                g += dg; u += du;
            }
            if (gtab) { g *= n2_h2f(gtab[(size_t)p * 2 * ff + j]); u *= n2_h2f(gtab[(size_t)p * 2 * ff + ff + j]); }
            h[(size_t)p * ff + j] = n2_f2h(n2_situ(g, u, beta, lb));
        }
    }
}

// Single-row gate / up + SITU: n2_moe_gate_up for one token (pairs == topk), persistent blocks. Launch: grid = SM count, block N2R1_THREADS, dynamic shared memory N2R1_SMEM_BYTES.
extern "C" __global__ void __launch_bounds__(N2R1_THREADS, 1) n2_moe_gate_up_r1(
    const unsigned char* __restrict__ reg, const N2Et* __restrict__ etab, const uint32_t* __restrict__ lut, const unsigned short* __restrict__ tab,
    const half* __restrict__ x, const int* __restrict__ sel, const half* __restrict__ ldelta, const half* __restrict__ gtab, half* __restrict__ h,
    const int ff, const int K, const int topk, const float beta, const float lb, const float cbNorm, const int mut, const int lmut)
{
    extern __shared__ __align__(16) unsigned char n2r1sm[];
    n2_r1_fill(n2r1sm, lut, tab);
    const int bpr = K / 576;
    if (bpr == 4) n2_gate_up_r1_body<18>(n2r1sm, reg, etab, tab, x, sel, ldelta, gtab, h, ff, K, topk, beta, lb, cbNorm, mut, lmut, topk);
    else if (bpr == 2) n2_gate_up_r1_body<9>(n2r1sm, reg, etab, tab, x, sel, ldelta, gtab, h, ff, K, topk, beta, lb, cbNorm, mut, lmut, topk);
}

template <int SPL>
__device__ __forceinline__ void n2_down_r1_body(
    unsigned char* sm, const unsigned char* __restrict__ reg, const N2Et* __restrict__ etab, const unsigned short* __restrict__ tab, const half* __restrict__ hin,
    const int* __restrict__ sel, const half* __restrict__ selw, const half* __restrict__ ldelta, const half* __restrict__ gtab, half* __restrict__ out,
    const int N, const int K, const int topk, const float cbNorm, const int mut, const int lmut)
{
    const unsigned short* stab = reinterpret_cast<const unsigned short*>(sm);
    const uint32_t* slut = reinterpret_cast<const uint32_t*>(sm + N2R1_NS * 2);
    float* dd = reinterpret_cast<float*>(sm + N2R1_NS * 2 + 4096);   // [8 slots][8 rows]
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int s = warp & 7, hh = warp >> 3;   // this warp: slot s, rows hh * 4 .. hh * 4 + 3 of every tile
    const int bpr = K / 576;
    const float cs = cbNorm * (1.0f / 32.0f);
    const int am = (mut & N2_MUT_TR_ALPHA) ? 1 : 0;
    const int e = sel[s];
    const N2Et et = etab[e];
    const int rate = (int)et.rate;
    const size_t rowBytes = (size_t)bpr * 18 * rate;
    uint2 xv[SPL];
    {
        const int s0 = lane * SPL, b = s0 / 144, t0 = s0 - b * 144;
        const half* xb = hin + (size_t)s * K + (size_t)b * 576 + (size_t)t0 * 4;   // slot s of token 0
#pragma unroll
        for (int i = 0; i < SPL; i++) xv[i] = *reinterpret_cast<const uint2*>(xb + (size_t)i * 4);
    }
    if (blockIdx.x * 8 + hh * 4 < N) n2_r1_prefetch<SPL>(reg + et.off + (size_t)(blockIdx.x * 8 + hh * 4) * rowBytes, rate, lane);
    for (int tile = blockIdx.x; tile * 8 < N; tile += gridDim.x)
    {
        for (int q = 0; q < 4; q++)
        {
            {
                const int rn = q < 3 ? hh * 4 + q + 1 : hh * 4;
                const int mn = q < 3 ? tile * 8 + rn : (tile + gridDim.x) * 8 + rn;
                if (mn < N) n2_r1_prefetch<SPL>(reg + et.off + (size_t)mn * rowBytes, rate, lane);
            }
            const int r = hh * 4 + q, m = tile * 8 + r;
            if (m < N)
            {
                float d = n2_lane_r1<SPL>(reg + et.off + (size_t)m * rowBytes, rate, xv, stab, slut, tab, lane, mut);
                d = n2_warp_sum(d);
                if (lane == 0)
                {
                    d *= n2_h2f(reinterpret_cast<const half*>(reg)[(size_t)e * N + (m + am) % N]) * cs;
                    dd[s * 8 + r] = d;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < 8)
        {
            const int m = tile * 8 + threadIdx.x;
            if (m < N)
            {
                float total = 0.0f;
                for (int ss = 0; ss < topk; ss++)
                {
                    const size_t p = (size_t)ss;
                    float d = dd[ss * 8 + threadIdx.x];
                    const float dl = ldelta ? n2_h2f(ldelta[p * N + m]) : 0.0f;
                    const float w = n2_h2f(selw[p]);
                    if (lmut & 1) { total = fmaf(w, d, total); total += dl; }
                    else { d += dl; if (gtab) d *= n2_h2f(gtab[p * N + m]); total = fmaf(w, d, total); }
                }
                out[m] = n2_f2h(total);
            }
        }
        __syncthreads();
    }
}

// Single-row down projection: n2_moe_down for one token (T == 1, topk == 8), persistent blocks; warp (slot s, half hh) decodes the rows of slot s and the combine over the slots runs in slot order.
extern "C" __global__ void __launch_bounds__(N2R1_THREADS, 1) n2_moe_down_r1(
    const unsigned char* __restrict__ reg, const N2Et* __restrict__ etab, const uint32_t* __restrict__ lut, const unsigned short* __restrict__ tab,
    const half* __restrict__ hin, const int* __restrict__ sel, const half* __restrict__ selw, const half* __restrict__ ldelta, const half* __restrict__ gtab, half* __restrict__ out,
    const int N, const int K, const int topk, const float cbNorm, const int mut, const int lmut)
{
    extern __shared__ __align__(16) unsigned char n2r1sm[];
    n2_r1_fill(n2r1sm, lut, tab);
    const int bpr = K / 576;
    if (bpr == 2) n2_down_r1_body<9>(n2r1sm, reg, etab, tab, hin, sel, selw, ldelta, gtab, out, N, K, topk, cbNorm, mut, lmut);
    else if (bpr == 4) n2_down_r1_body<18>(n2r1sm, reg, etab, tab, hin, sel, selw, ldelta, gtab, out, N, K, topk, cbNorm, mut, lmut);
}

// ───────────────────────────── token embedding ─────────────────────────────
// res[t, :] = RMSNorm(E[ids[t], :]) * gamma (norm = 1) or the raw row (norm = 0: the embedding-LoRA path joins its delta before the norm), with E decoded in place from the Mac
// container's embed.* entries:
//   tier 0  nf4 g128 (row-major, even column in the low nibble)      tier 2  trellis tail (rate 7, vocab LUT, per-row f16 alpha, H / 576 blocks of 126 bytes)
//   tier 1  nf3 g128 (row-major LSB-first 3-bit stream)               tier 3  plain f32 rows (tokens 200000+), stored UNROTATED
// Tiers 0-2 are stored r51-rotated (e' = T e) and are read through the inverse transform (Neutrino2Vocab.EmbedRow). One 256-thread block per token; the row lives in shared
// memory in F32. H <= 4096, H % 576 == 0, H % 128 == 0.
struct N2Embed
{
    const unsigned char* tier;      // u8 [vocab]
    const uint32_t* rowOf;          // u32 [vocab]
    const unsigned char* q4;        // nf4 rows
    const half* s4;
    const unsigned char* q3;        // nf3 rows
    const half* s3;
    const unsigned char* tail;      // trellis rows, rate 7
    const half* tailAl;
    const float* t0;                // plain rows
};

extern "C" __global__ void __launch_bounds__(256) n2_embed(
    const N2Embed e, const int* __restrict__ ids, const float* __restrict__ gamma, half* __restrict__ y, const float* __restrict__ sg, const float* __restrict__ qm,
    const uint32_t* __restrict__ lut, const unsigned short* __restrict__ tab, const int H, const int vocab, const float eps, const int k, const float cbNorm,
    const int norm, const int mut)
{
    __shared__ float part[8];
    __shared__ float row[4096];
    const int tid = threadIdx.x, t = blockIdx.x;
    int id = ids[t];
    id = id < 0 ? 0 : (id >= vocab ? vocab - 1 : id);
    const int tier = e.tier[id];
    const size_t r = e.rowOf[id];
    const int lx = (mut & N2_MUT_HEAD_NF) ? 1 : 0;
    if (tier == 0)
    {
        const unsigned char* q = e.q4 + r * (size_t)(H >> 1);
        const half* sc = e.s4 + r * (size_t)(H >> 7);
        for (int c = tid; c < H; c += 256) row[c] = n2_nf4[((q[c >> 1] >> ((c & 1) * 4)) & 15) ^ lx] * n2_h2f(sc[c >> 7]);
    }
    else if (tier == 1)
    {
        const half* sc = e.s3 + r * (size_t)(H >> 7);
        for (int c = tid; c < H; c += 256)
        {
            const size_t bit = (r * (size_t)H + c) * 3;
            const unsigned char* b = e.q3 + (bit >> 3);
            const uint32_t v = (uint32_t)b[0] | ((uint32_t)b[1] << 8);
            row[c] = n2_nf3[((v >> (bit & 7)) & 7u) ^ lx] * n2_h2f(sc[c >> 7]);
        }
    }
    else if (tier == 2)
    {
        const int bpr = H / 576;
        const float a = n2_h2f(e.tailAl[r]) * cbNorm * (1.0f / 32.0f);
        const unsigned char* pay = e.tail + r * (size_t)bpr * 126;
        for (int s = tid; s < bpr * 144; s += 256)
        {
            const int b = s / 144, st = s - b * 144;
            const uint32_t state = n2_state(pay + (size_t)b * 126, 7, st, mut);
            const int o = b * 576 + st * 4;
            const N2Cw c = n2_cw(lut, tab[state], mut);
            row[o] = c.c0 * a; row[o + 1] = c.c1 * a; row[o + 2] = c.c2 * a; row[o + 3] = c.c3 * a;
        }
    }
    else
    {
        const float* w = e.t0 + r * (size_t)H;
        for (int c = tid; c < H; c += 256) row[c] = w[c];
    }
    __syncthreads();
    if (tier < 3) n2_r51_apply(row, sg, qm, H, k, 1, 0);
    if (!norm)
    {
        for (int c = tid; c < H; c += 256) y[(size_t)t * H + c] = n2_f2h(row[c]);
        return;
    }
    float ss = 0.0f;
    for (int c = tid; c < H; c += 256) { const float v = row[c]; ss = fmaf(v, v, ss); }
    ss = n2_block_sum(ss, part);
    const float inv = 1.0f / sqrtf(ss / (float)H + eps);
    for (int c = tid; c < H; c += 256) y[(size_t)t * H + c] = n2_f2h(row[c] * inv * gamma[c]);
}

// ───────────────────────────── LM head ─────────────────────────────
// logits[col, token] = h[col] . row(inv_perm[token]) for every token, rows read IN PLACE from the server head/vocab_v51 blob (sorted positions p):
//   p <  n1        t1  nf4 g128 (row-major, even column low nibble), against the r51-ROTATED hidden state
//   p <  n1+n2     t2  nf3 g128 (LSB-first 3-bit stream), rotated hidden
//   p <  vb        t3  trellis rate 8 (vocab LUT, per-row f16 alpha), rotated hidden
//   p >= vb        t0  plain f16 rows (the Mac container's head.t0_w), UNROTATED hidden
// One warp per token (a 256-thread block = 8 tokens) x NC hidden rows; grid (ceil(NV / 8), tiles). F32 accumulation, F32 logits (the soft-cap runs afterwards).
struct N2Head
{
    const unsigned char* t1q; const half* t1s;
    const unsigned char* t2q; const half* t2s;
    const unsigned char* t3;  const half* t3al;
    const half* t0;
    const uint32_t* invPerm;
    int n1, n2, n3, vb;
};

template <int NC>
__device__ __forceinline__ void n2_head_body(const N2Head hd, const uint32_t* __restrict__ lut, const unsigned short* __restrict__ tab, const half* __restrict__ xr,
                                             const half* __restrict__ xu, float* __restrict__ y, const int NV, const int C, const float cbNorm, const int mut)
{
    // nf4 / nf3 level tables in shared memory (a data-dependent __constant__ index serialises across lanes, #2542): 16 + 8 floats, conflict-free, bit-identical values.
    __shared__ float s_nf4[16], s_nf3[8];
    if (threadIdx.x < 16) s_nf4[threadIdx.x] = n2_nf4[threadIdx.x];
    if (threadIdx.x < 8) s_nf3[threadIdx.x] = n2_nf3[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int token = blockIdx.x * 8 + warp;
    const int t0 = blockIdx.y * NC;
    if (token >= NV) return;
    const int p = (int)hd.invPerm[token];
    float acc[NC];
#pragma unroll
    for (int n = 0; n < NC; n++) acc[n] = 0.0f;
    const half* xrp = xr + (size_t)t0 * C;
    if (p < hd.n1 + hd.n2)
    {
        const bool t1 = p < hd.n1;
        const size_t r = t1 ? p : p - hd.n1;
        const int lx = (mut & N2_MUT_HEAD_NF) ? 1 : 0;
        const half* sc = (t1 ? hd.t1s : hd.t2s) + r * (size_t)(C >> 7);
        for (int wi = lane; wi < (C >> 3); wi += 32)
        {
            const int k0 = wi * 8;
            float lv[8];
            if (t1)
            {
                const uint32_t u = reinterpret_cast<const uint32_t*>(hd.t1q + r * (size_t)(C >> 1))[wi];
#pragma unroll
                for (int j = 0; j < 8; j++) lv[j] = s_nf4[((u >> (4 * j)) & 15u) ^ lx];
            }
            else
            {
                const unsigned char* b = hd.t2q + r * ((size_t)C * 3 / 8) + (size_t)wi * 3;
                const uint32_t v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16);
#pragma unroll
                for (int j = 0; j < 8; j++) lv[j] = s_nf3[((v >> (3 * j)) & 7u) ^ lx];
            }
            const float s = n2_h2f(sc[k0 >> 7]);
#pragma unroll
            for (int n = 0; n < NC; n++)
            {
                const uint4 xv = *reinterpret_cast<const uint4*>(xrp + (size_t)n * C + k0);
                float xf[8];
                n2_unpack8(xv, xf);
                float d = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++) d = fmaf(lv[i], xf[i], d);
                acc[n] = fmaf(s, d, acc[n]);
            }
        }
    }
    else if (p < hd.vb)
    {
        const size_t r = (size_t)(p - hd.n1 - hd.n2);
        const int bpr = C / 576;
        const float alpha = n2_h2f(hd.t3al[r]) * cbNorm * (1.0f / 32.0f);
        const unsigned char* pay = hd.t3 + r * (size_t)bpr * 144;
        n2_trellis_lane<NC>(pay, 8, bpr, xrp, (size_t)C, lut, tab, nullptr, lane, mut & 7, acc);
#pragma unroll
        for (int n = 0; n < NC; n++) acc[n] *= alpha;
    }
    else
    {
        const half* w = hd.t0 + (size_t)(p - hd.vb) * C;
        const half* xup = xu + (size_t)t0 * C;
        for (int k0 = lane * 8; k0 < C; k0 += 256)
        {
            const uint4 wv = *reinterpret_cast<const uint4*>(w + k0);
            float wf[8];
            n2_unpack8(wv, wf);
#pragma unroll
            for (int n = 0; n < NC; n++)
            {
                const uint4 xv = *reinterpret_cast<const uint4*>(xup + (size_t)n * C + k0);
                float xf[8];
                n2_unpack8(xv, xf);
                float d = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++) d = fmaf(wf[i], xf[i], d);
                acc[n] += d;
            }
        }
    }
#pragma unroll
    for (int n = 0; n < NC; n++) acc[n] = n2_warp_sum(acc[n]);
    if (lane == 0)
    {
        const int at = (mut & N2_MUT_HEAD_PERM) ? p : token;
#pragma unroll
        for (int n = 0; n < NC; n++) y[(size_t)(t0 + n) * NV + at] = acc[n];
    }
}

#define N2_HEAD_KERNEL(NAME, NC) \
    extern "C" __global__ void __launch_bounds__(256) NAME(const N2Head hd, const uint32_t* __restrict__ lut, const unsigned short* __restrict__ tab, const half* __restrict__ xr, \
        const half* __restrict__ xu, float* __restrict__ y, const int NV, const int C, const float cbNorm, const int mut) \
    { n2_head_body<NC>(hd, lut, tab, xr, xu, y, NV, C, cbNorm, mut); }

N2_HEAD_KERNEL(n2_head_n1, 1)
N2_HEAD_KERNEL(n2_head_n4, 4)
