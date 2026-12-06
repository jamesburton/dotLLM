// Qwen4-Exp (Qwen3.8-Flash-Next) CUDA kernels (issue #2168): the 4-stream gated residual ("hyper-connection", GR), the QSA indexer
// (block pooling, scoring, top-k selection) and the QSA gather attention. CPU references: Qwen4ExpGatedResidual.cs and Qwen4ExpQsa.cs.
//
// Storage rule (CLAUDE.md "Precision & Expansion Rules", #1107): the cross-layer residual streams and the indexer's pooled keys / tail /
// scores are the only tensors this file stores, and each is templated on its element type. The default ("compact") instantiations are
// BF16 residual and F16 indexer state; the _f32 instantiations exist as the reference arm for parity tests (reference/baseline
// comparisons are the rule's standing exception). Every reduction accumulates in F32 registers.
// The per-chunk scratch these kernels exchange with the projections (group-norm output xn, low-rank buffer, mix, write gains, indexer q / k
// rows; type XT) is F16 in the compact arm, so the GEMMs read and write it directly (no F32 staging), and F32 only in the reference arm.
// Indexing is size_t / int64_t throughout (CUDA `long` is 32-bit on Windows).

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>

template <typename T> struct Q4eCvt;
template <> struct Q4eCvt<float>
{
    static __device__ __forceinline__ float ld(const float* p, size_t i) { return p[i]; }
    static __device__ __forceinline__ void st(float* p, size_t i, float v) { p[i] = v; }
};
template <> struct Q4eCvt<__half>
{
    static __device__ __forceinline__ float ld(const __half* p, size_t i) { return __half2float(p[i]); }
    static __device__ __forceinline__ void st(__half* p, size_t i, float v) { p[i] = __float2half_rn(v); }
};
template <> struct Q4eCvt<__nv_bfloat16>
{
    static __device__ __forceinline__ float ld(const __nv_bfloat16* p, size_t i) { return __bfloat162float(p[i]); }
    static __device__ __forceinline__ void st(__nv_bfloat16* p, size_t i, float v) { p[i] = __float2bfloat16_rn(v); }
};

__device__ __forceinline__ float* q4e_smem() { extern __shared__ float q4e_dyn_smem[]; return q4e_dyn_smem; }
__device__ __forceinline__ float q4e_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Block-wide sum of `v`; `red` is __shared__ float[32]; every thread receives the total. blockDim.x must be a multiple of 32.
__device__ __forceinline__ float q4e_block_sum(float v, float* red)
{
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    float t = (lane < nw) ? red[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    return t;
}

__device__ __forceinline__ float q4e_block_max(float v, float* red)
{
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    const int nw = blockDim.x >> 5;
    float t = (lane < nw) ? red[lane] : -3.0e38f;
    for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
    return t;
}

// ───────────────────────────── gated residual ─────────────────────────────

// res[t, s, :] = emb[t, :]   (Qwen4ExpGatedResidual.Broadcast)
template <typename RT>
__device__ void q4e_broadcast_impl(const float* __restrict__ emb, RT* __restrict__ res, int T, int S, int H)
{
    const size_t row = (size_t)S * H, total = (size_t)T * row;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x)
    {
        const size_t t = i / row, h = (i - t * row) % (size_t)H;
        Q4eCvt<RT>::st(res, i, emb[t * H + h]);
    }
}

// xn[t, s, :] = rmsnorm(res[t, s, :]) * gamma[s, :]   grid = T * S blocks   (Qwen4ExpGatedResidual.GroupRmsNorm)
template <typename RT, typename XT>
__device__ void q4e_group_rmsnorm_impl(const RT* __restrict__ res, const float* __restrict__ gamma, XT* __restrict__ xn, int S, int H, float eps)
{
    __shared__ float red[32];
    const size_t base = (size_t)blockIdx.x * H;
    const int s = blockIdx.x % S;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) { const float v = Q4eCvt<RT>::ld(res, base + i); ss += v * v; }
    ss = q4e_block_sum(ss, red);
    const float scale = 1.0f / sqrtf(ss / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x)
        Q4eCvt<XT>::st(xn, base + i, Q4eCvt<RT>::ld(res, base + i) * scale * gamma[(size_t)s * H + i]);
}

// res[t, s, :] += gains[t, s] * y[t, :]   (Qwen4ExpGatedResidual.Write)
template <typename RT, typename XT>
__device__ void q4e_write_impl(RT* __restrict__ res, const float* __restrict__ y, const XT* __restrict__ gains, int T, int S, int H)
{
    const size_t row = (size_t)S * H, total = (size_t)T * row;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x)
    {
        const size_t t = i / row, rem = i - t * row, s = rem / (size_t)H, h = rem - s * (size_t)H;
        Q4eCvt<RT>::st(res, i, Q4eCvt<RT>::ld(res, i) + Q4eCvt<XT>::ld(gains, t * S + s) * y[t * H + h]);
    }
}

template <typename RT>
__device__ void q4e_to_f32_impl(const RT* __restrict__ src, float* __restrict__ dst, size_t n)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) dst[i] = Q4eCvt<RT>::ld(src, i);
}

template <typename RT>
__device__ void q4e_from_f32_impl(const float* __restrict__ src, RT* __restrict__ dst, size_t n)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) Q4eCvt<RT>::st(dst, i, src[i]);
}

#define Q4E_RES_KERNELS(SUF, RT, XT) \
extern "C" __global__ void __launch_bounds__(256) q4e_broadcast_##SUF(const float* emb, RT* res, int T, int S, int H) { q4e_broadcast_impl<RT>(emb, res, T, S, H); } \
extern "C" __global__ void __launch_bounds__(256) q4e_group_rmsnorm_##SUF(const RT* res, const float* gamma, XT* xn, int S, int H, float eps) { q4e_group_rmsnorm_impl<RT, XT>(res, gamma, xn, S, H, eps); } \
extern "C" __global__ void __launch_bounds__(256) q4e_write_##SUF(RT* res, const float* y, const XT* gains, int T, int S, int H) { q4e_write_impl<RT, XT>(res, y, gains, T, S, H); } \
extern "C" __global__ void __launch_bounds__(256) q4e_res_to_f32_##SUF(const RT* src, float* dst, size_t n) { q4e_to_f32_impl<RT>(src, dst, n); } \
extern "C" __global__ void __launch_bounds__(256) q4e_res_from_f32_##SUF(const float* src, RT* dst, size_t n) { q4e_from_f32_impl<RT>(src, dst, n); }

Q4E_RES_KERNELS(f32, float, float)
Q4E_RES_KERNELS(bf16, __nv_bfloat16, __half)

// v = silu(v / S)   (Qwen4ExpGatedResidual.ActivateLowRank)
template <typename XT>
__device__ void q4e_activate_low_rank_impl(XT* v, size_t n, int S)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    {
        const float a = Q4eCvt<XT>::ld(v, i) / (float)S;
        Q4eCvt<XT>::st(v, i, a / (1.0f + expf(-a)));
    }
}

// h[t, :] = mean_s( sigmoid(up[t, s, :]) * xn[t, s, :] )   grid = T blocks   (Qwen4ExpGatedResidual.MixAndMean). h is the host's F32 block input.
template <typename XT>
__device__ void q4e_mix_and_mean_impl(const XT* __restrict__ up, const XT* __restrict__ xn, float* __restrict__ h, int S, int H)
{
    const size_t t = blockIdx.x, row = (size_t)S * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x)
    {
        float acc = q4e_sigmoid(Q4eCvt<XT>::ld(up, t * row + i)) * Q4eCvt<XT>::ld(xn, t * row + i);
        for (int s = 1; s < S; s++) acc += q4e_sigmoid(Q4eCvt<XT>::ld(up, t * row + (size_t)s * H + i)) * Q4eCvt<XT>::ld(xn, t * row + (size_t)s * H + i);
        h[t * H + i] = acc * (1.0f / (float)S);
    }
}

// g = 2 * sigmoid(g / S)   (Qwen4ExpGatedResidual.InjectGains)
template <typename XT>
__device__ void q4e_inject_gains_impl(XT* g, size_t n, int S)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        Q4eCvt<XT>::st(g, i, 2.0f * q4e_sigmoid(Q4eCvt<XT>::ld(g, i) * (1.0f / (float)S)));
}

// Indexer query prep in place on [T, heads, d] (compact arm only; the reference arm runs the host's F32 RMS norm + rope kernels): RMS norm with an F32
// gamma, then NeoX rope at positions[t] over the first ropeDim channels (rope_f32 with rope_type 1). grid = T * heads blocks, dyn smem = (d + 32) floats.
template <typename XT>
__device__ void q4e_idx_qprep_impl(XT* __restrict__ iq, const float* __restrict__ gamma, const int* __restrict__ positions, int heads, int d, float eps, int ropeDim, float theta)
{
    float* sm = q4e_smem();
    float* x = sm;
    float* red = sm + d;
    const size_t base = (size_t)blockIdx.x * d;
    const int tok = blockIdx.x / heads;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) { const float v = Q4eCvt<XT>::ld(iq, base + c); x[c] = v; ss += v * v; }
    ss = q4e_block_sum(ss, red);
    const float scale = 1.0f / sqrtf(ss / (float)d + eps);
    __syncthreads();
    for (int c = threadIdx.x; c < d; c += blockDim.x) x[c] = x[c] * scale * gamma[c];
    __syncthreads();
    const int half = ropeDim / 2;
    const float pos = (float)positions[tok];
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        float v = x[c];
        if (c < ropeDim)
        {
            const int i = c < half ? c : c - half;
            const float freq = 1.0f / powf(theta, (float)(2 * i) / (float)ropeDim);
            const float angle = pos * freq;
            const float cs = cosf(angle), sn = sinf(angle);
            const float x0 = x[i], x1 = x[i + half];
            v = (c < half) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
        Q4eCvt<XT>::st(iq, base + c, v);
    }
}

#define Q4E_SCRATCH_KERNELS(SUF, XT) \
extern "C" __global__ void __launch_bounds__(256) q4e_activate_low_rank_##SUF(XT* v, size_t n, int S) { q4e_activate_low_rank_impl<XT>(v, n, S); } \
extern "C" __global__ void __launch_bounds__(256) q4e_mix_and_mean_##SUF(const XT* up, const XT* xn, float* h, int S, int H) { q4e_mix_and_mean_impl<XT>(up, xn, h, S, H); } \
extern "C" __global__ void __launch_bounds__(256) q4e_inject_gains_##SUF(XT* g, size_t n, int S) { q4e_inject_gains_impl<XT>(g, n, S); }

Q4E_SCRATCH_KERNELS(f32, float)
Q4E_SCRATCH_KERNELS(f16, __half)

extern "C" __global__ void __launch_bounds__(256) q4e_idx_qprep_f16(__half* iq, const float* gamma, const int* positions, int heads, int d, float eps, int ropeDim, float theta)
{ q4e_idx_qprep_impl<__half>(iq, gamma, positions, heads, d, eps, ropeDim, theta); }

// Evaluation arm only (CudaQwen3MoeHybridTransformerModel.Q4FakeQ8Scratch): round-trips [rows, rowLen] F16 values through q8_0 in place. One warp per
// 32-element block along a row (the last block of a row may be short): F16 absmax / 127 scale, int8 round to nearest, dequantized back to F16.
extern "C" __global__ void __launch_bounds__(256) q4e_fake_q8_f16(__half* x, int rows, int rowLen)
{
    const int lane = threadIdx.x & 31;
    const int blocksPerRow = (rowLen + 31) / 32;
    const long long blk = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (blk >= (long long)rows * blocksPerRow) return;
    const long long r = blk / blocksPerRow;
    const int c = (int)(blk - r * blocksPerRow) * 32 + lane;
    const bool on = c < rowLen;
    const size_t i = (size_t)r * rowLen + c;
    const float v = on ? __half2float(x[i]) : 0.0f;
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = __half2float(__float2half_rn(amax / 127.0f));
    const float q = d > 0.0f ? fminf(fmaxf(rintf(v / d), -127.0f), 127.0f) : 0.0f;
    if (on) x[i] = __float2half_rn(q * d);
}

// ───────────────────────────── QSA indexer ─────────────────────────────

// Pools every block that completes inside this chunk. Token p of the sequence is read from `tail` (positions [b0*bs, first), b0 = first / bs)
// or from `chunk` (positions [first, first + T)). Mean (F32, summed in token order, then * 1/bs), RMS norm with gamma, NeoX rope at the block's
// first position over the first ropeDim channels (Qwen4ExpIndexerCache.Append). grid = number of completed blocks, dyn smem = (d + 32) floats.
template <typename IT>
__device__ void q4e_idx_pool_impl(const IT* __restrict__ chunk, const IT* __restrict__ tail, IT* __restrict__ pooled, const float* __restrict__ gamma,
                                  int first, int bs, int d, float eps, int ropeDim, float theta)
{
    float* sm = q4e_smem();
    float* mean = sm;
    float* red = sm + d;
    const int b0 = first / bs;
    const int b = b0 + blockIdx.x;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        float acc = 0.0f;
        for (int j = 0; j < bs; j++)
        {
            const int p = b * bs + j;
            acc += (p < first) ? Q4eCvt<IT>::ld(tail, (size_t)(p - b0 * bs) * d + c) : Q4eCvt<IT>::ld(chunk, (size_t)(p - first) * d + c);
        }
        const float m = acc * (1.0f / (float)bs);
        mean[c] = m;
        ss += m * m;
    }
    ss = q4e_block_sum(ss, red);
    const float scale = 1.0f / sqrtf(ss / (float)d + eps);
    __syncthreads();
    for (int c = threadIdx.x; c < d; c += blockDim.x) mean[c] = mean[c] * scale * gamma[c];
    __syncthreads();
    const int half = ropeDim / 2;
    const float startPos = (float)((size_t)b * bs);
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        float v = mean[c];
        if (c < ropeDim)
        {
            const int i = c < half ? c : c - half;
            const float freq = 1.0f / powf(theta, (float)(2 * i) / (float)ropeDim);
            const float angle = startPos * freq;
            const float cs = cosf(angle), sn = sinf(angle);
            const float x0 = mean[i], x1 = mean[i + half];
            v = (c < half) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        }
        Q4eCvt<IT>::st(pooled, (size_t)b * d + c, v);
    }
}

// New partial-block tail after the chunk: tokens [newTotal - newTotal % bs, newTotal). One block; dyn smem = bs * d floats (staged so the
// in-place overlap with the old tail cannot race).
template <typename IT>
__device__ void q4e_idx_tail_impl(const IT* __restrict__ chunk, IT* __restrict__ tail, int first, int T, int bs, int d)
{
    float* sm = q4e_smem();
    const int newTotal = first + T, tailNew = newTotal % bs, b0 = first / bs;
    for (int e = threadIdx.x; e < tailNew * d; e += blockDim.x)
    {
        const int j = e / d, c = e - j * d;
        const int p = newTotal - tailNew + j;
        sm[e] = (p < first) ? Q4eCvt<IT>::ld(tail, (size_t)(p - b0 * bs) * d + c) : Q4eCvt<IT>::ld(chunk, (size_t)(p - first) * d + c);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < tailNew * d; e += blockDim.x) Q4eCvt<IT>::st(tail, (size_t)e, sm[e]);
}

// scores[r, b] = (sum_h max(0, dot(iq[tok, h, :], pooled[b, :]))) / sqrt(d) for every complete block visible to row r's position, rows whose
// visible block count fits the budget are dense and skipped. grid = (ceil(maxBlocks / 8), rows), 256 threads (8 warps, one block per warp).
template <typename IT>
__device__ void q4e_idx_score_impl(const IT* __restrict__ iq, const IT* __restrict__ pooled, IT* __restrict__ scores, const int* __restrict__ positions,
                                   int row0, int heads, int d, int bs, int budgetBlocks, size_t scoreStride)
{
    float* qs = q4e_smem();
    const int r = blockIdx.y, tok = row0 + r;
    const int nb = (positions[tok] + 1) / bs;
    if (nb <= budgetBlocks) return;
    for (int e = threadIdx.x; e < heads * d; e += blockDim.x) qs[e] = Q4eCvt<IT>::ld(iq, (size_t)tok * heads * d + e);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int b = blockIdx.x * 8 + warp;
    if (b >= nb) return;
    const float inv = 1.0f / sqrtf((float)d);
    float s = 0.0f;
    for (int h = 0; h < heads; h++)
    {
        float dot = 0.0f;
        for (int c = lane; c < d; c += 32) dot += qs[h * d + c] * Q4eCvt<IT>::ld(pooled, (size_t)b * d + c);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (dot > 0.0f) s += dot;
    }
    if (lane == 0) Q4eCvt<IT>::st(scores, (size_t)r * scoreStride + b, s * inv);
}

// Block-wide exclusive scan of an int flag; returns the exclusive prefix and writes the block total to *total. blockDim.x == 1024.
__device__ __forceinline__ int q4e_block_excl_scan(int v, int* warpSums, int* total)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == 31) warpSums[warp] = x;
    __syncthreads();
    if (warp == 0)
    {
        int w = warpSums[lane];
        int wx = w;
        for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, wx, o); if (lane >= o) wx += y; }
        warpSums[lane] = wx - w;      // exclusive prefix of the warp sums
        if (lane == 31) *total = wx;
    }
    __syncthreads();
    return warpSums[warp] + x - v;
}

__device__ __forceinline__ unsigned q4e_key_bits(float s) { return __float_as_uint(s > 0.0f ? s : 0.0f); }   // scores are >= 0: the bit pattern orders like the value

// Top `budgetBlocks` blocks of each sparse row by (score desc, index asc), emitted in ASCENDING block order (Qwen4ExpQsa.SelectBlocks).
// The k-th largest key is found by a 32-step bitwise search, then ties at that key take the lowest indices. grid = rows, 1024 threads.
template <typename IT>
__device__ void q4e_qsa_select_impl(const IT* __restrict__ scores, int* __restrict__ sel, const int* __restrict__ positions,
                                    int row0, int bs, int budgetBlocks, size_t scoreStride)
{
    __shared__ int cnt, total, warpSums[32];
    const int r = blockIdx.x, tok = row0 + r;
    const int nb = (positions[tok] + 1) / bs;
    if (nb <= budgetBlocks) return;
    const IT* sc = scores + (size_t)r * scoreStride;
    unsigned prefix = 0;
    for (int bit = 31; bit >= 0; bit--)
    {
        const unsigned cand = prefix | (1u << bit);
        if (threadIdx.x == 0) cnt = 0;
        __syncthreads();
        int local = 0;
        for (int b = threadIdx.x; b < nb; b += blockDim.x) local += (q4e_key_bits(Q4eCvt<IT>::ld(sc, b)) >= cand) ? 1 : 0;
        atomicAdd(&cnt, local);
        __syncthreads();
        if (cnt >= budgetBlocks) prefix = cand;
        __syncthreads();
    }
    // Number of keys strictly above the threshold, then the tie quota.
    if (threadIdx.x == 0) cnt = 0;
    __syncthreads();
    int local = 0;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) local += (q4e_key_bits(Q4eCvt<IT>::ld(sc, b)) > prefix) ? 1 : 0;
    atomicAdd(&cnt, local);
    __syncthreads();
    const int need = budgetBlocks - cnt;     // ties to take, lowest index first
    int eqBase = 0, selBase = 0;
    for (int c0 = 0; c0 < nb; c0 += blockDim.x)
    {
        const int b = c0 + threadIdx.x;
        const unsigned k = (b < nb) ? q4e_key_bits(Q4eCvt<IT>::ld(sc, b)) : 0u;
        const int gt = (b < nb && k > prefix) ? 1 : 0;
        const int eq = (b < nb && k == prefix) ? 1 : 0;
        const int eqEx = q4e_block_excl_scan(eq, warpSums, &total);
        const int eqTotal = total;
        const int chosen = gt || (eq && (eqBase + eqEx) < need);
        const int selEx = q4e_block_excl_scan(chosen, warpSums, &total);
        if (chosen) sel[(size_t)r * budgetBlocks + selBase + selEx] = b;
        selBase += total;
        eqBase += eqTotal;
        __syncthreads();
    }
}

#define Q4E_IDX_KERNELS(SUF, IT) \
extern "C" __global__ void __launch_bounds__(256) q4e_idx_pool_##SUF(const IT* chunk, const IT* tail, IT* pooled, const float* gamma, int first, int bs, int d, float eps, int ropeDim, float theta) { q4e_idx_pool_impl<IT>(chunk, tail, pooled, gamma, first, bs, d, eps, ropeDim, theta); } \
extern "C" __global__ void __launch_bounds__(256) q4e_idx_tail_##SUF(const IT* chunk, IT* tail, int first, int T, int bs, int d) { q4e_idx_tail_impl<IT>(chunk, tail, first, T, bs, d); } \
extern "C" __global__ void __launch_bounds__(256) q4e_idx_score_##SUF(const IT* iq, const IT* pooled, IT* scores, const int* positions, int row0, int heads, int d, int bs, int budgetBlocks, size_t scoreStride) { q4e_idx_score_impl<IT>(iq, pooled, scores, positions, row0, heads, d, bs, budgetBlocks, scoreStride); } \
extern "C" __global__ void __launch_bounds__(1024) q4e_qsa_select_##SUF(const IT* scores, int* sel, const int* positions, int row0, int bs, int budgetBlocks, size_t scoreStride) { q4e_qsa_select_impl<IT>(scores, sel, positions, row0, bs, budgetBlocks, scoreStride); }

Q4E_IDX_KERNELS(f32, float)
Q4E_IDX_KERNELS(f16, __half)

// ───────────────────────────── QSA gather attention ─────────────────────────────

// ---- K/V element access: F16 rows or Q8_0 rows (#2254) ----
// Q8_0 rows are ggml blocks of 34 bytes (an F16 scale, then 32 int8) over the flat [maxLen, nKV * d] row-major element index, so one block never crosses a
// head (d is a multiple of 32) and a row of nKV * d elements is nKV * d / 32 * 34 bytes. mutant (test seam, 0 in production): 1 = the scale of the NEIGHBOUR
// block (wrong scale index), 3 = V is dequantised with K's scale (the "V block read with K's scale" mutant).
#define Q4E_Q8_BLOCK_BYTES 34

__device__ __forceinline__ float q4e_q8_elem(const unsigned char* __restrict__ qBase, const unsigned char* __restrict__ scaleBase, size_t e, int mutant)
{
    size_t blk = e >> 5;
    const size_t sblk = mutant == 1 ? (blk ^ 1) : blk;
    const float s = __half2float(*reinterpret_cast<const __half*>(scaleBase + sblk * Q4E_Q8_BLOCK_BYTES));
    const int q = *reinterpret_cast<const signed char*>(qBase + blk * Q4E_Q8_BLOCK_BYTES + 2 + (e & 31));
    return (float)q * s;
}

template <bool Q8>
__device__ __forceinline__ float q4e_k_elem(const unsigned char* __restrict__ kc, size_t e, int mutant)
{
    if constexpr (Q8) return q4e_q8_elem(kc, kc, e, mutant);
    else return __half2float(reinterpret_cast<const __half*>(kc)[e]);
}

template <bool Q8>
__device__ __forceinline__ float q4e_v_elem(const unsigned char* __restrict__ vc, const unsigned char* __restrict__ kc, size_t e, int mutant)
{
    if constexpr (Q8) return q4e_q8_elem(vc, mutant == 3 ? kc : vc, e, mutant);
    else return __half2float(reinterpret_cast<const __half*>(vc)[e]);
}

// One (row, head) per block, 128 threads. Keys: dense rows (visible complete blocks fit the budget) attend positions [0, pos]; sparse rows attend the
// selected blocks (ascending) then the partial tail block (Qwen4ExpQsa.BuildKeyList). K / V are read straight from the F16 / Q8_0 cache (no widened copy).
// Softmax in F32 registers / shared memory. dyn smem = (maxKeys + d) floats, maxKeys = budgetBlocks * bs + bs - 1.
template <bool Q8>
__device__ void q4e_qsa_attention_impl(
    const float* __restrict__ q,          // [T, nH, d] F32 (normed, roped)
    const unsigned char* __restrict__ kc, // [maxLen, nKV * d] F16, or Q8_0 blocks
    const unsigned char* __restrict__ vc,
    const int* __restrict__ sel,          // [rows, budgetBlocks]
    const int* __restrict__ positions,
    float* __restrict__ out,              // [T, nH, d]
    int row0, int nH, int nKV, int d, int bs, int budgetBlocks, float scale, int mutant)
{
    float* sm = q4e_smem();
    const int r = blockIdx.x, tok = row0 + r, h = blockIdx.y;
    const int pos = positions[tok];
    const int nb = (pos + 1) / bs;
    const bool dense = nb <= budgetBlocks;
    const int tailCount = pos + 1 - nb * bs;
    const int n = dense ? pos + 1 : budgetBlocks * bs + tailCount;
    const int maxKeys = budgetBlocks * bs + bs - 1;
    float* scores = sm;
    float* qs = sm + maxKeys;
    __shared__ float red[32];
    const int kvh = h / (nH / nKV);
    const size_t kvElems = (size_t)nKV * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) qs[c] = q[((size_t)tok * nH + h) * d + c];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float localMax = -3.0e38f;
    for (int i = warp; i < n; i += 4)
    {
        const int key = dense ? i : (i < budgetBlocks * bs ? sel[(size_t)r * budgetBlocks + i / bs] * bs + (i % bs) : nb * bs + (i - budgetBlocks * bs));
        const size_t base = (size_t)key * kvElems + (size_t)kvh * d;
        float dot = 0.0f;
        for (int c = lane; c < d; c += 32) dot += qs[c] * q4e_k_elem<Q8>(kc, base + c, mutant);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        dot *= scale;
        if (lane == 0) scores[i] = dot;
        localMax = fmaxf(localMax, dot);
    }
    const float mx = q4e_block_max(localMax, red);    // also orders the scores[] writes before the reads below
    float localSum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float e = expf(scores[i] - mx); scores[i] = e; localSum += e; }
    const float sum = q4e_block_sum(localSum, red);
    __syncthreads();
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        float acc = 0.0f;
        for (int i = 0; i < n; i++)
        {
            const int key = dense ? i : (i < budgetBlocks * bs ? sel[(size_t)r * budgetBlocks + i / bs] * bs + (i % bs) : nb * bs + (i - budgetBlocks * bs));
            acc += scores[i] * q4e_v_elem<Q8>(vc, kc, (size_t)key * kvElems + (size_t)kvh * d + c, mutant);
        }
        out[((size_t)tok * nH + h) * d + c] = acc / sum;
    }
}

extern "C" __global__ void __launch_bounds__(128) q4e_qsa_attention(
    const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc, const int* __restrict__ sel, const int* __restrict__ positions,
    float* __restrict__ out, int row0, int nH, int nKV, int d, int bs, int budgetBlocks, float scale)
{
    q4e_qsa_attention_impl<false>(q, reinterpret_cast<const unsigned char*>(kc), reinterpret_cast<const unsigned char*>(vc), sel, positions, out, row0, nH, nKV, d, bs, budgetBlocks, scale, 0);
}

// Q8_0 K/V twin (#2254): same algorithm, K / V dequantised in registers inside the loads.
extern "C" __global__ void __launch_bounds__(128) q4e_qsa_attention_q8(
    const float* __restrict__ q, const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc, const int* __restrict__ sel, const int* __restrict__ positions,
    float* __restrict__ out, int row0, int nH, int nKV, int d, int bs, int budgetBlocks, float scale, int mutant)
{
    q4e_qsa_attention_impl<true>(q, kc, vc, sel, positions, out, row0, nH, nKV, d, bs, budgetBlocks, scale, mutant);
}

// F32 -> Q8_0 K/V rows (#2254), one warp per 32-element block, ggml quantize_row_q8_0: d = amax / 127 (stored as F16), q = round-half-away(x / d) (x * (1 / d), as ggml
// and the CPU host do), clamped to +-127. Reads the F32 projections directly (no F16 intermediate). mutant (test seam): 2 = truncate instead of round.
extern "C" __global__ void __launch_bounds__(256) q4e_quant_q8_kv(const float* __restrict__ src, unsigned char* __restrict__ dst, long long nBlocks, int mutant)
{
    const long long b = (long long)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= nBlocks) return;
    const int lane = threadIdx.x & 31;
    const float x = src[b * 32 + lane];
    float amax = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float dsc = amax / 127.0f;
    const float id = dsc != 0.0f ? 1.0f / dsc : 0.0f;
    unsigned char* blk = dst + (size_t)b * Q4E_Q8_BLOCK_BYTES;
    const float v = x * id;
    int qi = (int)(mutant == 2 ? truncf(v) : roundf(v));
    qi = max(-127, min(127, qi));
    reinterpret_cast<signed char*>(blk + 2)[lane] = (signed char)qi;
    if (lane == 0) *reinterpret_cast<__half*>(blk) = __float2half(dsc);
}

// De-interleaves the fused [q | gate] projection: qg[t, h, 0:d] -> q, qg[t, h, d:2d] -> gate (one launch instead of 2 * T * numHeads memcpys).
extern "C" __global__ void __launch_bounds__(256) q4e_split_qgate(const float* __restrict__ qg, float* __restrict__ q, float* __restrict__ gate, int T, int nH, int d)
{
    const size_t total = (size_t)T * nH * d;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x)
    {
        const size_t th = i / (size_t)d, c = i - th * (size_t)d;
        const size_t src = th * 2 * (size_t)d + c;
        q[i] = qg[src];
        gate[i] = qg[src + d];
    }
}

// ───────────────────────────── MTP draft head (issue #2185) ─────────────────────────────
// The head's front is eh_proj([enorm(embed(token)) ; hnorm(R_in[s])]) per stream (CPU reference: Qwen4ExpTransformerModel.MtpFront). eh_proj is
// one [2H -> H] projection over the [rows * S, 2H] concatenation: the first half of every row is the token's normed embedding (the same for every
// stream of a row), the second half is that stream's group-normed trunk residual.

// cat[(t * S + s), 0:H) = e[t, :]; cat[(t * S + s), H:2H) = hn[(t * S + s), :]   (rows = T * S; e is the F32 normed embedding, hn / cat are XT scratch).
template <typename XT>
__device__ void q4e_mtp_cat_impl(const float* __restrict__ e, const XT* __restrict__ hn, XT* __restrict__ cat, size_t rows, int S, int H)
{
    const size_t total = rows * (size_t)H;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x)
    {
        const size_t row = i / (size_t)H, h = i - row * (size_t)H, t = row / (size_t)S;
        Q4eCvt<XT>::st(cat, row * 2 * (size_t)H + h, e[t * (size_t)H + h]);
        Q4eCvt<XT>::st(cat, row * 2 * (size_t)H + (size_t)H + h, Q4eCvt<XT>::ld(hn, i));
    }
}

// dst[i] = (RT) src[i]: the eh_proj output (XT scratch) becomes the head's residual rows (RT storage: BF16 compact, F32 reference).
template <typename XT, typename RT>
__device__ void q4e_mtp_to_res_impl(const XT* __restrict__ src, RT* __restrict__ dst, size_t n)
{
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        Q4eCvt<RT>::st(dst, i, Q4eCvt<XT>::ld(src, i));
}

#define Q4E_MTP_KERNELS(SUF, RT, XT) \
extern "C" __global__ void __launch_bounds__(256) q4e_mtp_cat_##SUF(const float* e, const XT* hn, XT* cat, size_t rows, int S, int H) { q4e_mtp_cat_impl<XT>(e, hn, cat, rows, S, H); } \
extern "C" __global__ void __launch_bounds__(256) q4e_mtp_to_res_##SUF(const XT* src, RT* dst, size_t n) { q4e_mtp_to_res_impl<XT, RT>(src, dst, n); }

Q4E_MTP_KERNELS(f32, float, float)
Q4E_MTP_KERNELS(bf16, __nv_bfloat16, __half)

// Dense attention over the head's own F16 K/V cells for the last `window` cells up to each row's cell position (the head has no indexer: it is dense
// over every cell, exact while pos + 1 <= window; beyond that only the trailing `window` cells are read, a draft-only approximation since the verify
// forward decides every emitted token). One (row, head) per block, 128 threads, F32 softmax. dyn smem = (window + d) floats.
extern "C" __global__ void __launch_bounds__(128) q4e_dense_window_attention(
    const float* __restrict__ q,          // [T, nH, d] F32 (normed, roped)
    const __half* __restrict__ kc,        // [cells, nKV * d] F16
    const __half* __restrict__ vc,
    const int* __restrict__ positions,    // cell position of each row
    float* __restrict__ out,              // [T, nH, d]
    int row0, int nH, int nKV, int d, int window, float scale)
{
    float* sm = q4e_smem();
    const int tok = row0 + blockIdx.x, h = blockIdx.y;
    const int pos = positions[tok];
    const int n = (pos + 1 < window) ? pos + 1 : window;
    const int start = pos + 1 - n;
    float* scores = sm;
    float* qs = sm + window;
    __shared__ float red[32];
    const int kvh = h / (nH / nKV);
    const size_t kvElems = (size_t)nKV * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) qs[c] = q[((size_t)tok * nH + h) * d + c];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float localMax = -3.0e38f;
    for (int i = warp; i < n; i += 4)
    {
        const __half* kp = kc + (size_t)(start + i) * kvElems + (size_t)kvh * d;
        float dot = 0.0f;
        for (int c = lane; c < d; c += 32) dot += qs[c] * __half2float(kp[c]);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        dot *= scale;
        if (lane == 0) scores[i] = dot;
        localMax = fmaxf(localMax, dot);
    }
    const float mx = q4e_block_max(localMax, red);
    float localSum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float e = expf(scores[i] - mx); scores[i] = e; localSum += e; }
    const float sum = q4e_block_sum(localSum, red);
    __syncthreads();
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        float acc = 0.0f;
        for (int i = 0; i < n; i++) acc += scores[i] * __half2float(vc[(size_t)(start + i) * kvElems + (size_t)kvh * d + c]);
        out[((size_t)tok * nH + h) * d + c] = acc / sum;
    }
}
