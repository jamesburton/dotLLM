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

// ───────────── GQA-grouped QSA gather (#2239 decode depth; CUDA twin of the Vulkan qsa_attention_gqa_f16kv + qsa_merge_f32) ─────────────
// q4e_qsa_attention above runs one block per (row, query head), so each of a KV head's G query heads re-reads the same K / V rows: at the 2051-key
// budget that is G x 2 x 4 MiB per layer per decoded token on Qwen4-35B (16 heads over 2 KV heads, head_dim 256). The grouped kernel runs one block per
// (KV head, split, row) and reads every listed K / V row ONCE for all G heads; a second kernel merges the per-split online-softmax states. Serves 1..15
// rows (decode and MTP verify); head_dim == 256, G <= 8 and an F16 K/V cache are host-gated (a Q8_0 cache keeps q4e_qsa_attention_q8, #2254).
//   scores : a warp owns a key at a time, lane l holds columns 8l..8l+7 (one 16-byte F16 load); each lane forms G partial dots, a reduce-scatter over the
//            32 lanes (4+2+1 halving shuffles, then 2 xor adds = 9 shuffles for 8 heads, not 5 per head) leaves head (lane >> 2) & 7 in lanes with
//            (lane & 3) == 0. Softmax inside a split is exact (max, expf, sum in F32), merged across splits by q4e_qsa_merge.
//   P . V  : thread t owns 4 columns (8-byte load, 64 threads cover a row) of key slot t >> 6 (4 slots); G x 4 F32 accumulators; the 4 slots are
//            summed through shared memory once per head at the end.
// Every accumulation (dots, softmax sum, P.V, merge) is F32 in registers / shared memory. The per-split partials q4e_qsa_merge consumes follow the
// signed-off split-KV pattern (docs/PRECISION.md E18 / E21, CUDA dense decode #1922): the split's O is stored NORMALISED (o / l, bounded by max|v|) in F16,
// m and l stay F32; the merge weights each split by exp(m_s - M) * l_s in F32. rows x nH x splits x (512 + 8) bytes <= 0.5 MiB (host-sized).
#define Q4E_GQA_THREADS 256
#define Q4E_GQA_HD 256
#define Q4E_NEG_INF (-3.0e38f)

// Dyn smem (floats): scores [chunkMax][8] | keypos [chunkMax] (int) | red [3][256] | m,l [16]. chunkMax MUST be a multiple of 4: red is read / written as float4.
extern "C" __global__ void __launch_bounds__(Q4E_GQA_THREADS) q4e_qsa_attention_gqa(
    const float* __restrict__ q,          // [T, nH, 256] F32 (normed, roped)
    const __half* __restrict__ kc,        // [maxLen, nKV * 256] F16
    const __half* __restrict__ vc,
    const int* __restrict__ sel,          // [rows, budgetBlocks]
    const int* __restrict__ positions,
    __half* __restrict__ partO,           // [rows, nH, numSplits, 256]  o / l, F16
    float* __restrict__ partMS,           // [rows, nH, numSplits, 2]  (m, l), F32
    int row0, int nH, int nKV, int bs, int budgetBlocks, int numSplits, int chunkMax, float scale)
{
    float* sm = q4e_smem();
    float* scoreS = sm;                                   // [chunkMax][8]
    int* keyPos = (int*)(sm + (size_t)chunkMax * 8);      // [chunkMax]
    float* red = sm + (size_t)chunkMax * 9;               // [3][256]
    float* ml = red + 3 * Q4E_GQA_HD;                     // m[8], l[8]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = blockIdx.y, tok = row0 + r, kvh = blockIdx.x % nKV, split = blockIdx.x / nKV;
    const int G = nH / nKV, hq0 = kvh * G;
    const int pos = positions[tok];
    const int nb = (pos + 1) / bs;
    const bool dense = nb <= budgetBlocks;
    const int n = dense ? pos + 1 : budgetBlocks * bs + (pos + 1 - nb * bs);
    const int splitLen = (n + numSplits - 1) / numSplits;
    const int cs = min(split * splitLen, n), ce = min(cs + splitLen, n), len = ce - cs;
    const size_t kvElems = (size_t)nKV * Q4E_GQA_HD;

    for (int i = tid; i < len; i += Q4E_GQA_THREADS)
    {
        const int gi = cs + i;
        keyPos[i] = dense ? gi : (gi < budgetBlocks * bs ? sel[(size_t)r * budgetBlocks + gi / bs] * bs + (gi % bs) : nb * bs + (gi - budgetBlocks * bs));
    }
    // This lane's 8 columns of every query head in the group (heads >= G read as zero: their scores are never used).
    float qr[8][8];
#pragma unroll
    for (int g = 0; g < 8; g++)
    {
        if (g < G)
        {
            const float4* qp = (const float4*)(q + ((size_t)tok * nH + hq0 + g) * Q4E_GQA_HD + lane * 8);
            const float4 a = qp[0], b = qp[1];
            qr[g][0] = a.x; qr[g][1] = a.y; qr[g][2] = a.z; qr[g][3] = a.w; qr[g][4] = b.x; qr[g][5] = b.y; qr[g][6] = b.z; qr[g][7] = b.w;
        }
        else
        {
#pragma unroll
            for (int c = 0; c < 8; c++) qr[g][c] = 0.0f;
        }
    }
    __syncthreads();

    // 1. scores (2 keys in flight per warp)
    for (int i0 = warp; i0 < len; i0 += 16)
    {
        uint4 kr[2];
#pragma unroll
        for (int u = 0; u < 2; u++)
        {
            const int i = i0 + 8 * u;
            kr[u] = i < len ? *(const uint4*)(kc + (size_t)keyPos[i] * kvElems + (size_t)kvh * Q4E_GQA_HD + lane * 8) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int u = 0; u < 2; u++)
        {
            const int i = i0 + 8 * u;
            if (i < len)   // warp-uniform
            {
                float kf[8];
                const __half2* kh = (const __half2*)&kr[u];
#pragma unroll
                for (int c = 0; c < 4; c++) { const float2 f = __half22float2(kh[c]); kf[2 * c] = f.x; kf[2 * c + 1] = f.y; }
                float part[8];
#pragma unroll
                for (int g = 0; g < 8; g++)
                {
                    float a = 0.0f;
#pragma unroll
                    for (int c = 0; c < 8; c++) a += qr[g][c] * kf[c];
                    part[g] = a;
                }
                // reduce-scatter: halve the head set at xor 16, 8, 4, then add across the remaining xor 2, 1
#pragma unroll
                for (int j = 0; j < 4; j++)
                {
                    const bool hi = (lane & 16) != 0;
                    const float send = hi ? part[j] : part[j + 4], keep = hi ? part[j + 4] : part[j];
                    part[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
                }
#pragma unroll
                for (int j = 0; j < 2; j++)
                {
                    const bool hi = (lane & 8) != 0;
                    const float send = hi ? part[j] : part[j + 2], keep = hi ? part[j + 2] : part[j];
                    part[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
                }
                {
                    const bool hi = (lane & 4) != 0;
                    const float send = hi ? part[0] : part[1], keep = hi ? part[1] : part[0];
                    part[0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
                }
                part[0] += __shfl_xor_sync(0xffffffffu, part[0], 2);
                part[0] += __shfl_xor_sync(0xffffffffu, part[0], 1);
                if ((lane & 3) == 0) scoreS[(size_t)i * 8 + (lane >> 2)] = part[0] * scale;
            }
        }
    }
    __syncthreads();

    // 2. softmax of this split's keys, one warp per query head
    if (warp < G)
    {
        float m = Q4E_NEG_INF;
        for (int i = lane; i < len; i += 32) m = fmaxf(m, scoreS[(size_t)i * 8 + warp]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float s = 0.0f;
        for (int i = lane; i < len; i += 32) { const float e = expf(scoreS[(size_t)i * 8 + warp] - m); scoreS[(size_t)i * 8 + warp] = e; s += e; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) { ml[warp] = m; ml[8 + warp] = s; }
    }
    __syncthreads();

    // 3. P . V
    const int c4 = tid & 63, slot = tid >> 6;
    float acc[8][4];
#pragma unroll
    for (int g = 0; g < 8; g++) { acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f; }
    for (int i0 = slot; i0 < len; i0 += 16)
    {
        uint2 vr[4];
#pragma unroll
        for (int u = 0; u < 4; u++)
        {
            const int i = i0 + 4 * u;
            vr[u] = i < len ? *(const uint2*)(vc + (size_t)keyPos[i] * kvElems + (size_t)kvh * Q4E_GQA_HD + c4 * 4) : make_uint2(0, 0);
        }
#pragma unroll
        for (int u = 0; u < 4; u++)
        {
            const int i = i0 + 4 * u;
            if (i < len)
            {
                const __half2* vh = (const __half2*)&vr[u];
                const float2 v01 = __half22float2(vh[0]), v23 = __half22float2(vh[1]);
                const float4 p0 = *(const float4*)(scoreS + (size_t)i * 8), p1 = *(const float4*)(scoreS + (size_t)i * 8 + 4);
                const float p[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
#pragma unroll
                for (int g = 0; g < 8; g++)
                {
                    acc[g][0] += p[g] * v01.x; acc[g][1] += p[g] * v01.y; acc[g][2] += p[g] * v23.x; acc[g][3] += p[g] * v23.y;
                }
            }
        }
    }

    // 4. sum the 4 key slots per head through shared memory and store the split's partial
#pragma unroll
    for (int g = 0; g < 8; g++)
    {
        if (g < G)   // block-uniform
        {
            __syncthreads();
            if (slot > 0) *(float4*)(red + (size_t)(slot - 1) * Q4E_GQA_HD + c4 * 4) = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
            __syncthreads();
            if (slot == 0)
            {
                const float4 a = *(const float4*)(red + c4 * 4), b = *(const float4*)(red + Q4E_GQA_HD + c4 * 4), c = *(const float4*)(red + 2 * Q4E_GQA_HD + c4 * 4);
                const size_t row = ((size_t)r * nH + hq0 + g) * numSplits + split;
                const float l = ml[8 + g], il = l > 0.0f ? 1.0f / l : 0.0f;   // an empty split (l == 0) stores zeros
                uint2 packed;
                *(__half2*)&packed.x = __floats2half2_rn((acc[g][0] + a.x + b.x + c.x) * il, (acc[g][1] + a.y + b.y + c.y) * il);
                *(__half2*)&packed.y = __floats2half2_rn((acc[g][2] + a.z + b.z + c.z) * il, (acc[g][3] + a.w + b.w + c.w) * il);
                *(uint2*)(partO + row * Q4E_GQA_HD + c4 * 4) = packed;
            }
        }
    }
    if (tid < G)
    {
        const size_t row = ((size_t)r * nH + hq0 + tid) * numSplits + split;
        partMS[row * 2] = len > 0 ? ml[tid] : Q4E_NEG_INF;
        partMS[row * 2 + 1] = len > 0 ? ml[8 + tid] : 0.0f;
    }
}

// Merge of the numSplits partial online-softmax states of every (row, head) into the normalised output row out[tok, h, :] (<= 64 splits).
extern "C" __global__ void __launch_bounds__(256) q4e_qsa_merge(
    const __half* __restrict__ partO, const float* __restrict__ partMS, float* __restrict__ out, int row0, int nH, int d, int numSplits)
{
    __shared__ float w[64];
    __shared__ float invL;
    const int h = blockIdx.x, r = blockIdx.y, tok = row0 + r, tid = threadIdx.x;
    const size_t base = ((size_t)r * nH + h) * numSplits;
    if (tid < numSplits)
    {
        float M = Q4E_NEG_INF;
        for (int s = 0; s < numSplits; s++) M = fmaxf(M, partMS[(base + s) * 2]);
        const float ms = partMS[(base + tid) * 2];
        w[tid] = ms > Q4E_NEG_INF * 0.5f ? expf(ms - M) * partMS[(base + tid) * 2 + 1] : 0.0f;   // exp(m_s - M) * l_s
    }
    __syncthreads();
    if (tid == 0)
    {
        float L = 0.0f;
        for (int s = 0; s < numSplits; s++) L += w[s];
        invL = L > 1e-20f ? 1.0f / L : 0.0f;
    }
    __syncthreads();
    const float il = invL;
    for (int c = tid; c < d; c += blockDim.x)
    {
        float a = 0.0f;
        for (int s = 0; s < numSplits; s++) a += w[s] * __half2float(partO[(base + s) * d + c]);
        out[((size_t)tok * nH + h) * d + c] = a * il;
    }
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

// ───────────────────────────── TurboQuant K/V in place (#2299, CUDA track) ─────────────────────────────
// The QSA K/V cache of a TurboQuant run holds, per (position, kv head) head vector, `bits`-bit Lloyd-Max codes packed LSB-first at a stride of cuv 32-bit words
// ([position, kvHead, cuv] words; a trailing zero guard word per layer) and one F16 norm ([position, kvHead]). The attention here reads those codes in code space
// (CLAUDE.md rule 2: nothing is expanded into a wider copy): the caller has rotated q into K code space (tq_rotate_q_f32, K signs) and rotates the returned
// code-space output back with the V signs (tq_rotate_o_f32) BEFORE the sigmoid gate.
//   score_j = n_k[j] * scale * sum_c q~_c * centroid[code_k[j][c]]        (the K norm scales the finished dot)
//   a~     = sum_j (p_j * n_v[j]) * centroid[code_v[j][c]] / sum_j p_j     (the V norm folds into the weight AFTER the softmax sum took the raw weight)
// This is the scalar twin: one (row, head) per block, 128 threads, F32 softmax; the speed twins (grouped gather) are a later step.
// mutant (test seam, 0 in production): 1 = K norm dropped, 2 = V norm folded into the softmax sum as well, 3 = KV head h % nKV instead of h / G,
// 4 = code bit offset off by one, 5 = key position i instead of the selected block's position (sparse rows).
__device__ __forceinline__ unsigned q4e_tq_code(const unsigned* __restrict__ w, int c, int bits, int mutant)
{
    const unsigned p = (unsigned)c * (unsigned)bits + (mutant == 4 ? 1u : 0u);
    const unsigned wi = p >> 5, bo = p & 31u;
    unsigned v = w[wi] >> bo;
    if (bo + (unsigned)bits > 32u) v |= w[wi + 1] << (32u - bo);
    return v & ((1u << bits) - 1u);
}

// keyList (host-decided, 1 in production): the key positions are resolved ONCE into shared memory ([maxKeys] ints after qs) instead of being re-derived (a sel read, a
// divide and a modulo) for every (key, channel) pair of the value loop; 0 keeps the recompute when the list would push the block past the 48 KiB window.
// The V norm is applied once per key when the softmax weight is finished (scores[i] = e * vNorm, AFTER the sum took the raw e), not re-read per (key, channel).
extern "C" __global__ void __launch_bounds__(128) q4e_qsa_attention_tq(
    const float* __restrict__ q,            // [T, nH, d] F32, ALREADY rotated into K code space
    const unsigned* __restrict__ kCodes,    // [maxLen, nKV, cuv]
    const unsigned* __restrict__ vCodes,
    const __half* __restrict__ kNorm,       // [maxLen, nKV]
    const __half* __restrict__ vNorm,
    const float* __restrict__ centroids,    // [1 << bits], scaled by 1/sqrt(d)
    const int* __restrict__ sel,            // [rows, budgetBlocks]
    const int* __restrict__ positions,
    float* __restrict__ out,                // [T, nH, d] code-space (V rotation still pending)
    int row0, int nH, int nKV, int d, int bs, int budgetBlocks, float scale, int bits, int cuv, int mutant, int keyList)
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
    int* keys = (int*)(sm + maxKeys + d);
    __shared__ float red[32];
    const int kvh = mutant == 3 ? (h % nKV) : h / (nH / nKV);
    for (int c = threadIdx.x; c < d; c += blockDim.x) qs[c] = q[((size_t)tok * nH + h) * d + c];
    for (int i = threadIdx.x; i < n && keyList; i += blockDim.x)
        keys[i] = (dense || mutant == 5) ? i : (i < budgetBlocks * bs ? sel[(size_t)r * budgetBlocks + i / bs] * bs + (i % bs) : nb * bs + (i - budgetBlocks * bs));
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float localMax = -3.0e38f;
    for (int i = warp; i < n; i += 4)
    {
        const int key = keyList ? keys[i] : ((dense || mutant == 5) ? i : (i < budgetBlocks * bs ? sel[(size_t)r * budgetBlocks + i / bs] * bs + (i % bs) : nb * bs + (i - budgetBlocks * bs)));
        const size_t hv = (size_t)key * nKV + kvh;
        const unsigned* w = kCodes + hv * (size_t)cuv;
        float dot = 0.0f;
        for (int c = lane; c < d; c += 32) dot += qs[c] * __ldg(&centroids[q4e_tq_code(w, c, bits, mutant)]);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        dot *= (mutant == 1 ? 1.0f : __half2float(kNorm[hv])) * scale;
        if (lane == 0) scores[i] = dot;
        localMax = fmaxf(localMax, dot);
    }
    const float mx = q4e_block_max(localMax, red);
    float localSum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        const int key = keyList ? keys[i] : ((dense || mutant == 5) ? i : (i < budgetBlocks * bs ? sel[(size_t)r * budgetBlocks + i / bs] * bs + (i % bs) : nb * bs + (i - budgetBlocks * bs)));
        const float e = expf(scores[i] - mx);
        const float vn = __half2float(vNorm[(size_t)key * nKV + kvh]);
        localSum += mutant == 2 ? e * vn : e;   // the softmax denominator takes the RAW weight
        scores[i] = e * vn;                      // the value weight carries the V norm
    }
    const float sum = q4e_block_sum(localSum, red);
    __syncthreads();
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        float acc = 0.0f;
        for (int i = 0; i < n; i++)
        {
            const int key = keyList ? keys[i] : ((dense || mutant == 5) ? i : (i < budgetBlocks * bs ? sel[(size_t)r * budgetBlocks + i / bs] * bs + (i % bs) : nb * bs + (i - budgetBlocks * bs)));
            acc += scores[i] * __ldg(&centroids[q4e_tq_code(vCodes + ((size_t)key * nKV + kvh) * (size_t)cuv, c, bits, mutant)]);
        }
        out[((size_t)tok * nH + h) * d + c] = acc / sum;
    }
}

// ───────────── GQA-grouped TurboQuant QSA gather (#2299 S1; CUDA twin of the Vulkan qsa_attention_gqa_kvtq) ─────────────
// q4e_qsa_attention_tq runs one block per (row, query head), so each K and V head vector is unpacked G = 8 times. This kernel runs one block per (row, KV head) and
// decodes every listed K vector ONCE and dots it against all G query heads of the group, then decodes every V vector once and weights it by the G softmax rows. Codes
// are read in place (registers / shared centroids): nothing is expanded, and there are no stored partials.
//   * Every accumulation is F32 in registers / shared memory. The softmax is ONLINE over tiles of Q4E_GTQ_TILE keys (F32 running max m and sum l per head, the G output
//     accumulators rescaled by exp(m_old - m_new) per tile), because 8 heads x 2,111 scores (67 KB) do not fit the 48 KiB window. The summation order therefore differs
//     from the scalar twin (not bit-identical); the result is written straight to the F32 output (no split, no merge, no F16 partials).
//   * scores: a warp owns a key, lane l owns columns [l * CPL, (l + 1) * CPL), CPL = D / 32, whose BITS-bit codes are BPL = CPL * BITS contiguous bits (8, 16, 32 or 64)
//     that never straddle a word for BITS 4 / 8; the G partial dots leave through the reduce-scatter of q4e_qsa_attention_gqa (9 shuffles for 8 heads).
//   * P . V : thread t owns 4 columns of a key slot; the V norm is applied ONCE per key when the softmax weight is finished (weight = e * vNorm AFTER the sum took the raw e).
//   * slices: a channel-slice grid dimension. Each slice block re-derives the scores (K decoded `slices` times) and writes only its D / slices output channels: no
//     reduction. slices == 1 is the "one decode per KV head" design; more slices widen a 2-block decode grid on a many-SM device.
// Host gate: BITS 4 / 8, D 64 / 256, G 2..8. Dyn smem (floats): cen [1 << BITS] | scoreS [TILE][8] | red [1024] | m, l, alpha [24] | keyPos [maxKeys] (int).
// Test seam (templated, entries below; the production entries instantiate MUT = 0): 1 = every query head of a group reads query head 0 of it, 2 = query head g * nKV + kvh
// (h % nKV grouping), 3 = V norm folded into the softmax sum, 4 = the key list of the neighbouring row (r ^ 1), 5 = K norm dropped.
#define Q4E_GTQ_THREADS 256
#define Q4E_GTQ_TILE 64
#define Q4E_GTQ_RED 1024

template <int BITS, int D, int MUT>
__device__ __forceinline__ void q4e_qsa_gqa_tq_impl(
    const float* __restrict__ q, const unsigned* __restrict__ kCodes, const unsigned* __restrict__ vCodes, const __half* __restrict__ kNorm, const __half* __restrict__ vNorm,
    const float* __restrict__ centroids, const int* __restrict__ sel, const int* __restrict__ positions, float* __restrict__ out,
    int row0, int nH, int nKV, int bs, int budgetBlocks, float scale, int cuv, int slices)
{
    constexpr int CPL = D / 32, BPL = CPL * BITS, MASK = (1 << BITS) - 1, LEVELS = 1 << BITS;
    static_assert(BITS == 4 || BITS == 8, "grouped TQ gather serves 4 / 8-bit codes");
    float* sm = q4e_smem();
    float* cen = sm;
    float* scoreS = cen + LEVELS;
    float* red = scoreS + Q4E_GTQ_TILE * 8;
    float* ml = red + Q4E_GTQ_RED;
    int* keyPos = (int*)(ml + 24);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kvh = blockIdx.x, r = blockIdx.y, slice = blockIdx.z, tok = row0 + r;
    const int G = nH / nKV, hq0 = kvh * G;
    const int pos = positions[tok];
    const int nb = (pos + 1) / bs;
    const bool dense = nb <= budgetBlocks;
    const int n = dense ? pos + 1 : budgetBlocks * bs + (pos + 1 - nb * bs);
    const int selRow = MUT == 4 ? min(r ^ 1, (int)gridDim.y - 1) : r;

    for (int i = tid; i < LEVELS; i += Q4E_GTQ_THREADS) cen[i] = centroids[i];
    if (tid < 8) { ml[tid] = Q4E_NEG_INF; ml[8 + tid] = 0.0f; ml[16 + tid] = 1.0f; }
    for (int i = tid; i < n; i += Q4E_GTQ_THREADS)
        keyPos[i] = dense ? i : (i < budgetBlocks * bs ? sel[(size_t)selRow * budgetBlocks + i / bs] * bs + (i % bs) : nb * bs + (i - budgetBlocks * bs));

    float qr[8][CPL];
#pragma unroll
    for (int g = 0; g < 8; g++)
    {
#pragma unroll
        for (int c = 0; c < CPL; c++) qr[g][c] = 0.0f;
        if (g < G)
        {
            const int hq = MUT == 1 ? hq0 : (MUT == 2 ? g * nKV + kvh : hq0 + g);
            const float* qp = q + ((size_t)tok * nH + hq) * D + lane * CPL;
#pragma unroll
            for (int c = 0; c < CPL; c++) qr[g][c] = qp[c];
        }
    }
    __syncthreads();

    const int dS = D / slices, tpr = dS / 4, slots = Q4E_GTQ_THREADS / tpr;
    const int c4 = tid % tpr, slot = tid / tpr, col = slice * dS + c4 * 4;
    float acc[8][4];
#pragma unroll
    for (int g = 0; g < 8; g++) { acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f; }

    for (int t0 = 0; t0 < n; t0 += Q4E_GTQ_TILE)
    {
        const int tl = min(Q4E_GTQ_TILE, n - t0);
        // 1. scores of this tile (2 keys in flight per warp)
        for (int i0 = warp; i0 < tl; i0 += 16)
        {
            unsigned cw[2][2];
            float kn[2];
#pragma unroll
            for (int u = 0; u < 2; u++)
            {
                const int i = i0 + 8 * u;
                cw[u][0] = 0; cw[u][1] = 0; kn[u] = 0.0f;
                if (i < tl)
                {
                    const size_t hv = (size_t)keyPos[t0 + i] * nKV + kvh;
                    const unsigned* kw = kCodes + hv * (size_t)cuv;
                    if constexpr (BPL <= 32) cw[u][0] = kw[(lane * BPL) >> 5] >> ((lane * BPL) & 31);
                    else { cw[u][0] = kw[lane * 2]; cw[u][1] = kw[lane * 2 + 1]; }
                    kn[u] = MUT == 5 ? 1.0f : __half2float(kNorm[hv]);
                }
            }
#pragma unroll
            for (int u = 0; u < 2; u++)
            {
                const int i = i0 + 8 * u;
                if (i < tl)   // warp-uniform
                {
                    float kf[CPL];
#pragma unroll
                    for (int c = 0; c < CPL; c++)
                    {
                        const unsigned code = (BPL <= 32 ? (cw[u][0] >> (c * BITS)) : (c * BITS < 32 ? (cw[u][0] >> (c * BITS)) : (cw[u][1] >> (c * BITS - 32)))) & MASK;
                        kf[c] = cen[code];
                    }
                    float part[8];
#pragma unroll
                    for (int g = 0; g < 8; g++)
                    {
                        float a = 0.0f;
#pragma unroll
                        for (int c = 0; c < CPL; c++) a += qr[g][c] * kf[c];
                        part[g] = a;
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++)
                    {
                        const bool hi = (lane & 16) != 0;
                        const float send = hi ? part[j] : part[j + 4], keep = hi ? part[j + 4] : part[j];
                        part[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
                    }
#pragma unroll
                    for (int j = 0; j < 2; j++)
                    {
                        const bool hi = (lane & 8) != 0;
                        const float send = hi ? part[j] : part[j + 2], keep = hi ? part[j + 2] : part[j];
                        part[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
                    }
                    {
                        const bool hi = (lane & 4) != 0;
                        const float send = hi ? part[0] : part[1], keep = hi ? part[1] : part[0];
                        part[0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
                    }
                    part[0] += __shfl_xor_sync(0xffffffffu, part[0], 2);
                    part[0] += __shfl_xor_sync(0xffffffffu, part[0], 1);
                    if ((lane & 3) == 0) scoreS[i * 8 + (lane >> 2)] = part[0] * (kn[u] * scale);
                }
            }
        }
        __syncthreads();

        // 2. online softmax update of this tile, one warp per query head; scoreS becomes the V weight e * vNorm (the running sum l takes the raw e)
        if (warp < G)
        {
            const float mOld = ml[warp], lOld = ml[8 + warp];
            float tm = Q4E_NEG_INF;
            for (int i = lane; i < tl; i += 32) tm = fmaxf(tm, scoreS[i * 8 + warp]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            const float mNew = fmaxf(mOld, tm), alpha = expf(mOld - mNew);
            float s = 0.0f;
            for (int i = lane; i < tl; i += 32)
            {
                const float e = expf(scoreS[i * 8 + warp] - mNew);
                const float vn = __half2float(vNorm[(size_t)keyPos[t0 + i] * nKV + kvh]);
                s += MUT == 3 ? e * vn : e;
                scoreS[i * 8 + warp] = e * vn;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) { ml[warp] = mNew; ml[8 + warp] = lOld * alpha + s; ml[16 + warp] = alpha; }
        }
        __syncthreads();

        // 3. rescale the accumulators, then P . V over this tile
#pragma unroll
        for (int g = 0; g < 8; g++)
        {
            const float a = ml[16 + g];
            acc[g][0] *= a; acc[g][1] *= a; acc[g][2] *= a; acc[g][3] *= a;
        }
        for (int i0 = slot; i0 < tl; i0 += slots * 4)
        {
            unsigned vw[4];
#pragma unroll
            for (int u = 0; u < 4; u++)
            {
                const int i = i0 + slots * u;
                vw[u] = 0;
                if (i < tl) vw[u] = vCodes[((size_t)keyPos[t0 + i] * nKV + kvh) * (size_t)cuv + ((col * BITS) >> 5)] >> ((col * BITS) & 31);
            }
#pragma unroll
            for (int u = 0; u < 4; u++)
            {
                const int i = i0 + slots * u;
                if (i < tl)
                {
                    const float v0 = cen[vw[u] & MASK], v1 = cen[(vw[u] >> BITS) & MASK], v2 = cen[(vw[u] >> (2 * BITS)) & MASK], v3 = cen[(vw[u] >> (3 * BITS)) & MASK];
                    const float4 p0 = *(const float4*)(scoreS + i * 8), p1 = *(const float4*)(scoreS + i * 8 + 4);
                    const float p[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
#pragma unroll
                    for (int g = 0; g < 8; g++)
                    {
                        acc[g][0] += p[g] * v0; acc[g][1] += p[g] * v1; acc[g][2] += p[g] * v2; acc[g][3] += p[g] * v3;
                    }
                }
            }
        }
        __syncthreads();   // scoreS / ml are rewritten by the next tile
    }

    // 4. sum the key slots per head through shared memory and store this slice's channels of each head
#pragma unroll
    for (int g = 0; g < 8; g++)
    {
        if (g < G)   // block-uniform
        {
            __syncthreads();
            if (slot > 0) *(float4*)(red + (size_t)(slot - 1) * dS + c4 * 4) = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
            __syncthreads();
            if (slot == 0)
            {
                float4 t = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
                for (int s = 0; s < slots - 1; s++)
                {
                    const float4 a = *(const float4*)(red + (size_t)s * dS + c4 * 4);
                    t.x += a.x; t.y += a.y; t.z += a.z; t.w += a.w;
                }
                const float il = ml[8 + g];   // divide, as the scalar twin does (acc / sum)
                const int hq = MUT == 2 ? g * nKV + kvh : hq0 + g;
                *(float4*)(out + ((size_t)tok * nH + hq) * D + col) = make_float4(t.x / il, t.y / il, t.z / il, t.w / il);
            }
        }
    }
}

#define Q4E_GTQ_ARGS const float* __restrict__ q, const unsigned* __restrict__ kCodes, const unsigned* __restrict__ vCodes, const __half* __restrict__ kNorm, const __half* __restrict__ vNorm, \
    const float* __restrict__ centroids, const int* __restrict__ sel, const int* __restrict__ positions, float* __restrict__ out, \
    int row0, int nH, int nKV, int bs, int budgetBlocks, float scale, int cuv, int slices
#define Q4E_GTQ_ENTRY(NAME, BITS, D, MUT) \
extern "C" __global__ void __launch_bounds__(Q4E_GTQ_THREADS) NAME(Q4E_GTQ_ARGS) { q4e_qsa_gqa_tq_impl<BITS, D, MUT>(q, kCodes, vCodes, kNorm, vNorm, centroids, sel, positions, out, row0, nH, nKV, bs, budgetBlocks, scale, cuv, slices); }

// Production entries (the host picks by bits and head_dim).
Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq4_d64, 4, 64, 0)
Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq4_d256, 4, 256, 0)
Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq8_d64, 8, 64, 0)
Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq8_d256, 8, 256, 0)
// Test-only mutant entries (never launched by the host): tq4 at hd 64 and tq8 at hd 256 cover both bit widths and both lane mappings.
#define Q4E_GTQ_MUTANTS(BITS, D) \
    Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq##BITS##_d##D##_mut1, BITS, D, 1) Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq##BITS##_d##D##_mut2, BITS, D, 2) \
    Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq##BITS##_d##D##_mut3, BITS, D, 3) Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq##BITS##_d##D##_mut4, BITS, D, 4) \
    Q4E_GTQ_ENTRY(q4e_qsa_attention_gqa_tq##BITS##_d##D##_mut5, BITS, D, 5)
Q4E_GTQ_MUTANTS(4, 64)
Q4E_GTQ_MUTANTS(8, 256)

// MTP head twin (#2299): dense over the head's own code cells for the trailing `window` cells up to each row's cell position (see q4e_dense_window_attention).
extern "C" __global__ void __launch_bounds__(128) q4e_dense_window_attention_tq(
    const float* __restrict__ q, const unsigned* __restrict__ kCodes, const unsigned* __restrict__ vCodes,
    const __half* __restrict__ kNorm, const __half* __restrict__ vNorm, const float* __restrict__ centroids,
    const int* __restrict__ positions, float* __restrict__ out,
    int row0, int nH, int nKV, int d, int window, float scale, int bits, int cuv, int mutant)
{
    float* sm = q4e_smem();
    const int tok = row0 + blockIdx.x, h = blockIdx.y;
    const int pos = positions[tok];
    const int n = (pos + 1 < window) ? pos + 1 : window;
    const int start = pos + 1 - n;
    float* scores = sm;
    float* qs = sm + window;
    __shared__ float red[32];
    const int kvh = mutant == 3 ? (h % nKV) : h / (nH / nKV);
    for (int c = threadIdx.x; c < d; c += blockDim.x) qs[c] = q[((size_t)tok * nH + h) * d + c];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float localMax = -3.0e38f;
    for (int i = warp; i < n; i += 4)
    {
        const size_t hv = (size_t)(start + i) * nKV + kvh;
        const unsigned* w = kCodes + hv * (size_t)cuv;
        float dot = 0.0f;
        for (int c = lane; c < d; c += 32) dot += qs[c] * __ldg(&centroids[q4e_tq_code(w, c, bits, mutant)]);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        dot *= (mutant == 1 ? 1.0f : __half2float(kNorm[hv])) * scale;
        if (lane == 0) scores[i] = dot;
        localMax = fmaxf(localMax, dot);
    }
    const float mx = q4e_block_max(localMax, red);
    float localSum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
    {
        const float e = expf(scores[i] - mx);
        localSum += mutant == 2 ? e * __half2float(vNorm[(size_t)(start + i) * nKV + kvh]) : e;
        scores[i] = e;
    }
    const float sum = q4e_block_sum(localSum, red);
    __syncthreads();
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        float acc = 0.0f;
        for (int i = 0; i < n; i++)
        {
            const size_t hv = (size_t)(start + i) * nKV + kvh;
            acc += (scores[i] * __half2float(vNorm[hv])) * __ldg(&centroids[q4e_tq_code(vCodes + hv * (size_t)cuv, c, bits, mutant)]);
        }
        out[((size_t)tok * nH + h) * d + c] = acc / sum;
    }
}

// ───────────────────────────── n-gram (PLE) branch on the device (#2239) ─────────────────────────────
// CPU references: Qwen4ExpPle.BuildRowIndices / PleRowCodec.Decode, Qwen4ExpPleBranch.ApplyProjectedBf16. The residual stays BF16 (widen, add in F32 registers,
// round once); the gathered embedding and the key / value projections are F16 (the GEMMs read and write them directly), the dilated-conv input and its history F32 (James sign-off 2026-12-07, an exception to precision rule 1: +16 KB per row, restores LoRA cross-device parity to host level).

// llama.cpp-style "host get_rows before the graph": the host hashed the ids and copied only the needed table rows, still PACKED, to the device (`rows`, rowBytes each, row
// t * numHeads + h at that index * rowBytes). One block per row: decode it into emb (F16). kind: 0 F32, 1 F16, 2 BF16, 3 IQ4_NL.
__device__ __constant__ int q4e_kv_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

extern "C" __global__ void __launch_bounds__(128) q4e_ple_gather(const unsigned char* __restrict__ rows, __half* __restrict__ emb, int rowDim, int kind, long long rowBytes)
{
    const unsigned char* row = rows + (size_t)blockIdx.x * (size_t)rowBytes;
    for (int e = threadIdx.x; e < rowDim; e += blockDim.x)
    {
        float v;
        if (kind == 3)
        {
            const unsigned char* blk = row + (size_t)(e >> 5) * 18;
            const int i = e & 31;
            const float d = __half2float(*(const __half*)blk);
            const unsigned q = blk[2 + (i & 15)];
            v = d * (float)q4e_kv_iq4nl[i < 16 ? (q & 0xF) : (q >> 4)];
        }
        else if (kind == 1) v = __half2float(((const __half*)row)[e]);
        else if (kind == 2) v = __bfloat162float(((const __nv_bfloat16*)row)[e]);
        else v = ((const float*)row)[e];
        emb[(size_t)blockIdx.x * rowDim + e] = __float2half_rn(v);
    }
}

// Part A: one block per (stream, token). key / value F16 projections, residual RT. gate F32 [T, hc], normed F32 [T, hc*hidden] (E23). gamma = [normKey | normQuery | normConv] F32.
template <typename RT>
__device__ void q4e_ple_a_impl(const __half* __restrict__ key, const RT* __restrict__ res, const __half* __restrict__ value, const float* __restrict__ gamma,
    float* __restrict__ normed, float* __restrict__ gateOut, int hc, int hidden, float eps)
{
    __shared__ float red[32];
    const int s = blockIdx.x, t = blockIdx.y;
    const size_t row = (size_t)hc * hidden, off = (size_t)t * row + (size_t)s * hidden, go = (size_t)s * hidden;
    float sk = 0.0f, sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) { const float k = __half2float(key[off + i]), q = Q4eCvt<RT>::ld(res, off + i); sk += k * k; sq += q * q; }
    const float rk = 1.0f / sqrtf(q4e_block_sum(sk, red) / (float)hidden + eps);
    const float rq = 1.0f / sqrtf(q4e_block_sum(sq, red) / (float)hidden + eps);
    float dp = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        dp += (__half2float(key[off + i]) * rk * gamma[go + i]) * (Q4eCvt<RT>::ld(res, off + i) * rq * gamma[row + go + i]);
    const float g = q4e_block_sum(dp, red) / sqrtf((float)hidden);
    const float m = sqrtf(fmaxf(fabsf(g), 1e-6f));
    const float sg = g > 0.0f ? m : (g < 0.0f ? -m : 0.0f);
    const float gate = 1.0f / (1.0f + expf(-sg));
    if (threadIdx.x == 0) gateOut[(size_t)t * hc + s] = gate;
    float sgq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) { const float gv = gate * __half2float(value[(size_t)t * hidden + i]); sgq += gv * gv; }
    const float rg = 1.0f / sqrtf(q4e_block_sum(sgq, red) / (float)hidden + eps);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        normed[off + i] = gate * __half2float(value[(size_t)t * hidden + i]) * rg * gamma[2 * row + go + i];
}

// Part B: dilated depthwise causal conv + SiLU over [hist ; normed], then res = rn((res + gate * value) + silu(conv)). One thread per (channel, token).
template <typename RT>
__device__ void q4e_ple_b_impl(RT* __restrict__ res, const __half* __restrict__ value, const float* __restrict__ gate, const float* __restrict__ normed,
    const float* __restrict__ hist, const float* __restrict__ tap, int hc, int hidden, int kernelSize, int dilation, int histRows)
{
    const size_t row = (size_t)hc * hidden;
    const int t = blockIdx.y;
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= row) return;
    float acc = 0.0f;
    for (int k = 0; k < kernelSize; ++k)
    {
        const int src = t + k * dilation;
        const float x = src < histRows ? hist[(size_t)src * row + c] : normed[(size_t)(src - histRows) * row + c];
        const float w = tap[(size_t)k * row + c];
        acc = k == 0 ? x * w : fmaf(x, w, acc);
    }
    const float y = acc / (1.0f + expf(-acc));
    const int si = (int)(c / (size_t)hidden);
    const float gated = __half2float(value[(size_t)t * hidden + (c - (size_t)si * hidden)]) * gate[(size_t)t * hc + si];
    const size_t ro = (size_t)t * row + c;
    float r = Q4eCvt<RT>::ld(res, ro);
    r = r + gated;
    r = r + y;
    Q4eCvt<RT>::st(res, ro, r);
}

#define Q4E_PLE_KERNELS(SUF, RT) \
extern "C" __global__ void __launch_bounds__(256) q4e_ple_a_##SUF(const __half* key, const RT* res, const __half* value, const float* gamma, float* normed, float* gateOut, int hc, int hidden, float eps) { q4e_ple_a_impl<RT>(key, res, value, gamma, normed, gateOut, hc, hidden, eps); } \
extern "C" __global__ void __launch_bounds__(256) q4e_ple_b_##SUF(RT* res, const __half* value, const float* gate, const float* normed, const float* hist, const float* tap, int hc, int hidden, int kernelSize, int dilation, int histRows) { q4e_ple_b_impl<RT>(res, value, gate, normed, hist, tap, hc, hidden, kernelSize, dilation, histRows); }

Q4E_PLE_KERNELS(f32, float)
Q4E_PLE_KERNELS(bf16, __nv_bfloat16)

// dst[j] = [src ; normed] row (shift + j), j in [0, histRows): the conv-history advance (shift = rows of the chunk). src and dst are different buffers. grid = (ceil(row / 256), histRows).
extern "C" __global__ void __launch_bounds__(256) q4e_ple_hist(const float* __restrict__ src, const float* __restrict__ normed, float* __restrict__ dst, int row, int histRows, int shift)
{
    const int j = blockIdx.y;
    const size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (size_t)row) return;
    const int s = shift + j;
    dst[(size_t)j * row + c] = s < histRows ? src[(size_t)s * row + c] : normed[(size_t)(s - histRows) * row + c];
}
