// Thinking Machines Inkling 2 (inkling2_loop, Inkling-2-Mini) CUDA kernels (issue #2165, epic #2025).
//
// A close port of the Vulkan shaders native/vulkan/shaders/inkling2_*.glsl; CPU reference: Inkling2TransformerModel / Inkling2Ops (docs/INKLING2.md).
// Precision (CLAUDE.md "Precision & Expansion Rules"):
//   * Every stored activation is F16 (`half`); every kernel accumulates and reduces in F32 registers / shared memory and rounds once, on the store to global memory.
//   * KV history is F16; the short-conv state is BF16 (default) or F16 (opt-in), both raw 16-bit words. The logits are F32.
//   * Quantized weights are read IN PLACE: Q8_0 (34-byte blocks of 32) and NVFP4 (36-byte blocks of 64, UE4M3 scales) are decoded in registers inside the dot product;
//     BF16 weights (the loop controllers) likewise. Nothing is ever expanded to a wider stored copy.
//   * F32 appears only as the GGUF's own F32 weight vectors (norm gains, depth queries, clips, conv taps, router, expert scales), read in place, and as the logits.
// All pointer arithmetic that can exceed 2^31 elements uses size_t / int64_t (CUDA `long` is 32-bit on Windows).
//
// NOT compiled with --use_fast_math: SITU / controllers use tanhf and expf and the softmax needs the accurate forms.

#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>

#define I2_HD 128          // head dim (the kernels are written for 128)
#define I2_GROUP 3         // query heads per K/V head
#define I2_REL 16          // relative-position lanes
#define I2_MAXS 8          // depth-mix states (stored blocks + the current state)
#define I2_MAXQ 4          // depth-mix queries

// ───────────────────────────── helpers ─────────────────────────────

__device__ __forceinline__ float i2_h2f(half h) { return __half2float(h); }
__device__ __forceinline__ half i2_f2h(float f) { return __float2half_rn(f); }
__device__ __forceinline__ float i2_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
// tanh with a clamped argument, like the Vulkan tanhF: finite everywhere on the SITU / controller paths.
__device__ __forceinline__ float i2_tanh(float x) { return tanhf(fminf(fmaxf(x, -20.0f), 20.0f)); }

// bfloat16 bits <-> float (round to nearest even; NaN stays NaN).
__device__ __forceinline__ float i2_bf2f(unsigned short b) { return __uint_as_float(((unsigned int)b) << 16); }
__device__ __forceinline__ unsigned short i2_f2bf(float v)
{
    unsigned int b = __float_as_uint(v);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((b >> 16) | 0x40u);
    return (unsigned short)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}
// Short-conv state words: BF16, or IEEE half (RNE, overflow -> inf) when f16 != 0.
__device__ __forceinline__ float i2_st2f(unsigned short w, int f16) { return f16 ? __half2float(__ushort_as_half(w)) : i2_bf2f(w); }
__device__ __forceinline__ unsigned short i2_f2st(float v, int f16) { return f16 ? __half_as_ushort(__float2half_rn(v)) : i2_f2bf(v); }

__device__ __forceinline__ float i2_warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Block sum of one float per thread, for a block of `nthreads` (multiple of 32, at most 1024); every thread receives the total. Ends with a barrier so it can be called repeatedly.
__device__ __forceinline__ float i2_block_sum(float v, float* part /* [32] shared */, int nthreads)
{
    v = i2_warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < (nthreads >> 5); i++) t += part[i];
    __syncthreads();
    return t;
}

// ───────────────────────────── NVFP4 decode (a literal port of nvfp4.cu / ggml) ─────────────────────────────

__device__ __constant__ int8_t i2_kv_nvfp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

__device__ __forceinline__ float i2_ue4m3_half(uint32_t x)
{
    if (x == 0u || x == 0x7Fu) return 0.0f;
    int e = (int)((x >> 3) & 0xFu);
    float m = (float)(x & 7u);
    float raw = (e == 0) ? ldexpf(m, -9) : ldexpf(1.0f + m / 8.0f, e - 7);
    return raw * 0.5f;
}

// 8 halves of a 16-byte load -> floats.
__device__ __forceinline__ void i2_unpack8(const uint4& u, float* f)
{
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; i++) { float2 p = __half22float2(h[i]); f[2 * i] = p.x; f[2 * i + 1] = p.y; }
}

// ───────────────────────────── row dot products against in-place weights ─────────────────────────────
// One warp computes the PARTIAL dot product of one weight row with NC activation rows (the caller reduces over the warp). Activation rows are `x + n * xStride`
// (halves, 16-byte aligned: K % 8 == 0). Weight types: 0 = Q8_0, 1 = BF16, 2 = NVFP4.

#define I2_WT_Q8 0
#define I2_WT_BF16 1
#define I2_WT_NVFP4 2

template <int NC>
__device__ __forceinline__ void i2_rowdot_q8(const unsigned char* __restrict__ wrow, int K, const half* __restrict__ x, size_t xStride, int lane, float* acc)
{
    const int nb = K >> 5;
    const int bsub = lane >> 2, part = lane & 3;
    for (int b0 = 0; b0 < nb; b0 += 8)
    {
        const int b = b0 + bsub;
        if (b < nb)
        {
            const unsigned char* blk = wrow + (size_t)b * 34;
            const float d = __half2float(*reinterpret_cast<const half*>(blk));
            const unsigned short* q16 = reinterpret_cast<const unsigned short*>(blk + 2 + part * 8);
            float w[8];
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const unsigned short q = q16[i];
                w[2 * i] = (float)(int8_t)(q & 0xFFu);
                w[2 * i + 1] = (float)(int8_t)(q >> 8);
            }
#pragma unroll
            for (int n = 0; n < NC; n++)
            {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)n * xStride + (size_t)b * 32 + part * 8);
                float xf[8];
                i2_unpack8(xv, xf);
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++) s = fmaf(w[i], xf[i], s);
                acc[n] = fmaf(d, s, acc[n]);
            }
        }
    }
}

template <int NC>
__device__ __forceinline__ void i2_rowdot_bf16(const unsigned short* __restrict__ wrow, int K, const half* __restrict__ x, size_t xStride, int lane, float* acc)
{
    for (int k0 = lane * 8; k0 < K; k0 += 256)
    {
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + k0);
        const unsigned short* wp = reinterpret_cast<const unsigned short*>(&wv);
        float w[8];
#pragma unroll
        for (int i = 0; i < 8; i++) w[i] = i2_bf2f(wp[i]);
#pragma unroll
        for (int n = 0; n < NC; n++)
        {
            const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)n * xStride + k0);
            float xf[8];
            i2_unpack8(xv, xf);
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; i++) s = fmaf(w[i], xf[i], s);
            acc[n] += s;
        }
    }
}

// ue: 256-entry UE4M3 decode table in shared memory; kv: the 16 E2M1 code points (doubled) in shared memory.
template <int NC>
__device__ __forceinline__ void i2_rowdot_nvfp4(const unsigned char* __restrict__ wrow, int K, const half* __restrict__ x, size_t xStride, int lane,
                                                const float* ue, const float* kv, float* acc)
{
    const int nbk = K >> 6;
    const int bsub = lane >> 3, part = lane & 7;
    const int s = part >> 1, hh = part & 1;   // sub-block (16 elements) and which 8 of its 16
    for (int b0 = 0; b0 < nbk; b0 += 4)
    {
        const int b = b0 + bsub;
        if (b < nbk)
        {
            const uint32_t* blk = reinterpret_cast<const uint32_t*>(wrow + (size_t)b * 36);
            const float d = ue[(blk[0] >> (8 * s)) & 0xFFu];
            const uint32_t q0 = blk[1 + 2 * s], q1 = blk[2 + 2 * s];   // the sub-block's 8 nibble bytes
            float w[8];
#pragma unroll
            for (int j = 0; j < 8; j++)
            {
                const uint32_t by = ((j < 4 ? q0 : q1) >> (8 * (j & 3))) & 0xFFu;
                w[j] = kv[hh ? (by >> 4) : (by & 0xFu)];
            }
#pragma unroll
            for (int n = 0; n < NC; n++)
            {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)n * xStride + (size_t)b * 64 + s * 16 + hh * 8);
                float xf[8];
                i2_unpack8(xv, xf);
                float sm = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++) sm = fmaf(w[i], xf[i], sm);
                acc[n] = fmaf(d, sm, acc[n]);
            }
        }
    }
}

#define I2_NVFP4_LUT() \
    __shared__ float s_ue[256]; \
    __shared__ float s_kv[16]; \
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_ue[i] = i2_ue4m3_half((uint32_t)i); \
    if (threadIdx.x < 16) s_kv[threadIdx.x] = (float)i2_kv_nvfp4[threadIdx.x]; \
    __syncthreads();

// ───────────────────────────── embedding + norms ─────────────────────────────

// y[t] = rmsnorm(dequant(emb[ids[t]])) * gamma   (llama.cpp tok_norm). One 256-thread block per token. Q8_0 rows of H elements; H <= 4096.
extern "C" __global__ void __launch_bounds__(256) i2_embed(
    const unsigned char* __restrict__ emb, const int* __restrict__ ids, const float* __restrict__ gamma, half* __restrict__ y,
    const int H, const int vocab, const float eps)
{
    __shared__ float part[32];
    __shared__ float row[4096];
    const int t = blockIdx.x;
    int id = ids[t];
    id = id < 0 ? 0 : (id >= vocab ? vocab - 1 : id);
    const size_t rowBytes = (size_t)(H >> 5) * 34;
    const unsigned char* r = emb + (size_t)id * rowBytes;
    float ss = 0.0f;
    for (int k = threadIdx.x; k < H; k += 256)
    {
        const unsigned char* blk = r + (size_t)(k >> 5) * 34;
        const float v = __half2float(*reinterpret_cast<const half*>(blk)) * (float)(int8_t)blk[2 + (k & 31)];
        row[k] = v;
        ss = fmaf(v, v, ss);
    }
    ss = i2_block_sum(ss, part, 256);
    const float inv = 1.0f / sqrtf(ss / (float)H + eps);
    for (int k = threadIdx.x; k < H; k += 256) y[(size_t)t * H + k] = i2_f2h(row[k] * inv * gamma[k]);
}

// y = x / sqrt(mean(x^2) + eps) [* gamma]. One 256-thread block per row; x and y may alias.
extern "C" __global__ void __launch_bounds__(256) i2_rmsnorm(
    const half* __restrict__ x, const float* __restrict__ gamma, half* y, const int H, const float eps)
{
    __shared__ float part[32];
    const size_t base = (size_t)blockIdx.x * H;
    float ss = 0.0f;
    for (int k = threadIdx.x; k < H; k += 256) { const float v = i2_h2f(x[base + k]); ss = fmaf(v, v, ss); }
    ss = i2_block_sum(ss, part, 256);
    const float inv = 1.0f / sqrtf(ss / (float)H + eps);
    for (int k = threadIdx.x; k < H; k += 256)
    {
        float v = i2_h2f(x[base + k]) * inv;
        if (gamma) v *= gamma[k];
        y[base + k] = i2_f2h(v);
    }
}

// ───────────────────────────── dense GEMM / GEMV over in-place weights ─────────────────────────────
// y[t, m] = sum_k W[m, k] x[t, k]. One 256-thread block = 8 warps = 8 weight rows x NC tokens; grid (ceil(M / 8), tiles). The host passes a token count that is a multiple of NC
// (the remainder runs through the NC = 1 kernel with x / y offset to its first token), so no tile ever reads or writes past the activation rows. x [T, K] halves; y [T, M] halves or
// F32 (outF32: the final output rows).

template <int WT, int NC>
__device__ __forceinline__ void i2_gemm_body(const unsigned char* __restrict__ W, const half* __restrict__ x, void* __restrict__ y, const int M, const int K, const int outF32)
{
    __shared__ float s_ue[256];
    __shared__ float s_kv[16];
    if (WT == I2_WT_NVFP4)
    {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) s_ue[i] = i2_ue4m3_half((uint32_t)i);
        if (threadIdx.x < 16) s_kv[threadIdx.x] = (float)i2_kv_nvfp4[threadIdx.x];
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    const int t0 = blockIdx.y * NC;
    if (row >= M) return;
    float acc[NC];
#pragma unroll
    for (int n = 0; n < NC; n++) acc[n] = 0.0f;
    const half* xp = x + (size_t)t0 * K;
    if (WT == I2_WT_Q8)
        i2_rowdot_q8<NC>(W + (size_t)row * ((size_t)(K >> 5) * 34), K, xp, (size_t)K, lane, acc);
    else if (WT == I2_WT_BF16)
        i2_rowdot_bf16<NC>(reinterpret_cast<const unsigned short*>(W) + (size_t)row * K, K, xp, (size_t)K, lane, acc);
    else
        i2_rowdot_nvfp4<NC>(W + (size_t)row * ((size_t)(K >> 6) * 36), K, xp, (size_t)K, lane, s_ue, s_kv, acc);
#pragma unroll
    for (int n = 0; n < NC; n++) acc[n] = i2_warp_sum(acc[n]);
    if (lane == 0)
    {
#pragma unroll
        for (int n = 0; n < NC; n++)
        {
            const size_t at = (size_t)(t0 + n) * M + row;
            if (outF32) ((float*)y)[at] = acc[n];
            else ((half*)y)[at] = i2_f2h(acc[n]);
        }
    }
}

#define I2_GEMM_KERNEL(NAME, WT, NC) \
    extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned char* __restrict__ W, const half* __restrict__ x, void* __restrict__ y, \
                                                           const int M, const int K, const int outF32) \
    { i2_gemm_body<WT, NC>(W, x, y, M, K, outF32); }

I2_GEMM_KERNEL(i2_gemm_q8_0_n1, I2_WT_Q8, 1)
I2_GEMM_KERNEL(i2_gemm_q8_0_n8, I2_WT_Q8, 8)
I2_GEMM_KERNEL(i2_gemm_bf16_n1, I2_WT_BF16, 1)
I2_GEMM_KERNEL(i2_gemm_bf16_n8, I2_WT_BF16, 8)
I2_GEMM_KERNEL(i2_gemm_nvfp4_n1, I2_WT_NVFP4, 1)
I2_GEMM_KERNEL(i2_gemm_nvfp4_n8, I2_WT_NVFP4, 8)

// ───────────────────────────── depth mix ─────────────────────────────

struct I2Slots { int v[I2_MAXS]; };

// Depth ("attention-residual") mix of one token (Inkling2Ops.DepthMixToken): over the stored RMS-normalised block rows plus the RMS-normalised current state (gamma-free, eps),
//   w_q = softmax_i(state_i . query_q / sqrt(H)),  out[q, t, :] = sum_i w_q[i] state_i.
// Blocks live in one stack buffer [slot][T][H] (slotStride elements apart). queries: F32 (qBf16 = 0) or BF16 rows of H. One 256-thread block per token. Output [nq][T][H].
extern "C" __global__ void __launch_bounds__(256) i2_mix(
    const half* __restrict__ blocks, const half* __restrict__ cur, const void* __restrict__ query, half* __restrict__ out,
    const int H, const int T, const int nq, const int nb, const size_t slotStride, const float eps, const int qBf16, const I2Slots slots)
{
    __shared__ float part[I2_MAXS * I2_MAXQ][8];
    __shared__ float dots[I2_MAXS * I2_MAXQ];
    __shared__ float wt[I2_MAXQ][I2_MAXS];
    __shared__ float rs[32];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ns = nb + 1;
    const half* cb = cur + (size_t)t * H;

    float ss = 0.0f;
    for (int k = tid; k < H; k += 256) { const float v = i2_h2f(cb[k]); ss = fmaf(v, v, ss); }
    ss = i2_block_sum(ss, rs, 256);
    const float inv = 1.0f / sqrtf(ss / (float)H + eps);

    float acc[I2_MAXS * I2_MAXQ];
#pragma unroll
    for (int i = 0; i < I2_MAXS * I2_MAXQ; i++) acc[i] = 0.0f;
    for (int k = tid; k < H; k += 256)
    {
        float qv[I2_MAXQ];
#pragma unroll
        for (int q = 0; q < I2_MAXQ; q++)
            qv[q] = q < nq ? (qBf16 ? i2_bf2f(((const unsigned short*)query)[(size_t)q * H + k]) : ((const float*)query)[(size_t)q * H + k]) : 0.0f;
#pragma unroll
        for (int i = 0; i < I2_MAXS; i++)
        {
            if (i < ns)
            {
                const float s = (i < nb) ? i2_h2f(blocks[(size_t)slots.v[i] * slotStride + (size_t)t * H + k]) : i2_h2f(cb[k]) * inv;
#pragma unroll
                for (int q = 0; q < I2_MAXQ; q++) acc[i * I2_MAXQ + q] = fmaf(s, qv[q], acc[i * I2_MAXQ + q]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < I2_MAXS * I2_MAXQ; j++)
    {
        const float v = i2_warp_sum(acc[j]);
        if (lane == 0) part[j][warp] = v;
    }
    __syncthreads();
    if (tid < I2_MAXS * I2_MAXQ)
    {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += part[tid][w];
        dots[tid] = tot;
    }
    __syncthreads();
    if (tid < nq)
    {
        const float sc = 1.0f / sqrtf((float)H);
        float mx = -3.4e38f;
        for (int i = 0; i < ns; i++) mx = fmaxf(mx, dots[i * I2_MAXQ + tid] * sc);
        float sum = 0.0f;
        for (int i = 0; i < ns; i++) { const float e = expf(dots[i * I2_MAXQ + tid] * sc - mx); wt[tid][i] = e; sum += e; }
        const float r = 1.0f / sum;
        for (int i = 0; i < ns; i++) wt[tid][i] *= r;
    }
    __syncthreads();
    for (int k = tid; k < H; k += 256)
    {
        float o[I2_MAXQ];
#pragma unroll
        for (int q = 0; q < I2_MAXQ; q++) o[q] = 0.0f;
        for (int i = 0; i < ns; i++)
        {
            const float s = (i < nb) ? i2_h2f(blocks[(size_t)slots.v[i] * slotStride + (size_t)t * H + k]) : i2_h2f(cb[k]) * inv;
#pragma unroll
            for (int q = 0; q < I2_MAXQ; q++) if (q < nq) o[q] = fmaf(wt[q][i], s, o[q]);
        }
        for (int q = 0; q < nq; q++) out[((size_t)q * T + t) * H + k] = i2_f2h(o[q]);
    }
}

// ───────────────────────────── loop controllers ─────────────────────────────

// out[t, :] = [ rms(cur[t]) ; rms(msg[t]) ] (gamma-free), the [2H] input of the rank-64 ctrl_down projection. One 256-thread block per token.
__device__ __forceinline__ void i2_ctrl_in_body(const half* __restrict__ cur, const half* __restrict__ msg, half* __restrict__ out, const int H, const float eps)
{
    __shared__ float part[32];
    const int t = blockIdx.x, tid = threadIdx.x;
    const half* c = cur + (size_t)t * H;
    const half* m = msg + (size_t)t * H;
    half* o = out + (size_t)t * 2 * H;
    float sc = 0.0f, sm = 0.0f;
    for (int k = tid; k < H; k += 256) { const float a = i2_h2f(c[k]), b = i2_h2f(m[k]); sc = fmaf(a, a, sc); sm = fmaf(b, b, sm); }
    sc = i2_block_sum(sc, part, 256);
    sm = i2_block_sum(sm, part, 256);
    const float ic = 1.0f / sqrtf(sc / (float)H + eps), im = 1.0f / sqrtf(sm / (float)H + eps);
    for (int k = tid; k < H; k += 256) { o[k] = i2_f2h(i2_h2f(c[k]) * ic); o[H + k] = i2_f2h(i2_h2f(m[k]) * im); }
}

extern "C" __global__ void __launch_bounds__(256) i2_ctrl_in(
    const half* __restrict__ cur, const half* __restrict__ msg, half* __restrict__ out, const int H, const float eps)
{ i2_ctrl_in_body(cur, msg, out, H, eps); }

// #2542: up to four controllers of one layer visit in one launch (grid z = controller; every block is the single-controller body, so the result is bit-identical to separate launches).
struct I2CtrlInB { const half* cur[4]; const half* msg[4]; half* out[4]; };
extern "C" __global__ void __launch_bounds__(256) i2_ctrl_in_b(const I2CtrlInB p, const int H, const float eps, const int mut)
{
    const int z = mut ? 0 : blockIdx.z;   // mut: every controller reads controller 0's operands (test mutant)
    i2_ctrl_in_body(p.cur[z], p.msg[z], p.out[blockIdx.z], H, eps);
}

// o = (cur - tanh(forgetPre) cur) + tanh(gainPre) msg;  y = o / sqrt(mean(o^2) + eps) * gamma. The combined row stays in F32 shared memory between the combine and the norm. H <= 4096.
__device__ __forceinline__ void i2_ctrl_out_body(
    const half* __restrict__ cur, const half* __restrict__ msg, const half* __restrict__ gainPre, const half* __restrict__ forgetPre,
    const float* __restrict__ gamma, half* __restrict__ y, const int H, const float eps)
{
    __shared__ float part[32];
    __shared__ float row[4096];
    const int t = blockIdx.x, tid = threadIdx.x;
    const size_t b = (size_t)t * H;
    float ss = 0.0f;
    for (int k = tid; k < H; k += 256)
    {
        const float c = i2_h2f(cur[b + k]);
        const float f = i2_tanh(i2_h2f(forgetPre[b + k])), g = i2_tanh(i2_h2f(gainPre[b + k]));
        const float o = (c - f * c) + g * i2_h2f(msg[b + k]);
        row[k] = o;
        ss = fmaf(o, o, ss);
    }
    ss = i2_block_sum(ss, part, 256);
    const float inv = 1.0f / sqrtf(ss / (float)H + eps);
    for (int k = tid; k < H; k += 256) y[b + k] = i2_f2h(row[k] * inv * gamma[k]);
}

extern "C" __global__ void __launch_bounds__(256) i2_ctrl_out(
    const half* __restrict__ cur, const half* __restrict__ msg, const half* __restrict__ gainPre, const half* __restrict__ forgetPre,
    const float* __restrict__ gamma, half* __restrict__ y, const int H, const float eps)
{ i2_ctrl_out_body(cur, msg, gainPre, forgetPre, gamma, y, H, eps); }

struct I2CtrlOutB { const half* cur[4]; const half* msg[4]; const half* gain[4]; const half* forget[4]; const float* gamma[4]; half* y[4]; };
extern "C" __global__ void __launch_bounds__(256) i2_ctrl_out_b(const I2CtrlOutB p, const int H, const float eps, const int mut)
{
    const int z = blockIdx.z;
    const int zi = mut ? 0 : z;   // mut: every controller reads controller 0's operands (test mutant)
    i2_ctrl_out_body(p.cur[zi], p.msg[zi], p.gain[zi], p.forget[zi], p.gamma[zi], p.y[z], H, eps);
}

// ───────────────────────────── short convolution with carried state ─────────────────────────────

// One causal short convolution with carried state (Inkling2ConvState.Run, K = 4 taps). One thread per channel walks the chunk's tokens with a sliding window of the last 3 inputs
// (the state, oldest first, [channel][3], BF16 or F16 words):
//   acc = sum_i win[i] w[c][i]  (tap 0 = the OLDEST input; win[3] = the current input);  dyn: acc += sum_lag win[3 - lag] dyn[t][head(c)][lag]  (lag 0 = the current input)
//   y = (x_t + acc) / sqrt((dyn ? 2 : 1) * 4 + 1)  [+ add[t, c]: the residual of the layer, added before the single F16 rounding]
// Sequential decoding reads every EARLIER input back out of the state, so the in-batch history is rounded through the state format too (Inkling2ConvState.RoundInBatchHistory, #2039):
// an N-row forward then equals N single-row forwards bit for bit. The state is read at entry and written at exit by the same thread (no cross-thread hazard); x may not alias y.
extern "C" __global__ void __launch_bounds__(64) i2_conv(
    const half* __restrict__ x, const float* __restrict__ w, const half* __restrict__ dyn, unsigned short* __restrict__ state, const half* __restrict__ add,
    half* __restrict__ y, const int C, const int T, const int heads, const int stF16, const int roundHistory)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = i2_st2f(state[(size_t)c * 3], stF16), s1 = i2_st2f(state[(size_t)c * 3 + 1], stF16), s2 = i2_st2f(state[(size_t)c * 3 + 2], stF16);
    const float w0 = w[(size_t)c * 4], w1 = w[(size_t)c * 4 + 1], w2 = w[(size_t)c * 4 + 2], w3 = w[(size_t)c * 4 + 3];
    const int perHead = dyn ? C / heads : 1;
    const float scale = 1.0f / sqrtf((float)((dyn ? 2 : 1) * 4 + 1));
    for (int t = 0; t < T; t++)
    {
        const float xv = i2_h2f(x[(size_t)t * C + c]);
        float acc = 0.0f;
        acc += s0 * w0; acc += s1 * w1; acc += s2 * w2; acc += xv * w3;
        if (dyn)
        {
            const size_t d = (size_t)t * heads * 4 + (size_t)(c / perHead) * 4;
            acc += xv * i2_h2f(dyn[d]);
            acc += s2 * i2_h2f(dyn[d + 1]);
            acc += s1 * i2_h2f(dyn[d + 2]);
            acc += s0 * i2_h2f(dyn[d + 3]);
        }
        float r = (xv + acc) * scale;
        if (add) r += i2_h2f(add[(size_t)t * C + c]);
        y[(size_t)t * C + c] = i2_f2h(r);
        s0 = s1; s1 = s2; s2 = roundHistory ? i2_st2f(i2_f2st(xv, stF16), stF16) : xv;
    }
    state[(size_t)c * 3] = i2_f2st(s0, stF16);
    state[(size_t)c * 3 + 1] = i2_f2st(s1, stF16);
    state[(size_t)c * 3 + 2] = i2_f2st(s2, stF16);
}

// ───────────────────────────── attention input preparation + KV store ─────────────────────────────

// One 128-thread block per (row, token); blockIdx.x selects the row:
//   0 .. nh-1            Q head:   x *= q_clip[h, :];  x = x t / max(|x|, t)  (t = qk_clip); global layers: x *= tau
//   nh .. nh+nkv-1       K head:   x = x t / max(|x|, t)                       -> KV cache (K)
//   nh+nkv .. nh+2nkv-1  V head:   x = x / sqrt(mean(x^2) + eps) (no gain)     -> KV cache (V)
//   nh+2nkv .. +nh-1     R head:   x *= rel_clip[h, :];  clip(rel_clip_t); global layers: x *= tau
// tau = 1 + alpha ln(max(1, (pos + 1) / floor)). q and rel are updated in place. K / V are stored as F16 at cache position `pos` (local layers: pos % ringCap).
// Cache layout [position][kv head][head_dim].
extern "C" __global__ void __launch_bounds__(128) i2_qkprep(
    half* __restrict__ q, half* __restrict__ rel, const half* __restrict__ kin, const half* __restrict__ vin, const float* __restrict__ qclip, const float* __restrict__ relclip,
    half* __restrict__ kc, half* __restrict__ vc, const int T, const int pos0Arg, const int ringCap, const int isGlobal, const float qkClip, const float relClip, const float eps,
    const float logFloor, const float logAlpha, const int nh, const int nkv, const int relLen, const int* __restrict__ posDev)
{
    __shared__ float part[32];
    const int pos0 = posDev ? *posDev : pos0Arg;   // #2542: the decode graph replays one launch record, so the position comes from a device word it refreshes per token
    const int tid = threadIdx.x, id = blockIdx.x, t = blockIdx.y;
    const int pos = pos0 + t;
    float tau = 1.0f;
    if (isGlobal) tau = logAlpha * logf(fmaxf(1.0f, ((float)pos + 1.0f) * (1.0f / logFloor))) + 1.0f;
    if (id < nh)
    {
        const size_t i = (size_t)t * nh * I2_HD + (size_t)id * I2_HD + tid;
        float x = i2_h2f(q[i]) * qclip[id * I2_HD + tid];
        const float ss = i2_block_sum(x * x, part, 128);
        const float s = 1.0f / fmaxf(sqrtf(ss), qkClip);
        x = x * s * qkClip;
        if (isGlobal) x *= tau;
        q[i] = i2_f2h(x);
    }
    else if (id < nh + nkv)
    {
        const int g = id - nh;
        float x = i2_h2f(kin[(size_t)t * nkv * I2_HD + (size_t)g * I2_HD + tid]);
        const float ss = i2_block_sum(x * x, part, 128);
        const float s = 1.0f / fmaxf(sqrtf(ss), qkClip);
        x = x * s * qkClip;
        const int slot = ringCap ? pos % ringCap : pos;
        kc[((size_t)slot * nkv + g) * I2_HD + tid] = i2_f2h(x);
    }
    else if (id < nh + 2 * nkv)
    {
        const int g = id - nh - nkv;
        const float x = i2_h2f(vin[(size_t)t * nkv * I2_HD + (size_t)g * I2_HD + tid]);
        const float ss = i2_block_sum(x * x, part, 128);
        const float inv = 1.0f / sqrtf(ss / (float)I2_HD + eps);
        const int slot = ringCap ? pos % ringCap : pos;
        vc[((size_t)slot * nkv + g) * I2_HD + tid] = i2_f2h(x * inv);
    }
    else
    {
        const int h = id - nh - 2 * nkv;
        float x = 0.0f;
        const size_t i = (size_t)t * nh * relLen + (size_t)h * relLen + tid;
        if (tid < relLen) x = i2_h2f(rel[i]) * relclip[h * relLen + tid];
        const float ss = i2_block_sum(x * x, part, 128);
        const float s = 1.0f / fmaxf(sqrtf(ss), relClip);
        x = x * s * relClip;
        if (isGlobal) x *= tau;
        if (tid < relLen) rel[i] = i2_f2h(x);
    }
}

// ───────────────────────────── attention ─────────────────────────────

// One 256-thread block per (kv head g, token t), GQA 3:1 (heads 3g .. 3g+2). The score of key j for head h is
//     l = q.k / sqrt(128) + bias[h][d] - sink_h,   d = pos_q - pos_j,   bias[h][d] = relBias[d] . R[h]  (d < extent, else 0),
// and the softmax runs over the keys PLUS one extra zero logit (the sink contributes no value): p = exp(l - M) / (exp(-M) + sum exp(l - M)).  out[h] = sigmoid(gate) sum_j p_j v_j.
// 16 lanes per key (lane l owns head dims 8l .. 8l+7 and relative-bias dim l); the 256 threads are 16 key groups striding the key range by 16. The score is reduced over the 16 lanes
// with xor shuffles; each key group keeps an online softmax (m, s, acc[8]) in registers and the 16 group states are merged once, in F32 shared memory, together with the sink.
// K / V cache [position][kv head][128] F16; local layers are a ring of ringCap positions (key j lives at j % ringCap), global layers are linear. Local layers see keys with pos_q - pos_j < window.
extern "C" __global__ void __launch_bounds__(256) i2_attn(
    const half* __restrict__ q, const half* __restrict__ rel, const half* __restrict__ sinkv, const half* __restrict__ gate,
    const half* __restrict__ kcache, const half* __restrict__ vcache, const float* __restrict__ relBias, half* __restrict__ outp,
    const int T, const int pos0Arg, const int nh, const int nkv, const int isLocal, const int window, const int ringCap, const int extent, const int* __restrict__ posDev)
{
    const int pos0 = posDev ? *posDev : pos0Arg;   // #2542: see i2_qkprep
    __shared__ float shM[16 * 3];
    __shared__ float shS[16 * 3];
    __shared__ float shAcc[16 * 3 * 128];
    const int tid = threadIdx.x;
    const int g = blockIdx.x, t = blockIdx.y;
    const int kg = tid >> 4, l = tid & 15;
    const int p = pos0 + t;
    const int lo = isLocal ? (p + 1 > window ? p + 1 - window : 0) : 0;
    const float scale = 0.08838834764831845f;   // 1 / sqrt(128)

    float qv[3][8], rv[3], sk[3];
#pragma unroll
    for (int s = 0; s < 3; s++)
    {
        const int h = g * 3 + s;
        const uint4 qq = *reinterpret_cast<const uint4*>(q + (size_t)t * nh * I2_HD + (size_t)h * I2_HD + l * 8);
        i2_unpack8(qq, qv[s]);
        rv[s] = i2_h2f(rel[(size_t)t * nh * I2_REL + (size_t)h * I2_REL + l]);
        sk[s] = i2_h2f(sinkv[(size_t)t * nh + h]);
    }
    float m[3], sum[3], acc[3][8];
#pragma unroll
    for (int s = 0; s < 3; s++)
    {
        m[s] = -3.4e38f; sum[s] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j++) acc[s][j] = 0.0f;
    }

    const int iters = (p - lo + 16) / 16;   // ceil((p - lo + 1) / 16)
    for (int it = 0; it < iters; it++)
    {
        const int j = lo + kg + 16 * it;
        const bool valid = j <= p;
        const int jj = valid ? j : p;
        const int slot = ringCap ? jj % ringCap : jj;
        const size_t row = (size_t)slot * nkv + g;
        float k8[8], v8[8];
        i2_unpack8(*reinterpret_cast<const uint4*>(kcache + row * I2_HD + l * 8), k8);
        i2_unpack8(*reinterpret_cast<const uint4*>(vcache + row * I2_HD + l * 8), v8);
        const int d = p - jj;
        const float rb = d < extent ? relBias[(size_t)d * I2_REL + l] : 0.0f;
#pragma unroll
        for (int s = 0; s < 3; s++)
        {
            float part = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; e++) part = fmaf(qv[s][e], k8[e], part);
            part = part * scale + rb * rv[s];
            part += __shfl_xor_sync(0xffffffffu, part, 8);
            part += __shfl_xor_sync(0xffffffffu, part, 4);
            part += __shfl_xor_sync(0xffffffffu, part, 2);
            part += __shfl_xor_sync(0xffffffffu, part, 1);
            const float score = part - sk[s];
            if (valid)
            {
                const float nm = fmaxf(m[s], score);
                const float corr = expf(m[s] - nm);
                const float pe = expf(score - nm);
                sum[s] = sum[s] * corr + pe;
#pragma unroll
                for (int e = 0; e < 8; e++) acc[s][e] = fmaf(pe, v8[e], acc[s][e] * corr);
                m[s] = nm;
            }
        }
    }
#pragma unroll
    for (int s = 0; s < 3; s++)
    {
        if (l == 0) { shM[kg * 3 + s] = m[s]; shS[kg * 3 + s] = sum[s]; }
#pragma unroll
        for (int e = 0; e < 8; e++) shAcc[(kg * 3 + s) * 128 + l * 8 + e] = acc[s][e];
    }
    __syncthreads();
    for (int idx = tid; idx < 3 * 128; idx += 256)
    {
        const int s = idx >> 7, dd = idx & 127;
        float M = 0.0f;   // the zero sink logit joins the max
        for (int k = 0; k < 16; k++) M = fmaxf(M, shM[k * 3 + s]);
        float S = expf(-M), O = 0.0f;
        for (int k = 0; k < 16; k++)
        {
            const float w = expf(shM[k * 3 + s] - M);
            S = fmaf(shS[k * 3 + s], w, S);
            O = fmaf(shAcc[(k * 3 + s) * 128 + dd], w, O);
        }
        const size_t o = (size_t)t * nh * I2_HD + (size_t)(g * 3 + s) * I2_HD + dd;
        outp[o] = i2_f2h(O / S * i2_sigmoid(i2_h2f(gate[o])));
    }
}

// ───────────────────────────── MoE ─────────────────────────────

// Router + top-k + renormalisation fully on the GPU. One 256-thread block per token:
//   logits = x Wr^T (F32 router read in place) [+ rdelta: the runtime-LoRA router-logit delta [T, E]], s = sigmoid(logits), top-k of s + expert_bias (ties -> lower index),
//   w = s[sel] / (sum s[sel] + 1e-20) * scale.
// The scores live in shared memory only. H <= 4096, E <= 1024, topk <= 16. Outputs: the integer expert ids and the routing weights (F16).
extern "C" __global__ void __launch_bounds__(256) i2_route(
    const float* __restrict__ rw, const half* __restrict__ x, const float* __restrict__ ebias, const half* __restrict__ rdelta, int* __restrict__ sel, half* __restrict__ selw,
    const int H, const int E, const int topk, const float scale, const half* __restrict__ rg, const int gshift)
{
    __shared__ float sx[4096];
    __shared__ float sig[1024];
    __shared__ float scored[1024];
    __shared__ float redv[8];
    __shared__ int redi[8];
    __shared__ int chosen[16];
    const int tid = threadIdx.x, t = blockIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int k = tid; k < H; k += 256) sx[k] = i2_h2f(x[(size_t)t * H + k]);
    __syncthreads();
    for (int e = warp; e < E; e += 8)
    {
        const float* wr = rw + (size_t)e * H;
        float a = 0.0f;
        for (int k = lane; k < H; k += 32) a = fmaf(wr[k], sx[k], a);
        a = i2_warp_sum(a);
        if (lane == 0)
        {
            if (rdelta) a += i2_h2f(rdelta[(size_t)t * E + e]);
            if (rg) a *= i2_h2f(rg[(e + gshift) % E]);   // layer-site DoRA (#2516): logit = g[e] (W x + delta); gshift is a TEST-ONLY mutant (0 in production)
            const float s = i2_sigmoid(a);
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
            selw[(size_t)t * topk + i] = i2_f2h(sig[chosen[i]] / (sum + 1e-20f) * scale);
        }
    }
}

// SITU, the MoE activation (Inkling2Ops.Situ): beta tanh(g / beta) sigmoid(g) lb tanh(u / lb); the up softcap is skipped when lb <= 0.
__device__ __forceinline__ float i2_situ(float g, float u, float beta, float lb)
{
    float act = i2_tanh(g * (1.0f / beta)) * beta;
    act *= i2_sigmoid(g);
    if (lb > 0.0f) u = i2_tanh(u * (1.0f / lb)) * lb;
    return act * u;
}

// Routed-expert gate/up projection + SITU. For every (token, slot) pair p = t * topk + s with expert e = sel[p]:
//   g = scale[e] * (Wgu[e, j, :] . x[t]),  u = scale[e] * (Wgu[e, ff + j, :] . x[t])     (merged bank: gate rows first, then up rows)
//   [+ the runtime-LoRA gate / up deltas ldelta[p, 0..2ff): after the per-expert scale (it multiplies the base matmul only) and before SITU, exactly where W + dW would act]
//   [* the layer-site DoRA g table gtab[p, 0..2ff) (F16, gate columns first), after the delta joins: g (.) (K W0 x + s B A x)]
//   h[p, j] = SITU(g, u).
// The bank [E, 2ff, K] is read in place (NVFP4 with the per-expert F32 scale, or Q8_0). Grid (ceil(ff / 8), P), 256 threads: one warp per row j.
// mut bit 0 (test mutant): the delta joins BEFORE the per-expert scale (it is scaled too).
template <int WT>
__device__ __forceinline__ void i2_moe_gate_up_body(const unsigned char* __restrict__ bank, const half* __restrict__ x, const int* __restrict__ sel, const float* __restrict__ escale,
                                                    const half* __restrict__ ldelta, const half* __restrict__ gtab, half* __restrict__ h, const int ff, const int K, const int topk, const float beta,
                                                    const float lb, const int mut)
{
    __shared__ float s_ue[256];
    __shared__ float s_kv[16];
    if (WT == I2_WT_NVFP4)
    {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) s_ue[i] = i2_ue4m3_half((uint32_t)i);
        if (threadIdx.x < 16) s_kv[threadIdx.x] = (float)i2_kv_nvfp4[threadIdx.x];
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * 8 + warp;
    const int p = blockIdx.y;
    if (j >= ff) return;
    const int e = sel[p];
    const half* xr = x + (size_t)(p / topk) * K;
    const size_t rowBytes = WT == I2_WT_NVFP4 ? (size_t)(K >> 6) * 36 : (size_t)(K >> 5) * 34;
    const unsigned char* gRow = bank + ((size_t)e * 2 * ff + j) * rowBytes;
    const unsigned char* uRow = gRow + (size_t)ff * rowBytes;
    float g = 0.0f, u = 0.0f;
    if (WT == I2_WT_NVFP4)
    {
        i2_rowdot_nvfp4<1>(gRow, K, xr, 0, lane, s_ue, s_kv, &g);
        i2_rowdot_nvfp4<1>(uRow, K, xr, 0, lane, s_ue, s_kv, &u);
    }
    else
    {
        i2_rowdot_q8<1>(gRow, K, xr, 0, lane, &g);
        i2_rowdot_q8<1>(uRow, K, xr, 0, lane, &u);
    }
    g = i2_warp_sum(g);
    u = i2_warp_sum(u);
    if (lane == 0)
    {
        float dg = 0.0f, du = 0.0f;
        if (ldelta) { dg = i2_h2f(ldelta[(size_t)p * 2 * ff + j]); du = i2_h2f(ldelta[(size_t)p * 2 * ff + ff + j]); }
        if (ldelta && (mut & 1)) { if (dg != 0.0f) g += dg; if (du != 0.0f) u += du; }
        if (escale) { const float s = escale[e]; g *= s; u *= s; }
        if (ldelta && !(mut & 1)) { if (dg != 0.0f) g += dg; if (du != 0.0f) u += du; }
        if (gtab) { g *= i2_h2f(gtab[(size_t)p * 2 * ff + j]); u *= i2_h2f(gtab[(size_t)p * 2 * ff + ff + j]); }
        h[(size_t)p * ff + j] = i2_f2h(i2_situ(g, u, beta, lb));
    }
}

#define I2_GU_KERNEL(NAME, WT) \
    extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned char* __restrict__ bank, const half* __restrict__ x, const int* __restrict__ sel, \
        const float* __restrict__ escale, const half* __restrict__ ldelta, const half* __restrict__ gtab, half* __restrict__ h, const int ff, const int K, const int topk, \
        const float beta, const float lb, const int mut) \
    { i2_moe_gate_up_body<WT>(bank, x, sel, escale, ldelta, gtab, h, ff, K, topk, beta, lb, mut); }

I2_GU_KERNEL(i2_moe_gate_up_q8_0, I2_WT_Q8)
I2_GU_KERNEL(i2_moe_gate_up_nvfp4, I2_WT_NVFP4)

// Routed-expert down projection with the routing-weighted sum over the topk slots:
//   out[t, m] = sum_s w[t, s] ( scale[e_s] (Wdown[e_s, m, :] . h[t * topk + s]) [+ ldelta[p, m]] )         h: [T * topk, K = ff]
// The runtime-LoRA delta joins after the per-expert scale and BEFORE the routing weight (mut bit 0, a test mutant: it joins after the weight, so it is not routing-weighted).
// Bank [E, N, K] read in place. Grid (ceil(N / 8), T), 256 threads: one warp per output row m.
template <int WT>
__device__ __forceinline__ void i2_moe_down_body(const unsigned char* __restrict__ bank, const half* __restrict__ hin, const int* __restrict__ sel, const half* __restrict__ selw,
                                                 const float* __restrict__ escale, const half* __restrict__ ldelta, const half* __restrict__ gtab, half* __restrict__ out, const int N, const int K,
                                                 const int topk, const int mut)
{
    __shared__ float s_ue[256];
    __shared__ float s_kv[16];
    if (WT == I2_WT_NVFP4)
    {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) s_ue[i] = i2_ue4m3_half((uint32_t)i);
        if (threadIdx.x < 16) s_kv[threadIdx.x] = (float)i2_kv_nvfp4[threadIdx.x];
        __syncthreads();
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int m = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (m >= N) return;
    const size_t rowBytes = WT == I2_WT_NVFP4 ? (size_t)(K >> 6) * 36 : (size_t)(K >> 5) * 34;
    float total = 0.0f;
    for (int s = 0; s < topk; s++)
    {
        const size_t p = (size_t)t * topk + s;
        const int e = sel[p];
        float d = 0.0f;
        const unsigned char* wrow = bank + ((size_t)e * N + m) * rowBytes;
        if (WT == I2_WT_NVFP4) i2_rowdot_nvfp4<1>(wrow, K, hin + p * K, 0, lane, s_ue, s_kv, &d);
        else i2_rowdot_q8<1>(wrow, K, hin + p * K, 0, lane, &d);
        d = i2_warp_sum(d);
        if (escale) d *= escale[e];
        float dl = 0.0f;
        if (ldelta) dl = i2_h2f(ldelta[p * N + m]);
        const float w = i2_h2f(selw[p]);
        if (ldelta && (mut & 1)) { total = fmaf(w, d, total); if (dl != 0.0f) total += dl; }   // mutant: the delta skips the routing weight
        else { if (dl != 0.0f) d += dl; if (gtab) d *= i2_h2f(gtab[p * N + m]); total = fmaf(w, d, total); }   // layer-site DoRA (#2516): g after the delta joins, before the routing weight
    }
    if (lane == 0) out[(size_t)t * N + m] = i2_f2h(total);
}

#define I2_DN_KERNEL(NAME, WT) \
    extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned char* __restrict__ bank, const half* __restrict__ hin, const int* __restrict__ sel, \
        const half* __restrict__ selw, const float* __restrict__ escale, const half* __restrict__ ldelta, const half* __restrict__ gtab, half* __restrict__ out, const int N, const int K, \
        const int topk, const int mut) \
    { i2_moe_down_body<WT>(bank, hin, sel, selw, escale, ldelta, gtab, out, N, K, topk, mut); }

I2_DN_KERNEL(i2_moe_down_q8_0, I2_WT_Q8)
I2_DN_KERNEL(i2_moe_down_nvfp4, I2_WT_NVFP4)

// ───────────────────────────── output ─────────────────────────────

// x = tanh(x / cap) * cap over n F32 logits.
extern "C" __global__ void __launch_bounds__(256) i2_softcap(float* __restrict__ x, const size_t n, const float cap)
{
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] * (1.0f / cap)) * cap;
}

// Zero-fills `words` 32-bit words (a stream-ordered memset: the LoRA router delta is accumulated into a zeroed buffer).
extern "C" __global__ void __launch_bounds__(256) i2_zero(unsigned int* __restrict__ p, const size_t words)
{
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < words; i += (size_t)gridDim.x * 256) p[i] = 0u;
}

// ───────────────────────────── layer-site DoRA (#2516) ─────────────────────────────

// y[row, m] *= g[(m + shift) % out] in place on the F16 projection output (base + delta already joined). g is the unit's F16 magnitude / column-norm table, formed on the host from the quantized
// weights read in place. `shift` is a TEST-ONLY mutant (the table read `shift` rows late; 0 in production). F32 multiply, one rounding to F16.
extern "C" __global__ void __launch_bounds__(256) i2_dora_epi(half* __restrict__ y, const half* __restrict__ g, const int rows, const int outDim, const int shift)
{
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)rows * outDim) return;
    const int m = (int)(i % (size_t)outDim);
    y[i] = i2_f2h(i2_h2f(y[i]) * i2_h2f(g[(m + shift) % outDim]));
}

// The g of the routed expert of every (token, slot) row, F16: out[row * stride + yOff + m] = gtab[sel[row]][(m + shift) % outDim], 1.0 for an expert whose table pointer is 0 (not adapted, or a plain
// LoRA entry). gtab is an [experts] array of device addresses of the experts' F16 g tables (a null array writes ones: the half of a fused row the adapter does not carry a magnitude for). Grid
// (ceil(outDim / 256), rows).
extern "C" __global__ void __launch_bounds__(256) i2_dora_expand(const unsigned long long* __restrict__ gtab, const int* __restrict__ sel, half* __restrict__ out, const int outDim, const int stride,
                                                                const int yOff, const int shift)
{
    const int m = blockIdx.x * 256 + threadIdx.x;
    const int row = blockIdx.y;
    if (m >= outDim) return;
    float g = 1.0f;
    if (gtab)
    {
        const half* gp = (const half*)gtab[sel[row]];
        if (gp) g = i2_h2f(gp[(m + shift) % outDim]);
    }
    out[(size_t)row * stride + yOff + m] = i2_f2h(g);
}
