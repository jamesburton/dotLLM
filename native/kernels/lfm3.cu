// Liquid LFM3 CUDA attention (issue #2169): GQA over the F16 K/V cache with an optional sliding window and the per-head sigmoid output gate.
// CPU reference: Lfm3TransformerModel.ForwardAttention (Attention.Execute + the per-head sigmoid gate of llama.cpp lfm3.cpp).
//
// One (row, head) per 128-thread block, one warp per key with an online softmax kept in registers: no score array, so a global layer's context length
// is bounded by the cache, not by shared memory. K and V are read straight from the F16 cache (no widened copy: CLAUDE.md "Precision & Expansion Rules"
// rule 2); the dot products and the softmax accumulate in F32 registers. Indexing is size_t / int64_t (CUDA `long` is 32-bit on Windows).

#include <cuda_fp16.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>

#define LFM3_WARPS 4
#define LFM3_MAX_D 256

extern "C" __global__ void __launch_bounds__(LFM3_WARPS * 32) lfm3_attention_f16kv(
    const float* __restrict__ q,          // [T, nH, d] F32 (QK-normed, roped)
    const __half* __restrict__ kc,        // [maxLen, nKV * d] F16
    const __half* __restrict__ vc,
    const float* __restrict__ gate,       // [T, nH] raw gate logits (sigmoid applied here), or nullptr
    const int* __restrict__ positions,    // [T] absolute positions
    float* __restrict__ out,              // [T, nH, d] F32
    const int nH, const int nKV, const int d, const int window, const float scale)
{
    __shared__ float sacc[LFM3_WARPS * LFM3_MAX_D];
    __shared__ float sm[LFM3_WARPS], sl[LFM3_WARPS];
    const int t = blockIdx.x, h = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int dpl = d >> 5;                          // d / 32 elements per lane (d is a multiple of 32, <= 256)
    const int pos = positions[t];
    const int first = (window > 0 && pos - window + 1 > 0) ? pos - window + 1 : 0;
    const int kvh = h / (nH / nKV);
    const size_t kvElems = (size_t)nKV * d;
    const float* qp = q + ((size_t)t * nH + h) * d;

    float qv[8], acc[8];
    for (int j = 0; j < 8; j++) { qv[j] = (j < dpl) ? qp[lane + 32 * j] : 0.0f; acc[j] = 0.0f; }
    float m = -3.0e38f, l = 0.0f;

    for (int key = first + warp; key <= pos; key += LFM3_WARPS)
    {
        const __half* kp = kc + (size_t)key * kvElems + (size_t)kvh * d;
        const __half* vp = vc + (size_t)key * kvElems + (size_t)kvh * d;
        float dot = 0.0f;
        for (int j = 0; j < 8; j++) if (j < dpl) dot += qv[j] * __half2float(kp[lane + 32 * j]);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float s = dot * scale;
        const float mn = fmaxf(m, s);
        const float corr = expf(m - mn), p = expf(s - mn);
        l = l * corr + p;
        for (int j = 0; j < 8; j++) if (j < dpl) acc[j] = acc[j] * corr + p * __half2float(vp[lane + 32 * j]);
        m = mn;
    }

    for (int j = 0; j < 8; j++) if (j < dpl) sacc[warp * LFM3_MAX_D + lane + 32 * j] = acc[j];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    __syncthreads();
    float M = sm[0];
    for (int w = 1; w < LFM3_WARPS; w++) M = fmaxf(M, sm[w]);
    float den = 0.0f;
    for (int w = 0; w < LFM3_WARPS; w++) den += sl[w] * expf(sm[w] - M);
    const float g = (gate != nullptr) ? 1.0f / (1.0f + expf(-gate[(size_t)t * nH + h])) : 1.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x)
    {
        float num = 0.0f;
        for (int w = 0; w < LFM3_WARPS; w++) num += sacc[w * LFM3_MAX_D + c] * expf(sm[w] - M);
        out[((size_t)t * nH + h) * d + c] = (num / den) * g;
    }
}
