// MoE router GEMM with a Q8_0 router read in place (#2239 / #1107 rule 1): logits[t, e] = W_q8_0[e, :] . x_f32[t, :], F32 accumulate.
// One block per (expert row, token); blockIdx.y is the token. The reduction order is identical to quantized_gemv_q8_0_f32in, so a 1-token launch is
// bit-identical to it; the batch dimension only exists so a prefill does not pay one launch per token. Weights are never widened: the int8 quants are
// scaled in registers. The router is tiny (experts x hidden x 34/32 bytes), so re-reading a row once per token is an L2 hit.

#include <cuda_fp16.h>
#include <stdint.h>

extern "C" __global__ void __launch_bounds__(256) moe_router_q8_0_f32in(
    const uint8_t* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int n, const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;
    const int t = blockIdx.y;

    const int bpr = k / 32;
    const uint8_t* w_row = weight + (size_t)row * bpr * 34;
    const float* xt = x + (size_t)t * k;
    float acc = 0.0f;

    for (int b = threadIdx.x; b < bpr; b += blockDim.x)
    {
        const uint8_t* block = w_row + b * 34;
        float d = __half2float(*reinterpret_cast<const half*>(block));
        const int8_t* qs = reinterpret_cast<const int8_t*>(block + 2);
        float s = 0.0f;
        #pragma unroll 8
        for (int j = 0; j < 32; j++) s += (float)qs[j] * xt[b * 32 + j];
        acc += d * s;
    }

    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFF, acc, off);
    __shared__ float ws[32];
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    if (lane == 0) ws[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) / 32;
        acc = (lane < nw) ? ws[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_down_sync(0xFFFFFFFF, acc, off);
    }
    if (threadIdx.x == 0) y[(size_t)t * n + row] = acc;
}

// BF16 router (#2239 / #1107 rule 1: the widest default for a stored router): logits[t, e] = W_bf16[e, :] . x_f32[t, :], F32 accumulate. Weights are 2 bytes per element and
// widened in registers (a BF16 is the high half of an F32, so the widening is a 16-bit shift and exact); never staged or copied to a wider buffer. Same grid
// (blockIdx.x = expert, blockIdx.y = token) and reduction shape as the Q8_0 kernel above, F32 activations like every router kernel on every device.
extern "C" __global__ void __launch_bounds__(256) moe_router_bf16_f32in(
    const uint16_t* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ y,
    const int n, const int k,
    const int mutant)   // test seam: 0 = exact; 1 = truncate each weight's mantissa to 4 bits (a plausible wrong narrowing), 2 = drop the sign
{
    const int row = blockIdx.x;
    if (row >= n) return;
    const int t = blockIdx.y;

    const uint16_t* w_row = weight + (size_t)row * k;
    const float* xt = x + (size_t)t * k;
    float acc = 0.0f;

    for (int j = threadIdx.x; j < k; j += blockDim.x)
    {
        uint32_t bits = (uint32_t)w_row[j];
        if (mutant == 1) bits &= 0xFFF0u;
        else if (mutant == 2) bits &= 0x7FFFu;
        acc += __uint_as_float(bits << 16) * xt[j];
    }

    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFF, acc, off);
    __shared__ float ws[32];
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    if (lane == 0) ws[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        int nw = (blockDim.x + 31) / 32;
        acc = (lane < nw) ? ws[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_down_sync(0xFFFFFFFF, acc, off);
    }
    if (threadIdx.x == 0) y[(size_t)t * n + row] = acc;
}
