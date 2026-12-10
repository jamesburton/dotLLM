// Fused low-rank LoRA delta with F16 activations in and out (issue #2143, the CUDA MLA attention sites).
//
//   y[t, :] += scale * A (B x[t, :])      A [out, rank] F16, B [rank, in] F16, x / y F16, tmp F32 (or BF16 bits)
//
// The F16-activation twin of lora_delta_f16.cu (which takes F32 x / y): the same two stream-ordered launches, the same reduction order, the same F32
// accumulation in registers, but x is read as F16 and y is updated in place as F16 (the sum y + scale * delta is formed in F32 and rounded once, to nearest
// even). No F32 shadow copy of x or y is ever materialised (precision rule 1: nothing wider than F16 is stored for an activation); only the small
// tmp[rows, rank] stage-1 intermediate is F32 by default, as in the F32 kernel. Any rank. Indexing is size_t throughout (CUDA `long` is 32-bit on Windows).
//   1. lora_delta_b_reduce_f16io: tmp[t, r] = sum_k B[r, k] * x[t, k]        grid (rank, ceil(rows / ROWS)), block 128
//   2. lora_delta_a_apply_f16io : y[t, m]  = half(float(y[t, m]) + scale * sum_r A[m, r] * tmp[t, r])   grid (ceil(out / 128), ceil(rows / ROWS))

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stddef.h>

#define ROWS 4
#define BLOCK 128

// tmpBf16 == 1: round-to-nearest-even BF16 storage of the stage-1 sum (NaN stays NaN); == 2 is a test mutant (truncation).
__device__ __forceinline__ unsigned short f32_to_bf16_bits(float v, int mode)
{
    if (mode == 2) return (unsigned short)(__float_as_uint(v) >> 16);
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}
__device__ __forceinline__ float bf16_bits_to_f32(unsigned short h) { return __uint_as_float(((unsigned int)h) << 16); }

extern "C" __global__ void __launch_bounds__(BLOCK) lora_delta_b_reduce_f16io(
    const half* __restrict__ x,      // [rows, inDim] F16
    const half* __restrict__ B,      // [rank, inDim]
    void* __restrict__ tmp,          // [rows, rank] F32, or BF16 bits when tmpBf16
    const int inDim,
    const int rank,
    const int rows,
    const int tmpBf16)
{
    const int r = blockIdx.x;
    const int t0 = blockIdx.y * ROWS;
    const int tid = threadIdx.x;
    const half* __restrict__ b = B + (size_t)r * (size_t)inDim;

    float acc[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; j++) acc[j] = 0.0f;

    for (int k = tid; k < inDim; k += BLOCK)
    {
        const float bv = __half2float(b[k]);
#pragma unroll
        for (int j = 0; j < ROWS; j++)
            if (t0 + j < rows) acc[j] += bv * __half2float(x[(size_t)(t0 + j) * (size_t)inDim + (size_t)k]);
    }

    __shared__ float part[BLOCK / 32][ROWS];
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int j = 0; j < ROWS; j++)
    {
        float v = acc[j];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) part[warp][j] = v;
    }
    __syncthreads();
    if (tid < ROWS && t0 + tid < rows)
    {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < BLOCK / 32; w++) s += part[w][tid];
        const size_t ti = (size_t)(t0 + tid) * (size_t)rank + (size_t)r;
        if (tmpBf16) ((unsigned short*)tmp)[ti] = f32_to_bf16_bits(s, tmpBf16);
        else ((float*)tmp)[ti] = s;
    }
}

extern "C" __global__ void __launch_bounds__(BLOCK) lora_delta_a_apply_f16io(
    const void* __restrict__ tmp,    // [rows, rank] F32, or BF16 bits when tmpBf16
    const half* __restrict__ A,      // [outDim, rank]
    half* __restrict__ y,            // [rows, outDim] F16, += in place
    const int outDim,
    const int rank,
    const int rows,
    const float scale,
    const int tmpBf16)
{
    const int m = blockIdx.x * BLOCK + threadIdx.x;
    const int t0 = blockIdx.y * ROWS;
    if (m >= outDim) return;
    const half* __restrict__ a = A + (size_t)m * (size_t)rank;

    float acc[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; j++) acc[j] = 0.0f;

    for (int r = 0; r < rank; r++)
    {
        const float av = __half2float(a[r]);
#pragma unroll
        for (int j = 0; j < ROWS; j++)
            if (t0 + j < rows)
            {
                const size_t ti = (size_t)(t0 + j) * (size_t)rank + (size_t)r;
                const float tv = tmpBf16 ? bf16_bits_to_f32(((const unsigned short*)tmp)[ti]) : ((const float*)tmp)[ti];
                acc[j] += av * tv;
            }
    }
#pragma unroll
    for (int j = 0; j < ROWS; j++)
        if (t0 + j < rows)
        {
            const size_t yi = (size_t)(t0 + j) * (size_t)outDim + (size_t)m;
            y[yi] = __float2half_rn(__half2float(y[yi]) + scale * acc[j]);
        }
}
