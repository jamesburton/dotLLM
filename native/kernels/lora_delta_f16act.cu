// Fused low-rank LoRA delta over F16 ACTIVATIONS and F16 / BF16 factors (issue #2143), the F16-in / F16-out sibling of lora_delta_f16.cu.
//
//   y[t, :] = rn_f16( y[t, :] + scale * A (B x[t, :]) )      x / y F16, A [out, rank], B [rank, in] F16 or BF16 bits, tmp F32 or BF16 bits
//
// For hosts whose activations are F16 (the CUDA MLA attention): x and y are read and written in place as F16, so there is no F32
// shadow of either (precision rule 1). The only scratch is the stage-1 partial tmp[rows, rank]. Two launches per site, stream-ordered,
// no allocation, no host sync:
//   1. lora_delta_b_reduce_f16act: tmp[t, r] = sum_k B[r, k] * x[t, k]                   grid (rank, ceil(rows / ROWS)), block 128
//   2. lora_delta_a_apply_f16act : y[t, m]  = rn_f16(y[t, m] + scale * sum_r A[m, r] * tmp[t, r])   grid (ceil(out / 128), ceil(rows / ROWS))
// Everything is widened in registers and accumulated in F32. The reduction order is fixed (strided partial sums per thread, shuffle
// tree per warp, warp partials summed 0..3; stage 2 sums r = 0..rank-1), and the file is built with -fmad=false, so the result is
// bit-identical to the scalar C# reference (LoraDeltaF16ActReference in the test project), which a GPU test asserts bit for bit.
// The F16 store is round-to-nearest-even of the F32 sum (a sum beyond the F16 range stores inf, as the base projection's own store does).
// Any rank (loops, no static limit). Indexing is size_t / int64_t throughout (CUDA `long` is 32-bit on Windows).

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stddef.h>
#include <stdint.h>

#define ROWS 4
#define BLOCK 128

// A factor element as F32: F16 bits (factorBf16 == 0) or BF16 bits (the upper half of the F32 pattern).
__device__ __forceinline__ float factor_f32(const unsigned short* __restrict__ p, const size_t i, const int factorBf16)
{
    const unsigned short h = p[i];
    return factorBf16 ? __uint_as_float(((unsigned int)h) << 16) : __half2float(__ushort_as_half(h));
}

// BF16 storage of the tmp partial: round-to-nearest-even of the F32 sum (NaN stays NaN), 2 bytes, widened on read.
// tmpBf16 == 2 is a test mutant: truncation instead of rounding.
__device__ __forceinline__ unsigned short tmp_to_bf16(const float v, const int mode)
{
    if (mode == 2) return (unsigned short)(__float_as_uint(v) >> 16);
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

extern "C" __global__ void __launch_bounds__(BLOCK) lora_delta_b_reduce_f16act(
    const half* __restrict__ x,             // [rows, inDim] F16
    const unsigned short* __restrict__ B,   // [rank, inDim] F16 or BF16 bits
    void* __restrict__ tmp,                 // [rows, rank] F32, or BF16 bits when tmpBf16
    const int inDim,
    const int rank,
    const int rows,
    const int tmpBf16,
    const int factorBf16)
{
    const int r = blockIdx.x;
    const int64_t t0 = (int64_t)blockIdx.y * ROWS;
    const int tid = threadIdx.x;
    const size_t bRow = (size_t)r * (size_t)inDim;

    float acc[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; j++) acc[j] = 0.0f;

    for (int k = tid; k < inDim; k += BLOCK)
    {
        const float bv = factor_f32(B, bRow + (size_t)k, factorBf16);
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
        if (tmpBf16) ((unsigned short*)tmp)[ti] = tmp_to_bf16(s, tmpBf16);
        else ((float*)tmp)[ti] = s;
    }
}

extern "C" __global__ void __launch_bounds__(BLOCK) lora_delta_a_apply_f16act(
    const void* __restrict__ tmp,           // [rows, rank] F32, or BF16 bits when tmpBf16
    const unsigned short* __restrict__ A,   // [outDim, rank] F16 or BF16 bits
    half* __restrict__ y,                   // [rows, outDim] F16, updated in place
    const int outDim,
    const int rank,
    const int rows,
    const float scale,
    const int tmpBf16,
    const int factorBf16)
{
    const int m = blockIdx.x * BLOCK + threadIdx.x;
    const int64_t t0 = (int64_t)blockIdx.y * ROWS;
    if (m >= outDim) return;
    const size_t aRow = (size_t)m * (size_t)rank;

    float acc[ROWS];
#pragma unroll
    for (int j = 0; j < ROWS; j++) acc[j] = 0.0f;

    for (int r = 0; r < rank; r++)
    {
        const float av = factor_f32(A, aRow + (size_t)r, factorBf16);
#pragma unroll
        for (int j = 0; j < ROWS; j++)
            if (t0 + j < rows)
            {
                const size_t ti = (size_t)(t0 + j) * (size_t)rank + (size_t)r;
                const float tv = tmpBf16 ? __uint_as_float(((unsigned int)((const unsigned short*)tmp)[ti]) << 16) : ((const float*)tmp)[ti];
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
