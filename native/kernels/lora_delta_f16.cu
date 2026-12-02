// Fused low-rank LoRA delta over F16 factors (issue #2110), the CUDA analog of the Vulkan lora_delta_*_w16 shaders.
//
//   y[t, :] += scale * A (B x[t, :])      A [out, rank] F16, B [rank, in] F16, x / y / tmp F32
//
// Two launches per site (stream-ordered, graph-capturable, no host sync, no allocation):
//   1. lora_delta_b_reduce_f16: tmp[t, r] = sum_k B[r, k] * x[t, k]      grid (rank, ceil(rows / ROWS)), block 128
//   2. lora_delta_a_apply_f16 : y[t, m]  += scale * sum_r A[m, r] * tmp[t, r]   grid (ceil(out / 128), ceil(rows / ROWS))
// The F16 factors are widened in registers; accumulation is F32 (precision rule 1: no F32 weight expansion, no F16 accumulation
// of a long reduction). The reduction order is fixed (strided partial sums, shuffle tree, shared-memory combine), so a graph
// replay is bit-identical to an eager launch. Any rank works (loops, no static limit). Indexing is size_t / int64 throughout
// (CUDA `long` is 32-bit on Windows). Each block serves ROWS token rows so a factor element is loaded once per ROWS rows.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stddef.h>

#define ROWS 4
#define BLOCK 128

// BF16 storage of the tmp intermediate (issue #2110, the default): round-to-nearest-even of the F32 sum (NaN stays NaN), 2 bytes, widened on read.
// tmpBf16 == 2 is a test mutant: truncation instead of rounding.
__device__ __forceinline__ unsigned short f32_to_bf16_bits(float v, int mode)
{
    if (mode == 2) return (unsigned short)(__float_as_uint(v) >> 16);
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}
__device__ __forceinline__ float bf16_bits_to_f32(unsigned short h) { return __uint_as_float(((unsigned int)h) << 16); }

extern "C" __global__ void __launch_bounds__(BLOCK) lora_delta_b_reduce_f16(
    const float* __restrict__ x,     // [rows, inDim]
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
            if (t0 + j < rows) acc[j] += bv * x[(size_t)(t0 + j) * (size_t)inDim + (size_t)k];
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

extern "C" __global__ void __launch_bounds__(BLOCK) lora_delta_a_apply_f16(
    const void* __restrict__ tmp,    // [rows, rank] F32, or BF16 bits when tmpBf16
    const half* __restrict__ A,      // [outDim, rank]
    float* __restrict__ y,           // [rows, outDim], += in place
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
        if (t0 + j < rows) y[(size_t)(t0 + j) * (size_t)outDim + (size_t)m] += scale * acc[j];
}
