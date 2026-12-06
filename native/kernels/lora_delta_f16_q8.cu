// Fused low-rank LoRA delta over F16 factors with a q8_0 stage-1 intermediate (#2228), sibling of lora_delta_f16.cu.
//
//   y[t, :] += scale * A (B x[t, :])      A [out, rank] F16, B [rank, in] F16, x / y F32, tmp q8_0
//
// The stage-1 tmp[rows, rank] is stored as q8_0 blocks of 32 along the rank (the last block of a row holds rank % 32 values):
// int8 quants plus one F16 scale per block (d = amax / 127, q = round(v * (1 / d)), ties away from zero: ggml quantize_row_q8_0).
// Layout (planar, so every access is naturally aligned and no padding is stored):
//   scales: F16 [rows, nb]    at byte 0, nb = ceil(rank / 32)
//   quants: int8 [rows, rank] at byte roundUp16(rows * nb * 2)
// Total = roundUp16(rows * nb * 2) + rows * rank bytes (a BF16 tmp is rows * rank * 2). No F32 or BF16 copy of the tmp is ever stored: stage 1 reduces into
// registers / shared memory and writes the quantized form; stage 2 widens q * d in registers.
//
// Stage 1 differs from the BF16 kernel in its grid: a q8_0 block spans 32 ranks, so one thread block owns a 32-rank group (4 warps, each warp loops over
// its ranks and reduces over inDim with a lane-strided loop + shuffle tree), then the block quantizes. Fixed reduction order (deterministic, graph-safe).

#include <cuda_fp16.h>
#include <stddef.h>

#define ROWS 4
#define BLOCK 128
#define QK 32

extern "C" __global__ void __launch_bounds__(BLOCK) lora_delta_b_reduce_q8(
    const float* __restrict__ x,     // [rows, inDim]
    const half* __restrict__ B,      // [rank, inDim]
    unsigned char* __restrict__ tmp, // q8_0 planar (see header)
    const int inDim,
    const int rank,
    const int rows,
    const int mutant)                // 0 = none; test mutants: 1 = stored scale is 1.0, 2 = truncate instead of round
{
    const int g = blockIdx.x;
    const int t0 = blockIdx.y * ROWS;
    const int r0 = g * QK;
    const int nr = min(QK, rank - r0);
    const int nb = (rank + QK - 1) / QK;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

    __shared__ float sums[QK][ROWS];
    for (int rr = warp; rr < nr; rr += BLOCK / 32)
    {
        const half* __restrict__ b = B + (size_t)(r0 + rr) * (size_t)inDim;
        float acc[ROWS];
#pragma unroll
        for (int j = 0; j < ROWS; j++) acc[j] = 0.0f;
        for (int k = lane; k < inDim; k += 32)
        {
            const float bv = __half2float(b[k]);
#pragma unroll
            for (int j = 0; j < ROWS; j++)
                if (t0 + j < rows) acc[j] += bv * x[(size_t)(t0 + j) * (size_t)inDim + (size_t)k];
        }
#pragma unroll
        for (int j = 0; j < ROWS; j++)
        {
            float v = acc[j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) sums[rr][j] = v;
        }
    }
    __syncthreads();

    // Warp j quantizes row t0 + j: lane = rank within the group.
    if (warp < ROWS && t0 + warp < rows)
    {
        const int t = t0 + warp;
        const float v = lane < nr ? sums[lane][warp] : 0.0f;
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const size_t qbase = (((size_t)rows * (size_t)nb * 2 + 15) & ~(size_t)15);
        if (lane < nr)
        {
            int q = mutant == 2 ? (int)(v * id) : (int)roundf(v * id);
            q = max(-127, min(127, q));
            ((signed char*)(tmp + qbase))[(size_t)t * (size_t)rank + (size_t)(r0 + lane)] = (signed char)q;
        }
        if (lane == 0)
            ((__half*)tmp)[(size_t)t * (size_t)nb + (size_t)g] = mutant == 1 ? __float2half_rn(1.0f) : __float2half_rn(d);
    }
}

extern "C" __global__ void __launch_bounds__(BLOCK) lora_delta_a_apply_q8(
    const unsigned char* __restrict__ tmp,  // q8_0 planar (see header)
    const half* __restrict__ A,             // [outDim, rank]
    float* __restrict__ y,                  // [rows, outDim], += in place
    const int outDim,
    const int rank,
    const int rows,
    const float scale)
{
    const int m = blockIdx.x * BLOCK + threadIdx.x;
    const int t0 = blockIdx.y * ROWS;
    if (m >= outDim) return;
    const int nb = (rank + QK - 1) / QK;
    const size_t qbase = (((size_t)rows * (size_t)nb * 2 + 15) & ~(size_t)15);
    const signed char* __restrict__ q = (const signed char*)(tmp + qbase);
    const __half* __restrict__ sc = (const __half*)tmp;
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
                const size_t t = (size_t)(t0 + j);
                const float tv = (float)q[t * (size_t)rank + (size_t)r] * __half2float(sc[t * (size_t)nb + (size_t)(r / QK)]);
                acc[j] += av * tv;
            }
    }
#pragma unroll
    for (int j = 0; j < ROWS; j++)
        if (t0 + j < rows) y[(size_t)(t0 + j) * (size_t)outDim + (size_t)m] += scale * acc[j];
}
