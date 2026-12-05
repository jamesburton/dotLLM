// MoE grouped decode GEMV, one warp per output row, F32 activations (#2239).
//
// For each of the K_active experts selected for one decode token:
//   y[e * M + m] = sum_k W_e[m, k] * x[e * x_stride + k]        m in [0, M)
// x_stride = 0: every expert reads the same input row (the gate / up projections of the shared hidden vector);
// x_stride = K: expert e reads its own row (the down projection of its SwiGLU output). W_e comes from a device array of
// K_active weight pointers, so the routing never has to come back to the host (the pointers are built on the device by
// moe_build_grouped_ptrs from the top-k ids, #1182). This is the K-quant / IQ4_XS / Q8_0 counterpart of
// moe_grouped_gemv_q4_1_f32_xe (#1172), which until now made the device-routed decode body Q4_1-only.
//
// Why a new body instead of the moe_grouped_gemv_*_f16 kernels: those run one 256-thread block per output row and
// stride the threads over 256-element super-blocks, so at K = 512 (a routed down projection) 2 of 256 threads work and
// at K = 2048 8 do. Here a warp owns a row and its 32 lanes split every super-block (8 elements each), like q4_1_row and
// llama.cpp's mul_mat_vec_q: a warp pass reads one contiguous super-block of the row, and the x reads of a pass are
// one contiguous 1 KiB span.
//
// Lane mapping inside a 256-element super-block: sub = lane >> 2 (the 32-element sub-block), p0 = (lane & 3) * 8
// (the lane's 8 consecutive elements of it). Every type's scale / min is per sub-block (Q6_K: per 16 elements, and a
// lane's 8 elements never straddle a 16-element group), so each lane applies one scale.
//
// Weights are read in place from the GGUF blocks (no dequant scratch, no wider copy: CLAUDE.md rule 2). Activations
// are the existing F32 buffers (no new storage, rule 1); accumulation is F32. Requirements: K % 256 == 0.

#include <cuda_fp16.h>
#include <stdint.h>

#define MGW_ROWS_PER_BLOCK 8   // 8 warps = 256 threads, one row each

__device__ __constant__ int8_t mgw_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ float mgw_h2f(const uint8_t* p)
{
    return __half2float(*reinterpret_cast<const half*>(p));
}

// The lane's 8 activations x[p0 .. p0 + 8) of a 32-element sub-block (16-byte aligned: x rows are F32 and p0 % 8 == 0).
__device__ __forceinline__ void mgw_load_x8(const float* xs, float* o)
{
    const float4 a = *reinterpret_cast<const float4*>(xs);
    const float4 b = *reinterpret_cast<const float4*>(xs + 4);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
    o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

// Q4_K / Q5_K 6-bit scale and min of sub-block j (ggml get_scale_min_k4).
__device__ __forceinline__ void mgw_scale_min_k4(int j, const uint8_t* q, int& sc, int& m)
{
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else
    {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

enum MgwType { MGW_Q4_K = 0, MGW_Q5_K = 1, MGW_Q6_K = 2, MGW_IQ4_XS = 3, MGW_Q8_0 = 4 };

template <int QT> struct MgwBlock;
template <> struct MgwBlock<MGW_Q4_K>   { static constexpr int Bytes = 144; };
template <> struct MgwBlock<MGW_Q5_K>   { static constexpr int Bytes = 176; };
template <> struct MgwBlock<MGW_Q6_K>   { static constexpr int Bytes = 210; };
template <> struct MgwBlock<MGW_IQ4_XS> { static constexpr int Bytes = 136; };
template <> struct MgwBlock<MGW_Q8_0>   { static constexpr int Bytes = 272; };   // 8 x block_q8_0 (34 bytes) per 256 elements

// The lane's contribution to one super-block: sum over its 8 elements of w[i] * x[i].
template <int QT>
__device__ __forceinline__ float mgw_lane_dot(const uint8_t* __restrict__ b, const float* __restrict__ xsb, int sub, int p0)
{
    float x[8];
    mgw_load_x8(xsb + sub * 32 + p0, x);

    if constexpr (QT == MGW_Q4_K || QT == MGW_Q5_K)
    {
        // block_q4_K { half d, dmin; u8 scales[12]; u8 qs[128]; }
        // block_q5_K { half d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]; }
        // Sub-block j's element l: qs[(j >> 1) * 32 + l], low nibble for even j, high for odd; Q5_K's fifth bit is
        // bit j of qh[l]. Value = d * sc * q - dmin * m.
        const float d = mgw_h2f(b), dmin = mgw_h2f(b + 2);
        int sc, m;
        mgw_scale_min_k4(sub, b + 4, sc, m);
        const uint8_t* qs = b + (QT == MGW_Q5_K ? 48 : 16) + (sub >> 1) * 32 + p0;
        const int shift = (sub & 1) * 4;
        const uint2 q8 = *reinterpret_cast<const uint2*>(qs);   // 8-byte aligned: block sizes are multiples of 16
        uint2 h8 = make_uint2(0, 0);
        if constexpr (QT == MGW_Q5_K) h8 = *reinterpret_cast<const uint2*>(b + 16 + p0);
        float sqx = 0.0f, sx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const uint32_t qw = i < 4 ? q8.x : q8.y;
            int q = (int)((qw >> (8 * (i & 3) + shift)) & 0x0F);
            if constexpr (QT == MGW_Q5_K)
            {
                const uint32_t hw = i < 4 ? h8.x : h8.y;
                q |= (int)(((hw >> (8 * (i & 3) + sub)) & 1) << 4);
            }
            sqx += (float)q * x[i];
            sx += x[i];
        }
        return d * (float)sc * sqx - dmin * (float)m * sx;
    }
    else if constexpr (QT == MGW_Q6_K)
    {
        // block_q6_K { u8 ql[128]; u8 qh[64]; i8 scales[16]; half d; } (210 bytes: rows are only 2-byte aligned, so
        // byte loads). Sub-block sub = half * 4 + quarter covers elements half * 128 + quarter * 32 + l, l in [0, 32):
        //   ql byte  ql[half * 64 + (quarter & 1) * 32 + l], nibble (quarter >> 1)
        //   qh bits  (qh[half * 32 + l] >> (2 * quarter)) & 3
        //   scale    scales[half * 8 + (l >> 4) + 2 * quarter]
        // q = (ql | qh << 4) - 32, value = d * scale * q (ggml dequantize_row_q6_K).
        const int half_ = sub >> 2, quarter = sub & 3;
        const float d = mgw_h2f(b + 208);
        const float s = d * (float)reinterpret_cast<const int8_t*>(b + 192)[half_ * 8 + (p0 >> 4) + 2 * quarter];
        const uint8_t* ql = b + half_ * 64 + (quarter & 1) * 32 + p0;
        const uint8_t* qh = b + 128 + half_ * 32 + p0;
        const int lshift = (quarter >> 1) * 4, hshift = 2 * quarter;
        float sqx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const int q = (int)(((ql[i] >> lshift) & 0x0F) | (((qh[i] >> hshift) & 3) << 4)) - 32;
            sqx += (float)q * x[i];
        }
        return s * sqx;
    }
    else if constexpr (QT == MGW_IQ4_XS)
    {
        // block_iq4_xs { half d; u16 scales_h; u8 scales_l[4]; u8 qs[128]; } (136 bytes, 8-byte aligned)
        // Sub-block ib: ls = low nibble ib of scales_l | 2 bits ib of scales_h << 4, dl = d * (ls - 32); element j < 16
        // is kvalues[qs[ib * 16 + j] & 15], element j >= 16 is kvalues[qs[ib * 16 + j - 16] >> 4].
        const float d = mgw_h2f(b);
        const int scales_h = (int)b[2] | ((int)b[3] << 8);
        const int ls = ((b[4 + (sub >> 1)] >> (4 * (sub & 1))) & 0x0F) | (((scales_h >> (2 * sub)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        const uint2 q8 = *reinterpret_cast<const uint2*>(b + 8 + sub * 16 + (p0 & 15));
        const int shift = p0 >= 16 ? 4 : 0;
        float sqx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const uint32_t qw = i < 4 ? q8.x : q8.y;
            sqx += (float)mgw_kvalues_iq4nl[(qw >> (8 * (i & 3) + shift)) & 0x0F] * x[i];
        }
        return dl * sqx;
    }
    else   // MGW_Q8_0
    {
        // block_q8_0 { half d; i8 qs[32]; } (34 bytes: 2-byte aligned, byte loads). Sub-block sub is block sub of the
        // 256-element span.
        const uint8_t* blk = b + sub * 34;
        const float d = mgw_h2f(blk);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2) + p0;
        float sqx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++) sqx += (float)qs[i] * x[i];
        return d * sqx;
    }
}

template <int QT>
__device__ __forceinline__ void mgw_row(const uint8_t* __restrict__ weight, const float* __restrict__ x,
    float* __restrict__ y, int row, int K)
{
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 2, p0 = (lane & 3) * 8;
    const int sbs = K >> 8;
    const uint8_t* w_row = weight + (size_t)row * sbs * MgwBlock<QT>::Bytes;
    float acc = 0.0f;
    for (int sb = 0; sb < sbs; sb++)
        acc += mgw_lane_dot<QT>(w_row + (size_t)sb * MgwBlock<QT>::Bytes, x + sb * 256, sub, p0);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, off);
    if (lane == 0) y[row] = acc;
}

// Grid: (ceil(M / 8), K_active). Block: 256.
#define MGW_KERNEL(name, QT)                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) name(                                                     \
        const float* __restrict__ x, const long long x_stride, const uint8_t* const* __restrict__ weights,      \
        float* __restrict__ y, const int M, const int K, const int K_active)                                    \
    {                                                                                                           \
        const int e = blockIdx.y;                                                                               \
        const int row = blockIdx.x * MGW_ROWS_PER_BLOCK + (threadIdx.x >> 5);                                   \
        if (e >= K_active || row >= M) return;                                                                  \
        mgw_row<QT>(weights[e], x + (size_t)e * x_stride, y + (size_t)e * M, row, K);                           \
    }

MGW_KERNEL(moe_grouped_gemv_q4_k_f32w, MGW_Q4_K)
MGW_KERNEL(moe_grouped_gemv_q5_k_f32w, MGW_Q5_K)
MGW_KERNEL(moe_grouped_gemv_q6_k_f32w, MGW_Q6_K)
MGW_KERNEL(moe_grouped_gemv_iq4_xs_f32w, MGW_IQ4_XS)
MGW_KERNEL(moe_grouped_gemv_q8_0_f32w, MGW_Q8_0)
