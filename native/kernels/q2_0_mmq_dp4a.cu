// Issue #2079 - upstream ggml Q2_0 PREFILL GEMM (MMQ, dp4a): y[s, row] = W[row, :] . x[s, :] for S > 8 token
// columns, with the weights read IN PLACE from the raw GGUF blocks and decoded in registers. Replaces the
// bounded dequant-to-F16 + cuBLAS expansion #2074 shipped (up to n*k*2 bytes of F16 scratch per projection,
// a CLAUDE.md rule-2 gap).
//
// Q2_0 block (64 elements, 18 bytes) = fp16 d + qs[16]; element j = code (qs[j/4] >> 2*(j%4)) & 3;
// value = d * (code - 1). A little-endian 32-bit word of qs covers 16 elements with element 4j+i at bit 8j+2i,
// so (w >> 2i) & 0x03030303 is byte j = code of element 4j+i - EXACTLY the pairing of the permuted activation
// layout pq2_0_dp4a_quantize_x produces (element 16c+4j+i at byte 16c+4i+j, an int2 { bits(d), sum q } per 32).
// So this kernel consumes the SAME activation scratch as the PQ2_0 MMQ (pq2_0_mmq_dp4a.cu - read its header
// for the tile rationale, grid order and the magic-number int->float) and has the CPU W2A8 numerics:
//     sum (code-1)*q = dp4a-sum(code, q) - sum q     (the "- sum q" seeded free into the dp4a chain)
// per 32-element activation block, then acc = fmaf(i2f(isum), dx * dw, acc).
//
// Differences from the PQ2_0 kernel, all in the weight staging:
//   * the weights are NOT repacked: raw 18-byte blocks, row stride (k/64)*18, read in place. 18 B is only 2-byte
//     aligned (block b starts at 18b), so staging uses 16-bit loads and assembles the 4 code words in registers;
//   * one fp16 scale per 64 elements (the PQ2_0 group is 128), so a staged step is one block = two 32-element
//     activation blocks, both scaled by the same dw.
// Tails: n % BM and S % BN allowed. Row tails clamp loads to row n-1 and mask the store; dead columns stage zeros
// with d = 0, sum = 0. No early return before a __syncthreads. Contract: k % 64 == 0, xq/xmeta 16-byte aligned.
//
// Build: nvcc -ptx -arch=compute_75 -o native/ptx/q2_0_mmq_dp4a.ptx native/kernels/q2_0_mmq_dp4a.cu

#include <cuda_fp16.h>
#include <stdint.h>

#define Q2M_BLOCK     64                // Q2_0 block (one fp16 scale)
#define Q2M_BYTES     18                // bytes per Q2_0 block
#define Q2M_QBLOCK    32                // activation quant block
#define Q2M_THREADS   256
#define Q2M_THREADS_M 32

#ifndef Q2M_MAGIC_I2F
#define Q2M_MAGIC_I2F 1
#endif

__device__ __forceinline__ float q2m_i2f(int v)
{
#if Q2M_MAGIC_I2F
    return __int_as_float(0x4B400000 + v) - 12582912.0f;   // exact for |v| < 2^22 (block dots <= 8128 = 32 * 2 * 127)
#else
    return __int2float_rn(v);
#endif
}

template <int BN, int TN, int TM>
__device__ __forceinline__ void q2_0_mmq_dp4a_body(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq,
    const int2*    __restrict__ xmeta,
    float*         __restrict__ y,
    const int n, const int k, const int columns)
{
    constexpr int BM = Q2M_THREADS_M * TM;

    // wsm transposed to [block-half][row] so a warp's 32 consecutive rows read 32 consecutive uint2: conflict-free.
    __shared__ uint2 wsm[2][BM];
    __shared__ float wscale[BM];
    __shared__ uint4 xsm[BN][4];        // 64 int8 per column = 4 uint4
    __shared__ float xd[BN][2];
    __shared__ int   xs[BN][2];

    const int tid  = threadIdx.x;
    const int tIdM = tid & (Q2M_THREADS_M - 1);
    const int tIdN = tid / Q2M_THREADS_M;
    const int rowBase  = blockIdx.y * BM;
    const int colBase  = blockIdx.x * BN;
    const int colLocal = tIdN * TN;

    const int bpr  = k / Q2M_BLOCK;     // Q2_0 blocks per weight row
    const int qbpr = k / Q2M_QBLOCK;    // activation blocks per column

    float acc[TM][TN];
    #pragma unroll
    for (int r = 0; r < TM; r++)
        #pragma unroll
        for (int c = 0; c < TN; c++) acc[r][c] = 0.0f;

    for (int g = 0; g < bpr; g++)
    {
        // ── stage one 64-element block ──
        // 4 threads per row; thread t assembles code word t (elements 16t..16t+15) from two 16-bit loads.
        // Code word t belongs to activation block t>>1, as word (t&1) of that block's uint2.
        for (int i = tid; i < BM * 4; i += Q2M_THREADS)
        {
            const int r = i >> 2, t = i & 3;
            const int rowG = min(rowBase + r, n - 1);                 // clamped: tail rows are never stored
            const unsigned short* hp = reinterpret_cast<const unsigned short*>(
                weight + ((size_t)rowG * bpr + g) * Q2M_BYTES);
            const unsigned lo = __ldg(hp + 1 + 2 * t), hi = __ldg(hp + 2 + 2 * t);
            unsigned* dst = reinterpret_cast<unsigned*>(&wsm[t >> 1][r]);
            dst[t & 1] = lo | (hi << 16);
        }
        for (int i = tid; i < BM; i += Q2M_THREADS)
        {
            const int rowG = min(rowBase + i, n - 1);
            wscale[i] = __half2float(__ldg(reinterpret_cast<const half*>(
                weight + ((size_t)rowG * bpr + g) * Q2M_BYTES)));
        }
        for (int i = tid; i < BN * 4; i += Q2M_THREADS)
        {
            const int c = i >> 2, w = i & 3;
            const int colG = colBase + c;
            xsm[c][w] = colG < columns
                ? __ldg(reinterpret_cast<const uint4*>(xq + (size_t)colG * k + (size_t)g * Q2M_BLOCK + (size_t)16 * w))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        for (int i = tid; i < BN * 2; i += Q2M_THREADS)
        {
            const int c = i >> 1, b = i & 1;
            const int colG = colBase + c;
            const int2 md = colG < columns ? __ldg(xmeta + (size_t)colG * qbpr + (size_t)g * 2 + b) : make_int2(0, 0);
            xd[c][b] = __int_as_float(md.x);
            xs[c][b] = md.y;
        }
        __syncthreads();

        float ws[TM];
        #pragma unroll
        for (int r = 0; r < TM; r++) ws[r] = wscale[tIdM + Q2M_THREADS_M * r];

        #pragma unroll
        for (int b = 0; b < 2; b++)
        {
            uint4 a0[TN], a1[TN];
            float d[TN];
            int   xsum[TN];
            #pragma unroll
            for (int c = 0; c < TN; c++)
            {
                a0[c] = xsm[colLocal + c][2 * b];
                a1[c] = xsm[colLocal + c][2 * b + 1];
                d[c] = xd[colLocal + c][b];
                xsum[c] = xs[colLocal + c][b];
            }
            #pragma unroll
            for (int r = 0; r < TM; r++)
            {
                const uint2 cw = wsm[b][tIdM + Q2M_THREADS_M * r];
                int wp[8];
                #pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    wp[i]     = (int)((cw.x >> (2 * i)) & 0x03030303u);
                    wp[4 + i] = (int)((cw.y >> (2 * i)) & 0x03030303u);
                }
                #pragma unroll
                for (int c = 0; c < TN; c++)
                {
                    int isum = -xsum[c];
                    isum = __dp4a(wp[0], (int)a0[c].x, isum);
                    isum = __dp4a(wp[1], (int)a0[c].y, isum);
                    isum = __dp4a(wp[2], (int)a0[c].z, isum);
                    isum = __dp4a(wp[3], (int)a0[c].w, isum);
                    isum = __dp4a(wp[4], (int)a1[c].x, isum);
                    isum = __dp4a(wp[5], (int)a1[c].y, isum);
                    isum = __dp4a(wp[6], (int)a1[c].z, isum);
                    isum = __dp4a(wp[7], (int)a1[c].w, isum);
                    acc[r][c] = fmaf(q2m_i2f(isum), d[c] * ws[r], acc[r][c]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < TM; r++)
    {
        const int row = rowBase + tIdM + Q2M_THREADS_M * r;
        if (row >= n) continue;
        #pragma unroll
        for (int c = 0; c < TN; c++)
        {
            const int col = colBase + colLocal + c;
            if (col < columns) y[(size_t)col * n + row] = acc[r][c];
        }
    }
}

#define Q2M_DEFINE_ENTRY(NAME_, BN_, TN_, TM_)                                         \
    extern "C" __global__ void __launch_bounds__(Q2M_THREADS, 2) NAME_(                \
        const uint8_t* __restrict__ weight, const int8_t* __restrict__ xq,             \
        const int2* __restrict__ xmeta, float* __restrict__ y,                         \
        const int n, const int k, const int columns)                                   \
    { q2_0_mmq_dp4a_body<BN_, TN_, TM_>(weight, xq, xmeta, y, n, k, columns); }

Q2M_DEFINE_ENTRY(q2_0_mmq_dp4a_f32y_bn32, 32, 4, 4)   // BM=128, BN=32
Q2M_DEFINE_ENTRY(q2_0_mmq_dp4a_f32y_bn16, 16, 2, 8)   // BM=256, BN=16 (S <= 16)
