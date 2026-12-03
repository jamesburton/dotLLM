// Issue #2079 - upstream ggml Q2_0 PREFILL GEMM on int8 tensor cores: the mma.sync twin of q2_0_mmq_dp4a.cu, and
// the Q2_0 analogue of pq2_0_mmq_mma.cu (read both headers: the K-order argument and the "-1 applied per byte
// with __vsub4 to the A fragment" trick carry over unchanged). Weights are read IN PLACE from the raw 18-byte
// GGUF blocks (no repack, no F16 copy); activations are pq2_0_dp4a_quantize_x's output. Bit-identical to the
// dp4a Q2_0 MMQ (same integer block sums, same per-block fmaf order), only faster.
//
// One Q2_0 block (64 elements) is staged per step = 2 mma K-steps (k32 each), one weight scale per step.
// Block = 256 threads = 8 warps, 4 (rows) x 2 (columns); warp tile 32 x 32 = 2 x 4 mma tiles of 16x8; block tile
// BM = 128 rows x BN = 64 columns. Next block's global loads are issued into registers before the current block
// computes (register double buffering).
// Shared layouts (conflict-free fragment reads):
//   wsm [BM][4] u32 : row r's 4 code words (stride 4: 8 gids -> banks 4*gid..+1, distinct; tig lanes broadcast)
//   xsm [BN][20] u32: column c's 16 permuted words at c*20 (stride 20: gid*20+tig is a bank permutation)
// Contract: k % 64 == 0. mma.sync .s8 needs sm_86+ here: the PTX is built at compute_86 (ARCH_86 list) and host-gated on the module loading.

#include <cuda_fp16.h>
#include <stdint.h>

#define Q2T_BLOCK    64
#define Q2T_BYTES    18
#define Q2T_QBLOCK   32
#define Q2T_BM       128
#define Q2T_BN       64
#define Q2T_THREADS  256
#define Q2T_WSTRIDE  4
#define Q2T_XSTRIDE  20

__device__ __forceinline__ float q2t_i2f(int v)
{
    return __int_as_float(0x4B400000 + v) - 12582912.0f;
}

__device__ __forceinline__ void q2t_mma(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                        unsigned b0, unsigned b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(Q2T_THREADS, 2) q2_0_mmq_mma_f32y(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq,
    const int2*    __restrict__ xmeta,
    float*         __restrict__ y,
    const int n, const int k, const int columns)
{
    __shared__ __align__(16) unsigned wsm[Q2T_BM * Q2T_WSTRIDE];
    __shared__ __align__(16) unsigned xsm[Q2T_BN * Q2T_XSTRIDE];
    __shared__ float wscale[Q2T_BM];
    __shared__ float xd[Q2T_BN][2];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int wm   = warp & 3;
    const int wn   = warp >> 2;

    const int rowBase = blockIdx.y * Q2T_BM;
    const int colBase = blockIdx.x * Q2T_BN;

    const int bpr  = k / Q2T_BLOCK;
    const int qbpr = k / Q2T_QBLOCK;

    // Fixed per-thread staging: weights 128 rows x 2 halves (thread = row, half: 2 code words = 4 halfwords);
    // the scale is loaded by half 0. Activations: 64 cols x 4 uint4 = 256 -> one per thread. Metadata: 64 x 2.
    const int wRow = tid >> 1, wHalf = tid & 1;
    const int wRowG = min(rowBase + wRow, n - 1);
    const int xCol = tid >> 2, xWord = tid & 3;
    const bool xLive = colBase + xCol < columns;
    const int mCol = tid >> 1, mBlk = tid & 1;                       // threads 0..127
    const bool mLive = tid < 128 && colBase + mCol < columns;

    unsigned nw0 = 0, nw1 = 0;
    float ns = 0.0f;
    uint4 nx;
    int2 nm = make_int2(0, 0);
    auto fetch = [&](int g)
    {
        const unsigned short* hp = reinterpret_cast<const unsigned short*>(
            weight + ((size_t)wRowG * bpr + g) * Q2T_BYTES);
        const unsigned h0 = __ldg(hp + 1 + 4 * wHalf), h1 = __ldg(hp + 2 + 4 * wHalf);
        const unsigned h2 = __ldg(hp + 3 + 4 * wHalf), h3 = __ldg(hp + 4 + 4 * wHalf);
        nw0 = h0 | (h1 << 16);
        nw1 = h2 | (h3 << 16);
        if (wHalf == 0) ns = __half2float(__ldg(reinterpret_cast<const half*>(hp)));
        nx = xLive ? __ldg(reinterpret_cast<const uint4*>(
                 xq + (size_t)(colBase + xCol) * k + (size_t)g * Q2T_BLOCK + 16 * xWord))
                   : make_uint4(0u, 0u, 0u, 0u);
        if (tid < 128)
            nm = mLive ? __ldg(xmeta + (size_t)(colBase + mCol) * qbpr + (size_t)g * 2 + mBlk) : make_int2(0, 0);
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[mi][ni][e] = 0.0f;

    fetch(0);
    for (int g = 0; g < bpr; g++)
    {
        wsm[wRow * Q2T_WSTRIDE + 2 * wHalf]     = nw0;
        wsm[wRow * Q2T_WSTRIDE + 2 * wHalf + 1] = nw1;
        if (wHalf == 0) wscale[wRow] = ns;
        *reinterpret_cast<uint4*>(&xsm[xCol * Q2T_XSTRIDE + 4 * xWord]) = nx;
        if (tid < 128) xd[mCol][mBlk] = __int_as_float(nm.x);
        __syncthreads();

        if (g + 1 < bpr) fetch(g + 1);

        float ws[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; mi++)
        {
            ws[mi][0] = wscale[wm * 32 + mi * 16 + gid];
            ws[mi][1] = wscale[wm * 32 + mi * 16 + gid + 8];
        }

        #pragma unroll
        for (int b = 0; b < 2; b++)
        {
            unsigned af[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
            {
                const int r0 = wm * 32 + mi * 16 + gid;
                const uint2 c0 = *reinterpret_cast<const uint2*>(&wsm[r0 * Q2T_WSTRIDE + 2 * b]);
                const uint2 c1 = *reinterpret_cast<const uint2*>(&wsm[(r0 + 8) * Q2T_WSTRIDE + 2 * b]);
                af[mi][0] = __vsub4((c0.x >> (2 * tig)) & 0x03030303u, 0x01010101u);
                af[mi][1] = __vsub4((c1.x >> (2 * tig)) & 0x03030303u, 0x01010101u);
                af[mi][2] = __vsub4((c0.y >> (2 * tig)) & 0x03030303u, 0x01010101u);
                af[mi][3] = __vsub4((c1.y >> (2 * tig)) & 0x03030303u, 0x01010101u);
            }

            #pragma unroll
            for (int ni = 0; ni < 4; ni++)
            {
                const int cl = wn * 32 + ni * 8;
                const unsigned b0 = xsm[(cl + gid) * Q2T_XSTRIDE + 8 * b + tig];
                const unsigned b1 = xsm[(cl + gid) * Q2T_XSTRIDE + 8 * b + 4 + tig];
                const int cA = cl + 2 * tig, cB = cA + 1;
                const float dA = xd[cA][b], dB = xd[cB][b];
                #pragma unroll
                for (int mi = 0; mi < 2; mi++)
                {
                    int c[4] = {0, 0, 0, 0};
                    q2t_mma(c, af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1);
                    acc[mi][ni][0] = fmaf(q2t_i2f(c[0]), dA * ws[mi][0], acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(q2t_i2f(c[1]), dB * ws[mi][0], acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(q2t_i2f(c[2]), dA * ws[mi][1], acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(q2t_i2f(c[3]), dB * ws[mi][1], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int ni = 0; ni < 4; ni++)
            #pragma unroll
            for (int e = 0; e < 4; e++)
            {
                const int row = rowBase + wm * 32 + mi * 16 + gid + (e >= 2 ? 8 : 0);
                const int col = colBase + wn * 32 + ni * 8 + 2 * tig + (e & 1);
                if (row < n && col < columns) y[(size_t)col * n + row] = acc[mi][ni][e];
            }
}
