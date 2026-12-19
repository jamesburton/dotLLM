// Issue #2292 step 3 - MoE expert PREFILL GEMM on int8 tensor cores that reads Q4_K / Q5_K / Q6_K / IQ4_XS expert blocks IN PLACE.
//
// Replaces the per-expert, per-projection fallback of CudaMoeFfn.ProjectF32OrQuant (dequant the whole M x K expert matrix to F16 scratch,
// widen it to F32 scratch, cuBLAS F32 GEMM): CLAUDE.md rule 2. Here the weight blocks are decoded into shared memory as int8 values inside
// the tile load (the llama.cpp mmq.cu scheme: load_tiles_* then mma), the activations are quantized to 8 bits per 32 values (q8, the
// Q8_1 contract of quantize_x.cu: d = amax / 127, q = rne(x / d)), and the products accumulate in int32 per k16 step, then in F32.
//
// One launch covers a GROUP of up to MOE_MMQ_MAX_EXPERTS experts of one bucketed wave: blockIdx.z = expert of the group, blockIdx.y =
// token tile of that expert, blockIdx.x = output-row tile. An expert's rows are a contiguous range of the gathered buffer (the bucketed
// body's layout), given by rowStart[]; tiles past an expert's rows return at once.
//
// y[(rowStart[z] + t) * M + r] = sum_k W_z[r, k] * x[rowStart[z] + t, k]        (F32 out, row stride M; same layout as the fallback)
//
// Weight decode (ggml dequantize_row_* in ggml-quants.c; in-repo authority native/kernels/dequant.cu / dequant_iquants.cu):
//   Q4_K  w = d*sc_j*q - dmin*m_j,  q in 0..15,  8 sub-blocks of 32, 6-bit sc/m (get_scale_min_k4)
//   Q5_K  same with a fifth bit from qh,  q in 0..31
//   Q6_K  w = d*sc_s*(q - 32), q in 0..63, 16 sub-blocks of 16, int8 sc   -> staged as the signed value q - 32
//   IQ4_XS w = d*(ls_j - 32)*kvalues_iq4nl[q], 8 sub-blocks of 32           -> staged as the signed table value
//   Q8_0  w = d_j*q, q int8, blocks of 32 (8 per 256-value step; K % 256 == 0)
// so per 32 elements:  sum w*x = S16a*(dot16a) + S16b*(dot16b) - MIN32 * sum(x),  with sum(x) = dx * sum(qx) exact in int.
//
// Activation meta per 32 values is { half dx, int16 sum(qx) } in one 32-bit word: the integer sum is exact and cannot overflow F16 the way a
// stored d*sum would on large SwiGLU outputs (see q4_1_gemv.cu's header).
//
// Tile: 128 threads = 4 warps, 2 (rows) x 2 (tokens); block tile BM = 64 rows x BN = 32 tokens; warp tile 32 x 16 = 2 x 2 mma tiles of
// m16n8k16. K is consumed one 256-value super-block per step (K % 256 == 0). Shared-memory word strides of 68 make the fragment reads
// conflict-free (gid*68 + tig is a bank permutation for gid 0..7, tig 0..3).
// mma.sync .s8 m16n8k16 needs sm_80+: built at compute_86 (ARCH_86 list) and host-gated on the module loading.

#include <cuda_fp16.h>
#include <stdint.h>

#define MOE_MMQ_MAX_EXPERTS 16
#define MMQ_BM 64
#define MMQ_BN 32
#define MMQ_THREADS 128
#define MMQ_WSTRIDE 68     // u32 words per staged row (64 data + 4 pad)

#define MQT_Q4_K 0
#define MQT_Q5_K 1
#define MQT_Q6_K 2
#define MQT_IQ4_XS 3
#define MQT_Q8_0 4       // 8 blocks of 34 bytes (f16 d + 32 int8) per 256 values

struct MoeMmqGroup
{
    unsigned long long w[MOE_MMQ_MAX_EXPERTS];   // expert weight base, row-major [M, K/256] super-blocks
    int rowStart[MOE_MMQ_MAX_EXPERTS + 1];       // gathered-row range of expert z: [rowStart[z], rowStart[z+1])
};

__device__ __constant__ int8_t mmq_kvalues_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

__device__ __forceinline__ void mmq_mma16(int (&c)[4], unsigned a0, unsigned a1, unsigned b0)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// The same m16n8k16 s8 product without tensor cores: each lane gathers its row of A and column of B from the 4 lanes of its quad holding them
// (fragment layout: a0 = row gid, k 4*tig..4*tig+3; a1 = row gid+8; b0 = column gid, k 4*tig..; c0/c1 = row gid, columns 2*tig, 2*tig+1;
// c2/c3 = row gid+8) and sums with dp4a. Bit-identical int32 result. The *_dp4a entry points use it: devices or translation layers (ZLUDA)
// where mma.sync does not compile still read the blocks in place, and it lets the decode be validated where tensor cores cannot run.
__device__ __forceinline__ void mmq_mma16_dp4a(int (&c)[4], unsigned a0, unsigned a1, unsigned b0)
{
    const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
    #pragma unroll
    for (int t = 0; t < 4; t++)
    {
        const int A0 = (int)__shfl_sync(0xFFFFFFFFu, a0, gid * 4 + t);
        const int A1 = (int)__shfl_sync(0xFFFFFFFFu, a1, gid * 4 + t);
        const int B0 = (int)__shfl_sync(0xFFFFFFFFu, b0, (2 * tig) * 4 + t);
        const int B1 = (int)__shfl_sync(0xFFFFFFFFu, b0, (2 * tig + 1) * 4 + t);
        c[0] = __dp4a(A0, B0, c[0]);
        c[1] = __dp4a(A0, B1, c[1]);
        c[2] = __dp4a(A1, B0, c[2]);
        c[3] = __dp4a(A1, B1, c[3]);
    }
}

// 32-bit little-endian word from a 2-byte-aligned address (every block size here is even, but not every block start is 4-aligned).
__device__ __forceinline__ unsigned mmq_u32(const uint8_t* p)
{
    const unsigned short* q = reinterpret_cast<const unsigned short*>(p);
    return (unsigned)__ldg(q) | ((unsigned)__ldg(q + 1) << 16);
}

__device__ __forceinline__ float mmq_f16(const uint8_t* p)
{
    return __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(p))));
}

// ggml get_scale_min_k4.
__device__ __forceinline__ void mmq_scale_min_k4(int j, const uint8_t* q, int& sc, int& m)
{
    if (j < 4) { sc = __ldg(q + j) & 63; m = __ldg(q + j + 4) & 63; }
    else
    {
        sc = (__ldg(q + j + 4) & 0xF) | ((__ldg(q + j - 4) >> 6) << 4);
        m = (__ldg(q + j + 4) >> 4) | ((__ldg(q + j) >> 6) << 4);
    }
}

__device__ __forceinline__ unsigned mmq_iq4_lut4(unsigned nib4)   // 4 nibbles (one per byte, low 4 bits) -> 4 signed table bytes
{
    unsigned r = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) r |= ((unsigned)(uint8_t)mmq_kvalues_iq4nl[(nib4 >> (8 * i)) & 0xF]) << (8 * i);
    return r;
}

// Test mutants (0 in production): passed as a kernel argument so a test can show the parity gate catches each class of decode mistake.
#define MMQ_MUT_NONE 0
#define MMQ_MUT_DROP_MIN 1      // Q4_K / Q5_K: the dmin*m term is dropped
#define MMQ_MUT_DROP_QH 2       // Q5_K: the fifth bit is dropped
#define MMQ_MUT_NO_OFFSET 3     // Q6_K: the -32 is not applied (staged as q, not q - 32)
#define MMQ_MUT_IQ4_SCALE 4     // IQ4_XS: sub-block j uses the scale of sub-block j ^ 1
#define MMQ_MUT_Q8_SCALE 5      // Q8_0: block j uses the scale of block j ^ 1

// Stages half `h` (elements [128h, 128h + 128)) of super-block `sb` of weight row `wrow` into the row's 64 words and its scales.
// sc16[16]: scale per 16 values; mn32[8]: min per 32 values (0 for the symmetric types).
template <int QT>
__device__ __forceinline__ void mmq_stage_row(const uint8_t* __restrict__ blk, int h, unsigned* __restrict__ dst,
                                              float* __restrict__ sc16, float* __restrict__ mn32, int mut)
{
    if (QT == MQT_Q4_K || QT == MQT_Q5_K)
    {
        const float d = mmq_f16(blk), dmin = mmq_f16(blk + 2);
        const uint8_t* sc = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = QT == MQT_Q4_K ? blk + 16 : blk + 48;
        #pragma unroll
        for (int pp = 0; pp < 2; pp++)
        {
            const int p = 2 * h + pp;          // pair: sub-blocks 2p (low nibbles) and 2p+1 (high nibbles), elements [64p, 64p + 64)
            int s0, m0, s1, m1;
            mmq_scale_min_k4(2 * p, sc, s0, m0);
            mmq_scale_min_k4(2 * p + 1, sc, s1, m1);
            sc16[4 * p + 0] = sc16[4 * p + 1] = d * (float)s0;
            sc16[4 * p + 2] = sc16[4 * p + 3] = d * (float)s1;
            const bool dropMin = mut == MMQ_MUT_DROP_MIN;
            mn32[2 * p] = dropMin ? 0.0f : dmin * (float)m0;
            mn32[2 * p + 1] = dropMin ? 0.0f : dmin * (float)m1;
            #pragma unroll
            for (int j = 0; j < 32; j += 4)
            {
                const unsigned q = mmq_u32(qs + 32 * p + j);
                unsigned lo = q & 0x0F0F0F0Fu, hi = (q >> 4) & 0x0F0F0F0Fu;
                if (QT == MQT_Q5_K && mut != MMQ_MUT_DROP_QH)
                {
                    const unsigned b = mmq_u32(qh + j);
                    lo |= ((b >> (2 * p)) & 0x01010101u) << 4;
                    hi |= ((b >> (2 * p + 1)) & 0x01010101u) << 4;
                }
                dst[16 * p + j / 4] = lo;          // elements 64p + j .. +3
                dst[16 * p + 8 + j / 4] = hi;      // elements 64p + 32 + j .. +3
            }
        }
    }
    else if (QT == MQT_Q6_K)
    {
        const uint8_t* ql = blk + 64 * h;
        const uint8_t* qh = blk + 128 + 32 * h;
        const int8_t* scs = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = mmq_f16(blk + 208);
        #pragma unroll
        for (int i = 0; i < 8; i++) sc16[8 * h + i] = d * (float)__ldg(scs + 8 * h + i);
        #pragma unroll
        for (int i = 0; i < 4; i++) { mn32[4 * h + i] = 0.0f; }
        const unsigned off = mut == MMQ_MUT_NO_OFFSET ? 0u : 0x20202020u;
        #pragma unroll
        for (int l = 0; l < 32; l += 4)
        {
            const unsigned a = mmq_u32(ql + l), b = mmq_u32(ql + l + 32), c = mmq_u32(qh + l);
            const unsigned q0 = (a & 0x0F0F0F0Fu) | ((c & 0x03030303u) << 4);
            const unsigned q1 = (b & 0x0F0F0F0Fu) | (((c >> 2) & 0x03030303u) << 4);
            const unsigned q2 = ((a >> 4) & 0x0F0F0F0Fu) | (((c >> 4) & 0x03030303u) << 4);
            const unsigned q3 = ((b >> 4) & 0x0F0F0F0Fu) | (((c >> 6) & 0x03030303u) << 4);
            dst[32 * h + 0 + l / 4] = __vsub4(q0, off);    // element 128h + l (group 0)
            dst[32 * h + 8 + l / 4] = __vsub4(q1, off);    // + 32 (group 1)
            dst[32 * h + 16 + l / 4] = __vsub4(q2, off);   // + 64 (group 2)
            dst[32 * h + 24 + l / 4] = __vsub4(q3, off);   // + 96 (group 3)
        }
    }
    else if (QT == MQT_Q8_0)
    {
        #pragma unroll
        for (int jj = 0; jj < 4; jj++)
        {
            const int ib = 4 * h + jj;
            const uint8_t* b = blk + 34 * ib;
            const float d = mmq_f16(blk + 34 * (mut == MMQ_MUT_Q8_SCALE ? (ib ^ 1) : ib));
            sc16[2 * ib] = sc16[2 * ib + 1] = d;
            mn32[ib] = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; w++) dst[8 * ib + w] = mmq_u32(b + 2 + 4 * w);
        }
    }
    else   // IQ4_XS
    {
        const float d = mmq_f16(blk);
        const unsigned sh = (unsigned)__ldg(reinterpret_cast<const unsigned short*>(blk + 2));
        const uint8_t* sl = blk + 4;
        const uint8_t* qs = blk + 8;
        #pragma unroll
        for (int jj = 0; jj < 4; jj++)
        {
            const int ib = 4 * h + jj;
            const int sib = mut == MMQ_MUT_IQ4_SCALE ? (ib ^ 1) : ib;
            const int ls = ((__ldg(sl + (sib >> 1)) >> (4 * (sib & 1))) & 0xF) | (((sh >> (2 * sib)) & 3) << 4);
            sc16[2 * ib] = sc16[2 * ib + 1] = d * (float)(ls - 32);
            mn32[ib] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; j += 4)
            {
                const unsigned q = mmq_u32(qs + 16 * ib + j);
                dst[8 * ib + j / 4] = mmq_iq4_lut4(q & 0x0F0F0F0Fu);              // elements 32ib + j .. +3
                dst[8 * ib + 4 + j / 4] = mmq_iq4_lut4((q >> 4) & 0x0F0F0F0Fu);   // elements 32ib + 16 + j .. +3
            }
        }
    }
}

template <int QT, int BLOCK_BYTES, bool DP4A>
__device__ __forceinline__ void moe_mmq_body(const MoeMmqGroup& g, const int8_t* __restrict__ xq, const unsigned* __restrict__ xmeta,
                                             float* __restrict__ y, const int M, const int K, const int mut)
{
    __shared__ __align__(16) unsigned As[MMQ_BM * MMQ_WSTRIDE];
    __shared__ __align__(16) unsigned Bs[MMQ_BN * MMQ_WSTRIDE];
    __shared__ float wsc[MMQ_BM][16];
    __shared__ float wmn[MMQ_BM][8];
    __shared__ float xd[MMQ_BN][8];
    __shared__ float xs[MMQ_BN][8];

    const int z = blockIdx.z;
    const int rs = g.rowStart[z], cnt = g.rowStart[z + 1] - rs;
    const int colBase = blockIdx.y * MMQ_BN;
    if (colBase >= cnt) return;
    const int rowBase = blockIdx.x * MMQ_BM;
    const int r0g = g.rowStart[0];                  // xq / xmeta hold the group's rows from rowStart[0]
    const uint8_t* __restrict__ W = reinterpret_cast<const uint8_t*>(g.w[z]);

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp & 1, wn = warp >> 1;
    const int spr = K >> 8;                          // super-blocks per weight row
    const int qpr = K >> 5;                          // activation meta words per row

    // Staging roles: weights 64 rows x 2 halves (thread = row, half); activations 32 tokens x 4 quarters of 64 bytes; meta 32 x 8 words.
    const int wRow = tid >> 1, wHalf = tid & 1;
    const int wRowG = min(rowBase + wRow, M - 1);
    const int xCol = tid >> 2, xQ = tid & 3;
    const bool xLive = colBase + xCol < cnt;
    const size_t xRow = (size_t)(rs - r0g + colBase + xCol);

    float acc[2][2][4];
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int ni = 0; ni < 2; ni++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[mi][ni][e] = 0.0f;

    for (int sb = 0; sb < spr; sb++)
    {
        mmq_stage_row<QT>(W + ((size_t)wRowG * spr + sb) * BLOCK_BYTES, wHalf, &As[wRow * MMQ_WSTRIDE],
                          &wsc[wRow][0], &wmn[wRow][0], mut);
        {
            const uint4* src = reinterpret_cast<const uint4*>(xq + xRow * K + (size_t)sb * 256 + 64 * xQ);
            #pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const uint4 v = xLive ? __ldg(src + i) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&Bs[xCol * MMQ_WSTRIDE + 16 * xQ + 4 * i]) = v;
            }
            #pragma unroll
            for (int i = 0; i < 2; i++)
            {
                const int j = 2 * xQ + i;
                const unsigned m = xLive ? __ldg(xmeta + xRow * qpr + (size_t)sb * 8 + j) : 0u;
                const float dx = __half2float(__ushort_as_half((unsigned short)(m & 0xFFFFu)));
                xd[xCol][j] = dx;
                xs[xCol][j] = dx * (float)(short)(m >> 16);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 8; j++)              // 32-value sub-blocks
        {
            int ci[2][2][2][4];                  // [half][mi][ni][e]
            #pragma unroll
            for (int hh = 0; hh < 2; hh++)
            {
                const int kw = 8 * j + 4 * hh;   // word offset of this k16 step
                unsigned af[2][2], bf[2];
                #pragma unroll
                for (int mi = 0; mi < 2; mi++)
                {
                    const int r = wm * 32 + mi * 16 + gid;
                    af[mi][0] = As[r * MMQ_WSTRIDE + kw + tig];
                    af[mi][1] = As[(r + 8) * MMQ_WSTRIDE + kw + tig];
                }
                #pragma unroll
                for (int ni = 0; ni < 2; ni++)
                    bf[ni] = Bs[(wn * 16 + ni * 8 + gid) * MMQ_WSTRIDE + kw + tig];
                #pragma unroll
                for (int mi = 0; mi < 2; mi++)
                    #pragma unroll
                    for (int ni = 0; ni < 2; ni++)
                    {
                        int c[4] = { 0, 0, 0, 0 };
                        if (DP4A) mmq_mma16_dp4a(c, af[mi][0], af[mi][1], bf[ni]);
                        else mmq_mma16(c, af[mi][0], af[mi][1], bf[ni]);
                        #pragma unroll
                        for (int e = 0; e < 4; e++) ci[hh][mi][ni][e] = c[e];
                    }
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
            {
                const int rA = wm * 32 + mi * 16 + gid, rB = rA + 8;
                const float sA0 = wsc[rA][2 * j], sA1 = wsc[rA][2 * j + 1], sB0 = wsc[rB][2 * j], sB1 = wsc[rB][2 * j + 1];
                const float mA = wmn[rA][j], mB = wmn[rB][j];
                #pragma unroll
                for (int ni = 0; ni < 2; ni++)
                {
                    const int cA = wn * 16 + ni * 8 + 2 * tig, cB = cA + 1;
                    const float dA = xd[cA][j], dB = xd[cB][j], tA = xs[cA][j], tB = xs[cB][j];
                    // (c_lo * s_lo + c_hi * s_hi) * dx - min * sum(x); for the per-32 types s_lo == s_hi.
                    acc[mi][ni][0] += ((float)ci[0][mi][ni][0] * sA0 + (float)ci[1][mi][ni][0] * sA1) * dA - mA * tA;
                    acc[mi][ni][1] += ((float)ci[0][mi][ni][1] * sA0 + (float)ci[1][mi][ni][1] * sA1) * dB - mA * tB;
                    acc[mi][ni][2] += ((float)ci[0][mi][ni][2] * sB0 + (float)ci[1][mi][ni][2] * sB1) * dA - mB * tA;
                    acc[mi][ni][3] += ((float)ci[0][mi][ni][3] * sB0 + (float)ci[1][mi][ni][3] * sB1) * dB - mB * tB;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
        #pragma unroll
        for (int ni = 0; ni < 2; ni++)
            #pragma unroll
            for (int e = 0; e < 4; e++)
            {
                const int row = rowBase + wm * 32 + mi * 16 + gid + (e >= 2 ? 8 : 0);
                const int col = colBase + wn * 16 + ni * 8 + 2 * tig + (e & 1);
                if (row < M && col < cnt) y[(size_t)(rs + col) * M + row] = acc[mi][ni][e];
            }
}

#define MOE_MMQ_ENTRY(name, QT, BYTES, DP4A)                                                                                        \
    extern "C" __global__ void __launch_bounds__(MMQ_THREADS) name(                                                                 \
        const MoeMmqGroup g, const int8_t* __restrict__ xq, const unsigned* __restrict__ xmeta, float* __restrict__ y,             \
        const int M, const int K, const int mut)                                                                                    \
    {                                                                                                                               \
        moe_mmq_body<QT, BYTES, DP4A>(g, xq, xmeta, y, M, K, mut);                                                                  \
    }

MOE_MMQ_ENTRY(moe_mmq_q4_k_f32, MQT_Q4_K, 144, false)
MOE_MMQ_ENTRY(moe_mmq_q5_k_f32, MQT_Q5_K, 176, false)
MOE_MMQ_ENTRY(moe_mmq_q6_k_f32, MQT_Q6_K, 210, false)
MOE_MMQ_ENTRY(moe_mmq_iq4_xs_f32, MQT_IQ4_XS, 136, false)
MOE_MMQ_ENTRY(moe_mmq_q4_k_f32_dp4a, MQT_Q4_K, 144, true)
MOE_MMQ_ENTRY(moe_mmq_q5_k_f32_dp4a, MQT_Q5_K, 176, true)
MOE_MMQ_ENTRY(moe_mmq_q6_k_f32_dp4a, MQT_Q6_K, 210, true)
MOE_MMQ_ENTRY(moe_mmq_iq4_xs_f32_dp4a, MQT_IQ4_XS, 136, true)
MOE_MMQ_ENTRY(moe_mmq_q8_0_f32, MQT_Q8_0, 272, false)
MOE_MMQ_ENTRY(moe_mmq_q8_0_f32_dp4a, MQT_Q8_0, 272, true)

// Quantizes F32 rows [rows, k] to q8 per 32 values: xq [rows, k] int8, xmeta [rows, k/32] { half d, int16 sum(q) }. One warp per 32 values.
// d = amax / 127 and q = rne(x / d) clamped to +-127, as quantize_x_to_q8_1 (the CPU/Vulkan Q8_1 contract, #1499).
// Grid: (ceil(k / 32 / 8), rows). Block: (32, 8).
extern "C" __global__ void __launch_bounds__(256) moe_mmq_quantize_rows_f32(
    const float* __restrict__ x, int8_t* __restrict__ xq, unsigned* __restrict__ xmeta, const int k)
{
    const int chunks = k >> 5;
    const int chunk = blockIdx.x * 8 + threadIdx.y;
    const int row = blockIdx.y;
    if (chunk >= chunks) return;
    const int lane = threadIdx.x;
    const size_t idx = (size_t)row * k + (size_t)chunk * 32 + lane;
    const float v = x[idx];
    float a = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, o));
    const float d = __fdiv_rn(a, 127.0f);
    const float id = a > 0.0f ? __frcp_rn(d) : 0.0f;
    int q = __float2int_rn(__fmul_rn(v, id));
    q = max(-127, min(127, q));
    xq[idx] = (int8_t)q;
    int s = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    if (lane == 0)
        xmeta[(size_t)row * chunks + chunk] = (unsigned)__half_as_ushort(__float2half_rn(d)) | ((unsigned)(unsigned short)(short)s << 16);
}
