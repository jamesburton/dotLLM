// MMQ-style fused dequant+matmul GEMV kernels.
// Input activation x is quantized on-the-fly to INT8 with a per-32-element FP16 scale,
// matching the Q4_K sub-block layout. Dot products use __dp4a (4× INT8×INT8 multiply-add
// per cycle on sm_61+) instead of the FP fmuladd path used by quantized_gemv.cu.
//
// Q4_K math:
//   w[i]   = d * sc_s * q[i] - dmin * m_s     for sub-block s, q[i] ∈ [0,15]
//   xq[i]  = round(x[i] / dx_c * 127)         for input chunk c (32 elements per chunk)
//   x[i]   ≈ dx_c * xq[i]
//   dot_s  = Σ_i w[i]*x[j_i]
//          ≈ dx_c * (d*sc_s * Σ_i q[i]*xq[j_i]   -   dmin*m_s * Σ_i xq[j_i])
//
// The Σ q[i]*xq[j_i] sum is the dp4a accumulator (8 dp4a calls per 32-element sub-block).
// Σ xq[j_i] is precomputed once per chunk during the input-quantization pass.
//
// Tile parallelism: one CUDA block processes MMQ_ROWS_PER_BLOCK output rows. All rows in
// the block share the input-quantization pass, so for small models like SmolLM-135M
// (k=576, 2 superblocks per row) the dp4a phase across MMQ_ROWS_PER_BLOCK*2 superblocks
// fans out across BlockSize=256 threads instead of leaving most idle.

#include <cuda_fp16.h>
#include <stdint.h>

__device__ __constant__ int8_t kvalues_iq4nl_mmq[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

// Per-chunk Stage 1 scratch lives in dynamic shared memory, sized at launch from `k`.
// Layout (one extern __shared__ block, host passes `sharedMemBytes` to cuLaunchKernel):
//   int8_t  s_xq [num_chunks * 32]                   // INT8-quantized x bytes
//   half    s_dx [num_chunks]                        // per-chunk FP16 scale
//   half    s_sx [num_chunks]   (Q4_K, Q5_K)         // Σ xq per full chunk
//   half    s_sx2[num_chunks * 2] (Q6_K)             // Σ xq per half-chunk (lo, hi)
// The static __shared__ regions (s_acc, s_warp_partials) sit alongside; the dynamic
// region starts after them. With 32-element chunks, num_chunks*32 is always multiple
// of 32 so the half pointers downstream stay naturally aligned.
//
// Limits: dynamic shmem caps at the device's MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
// (≥ 100 KB on sm_86 / RTX 3060). The host side calls cuFuncSetAttribute once
// per kernel to opt in, so any k that fits in that budget works at runtime.
//   - SmolLM-135M k=576    → 18 chunks  → ~660 bytes
//   - Qwen3-8B   k=12288   → 384 chunks → ~13.5 KB (Q4_K/Q5_K), ~14.2 KB (Q6_K)
//   - Llama-70B  k=14336   → 448 chunks → ~15.7 KB
//   - Llama-405B k=53248   → 1664 chunks → ~58.4 KB (still under 100 KB optin)

// Output rows per CUDA block. 4 rows × 2 superblocks/row (for SmolLM-135M) = 8 superblocks
// distributed across 256 threads → 32 superblocks per warp before grouping. Larger models
// with k≥1024 (≥4 superblocks/row) become work-saturated regardless.
#define MMQ_ROWS_PER_BLOCK 4

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_iq4_nl_mmq(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    if (row_base >= n) return;
    const int rows_in_block = (n - row_base) < MMQ_ROWS_PER_BLOCK
                                  ? (n - row_base)
                                  : MMQ_ROWS_PER_BLOCK;

    const int blocks_per_row = k / 32;
    __shared__ float s_acc[MMQ_ROWS_PER_BLOCK * 256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int r = 0; r < MMQ_ROWS_PER_BLOCK; r++)
        s_acc[r * 256 + tid] = 0.0f;
    __syncthreads();

    const int total_units = rows_in_block * blocks_per_row;
    for (int unit = tid; unit < total_units; unit += blockDim.x)
    {
        int r = unit / blocks_per_row;
        int b = unit % blocks_per_row;
        int row = row_base + r;

        const uint8_t* w_row = weight + (size_t)row * blocks_per_row * 18;
        const uint8_t* block = w_row + b * 18;
        float d = __half2float(*reinterpret_cast<const half*>(block));
        const uint8_t* qs = block + 2;

        float row_acc = 0.0f;
        #pragma unroll 16
        for (int j = 0; j < 16; j++)
        {
            uint8_t packed = qs[j];
            row_acc += d * (float)kvalues_iq4nl_mmq[packed & 0x0F] * __half2float(x[b * 32 + j]);
            row_acc += d * (float)kvalues_iq4nl_mmq[packed >> 4] * __half2float(x[b * 32 + j + 16]);
        }

        s_acc[r * 256 + tid] += row_acc;
    }
    __syncthreads();

    if (warp_id < rows_in_block)
    {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            v += s_acc[warp_id * 256 + i * 32 + lane];

        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            y[row_base + warp_id] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_iq4_xs_mmq(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    if (row_base >= n) return;
    const int rows_in_block = (n - row_base) < MMQ_ROWS_PER_BLOCK
                                  ? (n - row_base)
                                  : MMQ_ROWS_PER_BLOCK;

    const int superblocks_per_row = k / 256;
    __shared__ float s_acc[MMQ_ROWS_PER_BLOCK * 256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int r = 0; r < MMQ_ROWS_PER_BLOCK; r++)
        s_acc[r * 256 + tid] = 0.0f;
    __syncthreads();

    const int total_units = rows_in_block * superblocks_per_row;
    for (int unit = tid; unit < total_units; unit += blockDim.x)
    {
        int r = unit / superblocks_per_row;
        int sb = unit % superblocks_per_row;
        int row = row_base + r;

        const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 136;
        const uint8_t* block = w_row + sb * 136;
        float d = __half2float(*reinterpret_cast<const half*>(block));
        uint16_t scales_h = (uint16_t)block[2] | ((uint16_t)block[3] << 8);
        const uint8_t* scales_l = block + 4;
        const uint8_t* qs = block + 8;
        int base_x = sb * 256;

        float row_acc = 0.0f;
        for (int ib = 0; ib < 8; ib++)
        {
            int low = (scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
            int high = (scales_h >> (2 * ib)) & 0x03;
            int ls = low | (high << 4);
            float dl = d * (float)(ls - 32);
            const uint8_t* sub_qs = qs + ib * 16;
            int x_off = base_x + ib * 32;

            #pragma unroll 16
            for (int j = 0; j < 16; j++)
            {
                uint8_t packed = sub_qs[j];
                row_acc += dl * (float)kvalues_iq4nl_mmq[packed & 0x0F] * __half2float(x[x_off + j]);
                row_acc += dl * (float)kvalues_iq4nl_mmq[packed >> 4] * __half2float(x[x_off + j + 16]);
            }
        }

        s_acc[r * 256 + tid] += row_acc;
    }
    __syncthreads();

    if (warp_id < rows_in_block)
    {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            v += s_acc[warp_id * 256 + i * 32 + lane];

        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            y[row_base + warp_id] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_q4_k_mmq(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    if (row_base >= n) return;
    const int rows_in_block = (n - row_base) < MMQ_ROWS_PER_BLOCK
                                  ? (n - row_base)
                                  : MMQ_ROWS_PER_BLOCK;

    const int superblocks_per_row = k / 256;
    const int num_chunks = k / 32;            // 8 chunks per super-block

    // Dynamic shmem: [s_xq | s_dx | s_sx]. Sized by the host as
    // num_chunks * (32 + 2 + 2) bytes. Static s_acc lives separately.
    extern __shared__ uint8_t s_dyn[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(s_dyn);
    half*   s_dx = reinterpret_cast<half*>(s_xq + num_chunks * 32);
    half*   s_sx = s_dx + num_chunks;

    // Per-row partial sums staged in shared memory between Stage 2 and Stage 3.
    // Each row's dp4a contributions are scattered across all threads (whichever
    // thread happens to own that row+superblock pair); we sum them with a single
    // cross-block reduction at the end.
    __shared__ float s_acc[MMQ_ROWS_PER_BLOCK * 256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;

    // ── Stage 1: quantize x to INT8 per 32-element chunk ────────────────
    for (int c = warp_id; c < num_chunks; c += num_warps)
    {
        float v = __half2float(x[c * 32 + lane]);
        float a = fabsf(v);

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float other = __shfl_xor_sync(0xFFFFFFFF, a, offset);
            a = fmaxf(a, other);
        }

        float d_x = __fdiv_rn(a, 127.0f);                       // #1499: d = amax/127 (IEEE) ...
        float inv_scale = (a > 0.0f) ? __frcp_rn(d_x) : 0.0f;    //        id = 1/d (IEEE), q = rne(v*id): the CPU/Vulkan Q8_1 contract
        int qi = __float2int_rn(__fmul_rn(v, inv_scale));
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        s_xq[c * 32 + lane] = (int8_t)qi;

        int s = qi;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            s += __shfl_xor_sync(0xFFFFFFFF, s, offset);

        if (lane == 0)
        {
            s_dx[c] = __float2half(d_x);
            s_sx[c] = __float2half((float)s);
        }
    }

    // Zero the per-row accumulator scratch in parallel with the input-quant
    // tail (whichever finishes last, the syncthreads below pairs them).
    #pragma unroll
    for (int r = 0; r < MMQ_ROWS_PER_BLOCK; r++)
        s_acc[r * 256 + tid] = 0.0f;

    __syncthreads();

    // ── Stage 2: dp4a accumulation across (rows × superblocks) ──────────
    // Map each thread to a (row_in_block, superblock) work unit. Total work
    // = rows_in_block * superblocks_per_row. Distribute round-robin across
    // blockDim threads via stride loop.
    const int total_units = rows_in_block * superblocks_per_row;

    for (int unit = tid; unit < total_units; unit += blockDim.x)
    {
        int r = unit / superblocks_per_row;
        int sb = unit % superblocks_per_row;
        int row = row_base + r;

        const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 144;
        const uint8_t* block = w_row + sb * 144;
        float d    = __half2float(*reinterpret_cast<const half*>(block));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 2));
        const uint8_t* scales_raw = block + 4;
        const uint8_t* qs = block + 16;

        float row_acc = 0.0f;

        #pragma unroll
        for (int pair = 0; pair < 4; pair++)
        {
            int sb_even = pair * 2;
            int sb_odd  = pair * 2 + 1;

            int sc0, m0, sc1, m1;
            if (sb_even < 4)
            {
                sc0 = scales_raw[sb_even]     & 0x3F;
                m0  = scales_raw[sb_even + 4] & 0x3F;
                sc1 = scales_raw[sb_odd]      & 0x3F;
                m1  = scales_raw[sb_odd + 4]  & 0x3F;
            }
            else
            {
                sc0 = (scales_raw[sb_even + 4] & 0x0F) | ((scales_raw[sb_even - 4] >> 6) << 4);
                m0  = (scales_raw[sb_even + 4] >> 4)   | ((scales_raw[sb_even]     >> 6) << 4);
                sc1 = (scales_raw[sb_odd + 4]  & 0x0F) | ((scales_raw[sb_odd - 4]  >> 6) << 4);
                m1  = (scales_raw[sb_odd + 4]  >> 4)   | ((scales_raw[sb_odd]      >> 6) << 4);
            }

            const uint8_t* pair_qs = qs + pair * 32;
            int chunk_even = sb * 8 + sb_even;
            int chunk_odd  = sb * 8 + sb_odd;

            const int8_t* xq_even = s_xq + chunk_even * 32;
            const int8_t* xq_odd  = s_xq + chunk_odd  * 32;

            int dot0 = 0;
            int dot1 = 0;

            #pragma unroll
            for (int g = 0; g < 8; g++)
            {
                uint32_t qpacked = *reinterpret_cast<const uint32_t*>(pair_qs + g * 4);
                int lo = (int)(qpacked & 0x0F0F0F0F);
                int hi = (int)((qpacked >> 4) & 0x0F0F0F0F);

                int xq_e_packed = *reinterpret_cast<const int*>(xq_even + g * 4);
                int xq_o_packed = *reinterpret_cast<const int*>(xq_odd  + g * 4);

                dot0 = __dp4a(lo, xq_e_packed, dot0);
                dot1 = __dp4a(hi, xq_o_packed, dot1);
            }

            float dx_e = __half2float(s_dx[chunk_even]);
            float dx_o = __half2float(s_dx[chunk_odd]);
            float sx_e = __half2float(s_sx[chunk_even]);
            float sx_o = __half2float(s_sx[chunk_odd]);

            row_acc += dx_e * (d * (float)sc0 * (float)dot0 - dmin * (float)m0 * sx_e);
            row_acc += dx_o * (d * (float)sc1 * (float)dot1 - dmin * (float)m1 * sx_o);
        }

        // Stage to shared memory at this thread's per-row slot. Threads working on
        // the same row but different superblocks land at distinct tid offsets, so
        // no atomics needed.
        s_acc[r * 256 + tid] += row_acc;
    }
    __syncthreads();

    // ── Stage 3: per-row reduction. One warp per row; each lane sums 256/32 = 8
    // of the row's slots, then a warp-shfl sums the lanes. With MMQ_ROWS_PER_BLOCK=4
    // we use 4 warps (of 8 total); the remaining warps are idle in this stage.
    if (warp_id < rows_in_block)
    {
        float v = 0.0f;
        // Each lane reads 8 of the 256 slots: lane 0 reads slots 0,32,64,...,224.
        #pragma unroll
        for (int i = 0; i < 8; i++)
            v += s_acc[warp_id * 256 + i * 32 + lane];

        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            y[row_base + warp_id] = __float2half(v);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Q2_K MMQ — 84 bytes per 256 values
//
// Q2_K math (per sub-block s, 16 elements each — 16 sub-blocks per super-block):
//   w[i]   = d * sc_s * q[i] - dmin * dm_s     for q[i] ∈ [0, 3]  (2-bit)
//   xq[i]  = round(x[i] / dx_c * 127)          for input chunk c (32 elements)
//   x[i]   ≈ dx_c * xq[i]
//   dot_s  ≈ dx_c * (d*sc_s * Σ q[i]*xq[j_i]   -   dmin*dm_s * Σ xq[j_i])
//
// Block layout:
//   scales[16] at offset 0  — one byte per sub-block: low nibble = sc, high nibble = dm
//   qs[64]     at offset 16 — 2 bits/element, 4 elements/byte, TRANSPOSED
//                             (issue #498): element t sits at byte
//                             32*(t>>7) + (t&31), shift 2*((t>>5)&3). Each byte
//                             supplies four elements 32 apart, NOT four
//                             consecutive ones. Authority: ggml-quants.c
//                             dequantize_row_q2_K.
//                             Consequence: sub-block s spans the 16 CONTIGUOUS
//                             bytes qs[32*(s>>3) + 16*(s&1) + 0..15], all read
//                             at the single shift 2*((s>>1)&3) — it does NOT
//                             span qs[s*4 + 0..3] as previously assumed.
//   d          at offset 80 — half super-block delta
//   dmin       at offset 82 — half super-block min delta
//
// Tile geometry: each chunk (32 input elements) covers TWO Q2_K sub-blocks
// (16 + 16 elements). Same chunk-vs-sub-block ratio as Q6_K, so we reuse Q6_K's
// half-chunk-sum scheme: s_sx2[c*2 + 0] = Σ xq[c*32..c*32+15],
//                       s_sx2[c*2 + 1] = Σ xq[c*32+16..c*32+31].
//
// Per super-block: 8 chunks (q_quad ∈ [0, 8)) × 2 sub-blocks/chunk = 16 sub-blocks.
// dp4a inner loop: 4 calls per sub-block (16 elements / 4 elements per dp4a).
// Weight bytes are pre-multiplied by sc into INT8 dp4a-friendly form? No — we
// keep q ∈ [0,3] in the dp4a accumulator and apply sc as an FP multiplier post-dot
// (matches Q5_K MMQ; q small enough that even 16-element dot fits int32 trivially).

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_q2_k_mmq(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    if (row_base >= n) return;
    const int rows_in_block = (n - row_base) < MMQ_ROWS_PER_BLOCK
                                  ? (n - row_base)
                                  : MMQ_ROWS_PER_BLOCK;

    const int superblocks_per_row = k / 256;
    const int num_chunks = k / 32;            // 8 chunks per super-block

    // Dynamic shmem: [s_xq | s_dx | s_sx2]. s_sx2 is 2 halves per chunk (one per
    // half-chunk = one per Q2_K sub-block), so dynamic budget is num_chunks*(32+2+4) bytes.
    extern __shared__ uint8_t s_dyn[];
    int8_t* s_xq  = reinterpret_cast<int8_t*>(s_dyn);
    half*   s_dx  = reinterpret_cast<half*>(s_xq + num_chunks * 32);
    half*   s_sx2 = s_dx + num_chunks;        // [a, b] per chunk

    __shared__ float s_acc[MMQ_ROWS_PER_BLOCK * 256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;

    // ── Stage 1: input quantization with per-half-chunk sums (mirrors Q6_K MMQ) ──
    // dx is per-32-element chunk. sx is split: sx_a = Σ xq[0..15], sx_b = Σ xq[16..31].
    // Half-warp reductions: stop at offset=8 so lanes 0..15 and 16..31 stay isolated.
    for (int c = warp_id; c < num_chunks; c += num_warps)
    {
        float v = __half2float(x[c * 32 + lane]);
        float a = fabsf(v);

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float other = __shfl_xor_sync(0xFFFFFFFF, a, offset);
            a = fmaxf(a, other);
        }

        float d_x = __fdiv_rn(a, 127.0f);                       // #1499: d = amax/127 (IEEE) ...
        float inv_scale = (a > 0.0f) ? __frcp_rn(d_x) : 0.0f;    //        id = 1/d (IEEE), q = rne(v*id): the CPU/Vulkan Q8_1 contract
        int qi = __float2int_rn(__fmul_rn(v, inv_scale));
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        s_xq[c * 32 + lane] = (int8_t)qi;

        int s = qi;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1)
            s += __shfl_xor_sync(0xFFFFFFFF, s, offset);

        if (lane == 0)
        {
            s_dx[c] = __float2half(d_x);
            s_sx2[c * 2 + 0] = __float2half((float)s);
        }
        if (lane == 16)
        {
            s_sx2[c * 2 + 1] = __float2half((float)s);
        }
    }

    #pragma unroll
    for (int r = 0; r < MMQ_ROWS_PER_BLOCK; r++)
        s_acc[r * 256 + tid] = 0.0f;

    __syncthreads();

    // ── Stage 2: dp4a accumulation (one work unit per row × superblock) ────
    const int total_units = rows_in_block * superblocks_per_row;

    for (int unit = tid; unit < total_units; unit += blockDim.x)
    {
        int r = unit / superblocks_per_row;
        int sb = unit % superblocks_per_row;
        int row = row_base + r;

        const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 84;
        const uint8_t* block = w_row + sb * 84;
        const uint8_t* scales = block;
        const uint8_t* qs = block + 16;
        float d    = __half2float(*reinterpret_cast<const half*>(block + 80));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 82));

        float row_acc = 0.0f;

        // 8 chunks per super-block, each chunk covers 2 sub-blocks (isc=0,1).
        #pragma unroll
        for (int q_quad = 0; q_quad < 8; q_quad++)
        {
            int chunk_idx = sb * 8 + q_quad;

            #pragma unroll
            for (int isc = 0; isc < 2; isc++)
            {
                int sub = q_quad * 2 + isc;              // sub-block index 0..15
                int sc  = scales[sub] & 0x0F;            // 4-bit scale
                int dm  = (scales[sub] >> 4) & 0x0F;     // 4-bit dmin coef

                // Transposed 2-bit layout (#498): the sub-block's 16 elements are
                // 16 CONTIGUOUS bytes, every one read at the same shift.
                const uint8_t* sub_qs = qs + 32 * (sub >> 3) + 16 * (sub & 1);
                const int sh = ((sub >> 1) & 0x3) << 1;
                int l_base = isc * 16;
                const int8_t* xq = s_xq + chunk_idx * 32 + l_base;

                int dot = 0;
                // 16 elements / 4 per dp4a = 4 dp4a calls. Element sub*16 + 4g+j
                // is bit-pair `sh` of byte sub_qs[4g + j].
                #pragma unroll
                for (int g = 0; g < 4; g++)
                {
                    int q0  = (int)((sub_qs[4 * g + 0] >> sh) & 0x3);
                    int q1  = (int)((sub_qs[4 * g + 1] >> sh) & 0x3);
                    int q2v = (int)((sub_qs[4 * g + 2] >> sh) & 0x3);
                    int q3  = (int)((sub_qs[4 * g + 3] >> sh) & 0x3);
                    int wpack = (q0 & 0xFF)
                              | ((q1 & 0xFF) << 8)
                              | ((q2v & 0xFF) << 16)
                              | ((q3 & 0xFF) << 24);
                    int xpack = *reinterpret_cast<const int*>(xq + 4 * g);
                    dot = __dp4a(wpack, xpack, dot);
                }

                float dx = __half2float(s_dx[chunk_idx]);
                float sx = __half2float(s_sx2[chunk_idx * 2 + isc]);

                // Per-element identity:
                //   Σ (d*sc*q - dmin*dm) * x  ≈  dx * (d*sc * Σ q*xq  -  dmin*dm * Σ xq)
                row_acc += dx * (d * (float)sc * (float)dot - dmin * (float)dm * sx);
            }
        }

        s_acc[r * 256 + tid] += row_acc;
    }
    __syncthreads();

    // ── Stage 3: per-row reduction (same shape as Q4_K/Q5_K/Q6_K MMQ) ────
    if (warp_id < rows_in_block)
    {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            v += s_acc[warp_id * 256 + i * 32 + lane];

        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            y[row_base + warp_id] = __float2half(v);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Q5_K MMQ — 176 bytes per 256 values
//
// Q5_K math (per sub-block s, 32 elements each):
//   w[i]   = d * sc_s * q[i] - dmin * m_s     for q[i] ∈ [0, 31]  (5-bit)
//   xq[i]  = round(x[i] / dx_c * 127)         for input chunk c (32 elements)
//   x[i]   ≈ dx_c * xq[i]
//   dot_s  ≈ dx_c * (d*sc_s * Σ q[i]*xq[j_i]   -   dmin*m_s * Σ xq[j_i])
//
// Element layout within a sub-block (matches dequant order):
//   out[2j]   = (qs[j] & 0x0F) | (qh_bit_lo[j] << 4)   for j ∈ [0, 16)
//   out[2j+1] = (qs[j] >> 4)   | (qh_bit_hi[j] << 4)
// That is, sub_out[0..31] = [lo_0, hi_0, lo_1, hi_1, ..., lo_15, hi_15].
//
// dp4a chunk packing: emit weight bytes in input memory order so they line up
// with s_xq[chunk_idx*32 + 4g .. 4g+3] = x bytes 4g..4g+3 within the chunk.
// For chunk g (0..7), we cover j = 2g and j = 2g+1; pack [lo_e, hi_e, lo_o, hi_o].
//
// Sub-block s ∈ [0, 8) maps 1:1 to chunk c = sb*8 + s, same as Q4_K MMQ — so
// the input-quantization pass shared with Q4_K MMQ produces the right s_dx/s_sx.

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_q5_k_mmq(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    if (row_base >= n) return;
    const int rows_in_block = (n - row_base) < MMQ_ROWS_PER_BLOCK
                                  ? (n - row_base)
                                  : MMQ_ROWS_PER_BLOCK;

    const int superblocks_per_row = k / 256;
    const int num_chunks = k / 32;

    // Dynamic shmem: [s_xq | s_dx | s_sx]. See Q4_K MMQ above for layout.
    extern __shared__ uint8_t s_dyn[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(s_dyn);
    half*   s_dx = reinterpret_cast<half*>(s_xq + num_chunks * 32);
    half*   s_sx = s_dx + num_chunks;

    __shared__ float   s_acc[MMQ_ROWS_PER_BLOCK * 256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;

    // ── Stage 1: input quantization (identical to Q4_K MMQ) ────────────────
    for (int c = warp_id; c < num_chunks; c += num_warps)
    {
        float v = __half2float(x[c * 32 + lane]);
        float a = fabsf(v);

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float other = __shfl_xor_sync(0xFFFFFFFF, a, offset);
            a = fmaxf(a, other);
        }

        float d_x = __fdiv_rn(a, 127.0f);                       // #1499: d = amax/127 (IEEE) ...
        float inv_scale = (a > 0.0f) ? __frcp_rn(d_x) : 0.0f;    //        id = 1/d (IEEE), q = rne(v*id): the CPU/Vulkan Q8_1 contract
        int qi = __float2int_rn(__fmul_rn(v, inv_scale));
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        s_xq[c * 32 + lane] = (int8_t)qi;

        int s = qi;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            s += __shfl_xor_sync(0xFFFFFFFF, s, offset);

        if (lane == 0)
        {
            s_dx[c] = __float2half(d_x);
            s_sx[c] = __float2half((float)s);
        }
    }

    #pragma unroll
    for (int r = 0; r < MMQ_ROWS_PER_BLOCK; r++)
        s_acc[r * 256 + tid] = 0.0f;

    __syncthreads();

    // ── Stage 2: dp4a accumulation (one work unit per row × superblock) ────
    const int total_units = rows_in_block * superblocks_per_row;

    for (int unit = tid; unit < total_units; unit += blockDim.x)
    {
        int r = unit / superblocks_per_row;
        int sb = unit % superblocks_per_row;
        int row = row_base + r;

        const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 176;
        const uint8_t* block = w_row + sb * 176;
        float d    = __half2float(*reinterpret_cast<const half*>(block));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 2));
        const uint8_t* scales_raw = block + 4;
        const uint8_t* qh = block + 16;   // 32 bytes
        const uint8_t* qs = block + 48;   // 128 bytes

        float row_acc = 0.0f;

        // 8 sub-blocks of 32 elements each
        #pragma unroll
        for (int sub = 0; sub < 8; sub++)
        {
            int sc, m;
            if (sub < 4)
            {
                sc = scales_raw[sub] & 0x3F;
                m  = scales_raw[sub + 4] & 0x3F;
            }
            else
            {
                sc = (scales_raw[sub + 4] & 0x0F) | ((scales_raw[sub - 4] >> 6) << 4);
                m  = (scales_raw[sub + 4] >> 4)   | ((scales_raw[sub]     >> 6) << 4);
            }

            int chunk_idx = sb * 8 + sub;
            const int8_t* xq = s_xq + chunk_idx * 32;
            const int pair_idx = sub >> 1;
            const int nibble_half = sub & 1;

            int dot = 0;
            #pragma unroll
            for (int g = 0; g < 8; g++)
            {
                // Pack four Q5_K weights in input memory order for this 32-value sub-block.
                int pos0 = 4 * g;
                int p0 = qs[pair_idx * 32 + pos0 + 0];
                int p1 = qs[pair_idx * 32 + pos0 + 1];
                int p2 = qs[pair_idx * 32 + pos0 + 2];
                int p3 = qs[pair_idx * 32 + pos0 + 3];
                int q0 = ((p0 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 0] >> sub) & 1) << 4);
                int q1 = ((p1 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 1] >> sub) & 1) << 4);
                int q2 = ((p2 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 2] >> sub) & 1) << 4);
                int q3 = ((p3 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 3] >> sub) & 1) << 4);

                int wpack = (q0 & 0xFF) | ((q1 & 0xFF) << 8)
                          | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
                int xpack = *reinterpret_cast<const int*>(xq + 4 * g);

                dot = __dp4a(wpack, xpack, dot);
            }

            float dx = __half2float(s_dx[chunk_idx]);
            float sx = __half2float(s_sx[chunk_idx]);
            row_acc += dx * (d * (float)sc * (float)dot - dmin * (float)m * sx);
        }

        s_acc[r * 256 + tid] += row_acc;
    }
    __syncthreads();

    // ── Stage 3: per-row reduction (same shape as Q4_K MMQ) ────────────────
    if (warp_id < rows_in_block)
    {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            v += s_acc[warp_id * 256 + i * 32 + lane];

        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            y[row_base + warp_id] = __float2half(v);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Q6_K MMQ — 210 bytes per 256 values
//
// Q6_K math (per sub-block s, 16 elements each, 16 sub-blocks per superblock):
//   w[i]   = d * sc_s * (q[i] - 32)            for q[i] ∈ [0, 63]  (6-bit)
//   x[i]   ≈ dx_c * xq[i]
//   dot_s  ≈ dx_c * (d*sc_s * Σ q[i]*xq[j_i]   -   32 * d*sc_s * Σ xq[j_i])
//
// Q6_K has NO dmin term — much simpler than Q4_K/Q5_K.
//
// Sub-block size is 16 (vs 32 for Q4_K/Q5_K), so each 32-element input chunk
// holds TWO Q6_K sub-blocks. Their scales differ, so we need separate sums of
// x over the two halves of the chunk: sx_a (lanes 0..15) and sx_b (lanes 16..31).
// We store both in s_sx2[c*2 + 0..1].
//
// Element layout within a half-superblock (128 elements covered by ql_half[64]
// + qh_half[32] + sc_half[8]):
//   q1[l] = (ql_half[l]      & 0x0F) | (((qh_half[l] >> 0) & 3) << 4)   → x[+0..31]
//   q2[l] = (ql_half[l + 32] & 0x0F) | (((qh_half[l] >> 2) & 3) << 4)   → x[+32..63]
//   q3[l] = (ql_half[l]      >> 4)   | (((qh_half[l] >> 4) & 3) << 4)   → x[+64..95]
//   q4[l] = (ql_half[l + 32] >> 4)   | (((qh_half[l] >> 6) & 3) << 4)   → x[+96..127]
// Each q_quad ∈ {0..3} → ql_offset = (qq & 1) * 32, ql_shift = (qq & 2) << 1,
// qh_shift = qq << 1. Sub-block scale = sc_half[q_quad*2 + (l < 16 ? 0 : 1)].

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_q6_k_mmq(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    if (row_base >= n) return;
    const int rows_in_block = (n - row_base) < MMQ_ROWS_PER_BLOCK
                                  ? (n - row_base)
                                  : MMQ_ROWS_PER_BLOCK;

    const int superblocks_per_row = k / 256;
    const int num_chunks = k / 32;

    // Dynamic shmem: [s_xq | s_dx | s_sx2]. s_sx2 is 2 halves per chunk
    // (one per half-chunk) instead of 1, so the dynamic budget here is
    // num_chunks * (32 + 2 + 4) bytes.
    extern __shared__ uint8_t s_dyn[];
    int8_t* s_xq  = reinterpret_cast<int8_t*>(s_dyn);
    half*   s_dx  = reinterpret_cast<half*>(s_xq + num_chunks * 32);
    half*   s_sx2 = s_dx + num_chunks;            // [a, b] per chunk

    __shared__ float   s_acc[MMQ_ROWS_PER_BLOCK * 256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int num_warps = blockDim.x >> 5;

    // ── Stage 1: input quantization with per-half-chunk sums ───────────────
    // dx is per-32-element chunk. sx is split: sx_a = Σ xq[0..15], sx_b = Σ xq[16..31].
    // Half-warp reductions: omit the offset=16 step so each lane in 0..15 holds
    // the sum of x[chunk_base + 0..15] and each lane in 16..31 holds the sum
    // of x[chunk_base + 16..31] independently.
    for (int c = warp_id; c < num_chunks; c += num_warps)
    {
        float v = __half2float(x[c * 32 + lane]);
        float a = fabsf(v);

        // Full warp max for dx (chunk-wide scale).
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float other = __shfl_xor_sync(0xFFFFFFFF, a, offset);
            a = fmaxf(a, other);
        }

        float d_x = __fdiv_rn(a, 127.0f);                       // #1499: d = amax/127 (IEEE) ...
        float inv_scale = (a > 0.0f) ? __frcp_rn(d_x) : 0.0f;    //        id = 1/d (IEEE), q = rne(v*id): the CPU/Vulkan Q8_1 contract
        int qi = __float2int_rn(__fmul_rn(v, inv_scale));
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        s_xq[c * 32 + lane] = (int8_t)qi;

        // Half-warp sum: stop at offset=8 so lanes 0..15 and 16..31 stay isolated.
        int s = qi;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1)
            s += __shfl_xor_sync(0xFFFFFFFF, s, offset);

        if (lane == 0)
        {
            s_dx[c] = __float2half(d_x);
            s_sx2[c * 2 + 0] = __float2half((float)s);
        }
        if (lane == 16)
        {
            s_sx2[c * 2 + 1] = __float2half((float)s);
        }
    }

    #pragma unroll
    for (int r = 0; r < MMQ_ROWS_PER_BLOCK; r++)
        s_acc[r * 256 + tid] = 0.0f;

    __syncthreads();

    // ── Stage 2: dp4a accumulation ─────────────────────────────────────────
    // One work unit per (row, superblock); each unit walks 16 sub-blocks
    // (2 halves × 4 q_quads × 2 sub-blocks-per-quad).
    const int total_units = rows_in_block * superblocks_per_row;

    for (int unit = tid; unit < total_units; unit += blockDim.x)
    {
        int r = unit / superblocks_per_row;
        int sb = unit % superblocks_per_row;
        int row = row_base + r;

        const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 210;
        const uint8_t* block = w_row + sb * 210;
        const uint8_t* ql = block;
        const uint8_t* qh = block + 128;
        const int8_t*  scales = reinterpret_cast<const int8_t*>(block + 192);
        float d = __half2float(*reinterpret_cast<const half*>(block + 208));

        float row_acc = 0.0f;

        #pragma unroll
        for (int half_idx = 0; half_idx < 2; half_idx++)
        {
            const uint8_t* ql_half = ql + half_idx * 64;
            const uint8_t* qh_half = qh + half_idx * 32;
            const int8_t*  sc_half = scales + half_idx * 8;

            #pragma unroll
            for (int q_quad = 0; q_quad < 4; q_quad++)
            {
                int ql_offset = (q_quad & 1) * 32;
                int ql_shift  = (q_quad & 2) << 1;   // 0 or 4
                int qh_shift  = q_quad << 1;         // 0,2,4,6

                int chunk_idx = sb * 8 + half_idx * 4 + q_quad;

                // Two sub-blocks per (half, q_quad) — l ∈ [0,16) and l ∈ [16,32).
                #pragma unroll
                for (int isc = 0; isc < 2; isc++)
                {
                    int sc = sc_half[q_quad * 2 + isc];

                    int dot = 0;
                    int l_base = isc * 16;
                    const int8_t* xq = s_xq + chunk_idx * 32 + l_base;

                    #pragma unroll
                    for (int g = 0; g < 4; g++)
                    {
                        int wpack = 0;
                        #pragma unroll
                        for (int b = 0; b < 4; b++)
                        {
                            int l = l_base + g * 4 + b;
                            int q = ((ql_half[l + ql_offset] >> ql_shift) & 0x0F)
                                  | (((qh_half[l] >> qh_shift) & 3) << 4);
                            wpack |= (q & 0xFF) << (b * 8);
                        }
                        int xpack = *reinterpret_cast<const int*>(xq + 4 * g);
                        dot = __dp4a(wpack, xpack, dot);
                    }

                    float dx = __half2float(s_dx[chunk_idx]);
                    float sx = __half2float(s_sx2[chunk_idx * 2 + isc]);

                    // d * sc * (Σ q*xq - 32 * Σ xq) scaled by chunk dx.
                    row_acc += dx * d * (float)sc * ((float)dot - 32.0f * sx);
                }
            }
        }

        s_acc[r * 256 + tid] += row_acc;
    }
    __syncthreads();

    // ── Stage 3: per-row reduction ─────────────────────────────────────────
    if (warp_id < rows_in_block)
    {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            v += s_acc[warp_id * 256 + i * 32 + lane];

        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            y[row_base + warp_id] = __float2half(v);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// MMVQ-large variants — 1 row per CUDA block, 128 threads (4 warps).
//
// Tuned for large-k regime (k >= 1024, ≥4 super-blocks per row). Modeled on
// llama.cpp's mul_mat_vec_q<Q4_K, 1, false> structure: each block computes
// exactly one output row's dot product, all 128 threads cooperate on the same
// accumulator (kept in registers, no per-row shmem), final reduction is a
// per-warp __shfl_xor_sync sum followed by a small 4-warp fan-in via shmem.
//
// The 4-rows-per-block kernels above remain the right choice for small k
// (≤3 super-blocks/row, e.g. SmolLM-135M k=576) where the input-quantization
// amortization across rows is the dominant win and there's not enough work
// per row to saturate 128 threads.
//
// Stage 1 (input quant) is structurally identical to the 4-row variant: 4
// warps walk all num_chunks chunks via warp-stride, producing s_xq/s_dx/s_sx
// (or s_sx2 for Q6_K) in shared memory.
//
// Stage 2 distributes one row's dot-product work across all 128 threads using
// a "g-cell" decomposition: each (super-block, sub-block-or-pair, g) triple is
// a single dp4a-pair work unit; each thread accumulates partial dp4a results
// into a register float `acc`. The mins/origin term (which is constant per
// (sb, sub) and would over-count if added per-cell) is added by exactly one
// designated cell (g==0) per (sb, sub) — the rest contribute only the dot
// product.
//
// Stage 3: warp-shuffle reduction within each warp, 4 partials staged into
// __shared__ float[4], one final reduction in warp 0, write y[row] from
// thread (0, 0).

// 4 warps × 32 = 128 threads/block, mirroring llama.cpp's mul_mat_vec_q for ncols_dst=1.
// Smaller blocks give more concurrent blocks per SM (occupancy-vs-per-block-work tradeoff
// favors small blocks for GEMV where each row is shallow on its own).
#define MMVQ_LARGE_THREADS 128
#define MMVQ_LARGE_NWARPS  4

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_iq4_nl_mmvq_large(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int blocks_per_row = k / 32;

    __shared__ float s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* w_row = weight + (size_t)row * blocks_per_row * 18;
    float acc = 0.0f;

    for (int b = tid; b < blocks_per_row; b += MMVQ_LARGE_THREADS)
    {
        const uint8_t* block = w_row + b * 18;
        float d = __half2float(*reinterpret_cast<const half*>(block));
        const uint8_t* qs = block + 2;

        float block_acc = 0.0f;
        #pragma unroll 16
        for (int j = 0; j < 16; j++)
        {
            uint8_t packed = qs[j];
            block_acc += d * (float)kvalues_iq4nl_mmq[packed & 0x0F] * __half2float(x[b * 32 + j]);
            block_acc += d * (float)kvalues_iq4nl_mmq[packed >> 4] * __half2float(x[b * 32 + j + 16]);
        }
        acc += block_acc;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    if (lane == 0)
        s_warp_partials[warp_id] = acc;

    __syncthreads();

    if (warp_id == 0)
    {
        float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[row] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_iq4_xs_mmvq_large(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int superblocks_per_row = k / 256;

    __shared__ float s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 136;
    float acc = 0.0f;

    const int total_units = superblocks_per_row * 8;
    for (int unit = tid; unit < total_units; unit += MMVQ_LARGE_THREADS)
    {
        int sb = unit >> 3;
        int ib = unit & 7;

        const uint8_t* block = w_row + sb * 136;
        float d = __half2float(*reinterpret_cast<const half*>(block));
        uint16_t scales_h = (uint16_t)block[2] | ((uint16_t)block[3] << 8);
        const uint8_t* scales_l = block + 4;
        const uint8_t* qs = block + 8;

        int low = (scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
        int high = (scales_h >> (2 * ib)) & 0x03;
        int ls = low | (high << 4);
        float dl = d * (float)(ls - 32);
        const uint8_t* sub_qs = qs + ib * 16;
        int x_off = sb * 256 + ib * 32;

        float sub_acc = 0.0f;
        #pragma unroll 16
        for (int j = 0; j < 16; j++)
        {
            uint8_t packed = sub_qs[j];
            sub_acc += dl * (float)kvalues_iq4nl_mmq[packed & 0x0F] * __half2float(x[x_off + j]);
            sub_acc += dl * (float)kvalues_iq4nl_mmq[packed >> 4] * __half2float(x[x_off + j + 16]);
        }
        acc += sub_acc;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    if (lane == 0)
        s_warp_partials[warp_id] = acc;

    __syncthreads();

    if (warp_id == 0)
    {
        float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[row] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_q4_k_mmvq_large(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int superblocks_per_row = k / 256;
    const int num_chunks = k / 32;

    // Dynamic shmem: [s_xq | s_dx | s_sx]. See Q4_K MMQ above for layout.
    extern __shared__ uint8_t s_dyn[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(s_dyn);
    half*   s_dx = reinterpret_cast<half*>(s_xq + num_chunks * 32);
    half*   s_sx = s_dx + num_chunks;

    __shared__ float   s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // ── Stage 1: quantize x to INT8 per 32-element chunk ────────────────
    for (int c = warp_id; c < num_chunks; c += MMVQ_LARGE_NWARPS)
    {
        float v = __half2float(x[c * 32 + lane]);
        float a = fabsf(v);

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float other = __shfl_xor_sync(0xFFFFFFFF, a, offset);
            a = fmaxf(a, other);
        }

        float d_x = __fdiv_rn(a, 127.0f);                       // #1499: d = amax/127 (IEEE) ...
        float inv_scale = (a > 0.0f) ? __frcp_rn(d_x) : 0.0f;    //        id = 1/d (IEEE), q = rne(v*id): the CPU/Vulkan Q8_1 contract
        int qi = __float2int_rn(__fmul_rn(v, inv_scale));
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        s_xq[c * 32 + lane] = (int8_t)qi;

        int s = qi;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            s += __shfl_xor_sync(0xFFFFFFFF, s, offset);

        if (lane == 0)
        {
            s_dx[c] = __float2half(d_x);
            s_sx[c] = __float2half((float)s);
        }
    }

    __syncthreads();

    // ── Stage 2: dp4a accumulation across (sb, pair) units ───────────────
    // Each (super-block, pair) is one work unit covering 8 g-cells (16 dp4a)
    // with constant per-pair scales sc0/m0/sc1/m1. Total units per row =
    // superblocks_per_row * 4. For k=4096 → 64 units; k=12288 (Qwen3-8B
    // MlpDown) → 192 units. Stride loop over 128 threads.
    const int total_units = superblocks_per_row * 4;
    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 144;
    float acc = 0.0f;

    for (int unit = tid; unit < total_units; unit += MMVQ_LARGE_THREADS)
    {
        int sb = unit >> 2;            // unit / 4
        int pair = unit & 3;           // 0..3

        const uint8_t* block = w_row + sb * 144;
        float d    = __half2float(*reinterpret_cast<const half*>(block));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 2));
        const uint8_t* scales_raw = block + 4;
        const uint8_t* qs = block + 16;

        int sb_even = pair * 2;
        int sb_odd  = pair * 2 + 1;
        int sc0, m0, sc1, m1;
        if (sb_even < 4)
        {
            sc0 = scales_raw[sb_even]     & 0x3F;
            m0  = scales_raw[sb_even + 4] & 0x3F;
            sc1 = scales_raw[sb_odd]      & 0x3F;
            m1  = scales_raw[sb_odd + 4]  & 0x3F;
        }
        else
        {
            sc0 = (scales_raw[sb_even + 4] & 0x0F) | ((scales_raw[sb_even - 4] >> 6) << 4);
            m0  = (scales_raw[sb_even + 4] >> 4)   | ((scales_raw[sb_even]     >> 6) << 4);
            sc1 = (scales_raw[sb_odd + 4]  & 0x0F) | ((scales_raw[sb_odd - 4]  >> 6) << 4);
            m1  = (scales_raw[sb_odd + 4]  >> 4)   | ((scales_raw[sb_odd]      >> 6) << 4);
        }

        const uint8_t* pair_qs = qs + pair * 32;
        int chunk_even = sb * 8 + sb_even;
        int chunk_odd  = sb * 8 + sb_odd;

        const int8_t* xq_even = s_xq + chunk_even * 32;
        const int8_t* xq_odd  = s_xq + chunk_odd  * 32;

        int dot0 = 0;
        int dot1 = 0;

        #pragma unroll
        for (int g = 0; g < 8; g++)
        {
            uint32_t qpacked = *reinterpret_cast<const uint32_t*>(pair_qs + g * 4);
            int lo = (int)(qpacked & 0x0F0F0F0F);
            int hi = (int)((qpacked >> 4) & 0x0F0F0F0F);

            int xq_e_packed = *reinterpret_cast<const int*>(xq_even + g * 4);
            int xq_o_packed = *reinterpret_cast<const int*>(xq_odd  + g * 4);

            dot0 = __dp4a(lo, xq_e_packed, dot0);
            dot1 = __dp4a(hi, xq_o_packed, dot1);
        }

        float dx_e = __half2float(s_dx[chunk_even]);
        float dx_o = __half2float(s_dx[chunk_odd]);
        float sx_e = __half2float(s_sx[chunk_even]);
        float sx_o = __half2float(s_sx[chunk_odd]);

        acc += dx_e * (d * (float)sc0 * (float)dot0 - dmin * (float)m0 * sx_e);
        acc += dx_o * (d * (float)sc1 * (float)dot1 - dmin * (float)m1 * sx_o);
    }

    // ── Stage 3: warp-shfl reduction → 4-warp shmem fan-in → final sum ──
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    if (lane == 0)
        s_warp_partials[warp_id] = acc;

    __syncthreads();

    if (warp_id == 0)
    {
        float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[row] = __float2half(v);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Q4_K MMVQ COALESCED — same 1-row-per-block structure and math as
// quantized_gemv_q4_k_mmvq_large, but Stage-2 maps a WARP to a super-block and its
// 32 lanes to the 32 consecutive qs uint32s, so the 128-byte qs read is ONE coalesced
// transaction (vs the mmvq_large pattern where each thread reads a 32-byte pair at a
// ~32B stride → uncoalesced, ~25% of T4 peak BW). Lane l → uint32 l → pair=l>>3, g=l&7
// (identical indexing to mmvq_large's qs[pair*32 + g*4]); per-pair dot is reduced over
// the pair's 8 lanes with an 8-wide shfl_xor; lane g==0 applies the Q4_K scales.
extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_q4_k_mmvq_coalesced(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int superblocks_per_row = k / 256;
    const int num_chunks = k / 32;

    extern __shared__ uint8_t s_dyn[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(s_dyn);
    half*   s_dx = reinterpret_cast<half*>(s_xq + num_chunks * 32);
    half*   s_sx = s_dx + num_chunks;

    __shared__ float s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int nwarps  = blockDim.x >> 5;

    // ── Stage 1: quantize x → INT8 per 32-element chunk (identical to mmvq_large) ──
    for (int c = warp_id; c < num_chunks; c += nwarps)
    {
        float v = __half2float(x[c * 32 + lane]);
        float a = fabsf(v);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, offset));
        float d_x = __fdiv_rn(a, 127.0f);                       // #1499: d = amax/127 (IEEE) ...
        float inv_scale = (a > 0.0f) ? __frcp_rn(d_x) : 0.0f;    //        id = 1/d (IEEE), q = rne(v*id): the CPU/Vulkan Q8_1 contract
        int qi = __float2int_rn(__fmul_rn(v, inv_scale));
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        s_xq[c * 32 + lane] = (int8_t)qi;
        int s = qi;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            s += __shfl_xor_sync(0xFFFFFFFF, s, offset);
        if (lane == 0) { s_dx[c] = __float2half(d_x); s_sx[c] = __float2half((float)s); }
    }
    __syncthreads();

    // ── Stage 2: warp per super-block; 32 lanes read the 32 qs uint32 coalesced ──
    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 144;
    const int pair = lane >> 3;   // 0..3 — which sub-block pair this lane belongs to
    const int g    = lane & 7;    // 0..7 — uint32 within the pair's 32-byte qs slice
    float acc = 0.0f;

    for (int sb = warp_id; sb < superblocks_per_row; sb += nwarps)
    {
        const uint8_t* block = w_row + sb * 144;
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(block + 16);
        uint32_t qpacked = qs32[lane];                 // coalesced 128-byte load across the warp
        int lo = (int)(qpacked & 0x0F0F0F0F);          // even sub-block nibbles
        int hi = (int)((qpacked >> 4) & 0x0F0F0F0F);   // odd  sub-block nibbles

        int chunk_even = sb * 8 + pair * 2;
        int chunk_odd  = sb * 8 + pair * 2 + 1;
        int xq_e = *reinterpret_cast<const int*>(s_xq + chunk_even * 32 + g * 4);
        int xq_o = *reinterpret_cast<const int*>(s_xq + chunk_odd  * 32 + g * 4);

        int dot0 = __dp4a(lo, xq_e, 0);
        int dot1 = __dp4a(hi, xq_o, 0);

        // Reduce the 8 lanes of each pair (xor by 4,2,1 stays within the 8-aligned group).
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1)
        {
            dot0 += __shfl_xor_sync(0xFFFFFFFF, dot0, offset);
            dot1 += __shfl_xor_sync(0xFFFFFFFF, dot1, offset);
        }

        if (g == 0)
        {
            float d    = __half2float(*reinterpret_cast<const half*>(block));
            float dmin = __half2float(*reinterpret_cast<const half*>(block + 2));
            const uint8_t* scales_raw = block + 4;
            int sb_even = pair * 2, sb_odd = pair * 2 + 1;
            int sc0, m0, sc1, m1;
            if (sb_even < 4)
            {
                sc0 = scales_raw[sb_even]     & 0x3F; m0 = scales_raw[sb_even + 4] & 0x3F;
                sc1 = scales_raw[sb_odd]      & 0x3F; m1 = scales_raw[sb_odd + 4]  & 0x3F;
            }
            else
            {
                sc0 = (scales_raw[sb_even + 4] & 0x0F) | ((scales_raw[sb_even - 4] >> 6) << 4);
                m0  = (scales_raw[sb_even + 4] >> 4)   | ((scales_raw[sb_even]     >> 6) << 4);
                sc1 = (scales_raw[sb_odd + 4]  & 0x0F) | ((scales_raw[sb_odd - 4]  >> 6) << 4);
                m1  = (scales_raw[sb_odd + 4]  >> 4)   | ((scales_raw[sb_odd]      >> 6) << 4);
            }
            float dx_e = __half2float(s_dx[chunk_even]), dx_o = __half2float(s_dx[chunk_odd]);
            float sx_e = __half2float(s_sx[chunk_even]), sx_o = __half2float(s_sx[chunk_odd]);
            acc += dx_e * (d * (float)sc0 * (float)dot0 - dmin * (float)m0 * sx_e);
            acc += dx_o * (d * (float)sc1 * (float)dot1 - dmin * (float)m1 * sx_o);
        }
    }

    // ── Stage 3: warp-reduce acc (only g==0 lanes are non-zero) → 4-warp fan-in → y ──
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);
    if (lane == 0) s_warp_partials[warp_id] = acc;
    __syncthreads();
    if (warp_id == 0)
    {
        float v = (lane < nwarps) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0) y[row] = __float2half(v);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Q4_K MMVQ LLAMACPP — llama.cpp-faithful coalesced-read / accumulate-once
// design (issue #125: perf(cuda) llama.cpp-faithful coalesced+accumulate-once
// Q4_K MMVQ decode kernel). Combines the two properties that #363's
// quantized_gemv_q4_k_mmvq_coalesced (above) and quantized_gemv_q4_k_mmvq_large
// each got half right:
//
//   - mmvq_coalesced reads each super-block's 128 bytes of qs as ONE coalesced
//     warp-wide transaction (good), but reduces the 8 lanes of every pair with
//     an 8-wide shfl_xor INSIDE the super-block loop (bad) — the per-iteration
//     reduction overhead dominates because there's too little work between
//     reductions, which is why it measured 3x SLOWER (36.4 vs 109 tok/s,
//     Kaggle T4, 1B Q4_K_M) despite being bit-exact.
//   - mmvq_large accumulates a running per-thread register across MANY
//     (superblock, pair) units with exactly ONE reduction at the very end
//     (good — this is where its speed comes from), but each thread's qs read
//     is `w_row + sb*144` at a per-thread-varying sb, landing 144 bytes apart
//     across the warp — not coalesced (bad, ~25% of T4 peak BW).
//
// This kernel takes coalesced's warp-per-superblock addressing (so the 128 B
// qs read coalesces into one transaction) but defers ALL cross-lane
// combination to the final Stage-3 reduction, exactly like mmvq_large. Each
// lane owns one of the 32 uint32 qs words of a super-block (pair = lane>>3
// selects which of the 4 sub-block pairs; g = lane&7 selects which of the 8
// g-cells within that pair). Every lane always accumulates its own dp4a
// partial times the pair's (d, sc) scale into its running `acc` register —
// this is valid because dp4a partials sum linearly across the 8 lanes of a
// pair, and the eventual 32-wide Stage-3 reduction performs exactly that sum.
// The `dmin`-side subtraction term is a per-pair (not per-lane) constant, so
// only lane g==0 folds it in (once per pair per super-block) to avoid
// counting it 8x. The loop advances the WHOLE warp to the next super-block
// together (strided by nwarps), never switching per-lane strides mid-flight.
//
// Net effect vs mmvq_large: same coalesced 128 B qs transaction as
// mmvq_coalesced, but zero intra-loop reductions — only the same single
// end-of-row reduction mmvq_large already pays for. Opt-in via
// DOTLLM_CUDA_MMVQ_LLAMACPP=1 (see CudaKernels.cs); mmvq_large stays the
// default and mmvq_coalesced stays in the tree as the known-bad reference.
extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_q4_k_mmvq_llamacpp(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int superblocks_per_row = k / 256;
    const int num_chunks = k / 32;

    // Dynamic shmem layout identical to mmvq_large / mmvq_coalesced.
    extern __shared__ uint8_t s_dyn[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(s_dyn);
    half*   s_dx = reinterpret_cast<half*>(s_xq + num_chunks * 32);
    half*   s_sx = s_dx + num_chunks;

    __shared__ float s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int nwarps  = blockDim.x >> 5;

    // ── Stage 1: quantize x → INT8 per 32-element chunk (identical to mmvq_large) ──
    for (int c = warp_id; c < num_chunks; c += nwarps)
    {
        float v = __half2float(x[c * 32 + lane]);
        float a = fabsf(v);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, offset));
        float d_x = __fdiv_rn(a, 127.0f);                       // #1499: d = amax/127 (IEEE) ...
        float inv_scale = (a > 0.0f) ? __frcp_rn(d_x) : 0.0f;    //        id = 1/d (IEEE), q = rne(v*id): the CPU/Vulkan Q8_1 contract
        int qi = __float2int_rn(__fmul_rn(v, inv_scale));
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        s_xq[c * 32 + lane] = (int8_t)qi;
        int s = qi;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            s += __shfl_xor_sync(0xFFFFFFFF, s, offset);
        if (lane == 0) { s_dx[c] = __float2half(d_x); s_sx[c] = __float2half((float)s); }
    }
    __syncthreads();

    // ── Stage 2: warp per super-block, coalesced 128 B qs read, accumulate-once ──
    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 144;
    const int pair = lane >> 3;   // 0..3 — which sub-block pair this lane belongs to
    const int g    = lane & 7;    // 0..7 — uint32 within the pair's 32-byte qs slice
    float acc = 0.0f;

    for (int sb = warp_id; sb < superblocks_per_row; sb += nwarps)
    {
        const uint8_t* block = w_row + sb * 144;
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(block + 16);
        uint32_t qpacked = qs32[lane];                 // coalesced 128-byte load across the warp
        int lo = (int)(qpacked & 0x0F0F0F0F);          // even sub-block nibbles
        int hi = (int)((qpacked >> 4) & 0x0F0F0F0F);   // odd  sub-block nibbles

        int chunk_even = sb * 8 + pair * 2;
        int chunk_odd  = sb * 8 + pair * 2 + 1;
        int xq_e = *reinterpret_cast<const int*>(s_xq + chunk_even * 32 + g * 4);
        int xq_o = *reinterpret_cast<const int*>(s_xq + chunk_odd  * 32 + g * 4);

        // Per-lane dp4a partial (1/8th of the pair's dot product) — NOT reduced
        // across the pair's 8 lanes here. Summed implicitly by Stage 3 below.
        int dot0 = __dp4a(lo, xq_e, 0);
        int dot1 = __dp4a(hi, xq_o, 0);

        float d    = __half2float(*reinterpret_cast<const half*>(block));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 2));
        const uint8_t* scales_raw = block + 4;
        int sb_even = pair * 2, sb_odd = pair * 2 + 1;
        int sc0, m0, sc1, m1;
        if (sb_even < 4)
        {
            sc0 = scales_raw[sb_even]     & 0x3F; m0 = scales_raw[sb_even + 4] & 0x3F;
            sc1 = scales_raw[sb_odd]      & 0x3F; m1 = scales_raw[sb_odd + 4]  & 0x3F;
        }
        else
        {
            sc0 = (scales_raw[sb_even + 4] & 0x0F) | ((scales_raw[sb_even - 4] >> 6) << 4);
            m0  = (scales_raw[sb_even + 4] >> 4)   | ((scales_raw[sb_even]     >> 6) << 4);
            sc1 = (scales_raw[sb_odd + 4]  & 0x0F) | ((scales_raw[sb_odd - 4]  >> 6) << 4);
            m1  = (scales_raw[sb_odd + 4]  >> 4)   | ((scales_raw[sb_odd]      >> 6) << 4);
        }

        float dx_e = __half2float(s_dx[chunk_even]), dx_o = __half2float(s_dx[chunk_odd]);

        // Linear dot-product term: valid per-lane (sums correctly across the
        // pair's 8 lanes once Stage 3 reduces the whole warp).
        acc += dx_e * d * (float)sc0 * (float)dot0;
        acc += dx_o * d * (float)sc1 * (float)dot1;

        // dmin-side term is a per-pair constant (independent of g) — fold it
        // in exactly once via lane g==0 so Stage 3 doesn't sum it 8x.
        if (g == 0)
        {
            float sx_e = __half2float(s_sx[chunk_even]), sx_o = __half2float(s_sx[chunk_odd]);
            acc -= dx_e * dmin * (float)m0 * sx_e;
            acc -= dx_o * dmin * (float)m1 * sx_o;
        }
    }

    // ── Stage 3: single warp-shfl reduction → 4-warp shmem fan-in → y ──
    // (identical to mmvq_large's Stage 3 — the only reduction this kernel pays.)
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);
    if (lane == 0) s_warp_partials[warp_id] = acc;
    __syncthreads();
    if (warp_id == 0)
    {
        float v = (lane < nwarps) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0) y[row] = __float2half(v);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Q2_K MMVQ-large — same 1-row-per-block structure, Q2_K weight decode.
//
// Q2_K has 16 sub-blocks per super-block (16 elements each, like Q6_K), with
// 4-bit packed scale + 4-bit packed dmin per sub-block. Each 32-element input
// chunk holds TWO Q2_K sub-blocks, so we use the Q6_K-style per-half-chunk
// sums (s_sx2[c*2 + isc]) populated in Stage 1.
//
// Cell layout per super-block: 16 sub-blocks × 4 g = 64 cells/sb.
// For k=4096 → 16 sb × 16 = 256 units / 128 threads = 2 units per thread.
// Unit decomposition: slot ∈ [0, 16) decodes as q_quad = slot >> 1, isc = slot & 1.

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_q2_k_mmvq_large(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int superblocks_per_row = k / 256;
    const int num_chunks = k / 32;

    // Dynamic shmem: [s_xq | s_dx | s_sx2]. See Q2_K MMQ above for layout.
    extern __shared__ uint8_t s_dyn[];
    int8_t* s_xq  = reinterpret_cast<int8_t*>(s_dyn);
    half*   s_dx  = reinterpret_cast<half*>(s_xq + num_chunks * 32);
    half*   s_sx2 = s_dx + num_chunks;            // [a, b] per chunk

    __shared__ float   s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // ── Stage 1: input quantization with per-half-chunk sums (mirrors Q6_K) ─
    for (int c = warp_id; c < num_chunks; c += MMVQ_LARGE_NWARPS)
    {
        float v = __half2float(x[c * 32 + lane]);
        float a = fabsf(v);

        // Full warp max for dx (chunk-wide scale).
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float other = __shfl_xor_sync(0xFFFFFFFF, a, offset);
            a = fmaxf(a, other);
        }

        float d_x = __fdiv_rn(a, 127.0f);                       // #1499: d = amax/127 (IEEE) ...
        float inv_scale = (a > 0.0f) ? __frcp_rn(d_x) : 0.0f;    //        id = 1/d (IEEE), q = rne(v*id): the CPU/Vulkan Q8_1 contract
        int qi = __float2int_rn(__fmul_rn(v, inv_scale));
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        s_xq[c * 32 + lane] = (int8_t)qi;

        // Half-warp sum: stop at offset=8 so lanes 0..15 and 16..31 stay isolated.
        int s = qi;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1)
            s += __shfl_xor_sync(0xFFFFFFFF, s, offset);

        if (lane == 0)
        {
            s_dx[c] = __float2half(d_x);
            s_sx2[c * 2 + 0] = __float2half((float)s);
        }
        if (lane == 16)
        {
            s_sx2[c * 2 + 1] = __float2half((float)s);
        }
    }

    __syncthreads();

    // ── Stage 2: dp4a accumulation across (sb, slot) units ─────────────────
    // Each (super-block, slot) is one Q2_K 16-element sub-block (4 dp4a). slot
    // ∈ [0, 16) decodes as q_quad = slot >> 1, isc = slot & 1. Total units per
    // row = superblocks_per_row * 16. For k=4096 → 256 units = 2 per thread.
    const int total_units = superblocks_per_row * 16;
    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 84;
    float acc = 0.0f;

    for (int unit = tid; unit < total_units; unit += MMVQ_LARGE_THREADS)
    {
        int sb   = unit >> 4;            // unit / 16
        int slot = unit & 15;            // 0..15
        int q_quad = slot >> 1;          // 0..7
        int isc    = slot & 1;           // 0..1

        const uint8_t* block  = w_row + sb * 84;
        const uint8_t* scales = block;
        const uint8_t* qs     = block + 16;
        float d    = __half2float(*reinterpret_cast<const half*>(block + 80));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 82));

        int sub = q_quad * 2 + isc;              // sub-block index 0..15
        int sc  = scales[sub] & 0x0F;            // 4-bit scale
        int dm  = (scales[sub] >> 4) & 0x0F;     // 4-bit dmin coef

        // Transposed 2-bit layout (#498): the sub-block's 16 elements are 16
        // CONTIGUOUS bytes, every one read at the same shift.
        const uint8_t* sub_qs = qs + 32 * (sub >> 3) + 16 * (sub & 1);
        const int sh = ((sub >> 1) & 0x3) << 1;
        int chunk_idx = sb * 8 + q_quad;
        int l_base = isc * 16;
        const int8_t* xq = s_xq + chunk_idx * 32 + l_base;

        int dot = 0;
        // 16 elements / 4 per dp4a = 4 dp4a calls. Element sub*16 + 4g+j is
        // bit-pair `sh` of byte sub_qs[4g + j].
        #pragma unroll
        for (int g = 0; g < 4; g++)
        {
            int q0  = (int)((sub_qs[4 * g + 0] >> sh) & 0x3);
            int q1  = (int)((sub_qs[4 * g + 1] >> sh) & 0x3);
            int q2v = (int)((sub_qs[4 * g + 2] >> sh) & 0x3);
            int q3  = (int)((sub_qs[4 * g + 3] >> sh) & 0x3);
            int wpack = (q0 & 0xFF)
                      | ((q1 & 0xFF) << 8)
                      | ((q2v & 0xFF) << 16)
                      | ((q3 & 0xFF) << 24);
            int xpack = *reinterpret_cast<const int*>(xq + 4 * g);
            dot = __dp4a(wpack, xpack, dot);
        }

        float dx = __half2float(s_dx[chunk_idx]);
        float sx = __half2float(s_sx2[chunk_idx * 2 + isc]);

        // Per-element identity:
        //   Σ (d*sc*q - dmin*dm) * x  ≈  dx * (d*sc * Σ q*xq  -  dmin*dm * Σ xq)
        acc += dx * (d * (float)sc * (float)dot - dmin * (float)dm * sx);
    }

    // ── Stage 3: warp-shfl reduction → 4-warp shmem fan-in → final sum ──
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    if (lane == 0)
        s_warp_partials[warp_id] = acc;

    __syncthreads();

    if (warp_id == 0)
    {
        float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[row] = __float2half(v);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Q5_K MMVQ-large — same 1-row-per-block structure, Q5_K weight decode.
//
// Cell layout per super-block: 8 sub-blocks × 8 g = 64 cells/sb.
// Each sub-block = one 32-element chunk with its own scale and 5-bit quants.
// For k=4096 → 16 sb × 64 = 1024 cells / 128 threads = 8 cells per thread.

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_q5_k_mmvq_large(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int superblocks_per_row = k / 256;
    const int num_chunks = k / 32;

    // Dynamic shmem: [s_xq | s_dx | s_sx]. See Q4_K MMQ above for layout.
    extern __shared__ uint8_t s_dyn[];
    int8_t* s_xq = reinterpret_cast<int8_t*>(s_dyn);
    half*   s_dx = reinterpret_cast<half*>(s_xq + num_chunks * 32);
    half*   s_sx = s_dx + num_chunks;

    __shared__ float   s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // ── Stage 1: input quantization (identical to Q4_K MMVQ-large) ─────
    for (int c = warp_id; c < num_chunks; c += MMVQ_LARGE_NWARPS)
    {
        float v = __half2float(x[c * 32 + lane]);
        float a = fabsf(v);

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float other = __shfl_xor_sync(0xFFFFFFFF, a, offset);
            a = fmaxf(a, other);
        }

        float d_x = __fdiv_rn(a, 127.0f);                       // #1499: d = amax/127 (IEEE) ...
        float inv_scale = (a > 0.0f) ? __frcp_rn(d_x) : 0.0f;    //        id = 1/d (IEEE), q = rne(v*id): the CPU/Vulkan Q8_1 contract
        int qi = __float2int_rn(__fmul_rn(v, inv_scale));
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        s_xq[c * 32 + lane] = (int8_t)qi;

        int s = qi;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            s += __shfl_xor_sync(0xFFFFFFFF, s, offset);

        if (lane == 0)
        {
            s_dx[c] = __float2half(d_x);
            s_sx[c] = __float2half((float)s);
        }
    }

    __syncthreads();

    // ── Stage 2: dp4a accumulation across (sb, sub) units ──────────────
    // Each (super-block, sub-block) is one work unit (8 g-cells, 8 dp4a, with
    // constant per-sub scales sc/m). Total units per row = superblocks_per_row * 8.
    // For k=4096 → 128 units exactly = 1 unit per thread; for k=12288 → 384 units = 3 each.
    const int total_units = superblocks_per_row * 8;
    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 176;
    float acc = 0.0f;

    for (int unit = tid; unit < total_units; unit += MMVQ_LARGE_THREADS)
    {
        int sb = unit >> 3;            // unit / 8
        int sub = unit & 7;            // 0..7

        const uint8_t* block = w_row + sb * 176;
        float d    = __half2float(*reinterpret_cast<const half*>(block));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 2));
        const uint8_t* scales_raw = block + 4;
        const uint8_t* qh = block + 16;
        const uint8_t* qs = block + 48;

        int sc, m;
        if (sub < 4)
        {
            sc = scales_raw[sub] & 0x3F;
            m  = scales_raw[sub + 4] & 0x3F;
        }
        else
        {
            sc = (scales_raw[sub + 4] & 0x0F) | ((scales_raw[sub - 4] >> 6) << 4);
            m  = (scales_raw[sub + 4] >> 4)   | ((scales_raw[sub]     >> 6) << 4);
        }

        int chunk_idx = sb * 8 + sub;
        const int8_t* xq = s_xq + chunk_idx * 32;
        const int pair_idx = sub >> 1;
        const int nibble_half = sub & 1;

        int dot = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++)
        {
            int pos0 = 4 * g;
            int p0 = qs[pair_idx * 32 + pos0 + 0];
            int p1 = qs[pair_idx * 32 + pos0 + 1];
            int p2 = qs[pair_idx * 32 + pos0 + 2];
            int p3 = qs[pair_idx * 32 + pos0 + 3];
            int q0 = ((p0 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 0] >> sub) & 1) << 4);
            int q1 = ((p1 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 1] >> sub) & 1) << 4);
            int q2 = ((p2 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 2] >> sub) & 1) << 4);
            int q3 = ((p3 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 3] >> sub) & 1) << 4);

            int wpack = (q0 & 0xFF) | ((q1 & 0xFF) << 8)
                      | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
            int xpack = *reinterpret_cast<const int*>(xq + 4 * g);

            dot = __dp4a(wpack, xpack, dot);
        }

        float dx = __half2float(s_dx[chunk_idx]);
        float sx = __half2float(s_sx[chunk_idx]);
        acc += dx * (d * (float)sc * (float)dot - dmin * (float)m * sx);
    }

    // ── Stage 3: warp-shfl reduction → 4-warp shmem fan-in → final sum ──
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    if (lane == 0)
        s_warp_partials[warp_id] = acc;

    __syncthreads();

    if (warp_id == 0)
    {
        float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[row] = __float2half(v);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Q6_K MMVQ-large — same 1-row-per-block structure, Q6_K weight decode.
//
// Q6_K has 16 sub-blocks per super-block (16 elements each, vs 32 for Q4/5_K),
// no dmin term, and per-half-chunk x sums. The cell decomposition unrolls the
// 4-row kernel's nested (half, q_quad, isc) loop into a flat (sb, slot, g)
// indexing where slot ∈ [0, 16) covers the 16 sub-blocks (2 halves × 4 q_quads
// × 2 isc) and g ∈ [0, 4) covers the 4 dp4a calls per sub-block.
//
// Cell layout per super-block: 16 sub-blocks × 4 g = 64 cells/sb.
// For k=4096 → 16 sb × 64 = 1024 cells / 128 threads = 8 cells per thread.

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_q6_k_mmvq_large(
    const uint8_t* __restrict__ weight,
    const half* __restrict__ x,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int superblocks_per_row = k / 256;
    const int num_chunks = k / 32;

    // Dynamic shmem: [s_xq | s_dx | s_sx2]. See Q6_K MMQ above for layout.
    extern __shared__ uint8_t s_dyn[];
    int8_t* s_xq  = reinterpret_cast<int8_t*>(s_dyn);
    half*   s_dx  = reinterpret_cast<half*>(s_xq + num_chunks * 32);
    half*   s_sx2 = s_dx + num_chunks;            // [a, b] per chunk

    __shared__ float   s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // ── Stage 1: input quantization with per-half-chunk sums ───────────
    for (int c = warp_id; c < num_chunks; c += MMVQ_LARGE_NWARPS)
    {
        float v = __half2float(x[c * 32 + lane]);
        float a = fabsf(v);

        // Full warp max for dx (chunk-wide scale).
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            float other = __shfl_xor_sync(0xFFFFFFFF, a, offset);
            a = fmaxf(a, other);
        }

        float d_x = __fdiv_rn(a, 127.0f);                       // #1499: d = amax/127 (IEEE) ...
        float inv_scale = (a > 0.0f) ? __frcp_rn(d_x) : 0.0f;    //        id = 1/d (IEEE), q = rne(v*id): the CPU/Vulkan Q8_1 contract
        int qi = __float2int_rn(__fmul_rn(v, inv_scale));
        qi = qi > 127 ? 127 : (qi < -127 ? -127 : qi);
        s_xq[c * 32 + lane] = (int8_t)qi;

        // Half-warp sum: stop at offset=8 so lanes 0..15 and 16..31 stay isolated.
        int s = qi;
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1)
            s += __shfl_xor_sync(0xFFFFFFFF, s, offset);

        if (lane == 0)
        {
            s_dx[c] = __float2half(d_x);
            s_sx2[c * 2 + 0] = __float2half((float)s);
        }
        if (lane == 16)
        {
            s_sx2[c * 2 + 1] = __float2half((float)s);
        }
    }

    __syncthreads();

    // ── Stage 2: dp4a accumulation across (sb, slot) units ────────────
    // Each (super-block, slot) is one Q6_K 16-element sub-block (4 dp4a).
    // slot ∈ [0, 16) decodes as: half_idx = slot >> 3, q_quad = (slot >> 1) & 3,
    // isc = slot & 1. Total units per row = superblocks_per_row * 16.
    // For k=4096 → 256 units = 2 per thread; for k=12288 → 768 units = 6 each.
    const int total_units = superblocks_per_row * 16;
    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 210;
    float acc = 0.0f;

    for (int unit = tid; unit < total_units; unit += MMVQ_LARGE_THREADS)
    {
        int sb = unit >> 4;            // unit / 16
        int slot = unit & 15;          // 0..15

        int half_idx = slot >> 3;      // 0..1
        int q_quad   = (slot >> 1) & 3; // 0..3
        int isc      = slot & 1;        // 0..1

        const uint8_t* block = w_row + sb * 210;
        const uint8_t* ql = block;
        const uint8_t* qh = block + 128;
        const int8_t*  scales = reinterpret_cast<const int8_t*>(block + 192);
        float d = __half2float(*reinterpret_cast<const half*>(block + 208));

        const uint8_t* ql_half = ql + half_idx * 64;
        const uint8_t* qh_half = qh + half_idx * 32;
        const int8_t*  sc_half = scales + half_idx * 8;

        int ql_offset = (q_quad & 1) * 32;
        int ql_shift  = (q_quad & 2) << 1;   // 0 or 4
        int qh_shift  = q_quad << 1;         // 0,2,4,6
        int chunk_idx = sb * 8 + half_idx * 4 + q_quad;
        int sc = sc_half[q_quad * 2 + isc];

        int l_base = isc * 16;
        const int8_t* xq = s_xq + chunk_idx * 32 + l_base;

        int dot = 0;
        #pragma unroll
        for (int g = 0; g < 4; g++)
        {
            int wpack = 0;
            #pragma unroll
            for (int b = 0; b < 4; b++)
            {
                int l = l_base + g * 4 + b;
                int q = ((ql_half[l + ql_offset] >> ql_shift) & 0x0F)
                      | (((qh_half[l] >> qh_shift) & 3) << 4);
                wpack |= (q & 0xFF) << (b * 8);
            }
            int xpack = *reinterpret_cast<const int*>(xq + 4 * g);
            dot = __dp4a(wpack, xpack, dot);
        }

        float dx = __half2float(s_dx[chunk_idx]);
        float sx = __half2float(s_sx2[chunk_idx * 2 + isc]);

        acc += dx * d * (float)sc * ((float)dot - 32.0f * sx);
    }

    // ── Stage 3: warp-shfl reduction → 4-warp shmem fan-in → final sum ──
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    if (lane == 0)
        s_warp_partials[warp_id] = acc;

    __syncthreads();

    if (warp_id == 0)
    {
        float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[row] = __float2half(v);
    }
}

// ============================================================================
// PRE-QUANTIZED VARIANTS (`_preq`)
//
// These kernels skip Stage 1 entirely. The host launches `quantize_x_to_q8_1`
// once per input vector to populate device-resident scratch buffers, then
// passes those pointers into the GEMV. This eliminates the redundant Stage 1
// work that the on-the-fly kernels run once per CUDA block (n times for
// MMVQ-large, n/4 times for MMQ-4-rows).
//
// Scratch layout (matches the in-kernel s_xq/s_dx/s_sx[2] for Q6_K):
//   const int8_t* xq   [num_chunks * 32]
//   const half*   dx   [num_chunks]
//   const half*   sx2  [num_chunks * 2]   per-half-chunk sums (lo, hi)
//
// Q4_K / Q5_K consume the full-chunk sum lazily as sx2[c*2+0] + sx2[c*2+1]
// (one extra integer-as-FP add per chunk-use), so a single scratch layout
// works for all three quant types and the pre-quant kernel writes per-half
// sums identically to Q6_K's existing in-kernel Stage 1.
// ============================================================================

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_iq4_nl_mmq_preq(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    const half*    __restrict__ sx2_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    (void)sx2_in;

    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    if (row_base >= n) return;
    const int rows_in_block = (n - row_base) < MMQ_ROWS_PER_BLOCK
                                  ? (n - row_base)
                                  : MMQ_ROWS_PER_BLOCK;

    const int blocks_per_row = k / 32;
    __shared__ float s_acc[MMQ_ROWS_PER_BLOCK * 256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int r = 0; r < MMQ_ROWS_PER_BLOCK; r++)
        s_acc[r * 256 + tid] = 0.0f;
    __syncthreads();

    const int total_units = rows_in_block * blocks_per_row;
    for (int unit = tid; unit < total_units; unit += blockDim.x)
    {
        int r = unit / blocks_per_row;
        int b = unit % blocks_per_row;
        int row = row_base + r;

        const uint8_t* w_row = weight + (size_t)row * blocks_per_row * 18;
        const uint8_t* block = w_row + b * 18;
        float d = __half2float(*reinterpret_cast<const half*>(block));
        float dx = __half2float(dx_in[b]);
        const uint8_t* qs = block + 2;
        const int8_t* xq = xq_in + b * 32;

        int dot = 0;
        #pragma unroll
        for (int g = 0; g < 4; g++)
        {
            int wpack_lo = 0;
            int wpack_hi = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                uint8_t packed = qs[g * 4 + j];
                wpack_lo |= ((int)kvalues_iq4nl_mmq[packed & 0x0F] & 0xFF) << (j * 8);
                wpack_hi |= ((int)kvalues_iq4nl_mmq[packed >> 4] & 0xFF) << (j * 8);
            }

            int xpack_lo = *reinterpret_cast<const int*>(xq + g * 4);
            int xpack_hi = *reinterpret_cast<const int*>(xq + 16 + g * 4);
            dot = __dp4a(wpack_lo, xpack_lo, dot);
            dot = __dp4a(wpack_hi, xpack_hi, dot);
        }

        s_acc[r * 256 + tid] += d * dx * (float)dot;
    }
    __syncthreads();

    if (warp_id < rows_in_block)
    {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            v += s_acc[warp_id * 256 + i * 32 + lane];

        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            y[row_base + warp_id] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_iq4_xs_mmq_preq(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    const half*    __restrict__ sx2_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    (void)sx2_in;

    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    if (row_base >= n) return;
    const int rows_in_block = (n - row_base) < MMQ_ROWS_PER_BLOCK
                                  ? (n - row_base)
                                  : MMQ_ROWS_PER_BLOCK;

    const int superblocks_per_row = k / 256;
    __shared__ float s_acc[MMQ_ROWS_PER_BLOCK * 256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int r = 0; r < MMQ_ROWS_PER_BLOCK; r++)
        s_acc[r * 256 + tid] = 0.0f;
    __syncthreads();

    const int total_units = rows_in_block * superblocks_per_row * 8;
    for (int unit = tid; unit < total_units; unit += blockDim.x)
    {
        int row_unit = unit / (superblocks_per_row * 8);
        int rem = unit - row_unit * superblocks_per_row * 8;
        int sb = rem >> 3;
        int ib = rem & 7;
        int row = row_base + row_unit;

        const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 136;
        const uint8_t* block = w_row + sb * 136;
        float d = __half2float(*reinterpret_cast<const half*>(block));
        uint16_t scales_h = (uint16_t)block[2] | ((uint16_t)block[3] << 8);
        const uint8_t* scales_l = block + 4;
        const uint8_t* qs = block + 8;

        int low = (scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
        int high = (scales_h >> (2 * ib)) & 0x03;
        int ls = low | (high << 4);
        float dl = d * (float)(ls - 32);

        int chunk_idx = sb * 8 + ib;
        float dx = __half2float(dx_in[chunk_idx]);
        const uint8_t* sub_qs = qs + ib * 16;
        const int8_t* xq = xq_in + chunk_idx * 32;

        int dot = 0;
        #pragma unroll
        for (int g = 0; g < 4; g++)
        {
            int wpack_lo = 0;
            int wpack_hi = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                uint8_t packed = sub_qs[g * 4 + j];
                wpack_lo |= ((int)kvalues_iq4nl_mmq[packed & 0x0F] & 0xFF) << (j * 8);
                wpack_hi |= ((int)kvalues_iq4nl_mmq[packed >> 4] & 0xFF) << (j * 8);
            }

            int xpack_lo = *reinterpret_cast<const int*>(xq + g * 4);
            int xpack_hi = *reinterpret_cast<const int*>(xq + 16 + g * 4);
            dot = __dp4a(wpack_lo, xpack_lo, dot);
            dot = __dp4a(wpack_hi, xpack_hi, dot);
        }

        s_acc[row_unit * 256 + tid] += dl * dx * (float)dot;
    }
    __syncthreads();

    if (warp_id < rows_in_block)
    {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            v += s_acc[warp_id * 256 + i * 32 + lane];

        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            y[row_base + warp_id] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_q2_k_mmq_preq(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    const half*    __restrict__ sx2_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    if (row_base >= n) return;
    const int rows_in_block = (n - row_base) < MMQ_ROWS_PER_BLOCK
                                  ? (n - row_base)
                                  : MMQ_ROWS_PER_BLOCK;

    const int superblocks_per_row = k / 256;

    __shared__ float s_acc[MMQ_ROWS_PER_BLOCK * 256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int r = 0; r < MMQ_ROWS_PER_BLOCK; r++)
        s_acc[r * 256 + tid] = 0.0f;

    __syncthreads();

    // Stage 2: dp4a accumulation. Same shape as quantized_gemv_q2_k_mmq's Stage 2,
    // except the per-chunk INT8 packs / dx / per-half-chunk sums come from device
    // scratch populated upstream by quantize_x_to_q8_1 (matching Q6_K's layout).
    const int total_units = rows_in_block * superblocks_per_row;

    for (int unit = tid; unit < total_units; unit += blockDim.x)
    {
        int r = unit / superblocks_per_row;
        int sb = unit % superblocks_per_row;
        int row = row_base + r;

        const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 84;
        const uint8_t* block = w_row + sb * 84;
        const uint8_t* scales = block;
        const uint8_t* qs = block + 16;
        float d    = __half2float(*reinterpret_cast<const half*>(block + 80));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 82));

        float row_acc = 0.0f;

        // 8 chunks per super-block, each chunk covers 2 sub-blocks (isc=0,1).
        #pragma unroll
        for (int q_quad = 0; q_quad < 8; q_quad++)
        {
            int chunk_idx = sb * 8 + q_quad;

            #pragma unroll
            for (int isc = 0; isc < 2; isc++)
            {
                int sub = q_quad * 2 + isc;              // sub-block index 0..15
                int sc  = scales[sub] & 0x0F;            // 4-bit scale
                int dm  = (scales[sub] >> 4) & 0x0F;     // 4-bit dmin coef

                // Transposed 2-bit layout (#498): the sub-block's 16 elements are
                // 16 CONTIGUOUS bytes, every one read at the same shift.
                const uint8_t* sub_qs = qs + 32 * (sub >> 3) + 16 * (sub & 1);
                const int sh = ((sub >> 1) & 0x3) << 1;
                int l_base = isc * 16;
                const int8_t* xq = xq_in + chunk_idx * 32 + l_base;

                int dot = 0;
                // 16 elements / 4 per dp4a = 4 dp4a calls. Element sub*16 + 4g+j
                // is bit-pair `sh` of byte sub_qs[4g + j].
                #pragma unroll
                for (int g = 0; g < 4; g++)
                {
                    int q0  = (int)((sub_qs[4 * g + 0] >> sh) & 0x3);
                    int q1  = (int)((sub_qs[4 * g + 1] >> sh) & 0x3);
                    int q2v = (int)((sub_qs[4 * g + 2] >> sh) & 0x3);
                    int q3  = (int)((sub_qs[4 * g + 3] >> sh) & 0x3);
                    int wpack = (q0 & 0xFF)
                              | ((q1 & 0xFF) << 8)
                              | ((q2v & 0xFF) << 16)
                              | ((q3 & 0xFF) << 24);
                    int xpack = *reinterpret_cast<const int*>(xq + 4 * g);
                    dot = __dp4a(wpack, xpack, dot);
                }

                float dx = __half2float(dx_in[chunk_idx]);
                float sx = __half2float(sx2_in[chunk_idx * 2 + isc]);

                // Per-element identity:
                //   Σ (d*sc*q - dmin*dm) * x  ≈  dx * (d*sc * Σ q*xq  -  dmin*dm * Σ xq)
                row_acc += dx * (d * (float)sc * (float)dot - dmin * (float)dm * sx);
            }
        }

        s_acc[r * 256 + tid] += row_acc;
    }
    __syncthreads();

    // Stage 3: per-row reduction (same shape as Q4_K/Q5_K/Q6_K _preq).
    if (warp_id < rows_in_block)
    {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            v += s_acc[warp_id * 256 + i * 32 + lane];

        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            y[row_base + warp_id] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_q4_k_mmq_preq(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    const half*    __restrict__ sx2_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    if (row_base >= n) return;
    const int rows_in_block = (n - row_base) < MMQ_ROWS_PER_BLOCK
                                  ? (n - row_base)
                                  : MMQ_ROWS_PER_BLOCK;

    const int superblocks_per_row = k / 256;

    __shared__ float s_acc[MMQ_ROWS_PER_BLOCK * 256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int r = 0; r < MMQ_ROWS_PER_BLOCK; r++)
        s_acc[r * 256 + tid] = 0.0f;

    __syncthreads();

    const int total_units = rows_in_block * superblocks_per_row;
    for (int unit = tid; unit < total_units; unit += blockDim.x)
    {
        int r = unit / superblocks_per_row;
        int sb = unit % superblocks_per_row;
        int row = row_base + r;

        const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 144;
        const uint8_t* block = w_row + sb * 144;
        float d    = __half2float(*reinterpret_cast<const half*>(block));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 2));
        const uint8_t* scales_raw = block + 4;
        const uint8_t* qs = block + 16;

        float row_acc = 0.0f;

        #pragma unroll
        for (int pair = 0; pair < 4; pair++)
        {
            int sb_even = pair * 2;
            int sb_odd  = pair * 2 + 1;

            int sc0, m0, sc1, m1;
            if (sb_even < 4)
            {
                sc0 = scales_raw[sb_even]     & 0x3F;
                m0  = scales_raw[sb_even + 4] & 0x3F;
                sc1 = scales_raw[sb_odd]      & 0x3F;
                m1  = scales_raw[sb_odd + 4]  & 0x3F;
            }
            else
            {
                sc0 = (scales_raw[sb_even + 4] & 0x0F) | ((scales_raw[sb_even - 4] >> 6) << 4);
                m0  = (scales_raw[sb_even + 4] >> 4)   | ((scales_raw[sb_even]     >> 6) << 4);
                sc1 = (scales_raw[sb_odd + 4]  & 0x0F) | ((scales_raw[sb_odd - 4]  >> 6) << 4);
                m1  = (scales_raw[sb_odd + 4]  >> 4)   | ((scales_raw[sb_odd]      >> 6) << 4);
            }

            const uint8_t* pair_qs = qs + pair * 32;
            int chunk_even = sb * 8 + sb_even;
            int chunk_odd  = sb * 8 + sb_odd;

            const int8_t* xq_even = xq_in + chunk_even * 32;
            const int8_t* xq_odd  = xq_in + chunk_odd  * 32;

            int dot0 = 0;
            int dot1 = 0;

            #pragma unroll
            for (int g = 0; g < 8; g++)
            {
                uint32_t qpacked = *reinterpret_cast<const uint32_t*>(pair_qs + g * 4);
                int lo = (int)(qpacked & 0x0F0F0F0F);
                int hi = (int)((qpacked >> 4) & 0x0F0F0F0F);

                int xq_e_packed = *reinterpret_cast<const int*>(xq_even + g * 4);
                int xq_o_packed = *reinterpret_cast<const int*>(xq_odd  + g * 4);

                dot0 = __dp4a(lo, xq_e_packed, dot0);
                dot1 = __dp4a(hi, xq_o_packed, dot1);
            }

            float dx_e = __half2float(dx_in[chunk_even]);
            float dx_o = __half2float(dx_in[chunk_odd]);
            // Full-chunk sum = lo-half + hi-half (Q6_K stores both; Q4_K only needs the sum).
            float sx_e = __half2float(sx2_in[chunk_even * 2 + 0]) + __half2float(sx2_in[chunk_even * 2 + 1]);
            float sx_o = __half2float(sx2_in[chunk_odd  * 2 + 0]) + __half2float(sx2_in[chunk_odd  * 2 + 1]);

            row_acc += dx_e * (d * (float)sc0 * (float)dot0 - dmin * (float)m0 * sx_e);
            row_acc += dx_o * (d * (float)sc1 * (float)dot1 - dmin * (float)m1 * sx_o);
        }

        s_acc[r * 256 + tid] += row_acc;
    }
    __syncthreads();

    if (warp_id < rows_in_block)
    {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            v += s_acc[warp_id * 256 + i * 32 + lane];

        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            y[row_base + warp_id] = __float2half(v);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Q4_K batched-M dp4a MMQ — prefill kernel (issue #349).
//
// Extends quantized_gemv_q4_k_mmq_preq to a BATCH of M activation rows (prefill
// tokens) processed in one launch, instead of one M=1 GEMV per token. The grid
// tiles BOTH output rows (N, MMQ_ROWS_PER_BLOCK=4, same tile as every other MMQ
// kernel in this file) and activation rows (M, MMQ_BATCH_M_TILE=2), so each
// block owns MMQ_ROWS_PER_BLOCK * MMQ_BATCH_M_TILE = 8 warps — one warp per
// (output row, token) pair. Each warp independently walks the full
// superblocks_per_row loop for its pair (lanes split the loop via a stride-32
// loop) and warp-shfl-reduces to one scalar — no shared memory at all.
//
// The DESIGN INTENT (amortization mechanism): all MMQ_BATCH_M_TILE warps assigned
// the SAME output row (different tokens) read the SAME 144-byte weight superblocks
// within a few cycles of each other on the same SM, so L1/L2 cache serves the
// repeat reads. This was intended to let the batched path avoid re-dequantizing the
// whole [n,k] weight matrix to FP16 on every prefill call (the dequant->cuBLAS
// baseline pays that O(n*k) cost regardless of seqLen); see
// docs/perf/MMA_BATCHED_MMQ.md §3a step 2 for the original design rationale.
//
// MEASURED REALITY (Task 6 benchmark sweep, RTX 3060, 2026-08-12): this kernel is
// 2x-51x SLOWER than the dequant->cuBLAS baseline at every tested prefill length
// (-p in {4,8,...,512}), and the gap grows with seqLen instead of shrinking. The
// MMQ_BATCH_M_TILE=2 tile is too narrow for the above L1/L2 reuse to pay off in
// practice — see issue #367 for the root-cause writeup and the wider-tile redesign
// needed before this path can be usefully re-enabled (dispatch is currently gated
// off by default via CudaKernels.MmqBatchedMinSeqLen=int.MaxValue). This does NOT
// mean the kernel is wrong: it is numerically correct (verified by the Task 4
// batched-vs-loop-of-M=1 parity test) — only the performance assumption above was
// wrong, not the math.
//
// Consumes pre-quantized activations from quantize_x_to_q8_1_batched (int8 xq /
// half dx / half sx2, laid out as [m,k] / [m,k/32] / [m,k/16] row-major
// sections concatenated by section, NOT interleaved per token).
#define MMQ_BATCH_M_TILE 2

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_q4_k_mmq_batched(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,   // [m, k] int8, row stride k
    const half*    __restrict__ dx_in,   // [m, k/32] half, row stride k/32
    const half*    __restrict__ sx2_in,  // [m, k/16] half (2 per chunk), row stride k/16
    half* __restrict__ y,                // [m, n] half, row stride n
    const int n,
    const int k,
    const int m)
{
    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    const int m_base = blockIdx.y * MMQ_BATCH_M_TILE;
    if (row_base >= n || m_base >= m) return;

    const int superblocks_per_row = k / 256;
    const int num_chunks = k >> 5;   // k/32 chunks per activation row

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;                            // 0..7
    const int lane = tid & 31;
    const int row_in_tile = warp_id % MMQ_ROWS_PER_BLOCK;     // 0..3
    const int m_in_tile   = warp_id / MMQ_ROWS_PER_BLOCK;     // 0..1

    const int row = row_base + row_in_tile;
    const int token = m_base + m_in_tile;
    if (row >= n || token >= m) return;

    const int8_t* xq_row  = xq_in  + (size_t)token * k;
    const half*   dx_row  = dx_in  + (size_t)token * num_chunks;
    const half*   sx2_row = sx2_in + (size_t)token * num_chunks * 2;
    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 144;

    float row_acc = 0.0f;

    // Each lane handles a stride-32 subset of this (row, token) pair's
    // superblocks — identical per-superblock math to quantized_gemv_q4_k_mmq_preq,
    // just executed by one lane per superblock instead of scattered across
    // 256 threads with a shared-memory reduction.
    for (int sb = lane; sb < superblocks_per_row; sb += 32)
    {
        const uint8_t* block = w_row + sb * 144;
        float d    = __half2float(*reinterpret_cast<const half*>(block));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 2));
        const uint8_t* scales_raw = block + 4;
        const uint8_t* qs = block + 16;

        #pragma unroll
        for (int pair = 0; pair < 4; pair++)
        {
            int sb_even = pair * 2;
            int sb_odd  = pair * 2 + 1;

            int sc0, m0, sc1, m1;
            if (sb_even < 4)
            {
                sc0 = scales_raw[sb_even]     & 0x3F;
                m0  = scales_raw[sb_even + 4] & 0x3F;
                sc1 = scales_raw[sb_odd]      & 0x3F;
                m1  = scales_raw[sb_odd + 4]  & 0x3F;
            }
            else
            {
                sc0 = (scales_raw[sb_even + 4] & 0x0F) | ((scales_raw[sb_even - 4] >> 6) << 4);
                m0  = (scales_raw[sb_even + 4] >> 4)   | ((scales_raw[sb_even]     >> 6) << 4);
                sc1 = (scales_raw[sb_odd + 4]  & 0x0F) | ((scales_raw[sb_odd - 4]  >> 6) << 4);
                m1  = (scales_raw[sb_odd + 4]  >> 4)   | ((scales_raw[sb_odd]      >> 6) << 4);
            }

            const uint8_t* pair_qs = qs + pair * 32;
            int chunk_even = sb * 8 + sb_even;
            int chunk_odd  = sb * 8 + sb_odd;

            const int8_t* xq_even = xq_row + chunk_even * 32;
            const int8_t* xq_odd  = xq_row + chunk_odd  * 32;

            int dot0 = 0;
            int dot1 = 0;

            #pragma unroll
            for (int g = 0; g < 8; g++)
            {
                uint32_t qpacked = *reinterpret_cast<const uint32_t*>(pair_qs + g * 4);
                int lo = (int)(qpacked & 0x0F0F0F0F);
                int hi = (int)((qpacked >> 4) & 0x0F0F0F0F);

                int xq_e_packed = *reinterpret_cast<const int*>(xq_even + g * 4);
                int xq_o_packed = *reinterpret_cast<const int*>(xq_odd  + g * 4);

                dot0 = __dp4a(lo, xq_e_packed, dot0);
                dot1 = __dp4a(hi, xq_o_packed, dot1);
            }

            float dx_e = __half2float(dx_row[chunk_even]);
            float dx_o = __half2float(dx_row[chunk_odd]);
            float sx_e = __half2float(sx2_row[chunk_even * 2 + 0]) + __half2float(sx2_row[chunk_even * 2 + 1]);
            float sx_o = __half2float(sx2_row[chunk_odd  * 2 + 0]) + __half2float(sx2_row[chunk_odd  * 2 + 1]);

            row_acc += dx_e * (d * (float)sc0 * (float)dot0 - dmin * (float)m0 * sx_e);
            row_acc += dx_o * (d * (float)sc1 * (float)dot1 - dmin * (float)m1 * sx_o);
        }
    }

    // Warp-shfl reduction across the 32 lanes.
    for (int offset = 16; offset > 0; offset >>= 1)
        row_acc += __shfl_xor_sync(0xFFFFFFFF, row_acc, offset);

    if (lane == 0)
        y[(size_t)token * n + row] = __float2half(row_acc);
}

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_q5_k_mmq_preq(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    const half*    __restrict__ sx2_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    if (row_base >= n) return;
    const int rows_in_block = (n - row_base) < MMQ_ROWS_PER_BLOCK
                                  ? (n - row_base)
                                  : MMQ_ROWS_PER_BLOCK;

    const int superblocks_per_row = k / 256;

    __shared__ float s_acc[MMQ_ROWS_PER_BLOCK * 256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int r = 0; r < MMQ_ROWS_PER_BLOCK; r++)
        s_acc[r * 256 + tid] = 0.0f;

    __syncthreads();

    const int total_units = rows_in_block * superblocks_per_row;
    for (int unit = tid; unit < total_units; unit += blockDim.x)
    {
        int r = unit / superblocks_per_row;
        int sb = unit % superblocks_per_row;
        int row = row_base + r;

        const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 176;
        const uint8_t* block = w_row + sb * 176;
        float d    = __half2float(*reinterpret_cast<const half*>(block));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 2));
        const uint8_t* scales_raw = block + 4;
        const uint8_t* qh = block + 16;
        const uint8_t* qs = block + 48;

        float row_acc = 0.0f;

        #pragma unroll
        for (int sub = 0; sub < 8; sub++)
        {
            int sc, m;
            if (sub < 4)
            {
                sc = scales_raw[sub] & 0x3F;
                m  = scales_raw[sub + 4] & 0x3F;
            }
            else
            {
                sc = (scales_raw[sub + 4] & 0x0F) | ((scales_raw[sub - 4] >> 6) << 4);
                m  = (scales_raw[sub + 4] >> 4)   | ((scales_raw[sub]     >> 6) << 4);
            }

            int chunk_idx = sb * 8 + sub;
            const int8_t* xq = xq_in + chunk_idx * 32;
            const int pair_idx = sub >> 1;
            const int nibble_half = sub & 1;

            int dot = 0;
            #pragma unroll
            for (int g = 0; g < 8; g++)
            {
                int pos0 = 4 * g;
                int p0 = qs[pair_idx * 32 + pos0 + 0];
                int p1 = qs[pair_idx * 32 + pos0 + 1];
                int p2 = qs[pair_idx * 32 + pos0 + 2];
                int p3 = qs[pair_idx * 32 + pos0 + 3];
                int q0 = ((p0 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 0] >> sub) & 1) << 4);
                int q1 = ((p1 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 1] >> sub) & 1) << 4);
                int q2 = ((p2 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 2] >> sub) & 1) << 4);
                int q3 = ((p3 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 3] >> sub) & 1) << 4);

                int wpack = (q0 & 0xFF) | ((q1 & 0xFF) << 8)
                          | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
                int xpack = *reinterpret_cast<const int*>(xq + 4 * g);

                dot = __dp4a(wpack, xpack, dot);
            }

            float dx = __half2float(dx_in[chunk_idx]);
            float sx = __half2float(sx2_in[chunk_idx * 2 + 0]) + __half2float(sx2_in[chunk_idx * 2 + 1]);
            row_acc += dx * (d * (float)sc * (float)dot - dmin * (float)m * sx);
        }

        s_acc[r * 256 + tid] += row_acc;
    }
    __syncthreads();

    if (warp_id < rows_in_block)
    {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            v += s_acc[warp_id * 256 + i * 32 + lane];

        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            y[row_base + warp_id] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) quantized_gemv_q6_k_mmq_preq(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    const half*    __restrict__ sx2_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row_base = blockIdx.x * MMQ_ROWS_PER_BLOCK;
    if (row_base >= n) return;
    const int rows_in_block = (n - row_base) < MMQ_ROWS_PER_BLOCK
                                  ? (n - row_base)
                                  : MMQ_ROWS_PER_BLOCK;

    const int superblocks_per_row = k / 256;

    __shared__ float s_acc[MMQ_ROWS_PER_BLOCK * 256];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int r = 0; r < MMQ_ROWS_PER_BLOCK; r++)
        s_acc[r * 256 + tid] = 0.0f;

    __syncthreads();

    const int total_units = rows_in_block * superblocks_per_row;
    for (int unit = tid; unit < total_units; unit += blockDim.x)
    {
        int r = unit / superblocks_per_row;
        int sb = unit % superblocks_per_row;
        int row = row_base + r;

        const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 210;
        const uint8_t* block = w_row + sb * 210;
        const uint8_t* ql = block;
        const uint8_t* qh = block + 128;
        const int8_t*  scales = reinterpret_cast<const int8_t*>(block + 192);
        float d = __half2float(*reinterpret_cast<const half*>(block + 208));

        float row_acc = 0.0f;

        #pragma unroll
        for (int half_idx = 0; half_idx < 2; half_idx++)
        {
            const uint8_t* ql_half = ql + half_idx * 64;
            const uint8_t* qh_half = qh + half_idx * 32;
            const int8_t*  sc_half = scales + half_idx * 8;

            #pragma unroll
            for (int q_quad = 0; q_quad < 4; q_quad++)
            {
                int ql_offset = (q_quad & 1) * 32;
                int ql_shift  = (q_quad & 2) << 1;
                int qh_shift  = q_quad << 1;
                int chunk_idx = sb * 8 + half_idx * 4 + q_quad;

                #pragma unroll
                for (int isc = 0; isc < 2; isc++)
                {
                    int sc = sc_half[q_quad * 2 + isc];

                    int dot = 0;
                    int l_base = isc * 16;
                    const int8_t* xq = xq_in + chunk_idx * 32 + l_base;

                    #pragma unroll
                    for (int g = 0; g < 4; g++)
                    {
                        int wpack = 0;
                        #pragma unroll
                        for (int b = 0; b < 4; b++)
                        {
                            int l = l_base + g * 4 + b;
                            int q = ((ql_half[l + ql_offset] >> ql_shift) & 0x0F)
                                  | (((qh_half[l] >> qh_shift) & 3) << 4);
                            wpack |= (q & 0xFF) << (b * 8);
                        }
                        int xpack = *reinterpret_cast<const int*>(xq + 4 * g);
                        dot = __dp4a(wpack, xpack, dot);
                    }

                    float dx = __half2float(dx_in[chunk_idx]);
                    float sx = __half2float(sx2_in[chunk_idx * 2 + isc]);
                    row_acc += dx * d * (float)sc * ((float)dot - 32.0f * sx);
                }
            }
        }

        s_acc[r * 256 + tid] += row_acc;
    }
    __syncthreads();

    if (warp_id < rows_in_block)
    {
        float v = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
            v += s_acc[warp_id * 256 + i * 32 + lane];

        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            y[row_base + warp_id] = __float2half(v);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// MMVQ-large `_preq` variants — 1 row per CUDA block, 128 threads, no Stage 1.
// Stage 2/3 identical to the on-the-fly variants except scratch comes from the
// passed device pointers instead of __shared__ buffers populated in-kernel.
// ────────────────────────────────────────────────────────────────────────────

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_q2_k_mmvq_large_preq(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    const half*    __restrict__ sx2_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int superblocks_per_row = k / 256;

    __shared__ float s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Stage 2: same (sb, slot) layout as the on-the-fly Q2_K MMVQ-large kernel.
    // slot ∈ [0, 16) decodes as q_quad = slot >> 1, isc = slot & 1.
    const int total_units = superblocks_per_row * 16;
    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 84;
    float acc = 0.0f;

    for (int unit = tid; unit < total_units; unit += MMVQ_LARGE_THREADS)
    {
        int sb   = unit >> 4;
        int slot = unit & 15;
        int q_quad = slot >> 1;
        int isc    = slot & 1;

        const uint8_t* block  = w_row + sb * 84;
        const uint8_t* scales = block;
        const uint8_t* qs     = block + 16;
        float d    = __half2float(*reinterpret_cast<const half*>(block + 80));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 82));

        int sub = q_quad * 2 + isc;
        int sc  = scales[sub] & 0x0F;
        int dm  = (scales[sub] >> 4) & 0x0F;

        // Transposed 2-bit layout (#498): the sub-block's 16 elements are 16
        // CONTIGUOUS bytes, every one read at the same shift.
        const uint8_t* sub_qs = qs + 32 * (sub >> 3) + 16 * (sub & 1);
        const int sh = ((sub >> 1) & 0x3) << 1;
        int chunk_idx = sb * 8 + q_quad;
        int l_base = isc * 16;
        const int8_t* xq = xq_in + chunk_idx * 32 + l_base;

        int dot = 0;
        #pragma unroll
        for (int g = 0; g < 4; g++)
        {
            int q0  = (int)((sub_qs[4 * g + 0] >> sh) & 0x3);
            int q1  = (int)((sub_qs[4 * g + 1] >> sh) & 0x3);
            int q2v = (int)((sub_qs[4 * g + 2] >> sh) & 0x3);
            int q3  = (int)((sub_qs[4 * g + 3] >> sh) & 0x3);
            int wpack = (q0 & 0xFF)
                      | ((q1 & 0xFF) << 8)
                      | ((q2v & 0xFF) << 16)
                      | ((q3 & 0xFF) << 24);
            int xpack = *reinterpret_cast<const int*>(xq + 4 * g);
            dot = __dp4a(wpack, xpack, dot);
        }

        float dx = __half2float(dx_in[chunk_idx]);
        float sx = __half2float(sx2_in[chunk_idx * 2 + isc]);
        acc += dx * (d * (float)sc * (float)dot - dmin * (float)dm * sx);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    if (lane == 0)
        s_warp_partials[warp_id] = acc;

    __syncthreads();

    if (warp_id == 0)
    {
        float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[row] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_iq4_nl_mmvq_large_preq(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    const half*    __restrict__ sx2_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    (void)sx2_in;

    const int row = blockIdx.x;
    if (row >= n) return;

    const int blocks_per_row = k / 32;
    __shared__ float s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* w_row = weight + (size_t)row * blocks_per_row * 18;
    float acc = 0.0f;

    for (int b = tid; b < blocks_per_row; b += MMVQ_LARGE_THREADS)
    {
        const uint8_t* block = w_row + b * 18;
        float d = __half2float(*reinterpret_cast<const half*>(block));
        float dx = __half2float(dx_in[b]);
        const uint8_t* qs = block + 2;
        const int8_t* xq = xq_in + b * 32;

        int dot = 0;
        #pragma unroll
        for (int g = 0; g < 4; g++)
        {
            int wpack_lo = 0;
            int wpack_hi = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                uint8_t packed = qs[g * 4 + j];
                wpack_lo |= ((int)kvalues_iq4nl_mmq[packed & 0x0F] & 0xFF) << (j * 8);
                wpack_hi |= ((int)kvalues_iq4nl_mmq[packed >> 4] & 0xFF) << (j * 8);
            }

            int xpack_lo = *reinterpret_cast<const int*>(xq + g * 4);
            int xpack_hi = *reinterpret_cast<const int*>(xq + 16 + g * 4);
            dot = __dp4a(wpack_lo, xpack_lo, dot);
            dot = __dp4a(wpack_hi, xpack_hi, dot);
        }

        acc += d * dx * (float)dot;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    if (lane == 0)
        s_warp_partials[warp_id] = acc;

    __syncthreads();

    if (warp_id == 0)
    {
        float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[row] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_iq4_xs_mmvq_large_preq(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    const half*    __restrict__ sx2_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    (void)sx2_in;

    const int row = blockIdx.x;
    if (row >= n) return;

    const int superblocks_per_row = k / 256;
    __shared__ float s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int total_units = superblocks_per_row * 8;
    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 136;
    float acc = 0.0f;

    for (int unit = tid; unit < total_units; unit += MMVQ_LARGE_THREADS)
    {
        int sb = unit >> 3;
        int ib = unit & 7;

        const uint8_t* block = w_row + sb * 136;
        float d = __half2float(*reinterpret_cast<const half*>(block));
        uint16_t scales_h = (uint16_t)block[2] | ((uint16_t)block[3] << 8);
        const uint8_t* scales_l = block + 4;
        const uint8_t* qs = block + 8;

        int low = (scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
        int high = (scales_h >> (2 * ib)) & 0x03;
        int ls = low | (high << 4);
        float dl = d * (float)(ls - 32);

        int chunk_idx = sb * 8 + ib;
        float dx = __half2float(dx_in[chunk_idx]);
        const uint8_t* sub_qs = qs + ib * 16;
        const int8_t* xq = xq_in + chunk_idx * 32;

        int dot = 0;
        #pragma unroll
        for (int g = 0; g < 4; g++)
        {
            int wpack_lo = 0;
            int wpack_hi = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                uint8_t packed = sub_qs[g * 4 + j];
                wpack_lo |= ((int)kvalues_iq4nl_mmq[packed & 0x0F] & 0xFF) << (j * 8);
                wpack_hi |= ((int)kvalues_iq4nl_mmq[packed >> 4] & 0xFF) << (j * 8);
            }

            int xpack_lo = *reinterpret_cast<const int*>(xq + g * 4);
            int xpack_hi = *reinterpret_cast<const int*>(xq + 16 + g * 4);
            dot = __dp4a(wpack_lo, xpack_lo, dot);
            dot = __dp4a(wpack_hi, xpack_hi, dot);
        }

        acc += dl * dx * (float)dot;
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    if (lane == 0)
        s_warp_partials[warp_id] = acc;

    __syncthreads();

    if (warp_id == 0)
    {
        float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[row] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_q4_k_mmvq_large_preq(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    const half*    __restrict__ sx2_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int superblocks_per_row = k / 256;

    __shared__ float s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int total_units = superblocks_per_row * 4;
    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 144;
    float acc = 0.0f;

    for (int unit = tid; unit < total_units; unit += MMVQ_LARGE_THREADS)
    {
        int sb = unit >> 2;
        int pair = unit & 3;

        const uint8_t* block = w_row + sb * 144;
        float d    = __half2float(*reinterpret_cast<const half*>(block));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 2));
        const uint8_t* scales_raw = block + 4;
        const uint8_t* qs = block + 16;

        int sb_even = pair * 2;
        int sb_odd  = pair * 2 + 1;
        int sc0, m0, sc1, m1;
        if (sb_even < 4)
        {
            sc0 = scales_raw[sb_even]     & 0x3F;
            m0  = scales_raw[sb_even + 4] & 0x3F;
            sc1 = scales_raw[sb_odd]      & 0x3F;
            m1  = scales_raw[sb_odd + 4]  & 0x3F;
        }
        else
        {
            sc0 = (scales_raw[sb_even + 4] & 0x0F) | ((scales_raw[sb_even - 4] >> 6) << 4);
            m0  = (scales_raw[sb_even + 4] >> 4)   | ((scales_raw[sb_even]     >> 6) << 4);
            sc1 = (scales_raw[sb_odd + 4]  & 0x0F) | ((scales_raw[sb_odd - 4]  >> 6) << 4);
            m1  = (scales_raw[sb_odd + 4]  >> 4)   | ((scales_raw[sb_odd]      >> 6) << 4);
        }

        const uint8_t* pair_qs = qs + pair * 32;
        int chunk_even = sb * 8 + sb_even;
        int chunk_odd  = sb * 8 + sb_odd;

        const int8_t* xq_even = xq_in + chunk_even * 32;
        const int8_t* xq_odd  = xq_in + chunk_odd  * 32;

        int dot0 = 0;
        int dot1 = 0;

        #pragma unroll
        for (int g = 0; g < 8; g++)
        {
            uint32_t qpacked = *reinterpret_cast<const uint32_t*>(pair_qs + g * 4);
            int lo = (int)(qpacked & 0x0F0F0F0F);
            int hi = (int)((qpacked >> 4) & 0x0F0F0F0F);

            int xq_e_packed = *reinterpret_cast<const int*>(xq_even + g * 4);
            int xq_o_packed = *reinterpret_cast<const int*>(xq_odd  + g * 4);

            dot0 = __dp4a(lo, xq_e_packed, dot0);
            dot1 = __dp4a(hi, xq_o_packed, dot1);
        }

        float dx_e = __half2float(dx_in[chunk_even]);
        float dx_o = __half2float(dx_in[chunk_odd]);
        float sx_e = __half2float(sx2_in[chunk_even * 2 + 0]) + __half2float(sx2_in[chunk_even * 2 + 1]);
        float sx_o = __half2float(sx2_in[chunk_odd  * 2 + 0]) + __half2float(sx2_in[chunk_odd  * 2 + 1]);

        acc += dx_e * (d * (float)sc0 * (float)dot0 - dmin * (float)m0 * sx_e);
        acc += dx_o * (d * (float)sc1 * (float)dot1 - dmin * (float)m1 * sx_o);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    if (lane == 0)
        s_warp_partials[warp_id] = acc;

    __syncthreads();

    if (warp_id == 0)
    {
        float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[row] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_q5_k_mmvq_large_preq(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    const half*    __restrict__ sx2_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int superblocks_per_row = k / 256;

    __shared__ float s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int total_units = superblocks_per_row * 8;
    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 176;
    float acc = 0.0f;

    for (int unit = tid; unit < total_units; unit += MMVQ_LARGE_THREADS)
    {
        int sb = unit >> 3;
        int sub = unit & 7;

        const uint8_t* block = w_row + sb * 176;
        float d    = __half2float(*reinterpret_cast<const half*>(block));
        float dmin = __half2float(*reinterpret_cast<const half*>(block + 2));
        const uint8_t* scales_raw = block + 4;
        const uint8_t* qh = block + 16;
        const uint8_t* qs = block + 48;

        int sc, m;
        if (sub < 4)
        {
            sc = scales_raw[sub] & 0x3F;
            m  = scales_raw[sub + 4] & 0x3F;
        }
        else
        {
            sc = (scales_raw[sub + 4] & 0x0F) | ((scales_raw[sub - 4] >> 6) << 4);
            m  = (scales_raw[sub + 4] >> 4)   | ((scales_raw[sub]     >> 6) << 4);
        }

        int chunk_idx = sb * 8 + sub;
        const int8_t* xq = xq_in + chunk_idx * 32;
        const int pair_idx = sub >> 1;
        const int nibble_half = sub & 1;

        int dot = 0;
        #pragma unroll
        for (int g = 0; g < 8; g++)
        {
            int pos0 = 4 * g;
            int p0 = qs[pair_idx * 32 + pos0 + 0];
            int p1 = qs[pair_idx * 32 + pos0 + 1];
            int p2 = qs[pair_idx * 32 + pos0 + 2];
            int p3 = qs[pair_idx * 32 + pos0 + 3];
            int q0 = ((p0 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 0] >> sub) & 1) << 4);
            int q1 = ((p1 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 1] >> sub) & 1) << 4);
            int q2 = ((p2 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 2] >> sub) & 1) << 4);
            int q3 = ((p3 >> (4 * nibble_half)) & 0x0F) | (((qh[pos0 + 3] >> sub) & 1) << 4);

            int wpack = (q0 & 0xFF) | ((q1 & 0xFF) << 8)
                      | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
            int xpack = *reinterpret_cast<const int*>(xq + 4 * g);

            dot = __dp4a(wpack, xpack, dot);
        }

        float dx = __half2float(dx_in[chunk_idx]);
        float sx = __half2float(sx2_in[chunk_idx * 2 + 0]) + __half2float(sx2_in[chunk_idx * 2 + 1]);
        acc += dx * (d * (float)sc * (float)dot - dmin * (float)m * sx);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    if (lane == 0)
        s_warp_partials[warp_id] = acc;

    __syncthreads();

    if (warp_id == 0)
    {
        float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[row] = __float2half(v);
    }
}

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_q6_k_mmvq_large_preq(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    const half*    __restrict__ sx2_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int superblocks_per_row = k / 256;

    __shared__ float s_warp_partials[MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int total_units = superblocks_per_row * 16;
    const uint8_t* w_row = weight + (size_t)row * superblocks_per_row * 210;
    float acc = 0.0f;

    for (int unit = tid; unit < total_units; unit += MMVQ_LARGE_THREADS)
    {
        int sb = unit >> 4;
        int slot = unit & 15;

        int half_idx = slot >> 3;
        int q_quad   = (slot >> 1) & 3;
        int isc      = slot & 1;

        const uint8_t* block = w_row + sb * 210;
        const uint8_t* ql = block;
        const uint8_t* qh = block + 128;
        const int8_t*  scales = reinterpret_cast<const int8_t*>(block + 192);
        float d = __half2float(*reinterpret_cast<const half*>(block + 208));

        const uint8_t* ql_half = ql + half_idx * 64;
        const uint8_t* qh_half = qh + half_idx * 32;
        const int8_t*  sc_half = scales + half_idx * 8;

        int ql_offset = (q_quad & 1) * 32;
        int ql_shift  = (q_quad & 2) << 1;
        int qh_shift  = q_quad << 1;
        int chunk_idx = sb * 8 + half_idx * 4 + q_quad;
        int sc = sc_half[q_quad * 2 + isc];

        int l_base = isc * 16;
        const int8_t* xq = xq_in + chunk_idx * 32 + l_base;

        int dot = 0;
        #pragma unroll
        for (int g = 0; g < 4; g++)
        {
            int wpack = 0;
            #pragma unroll
            for (int b = 0; b < 4; b++)
            {
                int l = l_base + g * 4 + b;
                int q = ((ql_half[l + ql_offset] >> ql_shift) & 0x0F)
                      | (((qh_half[l] >> qh_shift) & 3) << 4);
                wpack |= (q & 0xFF) << (b * 8);
            }
            int xpack = *reinterpret_cast<const int*>(xq + 4 * g);
            dot = __dp4a(wpack, xpack, dot);
        }

        float dx = __half2float(dx_in[chunk_idx]);
        float sx = __half2float(sx2_in[chunk_idx * 2 + isc]);
        acc += dx * d * (float)sc * ((float)dot - 32.0f * sx);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    if (lane == 0)
        s_warp_partials[warp_id] = acc;

    __syncthreads();

    if (warp_id == 0)
    {
        float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[lane] : 0.0f;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[row] = __float2half(v);
    }
}

// ── Q8_0 MMVQ-large, pre-quantized activations (#1297) ───────────────────────────────────────
//
// y[row] = sum_b  d_w[row,b] * dx[b] * dot_int8(w_q[row,b,0..31], xq[b*32 .. b*32+31])
//
// Reads the 34-byte Q8_0 blocks IN PLACE (no repack, no expansion) and the Q8_1 activations from
// the shared pre-quantise scratch (xq | dx | sx2; sx2 unused — Q8_0 has no min term).
//
// Thread layout mirrors llama.cpp's mul_mat_vec_q<Q8_0, ncols=1> (vdr=2, qi=8, nwarps=4):
// 4 consecutive lanes cover one block's 32 quants (8 bytes each), so a warp walks 8 consecutive
// blocks = 272 contiguous weight bytes per step instead of the legacy kernel's 34-byte lane
// stride (which made every byte load touch a separate sector). 128 threads = 32 blocks / step.
//
// Alignment: a Q8_0 block is 34 bytes, so qs (block + 2) is only 2-byte aligned on half of the
// blocks. Each 32-bit weight word is therefore assembled from two 16-bit loads (llama.cpp's
// get_int_b2); a direct int* load would fault (error 716).
//
// Accumulation: int32 dp4a per block, F32 across blocks and in the reductions, FP16 only on the
// final store (CLAUDE.md Precision rule 1: registers only, no stored FP32).
// One template body for 1..8 activation columns (#2091). NCOLS = 1 is the decode GEMV; _c2.._c8 serve the 2..8 verify
// rows of greedy speculation, and every column must be BIT-IDENTICAL to the one-column kernel: same thread layout, same
// per-column accumulate expression, same reduction tree. Do not reorder one without the others.
//   xq/dx : NCOLS columns in the quantize_x_to_q8_1(_batched) layout: column c is xq + c*k (int8), dx + c*(k/32) (half)
//   y     : [NCOLS, n] half, y[c*n + row]
template <int NCOLS>
__device__ __forceinline__ void q8_0_mmvq_large_body(
    const uint8_t* __restrict__ weight,
    const int8_t*  __restrict__ xq_in,
    const half*    __restrict__ dx_in,
    half* __restrict__ y,
    const int n,
    const int k)
{
    const int row = blockIdx.x;
    if (row >= n) return;

    const int blocks_per_row = k >> 5;
    __shared__ float s_warp_partials[NCOLS][MMVQ_LARGE_NWARPS];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int sub = tid & 3;     // which 8-byte slice of the 32 quants
    const int b0 = tid >> 2;     // first block for this thread; stride MMVQ_LARGE_THREADS/4

    const uint8_t* w_row = weight + (size_t)row * blocks_per_row * 34;
    float acc[NCOLS];
    #pragma unroll
    for (int c = 0; c < NCOLS; c++) acc[c] = 0.0f;

    for (int b = b0; b < blocks_per_row; b += MMVQ_LARGE_THREADS / 4)
    {
        const uint8_t* block = w_row + (size_t)b * 34;
        const unsigned short* q16 = reinterpret_cast<const unsigned short*>(block + 2) + sub * 4;
        const int w0 = (int)((unsigned)q16[0] | ((unsigned)q16[1] << 16));
        const int w1 = (int)((unsigned)q16[2] | ((unsigned)q16[3] << 16));

        #pragma unroll
        for (int c = 0; c < NCOLS; c++)
        {
            const int* xi = reinterpret_cast<const int*>(xq_in + (size_t)c * k + (size_t)b * 32) + sub * 2;
            int dot = __dp4a(w0, xi[0], 0);
            dot = __dp4a(w1, xi[1], dot);

            // Inside the column loop on purpose: the compiler loads it once, and the one-column PTX keeps its order.
            const float d = __half2float(*reinterpret_cast<const half*>(block));
            acc[c] += d * __half2float(dx_in[(size_t)c * blocks_per_row + b]) * (float)dot;
        }
    }

    // The 4 lanes of a block (lane & 3) each hold a partial of the same block set: a plain
    // xor-reduction over the whole warp sums them all.
    #pragma unroll
    for (int c = 0; c < NCOLS; c++)
    {
        float v = acc[c];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);

        if (lane == 0)
            s_warp_partials[c][warp_id] = v;
    }

    __syncthreads();

    if (warp_id == 0)
    {
        #pragma unroll
        for (int c = 0; c < NCOLS; c++)
        {
            float v = (lane < MMVQ_LARGE_NWARPS) ? s_warp_partials[c][lane] : 0.0f;
            #pragma unroll
            for (int offset = 2; offset > 0; offset >>= 1)
                v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
            if (lane == 0)
                y[(size_t)c * n + row] = __float2half(v);
        }
    }
}

#define Q8_0_PARAMS \
    const uint8_t* __restrict__ weight, const int8_t* __restrict__ xq_in, const half* __restrict__ dx_in, \
    const half* __restrict__ sx2_in, half* __restrict__ y, const int n, const int k

extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_q8_0_mmvq_large_preq(Q8_0_PARAMS)
{
    (void)sx2_in;
    q8_0_mmvq_large_body<1>(weight, xq_in, dx_in, y, n, k);
}

#define Q8_0_ENTRY_C(NC) \
    extern "C" __global__ void __launch_bounds__(MMVQ_LARGE_THREADS) quantized_gemv_q8_0_mmvq_large_preq_c##NC(Q8_0_PARAMS) \
    { (void)sx2_in; q8_0_mmvq_large_body<NC>(weight, xq_in, dx_in, y, n, k); }

Q8_0_ENTRY_C(2) Q8_0_ENTRY_C(3) Q8_0_ENTRY_C(4) Q8_0_ENTRY_C(5) Q8_0_ENTRY_C(6) Q8_0_ENTRY_C(7) Q8_0_ENTRY_C(8)

// ── K-quant / IQ4 MMVQ "rows4" GEMVs, pre-quantized activations, 1..8 columns (#1298, #1316, #1375) ──
//
// One WARP per output row, 4 rows per 128-thread block (grid = ceil(n/4)); no __syncthreads and no
// shared memory — the row reduction is a pure warp-shuffle. Each superblock (256 elements) is covered
// by 16 consecutive lanes (a warp walks 2 superblocks per step), so a row with k=1536 (6 superblocks)
// keeps all 32 lanes busy for 3 steps. The MMVQ-large kernels instead give a whole 128-thread block to
// one row and use only superblocks*{4,8,16} units: at k=1536 that is 24 (Q4_K) of 128 threads — the
// 128 GB/s gate/up and 65 GB/s 1536x1536 projections in #1298.
//
// Every kernel in this section is one template body instantiated for NCOLS = 1..8 activation columns:
//   weight  : n rows of k quantized elements, read in place (never widened, CLAUDE.md Precision rule 2)
//   xq/dx/sx2: NCOLS columns in the quantize_x_to_q8_1(_batched) layout — column c is xq + c*k (int8),
//              dx + c*(k/32) (half), sx2 + c*(k/16) (half); for NCOLS = 1 this IS the single-row layout
//   y       : [NCOLS, n] half, y[c*n + row]
// The weight words a lane decodes are reused for every column, so a 2..8-row verify / draft forward
// reads the matrix once instead of once per row, and the F16-dequant + cuBLAS small-S path (#1375,
// PRECISION.md GX1) is not needed for these types. NCOLS is a compile-time constant: the per-column
// accumulators stay in registers and the column loop fully unrolls.
//
// Accumulation: int32 dp4a per sub-block, F32 across sub-blocks and in the reduction, FP16 on the
// final store only (CLAUDE.md Precision rule 1). All row/column offsets are size_t (CUDA `long` is
// 32-bit on Windows).

// Reads N consecutive 32-bit words starting at an arbitrary (>= 2-byte aligned) address using aligned
// loads + funnel shifts. Never reads past the last needed byte when the address is word aligned.
template <int N>
__device__ __forceinline__ void ld_words_unaligned(const uint8_t* p, uint32_t (&out)[N])
{
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t* ap = reinterpret_cast<const uint32_t*>(a & ~(uintptr_t)3);
    const int sh = (int)(a & 3) * 8;
    uint32_t w[N + 1];
    #pragma unroll
    for (int i = 0; i < N; i++) w[i] = ap[i];
    w[N] = (sh != 0) ? ap[N] : 0u;      // the (N+1)-th word is only needed (and only in bounds) when misaligned
    #pragma unroll
    for (int i = 0; i < N; i++)
        out[i] = __funnelshift_r(w[i], w[i + 1], sh);
}

// Warp-reduces acc[0..NCOLS) and stores y[c*n + row] from lane 0.
template <int NCOLS>
__device__ __forceinline__ void rows4_store(float (&acc)[NCOLS], half* __restrict__ y, const int n, const int row, const int lane)
{
    #pragma unroll
    for (int c = 0; c < NCOLS; c++)
    {
        float v = acc[c];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            v += __shfl_xor_sync(0xFFFFFFFF, v, offset);
        if (lane == 0)
            y[(size_t)c * n + row] = __float2half(v);
    }
}

// Q4_K: 144-byte blocks (d dmin scales[12] qs[128]). Slot t (16 per superblock): pair = t>>2 picks the 32-byte
// qs group (lo nibbles -> sub-block 2p, hi -> 2p+1), sub = t&3 picks its 8 bytes.
template <int NCOLS>
__device__ __forceinline__ void rows4_q4_k_body(
    const uint8_t* __restrict__ weight, const int8_t* __restrict__ xq_in, const half* __restrict__ dx_in,
    const half* __restrict__ sx2_in, half* __restrict__ y, const int n, const int k)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n) return;                       // warp-uniform: no block-level barrier below

    const int nsb = k >> 8;
    const int nch = k >> 5;
    const uint8_t* w_row = weight + (size_t)row * nsb * 144;

    const int t = lane & 15;                    // slot inside the superblock
    const int pair = t >> 2;                    // 32-byte qs group: lo nibbles -> sub-block 2p, hi -> 2p+1
    const int sub = t & 3;                      // which 8 bytes of the 32
    const int sbE = pair * 2, sbO = sbE + 1;
    const float first = (sub == 0) ? 1.0f : 0.0f;   // the min term is added once per sub-block, by sub==0

    float acc[NCOLS];
    #pragma unroll
    for (int c = 0; c < NCOLS; c++) acc[c] = 0.0f;

    for (int sb = lane >> 4; sb < nsb; sb += 2)
    {
        const uint8_t* block = w_row + (size_t)sb * 144;
        const uint32_t dd = *reinterpret_cast<const uint32_t*>(block);
        const float d    = __half2float(__ushort_as_half((unsigned short)(dd & 0xFFFF)));
        const float dmin = __half2float(__ushort_as_half((unsigned short)(dd >> 16)));
        const uint8_t* sc_raw = block + 4;

        int scE, mE, scO, mO;
        if (pair < 2)
        {
            scE = sc_raw[sbE] & 0x3F;  mE = sc_raw[sbE + 4] & 0x3F;
            scO = sc_raw[sbO] & 0x3F;  mO = sc_raw[sbO + 4] & 0x3F;
        }
        else
        {
            scE = (sc_raw[sbE + 4] & 0x0F) | ((sc_raw[sbE - 4] >> 6) << 4);
            mE  = (sc_raw[sbE + 4] >> 4)   | ((sc_raw[sbE]     >> 6) << 4);
            scO = (sc_raw[sbO + 4] & 0x0F) | ((sc_raw[sbO - 4] >> 6) << 4);
            mO  = (sc_raw[sbO + 4] >> 4)   | ((sc_raw[sbO]     >> 6) << 4);
        }

        const uint32_t* q = reinterpret_cast<const uint32_t*>(block + 16 + pair * 32 + sub * 8);
        const uint32_t q0 = q[0], q1 = q[1];
        const int qE0 = (int)(q0 & 0x0F0F0F0Fu), qE1 = (int)(q1 & 0x0F0F0F0Fu);
        const int qO0 = (int)((q0 >> 4) & 0x0F0F0F0Fu), qO1 = (int)((q1 >> 4) & 0x0F0F0F0Fu);

        const int chE = sb * 8 + sbE, chO = chE + 1;

        #pragma unroll
        for (int c = 0; c < NCOLS; c++)
        {
            const int8_t* xqc  = xq_in  + (size_t)c * k;
            const half*   dxc  = dx_in  + (size_t)c * nch;
            const half*   sx2c = sx2_in + (size_t)c * nch * 2;
            const int* xe = reinterpret_cast<const int*>(xqc + (size_t)chE * 32) + sub * 2;
            const int* xo = reinterpret_cast<const int*>(xqc + (size_t)chO * 32) + sub * 2;

            int dotE = __dp4a(qE0, xe[0], 0);
            dotE = __dp4a(qE1, xe[1], dotE);
            int dotO = __dp4a(qO0, xo[0], 0);
            dotO = __dp4a(qO1, xo[1], dotO);

            const float dxE = __half2float(dxc[chE]);
            const float dxO = __half2float(dxc[chO]);
            const float sxE = __half2float(sx2c[chE * 2]) + __half2float(sx2c[chE * 2 + 1]);
            const float sxO = __half2float(sx2c[chO * 2]) + __half2float(sx2c[chO * 2 + 1]);

            acc[c] += d * (dxE * (float)scE * (float)dotE + dxO * (float)scO * (float)dotO)
                    - first * dmin * (dxE * (float)mE * sxE + dxO * (float)mO * sxO);
        }
    }

    rows4_store<NCOLS>(acc, y, n, row, lane);
}

// Q5_K: 176-byte blocks (d dmin scales[12] qh[32] qs[128]). Same slot decomposition as Q4_K; the 5th bit of
// element l in sub-block j is bit j of qh[l] (llama.cpp dequantize_row_q5_K: u1 = 1 << 2p, u2 = 2 << 2p).
template <int NCOLS>
__device__ __forceinline__ void rows4_q5_k_body(
    const uint8_t* __restrict__ weight, const int8_t* __restrict__ xq_in, const half* __restrict__ dx_in,
    const half* __restrict__ sx2_in, half* __restrict__ y, const int n, const int k)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n) return;

    const int nsb = k >> 8;
    const int nch = k >> 5;
    const uint8_t* w_row = weight + (size_t)row * nsb * 176;

    const int t = lane & 15;
    const int pair = t >> 2;
    const int sub = t & 3;
    const int sbE = pair * 2, sbO = sbE + 1;
    const float first = (sub == 0) ? 1.0f : 0.0f;

    float acc[NCOLS];
    #pragma unroll
    for (int c = 0; c < NCOLS; c++) acc[c] = 0.0f;

    for (int sb = lane >> 4; sb < nsb; sb += 2)
    {
        const uint8_t* block = w_row + (size_t)sb * 176;
        const uint32_t dd = *reinterpret_cast<const uint32_t*>(block);
        const float d    = __half2float(__ushort_as_half((unsigned short)(dd & 0xFFFF)));
        const float dmin = __half2float(__ushort_as_half((unsigned short)(dd >> 16)));
        const uint8_t* sc_raw = block + 4;

        int scE, mE, scO, mO;
        if (pair < 2)
        {
            scE = sc_raw[sbE] & 0x3F;  mE = sc_raw[sbE + 4] & 0x3F;
            scO = sc_raw[sbO] & 0x3F;  mO = sc_raw[sbO + 4] & 0x3F;
        }
        else
        {
            scE = (sc_raw[sbE + 4] & 0x0F) | ((sc_raw[sbE - 4] >> 6) << 4);
            mE  = (sc_raw[sbE + 4] >> 4)   | ((sc_raw[sbE]     >> 6) << 4);
            scO = (sc_raw[sbO + 4] & 0x0F) | ((sc_raw[sbO - 4] >> 6) << 4);
            mO  = (sc_raw[sbO + 4] >> 4)   | ((sc_raw[sbO]     >> 6) << 4);
        }

        // qs words of this lane's 8 elements (l = sub*8 .. sub*8+7 of the pair) and the matching qh words.
        const uint32_t* q  = reinterpret_cast<const uint32_t*>(block + 48 + pair * 32 + sub * 8);
        const uint32_t* qh = reinterpret_cast<const uint32_t*>(block + 16 + sub * 8);
        const uint32_t q0 = q[0], q1 = q[1], h0 = qh[0], h1 = qh[1];
        const int qE0 = (int)((q0 & 0x0F0F0F0Fu) | (((h0 >> sbE) & 0x01010101u) << 4));
        const int qE1 = (int)((q1 & 0x0F0F0F0Fu) | (((h1 >> sbE) & 0x01010101u) << 4));
        const int qO0 = (int)(((q0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> sbO) & 0x01010101u) << 4));
        const int qO1 = (int)(((q1 >> 4) & 0x0F0F0F0Fu) | (((h1 >> sbO) & 0x01010101u) << 4));

        const int chE = sb * 8 + sbE, chO = chE + 1;

        #pragma unroll
        for (int c = 0; c < NCOLS; c++)
        {
            const int8_t* xqc  = xq_in  + (size_t)c * k;
            const half*   dxc  = dx_in  + (size_t)c * nch;
            const half*   sx2c = sx2_in + (size_t)c * nch * 2;
            const int* xe = reinterpret_cast<const int*>(xqc + (size_t)chE * 32) + sub * 2;
            const int* xo = reinterpret_cast<const int*>(xqc + (size_t)chO * 32) + sub * 2;

            int dotE = __dp4a(qE0, xe[0], 0);
            dotE = __dp4a(qE1, xe[1], dotE);
            int dotO = __dp4a(qO0, xo[0], 0);
            dotO = __dp4a(qO1, xo[1], dotO);

            const float dxE = __half2float(dxc[chE]);
            const float dxO = __half2float(dxc[chO]);
            const float sxE = __half2float(sx2c[chE * 2]) + __half2float(sx2c[chE * 2 + 1]);
            const float sxO = __half2float(sx2c[chO * 2]) + __half2float(sx2c[chO * 2 + 1]);

            acc[c] += d * (dxE * (float)scE * (float)dotE + dxO * (float)scO * (float)dotO)
                    - first * dmin * (dxE * (float)mE * sxE + dxO * (float)mO * sxO);
        }
    }

    rows4_store<NCOLS>(acc, y, n, row, lane);
}

// Q6_K: 210-byte blocks (ql[128] qh[64] scales[16] d) — only 2-byte aligned for odd superblocks, so the
// 16-byte weight slices are read through ld_words_unaligned.
template <int NCOLS>
__device__ __forceinline__ void rows4_q6_k_body(
    const uint8_t* __restrict__ weight, const int8_t* __restrict__ xq_in, const half* __restrict__ dx_in,
    const half* __restrict__ sx2_in, half* __restrict__ y, const int n, const int k)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n) return;

    const int nsb = k >> 8;
    const int nch = k >> 5;
    const uint8_t* w_row = weight + (size_t)row * nsb * 210;

    // Same slot decomposition as quantized_gemv_q6_k_mmvq_large_preq: 16 quants (one scale) per lane.
    const int t = lane & 15;
    const int half_idx = t >> 3;
    const int q_quad = (t >> 1) & 3;
    const int isc = t & 1;
    const int ql_off = half_idx * 64 + (q_quad & 1) * 32 + isc * 16;
    const int qh_off = 128 + half_idx * 32 + isc * 16;
    const int ql_shift = (q_quad & 2) << 1;
    const int qh_shift = q_quad << 1;

    float acc[NCOLS];
    #pragma unroll
    for (int c = 0; c < NCOLS; c++) acc[c] = 0.0f;

    for (int sb = lane >> 4; sb < nsb; sb += 2)
    {
        const uint8_t* block = w_row + (size_t)sb * 210;
        uint32_t ql[4], qh[4];
        ld_words_unaligned<4>(block + ql_off, ql);
        ld_words_unaligned<4>(block + qh_off, qh);

        int wq[4];
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            const uint32_t lo4 = (ql[j] >> ql_shift) & 0x0F0F0F0Fu;
            const uint32_t hi2 = ((qh[j] >> qh_shift) & 0x03030303u) << 4;
            wq[j] = (int)(lo4 | hi2);
        }

        const int chunk = sb * 8 + half_idx * 4 + q_quad;
        const float d  = __half2float(*reinterpret_cast<const half*>(block + 208));
        const int sc   = (int)reinterpret_cast<const int8_t*>(block + 192)[half_idx * 8 + q_quad * 2 + isc];

        #pragma unroll
        for (int c = 0; c < NCOLS; c++)
        {
            const int8_t* xqc  = xq_in  + (size_t)c * k;
            const half*   dxc  = dx_in  + (size_t)c * nch;
            const half*   sx2c = sx2_in + (size_t)c * nch * 2;
            const int* xi = reinterpret_cast<const int*>(xqc + (size_t)chunk * 32 + isc * 16);

            int dot = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++)
                dot = __dp4a(wq[j], xi[j], dot);

            const float dx = __half2float(dxc[chunk]);
            const float sx = __half2float(sx2c[chunk * 2 + isc]);
            acc[c] += dx * d * (float)sc * ((float)dot - 32.0f * sx);
        }
    }

    rows4_store<NCOLS>(acc, y, n, row, lane);
}

// Q2_K: 84-byte blocks (scales[16] qs[64] d dmin); 16 sub-blocks of 16 elements, one per lane. Sub-block s
// (llama.cpp dequantize_row_q2_K) lives in the 16 contiguous bytes qs + 32*(s>>3) + 16*(s&1) at shift
// 2*((s>>1)&3); scale = scales[s] & 0xF, min = scales[s] >> 4. 16 elements are half a Q8_1 chunk, so the
// min term uses the half-chunk sum sx2[2*chunk + (s&1)].
template <int NCOLS>
__device__ __forceinline__ void rows4_q2_k_body(
    const uint8_t* __restrict__ weight, const int8_t* __restrict__ xq_in, const half* __restrict__ dx_in,
    const half* __restrict__ sx2_in, half* __restrict__ y, const int n, const int k)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n) return;

    const int nsb = k >> 8;
    const int nch = k >> 5;
    const uint8_t* w_row = weight + (size_t)row * nsb * 84;

    const int s = lane & 15;                    // sub-block inside the superblock
    const int qs_off = 16 + 32 * (s >> 3) + 16 * (s & 1);
    const int sh = ((s >> 1) & 3) << 1;
    const int isc = s & 1;

    float acc[NCOLS];
    #pragma unroll
    for (int c = 0; c < NCOLS; c++) acc[c] = 0.0f;

    for (int sb = lane >> 4; sb < nsb; sb += 2)
    {
        const uint8_t* block = w_row + (size_t)sb * 84;
        const uint32_t dd = *reinterpret_cast<const uint32_t*>(block + 80);
        const float d    = __half2float(__ushort_as_half((unsigned short)(dd & 0xFFFF)));
        const float dmin = __half2float(__ushort_as_half((unsigned short)(dd >> 16)));
        const int scale_byte = block[s];
        const int sc = scale_byte & 0x0F;
        const int dm = scale_byte >> 4;

        const uint32_t* q = reinterpret_cast<const uint32_t*>(block + qs_off);
        int wq[4];
        #pragma unroll
        for (int j = 0; j < 4; j++)
            wq[j] = (int)((q[j] >> sh) & 0x03030303u);

        const int chunk = sb * 8 + (s >> 1);

        #pragma unroll
        for (int c = 0; c < NCOLS; c++)
        {
            const int8_t* xqc  = xq_in  + (size_t)c * k;
            const half*   dxc  = dx_in  + (size_t)c * nch;
            const half*   sx2c = sx2_in + (size_t)c * nch * 2;
            const int* xi = reinterpret_cast<const int*>(xqc + (size_t)chunk * 32 + isc * 16);

            int dot = 0;
            #pragma unroll
            for (int j = 0; j < 4; j++)
                dot = __dp4a(wq[j], xi[j], dot);

            const float dx = __half2float(dxc[chunk]);
            const float sx = __half2float(sx2c[chunk * 2 + isc]);
            acc[c] += dx * (d * (float)sc * (float)dot - dmin * (float)dm * sx);
        }
    }

    rows4_store<NCOLS>(acc, y, n, row, lane);
}

// IQ4_NL codebook as four little-endian words (kvalues_iq4nl_mmq[4i..4i+3]) for register-resident lookup.
__device__ __constant__ uint32_t kvalues_iq4nl_mmq_words[4] = {
    0xBFAD9881u,    // -127, -104, -83, -65
    0xF6EADDCFu,    //  -49,  -35, -22, -10
    0x26190D01u,    //    1,   13,  25,  38
    0x71594535u,    //   53,   69,  89, 113
};

// Maps four 4-bit codes (one per byte, upper nibble clear) through the 16-entry IQ4_NL codebook with two
// byte permutes and a blend on code bit 3 — no per-element constant-memory gather (the MMVQ-large kernels'
// kvalues_iq4nl_mmq[...] indexing serialises across the warp).
__device__ __forceinline__ int iq4nl_lut4(const uint32_t codes, const uint32_t t0, const uint32_t t1,
                                          const uint32_t t2, const uint32_t t3)
{
    // prmt selectors are four contiguous nibbles (bits 3:0 pick result byte 0, 7:4 byte 1, ...), so pack the low
    // three bits of each code byte: t = b0|b1<<4 in byte 0 and b2|b3<<4 in byte 2, then gather bytes 0 and 2.
    const uint32_t b3 = codes & 0x07070707u;
    const uint32_t t = b3 | (b3 >> 4);
    const uint32_t sel = __byte_perm(t, 0u, 0x4420u);
    const uint32_t lo = __byte_perm(t0, t1, sel);           // entries 0..7
    const uint32_t hi = __byte_perm(t2, t3, sel);           // entries 8..15
    const uint32_t m = ((codes >> 3) & 0x01010101u) * 0xFFu; // 0xFF where bit 3 of the code is set
    return (int)((hi & m) | (lo & ~m));
}

// IQ4_XS: 136-byte blocks (d scales_h scales_l[4] qs[128]); 8 sub-blocks of 32 elements, 16 qs bytes each
// (lo nibble -> element j, hi nibble -> element 16+j). Slot t: ib = t>>1 sub-block, h = t&1 its 8-byte half.
template <int NCOLS>
__device__ __forceinline__ void rows4_iq4_xs_body(
    const uint8_t* __restrict__ weight, const int8_t* __restrict__ xq_in, const half* __restrict__ dx_in,
    const half* __restrict__ sx2_in, half* __restrict__ y, const int n, const int k)
{
    (void)sx2_in;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n) return;

    const int nsb = k >> 8;
    const int nch = k >> 5;
    const uint8_t* w_row = weight + (size_t)row * nsb * 136;

    const int t = lane & 15;
    const int ib = t >> 1;
    const int h = t & 1;
    const uint32_t t0 = kvalues_iq4nl_mmq_words[0], t1 = kvalues_iq4nl_mmq_words[1];
    const uint32_t t2 = kvalues_iq4nl_mmq_words[2], t3 = kvalues_iq4nl_mmq_words[3];

    float acc[NCOLS];
    #pragma unroll
    for (int c = 0; c < NCOLS; c++) acc[c] = 0.0f;

    for (int sb = lane >> 4; sb < nsb; sb += 2)
    {
        const uint8_t* block = w_row + (size_t)sb * 136;
        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(block);
        const uint32_t w0 = hdr[0], w1 = hdr[1];          // d | scales_h << 16 ; scales_l[0..3]
        const float d = __half2float(__ushort_as_half((unsigned short)(w0 & 0xFFFF)));
        const int scales_h = (int)(w0 >> 16);
        const int low  = (int)((w1 >> (8 * (ib >> 1))) >> (4 * (ib & 1))) & 0x0F;
        const int high = (scales_h >> (2 * ib)) & 0x03;
        const int ls = low | (high << 4);
        const float dl = d * (float)(ls - 32);

        const uint32_t* q = reinterpret_cast<const uint32_t*>(block + 8 + ib * 16 + h * 8);
        const uint32_t q0 = q[0], q1 = q[1];
        const int wlo0 = iq4nl_lut4(q0 & 0x0F0F0F0Fu, t0, t1, t2, t3);
        const int wlo1 = iq4nl_lut4(q1 & 0x0F0F0F0Fu, t0, t1, t2, t3);
        const int whi0 = iq4nl_lut4((q0 >> 4) & 0x0F0F0F0Fu, t0, t1, t2, t3);
        const int whi1 = iq4nl_lut4((q1 >> 4) & 0x0F0F0F0Fu, t0, t1, t2, t3);

        const int chunk = sb * 8 + ib;

        #pragma unroll
        for (int c = 0; c < NCOLS; c++)
        {
            const int8_t* xqc = xq_in + (size_t)c * k;
            const half*   dxc = dx_in + (size_t)c * nch;
            const int* xlo = reinterpret_cast<const int*>(xqc + (size_t)chunk * 32 + h * 8);
            const int* xhi = reinterpret_cast<const int*>(xqc + (size_t)chunk * 32 + 16 + h * 8);

            int dot = __dp4a(wlo0, xlo[0], 0);
            dot = __dp4a(wlo1, xlo[1], dot);
            dot = __dp4a(whi0, xhi[0], dot);
            dot = __dp4a(whi1, xhi[1], dot);

            const float dx = __half2float(dxc[chunk]);
            acc[c] += dl * dx * (float)dot;
        }
    }

    rows4_store<NCOLS>(acc, y, n, row, lane);
}

// IQ4_NL: 18-byte blocks (d qs[16]) of 32 elements; 8 consecutive blocks (144 B) form the 256-element
// "superblock" the slot decomposition walks (requires k % 256 == 0, see the dispatcher). Blocks are only
// 2-byte aligned, so the 8 qs bytes are read as four 16-bit loads.
template <int NCOLS>
__device__ __forceinline__ void rows4_iq4_nl_body(
    const uint8_t* __restrict__ weight, const int8_t* __restrict__ xq_in, const half* __restrict__ dx_in,
    const half* __restrict__ sx2_in, half* __restrict__ y, const int n, const int k)
{
    (void)sx2_in;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n) return;

    const int nsb = k >> 8;
    const int nch = k >> 5;
    const uint8_t* w_row = weight + (size_t)row * nsb * 144;

    const int t = lane & 15;
    const int ib = t >> 1;
    const int h = t & 1;
    const uint32_t t0 = kvalues_iq4nl_mmq_words[0], t1 = kvalues_iq4nl_mmq_words[1];
    const uint32_t t2 = kvalues_iq4nl_mmq_words[2], t3 = kvalues_iq4nl_mmq_words[3];

    float acc[NCOLS];
    #pragma unroll
    for (int c = 0; c < NCOLS; c++) acc[c] = 0.0f;

    for (int sb = lane >> 4; sb < nsb; sb += 2)
    {
        const uint8_t* block = w_row + (size_t)sb * 144 + ib * 18;
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(block);
        const float d = __half2float(__ushort_as_half((unsigned short)p16[0]));
        const uint16_t* qp = p16 + 1 + h * 4;
        const uint32_t q0 = (uint32_t)qp[0] | ((uint32_t)qp[1] << 16);
        const uint32_t q1 = (uint32_t)qp[2] | ((uint32_t)qp[3] << 16);
        const int wlo0 = iq4nl_lut4(q0 & 0x0F0F0F0Fu, t0, t1, t2, t3);
        const int wlo1 = iq4nl_lut4(q1 & 0x0F0F0F0Fu, t0, t1, t2, t3);
        const int whi0 = iq4nl_lut4((q0 >> 4) & 0x0F0F0F0Fu, t0, t1, t2, t3);
        const int whi1 = iq4nl_lut4((q1 >> 4) & 0x0F0F0F0Fu, t0, t1, t2, t3);

        const int chunk = sb * 8 + ib;

        #pragma unroll
        for (int c = 0; c < NCOLS; c++)
        {
            const int8_t* xqc = xq_in + (size_t)c * k;
            const half*   dxc = dx_in + (size_t)c * nch;
            const int* xlo = reinterpret_cast<const int*>(xqc + (size_t)chunk * 32 + h * 8);
            const int* xhi = reinterpret_cast<const int*>(xqc + (size_t)chunk * 32 + 16 + h * 8);

            int dot = __dp4a(wlo0, xlo[0], 0);
            dot = __dp4a(wlo1, xlo[1], dot);
            dot = __dp4a(whi0, xhi[0], dot);
            dot = __dp4a(whi1, xhi[1], dot);

            const float dx = __half2float(dxc[chunk]);
            acc[c] += d * dx * (float)dot;
        }
    }

    rows4_store<NCOLS>(acc, y, n, row, lane);
}

// Entry points: quantized_gemv_<qt>_mmvq_rows4_preq (one column, the decode GEMV) and _c2.._c8 (2..8 columns,
// the small-S verify / draft projections). The C# side (CudaKernels.LaunchQuantizedGemvMmq /
// LaunchQuantizedGemvMmvqRows4Multi) picks the instantiation by column count.
#define ROWS4_PARAMS \
    const uint8_t* __restrict__ weight, const int8_t* __restrict__ xq_in, const half* __restrict__ dx_in, \
    const half* __restrict__ sx2_in, half* __restrict__ y, const int n, const int k
#define ROWS4_ENTRY_C(QT, NC) \
    extern "C" __global__ void __launch_bounds__(128) quantized_gemv_##QT##_mmvq_rows4_preq_c##NC(ROWS4_PARAMS) \
    { rows4_##QT##_body<NC>(weight, xq_in, dx_in, sx2_in, y, n, k); }
#define ROWS4_ENTRIES(QT) \
    extern "C" __global__ void __launch_bounds__(128) quantized_gemv_##QT##_mmvq_rows4_preq(ROWS4_PARAMS) \
    { rows4_##QT##_body<1>(weight, xq_in, dx_in, sx2_in, y, n, k); } \
    ROWS4_ENTRY_C(QT, 2) ROWS4_ENTRY_C(QT, 3) ROWS4_ENTRY_C(QT, 4) ROWS4_ENTRY_C(QT, 5) \
    ROWS4_ENTRY_C(QT, 6) ROWS4_ENTRY_C(QT, 7) ROWS4_ENTRY_C(QT, 8)

ROWS4_ENTRIES(q4_k)
ROWS4_ENTRIES(q5_k)
ROWS4_ENTRIES(q6_k)
ROWS4_ENTRIES(q2_k)
ROWS4_ENTRIES(iq4_xs)
ROWS4_ENTRIES(iq4_nl)
