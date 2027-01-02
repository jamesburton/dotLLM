// Shared by qwen4exp.cu (production entries) and native/test_kernels/qwen4exp_mutants.cu (test-only mutant entries, #2299).
#pragma once
#ifndef Q4E_NEG_INF
#define Q4E_NEG_INF (-3.0e38f)
#endif

// ───────────── GQA-grouped TurboQuant QSA gather (#2299 S1; CUDA twin of the Vulkan qsa_attention_gqa_kvtq) ─────────────
// q4e_qsa_attention_tq runs one block per (row, query head), so each K and V head vector is unpacked G = 8 times. This kernel runs one block per (row, KV head) and
// decodes every listed K vector ONCE and dots it against all G query heads of the group, then decodes every V vector once and weights it by the G softmax rows. Codes
// are read in place (registers / shared centroids): nothing is expanded, and there are no stored partials.
//   * Every accumulation is F32 in registers / shared memory. The softmax is ONLINE over tiles of Q4E_GTQ_TILE keys (F32 running max m and sum l per head, the G output
//     accumulators rescaled by exp(m_old - m_new) per tile), because 8 heads x 2,111 scores (67 KB) do not fit the 48 KiB window. The summation order therefore differs
//     from the scalar twin (not bit-identical); the result is written straight to the F32 output (no split, no merge, no F16 partials).
//   * scores: a warp owns a key, lane l owns columns [l * CPL, (l + 1) * CPL), CPL = D / 32, whose BITS-bit codes are BPL = CPL * BITS contiguous bits (8, 16, 32 or 64)
//     that never straddle a word for BITS 4 / 8; the G partial dots leave through the reduce-scatter of q4e_qsa_attention_gqa (9 shuffles for 8 heads).
//   * P . V : thread t owns 4 columns of a key slot; the V norm is applied ONCE per key when the softmax weight is finished (weight = e * vNorm AFTER the sum took the raw e).
//   * slices: a channel-slice grid dimension. Each slice block re-derives the scores (K decoded `slices` times) and writes only its D / slices output channels: no
//     reduction. slices == 1 is the "one decode per KV head" design; more slices widen a 2-block decode grid on a many-SM device.
// Host gate: BITS 4 / 8, D 64 / 256, G 2..8. Dyn smem (floats): cen [1 << BITS] | scoreS [TILE][8] | red [1024] | m, l, alpha [24] | keyPos [maxKeys] (int).
// Test seam (templated, entries below; the production entries instantiate MUT = 0): 6 = page index one position late (paged addressing, #2299 S2); 1 = every query head of a group reads query head 0 of it, 2 = query head g * nKV + kvh
// (h % nKV grouping), 3 = V norm folded into the softmax sum, 4 = the key list of the neighbouring row (r ^ 1), 5 = K norm dropped.
#include "qwen4exp_pages.cuh"
#define Q4E_GTQ_THREADS 256
#define Q4E_GTQ_TILE 64
#define Q4E_GTQ_RED 1024

template <int BITS, int D, int MUT>
__device__ __forceinline__ void q4e_qsa_gqa_tq_impl(
    const float* __restrict__ q, const unsigned long long* __restrict__ kCodes, const unsigned long long* __restrict__ vCodes, const unsigned long long* __restrict__ kNorm, const unsigned long long* __restrict__ vNorm,
    const float* __restrict__ centroids, const int* __restrict__ sel, const int* __restrict__ positions, float* __restrict__ out,
    int row0, int nH, int nKV, int bs, int budgetBlocks, float scale, int cuv, int slices, int pageShift)
{
    constexpr bool OFF1 = MUT == 6;   // page index one position late (test seam)
    constexpr int CPL = D / 32, BPL = CPL * BITS, MASK = (1 << BITS) - 1, LEVELS = 1 << BITS;
    static_assert(BITS == 4 || BITS == 8, "grouped TQ gather serves 4 / 8-bit codes");
    float* sm = q4e_smem();
    float* cen = sm;
    float* scoreS = cen + LEVELS;
    float* red = scoreS + Q4E_GTQ_TILE * 8;
    float* ml = red + Q4E_GTQ_RED;
    int* keyPos = (int*)(ml + 24);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kvh = blockIdx.x, r = blockIdx.y, slice = blockIdx.z, tok = row0 + r;
    const int G = nH / nKV, hq0 = kvh * G;
    const int pos = positions[tok];
    const int nb = (pos + 1) / bs;
    const bool dense = nb <= budgetBlocks;
    const int n = dense ? pos + 1 : budgetBlocks * bs + (pos + 1 - nb * bs);
    const int selRow = MUT == 4 ? min(r ^ 1, (int)gridDim.y - 1) : r;

    for (int i = tid; i < LEVELS; i += Q4E_GTQ_THREADS) cen[i] = centroids[i];
    if (tid < 8) { ml[tid] = Q4E_NEG_INF; ml[8 + tid] = 0.0f; ml[16 + tid] = 1.0f; }
    for (int i = tid; i < n; i += Q4E_GTQ_THREADS)
        keyPos[i] = dense ? i : (i < budgetBlocks * bs ? sel[(size_t)selRow * budgetBlocks + i / bs] * bs + (i % bs) : nb * bs + (i - budgetBlocks * bs));

    float qr[8][CPL];
#pragma unroll
    for (int g = 0; g < 8; g++)
    {
#pragma unroll
        for (int c = 0; c < CPL; c++) qr[g][c] = 0.0f;
        if (g < G)
        {
            const int hq = MUT == 1 ? hq0 : (MUT == 2 ? g * nKV + kvh : hq0 + g);
            const float* qp = q + ((size_t)tok * nH + hq) * D + lane * CPL;
#pragma unroll
            for (int c = 0; c < CPL; c++) qr[g][c] = qp[c];
        }
    }
    __syncthreads();

    const int dS = D / slices, tpr = dS / 4, slots = Q4E_GTQ_THREADS / tpr;
    const int c4 = tid % tpr, slot = tid / tpr, col = slice * dS + c4 * 4;
    float acc[8][4];
#pragma unroll
    for (int g = 0; g < 8; g++) { acc[g][0] = 0.0f; acc[g][1] = 0.0f; acc[g][2] = 0.0f; acc[g][3] = 0.0f; }

    for (int t0 = 0; t0 < n; t0 += Q4E_GTQ_TILE)
    {
        const int tl = min(Q4E_GTQ_TILE, n - t0);
        // 1. scores of this tile (2 keys in flight per warp)
        for (int i0 = warp; i0 < tl; i0 += 16)
        {
            unsigned cw[2][2];
            float kn[2];
#pragma unroll
            for (int u = 0; u < 2; u++)
            {
                const int i = i0 + 8 * u;
                cw[u][0] = 0; cw[u][1] = 0; kn[u] = 0.0f;
                if (i < tl)
                {
                    const int key = keyPos[t0 + i];
                    const unsigned* kw = q4e_page_row<unsigned, OFF1>(kCodes, key, pageShift, (size_t)nKV * cuv) + (size_t)kvh * cuv;
                    if constexpr (BPL <= 32) cw[u][0] = kw[(lane * BPL) >> 5] >> ((lane * BPL) & 31);
                    else { cw[u][0] = kw[lane * 2]; cw[u][1] = kw[lane * 2 + 1]; }
                    kn[u] = MUT == 5 ? 1.0f : __half2float(q4e_page_row<__half, OFF1>(kNorm, key, pageShift, nKV)[kvh]);
                }
            }
#pragma unroll
            for (int u = 0; u < 2; u++)
            {
                const int i = i0 + 8 * u;
                if (i < tl)   // warp-uniform
                {
                    float kf[CPL];
#pragma unroll
                    for (int c = 0; c < CPL; c++)
                    {
                        const unsigned code = (BPL <= 32 ? (cw[u][0] >> (c * BITS)) : (c * BITS < 32 ? (cw[u][0] >> (c * BITS)) : (cw[u][1] >> (c * BITS - 32)))) & MASK;
                        kf[c] = cen[code];
                    }
                    float part[8];
#pragma unroll
                    for (int g = 0; g < 8; g++)
                    {
                        float a = 0.0f;
#pragma unroll
                        for (int c = 0; c < CPL; c++) a += qr[g][c] * kf[c];
                        part[g] = a;
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++)
                    {
                        const bool hi = (lane & 16) != 0;
                        const float send = hi ? part[j] : part[j + 4], keep = hi ? part[j + 4] : part[j];
                        part[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
                    }
#pragma unroll
                    for (int j = 0; j < 2; j++)
                    {
                        const bool hi = (lane & 8) != 0;
                        const float send = hi ? part[j] : part[j + 2], keep = hi ? part[j + 2] : part[j];
                        part[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
                    }
                    {
                        const bool hi = (lane & 4) != 0;
                        const float send = hi ? part[0] : part[1], keep = hi ? part[1] : part[0];
                        part[0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
                    }
                    part[0] += __shfl_xor_sync(0xffffffffu, part[0], 2);
                    part[0] += __shfl_xor_sync(0xffffffffu, part[0], 1);
                    if ((lane & 3) == 0) scoreS[i * 8 + (lane >> 2)] = part[0] * (kn[u] * scale);
                }
            }
        }
        __syncthreads();

        // 2. online softmax update of this tile, one warp per query head; scoreS becomes the V weight e * vNorm (the running sum l takes the raw e)
        if (warp < G)
        {
            const float mOld = ml[warp], lOld = ml[8 + warp];
            float tm = Q4E_NEG_INF;
            for (int i = lane; i < tl; i += 32) tm = fmaxf(tm, scoreS[i * 8 + warp]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            const float mNew = fmaxf(mOld, tm), alpha = expf(mOld - mNew);
            float s = 0.0f;
            for (int i = lane; i < tl; i += 32)
            {
                const float e = expf(scoreS[i * 8 + warp] - mNew);
                const float vn = __half2float(q4e_page_row<__half, OFF1>(vNorm, keyPos[t0 + i], pageShift, nKV)[kvh]);
                s += MUT == 3 ? e * vn : e;
                scoreS[i * 8 + warp] = e * vn;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) { ml[warp] = mNew; ml[8 + warp] = lOld * alpha + s; ml[16 + warp] = alpha; }
        }
        __syncthreads();

        // 3. rescale the accumulators, then P . V over this tile
#pragma unroll
        for (int g = 0; g < 8; g++)
        {
            const float a = ml[16 + g];
            acc[g][0] *= a; acc[g][1] *= a; acc[g][2] *= a; acc[g][3] *= a;
        }
        for (int i0 = slot; i0 < tl; i0 += slots * 4)
        {
            unsigned vw[4];
#pragma unroll
            for (int u = 0; u < 4; u++)
            {
                const int i = i0 + slots * u;
                vw[u] = 0;
                if (i < tl) vw[u] = q4e_page_row<unsigned, OFF1>(vCodes, keyPos[t0 + i], pageShift, (size_t)nKV * cuv)[(size_t)kvh * cuv + ((col * BITS) >> 5)] >> ((col * BITS) & 31);
            }
#pragma unroll
            for (int u = 0; u < 4; u++)
            {
                const int i = i0 + slots * u;
                if (i < tl)
                {
                    const float v0 = cen[vw[u] & MASK], v1 = cen[(vw[u] >> BITS) & MASK], v2 = cen[(vw[u] >> (2 * BITS)) & MASK], v3 = cen[(vw[u] >> (3 * BITS)) & MASK];
                    const float4 p0 = *(const float4*)(scoreS + i * 8), p1 = *(const float4*)(scoreS + i * 8 + 4);
                    const float p[8] = { p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w };
#pragma unroll
                    for (int g = 0; g < 8; g++)
                    {
                        acc[g][0] += p[g] * v0; acc[g][1] += p[g] * v1; acc[g][2] += p[g] * v2; acc[g][3] += p[g] * v3;
                    }
                }
            }
        }
        __syncthreads();   // scoreS / ml are rewritten by the next tile
    }

    // 4. sum the key slots per head through shared memory and store this slice's channels of each head
#pragma unroll
    for (int g = 0; g < 8; g++)
    {
        if (g < G)   // block-uniform
        {
            __syncthreads();
            if (slot > 0) *(float4*)(red + (size_t)(slot - 1) * dS + c4 * 4) = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
            __syncthreads();
            if (slot == 0)
            {
                float4 t = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
                for (int s = 0; s < slots - 1; s++)
                {
                    const float4 a = *(const float4*)(red + (size_t)s * dS + c4 * 4);
                    t.x += a.x; t.y += a.y; t.z += a.z; t.w += a.w;
                }
                const float il = ml[8 + g];   // divide, as the scalar twin does (acc / sum)
                const int hq = MUT == 2 ? g * nKV + kvh : hq0 + g;
                *(float4*)(out + ((size_t)tok * nH + hq) * D + col) = make_float4(t.x / il, t.y / il, t.z / il, t.w / il);
            }
        }
    }
}

#define Q4E_GTQ_ARGS const float* __restrict__ q, const unsigned long long* __restrict__ kCodes, const unsigned long long* __restrict__ vCodes, const unsigned long long* __restrict__ kNorm, const unsigned long long* __restrict__ vNorm, \
    const float* __restrict__ centroids, const int* __restrict__ sel, const int* __restrict__ positions, float* __restrict__ out, \
    int row0, int nH, int nKV, int bs, int budgetBlocks, float scale, int cuv, int slices, int pageShift
#define Q4E_GTQ_ENTRY(NAME, BITS, D, MUT) \
extern "C" __global__ void __launch_bounds__(Q4E_GTQ_THREADS) NAME(Q4E_GTQ_ARGS) { q4e_qsa_gqa_tq_impl<BITS, D, MUT>(q, kCodes, vCodes, kNorm, vNorm, centroids, sel, positions, out, row0, nH, nKV, bs, budgetBlocks, scale, cuv, slices, pageShift); }
