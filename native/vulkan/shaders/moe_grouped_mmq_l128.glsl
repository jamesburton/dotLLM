// Grouped MoE expert MMQ in the llama.cpp mul_mmq layout (#2486, the grouped port of matmul_q4_k_mmq_l128, #2480).
//
//   Y[packedRow, m] = Xq8[packedRow, :] @ W[expert, m, :]^T
//
// Same bindings, push constants, output layout and dispatch (x = 64-row weight tile; y = tile-list entry or row tile,
// z = expert on the legacy grid) as moe_grouped_matmul_{q4_k,q5_k}_mmq_n{16,32}, so it drops into
// MoeGroupedMatmulKQuantMmqKernel unchanged. What differs is the tile body, chosen on the Arc (#2480 2x2):
//   - 128 threads; each owns 2 adjacent weight rows x (GBN / 4) token rows;
//   - weights staged once per 32-element block with the per-block scale pair (d*sc, dmin*mn) as fp16x2
//     (Q4_K: nibbles stay packed, 4 words per block; Q5_K: the 5-bit values as bytes, 8 words per block);
//   - activations staged as 8 int words + the f32 pair (d_x, s_x): s_x is a block sum and exceeds fp16 in real models
//     (docs/PRECISION.md E13);
//   - 4 blocks (128 K) per barrier pair; rolled loops (the Intel compiler builds SIMD8; unrolling spills);
//   - #545 two-level accumulation, flushed once per super-block.
//
//   - Q6_K (symmetric): the values (q6 - 32) as signed bytes, and the fp16x2 slot holds the two per-16-element scales
//     (d*sc_lo, d*sc_hi); no min term. Rows are byte-addressed (210-byte blocks), as in moe_grouped_matmul_q6_k_mmq_n32.
//
// Includer defines: GQ_Q4K, GQ_Q5K or GQ_Q6K; GBN (token rows per tile: 16 or 32).
#extension GL_EXT_integer_dot_product : require

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly  buffer BufW       { uint  weight[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufXq      { uvec4 xq4[]; };
layout(set = 0, binding = 2, std430) readonly  buffer BufXds     { vec2  xds[]; };
layout(set = 0, binding = 3, std430) readonly  buffer BufOffsets { uint  offsets[]; };
layout(set = 0, binding = 4, std430) writeonly buffer BufY       { float y[]; };

layout(push_constant) uniform PushConstants {
    uint M;
    uint K;
    uint rows;
    uint numExperts;
    uint blocksPerRow;
    uint rowUints;
    uint tileList;
} pc;

const uint BM = 64u;
const uint BN = GBN;
const uint BK_STEP = 4u;
const uint WARP = 32u;
const uint WM = 32u;
const uint WN = BN / 2u;
const uint TM = 2u;
const uint TN = 2u;
const uint WNITER = (WM * WN) / (WARP * TM * TN);   // BN 32: 4, BN 16: 2
const uint WSUBN = WN / WNITER;                     // 4
const uint NSUMS = TM * WNITER * TN;

#if defined(GQ_Q4K)
const uint SB_WORDS = 36u;        // 144-byte super-block: (d, dmin), scales[12], qs[128]
const uint A_WORDS = 4u;          // packed nibbles: low nibbles = elements 0..15, high = 16..31 (word-interleaved, see stage A)
#elif defined(GQ_Q5K)
const uint SB_WORDS = 44u;        // 176-byte super-block: (d, dmin), scales[12], qh[32], qs[128]
const uint A_WORDS = 8u;          // 5-bit values as bytes
#elif defined(GQ_Q6K)
const uint SB_BYTES = 210u;       // ql[128], qh[64], scales[16] (s8), fp16 d; NOT a whole number of words
const uint A_WORDS = 8u;          // (q6 - 32) as signed bytes
#else
#error "define GQ_Q4K, GQ_Q5K or GQ_Q6K"
#endif

#if defined(GQ_Q6K)
uint read4Bytes(uint absByteOff) {
    const uint idx = absByteOff >> 2u;
    const uint ph = absByteOff & 3u;
    const uint lo = weight[idx];
    if (ph == 0u) return lo;
    return (lo >> (ph * 8u)) | (weight[idx + 1u] << ((4u - ph) * 8u));
}
float readSByte(uint absByteOff) {
    const uint b = (weight[absByteOff >> 2u] >> ((absByteOff & 3u) * 8u)) & 0xFFu;
    return float(int(b) - int((b & 0x80u) << 1));
}
// d sits at byte 208 of a 210-byte block, so its byte phase is 0 or 2 and it never needs the next word.
// read4Bytes would fetch weight[idx + 1], one word past the buffer on a bank's last block (#2489 review).
float readHalfAt(uint absByteOff) {
    const uint idx = absByteOff >> 2u;
    const uint ph = absByteOff & 3u;
    const uint lo = weight[idx];
    const uint h16 = (ph <= 2u) ? ((lo >> (ph * 8u)) & 0xFFFFu)
                                : ((lo >> 24u) | ((weight[idx + 1u] & 0xFFu) << 8u));
    return unpackHalf2x16(h16).x;
}
#endif

struct BlockA { uint qs[A_WORDS]; uint dm; };   // dm = packHalf2x16(d*sc, dmin*mn); Q6_K: (d*sc_lo, d*sc_hi)
struct BlockB { int qs[8]; vec2 ds; };          // ds = (d_x, s_x), f32

shared BlockA bufA[BM * BK_STEP];
shared BlockB bufB[BN * BK_STEP];

BlockA cacheA[TM];
BlockB cacheB;

void main() {
    const uint lid = gl_LocalInvocationID.x;
    const uint mBase = gl_WorkGroupID.x * BM;

    uint localRowBase;
    uint expert;
    if (pc.tileList != 0u) {
        const uint listIdx = pc.tileList + 2u * gl_WorkGroupID.y;
        expert = offsets[listIdx];
        localRowBase = offsets[listIdx + 1u];
    } else {
        localRowBase = gl_WorkGroupID.y * BN;
        expert = gl_WorkGroupID.z;
        if (expert >= pc.numExperts) return;
    }
    const uint expertStart = offsets[expert];
    const uint expertRows = offsets[expert + 1u] - expertStart;
    if (localRowBase >= expertRows) return;
    const uint expertWeightBase = expert * pc.M * pc.rowUints;

    const uint warpI = lid / WARP;
    const uint tiw = lid % WARP;
    const uint tiwr = tiw % (WM / TM);     // 0..15
    const uint tiwc = tiw / (WM / TM);     // 0..1
    const uint warpR = warpI % (BM / WM);  // 0..1
    const uint warpC = warpI / (BM / WM);  // 0..1

    // A staging: 4 threads per weight row, 32 rows per pass, 2 passes.
    const uint loadIqsA = lid % 4u;
    const uint loadRowA = lid / 4u;
    // B staging: 2 threads per token row (one uvec4 each); threads past BN rows idle.
    const uint loadIqsB = lid % 2u;
    const uint loadRowB = lid / 2u;

    const uint kBlocks = pc.K >> 5u;
    const uint xqRowVec4 = pc.K >> 4u;

    float sums[NSUMS];
    float part[NSUMS];
    for (uint i = 0u; i < NSUMS; i++) {
        sums[i] = 0.0;
        part[i] = 0.0;
    }

    for (uint blk0 = 0u; blk0 < kBlocks; blk0 += BK_STEP) {
        // ---- stage A ----
        for (uint l = 0u; l < BM; l += 32u) {
            const uint rLocal = loadRowA + l;
            const uint mGlobal = mBase + rLocal;
            for (uint ks = 0u; ks < BK_STEP; ks++) {
                const uint blk = blk0 + ks;
                const uint sb = blk & 7u;
                const uint bufIdx = ks * BM + rLocal;
                if (mGlobal < pc.M) {
#if defined(GQ_Q6K)
                    const uint bb = ((expert * pc.M + mGlobal) * pc.blocksPerRow + (blk >> 3u)) * SB_BYTES;
                    const uint hf = sb >> 2u;
                    const uint group = sb & 3u;
                    const uint qShift = group * 2u;
                    const uint nShift = (group >> 1u) * 4u;
                    for (uint w = 0u; w < 2u; w++) {
                        const uint iw = loadIqsA * 2u + w;
                        const uint ql = read4Bytes(bb + hf * 64u + (group & 1u) * 32u + iw * 4u);
                        const uint qh = read4Bytes(bb + 128u + hf * 32u + iw * 4u);
                        const uint v = ((ql >> nShift) & 0x0F0F0F0Fu) | (((qh >> qShift) & 0x03030303u) << 4u);
                        // per-byte (v - 32) mod 256 without borrows: set bit 7, subtract 0x20 (every byte >= 0x80), flip bit 7 back
                        bufA[bufIdx].qs[iw] = ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                    }
                    if (loadIqsA == 0u) {
                        const float d = readHalfAt(bb + 208u);
                        bufA[bufIdx].dm = packHalf2x16(d * vec2(readSByte(bb + 192u + sb * 2u), readSByte(bb + 193u + sb * 2u)));
                    }
#else
                    const uint sbBase = expertWeightBase + mGlobal * pc.rowUints + (blk >> 3u) * SB_WORDS;
                    const uint shift = (sb & 1u) * 4u;
#if defined(GQ_Q4K)
                    // qs bytes for sub-block pair (sb>>1): 32 bytes, low nibble = even sub-block, high = odd.
                    const uint qsIdx = sbBase + 4u + (sb >> 1u) * 8u + loadIqsA * 2u;
                    const uint v0 = (weight[qsIdx]      >> shift) & 0x0F0F0F0Fu;
                    const uint v1 = (weight[qsIdx + 1u] >> shift) & 0x0F0F0F0Fu;
                    bufA[bufIdx].qs[loadIqsA] = v0 | (v1 << 4u);
#else
                    // Q5_K: low nibble from qs (as Q4_K, base word 12), bit 4 from qh[i] bit sb.
                    for (uint w = 0u; w < 2u; w++) {
                        const uint iw = loadIqsA * 2u + w;
                        const uint nib = (weight[sbBase + 12u + (sb >> 1u) * 8u + iw] >> shift) & 0x0F0F0F0Fu;
                        const uint hb = ((weight[sbBase + 4u + iw] >> sb) & 0x01010101u) << 4u;
                        bufA[bufIdx].qs[iw] = nib | hb;
                    }
#endif
                    if (loadIqsA == 0u) {
                        const uint w0 = weight[sbBase];
                        const uint w1 = weight[sbBase + 1u];   // scales[0..3]
                        const uint w2 = weight[sbBase + 2u];   // scales[4..7]
                        const uint w3 = weight[sbBase + 3u];   // scales[8..11]
                        const uint sh = (sb & 3u) * 8u;
                        const uint b1 = (w1 >> sh) & 0xFFu;
                        const uint b2 = (w2 >> sh) & 0xFFu;
                        uint sc, mn;
                        if (sb < 4u) {
                            sc = b1 & 63u;
                            mn = b2 & 63u;
                        } else {
                            const uint b3 = (w3 >> sh) & 0xFFu;
                            sc = (b3 & 0xFu) | ((b1 >> 6u) << 4u);
                            mn = (b3 >> 4u)  | ((b2 >> 6u) << 4u);
                        }
                        bufA[bufIdx].dm = packHalf2x16(unpackHalf2x16(w0) * vec2(float(sc), float(mn)));
                    }
#endif
                } else {
#if defined(GQ_Q4K)
                    bufA[bufIdx].qs[loadIqsA] = 0u;
#else
                    bufA[bufIdx].qs[loadIqsA * 2u] = 0u;
                    bufA[bufIdx].qs[loadIqsA * 2u + 1u] = 0u;
#endif
                    if (loadIqsA == 0u) bufA[bufIdx].dm = 0u;
                }
            }
        }

        // ---- stage B: Q8_1 rows of this expert ----
        if (loadRowB < BN) {
            const uint lr = localRowBase + loadRowB;
            const bool valid = lr < expertRows;
            const uint tGlobal = expertStart + lr;
            for (uint ks = 0u; ks < BK_STEP; ks++) {
                const uint blk = blk0 + ks;
                const uint bufIdx = ks * BN + loadRowB;
                uvec4 v = uvec4(0u);
                if (valid) v = xq4[tGlobal * xqRowVec4 + blk * 2u + loadIqsB];
                bufB[bufIdx].qs[loadIqsB * 4u]      = int(v.x);
                bufB[bufIdx].qs[loadIqsB * 4u + 1u] = int(v.y);
                bufB[bufIdx].qs[loadIqsB * 4u + 2u] = int(v.z);
                bufB[bufIdx].qs[loadIqsB * 4u + 3u] = int(v.w);
                if (loadIqsB == 0u) bufB[bufIdx].ds = valid ? xds[tGlobal * kBlocks + blk] : vec2(0.0);
            }
        }

        barrier();

        for (uint ks = 0u; ks < BK_STEP; ks++) {
            for (uint cr = 0u; cr < TM; cr++) {
                cacheA[cr] = bufA[ks * BM + warpR * WM + tiwr * TM + cr];
            }
            for (uint wsic = 0u; wsic < WNITER; wsic++) {
                for (uint cc = 0u; cc < TN; cc++) {
                    cacheB = bufB[ks * BN + warpC * WN + wsic * WSUBN + tiwc * TN + cc];
                    for (uint cr = 0u; cr < TM; cr++) {
#if defined(GQ_Q6K)
                        int qlo = 0, qhi = 0;
                        for (uint iqs = 0u; iqs < 4u; iqs++) {
                            qlo += dotPacked4x8EXT(int(cacheA[cr].qs[iqs]), cacheB.qs[iqs]);
                            qhi += dotPacked4x8EXT(int(cacheA[cr].qs[iqs + 4u]), cacheB.qs[iqs + 4u]);
                        }
                        const vec2 dm = unpackHalf2x16(cacheA[cr].dm);
                        part[(wsic * TN + cc) * TM + cr] += cacheB.ds.x * (dm.x * float(qlo) + dm.y * float(qhi));
#else
                        int q = 0;
                        for (uint iqs = 0u; iqs < 8u; iqs++) {
#if defined(GQ_Q4K)
                            const int qa = int((cacheA[cr].qs[iqs >> 1u] >> ((iqs & 1u) * 4u)) & 0x0F0F0F0Fu);
#else
                            const int qa = int(cacheA[cr].qs[iqs]);
#endif
                            q += dotPacked4x8EXT(qa, cacheB.qs[iqs]);
                        }
                        const vec2 dm = unpackHalf2x16(cacheA[cr].dm);
                        const vec2 ds = cacheB.ds;
                        part[(wsic * TN + cc) * TM + cr] += ds.x * dm.x * float(q) - dm.y * ds.y;
#endif
                    }
                }
            }
        }

        barrier();

        // #545: flush the partial once per super-block (8 blocks = 2 steps of BK_STEP).
        if (((blk0 + BK_STEP) & 7u) == 0u) {
            for (uint i = 0u; i < NSUMS; i++) {
                sums[i] += part[i];
                part[i] = 0.0;
            }
        }
    }

    const uint dr = mBase + warpR * WM + tiwr * TM;
    for (uint wsic = 0u; wsic < WNITER; wsic++) {
        const uint dcLocal = warpC * WN + wsic * WSUBN + tiwc * TN;
        for (uint cc = 0u; cc < TN; cc++) {
            const uint lr = localRowBase + dcLocal + cc;
            if (lr >= expertRows) continue;
            const uint packedRow = expertStart + lr;
            for (uint cr = 0u; cr < TM; cr++) {
                if (dr + cr < pc.M) y[packedRow * pc.M + dr + cr] = sums[(wsic * TN + cc) * TM + cr];
            }
        }
    }
}
