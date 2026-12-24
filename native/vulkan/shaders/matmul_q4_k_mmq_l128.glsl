// Q4_K MMQ prefill GEMM, llama.cpp-layout form (#2480): C[N, M] = B[N, K] @ W_q4k[M, K]^T.
//
// Same math, same buffers, same push constants and same 64x64 output tile / dispatch grid as
// matmul_q4_k_mmq.comp, but the kernel *form* of llama.cpp's mul_mmq.comp for Q4_K with its
// medium K-quant tile (m_warptile_mmq_int_k = {128 threads, BM 64, BN 64, BK 32, WM 32, WN 32,
// WMITER 1, TM 2, TN 2}, BK_STEP 4):
//   - 128 threads, each owning 2 adjacent weight rows x 16 token rows (32 outputs);
//     4 logical "warps" of 32 (warp_r x warp_c = 2 x 2), each a 32 x 32 sub-tile. The warp
//     grouping is logical only: the kernel uses no subgroup operations, so any compiled SIMD
//     width is correct.
//   - weights stay nibble-PACKED in shared memory (4 words per 32-element block: low nibbles =
//     elements 8i..8i+3, high nibbles = 8i+4..8i+7) and are split in registers;
//   - one vec2 (d*sc, dmin*mn) stored beside each weight block and one vec2 (d_x, s_x) beside
//     each activation block, read once per block;
//   - 4 Q8_1 blocks (128 K elements) staged per barrier pair.
// Per block and thread: 2 A blocks (4 words + vec2) to registers, then 16 B blocks (8 words +
// vec2) each feeding 2 x 8 dp4a. The 16 B reads of a subgroup hit only 2 distinct shared
// addresses (broadcast), the A reads 16.
//
// Wrapper defines:
//   MMQ_L128_ACCSAT    1 = dotPacked4x8AccSatEXT (OpSDotAccSat), 0 = dotPacked4x8EXT + add (OpSDot).
//                      Nibbles (0..15) x int8 over 8 dp4a cannot saturate: both are bit-identical.
//   MMQ_L128_TWO_LEVEL 1 = #545 two-level accumulation (partial per super-block, flushed into
//                      the running sum), 0 = llama.cpp's one-level sums.
//
// Q4_K super-block (144 bytes = 36 words): word 0 = (d, dmin) fp16x2, words 1..3 = scales[12],
// words 4..35 = qs[128] (low nibble -> even sub-block, high nibble -> odd sub-block).

#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_control_flow_attributes : enable

#ifndef MMQ_L128_ACCSAT
#error "define MMQ_L128_ACCSAT"
#endif
#ifndef MMQ_L128_TWO_LEVEL
#error "define MMQ_L128_TWO_LEVEL"
#endif
// Compile-form knobs (#2480 Arc probe; defaults = the first form measured):
//   MMQ_L128_UNROLL   1 = [[unroll]] hints (spirv-opt then fully unrolls literal-bound loops), 0 = plain loops.
//   MMQ_L128_SPEC     1 = tile sizes are specialization constants with these defaults (as llama.cpp declares them):
//                     spirv-opt cannot fold them, so loops reach the driver rolled and the driver decides.
//   MMQ_L128_F16SCALE 1 = (d*sc, dmin*mn) and (d_x, s_x) stored in shared memory as packed fp16x2 (llama.cpp's
//                     FLOAT16 form), 0 = f32 vec2.
#ifndef MMQ_L128_UNROLL
#define MMQ_L128_UNROLL 1
#endif
#ifndef MMQ_L128_SPEC
#define MMQ_L128_SPEC 0
#endif
#ifndef MMQ_L128_F16SCALE
#define MMQ_L128_F16SCALE 0
#endif
#if MMQ_L128_UNROLL
#define L128_UNROLL [[unroll]]
#else
#define L128_UNROLL
#endif

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly  buffer BufW   { uint  weight[]; }; // Q4_K blob
layout(set = 0, binding = 1, std430) readonly  buffer BufXq  { uvec4 xq4[]; };    // [N*K/16] (int8 x 16)
layout(set = 0, binding = 2, std430) readonly  buffer BufXds { vec2  xds[]; };    // [N*K/32]
layout(set = 0, binding = 3, std430) writeonly buffer BufC   { float c[]; };      // [N*M]

layout(push_constant) uniform PushConstants {
    uint M;            // output dim (weight rows)
    uint K;            // contraction dim (multiple of 256)
    uint N;            // batch size (input rows)
    uint blocksPerRow; // = K / 256 (super-blocks)
    uint rowUints;     // unused
} pc;

#if MMQ_L128_SPEC
// The dispatch grid (C#) assumes BM = BN = 64 and 128 threads; nothing passes specialization data, so these defaults hold.
layout(constant_id = 0) const uint BM = 64u;
layout(constant_id = 1) const uint BN = 64u;
layout(constant_id = 2) const uint BK_STEP = 4u;
layout(constant_id = 3) const uint WM = 32u;
layout(constant_id = 4) const uint WN = 32u;
layout(constant_id = 5) const uint WARP = 32u;
layout(constant_id = 6) const uint TM = 2u;
layout(constant_id = 7) const uint TN = 2u;
#else
const uint BM = 64u;
const uint BN = 64u;
const uint BK_STEP = 4u;     // 32-element blocks per barrier pair (128 K elements)
const uint WM = 32u;
const uint WN = 32u;
const uint WARP = 32u;       // logical warp (thread grouping only)
const uint TM = 2u;
const uint TN = 2u;
#endif
const uint WNITER = (WM * WN) / (WARP * TM * TN);   // 8
const uint WSUBN = WN / WNITER;                     // 4
const uint NSUMS = TM * WNITER * TN;                // 32
const uint SB_WORDS = 36u;

// MMQ_L128_F32B (#2480 review): stage the activation pair (d_x, s_x) as f32 even when the weight pair is fp16.
// s_x is a 32-element block sum and real models exceed fp16's 65504 there (docs/PRECISION.md E13), and d_x = amax/127
// goes subnormal below amax ~7.8e-3. The weight pair (d*sc, dmin*mn) is bounded by its own fp16 source.
#ifndef MMQ_L128_F32B
#define MMQ_L128_F32B 0
#endif
#if MMQ_L128_F16SCALE
struct BlockA { uint qs[4]; uint dm; };   // dm = packHalf2x16(d*sc, dmin*mn)
#define L128_PACK_A(v) packHalf2x16(v)
#define L128_UNPACK_A(u) unpackHalf2x16(u)
#define L128_ZERO_A 0u
#else
struct BlockA { uint qs[4]; vec2 dm; };
#define L128_PACK_A(v) (v)
#define L128_UNPACK_A(u) (u)
#define L128_ZERO_A vec2(0.0)
#endif
#if MMQ_L128_F16SCALE && !MMQ_L128_F32B
struct BlockB { int qs[8]; uint ds; };    // ds = packHalf2x16(d_x, s_x)
#define L128_PACK_B(v) packHalf2x16(v)
#define L128_UNPACK_B(u) unpackHalf2x16(u)
#else
struct BlockB { int qs[8]; vec2 ds; };
#define L128_PACK_B(v) (v)
#define L128_UNPACK_B(u) (u)
#endif

shared BlockA bufA[BM * BK_STEP];
shared BlockB bufB[BN * BK_STEP];

BlockA cacheA[TM];
BlockB cacheB;

void main() {
    const uint lid = gl_LocalInvocationID.x;
    const uint mBase = gl_WorkGroupID.x * BM;
    const uint tBase = gl_WorkGroupID.y * BN;

    const uint warpI = lid / WARP;
    const uint tiw = lid % WARP;
    const uint tiwr = tiw % (WM / TM);     // 0..15
    const uint tiwc = tiw / (WM / TM);     // 0..1
    const uint warpR = warpI % (BM / WM);  // 0..1
    const uint warpC = warpI / (BM / WM);  // 0..1

    // A staging: 4 threads per weight row (one packed word each), 32 rows per pass, 2 passes.
    const uint loadIqsA = lid % 4u;
    const uint loadRowA = lid / 4u;
    // B staging: 2 threads per token row (one uvec4 each), 64 rows in one pass.
    const uint loadIqsB = lid % 2u;
    const uint loadRowB = lid / 2u;

    const uint rowWords = pc.blocksPerRow * SB_WORDS;
    const uint kBlocks = pc.K >> 5u;       // 32-element blocks per row
    const uint xqRowVec4 = pc.K >> 4u;     // uvec4 per activation row

    float sums[NSUMS];
#if MMQ_L128_TWO_LEVEL
    float part[NSUMS];
#endif
    L128_UNROLL for (uint i = 0u; i < NSUMS; i++) {
        sums[i] = 0.0;
#if MMQ_L128_TWO_LEVEL
        part[i] = 0.0;
#endif
    }

    for (uint blk0 = 0u; blk0 < kBlocks; blk0 += BK_STEP) {
        // ---- stage A: packed nibbles + (d*sc, dmin*mn) per 32-element block ----
        L128_UNROLL for (uint l = 0u; l < BM; l += 32u) {
            const uint rLocal = loadRowA + l;
            const uint mGlobal = mBase + rLocal;
            L128_UNROLL for (uint ks = 0u; ks < BK_STEP; ks++) {
                const uint blk = blk0 + ks;
                const uint sb = blk & 7u;                    // sub-block within the super-block
                const uint bufIdx = ks * BM + rLocal;
                if (mGlobal < pc.M) {
                    const uint sbBase = mGlobal * rowWords + (blk >> 3u) * SB_WORDS;
                    const uint qsIdx = sbBase + 4u + (sb >> 1u) * 8u + loadIqsA * 2u;
                    const uint shift = (sb & 1u) * 4u;
                    const uint v0 = (weight[qsIdx]      >> shift) & 0x0F0F0F0Fu;
                    const uint v1 = (weight[qsIdx + 1u] >> shift) & 0x0F0F0F0Fu;
                    bufA[bufIdx].qs[loadIqsA] = v0 | (v1 << 4u);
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
                        bufA[bufIdx].dm = L128_PACK_A(unpackHalf2x16(w0) * vec2(float(sc), float(mn)));
                    }
                } else {
                    bufA[bufIdx].qs[loadIqsA] = 0u;
                    if (loadIqsA == 0u) bufA[bufIdx].dm = L128_ZERO_A;
                }
            }
        }

        // ---- stage B: Q8_1 activations + (d_x, s_x) per 32-element block ----
        {
            const uint tGlobal = tBase + loadRowB;
            L128_UNROLL for (uint ks = 0u; ks < BK_STEP; ks++) {
                const uint blk = blk0 + ks;
                const uint bufIdx = ks * BN + loadRowB;
                uvec4 v = uvec4(0u);
                if (tGlobal < pc.N) {
                    v = xq4[tGlobal * xqRowVec4 + blk * 2u + loadIqsB];
                }
                bufB[bufIdx].qs[loadIqsB * 4u]      = int(v.x);
                bufB[bufIdx].qs[loadIqsB * 4u + 1u] = int(v.y);
                bufB[bufIdx].qs[loadIqsB * 4u + 2u] = int(v.z);
                bufB[bufIdx].qs[loadIqsB * 4u + 3u] = int(v.w);
                if (loadIqsB == 0u) {
                    bufB[bufIdx].ds = L128_PACK_B(tGlobal < pc.N ? xds[tGlobal * kBlocks + blk] : vec2(0.0));
                }
            }
        }

        barrier();

        for (uint ks = 0u; ks < BK_STEP; ks++) {
            L128_UNROLL for (uint cr = 0u; cr < TM; cr++) {
                cacheA[cr] = bufA[ks * BM + warpR * WM + tiwr * TM + cr];
            }
            L128_UNROLL for (uint wsic = 0u; wsic < WNITER; wsic++) {
                L128_UNROLL for (uint cc = 0u; cc < TN; cc++) {
                    cacheB = bufB[ks * BN + warpC * WN + wsic * WSUBN + tiwc * TN + cc];
                    L128_UNROLL for (uint cr = 0u; cr < TM; cr++) {
                        int q = 0;
                        L128_UNROLL for (uint iqs = 0u; iqs < 8u; iqs++) {
                            const int qa = int((cacheA[cr].qs[iqs >> 1u] >> ((iqs & 1u) * 4u)) & 0x0F0F0F0Fu);
#if MMQ_L128_ACCSAT
                            q = dotPacked4x8AccSatEXT(qa, cacheB.qs[iqs], q);
#else
                            q += dotPacked4x8EXT(qa, cacheB.qs[iqs]);
#endif
                        }
                        const vec2 dm = L128_UNPACK_A(cacheA[cr].dm);
                        const vec2 ds = L128_UNPACK_B(cacheB.ds);
                        const float v = ds.x * dm.x * float(q) - dm.y * ds.y;
#if MMQ_L128_TWO_LEVEL
                        part[(wsic * TN + cc) * TM + cr] += v;
#else
                        sums[(wsic * TN + cc) * TM + cr] += v;
#endif
                    }
                }
            }
        }

        barrier();

#if MMQ_L128_TWO_LEVEL
        // #545: flush the partial once per super-block (8 blocks = 2 steps of BK_STEP).
        if (((blk0 + BK_STEP) & 7u) == 0u) {
            L128_UNROLL for (uint i = 0u; i < NSUMS; i++) {
                sums[i] += part[i];
                part[i] = 0.0;
            }
        }
#endif
    }

    const uint dr = mBase + warpR * WM + tiwr * TM;
    L128_UNROLL for (uint wsic = 0u; wsic < WNITER; wsic++) {
        const uint dc = tBase + warpC * WN + wsic * WSUBN + tiwc * TN;
        L128_UNROLL for (uint cc = 0u; cc < TN; cc++) {
            L128_UNROLL for (uint cr = 0u; cr < TM; cr++) {
                if (dr + cr < pc.M && dc + cc < pc.N) {
                    c[(dc + cc) * pc.M + dr + cr] = sums[(wsic * TN + cc) * TM + cr];
                }
            }
        }
    }
}
