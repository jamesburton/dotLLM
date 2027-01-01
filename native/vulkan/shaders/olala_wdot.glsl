// Row dot products against quantized weights read IN PLACE (never widened): Q8_0, Q6_K or BF16 rows times activation columns.
// Included by the GEMV and MoE kernels. The includer defines WT_Q8_0 | WT_Q6_K | WT_BF16, WG_SIZE (= 64 lanes, one workgroup per output
// row; Q8_0 GEMV: ROWS rows via WDOT_MULTIROW, #2006), a specialization constant NCOL (columns per dispatch of this routine), declares
//   readonly buffer { uint weight[]; }   (binding 0)    the raw weight blob
// and a function  float xAt(uint col, uint k)           activation element k of (the already clamped) column `col`.
// X_LOAD8 (Q8_0 only): the includer also provides xLoad8(col, k0, out vec4, out vec4) = x[col, k0 .. k0 + 7], k0 % 8 == 0 (16-byte load).
// Every weight is decoded once per lane and FMA'd against NCOL columns; accumulation is F32 (private array gAcc).

#ifdef WDOT_MULTIROW
const uint NACC = NCOL * ROWS;   // accumulator index: r * NCOL + cc
#else
const uint NACC = NCOL;
#endif
float gAcc[NACC];

uint readU16(uint idx16) {
    uint w = weight[idx16 >> 1u];
    return ((idx16 & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u);
}
uint read4(uint idx16) { return readU16(idx16) | (readU16(idx16 + 1u) << 16u); }
vec4 unpackS8(uint u) {
    ivec4 v = ivec4(int(u << 24), int(u << 16), int(u << 8), int(u)) >> 24;
    return vec4(v);
}
int sbyte(uint u16, uint hi) {
    uint b = hi != 0u ? (u16 >> 8u) & 0xFFu : u16 & 0xFFu;
    return int(b ^ 0x80u) - 128;
}

#if defined(WT_Q8_0)
// 32 weights = one 34-byte block = 17 uint16: [0] fp16 scale, [1..16] 32 int8. Four lanes per block, 8 int8 each.
#ifdef NC_Q8_MUT
// Q8_MUT (TEST-ONLY mutant, nemochonk Q8_0 expert banks #2493): 1 swaps the two int8 quads each lane reads. Defined only by the nemochonk Q8_0 MoE wrappers,
// so no other Q8_0 binary changes.
layout(constant_id = 7) const uint Q8_MUT = 0u;
#endif
void rowDot(uint row, uint K, uint lane, uint colBase, uint colLimit) {
    uint bpr = K >> 5u;
    uint rowBase16 = row * bpr * 17u;
    uint blockInWindow = lane >> 2u;
    uint sub = lane & 3u;
    for (uint w0 = 0u; w0 < bpr; w0 += WG_SIZE / 4u) {
        uint blk = w0 + blockInWindow;
        if (blk >= bpr) continue;
        uint b16 = rowBase16 + blk * 17u;
        float d = unpackHalf2x16(readU16(b16)).x;
        uint qb = b16 + 1u + 4u * sub;
        vec4 wa = unpackS8(readU16(qb) | (readU16(qb + 1u) << 16u));
        vec4 wb = unpackS8(readU16(qb + 2u) | (readU16(qb + 3u) << 16u));
#ifdef NC_Q8_MUT
        if (Q8_MUT == 1u) { vec4 t = wa; wa = wb; wb = t; }
#endif
        uint k0 = blk * 32u + sub * 8u;
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
            uint col = min(colBase + cc, colLimit);
#ifdef X_LOAD8
            vec4 xa, xb; xLoad8(col, k0, xa, xb);
            float dq = wa.x * xa.x;
            dq = fma(wa.y, xa.y, dq); dq = fma(wa.z, xa.z, dq); dq = fma(wa.w, xa.w, dq);
            dq = fma(wb.x, xb.x, dq); dq = fma(wb.y, xb.y, dq);
            dq = fma(wb.z, xb.z, dq); dq = fma(wb.w, xb.w, dq);
#else
            float dq = wa.x * xAt(col, k0);
            dq = fma(wa.y, xAt(col, k0 + 1u), dq); dq = fma(wa.z, xAt(col, k0 + 2u), dq); dq = fma(wa.w, xAt(col, k0 + 3u), dq);
            dq = fma(wb.x, xAt(col, k0 + 4u), dq); dq = fma(wb.y, xAt(col, k0 + 5u), dq);
            dq = fma(wb.z, xAt(col, k0 + 6u), dq); dq = fma(wb.w, xAt(col, k0 + 7u), dq);
#endif
            gAcc[cc] = fma(d, dq, gAcc[cc]);
        }
    }
}
#ifdef WDOT_MULTIROW
// ROWS consecutive output rows per workgroup (#2006): the activation vectors are loaded once per lane and column and reused for every row, so
// the (dominant) activation read traffic per output element falls by ROWS. Per (row, column) the arithmetic and its order are exactly rowDot's.
// Rows past M are clamped to row M - 1 (computed, never stored).
void rowDotRows(uint row0, uint M, uint K, uint lane, uint colBase, uint colLimit) {
    uint bpr = K >> 5u;
    uint blockInWindow = lane >> 2u;
    uint sub = lane & 3u;
    for (uint w0 = 0u; w0 < bpr; w0 += WG_SIZE / 4u) {
        uint blk = w0 + blockInWindow;
        if (blk >= bpr) continue;
        float dr[ROWS]; vec4 war[ROWS]; vec4 wbr[ROWS];
        [[unroll]] for (uint r = 0u; r < ROWS; ++r) {
            uint b16 = min(row0 + r, M - 1u) * bpr * 17u + blk * 17u;
            dr[r] = unpackHalf2x16(readU16(b16)).x;
            uint qb = b16 + 1u + 4u * sub;
            war[r] = unpackS8(readU16(qb) | (readU16(qb + 1u) << 16u));
            wbr[r] = unpackS8(readU16(qb + 2u) | (readU16(qb + 3u) << 16u));
        }
        uint k0 = blk * 32u + sub * 8u;
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
            uint col = min(colBase + cc, colLimit);
            vec4 xa, xb; xLoad8(col, k0, xa, xb);
            [[unroll]] for (uint r = 0u; r < ROWS; ++r) {
                float dq = war[r].x * xa.x;
                dq = fma(war[r].y, xa.y, dq); dq = fma(war[r].z, xa.z, dq); dq = fma(war[r].w, xa.w, dq);
                dq = fma(wbr[r].x, xb.x, dq); dq = fma(wbr[r].y, xb.y, dq);
                dq = fma(wbr[r].z, xb.z, dq); dq = fma(wbr[r].w, xb.w, dq);
                gAcc[r * NCOL + cc] = fma(dr[r], dq, gAcc[r * NCOL + cc]);
            }
        }
    }
}
#endif
#elif defined(WT_Q6_K)
// Super-block of 256 = 210 bytes = 105 uint16: ql[128] qh[64] scales[16] int8, fp16 d. Sixteen lanes per super-block, 16 outputs each
// (layout derivation: matmul_q6_k_gemv_f32_coalesced.comp).
void rowDot(uint row, uint K, uint lane, uint colBase, uint colLimit) {
    uint bpr = K >> 8u;
    uint rowBase16 = row * bpr * 105u;
    uint blockInWindow = lane >> 4u;
    uint t = lane & 15u;
    uint hf = t >> 3u;
    uint j = t & 7u;
    uint l0 = 4u * j;
    uint isc = j >> 2u;
    for (uint w0 = 0u; w0 < bpr; w0 += WG_SIZE / 16u) {
        uint blk = w0 + blockInWindow;
        if (blk >= bpr) continue;
        uint b16 = rowBase16 + blk * 105u;
        float d = unpackHalf2x16(readU16(b16 + 104u)).x;
        uint qlA = read4(b16 + (64u * hf + l0) / 2u);
        uint qlB = read4(b16 + (64u * hf + 32u + l0) / 2u);
        uint qh  = read4(b16 + 64u + (32u * hf + l0) / 2u);
        float s0 = float(sbyte(readU16(b16 + 96u + 4u * hf + (isc + 0u) / 2u), (isc + 0u) & 1u));
        float s1 = float(sbyte(readU16(b16 + 96u + 4u * hf + (isc + 2u) / 2u), (isc + 2u) & 1u));
        float s2 = float(sbyte(readU16(b16 + 96u + 4u * hf + (isc + 4u) / 2u), (isc + 4u) & 1u));
        float s3 = float(sbyte(readU16(b16 + 96u + 4u * hf + (isc + 6u) / 2u), (isc + 6u) & 1u));
        uvec4 lA = uvec4(qlA & 0xFFu, (qlA >> 8) & 0xFFu, (qlA >> 16) & 0xFFu, (qlA >> 24) & 0xFFu);
        uvec4 lB = uvec4(qlB & 0xFFu, (qlB >> 8) & 0xFFu, (qlB >> 16) & 0xFFu, (qlB >> 24) & 0xFFu);
        uvec4 hB = uvec4(qh & 0xFFu, (qh >> 8) & 0xFFu, (qh >> 16) & 0xFFu, (qh >> 24) & 0xFFu);
        vec4 q0 = vec4((lA & 0xFu) | (((hB >> 0u) & 3u) << 4u)) - vec4(32.0);
        vec4 q1 = vec4((lB & 0xFu) | (((hB >> 2u) & 3u) << 4u)) - vec4(32.0);
        vec4 q2 = vec4((lA >> 4u)  | (((hB >> 4u) & 3u) << 4u)) - vec4(32.0);
        vec4 q3 = vec4((lB >> 4u)  | (((hB >> 6u) & 3u) << 4u)) - vec4(32.0);
        uint k0 = blk * 256u + hf * 128u + l0;   // x[256 blk + 128 hf + l0 .. +3]; the other groups at +32, +64, +96
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
            uint col = min(colBase + cc, colLimit);
            vec4 x0 = vec4(xAt(col, k0), xAt(col, k0 + 1u), xAt(col, k0 + 2u), xAt(col, k0 + 3u));
            vec4 x1 = vec4(xAt(col, k0 + 32u), xAt(col, k0 + 33u), xAt(col, k0 + 34u), xAt(col, k0 + 35u));
            vec4 x2 = vec4(xAt(col, k0 + 64u), xAt(col, k0 + 65u), xAt(col, k0 + 66u), xAt(col, k0 + 67u));
            vec4 x3 = vec4(xAt(col, k0 + 96u), xAt(col, k0 + 97u), xAt(col, k0 + 98u), xAt(col, k0 + 99u));
            gAcc[cc] += d * (s0 * dot(q0, x0) + s1 * dot(q1, x1) + s2 * dot(q2, x2) + s3 * dot(q3, x3));
        }
    }
}
#elif defined(WT_BF16)
// Row-major BF16, two elements per uint word (K is even).
void rowDot(uint row, uint K, uint lane, uint colBase, uint colLimit) {
    uint pairs = K >> 1u;
    uint rowWord = row * pairs;
    for (uint p = lane; p < pairs; p += WG_SIZE) {
        uint w = weight[rowWord + p];
        float w0 = bf16Lo(w), w1 = bf16Hi(w);
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
            uint col = min(colBase + cc, colLimit);
            gAcc[cc] = fma(w0, xAt(col, 2u * p), gAcc[cc]);
            gAcc[cc] = fma(w1, xAt(col, 2u * p + 1u), gAcc[cc]);
        }
    }
}
#elif defined(WT_F16)
// Row-major IEEE half, two elements per uint word (K is even): the Neutrino-2 EoRA B factor (#2509).
void rowDot(uint row, uint K, uint lane, uint colBase, uint colLimit) {
    uint pairs = K >> 1u;
    uint rowWord = row * pairs;
    for (uint p = lane; p < pairs; p += WG_SIZE) {
        vec2 h = unpackHalf2x16(weight[rowWord + p]);
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
            uint col = min(colBase + cc, colLimit);
            gAcc[cc] = fma(h.x, xAt(col, 2u * p), gAcc[cc]);
            gAcc[cc] = fma(h.y, xAt(col, 2u * p + 1u), gAcc[cc]);
        }
    }
}
#elif defined(WT_Q8G64)
// Neutrino-2 server side tensor (#2509): row-major [M, K] uint8 codes (w = (q - 128) * scale) followed by one f16 scale per 64 codes. Includer: the GEMV, whose push constants carry M.
// Eight codes (two words) per lane step; K % 8 == 0 (and the row start is word aligned). Used for the router and the loop message gates.
void rowDot(uint row, uint K, uint lane, uint colBase, uint colLimit) {
    uint qWords = (pc.M * K) >> 2u;      // scales start after the codes
    uint rowWord = (row * K) >> 2u;
    for (uint p = lane; p < (K >> 3u); p += WG_SIZE) {
        uint k0 = p * 8u;
        uint q0 = weight[rowWord + 2u * p], q1 = weight[rowWord + 2u * p + 1u];
        uint sidx = (row * K + k0) >> 6u;
        float sc = unpackHalf2x16(weight[qWords + (sidx >> 1u)] >> (16u * (sidx & 1u))).x;
        vec4 wa = vec4(float(int(q0 & 0xFFu) - 128), float(int((q0 >> 8u) & 0xFFu) - 128), float(int((q0 >> 16u) & 0xFFu) - 128), float(int(q0 >> 24u) - 128));
        vec4 wb = vec4(float(int(q1 & 0xFFu) - 128), float(int((q1 >> 8u) & 0xFFu) - 128), float(int((q1 >> 16u) & 0xFFu) - 128), float(int(q1 >> 24u) - 128));
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
            uint col = min(colBase + cc, colLimit);
            vec4 xa, xb; xLoad8(col, k0, xa, xb);
            float dq = wa.x * xa.x;
            dq = fma(wa.y, xa.y, dq); dq = fma(wa.z, xa.z, dq); dq = fma(wa.w, xa.w, dq);
            dq = fma(wb.x, xb.x, dq); dq = fma(wb.y, xb.y, dq);
            dq = fma(wb.z, xb.z, dq); dq = fma(wb.w, xb.w, dq);
            gAcc[cc] = fma(sc, dq, gAcc[cc]);
        }
    }
}
#elif defined(WT_MXFP4)
// MXFP4 (nemochonk routed experts, #2493): 32 weights = one 17-byte block, byte 0 an E8M0 scale, bytes 1..16 packed nibbles (low nibble -> element j,
// high nibble -> element j + 16). Value = kvalues[nibble] * 2^(e - 127) / 2 (llama.cpp dequantize_row_mxfp4; e8m0Half as moe_indexed_matmul_mxfp4_f32).
// Blocks are not 4-byte aligned: every 32-bit read is a funnel shift of the two covering words. Four lanes per block; lane sub s owns nibble bytes
// 4s .. 4s + 3, i.e. elements 4s .. 4s + 3 and 4s + 16 .. 4s + 19.
// MX_MUT (TEST-ONLY mutant, #2493): 1 swaps the low/high nibble element mapping, 2 reads the scale one exponent too high. 0 in production.
layout(constant_id = 7) const uint MX_MUT = 0u;
const float MX_KV[16] = float[16](0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);
float mxE8m0Half(uint e) {
    if (MX_MUT == 2u) e += 1u;
    uint bits = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23);
    return uintBitsToFloat(bits);
}
uint mxWordAt(uint byteOff) {
    uint wi = byteOff >> 2u, sh = (byteOff & 3u) * 8u;
    uint lo = weight[wi];
    return sh == 0u ? lo : (lo >> sh) | (weight[wi + 1u] << (32u - sh));
}
void rowDot(uint row, uint K, uint lane, uint colBase, uint colLimit) {
    uint bpr = K >> 5u;
    uint rowByte = row * bpr * 17u;
    uint blockInWindow = lane >> 2u;
    uint sub = lane & 3u;
    for (uint w0 = 0u; w0 < bpr; w0 += WG_SIZE / 4u) {
        uint blk = w0 + blockInWindow;
        if (blk >= bpr) continue;
        uint off = rowByte + blk * 17u;
        float d = mxE8m0Half(mxWordAt(off) & 0xFFu);
        uint q = mxWordAt(off + 1u + 4u * sub);
        vec4 lo = vec4(MX_KV[q & 0xFu], MX_KV[(q >> 8u) & 0xFu], MX_KV[(q >> 16u) & 0xFu], MX_KV[(q >> 24u) & 0xFu]);
        vec4 hi = vec4(MX_KV[(q >> 4u) & 0xFu], MX_KV[(q >> 12u) & 0xFu], MX_KV[(q >> 20u) & 0xFu], MX_KV[(q >> 28u) & 0xFu]);
        if (MX_MUT == 1u) { vec4 t = lo; lo = hi; hi = t; }
        uint k0 = blk * 32u + sub * 4u;
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
            uint col = min(colBase + cc, colLimit);
            float dq = lo.x * xAt(col, k0);
            dq = fma(lo.y, xAt(col, k0 + 1u), dq); dq = fma(lo.z, xAt(col, k0 + 2u), dq); dq = fma(lo.w, xAt(col, k0 + 3u), dq);
            dq = fma(hi.x, xAt(col, k0 + 16u), dq); dq = fma(hi.y, xAt(col, k0 + 17u), dq);
            dq = fma(hi.z, xAt(col, k0 + 18u), dq); dq = fma(hi.w, xAt(col, k0 + 19u), dq);
            gAcc[cc] = fma(d, dq, gAcc[cc]);
        }
    }
}
#elif defined(WT_F32)
// Row-major F32. Olala: TEST-ONLY (#2166), the merged-weights LoRA oracle stores an adapted projection as F32 so the oracle carries W + scale A B exactly
// (OlalaVulkanOptions.AllowF32Weights is a test switch). nemochonk (#2493): SHIPPED for the model-declared F32 indexer.proj, read in place as the GGUF
// stores it (never a widened copy); the tiny parity tests also use it for F32 dense matrices under NemoChonkVulkanOptions.AllowF32Weights.
void rowDot(uint row, uint K, uint lane, uint colBase, uint colLimit) {
    uint rowWord = row * K;
    for (uint k = lane; k < K; k += WG_SIZE) {
        float w = uintBitsToFloat(weight[rowWord + k]);
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
            uint col = min(colBase + cc, colLimit);
            gAcc[cc] = fma(w, xAt(col, k), gAcc[cc]);
        }
    }
}
#elif defined(WT_NC_KQ)
// nemochonk K-quant / IQ-codebook rows read in place (#2525): the includer also defines KQ_<type>; codebook types bind their table at KQ_GRID_BINDING.
#include "nemochonk_wdot_kq.glsl"
#else
#error "define WT_Q8_0, WT_Q6_K, WT_BF16, WT_MXFP4, WT_Q8G64, WT_F16 or WT_F32"
#endif

// Workgroup sum of one value per lane (subgroup add + shared pass); the result is valid in lane 0 only.
shared float wdotPartials[NACC][WG_SIZE];
float gTot[NACC];
void reduceAcc(uint lane) {
    float sums[NACC];
    [[unroll]] for (uint cc = 0u; cc < NACC; ++cc) sums[cc] = subgroupAdd(gAcc[cc]);
    if (subgroupElect())
        [[unroll]] for (uint cc = 0u; cc < NACC; ++cc) wdotPartials[cc][gl_SubgroupID] = sums[cc];
    barrier();
    [[unroll]] for (uint cc = 0u; cc < NACC; ++cc) {
        float tot = 0.0;
        if (lane == 0u)
            for (uint i = 0u; i < gl_NumSubgroups; i++) tot += wdotPartials[cc][i];
        gTot[cc] = tot;
    }
    barrier();
}
