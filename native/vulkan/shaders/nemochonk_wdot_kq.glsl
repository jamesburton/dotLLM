// nemochonk (Mistral 5 Nano) in-place row decoders for the K-quant and IQ-codebook weight types of the unsloth UD files (#2525).
// Included by olala_wdot.glsl when WT_NC_KQ is defined (GEMV and routed-expert kernels) and by nemochonk_embed.glsl (token rows).
// The includer declares  readonly buffer { uint weight[]; }  (the raw GGUF blob, never widened into a stored copy) and defines exactly one of
//   KQ_Q4_K | KQ_Q5_K | KQ_Q6_K | KQ_Q3_K | KQ_Q2_K | KQ_BF16 | KQ_IQ4_XS | KQ_IQ3_XXS | KQ_IQ3_S | KQ_IQ2_XXS | KQ_IQ2_XS | KQ_IQ2_S | KQ_IQ1_S
// and, for the codebook types (KQ_GRID), KQ_GRID_BINDING: the binding of the codebook table (the CPU's own bytes, DotLLM.Cpu Dequantize.Iq*Grid).
//
// One routine per type:  kqDecode8(row, K, it, out wa, out wb)  = the eight weights of elements [8 it, 8 it + 8) of `row`, fully scaled
// (d * scale * q - dmin * min, or d * scale * grid * sign), decoded in registers from the block the elements live in. Layouts and formulas are
// DotLLM.Cpu.Kernels.Dequantize*'s (llama.cpp ggml-quants.c dequantize_row_*); the per-type tests compare every element against that decoder.
// K must be a multiple of 256 (8 for BF16); the host refuses other shapes by tensor name.
//
// KQ_MUT (TEST-ONLY mutants, spec constant 7): 1 drops the last 8-element chunk of every row, 2 swaps the two quads of every chunk. 0 in production.
layout(constant_id = 7) const uint KQ_MUT = 0u;

#if defined(KQ_IQ3_XXS) || defined(KQ_IQ3_S) || defined(KQ_IQ2_XXS) || defined(KQ_IQ2_XS) || defined(KQ_IQ2_S) || defined(KQ_IQ1_S)
#define KQ_GRID 1
layout(set = 0, binding = KQ_GRID_BINDING, std430) readonly buffer BufKqGrid { uint kqGrid[]; };
#endif

// Little-endian reads at any byte offset of the blob (blocks of 50 / 66 / 74 / 82 / 98 / 110 bytes are not word aligned).
uint kqU32(uint byteOff) {
    uint wi = byteOff >> 2u, sh = (byteOff & 3u) * 8u;
    uint lo = weight[wi];
    return sh == 0u ? lo : (lo >> sh) | (weight[wi + 1u] << (32u - sh));
}
uint kqU16(uint byteOff) {
    uint wi = byteOff >> 2u, sh = (byteOff & 3u) * 8u;
    uint lo = weight[wi] >> sh;
    if (sh == 24u) lo |= weight[wi + 1u] << 8u;
    return lo & 0xFFFFu;
}
uint kqU8(uint byteOff) { return (weight[byteOff >> 2u] >> ((byteOff & 3u) * 8u)) & 0xFFu; }
float kqHalf(uint byteOff) { return unpackHalf2x16(kqU16(byteOff)).x; }
uvec4 kqBytes(uint u) { return uvec4(u & 0xFFu, (u >> 8u) & 0xFFu, (u >> 16u) & 0xFFu, u >> 24u); }
uint kqByteOf(uint u, uint i) { return (u >> (8u * i)) & 0xFFu; }
// ksigns_iq2xs[i] = i | (parity(i) << 7): the 7-bit index with an eighth sign bit that makes the number of negative signs even.
uint kqKsigns(uint i) { return i | ((uint(bitCount(i)) & 1u) << 7u); }
vec4 kqSigns(uint s) { return vec4((s & 1u) != 0u ? -1.0 : 1.0, (s & 2u) != 0u ? -1.0 : 1.0, (s & 4u) != 0u ? -1.0 : 1.0, (s & 8u) != 0u ? -1.0 : 1.0); }

#if defined(KQ_Q4_K) || defined(KQ_Q5_K)
// Q4_K: 144 B = d f16 @0, dmin f16 @2, scales[12] @4, qs[128] @16.   Q5_K: 176 B = d, dmin, scales[12] @4, qh[32] @16, qs[128] @48.
// Element t of a super-block: sub-block j = t / 32, i = t % 32; nibble (j & 1) of qs[32 (j / 2) + i]; Q5_K adds bit j of qh[i] as bit 4.
#ifdef KQ_Q5_K
const uint KQ_BLOCK = 176u;
#else
const uint KQ_BLOCK = 144u;
#endif
void kqDecode8(uint row, uint K, uint it, out vec4 wa, out vec4 wb) {
    uint b = (row * (K >> 8u) + (it >> 5u)) * KQ_BLOCK;
    uint t0 = (it & 31u) * 8u;
    uint j = t0 >> 5u, i0 = t0 & 31u;
    uint hw = weight[b >> 2u];   // the block is word aligned: d and dmin share one word
    vec2 dd = unpackHalf2x16(hw);
    uint s0 = weight[(b >> 2u) + 1u], s1 = weight[(b >> 2u) + 2u], s2 = weight[(b >> 2u) + 3u];   // scales[0..3], [4..7], [8..11]
    uint sc, mn;
    if (j < 4u) { sc = kqByteOf(s0, j) & 63u; mn = kqByteOf(s1, j) & 63u; }
    else {
        uint hi = kqByteOf(s2, j - 4u);
        sc = (hi & 0xFu) | ((kqByteOf(s0, j - 4u) >> 6u) << 4u);
        mn = (hi >> 4u) | ((kqByteOf(s1, j - 4u) >> 6u) << 4u);
    }
#ifdef KQ_Q5_K
    uint qsOff = b + 48u + (j >> 1u) * 32u + i0;
#else
    uint qsOff = b + 16u + (j >> 1u) * 32u + i0;
#endif
    uvec4 qa = kqBytes(weight[qsOff >> 2u]), qb = kqBytes(weight[(qsOff >> 2u) + 1u]);
    if ((j & 1u) != 0u) { qa >>= 4u; qb >>= 4u; } else { qa &= 0xFu; qb &= 0xFu; }
#ifdef KQ_Q5_K
    uvec4 ha = kqBytes(weight[(b + 16u + i0) >> 2u]), hb = kqBytes(weight[((b + 16u + i0) >> 2u) + 1u]);
    qa |= ((ha >> j) & 1u) << 4u; qb |= ((hb >> j) & 1u) << 4u;
#endif
    float fs = dd.x * float(sc), fm = dd.y * float(mn);
    wa = fs * vec4(qa) - vec4(fm);
    wb = fs * vec4(qb) - vec4(fm);
}
#elif defined(KQ_Q6_K)
// 210 B = ql[128] @0, qh[64] @128, scales[16] int8 @192, d f16 @208. Element t: half hf = t / 128, u = t % 128, group g = u / 32, l = u % 32:
// low nibble (g < 2) or high nibble of ql[64 hf + 32 (g & 1) + l], bits 2g..2g+1 of qh[32 hf + l] as bits 4..5, minus 32; scale scales[8 hf + l / 16 + 2 g].
void kqDecode8(uint row, uint K, uint it, out vec4 wa, out vec4 wb) {
    uint b = (row * (K >> 8u) + (it >> 5u)) * 210u;
    uint t0 = (it & 31u) * 8u;
    uint hf = t0 >> 7u, u = t0 & 127u, g = u >> 5u, l0 = u & 31u;
    float d = kqHalf(b + 208u);
    uint sraw = kqU8(b + 192u + 8u * hf + (l0 >> 4u) + 2u * g);
    float sc = d * float(int(sraw ^ 0x80u) - 128);
    uint qlOff = b + 64u * hf + 32u * (g & 1u) + l0;
    uvec4 qa = kqBytes(kqU32(qlOff)), qb = kqBytes(kqU32(qlOff + 4u));
    if (g >= 2u) { qa >>= 4u; qb >>= 4u; } else { qa &= 0xFu; qb &= 0xFu; }
    uint qhOff = b + 128u + 32u * hf + l0;
    uvec4 ha = kqBytes(kqU32(qhOff)), hb = kqBytes(kqU32(qhOff + 4u));
    qa |= ((ha >> (2u * g)) & 3u) << 4u; qb |= ((hb >> (2u * g)) & 3u) << 4u;
    wa = sc * (vec4(qa) - vec4(32.0));
    wb = sc * (vec4(qb) - vec4(32.0));
}
#elif defined(KQ_Q3_K) || defined(KQ_Q2_K)
// Q2_K: 84 B = scales[16] @0 (low nibble scale, high nibble min), qs[64] @16, d f16 @80, dmin f16 @82.
// Q3_K: 110 B = hmask[32] @0, qs[64] @32, scales[12] @96 (16 packed 6-bit scales, bias 32), d f16 @108.
// Both: element t reads bit pair (t / 32) % 4 of qs[32 (t / 128) + t % 32]; Q3_K adds bit t / 32 of hmask[t % 32] as bit 2, minus 4.
// (The transposed layout of ggml dequantize_row_q3_K: see DotLLM.Cpu DequantizeQ3_KScalar / UnpackQ3KScales.)
void kqDecode8(uint row, uint K, uint it, out vec4 wa, out vec4 wb) {
    uint t0 = (it & 31u) * 8u;
    uint sub = t0 >> 4u, i0 = t0 & 31u, sh = ((t0 >> 5u) & 3u) * 2u;
#ifdef KQ_Q2_K
    uint b = (row * (K >> 8u) + (it >> 5u)) * 84u;
    uint qsOff = b + 16u + 32u * (t0 >> 7u) + i0;
    uvec4 qa = (kqBytes(weight[qsOff >> 2u]) >> sh) & 3u, qb = (kqBytes(weight[(qsOff >> 2u) + 1u]) >> sh) & 3u;
    vec2 dd = unpackHalf2x16(weight[(b + 80u) >> 2u]);
    uint s = kqU8(b + sub);
    float fs = dd.x * float(s & 0xFu), fm = dd.y * float(s >> 4u);
    wa = fs * vec4(qa) - vec4(fm);
    wb = fs * vec4(qb) - vec4(fm);
#else
    uint b = (row * (K >> 8u) + (it >> 5u)) * 110u;
    uint qsOff = b + 32u + 32u * (t0 >> 7u) + i0;
    uvec4 qa = (kqBytes(kqU32(qsOff)) >> sh) & 3u, qb = (kqBytes(kqU32(qsOff + 4u)) >> sh) & 3u;
    uint hb = t0 >> 5u;
    uvec4 ha = (kqBytes(kqU32(b + i0)) >> hb) & 1u, hbv = (kqBytes(kqU32(b + i0 + 4u)) >> hb) & 1u;
    uint g = sub >> 2u, bb = sub & 3u;
    uint lowByte = kqU8(b + 96u + (g & 1u) * 4u + bb);
    uint low = g >= 2u ? lowByte >> 4u : lowByte & 0xFu;
    uint high = (kqU8(b + 104u + bb) >> (2u * g)) & 3u;
    float sc = kqHalf(b + 108u) * float(int(low | (high << 4u)) - 32);
    wa = sc * (vec4((ha << 2u) | qa) - vec4(4.0));
    wb = sc * (vec4((hbv << 2u) | qb) - vec4(4.0));
#endif
}
#elif defined(KQ_BF16)
// Row-major BF16: eight elements = four words (K % 8 == 0).
void kqDecode8(uint row, uint K, uint it, out vec4 wa, out vec4 wb) {
    uint w = (row * K + it * 8u) >> 1u;
    uint u0 = weight[w], u1 = weight[w + 1u], u2 = weight[w + 2u], u3 = weight[w + 3u];
    wa = vec4(bf16Lo(u0), bf16Hi(u0), bf16Lo(u1), bf16Hi(u1));
    wb = vec4(bf16Lo(u2), bf16Hi(u2), bf16Lo(u3), bf16Hi(u3));
}
#elif defined(KQ_IQ4_XS)
// 136 B = d f16 @0, scales_h u16 @2, scales_l[4] @4, qs[128] @8. Sub-block ib = t / 32 (6-bit scale: 4 bits of scales_l, 2 of scales_h, bias 32);
// element j < 16 of the sub-block is kvalues_iq4nl[low nibble of qs[16 ib + j]], element j + 16 the high nibble of the same byte.
const float KQ_IQ4NL[16] = float[16](-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);
void kqDecode8(uint row, uint K, uint it, out vec4 wa, out vec4 wb) {
    uint b = (row * (K >> 8u) + (it >> 5u)) * 136u;
    uint t0 = (it & 31u) * 8u;
    uint ib = t0 >> 5u, i0 = t0 & 31u;
    uint hw = weight[b >> 2u];
    float d = unpackHalf2x16(hw).x;
    uint scalesH = hw >> 16u;
    uint sl = weight[(b >> 2u) + 1u];
    uint ls = ((kqByteOf(sl, ib >> 1u) >> (4u * (ib & 1u))) & 0xFu) | (((scalesH >> (2u * ib)) & 3u) << 4u);
    float dl = d * float(int(ls) - 32);
    uint qsOff = b + 8u + ib * 16u + (i0 & 15u);
    uvec4 qa = kqBytes(weight[qsOff >> 2u]), qb = kqBytes(weight[(qsOff >> 2u) + 1u]);
    if (i0 >= 16u) { qa >>= 4u; qb >>= 4u; } else { qa &= 0xFu; qb &= 0xFu; }
    wa = dl * vec4(KQ_IQ4NL[qa.x], KQ_IQ4NL[qa.y], KQ_IQ4NL[qa.z], KQ_IQ4NL[qa.w]);
    wb = dl * vec4(KQ_IQ4NL[qb.x], KQ_IQ4NL[qb.y], KQ_IQ4NL[qb.z], KQ_IQ4NL[qb.w]);
}
#elif defined(KQ_IQ3_XXS) || defined(KQ_IQ3_S)
// Chunk = one pair of 4-element codebook entries (grid: 4 magnitude bytes per entry, one word). ib32 = sub-block, l = pair within it.
// IQ3_XXS: 98 B = d f16 @0, qs[64] @2 (8-bit grid indices), 8 x u32 @66 (four 7-bit ksigns indices, 4-bit scale in the top nibble).
// IQ3_S:  110 B = d f16 @0, qs[64] @2, qh[8] @66 (ninth index bit), signs[32] @74 (one sign byte per pair), scales[4] @106 (two 4-bit scales per byte).
void kqDecode8(uint row, uint K, uint it, out vec4 wa, out vec4 wb) {
    uint ib32 = (it & 31u) >> 2u, l = it & 3u;
#ifdef KQ_IQ3_XXS
    uint b = (row * (K >> 8u) + (it >> 5u)) * 98u;
    uint aux = kqU32(b + 66u + 4u * ib32);
    float db = kqHalf(b) * (0.5 + float(aux >> 28u)) * 0.5;
    uint q = kqU16(b + 2u + ib32 * 8u + 2u * l);
    uint g1 = q & 0xFFu, g2 = q >> 8u;
    uint signs = kqKsigns((aux >> (7u * l)) & 0x7Fu);
#else
    uint b = (row * (K >> 8u) + (it >> 5u)) * 110u;
    uint sb = kqU8(b + 106u + (ib32 >> 1u));
    float db = kqHalf(b) * float(1u + 2u * ((ib32 & 1u) == 0u ? sb & 0xFu : sb >> 4u));
    uint qh = kqU8(b + 66u + ib32);
    uint q = kqU16(b + 2u + ib32 * 8u + 2u * l);
    uint g1 = (q & 0xFFu) | ((qh << (8u - 2u * l)) & 0x100u);
    uint g2 = (q >> 8u) | ((qh << (7u - 2u * l)) & 0x100u);
    uint signs = kqU8(b + 74u + ib32 * 4u + l);
#endif
    wa = db * vec4(kqBytes(kqGrid[g1])) * kqSigns(signs);
    wb = db * vec4(kqBytes(kqGrid[g2])) * kqSigns(signs >> 4u);
}
#elif defined(KQ_IQ2_XXS) || defined(KQ_IQ2_XS) || defined(KQ_IQ2_S)
// Chunk = one 8-element codebook entry (grid: 8 magnitude bytes per entry, two words). ib32 = sub-block, l = entry within it.
// IQ2_XXS: 66 B = d f16 @0, 8 x (u32 four 8-bit grid indices, u32 four 7-bit ksigns indices + 4-bit scale in the top nibble) @2.
// IQ2_XS:  74 B = d f16 @0, qs u16[32] @2 (9-bit grid index, 7-bit ksigns index), scales[8] @66 (low nibble: entries 0-1, high: 2-3).
// IQ2_S:   82 B = d f16 @0, qs[32] @2 (low 8 index bits), signs[32] @34, qh[8] @66 (2 high index bits per entry), scales[8] @74.
void kqDecode8(uint row, uint K, uint it, out vec4 wa, out vec4 wb) {
    uint ib32 = (it & 31u) >> 2u, l = it & 3u;
#if defined(KQ_IQ2_XXS)
    uint b = (row * (K >> 8u) + (it >> 5u)) * 66u;
    uint a0 = kqU32(b + 2u + 8u * ib32), a1 = kqU32(b + 6u + 8u * ib32);
    float db = kqHalf(b) * (0.5 + float(a1 >> 28u)) * 0.25;
    uint g = (a0 >> (8u * l)) & 0xFFu;
    uint signs = kqKsigns((a1 >> (7u * l)) & 0x7Fu);
#elif defined(KQ_IQ2_XS)
    uint b = (row * (K >> 8u) + (it >> 5u)) * 74u;
    uint q = kqU16(b + 2u + (ib32 * 4u + l) * 2u);
    uint sb = kqU8(b + 66u + ib32);
    float db = kqHalf(b) * (0.5 + float(l < 2u ? sb & 0xFu : sb >> 4u)) * 0.25;
    uint g = q & 0x1FFu;
    uint signs = kqKsigns(q >> 9u);
#else
    uint b = (row * (K >> 8u) + (it >> 5u)) * 82u;
    uint sb = kqU8(b + 74u + ib32);
    float db = kqHalf(b) * (0.5 + float(l < 2u ? sb & 0xFu : sb >> 4u)) * 0.25;
    uint g = kqU8(b + 2u + ib32 * 4u + l) | (((kqU8(b + 66u + ib32) >> (2u * l)) & 3u) << 8u);
    uint signs = kqU8(b + 34u + ib32 * 4u + l);
#endif
    wa = db * vec4(kqBytes(kqGrid[2u * g])) * kqSigns(signs);
    wb = db * vec4(kqBytes(kqGrid[2u * g + 1u])) * kqSigns(signs >> 4u);
}
#elif defined(KQ_IQ1_S)
// 50 B = d f16 @0, qs[32] @2, qh u16[8] @34. Sub-block ib: scale 2 ((qh >> 12) & 7) + 1, delta sign bit 15, three high index bits per entry l at 3 l.
// Grid: 8 signed bytes (-1 / 0 / +1) per entry, two words; weight = d * scale * (grid + delta), delta = +-0.125.
void kqDecode8(uint row, uint K, uint it, out vec4 wa, out vec4 wb) {
    uint b = (row * (K >> 8u) + (it >> 5u)) * 50u;
    uint ib = (it & 31u) >> 2u, l = it & 3u;
    uint qh = kqU16(b + 34u + 2u * ib);
    float dl = kqHalf(b) * float(2u * ((qh >> 12u) & 7u) + 1u);
    float delta = (qh & 0x8000u) != 0u ? -0.125 : 0.125;
    uint g = kqU8(b + 2u + ib * 4u + l) | (((qh >> (3u * l)) & 7u) << 8u);
    ivec4 ga = (ivec4(kqBytes(kqGrid[2u * g])) ^ 0x80) - 128, gb = (ivec4(kqBytes(kqGrid[2u * g + 1u])) ^ 0x80) - 128;
    wa = dl * (vec4(ga) + vec4(delta));
    wb = dl * (vec4(gb) + vec4(delta));
}
#else
#error "nemochonk_wdot_kq.glsl: define one KQ_<type>"
#endif

#ifndef KQ_DECODE_ONLY
// The row dot of olala_wdot.glsl's contract: lane `lane` of a 64-lane workgroup owns chunks lane, lane + 64, ... of the row; F32 accumulation.
void rowDot(uint row, uint K, uint lane, uint colBase, uint colLimit) {
    uint items = K >> 3u;
    if (KQ_MUT == 1u) items -= 1u;
    for (uint it = lane; it < items; it += WG_SIZE) {
        vec4 wa, wb;
        kqDecode8(row, K, it, wa, wb);
        if (KQ_MUT == 2u) { vec4 t = wa; wa = wb; wb = t; }
        uint k0 = it * 8u;
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
            uint col = min(colBase + cc, colLimit);
#ifdef X_LOAD8
            vec4 xa, xb; xLoad8(col, k0, xa, xb);
#else
            vec4 xa = vec4(xAt(col, k0), xAt(col, k0 + 1u), xAt(col, k0 + 2u), xAt(col, k0 + 3u));
            vec4 xb = vec4(xAt(col, k0 + 4u), xAt(col, k0 + 5u), xAt(col, k0 + 6u), xAt(col, k0 + 7u));
#endif
            float dq = wa.x * xa.x;
            dq = fma(wa.y, xa.y, dq); dq = fma(wa.z, xa.z, dq); dq = fma(wa.w, xa.w, dq);
            dq = fma(wb.x, xb.x, dq); dq = fma(wb.y, xb.y, dq);
            dq = fma(wb.z, xb.z, dq); dq = fma(wb.w, xb.w, dq);
            gAcc[cc] += dq;
        }
    }
}
#endif
