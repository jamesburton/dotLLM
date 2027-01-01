// Shared by the nemochonk indexer kernels (nemochonk_indexer_select.glsl, nemochonk_indexer_keys.glsl, nemochonk_indexer_pick.glsl): the exact F32 score of one key, its
// order-preserving uint image, and the monotone 16-bit key. The includer declares keyv[] (F16 key rows, eight per uvec4), keyWord(), sq4[] (the query row in shared
// memory), sw[] (the scaled head weights) and pc (heads, dim, mut). One definition, `precise`, so every kernel scores a key to the same bits.
// #2517: the key row is read as 16-byte vectors and ONCE for all heads (the scalar loop re-read it per head and waited on every 4-byte load: ~2 ms per layer at
// depth 4096, one workgroup per query row at decode). Per head the arithmetic is the scalar loop's: elements ascending, one fma each, heads summed in order, so the
// scores (and so the selection) are bit-identical. dim % 8 == 0 and heads <= 8 take the vector path; any other shape keeps the scalar loop.
// precise: every operation contributing to the score is NoContraction, so the (inlined) call sites cannot fuse differently and the same key always scores the same bits.
precise float score(uint j) {
    uint words = pc.dim >> 1u;
    float s = 0.0;
    if ((words & 3u) == 0u && pc.heads <= 8u) {
        uint kb4 = (j * words) >> 2u, chunks = words >> 2u;
        float d[8];
        [[unroll]] for (uint h = 0u; h < 8u; ++h) d[h] = 0.0;
        for (uint c = 0u; c < chunks; ++c) {
            uvec4 kk = keyv[kb4 + c];
            vec2 a = unpackHalf2x16(kk.x), b = unpackHalf2x16(kk.y), cc = unpackHalf2x16(kk.z), e = unpackHalf2x16(kk.w);
            [[unroll]] for (uint h = 0u; h < 8u; ++h) {
                if (h < pc.heads) {
                    uint qb4 = ((h * pc.dim) >> 2u) + 2u * c;
                    vec4 q0 = sq4[qb4], q1 = sq4[qb4 + 1u];
                    float x = d[h];
                    x = fma(q0.x, a.x, x); x = fma(q0.y, a.y, x); x = fma(q0.z, b.x, x); x = fma(q0.w, b.y, x);
                    x = fma(q1.x, cc.x, x); x = fma(q1.y, cc.y, x); x = fma(q1.z, e.x, x); x = fma(q1.w, e.y, x);
                    d[h] = x;
                }
            }
        }
        for (uint h = 0u; h < pc.heads; ++h) s = fma(max(d[h], 0.0), sw[h], s);
    } else {
        uint kb = j * words;
        for (uint h = 0u; h < pc.heads; ++h) {
            float d = 0.0;
            uint qb = h * pc.dim;
            for (uint w = 0u; w < words; ++w) {
                vec2 k2 = unpackHalf2x16(keyWord(kb + w));
                d = fma(sq4[(qb + 2u * w) >> 2u][(qb + 2u * w) & 3u], k2.x, d);
                d = fma(sq4[(qb + 2u * w + 1u) >> 2u][(qb + 2u * w + 1u) & 3u], k2.y, d);
            }
            s = fma(max(d, 0.0), sw[h], s);
        }
    }
    return s == 0.0 ? 0.0 : s;   // -0 -> +0: the CPU's float compare treats them as equal
}
uint orderKey(float s) { uint u = floatBitsToUint(s); return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u); }


// Monotone 16-bit image of a score: F16 round-to-nearest of the magnitude (overflow past 65504 saturates to inf), ordered across the sign so that
// s_a < s_b implies key_a <= key_b. Equal scores give equal keys. Mutant 4 drops the sign order (truncated magnitude only: NOT monotone).
uint key16(float s) {
    // NaN: ordered exactly where the legacy orderKey puts it (sign bit set: below every number, else above every number), so the key stays monotone in orderKey.
    if (isnan(s)) return (floatBitsToUint(s) & 0x80000000u) != 0u ? 0u : 0xFFFFu;
    float a = abs(s);
    uint h = a > 65504.0 ? 0x7C00u : (packHalf2x16(vec2(a, 0.0)) & 0x7FFFu);
    if (pc.mut == 4u) return h;
    return s < 0.0 ? 0x7FFFu - h : (0x8000u | h);
}
