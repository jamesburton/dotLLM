// nemochonk lightning-indexer top-k selection (#2493; CPU NemoChonkOps.IndexerSelect, llama.cpp build_indexer_top_k + ggml_lightning_indexer + ggml_top_k).
// One 256-lane workgroup per query row at position p = basePos + row. When more than k keys are visible (p + 1 > k), the score of key j <= p is
//   s_j = sum_h relu(q_h . key_j) * w_h * scale        (w = indexer.proj x, scale = 1 / sqrt(heads * dim))
// and the k best keys are written ASCENDING to sel[row][0..k) with cnt[row] = k; else cnt[row] = 0 (dense: every visible key).
// Selection is exact and matches the CPU's rule: threshold = the k-th largest score, every key above it, then keys equal to it in ascending
// position until k are taken. The threshold comes from a 4-pass 8-bit radix select over the order-preserving uint image of the scores; the scores
// are RECOMPUTED in every pass (5 passes) rather than stored, so no F32 score tensor is ever written (precision rule 1). +-0 scores are unified.
// mut (TEST-ONLY mutants): 1 = IndexerTopKHalved (keep k / 2 keys); 2 = IndexerTieDescending (keys equal to the threshold are taken in DESCENDING
// position instead of ascending).
#include "nemochonk_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufQ   { ACT_T iq[]; };    // [T][heads * dim]
layout(set = 0, binding = 1, std430) readonly  buffer BufW   { ACT_T iw[]; };    // [T][heads] (unscaled)
layout(set = 0, binding = 2, std430) readonly  buffer BufKey { uvec4 keyv[]; };  // [cap][dim] F16, eight per uvec4 (two per word)
uint keyWord(uint i) { return keyv[i >> 2u][i & 3u]; }
layout(set = 0, binding = 3, std430) writeonly buffer BufSel { uint sel[]; };    // [T][topK]
layout(set = 0, binding = 4, std430) writeonly buffer BufCnt { uint cnt[]; };    // [T]
layout(push_constant) uniform PushConstants { uint T; uint basePos; uint heads; uint dim; uint topK; float scale; uint mut; } pc;

shared vec4 sq4[256];   // the query row, [heads * dim <= 1024] floats as vec4 (#2517: vector LDS reads)
shared float sw[16];
shared uint hist[256];
shared uint sTot[64];
shared uint sSel[3];

// #2517: the key row is read as 16-byte vectors and ONCE for all heads (the scalar loop re-read it per head and waited on every 4-byte load: ~2 ms per layer at
// depth 4096, one workgroup per query row at decode). Per head the arithmetic is the scalar loop's: elements ascending, one fma each, heads summed in order, so the
// scores (and so the selection) are bit-identical. dim % 8 == 0 and heads <= 8 take the vector path; any other shape keeps the scalar loop.
float score(uint j) {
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

// Exclusive prefix sum of one uint per lane across the workgroup, in lane order; total in `tot`. Uniform control flow only.
uint wgExclusive(uint b, out uint tot) {
    uint x = subgroupExclusiveAdd(b);
    uint s = subgroupAdd(b);
    if (subgroupElect()) sTot[gl_SubgroupID] = s;
    barrier();
    uint off = 0u, all = 0u;
    for (uint i = 0u; i < gl_NumSubgroups; ++i) { uint v = sTot[i]; if (i < gl_SubgroupID) off += v; all += v; }
    barrier();
    tot = all;
    return x + off;
}

void main() {
    uint r = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x;
    uint visible = pc.basePos + r + 1u;
    uint k = pc.mut == 1u ? max(1u, pc.topK / 2u) : pc.topK;
    if (visible <= k) { if (tid == 0u) cnt[r] = 0u; return; }
    uint qn = pc.heads * pc.dim;
    for (uint i = tid; i < qn; i += 256u) sq4[i >> 2u][i & 3u] = actToF(iq[r * qn + i]);
    if (tid < pc.heads) sw[tid] = actToF(iw[r * pc.heads + tid]) * pc.scale;
    barrier();

    uint prefix = 0u, mask = 0u, need = k;
    for (uint pass = 0u; pass < 4u; ++pass) {
        uint shift = 24u - 8u * pass;
        hist[tid] = 0u;
        barrier();
        for (uint j = tid; j < visible; j += 256u) {
            uint u = orderKey(score(j));
            if ((u & mask) == prefix) atomicAdd(hist[(u >> shift) & 0xFFu], 1u);
        }
        barrier();
        if (tid == 0u) {
            uint cum = 0u, b = 0u;
            for (int bi = 255; bi >= 0; --bi) {
                uint c = hist[uint(bi)];
                if (cum + c >= need) { b = uint(bi); break; }
                cum += c;
            }
            sSel[0] = b; sSel[1] = need - cum; sSel[2] = hist[b];   // after the last pass: keys equal to the threshold
        }
        barrier();
        prefix |= sSel[0] << shift;
        need = sSel[1];
        mask |= 0xFFu << shift;
        barrier();
    }
    uint thr = prefix, ties = need, tieAll = sSel[2];   // keys equal to thr that are taken (ascending), of tieAll equal keys

    uint outCount = 0u, tieSeen = 0u;
    for (uint base = 0u; base < visible; base += 256u) {
        uint j = base + tid;
        uint u = j < visible ? orderKey(score(j)) : 0u;
        uint isTie = (j < visible && u == thr) ? 1u : 0u;
        uint tieTot;
        uint tieEx = wgExclusive(isTie, tieTot);
        bool tieTaken = pc.mut == 2u ? tieSeen + tieEx >= tieAll - ties : tieSeen + tieEx < ties;
        uint take = ((j < visible && u > thr) || (isTie == 1u && tieTaken)) ? 1u : 0u;
        uint takeTot;
        uint takeEx = wgExclusive(take, takeTot);
        // Bounded write: score() is inlined at several call sites and may contract differently, so the compaction must never trust its own count.
        if (take == 1u && outCount + takeEx < k) sel[r * pc.topK + outCount + takeEx] = j;
        tieSeen += tieTot;
        outCount += takeTot;
    }
    if (tid == 0u) cnt[r] = min(outCount, k);
}
