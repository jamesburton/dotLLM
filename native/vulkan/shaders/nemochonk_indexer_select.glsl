// nemochonk lightning-indexer top-k selection (#2493; CPU NemoChonkOps.IndexerSelect, llama.cpp build_indexer_top_k + ggml_lightning_indexer + ggml_top_k).
// One 256-lane workgroup per query row at position p = basePos + row. When more than k keys are visible (p + 1 > k), the score of key j <= p is
//   s_j = sum_h relu(q_h . key_j) * w_h * scale        (w = indexer.proj x, scale = 1 / sqrt(heads * dim))
// and the k best keys are written ASCENDING to sel[row][0..k) with cnt[row] = k; else cnt[row] = 0 (dense: every visible key).
// Selection is exact and matches the CPU's rule: threshold = the k-th largest score, every key above it, then keys equal to it in ascending
// position until k are taken. No F32 score tensor is ever written (precision rule 1).
//
// Two bodies (#2519):
//  - IDX_LEGACY (and the in-kernel fallback above LIM keys): the #2493/#2517 kernel. A 4-pass 8-bit radix select over the order-preserving uint image of the
//    scores; the scores are RECOMPUTED in every pass (5 passes). +-0 scores are unified.
//  - cached (default, decode / small-row): each score is computed ONCE and stored in LDS as a monotonically rounded 16-bit key (F16, overflow saturating to inf,
//    sign-ordered: s_a < s_b => key_a <= key_b), 2 B per key for the first CACHE keys; the keys beyond that keep 2 bits (above / boundary) in LDS bitmaps filled by a
//    third recompute. A 2-pass radix select over the 16-bit keys finds the boundary bin; keys in higher bins are selected outright; only the keys IN the boundary bin
//    are re-scored in exact F32 (a 4-pass radix over just those, then the ascending-position tie-break), so the selected set equals the legacy kernel's bit for bit.
//    Uncached keys cost 3 score evaluations instead of 5; cached keys 1. Above LIM = CACHE + UNC keys the cached body falls back to the legacy one in the same kernel.
// mut (TEST-ONLY mutants): 1 = IndexerTopKHalved (keep k / 2 keys); 2 = IndexerTieDescending (keys equal to the threshold are taken in DESCENDING position
// instead of ascending); 3 = no boundary recompute (the boundary bin is taken first-k by position from the F16 keys); 4 = the 16-bit key is the truncated F16
// magnitude without the sign order (not monotone); 5 = the cached body is used one key past LIM (LDS fallback threshold off by one); 6 = the boundary list path drops its last entry; 7 = the list capacity compare is one too loose (nB <= LIST + 1).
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
#ifndef IDX_LEGACY
// #2519 score cache. LDS budget (gfx1151 maxComputeSharedMemorySize = 32768): 5452 B above + 21376 (cache) + 2560 (bitmaps) + 3264 (boundary list) = 32652 B.
const uint CACHE = 10688u;                  // keys cached as 16-bit order keys, two per word
const uint UNC = 10240u;                    // keys beyond CACHE whose class (above / boundary) is kept as a bit
const uint LIM = CACHE + UNC;               // above this many visible keys the legacy body runs
shared uint sCache[CACHE / 2u];
shared uint sAbv[UNC / 32u];
shared uint sBnd[UNC / 32u];
// Boundary list: the positions of the keys in the boundary bin, ascending, 16 bits each, so the exact F32 passes run over a dense list instead of
// re-testing every visible key (the divergent exact pass was +19-25 % over the legacy kernel on tie-heavy populations). sTake: one decision bit per entry.
const uint LIST = 1536u;
shared uint sList[LIST / 2u];
shared uint sTake[LIST / 32u];
#endif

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

// The legacy body: 4-pass radix select, scores recomputed in every pass.
void legacySelect(uint r, uint tid, uint visible, uint k) {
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

#ifndef IDX_LEGACY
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
uint cachedKey(uint j) { return (sCache[j >> 1u] >> ((j & 1u) * 16u)) & 0xFFFFu; }
// 16-bit key of key j: from the cache, or recomputed for the keys beyond it.
uint keyOf(uint j) { return j < CACHE ? cachedKey(j) : key16(score(j)); }
// 0 = below the boundary bin, 1 = in it, 2 = above it, given the boundary key t16.
uint classOf(uint j, uint t16) {
    if (j < CACHE) { uint c = cachedKey(j); return c > t16 ? 2u : (c == t16 ? 1u : 0u); }
    if (j - CACHE >= UNC) return 0u;   // never read past the bitmaps (only reachable through mutant 5; the visible-key limit keeps real callers inside)
    uint b = (j - CACHE) >> 5u, m = 1u << ((j - CACHE) & 31u);
    return (sAbv[b] & m) != 0u ? 2u : ((sBnd[b] & m) != 0u ? 1u : 0u);
}
// Thread 0: the bin holding the `need`-th largest count; sSel = { bin, need left inside it, keys in it }.
void pickBin(uint need, uint tid) {
    if (tid == 0u) {
        uint cum = 0u, b = 0u;
        for (int bi = 255; bi >= 0; --bi) {
            uint c = hist[uint(bi)];
            if (cum + c >= need) { b = uint(bi); break; }
            cum += c;
        }
        sSel[0] = b; sSel[1] = need - cum; sSel[2] = hist[b];
    }
}

void cachedSelect(uint r, uint tid, uint visible, uint k) {
    uint nC = min(visible, CACHE);
    for (uint i = tid; i < UNC / 32u; i += 256u) { sAbv[i] = 0u; sBnd[i] = 0u; }
    // pass A: score every key once, fill the cache, histogram the high byte
    hist[tid] = 0u;
    barrier();
    for (uint w = tid; w < (nC + 1u) / 2u; w += 256u) {
        uint j0 = 2u * w, j1 = j0 + 1u;
        uint k0 = key16(score(j0));
        uint k1 = j1 < nC ? key16(score(j1)) : 0u;
        sCache[w] = k0 | (k1 << 16u);
        atomicAdd(hist[k0 >> 8u], 1u);
        if (j1 < nC) atomicAdd(hist[k1 >> 8u], 1u);
    }
    for (uint j = CACHE + tid; j < visible; j += 256u) atomicAdd(hist[key16(score(j)) >> 8u], 1u);
    barrier();
    pickBin(k, tid);
    barrier();
    uint hiBin = sSel[0], needA = sSel[1];
    barrier();
    // pass B: low byte inside the high bin
    hist[tid] = 0u;
    barrier();
    for (uint j = tid; j < visible; j += 256u) {
        uint c = keyOf(j);
        if ((c >> 8u) == hiBin) atomicAdd(hist[c & 0xFFu], 1u);
    }
    barrier();
    pickBin(needA, tid);
    barrier();
    uint t16 = (hiBin << 8u) | sSel[0], need16 = sSel[1], nB = sSel[2];   // k = (keys above t16) + need16; nB keys sit in the boundary bin
    barrier();
    // pass C: the class of every uncached key, kept as two bits
    if (visible > CACHE) {
        for (uint j = CACHE + tid; j < visible; j += 256u) {
            uint c = key16(score(j));
            if (j - CACHE >= UNC) continue;
            uint b = (j - CACHE) >> 5u, m = 1u << ((j - CACHE) & 31u);
            if (c > t16) atomicOr(sAbv[b], m);
            else if (c == t16) atomicOr(sBnd[b], m);
        }
        barrier();
    }
    // exact F32 selection among the boundary keys only (skipped when every one of them is taken, or by mutant 3)
    bool exact = nB > need16 && pc.mut != 3u;
    uint thr = 0u, ties = need16, tieAll = nB;
    bool useList = exact && nB <= (pc.mut == 7u ? LIST + 1u : LIST);   // mutant 7: the capacity compare one too loose
    if (useList) {
        // compact the boundary keys (ascending position) into sList, then run the exact radix over the dense list
        for (uint i = tid; i < LIST / 2u; i += 256u) sList[i] = 0u;
        if (tid < LIST / 32u) sTake[tid] = 0u;
        barrier();
        uint run = 0u;
        for (uint base = 0u; base < visible; base += 256u) {
            uint j = base + tid;
            uint isB = (j < visible && classOf(j, t16) == 1u) ? 1u : 0u;
            uint tot;
            uint ex = wgExclusive(isB, tot);
            if (isB == 1u && run + ex < LIST) atomicOr(sList[(run + ex) >> 1u], j << (((run + ex) & 1u) * 16u));
            run += tot;
        }
        barrier();
        uint nL = pc.mut == 6u ? nB - 1u : nB;
        uint prefix = 0u, mask = 0u, need = need16;
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint shift = 24u - 8u * pass;
            hist[tid] = 0u;
            barrier();
            for (uint i = tid; i < nL; i += 256u) {
                uint u = orderKey(score((sList[i >> 1u] >> ((i & 1u) * 16u)) & 0xFFFFu));
                if ((u & mask) == prefix) atomicAdd(hist[(u >> shift) & 0xFFu], 1u);
            }
            barrier();
            pickBin(need, tid);
            barrier();
            prefix |= sSel[0] << shift;
            need = sSel[1];
            mask |= 0xFFu << shift;
            barrier();
        }
        thr = prefix; ties = need; tieAll = sSel[2];
        // per-entry decision: above the exact threshold, or equal to it among the first `ties` by list (= ascending position) order
        uint tieSeen = 0u;
        for (uint base = 0u; base < nL; base += 256u) {
            uint i = base + tid;
            bool valid = i < nL;
            uint u = valid ? orderKey(score((sList[i >> 1u] >> ((i & 1u) * 16u)) & 0xFFFFu)) : 0u;
            uint isTie = (valid && u == thr) ? 1u : 0u;
            uint tieTot;
            uint tieEx = wgExclusive(isTie, tieTot);
            bool tieTaken = pc.mut == 2u ? tieSeen + tieEx >= tieAll - ties : tieSeen + tieEx < ties;
            if (valid && (u > thr || (isTie == 1u && tieTaken))) atomicOr(sTake[i >> 5u], 1u << (i & 31u));
            tieSeen += tieTot;
        }
        barrier();
        uint outCount = 0u, runB = 0u;
        for (uint base = 0u; base < visible; base += 256u) {
            uint j = base + tid;
            uint cls = j < visible ? classOf(j, t16) : 0u;
            uint isB = cls == 1u ? 1u : 0u;
            uint bTot;
            uint bEx = wgExclusive(isB, bTot);
            uint li = runB + bEx;
            bool bTake = isB == 1u && li < LIST && ((sTake[li >> 5u] >> (li & 31u)) & 1u) != 0u;
            uint take = (cls == 2u || bTake) ? 1u : 0u;
            uint takeTot;
            uint takeEx = wgExclusive(take, takeTot);
            if (take == 1u && outCount + takeEx < k) sel[r * pc.topK + outCount + takeEx] = j;
            runB += bTot;
            outCount += takeTot;
        }
        if (tid == 0u) cnt[r] = min(outCount, k);
        return;
    }
    if (exact) {
        uint prefix = 0u, mask = 0u, need = need16;
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint shift = 24u - 8u * pass;
            hist[tid] = 0u;
            barrier();
            for (uint j = tid; j < visible; j += 256u) {
                if (classOf(j, t16) == 1u) {
                    uint u = orderKey(score(j));
                    if ((u & mask) == prefix) atomicAdd(hist[(u >> shift) & 0xFFu], 1u);
                }
            }
            barrier();
            pickBin(need, tid);
            barrier();
            prefix |= sSel[0] << shift;
            need = sSel[1];
            mask |= 0xFFu << shift;
            barrier();
        }
        thr = prefix; ties = need; tieAll = sSel[2];
    }
    uint outCount = 0u, tieSeen = 0u;
    for (uint base = 0u; base < visible; base += 256u) {
        uint j = base + tid;
        uint cls = j < visible ? classOf(j, t16) : 0u;
        uint u = 0u;
        if (exact && cls == 1u) u = orderKey(score(j));
        // exact: the boundary keys above the exact threshold are taken, those equal to it by ascending position; otherwise every boundary key is "tied" (taken first-ties by position)
        uint isTie = (cls == 1u && (!exact || u == thr)) ? 1u : 0u;
        uint tieTot;
        uint tieEx = wgExclusive(isTie, tieTot);
        bool tieTaken = pc.mut == 2u ? tieSeen + tieEx >= tieAll - ties : tieSeen + tieEx < ties;
        uint take = (cls == 2u || (exact && cls == 1u && u > thr) || (isTie == 1u && tieTaken)) ? 1u : 0u;
        uint takeTot;
        uint takeEx = wgExclusive(take, takeTot);
        if (take == 1u && outCount + takeEx < k) sel[r * pc.topK + outCount + takeEx] = j;
        tieSeen += tieTot;
        outCount += takeTot;
    }
    if (tid == 0u) cnt[r] = min(outCount, k);
}
#endif

void main() {
    uint r = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x;
    uint visible = pc.basePos + r + 1u;
    uint k = pc.mut == 1u ? max(1u, pc.topK / 2u) : pc.topK;
    if (visible <= k) { if (tid == 0u) cnt[r] = 0u; return; }
    uint qn = pc.heads * pc.dim;
    for (uint i = tid; i < qn; i += 256u) sq4[i >> 2u][i & 3u] = actToF(iq[r * qn + i]);
    if (tid < pc.heads) sw[tid] = actToF(iw[r * pc.heads + tid]) * pc.scale;
    barrier();
#ifdef IDX_LEGACY
    legacySelect(r, tid, visible, k);
#else
    // Mutant 5: the cached body one key past its LDS capacity (the bitmap word index runs off the end).
    uint lim = pc.mut == 5u ? LIM + 1u : LIM;
    if (visible > lim) legacySelect(r, tid, visible, k);
    else cachedSelect(r, tid, visible, k);
#endif
}
