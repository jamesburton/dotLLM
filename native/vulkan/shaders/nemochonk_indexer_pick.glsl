// nemochonk lightning-indexer, split form, dispatch 2 of 2 (#2517 depth): the top-k selection from the stored 16-bit keys of nemochonk_indexer_keys.glsl.
// One 256-lane workgroup per query row. Rule and result are those of nemochonk_indexer_select.glsl (threshold = the k-th largest score, every key above it, then
// keys equal to it in ascending position; sel[row][0..k) ascending, cnt[row] = k; cnt[row] = 0 when the row attends densely):
//  1. a 2-pass radix select over the 16-bit keys finds the boundary key t16; keys above it are selected outright;
//  2. the keys IN the boundary bin are compacted (ascending position) into an LDS list and re-scored in exact F32 (4-pass radix over the list, then the
//     ascending-position tie-break), one decision bit per entry;
//  3. the output scan walks the keys EIGHT per lane (2048 per round; the one-workgroup kernel walked 256 per round with four barriers each).
// A boundary bin holding more than LIST keys (near-identical keys, e.g. a one-token prompt repeated) takes the per-key exact path of the one-workgroup kernel.
// No limit on the visible keys (the keys live in a device buffer, positions are 32-bit), so 36K and beyond stay on this path.
// mut (TEST-ONLY): 1 = IndexerTopKHalved; 2 = ties taken in DESCENDING position; 3 = no boundary recompute (first-k by position from the 16-bit keys);
// 6 = the boundary list drops its last entry; 7 = the list capacity compare is one too loose; 9 = the output scan gives every boundary key of a lane the lane's
// first list index (the in-lane offset is dropped); 11 = the output scan steps 2048 keys but the lanes are laid 7 keys apart (keys skipped / repeated).
#include "nemochonk_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufQ   { ACT_T iq[]; };    // [T][heads * dim]
layout(set = 0, binding = 1, std430) readonly  buffer BufW   { ACT_T iw[]; };    // [T][heads] (unscaled)
layout(set = 0, binding = 2, std430) readonly  buffer BufKey { uvec4 keyv[]; };  // [cap][dim] F16
uint keyWord(uint i) { return keyv[i >> 2u][i & 3u]; }
layout(set = 0, binding = 3, std430) readonly  buffer BufIk  { uint ikey[]; };   // [T][stride] words, two 16-bit keys per word
layout(set = 0, binding = 4, std430) writeonly buffer BufSel { uint sel[]; };    // [T][topK]
layout(set = 0, binding = 5, std430) writeonly buffer BufCnt { uint cnt[]; };    // [T]
layout(push_constant) uniform PushConstants { uint T; uint basePos; uint heads; uint dim; uint topK; float scale; uint mut; uint stride; uint rowOff; } pc;   // rowOff: first query row (batched decode, #2571)

shared vec4 sq4[256];
shared float sw[16];
shared uint hist[256];
shared uint sTot[64];
shared uint sSel[3];
const uint LIST = 2048u;          // boundary keys re-scored through the dense list (32-bit positions)
shared uint sList[LIST];
shared uint sTake[LIST / 32u];
const uint KPL = 8u;              // keys per lane and round of the compaction / output scans

#include "nemochonk_indexer_score.glsl"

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
uint keyAt(uint rw, uint j) { return (ikey[rw + (j >> 1u)] >> ((j & 1u) * 16u)) & 0xFFFFu; }
// 0 = below the boundary key, 1 = equal to it, 2 = above it.
uint classOfKey(uint c, uint t16) { return c > t16 ? 2u : (c == t16 ? 1u : 0u); }

void main() {
    uint r = gl_WorkGroupID.x + pc.rowOff, tid = gl_LocalInvocationID.x;
    uint visible = pc.basePos + r + 1u;
    uint k = pc.mut == 1u ? max(1u, pc.topK / 2u) : pc.topK;
    if (visible <= k) { if (tid == 0u) cnt[r] = 0u; return; }
    uint qn = pc.heads * pc.dim;
    for (uint i = tid; i < qn; i += 256u) sq4[i >> 2u][i & 3u] = actToF(iq[r * qn + i]);
    if (tid < pc.heads) sw[tid] = actToF(iw[r * pc.heads + tid]) * pc.scale;
    uint rw = r * pc.stride, nW = (visible + 1u) >> 1u;
    // pass A: the high byte of every key
    hist[tid] = 0u;
    barrier();
    for (uint w = tid; w < nW; w += 256u) {
        uint v = ikey[rw + w];
        atomicAdd(hist[(v >> 8u) & 0xFFu], 1u);
        if (2u * w + 1u < visible) atomicAdd(hist[v >> 24u], 1u);
    }
    barrier();
    pickBin(k, tid);
    barrier();
    uint hiBin = sSel[0], needA = sSel[1];
    barrier();
    // pass B: the low byte inside the high bin
    hist[tid] = 0u;
    barrier();
    for (uint w = tid; w < nW; w += 256u) {
        uint v = ikey[rw + w];
        if (((v >> 8u) & 0xFFu) == hiBin) atomicAdd(hist[v & 0xFFu], 1u);
        if (2u * w + 1u < visible && (v >> 24u) == hiBin) atomicAdd(hist[(v >> 16u) & 0xFFu], 1u);
    }
    barrier();
    pickBin(needA, tid);
    barrier();
    uint t16 = (hiBin << 8u) | sSel[0], need16 = sSel[1], nB = sSel[2];   // k = (keys above t16) + need16; nB keys carry the boundary key
    barrier();

    bool exact = nB > need16 && pc.mut != 3u;                    // else every boundary key is taken (or, mutant 3, the first need16 by position)
    bool useList = exact && nB <= (pc.mut == 7u ? LIST + 1u : LIST);
    bool slow = (exact && !useList) || pc.mut == 3u;
    uint thr = 0u, ties = need16, tieAll = nB;
    if (slow) {
        // The one-workgroup kernel's per-key path: a boundary bin too large for the list.
        if (exact) {
            uint prefix = 0u, mask = 0u, need = need16;
            for (uint pass = 0u; pass < 4u; ++pass) {
                uint shift = 24u - 8u * pass;
                hist[tid] = 0u;
                barrier();
                for (uint j = tid; j < visible; j += 256u) {
                    if (keyAt(rw, j) == t16) {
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
            uint cls = j < visible ? classOfKey(keyAt(rw, j), t16) : 0u;
            uint u = 0u;
            if (exact && cls == 1u) u = orderKey(score(j));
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
        return;
    }

    uint lstep = pc.mut == 11u ? 7u : KPL;
    if (useList) {
        // compact the boundary keys (ascending position) into sList: lane order, then key order inside the lane
        if (tid < LIST / 32u) sTake[tid] = 0u;
        barrier();
        uint run = 0u;
        for (uint base = 0u; base < visible; base += 256u * KPL) {
            uint j0 = base + KPL * tid;
            uint kw[4];
            [[unroll]] for (uint u = 0u; u < 4u; ++u) kw[u] = j0 + 2u * u < visible ? ikey[rw + (j0 >> 1u) + u] : 0u;
            uint bm = 0u;
            [[unroll]] for (uint e = 0u; e < 8u; ++e)
                if (j0 + e < visible && ((kw[e >> 1u] >> ((e & 1u) * 16u)) & 0xFFFFu) == t16) bm |= 1u << e;
            uint tot;
            uint li = run + wgExclusive(uint(bitCount(bm)), tot);
            [[unroll]] for (uint e = 0u; e < 8u; ++e)
                if ((bm & (1u << e)) != 0u) { if (li < LIST) sList[li] = j0 + e; ++li; }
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
                uint u = orderKey(score(sList[i]));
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
            uint u = valid ? orderKey(score(sList[i])) : 0u;
            uint isTie = (valid && u == thr) ? 1u : 0u;
            uint tieTot;
            uint tieEx = wgExclusive(isTie, tieTot);
            bool tieTaken = pc.mut == 2u ? tieSeen + tieEx >= tieAll - ties : tieSeen + tieEx < ties;
            if (valid && (u > thr || (isTie == 1u && tieTaken))) atomicOr(sTake[i >> 5u], 1u << (i & 31u));
            tieSeen += tieTot;
        }
        barrier();
    }
    // output scan, eight keys per lane: keys above t16, and the boundary keys the list marked (every boundary key when none had to be dropped)
    uint outCount = 0u, runB = 0u;
    for (uint base = 0u; base < visible; base += 256u * KPL) {
        uint j0 = base + lstep * tid;
        uint kw[4];
        [[unroll]] for (uint u = 0u; u < 4u; ++u) kw[u] = j0 + 2u * u < visible ? ikey[rw + (j0 >> 1u) + u] : 0u;
        uint am = 0u, bm = 0u;
        [[unroll]] for (uint e = 0u; e < 8u; ++e) {
            if (j0 + e < visible) {
                uint c = (kw[e >> 1u] >> ((e & 1u) * 16u)) & 0xFFFFu;
                if (c > t16) am |= 1u << e; else if (c == t16) bm |= 1u << e;
            }
        }
        uint tk = am;
        uint bTot = 0u;
        if (useList) {
            uint li = runB + wgExclusive(uint(bitCount(bm)), bTot);
            [[unroll]] for (uint e = 0u; e < 8u; ++e) {
                if ((bm & (1u << e)) != 0u) {
                    if (li < LIST && ((sTake[li >> 5u] >> (li & 31u)) & 1u) != 0u) tk |= 1u << e;
                    if (pc.mut != 9u) ++li;
                }
            }
        } else tk |= bm;
        uint tTot;
        uint o = outCount + wgExclusive(uint(bitCount(tk)), tTot);
        [[unroll]] for (uint e = 0u; e < 8u; ++e)
            if ((tk & (1u << e)) != 0u) { if (o < k) sel[r * pc.topK + o] = j0 + e; ++o; }
        runB += bTot;
        outCount += tTot;
    }
    if (tid == 0u) cnt[r] = min(outCount, k);
}
