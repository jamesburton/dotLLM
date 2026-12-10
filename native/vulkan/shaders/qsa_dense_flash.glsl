// Dense causal flash attention for the Qwen4-Exp QSA layers below the QSA budget (#2239 P1): F16 (KV_F16) or Q8_0 (KV_Q8) K/V read in place,
// head_dim 256, cooperative-matrix QK^T and P.V with F32 accumulation. Mirrors llama.cpp's flash_attn_cm1_flip.comp (UMA / hd256 tuning):
//   - one workgroup per (query head, 64-row query tile); 4 subgroups (wave64), each owns 16 query rows and the whole head dim:
//     Q (pre-scaled by 1/sqrt(256) = 1/16, exact) lives in 16 A-matrix registers, O in 16 F32 accumulator registers;
//   - K and V tiles of BC keys are staged ONCE per workgroup in separate LDS buffers (Q8_0 is dequantised into the F16 tile in the load, rule 2:
//     no wider copy exists anywhere else), with the next tile prefetched into registers while the current one is consumed;
//   - online softmax per row in F32 registers (4 lanes per row), lazy O rescale (only when a row max rises by more than TAU), P rounded to F16.
// Differences from llama.cpp, deliberately:
//   - QK^T can keep the hd256 hi/lo split of Q (S = Qh.K + Ql.K; K is exactly F16 so K_lo = 0), which #685 needed when plain f16 QK^T rounded BOTH
//     operands of the QK-normed Qwen3.5 / 3.6 hybrids. Here K is stored F16 anyway and only Q's rounding is at stake: on Qwen4-35B the plain form
//     (NO_QK_SPLIT, llama.cpp's) scores the same KL against the llama.cpp CPU oracle as the split (#2239 P1, in the PR), and the split spills
//     (256 VGPRs + scratch) and runs ~3x slower, so the shipped variants define NO_QK_SPLIT; the split twins stay for the probe arm.
//   - P carries the #1953 shift (here 2^14, so 2^14 * e^TAU stays inside F16 with TAU = 1): keys ~26 nats below the row max still contribute.
//   - The causal mask is computed (key position <= query position), tiles past the workgroup's last query are never loaded, and a subgroup whose
//     16 rows are all before a tile skips its MMAs for that tile.
// The output row is written normalised, directly into the [T, numHeads * 256] attention output (no split partials, no merge pass).
// Requires subgroup size 64 (host gate) and numHeads % numKvHeads == 0.

#extension GL_KHR_cooperative_matrix          : require
#extension GL_KHR_memory_scope_semantics      : require
#extension GL_KHR_shader_subgroup_basic       : require
#extension GL_KHR_shader_subgroup_shuffle     : require
#extension GL_KHR_shader_subgroup_vote        : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage        : require
#extension GL_EXT_control_flow_attributes     : enable

#ifndef BC
#define BC 16
#endif
#define BR          64                 // query rows per workgroup
#define SG_ROWS     16                 // query rows per subgroup
#define WG_SIZE     256
#define SG_SIZE     64
#define HD          256
#define HD16        (HD / 16)
#define LPR         (SG_SIZE / 16)     // lanes per row (4)
#define CPL         (BC / LPR)         // score columns per lane
#define NEG_INF     (-3.4e38)
#define P_SHIFT_LN  9.704060527839234  // 14 ln 2
#define TAU         1.0

#define KS          (HD + 8)           // K / V tile row stride in halves (16-byte aligned rows, staggered banks)
#define KS4         (KS / 4)
#define S_STRIDE    ((BC > 16 ? BC : 16) + 4)   // F32 score / O staging slab stride (floats)
#define P_STRIDE    (BC + 8)           // F16 P slab stride (halves)
#define QC          32                 // Q staging chunk (dims)
#define QS          (QC + 8)
#define QS4         (QS / 4)
#define ROWS_PT     (BC / 16)          // tile rows each thread loads (16 threads per row, 16 dims each)

layout(local_size_x = WG_SIZE, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly  buffer BufQ   { float q[]; };      // [T, numHeads * 256] F32, row qBase + r
#if defined(KV_TQ)
// TurboQuant (#2299 V3): code words at 1 / 2 (kw / vw), K / V norms at 12 / 13, centroids at 14 (kv_load.glsl); each loaded vector is decoded to the F16 LDS tile
// (centroid x norm, rounded once to F16): a bounded shared-memory tile, never a stored wider copy (rule 2). Q arrives rotated into K code space; the output is
// in V code space and the host rotates it back.
#include "kv_load.glsl"
#elif defined(KV_Q8)
layout(set = 0, binding = 1, std430) readonly  buffer BufK   { uint kw[]; };      // [pos, numKvHeads * 256] Q8_0 blocks: [f32 scale][32 x int8] (9 words)
layout(set = 0, binding = 2, std430) readonly  buffer BufV   { uint vw[]; };
#else
layout(set = 0, binding = 1, std430) readonly  buffer BufK   { uvec4 kw[]; };     // [pos, numKvHeads * 256] F16
layout(set = 0, binding = 2, std430) readonly  buffer BufV   { uvec4 vw[]; };
#endif
layout(set = 0, binding = 3, std430) writeonly buffer BufOut { vec4 outp[]; };    // [T, numHeads * 256] F32

layout(push_constant) uniform PushConstants {
    uint qBase;        // first row of q / out
    uint qCount;       // rows of this dispatch
    uint firstPos;     // position of row qBase
    uint numHeads;
    uint numKvHeads;
    float scale;       // 1 / sqrt(256)
} pc;

// A plain f16vec4(x) converts toward zero on gfx1151 (#2246). Round the mantissa to 10 bits in the integer domain (RNE, clamped to the F16 range) so the
// convert that follows is exact and driver independent.
vec4 roundToHalfRne(vec4 x) {
    uvec4 b = floatBitsToUint(clamp(x, vec4(-65504.0), vec4(65504.0)));
    b += uvec4(0xFFFu) + ((b >> 13u) & uvec4(1u));
    return uintBitsToFloat(b & uvec4(0xFFFFE000u));
}

shared f16vec4 kTile[BC * KS4];
shared f16vec4 vTile[BC * KS4];
shared float   sSlab[BR * S_STRIDE];
shared float16_t pSlab[BR * P_STRIDE];

// One thread's share of a tile: ROWS_PT rows x 16 dims, as 16 halves per row in two uvec4 (exact F16 bits).
uvec4 kr[ROWS_PT * 2];
uvec4 vr[ROWS_PT * 2];

#if defined(KV_TQ)
// 16 consecutive codes of head vector hv starting at dim d0 (a multiple of 16: word aligned at 4 and 8 bits) -> 16 halves (centroid * norm, RNE to F16).
void loadTq(bool isK, uint hv, uint d0, out uvec4 lo, out uvec4 hi) {
    uint wb = hv * TQ_CODE_UINTS + ((d0 * TQ_MSE_BITS) >> 5u);
    float norm = isK ? tqNorm(kn[tqNormWord(hv)], hv) : tqNorm(vn[tqNormWord(hv)], hv);
    float c[16];
    [[unroll]] for (uint j = 0u; j < 16u; j++) {
        uint bit = j * TQ_MSE_BITS;
        uint w = isK ? kw[wb + (bit >> 5u)] : vw[wb + (bit >> 5u)];
        c[j] = tqCent[(w >> (bit & 31u)) & TQ_CODE_MASK] * norm;
    }
    f16vec4 a = f16vec4(roundToHalfRne(vec4(c[0], c[1], c[2], c[3]))), b = f16vec4(roundToHalfRne(vec4(c[4], c[5], c[6], c[7])));
    f16vec4 e = f16vec4(roundToHalfRne(vec4(c[8], c[9], c[10], c[11]))), f = f16vec4(roundToHalfRne(vec4(c[12], c[13], c[14], c[15])));
    lo = uvec4(packFloat2x16(a.xy), packFloat2x16(a.zw), packFloat2x16(b.xy), packFloat2x16(b.zw));
    hi = uvec4(packFloat2x16(e.xy), packFloat2x16(e.zw), packFloat2x16(f.xy), packFloat2x16(f.zw));
}
#endif

#if defined(KV_Q8)
// 16 Q8_0 elements (half a block) at element index e (multiple of 16) of a word buffer -> 16 halves (value * scale, rounded once to F16).
uvec4 q8Half(uint w0, uint w1, uint w2, uint w3, float d, uint sel) {
    uint w = sel == 0u ? w0 : sel == 1u ? w1 : sel == 2u ? w2 : w3;
    vec4 f = vec4(float(bitfieldExtract(int(w), 0, 8)), float(bitfieldExtract(int(w), 8, 8)),
                  float(bitfieldExtract(int(w), 16, 8)), float(bitfieldExtract(int(w), 24, 8))) * d;
    f16vec4 h = f16vec4(roundToHalfRne(f));
    return uvec4(packFloat2x16(h.xy), packFloat2x16(h.zw), 0u, 0u);
}
void loadQ8(bool isK, uint elem, out uvec4 lo, out uvec4 hi) {
    uint blk = elem >> 5u, half16 = (elem >> 4u) & 1u;
    uint base = blk * 9u;
    float d = uintBitsToFloat(isK ? kw[base] : vw[base]);
    uint o = base + 1u + half16 * 4u;
    uint w0 = isK ? kw[o] : vw[o], w1 = isK ? kw[o + 1u] : vw[o + 1u], w2 = isK ? kw[o + 2u] : vw[o + 2u], w3 = isK ? kw[o + 3u] : vw[o + 3u];
    uvec4 a = q8Half(w0, w1, w2, w3, d, 0u), b = q8Half(w0, w1, w2, w3, d, 1u);
    uvec4 c = q8Half(w0, w1, w2, w3, d, 2u), e = q8Half(w0, w1, w2, w3, d, 3u);
    lo = uvec4(a.x, a.y, b.x, b.y);
    hi = uvec4(c.x, c.y, e.x, e.y);
}
#endif

// Prefetch the tile starting at key `kv0` into registers. Keys >= kvEnd are zero (their scores are masked anyway; V must be finite).
void loadTile(uint kv0, uint kvEnd, uint kvStride, uint hkv, uint tid) {
    uint d0 = (tid & 15u) * 16u;
    [[unroll]] for (uint r = 0u; r < uint(ROWS_PT); r++) {
        uint c = (tid >> 4u) + r * 16u;
        uint key = kv0 + c;
        if (key < kvEnd) {
            uint elem = key * kvStride + hkv * uint(HD) + d0;
#if defined(KV_TQ)
            uint hv = key * pc.numKvHeads + hkv;
            loadTq(true,  hv, d0, kr[r * 2u], kr[r * 2u + 1u]);
            loadTq(false, hv, d0, vr[r * 2u], vr[r * 2u + 1u]);
#elif defined(KV_Q8)
            loadQ8(true,  elem, kr[r * 2u], kr[r * 2u + 1u]);
            loadQ8(false, elem, vr[r * 2u], vr[r * 2u + 1u]);
#else
            kr[r * 2u] = kw[elem >> 3u]; kr[r * 2u + 1u] = kw[(elem >> 3u) + 1u];
            vr[r * 2u] = vw[elem >> 3u]; vr[r * 2u + 1u] = vw[(elem >> 3u) + 1u];
#endif
        } else {
            kr[r * 2u] = uvec4(0u); kr[r * 2u + 1u] = uvec4(0u);
            vr[r * 2u] = uvec4(0u); vr[r * 2u + 1u] = uvec4(0u);
        }
    }
}

f16vec4 h4(uint a, uint b) { return f16vec4(unpackFloat2x16(a), unpackFloat2x16(b)); }

void storeTile(uint tid) {
    uint d4 = (tid & 15u) * 4u;
    [[unroll]] for (uint r = 0u; r < uint(ROWS_PT); r++) {
        uint c = (tid >> 4u) + r * 16u;
        uint o = c * uint(KS4) + d4;
        uvec4 a = kr[r * 2u], b = kr[r * 2u + 1u];
        kTile[o] = h4(a.x, a.y); kTile[o + 1u] = h4(a.z, a.w); kTile[o + 2u] = h4(b.x, b.y); kTile[o + 3u] = h4(b.z, b.w);
        a = vr[r * 2u]; b = vr[r * 2u + 1u];
        vTile[o] = h4(a.x, a.y); vTile[o + 1u] = h4(a.z, a.w); vTile[o + 2u] = h4(b.x, b.y); vTile[o + 3u] = h4(b.z, b.w);
    }
}

void sgBarrier() { controlBarrier(gl_ScopeSubgroup, gl_ScopeSubgroup, gl_StorageSemanticsShared, gl_SemanticsAcquireRelease); }

void main() {
    uint h    = gl_WorkGroupID.x;
    uint tile = gl_WorkGroupID.y;
    uint tid  = gl_LocalInvocationID.x;
    uint sg   = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    uint lr   = lane / uint(LPR);
    uint lc   = lane % uint(LPR);

    uint group    = pc.numHeads / pc.numKvHeads;
    uint hkv      = h / group;
    uint kvStride = pc.numKvHeads * uint(HD);
    uint qStride  = pc.numHeads * uint(HD);

    uint wgRow0  = tile * uint(BR);
    uint wgRows  = min(uint(BR), pc.qCount - wgRow0);
    uint sgRow0  = wgRow0 + sg * uint(SG_ROWS);                  // local row (0..qCount) of this subgroup's first row
    uint myRow   = sgRow0 + lr;
    uint myPos   = pc.firstPos + myRow;                          // causal limit of this lane's row
    uint sgLastPos = pc.firstPos + min(sgRow0 + uint(SG_ROWS), pc.qCount) - 1u;   // valid only when sgRow0 < qCount
    bool sgActive  = sgRow0 < pc.qCount;
    uint kvEnd     = pc.firstPos + wgRow0 + wgRows;              // keys [0, kvEnd) are visible to some row of the workgroup
    uint nTiles    = (kvEnd + uint(BC) - 1u) / uint(BC);

    // ---- Q (scaled, hi / lo) into A registers, staged through the K / V tiles in 32-dim chunks ----
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> Qa[HD16];
#if !defined(NO_QK_SPLIT)
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> Ql[HD16];
#endif
    [[unroll]] for (uint dc = 0u; dc < uint(HD / QC); dc++) {
        for (uint idx = tid; idx < uint(BR * QC / 4); idx += uint(WG_SIZE)) {
            uint r = idx / uint(QC / 4), d4 = idx % uint(QC / 4);
            vec4 v = vec4(0.0);
            uint row = wgRow0 + r;
            if (row < pc.qCount) {
                uint qi = (pc.qBase + row) * qStride + h * uint(HD) + dc * uint(QC) + d4 * 4u;
                v = vec4(q[qi], q[qi + 1u], q[qi + 2u], q[qi + 3u]) * pc.scale;
            }
            f16vec4 hi = f16vec4(roundToHalfRne(v));
            kTile[r * uint(QS4) + d4] = hi;
            vTile[r * uint(QS4) + d4] = f16vec4(v - vec4(hi));
        }
        barrier();
        [[unroll]] for (uint dd = 0u; dd < uint(QC / 16); dd++) {
            coopMatLoad(Qa[dc * uint(QC / 16) + dd], kTile, (sg * 16u * uint(QS) + dd * 16u) >> 2u, uint(QS4), gl_CooperativeMatrixLayoutRowMajor);
#if !defined(NO_QK_SPLIT)
            coopMatLoad(Ql[dc * uint(QC / 16) + dd], vTile, (sg * 16u * uint(QS) + dd * 16u) >> 2u, uint(QS4), gl_CooperativeMatrixLayoutRowMajor);
#endif
        }
        barrier();
    }

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> Oacc[HD16];
    [[unroll]] for (uint t = 0u; t < uint(HD16); t++) Oacc[t] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    float M = NEG_INF;     // running max of this lane's row (replicated over its LPR lanes)
    float L = 0.0;         // this lane's partial sum of P (reduced over the row at the end)
    uint ssBase = sg * uint(SG_ROWS) * uint(S_STRIDE);
    uint psBase = sg * uint(SG_ROWS) * uint(P_STRIDE);

    if (nTiles > 0u) loadTile(0u, kvEnd, kvStride, hkv, tid);
    for (uint j = 0u; j < nTiles; j++) {
        uint kv0 = j * uint(BC);
        barrier();                       // every subgroup is done with the previous tile
        storeTile(tid);
        barrier();
        if (j + 1u < nTiles) loadTile(kv0 + uint(BC), kvEnd, kvStride, hkv, tid);

        // Subgroup-uniform skip: every row of this subgroup precedes the whole tile (fully masked).
        if (!sgActive || kv0 > sgLastPos) continue;

        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> Sacc[BC / 16];
        [[unroll]] for (uint c = 0u; c < uint(BC / 16); c++) Sacc[c] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        [[unroll]] for (uint d = 0u; d < uint(HD16); d++) {
            [[unroll]] for (uint c = 0u; c < uint(BC / 16); c++) {
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> Kb;
                coopMatLoad(Kb, kTile, (c * 16u * uint(KS) + d * 16u) >> 2u, uint(KS4), gl_CooperativeMatrixLayoutColumnMajor);
                Sacc[c] = coopMatMulAdd(Qa[d], Kb, Sacc[c]);
#if !defined(NO_QK_SPLIT)
                Sacc[c] = coopMatMulAdd(Ql[d], Kb, Sacc[c]);
#endif
            }
        }
        sgBarrier();
        [[unroll]] for (uint c = 0u; c < uint(BC / 16); c++)
            coopMatStore(Sacc[c], sSlab, ssBase + c * 16u, uint(S_STRIDE), gl_CooperativeMatrixLayoutRowMajor);
        sgBarrier();

        float s[CPL];
        float mx = NEG_INF;
        [[unroll]] for (uint k = 0u; k < uint(CPL); k++) {
            uint col = lc * uint(CPL) + k;
            float v = sSlab[ssBase + lr * uint(S_STRIDE) + col];
            bool ok = myRow < pc.qCount && kv0 + col <= myPos;
            s[k] = ok ? v : NEG_INF;
            mx = max(mx, s[k]);
        }
        [[unroll]] for (uint o = 1u; o < uint(LPR); o <<= 1u) mx = max(mx, subgroupShuffleXor(mx, o));

        // Lazy rescale (llama.cpp FL_TAU): only when some row's max rose by more than TAU; P <= 2^14 e^TAU < 65504 either way.
        bool grow = mx > M + TAU;
        if (subgroupAny(grow)) {
            float Mn = grow ? mx : M;
            float alpha = (M > NEG_INF * 0.5) ? exp(M - Mn) : 0.0;
            M = Mn;
            L *= alpha;
            [[unroll]] for (uint t = 0u; t < uint(HD16); t++) {
                sgBarrier();
                coopMatStore(Oacc[t], sSlab, ssBase, uint(S_STRIDE), gl_CooperativeMatrixLayoutRowMajor);
                sgBarrier();
                [[unroll]] for (uint v = 0u; v < 4u; v++) sSlab[ssBase + lr * uint(S_STRIDE) + lc * 4u + v] *= alpha;
                sgBarrier();
                coopMatLoad(Oacc[t], sSlab, ssBase, uint(S_STRIDE), gl_CooperativeMatrixLayoutRowMajor);
            }
        }

        [[unroll]] for (uint k = 0u; k < uint(CPL); k++) {
            float16_t ph = (s[k] > NEG_INF * 0.5 && M > NEG_INF * 0.5) ? float16_t(exp(s[k] - M + P_SHIFT_LN)) : float16_t(0.0);
            L += float(ph);
            pSlab[psBase + lr * uint(P_STRIDE) + lc * uint(CPL) + k] = ph;
        }
        sgBarrier();
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> Pa[BC / 16];
        [[unroll]] for (uint c = 0u; c < uint(BC / 16); c++)
            coopMatLoad(Pa[c], pSlab, psBase + c * 16u, uint(P_STRIDE), gl_CooperativeMatrixLayoutRowMajor);
        [[unroll]] for (uint t = 0u; t < uint(HD16); t++) {
            [[unroll]] for (uint c = 0u; c < uint(BC / 16); c++) {
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> Vb;
                coopMatLoad(Vb, vTile, (c * 16u * uint(KS) + t * 16u) >> 2u, uint(KS4), gl_CooperativeMatrixLayoutRowMajor);
                Oacc[t] = coopMatMulAdd(Pa[c], Vb, Oacc[t]);
            }
        }
    }

    if (!sgActive) return;   // after the loop: no workgroup barrier follows
    [[unroll]] for (uint o = 1u; o < uint(LPR); o <<= 1u) L += subgroupShuffleXor(L, o);
    float inv = L > 0.0 ? 1.0 / L : 0.0;
    [[unroll]] for (uint t = 0u; t < uint(HD16); t++) {
        sgBarrier();
        coopMatStore(Oacc[t], sSlab, ssBase, uint(S_STRIDE), gl_CooperativeMatrixLayoutRowMajor);
        sgBarrier();
        if (myRow < pc.qCount) {
            uint ss = ssBase + lr * uint(S_STRIDE) + lc * 4u;
            vec4 o = vec4(sSlab[ss], sSlab[ss + 1u], sSlab[ss + 2u], sSlab[ss + 3u]) * inv;
            outp[((pc.qBase + myRow) * qStride + h * uint(HD) + t * 16u + lc * 4u) >> 2u] = o;
        }
    }
}
