// Olala MoE router + top-k + renormalisation, fully on the GPU (#1983, #2000). One 256-thread workgroup per token:
//   logits = x Wr^T (F32 router, read in place), s = sigmoid(logits), top-k of s + expert_bias (ties -> lower index),
//   w = s[sel] / (sum s[sel] + 1e-20) * scale.
// The 256 router scores live in shared memory only (no F32 activation storage); the outputs are the integer expert ids and the routing
// weights in the activation type (BF16).
// #2000: the router row scan was latency-bound (decode: one workgroup, 430 us for 1.5 MB = 3.6 GB/s, 51% of a decode step). The F32 router is now read
// in place as vec4 (H % 4 == 0, checked by the loader) and each subgroup keeps four expert rows in flight at once. The scores still never leave
// shared memory (no score tensor is stored).
#include "olala_common.glsl"

// NC_ROUTE_WIDE (nemochonk decode, #2517): a 1024-thread workgroup instead of 256. The router is ONE workgroup per token, so at decode its row scan is
// bounded by the loads one workgroup keeps in flight (186 us for the 6.3 MB F32 router = 34 GB/s on Strix Halo); 4x the waves, same per-expert
// accumulation order (lane-strided vec4 + subgroupAdd), so the scores are bit-identical.
#ifdef NC_ROUTE_WIDE
// RW_MUT (TEST-ONLY mutant, #2517): 1 drops the fourth load step of every four-step batch of the row scan, 2 takes the HIGHEST index on a score tie. 0 in production.
layout(constant_id = 2) const uint RW_MUT = 0u;
#define RWG 1024u
#else
#define RWG 256u
#endif
layout(local_size_x = RWG, local_size_y = 1, local_size_z = 1) in;

#ifdef ROUTE_FROM_LOGITS
// Split router (nemochonk decode, #2517): the router logits [T, E] were computed by a multi-workgroup GEMV (nemochonk_gemv_f32w) and stored in the ACTIVATION type
// (F16 / BF16), or as F32 under ROUTE_LOGITS_F32. This kernel only applies the sigmoid, the selection bias and the top-k. Binding 1 is unused (the host binds a dummy).
// RW_MUT 1 (TEST-ONLY): each expert reads its neighbour's logit (e ^ 1).
#ifdef ROUTE_LOGITS_F32
// nemochonk_moe_route_sel32 (#2517): the logits are stored as F32 (written by nemochonk_route_logits, or by the GEMV's F32 output). A stored F32 partial: PRECISION
// rule 1 exception, James's sign-off on #2517 (2026-12-31), this one store only.
layout(set = 0, binding = 0, std430) readonly  buffer BufRl   { float rlog[]; };    // [T, E]
#define RLOG(i) rlog[(i)]
#else
layout(set = 0, binding = 0, std430) readonly  buffer BufRl   { ACT_T rlog[]; };    // [T, E]
#define RLOG(i) actToF(rlog[(i)])
#endif
#else
#ifdef RT_Q8G64
// Neutrino-2 router (#2509): the server q8_g64 blob read in place, [E, H] uint8 codes (w = (q - 128) * scale) then one f16 scale per 64 codes. H % 64 == 0.
layout(set = 0, binding = 0, std430) readonly  buffer BufRw   { uint rwq[]; };
#else
layout(set = 0, binding = 0, std430) readonly  buffer BufRw   { vec4 rw4[]; };     // [E, H] F32 (read as vec4)
#endif
layout(set = 0, binding = 1, std430) readonly  buffer BufX    { ACT_T xin[]; };     // [T, H]
#endif
layout(set = 0, binding = 2, std430) readonly  buffer BufBias { float ebias[]; };   // [E]
layout(set = 0, binding = 3, std430) writeonly buffer BufSel  { uint sel[]; };      // [T, topk]
layout(set = 0, binding = 4, std430) writeonly buffer BufSelW { ACT_T selw[]; };    // [T, topk]
#ifdef ROUTE_DELTA
// Runtime LoRA (#2143): the adapter's router-logit delta [T, E] (inkling2_lora_{b,a}), added to the F32 logits before the sigmoid, the selection bias and the top-k.
layout(set = 0, binding = 5, std430) readonly  buffer BufRouteDelta { ACT_T rdelta[]; };
#ifdef ROUTE_G
// Layer-site DoRA on the Inkling 2 router (#2516): logit = g[e] (W x + delta), g F16 per expert in the layer's g slab (binding 6, element offset pc.gOff).
layout(set = 0, binding = 6, std430) readonly  buffer BufRouteG { uint rgw[]; };
#define RTADD(a, i) routeAddG((a), t, (i))
#else
#define RTADD(a, i) ((a) + actToF(rdelta[t * pc.E + (i)]))
#endif
#else
#define RTADD(a, i) (a)
#endif

#ifdef LORA_DELTA
// Runtime LoRA on the router (#2166): the delta joins the F32 logit BEFORE the sigmoid, the selection bias and the top-k, in registers (the logit is never stored).
//   logit[e] += sum_r A[e, r] * tmp[t, r]     (tmp = B x from olala_lora_b, BF16 or F32 per TMP_F32; alpha / rank folded into B; A F16 / BF16 / F32 per fmt)
// late = 1 is a TEST-ONLY mutant (proves the tests can fail): the selection uses the base scores and only the routing weights see the delta.
layout(constant_id = 0) const uint TMP_F32 = 0u;
layout(set = 0, binding = 5, std430) readonly  buffer BufTmp  { uint tmpw[]; };
layout(set = 0, binding = 6, std430) readonly  buffer BufA    { uint aw[]; };
#ifdef NC_DORA
// nemochonk DoRA on the router (#2496): logit = g[e] (W x + delta) with g F16 per expert (binding 7); gMode 0 none, 1 DoRA, 2 TEST-ONLY mutant W x + g delta.
layout(set = 0, binding = 7, std430) readonly  buffer BufG    { uint gHalf[]; };
#endif
layout(push_constant) uniform PushConstants {
    uint H;
    uint E;       // <= 1024
    uint topk;    // <= 16
    float scale;
    uint rank;
    uint fmt;     // factor storage: 0 F16, 1 BF16, 2 F32
    uint late;
#ifdef NC_DORA
    uint gMode;
#endif
} pc;
float loraA(uint e) {
    if (pc.fmt == 2u) return uintBitsToFloat(aw[e]);
    uint w = aw[e >> 1u];
    if (pc.fmt == 0u) { vec2 h = unpackHalf2x16(w); return (e & 1u) == 0u ? h.x : h.y; }
    return (e & 1u) == 0u ? bf16Lo(w) : bf16Hi(w);
}
float loraTmp(uint t, uint r) {
    if (TMP_F32 == 1u) return uintBitsToFloat(tmpw[t * pc.rank + r]);
    uint w = tmpw[t * ((pc.rank + 1u) >> 1u) + (r >> 1u)];
    return (r & 1u) == 0u ? bf16Lo(w) : bf16Hi(w);
}
float loraDelta(uint t, uint e) {
    float acc = 0.0;
    for (uint r = 0u; r < pc.rank; ++r) acc = fma(loraA(e * pc.rank + r), loraTmp(t, r), acc);
    return acc;
}
#else
layout(push_constant) uniform PushConstants {
    uint H;
    uint E;       // <= 1024
    uint topk;    // <= 16
    float scale;
#ifdef ROUTE_G
    uint gMode;   // 0 no DoRA, 1 g (W x + delta), 2 TEST-ONLY mutant: the next expert's g
    uint gOff;    // element (half) offset of the router's g
#endif
} pc;
#ifdef ROUTE_G
float routeAddG(float a, uint t, uint i) {
    float v = a + actToF(rdelta[t * pc.E + i]);
    if (pc.gMode != 0u) {
        uint ge = pc.gOff + (pc.gMode == 2u ? (i + 1u) % pc.E : i);
        vec2 h = unpackHalf2x16(rgw[ge >> 1u]);
        v *= ((ge & 1u) == 0u) ? h.x : h.y;
    }
    return v;
}
#endif
#endif

#ifdef RT_Q8G64
vec4 rwVec(uint e, uint k) {   // router row e, elements 4k .. 4k+3
    uint idx = e * pc.H + 4u * k;
    uint q = rwq[idx >> 2u];
    uint sidx = idx >> 6u;
    float sc = unpackHalf2x16(rwq[((pc.E * pc.H) >> 2u) + (sidx >> 1u)] >> (16u * (sidx & 1u))).x;
    return vec4(float(int(q & 0xFFu) - 128), float(int((q >> 8u) & 0xFFu) - 128), float(int((q >> 16u) & 0xFFu) - 128), float(int(q >> 24u) - 128)) * sc;
}
#define RWV(r, e, k) rwVec((e), (k))
#else
#define RWV(r, e, k) rw4[(r) + (k)]
#endif

#ifdef NC_SUM_FLOOR
// FLOOR_MUT (TEST-ONLY mutant, #2493): 1 divides by the raw sum (the floor removed). 0 in production.
layout(constant_id = 1) const uint FLOOR_MUT = 0u;
#endif

shared vec4  sx4[1024];           // the token row (H <= 4096, H % 4 == 0)
shared float sig[1024];           // sigmoid scores
shared float scored[1024];        // sig + bias, selected entries set to -inf
shared float redv[32];
shared uint  redi[32];
shared uint  chosen[16];

// Total selection (#2543): a round whose remaining scores are all NaN finds no entry equal to the maximum and gi stays 0xFFFFFFFF. Instead of
// writing that id (an out-of-bounds shared write here and an out-of-bounds expert-bank read in the MoE kernels), take the lowest expert not
// chosen yet and make its weight NaN, so the NaN reaches the logits and the host's non-finite refusal fires. Called by the one invocation that
// writes chosen[r]; never taken for finite scores, whose selection is unchanged.
uint routeTotal(uint gi, uint r) {
    if (gi < pc.E) return gi;
    uint pick = 0u;
    for (uint q = 0u; q < pc.E; ++q) {
        bool used = false;
        for (uint c = 0u; c < r; ++c) if (chosen[c] == q) used = true;
        if (!used) { pick = q; break; }
    }
    sig[pick] = uintBitsToFloat(0x7FC00000u);
    return pick;
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint t = gl_WorkGroupID.x;
#ifdef ROUTE_FROM_LOGITS
    uint sgSize = gl_SubgroupSize, nsg = gl_NumSubgroups, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    for (uint e = tid; e < pc.E; e += RWG) {
        float s = sigmoidF(RLOG(t * pc.E + (RW_MUT == 1u ? (e ^ 1u) : e)));
        sig[e] = s;
        scored[e] = s + ebias[e];
    }
    barrier();
#else
    uint H4 = pc.H >> 2;
    for (uint k = tid; k < H4; k += RWG) {
        uint b = t * pc.H + 4u * k;
        sx4[k] = vec4(actToF(xin[b]), actToF(xin[b + 1u]), actToF(xin[b + 2u]), actToF(xin[b + 3u]));
    }
    barrier();

    // Scores: each subgroup scores four experts at a time (four independent row streams in flight), coalesced vec4 over k.
    uint sgSize = gl_SubgroupSize, nsg = gl_NumSubgroups, sg = gl_SubgroupID, lane = gl_SubgroupInvocationID;
    for (uint e0 = sg * 4u; e0 < pc.E; e0 += nsg * 4u) {
        uint x0 = min(e0, pc.E - 1u), x1 = min(e0 + 1u, pc.E - 1u), x2 = min(e0 + 2u, pc.E - 1u), x3 = min(e0 + 3u, pc.E - 1u);
        uint r0 = x0 * H4, r1 = x1 * H4, r2 = x2 * H4, r3 = x3 * H4;
        float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
#ifdef NC_ROUTE_WIDE
        // #2517: four k-steps' loads are issued before their FMAs (16 independent vec4 loads in flight per lane instead of 4), so the row scan is no longer a chain of
        // load-latency waits. Each accumulator still sees the same k sequence (lane, lane + sgSize, ...), so the scores are bit-identical to the scalar loop.
        for (uint kb = lane; kb < H4; kb += sgSize * 4u) {
            vec4 v0[4], v1[4], v2[4], v3[4];
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                uint k = kb + j * sgSize;
                if (k < H4) { v0[j] = RWV(r0, x0, k); v1[j] = RWV(r1, x1, k); v2[j] = RWV(r2, x2, k); v3[j] = RWV(r3, x3, k); }
            }
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                uint k = kb + j * sgSize;
                if (k < H4 && !(RW_MUT == 1u && j == 3u)) {
                    vec4 x = sx4[k];
                    vec4 w0 = v0[j], w1 = v1[j], w2 = v2[j], w3 = v3[j];
                    a0 = fma(w0.x, x.x, a0); a0 = fma(w0.y, x.y, a0); a0 = fma(w0.z, x.z, a0); a0 = fma(w0.w, x.w, a0);
                    a1 = fma(w1.x, x.x, a1); a1 = fma(w1.y, x.y, a1); a1 = fma(w1.z, x.z, a1); a1 = fma(w1.w, x.w, a1);
                    a2 = fma(w2.x, x.x, a2); a2 = fma(w2.y, x.y, a2); a2 = fma(w2.z, x.z, a2); a2 = fma(w2.w, x.w, a2);
                    a3 = fma(w3.x, x.x, a3); a3 = fma(w3.y, x.y, a3); a3 = fma(w3.z, x.z, a3); a3 = fma(w3.w, x.w, a3);
                }
            }
        }
#else
        for (uint k = lane; k < H4; k += sgSize) {
            vec4 x = sx4[k];
            vec4 w0 = RWV(r0, x0, k), w1 = RWV(r1, x1, k), w2 = RWV(r2, x2, k), w3 = RWV(r3, x3, k);
            a0 = fma(w0.x, x.x, a0); a0 = fma(w0.y, x.y, a0); a0 = fma(w0.z, x.z, a0); a0 = fma(w0.w, x.w, a0);
            a1 = fma(w1.x, x.x, a1); a1 = fma(w1.y, x.y, a1); a1 = fma(w1.z, x.z, a1); a1 = fma(w1.w, x.w, a1);
            a2 = fma(w2.x, x.x, a2); a2 = fma(w2.y, x.y, a2); a2 = fma(w2.z, x.z, a2); a2 = fma(w2.w, x.w, a2);
            a3 = fma(w3.x, x.x, a3); a3 = fma(w3.y, x.y, a3); a3 = fma(w3.z, x.z, a3); a3 = fma(w3.w, x.w, a3);
        }
#endif
        a0 = subgroupAdd(a0); a1 = subgroupAdd(a1); a2 = subgroupAdd(a2); a3 = subgroupAdd(a3);
#ifdef LORA_DELTA
        if (subgroupElect()) {
            float a[4] = float[4](a0, a1, a2, a3);
            for (uint j = 0u; j < 4u; ++j) {
                uint e = e0 + j;
                if (e >= pc.E) break;
#ifdef NC_DORA
                float ld = loraDelta(t, e);
                float ad = a[j] + ld;
                if (pc.gMode != 0u) {
                    vec2 gh = unpackHalf2x16(gHalf[e >> 1u]);
                    float g = (e & 1u) == 0u ? gh.x : gh.y;
                    ad = pc.gMode == 2u ? a[j] + g * ld : g * ad;
                }
#else
                float ad = a[j] + loraDelta(t, e);
#endif
                float sa = sigmoidF(ad);
                sig[e] = sa;
                scored[e] = (pc.late != 0u ? sigmoidF(a[j]) : sa) + ebias[e];
            }
        }
#else
        if (subgroupElect()) {
            float s0 = sigmoidF(RTADD(a0, e0)); sig[e0] = s0; scored[e0] = s0 + ebias[e0];
            if (e0 + 1u < pc.E) { float s1 = sigmoidF(RTADD(a1, e0 + 1u)); sig[e0 + 1u] = s1; scored[e0 + 1u] = s1 + ebias[e0 + 1u]; }
            if (e0 + 2u < pc.E) { float s2 = sigmoidF(RTADD(a2, e0 + 2u)); sig[e0 + 2u] = s2; scored[e0 + 2u] = s2 + ebias[e0 + 2u]; }
            if (e0 + 3u < pc.E) { float s3 = sigmoidF(RTADD(a3, e0 + 3u)); sig[e0 + 3u] = s3; scored[e0 + 3u] = s3 + ebias[e0 + 3u]; }
        }
#endif
    }
    barrier();
#endif   // ROUTE_FROM_LOGITS

#ifdef NC_ROUTE_WIDE
    // NC_ROUTE_WIDE (#2517): the arg-max rounds run in ONE subgroup, so a round is two subgroup reductions and no workgroup barrier (the 10 rounds were ~30 barriers of a
    // 1024-thread workgroup, most of the router's remaining ~90 us). Same selection: highest score, lowest index on a tie.
    if (sg == 0u) {
        for (uint r = 0u; r < pc.topk; ++r) {
            float best = -3.4e38;
            for (uint e = lane; e < pc.E; e += sgSize) best = max(best, scored[e]);
            float gm = subgroupMax(best);
            uint cand = 0xFFFFFFFFu;
            for (uint e = lane; e < pc.E; e += sgSize) if (scored[e] == gm) { cand = RW_MUT == 2u ? ((cand == 0xFFFFFFFFu) ? e : max(cand, e)) : min(cand, e); }
            uint gi = RW_MUT == 2u ? subgroupMax(cand == 0xFFFFFFFFu ? 0u : cand) : subgroupMin(cand);
            if (subgroupElect()) { gi = routeTotal(gi, r); chosen[r] = gi; scored[gi] = -3.4e38; }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
        }
    }
    barrier();
#else
    // Top-k by repeated arg-max (lowest index wins a tie, like the CPU's insertion order).
    for (uint r = 0u; r < pc.topk; ++r) {
        float best = -3.4e38;
        for (uint e = tid; e < pc.E; e += RWG) best = max(best, scored[e]);
        best = subgroupMax(best);
        if (subgroupElect()) redv[sg] = best;
        barrier();
        float gm = redv[0];
        for (uint i = 1u; i < nsg; ++i) gm = max(gm, redv[i]);
        uint cand = 0xFFFFFFFFu;
        for (uint e = tid; e < pc.E; e += RWG) if (scored[e] == gm) { cand = min(cand, e); }
        cand = subgroupMin(cand);
        if (subgroupElect()) redi[sg] = cand;
        barrier();
        uint gi = redi[0];
        for (uint i = 1u; i < nsg; ++i) gi = min(gi, redi[i]);
        if (tid == 0u) { gi = routeTotal(gi, r); chosen[r] = gi; scored[gi] = -3.4e38; }
        barrier();
    }
#endif
    if (tid == 0u) {
        float sum = 0.0;
        for (uint i = 0u; i < pc.topk; ++i) sum += sig[chosen[i]];
        for (uint i = 0u; i < pc.topk; ++i) {
            sel[t * pc.topk + i] = chosen[i];
#ifdef NC_SUM_FLOOR
            // nemochonk (#2493): llama.cpp clamps the selected-weight sum to the smallest normal F16 before dividing (NemoChonkConfig.WeightSumFloor).
            selw[t * pc.topk + i] = fToAct(sig[chosen[i]] / (FLOOR_MUT == 1u ? sum : max(sum, 6.103515625e-5)) * pc.scale);
#else
            selw[t * pc.topk + i] = fToAct(sig[chosen[i]] / (sum + 1e-20) * pc.scale);
#endif
        }
    }
}
