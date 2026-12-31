// nemochonk split router, scan half (#2517): the router logits [T, E] as F32, one 64-lane workgroup per four expert rows per token, so the 6.3 MB F32 router is
// scanned by E / 4 workgroups instead of the ONE 1024-thread workgroup of nemochonk_moe_route. nemochonk_moe_route_sel32 then applies the sigmoid, the selection
// bias and the top-k.
//
// The per-expert accumulation is the one of olala_moe_route.glsl (NC_ROUTE_WIDE), ON PURPOSE: one subgroup per expert quad, lane-strided vec4 steps
// (k = lane, lane + sgSize, ...), four FMAs per step in x, y, z, w order, then subgroupAdd. Stored as F32, the logits are the same bits the one-dispatch router keeps
// in shared memory, so the split changes no selection and no routing weight. Do NOT reorder this loop without re-running the bit-identity tests
// (NemoChonkVulkanDecodePathTests.SplitRouterF32_*).
//
// The [T, E] F32 logits are a stored F32 partial: PRECISION rule 1 exception, James's sign-off on #2517 (2026-12-31), this one store only. F16 logits moved the
// model's KL (docs/COMPARISONS.md 2.12.4).
// Dispatch: x = ceil(E / 4), y = T. The host only takes this path on a wave64 device (one subgroup per workgroup, so one expert quad per workgroup).
#include "olala_common.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

// LG_MUT (TEST-ONLY mutants, #2517): 1 drops the .w term of every vec4 step, 2 writes each quad's logits in reversed expert order, 3 runs the four FMAs of a step in
// w, z, y, x order (same terms, another rounding: only a bit-identity test can see it). 0 in production.
layout(constant_id = 0) const uint LG_MUT = 0u;

layout(set = 0, binding = 0, std430) readonly  buffer BufRw  { vec4 rw4[]; };     // [E, H] F32 (read as vec4; H % 4 == 0)
layout(set = 0, binding = 1, std430) readonly  buffer BufX   { ACT_T xin[]; };    // [T, H]
layout(set = 0, binding = 2, std430) writeonly buffer BufLog { float rlog[]; };   // [T, E] F32

layout(push_constant) uniform PushConstants {
    uint H;
    uint E;
} pc;

vec4 xVec(uint t, uint k) {
    uint b = t * pc.H + 4u * k;
    return vec4(actToF(xin[b]), actToF(xin[b + 1u]), actToF(xin[b + 2u]), actToF(xin[b + 3u]));
}

void main() {
    uint t = gl_WorkGroupID.y;
    uint sgSize = gl_SubgroupSize, lane = gl_SubgroupInvocationID;
    uint e0 = (gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID) * 4u;
    bool live = e0 < pc.E;
    uint H4 = pc.H >> 2;
    uint x0 = min(e0, pc.E - 1u), x1 = min(e0 + 1u, pc.E - 1u), x2 = min(e0 + 2u, pc.E - 1u), x3 = min(e0 + 3u, pc.E - 1u);
    uint r0 = x0 * H4, r1 = x1 * H4, r2 = x2 * H4, r3 = x3 * H4;
    float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    if (live) {
        for (uint kb = lane; kb < H4; kb += sgSize * 4u) {
            vec4 v0[4], v1[4], v2[4], v3[4], xs[4];
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                uint k = kb + j * sgSize;
                if (k < H4) { v0[j] = rw4[r0 + k]; v1[j] = rw4[r1 + k]; v2[j] = rw4[r2 + k]; v3[j] = rw4[r3 + k]; xs[j] = xVec(t, k); }
            }
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                uint k = kb + j * sgSize;
                if (k < H4) {
                    vec4 x = xs[j];
                    vec4 w0 = v0[j], w1 = v1[j], w2 = v2[j], w3 = v3[j];
                    if (LG_MUT == 1u) x.w = 0.0;
                    if (LG_MUT == 3u) { x = x.wzyx; w0 = w0.wzyx; w1 = w1.wzyx; w2 = w2.wzyx; w3 = w3.wzyx; }
                    a0 = fma(w0.x, x.x, a0); a0 = fma(w0.y, x.y, a0); a0 = fma(w0.z, x.z, a0); a0 = fma(w0.w, x.w, a0);
                    a1 = fma(w1.x, x.x, a1); a1 = fma(w1.y, x.y, a1); a1 = fma(w1.z, x.z, a1); a1 = fma(w1.w, x.w, a1);
                    a2 = fma(w2.x, x.x, a2); a2 = fma(w2.y, x.y, a2); a2 = fma(w2.z, x.z, a2); a2 = fma(w2.w, x.w, a2);
                    a3 = fma(w3.x, x.x, a3); a3 = fma(w3.y, x.y, a3); a3 = fma(w3.z, x.z, a3); a3 = fma(w3.w, x.w, a3);
                }
            }
        }
    }
    a0 = subgroupAdd(a0); a1 = subgroupAdd(a1); a2 = subgroupAdd(a2); a3 = subgroupAdd(a3);
    if (live && subgroupElect()) {
        uint o = t * pc.E;
        if (LG_MUT == 2u) { float s = a0; a0 = a3; a3 = s; s = a1; a1 = a2; a2 = s; }
        rlog[o + e0] = a0;
        if (e0 + 1u < pc.E) rlog[o + e0 + 1u] = a1;
        if (e0 + 2u < pc.E) rlog[o + e0 + 2u] = a2;
        if (e0 + 3u < pc.E) rlog[o + e0 + 3u] = a3;
    }
}
