// Neutrino-2 routed-expert down projection with the routing-weighted sum over the topk slots (#2509; the trellis counterpart of inkling2_moe_down):
//   out[t, m] = sum_s w[t, s] * (Wdown[e_s, m, :] . hr[t * topk + s]),   hr = the SITU output of every (token, slot) rotated by the layer's r51 `dn` space.
// Read in place (trellis, 2 blocks of 576 per row, alpha per row). One 64-lane workgroup per (row, token).
#include "n2_common.glsl"
#define N2_USE_TRELLIS 1
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
#ifdef LORA_DELTA
layout(constant_id = 1) const uint LORA_MUT = 0u;   // test-only: 0 real; 2 = the delta joins AFTER the routing weight
layout(constant_id = 2) const uint DORA = 0u;       // layer-site DoRA (#2516): (base + delta) is multiplied by g of binding 9 before the routing weight
#endif
layout(set = 0, binding = 0, std430) readonly  buffer BufR   { uint reg[]; };
#ifdef ACT_F32
layout(set = 0, binding = 1, std430) readonly  buffer BufX   { vec4 xin4[]; };
vec4 xLoad4(uint i) { return xin4[i >> 2u]; }
#else
layout(set = 0, binding = 1, std430) readonly  buffer BufX   { uvec2 xin2[]; };
vec4 xLoad4(uint i) { uvec2 u = xin2[i >> 2u]; return vec4(actWordLo(u.x), actWordHi(u.x), actWordLo(u.y), actWordHi(u.y)); }
#endif
layout(set = 0, binding = 2, std430) writeonly buffer BufY   { ACT_T yout[]; };
layout(set = 0, binding = 3, std430) readonly  buffer BufSel { uint sel[]; };
layout(set = 0, binding = 4, std430) readonly  buffer BufSelW { ACT_T selw[]; };
layout(set = 0, binding = 5, std430) readonly  buffer BufEt  { uvec2 etab[]; };
layout(set = 0, binding = 6, std430) readonly  buffer BufLut { uint lut[]; };
layout(set = 0, binding = 7, std430) readonly  buffer BufTab { uint tab[]; };
#ifdef LORA_DELTA
layout(set = 0, binding = 8, std430) readonly  buffer BufLoraDelta { ACT_T ldelta[]; };   // [T * topk, N]
layout(set = 0, binding = 9, std430) readonly  buffer BufDoraG { uint gw[]; };            // [T * topk, N] F16 (bound to a dummy unless DORA)
float doraG(uint i) { vec2 h = unpackHalf2x16(gw[i >> 1u]); return ((i & 1u) == 0u) ? h.x : h.y; }
#endif
layout(push_constant) uniform PushConstants {
    uint N;
    uint K;
    uint topk;
    float cbNorm;
} pc;
#include "n2_trellis_row.glsl"

void main() {
    uint m = gl_WorkGroupID.x, t = gl_WorkGroupID.y;
    if (m >= pc.N) return;
    uint lane = gl_LocalInvocationID.x;
    float total = 0.0;
    for (uint s = 0u; s < pc.topk; ++s) {
        uint p = t * pc.topk + s;
        uint e = sel[p];
        float d = n2TrellisRowDot(e, m, pc.N, pc.K, p * pc.K, lane, pc.cbNorm);
#ifdef LORA_DELTA
        if (LORA_MUT == 0u) d += actToF(ldelta[p * pc.N + m]);   // before the routing weight
        if (DORA == 1u) d *= doraG(p * pc.N + m);
#endif
        total = fma(actToF(selw[p]), d, total);
#ifdef LORA_DELTA
        if (LORA_MUT == 2u) total += actToF(ldelta[p * pc.N + m]);
#endif
    }
    if (lane == 0u) yout[t * pc.N + m] = fToAct(total);
}
