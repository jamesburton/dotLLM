// Neutrino-2 routed-expert gate/up projection + SITU (#2509; the trellis counterpart of inkling2_moe_gate_up). For every (token, slot) pair p = t * topk + s with expert e = sel[p]:
//   g = Wgu[e, j, :] . xr[t],  u = Wgu[e, ff + j, :] . xr[t]      (xr = the token's MoE input rotated by the layer's r51 `gu` space; merged bank, gate rows first)
//   h[p, j] = beta tanh(g / beta) * sigmoid(g) * lb tanh(u / lb)  (SITU)
// W = alpha[row] * codeword(state) * 32 / rms(lut): read in place (trellis blocks of 576 weights, 4 per row), no per-expert scale. One 64-lane workgroup per (row j, pair).
#include "n2_common.glsl"
#define N2_USE_TRELLIS 1
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
#ifdef LORA_DELTA
layout(constant_id = 1) const uint LORA_MUT = 0u;   // test-only placement mutant (0 = the real kernel)
layout(constant_id = 2) const uint DORA = 0u;       // layer-site DoRA (#2516): gate / up are multiplied by g of binding 8 after the delta joins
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
layout(set = 0, binding = 4, std430) readonly  buffer BufEt  { uvec2 etab[]; };
layout(set = 0, binding = 5, std430) readonly  buffer BufLut { uint lut[]; };
layout(set = 0, binding = 6, std430) readonly  buffer BufTab { uint tab[]; };
#ifdef LORA_DELTA
layout(set = 0, binding = 7, std430) readonly  buffer BufLoraDelta { ACT_T ldelta[]; };   // [T * topk, 2 * ff], gate columns first
layout(set = 0, binding = 8, std430) readonly  buffer BufDoraG { uint gw[]; };            // [T * topk, 2 * ff] F16 (bound to a dummy unless DORA)
float doraG(uint i) { vec2 h = unpackHalf2x16(gw[i >> 1u]); return ((i & 1u) == 0u) ? h.x : h.y; }
#endif
layout(push_constant) uniform PushConstants {
    uint ff;
    uint K;
    uint topk;
    float beta;
    float lb;
    float cbNorm;
} pc;
#include "n2_trellis_row.glsl"

void main() {
    uint j = gl_WorkGroupID.x, p = gl_WorkGroupID.y;
    if (j >= pc.ff) return;
    uint lane = gl_LocalInvocationID.x;
    uint e = sel[p];
    uint xBase = (p / pc.topk) * pc.K;
    float gate = n2TrellisRowDot(e, j, 2u * pc.ff, pc.K, xBase, lane, pc.cbNorm);
    float up = n2TrellisRowDot(e, pc.ff + j, 2u * pc.ff, pc.K, xBase, lane, pc.cbNorm);
    if (lane == 0u) {
#ifdef LORA_DELTA
        // The delta joins the base matmul result (alpha is already inside it) before SITU, exactly where the merged weight W + dW would act.
        // LORA_MUT 1 is a TEST-ONLY placement mutant: the delta is doubled (the parity test must see it).
        float g0 = actToF(ldelta[p * 2u * pc.ff + j]), u0 = actToF(ldelta[p * 2u * pc.ff + pc.ff + j]);
        if (LORA_MUT == 1u) { g0 *= 2.0; u0 *= 2.0; }
        gate += g0; up += u0;
        if (DORA == 1u) { gate *= doraG(p * 2u * pc.ff + j); up *= doraG(p * 2u * pc.ff + pc.ff + j); }
#endif
        float act = tanhF(gate * (1.0 / pc.beta)) * pc.beta;
        act *= sigmoidF(gate);
        if (pc.lb > 0.0) up = tanhF(up * (1.0 / pc.lb)) * pc.lb;
        yout[p * pc.ff + j] = fToAct(act * up);
    }
}
