// nemochonk runtime LoRA / DoRA, stage 2 (#2496): adds the delta into the site's STORED output y (ACT_T, in place), then DoRA's g, then the epilogue.
// It extends olala_lora_a.glsl (whose binaries stay unchanged) with the clamped ReLU^2 epilogue and a per-output DoRA scale.
//   delta[p, m] = sum_r A[slot, m, r] * tmp[p, r]       (F32 accumulate; tmp from olala_lora_b, BF16 or F32 per TMP_F32)
// MODE 0 (dense site):            y[p, m] = epi(G(y[p, m], delta[p, m], g[m])),                         p < rows (tokens)
// MODE 1 (routed-expert rows):    adapted expert: y = epi(G(y, delta, g[slot * outDim + m])); unadapted: y = epi(y) when EPI != 0, untouched otherwise.
//                                 p < rows = T * topk (the up projection's pre-activation rows, or the DoRA down path's unweighted rows).
// MODE 2 (routed-expert down):    y[t, m] += sum_s w[t, s] * delta[t * topk + s, m] over the adapted slots (plain LoRA only; DoRA takes MODE 1 on unweighted rows).
// G: gMode 0 y + delta; 1 g (y + delta) (peft DoRA: g (.) (W0 x + s B A x)); 2 TEST-ONLY mutant y + g delta (g on the delta only).
//    3 TEST-ONLY mutant (MODE 1, routed down): g (y + delta) with the g of the token's FIRST slot's expert on every slot row, i.e. one expert's g applied after the
//    weighted combine instead of each expert's own g before it.
// EPI 0 none, 3 the clamped ReLU^2 relu(16 tanh(x / 16))^2 (dense / shared / routed up). Dispatch: 64 lanes, (ceil(outDim / 64), rows, 1).
#define NC_RELU_CLAMP 1
#include "olala_common.glsl"

#define WG 64u
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint TMP_F32 = 0u;
layout(constant_id = 1) const uint MODE = 0u;
layout(constant_id = 2) const uint EPI = 0u;

layout(set = 0, binding = 0, std430) readonly buffer BufTmp  { uint tmpw[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufA    { uint aw[]; };
layout(set = 0, binding = 2, std430)          buffer BufY    { ACT_T y[]; };
layout(set = 0, binding = 3, std430) readonly buffer BufSel  { uint sel[]; };
layout(set = 0, binding = 4, std430) readonly buffer BufSlot { int slotOf[]; };
layout(set = 0, binding = 5, std430) readonly buffer BufSelW { ACT_T selw[]; };
layout(set = 0, binding = 6, std430) readonly buffer BufG    { uint gHalf[]; };   // F16 pairs, [slots][outDim] (dense: slot 0)

layout(push_constant) uniform PushConstants {
    uint outDim;
    uint rank;
    uint rows;
    uint topk;
    uint numExperts;
    uint fmt;      // factor storage: 0 F16, 1 BF16, 2 F32
    uint gMode;
} pc;

float loadA(uint e) {
    if (pc.fmt == 2u) return uintBitsToFloat(aw[e]);
    uint w = aw[e >> 1u];
    if (pc.fmt == 0u) { vec2 h = unpackHalf2x16(w); return (e & 1u) == 0u ? h.x : h.y; }
    return (e & 1u) == 0u ? bf16Lo(w) : bf16Hi(w);
}

float tmpAt(uint p, uint r) {
    if (TMP_F32 == 1u) return uintBitsToFloat(tmpw[p * pc.rank + r]);
    uint w = tmpw[p * ((pc.rank + 1u) >> 1u) + (r >> 1u)];
    return (r & 1u) == 0u ? bf16Lo(w) : bf16Hi(w);
}

float delta(int slot, uint m, uint p) {
    uint aBase = (uint(slot) * pc.outDim + m) * pc.rank;
    float acc = 0.0;
    for (uint r = 0u; r < pc.rank; ++r) acc = fma(loadA(aBase + r), tmpAt(p, r), acc);
    return acc;
}

float gAt(uint i) { vec2 h = unpackHalf2x16(gHalf[i >> 1u]); return (i & 1u) == 0u ? h.x : h.y; }

float combine(float base, float d, uint gi) {
    if (pc.gMode == 0u) return base + d;
    float g = gAt(gi);
    return pc.gMode == 2u ? base + g * d : g * (base + d);
}

float epi(float v) { return EPI == 3u ? ncReluClampSq(v) : v; }

int slotOfRow(uint p) {
    uint e = sel[p];
    return e < pc.numExperts ? slotOf[e] : -1;
}

void main() {
    uint m = gl_WorkGroupID.x * WG + gl_LocalInvocationID.x;
    uint p = gl_WorkGroupID.y;
    if (m >= pc.outDim || p >= pc.rows) return;
    uint yi = p * pc.outDim + m;
    if (MODE == 0u) {
        y[yi] = fToAct(epi(combine(actToF(y[yi]), delta(0, m, p), m)));
    } else if (MODE == 1u) {
        int slot = slotOfRow(p);
        if (slot < 0 && EPI == 0u) return;
        float v = actToF(y[yi]);
        if (slot >= 0) {
            uint gi = uint(slot) * pc.outDim + m;
            if (pc.gMode == 3u) { int s0 = slotOfRow((p / pc.topk) * pc.topk); gi = uint(s0 >= 0 ? s0 : slot) * pc.outDim + m; }
            v = combine(v, delta(slot, m, p), gi);
        }
        y[yi] = fToAct(epi(v));
    } else {
        float total = 0.0;
        bool any = false;
        for (uint s = 0u; s < pc.topk; ++s) {
            uint q = p * pc.topk + s;
            int slot = slotOfRow(q);
            if (slot < 0) continue;
            any = true;
            total = fma(actToF(selw[q]), delta(slot, m, q), total);
        }
        if (any) y[yi] = fToAct(actToF(y[yi]) + total);
    }
}
