// Olala runtime LoRA, stage 2 (#2166): adds the delta into the site's STORED output y (ACT_T, in place; one extra rounding of y, like its own store).
//   delta[p, m] = sum_r A[slot, m, r] * tmp[p, r]       (F32 accumulate; tmp from olala_lora_b, BF16 or F32 per TMP_F32)
// MODE 0 (dense site):            y[p, m] = epi(y[p, m] + delta[p, m]),  p < rows (tokens)
// MODE 1 (routed-expert up rows): y[p, m] = epi(y[p, m] + delta[p, m]) for an adapted expert; for an unadapted one y = epi(y) when EPI = 1 (the base up ran WITHOUT its
//                                 ReLU^2 because the delta has to join before it, so every row is finished here), untouched when EPI = 0. p < rows = T * topk.
// MODE 2 (routed-expert down):    y[t, m] += sum_s w[t, s] * delta[t * topk + s, m] over the adapted slots (the routing weight scales the delta exactly as it scales the
//                                 expert output); rows = tokens. A token none of whose experts is adapted is untouched.
// EPI 0 none, 1 ReLU^2 (the shared and routed up projections). Dispatch: 64 lanes, groupCount (ceil(outDim / 64), rows, 1). Any rank (a plain loop over r).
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

layout(push_constant) uniform PushConstants {
    uint outDim;
    uint rank;
    uint rows;
    uint topk;
    uint numExperts;
    uint fmt;      // factor storage: 0 F16, 1 BF16, 2 F32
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
        float v = actToF(y[yi]) + delta(0, m, p);
        if (EPI == 1u) { float rl = max(v, 0.0); v = rl * rl; }
        y[yi] = fToAct(v);
    } else if (MODE == 1u) {
        int slot = slotOfRow(p);
        if (slot < 0 && EPI == 0u) return;
        float v = actToF(y[yi]);
        if (slot >= 0) v += delta(slot, m, p);
        if (EPI == 1u) { float rl = max(v, 0.0); v = rl * rl; }
        y[yi] = fToAct(v);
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
