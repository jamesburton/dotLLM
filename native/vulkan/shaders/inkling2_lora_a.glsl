// Inkling 2 runtime LoRA, stage 2 (#2143): y[row, yOff + m] (+)= sum_r A[unit, m, r] * tmp[row, r]   (F32 accumulate, one rounding to the activation type on store).
//
// Rank-unbounded (a plain loop over r). Factor slab, unit table and the dense / indexed addressing are those of inkling2_lora_b.
//   mode 0: dense, accumulate into y (read, add, round).      mode 1: dense, write (the router delta buffer).
//   mode 2: indexed by the routed expert, write; an expert the adapter does not target writes zero.
//   mode 3: write zeros (the half of a fused row whose projection the adapter does not adapt).
// y rows are `yStride` apart and the m-th output lands at column yOff + m (the gate / up halves of the fused expert delta share one buffer).
#include "inkling2_common.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

#ifdef TMP_BF16
layout(set = 0, binding = 0, std430) readonly  buffer BufTmp   { uint16_t tmp[]; };
#define TMPLD(i) bf16ToF(tmp[i])
#else
layout(set = 0, binding = 0, std430) readonly  buffer BufTmp   { float tmp[]; };
#define TMPLD(i) tmp[i]
#endif
layout(set = 0, binding = 1, std430) readonly  buffer BufSel   { uint sel[]; };
layout(set = 0, binding = 2, std430) readonly  buffer BufTab   { int tab[]; };
layout(set = 0, binding = 3, std430) readonly  buffer BufUnits { uint units[]; };
layout(set = 0, binding = 4, std430) readonly  buffer BufA     { uint aw[]; };
layout(set = 0, binding = 5, std430)           buffer BufY     { ACT_T y[]; };

layout(push_constant) uniform PushConstants {
    uint outDim;
    uint rank;
    uint rows;
    uint fmt;
    uint mode;
    uint unit;
    uint tabOff;
    uint yStride;
    uint yOff;
} pc;

float widen16(uint word, uint e) {
    if (pc.fmt == 0u) {
        vec2 h = unpackHalf2x16(word);
        return (e & 1u) == 0u ? h.x : h.y;
    }
    uint bits = ((e & 1u) == 0u ? word : (word >> 16)) & 0xFFFFu;
    return uintBitsToFloat(bits << 16);
}
float loadA(uint e) { return pc.fmt == 2u ? uintBitsToFloat(aw[e]) : widen16(aw[e >> 1u], e); }

void main() {
    uint m = gl_WorkGroupID.x * 64u + gl_LocalInvocationID.x;
    uint row = gl_WorkGroupID.y;
    if (m >= pc.outDim || row >= pc.rows) return;
    uint at = row * pc.yStride + pc.yOff + m;
    if (pc.mode == 3u) { y[at] = fToAct(0.0); return; }
    int u = int(pc.unit);
    if (pc.mode == 2u) u = tab[pc.tabOff + sel[row]];
    if (u < 0) { y[at] = fToAct(0.0); return; }
    uint aBase = units[2u * uint(u) + 1u] + m * pc.rank;
    uint tBase = row * pc.rank;
    float acc = 0.0;
    for (uint r = 0u; r < pc.rank; ++r) acc = fma(loadA(aBase + r), TMPLD(tBase + r), acc);
    if (pc.mode == 0u) acc += actToF(y[at]);
    y[at] = fToAct(acc);
}
