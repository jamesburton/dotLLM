// Inkling 2 runtime LoRA, stage 1 (#2143): tmp[row, r] = sum_k B[unit, r, k] * x[row / xDiv, k]   (F32 accumulate, tmp F32).
//
// Rank-unbounded: one 64-lane workgroup per (rank row r, input row) and a strided loop over k, so there is no shared array sized by the rank and no rank limit.
// Factors are packed per layer: every adapted unit's B ([rank, in], alpha / rank folded in at upload) lives in ONE slab, addressed by an element offset from `units`
// (two words per unit: B element offset, A element offset), so one descriptor set serves every site of a layer however many sites / experts the adapter targets.
//   mode 0 (dense):   unit = pc.unit.
//   mode 1 (indexed): row n belongs to the routed expert e = sel[n]; unit = tab[pc.tabOff + e]; a negative unit (expert not adapted) writes a zero tmp row.
// Factor storage fmt: 0 = IEEE half, 1 = bfloat16 (two per uint, widened in registers), 2 = float. x is the activation type (BF16 / F16 / F32 arm).
#include "inkling2_common.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly  buffer BufX     { ACT_T x[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufSel   { uint sel[]; };
layout(set = 0, binding = 2, std430) readonly  buffer BufTab   { int tab[]; };
layout(set = 0, binding = 3, std430) readonly  buffer BufUnits { uint units[]; };
layout(set = 0, binding = 4, std430) readonly  buffer BufB     { uint bw[]; };
#ifdef TMP_BF16
layout(set = 0, binding = 5, std430) writeonly buffer BufTmp   { uint16_t tmp[]; };   // BF16 stage-1 intermediate (F32 accumulate, one rounding on store)
#define TMPST(v) fToBf16(v)
#else
layout(set = 0, binding = 5, std430) writeonly buffer BufTmp   { float tmp[]; };
#define TMPST(v) (v)
#endif

layout(push_constant) uniform PushConstants {
    uint inDim;
    uint rank;
    uint rows;
    uint fmt;
    uint mode;
    uint unit;     // dense: the unit index
    uint tabOff;   // indexed: offset of this group's expert -> unit table
    uint xDiv;     // x row = row / xDiv
} pc;

float widen16(uint word, uint e) {
    if (pc.fmt == 0u) {
        vec2 h = unpackHalf2x16(word);
        return (e & 1u) == 0u ? h.x : h.y;
    }
    uint bits = ((e & 1u) == 0u ? word : (word >> 16)) & 0xFFFFu;
    return uintBitsToFloat(bits << 16);
}
float loadB(uint e) { return pc.fmt == 2u ? uintBitsToFloat(bw[e]) : widen16(bw[e >> 1u], e); }

void main() {
    uint r = gl_WorkGroupID.x;
    uint row = gl_WorkGroupID.y;
    if (r >= pc.rank || row >= pc.rows) return;
    uint lane = gl_LocalInvocationID.x;
    int u = int(pc.unit);
    if (pc.mode == 1u) u = tab[pc.tabOff + sel[row]];
    if (u < 0) {
        if (lane == 0u) tmp[row * pc.rank + r] = TMPST(0.0);
        return;
    }
    uint bBase = units[2u * uint(u)] + r * pc.inDim;
    uint xBase = (row / pc.xDiv) * pc.inDim;
    float acc = 0.0;
    for (uint k = lane; k < pc.inDim; k += 64u) acc = fma(loadB(bBase + k), actToF(x[xBase + k]), acc);
    float total = wgSum(acc);
    if (lane == 0u) tmp[row * pc.rank + r] = TMPST(total);
}
