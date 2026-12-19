// Inkling 2 LM-head LoRA, stage 1 (#2333): tmp[row, r] = sum_k B[r, k] * x[xOff + row * hidden + k]  (F32 accumulate, F32 tmp). x is the final normed rows in the activation type
// (BF16 / F16 / F32 arm); xOff is an element offset (the last-row path reads row T - 1). B is [rank, hidden] with alpha / rank folded in; fmt 0 F16 / 1 BF16 / 2 F32.
// One 64-lane workgroup per (rank row, input row); rank-unbounded. Dispatch (rank, rows, 1).
#include "inkling2_common.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly  buffer BufX   { ACT_T x[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufB   { uint bw[]; };
layout(set = 0, binding = 2, std430) writeonly buffer BufTmp { float tmp[]; };

layout(push_constant) uniform PushConstants {
    uint inDim;
    uint rank;
    uint rows;
    uint fmt;
    uint xOff;
} pc;

float loadB(uint e) {
    if (pc.fmt == 2u) return uintBitsToFloat(bw[e]);
    uint w = bw[e >> 1u];
    if (pc.fmt == 0u) { vec2 h = unpackHalf2x16(w); return (e & 1u) == 0u ? h.x : h.y; }
    return uintBitsToFloat((((e & 1u) == 0u ? w : (w >> 16u)) & 0xFFFFu) << 16u);
}

void main() {
    uint r = gl_WorkGroupID.x;
    uint row = gl_WorkGroupID.y;
    if (r >= pc.rank || row >= pc.rows) return;
    uint lane = gl_LocalInvocationID.x;
    uint bBase = r * pc.inDim;
    uint xBase = pc.xOff + row * pc.inDim;
    float acc = 0.0;
    for (uint k = lane; k < pc.inDim; k += 64u) acc = fma(loadB(bBase + k), actToF(x[xBase + k]), acc);
    float total = wgSum(acc);
    if (lane == 0u) tmp[row * pc.rank + r] = total;
}
