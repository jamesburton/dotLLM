// Qwen3-VL vision tower (issue #2073): vision RoPE applied in place to the Q and K thirds of the fused QKV rows [n][3456] (activation storage). Head 72: element i is paired with
// i + 36 (NOT adjacent: ADJ = 1 is the TEST MUTANT), pairs 0..17 are rotated by the token's row angles, pairs 18..35 by its column angles. Table (F16, per token 72 halves):
// cosY[18] sinY[18] cosX[18] sinX[18]. One workgroup per token, 256 threads over (q|k) x 16 heads x 36 pairs.
#extension GL_GOOGLE_include_directive : require
#include "inkling2_common.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint ADJ = 0u;
layout(set = 0, binding = 0, std430) buffer BufQkv { ACT_T qkv[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufR { uint16_t rope[]; };

layout(push_constant) uniform PushConstants { uint n; } pc;

void main() {
    uint t = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x;
    if (t >= pc.n) return;
    for (uint idx = tid; idx < 2u * 16u * 36u; idx += 256u) {
        uint which = idx / 576u;                 // 0 = q, 1 = k
        uint rem = idx - which * 576u;
        uint h = rem / 36u, ic = rem - h * 36u;
        uint base = t * 72u + (ic < 18u ? 0u : 36u) + (ic % 18u);
        float c = unpackHalf2x16(uint(rope[base])).x, s = unpackHalf2x16(uint(rope[base + 18u])).x;
        uint o = t * 3456u + which * 1152u + h * 72u;
        uint i0 = (ADJ == 1u) ? 2u * ic : ic, i1 = (ADJ == 1u) ? 2u * ic + 1u : ic + 36u;
        float x0 = actToF(qkv[o + i0]), x1 = actToF(qkv[o + i1]);
        qkv[o + i0] = fToAct(x0 * c - x1 * s);
        qkv[o + i1] = fToAct(x0 * s + x1 * c);
    }
}
