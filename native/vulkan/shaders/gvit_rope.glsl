// Muse Glimmer 1.5 vision tower (issue #2447): the 2D RoPE of head-96 rows [n][1536] in place, for a q / k projection whose rows were finished outside gvit_gemm's fused EPI 3 (a site with a
// vision LoRA delta). Table [t][96] F16: cos_w[24] sin_w[24] cos_h[24] sin_h[24]. One thread per rotated pair. NEOX 1 is a TEST MUTANT: pairs (i, i + 24) of each 48-wide half, not adjacent ones.
#extension GL_GOOGLE_include_directive : require
#include "olala_common.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint NEOX = 0u;
layout(set = 0, binding = 0, std430) buffer BufY { ACT_T y[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufR { uint16_t rope[]; };

layout(push_constant) uniform PushConstants { uint n; } pc;

void main() {
    uint pr = gl_GlobalInvocationID.x, t = gl_GlobalInvocationID.y;    // 768 pairs per row
    if (pr >= 768u || t >= pc.n) return;
    uint halfs = pr / 24u, f = pr - halfs * 24u;                       // 48-wide half (two per head) and frequency
    uint base = t * 96u + (halfs & 1u) * 48u + f;
    float c = unpackHalf2x16(uint(rope[base])).x, s = unpackHalf2x16(uint(rope[base + 24u])).x;
    uint o = t * 1536u + halfs * 48u;
    uint i0 = NEOX == 1u ? o + f : o + f * 2u, i1 = NEOX == 1u ? o + f + 24u : o + f * 2u + 1u;
    float x0 = actToF(y[i0]), x1 = actToF(y[i1]);
    y[i0] = fToAct(x0 * c - x1 * s);
    y[i1] = fToAct(x0 * s + x1 * c);
}
