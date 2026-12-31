// Inkling 2 layer-site DoRA epilogue (#2516): y[row, m] *= g[gu[unit] + m] in place on the activation-typed projection output (base + delta already joined).
//   g is F16 (the per-output-row magnitude / column norm of the layer's DoRA sites, built on the host from the quantized weights read in place), one table per DoRA unit in the layer's g slab; gu[unit] is the
//   table's element (half) offset, 0xFFFFFFFF for a unit without a magnitude (the dispatch is a no-op). `shift` is a TEST-ONLY mutant (the table read `shift` rows late; 0 in production).
// F32 multiply, one rounding to the activation type on store.
#include "inkling2_common.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufG   { uint gw[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufGu  { uint gu[]; };
layout(set = 0, binding = 2, std430)           buffer BufY   { ACT_T y[]; };
layout(push_constant) uniform PushConstants {
    uint outDim;
    uint rows;
    uint unit;
    uint shift;
} pc;

void main() {
    uint m = gl_WorkGroupID.x * 64u + gl_LocalInvocationID.x;
    uint row = gl_WorkGroupID.y;
    if (m >= pc.outDim || row >= pc.rows) return;
    uint off = gu[pc.unit];
    if (off == 0xFFFFFFFFu) return;
    uint ge = off + (m + pc.shift) % pc.outDim;
    vec2 h = unpackHalf2x16(gw[ge >> 1u]);
    float g = ((ge & 1u) == 0u) ? h.x : h.y;
    uint at = row * pc.outDim + m;
    y[at] = fToAct(actToF(y[at]) * g);
}
