// nemochonk SSM output gate + norm (#2493): y = rmsnorm_head(o * silu(gate)) * ssm_norm, per head of V values. One 64-lane workgroup per (head, token).
#include "nemochonk_common.glsl"
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufO { ACT_T o[]; };      // [T][H * V]
layout(set = 0, binding = 1, std430) readonly  buffer BufG { ACT_T g[]; };      // [T][H * V]
layout(set = 0, binding = 2, std430) readonly  buffer BufN { float nw[]; };     // [H * V]
layout(set = 0, binding = 3, std430) writeonly buffer BufY { ACT_T y[]; };      // [T][H * V]
layout(push_constant) uniform PushConstants { uint H; uint V; float eps; } pc;
void main() {
    uint h = gl_WorkGroupID.x, t = gl_WorkGroupID.y, i = gl_LocalInvocationID.x;
    uint idx = t * pc.H * pc.V + h * pc.V + i;
    float x = 0.0;
    if (i < pc.V) { float z = actToF(g[idx]); x = actToF(o[idx]) * (z / (1.0 + exp(-z))); }
    float inv = 1.0 / sqrt(ncWgSum(x * x) / float(pc.V) + pc.eps);
    if (i < pc.V) y[idx] = fToAct(x * inv * nw[h * pc.V + i]);
}
