// nemochonk element-wise y += x over n elements (#2496): the shared-down DoRA path adds the routed output after g scaled the shared expert, where the base GEMV's fused
// residual add cannot be used (g must not scale the routed term). Dispatch: 256 lanes, 2-D (gid.x + gid.y * 65535 * 256).
#include "nemochonk_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly buffer BufX { ACT_T x[]; };
layout(set = 0, binding = 1, std430)          buffer BufY { ACT_T y[]; };
layout(push_constant) uniform PushConstants { uint n; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * 65535u * 256u;
    if (i >= pc.n) return;
    y[i] = fToAct(actToF(y[i]) + actToF(x[i]));
}
