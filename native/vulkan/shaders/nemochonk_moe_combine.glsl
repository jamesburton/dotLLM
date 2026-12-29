// nemochonk routed-expert combine for the DoRA down path (#2496): y[t, m] = sum_s w[t, s] * rows[t * topk + s, m] (F32 accumulate), as olala_moe_down weights its
// per-slot dots. Dispatch: 64 lanes, (ceil(N / 64), T, 1).
#include "nemochonk_common.glsl"
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufR    { ACT_T rows[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufSelW { ACT_T selw[]; };
layout(set = 0, binding = 2, std430) writeonly buffer BufY    { ACT_T y[]; };
layout(push_constant) uniform PushConstants { uint N; uint topk; } pc;
void main() {
    uint m = gl_WorkGroupID.x * 64u + gl_LocalInvocationID.x;
    uint t = gl_WorkGroupID.y;
    if (m >= pc.N) return;
    float total = 0.0;
    for (uint s = 0u; s < pc.topk; ++s) {
        uint q = t * pc.topk + s;
        total = fma(actToF(selw[q]), actToF(rows[q * pc.N + m]), total);
    }
    y[t * pc.N + m] = fToAct(total);
}
