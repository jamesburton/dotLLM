// nemochonk RMSNorm with weight (#2493; RmsNorm.Execute): y = x / sqrt(mean(x^2) + eps) * w. One 256-lane workgroup per row, N <= 4096 (ffn_routed_norm).
#include "nemochonk_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufX { ACT_T x[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufW { float nw[]; };
layout(set = 0, binding = 2, std430) writeonly buffer BufY { ACT_T y[]; };
layout(push_constant) uniform PushConstants { uint N; float eps; } pc;
void main() {
    uint t = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x;
    float v[16];
    float ss = 0.0;
    [[unroll]] for (uint i = 0u; i < 16u; ++i) { uint k = tid + 256u * i; v[i] = k < pc.N ? actToF(x[t * pc.N + k]) : 0.0; ss = fma(v[i], v[i], ss); }
    float inv = 1.0 / sqrt(ncWgSum(ss) / float(pc.N) + pc.eps);
    [[unroll]] for (uint i = 0u; i < 16u; ++i) { uint k = tid + 256u * i; if (k < pc.N) y[t * pc.N + k] = fToAct(v[i] * inv * nw[k]); }
}
