// nemochonk hyper-connection write (#2493): s_i = sum_k mix[i, k] s_k + w_i * u, elementwise over [T][H] (GGUF mix is [3, 3] with ne0 = k:
// mix[i * 3 + k]). The host passes the nine mix values row-major (the transposed-mix mutant is a host-side permutation).
#include "nemochonk_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) buffer          BufS { ACT_T st[]; };   // [3][T][H]
layout(set = 0, binding = 1, std430) readonly buffer BufU { ACT_T u[]; };    // [T][H]
layout(push_constant) uniform PushConstants {
    uint n;   // T * H
    float m00; float m01; float m02; float m10; float m11; float m12; float m20; float m21; float m22;
    float w0; float w1; float w2;
} pc;
void main() {
    uint e = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * 65535u * 256u;
    if (e >= pc.n) return;
    float a = actToF(st[e]), b = actToF(st[pc.n + e]), c = actToF(st[2u * pc.n + e]), x = actToF(u[e]);
    st[e]            = fToAct(pc.m00 * a + pc.m01 * b + pc.m02 * c + pc.w0 * x);
    st[pc.n + e]     = fToAct(pc.m10 * a + pc.m11 * b + pc.m12 * c + pc.w1 * x);
    st[2u * pc.n + e] = fToAct(pc.m20 * a + pc.m21 * b + pc.m22 * c + pc.w2 * x);
}
