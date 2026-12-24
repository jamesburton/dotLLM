// nemochonk hyper-connection read (#2493): y[t] = rmsnorm(w0 s0[t] + w1 s1[t] + w2 s2[t]) * norm. One 256-lane workgroup per token, H <= 4096.
#include "nemochonk_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufS { ACT_T st[]; };     // [3][T][H]
layout(set = 0, binding = 1, std430) readonly  buffer BufN { float nw[]; };     // [H]
layout(set = 0, binding = 2, std430) writeonly buffer BufY { ACT_T y[]; };      // [T][H]
layout(push_constant) uniform PushConstants { uint H; uint T; float eps; float w0; float w1; float w2; } pc;
void main() {
    uint t = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x;
    uint plane = pc.T * pc.H;
    float v[16];
    float ss = 0.0;
    [[unroll]] for (uint i = 0u; i < 16u; ++i) {
        uint k = tid + 256u * i;
        float x = 0.0;
        if (k < pc.H) {
            uint o = t * pc.H + k;
            x = actToF(st[o]) * pc.w0;
            x = fma(actToF(st[plane + o]), pc.w1, x);
            x = fma(actToF(st[2u * plane + o]), pc.w2, x);
        }
        v[i] = x;
        ss = fma(x, x, ss);
    }
    float inv = 1.0 / sqrt(ncWgSum(ss) / float(pc.H) + pc.eps);
    [[unroll]] for (uint i = 0u; i < 16u; ++i) {
        uint k = tid + 256u * i;
        if (k < pc.H) y[t * pc.H + k] = fToAct(v[i] * inv * nw[k]);
    }
}
