// nemochonk LayerNorm with weight and bias (#2493; ggml_norm: mean-centred, biased variance, * w + b). One 256-lane workgroup per token, H <= 4096.
// noBias: TEST-ONLY mutant (IndexerNormNoBias).
#include "nemochonk_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufX { ACT_T x[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufW { float lw[]; };
layout(set = 0, binding = 2, std430) readonly  buffer BufB { float lb[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufY { ACT_T y[]; };
layout(push_constant) uniform PushConstants { uint H; float eps; uint noBias; } pc;
void main() {
    uint t = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x;
    float v[16];
    float s = 0.0;
    [[unroll]] for (uint i = 0u; i < 16u; ++i) { uint k = tid + 256u * i; v[i] = k < pc.H ? actToF(x[t * pc.H + k]) : 0.0; s += v[i]; }
    float mean = ncWgSum(s) / float(pc.H);
    float ss = 0.0;
    [[unroll]] for (uint i = 0u; i < 16u; ++i) { uint k = tid + 256u * i; if (k < pc.H) { v[i] -= mean; ss = fma(v[i], v[i], ss); } }
    float inv = 1.0 / sqrt(ncWgSum(ss) / float(pc.H) + pc.eps);
    [[unroll]] for (uint i = 0u; i < 16u; ++i) {
        uint k = tid + 256u * i;
        if (k < pc.H) y[t * pc.H + k] = fToAct(v[i] * inv * lw[k] + (pc.noBias != 0u ? 0.0 : lb[k]));
    }
}
