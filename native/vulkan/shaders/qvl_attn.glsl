// Qwen3-VL vision tower (issue #2073): full (non-causal) multi-head attention, 16 heads x 72, flash-style (keys streamed in tiles of 32 through shared memory, online softmax; no score
// matrix is stored). Q, K, V are read from the fused QKV rows [npos][3456] (Q at column h*72, K at 1152 + h*72, V at 2304 + h*72), O is [npos][1152]. One workgroup = 16 queries of one head;
// qStart / the dispatch size let the host split a long sequence into several submits. The scale is a push constant (1/sqrt(72); the 1/8 value is a TEST MUTANT).
#extension GL_GOOGLE_include_directive : require
#include "olala_common.glsl"

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly buffer BufQkv { ACT_T qkv[]; };
layout(set = 0, binding = 1, std430) writeonly buffer BufO { ACT_T oout[]; };

layout(push_constant) uniform PushConstants { uint npos; uint qStart; float scale; } pc;

shared float sQ[16][72];
shared float sK[32][73];
shared float sV[32][72];
shared float sS[16][32];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint h = gl_WorkGroupID.y;
    uint q0 = pc.qStart + gl_WorkGroupID.x * 16u;
    uint qi = tid >> 3u, jb = tid & 7u;

    for (uint e = 0u; e < 9u; ++e) {
        uint idx = tid + e * 128u;
        uint r = idx / 72u, d = idx - r * 72u;
        sQ[r][d] = (q0 + r < pc.npos) ? actToF(qkv[(q0 + r) * 3456u + h * 72u + d]) : 0.0;
    }
    float m = -1e30, l = 0.0;
    float acc[9];
    for (int i = 0; i < 9; ++i) acc[i] = 0.0;

    for (uint k0 = 0u; k0 < pc.npos; k0 += 32u) {
        barrier();
        for (uint e = 0u; e < 18u; ++e) {
            uint idx = tid + e * 128u;
            uint r = idx / 72u, d = idx - r * 72u;
            bool ok = k0 + r < pc.npos;
            uint rowBase = (k0 + r) * 3456u + h * 72u + d;
            sK[r][d] = ok ? actToF(qkv[rowBase + 1152u]) : 0.0;
            sV[r][d] = ok ? actToF(qkv[rowBase + 2304u]) : 0.0;
        }
        barrier();
        for (uint jj = 0u; jj < 4u; ++jj) {
            uint j = jb + jj * 8u;
            float s = 0.0;
            for (uint d = 0u; d < 72u; ++d) s = fma(sQ[qi][d], sK[j][d], s);
            sS[qi][j] = (k0 + j < pc.npos) ? s * pc.scale : -1e30;
        }
        barrier();
        float mt = -1e30;
        for (uint j = 0u; j < 32u; ++j) mt = max(mt, sS[qi][j]);
        float mn = max(m, mt);
        float alpha = exp(m - mn);
        float p[32];
        float ps = 0.0;
        for (uint j = 0u; j < 32u; ++j) { p[j] = exp(sS[qi][j] - mn); ps += p[j]; }
        l = l * alpha + ps;
        for (uint d = 0u; d < 9u; ++d) {
            float a = acc[d] * alpha;
            for (uint j = 0u; j < 32u; ++j) a = fma(p[j], sV[j][jb * 9u + d], a);
            acc[d] = a;
        }
        m = mn;
    }
    if (q0 + qi < pc.npos) {
        float inv = 1.0 / l;
        for (uint d = 0u; d < 9u; ++d) oout[(q0 + qi) * 1152u + h * 72u + jb * 9u + d] = fToAct(acc[d] * inv);
    }
}
