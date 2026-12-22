// Muse Glimmer 1.5 vision tower (issue #2447): non-causal attention of 16 heads x 96 inside ONE contiguous segment [segStart, segStart + segLen) of the window-ordered rows (a 32 x 32-patch
// window, or the whole image on a global layer). Flash-style: keys stream through shared memory in tiles with an online softmax, so no score or mask matrix is stored. Q, K, V, O are
// 16-bit activations [n][1536] (head h at columns h * 96); dots, softmax and the output accumulate in F32.
// One workgroup = 64 queries of one head; four adjacent lanes share a query, each owning 24 of its 96 dimensions (q and the output accumulator in registers), and a clustered subgroup add
// joins the four partial dots. K and V tiles stay in their 16-bit storage form in shared memory (64 keys: 24 KB). qStart splits a long segment into submits (a multiple of 64).
#extension GL_GOOGLE_include_directive : require
#include "olala_common.glsl"
#extension GL_KHR_shader_subgroup_clustered : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly buffer BufQ { uvec4 qin[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufK { uvec4 kin[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufV { uvec4 vin[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufO { uint16_t oout[]; };

layout(push_constant) uniform PushConstants { uint segStart; uint segLen; uint qStart; } pc;

const uint KT = 64u, CH = 16u;          // keys per shared tile; keys per softmax update
shared uvec4 sK[KT * 12u];              // [key][12]: 96 16-bit values per key
shared uvec4 sV[KT * 12u];

void unpack8(uvec4 u, out vec4 a, out vec4 b) {
    a = vec4(actWordLo(u.x), actWordHi(u.x), actWordLo(u.y), actWordHi(u.y));
    b = vec4(actWordLo(u.z), actWordHi(u.z), actWordLo(u.w), actWordHi(u.w));
}

void main() {
    uint tid = gl_LocalInvocationID.x, h = gl_WorkGroupID.y;
    uint qi = tid >> 2u, lane = tid & 3u;                              // lane owns dims lane * 24 .. + 23 = uvec4 columns lane * 3 .. + 2
    uint q = pc.qStart + gl_WorkGroupID.x * 64u + qi;
    bool live = q < pc.segLen;

    vec4 qv[6];
    for (uint c = 0u; c < 3u; ++c) {
        uvec4 u = live ? qin[(pc.segStart + q) * 192u + h * 12u + lane * 3u + c] : uvec4(0u);
        unpack8(u, qv[c * 2u], qv[c * 2u + 1u]);
    }
    vec4 acc[6];
    [[unroll]] for (uint d = 0u; d < 6u; ++d) acc[d] = vec4(0.0);
    float m = -1e30, l = 0.0;

    for (uint k0 = 0u; k0 < pc.segLen; k0 += KT) {
        barrier();
        for (uint i = tid; i < KT * 12u; i += 256u) {
            uint r = i / 12u, c = i - r * 12u;
            bool ok = k0 + r < pc.segLen;
            uint o = (pc.segStart + k0 + r) * 192u + h * 12u + c;
            sK[i] = ok ? kin[o] : uvec4(0u);
            sV[i] = ok ? vin[o] : uvec4(0u);
        }
        barrier();
        uint kn = min(KT, pc.segLen - k0);
        for (uint j0 = 0u; j0 < kn; j0 += CH) {
            float s[CH];
            float mn = m;
            [[unroll]] for (uint j = 0u; j < CH; ++j) {
                float part = 0.0;
                [[unroll]] for (uint c = 0u; c < 3u; ++c) {
                    vec4 a, b;
                    unpack8(sK[(j0 + j) * 12u + lane * 3u + c], a, b);
                    part += dot(qv[c * 2u], a) + dot(qv[c * 2u + 1u], b);
                }
                float sc = subgroupClusteredAdd(part, 4u) * 0.10206207261596575409;   // 1 / sqrt(96)
                s[j] = j0 + j < kn ? sc : -1e30;
                mn = max(mn, s[j]);
            }
            float alpha = exp(m - mn), ps = 0.0;
            [[unroll]] for (uint d = 0u; d < 6u; ++d) acc[d] *= alpha;
            [[unroll]] for (uint j = 0u; j < CH; ++j) {
                float p = exp(s[j] - mn);
                ps += p;
                [[unroll]] for (uint c = 0u; c < 3u; ++c) {
                    vec4 a, b;
                    unpack8(sV[(j0 + j) * 12u + lane * 3u + c], a, b);
                    acc[c * 2u] += p * a;
                    acc[c * 2u + 1u] += p * b;
                }
            }
            l = l * alpha + ps;
            m = mn;
        }
    }
    if (live) {
        uint o = (pc.segStart + q) * 1536u + h * 96u + lane * 24u;
        float inv = 1.0 / l;
        [[unroll]] for (uint d = 0u; d < 24u; ++d) oout[o + d] = fToAct(acc[d >> 2u][d & 3u] * inv);
    }
}
