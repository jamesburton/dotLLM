// Muse Glimmer 1.5 vision tower (issue #2447): non-causal attention of 16 heads x 96 inside ONE contiguous segment [segStart, segStart + segLen) of the window-ordered rows (a 32 x 32-patch
// window, or the whole image on a global layer). Flash-style: the keys stream through shared memory in tiles of 24 with an online softmax, so no score or mask matrix is stored. Q, K, V, O are
// 16-bit activations [n][1536] (head h at columns h * 96); dots, softmax and the output accumulate in F32. One workgroup = 16 queries of one head; qStart splits a long segment into submits.
// The key tile is 24, not 32: at head 96, 32 F32 key and value rows do not fit in 32 KB of shared memory.
#extension GL_GOOGLE_include_directive : require
#include "olala_common.glsl"

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly buffer BufQ { uvec4 qin[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufK { uvec4 kin[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufV { uvec4 vin[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufO { uint16_t oout[]; };

layout(push_constant) uniform PushConstants { uint segStart; uint segLen; uint qStart; } pc;

const uint D4 = 24u, KT = 24u;   // head dim / 4, keys per tile
shared vec4 sQ[16][D4];
shared vec4 sK[KT][D4];
shared vec4 sV[KT][D4];
shared float sS[16][KT];

void main() {
    uint tid = gl_LocalInvocationID.x, h = gl_WorkGroupID.y;
    uint q0 = pc.qStart + gl_WorkGroupID.x * 16u, qi = tid >> 3u, jb = tid & 7u;

    for (uint i = tid; i < 16u * 12u; i += 128u) {                     // 12 16-byte loads (8 activations) per row
        uint r = i / 12u, c = i - r * 12u;
        uvec4 u = q0 + r < pc.segLen ? qin[(pc.segStart + q0 + r) * 192u + h * 12u + c] : uvec4(0u);
        sQ[r][c * 2u] = vec4(actWordLo(u.x), actWordHi(u.x), actWordLo(u.y), actWordHi(u.y));
        sQ[r][c * 2u + 1u] = vec4(actWordLo(u.z), actWordHi(u.z), actWordLo(u.w), actWordHi(u.w));
    }
    float m = -1e30, l = 0.0;
    vec4 acc[3] = vec4[3](vec4(0.0), vec4(0.0), vec4(0.0));            // output dims jb * 12 .. + 11

    for (uint k0 = 0u; k0 < pc.segLen; k0 += KT) {
        barrier();
        for (uint i = tid; i < KT * 12u; i += 128u) {
            uint r = i / 12u, c = i - r * 12u;
            uvec4 a = uvec4(0u), b = uvec4(0u);
            if (k0 + r < pc.segLen) { uint o = (pc.segStart + k0 + r) * 192u + h * 12u + c; a = kin[o]; b = vin[o]; }
            sK[r][c * 2u] = vec4(actWordLo(a.x), actWordHi(a.x), actWordLo(a.y), actWordHi(a.y));
            sK[r][c * 2u + 1u] = vec4(actWordLo(a.z), actWordHi(a.z), actWordLo(a.w), actWordHi(a.w));
            sV[r][c * 2u] = vec4(actWordLo(b.x), actWordHi(b.x), actWordLo(b.y), actWordHi(b.y));
            sV[r][c * 2u + 1u] = vec4(actWordLo(b.z), actWordHi(b.z), actWordLo(b.w), actWordHi(b.w));
        }
        barrier();
        for (uint j = jb; j < KT; j += 8u) {
            float s = 0.0;
            for (uint d = 0u; d < D4; ++d) s += dot(sQ[qi][d], sK[j][d]);
            sS[qi][j] = k0 + j < pc.segLen ? s * 0.10206207261596575409 : -1e30;   // 1 / sqrt(96)
        }
        barrier();
        float mn = m;
        for (uint j = 0u; j < KT; ++j) mn = max(mn, sS[qi][j]);
        float alpha = exp(m - mn), ps = 0.0;
        [[unroll]] for (uint d = 0u; d < 3u; ++d) acc[d] *= alpha;
        for (uint j = 0u; j < KT; ++j) {
            float p = exp(sS[qi][j] - mn);
            ps += p;
            [[unroll]] for (uint d = 0u; d < 3u; ++d) acc[d] += p * sV[j][jb * 3u + d];
        }
        l = l * alpha + ps;
        m = mn;
    }
    if (q0 + qi < pc.segLen) {
        uint o = (pc.segStart + q0 + qi) * 1536u + h * 96u + jb * 12u;
        float inv = 1.0 / l;
        for (uint d = 0u; d < 12u; ++d) oout[o + d] = fToAct(acc[d >> 2u][d & 3u] * inv);
    }
}
