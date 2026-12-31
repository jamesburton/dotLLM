// Neutrino-2 nf projection (attention q/k/v/og/rel/o, #2509): y[col, m] = sum_k W'[m, k] xr[col, k] + EoRA, W' read IN PLACE from the server container
// (row-major [N, K]; 4-bit: two codes per byte, even column in the low nibble, f16 scale per 128 columns; 5-bit: LSB-first bitstream, f16 scale per 64 columns),
// xr = the r51-rotated activation (n2_r51). Optional EoRA (q and o of layers 6+): y += A[m, :] . bx[col, :] with A f16 [N, RANK] and bx = B x (f16 B, UNROTATED x)
// from a separate GEMV. w = scale[group] * level[code] (Lloyd-Max levels, Neutrino2Codecs.Nf{4,5}Levels). F32 accumulation, one rounding on the store.
// One 64-lane workgroup per output row m (x + 32768 y fold), z = column group of NCOL columns. Specialization: 0 NCOL, 1 BITS (4|5), 2 RANK (0|32).
#include "n2_common.glsl"

#define WG_SIZE 64u
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint NCOL = 1u;
layout(constant_id = 1) const uint BITS = 4u;
layout(constant_id = 2) const uint RANK = 0u;

layout(set = 0, binding = 0, std430) readonly  buffer BufW  { uint weight[]; };
#ifdef ACT_F32
layout(set = 0, binding = 1, std430) readonly  buffer BufX  { vec4 xin4[]; };
#else
layout(set = 0, binding = 1, std430) readonly  buffer BufX  { uvec4 xin4[]; };
#endif
layout(set = 0, binding = 2, std430) writeonly buffer BufY  { ACT_T yout[]; };
layout(set = 0, binding = 3, std430) readonly  buffer BufSc { uint scw[]; };     // f16 scales
layout(set = 0, binding = 4, std430) readonly  buffer BufA  { uint eoraA[]; };   // f16 [N, RANK]
layout(set = 0, binding = 5, std430) readonly  buffer BufBx { ACT_T bx[]; };     // [T, RANK]

layout(push_constant) uniform PushConstants {
    uint M;
    uint K;
    uint T;
    uint xOff;
} pc;

#ifdef ACT_F32
void xLoad8(uint col, uint k0, out vec4 a, out vec4 b) { uint i = (pc.xOff + col * pc.K + k0) >> 2u; a = xin4[i]; b = xin4[i + 1u]; }
#else
void xLoad8(uint col, uint k0, out vec4 a, out vec4 b) {
    uvec4 u = xin4[(pc.xOff + col * pc.K + k0) >> 3u];
    a = vec4(actWordLo(u.x), actWordHi(u.x), actWordLo(u.y), actWordHi(u.y));
    b = vec4(actWordLo(u.z), actWordHi(u.z), actWordLo(u.w), actWordHi(u.w));
}
#endif

shared float sLv[32];
shared float wdotPartials[NCOL][WG_SIZE];
float gAcc[NCOL];

float scaleAt(uint idx) { return n2F16At(scw[idx >> 1u], idx); }

void main() {
    uint m = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x;
    uint lane = gl_LocalInvocationID.x;
    if (lane < 32u) sLv[lane] = BITS == 4u ? N2_NF4[lane & 15u] : N2_NF5[lane];
    barrier();
    if (m >= pc.M) return;
    uint c0 = gl_WorkGroupID.z * NCOL, colLimit = pc.T - 1u;
    [[unroll]] for (uint i = 0u; i < NCOL; ++i) gAcc[i] = 0.0;

    uint nw = pc.K >> 3u;   // 8-element groups per row
    for (uint wi = lane; wi < nw; wi += WG_SIZE) {
        uint k0 = wi * 8u;
        float lv[8];
        float sc;
        if (BITS == 4u) {
            uint u = weight[m * nw + wi];
            [[unroll]] for (uint j = 0u; j < 8u; ++j) lv[j] = sLv[(u >> (4u * j)) & 15u];
            sc = scaleAt((m * pc.K + k0) >> 7u);
        } else {
            uint bo = (m * pc.K * 5u >> 3u) + wi * 5u;           // byte offset of this 8-element group (5 bytes)
            uint wlast = uint(weight.length()) - 1u;
            uint w0 = weight[min(bo >> 2u, wlast)], w1 = weight[min((bo >> 2u) + 1u, wlast)];
            uint sh = (bo & 3u) * 8u;
            uint lo = sh == 0u ? w0 : ((w0 >> sh) | (w1 << (32u - sh)));
            uint hi = w1 >> sh;
            [[unroll]] for (uint j = 0u; j < 8u; ++j) {
                uint p = 5u * j, code;
                if (p + 5u <= 32u) code = (lo >> p) & 31u;
                else if (p >= 32u) code = (hi >> (p - 32u)) & 31u;
                else code = ((lo >> p) | (hi << (32u - p))) & 31u;
                lv[j] = sLv[code];
            }
            sc = scaleAt((m * pc.K + k0) >> 6u);
        }
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
            uint col = min(c0 + cc, colLimit);
            vec4 xa, xb; xLoad8(col, k0, xa, xb);
            float dq = lv[0] * xa.x;
            dq = fma(lv[1], xa.y, dq); dq = fma(lv[2], xa.z, dq); dq = fma(lv[3], xa.w, dq);
            dq = fma(lv[4], xb.x, dq); dq = fma(lv[5], xb.y, dq); dq = fma(lv[6], xb.z, dq); dq = fma(lv[7], xb.w, dq);
            gAcc[cc] = fma(sc, dq, gAcc[cc]);
        }
    }
    float sums[NCOL];
    [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) sums[cc] = subgroupAdd(gAcc[cc]);
    if (subgroupElect())
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) wdotPartials[cc][gl_SubgroupID] = sums[cc];
    barrier();
    if (lane == 0u) {
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
            uint col = c0 + cc;
            if (col >= pc.T) continue;
            float tot = 0.0;
            for (uint i = 0u; i < gl_NumSubgroups; i++) tot += wdotPartials[cc][i];
            if (RANK > 0u) {
                float e = 0.0;
                for (uint r = 0u; r < RANK; ++r) e = fma(n2F16At(eoraA[(m * RANK + r) >> 1u], m * RANK + r), actToF(bx[col * RANK + r]), e);
                tot += e;
            }
            yout[col * pc.M + m] = fToAct(tot);
        }
    }
}
