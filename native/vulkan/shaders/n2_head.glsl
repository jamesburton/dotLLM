// Neutrino-2 LM head (#2509): logits[col, token] = h[col] . row(inv_perm[token]) for every token, rows read IN PLACE from the server head/vocab_v51 blob (sorted positions p):
//   p <  n1        t1  nf4 g128 (row-major, even column low nibble), against the r51-ROTATED hidden state
//   p <  n1+n2     t2  nf3 g128 (LSB-first 3-bit stream), rotated hidden
//   p <  vb        t3  trellis rate 8 (vocab LUT, per-row f16 alpha), rotated hidden
//   p >= vb        t0  plain f16 rows (from the Mac container's head.t0_w), UNROTATED hidden
// One 64-lane workgroup per token (x + 32768 y fold), z = column group of NCOL columns. F32 accumulation, F32 logits (the soft-cap runs afterwards).
#include "n2_common.glsl"
#define N2_USE_TRELLIS 1
#define WG_SIZE 64u
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint NCOL = 1u;

layout(set = 0, binding = 0, std430) readonly  buffer BufR   { uint reg[]; };
#ifdef ACT_F32
layout(set = 0, binding = 1, std430) readonly  buffer BufXr  { vec4 xr4[]; };
layout(set = 0, binding = 2, std430) readonly  buffer BufXu  { vec4 xu4[]; };
vec4 xrLoad4(uint i) { return xr4[i >> 2u]; }
vec4 xuLoad4(uint i) { return xu4[i >> 2u]; }
#else
layout(set = 0, binding = 1, std430) readonly  buffer BufXr  { uvec2 xr2[]; };
layout(set = 0, binding = 2, std430) readonly  buffer BufXu  { uvec2 xu2[]; };
vec4 xrLoad4(uint i) { uvec2 u = xr2[i >> 2u]; return vec4(actWordLo(u.x), actWordHi(u.x), actWordLo(u.y), actWordHi(u.y)); }
vec4 xuLoad4(uint i) { uvec2 u = xu2[i >> 2u]; return vec4(actWordLo(u.x), actWordHi(u.x), actWordLo(u.y), actWordHi(u.y)); }
#endif
layout(set = 0, binding = 3, std430) writeonly buffer BufYf  { float yf[]; };
layout(set = 0, binding = 4, std430) readonly  buffer BufInv { uint invPerm[]; };
layout(set = 0, binding = 5, std430) readonly  buffer BufTab { uint tab[]; };
layout(set = 0, binding = 6, std430) readonly  buffer BufLut { uint lut[]; };
layout(set = 0, binding = 7, std430) readonly  buffer BufT0  { uint t0w[]; };     // the 58 plain f16 rows (Mac head.t0_w: the server blob's copy is a different tensor)

layout(push_constant) uniform PushConstants {
    uint NV, C, T, xuOff;
    uint n1, n2, n3, vb;
    uint offT1q, offT1s, offT2q, offT2s, offT3, offT3al, unusedT0;
    float cbNorm;
} pc;

uint n2Byte(uint off) { return (reg[min(off >> 2u, uint(reg.length()) - 1u)] >> ((off & 3u) * 8u)) & 0xFFu; }
#include "n2_codec.glsl"

shared float wdotPartials[NCOL][WG_SIZE];
shared float sLv4[16];
shared float sLv3[8];

float f16Byte(uint off) { return unpackHalf2x16((reg[off >> 2u] >> ((off & 2u) * 8u)) & 0xFFFFu).x; }

void main() {
    uint token = gl_WorkGroupID.y * 32768u + gl_WorkGroupID.x;
    uint lane = gl_LocalInvocationID.x;
    if (lane < 16u) sLv4[lane] = N2_NF4[lane];
    if (lane < 8u) sLv3[lane] = N2_NF3[lane];
    barrier();
    if (token >= pc.NV) return;
    uint p = invPerm[token], C = pc.C;
    uint c0 = gl_WorkGroupID.z * NCOL, colLimit = pc.T - 1u;
    float acc[NCOL];
    [[unroll]] for (uint i = 0u; i < NCOL; ++i) acc[i] = 0.0;

    if (p < pc.n1 + pc.n2) {
        bool t1 = p < pc.n1;
        uint r = t1 ? p : p - pc.n1;
        for (uint wi = lane; wi < (C >> 3u); wi += WG_SIZE) {
            uint k0 = wi * 8u;
            float lv[8];
            float sc;
            if (t1) {
                uint u = reg[((pc.offT1q + r * (C >> 1u)) >> 2u) + wi];
                [[unroll]] for (uint j = 0u; j < 8u; ++j) lv[j] = sLv4[(u >> (4u * j)) & 15u];
                sc = f16Byte(pc.offT1s + (r * (C >> 7u) + (k0 >> 7u)) * 2u);
            } else {
                uint bo = pc.offT2q + r * ((C * 3u) >> 3u) + wi * 3u;
                uint v = n2Byte(bo) | (n2Byte(bo + 1u) << 8u) | (n2Byte(bo + 2u) << 16u);
                [[unroll]] for (uint j = 0u; j < 8u; ++j) lv[j] = sLv3[(v >> (3u * j)) & 7u];
                sc = f16Byte(pc.offT2s + (r * (C >> 7u) + (k0 >> 7u)) * 2u);
            }
            [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
                uint col = min(c0 + cc, colLimit);
                vec4 xa = xrLoad4(col * C + k0), xb = xrLoad4(col * C + k0 + 4u);
                float dq = lv[0] * xa.x;
                dq = fma(lv[1], xa.y, dq); dq = fma(lv[2], xa.z, dq); dq = fma(lv[3], xa.w, dq);
                dq = fma(lv[4], xb.x, dq); dq = fma(lv[5], xb.y, dq); dq = fma(lv[6], xb.z, dq); dq = fma(lv[7], xb.w, dq);
                acc[cc] = fma(sc, dq, acc[cc]);
            }
        }
    } else if (p < pc.vb) {
        uint r = p - pc.n1 - pc.n2, bpr = C / 576u;
        float alpha = f16Byte(pc.offT3al + r * 2u) * pc.cbNorm;
        for (uint s = lane; s < bpr * 144u; s += WG_SIZE) {
            uint b = s / 144u, t = s - b * 144u;
            uint state = n2TrellisState(pc.offT3 + (r * bpr + b) * 144u, 8u, t);
            uint code = (tab[state >> 1u] >> ((state & 1u) * 16u)) & 0xFFFFu;
            vec4 cw = n2Codeword(lut[code & 1023u], code);
            [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
                uint col = min(c0 + cc, colLimit);
                vec4 x = xrLoad4(col * C + b * 576u + t * 4u);
                float d = cw.x * x.x;
                d = fma(cw.y, x.y, d); d = fma(cw.z, x.z, d); d = fma(cw.w, x.w, d);
                acc[cc] = fma(alpha, d, acc[cc]);
            }
        }
    } else {
        uint r = p - pc.vb;
        uint rowWord = (r * C * 2u) >> 2u;
        for (uint q = lane; q < (C >> 2u); q += WG_SIZE) {   // 4 halves per step
            vec2 w01 = unpackHalf2x16(t0w[rowWord + 2u * q]), w23 = unpackHalf2x16(t0w[rowWord + 2u * q + 1u]);
            [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
                uint col = min(c0 + cc, colLimit);
                vec4 x = xuLoad4(pc.xuOff + col * C + q * 4u);
                float d = w01.x * x.x;
                d = fma(w01.y, x.y, d); d = fma(w23.x, x.z, d); d = fma(w23.y, x.w, d);
                acc[cc] += d;
            }
        }
    }
    float sums[NCOL];
    [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) sums[cc] = subgroupAdd(acc[cc]);
    if (subgroupElect())
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) wdotPartials[cc][gl_SubgroupID] = sums[cc];
    barrier();
    if (lane == 0u) {
        [[unroll]] for (uint cc = 0u; cc < NCOL; ++cc) {
            uint col = c0 + cc;
            if (col >= pc.T) continue;
            float tot = 0.0;
            for (uint i = 0u; i < gl_NumSubgroups; i++) tot += wdotPartials[cc][i];
            yf[col * pc.NV + token] = tot;
        }
    }
}
