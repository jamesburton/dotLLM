// Qwen3-VL vision tower (issue #2073): patch embedding + bias + position embedding in one pass, tokens in 2x2 merge-block order.
//   x[t, c] = act( sum_k patch[c, k] * pix(t, k) + patch_bias[c] + posemb_interp(t, c) ),  k = (channel * 16 + ky) * 16 + kx,  K = 768, E = 1152
// patch: the two temporal kernels folded (W0 + W1; a still image feeds the same frame to both), pix: normalised image as F16 HWC (the reference's F16 im2col). Token t sits at patch
// (px, py): block t/4 of the (gw/2)-wide block grid, inner (t & 1, (t >> 1) & 1); RASTER = 1 is the TEST MUTANT (raster order). The 48 x 48 position table is resized to (gw, gh) with
// ggml's bilinear ALIGN_CORNERS upscale (HALF = 1 is the TEST MUTANT: half-pixel centres). WT: patch / position table storage (0 F32, 1 F16, 2 BF16). F32 accumulation, one store.
#extension GL_GOOGLE_include_directive : require
#include "olala_common.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint WT = 2u;
layout(constant_id = 1) const uint RASTER = 0u;
layout(constant_id = 2) const uint HALF = 0u;

layout(set = 0, binding = 0, std430) readonly buffer BufPix { uint16_t pix[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufW { uint wgt[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufP { uint pos[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufX { ACT_T xout[]; };
layout(set = 0, binding = 4, std430) readonly buffer BufB { float pbias[]; };

layout(push_constant) uniform PushConstants { uint gw; uint gh; uint imgW; uint ns; uint n; } pc;

shared vec4 sW[16][16];
shared vec4 sX[16][16];

float elemOf(uint wv, uint i) {   // element i of a table stored as WT
    if (WT == 0u) return uintBitsToFloat(wv);
    uint h = ((i & 1u) == 0u) ? (wv & 0xFFFFu) : (wv >> 16u);
    if (WT == 1u) return unpackHalf2x16(h).x;
    return uintBitsToFloat(h << 16);
}
float wAt(uint i) { return elemOf(WT == 0u ? wgt[i] : wgt[i >> 1u], i); }
float pAt(uint i) { return elemOf(WT == 0u ? pos[i] : pos[i >> 1u], i); }

uvec2 patchOf(uint t) {   // (px, py)
    if (RASTER == 1u) return uvec2(t % pc.gw, t / pc.gw);
    uint mw = pc.gw >> 1u;
    uint blk = t >> 2u, inner = t & 3u;
    return uvec2((blk % mw) * 2u + (inner & 1u), (blk / mw) * 2u + (inner >> 1u));
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint m0 = gl_WorkGroupID.x * 64u, t0 = gl_WorkGroupID.y * 64u;
    uint tx = tid & 15u, ty = tid >> 4u;
    const uint K = 768u, E = 1152u;
    float acc[4][4];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = 0.0;

    for (uint k0 = 0u; k0 < K; k0 += 16u) {
        for (uint e = 0u; e < 4u; ++e) {
            uint idx = tid + e * 256u;
            uint r = idx >> 4u, kk = idx & 15u;
            sW[kk][r >> 2u][r & 3u] = wAt((m0 + r) * K + k0 + kk);
            uint tok = t0 + r;
            float xv = 0.0;
            if (tok < pc.n) {
                uint k = k0 + kk;
                uint c = k / 256u, rem = k - c * 256u;
                uint ky = rem / 16u, kx = rem - ky * 16u;
                uvec2 p = patchOf(tok);
                uint pidx = ((p.y * 16u + ky) * pc.imgW + p.x * 16u + kx) * 3u + c;
                xv = unpackHalf2x16(uint(pix[pidx])).x;
            }
            sX[kk][r >> 2u][r & 3u] = xv;
        }
        barrier();
        for (uint k = 0u; k < 16u; ++k) {
            vec4 w = sW[k][tx];
            vec4 x = sX[k][ty];
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = fma(x[i], w[j], acc[i][j]);
        }
        barrier();
    }

    float off = (HALF == 1u) ? 0.5 : 0.0;
    float sf0 = float(pc.gw) / float(pc.ns), sf1 = float(pc.gh) / float(pc.ns);
    if (HALF == 0u) {
        if (pc.gw > 1u) sf0 = float(pc.gw - 1u) / float(pc.ns - 1u);
        if (pc.gh > 1u) sf1 = float(pc.gh - 1u) / float(pc.ns - 1u);
    }
    int hi = int(pc.ns) - 1;
    for (uint i = 0u; i < 4u; ++i) {
        uint t = t0 + ty * 4u + i;
        if (t >= pc.n) continue;
        uvec2 p = patchOf(t);
        float fx = (float(p.x) + off) / sf0 - off, fy = (float(p.y) + off) / sf1 - off;
        int x0 = clamp(int(floor(fx)), 0, hi), x1 = clamp(int(floor(fx)) + 1, 0, hi);
        int y0 = clamp(int(floor(fy)), 0, hi), y1 = clamp(int(floor(fy)) + 1, 0, hi);
        float dx = clamp(fx - float(x0), 0.0, 1.0), dy = clamp(fy - float(y0), 0.0, 1.0);
        uint ia = uint(y0 * int(pc.ns) + x0), ib = uint(y0 * int(pc.ns) + x1), ic = uint(y1 * int(pc.ns) + x0), id = uint(y1 * int(pc.ns) + x1);
        float w00 = (1.0 - dx) * (1.0 - dy), w10 = dx * (1.0 - dy), w01 = (1.0 - dx) * dy, w11 = dx * dy;
        for (uint j = 0u; j < 4u; ++j) {
            uint c = m0 + tx * 4u + j;
            float pe = pAt(ia * E + c) * w00 + pAt(ib * E + c) * w10 + pAt(ic * E + c) * w01 + pAt(id * E + c) * w11;
            xout[t * E + c] = fToAct(acc[i][j] + pbias[c] + pe);
        }
    }
}
