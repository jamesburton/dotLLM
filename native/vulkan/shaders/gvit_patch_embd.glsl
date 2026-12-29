// Muse Glimmer 1.5 vision tower (issue #2447): patch embedding + resampled position embedding, written in WINDOW order (row i = raster patch perm[i]).
//   x[i, c] = act( sum_k W[c, k] * pix(p, k) + posemb(p, c) ),  W = the two temporal kernels folded on the host (a still image feeds both the same pixels).
// pix: the normalised HWC image rounded to F16 (what the reference's im2col feeds); k = (channel * 14 + ky) * 14 + kx, K = 588. WT: storage of W and the 32 x 32 position table
// (0 F32, 1 F16, 2 BF16). Bilinear, half-pixel centres; FLAGS bit 0: taps outside the table contribute nothing (HF zero padding), else they clamp (llama.cpp); bit 1: TEST MUTANT, table read
// transposed.
#extension GL_GOOGLE_include_directive : require
#include "olala_common.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint WT = 1u;

layout(set = 0, binding = 0, std430) readonly buffer BufPix { uint16_t pix[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufW { uint wgt[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufP { uint pos[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufX { ACT_T xout[]; };
layout(set = 0, binding = 4, std430) readonly buffer BufPerm { uint perm[]; };

layout(push_constant) uniform PushConstants { uint gw; uint gh; uint imgW; uint n; uint flags; } pc;

const uint K = 588u, E = 1536u, NS = 32u, BLK = 16u;
shared vec4 sW[BLK][16];
shared vec4 sX[BLK][16];

float elemOf(uint wv, uint i) {
    if (WT == 0u) return uintBitsToFloat(wv);
    uint h = ((i & 1u) == 0u) ? (wv & 0xFFFFu) : (wv >> 16u);
    return WT == 1u ? unpackHalf2x16(h).x : uintBitsToFloat(h << 16);
}
float wAt(uint i) { return elemOf(WT == 0u ? wgt[i] : wgt[i >> 1u], i); }
float pAt(uint i) { return elemOf(WT == 0u ? pos[i] : pos[i >> 1u], i); }

// Two taps and weights of one axis.
void taps(uint p, uint g, out uint i0, out uint i1, out float w0, out float w1) {
    float sf = float(g) / float(NS);
    float f = (float(p) + 0.5) / sf - 0.5;
    int a = int(floor(f)), hi = int(NS) - 1;
    w1 = clamp(f - float(a), 0.0, 1.0);
    w0 = 1.0 - w1;
    if ((pc.flags & 1u) != 0u) { if (a < 0) w0 = 0.0; if (a + 1 > hi) w1 = 0.0; }
    i0 = uint(clamp(a, 0, hi)); i1 = uint(clamp(a + 1, 0, hi));
}
uint cell(uint x, uint y) { return (pc.flags & 2u) != 0u ? x * NS + y : y * NS + x; }

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint m0 = gl_WorkGroupID.x * 64u, t0 = gl_WorkGroupID.y * 64u;
    uint tx = tid & 15u, ty = tid >> 4u;
    float acc[4][4];
    [[unroll]] for (int i = 0; i < 4; ++i) [[unroll]] for (int j = 0; j < 4; ++j) acc[i][j] = 0.0;

    for (uint k0 = 0u; k0 < K; k0 += BLK) {
        for (uint e = 0u; e < 4u; ++e) {
            uint idx = tid + e * 256u;
            uint r = idx >> 4u, kk = idx & 15u, k = k0 + kk;
            float wv = 0.0, xv = 0.0;
            if (k < K) {                                                  // 588 = 36 * 16 + 12: the last block is short
                wv = wAt((m0 + r) * K + k);
                if (t0 + r < pc.n) {
                    uint p = perm[t0 + r], c = k / 196u, rem = k - c * 196u, ky = rem / 14u, kx = rem - ky * 14u;
                    xv = unpackHalf2x16(uint(pix[(((p / pc.gw) * 14u + ky) * pc.imgW + (p % pc.gw) * 14u + kx) * 3u + c])).x;
                }
            }
            sW[kk][r >> 2u][r & 3u] = wv;
            sX[kk][r >> 2u][r & 3u] = xv;
        }
        barrier();
        for (uint k = 0u; k < BLK; ++k) {
            vec4 w = sW[k][tx], x = sX[k][ty];
            [[unroll]] for (int i = 0; i < 4; ++i) [[unroll]] for (int j = 0; j < 4; ++j) acc[i][j] = fma(x[i], w[j], acc[i][j]);
        }
        barrier();
    }
    for (uint i = 0u; i < 4u; ++i) {
        uint t = t0 + ty * 4u + i;
        if (t >= pc.n) continue;
        uint p = perm[t], x0, x1, y0, y1;
        float wx0, wx1, wy0, wy1;
        taps(p % pc.gw, pc.gw, x0, x1, wx0, wx1);
        taps(p / pc.gw, pc.gh, y0, y1, wy0, wy1);
        for (uint j = 0u; j < 4u; ++j) {
            uint c = m0 + tx * 4u + j;
            float pe = pAt(cell(x0, y0) * E + c) * wx0 * wy0 + pAt(cell(x1, y0) * E + c) * wx1 * wy0 + pAt(cell(x0, y1) * E + c) * wx0 * wy1 + pAt(cell(x1, y1) * E + c) * wx1 * wy1;
            xout[t * E + c] = fToAct(acc[i][j] + pe);
        }
    }
}
