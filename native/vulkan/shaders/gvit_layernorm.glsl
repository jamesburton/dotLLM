// Muse Glimmer 1.5 vision tower (issue #2447): y = (x - mean) / sqrt(var + eps) * gamma + beta per 1536-wide row, 16-bit activations in / out, F32 two-pass statistics, one 256-thread
// workgroup per row. The residual stream is stored scaled by a power of two (it reaches 2e5, past the F16 range): a scaled input needs eps * scale^2 to give the same result, and
// outScale scales the output (pre_ln writes the residual stream).
//   MODE 0: y in the row order of x.
//   MODE 1: post_ln + un-permute + 2x2 pixel shuffle in one store: row r is the patch perm[r] (raster), part s = ry * 2 + rx of merged token (oy, ox); element c goes to [token][c * 4 + s].
//   MODE 2 / 3: TEST MUTANTS of MODE 1: concatenate the four patches ([s * 1536 + c]) / skip the normalisation.
#extension GL_GOOGLE_include_directive : require
#include "inkling2_common.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint MODE = 0u;
layout(constant_id = 1) const uint GF = 0u;   // gamma / beta storage: 0 F32, 1 F16, 2 BF16
layout(set = 0, binding = 0, std430) readonly buffer BufX { ACT_T xin[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufG { uint gammaw[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufB { uint betaw[]; };
float vecAt(uint w, uint i) {
    if (GF == 0u) return uintBitsToFloat(w);
    uint h = (w >> ((i & 1u) * 16u)) & 0xFFFFu;
    return GF == 1u ? unpackHalf2x16(h).x : uintBitsToFloat(h << 16u);
}
float gammaAt(uint i) { return vecAt(gammaw[GF == 0u ? i : i >> 1u], i); }
float betaAt(uint i) { return vecAt(betaw[GF == 0u ? i : i >> 1u], i); }
layout(set = 0, binding = 3, std430) writeonly buffer BufY { ACT_T yout[]; };
layout(set = 0, binding = 4, std430) readonly buffer BufP { uint perm[]; };

layout(push_constant) uniform PushConstants { uint rows; float eps; uint gw; float outScale; } pc;

void main() {
    uint r = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x;
    if (r >= pc.rows) return;
    float v[6];
    float s = 0.0;
    for (uint i = 0u; i < 6u; ++i) { v[i] = actToF(xin[r * 1536u + tid + i * 256u]); s += v[i]; }
    float mean = wgSum(s) * (1.0 / 1536.0);
    float q = 0.0;
    for (uint i = 0u; i < 6u; ++i) { float d = v[i] - mean; q = fma(d, d, q); }
    float inv = 1.0 / sqrt(wgSum(q) * (1.0 / 1536.0) + pc.eps);
    uint token = 0u, part = 0u;
    if (MODE != 0u) {
        uint p = perm[r], px = p % pc.gw, py = p / pc.gw;
        token = (py >> 1u) * (pc.gw >> 1u) + (px >> 1u);
        part = (py & 1u) * 2u + (px & 1u);
    }
    for (uint i = 0u; i < 6u; ++i) {
        uint c = tid + i * 256u;
        float y = MODE == 3u ? v[i] : ((v[i] - mean) * inv * gammaAt(c) + betaAt(c)) * pc.outScale;
        uint o = MODE == 0u ? r * 1536u + c : MODE == 2u ? token * 6144u + part * 1536u + c : token * 6144u + c * 4u + part;
        yout[o] = fToAct(y);
    }
}
