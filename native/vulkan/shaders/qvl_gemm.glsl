// Qwen3-VL vision tower (Bonsai 2.5 mmproj, issue #2073): Y[t, m] = epi( sum_k W[m, k] * X[t, k] + bias[m] ) with W read IN PLACE and never expanded:
//   WT 0: Q8_0 (34-byte blocks, K a multiple of 32), each block decoded into shared memory inside the tile load;
//   WT 1: F16 (the ffn_down matrices: K = 4304 is not a multiple of 32), K tail masked to zero.
// X and Y are activations in the ACT_* storage format, F32 accumulation in registers, one rounding on the store. 64 (M) x 64 (tokens) tile, K step 32, 256 threads, 4 x 4 register tile.
//   EPI 0: bias   1: tanh-GELU(bias + acc)   2: Y += bias + acc (residual stream, in place)   5: bias + acc stored as F16 (the image embeddings, YH)   6: erf-GELU (TEST MUTANT only)
// K must be a multiple of 8 (16-byte activation loads) and X rows are K wide, contiguous (the 2x2 merge is a reinterpretation of [n][1152] as [n/4][4608]).
#extension GL_GOOGLE_include_directive : require
#include "inkling2_common.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint EPI = 0u;
layout(constant_id = 1) const uint WT = 0u;

layout(set = 0, binding = 0, std430) readonly buffer BufW { uint weight[]; };
#ifdef ACT_F32
layout(set = 0, binding = 1, std430) readonly buffer BufX { vec4 xin4f[]; };
#else
layout(set = 0, binding = 1, std430) readonly buffer BufX { uvec4 xin4[]; };
#endif
layout(set = 0, binding = 2, std430) buffer BufY { ACT_T yout[]; };
layout(set = 0, binding = 3, std430) readonly buffer BufB { float bias[]; };
layout(set = 0, binding = 4, std430) writeonly buffer BufH { uint16_t yh[]; };

layout(push_constant) uniform PushConstants { uint M; uint K; uint T; } pc;

shared vec4 sW[32][16];
shared vec4 sX[32][16];

uint halfAt(uint h) { uint w = weight[h >> 1u]; return ((h & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u); }

float erfF(float x) {
    float ax = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * ax);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return x < 0.0 ? -y : y;
}
float geluErf(float x) { return 0.5 * x * (1.0 + erfF(x * 0.70710678118654752440)); }
float geluTanh(float x) { return 0.5 * x * (1.0 + tanhF(0.79788456080286535588 * x * (1.0 + 0.044715 * x * x))); }

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint m0 = gl_WorkGroupID.x * 64u, t0 = gl_WorkGroupID.y * 64u;
    uint tx = tid & 15u, ty = tid >> 4u;
    uint lr = tid >> 2u, lp = tid & 3u;           // load row (weight row / token) and 8-element part
    uint nb = (pc.K + 31u) >> 5u;
    float acc[4][4];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = 0.0;

    uint tok = t0 + lr;
    for (uint kb = 0u; kb < nb; ++kb) {
        uint m = m0 + lr;
        uint kk = lp * 8u;
        if (WT == 0u) {
            // Q8_0: weight row m, block kb, quants 8*lp .. 8*lp+7
            float d = 0.0; uint q[4] = uint[4](0u, 0u, 0u, 0u);
            if (m < pc.M) {
                uint h0 = (m * nb + kb) * 17u;
                d = unpackHalf2x16(halfAt(h0)).x;
                for (uint e = 0u; e < 4u; ++e) q[e] = halfAt(h0 + 1u + lp * 4u + e);
            }
            for (uint e = 0u; e < 4u; ++e) {
                float v0 = d * float(int((q[e] & 0xFFu) ^ 0x80u) - 128);
                float v1 = d * float(int(((q[e] >> 8u) & 0xFFu) ^ 0x80u) - 128);
                uint k0 = kk + e * 2u;
                sW[k0][lr >> 2u][lr & 3u] = v0;
                sW[k0 + 1u][lr >> 2u][lr & 3u] = v1;
            }
        } else {
            // F16: weight row m, elements 32*kb + 8*lp .. +7 (zero past K)
            for (uint e = 0u; e < 4u; ++e) {
                uint k = kb * 32u + kk + e * 2u;
                float v0 = 0.0, v1 = 0.0;
                if (m < pc.M && k < pc.K) {
                    uint w = weight[(m * pc.K + k) >> 1u];        // K even: the pair never straddles a word boundary
                    vec2 f = unpackHalf2x16(w);
                    v0 = f.x; v1 = f.y;
                }
                sW[kk + e * 2u][lr >> 2u][lr & 3u] = v0;
                sW[kk + e * 2u + 1u][lr >> 2u][lr & 3u] = v1;
            }
        }
        // activation tile: token t0+lr, k = 32*kb + 8*lp .. +7 (one 16-byte load; K is a multiple of 8)
#ifdef ACT_F32
        vec4 fa = vec4(0.0), fb = vec4(0.0);
#else
        uvec4 u = uvec4(0u);
#endif
        uint kx = kb * 32u + kk;
        if (tok < pc.T && kx < pc.K) {
            uint elem = tok * pc.K + kx;
#ifdef ACT_F32
            fa = xin4f[elem >> 2u]; fb = xin4f[(elem >> 2u) + 1u];
#else
            u = xin4[elem >> 3u];
#endif
        }
        uint r4 = lr >> 2u, rc = lr & 3u;
#ifdef ACT_F32
        sX[kk + 0u][r4][rc] = fa.x; sX[kk + 1u][r4][rc] = fa.y; sX[kk + 2u][r4][rc] = fa.z; sX[kk + 3u][r4][rc] = fa.w;
        sX[kk + 4u][r4][rc] = fb.x; sX[kk + 5u][r4][rc] = fb.y; sX[kk + 6u][r4][rc] = fb.z; sX[kk + 7u][r4][rc] = fb.w;
#else
        sX[kk + 0u][r4][rc] = actWordLo(u.x); sX[kk + 1u][r4][rc] = actWordHi(u.x);
        sX[kk + 2u][r4][rc] = actWordLo(u.y); sX[kk + 3u][r4][rc] = actWordHi(u.y);
        sX[kk + 4u][r4][rc] = actWordLo(u.z); sX[kk + 5u][r4][rc] = actWordHi(u.z);
        sX[kk + 6u][r4][rc] = actWordLo(u.w); sX[kk + 7u][r4][rc] = actWordHi(u.w);
#endif
        barrier();
        for (uint k = 0u; k < 32u; ++k) {
            vec4 w = sW[k][tx];
            vec4 x = sX[k][ty];
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = fma(x[i], w[j], acc[i][j]);
        }
        barrier();
    }

    for (uint i = 0u; i < 4u; ++i) {
        uint t = t0 + ty * 4u + i;
        if (t >= pc.T) continue;
        uint mb = m0 + tx * 4u;
        if (mb >= pc.M) continue;
        for (uint j = 0u; j < 4u; ++j) {
            float a = acc[i][j] + bias[mb + j];
            uint o = t * pc.M + mb + j;
            if (EPI == 1u) a = geluTanh(a);
            else if (EPI == 6u) a = geluErf(a);
            if (EPI == 2u) yout[o] = fToAct(actToF(yout[o]) + a);
            else if (EPI == 5u) yh[o] = uint16_t(packHalf2x16(vec2(a, 0.0)) & 0xFFFFu);
            else yout[o] = fToAct(a);
        }
    }
}
