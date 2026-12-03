// Vision-tower LoRA, stage 1 (issue #2170): tmp[t, r] = sum_k B[r, k] * x[t, k]  (F32 accumulate), B = the adapter's down-projection stored F16 (two per word).
//   XK 0: x = activation rows [T][xStride] in the ACT_* storage format;  XK 1: x = F16 rows [T][K] (the im2col rows of the patch embedding);
//   XK 2: x = the Inkling 2 2x2 patch merge of activation rows (the mm.1 addressing of vit_gemm_q8, MERGE 1).
// tmp is BF16 bits by default (round to nearest even; the DOTLLM_LORA_TMP default) or F32 (TMP_F32, the measurement arm). Dispatch: (rank, T, 1), 64 threads.
#extension GL_GOOGLE_include_directive : require
#include "olala_common.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint XK = 0u;

layout(set = 0, binding = 0, std430) readonly buffer BufX { ACT_T xa[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufXh { uint16_t xh[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufB { uint bw[]; };
#ifdef TMP_F32
layout(set = 0, binding = 3, std430) writeonly buffer BufT { float tmp[]; };
#else
layout(set = 0, binding = 3, std430) writeonly buffer BufT { uint16_t tmp[]; };
#endif

layout(push_constant) uniform PushConstants { uint K; uint rank; uint T; uint xStride; uint mw; uint gw; uint posOff; } pc;

shared float part[64];

float bAt(uint e) { uint w = bw[e >> 1u]; vec2 h = unpackHalf2x16(w); return (e & 1u) == 0u ? h.x : h.y; }

void main() {
    uint r = gl_WorkGroupID.x, t = gl_WorkGroupID.y, tid = gl_LocalInvocationID.x;
    if (r >= pc.rank || t >= pc.T) return;
    uint mjj = 0u, mii = 0u;
    if (XK == 2u) { mjj = t / pc.mw; mii = t - mjj * pc.mw; }
    float acc = 0.0;
    for (uint k = tid; k < pc.K; k += 64u) {
        float xv;
        if (XK == 1u) xv = unpackHalf2x16(uint(xh[t * pc.K + k])).x;
        else if (XK == 2u) {
            uint quad = k >> 10u;
            uint px = 2u * mii + (quad & 1u), py = 2u * mjj + (quad >> 1u);
            xv = actToF(xa[(py * pc.gw + px + pc.posOff) * 1024u + (k & 1023u)]);
        } else xv = actToF(xa[t * pc.xStride + k]);
        acc = fma(bAt(r * pc.K + k), xv, acc);
    }
    part[tid] = acc;
    barrier();
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) part[tid] += part[tid + s];
        barrier();
    }
    if (tid == 0u) {
        float v = part[0];
#ifdef TMP_F32
        tmp[t * pc.rank + r] = v;
#else
        uint b = floatBitsToUint(v);
        uint h = isnan(v) ? 0x7FC0u : ((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);   // RNE; NaN stays a quiet NaN
        tmp[t * pc.rank + r] = uint16_t(h);
#endif
    }
}
