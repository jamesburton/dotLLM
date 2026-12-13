// Vision-tower LoRA, stage 2 + epilogue (issue #2170): the delta d[t, o] = scale * sum_r A[o, r] * tmp[t, r] joins the GEMM output BEFORE the epilogue the fused GEMM would have run,
// for an adapted site only (an unadapted site keeps the fused GEMM). The GEMM ran with the bias-only epilogue into y; this kernel finishes the step in place:
//   MODE 0: y = y + d                      MODE 1: y = gelu_tanh(y + d)   (Qwen3-VL ffn_up, mm.0)       MODE 2: y = y + ls[o] * d   (Inkling 2 residual, the GEMM's EPI 2 already added ls * (bias + acc))
//   MODE 3: Inkling 2 q / k: (y + d) then the 2D RoPE of adjacent pairs (F16 table, as vit_gemm_q8 EPI 3)       MODE 4: yh = F16(y + d)   (the image embeddings, y is the pre-store row)
//   MODE 5: y = gelu_erf(y + d) (Inkling 2 ffn_up, mm.1).
// A: the adapter's up-projection, F16, [M][rank]. tmp: stage 1 (BF16 bits, or F32 with TMP_F32). One thread per ADJACENT PAIR of outputs (all M are even), F32 accumulation, one rounding on the store.
// y is addressed [yOff + t * M + o] (yOff skips the CLS row of the Inkling 2 patch rows). Dispatch: (ceil(M / 2 / 256), T, 1).
#extension GL_GOOGLE_include_directive : require
#include "inkling2_common.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint MODE = 0u;

layout(set = 0, binding = 0, std430) readonly buffer BufA { uint aw[]; };
#ifdef TMP_F32
layout(set = 0, binding = 1, std430) readonly buffer BufT { float tmp[]; };
#else
layout(set = 0, binding = 1, std430) readonly buffer BufT { uint16_t tmp[]; };
#endif
layout(set = 0, binding = 2, std430) buffer BufY { ACT_T yout[]; };
layout(set = 0, binding = 3, std430) readonly buffer BufL { float lscale[]; };
layout(set = 0, binding = 4, std430) readonly buffer BufR { uint16_t rope[]; };
layout(set = 0, binding = 5, std430) writeonly buffer BufH { uint16_t yh[]; };

layout(push_constant) uniform PushConstants { uint M; uint rank; uint T; uint yOff; float scale; } pc;

float erfF(float x) {
    float ax = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * ax);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return x < 0.0 ? -y : y;
}
float geluErf(float x) { return 0.5 * x * (1.0 + erfF(x * 0.70710678118654752440)); }
float geluTanh(float x) { return 0.5 * x * (1.0 + tanhF(0.79788456080286535588 * x * (1.0 + 0.044715 * x * x))); }

float tmpAt(uint i) {
#ifdef TMP_F32
    return tmp[i];
#else
    return uintBitsToFloat(uint(tmp[i]) << 16);
#endif
}

float aAt(uint e) { uint w = aw[e >> 1u]; vec2 h = unpackHalf2x16(w); return (e & 1u) == 0u ? h.x : h.y; }

void main() {
    uint pair = gl_GlobalInvocationID.x, t = gl_GlobalInvocationID.y;
    uint o = pair * 2u;
    if (t >= pc.T || o >= pc.M) return;
    float d0 = 0.0, d1 = 0.0;
    for (uint r = 0u; r < pc.rank; ++r) {
        float tv = tmpAt(t * pc.rank + r);
        d0 = fma(aAt(o * pc.rank + r), tv, d0);
        d1 = fma(aAt((o + 1u) * pc.rank + r), tv, d1);
    }
    d0 *= pc.scale; d1 *= pc.scale;
    uint idx = pc.yOff + t * pc.M + o;
    float y0 = actToF(yout[idx]), y1 = actToF(yout[idx + 1u]);
    float v0, v1;
    if (MODE == 2u) { v0 = y0 + lscale[o] * d0; v1 = y1 + lscale[o + 1u] * d1; }
    else { v0 = y0 + d0; v1 = y1 + d1; }
    if (MODE == 1u) { v0 = geluTanh(v0); v1 = geluTanh(v1); }
    else if (MODE == 5u) { v0 = geluErf(v0); v1 = geluErf(v1); }
    else if (MODE == 3u) {
        uint dd = o & 63u;
        uint half_ = dd >> 5u;
        uint base = t * 64u + half_ * 32u + (dd & 31u) / 2u;
        float c = unpackHalf2x16(uint(rope[base])).x, s = unpackHalf2x16(uint(rope[base + 16u])).x;
        float x0 = v0, x1 = v1;
        v0 = x0 * c - x1 * s;
        v1 = x0 * s + x1 * c;
    }
    if (MODE == 4u) {
        yh[idx] = uint16_t(packHalf2x16(vec2(v0, 0.0)) & 0xFFFFu);
        yh[idx + 1u] = uint16_t(packHalf2x16(vec2(v1, 0.0)) & 0xFFFFu);
    } else {
        yout[idx] = fToAct(v0);
        yout[idx + 1u] = fToAct(v1);
    }
}
