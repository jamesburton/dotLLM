// Inkling 2 short causal convolution with carried state (issue #2034; Inkling2ConvState.Run, llama.cpp graph::convolve + ggml_ssm_conv), K = 4 taps.
// One thread per channel walks the chunk's tokens with a sliding window of the last 3 inputs (BF16 state, or F16 state with ST_F16 = 1 (#2084), oldest first, [channel][3]):
//   acc = sum_i win[i] * w[c][i]            (tap 0 = the OLDEST input; win[3] = the current input)
//   DYN: acc += sum_lag win[3 - lag] * dyn[t][head(c)][lag]   (lag 0 = the current input; head(c) = c / (C / heads))
//   y = (x_t + acc) / sqrt((DYN ? 2 : 1) * 4 + 1)  [+ add[t, c] when ADD: the residual of the layer, added before the single BF16 rounding]
// The window state is read at entry and written at exit by the same thread, so the dispatch has no cross-thread hazard; the input may not alias the output.
#include "inkling2_common.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint DYN = 0u;
layout(constant_id = 1) const uint ADD = 0u;
layout(constant_id = 2) const uint SNAP = 0u;   // 1: also write the verify window [old state (3 rows); the T inputs] in the STATE format [3 + T][C] at snapOff (row snapshots, #2046)
layout(constant_id = 3) const uint ST_F16 = 0u; // 1: the carried state (and the snapshots) are IEEE half instead of BF16 (#2084); with F16 activations the in-batch rounding below is then the identity

layout(set = 0, binding = 0, std430) readonly  buffer BufX   { ACT_T xin[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufW   { float w[]; };        // [C][4]
layout(set = 0, binding = 2, std430) readonly  buffer BufDyn { ACT_T dyn[]; };      // [T][heads][4]
layout(set = 0, binding = 3, std430)           buffer BufSt  { uint16_t st[]; };    // [C][3] BF16 (F16 when ST_F16 = 1)
layout(set = 0, binding = 4, std430) readonly  buffer BufAdd { ACT_T addv[]; };     // [T][C]
layout(set = 0, binding = 5, std430) writeonly buffer BufY   { ACT_T yout[]; };
layout(set = 0, binding = 6, std430) writeonly buffer BufSnap { uint16_t snap[]; };   // [3 + T][C] state format, only written when SNAP == 1

layout(push_constant) uniform PushConstants {
    uint C;
    uint T;
    uint heads;
    uint xOff;
    uint addOff;
    uint snapOff;
} pc;

// State-format words: BF16, or IEEE half (RNE, overflow -> +-inf, the same routine as the ACT_F16 activation store) when ST_F16 == 1.
float stToF(uint16_t v) { return ST_F16 == 1u ? unpackHalf2x16(uint(v)).x : bf16ToF(v); }
uint16_t fToHalfBits(float f) {
    uint b = floatBitsToUint(f);
    uint sg = (b >> 16) & 0x8000u;
    uint a = b & 0x7fffffffu;
    if (a > 0x7f800000u) return uint16_t(sg | 0x7e00u);
    if (a >= 0x477ff000u) return uint16_t(sg | 0x7c00u);
    if (a < 0x38800000u) return uint16_t(sg | uint(roundEven(abs(f) * 16777216.0)));
    uint r = a + 0xfffu + ((a >> 13u) & 1u);
    return uint16_t(sg | ((r - 0x38000000u) >> 13u));
}
uint16_t fToSt(float f) { return ST_F16 == 1u ? fToHalfBits(f) : fToBf16(f); }

void main() {
    uint c = gl_GlobalInvocationID.x;
    if (c >= pc.C) return;
    float s0 = stToF(st[c * 3u]), s1 = stToF(st[c * 3u + 1u]), s2 = stToF(st[c * 3u + 2u]);
    float w0 = w[c * 4u], w1 = w[c * 4u + 1u], w2 = w[c * 4u + 2u], w3 = w[c * 4u + 3u];
    uint perHead = DYN == 1u ? pc.C / pc.heads : 1u;
    float scale = 1.0 / sqrt(float((DYN == 1u ? 2 : 1) * 4 + 1));
    if (SNAP == 1u) { snap[pc.snapOff + c] = st[c * 3u]; snap[pc.snapOff + pc.C + c] = st[c * 3u + 1u]; snap[pc.snapOff + 2u * pc.C + c] = st[c * 3u + 2u]; }
    for (uint t = 0u; t < pc.T; ++t) {
        float x = actToF(xin[pc.xOff + t * pc.C + c]);
        if (SNAP == 1u) snap[pc.snapOff + (3u + t) * pc.C + c] = fToSt(x);
        float acc = 0.0;
        acc += s0 * w0; acc += s1 * w1; acc += s2 * w2; acc += x * w3;
        if (DYN == 1u) {
            uint d = t * pc.heads * 4u + (c / perHead) * 4u;
            acc += x * actToF(dyn[d]);
            acc += s2 * actToF(dyn[d + 1u]);
            acc += s1 * actToF(dyn[d + 2u]);
            acc += s0 * actToF(dyn[d + 3u]);
        }
        float y = (x + acc) * scale;
        if (ADD == 1u) y += actToF(addv[pc.addOff + t * pc.C + c]);
        yout[t * pc.C + c] = fToAct(y);
        // Sequential decoding reads every EARLIER input back out of the state: round the in-batch history to the state format the same way (Inkling2ConvState.Run, #2039), so an N-row
        // forward equals N single-row forwards bit for bit. A no-op when the state format equals the activation format (BF16 acts + BF16 state; F16 acts + F16 state, #2084); a real F16 -> BF16
        // rounding step for F16 activations over the BF16 state (#2075) and in the F32 reference arm (#2065).
        s0 = s1; s1 = s2; s2 = stToF(fToSt(x));
    }
    st[c * 3u] = fToSt(s0); st[c * 3u + 1u] = fToSt(s1); st[c * 3u + 2u] = fToSt(s2);
}
