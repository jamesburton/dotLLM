// nemochonk SSM causal depthwise conv + SiLU (#2493; CPU NemoChonkOps.CausalConvSilu): y[t, c] = silu(sum_i in[t + i, c] * w[c, i]) where `in` is the
// k - 1 carried rows followed by the chunk. The conv input [q | 3 k | 3 v] is read straight from the three projection outputs (no concatenated copy).
// The carried rows are F32 state [k - 1][C] (GDN/SSM policy #1144), oldest first, updated. One invocation per channel, tokens in order.
#include "nemochonk_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufQ { ACT_T xq[]; };     // [T][qW]
layout(set = 0, binding = 1, std430) readonly  buffer BufK { ACT_T xk[]; };     // [T][kW]
layout(set = 0, binding = 2, std430) readonly  buffer BufV { ACT_T xv[]; };     // [T][vW]
layout(set = 0, binding = 3, std430) readonly  buffer BufW { float cw[]; };     // [C][kc]
layout(set = 0, binding = 4, std430)           buffer BufS { float cs[]; };     // [kc - 1][C] F32
layout(set = 0, binding = 5, std430) writeonly buffer BufY { ACT_T y[]; };      // [T][C]
layout(push_constant) uniform PushConstants { uint T; uint C; uint qW; uint kW; uint vW; uint kc; uint rowOff; } pc;   // rowOff: first activation row (batched decode, #2571: row r of the chunk is sequence r's one token, its state bound per dispatch)
float src(uint t, uint ch) {
    if (ch < pc.qW) return actToF(xq[t * pc.qW + ch]);
    if (ch < pc.qW + pc.kW) return actToF(xk[t * pc.kW + ch - pc.qW]);
    return actToF(xv[t * pc.vW + ch - pc.qW - pc.kW]);
}
void main() {
    uint ch = gl_GlobalInvocationID.x;
    if (ch >= pc.C) return;
    uint keep = pc.kc - 1u;
    float win[8];
    for (uint i = 0u; i < keep; ++i) win[i] = cs[i * pc.C + ch];
    for (uint t = pc.rowOff; t < pc.rowOff + pc.T; ++t) {
        win[keep] = src(t, ch);
        float acc = 0.0;
        for (uint i = 0u; i < pc.kc; ++i) acc = fma(win[i], cw[ch * pc.kc + i], acc);
        y[t * pc.C + ch] = fToAct(acc / (1.0 + exp(-acc)));
        for (uint i = 0u; i < keep; ++i) win[i] = win[i + 1u];
    }
    for (uint i = 0u; i < keep; ++i) cs[i * pc.C + ch] = win[i];
}
