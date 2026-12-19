// Inkling 2 token embedding WITH the embed_tokens LoRA delta (#2333): res[t, :] = RMSNorm(E[ids[t], :] + dscale * A B[:, dids[t]]) * gamma. The delta joins the table row BEFORE token_embd_norm
// (the CPU reference's order), so the result equals a merged table. A is [H, rank], B [rank, vstride] (alpha / rank folded in), fmt 0 F16 / 1 BF16 / 2 F32; dids == ids, vstride == vocab, dscale == 1
// outside the test seams.
// The table is read in place (Q8_0 rows); one 256-thread workgroup per token; the sum of squares is F32.
#include "inkling2_common.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly  buffer BufE   { uint table[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufIds { uint ids[]; };
layout(set = 0, binding = 2, std430) readonly  buffer BufG   { float gamma[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufY   { ACT_T yout[]; };
layout(set = 0, binding = 4, std430) readonly  buffer BufA   { uint aw[]; };
layout(set = 0, binding = 5, std430) readonly  buffer BufB   { uint bw[]; };
layout(set = 0, binding = 6, std430) readonly  buffer BufDId { uint dids[]; };
layout(set = 0, binding = 7, std430) readonly  buffer BufDg  { uint gHalf[]; };   // DoRA g per hidden feature, F16 pairs; read only when gMode != 0 (#2333 phase 2)

layout(push_constant) uniform PushConstants {
    uint H;
    uint vocab;
    float eps;
    uint rank;
    uint fmt;
    uint vstride;
    float dscale;
    uint gMode;   // 0: none; 1: row = g (.) (E + dscale dW) BEFORE the RMS norm; 2: g shifted by one feature (mutant seam)
} pc;

float loadFactor(bool fromA, uint e) {
    if (pc.fmt == 2u) return uintBitsToFloat(fromA ? aw[e] : bw[e]);
    uint w = fromA ? aw[e >> 1u] : bw[e >> 1u];
    if (pc.fmt == 0u) { vec2 h = unpackHalf2x16(w); return (e & 1u) == 0u ? h.x : h.y; }
    return uintBitsToFloat((((e & 1u) == 0u ? w : (w >> 16u)) & 0xFFFFu) << 16u);
}

uint readU16(uint idx16) {
    uint w = table[idx16 >> 1u];
    return ((idx16 & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u);
}

float elem(uint id, uint k) {
    uint blk = k >> 5u, i = k & 31u;
    uint b16 = (id * (pc.H >> 5u) + blk) * 17u;
    float d = unpackHalf2x16(readU16(b16)).x;
    uint q = readU16(b16 + 1u + (i >> 1u));
    int v = int(((i & 1u) == 0u ? (q & 0xFFu) : (q >> 8u)) ^ 0x80u) - 128;
    return d * float(v);
}

float elemL(uint id, uint did, uint k) {
    float acc = 0.0;
    for (uint r = 0u; r < pc.rank; ++r) acc = fma(loadFactor(true, k * pc.rank + r), loadFactor(false, r * pc.vstride + did), acc);
    float v = elem(id, k) + pc.dscale * acc;
    if (pc.gMode != 0u) {
        uint e = pc.gMode == 2u ? (k + 1u) % pc.H : k;
        vec2 gh = unpackHalf2x16(gHalf[e >> 1u]);
        v *= (e & 1u) == 0u ? gh.x : gh.y;
    }
    return v;
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint t = gl_WorkGroupID.x;
    uint id = min(ids[t], pc.vocab - 1u);
    uint did = min(dids[t], pc.vocab - 1u);
    float ss = 0.0;
    for (uint k = tid; k < pc.H; k += 256u) { float v = elemL(id, did, k); ss = fma(v, v, ss); }
    ss = wgSum(ss);
    float inv = 1.0 / sqrt(ss / float(pc.H) + pc.eps);
    for (uint k = tid; k < pc.H; k += 256u) yout[t * pc.H + k] = fToAct(elemL(id, did, k) * inv * gamma[k]);
}
