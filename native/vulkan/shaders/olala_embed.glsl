// Olala token embedding gather + L2 normalisation (normalize_embeddings_ngpt, #1983): res[t, :] = unit(E[ids[t], :]).
// The table is read in place (Q8_0 or BF16), one 256-thread workgroup per token; the sum of squares is F32.
// EMB_LORA (#2333, embedding-site LoRA): res[t, :] = unit(E[ids[t], :] + dscale * A B[:, dids[t]]). The delta joins the table row BEFORE the L2 normalisation (the normalisation is part of
//   the embedding lookup, so this is exactly a merged table E + delta). A is [H, rank] (out x rank), B [rank, vstride] with alpha / rank folded in; fmt 0 F16, 1 BF16, 2 F32. dids is the
//   DoRA (#2333): gMode 1 scales the adapted row by g per hidden feature BEFORE the normalisation (peft: g (.) (W + s dW), then the lookup's L2 norm); binding 6 is g.
//   token ids the delta gathers (== ids; a separate binding so a test seam can shift them), vstride == vocab (a test seam can break it), dscale == 1 (a test seam can double it).
#include "olala_common.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly  buffer BufE   { uint table[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufIds { uint ids[]; };
layout(set = 0, binding = 2, std430) writeonly buffer BufY   { ACT_T yout[]; };

#ifdef EMB_LORA
layout(set = 0, binding = 3, std430) readonly buffer BufA   { uint aw[]; };
layout(set = 0, binding = 4, std430) readonly buffer BufB   { uint bw[]; };
layout(set = 0, binding = 5, std430) readonly buffer BufDId { uint dids[]; };
layout(set = 0, binding = 6, std430) readonly buffer BufG   { uint gHalf[]; };   // DoRA g per hidden column, F16 pairs (#2333 phase 2); read only when gMode != 0
layout(push_constant) uniform PushConstants {
    uint H;
    uint vocab;
    uint rank;
    uint fmt;
    uint vstride;
    float dscale;
    uint gMode;   // 0: no DoRA; 1: row = g (.) (E + dscale dW) before the L2 norm; 2: g shifted by one feature (a mutant-test seam)
} pc;

float loadFactor(bool fromA, uint e) {
    if (pc.fmt == 2u) return uintBitsToFloat(fromA ? aw[e] : bw[e]);
    uint w = fromA ? aw[e >> 1u] : bw[e >> 1u];
    if (pc.fmt == 0u) { vec2 h = unpackHalf2x16(w); return (e & 1u) == 0u ? h.x : h.y; }
    return (e & 1u) == 0u ? bf16Lo(w) : bf16Hi(w);
}
#else
layout(push_constant) uniform PushConstants {
    uint H;
    uint vocab;
} pc;
#endif

uint readU16(uint idx16) {
    uint w = table[idx16 >> 1u];
    return ((idx16 & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u);
}

float elem(uint id, uint k) {
#if defined(EMB_Q8_0)
    uint blk = k >> 5u, i = k & 31u;
    uint b16 = (id * (pc.H >> 5u) + blk) * 17u;
    float d = unpackHalf2x16(readU16(b16)).x;
    uint q = readU16(b16 + 1u + (i >> 1u));
    int v = int(((i & 1u) == 0u ? (q & 0xFFu) : (q >> 8u)) ^ 0x80u) - 128;
    return d * float(v);
#else
    uint w = table[(id * pc.H + k) >> 1u];
    return ((k & 1u) == 0u) ? bf16Lo(w) : bf16Hi(w);
#endif
}

#ifdef EMB_LORA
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
#endif

shared float red[256];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint t = gl_WorkGroupID.x;
    uint id = min(ids[t], pc.vocab - 1u);
#ifdef EMB_LORA
    uint did = min(dids[t], pc.vocab - 1u);
#define EV(k) elemL(id, did, k)
#else
#define EV(k) elem(id, k)
#endif
    float ss = 0.0;
    for (uint k = tid; k < pc.H; k += 256u) { float v = EV(k); ss = fma(v, v, ss); }
    red[tid] = ss;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) red[tid] += red[tid + s];
        barrier();
    }
    float inv = 1.0 / max(sqrt(red[0]), 1e-12);
    for (uint k = tid; k < pc.H; k += 256u) yout[t * pc.H + k] = fToAct(EV(k) * inv);
}
