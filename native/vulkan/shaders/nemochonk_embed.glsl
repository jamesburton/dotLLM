// nemochonk token embedding (#2493): Q8_0 table rows read in place, written to all three hyper-connection streams ([3][T][H], ACT_T).
// One 256-lane workgroup per token. Value = fp16 d * int8 q (Dequantize Q8_0).
// WT_NC_KQ (#2525): the table is Q4_K / Q5_K / Q6_K / BF16 (the unsloth UD files); rows are decoded in registers by nemochonk_wdot_kq.glsl, eight elements per lane step.
#include "nemochonk_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufW   { uint weight[]; };   // Q8_0 [V][H]
layout(set = 0, binding = 1, std430) readonly  buffer BufIds { uint ids[]; };
layout(set = 0, binding = 2, std430) writeonly buffer BufS   { ACT_T st[]; };      // [3][T][H]
#ifdef EMB_LORA
// Embedding-site LoRA / DoRA (#2496): row = G(E[id] + dscale A B[:, did]) before the copy into the three streams (the CPU host adds the delta to the token row first).
// A [H, rank], B [rank, vstride] (alpha / rank folded in), fmt 0 F16 / 1 BF16 / 2 F32; gMode 1 scales by g per hidden feature (peft DoRA), 2 = g one feature off (mutant seam).
layout(set = 0, binding = 3, std430) readonly buffer BufA   { uint aw[]; };
layout(set = 0, binding = 4, std430) readonly buffer BufB   { uint bw[]; };
layout(set = 0, binding = 5, std430) readonly buffer BufDId { uint dids[]; };
layout(set = 0, binding = 6, std430) readonly buffer BufG   { uint gHalf[]; };
layout(push_constant) uniform PushConstants { uint H; uint T; uint vocab; uint rank; uint fmt; uint vstride; float dscale; uint gMode; } pc;
float loadFactor(bool isA, uint e) {
    if (pc.fmt == 2u) return uintBitsToFloat(isA ? aw[e] : bw[e]);
    uint w = isA ? aw[e >> 1u] : bw[e >> 1u];
    if (pc.fmt == 0u) { vec2 h = unpackHalf2x16(w); return (e & 1u) == 0u ? h.x : h.y; }
    return (e & 1u) == 0u ? bf16Lo(w) : bf16Hi(w);
}
#else
layout(push_constant) uniform PushConstants { uint H; uint T; } pc;
#endif
#ifdef WT_NC_KQ
#define KQ_DECODE_ONLY 1
#define KQ_GRID_BINDING 7   // unused: the embedding types have no codebook
#include "nemochonk_wdot_kq.glsl"
#else
uint readU16(uint idx16) { uint w = weight[idx16 >> 1u]; return ((idx16 & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u); }
#endif
// Stores element k of token t's row (after the optional adapter delta) into the three streams.
void emitElem(uint t, uint k, float v) {
#ifdef EMB_LORA
    {
        uint did = min(dids[t], pc.vocab - 1u);
        float acc = 0.0;
        for (uint r = 0u; r < pc.rank; ++r) acc = fma(loadFactor(true, k * pc.rank + r), loadFactor(false, r * pc.vstride + did), acc);
        v += pc.dscale * acc;
        if (pc.gMode != 0u) {
            uint e = pc.gMode == 2u ? (k + 1u) % pc.H : k;
            vec2 gh = unpackHalf2x16(gHalf[e >> 1u]);
            v *= (e & 1u) == 0u ? gh.x : gh.y;
        }
    }
#endif
    ACT_T a = fToAct(v);
    uint plane = pc.T * pc.H;
    uint o = t * pc.H + k;
    st[o] = a; st[plane + o] = a; st[2u * plane + o] = a;
}
void main() {
    uint t = gl_WorkGroupID.x;
    uint id = ids[t];
#ifdef WT_NC_KQ
    for (uint it = gl_LocalInvocationID.x; it < (pc.H >> 3u); it += 256u) {
        vec4 wa, wb;
        kqDecode8(id, pc.H, it, wa, wb);
        [[unroll]] for (uint e = 0u; e < 4u; ++e) { emitElem(t, it * 8u + e, wa[e]); emitElem(t, it * 8u + 4u + e, wb[e]); }
    }
#else
    uint bpr = pc.H >> 5u;
    uint base16 = id * bpr * 17u;
    for (uint k = gl_LocalInvocationID.x; k < pc.H; k += 256u) {
        uint b16 = base16 + (k >> 5u) * 17u;
        uint j = k & 31u;
        float d = unpackHalf2x16(readU16(b16)).x;
        uint u = readU16(b16 + 1u + (j >> 1u));
        uint b = (j & 1u) == 0u ? (u & 0xFFu) : (u >> 8u);
        emitElem(t, k, d * float(int(b ^ 0x80u) - 128));
    }
#endif
}
