// Olala runtime LoRA, stage 1 (#2166): tmp[p, r] = sum_k B[slot, r, k] * x[row(p), k]      (F32 accumulate, alpha / rank folded into B at upload)
//
// x is the model's STORED activation (ACT_T: BF16 in the shipped build, F32 in the reference arm), read in place and never widened to a scratch copy.
// The factors are F16 (default), BF16 or F32 (fmt 0 / 1 / 2), two 16-bit elements per uint, widened in registers.
// tmp is stored BF16 (round to nearest even, two ranks per 32-bit word, TMP_F32 = 0, the default) or F32 (TMP_F32 = 1, DOTLLM_LORA_TMP=f32). It is never F16:
// B h on the ReLU^2 expert activations (~1e9 on the real checkpoint) would overflow it. A row of tmp is ceil(rank / 2) words (BF16) or rank words (F32).
// MODE 0: a dense site, slot 0, row(p) = p (p < rows = tokens).
// MODE 1: routed-expert up input: p = token * topk + slot index, e = sel[p], row(p) = p / topk (x0 is [T, latent]).
// MODE 2: routed-expert down input: row(p) = p (h is [T * topk, ff]).
// Expert modes: slot = slotOf[e] (-1 or e >= numExperts: the expert is not adapted; its tmp row is written as zeros so stage 2 is always well defined).
// Dispatch: 64 lanes, groupCount (ceil(rank / RT), rows, 1). Any rank: a workgroup owns RT consecutive ranks (RT even, so a BF16 word never straddles two workgroups).
// No 16-bit storage feature beyond what every Olala kernel already needs (ACT_T): the Olala Vulkan model refuses to load without storageBuffer16BitAccess.
#include "olala_common.glsl"

#define WG 64u
#define RT 8u
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint TMP_F32 = 0u;
layout(constant_id = 1) const uint MODE = 0u;

layout(set = 0, binding = 0, std430) readonly  buffer BufX    { ACT_T xin[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufB    { uint bw[]; };
layout(set = 0, binding = 2, std430) writeonly buffer BufTmp  { uint tmpw[]; };
layout(set = 0, binding = 3, std430) readonly  buffer BufSel  { uint sel[]; };
layout(set = 0, binding = 4, std430) readonly  buffer BufSlot { int slotOf[]; };

layout(push_constant) uniform PushConstants {
    uint inDim;
    uint rank;
    uint rows;
    uint topk;
    uint numExperts;
    uint fmt;      // factor storage: 0 F16, 1 BF16, 2 F32
    uint xOff;     // element offset of x row 0 (the LM-head site reads the last row of a chunk, #2333); 0 for every other site
} pc;

float loadB(uint e) {
    if (pc.fmt == 2u) return uintBitsToFloat(bw[e]);
    uint w = bw[e >> 1u];
    if (pc.fmt == 0u) { vec2 h = unpackHalf2x16(w); return (e & 1u) == 0u ? h.x : h.y; }
    return (e & 1u) == 0u ? bf16Lo(w) : bf16Hi(w);
}

shared float part[RT][WG];

void storeTmp(uint p, uint r, float v0, float v1, bool has1) {
    if (TMP_F32 == 1u) {
        tmpw[p * pc.rank + r] = floatBitsToUint(v0);
        if (has1) tmpw[p * pc.rank + r + 1u] = floatBitsToUint(v1);
    } else {
        uint lo = uint(fToBf16(v0)), hi = has1 ? uint(fToBf16(v1)) : 0u;
        tmpw[p * ((pc.rank + 1u) >> 1u) + (r >> 1u)] = lo | (hi << 16u);
    }
}

void main() {
    uint p = gl_WorkGroupID.y;
    uint r0 = gl_WorkGroupID.x * RT;
    if (p >= pc.rows || r0 >= pc.rank) return;                 // workgroup-uniform
    uint nr = min(RT, pc.rank - r0);
    uint lane = gl_LocalInvocationID.x;

    int slot = 0;
    uint xRow = p;
    if (MODE != 0u) {
        uint e = sel[p];
        slot = e < pc.numExperts ? slotOf[e] : -1;
        if (MODE == 1u) xRow = p / pc.topk;
    }
    if (slot < 0) {                                              // workgroup-uniform: an unadapted expert row
        if (lane == 0u)
            for (uint i = 0u; i < nr; i += 2u) storeTmp(p, r0 + i, 0.0, 0.0, i + 1u < nr);
        return;
    }

    float acc[RT];
    [[unroll]] for (uint i = 0u; i < RT; ++i) acc[i] = 0.0;
    uint bBase = uint(slot) * pc.rank * pc.inDim + r0 * pc.inDim;
    uint xBase = pc.xOff + xRow * pc.inDim;
    for (uint k = lane; k < pc.inDim; k += WG) {
        float xv = actToF(xin[xBase + k]);
        [[unroll]] for (uint i = 0u; i < RT; ++i)
            if (i < nr) acc[i] = fma(loadB(bBase + i * pc.inDim + k), xv, acc[i]);
    }
    [[unroll]] for (uint i = 0u; i < RT; ++i) part[i][lane] = acc[i];
    barrier();
    for (uint s = WG / 2u; s > 0u; s >>= 1u) {
        if (lane < s) [[unroll]] for (uint i = 0u; i < RT; ++i) part[i][lane] += part[i][lane + s];
        barrier();
    }
    if (lane == 0u)
        for (uint i = 0u; i < nr; i += 2u) storeTmp(p, r0 + i, part[i][0], i + 1u < nr ? part[i + 1u][0] : 0.0, i + 1u < nr);
}
