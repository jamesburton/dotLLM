// nemochonk attention cache write (#2493): K and V rows to the F16 caches at their positions, and the indexer key LayerNorm(k) * w + b to the F16
// indexer-key cache (llama.cpp cpy_k before the top-k). One 256-lane workgroup per token; head width <= any, indexer width <= 256.
// noBias (TEST-ONLY mutant IndexerNormNoBias): the LayerNorm without its bias.
#include "nemochonk_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufK  { ACT_T xk[]; };       // [T][hd]
layout(set = 0, binding = 1, std430) readonly  buffer BufV  { ACT_T xv[]; };       // [T][hd]
layout(set = 0, binding = 2, std430) readonly  buffer BufIk { ACT_T xik[]; };      // [T][id]
layout(set = 0, binding = 3, std430) readonly  buffer BufW  { float lw[]; };       // [id]
layout(set = 0, binding = 4, std430) readonly  buffer BufB  { float lb[]; };       // [id]
layout(set = 0, binding = 5, std430) writeonly buffer BufKc { uint16_t kc[]; };    // [cap][hd] F16
layout(set = 0, binding = 6, std430) writeonly buffer BufVc { uint16_t vc[]; };    // [cap][hd] F16
layout(set = 0, binding = 7, std430) writeonly buffer BufIc { uint16_t ic[]; };    // [cap][id] F16
layout(push_constant) uniform PushConstants { uint T; uint basePos; uint hd; uint id; float eps; uint noBias; uint rowOff; } pc;   // rowOff: first activation row (batched decode, #2571); basePos is then the row's position minus rowOff (mod 2^32)
void main() {
    uint t = gl_WorkGroupID.x + pc.rowOff, tid = gl_LocalInvocationID.x;
    uint p = pc.basePos + t;
    for (uint k = tid; k < pc.hd; k += 256u) {
        kc[p * pc.hd + k] = uint16_t(ncF16(actToF(xk[t * pc.hd + k])));
        vc[p * pc.hd + k] = uint16_t(ncF16(actToF(xv[t * pc.hd + k])));
    }
    float x = tid < pc.id ? actToF(xik[t * pc.id + tid]) : 0.0;
    float mean = ncWgSum(x) / float(pc.id);
    float d = tid < pc.id ? x - mean : 0.0;
    float inv = 1.0 / sqrt(ncWgSum(d * d) / float(pc.id) + pc.eps);
    if (tid < pc.id) ic[p * pc.id + tid] = uint16_t(ncF16(d * inv * lw[tid] + (pc.noBias != 0u ? 0.0 : lb[tid])));
}
