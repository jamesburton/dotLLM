#extension GL_KHR_shader_subgroup_basic      : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes    : require
// Qwen4-Exp QSA block scoring (issue #819): score(b) = sum_h relu(q_h . pooled_b) / sqrt(dim) for every complete block
// visible to a query whose block count exceeds the budget (smaller queries attend every block and need no scores).
// One workgroup per (128-block tile, query); a subgroup computes one block with lanes across the key dim (coalesced).
// v2 (#2239 decode depth, qsa_score_f32_v2.comp): 32-block tiles (4x the workgroups: a decode query at depth 8K had only 16), and each lane
// loads its slice of the pooled key ONCE for all heads (v1 re-read it per head) so the per-head reductions are independent. Same per-lane
// summation order. Host-gated to dim <= 256.

#ifndef TILE_BLOCKS
#define TILE_BLOCKS 128
#endif
#define MAX_Q 1024

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly  buffer BufIq     { float iq[]; };      // [T, heads*dim] normed + rotated
layout(set = 0, binding = 1, std430) readonly  buffer BufPooled { uint  pooledW[]; }; // [blocks, dim] F16, two per word (#2306); dim is even
float pooledAt(uint i) { return unpackHalf2x16(pooledW[i >> 1u] >> ((i & 1u) * 16u)).x; }
layout(set = 0, binding = 2, std430) writeonly buffer BufScores { float scores[]; };  // [qCount, nbCap]

layout(push_constant) uniform PushConstants {
    uint  qBase;         // first query row (within the forward) of this sub-chunk
    uint  qCount;
    uint  firstPos;      // absolute position of forward row 0
    uint  heads;
    uint  dim;
    uint  blockSize;
    uint  budgetBlocks;
    uint  nbCap;         // scores row stride
    float invScale;      // 1/sqrt(dim)
} pc;

shared float qs[MAX_Q];

void main() {
    uint lq = gl_WorkGroupID.y;
    uint tq = pc.qBase + lq;
    uint p  = pc.firstPos + tq;
    uint nb = (p + 1u) / pc.blockSize;
    if (nb <= pc.budgetBlocks) return;
    uint tileStart = gl_WorkGroupID.x * uint(TILE_BLOCKS);
    if (tileStart >= nb) return;
    uint tileEnd = min(tileStart + uint(TILE_BLOCKS), nb);

    uint hd = pc.heads * pc.dim;
    for (uint i = gl_LocalInvocationID.x; i < hd; i += 256u) qs[i] = iq[tq * hd + i];
    barrier();

    uint lane = gl_SubgroupInvocationID, sgSize = gl_SubgroupSize;
#ifdef SCORE_V2
    // Cached-slice fast path: needs 8 * subgroupSize >= dim. A narrower subgroup (Intel can compile this at SIMD8/16, #2468) takes the strided loop below.
    bool cached = pc.dim <= 8u * sgSize;
    if (cached) for (uint b = tileStart + gl_SubgroupID; b < tileEnd; b += gl_NumSubgroups) {
        float kv[8];
        [[unroll]] for (uint j = 0u; j < 8u; j++) { uint d = lane + j * sgSize; kv[j] = d < pc.dim ? pooledAt(b * pc.dim + d) : 0.0; }
        float s = 0.0;
        for (uint h = 0u; h < pc.heads; h++) {
            float part = 0.0;
            [[unroll]] for (uint j = 0u; j < 8u; j++) { uint d = lane + j * sgSize; if (d < pc.dim) part += qs[h * pc.dim + d] * kv[j]; }
            float dot = subgroupAdd(part);
            if (dot > 0.0) s += dot;
        }
        if (subgroupElect()) scores[lq * pc.nbCap + b] = s * pc.invScale;
    }
    else
    for (uint b = tileStart + gl_SubgroupID; b < tileEnd; b += gl_NumSubgroups) {
        float s = 0.0;
        for (uint h = 0u; h < pc.heads; h++) {
            float part = 0.0;
            for (uint d = lane; d < pc.dim; d += sgSize) part += qs[h * pc.dim + d] * pooledAt(b * pc.dim + d);
            float dot = subgroupAdd(part);
            if (dot > 0.0) s += dot;
        }
        if (subgroupElect()) scores[lq * pc.nbCap + b] = s * pc.invScale;
    }
#else
    for (uint b = tileStart + gl_SubgroupID; b < tileEnd; b += gl_NumSubgroups) {
        float s = 0.0;
        for (uint h = 0u; h < pc.heads; h++) {
            float part = 0.0;
            for (uint d = lane; d < pc.dim; d += sgSize) part += qs[h * pc.dim + d] * pooledAt(b * pc.dim + d);
            float dot = subgroupAdd(part);
            if (dot > 0.0) s += dot;
        }
        if (subgroupElect()) scores[lq * pc.nbCap + b] = s * pc.invScale;
    }
#endif
}
