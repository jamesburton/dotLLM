// nemochonk lightning-indexer, split form, dispatch 1 of 2 (#2517 depth; see nemochonk_indexer_pick.glsl for the selection). The one-workgroup kernel
// (nemochonk_indexer_select.glsl) scores every visible key from 256 lanes: 64 serial keys per lane at 16K, latency-bound at ~35x under the device's bandwidth, and
// linear in the context. Here the keys are scored by MANY workgroups (256 keys each: 64 lanes x 2 words x 2 keys), and each score is stored once as its monotone
// 16-bit key (key16: F16 round-to-nearest of the magnitude, sign-ordered) in ikey[row][j], two per word. 2 B per visible key and query row, one scratch buffer for
// every layer; no F32 score is stored (precision rule 1). The pick kernel finds the boundary bin from these keys and re-scores only the keys inside it in exact F32
// with the SAME score() (nemochonk_indexer_score.glsl), so the selected set equals the one-workgroup kernels' bit for bit.
// Workgroup (g, r): row r, key words [g * 128, g * 128 + 128). Rows that attend densely (visible <= k) and blocks past a row's visible keys write nothing.
// mut (TEST-ONLY): 4 = the 16-bit key without the monotone sign order (key16); 8 = the odd key of every word is not scored (stored as 0); 10 = the newest key
// (position visible - 1) is not scored.
#include "nemochonk_common.glsl"
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufQ   { ACT_T iq[]; };    // [T][heads * dim]
layout(set = 0, binding = 1, std430) readonly  buffer BufW   { ACT_T iw[]; };    // [T][heads] (unscaled)
layout(set = 0, binding = 2, std430) readonly  buffer BufKey { uvec4 keyv[]; };  // [cap][dim] F16, eight per uvec4 (two per word)
uint keyWord(uint i) { return keyv[i >> 2u][i & 3u]; }
layout(set = 0, binding = 3, std430) writeonly buffer BufIk  { uint ikey[]; };   // [T][stride] words, two 16-bit keys per word
layout(push_constant) uniform PushConstants { uint T; uint basePos; uint heads; uint dim; uint topK; float scale; uint mut; uint stride; uint rowOff; } pc;   // rowOff: first query row (batched decode, #2571); basePos is then the row's position minus rowOff (mod 2^32)

shared vec4 sq4[256];   // the query row, [heads * dim <= 1024] floats
shared float sw[16];

#include "nemochonk_indexer_score.glsl"

const uint WPG = 128u;   // key words per workgroup

void main() {
    uint g = gl_WorkGroupID.x, r = gl_WorkGroupID.y + pc.rowOff, tid = gl_LocalInvocationID.x;
    uint visible = pc.basePos + r + 1u;
    uint k = pc.mut == 1u ? max(1u, pc.topK / 2u) : pc.topK;
    if (visible <= k || g * WPG * 2u >= visible) return;
    uint qn = pc.heads * pc.dim;
    for (uint i = tid; i < qn; i += 64u) sq4[i >> 2u][i & 3u] = actToF(iq[r * qn + i]);
    if (tid < pc.heads) sw[tid] = actToF(iw[r * pc.heads + tid]) * pc.scale;
    barrier();
    uint scored = pc.mut == 10u ? visible - 1u : visible;
    for (uint w = g * WPG + tid; w < (g + 1u) * WPG; w += 64u) {
        uint j0 = 2u * w, j1 = j0 + 1u;
        if (j0 >= visible) break;
        uint k0 = j0 < scored ? key16(score(j0)) : 0u;
        uint k1 = (j1 < scored && pc.mut != 8u) ? key16(score(j1)) : 0u;
        ikey[r * pc.stride + w] = k0 | (k1 << 16u);
    }
}
