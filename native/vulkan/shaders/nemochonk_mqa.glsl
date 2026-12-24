// nemochonk multi-query attention (#2493; CPU NemoChonkOps.MqaAttention): one KV head (F16 cache) shared by every query head, no RoPE. Row r (position
// basePos + r) attends every key j <= its position, or, when sparse and cnt[r] > 0, only the ascending indexer list sel[r][0 .. cnt[r]). At most
// MAXN keys are ever attended (the indexer's top-k caps a row once more are visible; the host refuses a top-k above MAXN), so the scores stay in
// shared memory. Scores q . k * scale with an F32 dot (F16 QK^T broke hd256 hybrids, f16-qk-precision note), softmax in F32, F32 accumulation.
// One 64-lane workgroup per (head, row).
#include "nemochonk_common.glsl"
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
const uint MAXN = 2048u;
layout(set = 0, binding = 0, std430) readonly  buffer BufQ   { ACT_T q[]; };      // [T][nh * hd]
layout(set = 0, binding = 1, std430) readonly  buffer BufK   { uint kw[]; };      // [cap][hd] F16 (two per word)
layout(set = 0, binding = 2, std430) readonly  buffer BufV   { uint16_t vc[]; };  // [cap][hd] F16
layout(set = 0, binding = 3, std430) readonly  buffer BufSel { uint sel[]; };     // [T][topK]
layout(set = 0, binding = 4, std430) readonly  buffer BufCnt { uint cnt[]; };     // [T]
layout(set = 0, binding = 5, std430) writeonly buffer BufO   { ACT_T o[]; };      // [T][nh * hd]
layout(push_constant) uniform PushConstants { uint T; uint basePos; uint nh; uint hd; float scale; uint topK; uint sparse; } pc;

shared float sqv[512];
shared float sc[MAXN];

void main() {
    uint h = gl_WorkGroupID.x, r = gl_WorkGroupID.y, tid = gl_LocalInvocationID.x;
    uint n = pc.basePos + r + 1u;
    bool list = pc.sparse != 0u && cnt[r] > 0u;
    if (list) n = cnt[r];
    n = min(n, MAXN);   // host-guaranteed; never truncates in a valid configuration
    uint qb = (r * pc.nh + h) * pc.hd;
    for (uint d = tid; d < pc.hd; d += 64u) sqv[d] = actToF(q[qb + d]);
    barrier();
    uint words = pc.hd >> 1u;
    float m = -3.4e38;
    for (uint i = tid; i < n; i += 64u) {
        uint j = list ? sel[r * pc.topK + i] : i;
        float dot = 0.0;
        for (uint w = 0u; w < words; ++w) {
            vec2 k2 = unpackHalf2x16(kw[j * words + w]);
            dot = fma(sqv[2u * w], k2.x, dot);
            dot = fma(sqv[2u * w + 1u], k2.y, dot);
        }
        float s = dot * pc.scale;
        sc[i] = s;
        m = max(m, s);
    }
    m = ncWgMax(m);
    float sum = 0.0;
    for (uint i = tid; i < n; i += 64u) { float e = exp(sc[i] - m); sc[i] = e; sum += e; }
    float inv = 1.0 / ncWgSum(sum);   // ncWgSum's barrier also publishes every sc[i]
    for (uint d = tid; d < pc.hd; d += 64u) {
        float acc = 0.0;
        for (uint i = 0u; i < n; ++i) {
            uint j = list ? sel[r * pc.topK + i] : i;
            acc = fma(sc[i] * inv, unpackHalf2x16(uint(vc[j * pc.hd + d])).x, acc);
        }
        o[qb + d] = fToAct(acc);
    }
}
