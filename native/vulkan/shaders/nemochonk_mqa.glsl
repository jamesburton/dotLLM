// nemochonk multi-query attention (#2493; CPU NemoChonkOps.MqaAttention): one KV head (F16 cache) shared by every query head, no RoPE. Row r (position
// basePos + r) attends every key j <= its position, or, when sparse and cnt[r] > 0, only the ascending indexer list sel[r][0 .. cnt[r]). At most
// MAXN keys are ever attended (the indexer's top-k caps a row once more are visible; the host refuses a top-k above MAXN), so the scores stay in
// shared memory. Scores q . k * scale with an F32 dot (F16 QK^T broke hd256 hybrids, f16-qk-precision note), softmax in F32, F32 accumulation.
// One 64-lane workgroup per (head, row).
#include "nemochonk_common.glsl"
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
const uint MAXN = 2048u;
layout(set = 0, binding = 0, std430) readonly  buffer BufQ   { ACT_T q[]; };      // [T][nh * hd]
layout(set = 0, binding = 1, std430) readonly  buffer BufK   { uvec4 kv4[]; };    // [cap][hd] F16 (eight per uvec4)
layout(set = 0, binding = 2, std430) readonly  buffer BufV   { uint vw[]; };      // [cap][hd] F16, two per word (hd even)
uint kWord(uint i) { return kv4[i >> 2u][i & 3u]; }
layout(set = 0, binding = 3, std430) readonly  buffer BufSel { uint sel[]; };     // [T][topK]
layout(set = 0, binding = 4, std430) readonly  buffer BufCnt { uint cnt[]; };     // [T]
layout(set = 0, binding = 5, std430) writeonly buffer BufO   { ACT_T o[]; };      // [T][nh * hd]
layout(push_constant) uniform PushConstants { uint T; uint basePos; uint nh; uint hd; float scale; uint topK; uint sparse; uint rowOff; } pc;   // rowOff: first query row (batched decode, #2571); basePos is then the row's position minus rowOff (mod 2^32)

shared float sqv[512];
shared vec4 sqv4[128];
shared float sc[MAXN];

void main() {
    uint h = gl_WorkGroupID.x, r = gl_WorkGroupID.y + pc.rowOff, tid = gl_LocalInvocationID.x;
    uint n = pc.basePos + r + 1u;
    bool list = pc.sparse != 0u && cnt[r] > 0u;
    if (list) n = cnt[r];
    n = min(n, MAXN);   // host-guaranteed; never truncates in a valid configuration
    uint qb = (r * pc.nh + h) * pc.hd;
    for (uint d = tid; d < pc.hd; d += 64u) { float qv = actToF(q[qb + d]); sqv[d] = qv; sqv4[d >> 2u][d & 3u] = qv; }
    barrier();
    uint words = pc.hd >> 1u;
    float m = -3.4e38;
    // #2517: four keys per lane in flight, each read as 16-byte vectors (the scalar loop waited on every 4-byte load of one key: 128 serial loads per key at hd 256,
    // 16 workgroups). Per key the arithmetic is the scalar loop's (elements ascending, one fma each), so the scores are bit-identical. hd % 8 == 0 takes it.
    if ((words & 3u) == 0u) {
        uint chunks = words >> 2u;
        for (uint i0 = tid; i0 < n; i0 += 256u) {
            uint jj[4]; float dd[4];
            [[unroll]] for (uint u = 0u; u < 4u; ++u) {
                uint i = i0 + 64u * u;
                jj[u] = i < n ? (list ? sel[r * pc.topK + i] : i) : 0u;
                dd[u] = 0.0;
            }
            for (uint c = 0u; c < chunks; ++c) {
                vec4 q0 = sqv4[2u * c], q1 = sqv4[2u * c + 1u];
                [[unroll]] for (uint u = 0u; u < 4u; ++u) {
                    uvec4 kk = kv4[((jj[u] * words) >> 2u) + c];
                    vec2 a = unpackHalf2x16(kk.x), b = unpackHalf2x16(kk.y), cc = unpackHalf2x16(kk.z), e = unpackHalf2x16(kk.w);
                    float x = dd[u];
                    x = fma(q0.x, a.x, x); x = fma(q0.y, a.y, x); x = fma(q0.z, b.x, x); x = fma(q0.w, b.y, x);
                    x = fma(q1.x, cc.x, x); x = fma(q1.y, cc.y, x); x = fma(q1.z, e.x, x); x = fma(q1.w, e.y, x);
                    dd[u] = x;
                }
            }
            [[unroll]] for (uint u = 0u; u < 4u; ++u) {
                uint i = i0 + 64u * u;
                if (i < n) { float sv = dd[u] * pc.scale; sc[i] = sv; m = max(m, sv); }
            }
        }
    } else {
        for (uint i = tid; i < n; i += 64u) {
            uint j = list ? sel[r * pc.topK + i] : i;
            float dot = 0.0;
            for (uint w = 0u; w < words; ++w) {
                vec2 k2 = unpackHalf2x16(kWord(j * words + w));
                dot = fma(sqv[2u * w], k2.x, dot);
                dot = fma(sqv[2u * w + 1u], k2.y, dot);
            }
            float sv = dot * pc.scale;
            sc[i] = sv;
            m = max(m, sv);
        }
    }
    m = ncWgMax(m);
    float sum = 0.0;
    for (uint i = tid; i < n; i += 64u) { float e = exp(sc[i] - m); sc[i] = e; sum += e; }
    float inv = 1.0 / ncWgSum(sum);   // ncWgSum's barrier also publishes every sc[i]
    // P.V: each lane owns two consecutive channels per 32-bit word (one 4-byte load per key instead of two 2-byte loads) and four keys' loads are issued before their
    // FMAs. Per channel the accumulation is still over the keys in ascending order with fma(sc[i] * inv, v, acc): bit-identical.
    for (uint p = tid; p < words; p += 64u) {
        float acc0 = 0.0, acc1 = 0.0;
        uint i = 0u;
        for (; i + 4u <= n; i += 4u) {
            uint wv[4]; float wt[4];
            [[unroll]] for (uint u = 0u; u < 4u; ++u) {
                uint j = list ? sel[r * pc.topK + i + u] : i + u;
                wv[u] = vw[j * words + p];
                wt[u] = sc[i + u] * inv;
            }
            [[unroll]] for (uint u = 0u; u < 4u; ++u) {
                vec2 v = unpackHalf2x16(wv[u]);
                acc0 = fma(wt[u], v.x, acc0);
                acc1 = fma(wt[u], v.y, acc1);
            }
        }
        for (; i < n; ++i) {
            uint j = list ? sel[r * pc.topK + i] : i;
            vec2 v = unpackHalf2x16(vw[j * words + p]);
            float wgt = sc[i] * inv;
            acc0 = fma(wgt, v.x, acc0);
            acc1 = fma(wgt, v.y, acc1);
        }
        o[qb + 2u * p] = fToAct(acc0);
        o[qb + 2u * p + 1u] = fToAct(acc1);
    }
}
