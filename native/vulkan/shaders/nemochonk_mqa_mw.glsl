// nemochonk multi-query attention, four waves per (head, row) workgroup (#2517 depth; same result as nemochonk_mqa.glsl, bit for bit, on a 64-lane-subgroup device).
// nemochonk_mqa.glsl runs ONE 64-lane wave per head: 16 waves on a GPU with room for several times that, and each wave walks ~9,200 serial buffer loads at 2,048
// keys (1,024 key vectors for the scores; for P.V the 2,048-key chain twice, once per value word of the lane, with an index load and a value load per key). That
// per-wave chain is the kernel's time (0.3-0.45 ms per layer from 2K keys up): fewer bytes per head (several heads per workgroup) and more loads in flight per lane
// (eight keys, both words in one pass) both measured SLOWER. Here the same work is spread over four waves:
//  - the indexer list is staged once in shared memory (no per-key index load from the buffer in P.V);
//  - the scores use 256 lanes (a quarter of the key vectors per wave);
//  - P.V is ONE pass: every lane owns one value word (two channels), so the key chain is walked once per wave;
//  - the probabilities are normalised once in shared memory (sc[i] * inv, the product P.V used to form per use).
// Arithmetic per key and per channel is nemochonk_mqa.glsl's. The softmax sum keeps that kernel's order exactly: 64 partial sums over the keys i = t (mod 64), reduced
// by ONE subgroup (subgroup 0; the other subgroups add 0.0), so the host takes this kernel only where the subgroup size is 64.
// MQA_MUT (TEST-ONLY): 1 = the softmax sum is reduced from all 256 lanes' own partial sums (another order); 2 = the staged list is shifted by one key for the fourth
// in-flight key of P.V; 3 = the last key's score is not exponentiated; 4 = the scores of the keys at index >= 256 are not normalised.
#include "nemochonk_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint MQA_MUT = 0u;
const uint MAXN = 2048u;
layout(set = 0, binding = 0, std430) readonly  buffer BufQ   { ACT_T q[]; };      // [T][nh * hd]
layout(set = 0, binding = 1, std430) readonly  buffer BufK   { uvec4 kv4[]; };    // [cap][hd] F16 (eight per uvec4)
layout(set = 0, binding = 2, std430) readonly  buffer BufV   { uint vw[]; };      // [cap][hd] F16, two per word (hd even)
uint kWord(uint i) { return kv4[i >> 2u][i & 3u]; }
layout(set = 0, binding = 3, std430) readonly  buffer BufSel { uint sel[]; };     // [T][topK]
layout(set = 0, binding = 4, std430) readonly  buffer BufCnt { uint cnt[]; };     // [T]
layout(set = 0, binding = 5, std430) writeonly buffer BufO   { ACT_T o[]; };      // [T][nh * hd]
layout(push_constant) uniform PushConstants { uint T; uint basePos; uint nh; uint hd; float scale; uint topK; uint sparse; uint rowOff; } pc;   // rowOff: first query row (batched decode, #2571)

shared vec4 sqv4[128];     // the head's query (head dim <= 512)
shared float sc[MAXN];     // scores, then exponentials, then probabilities
shared uint sj[MAXN];      // the attended key rows, ascending

void main() {
    uint h = gl_WorkGroupID.x, r = gl_WorkGroupID.y + pc.rowOff, tid = gl_LocalInvocationID.x;
    uint n = pc.basePos + r + 1u;
    bool list = pc.sparse != 0u && cnt[r] > 0u;
    if (list) n = cnt[r];
    n = min(n, MAXN);   // host-guaranteed; never truncates in a valid configuration
    uint qb = (r * pc.nh + h) * pc.hd;
    for (uint d = tid; d < pc.hd; d += 256u) sqv4[d >> 2u][d & 3u] = actToF(q[qb + d]);
    for (uint i = tid; i < n; i += 256u) sj[i] = list ? sel[r * pc.topK + i] : i;
    barrier();
    uint words = pc.hd >> 1u;
    float m = -3.4e38;
    if ((words & 3u) == 0u) {
        // four keys per lane in flight, 16-byte key vectors; per key: elements ascending, one fma each
        uint chunks = words >> 2u;
        for (uint i0 = tid; i0 < n; i0 += 1024u) {
            uint jj[4]; float dd[4];
            [[unroll]] for (uint u = 0u; u < 4u; ++u) {
                uint i = i0 + 256u * u;
                jj[u] = i < n ? sj[i] : 0u;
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
                uint i = i0 + 256u * u;
                if (i < n) { float sv = dd[u] * pc.scale; sc[i] = sv; m = max(m, sv); }
            }
        }
    } else {
        for (uint i = tid; i < n; i += 256u) {
            uint j = sj[i];
            float dot = 0.0;
            for (uint w = 0u; w < words; ++w) {
                vec2 k2 = unpackHalf2x16(kWord(j * words + w));
                dot = fma(sqv4[(2u * w) >> 2u][(2u * w) & 3u], k2.x, dot);
                dot = fma(sqv4[(2u * w + 1u) >> 2u][(2u * w + 1u) & 3u], k2.y, dot);
            }
            float sv = dot * pc.scale;
            sc[i] = sv;
            m = max(m, sv);
        }
    }
    m = ncWgMax(m);   // its barriers also publish every sc[i]
    uint nExp = MQA_MUT == 3u ? n - 1u : n;
    for (uint i = tid; i < nExp; i += 256u) sc[i] = exp(sc[i] - m);
    barrier();
    // The one-head kernel's sum: lane t of its single subgroup adds the keys i = t (mod 64) in ascending order, then one subgroup reduction.
    float sum = 0.0;
    if (MQA_MUT == 1u) { for (uint i = tid; i < n; i += 256u) sum += sc[i]; }
    else if (gl_SubgroupID == 0u) { for (uint i = gl_SubgroupInvocationID; i < n; i += 64u) sum += sc[i]; }
    float inv = 1.0 / ncWgSum(sum);
    for (uint i = tid; i < n; i += 256u) { if (!(MQA_MUT == 4u && i >= 256u)) sc[i] = sc[i] * inv; }
    barrier();
    // P.V, one pass: the lane owns value word p (two channels) of every key; four keys' loads are issued before their FMAs. Per channel the accumulation is over
    // the keys in ascending order with fma(p_i, v, acc).
    for (uint p = tid; p < words; p += 256u) {
        float acc0 = 0.0, acc1 = 0.0;
        uint i = 0u;
        for (; i + 4u <= n; i += 4u) {
            uint wv[4]; float wt[4];
            [[unroll]] for (uint u = 0u; u < 4u; ++u) {
                wv[u] = vw[sj[(MQA_MUT == 2u && u == 3u) ? min(i + 4u, n - 1u) : i + u] * words + p];
                wt[u] = sc[i + u];
            }
            [[unroll]] for (uint u = 0u; u < 4u; ++u) {
                vec2 v = unpackHalf2x16(wv[u]);
                acc0 = fma(wt[u], v.x, acc0);
                acc1 = fma(wt[u], v.y, acc1);
            }
        }
        for (; i < n; ++i) {
            vec2 v = unpackHalf2x16(vw[sj[i] * words + p]);
            float wgt = sc[i];
            acc0 = fma(wgt, v.x, acc0);
            acc1 = fma(wgt, v.y, acc1);
        }
        o[qb + 2u * p] = fToAct(acc0);
        o[qb + 2u * p + 1u] = fToAct(acc1);
    }
}
