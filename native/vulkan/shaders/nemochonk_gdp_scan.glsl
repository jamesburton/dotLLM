// nemochonk gated delta product scan (#2493; CPU NemoChonkOps.GatedDeltaProduct, llama.cpp build_gdp + gated_delta_net). One 256-lane workgroup per
// SSM head; the head's F32 state [V][D] lives in registers for the whole chunk (lane = 4 * row + quarter, D / 4 columns per lane) and is written
// back once. Per token, with the conv output split step-major as q [H][D], k [r][H][D], v [r][H][V] and beta [r][H]:
//   q, k_j = l2norm(q), l2norm(k_j)  (eps 1e-6); for j < r: if j == 0: S *= exp(g); S[i] += sigmoid(beta_j) (v_j[i] - S[i] . k_j) k_j;
//   o[i] = (S[i] . q) / sqrt(D)      (read after the last update),  g = softplus(alpha + dt_bias) * a, optionally clamped to [decay_min, 0].
// mut (TEST-ONLY mutants, mirroring NemoChonkKernelMutant): 1 head-major update layout, 2 decay before every update, 3 read after the first update,
// 4 scale by 1/sqrt(V). 0 in production.
#include "nemochonk_common.glsl"
#extension GL_KHR_shader_subgroup_clustered : require
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint D = 128u;   // key / state width per head
layout(constant_id = 1) const uint V = 64u;    // value width per head (<= 64)
const uint DQ = D / 4u;

layout(set = 0, binding = 0, std430) readonly  buffer BufC  { ACT_T conv[]; };   // [T][C]
layout(set = 0, binding = 1, std430) readonly  buffer BufB  { ACT_T beta[]; };   // [T][r * H] raw (pre-sigmoid)
layout(set = 0, binding = 2, std430) readonly  buffer BufAl { ACT_T alpha[]; };  // [T][H] raw
layout(set = 0, binding = 3, std430) readonly  buffer BufA  { float aw[]; };     // [H]  (ssm_a, < 0)
layout(set = 0, binding = 4, std430) readonly  buffer BufDt { float dt[]; };     // [H]
layout(set = 0, binding = 5, std430)           buffer BufS  { float state[]; };  // [H][V][D] F32
layout(set = 0, binding = 6, std430) writeonly buffer BufO  { ACT_T o[]; };      // [T][H * V]
layout(push_constant) uniform PushConstants { uint T; uint H; uint r; uint C; uint mut; uint clampOn; float decayMin; uint rowOff; } pc;   // rowOff: first activation row (batched decode, #2571)

shared float sq[D];
shared float sk[3][D];
shared float sv[3][V];
shared float sb[3];
shared float sdecay;
shared vec4 sred[64];

uint kIndex(uint h, uint j) { return pc.mut == 1u ? h * pc.r + j : j * pc.H + h; }

void main() {
    uint h = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x;
    uint row = tid >> 2u, qr = tid & 3u, c0 = qr * DQ;
    bool live = row < V;
    uint rowc = min(row, V - 1u);
    float S[DQ];
    uint sBase = (h * V + rowc) * D + c0;
    [[unroll]] for (uint j = 0u; j < DQ; ++j) S[j] = live ? state[sBase + j] : 0.0;
    float scale = 1.0 / sqrt(float(pc.mut == 4u ? V : D));

    for (uint t = pc.rowOff; t < pc.rowOff + pc.T; ++t) {
        uint rb = t * pc.C;
        if (tid < D) {
            sq[tid] = actToF(conv[rb + h * D + tid]);
            for (uint j = 0u; j < pc.r; ++j) sk[j][tid] = actToF(conv[rb + pc.H * D + kIndex(h, j) * D + tid]);
        }
        if (tid < V)
            for (uint j = 0u; j < pc.r; ++j) sv[j][tid] = actToF(conv[rb + pc.H * D * (1u + pc.r) + kIndex(h, j) * V + tid]);
        if (tid < pc.r) sb[tid] = sigmoidF(actToF(beta[t * pc.r * pc.H + kIndex(h, tid)]));
        if (tid == 0u) {
            float g = softplusF(actToF(alpha[t * pc.H + h]) + dt[h]) * aw[h];
            if (pc.clampOn != 0u) g = clamp(g, pc.decayMin, 0.0);
            sdecay = exp(g);
        }
        barrier();
        // L2 norms of q and the r keys (one vec4 reduction; r <= 3).
        vec4 x2 = vec4(0.0);
        if (tid < D) {
            x2.x = sq[tid] * sq[tid];
            if (pc.r > 0u) x2.y = sk[0][tid] * sk[0][tid];
            if (pc.r > 1u) x2.z = sk[1][tid] * sk[1][tid];
            if (pc.r > 2u) x2.w = sk[2][tid] * sk[2][tid];
        }
        vec4 ps = subgroupAdd(x2);
        if (subgroupElect()) sred[gl_SubgroupID] = ps;
        barrier();
        vec4 ss = vec4(0.0);
        for (uint i = 0u; i < gl_NumSubgroups; ++i) ss += sred[i];
        vec4 inv = vec4(1.0) / sqrt(ss + vec4(1e-6));
        barrier();
        if (tid < D) {
            sq[tid] *= inv.x;
            if (pc.r > 0u) sk[0][tid] *= inv.y;
            if (pc.r > 1u) sk[1][tid] *= inv.z;
            if (pc.r > 2u) sk[2][tid] *= inv.w;
        }
        barrier();
        float dec = sdecay;
        for (uint j = 0u; j < pc.r; ++j) {
            if (j == 0u || pc.mut == 2u) [[unroll]] for (uint c = 0u; c < DQ; ++c) S[c] *= dec;
            float dot = 0.0;
            [[unroll]] for (uint c = 0u; c < DQ; ++c) dot = fma(S[c], sk[j][c0 + c], dot);
            dot = subgroupClusteredAdd(dot, 4u);
            float delta = (sv[j][rowc] - dot) * sb[j];
            [[unroll]] for (uint c = 0u; c < DQ; ++c) S[c] = fma(delta, sk[j][c0 + c], S[c]);
            if (pc.mut == 3u && j == 0u) {
                float rd = 0.0;
                [[unroll]] for (uint c = 0u; c < DQ; ++c) rd = fma(S[c], sq[c0 + c], rd);
                rd = subgroupClusteredAdd(rd, 4u);
                if (live && qr == 0u) o[t * pc.H * V + h * V + row] = fToAct(rd * scale);
            }
        }
        if (pc.mut != 3u) {
            float rd = 0.0;
            [[unroll]] for (uint c = 0u; c < DQ; ++c) rd = fma(S[c], sq[c0 + c], rd);
            rd = subgroupClusteredAdd(rd, 4u);
            if (live && qr == 0u) o[t * pc.H * V + h * V + row] = fToAct(rd * scale);
        }
        barrier();
    }
    if (live) [[unroll]] for (uint j = 0u; j < DQ; ++j) state[sBase + j] = S[j];
}
