// nemochonk routed-expert MXFP4 GEMV for decode and small row counts (#2517), F16 activations only. Replaces olala_moe_up / olala_moe_down (WT_MXFP4) on the F16 arm.
// Why: the olala bodies run one 64-lane workgroup per output row with four lanes per 32-weight block, each reading its nibbles through funnel-shifted 32-bit loads and the
// activation through scalar 16-bit loads, then a barrier reduce per row (and, for down, per slot): ~100-140 GB/s of the ~215 GB/s the device streams (#2517 stage profile).
// Here one LANE owns one whole block: five 32-bit weight loads (the 17 bytes of a block are not 4-byte aligned) and four 16-byte activation loads feed 32 FMAs, so a
// row of 24 (up) or 128 (down) blocks is spread over the lanes with no per-row barrier. The F32 per-block product d * dot is stored to shared memory (a workgroup scratch,
// not a tensor) and summed in a fixed block order, so the result is deterministic for a given RPW.
//   up   (NC_MXD_UP):   h[p, m]  = ncReluClampSq( sum_k Wup[sel[p], m, k] * x0[p / topk, k] )       dispatch (ff / RPW, T * topk)
//   down (default):     out[t, m] = sum_s selw[t, s] * sum_k Wdown[sel[t, s], m, k] * h[t * topk + s, k]   dispatch (N / RPW, T)
// One workgroup handles RPW consecutive rows of one (token, slot) pair (up) or token (down); the host guarantees rows % RPW == 0 and RPW * (K / 32) <= 1024.
// Value decode as olala_wdot.glsl WT_MXFP4: kvalues[nibble] * 2^(e - 127) / 2, low nibble of q byte i -> element i, high nibble -> element i + 16.
// MX_MUT (TEST-ONLY mutant): 1 swaps the nibble roles, 2 reads the scale one exponent too high, 3 drops the last block of every row, 4 ignores the routing weights (down),
// 5 treats every block as 4-byte aligned (no funnel shift), 0 in production.
#include "olala_common.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint RPW = 1u;
layout(constant_id = 6) const uint DBG_LOW = 0u;   // TEST-ONLY: 1 (down kernels) stores the LOW 16 bits of the F32 sum instead of the F16 result, so a test sees F32-level drift that the F16 store rounds away
layout(constant_id = 7) const uint MX_MUT = 0u;

layout(set = 0, binding = 0, std430) readonly  buffer BufW    { uint weight[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufX    { uvec4 xin8[]; };     // F16 activations, 8 per uvec4
layout(set = 0, binding = 2, std430) writeonly buffer BufY    { ACT_T yout[]; };
layout(set = 0, binding = 3, std430) readonly  buffer BufSel  { uint sel[]; };
#ifndef NC_MXD_UP
layout(set = 0, binding = 4, std430) readonly  buffer BufSelW { ACT_T selw[]; };
#endif

layout(push_constant) uniform PushConstants {
    uint rows;    // up: ff, down: N (rows per expert)
    uint K;       // up: latent width, down: ff
    uint topk;
    uint noClamp; // up only: TEST-ONLY mutant, 1 = plain relu^2 (the down kernel ignores it)
} pc;

const float MX_KV[16] = float[16](0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);
float mxE8m0Half(uint e) {
    if (MX_MUT == 2u) e += 1u;
    uint bits = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23);
    return uintBitsToFloat(bits);
}
// Bytes [0, 3] .. of the block at byte offset `off`, as four little-endian words W0..W3 plus the 17th byte in W4's low byte (funnel shifts of five covering words).
uint fun(uint a, uint b, uint sh) { return (a >> sh) | ((b << 1u) << (31u - sh)); }

shared float part[1024];
shared uint sSel[16];
shared float sW[16];   // the token's routing weights (down; topk <= 16)

// d * dot(block) for block `blk` of row `row` against the activation row starting at element xBase (a multiple of 8).
float blockDot(uint rowByte, uint blk, uint xBase) {
    uint off = rowByte + blk * 17u;
    uint wi = off >> 2u, sh = (off & 3u) * 8u;
    if (MX_MUT == 5u) sh = 0u;
    uint w0 = weight[wi], w1 = weight[wi + 1u], w2 = weight[wi + 2u], w3 = weight[wi + 3u], w4 = weight[wi + 4u];
    uint W0 = fun(w0, w1, sh), W1 = fun(w1, w2, sh), W2 = fun(w2, w3, sh), W3 = fun(w3, w4, sh), W4 = w4 >> sh;
    float d = mxE8m0Half(W0 & 0xFFu);
    uint q[4] = uint[4]((W0 >> 8u) | (W1 << 24u), (W1 >> 8u) | (W2 << 24u), (W2 >> 8u) | (W3 << 24u), (W3 >> 8u) | (W4 << 24u));
    uint xb = (xBase + blk * 32u) >> 3u;
    uvec4 xa = xin8[xb], xb1 = xin8[xb + 1u], xc = xin8[xb + 2u], xd = xin8[xb + 3u];
    float xs[32];
    xs[0] = actWordLo(xa.x); xs[1] = actWordHi(xa.x); xs[2] = actWordLo(xa.y); xs[3] = actWordHi(xa.y);
    xs[4] = actWordLo(xa.z); xs[5] = actWordHi(xa.z); xs[6] = actWordLo(xa.w); xs[7] = actWordHi(xa.w);
    xs[8] = actWordLo(xb1.x); xs[9] = actWordHi(xb1.x); xs[10] = actWordLo(xb1.y); xs[11] = actWordHi(xb1.y);
    xs[12] = actWordLo(xb1.z); xs[13] = actWordHi(xb1.z); xs[14] = actWordLo(xb1.w); xs[15] = actWordHi(xb1.w);
    xs[16] = actWordLo(xc.x); xs[17] = actWordHi(xc.x); xs[18] = actWordLo(xc.y); xs[19] = actWordHi(xc.y);
    xs[20] = actWordLo(xc.z); xs[21] = actWordHi(xc.z); xs[22] = actWordLo(xc.w); xs[23] = actWordHi(xc.w);
    xs[24] = actWordLo(xd.x); xs[25] = actWordHi(xd.x); xs[26] = actWordLo(xd.y); xs[27] = actWordHi(xd.y);
    xs[28] = actWordLo(xd.z); xs[29] = actWordHi(xd.z); xs[30] = actWordLo(xd.w); xs[31] = actWordHi(xd.w);
    float dq = 0.0;
    [[unroll]] for (uint s = 0u; s < 4u; ++s) {
        uint v = q[s];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            uint nib = (v >> (8u * i)) & 0xFFu;
            float lo = MX_KV[nib & 0xFu], hi = MX_KV[nib >> 4u];
            if (MX_MUT == 1u) { float t = lo; lo = hi; hi = t; }
            dq = fma(lo, xs[4u * s + i], dq);
            dq = fma(hi, xs[16u + 4u * s + i], dq);
        }
    }
    return d * dq;
}

#ifdef NC_MXD_DOWNR
// Expert-grouped batched decode (#2575). The activation block is loaded ONCE (loadAct) and reused for DR weight rows (wDot): the same 32 fmas in the same order as blockDot, so
// every output element is bit-identical to the single-row kernel; only the activation traffic (four 16-byte loads per 17 weight bytes) is shared across rows.
void loadAct(uint blk, uint xBase, out float xs[32]) {
    uint xb = (xBase + blk * 32u) >> 3u;
    uvec4 xa = xin8[xb], xb1 = xin8[xb + 1u], xc = xin8[xb + 2u], xd = xin8[xb + 3u];
    xs[0] = actWordLo(xa.x); xs[1] = actWordHi(xa.x); xs[2] = actWordLo(xa.y); xs[3] = actWordHi(xa.y);
    xs[4] = actWordLo(xa.z); xs[5] = actWordHi(xa.z); xs[6] = actWordLo(xa.w); xs[7] = actWordHi(xa.w);
    xs[8] = actWordLo(xb1.x); xs[9] = actWordHi(xb1.x); xs[10] = actWordLo(xb1.y); xs[11] = actWordHi(xb1.y);
    xs[12] = actWordLo(xb1.z); xs[13] = actWordHi(xb1.z); xs[14] = actWordLo(xb1.w); xs[15] = actWordHi(xb1.w);
    xs[16] = actWordLo(xc.x); xs[17] = actWordHi(xc.x); xs[18] = actWordLo(xc.y); xs[19] = actWordHi(xc.y);
    xs[20] = actWordLo(xc.z); xs[21] = actWordHi(xc.z); xs[22] = actWordLo(xc.w); xs[23] = actWordHi(xc.w);
    xs[24] = actWordLo(xd.x); xs[25] = actWordHi(xd.x); xs[26] = actWordLo(xd.y); xs[27] = actWordHi(xd.y);
    xs[28] = actWordLo(xd.z); xs[29] = actWordHi(xd.z); xs[30] = actWordLo(xd.w); xs[31] = actWordHi(xd.w);
}
float wDot(uint rowByte, uint blk, const float xs[32]) {
    uint off = rowByte + blk * 17u;
    uint wi = off >> 2u, sh = (off & 3u) * 8u;
    if (MX_MUT == 5u) sh = 0u;
    uint w0 = weight[wi], w1 = weight[wi + 1u], w2 = weight[wi + 2u], w3 = weight[wi + 3u], w4 = weight[wi + 4u];
    uint W0 = fun(w0, w1, sh), W1 = fun(w1, w2, sh), W2 = fun(w2, w3, sh), W3 = fun(w3, w4, sh), W4 = w4 >> sh;
    float d = mxE8m0Half(W0 & 0xFFu);
    uint q[4] = uint[4]((W0 >> 8u) | (W1 << 24u), (W1 >> 8u) | (W2 << 24u), (W2 >> 8u) | (W3 << 24u), (W3 >> 8u) | (W4 << 24u));
    float dq = 0.0;
    [[unroll]] for (uint s = 0u; s < 4u; ++s) {
        uint v = q[s];
        [[unroll]] for (uint i = 0u; i < 4u; ++i) {
            uint nib = (v >> (8u * i)) & 0xFFu;
            float lo = MX_KV[nib & 0xFu], hi = MX_KV[nib >> 4u];
            if (MX_MUT == 1u) { float t = lo; lo = hi; hi = t; }
            dq = fma(lo, xs[4u * s + i], dq);
            dq = fma(hi, xs[16u + 4u * s + i], dq);
        }
    }
    return d * dq;
}
#define DR 4u
#endif

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint bpr = pc.K >> 5u;
    uint tasks = RPW * bpr;
    uint m0 = gl_WorkGroupID.x * RPW;
#ifdef NC_MXD_UP
    uint p = gl_WorkGroupID.y;
    uint e = sel[p];
    uint xBase = (p / pc.topk) * pc.K;
    for (uint t = lane; t < tasks; t += 64u) {
        uint r = t / bpr, blk = t - r * bpr;
        part[t] = (MX_MUT == 3u && blk == bpr - 1u) ? 0.0 : blockDot((e * pc.rows + m0 + r) * bpr * 17u, blk, xBase);
    }
    barrier();
    if (lane < RPW) {
        float acc = 0.0;
        for (uint b = 0u; b < bpr; ++b) acc += part[lane * bpr + b];
        float r = max(acc, 0.0);
        yout[p * pc.rows + m0 + lane] = fToAct(pc.noClamp != 0u ? r * r : ncReluClampSq(acc));
    }
#elif defined(NC_MXD_DOWNR)
    // Down, DR output rows per workgroup (#2575): the per-row arithmetic is the single-row down kernel's, operation for operation (same (slot, block) task -> lane map, four tasks per
    // step summed ((v0 + v1) + (v2 + v3)) into one accumulator per lane, subgroupAdd, then the subgroup partials in order); the rows of the group only share the activation loads.
    // MX_MUT 6 (TEST-ONLY): row 1 of the group reads the expert of slot (s + 1) mod topk; 7: the lane sum of row 2 is reversed over the tasks (a changed reduction order).
    uint tk = gl_WorkGroupID.y;
    m0 = gl_WorkGroupID.x * DR;
    if (lane < pc.topk) { uint p = tk * pc.topk + lane; sSel[lane] = sel[p]; sW[lane] = actToF(selw[p]); }
    barrier();
    uint total = pc.topk * bpr;
    float acc[DR];
    [[unroll]] for (uint r = 0u; r < DR; ++r) acc[r] = 0.0;
    for (uint t0 = lane; t0 < total; t0 += 256u) {
        float v[4][DR];
        [[unroll]] for (uint j = 0u; j < 4u; ++j) {
            uint t = t0 + 64u * j;
            [[unroll]] for (uint r = 0u; r < DR; ++r) v[j][r] = 0.0;
            if (t < total && !(MX_MUT == 3u && (t % bpr) == bpr - 1u)) {
                uint s = t / bpr, blk = t - s * bpr;
                float xs[32];
                loadAct(blk, (tk * pc.topk + s) * pc.K, xs);
                [[unroll]] for (uint r = 0u; r < DR; ++r) {
                    uint se = (MX_MUT == 6u && r == 1u) ? (s + 1u) % pc.topk : s;
                    v[j][r] = sW[s] * wDot((sSel[se] * pc.rows + m0 + r) * bpr * 17u, blk, xs);
                }
            }
        }
        [[unroll]] for (uint r = 0u; r < DR; ++r) {
            if (MX_MUT == 7u && r == 2u) acc[r] += (v[3][r] + v[2][r]) + (v[1][r] + v[0][r]);
            else acc[r] += (v[0][r] + v[1][r]) + (v[2][r] + v[3][r]);
        }
    }
    [[unroll]] for (uint r = 0u; r < DR; ++r) {
        float a = subgroupAdd(acc[r]);
        if (subgroupElect()) part[r * 16u + gl_SubgroupID] = a;
    }
    barrier();
    if (lane < DR) {
        float tot = 0.0;
        for (uint i = 0u; i < gl_NumSubgroups; ++i) tot += part[lane * 16u + i];
        yout[tk * pc.rows + m0 + lane] = (DBG_LOW != 0u) ? uint16_t(floatBitsToUint(tot) & 0xFFFFu) : fToAct(tot);
    }
#else
    // Down: one row per workgroup (RPW is ignored; the host passes 1). The (slot, block) pairs of the row are one flat task list spread over the lanes, four tasks per step so
    // their weight / activation loads are in flight together, and every lane keeps ONE weighted accumulator: sum_s w_s * d * dot is formed per lane and reduced once at the end
    // (the olala body reduced per slot, with a barrier each).
    uint tk = gl_WorkGroupID.y;
    uint m = gl_WorkGroupID.x;
    if (lane < pc.topk) { uint p = tk * pc.topk + lane; sSel[lane] = sel[p]; sW[lane] = MX_MUT == 4u ? 1.0 : actToF(selw[p]); }
    barrier();
    uint total = pc.topk * bpr;
    float acc = 0.0;
    for (uint t0 = lane; t0 < total; t0 += 256u) {
        float v[4];
        [[unroll]] for (uint j = 0u; j < 4u; ++j) {
            uint t = t0 + 64u * j;
            v[j] = 0.0;
            if (t < total && !(MX_MUT == 3u && (t % bpr) == bpr - 1u)) {
                uint s = t / bpr, blk = t - s * bpr;
                v[j] = sW[s] * blockDot((sSel[s] * pc.rows + m) * bpr * 17u, blk, (tk * pc.topk + s) * pc.K);
            }
        }
        acc += (v[0] + v[1]) + (v[2] + v[3]);
    }
    acc = subgroupAdd(acc);
    if (subgroupElect()) part[gl_SubgroupID] = acc;
    barrier();
    if (lane == 0u) {
        float tot = 0.0;
        for (uint i = 0u; i < gl_NumSubgroups; ++i) tot += part[i];
        yout[tk * pc.rows + m] = (DBG_LOW != 0u) ? uint16_t(floatBitsToUint(tot) & 0xFFFFu) : fToAct(tot);
    }
#endif
}
