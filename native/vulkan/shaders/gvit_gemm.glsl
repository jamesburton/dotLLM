// Muse Glimmer 1.5 vision tower (issue #2447): Y[t, m] = epi( sum_k W[m, k] * X[t, k] ), W read IN PLACE in its GGUF format (decoded inside the tile load, never expanded in
// global memory), X and Y in the 16-bit activation format (F16 by default, BF16 in the overflow fallback), F32 accumulation, one rounding on the store.
//   WT 0: Q8_0 (34-byte blocks)     1: Q4_1 (20-byte blocks)     2: BF16 rows
//   EPI 0: bias      1: gelu_erf(bias + acc)      2: Y += rs * (bias + acc) (residual stream, in place, stored scaled by rs)      3: bias, then the 2D RoPE of adjacent pairs (head 96, table [t][96] F16:
//       cos_w[24] sin_w[24] cos_h[24] sin_h[24])      4: gelu_erf(acc)      5: acc, stored as F16 in every arm (the image embeddings)
// K is a multiple of 32 (1536, 4096, 6144, 8960). Two arms with the same bindings and push constants:
//   COOPMAT: the 128 x 128 blocked cooperative-matrix tile of gemm_coopmat_blocked_main.glsl (4 subgroups of 64 lanes; the host gates on that width), F16 operands, F32 accumulator;
//   otherwise: a 64 x 64 tile of scalar F32 fma.
#extension GL_GOOGLE_include_directive : require
#include "olala_common.glsl"

layout(constant_id = 0) const uint EPI = 0u;
layout(constant_id = 1) const uint WT = 0u;
layout(constant_id = 2) const uint BF = 0u;   // bias storage: 0 F32, 1 F16, 2 BF16

layout(set = 0, binding = 0, std430) readonly buffer BufW { uint weight[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufX { uvec4 xin4[]; };
layout(set = 0, binding = 2, std430) buffer BufY { uint16_t yout[]; };
layout(set = 0, binding = 3, std430) readonly buffer BufB { uint biasw[]; };
float biasAt(uint i) {
    if (BF == 0u) return uintBitsToFloat(biasw[i]);
    uint h = (biasw[i >> 1u] >> ((i & 1u) * 16u)) & 0xFFFFu;
    return BF == 1u ? unpackHalf2x16(h).x : uintBitsToFloat(h << 16u);
}
layout(set = 0, binding = 4, std430) readonly buffer BufR { uint16_t rope[]; };

layout(push_constant) uniform PushConstants { uint M; uint K; uint T; float rs; } pc;   // rs: EPI 2 only, the residual stream's storage scale

float erfF(float x) {
    float ax = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * ax);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return x < 0.0 ? -y : y;
}
float geluF(float x) { return 0.5 * x * (1.0 + erfF(x * 0.70710678118654752440)); }

uint halfBitsRne(float f) {   // IEEE half, round to nearest even, overflow -> inf
    uint b = floatBitsToUint(f);
    uint sg = (b >> 16) & 0x8000u, a = b & 0x7fffffffu;
    if (a > 0x7f800000u) return sg | 0x7e00u;
    if (a >= 0x477ff000u) return sg | 0x7c00u;
    if (a < 0x38800000u) return sg | uint(roundEven(abs(f) * 16777216.0));
    uint r = a + 0xfffu + ((a >> 13u) & 1u);
    return sg | ((r - 0x38000000u) >> 13u);
}

// Finishes and stores the adjacent outputs m, m + 1 (m even) of token t.
void emitPair(uint t, uint m, float a0, float a1) {
    if (t >= pc.T || m >= pc.M) return;
    if (EPI <= 3u) { a0 += biasAt(m); a1 += biasAt(m + 1u); }
    uint o = t * pc.M + m;
    if (EPI == 1u || EPI == 4u) { a0 = geluF(a0); a1 = geluF(a1); }
    else if (EPI == 2u) { a0 = fma(a0, pc.rs, actToF(yout[o])); a1 = fma(a1, pc.rs, actToF(yout[o + 1u])); }
    else if (EPI == 3u) {
        uint dd = m % 96u, half_ = dd / 48u;
        uint base = t * 96u + half_ * 48u + (dd - half_ * 48u) / 2u;
        float c = unpackHalf2x16(uint(rope[base])).x, s = unpackHalf2x16(uint(rope[base + 24u])).x;
        float x0 = a0, x1 = a1;
        a0 = x0 * c - x1 * s;
        a1 = x0 * s + x1 * c;
    }
    if (EPI == 5u) { yout[o] = uint16_t(halfBitsRne(a0)); yout[o + 1u] = uint16_t(halfBitsRne(a1)); }
    else { yout[o] = fToAct(a0); yout[o + 1u] = fToAct(a1); }
}

// The eight weights [m, 32 * kb + 8 * p .. + 7] (p = 0..3) as F32.
void weights8(uint m, uint kb, uint p, out float w[8]) {
    uint nb = pc.K >> 5u;
    if (WT == 0u) {
        uint byte0 = (m * nb + kb) * 34u;
        uint sh = (byte0 & 2u) * 8u;
        float d = unpackHalf2x16(weight[byte0 >> 2u] >> sh).x;
        uint b = byte0 + 2u + p * 8u, i = b >> 2u;
        uint q0, q1;
        if ((b & 2u) == 0u) { q0 = weight[i]; q1 = weight[i + 1u]; }
        else { uint mid = weight[i + 1u]; q0 = (weight[i] >> 16u) | (mid << 16u); q1 = (mid >> 16u) | (weight[i + 2u] << 16u); }
        [[unroll]] for (uint e = 0u; e < 4u; ++e) {
            w[e] = d * float(bitfieldExtract(int(q0), int(e * 8u), 8));
            w[e + 4u] = d * float(bitfieldExtract(int(q1), int(e * 8u), 8));
        }
    } else if (WT == 1u) {
        uint i = (m * nb + kb) * 5u;
        vec2 dm = unpackHalf2x16(weight[i]);
        uint nib = (p >> 1u) * 4u;                       // elements 0..15: low nibbles; 16..31: high nibbles of the same 16 bytes
        uint q0 = weight[i + 1u + (p & 1u) * 2u] >> nib, q1 = weight[i + 2u + (p & 1u) * 2u] >> nib;
        [[unroll]] for (uint e = 0u; e < 4u; ++e) {
            w[e] = dm.x * float((q0 >> (e * 8u)) & 0xFu) + dm.y;
            w[e + 4u] = dm.x * float((q1 >> (e * 8u)) & 0xFu) + dm.y;
        }
    } else {
        uint i = (m * pc.K + kb * 32u + p * 8u) >> 1u;
        [[unroll]] for (uint e = 0u; e < 4u; ++e) { uint v = weight[i + e]; w[e * 2u] = bf16Lo(v); w[e * 2u + 1u] = bf16Hi(v); }
    }
}

#ifdef COOPMAT
#define BM 128
#define BN 128
#define WM 64
#define WN 64
#define NSG 4
#define WAVE 64
#include "gemm_coopmat_blocked_decl.glsl"

void stageA(uint ch) {
    uint row = g_tid >> 1u, lane = g_tid & 1u;             // two lanes per weight row, 16 weights each
    uint m = g_mBase + row;
    [[unroll]] for (uint h = 0u; h < 2u; ++h) {
        uint p = lane * 2u + h, so = row * STRIDE + p * 8u;
        float w[8];
        if (m < pc.M) weights8(m, ch, p, w);
        else [[unroll]] for (uint e = 0u; e < 8u; ++e) w[e] = 0.0;
        [[unroll]] for (uint e = 0u; e < 8u; ++e) sharedA[so + e] = float16_t(w[e]);
    }
}

void stageB(uint ch) {
    uint row = g_tid >> 1u, lane = g_tid & 1u;             // two lanes per token row, 16 activations each
    uint t = g_tBase + row;
    [[unroll]] for (uint h = 0u; h < 2u; ++h) {
        uint p = lane * 2u + h, so = row * STRIDE + p * 8u;
        uvec4 u = t < pc.T ? xin4[(t * pc.K + ch * 32u + p * 8u) >> 3u] : uvec4(0u);
        [[unroll]] for (uint e = 0u; e < 4u; ++e) { sharedB[so + e * 2u] = float16_t(actWordLo(u[e])); sharedB[so + e * 2u + 1u] = float16_t(actWordHi(u[e])); }
    }
}

void main() {
    g_mBase = gl_WorkGroupID.x * BM; g_tBase = gl_WorkGroupID.y * BN; g_tid = gl_LocalInvocationID.x;
    uint warp_r = gl_SubgroupID % SG_ROWS, warp_c = gl_SubgroupID / SG_ROWS;
    coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> sums[CMS_PER_ROW * CMS_PER_COL];
    [[unroll]] for (uint i = 0u; i < CMS_PER_ROW * CMS_PER_COL; i++) sums[i] = coopmat<float, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator>(0.0);

    uint chunks = pc.K >> 5u;
    for (uint ch = 0u; ch < chunks; ch++) {
        stageB(ch);
        stageA(ch);
        barrier();
        memoryBarrierShared();
        [[unroll]] for (uint i = 0u; i < BK; i += TK) {
            [[unroll]] for (uint r = 0u; r < CMS_PER_ROW; r++) {
                coopmat<float16_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> a;
                coopMatLoad(a, sharedA, (warp_r * WM + r * TM) * STRIDE + i, STRIDE, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint c = 0u; c < CMS_PER_COL; c++) {
                    coopmat<float16_t, gl_ScopeSubgroup, TK, TN, gl_MatrixUseB> b;
                    coopMatLoad(b, sharedB, (warp_c * WN + c * TN) * STRIDE + i, STRIDE, gl_CooperativeMatrixLayoutColumnMajor);
                    sums[c * CMS_PER_ROW + r] = coopMatMulAdd(a, b, sums[c * CMS_PER_ROW + r]);
                }
            }
        }
        barrier();
    }
    // Epilogue: one 16 x 16 fragment per subgroup at a time through shared memory, finished by the whole workgroup. The owner of an element is derived from its flat index, never from a
    // per-lane subgroup builtin (see the store notes in gemm_coopmat_blocked_main.glsl).
    [[unroll]] for (uint r = 0u; r < CMS_PER_ROW; r++) {
        [[unroll]] for (uint c = 0u; c < CMS_PER_COL; c++) {
            coopMatStore(sums[c * CMS_PER_ROW + r], storeStage, gl_SubgroupID * TM * TN, TM, gl_CooperativeMatrixLayoutColumnMajor);
            barrier();
            memoryBarrierShared();
            for (uint pr = g_tid; pr < NSG * TM * TN / 2u; pr += BLOCK_SIZE) {
                uint z = pr * 2u, sg = z / (TM * TN), zz = z % (TM * TN);
                emitPair(g_tBase + (sg / SG_ROWS) * WN + c * TN + zz / TM, g_mBase + (sg % SG_ROWS) * WM + r * TM + zz % TM, storeStage[z], storeStage[z + 1u]);
            }
            barrier();
        }
    }
}
#else
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
shared vec4 sW[32][16];
shared vec4 sX[32][16];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint m0 = gl_WorkGroupID.x * 64u, t0 = gl_WorkGroupID.y * 64u;
    uint tx = tid & 15u, ty = tid >> 4u, lr = tid >> 2u, lp = tid & 3u;   // 4 x 4 register tile; load row and 8-element part
    float acc[4][4];
    [[unroll]] for (int i = 0; i < 4; ++i) [[unroll]] for (int j = 0; j < 4; ++j) acc[i][j] = 0.0;
    uint m = m0 + lr, t = t0 + lr, chunks = pc.K >> 5u;
    for (uint kb = 0u; kb < chunks; ++kb) {
        float w[8];
        if (m < pc.M) weights8(m, kb, lp, w);
        else [[unroll]] for (uint e = 0u; e < 8u; ++e) w[e] = 0.0;
        uvec4 u = t < pc.T ? xin4[(t * pc.K + kb * 32u + lp * 8u) >> 3u] : uvec4(0u);
        uint kk = lp * 8u;
        [[unroll]] for (uint e = 0u; e < 8u; ++e) sW[kk + e][lr >> 2u][lr & 3u] = w[e];
        [[unroll]] for (uint e = 0u; e < 4u; ++e) { sX[kk + e * 2u][lr >> 2u][lr & 3u] = actWordLo(u[e]); sX[kk + e * 2u + 1u][lr >> 2u][lr & 3u] = actWordHi(u[e]); }
        barrier();
        for (uint k = 0u; k < 32u; ++k) {
            vec4 wv = sW[k][tx], xv = sX[k][ty];
            [[unroll]] for (int i = 0; i < 4; ++i) [[unroll]] for (int j = 0; j < 4; ++j) acc[i][j] = fma(xv[i], wv[j], acc[i][j]);
        }
        barrier();
    }
    [[unroll]] for (uint i = 0u; i < 4u; ++i) {
        emitPair(t0 + ty * 4u + i, m0 + tx * 4u, acc[i][0], acc[i][1]);
        emitPair(t0 + ty * 4u + i, m0 + tx * 4u + 2u, acc[i][2], acc[i][3]);
    }
}
#endif
