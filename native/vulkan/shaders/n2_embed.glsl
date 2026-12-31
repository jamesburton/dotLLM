// Neutrino-2 token embedding (#2509): res[t, :] = RMSNorm(E[ids[t], :] (+ LoRA delta)) * gamma, with E decoded in place from the Mac container's embed.* region:
//   tier 0  nf4 g128 (row-major, even column in the low nibble)      tier 2  trellis tail (rate 7, vocab LUT, per-row f16 alpha, 4 blocks of 126 bytes)
//   tier 1  nf3 g128 (row-major LSB-first 3-bit stream)               tier 3  plain f32 rows (tokens 200000+), stored UNROTATED
// Tiers 0-2 are stored r51-rotated (e' = T e) and are read through the inverse transform (Neutrino2Vocab.EmbedRow). One 256-thread workgroup per token; the row lives in
// shared memory in F32. The region is one imported range: every entry is addressed by a byte offset relative to its start (push constants).
#include "n2_common.glsl"
#define N2_USE_R51 1
#define N2_USE_TRELLIS 1
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly  buffer BufR   { uint reg[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufIds { uint ids[]; };
layout(set = 0, binding = 2, std430) readonly  buffer BufG   { float gamma[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufY   { ACT_T yout[]; };
layout(set = 0, binding = 4, std430) readonly  buffer BufSg  { float r51sg[]; };
layout(set = 0, binding = 5, std430) readonly  buffer BufQ   { float r51q[]; };
layout(set = 0, binding = 6, std430) readonly  buffer BufLut { uint lut[]; };    // vocab_lut_i8: 1024 rows of four int8
layout(set = 0, binding = 7, std430) readonly  buffer BufTab { uint tab[]; };    // state -> code, u16 pairs
#ifdef EMB_LORA
layout(set = 0, binding = 8,  std430) readonly buffer BufA   { uint aw[]; };
layout(set = 0, binding = 9,  std430) readonly buffer BufB   { uint bw[]; };
layout(set = 0, binding = 10, std430) readonly buffer BufDId { uint dids[]; };
layout(set = 0, binding = 11, std430) readonly buffer BufDg  { uint gHalf[]; };
#endif

layout(push_constant) uniform PushConstants {
    uint H;
    uint vocab;
    float eps;
    uint k;          // r51 Q size
    uint offTier, offRow, offQ4, offS4, offQ3, offS3, offTail, offTailAl, offT0;
    float cbNorm;    // 32 / rms(vocab_lut_i8)
#ifdef EMB_LORA
    uint rank, fmt, vstride;
    float dscale;
    uint gMode;
#endif
} pc;

uint n2Byte(uint off) { return (reg[min(off >> 2u, uint(reg.length()) - 1u)] >> ((off & 3u) * 8u)) & 0xFFu; }
float f16Byte(uint off) { return unpackHalf2x16((reg[off >> 2u] >> ((off & 2u) * 8u)) & 0xFFFFu).x; }

shared float r51s[N2_R51_MAX];
#include "n2_codec.glsl"

#ifdef EMB_LORA
float loadFactor(bool fromA, uint e) {
    if (pc.fmt == 2u) return uintBitsToFloat(fromA ? aw[e] : bw[e]);
    uint w = fromA ? aw[e >> 1u] : bw[e >> 1u];
    if (pc.fmt == 0u) { vec2 h = unpackHalf2x16(w); return (e & 1u) == 0u ? h.x : h.y; }
    return uintBitsToFloat((((e & 1u) == 0u ? w : (w >> 16u)) & 0xFFFFu) << 16u);
}
#endif

void main() {
    uint tid = gl_LocalInvocationID.x, t = gl_WorkGroupID.x, H = pc.H;
    uint id = min(ids[t], pc.vocab - 1u);
    uint tier = n2Byte(pc.offTier + id);
    uint r = reg[(pc.offRow + id * 4u) >> 2u];
    if (tier == 0u) {
        for (uint k = tid; k < H; k += 256u) {
            uint code = (n2Byte(pc.offQ4 + r * (H >> 1u) + (k >> 1u)) >> ((k & 1u) * 4u)) & 15u;
            r51s[k] = N2_NF4[code] * f16Byte(pc.offS4 + (r * (H >> 7u) + (k >> 7u)) * 2u);
        }
    } else if (tier == 1u) {
        for (uint k = tid; k < H; k += 256u) {
            uint bit = (r * H + k) * 3u, b0 = pc.offQ3 + (bit >> 3u);
            uint v = n2Byte(b0) | (n2Byte(b0 + 1u) << 8u);
            r51s[k] = N2_NF3[(v >> (bit & 7u)) & 7u] * f16Byte(pc.offS3 + (r * (H >> 7u) + (k >> 7u)) * 2u);
        }
    } else if (tier == 2u) {
        uint bpr = H / 576u;
        float a = f16Byte(pc.offTailAl + r * 2u) * pc.cbNorm;
        for (uint s = tid; s < bpr * 144u; s += 256u) {
            uint b = s / 144u, st = s % 144u;
            uint boff = pc.offTail + r * bpr * 126u + b * 126u;
            uint state = n2TrellisState(boff, 7u, st);
            uint code = (tab[state >> 1u] >> ((state & 1u) * 16u)) & 0xFFFFu;
            vec4 cw = n2Codeword(lut[code & 1023u], code) * a;
            uint o = b * 576u + st * 4u;
            r51s[o] = cw.x; r51s[o + 1u] = cw.y; r51s[o + 2u] = cw.z; r51s[o + 3u] = cw.w;
        }
    } else {
        for (uint k = tid; k < H; k += 256u) r51s[k] = uintBitsToFloat(reg[(pc.offT0 + r * H * 4u + k * 4u) >> 2u]);
    }
    barrier();
    if (tier < 3u) n2R51Inverse(H, pc.k, tid);
#ifdef EMB_LORA
    uint did = min(dids[t], pc.vocab - 1u);
    for (uint k = tid; k < H; k += 256u) {
        float acc = 0.0;
        for (uint q = 0u; q < pc.rank; ++q) acc = fma(loadFactor(true, k * pc.rank + q), loadFactor(false, q * pc.vstride + did), acc);
        float v = r51s[k] + pc.dscale * acc;
        if (pc.gMode != 0u) {
            uint e = pc.gMode == 2u ? (k + 1u) % H : k;
            vec2 gh = unpackHalf2x16(gHalf[e >> 1u]);
            v *= (e & 1u) == 0u ? gh.x : gh.y;
        }
        r51s[k] = v;
    }
    barrier();
#endif
    float ss = 0.0;
    for (uint k = tid; k < H; k += 256u) { float v = r51s[k]; ss = fma(v, v, ss); }
    ss = wgSum(ss);
    float inv = 1.0 / sqrt(ss / float(H) + pc.eps);
    for (uint k = tid; k < H; k += 256u) yout[t * H + k] = fToAct(r51s[k] * inv * gamma[k]);
}
