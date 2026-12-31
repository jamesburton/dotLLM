// Trellis (hyb_l16_tb) expert row dot, shared by the Neutrino-2 MoE kernels (#2509). Included after the includer declared:
//   readonly buffer BufR   { uint reg[]; }      the (layer, kind) range: f16 alpha [128, rows] first, then the p_r4 .. p_r8 payloads back to back
//   readonly buffer BufEt  { uvec2 etab[]; }    per expert: x = byte offset of its payload inside reg, y = rate (4..8 bits per 4-weight step)
//   readonly buffer BufLut { uint lut[]; }      exp_lut_i8: 1024 rows of four int8
//   readonly buffer BufTab { uint tab[]; }      the measured state -> code table (u16 pairs, neutrino2-trellis-code.bin)
//   vec4 xLoad4(uint i)                         activations x[i .. i+3] (i % 4 == 0)
// and `float cbNorm` (32 / rms(lut)). One 64-lane workgroup per row: lanes stride over the 4-weight steps of the row's blocks; the dot is F32.
uint n2Byte(uint off) { return (reg[min(off >> 2u, uint(reg.length()) - 1u)] >> ((off & 3u) * 8u)) & 0xFFu; }
#include "n2_codec.glsl"

// sum_k W[e, row, k] x[xBase + k] for one expert row (every lane receives the total). rowsPerExpert indexes the alpha table.
float n2TrellisRowDot(uint e, uint row, uint rowsPerExpert, uint K, uint xBase, uint lane, float cbNorm) {
    uvec2 et = etab[e];
    uint rate = et.y, bb = 18u * rate, bpr = K / 576u;
    uint payOff = et.x + row * bpr * bb;
    float acc = 0.0;
    for (uint s = lane; s < bpr * 144u; s += 64u) {
        uint b = s / 144u, t = s - b * 144u;
        uint state = n2TrellisState(payOff + b * bb, rate, t);
        uint code = (tab[state >> 1u] >> ((state & 1u) * 16u)) & 0xFFFFu;
        vec4 cw = n2Codeword(lut[code & 1023u], code);
        vec4 x = xLoad4(xBase + b * 576u + t * 4u);
        acc = fma(cw.x, x.x, acc); acc = fma(cw.y, x.y, acc); acc = fma(cw.z, x.z, acc); acc = fma(cw.w, x.w, acc);
    }
    acc = wgSum(acc);
    uint ai = e * rowsPerExpert + row;
    float alpha = n2F16At(reg[ai >> 1u], ai);
    return acc * (alpha * cbNorm);
}
