// Trellis / r51 codec functions of the Neutrino-2 Vulkan decoders (#2509). Included AFTER the includer declared what they read:
//   N2_USE_TRELLIS: `uint n2Byte(uint off)`;   N2_USE_R51: `shared float r51s[N2_R51_MAX]`, `readonly buffer { float r51sg[]; }`, `readonly buffer { float r51q[]; }`.
#ifdef N2_USE_TRELLIS
// ------------------------------------------------------------------ trellis (hyb_l16_tb): bit windows, state -> code table, codeword
// `n2Byte(off)` must be provided by the includer: byte `off` of the buffer the trellis blocks live in (clamped to the buffer).

// `len` (<= 16) bits MSB-first starting at bit `pos` of the byte stream at byte offset `boff`.
uint n2Bits(uint boff, uint pos, uint len) {
    uint b0 = boff + (pos >> 3u);
    uint v = (n2Byte(b0) << 16u) | (n2Byte(b0 + 1u) << 8u) | n2Byte(b0 + 2u);
    uint sh = 24u - (pos & 7u) - len;
    return (v >> sh) & ((1u << len) - 1u);
}

// The 16-bit state of step t of a block of 144 steps: the cyclic window that ENDS at bit (t+1)*rate of the 144*rate-bit stream, first bit most significant.
uint n2TrellisState(uint boff, uint rate, uint t) {
    uint end = (t + 1u) * rate;
    if (end >= 16u) return n2Bits(boff, end - 16u, 16u);
    uint nHi = 16u - end;                       // the first nHi bits of the state are the LAST bits of the block (tail-biting)
    uint hi = n2Bits(boff, 144u * rate - nHi, nHi);
    uint lo = n2Bits(boff, 0u, end);
    return (hi << end) | lo;
}

// Codeword of a 16-bit code from the 1024x4 int8 LUT rows (lutw = the row's four int8 as one uint): j = code & 1023 selects the row, sign bit (3 - e)
// negates element e, r = code >> 14 rotates left by r elements; the result is divided by 32 (the unit-RMS factor is applied once per row by the caller).
vec4 n2Codeword(uint lutw, uint code) {
    uint sg = (code >> 10u) & 15u, r = code >> 14u;
    vec4 v;
    v.x = n2S8(lutw, (0u + r) & 3u);
    v.y = n2S8(lutw, (1u + r) & 3u);
    v.z = n2S8(lutw, (2u + r) & 3u);
    v.w = n2S8(lutw, (3u + r) & 3u);
    v *= (1.0 / 32.0);
    if ((sg & 8u) != 0u) v.x = -v.x;
    if ((sg & 4u) != 0u) v.y = -v.y;
    if ((sg & 2u) != 0u) v.z = -v.z;
    if ((sg & 1u) != 0u) v.w = -v.w;
    return v;
}

#endif

#ifdef N2_USE_R51
// ------------------------------------------------------------------ r51 rotation on a row held in shared memory
// Forward: x <- (Q (x) H_m/sqrt(m)) diag(sg) x ; inverse: x <- diag(sg) (Q^T (x) H_m/sqrt(m)) x   (Neutrino2Codecs.ApplyR51 / ApplyR51Inverse).
// The includer declares `shared float r51s[N2_R51_MAX]` (N <= N2_R51_MAX), `readonly buffer { float r51sg[]; }`, `readonly buffer { float r51q[]; }` and a 256-thread group.

// Q (or Q^T) mix across the k blocks, with the 1/sqrt(m) of the Hadamard folded in. Reads all of r51s, then writes all of r51s.
void n2QMix(uint n, uint k, uint tid, bool transpose) {
    uint m = n / k;
    float inv = inversesqrt(float(m));
    float tmp[12];   // n / 256 <= 12
    uint c = 0u;
    for (uint o = tid; o < n; o += 256u, ++c) {
        uint a = o / m, b = o % m;
        float s = 0.0;
        for (uint j = 0u; j < k; ++j) s = fma(transpose ? r51q[j * k + a] : r51q[a * k + j], r51s[j * m + b], s);
        tmp[c] = s * inv;
    }
    barrier();
    c = 0u;
    for (uint o = tid; o < n; o += 256u, ++c) r51s[o] = tmp[c];
    barrier();
}

// Forward r51 of a row already loaded into r51s (before the sign multiply).
void n2R51Forward(uint n, uint k, uint tid) {
    for (uint i = tid; i < n; i += 256u) r51s[i] *= r51sg[i];
    barrier();
    // FWHT of every block WITHOUT its own 1/sqrt(m): the factor is folded into the Q mix below (same product).
    for (uint h = 1u; h < (n / k); h <<= 1u) {
        uint m = n / k;
        for (uint idx = tid; idx < (n >> 1u); idx += 256u) {
            uint a = idx / (m >> 1u), j = idx % (m >> 1u);
            uint p = a * m + (j / h) * (2u * h) + (j % h), q = p + h;
            float u = r51s[p], v = r51s[q];
            r51s[p] = u + v; r51s[q] = u - v;
        }
        barrier();
    }
    n2QMix(n, k, tid, false);
}

// Inverse r51 of a row in r51s: Q^T mix, FWHT, sign multiply (the Hadamard scale is folded into the mix).
void n2R51Inverse(uint n, uint k, uint tid) {
    n2QMix(n, k, tid, true);
    uint m = n / k;
    for (uint h = 1u; h < m; h <<= 1u) {
        for (uint idx = tid; idx < (n >> 1u); idx += 256u) {
            uint a = idx / (m >> 1u), j = idx % (m >> 1u);
            uint p = a * m + (j / h) * (2u * h) + (j % h), q = p + h;
            float u = r51s[p], v = r51s[q];
            r51s[p] = u + v; r51s[q] = u - v;
        }
        barrier();
    }
    for (uint i = tid; i < n; i += 256u) r51s[i] *= r51sg[i];
    barrier();
}
#endif
