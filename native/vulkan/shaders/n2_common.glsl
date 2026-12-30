// Shared helpers of the Neutrino-2 Vulkan decoders (#2509, epic #2494). Included after `#version 450` and GL_GOOGLE_include_directive; the
// semantics are those of the CPU reference decoders (Neutrino2Codecs, docs/NEUTRINO2_FORMAT.md), which every kernel is tested against.
//
// Nothing here widens a stored tensor: weights are read in place from the container bytes and decoded in registers / shared memory.
// Activation storage follows the Inkling 2 convention (ACT_T: BF16 / F16 / F32 arm via inkling2_common.glsl); every reduction is F32.
#include "inkling2_common.glsl"

// ------------------------------------------------------------------ nf level tables (Lloyd-Max, Neutrino2Codecs.Nf{3,4,5}Levels)
const float N2_NF3[8] = float[8](-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519);
const float N2_NF4[16] = float[16](
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3881, -0.1284,
     0.1284,  0.3881,  0.6568,  0.9423,  1.2562,  1.6180,  2.0690,  2.7326);
const float N2_NF5[32] = float[32](
    -3.2604, -2.6907, -2.3173, -2.0283, -1.7868, -1.5758, -1.3859, -1.2114,
    -1.0484, -0.8942, -0.7468, -0.6046, -0.4665, -0.3312, -0.1979, -0.0659,
     0.0659,  0.1979,  0.3312,  0.4665,  0.6046,  0.7468,  0.8942,  1.0484,
     1.2114,  1.3859,  1.5758,  1.7868,  2.0283,  2.3173,  2.6907,  3.2604);

// Signed int8 of a packed uint (byte b in 0..3).
float n2S8(uint w, uint b) { return float(int(((w >> (8u * b)) & 0xFFu) ^ 0x80u) - 128); }

// f16 element `i` of a little-endian f16 array stored as uint words.
float n2F16At(uint w, uint i) { vec2 h = unpackHalf2x16(w); return (i & 1u) == 0u ? h.x : h.y; }

const uint N2_R51_MAX = 3072u;   // widest r51 row (o_proj input)
