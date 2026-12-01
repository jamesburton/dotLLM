// Issue #2094 — small-n (2..8 columns) PTQ1_0 GEMV, the verify-path sibling of matmul_ptq1_0_f32_gemv.comp.
//
//   y[c*M + m] = sum_g scale(m,g) * sum_{e in g} trit(m,g,e) * x[c*K + 128*g + e]      c = 0 .. NCOLS-1
//
// Same dispatch model, lane map and reduction tree as the one-column kernel (one workgroup per output
// row, 128 lanes striding the row's payload bytes, shared-memory tree reduce), so every column reproduces
// the one-column decode kernel's arithmetic: a verify row is then bit-identical to the plain decode step
// it stands in for (greedy identity). What changes is that each weight byte is read, and its five (or
// four) base-3 trits unpacked, ONCE and applied to all NCOLS activation columns. The weights stay packed
// in the buffer; nothing is expanded (CLAUDE.md rule 2).
//
// Layout, trit order and the "scale is LAST" caveat are documented in matmul_ptq1_0_f32_gemv.comp.
//
// Compile-time: NCOLS (2..8). x is [NCOLS, K] row-major, y is [NCOLS, M] row-major.

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0, std430) readonly  buffer BufW { uint  weight[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufX { float x[]; };
layout(set = 0, binding = 2, std430) writeonly buffer BufY { float y[]; };

layout(push_constant) uniform PushConstants {
    uint M;
    uint K;
    uint blocksPerRow;   // = K / 128
    uint rowUints;       // unused; kept for push-constant layout parity with the one-column kernel
} pc;

const uint PTQ1_GROUP_SIZE    = 128u;
const uint PTQ1_GROUP_BYTES   = 28u;
const uint PTQ1_QS_BYTES      = 24u;
const uint PTQ1_PAYLOAD_BYTES = 26u;
const uint PTQ1_SCALE_OFFSET  = 26u;

uint readByte(uint absByteOff) {
    uint u = weight[absByteOff >> 2u];
    uint shift = (absByteOff & 3u) * 8u;
    return (u >> shift) & 0xFFu;
}

float readGroupScale(uint off) {
    uint lo = readByte(off);
    uint hi = readByte(off + 1u);
    return unpackHalf2x16(lo | (hi << 8u)).x;
}

shared float partials[NCOLS][128];

void main() {
    uint m = gl_WorkGroupID.x;
    if (m >= pc.M) return;

    uint tid = gl_LocalInvocationID.x;
    uint threads = gl_WorkGroupSize.x;

    uint rowByteBase = m * (pc.blocksPerRow * PTQ1_GROUP_BYTES);
    uint totalPayloadBytes = pc.blocksPerRow * PTQ1_PAYLOAD_BYTES;

    precise float acc[NCOLS];
    for (uint c = 0u; c < NCOLS; ++c) acc[c] = 0.0;

    for (uint pb = tid; pb < totalPayloadBytes; pb += threads) {
        uint g  = pb / PTQ1_PAYLOAD_BYTES;
        uint gp = pb - g * PTQ1_PAYLOAD_BYTES;

        uint groupByteBase = rowByteBase + g * PTQ1_GROUP_BYTES;
        float scale = readGroupScale(groupByteBase + PTQ1_SCALE_OFFSET);
        uint v = readByte(groupByteBase + gp);

        uint eBase;
        uint eStride;
        uint tritCount;
        if (gp < 16u) {
            eBase = gp;                 eStride = 16u; tritCount = 5u;
        } else if (gp < PTQ1_QS_BYTES) {
            eBase = 80u + (gp - 16u);   eStride = 8u;  tritCount = 5u;
        } else {
            eBase = 120u + (gp - PTQ1_QS_BYTES); eStride = 2u; tritCount = 4u;
        }

        uint xBase = g * PTQ1_GROUP_SIZE + eBase;
        precise float part[NCOLS];
        for (uint c = 0u; c < NCOLS; ++c) part[c] = 0.0;
        for (uint n = 0u; n < tritCount; ++n) {
            float t = float(int((v * 3u) >> 8u) - 1);
            v = (v * 3u) & 0xFFu;
            uint xi = xBase + n * eStride;
            for (uint c = 0u; c < NCOLS; ++c)
                part[c] += t * x[c * pc.K + xi];
        }
        for (uint c = 0u; c < NCOLS; ++c)
            acc[c] += scale * part[c];
    }

    for (uint c = 0u; c < NCOLS; ++c) partials[c][tid] = acc[c];
    barrier();
    for (uint stride = threads >> 1u; stride > 0u; stride >>= 1u) {
        if (tid < stride)
            for (uint c = 0u; c < NCOLS; ++c)
                partials[c][tid] = partials[c][tid] + partials[c][tid + stride];
        barrier();
    }

    if (tid == 0u)
        for (uint c = 0u; c < NCOLS; ++c)
            y[c * pc.M + m] = partials[c][0];
}
