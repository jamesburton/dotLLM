// nemochonk token embedding (#2493): Q8_0 table rows read in place, written to all three hyper-connection streams ([3][T][H], ACT_T).
// One 256-lane workgroup per token. Value = fp16 d * int8 q (Dequantize Q8_0).
#include "nemochonk_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly  buffer BufW   { uint weight[]; };   // Q8_0 [V][H]
layout(set = 0, binding = 1, std430) readonly  buffer BufIds { uint ids[]; };
layout(set = 0, binding = 2, std430) writeonly buffer BufS   { ACT_T st[]; };      // [3][T][H]
layout(push_constant) uniform PushConstants { uint H; uint T; } pc;
uint readU16(uint idx16) { uint w = weight[idx16 >> 1u]; return ((idx16 & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u); }
void main() {
    uint t = gl_WorkGroupID.x;
    uint id = ids[t];
    uint bpr = pc.H >> 5u;
    uint base16 = id * bpr * 17u;
    uint plane = pc.T * pc.H;
    for (uint k = gl_LocalInvocationID.x; k < pc.H; k += 256u) {
        uint b16 = base16 + (k >> 5u) * 17u;
        uint j = k & 31u;
        float d = unpackHalf2x16(readU16(b16)).x;
        uint u = readU16(b16 + 1u + (j >> 1u));
        uint b = (j & 1u) == 0u ? (u & 0xFFu) : (u >> 8u);
        float v = d * float(int(b ^ 0x80u) - 128);
        ACT_T a = fToAct(v);
        uint o = t * pc.H + k;
        st[o] = a; st[plane + o] = a; st[2u * plane + o] = a;
    }
}
