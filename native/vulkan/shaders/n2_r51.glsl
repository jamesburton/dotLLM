// Neutrino-2 r51 rotation of activation rows (#2509): y[t, :] = T x[t, :] (forward, the input transform of every quantised linear) or y[t, :] = T^T x[t, :]
// (INVERSE = 1, the embedding rows, which are stored rotated). One 256-thread workgroup per row; the row lives in shared memory in F32, the result is rounded once
// to the activation type on the store. T = (Q (x) H_m/sqrt(m)) diag(sg): sg (+-1, length n) and Q (k x k, row-major) are F32 vectors from the Mac container.
#include "n2_common.glsl"
#define N2_USE_R51 1
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint INVERSE = 0u;

layout(set = 0, binding = 0, std430) readonly  buffer BufX  { ACT_T xin[]; };
layout(set = 0, binding = 1, std430) readonly  buffer BufSg { float r51sg[]; };
layout(set = 0, binding = 2, std430) readonly  buffer BufQ  { float r51q[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufY  { ACT_T yout[]; };
layout(push_constant) uniform PushConstants {
    uint n;       // row width (2304, 1152 or 3072)
    uint k;       // Q size (9 or 3)
    uint xOff;    // element offset of row 0 of the input
    uint yOff;    // element offset of row 0 of the output
} pc;

shared float r51s[N2_R51_MAX];
#include "n2_codec.glsl"

void main() {
    uint tid = gl_LocalInvocationID.x, t = gl_WorkGroupID.x;
    uint ib = pc.xOff + t * pc.n, ob = pc.yOff + t * pc.n;
    for (uint i = tid; i < pc.n; i += 256u) r51s[i] = actToF(xin[ib + i]);
    barrier();
    if (INVERSE == 1u) n2R51Inverse(pc.n, pc.k, tid); else n2R51Forward(pc.n, pc.k, tid);
    for (uint i = tid; i < pc.n; i += 256u) yout[ob + i] = fToAct(r51s[i]);
}
