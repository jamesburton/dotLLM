// nemochonk in-place activation (#2505): the epilogue of the dense-prefill coopmat GEMM path, y = act(y) over n elements (the GEMV fuses it before its store).
//   mode 3: the clamped relu^2 relu(16 tanh(x / 16))^2 (olala_common ncReluClampSq); mode 1: plain relu^2 (the NoReluClamp mutant's form).
// Dispatch: 256 lanes, 2-D (gid.x + gid.y * 65535 * 256).
#define NC_RELU_CLAMP 1
#include "olala_common.glsl"
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) buffer BufY { ACT_T y[]; };
layout(push_constant) uniform PushConstants { uint n; uint mode; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * 65535u * 256u;
    if (i >= pc.n) return;
    float v = actToF(y[i]);
    if (pc.mode == 3u) v = ncReluClampSq(v);
    else { float r = max(v, 0.0); v = r * r; }
    y[i] = fToAct(v);
}
