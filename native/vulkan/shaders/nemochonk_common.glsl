// Shared helpers of the nemochonk (Mistral 5 Nano) Vulkan kernels (#2493). Included after `#version 450` and the include extension.
// Activation storage follows olala_common.glsl (ACT_T: F16 with ACT_F16, F32 with ACT_F32 = the reference control arm, else BF16); every kernel
// accumulates and reduces in F32 registers / shared memory and rounds to ACT_T once on store. K/V and indexer-key caches are always F16; the SSM
// conv and recurrent state are F32 (the existing GDN/SSM policy, #1144).
#include "olala_common.glsl"

// Workgroup reductions (any subgroup size; every invocation of the workgroup must call them, in uniform control flow).
shared float ncRed[64];
float ncWgSum(float v) {
    float s = subgroupAdd(v);
    if (subgroupElect()) ncRed[gl_SubgroupID] = s;
    barrier();
    float tot = 0.0;
    for (uint i = 0u; i < gl_NumSubgroups; i++) tot += ncRed[i];
    barrier();
    return tot;
}
float ncWgMax(float v) {
    float s = subgroupMax(v);
    if (subgroupElect()) ncRed[gl_SubgroupID] = s;
    barrier();
    float m = -3.4e38;
    for (uint i = 0u; i < gl_NumSubgroups; i++) m = max(m, ncRed[i]);
    barrier();
    return m;
}
uint ncF16(float v) { return f16BitsRne(v); }
