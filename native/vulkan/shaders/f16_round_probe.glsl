// Body of the F32 -> F16 rounding-mode probe (#2246); see f16_round_probe.comp / f16_round_probe_rte.comp. Test-only kernels.
// For input word i (4 consecutive words form a vec4 group) every conversion path we use in the shaders is exercised on the same F32 value, so the host
// can classify each path as RNE (round to nearest even), RTZ (toward zero) or other against a CPU reference (F16RoundingProbeTests).
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#define F16_RNE_TYPES
#include "f16_rne.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) readonly buffer BufIn   { uint inBits[]; };
layout(set = 0, binding = 1, std430) writeonly buffer BufScalar { float16_t outScalar[]; };   // float16_t(x)
layout(set = 0, binding = 2, std430) writeonly buffer BufVec4   { f16vec4  outVec4[]; };      // f16vec4(vec4)
layout(set = 0, binding = 3, std430) writeonly buffer BufVec2   { f16vec2  outVec2[]; };      // f16vec2(vec2)  (two per vec4 group)
layout(set = 0, binding = 4, std430) writeonly buffer BufPack   { uint outPack[]; };          // packHalf2x16(vec2): two words per pair
layout(set = 0, binding = 5, std430) writeonly buffer BufBits   { uint outBitsReg[]; };       // X(float16_t(x))), register convert
layout(set = 0, binding = 6, std430) writeonly buffer BufHelper { float16_t outHelper[]; };   // f32ToF16Rne(x)
layout(set = 0, binding = 7, std430) writeonly buffer BufHelp4  { f16vec4  outHelper4[]; };   // f32ToF16Rne(vec4)
layout(set = 0, binding = 8, std430) writeonly buffer BufPackRne { uint outPackRne[]; };        // packHalf2x16Rne(vec2)
layout(push_constant) uniform PushConstants { uint n; } pc;   // number of 4-word groups

void main() {
    uint g = gl_GlobalInvocationID.x;
    if (g >= pc.n) return;
    uint b = g * 4u;
    vec4 v = vec4(uintBitsToFloat(inBits[b]), uintBitsToFloat(inBits[b + 1u]), uintBitsToFloat(inBits[b + 2u]), uintBitsToFloat(inBits[b + 3u]));
    for (uint k = 0u; k < 4u; k++) {
        float x = v[k];
        outScalar[b + k] = float16_t(x);
        outBitsReg[b + k] = packFloat2x16(f16vec2(float16_t(x), float16_t(0.0))) & 0xFFFFu;
        outHelper[b + k] = f32ToF16Rne(x);
    }
    outVec4[g] = f16vec4(v);
    outVec2[g * 2u] = f16vec2(v.xy);
    outVec2[g * 2u + 1u] = f16vec2(v.zw);
    outPack[g * 2u] = packHalf2x16(v.xy);
    outPack[g * 2u + 1u] = packHalf2x16(v.zw);
    outHelper4[g] = f32ToF16Rne(v);
    outPackRne[g * 2u] = packHalf2x16Rne(v.xy);
    outPackRne[g * 2u + 1u] = packHalf2x16Rne(v.zw);
}
