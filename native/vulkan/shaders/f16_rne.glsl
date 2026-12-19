// Explicit round-to-nearest-even F32 -> F16 conversion helpers (#2246).
//
// A plain float16_t(x) / f16vec4(v) / packHalf2x16 conversion on the AMD Windows Vulkan driver (gfx1151, LLPC) does NOT round to nearest even
// (docs/PRECISION.md, F16 rounding table): the mode is measured per path in F16RoundingProbeTests. These helpers round in the integer domain, so the
// conversion that follows only ever sees an exactly representable F16 value and is correct whatever the driver's convert rounding mode is.
//
// f32ToF16Rne   : IEEE binary16, round to nearest even, finite F32 overflow (>= 65520) -> +-inf, subnormals correct, NaN stays NaN.
// f32ToF16RneSat: the same, but |x| > 65504 SATURATES to +-65504 (what stored K / V / activations want: an inf there poisons a reduction).
#ifndef F16_RNE_GLSL
#define F16_RNE_GLSL

// The F32 whose F16 value is the RNE result (as an exactly representable F32); caller converts, which is then exact.
float f32RoundToF16GridRne(float x) {
    uint b = floatBitsToUint(x);
    uint a = b & 0x7FFFFFFFu;
    uint sg = b & 0x80000000u;
    if (a > 0x7F800000u) return x;                                   // NaN passes through
    if (a < 0x38800000u) {                                           // |x| < 2^-14: subnormal half grid, step 2^-24
        // x * 2^24 is exact in F32 (power of two scale); roundEven is RNE; the result k * 2^-24 (k <= 1024) is exact.
        return uintBitsToFloat(sg | floatBitsToUint(roundEven(abs(x) * 16777216.0) * 5.9604644775390625e-8));
    }
    a += 0xFFFu + ((a >> 13u) & 1u);                                 // RNE on the 13 dropped mantissa bits (a carry may bump the exponent)
    a &= 0xFFFFE000u;
    if (a >= 0x47800000u) a = 0x7F800000u;                           // >= 65536 after rounding (x >= 65520, or +-inf): IEEE overflow -> +-inf
    return uintBitsToFloat(sg | a);                                  // >= 65536 here means overflow
}

// packHalf2x16 converts toward zero on this driver (the one conversion path that does; measured, docs/PRECISION.md). Rounding on the grid first makes the pack exact.
uint packHalf2x16Rne(vec2 v) {
    return packHalf2x16(vec2(f32RoundToF16GridRne(v.x), f32RoundToF16GridRne(v.y)));
}

// The 16 IEEE half bits of x, RNE (what `packHalf2x16(vec2(x, 0.0)) & 0xFFFFu` was used for).
uint f16BitsRne(float x) {
    return packHalf2x16(vec2(f32RoundToF16GridRne(x), 0.0)) & 0xFFFFu;
}

// float16_t forms: define F16_RNE_TYPES before including when GL_EXT_shader_explicit_arithmetic_types_float16 is enabled.
#ifdef F16_RNE_TYPES
float16_t f32ToF16Rne(float x) {
    return float16_t(f32RoundToF16GridRne(x));
}

float16_t f32ToF16RneSat(float x) {
    return f32ToF16Rne(clamp(x, -65504.0, 65504.0));
}

f16vec4 f32ToF16Rne(vec4 v) {
    return f16vec4(f32ToF16Rne(v.x), f32ToF16Rne(v.y), f32ToF16Rne(v.z), f32ToF16Rne(v.w));
}

f16vec2 f32ToF16Rne(vec2 v) {
    return f16vec2(f32ToF16Rne(v.x), f32ToF16Rne(v.y));
}
#endif

#endif
