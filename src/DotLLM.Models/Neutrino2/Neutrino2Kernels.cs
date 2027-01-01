using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using DotLLM.Cpu;

namespace DotLLM.Models.Neutrino2;

/// <summary>Instruction tier of a <see cref="Neutrino2Kernels"/> decoder. <see cref="Auto"/> picks the widest one the CPU supports.</summary>
internal enum Neutrino2Tier
{
    /// <summary>Widest supported tier.</summary>
    Auto,
    /// <summary>Portable scalar code (the fallback on every non-x86 CPU).</summary>
    Scalar,
    /// <summary>AVX2 (256-bit).</summary>
    Avx2,
    /// <summary>AVX-512F table lookup in the nf5 Mac decoder only (the 32-level table, `vpermi2ps`); every other decoder runs its AVX2 code on this tier (#2546).</summary>
    Avx512,
}

/// <summary>
/// Vectorised CPU decoders for the Neutrino-2 codecs (#2508). Each one reads the container bytes in place and writes one decoded F32
/// weight row (or one 576-weight trellis block) into a caller-owned, cache-resident tile; nothing wider than that tile is ever stored
/// (precision rule 2). Every decoder is <b>bit-identical</b> to its scalar reference in <see cref="Neutrino2Codecs"/> (same single
/// multiply per weight), which the unit tests assert on every tier; the one exception is the sign of a zero trellis weight.
/// </summary>
internal static unsafe class Neutrino2Kernels
{
    /// <summary>True when the AVX2 decoders can run.</summary>
    internal static bool Avx2Supported => CpuFeatures.Avx2;

    /// <summary>True when the AVX-512F table lookups can run.</summary>
    internal static bool Avx512Supported => CpuFeatures.Avx512F && CpuFeatures.Avx2;

    /// <summary>Resolves <see cref="Neutrino2Tier.Auto"/> and rejects a tier the CPU lacks.</summary>
    internal static Neutrino2Tier Resolve(Neutrino2Tier tier)
    {
        if (tier == Neutrino2Tier.Auto) return Avx512Supported ? Neutrino2Tier.Avx512 : Avx2Supported ? Neutrino2Tier.Avx2 : Neutrino2Tier.Scalar;
        if (tier == Neutrino2Tier.Avx512 && !Avx512Supported) throw new PlatformNotSupportedException("AVX-512F is not supported on this CPU.");
        if (tier == Neutrino2Tier.Avx2 && !Avx2Supported) throw new PlatformNotSupportedException("AVX2 is not supported on this CPU.");
        return tier;
    }

    // ------------------------------------------------------------------ level tables (native, padded for 8-wide loads)

    private static readonly float* s_lv = BuildLevels();   // [0..8) nf3, [8..24) nf4, [24..56) nf5, [56..568) nf4 byte pairs (256 x 2)

    private static float* BuildLevels()
    {
        float* p = (float*)NativeMemory.AlignedAlloc((8 + 16 + 32 + 512) * sizeof(float), 64);
        Neutrino2Codecs.Nf3Levels.CopyTo(new Span<float>(p, 8));
        Neutrino2Codecs.Nf4Levels.CopyTo(new Span<float>(p + 8, 16));
        Neutrino2Codecs.Nf5Levels.CopyTo(new Span<float>(p + 24, 32));
        for (int b = 0; b < 256; b++) { p[56 + 2 * b] = p[8 + (b & 15)]; p[56 + 2 * b + 1] = p[8 + (b >> 4)]; }
        return p;
    }

    private static float* Lv3 => s_lv;
    private static float* Lv4 => s_lv + 8;
    private static float* Lv5 => s_lv + 24;
    private static float* Lv4Pairs => s_lv + 56;

    // ------------------------------------------------------------------ nf4

    /// <summary>32 nf4 codes (16 bytes, even element in the low nibble) times <paramref name="s"/> into <paramref name="dst"/>.</summary>
    /// <remarks>Written flat on purpose: nested inlined helpers ran the row loops out of the JIT's inline budget (4-5x slower).</remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Nf4x32Avx2(byte* src, float* dst, Vector256<float> s, Vector256<float> tLo, Vector256<float> tHi)
    {
        Vector128<byte> raw = Sse2.LoadVector128(src);
        Vector128<byte> m = Vector128.Create((byte)0x0F);
        Vector128<byte> lo = Sse2.And(raw, m);
        Vector128<byte> hi = Sse2.And(Sse2.ShiftRightLogical(raw.AsUInt16(), 4).AsByte(), m);
        Vector128<byte> c0 = Sse2.UnpackLow(lo, hi), c1 = Sse2.UnpackHigh(lo, hi);
        // vpermps reads the low 3 index bits; bit 3 (moved to the sign bit) selects the upper half of the 16 levels
        Vector256<int> i0 = Avx2.ConvertToVector256Int32(c0), i1 = Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(c0, 8));
        Vector256<int> i2 = Avx2.ConvertToVector256Int32(c1), i3 = Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(c1, 8));
        Avx.Store(dst, Avx.Multiply(s, Avx.BlendVariable(Avx2.PermuteVar8x32(tLo, i0), Avx2.PermuteVar8x32(tHi, i0), Avx2.ShiftLeftLogical(i0, 28).AsSingle())));
        Avx.Store(dst + 8, Avx.Multiply(s, Avx.BlendVariable(Avx2.PermuteVar8x32(tLo, i1), Avx2.PermuteVar8x32(tHi, i1), Avx2.ShiftLeftLogical(i1, 28).AsSingle())));
        Avx.Store(dst + 16, Avx.Multiply(s, Avx.BlendVariable(Avx2.PermuteVar8x32(tLo, i2), Avx2.PermuteVar8x32(tHi, i2), Avx2.ShiftLeftLogical(i2, 28).AsSingle())));
        Avx.Store(dst + 24, Avx.Multiply(s, Avx.BlendVariable(Avx2.PermuteVar8x32(tLo, i3), Avx2.PermuteVar8x32(tHi, i3), Avx2.ShiftLeftLogical(i3, 28).AsSingle())));
    }

    /// <summary>Portable form of <see cref="Nf4x32Avx2"/>: one 256-entry pair-table load per byte, then one multiply per weight.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Nf4x32Scalar(byte* src, float* dst, float s)
    {
        float* pairs = Lv4Pairs;
        for (int i = 0; i < 16; i++)
        {
            float* p = pairs + 2 * src[i];
            dst[2 * i] = s * p[0];
            dst[2 * i + 1] = s * p[1];
        }
    }

    /// <summary>
    /// One row of a <b>Mac</b> nf4 tensor (32×32 tiles of 512 bytes; scales <c>[N/32][K/G][32]</c>), bit-identical to
    /// <see cref="Neutrino2Codecs.DecodeNfRow"/>. <paramref name="k"/> and <paramref name="group"/> must be multiples of 32.
    /// </summary>
    internal static void DecodeNf4RowMac(byte* pay, Half* sc, int group, int k, int row, float* dst, Neutrino2Tier tier = Neutrino2Tier.Auto)
    {
        if ((k & 31) != 0 || (group & 31) != 0 || k % group != 0) throw new ArgumentException("nf4 Mac rows need K and the group to be multiples of 32.");
        tier = Resolve(tier);
        if (!CpuFeatures.Avx2) tier = Neutrino2Tier.Scalar;   // Resolve already rejects an unsupported explicit tier; this keeps the DOTLLM_CPU_ISA guard explicit at the intrinsic call site
        int tr = row >> 5, r = row & 31, tiles = k >> 5, groups = k / group, tilesPerGroup = group >> 5;
        byte* p = pay + ((long)tr * tiles) * 512 + r * 16;
        Half* scRow = sc + ((long)tr * groups) * 32 + r;
        if (tier != Neutrino2Tier.Scalar)
        {
            Vector256<float> tLo = Avx.LoadVector256(Lv4), tHi = Avx.LoadVector256(Lv4 + 8);
            for (int g = 0; g < groups; g++)
            {
                Vector256<float> s = Vector256.Create((float)scRow[(long)g * 32]);
                for (int t = 0; t < tilesPerGroup; t++, p += 512, dst += 32) Nf4x32Avx2(p, dst, s, tLo, tHi);
            }
            return;
        }
        for (int g = 0; g < groups; g++)
        {
            float s = (float)scRow[(long)g * 32];
            for (int t = 0; t < tilesPerGroup; t++, p += 512, dst += 32) Nf4x32Scalar(p, dst, s);
        }
    }

    /// <summary>
    /// One row of a <b>server</b> (row-major) nf4 tensor (scales <c>[N][K/G]</c>), bit-identical to
    /// <see cref="Neutrino2Codecs.DecodeNfRow"/>. <paramref name="k"/> and <paramref name="group"/> must be multiples of 32.
    /// </summary>
    internal static void DecodeNf4RowServer(byte* q, Half* sc, int group, int k, int row, float* dst, Neutrino2Tier tier = Neutrino2Tier.Auto)
    {
        if ((k & 31) != 0 || (group & 31) != 0 || k % group != 0) throw new ArgumentException("nf4 server rows need K and the group to be multiples of 32.");
        tier = Resolve(tier);
        if (!CpuFeatures.Avx2) tier = Neutrino2Tier.Scalar;   // Resolve already rejects an unsupported explicit tier; this keeps the DOTLLM_CPU_ISA guard explicit at the intrinsic call site
        int groups = k / group, blocksPerGroup = group >> 5;
        byte* p = q + (long)row * (k >> 1);
        Half* scRow = sc + (long)row * groups;
        if (tier != Neutrino2Tier.Scalar)
        {
            Vector256<float> tLo = Avx.LoadVector256(Lv4), tHi = Avx.LoadVector256(Lv4 + 8);
            for (int g = 0; g < groups; g++)
            {
                Vector256<float> s = Vector256.Create((float)scRow[g]);
                for (int t = 0; t < blocksPerGroup; t++, p += 16, dst += 32) Nf4x32Avx2(p, dst, s, tLo, tHi);
            }
            return;
        }
        for (int g = 0; g < groups; g++)
        {
            float s = (float)scRow[g];
            for (int t = 0; t < blocksPerGroup; t++, p += 16, dst += 32) Nf4x32Scalar(p, dst, s);
        }
    }

    // ------------------------------------------------------------------ nf5 (Mac)

    /// <summary>
    /// One row of a <b>Mac</b> nf5 tensor (32×64 tile pairs of 1,280 bytes: two nibble halves and a bit-4 plane; scales
    /// <c>[N/32][K/G][32]</c>), bit-identical to <see cref="Neutrino2Codecs.DecodeNfRow"/>. <paramref name="k"/> and
    /// <paramref name="group"/> must be multiples of 64.
    /// </summary>
    [SkipLocalsInit]
    internal static void DecodeNf5RowMac(byte* pay, Half* sc, int group, int k, int row, float* dst, Neutrino2Tier tier = Neutrino2Tier.Auto)
    {
        if ((k & 63) != 0 || (group & 63) != 0 || k % group != 0) throw new ArgumentException("nf5 Mac rows need K and the group to be multiples of 64.");
        tier = Resolve(tier);
        if (!CpuFeatures.Avx2) tier = Neutrino2Tier.Scalar;   // Resolve already rejects an unsupported explicit tier; this keeps the DOTLLM_CPU_ISA guard explicit at the intrinsic call site
        int tr = row >> 5, r = row & 31, pairs = k >> 6, groups = k / group, pairsPerGroup = group >> 6;
        byte* b = pay + ((long)tr * pairs) * 1280;
        Half* scRow = sc + ((long)tr * groups) * 32 + r;
        float* lv = Lv5;
        byte* codes = stackalloc byte[64];
        Vector128<byte> nib = Vector128.Create((byte)0x0F);
        Vector256<int> sel8 = Vector256.Create(1, 2, 4, 8, 16, 32, 64, 128);
        Vector512<int> sel16 = default; Vector512<float> ta = default, tb = default;
        if (tier == Neutrino2Tier.Avx512)
        {
            sel16 = Vector512.Create(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768);
            ta = Avx512F.LoadVector512(lv); tb = Avx512F.LoadVector512(lv + 16);
        }
        for (int g = 0; g < groups; g++)
        {
            float s = (float)scRow[(long)g * 32];
            for (int t = 0; t < pairsPerGroup; t++, b += 1280, dst += 64)
            {
                byte* left = b + r * 16, right = b + 512 + r * 16;
                ulong hi = Unsafe.ReadUnaligned<ulong>(b + 1024 + r * 8);
                if (tier != Neutrino2Tier.Scalar)
                {
                    // the 64 low nibbles in element order, staged in 64 stack bytes (flat loops below: see Nf4x32Avx2)
                    Vector128<byte> raw = Sse2.LoadVector128(left), lo4 = Sse2.And(raw, nib), hi4 = Sse2.And(Sse2.ShiftRightLogical(raw.AsUInt16(), 4).AsByte(), nib);
                    Sse2.Store(codes, Sse2.UnpackLow(lo4, hi4)); Sse2.Store(codes + 16, Sse2.UnpackHigh(lo4, hi4));
                    raw = Sse2.LoadVector128(right); lo4 = Sse2.And(raw, nib); hi4 = Sse2.And(Sse2.ShiftRightLogical(raw.AsUInt16(), 4).AsByte(), nib);
                    Sse2.Store(codes + 32, Sse2.UnpackLow(lo4, hi4)); Sse2.Store(codes + 48, Sse2.UnpackHigh(lo4, hi4));
                    if (tier == Neutrino2Tier.Avx512)
                    {
                        Vector512<float> sv = Vector512.Create(s);
                        for (int h = 0; h < 4; h++)
                        {
                            Vector512<int> bit = Vector512.Equals(Avx512F.And(Vector512.Create((int)((hi >> (16 * h)) & 0xFFFF)), sel16), sel16);
                            Vector512<int> idx = Avx512F.Or(Avx512F.ConvertToVector512Int32(Sse2.LoadVector128(codes + 16 * h)), Avx512F.And(bit, Vector512.Create(16)));
                            Avx512F.Store(dst + 16 * h, Avx512F.Multiply(sv, Avx512F.PermuteVar16x32x2(ta, idx, tb)));   // vpermi2ps: one lookup in the 32-level table
                        }
                    }
                    else
                    {
                        Vector256<float> sv = Vector256.Create(s);
                        for (int h = 0; h < 8; h++)
                        {
                            Vector256<int> bit = Avx2.CompareEqual(Avx2.And(Vector256.Create((int)((hi >> (8 * h)) & 0xFF)), sel8), sel8);
                            Vector256<int> idx = Avx2.Or(Avx2.ConvertToVector256Int32(Sse2.LoadScalarVector128((ulong*)(codes + 8 * h)).AsByte()), Avx2.And(bit, Vector256.Create(16)));
                            Avx.Store(dst + 8 * h, Avx.Multiply(sv, Avx2.GatherVector256(lv, idx, 4)));
                        }
                    }
                }
                else
                {
                    for (int c = 0; c < 32; c++)
                    {
                        int lo = (left[c >> 1] >> ((c & 1) << 2)) & 0xF;
                        dst[c] = s * lv[lo | (int)((hi >> c) & 1) << 4];
                        lo = (right[c >> 1] >> ((c & 1) << 2)) & 0xF;
                        dst[32 + c] = s * lv[lo | (int)((hi >> (32 + c)) & 1) << 4];
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------ nf3 (server)

    /// <summary>
    /// One row of a <b>server</b> nf3 tensor (LSB-first 3-bit stream, rows byte-aligned; scales <c>[N][K/G]</c>), bit-identical to
    /// <see cref="Neutrino2Codecs.DecodeNfRow"/>. <paramref name="k"/> and <paramref name="group"/> must be multiples of 8.
    /// </summary>
    internal static void DecodeNf3RowServer(byte* q, Half* sc, int group, int k, int row, float* dst, Neutrino2Tier tier = Neutrino2Tier.Auto)
    {
        if ((k & 7) != 0 || (group & 7) != 0 || k % group != 0) throw new ArgumentException("nf3 rows need K and the group to be multiples of 8.");
        tier = Resolve(tier);
        if (!CpuFeatures.Avx2) tier = Neutrino2Tier.Scalar;   // Resolve already rejects an unsupported explicit tier; this keeps the DOTLLM_CPU_ISA guard explicit at the intrinsic call site
        int groups = k / group, octets = group >> 3;
        byte* p = q + (long)row * (k * 3 / 8);
        Half* scRow = sc + (long)row * groups;
        float* lv = Lv3;
        if (tier != Neutrino2Tier.Scalar)
        {
            Vector256<float> tab = Avx.LoadVector256(lv);
            Vector256<uint> sh = Vector256.Create(0u, 3, 6, 9, 12, 15, 18, 21);
            for (int g = 0; g < groups; g++)
            {
                Vector256<float> s = Vector256.Create((float)scRow[g]);
                for (int t = 0; t < octets; t++, p += 3, dst += 8)
                {
                    uint v = (uint)(p[0] | (p[1] << 8) | (p[2] << 16));   // three bytes exactly: never reads past the row
                    Vector256<int> idx = Avx2.ShiftRightLogicalVariable(Vector256.Create(v), sh).AsInt32();   // vpermps uses bits 0..2 only
                    Avx.Store(dst, Avx.Multiply(s, Avx2.PermuteVar8x32(tab, idx)));
                }
            }
            return;
        }
        for (int g = 0; g < groups; g++)
        {
            float s = (float)scRow[g];
            for (int t = 0; t < octets; t++, p += 3, dst += 8)
            {
                uint v = (uint)(p[0] | (p[1] << 8) | (p[2] << 16));
                for (int i = 0; i < 8; i++) dst[i] = s * lv[(v >> (3 * i)) & 7];
            }
        }
    }

    // ------------------------------------------------------------------ q8_g64

    /// <summary>
    /// <paramref name="k"/> weights of a q8_g64 row: <c>w = (q − 128) · sc[i / group]</c> with <paramref name="sc"/> pointing at the
    /// row's first scale; bit-identical to the scalar reference. <paramref name="k"/> must be a multiple of <paramref name="group"/>.
    /// </summary>
    internal static void DecodeQ8Row(byte* q, Half* sc, int group, int k, float* dst, Neutrino2Tier tier = Neutrino2Tier.Auto)
    {
        if (group <= 0 || k % group != 0) throw new ArgumentException("q8 rows need K to be a multiple of the group.");
        tier = Resolve(tier);
        if (!CpuFeatures.Avx2) tier = Neutrino2Tier.Scalar;   // Resolve already rejects an unsupported explicit tier; this keeps the DOTLLM_CPU_ISA guard explicit at the intrinsic call site
        int groups = k / group;
        for (int g = 0; g < groups; g++, q += group, dst += group)
        {
            float s = (float)sc[g];
            int i = 0;
            if (tier != Neutrino2Tier.Scalar)
            {
                Vector256<float> sv = Vector256.Create(s);
                Vector256<int> bias = Vector256.Create(128);
                for (; i + 8 <= group; i += 8)
                {
                    Vector256<int> v = Avx2.Subtract(Avx2.ConvertToVector256Int32(Sse2.LoadScalarVector128((ulong*)(q + i)).AsByte()), bias);
                    Avx.Store(dst + i, Avx.Multiply(Avx.ConvertToVector256Single(v), sv));
                }
            }
            for (; i < group; i++) dst[i] = (q[i] - 128) * s;
        }
    }

    // ------------------------------------------------------------------ trellis (hyb_l16_tb)

    // Per rate r (4..8), for the 8 steps of a group: step i's 16-bit window starts (i + 1)·r bits into a 16-byte load that begins two
    // bytes before the group (8 steps consume exactly r bytes). Lane i gets the three bytes covering the window, most significant
    // first, and is shifted right by 8 − ((i + 1)·r mod 8).
    private static readonly byte* s_trShuf = BuildTrellisShuffles();
    private static readonly uint* s_trShift = BuildTrellisShifts();

    private static byte* BuildTrellisShuffles()
    {
        byte* p = (byte*)NativeMemory.AlignedAlloc(5 * 32, 32);
        for (int r = 4; r <= 8; r++)
            for (int i = 0; i < 8; i++)
            {
                int by = ((i + 1) * r) >> 3;
                byte* l = p + (r - 4) * 32 + i * 4;
                l[0] = (byte)(by + 2); l[1] = (byte)(by + 1); l[2] = (byte)by; l[3] = 0x80;
            }
        return p;
    }

    private static uint* BuildTrellisShifts()
    {
        uint* p = (uint*)NativeMemory.AlignedAlloc(5 * 32, 32);
        for (int r = 4; r <= 8; r++)
            for (int i = 0; i < 8; i++) p[(r - 4) * 8 + i] = (uint)(8 - (((i + 1) * r) & 7));
        return p;
    }

    /// <summary>True when the AVX2 trellis decoder is exact for this LUT: it negates in int8, where −128 has no negation.</summary>
    internal static bool TrellisLutIsSimdSafe(ReadOnlySpan<sbyte> lut)
    {
        foreach (sbyte v in lut) if (v == sbyte.MinValue) return false;
        return true;
    }

    /// <summary>
    /// Decodes one server trellis block (576 weights) into <paramref name="dst"/>, equal to
    /// <see cref="Neutrino2Codecs.DecodeTrellisBlock"/> weight for weight: the 16-bit state stream, the state-to-code table, the LUT row,
    /// the rotation and the four sign bits are all resolved in registers, 8 steps (32 weights) at a time. Every non-zero weight has
    /// the reference's bits; a zero weight may carry the other sign (the AVX2 tier negates in int8, where zero has no sign).
    /// </summary>
    /// <param name="block">The block's <c>144·rate/8</c> payload bytes.</param>
    /// <param name="rate">Bits per step (4..8).</param>
    /// <param name="lut">The 1024×4 int8 LUT (4,096 readable bytes).</param>
    /// <param name="hash">The 65,536-entry state-to-code table; two bytes past its end must be readable (see <see cref="Neutrino2TrellisHash.PaddedPointer"/>).</param>
    /// <param name="scale">Row scale (<c>alpha · codebook norm</c>).</param>
    /// <param name="dst">576 floats.</param>
    /// <param name="lutSimdSafe"><see cref="TrellisLutIsSimdSafe"/> of <paramref name="lut"/>; false forces the scalar tier.</param>
    /// <param name="comb">Optional derived table from <see cref="DeriveTrellisTable"/> (65,536 words): one gather replaces the hash gather, the LUT gather, the rotation and the signs; the result is bit-identical. Ignored on the scalar tier.</param>
    /// <param name="tier">Instruction tier.</param>
    [SkipLocalsInit]
    internal static void DecodeTrellisBlock(byte* block, int rate, sbyte* lut, ushort* hash, float scale, float* dst, bool lutSimdSafe = true,
        Neutrino2Tier tier = Neutrino2Tier.Auto, uint* comb = null)
    {
        if (rate < 4 || rate > 8) throw new ArgumentOutOfRangeException(nameof(rate));
        tier = Resolve(tier);
        if (!CpuFeatures.Avx2) tier = Neutrino2Tier.Scalar;   // Resolve already rejects an unsupported explicit tier; this keeps the DOTLLM_CPU_ISA guard explicit at the intrinsic call site
        int len = Neutrino2Codecs.TrellisSteps * rate / 8;
        if (tier == Neutrino2Tier.Scalar || !lutSimdSafe) { DecodeTrellisBlockScalar(block, rate, len, lut, hash, scale, dst); return; }

        // Tail-biting: the first windows reach back into the end of the block, so the block is staged behind its last two bytes
        // (146 bytes at most, on the stack) and every group becomes one unaligned 16-byte load.
        byte* buf = stackalloc byte[2 + 144 + 16];
        buf[0] = block[len - 2]; buf[1] = block[len - 1];
        Unsafe.CopyBlockUnaligned(buf + 2, block, (uint)len);

        Vector256<byte> shuf = Avx.LoadVector256(s_trShuf + (rate - 4) * 32);
        Vector256<uint> shift = Avx.LoadVector256(s_trShift + (rate - 4) * 8);
        Vector256<int> m16 = Vector256.Create(0xFFFF), m10 = Vector256.Create(1023), c32 = Vector256.Create(32);
        Vector256<byte> rep = Vector256.Create((byte)0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12);
        Vector256<byte> bitSel = Vector256.Create(0x01020408u).AsByte();   // byte e of a lane tests sign bit 3 − e
        Vector256<sbyte> one = Vector256.Create((sbyte)1);
        // (lut/32 · ±1) · scale == ±lut · (scale/32): the division by 32 is exact, so one multiply gives the reference's bits.
        Vector256<float> s = Vector256.Create(scale * (1f / 32f));

        if (comb != null)
        {
            for (int g = 0; g < Neutrino2Codecs.TrellisSteps / 8; g++, dst += 32)
            {
                Vector128<byte> raw = Sse2.LoadVector128(buf + g * rate);
                Vector256<int> v = Avx2.Shuffle(Vector256.Create(raw, raw), shuf).AsInt32();
                Vector256<int> state = Avx2.And(Avx2.ShiftRightLogicalVariable(v.AsUInt32(), shift).AsInt32(), m16);
                Vector256<sbyte> wv = Avx2.GatherVector256((int*)comb, state, 4).AsSByte();   // rotated, signed int8 weights
                Vector128<sbyte> lo = wv.GetLower(), hi = wv.GetUpper();
                Avx.Store(dst, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(lo)), s));
                Avx.Store(dst + 8, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(lo, 8))), s));
                Avx.Store(dst + 16, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(hi)), s));
                Avx.Store(dst + 24, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(hi, 8))), s));
            }
            return;
        }

        for (int g = 0; g < Neutrino2Codecs.TrellisSteps / 8; g++, dst += 32)
        {
            Vector128<byte> raw = Sse2.LoadVector128(buf + g * rate);
            Vector256<int> v = Avx2.Shuffle(Vector256.Create(raw, raw), shuf).AsInt32();
            Vector256<int> state = Avx2.And(Avx2.ShiftRightLogicalVariable(v.AsUInt32(), shift).AsInt32(), m16);
            Vector256<int> code = Avx2.And(Avx2.GatherVector256((int*)hash, state, 2), m16);
            Vector256<int> w = Avx2.GatherVector256((int*)lut, Avx2.And(code, m10), 4);
            // rotate the four elements left by r = code >> 14: element e takes lut[(e + r) & 3], i.e. the word rotates right by 8r bits
            Vector256<uint> rot = Avx2.ShiftLeftLogical(Avx2.ShiftRightLogical(code, 14), 3).AsUInt32();
            w = Avx2.Or(Avx2.ShiftRightLogicalVariable(w.AsUInt32(), rot), Avx2.ShiftLeftLogicalVariable(w.AsUInt32(), Avx2.Subtract(c32.AsUInt32(), rot))).AsInt32();
            Vector256<byte> sg = Avx2.Shuffle(Avx2.ShiftRightLogical(code, 10).AsByte(), rep);
            Vector256<byte> neg = Avx2.CompareEqual(Avx2.And(sg, bitSel), bitSel);
            Vector256<sbyte> wv = Avx2.Sign(w.AsSByte(), Avx2.Or(neg.AsSByte(), one));   // −1 where the sign bit is set, +1 elsewhere
            Vector128<sbyte> lo = wv.GetLower(), hi = wv.GetUpper();
            Avx.Store(dst, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(lo)), s));
            Avx.Store(dst + 8, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(lo, 8))), s));
            Avx.Store(dst + 16, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(hi)), s));
            Avx.Store(dst + 24, Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(hi, 8))), s));
        }
    }

    /// <summary>Bytes of one derived trellis table (<see cref="DeriveTrellisTable"/>).</summary>
    internal const int TrellisTableBytes = Neutrino2TrellisHash.StateCount * sizeof(uint);

    /// <summary>
    /// Derives, from a container's own LUT and the state→code map, the per-state word the trellis decoder would otherwise assemble:
    /// byte <c>e</c> is <c>lut[row + ((e + r) &amp; 3)]</c> negated when sign bit <c>3 − e</c> of the code is set (int8 negation, so a
    /// zero stays +0 exactly as in the AVX2 decoder; the LUT must be <see cref="TrellisLutIsSimdSafe"/>). 65,536 words = 256 KiB.
    /// </summary>
    internal static void DeriveTrellisTable(sbyte* lut, ushort* hash, uint* dst)
    {
        for (int st = 0; st < Neutrino2TrellisHash.StateCount; st++)
        {
            int code = hash[st], j = (code & 1023) * 4, sg = (code >> 10) & 15, r = code >> 14;
            uint w = 0;
            for (int e = 0; e < 4; e++)
            {
                sbyte b = lut[j + ((e + r) & 3)];
                if (((sg >> (3 - e)) & 1) != 0) b = (sbyte)-b;
                w |= (uint)(byte)b << (8 * e);
            }
            dst[st] = w;
        }
    }

    /// <summary>Portable trellis block decoder: a rolling bit buffer for the states, then the reference codeword arithmetic.</summary>
    private static void DecodeTrellisBlockScalar(byte* block, int rate, int len, sbyte* lut, ushort* hash, float scale, float* dst)
    {
        const float inv = 1f / 32f;
        ulong acc = ((ulong)block[len - 2] << 8) | block[len - 1];   // the two bytes before bit 0 (tail-biting)
        int read = 16, pos = 0;                                      // bits in acc, counted from 16 bits before the block
        for (int t = 0; t < Neutrino2Codecs.TrellisSteps; t++, dst += 4)
        {
            int end = 16 + (t + 1) * rate;
            while (read < end) { acc = (acc << 8) | block[pos++]; read += 8; }
            int code = hash[(int)((acc >> (read - end)) & 0xFFFF)];
            int j = (code & 1023) * 4, sg = (code >> 10) & 15, r = code >> 14;
            for (int e = 0; e < 4; e++)
            {
                float v = lut[j + ((e + r) & 3)] * inv;
                dst[e] = (((sg >> (3 - e)) & 1) != 0 ? -v : v) * scale;
            }
        }
    }

    // ------------------------------------------------------------------ r51 rotation

    /// <summary>
    /// Vectorised <see cref="Neutrino2Codecs.ApplyR51"/> (signs, Hadamard butterflies, then the k×k mix across 8 columns at a time),
    /// <b>bit-identical</b> to it: every butterfly is the same add or subtract, and the mix sums its k products in the same order with
    /// separate multiplies and adds (no fused multiply-add). Falls back to the reference when 256-bit vectors are not accelerated,
    /// the Hadamard size is below 8 or k exceeds 16.
    /// </summary>
    [SkipLocalsInit]
    internal static void ApplyR51(float* x, int n, ReadOnlySpan<float> signs, ReadOnlySpan<float> q, int k, Neutrino2Tier tier = Neutrino2Tier.Auto)
    {
        if (signs.Length != n) throw new ArgumentException("signs length must equal x length.", nameof(signs));
        if (k <= 0 || q.Length != k * k || n % k != 0) throw new ArgumentException("Q must be k×k and k must divide n.", nameof(q));
        int m = n / k;
        if ((m & (m - 1)) != 0) throw new ArgumentException($"Hadamard size {m} is not a power of two.", nameof(k));
        if (tier == Neutrino2Tier.Scalar || !CpuFeatures.Vector256Accelerated || m < 8 || k > 16)
        {
            Neutrino2Codecs.ApplyR51(new Span<float>(x, n), signs, q, k);
            return;
        }
        TensorPrimitives.Multiply(new ReadOnlySpan<float>(x, n), signs, new Span<float>(x, n));
        for (int a = 0; a < k; a++) Fwht(x + a * m, m);

        Vector256<float>* col = stackalloc Vector256<float>[16];
        fixed (float* qp = q)
        {
            for (int b = 0; b < m; b += 8)
            {
                for (int a = 0; a < k; a++) col[a] = Vector256.Load(x + a * m + b);
                for (int a = 0; a < k; a++)
                {
                    Vector256<float> s = Vector256<float>.Zero;
                    float* qr = qp + a * k;
                    for (int j = 0; j < k; j++) s += Vector256.Create(qr[j]) * col[j];
                    s.Store(x + a * m + b);
                }
            }
        }
    }

    /// <summary>In-place orthonormal Walsh-Hadamard transform of <paramref name="m"/> ≥ 8 floats, bit-identical to <see cref="Neutrino2Codecs.Fwht"/>.</summary>
    private static void Fwht(float* v, int m)
    {
        // Stages h = 1, 2, 4 inside each 8-float vector: out = swapped + self·(±1) gives a + b in the lower slot and a − b in the upper.
        Vector256<float> s1 = Vector256.Create(1f, -1f, 1f, -1f, 1f, -1f, 1f, -1f);
        Vector256<float> s2 = Vector256.Create(1f, 1f, -1f, -1f, 1f, 1f, -1f, -1f);
        Vector256<float> s4 = Vector256.Create(1f, 1f, 1f, 1f, -1f, -1f, -1f, -1f);
        Vector256<int> p1 = Vector256.Create(1, 0, 3, 2, 5, 4, 7, 6), p2 = Vector256.Create(2, 3, 0, 1, 6, 7, 4, 5), p4 = Vector256.Create(4, 5, 6, 7, 0, 1, 2, 3);
        if (CpuFeatures.Avx2)
        {
            for (int i = 0; i < m; i += 8)
            {
                Vector256<float> a = Vector256.Load(v + i);
                a = Avx2.PermuteVar8x32(a, p1) + a * s1;
                a = Avx2.PermuteVar8x32(a, p2) + a * s2;
                a = Avx2.PermuteVar8x32(a, p4) + a * s4;
                a.Store(v + i);
            }
        }
        else
        {
            for (int i = 0; i < m; i += 8)
            {
                Vector256<float> a = Vector256.Load(v + i);
                a = Vector256.Shuffle(a, p1) + a * s1;
                a = Vector256.Shuffle(a, p2) + a * s2;
                a = Vector256.Shuffle(a, p4) + a * s4;
                a.Store(v + i);
            }
        }
        for (int h = 8; h < m; h <<= 1)
            for (int i = 0; i < m; i += h << 1)
                for (int j = i; j < i + h; j += 8)
                {
                    Vector256<float> a = Vector256.Load(v + j), b = Vector256.Load(v + j + h);
                    (a + b).Store(v + j);
                    (a - b).Store(v + j + h);
                }
        Vector256<float> s = Vector256.Create(1f / MathF.Sqrt(m));
        for (int i = 0; i < m; i += 8) (Vector256.Load(v + i) * s).Store(v + i);
    }
}
