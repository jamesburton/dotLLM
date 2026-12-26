using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace DotLLM.Models.Neutrino2;

/// <summary>
/// Scalar reference decoders for the Neutrino-2 codecs (epic #2494, phase 1 #2498). Every decoder reads the container bytes in
/// place and decodes into registers or a caller-owned row; nothing is expanded into a stored wider copy (precision rule 2).
/// These are the correctness oracles; SIMD/GPU kernels must match them. Each codec, and how it was identified, is documented in
/// <c>docs/NEUTRINO2_FORMAT.md</c>.
/// </summary>
public static class Neutrino2Codecs
{
    // ------------------------------------------------------------------ nf level tables

    /// <summary>
    /// <c>nf</c> 4-bit levels: the 16-level Lloyd-Max (minimum-MSE) quantizer for a unit Gaussian (Max, 1960), ascending.
    /// Identified by fitting per-code centroids of the dequantised reference weights (they land within 0.5% of these, the shrink
    /// expected from conditional means of a noisy target) and confirmed by a least-squares scale of 0.993 against the reference.
    /// </summary>
    public static ReadOnlySpan<float> Nf4Levels =>
    [
        -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3881f, -0.1284f,
         0.1284f,  0.3881f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f,
    ];

    /// <summary><c>nf</c> 5-bit levels: the 32-level Lloyd-Max quantizer for a unit Gaussian (computed numerically, symmetrised).</summary>
    public static ReadOnlySpan<float> Nf5Levels =>
    [
        -3.2604f, -2.6907f, -2.3173f, -2.0283f, -1.7868f, -1.5758f, -1.3859f, -1.2114f,
        -1.0484f, -0.8942f, -0.7468f, -0.6046f, -0.4665f, -0.3312f, -0.1979f, -0.0659f,
         0.0659f,  0.1979f,  0.3312f,  0.4665f,  0.6046f,  0.7468f,  0.8942f,  1.0484f,
         1.2114f,  1.3859f,  1.5758f,  1.7868f,  2.0283f,  2.3173f,  2.6907f,  3.2604f,
    ];

    /// <summary><c>nf</c> 3-bit levels: the 8-level Lloyd-Max quantizer for a unit Gaussian (Max, 1960). Used by the vocabulary q3 tier (layout unverified).</summary>
    public static ReadOnlySpan<float> Nf3Levels => [-2.1519f, -1.3439f, -0.7560f, -0.2451f, 0.2451f, 0.7560f, 1.3439f, 2.1519f];

    // Diagnostic (#2498 sweep): DOTLLM_N2_NF5_STRETCH = s gives l·(1 + s·|l|/l_max). Null in production.
    private static readonly float[]? Nf5Stretched = MakeNf5Stretch();

    private static float[]? MakeNf5Stretch()
    {
        if (!float.TryParse(Environment.GetEnvironmentVariable("DOTLLM_N2_NF5_STRETCH"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float s) || s == 0f) return null;
        var l = Nf5Levels.ToArray(); float mx = MathF.Abs(l[^1]);
        for (int i = 0; i < l.Length; i++) l[i] *= 1f + s * MathF.Abs(l[i]) / mx;
        return l;
    }

    /// <summary>The level table for <paramref name="bits"/> (3, 4 or 5).</summary>
    public static ReadOnlySpan<float> NfLevels(int bits) => bits switch
    {
        3 => Nf3Levels,
        4 => Nf4Levels,
        5 => Nf5Stretched ?? Nf5Levels,
        _ => throw new ArgumentOutOfRangeException(nameof(bits), bits, "nf supports 3, 4 or 5 bits."),
    };

    // ------------------------------------------------------------------ r51 rotation

    /// <summary>
    /// Applies the <c>r51</c> input transform in place: <c>x ← (Q ⊗ H_m) · diag(s) · x</c>, with <c>Q</c> the stored k×k orthogonal
    /// matrix (row-major), <c>H_m</c> the Sylvester Hadamard of size <c>m = n/k</c> scaled by <c>1/√m</c>, and <c>s</c> the stored ±1
    /// signs. Weights are stored as <c>W·Tᵀ</c>, so <c>W·x = W'·(T·x)</c>: the transform is applied once to the activation, never
    /// to the weights. Index <c>i = a·m + b</c> (a over Q, b over H).
    /// </summary>
    [SkipLocalsInit]
    public static void ApplyR51(Span<float> x, ReadOnlySpan<float> signs, ReadOnlySpan<float> q, int k)
    {
        int n = x.Length;
        if (signs.Length != n) throw new ArgumentException("signs length must equal x length.", nameof(signs));
        if (k <= 0 || q.Length != k * k || n % k != 0) throw new ArgumentException("Q must be k×k and k must divide n.", nameof(q));
        int m = n / k;
        if ((m & (m - 1)) != 0) throw new ArgumentException($"Hadamard size {m} is not a power of two.", nameof(k));

        for (int i = 0; i < n; i++) x[i] *= signs[i];
        for (int a = 0; a < k; a++) Fwht(x.Slice(a * m, m));

        Span<float> col = k <= 64 ? stackalloc float[k] : new float[k];
        for (int b = 0; b < m; b++)
        {
            for (int a = 0; a < k; a++) col[a] = x[a * m + b];
            for (int a = 0; a < k; a++)
            {
                float s = 0;
                ReadOnlySpan<float> qr = q.Slice(a * k, k);
                for (int j = 0; j < k; j++) s += qr[j] * col[j];
                x[a * m + b] = s;
            }
        }
    }

    /// <summary>
    /// Inverse of <see cref="ApplyR51"/>: <c>x ← diag(s) · (Qᵀ ⊗ H_m) · x</c>. Used where Neutrino-2 stores a rotated <i>row</i> that is
    /// consumed unrotated (the token embedding: <c>e' = T·e</c>, so <c>e = Tᵀ·e'</c>).
    /// </summary>
    [SkipLocalsInit]
    public static void ApplyR51Inverse(Span<float> x, ReadOnlySpan<float> signs, ReadOnlySpan<float> q, int k)
    {
        int n = x.Length;
        if (signs.Length != n) throw new ArgumentException("signs length must equal x length.", nameof(signs));
        if (k <= 0 || q.Length != k * k || n % k != 0) throw new ArgumentException("Q must be k×k and k must divide n.", nameof(q));
        int m = n / k;
        Span<float> col = k <= 64 ? stackalloc float[k] : new float[k];
        for (int b = 0; b < m; b++)
        {
            for (int a = 0; a < k; a++) col[a] = x[a * m + b];
            for (int a = 0; a < k; a++)
            {
                float s = 0;
                for (int j = 0; j < k; j++) s += q[j * k + a] * col[j];   // Qᵀ
                x[a * m + b] = s;
            }
        }
        for (int a = 0; a < k; a++) Fwht(x.Slice(a * m, m));
        for (int i = 0; i < n; i++) x[i] *= signs[i];
    }

    /// <summary>In-place orthonormal fast Walsh-Hadamard transform (Sylvester/natural order, scaled by 1/√n).</summary>
    public static void Fwht(Span<float> v)
    {
        int n = v.Length;
        for (int h = 1; h < n; h <<= 1)
        {
            for (int i = 0; i < n; i += h << 1)
            {
                for (int j = i; j < i + h; j++)
                {
                    float a = v[j], b = v[j + h];
                    v[j] = a + b;
                    v[j + h] = a - b;
                }
            }
        }
        float s = 1f / MathF.Sqrt(n);
        for (int i = 0; i < n; i++) v[i] *= s;
    }

    // ------------------------------------------------------------------ nf (attention projections)

    /// <summary>Group size of an nf tensor from its geometry: <c>N·K / scaleCount</c>.</summary>
    public static int NfGroupSize(int n, int k, int scaleCount)
    {
        long g = (long)n * k / scaleCount;
        if (g <= 0 || g * scaleCount != (long)n * k || k % g != 0) throw new InvalidDataException($"Inconsistent nf scale count {scaleCount} for {n}×{k}.");
        return (int)g;
    }

    /// <summary>
    /// Code of element (<paramref name="row"/>, <paramref name="col"/>) in the <b>server</b> (row-major) nf layout:
    /// 4-bit = two codes per byte, even column in the low nibble; 3- and 5-bit = an LSB-first little-endian bitstream (3-bit: the vocabulary tiers).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int NfCodeServer(ReadOnlySpan<byte> q, int bits, int k, int row, int col)
    {
        long i = (long)row * k + col;
        if (bits == 4) return (q[(int)(i >> 1)] >> (int)((i & 1) << 2)) & 0xF;
        if (bits == 5) return ReadBitsLsb(q, i * 5, 5);
        if (bits == 3) return ReadBitsLsb(q, i * 3, 3);
        throw new ArgumentOutOfRangeException(nameof(bits));
    }

    /// <summary>
    /// Code of element (<paramref name="row"/>, <paramref name="col"/>) in the <b>Mac</b> (tiled) nf layout.
    /// 4-bit: 32×32 tiles in row-major tile order, each tile 512 bytes of row-major nibbles (even element low).
    /// 5-bit: 32×64 tile pairs of 1280 bytes: the low nibbles of the left and right 32×32 halves (512 bytes each, as for 4-bit),
    /// then a 256-byte plane holding bit 4, one 64-bit row per tile row, LSB-first.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int NfCodeMac(ReadOnlySpan<byte> pay, int bits, int k, int row, int col)
    {
        int tr = row >> 5, r = row & 31;
        if (bits == 4)
        {
            long tile = (long)tr * (k >> 5) + (col >> 5);
            int e = (r << 5) | (col & 31);
            return (pay[(int)(tile * 512 + (e >> 1))] >> ((e & 1) << 2)) & 0xF;
        }
        if (bits == 5)
        {
            long pair = (long)tr * (k >> 6) + (col >> 6);
            int c64 = col & 63, half = c64 >> 5;
            int e = (r << 5) | (c64 & 31);
            long b = pair * 1280;
            int lo = (pay[(int)(b + half * 512 + (e >> 1))] >> ((e & 1) << 2)) & 0xF;
            int bit = (r << 6) | c64;
            int hi = (pay[(int)(b + 1024 + (bit >> 3))] >> (bit & 7)) & 1;
            return lo | (hi << 4);
        }
        throw new ArgumentOutOfRangeException(nameof(bits));
    }

    /// <summary>Scale index of element (<paramref name="row"/>, <paramref name="col"/>): server <c>[N][K/G]</c>; Mac <c>[N/32][K/G][32]</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int NfScaleIndex(Neutrino2Flavor flavor, int group, int k, int row, int col) =>
        flavor == Neutrino2Flavor.Server
            ? row * (k / group) + col / group
            : ((row >> 5) * (k / group) + col / group) * 32 + (row & 31);

    /// <summary>Decodes one row of an nf tensor into <paramref name="dst"/> (length K): <c>w = sc · levels[code]</c>.</summary>
    public static void DecodeNfRow(Neutrino2Flavor flavor, ReadOnlySpan<byte> pay, ReadOnlySpan<byte> scF16, int bits, int group, int k,
        int row, Span<float> dst)
    {
        ReadOnlySpan<float> lv = NfLevels(bits);
        ReadOnlySpan<Half> sc = MemoryMarshal.Cast<byte, Half>(scF16);
        for (int c = 0; c < k; c++)
        {
            int code = flavor == Neutrino2Flavor.Server ? NfCodeServer(pay, bits, k, row, c) : NfCodeMac(pay, bits, k, row, c);
            dst[c] = (float)sc[NfScaleIndex(flavor, group, k, row, c)] * lv[code];
        }
    }

    /// <summary>
    /// <c>y[row] = Σ_c W'[row,c]·xRot[c]</c> for one row, decoding in registers (no row buffer). <paramref name="xRot"/> must already be
    /// rotated with <see cref="ApplyR51"/>. Accumulates in F32.
    /// </summary>
    public static float DotNfRow(Neutrino2Flavor flavor, ReadOnlySpan<byte> pay, ReadOnlySpan<byte> scF16, int bits, int group, int k,
        int row, ReadOnlySpan<float> xRot)
    {
        ReadOnlySpan<float> lv = NfLevels(bits);
        ReadOnlySpan<Half> sc = MemoryMarshal.Cast<byte, Half>(scF16);
        float total = 0;
        for (int g0 = 0; g0 < k; g0 += group)
        {
            float acc = 0;
            for (int c = g0; c < g0 + group; c++)
            {
                int code = flavor == Neutrino2Flavor.Server ? NfCodeServer(pay, bits, k, row, c) : NfCodeMac(pay, bits, k, row, c);
                acc += lv[code] * xRot[c];
            }
            total += (float)sc[NfScaleIndex(flavor, group, k, row, g0)] * acc;
        }
        return total;
    }

    /// <summary>
    /// EoRA low-rank correction for one output row: <c>Σ_r A[row,r]·(B·x)[r]</c>, with <paramref name="bx"/> = <c>B·x</c> computed once on the
    /// <b>unrotated</b> input (A, B are f16, A row-major [N, R]).
    /// </summary>
    public static float EoraRow(ReadOnlySpan<byte> aF16, int rank, int row, ReadOnlySpan<float> bx)
    {
        ReadOnlySpan<Half> a = MemoryMarshal.Cast<byte, Half>(aF16).Slice(row * rank, rank);
        float s = 0;
        for (int r = 0; r < rank; r++) s += (float)a[r] * bx[r];
        return s;
    }

    // ------------------------------------------------------------------ q8_g64 (server side tensors)

    /// <summary>
    /// Decodes a server <c>side_v51</c> <c>q8_g64</c> blob: <paramref name="qLen"/> unsigned codes, then one f16 scale per
    /// <paramref name="group"/> codes; <c>w = (q − 128) · sc</c>.
    /// </summary>
    public static void DecodeQ8G64(ReadOnlySpan<byte> blob, int qLen, int group, Span<float> dst)
    {
        if (qLen % group != 0 || blob.Length != qLen + qLen / group * 2) throw new InvalidDataException("Bad q8_g64 blob geometry.");
        ReadOnlySpan<Half> sc = MemoryMarshal.Cast<byte, Half>(blob.Slice(qLen));
        for (int i = 0; i < qLen; i++) dst[i] = (blob[i] - 128) * (float)sc[i / group];
    }

    // ------------------------------------------------------------------ hyb_l16_tb trellis (experts, vocab tail)

    /// <summary>
    /// Scale that turns the <c>lut/32</c> codewords into a <b>unit-RMS</b> codebook: <c>32 / rms(lut)</c> over the whole int8 LUT
    /// (0.8648 for <c>exp_lut_i8</c>, 0.8857 for <c>vocab_lut_i8</c>). Identified against the fermion runtime (#2498): a global expert
    /// scale sweep has its KL minimum at 0.84-0.85, between this value and the 0.82 RMS of the codewords the fitted hash selects. The
    /// decode is <c>w = alpha[row] · cb[h(state)] · TrellisCodebookNorm</c>.
    /// </summary>
    public static float TrellisCodebookNorm(ReadOnlySpan<sbyte> lut)
    {
        double ss = 0;
        foreach (sbyte v in lut) ss += (double)v * v;
        return (float)(32.0 / Math.Sqrt(ss / lut.Length));
    }

    /// <summary>Weights per trellis block (one tail-biting trellis).</summary>
    public const int TrellisBlockWeights = 576;

    /// <summary>Steps per trellis block (4 weights per step).</summary>
    public const int TrellisSteps = 144;

    /// <summary>Bytes of one server trellis block at <paramref name="rate"/> bits per 4-weight step.</summary>
    public static int TrellisBlockBytes(int rate) => TrellisSteps * rate / 8;

    /// <summary>
    /// The 16-bit trellis states of one <b>server</b> block: the payload is an MSB-first bitstream of <c>144·rate</c> bits; step
    /// <c>t</c>'s state is the cyclic 16-bit window that <i>ends</i> at bit <c>(t+1)·rate</c>, first bit most significant
    /// (tail-biting, so the first steps wrap to the end of the block).
    /// </summary>
    /// <remarks>
    /// The state-to-codeword map <c>h</c> is not published; <see cref="Neutrino2TrellisHash"/> holds a black-box fit of it (see
    /// <c>docs/NEUTRINO2_FORMAT.md</c>, "The trellis hash"). This method covers the verified part: bit order, window position and
    /// tail-biting.
    /// </remarks>
    public static void TrellisStates(ReadOnlySpan<byte> block, int rate, Span<ushort> states)
    {
        if (rate < 4 || rate > 8) throw new ArgumentOutOfRangeException(nameof(rate));
        int nbits = TrellisSteps * rate;
        if (block.Length != nbits / 8) throw new ArgumentException("Block length does not match the rate.", nameof(block));
        if (states.Length < TrellisSteps) throw new ArgumentException("states too short.", nameof(states));
        for (int t = 0; t < TrellisSteps; t++)
        {
            int start = (t + 1) * rate - 16;
            int s = 0;
            for (int j = 0; j < 16; j++)
            {
                int pos = start + j;
                pos = ((pos % nbits) + nbits) % nbits;
                s = (s << 1) | ((block[pos >> 3] >> (7 - (pos & 7))) & 1);
            }
            states[t] = (ushort)s;
        }
    }

    /// <summary>
    /// Expands the 1024×4 int8 <c>lut_i8</c> into the 16384×4 codebook the Mac file ships as <c>*_cb128k</c>:
    /// entry <c>t·1024 + j</c> = <c>lut[j]</c> rotated left by <c>t &gt;&gt; 2</c> elements, element 0 negated if <c>t &amp; 1</c>,
    /// element 1 negated if <c>t &amp; 2</c>, all divided by 32. (Verified exhaustively against both Mac codebooks.)
    /// </summary>
    /// <remarks>Reference/oracle only: production kernels must index <c>lut_i8</c> and apply the rotate and signs in registers
    /// rather than keep this 256 KB F32 table (precision rule 1).</remarks>
    internal static void ExpandTrellisCodebook(ReadOnlySpan<sbyte> lut, Span<float> cb)
    {
        if (lut.Length != 1024 * 4 || cb.Length != 16384 * 4) throw new ArgumentException("lut must be 1024×4 and cb 16384×4.");
        for (int t = 0; t < 16; t++)
        {
            int rotl = t >> 2;
            for (int j = 0; j < 1024; j++)
            {
                int o = (t * 1024 + j) * 4;
                for (int e = 0; e < 4; e++) cb[o + e] = lut[j * 4 + ((e + rotl) & 3)] / 32f;
                if ((t & 1) != 0) cb[o] = -cb[o];
                if ((t & 2) != 0) cb[o + 1] = -cb[o + 1];
            }
        }
    }

    /// <summary>
    /// Codeword <paramref name="index"/> (0..16383) of the expanded trellis codebook, derived from the 1024×4 int8
    /// <c>lut_i8</c> in registers (no expanded table): <c>t = index &gt;&gt; 10</c> selects rotate-left by <c>t &gt;&gt; 2</c> and the
    /// sign flips of elements 0 (<c>t &amp; 1</c>) and 1 (<c>t &amp; 2</c>); the result is divided by 32. Equal to
    /// <see cref="ExpandTrellisCodebook"/> row <paramref name="index"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void TrellisCodebookEntry(ReadOnlySpan<sbyte> lut, int index, Span<float> dst4)
    {
        int t = index >> 10, j = (index & 1023) * 4, rotl = t >> 2;
        const float inv = 1f / 32f;
        float e0 = lut[j + (rotl & 3)] * inv, e1 = lut[j + ((1 + rotl) & 3)] * inv;
        dst4[0] = (t & 1) != 0 ? -e0 : e0;
        dst4[1] = (t & 2) != 0 ? -e1 : e1;
        dst4[2] = lut[j + ((2 + rotl) & 3)] * inv;
        dst4[3] = lut[j + ((3 + rotl) & 3)] * inv;
    }

    /// <summary>
    /// Codeword of a 16-bit trellis code (#2498), derived from the 1024×4 int8 <c>lut_i8</c> in registers: <c>j = code &amp; 1023</c>
    /// selects the lut row, <c>s = (code &gt;&gt; 10) &amp; 15</c> the signs (bit <c>3 − e</c> negates element <c>e</c>) and
    /// <c>r = code &gt;&gt; 14</c> a rotate-left by <c>r</c> elements; the result is divided by 32. The state→code map
    /// (<see cref="Neutrino2TrellisHash"/>) is a bijection onto all 65,536 codes, measured by probing Fermion's runtime.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void TrellisCodeword(ReadOnlySpan<sbyte> lut, int code, Span<float> dst4)
    {
        int j = (code & 1023) * 4, sg = (code >> 10) & 15, r = code >> 14;
        const float inv = 1f / 32f;
        for (int e = 0; e < 4; e++)
        {
            float v = lut[j + ((e + r) & 3)] * inv;
            dst4[e] = ((sg >> (3 - e)) & 1) != 0 ? -v : v;
        }
    }

    /// <summary>
    /// Decodes one server trellis block (576 weights) to <paramref name="dst"/>: weights <c>4t..4t+3</c> =
    /// <paramref name="scale"/> · codeword(<paramref name="hash"/>[state<sub>t</sub>]). <paramref name="scale"/> is the block's
    /// output-row <c>alpha</c> (provisional, see the format doc). Reference/oracle decoder: kernels should use
    /// <see cref="DotTrellisBlock"/>.
    /// </summary>
    [SkipLocalsInit]
    public static void DecodeTrellisBlock(ReadOnlySpan<byte> block, int rate, ReadOnlySpan<sbyte> lut, ReadOnlySpan<ushort> hash,
        float scale, Span<float> dst)
    {
        if (dst.Length < TrellisBlockWeights) throw new ArgumentException("dst too short.", nameof(dst));
        Span<ushort> st = stackalloc ushort[TrellisSteps];
        TrellisStates(block, rate, st);
        for (int t = 0; t < TrellisSteps; t++)
        {
            var d = dst.Slice(t * 4, 4);
            TrellisCodeword(lut, hash[st[t]], d);
            for (int e = 0; e < 4; e++) d[e] *= scale;
        }
    }

    /// <summary>
    /// Dot product of one server trellis block (576 weights, read in place) with <paramref name="x"/> (576 activations in the
    /// rotated basis), F32 accumulation, times <paramref name="scale"/>.
    /// </summary>
    [SkipLocalsInit]
    public static float DotTrellisBlock(ReadOnlySpan<byte> block, int rate, ReadOnlySpan<sbyte> lut, ReadOnlySpan<ushort> hash,
        float scale, ReadOnlySpan<float> x)
    {
        if (x.Length < TrellisBlockWeights) throw new ArgumentException("x too short.", nameof(x));
        Span<ushort> st = stackalloc ushort[TrellisSteps];
        Span<float> c = stackalloc float[4];
        TrellisStates(block, rate, st);
        float acc = 0;
        for (int t = 0; t < TrellisSteps; t++)
        {
            TrellisCodeword(lut, hash[st[t]], c);
            int o = t * 4;
            acc += c[0] * x[o] + c[1] * x[o + 1] + c[2] * x[o + 2] + c[3] * x[o + 3];
        }
        return acc * scale;
    }

    // ------------------------------------------------------------------ helpers

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ReadBitsLsb(ReadOnlySpan<byte> q, long bitPos, int width)
    {
        int byteIx = (int)(bitPos >> 3), sh = (int)(bitPos & 7);
        int v = q[byteIx];
        if (byteIx + 1 < q.Length) v |= q[byteIx + 1] << 8;
        return (v >> sh) & ((1 << width) - 1);
    }

    /// <summary>Reads f16 element <paramref name="i"/> of a little-endian f16 span.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float F16(ReadOnlySpan<byte> b, int i) => (float)BinaryPrimitives.ReadHalfLittleEndian(b.Slice(i * 2, 2));
}
