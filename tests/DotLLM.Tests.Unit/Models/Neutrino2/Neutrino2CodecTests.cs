using System.Runtime.InteropServices;
using DotLLM.Models.Neutrino2;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Neutrino2;

/// <summary>Neutrino-2 scalar reference codecs (#2498) against independent synthetic oracles.</summary>
public sealed class Neutrino2CodecTests
{
    // ------------------------------------------------------------------ r51

    private static double[,] Sylvester(int n)
    {
        var h = new double[n, n];
        h[0, 0] = 1;
        for (int s = 1; s < n; s <<= 1)
            for (int i = 0; i < s; i++)
                for (int j = 0; j < s; j++)
                {
                    double v = h[i, j];
                    h[i, j + s] = v; h[i + s, j] = v; h[i + s, j + s] = -v;
                }
        return h;
    }

    private static float[] RandomOrthogonal(int k, Random rng)
    {
        var m = new double[k, k];
        for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) m[i, j] = rng.NextDouble() * 2 - 1;
        for (int i = 0; i < k; i++)
        {
            for (int p = 0; p < i; p++)
            {
                double d = 0; for (int j = 0; j < k; j++) d += m[i, j] * m[p, j];
                for (int j = 0; j < k; j++) m[i, j] -= d * m[p, j];
            }
            double nrm = 0; for (int j = 0; j < k; j++) nrm += m[i, j] * m[i, j];
            nrm = Math.Sqrt(nrm); for (int j = 0; j < k; j++) m[i, j] /= nrm;
        }
        var q = new float[k * k];
        for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) q[i * k + j] = (float)m[i, j];
        return q;
    }

    [Theory]
    [InlineData(3, 8)]
    [InlineData(9, 16)]
    public void ApplyR51_EqualsDenseKroneckerTimesSigns(int k, int m)
    {
        var rng = new Random(1234 + k);
        int n = k * m;
        float[] q = RandomOrthogonal(k, rng);
        float[] s = Enumerable.Range(0, n).Select(_ => rng.Next(2) == 0 ? -1f : 1f).ToArray();
        float[] x = Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();

        // Oracle: T = (Q ⊗ H/√m) · diag(s), as a dense n×n matrix.
        double[,] h = Sylvester(m);
        double inv = 1 / Math.Sqrt(m);
        var want = new double[n];
        for (int a = 0; a < k; a++)
            for (int b = 0; b < m; b++)
            {
                double acc = 0;
                for (int a2 = 0; a2 < k; a2++)
                    for (int b2 = 0; b2 < m; b2++)
                        acc += q[a * k + a2] * h[b, b2] * inv * s[a2 * m + b2] * x[a2 * m + b2];
                want[a * m + b] = acc;
            }

        float[] got = (float[])x.Clone();
        Neutrino2Codecs.ApplyR51(got, s, q, k);
        for (int i = 0; i < n; i++) Assert.True(Math.Abs(got[i] - want[i]) < 1e-5, $"i={i}: {got[i]} vs {want[i]}");
    }

    [Fact]
    public void Fwht_IsOrthonormalSylvester()
    {
        float[] v = [1, 0, 0, 0, 0, 0, 0, 0];
        Neutrino2Codecs.Fwht(v);
        Assert.All(v, x => Assert.Equal(1 / MathF.Sqrt(8), x, 6));
        v = [0, 1, 0, 0];
        Neutrino2Codecs.Fwht(v);
        Assert.Equal([0.5f, -0.5f, 0.5f, -0.5f], v); // column 1 of H4 = (1,-1,1,-1)
        v = [0, 0, 1, 0];
        Neutrino2Codecs.Fwht(v);
        Assert.Equal([0.5f, 0.5f, -0.5f, -0.5f], v); // column 2 of H4 = (1,1,-1,-1)
    }

    // ------------------------------------------------------------------ nf

    [Fact]
    public void NfLevels_AreSymmetricAndAscending()
    {
        foreach (int bits in new[] { 3, 4, 5 })
        {
            var lv = Neutrino2Codecs.NfLevels(bits).ToArray();
            Assert.Equal(1 << bits, lv.Length);
            for (int i = 0; i < lv.Length; i++) Assert.Equal(-lv[i], lv[lv.Length - 1 - i]);
            for (int i = 1; i < lv.Length; i++) Assert.True(lv[i] > lv[i - 1]);
        }
        // Lloyd-Max N(0,1), 16 levels, Max (1960): outermost 2.7326, innermost 0.1284.
        Assert.Equal(2.7326f, Neutrino2Codecs.Nf4Levels[15]);
        Assert.Equal(0.1284f, Neutrino2Codecs.Nf4Levels[8]);
    }

    /// <summary>Writes codes into the server row-major layout (independent of the decoder's index arithmetic).</summary>
    private static byte[] PackServer(int[,] codes, int bits)
    {
        int n = codes.GetLength(0), k = codes.GetLength(1);
        var bitsList = new List<bool>();
        var bytes = new byte[(long)n * k * bits / 8];
        if (bits == 4)
        {
            int i = 0;
            for (int r = 0; r < n; r++)
                for (int c = 0; c < k; c += 2, i++)
                    bytes[i] = (byte)(codes[r, c] | (codes[r, c + 1] << 4));
            return bytes;
        }
        for (int r = 0; r < n; r++)
            for (int c = 0; c < k; c++)
                for (int b = 0; b < bits; b++) bitsList.Add(((codes[r, c] >> b) & 1) != 0);
        for (int i = 0; i < bitsList.Count; i++) if (bitsList[i]) bytes[i / 8] |= (byte)(1 << (i % 8));
        return bytes;
    }

    /// <summary>Writes codes into the Mac tiled layout, built tile by tile.</summary>
    private static byte[] PackMac(int[,] codes, int bits)
    {
        int n = codes.GetLength(0), k = codes.GetLength(1);
        var outp = new List<byte>();
        if (bits == 4)
        {
            for (int tr = 0; tr < n / 32; tr++)
                for (int tc = 0; tc < k / 32; tc++)
                    for (int r = 0; r < 32; r++)
                        for (int c = 0; c < 32; c += 2)
                            outp.Add((byte)(codes[tr * 32 + r, tc * 32 + c] | (codes[tr * 32 + r, tc * 32 + c + 1] << 4)));
            return outp.ToArray();
        }
        for (int tr = 0; tr < n / 32; tr++)
            for (int tp = 0; tp < k / 64; tp++)
            {
                for (int half = 0; half < 2; half++)
                    for (int r = 0; r < 32; r++)
                        for (int c = 0; c < 32; c += 2)
                        {
                            int col = tp * 64 + half * 32 + c;
                            outp.Add((byte)((codes[tr * 32 + r, col] & 15) | ((codes[tr * 32 + r, col + 1] & 15) << 4)));
                        }
                for (int r = 0; r < 32; r++)
                    for (int byteIx = 0; byteIx < 8; byteIx++)
                    {
                        int v = 0;
                        for (int b = 0; b < 8; b++) v |= ((codes[tr * 32 + r, tp * 64 + byteIx * 8 + b] >> 4) & 1) << b;
                        outp.Add((byte)v);
                    }
            }
        return outp.ToArray();
    }

    private static byte[] Scales(int count, Random rng) =>
        MemoryMarshal.AsBytes(Enumerable.Range(0, count).Select(_ => (Half)(0.01 + rng.NextDouble() * 0.02)).ToArray().AsSpan()).ToArray();

    /// <summary>Reorders server-layout scales [N][K/G] into the Mac order [N/32][K/G][32].</summary>
    private static byte[] MacScales(byte[] server, int n, int groups)
    {
        var s = MemoryMarshal.Cast<byte, Half>(server);
        var m = new Half[s.Length];
        for (int r = 0; r < n; r++) for (int g = 0; g < groups; g++) m[((r / 32) * groups + g) * 32 + r % 32] = s[r * groups + g];
        return MemoryMarshal.AsBytes(m.AsSpan()).ToArray();
    }

    [Theory]
    [InlineData(4, 128)]
    [InlineData(5, 64)]
    public void Nf_ServerAndMacLayouts_DecodeToTheSameMatrix_AndMatchTheCodes(int bits, int group)
    {
        const int n = 64, k = 256;
        var rng = new Random(77 + bits);
        var codes = new int[n, k];
        for (int r = 0; r < n; r++) for (int c = 0; c < k; c++) codes[r, c] = rng.Next(1 << bits);
        byte[] sPay = PackServer(codes, bits), mPay = PackMac(codes, bits);
        byte[] sSc = Scales(n * (k / group), rng), mSc = MacScales(sSc, n, k / group);
        var lv = Neutrino2Codecs.NfLevels(bits);
        var sc = MemoryMarshal.Cast<byte, Half>(sSc);

        var rowS = new float[k];
        var rowM = new float[k];
        float[] x = Enumerable.Range(0, k).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        for (int r = 0; r < n; r++)
        {
            Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, sPay, sSc, bits, group, k, r, rowS);
            Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Mac, mPay, mSc, bits, group, k, r, rowM);
            double dot = 0;
            for (int c = 0; c < k; c++)
            {
                float want = (float)sc[r * (k / group) + c / group] * lv[codes[r, c]];
                Assert.Equal(want, rowS[c]);
                Assert.Equal(want, rowM[c]);
                dot += want * x[c];
            }
            float dS = Neutrino2Codecs.DotNfRow(Neutrino2Flavor.Server, sPay, sSc, bits, group, k, r, x);
            float dM = Neutrino2Codecs.DotNfRow(Neutrino2Flavor.Mac, mPay, mSc, bits, group, k, r, x);
            Assert.True(Math.Abs(dS - dot) < 1e-4 && Math.Abs(dM - dot) < 1e-4, $"row {r}: {dS} {dM} vs {dot}");
        }
    }

    [Fact]
    public void NfGroupSize_DerivesFromScaleCount()
    {
        Assert.Equal(128, Neutrino2Codecs.NfGroupSize(3072, 2304, 55296));
        Assert.Equal(64, Neutrino2Codecs.NfGroupSize(1024, 2304, 36864));
        Assert.Throws<InvalidDataException>(() => Neutrino2Codecs.NfGroupSize(3072, 2304, 55297));
    }

    // ------------------------------------------------------------------ q8_g64

    [Fact]
    public void Q8G64_IsOffsetBinaryTimesGroupScale()
    {
        var blob = new byte[128 + 4];
        for (int i = 0; i < 128; i++) blob[i] = (byte)i;
        MemoryMarshal.Write(blob.AsSpan(128), (Half)0.5f);
        MemoryMarshal.Write(blob.AsSpan(130), (Half)(-2f));
        var dst = new float[128];
        Neutrino2Codecs.DecodeQ8G64(blob, 128, 64, dst);
        Assert.Equal((0 - 128) * 0.5f, dst[0]);
        Assert.Equal((63 - 128) * 0.5f, dst[63]);
        Assert.Equal((64 - 128) * -2f, dst[64]);
        Assert.Equal((127 - 128) * -2f, dst[127]);
    }

    // ------------------------------------------------------------------ trellis

    [Theory]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(8)]
    public void TrellisStates_MatchATailBitingShiftRegister(int rate)
    {
        // Oracle: a 16-bit shift register fed `rate` bits per step from an MSB-first stream, primed by running the whole
        // block once (tail-biting), recording the register after each step on the second pass.
        var rng = new Random(rate);
        int nbits = Neutrino2Codecs.TrellisSteps * rate;
        var block = new byte[nbits / 8];
        rng.NextBytes(block);
        int Bit(int p) => (block[p >> 3] >> (7 - (p & 7))) & 1;

        int reg = 0;
        var want = new ushort[Neutrino2Codecs.TrellisSteps];
        for (int pass = 0; pass < 2; pass++)
            for (int t = 0; t < Neutrino2Codecs.TrellisSteps; t++)
            {
                for (int j = 0; j < rate; j++) reg = ((reg << 1) | Bit(t * rate + j)) & 0xFFFF;
                if (pass == 1) want[t] = (ushort)reg;
            }

        var got = new ushort[Neutrino2Codecs.TrellisSteps];
        Neutrino2Codecs.TrellisStates(block, rate, got);
        Assert.Equal(want, got);
    }

    [Fact]
    public void ExpandTrellisCodebook_RotatesAndNegates()
    {
        var lut = new sbyte[4096];
        for (int j = 0; j < 1024; j++) for (int e = 0; e < 4; e++) lut[j * 4 + e] = (sbyte)((j * 7 + e * 13) % 251 - 125);
        var cb = new float[16384 * 4];
        Neutrino2Codecs.ExpandTrellisCodebook(lut, cb);
        int j0 = 321;
        float L(int e) => lut[j0 * 4 + e] / 32f;
        float[] Row(int t) => cb.AsSpan((t * 1024 + j0) * 4, 4).ToArray();
        Assert.Equal([L(0), L(1), L(2), L(3)], Row(0));
        Assert.Equal([-L(0), L(1), L(2), L(3)], Row(1));
        Assert.Equal([L(0), -L(1), L(2), L(3)], Row(2));
        Assert.Equal([-L(1), L(2), L(3), L(0)], Row(5));   // rotl 1, negate element 0
        Assert.Equal([-L(2), -L(3), L(0), L(1)], Row(11)); // rotl 2, negate elements 0 and 1
        Assert.Equal([L(3), -L(0), L(1), L(2)], Row(14));  // rotl 3, negate element 1
    }
}

public sealed class Neutrino2TrellisDecodeTests
{
    [Fact]
    public void TrellisCodebookNorm_MakesTheCodebookUnitRms()
    {
        // ±32 everywhere is already unit RMS after /32; a mixed LUT must come out at exactly 1 after scaling.
        var flat = new sbyte[4096];
        for (int i = 0; i < flat.Length; i++) flat[i] = (sbyte)(i % 2 == 0 ? 32 : -32);
        Assert.Equal(1f, Neutrino2Codecs.TrellisCodebookNorm(flat), 6);
        var lut = RandomLut(7);
        float k = Neutrino2Codecs.TrellisCodebookNorm(lut);
        double ss = 0;
        foreach (sbyte v in lut) ss += Math.Pow(v / 32.0 * k, 2);
        Assert.Equal(1.0, Math.Sqrt(ss / lut.Length), 5);
    }

    private static sbyte[] RandomLut(int seed)
    {
        var rng = new Random(seed);
        var lut = new sbyte[4096];
        for (int i = 0; i < lut.Length; i++) lut[i] = (sbyte)rng.Next(-127, 128);
        return lut;
    }

    [Fact]
    public void TrellisCodebookEntry_EqualsExpandedCodebook_ForEveryIndex()
    {
        var lut = RandomLut(7);
        var cb = new float[16384 * 4];
        Neutrino2Codecs.ExpandTrellisCodebook(lut, cb);
        Span<float> c = stackalloc float[4];
        for (int i = 0; i < 16384; i++)
        {
            Neutrino2Codecs.TrellisCodebookEntry(lut, i, c);
            for (int e = 0; e < 4; e++) Assert.Equal(cb[i * 4 + e], c[e]);
        }
    }

    [Fact]
    public void TrellisCodeword_DecodesRowRotationAndSigns()
    {
        var lut = RandomLut(11);
        Span<float> c = stackalloc float[4];
        // code = rot << 14 | signs << 10 | row; sign bit (3 - e) negates element e; rotate-left by rot.
        foreach (var (row, sg, rot) in new[] { (0, 0, 0), (5, 0b1000, 0), (77, 0b0001, 1), (1023, 0b0110, 2), (512, 0b1111, 3), (300, 0b1010, 3) })
        {
            Neutrino2Codecs.TrellisCodeword(lut, rot << 14 | sg << 10 | row, c);
            for (int e = 0; e < 4; e++)
            {
                float want = lut[row * 4 + ((e + rot) & 3)] / 32f * (((sg >> (3 - e)) & 1) != 0 ? -1 : 1);
                Assert.Equal(want, c[e]);
            }
        }
    }

    [Fact]
    public void MeasuredCodeTable_IsPinned_AndABijection()
    {
        var map = Neutrino2TrellisHash.Map;
        Assert.Equal(65536, map.Length);
        var bytes = System.Runtime.InteropServices.MemoryMarshal.AsBytes(map).ToArray();
        // Pins the probed table (docs/NEUTRINO2_FORMAT.md, "The trellis hash"): a re-probe must update this hash and the doc together.
        Assert.Equal("ccd348ae7dae39b0ad8407208dfc8ed6c1fb1da57615c52a2bc4d327c348e2ab",
            Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes)));
        var seen = new bool[65536];
        foreach (ushort v in map) { Assert.False(seen[v], $"code {v} used twice"); seen[v] = true; }
    }

    [Theory]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(8)]
    public void DotTrellisBlock_EqualsDecodedBlockDot(int rate)
    {
        var lut = RandomLut(rate);
        var rng = new Random(100 + rate);
        var block = new byte[Neutrino2Codecs.TrellisBlockBytes(rate)];
        rng.NextBytes(block);
        var x = Enumerable.Range(0, 576).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        var w = new float[576];
        Neutrino2Codecs.DecodeTrellisBlock(block, rate, lut, Neutrino2TrellisHash.Map, 0.37f, w);
        double want = 0;
        for (int i = 0; i < 576; i++) want += w[i] * x[i];
        float got = Neutrino2Codecs.DotTrellisBlock(block, rate, lut, Neutrino2TrellisHash.Map, 0.37f, x);
        Assert.Equal(want, got, 1e-3);
        // Decode must follow the state stream: codeword t equals the table entry for state t.
        Span<ushort> st = stackalloc ushort[144];
        Neutrino2Codecs.TrellisStates(block, rate, st);
        Span<float> c = stackalloc float[4];
        Neutrino2Codecs.TrellisCodeword(lut, Neutrino2TrellisHash.Map[st[17]], c);
        for (int e = 0; e < 4; e++) Assert.Equal(c[e] * 0.37f, w[17 * 4 + e], 1e-6);
    }
}

public sealed class Neutrino2VocabCodecTests
{
    [Theory]
    [InlineData(3, 8)]
    [InlineData(9, 16)]
    public void ApplyR51Inverse_UndoesApplyR51_AndIsNotTheForwardTransform(int k, int m)
    {
        int n = k * m; var rng = new Random(n);
        float[] sg = Enumerable.Range(0, n).Select(_ => rng.Next(2) == 0 ? -1f : 1f).ToArray();
        // a random orthogonal Q from Gram-Schmidt
        var q = new double[k, k];
        for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) q[i, j] = rng.NextDouble() - 0.5;
        for (int i = 0; i < k; i++)
        {
            for (int p = 0; p < i; p++) { double d = 0; for (int j = 0; j < k; j++) d += q[i, j] * q[p, j]; for (int j = 0; j < k; j++) q[i, j] -= d * q[p, j]; }
            double nn = 0; for (int j = 0; j < k; j++) nn += q[i, j] * q[i, j]; nn = Math.Sqrt(nn); for (int j = 0; j < k; j++) q[i, j] /= nn;
        }
        float[] qf = new float[k * k]; for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) qf[i * k + j] = (float)q[i, j];
        float[] x = Enumerable.Range(0, n).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        float[] y = (float[])x.Clone();
        Neutrino2Codecs.ApplyR51(y, sg, qf, k);
        Neutrino2Codecs.ApplyR51Inverse(y, sg, qf, k);
        for (int i = 0; i < n; i++) Assert.Equal(x[i], y[i], 1e-4);
        float[] z = (float[])x.Clone();
        Neutrino2Codecs.ApplyR51Inverse(z, sg, qf, k);
        float[] w = (float[])x.Clone();
        Neutrino2Codecs.ApplyR51(w, sg, qf, k);
        Assert.True(z.Zip(w).Max(p => Math.Abs(p.First - p.Second)) > 1e-2, "inverse equals forward: the test cannot see a wrong inverse");
    }

    [Fact]
    public void NfCodeServer_3Bit_IsLsbFirstStream()
    {
        var rng = new Random(3);
        int k = 128, rows = 2; var codes = new int[rows * k];
        for (int i = 0; i < codes.Length; i++) codes[i] = rng.Next(8);
        var bytes = new byte[codes.Length * 3 / 8];
        for (int i = 0; i < codes.Length; i++) for (int b = 0; b < 3; b++) if (((codes[i] >> b) & 1) != 0) bytes[(i * 3 + b) >> 3] |= (byte)(1 << ((i * 3 + b) & 7));
        for (int r = 0; r < rows; r++) for (int c = 0; c < k; c++) Assert.Equal(codes[r * k + c], Neutrino2Codecs.NfCodeServer(bytes, 3, k, r, c));
    }
}
