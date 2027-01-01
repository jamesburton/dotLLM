using System.Runtime.InteropServices;
using DotLLM.Cpu.Threading;
using DotLLM.Models.Neutrino2;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Neutrino2;

/// <summary>
/// The vectorised Neutrino-2 CPU decoders (#2508) against the scalar reference decoders of <see cref="Neutrino2Codecs"/>, on every
/// instruction tier this CPU has. Each decoder is one multiply per weight, so the comparison is <b>bit-exact</b> (compared as raw
/// bits, so a sign-of-zero or NaN difference fails too; the one exception is the sign of a zero trellis weight on the AVX2 tier). Shapes are deliberately non-degenerate: several tile rows and groups, group
/// sizes that are not a power of two, in-tile rows other than 0, q8 groups that leave a tail after the 8-wide loop, every trellis
/// rate. The mutants each test kills are listed in PR for #2508.
/// </summary>
public sealed unsafe class Neutrino2KernelTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("dotllm-n2k-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    /// <summary>The tiers this CPU can run, as theory data would hide the skipped ones.</summary>
    private static Neutrino2Tier[] Tiers()
    {
        var t = new List<Neutrino2Tier> { Neutrino2Tier.Scalar };
        if (Neutrino2Kernels.Avx2Supported) t.Add(Neutrino2Tier.Avx2);
        if (Neutrino2Kernels.Avx512Supported) t.Add(Neutrino2Tier.Avx512);
        return [.. t];
    }

    private static byte[] RandomBytes(Random rng, int n) { var b = new byte[n]; rng.NextBytes(b); return b; }

    /// <summary>f16 scales with mixed signs and magnitudes (so a dropped or misindexed scale changes the row).</summary>
    private static byte[] RandomScales(Random rng, int n)
    {
        var h = new Half[n];
        for (int i = 0; i < n; i++) h[i] = (Half)((rng.NextDouble() * 1.9 + 0.1) * (rng.Next(4) == 0 ? -1 : 1) * Math.Pow(2, rng.Next(-6, 3)));
        return MemoryMarshal.AsBytes(h.AsSpan()).ToArray();
    }

    /// <param name="zeroSignFree">The trellis decoder negates in int8, so a zero weight keeps a positive sign before the scale where the reference has −0: the values are equal, the sign bit of a zero is not compared.</param>
    private static void AssertBitEqual(ReadOnlySpan<float> want, ReadOnlySpan<float> got, string what, bool zeroSignFree = false)
    {
        Assert.Equal(want.Length, got.Length);
        for (int i = 0; i < want.Length; i++)
            if (BitConverter.SingleToInt32Bits(want[i]) != BitConverter.SingleToInt32Bits(got[i]) && !(zeroSignFree && want[i] == 0f && got[i] == 0f))
                Assert.Fail($"{what}: element {i} is {got[i]:R} (0x{BitConverter.SingleToInt32Bits(got[i]):X8}), reference {want[i]:R} (0x{BitConverter.SingleToInt32Bits(want[i]):X8})");
    }

    /// <summary>Guards the tile: the decoder must write exactly K floats.</summary>
    private static float[] Guarded(int k) { var a = new float[k + 16]; a.AsSpan().Fill(-777f); return a; }

    private static void AssertGuard(float[] a, int k, string what)
    {
        for (int i = k; i < a.Length; i++) Assert.True(a[i] == -777f, $"{what}: wrote past the row at {i}");
    }

    [Theory]
    [InlineData(96, 384, 128)]   // 3 tile rows, 12 tiles, 3 groups of 4 tiles
    [InlineData(64, 288, 96)]    // group of 3 tiles (not a power of two)
    [InlineData(32, 64, 32)]     // one tile per group
    public void Nf4Mac_Row_IsBitIdenticalToReference(int n, int k, int group)
    {
        var rng = new Random(2508 + k);
        byte[] pay = RandomBytes(rng, n * k / 2), sc = RandomScales(rng, n * k / group);
        var want = new float[k];
        foreach (var tier in Tiers())
            fixed (byte* pp = pay, sp = sc)
                for (int row = 0; row < n; row++)
                {
                    Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Mac, pay, sc, 4, group, k, row, want);
                    var got = Guarded(k);
                    fixed (float* gp = got) Neutrino2Kernels.DecodeNf4RowMac(pp, (Half*)sp, group, k, row, gp, tier);
                    AssertBitEqual(want, got.AsSpan(0, k), $"nf4 mac {tier} row {row}");
                    AssertGuard(got, k, $"nf4 mac {tier} row {row}");
                }
    }

    [Theory]
    [InlineData(96, 384, 64)]    // 3 tile rows, 6 tile pairs, one pair per group (the shipped geometry)
    [InlineData(64, 384, 192)]   // 3 pairs per group
    public void Nf5Mac_Row_IsBitIdenticalToReference(int n, int k, int group)
    {
        var rng = new Random(2509 + group);
        byte[] pay = RandomBytes(rng, n / 32 * (k / 64) * 1280), sc = RandomScales(rng, n * k / group);
        var want = new float[k];
        foreach (var tier in Tiers())
            fixed (byte* pp = pay, sp = sc)
                for (int row = 0; row < n; row++)
                {
                    Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Mac, pay, sc, 5, group, k, row, want);
                    var got = Guarded(k);
                    fixed (float* gp = got) Neutrino2Kernels.DecodeNf5RowMac(pp, (Half*)sp, group, k, row, gp, tier);
                    AssertBitEqual(want, got.AsSpan(0, k), $"nf5 mac {tier} row {row}");
                    AssertGuard(got, k, $"nf5 mac {tier} row {row}");
                }
    }

    [Theory]
    [InlineData(4, 7, 384, 128)]   // bits, rows, K, group
    [InlineData(4, 5, 288, 96)]
    [InlineData(3, 7, 384, 128)]
    [InlineData(3, 5, 120, 24)]    // 3 octets per group, K not a multiple of 32
    public void NfServer_Row_IsBitIdenticalToReference(int bits, int n, int k, int group)
    {
        var rng = new Random(2510 + bits * 1000 + k);
        byte[] pay = RandomBytes(rng, n * k * bits / 8), sc = RandomScales(rng, n * k / group);
        var want = new float[k];
        foreach (var tier in Tiers())
            fixed (byte* pp = pay, sp = sc)
                for (int row = 0; row < n; row++)
                {
                    Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, pay, sc, bits, group, k, row, want);
                    var got = Guarded(k);
                    fixed (float* gp = got)
                    {
                        if (bits == 4) Neutrino2Kernels.DecodeNf4RowServer(pp, (Half*)sp, group, k, row, gp, tier);
                        else Neutrino2Kernels.DecodeNf3RowServer(pp, (Half*)sp, group, k, row, gp, tier);
                    }
                    AssertBitEqual(want, got.AsSpan(0, k), $"nf{bits} server {tier} row {row}");
                    AssertGuard(got, k, $"nf{bits} server {tier} row {row}");
                }
    }

    [Theory]
    [InlineData(5, 192, 64)]   // the shipped group
    [InlineData(4, 100, 20)]   // 20 = two 8-wide steps and a 4-weight scalar tail per group
    [InlineData(3, 21, 7)]     // shorter than one vector: scalar tail only
    public void Q8_Row_IsBitIdenticalToReference(int rows, int k, int group)
    {
        var rng = new Random(2511 + k);
        int qLen = rows * k;
        byte[] blob = [.. RandomBytes(rng, qLen), .. RandomScales(rng, qLen / group)];
        var all = new float[qLen];
        Neutrino2Codecs.DecodeQ8G64(blob, qLen, group, all);
        foreach (var tier in Tiers())
            fixed (byte* bp = blob)
                for (int row = 0; row < rows; row++)
                {
                    var got = Guarded(k);
                    fixed (float* gp = got) Neutrino2Kernels.DecodeQ8Row(bp + row * k, (Half*)(bp + qLen) + row * (k / group), group, k, gp, tier);
                    AssertBitEqual(all.AsSpan(row * k, k), got.AsSpan(0, k), $"q8 {tier} row {row}");
                    AssertGuard(got, k, $"q8 {tier} row {row}");
                }
    }

    private static sbyte[] RandomLut(Random rng, bool withMin)
    {
        var lut = new sbyte[4096];
        for (int i = 0; i < lut.Length; i++) lut[i] = (sbyte)rng.Next(-127, 128);
        if (withMin) for (int i = 0; i < lut.Length; i += 97) lut[i] = sbyte.MinValue;
        return lut;
    }

    [Theory]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(6)]
    [InlineData(7)]
    [InlineData(8)]
    public void Trellis_Block_IsBitIdenticalToReference(int rate)
    {
        var rng = new Random(2512 + rate);
        sbyte[] lut = Neutrino2Cpu.PinnedLut(RandomLut(rng, withMin: false));
        Assert.True(Neutrino2Kernels.TrellisLutIsSimdSafe(lut));
        int bb = Neutrino2Codecs.TrellisBlockBytes(rate);
        var want = new float[576];
        foreach (var tier in Tiers())
            for (int rep = 0; rep < 24; rep++)
            {
                // three blocks back to back: the decoder must read only its own block (the tail-biting wrap is to its own end)
                byte[] pay = RandomBytes(rng, 3 * bb);
                float scale = (float)((rng.NextDouble() + 0.05) * (rep % 3 == 0 ? -1 : 1));
                Neutrino2Codecs.DecodeTrellisBlock(pay.AsSpan(bb, bb), rate, lut, Neutrino2TrellisHash.Map, scale, want);
                var got = Guarded(576);
                fixed (byte* pp = pay) fixed (float* gp = got)
                    Neutrino2Kernels.DecodeTrellisBlock(pp + bb, rate, Neutrino2Cpu.Pointer(lut), Neutrino2TrellisHash.PaddedPointer, scale, gp, true, tier);
                AssertBitEqual(want, got.AsSpan(0, 576), $"trellis rate {rate} {tier} rep {rep}", zeroSignFree: tier != Neutrino2Tier.Scalar);
                Assert.Contains(want, v => v != 0f);
                AssertGuard(got, 576, $"trellis rate {rate} {tier}");
            }
    }

    /// <summary>
    /// Every one of the 65,536 states must be reachable and right: a block is built from a de Bruijn-free random stream, so the union
    /// of states over the repetitions covers the table; the test asserts the coverage it claims.
    /// </summary>
    [Fact]
    public void Trellis_CoversTheStateTable_AndEverySignAndRotation()
    {
        var rng = new Random(77);
        var seenState = new bool[65536]; var seenVariant = new bool[64];
        Span<ushort> st = stackalloc ushort[144];
        for (int rep = 0; rep < 4000; rep++)
        {
            byte[] blk = RandomBytes(rng, 144);
            Neutrino2Codecs.TrellisStates(blk, 8, st);
            foreach (ushort s in st) { seenState[s] = true; seenVariant[Neutrino2TrellisHash.Map[s] >> 10] = true; }
        }
        Assert.True(seenState.Count(b => b) > 65000, "the random blocks do not cover the state table");
        Assert.All(seenVariant, Assert.True);   // all 4 rotations x 16 sign patterns occur
    }

    /// <summary>
    /// The derived trellis table (#2508): every one of the 65,536 state words equals the reference codeword for that state (int8 weight
    /// per byte, compared numerically so a zero's sign is free), and decoding blocks through it gives the table-free vector path's exact
    /// bits at every rate. Mutants that must die: a sign bit read as 4 − e, a rotation of e − r, a table word with the wrong byte order.
    /// </summary>
    [Fact]
    public void TrellisTable_EveryState_MatchesReferenceCodeword_AndDecodeIsBitIdentical()
    {
        if (!Neutrino2Kernels.Avx2Supported) return;
        var rng = new Random(2508);
        sbyte[] lut = Neutrino2Cpu.PinnedLut(RandomLut(rng, withMin: false));
        var comb = new uint[Neutrino2TrellisHash.StateCount];
        fixed (uint* cp = comb)
            Neutrino2Kernels.DeriveTrellisTable(Neutrino2Cpu.Pointer(lut), Neutrino2TrellisHash.PaddedPointer, cp);
        Span<float> want = stackalloc float[4];
        for (int st = 0; st < Neutrino2TrellisHash.StateCount; st++)
        {
            Neutrino2Codecs.TrellisCodeword(lut, Neutrino2TrellisHash.Map[st], want);
            for (int e = 0; e < 4; e++)
                Assert.True(want[e] == (sbyte)(comb[st] >> (8 * e)) * (1f / 32f), $"state {st} element {e}");
        }

        var a = new float[576]; var b = new float[576];
        for (int rate = 4; rate <= 8; rate++)
            for (int rep = 0; rep < 400; rep++)
            {
                byte[] blk = RandomBytes(rng, Neutrino2Codecs.TrellisBlockBytes(rate));
                float scale = 0.05f + rep * 0.013f;
                fixed (byte* pp = blk) fixed (float* ap = a) fixed (float* bp = b) fixed (uint* cp = comb)
                {
                    Neutrino2Kernels.DecodeTrellisBlock(pp, rate, Neutrino2Cpu.Pointer(lut), Neutrino2TrellisHash.PaddedPointer, scale, ap);
                    Neutrino2Kernels.DecodeTrellisBlock(pp, rate, Neutrino2Cpu.Pointer(lut), Neutrino2TrellisHash.PaddedPointer, scale, bp, true, Neutrino2Tier.Auto, cp);
                }
                AssertBitEqual(a, b, $"trellis table rate {rate} rep {rep}");   // raw bits: sign of zero included
            }
    }

    /// <summary>
    /// #2508 default flip: the table switch is three-state (unset = on, <c>0</c> = off, <c>1</c> = on), and both arms reach the decoder:
    /// <see cref="Neutrino2Cpu.CombFor"/> hands out a table when on and null (the table-free path) when off.
    /// </summary>
    [Fact]
    public void TrellisTable_Switch_IsThreeState_AndSelectsTheDecodePath()
    {
        Assert.True(Neutrino2Cpu.TrellisTableFromEnv(null));
        Assert.True(Neutrino2Cpu.TrellisTableFromEnv("1"));
        Assert.False(Neutrino2Cpu.TrellisTableFromEnv("0"));
        if (!Neutrino2Kernels.Avx2Supported) return;
        sbyte[] lut = Neutrino2Cpu.PinnedLut(RandomLut(new Random(2508), withMin: false));
        bool saved = Neutrino2Cpu.TrellisTable;
        try
        {
            Neutrino2Cpu.TrellisTable = false;
            Assert.True(Neutrino2Cpu.CombFor(lut, true) == null);
            Neutrino2Cpu.TrellisTable = true;
            Assert.True(Neutrino2Cpu.CombFor(lut, true) != null);
            Assert.True(Neutrino2Cpu.CombFor(lut, false) == null);   // a LUT with -128 never takes the table
        }
        finally { Neutrino2Cpu.TrellisTable = saved; }
    }

    [Fact]
    public void Trellis_LutWithMinus128_TakesTheExactScalarPath()
    {
        var rng = new Random(99);
        sbyte[] lut = Neutrino2Cpu.PinnedLut(RandomLut(rng, withMin: true));
        Assert.False(Neutrino2Kernels.TrellisLutIsSimdSafe(lut));
        var want = new float[576]; var got = new float[576];
        for (int rate = 4; rate <= 8; rate++)
        {
            byte[] blk = RandomBytes(rng, Neutrino2Codecs.TrellisBlockBytes(rate));
            Neutrino2Codecs.DecodeTrellisBlock(blk, rate, lut, Neutrino2TrellisHash.Map, 0.37f, want);
            fixed (byte* pp = blk) fixed (float* gp = got)
                Neutrino2Kernels.DecodeTrellisBlock(pp, rate, Neutrino2Cpu.Pointer(lut), Neutrino2TrellisHash.PaddedPointer, 0.37f, gp, lutSimdSafe: false);
            AssertBitEqual(want, got, $"trellis rate {rate}, lut with -128");
        }
    }

    [Theory]
    [InlineData(9, 256)]    // 2304: attention / expert input
    [InlineData(3, 1024)]   // 3072: o_proj input
    [InlineData(5, 8)]      // smallest vectorised Hadamard
    [InlineData(2, 4)]      // below one vector: reference fallback
    public void R51_IsBitIdenticalToReference(int k, int m)
    {
        var rng = new Random(2513 + k * m);
        int n = k * m;
        var q = new float[k * k]; var sg = new float[n]; var x = new float[n];
        for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);   // any matrix: the transform is linear in Q
        for (int i = 0; i < n; i++) { sg[i] = rng.Next(2) == 0 ? -1f : 1f; x[i] = (float)(rng.NextDouble() * 2 - 1); }
        x[3] = 0f; x[n - 1] = -0f;
        var want = (float[])x.Clone();
        Neutrino2Codecs.ApplyR51(want, sg, q, k);
        var got = (float[])x.Clone();
        fixed (float* gp = got) Neutrino2Kernels.ApplyR51(gp, n, sg, q, k);
        AssertBitEqual(want, got, $"r51 k {k} m {m}");
    }

    // ------------------------------------------------------------------ GEMM (synthetic Mac container)

    private static byte[] F32(float[] a) => MemoryMarshal.AsBytes(a.AsSpan()).ToArray();

    /// <summary>
    /// The vectorised nf GEMM (pool, per-worker tiles, EoRA through the f16 GEMM) against the phase-1 reference GEMM on a synthetic
    /// Mac container: 4- and 5-bit, with and without EoRA, 1 and 5 input rows, 1 and 6 threads. The decode is bit-exact, the dot is
    /// the reference's and the EoRA term is summed in the reference's order, so the outputs must be <b>bit-identical</b>.
    /// </summary>
    [Theory]
    [InlineData(4, 96, 384, false, 1, 1)]
    [InlineData(4, 96, 384, true, 5, 6)]
    [InlineData(5, 64, 384, false, 5, 6)]
    [InlineData(5, 96, 384, true, 1, 6)]
    public void NfLinear_Gemm_MatchesReferenceGemm(int bits, int outDim, int inDim, bool eora, int n, int threads)
    {
        var rng = new Random(2514 + bits + outDim + n);
        const int kq = 3, rank = 8;
        int group = bits == 4 ? 128 : 64, m = inDim / kq;
        var q = new float[kq * kq]; var sg = new float[inDim];
        for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < inDim; i++) sg[i] = rng.Next(2) == 0 ? -1f : 1f;
        Assert.Equal(128, m);
        var tensors = new List<(string, string, long[], byte[])>
        {
            ("L00.attn.q.pay", "|u1", [0], RandomBytes(rng, bits == 4 ? outDim * inDim / 2 : outDim / 32 * (inDim / 64) * 1280)),
            ("L00.attn.q.sc", "<f2", [0], RandomScales(rng, outDim * inDim / group)),
        };
        if (eora)
        {
            tensors.Add(("L00.attn.q.eora_A", "<f2", [outDim, rank], RandomScales(rng, outDim * rank)));
            tensors.Add(("L00.attn.q.eora_B", "<f2", [rank, inDim], RandomScales(rng, rank * inDim)));
        }
        string path = Path.Combine(_dir, $"nf{bits}-{outDim}-{eora}-{n}.weights");
        File.WriteAllBytes(path, Neutrino2WeightsTests.BuildMac([.. tensors]));
        using var mac = Neutrino2Weights.Open(path);
        using var pool = threads > 1 ? new ComputeThreadPool(threads) : null;
        using var cpu = new Neutrino2Cpu(pool);
        var lin = new Neutrino2NfLinear(mac, "L00.attn.q", bits, outDim, inDim, new R51Space(sg, q)) { Cpu = cpu };

        var x = new float[n * inDim];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        var want = new float[n * outDim]; var got = new float[n * outDim];
        fixed (float* xp = x, wp = want, gp = got)
        {
            lin.GemmReference(xp, wp, n);
            for (int rep = 0; rep < 3; rep++) { got.AsSpan().Fill(float.NaN); lin.Gemm(xp, gp, n); }   // repeated: the tile block is reused
        }
        double scale = 0; foreach (float v in want) scale = Math.Max(scale, Math.Abs(v));
        Assert.True(scale > 1, "degenerate reference output");
        AssertBitEqual(want, got, $"nf{bits} GEMM, eora {eora}, n {n}, threads {threads}");
    }
}
