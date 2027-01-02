using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Kernel-level tests of the nemochonk decode kernels of #2517, at the PRODUCTION shapes the tiny fixtures cannot reach: the wide router (H = 3072, 512 experts, top 10,
/// so the row scan runs several four-step load batches and a tie sits on the top-k boundary) and the one-lane-per-block MXFP4 routed-expert up (K = 768) and down
/// (K = 4096, ten slots) GEMVs with blocks at every 4-byte phase. Each kernel is compared with a double-precision scalar reference built from the same bytes, then every
/// deliberately wrong form must fail on the same inputs (CLAUDE.md, Prove the Test Can Fail): the shader mutants RW_MUT / MX_MUT.
/// </summary>
public sealed class NemoChonkVulkanDecodeKernelTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanDecodeKernelTests(ITestOutputHelper output) => _output = output;

    private sealed class Rig : IDisposable
    {
        public readonly VulkanDevice Device = VulkanDevice.Create();
        private readonly List<IDisposable> _owned = new();
        public VulkanDevice.Buffer Floats(ReadOnlySpan<float> data, int minFloats = 0)
        {
            int n = Math.Max(data.Length, minFloats);
            var b = Device.Allocate(Math.Max(16, n * 4L));
            _owned.Add(b);
            var init = new float[n]; data.CopyTo(init);
            Device.Upload(init, b);
            return b;
        }
        public VulkanDevice.Buffer Words(ReadOnlySpan<uint> data, int minWords = 0)
        {
            var f = new float[Math.Max(data.Length, minWords)];
            for (int i = 0; i < data.Length; i++) f[i] = BitConverter.UInt32BitsToSingle(data[i]);
            return Floats(f);
        }
        public uint[] ReadWords(VulkanDevice.Buffer b, int n)
        {
            var a = new float[n]; Device.Download(b, a);
            return a.Select(BitConverter.SingleToUInt32Bits).ToArray();
        }
        public float[] Read(VulkanDevice.Buffer b, int n) { var a = new float[n]; Device.Download(b, a); return a; }
        public void Run(string name, int buffers, int pushWords, uint[] spec, uint[] push, uint gx, uint gy, params VulkanDevice.Buffer[] bufs)
        {
            // DOTLLM_NEMOCHONK_MUTANT_SPV_DIR: a directory holding a deliberately mutated build of one shader (the mutation runs of #2517 compile the shader with one edit and point this at it).
            string dir = Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_MUTANT_SPV_DIR") is { Length: > 0 } m && File.Exists(Path.Combine(m, name + ".spv")) ? m : NemoChonkVulkanTests.SpvDir();
            using var k = new OlalaKernel(Device, dir, name, buffers, pushWords, spec);
            using var sc = Device.CreateSubmitContext();
            sc.Begin();
            KernelSupport.HostToComputeBarrier(sc.CommandBuffer);
            k.Record(sc.CommandBuffer, bufs, push, gx, gy, 1);
            KernelSupport.ComputeToHostBarrier(sc.CommandBuffer);
            sc.SubmitAndWait();
        }
        public void Dispose() { foreach (var o in _owned) o.Dispose(); Device.Dispose(); }
    }

    private static float Sig(double x) => (float)(1.0 / (1.0 + Math.Exp(-x)));

    // ───────────────────────────── router ─────────────────────────────

    private const int H = 3072, E = 512, K = 10;
    private const float Scale = 3.16f;

    /// <summary>
    /// Production-shaped router input for one token: nine strong experts (0..8, graded), then three experts (200, 201, 202) with BIT-IDENTICAL rows that tie for the tenth slot,
    /// then ordinary random experts. The rule takes the lowest tied index (200).
    /// </summary>
    private static (float[] W, float[] X, float[] Bias) RouterInputs(int T)
    {
        var rng = new Random(2517);
        var w = new float[E * H]; var x = new float[T * H]; var bias = new float[E];
        for (int e = 0; e < E; e++) for (int h = 0; h < H; h++) w[e * H + h] = (float)(rng.NextDouble() * 0.02 - 0.01);
        for (int i = 0; i < x.Length; i++) x[i] = (float)(0.1 + rng.NextDouble() * 0.9);   // positive: a constant shift of a row moves its logit by a known amount
        for (int e = 0; e <= 8; e++) for (int h = 0; h < H; h++) w[e * H + h] += 0.004f * (1f + 0.3f * e);
        for (int h = 0; h < H; h++) { float v = w[200 * H + h] + 0.0015f; w[200 * H + h] = v; w[201 * H + h] = v; w[202 * H + h] = v; }
        for (int e = 0; e < E; e++) bias[e] = (float)(rng.NextDouble() * 0.02);
        bias[200] = bias[201] = bias[202] = 0.01f;
        return (w, x, bias);
    }

    private static (int[] Sel, double[] Wt) RouterReference(float[] w, float[] x, float[] bias, int t)
    {
        // sig is a float, as on the GPU (the shader's sigmoid output is an F32 register): the selection compares sig + bias in float, so a double sig would rank near-ties differently.
        var sig = new double[E];
        for (int e = 0; e < E; e++) { double a = 0; for (int h = 0; h < H; h++) a += (double)w[e * H + h] * x[t * H + h]; sig[e] = 1f / (1f + MathF.Exp(-(float)a)); }
        var chosen = Enumerable.Range(0, E).OrderByDescending(e => (float)sig[e] + bias[e]).ThenBy(e => e).Take(K).ToArray();
        double sum = chosen.Sum(e => sig[e]);
        return (chosen, chosen.Select(e => sig[e] / Math.Max(sum, 6.103515625e-5) * Scale).ToArray());
    }

    /// <summary>
    /// The wide router (nemochonk_moe_route: 1024-thread workgroup, batched row-scan loads, single-subgroup top-k) selects the same ten experts in the same order, with the same
    /// weights, as the scalar reference; the tie on the tenth slot goes to the lowest index; and both new-code mutants (RW_MUT 1: a dropped load step, 2: highest index on a tie)
    /// are caught.
    /// </summary>
    [SkippableFact]
    public void WideRouter_MatchesReference_AtProductionShape_AndMutantsFail()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        const int T = 2;
        var (w, x, bias) = RouterInputs(T);
        var refs = Enumerable.Range(0, T).Select(t => RouterReference(w, x, bias, t)).ToArray();
        Assert.All(refs, r => Assert.Contains(200, r.Sel));   // the tie boundary is actually in play: 200 wins the tenth slot over 201 / 202
        Assert.All(refs, r => Assert.DoesNotContain(201, r.Sel));

        using var rig = new Rig();
        (int Wrong, double MaxRel) Score(uint rwMut)
        {
            var bw = rig.Floats(w); var bx = rig.Floats(x); var bb = rig.Floats(bias);
            var bsel = rig.Floats([], T * K); var bselw = rig.Floats([], T * K);
            rig.Run("nemochonk_moe_route_f32", 5, 4, [0, 0, rwMut], [H, E, K, BitConverter.SingleToUInt32Bits(Scale)], T, 1, bw, bx, bb, bsel, bselw);
            var sel = rig.Read(bsel, T * K); var sw = rig.Read(bselw, T * K);
            int wrong = 0; double maxRel = 0;
            for (int t = 0; t < T; t++)
                for (int i = 0; i < K; i++)
                {
                    int got = (int)BitConverter.SingleToUInt32Bits(sel[t * K + i]);
                    if (got != refs[t].Sel[i]) { wrong++; continue; }
                    maxRel = Math.Max(maxRel, Math.Abs(sw[t * K + i] - refs[t].Wt[i]) / Math.Abs(refs[t].Wt[i]));
                }
            return (wrong, maxRel);
        }
        var clean = Score(0); var m1 = Score(1); var m2 = Score(2);
        _output.WriteLine($"router: clean wrong-slots {clean.Wrong}, max rel weight err {clean.MaxRel:E2}; RW_MUT=1 wrong {m1.Wrong} rel {m1.MaxRel:E2}; RW_MUT=2 wrong {m2.Wrong} rel {m2.MaxRel:E2}");
        Assert.Equal(0, clean.Wrong);
        Assert.True(clean.MaxRel < 1e-4, $"router weights differ from the reference: {clean.MaxRel:E3}");
        Assert.True(m1.Wrong > 0 || m1.MaxRel > 1e-2, "RW_MUT=1 (dropped load step) survived");
        Assert.True(m2.Wrong > 0, "RW_MUT=2 (highest index on a tie) survived");
    }

    // ───────────────────────────── MXFP4 routed experts ─────────────────────────────

    private static readonly float[] Kv = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    private static double E8m0Half(int e) => Math.ScaleB(1.0, e - 128);

    /// <summary>A random MXFP4 bank [experts, rows, K]: 17-byte blocks (scale byte in 118..129, 16 random nibble bytes), returned as bytes and as decoded doubles.</summary>
    private static (byte[] Bytes, double[] Dec) Bank(Random rng, int experts, int rows, int k)
    {
        int bpr = k / 32;
        var bytes = new byte[(long)experts * rows * bpr * 17];
        var dec = new double[(long)experts * rows * k];
        for (int r = 0; r < experts * rows; r++)
            for (int b = 0; b < bpr; b++)
            {
                long o = ((long)r * bpr + b) * 17;
                int e = 118 + rng.Next(12);
                bytes[o] = (byte)e;
                double d = E8m0Half(e);
                for (int i = 0; i < 16; i++)
                {
                    int lo = rng.Next(16), hi = rng.Next(16);
                    bytes[o + 1 + i] = (byte)(lo | (hi << 4));
                    dec[(long)r * k + b * 32 + i] = Kv[lo] * d;
                    dec[(long)r * k + b * 32 + 16 + i] = Kv[hi] * d;
                }
            }
        return (bytes, dec);
    }

    private static uint[] PackWords(byte[] bytes)
    {
        var w = new uint[(bytes.Length + 3) / 4];
        for (int i = 0; i < bytes.Length; i++) w[i >> 2] |= (uint)bytes[i] << (8 * (i & 3));
        return w;
    }

    private static uint[] PackHalves(float[] v, out double[] rounded)
    {
        var w = new uint[(v.Length + 1) / 2];
        rounded = new double[v.Length];
        for (int i = 0; i < v.Length; i++)
        {
            var h = (Half)v[i]; rounded[i] = (double)h;
            w[i >> 1] |= (uint)BitConverter.HalfToUInt16Bits(h) << (16 * (i & 1));
        }
        return w;
    }

    private static double[] UnpackHalves(uint[] w, int n) => Enumerable.Range(0, n).Select(i => (double)BitConverter.UInt16BitsToHalf((ushort)(w[i >> 1] >> (16 * (i & 1))))).ToArray();

    private static double ClampSq(double a)
    {
        double c = Math.Clamp(a / 16.0, -10.0, 10.0), e = Math.Exp(2 * c);
        double r = Math.Max(16.0 * ((e - 1) / (e + 1)), 0.0);
        return r * r;
    }

    /// <summary>Worst |got - ref| over the output, relative to the larger of |ref| and 5 % of the mean |ref| (F16 outputs: ~5e-4 from the store alone).</summary>
    private static double WorstRel(double[] got, double[] reference)
    {
        double mean = reference.Select(Math.Abs).Average(), worst = 0;
        for (int i = 0; i < reference.Length; i++) worst = Math.Max(worst, Math.Abs(got[i] - reference[i]) / Math.Max(Math.Abs(reference[i]), 0.05 * mean));
        return worst;
    }

    /// <summary>
    /// The one-lane-per-block MXFP4 routed-expert GEMVs (nemochonk_moe_up_mxfp4_dec_f16 at K = 768, nemochonk_moe_down_mxfp4_dec_f16 at K = 4096 with ten weighted slots)
    /// match a double-precision reference built from the same bank bytes within the F16 store, and every wrong form (nibble swap, scale + 1, last block dropped, routing weights
    /// ignored, no funnel shift) moves the output far past that gate (a NaN counts as moved: the comparison is written so a NaN fails the "within gate" test). Banks are 17-byte-block rows, so the 4-byte phase of a block cycles through all four values.
    /// </summary>
    [SkippableFact]
    public void MxDecodeKernels_MatchReference_AtProductionShape_AndMutantsFail()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        const int Experts = 6, T = 2, Topk = 10, Ff = 32, Lat = 768, N = 8, Kdown = 4096;
        var rng = new Random(25171);
        var (upBytes, upDec) = Bank(rng, Experts, Ff, Lat);
        var (dnBytes, dnDec) = Bank(rng, Experts, N, Kdown);
        var x0 = new float[T * Lat]; for (int i = 0; i < x0.Length; i++) x0[i] = (float)(rng.NextDouble() * 2 - 1);
        var h = new float[T * Topk * Kdown]; for (int i = 0; i < h.Length; i++) h[i] = (float)(rng.NextDouble() * 2 - 1);
        var sel = new uint[T * Topk]; for (int i = 0; i < sel.Length; i++) sel[i] = (uint)rng.Next(Experts);
        var selw = new float[T * Topk]; for (int i = 0; i < selw.Length; i++) selw[i] = (float)(0.2 + rng.NextDouble());
        var x0w = PackHalves(x0, out var x0r); var hw = PackHalves(h, out var hr); var swh = PackHalves(selw, out var swr);

        // references
        var upRef = new double[T * Topk * Ff];
        for (int p = 0; p < T * Topk; p++)
            for (int m = 0; m < Ff; m++)
            {
                double a = 0; long row = ((long)sel[p] * Ff + m) * Lat;
                for (int k = 0; k < Lat; k++) a += upDec[row + k] * x0r[(p / Topk) * Lat + k];
                upRef[p * Ff + m] = ClampSq(a);
            }
        var dnRef = new double[T * N];
        for (int t = 0; t < T; t++)
            for (int m = 0; m < N; m++)
            {
                double tot = 0;
                for (int s = 0; s < Topk; s++)
                {
                    int p = t * Topk + s; double a = 0; long row = ((long)sel[p] * N + m) * Kdown;
                    for (int k = 0; k < Kdown; k++) a += dnDec[row + k] * hr[p * Kdown + k];
                    tot += swr[p] * a;
                }
                dnRef[t * N + m] = tot;
            }

        using var rig = new Rig();
        double Up(uint mut)
        {
            var bw = rig.Words(PackWords(upBytes)); var bx = rig.Words(x0w); var by = rig.Words([], (T * Topk * Ff + 1) / 2); var bs = rig.Words(sel);
            rig.Run("nemochonk_moe_up_mxfp4_dec_f16", 4, 4, [8, 0, 0, 0, 0, 0, 0, mut], [Ff, Lat, Topk, 0], Ff / 8, T * Topk, bw, bx, by, bs);
            return WorstRel(UnpackHalves(rig.ReadWords(by, (T * Topk * Ff + 1) / 2), T * Topk * Ff), upRef);
        }
        double Down(uint mut)
        {
            var bw = rig.Words(PackWords(dnBytes)); var bx = rig.Words(hw); var by = rig.Words([], (T * N + 1) / 2); var bs = rig.Words(sel); var bsw = rig.Words(swh);
            rig.Run("nemochonk_moe_down_mxfp4_dec_f16", 5, 4, [1, 0, 0, 0, 0, 0, 0, mut], [N, Kdown, Topk, 0], N, T, bw, bx, by, bs, bsw);
            return WorstRel(UnpackHalves(rig.ReadWords(by, (T * N + 1) / 2), T * N), dnRef);
        }
        double upClean = Up(0), dnClean = Down(0);
        _output.WriteLine($"MXFP4 dec: clean worst-rel up {upClean:E2}, down {dnClean:E2}");
        const double Gate = 6e-3;
        Assert.True(upClean < Gate, $"up differs from the reference: {upClean:E3}");
        Assert.True(dnClean < Gate, $"down differs from the reference: {dnClean:E3}");
        foreach (uint mut in new uint[] { 1, 2, 3, 5 })
        {
            double u = Up(mut), d = Down(mut);
            _output.WriteLine($"MX_MUT={mut}: up {u:E2}, down {d:E2}");
            Assert.True(!(u <= 10 * Gate), $"MX_MUT={mut} survived on up: {u:E3}");
            Assert.True(!(d <= 10 * Gate), $"MX_MUT={mut} survived on down: {d:E3}");
        }
        double w4 = Down(4);
        _output.WriteLine($"MX_MUT=4 (routing weights ignored): down {w4:E2}");
        Assert.True(!(w4 <= 10 * Gate), $"MX_MUT=4 survived on down: {w4:E3}");
    }

    /// <summary>
    /// #2575: the expert-grouped batched decode down kernel (nemochonk_moe_down_mxfp4_decr_f16, four output rows per workgroup) is BIT-identical to the single-row kernel
    /// (nemochonk_moe_down_mxfp4_dec_f16) at the production shape (K = 4096, ten weighted slots, so each lane runs several four-task steps), on a bank of random 17-byte-block rows,
    /// for 1..8 token rows with different experts per row and repeated experts inside a row; and its test-only mutants (row 1 reads the next slot's expert, row 2 sums its tasks in a
    /// changed order) move the output (the comparison can fail).
    /// </summary>
    [SkippableFact]
    public void GroupedDecodeDown_IsBitIdenticalToSingleRowKernel_AndMutantsFail()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        const int Experts = 24, Topk = 10, N = 512, Kdown = 4096;
        var rng = new Random(2575);
        var (dnBytes, _) = Bank(rng, Experts, N, Kdown);
        using var rig = new Rig();
        uint[] Run(string stem, uint[] spec, int T, uint[] sel, uint[] hw, uint[] swh, int gx)
        {
            var bw = rig.Words(PackWords(dnBytes)); var bx = rig.Words(hw); var by = rig.Words([], (T * N + 1) / 2); var bs = rig.Words(sel); var bsw = rig.Words(swh);
            rig.Run(stem, 5, 4, spec, [N, Kdown, Topk, 0], (uint)gx, (uint)T, bw, bx, by, bs, bsw);
            return rig.ReadWords(by, (T * N + 1) / 2);
        }
        int worstMutDiff = 0;
        foreach (int T in new[] { 1, 2, 4, 8 })
        {
            var h = new float[T * Topk * Kdown]; for (int i = 0; i < h.Length; i++) h[i] = (float)(rng.NextDouble() * 2 - 1);
            var sel = new uint[T * Topk]; for (int i = 0; i < sel.Length; i++) sel[i] = (uint)rng.Next(Experts);
            if (T > 1) sel[Topk + 2] = sel[Topk + 5];   // a repeated expert inside one token
            var selw = new float[T * Topk]; for (int i = 0; i < selw.Length; i++) selw[i] = (float)(0.2 + rng.NextDouble());
            var hw = PackHalves(h, out _); var swh = PackHalves(selw, out _);
            var single = Run("nemochonk_moe_down_mxfp4_dec_f16", [1, 0, 0, 0, 0, 0, 1, 0], T, sel, hw, swh, N);
            var grouped = Run("nemochonk_moe_down_mxfp4_decr_f16", [0, 0, 0, 0, 0, 0, 1, 0], T, sel, hw, swh, N / 4);
            int diff = single.Where((w, i) => w != grouped[i]).Count();
            _output.WriteLine($"T={T}: {diff} of {single.Length} LOW-16-bits-of-the-F32-sum words differ between the single-row and the grouped kernel");
            Assert.Equal(0, diff);
            foreach (uint mut in new uint[] { 6, 7 })
            {
                var m = Run("nemochonk_moe_down_mxfp4_decr_f16", [0, 0, 0, 0, 0, 0, 1, mut], T, sel, hw, swh, N / 4);
                int md = single.Where((w, i) => w != m[i]).Count();
                _output.WriteLine($"T={T}: mutant {mut}: {md} words differ");
                if (T == 8) Assert.True(md > 0, $"mutant {mut} survived: the kernel comparison cannot fail");
                worstMutDiff = Math.Max(worstMutDiff, md);
            }
        }
    }

    // ----------------------------- variants: arms, scalar fallbacks, ties (#2517 review) -----------------------------

    private enum Arm { F32, F16, BF16 }
    private static string Sfx(Arm a) => a switch { Arm.F32 => "f32", Arm.F16 => "f16", _ => "bf16" };

    private static float RoundTo(float v, Arm a) => a switch
    {
        Arm.F32 => v,
        Arm.F16 => (float)(Half)v,
        _ => BitConverter.UInt32BitsToSingle(((BitConverter.SingleToUInt32Bits(v) + 0x7FFFu + ((BitConverter.SingleToUInt32Bits(v) >> 16) & 1u)) >> 16) << 16),
    };

    /// <summary>Packs activation values as the arm stores them (F32: one per word; F16 / BF16: two per word), returning the values the kernel will read.</summary>
    private static uint[] PackAct(float[] v, Arm a, out float[] rounded)
    {
        rounded = v.Select(x => RoundTo(x, a)).ToArray();
        if (a == Arm.F32) return rounded.Select(BitConverter.SingleToUInt32Bits).ToArray();
        var w = new uint[(v.Length + 1) / 2];
        for (int i = 0; i < v.Length; i++)
        {
            uint bits = a == Arm.F16 ? BitConverter.HalfToUInt16Bits((Half)rounded[i]) : BitConverter.SingleToUInt32Bits(rounded[i]) >> 16;
            w[i >> 1] |= bits << (16 * (i & 1));
        }
        return w;
    }

    private static float[] UnpackAct(uint[] w, int n, Arm a) => Enumerable.Range(0, n).Select(i => a switch
    {
        Arm.F32 => BitConverter.UInt32BitsToSingle(w[i]),
        Arm.F16 => (float)BitConverter.UInt16BitsToHalf((ushort)(w[i >> 1] >> (16 * (i & 1)))),
        _ => BitConverter.UInt32BitsToSingle(((w[i >> 1] >> (16 * (i & 1))) & 0xFFFFu) << 16),
    }).ToArray();

    /// <summary>F16 key rows as words ([rows, dim], two per word), and their values. <paramref name="exactBytes"/> keeps the buffer exactly rows * dim * 2 bytes (it may end mid-vec4).</summary>
    private static uint[] HalfRows(float[][] rows, int dim, out double[] vals)
    {
        vals = new double[rows.Length * dim];
        var w = new uint[(rows.Length * dim + 1) / 2];
        for (int r = 0; r < rows.Length; r++)
            for (int d = 0; d < dim; d++)
            {
                var h = (Half)rows[r][d]; int i = r * dim + d;
                vals[i] = (double)h; w[i >> 1] |= (uint)BitConverter.HalfToUInt16Bits(h) << (16 * (i & 1));
            }
        return w;
    }

    private sealed record IdxCase(Arm Arm, int Heads, int Dim, int Visible, int TopK, bool Ties, bool RoundedBuffer = true);

    /// <summary>Runs the indexer select kernel for one case; returns (selected positions, count) for mutant <paramref name="mut"/> plus the reference (ascending top-k, ties by ascending position) and whether the boundary straddles a tie group.</summary>
    private (int[] Got, uint Count, int[] Expect, bool Straddles) IndexerRun(Rig rig, IdxCase c, uint mut)
    {
        var rng = new Random(25173 + c.Heads * 7 + c.Dim);
        var q = new float[c.Heads * c.Dim]; for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);
        var w = new float[c.Heads]; for (int i = 0; i < c.Heads; i++) w[i] = (float)(rng.NextDouble() + 0.2);
        float[][] keys;
        if (c.Ties)
        {
            // every key is one of 12 prototype rows, so scores take 12 values with ~25 keys each and the top-k boundary falls inside a group of bit-identical scores
            var proto = Enumerable.Range(0, 12).Select(_ => Enumerable.Range(0, c.Dim).Select(__ => (float)(rng.NextDouble() * 2 - 1)).ToArray()).ToArray();
            keys = Enumerable.Range(0, c.Visible).Select(_ => proto[rng.Next(proto.Length)]).ToArray();
        }
        else keys = Enumerable.Range(0, c.Visible).Select(_ => Enumerable.Range(0, c.Dim).Select(__ => (float)(rng.NextDouble() * 2 - 1)).ToArray()).ToArray();
        var kw = HalfRows(keys, c.Dim, out var kd);
        var qw = PackAct(q, c.Arm, out var qr); var ww = PackAct(w, c.Arm, out var wr);
        float scale = 1f / MathF.Sqrt(c.Heads * c.Dim);
        var score = new double[c.Visible];
        for (int j = 0; j < c.Visible; j++)
            for (int h = 0; h < c.Heads; h++)
            {
                double d = 0; for (int e = 0; e < c.Dim; e++) d += qr[h * c.Dim + e] * kd[j * c.Dim + e];
                score[j] += Math.Max(d, 0) * wr[h] * scale;
            }
        var order = Enumerable.Range(0, c.Visible).OrderByDescending(j => score[j]).ThenBy(j => j).ToArray();
        var expect = order.Take(c.TopK).OrderBy(j => j).ToArray();
        double thr = score[order[c.TopK - 1]];
        bool straddles = score.Count(v => v > thr) < c.TopK && score.Count(v => v >= thr) > c.TopK;

        int keyWords = c.RoundedBuffer ? (kw.Length + 3) / 4 * 4 : kw.Length;   // RoundedBuffer: the 16-byte-rounded allocation the host makes; else exactly rows * dim * 2 bytes
        var bq = rig.Words(qw); var bw = rig.Words(ww); var bk = rig.Words(kw, keyWords);
        var bsel = rig.Words([], c.TopK); var bcnt = rig.Words([], 1);
        rig.Run("nemochonk_indexer_select_" + Sfx(c.Arm), 5, 8, [], [1, (uint)(c.Visible - 1), (uint)c.Heads, (uint)c.Dim, (uint)c.TopK, BitConverter.SingleToUInt32Bits(scale), mut, 0], 1, 1, bq, bw, bk, bsel, bcnt);
        uint count = rig.ReadWords(bcnt, 1)[0];
        var got = rig.ReadWords(bsel, c.TopK).Select(v => (int)v).ToArray();
        return (got, count, expect, straddles);
    }

    /// <summary>
    /// The indexer select kernel on every arm (F32 / F16 / BF16 activations), on the vector path (dim 128, 4 heads) and on both scalar fallbacks (dim 100: dim % 8 != 0;
    /// 9 heads x 64: heads &gt; 8), with continuous scores and with FORCED TIES at the selection boundary (12 prototype key rows, so the k-th score is shared by ~25 keys):
    /// the result equals the reference (keys above the threshold, then tied keys in ascending position) and the tie-order mutant (mut 2, ties taken in DESCENDING position) and
    /// the halved-k mutant (mut 1) both change it. The fallback key buffers here end mid-vec4 when not rounded (dim 100, 301 keys = 60,200 bytes); the host rounds them up.
    /// </summary>
    [SkippableFact]
    public void IndexerSelect_Variants_MatchReference_Ties_AndMutantsFail()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        using var rig = new Rig();
        var cases = new List<IdxCase>();
        foreach (var arm in Enum.GetValues<Arm>())
            foreach (bool ties in new[] { false, true })
            {
                cases.Add(new IdxCase(arm, 4, 128, 301, 64, ties));
                cases.Add(new IdxCase(arm, 4, 100, 301, 64, ties));    // scalar fallback: dim % 8 != 0
                cases.Add(new IdxCase(arm, 9, 64, 301, 64, ties));     // scalar fallback: heads > 8
            }
        foreach (var c in cases)
        {
            var clean = IndexerRun(rig, c, 0);
            Assert.Equal((uint)c.TopK, clean.Count);
            int wrong = clean.Got.Zip(clean.Expect, (a, b) => a == b ? 0 : 1).Sum();
            _output.WriteLine($"{c}: {wrong} of {c.TopK} differ{(c.Ties ? $", boundary inside a tie group: {clean.Straddles}" : "")}");
            Assert.Equal(0, wrong);
            if (!c.Ties) continue;
            Assert.True(clean.Straddles, $"{c}: the fixture's top-k boundary is not inside a tie group, so the tie order is unobservable");
            var desc = IndexerRun(rig, c, 2);
            int moved = desc.Got.Zip(clean.Expect, (a, b) => a == b ? 0 : 1).Sum();
            var half = IndexerRun(rig, c, 1);
            _output.WriteLine($"   tie-descending mutant moves {moved} positions; halved-k mutant count {half.Count}");
            Assert.True(moved > 0, $"{c}: the tie-order mutant (ties taken in descending position) survived");
            Assert.NotEqual((uint)c.TopK, half.Count);
        }
        // a key buffer ending mid-vec4 (exactly 301 * 100 * 2 = 60,200 bytes), as the fallback would read it without the host's 16-byte rounding: reported, driver-defined robustness
        var exact = IndexerRun(rig, new IdxCase(Arm.F32, 4, 100, 301, 64, false, RoundedBuffer: false), 0);
        int exactWrong = exact.Got.Zip(exact.Expect, (a, b) => a == b ? 0 : 1).Sum();
        _output.WriteLine($"exact-size (mid-vec4) key buffer, dim 100: {exactWrong} of 64 differ (the host rounds the allocation up to 16 bytes regardless)");
    }

    // ----------------------------- LDS score cache (#2519) -----------------------------

    private enum IdxKind { Continuous, MixedSign, ExactTies, NearTies, Overflow, TopLast, Nan, Boundary }

    /// <summary>One deep indexer case: a kind of key population at <see cref="Visible"/> keys. <see cref="Scale"/> &lt; 0 means the production 1 / sqrt(heads * dim).</summary>
    private sealed record DeepCase(Arm Arm, int Heads, int Dim, int Visible, int TopK, IdxKind Kind, float Scale = -1f, int LastProto = -1, int BoundaryN = 0);

    /// <summary>
    /// Keys whose F16-key boundary bin holds EXACTLY <see cref="DeepCase.BoundaryN"/> keys: 1000 keys of a high group, N of a middle group (scores differ by one F16 ulp of one element, 500 of the higher
    /// score, the last position always one of them so it must be taken), the rest a low group. Group scores are checked on the host so a fixture that does not separate fails loudly.
    /// </summary>
    private static float[][] BuildBoundaryKeys(DeepCase c, Random rng, float[] q, float[] w)
    {
        int dim = c.Dim, heads = c.Heads;
        float[] Along(float f) => Enumerable.Range(0, dim).Select(e => (float)(Half)(f * q[e])).ToArray();
        double Score(float[] key)
        {
            double sc = 0;
            for (int h = 0; h < heads; h++)
            {
                double d = 0; for (int e = 0; e < dim; e++) d += (double)(Half)q[h * dim + e] * key[e];
                sc += Math.Max(d, 0) * (double)(Half)w[h];
            }
            return sc / Math.Sqrt(heads * dim);
        }
        var hi = Along(0.9f); var mid = Along(0.5f); var lo = Along(0.05f);
        // the element whose +1 ulp raises the mid score the most
        int best = 0; double bestGain = 0; float[] up = mid, dn = mid;
        for (int e = 0; e < dim; e++)
        {
            var a = (float[])mid.Clone(); var b = (float[])mid.Clone();
            ushort bits = BitConverter.HalfToUInt16Bits((Half)mid[e]);
            a[e] = (float)BitConverter.UInt16BitsToHalf((ushort)(bits + 1)); b[e] = (float)BitConverter.UInt16BitsToHalf((ushort)(bits - 1));
            double g = Math.Abs(Score(a) - Score(b));
            if (g > bestGain) { bestGain = g; best = e; up = Score(a) > Score(b) ? a : b; dn = Score(a) > Score(b) ? b : a; }
        }
        Assert.True(Score(hi) > Score(up) * 1.02 && Score(dn) > Score(lo) * 1.02 && Score(up) > Score(dn), $"boundary fixture does not separate: {Score(hi)} {Score(up)} {Score(dn)} {Score(lo)}");
        Assert.Equal((Half)Score(up), (Half)Score(dn));   // the same F16 key (host check; the kernel scores in F32 but the gap is a few 1e-4 of a bin)
        const int A = 1000, UpCount = 500;
        int n = c.BoundaryN, last = c.Visible - 1;
        var role = new int[c.Visible];                    // 0 low, 1 high, 2 mid-up, 3 mid-down
        var order = Enumerable.Range(0, last).OrderBy(_ => rng.Next()).ToArray();
        for (int i = 0; i < A; i++) role[order[i]] = 1;
        for (int i = 0; i < n - 1; i++) role[order[A + i]] = i < UpCount - 1 ? 2 : 3;
        role[last] = 2;
        var keys = new float[c.Visible][];
        for (int j = 0; j < c.Visible; j++) keys[j] = role[j] switch { 1 => hi, 2 => up, 3 => dn, _ => lo };
        return keys;
    }

    private static uint[] BuildDeepInputs(DeepCase c, out uint[] qw, out uint[] ww, out float scale, out float[] qr, out float[] wr, out double[] kd)
    {
        var rng = new Random(2519 + c.Heads * 31 + c.Dim + c.Visible);
        float Uni() => (float)(rng.NextDouble() * 2 - 1);
        var q = new float[c.Heads * c.Dim]; for (int i = 0; i < q.Length; i++) q[i] = Uni();
        var w = new float[c.Heads];
        for (int i = 0; i < c.Heads; i++) w[i] = c.Kind == IdxKind.MixedSign ? (i % 2 == 0 ? 1f : -1f) * (float)(rng.NextDouble() * 0.9 + 0.1) : (float)(rng.NextDouble() + 0.2);
        if (c.Kind == IdxKind.Nan) w[1] = 0f;
        float[][] keys;
        if (c.Kind is IdxKind.ExactTies or IdxKind.NearTies)
        {
            var proto = Enumerable.Range(0, 12).Select(_ => Enumerable.Range(0, c.Dim).Select(__ => Uni()).ToArray()).ToArray();
            keys = new float[c.Visible][];
            for (int j = 0; j < c.Visible; j++)
            {
                var src = proto[rng.Next(proto.Length)];
                if (c.Kind == IdxKind.ExactTies) { keys[j] = c.LastProto >= 0 && j == c.Visible - 1 ? proto[c.LastProto] : src; continue; }
                // NearTies: one element moved by +-1 F16 ulp, so the exact scores of a prototype's keys differ by far less than one F16 key bin and share the 16-bit key
                var k = (float[])src.Clone();
                int e = rng.Next(c.Dim);
                ushort bits = BitConverter.HalfToUInt16Bits((Half)k[e]);
                bits = (ushort)(rng.Next(2) == 0 ? bits + 1 : bits - 1);
                k[e] = (float)BitConverter.UInt16BitsToHalf(bits);
                keys[j] = k;
            }
        }
        else if (c.Kind == IdxKind.Boundary) keys = BuildBoundaryKeys(c, rng, q, w);
        else keys = Enumerable.Range(0, c.Visible).Select(_ => Enumerable.Range(0, c.Dim).Select(__ => Uni()).ToArray()).ToArray();
        if (c.Kind == IdxKind.TopLast)
            for (int e = 0; e < c.Dim; e++) keys[c.Visible - 1][e] = q[e] >= 0 ? 1f : -1f;   // head 0's best possible key, at the LAST position
        var kw = HalfRows(keys, c.Dim, out kd);
        if (c.Kind == IdxKind.Nan)
        {
            // head 1 has weight 0 and 60 keys carry a +inf (F16) that makes its dot product +inf, so relu(+inf) * 0 = NaN scores (invalid operation) next to finite ones; 20 more keys carry F16 NaN
            // / -inf elements (their dot product is NaN or -inf, which relu removes). The legacy orderKey ranks a NaN by its sign bit.
            var nrng = new Random(77);
            for (int n = 0; n < 80; n++)
            {
                int j = nrng.Next(c.Visible), e = nrng.Next(c.Dim), i = j * c.Dim + e;
                ushort bits = n < 60 ? (q[c.Dim + e] >= 0 ? (ushort)0x7C00 : (ushort)0xFC00) : (n % 2 == 0 ? (ushort)0x7E00 : (ushort)0xFC00);
                kw[i >> 1] = (kw[i >> 1] & ~(0xFFFFu << (16 * (i & 1)))) | ((uint)bits << (16 * (i & 1)));
            }
        }
        qw = PackAct(q, c.Arm, out qr); ww = PackAct(w, c.Arm, out wr);
        scale = c.Scale > 0 ? c.Scale : 1f / MathF.Sqrt(c.Heads * c.Dim);
        return kw;
    }

    /// <summary>Runs one kernel (<paramref name="stem"/>: the cached kernel or its _leg baseline) on the case's inputs; returns the selected positions and the count.</summary>
    private (int[] Sel, uint Count) DeepRun(Rig rig, string stem, DeepCase c, uint[] kw, uint[] qw, uint[] ww, float scale, uint mut)
    {
        var bq = rig.Words(qw); var bw = rig.Words(ww); var bk = rig.Words(kw, (kw.Length + 3) / 4 * 4);
        var bsel = rig.Words([], c.TopK); var bcnt = rig.Words([], 1);
        rig.Run($"{stem}_{Sfx(c.Arm)}", 5, 8, [], [1, (uint)(c.Visible - 1), (uint)c.Heads, (uint)c.Dim, (uint)c.TopK, BitConverter.SingleToUInt32Bits(scale), mut, 0], 1, 1, bq, bw, bk, bsel, bcnt);
        uint count = rig.ReadWords(bcnt, 1)[0];
        return (rig.ReadWords(bsel, c.TopK).Select(v => (int)v).ToArray(), count);
    }

    private static int Differ(int[] a, int[] b) => a.Zip(b, (x, y) => x == y ? 0 : 1).Sum();

    /// <summary>
    /// The LDS score-cache indexer kernel (#2519) selects EXACTLY the keys the pre-change 5-pass kernel (<c>nemochonk_indexer_select_leg</c>, kept as the baseline) selects, at 4K, 16K
    /// (+ the 16,512 a tg128 run at depth 16K reaches), the cache's capacity edge (LIM = 20,928 keys and LIM + 1) and 32K (above it: the in-kernel fallback), on the F32 / F16 / BF16
    /// arms and on the vector (4 x 128) and both scalar (dim 100; 9 heads x 64) paths, for continuous scores, mixed-sign scores, EXACT ties at the boundary, NEAR ties (distinct exact
    /// scores sharing one F16 key, so the F32 boundary recompute is what orders them), and F16-overflowing scores. Each deliberately wrong form must change the result:
    /// no boundary recompute (mut 3, dies on near ties), wrong tie-break (mut 2, exact ties), F16 key without the monotone sign order (mut 4, mixed-sign scores) and the capacity
    /// threshold one key too high (mut 5, with the best key at the last position) and a boundary list that drops its last entry (mut 6, near ties).
    /// </summary>
    [SkippableFact]
    public void IndexerSelect_LdsCache_BitIdenticalToRecomputeKernel_AndMutantsFail()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        using var rig = new Rig();
        const int Cache = 10688, Lim = Cache + 10240;
        var cases = new List<DeepCase>();
        foreach (var arm in Enum.GetValues<Arm>())
            foreach (var kind in new[] { IdxKind.Continuous, IdxKind.MixedSign, IdxKind.ExactTies, IdxKind.NearTies })
                foreach (int visible in new[] { 4096, 16512 })
                    cases.Add(new DeepCase(arm, 4, 128, visible, 2048, kind));
        foreach (var arm in new[] { Arm.F16, Arm.F32 })
            foreach (var kind in new[] { IdxKind.Continuous, IdxKind.NearTies, IdxKind.Overflow })
            {
                cases.Add(new DeepCase(arm, 4, 100, 16512, 1024, kind));     // scalar path: dim % 8 != 0
                cases.Add(new DeepCase(arm, 9, 64, 16512, 1024, kind));      // scalar path: heads > 8
            }
        foreach (var kind in new[] { IdxKind.Overflow, IdxKind.MixedSign, IdxKind.NearTies, IdxKind.ExactTies })
            cases.Add(new DeepCase(Arm.F16, 4, 128, 16512, 2048, kind, kind == IdxKind.Overflow ? 4000f : -1f));
        foreach (int visible in new[] { 2049, Cache, Cache + 1, Cache + 2, Lim - 1, Lim, Lim + 1, 32768 })
            foreach (var kind in new[] { IdxKind.TopLast, IdxKind.NearTies })
                cases.Add(new DeepCase(Arm.F16, 4, 128, visible, 2048, kind));
        // moving k moves the boundary inside the near-tie group, so the LAST list entry is taken in some of these (mut 6 drops it: it must change at least one)
        foreach (int top in new[] { 1000, 1500, 1800, 2300, 2600, 3000, 3500, 4000 })
            cases.Add(new DeepCase(Arm.F16, 4, 128, 16512, top, IdxKind.NearTies));
        foreach (var arm in new[] { Arm.F16, Arm.F32, Arm.BF16 })
            cases.Add(new DeepCase(arm, 4, 128, 16512, 2048, IdxKind.Nan));
        cases.Add(new DeepCase(Arm.F16, 4, 128, 4096, 2048, IdxKind.Nan));
        foreach (int bn in new[] { 1535, 1536, 1537 })      // the boundary list holds 1,536 keys: just under, exactly at, just over
            cases.Add(new DeepCase(Arm.F16, 4, 128, 16512, 2048, IdxKind.Boundary, BoundaryN: bn));
        cases.Add(new DeepCase(Arm.BF16, 4, 128, 32768, 2048, IdxKind.NearTies));
        cases.Add(new DeepCase(Arm.F32, 4, 128, 32768, 2048, IdxKind.ExactTies));

        var died = new Dictionary<uint, int> { [2] = 0, [3] = 0, [4] = 0, [5] = 0, [6] = 0, [7] = 0 };
        foreach (var c in cases)
        {
            var kw = BuildDeepInputs(c, out var qw, out var ww, out var scale, out var qr, out var wr, out var kd);
            var legacy = DeepRun(rig, "nemochonk_indexer_select_leg", c, kw, qw, ww, scale, 0);
            var clean = DeepRun(rig, "nemochonk_indexer_select", c, kw, qw, ww, scale, 0);
            Assert.Equal((uint)c.TopK, legacy.Count);
            Assert.Equal(legacy.Count, clean.Count);
            int diff = Differ(clean.Sel, legacy.Sel);
            var msg = $"{c.Arm} {c.Heads}x{c.Dim} visible {c.Visible} top {c.TopK} {c.Kind}: {diff} of {c.TopK} differ from the recompute kernel";
            _output.WriteLine(msg);
            Assert.True(diff == 0, msg);
            Assert.True(clean.Sel.Zip(clean.Sel.Skip(1), (a, b) => a < b).All(x => x), $"{c}: selection is not strictly ascending");
            if (c.Kind == IdxKind.Continuous && c.Arm == Arm.F32)
            {
                // the baseline itself equals a double reference where scores are far enough apart
                var score = new double[c.Visible];
                for (int j = 0; j < c.Visible; j++)
                    for (int h = 0; h < c.Heads; h++)
                    {
                        double d = 0; for (int e = 0; e < c.Dim; e++) d += qr[h * c.Dim + e] * kd[j * c.Dim + e];
                        score[j] += Math.Max(d, 0) * wr[h] * scale;
                    }
                var expect = Enumerable.Range(0, c.Visible).OrderByDescending(j => score[j]).ThenBy(j => j).Take(c.TopK).OrderBy(j => j).ToArray();
                Assert.True(Differ(clean.Sel, expect) <= 2, $"{c}: differs from the double reference in {Differ(clean.Sel, expect)} positions");
            }
            if (c.Visible >= 16512 || c.Visible >= Lim - 1)
            {
                foreach (uint mut in new uint[] { 2, 3, 4, 5, 6, 7 })
                {
                    var m = DeepRun(rig, "nemochonk_indexer_select", c, kw, qw, ww, scale, mut);
                    bool changed = m.Count != clean.Count || Differ(m.Sel, clean.Sel) > 0;
                    if (changed) { died[mut]++; _output.WriteLine($"   mutant {mut} changes the selection ({Differ(m.Sel, clean.Sel)} positions)"); }
                    // a mutant that is DEFINED to act on a case must die there
                    if (mut == 3 && c.Kind == IdxKind.NearTies && c.Visible == 16512 && c.Arm == Arm.F16 && c.Dim == 128) Assert.True(changed, $"{c}: mutant 3 (no boundary recompute) survived near ties");
                    if (mut == 2 && c.Kind == IdxKind.ExactTies && c.Visible == 16512 && c.Dim == 128) Assert.True(changed, $"{c}: mutant 2 (wrong tie-break) survived exact ties");
                    if (mut == 7 && c.Kind == IdxKind.Boundary && c.BoundaryN == 1537) Assert.True(changed, $"{c}: mutant 7 (list capacity compare one too loose) survived with 1,537 boundary keys");
                    if (mut == 7 && c.Kind == IdxKind.Boundary && c.BoundaryN <= 1536) Assert.True(!changed, $"{c}: mutant 7 changed a case within the list capacity");
                    if (mut == 4 && c.Kind == IdxKind.MixedSign && c.Visible == 16512) Assert.True(changed, $"{c}: mutant 4 (F16 key without the monotone order) survived mixed-sign scores");
                    if (mut == 5 && c.Kind == IdxKind.TopLast && c.Visible == Lim + 1) Assert.True(changed, $"{c}: mutant 5 (LDS fallback threshold off by one) survived: the best key, at the last position, was dropped by the clean kernel only if the cache were used past its capacity");
                    if (mut == 5 && c.Visible != Lim + 1) Assert.True(!changed, $"{c}: mutant 5 changed a case it must not touch");
                }
            }
        }
        _output.WriteLine($"mutants that changed the selection somewhere: tie-break {died[2]}, no-boundary {died[3]}, F16-key {died[4]}, threshold {died[5]}, list-last {died[6]}, list-capacity {died[7]}");
        Assert.All(died.Values, v => Assert.True(v > 0));
        Assert.True(died[6] >= 1, "mutant 6 (boundary list drops its last entry) survived every near-tie case");
    }

    /// <summary>
    /// The cached indexer kernel declares 32,652 B of LDS: a device offering less must get the recompute kernel (5,452 B), as must long prefill chunks and the legacy switch.
    /// A mutant that ignores the device limit would pick the cached kernel at 16,384 B and fail here; the real device must clear the bar for the cache kernel to be exercised at all.
    /// </summary>
    [SkippableFact]
    public void IndexerKernelName_RespectsDeviceSharedMemoryLimit()
    {
        const string Cached = "nemochonk_indexer_select", Leg = "nemochonk_indexer_select_leg";
        uint need = DotLLM.Vulkan.VulkanNemoChonkTransformerModel.IndexerCachedLdsBytes;
        Assert.Equal(32652u, need);
        Assert.Equal(Leg, DotLLM.Vulkan.VulkanNemoChonkTransformerModel.IndexerKernelName(1, false, 16384));       // the Vulkan minimum guarantee is 16 KiB
        Assert.Equal(Leg, DotLLM.Vulkan.VulkanNemoChonkTransformerModel.IndexerKernelName(1, false, need - 1));
        Assert.Equal(Cached, DotLLM.Vulkan.VulkanNemoChonkTransformerModel.IndexerKernelName(1, false, need));
        Assert.Equal(Cached, DotLLM.Vulkan.VulkanNemoChonkTransformerModel.IndexerKernelName(DotLLM.Vulkan.VulkanNemoChonkTransformerModel.IndexerCachedMaxRows, false, 65536));
        Assert.Equal(Leg, DotLLM.Vulkan.VulkanNemoChonkTransformerModel.IndexerKernelName(DotLLM.Vulkan.VulkanNemoChonkTransformerModel.IndexerCachedMaxRows + 1, false, 65536));
        Assert.Equal(Leg, DotLLM.Vulkan.VulkanNemoChonkTransformerModel.IndexerKernelName(1, true, 65536));
        NemoChonkVulkanTests.SkipUnlessGpu();
        using var rig = new Rig();
        Assert.True(rig.Device.MaxComputeSharedMemorySize >= need, $"this device offers {rig.Device.MaxComputeSharedMemorySize} B; the cached kernel needs {need} B");
        Assert.Equal(Cached, DotLLM.Vulkan.VulkanNemoChonkTransformerModel.IndexerKernelName(1, false, rig.Device.MaxComputeSharedMemorySize));
    }

    /// <summary>
    /// Opt-in timing (<c>DOTLLM_NEMOCHONK_IDX_BENCH=1</c>, hold the GPU lock): the indexer select kernel, recompute baseline vs LDS cache, 64 back-to-back dispatches in one command
    /// buffer at the production shape (4 x 128, top 2048, F16), per key population and depth. Prints microseconds per dispatch; asserts nothing.
    /// </summary>
    [SkippableFact]
    public void IndexerSelect_Timing_RecomputeVsLdsCache()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_IDX_BENCH") == "1", "set DOTLLM_NEMOCHONK_IDX_BENCH=1");
        using var rig = new Rig();
        foreach (var kind in new[] { IdxKind.Continuous, IdxKind.NearTies })
            foreach (int visible in new[] { 4112, 16400 })
            {
                var c = new DeepCase(Arm.F16, 4, 128, visible, 2048, kind);
                var kw = BuildDeepInputs(c, out var qw, out var ww, out var scale, out _, out _, out _);
                var bq = rig.Words(qw); var bw = rig.Words(ww); var bk = rig.Words(kw, (kw.Length + 3) / 4 * 4);
                var bsel = rig.Words([], c.TopK); var bcnt = rig.Words([], 1);
                foreach (string stem in new[] { "nemochonk_indexer_select_leg", "nemochonk_indexer_select", "nemochonk_indexer_select_leg", "nemochonk_indexer_select" })
                {
                    using var k = new OlalaKernel(rig.Device, NemoChonkVulkanTests.SpvDir(), stem + "_f16", 5, 8, []);
                    uint[] push = [1, (uint)(c.Visible - 1), (uint)c.Heads, (uint)c.Dim, (uint)c.TopK, BitConverter.SingleToUInt32Bits(scale), 0, 0];
                    double best = double.MaxValue;
                    for (int rep = 0; rep < 4; rep++)
                    {
                        using var sc = rig.Device.CreateSubmitContext();
                        sc.Begin();
                        KernelSupport.HostToComputeBarrier(sc.CommandBuffer);
                        for (int i = 0; i < 64; i++) { k.Record(sc.CommandBuffer, [bq, bw, bk, bsel, bcnt], push, 1, 1, 1); KernelSupport.ComputeToHostBarrier(sc.CommandBuffer); }
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        sc.SubmitAndWait();
                        best = Math.Min(best, sw.Elapsed.TotalMilliseconds * 1000 / 64);
                    }
                    _output.WriteLine($"{kind} visible {visible}: {stem}  {best:F0} us / dispatch");
                }
            }
    }

    // ----------------------------- split indexer: keys + pick (#2517 depth) -----------------------------

    /// <summary>Runs the split indexer (nemochonk_indexer_keys then nemochonk_indexer_pick) for <paramref name="rows"/> query rows ending at the case's last key; <paramref name="keysMut"/> / <paramref name="pickMut"/> select the test mutants of each dispatch.</summary>
    private (int[] Sel, uint[] Count) SplitRun(Rig rig, DeepCase c, uint[] kw, uint[] qw, uint[] ww, float scale, uint keysMut, uint pickMut, int rows = 1)
    {
        var (q, w) = (Repeat(qw, rows), Repeat(ww, rows));
        var bq = rig.Words(q); var bw = rig.Words(w); var bk = rig.Words(kw, (kw.Length + 3) / 4 * 4);
        var bsel = rig.Words([], rows * c.TopK); var bcnt = rig.Words([], rows);
        int stride = (c.Visible + 1) / 2 + 3;                    // a stride that is not the row's own word count: rows must not overlap
        var bik = rig.Words([], rows * stride);
        uint basePos = (uint)(c.Visible - rows);
        uint[] Push(uint mut) => [(uint)rows, basePos, (uint)c.Heads, (uint)c.Dim, (uint)c.TopK, BitConverter.SingleToUInt32Bits(scale), mut, (uint)stride, 0];
        uint blocks = (uint)(((c.Visible + 1) / 2 + 127) / 128);
        rig.Run($"nemochonk_indexer_keys_{Sfx(c.Arm)}", 4, 9, [], Push(keysMut), blocks, (uint)rows, bq, bw, bk, bik);
        rig.Run($"nemochonk_indexer_pick_{Sfx(c.Arm)}", 6, 9, [], Push(pickMut), (uint)rows, 1, bq, bw, bk, bik, bsel, bcnt);
        return (rig.ReadWords(bsel, rows * c.TopK).Select(v => (int)v).ToArray(), rig.ReadWords(bcnt, rows));
    }

    /// <summary>Row r is <paramref name="a"/> rotated by r * 32 words, so every row of a multi-row fixture has its own query.</summary>
    private static uint[] Repeat(uint[] a, int n) => Enumerable.Range(0, n).SelectMany(r => a.Skip(r * 32 % a.Length).Concat(a.Take(r * 32 % a.Length))).ToArray();

    /// <summary>The one-workgroup recompute kernel for <paramref name="rows"/> rows (the baseline of the multi-row split case).</summary>
    private (int[] Sel, uint[] Count) LegacyRows(Rig rig, DeepCase c, uint[] kw, uint[] qw, uint[] ww, float scale, int rows)
    {
        var bq = rig.Words(Repeat(qw, rows)); var bw = rig.Words(Repeat(ww, rows)); var bk = rig.Words(kw, (kw.Length + 3) / 4 * 4);
        var bsel = rig.Words([], rows * c.TopK); var bcnt = rig.Words([], rows);
        rig.Run($"nemochonk_indexer_select_leg_{Sfx(c.Arm)}", 5, 8, [], [(uint)rows, (uint)(c.Visible - rows), (uint)c.Heads, (uint)c.Dim, (uint)c.TopK, BitConverter.SingleToUInt32Bits(scale), 0, 0], (uint)rows, 1, bq, bw, bk, bsel, bcnt);
        return (rig.ReadWords(bsel, rows * c.TopK).Select(v => (int)v).ToArray(), rig.ReadWords(bcnt, rows));
    }

    /// <summary>
    /// The split indexer (#2517 depth: scores stored as 16-bit keys by many workgroups, then a one-workgroup selection that re-scores only the boundary bin in exact F32) selects
    /// EXACTLY the keys the 5-pass recompute kernel (<c>nemochonk_indexer_select_leg</c>) selects: at 4K, 16K, 36K and 70K keys (past the one-workgroup cache's 20,928-key limit and
    /// past 16-bit positions), on the F32 / F16 / BF16 arms, the vector (4 x 128) and both scalar score paths, for continuous, mixed-sign, exact-tie, near-tie, F16-overflowing and NaN
    /// scores, with the boundary bin just under / at / over the list capacity (2,048), and for several query rows in one dispatch (each row its own visible count and key row).
    /// Every deliberately wrong form must change the result somewhere it is defined to act: wrong tie-break (pick 2), no boundary recompute (pick 3), key without the monotone sign
    /// order (keys 4), list drops its last entry (pick 6), list capacity compare one too loose (pick 7), odd keys not scored (keys 8), in-lane list offset dropped (pick 9),
    /// newest key not scored (keys 10), output-scan lanes laid 7 keys apart (pick 11).
    /// </summary>
    [SkippableFact]
    public void IndexerSplit_BitIdenticalToRecomputeKernel_AndMutantsFail()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        using var rig = new Rig();
        const int List = 2048;
        var cases = new List<DeepCase>();
        foreach (var arm in Enum.GetValues<Arm>())
            foreach (var kind in new[] { IdxKind.Continuous, IdxKind.MixedSign, IdxKind.ExactTies, IdxKind.NearTies })
                foreach (int visible in new[] { 4096, 16512 })
                    cases.Add(new DeepCase(arm, 4, 128, visible, 2048, kind));
        foreach (var arm in new[] { Arm.F16, Arm.F32 })
            foreach (var kind in new[] { IdxKind.Continuous, IdxKind.NearTies, IdxKind.Overflow })
            {
                cases.Add(new DeepCase(arm, 4, 100, 16512, 1024, kind));     // scalar score path: dim % 8 != 0
                cases.Add(new DeepCase(arm, 9, 64, 16512, 1024, kind));      // scalar score path: heads > 8
            }
        foreach (var kind in new[] { IdxKind.Overflow, IdxKind.MixedSign })
            cases.Add(new DeepCase(Arm.F16, 4, 128, 16512, 2048, kind, kind == IdxKind.Overflow ? 4000f : -1f));
        foreach (int visible in new[] { 2049, 2050, 2303, 2304, 2305, 4097, 20928, 20929, 36001, 70003 })   // odd / even counts, one key past a 256-key block, past the LDS cache limit, past 65,535
            foreach (var kind in new[] { IdxKind.TopLast, IdxKind.NearTies })
                cases.Add(new DeepCase(Arm.F16, 4, 128, visible, 2048, kind));
        foreach (int top in new[] { 1000, 1500, 1800, 2300, 2600, 3000, 3500, 4000 })
            cases.Add(new DeepCase(Arm.F16, 4, 128, 16512, top, IdxKind.NearTies));
        foreach (var arm in new[] { Arm.F16, Arm.F32, Arm.BF16 })
            cases.Add(new DeepCase(arm, 4, 128, 16512, 2048, IdxKind.Nan));
        foreach (int bn in new[] { List - 1, List, List + 1 })
            cases.Add(new DeepCase(Arm.F16, 4, 128, 16512, 2048, IdxKind.Boundary, BoundaryN: bn));
        cases.Add(new DeepCase(Arm.BF16, 4, 128, 36001, 2048, IdxKind.NearTies));
        cases.Add(new DeepCase(Arm.F32, 4, 128, 36001, 2048, IdxKind.ExactTies));
        cases.Add(new DeepCase(Arm.F16, 4, 128, 70003, 2048, IdxKind.ExactTies));

        (uint Keys, uint Pick)[] mutants = [(0, 2), (0, 3), (4, 0), (0, 6), (0, 7), (8, 0), (0, 9), (10, 0), (0, 11)];
        var died = mutants.ToDictionary(m => m, _ => 0);
        foreach (var c in cases)
        {
            var kw = BuildDeepInputs(c, out var qw, out var ww, out var scale, out _, out _, out _);
            var legacy = DeepRun(rig, "nemochonk_indexer_select_leg", c, kw, qw, ww, scale, 0);
            var clean = SplitRun(rig, c, kw, qw, ww, scale, 0, 0);
            Assert.Equal((uint)c.TopK, legacy.Count);
            Assert.Equal(legacy.Count, clean.Count[0]);
            int diff = Differ(clean.Sel, legacy.Sel);
            var msg = $"{c.Arm} {c.Heads}x{c.Dim} visible {c.Visible} top {c.TopK} {c.Kind}{(c.Kind == IdxKind.Boundary ? " " + c.BoundaryN : "")}: {diff} of {c.TopK} differ from the recompute kernel";
            _output.WriteLine(msg);
            Assert.True(diff == 0, msg);
            Assert.True(clean.Sel.Zip(clean.Sel.Skip(1), (a, b) => a < b).All(x => x), $"{c}: selection is not strictly ascending");
            if (c.Visible < 16512 && c.Kind != IdxKind.TopLast) continue;
            foreach (var m in mutants)
            {
                var r = SplitRun(rig, c, kw, qw, ww, scale, m.Keys, m.Pick);
                bool changed = r.Count[0] != clean.Count[0] || Differ(r.Sel, clean.Sel) > 0;
                if (changed) died[m]++;
                bool big = c.Visible == 16512 && c.Dim == 128;
                if (m == (0u, 3u) && c.Kind == IdxKind.NearTies && big && c.Arm == Arm.F16) Assert.True(changed, $"{c}: pick mutant 3 (no boundary recompute) survived near ties");
                if (m == (0u, 2u) && c.Kind == IdxKind.ExactTies && big) Assert.True(changed, $"{c}: pick mutant 2 (wrong tie-break) survived exact ties");
                if (m == (4u, 0u) && c.Kind == IdxKind.MixedSign && big) Assert.True(changed, $"{c}: keys mutant 4 (key without the monotone order) survived mixed-sign scores");
                if (m == (0u, 7u) && c.Kind == IdxKind.Boundary) Assert.True(changed == (c.BoundaryN == List + 1), $"{c}: pick mutant 7 (list capacity one too loose) must change exactly the case one key over the list (changed: {changed})");
                if (m == (8u, 0u) && c.Kind == IdxKind.Continuous) Assert.True(changed, $"{c}: keys mutant 8 (odd keys not scored) survived");
                if (m == (10u, 0u) && c.Kind == IdxKind.TopLast) Assert.True(changed, $"{c}: keys mutant 10 (newest key not scored) survived although the best key is the newest");
                if (m == (0u, 11u) && c.Kind == IdxKind.Continuous) Assert.True(changed, $"{c}: pick mutant 11 (output-scan lanes 7 keys apart) survived");
                if (m == (0u, 9u) && c.Kind == IdxKind.NearTies && big && c.Arm == Arm.F16 && c.TopK == 2048) Assert.True(changed, $"{c}: pick mutant 9 (in-lane list offset dropped) survived near ties");
            }
        }
        _output.WriteLine("mutants that changed the selection somewhere: " + string.Join(", ", died.Select(kv => $"keys {kv.Key.Keys} / pick {kv.Key.Pick}: {kv.Value}")));
        Assert.All(died, kv => Assert.True(kv.Value > 0, $"mutant keys {kv.Key.Keys} / pick {kv.Key.Pick} survived every case"));

        // several query rows in one dispatch: row r sees (visible - rows + r + 1) keys; every row equals the recompute kernel's row
        foreach (var kind in new[] { IdxKind.Continuous, IdxKind.NearTies })
        {
            const int Rows = 5;
            var c = new DeepCase(Arm.F16, 4, 128, 6000, 2048, kind);
            var kw = BuildDeepInputs(c, out var qw, out var ww, out var scale, out _, out _, out _);
            var leg = LegacyRows(rig, c, kw, qw, ww, scale, Rows);
            var split = SplitRun(rig, c, kw, qw, ww, scale, 0, 0, Rows);
            Assert.Equal(leg.Count, split.Count);
            Assert.Equal(0, Differ(leg.Sel, split.Sel));
            Assert.False(leg.Sel.AsSpan(0, c.TopK).SequenceEqual(leg.Sel.AsSpan((Rows - 1) * c.TopK, c.TopK)), "the rows of the multi-row fixture select the same keys: the row index is unobservable");
            _output.WriteLine($"{Rows} rows, {kind}: every row equals the recompute kernel");
        }
        // a dense row (visible <= k) next to a sparse one: count 0 for the dense row
        {
            var c = new DeepCase(Arm.F16, 4, 128, 2049, 2048, IdxKind.Continuous);
            var kw = BuildDeepInputs(c, out var qw, out var ww, out var scale, out _, out _, out _);
            var split = SplitRun(rig, c, kw, qw, ww, scale, 0, 0, 2);
            Assert.Equal(new uint[] { 0, 2048 }, split.Count);
        }
    }

    /// <summary>
    /// Opt-in timing (<c>DOTLLM_NEMOCHONK_IDX_BENCH=1</c>, hold the GPU lock): the one-workgroup LDS-cache indexer against the split pair (keys + pick), 64 back-to-back
    /// selections in one command buffer at the production shape (4 x 128, top 2048, F16). Prints microseconds per selection; asserts nothing.
    /// </summary>
    [SkippableFact]
    public void IndexerSplit_Timing_OneWorkgroupVsSplit()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_IDX_BENCH") == "1", "set DOTLLM_NEMOCHONK_IDX_BENCH=1");
        using var rig = new Rig();
        foreach (var kind in new[] { IdxKind.Continuous, IdxKind.NearTies })
            foreach (int visible in new[] { 4112, 16400, 36016 })
            {
                var c = new DeepCase(Arm.F16, 4, 128, visible, 2048, kind);
                var kw = BuildDeepInputs(c, out var qw, out var ww, out var scale, out _, out _, out _);
                var bq = rig.Words(qw); var bw = rig.Words(ww); var bk = rig.Words(kw, (kw.Length + 3) / 4 * 4);
                var bsel = rig.Words([], c.TopK); var bcnt = rig.Words([], 1);
                int stride = (visible + 1) / 2;
                var bik = rig.Words([], stride);
                using var one = new OlalaKernel(rig.Device, NemoChonkVulkanTests.SpvDir(), "nemochonk_indexer_select_f16", 5, 8, []);
                using var keys = new OlalaKernel(rig.Device, NemoChonkVulkanTests.SpvDir(), "nemochonk_indexer_keys_f16", 4, 9, []);
                using var pick = new OlalaKernel(rig.Device, NemoChonkVulkanTests.SpvDir(), "nemochonk_indexer_pick_f16", 6, 9, []);
                uint[] push = [1, (uint)(c.Visible - 1), (uint)c.Heads, (uint)c.Dim, (uint)c.TopK, BitConverter.SingleToUInt32Bits(scale), 0, (uint)stride, 0];
                uint blocks = (uint)((stride + 127) / 128);
                foreach (string arm in new[] { "one-workgroup", "split", "keys only", "one-workgroup", "split", "keys only" })
                {
                    double best = double.MaxValue;
                    for (int rep = 0; rep < 4; rep++)
                    {
                        using var sc = rig.Device.CreateSubmitContext();
                        sc.Begin();
                        KernelSupport.HostToComputeBarrier(sc.CommandBuffer);
                        for (int i = 0; i < 64; i++)
                        {
                            if (arm == "one-workgroup") one.Record(sc.CommandBuffer, [bq, bw, bk, bsel, bcnt], push.AsSpan(0, 6).ToArray().Concat(new uint[] { 0, 0 }).ToArray(), 1, 1, 1);
                            else
                            {
                                keys.Record(sc.CommandBuffer, [bq, bw, bk, bik], push, blocks, 1, 1);
                                KernelSupport.ComputeToHostBarrier(sc.CommandBuffer);
                                if (arm == "split") pick.Record(sc.CommandBuffer, [bq, bw, bk, bik, bsel, bcnt], push, 1, 1, 1);
                            }
                            KernelSupport.ComputeToHostBarrier(sc.CommandBuffer);
                        }
                        var sw = System.Diagnostics.Stopwatch.StartNew();
                        sc.SubmitAndWait();
                        best = Math.Min(best, sw.Elapsed.TotalMilliseconds * 1000 / 64);
                    }
                    _output.WriteLine($"{kind} visible {visible}: {arm,-14} {best:F0} us / selection");
                }
            }
    }

    // ----------------------------- four-wave MQA (#2517 depth) -----------------------------

    /// <summary>One MQA dispatch (one query row at the last position): the one-wave kernel, or the four-wave kernel with test mutant <paramref name="mut"/>; returns the stored output words.</summary>
    private static uint[] MqaRun(Rig rig, Arm arm, int nh, int hd, int cap, uint[] qw, uint[] kw, uint[] vw, int[]? list, int topK, bool fourWave, uint mut = 0)
    {
        var bq = rig.Words(qw); var bk = rig.Words(kw, (kw.Length + 3) / 4 * 4); var bv = rig.Words(vw);
        var bsel = rig.Words((list ?? []).Select(x => (uint)x).ToArray(), topK); var bcnt = rig.Words([(uint)(list?.Length ?? 0)]);
        int outWords = arm == Arm.F32 ? nh * hd : (nh * hd + 1) / 2;
        var bo = rig.Words(Enumerable.Repeat(0xDEADBEEFu, outWords).ToArray());
        uint[] push = [1, (uint)(cap - 1), (uint)nh, (uint)hd, BitConverter.SingleToUInt32Bits(0.0625f), (uint)topK, list is null ? 0u : 1u, 0];
        rig.Run((fourWave ? "nemochonk_mqa_mw_" : "nemochonk_mqa_") + Sfx(arm), 6, 8, fourWave ? [mut] : [], push, (uint)nh, 1, bq, bk, bv, bsel, bcnt, bo);
        return rig.ReadWords(bo, outWords);
    }

    /// <summary>
    /// The four-wave MQA kernel (#2517 depth: 256 lanes per head, the indexer list staged in shared memory, one P.V pass, probabilities normalised once) stores EXACTLY
    /// the bits of the one-wave kernel (<c>nemochonk_mqa</c>, untouched, the baseline): every arm; head dim 256 (production), 512, 100 (scalar score loop) and 8; dense rows
    /// of 301, 1,029 and 2,047 keys and indexer lists of 2,048 and 1,003 keys out of 5,000. The scores spread over a few units, and each wrong form must change the output:
    /// the softmax sum reduced from 256 lanes' partial sums instead of the one-wave kernel's 64 (1: another rounding order; must die on most cases and on the production
    /// list), the staged list shifted by one key for the fourth in-flight P.V key (2), the last key's score not exponentiated (3), keys from index 256 not normalised (4).
    /// Skips on a device whose subgroups are not 64 lanes (the host does not take the kernel there).
    /// </summary>
    [SkippableFact]
    public void MqaFourWave_BitIdenticalToOneWaveKernel_AndMutantsFail()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        using var rig = new Rig();
        Skip.IfNot(rig.Device.SubgroupSize == 64, $"subgroup size {rig.Device.SubgroupSize}: the host keeps the one-wave kernel");
        const int Nh = 16, TopK = 2048;
        var died = new Dictionary<uint, int> { [1] = 0, [2] = 0, [3] = 0, [4] = 0 };
        int cases = 0;
        foreach (int hd in new[] { 256, 512, 100, 8 })
            foreach (var arm in Enum.GetValues<Arm>())
                foreach (var (cap, listLen) in new[] { (301, 0), (1029, 0), (2047, 0), (5000, 2048), (5000, 1003) })
                {
                    if (hd != 256 && (arm != Arm.F16 || cap == 1029)) continue;
                    var rng = new Random(25170 + hd + cap + listLen);
                    var q = new float[Nh * hd]; for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1) * 4f / MathF.Sqrt(hd / 16f);
                    var kRows = Enumerable.Range(0, cap).Select(_ => Enumerable.Range(0, hd).Select(__ => (float)(rng.NextDouble() * 2 - 1)).ToArray()).ToArray();
                    var vRows = Enumerable.Range(0, cap).Select(_ => Enumerable.Range(0, hd).Select(__ => (float)(rng.NextDouble() * 2 - 1)).ToArray()).ToArray();
                    var kw = HalfRows(kRows, hd, out _); var vw = HalfRows(vRows, hd, out _);
                    var qw = PackAct(q, arm, out _);
                    int[]? list = listLen == 0 ? null : Enumerable.Range(0, cap).OrderBy(_ => rng.Next()).Take(listLen).OrderBy(x => x).ToArray();
                    int n = list?.Length ?? cap;
                    var one = MqaRun(rig, arm, Nh, hd, cap, qw, kw, vw, list, TopK, false);
                    Assert.True(one.Distinct().Count() > one.Length / 4 && !one.Contains(0xDEADBEEFu), "degenerate MQA fixture: the output is nearly constant or unwritten");
                    var four = MqaRun(rig, arm, Nh, hd, cap, qw, kw, vw, list, TopK, true);
                    int diff = one.Zip(four, (a, b) => a == b ? 0 : 1).Sum();
                    cases++;
                    var line = $"MQA {Nh} x {hd} {arm} {(list is null ? "dense" : "list")} n {n}: {diff} of {one.Length} output words differ between the one-wave and the four-wave kernel; mutants changed:";
                    foreach (uint mut in new uint[] { 1, 2, 3, 4 })
                    {
                        var m = MqaRun(rig, arm, Nh, hd, cap, qw, kw, vw, list, TopK, true, mut);
                        int changed = m.Zip(four, (a, b) => a == b ? 0 : 1).Sum();
                        if (changed > 0) died[mut]++;
                        line += $" {mut}: {changed}";
                        if (mut != 1 && !(mut == 4 && n <= 256)) Assert.True(changed > 0, $"{Nh} x {hd} {arm} n {n}: mutant {mut} survived");
                        if (mut == 1 && hd == 256 && arm == Arm.F32 && listLen == 2048) Assert.True(changed > 0, "mutant 1 (softmax sum in another order) survived the production list on the F32 arm");
                    }
                    _output.WriteLine(line);
                    Assert.Equal(0, diff);
                }
        _output.WriteLine($"{cases} cases; mutants that changed the output: sum order {died[1]}, list shift {died[2]}, last exp {died[3]}, unnormalised {died[4]}");
        Assert.True(died[1] >= cases / 2, $"mutant 1 (softmax sum in another order) changed only {died[1]} of {cases} cases: the fixture barely sees the reduction order");
    }

    /// <summary>The four-wave attention kernel is taken only for small chunks, on 64-lane-subgroup devices with its 18,688 B of shared memory; the Vulkan minimum (16 KiB) and prefill chunks keep the one-wave kernel.</summary>
    [Fact]
    public void MqaMultiWaveFor_RespectsDeviceAndChunkRows()
    {
        static bool F(int rows, bool on, int hd, uint sg, uint lds) => DotLLM.Vulkan.VulkanNemoChonkTransformerModel.MqaMultiWaveFor(rows, on, hd, sg, lds);
        uint need = DotLLM.Vulkan.VulkanNemoChonkTransformerModel.MqaMultiWaveLdsBytes;
        Assert.Equal(18688u, need);
        Assert.True(F(1, true, 256, 64, 32768));
        Assert.True(F(8, true, 512, 64, need));
        Assert.False(F(9, true, 256, 64, 32768));
        Assert.False(F(1, false, 256, 64, 32768));
        Assert.False(F(1, true, 514, 64, 32768));
        Assert.False(F(1, true, 256, 32, 32768));
        Assert.False(F(1, true, 256, 64, need - 1));
        Assert.False(F(1, true, 256, 64, 16384));
    }

    /// <summary>
    /// Opt-in timing (<c>DOTLLM_NEMOCHONK_IDX_BENCH=1</c>, hold the GPU lock): the one-wave and the four-wave MQA kernel at the production shape (16 heads x 256, F16,
    /// indexer list of 2,048 keys out of 16,400), 64 dispatches cycling over EIGHT separate K / V cache pairs (8 attention layers, 134 MB: the rows are not
    /// cache-resident between dispatches, as in a real forward). Prints microseconds per dispatch; asserts nothing.
    /// </summary>
    [SkippableFact]
    public void Mqa_Timing_OneWaveVsFourWave()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_IDX_BENCH") == "1", "set DOTLLM_NEMOCHONK_IDX_BENCH=1");
        using var rig = new Rig();
        const int Nh = 16, Hd = 256, Cap = 16400, TopK = 2048, Layers = 8;
        var rng = new Random(7);
        var q = new float[Nh * Hd]; for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);
        var kw = new uint[Cap * Hd / 2]; for (int i = 0; i < kw.Length; i++) kw[i] = (uint)BitConverter.HalfToUInt16Bits((Half)(rng.NextDouble() * 2 - 1)) * 0x10001u;
        var qw = PackAct(q, Arm.F16, out _);
        var list = Enumerable.Range(0, Cap).OrderBy(_ => rng.Next()).Take(TopK).OrderBy(x => x).Select(x => (uint)x).ToArray();
        var bq = rig.Words(qw);
        var bks = Enumerable.Range(0, Layers).Select(_ => rig.Words(kw)).ToArray(); var bvs = Enumerable.Range(0, Layers).Select(_ => rig.Words(kw)).ToArray();
        var bsel = rig.Words(list); var bcnt = rig.Words([(uint)TopK]); var bo = rig.Words([], Nh * Hd / 2);
        uint[] push = [1, Cap - 1, Nh, Hd, BitConverter.SingleToUInt32Bits(0.0625f), TopK, 1, 0];
        foreach (bool four in new[] { false, true, false, true, false, true })
        {
            using var k = four ? new OlalaKernel(rig.Device, NemoChonkVulkanTests.SpvDir(), "nemochonk_mqa_mw_f16", 6, 8, [0u])
                               : new OlalaKernel(rig.Device, NemoChonkVulkanTests.SpvDir(), "nemochonk_mqa_f16", 6, 8, []);
            double best = double.MaxValue;
            for (int rep = 0; rep < 4; rep++)
            {
                using var sc = rig.Device.CreateSubmitContext();
                sc.Begin();
                KernelSupport.HostToComputeBarrier(sc.CommandBuffer);
                for (int i = 0; i < 64; i++) { k.Record(sc.CommandBuffer, [bq, bks[i % Layers], bvs[i % Layers], bsel, bcnt, bo], push, Nh, 1, 1); KernelSupport.ComputeToHostBarrier(sc.CommandBuffer); }
                var sw = System.Diagnostics.Stopwatch.StartNew();
                sc.SubmitAndWait();
                best = Math.Min(best, sw.Elapsed.TotalMilliseconds * 1000 / 64);
            }
            _output.WriteLine($"MQA list 2048 of {Cap}: {(four ? "four-wave" : "one-wave ")} {best:F0} us / dispatch");
        }
    }

    /// <summary>
    /// MQA on every arm (F32 / F16 / BF16 activations) at the production head dim (256: vector path) and at head dim 100 (scalar fallback, K cache exactly 60,200 bytes of 301 keys
    /// rounded up to 16 bytes as the host allocates it), dense and with an indexer list, against a double reference built from the activations the arm actually stores.
    /// </summary>
    [SkippableFact]
    public void Mqa_Variants_MatchReference_OnEveryArm_AndScalarFallback()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        using var rig = new Rig();
        const int Nh = 4, Cap = 301, TopK = 128;
        foreach (int hd in new[] { 256, 100 })
            foreach (var arm in Enum.GetValues<Arm>())
            {
                var rng = new Random(2517 + hd);
                var q = new float[Nh * hd]; for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);
                var kRows = Enumerable.Range(0, Cap).Select(_ => Enumerable.Range(0, hd).Select(__ => (float)(rng.NextDouble() * 2 - 1)).ToArray()).ToArray();
                var vRows = Enumerable.Range(0, Cap).Select(_ => Enumerable.Range(0, hd).Select(__ => (float)(rng.NextDouble() * 2 - 1)).ToArray()).ToArray();
                var kw = HalfRows(kRows, hd, out var kd); var vw = HalfRows(vRows, hd, out var vd);
                var qw = PackAct(q, arm, out var qr);
                var list = Enumerable.Range(0, Cap).OrderBy(_ => rng.Next()).Take(101).OrderBy(x => x).ToArray();
                const float scale = 0.0625f;
                foreach (bool sparse in new[] { false, true })
                {
                    var keys = sparse ? list : Enumerable.Range(0, Cap).ToArray();
                    var want = new double[Nh * hd];
                    for (int h = 0; h < Nh; h++)
                    {
                        var sc = keys.Select(j => { double d = 0; for (int e = 0; e < hd; e++) d += qr[h * hd + e] * kd[j * hd + e]; return d * scale; }).ToArray();
                        double m = sc.Max(), sum = sc.Sum(v => Math.Exp(v - m));
                        for (int e = 0; e < hd; e++) { double a = 0; for (int i = 0; i < keys.Length; i++) a += Math.Exp(sc[i] - m) / sum * vd[keys[i] * hd + e]; want[h * hd + e] = a; }
                    }
                    var bq = rig.Words(qw); var bk = rig.Words(kw, (kw.Length + 3) / 4 * 4); var bv = rig.Words(vw);
                    var bsel = rig.Words(list.Select(x => (uint)x).Concat(new uint[TopK - list.Length]).ToArray()); var bcnt = rig.Words([(uint)(sparse ? list.Length : 0)]);
                    var bo = rig.Words([], arm == Arm.F32 ? Nh * hd : (Nh * hd + 1) / 2);
                    rig.Run("nemochonk_mqa_" + Sfx(arm), 6, 8, [], [1, Cap - 1, Nh, (uint)hd, BitConverter.SingleToUInt32Bits(scale), TopK, sparse ? 1u : 0u, 0], Nh, 1, bq, bk, bv, bsel, bcnt, bo);
                    var got = UnpackAct(rig.ReadWords(bo, arm == Arm.F32 ? Nh * hd : (Nh * hd + 1) / 2), Nh * hd, arm);
                    double err = got.Select((g, i) => Math.Abs(g - want[i])).Max();
                    double gate = arm switch { Arm.F32 => 2e-5, Arm.F16 => 2e-3, _ => 1.2e-2 };   // one rounding of the stored output (|o| < 1): 2^-11 / 2^-8 relative
                    _output.WriteLine($"MQA hd {hd} {arm} {(sparse ? "list" : "dense")}: max abs err {err:E2} (gate {gate:E1})");
                    Assert.True(err < gate, $"MQA hd {hd} {arm} {(sparse ? "list" : "dense")}: {err:E3}");
                }
            }
    }

    // ----------------------------- attention at depth (#2517) -----------------------------

    /// <summary>
    /// MQA (nemochonk_mqa_f32) at the production head shape (16 query heads, head dim 256, one F16 K/V head): dense rows over 301 keys (four-key batches plus a one-key tail
    /// in P.V) and an indexer list of 101 keys (sel / cnt), against a double-precision reference built from the same F16 caches. The vector paths keep the scalar
    /// loops' arithmetic order, so the gate is F32 rounding only.
    /// </summary>
    [SkippableFact]
    public void Mqa_MatchesReference_AtProductionShape()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        const int Nh = 16, Hd = 256, Cap = 320, TopK = 128;
        var rng = new Random(2517);
        var q = new float[Nh * Hd]; for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);
        var kCache = new double[Cap * Hd]; var vCache = new double[Cap * Hd];
        var kw = new uint[Cap * Hd / 2]; var vw = new uint[Cap * Hd / 2];
        for (int i = 0; i < Cap * Hd; i++)
        {
            var kh = (Half)(rng.NextDouble() * 2 - 1); var vh = (Half)(rng.NextDouble() * 2 - 1);
            kCache[i] = (double)kh; vCache[i] = (double)vh;
            kw[i >> 1] |= (uint)BitConverter.HalfToUInt16Bits(kh) << (16 * (i & 1));
            vw[i >> 1] |= (uint)BitConverter.HalfToUInt16Bits(vh) << (16 * (i & 1));
        }
        var list = Enumerable.Range(0, Cap).OrderBy(_ => rng.Next()).Take(101).OrderBy(x => x).ToArray();
        const float scale = 1f / 16f;
        double[] Reference(int[] keys)
        {
            var o = new double[Nh * Hd];
            for (int h = 0; h < Nh; h++)
            {
                var sc = keys.Select(j => { double d = 0; for (int e = 0; e < Hd; e++) d += q[h * Hd + e] * kCache[j * Hd + e]; return d * scale; }).ToArray();
                double m = sc.Max(), sum = sc.Sum(v => Math.Exp(v - m));
                for (int e = 0; e < Hd; e++) { double a = 0; for (int i = 0; i < keys.Length; i++) a += Math.Exp(sc[i] - m) / sum * vCache[keys[i] * Hd + e]; o[h * Hd + e] = a; }
            }
            return o;
        }
        using var rig = new Rig();
        double Run(bool sparse, int[] keys, int basePos)
        {
            var bq = rig.Floats(q); var bk = rig.Words(kw); var bv = rig.Words(vw);
            var bsel = rig.Words(list.Select(x => (uint)x).Concat(new uint[TopK - list.Length]).ToArray()); var bcnt = rig.Words([(uint)(sparse ? list.Length : 0)]);
            var bo = rig.Floats([], Nh * Hd);
            rig.Run("nemochonk_mqa_f32", 6, 8, [], [1, (uint)basePos, Nh, Hd, BitConverter.SingleToUInt32Bits(scale), TopK, sparse ? 1u : 0u, 0], Nh, 1, bq, bk, bv, bsel, bcnt, bo);
            var got = rig.Read(bo, Nh * Hd).Select(v => (double)v).ToArray();
            var want = Reference(keys);
            return got.Zip(want, (g, w) => Math.Abs(g - w)).Max();
        }
        double dense = Run(false, Enumerable.Range(0, 301).ToArray(), 300);
        double sparse = Run(true, list, 300);
        _output.WriteLine($"MQA max abs err vs reference: dense (301 keys) {dense:E2}, indexer list (101 keys) {sparse:E2}");
        Assert.True(dense < 2e-5, $"dense MQA differs from the reference: {dense:E3}");
        Assert.True(sparse < 2e-5, $"sparse MQA differs from the reference: {sparse:E3}");
    }

    /// <summary>
    /// Indexer selection (nemochonk_indexer_select_f32) at the production shape (4 heads x 128, F16 keys) over 301 visible keys, top 64: the ascending position list equals the
    /// scalar reference's top-k (continuous random scores, so no near-ties).
    /// </summary>
    [SkippableFact]
    public void IndexerSelect_MatchesReference_AtProductionShape()
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        const int Heads = 4, Dim = 128, TopK = 64, Visible = 301;
        var rng = new Random(25172);
        var q = new float[Heads * Dim]; for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);
        var w = new float[Heads]; for (int i = 0; i < Heads; i++) w[i] = (float)(rng.NextDouble() + 0.2);
        var kd = new double[Visible * Dim]; var kw = new uint[Visible * Dim / 2];
        for (int i = 0; i < Visible * Dim; i++)
        {
            var h = (Half)(rng.NextDouble() * 2 - 1); kd[i] = (double)h;
            kw[i >> 1] |= (uint)BitConverter.HalfToUInt16Bits(h) << (16 * (i & 1));
        }
        float scale = 1f / MathF.Sqrt(Heads * Dim);
        var score = new double[Visible];
        for (int j = 0; j < Visible; j++)
            for (int h = 0; h < Heads; h++)
            {
                double d = 0; for (int e = 0; e < Dim; e++) d += q[h * Dim + e] * kd[j * Dim + e];
                score[j] += Math.Max(d, 0) * w[h] * scale;
            }
        var expect = Enumerable.Range(0, Visible).OrderByDescending(j => score[j]).Take(TopK).OrderBy(j => j).ToArray();
        using var rig = new Rig();
        var bq = rig.Floats(q); var bw = rig.Floats(w); var bk = rig.Words(kw);
        var bsel = rig.Floats([], TopK); var bcnt = rig.Floats([], 1);
        rig.Run("nemochonk_indexer_select_f32", 5, 8, [], [1, Visible - 1, Heads, Dim, TopK, BitConverter.SingleToUInt32Bits(scale), 0, 0], 1, 1, bq, bw, bk, bsel, bcnt);
        Assert.Equal((uint)TopK, BitConverter.SingleToUInt32Bits(rig.Read(bcnt, 1)[0]));
        var got = rig.Read(bsel, TopK).Select(v => (int)BitConverter.SingleToUInt32Bits(v)).ToArray();
        int wrong = got.Zip(expect, (a, b) => a == b ? 0 : 1).Sum();
        _output.WriteLine($"indexer: {wrong} of {TopK} selected positions differ from the reference");
        Assert.Equal(0, wrong);
    }
}
