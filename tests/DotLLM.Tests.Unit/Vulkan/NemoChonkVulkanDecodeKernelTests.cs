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
        var sig = new double[E];
        for (int e = 0; e < E; e++) { double a = 0; for (int h = 0; h < H; h++) a += (double)w[e * H + h] * x[t * H + h]; sig[e] = 1.0 / (1.0 + Math.Exp(-a)); }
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
            rig.Run("nemochonk_mqa_f32", 6, 7, [], [1, (uint)basePos, Nh, Hd, BitConverter.SingleToUInt32Bits(scale), TopK, sparse ? 1u : 0u], Nh, 1, bq, bk, bv, bsel, bcnt, bo);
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
        rig.Run("nemochonk_indexer_select_f32", 5, 7, [], [1, Visible - 1, Heads, Dim, TopK, BitConverter.SingleToUInt32Bits(scale), 0], 1, 1, bq, bw, bk, bsel, bcnt);
        Assert.Equal((uint)TopK, BitConverter.SingleToUInt32Bits(rig.Read(bcnt, 1)[0]));
        var got = rig.Read(bsel, TopK).Select(v => (int)BitConverter.SingleToUInt32Bits(v)).ToArray();
        int wrong = got.Zip(expect, (a, b) => a == b ? 0 : 1).Sum();
        _output.WriteLine($"indexer: {wrong} of {TopK} selected positions differ from the reference");
        Assert.Equal(0, wrong);
    }
}
