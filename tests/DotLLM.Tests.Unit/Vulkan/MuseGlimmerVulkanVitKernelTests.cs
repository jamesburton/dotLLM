using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Op-level parity of the Muse Glimmer ViT kernels (<c>gvit_*</c>, issue #2447) against double-precision references written from the formulas, not from the shaders. Weights are random GGUF
/// blocks decoded by the reference itself. Errors are judged after the activation rounding, so every bound is a few units of 2^-11 (F16) or 2^-8 (BF16). Set
/// <c>DOTLLM_GLIMMER_SPV_OVERRIDE</c> to a directory of mutated shader copies to prove that a gate can fail.
/// </summary>
[Trait("Category", "GPU")]
public sealed class MuseGlimmerVulkanVitKernelTests : IDisposable
{
    private const int E = 1536;
    private const float Rs = VulkanMuseGlimmerVisionEncoder.ResScale;
    private readonly ITestOutputHelper _out;
    private readonly Random _rnd = new(2447);
    private readonly List<IDisposable> _own = [];
    private VulkanDevice? _dev;

    public MuseGlimmerVulkanVitKernelTests(ITestOutputHelper output) => _out = output;

    public void Dispose()
    {
        for (int i = _own.Count - 1; i >= 0; i--) _own[i].Dispose();
        _dev?.Dispose();
    }

    private VulkanDevice Dev
    {
        get
        {
            Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
            Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
            return _dev ??= VulkanDevice.Create();
        }
    }

    private static string SpvDir(string name)
        => Environment.GetEnvironmentVariable("DOTLLM_GLIMMER_SPV_OVERRIDE") is { Length: > 0 } o && File.Exists(Path.Combine(o, name + ".spv")) ? o : Inkling2VulkanTests.SpvDir();

    // ───────────── formats ─────────────

    private static float FromBits(ushort u, bool f16) => f16 ? (float)BitConverter.UInt16BitsToHalf(u) : BitConverter.UInt32BitsToSingle((uint)u << 16);
    private static ushort ToBits(float f, bool f16)
    {
        if (f16) return BitConverter.HalfToUInt16Bits((Half)f);
        uint b = BitConverter.SingleToUInt32Bits(f);
        return (ushort)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
    }

    private ushort[] RandomAct(int n, float amp, bool f16)
    {
        var r = new ushort[n];
        for (int i = 0; i < n; i++) r[i] = ToBits((float)(_rnd.NextDouble() * 2 - 1) * amp, f16);
        return r;
    }

    private float[] Random(int n, float amp, float offset = 0)
    {
        var r = new float[n];
        for (int i = 0; i < n; i++) r[i] = (float)(_rnd.NextDouble() * 2 - 1) * amp + offset;
        return r;
    }

    private static double[] Widen(ushort[] u, bool f16) { var r = new double[u.Length]; for (int i = 0; i < r.Length; i++) r[i] = FromBits(u[i], f16); return r; }

    /// <summary>Random weights [m][k] in GGUF layout (0 Q8_0, 1 Q4_1, 2 BF16) with their decoded values.</summary>
    private (byte[] Blob, double[] W) Weights(int wt, int m, int k)
    {
        var w = new double[m * k];
        if (wt == 2)
        {
            var bits = RandomAct(m * k, 0.04f, f16: false);
            return (MemoryMarshal.AsBytes(bits.AsSpan()).ToArray(), Widen(bits, false));
        }
        int block = wt == 0 ? 34 : 20, blocks = m * k / 32;
        var blob = new byte[blocks * block];
        _rnd.NextBytes(blob);
        for (int b = 0; b < blocks; b++)
        {
            var s = blob.AsSpan(b * block, block);
            var d = (Half)(float)(wt == 0 ? 1e-4 + _rnd.NextDouble() * 4e-4 : 2e-3 + _rnd.NextDouble() * 5e-3);
            MemoryMarshal.Write(s, in d);
            if (wt == 0) { for (int i = 0; i < 32; i++) w[b * 32 + i] = (double)(float)d * (sbyte)s[2 + i]; continue; }
            var min = (Half)(float)(-0.03 + _rnd.NextDouble() * 0.01);
            MemoryMarshal.Write(s[2..], in min);
            for (int i = 0; i < 16; i++)
            {
                w[b * 32 + i] = (double)(float)d * (s[4 + i] & 15) + (float)min;
                w[b * 32 + 16 + i] = (double)(float)d * (s[4 + i] >> 4) + (float)min;
            }
        }
        return (blob, w);
    }

    // ───────────── device ─────────────

    private VulkanDevice.Buffer Up<T>(T[] a) where T : unmanaged
    {
        var bytes = MemoryMarshal.AsBytes(a.AsSpan()).ToArray();
        Array.Resize(ref bytes, (bytes.Length + 3) & ~3);
        var b = Dev.AllocateDeviceLocal(Math.Max(256, bytes.Length));
        _own.Add(b);
        Dev.Upload(bytes, b);
        return b;
    }

    private double[] Down(VulkanDevice.Buffer b, int n, bool f16)
    {
        var raw = new float[(n + 1) / 2];
        Dev.Download(b, raw);
        return Widen(MemoryMarshal.Cast<float, ushort>(raw.AsSpan())[..n].ToArray(), f16);
    }

    private void Dispatch(string name, uint[] spec, uint[] push, uint gx, uint gy, uint gz, params VulkanDevice.Buffer[] bufs)
    {
        using var k = new OlalaKernel(Dev, SpvDir(name), name, bufs.Length, push.Length, spec);
        using var sub = Dev.CreateSubmitContext();
        sub.Begin();
        KernelSupport.HostToComputeBarrier(sub.CommandBuffer);
        k.Record(sub.CommandBuffer, bufs, push, gx, gy, gz);
        sub.SubmitAndWait();
    }

    /// <summary>Worst |got - want| / (scale + |want|) with scale = the RMS of the reference.</summary>
    private double Worst(string what, double[] want, double[] got)
    {
        double rms = Math.Sqrt(want.Sum(v => v * v) / want.Length), worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            double d = Math.Abs(want[i] - got[i]) / (rms + Math.Abs(want[i]));
            worst = double.IsNaN(got[i]) ? double.PositiveInfinity : Math.Max(worst, d);
        }
        _out.WriteLine($"{what}: worst normalised error {worst:E2}");
        return worst;
    }

    private static double Erf(double x)
    {
        // series for small |x|, continued fraction of erfc beyond: both to ~1e-15
        double a = Math.Abs(x), r;
        if (a < 2.5)
        {
            double term = a, sum = a;
            for (int n = 1; n < 80; n++) { term *= -a * a / n; sum += term / (2 * n + 1); }
            r = 2 / Math.Sqrt(Math.PI) * sum;
        }
        else
        {
            double f = 0;
            for (int n = 60; n > 0; n--) f = n / 2.0 / (a + f);
            r = 1 - Math.Exp(-a * a) / Math.Sqrt(Math.PI) / (a + f);
        }
        return x < 0 ? -r : r;
    }
    private static double Gelu(double x) => 0.5 * x * (1 + Erf(x / Math.Sqrt(2)));
    private static double GeluTanh(double x) => 0.5 * x * (1 + Math.Tanh(Math.Sqrt(2 / Math.PI) * x * (1 + 0.044715 * x * x)));

    private static uint F(float f) => BitConverter.SingleToUInt32Bits(f);

    // ───────────── GEMM ─────────────

    /// <summary>
    /// Every weight format and epilogue, in both arms, on shapes with partial tiles in M (192 = 1.5 x 128; the tower's 1536 and 8960 are exact multiples of 128 and 64) and in T.
    /// The GELU reference is also compared with the tanh form: the shader must match erf and not tanh (the mutant the end-to-end gates cannot see).
    /// </summary>
    [SkippableTheory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    public void Gemm_MatchesDoubleReference(bool coopmat, bool f16)
    {
        if (coopmat) Skip.IfNot(F16GemmCoopmatVariant.Blocked128x128x4.IsSupportedOn(Dev, Inkling2VulkanTests.SpvDir()), "no 64-lane cooperative-matrix device");
        const int K = 1536;
        int tile = coopmat ? 128 : 64;
        var failures = new List<string>();
        int gelus = 0;
        double biasErf = 0, biasTanh = 0;
        foreach (var (m, t) in new[] { (192, 131), (1536, 64), (288, 1) })
            for (int wt = 0; wt < 3; wt++)
            {
                var (blob, w) = Weights(wt, m, K);
                var xb = RandomAct(t * K, 2f, f16); var x = Widen(xb, f16);
                var bias = Random(m, 0.5f).Select(v => (float)(Half)v).ToArray();   // F16-exact, so the F16-stored bias arm has the same reference
                var biasH = Up(bias.Select(v => BitConverter.HalfToUInt16Bits((Half)v)).ToArray());
                var rope = new ushort[t * 96];
                for (int i = 0; i < t; i++)
                    for (int j = 0; j < 24; j++)
                        for (int h = 0; h < 2; h++)
                        {
                            double a = _rnd.NextDouble() * 6;
                            rope[i * 96 + h * 48 + j] = ToBits((float)Math.Cos(a), true); rope[i * 96 + h * 48 + 24 + j] = ToBits((float)Math.Sin(a), true);
                        }
                var y0b = RandomAct(t * m, 3f, f16); var y0 = Widen(y0b, f16);
                var acc = new double[t * m];
                Parallel.For(0, t, i => { for (int o = 0; o < m; o++) { double s = 0; for (int k = 0; k < K; k++) s += w[o * K + k] * x[i * K + k]; acc[i * m + o] = s; } });
                var (bw, bx, bb, br) = (Up(blob), Up(xb), Up(bias), Up(rope));
                for (uint epi = 0; epi <= 5; epi++)
                {
                    if (epi == 3 && m % 96 != 0) continue;
                    var want = new double[t * m]; var tanh = new double[t * m];
                    for (int i = 0; i < t; i++)
                        for (int o = 0; o < m; o++)
                        {
                            double a = acc[i * m + o], ab = a + bias[o];
                            want[i * m + o] = epi switch { 0 or 3 => ab, 1 => Gelu(ab), 2 => y0[i * m + o] + Rs * ab, 4 => Gelu(a), _ => a };   // EPI 2: the residual stream is stored scaled
                            tanh[i * m + o] = GeluTanh(epi == 1 ? ab : a);
                        }
                    if (epi == 3)
                        for (int i = 0; i < t; i++)
                            for (int o = 0; o < m; o += 2)
                            {
                                int d = o % 96, half = d / 48, j = d % 48 / 2;
                                double c = FromBits(rope[i * 96 + half * 48 + j], true), s = FromBits(rope[i * 96 + half * 48 + 24 + j], true);
                                double p = want[i * m + o], q = want[i * m + o + 1];
                                want[i * m + o] = p * c - q * s; want[i * m + o + 1] = p * s + q * c;
                            }
                    var by = Up(y0b);
                    Dispatch((coopmat ? "gvit_gemm_cm" : "gvit_gemm") + (f16 ? "_f16act" : ""), [epi, (uint)wt], [(uint)m, K, (uint)t, F(Rs)], (uint)((m + tile - 1) / tile), (uint)((t + tile - 1) / tile), 1, bw, bx, by, bb, br);
                    var got = Down(by, t * m, f16 || epi == 5);
                    if (epi == 1)
                    {
                        // the shipping bias storage is F16 (spec constant BF = 1): same values, same result
                        var by16 = Up(y0b);
                        Dispatch((coopmat ? "gvit_gemm_cm" : "gvit_gemm") + (f16 ? "_f16act" : ""), [epi, (uint)wt, 1u], [(uint)m, K, (uint)t, F(Rs)], (uint)((m + tile - 1) / tile), (uint)((t + tile - 1) / tile), 1, bw, bx, by16, biasH, br);
                        Assert.Equal(got, Down(by16, t * m, f16));
                    }
                    double tol = f16 || epi == 5 ? 2e-3 : 6e-3;
                    double e = Worst($"M {m} T {t} wt {wt} epi {epi}", want, got);
                    if (!(e < tol)) failures.Add($"M {m} T {t} wt {wt} epi {epi}: {e:E2} (limit {tol})");
                    if (epi is 1 or 4)
                    {
                        // The erf and tanh forms differ by at most ~5e-4, below one F16 step at |x| = 2, so a worst-case bound cannot tell them apart. Rounding is unbiased, the tanh form is
                        // not: over the inputs where the forms differ most, the mean signed error against erf stays near zero and against tanh does not.
                        // Pooled over every GELU case of the arm (a single case is too few samples in BF16).
                        for (int i = 0; i < want.Length; i++)
                            if (Math.Abs(tanh[i] - want[i]) > 1.5e-4) { biasErf += got[i] - want[i]; biasTanh += got[i] - tanh[i]; gelus++; }
                    }
                }
            }
        biasErf /= gelus; biasTanh /= gelus;
        _out.WriteLine($"GELU mean signed error over {gelus} inputs where erf and tanh differ: vs erf {biasErf:E2}, vs tanh {biasTanh:E2}");
        Assert.True(gelus > 10000 && Math.Abs(biasErf) * 4 < Math.Abs(biasTanh), $"the GELU is not the erf form: bias {biasErf:E2} against erf, {biasTanh:E2} against tanh");
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    // ───────────── LayerNorm, shuffle ─────────────

    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void LayerNorm_AndShuffle_MatchDoubleReference(bool f16)
    {
        const int gw = 36, gh = 34, rows = gw * gh;
        const float eps = 30f, OutScale = 0.5f;   // eps comparable to the variance (amplitude 64 after unscaling), so an unscaled eps would show
        var xb = RandomAct(rows * E, 4f, f16);                                        // stored: the residual stream times Rs
        var x = Widen(xb, f16).Select(v => v / Rs).ToArray();
        var g = Random(E, 0.5f, 1f).Select(v => (float)(Half)v).ToArray(); var b = Random(E, 0.3f).Select(v => (float)(Half)v).ToArray();   // F16-exact: both storages hold the same values
        var gh16 = g.Select(v => BitConverter.HalfToUInt16Bits((Half)v)).ToArray(); var bh16 = b.Select(v => BitConverter.HalfToUInt16Bits((Half)v)).ToArray();
        var perm = new int[rows]; var inv = new int[rows];
        var segs = new List<(int, int)>();
        DotLLM.Models.Vision.MuseGlimmerVisionEncoder.BuildWindows(gw, gh, perm, inv, segs);
        var plain = new double[rows * E]; var shuffled = new double[rows * E];
        for (int r = 0; r < rows; r++)
        {
            double mean = 0, var_ = 0;
            for (int c = 0; c < E; c++) mean += x[r * E + c] / E;
            for (int c = 0; c < E; c++) var_ += Math.Pow(x[r * E + c] - mean, 2) / E;
            int px = perm[r] % gw, py = perm[r] / gw, token = py / 2 * (gw / 2) + px / 2, part = py % 2 * 2 + px % 2;
            for (int c = 0; c < E; c++)
            {
                double y = (x[r * E + c] - mean) / Math.Sqrt(var_ + eps) * g[c] + b[c];
                plain[r * E + c] = y * OutScale;
                shuffled[token * 4 * E + c * 4 + part] = y;
            }
        }
        string name = "gvit_layernorm" + (f16 ? "_f16act" : "");
        var (bx, bp) = (Up(xb), Up(perm));
        foreach (uint gf in new uint[] { 0, 1 })                                     // gamma / beta stored F32 or F16
        {
            var (bg, bb) = gf == 0 ? (Up(g), Up(b)) : (Up(gh16), Up(bh16));
            foreach (uint mode in new uint[] { 0, 1 })
            {
                var by = Up(new ushort[rows * E]);
                Dispatch(name, [mode, gf], [rows, F(eps * Rs * Rs), gw, F(mode == 0 ? OutScale : 1f)], rows, 1, 1, bx, bg, bb, by, bp);
                Assert.True(Worst($"gamma/beta {(gf == 0 ? "F32" : "F16")} mode {mode}", mode == 0 ? plain : shuffled, Down(by, rows * E, f16)) < (f16 ? 1e-3 : 5e-3));
            }
        }
    }

    // ───────────── patch + position embedding, im2col ─────────────

    [SkippableTheory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void PatchEmbedding_MatchesDoubleReference(bool f16, bool zeroPadding)
    {
        const int gw = 36, gh = 34, n = gw * gh, P = 14, W = gw * P, K = 588;   // 36 wide: two windows across, so the permutation is not the identity
        var pix = RandomAct(W * gh * P * 3, 1f, f16: true);
        var w = RandomAct(E * K, 0.05f, f16: true); var pos = RandomAct(32 * 32 * E, 1f, f16: true);
        var perm = new int[n]; var inv = new int[n];
        DotLLM.Models.Vision.MuseGlimmerVisionEncoder.BuildWindows(gw, gh, perm, inv, []);
        double[] pd = Widen(pix, true), wd = Widen(w, true), td = Widen(pos, true);
        var rowsRef = new double[n * K]; var want = new double[n * E];
        (int I0, int I1, double W0, double W1) Taps(int p, int g)
        {
            double f = (p + 0.5) * 32 / g - 0.5; int a = (int)Math.Floor(f);
            double w1 = f - a, w0 = 1 - w1;
            if (zeroPadding) { if (a < 0) w0 = 0; if (a + 1 > 31) w1 = 0; }
            return (Math.Clamp(a, 0, 31), Math.Clamp(a + 1, 0, 31), w0, w1);
        }
        Parallel.For(0, n, t =>
        {
            int px = perm[t] % gw, py = perm[t] / gw, k = 0;
            for (int c = 0; c < 3; c++) for (int y = 0; y < P; y++) for (int xx = 0; xx < P; xx++) rowsRef[t * K + k++] = pd[((py * P + y) * W + px * P + xx) * 3 + c];
            var h = Taps(px, gw); var v = Taps(py, gh);
            for (int o = 0; o < E; o++)
            {
                double s = 0;
                for (int i = 0; i < K; i++) s += wd[o * K + i] * rowsRef[t * K + i];
                s += (td[(v.I0 * 32 + h.I0) * E + o] * h.W0 + td[(v.I0 * 32 + h.I1) * E + o] * h.W1) * v.W0 + (td[(v.I1 * 32 + h.I0) * E + o] * h.W0 + td[(v.I1 * 32 + h.I1) * E + o] * h.W1) * v.W1;
                want[t * E + o] = s;
            }
        });
        var (bpix, bperm) = (Up(pix), Up(perm));
        var by = Up(new ushort[n * E]);
        Dispatch("gvit_patch_embd" + (f16 ? "_f16act" : ""), [1], [gw, gh, W, n, zeroPadding ? 1u : 0u], E / 64, (n + 63) / 64, 1, bpix, Up(w), Up(pos), by, bperm);
        Assert.True(Worst("patch embedding", want, Down(by, n * E, f16)) < (f16 ? 1e-3 : 5e-3));
        var br = Up(new ushort[n * K]);
        Dispatch("gvit_im2col", [], [gw, W, n], 3, n, 1, bpix, br, bperm);
        Assert.Equal(rowsRef, Down(br, n * K, true));
    }

    // ───────────── RoPE, attention ─────────────

    [SkippableFact]
    public void Rope_MatchesDoubleReference()
    {
        const int n = 37;
        var yb = RandomAct(n * E, 3f, true); var want = Widen(yb, true);
        var perm = Enumerable.Range(0, n).ToArray();
        var table = VulkanMuseGlimmerVisionEncoder.BuildRopeTable(8, 5, perm);
        for (int t = 0; t < n; t++)
            for (int o = 0; o < E; o += 2)
            {
                int d = o % 96, j = d % 48 / 2;
                double angle = (d < 48 ? t % 8 + 1 : t / 8 + 1) * Math.Pow(10000, -2.0 * j / 48);   // first half: column; second half: row; both 1-indexed
                double a = want[t * E + o], b = want[t * E + o + 1];
                want[t * E + o] = a * Math.Cos(angle) - b * Math.Sin(angle);
                want[t * E + o + 1] = a * Math.Sin(angle) + b * Math.Cos(angle);
            }
        var by = Up(yb);
        Dispatch("gvit_rope_f16act", [0], [n], 3, n, 1, by, Up(table));
        Assert.True(Worst("rope", want, Down(by, n * E, true)) < 1.5e-3);
    }

    /// <summary>Two segments of one sequence, neither a multiple of the 64-key tile, the 16-key softmax chunk or the 64-query group, the second in two query chunks. Rows outside the segments must stay untouched.</summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void Attention_StaysInsideItsSegment_AndMatchesDoubleReference(bool f16)
    {
        const int n = 140;
        (int Start, int Len)[] segs = [(0, 53), (53, 70)];   // rows 123..139 belong to no segment
        ushort[] qb = RandomAct(n * E, 2f, f16), kb = RandomAct(n * E, 2f, f16), vb = RandomAct(n * E, 3f, f16), ob = RandomAct(n * E, 1f, f16);
        double[] q = Widen(qb, f16), k = Widen(kb, f16), v = Widen(vb, f16), want = Widen(ob, f16);
        foreach (var (start, len) in segs)
            Parallel.For(0, len * 16, i =>
            {
                int t = start + i / 16, h = i % 16;
                var s = new double[len]; double max = double.NegativeInfinity, sum = 0;
                for (int j = 0; j < len; j++)
                {
                    for (int d = 0; d < 96; d++) s[j] += q[t * E + h * 96 + d] * k[(start + j) * E + h * 96 + d];
                    max = Math.Max(max, s[j] /= Math.Sqrt(96));
                }
                for (int j = 0; j < len; j++) sum += s[j] = Math.Exp(s[j] - max);
                for (int d = 0; d < 96; d++)
                {
                    double a = 0;
                    for (int j = 0; j < len; j++) a += s[j] / sum * v[(start + j) * E + h * 96 + d];
                    want[t * E + h * 96 + d] = a;
                }
            });
        var (bq, bk, bv, bo) = (Up(qb), Up(kb), Up(vb), Up(ob));
        string name = "gvit_attn" + (f16 ? "_f16act" : "");
        Dispatch(name, [], [0, 53, 0], 1, 16, 1, bq, bk, bv, bo);
        Dispatch(name, [], [53, 70, 0], 1, 16, 1, bq, bk, bv, bo);    // queries 0..63
        Dispatch(name, [], [53, 70, 64], 1, 16, 1, bq, bk, bv, bo);   // queries 64..69 (a second submit's chunk, as a long segment is split)
        Assert.True(Worst("attention", want, Down(bo, n * E, f16)) < (f16 ? 1e-3 : 6e-3));
    }
}
