using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Op-level parity of the Inkling 2 CUDA kernels (<c>native/kernels/inkling2.cu</c> and the F16-activation entry points of <c>lora_delta_f16.cu</c>, #2165)
/// against managed double-precision references computed from the F16-rounded inputs the kernels actually read, so only the single output rounding and the
/// accumulation order differ. Every test also builds a plausible WRONG reference from the same data and asserts that the kernel output differs from it by more than
/// 3x the tolerance somewhere (CLAUDE.md "Prove the Test Can Fail"), so the tolerance cannot make a test vacuous.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaInkling2KernelTests
{
    // ───────────── tolerances: error <= Abs + Rel * |expected| ─────────────
    // PROVISIONAL until measured on the RTX 3060 runner (single op, one rounding to F16 on the store; F16 half-ulp is 4.9e-4 relative, a boundary flip is one ulp = 9.8e-4).
    private const double Abs16 = 2e-3, Rel16 = 2e-3;
    // PROVISIONAL until measured on the RTX 3060 runner (F32 output, accumulation order only).
    private const double Abs32 = 2e-4, Rel32 = 1e-4;
    // PROVISIONAL until measured on the RTX 3060 runner (LoRA: two chained stages, BF16 tmp boundary flips).
    private const double AbsLora = 3e-3, RelLora = 3e-3;
    // PROVISIONAL until measured on the RTX 3060 runner (data engineered so that the only error is the final F16 rounding).
    private const double AbsTight = 1e-6, RelTight = 1e-3;
    // PROVISIONAL until measured on the RTX 3060 runner (F32 tanhf).
    private const double AbsSoftcap = 2e-5, RelSoftcap = 2e-5;
    /// <summary>A wrong variant must be at least this many tolerances away from the kernel somewhere.</summary>
    private const double ControlFactor = 3.0;

    private readonly ITestOutputHelper _out;

    public CudaInkling2KernelTests(ITestOutputHelper output) => _out = output;

    // ═════════════════════════════════ environment + device helpers ═════════════════════════════════

    private sealed class Env : IDisposable
    {
        private readonly CudaContext _ctx;
        private readonly CudaStream _stream;
        private readonly List<nint> _mem = new();

        public CudaInkling2Kernels K { get; }
        public nint S => _stream.Handle;

        private Env(CudaContext ctx, CudaStream stream, CudaInkling2Kernels k) { _ctx = ctx; _stream = stream; K = k; }

        public static Env Open(bool lora = false)
        {
            Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
            string dir = ResolvePtxDir();
            Skip.IfNot(File.Exists(Path.Combine(dir, "inkling2.ptx")), $"inkling2.ptx not found in {dir}");
            if (lora) Skip.IfNot(File.Exists(Path.Combine(dir, "lora_delta_f16.ptx")), $"lora_delta_f16.ptx not found in {dir}");
            var ctx = CudaContext.Create(0);
            CudaStream? stream = null;
            CudaInkling2Kernels? k = null;
            try
            {
                stream = CudaStream.Create();
                k = new CudaInkling2Kernels(dir);
            }
            catch
            {
                k?.Dispose(); stream?.Dispose(); ctx.Dispose();
                throw;
            }
            if (lora && !k.HasLora)
            {
                k.Dispose(); stream.Dispose(); ctx.Dispose();
                Skip.If(true, "lora_delta_f16.ptx lacks the F16-activation entry points (stale PTX directory)");
            }
            return new Env(ctx, stream, k);
        }

        public nint Alloc(long bytes)
        {
            CudaDriverApi.cuMemAlloc_v2(out nint d, (nuint)Math.Max(bytes, 16)).ThrowOnError();
            _mem.Add(d);
            return d;
        }

        public nint Up<T>(T[] a) where T : unmanaged
        {
            nint d = Alloc((long)a.Length * sizeof(T));
            fixed (T* p = a)
                CudaDriverApi.cuMemcpyHtoD_v2(d, (nint)p, (nuint)((long)a.Length * sizeof(T))).ThrowOnError();
            return d;
        }

        public T[] Down<T>(nint d, int n) where T : unmanaged
        {
            var r = new T[n];
            fixed (T* p = r)
                CudaDriverApi.cuMemcpyDtoH_v2((nint)p, d, (nuint)((long)n * sizeof(T))).ThrowOnError();
            return r;
        }

        /// <summary>Uploads <paramref name="v"/> as F16 (round to nearest even).</summary>
        public nint UpH(float[] v) => Up(HalfBits(v));

        public float[] DownH(nint d, int n)
        {
            ushort[] b = Down<ushort>(d, n);
            var r = new float[n];
            for (int i = 0; i < n; i++) r[i] = (float)BitConverter.UInt16BitsToHalf(b[i]);
            return r;
        }

        public void Fill(nint d, byte value, long bytes) => CudaDriverApi.cuMemsetD8_v2(d, value, (nuint)bytes).ThrowOnError();

        public void Sync() => _stream.Synchronize();

        public void Dispose()
        {
            foreach (nint d in _mem) CudaDriverApi.cuMemFree_v2(d);
            _mem.Clear();
            K.Dispose();
            _stream.Dispose();
            _ctx.Dispose();
        }
    }

    private static string ResolvePtxDir()
    {
        string? envDir = Environment.GetEnvironmentVariable("DOTLLM_PTX_DIR");
        if (envDir is not null && Directory.Exists(envDir))
            return envDir;
        string dir = Path.GetDirectoryName(typeof(CudaInkling2KernelTests).Assembly.Location)!;
        while (dir.Length > 3 && !File.Exists(Path.Combine(dir, "dotLLM.slnx")))
            dir = Path.GetDirectoryName(dir)!;
        return Path.Combine(dir, "native", "ptx");
    }

    // ═════════════════════════════════ numeric helpers ═════════════════════════════════

    private static float[] Gauss(Random r, int n, double sigma)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++)
        {
            double u1 = 1.0 - r.NextDouble(), u2 = r.NextDouble();
            a[i] = (float)(sigma * Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
        }
        return a;
    }

    private static float[] Uniform(Random r, int n, double lo, double hi)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)(lo + (hi - lo) * r.NextDouble());
        return a;
    }

    private static float[] RoundH(float[] v)
    {
        var r = new float[v.Length];
        for (int i = 0; i < v.Length; i++) r[i] = (float)(Half)v[i];
        return r;
    }

    private static ushort[] HalfBits(float[] v)
    {
        var b = new ushort[v.Length];
        for (int i = 0; i < v.Length; i++) b[i] = BitConverter.HalfToUInt16Bits((Half)v[i]);
        return b;
    }

    private static float Bf16(float v) => BitConverter.Int32BitsToSingle(Inkling2ConvState.ToBf16(v) << 16);

    private static double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));

    private static double Situ(double g, double u, double beta, double lb)
    {
        double a = Math.Tanh(g / beta) * beta;
        a *= Sigmoid(g);
        if (lb > 0) u = Math.Tanh(u / lb) * lb;
        return a * u;
    }

    private static float[] DequantBytes(byte[] b, long count, QuantizationType qt)
    {
        var y = new float[count];
        fixed (byte* p = b)
            Dequantize.ToFloat32((nint)p, count, qt, y);
        return y;
    }

    /// <summary>Random NVFP4 blocks (36 bytes per 64 elements): UE4M3 scale bytes in 0x0C..0x15 with the odd edge byte (0, 0x7F, subnormals), random nibbles.</summary>
    private static byte[] RandomNvfp4(Random rng, int blocks)
    {
        byte[] w = new byte[blocks * 36];
        rng.NextBytes(w);
        byte[] edge = [0x00, 0x7F, 0x01, 0x04];
        for (int b = 0; b < blocks; b++)
            for (int s = 0; s < 4; s++)
                w[b * 36 + s] = rng.Next(16) == 0 ? edge[rng.Next(edge.Length)] : (byte)rng.Next(0x0C, 0x16);
        return w;
    }

    /// <summary>Weights of <paramref name="rows"/> x <paramref name="k"/> in the given storage plus their managed dequantisation.</summary>
    private static (byte[] Bytes, float[] Deq) BuildWeights(Random rng, I2Wt wt, int rows, int k, double sigma)
    {
        long n = (long)rows * k;
        switch (wt)
        {
            case I2Wt.Q8_0:
            {
                float[] f = Gauss(rng, (int)n, sigma);
                byte[] q = Quantize.FromFloat32(f, n, QuantizationType.Q8_0);
                return (q, DequantBytes(q, n, QuantizationType.Q8_0));
            }
            case I2Wt.Bf16:
            {
                float[] f = Gauss(rng, (int)n, sigma);
                var bits = new ushort[n];
                var deq = new float[n];
                for (int i = 0; i < n; i++) { bits[i] = Inkling2ConvState.ToBf16(f[i]); deq[i] = BitConverter.Int32BitsToSingle(bits[i] << 16); }
                byte[] bytes = new byte[n * 2];
                Buffer.BlockCopy(bits, 0, bytes, 0, bytes.Length);
                return (bytes, deq);
            }
            default:
            {
                byte[] q = RandomNvfp4(rng, (int)(n / 64));
                return (q, DequantBytes(q, n, QuantizationType.NVFP4));
            }
        }
    }

    private static double[] Dense(float[] w, float[] x, int m, int k, int t)
    {
        var y = new double[t * m];
        for (int ti = 0; ti < t; ti++)
            for (int mi = 0; mi < m; mi++)
            {
                double a = 0;
                for (int ki = 0; ki < k; ki++) a += (double)w[mi * k + ki] * x[ti * k + ki];
                y[ti * m + mi] = a;
            }
        return y;
    }

    private static double MaxRatio(float[] got, double[] want, double abs, double rel, out double maxAbsErr)
    {
        Assert.Equal(want.Length, got.Length);
        double maxRatio = 0; maxAbsErr = 0;
        for (int i = 0; i < got.Length; i++)
        {
            double e = Math.Abs((double)got[i] - want[i]);
            double ratio = e / (abs + rel * Math.Abs(want[i]));
            if (double.IsNaN(ratio) || double.IsNaN(e)) { maxAbsErr = double.PositiveInfinity; return double.PositiveInfinity; }
            if (e > maxAbsErr) maxAbsErr = e;
            if (ratio > maxRatio) maxRatio = ratio;
        }
        return maxRatio;
    }

    /// <summary>Asserts the kernel output matches the reference within tolerance; prints the max observed error so the provisional tolerances can be calibrated.</summary>
    private void Check(string name, float[] got, double[] want, double abs, double rel)
    {
        double ratio = MaxRatio(got, want, abs, rel, out double maxAbs);
        _out.WriteLine($"{name}: max abs err {maxAbs:E3}, max err/tol {ratio:F3} (abs {abs:E1} rel {rel:E1})");
        Assert.True(ratio <= 1.0, $"{name}: kernel deviates from the reference: max abs err {maxAbs:E3}, max err/tol {ratio:F3}");
    }

    /// <summary>Negative control: the kernel output must be MORE than <see cref="ControlFactor"/> tolerances away from the plausible wrong reference somewhere.</summary>
    private void Differs(string name, float[] got, double[] wrong, double abs, double rel)
    {
        double ratio = MaxRatio(got, wrong, abs, rel, out double maxAbs);
        _out.WriteLine($"  control [{name}]: max abs diff {maxAbs:E3}, max diff/tol {ratio:F2} (need > {ControlFactor})");
        Assert.True(ratio > ControlFactor, $"negative control '{name}' is vacuous: the wrong reference is within {ratio:F2} tolerances of the kernel output (need > {ControlFactor})");
    }

    private static double[] ToD(float[] a) { var d = new double[a.Length]; for (int i = 0; i < a.Length; i++) d[i] = a[i]; return d; }

    // ═════════════════════════════════ i2_embed ═════════════════════════════════

    [SkippableTheory]
    [InlineData(96)]
    [InlineData(288)]
    public void Embed_MatchesQ8RowDequantRmsNorm(int h)
    {
        using var env = Env.Open();
        const int vocab = 20;
        var rng = new Random(11 + h);
        var (table, deq) = BuildWeights(rng, I2Wt.Q8_0, vocab, h, 1.0);
        float[] gamma = Gauss(rng, h, 0.3); for (int i = 0; i < h; i++) gamma[i] += 1f;
        int[] ids = [3, 7, 3, -1, 25, 19];   // -1 clamps to 0, 25 to vocab-1
        int T = ids.Length;
        const float eps = 1e-6f;

        nint dEmb = env.Up(table), dIds = env.Up(ids), dG = env.Up(gamma), dY = env.Alloc((long)T * h * 2);
        env.Fill(dY, 0xFF, (long)T * h * 2);
        env.K.Embed(dEmb, dIds, dG, dY, h, vocab, eps, T, env.S);
        env.Sync();
        float[] got = env.DownH(dY, T * h);

        double[] Ref(bool useGamma, bool norm)
        {
            var y = new double[T * h];
            for (int t = 0; t < T; t++)
            {
                int id = Math.Clamp(ids[t], 0, vocab - 1);
                double ss = 0;
                for (int k = 0; k < h; k++) ss += (double)deq[id * h + k] * deq[id * h + k];
                double inv = norm ? 1.0 / Math.Sqrt(ss / h + eps) : 1.0;
                for (int k = 0; k < h; k++) y[t * h + k] = deq[id * h + k] * inv * (useGamma ? gamma[k] : 1.0);
            }
            return y;
        }

        Check($"embed H={h}", got, Ref(true, true), Abs16, Rel16);
        Differs("gamma ignored", got, Ref(false, true), Abs16, Rel16);
        Differs("no rms normalisation", got, Ref(true, false), Abs16, Rel16);
    }

    // ═════════════════════════════════ i2_rmsnorm ═════════════════════════════════

    [SkippableTheory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(false, true)]
    public void RmsNorm_MatchesReference(bool withGamma, bool inPlace)
    {
        using var env = Env.Open();
        const int H = 300, rows = 5;
        const float eps = 1e-6f;
        var rng = new Random(21 + (withGamma ? 1 : 0) + (inPlace ? 2 : 0));
        float[] x = RoundH(Gauss(rng, rows * H, 2.0));
        float[] gamma = Uniform(rng, H, 0.5, 1.5);
        nint dX = env.UpH(x), dG = withGamma ? env.Up(gamma) : 0;
        nint dY = inPlace ? dX : env.Alloc(rows * H * 2L);
        env.K.RmsNorm(dX, dG, dY, H, eps, rows, env.S);
        env.Sync();
        float[] got = env.DownH(dY, rows * H);

        double[] Ref(bool useGamma, bool meanOfSquares)
        {
            var y = new double[rows * H];
            for (int r = 0; r < rows; r++)
            {
                double ss = 0;
                for (int k = 0; k < H; k++) ss += (double)x[r * H + k] * x[r * H + k];
                double inv = 1.0 / Math.Sqrt((meanOfSquares ? ss / H : ss) + eps);
                for (int k = 0; k < H; k++) y[r * H + k] = x[r * H + k] * inv * (useGamma ? gamma[k] : 1.0);
            }
            return y;
        }

        Check($"rmsnorm gamma={withGamma} inPlace={inPlace}", got, Ref(withGamma, true), Abs16, Rel16);
        Differs("sum of squares instead of mean", got, Ref(withGamma, false), Abs16, Rel16);
        if (withGamma) Differs("gamma ignored", got, Ref(false, true), Abs16, Rel16);
    }

    // ═════════════════════════════════ i2_gemm ═════════════════════════════════

    // (weight type 0 = Q8_0, 1 = BF16, 2 = NVFP4; M; K; T; F32 output). T = 8 + tail goes through the 1-column kernel; M not a multiple of 8.
    [SkippableTheory]
    [InlineData(0, 13, 32, 1, false)]
    [InlineData(0, 21, 96, 11, false)]
    [InlineData(0, 8, 288, 8, true)]
    [InlineData(0, 37, 64, 19, true)]
    [InlineData(1, 13, 8, 3, false)]
    [InlineData(1, 21, 72, 11, true)]
    [InlineData(1, 9, 520, 8, false)]
    [InlineData(1, 30, 256, 17, false)]
    [InlineData(2, 13, 64, 1, false)]
    [InlineData(2, 21, 192, 11, false)]
    [InlineData(2, 8, 320, 8, true)]
    [InlineData(2, 35, 128, 19, true)]
    public void Gemm_MatchesDoubleReference(int wtI, int m, int k, int t, bool f32Out)
    {
        using var env = Env.Open();
        var wt = (I2Wt)wtI;
        var rng = new Random(3000 + wtI * 101 + m * 7 + k + t);
        var (bytes, deq) = BuildWeights(rng, wt, m, k, 0.2);
        float[] x = RoundH(Gauss(rng, t * k, 1.0));
        long yBytes = (long)t * m * (f32Out ? 4 : 2);
        nint dW = env.Up(bytes), dX = env.UpH(x), dY = env.Alloc(yBytes);
        env.Fill(dY, 0xFF, yBytes);   // NaN: every element must be written
        env.K.Gemm(wt, dW, dX, dY, m, k, t, f32Out, env.S);
        env.Sync();
        float[] got = f32Out ? env.Down<float>(dY, t * m) : env.DownH(dY, t * m);
        double[] want = Dense(deq, x, m, k, t);

        double abs = f32Out ? Abs32 : Abs16, rel = f32Out ? Rel32 : Rel16;
        Check($"gemm {wt} M={m} K={k} T={t} f32={f32Out}", got, want, abs, rel);

        var shifted = new double[want.Length];   // off-by-one weight row
        for (int ti = 0; ti < t; ti++)
            for (int mi = 0; mi < m; mi++) shifted[ti * m + mi] = want[ti * m + (mi + 1) % m];
        Differs("weight row off by one", got, shifted, abs, rel);
        var transposed = new double[want.Length];   // [m][t] layout instead of [t][m]
        for (int ti = 0; ti < t; ti++)
            for (int mi = 0; mi < m; mi++) transposed[ti * m + mi] = want[(mi % t) * m + (ti % m)];
        Differs("wrong token/row layout", got, transposed, abs, rel);
    }

    // ═════════════════════════════════ i2_mix ═════════════════════════════════

    [SkippableTheory]
    [InlineData(1, 2, false)]
    [InlineData(3, 3, true)]
    [InlineData(4, 5, false)]
    [InlineData(4, 7, true)]
    public void Mix_MatchesDepthMixReference(int nq, int nb, bool queryBf16)
    {
        using var env = Env.Open();
        const int H = 200, T = 3, stackSlots = 8;
        const float eps = 1e-6f;
        var rng = new Random(4000 + nq * 10 + nb);
        float[] blocks = RoundH(Gauss(rng, stackSlots * T * H, 1.0));
        float[] cur = RoundH(Gauss(rng, T * H, 4.0));
        float[] query = Gauss(rng, nq * H, 1.0);
        if (queryBf16) for (int i = 0; i < query.Length; i++) query[i] = Bf16(query[i]);
        int[] slots = Enumerable.Range(0, stackSlots).OrderBy(_ => rng.Next()).Take(nb).ToArray();

        nint dB = env.UpH(blocks), dC = env.UpH(cur);
        nint dQ = queryBf16 ? env.Up(query.Select(Inkling2ConvState.ToBf16).ToArray()) : env.Up(query);
        nint dO = env.Alloc((long)nq * T * H * 2);
        env.Fill(dO, 0xFF, (long)nq * T * H * 2);
        env.K.Mix(dB, dC, dQ, dO, H, T, nq, slots, (long)T * H, eps, queryBf16, env.S);
        env.Sync();
        float[] got = env.DownH(dO, nq * T * H);

        double[] Ref(bool normCur, bool scaled)
        {
            var o = new double[nq * T * H];
            for (int t = 0; t < T; t++)
            {
                double ss = 0;
                for (int k = 0; k < H; k++) ss += (double)cur[t * H + k] * cur[t * H + k];
                double inv = normCur ? 1.0 / Math.Sqrt(ss / H + eps) : 1.0;
                var states = new double[nb + 1][];
                for (int i = 0; i < nb; i++)
                {
                    states[i] = new double[H];
                    for (int k = 0; k < H; k++) states[i][k] = blocks[(slots[i] * T + t) * H + k];
                }
                states[nb] = new double[H];
                for (int k = 0; k < H; k++) states[nb][k] = cur[t * H + k] * inv;
                for (int q = 0; q < nq; q++)
                {
                    var l = new double[nb + 1];
                    for (int i = 0; i <= nb; i++)
                    {
                        double d = 0;
                        for (int k = 0; k < H; k++) d += states[i][k] * query[q * H + k];
                        l[i] = scaled ? d / Math.Sqrt(H) : d;
                    }
                    double mx = l.Max(), sum = 0;
                    for (int i = 0; i <= nb; i++) { l[i] = Math.Exp(l[i] - mx); sum += l[i]; }
                    for (int k = 0; k < H; k++)
                    {
                        double a = 0;
                        for (int i = 0; i <= nb; i++) a += l[i] / sum * states[i][k];
                        o[((long)q * T + t) * H + k] = a;
                    }
                }
            }
            return o;
        }

        Check($"mix nq={nq} nb={nb} bf16Query={queryBf16}", got, Ref(true, true), Abs16, Rel16);
        Differs("current state not rms-normalised", got, Ref(false, true), Abs16, Rel16);
        Differs("no 1/sqrt(H) score scale", got, Ref(true, false), Abs16, Rel16);
    }

    // ═════════════════════════════════ i2_ctrl_in / i2_ctrl_out ═════════════════════════════════

    [SkippableFact]
    public void CtrlIn_MatchesRmsNormConcat()
    {
        using var env = Env.Open();
        const int H = 300, T = 3;
        const float eps = 1e-6f;
        var rng = new Random(51);
        float[] cur = RoundH(Gauss(rng, T * H, 3.0)), msg = RoundH(Gauss(rng, T * H, 0.5));
        nint dC = env.UpH(cur), dM = env.UpH(msg), dO = env.Alloc((long)T * 2 * H * 2);
        env.Fill(dO, 0xFF, (long)T * 2 * H * 2);
        env.K.CtrlIn(dC, dM, dO, H, eps, T, env.S);
        env.Sync();
        float[] got = env.DownH(dO, T * 2 * H);

        double[] Ref(bool swapHalves)
        {
            var o = new double[T * 2 * H];
            var a = new float[H]; var b = new float[H];
            for (int t = 0; t < T; t++)
            {
                Inkling2Ops.RmsNorm(cur.AsSpan(t * H, H), default, eps, a);
                Inkling2Ops.RmsNorm(msg.AsSpan(t * H, H), default, eps, b);
                for (int k = 0; k < H; k++)
                {
                    o[t * 2 * H + k] = swapHalves ? b[k] : a[k];
                    o[t * 2 * H + H + k] = swapHalves ? a[k] : b[k];
                }
            }
            return o;
        }

        Check("ctrl_in", got, Ref(false), Abs16, Rel16);
        Differs("halves swapped", got, Ref(true), Abs16, Rel16);
    }

    [SkippableFact]
    public void CtrlOut_MatchesControlCombineAndGainedRmsNorm()
    {
        using var env = Env.Open();
        const int H = 300, T = 3;
        const float eps = 1e-6f;
        var rng = new Random(52);
        float[] cur = RoundH(Gauss(rng, T * H, 1.5)), msg = RoundH(Gauss(rng, T * H, 1.0));
        float[] gain = RoundH(Gauss(rng, T * H, 1.5)), forget = RoundH(Gauss(rng, T * H, 1.5));
        float[] gamma = Uniform(rng, H, 0.5, 1.5);
        nint dC = env.UpH(cur), dM = env.UpH(msg), dGp = env.UpH(gain), dFp = env.UpH(forget), dG = env.Up(gamma), dY = env.Alloc((long)T * H * 2);
        env.Fill(dY, 0xFF, (long)T * H * 2);
        env.K.CtrlOut(dC, dM, dGp, dFp, dG, dY, H, eps, T, env.S);
        env.Sync();
        float[] got = env.DownH(dY, T * H);

        double[] Ref(bool swapGainForget, bool noTanh)
        {
            var y = new double[T * H];
            var o = new float[H]; var n = new float[H];
            for (int t = 0; t < T; t++)
            {
                var c = cur.AsSpan(t * H, H); var m = msg.AsSpan(t * H, H);
                var g = swapGainForget ? forget.AsSpan(t * H, H) : gain.AsSpan(t * H, H);
                var f = swapGainForget ? gain.AsSpan(t * H, H) : forget.AsSpan(t * H, H);
                if (noTanh)
                    for (int k = 0; k < H; k++) o[k] = (c[k] - f[k] * c[k]) + g[k] * m[k];
                else
                    Inkling2Ops.ControlCombine(c, m, g, f, o);
                Inkling2Ops.RmsNorm(o, gamma, eps, n);
                for (int k = 0; k < H; k++) y[t * H + k] = n[k];
            }
            return y;
        }

        Check("ctrl_out", got, Ref(false, false), Abs16, Rel16);
        Differs("gain/forget swapped", got, Ref(true, false), Abs16, Rel16);
        Differs("no tanh on the gates", got, Ref(false, true), Abs16, Rel16);
    }

    // ═════════════════════════════════ i2_conv ═════════════════════════════════

    private static float StateRound(float v, bool f16) => f16 ? (float)(Half)v : Bf16(v);
    private static ushort StateBits(float v, bool f16) => f16 ? BitConverter.HalfToUInt16Bits((Half)v) : Inkling2ConvState.ToBf16(v);

    /// <summary>Double-precision <c>Inkling2ConvState.Run</c> over consecutive chunks; <paramref name="state"/> ([channel][3], format-exact values) is updated in place.</summary>
    private static double[] ConvRef(float[] x, float[] w, float[]? dyn, float[]? add, float[] state, int c, int heads, bool f16, bool roundHistory, int[] chunks,
                                    bool reverseTaps = false, bool reverseDyn = false)
    {
        int total = chunks.Sum();
        var y = new double[total * c];
        int perHead = dyn is not null ? c / heads : 1;
        double scale = 1.0 / Math.Sqrt((dyn is not null ? 2 : 1) * 4 + 1);
        for (int ch = 0; ch < c; ch++)
        {
            int off = 0;
            double s0 = state[ch * 3], s1 = state[ch * 3 + 1], s2 = state[ch * 3 + 2];
            foreach (int len in chunks)
            {
                for (int t = off; t < off + len; t++)
                {
                    double xv = x[t * c + ch];
                    double[] win = [s0, s1, s2, xv];
                    double acc = 0;
                    for (int i = 0; i < 4; i++) acc += win[i] * w[ch * 4 + (reverseTaps ? 3 - i : i)];
                    if (dyn is not null)
                        for (int lag = 0; lag < 4; lag++)
                            acc += win[3 - lag] * dyn[t * heads * 4 + (ch / perHead) * 4 + (reverseDyn ? 3 - lag : lag)];
                    double r = (xv + acc) * scale;
                    if (add is not null) r += add[t * c + ch];
                    y[t * c + ch] = r;
                    s0 = s1; s1 = s2; s2 = roundHistory ? StateRound((float)xv, f16) : xv;
                }
                // the state is written back (and so rounded to its format) at the end of every call
                s0 = StateRound((float)s0, f16); s1 = StateRound((float)s1, f16); s2 = StateRound((float)s2, f16);
                off += len;
            }
            state[ch * 3] = (float)s0; state[ch * 3 + 1] = (float)s1; state[ch * 3 + 2] = (float)s2;
        }
        return y;
    }

    /// <summary>Runs the conv kernel over consecutive chunks; returns the F16 output bits and the final state words.</summary>
    private static (ushort[] Y, ushort[] State) RunConv(Env env, float[] x, float[] w, float[]? dyn, float[]? add, ushort[] state0, int c, int heads, bool f16, bool round, int[] chunks)
    {
        int total = chunks.Sum();
        nint dX = env.UpH(x), dW = env.Up(w), dDyn = dyn is null ? 0 : env.UpH(dyn), dAdd = add is null ? 0 : env.UpH(add);
        nint dSt = env.Up(state0), dY = env.Alloc((long)total * c * 2);
        env.Fill(dY, 0xFF, (long)total * c * 2);
        int off = 0;
        foreach (int len in chunks)
        {
            env.K.Conv(dX + (nint)((long)off * c * 2), dW, dyn is null ? 0 : dDyn + (nint)((long)off * heads * 4 * 2), dSt, add is null ? 0 : dAdd + (nint)((long)off * c * 2),
                       dY + (nint)((long)off * c * 2), c, len, heads, f16, round, env.S);
            off += len;
        }
        env.Sync();
        return (env.Down<ushort>(dY, total * c), env.Down<ushort>(dSt, c * 3));
    }

    private static float[] HalfBitsToFloat(ushort[] b) { var r = new float[b.Length]; for (int i = 0; i < b.Length; i++) r[i] = (float)BitConverter.UInt16BitsToHalf(b[i]); return r; }

    // (state F16, round history, dyn taps, residual add)
    [SkippableTheory]
    [InlineData(false, true, false, false)]
    [InlineData(false, true, true, true)]
    [InlineData(true, true, true, false)]
    [InlineData(false, false, true, false)]
    [InlineData(true, false, false, true)]
    [InlineData(false, true, false, true)]
    public void Conv_MatchesReference_StateCarriedAcrossCalls(bool stateF16, bool roundHistory, bool useDyn, bool useAdd)
    {
        using var env = Env.Open();
        const int C = 96, heads = 8;
        int[] chunks = [5, 3];
        int total = chunks.Sum();
        var rng = new Random(6000 + (stateF16 ? 1 : 0) + (roundHistory ? 2 : 0) + (useDyn ? 4 : 0) + (useAdd ? 8 : 0));
        float[] x = RoundH(Gauss(rng, total * C, 1.0));
        float[] w = Gauss(rng, C * 4, 0.7);
        float[]? dyn = useDyn ? RoundH(Gauss(rng, total * heads * 4, 0.5)) : null;
        float[]? add = useAdd ? RoundH(Gauss(rng, total * C, 1.0)) : null;
        float[] st = Gauss(rng, C * 3, 1.0);
        for (int i = 0; i < st.Length; i++) st[i] = StateRound(st[i], stateF16);
        ushort[] st0 = st.Select(v => StateBits(v, stateF16)).ToArray();

        var (yBits, stBits) = RunConv(env, x, w, dyn, add, st0, C, heads, stateF16, roundHistory, chunks);
        float[] got = HalfBitsToFloat(yBits);

        float[] refState = (float[])st.Clone();
        double[] want = ConvRef(x, w, dyn, add, refState, C, heads, stateF16, roundHistory, chunks);
        Check($"conv f16State={stateF16} round={roundHistory} dyn={useDyn} add={useAdd}", got, want, Abs16, Rel16);
        ushort[] wantState = refState.Select(v => StateBits(v, stateF16)).ToArray();
        Assert.Equal(wantState, stBits);   // the carried state words are exact: format-rounded inputs

        Differs("reversed static taps", got, ConvRef(x, w, dyn, add, (float[])st.Clone(), C, heads, stateF16, roundHistory, chunks, reverseTaps: true), Abs16, Rel16);
        if (useDyn)
            Differs("reversed dyn lags", got, ConvRef(x, w, dyn, add, (float[])st.Clone(), C, heads, stateF16, roundHistory, chunks, reverseDyn: true), Abs16, Rel16);
    }

    /// <summary>
    /// Data that makes the in-batch history rounding observable: taps [a, -a, a, -a], every channel's input constant over time at a value whose BF16 rounding error is large, state
    /// already at the rounded value. With the history read through the state format the output is (v + a (r - v)) / sqrt(5); unrounded it is v / sqrt(5).
    /// </summary>
    private static (float[] X, float[] W, float[] State, int C, int T) CancelData(Random rng)
    {
        const int C = 64, T = 6;
        const float a = 128f;
        var v = new float[C]; var r = new float[C];
        for (int c = 0; c < C; c++)
        {
            v[c] = 1f + (8 * rng.Next(0, 128) + 3 + rng.Next(0, 3)) / 1024f;   // F16-exact, low BF16 bits 3..5 -> rounding error 3..5/1024
            r[c] = Bf16(v[c]);
        }
        var x = new float[T * C]; var w = new float[C * 4]; var st = new float[C * 3];
        for (int c = 0; c < C; c++)
        {
            for (int t = 0; t < T; t++) x[t * C + c] = v[c];
            w[c * 4] = a; w[c * 4 + 1] = -a; w[c * 4 + 2] = a; w[c * 4 + 3] = -a;
            st[c * 3] = st[c * 3 + 1] = st[c * 3 + 2] = r[c];
        }
        return (x, w, st, C, T);
    }

    [SkippableFact]
    public void Conv_RoundHistory_RoundsInBatchHistoryThroughBf16State()
    {
        using var env = Env.Open();
        var (x, w, st, C, T) = CancelData(new Random(61));
        ushort[] st0 = st.Select(v => StateBits(v, false)).ToArray();
        int[] chunks = [T];

        var (yRound, _) = RunConv(env, x, w, null, null, st0, C, 8, false, true, chunks);
        var (yRaw, _) = RunConv(env, x, w, null, null, st0, C, 8, false, false, chunks);
        float[] gotRound = HalfBitsToFloat(yRound), gotRaw = HalfBitsToFloat(yRaw);

        double[] wantRound = ConvRef(x, w, null, null, (float[])st.Clone(), C, 8, false, true, chunks);
        double[] wantRaw = ConvRef(x, w, null, null, (float[])st.Clone(), C, 8, false, false, chunks);
        Check("conv roundHistory=true", gotRound, wantRound, Abs16, Rel16);
        Check("conv roundHistory=false", gotRaw, wantRaw, Abs16, Rel16);
        Differs("roundHistory=true vs unrounded history", gotRound, wantRaw, Abs16, Rel16);
        Differs("roundHistory=false vs rounded history", gotRaw, wantRound, Abs16, Rel16);
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Conv_SixTokenCallEqualsSixSingleTokenCalls_BitForBit(bool stateF16)
    {
        using var env = Env.Open();
        const int C = 96, heads = 8, T = 6;
        var rng = new Random(62 + (stateF16 ? 1 : 0));
        float[] x = RoundH(Gauss(rng, T * C, 4.0));
        float[] w = Gauss(rng, C * 4, 0.7);
        float[] dyn = RoundH(Gauss(rng, T * heads * 4, 0.5));
        float[] add = RoundH(Gauss(rng, T * C, 1.0));
        ushort[] st0 = Gauss(rng, C * 3, 3.0).Select(v => StateBits(v, stateF16)).ToArray();

        var (yBatch, stBatch) = RunConv(env, x, w, dyn, add, st0, C, heads, stateF16, true, [T]);
        var (ySeq, stSeq) = RunConv(env, x, w, dyn, add, st0, C, heads, stateF16, true, [1, 1, 1, 1, 1, 1]);
        Assert.Equal(ySeq, yBatch);
        Assert.Equal(stSeq, stBatch);

        if (!stateF16)
        {
            // control on the cancel data: without the history rounding a 6-token call is NOT the six single-token calls
            var (cx, cw, cst, cC, cT) = CancelData(new Random(63));
            ushort[] cst0 = cst.Select(v => StateBits(v, false)).ToArray();
            var (rawBatch, _) = RunConv(env, cx, cw, null, null, cst0, cC, 8, false, false, [cT]);
            var (rawSeq, _) = RunConv(env, cx, cw, null, null, cst0, cC, 8, false, false, Enumerable.Repeat(1, cT).ToArray());
            var (rndBatch, _) = RunConv(env, cx, cw, null, null, cst0, cC, 8, false, true, [cT]);
            Assert.NotEqual(rawSeq, rawBatch);   // the bit comparison above can fail
            Assert.Equal(rawSeq, rndBatch);      // rounding the history is exactly what makes the batch equal the sequence
        }
    }

    // ═════════════════════════════════ i2_qkprep ═════════════════════════════════

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void QkPrep_MatchesReference_AndStoresKvIntoRingOrLinearCache(bool isGlobal)
    {
        using var env = Env.Open();
        const int nh = 6, nkv = 2, relLen = 16, T = 5, HD = 128;
        const float qkClip = 3.0f, relClip = 1.5f, eps = 1e-6f, logAlpha = 0.4f;
        const int logFloor = 4;
        int ringCap = isGlobal ? 0 : 8;
        int pos0 = isGlobal ? 9 : 5;   // local: positions 5..9 -> slots 5,6,7,0,1 (wraps)
        int slotsN = isGlobal ? pos0 + T : ringCap;
        var rng = new Random(70 + (isGlobal ? 1 : 0));

        float[] q = new float[T * nh * HD], rel = new float[T * nh * relLen], kin = new float[T * nkv * HD], vin = RoundH(Gauss(rng, T * nkv * HD, 3.0));
        for (int t = 0; t < T; t++)
        {
            for (int h = 0; h < nh; h++)
            {
                Gauss(rng, HD, h == 0 ? 0.1 : 1.0).CopyTo(q, (t * nh + h) * HD);   // head 0 stays under the clip, the rest are clipped
                Gauss(rng, relLen, h == 0 ? 0.1 : 1.0).CopyTo(rel, (t * nh + h) * relLen);
            }
            for (int g = 0; g < nkv; g++) Gauss(rng, HD, g == 0 ? 0.1 : 1.0).CopyTo(kin, (t * nkv + g) * HD);
        }
        q = RoundH(q); rel = RoundH(rel); kin = RoundH(kin);
        float[] qclip = Uniform(rng, nh * HD, 0.5, 1.5), relclip = Uniform(rng, nh * relLen, 0.5, 1.5);

        nint dQ = env.UpH(q), dRel = env.UpH(rel), dK = env.UpH(kin), dV = env.UpH(vin), dQc = env.Up(qclip), dRc = env.Up(relclip);
        var zeros = new ushort[slotsN * nkv * HD];
        nint dKc = env.Up(zeros), dVc = env.Up(zeros);
        env.K.QkPrep(dQ, dRel, dK, dV, dQc, dRc, dKc, dVc, T, pos0, ringCap, isGlobal, qkClip, relClip, eps, logFloor, logAlpha, nh, nkv, relLen, env.S);
        env.Sync();
        float[] gotQ = env.DownH(dQ, q.Length), gotRel = env.DownH(dRel, rel.Length), gotKc = env.DownH(dKc, zeros.Length), gotVc = env.DownH(dVc, zeros.Length);

        double[] ClipRow(float[] src, int srcOff, float[]? gain, int gainOff, int len, double thr, double tau)
        {
            var x = new double[len]; double ss = 0;
            for (int i = 0; i < len; i++) { x[i] = src[srcOff + i] * (gain is null ? 1.0 : gain[gainOff + i]); ss += x[i] * x[i]; }
            double s = 1.0 / Math.Max(Math.Sqrt(ss), thr);
            for (int i = 0; i < len; i++) x[i] = x[i] * s * thr * tau;
            return x;
        }

        (double[] Q, double[] Rel, double[] Kc, double[] Vc) Ref(bool useQclip, bool useTau, bool clipK, bool normV, int slotShift, bool useRelclip)
        {
            var oq = new double[q.Length]; var orl = new double[rel.Length]; var okc = new double[zeros.Length]; var ovc = new double[zeros.Length];
            for (int t = 0; t < T; t++)
            {
                int pos = pos0 + t;
                double tau = isGlobal && useTau ? Inkling2Ops.LogScale(pos, logFloor, logAlpha) : 1.0;
                int slot = ((ringCap != 0 ? pos % ringCap : pos) + slotShift) % slotsN;
                for (int h = 0; h < nh; h++)
                {
                    ClipRow(q, (t * nh + h) * HD, useQclip ? qclip : null, h * HD, HD, qkClip, tau).CopyTo(oq, (t * nh + h) * HD);
                    ClipRow(rel, (t * nh + h) * relLen, useRelclip ? relclip : null, h * relLen, relLen, relClip, tau).CopyTo(orl, (t * nh + h) * relLen);
                }
                for (int g = 0; g < nkv; g++)
                {
                    double[] k = clipK ? ClipRow(kin, (t * nkv + g) * HD, null, 0, HD, qkClip, 1.0) : ToD(kin.AsSpan((t * nkv + g) * HD, HD).ToArray());
                    k.CopyTo(okc, (slot * nkv + g) * HD);
                    double ss = 0;
                    for (int i = 0; i < HD; i++) ss += (double)vin[(t * nkv + g) * HD + i] * vin[(t * nkv + g) * HD + i];
                    double inv = normV ? 1.0 / Math.Sqrt(ss / HD + eps) : 1.0;
                    for (int i = 0; i < HD; i++) ovc[(slot * nkv + g) * HD + i] = vin[(t * nkv + g) * HD + i] * inv;
                }
            }
            return (oq, orl, okc, ovc);
        }

        var good = Ref(true, true, true, true, 0, true);
        string tag = isGlobal ? "global" : "local-ring";
        Check($"qkprep {tag} Q", gotQ, good.Q, Abs16, Rel16);
        Check($"qkprep {tag} rel", gotRel, good.Rel, Abs16, Rel16);
        Check($"qkprep {tag} K cache", gotKc, good.Kc, Abs16, Rel16);
        Check($"qkprep {tag} V cache", gotVc, good.Vc, Abs16, Rel16);

        Differs("q clip gain ignored", gotQ, Ref(false, true, true, true, 0, true).Q, Abs16, Rel16);
        Differs("rel clip gain ignored", gotRel, Ref(true, true, true, true, 0, false).Rel, Abs16, Rel16);
        Differs("K not clipped", gotKc, Ref(true, true, false, true, 0, true).Kc, Abs16, Rel16);
        Differs("V not rms-normed", gotVc, Ref(true, true, true, false, 0, true).Vc, Abs16, Rel16);
        Differs("cache slot off by one", gotKc, Ref(true, true, true, true, 1, true).Kc, Abs16, Rel16);
        if (isGlobal)
        {
            Differs("no log-scale tau on q", gotQ, Ref(true, false, true, true, 0, true).Q, Abs16, Rel16);
            Differs("no log-scale tau on rel", gotRel, Ref(true, false, true, true, 0, true).Rel, Abs16, Rel16);
        }
    }

    // ═════════════════════════════════ i2_attn ═════════════════════════════════

    private static double[] AttnRef(float[] q, float[] rel, float[] sink, float[] gate, float[][] kl, float[][] vl, float[] relBias, int T, int pos0, int nh, int nkv, bool local,
                                    int window, int extent, bool noSink = false, bool noZero = false, bool biasAll = false, bool noGate = false)
    {
        const int HD = 128, RL = 16;
        int group = nh / nkv;
        var o = new double[T * nh * HD];
        for (int t = 0; t < T; t++)
            for (int h = 0; h < nh; h++)
            {
                int p = pos0 + t, g = h / group;
                int lo = local ? Math.Max(0, p + 1 - window) : 0;
                int n = p - lo + 1;
                var l = new double[n];
                for (int j = 0; j < n; j++)
                {
                    float[] key = kl[lo + j];
                    double dot = 0;
                    for (int d = 0; d < HD; d++) dot += (double)q[(t * nh + h) * HD + d] * key[g * HD + d];
                    int dist = p - (lo + j);
                    int bi = dist < extent ? dist : (biasAll ? extent - 1 : -1);
                    double bias = 0;
                    if (bi >= 0) for (int r = 0; r < RL; r++) bias += (double)relBias[bi * RL + r] * rel[(t * nh + h) * RL + r];
                    l[j] = dot / Math.Sqrt(HD) + bias - (noSink ? 0.0 : sink[t * nh + h]);
                }
                double m = l.Max();
                if (!noZero) m = Math.Max(m, 0.0);
                double S = noZero ? 0.0 : Math.Exp(-m);
                for (int j = 0; j < n; j++) { l[j] = Math.Exp(l[j] - m); S += l[j]; }
                for (int d = 0; d < HD; d++)
                {
                    double a = 0;
                    for (int j = 0; j < n; j++) a += l[j] / S * vl[lo + j][g * HD + d];
                    o[(t * nh + h) * HD + d] = a * (noGate ? 1.0 : Sigmoid(gate[(t * nh + h) * HD + d]));
                }
            }
        return o;
    }

    // (local layer, first query position, tokens). Local: window 20 inside a ring of 32 (positions wrap past the ring), bias extent 12 < window; global: extent 24, distances up to 72.
    [SkippableTheory]
    [InlineData(true, 44, 4)]
    [InlineData(true, 3, 2)]
    [InlineData(false, 70, 3)]
    [InlineData(false, 0, 2)]
    [InlineData(true, 14, 2)]   // distances reach the bias extent (12) without wrapping the ring: the "beyond the extent" control is observable here
    [InlineData(false, 25, 2)]  // same for the global extent (24)
    public void Attention_MatchesReference(bool local, int pos0, int T)
    {
        using var env = Env.Open();
        const int nh = 6, nkv = 2, HD = 128, RL = 16, window = 20, ring = 32;
        int extent = local ? 12 : 24;
        int ringCap = local ? ring : 0;
        int nPos = pos0 + T;
        var rng = new Random(80 + pos0 + (local ? 1000 : 0));

        float[] q = RoundH(Gauss(rng, T * nh * HD, 1.0)), rel = RoundH(Gauss(rng, T * nh * RL, 0.7)), sink = RoundH(Gauss(rng, T * nh, 1.0)), gate = RoundH(Gauss(rng, T * nh * HD, 1.5));
        float[] relBias = Gauss(rng, extent * RL, 0.7);
        var kl = new float[nPos][]; var vl = new float[nPos][];
        for (int j = 0; j < nPos; j++) { kl[j] = RoundH(Gauss(rng, nkv * HD, 1.0)); vl[j] = RoundH(Gauss(rng, nkv * HD, 1.0)); }

        int slots = local ? ring : nPos;
        var kc = new float[slots * nkv * HD]; var vc = new float[slots * nkv * HD];
        for (int j = 0; j < nPos; j++)   // increasing j: a later position overwrites its ring slot
        {
            int slot = local ? j % ring : j;
            kl[j].CopyTo(kc, slot * nkv * HD);
            vl[j].CopyTo(vc, slot * nkv * HD);
        }

        nint dQ = env.UpH(q), dRel = env.UpH(rel), dSink = env.UpH(sink), dGate = env.UpH(gate), dKc = env.UpH(kc), dVc = env.UpH(vc), dRb = env.Up(relBias);
        nint dO = env.Alloc((long)T * nh * HD * 2);
        env.Fill(dO, 0xFF, (long)T * nh * HD * 2);
        env.K.Attention(dQ, dRel, dSink, dGate, dKc, dVc, dRb, dO, T, pos0, nh, nkv, local, window, ringCap, extent, env.S);
        env.Sync();
        float[] got = env.DownH(dO, T * nh * HD);

        string tag = $"attn local={local} pos0={pos0} T={T}";
        Check(tag, got, AttnRef(q, rel, sink, gate, kl, vl, relBias, T, pos0, nh, nkv, local, window, extent), Abs16, Rel16);
        Differs("no sink", got, AttnRef(q, rel, sink, gate, kl, vl, relBias, T, pos0, nh, nkv, local, window, extent, noSink: true), Abs16, Rel16);
        Differs("no implicit zero logit", got, AttnRef(q, rel, sink, gate, kl, vl, relBias, T, pos0, nh, nkv, local, window, extent, noZero: true), Abs16, Rel16);
        Differs("no sigmoid gate", got, AttnRef(q, rel, sink, gate, kl, vl, relBias, T, pos0, nh, nkv, local, window, extent, noGate: true), Abs16, Rel16);
        if (pos0 + T - 1 >= extent)   // the control is observable only when a key lies at or beyond the extent (the short-history cases pin the first-token edge instead)
            Differs("relative bias beyond the extent", got, AttnRef(q, rel, sink, gate, kl, vl, relBias, T, pos0, nh, nkv, local, window, extent, biasAll: true), Abs16, Rel16);
        if (local && pos0 + T - 1 >= window)
            Differs("window ignored", got, AttnRef(q, rel, sink, gate, kl, vl, relBias, T, pos0, nh, nkv, local, ring, extent), Abs16, Rel16);
    }

    // ═════════════════════════════════ i2_route ═════════════════════════════════

    private static (int[] Ids, double[] W, double MinGap) RouteRef(float[] rw, float[] x, float[] ebias, float[]? rdelta, int H, int E, int topk, float scale, int T,
                                                                   bool tieHigh = false, bool biasedWeights = false)
    {
        var ids = new int[T * topk]; var w = new double[T * topk];
        double minGap = double.MaxValue;
        for (int t = 0; t < T; t++)
        {
            var sig = new double[E]; var scored = new double[E];
            for (int e = 0; e < E; e++)
            {
                double a = 0;
                for (int k = 0; k < H; k++) a += (double)rw[e * H + k] * x[t * H + k];
                if (rdelta is not null) a += rdelta[t * E + e];
                sig[e] = Sigmoid(a);
                scored[e] = sig[e] + ebias[e];
            }
            int[] order = Enumerable.Range(0, E).OrderByDescending(e => scored[e]).ThenBy(e => tieHigh ? -e : e).ToArray();
            for (int i = 0; i < topk && i + 1 < E; i++) minGap = Math.Min(minGap, scored[order[i]] - scored[order[i + 1]]);
            double sum = 0;
            for (int i = 0; i < topk; i++) sum += biasedWeights ? scored[order[i]] : sig[order[i]];
            for (int i = 0; i < topk; i++)
            {
                ids[t * topk + i] = order[i];
                w[t * topk + i] = (biasedWeights ? scored[order[i]] : sig[order[i]]) / (sum + 1e-20) * scale;
            }
        }
        return (ids, w, minGap);
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Route_MatchesReference_IdsExactWeightsWithinTolerance(bool withDelta)
    {
        using var env = Env.Open();
        const int H = 128, E = 40, topk = 6, T = 5;
        const float scale = 2.5f;
        float[] rw = null!, x = null!, eb = null!, rd = null!;
        (int[] Ids, double[] W, double MinGap) good = default;
        for (int seed = 0; seed < 200; seed++)   // draw until no near-tie can reorder or swap a selection
        {
            var rng = new Random(90 + seed + (withDelta ? 7000 : 0));
            rw = Gauss(rng, E * H, 0.3); x = RoundH(Gauss(rng, T * H, 1.0)); eb = Gauss(rng, E, 0.3); rd = RoundH(Gauss(rng, T * E, 1.0));
            good = RouteRef(rw, x, eb, withDelta ? rd : null, H, E, topk, scale, T);
            if (good.MinGap > 2e-3) break;
        }
        Assert.True(good.MinGap > 2e-3, "no near-tie-free data found");

        nint dRw = env.Up(rw), dX = env.UpH(x), dEb = env.Up(eb), dRd = withDelta ? env.UpH(rd) : 0;
        nint dSel = env.Alloc(T * topk * 4L), dSw = env.Alloc(T * topk * 2L);
        env.K.Route(dRw, dX, dEb, dRd, dSel, dSw, H, E, topk, scale, T, env.S);
        env.Sync();
        int[] gotIds = env.Down<int>(dSel, T * topk);
        float[] gotW = env.DownH(dSw, T * topk);

        Assert.Equal(good.Ids, gotIds);
        Check($"route delta={withDelta} weights", gotW, good.W!, Abs16, Rel16);

        var biased = RouteRef(rw, x, eb, withDelta ? rd : null, H, E, topk, scale, T, biasedWeights: true);
        Differs("weights normalised from the biased scores", gotW, biased.W, Abs16, Rel16);
        if (withDelta)
        {
            var noDelta = RouteRef(rw, x, eb, null, H, E, topk, scale, T);
            bool idsDiffer = !noDelta.Ids.SequenceEqual(gotIds);
            double ratio = MaxRatio(gotW, noDelta.W, Abs16, Rel16, out _);
            _out.WriteLine($"  control [router delta ignored]: ids differ {idsDiffer}, max weight diff/tol {ratio:F2}");
            Assert.True(idsDiffer || ratio > ControlFactor, "negative control 'router delta ignored' is vacuous");
        }
    }

    [SkippableFact]
    public void Route_TiesGoToTheLowerIndex()
    {
        using var env = Env.Open();
        const int H = 64, E = 48, topk = 4, T = 2;
        const float scale = 1.5f;
        var rng = new Random(95);
        float[] rw = Gauss(rng, E * H, 0.3);
        float[] x = new float[T * H];   // zero input: every sigmoid is exactly 0.5, so the bias alone ranks the experts and ties are exact
        float[] eb = new float[E];
        for (int e = 0; e < E; e++) eb[e] = -1f - e * 0.01f;
        eb[3] = eb[17] = eb[30] = 1.0f;   // three-way tie for the top
        eb[9] = eb[21] = 0.8f;            // tie for the last slot
        nint dRw = env.Up(rw), dX = env.UpH(x), dEb = env.Up(eb), dSel = env.Alloc(T * topk * 4L), dSw = env.Alloc(T * topk * 2L);
        env.K.Route(dRw, dX, dEb, 0, dSel, dSw, H, E, topk, scale, T, env.S);
        env.Sync();
        int[] gotIds = env.Down<int>(dSel, T * topk);
        float[] gotW = env.DownH(dSw, T * topk);

        var low = RouteRef(rw, x, eb, null, H, E, topk, scale, T);
        var high = RouteRef(rw, x, eb, null, H, E, topk, scale, T, tieHigh: true);
        Assert.Equal([3, 17, 30, 9, 3, 17, 30, 9], gotIds);
        Assert.Equal(low.Ids, gotIds);
        Check("route tie weights", gotW, low.W, Abs16, Rel16);
        Assert.NotEqual(high.Ids, gotIds);   // the wrong (higher index) tie break gives [30,17,3,21]
    }

    // ═════════════════════════════════ i2_moe_gate_up / i2_moe_down ═════════════════════════════════

    private enum GuMode { Normal, DeltaBeforeScale }
    private enum DnMode { Normal, DeltaAfterWeight, DeltaBeforeScale }

    private static double[] GateUpRef(float[] deq, float[] x, int[] sel, float[]? escale, float[]? ldelta, int ff, int k, int topk, double beta, double lb,
                                      GuMode mode = GuMode.Normal, bool swapGateUp = false, bool noScale = false, bool noDelta = false, bool noSigmoid = false)
    {
        int P = sel.Length;
        var h = new double[P * ff];
        for (int p = 0; p < P; p++)
        {
            int e = sel[p], t = p / topk;
            for (int j = 0; j < ff; j++)
            {
                double g = 0, u = 0;
                long gr = ((long)e * 2 * ff + j) * k, ur = ((long)e * 2 * ff + ff + j) * k;
                for (int kk = 0; kk < k; kk++) { g += (double)deq[gr + kk] * x[t * k + kk]; u += (double)deq[ur + kk] * x[t * k + kk]; }
                double dg = 0, du = 0;
                if (ldelta is not null && !noDelta) { dg = ldelta[p * 2 * ff + j]; du = ldelta[p * 2 * ff + ff + j]; }
                double s = escale is not null && !noScale ? escale[e] : 1.0;
                if (mode == GuMode.DeltaBeforeScale) { g = (g + dg) * s; u = (u + du) * s; }
                else { g = g * s + dg; u = u * s + du; }
                if (swapGateUp) (g, u) = (u, g);
                double a = Math.Tanh(g / beta) * beta;
                if (!noSigmoid) a *= Sigmoid(g);
                double uu = lb > 0 ? Math.Tanh(u / lb) * lb : u;
                h[p * ff + j] = a * uu;
            }
        }
        return h;
    }

    private static double[] DownRef(float[] deq, float[] hin, int[] sel, float[] selw, float[]? escale, float[]? ldelta, int n, int k, int topk, int T,
                                    DnMode mode = DnMode.Normal, bool noScale = false, bool noDelta = false, bool noWeight = false)
    {
        var o = new double[T * n];
        for (int t = 0; t < T; t++)
            for (int m = 0; m < n; m++)
            {
                double total = 0;
                for (int s = 0; s < topk; s++)
                {
                    int p = t * topk + s, e = sel[p];
                    double raw = 0;
                    long row = ((long)e * n + m) * k;
                    for (int kk = 0; kk < k; kk++) raw += (double)deq[row + kk] * hin[p * k + kk];
                    double es = escale is not null && !noScale ? escale[e] : 1.0;
                    double dl = ldelta is not null && !noDelta ? ldelta[p * n + m] : 0.0;
                    double w = noWeight ? 1.0 : selw[p];
                    total += mode switch
                    {
                        DnMode.DeltaAfterWeight => (raw * es) * w + dl,
                        DnMode.DeltaBeforeScale => (raw + dl) * es * w,
                        _ => (raw * es + dl) * w,
                    };
                }
                o[t * n + m] = total;
            }
        return o;
    }

    [SkippableTheory]
    [InlineData(false, true, true)]
    [InlineData(false, false, false)]
    [InlineData(false, true, false)]
    [InlineData(false, false, true)]
    [InlineData(true, true, true)]
    [InlineData(true, false, false)]
    [InlineData(true, true, false)]
    [InlineData(true, false, true)]
    public void MoeGateUp_MatchesReference(bool nvfp4, bool withScale, bool withDelta)
    {
        using var env = Env.Open();
        var wt = nvfp4 ? I2Wt.Nvfp4 : I2Wt.Q8_0;
        const int E = 5, ff = 44, K = 128, topk = 2, T = 3, P = T * topk;
        const float beta = 2.0f, lb = 1.5f;
        var rng = new Random(100 + (nvfp4 ? 1 : 0) + (withScale ? 2 : 0) + (withDelta ? 4 : 0));
        var (bank, deq) = BuildWeights(rng, wt, E * 2 * ff, K, 0.1);
        float[] x = RoundH(Gauss(rng, T * K, 1.0));
        int[] sel = [0, 3, 3, 1, 4, 2];
        float[]? escale = withScale ? Uniform(rng, E, 0.5, 1.5) : null;
        float[]? ldelta = withDelta ? RoundH(Gauss(rng, P * 2 * ff, 1.0)) : null;

        nint dBank = env.Up(bank), dX = env.UpH(x), dSel = env.Up(sel), dEs = escale is null ? 0 : env.Up(escale), dLd = ldelta is null ? 0 : env.UpH(ldelta);
        nint dH = env.Alloc((long)P * ff * 2);
        float[] Run(int mut)
        {
            env.Fill(dH, 0xFF, (long)P * ff * 2);
            env.K.MoeGateUp(wt, dBank, dX, dSel, dEs, dLd, dH, ff, K, topk, beta, lb, mut, P, env.S);
            env.Sync();
            return env.DownH(dH, P * ff);
        }
        float[] got = Run(0);
        string tag = $"gate_up nvfp4={nvfp4} scale={withScale} delta={withDelta}";

        Check(tag, got, GateUpRef(deq, x, sel, escale, ldelta, ff, K, topk, beta, lb), Abs16, Rel16);
        Differs("gate/up halves swapped", got, GateUpRef(deq, x, sel, escale, ldelta, ff, K, topk, beta, lb, swapGateUp: true), Abs16, Rel16);
        Differs("missing sigmoid on the gate", got, GateUpRef(deq, x, sel, escale, ldelta, ff, K, topk, beta, lb, noSigmoid: true), Abs16, Rel16);
        if (withScale) Differs("expert scale not applied", got, GateUpRef(deq, x, sel, escale, ldelta, ff, K, topk, beta, lb, noScale: true), Abs16, Rel16);
        if (withDelta) Differs("delta not applied", got, GateUpRef(deq, x, sel, escale, ldelta, ff, K, topk, beta, lb, noDelta: true), Abs16, Rel16);
        if (withDelta && withScale)
        {
            Differs("delta added before the scale", got, GateUpRef(deq, x, sel, escale, ldelta, ff, K, topk, beta, lb, GuMode.DeltaBeforeScale), Abs16, Rel16);
            // the documented mutant (mut bit 0) must move the kernel onto exactly that wrong reference
            float[] mutated = Run(1);
            Check(tag + " mut=1", mutated, GateUpRef(deq, x, sel, escale, ldelta, ff, K, topk, beta, lb, GuMode.DeltaBeforeScale), Abs16, Rel16);
            Differs("mut=1 vs the correct reference", mutated, GateUpRef(deq, x, sel, escale, ldelta, ff, K, topk, beta, lb), Abs16, Rel16);
        }
    }

    [SkippableTheory]
    [InlineData(false, true, true)]
    [InlineData(false, false, false)]
    [InlineData(false, true, false)]
    [InlineData(false, false, true)]
    [InlineData(true, true, true)]
    [InlineData(true, false, false)]
    [InlineData(true, true, false)]
    [InlineData(true, false, true)]
    public void MoeDown_MatchesReference(bool nvfp4, bool withScale, bool withDelta)
    {
        using var env = Env.Open();
        var wt = nvfp4 ? I2Wt.Nvfp4 : I2Wt.Q8_0;
        const int E = 5, N = 52, K = 128, topk = 2, T = 3, P = T * topk;
        var rng = new Random(110 + (nvfp4 ? 1 : 0) + (withScale ? 2 : 0) + (withDelta ? 4 : 0));
        var (bank, deq) = BuildWeights(rng, wt, E * N, K, 0.1);
        float[] hin = RoundH(Gauss(rng, P * K, 1.0));
        int[] sel = [0, 3, 3, 1, 4, 2];
        float[] selw = RoundH(Uniform(rng, P, 0.2, 0.8));
        float[]? escale = withScale ? Uniform(rng, E, 0.5, 1.5) : null;
        float[]? ldelta = withDelta ? RoundH(Gauss(rng, P * N, 1.0)) : null;

        nint dBank = env.Up(bank), dH = env.UpH(hin), dSel = env.Up(sel), dSw = env.UpH(selw), dEs = escale is null ? 0 : env.Up(escale), dLd = ldelta is null ? 0 : env.UpH(ldelta);
        nint dO = env.Alloc((long)T * N * 2);
        float[] Run(int mut)
        {
            env.Fill(dO, 0xFF, (long)T * N * 2);
            env.K.MoeDown(wt, dBank, dH, dSel, dSw, dEs, dLd, dO, N, K, topk, mut, T, env.S);
            env.Sync();
            return env.DownH(dO, T * N);
        }
        float[] got = Run(0);
        string tag = $"down nvfp4={nvfp4} scale={withScale} delta={withDelta}";

        Check(tag, got, DownRef(deq, hin, sel, selw, escale, ldelta, N, K, topk, T), Abs16, Rel16);
        Differs("routing weights not applied", got, DownRef(deq, hin, sel, selw, escale, ldelta, N, K, topk, T, noWeight: true), Abs16, Rel16);
        if (withScale) Differs("expert scale not applied", got, DownRef(deq, hin, sel, selw, escale, ldelta, N, K, topk, T, noScale: true), Abs16, Rel16);
        if (withDelta)
        {
            Differs("delta not applied", got, DownRef(deq, hin, sel, selw, escale, ldelta, N, K, topk, T, noDelta: true), Abs16, Rel16);
            Differs("delta added after the routing weight", got, DownRef(deq, hin, sel, selw, escale, ldelta, N, K, topk, T, DnMode.DeltaAfterWeight), Abs16, Rel16);
            // the documented mutant (mut bit 0) moves the kernel onto exactly that wrong reference
            float[] mutated = Run(1);
            Check(tag + " mut=1", mutated, DownRef(deq, hin, sel, selw, escale, ldelta, N, K, topk, T, DnMode.DeltaAfterWeight), Abs16, Rel16);
            Differs("mut=1 vs the correct reference", mutated, DownRef(deq, hin, sel, selw, escale, ldelta, N, K, topk, T), Abs16, Rel16);
            if (withScale)
                Differs("delta added before the scale", got, DownRef(deq, hin, sel, selw, escale, ldelta, N, K, topk, T, DnMode.DeltaBeforeScale), Abs16, Rel16);
        }
    }

    // ═════════════════════════════════ i2_softcap / i2_zero ═════════════════════════════════

    [SkippableFact]
    public void Softcap_MatchesTanhReference_AndLeavesTheTailUntouched()
    {
        using var env = Env.Open();
        const int n = 1000, guard = 8;
        const float cap = 30f;
        var rng = new Random(120);
        float[] x = Gauss(rng, n + guard, 25.0);
        for (int i = n; i < n + guard; i++) x[i] = 123.5f + i;   // guard words past n must not change
        nint d = env.Up(x);
        env.K.Softcap(d, n, cap, env.S);
        env.Sync();
        float[] got = env.Down<float>(d, n + guard);
        for (int i = n; i < n + guard; i++) Assert.Equal(x[i], got[i]);

        var want = new double[n]; var noCap = new double[n]; var otherCap = new double[n];
        for (int i = 0; i < n; i++) { want[i] = Math.Tanh(x[i] / (double)cap) * cap; noCap[i] = x[i]; otherCap[i] = Math.Tanh(x[i] / 10.0) * 10.0; }
        float[] head = got.AsSpan(0, n).ToArray();
        Check("softcap", head, want, AbsSoftcap, RelSoftcap);
        Differs("cap not applied", head, noCap, AbsSoftcap, RelSoftcap);
        Differs("different cap", head, otherCap, AbsSoftcap, RelSoftcap);
    }

    [SkippableFact]
    public void Zero_FillsExactlyTheRequestedWords()
    {
        using var env = Env.Open();
        const int words = 1001, guard = 16;
        nint d = env.Alloc((words + guard) * 4L);
        env.Fill(d, 0xAB, (words + guard) * 4L);
        env.K.Zero(d, words * 4L, env.S);
        env.Sync();
        uint[] got = env.Down<uint>(d, words + guard);
        for (int i = 0; i < words; i++) Assert.True(got[i] == 0u, $"word {i} not zeroed: {got[i]:X8}");
        for (int i = words; i < words + guard; i++) Assert.True(got[i] == 0xABABABABu, $"guard word {i} was overwritten: {got[i]:X8}");
        Assert.NotEqual(0xABABABABu, got[0]);   // control: the pre-fill pattern is not what a no-op kernel would leave behind
    }

    // ═════════════════════════════════ LoRA (F16 activations) ═════════════════════════════════

    private static double[] LoraDeltaRef(float[] x, float[] b, float[] a, int rows, int inDim, int outDim, int rank, double scale, bool tmpBf16, Func<int, int>? xRow = null, bool forceF32Tmp = false)
    {
        var d = new double[rows * outDim];
        var tmp = new double[rank];
        for (int t = 0; t < rows; t++)
        {
            int xr = xRow?.Invoke(t) ?? t;
            for (int r = 0; r < rank; r++)
            {
                double s = 0;
                for (int k = 0; k < inDim; k++) s += (double)b[r * inDim + k] * x[xr * inDim + k];
                tmp[r] = tmpBf16 && !forceF32Tmp ? Bf16((float)s) : s;
            }
            for (int m = 0; m < outDim; m++)
            {
                double s = 0;
                for (int r = 0; r < rank; r++) s += (double)a[m * rank + r] * tmp[r];
                d[t * outDim + m] = scale * s;
            }
        }
        return d;
    }

    // (rows, in, out, rank, BF16 tmp): in/out not multiples of 4, rows not a multiple of the 4-row tile, out > 128, ranks 1 / 5 / 64 / 300.
    [SkippableTheory]
    [InlineData(1, 37, 45, 1, false)]
    [InlineData(5, 131, 70, 5, true)]
    [InlineData(9, 150, 129, 64, false)]
    [InlineData(9, 150, 129, 64, true)]
    [InlineData(6, 203, 33, 300, true)]
    [InlineData(6, 203, 33, 300, false)]
    public void LoraDense_MatchesReference(int rows, int inDim, int outDim, int rank, bool tmpBf16)
    {
        using var env = Env.Open(lora: true);
        var rng = new Random(130 + rows + inDim + outDim + rank);
        float scale = 0.5f / MathF.Sqrt(rank);
        float[] x = RoundH(Gauss(rng, rows * inDim, 1.0)), b = RoundH(Gauss(rng, rank * inDim, 0.3)), a = RoundH(Gauss(rng, outDim * rank, 0.3));
        float[] y0 = RoundH(Gauss(rng, rows * outDim, 0.3));
        nint dX = env.UpH(x), dB = env.UpH(b), dA = env.UpH(a), dY = env.UpH(y0), dTmp = env.Alloc((long)rows * rank * (tmpBf16 ? 2 : 4));
        env.K.LoraDense(dX, dB, dA, dTmp, dY, rows, inDim, outDim, rank, scale, tmpBf16, env.S);
        env.Sync();
        float[] got = env.DownH(dY, rows * outDim);

        double[] Want(double sc, bool accumulate, bool forceF32 = false)
        {
            double[] d = LoraDeltaRef(x, b, a, rows, inDim, outDim, rank, sc, tmpBf16, forceF32Tmp: forceF32);
            for (int i = 0; i < d.Length; i++) d[i] += accumulate ? y0[i] : 0.0;
            return d;
        }

        Check($"lora dense rows={rows} in={inDim} out={outDim} rank={rank} bf16Tmp={tmpBf16}", got, Want(scale, true), AbsLora, RelLora);
        Differs("scale ignored", got, Want(1.0, true), AbsLora, RelLora);
        Differs("y overwritten instead of accumulated", got, Want(scale, false), AbsLora, RelLora);
        Differs("delta dropped", got, ToD(y0), AbsLora, RelLora);
    }

    [SkippableFact]
    public void LoraDense_Bf16TmpRoundingIsObservable_AgainstExactOracle()
    {
        using var env = Env.Open(lora: true);
        const int rows = 4, inDim = 16, outDim = 20, rank = 1;
        // rank 1, B = e0: tmp = x[t,0] exactly. x[t,0] = 1 + (8 j + 4) / 1024 is an exact BF16 tie, so BF16 storage moves tmp by 3.9e-3 relative while the F16 output
        // rounding is only 4.9e-4: the BF16 rounding is the only thing the tight tolerance can see.
        var rng = new Random(131);
        float[] x = new float[rows * inDim];
        for (int t = 0; t < rows; t++) x[t * inDim] = 1f + (8 * t + 4) / 1024f;
        float[] b = new float[rank * inDim]; b[0] = 1f;
        float[] a = RoundH(Uniform(rng, outDim * rank, 0.5, 1.5));
        float[] y0 = new float[rows * outDim];
        double[] bf16Oracle = LoraDeltaRef(x, b, a, rows, inDim, outDim, rank, 1.0, true);
        double[] f32Oracle = LoraDeltaRef(x, b, a, rows, inDim, outDim, rank, 1.0, true, forceF32Tmp: true);

        float[] Run(bool tmpBf16)
        {
            nint dX = env.UpH(x), dB = env.UpH(b), dA = env.UpH(a), dY = env.UpH(y0), dTmp = env.Alloc(rows * rank * 4L);
            env.K.LoraDense(dX, dB, dA, dTmp, dY, rows, inDim, outDim, rank, 1.0f, tmpBf16, env.S);
            env.Sync();
            return env.DownH(dY, rows * outDim);
        }

        float[] gotBf16 = Run(true), gotF32 = Run(false);
        Check("lora BF16 tmp vs RNE-BF16 oracle", gotBf16, bf16Oracle, AbsTight, RelTight);
        Check("lora F32 tmp vs exact oracle", gotF32, f32Oracle, AbsTight, RelTight);
        Differs("BF16 kernel vs F32-tmp oracle (rounding not applied)", gotBf16, f32Oracle, AbsTight, RelTight);
        Differs("F32 kernel vs BF16 oracle", gotF32, bf16Oracle, AbsTight, RelTight);
    }

    [SkippableFact]
    public void LoraDense_ZeroDelta_LeavesYBitIdentical()
    {
        using var env = Env.Open(lora: true);
        const int rows = 5, inDim = 37, outDim = 45, rank = 7;
        var rng = new Random(132);
        float[] x = RoundH(Gauss(rng, rows * inDim, 1.0)), bNz = RoundH(Gauss(rng, rank * inDim, 0.3)), aNz = RoundH(Gauss(rng, outDim * rank, 0.3));
        ushort[] y0 = HalfBits(RoundH(Gauss(rng, rows * outDim, 1.0)));
        for (int i = 0; i < y0.Length; i += 9) y0[i] = 0x8000;   // negative zeros: a naive "y += 0" would turn them into +0
        float[] zerosA = new float[outDim * rank], zerosB = new float[rank * inDim];

        // control: the data really can tell an untouched element from "y + 0"
        bool naiveFlipsABit = false;
        for (int i = 0; i < y0.Length; i++)
            if (BitConverter.HalfToUInt16Bits((Half)((float)BitConverter.UInt16BitsToHalf(y0[i]) + 0f)) != y0[i]) naiveFlipsABit = true;
        Assert.True(naiveFlipsABit, "control data has no -0: a naive add of zero would be indistinguishable from untouched");

        foreach (var (name, b, a, scale) in new[] { ("A = 0", bNz, zerosA, 0.7f), ("B = 0", zerosB, aNz, 0.7f), ("scale = 0", bNz, aNz, 0f) })
        {
            nint dX = env.UpH(x), dB = env.UpH(b), dA = env.UpH(a), dY = env.Up(y0), dTmp = env.Alloc(rows * rank * 4L);
            env.K.LoraDense(dX, dB, dA, dTmp, dY, rows, inDim, outDim, rank, scale, false, env.S);
            env.Sync();
            ushort[] got = env.Down<ushort>(dY, y0.Length);
            Assert.True(y0.SequenceEqual(got), $"zero delta ({name}) changed y");
        }

        // control: a non-zero delta does change y
        {
            nint dX = env.UpH(x), dB = env.UpH(bNz), dA = env.UpH(aNz), dY = env.Up(y0), dTmp = env.Alloc(rows * rank * 4L);
            env.K.LoraDense(dX, dB, dA, dTmp, dY, rows, inDim, outDim, rank, 0.7f, false, env.S);
            env.Sync();
            Assert.False(y0.SequenceEqual(env.Down<ushort>(dY, y0.Length)), "non-zero delta left y untouched");
        }
    }

    // (rank, BF16 tmp, xDiv): expert 2 of 4 is not adapted (table entry 0); rank 300 spans many strided iterations; out 133 > 128.
    [SkippableTheory]
    [InlineData(1, false, 1)]
    [InlineData(5, true, 2)]
    [InlineData(64, true, 1)]
    [InlineData(300, false, 2)]
    public void LoraIndexed_MatchesReference_NonAdaptedExpertWritesExactZeros(int rank, bool tmpBf16, int xDiv)
    {
        using var env = Env.Open(lora: true);
        const int E = 4, inDim = 70, outDim = 133, P = 9, yStride = 2 * outDim + 3, yOff = outDim + 1, nullExpert = 2;
        var rng = new Random(140 + rank + xDiv);
        float scale = 0.5f / MathF.Sqrt(rank);
        int[] sel = [0, 2, 1, 3, 3, 2, 0, 1, 3];
        int xRows = (P + xDiv - 1) / xDiv;
        float[] x = RoundH(Gauss(rng, xRows * inDim, 1.0));
        var bs = new float[E][]; var As = new float[E][];
        var bTab = new ulong[E]; var aTab = new ulong[E];
        for (int e = 0; e < E; e++)
        {
            bs[e] = RoundH(Gauss(rng, rank * inDim, 0.3)); As[e] = RoundH(Gauss(rng, outDim * rank, 0.3));
            if (e == nullExpert) continue;
            bTab[e] = (ulong)env.UpH(bs[e]); aTab[e] = (ulong)env.UpH(As[e]);
        }
        const ushort sentinel = 0x4700;   // 7.0
        ushort[] y0 = Enumerable.Repeat(sentinel, P * yStride).ToArray();
        nint dX = env.UpH(x), dSel = env.Up(sel), dBt = env.Up(bTab), dAt = env.Up(aTab), dY = env.Up(y0), dTmp = env.Alloc((long)P * rank * 4);
        env.K.LoraIndexed(dX, dSel, dBt, dAt, dTmp, dY, P, inDim, outDim, rank, scale, xDiv, yStride, yOff, tmpBf16, env.S);
        env.Sync();
        ushort[] gotBits = env.Down<ushort>(dY, y0.Length);

        // placement: everything outside [yOff, yOff + outDim) of every row is untouched
        for (int p = 0; p < P; p++)
            for (int c = 0; c < yStride; c++)
                if (c < yOff || c >= yOff + outDim) Assert.True(gotBits[p * yStride + c] == sentinel, $"row {p} col {c} outside the written band was modified");
        // a non-adapted expert writes exact +0 bits
        for (int p = 0; p < P; p++)
            if (sel[p] == nullExpert)
                for (int m = 0; m < outDim; m++) Assert.True(gotBits[p * yStride + yOff + m] == 0, $"row {p} (non-adapted expert) col {m} is not an exact zero: {gotBits[p * yStride + yOff + m]:X4}");

        float[] got = new float[P * outDim];
        for (int p = 0; p < P; p++)
            for (int m = 0; m < outDim; m++) got[p * outDim + m] = (float)BitConverter.UInt16BitsToHalf(gotBits[p * yStride + yOff + m]);

        double[] Want(Func<int, int> expertOf, Func<int, int> xRowOf)
        {
            var w = new double[P * outDim];
            for (int p = 0; p < P; p++)
            {
                int e = expertOf(p);
                if (e == nullExpert) continue;   // zeros
                double[] d = LoraDeltaRef(x, bs[e], As[e], 1, inDim, outDim, rank, scale, tmpBf16, xRow: _ => xRowOf(p));
                Array.Copy(d, 0, w, p * outDim, outDim);
            }
            return w;
        }

        Check($"lora indexed rank={rank} bf16Tmp={tmpBf16} xDiv={xDiv}", got, Want(p => sel[p], p => p / xDiv), AbsLora, RelLora);
        Differs("wrong expert (sel + 1)", got, Want(p => (sel[p] + 1) % E, p => p / xDiv), AbsLora, RelLora);
        if (xDiv != 1) Differs("x row p instead of p / xDiv", got, Want(p => sel[p], p => Math.Min(p, xRows - 1)), AbsLora, RelLora);
        Differs("non-adapted expert treated as adapted by another expert", got, Want(p => sel[p] == nullExpert ? 0 : sel[p], p => p / xDiv), AbsLora, RelLora);
    }
}
