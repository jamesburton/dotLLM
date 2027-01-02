using System.Runtime.InteropServices;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Neutrino2;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Op-level parity of the Neutrino-2 CUDA decoders (<c>native/kernels/neutrino2.cu</c>, #2510) against the CPU reference codecs (<see cref="Neutrino2Codecs"/>) on synthetic data:
/// r51, nf 4/5-bit with EoRA, q8_g64 GEMM and router, trellis gate/up and down (the shift-register path and the strided path), the tiered embedding and the tiered LM head.
/// References are computed in double from the F16-rounded inputs the kernels read, so only the output rounding and the accumulation order differ.
/// Every theory also runs the kernels' own deliberate defects (<see cref="N2KernelMutant"/>): a mutant arm passes only when the mutant is more than ten tolerances away
/// (CLAUDE.md "Prove the Test Can Fail"). No model files; needs a CUDA device and <c>neutrino2.ptx</c>.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class Neutrino2CudaKernelTests
{
    /// <summary>Worst |want - got| / (1 + |want|) of an F16 output: one rounding (half-ulp 4.9e-4 relative) plus F32 accumulation order.</summary>
    private const double TolF16 = 2e-3;
    /// <summary>The same for the F32 logits (accumulation order only).</summary>
    private const double TolF32 = 2e-4;

    private readonly ITestOutputHelper _out;
    private readonly Random _rnd = new(2510);
    public Neutrino2CudaKernelTests(ITestOutputHelper output) => _out = output;

    private sealed class Env : IDisposable
    {
        private readonly CudaContext _ctx;
        private readonly CudaStream _stream;
        private readonly List<nint> _mem = new();
        public CudaNeutrino2Kernels K { get; }
        public nint S => _stream.Handle;
        private Env(CudaContext ctx, CudaStream stream, CudaNeutrino2Kernels k) { _ctx = ctx; _stream = stream; K = k; }

        public static Env Open(string mutant)
        {
            Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
            string dir = PtxDir();
            Skip.IfNot(File.Exists(Path.Combine(dir, CudaNeutrino2Kernels.PtxName)), $"neutrino2.ptx not found in {dir}");
            var ctx = CudaContext.Create(0);
            CudaStream? stream = null;
            try
            {
                stream = CudaStream.Create();
                return new Env(ctx, stream, new CudaNeutrino2Kernels(dir) { Mutant = Enum.Parse<N2KernelMutant>(mutant) });
            }
            catch { stream?.Dispose(); ctx.Dispose(); throw; }
        }

        /// <summary>Uploads with 16 bytes of padding (the bit-stream readers may touch a few bytes past a payload).</summary>
        public nint Up<T>(ReadOnlySpan<T> a) where T : unmanaged
        {
            long n = (long)a.Length * sizeof(T);
            CudaDriverApi.cuMemAlloc_v2(out nint d, (nuint)(Math.Max(n, 16) + 16)).ThrowOnError();
            _mem.Add(d);
            fixed (T* p = a) if (n > 0) CudaDriverApi.cuMemcpyHtoD_v2(d, (nint)p, (nuint)n).ThrowOnError();
            return d;
        }
        public nint Up<T>(T[] a) where T : unmanaged => Up<T>(a.AsSpan());
        public nint UpH(float[] v) { var b = new Half[v.Length]; for (int i = 0; i < v.Length; i++) b[i] = (Half)v[i]; return Up(b); }
        public nint Alloc(long bytes) { CudaDriverApi.cuMemAlloc_v2(out nint d, (nuint)(Math.Max(bytes, 16) + 16)).ThrowOnError(); _mem.Add(d); return d; }
        public T[] Down<T>(nint d, int n) where T : unmanaged
        {
            _stream.Synchronize();
            var r = new T[n];
            fixed (T* p = r) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, d, (nuint)((long)n * sizeof(T))).ThrowOnError();
            return r;
        }
        public float[] DownH(nint d, int n) { var h = Down<Half>(d, n); var r = new float[n]; for (int i = 0; i < n; i++) r[i] = (float)h[i]; return r; }
        public void Dispose()
        {
            CudaDriverApi.cuStreamSynchronize(_stream.Handle);
            foreach (nint d in _mem) CudaDriverApi.cuMemFree_v2(d);
            K.Dispose(); _stream.Dispose(); _ctx.Dispose();
        }
    }

    internal static string PtxDir()
    {
        string? envDir = Environment.GetEnvironmentVariable("DOTLLM_PTX_DIR");
        if (envDir is not null && Directory.Exists(envDir)) return envDir;
        string dir = Path.GetDirectoryName(typeof(Neutrino2CudaKernelTests).Assembly.Location)!;
        while (dir.Length > 3 && !File.Exists(Path.Combine(dir, "dotLLM.slnx"))) dir = Path.GetDirectoryName(dir)!;
        return Path.Combine(dir, "native", "ptx");
    }

    // ───────────────────────────── data helpers ─────────────────────────────

    private float[] Gauss(int n, double sigma)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++)
        {
            double u1 = 1.0 - _rnd.NextDouble(), u2 = _rnd.NextDouble();
            a[i] = (float)(Half)(float)(sigma * Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));   // F16-exact: the kernel reads exactly this
        }
        return a;
    }
    private byte[] Bytes(int n) { var b = new byte[n]; _rnd.NextBytes(b); return b; }
    private byte[] Halves(int n, float lo, float hi) { var b = new byte[n * 2]; for (int i = 0; i < n; i++) BitConverter.TryWriteBytes(b.AsSpan(i * 2), (Half)(lo + (float)_rnd.NextDouble() * (hi - lo))); return b; }
    private static double Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b) { double s = 0; for (int i = 0; i < a.Length; i++) s += (double)a[i] * b[i]; return s; }

    private void Verdict(string what, string mutant, float[] want, float[] got, double tol)
    {
        double worst = 0; int at = 0;
        for (int i = 0; i < want.Length; i++)
        {
            double d = float.IsFinite(got[i]) ? Math.Abs(want[i] - got[i]) / (1.0 + Math.Abs(want[i])) : 1e9;
            if (d > worst) { worst = d; at = i; }
        }
        _out.WriteLine($"{what} [{mutant}]: worst normalised error {worst:E2} at {at} of {want.Length} (want {want[at]}, got {got[at]})");
        if (mutant == "None") Assert.True(worst < tol, $"{what}: worst normalised error {worst:E3} at {at} >= {tol}");
        else Assert.True(worst > 10 * tol, $"MUTANT {mutant} SURVIVED {what}: worst normalised error {worst:E3} is within {10 * tol}");
    }

    private (float[] Sg, float[] Q) MakeRot(int n, int k)
    {
        var sg = new float[n]; for (int i = 0; i < n; i++) sg[i] = _rnd.Next(2) == 0 ? -1f : 1f;
        var q = new float[k * k]; for (int i = 0; i < q.Length; i++) q[i] = (float)(_rnd.NextDouble() * 2 - 1) / MathF.Sqrt(k) * 1.7f;
        return (sg, q);
    }

    // ───────────────────────────── r51 ─────────────────────────────

    [SkippableTheory]
    [InlineData(2304, 9, false, "None")]
    [InlineData(2304, 9, true, "None")]
    [InlineData(1152, 9, false, "None")]
    [InlineData(3072, 3, false, "None")]
    [InlineData(3072, 3, true, "None")]
    [InlineData(2304, 9, false, "R51SignsDropped")]
    [InlineData(2304, 9, true, "R51SignsDropped")]
    [InlineData(2304, 9, false, "R51QTransposed")]
    [InlineData(3072, 3, true, "R51QTransposed")]
    public void R51_MatchesCpuCodec(int n, int k, bool inverse, string mutant)
    {
        using var env = Env.Open(mutant);
        const int rows = 5;
        var (sg, q) = MakeRot(n, k);
        var x = Gauss(rows * n, 1.0);
        var want = (float[])x.Clone();
        for (int r = 0; r < rows; r++)
        {
            if (inverse) Neutrino2Codecs.ApplyR51Inverse(want.AsSpan(r * n, n), sg, q, k);
            else Neutrino2Codecs.ApplyR51(want.AsSpan(r * n, n), sg, q, k);
        }
        nint dx = env.UpH(x), dy = env.Alloc((long)rows * n * 2);
        env.K.R51(dx, env.Up(sg), env.Up(q), dy, n, k, inverse, rows, env.S);
        Verdict($"r51 n={n} k={k} {(inverse ? "inverse" : "forward")}", mutant, want, env.DownH(dy, rows * n), TolF16);
    }

    // ───────────────────────────── nf projections ─────────────────────────────

    [SkippableTheory]
    [InlineData(4, 1, 0, "None")]
    [InlineData(4, 11, 0, "None")]
    [InlineData(4, 11, 32, "None")]
    [InlineData(5, 1, 32, "None")]
    [InlineData(5, 19, 0, "None")]
    [InlineData(5, 19, 32, "None")]
    [InlineData(4, 11, 32, "NfLevelsSwapped")]
    [InlineData(5, 19, 0, "NfLevelsSwapped")]
    [InlineData(4, 11, 32, "EoraDropped")]
    [InlineData(5, 3, 32, "EoraDropped")]
    public void NfGemm_MatchesCpuCodec(int bits, int T, int rank, string mutant)
    {
        using var env = Env.Open(mutant);
        const int M = 37, K = 1152;
        int g = bits == 4 ? 128 : 64;
        byte[] pay = Bytes(M * K * bits / 8), sc = Halves(M * (K / g), 0.01f, 0.05f);
        var x = Gauss(T * K, 1.0);
        float[] a = Gauss(M * rank, 0.2), bx = Gauss(T * rank, 1.0);
        var want = new float[T * M];
        var w = new float[K];
        for (int m = 0; m < M; m++)
        {
            Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, pay, sc, bits, g, K, m, w);
            for (int t = 0; t < T; t++)
                want[t * M + m] = (float)(Dot(w, x.AsSpan(t * K, K)) + (rank > 0 ? Dot(a.AsSpan(m * rank, rank), bx.AsSpan(t * rank, rank)) : 0));
        }
        nint dy = env.Alloc((long)T * M * 2);
        env.K.NfGemm(bits, env.Up(pay), env.Up(sc), rank > 0 ? env.UpH(a) : 0, rank > 0 ? env.UpH(bx) : 0, env.UpH(x), dy, M, K, rank, T, env.S);
        Verdict($"nf{bits} T={T} rank={rank}", mutant, want, env.DownH(dy, T * M), TolF16);
    }

    // ───────────────────────────── f16 / q8_g64 GEMM ─────────────────────────────

    [SkippableTheory]
    [InlineData(true, 1, "None")]
    [InlineData(true, 13, "None")]
    [InlineData(false, 13, "None")]
    [InlineData(true, 13, "Q8G64WrongScaleIndex")]
    public void Gemm_MatchesCpuCodec(bool q8, int T, string mutant)
    {
        using var env = Env.Open(mutant);
        const int M = 29, K = 1152;
        var x = Gauss(T * K, 1.0);
        var w = new float[M * K];
        nint dw;
        if (q8)
        {
            var blob = Bytes(M * K).Concat(Halves(M * K / 64, 0.0005f, 0.003f)).ToArray();
            Neutrino2Codecs.DecodeQ8G64(blob, M * K, 64, w);
            dw = env.Up(blob);
        }
        else { w = Gauss(M * K, 0.05); dw = env.UpH(w); }
        var want = new float[T * M];
        for (int t = 0; t < T; t++) for (int m = 0; m < M; m++) want[t * M + m] = (float)Dot(w.AsSpan(m * K, K), x.AsSpan(t * K, K));
        nint dy = env.Alloc((long)T * M * 2);
        env.K.Gemm(q8, dw, env.UpH(x), dy, M, K, T, env.S);
        Verdict($"{(q8 ? "q8_g64" : "f16")} gemm T={T}", mutant, want, env.DownH(dy, T * M), TolF16);
    }

    // ───────────────────────────── router ─────────────────────────────

    [SkippableTheory]
    [InlineData("None")]
    [InlineData("Q8G64WrongScaleIndex")]
    public void Route_MatchesCpuCodec(string mutant)
    {
        using var env = Env.Open(mutant);
        const int H = 1152, E = 128, topk = 8, T = 6;
        const float scale = 1.7f;
        // scales spread over a decade so that a wrong group index moves the logits far past the selection margins
        var blob = Bytes(E * H).Concat(Halves(E * H / 64, 0.0002f, 0.004f)).ToArray();
        var w = new float[E * H];
        Neutrino2Codecs.DecodeQ8G64(blob, E * H, 64, w);
        var x = Gauss(T * H, 1.0);
        var bias = new float[E]; for (int e = 0; e < E; e++) bias[e] = (float)(_rnd.NextDouble() * 0.2 - 0.1);
        var want = new float[T * E];   // the routing weight of every expert (0 when not selected): compares selection and weights together
        for (int t = 0; t < T; t++)
        {
            var sig = new double[E]; var scored = new double[E];
            for (int e = 0; e < E; e++) { sig[e] = 1.0 / (1.0 + Math.Exp(-Dot(w.AsSpan(e * H, H), x.AsSpan(t * H, H)))); scored[e] = sig[e] + bias[e]; }
            var pick = Enumerable.Range(0, E).OrderByDescending(e => scored[e]).ThenBy(e => e).Take(topk).ToArray();
            double sum = pick.Sum(e => sig[e]);
            foreach (int e in pick) want[t * E + e] = (float)(sig[e] / (sum + 1e-20) * scale);
        }
        nint sel = env.Alloc(T * topk * 4), selw = env.Alloc(T * topk * 2);
        env.K.Route(env.Up(blob), env.UpH(x), env.Up(bias), 0, sel, selw, H, E, topk, scale, T, env.S);
        int[] gs = env.Down<int>(sel, T * topk); float[] gw = env.DownH(selw, T * topk);
        var got = new float[T * E];
        for (int i = 0; i < gs.Length; i++) { Assert.InRange(gs[i], 0, E - 1); got[i / topk * E + gs[i]] = gw[i]; }
        Verdict("q8_g64 router", mutant, want, got, TolF16);
    }

    // ───────────────────────────── trellis experts ─────────────────────────────

    private sealed class Bank
    {
        public byte[] Reg = []; public uint[] Et = []; public sbyte[] Lut = []; public float CbNorm; public int E, Rows, K;
        public float[] Alpha = [];
        public byte[][][] Pay = [];   // [expert][row]
    }

    private Bank MakeBank(int E, int rows, int K, int[] rates)
    {
        var b = new Bank { E = E, Rows = rows, K = K };
        b.Lut = new sbyte[4096]; for (int i = 0; i < b.Lut.Length; i++) b.Lut[i] = (sbyte)_rnd.Next(-127, 128);
        b.CbNorm = Neutrino2Codecs.TrellisCodebookNorm(b.Lut);
        var alphaBytes = Halves(E * rows, 0.01f, 0.2f);
        b.Alpha = new float[E * rows]; for (int i = 0; i < b.Alpha.Length; i++) b.Alpha[i] = (float)BitConverter.ToHalf(alphaBytes, i * 2);
        int bpr = K / 576;
        var reg = new List<byte>(alphaBytes);
        b.Et = new uint[E * 2]; b.Pay = new byte[E][][];
        for (int e = 0; e < E; e++)
        {
            int rate = rates[e % rates.Length], bb = 18 * rate;
            b.Et[e * 2] = (uint)reg.Count; b.Et[e * 2 + 1] = (uint)rate;
            b.Pay[e] = new byte[rows][];
            for (int r = 0; r < rows; r++) { var p = Bytes(bpr * bb); b.Pay[e][r] = p; reg.AddRange(p); }
        }
        b.Reg = reg.ToArray();
        return b;
    }

    private static float[] DecodeRow(Bank b, int e, int row)
    {
        int rate = (int)b.Et[e * 2 + 1], bb = 18 * rate, bpr = b.K / 576;
        var w = new float[b.K];
        float a = b.Alpha[e * b.Rows + row] * b.CbNorm;
        for (int blk = 0; blk < bpr; blk++)
            Neutrino2Codecs.DecodeTrellisBlock(b.Pay[e][row].AsSpan(blk * bb, bb), rate, b.Lut, Neutrino2TrellisHash.Map, a, w.AsSpan(blk * 576, 576));
        return w;
    }

    /// <summary>The composite codeword table of the bank's LUT on the device (the production path), or 0 for the two-table path.</summary>
    private static nint Cwt(Env env, Bank b, bool composite)
    {
        if (!composite) return 0;
        uint[]? t = CudaNeutrino2Kernels.CompositeCodewords(b.Lut, Neutrino2TrellisHash.Map);
        Assert.NotNull(t);   // MakeBank draws the LUT from [-127, 127]
        return env.Up(t!);
    }

    private static double Situ(double g, double u, double beta, double lb)
    {
        double act = Math.Tanh(g / beta) * beta / (1.0 + Math.Exp(-g));
        if (lb > 0) u = Math.Tanh(u / lb) * lb;
        return act * u;
    }

    /// <summary>Both codeword paths (the composite one-gather table and the two-table path). K 2304 / 1152 take the per-lane shift-register path (18 / 9 contiguous steps per lane); K 576 and 1728 take the strided path.</summary>
    [SkippableTheory]
    [InlineData(2304, "None", true)]
    [InlineData(2304, "None", false)]
    [InlineData(1152, "None", true)]
    [InlineData(576, "None", true)]
    [InlineData(576, "None", false)]
    [InlineData(1728, "None", true)]
    [InlineData(2304, "TrellisRotationPlusOne", true)]
    [InlineData(2304, "TrellisRotationPlusOne", false)]
    [InlineData(2304, "TrellisSignBitDropped", true)]
    [InlineData(2304, "TrellisSignBitDropped", false)]
    [InlineData(2304, "TrellisWindowShifted", true)]
    [InlineData(2304, "TrellisAlphaNextRow", true)]
    [InlineData(576, "TrellisRotationPlusOne", true)]
    [InlineData(576, "TrellisSignBitDropped", false)]
    public void TrellisGateUp_MatchesCpuCodec(int K, string mutant, bool composite)
    {
        using var env = Env.Open(mutant);
        const int E = 6, ff = 21, topk = 3, T = 3, P = T * topk;
        const float beta = 6f, lb = 4f;
        var bank = MakeBank(E, 2 * ff, K, [4, 5, 6, 7, 8]);
        var x = Gauss(T * K, 1.0);
        var sel = new int[P]; for (int p = 0; p < P; p++) sel[p] = _rnd.Next(E);
        var want = new float[P * ff];
        for (int p = 0; p < P; p++)
        {
            var xt = x.AsSpan(p / topk * K, K);
            for (int j = 0; j < ff; j++)
                want[p * ff + j] = (float)Situ(Dot(DecodeRow(bank, sel[p], j), xt), Dot(DecodeRow(bank, sel[p], ff + j), xt), beta, lb);
        }
        nint dh = env.Alloc((long)P * ff * 2);
        env.K.MoeGateUp(env.Up(bank.Reg), env.Up(bank.Et), env.Up(bank.Lut), env.Up(Neutrino2TrellisHash.Map), env.UpH(x), env.Up(sel), 0, 0, dh, ff, K, topk, beta, lb, bank.CbNorm, 0, P, env.S, Cwt(env, bank, composite));
        Verdict($"trellis gate/up K={K} composite={composite}", mutant, want, env.DownH(dh, P * ff), TolF16);
    }

    [SkippableTheory]
    [InlineData(1152, "None", true)]
    [InlineData(1152, "None", false)]
    [InlineData(2304, "None", true)]
    [InlineData(576, "None", true)]
    [InlineData(1152, "TrellisRotationPlusOne", true)]
    [InlineData(1152, "TrellisRotationPlusOne", false)]
    [InlineData(1152, "TrellisSignBitDropped", true)]
    [InlineData(1152, "TrellisSignBitDropped", false)]
    [InlineData(1152, "TrellisWindowShifted", true)]
    [InlineData(1152, "TrellisAlphaNextRow", true)]
    public void TrellisDown_MatchesCpuCodec(int K, string mutant, bool composite)
    {
        using var env = Env.Open(mutant);
        const int E = 6, N = 19, topk = 3, T = 4, P = T * topk;
        var bank = MakeBank(E, N, K, [8, 4, 6, 5, 7]);
        var h = Gauss(P * K, 1.0);
        var sel = new int[P]; for (int p = 0; p < P; p++) sel[p] = _rnd.Next(E);
        var selw = Gauss(P, 0.5);
        var want = new float[T * N];
        for (int t = 0; t < T; t++)
            for (int m = 0; m < N; m++)
            {
                double acc = 0;
                for (int s = 0; s < topk; s++) { int p = t * topk + s; acc += selw[p] * Dot(DecodeRow(bank, sel[p], m), h.AsSpan(p * K, K)); }
                want[t * N + m] = (float)acc;
            }
        nint dy = env.Alloc((long)T * N * 2);
        env.K.MoeDown(env.Up(bank.Reg), env.Up(bank.Et), env.Up(bank.Lut), env.Up(Neutrino2TrellisHash.Map), env.UpH(h), env.Up(sel), env.UpH(selw), 0, 0, dy, N, K, topk, bank.CbNorm, 0, T, env.S, Cwt(env, bank, composite));
        Verdict($"trellis down K={K} composite={composite}", mutant, want, env.DownH(dy, T * N), TolF16);
    }

    // ───────────────────────────── tiered vocabulary ─────────────────────────────

    private sealed class Vocab
    {
        public const int C = 1152, K = 9, N1 = 21, N2 = 19, N3 = 15, N0 = 9, NV = N1 + N2 + N3 + N0, Vb = N1 + N2 + N3;
        public byte[] Q4 = [], S4 = [], Q3 = [], S3 = [], Al = []; public byte[] Tail = [];
        public sbyte[] Lut = []; public float Cb; public float[] Sg = [], Q = [];
    }

    private Vocab MakeVocab(int tailRate)
    {
        var v = new Vocab();
        const int C = Vocab.C;
        v.Q4 = Bytes(Vocab.N1 * C / 2); v.S4 = Halves(Vocab.N1 * (C / 128), 0.01f, 0.05f);
        v.Q3 = Bytes(Vocab.N2 * C * 3 / 8); v.S3 = Halves(Vocab.N2 * (C / 128), 0.01f, 0.05f);
        v.Tail = Bytes(Vocab.N3 * (C / 576) * 18 * tailRate); v.Al = Halves(Vocab.N3, 0.01f, 0.1f);
        v.Lut = new sbyte[4096]; for (int i = 0; i < 4096; i++) v.Lut[i] = (sbyte)_rnd.Next(-127, 128);
        v.Cb = Neutrino2Codecs.TrellisCodebookNorm(v.Lut);
        (v.Sg, v.Q) = MakeRot(C, Vocab.K);
        return v;
    }

    /// <summary>The stored (rotated-basis) row <paramref name="r"/> of tier 0 (nf4) / 1 (nf3) / 2 (trellis).</summary>
    private static float[] TierRow(Vocab v, int tier, int r, int tailRate)
    {
        const int C = Vocab.C;
        var w = new float[C];
        if (tier == 0) Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, v.Q4, v.S4, 4, 128, C, r, w);
        else if (tier == 1) Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, v.Q3, v.S3, 3, 128, C, r, w);
        else
        {
            int bb = 18 * tailRate, bpr = C / 576;
            float a = (float)BitConverter.ToHalf(v.Al, r * 2) * v.Cb;
            for (int b = 0; b < bpr; b++) Neutrino2Codecs.DecodeTrellisBlock(v.Tail.AsSpan((r * bpr + b) * bb, bb), tailRate, v.Lut, Neutrino2TrellisHash.Map, a, w.AsSpan(b * 576, 576));
        }
        return w;
    }

    [SkippableTheory]
    [InlineData(true, "None")]
    [InlineData(false, "None")]
    [InlineData(false, "NfLevelsSwapped")]
    [InlineData(false, "TrellisRotationPlusOne")]
    [InlineData(false, "TrellisSignBitDropped")]
    public void Embed_MatchesCpuCodec(bool norm, string mutant)
    {
        using var env = Env.Open(mutant);
        const int C = Vocab.C, NV = Vocab.NV;
        var v = MakeVocab(7);
        var t0 = Gauss(Vocab.N0 * C, 0.05);
        // tokens are dealt to tiers in a shuffled order, so tier and row lookups are both exercised
        var tier = new byte[NV]; var rowOf = new uint[NV];
        int[] order = Enumerable.Range(0, NV).OrderBy(_ => _rnd.Next()).ToArray();
        int[] counts = [Vocab.N1, Vocab.N2, Vocab.N3, Vocab.N0];
        for (int i = 0, tr = 0, r = 0; i < NV; i++, r++) { while (r == counts[tr]) { tr++; r = 0; } tier[order[i]] = (byte)tr; rowOf[order[i]] = (uint)r; }
        var gamma = new float[C]; for (int i = 0; i < C; i++) gamma[i] = (float)(0.5 + _rnd.NextDouble());
        const float eps = 1e-6f;
        int[] ids = Enumerable.Range(0, NV).ToArray();
        var want = new float[NV * C];
        for (int t = 0; t < NV; t++)
        {
            float[] w;
            if (tier[t] == 3) w = t0.AsSpan((int)rowOf[t] * C, C).ToArray();
            else { w = TierRow(v, tier[t], (int)rowOf[t], 7); Neutrino2Codecs.ApplyR51Inverse(w, v.Sg, v.Q, Vocab.K); }
            double inv = norm ? 1.0 / Math.Sqrt(Dot(w, w) / C + eps) : 1.0;
            for (int c = 0; c < C; c++) want[t * C + c] = (float)(w[c] * inv * (norm ? gamma[c] : 1.0));
        }
        var ep = new CudaNeutrino2Kernels.EmbedPtrs
        {
            Tier = env.Up(tier), RowOf = env.Up(rowOf), Q4 = env.Up(v.Q4), S4 = env.Up(v.S4), Q3 = env.Up(v.Q3), S3 = env.Up(v.S3), Tail = env.Up(v.Tail), TailAl = env.Up(v.Al), T0 = env.Up(t0),
        };
        nint dy = env.Alloc((long)NV * C * 2);
        env.K.Embed(in ep, env.Up(ids), env.Up(gamma), dy, env.Up(v.Sg), env.Up(v.Q), env.Up(v.Lut), env.Up(Neutrino2TrellisHash.Map), C, NV, eps, Vocab.K, v.Cb, norm, NV, env.S);
        Verdict($"embed norm={norm}", mutant, want, env.DownH(dy, NV * C), TolF16);
    }

    [SkippableTheory]
    [InlineData(1, "None")]
    [InlineData(7, "None")]
    [InlineData(7, "NfLevelsSwapped")]
    [InlineData(7, "TrellisRotationPlusOne")]
    [InlineData(7, "TrellisSignBitDropped")]
    [InlineData(7, "HeadPermutationDropped")]
    [InlineData(7, "R51SignsDropped")]
    public void Head_MatchesCpuCodec(int rows, string mutant)
    {
        using var env = Env.Open(mutant);
        const int C = Vocab.C, NV = Vocab.NV;
        var v = MakeVocab(8);
        var t0 = Gauss(Vocab.N0 * C, 0.05);
        var invPerm = Enumerable.Range(0, NV).OrderBy(_ => _rnd.Next()).Select(i => (uint)i).ToArray();   // token -> sorted position
        var x = Gauss(rows * C, 1.0);
        var want = new float[rows * NV];
        for (int tok = 0; tok < NV; tok++)
        {
            int p = (int)invPerm[tok];
            float[] w;
            if (p >= Vocab.Vb) w = t0.AsSpan((p - Vocab.Vb) * C, C).ToArray();
            else
            {
                w = p < Vocab.N1 ? TierRow(v, 0, p, 8) : p < Vocab.N1 + Vocab.N2 ? TierRow(v, 1, p - Vocab.N1, 8) : TierRow(v, 2, p - Vocab.N1 - Vocab.N2, 8);
                Neutrino2Codecs.ApplyR51Inverse(w, v.Sg, v.Q, Vocab.K);   // the row in the unrotated basis (Neutrino2Vocab.HeadRow): logit = row . h
            }
            for (int r = 0; r < rows; r++) want[r * NV + tok] = (float)Dot(w, x.AsSpan(r * C, C));
        }
        var hp = new CudaNeutrino2Kernels.HeadPtrs
        {
            T1q = env.Up(v.Q4), T1s = env.Up(v.S4), T2q = env.Up(v.Q3), T2s = env.Up(v.S3), T3 = env.Up(v.Tail), T3al = env.Up(v.Al), T0 = env.UpH(t0), InvPerm = env.Up(invPerm),
            N1 = Vocab.N1, N2 = Vocab.N2, N3 = Vocab.N3, Vb = Vocab.Vb,
        };
        // the host's sequence: rotate the hidden rows (forward r51), then the head over rotated + unrotated rows
        nint dx = env.UpH(x), dxr = env.Alloc((long)rows * C * 2), dy = env.Alloc((long)rows * NV * 4);
        env.K.R51(dx, env.Up(v.Sg), env.Up(v.Q), dxr, C, Vocab.K, false, rows, env.S);
        env.K.Head(in hp, env.Up(v.Lut), env.Up(Neutrino2TrellisHash.Map), dxr, dx, dy, NV, C, v.Cb, rows, env.S);
        // The rotated rows are stored F16 between the two kernels (one extra rounding of the input): the bound is the F16 one, not the F32 one.
        Verdict($"head rows={rows}", mutant, want, env.Down<float>(dy, rows * NV), TolF16);
        _ = TolF32;
    }
    /// <summary>
    /// The single-row (T = 1, topk 8) trellis kernels (#2542) against the general kernels: every output element equal BIT FOR BIT (not within a tolerance), for both K paths (2304 / 1152: 18 / 9 steps
    /// per lane), expert rates 4..8, row counts that are not multiples of the 8-row tile, the LoRA-delta / DoRA-table / delta-ordering variants and the trellis mutants (a mutant must change both paths the
    /// same way). The launch counter proves the single-row kernel actually ran: without it the comparison could be the general kernel against itself.
    /// </summary>
    [SkippableTheory]
    [InlineData(2304, 1152, 37, 29, "None", false, 0)]
    [InlineData(1152, 2304, 37, 29, "None", false, 0)]
    [InlineData(2304, 1152, 16, 8, "None", false, 0)]
    [InlineData(2304, 1152, 37, 29, "None", true, 0)]
    [InlineData(2304, 1152, 37, 29, "None", true, 1)]
    [InlineData(2304, 1152, 37, 29, "TrellisRotationPlusOne", false, 0)]
    [InlineData(2304, 1152, 37, 29, "TrellisSignBitDropped", false, 0)]
    [InlineData(2304, 1152, 37, 29, "TrellisAlphaNextRow", false, 0)]
    [InlineData(2304, 1152, 70, 240, "None", false, 0)]   // more than 448 (= 28 SMs x 16 warps) gate/up items and more than 28 down tiles: the persistent loops iterate
    [InlineData(2304, 1152, 37, 29, "None", false, 2)]   // lmut 2: the down kernels' slot-order probe (see below)
    public void TrellisSingleRow_IsBitIdenticalToTheGeneralKernels(int kGu, int kDn, int ff, int N, string mutant, bool adapters, int lmut)
    {
        // lmut 2 (not a kernel mutant: the kernels read only bit 0) builds a slot-order-sensitive down input: one expert, one activation row for every slot, routing weights that alternate sign and span
        // 13 binary orders, so the float chain over the slots rounds differently in any other order (half-rounded outputs differ in about a quarter of the elements); summing the slots in another order fails this.
        bool orderProbe = lmut == 2;
        using var env = Env.Open(mutant);
        const int E = 11, topk = 8, P = topk;
        const float beta = 6f, lb = 4f;
        var gu = MakeBank(E, 2 * ff, kGu, [4, 5, 6, 7, 8]);
        var dn = MakeBank(E, N, kDn, [8, 4, 6, 5, 7]);
        var x = Gauss(kGu, 1.0);
        var h = Gauss(P * kDn, 1.0);
        var sel = new int[P]; for (int p = 0; p < P; p++) sel[p] = _rnd.Next(E);
        var selw = Gauss(P, 0.5);
        if (orderProbe)
        {
            for (int p = 0; p < P; p++) { sel[p] = sel[0]; Array.Copy(h, 0, h, p * kDn, kDn); }
            selw = [1f, 0.000244f, -1f, 0.000122f, 1f, 0.00018f, -1f, 0.0003f];
        }
        nint dSel = env.Up(sel), dX = env.UpH(x), dH = env.UpH(h), dSelw = env.UpH(selw);
        nint gReg = env.Up(gu.Reg), gEt = env.Up(gu.Et), gLut = env.Up(gu.Lut), dReg = env.Up(dn.Reg), dEt = env.Up(dn.Et), dLut = env.Up(dn.Lut), tab = env.Up(Neutrino2TrellisHash.Map);
        nint ld = adapters ? env.UpH(Gauss(P * 2 * ff, 0.3)) : 0, gt = adapters ? env.UpH(Gauss(P * 2 * ff, 0.2).Select(v => 1f + v).ToArray()) : 0;
        nint ldn = adapters ? env.UpH(Gauss(P * N, 0.3)) : 0, gtn = adapters ? env.UpH(Gauss(P * N, 0.2).Select(v => 1f + v).ToArray()) : 0;
        nint hg = env.Alloc((long)P * ff * 2), hs = env.Alloc((long)P * ff * 2), yg = env.Alloc((long)N * 2), ys = env.Alloc((long)N * 2);
        env.K.SingleRowTrellis = false;
        env.K.MoeGateUp(gReg, gEt, gLut, tab, dX, dSel, ld, gt, hg, ff, kGu, topk, beta, lb, gu.CbNorm, lmut, P, env.S);
        env.K.MoeDown(dReg, dEt, dLut, tab, dH, dSel, dSelw, ldn, gtn, yg, N, kDn, topk, dn.CbNorm, lmut, 1, env.S);
        long before = env.K.SingleRowLaunches;
        env.K.SingleRowTrellis = true;
        env.K.MoeGateUp(gReg, gEt, gLut, tab, dX, dSel, ld, gt, hs, ff, kGu, topk, beta, lb, gu.CbNorm, lmut, P, env.S);
        env.K.MoeDown(dReg, dEt, dLut, tab, dH, dSel, dSelw, ldn, gtn, ys, N, kDn, topk, dn.CbNorm, lmut, 1, env.S);
        Skip.If(env.K.SingleRowLaunches == before && !Has(env), "the device cannot give a block the single-row kernels' shared memory");
        Assert.Equal(before + 2, env.K.SingleRowLaunches);
        Assert.Equal(env.Down<ushort>(hg, P * ff), env.Down<ushort>(hs, P * ff));
        Assert.Equal(env.Down<ushort>(yg, N), env.Down<ushort>(ys, N));
        _out.WriteLine($"single-row trellis K {kGu}/{kDn} ff {ff} N {N} [{mutant}] adapters {adapters} lmut {lmut}: bit-identical");
    }

    private static bool Has(Env env) => env.K.SingleRowAvailable;
}
