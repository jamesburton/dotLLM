using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vision;

/// <summary>
/// Op-level parity of the Qwen3-VL Vulkan ViT kernels (<c>qvl_*</c>, issue #2073) against double-precision references written independently of the shaders, on the F16-activation
/// arm (the default). Each kernel that carries a TEST-MUTANT specialization (adjacent-pair rope, raster token order, half-pixel position embeddings, erf-GELU, attention scale 1/8) is
/// also run mutated to prove the check can fail.
/// </summary>
[Collection(GpuCollection.Name)]
public sealed unsafe class BonsaiVulkanVisionKernelTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly VulkanDevice? _dev;
    private readonly string _spv = ResolveSpvDir();
    private readonly Random _rnd = new(2073);

    public BonsaiVulkanVisionKernelTests(ITestOutputHelper output)
    {
        _output = output;
        if (Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") != "1" && VulkanDevice.IsAvailable()) _dev = VulkanDevice.Create();
    }

    public void Dispose() => _dev?.Dispose();

    internal static string ResolveSpvDir()
    {
        foreach (var cand in new[] { Path.Combine(AppContext.BaseDirectory, "spv"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv") })
        {
            string full = Path.GetFullPath(cand);
            if (Directory.Exists(full) && Directory.GetFiles(full, "qvl_*.spv").Length > 0) return full;
        }
        return Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "spv"));
    }

    private VulkanDevice Dev { get { Skip.If(_dev is null, "No Vulkan device"); return _dev!; } }

    private OlalaKernel K(string name, int buffers, int pushWords, params uint[] spec) => new(Dev, _spv, name, buffers, pushWords, spec);

    private VulkanDevice.Buffer UpBytes(byte[] a) { var b = Dev.AllocateDeviceLocal(Math.Max(256, (a.Length + 3L) / 4 * 4)); Dev.Upload(a.Length % 4 == 0 ? a : a.Concat(new byte[4 - a.Length % 4]).ToArray(), b); return b; }
    private VulkanDevice.Buffer UpF32(float[] a) => UpBytes(MemoryMarshal.AsBytes(a.AsSpan()).ToArray());
    private VulkanDevice.Buffer UpU16(ushort[] a) => UpBytes(MemoryMarshal.AsBytes(a.AsSpan()).ToArray());
    private VulkanDevice.Buffer Zero(long bytes) { var b = Dev.AllocateDeviceLocal(Math.Max(256, bytes)); Dev.FillBufferSynchronous(b, 0); return b; }
    private VulkanDevice.Buffer Dummy() => Zero(256);

    private ushort[] DownU16(VulkanDevice.Buffer b, int n)
    {
        var raw = new float[(n + 1) / 2];
        Dev.Download(b, raw);
        return MemoryMarshal.Cast<float, ushort>(raw.AsSpan()).Slice(0, n).ToArray();
    }

    private static ushort H(float f) => BitConverter.HalfToUInt16Bits((Half)f);
    private static float FromH(ushort u) => (float)BitConverter.UInt16BitsToHalf(u);
    private static float RoundH(float f) => (float)(Half)f;
    private static ushort Bf(float f) { uint b = BitConverter.SingleToUInt32Bits(f); b += 0x7fffu + ((b >> 16) & 1u); return (ushort)(b >> 16); }
    private static float FromBf(ushort u) => BitConverter.UInt32BitsToSingle((uint)u << 16);
    private static uint F(float f) => BitConverter.SingleToUInt32Bits(f);

    private float[] Rand(int n, float s = 1f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(_rnd.NextDouble() * 2 - 1) * s; return a; }
    private float[] RandH(int n, float s = 1f) => Rand(n, s).Select(RoundH).ToArray();

    private void Dispatch(OlalaKernel k, ReadOnlySpan<uint> push, uint gx, uint gy, uint gz, params VulkanDevice.Buffer[] bufs)
    {
        using var sub = Dev.CreateSubmitContext();
        sub.Begin();
        KernelSupport.HostToComputeBarrier(sub.CommandBuffer);
        k.Record(sub.CommandBuffer, bufs, push, gx, gy, gz);
        sub.SubmitAndWait();
        k.Dispose();
    }

    /// <summary>Worst |got - want| / (1 + |want|).</summary>
    private static double Worst(float[] want, float[] got)
    {
        double worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            double d = double.IsNaN(got[i]) ? 1e9 : Math.Abs(want[i] - got[i]) / (1.0 + Math.Abs(want[i]));
            worst = Math.Max(worst, d);
        }
        return worst;
    }

    private void Check(string what, float[] want, float[] got, double tol)
    {
        double w = Worst(want, got);
        _output.WriteLine($"{what}: worst normalised error {w:E2}");
        Assert.True(w < tol, $"{what}: worst normalised error {w:E3} >= {tol}");
    }

    /// <summary>The mutant must be visibly wrong: its error is more than <paramref name="factor"/> times the gate.</summary>
    private void CheckKilled(string what, float[] want, float[] got, double tol, double factor = 10)
    {
        double w = Worst(want, got);
        _output.WriteLine($"MUTANT {what}: worst normalised error {w:E2} (gate {tol:E1})");
        Assert.True(w > tol * factor, $"mutant '{what}' survived: error {w:E3} is within {factor}x of the gate {tol}");
    }

    private static double GeluTanh(double x) => 0.5 * x * (1 + Math.Tanh(0.79788456080286535588 * x * (1 + 0.044715 * x * x)));
    private static double Erf(double x)
    {
        double z = Math.Abs(x), t = 1.0 / (1.0 + 0.5 * z);
        double r = t * Math.Exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
        return x >= 0 ? 1 - r : r - 1;
    }
    private static double GeluErf(double x) => 0.5 * x * (1 + Erf(x / Math.Sqrt(2)));

    // ───────────── LayerNorm (1152 wide) ─────────────

    [SkippableFact]
    public void LayerNorm1152_MatchesReference()
    {
        const int N = 1152; int rows = 5; float eps = 1e-6f;
        var x = RandH(rows * N, 4f); for (int i = 0; i < x.Length; i++) x[i] = RoundH(x[i] + 1.5f);
        var g = Rand(N); var b = Rand(N);
        var want = new float[rows * N];
        for (int r = 0; r < rows; r++)
        {
            double mean = 0; for (int i = 0; i < N; i++) mean += x[r * N + i]; mean /= N;
            double var = 0; for (int i = 0; i < N; i++) { double d = x[r * N + i] - mean; var += d * d; } var /= N;
            for (int i = 0; i < N; i++) want[r * N + i] = (float)((x[r * N + i] - mean) / Math.Sqrt(var + eps) * g[i] + b[i]);
        }
        var y = Zero(rows * N * 2L);
        Dispatch(K("qvl_layernorm_f16act", 4, 2), [(uint)rows, F(eps)], (uint)rows, 1, 1, UpU16(x.Select(H).ToArray()), UpF32(g), UpF32(b), y);
        Check("layernorm 1152", want, DownU16(y, rows * N).Select(FromH).ToArray(), 2e-3);
    }

    // ───────────── GEMM: Q8_0 (K = 1152) and F16 weights at K = 4304 ─────────────

    private byte[] QuantQ8(float[] w, int M, int Kd, out float[] deq)
    {
        var q = new byte[(int)Dequantize.RowByteSize(Kd, QuantizationType.Q8_0) * M];
        Quantize.FromFloat32(w, M * Kd, QuantizationType.Q8_0, q);
        deq = new float[M * Kd]; var row = new float[Kd];
        long rb = Dequantize.RowByteSize(Kd, QuantizationType.Q8_0);
        fixed (byte* p = q)
            for (int m = 0; m < M; m++) { Dequantize.ToFloat32((nint)p + (nint)(m * rb), Kd, QuantizationType.Q8_0, row); row.CopyTo(deq, m * Kd); }
        return q;
    }

    private (float[] Want, float[] Got) RunGemm(uint wt, uint epi, int M, int Kd, int T, double actScale = 2.0, uint? refEpi = null)
    {
        float[] wd; byte[] wbytes;
        var w = Rand(M * Kd, 0.7f);
        if (wt == 0) wbytes = QuantQ8(w, M, Kd, out wd);
        else { wd = w.Select(RoundH).ToArray(); wbytes = MemoryMarshal.AsBytes(wd.Select(H).ToArray().AsSpan()).ToArray(); }
        var x = RandH(T * Kd, (float)actScale); var bias = Rand(M); var y0 = RandH(T * M, 3f);
        var want = new float[T * M];
        for (int t = 0; t < T; t++)
            for (int m = 0; m < M; m++)
            {
                double s = bias[m]; for (int k = 0; k < Kd; k++) s += (double)wd[m * Kd + k] * x[t * Kd + k];
                uint re = refEpi ?? epi;
                if (re == 1) s = GeluTanh(s); else if (re == 6) s = GeluErf(s); else if (re == 2) s += y0[t * M + m];
                want[t * M + m] = (float)s;
            }
        var yBuf = epi == 2 ? UpU16(y0.Select(H).ToArray()) : Zero(T * M * 2L);
        var hBuf = Zero(T * M * 2L);
        Dispatch(K("qvl_gemm_f16act", 5, 3, epi, wt), [(uint)M, (uint)Kd, (uint)T], (uint)((M + 63) / 64), (uint)((T + 63) / 64), 1,
            UpBytes(wbytes), UpU16(x.Select(H).ToArray()), epi == 5 ? Dummy() : yBuf, UpF32(bias), epi == 5 ? hBuf : Dummy());
        return (want, DownU16(epi == 5 ? hBuf : yBuf, T * M).Select(FromH).ToArray());
    }

    [SkippableTheory]
    [InlineData(0u, 0u)] [InlineData(0u, 1u)] [InlineData(0u, 2u)] [InlineData(0u, 5u)]
    [InlineData(1u, 0u)] [InlineData(1u, 1u)] [InlineData(1u, 2u)] [InlineData(1u, 5u)]
    public void Gemm_MatchesReference(uint wt, uint epi)
    {
        // wt 0: Q8_0 at K = 1152 (36 blocks); wt 1: F16 weights at K = 4304 (134.5 blocks: the tail is masked). T = 70 has a tile tail.
        int Kd = wt == 0 ? 1152 : 4304, M = 192, T = 70;
        var (want, got) = RunGemm(wt, epi, M, Kd, T);
        Check($"gemm wt {wt} epi {epi} K {Kd}", want, got, epi == 5 ? 1.5e-3 : 3e-3);
    }

    [SkippableFact]
    public void Gemm_ErfGeluMutantIsDetected()
    {
        // the EPI 6 (erf) kernel against the tanh reference must be visibly wrong; EPI 1 against it must pass (Gemm_MatchesReference)
        double gap = 0; for (double v = -6; v <= 6; v += 0.01) gap = Math.Max(gap, Math.Abs(GeluErf(v) - GeluTanh(v)));
        _output.WriteLine($"max |gelu_erf - gelu_tanh| over [-6,6] = {gap:E2}");
        var (want, got) = RunGemm(1, 6, 192, 4304, 70, actScale: 1.0, refEpi: 1);
        var worst = Worst(want, got);
        _output.WriteLine($"erf kernel vs tanh reference worst {worst:E2}");
        // SURVIVOR BY CONSTRUCTION: the two GELU forms differ by at most ~4.7e-4 absolute, below the F16-activation noise (3e-3 gate). The kernel-level check can only confirm that
        // the EPI 6 kernel really computes erf (its deviation from the tanh reference equals the analytic gap) while EPI 1 stays within the gate (Gemm_MatchesReference).
        Assert.InRange(worst, gap * 0.5, gap * 2.0);
    }

    // ───────────── vision RoPE: pairs (i, i + 36), rows rotate the first 18 pairs, columns the next 18 ─────────────

    private (float[] Want, float[] Mutant, float[] Got) RunRope(uint adj, int n)
    {
        var qkv = RandH(n * 3456, 2f);
        var tab = new ushort[n * 72];
        for (int t = 0; t < n; t++)
            for (int i = 0; i < 18; i++)
            {
                double ay = _rnd.NextDouble() * 6.28, ax = _rnd.NextDouble() * 6.28;   // distinct row and column angles
                tab[t * 72 + i] = H((float)Math.Cos(ay)); tab[t * 72 + 18 + i] = H((float)Math.Sin(ay));
                tab[t * 72 + 36 + i] = H((float)Math.Cos(ax)); tab[t * 72 + 54 + i] = H((float)Math.Sin(ax));
            }
        float[] Reference(bool adjacent)
        {
            var o = (float[])qkv.Clone();
            for (int t = 0; t < n; t++)
                for (int which = 0; which < 2; which++)
                    for (int h = 0; h < 16; h++)
                        for (int ic = 0; ic < 36; ic++)
                        {
                            int bse = t * 72 + (ic < 18 ? 0 : 36) + ic % 18;
                            double c = FromH(tab[bse]), s = FromH(tab[bse + 18]);
                            int o0 = t * 3456 + which * 1152 + h * 72 + (adjacent ? 2 * ic : ic), o1 = t * 3456 + which * 1152 + h * 72 + (adjacent ? 2 * ic + 1 : ic + 36);
                            double x0 = qkv[o0], x1 = qkv[o1];
                            o[o0] = (float)(x0 * c - x1 * s); o[o1] = (float)(x0 * s + x1 * c);
                        }
            return o;
        }
        var buf = UpU16(qkv.Select(H).ToArray());
        Dispatch(K("qvl_rope_f16act", 2, 1, adj), [(uint)n], (uint)n, 1, 1, buf, UpU16(tab));
        return (Reference(false), Reference(true), DownU16(buf, n * 3456).Select(FromH).ToArray());
    }

    [SkippableFact]
    public void Rope_PairsIAndIPlus36_MatchReference_AndAdjacentMutantIsDetected()
    {
        var (want, adjacent, got) = RunRope(0, 37);
        Check("rope (i, i+36)", want, got, 2e-3);
        // V (the third of the row) must be untouched
        for (int t = 0; t < 37; t++) for (int c = 2304; c < 3456; c++) Assert.Equal(want[t * 3456 + c], got[t * 3456 + c]);
        CheckKilled("rope reference with adjacent pairs vs the (i, i+36) kernel", adjacent, got, 2e-3);
    }

    // ───────────── attention: head 72, fused QKV rows, scale 1/sqrt(72) ─────────────

    private float[] RefAttention(float[] qkv, int npos, double scale)
    {
        var o = new float[npos * 1152];
        for (int h = 0; h < 16; h++)
            for (int i = 0; i < npos; i++)
            {
                var s = new double[npos]; double mx = double.NegativeInfinity;
                for (int j = 0; j < npos; j++)
                {
                    double d = 0; for (int c = 0; c < 72; c++) d += (double)qkv[i * 3456 + h * 72 + c] * qkv[j * 3456 + 1152 + h * 72 + c];
                    s[j] = d * scale; mx = Math.Max(mx, s[j]);
                }
                double sum = 0; for (int j = 0; j < npos; j++) { s[j] = Math.Exp(s[j] - mx); sum += s[j]; }
                for (int c = 0; c < 72; c++) { double a = 0; for (int j = 0; j < npos; j++) a += s[j] * qkv[j * 3456 + 2304 + h * 72 + c]; o[i * 1152 + h * 72 + c] = (float)(a / sum); }
            }
        return o;
    }

    [SkippableTheory]
    [InlineData(53, 0)]     // one dispatch, a key tail of 11 and a query tail of 5
    [InlineData(150, 48)]   // the same sequence in two dispatches (qStart 48): the chunked path of a long image
    public void Attention_Head72_MatchesReference(int npos, int split)
    {
        var qkv = RandH(npos * 3456, 3f);
        float scale = 1.0f / MathF.Sqrt(72f);
        var want = RefAttention(qkv, npos, scale);
        var o = Zero(npos * 1152 * 2L);
        var kern = K("qvl_attn_f16act", 2, 3);
        var bq = UpU16(qkv.Select(H).ToArray());
        if (split == 0) Dispatch(kern, [(uint)npos, 0u, F(scale)], (uint)((npos + 15) / 16), 16, 1, bq, o);
        else
        {
            using var sub = Dev.CreateSubmitContext();
            sub.Begin();
            KernelSupport.HostToComputeBarrier(sub.CommandBuffer);
            kern.Record(sub.CommandBuffer, [bq, o], [(uint)npos, 0u, F(scale)], (uint)(split / 16), 16, 1);
            kern.Record(sub.CommandBuffer, [bq, o], [(uint)npos, (uint)split, F(scale)], (uint)((npos - split + 15) / 16), 16, 1);
            sub.SubmitAndWait();
            kern.Dispose();
        }
        var got = DownU16(o, npos * 1152).Select(FromH).ToArray();
        Check($"attention head 72 npos {npos} split {split}", want, got, 3e-3);
        CheckKilled("attention scale 1/8 reference vs the 1/sqrt(72) kernel", RefAttention(qkv, npos, 0.125), got, 3e-3, factor: 5);
    }

    // ───────────── patch embedding: merge-block token order, folded kernel, align_corners position embeddings ─────────────

    private (float[] Want, float[] Raster, float[] HalfPixel, float[] Got) RunPatch(uint wt, uint raster, uint half, int gw, int gh)
    {
        const int E = 1152, Kd = 768, ns = 48;
        int n = gw * gh, W = gw * 16, Hh = gh * 16;
        float Round(float f) => wt == 0 ? f : wt == 1 ? RoundH(f) : FromBf(Bf(f));
        var w = Rand(E * Kd, 0.05f).Select(Round).ToArray();
        var pos = Rand(ns * ns * E, 1f).Select(Round).ToArray();
        var bias = Rand(E, 0.3f);
        var pix = Rand(W * Hh * 3, 1f).Select(RoundH).ToArray();
        float[] Ref(bool rasterOrder, bool halfPixel)
        {
            var o = new float[n * E];
            int mw = gw / 2;
            float sf0 = (float)gw / ns, sf1 = (float)gh / ns, off = 0.5f;
            if (!halfPixel) { off = 0f; if (gw > 1) sf0 = (float)(gw - 1) / (ns - 1); if (gh > 1) sf1 = (float)(gh - 1) / (ns - 1); }
            for (int t = 0; t < n; t++)
            {
                int px, py;
                if (rasterOrder) { px = t % gw; py = t / gw; }
                else { int blk = t / 4, inner = t % 4; px = (blk % mw) * 2 + (inner & 1); py = (blk / mw) * 2 + (inner >> 1); }
                float fy = (py + off) / sf1 - off, fx = (px + off) / sf0 - off;
                int y0 = Math.Clamp((int)MathF.Floor(fy), 0, ns - 1), y1 = Math.Clamp((int)MathF.Floor(fy) + 1, 0, ns - 1);
                int x0 = Math.Clamp((int)MathF.Floor(fx), 0, ns - 1), x1 = Math.Clamp((int)MathF.Floor(fx) + 1, 0, ns - 1);
                double dy = Math.Clamp(fy - y0, 0f, 1f), dx = Math.Clamp(fx - x0, 0f, 1f);
                for (int c = 0; c < E; c++)
                {
                    double acc = bias[c];
                    for (int ch = 0; ch < 3; ch++)
                        for (int ky = 0; ky < 16; ky++)
                            for (int kx = 0; kx < 16; kx++)
                                acc += (double)w[c * Kd + (ch * 16 + ky) * 16 + kx] * pix[((py * 16 + ky) * W + px * 16 + kx) * 3 + ch];
                    acc += pos[(y0 * ns + x0) * E + c] * (1 - dx) * (1 - dy) + pos[(y0 * ns + x1) * E + c] * dx * (1 - dy) + pos[(y1 * ns + x0) * E + c] * (1 - dx) * dy + pos[(y1 * ns + x1) * E + c] * dx * dy;
                    o[t * E + c] = (float)acc;
                }
            }
            return o;
        }
        byte[] Pack(float[] a) => wt == 0 ? MemoryMarshal.AsBytes(a.AsSpan()).ToArray()
            : MemoryMarshal.AsBytes((wt == 1 ? a.Select(H) : a.Select(Bf)).ToArray().AsSpan()).ToArray();
        var x = Zero((long)n * E * 2);
        Dispatch(K("qvl_patch_embd_f16act", 5, 5, wt, raster, half), [(uint)gw, (uint)gh, (uint)W, (uint)ns, (uint)n], (uint)(E / 64), (uint)((n + 63) / 64), 1,
            UpU16(pix.Select(H).ToArray()), UpBytes(Pack(w)), UpBytes(Pack(pos)), x, UpF32(bias));
        return (Ref(false, false), Ref(true, false), Ref(false, true), DownU16(x, n * E).Select(FromH).ToArray());
    }

    [SkippableTheory]
    [InlineData(2u, 6, 4)]    // BF16 tables (the default), a non-square grid with position interpolation
    [InlineData(0u, 4, 6)]    // F32 tables
    [InlineData(1u, 8, 6)]    // F16 tables
    public void PatchEmbd_TokenOrderAndAlignCorners_MatchReference(uint wt, int gw, int gh)
    {
        var (want, raster, halfPixel, got) = RunPatch(wt, 0, 0, gw, gh);
        Check($"patch_embd wt {wt} grid {gw}x{gh}", want, got, 3e-3);
        CheckKilled("raster token order reference vs merge-block kernel", raster, got, 3e-3);
        CheckKilled("half-pixel position reference vs align_corners kernel", halfPixel, got, 3e-3, factor: 3);
    }

    [SkippableFact]
    public void PatchEmbd_MutantSpecializations_AreDetectedByTheReference()
    {
        var (want, _, _, gotRaster) = RunPatch(2, 1, 0, 6, 4);
        CheckKilled("RASTER=1 kernel vs the merge-block reference", want, gotRaster, 3e-3);
        var (want2, _, _, gotHalf) = RunPatch(2, 0, 1, 6, 4);
        CheckKilled("HALF=1 kernel vs the align_corners reference", want2, gotHalf, 3e-3, factor: 3);
    }
}
