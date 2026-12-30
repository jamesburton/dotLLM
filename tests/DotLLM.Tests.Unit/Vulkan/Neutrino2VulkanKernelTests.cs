using System.Runtime.InteropServices;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Neutrino2;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Per-kernel parity of the Neutrino-2 Vulkan decoders (#2509) against <see cref="Neutrino2Codecs"/> on SYNTHETIC blocks (random codes and scales, no model weights, so CI exercises them wherever a Vulkan device
/// and <c>DOTLLM_GPU_TESTS=1</c> exist). Every kernel has mutant arms: a deliberately wrong shader (<see cref="Neutrino2ShaderMutants"/>, compiled from an edited copy of the source) must exceed the tolerance the
/// real shader meets. The F32-activation shader twins run so the comparison is not blurred by activation rounding.
/// </summary>
public unsafe sealed class Neutrino2VulkanKernelTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly VulkanDevice? _dev;
    private readonly Random _rnd = new(2509);
    public Neutrino2VulkanKernelTests(ITestOutputHelper output)
    {
        _out = output;
        if (Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1" && Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") != "1" && VulkanDevice.IsAvailable()) _dev = VulkanDevice.Create();
    }
    public void Dispose() => _dev?.Dispose();
    private VulkanDevice Dev { get { Skip.If(_dev is null, "needs DOTLLM_GPU_TESTS=1 and a Vulkan device"); return _dev!; } }

    private string SpvFor(string mutant)
    {
        _ = Dev;   // skip (no GPU gate / no device) BEFORE compiling any mutant
        if (mutant == "None") return Inkling2VulkanTests.SpvDir();
        Skip.IfNot(Neutrino2ShaderMutants.Available, "glslc not available: mutant arms need it");
        return Neutrino2ShaderMutants.ByName(mutant);
    }

    private static uint F(float f) => BitConverter.SingleToUInt32Bits(f);
    private float[] Rand(int n, float s = 1f) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(_rnd.NextDouble() * 2 - 1) * s; return a; }
    private byte[] Bytes(int n) { var b = new byte[n]; _rnd.NextBytes(b); return b; }
    private byte[] Halves(int n, float lo, float hi) { var b = new byte[n * 2]; for (int i = 0; i < n; i++) BitConverter.TryWriteBytes(b.AsSpan(i * 2), (Half)(lo + (float)_rnd.NextDouble() * (hi - lo))); return b; }
    private VulkanDevice.Buffer Up(byte[] a) { var b = Dev.AllocateDeviceLocal(Math.Max(16, (a.Length + 3L) / 4 * 4)); Dev.Upload(a.Length % 4 == 0 ? a : a.Concat(new byte[4 - a.Length % 4]).ToArray(), b); return b; }
    private VulkanDevice.Buffer UpF(float[] a) { var b = Dev.AllocateDeviceLocal(Math.Max(16, a.Length * 4L)); Dev.Upload(a, b); return b; }
    private VulkanDevice.Buffer Zero(long bytes) { var b = Dev.AllocateDeviceLocal(Math.Max(16, (bytes + 3) / 4 * 4)); Dev.FillBufferSynchronous(b, 0); return b; }
    private float[] Down(VulkanDevice.Buffer b, int n) { var r = new float[n]; Dev.Download(b, r); return r; }

    private void Dispatch(string spv, string name, int buffers, uint[] push, uint[] spec, uint gx, uint gy, uint gz, params VulkanDevice.Buffer[] bufs)
    {
        using var k = new OlalaKernel(Dev, spv, name, buffers, push.Length, spec);
        using var sub = Dev.CreateSubmitContext();
        sub.Begin();
        KernelSupport.HostToComputeBarrier(sub.CommandBuffer);
        k.Record(sub.CommandBuffer, bufs, push, gx, gy, gz);
        KernelSupport.ComputeToComputeBarrier(sub.CommandBuffer);
        sub.SubmitAndWait();
    }

    /// <summary>The worst |want - got| / (1 + |want|); the real shader must stay under <paramref name="tol"/>, a mutant must exceed it.</summary>
    private void Verdict(string what, string mutant, float[] want, float[] got, double tol)
    {
        double worst = 0; int at = 0;
        for (int i = 0; i < want.Length; i++)
        {
            double d = double.IsNaN(got[i]) ? 1e9 : Math.Abs(want[i] - got[i]) / (1.0 + Math.Abs(want[i]));
            if (d > worst) { worst = d; at = i; }
        }
        _out.WriteLine($"{what} [{mutant}]: worst normalised error {worst:E2} at {at} (want {want[at]}, got {got[at]})");
        if (mutant == "None") Assert.True(worst < tol, $"{what}: worst normalised error {worst:E3} at {at} >= {tol}");
        else Assert.True(worst > 10 * tol, $"MUTANT {mutant} SURVIVED {what}: worst normalised error {worst:E3} is within {10 * tol}");
    }

    // ───────────────────────────── nf (attention projections, vocabulary tiers) ─────────────────────────────

    [SkippableTheory]
    [InlineData("None", 4, 1)]
    [InlineData("None", 4, 3)]
    [InlineData("None", 5, 1)]
    [InlineData("None", 5, 3)]
    [InlineData("NfLevelsSwapped", 4, 3)]
    [InlineData("NfLevelsSwapped", 5, 3)]
    public void NfGemv_MatchesCodecs(string mutant, int bits, int T)
    {
        int M = 7, K = 384, group = bits == 4 ? 128 : 64;
        var q = Bytes(M * K * bits / 8);
        var sc = Halves(M * (K / group), 0.05f, 2f);
        var x = Rand(T * K);
        var want = new float[T * M];
        var w = new float[K];
        for (int m = 0; m < M; m++)
        {
            Neutrino2Codecs.DecodeNfRow(Neutrino2Flavor.Server, q, sc, bits, group, K, m, w);
            for (int t = 0; t < T; t++) want[t * M + m] = (float)Dot(w, x.AsSpan(t * K, K));
        }
        string spv = SpvFor(mutant);
        int nc = T == 1 ? 1 : 8;
        var y = Zero(T * M * 4L);
        Dispatch(spv, "n2_nf_gemv_f32act", 6, [(uint)M, (uint)K, (uint)T, 0u], [(uint)nc, (uint)bits, 0u], (uint)M, 1, (uint)((T + nc - 1) / nc),
            Up(q), UpF(x), y, Up(sc), Zero(16), Zero(16));
        Verdict($"nf{bits} gemv T={T}", mutant, want, Down(y, T * M), 3e-5);
    }

    // ───────────────────────────── q8_g64 (router, loop gates) ─────────────────────────────

    [SkippableTheory]
    [InlineData("None", 1)]
    [InlineData("None", 3)]
    [InlineData("Q8G64WrongScaleIndex", 3)]
    public void Q8G64Gemv_MatchesDefinition(string mutant, int T)
    {
        int M = 6, K = 256;
        var codes = Bytes(M * K);
        var sc = Halves(M * K / 64, 0.01f, 0.5f);
        var blob = codes.Concat(sc).ToArray();
        var x = Rand(T * K);
        var want = new float[T * M];
        for (int m = 0; m < M; m++)
            for (int t = 0; t < T; t++)
            {
                double acc = 0;
                for (int k = 0; k < K; k++) acc += (double)((codes[m * K + k] - 128) * (float)BitConverter.ToHalf(sc, ((m * K + k) / 64) * 2)) * x[t * K + k];   // the documented q8_g64 definition: w = (q - 128) * scale[i / 64]
                want[t * M + m] = (float)acc;
            }
        string spv = SpvFor(mutant);
        int nc = T == 1 ? 1 : 8;
        var y = Zero(T * M * 4L);
        Dispatch(spv, "olala_gemv_q8g64_f32act", 5, [(uint)M, (uint)K, (uint)T, 0u], [(uint)nc, 0u, 0u], (uint)M, 1, (uint)((T + nc - 1) / nc),
            Up(blob), UpF(x), y, Zero(16), Zero(16));
        Verdict($"q8_g64 gemv T={T}", mutant, want, Down(y, T * M), 3e-5);
    }

    // ───────────────────────────── r51 rotation ─────────────────────────────

    [SkippableTheory]
    [InlineData("None", false)]
    [InlineData("None", true)]
    [InlineData("R51SignsDropped", false)]
    public void R51_MatchesCodecs(string mutant, bool inverse)
    {
        int n = 2304, k = 9, rows = 3;
        var sg = Enumerable.Range(0, n).Select(_ => _rnd.Next(2) == 0 ? -1f : 1f).ToArray();
        var Q = Rand(k * k);
        var x = Rand(rows * n);
        var want = new float[rows * n];
        for (int r = 0; r < rows; r++)
        {
            var row = x.AsSpan(r * n, n).ToArray();
            if (inverse) Neutrino2Codecs.ApplyR51Inverse(row, sg, Q, k); else Neutrino2Codecs.ApplyR51(row, sg, Q, k);
            row.CopyTo(want, r * n);
        }
        string spv = SpvFor(mutant);
        var y = Zero(rows * n * 4L);
        Dispatch(spv, "n2_r51_f32act", 4, [(uint)n, (uint)k, 0u, 0u], [inverse ? 1u : 0u], (uint)rows, 1, 1, UpF(x), UpF(sg), UpF(Q), y);
        Verdict($"r51 {(inverse ? "inverse" : "forward")}", mutant, want, Down(y, rows * n), 3e-5);
    }

    // ───────────────────────────── trellis experts ─────────────────────────────

    private sealed class Bank
    {
        public byte[] Reg = []; public uint[] Et = []; public sbyte[] Lut = []; public float CbNorm; public int E, Rows, K;
        public float[] Alpha = [];
        public byte[][][] Rows_ = [];   // [expert][row] payload bytes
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
        b.Et = new uint[E * 2];
        b.Rows_ = new byte[E][][];
        for (int e = 0; e < E; e++)
        {
            int rate = rates[e % rates.Length], bb = 18 * rate;
            b.Et[e * 2] = (uint)reg.Count; b.Et[e * 2 + 1] = (uint)rate;
            b.Rows_[e] = new byte[rows][];
            for (int r = 0; r < rows; r++) { var p = Bytes(bpr * bb); b.Rows_[e][r] = p; reg.AddRange(p); }
        }
        b.Reg = reg.ToArray();
        return b;
    }

    private float[] DecodeRow(Bank b, int e, int row)
    {
        int rate = (int)b.Et[e * 2 + 1], bb = 18 * rate, bpr = b.K / 576;
        var w = new float[b.K];
        float a = b.Alpha[e * b.Rows + row] * b.CbNorm;
        for (int blk = 0; blk < bpr; blk++)
            Neutrino2Codecs.DecodeTrellisBlock(b.Rows_[e][row].AsSpan(blk * bb, bb), rate, b.Lut, Neutrino2TrellisHash.Map, a, w.AsSpan(blk * 576, 576));
        return w;
    }

    private static double Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b) { double s = 0; for (int i = 0; i < a.Length; i++) s += (double)a[i] * b[i]; return s; }

    private VulkanDevice.Buffer[] BankBuffers(Bank b) => [Up(b.Reg), default!, default!, default!, Up(MemoryMarshal.AsBytes(b.Et.AsSpan()).ToArray()), Up(MemoryMarshal.AsBytes(b.Lut.AsSpan()).ToArray()), Up(MemoryMarshal.AsBytes(Neutrino2TrellisHash.Map).ToArray())];

    [SkippableTheory]
    [InlineData("None")]
    [InlineData("TrellisRotationPlusOne")]
    [InlineData("TrellisSignBitDropped")]
    public void TrellisGateUp_MatchesCodecs(string mutant)
    {
        int E = 4, ff = 6, K = 1152, topk = 2, T = 3, P = T * topk;
        float beta = 3f, lb = 4f;
        var bank = MakeBank(E, 2 * ff, K, [4, 5, 7, 8]);
        var x = Rand(T * K);
        var sel = new uint[P]; for (int p = 0; p < P; p++) sel[p] = (uint)_rnd.Next(E);
        var want = new float[P * ff];
        for (int p = 0; p < P; p++)
            for (int j = 0; j < ff; j++)
            {
                var xt = x.AsSpan(p / topk * K, K);
                float g = (float)Dot(DecodeRow(bank, (int)sel[p], j), xt), u = (float)Dot(DecodeRow(bank, (int)sel[p], ff + j), xt);
                want[p * ff + j] = Inkling2Ops.Situ(g, u, beta, lb);
            }
        var bb = BankBuffers(bank);
        var y = Zero(P * ff * 4L);
        bb[1] = UpF(x); bb[2] = y; bb[3] = Up(MemoryMarshal.AsBytes(sel.AsSpan()).ToArray());
        Dispatch(SpvFor(mutant), "n2_moe_gate_up_f32act", 7, [(uint)ff, (uint)K, (uint)topk, F(beta), F(lb), F(bank.CbNorm)], [0u], (uint)ff, (uint)P, 1, bb);
        Verdict("trellis gate/up", mutant, want, Down(y, P * ff), 3e-5);
    }

    [SkippableTheory]
    [InlineData("None")]
    [InlineData("TrellisRotationPlusOne")]
    [InlineData("TrellisSignBitDropped")]
    public void TrellisDown_MatchesCodecs(string mutant)
    {
        int E = 4, N = 10, K = 576, topk = 3, T = 2, P = T * topk;
        var bank = MakeBank(E, N, K, [5, 6, 8, 4]);
        var x = Rand(P * K);
        var sel = new uint[P]; for (int p = 0; p < P; p++) sel[p] = (uint)_rnd.Next(E);
        var selw = Rand(P, 1f).Select(v => Math.Abs(v) + 0.1f).ToArray();
        var want = new float[T * N];
        for (int t = 0; t < T; t++)
            for (int m = 0; m < N; m++)
            {
                double acc = 0;
                for (int s = 0; s < topk; s++) { int p = t * topk + s; acc += selw[p] * Dot(DecodeRow(bank, (int)sel[p], m), x.AsSpan(p * K, K)); }
                want[t * N + m] = (float)acc;
            }
        var y = Zero(T * N * 4L);
        Dispatch(SpvFor(mutant), "n2_moe_down_f32act", 8, [(uint)N, (uint)K, (uint)topk, F(bank.CbNorm)], [0u], (uint)N, (uint)T, 1,
            Up(bank.Reg), UpF(x), y, Up(MemoryMarshal.AsBytes(sel.AsSpan()).ToArray()), UpF(selw), Up(MemoryMarshal.AsBytes(bank.Et.AsSpan()).ToArray()),
            Up(MemoryMarshal.AsBytes(bank.Lut.AsSpan()).ToArray()), Up(MemoryMarshal.AsBytes(Neutrino2TrellisHash.Map).ToArray()));
        Verdict("trellis down", mutant, want, Down(y, T * N), 3e-5);
    }
}
