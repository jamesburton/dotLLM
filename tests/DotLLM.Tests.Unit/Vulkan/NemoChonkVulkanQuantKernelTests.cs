using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Kernel-level tests of the nemochonk in-place K-quant / IQ-codebook / BF16 kernels (#2525, the unsloth UD files): the dense GEMV, the embedding gather and the
/// routed-expert up / down kernels (with their LoRA forms), per weight type, against a double-precision reference built from the CPU decoder
/// (<see cref="Dequantize.ToFloat32"/>, the F32-decoded control) of the SAME bytes the kernel reads.
/// Shapes are non-degenerate on purpose: K spans 3 to 16 super-blocks (so lanes take several strided chunks and blocks sit at every 4-byte phase), rows are not
/// the first row of the bank, several experts / tokens / slots, an input offset. The fixture is random valid blocks with a controlled scale (every code,
/// sub-scale, sign and codebook index random), so a wrong bit of the layout moves the result.
/// Prove the test can fail: the shader mutants KQ_MUT 1 (last chunk dropped) and 2 (quads swapped) must fail on the same inputs, and a reference built from the
/// neighbouring row (a row-addressing error) must differ from the correct one by far more than the gate.
/// </summary>
public sealed unsafe class NemoChonkVulkanQuantKernelTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanQuantKernelTests(ITestOutputHelper output) => _output = output;

    public static IEnumerable<object[]> DenseTypes() => VulkanNemoChonkTransformerModel.DenseTypes.Where(t => t != QuantizationType.Q8_0).Select(t => new object[] { t });
    public static IEnumerable<object[]> EmbeddingTypes() => VulkanNemoChonkTransformerModel.EmbeddingTypes.Where(t => t != QuantizationType.Q8_0).Select(t => new object[] { t });
    public static IEnumerable<object[]> ExpertTypes() => VulkanNemoChonkTransformerModel.ExpertTypes.Where(t => t is not (QuantizationType.Q8_0 or QuantizationType.MXFP4)).Select(t => new object[] { t });

    internal static string Name(QuantizationType qt) => qt.ToString().ToLowerInvariant();

    /// <summary>
    /// <paramref name="rows"/> rows of K elements of random valid <paramref name="qt"/> blocks: every payload byte random, then the fp16 super-block scale set so the
    /// decoded weights have an RMS of about <paramref name="rms"/> (and, for the types with a minimum, dmin = c * d with the c that centres the weights on zero).
    /// </summary>
    internal static byte[] RandomBank(QuantizationType qt, int rows, int K, int seed, float rms = 0.05f)
    {
        var rng = new Random(seed);
        long rowBytes = Dequantize.RowByteSize(K, qt);
        var w = new byte[rows * rowBytes];
        if (qt == QuantizationType.BF16)
        {
            for (int i = 0; i < rows * K; i++)
            {
                uint bits = BitConverter.SingleToUInt32Bits((float)((rng.NextDouble() * 2 - 1) * rms * 1.7));
                ushort b = (ushort)((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
                w[2 * i] = (byte)b; w[2 * i + 1] = (byte)(b >> 8);
            }
            return w;
        }
        rng.NextBytes(w);
        (int block, int dOff, int dminOff, float minRatio) = qt switch
        {
            QuantizationType.Q4_K => (144, 0, 2, 7.5f), QuantizationType.Q5_K => (176, 0, 2, 15.5f), QuantizationType.Q2_K => (84, 80, 82, 1.5f),
            QuantizationType.Q6_K => (210, 208, -1, 0f), QuantizationType.Q3_K => (110, 108, -1, 0f), QuantizationType.IQ4_XS => (136, 0, -1, 0f),
            QuantizationType.IQ3_XXS => (98, 0, -1, 0f), QuantizationType.IQ3_S => (110, 0, -1, 0f), QuantizationType.IQ2_XXS => (66, 0, -1, 0f),
            QuantizationType.IQ2_XS => (74, 0, -1, 0f), QuantizationType.IQ2_S => (82, 0, -1, 0f), QuantizationType.IQ1_S => (50, 0, -1, 0f),
            _ => throw new NotSupportedException(qt.ToString()),
        };
        Assert.Equal(block * (K / 256), rowBytes);
        void SetScales(float d)
        {
            for (long o = 0; o < w.Length; o += block)
            {
                BitConverter.TryWriteBytes(w.AsSpan((int)o + dOff, 2), (Half)d);
                if (dminOff >= 0) BitConverter.TryWriteBytes(w.AsSpan((int)o + dminOff, 2), (Half)(d * minRatio));
            }
        }
        SetScales(1f);
        var deq = new float[K];
        double ss = 0;
        fixed (byte* p = w)
            for (int r = 0; r < rows; r++)
            {
                Dequantize.ToFloat32((nint)(p + r * rowBytes), K, qt, deq);
                foreach (float v in deq) ss += (double)v * v;
            }
        SetScales((float)(rms / Math.Sqrt(ss / ((double)rows * K))));
        return w;
    }

    /// <summary>Row <paramref name="row"/> of a bank, decoded by the CPU decoder (the F32-decoded control).</summary>
    internal static float[] DecodeRow(byte[] bank, QuantizationType qt, int K, int row)
    {
        var deq = new float[K];
        long rowBytes = Dequantize.RowByteSize(K, qt);
        fixed (byte* p = bank) Dequantize.ToFloat32((nint)(p + row * rowBytes), K, qt, deq);
        return deq;
    }

    private sealed class Rig : IDisposable
    {
        public readonly VulkanDevice Device = VulkanDevice.Create();
        private readonly List<IDisposable> _owned = new();
        private Iq1Codebooks? _iq1; private Iq2Codebooks? _iq2; private Iq3Codebooks? _iq3;
        public VulkanDevice.Buffer Floats(ReadOnlySpan<float> data, int minFloats = 0)
        {
            int n = Math.Max(data.Length, minFloats);
            var b = Device.Allocate(Math.Max(16, n * 4L));
            _owned.Add(b);
            var init = new float[n]; data.CopyTo(init);
            Device.Upload(init, b);
            return b;
        }
        public VulkanDevice.Buffer Words(ReadOnlySpan<uint> data)
        {
            var f = new float[data.Length];
            for (int i = 0; i < data.Length; i++) f[i] = BitConverter.UInt32BitsToSingle(data[i]);
            return Floats(f);
        }
        /// <summary>The bank's bytes exactly as stored (the buffer is not padded past the last whole word the bytes need).</summary>
        public VulkanDevice.Buffer Bytes(byte[] data)
        {
            var b = Device.Allocate(Math.Max(16, (data.Length + 3L) & ~3L));
            _owned.Add(b);
            var padded = new byte[(data.Length + 3) & ~3];
            data.CopyTo(padded, 0);
            Device.Upload((ReadOnlySpan<byte>)padded, b);
            return b;
        }
        /// <summary>Activations in the arm's storage: F32 as is, F16 rounded (and <paramref name="rounded"/> returns the values the kernel then sees).</summary>
        public VulkanDevice.Buffer Act(float[] v, bool f16, out float[] rounded)
        {
            if (!f16) { rounded = v; return Floats(v); }
            var w = new uint[(v.Length + 1) / 2 + 4]; rounded = new float[v.Length];
            for (int i = 0; i < v.Length; i++) { var h = (Half)v[i]; rounded[i] = (float)h; w[i >> 1] |= (uint)BitConverter.HalfToUInt16Bits(h) << (16 * (i & 1)); }
            return Words(w);
        }
        public float[] ReadAct(VulkanDevice.Buffer b, int n, bool f16)
        {
            if (!f16) return Read(b, n);
            var raw = Read(b, (n + 1) / 2);
            return Enumerable.Range(0, n).Select(i => (float)BitConverter.UInt16BitsToHalf((ushort)(BitConverter.SingleToUInt32Bits(raw[i >> 1]) >> (16 * (i & 1))))).ToArray();
        }
        public float[] Read(VulkanDevice.Buffer b, int n) { var a = new float[n]; Device.Download(b, a); return a; }
        public VulkanDevice.Buffer? Grid(QuantizationType qt) => qt switch
        {
            QuantizationType.IQ3_XXS => (_iq3 ??= Iq3Codebooks.Create(Device)).Iq3XxsGrid,
            QuantizationType.IQ3_S => (_iq3 ??= Iq3Codebooks.Create(Device)).Iq3SGrid,
            QuantizationType.IQ2_XXS => (_iq2 ??= Iq2Codebooks.Create(Device)).Iq2XxsGrid,
            QuantizationType.IQ2_XS => (_iq2 ??= Iq2Codebooks.Create(Device)).Iq2XsGrid,
            QuantizationType.IQ2_S => (_iq2 ??= Iq2Codebooks.Create(Device)).Iq2SGrid,
            QuantizationType.IQ1_S => (_iq1 ??= Iq1Codebooks.Create(Device)).Iq1SGrid,
            _ => null,
        };
        public void Run(string name, int pushWords, uint[] spec, uint[] push, uint gx, uint gy, uint gz, params VulkanDevice.Buffer[] bufs)
        {
            using var k = new OlalaKernel(Device, NemoChonkVulkanTests.SpvDir(), name, bufs.Length, pushWords, spec);
            using var sc = Device.CreateSubmitContext();
            sc.Begin();
            KernelSupport.HostToComputeBarrier(sc.CommandBuffer);
            k.Record(sc.CommandBuffer, bufs, push, gx, gy, gz);
            KernelSupport.ComputeToHostBarrier(sc.CommandBuffer);
            sc.SubmitAndWait();
        }
        public void Dispose() { _iq1?.Dispose(); _iq2?.Dispose(); _iq3?.Dispose(); foreach (var o in _owned) o.Dispose(); Device.Dispose(); }
    }

    private static float[] RandomActs(int n, int seed)
    {
        var rng = new Random(seed);
        var x = new float[n];
        for (int i = 0; i < n; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        return x;
    }

    /// <summary>Dot of a decoded row with x, and the sum of |w||x| that scales the rounding bound.</summary>
    private static (double Dot, double Mag) Dot(float[] w, ReadOnlySpan<float> x)
    {
        double s = 0, m = 0;
        for (int k = 0; k < w.Length; k++) { double p = (double)w[k] * x[k]; s += p; m += Math.Abs(p); }
        return (s, m);
    }

    /// <summary>
    /// Worst |got - ref| over the outputs, relative to sum |w||x| (F32 outputs: the accumulation bound), or for an F16-stored output relative to
    /// |ref| + 1e-3 sum |w||x| (one F16 rounding of the result, which is far smaller than that sum when the terms cancel).
    /// </summary>
    private static double Worst(float[] got, double[] want, double[] mag, bool f16Store = false)
    {
        double worst = 0;
        for (int i = 0; i < want.Length; i++)
        {
            double e = Math.Abs(got[i] - want[i]) / Math.Max(f16Store ? Math.Abs(want[i]) + 1e-3 * mag[i] : mag[i], 1e-30);
            if (double.IsNaN(e)) return double.PositiveInfinity;
            worst = Math.Max(worst, e);
        }
        return worst;
    }

    private const double F32Gate = 2e-6;     // F32 accumulation of K <= 4096 terms in another order than the double reference: measured ~1e-7
    private const double F16OutGate = 6e-4;  // one F16 rounding of the stored output (2^-11 relative)
    private const double MutantFloor = 1e-3; // every wrong form must miss by at least this: 500x the F32 gate

    // ───────────────────────────── dense GEMV ─────────────────────────────

    /// <summary>
    /// <c>nemochonk_gemv_{type}</c>, both the decode shape (one column, with the LM head's input offset) and the prefill shape (8 columns per dispatch, 11 tokens, so the last
    /// column group is partial), F32 and F16 activation arms with F32 output (the logits form, exact) and the activation-typed output of the shipped arm.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(DenseTypes))]
    public void DenseGemv_MatchesDecodedReference_AndMutantsFail(QuantizationType qt)
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        const int M = 37, K = 768, T = 11;
        byte[] bank = RandomBank(qt, M, K, 2525 + (int)qt);
        float[] x = RandomActs(T * K, 77 + (int)qt);
        string stem = qt == QuantizationType.BF16 ? "nemochonk_gemv_bf16w" : "nemochonk_gemv_" + Name(qt);
        bool kq = qt is QuantizationType.Q5_K or QuantizationType.Q4_K or QuantizationType.IQ4_XS;
        using var rig = new Rig();
        var bw = rig.Bytes(bank);
        var dummy = rig.Floats([], 64);

        double RunCase(bool f16, int nc, int t0, int tn, bool f32Out, uint mut, out double neighbour)
        {
            var bx = rig.Act(x, f16, out var xr);
            var by = rig.Floats([], tn * M);
            uint[] spec = kq ? [(uint)nc, 0, f32Out ? 1u : 0u, 0, 0, 0, 0, mut] : [(uint)nc, 0, f32Out ? 1u : 0u];
            rig.Run($"{stem}_{(f16 ? "f16" : "f32")}", 4, spec, [M, K, (uint)tn, (uint)(t0 * K)], M, 1, (uint)((tn + nc - 1) / nc),
                bw, bx, f32Out ? dummy : by, dummy, f32Out ? by : dummy);
            var got = f32Out ? rig.Read(by, tn * M) : rig.ReadAct(by, tn * M, f16);
            var want = new double[tn * M]; var mag = new double[tn * M]; var wrong = new double[tn * M];
            for (int m = 0; m < M; m++)
            {
                var w = DecodeRow(bank, qt, K, m); var wn = DecodeRow(bank, qt, K, (m + 1) % M);
                for (int t = 0; t < tn; t++)
                {
                    (want[t * M + m], mag[t * M + m]) = Dot(w, xr.AsSpan((t0 + t) * K, K));
                    wrong[t * M + m] = Dot(wn, xr.AsSpan((t0 + t) * K, K)).Dot;
                }
            }
            neighbour = Worst(wrong.Select(v => (float)v).ToArray(), want, mag);
            return Worst(got, want, mag, f16 && !f32Out);
        }

        double prefill32 = RunCase(false, 8, 0, T, true, 0, out double nb);
        double prefill16 = RunCase(true, 8, 0, T, true, 0, out _);
        double decode16 = RunCase(true, 1, 0, 1, true, 0, out _);
        double head16 = RunCase(true, 1, T - 1, 1, true, 0, out _);              // xOff = (T - 1) K: the LM head reads the last row of the residual
        double store16 = RunCase(true, 8, 0, T, false, 0, out _);                // the projection form: F16 output
        _output.WriteLine($"{qt} gemv: prefill F32 {prefill32:E2}, F16-in {prefill16:E2}, decode {decode16:E2}, head offset {head16:E2}, F16 store {store16:E2}; neighbour-row reference {nb:E2}");
        Assert.True(prefill32 < F32Gate && prefill16 < F32Gate && decode16 < F32Gate && head16 < F32Gate, $"{qt}: GEMV differs from the decoded reference");
        Assert.True(store16 < F16OutGate, $"{qt}: F16-store GEMV differs from the decoded reference: {store16:E3}");
        Assert.True(nb > MutantFloor, $"{qt}: the fixture cannot tell a row from its neighbour ({nb:E2})");
        if (kq)
        {
            double drop = RunCase(true, 8, 0, T, true, 1, out _), swap = RunCase(true, 8, 0, T, true, 2, out _);
            _output.WriteLine($"{qt} gemv mutants: last chunk dropped {drop:E2}, quads swapped {swap:E2}");
            Assert.True(drop > MutantFloor, $"{qt}: the dropped-chunk mutant survived ({drop:E2})");
            Assert.True(swap > MutantFloor, $"{qt}: the swapped-quads mutant survived ({swap:E2})");
        }
    }

    // ───────────────────────────── embedding ─────────────────────────────

    /// <summary>
    /// <c>nemochonk_embed_{type}</c>: token rows gathered into the three hyper-connection streams. Compared element by element with the CPU decoder's row
    /// (F32 arm: 1e-6 relative to the row's largest weight, the kernel's own F32 arithmetic). Wrong form: the reference rows of ids shifted by one.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(EmbeddingTypes))]
    public void Embedding_MatchesDecodedRows(QuantizationType qt)
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        const int V = 11, H = 768, T = 5;
        uint[] ids = [3, 0, 10, 3, 7];
        byte[] bank = RandomBank(qt, V, H, 4242 + (int)qt);
        using var rig = new Rig();
        var bw = rig.Bytes(bank); var bi = rig.Words(ids);
        foreach (bool f16 in new[] { false, true })
        {
            var bs = rig.Floats([], 3 * T * H);
            rig.Run($"nemochonk_embed_{Name(qt)}_{(f16 ? "f16" : "f32")}", 2, [], [H, T], T, 1, 1, bw, bi, bs);
            var got = rig.ReadAct(bs, 3 * T * H, f16);
            double worst = 0, shifted = 0;
            for (int t = 0; t < T; t++)
            {
                var row = DecodeRow(bank, qt, H, (int)ids[t]); var other = DecodeRow(bank, qt, H, (int)((ids[t] + 1) % V));
                double scale = row.Max(MathF.Abs);
                for (int s = 0; s < 3; s++)
                    for (int k = 0; k < H; k++)
                    {
                        worst = Math.Max(worst, Math.Abs(got[s * T * H + t * H + k] - row[k]) / scale);
                        shifted = Math.Max(shifted, Math.Abs(other[k] - row[k]) / scale);
                    }
            }
            _output.WriteLine($"{qt} embed {(f16 ? "F16" : "F32")}: worst {worst:E2} of the row's largest weight; id + 1 rows differ by {shifted:E2}");
            Assert.True(worst < (f16 ? 6e-4 : 1e-6), $"{qt}: embedding rows differ from the decoder: {worst:E3}");
            Assert.True(shifted > 0.5, $"{qt}: the fixture cannot tell a token row from its neighbour");
        }
    }

    // ───────────────────────────── routed experts ─────────────────────────────

    /// <summary>
    /// The routed-expert up projection (<c>nemochonk_moe_up_preact_{type}</c>: the raw dot, exact; <c>nemochonk_moe_up_{type}</c>: with the clamped relu^2) at the production
    /// latent width (K = 768), 5 experts, 3 tokens x 2 slots routed to experts that are not expert 0.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(ExpertTypes))]
    public void ExpertUp_MatchesDecodedReference_AndMutantsFail(QuantizationType qt)
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        const int E = 5, ff = 13, K = 768, T = 3, topk = 2, P = T * topk;
        uint[] sel = [4, 1, 2, 4, 0, 3];
        byte[] bank = RandomBank(qt, E * ff, K, 9000 + (int)qt);
        float[] x0 = RandomActs(T * K, 31 + (int)qt);
        using var rig = new Rig();
        var bw = rig.Bytes(bank); var bsel = rig.Words(sel);
        var grid = rig.Grid(qt);
        VulkanDevice.Buffer[] B(params VulkanDevice.Buffer[] b) => grid is null ? b : [.. b, grid];
        static double ReluClampSq(double v) { double r = Math.Max(16.0 * Math.Tanh(Math.Clamp(v / 16.0, -10, 10)), 0); return r * r; }

        double Run(bool f16, bool preact, uint mut, out double neighbour)
        {
            var bx = rig.Act(x0, f16, out var xr);
            var by = rig.Floats([], P * ff);
            uint[] spec = [0, 0, 0, 0, 0, 0, 0, mut];
            string arm = f16 ? "f16" : "f32";
            if (preact) rig.Run($"nemochonk_moe_up_preact_{Name(qt)}_{arm}", 3, spec, [ff, K, topk], ff, P, 1, B(bw, bx, by, bsel));
            else rig.Run($"nemochonk_moe_up_{Name(qt)}_{arm}", 4, spec, [ff, K, topk, 0], ff, P, 1, B(bw, bx, by, bsel));
            var got = rig.ReadAct(by, P * ff, f16);
            var want = new double[P * ff]; var mag = new double[P * ff]; var wrong = new double[P * ff];
            for (int p = 0; p < P; p++)
                for (int m = 0; m < ff; m++)
                {
                    var (d, g) = Dot(DecodeRow(bank, qt, K, (int)sel[p] * ff + m), xr.AsSpan(p / topk * K, K));
                    double dn = Dot(DecodeRow(bank, qt, K, ((int)sel[p] * ff + m + 1) % (E * ff)), xr.AsSpan(p / topk * K, K)).Dot;
                    // The clamp's slope is <= 2 * 16 = 32 in the dot, so the bound scales by 32 for the activated form.
                    want[p * ff + m] = preact ? d : ReluClampSq(d); mag[p * ff + m] = preact ? g : 32 * g; wrong[p * ff + m] = preact ? dn : ReluClampSq(dn);
                }
            neighbour = Worst(wrong.Select(v => (float)v).ToArray(), want, mag);
            return Worst(got, want, mag, f16);
        }

        double pre32 = Run(false, true, 0, out double nb), act32 = Run(false, false, 0, out _), pre16 = Run(true, true, 0, out _), act16 = Run(true, false, 0, out _);
        double drop = Run(false, true, 1, out _), swap = Run(false, true, 2, out _), dropAct = Run(true, false, 1, out _);
        _output.WriteLine($"{qt} expert up: preact F32 {pre32:E2}, clamped F32 {act32:E2}, preact F16 {pre16:E2}, clamped F16 {act16:E2}; neighbour-row reference {nb:E2}; " +
                          $"mutants: chunk dropped {drop:E2}, quads swapped {swap:E2}, chunk dropped (shipped F16 kernel) {dropAct:E2}");
        Assert.True(pre32 < F32Gate, $"{qt}: expert up (preact) differs from the decoded reference: {pre32:E3}");
        Assert.True(act32 < F32Gate, $"{qt}: expert up (clamped relu^2) differs from the decoded reference: {act32:E3}");
        Assert.True(pre16 < F16OutGate && act16 < F16OutGate, $"{qt}: F16-arm expert up differs from the decoded reference: {pre16:E3} / {act16:E3}");
        Assert.True(nb > MutantFloor && drop > MutantFloor && swap > MutantFloor && dropAct > MutantFloor, $"{qt}: a wrong form survived");
    }

    /// <summary>
    /// The routed-expert down projection (<c>nemochonk_moe_down_{type}</c>: the routing-weighted sum over the slots; <c>nemochonk_moe_down_rows_{type}</c>: the unweighted
    /// per-slot rows of the DoRA path) at the production expert width (K = 4096 = 16 super-blocks, so every lane takes 8 strided chunks).
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(ExpertTypes))]
    public void ExpertDown_MatchesDecodedReference_AndMutantsFail(QuantizationType qt)
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        const int E = 4, N = 9, K = 4096, T = 3, topk = 2, P = T * topk;
        uint[] sel = [3, 1, 2, 3, 0, 2];
        float[] selw = [0.9f, 1.4f, 0.3f, 2.1f, 1.1f, 0.7f];
        byte[] bank = RandomBank(qt, E * N, K, 12000 + (int)qt, rms: 0.02f);
        float[] h = RandomActs(P * K, 53 + (int)qt);
        using var rig = new Rig();
        var bw = rig.Bytes(bank); var bsel = rig.Words(sel);
        var grid = rig.Grid(qt);
        VulkanDevice.Buffer[] B(params VulkanDevice.Buffer[] b) => grid is null ? b : [.. b, grid];

        double Run(bool f16, bool rows, uint mut, out double unweighted)
        {
            var bx = rig.Act(h, f16, out var xr);
            var bsw = rig.Act(selw, f16, out var swr);
            int outN = (rows ? P : T) * N;
            var by = rig.Floats([], outN);
            uint[] spec = [0, 0, 0, 0, 0, 0, 0, mut];
            string arm = f16 ? "f16" : "f32";
            rig.Run($"nemochonk_moe_down_{(rows ? "rows_" : "")}{Name(qt)}_{arm}", 3, spec, [N, K, topk], N, (uint)(rows ? P : T), 1, B(bw, bx, by, bsel, bsw));
            var got = rig.ReadAct(by, outN, f16);
            var want = new double[outN]; var mag = new double[outN]; var noW = new double[outN];
            for (int p = 0; p < P; p++)
                for (int m = 0; m < N; m++)
                {
                    var (d, g) = Dot(DecodeRow(bank, qt, K, (int)sel[p] * N + m), xr.AsSpan(p * K, K));
                    if (rows) { want[p * N + m] = d; mag[p * N + m] = g; noW[p * N + m] = d * swr[p]; }
                    else { int o = p / topk * N + m; want[o] += swr[p] * d; mag[o] += Math.Abs(swr[p]) * g; noW[o] += d; }
                }
            unweighted = Worst(noW.Select(v => (float)v).ToArray(), want, mag);
            return Worst(got, want, mag, f16);
        }

        double sum32 = Run(false, false, 0, out double unw), rows32 = Run(false, true, 0, out _), sum16 = Run(true, false, 0, out _), rows16 = Run(true, true, 0, out _);
        double drop = Run(false, false, 1, out _), swap = Run(false, false, 2, out _), drop16 = Run(true, false, 1, out _);
        _output.WriteLine($"{qt} expert down: weighted F32 {sum32:E2}, rows F32 {rows32:E2}, weighted F16 {sum16:E2}, rows F16 {rows16:E2}; unweighted reference {unw:E2}; " +
                          $"mutants: chunk dropped {drop:E2}, quads swapped {swap:E2}, chunk dropped (shipped F16 kernel) {drop16:E2}");
        Assert.True(sum32 < F32Gate && rows32 < F32Gate, $"{qt}: expert down differs from the decoded reference: {sum32:E3} / {rows32:E3}");
        Assert.True(sum16 < F16OutGate && rows16 < F16OutGate, $"{qt}: F16-arm expert down differs from the decoded reference: {sum16:E3} / {rows16:E3}");
        // One dropped chunk is 8 of 4096 terms, about 1e-3 of sum |w||x|: its floor is 100x the F32 gate (and 10x the F16 gate on the shipped arm).
        Assert.True(unw > MutantFloor && swap > MutantFloor, $"{qt}: a wrong form survived (unweighted {unw:E2}, swapped {swap:E2})");
        Assert.True(drop > 100 * F32Gate && drop16 > 10 * F16OutGate, $"{qt}: the dropped-chunk mutant survived ({drop:E2} / {drop16:E2})");
    }
    public static IEnumerable<object[]> DenseGemmTypes() => new[] { QuantizationType.Q6_K, QuantizationType.Q5_K, QuantizationType.Q4_K, QuantizationType.BF16 }.Select(t => new object[] { t });

    /// <summary>
    /// The prefill coopmat GEMM on the new dense weight formats (<see cref="MatMulEncoderGemmKernel"/>, F16 activations in and out, blocks decoded in the tile load):
    /// every output against the CPU-decoded F32 reference on a shape with partial tiles on both axes (152 rows, 137 tokens), within the F16-operand bound
    /// (the decoded weight and the activation are each rounded to F16, and the F32 sum once at the store). Control: the same check against the NEXT weight row's
    /// reference, and against the reference of the previous token, must miss that bound by a wide margin, so a row / column / block-offset slip cannot pass.
    /// </summary>
    [SkippableTheory]
    [MemberData(nameof(DenseGemmTypes))]
    public void DenseGemm_MatchesDecodedReference(QuantizationType qt)
    {
        NemoChonkVulkanTests.SkipUnlessGpu();
        const int M = 152, K = 512, N = 137;
        var fmt = qt switch { QuantizationType.Q6_K => EncoderWeightFormat.Q6_K, QuantizationType.Q5_K => EncoderWeightFormat.Q5_K, QuantizationType.Q4_K => EncoderWeightFormat.Q4_K, _ => EncoderWeightFormat.BF16 };
        using var rig = new Rig();
        Skip.IfNot(MatMulEncoderGemmKernel.IsSupportedOn(rig.Device, NemoChonkVulkanTests.SpvDir(), fmt), "no wave64 cooperative-matrix device");
        byte[] bank = RandomBank(qt, M, K, 4100 + (int)qt);
        Assert.Equal(MatMulEncoderGemmKernel.WeightBytes(fmt, M, K), bank.Length);
        var w = rig.Bytes(bank);
        var x = rig.Act(RandomActs(N * K, 77), f16: true, out float[] xr);
        var y = rig.Floats([], (N * M + 1) / 2 + 4);
        using (var k = MatMulEncoderGemmKernel.Create(rig.Device, NemoChonkVulkanTests.SpvDir(), fmt))
        using (var sc = rig.Device.CreateSubmitContext())
        {
            sc.Begin();
            KernelSupport.HostToComputeBarrier(sc.CommandBuffer);
            k.Record(sc.CommandBuffer, w, x, y, M, K, N);
            KernelSupport.ComputeToHostBarrier(sc.CommandBuffer);
            sc.SubmitAndWait();
        }
        float[] got = rig.ReadAct(y, N * M, f16: true);
        var rows = Enumerable.Range(0, M).Select(m => DecodeRow(bank, qt, K, m)).ToArray();
        double worst = 0;
        for (int t = 0; t < N; t++)
            for (int m = 0; m < M; m++)
            {
                var (dot, mag) = Dot(rows[m], xr.AsSpan(t * K, K));
                double bound = 1.5e-3 * mag + Math.Abs(dot) / 1024;
                worst = Math.Max(worst, Math.Abs(got[t * M + m] - dot) / bound);
            }
        // Controls as aggregates: the RMS error against the shifted references, in units of the RMS bound.
        double sumOk = 0, sumRow = 0, sumTok = 0, sumBound = 0;
        for (int t = 1; t < N; t++)
            for (int m = 0; m < M; m++)
            {
                var (dot, mag) = Dot(rows[m], xr.AsSpan(t * K, K));
                double bound = 1.5e-3 * mag + Math.Abs(dot) / 1024, g = got[t * M + m];
                sumOk += (g - dot) * (g - dot); sumBound += bound * bound;
                double r = Dot(rows[(m + 1) % M], xr.AsSpan(t * K, K)).Dot, p = Dot(rows[m], xr.AsSpan((t - 1) * K, K)).Dot;
                sumRow += (g - r) * (g - r); sumTok += (g - p) * (g - p);
            }
        double ok = Math.Sqrt(sumOk / sumBound), rowCtl = Math.Sqrt(sumRow / sumBound), tokCtl = Math.Sqrt(sumTok / sumBound);
        _output.WriteLine($"{qt} GEMM [{M} x {K}] x {N} tokens: worst |err| / bound {worst:F3}, RMS err / RMS bound {ok:F3}; controls: next weight row {rowCtl:F1}, previous token {tokCtl:F1}");
        // Measured on gfx1151: worst 0.050-0.066 of the bound, controls 53-61.
        Assert.True(worst < 0.25, $"{qt}: worst error {worst:F3} of the F16-operand bound");
        Assert.True(rowCtl > 20 && tokCtl > 20, $"{qt}: a shifted reference is not distinguishable (row {rowCtl:F1}, token {tokCtl:F1})");
    }
}
