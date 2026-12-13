using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Cuda;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cpu;

/// <summary>
/// The routed-expert runtime LoRA of <see cref="MoeSwiGluMlp.ExecuteRoutedFromAssignments"/> (the kernel behind both the CPU Qwen4-Exp model and the CUDA
/// host's CPU expert leg, <c>CudaMoeHostExperts</c>, #2184) against a double-precision computation from the dequantized banks plus <c>scale * A B</c>,
/// for one layer with FIXED routing, so the LoRA arithmetic is measured without any routing or model-level amplification. Called exactly as the CPU leg calls
/// it (raw Q4_K banks of the kq256 fixture, no shared expert, serial and 2-thread pool).
/// </summary>
public sealed unsafe class MoeRoutedLoraDoubleReferenceTests : IDisposable
{
    private const int Rank = 6, Layer = 1, T = 8;
    private const float Alpha = 27f;   // scale 4.5, the CUDA CPU-leg test's adapter scale

    // Measured (Strix Halo, 2026-12-05, alpha 27): base relL2 1.55e-2 (the Q8_K activation rounding of the Q4_K kernels), adapted 1.37e-2, adapter EFFECT relL2
    // 1.47e-2 (3.85e-2 at alpha 9), serial and pooled identical. Mutants: scale x0.5 0.68, drop down_proj 0.72, drop gate_proj 0.75, wrong expert id 1.34.
    private const double EffectRelL2Bound = 0.05;

    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-moe-lora-ref-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _d = [];

    public MoeRoutedLoraDoubleReferenceTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose()
    {
        for (int i = _d.Count - 1; i >= 0; i--) _d[i].Dispose();
        try { Directory.Delete(_dir, true); } catch (IOException) { }
    }

    public enum Mutant { None, HalfScale, DropDown, DropGate, WrongExpert }

    /// <summary>A deliberately wrong view of the adapter (the mutants the kernel must be able to fail on).</summary>
    private sealed class MutatedAdapter(ILoraAdapter inner, Mutant mutant, int numExperts) : ILoraAdapter
    {
        public string Name => inner.Name;
        public int Rank => inner.Rank;
        public float Alpha => mutant == Mutant.HalfScale ? inner.Alpha * 0.5f : inner.Alpha;
        public IReadOnlyList<string> TargetModules => inner.TargetModules;
        public bool IsCompatible(ModelConfig baseConfig) => inner.IsCompatible(baseConfig);
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any)
        {
            if (mutant == Mutant.DropDown && projName.EndsWith(".down_proj", StringComparison.Ordinal)) return null;
            if (mutant == Mutant.DropGate && projName.EndsWith(".gate_proj", StringComparison.Ordinal)) return null;
            if (mutant == Mutant.WrongExpert && projName.StartsWith("mlp.experts.", StringComparison.Ordinal))
            {
                int dot = projName.IndexOf('.', 12);
                if (dot > 12 && int.TryParse(projName.AsSpan(12, dot - 12), out int e))
                    projName = $"mlp.experts.{(e + 1) % numExperts}{projName.AsSpan(dot)}";
            }
            return inner.GetLayerWeights(layerIndex, projName, region);
        }
        public void Dispose() { }
    }

    [Theory]
    [InlineData(Mutant.None)]
    [InlineData(Mutant.HalfScale)]
    [InlineData(Mutant.DropDown)]
    [InlineData(Mutant.DropGate)]
    [InlineData(Mutant.WrongExpert)]
    public void RoutedExpertLora_MatchesDoubleMergedReference(Mutant mutant)
    {
        string path = Path.Combine(_dir, "kq256.gguf");
        File.WriteAllBytes(path, CudaQwen4ExpParityTests.Build(4));
        var gf = GgufFile.Open(path);
        _d.Add(gf);
        var cfg = GgufModelConfigExtractor.Extract(gf.Metadata);
        int H = cfg.HiddenSize, I = cfg.Moe!.MoeIntermediateSize, E = cfg.Moe.NumExperts, K = cfg.Moe.NumExpertsPerTok;
        var rng = new Random(5);
        float F16(float v) => (float)(Half)v;
        float[] R(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = F16((float)(rng.NextDouble() * 2 - 1) * s); return a; }

        // Every projection of experts 3 and 4.
        var ad = new LoraAdapter("ref", Rank, Alpha, [.. new[] { 3, 4 }.SelectMany(e => new[] { "gate_proj", "up_proj", "down_proj" }.Select(p => $"mlp.experts.{e}.{p}"))]);
        _d.Add(ad);
        foreach (int e in new[] { 3, 4 })
            foreach (var (proj, inDim, outDim) in new[] { ("gate_proj", H, I), ("up_proj", H, I), ("down_proj", I, H) })
            {
                float[] a = R(outDim * Rank, 0.5f), b = R(Rank * inDim, 0.5f / MathF.Sqrt(inDim));
                nint ap = LoraAdapter.AllocAligned(a.Length), bp = LoraAdapter.AllocAligned(b.Length);
                a.AsSpan().CopyTo(new Span<float>((void*)ap, a.Length));
                b.AsSpan().CopyTo(new Span<float>((void*)bp, b.Length));
                ad.AddLayerWeights(Layer, $"mlp.experts.{e}.{proj}", new LoraLayerWeights(ap, bp, inDim, outDim));
            }
        ILoraAdapter applied = mutant == Mutant.None ? ad : new MutatedAdapter(ad, mutant, E);

        var tensors = gf.Tensors.ToDictionary(x => x.Name);
        var gD = tensors[$"blk.{Layer}.ffn_gate_exps.weight"]; var uD = tensors[$"blk.{Layer}.ffn_up_exps.weight"]; var dD = tensors[$"blk.{Layer}.ffn_down_exps.weight"];
        float[] Deq(GgufTensorDescriptor d, long n) { var r = new float[n]; Dequantize.ToFloat32(gf.TensorDataPointer(d), n, d.QuantizationType, r); return r; }
        float[] Wg = Deq(gD, (long)E * I * H), Wu = Deq(uD, (long)E * I * H), Wd = Deq(dD, (long)E * H * I);

        float[] x = new float[T * H];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        // Fixed routing: every token takes the adapted experts 3 and 4 plus two others (normalised weights).
        int[] assign = new int[T * K]; float[] w = new float[T * K];
        for (int t = 0; t < T; t++)
        {
            var pick = new List<int> { 3, 4 };
            while (pick.Count < K) { int e = rng.Next(E); if (!pick.Contains(e)) pick.Add(e); }
            for (int j = 0; j < K; j++) { assign[t * K + j] = pick[j]; w[t * K + j] = (float)(0.1 + rng.NextDouble()); }
            float s = 0; for (int j = 0; j < K; j++) s += w[t * K + j];
            for (int j = 0; j < K; j++) w[t * K + j] /= s;
        }

        float[] Run(ILoraAdapter? lora, int threads)
        {
            int total = T * K;
            int[] cursors = new int[E + 1], unique = new int[E], bt = new int[total], bs = new int[total];
            foreach (int e in assign) cursors[e + 1]++;
            int uc = 0;
            for (int e = 0; e < E; e++) { if (cursors[e + 1] > 0) unique[uc++] = e; cursors[e + 1] += cursors[e]; }
            int[] fill = cursors[..E].ToArray();
            for (int i = 0; i < total; i++) { int pos = fill[assign[i]]++; bt[pos] = i / K; bs[pos] = i % K; }
            float[] outp = new float[T * H];
            using var pool = threads >= 2 ? new ComputeThreadPool(threads) : null;
            MoeSwiGluMlp.ExecuteRoutedFromAssignments(
                hidden: x, gateExpsRawBase: gf.TensorDataPointer(gD), gateExpsQt: gD.QuantizationType,
                gateExpsRowBytes: Dequantize.RowByteSize((long)I * H, gD.QuantizationType), gateExpsF32Ptrs: default,
                upExpsRawBase: gf.TensorDataPointer(uD), upExpsQt: uD.QuantizationType,
                upExpsRowBytes: Dequantize.RowByteSize((long)I * H, uD.QuantizationType), upExpsF32Ptrs: default,
                downExpsRawBase: gf.TensorDataPointer(dD), downExpsQt: dD.QuantizationType,
                downExpsRowBytes: Dequantize.RowByteSize((long)H * I, dD.QuantizationType), downExpsF32Ptrs: default,
                assignExpert: assign, assignWeight: w, bucketCursors: cursors, bucketTokens: bt, bucketSlots: bs,
                uniqueExperts: unique, uniqueExpertCount: uc, output: outp,
                numExperts: E, numExpertsPerTok: K, hiddenSize: H, intermediateSize: I, seqLen: T,
                sharedGateProj: default, sharedUpProj: default, sharedDownProj: default, sharedIntermediateSize: 0, sharedExpertGate: default,
                loraAdapter: lora, loraLayer: Layer, threadPool: pool, packedLegacyExperts: false);
            return outp;
        }

        // Double precision, merged form: W x + scale * A (B x) per projection, SwiGLU, weighted sum.
        double[] Reference(bool lora)
        {
            var y = new double[T * H];
            double scale = (double)Alpha / Rank;
            double[] Delta(string proj, double[] v, int inDim, int outDim)
            {
                var o = new double[outDim];
                if (!lora || ad.GetLayerWeights(Layer, proj) is not { } q) return o;
                float* A = (float*)q.AHandle, B = (float*)q.BHandle;
                var tmp = new double[Rank];
                for (int r = 0; r < Rank; r++) { double a = 0; for (int i = 0; i < inDim; i++) a += B[r * inDim + i] * v[i]; tmp[r] = a; }
                for (int oo = 0; oo < outDim; oo++) { double a = 0; for (int r = 0; r < Rank; r++) a += A[oo * Rank + r] * tmp[r]; o[oo] = scale * a; }
                return o;
            }
            for (int t = 0; t < T; t++)
            {
                double[] xv = Enumerable.Range(0, H).Select(i => (double)x[t * H + i]).ToArray();
                for (int j = 0; j < K; j++)
                {
                    int e = assign[t * K + j];
                    double[] dg = Delta($"mlp.experts.{e}.gate_proj", xv, H, I), du = Delta($"mlp.experts.{e}.up_proj", xv, H, I);
                    var h = new double[I];
                    for (int o = 0; o < I; o++)
                    {
                        double gs = dg[o], us = du[o];
                        long ro = ((long)e * I + o) * H;
                        for (int i = 0; i < H; i++) { gs += Wg[ro + i] * xv[i]; us += Wu[ro + i] * xv[i]; }
                        h[o] = gs / (1 + Math.Exp(-gs)) * us;
                    }
                    double[] dd = Delta($"mlp.experts.{e}.down_proj", h, I, H);
                    for (int o = 0; o < H; o++)
                    {
                        double s = dd[o];
                        long ro = ((long)e * H + o) * I;
                        for (int i = 0; i < I; i++) s += Wd[ro + i] * h[i];
                        y[t * H + o] += w[t * K + j] * s;
                    }
                }
            }
            return y;
        }

        static double RelL2(double[] want, float[] got)
        {
            double n = 0, d = 0;
            for (int i = 0; i < want.Length; i++) { double q = got[i] - want[i]; n += q * q; d += want[i] * want[i]; }
            return Math.Sqrt(n / d);
        }

        double[] refBase = Reference(false), refAd = Reference(true);
        double[] refEffect = refAd.Zip(refBase, (p, q) => p - q).ToArray();
        foreach (int threads in new[] { 1, 2 })
        {
            float[] b = Run(null, threads), a = Run(applied, threads);
            float[] effect = a.Zip(b, (p, q) => p - q).ToArray();
            double baseRel = RelL2(refBase, b), effectRel = RelL2(refEffect, effect);
            _out.WriteLine($"[{mutant}] threads {threads}: base relL2 {baseRel:E3}, adapted relL2 {RelL2(refAd, a):E3}, effect relL2 {effectRel:E3}");
            Assert.True(baseRel < 0.05, $"base routed sum off the dequantized reference by relL2 {baseRel:E3}");
            if (mutant == Mutant.None)
                Assert.True(effectRel < EffectRelL2Bound, $"threads {threads}: routed-expert LoRA effect off the double merged reference by relL2 {effectRel:E3}");
            else
                Assert.True(effectRel > EffectRelL2Bound, $"mutant {mutant} survived (threads {threads}): effect relL2 {effectRel:E3} <= {EffectRelL2Bound}");
        }
    }
}
