using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Q8_0 K/V for the Qwen4-Exp CUDA host (#2254, precision rule 1): the quantising cache write (<c>q4e_quant_q8_kv</c>) and the in-place gather attention
/// (<c>q4e_qsa_attention_q8</c>), against managed references that implement ggml's Q8_0 (F16 scale = amax / 127, round half away from zero) and the CPU
/// oracle's key list. The kernel mutants (truncate instead of round, wrong scale index, V read with K's scale) are test seams in the kernels; every one of
/// them must break the exact comparison it is aimed at (and the whole-model run must move with them).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen4ExpQ8KvTests(ITestOutputHelper output)
{
    private static (byte[] Bytes, float[] Dequant) RefQuant(float[] x)
    {
        int blocks = x.Length / 32;
        var bytes = new byte[blocks * 34];
        var deq = new float[x.Length];
        for (int b = 0; b < blocks; b++)
        {
            float amax = 0;
            for (int i = 0; i < 32; i++) amax = Math.Max(amax, Math.Abs(x[b * 32 + i]));
            float d = amax / 127f;
            float id = d != 0f ? 1f / d : 0f;
            Half h = (Half)d;
            BitConverter.TryWriteBytes(bytes.AsSpan(b * 34, 2), h);
            for (int i = 0; i < 32; i++)
            {
                int q = (int)MathF.Round(x[b * 32 + i] * id, MidpointRounding.AwayFromZero);
                q = Math.Clamp(q, -127, 127);
                bytes[b * 34 + 2 + i] = (byte)(sbyte)q;
                deq[b * 32 + i] = q * (float)h;
            }
        }
        return (bytes, deq);
    }

    private static float[] Data(int n, int seed, float amp = 1f)
    {
        var rng = new Random(seed);
        var x = new float[n];
        for (int i = 0; i < n; i++) x[i] = (float)(rng.NextDouble() * 2 - 1) * amp * (1 + 4 * (float)Math.Pow(rng.NextDouble(), 6));
        // Exact half-way cases (x * (1/d) lands on k + 0.5 within a block whose amax is 127 * d): amax 127 -> d = 1, so x = 2.5 rounds to 3 (half away), truncates to 2.
        for (int b = 0; b + 32 <= n; b += 32 * 3) { x[b] = 127f; x[b + 1] = 2.5f; x[b + 2] = -2.5f; x[b + 3] = 0.5f; x[b + 4] = -0.5f; }
        return x;
    }

    private static nint Up<T>(T[] h) where T : unmanaged
    {
        CudaDriverApi.cuMemAlloc_v2(out nint d, (nuint)(h.Length * sizeof(T))).ThrowOnError();
        fixed (T* p = h) CudaDriverApi.cuMemcpyHtoD_v2(d, (nint)p, (nuint)(h.Length * sizeof(T))).ThrowOnError();
        return d;
    }

    private static T[] Down<T>(nint d, int n) where T : unmanaged
    {
        var h = new T[n];
        fixed (T* p = h) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, d, (nuint)(n * sizeof(T))).ThrowOnError();
        return h;
    }

    private static nint Alloc(long bytes) { CudaDriverApi.cuMemAlloc_v2(out nint d, (nuint)bytes).ThrowOnError(); return d; }

    /// <summary>The quantiser matches the managed ggml reference bit for bit, including exact half-way values; truncation (mutant 2) must not.</summary>
    [SkippableFact]
    public void Quantizer_MatchesGgmlReference_AndTruncationMutantDiffers()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptx);
        Skip.IfNot(kernels.HasQwen4ExpQ8Kv, "qwen4exp.ptx has no Q8_0 K/V kernels");
        float[] x = Data(32 * 64, 11);
        var (want, _) = RefQuant(x);
        nint src = Up(x), dst = Alloc(want.Length);
        try
        {
            kernels.LaunchQ4eQuantQ8Kv(src, dst, x.Length / 32, 0, stream.Handle); stream.Synchronize();
            Assert.Equal(want, Down<byte>(dst, want.Length));
            kernels.LaunchQ4eQuantQ8Kv(src, dst, x.Length / 32, 2, stream.Handle); stream.Synchronize();
            var trunc = Down<byte>(dst, want.Length);
            int diff = 0; for (int i = 0; i < want.Length; i++) if (trunc[i] != want[i]) diff++;
            output.WriteLine($"truncation mutant changes {diff} of {want.Length} bytes");
            Assert.True(diff > 100, "the truncation mutant is not distinguishable from rounding on this data");
        }
        finally { CudaDriverApi.cuMemFree_v2(src); CudaDriverApi.cuMemFree_v2(dst); }
    }

    // nH 4 over nKV 2 heads of 64 (kv row 128 = 4 blocks), block 4 tokens.
    private const int NH = 4, NKV = 2, D = 64, Bs = 4;

    private static float[] RefAttention(float[] q, float[] kDeq, float[] vDeq, int[] pos, int[] selRows, int budget, int tok, int h)
    {
        int kvElems = NKV * D, kvh = h / (NH / NKV);
        int p = pos[tok], nb = (p + 1) / Bs;
        var keys = new List<int>();
        if (nb <= budget) for (int i = 0; i <= p; i++) keys.Add(i);
        else
        {
            for (int b = 0; b < budget; b++) for (int j = 0; j < Bs; j++) keys.Add(selRows[b] * Bs + j);
            for (int i = nb * Bs; i <= p; i++) keys.Add(i);
        }
        var s = new double[keys.Count];
        for (int i = 0; i < keys.Count; i++)
        {
            double dot = 0;
            for (int c = 0; c < D; c++) dot += q[(tok * NH + h) * D + c] * (double)kDeq[keys[i] * kvElems + kvh * D + c];
            s[i] = dot / Math.Sqrt(D);
        }
        double mx = s.Max(), sum = 0;
        for (int i = 0; i < s.Length; i++) { s[i] = Math.Exp(s[i] - mx); sum += s[i]; }
        var o = new float[D];
        for (int c = 0; c < D; c++)
        {
            double acc = 0;
            for (int i = 0; i < keys.Count; i++) acc += s[i] * vDeq[keys[i] * kvElems + kvh * D + c];
            o[c] = (float)(acc / sum);
        }
        return o;
    }

    private static double RelL2(float[] a, float[] b)
    {
        double num = 0, den = 0;
        for (int i = 0; i < a.Length; i++) { double d = a[i] - b[i]; num += d * d; den += (double)a[i] * a[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    /// <summary>
    /// Attention over a Q8_0 cache written by the CUDA quantiser equals a double-precision attention over the dequantised rows (dense rows and sparse rows
    /// with an explicit selection + partial tail); the wrong-scale-index and V-with-K's-scale mutants must be far off.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Attention_MatchesDequantisedReference_AndScaleMutantsDie(bool sparse)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptx);
        Skip.IfNot(kernels.HasQwen4ExpQ8Kv, "qwen4exp.ptx has no Q8_0 K/V kernels");
        const int T = 45, budget = 6, kvElems = NKV * D;
        // Dense: every block fits the 16-block budget. Sparse: budget 6 of 11 complete blocks (selection below), plus the partial tail.
        int bud = sparse ? budget : 16;
        // Different amplitudes for K and V: a V block read with K's scale is then wrong by a large factor.
        float[] k = Data(T * kvElems, 21, 3f), v = Data(T * kvElems, 22, 0.2f), q = Data(T * NH * D, 23);
        var (kq, kDeq) = RefQuant(k); var (vq, vDeq) = RefQuant(v);
        int[] pos = Enumerable.Range(0, T).ToArray();
        int[] selOne = [0, 2, 3, 5, 8, 9];
        var sel = new int[T * bud];
        if (sparse) for (int r = 0; r < T; r++) Array.Copy(selOne, 0, sel, r * bud, bud);
        nint dk = Up(kq), dv = Up(vq), dq = Up(q), dpos = Up(pos), dsel = Up(sel), dout = Alloc((long)T * NH * D * sizeof(float));
        try
        {
            double Run(int mutant)
            {
                kernels.LaunchQ4eQsaAttentionQ8(dq, Q4ePageTables.Single(dk), Q4ePageTables.Single(dv), sparse ? dsel : 0, dpos, dout, 0, T, NH, NKV, D, Bs, bud, 1f / MathF.Sqrt(D), mutant, Q4ePageTables.SingleShift, stream.Handle);
                stream.Synchronize();
                var o = Down<float>(dout, T * NH * D);
                double worst = 0;
                for (int tok = 0; tok < T; tok++)
                    for (int h = 0; h < NH; h++)
                    {
                        var want = RefAttention(q, kDeq, vDeq, pos, selOne, bud, tok, h);
                        worst = Math.Max(worst, RelL2(want, o.AsSpan((tok * NH + h) * D, D).ToArray()));
                    }
                return worst;
            }
            double healthy = Run(0), wrongScale = Run(1), vWithK = Run(3);
            output.WriteLine($"sparse={sparse}: healthy worst relL2 {healthy:E3}; wrong scale index {wrongScale:E3}; V with K's scale {vWithK:E3}");
            Assert.True(healthy < 1e-5, $"healthy relL2 {healthy:E3}");
            Assert.True(wrongScale > 1e-2, $"wrong-scale-index mutant survived ({wrongScale:E3})");
            Assert.True(vWithK > 1e-2, $"V-with-K-scale mutant survived ({vWithK:E3})");
        }
        finally { foreach (var d in new[] { dk, dv, dq, dpos, dsel, dout }) CudaDriverApi.cuMemFree_v2(d); }
    }

    private static Q4eGeometry Geometry => Qwen4ExpRandomGguf.Tiny with { Budget = 16, Context = 256, Layers = 8 };   // 2 QSA layers, kv row 64, sparse past 20 tokens

    private static float[] Rows(DotLLM.Core.Tensors.ITensor t, int from) => Enumerable.Range(from, t.Shape[0] - from).SelectMany(r => Q4eCudaRig.Row(t, r)).ToArray();

    /// <summary>
    /// Whole model on the sparse fixture: prefill then decode through a cached Q8_0 K/V handle tracks the CPU host running a Q8_0 engine cache (decode rows read
    /// only quantised history on both) and stays near the F16 reference; the three kernel mutants move the logits.
    /// </summary>
    [SkippableFact]
    public void Model_Q8Kv_TracksCpuQ8Cache_AndMutantsMoveTheLogits()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(Qwen4ExpRandomGguf.Build(Geometry, Q4eQuant.F32));
        using var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Reference, out var cg);
        using var _ = cg;
        Skip.IfNot(cuda.Q8KvAvailableForTest, "no Q8_0 kernels in qwen4exp.ptx");
        int V = rig.Config.VocabSize, T = 70, Steps = 6;
        var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 5);
        var pos = Enumerable.Range(0, T).ToArray();
        var geom = KvGeometry.FromConfig(rig.Config);

        // CPU references: F32 cache, and Q8_0 engine cache with no fp32 window.
        float[] CpuRun(IKvCache kv)
        {
            rig.Cpu.ResetSequenceState();
            using (rig.Cpu.Forward(ids, pos, -1, kv)) { }
            var all = new List<float>();
            for (int s = 0; s < Steps; s++) { using var t = rig.Cpu.Forward([(s * 5 + 1) % V], [T + s], -1, kv); all.AddRange(Q4eCudaRig.Row(t, 0)); }
            return [.. all];
        }
        float[] cpuF32, cpuQ8;
        using (var kv = new SimpleKvCache(geom, 128)) cpuF32 = CpuRun(kv);
        using (var kv = new QuantizedKvCache(geom, 128, KvCacheDType.Q8_0, KvCacheDType.Q8_0, 0)) cpuQ8 = CpuRun(kv);

        float[] CudaRun(bool q8, CudaQwen3MoeHybridTransformerModel.Q4Mutant mutant)
        {
            cuda.Q4eKvQ8 = q8; cuda.Q4Mutation = mutant;
            var kv = cuda.CreateKvCache(128);
            using (cuda.Forward(ids, pos, -1, kv)) { }
            var all = new List<float>();
            for (int s = 0; s < Steps; s++) { using var t = cuda.Forward([(s * 5 + 1) % V], [T + s], -1, kv); all.AddRange(Q4eCudaRig.Row(t, 0)); }
            return [.. all];
        }
        var f16 = CudaRun(false, CudaQwen3MoeHybridTransformerModel.Q4Mutant.None);
        var q8 = CudaRun(true, CudaQwen3MoeHybridTransformerModel.Q4Mutant.None);
        long bytesF16 = 0, bytesQ8 = 0;
        cuda.Q4eKvQ8 = false; bytesF16 = cuda.KvBytesPerToken; cuda.Q4eKvQ8 = true; bytesQ8 = cuda.KvBytesPerToken;

        double f16VsCpu = RelL2(cpuF32, f16), q8VsCpuF32 = RelL2(cpuF32, q8), q8VsCpuQ8 = RelL2(cpuQ8, q8), cpuQ8VsF32 = RelL2(cpuF32, cpuQ8);
        output.WriteLine($"decode logits relL2: CUDA f16 vs CPU f32 {f16VsCpu:E3}; CUDA q8 vs CPU f32 {q8VsCpuF32:E3}; CUDA q8 vs CPU q8 {q8VsCpuQ8:E3}; CPU q8 vs CPU f32 {cpuQ8VsF32:E3}");
        output.WriteLine($"K/V bytes per token (this fixture): f16 {bytesF16}, q8_0 {bytesQ8}");
        Assert.Equal(2L * 2 * 64 * 2, bytesF16);                 // 2 QSA layers x K,V x 64 elements x 2 B
        Assert.Equal(2L * 2 * 2 * 34, bytesQ8);                  // 2 layers x K,V x 2 blocks x 34 B
        Assert.True(q8VsCpuF32 > 2 * f16VsCpu, $"control: quantisation must be visible (q8 {q8VsCpuF32:E3} vs f16 {f16VsCpu:E3})");
        Assert.True(q8VsCpuQ8 < 0.5 * q8VsCpuF32 || q8VsCpuQ8 < 3 * cpuQ8VsF32, $"CUDA q8 is no closer to the CPU q8 cache ({q8VsCpuQ8:E3}) than to F32 ({q8VsCpuF32:E3})");

        foreach (var m in new[] { CudaQwen3MoeHybridTransformerModel.Q4Mutant.Q8Truncate, CudaQwen3MoeHybridTransformerModel.Q4Mutant.Q8WrongScaleIndex, CudaQwen3MoeHybridTransformerModel.Q4Mutant.Q8VReadsKScale })
        {
            double moved = RelL2(q8, CudaRun(true, m));
            output.WriteLine($"mutant {m}: logits move {moved:E3} from healthy q8 (healthy q8 vs f32 {q8VsCpuF32:E3})");
            Assert.True(moved > 0.5 * q8VsCpuF32, $"mutant {m} survived: logits moved only {moved:E3}");
        }
        cuda.Q4Mutation = CudaQwen3MoeHybridTransformerModel.Q4Mutant.None;
    }
}
