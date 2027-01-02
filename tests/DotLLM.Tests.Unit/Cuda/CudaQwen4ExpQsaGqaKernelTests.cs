using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The GQA-grouped QSA gather (<c>q4e_qsa_attention_gqa</c> + <c>q4e_qsa_merge</c>, #2239) against the per-head gather it replaces (<c>q4e_qsa_attention</c>, itself validated
/// against the CPU oracle by <c>CudaQwen4ExpParityTests</c>), on shapes where <c>numHeads / numKvHeads &gt; 1</c> is non-degenerate (G = 8, 4 and 3, so a wrong query-head to KV-head
/// mapping changes the output), 1..15 rows, dense and sparse rows, the dense / sparse boundary, an empty partial tail, a single-key row, ragged and empty splits (the rows of one launch have
/// different key counts under one split count) and a non-zero <c>row0</c>. Every case is scored per (row, head) as relative L2 against the per-head kernel.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen4ExpQsaGqaKernelTests(ITestOutputHelper output)
{
    private const int D = 256;
    /// <summary>The grouped kernel stores each split's normalised O in F16 (the signed-off split-KV pattern) and sums in a different F32 order; the per-head kernel is all F32. Worst measured value and the mutants' values: see the PR.</summary>
    private const double RelL2Bound = 2e-3;

    public sealed record Case(string Name, int NH, int NKv, int Bs, int Budget, int[] Positions, int Row0, bool Sharp, int Seed);

    private static int[] Run(int first, int count) => Enumerable.Range(first, count).ToArray();

    public static IEnumerable<object[]> Cases()
    {
        // bs 16, budget 8: dense up to nb == 8 (positions 0..143), sparse from position 143 (nb 9, empty tail) on; at most 8 * 16 + 15 = 143 keys.
        yield return [new Case("g8-dense-1row", 16, 2, 16, 8, [100], 0, false, 1)];
        yield return [new Case("g8-single-key", 16, 2, 16, 8, [0], 0, false, 2)];
        yield return [new Case("g8-sparse-partial-tail-1row", 16, 2, 16, 8, [300], 0, false, 3)];
        yield return [new Case("g8-boundary-9rows", 16, 2, 16, 8, Run(138, 9), 0, false, 4)];                    // dense -> sparse inside one launch, tail 0 at 143
        yield return [new Case("g8-ragged-splits-5rows", 16, 2, 16, 8, [3, 40, 143, 200, 330], 0, false, 5)];  // 4 .. 143 keys under one split count (empty splits)
        yield return [new Case("g8-15rows-row0", 16, 2, 16, 8, Run(500, 17), 2, false, 6)];                    // rows 2..16, row0 != 0
        yield return [new Case("g8-sharp-softmax", 16, 2, 16, 8, Run(280, 4), 0, true, 7)];
        yield return [new Case("g4-4rows", 8, 2, 16, 8, Run(150, 4), 0, false, 8)];
        yield return [new Case("g3-3rows", 6, 2, 16, 8, Run(95, 3), 0, true, 9)];                              // G = 3: the 8-wide head slots are padded
        yield return [new Case("g8-qsa-budget-1row", 16, 2, 64, 32, [8200], 0, false, 10)];                    // the shipping budget, 2057 keys: 32 splits of 65 (not a multiple of 4)
        yield return [new Case("g8-qsa-budget-ragged-3rows", 16, 2, 64, 32, [2000, 2175, 9000], 0, false, 11)];
        yield return [new Case("g8-qsa-budget-15rows", 16, 2, 64, 32, Run(6000, 15), 0, true, 12)];
    }

    [Fact]
    public void Gate_RejectsShapesTheKernelDoesNotServe()
    {
        Assert.True(CudaKernels.Qwen4ExpGqaSupports(1, 16, 2, 256));
        Assert.True(CudaKernels.Qwen4ExpGqaSupports(15, 16, 2, 256));
        Assert.False(CudaKernels.Qwen4ExpGqaSupports(16, 16, 2, 256));   // 16+ rows: the prefill path
        Assert.False(CudaKernels.Qwen4ExpGqaSupports(1, 16, 16, 256));   // G = 1: nothing to share
        Assert.False(CudaKernels.Qwen4ExpGqaSupports(1, 32, 2, 256));    // G = 16 > 8
        Assert.False(CudaKernels.Qwen4ExpGqaSupports(1, 16, 2, 128));    // head_dim
    }

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void Grouped_MatchesPerHead(Case c)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var (worst, worstAt) = Compare(ptx, c, grouped: true);
        output.WriteLine($"{c.Name}: worst relL2 {worst:E2} at {worstAt} (bound {RelL2Bound:E0})");
        Assert.True(worst < RelL2Bound, $"{c.Name}: relL2 {worst:E3} at {worstAt} above {RelL2Bound:E0}");
    }

    /// <summary>The comparison can fail: the per-head kernel against itself on a different seed is far above the bound (a wrong-data control for the metric).</summary>
    [SkippableFact]
    public void Metric_SeesDifferentData()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var c = new Case("control", 16, 2, 16, 8, Run(280, 4), 0, false, 21);
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptx);
        float[] a = RunKernel(kernels, stream, c, grouped: false), b = RunKernel(kernels, stream, c with { Seed = 22 }, grouped: false);
        double worst = WorstRelL2(a, b, c);
        output.WriteLine($"control relL2 {worst:E2}");
        Assert.True(worst > 100 * RelL2Bound);
    }

    /// <summary>
    /// Isolated gather timing (one layer, 1 row and 8 rows, the shipping budget 32 x 64) at depth 512 / 4K / 8K / 16K, per-head (A) against grouped (B), same process, ABBA blocks of 200 launches.
    /// Opt-in: <c>DOTLLM_Q4E_GQA_BENCH=1</c> (it needs the GPU to itself).
    /// </summary>
    [SkippableFact]
    public void Gather_MicroBench_AtDepth()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_Q4E_GQA_BENCH") == "1", "set DOTLLM_Q4E_GQA_BENCH=1 to run the gather micro-benchmark");
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        const int NH = 16, NKv = 2, Bs = 64, Budget = 32, MaxLen = 16400;
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptx);
        var rng = new Random(5);
        var kc = new Half[(long)MaxLen * NKv * D]; var vc = new Half[kc.Length];
        for (long i = 0; i < kc.Length; i++) { kc[i] = (Half)(float)(rng.NextDouble() * 2 - 1); vc[i] = (Half)(float)(rng.NextDouble() * 2 - 1); }
        var q = new float[8 * NH * D]; for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() * 2 - 1);
        nint dK = Up(kc), dV = Up(vc), dQ = Up(q), dOut = Up(new float[q.Length]);
        var sel = new int[8 * Budget];
        foreach (int rows in new[] { 1, 8 })
            foreach (int depth in new[] { 512, 4096, 8192, 16384 })
            {
                int[] pos = Enumerable.Range(depth - rows, rows).ToArray();
                int nb = (pos[^1] + 1) / Bs;
                for (int r = 0; r < rows; r++) for (int b = 0; b < Budget; b++) sel[r * Budget + b] = nb > Budget ? (int)((long)b * (nb - 1) / (Budget - 1)) : 0;
                nint dSel = Up(sel), dPos = Up(pos);
                int maxKeys = pos.Max(p => KeyCount(p, Bs, Budget));
                int splits = CudaKernels.Qwen4ExpGqaSplits(rows, NKv, maxKeys);
                CudaDriverApi.cuMemAlloc_v2(out nint dPart, (nuint)CudaKernels.Qwen4ExpGqaPartialBytes(rows, NH, splits)).ThrowOnError();
                void Launch(bool grouped)
                {
                    if (grouped) kernels.LaunchQ4eQsaAttentionGqa(dQ, Q4ePageTables.Single(dK), Q4ePageTables.Single(dV), dSel, dPos, dOut, dPart, 0, rows, NH, NKv, D, Bs, Budget, 0.0625f, maxKeys, Q4ePageTables.SingleShift, stream.Handle);
                    else kernels.LaunchQ4eQsaAttention(dQ, Q4ePageTables.Single(dK), Q4ePageTables.Single(dV), dSel, dPos, dOut, 0, rows, NH, NKv, D, Bs, Budget, 0.0625f, Q4ePageTables.SingleShift, stream.Handle);
                }
                double Block(bool grouped)
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int i = 0; i < 200; i++) Launch(grouped);
                    stream.Synchronize();
                    return sw.Elapsed.TotalMilliseconds / 200 * 1000;   // us per launch
                }
                Block(false); Block(true);
                var a = new List<double>(); var bb = new List<double>();
                for (int round = 0; round < 6; round++)
                    foreach (bool g in round % 2 == 0 ? new[] { false, true, true, false } : new[] { true, false, false, true })
                        (g ? bb : a).Add(Block(g));
                a.Sort(); bb.Sort();
                output.WriteLine($"GATHER rows {rows} depth {depth} (keys {maxKeys}, splits {splits}): per-head {a[a.Count / 2]:F1} us, grouped {bb[bb.Count / 2]:F1} us, ratio {bb[bb.Count / 2] / a[a.Count / 2]:F3}");
                CudaDriverApi.cuMemFree_v2(dSel); CudaDriverApi.cuMemFree_v2(dPos); CudaDriverApi.cuMemFree_v2(dPart);
            }
        foreach (nint p in new[] { dK, dV, dQ, dOut }) CudaDriverApi.cuMemFree_v2(p);
    }

    private (double Worst, string At) Compare(string ptx, Case c, bool grouped)
    {
        using var ctx = CudaContext.Create(0);
        using var stream = CudaStream.Create();
        using var kernels = new CudaKernels(ptx);
        Assert.True(kernels.HasQwen4Exp);
        Skip.IfNot(kernels.HasQwen4ExpQsaGqa, "qwen4exp.ptx has no grouped QSA gather");
        Assert.True(CudaKernels.Qwen4ExpGqaSupports(c.Positions.Length - c.Row0, c.NH, c.NKv, D));
        float[] want = RunKernel(kernels, stream, c, grouped: false), got = RunKernel(kernels, stream, c, grouped);
        return (WorstRelL2(want, got, c), WorstAt);
    }

    private string WorstAt = "";

    private double WorstRelL2(float[] want, float[] got, Case c)
    {
        double worst = 0;
        for (int r = c.Row0; r < c.Positions.Length; r++)
            for (int h = 0; h < c.NH; h++)
            {
                double num = 0, den = 0;
                long o = ((long)r * c.NH + h) * D;
                for (int i = 0; i < D; i++)
                {
                    double w = want[o + i], g = got[o + i];
                    if (!double.IsFinite(g)) { num = double.PositiveInfinity; break; }
                    num += (w - g) * (w - g); den += w * w;
                }
                double rel = Math.Sqrt(num / Math.Max(den, 1e-30));
                if (rel > worst) { worst = rel; WorstAt = $"row {r} head {h}"; }
            }
        return worst;
    }

    /// <summary>Runs one gather over the case's rows <c>[Row0, Positions.Length)</c> and returns the whole <c>[T, nH, 256]</c> output (untouched rows stay at the sentinel).</summary>
    private static float[] RunKernel(CudaKernels kernels, CudaStream stream, Case c, bool grouped)
    {
        int T = c.Positions.Length, rows = T - c.Row0, nH = c.NH, nKv = c.NKv;
        int maxPos = c.Positions.Max();
        int maxLen = maxPos + 40;                       // rows past the newest position hold data too: a read one key too far changes the output
        long kvElems = (long)nKv * D;
        var rng = new Random(c.Seed);
        float Gauss() => (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()));
        var q = new float[(long)T * nH * D];
        for (long i = 0; i < q.Length; i++) q[i] = Gauss() * (c.Sharp ? 1.6f : 1f);
        var kc = new Half[(long)maxLen * kvElems];
        var vc = new Half[(long)maxLen * kvElems];
        for (long i = 0; i < kc.Length; i++) { kc[i] = (Half)(Gauss() * (c.Sharp ? 1.6f : 1f)); vc[i] = (Half)Gauss(); }
        var sel = new int[Math.Max(1, rows) * c.Budget];
        for (int r = 0; r < rows; r++)
        {
            int nb = (c.Positions[c.Row0 + r] + 1) / c.Bs;
            if (nb <= c.Budget) continue;
            var ids = Enumerable.Range(0, nb).OrderBy(_ => rng.Next()).Take(c.Budget).OrderBy(x => x).ToArray();
            ids.CopyTo(sel, r * c.Budget);
        }
        var output = new float[(long)T * nH * D];
        Array.Fill(output, -777f);

        nint dQ = 0, dK = 0, dV = 0, dSel = 0, dPos = 0, dOut = 0, dPart = 0;
        try
        {
            dQ = Up(q); dK = Up(kc); dV = Up(vc); dSel = Up(sel); dPos = Up(c.Positions); dOut = Up(output);
            float scale = 1f / MathF.Sqrt(D);
            if (!grouped)
            {
                kernels.LaunchQ4eQsaAttention(dQ, Q4ePageTables.Single(dK), Q4ePageTables.Single(dV), dSel, dPos, dOut, c.Row0, rows, nH, nKv, D, c.Bs, c.Budget, scale, Q4ePageTables.SingleShift, stream.Handle);
            }
            else
            {
                int maxKeys = c.Positions.Skip(c.Row0).Max(p => KeyCount(p, c.Bs, c.Budget));
                int splits = CudaKernels.Qwen4ExpGqaSplits(rows, nKv, maxKeys);
                CudaDriverApi.cuMemAlloc_v2(out dPart, (nuint)CudaKernels.Qwen4ExpGqaPartialBytes(rows, nH, splits)).ThrowOnError();
                kernels.LaunchQ4eQsaAttentionGqa(dQ, Q4ePageTables.Single(dK), Q4ePageTables.Single(dV), dSel, dPos, dOut, dPart, c.Row0, rows, nH, nKv, D, c.Bs, c.Budget, scale, maxKeys, Q4ePageTables.SingleShift, stream.Handle);
            }
            stream.Synchronize();
            fixed (float* p = output) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, dOut, (nuint)(output.Length * sizeof(float))).ThrowOnError();
            return output;
        }
        finally
        {
            foreach (nint p in new[] { dQ, dK, dV, dSel, dPos, dOut, dPart }) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
        }
    }

    private static int KeyCount(int pos, int bs, int budget) { int nb = (pos + 1) / bs; return nb <= budget ? pos + 1 : budget * bs + (pos + 1 - nb * bs); }

    private static nint Up<T>(T[] data) where T : unmanaged
    {
        nuint bytes = (nuint)(data.Length * sizeof(T));
        CudaDriverApi.cuMemAlloc_v2(out nint d, bytes).ThrowOnError();
        fixed (T* p = data) CudaDriverApi.cuMemcpyHtoD_v2(d, (nint)p, bytes).ThrowOnError();
        return d;
    }
}

/// <summary>Host-only dispatch guards of the grouped QSA gather (no CUDA device needed, so not in the GPU category: CI runs them).</summary>
public sealed class CudaQwen4ExpQsaGqaDispatchTests
{
    private const int D = 256;

    /// <summary>
    /// The grouped kernel reads F16 K/V only: on a Q8_0 cache (#2254) the dispatch must keep the per-head Q8_0 gather for every shape the grouped gate would
    /// otherwise take, or Q8_0 blocks are read as F16. The F16 arm is the control: the same shapes DO take the grouped kernel there.
    /// </summary>
    [Fact]
    public void Dispatch_Q8KvNeverTakesTheGroupedKernel()
    {
        foreach (var (rows, nH, nKv) in new[] { (1, 16, 2), (5, 16, 2), (15, 16, 2), (3, 8, 2), (2, 6, 2) })
        {
            Assert.True(DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel.Q4QsaUsesGrouped(kvQ8: false, enabled: true, hasKernels: true, rows, nH, nKv, D));
            Assert.False(DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel.Q4QsaUsesGrouped(kvQ8: true, enabled: true, hasKernels: true, rows, nH, nKv, D));
        }
        Assert.False(DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel.Q4QsaUsesGrouped(kvQ8: false, enabled: false, hasKernels: true, 1, 16, 2, D));
        Assert.False(DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel.Q4QsaUsesGrouped(kvQ8: false, enabled: true, hasKernels: false, 1, 16, 2, D));
    }
}
