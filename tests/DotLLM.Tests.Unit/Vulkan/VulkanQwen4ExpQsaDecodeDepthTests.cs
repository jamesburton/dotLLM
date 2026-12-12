using System.Runtime.InteropServices;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2239 decode depth: the two QSA decode kernels that replace per-query-head / thread-0 work.
/// <list type="bullet">
/// <item><c>qsa_attention_gqa_f16kv</c> (one workgroup per KV head, every listed K / V row read once for all its query heads) against the
/// per-head F16 gather on identical inputs, at the Qwen4-35B geometry (16 / 2 heads, head_dim 256, 4-token blocks, 512-block budget), dense
/// and sparse queries, 1-15 rows (decode and MTP verify), ragged splits. Only the float summation order differs, so the bound is tight.</item>
/// <item><c>qsa_select_f32_v2</c> (workgroup prefix sums) against v1 and the oracle order (score desc, index asc): the exact set, ties included.</item>
/// </list>
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpQsaDecodeDepthTests
{
    private readonly ITestOutputHelper _out;
    public VulkanQwen4ExpQsaDecodeDepthTests(ITestOutputHelper output) => _out = output;

    private static float[] Rand(Random rng, long n, float scale)
    {
        var a = new float[n];
        for (long i = 0; i < n; i++) a[i] = scale * (float)(rng.NextDouble() * 2 - 1);
        return a;
    }

    private static uint[] PackHalves(float[] x)
    {
        var w = new uint[x.Length / 2];
        for (int i = 0; i < w.Length; i++)
            w[i] = BitConverter.HalfToUInt16Bits((Half)x[2 * i]) | ((uint)BitConverter.HalfToUInt16Bits((Half)x[2 * i + 1]) << 16);
        return w;
    }

    private static void Run(VulkanDevice d, Action<nint> record)
    {
        using var ctx = d.CreateSubmitContext();
        ctx.Begin();
        KernelSupport.HostToComputeBarrier(ctx.CommandBuffer);
        record(ctx.CommandBuffer);
        KernelSupport.ComputeToHostBarrier(ctx.CommandBuffer);
        ctx.SubmitAndWait();
    }

    [SkippableTheory]
    [InlineData(16, 2, 4, 512, 8192, 1, 0)]      // Qwen4-35B decode at depth 8K: sparse, auto splits
    [InlineData(16, 2, 4, 512, 8192, 1, 7)]      // ragged splits (a split ends mid-tile, mid-block)
    [InlineData(16, 2, 4, 512, 8192, 5, 0)]      // MTP verify rows
    [InlineData(16, 2, 4, 512, 2053, 3, 0)]      // rows straddling the dense limit (dense and sparse queries in one dispatch)
    [InlineData(16, 2, 4, 512, 515, 1, 0)]       // dense regime, depth 512
    [InlineData(16, 2, 4, 512, 37, 2, 64)]       // more splits than keys: empty splits must stay inert
    [InlineData(16, 2, 4, 512, 4099, 15, 3)]     // the widest small-row sub-chunk
    [InlineData(8, 2, 4, 512, 8192, 2, 0)]       // 4 query heads per KV head: unused group slots stay inert
    [InlineData(16, 2, 64, 8, 700, 2, 0)]        // released-checkpoint block shape (64-token blocks, 8-block budget)
    public void GqaGather_MatchesThePerHeadGather(int heads, int kvHeads, int blockSize, int budget, int tokens, int Q, int splits)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var k = Qwen4ExpQsaKernels.Create(device, spvDir);
        Skip.IfNot(k.F16Supported, "F16 SPIR-V twins not built");
        const int headDim = 256;
        Skip.IfNot(k.UsesGqaGather(VulkanKvStorage.F16, Q, heads, kvHeads, headDim), "grouped gather not available on this device");
        var rng = new Random(2239 + heads * 7 + tokens + Q);
        int kvStride = kvHeads * headDim, first = tokens - Q;
        int gSplits = splits > 0 ? splits : Qwen4ExpQsaKernels.GqaSplitsFor(Q, kvHeads);
        const int refSplits = 16;
        var q = Rand(rng, (long)Q * heads * headDim, 1f);
        var kk = Rand(rng, (long)tokens * kvStride, 1f);
        var vv = Rand(rng, (long)tokens * kvStride, 2f);
        var sel = new int[Q * budget];
        for (int tq = 0; tq < Q; tq++)
        {
            int nb = (first + tq + 1) / blockSize;
            var ids = Enumerable.Range(0, nb).OrderBy(_ => rng.Next()).Take(budget).OrderBy(x => x).ToArray();
            for (int i = 0; i < budget; i++) sel[tq * budget + i] = i < ids.Length ? ids[i] : 0;
        }
        long partRows = (long)Q * heads * Math.Max(gSplits, refSplits);
        using var bQ = device.AllocateDeviceLocal(q.Length * 4L);
        using var bK = device.AllocateDeviceLocal(kk.Length * 2L);
        using var bV = device.AllocateDeviceLocal(vv.Length * 2L);
        using var bSel = device.AllocateDeviceLocal(sel.Length * 4L);
        using var bPart = device.AllocateDeviceLocal(partRows * headDim * 4);
        using var bMs = device.AllocateDeviceLocal(partRows * 2 * 4);
        using var bRef = device.AllocateDeviceLocal((long)Q * heads * headDim * 4);
        using var bGqa = device.AllocateDeviceLocal((long)Q * heads * headDim * 4);
        device.Upload(q, bQ);
        device.Upload(MemoryMarshal.AsBytes<uint>(PackHalves(kk)), bK);
        device.Upload(MemoryMarshal.AsBytes<uint>(PackHalves(vv)), bV);
        device.Upload(MemoryMarshal.AsBytes<int>(sel), bSel);
        void Attn(VulkanDevice.Buffer o, bool gqa, int s)
        {
            bool saved = Qwen4ExpQsaKernels.GqaGather;
            Qwen4ExpQsaKernels.GqaGather = gqa;
            try { Run(device, cmd => k.RecordAttention(cmd, bQ, bK, bV, bSel, bPart, bMs, o, 0, Q, first, heads, kvHeads, headDim, blockSize, budget, s, VulkanKvStorage.F16)); }
            finally { Qwen4ExpQsaKernels.GqaGather = saved; }
        }
        long before = k.GqaAttentionDispatches;
        Attn(bRef, false, refSplits);
        Assert.Equal(before, k.GqaAttentionDispatches);
        Attn(bGqa, true, gSplits);
        Assert.Equal(before + 1, k.GqaAttentionDispatches);
        var a = new float[Q * heads * headDim]; var b = new float[a.Length];
        device.Download(bRef, a); device.Download(bGqa, b);
        // Per (query, head): a wrong head -> group mapping or a lost key shows up in one row, which an aggregate could hide.
        double worst = 0;
        for (int tq = 0; tq < Q; tq++)
            for (int h = 0; h < heads; h++)
            {
                double n = 0, den = 0;
                for (int d = 0; d < headDim; d++)
                {
                    int i = (tq * heads + h) * headDim + d;
                    double e = a[i] - b[i]; n += e * e; den += (double)a[i] * a[i];
                }
                worst = Math.Max(worst, Math.Sqrt(n / Math.Max(den, 1e-30)));
            }
        _out.WriteLine($"heads {heads}/{kvHeads} block {blockSize} budget {budget} tokens {tokens} rows {Q} splits {gSplits} (ref {refSplits}): worst per-(query, head) relL2 {worst:E2}");
        // Summation order only (F32 everywhere, same F16 inputs): ~1e-7. One key more or less out of ~2K moves a row by ~1e-2.
        Assert.True(worst < 2e-5, $"grouped gather diverges from the per-head gather: {worst:E2}");
        Assert.True(a.Any(v => Math.Abs(v) > 1e-3), "control: output is all ~0, the comparison proves nothing");
    }

    private static int[] OracleSelect(float[] scores, int nb, int budget)
    {
        var order = Enumerable.Range(0, nb).ToArray();
        Array.Sort(order, (x, y) => { int c = scores[y].CompareTo(scores[x]); return c != 0 ? c : x.CompareTo(y); });
        var s = order.Take(budget).ToArray();
        Array.Sort(s);
        return s;
    }

    [SkippableTheory]
    [InlineData("random", 2048, 512, 1)]      // Qwen4-35B at depth 8K
    [InlineData("random", 4096, 512, 2)]      // depth 16K
    [InlineData("random", 513, 512, 3)]       // one block above the budget
    [InlineData("random", 65536, 512, 4)]     // 262K tokens
    [InlineData("ties", 3000, 512, 5)]        // a handful of values: the lower-index tie rule decides the set
    [InlineData("tiesboundary", 2048, 512, 6)] // the threshold value is shared by blocks on both sides of the cut, spread over many invocations
    [InlineData("allequal", 2000, 512, 7)]
    [InlineData("zeros", 1500, 512, 8)]
    [InlineData("ties", 700, 32, 9)]
    public void SelectV2_MatchesV1AndTheOracle_ExactSet(string kind, int nb, int budget, int seed)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var k = Qwen4ExpQsaKernels.Create(device, spvDir);
        const int Block = 4;
        var rng = new Random(seed);
        var scores = new float[nb];
        for (int b = 0; b < nb; b++)
            scores[b] = kind switch
            {
                "random" => (float)rng.NextDouble() * 3f,
                "ties" => rng.Next(0, 6) * 0.5f,
                "tiesboundary" => b % 3 == 0 ? 1f : (rng.Next(0, 2) == 0 ? 2f + (float)rng.NextDouble() : 0.5f * (float)rng.NextDouble()),
                "allequal" => 1.25f,
                "zeros" => rng.Next(0, 5) == 0 ? (float)rng.NextDouble() : 0f,
                _ => 0f,
            };
        using var bScores = device.AllocateDeviceLocal(nb * 4L);
        using var bSel = device.AllocateDeviceLocal(budget * 4L);
        device.Upload(scores, bScores);
        int[] Select(bool v2)
        {
            bool saved = Qwen4ExpQsaKernels.SelectV2;
            Qwen4ExpQsaKernels.SelectV2 = v2;
            try
            {
                var init = new int[budget];
                Array.Fill(init, -7);
                device.Upload(MemoryMarshal.AsBytes<int>(init), bSel);
                Run(device, cmd => k.RecordSelect(cmd, bScores, bSel, 0, 1, nb * Block - 1, Block, budget, nb));
                var raw = new float[budget];
                device.Download(bSel, raw);
                return MemoryMarshal.Cast<float, int>(raw).ToArray();
            }
            finally { Qwen4ExpQsaKernels.SelectV2 = saved; }
        }
        var want = OracleSelect(scores, nb, budget);
        Assert.Equal(want, Select(false));
        Assert.Equal(want, Select(true));
        _out.WriteLine($"{kind} nb={nb} budget={budget}: v1 == v2 == oracle (exact set, ascending)");
    }

    [SkippableTheory]
    [InlineData(4, 128, 2048, 1)]     // Qwen4-35B decode at depth 8K
    [InlineData(4, 128, 4097, 3)]     // depth 16K, ragged last tile, MTP verify rows
    [InlineData(4, 128, 600, 2)]      // just above the budget
    [InlineData(3, 64, 1000, 2)]      // narrower key (unused lane slots)
    public void ScoreV2_MatchesV1(int heads, int dim, int nb, int Q)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var k = Qwen4ExpQsaKernels.Create(device, spvDir);
        const int Block = 4, Budget = 512;
        var rng = new Random(nb + Q);
        int nbCap = nb + 5, firstPos = nb * Block - Q;   // the last query sees nb complete blocks
        var iq = Rand(rng, (long)Q * heads * dim, 1f);
        var pooled = Rand(rng, (long)nbCap * dim, 1f);
        using var bIq = device.AllocateDeviceLocal(iq.Length * 4L);
        using var bPooled = device.AllocateDeviceLocal(pooled.Length * 4L);
        using var bScores = device.AllocateDeviceLocal((long)Q * nbCap * 4);
        device.Upload(iq, bIq);
        device.Upload(pooled, bPooled);
        float[] Score(bool v2)
        {
            bool saved = Qwen4ExpQsaKernels.ScoreV2;
            Qwen4ExpQsaKernels.ScoreV2 = v2;
            try
            {
                device.Upload(new float[Q * nbCap], bScores);
                Run(device, cmd => k.RecordScore(cmd, bIq, bPooled, bScores, 0, Q, firstPos, heads, dim, Block, Math.Min(Budget, nb - 1), nbCap, nb));
                var r = new float[Q * nbCap];
                device.Download(bScores, r);
                return r;
            }
            finally { Qwen4ExpQsaKernels.ScoreV2 = saved; }
        }
        var a = Score(false); var b = Score(true);
        int same = 0, total = 0; double worst = 0;
        for (int q = 0; q < Q; q++)
        {
            int nbq = (firstPos + q + 1) / Block;
            for (int i = 0; i < nbq; i++)
            {
                float x = a[q * nbCap + i], y = b[q * nbCap + i];
                total++;
                if (BitConverter.SingleToInt32Bits(x) == BitConverter.SingleToInt32Bits(y)) same++;
                worst = Math.Max(worst, Math.Abs(x - y) / Math.Max(Math.Abs(x), 1e-6));
            }
        }
        _out.WriteLine($"heads {heads} dim {dim} nb {nb} rows {Q}: {same}/{total} scores bit-identical, worst relative diff {worst:E2}");
        Assert.True(total > 0 && a.Any(v => v > 0), "control: no scores were written");
        // Same per-lane products in the same order: measured bit-identical on gfx1151, so selection cannot move.
        Assert.True(same == total, $"score v2 is not bit-identical to v1: {total - same} of {total} differ, worst relative {worst:E2}");
    }
    [SkippableTheory]
    [InlineData(128, 512, 2048, true)]    // Qwen4-35B: k_proj 128 rows + q_proj 4 x 128 rows, hidden 2048 (sparse forward)
    [InlineData(128, 512, 2048, false)]   // dense forward: k projection only
    [InlineData(40, 24, 72, true)]        // ragged: rows not a multiple of the rows per workgroup, K = 9 x 8
    public void IndexerGemv2_MatchesDoubleReference(int mk, int mq, int k, bool withQ)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        using var device = VulkanDevice.Create();
        using var kern = Qwen4ExpQsaKernels.Create(device, spvDir);
        Skip.IfNot(kern.IndexerGemv2Supported(k), "fused indexer GEMV not available");
        var rng = new Random(mk * 31 + mq + k);
        static ushort Bf(float v) => (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16);   // truncation: the reference reads the same bits
        static float FromBf(ushort b) => BitConverter.UInt32BitsToSingle((uint)b << 16);
        ushort[] Mat(int rows) { var m = new ushort[rows * k]; for (int i = 0; i < m.Length; i++) m[i] = Bf(0.1f * (float)(rng.NextDouble() * 2 - 1)); return m; }
        var wk = Mat(mk); var wq = Mat(mq);
        var x = Rand(rng, k, 1f);
        using var bWk = device.AllocateDeviceLocal(wk.Length * 2L);
        using var bWq = device.AllocateDeviceLocal(wq.Length * 2L);
        using var bX = device.AllocateDeviceLocal(k * 4L);
        using var bYk = device.AllocateDeviceLocal(mk * 4L);
        using var bYq = device.AllocateDeviceLocal(mq * 4L);
        device.Upload(MemoryMarshal.AsBytes<ushort>(wk), bWk);
        device.Upload(MemoryMarshal.AsBytes<ushort>(wq), bWq);
        device.Upload(x, bX);
        var poison = Enumerable.Repeat(-777f, mq).ToArray();
        device.Upload(poison, bYq);
        Run(device, cmd => kern.RecordIndexerProjections(cmd, bWk, bX, bYk, mk, withQ ? bWq : null, withQ ? bYq : null, mq, k));
        var yk = new float[mk]; var yq = new float[mq];
        device.Download(bYk, yk); device.Download(bYq, yq);
        double Worst(ushort[] w, float[] y, int rows)
        {
            double worst = 0;
            for (int r = 0; r < rows; r++)
            {
                double refv = 0, mag = 0;
                for (int i = 0; i < k; i++) { double p = (double)FromBf(w[r * k + i]) * x[i]; refv += p; mag += Math.Abs(p); }
                worst = Math.Max(worst, Math.Abs(y[r] - refv) / Math.Max(mag, 1e-30));
            }
            return worst;
        }
        double ek = Worst(wk, yk, mk);
        _out.WriteLine($"k rows {mk} q rows {mq} K {k} withQ {withQ}: worst |err| / sum|terms| k {ek:E2}" + (withQ ? $", q {Worst(wq, yq, mq):E2}" : ""));
        Assert.True(ek < 1e-6, $"k projection wrong: {ek:E2}");
        if (withQ) Assert.True(Worst(wq, yq, mq) < 1e-6, "q projection wrong");
        else Assert.All(yq, v => Assert.Equal(-777f, v));   // a dense forward must not touch the q output
    }

    /// <summary>
    /// The merge rewrite (weights exp(m_s - M) once per workgroup in LDS) claims a BIT-identical output. Runs the same attention partials through the
    /// current <c>qsa_merge_f32</c> and through the pre-#2239 SPIR-V (fixture) and compares every output float's bits, across split counts that
    /// include empty splits (NEG_INF max), the per-head gather and the grouped gather.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, 16, 8192, 1)]
    [InlineData(true, 64, 8192, 1)]
    [InlineData(true, 64, 37, 2)]      // far more splits than keys: most splits empty
    [InlineData(true, 7, 4099, 5)]
    [InlineData(true, 1, 515, 3)]
    public void MergeRewrite_IsBitIdenticalToThePre2239Merge(bool gqa, int splits, int tokens, int Q)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        string oldSpv = Path.Combine(AppContext.BaseDirectory, "Vulkan", "Fixtures", "qsa_merge_f32_pre2239.spv");
        Skip.IfNot(File.Exists(oldSpv), "pre-2239 merge fixture missing");
        string tmp = Path.Combine(Path.GetTempPath(), "dotllm-merge-old-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmp);
        try
        {
            foreach (var f in Directory.EnumerateFiles(spvDir, "*.spv")) File.Copy(f, Path.Combine(tmp, Path.GetFileName(f)));
            File.Copy(oldSpv, Path.Combine(tmp, "qsa_merge_f32.spv"), overwrite: true);
            using var device = VulkanDevice.Create();
            using var kNew = Qwen4ExpQsaKernels.Create(device, spvDir);
            using var kOld = Qwen4ExpQsaKernels.Create(device, tmp);
            Skip.IfNot(kNew.F16Supported, "F16 SPIR-V twins not built");
            const int heads = 16, kvHeads = 2, headDim = 256, blockSize = 4, budget = 512;
            Skip.If(gqa && !kNew.UsesGqaGather(VulkanKvStorage.F16, Q, heads, kvHeads, headDim), "grouped gather not available on this device");
            var rng = new Random(22390 + tokens + Q + splits);
            int kvStride = kvHeads * headDim, first = tokens - Q;
            var q = Rand(rng, (long)Q * heads * headDim, 1f);
            var kk = Rand(rng, (long)tokens * kvStride, 1f);
            var vv = Rand(rng, (long)tokens * kvStride, 2f);
            var sel = new int[Q * budget];
            for (int tq = 0; tq < Q; tq++)
            {
                int nb = (first + tq + 1) / blockSize;
                var ids = Enumerable.Range(0, nb).OrderBy(_ => rng.Next()).Take(budget).OrderBy(x => x).ToArray();
                for (int i = 0; i < budget; i++) sel[tq * budget + i] = i < ids.Length ? ids[i] : 0;
            }
            long partRows = (long)Q * heads * Math.Max(splits, 1);
            using var bQ = device.AllocateDeviceLocal(q.Length * 4L);
            using var bK = device.AllocateDeviceLocal(kk.Length * 2L);
            using var bV = device.AllocateDeviceLocal(vv.Length * 2L);
            using var bSel = device.AllocateDeviceLocal(sel.Length * 4L);
            using var bPart = device.AllocateDeviceLocal(partRows * headDim * 4);
            using var bMs = device.AllocateDeviceLocal(partRows * 2 * 4);
            using var bA = device.AllocateDeviceLocal((long)Q * heads * headDim * 4);
            using var bB = device.AllocateDeviceLocal((long)Q * heads * headDim * 4);
            device.Upload(q, bQ);
            device.Upload(MemoryMarshal.AsBytes<uint>(PackHalves(kk)), bK);
            device.Upload(MemoryMarshal.AsBytes<uint>(PackHalves(vv)), bV);
            device.Upload(MemoryMarshal.AsBytes<int>(sel), bSel);
            bool saved = Qwen4ExpQsaKernels.GqaGather;
            Qwen4ExpQsaKernels.GqaGather = gqa;
            try
            {
                Run(device, cmd => kOld.RecordAttention(cmd, bQ, bK, bV, bSel, bPart, bMs, bA, 0, Q, first, heads, kvHeads, headDim, blockSize, budget, splits, VulkanKvStorage.F16));
                Run(device, cmd => kNew.RecordAttention(cmd, bQ, bK, bV, bSel, bPart, bMs, bB, 0, Q, first, heads, kvHeads, headDim, blockSize, budget, splits, VulkanKvStorage.F16));
            }
            finally { Qwen4ExpQsaKernels.GqaGather = saved; }
            var a = new float[Q * heads * headDim]; var b = new float[a.Length];
            device.Download(bA, a); device.Download(bB, b);
            int diff = 0;
            for (int i = 0; i < a.Length; i++) if (BitConverter.SingleToUInt32Bits(a[i]) != BitConverter.SingleToUInt32Bits(b[i])) diff++;
            _out.WriteLine($"gqa {gqa} splits {splits} tokens {tokens} rows {Q}: {diff} of {a.Length} floats differ in bits");
            Assert.Equal(0, diff);
            Assert.True(a.Any(v => Math.Abs(v) > 1e-3), "control: output is all ~0");
        }
        finally { try { Directory.Delete(tmp, true); } catch { } }
    }
}
