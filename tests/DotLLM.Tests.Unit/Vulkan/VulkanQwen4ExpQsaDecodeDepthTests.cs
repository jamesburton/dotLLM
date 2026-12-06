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
}
