using System.Diagnostics;
using DotLLM.Cpu.Kernels;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// The CPU QSA gather (<see cref="Qwen4ExpQsa.AttendKeys"/>) now loops KV head -> key -> query head, so each cached K / V row is read once per KV head instead of once per
/// query head (#2239, the CPU twin of the grouped GPU gather). Only the loop nest changed: it must equal the per-head loop (<see cref="Qwen4ExpQsa.AttendKeysPerHead"/>) BIT FOR BIT.
/// Shapes have <c>numHeads / numKvHeads &gt; 1</c> and a different key list per KV-head slice, so a wrong head mapping, a dropped key or a misplaced score row changes the bits.
/// </summary>
public sealed class Qwen4ExpQsaGroupedGatherTests(ITestOutputHelper output)
{
    private static (float[] q, float[] k, float[] v, int[] idx) Data(int nH, int nKv, int d, int n, int rowsInCache, int seed)
    {
        var rng = new Random(seed);
        float R() => (float)(rng.NextDouble() * 2 - 1);
        var q = new float[nH * d]; for (int i = 0; i < q.Length; i++) q[i] = R() * 2;
        var k = new float[rowsInCache * nKv * d]; var v = new float[k.Length];
        for (int i = 0; i < k.Length; i++) { k[i] = R(); v[i] = R(); }
        var idx = Enumerable.Range(0, rowsInCache).OrderBy(_ => rng.Next()).Take(n).OrderBy(x => x).ToArray();
        return (q, k, v, idx);
    }

    public static IEnumerable<object[]> Shapes() =>
    [
        [16, 2, 64, 1], [16, 2, 64, 37], [16, 2, 256, 300], [8, 2, 64, 129], [6, 2, 32, 17], [4, 1, 128, 63], [12, 4, 64, 5],
    ];

    [Theory]
    [MemberData(nameof(Shapes))]
    public void Grouped_IsBitIdenticalToPerHead(int nH, int nKv, int d, int n)
    {
        var (q, k, v, idx) = Data(nH, nKv, d, n, rowsInCache: n + 11, seed: nH * 1000 + n);
        float scale = 1f / MathF.Sqrt(d);
        var want = new float[nH * d]; var got = new float[nH * d];
        Qwen4ExpQsa.AttendKeysPerHead(q, k, v, idx, nH, nKv, d, scale, want, new float[n]);
        Qwen4ExpQsa.AttendKeys(q, k, v, idx, nH, nKv, d, scale, got, new float[n * (nH / nKv)]);
        Assert.Equal(want, got);   // exact
        Assert.Contains(want, x => x != 0f);
    }

    [Fact]
    public void ShortScratch_FallsBackToPerHead_AndStillMatches()
    {
        var (q, k, v, idx) = Data(16, 2, 64, 40, 50, 9);
        var want = new float[16 * 64]; var got = new float[16 * 64];
        Qwen4ExpQsa.AttendKeysPerHead(q, k, v, idx, 16, 2, 64, 0.125f, want, new float[40]);
        Qwen4ExpQsa.AttendKeys(q, k, v, idx, 16, 2, 64, 0.125f, got, new float[40]);   // the old scratch size
        Assert.Equal(want, got);
    }

    /// <summary>The comparison can fail: the same data with the keys of the two KV heads swapped in the cache is not equal to the per-head result.</summary>
    [Fact]
    public void Comparison_SeesAWrongKvHeadMapping()
    {
        const int nH = 16, nKv = 2, d = 64, n = 37;
        var (q, k, v, idx) = Data(nH, nKv, d, n, n + 11, 3);
        var kSwapped = (float[])k.Clone();
        for (int r = 0; r < n + 11; r++)
            for (int c = 0; c < d; c++) (kSwapped[r * nKv * d + c], kSwapped[r * nKv * d + d + c]) = (kSwapped[r * nKv * d + d + c], kSwapped[r * nKv * d + c]);
        var want = new float[nH * d]; var got = new float[nH * d];
        Qwen4ExpQsa.AttendKeysPerHead(q, k, v, idx, nH, nKv, d, 0.125f, want, new float[n]);
        Qwen4ExpQsa.AttendKeys(q, kSwapped, v, idx, nH, nKv, d, 0.125f, got, new float[n * (nH / nKv)]);
        Assert.NotEqual(want, got);
    }

    /// <summary>Opt-in micro-benchmark (<c>DOTLLM_Q4E_GQA_BENCH=1</c>) at the shipping budget: 2051 keys, 16 heads over 2 KV heads, head_dim 256, F32 cache. ABBA, median.</summary>
    [Fact]
    public void MicroBench_ShippingBudget()
    {
        if (Environment.GetEnvironmentVariable("DOTLLM_Q4E_GQA_BENCH") != "1") return;
        const int nH = 16, nKv = 2, d = 256, n = 2051;
        var (q, k, v, idx) = Data(nH, nKv, d, n, 8192, 4);
        var o = new float[nH * d]; var sc = new float[n * (nH / nKv)];
        double Run(bool grouped)
        {
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < 100; i++)
            {
                if (grouped) Qwen4ExpQsa.AttendKeys(q, k, v, idx, nH, nKv, d, 0.0625f, o, sc);
                else Qwen4ExpQsa.AttendKeysPerHead(q, k, v, idx, nH, nKv, d, 0.0625f, o, sc);
            }
            return sw.Elapsed.TotalMilliseconds / 100;
        }
        Run(false); Run(true);
        var a = new List<double>(); var b = new List<double>();
        for (int r = 0; r < 8; r++) foreach (bool g in r % 2 == 0 ? new[] { false, true, true, false } : new[] { true, false, false, true }) (g ? b : a).Add(Run(g));
        a.Sort(); b.Sort();
        output.WriteLine($"CPU AttendKeys 1 token, 2051 keys: per-head {a[a.Count / 2]:F3} ms, grouped {b[b.Count / 2]:F3} ms, ratio {b[b.Count / 2] / a[a.Count / 2]:F3}");
    }
}
