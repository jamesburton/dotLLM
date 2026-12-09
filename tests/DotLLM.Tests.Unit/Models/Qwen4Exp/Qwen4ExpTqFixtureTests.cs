using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// The fixture of TurboQuant KV on qwen4exp (#2299, <see cref="Qwen4ExpRandomGguf.TqQsa"/>): hd 64, 8 query heads over 2 KV heads (G = 4), a 32-token QSA
/// budget. A fixture exists to make a wrong implementation visible, so these tests do not assert that the fixture is "sparse" or "GQA" by construction:
/// each one SUBSTITUTES the thing a later mutant will break and shows the output moves. A fixture whose output does not move under the substitution
/// cannot catch the matching mutant (a context below the budget never gathers, G = 1 hides the head index, a prefix selection hides the gather position).
/// </summary>
public sealed unsafe class Qwen4ExpTqFixtureTests : IDisposable
{
    private const int Tokens = 100;
    private readonly ITestOutputHelper _out;
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q4e-tqfix-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _disposables = [];
    private static readonly Q4eGeometry Geo = Qwen4ExpRandomGguf.TqQsa;

    public Qwen4ExpTqFixtureTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose()
    {
        foreach (var d in _disposables) d.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private (Qwen4ExpTransformerModel Model, ModelConfig Config) Load(string name, Func<string, float[], float[]>? edit = null)
    {
        string path = Path.Combine(_dir, name + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(Geo, Q4eQuant.F32, editTensor: edit));
        var (m, g, c) = ModelLoader.LoadFromGguf(path);
        _disposables.Add(g); _disposables.Add(m);
        return ((Qwen4ExpTransformerModel)m, c);
    }

    private static int[] Prompt(int n) { var r = new Random(7); return Enumerable.Range(0, n).Select(_ => r.Next(4, 100)).ToArray(); }

    /// <summary>Per-row logits of a chunked prefill (chunks of 13 tokens, so a chunk straddles the dense-to-sparse crossing) plus one-token decode of the rest.</summary>
    private static float[] Logits(Qwen4ExpTransformerModel m, ModelConfig c, int[] ids)
    {
        using var st = m.CreateState();
        using var kv = new SimpleKvCache(KvGeometry.FromConfig(c), Tokens + 8);
        var all = new List<float>();
        int pos = 0;
        while (pos < ids.Length)
        {
            int n = Math.Min(pos < 52 ? 13 : 1, ids.Length - pos);
            using var t = m.Forward(ids.AsSpan(pos, n).ToArray(), Enumerable.Range(pos, n).ToArray(), -1, st, kv, lastTokenLogitsOnly: false);
            all.AddRange(new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray());
            pos += n;
        }
        return all.ToArray();
    }

    private static double MaxRowDiff(float[] a, float[] b, int vocab, int row)
    {
        double m = 0;
        for (int i = 0; i < vocab; i++) m = Math.Max(m, Math.Abs(a[row * vocab + i] - b[row * vocab + i]));
        return m;
    }

    [Fact]
    public void Geometry_IsGqaWithDistinctKvHeads_AndTurboQuantEligible()
    {
        var (_, c) = Load("geo");
        Assert.Equal(64, c.HeadDim);
        Assert.Equal(8, c.NumAttentionHeads);
        Assert.Equal(2, c.NumKvHeads);
        Assert.Equal(4, c.NumAttentionHeads / c.NumKvHeads);   // G >= 2: h / G and h % G differ for h >= 2
        Assert.Equal(32, c.Qwen4Exp!.IndexerTopK);
        Assert.Equal(4, c.Qwen4Exp.IndexerBlockSize);
        Assert.True(TurboQuantInPlaceSupport.Eligible(new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, 0, TurboQuantBits: 4), c));
    }

    /// <summary>
    /// SUBSTITUTION 1 (sparse rows exist, are a real selection and are not a prefix): the QSA rows from position 35 on report a block selection; every one is
    /// exactly the 8-block budget, and the selections are neither the first 8 blocks nor the most recent 8 nor one repeated set. A prefix selection would
    /// make "gather position i instead of the selected block's position" unobservable.
    /// </summary>
    [Fact]
    public void SparseRows_AreARealNonPrefixSelection()
    {
        var (m, c) = Load("sparse");
        var rows = new List<(int Pos, int[] Sel)>();
        Qwen4ExpQsaLayer.Observer = (pos, sel) => rows.Add((pos, sel.ToArray()));
        try { Logits(m, c, Prompt(Tokens)); }
        finally { Qwen4ExpQsaLayer.Observer = null; }

        int budgetBlocks = Geo.Budget / Geo.Block;
        // two QSA layers, each sees positions 35..99 (65 rows)
        var firstLayer = rows.Where(r => r.Pos >= 35).GroupBy(r => r.Pos).Select(g => g.First()).OrderBy(r => r.Pos).ToList();
        Assert.Equal(Tokens - 35, firstLayer.Count);
        Assert.All(rows, r => Assert.Equal(budgetBlocks, r.Sel.Length));
        Assert.All(rows, r => Assert.Equal(r.Sel.OrderBy(x => x), r.Sel));   // ascending, distinct
        Assert.All(rows, r => Assert.Equal(r.Sel.Length, r.Sel.Distinct().Count()));
        Assert.All(rows, r => Assert.True(r.Sel.Max() < (r.Pos + 1) / Geo.Block));   // only complete blocks

        int[] prefix = Enumerable.Range(0, budgetBlocks).ToArray();
        int distinct = rows.Select(r => string.Join(',', r.Sel)).Distinct().Count();
        int prefixRows = rows.Count(r => r.Sel.SequenceEqual(prefix));
        int recentRows = rows.Count(r => { int nb = (r.Pos + 1) / Geo.Block; return r.Sel.SequenceEqual(Enumerable.Range(nb - budgetBlocks, budgetBlocks)); });
        // a selection with a hole: not one contiguous run of blocks
        int holeRows = rows.Count(r => r.Sel[^1] - r.Sel[0] + 1 > r.Sel.Length);
        _out.WriteLine($"sparse rows={rows.Count} distinct selections={distinct} prefix={prefixRows} recent-window={recentRows} with holes={holeRows}");
        Assert.True(distinct >= 20, $"only {distinct} distinct selections: the fixture's selection is (nearly) constant");
        Assert.True(prefixRows <= rows.Count / 10, $"{prefixRows}/{rows.Count} selections are the first {budgetBlocks} blocks");
        Assert.True(recentRows <= rows.Count / 10, $"{recentRows}/{rows.Count} selections are the most recent {budgetBlocks} blocks");
        Assert.True(holeRows >= rows.Count / 2, $"only {holeRows}/{rows.Count} selections have a hole: the fixture cannot tell a gathered position from a contiguous one");
    }

    /// <summary>
    /// SUBSTITUTION 2 (the sparse path matters to the output): dense attention in place of QSA leaves rows below the budget bit-identical (everything is
    /// selected there) and moves the logits of the sparse rows. If it did not, dropping or misplacing a gathered key could not change a logit.
    /// </summary>
    [Fact]
    public void SparseRows_ChangeTheLogits_DenseRowsDoNot()
    {
        var (m, c) = Load("dense-vs-sparse");
        var ids = Prompt(Tokens);
        var qsa = Logits(m, c, ids);
        m.SetForceDenseAttention(true);
        var dense = Logits(m, c, ids);
        int v = c.VocabSize;
        for (int r = 0; r < 35; r++) Assert.Equal(0.0, MaxRowDiff(qsa, dense, v, r));   // exactly dense below the budget
        int moved = 0;
        double worst = 0;
        for (int r = 35; r < Tokens; r++) { double d = MaxRowDiff(qsa, dense, v, r); worst = Math.Max(worst, d); if (d > 1e-3) moved++; }
        _out.WriteLine($"rows >= 35 moved by dropping the unselected keys: {moved}/{Tokens - 35}, worst logit delta {worst:E3}");
        Assert.True(moved >= (Tokens - 35) * 3 / 4, $"only {moved}/{Tokens - 35} sparse rows differ from dense attention");
    }

    /// <summary>
    /// SUBSTITUTION 3 (GQA head mapping is observable): swapping the two KV heads' K and V projections (in the weights, losslessly in F32) is the same as
    /// giving the query heads the OTHER KV head. Query heads 0-3 then read head 1 and 4-7 read head 0, so the logits must move; an <c>h % G</c> or
    /// <c>h / G</c> mix-up is exactly such a change. With G = 1 or equal KV heads this would not move.
    /// </summary>
    [Fact]
    public void SwappingTheKvHeads_MovesTheLogits()
    {
        var ids = Prompt(Tokens);
        var (m0, c0) = Load("gqa-base");
        var baseline = Logits(m0, c0, ids);
        int hd = Geo.HeadDim, hidden = Geo.Hidden;
        float[] SwapHeads(string name, float[] w)
        {
            if (!name.EndsWith(".attn_k.weight") && !name.EndsWith(".attn_v.weight")) return w;
            var o = (float[])w.Clone();   // [kvHeads * hd rows, hidden] row-major (ne0 = hidden)
            Array.Copy(w, 0, o, hd * hidden, hd * hidden);
            Array.Copy(w, hd * hidden, o, 0, hd * hidden);
            return o;
        }
        var (m1, c1) = Load("gqa-swapped", SwapHeads);
        var swapped = Logits(m1, c1, ids);
        int v = c0.VocabSize;
        int moved = Enumerable.Range(0, Tokens).Count(r => MaxRowDiff(baseline, swapped, v, r) > 1e-3);
        _out.WriteLine($"rows moved by swapping the KV heads: {moved}/{Tokens}");
        Assert.True(moved >= Tokens * 3 / 4, $"only {moved}/{Tokens} rows moved: the fixture cannot see a KV-head mix-up");
    }

    /// <summary>Control for SUBSTITUTION 3: loading the same file twice reproduces the logits bit for bit, so the movement above is the swap and not noise.</summary>
    [Fact]
    public void SameFileTwice_IsBitIdentical()
    {
        var ids = Prompt(Tokens);
        var (a, ca) = Load("twin-a"); var (b, cb) = Load("twin-b");
        Assert.Equal(Logits(a, ca, ids), Logits(b, cb, ids));
    }

    /// <summary>The MTP-head variant: a standalone head file of the same geometry attaches and offers a state (the head's own K/V is what step C2 / V2 / U2 will hold as codes).</summary>
    [Fact]
    public void MtpHeadFile_OfTheSameGeometry_Attaches()
    {
        var (m, c) = Load("mtp");
        string head = Path.Combine(_dir, "mtp-tqqsa.gguf");
        File.WriteAllBytes(head, Qwen4ExpRandomGguf.BuildMtpOnly(Geo, Q4eQuant.F32));
        Assert.False(m.SupportsMtp);
        m.AttachMtpHead(head);
        Assert.True(m.SupportsMtp);
        using var st = m.CreateMtpState(Tokens + 8)!;
        Assert.Equal(0, st.CurrentLength);
        Assert.Equal(Geo.HeadDim, c.HeadDim);   // the head shares the trunk's head dim and KV head count: one TurboQuantLayout serves both
    }
}
