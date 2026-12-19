using System.Runtime.InteropServices;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Embedding + LM-head LoRA on the CPU Mamba-3 host (#2344, #2334). The checkpoint's tables are replaced by vocabulary-301 tables (hidden 7 SISO / 6 MIMO); the oracle is the same model over
/// tables with the adapter's dense delta merged in. The tied case aliases the head onto the lookup table's pointer (what the loader does for a tied checkpoint): the adapter on one side must
/// not move the other. Mutants are run against the same oracle by <see cref="Fixture_DetectsEveryMutant"/>.
/// </summary>
public sealed unsafe class Mamba3ModelSiteLoraTests : IDisposable
{
    private const int V = ModelSiteLoraKit.Vocab;
    private static readonly int[] Prompt = [3, 300, 7, 2, 299, 1, 4];
    private readonly List<IDisposable> _owned = [];

    public static IEnumerable<object[]> Shapes() => [[false], [true]];

    private Mamba3TransformerModel Model(Mamba3LoraFixture.Shape s, float[] emb, float[]? head)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-m3site-{Environment.ProcessId}-{Guid.NewGuid():N}.safetensors");
        Mamba3LoraFixture.WriteFixture(s, path);
        var sf = SafetensorsFile.Open(path);
        _owned.Add(sf);
        _owned.Add(new TempFile(path));
        var cfg = Mamba3LoraFixture.Config(s) with { VocabSize = V };
        var w = Mamba3WeightLoader.Load(Mamba3LoraFixture.Config(s), sf);
        Mamba3TensorHandle Own(float[] d)
        {
            float* p = (float*)NativeMemory.AlignedAlloc((nuint)(d.Length * 4), 64);
            d.CopyTo(new Span<float>(p, d.Length));
            return new Mamba3TensorHandle((nint)p, [V, s.Hidden], SafetensorsDType.F32, OwnsMemory: true);
        }
        var table = Own(emb);
        w.TokenEmbedding = table;
        // tied: the head ALIASES the lookup table (same pointer, ownership stays with the lookup handle)
        w.LmHead = head is null ? table with { OwnsMemory = false } : Own(head);
        var m = Mamba3TransformerModel.FromLoadedWeights(cfg, w, sf);
        _owned.Add(m);
        return m;
    }

    private static float[] Run(Mamba3TransformerModel m, ILoraAdapter? ad)
    {
        using var r = ((IModel)m).Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, ad);
        return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
    }

    private static float Tol(float[] e) => 2e-4f * Math.Max(1f, ModelSiteLoraKit.Peak(e));

    [Theory]
    [MemberData(nameof(Shapes))]
    public void ModelSitesOnlyAdapter_MatchesMergedWeights_UntiedBothAndEachAlone(bool mimo)
    {
        var s = Mamba3LoraFixture.S(mimo);
        float[] emb = ModelSiteLoraKit.RandomTable(V, s.Hidden, 0.5f, 11), head = ModelSiteLoraKit.RandomTable(V, s.Hidden, 0.5f, 12);
        foreach (var (e, h) in new[] { (true, true), (true, false), (false, true) })
        {
            using var kit = new ModelSiteLoraKit(V, s.Hidden, e, h);
            float[] expected = Run(Model(s, ModelSiteLoraKit.Merge(emb, kit.EmbDelta), ModelSiteLoraKit.Merge(head, kit.HeadDelta)), null);
            var rt = Model(s, emb, head);
            float[] actual = Run(rt, kit.Adapter), baseline = Run(rt, null);
            float moved = ModelSiteLoraKit.Worst(expected, baseline);
            Assert.True(moved > 0.02f, $"fixture too weak (embed={e} head={h}): moved {moved:E2}");
            Assert.True(ModelSiteLoraKit.Worst(expected, actual) <= Tol(expected), $"mimo={mimo} embed={e} head={h}: {ModelSiteLoraKit.Worst(expected, actual):E3}");
        }
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void TiedHead_AliasingTheLookupPointer_EachSideKeepsItsOwnDelta(bool mimo)
    {
        var s = Mamba3LoraFixture.S(mimo);
        float[] t = ModelSiteLoraKit.RandomTable(V, s.Hidden, 0.5f, 11);
        using var e = new ModelSiteLoraKit(V, s.Hidden, true, false);
        using var h = new ModelSiteLoraKit(V, s.Hidden, false, true);
        var tied = Model(s, t, head: null);
        float[] baseline = Run(tied, null);
        // embedding-only: only the lookup moves; the head keeps the BASE table (untied oracle with a separate base head)
        float[] expE = Run(Model(s, ModelSiteLoraKit.Merge(t, e.EmbDelta), t), null);
        Assert.True(ModelSiteLoraKit.Worst(expE, Run(tied, e.Adapter)) <= Tol(expE));
        // head-only: only the head moves; the lookup keeps the BASE table
        float[] expH = Run(Model(s, t, ModelSiteLoraKit.Merge(t, h.HeadDelta)), null);
        Assert.True(ModelSiteLoraKit.Worst(expH, Run(tied, h.Adapter)) <= Tol(expH));
        // the cross-applied answer (delta merged into the shared table, so both sides move) must be distinguishable
        float[] crossed = Run(Model(s, ModelSiteLoraKit.Merge(t, e.EmbDelta), head: null), null);
        Assert.True(ModelSiteLoraKit.Worst(crossed, expE) > 0.02f, "fixture: cross-application must be distinguishable from separation");
        Assert.True(ModelSiteLoraKit.Worst(baseline, Run(tied, null)) == 0f);
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void ScaleZero_IsBitIdentical_EvenWithPoisonedFactors(bool mimo)
    {
        var s = Mamba3LoraFixture.S(mimo);
        float[] emb = ModelSiteLoraKit.RandomTable(V, s.Hidden, 0.5f, 11), head = ModelSiteLoraKit.RandomTable(V, s.Hidden, 0.5f, 12);
        using var kit = new ModelSiteLoraKit(V, s.Hidden, true, true, embScale: 0f, headScale: 0f);
        foreach (var site in new[] { LoraAdapter.EmbedTokensSite, LoraAdapter.LmHeadSite })
        {
            var w = kit.Adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, site)!.Value;
            int n = site == LoraAdapter.EmbedTokensSite ? ModelSiteLoraKit.EmbRank * V : ModelSiteLoraKit.HeadRank * s.Hidden;
            for (int i = 0; i < n; i++) ((float*)w.BHandle)[i] = float.NaN;
        }
        var m = Model(s, emb, head);
        Assert.True(Run(m, null).AsSpan().SequenceEqual(Run(m, kit.Adapter)));
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void Fixture_DetectsEveryMutant(bool mimo)
    {
        var s = Mamba3LoraFixture.S(mimo);
        float[] emb = ModelSiteLoraKit.RandomTable(V, s.Hidden, 0.5f, 11), head = ModelSiteLoraKit.RandomTable(V, s.Hidden, 0.5f, 12);
        using var kit = new ModelSiteLoraKit(V, s.Hidden, true, true);
        float[] expected = Run(Model(s, ModelSiteLoraKit.Merge(emb, kit.EmbDelta), ModelSiteLoraKit.Merge(head, kit.HeadDelta)), null);
        var rt = Model(s, emb, head);
        foreach (var mutant in ModelSiteLoraKit.EmbeddingMutants.Concat(ModelSiteLoraKit.HeadMutants))
        {
            float err = ModelSiteLoraKit.Worst(expected, ModelSiteLoraKit.WithMutant(mutant, () => Run(rt, kit.Adapter)));
            Assert.True(err > 20 * Tol(expected), $"mutant {mutant} survived: {err:E2}");
        }
    }

    [Fact]
    public void LayerSitesAndModelSitesTogether_MatchMergedWeights()
    {
        var s = Mamba3LoraFixture.S(false);
        float[] emb = ModelSiteLoraKit.RandomTable(V, s.Hidden, 0.5f, 11), head = ModelSiteLoraKit.RandomTable(V, s.Hidden, 0.5f, 12);
        using var kit = new ModelSiteLoraKit(V, s.Hidden, true, true);
        var layer = Mamba3LoraFixture.Adapter(s, "layers", Mamba3LoraFixture.AllSites());   // not disposed: its factor handles are shared into kit.Adapter, which owns them
        foreach (var (l, p, _, w) in layer.EnumerateWeights()!) kit.Adapter.AddLayerWeights(l, p, w with { SiteRank = Mamba3LoraFixture.Rank, SiteScale = Mamba3LoraFixture.Alpha / Mamba3LoraFixture.Rank });   // (the layer sites keep the layer adapter scale, not this adapter-wide 2.0) one adapter: both layer sites and model sites
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-m3site-{Environment.ProcessId}-{Guid.NewGuid():N}.safetensors");
        Mamba3LoraFixture.WriteFixture(s, path);
        var sf = SafetensorsFile.Open(path); _owned.Add(sf); _owned.Add(new TempFile(path));
        var w2 = Mamba3LoraFixture.LoadWeights(s, sf, layer);   // layer deltas merged into F32 copies
        Mamba3TensorHandle Own(float[] d) { float* p = (float*)NativeMemory.AlignedAlloc((nuint)(d.Length * 4), 64); d.CopyTo(new Span<float>(p, d.Length)); return new((nint)p, [V, s.Hidden], SafetensorsDType.F32, true); }
        w2.TokenEmbedding = Own(ModelSiteLoraKit.Merge(emb, kit.EmbDelta)); w2.LmHead = Own(ModelSiteLoraKit.Merge(head, kit.HeadDelta));
        var merged = Mamba3TransformerModel.FromLoadedWeights(Mamba3LoraFixture.Config(s) with { VocabSize = V }, w2, sf); _owned.Add(merged);
        float[] expected = Run(merged, null);
        float[] actual = Run(Model(s, emb, head), kit.Adapter);
        Assert.True(ModelSiteLoraKit.Worst(expected, actual) <= Tol(expected), $"{ModelSiteLoraKit.Worst(expected, actual):E3}");
    }

    [Fact]
    public void DoraMagnitudeOnAModelSite_IsRefusedByName()
    {
        var s = Mamba3LoraFixture.S(false);
        using var dora = new LoraAdapter("dora", 5, 10f, ["lm_head"]);
        dora.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite,
            new LoraLayerWeights(LoraAdapter.AllocAligned(V * 5), LoraAdapter.AllocAligned(5 * s.Hidden), s.Hidden, V, MagnitudeHandle: LoraAdapter.AllocAligned(V)));
        var m = Model(s, ModelSiteLoraKit.RandomTable(V, s.Hidden, 0.5f, 11), ModelSiteLoraKit.RandomTable(V, s.Hidden, 0.5f, 12));
        var ex = Assert.ThrowsAny<LoraNotSupportedException>(() => Run(m, dora));
        Assert.Contains("DoRA", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    private sealed class TempFile(string path) : IDisposable { public void Dispose() { try { File.Delete(path); } catch (IOException) { } } }

    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); }
}
