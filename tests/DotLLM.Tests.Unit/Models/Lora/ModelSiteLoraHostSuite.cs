using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// The embedding + LM-head LoRA contract every CPU host must meet (#2334, #2344), written once. A derived class supplies how to build the host over given vocabulary-301 tables and how to run it.
/// The oracle is the SAME host built over tables with the adapter's dense delta merged in (kit: double, no hook code). Each test can fail: <see cref="Fixture_DetectsEveryMutant"/> arms every wrong
/// implementation of <see cref="ModelSiteLora.SiteMutant"/> against the oracle and requires each to deviate by 20x the tolerance, and the tied test requires the cross-applied answer to differ.
/// </summary>
public abstract unsafe class ModelSiteLoraHostSuite : IDisposable
{
    /// <summary>Vocabulary size of the host fixture (301 unless the fixture checkpoint fixes its own).</summary>
    protected virtual int V => ModelSiteLoraKit.Vocab;
    protected IList<IDisposable> Owned { get; } = new List<IDisposable>();

    /// <summary>Hidden size of the host's fixture.</summary>
    protected abstract int Hidden { get; }
    /// <summary>Builds the host over the given tables (<see cref="SiteTables.Head"/> null = tied). The host is registered for disposal by the base.</summary>
    protected abstract object Build(SiteTables tables);
    /// <summary>Forward over the fixed prompt with <paramref name="adapter"/>; returns the flattened logits.</summary>
    protected abstract float[] Run(object model, ILoraAdapter? adapter);
    /// <summary>The checkpoint family cannot be tied (no head-less GGUF): skip the tied test.</summary>
    protected virtual bool SupportsTied => true;
    protected virtual float TableAmp => 0.4f;
    protected virtual float RelTol => 2e-4f;

    private float[] Emb => ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 11);
    private float[] Head => ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 12);
    private float Tol(float[] e) => RelTol * Math.Max(1f, ModelSiteLoraKit.Peak(e));
    private object Track(object m) { if (m is IDisposable d) Owned.Add(d); return m; }

    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void ModelSitesOnlyAdapter_MatchesMergedWeights(bool embed, bool head)
    {
        using var kit = new ModelSiteLoraKit(V, Hidden, embed, head);
        float[] expected = Run(Track(Build(new SiteTables(V, ModelSiteLoraKit.Merge(Emb, kit.EmbDelta), ModelSiteLoraKit.Merge(Head, kit.HeadDelta)))), null);
        object rt = Track(Build(new SiteTables(V, Emb, Head)));
        float[] actual = Run(rt, kit.Adapter), baseline = Run(rt, null);
        float moved = ModelSiteLoraKit.Worst(expected, baseline);
        Assert.True(moved > 20 * Tol(expected), $"fixture too weak (embed={embed} head={head}): the adapter moves the logits by only {moved:E2}");
        float err = ModelSiteLoraKit.Worst(expected, actual);
        Assert.True(err <= Tol(expected), $"embed={embed} head={head}: runtime vs merged {err:E3} (effect {moved:E3}, tolerance {Tol(expected):E2})");
    }

    [Fact]
    public void ScaleZero_IsBitIdenticalToNoAdapter_EvenWithPoisonedFactors()
    {
        using var kit = new ModelSiteLoraKit(V, Hidden, true, true, embScale: 0f, headScale: 0f);
        foreach (var site in new[] { LoraAdapter.EmbedTokensSite, LoraAdapter.LmHeadSite })
        {
            var w = kit.Adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, site)!.Value;
            int n = site == LoraAdapter.EmbedTokensSite ? ModelSiteLoraKit.EmbRank * V : ModelSiteLoraKit.HeadRank * Hidden;
            for (int i = 0; i < n; i++) ((float*)w.BHandle)[i] = float.NaN;   // a host that runs a scale-0 site computes 0 * NaN = NaN
        }
        object m = Track(Build(new SiteTables(V, Emb, Head)));
        Assert.True(Run(m, null).AsSpan().SequenceEqual(Run(m, kit.Adapter)), "scale 0 on both model sites must be bit identical to no adapter");
    }

    [Fact]
    public void PerSiteRankAndScale_AreNotTheAdapterWidePair()
    {
        // embedding rank 7 / scale 0.25, head rank 3 / scale 2.5 (swapped against the defaults): a host reading the adapter-wide rank or scale for either site is wrong
        using var kit = new ModelSiteLoraKit(V, Hidden, true, true, embRank: 7, embScale: 0.25f, headRank: 3, headScale: 2.5f);
        float[] expected = Run(Track(Build(new SiteTables(V, ModelSiteLoraKit.Merge(Emb, kit.EmbDelta), ModelSiteLoraKit.Merge(Head, kit.HeadDelta)))), null);
        float[] actual = Run(Track(Build(new SiteTables(V, Emb, Head))), kit.Adapter);
        Assert.True(ModelSiteLoraKit.Worst(expected, actual) <= Tol(expected), $"{ModelSiteLoraKit.Worst(expected, actual):E3}");
    }

    [Fact]
    public void TiedCheckpoint_EmbeddingAdapterLeavesTheHeadAndViceVersa()
    {
        if (!SupportsTied) return;
        float[] t = Emb;
        using var e = new ModelSiteLoraKit(V, Hidden, true, false);
        using var h = new ModelSiteLoraKit(V, Hidden, false, true);
        object tied = Track(Build(new SiteTables(V, t, null)));
        // peft wraps modules: an adapter on the lookup never reaches the head (and the reverse). Oracle: UNTIED model, one table moved.
        float[] expE = Run(Track(Build(new SiteTables(V, ModelSiteLoraKit.Merge(t, e.EmbDelta), t))), null);
        Assert.True(ModelSiteLoraKit.Worst(expE, Run(tied, e.Adapter)) <= Tol(expE), $"embedding adapter on a tied checkpoint: {ModelSiteLoraKit.Worst(expE, Run(tied, e.Adapter)):E3} (tol {Tol(expE):E2}, effect {ModelSiteLoraKit.Worst(expE, Run(tied, null)):E2})");
        float[] expH = Run(Track(Build(new SiteTables(V, t, ModelSiteLoraKit.Merge(t, h.HeadDelta)))), null);
        Assert.True(ModelSiteLoraKit.Worst(expH, Run(tied, h.Adapter)) <= Tol(expH), "head adapter on a tied checkpoint");
        float[] crossed = Run(Track(Build(new SiteTables(V, ModelSiteLoraKit.Merge(t, e.EmbDelta), null))), null);   // delta merged into the shared table: both sides move
        Assert.True(ModelSiteLoraKit.Worst(crossed, expE) > 20 * Tol(expE), "fixture: the cross-applied answer must be distinguishable from separation");
    }

    [Fact]
    public void TiedCheckpoint_WithoutAnAdapter_EqualsAnUntiedCheckpointOfTheSameTable()
    {
        if (!SupportsTied) return;
        float[] t = Emb;
        float[] tied = Run(Track(Build(new SiteTables(V, t, null))), null), untied = Run(Track(Build(new SiteTables(V, t, t))), null);
        Assert.True(ModelSiteLoraKit.Worst(tied, untied) <= Tol(tied), "precondition of the tied tests: tying must be the only difference");
    }

    [Fact]
    public void Fixture_DetectsEveryMutant()
    {
        using var kit = new ModelSiteLoraKit(V, Hidden, true, true);
        float[] expected = Run(Track(Build(new SiteTables(V, ModelSiteLoraKit.Merge(Emb, kit.EmbDelta), ModelSiteLoraKit.Merge(Head, kit.HeadDelta)))), null);
        object rt = Track(Build(new SiteTables(V, Emb, Head)));
        foreach (var mutant in ModelSiteLoraKit.EmbeddingMutants.Concat(ModelSiteLoraKit.HeadMutants))
        {
            if (mutant == ModelSiteLora.SiteMutant.HeadRowShift && expected.Length <= V) continue;   // a last-row-only host: the row-shift mutant is inert by construction
            float err = ModelSiteLoraKit.Worst(expected, ModelSiteLoraKit.WithMutant(mutant, () => Run(rt, kit.Adapter)));
            Assert.True(err > 20 * Tol(expected), $"mutant {mutant} survived: deviates only {err:E2} (tolerance {Tol(expected):E2})");
        }
    }

    /// <summary>False for a host that APPLIES DoRA at the model sites (the dense host): its DoRA tests replace the refusal test.</summary>
    protected virtual bool RefusesModelSiteDora => true;

    [Fact]
    public void DoraMagnitudeOnAModelSite_IsRefusedByName_NeverRunAsPlainLora()
    {
        if (!RefusesModelSiteDora) return;
        using var dora = new LoraAdapter("dora", 5, 10f, ["lm_head"]);
        dora.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite,
            new LoraLayerWeights(LoraAdapter.AllocAligned(V * 5), LoraAdapter.AllocAligned(5 * Hidden), Hidden, V, MagnitudeHandle: LoraAdapter.AllocAligned(V)));
        object m = Track(Build(new SiteTables(V, Emb, Head)));
        var ex = Assert.ThrowsAny<LoraNotSupportedException>(() => Run(m, dora));
        Assert.Contains("DoRA", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void AnEmbeddingSiteOfTheWrongShape_IsRefusedWhole()
    {
        using var bad = new LoraAdapter("bad", 3, 6f, ["embed_tokens"]);
        bad.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, new LoraLayerWeights(LoraAdapter.AllocAligned(Hidden * 3), LoraAdapter.AllocAligned(3 * (V - 1)), V - 1, Hidden));
        object m = Track(Build(new SiteTables(V, Emb, Head)));
        Assert.ThrowsAny<LoraNotSupportedException>(() => Run(m, bad));
    }

    public void Dispose() { for (int i = Owned.Count - 1; i >= 0; i--) Owned[i].Dispose(); }
}
