using System.Runtime.InteropServices;
using DotLLM.Core.Lora;
using DotLLM.Cuda;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Lora;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The embedding + LM-head LoRA contract every CUDA host must meet (#2332, #2344), after the CPU suite <c>ModelSiteLoraHostSuite</c>: the oracle is the SAME CUDA host built over tables with the adapter's dense
/// delta merged in (<see cref="ModelSiteLoraKit"/>, double, no hook code). The factors are F16-staged on the device (the kit's are not F16-exact), so the tolerance is relative to the logits' peak and is
/// <see cref="RelTol"/>; every mutant of <see cref="CudaModelSiteLora.Mutant"/> must deviate by 20x that tolerance, and a tied checkpoint must keep the two sides apart.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public abstract unsafe class CudaModelSiteLoraHostSuite : IDisposable
{
    protected virtual int V => ModelSiteLoraKit.Vocab;
    protected IList<IDisposable> Owned { get; } = new List<IDisposable>();
    protected abstract int Hidden { get; }
    /// <summary>Builds the CUDA host over the given tables (<see cref="SiteTables.Head"/> null = tied). The host is registered for disposal by the base.</summary>
    protected abstract object Build(SiteTables tables, string ptx);
    /// <summary>Forward over the fixed prompt with <paramref name="adapter"/>; returns the flattened logits (whatever rows the host returns, the same for the oracle).</summary>
    protected abstract float[] Run(object model, ILoraAdapter? adapter);
    protected virtual bool SupportsTied => true;
    protected virtual float TableAmp => 0.4f;
    protected virtual float RelTol => 6e-3f;
    /// <summary>Mutants the host cannot reach (documented per host).</summary>
    protected virtual IEnumerable<string> InertMutants => [];
    private const string AfterScale = nameof(CudaModelSiteLora.Mutant.EmbeddingAfterScale);   // inert on every host without an embedding scale (the Gemma dense suite covers it)
    /// <summary>The host adds the embedding delta to host rows with the shared CPU <c>ModelSiteLora</c> (Nemotron-H, the Qwen3.5 dense hybrid): the device embedding mutants are inert there, the CPU ones apply.</summary>
    protected virtual bool EmbeddingOnHost => false;
    /// <summary>The head delta is applied by the shared CPU <c>ModelSiteLora.ApplyHead</c> (the CPU tail of a split host): the device head mutants are inert there, the CPU ones apply.</summary>
    protected virtual bool HeadOnHost => false;

    private float[] Emb => ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 11);
    private float[] Head => ModelSiteLoraKit.RandomTable(V, Hidden, TableAmp, 12);
    private float Tol(float[] e) => RelTol * Math.Max(1f, ModelSiteLoraKit.Peak(e));
    protected object Track(object m) { if (m is IDisposable d) Owned.Add(d); return m; }

    private static string? PtxDir()
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && File.Exists(Path.Combine(full, "lora_embed_gather.ptx"))) return full;
        }
        return null;
    }

    protected string Ready()
    {
        string lib = RuntimeInformation.IsOSPlatform(OSPlatform.Windows) ? "nvcuda.dll" : "libcuda.so.1";
        bool ok = NativeLibrary.TryLoad(lib, out nint h);
        if (ok) NativeLibrary.Free(h);
        Skip.IfNot(ok && CudaDevice.IsAvailable(), "No CUDA GPU");
        string? ptx = PtxDir();
        Skip.If(ptx is null, "lora_embed_gather.ptx not found (rebuild native/ptx)");
        CudaModelSiteLora.TestOverride = CudaModelSiteLora.Mutant.None;
        return ptx!;
    }

    protected object B(string ptx, float[] emb, float[]? head) => Track(Build(new SiteTables(V, emb, head), ptx));

    [SkippableTheory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void ModelSitesOnlyAdapter_MatchesMergedWeights(bool embed, bool head)
    {
        string ptx = Ready();
        using var kit = new ModelSiteLoraKit(V, Hidden, embed, head);
        float[] expected = Run(B(ptx, ModelSiteLoraKit.Merge(Emb, kit.EmbDelta), ModelSiteLoraKit.Merge(Head, kit.HeadDelta)), null);
        object rt = B(ptx, Emb, Head);
        float[] actual = Run(rt, kit.Adapter), baseline = Run(rt, null);
        float moved = ModelSiteLoraKit.Worst(expected, baseline), err = ModelSiteLoraKit.Worst(expected, actual);
        Console.WriteLine($"{GetType().Name} embed={embed} head={head}: effect {moved:E3}, runtime-vs-merged {err:E3}, tolerance {Tol(expected):E2}");
        Assert.True(moved > 20 * Tol(expected), $"fixture too weak (embed={embed} head={head}): the adapter moves the logits by only {moved:E2}");
        Assert.True(err <= Tol(expected), $"embed={embed} head={head}: runtime vs merged {err:E3} (effect {moved:E3}, tolerance {Tol(expected):E2})");
    }

    [SkippableFact]
    public void ScaleZero_IsBitIdenticalToNoAdapter_EvenWithPoisonedFactors()
    {
        string ptx = Ready();
        using var kit = new ModelSiteLoraKit(V, Hidden, true, true, embScale: 0f, headScale: 0f);
        foreach (var site in new[] { LoraAdapter.EmbedTokensSite, LoraAdapter.LmHeadSite })
        {
            var w = kit.Adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, site)!.Value;
            int n = site == LoraAdapter.EmbedTokensSite ? ModelSiteLoraKit.EmbRank * V : ModelSiteLoraKit.HeadRank * Hidden;
            for (int i = 0; i < n; i++) ((float*)w.BHandle)[i] = float.NaN;   // a host that runs a scale-0 site computes 0 * NaN = NaN
        }
        object m = B(ptx, Emb, Head);
        Assert.True(Run(m, null).AsSpan().SequenceEqual(Run(m, kit.Adapter)), "scale 0 on both model sites must be bit identical to no adapter");
    }

    [SkippableFact]
    public void PerSiteRankAndScale_AreNotTheAdapterWidePair()
    {
        string ptx = Ready();
        using var kit = new ModelSiteLoraKit(V, Hidden, true, true, embRank: 7, embScale: 0.25f, headRank: 3, headScale: 2.5f);
        float[] expected = Run(B(ptx, ModelSiteLoraKit.Merge(Emb, kit.EmbDelta), ModelSiteLoraKit.Merge(Head, kit.HeadDelta)), null);
        float[] actual = Run(B(ptx, Emb, Head), kit.Adapter);
        Assert.True(ModelSiteLoraKit.Worst(expected, actual) <= Tol(expected), $"{ModelSiteLoraKit.Worst(expected, actual):E3} (tolerance {Tol(expected):E2})");
    }

    [SkippableFact]
    public void TiedCheckpoint_EmbeddingAdapterLeavesTheHeadAndViceVersa()
    {
        string ptx = Ready();
        Skip.IfNot(SupportsTied, "this checkpoint family cannot be tied");
        float[] t = Emb;
        using var e = new ModelSiteLoraKit(V, Hidden, true, false);
        using var h = new ModelSiteLoraKit(V, Hidden, false, true);
        object tied = B(ptx, t, null);
        float[] expE = Run(B(ptx, ModelSiteLoraKit.Merge(t, e.EmbDelta), t), null);
        Assert.True(ModelSiteLoraKit.Worst(expE, Run(tied, e.Adapter)) <= Tol(expE), $"embedding adapter on a tied checkpoint: {ModelSiteLoraKit.Worst(expE, Run(tied, e.Adapter)):E3} (tol {Tol(expE):E2})");
        float[] expH = Run(B(ptx, t, ModelSiteLoraKit.Merge(t, h.HeadDelta)), null);
        Assert.True(ModelSiteLoraKit.Worst(expH, Run(tied, h.Adapter)) <= Tol(expH), "head adapter on a tied checkpoint");
        float[] crossed = Run(B(ptx, ModelSiteLoraKit.Merge(t, e.EmbDelta), null), null);
        Assert.True(ModelSiteLoraKit.Worst(crossed, expE) > 20 * Tol(expE), "fixture: the cross-applied answer must be distinguishable from separation");
    }

    [SkippableFact]
    public void TiedCheckpoint_WithoutAnAdapter_EqualsAnUntiedCheckpointOfTheSameTable()
    {
        string ptx = Ready();
        Skip.IfNot(SupportsTied, "this checkpoint family cannot be tied");
        float[] t = Emb;
        float[] tied = Run(B(ptx, t, null), null), untied = Run(B(ptx, t, t), null);
        Assert.True(ModelSiteLoraKit.Worst(tied, untied) <= Tol(tied), $"precondition of the tied tests: tying must be the only difference ({ModelSiteLoraKit.Worst(tied, untied):E3}, tolerance {Tol(tied):E2})");
    }

    [SkippableFact]
    public void Fixture_DetectsEveryMutant()
    {
        string ptx = Ready();
        using var kit = new ModelSiteLoraKit(V, Hidden, true, true);
        float[] expected = Run(B(ptx, ModelSiteLoraKit.Merge(Emb, kit.EmbDelta), ModelSiteLoraKit.Merge(Head, kit.HeadDelta)), null);
        object rt = B(ptx, Emb, Head);
        float good = ModelSiteLoraKit.Worst(expected, Run(rt, kit.Adapter));
        Assert.True(good <= Tol(expected), $"unmutated run is not within tolerance ({good:E3} > {Tol(expected):E2})");
        var inert = new HashSet<string>(InertMutants) { AfterScale };
        if (EmbeddingOnHost)
        {
            foreach (var m in new[] { "DropEmbedding", "EmbeddingWrongToken", "EmbeddingRowMajor", "EmbeddingWrongARank" }) inert.Add(m);
            foreach (var cpuMutant in ModelSiteLoraKit.EmbeddingMutants)
            {
                float err = ModelSiteLoraKit.Worst(expected, ModelSiteLoraKit.WithMutant(cpuMutant, () => Run(rt, kit.Adapter)));
                Console.WriteLine($"{GetType().Name} host-row mutant {cpuMutant}: deviates {err:E3} (tolerance {Tol(expected):E2})");
                Assert.True(err > 20 * Tol(expected), $"host-row mutant {cpuMutant} survived: deviates only {err:E2} (tolerance {Tol(expected):E2})");
            }
        }
        if (HeadOnHost)
        {
            foreach (var m in new[] { "DropHead", "ScaleIgnored", "HeadWrongARank", "ApplyTwice" }) inert.Add(m);
            foreach (var cpuMutant in new[] { ModelSiteLora.SiteMutant.DropHead, ModelSiteLora.SiteMutant.HeadIgnoreScale })
            {
                float err = ModelSiteLoraKit.Worst(expected, ModelSiteLoraKit.WithMutant(cpuMutant, () => Run(rt, kit.Adapter)));
                Console.WriteLine($"{GetType().Name} host-head mutant {cpuMutant}: deviates {err:E3} (tolerance {Tol(expected):E2})");
                Assert.True(err > 20 * Tol(expected), $"host-head mutant {cpuMutant} survived: deviates only {err:E2} (tolerance {Tol(expected):E2})");
            }
        }
        foreach (var mutant in Enum.GetValues<CudaModelSiteLora.Mutant>())
        {
            if (mutant == CudaModelSiteLora.Mutant.None || inert.Contains(mutant.ToString())) continue;
            CudaModelSiteLora.TestOverride = mutant;
            float err;
            try { err = ModelSiteLoraKit.Worst(expected, Run(rt, kit.Adapter)); }
            finally { CudaModelSiteLora.TestOverride = CudaModelSiteLora.Mutant.None; }
            Console.WriteLine($"{GetType().Name} mutant {mutant}: deviates {err:E3} (tolerance {Tol(expected):E2})");
            Assert.True(err > 20 * Tol(expected), $"mutant {mutant} survived: deviates only {err:E2} (tolerance {Tol(expected):E2})");
        }
    }

    [SkippableFact]
    public void DoraMagnitudeOnAModelSite_IsRefusedByName_NeverRunAsPlainLora()
    {
        string ptx = Ready();
        using var dora = new LoraAdapter("dora", 5, 10f, ["lm_head"]);
        dora.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite,
            new LoraLayerWeights(LoraAdapter.AllocAligned(V * 5), LoraAdapter.AllocAligned(5 * Hidden), Hidden, V, MagnitudeHandle: LoraAdapter.AllocAligned(V)));
        object m = B(ptx, Emb, Head);
        var ex = Assert.ThrowsAny<LoraNotSupportedException>(() => Run(m, dora));
        Assert.Contains("DoRA", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [SkippableFact]
    public void AnEmbeddingSiteOfTheWrongShape_IsRefusedWhole()
    {
        string ptx = Ready();
        using var bad = new LoraAdapter("bad", 3, 6f, ["embed_tokens"]);
        bad.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, new LoraLayerWeights(LoraAdapter.AllocAligned(Hidden * 3), LoraAdapter.AllocAligned(3 * (V - 1)), V - 1, Hidden));
        object m = B(ptx, Emb, Head);
        Assert.ThrowsAny<LoraNotSupportedException>(() => Run(m, bad));
    }

    public void Dispose()
    {
        CudaModelSiteLora.TestOverride = CudaModelSiteLora.Mutant.None;
        for (int i = Owned.Count - 1; i >= 0; i--) Owned[i].Dispose();
    }
}
