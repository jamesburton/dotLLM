using System.Runtime.InteropServices;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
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
    /// <summary>The host applies DoRA at the two model sites (#2333 phase 2): the merged-DoRA, scale-0 and g-mutant tests run, and the model-site DoRA refusal test is replaced by the layer-site one.</summary>
    protected virtual bool SupportsDora => false;
    /// <summary>The host runs its own g mutants (the shared <see cref="CudaModelSiteLora.Mutant"/> seam is inert there); a vacuous pass of the shared loop is otherwise a failure.</summary>
    protected virtual bool DoraMutantsAreHostOwned => false;
    private static readonly string[] DoraMutants = [nameof(CudaModelSiteLora.Mutant.DropDoraScale), nameof(CudaModelSiteLora.Mutant.DoraShiftedG), nameof(CudaModelSiteLora.Mutant.DoraReversedG)];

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
        foreach (var dm in DoraMutants) inert.Add(dm);
        inert.Add(nameof(CudaModelSiteLora.Mutant.DoraRotatedBasisG));   // needs a Hadamard-latent table: CudaHadamardLatentDoraTests   // a plain-LoRA adapter has no g: covered by the DoRA tests below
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
        Skip.If(SupportsDora, "this host applies DoRA at the model sites (see the Dora_* tests)");
        using var dora = new LoraAdapter("dora", 5, 10f, ["lm_head"]);
        dora.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite,
            new LoraLayerWeights(LoraAdapter.AllocAligned(V * 5), LoraAdapter.AllocAligned(5 * Hidden), Hidden, V, MagnitudeHandle: LoraAdapter.AllocAligned(V)));
        object m = B(ptx, Emb, Head);
        var ex = Assert.ThrowsAny<LoraNotSupportedException>(() => Run(m, dora));
        Assert.Contains("DoRA", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    // ---- DoRA at the model sites (#2333 phase 2) ------------------------------------------------------------------------------------------------------------------------------------------------------------
    // Oracle: the SAME host over tables rebuilt as g (.) (W + dW) in double (ModelSiteLoraKit.DoraMerge*, independent of ModelSiteDora and every kernel; peft DoraEmbeddingVariant / DoraLinearVariant).

    private float[] DoraEmbTable(ModelSiteLoraKit kit, bool site) => site ? kit.DoraMergeEmbedding(Emb, V, Hidden) : Emb;
    private float[] DoraHeadTable(ModelSiteLoraKit kit, bool site) => site ? kit.DoraMergeHead(Head, V, Hidden) : Head;

    [SkippableTheory]
    [InlineData(true, true, false)]
    [InlineData(true, false, false)]
    [InlineData(false, true, false)]
    [InlineData(true, true, true)]
    public void Dora_ModelSitesOnlyAdapter_MatchesMergedDoraWeights(bool embed, bool head, bool scaleZero)
    {
        string ptx = Ready();
        Skip.IfNot(SupportsDora, "this host refuses DoRA at the model sites by name");
        using var kit = scaleZero ? new ModelSiteLoraKit(V, Hidden, embed, head, embScale: 0f, headScale: 0f, dora: true) : new ModelSiteLoraKit(V, Hidden, embed, head, dora: true);
        float[] expected = Run(B(ptx, DoraEmbTable(kit, embed), DoraHeadTable(kit, head)), null);
        object rt = B(ptx, Emb, Head);
        float[] actual = Run(rt, kit.Adapter), baseline = Run(rt, null);
        float moved = ModelSiteLoraKit.Worst(expected, baseline), err = ModelSiteLoraKit.Worst(expected, actual);
        Console.WriteLine($"{GetType().Name} DoRA embed={embed} head={head} scale0={scaleZero}: effect {moved:E3}, runtime-vs-merged-DoRA {err:E3}, tolerance {Tol(expected):E2}");
        Assert.True(moved > 20 * Tol(expected), $"fixture too weak: DoRA moves the logits by only {moved:E2}");
        Assert.True(err <= Tol(expected), $"DoRA embed={embed} head={head} scale0={scaleZero}: runtime vs merged {err:E3} (effect {moved:E3}, tolerance {Tol(expected):E2})");
    }

    /// <summary>Dropped g (plain LoRA), g shifted one feature, g in reverse order: each must leave the merged-DoRA oracle behind by 20x the tolerance.</summary>
    [SkippableFact]
    public void Dora_Fixture_DetectsEveryGMutant()
    {
        string ptx = Ready();
        Skip.IfNot(SupportsDora, "this host refuses DoRA at the model sites by name");
        using var kit = new ModelSiteLoraKit(V, Hidden, true, true, dora: true);
        float[] expected = Run(B(ptx, DoraEmbTable(kit, true), DoraHeadTable(kit, true)), null);
        object rt = B(ptx, Emb, Head);
        float good = ModelSiteLoraKit.Worst(expected, Run(rt, kit.Adapter));
        Assert.True(good <= Tol(expected), $"unmutated DoRA run is not within tolerance ({good:E3} > {Tol(expected):E2})");
        if (EmbeddingOnHost || HeadOnHost)
        {
            float err = ModelSiteLoraKit.Worst(expected, ModelSiteLoraKit.WithMutant(ModelSiteLora.SiteMutant.DropDoraScale, () => Run(rt, kit.Adapter)));
            Console.WriteLine($"{GetType().Name} host DropDoraScale: deviates {err:E3} (tolerance {Tol(expected):E2})");
            Assert.True(err > 20 * Tol(expected), $"host-path DropDoraScale survived: deviates only {err:E2}");
        }
        int ran = 0;
        foreach (var name in DoraMutants)
        {
            if (InertMutants.Contains(name)) continue;
            ran++;
            CudaModelSiteLora.TestOverride = Enum.Parse<CudaModelSiteLora.Mutant>(name);
            float err;
            try { err = ModelSiteLoraKit.Worst(expected, Run(rt, kit.Adapter)); }
            finally { CudaModelSiteLora.TestOverride = CudaModelSiteLora.Mutant.None; }
            Console.WriteLine($"{GetType().Name} DoRA mutant {name}: deviates {err:E3} (tolerance {Tol(expected):E2})");
            Assert.True(err > 20 * Tol(expected), $"DoRA mutant {name} survived: deviates only {err:E2} (tolerance {Tol(expected):E2})");
        }
        Assert.True(ran == DoraMutants.Length || DoraMutantsAreHostOwned, $"only {ran} of {DoraMutants.Length} shared DoRA mutants ran on a host that does not own its own");
    }

    /// <summary>A DoRA magnitude on a LAYER site still refuses by name (tracked in #2375): the model-site-only DoRA adapter is accepted, the same adapter plus one layer magnitude is not.</summary>
    [SkippableFact]
    public void Dora_LayerSiteMagnitude_IsStillRefusedByName()
    {
        string ptx = Ready();
        Skip.IfNot(SupportsDora, "this host refuses DoRA at the model sites by name");
        using var kit = new ModelSiteLoraKit(V, Hidden, true, true, dora: true);
        kit.Adapter.AddLayerWeights(0, "self_attn.q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(Hidden * 2), LoraAdapter.AllocAligned(2 * Hidden), Hidden, Hidden, MagnitudeHandle: LoraAdapter.AllocAligned(Hidden)));
        object m = B(ptx, Emb, Head);
        var ex = Assert.ThrowsAny<LoraNotSupportedException>(() => Run(m, kit.Adapter));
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

    /// <summary>The host validates LAYER sites through a shared whole-adapter validator (#2401): the two admission tests below run. Hosts with their own admission leave it false.</summary>
    protected virtual bool ValidatesLayerSites => false;

    /// <summary>Admission only (no forward): <c>IModel.RequireAdapterAcceptable</c>, the call every server / CLI request makes before prefill.</summary>
    protected void Admit(object model, ILoraAdapter adapter) => ((IModel)model).RequireAdapterAcceptable(adapter);

    private static readonly string[] ProbeSites =
    [
        "q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "gate_proj", "up_proj", "down_proj", "mlp.gate",
        "mlp.experts.0.gate_proj", "mlp.experts.0.up_proj", "mlp.experts.0.down_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj", "mlp.latent_down", "mlp.latent_up",
        "in_proj_qkv", "ssm_in", "ssm_in_dyn", "attn_output", "attn_q", "ffn_gate_inp", "ffn_latent_down", "ffn_up_shexp", "ffn_up_exps.0",
    ];

    private LoraAdapter OneSite(string name, int layer, string proj, int inDim, int outDim)
    {
        var a = new LoraAdapter(name, 2, 4f, [proj]);
        a.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned((long)outDim * 2), LoraAdapter.AllocAligned(2L * inDim), inDim, outDim));
        Owned.Add(a);
        return a;
    }

    /// <summary>
    /// #2401: a layer site of a wrong shape (a width the model does not have on ANY layer) is refused at admission with <see cref="LoraNotSupportedException"/>, before any forward,
    /// by the shape check itself: at least one probed (layer, site) reaches it, and no probed pair is admitted. The shape is read off the refusal text (<c>AxB</c>).
    /// </summary>
    [SkippableFact]
    public void AWrongShapeLayerSite_IsRefusedAtAdmission_ByTheShapeCheck()
    {
        string ptx = Ready();
        Skip.IfNot(ValidatesLayerSites, "this host's layer admission is not a shared whole-adapter validator");
        object m = B(ptx, Emb, Head);
        int w = Hidden + 3;   // no projection of any fixture is this wide on both axes
        int shapeRefusals = 0;
        for (int layer = 0; layer < 8; layer++)
            foreach (string proj in ProbeSites)
            {
                var ad = OneSite("ws", layer, proj, w, w);
                var ex = Assert.Throws<LoraNotSupportedException>(() => Admit(m, ad));
                if (ex.Message.Contains($"{w}x{w}", StringComparison.Ordinal)) shapeRefusals++;
            }
        Assert.True(shapeRefusals > 0, "no probed (layer, site) reached the shape check: extend ProbeSites for this host");
    }

    /// <summary>
    /// #2401: an entry on a layer the model does not have is refused at admission. The hosts used to hand their validator a layer window, which DROPS every entry outside it, so this
    /// adapter was admitted unseen. Also pins the structural guard: the same adapter re-wrapped the way the hosts used to (a DoRA-free view over a layer window, the mutant)
    /// is refused by <see cref="LoraAdmission.RequireWhole"/> instead of being checked on a narrowed copy.
    /// </summary>
    [SkippableFact]
    public void AnOutOfRangeLayer_IsRefusedAtAdmission_AndAReWrappedAdapterIsRefusedByTheGuard()
    {
        string ptx = Ready();
        Skip.IfNot(ValidatesLayerSites, "this host's layer admission is not a shared whole-adapter validator");
        object m = B(ptx, Emb, Head);
        foreach (string proj in new[] { "in_proj", "q_proj", "ssm_in", "attn_q" })
        {
            var ad = OneSite("oor", 10_000, proj, Hidden, Hidden);
            Assert.Throws<LoraNotSupportedException>(() => Admit(m, ad));
            var rewrapped = new CudaDoraFreeLayerView(new LayerWindowLoraAdapter(ad, 0, 4));
            Assert.Empty(rewrapped.EnumerateWeights()!);   // the mutant: the window dropped the entry, so a validator handed this saw an EMPTY adapter and admitted it
            Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.RequireWhole(rewrapped, "host"));
        }
    }

    public void Dispose()
    {
        CudaModelSiteLora.TestOverride = CudaModelSiteLora.Mutant.None;
        for (int i = Owned.Count - 1; i >= 0; i--) Owned[i].Dispose();
    }
}
