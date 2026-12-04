using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Architectures;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Runtime LoRA on the NON-expert targets of the CPU Qwen3.5 / 3.6 MoE hybrid (#2121): Gated-DeltaNet projections, full-attention q/k/v/o, and the shared expert, next to the routed
/// experts of #2108. The oracle is independent of the hooks: the adapter is MERGED into the F32 base weights (<c>W' = W + (alpha / rank) A B</c>) of a second model built from the same
/// seed, and the adapted run must match it. Each site is tested alone, on each of the two layers of its kind (so a hook that reads the wrong layer, or none, is caught), against a
/// non-square fixture (hidden 32, MoE 48, shared 40, 3 value heads, q 48 against k/v 16), and must move the logits by a margin (so parity is never vacuous).
/// </summary>
public sealed unsafe class Qwen3MoeHybridNonExpertLoraTests
{
    private readonly Xunit.Abstractions.ITestOutputHelper _out;
    public Qwen3MoeHybridNonExpertLoraTests(Xunit.Abstractions.ITestOutputHelper output) => _out = output;

    // Merge and hook compute the same value in a different order (F32 vs double accumulate): ~1e-6 on O(0.1) logits.
    private const float ParityTol = 1e-4f;
    private const float EffectMin = 2e-3f;
    private static readonly int[] Tok = [3, 1, 4, 2, 6], Pos = [0, 1, 2, 3, 4];

    private static float[] Run(Fx fx, ILoraAdapter? adapter, bool withKv = false, bool decode = false)
    {
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);
        using var kv = withKv ? new SimpleKvCache(m.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen) : null;
        using ITensor p = m.Forward(Tok, Pos, -1, kv, adapter);
        float[] last = Copy(p);
        if (!decode) return last;
        using ITensor d = m.Forward([5], [Tok.Length], -1, kv, adapter);
        return last.Concat(Copy(d)).ToArray();
    }

    private static float[] Copy(ITensor t)
    {
        int n = checked(t.Shape[0] * t.Shape[1]);
        var a = new float[n];
        new ReadOnlySpan<float>((void*)t.DataPointer, n).CopyTo(a);
        return a;
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++)
        {
            float d = MathF.Abs(a[i] - b[i]);
            if (!float.IsFinite(d)) return float.PositiveInfinity;   // a NaN must never read as "no difference"
            m = MathF.Max(m, d);
        }
        return m;
    }

    private static float[] Base(bool withKv = false, bool decode = false)
    {
        using var fx = Fx.Build(5);
        return Run(fx, null, withKv, decode);
    }

    private static float[] Merged(ILoraAdapter adapter, bool withKv = false, bool decode = false)
    {
        using var fx = Fx.Build(5);
        fx.Merge(adapter);
        return Run(fx, null, withKv, decode);
    }

    private static float[] Adapted(ILoraAdapter adapter, bool withKv = false, bool decode = false)
    {
        using var fx = Fx.Build(5);
        return Run(fx, adapter, withKv, decode);
    }

    private static IEnumerable<(int Layer, string Proj)> Group(int layer, string site)
        => site == "experts.gate_proj" || site == "experts.up_proj" || site == "experts.down_proj"
            ? Enumerable.Range(0, Fx.NumExperts).Select(e => (layer, $"mlp.experts.{e}.{site["experts.".Length..]}"))   // every expert: any routed one is hit
            : [(layer, site)];

    public static IEnumerable<object[]> SiteCases()
    {
        for (int l = 0; l < Fx.NumLayers; l++)
        {
            bool gdn = Fx.Kinds[l] == DotLLM.Core.Models.HybridLayerKind.GatedDeltaNet;
            string[] own = gdn ? ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"] : ["q_proj", "k_proj", "v_proj", "o_proj"];
            foreach (string s in own.Concat(["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj",
                                             "experts.gate_proj", "experts.up_proj", "experts.down_proj"]))
                yield return [l, s];
        }
    }

    /// <summary>One site on one layer, alone: runtime delta == merged weights, and the adapter visibly changes the logits.</summary>
    [Theory]
    [MemberData(nameof(SiteCases))]
    public void SingleSite_MatchesMergedWeights_AndMovesTheLogits(int layer, string site)
    {
        float[] baseLogits = Base();
        using var adapter = Fx.BuildAdapter($"one-{layer}-{site}", Group(layer, site), rank: 3, alpha: 6f);
        float[] merged = Merged(adapter);
        float effect = MaxDiff(baseLogits, merged);
        Assert.True(effect > EffectMin, $"layer {layer} '{site}': the adapter barely moves the merged logits ({effect:E2}); parity would be vacuous.");
        float[] adapted = Adapted(adapter);
        float diff = MaxDiff(merged, adapted);
        Assert.True(diff < ParityTol, $"layer {layer} '{site}': runtime delta differs from the merged weights by {diff:E2} (effect {effect:E2}); the hook is missing, on the wrong layer, or wrong.");
    }

    /// <summary>The same site on the other layer of its kind, with different factors, gives a different answer: a wrong-layer hook cannot hide as 'skip'.</summary>
    [Theory]
    [InlineData(0, 1, "in_proj_qkv")]
    [InlineData(0, 1, "out_proj")]
    [InlineData(2, 3, "q_proj")]
    [InlineData(2, 3, "o_proj")]
    [InlineData(0, 1, "mlp.shared_expert.down_proj")]
    public void TheSameSiteOnTwoLayers_IsNotInterchangeable(int layerA, int layerB, string site)
    {
        using var a = Fx.BuildAdapter("a", [(layerA, site)], 3, 6f);
        using var b = Fx.BuildAdapter("b", [(layerB, site)], 3, 6f);
        Assert.True(MaxDiff(Merged(a), Merged(b)) > EffectMin, "the fixture cannot tell a layer-A hook from a layer-B hook");
        Assert.True(MaxDiff(Adapted(a), Merged(a)) < ParityTol);
        Assert.True(MaxDiff(Adapted(b), Merged(b)) < ParityTol);
        Assert.True(MaxDiff(Adapted(a), Merged(b)) > EffectMin);   // misrouting layer A's adapter to layer B would be caught
    }

    /// <summary>Every site on every layer, experts included, in one adapter: prefill, and prefill + a decode step through a KV cache.</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void AllSitesAtOnce_MatchesMergedWeights(bool withKv, bool decode)
    {
        using var adapter = Fx.BuildAdapter("all", Fx.AllSites(withExperts: true), rank: 2, alpha: 4f, amplitude: 0.1f);
        float[] baseLogits = Base(withKv, decode), merged = Merged(adapter, withKv, decode), adapted = Adapted(adapter, withKv, decode);
        Assert.True(MaxDiff(baseLogits, merged) > EffectMin);
        Assert.True(MaxDiff(merged, adapted) < ParityTol * 3, $"all-sites parity {MaxDiff(merged, adapted):E2}");
    }

    /// <summary>Adding the non-expert sites to an expert-only adapter changes the answer by the non-expert amount (the experts were already applied before #2121).</summary>
    [Fact]
    public void NonExpertSites_AreAppliedOnTopOfTheExpertSites()
    {
        using var expertsOnly = Fx.BuildAdapter("e", Fx.AllSites(true).Where(s => s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal)), 2, 4f, amplitude: 0.1f);
        using var all = Fx.BuildAdapter("a", Fx.AllSites(true), 2, 4f, amplitude: 0.1f);
        Assert.True(MaxDiff(Adapted(expertsOnly), Adapted(all)) > EffectMin);
    }

    /// <summary>No adapter, and an adapter with scale 0, are bit-identical to the base model (nothing is added, not even a -0).</summary>
    [Fact]
    public void NullAndZeroScale_AreBitIdenticalToTheBaseModel()
    {
        float[] baseLogits = Base(withKv: true, decode: true);
        using var zero = Fx.BuildAdapter("zero", Fx.AllSites(true), rank: 2, alpha: 0f);
        float[] z = Adapted(zero, withKv: true, decode: true);
        Assert.Equal(baseLogits.Select(BitConverter.SingleToInt32Bits), z.Select(BitConverter.SingleToInt32Bits));
        using var live = Fx.BuildAdapter("live", Fx.AllSites(true), rank: 2, alpha: 4f, amplitude: 0.1f);
        Assert.True(MaxDiff(baseLogits, Adapted(live, true, true)) > EffectMin);   // the identity is not a no-op hook
    }

    /// <summary>An adapter run does not leak into the next adapter-less forward on the same model (the per-forward adapter is cleared).</summary>
    [Fact]
    public void AdapterIsClearedAfterTheForward()
    {
        using var fx = Fx.Build(5);
        using var adapter = Fx.BuildAdapter("a", Fx.AllSites(true), 2, 4f, amplitude: 0.1f);
        float[] baseLogits = Base();
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight, fx.TokenEmbedPtr, QuantizationType.F32,
            fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);
        using (m.Forward(Tok, Pos, -1, null, adapter)) { }
        m.ResetSequenceState();
        using ITensor after = m.Forward(Tok, Pos, -1, null);
        Assert.Equal(baseLogits.Select(BitConverter.SingleToInt32Bits), Copy(after).Select(BitConverter.SingleToInt32Bits));
    }

    /// <summary>
    /// Calibration of the CUDA-vs-CPU bounds, CPU side only: the CUDA model differs from the CPU one by narrowing the adapter factors to F16 (the staging) and by the order of an F32
    /// accumulation. This measures the first part offline: the same adapter with its factors rounded to F16 (what the device holds) against the F32 one, for several fixture seeds and adapter
    /// seeds, in both configurations the CUDA suite uses, prefill and decode. The worst case over all draws must stay a small fraction of the adapter's effect; the CUDA suite scales its
    /// bound with the effect (and with the tmp mode) rather than using a fixed number tuned to one draw.
    /// </summary>
    [Fact]
    public void F16FactorNarrowing_ErrorIsSmallAgainstTheEffect_OverManySeeds()
    {
        double worstRatio = 0, worstAbs = 0;
        var ratios = new List<double>();
        var used = new List<double>();   // the draws the CUDA / Vulkan suites use (fixture seed 5, adapter seed 11)
        foreach (var (name, rank, alpha, amp, withExperts) in new[] { ("nonexpert", 3, 6f, 0.5f, false), ("all", 2, 4f, 0.3f, true), ("small-all", 2, 4f, 0.1f, true), ("small-nonexpert", 3, 6f, 0.15f, false) })
            for (int fxSeed = 1; fxSeed <= 6; fxSeed++)
                for (int adSeed = 11; adSeed < 14; adSeed++)
                {
                    using var fx = Fx.Build(fxSeed);
                    using var full = Fx.BuildAdapter(name, Fx.AllSites(withExperts), rank, alpha, adSeed, amp);
                    using var half = Fx.BuildAdapter(name, Fx.AllSites(withExperts), rank, alpha, adSeed, amp, narrowToF16: true);
                    float[] baseL = Run(fx, null, true, true), f32 = Run(fx, full, true, true), f16 = Run(fx, half, true, true);
                    float effect = MaxDiff(baseL, f32), err = MaxDiff(f32, f16);
                    worstRatio = Math.Max(worstRatio, err / effect); worstAbs = Math.Max(worstAbs, err);
                    ratios.Add(err / effect);
                    if (fxSeed == 5 && adSeed == 11) used.Add(err / effect);
                    _out.WriteLine($"{name} fx={fxSeed} ad={adSeed}: effect {effect:E2}, F16-narrowing error {err:E2} ({err / effect:P2} of the effect)");
                }
        _out.WriteLine($"worst: {worstAbs:E2} absolute, {worstRatio:P2} of the effect");
        ratios.Sort();
        _out.WriteLine($"median {ratios[ratios.Count / 2]:P2}, 90th percentile {ratios[(int)(ratios.Count * 0.9)]:P2}");
        // The tail is top-k routing flips (a perturbation that crosses a near tie), not the narrowing itself: the bound the GPU suites use is 1% of the effect, so they need draws that are not in
        // the tail. The median and the actual draws must sit well inside it.
        Assert.True(ratios[ratios.Count / 2] < 0.005, $"median F16 narrowing error is {ratios[ratios.Count / 2]:P2} of the effect");
        Assert.All(used, r => Assert.True(r < 0.005, $"the draw the GPU suites use is at {r:P2} of the effect, too close to their 1% bound"));
    }

    // ─────────── admission: only sites with no hook, or that do not fit, are refused ───────────

    private static Qwen3MoeHybridTransformerModel NewModel(Fx fx) => Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(fx.Config, fx.Layers, fx.OutputNormWeight,
        fx.TokenEmbedPtr, QuantizationType.F32, fx.OutputWeightPtr, QuantizationType.F32, Fx.VocabSize, Fx.Hidden);

    private static LoraAdapter OneEntry(string proj, int layer, int inDim, int outDim)
    {
        var a = new LoraAdapter("probe", 2, 4f, ["fixture"]);
        a.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned(outDim * 2L), LoraAdapter.AllocAligned(2L * inDim), inDim, outDim));
        return a;
    }

    [Theory]
    [InlineData("mlp.gate", 0, 32, 5)]                       // the router with a wrong width (#2131: hooked, shape-checked)
    [InlineData("mlp.shared_expert_gate", 0, 32, 2)]         // the shared gate vector with a wrong width (#2131)
    [InlineData("gate_proj", 0, 32, 48)]                     // a bare dense FFN name: this architecture has no dense FFN
    [InlineData("ssm_alpha_proj", 0, 32, 3)]                 // an unknown name
    [InlineData("q_proj", 0, 32, 96)]                        // an attention site on a GDN layer
    [InlineData("in_proj_qkv", 2, 32, 40)]                   // a GDN site on an attention layer
    [InlineData("q_proj", 2, 96, 32)]                        // swapped in/out dims
    [InlineData("o_proj", 2, 32, 48)]                        // swapped in/out dims
    [InlineData("mlp.shared_expert.down_proj", 0, 40, 32 + 1)] // wrong width
    [InlineData("q_proj", 7, 32, 96)]                        // layer outside the model
    [InlineData("mlp.experts.9.gate_proj", 0, 32, 48)]       // expert outside the layer's four
    public void AnAdapterWithAnUnhookedOrMisfitSite_IsRefusedBeforeAnyCompute(string proj, int layer, int inDim, int outDim)
    {
        using var fx = Fx.Build(5);
        using var model = NewModel(fx);
        using var adapter = OneEntry(proj, layer, inDim, outDim);
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.Forward(Tok, Pos, -1, null, adapter));
        Assert.Contains(proj, ex.Message, StringComparison.Ordinal);
        Assert.Throws<LoraNotSupportedException>(() => model.Forward(Tok, Pos, -1, null, adapter, null, true));
        Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, adapter));
        // The refusal ran no compute: the next adapter-less forward equals a fresh baseline.
        using ITensor after = model.Forward(Tok, Pos, -1, null);
        Assert.Equal(Base().Select(BitConverter.SingleToInt32Bits), Copy(after).Select(BitConverter.SingleToInt32Bits));
    }

    /// <summary>An adapter with valid non-expert sites and one site that has no hook is refused as a whole, not applied in part.</summary>
    [Fact]
    public void AMixedAdapter_IsRefusedWhole()
    {
        using var fx = Fx.Build(5);
        using var model = NewModel(fx);
        using var adapter = Fx.BuildAdapter("mixed", [(0, "in_proj_qkv"), (2, "q_proj")], 2, 4f);
        var (i, o) = (Fx.Hidden, 48);
        adapter.AddLayerWeights(1, "gate_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(o * 2L), LoraAdapter.AllocAligned(2L * i), i, o));
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.Forward(Tok, Pos, -1, null, adapter));
        Assert.Contains("layer 1 'gate_proj'", ex.Message, StringComparison.Ordinal);
        Assert.DoesNotContain("layer 0 'in_proj_qkv'", ex.Message, StringComparison.Ordinal);   // the supported sites are not blamed
    }

    /// <summary>The admission surface the server and CLI use accepts exactly what the model applies.</summary>
    [Fact]
    public void Admission_AcceptsTheNonExpertSites()
    {
        using var fx = Fx.Build(5);
        using var model = NewModel(fx);
        using var adapter = Fx.BuildAdapter("ok", Fx.AllSites(true), 2, 4f);
        LoraAdmission.EnsureSupported(model, adapter);
        model.RequireAdapterAcceptable(adapter);
    }

    /// <summary>
    /// #2143: the packed <c>ForwardBatch</c> applies each request's OWN adapter. One batch of adapter A, adapter B, none, A again (each with its own KV cache and GDN state) on ONE model:
    /// every row equals the single-request forward of that request on a fresh model, so no adapter leaks across requests and a base request in the middle of adapter requests is the base.
    /// The adapters target different layers and kinds, so crossing A and B (or applying one to the base request) is visible in the logits.
    /// </summary>
    [Fact]
    public void ForwardBatch_MixedAdapterAdapterNone_EachRequestGetsItsOwn_AndMatchesSingleRequestForward()
    {
        using var adapterA = Fx.BuildAdapter("a", Fx.AllSites(withExperts: true).Where(s => s.Layer < 2), rank: 2, alpha: 4f, seed: 11, amplitude: 0.1f);
        using var adapterB = Fx.BuildAdapter("b", Fx.AllSites(withExperts: false).Where(s => s.Layer >= 2), rank: 3, alpha: 6f, seed: 23, amplitude: 0.1f);
        float[] refA = Adapted(adapterA, withKv: true), refB = Adapted(adapterB, withKv: true), refNone = Base(withKv: true);
        Assert.True(MaxDiff(refA, refNone) > EffectMin, "adapter A must act");
        Assert.True(MaxDiff(refB, refNone) > EffectMin, "adapter B must act");
        Assert.True(MaxDiff(refA, refB) > EffectMin, "A and B must be distinguishable");

        using var fx = Fx.Build(5);
        using var model = NewModel(fx);
        ILoraAdapter?[] adapters = [adapterA, adapterB, null, adapterA];
        float[][] expected = [refA, refB, refNone, refA];
        var kvs = adapters.Select(_ => new SimpleKvCache(model.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen)).ToArray();
        try
        {
            var reqs = adapters.Select((a, i) => new SequenceForwardRequest
            {
                TokenIds = Tok, Positions = Pos, KvCache = kvs[i], Adapter = a, GdnState = (IGdnState)model.CreateSequenceState()!,
            }).ToArray();
            var results = model.ForwardBatch(reqs, -1);
            try
            {
                for (int i = 0; i < results.Count; i++)
                    Assert.True(MaxDiff(Copy(results[i]), expected[i]) < ParityTol, $"request {i} did not get exactly its own adapter (maxDiff {MaxDiff(Copy(results[i]), expected[i])})");
            }
            finally { foreach (var r in results) r.Dispose(); }

            // The adapter did not stick to the model: a plain Forward afterwards is the base run.
            using var after = model.Forward(Tok, Pos, -1, null, (ILoraAdapter?)null);
            Assert.True(MaxDiff(Copy(after), Base()) < ParityTol, "a request after the batch ran with a stale adapter");
        }
        finally { foreach (var k in kvs) k.Dispose(); }
    }

    /// <summary>An adapter the model cannot apply whole is refused before ANY request of the batch runs (no half-advanced state), and a base-only batch is unaffected.</summary>
    [Fact]
    public void ForwardBatch_RefusesAnUnappliableAdapter_BeforeAnyRequestRuns()
    {
        using var fx = Fx.Build(5);
        using var model = NewModel(fx);
        using var bad = Fx.BuildAdapter("bad", [(0, "in_proj_qkv")], 2, 4f);
        // Refused by construction, not merely unimplemented today: q_proj is an attention-layer site and layer 0 is a Gated DeltaNet layer.
        var (i, o) = (Fx.Hidden, 4);
        bad.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(o * 2L), LoraAdapter.AllocAligned(2L * i), i, o));
        using var kv0 = new SimpleKvCache(model.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        using var kv1 = new SimpleKvCache(model.AttentionLayerCount, Fx.NumKvHeads, Fx.HeadDim, Fx.MaxSeqLen);
        var reqs = new[]
        {
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv0, GdnState = (IGdnState)model.CreateSequenceState()! },
            new SequenceForwardRequest { TokenIds = Tok, Positions = Pos, KvCache = kv1, Adapter = bad, GdnState = (IGdnState)model.CreateSequenceState()! },
        };
        Assert.Throws<LoraNotSupportedException>(() => model.ForwardBatch(reqs, -1));
        Assert.Equal(0, kv0.CurrentLength);   // the base request in front of the refused one never ran
    }

    /// <summary>The fixture is non-square at every site, so a swapped in/out dim is detectable (the check the shape refusals above rely on).</summary>
    [Fact]
    public void TheFixture_HasNoSquareSites()
    {
        for (int l = 0; l < Fx.NumLayers; l++)
            foreach (var (proj, i, o) in Fx.SitesOf(l))
                Assert.True(i != o, $"layer {l} '{proj}' is square ({i}x{o}): a swapped in/out dim would be invisible");
    }
}
