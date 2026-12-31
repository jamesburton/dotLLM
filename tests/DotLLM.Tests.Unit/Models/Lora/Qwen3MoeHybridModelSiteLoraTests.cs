using Xunit;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Tests.Unit.Models.Architectures;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Embedding + LM-head LoRA on the CPU Qwen3.5 / 3.6 MoE hybrid host (#2334). Oracle: the same model built over a table / head with the adapter's DENSE delta merged in (the kit computes
/// it in double, no hook code). Vocabulary 301 (not a tile multiple), hidden 32, embedding rank 3 / scale 1.75, head rank 5 / scale 0.5: every dimension and both sites' rank and scale differ.
/// Each test can fail: the mutants (<see cref="ModelSiteLora.SiteMutant"/>) are run against the same oracle and must be detected; <c>Fixture_DetectsEveryMutant</c> is the proof.
/// </summary>
public sealed unsafe class Qwen3MoeHybridModelSiteLoraTests : IDisposable
{
    private const int H = Qwen3MoeHybridLoraFixture.Hidden;
    private const int V = ModelSiteLoraKit.Vocab;
    private static readonly int[] Tokens = [7, 300, 0, 150, 7, 299];
    private readonly Qwen3MoeHybridLoraFixture _fx = Qwen3MoeHybridLoraFixture.Build(5);
    private readonly float[] _emb = ModelSiteLoraKit.RandomTable(V, H, 0.2f, 101);
    private readonly float[] _head = ModelSiteLoraKit.RandomTable(V, H, 0.2f, 102);
    private readonly List<nint> _pins = [];

    private nint Pin(float[] data)
    {
        nint p = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)(data.Length * 4), 64);
        data.CopyTo(new Span<float>((void*)p, data.Length));
        _pins.Add(p);
        return p;
    }

    private float[] Run(float[] emb, float[] head, ILoraAdapter? adapter, int[]? tokens = null)
    {
        tokens ??= Tokens;
        using var m = Qwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(_fx.Config with { VocabSize = V }, _fx.Layers, _fx.OutputNormWeight, Pin(emb), QuantizationType.F32, Pin(head), QuantizationType.F32, V, H);
        using ITensor t = m.Forward(tokens, Enumerable.Range(0, tokens.Length).ToArray(), -1, null, adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray();
    }

    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void ModelSitesOnlyAdapter_MatchesMergedWeights(bool embed, bool head)
    {
        using var kit = new ModelSiteLoraKit(V, H, embed, head);
        float[] expected = Run(ModelSiteLoraKit.Merge(_emb, kit.EmbDelta), ModelSiteLoraKit.Merge(_head, kit.HeadDelta), null);
        float[] actual = Run(_emb, _head, kit.Adapter);
        float[] baseline = Run(_emb, _head, null);
        float moved = ModelSiteLoraKit.Worst(expected, baseline);
        Assert.True(moved > 0.05f, $"fixture too weak: the adapter moves the logits by only {moved:E2}");
        float err = ModelSiteLoraKit.Worst(expected, actual);
        Assert.True(err <= 2e-4f * Math.Max(1f, ModelSiteLoraKit.Peak(expected)), $"embed={embed} head={head}: runtime vs merged {err:E3} (effect {moved:E3})");
    }

    [Fact]
    public void ScaleZero_IsBitIdenticalToTheBase_EvenWithPoisonedFactors()
    {
        using var kit = new ModelSiteLoraKit(V, H, true, true, embScale: 0f, headScale: 0f);
        foreach (var site in new[] { LoraAdapter.EmbedTokensSite, LoraAdapter.LmHeadSite })
        {
            var w = kit.Adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, site)!.Value;
            int n = (site == LoraAdapter.EmbedTokensSite ? ModelSiteLoraKit.EmbRank * V : ModelSiteLoraKit.HeadRank * H);
            for (int i = 0; i < n; i++) ((float*)w.BHandle)[i] = float.NaN;   // 0 * NaN = NaN: a host that runs a scale-0 site cannot stay bit identical
        }
        float[] baseline = Run(_emb, _head, null);
        float[] actual = Run(_emb, _head, kit.Adapter);
        Assert.True(baseline.AsSpan().SequenceEqual(actual), "scale 0 on both model sites must be bit identical to no adapter");
    }

    [Fact]
    public void TiedStyleSeparation_EmbeddingAdapterLeavesTheHeadAndViceVersa()
    {
        // Head and lookup tables are the SAME values here (a tied checkpoint's content); each adapter side may move only its own side.
        float[] shared = _emb;
        using var e = new ModelSiteLoraKit(V, H, true, false);
        using var h = new ModelSiteLoraKit(V, H, false, true);
        float[] mergedLookupOnly = Run(ModelSiteLoraKit.Merge(shared, e.EmbDelta), shared, null);
        Assert.True(ModelSiteLoraKit.Worst(mergedLookupOnly, Run(shared, shared, e.Adapter)) <= 2e-4f * Math.Max(1f, ModelSiteLoraKit.Peak(mergedLookupOnly)));
        float[] mergedHeadOnly = Run(shared, ModelSiteLoraKit.Merge(shared, h.HeadDelta), null);
        Assert.True(ModelSiteLoraKit.Worst(mergedHeadOnly, Run(shared, shared, h.Adapter)) <= 2e-4f * Math.Max(1f, ModelSiteLoraKit.Peak(mergedHeadOnly)));
        // the cross-applied (delta merged into BOTH tables) answer must be measurably different, or the assertions above could not fail
        float[] crossed = Run(ModelSiteLoraKit.Merge(shared, e.EmbDelta), ModelSiteLoraKit.Merge(shared, e.EmbDelta), null);
        Assert.True(ModelSiteLoraKit.Worst(crossed, mergedLookupOnly) > 0.05f);
    }

    [Fact]
    public void Fixture_DetectsEveryMutant()
    {
        using var kit = new ModelSiteLoraKit(V, H, true, true);
        float[] expected = Run(ModelSiteLoraKit.Merge(_emb, kit.EmbDelta), ModelSiteLoraKit.Merge(_head, kit.HeadDelta), null);
        float tol = 2e-4f * Math.Max(1f, ModelSiteLoraKit.Peak(expected));
        foreach (var mutant in ModelSiteLoraKit.EmbeddingMutants.Concat(ModelSiteLoraKit.HeadMutants))
        {
            float err = ModelSiteLoraKit.Worst(expected, ModelSiteLoraKit.WithMutant(mutant, () => Run(_emb, _head, kit.Adapter)));
            Assert.True(err > 20 * tol, $"mutant {mutant} survived: deviates only {err:E2} (tolerance {tol:E2})");
        }
    }

    [Fact]
    public void RemainingRefusal_DoraMagnitudeOnAModelSite_IsRefusedByName()
    {
        using var dora = new LoraAdapter("dora", 5, 10f, ["lm_head"]);
        dora.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite,
            new LoraLayerWeights(LoraAdapter.AllocAligned(V * 5), LoraAdapter.AllocAligned(5 * H), H, V, MagnitudeHandle: LoraAdapter.AllocAligned(V)));
        var ex = Assert.ThrowsAny<LoraNotSupportedException>(() => Run(_emb, _head, dora));
        Assert.Contains("DoRA", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    public void Dispose()
    {
        foreach (nint p in _pins) System.Runtime.InteropServices.NativeMemory.AlignedFree((void*)p);
        _fx.Dispose();
    }
}
