using DotLLM.Core.Lora;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// <see cref="LoraScale.IsZero"/> decides when an adapter-aware host runs its BASE forward instead (#2131): only a plain LoRA adapter with a zero scale qualifies. A zero-scale DoRA adapter is not
/// the base model (it still rescales every output row by m / ||W0||), so treating it as zero would let a host that cannot apply DoRA silently run the base instead of refusing it.
/// </summary>
public sealed class LoraScaleTests
{
    private static LoraAdapter Adapter(float alpha, bool dora)
    {
        const int rank = 2, inDim = 4, outDim = 3;
        var a = new LoraAdapter("t", rank, alpha, ["q_proj"]);
        a.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(outDim * rank), LoraAdapter.AllocAligned(rank * inDim), inDim, outDim,
            MagnitudeHandle: dora ? LoraAdapter.AllocAligned(outDim) : 0));
        return a;
    }

    [Fact]
    public void PlainZeroAlpha_IsZero_LiveIsNot()
    {
        using var zero = Adapter(0f, dora: false);
        using var live = Adapter(4f, dora: false);
        Assert.True(LoraScale.IsZero(zero));
        Assert.False(LoraScale.IsZero(live));
        Assert.Equal(2f, LoraScale.Of(live));
    }

    [Fact]
    public void WeightZeroView_IsZero()
    {
        using var live = Adapter(4f, dora: false);
        Assert.True(LoraScale.IsZero(new ScaledLoraAdapter(live, 0f)));   // --lora path=0
        Assert.False(LoraScale.IsZero(new ScaledLoraAdapter(live, 0.5f)));
    }

    [Fact]
    public void ZeroScaleDora_IsNotZero_SoHostsStillRefuseIt()
    {
        using var dora = Adapter(0f, dora: true);
        Assert.True(dora.HasDora);
        Assert.False(LoraScale.IsZero(dora));
        Assert.False(LoraScale.IsZero(new ScaledLoraAdapter(dora, 0f)));
    }

    /// <summary>
    /// Per site, not adapter-wide (#2131 review, ahead of per-site alpha #2207): an adapter whose adapter-level scale is 0 but whose one site has a non-zero effective scale (a PEFT
    /// <c>lora_alpha: 0</c> with an <c>alpha_pattern</c> entry) is NOT zero, or every host would silently drop it. The per-site scale is injected through the seam.
    /// </summary>
    [Fact]
    public void AdapterLevelZero_ButOneSiteNonZero_IsNotZero()
    {
        const int rank = 2;
        var a = new LoraAdapter("pattern", rank, 0f, ["q_proj", "v_proj"]);
        try
        {
            a.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(3 * rank), LoraAdapter.AllocAligned(rank * 4), 4, 3));
            a.AddLayerWeights(0, "v_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(5 * rank), LoraAdapter.AllocAligned(rank * 4), 4, 5));
            Assert.Equal(0f, LoraScale.Of(a));
            Assert.True(LoraScale.IsZero(a, (ad, w) => 0f));
            Assert.False(LoraScale.IsZero(a, (ad, w) => w.OutputDim == 5 ? 0.5f : 0f));   // only v_proj has a scale
            Assert.True(LoraScale.IsZero(a));   // today's LoraAdapterMath.SiteScale is adapter-wide: every site 0
        }
        finally { a.Dispose(); }
    }

    /// <summary>An adapter that cannot list its sites is never treated as zero (its per-site scales cannot be checked): it takes the adapter path, never a silent drop.</summary>
    [Fact]
    public void NonEnumerableAdapter_IsNotZero()
    {
        using var inner = Adapter(0f, dora: false);
        Assert.False(LoraScale.IsZero(new NoEnumeration(inner)));
    }

    private sealed class NoEnumeration(ILoraAdapter inner) : ILoraAdapter
    {
        public string Name => inner.Name;
        public int Rank => inner.Rank;
        public float Alpha => inner.Alpha;
        public IReadOnlyList<string> TargetModules => inner.TargetModules;
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => inner.GetLayerWeights(layerIndex, projName, region);
        public bool IsCompatible(DotLLM.Core.Models.ModelConfig baseConfig) => inner.IsCompatible(baseConfig);
        public void Dispose() { }
    }
}
