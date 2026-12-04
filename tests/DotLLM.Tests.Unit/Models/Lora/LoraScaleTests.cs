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
}
