using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using Xunit;

namespace DotLLM.Tests.Unit.Models;

/// <summary>
/// <see cref="LoraAdapter.IsCompatible"/> on a hand-built Qwen3.5-style hybrid config (issue #2097, review B2): the Gated DeltaNet projections and the fused gated
/// <c>q_proj</c> are known, a wrong shape is not, and a GDN name on a full-attention layer is not. Pure config math, so CI runs it without a model.
/// </summary>
public sealed class LoraAdapterCompatibilityTests
{
    private const int H = 64, Inter = 128, Heads = 4, KvHeads = 2, HeadDim = 8, NV = 4, NK = 2, DS = 8;

    private static ModelConfig Config() => new()
    {
        Architecture = Architecture.Qwen3HybridDense,
        VocabSize = 10, HiddenSize = H, IntermediateSize = Inter, NumLayers = 2, NumAttentionHeads = Heads, NumKvHeads = KvHeads, HeadDim = HeadDim, MaxSequenceLength = 64,
        HybridLayout = new HybridLayerLayout
        {
            LayerKind = [HybridLayerKind.GatedDeltaNet, HybridLayerKind.Attention], HeadCountKv = [0, KvHeads], FeedForwardLength = [Inter, Inter],
        },
        GdnConfig = new GatedDeltaNetConfig(FullAttnInterval: 2, NVHead: NV, NKHead: NK, DState: DS, DInner: NV * DS, DConv: 4),
    };

    private static LoraAdapter With(params (int Layer, string Proj, int In, int Out)[] sites)
    {
        var a = new LoraAdapter("t", 1, 1, sites.Select(s => s.Proj).Distinct().ToArray());
        foreach (var s in sites)
            a.AddLayerWeights(s.Layer, s.Proj, new LoraLayerWeights(LoraAdapter.AllocAligned(s.Out), LoraAdapter.AllocAligned(s.In), s.In, s.Out));
        return a;
    }

    [Fact]
    public void AllHybridSiteKinds_WithTheRightShapes_AreCompatible()
    {
        int vDim = NV * DS, qOut = Heads * HeadDim, kvOut = KvHeads * HeadDim;
        using var a = With(
            (0, "in_proj_qkv", H, (2 * NK + NV) * DS), (0, "in_proj_z", H, vDim), (0, "in_proj_a", H, NV), (0, "in_proj_b", H, NV), (0, "out_proj", vDim, H),
            (1, "q_proj", H, 2 * qOut), (1, "k_proj", H, kvOut), (1, "v_proj", H, kvOut), (1, "o_proj", qOut, H),
            (0, "gate_proj", H, Inter), (1, "up_proj", H, Inter), (1, "down_proj", Inter, H));
        Assert.True(a.IsCompatible(Config()));
    }

    [Theory]
    [InlineData(0, "out_proj", 7, 64)]          // wrong input width
    [InlineData(0, "in_proj_qkv", 64, 32)]      // wrong output width
    [InlineData(0, "in_proj_a", 64, 8)]         // a/b have NVHead outputs
    [InlineData(1, "q_proj", 64, 32)]           // the hybrid's q_proj is the fused [q | gate], twice the heads
    [InlineData(1, "out_proj", 32, 64)]         // a GDN projection on a full-attention layer
    [InlineData(0, "q_proj", 64, 64)]           // a full-attention projection on a GDN layer
    public void WrongShapeOrWrongLayerKind_IsRejected(int layer, string proj, int inDim, int outDim)
    {
        using var a = With((layer, proj, inDim, outDim));
        Assert.False(a.IsCompatible(Config()));
    }
}
