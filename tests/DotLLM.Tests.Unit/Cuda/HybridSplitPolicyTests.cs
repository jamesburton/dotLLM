using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2538 (review item 3): the split host's two #2411 paths (host embedding gather, MMQ decode GEMV) are the default on Muse Glimmer only; other
/// architectures keep the earlier paths unless a switch opts in. Pure: no GPU, no process-wide state.
/// </summary>
public sealed class HybridSplitPolicyTests
{
    private static ModelConfig Config(Architecture arch) => new()
    {
        Architecture = arch, VocabSize = 1000, HiddenSize = 256, IntermediateSize = 512, NumLayers = 2,
        NumAttentionHeads = 4, NumKvHeads = 2, HeadDim = 64, MaxSequenceLength = 4096, NormEpsilon = 1e-5f,
        MuseGlimmer = arch == Architecture.MuseGlimmer ? new MuseGlimmerConfig { LogitScale = 1f } : null,
    };

    [Theory]
    [InlineData(Architecture.MuseGlimmer, null, false, false)]   // default on Muse: host gather, MMQ
    [InlineData(Architecture.Llama, null, true, true)]           // default elsewhere: device table, floating-point GEMV (as before #2411)
    [InlineData(Architecture.BitNet, null, true, true)]
    [InlineData(Architecture.Llama, false, false, false)]        // =0 opts any architecture in
    [InlineData(Architecture.MuseGlimmer, true, true, true)]     // =1 restores the earlier path on Muse
    [InlineData(Architecture.Llama, true, true, true)]
    [InlineData(Architecture.MuseGlimmer, false, false, false)]
    public void Defaults_AreMuseGlimmerOnly_AndTheSwitchesOverrideEitherWay(Architecture arch, bool? @switch, bool deviceTable, bool legacyGemv)
    {
        var config = Config(arch);
        Assert.Equal(deviceTable, HybridSplitPolicy.UseDeviceEmbeddingTable(config, QuantizationType.Q4_K, @switch));
        Assert.Equal(legacyGemv, HybridSplitPolicy.UseLegacyDecodeGemv(config, @switch));
    }

    [Theory]
    [InlineData(QuantizationType.I2_S)]           // one scale for the whole tensor, after the codes: a row alone has no scale
    [InlineData(QuantizationType.NVFP4)]
    [InlineData(QuantizationType.TERN_B64_F16)]
    public void TablesTheGatherCannotDecode_StayOnTheDevice_WhateverTheSwitch(QuantizationType type)
    {
        var muse = Config(Architecture.MuseGlimmer);
        Assert.True(HybridSplitPolicy.UseDeviceEmbeddingTable(muse, type, null));
        Assert.True(HybridSplitPolicy.UseDeviceEmbeddingTable(muse, type, false));
        Assert.False(HybridSplitPolicy.UseDeviceEmbeddingTable(muse, QuantizationType.F16, null));
        Assert.False(HybridSplitPolicy.UseDeviceEmbeddingTable(muse, QuantizationType.Q8_0, null));
    }

    [Theory]
    [InlineData("1", true)]
    [InlineData("0", false)]
    [InlineData(null, null)]
    [InlineData("", null)]
    [InlineData("true", null)]
    public void Switch_IsThreeState(string? value, bool? expected) => Assert.Equal(expected, HybridSplitPolicy.ParseSwitch(value));
}
