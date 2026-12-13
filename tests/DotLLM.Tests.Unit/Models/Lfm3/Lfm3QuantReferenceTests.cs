using DotLLM.Core.Configuration;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Lfm3;

/// <summary>
/// CPU-only reference study for the CUDA LFM3 quantized-weight parity (#2169). The CPU oracle quantizes ACTIVATIONS to int8 (Q8_1) for its Q8_0 / Q4_0 matmuls, the CUDA host does not, so a bound
/// between them mixes weight error, which both share, with the oracle's own activation error. The F32-decoded control (an F32 file holding exactly the quantized file's decoded weights) isolates the
/// second term: how far the quantized CPU model sits from the ideal-activation answer.
/// </summary>
public sealed class Lfm3QuantReferenceTests(ITestOutputHelper output)
{
    [Fact]
    public void Q4_0Encoder_RoundTripsThroughTheCpuDequantizer()
    {
        var rng = new Random(5);
        var data = Enumerable.Range(0, 256).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        var back = SyntheticLfm3Gguf.RoundTripEdit(QuantizationType.Q4_0)("x", data);
        double worst = 0;
        for (int b = 0; b < 8; b++)
        {
            float amax = data.Skip(b * 32).Take(32).Max(MathF.Abs);
            for (int i = 0; i < 32; i++) worst = Math.Max(worst, Math.Abs(back[b * 32 + i] - data[b * 32 + i]) / amax);
        }
        output.WriteLine($"Q4_0 round-trip worst error / block amax: {worst:E3}");
        Assert.InRange(worst, 1e-4, 0.1875);   // ggml Q4_0: at most 1.5 steps of amax / 8 (the asymmetric top code clamps at 15); zero would mean the encoder is a no-op
    }

    [Theory]
    [InlineData(QuantizationType.Q8_0)]
    [InlineData(QuantizationType.Q4_0)]
    public void CpuQuantizedModel_VersusItsF32DecodedControl(QuantizationType qt)
    {
        using var quant = new Lfm3CpuFixtureModel(qt: qt);
        using var control = new Lfm3CpuFixtureModel(SyntheticLfm3Gguf.RoundTripEdit(qt));
        var ids = Lfm3LoraFixture.Ids(37, quant.Config.VocabSize, 11); int[] decode = [5, 17, 3, 29, 41, 7];
        var q = Lfm3LoraFixture.CpuRows(quant.Model, null, ids, decode);
        var c = Lfm3LoraFixture.CpuRows(control.Model, null, ids, decode);
        var (rel, kl) = Lfm3LoraFixture.Worst(c, q);
        output.WriteLine($"{qt}: CPU quantized vs CPU F32-decoded control: worst relL2 {rel:E3}, worst KL {kl:E3}");
        Assert.True(rel > 0);
    }
}
