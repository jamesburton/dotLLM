using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using Xunit;
using Fx = DotLLM.Tests.Unit.Models.Lora.IqLoraFixture;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// #2143, CPU (runs in CI): the fixture of the CUDA high-precision IQ-quant LoRA test (<c>CudaHighPrecisionIqLoraTests</c>, RTX 3060) can discriminate.
/// Its projections really are IQ4_NL, the adapter moves the CPU reference far beyond the provisional CUDA-vs-CPU tolerance, and every wrong behaviour the
/// CUDA mutants inject (one site skipped, the scale dropped, the delta applied twice) moves it beyond that tolerance too. Without this a CUDA mutant could
/// "survive" only because the fixture was too weak to show it.
/// </summary>
public sealed class IqLoraFixtureTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-iq-lora-" + Guid.NewGuid().ToString("N")[..12]);

    public void Dispose()
    {
        try { Directory.Delete(_dir, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private readonly Xunit.Abstractions.ITestOutputHelper _out;
    public IqLoraFixtureTests(Xunit.Abstractions.ITestOutputHelper output) => _out = output;

    [Fact]
    public void TheIqFixture_IsIq4Nl_AndEveryCudaMutant_MovesTheCpuReference_BeyondTheParityTolerance()
    {
        var (gguf, config) = Fx.Open(Fx.Write(Path.Combine(_dir, "iq.gguf")));
        using var _g = gguf;
        foreach (string t in new[] { "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down" })
            Assert.Equal(QuantizationType.IQ4_NL, gguf.TensorsByName[$"blk.0.{t}.weight"].QuantizationType);
        using var iqModel = TransformerModel.LoadFromGguf(gguf, config, ThreadingConfig.SingleThreaded);

        // The oracle is the F32 twin (same weights, dequantized): the CUDA high-precision forward runs F32 activations, while the CPU IQ4_NL kernels may
        // quantize activations to 8 bits. Measured here so the CUDA test's tolerance is not spent on the oracle's own error.
        var (twin, twinConfig) = Fx.Open(Fx.WriteF32Twin(Path.Combine(_dir, "iq-f32.gguf")));
        using var _t = twin;
        Assert.Equal(QuantizationType.F32, twin.TensorsByName["blk.0.attn_q.weight"].QuantizationType);
        using var model = TransformerModel.LoadFromGguf(twin, twinConfig, ThreadingConfig.SingleThreaded);
        float twinGap = Fx.MaxDiff(Fx.Cpu(iqModel, null), Fx.Cpu(model, null));
        _out.WriteLine($"CPU IQ4_NL kernels vs the F32 twin, base logits: max |diff| {twinGap:E3}");
        Assert.True(twinGap < 0.5f, $"the twin must be the same model (an unrelated model differs by O(1)): {twinGap}");
        using var adapter = Fx.Adapter(seed: 7);
        float[] baseline = Fx.Cpu(model, null);
        float[] adapted = Fx.Cpu(model, adapter);
        float effect = Fx.MaxDiff(baseline, adapted);
        Assert.True(effect > 20 * Fx.ParityTolerance, $"the adapter must move the logits visibly: {effect}");

        // The CUDA mutants, expressed as the adapter each one effectively applies.
        using var noO = Fx.Adapter(seed: 7, skip: "o_proj");
        using var noDown = Fx.Adapter(seed: 7, skip: "down_proj");
        using var unscaled = Fx.Adapter(seed: 7, alpha: Fx.Rank);           // scale 1 instead of alpha / rank
        using var twice = Fx.Adapter(seed: 7, alpha: 2 * Fx.Alpha);         // the delta added twice
        foreach (var (name, mutant) in new (string, LoraAdapter)[] { ("skip o_proj", noO), ("skip down_proj", noDown), ("drop scale", unscaled), ("apply twice", twice) })
        {
            float d = Fx.MaxDiff(adapted, Fx.Cpu(model, mutant));
            Assert.True(d > 5 * Fx.ParityTolerance, $"{name}: {d} is within reach of the parity tolerance {Fx.ParityTolerance}");
        }

        // weight 0 is the base model exactly (the CUDA test asks the same of its forward).
        Assert.Equal(baseline, Fx.Cpu(model, new ScaledLoraAdapter(adapter, 0f)));
    }
}
