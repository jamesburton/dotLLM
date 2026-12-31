using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Tests.Unit.Models;
using Xunit;
using Xunit.Abstractions;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;
using Ref = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Ref;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2421: an IQ-quant <c>muse-glimmer</c> GGUF run without a KV cache must NOT take the cacheless F32 "high-precision" IQ forward
/// (<c>EnableHighPrecisionIQuants</c>, opt-in via <c>DOTLLM_ENABLE_HIGH_PRECISION_IQUANTS=1</c>): that forward has none of the Muse ops (gated attention,
/// sandwich norms at eps 1e-8, weightless embedding norm, NoPE layers, scale-then-soft-cap). Synthetic Glimmer GGUF with IQ4_NL projections; the
/// reference is the CPU double reference over the same weights' IQ4_NL round trip. The <c>HighPrecisionForwards</c> counter shows which path ran, and the
/// perturbation arm (<see cref="HighPrecision_WouldBeWrong_OnThisFixture"/>) shows the fixture and band can tell the two paths apart.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaMuseGlimmerIqRoutingTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-muse-iq-{Guid.NewGuid():N}");
    private readonly bool _hpBefore = CudaTransformerModel.EnableHighPrecisionIQuants;
    private const double Tol = 1.5e-1;   // F16 activations over IQ4_NL weights vs the double reference
    private const double Separation = 1.0;

    public CudaMuseGlimmerIqRoutingTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }

    public void Dispose()
    {
        CudaTransformerModel.EnableHighPrecisionIQuants = _hpBefore;
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    private static bool CudaPresent() { try { return CudaDevice.IsAvailable(); } catch { return false; } }

    private static unsafe float[] LastRow(ITensor logits)
    {
        int rows = logits.Shape[0], vocab = logits.Shape[1]; var row = new float[vocab];
        new ReadOnlySpan<float>((float*)logits.DataPointer + (long)(rows - 1) * vocab, vocab).CopyTo(row); return row;
    }

    /// <summary>Cacheless forward of the whole prompt on the IQ4_NL Glimmer GGUF with the high-precision gate set; returns (last row, counter).</summary>
    private (float[] Row, long Hp) RunCacheless(bool hpGate, bool iq = true)
    {
        CudaTransformerModel.EnableHighPrecisionIQuants = hpGate;
        var wts = MuseGlimmerGgufTests.BuildWeights(new Cfg());
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(wts, iq4nlProjections: iq));
        var prompt = MuseGlimmerGgufTests.Prompt;
        var (model, gguf, _) = CudaModelLoader.LoadFromGguf(path);
        using (gguf) using (model)
        {
            using ITensor logits = model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), 0, null);
            return (LastRow(logits), ((CudaTransformerModel)model).HighPrecisionForwards);
        }
    }

    private static double[] Reference()
    {
        var q = MuseGlimmerGgufTests.DequantizeProjections(MuseGlimmerGgufTests.BuildWeights(new Cfg()));
        return MuseGlimmerGgufTests.Forward(q, MuseGlimmerGgufTests.Prompt, new Ref());
    }

    [SkippableFact]
    public void IqGlimmer_Cacheless_StaysOnTheMuseAwarePath()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var (row, hp) = RunCacheless(hpGate: true);
        double d = MuseGlimmerGgufTests.MaxAbsDiff(row, Reference());
        _out.WriteLine($"HighPrecisionForwards={hp}  max|cuda - reference| = {d:E3}");
        Assert.Equal(0, hp);
        Assert.True(d < Tol, $"max diff {d:E3}");
    }

    [SkippableFact]
    public void HighPrecision_WouldBeWrong_OnThisFixture()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        // Perturbation arm: force the Muse-blind forward and require it to leave the band; the guard in ShouldUseHighPrecisionForward is what keeps it off.
        CudaTransformerModel.MuseAllowHighPrecisionMutant = true;
        try
        {
            var (row, hp) = RunCacheless(hpGate: true);
            double d = MuseGlimmerGgufTests.MaxAbsDiff(row, Reference());
            _out.WriteLine($"mutant: HighPrecisionForwards={hp}  max|cuda - reference| = {d:E3}");
            Assert.True(hp > 0, "the high-precision forward did not run: the mutant is inert");
            Assert.True(d > Separation, $"the Muse-blind forward is only {d:E3} from the reference; the fixture cannot tell the paths apart");
        }
        finally { CudaTransformerModel.MuseAllowHighPrecisionMutant = false; }
    }

    [SkippableFact]
    public void IqGlimmer_Cacheless_MatchesWithTheGateOff()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var (row, hp) = RunCacheless(hpGate: false);
        Assert.Equal(0, hp);
        Assert.True(MuseGlimmerGgufTests.MaxAbsDiff(row, Reference()) < Tol);
    }
}
