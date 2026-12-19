using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Tests.Unit.Models;
using Xunit;
using Xunit.Abstractions;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;
using Ref = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Ref;
using W = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.W;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// GGUF <c>muse-glimmer</c> on the CUDA host (#2411, epic #2404): the dense F16 layer loop with the gated attention output, weightless embedding
/// RMSNorm, sandwich norms at epsilon 1e-8, NoPE global layers and the scale-then-soft-cap head. The synthetic fixture and the independent
/// double-precision reference are the CPU tests' (<see cref="MuseGlimmerGgufTests"/>: window 4 over a 12-token prompt, so the window cuts keys on the
/// sliding layers). Each semantic has a production mutant (<c>CudaTransformerModel.Muse*Mutant</c>); a mutated forward must leave the parity band by a
/// wide margin, which shows the fixture, the tolerance and the kernel wiring can tell right from wrong.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaMuseGlimmerParityTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-muse-cuda-{Guid.NewGuid():N}");

    public CudaMuseGlimmerParityTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }

    public void Dispose()
    {
        ResetMutants();
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    // CUDA is an F16 forward (weights upload as F16, F16 activations; measured 3.4e-2 / 4.8e-2 with F32 residual) against a double reference; the CPU test band is 2e-3.
    private const double Tol = 1e-1;
    // Measured mutant distances are 3.0 to 9.9, i.e. 30x the F16 noise; require > 1.0.
    private const double Separation = 1.0;

    private static void ResetMutants()
    {
        CudaTransformerModel.MuseGateOffMutant = false;
        CudaTransformerModel.MuseNopeAsRopeMutant = false;
        CudaTransformerModel.MuseLogitOrderMutant = false;
        CudaTransformerModel.MuseEmbedNormOffMutant = false;
        CudaTransformerModel.MusePostNormEpsMutant = false;
    }

    private static bool CudaPresent()
    {
        try { return CudaDevice.IsAvailable(); } catch { return false; }
    }

    private static unsafe float[] LastRow(ITensor logits)
    {
        int rows = logits.Shape[0], vocab = logits.Shape[1]; var row = new float[vocab];
        new ReadOnlySpan<float>((float*)logits.DataPointer + (long)(rows - 1) * vocab, vocab).CopyTo(row); return row;
    }

    private string WriteGguf(W wts)
    {
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(wts));
        return path;
    }

    /// <summary>One-shot prefill of the whole prompt; the last row.</summary>
    private float[] RunPrefill(W wts, int[]? prompt = null)
    {
        prompt ??= MuseGlimmerGgufTests.Prompt;
        var (model, gguf, _) = CudaModelLoader.LoadFromGguf(WriteGguf(wts));
        using (gguf) using (model)
        {
            using var cache = model.CreateKvCache(prompt.Length + 8);
            using ITensor logits = model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), 0, cache);
            return LastRow(logits);
        }
    }

    [SkippableFact]
    public void Prefill_MatchesIndependentReference()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var wts = MuseGlimmerGgufTests.BuildWeights(new Cfg());
        double d = MuseGlimmerGgufTests.MaxAbsDiff(RunPrefill(wts), MuseGlimmerGgufTests.Forward(wts, MuseGlimmerGgufTests.Prompt, new Ref()));
        _out.WriteLine($"max|cuda - reference| = {d:E3}");
        Assert.True(d < Tol, $"max diff {d:E3}");
    }

    [SkippableFact]
    public void Decode_WithKvCache_MatchesReference()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var wts = MuseGlimmerGgufTests.BuildWeights(new Cfg());
        var prompt = MuseGlimmerGgufTests.Prompt;
        var (model, gguf, _) = CudaModelLoader.LoadFromGguf(WriteGguf(wts));
        using (gguf) using (model)
        {
            using var cache = model.CreateKvCache(prompt.Length + 8);
            using (model.Forward(prompt[..8], Enumerable.Range(0, 8).ToArray(), 0, cache)) { }
            float[] last = [];
            for (int t = 8; t < prompt.Length; t++)
            {
                using ITensor lg = model.Forward(prompt.AsSpan(t, 1), [t], 0, cache);
                last = LastRow(lg);
            }
            double d = MuseGlimmerGgufTests.MaxAbsDiff(last, MuseGlimmerGgufTests.Forward(wts, prompt, new Ref()));
            _out.WriteLine($"max|cuda decode - reference| = {d:E3}");
            Assert.True(d < Tol, $"max diff {d:E3}");
        }
    }

    [SkippableFact]
    public void Prefill_MatchesReference_WhenSublayersAreTiny()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var wts = MuseGlimmerGgufTests.BuildWeights(new Cfg { SublayerScale = 1e-4f });
        double d = MuseGlimmerGgufTests.MaxAbsDiff(RunPrefill(wts), MuseGlimmerGgufTests.Forward(wts, MuseGlimmerGgufTests.Prompt, new Ref()));
        _out.WriteLine($"max|cuda - reference| (tiny sublayers) = {d:E3}");
        Assert.True(d < Tol, $"max diff {d:E3}");
    }

    [SkippableFact] public void Mutant_GateOff_LeavesTheBand() => AssertMutantFails(() => CudaTransformerModel.MuseGateOffMutant = true, new Cfg());
    [SkippableFact] public void Mutant_NopeAsRope_LeavesTheBand() => AssertMutantFails(() => CudaTransformerModel.MuseNopeAsRopeMutant = true, new Cfg());
    [SkippableFact] public void Mutant_LogitOrder_LeavesTheBand() => AssertMutantFails(() => CudaTransformerModel.MuseLogitOrderMutant = true, new Cfg());
    [SkippableFact] public void Mutant_EmbedNormOff_LeavesTheBand() => AssertMutantFails(() => CudaTransformerModel.MuseEmbedNormOffMutant = true, new Cfg());
    [SkippableFact] public void Mutant_PostNormEps_LeavesTheBand() => AssertMutantFails(() => CudaTransformerModel.MusePostNormEpsMutant = true, new Cfg { SublayerScale = 1e-4f });

    private void AssertMutantFails(Action arm, Cfg cfg)
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var wts = MuseGlimmerGgufTests.BuildWeights(cfg);
        var reference = MuseGlimmerGgufTests.Forward(wts, MuseGlimmerGgufTests.Prompt, new Ref());
        Assert.True(MuseGlimmerGgufTests.MaxAbsDiff(RunPrefill(wts), reference) < Tol, "control: the unmutated forward must match first");
        try
        {
            arm();
            double d = MuseGlimmerGgufTests.MaxAbsDiff(RunPrefill(wts), reference);
            _out.WriteLine($"mutated max|cuda - reference| = {d:E3}");
            Assert.True(d > Separation, $"mutant is not observable: {d:E3}");
        }
        finally { ResetMutants(); }
    }
}
