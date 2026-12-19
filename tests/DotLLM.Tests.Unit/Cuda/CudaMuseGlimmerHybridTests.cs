using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models;
using Xunit;
using Xunit.Abstractions;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;
using Ref = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Ref;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Muse Glimmer on the hybrid CPU/CUDA host (#2424, epic #2404): layers 0..N-1 on the GPU, the tail on the CPU, every split of the
/// synthetic 4-layer fixture against the CPU tests' independent double-precision reference. Hybrid mutants break one semantic on one half;
/// each must leave the parity band, which shows the split really runs that op on that half. The fixture's last layer is global (NoPE), so
/// every split puts a NoPE layer on the CPU; the GPU-half NoPE mutant uses a fixture whose FIRST layer is global.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaMuseGlimmerHybridTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-muse-hybrid-{Guid.NewGuid():N}");
    private const double Tol = 1e-1;          // F16 GPU half against the double reference (CUDA parity band, see CudaMuseGlimmerParityTests)
    private const double Separation = 1.0;

    public CudaMuseGlimmerHybridTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }

    public void Dispose()
    {
        Reset();
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    private static void Reset()
    {
        HybridTransformerModel.MuseCpuGateOffMutant = false;
        HybridTransformerModel.MuseGpuGateOffMutant = false;
        HybridTransformerModel.MuseCpuNopeAsRopeMutant = false;
        HybridTransformerModel.MuseGpuNopeAsRopeMutant = false;
        HybridTransformerModel.MuseHeadOrderMutant = false;
        HybridTransformerModel.MuseCpuGlobalWindowMutant = false;
    }

    private static bool CudaPresent() { try { return CudaDevice.IsAvailable(); } catch { return false; } }

    private static unsafe float[] LastRow(ITensor logits)
    {
        int rows = logits.Shape[0], vocab = logits.Shape[1]; var row = new float[vocab];
        new ReadOnlySpan<float>((float*)logits.DataPointer + (long)(rows - 1) * vocab, vocab).CopyTo(row); return row;
    }

    private (IModel Model, Func<int, IKvCache> Kv, GgufFile Gguf) Load(MuseGlimmerGgufTests.W wts, int gpuLayers)
    {
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(wts));
        var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        Assert.True(GpuOffloadPlanner.SupportsPartialOffload(config.Architecture));
        var (m, kv) = CudaModelLoader.CreateForGpuLayers(gguf, config, gpuLayers, 0, ThreadingConfig.Auto, null, null, null, null);
        Assert.IsType<HybridTransformerModel>(m);
        return (m, kv!, gguf);
    }

    private float[] Prefill(MuseGlimmerGgufTests.W wts, int gpuLayers)
    {
        var prompt = MuseGlimmerGgufTests.Prompt;
        var (m, kv, gguf) = Load(wts, gpuLayers);
        using (gguf) using ((IDisposable)m)
        {
            using var cache = kv(prompt.Length + 8);
            using ITensor logits = m.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), 0, cache);
            return LastRow(logits);
        }
    }

    [SkippableTheory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Split_PrefillMatchesReference(int gpuLayers)
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var wts = MuseGlimmerGgufTests.BuildWeights(new Cfg());
        double d = MuseGlimmerGgufTests.MaxAbsDiff(Prefill(wts, gpuLayers), MuseGlimmerGgufTests.Forward(wts, MuseGlimmerGgufTests.Prompt, new Ref()));
        _out.WriteLine($"gpuLayers={gpuLayers}: max|hybrid - reference| = {d:E3}");
        Assert.True(d < Tol, $"{d:E3}");
    }

    [SkippableFact]
    public void Split_DecodeWithKvCacheMatchesReference()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var wts = MuseGlimmerGgufTests.BuildWeights(new Cfg());
        var prompt = MuseGlimmerGgufTests.Prompt;
        var (m, kv, gguf) = Load(wts, 2);
        using (gguf) using ((IDisposable)m)
        {
            using var cache = kv(prompt.Length + 8);
            using (m.Forward(prompt[..8], Enumerable.Range(0, 8).ToArray(), 0, cache)) { }
            float[] last = [];
            for (int t = 8; t < prompt.Length; t++)
            {
                using ITensor lg = m.Forward(prompt.AsSpan(t, 1), [t], 0, cache);
                last = LastRow(lg);
            }
            double d = MuseGlimmerGgufTests.MaxAbsDiff(last, MuseGlimmerGgufTests.Forward(wts, prompt, new Ref()));
            _out.WriteLine($"max|hybrid decode - reference| = {d:E3}");
            Assert.True(d < Tol, $"{d:E3}");
        }
    }

    [SkippableFact] public void Mutant_CpuGateOff_Dies() => AssertDies(() => HybridTransformerModel.MuseCpuGateOffMutant = true, new Cfg(), 2);
    [SkippableFact] public void Mutant_GpuGateOff_Dies() => AssertDies(() => HybridTransformerModel.MuseGpuGateOffMutant = true, new Cfg(), 2);
    [SkippableFact] public void Mutant_CpuNopeAsRope_Dies() => AssertDies(() => HybridTransformerModel.MuseCpuNopeAsRopeMutant = true, new Cfg(), 2);
    [SkippableFact] public void Mutant_GpuNopeAsRope_Dies() => AssertDies(() => HybridTransformerModel.MuseGpuNopeAsRopeMutant = true, new Cfg { Sliding = [false, true, true, true] }, 2);
    [SkippableFact] public void Mutant_HeadOrder_Dies() => AssertDies(() => HybridTransformerModel.MuseHeadOrderMutant = true, new Cfg(), 2);
    [SkippableFact] public void Mutant_CpuGlobalWindow_Dies() => AssertDies(() => HybridTransformerModel.MuseCpuGlobalWindowMutant = true, new Cfg(), 2);

    private void AssertDies(Action arm, Cfg cfg, int gpuLayers)
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var wts = MuseGlimmerGgufTests.BuildWeights(cfg);
        var reference = MuseGlimmerGgufTests.Forward(wts, MuseGlimmerGgufTests.Prompt, new Ref());
        Assert.True(MuseGlimmerGgufTests.MaxAbsDiff(Prefill(wts, gpuLayers), reference) < Tol, "control: the unmutated split must match first");
        try
        {
            arm();
            double d = MuseGlimmerGgufTests.MaxAbsDiff(Prefill(wts, gpuLayers), reference);
            _out.WriteLine($"mutated max|hybrid - reference| = {d:E3}");
            Assert.True(d > Separation, $"mutant is not observable: {d:E3}");
        }
        finally { Reset(); }
    }
}
