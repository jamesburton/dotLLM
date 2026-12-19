using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models;
using Xunit;
using Xunit.Abstractions;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;
using W = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.W;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Runtime LoRA on every site of <c>muse-glimmer</c> on the hybrid CPU/CUDA host (#2428, epic #2404), including the gated-attention gate on both halves. The
/// split is 2 GPU + 2 CPU layers of the synthetic fixture. The oracle is the merged-weights model on the same split; per site the base model, a dropped adapter
/// and a wrong-layer adapter must all be far from it, and an adapter on the GPU layers only and on the CPU layers only must each match its own merged model
/// (so a half that silently ignores the adapter cannot hide behind the other half).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaMuseGlimmerHybridLoraTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-muse-hybrid-lora-{Guid.NewGuid():N}");
    public CudaMuseGlimmerHybridLoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    private const double Tol = 1.2e-1;        // F16 GPU half, same band as CudaMuseGlimmerLoraTests
    private const double Separation = 2.0;
    private const int GpuLayers = 2;
    private static readonly int[] AllLayers = [0, 1, 2, 3], GpuHalf = [0, 1], CpuHalf = [2, 3];
    private static readonly int[] Prompt = MuseGlimmerGgufTests.Prompt;

    private static bool CudaPresent() { try { return CudaDevice.IsAvailable(); } catch { return false; } }

    private static unsafe float[] LastRow(ITensor logits)
    {
        int rows = logits.Shape[0], vocab = logits.Shape[1]; var row = new float[vocab];
        new ReadOnlySpan<float>((float*)logits.DataPointer + (long)(rows - 1) * vocab, vocab).CopyTo(row); return row;
    }

    private static double Dist(float[] a, float[] b) { double m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m; }

    private float[] Run(W wts, ILoraAdapter? adapter = null, bool decode = false)
    {
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(wts));
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var (model, kvFactory) = CudaModelLoader.CreateForGpuLayers(gguf, config, GpuLayers, 0, ThreadingConfig.Auto, null, null, null, null);
        Assert.IsType<HybridTransformerModel>(model);
        using ((IDisposable)model)
        {
            if (adapter is not null) LoraAdmission.EnsureSupported(model, adapter);
            using var cache = kvFactory!(Prompt.Length + 8);
            int first = decode ? 8 : Prompt.Length;
            float[] last;
            using (ITensor lg = adapter is null
                ? model.Forward(Prompt.AsSpan(0, first), Enumerable.Range(0, first).ToArray(), 0, cache)
                : model.Forward(Prompt.AsSpan(0, first), Enumerable.Range(0, first).ToArray(), 0, cache, adapter))
                last = LastRow(lg);
            for (int t = first; t < Prompt.Length; t++)
            {
                using ITensor lg = adapter is null ? model.Forward(Prompt.AsSpan(t, 1), [t], 0, cache) : model.Forward(Prompt.AsSpan(t, 1), [t], 0, cache, adapter);
                last = LastRow(lg);
            }
            return last;
        }
    }

    public static IEnumerable<object[]> Sites() => MuseGlimmerLoraKit.AllSites.Select(s => new object[] { s });

    [SkippableTheory, MemberData(nameof(Sites))]
    public void Site_MatchesMergedWeights_AndDropAndWrongLayerMutantsFail(string site)
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.MakeFactors(c, [site], AllLayers, seed: 1000 + site.Length * 7 + site[0]);
        foreach (bool decode in new[] { false, true })
        {
            var merged = Run(MuseGlimmerLoraKit.Merge(wts, f), decode: decode);
            double match, drop, wrongLayer;
            using (var ad = MuseGlimmerLoraKit.BuildAdapter(f, c)) match = Dist(Run(wts, ad, decode), merged);
            drop = Dist(Run(wts, decode: decode), merged);
            using (var wrong = MuseGlimmerLoraKit.BuildAdapter(MuseGlimmerLoraKit.ShiftLayers(f, c.Layers, 1), c)) wrongLayer = Dist(Run(wts, wrong, decode), merged);
            _out.WriteLine($"{site} decode={decode}: |lora - merged| = {match:E3}  drop = {drop:E3}  wrong-layer = {wrongLayer:E3}");
            Assert.True(match < Tol, $"{site} decode={decode}: runtime LoRA differs from the merged-weights model ({match:E3})");
            Assert.True(drop > Separation, $"{site} decode={decode}: the fixture cannot see this site, a dropped adapter survives ({drop:E3})");
            Assert.True(wrongLayer > Separation, $"{site} decode={decode}: a wrong-layer adapter still matches ({wrongLayer:E3})");
        }
    }

    public static IEnumerable<object[]> SitesByHalf() => MuseGlimmerLoraKit.AllSites.SelectMany(s => new[] { new object[] { s, "gpu" }, new object[] { s, "cpu" } });

    [SkippableTheory, MemberData(nameof(SitesByHalf))]
    public void Site_OneHalfOnly_MatchesItsMergedModel_AndIsNotTheBaseModel(string site, string half)
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.MakeFactors(c, [site], half == "gpu" ? GpuHalf : CpuHalf, seed: 2000 + site.Length * 11 + site[0]);
        var merged = Run(MuseGlimmerLoraKit.Merge(wts, f));
        double match, drop;
        using (var ad = MuseGlimmerLoraKit.BuildAdapter(f, c)) match = Dist(Run(wts, ad), merged);
        drop = Dist(Run(wts), merged);
        _out.WriteLine($"{site} {half} half only: |lora - merged| = {match:E3}  drop = {drop:E3}");
        Assert.True(match < Tol, $"{site} on the {half} half: {match:E3}");
        Assert.True(drop > Separation, $"{site} on the {half} half: the base model is as close as the adapter ({drop:E3})");
    }

    [SkippableFact]
    public void ScaleZero_IsBitIdenticalToNoAdapter()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.MakeFactors(c, MuseGlimmerLoraKit.AllSites, AllLayers, seed: 9);
        using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c, alpha: 0f);
        Assert.Equal(Run(wts), Run(wts, ad));
    }
}
