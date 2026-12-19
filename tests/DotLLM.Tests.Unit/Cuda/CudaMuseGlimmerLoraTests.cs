using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Interop;
using DotLLM.Tests.Unit.Models;
using Xunit;
using Xunit.Abstractions;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;
using W = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.W;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Runtime LoRA on every site of <c>muse-glimmer</c> on the CUDA host, including the gated-attention gate (#2418, epic #2404). The oracle is the merged-weights model
/// run on the same device (<see cref="MuseGlimmerLoraKit.Merge"/>); per site the base model, a dropped adapter and a wrong-layer adapter must all be far from it,
/// which is what lets the match mean something. Prefill and the one-token decode path are both covered.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaMuseGlimmerLoraTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-muse-lora-cuda-{Guid.NewGuid():N}");
    public CudaMuseGlimmerLoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    // Same-device F16 comparison (ZLUDA, Strix): measured match 2.5e-2 .. 6.4e-2, drop-adapter 5.7 .. 9.8, wrong-layer 6.1 .. 9.5 (tolerance ~2x the worst match, separation 3x below the closest mutant).
    private const double Tol = 1.2e-1;
    private const double Separation = 2.0;
    private static readonly int[] AllLayers = [0, 1, 2, 3];
    private static readonly int[] Prompt = MuseGlimmerGgufTests.Prompt;

    private static bool CudaPresent() { try { return CudaDevice.IsAvailable(); } catch { return false; } }

    private static unsafe float[] LastRow(ITensor logits)
    {
        int rows = logits.Shape[0], vocab = logits.Shape[1]; var row = new float[vocab];
        new ReadOnlySpan<float>((float*)logits.DataPointer + (long)(rows - 1) * vocab, vocab).CopyTo(row); return row;
    }

    private static double Dist(float[] a, float[] b) { double m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m; }

    /// <summary>Prefill of the whole prompt (<paramref name="decode"/> false), or an 8-token prefill plus one-token decode steps (true); the last row.</summary>
    private float[] Run(W wts, ILoraAdapter? adapter = null, bool decode = false)
    {
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(wts));
        var (model, gguf, _) = CudaModelLoader.LoadFromGguf(path);
        using (gguf) using (model)
        {
            if (adapter is not null) LoraAdmission.EnsureSupported(model, adapter);
            using var cache = model.CreateKvCache(Prompt.Length + 8);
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

    [SkippableFact]
    public void AllSites_MatchMergedWeights()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.MakeFactors(c, MuseGlimmerLoraKit.AllSites, AllLayers, seed: 77, amplitude: 0.25f);
        var merged = Run(MuseGlimmerLoraKit.Merge(wts, f));
        using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c);
        double match = Dist(Run(wts, ad), merged), drop = Dist(Run(wts), merged);
        _out.WriteLine($"all sites: |lora - merged| = {match:E3}  drop = {drop:E3}");
        Assert.True(match < Tol); Assert.True(drop > Separation);
    }

    /// <summary>The refusal this test replaces: an adapter with only the gate must be applied (output changes), not refused and not dropped.</summary>
    [SkippableFact]
    public void AttnGateOnlyAdapter_IsApplied_AndChangesTheOutput()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.MakeFactors(c, ["attn_gate"], AllLayers, seed: 5);
        using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c);
        double d = Dist(Run(wts, ad), Run(wts));
        _out.WriteLine($"attn_gate only: |lora - base| = {d:E3}");
        Assert.True(d > Separation);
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

    [SkippableFact]
    public unsafe void WrongShapeGateSite_IsRefusedAtAdmission()
    {
        Skip.IfNot(CudaPresent(), "No CUDA GPU available");
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        using var ad = new LoraAdapter("wrong-shape", MuseGlimmerLoraKit.Rank, MuseGlimmerLoraKit.Alpha, ["attn_gate"]);
        ad.AddLayerWeights(0, "attn_gate", new LoraLayerWeights(LoraAdapter.AllocAligned(c.Ffn * MuseGlimmerLoraKit.Rank), LoraAdapter.AllocAligned(MuseGlimmerLoraKit.Rank * c.Hidden), c.Hidden, c.Ffn));
        Assert.Throws<LoraNotSupportedException>(() => Run(wts, ad));
    }
}
