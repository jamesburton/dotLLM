using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;
using W = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.W;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Runtime LoRA on every site of <c>muse-glimmer</c> on the Vulkan host, including the gated-attention gate (#2418, epic #2404). The oracle is the merged-weights model run
/// on the same device (<see cref="MuseGlimmerLoraKit.Merge"/>); per site the base model, a dropped adapter and a wrong-layer adapter must all be far from it.
/// Prefill (cacheless) and cached one-token decode are both covered.
/// </summary>
[Trait("Category", "GPU")]
public sealed partial class MuseGlimmerVulkanLoraTests : IDisposable
{
    private const double Tol = 1e-2, Separation = 2.0;   // Strix Vulkan measured: match 0 .. 1.3e-3 (F32 factors), drop-adapter 5.65 .. 9.78, wrong-layer 6.1 .. 9.5
    private static readonly int[] AllLayers = [0, 1, 2, 3];
    private static readonly int[] Prompt = MuseGlimmerGgufTests.Prompt;
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), "dotllm-museglimmer-vk-lora-" + Guid.NewGuid().ToString("N"));

    public MuseGlimmerVulkanLoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { } }

    private static void RequireVulkan()
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_SKIP_VULKAN") == "1", "DOTLLM_SKIP_VULKAN=1");
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
    }

    private static string SpvDir()
    {
        string dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "spv"));
        if (!Directory.Exists(dir) || Directory.GetFiles(dir, "*.spv").Length == 0)
            dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"));
        return dir;
    }

    private static unsafe float[] Last(ITensor t)
    {
        int rows = t.Shape[0], v = t.Shape[1]; var r = new float[v];
        new ReadOnlySpan<float>((float*)t.DataPointer + (long)(rows - 1) * v, v).CopyTo(r); return r;
    }

    private static double Dist(float[] a, float[] b) { double m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m; }

    /// <summary>Cacheless prefill (<paramref name="decode"/> false) or an 8-token cached prefill plus one-token decode steps (true); the last row.</summary>
    private float[] Run(W wts, ILoraAdapter? adapter = null, bool decode = false)
    {
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(wts));
        var gguf = GgufFile.Open(path);
        ModelConfig config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var model = VulkanTransformerModel.LoadFromGguf(gguf, config, SpvDir());
        using (gguf) using (model)
        {
            if (adapter is not null) LoraAdmission.EnsureSupported(model, adapter);
            if (!decode)
            {
                using ITensor l = model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, adapter);
                return Last(l);
            }
            using var cache = model.CreateKvCache(Prompt.Length + 8);
            float[] last;
            using (ITensor l = model.Forward(Prompt.AsSpan(0, 8), Enumerable.Range(0, 8).ToArray(), -1, cache, adapter)) last = Last(l);
            for (int t = 8; t < Prompt.Length; t++)
            {
                using ITensor l = model.Forward(Prompt.AsSpan(t, 1), [t], -1, cache, adapter);
                last = Last(l);
            }
            return last;
        }
    }

    public static IEnumerable<object[]> Sites() => MuseGlimmerLoraKit.AllSites.Select(s => new object[] { s });

    [SkippableTheory, MemberData(nameof(Sites))]
    public void Site_MatchesMergedWeights_AndDropAndWrongLayerMutantsFail(string site)
    {
        RequireVulkan();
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
        RequireVulkan();
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.MakeFactors(c, MuseGlimmerLoraKit.AllSites, AllLayers, seed: 77, amplitude: 0.25f);
        var merged = Run(MuseGlimmerLoraKit.Merge(wts, f));
        using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c);
        double match = Dist(Run(wts, ad), merged), drop = Dist(Run(wts), merged);
        _out.WriteLine($"all sites: |lora - merged| = {match:E3}  drop = {drop:E3}");
        Assert.True(match < Tol); Assert.True(drop > Separation);
    }

    [SkippableFact]
    public void AttnGateOnlyAdapter_IsApplied_AndChangesTheOutput()
    {
        RequireVulkan();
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
        RequireVulkan();
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.MakeFactors(c, MuseGlimmerLoraKit.AllSites, AllLayers, seed: 9);
        using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c, alpha: 0f);
        Assert.Equal(Run(wts), Run(wts, ad));
    }

    [SkippableFact]
    public unsafe void WrongShapeGateSite_IsRefusedAtAdmission()
    {
        RequireVulkan();
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        using var ad = new LoraAdapter("wrong-shape", MuseGlimmerLoraKit.Rank, MuseGlimmerLoraKit.Alpha, ["attn_gate"]);
        ad.AddLayerWeights(0, "attn_gate", new LoraLayerWeights(LoraAdapter.AllocAligned(c.Ffn * MuseGlimmerLoraKit.Rank), LoraAdapter.AllocAligned(MuseGlimmerLoraKit.Rank * c.Hidden), c.Hidden, c.Ffn));
        Assert.Throws<LoraNotSupportedException>(() => Run(wts, ad));
    }
}
