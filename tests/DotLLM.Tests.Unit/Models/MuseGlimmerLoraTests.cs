using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;
using W = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.W;

namespace DotLLM.Tests.Unit.Models;

/// <summary>
/// Runtime LoRA on every site of <c>muse-glimmer</c> on the CPU host, including the gated-attention gate <c>attn_gate</c> (#2418, epic #2404). The oracle is the merged-weights
/// model (<see cref="MuseGlimmerLoraKit.Merge"/>): the adapter applied at runtime must reproduce it. Each site has the controls that make that comparison able to fail:
/// the base model is far from the merged one (the site is observable), the adapter is dropped (must not match), and the same factors are placed on the wrong layer (must not match).
/// </summary>
public sealed partial class MuseGlimmerLoraTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-muse-lora-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;
    public MuseGlimmerLoraTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    private const double Tol = 1e-4;          // F32 runtime delta vs F32 merged weights: measured 3e-6 .. 1.2e-5 (rounding of W+dW vs W.x + dW.x), the mutants sit at 5.6 .. 9.5
    private const double Separation = 1.0;    // a dropped / misplaced adapter must be at least this far from the merged model (measured 5.6 .. 9.5, 1e5x the match)
    private static readonly int[] Prompt = MuseGlimmerGgufTests.Prompt;
    private static readonly int[] AllLayers = [0, 1, 2, 3];

    private static unsafe float[] LastRow(ITensor logits)
    {
        int rows = logits.Shape[0], vocab = logits.Shape[1]; var row = new float[vocab];
        new ReadOnlySpan<float>((float*)logits.DataPointer + (long)(rows - 1) * vocab, vocab).CopyTo(row); return row;
    }

    private static double Dist(float[] a, float[] b) { double m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m; }

    private float[] Run(W wts, ILoraAdapter? adapter = null)
    {
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, MuseGlimmerGgufTests.Serialize(wts));
        var (model, gguf, _) = ModelLoader.LoadFromGguf(path, ThreadingConfig.SingleThreaded);
        using (gguf) using (model)
        {
            if (adapter is not null) LoraAdmission.EnsureSupported(model, adapter);
            using ITensor logits = adapter is null
                ? model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1)
                : model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, adapter);
            return LastRow(logits);
        }
    }

    public static IEnumerable<object[]> Sites() => MuseGlimmerLoraKit.AllSites.Select(s => new object[] { s });

    [Theory, MemberData(nameof(Sites))]
    public void Site_MatchesMergedWeights_AndDropAndWrongLayerMutantsFail(string site)
    {
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.MakeFactors(c, [site], AllLayers, seed: 1000 + site.Length * 7 + site[0]);
        var merged = Run(MuseGlimmerLoraKit.Merge(wts, f));
        double match, drop, wrongLayer;
        using (var ad = MuseGlimmerLoraKit.BuildAdapter(f, c)) match = Dist(Run(wts, ad), merged);
        drop = Dist(Run(wts), merged);   // the site is observable: dropping the adapter (the base model) is far from the merged model
        using (var wrong = MuseGlimmerLoraKit.BuildAdapter(MuseGlimmerLoraKit.ShiftLayers(f, c.Layers, 1), c)) wrongLayer = Dist(Run(wts, wrong), merged);   // wrong-layer mutant: the same factors one layer over
        _out.WriteLine($"{site}: |lora - merged| = {match:E3}  drop = {drop:E3}  wrong-layer = {wrongLayer:E3}");
        Assert.True(match < Tol, $"{site}: runtime LoRA differs from the merged-weights model");
        Assert.True(drop > Separation, $"{site}: the fixture cannot see this site (drop-adapter mutant survives)");
        Assert.True(wrongLayer > Separation, $"{site}: a wrong-layer adapter still matches (wrong-layer mutant survives)");
    }

    [Fact]
    public void AllSites_MatchMergedWeights()
    {
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.MakeFactors(c, MuseGlimmerLoraKit.AllSites, AllLayers, seed: 77, amplitude: 0.25f);
        var merged = Run(MuseGlimmerLoraKit.Merge(wts, f));
        using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c);
        Assert.True(Dist(Run(wts, ad), merged) < Tol);
        Assert.True(Dist(Run(wts), merged) > Separation);
    }

    /// <summary>An adapter that only has the gate: if the CPU host dropped the site, its output would equal the base's.</summary>
    [Fact]
    public void AttnGateOnlyAdapter_ChangesTheOutput()
    {
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.MakeFactors(c, ["attn_gate"], AllLayers, seed: 5);
        using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c);
        Assert.True(Dist(Run(wts, ad), Run(wts)) > Separation);
    }

    [Fact]
    public void ScaleZero_IsBitIdenticalToNoAdapter()
    {
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.MakeFactors(c, MuseGlimmerLoraKit.AllSites, AllLayers, seed: 9);
        using var ad = MuseGlimmerLoraKit.BuildAdapter(f, c, alpha: 0f);
        Assert.Equal(Run(wts), Run(wts, ad));
    }

    [Fact]
    public unsafe void WrongShapeGateSite_IsRefusedAtAdmission()
    {
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        // an FFN-shaped factor pair under the attn_gate name (hidden -> ffn instead of hidden -> heads * head_dim)
        var ad = new LoraAdapter("wrong-shape", MuseGlimmerLoraKit.Rank, MuseGlimmerLoraKit.Alpha, ["attn_gate"]);
        unsafe { ad.AddLayerWeights(0, "attn_gate", new LoraLayerWeights(LoraAdapter.AllocAligned(c.Ffn * MuseGlimmerLoraKit.Rank), LoraAdapter.AllocAligned(MuseGlimmerLoraKit.Rank * c.Hidden), c.Hidden, c.Ffn)); }
        using var _ = ad;
        Assert.Throws<LoraNotSupportedException>(() => Run(wts, ad));
    }

    /// <summary>q/k rows: the synthetic base is a llama.cpp GGUF (permuted order), so a Hugging Face-order adapter must be refused and a permuted one accepted (#2200 classification).</summary>
    [Fact]
    public void QkRowOrder_IsEnforcedAgainstTheGgufBase()
    {
        var c = new Cfg(); var wts = MuseGlimmerGgufTests.BuildWeights(c);
        var f = MuseGlimmerLoraKit.MakeFactors(c, ["q_proj", "k_proj"], [0], seed: 4);
        using var hf = MuseGlimmerLoraKit.BuildAdapter(f, c, order: LoraQkRowOrder.HuggingFace);
        Assert.Throws<LoraNotSupportedException>(() => Run(wts, hf));
        using var ok = MuseGlimmerLoraKit.BuildAdapter(f, c, order: LoraQkRowOrder.LlamaCppPermuted);
        Run(wts, ok);   // admitted and applied
    }

    /// <summary>The llama.cpp LoRA GGUF names the gate <c>attn_gate</c>; for this architecture that is the attention gate, not the Gated-DeltaNet <c>in_proj_z</c> the generic map assigns it.</summary>
    [Fact]
    public void GgufAdapterSiteMap_ReadsAttnGateAsTheAttentionGate()
    {
        Assert.Equal("attn_gate", GgufLoraAdapterLoader.MapSite("attn_gate", "muse-glimmer"));
        Assert.Equal("in_proj_z", GgufLoraAdapterLoader.MapSite("attn_gate", "qwen35"));   // control: the generic reading is unchanged for other families
    }
}
