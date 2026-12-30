using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Layer-site DoRA on the CPU Inkling 2 reference (#2516). The oracle is the adapter MERGED into the F32 weights of an identical synthetic model (<see cref="Inkling2DoraFixtureExtensions.MergeDora"/>:
/// per row <c>g (K W0 + s dW) / K</c> with g formed in double from the fixture's own tensors, no production DoRA code involved), so a DoRA site's runtime <c>g (.) (K W0 x + s B A x)</c> must equal the merged
/// model's output. Magnitudes are <c>norm * U(0.7, 1.3)</c> (g is far from 1), rank 5 and alpha 7 (s = 1.4), so a dropped magnitude, a delta-only g, a wrong s and a missing expert scale K each give a
/// different model. Every group is also run as PLAIN LoRA (same factors, no magnitude): it must differ from the DoRA run by far more than the parity bound, so the comparison can fail.
/// </summary>
public sealed class Inkling2DoraLayerSiteTests : IDisposable
{
    private const int Rank = 5;
    private const float Alpha = 7f;
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];

    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];

    public Inkling2DoraLayerSiteTests(ITestOutputHelper output) => _output = output;

    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); }

    private static Inkling2Options ExactOptions => new(LoopController: QuantizationType.F32, ConvState: Inkling2ConvStateStorage.F32);

    private (Inkling2TransformerModel Model, Inkling2LoraFixture Fx) Load(Inkling2LoraFixture? fx = null)
    {
        fx ??= new Inkling2LoraFixture();
        _owned.Add(fx);
        var file = GgufFile.Open(fx.WriteGguf(q8: false));
        _owned.Add(file);
        var model = Inkling2TransformerModel.LoadFromGguf(file, GgufModelConfigExtractor.Extract(file.Metadata), ThreadingConfig.SingleThreaded, ExactOptions);
        _owned.Add(model);
        return (model, fx);
    }

    private static unsafe float[] Run(Inkling2TransformerModel m, int[] ids, ILoraAdapter? adapter)
    {
        using var st = m.CreateState();
        using var r = m.ForwardWithState(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, st, lastTokenLogitsOnly: false, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, ids.Length * r.Shape[1]).ToArray();
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { Assert.True(float.IsFinite(a[i]) && float.IsFinite(b[i])); m = Math.Max(m, Math.Abs(a[i] - b[i])); }
        return m;
    }

    private const float Tol = 1e-3f;   // the merged oracle holds the same F16 g; what remains is accumulation order (the plain-LoRA suite uses 2e-3)

    private static bool IsExpertGroup(string proj, string kind) => proj.StartsWith("mlp.experts.", StringComparison.Ordinal) && proj.EndsWith(kind, StringComparison.Ordinal);

    public static IEnumerable<object[]> Groups()
    {
        foreach (string p in new[] { "q_proj", "k_proj", "v_proj", "o_proj", "gate_attn", "attn_sink_proj", "rel_proj", "k_conv_proj", "v_conv_proj", "mlp.gate",
                                      "experts:gate_proj", "experts:up_proj", "experts:down_proj", "controllers:attn", "controllers:k", "controllers:v", "controllers:mlp" })
            yield return [p];
    }

    internal static IEnumerable<(int, string)> SitesOfGroup(string g) => Inkling2LoraFixture.AllSites().Where(s =>
        g.StartsWith("experts:", StringComparison.Ordinal) ? IsExpertGroup(s.Proj, g["experts:".Length..])
        : g.StartsWith("controllers:", StringComparison.Ordinal) ? s.Proj.StartsWith("controllers." + g["controllers:".Length..] + ".", StringComparison.Ordinal)
        : s.Proj == g);

    [Theory]
    [MemberData(nameof(Groups))]
    public void SiteGroup_MatchesTheMergedDoraOracle_AndDiffersFromPlainLora(string group)
    {
        var (model, fx) = Load();
        using var adapter = fx.BuildDoraAdapter("dora", SitesOfGroup(group), Rank, Alpha, out _);
        using var plain = Inkling2LoraFixture.BuildAdapter("plain", SitesOfGroup(group), Rank, Alpha);
        float[] baseLogits = Run(model, Prompt, null);
        float[] adapted = Run(model, Prompt, adapter);
        float[] plainLogits = Run(model, Prompt, plain);

        var ofx = new Inkling2LoraFixture();
        ofx.MergeDora(adapter);
        var (merged, _) = Load(ofx);
        float[] oracle = Run(merged, Prompt, null);

        float effect = MaxDiff(adapted, baseLogits), err = MaxDiff(adapted, oracle), notPlain = MaxDiff(adapted, plainLogits);
        _output.WriteLine($"{group}: DoRA effect {effect:G4}, runtime-vs-merged {err:G3}, DoRA-vs-plain-LoRA {notPlain:G4}, epilogues {model.DoraEpilogues}");
        Assert.True(model.DoraEpilogues > 0, "no DoRA epilogue ran: the g path was never exercised");
        Assert.True(effect > 10 * Tol, $"{group}: the adapter must move the logits (effect {effect})");
        Assert.True(notPlain > 10 * Tol, $"{group}: DoRA must differ from plain LoRA (by {notPlain}); otherwise the oracle cannot see the magnitude");
        Assert.True(err < Tol, $"{group}: runtime DoRA differs from the merged-weights oracle by {err}");
    }

    /// <summary>The mutants of the application (#2516): the magnitude not applied (g dropped) must leave the oracle by far more than the bound, per group.</summary>
    [Theory]
    [MemberData(nameof(Groups))]
    public void MagnitudeNotApplied_IsCaught(string group)
    {
        var (model, fx) = Load();
        using var adapter = fx.BuildDoraAdapter("dora", SitesOfGroup(group), Rank, Alpha, out _);
        var ofx = new Inkling2LoraFixture();
        ofx.MergeDora(adapter);
        var (merged, _) = Load(ofx);
        float[] oracle = Run(merged, Prompt, null);
        model.DoraApplication = Inkling2TransformerModel.DoraApplyMutant.DropEpilogue;
        float err = MaxDiff(Run(model, Prompt, adapter), oracle);
        _output.WriteLine($"{group}: g dropped -> {err:G4} from the oracle (bound {Tol})");
        Assert.True(err > 10 * Tol, $"{group}: dropping g left the run within {err} of the merged oracle: the oracle cannot detect a missing magnitude");
    }

    [Fact]
    public void AllSitesTogether_MatchTheMergedOracle()
    {
        var (model, fx) = Load();
        using var adapter = fx.BuildDoraAdapter("dora-all", Inkling2LoraFixture.AllSites(), Rank, Alpha, out _, amplitude: 0.05f, lo: 0.85, hi: 1.15);
        var ofx = new Inkling2LoraFixture();
        ofx.MergeDora(adapter);
        var (merged, _) = Load(ofx);
        float[] baseLogits = Run(model, Prompt, null), adapted = Run(model, Prompt, adapter), oracle = Run(merged, Prompt, null);
        float effect = MaxDiff(adapted, baseLogits), err = MaxDiff(adapted, oracle);
        _output.WriteLine($"all sites: effect {effect:G4}, runtime-vs-merged {err:G3}");
        Assert.True(effect > 10 * Tol);
        Assert.True(err < 3 * Tol, $"all-sites DoRA differs from the merged oracle by {err}");
    }

    /// <summary>A DoRA adapter that mixes plain and DoRA sites: the plain ones run as plain LoRA, the DoRA ones with g (both in the merged oracle).</summary>
    [Fact]
    public void MixedPlainAndDoraSites_MatchTheMergedOracle()
    {
        var (model, fx) = Load();
        using var adapter = fx.BuildDoraAdapter("dora-mixed", Inkling2LoraFixture.AllSites(), Rank, Alpha, out var gs, amplitude: 0.05f, lo: 0.85, hi: 1.15, plainEvery: 2);
        Assert.True(gs.Count > 0 && gs.Count < Inkling2LoraFixture.AllSites().Count());
        var ofx = new Inkling2LoraFixture();
        ofx.MergeDora(adapter);
        var (merged, _) = Load(ofx);
        float err = MaxDiff(Run(model, Prompt, adapter), Run(merged, Prompt, null));
        _output.WriteLine($"mixed: runtime-vs-merged {err:G3}");
        Assert.True(err < 3 * Tol, $"mixed plain+DoRA differs from the merged oracle by {err}");
    }

    /// <summary>Scale 0 (alpha 0): the delta vanishes but g = m / ||K W0|| still scales every DoRA site: <c>y = g (.) K W0 x</c>.</summary>
    [Theory]
    [InlineData("q_proj")]
    [InlineData("experts:down_proj")]
    [InlineData("experts:gate_proj")]
    public void ScaleZero_StillAppliesG(string group)
    {
        var (model, fx) = Load();
        using var adapter = fx.BuildDoraAdapter("dora-zero", SitesOfGroup(group), Rank, 0f, out _);
        var ofx = new Inkling2LoraFixture();
        ofx.MergeDora(adapter);
        var (merged, _) = Load(ofx);
        float[] baseLogits = Run(model, Prompt, null), adapted = Run(model, Prompt, adapter), oracle = Run(merged, Prompt, null);
        float effect = MaxDiff(adapted, baseLogits), err = MaxDiff(adapted, oracle);
        _output.WriteLine($"{group} scale 0: effect {effect:G4}, runtime-vs-merged {err:G3}");
        Assert.True(effect > 10 * Tol, "scale-0 DoRA must still move the logits through g");
        Assert.True(err < Tol, $"scale-0 DoRA differs from the merged oracle by {err}");
    }

    /// <summary>A DoRA adapter on a chunked prefill + token-by-token decode of the looped core stays on the merged oracle (g is keyed by the physical layer, every pass).</summary>
    [Fact]
    public void ChunkedPrefillAndDecode_MatchTheMergedOracle()
    {
        var (model, fx) = Load();
        using var adapter = fx.BuildDoraAdapter("dora-chunk", Inkling2LoraFixture.AllSites(), Rank, Alpha, out _, amplitude: 0.05f, lo: 0.85, hi: 1.15);
        var ofx = new Inkling2LoraFixture();
        ofx.MergeDora(adapter);
        var (merged, _) = Load(ofx);
        float[] Chunked(Inkling2TransformerModel m, ILoraAdapter? a)
        {
            using var st = m.CreateState();
            var all = new List<float>(); int at = 0;
            foreach (int n in new[] { 5, 4, 1, 1, 1 })
            {
                using var r = m.ForwardWithState(Prompt.AsSpan(at, n), Enumerable.Range(at, n).ToArray(), -1, st, false, a);
                unsafe { all.AddRange(new ReadOnlySpan<float>((void*)r.DataPointer, n * r.Shape[1]).ToArray()); }
                at += n;
            }
            return all.ToArray();
        }
        float err = MaxDiff(Chunked(model, adapter), Chunked(merged, null));
        _output.WriteLine($"chunked: runtime-vs-merged {err:G3}");
        Assert.True(err < 3 * Tol, $"chunked DoRA differs from the merged oracle by {err}");
    }
}
