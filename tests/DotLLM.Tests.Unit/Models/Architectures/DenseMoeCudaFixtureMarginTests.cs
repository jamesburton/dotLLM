using DotLLM.Core.Lora;
using DotLLM.Cpu;
using DotLLM.Tests.Unit.Cuda;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.DenseMoeLoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// CPU guard for the CUDA dense-MoE LoRA tests (#2143): in every scenario <c>CudaTransformerModelMoeLoraTests</c> runs, with no adapter, with the adapter and with the adapter merged into the weights,
/// the gap between the last selected and the first unselected router logit exceeds <see cref="CudaTransformerModelMoeLoraTests.MinRouterGap"/> (well above the 9e-4..1.3e-3 CPU-vs-CUDA base drift measured on the
/// RTX 3060), so the two hosts cannot resolve a top-k near-tie differently. A fixture change that reintroduces a near-tie fails HERE, on the CPU, not as a confusing CUDA tolerance miss.
/// </summary>
[Collection("MoeRoutingProbe")]   // the probe is process-global
public sealed class DenseMoeCudaFixtureMarginTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-densemoe-margin-{Guid.NewGuid():N}");

    public DenseMoeCudaFixtureMarginTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_scratch); }

    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    [Fact]
    public void EveryCudaScenario_HasNoRouterNearTie_WithOrWithoutTheAdapter()
    {
        float worst = float.PositiveInfinity; string worstName = "";
        foreach (var (name, make, decode) in CudaTransformerModelMoeLoraTests.Scenarios())
        {
            using var adapter = make();
            var b = DenseMoeMargin.Measure(CudaTransformerModelMoeLoraTests.Mk(), null, decode, _scratch);
            var h = DenseMoeMargin.Measure(CudaTransformerModelMoeLoraTests.Mk(), adapter, decode, _scratch);
            var mf = CudaTransformerModelMoeLoraTests.Mk(); mf.Merge(adapter);
            var m = DenseMoeMargin.Measure(mf, null, decode, _scratch);
            float min = MathF.Min(b.MinGap, MathF.Min(h.MinGap, m.MinGap));
            Assert.True(h.Count > 0, "the logits tap measured nothing");
            if (min < worst) { worst = min; worstName = name; }
            Assert.True(min >= CudaTransformerModelMoeLoraTests.MinRouterGap, $"scenario '{name}': smallest router top-k gap {min:E2} (base {b.MinGap:E2}, adapter {h.MinGap:E2}, merged {m.MinGap:E2}) < {CudaTransformerModelMoeLoraTests.MinRouterGap}");
        }
        _out.WriteLine($"smallest gap over all scenarios: {worst:E3} ('{worstName}'), margin {CudaTransformerModelMoeLoraTests.MinRouterGap}");
    }

    /// <summary>The router-adapter flip precondition the CUDA suite relies on (`RouterAdapter_ChangesTheSelectedExperts`) still holds at the chosen router scale: the adapter changes at least 3 selections.</summary>
    [Fact]
    public void TheRouterAdapter_StillFlipsSelections_AtTheChosenScale()
    {
        using var adapter = Fx.BuildAdapter("routers", Fx.RouterSites(), rank: 3, alpha: 6f, amplitude: 0.5f * CudaTransformerModelMoeLoraTests.RouterScale, narrowToF16: true);
        DenseMoeMargin.MeasureWithSelections(CudaTransformerModelMoeLoraTests.Mk(), null, false, _scratch, out var b);
        DenseMoeMargin.MeasureWithSelections(CudaTransformerModelMoeLoraTests.Mk(), adapter, false, _scratch, out var h);
        int flips = 0;
        for (int c = 0; c < b.Count; c++)
            for (int t = 0; t < b[c].Length; t += Fx.TopK)
                if (!b[c].AsSpan(t, Fx.TopK).ToArray().Order().SequenceEqual(h[c].AsSpan(t, Fx.TopK).ToArray().Order())) flips++;
        Assert.True(flips >= 3, $"only {flips} selections flipped");
    }

    /// <summary>The guard can fail: with a fixture whose router weights are nearly uniform the gaps collapse below the margin (so a passing run above is evidence, not a vacuous tap).</summary>
    [Fact]
    public void TheGuardDetectsANearTie()
    {
        var fx = Fx.Build(CudaTransformerModelMoeLoraTests.CudaSeed, routerScale: 0.01f);
        var r = DenseMoeMargin.Measure(fx, null, false, _scratch);
        Assert.True(r.MinGap < CudaTransformerModelMoeLoraTests.MinRouterGap, $"a 100x flattened router still has gap {r.MinGap:E2}: the margin measurement cannot see near-ties");
    }
}
