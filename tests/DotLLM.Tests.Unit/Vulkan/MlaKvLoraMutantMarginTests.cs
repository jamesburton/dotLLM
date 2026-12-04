using DotLLM.Core.Lora;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2158, CPU only: proves the Vulkan mutant tests CAN fail. Each wrong hook the GPU tests inject (a dropped rope half of kv_a, a doubled delta, the other layer's
/// factors) is emulated on the CPU model with an equivalent adapter, and its logits must differ from the correct adapter's by far more than the Vulkan-vs-CPU bound
/// (<see cref="VulkanMlaKvLoraTests"/>: 1e-3 abs + 5e-4 rel), on the same fixture, token stream and decode steps. A fixture where the base row swamps or is swamped by
/// the delta (the kv_a layernorm then removes its magnitude) would fail here instead of silently letting a mutant through.
/// </summary>
public sealed class MlaKvLoraMutantMarginTests(ITestOutputHelper output)
{
    /// <summary>Required separation: several times the Vulkan bound (1e-3 + 5e-4 * |x|, about 4e-3 at output magnitude 5); the weakest emulated mutant moves it by 7e-2.</summary>
    private const float Margin = 3e-2f;

    private static (MlaKvLoraShape S, int Rank, float Alpha) Setup(string shape) => (MlaKvLoraCpuMergedTests.ShapeOf(shape), 5, 10f);

    private static float[] Run(MlaKvLoraShape s, string path, IReadOnlyList<MlaKvLoraFixture.Site> sites, int rank, float alpha)
    {
        using var adapter = MlaKvLoraFixture.Adapter(sites, rank, alpha);
        return MlaKvLoraFixture.CpuStream(path, s, [1, 3, 5], 3, adapter);
    }

    [Theory]
    [InlineData("expanded")]
    [InlineData("absorbed")]
    public void KvA_Mutants_AreFarOutsideTheVulkanBound(string shape)
    {
        var (s, rank, alpha) = Setup(shape);
        var sites = MlaKvLoraFixture.Sites(s, rank, kvA: true, kvB: false);
        string path = MlaKvLoraFixture.Write(s);
        try
        {
            float[] good = Run(s, path, sites, rank, alpha);
            float[] doubled = Run(s, path, sites, rank, alpha * 2);
            float[] noRope = Run(s, path, sites.Select(x => x with { A = ZeroRows(x.A, s.KvLora, x.Out, rank) }).ToList(), rank, alpha);
            float[] noLatent = Run(s, path, sites.Select(x => x with { A = ZeroRows(x.A, 0, s.KvLora, rank) }).ToList(), rank, alpha);
            float[] wrongLayer = Run(s, path, sites.Select(x => x with { Layer = x.Layer ^ 1 }).ToList(), rank, alpha);
            float[] skip = Run(s, path, [], rank, alpha);
            var d = new (string, float)[]
            {
                ("doubled kv_a", MlaKvLoraFixture.MaxAbsDiff(good, doubled)), ("kv_a rope half dropped", MlaKvLoraFixture.MaxAbsDiff(good, noRope)),
                ("kv_a latent half dropped", MlaKvLoraFixture.MaxAbsDiff(good, noLatent)), ("kv_a wrong layer", MlaKvLoraFixture.MaxAbsDiff(good, wrongLayer)),
                ("kv_a skipped", MlaKvLoraFixture.MaxAbsDiff(good, skip)),
            };
            foreach (var (n, v) in d) output.WriteLine($"{shape}: {n}: max logit shift {v:E3}");
            foreach (var (n, v) in d) Assert.True(v > Margin, $"{shape}: '{n}' moves the logits by only {v:E3} (needs > {Margin:E1}): the Vulkan mutant test could not fail");
        }
        finally { File.Delete(path); }
    }

    [Theory]
    [InlineData("expanded")]
    [InlineData("absorbed")]
    public void KvB_Mutants_AreFarOutsideTheVulkanBound(string shape)
    {
        var (s, rank, alpha) = Setup(shape);
        var sites = MlaKvLoraFixture.Sites(s, rank, kvA: false, kvB: true);
        string path = MlaKvLoraFixture.Write(s);
        try
        {
            float[] good = Run(s, path, sites, rank, alpha);
            float[] doubled = Run(s, path, sites, rank, alpha * 2);
            float[] wrongLayer = Run(s, path, sites.Select(x => x with { Layer = x.Layer ^ 1 }).ToList(), rank, alpha);
            // The Q-side / V-side halves of the absorbed chain: the nope rows (UK, q_abs) and the v rows (UV, attention output) of kv_b.
            float[] noNope = Run(s, path, sites.Select(x => x with { A = ZeroKvBRows(x.A, s, rank, nope: true) }).ToList(), rank, alpha);
            float[] noV = Run(s, path, sites.Select(x => x with { A = ZeroKvBRows(x.A, s, rank, nope: false) }).ToList(), rank, alpha);
            var d = new (string, float)[]
            {
                ("doubled kv_b", MlaKvLoraFixture.MaxAbsDiff(good, doubled)), ("kv_b wrong layer", MlaKvLoraFixture.MaxAbsDiff(good, wrongLayer)),
                ("kv_b nope rows (Q side) dropped", MlaKvLoraFixture.MaxAbsDiff(good, noNope)), ("kv_b v rows (V side) dropped", MlaKvLoraFixture.MaxAbsDiff(good, noV)),
            };
            foreach (var (n, v) in d) output.WriteLine($"{shape}: {n}: max logit shift {v:E3}");
            foreach (var (n, v) in d) Assert.True(v > Margin, $"{shape}: '{n}' moves the logits by only {v:E3} (needs > {Margin:E1}): the Vulkan mutant test could not fail");
        }
        finally { File.Delete(path); }
    }

    private static float[] ZeroRows(float[] a, int from, int to, int rank)
    {
        var c = (float[])a.Clone();
        Array.Clear(c, from * rank, (to - from) * rank);
        return c;
    }

    private static float[] ZeroKvBRows(float[] a, MlaKvLoraShape s, int rank, bool nope)
    {
        var c = (float[])a.Clone();
        for (int h = 0; h < s.Heads; h++)
        {
            int from = h * (s.Nope + s.VHead) + (nope ? 0 : s.Nope), count = nope ? s.Nope : s.VHead;
            Array.Clear(c, from * rank, count * rank);
        }
        return c;
    }
}

/// <summary>
/// #2221, CPU only: the BF16-arm mutants of <see cref="VulkanMlaKvLoraTests"/> can fail. With the BF16 emulation as the reference (the Vulkan BF16 arm is compared to it), each
/// equivalent wrong adapter (kv_b nope / v rows dropped, doubled, other layer's factors, kv_a skipped) must move the output far outside the pointwise bound
/// (1e-3 abs + 5e-4 rel + 0.1 x the predicted BF16 shift).
/// </summary>
public sealed class MlaKvLoraBf16MutantMarginTests(ITestOutputHelper output)
{
    private const float Margin = 3e-2f;

    [Theory]
    [InlineData(5, true, true)]
    [InlineData(5, false, true)]
    public void Bf16Arm_Mutants_AreFarOutsideTheBound(int rank, bool kvA, bool kvB)
    {
        var s = MlaKvLoraShape.Absorbed;
        float alpha = 10f;
        var sites = MlaKvLoraFixture.Sites(s, rank, kvA, kvB);
        int[] prefill = [1, 3, 5];
        float predicted = MlaKvLoraBf16TmpPredictionTests.Predict(rank, kvA, kvB, out _);
        float[] Run(IReadOnlyList<MlaKvLoraFixture.Site> x, float a) => MlaAbsorbedLoraEmulator.Stream(s, prefill, 2, x, rank, a, bf16Tmp: true);
        float[] good = Run(sites, alpha);
        float bound = 1e-3f + 5e-4f * good.Max(MathF.Abs) + 0.1f * predicted;
        IReadOnlyList<MlaKvLoraFixture.Site> ZeroKvB(bool nope) => sites.Select(x => x.Proj == "kv_b_proj" ? x with { A = MlaKvLoraFixture.ZeroKvBRows(x.A, s, rank, nope) } : x).ToList();
        var d = new List<(string, float)>
        {
            ("kv_b nope rows dropped", MlaKvLoraFixture.MaxAbsDiff(good, Run(ZeroKvB(true), alpha))),
            ("kv_b v rows dropped", MlaKvLoraFixture.MaxAbsDiff(good, Run(ZeroKvB(false), alpha))),
            ("wrong layer", MlaKvLoraFixture.MaxAbsDiff(good, Run(sites.Select(x => x with { Layer = x.Layer ^ 1 }).ToList(), alpha))),
        };
        // Doubling only kv_b (the Vulkan ScaleX2 mutant doubles the kv_b chains' second stage on a kv_b-only adapter, kv_a's delta on a kv_a one).
        d.Add(("doubled delta", MlaKvLoraFixture.MaxAbsDiff(good, Run(sites, alpha * 2))));
        if (kvA) d.Add(("kv_a skipped", MlaKvLoraFixture.MaxAbsDiff(good, Run(sites.Where(x => x.Proj != "kv_a_proj_with_mqa").ToList(), alpha))));
        output.WriteLine($"rank={rank} kvA={kvA} kvB={kvB}: predicted bf16 shift {predicted:E3}, pointwise bound {bound:E3}");
        foreach (var (n, v) in d) output.WriteLine($"  {n}: shift {v:E3}");
        foreach (var (n, v) in d) Assert.True(v > Margin && v > 5 * bound, $"'{n}' moves the BF16 reference by only {v:E3} (bound {bound:E3})");
    }
}
