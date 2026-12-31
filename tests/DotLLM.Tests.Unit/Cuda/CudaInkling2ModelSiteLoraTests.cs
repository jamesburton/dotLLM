using DotLLM.Core.Lora;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Cuda.Inkling2CudaRig;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Embedding and LM-head LoRA on the CUDA Inkling 2 host (#2165; the CPU reference is #2334, Vulkan #2333). The embedding delta joins the table row BEFORE the gain-ed token norm, the head delta joins the raw F32
/// logits BEFORE the final soft-cap. The oracle is the CPU reference model running the SAME adapter on the oracle weights, compared as the adapter's EFFECT (adapted - base) on each side so the quantization and
/// activation rounding common to both cancels (the method of <see cref="CudaInkling2LoraTests"/>, and its calibrated bound: 3x the base CUDA-vs-CPU floor + 5% of the effect). Each of the host-reachable
/// <see cref="CudaModelSiteLora.Mutant"/>s, including the skip-the-site ones (<c>DropEmbedding</c>, <c>DropHead</c>), must move the adapted logits by more than 4x that bound. <b>Written without a GPU: the RTX 3060 run is the
/// evidence</b> (filter <c>CudaInkling2ModelSiteLoraTests</c>).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaInkling2ModelSiteLoraTests
{
    private const float FloorMult = 3f, EffectFrac = 0.05f, Observable = 10f, MinEffect = 0.05f;
    private static float Bound(float floor, float effect) => FloorMult * floor + EffectFrac * effect;
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];

    private readonly ITestOutputHelper _out;
    public CudaInkling2ModelSiteLoraTests(ITestOutputHelper output) => _out = output;

    private static Site Emb(Inkling2CudaRig rig, float amp, float scale = 0.5f) => MakeEmbedding(rig.Vocab, rig.Config.HiddenSize, rank: 5, scale, seed: 601, amp);
    private static Site Head(Inkling2CudaRig rig, float amp, float scale = 0.5f) => MakeHead(rig.Vocab, rig.Config.HiddenSize, rank: 3, scale, seed: 602, amp);
    private static LoraAdapter AdapterOf(Inkling2CudaRig rig, string which, float amp, float scale = 0.5f) => ToAdapter("i2-sites", 5, 7f,
        which switch { "embedding" => [Emb(rig, amp, scale)], "head" => [Head(rig, amp, scale)], _ => [Emb(rig, amp, scale), Head(rig, amp, scale)] });

    private static float Floor(Inkling2CudaRig rig) => MaxAbs(Sub(rig.CudaRun(Prompt), CpuRun(rig.Cpu, Prompt)));

    private (float Effect, float Err, float Floor, float CudaDelta) Measure(Inkling2CudaRig rig, ILoraAdapter adapter, bool lastOnly = false)
    {
        // The CPU's expert selections are replayed on the device (as the layer-site suites do): an embedding-site adapter changes the residual stream, and a near-tied top-k then flips on one side only,
        // which is a different expert's output, not a model-site mismatch (#2516: the DoRA embedding cases differed from the CPU by 2.5 with the routes free, and match to the floor with them pinned).
        var (cb, rb) = CpuRunRouted(rig.Cpu, Prompt, null, lastOnly);
        var (ca, ra) = CpuRunRouted(rig.Cpu, Prompt, adapter, lastOnly);
        float[] ub = rig.CudaRunForced(Prompt, rb, null, lastOnly), ua = rig.CudaRunForced(Prompt, ra, adapter, lastOnly);
        float[] dCpu = Sub(ca, cb), dCuda = Sub(ua, ub);
        return (MaxAbs(dCpu), MaxAbs(Sub(dCuda, dCpu)), MaxAbs(Sub(ub, cb)), MaxAbs(dCuda));
    }

    [SkippableTheory]
    [InlineData("embedding")]
    [InlineData("head")]
    [InlineData("both")]
    public void ModelSites_MatchTheCpuDelta(string which)
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        int clean = 0;
        foreach (float amp in new[] { 0.4f, 0.8f, 1.6f })
        {
            using var ad = AdapterOf(rig, which, amp);
            var (effect, err, floor, cudaDelta) = Measure(rig, ad);
            bool ok = err <= Bound(floor, effect) && cudaDelta > 0.5f * effect;
            _out.WriteLine($"{which} amp {amp}: floor {floor:G3}, CPU effect {effect:G4}, CUDA effect {cudaDelta:G4}, mismatch {err:G3}, bound {Bound(floor, effect):G3} -> {(ok ? "clean" : "MISMATCH")}");
            Assert.True(effect > Observable * floor && effect > MinEffect, $"{which} amp {amp}: not observable: effect {effect} against {Observable}x the base floor {floor}");
            if (ok) clean++;
        }
        Assert.True(clean >= 2, $"{which}: only {clean} of 3 amplitudes within the floor-based bound");
        Assert.True(rig.Cuda.ModelSiteLoraForTest is { Launches: > 0 }, "no model-site delta kernel was launched");
    }

    /// <summary>The last-row-only path takes the head from one row at an offset into the final-normed rows.</summary>
    [SkippableFact]
    public void Head_LastRowOnly_MatchesTheCpuDelta()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        using var ad = AdapterOf(rig, "head", 0.8f);
        var (effect, err, floor, cudaDelta) = Measure(rig, ad, lastOnly: true);
        _out.WriteLine($"last-row head: floor {floor:G3}, CPU effect {effect:G4}, CUDA effect {cudaDelta:G4}, mismatch {err:G3}, bound {Bound(floor, effect):G3}");
        Assert.True(effect > Observable * floor && effect > MinEffect);
        Assert.True(err <= Bound(floor, effect) && cudaDelta > 0.5f * effect);
    }

    /// <summary>Chunked prefill (a chunk smaller than the prompt): the embedding rows and head rows of every chunk carry the delta.</summary>
    [SkippableFact]
    public void ModelSites_AcrossChunks_MatchTheCpuDelta()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        using var ad = AdapterOf(rig, "both", 0.8f);
        var (effect, err, floor, cudaDelta) = Measure(rig, ad);
        _out.WriteLine($"chunk 4: floor {floor:G3}, CPU effect {effect:G4}, CUDA effect {cudaDelta:G4}, mismatch {err:G3}, bound {Bound(floor, effect):G3}");
        Assert.True(effect > Observable * floor && effect > MinEffect);
        Assert.True(err <= Bound(floor, effect) && cudaDelta > 0.5f * effect);
    }

    /// <summary>A site at scale 0 launches nothing: the logits are bit-identical to the base run, and one live site does not drag the other in.</summary>
    [SkippableFact]
    public void ScaleZero_PerSite_IsBitIdentical()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        float[] b = rig.CudaRun(Prompt);
        using var zero = ToAdapter("z", 5, 7f, Emb(rig, 0.8f) with { Scale = 0f }, Head(rig, 0.8f) with { Scale = 0f });
        AssertBitIdentical(b, rig.CudaRun(Prompt, zero), "both model sites at scale 0");
        using var headOnly = ToAdapter("h", 5, 7f, Emb(rig, 0.8f) with { Scale = 0f }, Head(rig, 0.8f));
        float[] h = rig.CudaRun(Prompt, headOnly);
        Assert.True(MaxAbs(Sub(h, b)) > MinEffect, "the live head site must move the logits");
    }

    public static IEnumerable<object[]> Mutants() =>
    [
        [nameof(CudaModelSiteLora.Mutant.DropEmbedding), "embedding"], [nameof(CudaModelSiteLora.Mutant.EmbeddingWrongToken), "embedding"], [nameof(CudaModelSiteLora.Mutant.EmbeddingRowMajor), "embedding"],
        [nameof(CudaModelSiteLora.Mutant.EmbeddingWrongARank), "embedding"], [nameof(CudaModelSiteLora.Mutant.ScaleIgnored), "embedding"], [nameof(CudaModelSiteLora.Mutant.ApplyTwice), "embedding"],
        [nameof(CudaModelSiteLora.Mutant.DropHead), "head"], [nameof(CudaModelSiteLora.Mutant.HeadWrongARank), "head"], [nameof(CudaModelSiteLora.Mutant.ScaleIgnored), "head"], [nameof(CudaModelSiteLora.Mutant.ApplyTwice), "head"],
    ];

    /// <summary>Every deliberate mistake (the skip-the-site mutants among them) must move the adapted logits by more than 4x the parity bound, so the parity tests above can fail.</summary>
    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_MovesTheOutput_SoTheParityTestsCanFail(string mutantName, string which)
    {
        var mutant = Enum.Parse<CudaModelSiteLora.Mutant>(mutantName);
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        using var ad = AdapterOf(rig, which, 0.8f);
        float floor = Floor(rig);
        float[] good = rig.CudaRun(Prompt, ad);   // also creates the model-site applier
        float effect = MaxAbs(Sub(good, rig.CudaRun(Prompt)));
        var site = rig.Cuda.ModelSiteLoraForTest;
        Assert.NotNull(site);
        site!.Mutation = mutant;
        float[] bad;
        try { bad = rig.CudaRun(Prompt, ad); }
        finally { site.Mutation = CudaModelSiteLora.Mutant.None; }
        float moved = MaxAbs(Sub(bad, good)), bar = 4 * Bound(floor, effect);
        _out.WriteLine($"{mutant} on {which}: moves the logits by {moved:G4} (effect {effect:G4}, bar {bar:G3})");
        Assert.True(moved > bar, $"{mutant} on {which} survived: moved the output by {moved}, below 4x the parity bound {bar}");
    }

    private static Site EmbD(Inkling2CudaRig rig, float amp, float scale = 0.5f) => Emb(rig, amp, scale).WithMagnitude(rig.Vocab, rig.Config.HiddenSize, 603);
    private static Site HeadD(Inkling2CudaRig rig, float amp, float scale = 0.5f) => Head(rig, amp, scale).WithMagnitude(rig.Vocab, rig.Config.HiddenSize, 604);
    private static LoraAdapter DoraOf(Inkling2CudaRig rig, string which, float amp, float scale = 0.5f) => ToAdapter("i2-sites-dora", 5, 7f,
        which switch { "embedding" => [EmbD(rig, amp, scale)], "head" => [HeadD(rig, amp, scale)], _ => [EmbD(rig, amp, scale), HeadD(rig, amp, scale)] });


    /// <summary>DoRA at the model sites (#2516): g = m / ||W0 + s B A|| streamed from the GGUF table, applied after the delta (before the token norm / the soft-cap). Effect parity against the CPU, and it must differ from plain LoRA.</summary>
    [SkippableTheory]
    [InlineData("embedding")]
    [InlineData("head")]
    [InlineData("both")]
    public void Dora_AtModelSites_MatchesTheCpuDelta_AndDiffersFromPlainLora(string which)
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        using var ad = DoraOf(rig, which, 0.8f);
        using var plain = AdapterOf(rig, which, 0.8f);
        var (effect, err, floor, cudaDelta) = Measure(rig, ad);
        float notPlain = MaxAbs(Sub(rig.CudaRun(Prompt, ad), rig.CudaRun(Prompt, plain)));
        _out.WriteLine($"DoRA {which}: floor {floor:G3}, CPU effect {effect:G4}, CUDA effect {cudaDelta:G4}, mismatch {err:G3}, bound {Bound(floor, effect):G3}, vs plain {notPlain:G4}");
        Assert.True(effect > Observable * floor && effect > MinEffect, $"DoRA {which}: not observable (effect {effect}, floor {floor})");
        Assert.True(err <= Bound(floor, effect), $"DoRA {which}: CUDA effect differs from the CPU's by {err} (bound {Bound(floor, effect)})");
        Assert.True(notPlain > 3 * Bound(floor, effect), $"DoRA {which} must differ from plain LoRA (by {notPlain})");
    }

    /// <summary>A scale-0 DoRA site still rescales (m / ||W0||): g must apply on the device with no delta.</summary>
    [SkippableTheory]
    [InlineData("embedding")]
    [InlineData("head")]
    public void Dora_AtScaleZero_StillAppliesG(string which)
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        using var ad = DoraOf(rig, which, 0.8f, scale: 0f);
        var (effect, err, floor, _) = Measure(rig, ad);
        _out.WriteLine($"DoRA scale 0 {which}: floor {floor:G3}, CPU effect {effect:G4}, mismatch {err:G3}");
        Assert.True(effect > Observable * floor && effect > MinEffect, $"scale-0 DoRA {which} must move the logits through g alone (effect {effect})");
        Assert.True(err <= Bound(floor, effect), $"scale-0 DoRA {which} mismatch {err}");
    }

    /// <summary>The DoRA mutants (g dropped, read one feature late, read in reverse order) must each move the adapted logits past 4x the parity bound.</summary>
    [SkippableTheory]
    [InlineData(nameof(CudaModelSiteLora.Mutant.DropDoraScale), "embedding")]
    [InlineData(nameof(CudaModelSiteLora.Mutant.DoraShiftedG), "embedding")]
    [InlineData(nameof(CudaModelSiteLora.Mutant.DoraReversedG), "embedding")]
    [InlineData(nameof(CudaModelSiteLora.Mutant.DropDoraScale), "head")]
    [InlineData(nameof(CudaModelSiteLora.Mutant.DoraShiftedG), "head")]
    [InlineData(nameof(CudaModelSiteLora.Mutant.DoraReversedG), "head")]
    public void Dora_Mutant_MovesTheOutput(string mutantName, string which)
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        using var ad = DoraOf(rig, which, 0.8f);
        float floor = Floor(rig);
        float[] good = rig.CudaRun(Prompt, ad);
        float effect = MaxAbs(Sub(good, rig.CudaRun(Prompt)));
        var site = rig.Cuda.ModelSiteLoraForTest;
        Assert.NotNull(site);
        site!.Mutation = Enum.Parse<CudaModelSiteLora.Mutant>(mutantName);
        float[] bad;
        try { bad = rig.CudaRun(Prompt, ad); }
        finally { site.Mutation = CudaModelSiteLora.Mutant.None; }
        float moved = MaxAbs(Sub(bad, good)), bar = 4 * Bound(floor, effect);
        _out.WriteLine($"{mutantName} on {which}: moves the logits by {moved:G4} (effect {effect:G4}, bar {bar:G3})");
        Assert.True(moved > bar, $"{mutantName} on {which} survived: moved the output by {moved}, below {bar}");
    }
}
