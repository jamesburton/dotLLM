using DotLLM.Core.Lora;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// The merged-weights oracle shared by the per-host Vulkan model-site LoRA tests (#2333): a host supplies how to build its model from a token table and a head table (so the oracle
/// can rebuild them as <c>W + scale * delta</c>), how to run it and how to set the mutant seam; the harness runs the base, the adapter and the merged arms and asserts.
/// </summary>
internal static class ModelSiteLoraVkHarness
{
    /// <summary>A built host under test.</summary>
    /// <param name="Run">Forward with an adapter (null = none); returns every logit row flattened.</param>
    /// <param name="SetMutant">Sets the host's model-site mutant seam.</param>
    /// <param name="Owner">Disposed with the arm.</param>
    internal sealed record HostRun(Func<ILoraAdapter?, float[]> Run, Action<ModelSiteLoraMutant> SetMutant, IDisposable Owner);

    /// <summary>Builds the host from a [vocab, hidden] token table and a [vocab, hidden] head weight.</summary>
    internal delegate HostRun Build(float[] table, float[] head);

    internal static float[] Add(float[] a, float[]? d) { if (d is null) return a; var r = (float[])a.Clone(); for (int i = 0; i < r.Length; i++) r[i] += d[i]; return r; }

    /// <summary>The table the merged-weights arm is built from: <c>W + scale * delta</c> for a plain site, the merged DoRA table <c>g (.) (W + scale * delta)</c> for a DoRA site, the base for none (#2333).</summary>
    internal static float[] Merge(float[] table, Site? site, int vocab, int hidden)
        => site is null ? table : site.Mag is not null ? site.DoraMergedTable(table, vocab, hidden) : Add(table, site.MergedTable(vocab, hidden));

    internal static (float[] Runtime, float[] Merged, float[] Baseline) Arms(Build build, int vocab, int hidden, Site? emb, Site? head, ModelSiteLoraMutant mutant = ModelSiteLoraMutant.None,
        float tableAmp = 0.05f, int seed = 5, Build? tied = null)
    {
        var rng = new Random(seed);
        float[] table = Rnd(rng, vocab * hidden, tableAmp), headW = tied is null ? Rnd(rng, vocab * hidden, tableAmp) : (float[])table.Clone();
        var sites = new[] { emb, head }.Where(s => s is not null).Select(s => s!).ToArray();
        using var adapter = ToAdapter("sites", 2, 4f, sites);
        float[] runtime, baseline, merged;
        // A tied host is the runtime arm; its merged twin is the UNTIED model whose head is the base table (so the embedding delta cannot reach the head, and vice versa).
        var h = (tied ?? build)(table, headW);
        using (h.Owner)
        {
            baseline = h.Run(null);
            h.SetMutant(mutant);
            runtime = h.Run(adapter);
        }
        var m = build(Merge(table, emb, vocab, hidden), Merge(headW, head, vocab, hidden));
        using (m.Owner) merged = m.Run(null);
        return (runtime, merged, baseline);
    }

    internal static void AssertOracle(Build build, int vocab, int hidden, Site? emb, Site? head, string what, float tolAbs = 5e-5f, float tolRel = 1e-4f, float minEffect = 1e-2f, float tableAmp = 0.05f, Build? tied = null)
    {
        var (runtime, merged, baseline) = Arms(build, vocab, hidden, emb, head, tableAmp: tableAmp, tied: tied);
        float effect = Worst(merged, baseline), err = Worst(merged, runtime);
        Console.WriteLine($"{what}: runtime vs merged {err:E3} (effect {effect:E3}, peak {merged.Max(MathF.Abs):E2})");
        Assert.True(effect > minEffect, $"fixture too weak ({what}): effect {effect:E2}");
        Assert.True(err <= tolAbs + tolRel * merged.Max(MathF.Abs), $"{what}: runtime vs merged {err:E3} (effect {effect:E3})");
    }

    internal static string[] MutantNames => new[]
    {
        ModelSiteLoraMutant.DropEmbedding, ModelSiteLoraMutant.DropHead, ModelSiteLoraMutant.EmbeddingTokenPlusOne, ModelSiteLoraMutant.EmbeddingWrongStride,
        ModelSiteLoraMutant.EmbeddingDoubled, ModelSiteLoraMutant.HeadDoubled,
    }.Select(m => m.ToString()).ToArray();

    internal static IEnumerable<object[]> MutantCases() => MutantNames.Select(n => new object[] { n });

    /// <summary>A mutant must move the oracle error from the measured floor to at least 100x it (and to a visible size).</summary>
    internal static void AssertMutantDies(Build build, int vocab, int hidden, Site emb, Site head, string mutantName, float minBad = 1e-3f, float tableAmp = 0.05f, Build? tied = null)
    {
        var mutant = Enum.Parse<ModelSiteLoraMutant>(mutantName);
        var good = Arms(build, vocab, hidden, emb, head, tableAmp: tableAmp, tied: tied);
        var bad = Arms(build, vocab, hidden, emb, head, mutant, tableAmp: tableAmp, tied: tied);
        float okErr = Worst(good.Merged, good.Runtime), badErr = Worst(good.Merged, bad.Runtime);
        Console.WriteLine($"{mutant}: real {okErr:E3}, mutant {badErr:E3}");
        Assert.True(badErr > 100f * Math.Max(okErr, 1e-6f) && badErr > minBad, $"{mutant}: the oracle did not notice it (real {okErr:E3}, mutant {badErr:E3})");
    }

    /// <summary>A site's own scale 0 records nothing: bit-identical to an adapter without it; every site at 0 is the base run.</summary>
    internal static void AssertScaleZeroBitIdentical(Build build, int vocab, int hidden, Site emb, Site head, float tableAmp = 0.05f)
    {
        var rng = new Random(5);
        float[] table = Rnd(rng, vocab * hidden, tableAmp), headW = Rnd(rng, vocab * hidden, tableAmp);
        using var both0 = ToAdapter("z", 2, 4f, emb with { Scale = 0f }, head with { Scale = 0f });
        using var embZero = ToAdapter("ez", 2, 4f, emb with { Scale = 0f }, head);
        using var headOnly = ToAdapter("h", 2, 4f, head);
        var h = build(table, headW);
        using (h.Owner)
        {
            float[] baseline = h.Run(null), baseline2 = h.Run(null), allZero = h.Run(both0), a = h.Run(embZero), b = h.Run(headOnly), b2 = h.Run(headOnly);
            // The floor is the host's own run-to-run difference (0 on a deterministic host: then the arms must be bit-identical; a host with atomics may only promise that floor).
            float floor = Math.Max(Worst(baseline, baseline2), Worst(b, b2));
            Console.WriteLine($"scale-zero: run-to-run floor {floor:E3}, allZero vs base {Worst(baseline, allZero):E3}, embZero+head vs head {Worst(a, b):E3}");
            Assert.True(Worst(baseline, allZero) <= floor, $"every site at scale 0 differs from the base run by {Worst(baseline, allZero):E3} (floor {floor:E3})");
            Assert.True(Worst(a, b) <= floor, $"a zero-scale embedding site changed the head-only result by {Worst(a, b):E3} (floor {floor:E3})");
            Assert.True(Worst(baseline, b) > 1e-3f, "fixture: the non-zero site must move the logits");
        }
    }

    /// <summary>DoRA at the model sites (#2333 phase 2): this site with a deterministic magnitude vector.</summary>
    internal static Site Dora(Site s, int vocab, int hidden, int seed) => s.WithMagnitude(vocab, hidden, seed);

    /// <summary>The DoRA mutants: a dropped g (plain LoRA) and a g one feature off.</summary>
    internal static string[] DoraMutantNames => new[] { ModelSiteLoraMutant.DoraDropG, ModelSiteLoraMutant.DoraShiftedG }.Select(m => m.ToString()).ToArray();

    internal static IEnumerable<object[]> DoraMutantCases() => DoraMutantNames.SelectMany(n => new[] { "embedding", "head" }.Select(w => new object[] { n, w }));

    /// <summary>A DoRA mutant at one site must move the merged-DoRA oracle error from the measured floor to at least 100x it and to a visible size.</summary>
    internal static void AssertDoraMutantDies(Build build, int vocab, int hidden, Site emb, Site head, string mutantName, string which, float minBad = 1e-3f, float tableAmp = 0.05f, Build? tied = null)
    {
        var mutant = Enum.Parse<ModelSiteLoraMutant>(mutantName);
        var e = which == "embedding" ? Dora(emb, vocab, hidden, 101) : null;
        var h = which == "head" ? Dora(head, vocab, hidden, 102) : null;
        var good = Arms(build, vocab, hidden, e, h, tableAmp: tableAmp, tied: tied);
        var bad = Arms(build, vocab, hidden, e, h, mutant, tableAmp: tableAmp, tied: tied);
        float okErr = Worst(good.Merged, good.Runtime), badErr = Worst(good.Merged, bad.Runtime);
        Console.WriteLine($"DoRA {which} {mutant}: real {okErr:E3}, mutant {badErr:E3}");
        Assert.True(badErr > 100f * Math.Max(okErr, 1e-6f) && badErr > minBad, $"{mutant} at {which}: the oracle did not notice it (real {okErr:E3}, mutant {badErr:E3})");
    }

    /// <summary>DoRA at both sites matches the merged-DoRA model, and at scale 0 it still rescales (not the base path); each site's own magnitude.</summary>
    internal static void AssertDoraOracle(Build build, int vocab, int hidden, Site emb, Site head, string what, float tolAbs = 5e-5f, float tolRel = 1e-4f, float tableAmp = 0.05f, Build? tied = null)
    {
        var e = Dora(emb, vocab, hidden, 101); var h = Dora(head, vocab, hidden, 102);
        AssertOracle(build, vocab, hidden, e, h, what + " DoRA embedding+head", tolAbs, tolRel, tableAmp: tableAmp, tied: tied);
        AssertOracle(build, vocab, hidden, e, null, what + " DoRA embedding only", tolAbs, tolRel, tableAmp: tableAmp, tied: tied);
        AssertOracle(build, vocab, hidden, null, h, what + " DoRA head only", tolAbs, tolRel, tableAmp: tableAmp, tied: tied);
        AssertOracle(build, vocab, hidden, e, head, what + " DoRA embedding + plain head", tolAbs, tolRel, tableAmp: tableAmp, tied: tied);
        AssertOracle(build, vocab, hidden, emb, h, what + " plain embedding + DoRA head", tolAbs, tolRel, tableAmp: tableAmp, tied: tied);
        // peft: DoRA at scale 0 still rescales (g W0); the effect over the base run is asserted by AssertOracle's minEffect.
        AssertOracle(build, vocab, hidden, e with { Scale = 0f }, h with { Scale = 0f }, what + " DoRA at scale 0", tolAbs, tolRel, tableAmp: tableAmp, tied: tied);
    }

    /// <summary>A magnitude on a LAYER site stays refused by name (#2375) even beside admitted model-site magnitudes.</summary>
    internal static unsafe void AssertDoraRefused(Build build, int vocab, int hidden, Site emb, Site head, string site)
    {
        var rng = new Random(5);
        var h = build(Rnd(rng, vocab * hidden, 0.05f), Rnd(rng, vocab * hidden, 0.05f));
        using (h.Owner)
        {
            using var ad = ToAdapter("dora", 2, 4f, Dora(emb, vocab, hidden, 101), Dora(head, vocab, hidden, 102));
            var q = Rnd(rng, 2 * hidden, 0.05f); var qa = Rnd(rng, hidden * 2, 0.05f);
            nint b = LoraAdapter.AllocAligned(q.Length), a = LoraAdapter.AllocAligned(qa.Length), mag = LoraAdapter.AllocAligned(hidden);
            q.CopyTo(new Span<float>((void*)b, q.Length)); qa.CopyTo(new Span<float>((void*)a, qa.Length)); new Span<float>((void*)mag, hidden).Fill(1f);
            ad.AddLayerWeights(0, "q_proj", new LoraLayerWeights(a, b, hidden, hidden, SiteRank: 2, SiteScale: 1f, MagnitudeHandle: mag));
            var ex = Assert.Throws<LoraNotSupportedException>(() => h.Run(ad));
            Assert.Contains("DoRA", ex.Message, StringComparison.Ordinal);
        }
    }
}
