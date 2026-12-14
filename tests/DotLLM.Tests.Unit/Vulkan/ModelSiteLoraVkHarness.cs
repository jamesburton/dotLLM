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
        var m = build(Add(table, emb?.MergedTable(vocab, hidden)), Add(headW, head?.MergedTable(vocab, hidden)));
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

    /// <summary>A DoRA magnitude on a model site is refused by site name, never run as plain LoRA.</summary>
    internal static unsafe void AssertDoraRefused(Build build, int vocab, int hidden, Site emb, Site head, string site)
    {
        var rng = new Random(5);
        var h = build(Rnd(rng, vocab * hidden, 0.05f), Rnd(rng, vocab * hidden, 0.05f));
        using (h.Owner)
        {
            var s = site == LoraAdapter.EmbedTokensSite ? emb : head;
            using var ad = new LoraAdapter("dora", 2, 4f, [site]);
            nint b = LoraAdapter.AllocAligned(s.B.Length), a = LoraAdapter.AllocAligned(s.A.Length), mag = LoraAdapter.AllocAligned(s.Out);
            s.B.CopyTo(new Span<float>((void*)b, s.B.Length)); s.A.CopyTo(new Span<float>((void*)a, s.A.Length)); new Span<float>((void*)mag, s.Out).Fill(1f);
            ad.AddLayerWeights(LoraAdapter.ModelLayerIndex, site, new LoraLayerWeights(a, b, s.In, s.Out, SiteRank: s.Rank, SiteScale: s.Scale, MagnitudeHandle: mag));
            var ex = Assert.Throws<LoraNotSupportedException>(() => h.Run(ad));
            Assert.Contains(site, ex.Message, StringComparison.Ordinal);
            Assert.Contains("DoRA", ex.Message, StringComparison.Ordinal);
        }
    }
}
