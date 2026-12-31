using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Embedding + LM-head LoRA on the Vulkan qwen4exp host (#2333; Radeon 8060S), on the random-weight checkpoint of its LoRA suites (F32 tables, UNTIED head, vocabulary 100, hidden 64, 8 layers).
/// Oracle: the SAME checkpoint with <c>W + scale * delta</c> written into <c>token_embd.weight</c> / <c>output.weight</c> (<c>editTensor</c>), loaded as its own Vulkan model. The embedding delta joins the
/// F32 hidden before the stream broadcast (so before the gated-residual streams and the PLE branch read it); the head delta is on the raw logits of every producer (last row, all-rows chunks).
/// Embedding rank 5 / scale 2.0, head rank 3 / scale 0.5, layer sites rank 6 (all different); factors F16-exact (the host's default factor format is F16).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpModelSiteLoraTests : IDisposable
{
    private readonly ITestOutputHelper _out;
    private readonly List<IDisposable> _d = [];
    public VulkanQwen4ExpModelSiteLoraTests(ITestOutputHelper output) => _out = output;
    public void Dispose() { for (int i = _d.Count - 1; i >= 0; i--) _d[i].Dispose(); }

    private static readonly Q4eGeometry Geo = Qwen4ExpRandomGguf.Tiny with { Layers = 8 };
    private static Site Half16(Site s) => s with { B = s.B.Select(v => (float)(Half)v).ToArray(), A = s.A.Select(v => (float)(Half)v).ToArray() };
    private static readonly Site Emb = Half16(MakeEmbedding(Geo.Vocab, Geo.Hidden, rank: 5, scale: 2.0f, seed: 81, amp: 1.5f)), Head = Half16(MakeHead(Geo.Vocab, Geo.Hidden, rank: 3, scale: 0.5f, seed: 82, amp: 1.5f));
    public static IEnumerable<object[]> Mutants() => ModelSiteLoraVkHarness.MutantCases();

    private Q4eRig Rig(string spv, Func<string, float[], float[]>? edit = null)
    {
        var rig = new Q4eRig(Qwen4ExpRandomGguf.Build(Geo, Q4eQuant.F32, editTensor: edit), spv);
        _d.Add(rig);
        Assert.True(rig.Vk.TrySetAllRowLogitsLimit(24));
        return rig;
    }

    private static Func<string, float[], float[]> Merge(Site? emb, Site? head, Func<string, float[], float[]>? layer = null) => (name, data) =>
    {
        if (layer is not null) data = layer(name, data);
        if (name == "token_embd.weight" && emb is not null) return ModelSiteLoraVkHarness.Merge(data, emb, Geo.Vocab, Geo.Hidden);
        if (name == "output.weight" && head is not null) return ModelSiteLoraVkHarness.Merge(data, head, Geo.Vocab, Geo.Hidden);
        return data;
    };

    private static int[] Ids(int n) => Enumerable.Range(0, n).Select(i => new Random(7000 + i).Next(6, Geo.Vocab)).ToArray();

    /// <summary>Prefill (all rows) then two single-token decodes, flattened.</summary>
    private static unsafe float[] Run(Q4eRig r, ILoraAdapter? ad, bool decode = true)
    {
        var ids = Ids(24);
        var all = new List<float>();
        r.Vk.ResetSequenceState();
        using (var t = r.Vk.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, (IKvCache?)null, ad))
            all.AddRange(new ReadOnlySpan<float>((void*)t.DataPointer, (int)(t.Shape[0] * t.Shape[1])));
        if (decode)
            for (int i = 0; i < 2; i++)
                using (var t = r.Vk.Forward([20 + i], [ids.Length + i], -1, (IKvCache?)null, ad))
                    all.AddRange(new ReadOnlySpan<float>((void*)t.DataPointer, (int)(t.Shape[0] * t.Shape[1])));
        return all.ToArray();
    }

    private void Oracle(string what, Site? emb, Site? head, Func<string, float[], float[]>? layerMerge = null, IEnumerable<Q4eLoraKit.Site>? layerSites = null)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var kit = new Q4eLoraKit(); _d.Add(kit);
        var sites = new[] { emb, head }.Where(s => s is not null).Select(s => s!).ToArray();
        using var ad = ToAdapter("sites", 2, 4f, sites);
        var baseRig = Rig(spv);
        // A host adapter that also has layer sites: build one adapter holding both.
        ILoraAdapter adapter = ad;
        if (layerSites is not null)
        {
            var layerAd = kit.Adapter("layers", layerSites);
            adapter = Combine(layerAd, ad);
        }
        float[] baseline = Run(baseRig, null), runtime = Run(baseRig, adapter);
        var merged = Rig(spv, Merge(emb, head, layerMerge));
        float[] oracle = Run(merged, null);
        float effect = Worst(oracle, baseline), err = Worst(oracle, runtime);
        _out.WriteLine($"{what}: runtime vs merged {err:E3} (adapter effect {effect:E3}, peak {oracle.Max(MathF.Abs):E2})");
        Assert.True(effect > 1e-2f, $"{what}: fixture too weak, effect {effect:E2}");
        Assert.True(err <= 0.02f * effect, $"{what}: runtime vs merged {err:E3} (effect {effect:E3})");
        var (e, h) = baseRig.Vk.ModelSiteApplied;
        if (emb is not null) Assert.True(e > 0, "the embedding hook never ran");
        if (head is not null) Assert.True(h > 0, "the head hook never ran");
    }

    private ILoraAdapter Combine(LoraAdapter layers, LoraAdapter sites)
    {
        var all = new LoraAdapter("combined", layers.Rank, layers.Alpha, layers.TargetModules.Concat(sites.TargetModules).Distinct().ToList());
        foreach (var (l, p, _, w) in layers.EnumerateWeights()!) all.AddLayerWeights(l, p, w);
        foreach (var (l, p, _, w) in sites.EnumerateWeights()!) all.AddLayerWeights(l, p, w);
        return all;
    }

    [SkippableFact] public void EmbeddingAndHead_MatchMergedWeights_PrefillAndDecode() => Oracle("qwen4exp embedding+head", Emb, Head);
    [SkippableFact] public void EmbeddingOnly_MatchesMergedWeights() => Oracle("qwen4exp embedding only", Emb, null);
    [SkippableFact] public void HeadOnly_MatchesMergedWeights() => Oracle("qwen4exp head only", null, Head);

    [SkippableFact]
    public void ModelSitesBesideLayerSites_ApplyTogether()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var probe = Rig(spv);
        var layerSites = Q4eLoraKit.Sites(probe.Config, seed: 9, [1, 5]);
        Oracle("qwen4exp model sites beside layer + expert sites", Emb, Head, Q4eLoraKit.Merge(layerSites), layerSites);
    }

    [SkippableFact]
    public void ScaleZero_PerSite_IsBitIdentical()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var rig = Rig(spv);
        using var both0 = ToAdapter("z", 2, 4f, Emb with { Scale = 0f }, Head with { Scale = 0f });
        using var embZero = ToAdapter("ez", 2, 4f, Emb with { Scale = 0f }, Head);
        using var headOnly = ToAdapter("h", 2, 4f, Head);
        float[] b1 = Run(rig, null), b2 = Run(rig, null), z = Run(rig, both0), a = Run(rig, embZero), h1 = Run(rig, headOnly), h2 = Run(rig, headOnly);
        float floor = Math.Max(Worst(b1, b2), Worst(h1, h2));
        _out.WriteLine($"scale-zero: floor {floor:E3}, allZero vs base {Worst(b1, z):E3}, embZero+head vs head {Worst(a, h1):E3}");
        Assert.True(Worst(b1, z) <= floor);
        Assert.True(Worst(a, h1) <= floor);
        Assert.True(Worst(b1, h1) > 1e-3f, "the non-zero site must move the logits");
    }

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_BreaksTheMergedWeightsOracle(string mutantName)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var mutant = Enum.Parse<ModelSiteLoraMutant>(mutantName);
        using var ad = ToAdapter("sites", 2, 4f, Emb, Head);
        var rig = Rig(spv);
        var merged = Rig(spv, Merge(Emb, Head));
        float[] oracle = Run(merged, null), good = Run(rig, ad);
        rig.Vk.ModelSiteMutant = mutant;
        float[] bad = Run(rig, ad);
        rig.Vk.ModelSiteMutant = ModelSiteLoraMutant.None;
        float okErr = Worst(oracle, good), badErr = Worst(oracle, bad);
        _out.WriteLine($"{mutant}: real {okErr:E3}, mutant {badErr:E3}");
        Assert.True(badErr > 100f * Math.Max(okErr, 1e-6f) && badErr > 1e-3f, $"{mutant}: the oracle did not notice it (real {okErr:E3}, mutant {badErr:E3})");
    }

    // ── DoRA at the two model sites (#2333 phase 2) ─────────────────────────────────────────────────────────────────

    private static readonly Site EmbD = Emb.WithMagnitude(Geo.Vocab, Geo.Hidden, 101), HeadD = Head.WithMagnitude(Geo.Vocab, Geo.Hidden, 102);

    [SkippableFact]
    public void Dora_AllCombinations_MatchTheMergedDoraModel_PrefillAndDecode()
    {
        Oracle("qwen4exp DoRA embedding+head", EmbD, HeadD);
        Oracle("qwen4exp DoRA embedding only", EmbD, null);
        Oracle("qwen4exp DoRA head only", null, HeadD);
        Oracle("qwen4exp DoRA embedding + plain head", EmbD, Head);
        Oracle("qwen4exp plain embedding + DoRA head", Emb, HeadD);
        Oracle("qwen4exp DoRA at scale 0 (still rescales)", EmbD with { Scale = 0f }, HeadD with { Scale = 0f });
    }

    public static IEnumerable<object[]> DoraMutantCases() => ModelSiteLoraVkHarness.DoraMutantCases();

    [SkippableTheory]
    [MemberData(nameof(DoraMutantCases))]
    public void DoraMutant_BreaksTheMergedDoraOracle(string mutantName, string site)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var mutant = Enum.Parse<ModelSiteLoraMutant>(mutantName);
        Site? e = site == "embedding" ? EmbD : null, h = site == "head" ? HeadD : null;
        using var ad = ToAdapter("sites", 2, 4f, new[] { e, h }.Where(x => x is not null).Select(x => x!).ToArray());
        var rig = Rig(spv);
        var merged = Rig(spv, Merge(e, h));
        float[] oracle = Run(merged, null), good = Run(rig, ad);
        rig.Vk.ModelSiteMutant = mutant;
        float[] bad = Run(rig, ad);
        rig.Vk.ModelSiteMutant = ModelSiteLoraMutant.None;
        float okErr = Worst(oracle, good), badErr = Worst(oracle, bad);
        _out.WriteLine($"DoRA {site} {mutant}: real {okErr:E3}, mutant {badErr:E3}");
        Assert.True(badErr > 100f * Math.Max(okErr, 1e-6f) && badErr > 1e-3f, $"{mutant} at {site}: real {okErr:E3}, mutant {badErr:E3}");
    }

    /// <summary>
    /// The intermittent qwen4exp wrong result (#2333): the helper used to reset its descriptor caches while recording when a bound buffer differed from the previous call (prefill chunk head buffers
    /// vs the decode head's), freeing sets that already-recorded dispatches still used. Real behaviour: it never resets mid-recording, and the oracle holds on every repetition of the exact
    /// sequence that failed 5 of 12 runs before the fix. The mutant restores the old resets: the counter proves the workload reaches the hazard (deterministically), and the oracle is gated alongside.
    /// </summary>
    [SkippableFact]
    public void NoDescriptorCacheIsResetWhileRecording_AndTheOracleHoldsOnEveryRepetition()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        using var ad = ToAdapter("sites", 2, 4f, EmbD, Head);
        var merged = Rig(spv, Merge(EmbD, Head));
        float[] oracle = Run(merged, null);
        for (int rep = 0; rep < 6; rep++)
        {
            var rig = Rig(spv);
            float err = Worst(oracle, Run(rig, ad));
            Assert.Equal(0, rig.Vk.ModelSiteMidRecordingResets);
            Assert.True(err <= 0.02f * Worst(oracle, Run(rig, null)) + 1e-3f, $"repetition {rep}: runtime vs merged {err:E3}");
        }
        var bad = Rig(spv);
        bad.Vk.ModelSiteMutant = ModelSiteLoraMutant.ResetCachesMidRecording;
        _ = Run(bad, ad);
        _out.WriteLine($"mutant ResetCachesMidRecording: {bad.Vk.ModelSiteMidRecordingResets} mid-recording resets");
        Assert.True(bad.Vk.ModelSiteMidRecordingResets > 0, "the workload never reaches the hazard: the guard cannot tell the fixed helper from the old one");
    }

    [SkippableFact]
    public unsafe void Dora_OnALayerSite_IsStillRefusedByName()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        var rig = Rig(spv);
        using var ad = ToAdapter("mixed", 2, 4f, EmbD, HeadD);
        nint b = LoraAdapter.AllocAligned(Geo.Hidden * 2), a = LoraAdapter.AllocAligned(Geo.Hidden * 2), mag = LoraAdapter.AllocAligned(Geo.Hidden);
        new Span<float>((void*)mag, Geo.Hidden).Fill(1f);
        ad.AddLayerWeights(1, "q_proj", new LoraLayerWeights(a, b, Geo.Hidden, Geo.Hidden, SiteRank: 2, SiteScale: 1f, MagnitudeHandle: mag));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Run(rig, ad, decode: false));
        Assert.Contains("DoRA", ex.Message, StringComparison.Ordinal);
    }
}
