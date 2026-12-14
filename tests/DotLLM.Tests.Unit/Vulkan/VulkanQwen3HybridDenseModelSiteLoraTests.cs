using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;
using Fixture = DotLLM.Tests.Unit.Vulkan.VulkanHybridLegacyQuantForwardTests.LegacyQuantFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Embedding + LM-head LoRA on the Vulkan Qwen3.5 dense hybrid (#2333; Radeon 8060S). The synthetic 2-layer fixture of the adapter-switch tests with a 301-row vocabulary (odd, past one
/// 64-wide tile) and F32 token / head tables built here, so the merged-weights oracle can rebuild them as <c>W + scale * delta</c>. Factors are stored 16-bit by default on this host (F16,
/// BF16 or F32 by <c>DOTLLM_VK_LORA_FACTORS</c>): the test factors and the per-site scales (2.0, 0.5) are exactly representable, so the oracle error is accumulation order only.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanQwen3HybridDenseModelSiteLoraTests
{
    private const int Hidden = 256, Vocab = 301, MaxSeqLen = 16;
    private static readonly int[] Tok = [3, 1, 300, 299, 64, 63], Pos = [0, 1, 2, 3, 4, 5];

    private static float Half16(float v) => (float)(Half)v;
    private static float Bf16(float v) { uint u = BitConverter.SingleToUInt32Bits(v); u += 0x7FFFu + ((u >> 16) & 1u); return BitConverter.UInt32BitsToSingle(u & 0xFFFF0000u); }

    private static Site Round(Site s, Func<float, float> r) => s with { B = s.B.Select(r).ToArray(), A = s.A.Select(r).ToArray() };

    private static (Site Emb, Site Head) Sites(Func<float, float> round) =>
        (Round(MakeEmbedding(Vocab, Hidden, rank: 5, scale: 2.0f, seed: 21, amp: 0.4f), round), Round(MakeHead(Vocab, Hidden, rank: 3, scale: 0.5f, seed: 22, amp: 0.4f), round));

    private static nint AllocF32(float[] v) { nint p = LoraAdapter.AllocAligned(v.Length); v.CopyTo(new Span<float>((void*)p, v.Length)); return p; }

    private static VulkanQwen3HybridDenseTransformerModel Build(Fixture fx, VulkanDevice device, string spv, float[] table, float[] head)
        => VulkanQwen3HybridDenseTransformerModel.BuildFromPrebuiltWeights(device, fx.DenseConfig with { VocabSize = Vocab }, fx.DenseLayers, fx.OutputNormWeight, AllocF32(head), QuantizationType.F32,
            Vocab, Hidden, AllocF32(table), QuantizationType.F32, spv);

    private static float[] Run(VulkanQwen3HybridDenseTransformerModel m, ILoraAdapter? adapter)
    {
        using var kv = m.CreateKvCache(MaxSeqLen);
        m.ResetSequenceState();
        using ITensor t = m.Forward(Tok, Pos, -1, kv, adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, (int)t.Shape.ElementCount).ToArray();
    }

    private static float[] Add(float[] a, float[]? d) { if (d is null) return a; var r = (float[])a.Clone(); for (int i = 0; i < r.Length; i++) r[i] += d[i]; return r; }

    private sealed record Arms(float[] Runtime, float[] Merged, float[] Baseline);

    private static Arms RunRig(Site? emb, Site? head, VulkanLoraAdapter.FactorFormat fmt, Action<VulkanQwen3HybridDenseTransformerModel>? tweak = null)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        Skip.If(!VulkanQwen3MoeMoeUpload.Q4_0NativeEnabled, "DOTLLM_VK_Q4_0_NATIVE=0");
        using var fx = Fixture.Build(seed: 2333, QuantizationType.Q4_0);
        var rng = new Random(5);
        float[] table = Rnd(rng, Vocab * Hidden, 0.05f), headW = Rnd(rng, Vocab * Hidden, 0.05f);
        var sites = new[] { emb, head }.Where(s => s is not null).Select(s => s!).ToArray();
        using var adapter = ToAdapter("sites", 2, 4f, sites);
        using var device = VulkanDevice.Create();
        float[] runtime, baseline, merged;
        using (var m = Build(fx, device, spv, table, headW))
        {
            m.FactorFormatOverride = fmt;
            baseline = Run(m, null);
            tweak?.Invoke(m);
            runtime = Run(m, adapter);
        }
        using (var m = Build(fx, device, spv, ModelSiteLoraVkHarness.Merge(table, emb, Vocab, Hidden), ModelSiteLoraVkHarness.Merge(headW, head, Vocab, Hidden)))
            merged = Run(m, null);
        return new Arms(runtime, merged, baseline);
    }

    private static void AssertOracle(Site? emb, Site? head, VulkanLoraAdapter.FactorFormat fmt, string what)
    {
        var a = RunRig(emb, head, fmt);
        float effect = Worst(a.Merged, a.Baseline), err = Worst(a.Merged, a.Runtime);
        Console.WriteLine($"{what} [{fmt}]: runtime vs merged {err:E3} (effect {effect:E3}, peak {a.Merged.Max(MathF.Abs):E2})");
        Assert.True(effect > 1e-2f, $"fixture too weak ({what}): effect {effect:E2}");
        Assert.True(err <= 5e-5f + 1e-4f * a.Merged.Max(MathF.Abs), $"{what} [{fmt}]: runtime vs merged {err:E3} (effect {effect:E3})");
    }

    public static IEnumerable<object[]> Formats() => new[] { VulkanLoraAdapter.FactorFormat.F16, VulkanLoraAdapter.FactorFormat.BF16, VulkanLoraAdapter.FactorFormat.F32 }.Select(f => new object[] { f.ToString() });

    private static Func<float, float> RoundFor(VulkanLoraAdapter.FactorFormat f) => f switch { VulkanLoraAdapter.FactorFormat.BF16 => Bf16, _ => Half16 };

    [SkippableTheory]
    [MemberData(nameof(Formats))]
    public void EmbeddingAndHead_MatchMergedWeights(string fmtName)
    {
        var fmt = Enum.Parse<VulkanLoraAdapter.FactorFormat>(fmtName);
        var (e, h) = Sites(RoundFor(fmt));
        AssertOracle(e, h, fmt, "embedding+head");
    }

    [SkippableTheory]
    [MemberData(nameof(Formats))]
    public void EmbeddingOnly_MatchesMergedWeights(string fmtName)
    {
        var fmt = Enum.Parse<VulkanLoraAdapter.FactorFormat>(fmtName);
        AssertOracle(Sites(RoundFor(fmt)).Emb, null, fmt, "embedding only");
    }

    [SkippableTheory]
    [MemberData(nameof(Formats))]
    public void HeadOnly_MatchesMergedWeights(string fmtName)
    {
        var fmt = Enum.Parse<VulkanLoraAdapter.FactorFormat>(fmtName);
        AssertOracle(null, Sites(RoundFor(fmt)).Head, fmt, "head only");
    }

    /// <summary>A site's own scale 0 records nothing for it; every site at 0 is the base run; the non-zero site still applies.</summary>
    [SkippableFact]
    public void ScaleZero_PerSite_IsBitIdentical()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        Skip.If(!VulkanQwen3MoeMoeUpload.Q4_0NativeEnabled, "DOTLLM_VK_Q4_0_NATIVE=0");
        using var fx = Fixture.Build(seed: 2333, QuantizationType.Q4_0);
        var rng = new Random(5);
        float[] table = Rnd(rng, Vocab * Hidden, 0.05f), headW = Rnd(rng, Vocab * Hidden, 0.05f);
        var (e, h) = Sites(Half16);
        using var both0 = ToAdapter("z", 2, 4f, e with { Scale = 0f }, h with { Scale = 0f });
        using var embZero = ToAdapter("ez", 2, 4f, e with { Scale = 0f }, h);
        using var headOnly = ToAdapter("h", 2, 4f, h);
        using var device = VulkanDevice.Create();
        using var m = Build(fx, device, spv, table, headW);
        float[] baseline = Run(m, null), allZero = Run(m, both0), a = Run(m, embZero), b = Run(m, headOnly);
        Assert.Equal(baseline.Select(BitConverter.SingleToInt32Bits), allZero.Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(b.Select(BitConverter.SingleToInt32Bits), a.Select(BitConverter.SingleToInt32Bits));
        Assert.True(Worst(baseline, b) > 1e-2f);
    }

    public static IEnumerable<object[]> Mutants() => new[]
    {
        ModelSiteLoraMutant.DropEmbedding, ModelSiteLoraMutant.DropHead, ModelSiteLoraMutant.EmbeddingTokenPlusOne, ModelSiteLoraMutant.EmbeddingWrongStride,
        ModelSiteLoraMutant.EmbeddingDoubled, ModelSiteLoraMutant.HeadDoubled,
    }.Select(m => new object[] { m.ToString() });

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_BreaksTheMergedWeightsOracle(string mutantName)
    {
        var mutant = Enum.Parse<ModelSiteLoraMutant>(mutantName);
        var (e, h) = Sites(Half16);
        var good = RunRig(e, h, VulkanLoraAdapter.FactorFormat.F16);
        var bad = RunRig(e, h, VulkanLoraAdapter.FactorFormat.F16, m => m.ModelSiteMutant = mutant);
        float okErr = Worst(good.Merged, good.Runtime), badErr = Worst(good.Merged, bad.Runtime);
        Console.WriteLine($"{mutant}: real {okErr:E3}, mutant {badErr:E3}");
        Assert.True(badErr > 100f * Math.Max(okErr, 1e-6f) && badErr > 1e-3f, $"{mutant}: real {okErr:E3}, mutant {badErr:E3}");
    }

    // ── DoRA at the two model sites (#2333 phase 2) ─────────────────────────────────────────────────────────────────

    private static (Site Emb, Site Head) DoraSites() { var (e, h) = Sites(Half16); return (e.WithMagnitude(Vocab, Hidden, 101), h.WithMagnitude(Vocab, Hidden, 102)); }

    [SkippableFact]
    public void Dora_AllCombinations_MatchTheMergedDoraModel()
    {
        var (e, h) = DoraSites(); var (pe, ph) = Sites(Half16);
        AssertOracle(e, h, VulkanLoraAdapter.FactorFormat.F16, "DoRA embedding+head");
        AssertOracle(e, null, VulkanLoraAdapter.FactorFormat.F16, "DoRA embedding only");
        AssertOracle(null, h, VulkanLoraAdapter.FactorFormat.F16, "DoRA head only");
        AssertOracle(e, ph, VulkanLoraAdapter.FactorFormat.F32, "DoRA embedding + plain head");
        var (pb, hb) = Sites(Bf16);   // BF16 factors: round the fixture to BF16 so the oracle sees what the kernel reads
        AssertOracle(pb, hb.WithMagnitude(Vocab, Hidden, 102), VulkanLoraAdapter.FactorFormat.BF16, "plain embedding + DoRA head");
        AssertOracle(e with { Scale = 0f }, h with { Scale = 0f }, VulkanLoraAdapter.FactorFormat.F16, "DoRA at scale 0 (still rescales)");
    }

    [SkippableTheory]
    [MemberData(nameof(DoraMutantCases))]
    public void DoraMutant_BreaksTheMergedDoraOracle(string mutantName, string site)
    {
        var mutant = Enum.Parse<ModelSiteLoraMutant>(mutantName);
        var (e, h) = DoraSites();
        Site? se = site == "embedding" ? e : null, sh = site == "head" ? h : null;
        var good = RunRig(se, sh, VulkanLoraAdapter.FactorFormat.F16);
        var bad = RunRig(se, sh, VulkanLoraAdapter.FactorFormat.F16, m => m.ModelSiteMutant = mutant);
        float okErr = Worst(good.Merged, good.Runtime), badErr = Worst(good.Merged, bad.Runtime);
        Console.WriteLine($"DoRA {site} {mutant}: real {okErr:E3}, mutant {badErr:E3}");
        Assert.True(badErr > 100f * Math.Max(okErr, 1e-6f) && badErr > 1e-3f, $"{mutant} at {site}: real {okErr:E3}, mutant {badErr:E3}");
    }

    public static IEnumerable<object[]> DoraMutantCases() => ModelSiteLoraVkHarness.DoraMutantCases();

    [SkippableFact]
    public void Dora_OnALayerSite_IsStillRefusedByName()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        Skip.If(!VulkanQwen3MoeMoeUpload.Q4_0NativeEnabled, "DOTLLM_VK_Q4_0_NATIVE=0");
        using var fx = Fixture.Build(seed: 2333, QuantizationType.Q4_0);
        var rng = new Random(5);
        using var device = VulkanDevice.Create();
        using var m = Build(fx, device, spv, Rnd(rng, Vocab * Hidden, 0.05f), Rnd(rng, Vocab * Hidden, 0.05f));
        var (e, h) = DoraSites();
        using var ad = ToAdapter("mixed", 2, 4f, e, h);
        nint mag = LoraAdapter.AllocAligned(Hidden); new Span<float>((void*)mag, Hidden).Fill(1f);
        ad.AddLayerWeights(0, "q_proj", new LoraLayerWeights(AllocF32(new float[Hidden * 2]), AllocF32(new float[2 * Hidden]), Hidden, Hidden, SiteRank: 2, SiteScale: 1f, MagnitudeHandle: mag));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Run(m, ad));
        Assert.Contains("DoRA", ex.Message, StringComparison.Ordinal);
    }
}
