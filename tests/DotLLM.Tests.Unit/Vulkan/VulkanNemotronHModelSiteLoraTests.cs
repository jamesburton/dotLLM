using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkHarness;
using Fx = DotLLM.Tests.Unit.Models.Architectures.NemotronHLoraGpuFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Embedding + LM-head LoRA on the Vulkan Nemotron-H (MoE) host (#2333; Radeon 8060S): the 8-layer fixture of its LoRA suite (F32 SSM projections) with a 301-row vocabulary and F32 tables
/// built here for the merged-weights oracle; the prompt carries high token ids (300, 299, 64) so an embedding column gather past a tile edge is observable. Factors are F32 on this host
/// (the 16-bit shaders are an option via <c>DOTLLM_VK_LORA_FACTORS</c>; the default of this host is F16, factors here are F16-exact).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanNemotronHModelSiteLoraTests
{
    private const int Vocab = 301, Hidden = Fx.Hidden;
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 300, 299, 64, 1];
    private static Site Half16(Site s) => s with { B = s.B.Select(v => (float)(Half)v).ToArray(), A = s.A.Select(v => (float)(Half)v).ToArray() };
    private static readonly Site Emb = Half16(MakeEmbedding(Vocab, Hidden, rank: 5, scale: 2.0f, seed: 41, amp: 0.3f)), Head = Half16(MakeHead(Vocab, Hidden, rank: 3, scale: 0.5f, seed: 42, amp: 0.3f));

    private static nint AllocF32(float[] v) { nint p = LoraAdapter.AllocAligned(v.Length); v.CopyTo(new Span<float>((void*)p, v.Length)); return p; }

    private static Build Builder(string spv) => (table, head) =>
    {
        var fx = new Fx(ssm: Fx.SsmStorage.F32Unscaled);
        var device = VulkanDevice.Create();
        var m = VulkanNemotronHTransformerModel.BuildFromPrebuiltWeights(device, fx.Config with { VocabSize = Vocab }, fx.Layers, fx.OutNorm, AllocF32(head), QuantizationType.F32,
            Vocab, Hidden, AllocF32(table), QuantizationType.F32, spv);
        Assert.True(m.TrySetAllRowLogitsLimit(Prompt.Length), "FIXTURE BROKEN: all-row logits refused");
        m.LoraTmpBf16Override = false;
        float[] Run(ILoraAdapter? ad)
        {
            m.ResetSequenceState();   // the SSM state is model-owned: every run is an independent sequence
            using var kv = m.CreateKvCache(Fx.Prompt.Length + 8);
            using ITensor t = m.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, kv, ad);
            return new ReadOnlySpan<float>((void*)t.DataPointer, (int)t.Shape.ElementCount).ToArray();
        }
        return new HostRun(Run, mu => m.ModelSiteMutant = mu, new Disposables(m, device, fx));
    };

    private sealed class Disposables(params IDisposable[] items) : IDisposable { public void Dispose() { foreach (var i in items) i.Dispose(); } }
    public static IEnumerable<object[]> Mutants() => MutantCases();
    private static Build B() { VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv); return Builder(spv); }

    // The MoE routing is data dependent; the oracle compares two models that differ only by float rounding of the same table/head delta, so only a router gap below ~1e-6 could flip.
    [SkippableFact] public void EmbeddingAndHead_MatchMergedWeights() => AssertOracle(B(), Vocab, Hidden, Emb, Head, "nemotron-h embedding+head", tolAbs: 2e-4f, tolRel: 2e-4f);
    [SkippableFact] public void EmbeddingOnly_MatchesMergedWeights() => AssertOracle(B(), Vocab, Hidden, Emb, null, "nemotron-h embedding only", tolAbs: 2e-4f, tolRel: 2e-4f);
    [SkippableFact] public void HeadOnly_MatchesMergedWeights() => AssertOracle(B(), Vocab, Hidden, null, Head, "nemotron-h head only", tolAbs: 2e-4f, tolRel: 2e-4f);
    [SkippableFact] public void ScaleZero_PerSite_IsBitIdentical() => AssertScaleZeroBitIdentical(B(), Vocab, Hidden, Emb, Head);

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_BreaksTheMergedWeightsOracle(string mutant) => AssertMutantDies(B(), Vocab, Hidden, Emb, Head, mutant);

    [SkippableTheory]
    [InlineData("embed_tokens")]
    [InlineData("lm_head")]
    public void ADoraMagnitudeOnAModelSite_IsRefusedByName(string site) => AssertDoraRefused(B(), Vocab, Hidden, Emb, Head, site);
    [SkippableFact] public void Dora_MatchesTheMergedDoraModel() => AssertDoraOracle(B(), Vocab, Hidden, Emb, Head, "nemotron-h", tolAbs: 2e-4f, tolRel: 2e-4f);
    [SkippableTheory]
    [MemberData(nameof(DoraMutantCasesData))]
    public void DoraMutant_BreaksTheMergedDoraOracle(string mutant, string site) => AssertDoraMutantDies(B(), Vocab, Hidden, Emb, Head, mutant, site);
    public static IEnumerable<object[]> DoraMutantCasesData() => DoraMutantCases();
}
