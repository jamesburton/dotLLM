using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkHarness;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Embedding + LM-head LoRA on the Vulkan Qwen3.5 / 3.6 MoE hybrid (#2333; Radeon 8060S), on the non-square 4-layer fixture of its LoRA suite with a 301-row vocabulary and F32 tables built
/// here (merged-weights oracle). Factors are F16 here: the test factors and per-site scales (2.0, 0.5) are F16-exact.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanQwen3MoeHybridModelSiteLoraTests
{
    private const int Vocab = 301, Hidden = Fx.Hidden;
    private static readonly int[] Tok = [3, 1, 4, 2, 6, 300, 299, 64], Pos = [0, 1, 2, 3, 4, 5, 6, 7];
    private static Site Half16(Site s) => s with { B = s.B.Select(v => (float)(Half)v).ToArray(), A = s.A.Select(v => (float)(Half)v).ToArray() };
    private static readonly Site Emb = Half16(MakeEmbedding(Vocab, Hidden, rank: 5, scale: 2.0f, seed: 31, amp: 0.4f)), Head = Half16(MakeHead(Vocab, Hidden, rank: 3, scale: 0.5f, seed: 32, amp: 0.4f));

    private static nint AllocF32(float[] v) { nint p = DotLLM.Core.Lora.LoraAdapter.AllocAligned(v.Length); v.CopyTo(new Span<float>((void*)p, v.Length)); return p; }

    private static Build Builder(string spv) => (table, head) =>
    {
        var fx = Fx.Build(5);
        var device = VulkanDevice.Create();
        var m = VulkanQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(device, fx.Config with { VocabSize = Vocab }, fx.Layers, fx.OutputNormWeight, AllocF32(head), QuantizationType.F32,
            Vocab, Hidden, AllocF32(table), QuantizationType.F32, spv, 0);
        m.LoraTmpBf16Override = false;
        float[] Run(DotLLM.Core.Lora.ILoraAdapter? ad)
        {
            using var kv = m.CreateKvCache(Fx.MaxSeqLen);
            m.ResetSequenceState();
            using ITensor t = m.Forward(Tok, Pos, -1, kv, ad);
            return new ReadOnlySpan<float>((void*)t.DataPointer, (int)t.Shape.ElementCount).ToArray();
        }
        return new HostRun(Run, mu => m.ModelSiteMutant = mu, new Disposables(m, device, fx));
    };

    private sealed class Disposables(params IDisposable[] items) : IDisposable { public void Dispose() { foreach (var i in items) i.Dispose(); } }

    public static IEnumerable<object[]> Mutants() => MutantCases();

    private static Build B() { VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv); return Builder(spv); }

    [SkippableFact] public void EmbeddingAndHead_MatchMergedWeights() => AssertOracle(B(), Vocab, Hidden, Emb, Head, "moe hybrid embedding+head");
    [SkippableFact] public void EmbeddingOnly_MatchesMergedWeights() => AssertOracle(B(), Vocab, Hidden, Emb, null, "moe hybrid embedding only");
    [SkippableFact] public void HeadOnly_MatchesMergedWeights() => AssertOracle(B(), Vocab, Hidden, null, Head, "moe hybrid head only");
    [SkippableFact] public void ScaleZero_PerSite_IsBitIdentical() => AssertScaleZeroBitIdentical(B(), Vocab, Hidden, Emb, Head);

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_BreaksTheMergedWeightsOracle(string mutant) => AssertMutantDies(B(), Vocab, Hidden, Emb, Head, mutant);

    [SkippableTheory]
    [InlineData("embed_tokens")]
    [InlineData("lm_head")]
    public void ADoraMagnitudeOnAModelSite_IsRefusedByName(string site) => AssertDoraRefused(B(), Vocab, Hidden, Emb, Head, site);
    [SkippableFact] public void Dora_MatchesTheMergedDoraModel() => AssertDoraOracle(B(), Vocab, Hidden, Emb, Head, "moe hybrid");
    [SkippableTheory]
    [MemberData(nameof(DoraMutantCasesData))]
    public void DoraMutant_BreaksTheMergedDoraOracle(string mutant, string site) => AssertDoraMutantDies(B(), Vocab, Hidden, Emb, Head, mutant, site);
    public static IEnumerable<object[]> DoraMutantCasesData() => DoraMutantCases();
}
