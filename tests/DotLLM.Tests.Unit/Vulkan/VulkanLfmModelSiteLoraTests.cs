using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkHarness;
using Lfm3Fx = DotLLM.Tests.Unit.Models.Lfm3.Lfm3LoraTests;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>Shared GGUF-host plumbing of the LFM2 / LFM3 model-site suites: both fixtures are TIED (no <c>output.weight</c>), so the oracle of a tied run is the UNTIED twin whose head is the base table.</summary>
internal static class LfmModelSiteHarness
{
    internal static Site Half16(Site s) => s with { B = s.B.Select(v => (float)(Half)v).ToArray(), A = s.A.Select(v => (float)(Half)v).ToArray() };

    internal sealed class Disposables(params IDisposable[] items) : IDisposable
    {
        private readonly List<IDisposable> _items = [.. items];
        public void Add(IDisposable d) => _items.Add(d);
        public void Dispose() { for (int i = _items.Count - 1; i >= 0; i--) _items[i].Dispose(); }
    }

    /// <summary>Builds a host from a GGUF whose token table (and, untied, head) are the given arrays.</summary>
    internal static Build Make(string spv, Func<Func<string, float[], float[]>, bool, byte[]> gguf, ModelConfig config, int prompt, int[] ids, bool untied)
        => (table, head) =>
        {
            string dir = Path.Combine(Path.GetTempPath(), "dotllm-vk-lfm-site-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, "m.gguf");
            File.WriteAllBytes(path, gguf((name, v) => name == "token_embd.weight" ? table : name == "output.weight" ? head : v, untied));
            var device = VulkanDevice.Create();
            var file = GgufFile.Open(path);
            var (loaded, _) = VulkanModelLoader.CreateFromGguf(device, file, config, spv);
            var owner = new Disposables(new Cleanup(dir), device, file, loaded as IDisposable ?? new Cleanup(dir));
            Action<ModelSiteLoraMutant> setMutant;
            switch (loaded)
            {
                case VulkanLfm3TransformerModel l3:
                    Assert.True(l3.TrySetAllRowLogitsLimit(prompt)); l3.LoraTmpBf16Override = false;
                    setMutant = mu => l3.ModelSiteMutant = mu; break;
                case VulkanLfm2MoeTransformerModel l2:
                    Assert.True(l2.TrySetAllRowLogitsLimit(prompt)); l2.LoraTmpBf16Override = false;
                    setMutant = mu => l2.ModelSiteMutant = mu; break;
                default: throw new InvalidOperationException(loaded.GetType().Name);
            }
            float[] Run(ILoraAdapter? ad)
            {
                ((IModel)loaded).ResetSequenceState();
                using ITensor t = ((IModel)loaded).Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, null, ad);
                unsafe { return new ReadOnlySpan<float>((void*)t.DataPointer, (int)(t.Shape[0] * t.Shape[1])).ToArray(); }
            }
            return new HostRun(Run, setMutant, owner);
        };

    private sealed class Cleanup(string dir) : IDisposable { public void Dispose() { try { Directory.Delete(dir, true); } catch (IOException) { } } }
}

[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanLfm3ModelSiteLoraTests
{
    private const int V = Lfm3Fx.V, H = Lfm3Fx.H;
    private static readonly Site Emb = LfmModelSiteHarness.Half16(MakeEmbedding(V, H, rank: 5, scale: 2.0f, seed: 61, amp: 0.4f)), Head = LfmModelSiteHarness.Half16(MakeHead(V, H, rank: 3, scale: 0.5f, seed: 62, amp: 0.4f));
    private static readonly int[] Ids = [1, 4, 47, 2, 9];
    public static IEnumerable<object[]> Mutants() => MutantCases();
    private static (Build Tied, Build Untied) B()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        return (LfmModelSiteHarness.Make(spv, (e, u) => Lfm3Fx.Build(e, false, withHead: u), Lfm3Fx.Config, 5, Ids, false), LfmModelSiteHarness.Make(spv, (e, u) => Lfm3Fx.Build(e, false, withHead: u), Lfm3Fx.Config, 5, Ids, true));
    }

    [SkippableFact] public void Tied_EmbeddingAndHead_MatchTheUntiedMergedTwin() { var (t, u) = B(); AssertOracle(u, V, H, Emb, Head, "lfm3 tied embedding+head", 1e-3f, 1e-3f, tied: t, tableAmp: 0.2f); }
    [SkippableFact] public void Tied_EmbeddingOnly_DoesNotReachTheHead() { var (t, u) = B(); AssertOracle(u, V, H, Emb, null, "lfm3 tied embedding only", 1e-3f, 1e-3f, tied: t, tableAmp: 0.2f); }
    [SkippableFact] public void Tied_HeadOnly_DoesNotReachTheLookup() { var (t, u) = B(); AssertOracle(u, V, H, null, Head, "lfm3 tied head only", 1e-3f, 1e-3f, tied: t, tableAmp: 0.2f); }
    [SkippableFact] public void Untied_EmbeddingAndHead_MatchMergedWeights() { var (_, u) = B(); AssertOracle(u, V, H, Emb, Head, "lfm3 untied embedding+head", 1e-3f, 1e-3f, tableAmp: 0.2f); }
    [SkippableFact] public void ScaleZero_PerSite_IsBitIdentical() { var (t, _) = B(); AssertScaleZeroBitIdentical(t, V, H, Emb, Head, tableAmp: 0.2f); }

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_BreaksTheMergedWeightsOracle(string mutant) { var (t, u) = B(); AssertMutantDies(u, V, H, Emb, Head, mutant, tied: t, tableAmp: 0.2f); }

    [SkippableTheory]
    [InlineData("embed_tokens")]
    [InlineData("lm_head")]
    public void ADoraMagnitudeOnAModelSite_IsRefusedByName(string site) { var (t, _) = B(); AssertDoraRefused(t, V, H, Emb, Head, site); }
    [SkippableFact] public void Dora_TiedAndUntied_MatchTheMergedDoraModel() { var (t, u) = B(); AssertDoraOracle(u, V, H, Emb, Head, "lfm3 tied", 1e-3f, 1e-3f, tableAmp: 0.2f, tied: t); AssertDoraOracle(u, V, H, Emb, Head, "lfm3 untied", 1e-3f, 1e-3f, tableAmp: 0.2f); }
    [SkippableTheory]
    [MemberData(nameof(DoraMutantCasesData))]
    public void DoraMutant_BreaksTheMergedDoraOracle(string mutant, string site) { var (t, u) = B(); AssertDoraMutantDies(u, V, H, Emb, Head, mutant, site, tied: t, tableAmp: 0.2f); }
    public static IEnumerable<object[]> DoraMutantCasesData() => DoraMutantCases();
}

[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanLfm2MoeModelSiteLoraTests
{
    private const int V = 48, H = 32;
    private static readonly Site Emb = LfmModelSiteHarness.Half16(MakeEmbedding(V, H, rank: 5, scale: 2.0f, seed: 71, amp: 0.4f)), Head = LfmModelSiteHarness.Half16(MakeHead(V, H, rank: 3, scale: 0.5f, seed: 72, amp: 0.4f));
    private static readonly int[] Ids = [47, 30, 5];
    public static IEnumerable<object[]> Mutants() => MutantCases();
    private static (Build Tied, Build Untied) B()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        return (LfmModelSiteHarness.Make(spv, (e, u) => VulkanLfm2LoraTests.Build(e, null, 0.012f, u), VulkanLfm2LoraTests.Config, 3, Ids, false),
                LfmModelSiteHarness.Make(spv, (e, u) => VulkanLfm2LoraTests.Build(e, null, 0.012f, u), VulkanLfm2LoraTests.Config, 3, Ids, true));
    }

    [SkippableFact] public void Tied_EmbeddingAndHead_MatchTheUntiedMergedTwin() { var (t, u) = B(); AssertOracle(u, V, H, Emb, Head, "lfm2moe tied embedding+head", 1e-3f, 1e-3f, tied: t, tableAmp: 0.2f); }
    [SkippableFact] public void Tied_EmbeddingOnly_DoesNotReachTheHead() { var (t, u) = B(); AssertOracle(u, V, H, Emb, null, "lfm2moe tied embedding only", 1e-3f, 1e-3f, tied: t, tableAmp: 0.2f); }
    [SkippableFact] public void Tied_HeadOnly_DoesNotReachTheLookup() { var (t, u) = B(); AssertOracle(u, V, H, null, Head, "lfm2moe tied head only", 1e-3f, 1e-3f, tied: t, tableAmp: 0.2f); }
    [SkippableFact] public void Untied_EmbeddingAndHead_MatchMergedWeights() { var (_, u) = B(); AssertOracle(u, V, H, Emb, Head, "lfm2moe untied embedding+head", 1e-3f, 1e-3f, tableAmp: 0.2f); }
    [SkippableFact] public void ScaleZero_PerSite_IsBitIdentical() { var (t, _) = B(); AssertScaleZeroBitIdentical(t, V, H, Emb, Head, tableAmp: 0.2f); }

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_BreaksTheMergedWeightsOracle(string mutant) { var (t, u) = B(); AssertMutantDies(u, V, H, Emb, Head, mutant, tied: t, tableAmp: 0.2f); }

    [SkippableTheory]
    [InlineData("embed_tokens")]
    [InlineData("lm_head")]
    public void ADoraMagnitudeOnAModelSite_IsRefusedByName(string site) { var (t, _) = B(); AssertDoraRefused(t, V, H, Emb, Head, site); }
    [SkippableFact] public void Dora_TiedAndUntied_MatchTheMergedDoraModel() { var (t, u) = B(); AssertDoraOracle(u, V, H, Emb, Head, "lfm2moe tied", 1e-3f, 1e-3f, tableAmp: 0.2f, tied: t); AssertDoraOracle(u, V, H, Emb, Head, "lfm2moe untied", 1e-3f, 1e-3f, tableAmp: 0.2f); }
    [SkippableTheory]
    [MemberData(nameof(DoraMutantCasesData))]
    public void DoraMutant_BreaksTheMergedDoraOracle(string mutant, string site) { var (t, u) = B(); AssertDoraMutantDies(u, V, H, Emb, Head, mutant, site, tied: t, tableAmp: 0.2f); }
    public static IEnumerable<object[]> DoraMutantCasesData() => DoraMutantCases();
}
