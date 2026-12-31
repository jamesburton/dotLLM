using System.Runtime.InteropServices;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkHarness;
using F = DotLLM.Tests.Unit.Models.Architectures.Mamba3LoraFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Embedding + LM-head LoRA on the Vulkan Mamba-3 host (#2344, lifting the refusal of those two sites; Radeon 8060S), on the SISO and MIMO fixtures of its LoRA suite
/// (vocabulary 16 is the fixture's; the 301-row gather is covered on the other hosts). The merged oracle is the same Vulkan model with the checkpoint's token table and LM head replaced
/// by <c>W + scale * delta</c> private copies (no hook code involved). Embedding rank 5 / scale 2.0, head rank 3 / scale 0.5 (F16-exact factors).
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanMamba3ModelSiteLoraTests : IDisposable
{
    private readonly List<string> _files = [];
    public void Dispose() { foreach (string f in _files) try { File.Delete(f); } catch (IOException) { } }

    private static Site Half16(Site s) => s with { B = s.B.Select(v => (float)(Half)v).ToArray(), A = s.A.Select(v => (float)(Half)v).ToArray() };
    private static Site Emb(F.Shape s) => Half16(MakeEmbedding(F.Vocab, s.Hidden, rank: 5, scale: 2.0f, seed: 51, amp: 0.4f));
    private static Site Head(F.Shape s) => Half16(MakeHead(F.Vocab, s.Hidden, rank: 3, scale: 0.5f, seed: 52, amp: 0.4f));
    public static IEnumerable<object[]> Mutants() => MutantCases();

    private static Mamba3TensorHandle Table(float[] v, int[] shape)
    {
        float* p = (float*)NativeMemory.AlignedAlloc((nuint)(v.Length * 4), 64);
        v.CopyTo(new Span<float>(p, v.Length));
        return new Mamba3TensorHandle((nint)p, shape, SafetensorsDType.F32, OwnsMemory: true);
    }

    private Build Builder(F.Shape s, string spv)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-vkm3site-{Environment.ProcessId}-{Guid.NewGuid():N}.safetensors");
        _files.Add(path);
        F.WriteFixture(s, path);
        return (table, head) =>
        {
            var device = VulkanDevice.Create();
            var sf = SafetensorsFile.Open(path);
            var weights = F.LoadWeights(s, sf);
            weights.TokenEmbedding = Table(table, [F.Vocab, s.Hidden]);
            weights.LmHead = Table(head, [F.Vocab, s.Hidden]);
            var m = VulkanMamba3TransformerModel.BuildOnDevice(device, F.Config(s), weights, spv);
            m.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32;
            float[] Run(ILoraAdapter? ad)
            {
                m.ResetSequenceState();
                using ITensor r = m.Forward(F.Prompt, Enumerable.Range(0, F.Prompt.Length).ToArray(), -1, null, ad);
                return new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();
            }
            return new HostRun(Run, mu => m.ModelSiteMutant = mu, new Disposables(m, weights, sf, device));
        };
    }

    private sealed class Disposables(params IDisposable[] items) : IDisposable { public void Dispose() { foreach (var i in items) i.Dispose(); } }
    private Build B(bool mimo) { VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv); return Builder(F.S(mimo), spv); }

    [SkippableTheory, InlineData(false), InlineData(true)]
    public void EmbeddingAndHead_MatchMergedWeights(bool mimo) { var s = F.S(mimo); AssertOracle(B(mimo), F.Vocab, s.Hidden, Emb(s), Head(s), $"mamba3 mimo={mimo} embedding+head", 2e-4f, 1e-3f, tableAmp: 0.5f); }
    [SkippableTheory, InlineData(false), InlineData(true)]
    public void EmbeddingOnly_MatchesMergedWeights(bool mimo) { var s = F.S(mimo); AssertOracle(B(mimo), F.Vocab, s.Hidden, Emb(s), null, $"mamba3 mimo={mimo} embedding only", 2e-4f, 1e-3f, tableAmp: 0.5f); }
    [SkippableTheory, InlineData(false), InlineData(true)]
    public void HeadOnly_MatchesMergedWeights(bool mimo) { var s = F.S(mimo); AssertOracle(B(mimo), F.Vocab, s.Hidden, null, Head(s), $"mamba3 mimo={mimo} head only", 2e-4f, 1e-3f, tableAmp: 0.5f); }
    [SkippableFact] public void ScaleZero_PerSite_IsBitIdentical() { var s = F.S(false); AssertScaleZeroBitIdentical(B(false), F.Vocab, s.Hidden, Emb(s), Head(s), tableAmp: 0.5f); }

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_BreaksTheMergedWeightsOracle(string mutant) { var s = F.S(false); AssertMutantDies(B(false), F.Vocab, s.Hidden, Emb(s), Head(s), mutant, tableAmp: 0.5f); }

    [SkippableTheory]
    [InlineData("embed_tokens")]
    [InlineData("lm_head")]
    public void ADoraMagnitudeOnAModelSite_IsRefusedByName(string site) { var s = F.S(false); AssertDoraRefused(B(false), F.Vocab, s.Hidden, Emb(s), Head(s), site); }
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Dora_MatchesTheMergedDoraModel(bool mimo) { var s = F.S(mimo); AssertDoraOracle(B(mimo), F.Vocab, s.Hidden, Emb(s), Head(s), $"mamba3 mimo={mimo}", 2e-4f, 1e-3f, tableAmp: 0.5f); }
    [SkippableTheory]
    [MemberData(nameof(DoraMutantCasesData))]
    public void DoraMutant_BreaksTheMergedDoraOracle(string mutant, string site) { var s = F.S(false); AssertDoraMutantDies(B(false), F.Vocab, s.Hidden, Emb(s), Head(s), mutant, site, tableAmp: 0.5f); }
    public static IEnumerable<object[]> DoraMutantCasesData() => DoraMutantCases();
}
