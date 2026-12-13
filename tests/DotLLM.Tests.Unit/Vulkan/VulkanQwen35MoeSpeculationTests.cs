using DotLLM.Core.Configuration;
using DotLLM.Tests.Unit.Engine;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using Fx = DotLLM.Tests.Unit.Models.Architectures.Qwen3MoeHybridLoraFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Prompt-lookup speculation under a LoRA adapter on the Vulkan qwen35moe host (#2290), the host that shares <c>SupportsSpeculativeVerifyWithAdapter</c> with no other
/// model (qwen4exp is its own Vulkan class). Greedy identity against plain decode with the same adapter, a drop-the-adapter arm that must diverge, and a restore-skipping mutant.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen35MoeSpeculationTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-vk-q35moe-spec-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;
    private string _spvDir = "";

    public VulkanQwen35MoeSpeculationTests(ITestOutputHelper output) { _out = output; Directory.CreateDirectory(_dir); }

    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ } }

    private void RequireVulkan() => VulkanMatMulF32KernelTests.SkipIfUnavailable(out _spvDir);

    private SpecCase Case() => new("vulkan-qwen35moe", (dir, tag) =>
    {
        var fx = Fx.Build(5);
        var device = VulkanDevice.Create();
        var m = VulkanQwen3MoeHybridTransformerModel.BuildFromPrebuiltWeights(device, fx.Config with { MaxSequenceLength = 64 }, fx.Layers, fx.OutputNormWeight, fx.OutputWeightPtr,
            QuantizationType.F32, Fx.VocabSize, Fx.Hidden, fx.TokenEmbedPtr, QuantizationType.F32, _spvDir, 0);
        return new LoadedSpecModel(m, n => m.CreateKvCache(n), fx, device);
    }, _ => SyntheticLoraAdapters.Qwen35Moe("moe-style"), 24);

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Lookup_TextGenerator_UnderAdapter_EqualsPlain(bool streaming)
    {
        RequireVulkan();
        await AdapterSpeculationCases.TextGenerator_UnderAdapter_EqualsPlain(_dir, Case(), lookup: true, streaming, _out);
    }

    [SkippableFact]
    public void Lookup_DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges()
    {
        RequireVulkan();
        AdapterSpeculationCases.DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(_dir, Case(), lookup: true, _out);
    }

    [SkippableFact]
    public void SkippingTheRestore_IsDetected()
    {
        RequireVulkan();
        string? kill = AdapterSpeculationCases.MutantKill(_dir, Case(), lookup: true, "mut-skip-restore", m => ((VulkanQwen3MoeHybridTransformerModel)m).SkipRestoreMutant = true, _out);
        _out.WriteLine($"MUTANT skip-restore: {(kill is null ? "SURVIVED" : "killed: " + kill)}");
        Assert.NotNull(kill);
    }
}
