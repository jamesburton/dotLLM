using DotLLM.Core.Models;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Engine;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Planned (suffix / grammar-forced), prompt-lookup and draft-model speculation on the Vulkan qwen4exp host, with and without a LoRA adapter (#2290). The host used to
/// keep sequence state it could not checkpoint, so every one of these decoded plain. Each check is greedy identity against plain decode on the same host and adapter,
/// with round counters proving the source engaged and rejected drafts (the checkpoint / restore / replay is what is under test). The mutant tests drop one restored
/// component, or the adapter on multi-row forwards, and must be detected: a survivor means the fixture cannot see that state.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen4ExpSpeculationTests : IDisposable
{
    private static readonly Lazy<Qwen4ExpReferenceFixture> Fx = new(() => Qwen4ExpReferenceFixture.Load("tiny_model.json"));
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-vk-q4e-spec-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;
    private string _spvDir = "";

    public VulkanQwen4ExpSpeculationTests(ITestOutputHelper output)
    {
        _out = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ }
    }

    private void RequireVulkan() => VulkanMatMulF32KernelTests.SkipIfUnavailable(out _spvDir);

    private SpecCase Case() => new("vulkan-qwen4exp", (dir, tag) =>
    {
        string path = Path.Combine(dir, tag + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpTinyGguf.Build(Fx.Value));
        var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var device = VulkanDevice.Create();
        var m = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, gguf, config, _spvDir);
        return new LoadedSpecModel(m, n => m.CreateKvCache(n), gguf, device);
    }, c => SyntheticLoraAdapters.Qwen4Exp(c, "q4e-style", seed: 7), 24, LoadDraft: AdapterSpeculationCases.CpuQwen4Exp.LoadDraft)
    { CpuReference = AdapterSpeculationCases.CpuQwen4Exp };

    // ── identity ──

    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public async Task Suffix_EqualsPlain(bool streaming, bool withAdapter)
    {
        RequireVulkan();
        await HybridDraftChecks.Suffix_EqualsPlain(_dir, Case(), streaming, withAdapter, _out, requireAcceptedUnderAdapter: false);
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Forced_EqualsPlain(bool withAdapter)
    {
        RequireVulkan();
        await HybridDraftChecks.Forced_EqualsPlain(_dir, Case(), withAdapter, _out);
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ForcedOnly_KeepsPromptLookup(bool withAdapter)
    {
        RequireVulkan();
        await HybridDraftChecks.ForcedOnly_KeepsPromptLookup(_dir, Case(), withAdapter, _out);
    }

    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public async Task DraftOrLookup_TextGenerator_UnderAdapter_EqualsPlain(bool lookup, bool streaming)
    {
        RequireVulkan();
        await AdapterSpeculationCases.TextGenerator_UnderAdapter_EqualsPlain(_dir, Case(), lookup, streaming, _out);
    }

    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void DraftOrLookup_DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(bool lookup)
    {
        RequireVulkan();
        AdapterSpeculationCases.DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(_dir, Case(), lookup, _out);
    }

    // ── mutants: each must be detected by the lookup rounds under the adapter ──

    [SkippableTheory]
    [InlineData("SkipGdnState")]
    [InlineData("SkipConv")]
    [InlineData("SkipPle")]
    [InlineData("SkipLength")]
    [InlineData("SkipAll")]
    public void RestoreMutant_IsDetected(string name)
    {
        RequireVulkan();
        var mutant = Enum.Parse<VulkanQwen4ExpTransformerModel.CheckpointMutant>(name);
        string? kill = AdapterSpeculationCases.MutantKill(_dir, Case(), lookup: true, $"mut-{mutant}",
            m => ((VulkanQwen4ExpTransformerModel)m).CheckpointMutation = mutant, _out);
        _out.WriteLine($"MUTANT {mutant}: {(kill is null ? "SURVIVED" : "killed: " + kill)}");
        Assert.NotNull(kill);
    }

    [SkippableFact]
    public void AdapterOnSingleRowForwardsOnly_IsDetected()
    {
        RequireVulkan();
        string? kill = AdapterSpeculationCases.MutantKill(_dir, Case(), lookup: true, "mut-single-row",
            m => ((VulkanQwen4ExpTransformerModel)m).AdapterOnSingleRowOnlyMutant = true, _out);
        _out.WriteLine($"MUTANT adapter-single-row-only: {(kill is null ? "SURVIVED" : "killed: " + kill)}");
        Assert.NotNull(kill);
    }
}
