using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Engine;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Speculation under a LoRA adapter on the Vulkan Qwen3.5 dense hybrid (#2143): the backend-neutral <see cref="AdapterSpeculationChecks"/> (validated on
/// the CPU in <see cref="Qwen3HybridDenseAdapterSpeculationTests"/>). MTP + adapter verify parity, greedy identity (streaming and not), the zero-scale +
/// MTP acceptance identity, decoder rounds across rejections with a drop-the-adapter arm that must diverge, and the verify / replay primitives a
/// draft-model / prompt-lookup opt-in (<see cref="IModel.SupportsSpeculativeVerifyWithAdapter"/>) would rest on.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen3HybridDenseAdapterSpeculationTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), $"dotllm-vk-adapter-spec-{Guid.NewGuid():N}");
    private readonly ITestOutputHelper _out;
    private readonly List<VulkanDevice> _devices = [];
    private string _spvDir = "";

    public VulkanQwen3HybridDenseAdapterSpeculationTests(ITestOutputHelper output)
    {
        _out = output;
        Directory.CreateDirectory(_dir);
    }

    public void Dispose()
    {
        foreach (var d in _devices) d.Dispose();
        try { Directory.Delete(_dir, recursive: true); } catch { /* best-effort */ }
    }

    // Devices are disposed with the class, after every model built on them.
    private (IModel, Func<int, IKvCache>) Vulkan(GgufFile gguf, ModelConfig config)
    {
        var device = VulkanDevice.Create();
        _devices.Add(device);
        var m = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, _spvDir);
        return (m, size => m.CreateKvCache(size));
    }

    private void RequireVulkan() => VulkanMatMulF32KernelTests.SkipIfUnavailable(out _spvDir);

    [SkippableFact]
    public void MtpCapturingForward_UnderAdapter_MatchesAdapterForward()
    {
        RequireVulkan();
        AdapterSpeculationChecks.MtpCapturingForward_UnderAdapter_MatchesAdapterForward(_dir, Vulkan, _out);
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task GreedyUnderAdapter_MtpOn_EqualsMtpOff(bool streaming)
    {
        RequireVulkan();
        await AdapterSpeculationChecks.GreedyUnderAdapter_MtpOn_EqualsMtpOff(_dir, Vulkan, streaming, _out);
    }

    [SkippableFact]
    public void ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp()
    {
        RequireVulkan();
        AdapterSpeculationChecks.ZeroScaleAdapter_WithMtp_MatchesBaseWithMtp(_dir, Vulkan, _out);
    }

    [SkippableFact]
    public void MtpDecoderRounds_UnderAdapter_MatchPlainAdapterGreedy()
    {
        RequireVulkan();
        AdapterSpeculationChecks.MtpDecoderRounds_UnderAdapter_MatchPlainAdapterGreedy(_dir, Vulkan, _out);
    }

    [SkippableFact]
    public void VerifyAndReplayPrimitives_UnderAdapter()
    {
        RequireVulkan();
        AdapterSpeculationChecks.VerifyAndReplayPrimitives_UnderAdapter(_dir, Vulkan, _out);
    }

    // ── Draft-model / prompt-lookup under an adapter (#2143): the hosts claim SupportsSpeculativeVerifyWithAdapter on these checks. ──

    private SpecCase VulkanCase(string name) => name switch
    {
        "vulkan-dense-qwen3" => new SpecCase(name, (dir, tag) =>
        {
            var gguf = GgufFile.Open(AdapterSpeculationCases.DenseFixture(dir, tag));
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            var device = VulkanDevice.Create();
            var m = VulkanTransformerModel.LoadFromGguf(device, gguf, config, _spvDir);
            return new LoadedSpecModel(m, n => m.CreateKvCache(n), gguf, device);
        }, c => SyntheticLoraAdapters.Dense(c, "dense-style", seed: 11), 24) { CpuReference = AdapterSpeculationCases.CpuDense },
        "vulkan-qwen35-hybrid" => new SpecCase(name, (dir, tag) =>
        {
            var gguf = GgufFile.Open(AdapterSpeculationCases.HybridFixture(dir, tag));
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            var device = VulkanDevice.Create();
            var m = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, _spvDir);
            return new LoadedSpecModel(m, n => m.CreateKvCache(n), gguf, device);
        }, c => SyntheticLoraAdapters.Qwen35Hybrid(c, "hybrid-style", seed: 5), 30) { CpuReference = AdapterSpeculationCases.CpuHybrid },
        _ => throw new ArgumentException(name),
    };

    public static IEnumerable<object[]> EngineCases()
    {
        foreach (string m in new[] { "vulkan-dense-qwen3", "vulkan-qwen35-hybrid" })
            foreach (bool lookup in new[] { false, true })
                foreach (bool streaming in new[] { false, true })
                    yield return [m, lookup, streaming];
    }

    public static IEnumerable<object[]> DecoderCases()
    {
        foreach (string m in new[] { "vulkan-dense-qwen3", "vulkan-qwen35-hybrid" })
            foreach (bool lookup in new[] { false, true })
                yield return [m, lookup];
    }

    [SkippableTheory]
    [MemberData(nameof(EngineCases))]
    public async Task DraftOrLookup_TextGenerator_UnderAdapter_EqualsPlain(string model, bool lookup, bool streaming)
    {
        RequireVulkan();
        await AdapterSpeculationCases.TextGenerator_UnderAdapter_EqualsPlain(_dir, VulkanCase(model), lookup, streaming, _out);
    }

    [SkippableTheory]
    [MemberData(nameof(DecoderCases))]
    public void DraftOrLookup_DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(string model, bool lookup)
    {
        RequireVulkan();
        AdapterSpeculationCases.DecoderRounds_UnderAdapter_MatchPlain_AndDroppingTheAdapterDiverges(_dir, VulkanCase(model), lookup, _out);
    }

    private static readonly Qwen4ExpMtpAdapterChecks.FastHooks Hooks = new(
        (m, arm) => { var v = (VulkanQwen3HybridDenseTransformerModel)m; return arm == FastArm.Snapshots ? v.AdapterSnapshotForwards : arm == FastArm.DeviceGumbel ? v.AdapterGumbelForwards : 0; },
        (m, arm) => { var v = (VulkanQwen3HybridDenseTransformerModel)m; if (arm == FastArm.Snapshots) v.DropAdapterInSnapshotForward = true; else if (arm == FastArm.DeviceGumbel) v.DropAdapterInGumbelForward = true; });

    /// <summary>#2291 fast: under an adapter a rejection restores a recorded row (and the device Gumbel draw runs under it), as without one.</summary>
    [SkippableTheory]
    [InlineData(FastArm.Snapshots, 2)]
    [InlineData(FastArm.Snapshots, 3)]
    [InlineData(FastArm.DeviceGumbel, 2)]
    [InlineData(FastArm.DeviceGumbel, 3)]
    public void FastPath_UnderAdapter_IsTaken_AndMatchesReplay(FastArm arm, int k)
    {
        RequireVulkan();
        AdapterSpeculationChecks.FastPath_UnderAdapter_IsTaken_AndMatchesReplay(_dir, Vulkan, k, arm, Hooks, _out);
    }
}
