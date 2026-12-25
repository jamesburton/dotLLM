using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Vulkan.NemoChonkVulkanTests;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Grouped routed-expert prefill of the nemochonk Vulkan host (#2501): expert offsets + tile list, gather into expert order, grouped MXFP4 coopmat up
/// (clamped ReLU^2 epilogue) and down GEMMs on F16 activations, weighted combine. Runs on a tiny PARITY file whose latent (64) and expert width (128) the
/// grouped GEMM takes, with 32 experts of which 4 are used (<c>NEMOCHONK_TINY_DENSE=parity NEMOCHONK_TINY_GROUPED=1 generate_nemochonk_tiny.py</c>), so
/// a 64-token prefill routes 256 rows into partial 16-row tiles and an 8-token prompt leaves most experts empty. Both oracles are used: the CPU host
/// (the semantic reference) and the per-row Vulkan kernels on the same F16 arm (isolates the grouped path from F16 activation rounding).
/// Skipped unless <c>~/.dotllm/test-cache/nemochonk-tiny-parity-grouped/nemochonk-tiny-parity-grouped.gguf</c> exists (or
/// <c>DOTLLM_NEMOCHONK_TINY_PARITY_GROUPED</c>).
/// </summary>
public sealed class NemoChonkVulkanGroupedTests
{
    private readonly ITestOutputHelper _output;
    public NemoChonkVulkanGroupedTests(ITestOutputHelper output) => _output = output;

    private static string GroupedPath => Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_TINY_PARITY_GROUPED")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "nemochonk-tiny-parity-grouped", "nemochonk-tiny-parity-grouped.gguf");

    // MoE layers in the tiny pattern (trunk 7 + nextn): blocks 2, 3, 6 of the trunk carry experts; the nextn block is not run by Forward.
    private const int TrunkMoeLayers = 3;

    private sealed class Fixture : IDisposable
    {
        public required GgufFile File;
        public required VulkanDevice Device;
        public required VulkanNemoChonkTransformerModel Vk;
        public required NemoChonkTransformerModel Cpu;
        public required int[] Ids;
        public int Vocab => Cpu.Config.VocabSize;
        public void Dispose() { Vk.Dispose(); Cpu.Dispose(); Device.Dispose(); File.Dispose(); }
    }

    private static Fixture Open(int nIds = 64, int maxChunk = 512)
    {
        SkipUnlessGpu();
        string path = GroupedPath;
        Skip.IfNot(File.Exists(path), $"grouped nemochonk parity file not generated ({path}); see generate_nemochonk_tiny.py");
        var file = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var dev = VulkanDevice.Create();
        var vk = VulkanNemoChonkTransformerModel.BuildFromGguf(dev, file, cfg, SpvDir(), new NemoChonkVulkanOptions(NemoChonkVkActivation.F16, maxChunk, AllowF32Weights: true));
        var cpu = NemoChonkTransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.Auto);
        var tok = GgufBpeTokenizerFactory.Load(file.Metadata);
        string corpus = Path.Combine(Path.GetDirectoryName(TinyPath)!, "tiny-corpus.txt");
        int[] enc = tok.Encode(File.ReadAllText(corpus));
        int skip = enc[0] == 1 ? 1 : 0;
        var ids = new int[nIds];
        ids[0] = 1;   // BOS
        for (int i = 1; i < nIds; i++) ids[i] = enc[skip + (i - 1) % (enc.Length - skip)];
        return new Fixture { File = file, Device = dev, Vk = vk, Cpu = cpu, Ids = ids };
    }

    private static float[] Prefill(IModel m, int[] ids)
    {
        m.ResetSequenceState();
        using var t = m.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1);
        return Rows(t, ids.Length, m.Config.VocabSize);
    }

    /// <summary>Runs the Vulkan prefill with the grouped path forced on (threshold 1 row) or off, and asserts which path ran.</summary>
    private static float[] Vk(Fixture f, bool grouped, int[]? ids = null)
    {
        f.Vk.GroupedMinRowsOverride = grouped ? 1 : 0;
        var r = Prefill(f.Vk, ids ?? f.Ids);
        int ran = f.Vk.GroupedChunksLastForward;
        Assert.True(grouped ? ran == TrunkMoeLayers : ran == 0, $"grouped={grouped}: {ran} MoE layer chunks took the grouped path");
        return r;
    }

    // Same F16-arm gates as the per-row path on the main parity file (#2493): max 5e-2 / mean 2e-3 against the CPU host.
    private const double CpuMaxGate = 5e-2, CpuMeanGate = 2e-3;

    [SkippableTheory]
    [InlineData(64)]
    [InlineData(8)]   // 32 routed rows over 32 experts: most experts empty, every tile partial
    public void Grouped_F16Prefill_MatchesCpuHost_AndPerRowKernels(int n)
    {
        using var f = Open(n);
        var cpu = Prefill(f.Cpu, f.Ids);
        var perRow = Vk(f, grouped: false);
        var grouped = Vk(f, grouped: true);
        var gc = Compare(cpu, grouped, n, f.Vocab);
        var pc = Compare(cpu, perRow, n, f.Vocab);
        var gp = Compare(perRow, grouped, n, f.Vocab);
        _output.WriteLine($"n={n}: grouped vs CPU max KL {gc.MaxKl:E3} mean {gc.MeanKl:E3} flips {gc.Top1Flips}; per-row vs CPU max {pc.MaxKl:E3} mean {pc.MeanKl:E3} flips {pc.Top1Flips}; " +
                          $"grouped vs per-row max {gp.MaxKl:E3} mean {gp.MeanKl:E3} max |dlogit| {gp.MaxAbs:E3}");
        Assert.True(gc.MaxKl < CpuMaxGate && gc.MeanKl < CpuMeanGate, $"grouped vs CPU: max KL {gc.MaxKl:E3}, mean {gc.MeanKl:E3}");
        Assert.True(gp.MeanKl < GroupedVsPerRowMeanGate, $"grouped vs per-row (same F16 arm): mean KL {gp.MeanKl:E3} >= {GroupedVsPerRowMeanGate}");
    }

    private const double GroupedVsPerRowMeanGate = 1e-3;

    /// <summary>The default threshold takes the grouped path for a 64-token prefill (256 routed rows) and keeps decode (4 rows) on the per-row GEMV.</summary>
    [SkippableFact]
    public void DefaultThreshold_GroupsPrefill_NotDecode()
    {
        using var f = Open(64);
        f.Vk.GroupedMinRowsOverride = null;
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_NEMOCHONK_VK_GROUPED_MIN_ROWS") is not null, "threshold overridden by env");
        f.Vk.ResetSequenceState();
        using (f.Vk.Forward(f.Ids, Enumerable.Range(0, f.Ids.Length).ToArray(), -1)) { }
        Assert.Equal(TrunkMoeLayers, f.Vk.GroupedChunksLastForward);
        using (f.Vk.Forward([f.Ids[1]], [f.Ids.Length], -1)) { }
        Assert.Equal(0, f.Vk.GroupedChunksLastForward);
    }

    /// <summary>Chunked prefill (internal submissions of 5 tokens: 20 rows, tiles of 4 experts or fewer) equals a single 64-token shot on the grouped path.</summary>
    [SkippableFact]
    public void Grouped_ChunkedPrefill_MatchesSingleShot()
    {
        using var f = Open(64);
        var a = Vk(f, grouped: true);
        using var g = Open(64, maxChunk: 5);
        g.Vk.GroupedMinRowsOverride = 1;
        var b = Prefill(g.Vk, g.Ids);
        Assert.True(g.Vk.GroupedChunksLastForward >= TrunkMoeLayers * 12, $"only {g.Vk.GroupedChunksLastForward} grouped chunks");
        var s = Compare(a, b, f.Ids.Length, f.Vocab);
        _output.WriteLine($"single-shot vs 5-token chunks (grouped): max KL {s.MaxKl:E3}, mean {s.MeanKl:E3}");
        Assert.True(s.MeanKl < GroupedVsPerRowMeanGate, $"chunked grouped prefill diverges: mean KL {s.MeanKl:E3}");
    }

    /// <summary>
    /// Each mutant breaks one piece of the grouped path and must move the output well past the clean grouped-vs-per-row gap (the mutants act only in the
    /// grouped kernels when the path is forced on; the per-row reference is taken clean).
    /// </summary>
    [SkippableTheory]
    [InlineData(nameof(NemoChonkVkMutant.GroupedDropLastTile))]
    [InlineData(nameof(NemoChonkVkMutant.GroupedCombineUnweighted))]
    [InlineData(nameof(NemoChonkVkMutant.GroupedCombineSlotShift))]
    [InlineData(nameof(NemoChonkVkMutant.NoReluClamp))]
    [InlineData(nameof(NemoChonkVkMutant.Mxfp4NibbleSwap))]
    [InlineData(nameof(NemoChonkVkMutant.Mxfp4ScaleOffByOne))]
    public void Grouped_Mutant_IsCaught(string mutantName)
    {
        var mutant = Enum.Parse<NemoChonkVkMutant>(mutantName);
        using var f = Open(64);
        var perRow = Vk(f, grouped: false);
        var clean = Vk(f, grouped: true);
        f.Vk.Mutant = mutant;
        var mut = Vk(f, grouped: true);
        f.Vk.Mutant = NemoChonkVkMutant.None;
        var c = Compare(perRow, clean, f.Ids.Length, f.Vocab);
        var m = Compare(perRow, mut, f.Ids.Length, f.Vocab);
        _output.WriteLine($"{mutant}: mean KL vs per-row {m.MeanKl:E3} (max {m.MaxKl:E3}, flips {m.Top1Flips}); clean {c.MeanKl:E3}");
        Assert.True(m.MeanKl > 10 * GroupedVsPerRowMeanGate, $"{mutant} survived: mean KL {m.MeanKl:E3}");
    }
}
