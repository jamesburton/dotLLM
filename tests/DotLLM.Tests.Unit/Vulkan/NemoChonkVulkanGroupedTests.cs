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

    // Against the CPU host: the main parity file's F16 mean gate (2e-3). The max gate is wider than that file's 5e-2 because on THIS file the per-row
    // kernels themselves measure max 6.1e-2 / mean 1.75e-3 (F16 activations at the fixture's large expert widths); grouped measured 6.2e-2 / 1.72e-3.
    private const double CpuMaxGate = 1e-1, CpuMeanGate = 2e-3;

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

    // Measured 8.077e-4 at 64 tokens, bit-identical over six runs: the grouped path is deterministic (the gather's atomic row order inside an expert does not
    // change any row's own dot products, and the combine reads slots in fixed order), so the 1.2x headroom cannot flake. The tight, op-level gate is
    // Grouped_RoutedLatent_MatchesPerRow_AndMutantIsCaught (3.3e-4 against 2e-3).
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

    /// <summary>The most routed rows any expert takes in the first MoE layer (from the traced routing ids).</summary>
    private static int MaxExpertRows(Fixture f)
    {
        float[]? sel = null;
        f.Vk.Trace = (name, data, rows, cols) => { if (name == "moe_esel-2") sel = data; };
        try { Vk(f, grouped: true); } finally { f.Vk.Trace = null; }
        if (sel is null) throw new InvalidOperationException("moe_esel-2 not traced");
        return sel.GroupBy(v => (int)v).Max(g => g.Count());
    }

    /// <summary>Relative RMS difference of two traces.</summary>
    private static double RelRms(float[] a, float[] r)
    {
        double num = 0, den = 0;
        for (int i = 0; i < r.Length; i++) { double d = a[i] - r[i]; num += d * d; den += (double)r[i] * r[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }

    /// <summary>The routed latent (routing-weighted expert sum) of the first MoE layer: its inputs are identical on both paths, so it isolates the experts.</summary>
    private static float[] RoutedLatent(Fixture f, bool grouped)
    {
        float[]? got = null;
        f.Vk.Trace = (name, data, rows, cols) => { if (name == "moe_routed_lat-2") got = data; };
        try { Vk(f, grouped); } finally { f.Vk.Trace = null; }
        return got ?? throw new InvalidOperationException("moe_routed_lat-2 not traced");
    }

    // Grouped vs per-row routed latent, same F16 arm: the two differ by F32 reduction order and the grouped path's F16 rounding of each slot's down row
    // before the weighted sum (per-row rounds the sum once). Measured clean 3.3e-4; mutants 6.8e-2 (slot shift) .. 5.9 (scale off by one).
    private const double RoutedRelRmsGate = 2e-3;

    /// <summary>
    /// The routed latent of the grouped path matches the per-row kernels, and each mutant (one broken piece of the grouped path, acting only in the grouped
    /// kernels) moves it far past that gap. Judged at the op, not the logits: on this file the shared expert dominates the logits, so a wrong combine
    /// moves the logits KL only ~5e-3, near the F16 arm's own noise.
    /// </summary>
    [SkippableTheory]
    [InlineData(null, 64)]
    [InlineData(null, 512)]
    [InlineData(nameof(NemoChonkVkMutant.GroupedDropLastTile), 64)]
    [InlineData(nameof(NemoChonkVkMutant.GroupedCombineUnweighted), 64)]
    [InlineData(nameof(NemoChonkVkMutant.GroupedCombineSlotShift), 64)]
    [InlineData(nameof(NemoChonkVkMutant.GroupedCombineWeightShift), 64)]
    [InlineData(nameof(NemoChonkVkMutant.NoReluClamp), 64)]
    [InlineData(nameof(NemoChonkVkMutant.Mxfp4NibbleSwap), 64)]
    [InlineData(nameof(NemoChonkVkMutant.Mxfp4ScaleOffByOne), 64)]
    // 512 tokens: 2048 routed rows over 32 experts, so every expert spans several 16-row tiles and the local-row offset of each tile matters.
    [InlineData(nameof(NemoChonkVkMutant.GroupedLocalRowBaseDropped), 512)]
    public void Grouped_RoutedLatent_MatchesPerRow_AndMutantIsCaught(string? mutantName, int n)
    {
        using var f = Open(n);
        if (n > 64) Assert.True(MaxExpertRows(f) > 16, "no expert spans more than one tile");
        var perRow = RoutedLatent(f, grouped: false);
        if (mutantName is not null) f.Vk.Mutant = Enum.Parse<NemoChonkVkMutant>(mutantName);
        var g = RoutedLatent(f, grouped: true);
        f.Vk.Mutant = NemoChonkVkMutant.None;
        double e = RelRms(g, perRow);
        _output.WriteLine($"{mutantName ?? "clean"} n={n}: routed latent rel RMS vs per-row {e:E3}");
        if (mutantName is null) Assert.True(e < RoutedRelRmsGate, $"grouped routed latent: rel RMS {e:E3} >= {RoutedRelRmsGate}");
        else Assert.True(e > 10 * RoutedRelRmsGate, $"{mutantName} survived: rel RMS {e:E3}");
    }
}
