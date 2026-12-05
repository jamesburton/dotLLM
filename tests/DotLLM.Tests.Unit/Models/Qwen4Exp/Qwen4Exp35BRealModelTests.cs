using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Qwen4Exp;

/// <summary>
/// Qwen4-35B-A3B (unsloth UD-Q4_K_M, two shards) against llama.cpp master's CPU (<c>-dev none -fa off</c>) on identical token ids (#2229): KL and top-1 on
/// <c>llama-perplexity --kl-divergence-base</c> files (the format the Inkling-2 tests read). Heavy: maps a 35 GB model; skipped when the model or the oracle is missing.
/// Oracle files: <c>~/.dotllm/test-cache/token-oracles/qwen4-35b/</c> (<c>wiki-c256.kld</c>: 8 chunks x 256; <c>wiki-c8192.kld</c>: 1 chunk x 8192 so the QSA
/// indexer actually selects - at 256 tokens every pool is taken and the oracle reduces to dense attention).
/// </summary>
/// <remarks>
/// <para><b>Where the bounds come from.</b> <see cref="NoiseFloorKl"/> is the model's own sensitivity: the dotLLM CPU forward against ITSELF with a 1e-3 relative
/// perturbation of every MoE input scores 0.0216 (2 chunks; <see cref="Qwen4Exp35BNoiseFloorTests"/>), so a KL of that size against llama.cpp is what ANY
/// implementation within 1e-3 of the reference scores. The gates allow <see cref="CpuGateFactor"/> x that floor. A gross error is far above it:
/// <see cref="Qwen4Exp35BNoiseFloorTests"/> shows a 5e-2 perturbation (a wrong-by-5% MoE input) scoring well over the CPU gate, which is the mutant these gates kill.</para>
/// </remarks>
[Collection(QwenMoeVulkanSwitchCollection.Name)]
public sealed class Qwen4Exp35BRealModelTests
{
    private readonly ITestOutputHelper _output;
    public Qwen4Exp35BRealModelTests(ITestOutputHelper output) => _output = output;

    /// <summary>KL of the CPU forward against itself under a 1e-3 MoE-input perturbation (measured, 2 chunks of wiki-c256).</summary>
    internal const double NoiseFloorKl = 0.0216;
    internal const double CpuGateFactor = 1.5, VulkanGateFactor = 1.8;

    internal static string? FindGguf()
        => TestFixtureResolver.ResolveFile("DOTLLM_QWEN4_35B_GGUF", "unsloth", "Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf").Path;

    internal static string OracleDir => Environment.GetEnvironmentVariable("DOTLLM_QWEN4_35B_ORACLE_DIR")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "token-oracles", "qwen4-35b");

    private static unsafe float[] Rows(ITensor t, int rows, int vocab)
    {
        var a = new float[rows * vocab];
        new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
        return a;
    }

    /// <summary>One oracle row (log-probabilities of scored position <paramref name="i"/> of <paramref name="chunk"/>), read on demand: an 8K chunk is 4 GB if buffered.</summary>
    internal static float[] ReadRow(Inkling2RealModelTests.KlRef r, int chunk, int i)
    {
        int first = r.NCtx / 2, nScored = r.NCtx - 1 - first;
        int nv = 2 * ((r.NVocab + 1) / 2) + 4;
        long rowBytes = (long)nv * 2;
        using var f = File.OpenRead(r.Path);
        f.Seek(r.RowsOffset + ((long)chunk * nScored + i) * rowBytes, SeekOrigin.Begin);
        var buf = new byte[rowBytes];
        f.ReadExactly(buf);
        float scale = BitConverter.ToSingle(buf, 0), min = BitConverter.ToSingle(buf, 4);
        var lp = new float[r.NVocab];
        for (int v = 0; v < r.NVocab; v++) lp[v] = scale * BitConverter.ToUInt16(buf, 8 + 2 * v) + min;
        return lp;
    }

    internal sealed record KlScore(double MeanKl, double MaxKl, double Top1, int N, int[] Argmax);

    /// <summary>
    /// Streams the oracle chunks through <paramref name="forward"/> (token ids, first position -> logits of every row) in <paramref name="sub"/>-token calls and scores
    /// the second half of every chunk; nothing larger than one sub-chunk of logits is held.
    /// </summary>
    internal static KlScore Score(Func<int[], int, float[]> forward, int vocab, string file, int maxChunks, int sub)
    {
        var r = Inkling2RealModelTests.LoadKlRef(Path.Combine(OracleDir, file))!;
        int first = r.NCtx / 2;
        double sum = 0, max = 0; int top = 0, n = 0;
        var argmax = new List<int>();
        for (int chunk = 0; chunk < Math.Min(r.NChunk, maxChunks); chunk++)
        {
            var ids = r.Tokens.AsSpan(chunk * r.NCtx, r.NCtx).ToArray();
            for (int at = 0; at < r.NCtx; at += sub)
            {
                int len = Math.Min(sub, r.NCtx - at);
                float[] rows = forward(ids.AsSpan(at, len).ToArray(), at);   // every sub-chunk runs: positions before the scored half still advance the state
                for (int j = 0; j < len; j++)
                {
                    int pos = at + j;
                    if (pos < first || pos >= r.NCtx - 1) continue;
                    var row = rows.AsSpan(j * vocab, vocab);
                    var (kl, same) = Inkling2RealModelTests.Kl(ReadRow(r, chunk, pos - first), row);
                    sum += kl; max = Math.Max(max, kl); if (same) top++; n++;
                    int a = 0; for (int v = 1; v < vocab; v++) if (row[v] > row[a]) a = v;
                    argmax.Add(a);
                }
            }
        }
        return new KlScore(sum / n, max, (double)top / n, n, argmax.ToArray());
    }

    private static bool OraclePresent(string file) => File.Exists(Path.Combine(OracleDir, file));

    private KlScore ScoreCpu(string file, int maxChunks, int sub)
    {
        string gguf = FindGguf()!;
        var (model, ggufFile, cfg) = ModelLoader.LoadFromGguf(gguf);
        using (ggufFile) using (model)
        {
            var q = (Qwen4ExpTransformerModel)model;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var s = Score((ids, at) =>
            {
                if (at == 0) q.ResetSequenceState();
                using var t = q.Forward(ids, Enumerable.Range(at, ids.Length).ToArray(), -1);
                return Rows(t, ids.Length, cfg.VocabSize);
            }, cfg.VocabSize, file, maxChunks, sub);
            _output.WriteLine($"CPU vs llama.cpp CPU [{file}]: mean KL {s.MeanKl:E3} max {s.MaxKl:E3} top-1 {s.Top1:P1} over {s.N} positions ({sw.Elapsed.TotalSeconds:F0}s)");
            return s;
        }
    }

    private KlScore ScoreVulkan(string file, int maxChunks, int sub)
    {
        string gguf = FindGguf()!;
        string spvDir = Path.Combine(AppContext.BaseDirectory, "spv");
        using var ggufFile = GgufFile.Open(gguf);
        var cfg = GgufModelConfigExtractor.Extract(ggufFile.Metadata);
        using var device = VulkanDevice.Create();
        using var vk = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, ggufFile, cfg, spvDir);
        Assert.True(vk.TrySetAllRowLogitsLimit(sub), "all-row logits of a sub-chunk");
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var s = Score((ids, at) =>
        {
            if (at == 0) vk.ResetSequenceState();
            using var t = vk.Forward(ids, Enumerable.Range(at, ids.Length).ToArray(), -1);
            return Rows(t, ids.Length, cfg.VocabSize);
        }, cfg.VocabSize, file, maxChunks, sub);
        _output.WriteLine($"Vulkan vs llama.cpp CPU [{file}]: mean KL {s.MeanKl:E3} max {s.MaxKl:E3} top-1 {s.Top1:P1} over {s.N} positions ({sw.Elapsed.TotalSeconds:F0}s)");
        return s;
    }

    private static void SkipUnlessReady(string file, bool gpu)
    {
        if (gpu) Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock (see AGENTS.md)");
        Skip.If(FindGguf() is null, "Qwen4-35B-A3B UD-Q4_K_M not in the HF cache");
        Skip.IfNot(OraclePresent(file), $"oracle {file} missing");
        if (gpu) Skip.IfNot(VulkanDevice.IsAvailable(), "no Vulkan device");
    }

    /// <summary>Killed by: a MoE input wrong by 5% (KL ~3x the floor), a missing PLE branch or a wrong merged-tensor split (both far above it).</summary>
    [SkippableFact]
    public void Cpu_Kl_VsLlamaCppCpu_IsWithinTheModelsNoiseFloor()
    {
        SkipUnlessReady("wiki-c256.kld", gpu: false);
        var s = ScoreCpu("wiki-c256.kld", int.MaxValue, 32);
        Assert.True(s.MeanKl < CpuGateFactor * NoiseFloorKl, $"mean KL {s.MeanKl:E3} above {CpuGateFactor} x the noise floor {NoiseFloorKl}");
        Assert.True(s.Top1 > 0.9, $"top-1 {s.Top1:P1} too low");
    }

    /// <summary>The QSA indexer only selects once there are more than top_k tokens (2048): one 8192-token chunk, scored over its second half (4095 positions).</summary>
    [SkippableFact]
    public void Cpu_Kl_OnA8KChunk_WhereTheQsaIndexerSelects()
    {
        SkipUnlessReady("wiki-c8192.kld", gpu: false);
        var s = ScoreCpu("wiki-c8192.kld", 1, 128);
        Assert.True(s.MeanKl < CpuGateFactor * NoiseFloorKl, $"mean KL {s.MeanKl:E3} above {CpuGateFactor} x the noise floor {NoiseFloorKl}");
        Assert.True(s.Top1 > 0.9, $"top-1 {s.Top1:P1} too low");
    }

    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Vulkan_Kl_VsLlamaCppCpu_IsWithinTheModelsNoiseFloor()
    {
        SkipUnlessReady("wiki-c256.kld", gpu: true);
        var s = ScoreVulkan("wiki-c256.kld", int.MaxValue, 32);
        Assert.True(s.MeanKl < VulkanGateFactor * NoiseFloorKl, $"mean KL {s.MeanKl:E3} above {VulkanGateFactor} x the noise floor {NoiseFloorKl}");
        Assert.True(s.Top1 > 0.9, $"top-1 {s.Top1:P1} too low");
    }

    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Vulkan_Kl_OnA8KChunk_WhereTheQsaIndexerSelects()
    {
        SkipUnlessReady("wiki-c8192.kld", gpu: true);
        var s = ScoreVulkan("wiki-c8192.kld", 1, 128);
        Assert.True(s.MeanKl < VulkanGateFactor * NoiseFloorKl, $"mean KL {s.MeanKl:E3} above {VulkanGateFactor} x the noise floor {NoiseFloorKl}");
        Assert.True(s.Top1 > 0.9, $"top-1 {s.Top1:P1} too low");
    }

    /// <summary>
    /// #2239 V2: the decode (1 row) and MTP-verify (2..5 rows) paths against llama.cpp CPU. The prefill gates above run 32/128-row sub-chunks and never touch
    /// the single-row fused chain or the small-row MoE kernels, so a wrong Q5_K / Q6_K gate/up or multi-row down kernel is invisible to them. Also asserts the
    /// fused chain covers all 40 layers (Q4MoeFusedLayers = 40 per decode forward) and that the K-quant multi-row picks ran; scores the pre-V2 route as a control.
    /// #2239 multi-row experts: verify rows (2..8) take the token-grouped expert kernels on all 40 layers (gate/up and down); the per-row kernels (token
    /// grouping off) are scored as a second control.
    /// </summary>
    [SkippableTheory]
    [Trait("Category", "GPU")]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(5)]
    public void Vulkan_Kl_DecodeAndVerifyRows_VsLlamaCppCpu_IsWithinTheModelsNoiseFloor(int rows)
    {
        SkipUnlessReady("wiki-c256.kld", gpu: true);
        string spvDir = Path.Combine(AppContext.BaseDirectory, "spv");
        using var ggufFile = GgufFile.Open(FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(ggufFile.Metadata);
        using var device = VulkanDevice.Create();
        using var vk = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, ggufFile, cfg, spvDir);
        Assert.True(vk.TrySetAllRowLogitsLimit(rows), "all-row logits of a sub-chunk");
        KlScore Run(bool v2, bool tg = true)
        {
            VulkanQwen3MoeHybridTransformerModel.KQuantV2 = v2;
            VulkanQwen3MoeHybridTransformerModel.TokenGroupedEnabled = tg;
            return Score((ids, at) =>
            {
                if (at == 0) vk.ResetSequenceState();
                using var t = vk.Forward(ids, Enumerable.Range(at, ids.Length).ToArray(), -1);
                return Rows(t, ids.Length, cfg.VocabSize);
            }, cfg.VocabSize, "wiki-c256.kld", 3, rows);
        }
        try
        {
            long fused0 = vk.Q4MoeFusedLayersTotal;
            long q5mr0 = vk.SmallRowPathCount(VulkanQwen3MoeHybridTransformerModel.SmallRowPath.MoeQ5KMr);
            long kgu0 = vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.KQuantMmvqGateUp);
            long tgu0 = vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.TokenGroupedGateUp);
            long tgd0 = vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.TokenGroupedDown);
            var on = Run(true);
            long forwards = (256 / rows) * 3 + (256 % rows == 0 ? 0 : 3);
            long tail = 256 % rows == 1 ? 3 : 0;   // a 1-row tail forward per chunk takes the fused decode chain, not the token-grouped kernels
            if (rows == 1)
            {
                Assert.Equal(40 * forwards, vk.Q4MoeFusedLayersTotal - fused0);   // every decode forward records all 40 layers on the fused chain
                Assert.True(vk.SmallRowPathCount(VulkanQwen3MoeHybridTransformerModel.SmallRowPath.MoeQ5KMr) > q5mr0, "the Q5_K multi-row pick never ran");
            }
            else
            {
                Assert.Equal(40 * (forwards - tail), vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.TokenGroupedGateUp) - tgu0);   // every layer, gate/up
                Assert.Equal(40 * (forwards - tail), vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.TokenGroupedDown) - tgd0);     // and down
            }
            long kgu1 = vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.KQuantMmvqGateUp);
            var tgOff = rows == 1 ? on : Run(true, tg: false);
            // The token-grouping-OFF arm is the host-level coverage of #2240's K-quant gate/up MMVQ at 2..8 rows (token grouping takes those layers otherwise).
            if (rows > 1)
                Assert.True(vk.MoePathCount(VulkanQwen3MoeHybridTransformerModel.MoePath.KQuantMmvqGateUp) - kgu1 > 0, "token grouping off: the K-quant gate/up MMVQ never ran");
            var off = Run(false, tg: false);
            _output.WriteLine($"rows={rows}: default mean KL {on.MeanKl:E3} top-1 {on.Top1:P1} | token-grouping off {tgOff.MeanKl:E3} top-1 {tgOff.Top1:P1} | pre-V2 control {off.MeanKl:E3} top-1 {off.Top1:P1} over {on.N} positions (floor {NoiseFloorKl})");
            Assert.True(on.MeanKl < VulkanGateFactor * NoiseFloorKl, $"mean KL {on.MeanKl:E3} above {VulkanGateFactor} x the noise floor {NoiseFloorKl}");
            Assert.True(on.Top1 > 0.9, $"top-1 {on.Top1:P1} too low");
            Assert.True(tgOff.MeanKl < VulkanGateFactor * NoiseFloorKl, $"token grouping off: mean KL {tgOff.MeanKl:E3} above {VulkanGateFactor} x the noise floor {NoiseFloorKl}");
            Assert.True(tgOff.Top1 > 0.9, $"token grouping off: top-1 {tgOff.Top1:P1} too low");
        }
        finally { VulkanQwen3MoeHybridTransformerModel.KQuantV2 = true; VulkanQwen3MoeHybridTransformerModel.TokenGroupedEnabled = true; }
    }

    /// <summary>
    /// The merged tensors (<c>attn_qkv_gate</c> ~800 MB in total, <c>hc_*_down_inject</c>, <c>ssm_beta_alpha</c>) are aliased only in the by-name table: a load must not
    /// upload them twice or host-stage them (CLAUDE.md rule 3). Reads the #2044 load-summary ledger.
    /// </summary>
    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Vulkan_Load_ReportsTheDirectStorageLedger_AndNoDoubleUpload()
    {
        SkipUnlessReady("wiki-c256.kld", gpu: true);
        using var ggufFile = GgufFile.Open(FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(ggufFile.Metadata);
        long modelBytes = ggufFile.Tensors.Sum(t => (long)DotLLM.Cpu.Kernels.Dequantize.RowByteSize(t.Shape[0], t.QuantizationType) * (t.Shape.Rank > 1 ? t.Shape.Dimensions.Skip(1).Aggregate(1L, (a, b) => a * b) : 1));
        var (model, _) = VulkanModelLoader.CreateOnDeviceFromGguf(ggufFile, cfg, null);
        using (model as IDisposable)
        {
            _output.WriteLine($"model tensors {modelBytes / 1048576.0:F0} MiB; DirectStorage declined {VulkanModelLoader.LastLoadDirectStorageDeclinedTensors} tensors; host-staged {VulkanModelLoader.LastLoadHostStagedBytes / 1048576.0:F0} MiB");
            Assert.True(VulkanModelLoader.LastLoadHostStagedBytes < modelBytes, "a host-staged total at or above the model size means weights were uploaded twice");
        }
    }

    /// <summary>Vulkan against the dotLLM CPU forward on identical ids (2 chunks); self-contained: the CPU pass runs in this test, no file from another test.</summary>
    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Vulkan_Top1_VsDotLlmCpu_OnIdenticalIds()
    {
        SkipUnlessReady("wiki-c256.kld", gpu: true);
        var cpu = ScoreCpu("wiki-c256.kld", 2, 32);
        var vk = ScoreVulkan("wiki-c256.kld", 2, 32);
        int agree = 0; for (int i = 0; i < Math.Min(cpu.Argmax.Length, vk.Argmax.Length); i++) if (cpu.Argmax[i] == vk.Argmax[i]) agree++;
        _output.WriteLine($"Vulkan vs dotLLM CPU top-1 agreement: {agree}/{cpu.Argmax.Length} = {(double)agree / cpu.Argmax.Length:P1}");
        Assert.True((double)agree / cpu.Argmax.Length > 0.9);
    }
}
