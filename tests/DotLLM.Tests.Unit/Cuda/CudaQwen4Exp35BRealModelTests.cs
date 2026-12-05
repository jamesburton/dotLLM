using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Qwen4-35B-A3B UD-Q4_K_M (33.5 GB) on CUDA against the llama.cpp CPU oracle (#2184; the same oracle files and noise floor as
/// <see cref="Qwen4Exp35BRealModelTests"/>). On a 12 GB card the routed experts of most layers run on the CPU leg (auto placement), so this is the
/// end-to-end evidence for the CPU-expert path on the released weight mix. Gate: <see cref="CudaGateFactor"/> x the model's noise floor (the Vulkan gate).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen4Exp35BRealModelTests(ITestOutputHelper output)
{
    internal const double CudaGateFactor = 1.8;

    private static void SkipUnlessReady(string file, out string ptx)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock (see AGENTS.md)");
        Q4eCudaEnv.SkipUnlessReady(out ptx);
        Skip.If(Qwen4Exp35BRealModelTests.FindGguf() is null, "Qwen4-35B-A3B UD-Q4_K_M not in the HF cache");
        Skip.IfNot(File.Exists(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, file)), $"oracle {file} missing");
    }

    private Qwen4Exp35BRealModelTests.KlScore ScoreCuda(string ptx, string file, int maxChunks, int sub, int ctx, Func<ModelConfig, ModelConfig>? mutate = null)
        => ScoreCuda(ptx, file, maxChunks, sub, ctx, out _, out _, mutate);

    private Qwen4Exp35BRealModelTests.KlScore ScoreCuda(string ptx, string file, int maxChunks, int sub, int ctx, out int cpuLayers, out long streamed,
        Func<ModelConfig, ModelConfig>? mutate = null)
    {
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        if (mutate is not null) cfg = mutate(cfg);
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = ctx, Log = output.WriteLine });
        using var cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
        output.WriteLine($"placement: {cuda.MoeOffloadSummary ?? "all experts resident"}");
        IKvCache? kv = null;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var s = Qwen4Exp35BRealModelTests.Score((ids, at) =>
        {
            if (at == 0) kv = cuda.CreateKvCache(ctx);
            using var t = cuda.Forward(ids, Enumerable.Range(at, ids.Length).ToArray(), -1, kv);
            var a = new float[(long)ids.Length * cfg.VocabSize];
            new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
            return a;
        }, cfg.VocabSize, file, maxChunks, sub);
        output.WriteLine($"CUDA vs llama.cpp CPU [{file}]: mean KL {s.MeanKl:E3} max {s.MaxKl:E3} top-1 {s.Top1:P1} over {s.N} positions ({sw.Elapsed.TotalSeconds:F0}s); " +
                         $"CPU-leg experts {cuda.CpuMoeExpertsComputed}, streamed {cuda.CpuMoeExpertsStreamed}");
        cpuLayers = cuda.CpuMoeLayers; streamed = cuda.CpuMoeExpertsStreamed;
        return s;
    }

    /// <summary>Every wiki-c256 chunk (8 x 256 tokens, second halves scored).</summary>
    [SkippableFact]
    public void Cuda_Kl_VsLlamaCppCpu_IsWithinTheModelsNoiseFloor()
    {
        SkipUnlessReady("wiki-c256.kld", out string ptx);
        var s = ScoreCuda(ptx, "wiki-c256.kld", int.MaxValue, 32, 256);
        Assert.True(s.MeanKl < CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl, $"mean KL {s.MeanKl:E3} above {CudaGateFactor} x the noise floor");
        Assert.True(s.Top1 > 0.9, $"top-1 {s.Top1:P1} too low");
    }

    /// <summary>The gate can fail on CUDA: one n-gram hash multiplier off by two must score above it (2 chunks).</summary>
    [SkippableFact]
    public void Mutant_WrongNgramHash_Cuda_ScoresAboveTheGate()
    {
        SkipUnlessReady("wiki-c256.kld", out string ptx);
        var s = ScoreCuda(ptx, "wiki-c256.kld", 2, 32, 256, Qwen4Exp35BRealModelTests.WrongNgramHash);
        output.WriteLine($"MUTANT wrong n-gram hash (CUDA, 2 chunks): mean KL {s.MeanKl:E3} vs gate {CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl:E3}");
        Assert.True(s.MeanKl > CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl, "the mutant did not trip the gate");
    }

    /// <summary>
    /// Where a decode token's time goes on the real model (split-submit: every stage synchronises, so the total is above the plain decode time). Reported
    /// for the perf campaign (#2239), no assertion beyond "it ran".
    /// </summary>
    [SkippableFact]
    public void Cuda_DecodeStageProfile_IsReported()
    {
        SkipUnlessReady("wiki-c256.kld", out string ptx);
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = 512, Log = output.WriteLine });
        using var cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
        var kv = cuda.CreateKvCache(512);
        var ids = Enumerable.Range(0, 64).Select(i => 1000 + 37 * i).ToArray();
        using (cuda.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, kv)) { }
        for (int w = 0; w < 4; w++) using (cuda.Forward([500 + w], [64 + w], -1, kv)) { }   // warm-up decode
        var sw = System.Diagnostics.Stopwatch.StartNew();
        const int Plain = 16;
        for (int s = 0; s < Plain; s++) using (cuda.Forward([600 + s], [68 + s], -1, kv)) { }
        double plainMs = sw.Elapsed.TotalMilliseconds / Plain;
        var prof = new Dictionary<string, double>();
        cuda.Q4StageProfile = prof;
        const int Profiled = 8;
        for (int s = 0; s < Profiled; s++) using (cuda.Forward([700 + s], [68 + Plain + s], -1, kv)) { }
        cuda.Q4StageProfile = null;
        output.WriteLine($"placement: {cuda.MoeOffloadSummary ?? "all experts resident"}");
        output.WriteLine($"plain decode {plainMs:F1} ms/token ({1000 / plainMs:F1} tok/s; framework eGPU, functional host)");
        foreach (var (k, v) in prof.OrderByDescending(p => p.Value))
            output.WriteLine($"  stage {k,-12} {v / Profiled,8:F2} ms/token");
        Assert.NotEmpty(prof);
    }

    /// <summary>One 8192-token chunk, so the QSA indexer selects blocks (past the 2048-token budget) on the real model.</summary>
    [SkippableFact]
    public void Cuda_Kl_OnA8KChunk_WhereTheQsaIndexerSelects()
    {
        SkipUnlessReady("wiki-c8192.kld", out string ptx);
        var s = ScoreCuda(ptx, "wiki-c8192.kld", 1, 128, 8192, out int cpuLayers, out long streamed);
        Assert.True(s.MeanKl < CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl, $"mean KL {s.MeanKl:E3} above {CudaGateFactor} x the noise floor");
        Assert.True(s.Top1 > 0.9, $"top-1 {s.Top1:P1} too low");
        // 128-token sub-chunks over CPU-expert layers with mixed bank layouts: the per-layout GPU streaming legs must have taken part of the prefill.
        if (cpuLayers > 0 && DotLLM.Cuda.CudaTransformerModel.StreamCpuExperts)
            Assert.True(streamed > 0, "no expert of a CPU layer was streamed to the GPU on 128-token calls: the streaming legs did not engage");
    }
}
