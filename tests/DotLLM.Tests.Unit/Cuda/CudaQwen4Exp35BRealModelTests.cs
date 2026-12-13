using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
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
        Func<ModelConfig, ModelConfig>? mutate = null, bool? gqaGather = null, int decodeRowsFrom = int.MaxValue, int decodeRows = 1, bool? pleDevice = null)
    {
        // #2239: pleDevice true/false pins the device n-gram branch (it is mapped at LOAD and used per forward) for this model; null follows DOTLLM_CUDA_Q4E_PLE_DEVICE.
        bool priorPle = CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled;
        if (pleDevice is { } pd) CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = pd;
        try { return ScoreCudaCore(ptx, file, maxChunks, sub, ctx, out cpuLayers, out streamed, mutate, gqaGather, decodeRowsFrom, decodeRows); }
        finally { CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = priorPle; }
    }

    private Qwen4Exp35BRealModelTests.KlScore ScoreCudaCore(string ptx, string file, int maxChunks, int sub, int ctx, out int cpuLayers, out long streamed,
        Func<ModelConfig, ModelConfig>? mutate, bool? gqaGather, int decodeRowsFrom, int decodeRows)
    {
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        if (mutate is not null) cfg = mutate(cfg);
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = ctx, Log = output.WriteLine });
        using var cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
        output.WriteLine($"placement: {cuda.MoeOffloadSummary ?? "all experts resident"}");
        cuda.Q4QsaGqaOverride = gqaGather;
        IKvCache? kv = null;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var s = Qwen4Exp35BRealModelTests.Score((ids, at) =>
        {
            if (at == 0) kv = cuda.CreateKvCache(ctx);
            // From decodeRowsFrom on the sub-chunk is fed in calls of decodeRows rows (1 = token-by-token decode), the shapes the grouped QSA gather serves.
            int step = at >= decodeRowsFrom ? decodeRows : ids.Length;
            var a = new float[(long)ids.Length * cfg.VocabSize];
            for (int o = 0; o < ids.Length; o += step)
            {
                int n = Math.Min(step, ids.Length - o);
                using var t = cuda.Forward(ids.AsSpan(o, n).ToArray(), Enumerable.Range(at + o, n).ToArray(), -1, kv);
                new ReadOnlySpan<float>((void*)t.DataPointer, n * cfg.VocabSize).CopyTo(a.AsSpan((int)((long)o * cfg.VocabSize), n * cfg.VocabSize));
            }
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

    /// <summary>#2239: the host n-gram branch and the device one, one model each, one process, same oracle: both arms are reported and both must hold the gate.</summary>
    [SkippableTheory]
    [InlineData("wiki-c256.kld", int.MaxValue, 32, 256)]
    [InlineData("wiki-c8192.kld", 1, 128, 8192)]
    public void Cuda_Kl_PleDeviceVsHost_BothWithinTheGate(string file, int chunks, int sub, int ctx)
    {
        SkipUnlessReady(file, out string ptx);
        var host = ScoreCuda(ptx, file, chunks, sub, ctx, out _, out _, pleDevice: false);
        var dev = ScoreCuda(ptx, file, chunks, sub, ctx, out _, out _, pleDevice: true);
        double gate = CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl;
        output.WriteLine($"KL-PLE [{file}] host arm {host.MeanKl:E4} (top-1 {host.Top1:P2}) vs device arm {dev.MeanKl:E4} (top-1 {dev.Top1:P2}); gate {gate:E4}");
        Assert.True(host.MeanKl < gate, $"host arm {host.MeanKl:E3} above the gate");
        Assert.True(dev.MeanKl < gate, $"device arm {dev.MeanKl:E3} above the gate");
    }

    /// <summary>
    /// #2239: in-process interleaved A/B of the device n-gram branch against the host branch on the real model (one load; <c>PleDeviceEnabled</c> is flipped per rep, the sequence state is
    /// reset before every rep). pp512 prefill and 1-row decode, arms ordered A B B A and B A A B. Timing only (a decode arm switch mid-sequence leaves one side's conv history stale,
    /// which does not change the work done). Set <c>DOTLLM_Q4E_PLE_BENCH=1</c>.
    /// </summary>
    [SkippableFact]
    public void Cuda_PleDevice_Ab_Interleaved()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_Q4E_PLE_BENCH") == "1", "set DOTLLM_Q4E_PLE_BENCH=1 to run the PLE A/B");
        SkipUnlessReady("wiki-c256.kld", out string ptx);
        var r = Inkling2RealModelTests.LoadKlRef(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, "wiki-c8192.kld"))!;
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        const int Ctx = 1024;
        bool prior = CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled;
        CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = true;   // built at load; flipped per rep below
        try
        {
            var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = Ctx, Log = output.WriteLine });
            using var cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
            Assert.True(Enumerable.Range(0, cfg.NumLayers).Any(cuda.PleDeviceResident), "the device n-gram branch was not built");
            int Tok(int p) => r.Tokens[(p * 7919 + 13) % r.Tokens.Length];
            double Pp(bool dev, int seed)
            {
                CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = dev;
                cuda.ResetSequenceState();
                using var kv = cuda.CreateKvCache(Ctx);
                var ids = Enumerable.Range(0, 512).Select(i => Tok(i + seed * 997)).ToArray();
                var sw = System.Diagnostics.Stopwatch.StartNew();
                using var t = cuda.Forward(ids, Enumerable.Range(0, 512).ToArray(), -1, kv, lastTokenLogitsOnly: true);
                return 512 / sw.Elapsed.TotalSeconds;
            }
            Pp(true, 0); Pp(false, 0);   // warm both
            var a = new List<double>(); var b = new List<double>();
            for (int blk = 0; blk < 8; blk++)
                foreach (bool dev in blk % 2 == 0 ? new[] { false, true, true, false } : new[] { true, false, false, true })
                    (dev ? b : a).Add(Pp(dev, blk + 1));
            string Rng(List<double> x) { var y = x.OrderBy(v => v).ToList(); return $"med {y[y.Count / 2]:F1} range {y[0]:F1}-{y[^1]:F1}"; }
            output.WriteLine($"PLE-AB pp512 (tok/s, n={a.Count}+{b.Count}): host {Rng(a)} | device {Rng(b)}");

            // decode: prefill 256 tokens (host arm), then 6 rounds x 4 groups of 8 steps
            cuda.ResetSequenceState();
            using var kv2 = cuda.CreateKvCache(Ctx);
            CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = false;
            using (var w = cuda.Forward(Enumerable.Range(0, 256).Select(Tok).ToArray(), Enumerable.Range(0, 256).ToArray(), -1, kv2, lastTokenLogitsOnly: true)) { }
            int at = 256;
            double Step(bool dev)
            {
                CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = dev;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                using var t = cuda.Forward([Tok(at)], [at], -1, kv2);
                at++;
                return sw.Elapsed.TotalMilliseconds;
            }
            for (int i = 0; i < 4; i++) { Step(false); Step(true); }
            var da = new List<double>(); var db = new List<double>();
            for (int round = 0; round < 6; round++)
                foreach (bool dev in round % 2 == 0 ? new[] { false, true, true, false } : new[] { true, false, false, true })
                    for (int i = 0; i < 8; i++) (dev ? db : da).Add(Step(dev));
            string RngMs(List<double> x) { var y = x.OrderBy(v => v).ToList(); return $"med {y[y.Count / 2]:F1} min {y[0]:F1} max {y[^1]:F1} ms"; }
            output.WriteLine($"PLE-AB decode 1-row (n={da.Count}+{db.Count}): host {RngMs(da)} | device {RngMs(db)}");
            output.WriteLine($"placement: {cuda.MoeOffloadSummary ?? "all experts resident"}");
        }
        finally { CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = prior; }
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

    /// <summary>
    /// One 8192-token chunk fed in calls of <paramref name="rows"/> rows once past the dense limit (position 2048), so the QSA indexer selects blocks AND the gather runs as decode (1 row) or
    /// MTP-verify (8 rows) calls: the shapes of the GQA-grouped gather (#2239). <paramref name="grouped"/> picks the gather; the per-head arm is the baseline of the same shapes.
    /// </summary>
    [SkippableFact] public void Cuda_KlGather_Rows1_Grouped() => KlOnA8KChunkThroughTheGatherArm(1, true);
    /// <summary>See <see cref="Cuda_KlGather_Rows1_Grouped"/>.</summary>
    [SkippableFact] public void Cuda_KlGather_Rows8_Grouped() => KlOnA8KChunkThroughTheGatherArm(8, true);
    /// <summary>See <see cref="Cuda_KlGather_Rows1_Grouped"/>; the per-head baseline of the same call shapes.</summary>
    [SkippableFact] public void Cuda_KlGather_Rows8_PerHead() => KlOnA8KChunkThroughTheGatherArm(8, false);

    private void KlOnA8KChunkThroughTheGatherArm(int rows, bool grouped)
    {
        SkipUnlessReady("wiki-c8192.kld", out string ptx);
        var s = ScoreCuda(ptx, "wiki-c8192.kld", 1, 128, 8192, out _, out _, null, grouped, 2048, rows);
        output.WriteLine($"KL-GATHER rows={rows} grouped={grouped}: mean KL {s.MeanKl:E4} max {s.MaxKl:E3} top-1 {s.Top1:P2} over {s.N} positions (gate {CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl:E4})");
        Assert.True(s.MeanKl < CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl, $"mean KL {s.MeanKl:E3} above {CudaGateFactor} x the noise floor");
        Assert.True(s.Top1 > 0.9, $"top-1 {s.Top1:P1} too low");
    }

    /// <summary>
    /// Same-process interleaved A/B of the 1-row decode step, per-head (A) against GQA-grouped (B) QSA gather (#2239), at 512 / 4K / 8K / 16K positions of one growing
    /// sequence (prefilled in 512-row chunks between depths). ABBA blocks of 8 steps; reports the median ms/token per arm. Opt-in: <c>DOTLLM_Q4E_GQA_BENCH=1</c>.
    /// </summary>
    [SkippableFact]
    public void Cuda_DecodeGatherAb_Interleaved_AtDepth()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_Q4E_GQA_BENCH") == "1", "set DOTLLM_Q4E_GQA_BENCH=1 to run the decode A/B");
        SkipUnlessReady("wiki-c8192.kld", out string ptx);
        var r = Inkling2RealModelTests.LoadKlRef(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, "wiki-c8192.kld"))!;
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        const int Ctx = 16896;
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = Ctx, Log = output.WriteLine });
        using var cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
        output.WriteLine($"placement: {cuda.MoeOffloadSummary ?? "all experts resident"}");
        var kv = cuda.CreateKvCache(Ctx);
        int Tok(int p) => r.Tokens[(int)(((long)p * 7919 + p / r.NCtx) % r.Tokens.Length)];
        int at = 0;
        void PrefillTo(int target)
        {
            while (at < target)
            {
                int n = Math.Min(512, target - at);
                using var t = cuda.Forward(Enumerable.Range(at, n).Select(Tok).ToArray(), Enumerable.Range(at, n).ToArray(), -1, kv, lastTokenLogitsOnly: true);
                at += n;
            }
        }
        double Step()
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            using var t = cuda.Forward([Tok(at)], [at], -1, kv);
            at++;
            return sw.Elapsed.TotalMilliseconds;
        }
        foreach (int depth in new[] { 512, 4096, 8192, 16384 })
        {
            PrefillTo(depth - 40);
            cuda.Q4QsaGqaOverride = false; for (int i = 0; i < 4; i++) Step();
            cuda.Q4QsaGqaOverride = true; for (int i = 0; i < 4; i++) Step();
            var a = new List<double>(); var b = new List<double>();
            for (int round = 0; round < 6; round++)
                foreach (bool grouped in round % 2 == 0 ? new[] { false, true, true, false } : new[] { true, false, false, true })
                {
                    cuda.Q4QsaGqaOverride = grouped;
                    for (int i = 0; i < 8; i++) (grouped ? b : a).Add(Step());
                }
            double Med(List<double> x) { x.Sort(); return x[x.Count / 2]; }
            output.WriteLine($"DECODE-AB depth {depth}: per-head {Med(a):F2} ms/token, grouped {Med(b):F2} ms/token, ratio {Med(b) / Med(a):F3} (n={a.Count}+{b.Count}, positions {at - 4 * 6 * 8 - 8}..{at})");
            // The same A/B on the split-submit "qsa" stage alone (every stage synchronises, so absolute values include the sync latency; the arm difference is the gather): a less noisy
            // instrument than the wall step when 27 of 40 layers' experts run on the CPU leg.
            var qa = new List<double>(); var qb = new List<double>();
            for (int round = 0; round < 4; round++)
                foreach (bool grouped in round % 2 == 0 ? new[] { false, true, true, false } : new[] { true, false, false, true })
                {
                    cuda.Q4QsaGqaOverride = grouped;
                    var prof = new Dictionary<string, double>();
                    cuda.Q4StageProfile = prof;
                    for (int i = 0; i < 8; i++) Step();
                    cuda.Q4StageProfile = null;
                    (grouped ? qb : qa).Add(prof["qsa"] / 8);
                }
            output.WriteLine($"DECODE-AB-QSA-STAGE depth {depth}: per-head {Med(qa):F3} ms/token, grouped {Med(qb):F3} ms/token, delta {Med(qb) - Med(qa):F3} ms/token (10 QSA layers, split-submit)");
        }
        cuda.Q4QsaGqaOverride = null;
    }

    /// <summary>
    /// #2347: pp2048 GDN stage profile on the real model with llama-bench's random ids (Windows C runtime rand() stream from seed 1, BOS not added here), per-token Q/K/V copies (A) against
    /// the one-launch split (B), same session, A B B A. Reported for the perf campaign, no gate; the stages synchronise, so read it for where the time goes.
    /// </summary>
    [SkippableFact]
    public void Cuda_GdnSplit_Pp2048StageProfile_AB_IsReported()
    {
        const int T = 2048;
        SkipUnlessReady("wiki-c256.kld", out string ptx);
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = T + 64, Log = output.WriteLine });
        using var cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
        uint state = 1;   // MSVC/UCRT rand(): state * 214013 + 2531011, (state >> 16) & 0x7fff
        int[] ids = new int[T];
        for (int i = 0; i < T; i++) { state = unchecked(state * 214013u + 2531011u); ids[i] = (int)((state >> 16) & 0x7fff) % cfg.VocabSize; }
        int[] pos = Enumerable.Range(0, T).ToArray();
        output.WriteLine($"placement: {cuda.MoeOffloadSummary ?? "all experts resident"}");
        var totals = new Dictionary<bool, List<Dictionary<string, double>>> { [false] = [], [true] = [] };
        bool prior = CudaQwen3MoeHybridTransformerModel.GdnQkvSplitPerTokenCopies;
        try
        {
            foreach (bool perToken in new[] { true, true, false, false, false, false, true, true })   // first of each arm is a warm-up, dropped below
            {
                CudaQwen3MoeHybridTransformerModel.GdnQkvSplitPerTokenCopies = perToken;
                using var kv = cuda.CreateKvCache(T + 64);
                var prof = new Dictionary<string, double>();
                cuda.Q4StageProfile = prof;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                using (cuda.Forward(ids, pos, -1, kv)) { }
                cuda.Q4StageProfile = null;
                prof["wall"] = sw.Elapsed.TotalMilliseconds;
                totals[perToken].Add(prof);
            }
        }
        finally { CudaQwen3MoeHybridTransformerModel.GdnQkvSplitPerTokenCopies = prior; }
        foreach (bool perToken in new[] { true, false })
        {
            var runs = totals[perToken].Skip(1).ToList();
            output.WriteLine($"[{(perToken ? "A per-token cuMemcpyDtoDAsync" : "B one gather launch")}] {runs.Count} profiled runs, mean ms per pp2048:");
            foreach (string k in runs[0].Keys.OrderBy(k => k))
                output.WriteLine($"  {k,-10} {runs.Average(r => r.GetValueOrDefault(k)),9:F1}");
            output.WriteLine($"  gdn.* sum  {runs.Average(r => r.Where(p => p.Key.StartsWith("gdn", StringComparison.Ordinal)).Sum(p => p.Value)),9:F1}");
        }
        Assert.NotEmpty(totals[false][^1]);
    }
}
