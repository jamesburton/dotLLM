using DotLLM.Cuda;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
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
        Func<ModelConfig, ModelConfig>? mutate = null, bool? gqaGather = null, int decodeRowsFrom = int.MaxValue, int decodeRows = 1, bool? pleDevice = null, int chunkRows = 0, CudaQwen3MoeHybridTransformerModel.Q4Mutant mutant = CudaQwen3MoeHybridTransformerModel.Q4Mutant.None, int prefillSub = 0)
    {
        // #2239: pleDevice true/false pins the device n-gram branch (it is mapped at LOAD and used per forward) for this model; null follows DOTLLM_CUDA_Q4E_PLE_DEVICE.
        bool priorPle = CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled;
        if (pleDevice is { } pd) CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = pd;
        try { return ScoreCudaCore(ptx, file, maxChunks, sub, ctx, out cpuLayers, out streamed, mutate, gqaGather, decodeRowsFrom, decodeRows, chunkRows, mutant, prefillSub); }
        finally { CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = priorPle; }
    }

    private Qwen4Exp35BRealModelTests.KlScore ScoreCudaCore(string ptx, string file, int maxChunks, int sub, int ctx, out int cpuLayers, out long streamed,
        Func<ModelConfig, ModelConfig>? mutate, bool? gqaGather, int decodeRowsFrom, int decodeRows, int chunkRows, CudaQwen3MoeHybridTransformerModel.Q4Mutant mutant, int prefillSub)
    {
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        if (mutate is not null) cfg = mutate(cfg);
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = ctx, Log = output.WriteLine });
        using var cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
        output.WriteLine($"placement: {cuda.MoeOffloadSummary ?? "all experts resident"}");
        CudaMoeSplitWarmup.Calibrate(cuda, cfg.VocabSize, 256, output);   // #2531: the first forwards after load plan a different split (frozen calibration); do not score them
        cuda.Q4QsaGqaOverride = gqaGather;
        cuda.Q4Mutation = mutant;
        if (chunkRows > 0) cuda.Q4ChunkRows = chunkRows;   // #2292: 0 = the automatic chunk
        output.WriteLine($"prefill chunk: {(chunkRows > 0 ? chunkRows + " (pinned)" : "automatic")}");
        IKvCache? kv = null;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var s = Qwen4Exp35BRealModelTests.Score((ids, at) =>
        {
            if (at == 0) kv = cuda.CreateKvCache(ctx);
            // #2292: the unscored first half of a prefillSub run goes through big forwards that return only the last row's logits (a 2048-row all-logits buffer is 2 GB of managed memory here).
            if (prefillSub > 0 && at + ids.Length <= ctx / 2)
            {
                using var big = cuda.Forward(ids, Enumerable.Range(at, ids.Length).ToArray(), -1, kv, lastTokenLogitsOnly: true);
                return Array.Empty<float>();
            }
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
        }, cfg.VocabSize, file, maxChunks, sub, prefillSub);
        output.WriteLine($"CUDA vs llama.cpp CPU [{file}]: mean KL {s.MeanKl:E3} max {s.MaxKl:E3} top-1 {s.Top1:P1} over {s.N} positions ({sw.Elapsed.TotalSeconds:F0}s); " +
                         $"CPU-leg experts {cuda.CpuMoeExpertsComputed}, streamed {cuda.CpuMoeExpertsStreamed}");
        cpuLayers = cuda.CpuMoeLayers; streamed = cuda.CpuMoeExpertsStreamed;
        return s;
    }

    /// <summary>
    /// #2292 step 3: prints which kernel ran each multi-row expert projection (<c>EXPERT-PATHS ...</c>, the code-path proof the framework scripts parse) and, unless
    /// <c>DOTLLM_CUDA_MOE_MMQ=0</c> or the device cannot load the kernel, asserts that no Q4_K / Q5_K / Q6_K / IQ4_XS routed or Q8_0 shared expert projection took the widen fallback.
    /// </summary>
    internal static void AssertExpertCoverage(ITestOutputHelper output, long[] since)
    {
        // Counts since the test began (the counters are process-wide; an earlier test's widen arm must not fail this one).
        output.WriteLine($"EXPERT-PATHS mmq={(CudaKernels.DisableMoeMmq ? "off" : "on")} {CudaMoeFfn.ProjectionSummary(since)}");
        if (CudaKernels.DisableMoeMmq) return;
        // Q8_0: the shared expert of every layer (#2292), routed through the same in-place kernel.
        foreach (var qt in new[] { QuantizationType.Q4_K, QuantizationType.Q5_K, QuantizationType.Q6_K, QuantizationType.IQ4_XS, QuantizationType.Q8_0 })
        {
            long widen = CudaMoeFfn.ProjectionCount(qt, CudaMoeFfn.ProjectionPath.Widen, since);
            long inPlace = CudaMoeFfn.ProjectionCount(qt, CudaMoeFfn.ProjectionPath.InPlace, since);
            if (widen > 0 && inPlace == 0) Skip.If(true, $"{qt} experts took the widen fallback and never the MMQ: kernel not loadable on this device?");
            Assert.True(widen == 0, $"{widen} {qt} expert projections took the dequant-to-F32 widen fallback ({inPlace} ran in place)");
        }
    }

    /// <summary>Every wiki-c256 chunk (8 x 256 tokens, second halves scored).</summary>
    [SkippableFact]
    public void Cuda_Kl_VsLlamaCppCpu_IsWithinTheModelsNoiseFloor()
    {
        SkipUnlessReady("wiki-c256.kld", out string ptx);
        var paths0 = CudaMoeFfn.ProjectionSnapshot();
        var s = ScoreCuda(ptx, "wiki-c256.kld", int.MaxValue, 32, 256);
        AssertExpertCoverage(output, paths0);
        Assert.True(s.MeanKl < CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl, $"mean KL {s.MeanKl:E3} above {CudaGateFactor} x the noise floor");
        Assert.True(s.Top1 > 0.9, $"top-1 {s.Top1:P1} too low");
    }

    /// <summary>
    /// #2292 step 3: every wiki-c256 chunk fed in ONE 256-row forward, so most routed experts get several rows and take the in-place expert MMQ (in the 32-row test above
    /// 256 assignments over 256 experts leave most experts one row, which stays on the GEMV). Prints the expert-path counts; same gate. (#2326 adds a near-identical
    /// prefetch arm; when both land they can merge.)
    /// </summary>
    [SkippableFact]
    public void Cuda_Kl_C256_In256RowCalls_ExpertMmq_IsWithinTheGate()
    {
        SkipUnlessReady("wiki-c256.kld", out string ptx);
        var paths0 = CudaMoeFfn.ProjectionSnapshot();
        var s = ScoreCuda(ptx, "wiki-c256.kld", int.MaxValue, 256, 256, out int cpuLayers, out long streamed);
        double gate = CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl;
        output.WriteLine($"KL-C256-256ROW: {s.MeanKl:E4} (top-1 {s.Top1:P2}); gate {gate:E4}; CPU layers {cpuLayers}, experts streamed {streamed}");
        AssertExpertCoverage(output, paths0);
        Assert.True(s.MeanKl < gate, $"mean KL {s.MeanKl:E3} above the gate");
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

    /// <summary>Extra 2048-row prefills allowed for the frozen split to finish calibrating before the repeat is compared (#2270).</summary>
    private const int MaxCalibrationForwards = 6;

    /// <summary>
    /// #2292 / #2270: a 2048-row prefill, three times in one model (DOTLLM_CUDA_MOE_SPLIT selects the split mode): pp tok/s per run, the per-stage breakdown of
    /// the last run (where a 2048-row forward spends its time), and whether runs 2 and 3 (the second and third call of the same prompt) give bit-identical logits.
    /// Last-row logits only, as the engine and llama-bench ask for (the all-rows head is <see cref="CudaQwen4Exp35BPrefillTests.Prefill2048_AllRows_IsReported"/>). Speed is printed, not gated; it asserts that
    /// the repeat is identical when the mode is fixed or frozen, that the chunk held still between the compared runs, that experts were streamed, and that no forward allocated (#2292).
    /// </summary>
    [SkippableFact]
    public void Pp2048_Profile_And_Repeat()
    {
        SkipUnlessReady("wiki-c256.kld", out string ptx);
        var paths0 = CudaMoeFfn.ProjectionSnapshot();
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = 4096, Log = output.WriteLine });
        using var cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
        output.WriteLine($"placement: {cuda.MoeOffloadSummary ?? "all experts resident"}; split mode {MoeSplitCostModel.ModeByDefault}");
        // #2270: DOTLLM_TEST_GREEDY_REQUEST=1 marks the forwards as a greedy deterministic request (what TextGenerator does at temperature 0), DOTLLM_TEST_GREEDY_REQUEST=0 as a sampled one.
        string? greedyReq = Environment.GetEnvironmentVariable("DOTLLM_TEST_GREEDY_REQUEST");
        if (greedyReq is not null) cuda.SetRequestDeterminism(greedyReq == "1");
        bool greedyDet = cuda.GreedyDeterministicRequest;
        const int T = 2048;
        var ids = Enumerable.Range(0, T).Select(i => (1000 + 37 * i + (i * i) % 911) % (cfg.VocabSize - 1)).ToArray();
        var pos = Enumerable.Range(0, T).ToArray();
        var last = new List<float[]>();
        var chunks = new List<int>();
        Dictionary<string, double>? prof = null;
        long mask0 = CudaMoeExpertStream.MaskCalls, maskNp0 = CudaMoeExpertStream.MaskNonPrefixCalls;
        for (int run = 0; run < 3; run++)
        {
            // Frozen repeats within a process only once EVERY ring's cost model has frozen, and there is one ring (one calibration of 8 prefill-sized CPU legs) per bank layout:
            // the UD-Q4_K_M file has 3-4 layouts, and a layout with few CPU layers (8 IQ4_XS layers at DOTLLM_N_CPU_MOE=27) has no slack in one 2048-row forward (a leg with no CPU
            // part or under 32 assignments does not count). Run 0 is the calibration run, so the compared runs start after the calibration has finished; the loop is bounded, and
            // a model that never calibrates fails here, with the counts, instead of as 248319 differing logits.
            if (run == 1 && !greedyDet)   // a greedy deterministic request plans with constants: no calibration to wait for
            {
                int extra = 0;
                output.WriteLine($"calibration after run 0: {cuda.MoeSplitCalibrationStatus}");
                for (; extra < MaxCalibrationForwards && !cuda.MoeSplitCalibrated; extra++)
                {
                    using var warm = cuda.Forward(ids, pos, -1, cuda.CreateKvCache(4096), lastTokenLogitsOnly: true);
                    output.WriteLine($"calibration warm-up {extra + 1}: {cuda.MoeSplitCalibrationStatus}");
                }
                Assert.True(cuda.MoeSplitCalibrated, $"the frozen split did not finish calibrating in {1 + MaxCalibrationForwards} prefills (legs counted per ring: {cuda.MoeSplitCalibrationStatus}); a repeat cannot be compared");
            }
            var kv = cuda.CreateKvCache(4096);
            if (run == 2) { prof = new Dictionary<string, double>(); cuda.Q4StageProfile = prof; }
            var sw = System.Diagnostics.Stopwatch.StartNew();
            using var t = cuda.Forward(ids, pos, -1, kv, lastTokenLogitsOnly: true);
            double ms = sw.Elapsed.TotalMilliseconds;
            cuda.Q4StageProfile = null;
            chunks.Add(cuda.Q4AutoChunkChosen);
            last.Add(Q4eCudaRig.Row(t, t.Shape[0] - 1));
            output.WriteLine($"PP2048 run {run}: {ms:F0} ms = {T * 1000.0 / ms:F1} tok/s (profiled run {(run == 2 ? "yes, slower" : "no")}); CPU-leg experts {cuda.CpuMoeExpertsComputed}, streamed {cuda.CpuMoeExpertsStreamed}; chunk {cuda.Q4AutoChunkChosen}, step-downs {cuda.Q4ChunkStepDowns}, late allocations {cuda.Q4LateAllocations.Count}");
        }
        AssertExpertCoverage(output, paths0);
        // #2292 code-path proof parsed by the framework scripts: how many split layer calls planned a mask, and how many of those were not an id prefix.
        output.WriteLine($"MASK order {CudaMoeExpertStream.OrderByDefault} split calls {CudaMoeExpertStream.MaskCalls - mask0} non-prefix {CudaMoeExpertStream.MaskNonPrefixCalls - maskNp0}");
        Assert.Equal((0, 0L), cuda.Q4LateAllocations);
        Assert.Equal(chunks[1], chunks[2]);
        if (cuda.CpuMoeLayers > 0) Assert.True(cuda.CpuMoeExpertsStreamed > 0, "no expert was streamed, so the split mode was not exercised");
        double total = prof!.Values.Sum();
        foreach (var (k, v) in prof.OrderByDescending(p => p.Value))
            output.WriteLine($"  stage {k,-12} {v,9:F0} ms {100 * v / total,5:F1}%");
        int diff = 0; for (int i = 0; i < last[1].Length; i++) if (BitConverter.SingleToInt32Bits(last[1][i]) != BitConverter.SingleToInt32Bits(last[2][i])) diff++;
        output.WriteLine($"REPEAT run2 vs run3 last-row logits differing bits: {diff} of {last[1].Length}");
        // Compare this line between two processes: fixed must give the same hash, frozen only if both calibrated to the same split.
        output.WriteLine($"LOGITS sha256 {Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(last[2].AsSpan())))} split {MoeSplitCostModel.ModeByDefault} order {CudaMoeExpertStream.OrderByDefault} greedyRequest {greedyDet} chunk {chunks[2]}");
        if (MoeSplitCostModel.ModeByDefault != MoeSplitMode.Adaptive) Assert.Equal(0, diff);
    }

    /// <summary>
    /// #2292: the one arm that can see the chunk size. The c256 and 8k arms above feed 32 / 128-row calls, every forward below 512 rows, so chunk 512 vs 2048 never engages in them.
    /// Here the unscored first half of the 8192-token chunk (4096 tokens) is fed in forward calls of 2048 rows returning only the last row (a 2048-row all-logits buffer is 2 GB of managed memory), through 512-row chunks (4 per call), then
    /// through 2048-row chunks (pinned: the automatic choice depends on the free memory left after a long-context KV cache and may be smaller). Both must hold the gate; a different chunk is a
    /// different CPU/GPU expert split, so the two means are compared by the gate, not as a point (the noise band).
    /// </summary>
    [SkippableFact]
    public void Cuda_Kl_8kIn2048RowCalls_Chunk512_And_Chunk2048_BothWithinTheGate()
    {
        SkipUnlessReady("wiki-c8192.kld", out string ptx);
        // #2357: a pinned chunk is refused, never shrunk, so on a 12 GB card the pinned 512 and 2048 arms only run with the experts placed by hand.
        // Without DOTLLM_N_CPU_MOE the automatic placement keeps room for the floor chunk only; a stated skip, not a pass (the automatic-chunk arm below covers the default).
        Skip.If(string.IsNullOrEmpty(Environment.GetEnvironmentVariable("DOTLLM_N_CPU_MOE")),
            "pinned 512 / 2048-row chunks are refused (never shrunk) on a 12 GB card unless the experts are placed by hand: set DOTLLM_N_CPU_MOE=31 (the default placement is covered by Cuda_Kl_8kIn2048RowCalls_AutomaticChunk_IsWithinTheGate)");
        var a = ScoreCuda(ptx, "wiki-c8192.kld", 1, 128, 8192, out _, out _, chunkRows: 512, prefillSub: 2048);
        var b = ScoreCuda(ptx, "wiki-c8192.kld", 1, 128, 8192, out _, out _, chunkRows: 2048, prefillSub: 2048);
        double gate = CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl;
        output.WriteLine($"KL-CHUNK 8k one forward: chunk 512 {a.MeanKl:E4} (top-1 {a.Top1:P2}) vs chunk 2048 {b.MeanKl:E4} (top-1 {b.Top1:P2}); gate {gate:E4}; delta {b.MeanKl - a.MeanKl:E2}");
        Assert.True(a.MeanKl < gate, $"chunk 512 arm {a.MeanKl:E3} above the gate");
        Assert.True(b.MeanKl < gate, $"chunk 2048 arm {b.MeanKl:E3} above the gate");
        Assert.True(b.Top1 > a.Top1 - 0.005, $"top-1 fell by more than 0.5 pt ({a.Top1:P2} -> {b.Top1:P2})");
    }

    /// <summary>#2292: the same 8k arm at the automatic chunk and placement, i.e. what a 12 GB card really runs (the two pinned arms above need <c>DOTLLM_N_CPU_MOE=31</c> there: a pinned chunk is refused, never shrunk).</summary>
    [SkippableFact]
    public void Cuda_Kl_8kIn2048RowCalls_AutomaticChunk_IsWithinTheGate()
    {
        SkipUnlessReady("wiki-c8192.kld", out string ptx);
        var paths0 = CudaMoeFfn.ProjectionSnapshot();
        var s = ScoreCuda(ptx, "wiki-c8192.kld", 1, 128, 8192, out _, out _, prefillSub: 2048);
        double gate = CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl;
        output.WriteLine($"KL-CHUNK 8k automatic chunk: {s.MeanKl:E4} (top-1 {s.Top1:P2}); gate {gate:E4}");
        AssertExpertCoverage(output, paths0);
        Assert.True(s.MeanKl < gate, $"mean KL {s.MeanKl:E3} above the gate");
    }

    /// <summary>Mean KL of the 8k arm through 512-row chunks, unmutated (framework RTX 3060, 31 CPU layers, 2026-12-09: 1.846e-2, top-1 94.3%); the mutant arm must beat 1.5x of it when it stays under the loose gate.</summary>
    private const double Kl8kChunkedBaseline = 1.85e-2;

    /// <summary>The chunk arm can fail: with every chunk after the first of a forward given shifted positions (a bug that exists only when a forward is chunked), the 2048-row-call 8k arm must score above the gate.</summary>
    [SkippableFact]
    public void Mutant_ChunkPositionShift_8kIn2048RowCalls_ScoresAboveTheGate()
    {
        SkipUnlessReady("wiki-c8192.kld", out string ptx);
        var m = ScoreCuda(ptx, "wiki-c8192.kld", 1, 128, 8192, out _, out _, chunkRows: 512, prefillSub: 2048, mutant: CudaQwen3MoeHybridTransformerModel.Q4Mutant.ChunkPositionShift);
        double gate = CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl;
        output.WriteLine($"MUTANT ChunkPositionShift, 8k in 2048-row calls through 512-row chunks: mean KL {m.MeanKl:E4} vs gate {gate:E4}");
        Assert.True(m.MeanKl > gate || m.MeanKl > 1.5 * Kl8kChunkedBaseline, $"the mutant scored {m.MeanKl:E3}, within 1.5x the unmutated arm ({Kl8kChunkedBaseline:E3}) and under the gate: the arm cannot see chunking");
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
    /// #2299 S1: 1-row decode at depth 4096 on the real model, F16 K/V (grouped F16 gather) against TurboQuant tq8 / tq4 with the scalar code-space gather (A) and the grouped one (B),
    /// ABBA blocks of 8 steps, median ms/token plus the split-submit "qsa" stage. One model instance per K/V format (the format is fixed at first use), so the F16-vs-TQ comparison is
    /// same process, not interleaved; the scalar-vs-grouped comparison is interleaved on one instance. Opt-in: <c>DOTLLM_Q4E_TQ_BENCH=1</c>.
    /// </summary>
    [SkippableFact]
    public void Cuda_TqDecodeGatherAb_AtDepth4096()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_Q4E_TQ_BENCH") == "1", "set DOTLLM_Q4E_TQ_BENCH=1 to run the TurboQuant decode A/B");
        SkipUnlessReady("wiki-c8192.kld", out string ptx);
        var r = Inkling2RealModelTests.LoadKlRef(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, "wiki-c8192.kld"))!;
        const int Ctx = 4352, Depth = 4096;
        double Med(List<double> x) { x.Sort(); return x[x.Count / 2]; }
        foreach (int bits in new[] { 0, 8, 4 })
        {
            using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
            var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
            var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = Ctx, Log = output.WriteLine });
            using var cuda = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
            output.WriteLine($"{(bits == 0 ? "F16" : "tq" + bits)} placement: {cuda.MoeOffloadSummary ?? "all experts resident"}");
            if (bits != 0) Assert.True(cuda.ConfigureKvStorageTurboQuant(new KvCacheConfig(KvCacheDType.TurboQuant, KvCacheDType.TurboQuant, TurboQuantBits: bits)));
            var kv = cuda.CreateKvCache(Ctx);
            int Tok(int p) => r.Tokens[(int)(((long)p * 7919 + p / r.NCtx) % r.Tokens.Length)];
            int at = 0;
            while (at < Depth - 40)
            {
                int n = Math.Min(512, Depth - 40 - at);
                using var t = cuda.Forward(Enumerable.Range(at, n).Select(Tok).ToArray(), Enumerable.Range(at, n).ToArray(), -1, kv, lastTokenLogitsOnly: true);
                at += n;
            }
            double Step() { var sw = System.Diagnostics.Stopwatch.StartNew(); using var t = cuda.Forward([Tok(at)], [at], -1, kv); at++; return sw.Elapsed.TotalMilliseconds; }
            double Qsa(bool? g) { cuda.Q4QsaGqaOverride = g; var prof = new Dictionary<string, double>(); cuda.Q4StageProfile = prof; for (int i = 0; i < 8; i++) Step(); cuda.Q4StageProfile = null; return prof["qsa"] / 8; }
            for (int i = 0; i < 6; i++) Step();
            if (bits == 0)
            {
                var f = new List<double>(); var q = new List<double>();
                cuda.Q4QsaGqaOverride = null;
                for (int i = 0; i < 48; i++) f.Add(Step());
                for (int i = 0; i < 4; i++) q.Add(Qsa(null));
                output.WriteLine($"TQ-DECODE F16 (grouped F16 gather) depth {Depth}: {Med(f):F2} ms/token ({1000 / Med(f):F2} tok/s), qsa stage {Med(q):F3} ms/token (n={f.Count})");
            }
            else
            {
                cuda.Q4QsaGqaOverride = false; for (int i = 0; i < 4; i++) Step();
                cuda.Q4QsaGqaOverride = true; for (int i = 0; i < 4; i++) Step();
                var a = new List<double>(); var b = new List<double>(); var qa = new List<double>(); var qb = new List<double>();
                for (int round = 0; round < 6; round++)
                    foreach (bool grouped in round % 2 == 0 ? new[] { false, true, true, false } : new[] { true, false, false, true })
                    {
                        cuda.Q4QsaGqaOverride = grouped;
                        for (int i = 0; i < 8; i++) (grouped ? b : a).Add(Step());
                    }
                for (int round = 0; round < 3; round++)
                    foreach (bool grouped in round % 2 == 0 ? new[] { false, true, true, false } : new[] { true, false, false, true })
                        (grouped ? qb : qa).Add(Qsa(grouped));
                output.WriteLine($"TQ-DECODE tq{bits} depth {Depth}: scalar {Med(a):F2} ms/token ({1000 / Med(a):F2} tok/s), grouped {Med(b):F2} ms/token ({1000 / Med(b):F2} tok/s), ratio {Med(b) / Med(a):F3}; qsa stage scalar {Med(qa):F3} vs grouped {Med(qb):F3} ms/token (n={a.Count}+{b.Count})");
                Assert.True(cuda.Q4eGqaTqLaunches > 0);
            }
            cuda.Q4QsaGqaOverride = null;
        }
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
