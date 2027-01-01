using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// A real Qwen3.5 / 3.6-family MoE checkpoint larger than 12 GB on the CUDA hybrid host with routed experts on the CPU leg (#2261): Hcompany Holo4-35B-A3B Q4_K_M
/// (<c>qwen35moe</c>, 21.3 GB; 256 experts top-8, 40 layers, a Q4_K / Q6_K mix). Env: <c>DOTLLM_HOLO4_35B_GGUF</c> (default: the dotLLM model store), and the llama.cpp
/// CPU oracle (<c>llama-perplexity -dev none --kl-divergence-base</c>, <c>wiki-c256.kld</c>) in <c>DOTLLM_QWEN4_35B_ORACLE_DIR</c> (the Qwen4 oracle reader is shared).
/// The KL gate is a multiple of what llama.cpp's OWN CUDA run (same <c>--n-cpu-moe</c> split) scores against that oracle: the engines differ in arithmetic by
/// design, so the floor is measured, not assumed (see the PR).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen35MoeRealModelTests(ITestOutputHelper output)
{
    internal static string? FindGguf()
    {
        string? env = TestModelSizeCap.EnvPath("DOTLLM_HOLO4_35B_GGUF");
        if (!string.IsNullOrEmpty(env)) return File.Exists(env) ? TestModelSizeCap.Gate(env) : null;   // #2450
        string p = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "models", "Hcompany", "Holo4-35B-A3B-GGUF", "q4_k_m.gguf");
        return File.Exists(p) ? TestModelSizeCap.Gate(p) : null;
    }

    private static void SkipUnlessReady(string oracle, out string ptx)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock (see AGENTS.md)");
        Q4eCudaEnv.SkipUnlessReady(out ptx);
        Skip.If(FindGguf() is null, "Holo4-35B-A3B Q4_K_M not found (DOTLLM_HOLO4_35B_GGUF)");
        if (oracle.Length > 0) Skip.IfNot(File.Exists(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, oracle)), $"oracle {oracle} missing");
    }

    private CudaQwen3MoeHybridTransformerModel Load(GgufFile gguf, string ptx, int nCpuMoe, int ctx, out ModelConfig cfg)
    {
        cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = ctx, Log = output.WriteLine, CpuMoeLayers = nCpuMoe < 0 ? 0 : nCpuMoe });
        var cuda = CudaQwen3MoeHybridTransformerModel.LoadFromGguf(gguf, cfg, 0, ptx, offload);
        output.WriteLine($"placement: {cuda.MoeOffloadSummary ?? "all experts resident"}");
        return cuda;
    }

    private static long FreeBytes() { CudaDriverApi.cuMemGetInfo_v2(out nuint free, out _).ThrowOnError(); return (long)free; }

    /// <summary>KL against the llama.cpp CPU oracle with <paramref name="nCpuMoe"/> layers' experts on the CPU (-1 = auto).</summary>
    [SkippableTheory]
    [InlineData(-1)]
    public void Cuda_Kl_VsLlamaCppCpu(int nCpuMoe) => KlVsOracle(nCpuMoe);

    /// <summary>The same KL with a forced split: 24 layers (the plan's auto choice is 23) and every layer on the CPU (<c>--cpu-moe</c>).</summary>
    [SkippableTheory]
    [InlineData(24)]
    [InlineData(40)]
    public void Cuda_Kl_VsLlamaCppCpu_ForcedSplit(int nCpuMoe) => KlVsOracle(nCpuMoe);

    private void KlVsOracle(int nCpuMoe)
    {
        SkipUnlessReady("wiki-c256.kld", out string ptx);
        using var gguf = GgufFile.Open(FindGguf()!);
        using var cuda = Load(gguf, ptx, nCpuMoe, 256, out var cfg);
        CudaMoeSplitWarmup.Calibrate(cuda, cfg.VocabSize, 256, output);   // #2531
        var kv = cuda.CreateKvCache(256);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var s = Qwen4Exp35BRealModelTests.Score((ids, at) =>
        {
            using var t = cuda.Forward(ids, Enumerable.Range(at, ids.Length).ToArray(), -1, kv);
            var a = new float[(long)ids.Length * cfg.VocabSize];
            new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
            return a;
        }, cfg.VocabSize, "wiki-c256.kld", int.MaxValue, 128);
        output.WriteLine($"KL[n-cpu-moe {(nCpuMoe < 0 ? "auto" : nCpuMoe.ToString())}, CPU layers {cuda.CpuMoeLayers}] vs llama.cpp CPU: mean {s.MeanKl:E4} max {s.MaxKl:E3} top-1 {s.Top1:P2} over {s.N} positions " +
                         $"({sw.Elapsed.TotalSeconds:F0}s); CPU-leg experts {cuda.CpuMoeExpertsComputed}, streamed {cuda.CpuMoeExpertsStreamed}");
        double gate = double.TryParse(Environment.GetEnvironmentVariable("DOTLLM_HOLO4_KL_GATE"), out double g) ? g : 0.1;
        Assert.True(s.MeanKl < gate, $"mean KL {s.MeanKl:E3} above the gate {gate:E2}");
        Assert.True(s.Top1 > 0.8, $"top-1 {s.Top1:P1} too low");
    }

    /// <summary>
    /// #2292, a second MoE model for the expert-MMQ default: Holo4-35B-A3B (Q4_K / Q6_K mix) has no llama.cpp oracle on the CUDA box, so the perturbation of the int8 expert
    /// MMQ is measured PAIRED, in one process on one model: the same wikitext windows through the same weights with <c>DisableMoeMmq</c> off and on, split pinned to the constants
    /// model so the two runs differ only in the expert GEMM. Reports mean KL(widen || mmq), max, top-1 agreement; asserts a repeat of the widen arm is bit-identical (the control
    /// can disagree: it would if the split moved) and that the MMQ arm stays within 0.0389 of the widen arm, the same size of budget the Qwen4 oracle gate gives.
    /// </summary>
    [SkippableFact]
    public void Cuda_ExpertMmq_PairedKl_VsWiden()
    {
        // Opt-in (DOTLLM_HOLO4_PAIRED_KL=1). The earlier repeat-control failure was recurrent state carried between passes (#2531); each pass now resets first and a warm-up pass runs before the compared ones.
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_HOLO4_PAIRED_KL") == "1", "opt-in probe (DOTLLM_HOLO4_PAIRED_KL=1)");
        SkipUnlessReady("", out string ptx);
        var priorMode = MoeSplitCostModel.ModeByDefault;
        bool priorMmq = CudaKernels.DisableMoeMmq;
        MoeSplitCostModel.ModeByDefault = MoeSplitMode.Fixed;
        try
        {
            using var gguf = GgufFile.Open(FindGguf()!);
            string corpus = Environment.GetEnvironmentVariable("DOTLLM_WIKITEXT_LF")
                ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "corpora", "wikitext-2-raw", "wiki.test.lf.raw");
            Skip.IfNot(File.Exists(corpus), $"wikitext LF corpus not found at {corpus} (DOTLLM_WIKITEXT_LF)");
            const int W = 256, Windows = 3;
            var tokenizer = GgufTokenizerFactory.Load(gguf.Metadata);
            string text = File.ReadAllText(corpus);
            int[] all = tokenizer.Encode(text[..Math.Min(text.Length, W * Windows * 8 + 4096)]);
            Assert.True(all.Length >= W * Windows, $"corpus too short: {all.Length} ids");
            using var cuda = Load(gguf, ptx, -1, W * Windows, out var cfg);
            int V = cfg.VocabSize;
            // One pass = all windows in order through ONE fresh KV cache (consecutive positions), like the oracle KL test: a hybrid model carries recurrent state, so a window is
            // only reproducible as part of its pass. Logits of the scored rows are kept per pass.
            const int Skip0 = 16;
            float[][] Pass(bool disableMmq)
            {
                CudaKernels.DisableMoeMmq = disableMmq;
                cuda.ResetSequenceState();   // #2531: explicit per-pass reset (a fresh KV cache alone used to keep the previous pass's recurrent state)
                var kv = cuda.CreateKvCache(W * Windows);
                var rows = new float[Windows][];
                for (int w = 0; w < Windows; w++)
                {
                    var ids = all[(w * W)..((w + 1) * W)];
                    using var t = cuda.Forward(ids, Enumerable.Range(w * W, W).ToArray(), -1, kv);
                    var a = new float[(long)(W - Skip0) * V];
                    new ReadOnlySpan<float>((void*)(t.DataPointer + (nint)((long)Skip0 * V * sizeof(float))), a.Length).CopyTo(a);
                    rows[w] = a;
                }
                return rows;
            }
            static int Diff(float[][] a, float[][] b) { int d = 0; for (int w = 0; w < a.Length; w++) for (int i = 0; i < a[w].Length; i++) if (BitConverter.SingleToInt32Bits(a[w][i]) != BitConverter.SingleToInt32Bits(b[w][i])) d++; return d; }
            _ = Pass(true);   // #2531 warm-up (first-touch of scratch, ring and expert pages); the split is Fixed, so there is no calibration round to wait for
            var widen = Pass(true);
            int widenRepeatDiff = Diff(widen, Pass(true));     // control: the same arm twice must be bit-identical (the split is pinned to constants)
            _ = Pass(false);
            var mmq = Pass(false);
            int mmqRepeatDiff = Diff(mmq, Pass(false));
            double klSum = 0, klMax = 0; long n = 0, top1 = 0;
            for (int w = 0; w < Windows; w++)
                for (int r = 0; r < W - Skip0; r++)
                {
                    var p = widen[w].AsSpan(r * V, V); var q = mmq[w].AsSpan(r * V, V);
                    double mp = double.MinValue, mq = double.MinValue; int ap = 0, aq = 0;
                    for (int i = 0; i < V; i++) { if (p[i] > mp) { mp = p[i]; ap = i; } if (q[i] > mq) { mq = q[i]; aq = i; } }
                    double zp = 0, zq = 0;
                    for (int i = 0; i < V; i++) { zp += Math.Exp(p[i] - mp); zq += Math.Exp(q[i] - mq); }
                    double lzp = Math.Log(zp) + mp, lzq = Math.Log(zq) + mq, kl = 0;
                    for (int i = 0; i < V; i++) { double lp = p[i] - lzp; if (lp > -30) kl += Math.Exp(lp) * (lp - (q[i] - lzq)); }
                    klSum += kl; klMax = Math.Max(klMax, kl); n++; if (ap == aq) top1++;
                }
            output.WriteLine($"PAIRED KL widen||mmq over {n} positions: mean {klSum / n:E4} max {klMax:E3} top-1 agree {(double)top1 / n:P2}; widen repeat differing logits {widenRepeatDiff}, mmq repeat differing logits {mmqRepeatDiff}");
            int repeatDiff = widenRepeatDiff + mmqRepeatDiff;
            Assert.Equal(0, repeatDiff);
            Assert.True(klSum / n < 0.0389, $"mean paired KL {klSum / n:E3} above 0.0389");
        }
        finally { MoeSplitCostModel.ModeByDefault = priorMode; CudaKernels.DisableMoeMmq = priorMmq; }
    }

    /// <summary>
    /// The plan's estimate of the device weights against what the upload really took (cuMemGetInfo before and after), then a 512-token prefill and decode steps against the
    /// plan's reserve. The estimate must not UNDER-count (auto would keep too much resident and the upload would overflow or spill).
    /// </summary>
    [SkippableFact]
    public void Auto_PlanEstimate_MatchesTheRealUpload_AndPrefillStaysInBudget()
    {
        SkipUnlessReady("", out string ptx);
        using var gguf = GgufFile.Open(FindGguf()!);
        using var cuda = Load(gguf, ptx, -1, 4096, out var cfg);
        var (planFree, planBytes) = cuda.PlannedDeviceBytes ?? throw new Xunit.Sdk.XunitException("no plan was made");
        long freeAfter = FreeBytes();
        long measured = planFree - freeAfter;
        output.WriteLine($"plan: free {planFree >> 20} MiB at planning, estimated device weights {planBytes >> 20} MiB; measured upload {measured >> 20} MiB (free after load {freeAfter >> 20} MiB); " +
                         $"estimate - measured = {(planBytes - measured) >> 20} MiB");
        Assert.True(cuda.CpuMoeLayers > 0, "a 21 GB checkpoint on a 12 GB card must have layers on the CPU");
        // Measured 2026-12-05 (RTX 3060, Holo4 Q4_K_M, 23 of 40 layers on the CPU): the upload took 210 MiB (2%) more than the estimate (the GDN state cache, the MoE scratch, the CUDA modules and
        // streams are not weights). That is what the plan's 512 MiB reserve is for: it may eat at most half of it, and the load must leave the reserve free.
        Assert.True(planBytes >= measured - (256L << 20), $"the estimate under-counts the upload by {(measured - planBytes) >> 20} MiB");
        Assert.True(freeAfter >= (512L << 20), $"the load left only {freeAfter >> 20} MiB free");
        var kv = cuda.CreateKvCache(4096);
        long afterKv = FreeBytes();
        int T = 512;
        var ids = Enumerable.Range(0, T).Select(i => 1000 + 37 * i % 20000).ToArray();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        using (cuda.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, kv, lastTokenLogitsOnly: true)) { }   // as the CLI / server prefill: all-row logits for 512 tokens at a 248k vocabulary are 508 MiB, which the plan does not reserve
        double prefillMs = sw.Elapsed.TotalMilliseconds;
        long afterPrefill = FreeBytes();
        sw.Restart();
        for (int s = 0; s < 8; s++) using (cuda.Forward([500 + s], [T + s], -1, kv, lastTokenLogitsOnly: true)) { }
        double decodeMs = sw.Elapsed.TotalMilliseconds / 8;
        long afterDecode = FreeBytes();
        output.WriteLine($"free MiB: after load {freeAfter >> 20}, after KV {afterKv >> 20}, after 512-token prefill {afterPrefill >> 20} ({prefillMs:F0} ms), after decode {afterDecode >> 20} ({decodeMs:F1} ms/token); " +
                         $"CPU-leg experts {cuda.CpuMoeExpertsComputed}, streamed {cuda.CpuMoeExpertsStreamed}");
        Assert.True(afterDecode > (64L << 20), "the run left less than 64 MiB free: the plan's reserve did not cover the prefill scratch");
        Assert.True(cuda.CpuMoeExpertsStreamed > 0, "no expert was streamed to the GPU over a 512-token prefill");
    }

    /// <summary>
    /// #2353: pp2048 full-attention Q/Gate split stage profile on the real qwen35moe model (set <c>DOTLLM_N_CPU_MOE=27</c> for a 12 GB card), per-head copies (A) against the
    /// one-launch split (B), same session, A B B A. Reported for the perf campaign, no gate; the stages synchronise, so read it for where the time goes.
    /// </summary>
    [SkippableFact]
    public void Cuda_QGateSplit_Pp2048StageProfile_AB_IsReported()
    {
        const int T = 2048;
        SkipUnlessReady("", out string ptx);
        using var gguf = GgufFile.Open(FindGguf()!);
        using var cuda = Load(gguf, ptx, -1, T + 64, out var cfg);
        int[] ids = Enumerable.Range(0, T).Select(i => 1000 + 37 * i % 20000).ToArray();
        int[] pos = Enumerable.Range(0, T).ToArray();
        var totals = new Dictionary<bool, List<Dictionary<string, double>>> { [false] = [], [true] = [] };
        bool prior = CudaQwen3MoeHybridTransformerModel.FullAttnQGateSplitPerHeadCopies;
        try
        {
            foreach (bool perHead in new[] { true, true, false, false, false, false, true, true })   // first of each arm is a warm-up, dropped below
            {
                CudaQwen3MoeHybridTransformerModel.FullAttnQGateSplitPerHeadCopies = perHead;
                using var kv = cuda.CreateKvCache(T + 64);
                var prof = new Dictionary<string, double>();
                cuda.Q4StageProfile = prof;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                using (cuda.Forward(ids, pos, -1, kv, lastTokenLogitsOnly: true)) { }
                cuda.Q4StageProfile = null;
                prof["wall"] = sw.Elapsed.TotalMilliseconds;
                totals[perHead].Add(prof);
            }
        }
        finally { CudaQwen3MoeHybridTransformerModel.FullAttnQGateSplitPerHeadCopies = prior; }
        foreach (bool perHead in new[] { true, false })
        {
            var runs = totals[perHead].Skip(1).ToList();
            output.WriteLine($"[{(perHead ? "A per-head cuMemcpyDtoDAsync" : "B one gather launch")}] {runs.Count} profiled runs, mean ms per pp{T}:");
            foreach (string k in runs.SelectMany(r => r.Keys).Distinct().Where(k => k.StartsWith("fa.", StringComparison.Ordinal) || k == "wall").OrderBy(k => k))
                output.WriteLine($"  {k,-10} {runs.Average(r => r.GetValueOrDefault(k)),9:F1}");
        }
        Assert.True(totals[false][^1].ContainsKey("fa.split"), "no fa.split stage was recorded: the qwen35moe full-attention body did not run");
    }
}
