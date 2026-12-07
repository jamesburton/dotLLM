using DotLLM.Core.Attention;
using DotLLM.Core.Moe;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2254: F16 vs Q8_0 K/V on the Qwen4-Exp CUDA host, on the real Qwen4-35B-A3B (UD-Q4_K_M, CPU-expert placement on a 12 GB card). Both arms run in ONE
/// process and one model load (<see cref="CudaQwen3MoeHybridTransformerModel.Q4eKvQ8"/> switches the format between sequences), so weights, placement and
/// clocks are shared. KL is against the llama.cpp CPU oracle (whose own cache is F16) with the Vulkan gate. <c>DOTLLM_Q4E_KV_SETS</c> (c256, 8k) narrows the sets.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen4Exp35BKvFormatTests(ITestOutputHelper output)
{
    private static void SkipUnlessReady(out string ptx)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1");
        Q4eCudaEnv.SkipUnlessReady(out ptx);
        Skip.If(Qwen4Exp35BRealModelTests.FindGguf() is null, "Qwen4-35B-A3B UD-Q4_K_M not in the model store");
    }

    private CudaQwen3MoeHybridTransformerModel Load(GgufFile gguf, string ptx, out DotLLM.Core.Models.ModelConfig cfg, int ctx)
    {
        cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = ctx, Log = output.WriteLine });
        var m = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, cfg, CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
        output.WriteLine($"placement: {m.MoeOffloadSummary ?? "all experts resident"}");
        return m;
    }

    [SkippableFact]
    public void Cuda_Kl_F16VsQ8_SameProcess_BothWithinTheGate()
    {
        SkipUnlessReady(out string ptx);
        var sets = (Environment.GetEnvironmentVariable("DOTLLM_Q4E_KV_SETS") ?? "c256,8k").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        using var cuda = Load(gguf, ptx, out var cfg, 8192);
        Skip.IfNot(cuda.Q8KvAvailableForTest, "no Q8_0 K/V kernels in qwen4exp.ptx");
        double gate = CudaQwen4Exp35BRealModelTests.CudaGateFactor * Qwen4Exp35BRealModelTests.NoiseFloorKl;
        var table = new List<string>();
        var failures = new List<string>();
        foreach (bool q8 in new[] { false, true })
        {
            cuda.Q4eKvQ8 = q8;
            string arm = q8 ? "q8_0" : "f16";
            foreach (string set in sets)
            {
                (string file, int chunks, int sub, int ctx) = set switch
                {
                    "c256" => ("wiki-c256.kld", int.MaxValue, 32, 256),
                    "8k" => ("wiki-c8192.kld", 1, 128, 8192),
                    _ => throw new ArgumentException($"unknown set {set}"),
                };
                if (!File.Exists(Path.Combine(Qwen4Exp35BRealModelTests.OracleDir, file))) { output.WriteLine($"{arm}/{set}: oracle {file} missing, skipped"); continue; }
                IKvCache? kv = null;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                var s = Qwen4Exp35BRealModelTests.Score((ids, at) =>
                {
                    if (at == 0) kv = cuda.CreateKvCache(ctx);
                    using var t = cuda.Forward(ids, Enumerable.Range(at, ids.Length).ToArray(), -1, kv);
                    var a = new float[(long)ids.Length * cfg.VocabSize];
                    new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
                    return a;
                }, cfg.VocabSize, file, chunks, sub);
                string line = $"| {arm} | {set} | {s.MeanKl:F5} | {s.MaxKl:F3} | {s.Top1:P2} | {s.N} | {cuda.KvBytesPerToken} | {sw.Elapsed.TotalSeconds:F0}s |";
                table.Add(line); output.WriteLine(line);
                if (s.MeanKl >= gate) failures.Add($"{arm}/{set}: mean KL {s.MeanKl:E3} >= gate {gate:E3}");
                if (s.Top1 <= 0.9) failures.Add($"{arm}/{set}: top-1 {s.Top1:P1}");
            }
        }
        output.WriteLine("| arm | set | mean KL | max KL | top-1 | n | K/V B/token | time |");
        foreach (var l in table) output.WriteLine(l);
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    /// <summary>
    /// Speed per K/V format in one process, arms interleaved (ABAB) so clock / thermal drift hits both: decode at depth 512 and 8K (single rows after a prefill of that
    /// depth), and pp512 (a 512-token prefill from position 0). Reported only; ranges over <c>DOTLLM_Q4E_KV_REPS</c> (default 3) repetitions. The 12 GB card runs
    /// the routed experts of most layers on the CPU, so absolute numbers are a functional host's, not a throughput claim: read the F16 / Q8_0 ratio.
    /// </summary>
    [SkippableFact]
    public void Cuda_Speed_F16VsQ8_IsReported()
    {
        SkipUnlessReady(out string ptx);
        int reps = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_Q4E_KV_REPS"), out int r) && r > 0 ? r : 3;
        using var gguf = GgufFile.Open(Qwen4Exp35BRealModelTests.FindGguf()!);
        using var cuda = Load(gguf, ptx, out var cfg, 8704);
        Skip.IfNot(cuda.Q8KvAvailableForTest, "no Q8_0 K/V kernels in qwen4exp.ptx");
        int V = cfg.VocabSize;
        int[] Ids(int n, int seed) { var rng = new Random(seed); return Enumerable.Range(0, n).Select(_ => rng.Next(1000, Math.Min(V, 50000))).ToArray(); }
        const int Steps = 24;
        var results = new Dictionary<string, List<double>>();
        void Add(string k, double v) { if (!results.TryGetValue(k, out var l)) results[k] = l = []; l.Add(v); }

        // Warm-up (JIT, cuBLAS handles, expert ring) in both formats.
        foreach (bool q8 in new[] { false, true })
        {
            cuda.Q4eKvQ8 = q8;
            var kvw = cuda.CreateKvCache(1024);
            using (cuda.Forward(Ids(512, 1), Enumerable.Range(0, 512).ToArray(), -1, kvw, true)) { }
            for (int s = 0; s < 4; s++) using (cuda.Forward([700 + s], [512 + s], -1, kvw)) { }
        }

        foreach (int depth in new[] { 512, 8192 })
        {
            var prompt = Ids(depth, 2);
            for (int rep = 0; rep < reps; rep++)
                foreach (bool q8 in rep % 2 == 0 ? new[] { false, true } : new[] { true, false })
                {
                    cuda.Q4eKvQ8 = q8;
                    string arm = q8 ? "q8_0" : "f16";
                    var kv = cuda.CreateKvCache(depth + 64);
                    using (cuda.Forward(prompt, Enumerable.Range(0, depth).ToArray(), -1, kv, true)) { }
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    for (int s = 0; s < Steps; s++) using (cuda.Forward([800 + s], [depth + s], -1, kv)) { }
                    Add($"decode@{depth} {arm} tok/s", Steps / sw.Elapsed.TotalSeconds);
                    if (depth == 512)
                    {
                        var kv2 = cuda.CreateKvCache(1024);
                        var sw2 = System.Diagnostics.Stopwatch.StartNew();
                        using (cuda.Forward(prompt, Enumerable.Range(0, depth).ToArray(), -1, kv2, true)) { }
                        Add($"pp512 {arm} tok/s", depth / sw2.Elapsed.TotalSeconds);
                    }
                }
        }
        foreach (var (k, l) in results.OrderBy(p => p.Key))
            output.WriteLine($"{k,-24} n={l.Count} min {l.Min():F2} median {l.OrderBy(x => x).ElementAt(l.Count / 2):F2} max {l.Max():F2}");
        cuda.Q4eKvQ8 = false; long f16 = cuda.KvBytesPerToken; cuda.Q4eKvQ8 = true; long q8b = cuda.KvBytesPerToken;
        output.WriteLine($"K/V bytes per token: f16 {f16}, q8_0 {q8b} ({100.0 * (f16 - q8b) / f16:F1}% fewer)");
        Assert.NotEmpty(results);
    }
}
