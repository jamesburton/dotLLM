using System.Diagnostics;
using System.Runtime.InteropServices;
using DotLLM.Core.Lora;
using DotLLM.Cuda;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tests.Unit.Engine;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Opt-in A/B (<c>DOTLLM_LORA_BENCH=1</c>, GPU lock held): dense LoRA delta route (#2315), cuBLAS GEMV/GEMM against the fused row-independent kernel,
/// alternated rep by rep inside one process (same clocks), for adapter prefill at several row counts and adapter decode. Prints min / median / max in ms.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaLoraDeltaRouteBench(ITestOutputHelper output)
{
    private const int Reps = 5;

    [SkippableTheory]
    [InlineData("qwen3", false)]
    [InlineData("llama32", false)]
    public void PrefillAndDecode_CublasVsFused(string which, bool _)
    {
        Skip.If(Environment.GetEnvironmentVariable("DOTLLM_LORA_BENCH") != "1", "set DOTLLM_LORA_BENCH=1");
        string lib = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
        Skip.IfNot(NativeLibrary.TryLoad(lib, out nint h) && CudaDevice.IsAvailable(), "No CUDA GPU available");
        NativeLibrary.Free(h);
        string? path = which == "qwen3"
            ? TestFixtureResolver.ResolveFile("DOTLLM_QWEN3_4B_Q4_K_M_GGUF", "bartowski", "Qwen_Qwen3-4B-Instruct-2507-GGUF", "*Q4_K_M.gguf").Path
            : TestFixtureResolver.ResolveFile("DOTLLM_LLAMA32_3B_Q8_0_GGUF", "bartowski", "Llama-3.2-3B-Instruct-GGUF", "*Q8_0.gguf").Path;
        Skip.If(path is null, "model not found");
        string? ptx = new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx")) }
            .FirstOrDefault(d => Directory.Exists(d) && Directory.GetFiles(d, "*.ptx").Length > 0);
        Skip.If(ptx is null, "PTX not found");

        using var gguf = GgufFile.Open(path!);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = CudaTransformerModel.LoadFromGguf(gguf, config, 0, ptx!);
        using var adapter = SyntheticLoraAdapters.Dense(config, "bench", seed: 5, rank: 16, amp: 0.05f);
        var rng = new Random(1);
        int[] ids = Enumerable.Range(0, 2048).Select(_ => rng.Next(1000, 20000)).ToArray();
        saved = CudaTransformerModel.CublasLoraDelta; savedMax = CudaTransformerModel.FusedLoraDeltaMaxRows;
        try
        {
            using var kv = model.CreateKvCache(2304);
            foreach (int n in new[] { 8, 64, 512, 2048 })
            {
                int[] pos = Enumerable.Range(0, n).ToArray();
                var t = new List<double>[2] { new(), new() };
                for (int rep = -1; rep < Reps; rep++)   // rep -1 warms both routes
                    for (int arm = 0; arm < 2; arm++)
                    {
                        CudaTransformerModel.CublasLoraDelta = arm == 0;
                        CudaTransformerModel.FusedLoraDeltaMaxRows = int.MaxValue;   // the fused arm at every row count: that is what is being priced
                        kv.Rollback(0);
                        var sw = Stopwatch.StartNew();
                        using (model.Forward(ids.AsSpan(0, n), pos, -1, kv, adapter, null, true)) { }
                        if (rep >= 0) t[arm].Add(sw.Elapsed.TotalMilliseconds);
                    }
                Report($"{which} prefill n={n}", t, n);
            }
            {
                var t = new List<double>[2] { new(), new() };
                using var kv2 = model.CreateKvCache(512);
                using (model.Forward(ids.AsSpan(0, 64), Enumerable.Range(0, 64).ToArray(), -1, kv2, adapter, null, true)) { }
                for (int rep = -1; rep < Reps; rep++)
                    for (int arm = 0; arm < 2; arm++)
                    {
                        CudaTransformerModel.CublasLoraDelta = arm == 0;
                        CudaTransformerModel.FusedLoraDeltaMaxRows = int.MaxValue;   // the fused arm at every row count: that is what is being priced
                        kv2.Rollback(64);
                        var sw = Stopwatch.StartNew();
                        for (int i = 0; i < 32; i++) using (model.Forward([ids[i]], [64 + i], -1, kv2, adapter)) { }
                        if (rep >= 0) t[arm].Add(sw.Elapsed.TotalMilliseconds);
                    }
                Report($"{which} decode 32 tokens", t, 32);
            }
        }
        finally { CudaTransformerModel.CublasLoraDelta = saved; CudaTransformerModel.FusedLoraDeltaMaxRows = savedMax; }
    }

    private bool saved;
    private int savedMax;

    private void Report(string what, List<double>[] t, int tokens)
    {
        string F(List<double> l) { var s = l.OrderBy(x => x).ToList(); return $"{s[0]:F1}/{s[s.Count / 2]:F1}/{s[^1]:F1} ms ({tokens * 1000.0 / s[s.Count / 2]:F0} tok/s)"; }
        output.WriteLine($"BENCH {what}: cublas {F(t[0])}   fused {F(t[1])}   ratio fused/cublas (median) {t[1].OrderBy(x => x).ElementAt(t[1].Count / 2) / t[0].OrderBy(x => x).ElementAt(t[0].Count / 2):F2}");
    }
}
