using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Load-time cost of the DoRA norm pass on a REAL multi-GB GGUF (#2171). Opt-in: set <c>DOTLLM_DORA_NORMPASS_GGUF</c> to a dense GGUF path (a measurement, not a
/// gate: it asserts only that the pass ran and what it stored). The adapter is synthetic (rank <c>DOTLLM_DORA_RANK</c>, default 16, every q/k/v/o/gate/up/down
/// site of every layer, magnitudes at 0.5-2x the row norm), since only the cost of streaming the real quantized weights is being measured.
/// </summary>
public sealed class DoraLoraRealGgufNormPassTests
{
    private readonly ITestOutputHelper _output;
    public DoraLoraRealGgufNormPassTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public unsafe void NormPass_OnARealGguf_ReportsTimeAndBytes()
    {
        string? path = Environment.GetEnvironmentVariable("DOTLLM_DORA_NORMPASS_GGUF");
        if (string.IsNullOrEmpty(path) || !File.Exists(path)) return;   // opt-in measurement
        if (TestModelSizeCap.CheckPath(path) is { } overCap) { _output.WriteLine(overCap); return; }   // #2450: [Fact], so it cannot report Skip; the cap summary counts it
        int rank = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_DORA_RANK"), out int r) ? r : 16;

        using var gguf = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var threading = Environment.GetEnvironmentVariable("DOTLLM_DORA_SERIAL") == "1" ? ThreadingConfig.SingleThreaded : ThreadingConfig.Auto;
        using var model = TransformerModel.LoadFromGguf(gguf, cfg, threading);

        int q = cfg.NumAttentionHeads * cfg.HeadDim, kv = cfg.NumKvHeads * cfg.HeadDim, h = cfg.HiddenSize, f = cfg.IntermediateSize;
        (string, int Out, int In)[] sites = [("q_proj", q, h), ("k_proj", kv, h), ("v_proj", kv, h), ("o_proj", h, q), ("gate_proj", f, h), ("up_proj", f, h), ("down_proj", h, f)];
        var rng = new Random(5);
        using var adapter = new LoraAdapter("dora-bench", rank, 2f * rank, sites.Select(s => s.Item1).ToArray());
        long adapterBytes = 0;
        for (int l = 0; l < cfg.NumLayers; l++)
            foreach (var (name, o, i) in sites)
            {
                nint a = LoraAdapter.AllocAligned((long)o * rank), b = LoraAdapter.AllocAligned((long)rank * i), m = LoraAdapter.AllocAligned(o);
                for (long k = 0; k < (long)o * rank; k++) ((float*)a)[k] = (float)(rng.NextDouble() - 0.5) * 0.1f;
                for (long k = 0; k < (long)rank * i; k++) ((float*)b)[k] = (float)(rng.NextDouble() - 0.5) * 0.02f;
                for (int k = 0; k < o; k++) ((float*)m)[k] = (float)(0.5 + 1.5 * rng.NextDouble());   // ~row norms of a trained model are O(1) here; only the cost matters
                adapter.AddLayerWeights(l, name, new LoraLayerWeights(a, b, i, o, MagnitudeHandle: m));
                adapterBytes += ((long)o * rank + (long)rank * i + o) * 4;
            }

        // Admission runs the pass; the first forward pays it.
        int[] tok = [1, 2, 3, 4];
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        using (ITensor _ = model.Forward(tok, [0, 1, 2, 3], -1, null, adapter)) { }
        double firstForwardMs = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        var s = model.LastDoraNormPass;
        t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        using (ITensor _ = model.Forward(tok, [0, 1, 2, 3], -1, null, adapter)) { }
        double secondForwardMs = System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;

        _output.WriteLine($"{Path.GetFileName(path)} ({new FileInfo(path).Length / 1e9:F2} GB), layers={cfg.NumLayers}, rank={rank}, threads={(threading.Equals(ThreadingConfig.SingleThreaded) ? 1 : Environment.ProcessorCount)}");
        _output.WriteLine($"norm pass: {s.Milliseconds:F0} ms; weight elements streamed {s.WeightElements:N0}; g stored {s.StoredBytes:N0} B (F16); adapter factors+magnitude {adapterBytes:N0} B");
        _output.WriteLine($"first forward (incl. pass) {firstForwardMs:F0} ms, second forward {secondForwardMs:F0} ms");
        Assert.True(s.StoredBytes > 0);
    }
}
