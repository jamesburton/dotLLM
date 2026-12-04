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
/// Qwen4-35B-A3B (unsloth UD-Q4_K_M, two shards) against llama.cpp master's CPU (<c>-dev none</c>) on identical token ids (#2229): KL and top-1 on
/// a <c>llama-perplexity --kl-divergence-base</c> file (same format the Inkling-2 tests read). Heavy: maps a 35 GB model; skipped when the model or the oracle file is missing.
/// Oracle files: <c>~/.dotllm/test-cache/token-oracles/qwen4-35b/</c> (<c>wiki-c256.kld</c>: 8 chunks of 256 from wikitext-2 test, <c>-fa off -dev none</c>).
/// </summary>
public sealed class Qwen4Exp35BRealModelTests
{
    private readonly ITestOutputHelper _output;
    public Qwen4Exp35BRealModelTests(ITestOutputHelper output) => _output = output;

    internal static string? FindGguf()
    {
        string? env = Environment.GetEnvironmentVariable("DOTLLM_QWEN4_35B_GGUF");
        if (!string.IsNullOrEmpty(env) && File.Exists(env)) return env;
        string hub = Environment.GetEnvironmentVariable("HF_HUB_CACHE")
            ?? Path.Combine(Environment.GetEnvironmentVariable("HF_HOME") is { Length: > 0 } h ? h : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache", "huggingface"), "hub");
        string snaps = Path.Combine(hub, "models--unsloth--Qwen4-35B-A3B-GGUF", "snapshots");
        if (!Directory.Exists(snaps)) return null;
        foreach (var d in Directory.GetDirectories(snaps))
        {
            // A split set is opened through its snapshot-named first shard: the siblings are found by name, so the snapshot (symlink) path is the one to hand over.
            string p = Path.Combine(d, "UD-Q4_K_M", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
            if (File.Exists(p)) return p;
        }
        return null;
    }

    private static string OracleDir => Environment.GetEnvironmentVariable("DOTLLM_QWEN4_35B_ORACLE_DIR")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "test-cache", "token-oracles", "qwen4-35b");

    private static unsafe float[] Rows(ITensor t, int rows, int vocab)
    {
        var a = new float[rows * vocab];
        new ReadOnlySpan<float>((void*)t.DataPointer, a.Length).CopyTo(a);
        return a;
    }

    /// <summary>Scores <paramref name="forward"/> (ids, first position -> logits of every row) against the oracle; returns KL stats and the top-1 id of every scored position.</summary>
    private (double MeanKl, double MaxKl, double Top1, int N, int[] Argmax) Score(Func<int[], int, float[]> forward, int vocab, string file, int maxChunks)
    {
        var r = Inkling2RealModelTests.LoadKlRef(Path.Combine(OracleDir, file))!;
        int first = r.NCtx / 2, nScored = r.NCtx - 1 - first;
        double sum = 0, max = 0; int top = 0, n = 0;
        var argmax = new List<int>();
        for (int chunk = 0; chunk < Math.Min(r.NChunk, maxChunks); chunk++)
        {
            var baseRows = Inkling2RealModelTests.ReadChunk(r, chunk);
            var ids = r.Tokens.AsSpan(chunk * r.NCtx, r.NCtx).ToArray();
            var got = new float[r.NCtx * vocab];
            for (int at = 0; at < r.NCtx; at += 32)
            {
                int len = Math.Min(32, r.NCtx - at);
                forward(ids.AsSpan(at, len).ToArray(), at).AsSpan(0, len * vocab).CopyTo(got.AsSpan(at * vocab));
            }
            for (int i = 0; i < nScored; i++)
            {
                var row = got.AsSpan((first + i) * vocab, vocab);
                var (kl, same) = Inkling2RealModelTests.Kl(baseRows[i], row);
                sum += kl; max = Math.Max(max, kl); if (same) top++; n++;
                if (Environment.GetEnvironmentVariable("DOTLLM_Q4E_KL_TRACE") == "1") _output.WriteLine($"  chunk {chunk} pos {first + i}: KL {kl:E2} same={same}");
                int a = 0; for (int v = 1; v < vocab; v++) if (row[v] > row[a]) a = v;
                argmax.Add(a);
            }
        }
        return (sum / n, max, (double)top / n, n, argmax.ToArray());
    }

    [SkippableFact]
    public void Cpu_KlAndTop1_VsLlamaCppCpu()
    {
        string? gguf = FindGguf();
        Skip.If(gguf is null, "Qwen4-35B-A3B UD-Q4_K_M not in the HF cache");
        Skip.IfNot(File.Exists(Path.Combine(OracleDir, "wiki-c256.kld")), "oracle wiki-c256.kld missing");
        var (model, file, cfg) = ModelLoader.LoadFromGguf(gguf!);
        using (file) using (model)
        {
            var q = (Qwen4ExpTransformerModel)model;
            int chunkNo = 0;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var s = Score((ids, at) =>
            {
                if (at == 0) { q.ResetSequenceState(); chunkNo++; }
                using var t = q.Forward(ids, Enumerable.Range(at, ids.Length).ToArray(), -1);
                return Rows(t, ids.Length, cfg.VocabSize);
            }, cfg.VocabSize, "wiki-c256.kld", int.MaxValue);
            _output.WriteLine($"CPU vs llama.cpp CPU: mean KL {s.MeanKl:E3} max {s.MaxKl:E3} top-1 {s.Top1:P1} over {s.N} positions ({chunkNo} chunks, {sw.Elapsed.TotalSeconds:F0}s)");
            File.WriteAllLines(Path.Combine(OracleDir, "wiki-c256.cpu-argmax.txt"), s.Argmax.Select(a => a.ToString()));
            Assert.True(s.MeanKl < 4e-2, $"mean KL {s.MeanKl:E3} too high"); // flat in position, noisy by chunk (0.015-0.047): the IQ4_XS-expert mix + Q8 activations floor, not structure
            Assert.True(s.Top1 > 0.9, $"top-1 {s.Top1:P1} too low");
        }
    }

    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Vulkan_KlAndTop1_VsLlamaCpp_AndVsDotLlmCpu()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock (see AGENTS.md)");
        string? gguf = FindGguf();
        Skip.If(gguf is null, "Qwen4-35B-A3B UD-Q4_K_M not in the HF cache");
        Skip.IfNot(File.Exists(Path.Combine(OracleDir, "wiki-c256.kld")), "oracle wiki-c256.kld missing");
        Skip.IfNot(VulkanDevice.IsAvailable(), "no Vulkan device");
        string spvDir = Path.Combine(AppContext.BaseDirectory, "spv");
        using var file = GgufFile.Open(gguf!);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        using var device = VulkanDevice.Create();
        using var vk = VulkanQwen4ExpTransformerModel.BuildFromGguf(device, file, cfg, spvDir);
        Assert.True(vk.TrySetAllRowLogitsLimit(32), "all-row logits of a 32-row sub-chunk");
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var s = Score((ids, at) =>
        {
            if (at == 0) vk.ResetSequenceState();
            using var t = vk.Forward(ids, Enumerable.Range(at, ids.Length).ToArray(), -1);
            return Rows(t, ids.Length, cfg.VocabSize);
        }, cfg.VocabSize, "wiki-c256.kld", int.MaxValue);
        _output.WriteLine($"Vulkan vs llama.cpp CPU: mean KL {s.MeanKl:E3} max {s.MaxKl:E3} top-1 {s.Top1:P1} over {s.N} positions ({sw.Elapsed.TotalSeconds:F0}s)");
        string cpuFile = Path.Combine(OracleDir, "wiki-c256.cpu-argmax.txt");
        if (File.Exists(cpuFile))
        {
            var cpu = File.ReadAllLines(cpuFile).Select(int.Parse).ToArray();
            int agree = 0; for (int i = 0; i < Math.Min(cpu.Length, s.Argmax.Length); i++) if (cpu[i] == s.Argmax[i]) agree++;
            _output.WriteLine($"Vulkan vs dotLLM CPU top-1 agreement on identical ids: {agree}/{s.Argmax.Length} = {(double)agree / s.Argmax.Length:P1}");
            Assert.True((double)agree / s.Argmax.Length > 0.9);
        }
        Assert.True(s.MeanKl < 3e-2, $"mean KL {s.MeanKl:E3} too high");
        Assert.True(s.Top1 > 0.9, $"top-1 {s.Top1:P1} too low");
    }
}
