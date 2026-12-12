using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Engine;
using DotLLM.Engine.Samplers;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Tests.Unit.Engine;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Issue #2315: prompt-lookup verification (<see cref="SpeculativeDecoder.LookupAndVerify"/>) on the dense CUDA host must emit the
/// tokens plain one-token greedy decode emits, base and under a LoRA adapter, including after rejected drafts
/// (<c>CudaKvCache.Rollback</c>) and across the seqLen == 1 decode-graph steps that follow. Real GGUFs, resolved through
/// <see cref="TestFixtureResolver"/> (never copied). Q4_K_M: under 512 cached tokens verify and decode share kernels (#2085).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaLookupVerifyParityTests(ITestOutputHelper output) : IDisposable
{
    private const int K = 4, Generated = 48, TailSteps = 8, Rows = 8;
    private readonly bool _optIn = CudaTransformerModel.SpeculationOptIn;
    public void Dispose() => CudaTransformerModel.SpeculationOptIn = _optIn;

    private static string? Ptx()
    {
        foreach (var d in new[] { Path.Combine(AppContext.BaseDirectory, "ptx"), Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx") })
        {
            string full = Path.GetFullPath(d);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }

    private static bool Cuda()
    {
        string lib = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
        if (!NativeLibrary.TryLoad(lib, out nint h)) return false;
        NativeLibrary.Free(h);
        return CudaDevice.IsAvailable();
    }

    private static int ArgMaxLast(ITensor t, int vocab)
    {
        unsafe
        {
            var row = new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * vocab, vocab);
            int best = 0;
            for (int i = 1; i < row.Length; i++) if (row[i] > row[best]) best = i;
            return best;
        }
    }

    // Prompts the n-gram index finds matches in, and the model's own continuation then rejects some of: a repeated block (which a model
    // tends to loop, accepting everything), and segments that share a head but end differently, so the drafted ending is often wrong.
    private static readonly int[][] Prompts =
    [
        Enumerable.Range(0, 6).SelectMany(i => new[] { 1000 + i * 37, 374, 264, 1296, 315, 2000 + i * 53, 13 }).ToArray(),
        Pool(1), Pool(2), Pool(3),
    ];

    // Draws from a small pool of common ids, so n-grams recur but the continuation is the model's to choose.
    private static int[] Pool(int seed)
    {
        int[] pool = [9906, 11, 1403, 374, 264, 1296, 315, 279, 4113, 2077, 1887, 13, 323, 429, 311, 449, 1148, 358, 527, 304];
        var rng = new Random(seed);
        return Enumerable.Range(0, 60).Select(_ => pool[rng.Next(pool.Length)]).ToArray();
    }

    private (List<int> Plain, List<int> Spec, int Drafted, int Rejected, long GraphLaunches) Run(string path, bool lora, int[] prompt)
    {
        string? ptx = Ptx();
        Skip.If(ptx is null, "PTX files not found");
        CudaTransformerModel.SpeculationOptIn = true;   // #2085: this test is about the verify path itself
        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = CudaTransformerModel.LoadFromGguf(gguf, config, 0, ptx!);
        using ILoraAdapter? adapter = lora ? SyntheticLoraAdapters.Dense(config, "parity", seed: 5, rank: 4, amp: 0.05f) : null;
        int vocab = config.VocabSize;
        int[] pos = Enumerable.Range(0, prompt.Length).ToArray();
        int total = Generated + TailSteps;

        List<int> plain;
        using (var kv = model.CreateKvCache(256))
        {
            using var l = model.Forward(prompt, pos, -1, kv, adapter, mtpState: null, lastTokenLogitsOnly: true);
            plain = [ArgMaxLast(l, vocab)];
            while (plain.Count < total)
            {
                using var s = model.Forward([plain[^1]], [prompt.Length + plain.Count - 1], -1, kv, adapter);
                plain.Add(ArgMaxLast(s, vocab));
            }
        }

        var spec = new List<int>();
        int drafted = 0, rejected = 0;
        long graphLaunches;
        Assert.True(model.TrySetAllRowLogitsLimit(K + 1));
        using (var kv = model.CreateKvCache(256))
        {
            using (var l = model.Forward(prompt, pos, -1, kv, adapter, mtpState: null, lastTokenLogitsOnly: true))
            {
                Assert.Equal(vocab, l.ElementCount);
                spec.Add(ArgMaxLast(l, vocab));
            }
            // Inside the widened limit the hint is what keeps a short prefill at one row, with or without an adapter (the 7-argument overload).
            using (var scratch = model.CreateKvCache(64))
            {
                int[] few = prompt.AsSpan(0, 3).ToArray();
                using (var one = model.Forward(few, [0, 1, 2], -1, scratch, adapter, mtpState: null, lastTokenLogitsOnly: true)) Assert.Equal(vocab, one.ElementCount);
                scratch.Rollback(0);
                using (var all = model.Forward(few, [0, 1, 2], -1, scratch, adapter, mtpState: null, lastTokenLogitsOnly: false)) Assert.Equal(3L * vocab, all.ElementCount);
            }
            using var drafter = new PromptLookupDrafter(new PromptLookupOptions(DraftTokens: K, MaxNgram: 3, MinNgram: 1), prompt, spec.ToArray(), 256);
            var decoder = new SpeculativeDecoder(greedy: true);
            var buf = new int[K + 2];
            while (spec.Count < Generated)
            {
                int p = prompt.Length + spec.Count - 1;
                var r = decoder.LookupAndVerify(model, kv, drafter, spec[^1], null, p, vocab, K, buf, adapter);
                drafted += r.DraftedCount;
                // The cache holds exactly the accepted history: the dense CUDA cache is position-driven, so a skipped rollback leaves the tokens unchanged but the length stale.
                Assert.Equal(p + r.AcceptedCount, kv.CurrentLength);
                if (r.AcceptedCount <= r.DraftedCount) rejected++;
                for (int i = 0; i < r.AcceptedCount; i++) { spec.Add(buf[i]); drafter.Append(buf[i]); }
            }
            // seqLen == 1 decode steps after the rollbacks: the decode graph captures / replays over the rolled-back cache.
            spec.RemoveRange(Generated, spec.Count - Generated);
            while (spec.Count < total)
            {
                using var s = model.Forward([spec[^1]], [prompt.Length + spec.Count - 1], -1, kv, adapter);
                spec.Add(ArgMaxLast(s, vocab));
            }
            graphLaunches = model.GraphReplayCount + model.GraphCaptureCount;
        }
        output.WriteLine($"{Path.GetFileName(path)} lora={lora}: drafted {drafted}, rejected rounds {rejected}, decode graph captures {model.GraphCaptureCount} replays {model.GraphReplayCount}");
        output.WriteLine("plain: " + string.Join(",", plain));
        output.WriteLine("spec : " + string.Join(",", spec));
        return (plain, spec, drafted, rejected, graphLaunches);
    }

    private void Check(string path, bool lora)
    {
        int rejectedTotal = 0;
        for (int i = 0; i < Prompts.Length; i++)
        {
            var (plain, spec, drafted, rejected, graph) = Run(path, lora, Prompts[i]);
            output.WriteLine($"prompt {i}: drafted {drafted}, rejected rounds {rejected}, graph launches {graph}");
            Assert.True(drafted > 0, $"prompt {i}: nothing was drafted: the verify path was not exercised");
            // An active adapter bypasses the decode graph (the captured body has no LoRA delta); the base arm must take it after the rollbacks.
            if (!lora) Assert.True(graph > 0, $"prompt {i}: the decode graph never engaged: the post-rollback seqLen == 1 steps were eager");
            Assert.Equal(plain, spec);
            rejectedTotal += rejected;
        }
        Assert.True(rejectedTotal > 0, "no draft was ever rejected: the rollback path was not exercised");
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Qwen3_4B_Q4KM_LookupVerify_EqualsPlainGreedy(bool lora)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU available");
        string? path = TestFixtureResolver.ResolveFile("DOTLLM_QWEN3_4B_Q4_K_M_GGUF", "bartowski", "Qwen_Qwen3-4B-Instruct-2507-GGUF", "*Q4_K_M.gguf").Path;
        Skip.If(path is null, "Qwen3-4B-Instruct-2507 Q4_K_M GGUF not found.");
        Check(path!, lora);
    }

    /// <summary>
    /// The cause of the Qwen3-4B Q4_K_M + LoRA divergence on an RTX 3060 (#2315): the dense LoRA delta ran through a cuBLAS GEMV for one row and a cuBLAS GEMM for
    /// several, which round and accumulate differently, so row i of a verify forward was not the logits of that token decoded alone. Row i of one multi-row
    /// forward must be bit-identical to the one-token decode of the same token at the same position (base and adapter).
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public unsafe void Qwen3_4B_Q4KM_VerifyRows_AreBitIdenticalToOneTokenDecode(bool lora)
    {
        Skip.IfNot(Cuda(), "No CUDA GPU available");
        string? path = TestFixtureResolver.ResolveFile("DOTLLM_QWEN3_4B_Q4_K_M_GGUF", "bartowski", "Qwen_Qwen3-4B-Instruct-2507-GGUF", "*Q4_K_M.gguf").Path;
        Skip.If(path is null, "Qwen3-4B-Instruct-2507 Q4_K_M GGUF not found.");
        string? ptx = Ptx();
        Skip.If(ptx is null, "PTX files not found");
        using var gguf = GgufFile.Open(path!);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = CudaTransformerModel.LoadFromGguf(gguf, config, 0, ptx!);
        using ILoraAdapter? adapter = lora ? SyntheticLoraAdapters.Dense(config, "rows", seed: 5, rank: 4, amp: 0.05f) : null;
        int vocab = config.VocabSize;
        int[] prefix = Prompts[1].AsSpan(0, 20).ToArray();
        int[] batch = [1887, 11, 323, 429, 311, 264, 13, 374];   // CudaTransformerModel.MaxLogitRows: the longest verify forward
        int[] bpos = Enumerable.Range(prefix.Length, batch.Length).ToArray();
        Assert.True(model.TrySetAllRowLogitsLimit(batch.Length));

        float[][] single = new float[batch.Length][];
        using (var kv = model.CreateKvCache(64))
        {
            using (model.Forward(prefix, Enumerable.Range(0, prefix.Length).ToArray(), -1, kv, adapter, null, true)) { }
            for (int i = 0; i < batch.Length; i++)
            {
                using var t = model.Forward([batch[i]], [bpos[i]], -1, kv, adapter);
                single[i] = new ReadOnlySpan<float>((float*)t.DataPointer, vocab).ToArray();
            }
        }
        using (var kv = model.CreateKvCache(64))
        {
            using (model.Forward(prefix, Enumerable.Range(0, prefix.Length).ToArray(), -1, kv, adapter, null, true)) { }
            using var t = model.Forward(batch, bpos, -1, kv, adapter, null, false);
            Assert.Equal((long)batch.Length * vocab, t.ElementCount);
            for (int i = 0; i < batch.Length; i++)
            {
                var row = new ReadOnlySpan<float>((float*)t.DataPointer + (long)i * vocab, vocab);
                int differing = 0; float maxDiff = 0;
                for (int v = 0; v < vocab; v++)
                    if (BitConverter.SingleToInt32Bits(row[v]) != BitConverter.SingleToInt32Bits(single[i][v])) { differing++; maxDiff = MathF.Max(maxDiff, MathF.Abs(row[v] - single[i][v])); }
                output.WriteLine($"lora={lora} row {i}: {differing} of {vocab} logits differ from one-token decode (max |diff| {maxDiff})");
                Assert.True(differing == 0, $"row {i}: {differing} logits differ from the one-token decode (max {maxDiff})");
            }
        }
    }

    // Base Q8_0 is not asserted: its multi-token forward dequantizes to F16 + cuBLAS while one-token decode reads the weights in place (dp4a),
    // so verify rows differ from decode rows at every depth and near-ties flip (#2085, #2091; measured here on ZLUDA: tokens diverge). Under an
    // adapter the two routes agree on this model.
    [SkippableFact]
    public void Llama32_3B_Q80_LookupVerify_UnderAdapter_EqualsPlainGreedy()
    {
        Skip.IfNot(Cuda(), "No CUDA GPU available");
        string? path = TestFixtureResolver.ResolveFile("DOTLLM_LLAMA32_3B_Q8_0_GGUF", "bartowski", "Llama-3.2-3B-Instruct-GGUF", "*Q8_0.gguf").Path;
        Skip.If(path is null, "Llama-3.2-3B-Instruct Q8_0 GGUF not found.");
        Check(path!, lora: true);
    }
}
