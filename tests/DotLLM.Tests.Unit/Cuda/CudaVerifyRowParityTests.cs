using System.Runtime.InteropServices;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Engine;
using DotLLM.Tests.Integration.Fixtures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Issue #2091: greedy speculation equals plain decode only if a multi-token verify forward produces, bit for bit, the logit
/// rows one-token decode would, and leaves the same KV behind. Closeness is not enough: logits leave the head on an FP16 grid,
/// so ties and one-step margins are routine (<see cref="CudaAllRowLogitsTests"/> passes with differences that flip tokens).
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaVerifyRowParityTests(ITestOutputHelper output)
{
    private const int Prefix = 24;

    private static string? FindPtxDir()
    {
        foreach (var dir in new[]
        {
            Path.Combine(AppContext.BaseDirectory, "ptx"),
            Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "ptx"),
        })
        {
            var full = Path.GetFullPath(dir);
            if (Directory.Exists(full) && Directory.GetFiles(full, "*.ptx").Length > 0) return full;
        }
        return null;
    }

    // The shapes matter: hidden 896 takes other kernels (legacy Q8_0, non-rows4 K-quant) than hidden 2048.
    private static string? Fixture(string name)
    {
        if (name == "qwen05b-q8")
            return TestFixtureResolver.ResolveFile("DOTLLM_QWEN25_05B_Q8_GGUF", "Qwen", "Qwen2.5-0.5B-Instruct-GGUF", "*q8_0.gguf").Path;
        if (name == "llama1b-q8")
            return TestFixtureResolver.ResolveFile("DOTLLM_LLAMA1B_Q8_GGUF", "bartowski", "Llama-3.2-1B-Instruct-GGUF", "*Q8_0.gguf").Path;
        string ladder = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".dotllm", "quant-ladder", "Llama-3.2-1B-pure");
        return new[] { "Llama-3.2-1B-pure-Q4_K.gguf", "Llama-3.2-1B-Q4_K_M.gguf" }
            .Select(f => Path.Combine(ladder, f)).FirstOrDefault(File.Exists);
    }

    public static IEnumerable<object[]> Cases()
    {
        foreach (string model in new[] { "qwen05b-q8", "llama1b-q8", "llama1b-q4k" })
            foreach (bool deep in new[] { false, true })
                foreach (bool q8Kv in new[] { false, true })
                    foreach (int rows in new[] { 2, 4, 8 })
                        yield return [model, deep, q8Kv, rows, false];
        // Under a LoRA adapter the delta has its own batch-size-dependent kernels (#2143 relies on this path).
        foreach (string model in new[] { "qwen05b-q8", "llama1b-q4k" })
            foreach (bool deep in new[] { false, true })
                yield return [model, deep, false, 4, true];
    }

    /// <summary>
    /// The production relation between the two decode cutoffs (shallow graph below 512 positions, dense v2 from 512 cached
    /// rows) puts one position, 511, past v2's cutoff while one-token decode still takes the graph. Both cutoffs are moved to
    /// the same value inside the batch, so that position is one of the verify rows.
    /// </summary>
    [SkippableTheory]
    [InlineData("qwen05b-q8", 4)]
    [InlineData("llama1b-q8", 4)]
    [InlineData("llama1b-q4k", 4)]
    public void MultiTokenForward_AcrossTheDecodeKernelSwitch_IsBitIdentical(string fixture, int rows)
        => Run(fixture, deep: false, q8Kv: false, rows, lora: false, boundary: true);

    private static float[] Row(ITensor logits, int row, int vocab)
    {
        unsafe { return new ReadOnlySpan<float>((float*)logits.DataPointer + (long)row * vocab, vocab).ToArray(); }
    }

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void MultiTokenForward_IsBitIdenticalToOneTokenDecode(string fixture, bool deep, bool q8Kv, int rows, bool lora)
        => Run(fixture, deep, q8Kv, rows, lora, boundary: false);

    private void Run(string fixture, bool deep, bool q8Kv, int rows, bool lora, bool boundary)
    {
        string lib = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
        bool driver = NativeLibrary.TryLoad(lib, out nint h);
        if (driver) NativeLibrary.Free(h);
        Skip.IfNot(driver && CudaDevice.IsAvailable(), "No CUDA GPU available");
        string? ptxDir = FindPtxDir();
        Skip.If(ptxDir is null, "PTX files not found");
        string? path = Fixture(fixture);
        Skip.If(path is null, $"{fixture} GGUF not found.");

        int savedMinKv = CudaDenseDecodeV2.MinSeqKv;
        int savedDepth = CudaTransformerModel.GraphCaptureMaxDepth;
        try
        {
            // "deep" reaches the paths decode takes from 512 cached tokens (dense decode v2, the step graph) without a 512-token prompt.
            if (deep)
            {
                CudaDenseDecodeV2.MinSeqKv = 8;
                CudaTransformerModel.GraphCaptureMaxDepth = 8;
            }
            if (boundary)
            {
                CudaDenseDecodeV2.MinSeqKv = Prefix + 2;
                CudaTransformerModel.GraphCaptureMaxDepth = Prefix + 2;
            }

            using var gguf = GgufFile.Open(path!);
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            using var model = CudaTransformerModel.LoadFromGguf(gguf, config, 0, ptxDir);
            int vocab = config.VocabSize;
            // Gentle (scale 1, small factors): the generator's defaults are sized for tiny test models and overflow these to NaN.
            using var adapter = lora ? SyntheticLoraAdapters.Dense(config, "dense-style", seed: 11, alpha: 3f, amp: 0.035f) : null;
            ITensor Step(ReadOnlySpan<int> ids, int[] positions, IKvCache cache) => adapter is null
                ? model.Forward(ids, positions, -1, cache)
                : model.Forward(ids, positions, -1, cache, adapter);

            int[] prefix = Enumerable.Range(0, Prefix).Select(i => 100 + 37 * i).ToArray();
            int[] tokens = Enumerable.Range(0, rows + 1).Select(i => 2000 + 91 * i).ToArray();   // the batch, then one more step
            IKvCache NewCache() => q8Kv
                ? model.CreateKvCache(64, new KvCacheConfig(KvCacheDType.Q8_0, KvCacheDType.Q8_0))
                : model.CreateKvCache(64);
            void Prefill(IKvCache cache)
            {
                // The adapter overload has no last-row flag; a prefix longer than the row limit returns one row anyway.
                using (Step(prefix, Enumerable.Range(0, Prefix).ToArray(), cache)) { }
            }

            long v2Before = CudaDenseDecodeV2.DispatchCount;
            var expected = new float[rows + 1][];
            using (var cache = NewCache())
            {
                Prefill(cache);
                for (int i = 0; i <= rows; i++)
                {
                    using ITensor step = Step([tokens[i]], [Prefix + i], cache);
                    expected[i] = Row(step, 0, vocab);
                }
            }
            long v2Decode = CudaDenseDecodeV2.DispatchCount - v2Before;

            if (adapter is not null)
            {
                // The control: an adapter that did nothing would make the adapter arms repeat the plain ones.
                using var baseCache = NewCache();
                using (model.Forward(prefix, Enumerable.Range(0, Prefix).ToArray(), -1, baseCache)) { }
                using ITensor baseStep = model.Forward([tokens[0]], [Prefix], -1, baseCache);
                float[] baseRow = Row(baseStep, 0, vocab);
                float moved = expected[0].Zip(baseRow, (a, b) => Math.Abs(a - b)).Max();
                output.WriteLine($"adapter moves a logit by up to {moved:G3}");
                Assert.True(moved > 0.5f, $"the adapter barely changes the output (max {moved:G3})");
            }

            Assert.True(model.TrySetAllRowLogitsLimit(rows));
            var actual = new float[rows + 1][];
            long q8Multi;
            using (var cache = NewCache())
            {
                Prefill(cache);
                long q8Before = CudaKernels.Q8_0MultiDispatchCount;
                using (ITensor batch = Step(tokens.AsSpan(0, rows), Enumerable.Range(Prefix, rows).ToArray(), cache))
                    for (int i = 0; i < rows; i++)
                        actual[i] = Row(batch, i, vocab);
                q8Multi = CudaKernels.Q8_0MultiDispatchCount - q8Before;
                // A one-token step after the batch reads the KV the batch wrote.
                using ITensor next = Step([tokens[rows]], [Prefix + rows], cache);
                actual[rows] = Row(next, 0, vocab);
            }

            // A NaN reference proves nothing either way (and NaN bit patterns differ freely): say which side has it.
            int nanDecode = expected.Sum(r => r.Count(float.IsNaN)), nanBatch = actual.Sum(r => r.Count(float.IsNaN));
            if (nanDecode + nanBatch > 0)
                Assert.Fail($"NaN logits: {nanDecode} in one-token decode, {nanBatch} in the batched run");

            var bad = new List<string>();
            for (int i = 0; i <= rows; i++)
            {
                int differing = 0;
                float max = 0;
                for (int j = 0; j < vocab; j++)
                    if (BitConverter.SingleToInt32Bits(expected[i][j]) != BitConverter.SingleToInt32Bits(actual[i][j]))
                    {
                        differing++;
                        max = Math.Max(max, Math.Abs(expected[i][j] - actual[i][j]));
                    }
                if (differing > 0) bad.Add($"{(i < rows ? $"row {i}" : "next step")}: {differing} logits, max |diff| {max:G3}");
            }
            output.WriteLine($"{fixture} deep={deep} q8Kv={q8Kv} rows={rows} lora={lora} boundary={boundary}: decode-v2 dispatches in the reference {v2Decode}; " +
                             (bad.Count == 0 ? "bit-identical" : string.Join("; ", bad)));
            Assert.True(bad.Count == 0, string.Join("; ", bad));
            // Both Q8_0 fixtures have projections wide enough for the multi-column GEMV (0.5B: down, k = 4864); without it the
            // per-row loop would pass this test too.
            output.WriteLine($"multi-column Q8_0 dispatches in the batch: {q8Multi}");
            if (fixture.EndsWith("-q8", StringComparison.Ordinal))
                Assert.True(q8Multi > 0, "the multi-column Q8_0 GEMV did not run");
            // The 1B has every projection wide enough: seven per layer, plus the (tied, Q8_0) LM head.
            if (fixture == "llama1b-q8")
                Assert.Equal(7 * config.NumLayers + 1, q8Multi);
            if ((deep || boundary) && v2Decode == 0)
            {
                // ZLUDA and non-Ampere parts do not run dense decode v2: say so instead of passing vacuously.
                Skip.IfNot(CudaDevice.GetDevice(0).Name.Contains("GeForce", StringComparison.OrdinalIgnoreCase),
                    "dense decode v2 does not run on this device; this arm tested nothing beyond the shallow one");
                Assert.Fail("this arm did not reach dense decode v2, so it did not test what it claims");
            }
        }
        finally
        {
            CudaDenseDecodeV2.MinSeqKv = savedMinKv;
            CudaTransformerModel.GraphCaptureMaxDepth = savedDepth;
        }
    }
}
