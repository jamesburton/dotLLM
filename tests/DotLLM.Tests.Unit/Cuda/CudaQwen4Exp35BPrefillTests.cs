using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2292: 2048-row prefill of the released Qwen4-35B-A3B on a 12 GB card, at the automatic chunk and the automatic CPU-expert placement. A prompt needs only the last row's
/// logits (what the engine, the CLI and llama-bench ask for); perplexity needs every row. The two are separate, because the all-rows head costs a full LM-head pass plus a
/// 2 GB copy to the host and would understate prefill, and both must fit the card.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaQwen4Exp35BPrefillTests(ITestOutputHelper output)
{
    private const int Rows = 2048, Ctx = 4096;

    /// <summary>The pass/fail arm for the 12 GB card: both heads, then decode, in one model. Streaming must be on (a chunk that starves the rings turns it off silently) and nothing may be allocated inside a forward.</summary>
    [SkippableFact]
    public void Prefill2048_AutomaticChunk_LastRowThenAllRows_FitTheCard()
    {
        using var m = Load(out var gguf);
        using var g = gguf;
        var (ids, pos) = Prompt(m);
        float[] lastRow = Prefill(m, ids, pos, lastOnly: true, "last-row 0", out _);
        Prefill(m, ids, pos, lastOnly: true, "last-row 1", out var kv);
        for (int i = 0; i < 4; i++)
            using (m.Forward([500 + i], [Rows + i], -1, kv, lastTokenLogitsOnly: true)) { }
        long streamed = m.CpuMoeExpertsStreamed;
        float[] allRows = Prefill(m, ids, pos, lastOnly: false, "all-rows  ", out _);

        Assert.InRange(m.Q4AutoChunkChosen, 128, 2048);
        Assert.Equal((0, 0L), m.Q4LateAllocations);
        if (m.CpuMoeLayers > 0) Assert.True(streamed > 0, "no expert was streamed: the rings lost their memory to the chunk");
        // Same prompt, same model: the split of experts between CPU and GPU may differ between runs, a lost or misplaced row may not (two unrelated rows differ by about 1).
        double err = VulkanQwen4ExpParityTests.Compare(lastRow, allRows).RelL2;
        output.WriteLine($"last row, last-row head vs all-rows head: relL2 {err:E2}");
        Assert.True(err < 0.3, $"the all-rows forward's last row differs from the last-row forward's ({err:E2})");
    }

    /// <summary>The all-rows head alone, timed: the perplexity shape. Not comparable with llama-bench's pp, which returns one row.</summary>
    [SkippableFact]
    public void Prefill2048_AllRows_IsReported()
    {
        using var m = Load(out var gguf);
        using var g = gguf;
        var (ids, pos) = Prompt(m);
        for (int run = 0; run < 2; run++) Prefill(m, ids, pos, lastOnly: false, $"all-rows {run}", out _);
        Assert.Equal((0, 0L), m.Q4LateAllocations);
    }

    private CudaQwen3MoeHybridTransformerModel Load(out GgufFile gguf)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_GPU_TESTS") == "1", "GPU tests need DOTLLM_GPU_TESTS=1; set it only while holding the GPU lock (see AGENTS.md)");
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string? path = Qwen4Exp35BRealModelTests.FindGguf();
        Skip.If(path is null, "Qwen4-35B-A3B UD-Q4_K_M not in the HF cache");
        gguf = GgufFile.Open(path!);
        var offload = MoeOffloadOptions.WithEnvironmentFallback(new MoeOffloadOptions { ContextTokens = Ctx, Log = output.WriteLine });
        var m = CudaQwen3MoeHybridTransformerModel.LoadQwen4ExpFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), CudaQwen4ExpPrecisionSetting.FromEnvironment(), 0, ptx, offload);
        output.WriteLine($"placement: {m.MoeOffloadSummary ?? "all experts resident"}");
        return m;
    }

    private static (int[] Ids, int[] Pos) Prompt(CudaQwen3MoeHybridTransformerModel m)
        => (Enumerable.Range(0, Rows).Select(i => (1000 + 37 * i + (i * i) % 911) % (m.Config.VocabSize - 1)).ToArray(), Enumerable.Range(0, Rows).ToArray());

    private float[] Prefill(CudaQwen3MoeHybridTransformerModel m, int[] ids, int[] pos, bool lastOnly, string label, out IKvCache kv)
    {
        kv = m.CreateKvCache(Ctx);
        long before = m.CpuMoeExpertsStreamed;
        var sw = System.Diagnostics.Stopwatch.StartNew();
        using var t = m.Forward(ids, pos, -1, kv, lastTokenLogitsOnly: lastOnly);
        double ms = sw.Elapsed.TotalMilliseconds;
        Assert.Equal(lastOnly ? 1 : Rows, t.Shape[0]);
        output.WriteLine($"PP2048 {label}: {ms:F0} ms = {Rows * 1000.0 / ms:F1} tok/s; chunk {m.Q4AutoChunkChosen}, step-downs {m.Q4ChunkStepDowns}, head tile {m.Q4HeadTileChosen}, " +
                         $"CPU layers {m.CpuMoeLayers}, streamed {m.CpuMoeExpertsStreamed - before}, late allocations {m.Q4LateAllocations.Count}, free {DotLLM.Cuda.CudaAdmission.QueryFreeBytes() >> 20} MiB");
        return Q4eCudaRig.Row(t, t.Shape[0] - 1);
    }
}
