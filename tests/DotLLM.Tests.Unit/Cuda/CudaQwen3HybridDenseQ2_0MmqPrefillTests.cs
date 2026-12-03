using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Routing coverage for issue #2079's in-place Q2_0 prefill GEMM on <see cref="CudaQwen3HybridDenseTransformerModel"/>: a wide forward
/// (12 tokens, past the 8-column GEMV) over a Q2_0 fixture must take the MMQ for every Q2_0 projection, the all-row LM head included, and
/// must not when the policy is opted out. Kernel numerics are <see cref="CudaQ2_0Tests"/>'s job; this guards the dispatch.
/// </summary>
/// <remarks>
/// The control arm (<c>Q2_0MmqOverride = false</c>) is how the launch-count assertion is shown to be able to fail: with the policy off the
/// counter stays 0 and the logits come from the dequant + cuBLAS arm, so they differ bitwise from the MMQ arm.
/// </remarks>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen3HybridDenseQ2_0MmqPrefillTests : IDisposable
{
    private static readonly int[] Prompt = [1, 3, 5, 7, 9, 2, 4, 6, 8, 10, 11, 0];   // 12 tokens, ids inside the fixture vocabulary

    // Q2_0 projections per forward at 12 rows: GDN layer 3 (attn_qkv, attn_gate, ssm_out) + FFN 3, attention layer 4 (q, k, v, o) + FFN 3,
    // plus the lm_head over all 12 rows. token_embd is a lookup; ssm_alpha / ssm_beta stay F32.
    private const int ExpectedLaunches = (3 + 3) + (4 + 3) + 1;

    private readonly string _scratch;
    private readonly ITestOutputHelper _out;

    public CudaQwen3HybridDenseQ2_0MmqPrefillTests(ITestOutputHelper output)
    {
        _out = output;
        _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-cuda-qwen35-q2mmq-{Guid.NewGuid():N}");
        Directory.CreateDirectory(_scratch);
    }

    public void Dispose()
    {
        CudaSmallSGemvDispatch.Q2_0MmqOverride = null;
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    [SkippableFact]
    public void WideForward_TakesTheQ2_0Mmq_LmHeadIncluded_AndTheOptOutDoesNot()
    {
        string ptxDir = CudaPQ2_0MmqDp4aTests.SkipUnlessMmqKernel();
        Skip.IfNot(File.Exists(Path.Combine(ptxDir, "q2_0_mmq_dp4a.ptx")), "q2_0_mmq_dp4a.ptx not generated");
        string path = SyntheticQwen35HybridDenseMtpGguf.Write(
            Path.Combine(_scratch, "qwen35-q2_0-mmq.gguf"), withMtp: false, q2_0Projections: true);

        using var gguf = GgufFile.Open(path);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        using var model = CudaQwen3HybridDenseTransformerModel.LoadFromGguf(gguf, config, deviceId: 0, ptxDir);
        Assert.True(model.Q2_0MmqAvailable, "q2_0_mmq_dp4a.ptx present but the Q2_0 MMQ module did not load (stale PTX?)");

        float[][] on, off;
        int onLaunches, offLaunches;
        try
        {
            CudaSmallSGemvDispatch.Q2_0MmqOverride = true;
            on = RunBatched(model, config.VocabSize, out onLaunches);
            CudaSmallSGemvDispatch.Q2_0MmqOverride = false;
            off = RunBatched(model, config.VocabSize, out offLaunches);
        }
        finally { CudaSmallSGemvDispatch.Q2_0MmqOverride = null; }

        _out.WriteLine($"Q2_0 MMQ launches per 12-row forward: on {onLaunches}, off {offLaunches} (expected {ExpectedLaunches} on)");
        Assert.True(onLaunches > 0, "no Q2_0 MMQ launch in a 12-row forward - the path did not engage");
        Assert.Equal(ExpectedLaunches, onLaunches);   // every projection AND the lm_head over all rows
        Assert.Equal(0, offLaunches);                 // control: the opt-out arm cannot satisfy the assertion above
        bool identical = true;
        for (int r = 0; r < on.Length && identical; r++)
            for (int c = 0; c < on[r].Length; c++)
                if (BitConverter.SingleToInt32Bits(on[r][c]) != BitConverter.SingleToInt32Bits(off[r][c])) { identical = false; break; }
        Assert.False(identical, "logits are bit-identical with the MMQ on and off - the kernel did not run");
        foreach (float[] row in on) Assert.All(row, v => Assert.True(float.IsFinite(v)));
    }

    /// <summary>CPU-only guard on the fixture itself: every projection plus <c>token_embd</c> / <c>output</c> must come back from the reader as Q2_0 (the type-42 extent relabel), or the GPU test above would silently run PQ2_0 / F32.</summary>
    [Fact]
    public void Fixture_ProjectionsAreRelabelledQ2_0()
    {
        string path = SyntheticQwen35HybridDenseMtpGguf.Write(
            Path.Combine(_scratch, "qwen35-q2_0-fixture.gguf"), withMtp: false, q2_0Projections: true);
        using var gguf = GgufFile.Open(path);
        var q2 = gguf.Tensors.Where(t => t.QuantizationType == DotLLM.Core.Configuration.QuantizationType.Q2_0).Select(t => t.Name).ToList();
        _out.WriteLine(string.Join(", ", gguf.Tensors.Select(t => $"{t.Name}:{t.QuantizationType}")));
        Assert.Equal(ExpectedLaunches - 1 + 2, q2.Count);   // 13 projections + token_embd + output
        Assert.Contains("token_embd.weight", q2);
        Assert.Contains("output.weight", q2);
        Assert.DoesNotContain(gguf.Tensors, t => t.QuantizationType == DotLLM.Core.Configuration.QuantizationType.PQ2_0);
    }

    private static float[][] RunBatched(CudaQwen3HybridDenseTransformerModel model, int vocab, out int launches)
    {
        model.ResetSequenceState();
        using var kv = model.CreateKvCache(maxSeqLen: 64);
        int[] positions = new int[Prompt.Length];
        for (int i = 0; i < positions.Length; i++) positions[i] = i;
        model.ResetDp4aLaunchCounts();
        using var logits = model.Forward(Prompt, positions, deviceId: -1, kv);
        launches = model.Q2_0MmqLaunchCount;
        Assert.Equal(Prompt.Length, logits.Shape[0]);
        float[][] rows = new float[Prompt.Length][];
        for (int r = 0; r < rows.Length; r++) rows[r] = Row(logits, r, vocab);
        return rows;
    }

    private static unsafe float[] Row(DotLLM.Core.Tensors.ITensor logits, int row, int vocab)
    {
        float* p = (float*)logits.DataPointer + (long)row * vocab;
        return new ReadOnlySpan<float>(p, vocab).ToArray();
    }
}
