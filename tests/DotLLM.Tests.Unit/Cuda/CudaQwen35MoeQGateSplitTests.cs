using DotLLM.Core.Tensors;
using DotLLM.Cuda.Architectures;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2353: the qwen35moe full-attention body splits the fused [Q | Gate] projection with one gather launch instead of two copies per head per token. The two forms are
/// pure copies, so a whole forward (prefill, then decode) must be bit-identical between them. Static seam: this class shares the collection so no other CUDA test runs meanwhile.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen35MoeQGateSplitTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-q35-qgate-" + Guid.NewGuid().ToString("N"));
    public CudaQwen35MoeQGateSplitTests() => Directory.CreateDirectory(_dir);
    public void Dispose() { try { Directory.Delete(_dir, recursive: true); } catch { /* best effort */ } }

    private static unsafe float[] Row(ITensor t, int row, int v) => new ReadOnlySpan<float>((float*)t.DataPointer + (long)row * v, v).ToArray();

    private static List<float[]> Run(CudaQwen3MoeHybridTransformerModel m, int[] ids, int vocab, bool perHead)
    {
        bool prior = CudaQwen3MoeHybridTransformerModel.FullAttnQGateSplitPerHeadCopies;
        CudaQwen3MoeHybridTransformerModel.FullAttnQGateSplitPerHeadCopies = perHead;
        try
        {
            var kv = m.CreateKvCache(m.Config.MaxSequenceLength);
            var rows = new List<float[]>();
            int T = ids.Length;
            using (var g = m.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, kv)) for (int r = 0; r < T; r++) rows.Add(Row(g, r, vocab));
            for (int s = 0; s < 3; s++) using (var g = m.Forward([(s * 5 + 1) % vocab], [T + s], -1, kv)) rows.Add(Row(g, 0, vocab));
            return rows;
        }
        finally { CudaQwen3MoeHybridTransformerModel.FullAttnQGateSplitPerHeadCopies = prior; }
    }

    [SkippableFact]
    public void QGateSplit_OneLaunch_IsBitIdentical_ToPerHeadCopies()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string path = Path.Combine(_dir, "q35.gguf");
        File.WriteAllBytes(path, Qwen35MoeOffloadGguf.Build());
        using var g = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(g.Metadata);
        var r = new Random(2353);
        int[] ids = Enumerable.Range(0, 29).Select(_ => 3 + r.Next(cfg.VocabSize - 3)).ToArray();
        // A fresh model per arm: recurrent (GDN) state persists in the model across forwards, so a reused one would differ from its own first run (measured: max abs 5 between two runs of one model).
        List<float[]> RunFresh(bool perHead) { using var m = CudaQwen3MoeHybridTransformerModel.LoadFromGguf(g, cfg, 0, ptx, null); return Run(m, ids, cfg.VocabSize, perHead); }
        var loop = RunFresh(true);
        var loop2 = RunFresh(true);   // control: the loop against itself, so a difference below can only come from the split
        for (int i = 0; i < loop.Count; i++)
            Assert.True(loop[i].AsSpan().SequenceEqual(loop2[i]), $"control: the model is not repeatable run to run (row {i}); the A/B below could not discriminate");
        var gather = RunFresh(false);
        Assert.Equal(loop.Count, gather.Count);
        for (int i = 0; i < loop.Count; i++)
            Assert.True(loop[i].AsSpan().SequenceEqual(gather[i]), $"logit row {i} differs between the per-head copy loop and the one-launch split");
    }
}
