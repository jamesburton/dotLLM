using DotLLM.Core.Configuration;
using DotLLM.Core.Tensors;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.Architectures;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2292: the MoE scratch is shared with hosts that grow it inside their layer loop, after K/V, recurrent state or the handle's length has moved. An admission check there ends a
/// forward half done, so those hosts must not have one: on a card without a free byte above the reserve, a 300-row forward that has to grow the scratch runs to the end and gives the
/// logits of an empty card. (The qwen4exp host sizes the same scratch before anything moves and is refused there: <see cref="CudaQwen4ExpScratchTests"/>.)
/// </summary>
[Collection(CudaCollection.Name)]
[Trait("Category", "GPU")]
public sealed unsafe class CudaMoeScratchHostAdmissionTests(ITestOutputHelper output) : IDisposable
{
    private const int Rows = 300, Max = 1024;   // above 256 rows, the size the removed check started at
    private readonly string _dir = Directory.CreateTempSubdirectory("dotllm-moe-adm-").FullName;

    public void Dispose()
    {
        CudaAdmission.FreeBytesOverride = null;
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static string Ptx()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        string ptx = Path.Combine(AppContext.BaseDirectory, "ptx");
        Skip.IfNot(Directory.Exists(ptx), "PTX files not found");
        return ptx;
    }

    private static float[] LastRow(ITensor t)
    {
        using (t)
        {
            int v = t.Shape[1];
            return new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * v, v).ToArray();
        }
    }

    /// <param name="forward">Runs rows [start, start + count) of the sequence.</param>
    /// <param name="restart">Begins the sequence again on the same handle.</param>
    /// <param name="release">Frees the scratch, so the next forward grows it.</param>
    /// <param name="length">The handle's length.</param>
    private void RunsOnAFullCard(string host, Func<int, int, ITensor> forward, Action restart, Action release, Func<int> length)
    {
        float[] want = LastRow(forward(0, Rows)), wantNext = LastRow(forward(Rows, 1));
        restart();
        release();
        CudaAdmission.FreeBytesOverride = () => CudaAdmission.ReserveBytes;
        float[] got = LastRow(forward(0, Rows));
        CudaAdmission.FreeBytesOverride = null;
        Assert.Equal(Rows, length());
        float[] gotNext = LastRow(forward(Rows, 1));
        float scale = want.Max(MathF.Abs);
        float err = want.Concat(wantNext).Zip(got.Concat(gotNext)).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"{host}: max logit error {err:E2}, scale {scale:E2}");
        Assert.True(scale > 0 && err <= 1e-4f * scale, $"{host}: {err:E2} against scale {scale:E2}");
    }

    private static int[] Ids(int start, int count, int vocab) => Enumerable.Range(start, count).Select(i => 3 + (i * 7 + i / 5) % (vocab - 3)).ToArray();
    private static int[] Pos(int start, int count) => Enumerable.Range(start, count).ToArray();

    [SkippableFact]
    public void Qwen35Moe_hybrid_finishes_on_a_full_card()
    {
        string ptx = Ptx(), path = Path.Combine(_dir, "h.gguf");
        File.WriteAllBytes(path, SyntheticQwen35MoeGguf.Build());
        using var g = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(g.Metadata) with { MaxSequenceLength = Max };
        using var m = CudaQwen3MoeHybridTransformerModel.LoadFromGguf(g, cfg, 0, ptx);
        var kv = m.CreateKvCache(Max);
        RunsOnAFullCard("qwen35moe", (s, n) => m.Forward(Ids(s, n, cfg.VocabSize), Pos(s, n), -1, kv),
            () => { kv.Rollback(0); m.ResetSequenceState(); }, m.ReleaseRowScratchForTest, () => kv.CurrentLength);
    }

    [SkippableFact]
    public void Lfm2Moe_finishes_on_a_full_card()
    {
        string ptx = Ptx(), path = Path.Combine(_dir, "l.gguf");
        File.WriteAllBytes(path, CudaLfm2ParityTests.Build(quantized: false));
        using var g = GgufFile.Open(path);
        var cfg = CudaLfm2ParityTests.Config with { MaxSequenceLength = Max };
        var (loaded, _) = CudaModelLoader.CreateFromGguf(g, cfg, 0, ptx);
        using var owned = loaded;
        var m = Assert.IsType<CudaLfm2MoeTransformerModel>(loaded);
        var kv = m.CreateKvCache(Max);
        RunsOnAFullCard("lfm2moe", (s, n) => m.Forward(Ids(s, n, cfg.VocabSize), Pos(s, n), -1, kv),
            () => { kv.Rollback(0); m.ResetSequenceState(); }, m.ReleaseRowScratchForTest, () => kv.CurrentLength);
    }

    [SkippableFact]
    public void Dense_moe_finishes_on_a_full_card()
    {
        string ptx = Ptx(), path = Path.Combine(_dir, "d.safetensors");
        var fx = DenseMoeLoraFixture.Build(7);
        fx.WriteTo(path);
        using var sf = SafetensorsFile.Open(path);
        using var m = CudaTransformerModel.LoadFromSafetensors(sf, fx.Config with { MaxSequenceLength = Max }, deviceId: 0, ptxDir: ptx);
        using var kv = m.CreateKvCache(Max);
        RunsOnAFullCard("dense moe", (s, n) => m.Forward(Ids(s, n, DenseMoeLoraFixture.Vocab), Pos(s, n), -1, kv),
            () => kv.Rollback(0), m.ReleaseRowScratchForTest, () => kv.CurrentLength);
    }
}
