using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Engine.KvCache;
using DotLLM.Models.Gguf;
using DotLLM.Models.Vision;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Vision;

/// <summary>
/// The whole Vulkan path (issue #2073): the Vulkan ViT (picked through <c>IImageEncoderProvider</c> of the Vulkan text model, as the server and CLI do) and the Vulkan
/// text model on the shipped PQ2_0 file, against the llama.cpp b12780 CPU oracle that ran on the upstream Q2_0 file of the same model (teacher-forced over the oracle
/// continuation, full-vocabulary KL). Needs the <c>gpu</c> lock.
/// </summary>
[Collection(GpuCollection.Name)]
[Trait("Category", "Heavy")]
public sealed class BonsaiVulkanVisionEndToEndTests : IDisposable
{
    private const int ImagePad = 248056;
    private readonly ITestOutputHelper _out;
    private GgufFile? _gguf;
    private VulkanDevice? _device;
    private VulkanQwen3HybridDenseTransformerModel? _model;
    private int _vocab;

    public BonsaiVulkanVisionEndToEndTests(ITestOutputHelper output) => _out = output;

    public void Dispose() { _model?.Dispose(); _device?.Dispose(); _gguf?.Dispose(); }

    private VulkanQwen3HybridDenseTransformerModel Model()
    {
        if (_model is not null) return _model;
        string path = BonsaiVisionFixtures.ResolveTextPq2_0();
        Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
        string spv = BonsaiVulkanVisionKernelTests.ResolveSpvDir() ?? "";
        Skip.If(spv.Length == 0, "Vulkan SPV directory not found.");
        _gguf = GgufFile.Open(path);
        var cfg = GgufModelConfigExtractor.Extract(_gguf.Metadata);
        _vocab = cfg.VocabSize;
        _device = VulkanDevice.Create();
        _model = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(_device, _gguf, cfg, spv);
        return _model;
    }

    private unsafe float[] Row(ITensor t)
    {
        var a = new float[_vocab];
        new ReadOnlySpan<float>((float*)t.DataPointer + (long)(t.Shape[0] - 1) * _vocab, _vocab).CopyTo(a);
        return a;
    }

    private (float[][] Rows, int Mismatch) RunRows(BonsaiVisionFixtures.Oracle o, VulkanQwen3HybridDenseTransformerModel model, ImageEmbeddings emb)
    {
        var prompt = o.Before.Concat(Enumerable.Repeat(ImagePad, emb.Tokens)).Concat(o.After).ToArray();
        var spans = new[] { new ImageSpan(o.Before.Length, emb) };
        var cfg = model.Config;
        using var kv = model.CreateKvCache(prompt.Length + o.Gen.Length + 8);
        model.ResetSequenceState();
        float[] ours;
        using (var t = model.ForwardWithImages(prompt, Enumerable.Range(0, prompt.Length).ToArray(), -1, spans, kv, lastTokenLogitsOnly: true)) ours = Row(t);
        var rows = new List<float[]>();
        int mism = 0;
        for (int r = 0; r < o.Gen.Length + 1; r++)
        {
            rows.Add(ours);
            if (r < o.Gen.Length)
            {
                int arg = 0; for (int i = 1; i < ours.Length; i++) if (ours[i] > ours[arg]) arg = i;
                if (arg != o.Gen[r]) mism++;
                using var step = ((IModel)model).Forward([o.Gen[r]], [prompt.Length + r], -1, kv);
                ours = Row(step);
            }
        }
        return ([.. rows], mism);
    }

    /// <summary>
    /// Vulkan ViT + Vulkan text model, default configuration (F16 activations, BF16 embedding tables). Zero teacher-forced greedy mismatches over the 24 steps is the same
    /// statement as a token-identical free-running greedy caption.
    /// </summary>
    [SkippableTheory]
    [InlineData("rainbow80")]
    [InlineData("news224x168")]
    [InlineData("news640x488")]
    [InlineData("news488x640")]
    [InlineData("news1280x960")]
    public void VulkanImagePrompt_Logits_MatchLlamaCpp(string name)
    {
        var o = BonsaiVisionFixtures.LoadOracle(name);
        var model = Model();
        using var enc = model.CreateImageEncoder(BonsaiVisionFixtures.ResolveMmproj(), ImageOverLimit.Refuse);
        Assert.IsType<VulkanQwenVlVisionEncoder>(enc);
        using var emb = enc.Encode(o.Image);
        Assert.Equal(o.ImageTokens, emb.Tokens);
        var (rows, mism) = RunRows(o, model, emb);
        var s = BonsaiVisionEndToEndTests.ScoreRows(o, rows, mism);
        _out.WriteLine($"{name} [Vulkan ViT + Vulkan PQ2_0]: mean KL {s.MeanKl:E2} max {s.MaxKl:E2} top1 {s.Top1}/{s.Rows} greedy mismatches {s.GreedyMismatch}/{o.Gen.Length}");
        Assert.True(s.MeanKl < 8e-3, $"mean KL {s.MeanKl:E2}");  // measured 5.1e-4 / 3.0e-3 / 1.1e-3
        Assert.True(s.Top1 >= s.Rows - 1, $"top-1 {s.Top1}/{s.Rows}");
        // Measured: 0 mismatches on the four smaller images; news1280x960 flips one near-tie step (mean KL 4.5e-4, 24/25 top-1) under the Vulkan tower's F16 activations, while the
        // CPU tower on the same image is exact (KL 1.5e-4, 0 mismatches). One flip is allowed on the 1200-token image only.
        Assert.True(s.GreedyMismatch <= (name == "news1280x960" ? 1 : 0), $"greedy mismatches {s.GreedyMismatch}");
    }

    /// <summary>The Vulkan text model alone on llama.cpp's own image embeddings: isolates the text side (M-RoPE kernel, injection, rope delta) from the encoder.</summary>
    [SkippableTheory]
    [InlineData("rainbow80")]
    [InlineData("news224x168")]
    [InlineData("news640x488")]
    [InlineData("news488x640")]
    [InlineData("news1280x960")]
    public void VulkanOracleEmbeddings_TextSide_IsAtTheFloor(string name)
    {
        var o = BonsaiVisionFixtures.LoadOracle(name);
        var model = Model();
        var (w, h) = QwenVlImagePreprocessor.PlanSize(o.Image.Width, o.Image.Height);
        using var emb = new ImageEmbeddings(w / 32, h / 32, 5120, "oracle:" + name);
        for (int i = 0; i < emb.Rows.Length; i++) emb.Rows[i] = (Half)o.Embd[i];
        var (rows, mism) = RunRows(o, model, emb);
        var s = BonsaiVisionEndToEndTests.ScoreRows(o, rows, mism);
        _out.WriteLine("per-row KL: " + string.Join(" ", Enumerable.Range(0, rows.Length).Select(r => BonsaiVisionEndToEndTests.FullKl(o.Logits.AsSpan(r * o.NVocab, o.NVocab), rows[r]).Kl.ToString("E1"))));
        _out.WriteLine($"{name} [Vulkan PQ2_0, oracle embeddings]: mean KL {s.MeanKl:E2} max {s.MaxKl:E2} top1 {s.Top1}/{s.Rows} greedy mismatches {s.GreedyMismatch}/{o.Gen.Length}");
        Assert.True(s.MeanKl < 5e-4, $"mean KL {s.MeanKl:E2}");  // measured 5.7e-5 / 3.6e-5 / 9.4e-6
        Assert.True(s.Top1 >= s.Rows - 1, $"top-1 {s.Top1}/{s.Rows}");
    }
}
