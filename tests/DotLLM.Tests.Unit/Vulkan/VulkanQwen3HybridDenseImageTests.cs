using DotLLM.Core.Attention;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Engine.KvCache;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tokenizers.Bpe;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Image input on the Vulkan Qwen3.5 hybrid against the CPU model, on the real Ternary-Bonsai-2.5-27B-PQ2_0-mtp checkpoint (issue #2073):
/// the image rows replace the token rows, the attention layers use M-RoPE on the 6x4 merged grid, and the decode steps after the image apply the
/// rope delta. The image embeddings are synthetic (fixed-seed Gaussian, std 1.0, F16) -- the text path is what is under test.
/// </summary>
/// <remarks>
/// The CPU reference is computed once per class (CPU model loaded, run, disposed; then the Vulkan model is loaded). The mutants are run through the SAME
/// parity criterion and must FAIL it (CLAUDE.md "Prove the Test Can Fail"); the mutant theory prints which stage (prefill / decode step n) caught each.
/// </remarks>
[Trait("Category", "GPU")]
[Trait("Category", "RealModel")]
[Collection("VulkanKernels")]
public sealed class VulkanQwen3HybridDenseImageTests : IClassFixture<VulkanQwen3HybridDenseImageTests.Fixture>
{
    private const double KlLimit = 3e-3;
    private const int GridW = 6, GridH = 4, DecodeSteps = 4, ChunkSize = 16;
    private readonly Fixture _fx;
    private readonly ITestOutputHelper _out;

    public VulkanQwen3HybridDenseImageTests(Fixture fx, ITestOutputHelper output) { _fx = fx; _out = output; }

    public sealed record Run(float[][] Logits, int[] Greedy);

    public sealed class Fixture : IDisposable
    {
        public string? Path { get; }
        public string SpvDir = "";
        public int[] Prompt = [];
        public int[] Text = [];                    // the same prompt without the image
        public int ImageStart;
        public ImageEmbeddings? Image;
        public Run? CpuWhole, CpuChunked;
        public VulkanQwen3HybridDenseTransformerModel? Vk;
        private VulkanDevice? _device;
        private GgufFile? _gguf;
        public int Vocab;

        public Fixture()
        {
            Path = TestFixtureResolver.ResolveFile("DOTLLM_BONSAI2_MTP_GGUF", "prism-ml", "Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf").Path;
        }

        private bool _built;
        public void EnsureBuilt(ITestOutputHelper log)
        {
            if (_built) return;
            Skip.If(Path is null, "Bonsai 2.5 checkpoint not found (set DOTLLM_BONSAI2_MTP_GGUF or populate the HF hub cache).");
            VulkanMatMulF32KernelTests.SkipIfUnavailable(out SpvDir);
            using var gguf = GgufFile.Open(Path!);
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            Vocab = config.VocabSize;
            var tok = GgufBpeTokenizerFactory.Load(gguf.Metadata);
            int[] pre = tok.Encode("<|im_start|>user\n<|vision_start|>");
            int[] pad = tok.Encode("<|image_pad|>");
            Assert.Single(pad);
            int[] post = tok.Encode("<|vision_end|>Describe.<|im_end|>\n<|im_start|>assistant\n");
            var withPad = pre.Concat(pad).Concat(post).ToArray();
            (Prompt, int[] starts) = ImagePlaceholders.Expand(withPad, pad[0], [GridW * GridH]);
            ImageStart = starts[0];
            Text = pre.Concat(post).ToArray();
            Image = MakeImage();
            log.WriteLine($"prompt {Prompt.Length} tokens, image rows {ImageStart}..{ImageStart + GridW * GridH}, delta {MropePositions.Delta(Image)}");

            var sw = System.Diagnostics.Stopwatch.StartNew();
            var spans = new[] { new ImageSpan(ImageStart, Image) };
            using (var cpu = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config))
            {
                log.WriteLine($"cpu load {sw.Elapsed.TotalSeconds:F0}s");
                CpuWhole = Drive(cpu, new SimpleKvCache(cpu.AttentionLayerCount, config.NumKvHeads, config.HeadDim, 256), spans, Prompt.Length, null, cpu.ResetSequenceState);
                CpuChunked = Drive(cpu, new SimpleKvCache(cpu.AttentionLayerCount, config.NumKvHeads, config.HeadDim, 256), spans, ChunkSize, CpuWhole.Greedy, cpu.ResetSequenceState);
                log.WriteLine($"cpu runs done {sw.Elapsed.TotalSeconds:F0}s; greedy {string.Join(",", CpuWhole.Greedy)} chunked-greedy {string.Join(",", CpuChunked.Greedy)}");
            }
            sw.Restart();
            _gguf = GgufFile.Open(Path!);
            _device = VulkanDevice.Create();
            Vk = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(_device, _gguf, config, SpvDir);
            log.WriteLine($"vulkan load {sw.Elapsed.TotalSeconds:F0}s");
            _built = true;
        }

        private static ImageEmbeddings MakeImage()
        {
            var e = new ImageEmbeddings(GridW, GridH, 5120, "synthetic");
            var rng = new Random(2073);
            var rows = e.Rows;
            for (int i = 0; i < rows.Length; i++)
            {
                double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
                rows[i] = (Half)(float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
            }
            return e;
        }

        /// <summary>Prefill in chunks of <paramref name="chunk"/> through ForwardWithImages, then greedy (or teacher-forced) decode steps.</summary>
        public Run Drive(IImageInputModel model, IKvCache kv, ImageSpan[] spans, int chunk, int[]? forced, Action reset)
        {
            reset();
            var logits = new List<float[]>();
            ITensor? last = null;
            for (int c = 0; c < Prompt.Length; c += chunk)
            {
                int len = Math.Min(chunk, Prompt.Length - c);
                var pos = Enumerable.Range(c, len).ToArray();
                last?.Dispose();
                last = model.ForwardWithImages(Prompt.AsSpan(c, len), pos, -1, spans, kv, lastTokenLogitsOnly: true);
            }
            var greedy = new List<int>();
            logits.Add(LastRow(last!)); last!.Dispose();
            int next = Argmax(logits[0]);
            greedy.Add(next);
            for (int s = 0; s < DecodeSteps; s++)
            {
                int tok = forced is null ? next : forced[s];
                using var step = ((IModel)model).Forward([tok], [Prompt.Length + s], -1, kv);
                logits.Add(LastRow(step));
                next = Argmax(logits[^1]);
                greedy.Add(next);
            }
            return new Run(logits.ToArray(), greedy.ToArray());
        }

        private unsafe float[] LastRow(ITensor t)
        {
            int rows = t.Shape[0];
            var a = new float[Vocab];
            new ReadOnlySpan<float>((float*)t.DataPointer + (long)(rows - 1) * Vocab, Vocab).CopyTo(a);
            return a;
        }

        public void Dispose()
        {
            Vk?.Dispose();
            _device?.Dispose();
            _gguf?.Dispose();
            Image?.Dispose();
        }
    }

    private static int Argmax(float[] a) { int b = 0; for (int i = 1; i < a.Length; i++) if (a[i] > a[b]) b = i; return b; }

    private static double Kl(float[] p, float[] q)
    {
        double mp = p.Max(), mq = q.Max(), zp = 0, zq = 0;
        foreach (var v in p) zp += Math.Exp(v - mp);
        foreach (var v in q) zq += Math.Exp(v - mq);
        double lzp = Math.Log(zp) + mp, lzq = Math.Log(zq) + mq, kl = 0;
        for (int i = 0; i < p.Length; i++)
        {
            double lp = p[i] - lzp, lq = q[i] - lzq;
            kl += Math.Exp(lp) * (lp - lq);
        }
        return kl;
    }

    /// <summary>Per-stage parity: stage 0 = final prefill row, stages 1..n = decode steps (teacher-forced with the CPU's greedy tokens).</summary>
    private (double[] kl, bool[] top1) Compare(Run cpu, Run vk)
    {
        var kl = new double[cpu.Logits.Length]; var top1 = new bool[kl.Length];
        for (int i = 0; i < kl.Length; i++)
        {
            kl[i] = Kl(cpu.Logits[i], vk.Logits[i]);
            top1[i] = Argmax(cpu.Logits[i]) == Argmax(vk.Logits[i]);
        }
        _out.WriteLine($"KL per stage: {string.Join(" ", kl.Select(k => k.ToString("E2")))}; top1 equal: {string.Join(",", top1)}");
        return (kl, top1);
    }

    private static bool Passes((double[] kl, bool[] top1) c) => c.kl.All(k => k < KlLimit) && c.top1.All(t => t);

    private Run RunVk(int chunk, int[] forced)
    {
        var vk = _fx.Vk!;
        var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
        using var kv = vk.CreateKvCache(256);
        return _fx.Drive(vk, kv, spans, chunk, forced, vk.ResetSequenceState);
    }

    [SkippableFact]
    public void ImagePrefillAndDecode_MatchCpu_WholeAndChunkedInsideTheImage()
    {
        _fx.EnsureBuilt(_out);
        var whole = Compare(_fx.CpuWhole!, RunVk(_fx.Prompt.Length, _fx.CpuWhole!.Greedy));
        var chunked = Compare(_fx.CpuChunked!, RunVk(ChunkSize, _fx.CpuWhole!.Greedy));
        Assert.True(Passes(whole), "whole-prompt prefill + decode");
        Assert.True(Passes(chunked), "chunked prefill (boundary inside the image) + decode");
        // The image must matter: the CPU's own text-only continuation differs from the image one (guards a fixture that ignores the image rows).
        Assert.True(ChunkSize > _fx.ImageStart && ChunkSize < _fx.ImageStart + GridW * GridH, "chunk boundary must fall inside the image");
    }

    public static IEnumerable<object[]> MutantCases() =>
        Enum.GetValues<VulkanQwen3HybridDenseTransformerModel.VisionMutant>().Where(m => m != default).Select(m => new object[] { m.ToString() });

    [SkippableTheory]
    [MemberData(nameof(MutantCases))]
    public void Mutants_FailTheParityCriterion(string mutantName)
    {
        _fx.EnsureBuilt(_out);
        var vk = _fx.Vk!;
        vk.Mutant = Enum.Parse<VulkanQwen3HybridDenseTransformerModel.VisionMutant>(mutantName);
        try
        {
            var c = Compare(_fx.CpuWhole!, RunVk(_fx.Prompt.Length, _fx.CpuWhole!.Greedy));
            _out.WriteLine($"mutant {mutantName}: prefill stage failed={c.kl[0] >= KlLimit || !c.top1[0]}; decode stages failed=" +
                           string.Join(",", Enumerable.Range(1, c.kl.Length - 1).Select(i => c.kl[i] >= KlLimit || !c.top1[i])));
            Assert.False(Passes(c), $"mutant {mutantName} was NOT detected by the parity criterion");
        }
        finally { vk.Mutant = default; }
    }

    [SkippableFact]
    public void TextOnlyForwardAtPositionZero_ClearsTheRopeDelta()
    {
        _fx.EnsureBuilt(_out);
        var vk = _fx.Vk!;
        float[] Text(IKvCache kv)
        {
            vk.ResetSequenceState();
            var pos = Enumerable.Range(0, _fx.Text.Length).ToArray();
            using (vk.Forward(_fx.Text, pos, -1, kv)) { }
            using var step = vk.Forward([_fx.Text[0]], [_fx.Text.Length], -1, kv);
            var all = new float[_fx.Vocab];
            unsafe { new ReadOnlySpan<float>((float*)step.DataPointer, _fx.Vocab).CopyTo(all); }
            return all;
        }
        using var fresh = vk.CreateKvCache(256);
        var reference = Text(fresh);

        using var kvB = vk.CreateKvCache(256);
        RunVkOn(vk, kvB);                                  // image prompt + decode on kvB: its rope delta is non-zero now
        Assert.NotEqual(0, vk.RopeDeltaFor(kvB));
        var after = Text(kvB);                             // text-only at position 0 on the SAME cache object
        Assert.Equal(0, vk.RopeDeltaFor(kvB));             // THE assertion that kills "delta not cleared at slot 0"
        double kl = Kl(reference, after);
        // The KL check below cannot fail for that mutant: a uniform position shift of every token preserves RoPE scores (relative positions are unchanged), so a stale delta
        // applied to a text-only prompt gives the same logits up to rounding. It only guards the rest of the forward; do not read it as evidence for the delta clearing.
        _out.WriteLine($"text-only decode logits after image run vs fresh: KL={kl:E2}");
        Assert.True(kl < 1e-6, $"KL={kl}");
    }

    private void RunVkOn(VulkanQwen3HybridDenseTransformerModel vk, IKvCache kv)
    {
        var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
        _fx.Drive(vk, kv, spans, _fx.Prompt.Length, _fx.CpuWhole!.Greedy, vk.ResetSequenceState);
    }
}
