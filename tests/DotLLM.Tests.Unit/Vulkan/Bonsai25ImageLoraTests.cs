using DotLLM.Core.Attention;
using DotLLM.Core.Lora;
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
/// LoRA together with image input on Bonsai 2.5 (issue #2097): the real <c>Ternary-Bonsai-2.5-27B-Uncensored-LoRA</c> GGUF adapter (rank 1, 128 sites:
/// <c>attn_output</c>, <c>ssm_out</c>, <c>ffn_down</c>) on an image prompt, CPU and Vulkan, on the real PQ2_0 checkpoint with synthetic fixed-seed image embeddings
/// (the text path is under test, not the ViT).
/// </summary>
/// <remarks>
/// Each CPU run is teacher-forced over the BASE run's greedy tokens so every stage (final prefill row, then decode steps after the image) is directly comparable.
/// Mutants (LoRA skipped on image rows, skipped on text rows, applied twice) must each change the logits relative to the correct adapter run; the identity
/// arms (null adapter, zero-scale adapter) must be bit-identical to the base run, and the real adapter must NOT be (so the identity arms are able to fail).
/// </remarks>
[Trait("Category", "GPU")]
[Trait("Category", "RealModel")]
[Collection("VulkanKernels")]
public sealed class Bonsai25ImageLoraTests : IClassFixture<Bonsai25ImageLoraTests.Fixture>
{
    private const int GridW = 6, GridH = 4, DecodeSteps = 4;
    private const double VisionKlLimit = 3e-3;   // the existing Vulkan-vs-CPU image bound (VulkanQwen3HybridDenseImageTests)
    private readonly Fixture _fx;
    private readonly ITestOutputHelper _out;

    public Bonsai25ImageLoraTests(Fixture fx, ITestOutputHelper output) { _fx = fx; _out = output; }

    public sealed record Run(float[][] Logits, int[] Greedy);

    /// <summary>The adapter with a different effective scale (alpha is the knob; the factors are shared and never freed here).</summary>
    internal sealed class ScaledAdapter(ILoraAdapter inner, float alpha) : ILoraAdapter
    {
        public string Name => inner.Name + "@" + alpha;
        public int Rank => inner.Rank;
        public float Alpha => alpha;
        public IReadOnlyList<string> TargetModules => inner.TargetModules;
        public LoraLayerWeights? GetLayerWeights(int layerIndex, string projName, LoraRegion region = LoraRegion.Any) => inner.GetLayerWeights(layerIndex, projName, region);
        public bool IsCompatible(ModelConfig baseConfig) => inner.IsCompatible(baseConfig);
        public IReadOnlyList<(int Layer, string Proj, LoraRegion Region, LoraLayerWeights Weights)>? EnumerateWeights() => inner.EnumerateWeights();
        public void Dispose() { }
    }

    public sealed class Fixture : IDisposable
    {
        public string? Path { get; }
        public string? AdapterPath { get; }
        public string SpvDir = "";
        public int[] Prompt = [];
        public int ImageStart;
        public ImageEmbeddings? Image;
        public LoraAdapter? Adapter;
        public IDictionary<string, Run> Cpu { get; } = new Dictionary<string, Run>();
        public VulkanQwen3HybridDenseTransformerModel? Vk;
        private VulkanDevice? _device;
        private GgufFile? _gguf;
        public int Vocab;
        private bool _built;

        public Fixture()
        {
            Path = TestFixtureResolver.ResolveFile("DOTLLM_BONSAI2_MTP_GGUF", "prism-ml", "Ternary-Bonsai-2.5-27B-GGUF", "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf").Path;
            AdapterPath = TestFixtureResolver.ResolveFile("DOTLLM_BONSAI25_LORA_GGUF", "AtomicChat", "Ternary-Bonsai-2.5-27B-Uncensored-LoRA-GGUF",
                "Ternary-Bonsai-2.5-27B-Uncensored-LoRA.gguf").Path;
        }

        public void EnsureBuilt(ITestOutputHelper log, bool vulkan)
        {
            if (!_built)
            {
                Skip.If(Path is null, "Bonsai 2.5 checkpoint not found (set DOTLLM_BONSAI2_MTP_GGUF or populate the HF hub cache).");
                Skip.If(AdapterPath is null, "Bonsai 2.5 LoRA adapter not found (set DOTLLM_BONSAI25_LORA_GGUF or `hf download AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-LoRA-GGUF`).");
                using var gguf = GgufFile.Open(Path!);
                var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
                Vocab = config.VocabSize;
                var tok = GgufBpeTokenizerFactory.Load(gguf.Metadata);
                int[] pre = tok.Encode("<|im_start|>user\n<|vision_start|>");
                int[] pad = tok.Encode("<|image_pad|>");
                Assert.Single(pad);
                int[] post = tok.Encode("<|vision_end|>Describe.<|im_end|>\n<|im_start|>assistant\n");
                (Prompt, int[] starts) = ImagePlaceholders.Expand(pre.Concat(pad).Concat(post).ToArray(), pad[0], [GridW * GridH]);
                ImageStart = starts[0];
                Image = MakeImage();
                Adapter = GgufLoraAdapterLoader.Load("bonsai25-uncensored", AdapterPath!, config);
                log.WriteLine($"prompt {Prompt.Length} tokens, image rows {ImageStart}..{ImageStart + GridW * GridH}; adapter rank {Adapter.Rank} alpha {Adapter.Alpha} sites {Adapter.EnumerateWeights()!.Count}");

                var sw = System.Diagnostics.Stopwatch.StartNew();
                var spans = new[] { new ImageSpan(ImageStart, Image) };
                using (var cpu = (Qwen3HybridDenseTransformerModel)ModelLoader.CreateCpuModelFromGguf(gguf, config))
                {
                    log.WriteLine($"cpu load {sw.Elapsed.TotalSeconds:F0}s");
                    Cpu["base"] = Drive(cpu, NewKv(cpu, config), spans, null, null, cpu.ResetSequenceState);
                    int[] forced = Cpu["base"].Greedy;
                    Cpu["null"] = Drive(cpu, NewKv(cpu, config), spans, null, forced, cpu.ResetSequenceState, viaAdapterOverload: true);
                    Cpu["zero"] = Drive(cpu, NewKv(cpu, config), spans, new ScaledAdapter(Adapter, 0f), forced, cpu.ResetSequenceState);
                    Cpu["lora"] = Drive(cpu, NewKv(cpu, config), spans, Adapter, forced, cpu.ResetSequenceState);
                    Cpu["lora2x"] = Drive(cpu, NewKv(cpu, config), spans, new ScaledAdapter(Adapter, Adapter.Alpha * 2), forced, cpu.ResetSequenceState);
                    foreach (var (name, m) in new[] { ("skipImage", Qwen3HybridDenseTransformerModel.LoraMutant.SkipImageRows),
                                                      ("skipText", Qwen3HybridDenseTransformerModel.LoraMutant.SkipTextRows),
                                                      ("twice", Qwen3HybridDenseTransformerModel.LoraMutant.ApplyTwice) })
                    {
                        cpu.LoraMut = m;
                        try { Cpu[name] = Drive(cpu, NewKv(cpu, config), spans, Adapter, forced, cpu.ResetSequenceState); }
                        finally { cpu.LoraMut = Qwen3HybridDenseTransformerModel.LoraMutant.None; }
                    }
                    log.WriteLine($"cpu runs done {sw.Elapsed.TotalSeconds:F0}s; greedy base {string.Join(",", Cpu["base"].Greedy)} lora {string.Join(",", Cpu["lora"].Greedy)}");
                }
                _built = true;
            }
            if (vulkan && Vk is null)
            {
                VulkanMatMulF32KernelTests.SkipIfUnavailable(out SpvDir);
                var sw = System.Diagnostics.Stopwatch.StartNew();
                _gguf = GgufFile.Open(Path!);
                var config = GgufModelConfigExtractor.Extract(_gguf.Metadata);
                _device = VulkanDevice.Create();
                Vk = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(_device, _gguf, config, SpvDir);
                log.WriteLine($"vulkan load {sw.Elapsed.TotalSeconds:F0}s");
            }
        }

        private static IKvCache NewKv(Qwen3HybridDenseTransformerModel m, DotLLM.Core.Models.ModelConfig c) => new SimpleKvCache(m.AttentionLayerCount, c.NumKvHeads, c.HeadDim, 256);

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

        /// <summary>Whole-prompt image prefill, then <see cref="DecodeSteps"/> decode steps (greedy, or teacher-forced), all with <paramref name="adapter"/>.</summary>
        public Run Drive(IImageInputModel model, IKvCache kv, ImageSpan[] spans, ILoraAdapter? adapter, int[]? forced, Action reset, bool viaAdapterOverload = false)
        {
            reset();
            var logits = new List<float[]>();
            var pos = Enumerable.Range(0, Prompt.Length).ToArray();
            using (var t = (adapter is null && !viaAdapterOverload)
                       ? model.ForwardWithImages(Prompt, pos, -1, spans, kv, lastTokenLogitsOnly: true)
                       : model.ForwardWithImages(Prompt, pos, -1, spans, kv, lastTokenLogitsOnly: true, adapter))
                logits.Add(LastRow(t));
            var greedy = new List<int> { Argmax(logits[0]) };
            for (int s = 0; s < DecodeSteps; s++)
            {
                int tok = forced is null ? greedy[^1] : forced[s];
                using var step = adapter is null && !viaAdapterOverload
                    ? ((IModel)model).Forward([tok], [Prompt.Length + s], -1, kv)
                    : ((IModel)model).Forward([tok], [Prompt.Length + s], -1, kv, adapter);
                logits.Add(LastRow(step));
                greedy.Add(Argmax(logits[^1]));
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
            Adapter?.Dispose();
        }
    }

    internal static int Argmax(float[] a) { int b = 0; for (int i = 1; i < a.Length; i++) if (a[i] > a[b]) b = i; return b; }

    internal static double Kl(float[] p, float[] q)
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

    private static double MaxAbs(Run a, Run b)
    {
        double m = 0;
        for (int s = 0; s < a.Logits.Length; s++)
            for (int i = 0; i < a.Logits[s].Length; i++) m = Math.Max(m, Math.Abs(a.Logits[s][i] - b.Logits[s][i]));
        return m;
    }

    private static double MaxKl(Run a, Run b) => Enumerable.Range(0, a.Logits.Length).Max(s => Kl(a.Logits[s], b.Logits[s]));

    private static bool BitIdentical(Run a, Run b)
    {
        for (int s = 0; s < a.Logits.Length; s++)
            if (!a.Logits[s].AsSpan().SequenceEqual(b.Logits[s])) return false;
        return true;
    }

    [SkippableFact]
    public void Cpu_NullAndZeroScaleAdapter_AreBitIdenticalToNoLora_ButTheRealAdapterIsNot()
    {
        _fx.EnsureBuilt(_out, vulkan: false);
        var c = _fx.Cpu;
        _out.WriteLine($"max|dLogit| vs base: null {MaxAbs(c["base"], c["null"]):E2}, zero-scale {MaxAbs(c["base"], c["zero"]):E2}, real adapter {MaxAbs(c["base"], c["lora"]):E2} (max KL {MaxKl(c["base"], c["lora"]):E2})");
        Assert.True(BitIdentical(c["base"], c["null"]), "a null adapter through the adapter overload must be bit-identical to no LoRA");
        Assert.True(BitIdentical(c["base"], c["zero"]), "a zero-scale adapter must be bit-identical to no LoRA");
        // The control: the same comparison must be able to fail. The real adapter changes the output at every stage (prefill row and each decode step).
        for (int s = 0; s < c["base"].Logits.Length; s++)
            Assert.False(c["base"].Logits[s].AsSpan().SequenceEqual(c["lora"].Logits[s]), $"the real adapter left stage {s} unchanged");
    }

    [SkippableFact]
    public void Cpu_RealAdapter_ChangesImageRequestOutput_ScalesWithAlpha()
    {
        _fx.EnsureBuilt(_out, vulkan: false);
        var c = _fx.Cpu;
        double k1 = MaxKl(c["base"], c["lora"]), k2 = MaxKl(c["base"], c["lora2x"]);
        _out.WriteLine($"KL(base||lora) {k1:E3}  KL(base||lora x2) {k2:E3}");
        Assert.True(k1 > 1e-4, $"the adapter must visibly move the distribution on an image request (KL {k1:E2})");
        Assert.True(k2 > k1, "doubling the scale must move it further (substitution: a different scale gives a different result)");
    }

    [SkippableTheory]
    [InlineData("skipImage")]
    [InlineData("skipText")]
    [InlineData("twice")]
    public void Cpu_Mutants_ChangeTheOutput(string mutant)
    {
        _fx.EnsureBuilt(_out, vulkan: false);
        var c = _fx.Cpu;
        double kl = MaxKl(c["lora"], c[mutant]);
        double effect = MaxKl(c["base"], c["lora"]);
        _out.WriteLine($"{mutant}: max KL(correct||mutant) {kl:E3} (adapter effect {effect:E3}); max|dLogit| {MaxAbs(c["lora"], c[mutant]):E2}");
        Assert.False(BitIdentical(c["lora"], c[mutant]), $"the {mutant} mutant must not reproduce the correct adapter output");
        Assert.True(kl > 1e-6, $"{mutant} mutant too close to the correct run (KL {kl:E2}): the test could not catch it");
    }

    [SkippableFact]
    public void Vulkan_ImagePlusLora_MatchesCpu_WithinVisionKlBound()
    {
        _fx.EnsureBuilt(_out, vulkan: true);
        var vk = _fx.Vk!;
        var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
        using var kv = vk.CreateKvCache(256);
        var forced = _fx.Cpu["base"].Greedy;
        var run = _fx.Drive(vk, kv, spans, _fx.Adapter, forced, vk.ResetSequenceState);
        var cpu = _fx.Cpu["lora"];
        var kls = Enumerable.Range(0, cpu.Logits.Length).Select(s => Kl(cpu.Logits[s], run.Logits[s])).ToArray();
        _out.WriteLine($"Vulkan-vs-CPU KL per stage (adapter on): {string.Join(" ", kls.Select(k => k.ToString("E2")))}");
        Assert.All(kls, k => Assert.True(k < VisionKlLimit, $"KL {k:E2} over the vision bound {VisionKlLimit:E1}"));
        for (int s = 0; s < kls.Length; s++) Assert.Equal(Argmax(cpu.Logits[s]), Argmax(run.Logits[s]));
        // Discrimination: the adapter-off Vulkan run must sit farther from the adapter-on CPU run than the adapter-on Vulkan run does.
        using var kv2 = vk.CreateKvCache(256);
        var off = _fx.Drive(vk, kv2, spans, null, forced, vk.ResetSequenceState);
        double klOff = Enumerable.Range(0, cpu.Logits.Length).Max(s => Kl(cpu.Logits[s], off.Logits[s]));
        _out.WriteLine($"control: Vulkan adapter OFF vs CPU adapter ON max KL {klOff:E2} (adapter ON {kls.Max():E2})");
        Assert.True(klOff > 5 * kls.Max(), "the parity comparison could not tell an applied adapter from a dropped one");
    }

    [SkippableFact]
    public void Vulkan_NullAndZeroScaleAdapter_AreBitIdenticalToNoLora()
    {
        _fx.EnsureBuilt(_out, vulkan: true);
        var vk = _fx.Vk!;
        var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
        var forced = _fx.Cpu["base"].Greedy;
        using var kvA = vk.CreateKvCache(256);
        var off = _fx.Drive(vk, kvA, spans, null, forced, vk.ResetSequenceState);
        using var kvB = vk.CreateKvCache(256);
        var nul = _fx.Drive(vk, kvB, spans, null, forced, vk.ResetSequenceState, viaAdapterOverload: true);
        using var kvC = vk.CreateKvCache(256);
        var zero = _fx.Drive(vk, kvC, spans, new ScaledAdapter(_fx.Adapter!, 0f), forced, vk.ResetSequenceState);
        using var kvD = vk.CreateKvCache(256);
        var real = _fx.Drive(vk, kvD, spans, _fx.Adapter, forced, vk.ResetSequenceState);
        _out.WriteLine($"Vulkan max|dLogit| vs off: null {MaxAbs(off, nul):E2}, zero {MaxAbs(off, zero):E2}, real {MaxAbs(off, real):E2}");
        Assert.True(BitIdentical(off, nul), "null adapter through the adapter overload must be bit-identical on Vulkan");
        Assert.True(BitIdentical(off, zero), "zero-scale adapter must be bit-identical on Vulkan");
        Assert.False(BitIdentical(off, real), "the real adapter must change the Vulkan output (control)");
    }
}
