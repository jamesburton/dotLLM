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
    internal const int DecodeStepsPublic = DecodeSteps;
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
        public int[] Text = [];                    // the same prompt without the image rows
        public LoraAdapter? AdapterF32, AdapterBf16;   // measurement controls: the factors kept F32 / narrowed to BF16 (the shipping Adapter holds F16, precision rule 1)
        public LoraAdapter? Synth16, Synth32;           // #2110 tmp-precision study: all-site synthetic adapters of rank 16 / 32 (long x.B sums)
        public LoraAdapter? Synth, SynthInput;          // synthetic adapters: all 12 site kinds, and the input-side sites only (q/k/v, in_proj_*, gate/up)
        public ModelConfig? Config;
        public IDictionary<string, (double Pre, double Post, long N)> Oracle { get; } = new Dictionary<string, (double Pre, double Post, long N)>();
        public int ImageStart;
        public ImageEmbeddings? Image;
        public LoraAdapter? Adapter;
        public IDictionary<string, Run> Cpu { get; } = new Dictionary<string, Run>();
        public VulkanQwen3HybridDenseTransformerModel? Vk;
        private VulkanDevice? _device;
        private GgufFile? _gguf;
        public int Vocab;
        public double CpuConsistencyBase, CpuConsistencyLora;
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
                Text = pre.Concat(post).ToArray();
                Image = MakeImage();
                Adapter = GgufLoraAdapterLoader.Load("bonsai25-uncensored", AdapterPath!, config);
                AdapterF32 = GgufLoraAdapterLoader.Load("bonsai25-uncensored-f32", AdapterPath!, config, narrowF32ToF16: false);
                AdapterBf16 = Narrowed(AdapterF32, LoraWeightDType.BF16);
                Synth = BuildSynthetic(config, inputOnly: false, aStd: 0.02);
                SynthInput = BuildSynthetic(config, inputOnly: true, aStd: 0.1);
                Config = config;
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
                    // Precision study (rule 1): factors stored as F16 / BF16 vs F32, image and text-only prompts, CPU reference.
                    Cpu["lora_f32"] = Drive(cpu, NewKv(cpu, config), spans, AdapterF32, forced, cpu.ResetSequenceState);
                    Cpu["lora_bf16"] = Drive(cpu, NewKv(cpu, config), spans, AdapterBf16, forced, cpu.ResetSequenceState);
                    Cpu["text_lora"] = DriveText(cpu, NewKv(cpu, config), Adapter, null, cpu.ResetSequenceState);
                    int[] tforced = Cpu["text_lora"].Greedy;
                    Cpu["text_lora_f32"] = DriveText(cpu, NewKv(cpu, config), AdapterF32, tforced, cpu.ResetSequenceState);
                    // Reviewer oracle: the adapter removes ONE direction r (= -lora_b, unit norm, the same at every site) from every residual writer, so |r . y| after the adapted
                    // ffn_down / ssm_out / attn_output must collapse. Observed through the site tap on a real text prompt, shipping (F16) factors.
                    CollectOracle(cpu, NewKv(cpu, config));
                    // Synthetic all-12-site adapter (q/k/v, in_proj_*, gate/up included) on CPU, image and text.
                    Cpu["synth_img"] = Drive(cpu, NewKv(cpu, config), spans, Synth, forced, cpu.ResetSequenceState);
                    Cpu["synth_text"] = DriveText(cpu, NewKv(cpu, config), Synth, tforced, cpu.ResetSequenceState);
                    Cpu["sin_img"] = Drive(cpu, NewKv(cpu, config), spans, SynthInput, forced, cpu.ResetSequenceState);
                    Cpu["sin_text"] = DriveText(cpu, NewKv(cpu, config), SynthInput, tforced, cpu.ResetSequenceState);
                    // path=weight: a weighted view must equal the inner adapter at the same effective scale (and keep every site).
                    Cpu["text_w2"] = DriveText(cpu, NewKv(cpu, config), new ScaledLoraAdapter(Adapter, 2f), tforced, cpu.ResetSequenceState);
                    Cpu["text_a2"] = DriveText(cpu, NewKv(cpu, config), new ScaledAdapter(Adapter, Adapter.Alpha * 2f), tforced, cpu.ResetSequenceState);
                    Cpu["text_lora_bf16"] = DriveText(cpu, NewKv(cpu, config), AdapterBf16, tforced, cpu.ResetSequenceState);
                    Cpu["text_base"] = DriveText(cpu, NewKv(cpu, config), null, tforced, cpu.ResetSequenceState);
                    // Decode-vs-prefill consistency of the SAME model with and without the adapter (the LoRA delta must not depend on how the rows were batched).
                    var (o0, d0) = Consistency(cpu, NewKv(cpu, config), NewKv(cpu, config), null, cpu.ResetSequenceState);
                    var (o1, d1) = Consistency(cpu, NewKv(cpu, config), NewKv(cpu, config), Adapter, cpu.ResetSequenceState);
                    CpuConsistencyBase = Kl(o0, d0); CpuConsistencyLora = Kl(o1, d1);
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

        /// <summary>The Vulkan model, prompts, image and adapters only (no CPU reference runs): for the #2110 tmp-precision study, which compares Vulkan with Vulkan.</summary>
        public void EnsureVulkanOnly(ITestOutputHelper log)
        {
            if (Vk is not null) return;
            Skip.If(Path is null, "Bonsai 2.5 checkpoint not found.");
            Skip.If(AdapterPath is null, "Bonsai 2.5 LoRA adapter not found.");
            VulkanMatMulF32KernelTests.SkipIfUnavailable(out SpvDir);
            _gguf = GgufFile.Open(Path!);
            var config = GgufModelConfigExtractor.Extract(_gguf.Metadata);
            Vocab = config.VocabSize;
            var tok = GgufBpeTokenizerFactory.Load(_gguf.Metadata);
            int[] pre = tok.Encode("<|im_start|>user\n<|vision_start|>");
            int[] pad = tok.Encode("<|image_pad|>");
            int[] post = tok.Encode("<|vision_end|>Describe.<|im_end|>\n<|im_start|>assistant\n");
            (Prompt, int[] starts) = ImagePlaceholders.Expand(pre.Concat(pad).Concat(post).ToArray(), pad[0], [GridW * GridH]);
            ImageStart = starts[0];
            Text = pre.Concat(post).ToArray();
            Image = MakeImage();
            Adapter = GgufLoraAdapterLoader.Load("bonsai25-uncensored", AdapterPath!, config);
            Synth16 = BuildSynthetic(config, inputOnly: false, aStd: 0.02, rank: 16);
            Synth32 = BuildSynthetic(config, inputOnly: false, aStd: 0.02, rank: 32);
            Config = config;
            _device = VulkanDevice.Create();
            Vk = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(_device, _gguf, config, SpvDir);
            log.WriteLine($"vulkan-only fixture ready: prompt {Prompt.Length} tokens, text {Text.Length}");
        }

        private unsafe void CollectOracle(Qwen3HybridDenseTransformerModel cpu, IKvCache kv)
        {
            var any = Adapter!.EnumerateWeights()!.First(e => e.Proj == "ffn_down" || e.Proj == "down_proj");
            int n = any.Weights.OutputDim;
            var r = new float[n];
            double nrm = 0;
            for (int i = 0; i < n; i++) { r[i] = -(float)((Half*)any.Weights.AHandle)[i]; nrm += (double)r[i] * r[i]; }
            nrm = Math.Sqrt(nrm);
            for (int i = 0; i < n; i++) r[i] /= (float)nrm;
            Oracle["r_norm_before_normalising"] = (nrm, nrm, 1);
            cpu.LoraSiteTap = (layer, proj, y, rows, outDim, after) =>
            {
                if (proj is not ("down_proj" or "out_proj" or "o_proj")) return;
                double acc = 0;
                for (int t = 0; t < rows; t++)
                {
                    double d = 0;
                    float* row = (float*)y + (long)t * outDim;
                    for (int i = 0; i < outDim; i++) d += r[i] * row[i];
                    acc += Math.Abs(d);
                }
                var cur = Oracle.TryGetValue(proj, out var prev) ? prev : default;
                Oracle[proj] = after ? (cur.Pre, cur.Post + acc, cur.N + rows) : (cur.Pre + acc, cur.Post, cur.N);
            };
            try { DriveText(cpu, kv, Adapter, null, cpu.ResetSequenceState); }
            finally { cpu.LoraSiteTap = null; }
        }

        internal static unsafe LoraAdapter BuildSynthetic(ModelConfig c, bool inputOnly, double aStd, int rank = 2)
        {
            var g = c.GdnConfig!.Value;
            var kinds = c.HybridLayout!.LayerKind;
            int H = c.HiddenSize, qOut = c.NumAttentionHeads * c.HeadDim, kvOut = c.NumKvHeads * c.HeadDim, inter = c.IntermediateSize, vDim = g.NVHead * g.DState;
            int Rank = rank;
            var syn = new LoraAdapter(inputOnly ? "synthetic-input-sites" : rank == 2 ? "synthetic-all-sites" : $"synthetic-all-sites-r{rank}", Rank, Rank, ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "gate_proj", "up_proj", "down_proj"]);
            var rng = new Random(2097);
            double Gauss() { double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble(); return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2); }
            void Add(int layer, string proj, int inDim, int outDim)
            {
                long bn = (long)Rank * inDim, an = (long)outDim * Rank;
                nint b = LoraAdapter.AllocAligned(bn), a = LoraAdapter.AllocAligned(an);
                for (long i = 0; i < bn; i++) ((float*)b)[i] = (float)(Gauss() / Math.Sqrt(inDim));   // x B ~ O(1) for a unit-scale activation
                for (long i = 0; i < an; i++) ((float*)a)[i] = (float)(Gauss() * aStd);
                syn.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, inDim, outDim));
            }
            for (int l = 0; l < kinds.Length; l++)
            {
                if (kinds[l] == HybridLayerKind.GatedDeltaNet)
                {
                    Add(l, "in_proj_qkv", H, (2 * g.NKHead + g.NVHead) * g.DState);
                    Add(l, "in_proj_z", H, vDim);
                    Add(l, "in_proj_a", H, g.NVHead);
                    Add(l, "in_proj_b", H, g.NVHead);
                    if (!inputOnly) Add(l, "out_proj", vDim, H);
                }
                else
                {
                    Add(l, "q_proj", H, 2 * qOut);
                    Add(l, "k_proj", H, kvOut);
                    Add(l, "v_proj", H, kvOut);
                    if (!inputOnly) Add(l, "o_proj", qOut, H);
                }
                Add(l, "gate_proj", H, inter);
                Add(l, "up_proj", H, inter);
                if (!inputOnly) Add(l, "down_proj", inter, H);
            }
            return syn;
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

        /// <summary>Text-only prompt (no image rows) through the plain adapter forward, then <see cref="DecodeSteps"/> decode steps.</summary>
        public Run DriveText(IModel model, IKvCache kv, ILoraAdapter? adapter, int[]? forced, Action reset)
        {
            reset();
            var logits = new List<float[]>();
            var pos = Enumerable.Range(0, Text.Length).ToArray();
            using (var t = adapter is null ? model.Forward(Text, pos, -1, kv) : model.Forward(Text, pos, -1, kv, adapter)) logits.Add(LastRow(t));
            var greedy = new List<int> { Argmax(logits[0]) };
            for (int s = 0; s < DecodeSteps; s++)
            {
                int tok = forced is null ? greedy[^1] : forced[s];
                using var step = adapter is null ? model.Forward([tok], [Text.Length + s], -1, kv) : model.Forward([tok], [Text.Length + s], -1, kv, adapter);
                logits.Add(LastRow(step));
                greedy.Add(Argmax(logits[^1]));
            }
            return new Run(logits.ToArray(), greedy.ToArray());
        }

        /// <summary>
        /// Last-row logits of text + one more token computed (a) in one prefill and (b) as a prefill of the text then a single decode step, for the same adapter.
        /// </summary>
        public (float[] OneShot, float[] ViaDecode) Consistency(IModel model, IKvCache kvA, IKvCache kvB, ILoraAdapter? adapter, Action reset)
        {
            int next = 198;
            int[] all = Text.Concat([next]).ToArray();
            reset();
            float[] one;
            using (var t = adapter is null ? model.Forward(all, Enumerable.Range(0, all.Length).ToArray(), -1, kvA) : model.Forward(all, Enumerable.Range(0, all.Length).ToArray(), -1, kvA, adapter)) one = LastRow(t);
            reset();
            using (var t = adapter is null ? model.Forward(Text, Enumerable.Range(0, Text.Length).ToArray(), -1, kvB) : model.Forward(Text, Enumerable.Range(0, Text.Length).ToArray(), -1, kvB, adapter)) { }
            float[] dec;
            using (var t = adapter is null ? model.Forward([next], [Text.Length], -1, kvB) : model.Forward([next], [Text.Length], -1, kvB, adapter)) dec = LastRow(t);
            return (one, dec);
        }

        /// <summary>A copy of <paramref name="src"/> with its factors stored as <paramref name="dt"/> (F16 / BF16, round to nearest even).</summary>
        private static unsafe LoraAdapter Narrowed(LoraAdapter src, LoraWeightDType dt)
        {
            var dst = new LoraAdapter(src.Name + "-" + dt, src.Rank, src.Alpha, src.TargetModules);
            foreach (var (layer, proj, _, w) in src.EnumerateWeights()!)
            {
                nint Conv(nint host, long n)
                {
                    nint d = (nint)System.Runtime.InteropServices.NativeMemory.AlignedAlloc((nuint)(n * 2), 64);
                    for (long i = 0; i < n; i++)
                    {
                        float v = ((float*)host)[i];
                        if (dt == LoraWeightDType.F16) ((Half*)d)[i] = (Half)v;
                        else { uint u = BitConverter.SingleToUInt32Bits(v); u += 0x7FFFu + ((u >> 16) & 1u); ((ushort*)d)[i] = (ushort)(u >> 16); }
                    }
                    return d;
                }
                dst.AddLayerWeights(layer, proj, new LoraLayerWeights(Conv(w.AHandle, (long)w.OutputDim * src.Rank), Conv(w.BHandle, (long)src.Rank * w.InputDim), w.InputDim, w.OutputDim, dt));
            }
            return dst;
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
            AdapterF32?.Dispose();
            Synth?.Dispose();
            SynthInput?.Dispose();
            AdapterBf16?.Dispose();
            Synth16?.Dispose();
            Synth32?.Dispose();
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

    private static (double MaxKl, double MaxAbs) Diff(Run a, Run b) => (MaxKl(a, b), MaxAbs(a, b));

    [SkippableFact]
    public void Cpu_FactorPrecisionStudy_F16AndBf16Factors_VsF32()
    {
        _fx.EnsureBuilt(_out, vulkan: false);
        var c = _fx.Cpu;
        foreach (var (name, f32, f16, bf16) in new[] { ("image", "lora_f32", "lora", "lora_bf16"), ("text", "text_lora_f32", "text_lora", "text_lora_bf16") })
        {
            var d16 = Diff(c[f32], c[f16]); var db = Diff(c[f32], c[bf16]);
            double effect = MaxKl(c[name == "image" ? "base" : "text_base"], c[f32]);   // f32 = the F32-factor control arm
            _out.WriteLine($"CPU {name}: F16 factors vs F32 max KL {d16.MaxKl:E2} max|dlogit| {d16.MaxAbs:E2}; BF16 max KL {db.MaxKl:E2} max|dlogit| {db.MaxAbs:E2}; (adapter effect KL {effect:E2})");
            Assert.True(d16.MaxKl < VisionKlLimit, $"F16 factors lose too much on {name}: KL {d16.MaxKl:E2}");
            Assert.True(db.MaxKl < VisionKlLimit, $"BF16 factors lose too much on {name}: KL {db.MaxKl:E2}");
        }
    }

    [SkippableFact]
    public void Vulkan_FactorFormatStudy_AndBytes()
    {
        _fx.EnsureBuilt(_out, vulkan: true);
        var vk = _fx.Vk!;
        var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
        var forced = _fx.Cpu["base"].Greedy;
        var tforced = _fx.Cpu["text_lora"].Greedy;
        var img = new Dictionary<VulkanLoraAdapter.FactorFormat, Run>();
        var txt = new Dictionary<VulkanLoraAdapter.FactorFormat, Run>();
        foreach (var f in new[] { VulkanLoraAdapter.FactorFormat.F32, VulkanLoraAdapter.FactorFormat.F16, VulkanLoraAdapter.FactorFormat.BF16 })
        {
            vk.FactorFormatOverride = f;
            using (var kv = vk.CreateKvCache(256)) img[f] = _fx.Drive(vk, kv, spans, _fx.AdapterF32, forced, vk.ResetSequenceState);
            long bytes = vk.LastLoraDeviceBytes;
            using (var kv = vk.CreateKvCache(256)) txt[f] = _fx.DriveText(vk, kv, _fx.AdapterF32, tforced, vk.ResetSequenceState);
            _out.WriteLine($"Vulkan {f}: device bytes {bytes:N0} ({bytes / 1048576.0:F2} MiB)");
        }
        vk.FactorFormatOverride = null;
        var failures = new List<string>();
        foreach (var (name, runs, cpu32) in new[] { ("image", img, _fx.Cpu["lora_f32"]), ("text", txt, _fx.Cpu["text_lora_f32"]) })
        {
            var f32 = runs[VulkanLoraAdapter.FactorFormat.F32];
            _out.WriteLine($"Vulkan {name}: F32 factors vs CPU F32 max KL {MaxKl(cpu32, f32):E2}");
            foreach (var f in new[] { VulkanLoraAdapter.FactorFormat.F16, VulkanLoraAdapter.FactorFormat.BF16 })
            {
                var dv = Diff(f32, runs[f]); var dc = Diff(cpu32, runs[f]);
                _out.WriteLine($"Vulkan {name}: {f} vs Vulkan-F32 max KL {dv.MaxKl:E2} max|dlogit| {dv.MaxAbs:E2}; vs CPU-F32 max KL {dc.MaxKl:E2} max|dlogit| {dc.MaxAbs:E2}");
                if (dc.MaxKl >= VisionKlLimit) failures.Add($"{name} {f}: KL vs CPU {dc.MaxKl:E2}");
            }
        }
        Assert.Empty(failures);
    }

    [SkippableTheory]
    [InlineData("twice")]
    [InlineData("skipAll")]
    public void Vulkan_Mutants_ChangeTheOutput(string mutant)
    {
        _fx.EnsureBuilt(_out, vulkan: true);
        var vk = _fx.Vk!;
        var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
        var forced = _fx.Cpu["base"].Greedy;
        using var kv0 = vk.CreateKvCache(256);
        var correct = _fx.Drive(vk, kv0, spans, _fx.Adapter, forced, vk.ResetSequenceState);
        vk.LoraMut = mutant == "twice" ? VulkanQwen3HybridDenseTransformerModel.LoraMutantVk.ApplyTwice : VulkanQwen3HybridDenseTransformerModel.LoraMutantVk.SkipAll;
        Run mut;
        try { using var kv1 = vk.CreateKvCache(256); mut = _fx.Drive(vk, kv1, spans, _fx.Adapter, forced, vk.ResetSequenceState); }
        finally { vk.LoraMut = VulkanQwen3HybridDenseTransformerModel.LoraMutantVk.None; }
        double kl = MaxKl(correct, mut);
        _out.WriteLine($"Vulkan {mutant}: max KL(correct||mutant) {kl:E3}");
        Assert.False(BitIdentical(correct, mut));
        Assert.True(kl > 1e-3, $"Vulkan {mutant} mutant too close to the correct run (KL {kl:E2})");
    }

    private static string PerStage(Run a, Run b) => string.Join(" ", Enumerable.Range(0, a.Logits.Length).Select(i => Kl(a.Logits[i], b.Logits[i]).ToString("E1")));

    /// <summary>
    /// Diagnostic for the LoRA-induced logit change itself (independent of base-model numerics): per stage, ||(vkLora - vkOff) - (cpuLora - cpuBase)|| / ||cpuLora - cpuBase||,
    /// next to the no-adapter Vulkan-vs-CPU KL, and the per-stage KLs of the shipping comparison.
    /// </summary>
    [SkippableFact]
    public void Vulkan_Diagnostic_LoraDeltaVsCpuDelta()
    {
        _fx.EnsureBuilt(_out, vulkan: true);
        var vk = _fx.Vk!;
        var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
        var forced = _fx.Cpu["base"].Greedy;
        using var k0 = vk.CreateKvCache(256);
        var off = _fx.Drive(vk, k0, spans, null, forced, vk.ResetSequenceState);
        foreach (var f in new[] { VulkanLoraAdapter.FactorFormat.F32, VulkanLoraAdapter.FactorFormat.F16 })
        {
            vk.FactorFormatOverride = f;
            using var k1 = vk.CreateKvCache(256);
            var on = _fx.Drive(vk, k1, spans, _fx.Adapter, forced, vk.ResetSequenceState);
            var rel = new List<string>();
            for (int st = 0; st < on.Logits.Length; st++)
            {
                double num = 0, den = 0;
                for (int i = 0; i < on.Logits[st].Length; i++)
                {
                    double dv = on.Logits[st][i] - off.Logits[st][i], dc = _fx.Cpu["lora"].Logits[st][i] - _fx.Cpu["base"].Logits[st][i];
                    num += (dv - dc) * (dv - dc); den += dc * dc;
                }
                rel.Add(Math.Sqrt(num / den).ToString("E1"));
            }
            _out.WriteLine($"[{f}] relative error of the LoRA logit delta per stage (Vulkan vs CPU): {string.Join(" ", rel)}");
            _out.WriteLine($"[{f}] KL(cpuLora||vkLora) per stage: {PerStage(_fx.Cpu["lora"], on)}");
        }
        vk.FactorFormatOverride = null;
        _out.WriteLine($"no adapter: KL(cpuBase||vkOff) per stage: {PerStage(_fx.Cpu["base"], off)}");
        _out.WriteLine($"CPU F16 factors vs CPU F32 per stage: {PerStage(_fx.Cpu["lora_f32"], _fx.Cpu["lora"])}; BF16: {PerStage(_fx.Cpu["lora_f32"], _fx.Cpu["lora_bf16"])}");
        _out.WriteLine($"CPU text F16 vs F32 per stage: {PerStage(_fx.Cpu["text_lora_f32"], _fx.Cpu["text_lora"])}; BF16: {PerStage(_fx.Cpu["text_lora_f32"], _fx.Cpu["text_lora_bf16"])}");
    }

    [SkippableFact]
    public void Lora_DecodeAfterPrefill_MatchesOneShotPrefill_OnEachBackend()
    {
        _fx.EnsureBuilt(_out, vulkan: true);
        var vk = _fx.Vk!;
        using var kvA = vk.CreateKvCache(256); using var kvB = vk.CreateKvCache(256); using var kvC = vk.CreateKvCache(256); using var kvD = vk.CreateKvCache(256);
        var (o0, d0) = _fx.Consistency(vk, kvA, kvB, null, vk.ResetSequenceState);
        var (o1, d1) = _fx.Consistency(vk, kvC, kvD, _fx.Adapter, vk.ResetSequenceState);
        double vb = Kl(o0, d0), vl = Kl(o1, d1);
        _out.WriteLine($"decode-vs-one-shot KL: CPU base {_fx.CpuConsistencyBase:E2}, CPU lora {_fx.CpuConsistencyLora:E2}, Vulkan base {vb:E2}, Vulkan lora {vl:E2}");
        Assert.True(_fx.CpuConsistencyLora < 1e-3, $"CPU: decode after prefill disagrees with a one-shot prefill under the adapter ({_fx.CpuConsistencyLora:E2})");
        Assert.True(vl < 1e-3, $"Vulkan: decode after prefill disagrees with a one-shot prefill under the adapter ({vl:E2})");
    }

    /// <summary>Per-stage report for the image and the text-only prompt: adapter effect on each backend and the cross-backend agreement (prints everything, asserts nothing).</summary>
    [SkippableFact]
    public void Vulkan_Report_PerStageEffectAndAgreement_ImageAndText()
    {
        _fx.EnsureBuilt(_out, vulkan: true);
        var vk = _fx.Vk!;
        var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
        var forced = _fx.Cpu["base"].Greedy;
        var tforced = _fx.Cpu["text_lora"].Greedy;
        vk.FactorFormatOverride = VulkanLoraAdapter.FactorFormat.F32;
        Run vOff, vOn, tOff, tOn;
        using (var k = vk.CreateKvCache(256)) vOff = _fx.Drive(vk, k, spans, null, forced, vk.ResetSequenceState);
        using (var k = vk.CreateKvCache(256)) vOn = _fx.Drive(vk, k, spans, _fx.Adapter, forced, vk.ResetSequenceState);
        using (var k = vk.CreateKvCache(256)) tOff = _fx.DriveText(vk, k, null, tforced, vk.ResetSequenceState);
        using (var k = vk.CreateKvCache(256)) tOn = _fx.DriveText(vk, k, _fx.Adapter, tforced, vk.ResetSequenceState);
        vk.FactorFormatOverride = null;
        _out.WriteLine($"IMAGE adapter effect KL(off||on) CPU: {PerStage(_fx.Cpu["base"], _fx.Cpu["lora"])}");
        _out.WriteLine($"IMAGE adapter effect KL(off||on) Vulkan: {PerStage(vOff, vOn)}");
        _out.WriteLine($"IMAGE off CPU vs Vulkan: {PerStage(_fx.Cpu["base"], vOff)}");
        _out.WriteLine($"IMAGE on  CPU vs Vulkan: {PerStage(_fx.Cpu["lora"], vOn)}");
        _out.WriteLine($"TEXT adapter effect KL(off||on) CPU: {PerStage(_fx.Cpu["text_base"], _fx.Cpu["text_lora"])}");
        _out.WriteLine($"TEXT adapter effect KL(off||on) Vulkan: {PerStage(tOff, tOn)}");
        _out.WriteLine($"TEXT off CPU vs Vulkan: {PerStage(_fx.Cpu["text_base"], tOff)}");
        _out.WriteLine($"TEXT on  CPU vs Vulkan: {PerStage(_fx.Cpu["text_lora"], tOn)}");
        // The adapter must actually act on Vulkan (the plain Forward(adapter) overload once fell through to the IModel default and dropped it, which only the
        // text-only run exposed): wherever it moves the CPU distribution it moves the Vulkan one by a comparable amount, and the two adapter-on runs agree.
        var fails = new List<string>();
        foreach (var (tag, cOff, cOn, vOffR, vOnR) in new[] { ("image", _fx.Cpu["base"], _fx.Cpu["lora"], vOff, vOn), ("text", _fx.Cpu["text_base"], _fx.Cpu["text_lora"], tOff, tOn) })
            for (int st = 0; st < cOff.Logits.Length; st++)
            {
                double ce = Kl(cOff.Logits[st], cOn.Logits[st]), ve = Kl(vOffR.Logits[st], vOnR.Logits[st]), agree = Kl(cOn.Logits[st], vOnR.Logits[st]);
                if (ce > 1e-3 && ve < 0.1 * ce) fails.Add($"{tag} stage {st}: adapter effect CPU {ce:E1} but Vulkan {ve:E1}");
                if (agree >= VisionKlLimit) fails.Add($"{tag} stage {st}: Vulkan-vs-CPU with adapter KL {agree:E1}");
            }
        _out.WriteLine($"greedy IMAGE cpu-base {string.Join(",", _fx.Cpu["base"].Greedy)} cpu-lora {string.Join(",", _fx.Cpu["lora"].Greedy)} vk-off {string.Join(",", vOff.Greedy)} vk-on {string.Join(",", vOn.Greedy)}");
        Assert.Empty(fails);
    }

    [SkippableFact]
    public void Oracle_TheAdapterRemovesItsDirectionFromEveryResidualWriter_OnRealActivations()
    {
        _fx.EnsureBuilt(_out, vulkan: false);
        var o = _fx.Oracle;
        _out.WriteLine($"|r| of lora_b (F16) {o["r_norm_before_normalising"].Pre:F4}");
        var failures = new List<string>();
        foreach (var proj in new[] { "down_proj", "out_proj", "o_proj" })
        {
            var (pre, post, n) = o[proj];
            double mpre = pre / n, mpost = post / n;
            _out.WriteLine($"{proj}: mean |r.y| before {mpre:F4} after {mpost:F5} over {n} rows");
            if (mpre < 0.1) failures.Add($"{proj}: the base output barely contains the direction ({mpre:F3}), the oracle cannot discriminate");
            if (mpost > 2e-2) failures.Add($"{proj}: |r.y| after the adapter is {mpost:F4}, expected < 2e-2");
        }
        Assert.Empty(failures);
    }

    [SkippableFact]
    public void Real_Adapter_IsCompatibleWithTheBonsai25Config_ButAWrongShapeIsNot()
    {
        _fx.EnsureBuilt(_out, vulkan: false);
        Assert.True(_fx.Adapter!.IsCompatible(_fx.Config!), "the real adapter must pass the generic compatibility check (dotllm run --lora)");
        Assert.True(_fx.Synth!.IsCompatible(_fx.Config!), "all 12 site kinds, incl. the fused gated q and the GDN projections");
        using var bad = new LoraAdapter("bad", 1, 1, ["out_proj"]);
        bad.AddLayerWeights(0, "out_proj", new LoraLayerWeights(LoraAdapter.AllocAligned(7), LoraAdapter.AllocAligned(7), 7, 7));
        Assert.False(bad.IsCompatible(_fx.Config!), "control: a wrongly shaped GDN site must be rejected");
    }

    [SkippableFact]
    public void Synthetic_AllTwelveSiteAdapter_VulkanMatchesCpu_ImageAndText()
    {
        _fx.EnsureBuilt(_out, vulkan: true);
        var vk = _fx.Vk!;
        var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
        Run vi, vt;
        using (var k = vk.CreateKvCache(256)) vi = _fx.Drive(vk, k, spans, _fx.Synth, _fx.Cpu["base"].Greedy, vk.ResetSequenceState);
        using (var k = vk.CreateKvCache(256)) vt = _fx.DriveText(vk, k, _fx.Synth, _fx.Cpu["text_lora"].Greedy, vk.ResetSequenceState);
        _out.WriteLine($"synthetic effect KL(off||on) CPU image {PerStage(_fx.Cpu["base"], _fx.Cpu["synth_img"])}; text {PerStage(_fx.Cpu["text_base"], _fx.Cpu["synth_text"])}");
        _out.WriteLine($"synthetic CPU vs Vulkan image {PerStage(_fx.Cpu["synth_img"], vi)}; text {PerStage(_fx.Cpu["synth_text"], vt)}");
        var fails = new List<string>();
        foreach (var (tag, off, on, v) in new[] { ("image", _fx.Cpu["base"], _fx.Cpu["synth_img"], vi), ("text", _fx.Cpu["text_base"], _fx.Cpu["synth_text"], vt) })
        {
            Assert.True(MaxKl(off, on) > 1e-3, $"{tag}: the synthetic adapter must visibly act on CPU (control)");
            for (int st = 0; st < on.Logits.Length; st++)
            {
                double agree = Kl(on.Logits[st], v.Logits[st]);
                if (agree >= VisionKlLimit) fails.Add($"{tag} stage {st}: KL {agree:E1}");
            }
        }
        Assert.Empty(fails);
    }

    [SkippableFact]
    public void InputSideSites_CarryTheDelta_OnVulkan_AndTheSkipInputSideMutantDies()
    {
        _fx.EnsureBuilt(_out, vulkan: true);
        var vk = _fx.Vk!;
        var spans = new[] { new ImageSpan(_fx.ImageStart, _fx.Image!) };
        var forced = _fx.Cpu["base"].Greedy;
        var tforced = _fx.Cpu["text_lora"].Greedy;
        double effImg = MaxKl(_fx.Cpu["base"], _fx.Cpu["sin_img"]), effText = MaxKl(_fx.Cpu["text_base"], _fx.Cpu["sin_text"]);
        _out.WriteLine($"input-sites-only adapter, CPU effect KL(off||on): image {effImg:E2}, text {effText:E2}");
        Assert.True(effImg > 3e-2 && effText > 3e-2, "the input-sites-only adapter must act far above the 3e-3 parity bound for the mutant to be detectable");
        Run goodI, goodT, badI, badT;
        using (var k = vk.CreateKvCache(256)) goodI = _fx.Drive(vk, k, spans, _fx.SynthInput, forced, vk.ResetSequenceState);
        using (var k = vk.CreateKvCache(256)) goodT = _fx.DriveText(vk, k, _fx.SynthInput, tforced, vk.ResetSequenceState);
        vk.LoraMut = VulkanQwen3HybridDenseTransformerModel.LoraMutantVk.SkipInputSide;
        try
        {
            using (var k = vk.CreateKvCache(256)) badI = _fx.Drive(vk, k, spans, _fx.SynthInput, forced, vk.ResetSequenceState);
            using (var k = vk.CreateKvCache(256)) badT = _fx.DriveText(vk, k, _fx.SynthInput, tforced, vk.ResetSequenceState);
        }
        finally { vk.LoraMut = VulkanQwen3HybridDenseTransformerModel.LoraMutantVk.None; }
        double gi = MaxKl(_fx.Cpu["sin_img"], goodI), gt = MaxKl(_fx.Cpu["sin_text"], goodT), mi = MaxKl(_fx.Cpu["sin_img"], badI), mt = MaxKl(_fx.Cpu["sin_text"], badT);
        _out.WriteLine($"Vulkan vs CPU, input-sites-only: correct image {gi:E2} text {gt:E2}; SkipInputSide mutant image {mi:E2} text {mt:E2}");
        Assert.True(gi < VisionKlLimit && gt < VisionKlLimit, "the correct input-side delta must match CPU within the bound");
        Assert.True(mi > VisionKlLimit && mt > VisionKlLimit, "the SkipInputSide mutant must fall outside the parity bound (the test can fail)");
    }

    [SkippableFact]
    public void WeightedScaledAdapter_EqualsTheInnerAdapterAtTheSameEffectiveScale_AndUploadsEverySite()
    {
        _fx.EnsureBuilt(_out, vulkan: true);
        var c = _fx.Cpu;
        Assert.True(BitIdentical(c["text_a2"], c["text_w2"]), "CPU: ScaledLoraAdapter(inner, 2) must equal the inner adapter with alpha x2");
        Assert.False(BitIdentical(c["text_lora"], c["text_w2"]), "control: weight 2 differs from weight 1");
        var vk = _fx.Vk!;
        var tforced = _fx.Cpu["text_lora"].Greedy;
        Run w2, a2;
        using (var k = vk.CreateKvCache(256)) w2 = _fx.DriveText(vk, k, new ScaledLoraAdapter(_fx.Adapter!, 2f), tforced, vk.ResetSequenceState);
        using (var k = vk.CreateKvCache(256)) a2 = _fx.DriveText(vk, k, new ScaledAdapter(_fx.Adapter!, _fx.Adapter!.Alpha * 2f), tforced, vk.ResetSequenceState);
        Assert.True(BitIdentical(a2, w2), "Vulkan: the weighted view must equal the inner adapter at the same effective scale (every site uploaded)");
        // The upload itself: same sites, same bytes as the inner adapter (the name scan used to drop out_proj / in_proj_*).
        using var dev = VulkanDevice.Create();
        using var upInner = VulkanLoraAdapter.UploadAs(dev, _fx.Adapter!, VulkanLoraAdapter.FactorFormat.F16);
        using var upView = VulkanLoraAdapter.UploadAs(dev, new ScaledLoraAdapter(_fx.Adapter!, 1f), VulkanLoraAdapter.FactorFormat.F16);
        Assert.Equal(upInner.Layers.Keys.OrderBy(k => k.Layer).ThenBy(k => k.Proj, StringComparer.Ordinal), upView.Layers.Keys.OrderBy(k => k.Layer).ThenBy(k => k.Proj, StringComparer.Ordinal));
        Assert.Equal(upInner.DeviceBytes, upView.DeviceBytes);
        Assert.Equal(128, upView.Layers.Count);
    }
}
