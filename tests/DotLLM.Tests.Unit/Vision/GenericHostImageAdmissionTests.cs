using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Vision;
using DotLLM.Engine;
using LoraAdapter = DotLLM.Core.Lora.LoraAdapter;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models;
using DotLLM.Tests.Unit.Models.SafeTensors;
using DotLLM.Tokenizers;
using Xunit;

namespace DotLLM.Tests.Unit.Vision;

/// <summary>
/// The generic CPU <see cref="TransformerModel"/> implements <see cref="IImageInputModel"/> for EVERY dense architecture (#2439) but takes images only for Muse Glimmer.
/// Interface membership must therefore never be read as "takes images": a vision-only LoRA adapter on a Llama host must be refused by name (it would silently do nothing), and an image request
/// to a Llama host must be refused before any KV cache is allocated or forward runs.
/// </summary>
public sealed class GenericHostImageAdmissionTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-generic-img-{Guid.NewGuid():N}");
    private readonly List<IDisposable> _owned = [];

    public GenericHostImageAdmissionTests() => Directory.CreateDirectory(_scratch);

    public void Dispose()
    {
        foreach (var d in _owned) d.Dispose();
        try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ }
    }

    private static float[] Rand(Random r, int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)((r.NextDouble() * 2 - 1) * 0.05); return a; }

    private TransformerModel LlamaModel()
    {
        const int hidden = 64, heads = 4, headDim = 16, inter = 128, vocab = 32, layers = 1;
        var rng = new Random(5);
        var b = new SafetensorsFixtureBuilder();
        b.AddFloat32("model.embed_tokens.weight", [vocab, hidden], Rand(rng, vocab * hidden));
        b.AddFloat32("model.norm.weight", [hidden], Enumerable.Repeat(1f, hidden).ToArray());
        string p = "model.layers.0";
        b.AddFloat32($"{p}.input_layernorm.weight", [hidden], Enumerable.Repeat(1f, hidden).ToArray());
        b.AddFloat32($"{p}.post_attention_layernorm.weight", [hidden], Enumerable.Repeat(1f, hidden).ToArray());
        foreach (var n in new[] { "q_proj", "k_proj", "v_proj" }) b.AddFloat32($"{p}.self_attn.{n}.weight", [heads * headDim, hidden], Rand(rng, heads * headDim * hidden));
        b.AddFloat32($"{p}.self_attn.o_proj.weight", [hidden, heads * headDim], Rand(rng, hidden * heads * headDim));
        b.AddFloat32($"{p}.mlp.gate_proj.weight", [inter, hidden], Rand(rng, inter * hidden));
        b.AddFloat32($"{p}.mlp.up_proj.weight", [inter, hidden], Rand(rng, inter * hidden));
        b.AddFloat32($"{p}.mlp.down_proj.weight", [hidden, inter], Rand(rng, hidden * inter));
        b.AddFloat32("lm_head.weight", [vocab, hidden], Rand(rng, vocab * hidden));
        string path = Path.Combine(_scratch, "llama.safetensors");
        b.WriteTo(path);
        var cfg = new ModelConfig
        {
            Architecture = Architecture.Llama, VocabSize = vocab, HiddenSize = hidden, IntermediateSize = inter, NumLayers = layers, NumAttentionHeads = heads, NumKvHeads = heads,
            HeadDim = headDim, MaxSequenceLength = 64, NormEpsilon = 1e-5f, RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: headDim, Type: RoPEType.Norm),
        };
        var file = SafetensorsFile.Open(path);
        _owned.Add(file);
        var model = TransformerModel.LoadFromSafetensors(file, cfg);
        _owned.Add(model);
        return model;
    }

    private TransformerModel GlimmerModel()
    {
        string path = Path.Combine(_scratch, "glimmer.gguf");
        MuseGlimmerGgufTests.WriteSyntheticGguf(path);
        var (model, gguf, config) = ModelLoader.LoadFromGguf(path, ThreadingConfig.SingleThreaded);
        _owned.Add(gguf); _owned.Add(model);
        Assert.NotNull(config.MuseGlimmer);
        return Assert.IsType<TransformerModel>(model);
    }

    private static unsafe LoraAdapter VisionOnlyAdapter()
    {
        const int rank = 2, inDim = 8, outDim = 6;
        var ad = new LoraAdapter("vision-only", rank, rank, [VisionLoraSites.Mm2]);
        nint bH = LoraAdapter.AllocAligned((long)rank * inDim), aH = LoraAdapter.AllocAligned((long)outDim * rank);
        for (int i = 0; i < rank * inDim; i++) ((float*)bH)[i] = 0.01f * (i + 1);
        for (int i = 0; i < outDim * rank; i++) ((float*)aH)[i] = 0.01f * (i + 1);
        ad.AddVisionWeights(0, VisionLoraSites.Mm2, new LoraLayerWeights(aH, bH, inDim, outDim, LoraWeightDType.F32));
        return ad;
    }

    [Fact]
    public void VisionOnlyAdapter_OnLlamaHost_IsRefused_NamingTheSite()
    {
        var model = LlamaModel();
        Assert.IsAssignableFrom<IImageInputModel>(model);   // the trap: the interface is there, the capability is not
        using var adapter = VisionOnlyAdapter();
        Assert.True(VisionLoraSites.IsVisionOnly(adapter));
        var ex = Assert.Throws<LoraNotSupportedException>(() => LoraAdmission.EnsureSupported(model, adapter));
        Assert.Contains("mm.2", ex.Message, StringComparison.Ordinal);
        Assert.Contains("vision-only", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void VisionOnlyAdapter_OnMuseGlimmerHost_IsAccepted()
    {
        var model = GlimmerModel();
        using var adapter = VisionOnlyAdapter();
        LoraAdmission.EnsureSupported(model, adapter);   // does not throw
    }

    [Fact]
    public void ImageRequest_ToLlamaHost_IsRefused_BeforeAnyKvCacheOrForward()
    {
        var model = LlamaModel();
        int kvAllocations = 0;
        var gen = new TextGenerator(model, new WordTokenizer(model.Config.VocabSize), kvCacheFactory: (cfg, size) => { kvAllocations++; throw new InvalidOperationException("a KV cache was allocated"); });
        using var emb = new ImageEmbeddings(1, 1, model.Config.HiddenSize, "synthetic");
        var options = new InferenceOptions { MaxTokens = 2, Temperature = 0, Images = [emb], ImagePlaceholderTokenId = 5 };
        var ex = Assert.Throws<NotSupportedException>(() => gen.Generate("3 5 4", options));
        Assert.Contains("vision support", ex.Message, StringComparison.Ordinal);
        Assert.Equal(0, kvAllocations);
    }

    private sealed class WordTokenizer(int vocab) : ITokenizer
    {
        public int[] Encode(string text) => text.Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray();
        public string Decode(ReadOnlySpan<int> ids) => string.Join(' ', ids.ToArray());
        public string Decode(ReadOnlySpan<int> ids, bool strip) => Decode(ids);
        public string DecodeToken(int id) => id.ToString();
        public int BosTokenId => 1;
        public int EosTokenId => -1;
        public int VocabSize => vocab;
        public int CountTokens(string text) => Encode(text).Length;
    }
}
