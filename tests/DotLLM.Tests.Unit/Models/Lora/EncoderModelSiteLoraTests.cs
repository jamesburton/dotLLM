using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// The embedding site on the embedding encoders (#2334): BERT, nomic-bert (<see cref="BertEncoderModel"/>) and EmbeddingGemma (the bidirectional Gemma 3 tower on <see cref="TransformerModel"/>).
/// An encoder has no LM head: an adapter with a head site is refused by name. Oracle: the same checkpoint with the embedding delta merged into <c>token_embd.weight</c> (it joins the WORD row, before
/// the token-type / position rows and the embedding LayerNorm). Vocabulary 48 / hidden 64 are the fixed synthetic encoder dims.
/// </summary>
public sealed unsafe class EncoderModelSiteLoraTests : IDisposable
{
    private const int V = SyntheticEncoderGguf.Vocab, H = SyntheticEncoderGguf.Hidden;
    private static readonly int[] Doc = [3, 47, 11, 5, 9, 14, 2, 47];
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dotllm-enc-site-" + Guid.NewGuid().ToString("N"));
    private readonly List<IDisposable> _owned = [];
    private int _n;

    public EncoderModelSiteLoraTests() => Directory.CreateDirectory(_dir);
    public void Dispose() { foreach (var d in _owned) d.Dispose(); try { Directory.Delete(_dir, true); } catch (IOException) { } }

    public static IEnumerable<object[]> Flavours() =>
    [
        [nameof(SyntheticEncoderGguf.Bert)], [nameof(SyntheticEncoderGguf.NomicBert)], [nameof(SyntheticEncoderGguf.GemmaEmbedding)],
    ];

    private static SyntheticEncoderGguf.Dims DimsOf(string n) => n switch
    {
        nameof(SyntheticEncoderGguf.Bert) => SyntheticEncoderGguf.Bert,
        nameof(SyntheticEncoderGguf.NomicBert) => SyntheticEncoderGguf.NomicBert,
        _ => SyntheticEncoderGguf.GemmaEmbedding,
    };

    private IEmbeddingModel Load(SyntheticEncoderGguf.Dims d, float[]? embDelta = null)
    {
        string path = Path.Combine(_dir, $"enc{_n++}.gguf");
        SyntheticEncoderGguf.Write(path, d, transform: embDelta is null ? null : (name, v) =>
        {
            if (name != "token_embd.weight") return v;
            var m = (float[])v.Clone();
            for (int i = 0; i < m.Length; i++) m[i] += embDelta[i];
            return m;
        });
        var gguf = GgufFile.Open(path);
        _owned.Add(gguf);
        var model = ModelLoader.CreateCpuModelFromGguf(gguf, GgufModelConfigExtractor.Extract(gguf.Metadata), new ThreadingConfig(1, 1));
        _owned.Add((IDisposable)model);
        return (IEmbeddingModel)model;
    }

    private static float[] Hidden(IEmbeddingModel m, ILoraAdapter? adapter)
    {
        using var t = m.ForwardHidden(Doc, Enumerable.Range(0, Doc.Length).ToArray(), 0, adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, Doc.Length * H).ToArray();
    }

    [Theory]
    [MemberData(nameof(Flavours))]
    public void EmbeddingSite_MatchesTheMergedTable_AndEveryMutantIsDetected(string flavour)
    {
        var d = DimsOf(flavour);
        using var kit = new ModelSiteLoraKit(V, H, embed: true, head: false);
        float[] expected = Hidden(Load(d, kit.EmbDelta), null);
        var rt = Load(d);
        float[] baseline = Hidden(rt, null), actual = Hidden(rt, kit.Adapter);
        float tol = 2e-4f * Math.Max(1f, ModelSiteLoraKit.Peak(expected));
        Assert.True(ModelSiteLoraKit.Worst(expected, baseline) > 20 * tol, $"fixture: the embedding adapter must move the hidden states ({ModelSiteLoraKit.Worst(expected, baseline):E2} vs tol {tol:E2}, peak {ModelSiteLoraKit.Peak(expected):E2})");
        Assert.True(ModelSiteLoraKit.Worst(expected, actual) <= tol, $"{flavour}: {ModelSiteLoraKit.Worst(expected, actual):E3} (tolerance {tol:E2})");
        foreach (var mutant in ModelSiteLoraKit.EmbeddingMutants)
        {
            float err = ModelSiteLoraKit.Worst(expected, ModelSiteLoraKit.WithMutant(mutant, () => Hidden(rt, kit.Adapter)));
            Assert.True(err > 20 * tol, $"{flavour}: mutant {mutant} survived ({err:E2})");
        }
    }

    [Theory]
    [MemberData(nameof(Flavours))]
    public void ScaleZero_IsBitIdentical_AndAHeadSiteIsRefusedByName(string flavour)
    {
        var d = DimsOf(flavour);
        var m = Load(d);
        using var zero = new ModelSiteLoraKit(V, H, true, false, embScale: 0f);
        Assert.True(Hidden(m, null).AsSpan().SequenceEqual(Hidden(m, zero.Adapter)), "scale 0 must be bit identical");
        using var head = new ModelSiteLoraKit(V, H, false, true);
        var ex = Assert.ThrowsAny<LoraNotSupportedException>(() => Hidden(m, head.Adapter));
        Assert.Contains("lm_head", ex.Message, StringComparison.Ordinal);
    }
}
