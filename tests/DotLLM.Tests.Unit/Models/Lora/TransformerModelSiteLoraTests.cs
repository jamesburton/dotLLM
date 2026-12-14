using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Models.Architectures;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Embedding + LM-head LoRA on the dense CPU <see cref="TransformerModel"/> through the shared host contract (vocabulary 301, rank 3 / 5, scale 1.75 / 0.5), plus the Q8_0 per-token read of the
/// embedding's down factor (#2334). The dense host's earlier suite is <see cref="LoraEmbeddingLmHeadTests"/>; this one adds the vocabulary-301 / per-site-scale / mutant / tied-precondition grid.
/// </summary>
public sealed unsafe class TransformerModelSiteLoraTests : ModelSiteLoraHostSuite
{
    private const int Hid = 32, Heads = 2, HeadDim = 16, Inter = 48, Layers = 2;
    protected override int Hidden => Hid;
    protected override float TableAmp => 0.2f;
    protected override bool RefusesModelSiteDora => false;   // the dense host applies DoRA at both sites (ModelSiteDora): see the DoRA tests below

    protected override object Build(SiteTables t)
    {
        var rng = new Random(42);
        var b = new SafetensorsFixtureBuilder();
        float[] Rnd(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * s); return a; }
        b.AddFloat32("model.embed_tokens.weight", [t.Vocab, Hid], t.Emb);
        b.AddFloat32("model.norm.weight", [Hid], Enumerable.Repeat(1f, Hid).ToArray());
        for (int l = 0; l < Layers; l++)
        {
            b.AddFloat32($"model.layers.{l}.input_layernorm.weight", [Hid], Enumerable.Repeat(1f, Hid).ToArray());
            b.AddFloat32($"model.layers.{l}.post_attention_layernorm.weight", [Hid], Enumerable.Repeat(1f, Hid).ToArray());
            foreach (var (n, o, i) in new[] { ("self_attn.q_proj", Heads * HeadDim, Hid), ("self_attn.k_proj", Heads * HeadDim, Hid), ("self_attn.v_proj", Heads * HeadDim, Hid),
                                              ("self_attn.o_proj", Hid, Heads * HeadDim), ("mlp.gate_proj", Inter, Hid), ("mlp.up_proj", Inter, Hid), ("mlp.down_proj", Hid, Inter) })
                b.AddFloat32($"model.layers.{l}.{n}.weight", [o, i], Rnd(o * i, 0.15f));
        }
        if (t.Head is not null) b.AddFloat32("lm_head.weight", [t.Vocab, Hid], t.Head);
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-densesite-{Environment.ProcessId}-{Guid.NewGuid():N}.safetensors");
        b.WriteTo(path);
        var file = SafetensorsFile.Open(path);
        Owned.Add(new TempFile(path)); Owned.Add(file);
        var cfg = new ModelConfig
        {
            Architecture = Architecture.Llama, VocabSize = t.Vocab, HiddenSize = Hid, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = Heads,
            HeadDim = HeadDim, MaxSequenceLength = 64, NormEpsilon = 1e-5f, TiedEmbeddings = t.Head is null,
            RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: HeadDim, Type: RoPEType.Norm),
        };
        var m = TransformerModel.LoadFromSafetensors(file, cfg);
        Owned.Add(m);
        return m;
    }

    protected override float[] Run(object model, ILoraAdapter? adapter)
    {
        var m = (TransformerModel)model;
        using var r = m.Forward([1, 300, 7, 299, 4, 22], [0, 1, 2, 3, 4, 5], -1, null, adapter);
        return new ReadOnlySpan<float>((void*)r.DataPointer, r.Shape[0] * r.Shape[1]).ToArray();
    }

    private float[] EmbT => ModelSiteLoraKit.RandomTable(V, Hid, TableAmp, 11);
    private float[] HeadT => ModelSiteLoraKit.RandomTable(V, Hid, TableAmp, 12);

    /// <summary>
    /// DoRA at both sites against the merged-weights oracle: the SAME host over tables <c>g (.) (W + dW)</c> (kit, double, norms over the vocab axis for the embedding and the hidden axis for the
    /// head, no hook or <see cref="ModelSiteDora"/> code), run without an adapter. Every deliberately wrong implementation (g dropped = plain LoRA, g from the wrong axis) must deviate by 20x the tolerance.
    /// </summary>
    [Theory]
    [InlineData(true, true)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void DoraAtTheModelSites_MatchesTheMergedDoraWeights_AndTheMutantsDie(bool embed, bool head)
    {
        using var kit = new ModelSiteLoraKit(V, Hid, embed, head, dora: true);
        float[] mergedEmb = embed ? kit.DoraMergeEmbedding(EmbT, V, Hid) : EmbT, mergedHead = head ? kit.DoraMergeHead(HeadT, V, Hid) : HeadT;
        object oracle = Build(new SiteTables(V, mergedEmb, mergedHead));
        float[] expected = Run(oracle, null);
        object rt = Build(new SiteTables(V, EmbT, HeadT));
        float[] baseline = Run(rt, null), actual = Run(rt, kit.Adapter);
        float tol = 2e-3f * Math.Max(1f, ModelSiteLoraKit.Peak(expected));   // g is stored F16 (5e-4 relative per scale), so looser than the F32 plain-LoRA 2e-4
        Assert.True(ModelSiteLoraKit.Worst(expected, baseline) > 20 * tol, "fixture: DoRA must move the logits");
        float err = ModelSiteLoraKit.Worst(expected, actual);
        Assert.True(err <= tol, $"DoRA runtime vs merged: {err:E3} > {tol:E2}");
        // mutant: g not applied (the site silently runs as plain LoRA) must be far from the DoRA answer
        float[] noG = ModelSiteLoraKit.WithMutant(ModelSiteLora.SiteMutant.DropDoraScale, () => Run(rt, kit.Adapter));
        Assert.True(ModelSiteLoraKit.Worst(expected, noG) > 20 * tol, $"DropDoraScale mutant survived: {ModelSiteLoraKit.Worst(expected, noG):E3}");
        // substitution: an adapter run as PLAIN LoRA (the kit's own dense delta merged) is a different answer than DoRA, so this test could not pass by ignoring the magnitude
        float[] plain = Run(Build(new SiteTables(V, ModelSiteLoraKit.Merge(EmbT, kit.EmbDelta), ModelSiteLoraKit.Merge(HeadT, kit.HeadDelta))), null);
        Assert.True(ModelSiteLoraKit.Worst(expected, plain) > 20 * tol, "fixture: DoRA and plain LoRA must differ");
    }

    [Fact]
    public void DoraAdmission_ReusesG_AndAScaleChangeRebuildsIt()
    {
        using var kit = new ModelSiteLoraKit(V, Hid, true, true, dora: true);
        object rt = Build(new SiteTables(V, EmbT, HeadT));
        float[] a = Run(rt, kit.Adapter), b = Run(rt, kit.Adapter);
        Assert.Equal(a, b);   // deterministic; the second forward reads the stored g
        using var doubled = new ModelSiteLoraKit(V, Hid, true, true, embScale: 2 * ModelSiteLoraKit.EmbScale, headScale: 2 * ModelSiteLoraKit.HeadScale, dora: true);
        float[] expected = Run(Build(new SiteTables(V, doubled.DoraMergeEmbedding(EmbT, V, Hid), doubled.DoraMergeHead(HeadT, V, Hid))), null);
        Assert.True(ModelSiteLoraKit.Worst(expected, Run(rt, doubled.Adapter)) <= 2e-3f * Math.Max(1f, ModelSiteLoraKit.Peak(expected)));
    }

    /// <summary>
    /// A Q8_0 down factor on the embedding is read per token (block scale x int8), never expanded: the result equals an F32 adapter holding the DEQUANTISED values. Vocabulary 320 (a multiple of
    /// 32: each [rank, vocab] row is a whole number of Q8_0 blocks). Oracle: the same adapter with F32 factors that hold exactly the dequantised Q8_0 values.
    /// </summary>
    [Fact]
    public void Q8_0DownFactor_OnTheEmbedding_EqualsTheDequantisedF32Factor()
    {
        const int v = 320, rank = 4;
        var rng = new Random(77);
        float[] b = new float[rank * v], a = new float[Hid * rank];
        for (int i = 0; i < b.Length; i++) b[i] = (float)((rng.NextDouble() * 2 - 1) * 0.4);
        for (int i = 0; i < a.Length; i++) a[i] = (float)(Half)((rng.NextDouble() * 2 - 1) * 0.4);   // a Q8_0 B implies an F16 A: round A to F16 so both adapters hold the same values
        // quantise B row by row: Q8_0 blocks of 32 (f16 scale + 32 int8), the layout LoraAdapter documents
        byte[] q = new byte[rank * v / 32 * 34];
        float[] dq = new float[b.Length];
        for (int blk = 0; blk < rank * v / 32; blk++)
        {
            float amax = 0; for (int j = 0; j < 32; j++) amax = MathF.Max(amax, MathF.Abs(b[blk * 32 + j]));
            Half d = (Half)(amax / 127f); float df = (float)d;
            BitConverter.TryWriteBytes(q.AsSpan(blk * 34, 2), BitConverter.HalfToInt16Bits(d));
            for (int j = 0; j < 32; j++)
            {
                int qi = df == 0 ? 0 : (int)MathF.Round(b[blk * 32 + j] / df);
                q[blk * 34 + 2 + j] = (byte)(sbyte)Math.Clamp(qi, -127, 127);
                dq[blk * 32 + j] = ((sbyte)q[blk * 34 + 2 + j]) * df;
            }
        }
        nint qh = LoraAdapter.AllocAligned((q.Length + 3) / 4), fh = LoraAdapter.AllocAligned(dq.Length), ah = LoraAdapter.AllocAligned((a.Length + 1) / 2), ah2 = LoraAdapter.AllocAligned(a.Length);
        q.CopyTo(new Span<byte>((void*)qh, q.Length)); dq.CopyTo(new Span<float>((void*)fh, dq.Length)); a.CopyTo(new Span<float>((void*)ah2, a.Length));
        for (int i = 0; i < a.Length; i++) ((Half*)ah)[i] = (Half)a[i];
        using var q8 = new LoraAdapter("q8", rank, rank * 2f, ["embed_tokens"]);
        q8.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, new LoraLayerWeights(ah, qh, v, Hid, WeightDType: LoraWeightDType.Q8_0, AWeightDType: LoraWeightDType.F16, SiteRank: rank, SiteScale: 1.25f));
        using var f32 = new LoraAdapter("f32", rank, rank * 2f, ["embed_tokens"]);
        f32.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, new LoraLayerWeights(ah2, fh, v, Hid, SiteRank: rank, SiteScale: 1.25f));
        object m = Build(new SiteTables(v, ModelSiteLoraKit.RandomTable(v, Hid, 0.2f, 11), ModelSiteLoraKit.RandomTable(v, Hid, 0.2f, 12)));
        float[] baseline = Run(m, null), viaQ8 = Run(m, q8), viaF32 = Run(m, f32);
        Assert.True(ModelSiteLoraKit.Worst(baseline, viaF32) > 1e-2f, "fixture: the adapter must act");
        Assert.True(ModelSiteLoraKit.Worst(viaF32, viaQ8) <= 1e-5f * Math.Max(1f, ModelSiteLoraKit.Peak(viaF32)), $"Q8_0 per-token read vs dequantised F32: {ModelSiteLoraKit.Worst(viaF32, viaQ8):E3}");
    }

    [Fact]
    public void Q8_0DownFactor_OnAVocabularyThatIsNotAMultipleOf32_IsRefusedByName()
    {
        object m = Build(new SiteTables(V, ModelSiteLoraKit.RandomTable(V, Hid, 0.2f, 11), ModelSiteLoraKit.RandomTable(V, Hid, 0.2f, 12)));
        using var ad = new LoraAdapter("q8bad", 2, 4f, ["embed_tokens"]);
        ad.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite,
            new LoraLayerWeights(LoraAdapter.AllocAligned(Hid * 2), LoraAdapter.AllocAligned(2 * V), V, Hid, WeightDType: LoraWeightDType.Q8_0, SiteRank: 2, SiteScale: 1f));
        var ex = Assert.ThrowsAny<LoraNotSupportedException>(() => Run(m, ad));
        Assert.Contains("multiple of 32", ex.Message, StringComparison.Ordinal);
    }

    private sealed class TempFile(string path) : IDisposable { public void Dispose() { try { File.Delete(path); } catch (IOException) { } } }
}
