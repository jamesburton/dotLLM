using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Vision;
using DotLLM.Models.Vision;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vision;

/// <summary>
/// Vision-tower / projector LoRA on the two CPU encoders (issue #2170, epic #2143). The oracle is a MERGED-WEIGHTS tower: the same F32 mmproj with the
/// adapter's factors folded into the weights (<c>W' = W + (alpha / rank) A B</c>), encoded with no adapter. The runtime encode (adapter applied after each
/// GEMM, never merged) must agree with it, while differing visibly from the base tower, so each assertion can fail.
/// </summary>
public sealed class VisionLoraEncoderTests : IClassFixture<VisionLoraEncoderTests.Towers>, IDisposable
{
    /// <summary>Base towers written once per run.</summary>
    public sealed class Towers : IDisposable
    {
        internal readonly SyntheticVisionTower Qwen = SyntheticVisionTower.Qwen(11);
        internal readonly SyntheticVisionTower Inkling = SyntheticVisionTower.Inkling(12);
        internal readonly string QwenPath, InklingPath;
        public Towers() { QwenPath = Qwen.Write(); InklingPath = Inkling.Write(); }
        public void Dispose() { File.Delete(QwenPath); File.Delete(InklingPath); }
    }

    private readonly Towers _t;
    private readonly ITestOutputHelper output;
    private readonly List<IDisposable> _disposables = [];
    private readonly List<string> _files = [];

    public VisionLoraEncoderTests(ITestOutputHelper output, Towers towers) { this.output = output; _t = towers; }

    public void Dispose()
    {
        foreach (var d in _disposables) d.Dispose();
        foreach (var f in _files) File.Delete(f);
    }

    public static IEnumerable<object[]> Kinds() => [[SyntheticVisionTower.Kind.Qwen], [SyntheticVisionTower.Kind.Inkling]];

    private SyntheticVisionTower Tower(SyntheticVisionTower.Kind k) => k == SyntheticVisionTower.Kind.Qwen ? _t.Qwen : _t.Inkling;
    private string BasePath(SyntheticVisionTower.Kind k) => k == SyntheticVisionTower.Kind.Qwen ? _t.QwenPath : _t.InklingPath;
    private static DecodedImage Img(SyntheticVisionTower.Kind k) => k == SyntheticVisionTower.Kind.Qwen ? SyntheticVisionTower.Image(64, 64) : SyntheticVisionTower.Image(80, 80);

    private IImageEncoder Load(SyntheticVisionTower.Kind k, string path)
    {
        // F32 patch / position storage: the oracle is exact only when no other narrowing differs between the two towers.
        IImageEncoder e = k == SyntheticVisionTower.Kind.Qwen
            ? QwenVlVisionEncoder.Load(path, ThreadingConfig.SingleThreaded, ImageOverLimit.Refuse, VisionEmbedPrecision.F32)
            : Inkling2VisionEncoder.Load(path, ThreadingConfig.SingleThreaded, ImageOverLimit.Refuse, VisionEmbedPrecision.F32);
        _disposables.Add(e);
        return e;
    }

    private static float[] Rows(ImageEmbeddings e) { using (e) return e.Rows.ToArray().Select(h => (float)h).ToArray(); }

    internal static double RelRms(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double d = 0, n = 0;
        for (int i = 0; i < a.Length; i++) { double x = a[i] - b[i]; d += x * x; n += (double)b[i] * b[i]; }
        return Math.Sqrt(d / Math.Max(n, 1e-30));
    }

    private IImageEncoder Merged(SyntheticVisionTower.Kind k, ILoraAdapter adapter)
    {
        string p = Tower(k).MergedWith(adapter).Write();
        _files.Add(p);
        return Load(k, p);
    }

    // Measured (F32 towers, F16 / F32 factors, 2-block towers, this machine): unmerged-vs-merged relRMS is at most 1.6e-4 (Qwen, rank 300), 3e-5 (Inkling) for F32 factors and F16 factors
    // alike (the oracle merges the stored F16 values); the F16 rounding of the stored output rows is the floor. The bound has headroom over that and is far
    // below the smallest adapter effect asserted (SignalFloor).
    private const double ParityTol = 1e-3;
    private const double SignalFloor = 2e-2;

    private (double Err, double Shift) Compare(SyntheticVisionTower.Kind k, LoraAdapter adapter, VisionLoraMutant mutant = VisionLoraMutant.None)
    {
        var img = Img(k);
        float[] baseRows = Rows(Load(k, BasePath(k)).Encode(img));
        var enc = Load(k, BasePath(k));
        SetMutant(enc, mutant);
        float[] adapted = Rows(enc.Encode(img, adapter));
        float[] merged = Rows(Merged(k, adapter).Encode(img));
        return (RelRms(adapted, merged), RelRms(adapted, baseRows));
    }

    private static void SetMutant(IImageEncoder e, VisionLoraMutant m)
    {
        if (e is QwenVlVisionEncoder q) q.LoraMutant = m; else ((Inkling2VisionEncoder)e).LoraMutant = m;
    }

    [Theory, MemberData(nameof(Kinds))]
    public void AllSites_MatchTheMergedWeightsTower_AndMoveTheEmbeddings(SyntheticVisionTower.Kind k)
    {
        using var ad = Tower(k).Adapter(1, rank: 4, strength: 0.4f);
        var (err, shift) = Compare(k, ad);
        output.WriteLine($"{k}: adapter effect relRMS {shift:E3}, unmerged-vs-merged relRMS {err:E3}");
        Assert.True(shift > SignalFloor, $"fixture is degenerate: the adapter moved the embeddings by only {shift}");
        Assert.True(err < ParityTol, $"unmerged vs merged relRMS {err} (effect {shift})");
    }

    [Theory, MemberData(nameof(Kinds))]
    public void EverySiteAlone_MatchesTheMergedWeightsTower(SyntheticVisionTower.Kind k)
    {
        foreach (var (index, site, _, _) in Tower(k).Sites())
        {
            using var ad = Tower(k).Adapter(100 + index, rank: 3, strength: 1.5f, s => s.Index == index && s.Site == site);
            var (err, shift) = Compare(k, ad);
            output.WriteLine($"{k} {VisionLoraSites.TensorName(index, site)}: effect {shift:E3}, err {err:E3}");
            Assert.True(shift > 3e-3, $"{site}@{index} does not move the output (effect {shift}); the site is not wired or the fixture is degenerate");
            Assert.True(err < 1e-3 + shift * 1e-2, $"{VisionLoraSites.TensorName(index, site)}: relRMS {err} vs merged (effect {shift})");
        }
    }

    [Theory]
    [InlineData(SyntheticVisionTower.Kind.Qwen, 1)]
    [InlineData(SyntheticVisionTower.Kind.Qwen, 37)]
    [InlineData(SyntheticVisionTower.Kind.Qwen, 300)]
    [InlineData(SyntheticVisionTower.Kind.Inkling, 1)]
    [InlineData(SyntheticVisionTower.Kind.Inkling, 300)]
    public void AnyRank_NoCap_MatchesTheMergedWeightsTower(SyntheticVisionTower.Kind k, int rank)
    {
        using var ad = Tower(k).Adapter(7, rank, strength: 0.4f / MathF.Sqrt(rank));
        var (err, shift) = Compare(k, ad);
        output.WriteLine($"{k} rank {rank}: effect {shift:E3}, err {err:E3}");
        Assert.True(shift > SignalFloor);
        Assert.True(err < ParityTol, $"rank {rank}: relRMS {err}");
    }

    [Theory, MemberData(nameof(Kinds))]
    public void F32Factors_MatchTheMergedWeightsTower(SyntheticVisionTower.Kind k)
    {
        using var ad = Tower(k).Adapter(3, rank: 5, strength: 0.4f, dtype: LoraWeightDType.F32, alpha: 10f);
        var (err, shift) = Compare(k, ad);
        output.WriteLine($"{k} F32 factors alpha 10 rank 5: effect {shift:E3}, err {err:E3}");
        Assert.True(shift > SignalFloor);
        Assert.True(err < ParityTol);
    }

    [Theory, MemberData(nameof(Kinds))]
    public void ZeroScale_TextOnlyAdapter_AndNoAdapter_AreBitIdentical_AndCarryNoIdentity(SyntheticVisionTower.Kind k)
    {
        var img = Img(k);
        var baseEnc = Load(k, BasePath(k));
        float[] baseRows = Rows(baseEnc.Encode(img));

        using var zero = Tower(k).Adapter(4, rank: 4, strength: 0.4f, alpha: 0f);
        using var zeroEmb = baseEnc.Encode(img, zero);
        Assert.Equal(baseRows, zeroEmb.Rows.ToArray().Select(h => (float)h).ToArray());   // delta + 0 * ... changes nothing, bit for bit

        using var textOnly = new LoraAdapter("text-only", 2, 2, ["o_proj"]);
        using var textEmb = baseEnc.Encode(img, textOnly);
        Assert.Null(textEmb.VisionAdapterIdentity);
        Assert.Equal(baseRows, textEmb.Rows.ToArray().Select(h => (float)h).ToArray());
        Assert.Null(VisionLoraSites.IdentityOf(textOnly));
        Assert.Null(VisionLoraSites.IdentityOf(null));
    }

    [Theory, MemberData(nameof(Kinds))]
    public void Embeddings_AreStampedWithTheAdapterIdentity_ThatDiffersByAdapterAndByBlendWeight(SyntheticVisionTower.Kind k)
    {
        var img = Img(k);
        var enc = Load(k, BasePath(k));
        using var a1 = Tower(k).Adapter(21, 2, 0.3f);
        using var a2 = Tower(k).Adapter(22, 2, 0.3f);
        var half = new ScaledLoraAdapter(a1, 0.5f);
        using var e1 = enc.Encode(img, a1);
        using var e2 = enc.Encode(img, a2);
        using var eHalf = enc.Encode(img, half);
        using var eBase = enc.Encode(img, (ILoraAdapter?)null);
        Assert.Null(eBase.VisionAdapterIdentity);
        Assert.NotNull(e1.VisionAdapterIdentity);
        Assert.Equal(VisionLoraSites.IdentityOf(a1), e1.VisionAdapterIdentity);
        Assert.NotEqual(e1.VisionAdapterIdentity, e2.VisionAdapterIdentity);
        Assert.NotEqual(e1.VisionAdapterIdentity, eHalf.VisionAdapterIdentity);   // same factors, other blend weight
        Assert.Equal(e1.ContentHash, e2.ContentHash);
    }

    [Theory, MemberData(nameof(Kinds))]
    public void BlendWeight_ScalesTheDelta_LikeTheMergedTower(SyntheticVisionTower.Kind k)
    {
        var img = Img(k);
        using var ad = Tower(k).Adapter(31, rank: 3, strength: 0.4f);
        var scaled = new ScaledLoraAdapter(ad, 0.5f);
        float[] viaScaled = Rows(Load(k, BasePath(k)).Encode(img, scaled));
        float[] merged = Rows(Merged(k, scaled).Encode(img));
        Assert.True(RelRms(viaScaled, merged) < ParityTol);
        float[] full = Rows(Load(k, BasePath(k)).Encode(img, ad));
        Assert.True(RelRms(viaScaled, full) > SignalFloor / 2, "a half-weight blend must differ from the full-weight adapter");
    }

    [Theory, MemberData(nameof(Kinds))]
    public void SitesApplied_AreExactlyTheAdaptersSites(SyntheticVisionTower.Kind k)
    {
        using var ad = Tower(k).Adapter(41, 2, 0.3f, s => s.Index == 1 || s.Site is VisionLoraSites.PatchEmbd or VisionLoraSites.Mm2);
        var hit = new List<string>();
        var enc = Load(k, BasePath(k));
        if (enc is QwenVlVisionEncoder q) q.LoraTap = hit.Add; else ((Inkling2VisionEncoder)enc).LoraTap = hit.Add;
        Rows(enc.Encode(Img(k), ad));
        var expected = ad.EnumerateVisionWeights().Select(e => VisionLoraSites.TensorName(e.Index, e.Site)).OrderBy(s => s).ToArray();
        Assert.Equal(expected, hit.OrderBy(s => s).ToArray());
    }

    // ───────────── mutants: each deliberately wrong application must be caught by the same parity comparison ─────────────

    [Theory]
    [InlineData(SyntheticVisionTower.Kind.Qwen, VisionLoraMutant.SkipTowerBlocks)]
    [InlineData(SyntheticVisionTower.Kind.Qwen, VisionLoraMutant.SkipProjector)]
    [InlineData(SyntheticVisionTower.Kind.Qwen, VisionLoraMutant.SkipPatchEmbedding)]
    [InlineData(SyntheticVisionTower.Kind.Qwen, VisionLoraMutant.WrongLayer)]
    [InlineData(SyntheticVisionTower.Kind.Inkling, VisionLoraMutant.SkipTowerBlocks)]
    [InlineData(SyntheticVisionTower.Kind.Inkling, VisionLoraMutant.SkipProjector)]
    [InlineData(SyntheticVisionTower.Kind.Inkling, VisionLoraMutant.SkipPatchEmbedding)]
    [InlineData(SyntheticVisionTower.Kind.Inkling, VisionLoraMutant.WrongLayer)]
    public void Mutants_AreDetected_ByTheParityComparison(SyntheticVisionTower.Kind k, VisionLoraMutant mutant)
    {
        // Control: the same adapter and comparison pass with no mutant (the assertion below could not fail otherwise).
        using var ad = Tower(k).Adapter(51, rank: 4, strength: 0.4f);
        var (okErr, _) = Compare(k, ad);
        Assert.True(okErr < ParityTol, $"control arm failed: {okErr}");
        var (err, shift) = Compare(k, ad, mutant);
        output.WriteLine($"{k} {mutant}: relRMS vs merged {err:E3} (correct {okErr:E3}, adapter effect {shift:E3})");
        Assert.True(err > 10 * ParityTol, $"{mutant} survived: relRMS {err} is not distinguishable from the correct application ({okErr})");
    }

    // ───────────── refusals name the site ─────────────

    [Fact]
    public void QwenTower_RefusesInklingSiteNames_BlocksOutOfRange_AndWrongShapes()
    {
        var enc = (QwenVlVisionEncoder)Load(SyntheticVisionTower.Kind.Qwen, _t.QwenPath);
        var img = Img(SyntheticVisionTower.Kind.Qwen);
        // an Inkling 2 site (separate q) is not a linear of the Qwen3-VL tower
        using var wrongSite = Tower(SyntheticVisionTower.Kind.Inkling).Adapter(61, 2, 0.1f, s => s.Site == VisionLoraSites.AttnQ && s.Index == 0);
        var ex = Assert.Throws<LoraNotSupportedException>(() => enc.Encode(img, wrongSite));
        Assert.Contains("v.blk.0.attn_q", ex.Message, StringComparison.Ordinal);
        // block 5 of a 2-block tower
        using var far = new LoraAdapter("far", 1, 1, ["attn_out"]);
        far.AddVisionWeights(5, VisionLoraSites.AttnOut, MakePair(1152, 1152, 1));
        Assert.Contains("v.blk.5.attn_out", Assert.Throws<LoraNotSupportedException>(() => enc.Encode(img, far)).Message, StringComparison.Ordinal);
        // wrong shape
        using var bad = new LoraAdapter("bad", 1, 1, ["attn_out"]);
        bad.AddVisionWeights(0, VisionLoraSites.AttnOut, MakePair(100, 1152, 1));
        Assert.Contains("v.blk.0.attn_out", Assert.Throws<ArgumentException>(() => enc.Encode(img, bad)).Message, StringComparison.Ordinal);
    }

    private static unsafe LoraLayerWeights MakePair(int inDim, int outDim, int rank)
        => new(LoraAdapter.AllocAligned((long)outDim * rank), LoraAdapter.AllocAligned((long)rank * inDim), inDim, outDim);

    /// <summary>An encoder that never implemented the adapter overload refuses a vision adapter (never answers from the base tower) and accepts a text-only one.</summary>
    [Fact]
    public void DefaultEncoder_RefusesAVisionAdapter_NamedAsLoraNotSupported()
    {
        IImageEncoder stub = new StubEncoder();
        using var ad = Tower(SyntheticVisionTower.Kind.Qwen).Adapter(71, 1, 0.1f, s => s.Site == VisionLoraSites.Mm2);
        Assert.False(stub.SupportsVisionLora);
        Assert.Throws<LoraNotSupportedException>(() => stub.Encode(Img(SyntheticVisionTower.Kind.Qwen), ad));
        using var textOnly = new LoraAdapter("t", 1, 1, ["q_proj"]);
        using var ok = stub.Encode(Img(SyntheticVisionTower.Kind.Qwen), textOnly);
        Assert.Equal(1, ((StubEncoder)stub).BaseCalls);
    }

    private sealed class StubEncoder : IImageEncoder
    {
        public int BaseCalls;
        public int EmbeddingDimension => 4;
        public int CountTokens(int width, int height) => 1;
        public ImageEmbeddings Encode(DecodedImage image, CancellationToken cancellationToken = default) { BaseCalls++; return new ImageEmbeddings(1, 1, 4, image.ContentHash); }
        public void Dispose() { }
    }

    // ───────────── stacking ─────────────

    [Theory, MemberData(nameof(Kinds))]
    public void ComposedStack_EqualsTheSumOfTheTwoAdaptersMerged(SyntheticVisionTower.Kind k)
    {
        using var a = Tower(k).Adapter(81, 2, 0.3f);
        using var b = Tower(k).Adapter(82, 3, 0.3f);
        using var composite = LoraComposer.Compose([(a, 1f), (b, 0.5f)], new DotLLM.Core.Models.ModelConfig
        {
            NumLayers = 1, HiddenSize = 8, IntermediateSize = 8, NumAttentionHeads = 1, NumKvHeads = 1, HeadDim = 8, VocabSize = 8, MaxSequenceLength = 8,
            Architecture = Architecture.Llama, AttentionType = AttentionType.GQA, PositionEncodingType = PositionEncodingType.RoPE,
            RoPEConfig = new RoPEConfig(Theta: 10000.0f, DimensionCount: 8, Type: RoPEType.NeoX),
            ActivationFunction = ActivationFunction.SiLU, NormType = NormType.RMSNorm, NormEpsilon = 1e-5f, TiedEmbeddings = false,
        });
        Assert.Equal(5, composite.Rank);
        var img = Img(k);
        float[] viaComposite = Rows(Load(k, BasePath(k)).Encode(img, composite));
        // oracle: merge a (weight 1) then b (weight 0.5) into the same weights
        var both = Tower(k).MergedWith(a).MergedWith(new ScaledLoraAdapter(b, 0.5f));
        string path = both.Write(); _files.Add(path);
        float[] merged = Rows(Load(k, path).Encode(img));
        Assert.True(RelRms(viaComposite, merged) < ParityTol, $"composite vs merged {RelRms(viaComposite, merged)}");
        Assert.True(RelRms(viaComposite, Rows(Load(k, BasePath(k)).Encode(img))) > SignalFloor);
    }
}
