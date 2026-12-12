using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Vision;
using DotLLM.Models.Architectures;
using DotLLM.Models.Vision;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vision;

/// <summary>
/// Vision-tower / projector LoRA under the dev-wide LoRA contracts: per-site rank and scale (#2172: hosts read <c>RankFor</c> / <c>ScaleFor</c>, never the adapter-wide pair), a site at
/// scale 0 keeps the base linear (bit-identical to no adapter), wrappers forward every member, DoRA on the vision tower is refused by name. Each guard was shown to fail against a
/// deliberate break (see the PR body).
/// </summary>
public sealed class VisionLoraPerSiteTests : IClassFixture<VisionLoraPerSiteTests.Towers>, IDisposable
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
    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _disposables = [];
    private readonly List<string> _files = [];

    public VisionLoraPerSiteTests(ITestOutputHelper output, Towers towers) { _output = output; _t = towers; }

    public void Dispose()
    {
        foreach (var d in _disposables) d.Dispose();
        foreach (var f in _files) { if (File.Exists(f)) File.Delete(f); else if (Directory.Exists(f)) Directory.Delete(f, true); }
    }

    public static IEnumerable<object[]> Kinds() => [[SyntheticVisionTower.Kind.Qwen], [SyntheticVisionTower.Kind.Inkling]];

    private SyntheticVisionTower Tower(SyntheticVisionTower.Kind k) => k == SyntheticVisionTower.Kind.Qwen ? _t.Qwen : _t.Inkling;
    private string BasePath(SyntheticVisionTower.Kind k) => k == SyntheticVisionTower.Kind.Qwen ? _t.QwenPath : _t.InklingPath;
    private static DecodedImage Img(SyntheticVisionTower.Kind k) => k == SyntheticVisionTower.Kind.Qwen ? SyntheticVisionTower.Image(64, 64) : SyntheticVisionTower.Image(80, 80);

    private IImageEncoder Load(SyntheticVisionTower.Kind k, string path)
    {
        IImageEncoder e = k == SyntheticVisionTower.Kind.Qwen
            ? QwenVlVisionEncoder.Load(path, ThreadingConfig.SingleThreaded, ImageOverLimit.Refuse, VisionEmbedPrecision.F32)
            : Inkling2VisionEncoder.Load(path, ThreadingConfig.SingleThreaded, ImageOverLimit.Refuse, VisionEmbedPrecision.F32);
        _disposables.Add(e);
        return e;
    }

    private static float[] Rows(ImageEmbeddings e) { using (e) return e.Rows.ToArray().Select(h => (float)h).ToArray(); }

    private static void Tap(IImageEncoder e, Action<string> tap)
    {
        if (e is QwenVlVisionEncoder q) q.LoraTap = tap; else ((Inkling2VisionEncoder)e).LoraTap = tap;
    }

    private float[] Merged(SyntheticVisionTower.Kind k, ILoraAdapter adapter)
    {
        string p = Tower(k).MergedWith(adapter).Write();
        _files.Add(p);
        return Rows(Load(k, p).Encode(Img(k)));
    }

    // Ranks differ per site: patch embedding 2, attention-out 5, FFN up 1 (own scale 1.5), the rest the adapter maximum 7.
    private static (int Rank, float? Scale) Mixed((int Index, string Site) s) => s.Site switch
    {
        VisionLoraSites.PatchEmbd or VisionLoraSites.PatchEmbd1 => (2, null),
        VisionLoraSites.AttnOut => (5, null),
        VisionLoraSites.FfnUp => (1, 1.5f),
        _ => (7, null),
    };

    [Theory, MemberData(nameof(Kinds))]
    public void PerSiteRankAndScale_MatchTheMergedWeightsTower(SyntheticVisionTower.Kind k)
    {
        using var ad = Tower(k).AdapterPerSite(1, 0.3f, Mixed, alpha: 7f);
        float[] adapted = Rows(Load(k, BasePath(k)).Encode(Img(k), ad));
        float[] merged = Merged(k, ad);
        float[] baseRows = Rows(Load(k, BasePath(k)).Encode(Img(k)));
        double err = VisionLoraEncoderTests.RelRms(adapted, merged), shift = VisionLoraEncoderTests.RelRms(adapted, baseRows);
        _output.WriteLine($"{k}: effect {shift:E3}, unmerged vs merged {err:E3}");
        Assert.True(shift > 2e-2, $"degenerate fixture: effect {shift}");
        Assert.True(err < 1e-3, $"per-site rank / scale not honoured: relRMS {err} vs the merged tower (effect {shift})");
    }

    [Theory, MemberData(nameof(Kinds))]
    public void SiteAtScaleZero_KeepsTheBaseLinear_AndTheRestStillApply(SyntheticVisionTower.Kind k)
    {
        // Every site carries SiteScale 0 except the projector: the adapter-wide alpha / rank is NON-zero, so only a per-site read sees the zeros.
        using var ad = Tower(k).AdapterPerSite(2, 0.3f, s => (4, s.Site == VisionLoraSites.Mm2 ? null : 0f), alpha: 4f);
        var hit = new List<string>();
        var enc = Load(k, BasePath(k));
        Tap(enc, hit.Add);
        float[] adapted = Rows(enc.Encode(Img(k), ad));
        Assert.Equal(["mm.2"], hit);   // the zero-scale sites did not run an adapter step
        float[] merged = Merged(k, ad);
        Assert.True(VisionLoraEncoderTests.RelRms(adapted, merged) < 1e-3);
        Assert.True(VisionLoraEncoderTests.RelRms(adapted, Rows(Load(k, BasePath(k)).Encode(Img(k)))) > 1e-3, "the projector delta must still move the output");
    }

    [Theory, MemberData(nameof(Kinds))]
    public void EverySiteAtScaleZero_AndABlendWeightOfZero_AreBitIdenticalToNoAdapter(SyntheticVisionTower.Kind k)
    {
        var enc = Load(k, BasePath(k));
        float[] baseRows = Rows(enc.Encode(Img(k)));
        using var allZero = Tower(k).AdapterPerSite(3, 0.3f, _ => (3, 0f), alpha: 3f);
        Assert.Equal(baseRows, Rows(enc.Encode(Img(k), allZero)));
        using var ad = Tower(k).Adapter(4, rank: 3, strength: 0.4f);
        Assert.Equal(baseRows, Rows(enc.Encode(Img(k), new ScaledLoraAdapter(ad, 0f))));
        Assert.NotEqual(baseRows, Rows(enc.Encode(Img(k), ad)));   // control: the same adapter at full weight moves the output
    }

    [Theory, MemberData(nameof(Kinds))]
    public void ComposedStack_OfPerSiteRankAdapters_EqualsTheSumMerged(SyntheticVisionTower.Kind k)
    {
        using var a = Tower(k).AdapterPerSite(5, 0.3f, Mixed, alpha: 7f);
        using var b = Tower(k).AdapterPerSite(6, 0.3f, s => (s.Site == VisionLoraSites.AttnOut ? 2 : 3, null), alpha: 3f);
        using var composite = LoraComposer.Compose([(a, 1f), (b, 0.5f)], VisionLoraStubs.Config);
        var w = composite.GetVisionWeights(0, VisionLoraSites.AttnOut)!.Value;
        ILoraAdapter ca = composite;
        Assert.Equal(7, ca.RankFor(in w));                  // 5 + 2: the composite site carries the SUM of the stacked site ranks
        Assert.True(composite.Rank >= 8, "the adapter-level rank must cover the widest stacked vision site (patch-embedding 2+3, attn_out 5+2, others 7+3 = 10)");
        float[] viaComposite = Rows(Load(k, BasePath(k)).Encode(Img(k), composite));
        var both = Tower(k).MergedWith(a).MergedWith(new ScaledLoraAdapter(b, 0.5f));
        string path = both.Write(); _files.Add(path);
        float[] merged = Rows(Load(k, path).Encode(Img(k)));
        Assert.True(VisionLoraEncoderTests.RelRms(viaComposite, merged) < 1e-3, $"composite vs merged {VisionLoraEncoderTests.RelRms(viaComposite, merged)}");
    }

    [Fact]
    public unsafe void Digest_SeparatesTwoVisionAdaptersThatDifferOnlyInTheirSiteScale()
    {
        LoraAdapter Make(float siteScale)
        {
            var ad = new LoraAdapter("d", 2, 2, ["q_proj"]);
            nint aH = LoraAdapter.AllocAligned(8), bH = LoraAdapter.AllocAligned(8);
            new Span<float>((void*)aH, 8).Clear();   // identical bytes: only the site scale may separate the two digests
            new Span<float>((void*)bH, 8).Clear();
            ad.AddVisionWeights(0, VisionLoraSites.Mm2, new LoraLayerWeights(aH, bH, 4, 4, SiteRank: 2, SiteScale: siteScale));
            return ad;
        }
        using var a = Make(0.5f);
        using var b = Make(0.25f);
        Assert.NotEqual(DotLLM.Core.Identity.ModifierSetDigest.OfLora(a), DotLLM.Core.Identity.ModifierSetDigest.OfLora(b));
    }

    [Fact]
    public void LayerWindowView_ForwardsTheVisionSites()
    {
        using var ad = Tower(SyntheticVisionTower.Kind.Qwen).Adapter(7, 2, 0.1f, s => s.Site is VisionLoraSites.Mm2 or VisionLoraSites.AttnOut);
        var view = new LayerWindowLoraAdapter(ad, 0, 1);
        Assert.Equal(ad.EnumerateVisionWeights().Count, view.EnumerateVisionWeights().Count);
        Assert.NotNull(view.GetVisionWeights(0, VisionLoraSites.Mm2));
        Assert.True(VisionLoraSites.HasVision(view));
        Assert.True(VisionLoraSites.HasVision(new ScaledLoraAdapter(ad, 0.5f)));
    }

    // ───────────── loaders ─────────────

    private string WritePeft(Action<SafetensorsFixtureBuilder> build, object extra, bool useDora = false)
    {
        string dir = Path.Combine(Path.GetTempPath(), $"dotllm-vps-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        _files.Add(dir);
        var cfg = new Dictionary<string, object?>
        {
            ["peft_type"] = "LORA", ["r"] = 2, ["lora_alpha"] = 4, ["target_modules"] = new[] { "qkv" }, ["lora_dropout"] = 0.0, ["bias"] = "none",
            ["task_type"] = "CAUSAL_LM", ["use_rslora"] = false, ["use_dora"] = useDora,
        };
        foreach (var p in extra.GetType().GetProperties()) cfg[p.Name] = p.GetValue(extra);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), JsonSerializer.Serialize(cfg));
        var b = new SafetensorsFixtureBuilder();
        build(b);
        b.WriteTo(Path.Combine(dir, "adapter_model.safetensors"));
        return dir;
    }

    private static float[] Seq(int n, float start) => Enumerable.Range(0, n).Select(i => start + i * 0.5f).ToArray();

    [Fact]
    public void Peft_RankPatternAndAlphaPattern_ApplyToVisionSites()
    {
        const string v = "base_model.model.model.visual";
        string dir = WritePeft(b =>
        {
            b.AddFloat32($"{v}.blocks.0.attn.qkv.lora_A.weight", [3, 6], Seq(18, 1f));      // rank_pattern: 3
            b.AddFloat32($"{v}.blocks.0.attn.qkv.lora_B.weight", [9, 3], Seq(27, -1f));
            b.AddFloat32($"{v}.merger.linear_fc2.lora_A.weight", [2, 7], Seq(14, 2f));      // global r = 2, alpha_pattern: 8
            b.AddFloat32($"{v}.merger.linear_fc2.lora_B.weight", [8, 2], Seq(16, -2f));
            b.AddFloat32($"{v}.blocks.0.attn.proj.lora_A.weight", [2, 6], Seq(12, 3f));     // plain: r 2, alpha 4
            b.AddFloat32($"{v}.blocks.0.attn.proj.lora_B.weight", [6, 2], Seq(12, -3f));
        }, new { rank_pattern = new Dictionary<string, int> { ["attn.qkv"] = 3 }, alpha_pattern = new Dictionary<string, double> { ["merger.linear_fc2"] = 8 } });
        using var a0 = PeftAdapterLoader.LoadFromDirectory("vl", dir);
        ILoraAdapter a = a0;
        Assert.Equal(3, a.Rank);
        var qkv = a.GetVisionWeights(0, VisionLoraSites.AttnQkv)!.Value;
        var fc2 = a.GetVisionWeights(0, VisionLoraSites.Mm2)!.Value;
        var proj = a.GetVisionWeights(0, VisionLoraSites.AttnOut)!.Value;
        Assert.Equal(3, a.RankFor(in qkv));
        Assert.Equal(4f / 3f, a.ScaleFor(in qkv), 5);
        Assert.Equal(2, a.RankFor(in fc2));
        Assert.Equal(4f, a.ScaleFor(in fc2), 5);        // alpha 8 / rank 2
        Assert.Equal(2, a.RankFor(in proj));
        Assert.Equal(2f, a.ScaleFor(in proj), 5);       // alpha 4 / rank 2
    }

    [Fact]
    public void Peft_RankPatternDisagreeingWithTheTensor_IsRefusedNamingTheSite()
    {
        string dir = WritePeft(b =>
        {
            b.AddFloat32("base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight", [2, 6], Seq(12, 1f));   // tensor rank 2, rank_pattern says 3
            b.AddFloat32("base_model.model.model.visual.blocks.0.attn.qkv.lora_B.weight", [9, 2], Seq(18, -1f));
        }, new { rank_pattern = new Dictionary<string, int> { ["attn.qkv"] = 3 } });
        Assert.Contains("attn_qkv", Assert.Throws<InvalidDataException>(() => PeftAdapterLoader.LoadFromDirectory("vl", dir)).Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Peft_DoraOnTheVisionTower_IsRefusedByName_NeverRunAsPlainLora()
    {
        const string v = "base_model.model.model.visual";
        // (1) use_dora with vision sites and no magnitude vector for them
        string noMag = WritePeft(b =>
        {
            b.AddFloat32($"{v}.merger.linear_fc2.lora_A.weight", [2, 7], Seq(14, 2f));
            b.AddFloat32($"{v}.merger.linear_fc2.lora_B.weight", [8, 2], Seq(16, -2f));
        }, new { }, useDora: true);
        Assert.Contains("DoRA", Assert.Throws<NotSupportedException>(() => PeftAdapterLoader.LoadFromDirectory("vl", noMag)).Message, StringComparison.Ordinal);
        // (2) a magnitude vector on a vision module
        string mag = WritePeft(b =>
        {
            b.AddFloat32($"{v}.merger.linear_fc2.lora_A.weight", [2, 7], Seq(14, 2f));
            b.AddFloat32($"{v}.merger.linear_fc2.lora_B.weight", [8, 2], Seq(16, -2f));
            b.AddFloat32($"{v}.merger.linear_fc2.lora_magnitude_vector", [8], Seq(8, 1f));
        }, new { }, useDora: true);
        var ex = Assert.Throws<NotSupportedException>(() => PeftAdapterLoader.LoadFromDirectory("vl", mag));
        Assert.Contains("lora_magnitude_vector", ex.Message, StringComparison.Ordinal);
    }
}

/// <summary>A minimal text model config for the composer (it only reads the layer count).</summary>
internal static class VisionLoraStubs
{
    internal static readonly DotLLM.Core.Models.ModelConfig Config = new()
    {
        NumLayers = 1, HiddenSize = 8, IntermediateSize = 8, NumAttentionHeads = 1, NumKvHeads = 1, HeadDim = 8, VocabSize = 8, MaxSequenceLength = 8,
        Architecture = Architecture.Llama, AttentionType = AttentionType.GQA, PositionEncodingType = DotLLM.Core.Configuration.PositionEncodingType.RoPE,
        RoPEConfig = new DotLLM.Core.PositionEncoding.RoPEConfig(Theta: 10000.0f, DimensionCount: 8, Type: DotLLM.Core.Configuration.RoPEType.NeoX),
        ActivationFunction = ActivationFunction.SiLU, NormType = NormType.RMSNorm, NormEpsilon = 1e-5f, TiedEmbeddings = false,
    };
}
