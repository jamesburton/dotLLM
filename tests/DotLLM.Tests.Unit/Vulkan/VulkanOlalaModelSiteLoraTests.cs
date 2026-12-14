using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;
using Fx = DotLLM.Tests.Unit.Vulkan.OlalaLoraSyntheticFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Embedding and LM-head LoRA on the Vulkan Olala host (#2333; Radeon 8060S). The embedding delta (a column gather of the down factor into an F32 tmp, then <c>_res += A tmp</c>) joins the stored
/// residual right after the base gather; the head delta (<c>logits += A (B x)</c>, x = the last residual row of the chunk, F32 tmp, F32 logits) joins right after the base head GEMV. Oracle: the adapter
/// merged into the weights of an identical model on the same backend (embedding table rewritten in its own BF16, head as F32 read by the test-only F32-weight shader), prefill of 12 tokens then
/// 3 decode steps, F32-activation reference arm (the gated one) and the shipped BF16-activation arm (measured). Fixture limits: vocab 96, hidden 64 (the Olala synthetic GGUF); embedding rank 5 / scale 1.5,
/// head rank 3 / scale 0.5.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanOlalaModelSiteLoraTests
{
    private const int V = Fx.Vocab, H = 64;
    private static readonly Site Emb = Half16(MakeEmbedding(V, H, rank: 5, scale: 1.5f, seed: 301, amp: 0.4f));
    private static readonly Site Head = Half16(MakeHead(V, H, rank: 3, scale: 0.5f, seed: 302, amp: 0.4f));
    private static Site Half16(Site s) => s with { B = s.B.Select(v => (float)(Half)v).ToArray(), A = s.A.Select(v => (float)(Half)v).ToArray() };

    private static void SkipUnlessGpu() => Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");
    private static string SpvDir()
    {
        string dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "spv"));
        if (!Directory.Exists(dir) || Directory.GetFiles(dir, "*.spv").Length == 0)
            dir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "native", "vulkan", "spv"));
        return dir;
    }

    private sealed record Run(float[] Logits, List<uint[]> Sel);
    private static float[] Rows(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray();

    private static Run Go(VulkanDevice dev, string path, bool f32Act, ILoraAdapter? adapter, bool f32Weights = false, ModelSiteLoraMutant mutant = ModelSiteLoraMutant.None, bool lastOnly = false, Action<VulkanOlalaTransformerModel>? probe = null)
    {
        using var f = GgufFile.Open(path);
        using var m = VulkanOlalaTransformerModel.BuildFromGguf(dev, f, Fx.Config(f), SpvDir(), new OlalaVulkanOptions(ActivationF32: f32Act, AllowF32Weights: f32Weights));
        if (f32Act) m.LoraTmpF32Override = true;
        m.ModelSiteMutant = mutant;
        var sel = new List<uint[]>();
        m.SelectionSink = (_, s, _, _) => sel.Add(s);
        IModel im = m;
        var all = new List<float>();
        using (var t = im.Forward(Fx.Prompt, Enumerable.Range(0, Fx.Prompt.Length).ToArray(), -1, null, adapter)) all.AddRange(Rows(t));
        for (int j = 0; j < Fx.Decode.Length; j++)
            using (var t = im.Forward([Fx.Decode[j]], [Fx.Prompt.Length + j], -1, null, adapter)) all.AddRange(Rows(t));
        probe?.Invoke(m);
        return new Run(all.ToArray(), sel);
    }

    private static string Merged(GgufFile src, ILoraAdapter ad) => Fx.WriteMerged(src, ad, asF32: true, embeddingAsBf16: true);

    private static int SelDiffs(Run a, Run b, int topk)
    {
        Assert.Equal(a.Sel.Count, b.Sel.Count);
        int d = 0;
        for (int c = 0; c < a.Sel.Count; c++)
            for (int t = 0; t < a.Sel[c].Length; t += topk)
                if (!a.Sel[c].AsSpan(t, topk).ToArray().Order().SequenceEqual(b.Sel[c].AsSpan(t, topk).ToArray().Order())) d++;
        return d;
    }

    public static IEnumerable<object[]> SiteSets() => [["embedding"], ["head"], ["both"]];
    private static Site[] SitesOf(string which) => which switch { "embedding" => [Emb], "head" => [Head], _ => [Emb, Head] };

    [SkippableTheory]
    [MemberData(nameof(SiteSets))]
    public void ModelSitesOnly_MatchMergedWeights_F32ActivationArm(string which)
    {
        SkipUnlessGpu();
        using var src = GgufFile.Open(Fx.BasePath());
        using var ad = ToAdapter("olala-model-sites", 5, 7.5f, SitesOf(which));
        string mp = Merged(src, ad);
        try
        {
            using var dev = VulkanDevice.Create();
            int applied = 0;
            var b = Go(dev, Fx.BasePath(), true, null);
            var h = Go(dev, Fx.BasePath(), true, ad, probe: m => applied = (int)(m.ModelSiteApplied.Embedding + m.ModelSiteApplied.Head));
            var mg = Go(dev, mp, true, null, f32Weights: true);
            int topk = Fx.Config(src).Olala!.ExpertUsedCount;
            float err = Worst(h.Logits, mg.Logits), effect = Worst(h.Logits, b.Logits);
            Console.WriteLine($"{which}: hook vs merged {err:E3}, effect {effect:E3}, selection diffs {SelDiffs(h, mg, topk)}, chunks applied {applied}");
            Assert.True(effect > 2e-2f, $"fixture too weak: {effect:E2}");
            Assert.True(applied > 0, "no model-site delta was recorded");
            Assert.Equal(0, SelDiffs(h, mg, topk));
            Assert.True(err <= 5e-3f * effect, $"{which}: hook vs merged {err:E3} (effect {effect:E3})");
        }
        finally { Fx.TryDelete(mp); }
    }

    [SkippableTheory]
    [MemberData(nameof(SiteSets))]
    public void ModelSitesOnly_ShippedBf16ActivationArm_IsMeasured(string which)
    {
        SkipUnlessGpu();
        using var src = GgufFile.Open(Fx.BasePath());
        using var ad = ToAdapter("olala-model-sites", 5, 7.5f, SitesOf(which));
        string mp = Merged(src, ad);
        try
        {
            using var dev = VulkanDevice.Create();
            var b = Go(dev, Fx.BasePath(), false, null);
            var h = Go(dev, Fx.BasePath(), false, ad);
            var mg = Go(dev, mp, false, null, f32Weights: true);
            float err = Worst(h.Logits, mg.Logits), effect = Worst(h.Logits, b.Logits);
            Console.WriteLine($"{which} [bf16]: hook vs merged {err:E3}, effect {effect:E3}");
            Assert.All(h.Logits, v => Assert.True(float.IsFinite(v)));
            Assert.True(effect > 2e-2f);
            Assert.True(err <= effect, $"{which} [bf16]: hook vs merged {err:E3} exceeds the whole adapter effect {effect:E3}");
        }
        finally { Fx.TryDelete(mp); }
    }

    public static IEnumerable<object[]> Mutants() =>
    [
        [nameof(ModelSiteLoraMutant.DropEmbedding), "embedding"], [nameof(ModelSiteLoraMutant.EmbeddingTokenPlusOne), "embedding"], [nameof(ModelSiteLoraMutant.EmbeddingWrongStride), "embedding"],
        [nameof(ModelSiteLoraMutant.EmbeddingDoubled), "embedding"], [nameof(ModelSiteLoraMutant.DropHead), "head"], [nameof(ModelSiteLoraMutant.HeadDoubled), "head"],
    ];

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_BreaksTheMergedWeightsOracle(string mutantName, string which)
    {
        SkipUnlessGpu();
        using var src = GgufFile.Open(Fx.BasePath());
        using var ad = ToAdapter("olala-model-sites", 5, 7.5f, SitesOf(which));
        string mp = Merged(src, ad);
        try
        {
            using var dev = VulkanDevice.Create();
            var mg = Go(dev, mp, true, null, f32Weights: true);
            var good = Go(dev, Fx.BasePath(), true, ad);
            var bad = Go(dev, Fx.BasePath(), true, ad, mutant: Enum.Parse<ModelSiteLoraMutant>(mutantName));
            float okErr = Worst(good.Logits, mg.Logits), badErr = Worst(bad.Logits, mg.Logits);
            Console.WriteLine($"{mutantName}: real {okErr:E3}, mutant {badErr:E3}");
            Assert.True(badErr > 100f * Math.Max(okErr, 1e-6f) && badErr > 1e-2f, $"{mutantName}: not noticed (real {okErr:E3}, mutant {badErr:E3})");
        }
        finally { Fx.TryDelete(mp); }
    }

    /// <summary>The head site on a decode step (the last-row path, x offset into the residual) and with a prefill that returns every row: both against the merged model.</summary>
    [SkippableFact]
    public void Head_LastRowOnly_MatchesMergedWeights()
    {
        SkipUnlessGpu();
        using var src = GgufFile.Open(Fx.BasePath());
        using var ad = ToAdapter("olala-head", 3, 1.5f, Head);
        string mp = Merged(src, ad);
        try
        {
            using var dev = VulkanDevice.Create();
            float[] Last(string path, bool f32w, ILoraAdapter? a)
            {
                using var f = GgufFile.Open(path);
                using var m = VulkanOlalaTransformerModel.BuildFromGguf(dev, f, Fx.Config(f), SpvDir(), new OlalaVulkanOptions(ActivationF32: true, AllowF32Weights: f32w));
                m.LoraTmpF32Override = true;
                IModel im = m;
                using var t = im.Forward(Fx.Prompt, Enumerable.Range(0, Fx.Prompt.Length).ToArray(), -1, null, a, null, true);
                Assert.Equal(1, t.Shape[0]);
                return Rows(t);
            }
            var b = Last(Fx.BasePath(), false, null); var h = Last(Fx.BasePath(), false, ad); var mg = Last(mp, true, null);
            float err = Worst(h, mg), effect = Worst(h, b);
            Console.WriteLine($"last-row head: hook vs merged {err:E3}, effect {effect:E3}");
            Assert.True(effect > 2e-2f);
            Assert.True(err <= 5e-3f * effect, $"last-row head: {err:E3} (effect {effect:E3})");
        }
        finally { Fx.TryDelete(mp); }
    }

    [SkippableFact]
    public void ScaleZero_PerSite_IsBitIdentical()
    {
        SkipUnlessGpu();
        using var dev = VulkanDevice.Create();
        var b = Go(dev, Fx.BasePath(), false, null);
        using var zero = ToAdapter("z", 5, 7.5f, Emb with { Scale = 0f }, Head with { Scale = 0f });
        int applied = 0;
        var z = Go(dev, Fx.BasePath(), false, zero, probe: m => applied = (int)(m.ModelSiteApplied.Embedding + m.ModelSiteApplied.Head));
        Assert.Equal(b.Logits.Select(BitConverter.SingleToInt32Bits), z.Logits.Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(0, applied);
        // one site live, the other at scale 0: only the live one records
        using var half = ToAdapter("h", 5, 7.5f, Emb, Head with { Scale = 0f });
        (long e, long hd) = (0, 0);
        Go(dev, Fx.BasePath(), false, half, probe: m => (e, hd) = m.ModelSiteApplied);
        Assert.True(e > 0 && hd == 0, $"embedding applied {e}, head applied {hd}");
    }

    [SkippableTheory]
    [InlineData("embed_tokens")]
    [InlineData("lm_head")]
    public void ADoraMagnitudeOnAModelSite_IsRefusedByName(string site)
    {
        SkipUnlessGpu();
        using var dev = VulkanDevice.Create();
        var s = site == "embed_tokens" ? Emb : Head;
        using var ad = new LoraAdapter("dora", s.Rank, s.Rank * s.Scale, [site]);
        nint b = LoraAdapter.AllocAligned(s.B.Length), a = LoraAdapter.AllocAligned(s.A.Length), mag = LoraAdapter.AllocAligned(s.Out);
        s.B.CopyTo(new Span<float>((void*)b, s.B.Length)); s.A.CopyTo(new Span<float>((void*)a, s.A.Length)); new Span<float>((void*)mag, s.Out).Fill(1f);
        ad.AddLayerWeights(LoraAdapter.ModelLayerIndex, site, new LoraLayerWeights(a, b, s.In, s.Out, SiteRank: s.Rank, SiteScale: s.Scale, MagnitudeHandle: mag));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Go(dev, Fx.BasePath(), false, ad));
        Assert.Contains(site, ex.Message, StringComparison.Ordinal);
        Assert.Contains("DoRA", ex.Message, StringComparison.Ordinal);
    }
}
