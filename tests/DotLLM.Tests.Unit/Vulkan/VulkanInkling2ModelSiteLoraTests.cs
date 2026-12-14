using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Architectures;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Embedding and LM-head LoRA on the Vulkan Inkling 2 host (#2333; Radeon 8060S). The embedding delta joins the table row BEFORE <c>token_embd_norm</c> (the CPU reference's order; fused into
/// <c>inkling2_embed_lora</c>), the head delta joins the raw F32 logits BEFORE the final soft-cap (30) (<c>inkling2_head_lora_b/a</c>, x offset for the last-row path). Image rows are not token
/// lookups: they overwrite the delta-carrying rows. Oracle: the same model on a table / head rebuilt as <c>W + scale * delta</c> (both Q8_0, so the merged side carries one Q8 rounding the hook side
/// does not), in the F32, F16 and BF16 activation arms; plus host-computed expectations in the F32 arm. Vocab 301 (odd; the fixture's 14 is below a tile), hidden 64, embedding rank 5 / scale 1.5,
/// head rank 3 / scale 0.5. The fixture's output.weight is always written, so there is no tied-embedding variant.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanInkling2ModelSiteLoraTests : IDisposable
{
    private const int V = 301, H = Inkling2LoraFixture.Hidden;
    private static readonly int[] Prompt = [3, 300, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11, 299, 150];
    private static readonly Site Emb = Half16(MakeEmbedding(V, H, rank: 5, scale: 1.5f, seed: 501, amp: 0.4f));
    private static readonly Site Head = Half16(MakeHead(V, H, rank: 3, scale: 0.5f, seed: 502, amp: 0.4f));
    private static Site Half16(Site s) => s with { B = s.B.Select(v => (float)(Half)v).ToArray(), A = s.A.Select(v => (float)(Half)v).ToArray() };

    private readonly List<IDisposable> _owned = [];
    private VulkanDevice? _dev;
    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); _dev?.Dispose(); }

    private static void SkipUnlessGpu() => Skip.IfNot(VulkanDevice.IsAvailable(), "No Vulkan device available on this host.");

    private static Inkling2VulkanOptions Opt(Inkling2ActFormat act) => act switch
    {
        Inkling2ActFormat.F32 => new(ActivationF32: true, MaxChunk: 128),
        Inkling2ActFormat.F16 => new(MaxChunk: 128),
        _ => new(ActivationF16: false, MaxChunk: 128),
    };

    private sealed record Base(float[] Emb, float[] Head);
    private static Base Tables()
    {
        var rng = new Random(77);
        return new Base(Rnd(rng, V * H, 1f), Rnd(rng, V * H, 0.25f));
    }

    private sealed record Rig(VulkanInkling2TransformerModel M, string Path, Inkling2LoraFixture Fx);

    private Rig Build(Inkling2ActFormat act, bool mergeEmb = false, bool mergeHead = false, Site? embSite = null, Site? headSite = null)
    {
        SkipUnlessGpu();
        var b = Tables();
        float[] emb = (float[])b.Emb.Clone(), head = (float[])b.Head.Clone();
        if (mergeEmb) emb = ModelSiteLoraVkHarness.Merge(emb, embSite ?? Emb, V, H);
        if (mergeHead) head = ModelSiteLoraVkHarness.Merge(head, headSite ?? Head, V, H);
        var fx = new Inkling2LoraFixture { VocabOverride = V };
        _owned.Add(fx);
        fx.Tensors["token_embd.weight"] = ([H, V], emb);
        fx.Tensors["output.weight"] = ([H, V], head);
        string path = fx.WriteGguf(q8: true);
        var file = GgufFile.Open(path);
        _owned.Add(file);
        _dev ??= VulkanDevice.Create();
        var m = VulkanInkling2TransformerModel.BuildFromGguf(_dev, file, GgufModelConfigExtractor.Extract(file.Metadata), Inkling2VulkanTests.SpvDir(), Opt(act));
        _owned.Add(m);
        return new Rig(m, path, fx);
    }

    private sealed record Out(float[] Logits, float[] Embed, float[] Norm);

    private static Out Go(VulkanInkling2TransformerModel m, ILoraAdapter? adapter, ModelSiteLoraMutant mutant = ModelSiteLoraMutant.None, bool lastOnly = false, IReadOnlyList<ImageSpan>? images = null)
    {
        var embed = new List<float>(); var norm = new List<float>();
        m.Trace = (name, data, _, _) => { if (name == "embed") embed.AddRange(data); else if (name == "result_norm") norm.AddRange(data); };
        m.ModelSiteMutant = mutant;
        try
        {
            m.ResetSequenceState();
            int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
            using var r = images is not null || lastOnly ? m.ForwardWithImages(Prompt, pos, -1, images ?? [], null, lastOnly, adapter) : ((IModel)m).Forward(Prompt, pos, -1, null, adapter);
            return new Out(new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray(), embed.ToArray(), norm.ToArray());
        }
        finally { m.Trace = null; m.ModelSiteMutant = ModelSiteLoraMutant.None; }
    }

    private static Site[] SitesOf(string which) => which switch { "embedding" => [Emb], "head" => [Head], _ => [Emb, Head] };
    private static LoraAdapter AdapterOf(string which) => ToAdapter("i2-sites", 5, 7.5f, SitesOf(which));

    public static IEnumerable<object[]> ArmsAndSites() =>
        new[] { Inkling2ActFormat.F32, Inkling2ActFormat.F16, Inkling2ActFormat.Bf16 }.SelectMany(a => new[] { "embedding", "head", "both" }.Select(w => new object[] { a, w }));

    [SkippableTheory]
    [MemberData(nameof(ArmsAndSites))]
    public void ModelSitesOnly_MatchMergedWeights(Inkling2ActFormat act, string which)
    {
        using var ad = AdapterOf(which);
        var hook = Build(act);
        var merged = Build(act, mergeEmb: which != "head", mergeHead: which != "embedding");
        var b = Go(hook.M, null);
        var h = Go(hook.M, ad);
        var m = Go(merged.M, null);
        float err = Worst(h.Logits, m.Logits), effect = Worst(h.Logits, b.Logits);
        Console.WriteLine($"{which} [{act}]: hook vs merged {err:E3}, effect {effect:E3}, ratio {err / effect:E2}; applied {hook.M.ModelSiteApplied}");
        Assert.True(effect > 0.05f, $"fixture too weak: effect {effect:E2}");
        Assert.True(hook.M.ModelSiteApplied.Embedding + hook.M.ModelSiteApplied.Head > 0, "no model-site delta was recorded");
        Assert.True(err <= (act == Inkling2ActFormat.F32 ? 0.05f : 0.15f) * effect, $"{which} [{act}]: hook vs merged {err:E3} (effect {effect:E3})");
    }

    /// <summary>F32 arm, independent of any merged model: the embed residual equals RMSNorm(E + delta) * gamma on the host, the head delta (undone through the soft-cap) equals A (B x) of the normed rows.</summary>
    [SkippableFact]
    public void F32Arm_HostComputedExpectations_EmbeddingBeforeNorm_HeadBeforeSoftcap()
    {
        using var ad = AdapterOf("both");
        var rig = Build(Inkling2ActFormat.F32);
        var b = Go(rig.M, null);
        var h = Go(rig.M, ad);
        // The table the model reads: the Q8_0 round trip of the written one.
        using var file = GgufFile.Open(rig.Path);
        float[] Dq(string name) { var d = file.TensorsByName[name]; var t = new float[V * H]; Dequantize.ToFloat32(file.TensorDataPointer(d), t.Length, d.QuantizationType, t); return t; }
        float[] table = Dq("token_embd.weight"), gamma = rig.Fx.Tensors["token_embd_norm.weight"].Data, delta = Emb.MergedTable(V, H);
        float worstEmb = 0, worstAfter = 0;
        for (int t = 0; t < Prompt.Length; t++)
        {
            var v = new double[H];
            for (int c = 0; c < H; c++) v[c] = table[Prompt[t] * H + c] + delta[Prompt[t] * H + c];
            double inv = 1.0 / Math.Sqrt(v.Sum(x => x * x) / H + 1e-6);   // eps of the fixture: compared loosely below
            for (int c = 0; c < H; c++) worstEmb = MathF.Max(worstEmb, MathF.Abs(h.Embed[t * H + c] - (float)(v[c] * inv * gamma[c])));
            var p = new double[H];
            for (int c = 0; c < H; c++) p[c] = table[Prompt[t] * H + c];
            double inv0 = 1.0 / Math.Sqrt(p.Sum(x => x * x) / H + 1e-6);
            for (int c = 0; c < H; c++) worstAfter = MathF.Max(worstAfter, MathF.Abs((float)(p[c] * inv0 * gamma[c]) + delta[Prompt[t] * H + c] - (float)(v[c] * inv * gamma[c])));
        }
        Console.WriteLine($"embed residual vs host RMSNorm(E + delta) * gamma: {worstEmb:E3}; a post-norm add would differ by {worstAfter:E3}");
        Assert.True(worstEmb <= 5e-3f, $"embed rows {worstEmb:E3}");
        Assert.True(worstAfter > 20f * worstEmb, "the fixture cannot tell a before-norm delta from an after-norm one");
        // Head: raw = cap * atanh(logit / cap); hook_raw - base_raw = scale * A (B x) with x the final normed rows of the HOOK run.
        float cap = 30f;
        int rows = Prompt.Length; float worstHead = 0, largest = 0;
        // Head-only comparison on its own adapter, so the residual stream (and x) is identical in both runs.
        using var headOnly = AdapterOf("head");
        var hb = Go(rig.M, null); var hh = Go(rig.M, headOnly);
        double Raw(float l) => cap * Math.Atanh(Math.Clamp(l / cap, -0.999999, 0.999999));
        for (int r = 0; r < rows; r++)
        {
            var tmp = new double[Head.Rank];
            for (int k = 0; k < Head.Rank; k++) { double a = 0; for (int c = 0; c < H; c++) a += (double)Head.B[k * H + c] * hh.Norm[r * H + c]; tmp[k] = a; }
            for (int v2 = 0; v2 < V; v2++)
            {
                double want = 0; for (int k = 0; k < Head.Rank; k++) want += (double)Head.A[v2 * Head.Rank + k] * tmp[k];
                want *= Head.Scale;
                double got = Raw(hh.Logits[r * V + v2]) - Raw(hb.Logits[r * V + v2]);
                worstHead = MathF.Max(worstHead, (float)Math.Abs(got - want)); largest = MathF.Max(largest, (float)Math.Abs(want));
            }
        }
        Console.WriteLine($"head delta (through the soft-cap) vs host A (B x): worst {worstHead:E3}, largest {largest:E3}");
        Assert.True(worstHead <= 1e-3f * Math.Max(1f, largest), $"head delta {worstHead:E3}");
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
        using var ad = AdapterOf(which);
        var hook = Build(Inkling2ActFormat.F32);
        var merged = Build(Inkling2ActFormat.F32, mergeEmb: which == "embedding", mergeHead: which == "head");
        var m = Go(merged.M, null);
        var b = Go(hook.M, null);
        var good = Go(hook.M, ad);
        var bad = Go(hook.M, ad, Enum.Parse<ModelSiteLoraMutant>(mutantName));
        float effect = Worst(good.Logits, b.Logits), okErr = Worst(good.Logits, m.Logits), badErr = Worst(bad.Logits, m.Logits);
        Console.WriteLine($"{mutantName}: real {okErr:E3}, mutant {badErr:E3}, effect {effect:E3}");
        Assert.True(badErr > 4f * okErr && badErr > 0.25f * effect, $"{mutantName}: not noticed (real {okErr:E3}, mutant {badErr:E3}, effect {effect:E3})");
    }

    [SkippableFact]
    public void Head_LastRowOnly_MatchesMergedWeights()
    {
        using var ad = AdapterOf("head");
        var hook = Build(Inkling2ActFormat.F32);
        var merged = Build(Inkling2ActFormat.F32, mergeHead: true);
        var b = Go(hook.M, null, lastOnly: true); var h = Go(hook.M, ad, lastOnly: true); var m = Go(merged.M, null, lastOnly: true);
        Assert.Equal(V, h.Logits.Length);
        float err = Worst(h.Logits, m.Logits), effect = Worst(h.Logits, b.Logits);
        Console.WriteLine($"last-row head: hook vs merged {err:E3}, effect {effect:E3}");
        Assert.True(effect > 0.05f);
        Assert.True(err <= 0.05f * effect, $"last-row head {err:E3} (effect {effect:E3})");
    }

    [SkippableFact]
    public void ScaleZero_PerSite_IsBitIdentical()
    {
        var rig = Build(Inkling2ActFormat.F16);
        var b = Go(rig.M, null);
        using var zero = ToAdapter("z", 5, 7.5f, Emb with { Scale = 0f }, Head with { Scale = 0f });
        var z = Go(rig.M, zero);
        Assert.Equal(b.Logits.Select(BitConverter.SingleToInt32Bits), z.Logits.Select(BitConverter.SingleToInt32Bits));
        Assert.Equal((0L, 0L), rig.M.ModelSiteApplied);
        using var half = ToAdapter("h", 5, 7.5f, Emb, Head with { Scale = 0f });
        Go(rig.M, half);
        var (e, hd) = rig.M.ModelSiteApplied;
        Assert.True(e > 0 && hd == 0, $"embedding applied {e}, head applied {hd}");
    }

    /// <summary>Image rows are not token lookups: with an image span the residual rows of the image stay the base rows, the text rows carry the delta.</summary>
    [SkippableFact]
    public void ImageRows_SkipTheEmbeddingDelta()
    {
        using var ad = AdapterOf("embedding");
        var rig = Build(Inkling2ActFormat.F32);
        var emb = new ImageEmbeddings(4, 1, H, "fixture");
        _owned.Add(emb);
        var rng = new Random(5); var rows = emb.Rows;
        for (int i = 0; i < rows.Length; i++) rows[i] = (Half)(((float)rng.NextDouble() * 2f - 1f) * 1.5f);
        var spans = new[] { new ImageSpan(3, emb) };
        var b = Go(rig.M, null, images: spans); var h = Go(rig.M, ad, images: spans);
        float imageDiff = 0, textDiff = 0;
        for (int t = 0; t < Prompt.Length; t++)
            for (int c = 0; c < H; c++)
            {
                float d = MathF.Abs(h.Embed[t * H + c] - b.Embed[t * H + c]);
                if (t >= 3 && t < 7) imageDiff = MathF.Max(imageDiff, d); else textDiff = MathF.Max(textDiff, d);
            }
        Console.WriteLine($"image rows differ by {imageDiff:E3}, text rows by {textDiff:E3}");
        Assert.Equal(0f, imageDiff);
        Assert.True(textDiff > 1e-2f);
    }

    // ── DoRA at the two model sites (#2333 phase 2) ─────────────────────────────────────────────────────────────────

    private static readonly Site EmbD = Emb.WithMagnitude(V, H, 101), HeadD = Head.WithMagnitude(V, H, 102);

    public static IEnumerable<object[]> DoraArms() =>
        new[] { Inkling2ActFormat.F32, Inkling2ActFormat.F16, Inkling2ActFormat.Bf16 }.SelectMany(a => new[] { "embedding", "head", "both" }.Select(w => new object[] { a, w }));

    private static (Site? E, Site? H) DoraOf(string which, bool zero = false)
    {
        Site? e = which != "head" ? EmbD : null, h = which != "embedding" ? HeadD : null;
        if (zero) { e = e is null ? null : e with { Scale = 0f }; h = h is null ? null : h with { Scale = 0f }; }
        return (e, h);
    }

    private static LoraAdapter DoraAdapter(Site? e, Site? h) => ToAdapter("i2-dora", 5, 7.5f, new[] { e, h }.Where(x => x is not null).Select(x => x!).ToArray());

    /// <summary>g before token_embd_norm (embedding) and before the soft-cap (head), against a merged-DoRA GGUF; the Q8_0 base table is quantised in both arms.</summary>
    [SkippableTheory]
    [MemberData(nameof(DoraArms))]
    public void Dora_MatchesTheMergedDoraModel(Inkling2ActFormat act, string which)
    {
        var (e, h) = DoraOf(which);
        using var ad = DoraAdapter(e, h);
        var hook = Build(act);
        var merged = Build(act, mergeEmb: e is not null, mergeHead: h is not null, embSite: e, headSite: h);
        var b = Go(hook.M, null); var hk = Go(hook.M, ad); var m = Go(merged.M, null);
        float err = Worst(hk.Logits, m.Logits), effect = Worst(hk.Logits, b.Logits);
        Console.WriteLine($"DoRA {which} [{act}]: hook vs merged {err:E3}, effect {effect:E3}, ratio {err / effect:E2}");
        Assert.True(effect > 0.05f, $"fixture too weak: effect {effect:E2}");
        Assert.True(err <= (act == Inkling2ActFormat.F32 ? 0.05f : 0.15f) * effect, $"DoRA {which} [{act}]: hook vs merged {err:E3} (effect {effect:E3})");
    }

    /// <summary>peft: DoRA at scale 0 still rescales (g = m / ||W||), it is not the base path.</summary>
    [SkippableTheory]
    [InlineData("embedding")]
    [InlineData("head")]
    public void Dora_AtScaleZero_StillRescales_NotTheBasePath(string which)
    {
        var (e, h) = DoraOf(which, zero: true);
        using var ad = DoraAdapter(e, h);
        var hook = Build(Inkling2ActFormat.F32);
        var merged = Build(Inkling2ActFormat.F32, mergeEmb: e is not null, mergeHead: h is not null, embSite: e, headSite: h);
        var b = Go(hook.M, null); var hk = Go(hook.M, ad); var m = Go(merged.M, null);
        float err = Worst(hk.Logits, m.Logits), effect = Worst(hk.Logits, b.Logits);
        Console.WriteLine($"DoRA scale 0 {which}: hook vs merged {err:E3}, effect over base {effect:E3}");
        Assert.True(effect > 0.05f, $"a scale-0 DoRA site must still rescale: effect {effect:E2}");
        Assert.True(err <= 0.05f * effect, $"scale-0 DoRA {which}: {err:E3} (effect {effect:E3})");
    }

    public static IEnumerable<object[]> DoraMutantCases() => ModelSiteLoraVkHarness.DoraMutantCases();

    [SkippableTheory]
    [MemberData(nameof(DoraMutantCases))]
    public void DoraMutant_BreaksTheMergedDoraOracle(string mutantName, string which)
    {
        var (e, h) = DoraOf(which);
        using var ad = DoraAdapter(e, h);
        var hook = Build(Inkling2ActFormat.F32);
        var merged = Build(Inkling2ActFormat.F32, mergeEmb: e is not null, mergeHead: h is not null, embSite: e, headSite: h);
        var m = Go(merged.M, null); var b = Go(hook.M, null); var good = Go(hook.M, ad);
        var bad = Go(hook.M, ad, Enum.Parse<ModelSiteLoraMutant>(mutantName));
        float effect = Worst(good.Logits, b.Logits), okErr = Worst(good.Logits, m.Logits), badErr = Worst(bad.Logits, m.Logits);
        Console.WriteLine($"DoRA {which} {mutantName}: real {okErr:E3}, mutant {badErr:E3}, effect {effect:E3}");
        Assert.True(badErr > 4f * okErr && badErr > 0.25f * effect, $"{mutantName}: not noticed (real {okErr:E3}, mutant {badErr:E3}, effect {effect:E3})");
    }

    [SkippableFact]
    public void Dora_OnALayerSite_IsStillRefusedByName()
    {
        var rig = Build(Inkling2ActFormat.F16);
        using var ad = DoraAdapter(EmbD, HeadD);
        nint a = LoraAdapter.AllocAligned(H * 2), b = LoraAdapter.AllocAligned(H * 2), mag = LoraAdapter.AllocAligned(H);
        new Span<float>((void*)mag, H).Fill(1f);
        ad.AddLayerWeights(0, "attn_q", new LoraLayerWeights(a, b, H, H, SiteRank: 2, SiteScale: 1f, MagnitudeHandle: mag));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Go(rig.M, ad));
        Assert.Contains("DoRA", ex.Message, StringComparison.Ordinal);
    }
}
