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

    private sealed record Run(float[] Logits, List<uint[]> Sel, float[] Embed);
    private static float[] Rows(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, t.Shape[0] * t.Shape[1]).ToArray();

    private static Run Go(VulkanDevice dev, string path, bool f32Act, ILoraAdapter? adapter, bool f32Weights = false, ModelSiteLoraMutant mutant = ModelSiteLoraMutant.None, bool lastOnly = false, Action<VulkanOlalaTransformerModel>? probe = null)
    {
        using var f = GgufFile.Open(path);
        using var m = VulkanOlalaTransformerModel.BuildFromGguf(dev, f, Fx.Config(f), SpvDir(), new OlalaVulkanOptions(ActivationF32: f32Act, AllowF32Weights: f32Weights));
        if (f32Act) m.LoraTmpF32Override = true;
        m.ModelSiteMutant = mutant;
        var sel = new List<uint[]>();
        var embed = new List<float>();
        m.SelectionSink = (_, s, _, _) => sel.Add(s);
        m.Trace = (name, data, _, _) => { if (name == "embed") embed.AddRange(data); };   // the residual right after the embedding site, every chunk
        IModel im = m;
        var all = new List<float>();
        using (var t = im.Forward(Fx.Prompt, Enumerable.Range(0, Fx.Prompt.Length).ToArray(), -1, null, adapter)) all.AddRange(Rows(t));
        for (int j = 0; j < Fx.Decode.Length; j++)
            using (var t = im.Forward([Fx.Decode[j]], [Fx.Prompt.Length + j], -1, null, adapter)) all.AddRange(Rows(t));
        probe?.Invoke(m);
        return new Run(all.ToArray(), sel, embed.ToArray());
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

    // The synthetic Olala model amplifies a BF16-sized perturbation (one flipped BF16 rounding of one embedding element) to about the size of the adapter effect on the logits (the same
    // measurement VulkanOlalaLoraTests documents for its BF16 arm), so the embedding site is gated where it joins: on the residual rows it produces, against the merged table's rows, within
    // one BF16 ulp of the largest row element (2^-7 relative); the logits are measured (and must stay inside the adapter effect). The head site is gated on the logits directly (exact to ~2e-7).
    private static float EmbedUlp(float[] rows) => rows.Max(MathF.Abs) / 128f;

    [SkippableTheory]
    [InlineData("embedding", false)]
    [InlineData("embedding", true)]
    [InlineData("both", false)]
    [InlineData("both", true)]
    public void EmbeddingSite_MatchesMergedTable_AtTheResidual(string which, bool f32Act)
    {
        SkipUnlessGpu();
        using var src = GgufFile.Open(Fx.BasePath());
        using var ad = ToAdapter("olala-model-sites", 5, 7.5f, SitesOf(which));
        string mp = Merged(src, ad);
        try
        {
            using var dev = VulkanDevice.Create();
            int applied = 0;
            var b = Go(dev, Fx.BasePath(), f32Act, null);
            var h = Go(dev, Fx.BasePath(), f32Act, ad, probe: m => applied = (int)m.ModelSiteApplied.Embedding);
            var mg = Go(dev, mp, f32Act, null, f32Weights: true);
            float ulp = EmbedUlp(mg.Embed), err = Worst(h.Embed, mg.Embed), effect = Worst(h.Embed, b.Embed), logitEffect = Worst(h.Logits, b.Logits), logitErr = Worst(h.Logits, mg.Logits);
            Console.WriteLine($"{which} [{(f32Act ? "f32act" : "bf16")}]: residual hook vs merged {err:E3} (1 BF16 ulp {ulp:E3}), residual effect {effect:E3}; logits hook vs merged {logitErr:E3}, effect {logitEffect:E3}; chunks applied {applied}");
            Assert.True(applied > 0, "no embedding delta was recorded");
            Assert.True(effect > 8f * ulp, $"fixture too weak: effect {effect:E2} vs ulp {ulp:E2}");
            Assert.True(err <= ulp, $"{which}: residual hook vs merged {err:E3} > 1 BF16 ulp {ulp:E3}");
            Assert.All(h.Logits, v => Assert.True(float.IsFinite(v)));
        }
        finally { Fx.TryDelete(mp); }
    }

    private static float[] Table(GgufFile f)
    {
        var d = f.TensorsByName["token_embd.weight"];
        var t = new float[V * H];
        DotLLM.Cpu.Kernels.Dequantize.ToFloat32(f.TensorDataPointer(d), t.Length, d.QuantizationType, t);
        return t;
    }

    /// <summary>
    /// Independent of the merged-GGUF writer, in the F32-activation arm (no activation rounding): the residual rows equal <c>unit(E[tok] + delta[tok])</c> computed on the host, i.e. the delta joins the table
    /// row BEFORE Olala's L2 normalisation (adding it to the normalised row would differ by the row norm), and the plain rows equal <c>unit(E[tok])</c>.
    /// </summary>
    [SkippableFact]
    public void EmbeddingDelta_JoinsBeforeTheL2Normalisation_HostComputedRows()
    {
        SkipUnlessGpu();
        using var src = GgufFile.Open(Fx.BasePath());
        using var ad = ToAdapter("olala-emb", 5, 7.5f, Emb);
        using var dev = VulkanDevice.Create();
        var b = Go(dev, Fx.BasePath(), true, null);
        var h = Go(dev, Fx.BasePath(), true, ad);
        float[] table = Table(src), delta = Emb.MergedTable(V, H);
        int[] toks = [.. Fx.Prompt, .. Fx.Decode];
        float worstHook = 0, worstBase = 0, afterNorm = 0;
        for (int t = 0; t < toks.Length; t++)
        {
            var with = new double[H]; var plain = new double[H];
            for (int c = 0; c < H; c++) { plain[c] = table[toks[t] * H + c]; with[c] = plain[c] + delta[toks[t] * H + c]; }
            double nw = Math.Sqrt(with.Sum(x => x * x)), np = Math.Sqrt(plain.Sum(x => x * x));
            for (int c = 0; c < H; c++)
            {
                worstHook = MathF.Max(worstHook, MathF.Abs(h.Embed[t * H + c] - (float)(with[c] / nw)));
                worstBase = MathF.Max(worstBase, MathF.Abs(b.Embed[t * H + c] - (float)(plain[c] / np)));
                afterNorm = MathF.Max(afterNorm, MathF.Abs((float)(plain[c] / np + delta[toks[t] * H + c]) - (float)(with[c] / nw)));   // what a post-normalisation add would have produced
            }
        }
        Console.WriteLine($"residual vs host unit(E + delta): hook {worstHook:E3}, base vs unit(E) {worstBase:E3}; a post-normalisation add would differ by {afterNorm:E3}");
        Assert.True(worstBase <= 1e-5f, $"base rows {worstBase:E3}");
        Assert.True(worstHook <= 2e-4f, $"hook rows {worstHook:E3}");   // the F16 factors carry scale 1.5 folded into B (2^-11 relative on the delta)
        Assert.True(afterNorm > 100f * Math.Max(worstHook, 1e-6f), "the fixture cannot tell a before-norm delta from an after-norm one");
    }

    /// <summary>The oracle's own correctness: the merged table equals base + the host-computed delta (to one BF16 rounding).</summary>
    [Fact]
    public void MergedOracleTable_EqualsBasePlusHostDelta()
    {
        using var src = GgufFile.Open(Fx.BasePath());
        using var ad = ToAdapter("olala-emb", 5, 7.5f, Emb);
        string mp = Merged(src, ad);
        try
        {
            using var m = GgufFile.Open(mp);
            float[] bt = Table(src), mt = Table(m), delta = Emb.MergedTable(V, H);
            float worst = 0, dmax = 0, moved = 0;
            for (int i = 0; i < bt.Length; i++) { worst = MathF.Max(worst, MathF.Abs(mt[i] - bt[i] - delta[i])); dmax = MathF.Max(dmax, MathF.Abs(delta[i])); moved = MathF.Max(moved, MathF.Abs(mt[i] - bt[i])); }
            Console.WriteLine($"merged table vs base + host delta: worst {worst:E3}, largest delta {dmax:E3}, largest change {moved:E3}");
            Assert.True(worst <= 0.01f * dmax + 0.01f, $"worst {worst:E3} (largest delta {dmax:E3})");
        }
        finally { Fx.TryDelete(mp); }
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void HeadSite_MatchesMergedHead_AtTheLogits(bool f32Act)
    {
        SkipUnlessGpu();
        using var src = GgufFile.Open(Fx.BasePath());
        using var ad = ToAdapter("olala-model-sites", 3, 1.5f, Head);
        string mp = Merged(src, ad);
        try
        {
            using var dev = VulkanDevice.Create();
            int applied = 0;
            var b = Go(dev, Fx.BasePath(), f32Act, null);
            var h = Go(dev, Fx.BasePath(), f32Act, ad, probe: m => applied = (int)m.ModelSiteApplied.Head);
            var mg = Go(dev, mp, f32Act, null, f32Weights: true);
            float err = Worst(h.Logits, mg.Logits), effect = Worst(h.Logits, b.Logits);
            Console.WriteLine($"head [{(f32Act ? "f32act" : "bf16")}]: hook vs merged {err:E3}, effect {effect:E3}, chunks applied {applied}");
            Assert.True(applied > 0);
            Assert.True(effect > 2e-2f, $"fixture too weak: {effect:E2}");
            Assert.True(err <= 5e-3f * effect, $"head: hook vs merged {err:E3} (effect {effect:E3})");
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
            bool emb = which == "embedding";
            float ulp = EmbedUlp(mg.Embed);
            float okErr = emb ? Worst(good.Embed, mg.Embed) : Worst(good.Logits, mg.Logits), badErr = emb ? Worst(bad.Embed, mg.Embed) : Worst(bad.Logits, mg.Logits);
            Console.WriteLine($"{mutantName}: real {okErr:E3}, mutant {badErr:E3}");
            Assert.True(emb ? badErr > 4f * ulp : badErr > 100f * Math.Max(okErr, 1e-6f) && badErr > 1e-2f, $"{mutantName}: not noticed (real {okErr:E3}, mutant {badErr:E3}, ulp {ulp:E3})");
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

    // ── DoRA at the two model sites (#2333 phase 2) ─────────────────────────────────────────────────────────────────

    private static readonly Site EmbD = Emb.WithMagnitude(V, H, 101), HeadD = Head.WithMagnitude(V, H, 102);

    private static Site[] DoraSitesOf(string which) => which switch { "embedding" => [EmbD], "head" => [HeadD], "both" => [EmbD, HeadD], "embDoraHeadPlain" => [EmbD, Head], _ => [Emb, HeadD] };

    /// <summary>DoRA at the embedding (g before the L2 normalisation, the residual trace within 1 BF16 ulp) and head (logits) against the merged-DoRA GGUF, F32-activation and BF16-activation arms.</summary>
    [SkippableTheory]
    [InlineData("embedding", false)]
    [InlineData("embedding", true)]
    [InlineData("head", false)]
    [InlineData("head", true)]
    [InlineData("both", true)]
    [InlineData("embDoraHeadPlain", true)]
    [InlineData("embPlainHeadDora", true)]
    public void Dora_MatchesTheMergedDoraModel(string which, bool f32Act)
    {
        SkipUnlessGpu();
        using var src = GgufFile.Open(Fx.BasePath());
        using var ad = ToAdapter("olala-dora", 5, 7.5f, DoraSitesOf(which));
        string mp = Merged(src, ad);
        try
        {
            using var dev = VulkanDevice.Create();
            var b = Go(dev, Fx.BasePath(), f32Act, null);
            var h = Go(dev, Fx.BasePath(), f32Act, ad);
            var mg = Go(dev, mp, f32Act, null, f32Weights: true);
            float ulp = EmbedUlp(mg.Embed), eErr = Worst(h.Embed, mg.Embed), eEff = Worst(h.Embed, b.Embed), lErr = Worst(h.Logits, mg.Logits), lEff = Worst(h.Logits, b.Logits);
            Console.WriteLine($"DoRA {which} [{(f32Act ? "f32act" : "bf16")}]: residual vs merged {eErr:E3} (1 ulp {ulp:E3}, effect {eEff:E3}); logits vs merged {lErr:E3} (effect {lEff:E3})");
            if (which.StartsWith("emb", StringComparison.Ordinal) && which != "embPlainHeadDora" || which == "both" || which == "embedding")
            {
                Assert.True(eEff > 8f * ulp, $"fixture too weak: {eEff:E2} vs {ulp:E2}");
                Assert.True(eErr <= ulp, $"DoRA {which}: residual {eErr:E3} > 1 BF16 ulp {ulp:E3}");
            }
            if (which is "head" or "both" or "embPlainHeadDora")
            {
                Assert.True(lEff > 2e-2f, $"fixture too weak: {lEff:E2}");
                Assert.True(lErr <= 5e-3f * lEff, $"DoRA {which}: logits {lErr:E3} (effect {lEff:E3})");
            }
            Assert.All(h.Logits, v => Assert.True(float.IsFinite(v)));
        }
        finally { Fx.TryDelete(mp); }
    }

    /// <summary>peft: DoRA at scale 0 still rescales (g = m / ||W||), it is not the base path; the merged model carries the same rescale.</summary>
    [SkippableTheory]
    [InlineData("embedding")]
    [InlineData("head")]
    public void Dora_AtScaleZero_StillRescales_NotTheBasePath(string which)
    {
        SkipUnlessGpu();
        using var src = GgufFile.Open(Fx.BasePath());
        var sites = DoraSitesOf(which).Select(s => s with { Scale = 0f }).ToArray();
        using var ad = ToAdapter("olala-dora0", 5, 7.5f, sites);
        string mp = Merged(src, ad);
        try
        {
            using var dev = VulkanDevice.Create();
            var b = Go(dev, Fx.BasePath(), true, null);
            var h = Go(dev, Fx.BasePath(), true, ad);
            var mg = Go(dev, mp, true, null, f32Weights: true);
            bool emb = which == "embedding";
            float ulp = EmbedUlp(mg.Embed), err = emb ? Worst(h.Embed, mg.Embed) : Worst(h.Logits, mg.Logits), eff = emb ? Worst(h.Embed, b.Embed) : Worst(h.Logits, b.Logits);
            Console.WriteLine($"DoRA scale 0 {which}: vs merged {err:E3}, effect over the base {eff:E3}");
            Assert.True(emb ? eff > 8f * ulp : eff > 2e-2f, $"a scale-0 DoRA site must still rescale: effect {eff:E3}");
            Assert.True(emb ? err <= ulp : err <= 5e-3f * eff, $"scale-0 DoRA {which}: {err:E3} (effect {eff:E3})");
        }
        finally { Fx.TryDelete(mp); }
    }

    public static IEnumerable<object[]> DoraMutantCases() => ModelSiteLoraVkHarness.DoraMutantCases();

    [SkippableTheory]
    [MemberData(nameof(DoraMutantCases))]
    public void DoraMutant_BreaksTheMergedDoraOracle(string mutantName, string which)
    {
        SkipUnlessGpu();
        using var src = GgufFile.Open(Fx.BasePath());
        using var ad = ToAdapter("olala-dora", 5, 7.5f, DoraSitesOf(which));
        string mp = Merged(src, ad);
        try
        {
            using var dev = VulkanDevice.Create();
            var mg = Go(dev, mp, true, null, f32Weights: true);
            var good = Go(dev, Fx.BasePath(), true, ad);
            var bad = Go(dev, Fx.BasePath(), true, ad, mutant: Enum.Parse<ModelSiteLoraMutant>(mutantName));
            bool emb = which == "embedding";
            float ulp = EmbedUlp(mg.Embed);
            float okErr = emb ? Worst(good.Embed, mg.Embed) : Worst(good.Logits, mg.Logits), badErr = emb ? Worst(bad.Embed, mg.Embed) : Worst(bad.Logits, mg.Logits);
            Console.WriteLine($"DoRA {which} {mutantName}: real {okErr:E3}, mutant {badErr:E3}");
            Assert.True(emb ? badErr > 4f * ulp : badErr > 100f * Math.Max(okErr, 1e-6f) && badErr > 1e-2f, $"{mutantName}: not noticed (real {okErr:E3}, mutant {badErr:E3}, ulp {ulp:E3})");
        }
        finally { Fx.TryDelete(mp); }
    }

    [SkippableFact]
    public void Dora_OnALayerSite_IsStillRefusedByName()
    {
        SkipUnlessGpu();
        using var dev = VulkanDevice.Create();
        using var ad = ToAdapter("olala-mixed", 5, 7.5f, EmbD, HeadD);
        nint a = LoraAdapter.AllocAligned(H * 2), b = LoraAdapter.AllocAligned(H * 2), mag = LoraAdapter.AllocAligned(H);
        new Span<float>((void*)mag, H).Fill(1f);
        ad.AddLayerWeights(0, "attn_output", new LoraLayerWeights(a, b, H, H, SiteRank: 2, SiteScale: 1f, MagnitudeHandle: mag));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Go(dev, Fx.BasePath(), false, ad));
        Assert.Contains("DoRA", ex.Message, StringComparison.Ordinal);
    }
}
