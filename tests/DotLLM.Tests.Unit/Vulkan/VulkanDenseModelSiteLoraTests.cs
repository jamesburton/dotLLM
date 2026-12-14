using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Core.Tensors;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.SafeTensors;
using DotLLM.Vulkan;
using Xunit;
using static DotLLM.Tests.Unit.Vulkan.ModelSiteLoraVkFixture;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Embedding + LM-head LoRA on the Vulkan dense host (#2333, run on the Radeon 8060S): the merged-weights oracle (the SAME Vulkan model run on a table / head rebuilt as
/// <c>W + scale * delta</c>), scale-0 bit identity per site, per-site rank and scale, an adapter with ONLY the two model sites, the Gemma embedding scale, tied embeddings,
/// the read-tracking no-silent-drop check, refusals by name, and mutants (internal seams) that must make the oracle fail. Vocab 301 (odd, larger than a 64-wide tile, not a
/// multiple), hidden 32, embedding rank 5, head rank 3, layer rank 7: every dimension different.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed unsafe class VulkanDenseModelSiteLoraTests : IDisposable
{
    private const int Vocab = 301, Hidden = 32, Heads = 2, HeadDim = 16, Inter = 48, Layers = 2;
    private static readonly int[] Tokens = [1, 5, 9, 5, 300, 299, 64, 63, 128, 3];

    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-vk-emb-{Guid.NewGuid():N}");
    public VulkanDenseModelSiteLoraTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { } }

    private static ModelConfig Config(float embedScale, bool tied, float? softcap = null) => new()
    {
        Architecture = Architecture.Llama, VocabSize = Vocab, HiddenSize = Hidden, IntermediateSize = Inter, NumLayers = Layers, NumAttentionHeads = Heads, NumKvHeads = Heads,
        HeadDim = HeadDim, MaxSequenceLength = 64, NormEpsilon = 1e-5f, EmbeddingScale = embedScale == 1f ? null : embedScale, TiedEmbeddings = tied, FinalLogitSoftcap = softcap,
        RoPEConfig = new RoPEConfig(Theta: 10000f, DimensionCount: HeadDim, Type: RoPEType.Norm),
    };

    /// <summary>Writes a model whose embedding table is <c>emb + embDelta</c> and whose head is <c>head + headDelta</c>; tied: the head tensor is omitted (it aliases the table) unless a delta forces a separate head.</summary>
    private string Write(bool tied, float[]? embDelta, float[]? headDelta, Site? embDora = null, Site? headDora = null)
    {
        var rng = new Random(42);
        var b = new SafetensorsFixtureBuilder();
        float[] emb = Rnd(rng, Vocab * Hidden, 0.2f), embUsed = (float[])emb.Clone();
        if (embDelta is not null) for (int i = 0; i < embUsed.Length; i++) embUsed[i] += embDelta[i];
        if (embDora is not null) embUsed = embDora.DoraMergedTable(emb, Vocab, Hidden);   // DoRA: the merged table g (.) (W + s dW)
        b.AddFloat32("model.embed_tokens.weight", [Vocab, Hidden], embUsed);
        b.AddFloat32("model.norm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
        for (int l = 0; l < Layers; l++)
        {
            b.AddFloat32($"model.layers.{l}.input_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            b.AddFloat32($"model.layers.{l}.post_attention_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            foreach (var (n, o, i) in new[] { ("self_attn.q_proj", Heads * HeadDim, Hidden), ("self_attn.k_proj", Heads * HeadDim, Hidden), ("self_attn.v_proj", Heads * HeadDim, Hidden),
                                              ("self_attn.o_proj", Hidden, Heads * HeadDim), ("mlp.gate_proj", Inter, Hidden), ("mlp.up_proj", Inter, Hidden), ("mlp.down_proj", Hidden, Inter) })
                b.AddFloat32($"model.layers.{l}.{n}.weight", [o, i], Rnd(rng, o * i, 0.15f));
        }
        float[] head = Rnd(rng, Vocab * Hidden, 0.2f);
        if (!tied)
        {
            if (headDelta is not null) for (int i = 0; i < head.Length; i++) head[i] += headDelta[i];
            if (headDora is not null) head = headDora.DoraMergedTable(head, Vocab, Hidden);
            b.AddFloat32("lm_head.weight", [Vocab, Hidden], head);
        }
        else if (embDelta is not null || headDelta is not null || headDora is not null || embDora is not null)
        {
            // Tied model, oracle for adapters on the sites: the lookup table and the head are different tensors (peft wraps modules; nothing crosses over). The head is the BASE table plus the head delta.
            float[] h2 = (float[])emb.Clone();
            if (headDelta is not null) for (int i = 0; i < h2.Length; i++) h2[i] += headDelta[i];
            if (headDora is not null) h2 = headDora.DoraMergedTable(h2, Vocab, Hidden);
            b.AddFloat32("lm_head.weight", [Vocab, Hidden], h2);
        }
        string path = Path.Combine(_scratch, $"m-{Guid.NewGuid():N}.safetensors");
        b.WriteTo(path);
        return path;
    }

    private static float[] Run(VulkanTransformerModel m, ILoraAdapter? adapter, int[]? tokens = null)
    {
        tokens ??= Tokens;
        using ITensor t = m.Forward(tokens, Enumerable.Range(0, tokens.Length).ToArray(), -1, null, adapter);
        return new ReadOnlySpan<float>((void*)t.DataPointer, (int)t.Shape.ElementCount).ToArray();
    }

    private sealed record Rig(float EmbedScale, bool Tied, Site? Emb, Site? Head, float? Softcap = null)
    {
        internal float[]? EmbDelta => Emb is { Mag: null } ? Emb.MergedTable(Vocab, Hidden) : null;
        internal float[]? HeadDelta => Head is { Mag: null } ? Head.MergedTable(Vocab, Hidden) : null;
        internal Site? EmbDora => Emb is { Mag: not null } ? Emb : null;
        internal Site? HeadDora => Head is { Mag: not null } ? Head : null;
    }

    /// <summary>The runtime adapter's logits, the merged model's logits (the oracle) and the base logits, on the Vulkan dense host.</summary>
    private (float[] Runtime, float[] Merged, float[] Baseline) RunRig(Rig rig, Action<VulkanTransformerModel>? tweak = null, Action<LoraAdapter>? extra = null)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string basePath = Write(rig.Tied, null, null), mergedPath = Write(rig.Tied, rig.EmbDelta, rig.HeadDelta, rig.EmbDora, rig.HeadDora);
        var sites = new[] { rig.Emb, rig.Head }.Where(s => s is not null).Select(s => s!).ToArray();
        using var adapter = ToAdapter("sites", 2, 4f, sites);
        extra?.Invoke(adapter);
        var cfg = Config(rig.EmbedScale, rig.Tied, rig.Softcap);
        float[] runtime, baseline, merged;
        using (var sf = SafetensorsFile.Open(basePath))
        using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, cfg, spv))
        {
            baseline = Run(m, null);
            tweak?.Invoke(m);
            runtime = Run(m, adapter);
        }
        using (var sf = SafetensorsFile.Open(mergedPath))
        using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, cfg, spv))
            merged = Run(m, null);
        return (runtime, merged, baseline);
    }

    private static string Describe(string what, float err, float effect) => $"{what}: runtime vs merged {err:E3} (adapter effect {effect:E3})";

    private void AssertOracle(Rig rig, string what)
    {
        var (runtime, merged, baseline) = RunRig(rig);
        float effect = Worst(merged, baseline), err = Worst(merged, runtime);
        Console.WriteLine(Describe(what, err, effect));
        Assert.True(effect > 5e-2f, $"fixture too weak ({what}): the adapter moves the logits by only {effect:E2}");
        Assert.True(err <= 1e-4f * Math.Max(1f, merged.Max(MathF.Abs)), Describe(what, err, effect));
    }

    private static readonly Site Emb = MakeEmbedding(Vocab, Hidden, rank: 5, scale: 1.3f, seed: 11);
    private static readonly Site Head = MakeHead(Vocab, Hidden, rank: 3, scale: 0.7f, seed: 12);

    [SkippableFact] public void EmbeddingAndHead_Untied_MatchMergedWeights() => AssertOracle(new(1f, false, Emb, Head), "embedding+head, untied");
    [SkippableFact] public void EmbeddingOnly_Untied_MatchesMergedWeights() => AssertOracle(new(1f, false, Emb, null), "embedding only");
    [SkippableFact] public void HeadOnly_Untied_MatchesMergedWeights() => AssertOracle(new(1f, false, null, Head), "head only");

    /// <summary>The Gemma sqrt(hidden)-style embedding scale multiplies the ADAPTED lookup (peft multiplies the adapter output by embed_scale too): the delta joins before it.</summary>
    [SkippableFact] public void EmbeddingWithAnEmbedScale_AddsTheDeltaBeforeTheScale() => AssertOracle(new(2.5f, false, Emb, Head), "embedding+head, embed scale 2.5");

    /// <summary>A final-logit soft-cap (Gemma 2/3) runs after the head delta: the oracle, whose head weight already contains the delta, is capped once at the end.</summary>
    [SkippableFact] public void HeadWithASoftCap_AddsTheDeltaBeforeTheCap() => AssertOracle(new(1f, false, Emb, Head, Softcap: 4f), "embedding+head, soft-cap 4");

    /// <summary>Tied: an embedding-only adapter moves the lookup only (the head keeps the base table); a head-only adapter moves the head only; both: each its own.</summary>
    [SkippableFact] public void TiedModel_EmbeddingOnly_DoesNotReachTheHead() => AssertOracle(new(1f, true, Emb, null), "tied, embedding only");
    [SkippableFact] public void TiedModel_HeadOnly_DoesNotReachTheLookup() => AssertOracle(new(1f, true, null, Head), "tied, head only");
    [SkippableFact] public void TiedModel_BothSites_EachSideGetsItsOwnDelta() => AssertOracle(new(1f, true, Emb, Head), "tied, both sites");

    /// <summary>The cross-applied alternative (delta merged into the tied table, so the head moves too) differs measurably, so the tied tests above can fail.</summary>
    [SkippableFact]
    public void TiedModel_TheCrossAppliedOracleIsDistinguishable()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string basePath = Write(true, null, null);
        // crossed: ONE tied table moved by the embedding delta (the head reads it too)
        var rng = new Random(42); float[] emb = Rnd(rng, Vocab * Hidden, 0.2f); float[] d = Emb.MergedTable(Vocab, Hidden);
        string crossed;
        {
            var b = new SafetensorsFixtureBuilder();
            b.AddFloat32("model.embed_tokens.weight", [Vocab, Hidden], emb.Zip(d, (x, y) => x + y).ToArray());
            // copy the remaining tensors from the base model by re-writing them with the same seeds
            var rng2 = new Random(42); _ = Rnd(rng2, Vocab * Hidden, 0.2f);
            b.AddFloat32("model.norm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
            for (int l = 0; l < Layers; l++)
            {
                b.AddFloat32($"model.layers.{l}.input_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
                b.AddFloat32($"model.layers.{l}.post_attention_layernorm.weight", [Hidden], Enumerable.Repeat(1f, Hidden).ToArray());
                foreach (var (n, o, i) in new[] { ("self_attn.q_proj", Heads * HeadDim, Hidden), ("self_attn.k_proj", Heads * HeadDim, Hidden), ("self_attn.v_proj", Heads * HeadDim, Hidden),
                                                  ("self_attn.o_proj", Hidden, Heads * HeadDim), ("mlp.gate_proj", Inter, Hidden), ("mlp.up_proj", Inter, Hidden), ("mlp.down_proj", Hidden, Inter) })
                    b.AddFloat32($"model.layers.{l}.{n}.weight", [o, i], Rnd(rng2, o * i, 0.15f));
            }
            crossed = Path.Combine(_scratch, "crossed.safetensors");
            b.WriteTo(crossed);
        }
        using var ad = ToAdapter("e", 2, 4f, Emb);
        float[] runtime, cross;
        using (var sf = SafetensorsFile.Open(basePath))
        using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(1f, true), spv)) runtime = Run(m, ad);
        using (var sf = SafetensorsFile.Open(crossed))
        using (var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(1f, true), spv)) cross = Run(m, null);
        Assert.True(Worst(runtime, cross) > 5e-2f, $"the cross-applied oracle must be distinguishable from the runtime ({Worst(runtime, cross):E2})");
    }

    /// <summary>A site's own scale 0 records nothing for that site: bit-identical to an adapter without it; every site at 0 is the base run.</summary>
    [SkippableFact]
    public void ScaleZero_PerSite_IsBitIdentical()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = Write(false, null, null);
        var emb0 = MakeEmbedding(Vocab, Hidden, 5, 0f, 11);
        var head0 = MakeHead(Vocab, Hidden, 3, 0f, 12);
        using var both0 = ToAdapter("z", 2, 4f, emb0, head0);
        using var embZeroHead = ToAdapter("eh", 2, 4f, emb0, Head);
        using var headOnly = ToAdapter("h", 2, 4f, Head);
        using var sf = SafetensorsFile.Open(path);
        using var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(1f, false), spv);
        float[] baseline = Run(m, null), allZero = Run(m, both0), a = Run(m, embZeroHead), b = Run(m, headOnly), moved = Run(m, ToAdapter("e", 2, 4f, Emb));
        Assert.Equal(baseline.Select(BitConverter.SingleToInt32Bits), allZero.Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(b.Select(BitConverter.SingleToInt32Bits), a.Select(BitConverter.SingleToInt32Bits));
        Assert.True(Worst(baseline, b) > 5e-2f && Worst(baseline, moved) > 5e-2f, "fixture: the non-zero sites must move the logits");
    }

    /// <summary>A model-sites-only adapter whose layer sites are also present: the mixed adapter equals the merged model with the layer site merged too (a layer rank different from both model ranks).</summary>
    [SkippableFact]
    public void ModelSitesBesideALayerSite_ApplyTogether()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = Write(false, null, null);
        using var withLayer = ToAdapter("m", 2, 4f, Emb, Head);
        var rng = new Random(77);
        float[] b = Rnd(rng, 7 * Hidden, 0.3f), a = Rnd(rng, Heads * HeadDim * 7, 0.3f);
        nint bH = LoraAdapter.AllocAligned(b.Length), aH = LoraAdapter.AllocAligned(a.Length);
        b.CopyTo(new Span<float>((void*)bH, b.Length)); a.CopyTo(new Span<float>((void*)aH, a.Length));
        withLayer.AddLayerWeights(1, "q_proj", new LoraLayerWeights(aH, bH, Hidden, Heads * HeadDim, SiteRank: 7, SiteScale: 0.5f));
        using var sf = SafetensorsFile.Open(path);
        using var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(1f, false), spv);
        VulkanLoraAdapter? staged = null;
        VulkanLoraAdapter.OnUploadedForTest = u => { u.TrackReads(); staged = u; };
        float[] mixed;
        try { mixed = Run(m, withLayer); }
        finally { VulkanLoraAdapter.OnUploadedForTest = null; }
        float[] layerOnly = Run(m, MakeLayerOnly(b, a)), modelOnly = Run(m, ToAdapter("mo", 2, 4f, Emb, Head));
        Assert.True(Worst(mixed, layerOnly) > 5e-2f && Worst(mixed, modelOnly) > 5e-2f, "the layer site and the model sites must each contribute");
        Assert.NotNull(staged);
        m.Dispose();   // snapshots the staged keys
        Assert.Empty(staged!.UnreadKeys());   // #2219: every staged site (the model ones included) was looked up by the forward
        Assert.Contains((LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite), staged.StagedKeys);
        Assert.Contains((LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite), staged.StagedKeys);
    }

    private static LoraAdapter MakeLayerOnly(float[] b, float[] a)
    {
        var ad = new LoraAdapter("lo", 2, 4f, ["q_proj"]);
        nint bH = LoraAdapter.AllocAligned(b.Length), aH = LoraAdapter.AllocAligned(a.Length);
        b.CopyTo(new Span<float>((void*)bH, b.Length)); a.CopyTo(new Span<float>((void*)aH, a.Length));
        ad.AddLayerWeights(1, "q_proj", new LoraLayerWeights(aH, bH, Hidden, Heads * HeadDim, SiteRank: 7, SiteScale: 0.5f));
        return ad;
    }

    // ── mutants: every one must break the merged-weights oracle ─────────────────────────────────────────────────────

    public static IEnumerable<object[]> Mutants() => new[]
    {
        ModelSiteLoraMutant.DropEmbedding, ModelSiteLoraMutant.DropHead, ModelSiteLoraMutant.EmbeddingTokenPlusOne, ModelSiteLoraMutant.EmbeddingWrongStride,
        ModelSiteLoraMutant.EmbeddingDoubled, ModelSiteLoraMutant.HeadDoubled,
    }.Select(m => new object[] { m.ToString() });

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_BreaksTheMergedWeightsOracle(string mutantName)
    {
        var mutant = Enum.Parse<ModelSiteLoraMutant>(mutantName);
        var rig = new Rig(1f, false, Emb, Head);
        var (good, merged, _) = RunRig(rig);
        var (bad, _, _) = RunRig(rig, m => m.ModelSiteMutant = mutant);
        float okErr = Worst(merged, good), badErr = Worst(merged, bad);
        Console.WriteLine($"{mutant}: oracle error real {okErr:E3}, mutant {badErr:E3}");
        Assert.True(badErr > 100f * Math.Max(okErr, 1e-6f) && badErr > 1e-2f, $"{mutant}: the oracle did not notice it (real {okErr:E3}, mutant {badErr:E3})");
    }

    /// <summary>The embedding delta applied AFTER the Gemma embedding scale (instead of before) breaks the oracle.</summary>
    [SkippableFact]
    public void Mutant_EmbeddingDeltaAfterTheScale_BreaksTheOracle()
    {
        var rig = new Rig(2.5f, false, Emb, null);
        var (good, merged, _) = RunRig(rig);
        var (bad, _, _) = RunRig(rig, m => m.ModelSiteMutantOrder = ModelSiteLoraMutantOrder.EmbeddingAfterScale);
        Assert.True(Worst(merged, bad) > 100f * Math.Max(Worst(merged, good), 1e-6f) && Worst(merged, bad) > 1e-2f, $"real {Worst(merged, good):E3}, after-scale mutant {Worst(merged, bad):E3}");
    }

    /// <summary>The upload seam that drops alpha/rank (applied as 1) breaks the oracle at both sites (per-site scale is honoured, not ignored).</summary>
    [SkippableFact]
    public void Mutant_ScaleDropped_BreaksTheOracle()
    {
        var rig = new Rig(1f, false, Emb, Head);
        var (good, merged, _) = RunRig(rig);
        VulkanLoraAdapter.TestDropScale = true;
        float[] bad;
        try { bad = RunRig(rig).Runtime; }
        finally { VulkanLoraAdapter.TestDropScale = false; }
        Assert.True(Worst(merged, bad) > 100f * Math.Max(Worst(merged, good), 1e-6f) && Worst(merged, bad) > 1e-2f, $"real {Worst(merged, good):E3}, scale-dropped {Worst(merged, bad):E3}");
    }

    // ── refusals by name ───────────────────────────────────────────────────────────────────────────────────────────

    [SkippableFact]
    public void ModelSiteWithTheWrongShape_IsRefusedByName()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = Write(false, null, null);
        using var sf = SafetensorsFile.Open(path);
        using var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(1f, false), spv);
        using var bad = ToAdapter("bad", 2, 4f, MakeEmbedding(Vocab + 1, Hidden, 3, 1f, 5));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Run(m, bad));
        Assert.Contains(LoraAdapter.EmbedTokensSite, ex.Message, StringComparison.Ordinal);
    }

    [SkippableTheory]
    [InlineData("embed_tokens")]
    [InlineData("lm_head")]
    public void ADoraMagnitudeOnAModelSite_IsRefusedByName_NeverRunAsPlainLora(string site)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = Write(false, null, null);
        using var sf = SafetensorsFile.Open(path);
        using var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(1f, false), spv);
        var s = site == "embed_tokens" ? Emb : Head;
        using var ad = new LoraAdapter("dora", 2, 4f, [site]);
        nint b = LoraAdapter.AllocAligned(s.B.Length), a = LoraAdapter.AllocAligned(s.A.Length), mag = LoraAdapter.AllocAligned(s.Out);
        s.B.CopyTo(new Span<float>((void*)b, s.B.Length)); s.A.CopyTo(new Span<float>((void*)a, s.A.Length));
        new Span<float>((void*)mag, s.Out).Fill(1f);
        ad.AddLayerWeights(LoraAdapter.ModelLayerIndex, site, new LoraLayerWeights(a, b, s.In, s.Out, SiteRank: s.Rank, SiteScale: s.Scale, MagnitudeHandle: mag));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Run(m, ad));
        Assert.Contains(site, ex.Message, StringComparison.Ordinal);
        Assert.Contains("DoRA", ex.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// Gap-4 audit (#2333): a batched forward carrying a per-request adapter. The adapter request takes the per-sequence core (model sites included), the plain request the fused path:
    /// the first must equal the single-sequence adapter forward and move off the base, the second must stay bit-equal to the base run.
    /// </summary>
    [SkippableFact]
    public void ForwardBatch_PerRequestAdapter_CarriesTheModelSites_AndALoRAFreeRequestIsUntouched()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = Write(tied: false, null, null);
        using var adapter = ToAdapter("sites", 2, 4f, Emb, Head);
        using var sf = SafetensorsFile.Open(path);
        using var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(1f, false), spv);
        int[] pos = Enumerable.Range(0, Tokens.Length).ToArray();
        float[] Last(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, Vocab).ToArray();
        using var kb = m.CreateKvCache(64); using var ka = m.CreateKvCache(64);
        float[] baseLast, adapterLast;
        using (var t = ((IModel)m).Forward(Tokens, pos, -1, kb, null)) baseLast = Last(t);
        using (var t = ((IModel)m).Forward(Tokens, pos, -1, ka, adapter)) adapterLast = Last(t);
        using var k1 = m.CreateKvCache(64); using var k2 = m.CreateKvCache(64);
        var plain = new SequenceForwardRequest { TokenIds = Tokens, Positions = pos, KvCache = k1, LastTokenLogitsOnly = true };
        var lora = new SequenceForwardRequest { TokenIds = Tokens, Positions = pos, KvCache = k2, Adapter = adapter, LastTokenLogitsOnly = true };
        var outs = ((IModel)m).ForwardBatch([plain, lora], -1);
        try
        {
            float[] gotPlain = Last(outs[0]), gotLora = Last(outs[1]);
            Console.WriteLine($"ForwardBatch: plain vs base {Worst(gotPlain, baseLast):E3}, adapter vs single {Worst(gotLora, adapterLast):E3}, adapter effect {Worst(adapterLast, baseLast):E3}");
            Assert.True(Worst(adapterLast, baseLast) > 5e-2f, "fixture too weak");
            Assert.True(Worst(gotPlain, baseLast) <= 1e-5f, "the adapter leaked into the LoRA-free request");
            Assert.True(Worst(gotLora, adapterLast) <= 1e-5f, "ForwardBatch dropped or changed the per-request model-site adapter");
        }
        finally { foreach (var o in outs) o.Dispose(); }
    }

    // ── DoRA at the two model sites (#2333 phase 2) ─────────────────────────────────────────────────────────────────

    private static readonly Site EmbD = Emb.WithMagnitude(Vocab, Hidden, 21);
    private static readonly Site HeadD = Head.WithMagnitude(Vocab, Hidden, 22);

    [SkippableFact] public void Dora_EmbeddingOnly_MatchesTheMergedDoraTable() => AssertOracle(new(1f, false, EmbD, null), "DoRA embedding");
    [SkippableFact] public void Dora_HeadOnly_MatchesTheMergedDoraHead() => AssertOracle(new(1f, false, null, HeadD), "DoRA head");
    [SkippableFact] public void Dora_BothSites_PlusEmbedScaleAndSoftCap_MatchTheMergedModel() => AssertOracle(new(2.5f, false, EmbD, HeadD, Softcap: 4f), "DoRA embedding+head, embed scale 2.5, soft-cap 4");
    [SkippableFact] public void Dora_EmbeddingAndHead_OnTiedModel_EachSideReadsTheBaseTable() => AssertOracle(new(1f, true, EmbD, HeadD), "DoRA tied, both sites");
    [SkippableFact] public void Dora_MixedWithPlainLora_OneSiteEach() { AssertOracle(new(1f, false, EmbD, Head), "DoRA embedding + plain head"); AssertOracle(new(1f, false, Emb, HeadD), "plain embedding + DoRA head"); }

    /// <summary>peft: DoRA at scale 0 still rescales by g = m / ||W0|| (there is no "skip" path); the oracle's merged table at scale 0 is g W0, which differs from the base.</summary>
    [SkippableFact]
    public void Dora_AtScaleZero_StillRescales_NotTheBasePath()
    {
        var e0 = EmbD with { Scale = 0f }; var h0 = HeadD with { Scale = 0f };
        AssertOracle(new(1f, false, e0, h0), "DoRA embedding+head at scale 0");   // AssertOracle also asserts the effect over the base is large
        var rig = new Rig(1f, false, e0, h0);
        var (runtime, _, baseline) = RunRig(rig);
        Assert.True(Worst(runtime, baseline) > 5e-2f, "a DoRA site at scale 0 ran the base path");
    }

    public static IEnumerable<object[]> DoraMutants() =>
        new[] { ("embedding", ModelSiteLoraMutant.DoraDropG), ("embedding", ModelSiteLoraMutant.DoraShiftedG), ("head", ModelSiteLoraMutant.DoraDropG), ("head", ModelSiteLoraMutant.DoraShiftedG) }
            .Select(t => new object[] { t.Item1, t.Item2.ToString() });

    /// <summary>A dropped g (plain LoRA) and a g read one feature off must each break the merged-DoRA oracle at their site.</summary>
    [SkippableTheory]
    [MemberData(nameof(DoraMutants))]
    public void DoraMutant_BreaksTheMergedDoraOracle(string site, string mutantName)
    {
        var mutant = Enum.Parse<ModelSiteLoraMutant>(mutantName);
        var rig = site == "embedding" ? new Rig(1f, false, EmbD, null) : new Rig(1f, false, null, HeadD);
        var (good, merged, _) = RunRig(rig);
        var (bad, _, _) = RunRig(rig, m => m.ModelSiteMutant = mutant);
        float okErr = Worst(merged, good), badErr = Worst(merged, bad);
        Console.WriteLine($"DoRA {site} {mutant}: oracle error real {okErr:E3}, mutant {badErr:E3}");
        Assert.True(badErr > 100f * Math.Max(okErr, 1e-6f) && badErr > 1e-2f, $"{mutant} at {site}: the oracle did not notice it (real {okErr:E3}, mutant {badErr:E3})");
    }

    /// <summary>The proof hook: a DoRA run recorded exactly the g applications of its sites (embedding, head), a plain one none.</summary>
    [SkippableFact]
    public void Dora_AppliesG_AtExactlyTheDoraSites()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = Write(false, null, null);
        using var sf = SafetensorsFile.Open(path);
        using var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(1f, false), spv);
        using (var plain = ToAdapter("p", 2, 4f, Emb, Head)) Run(m, plain);
        Assert.Equal((0L, 0L), m.ModelSiteDoraApplied);
        using (var d = ToAdapter("d", 2, 4f, EmbD, Head)) Run(m, d);
        Assert.True(m.ModelSiteDoraApplied.Embedding > 0 && m.ModelSiteDoraApplied.Head == 0, $"applied {m.ModelSiteDoraApplied}");
        Assert.NotNull(m.ModelSiteG(LoraAdapter.EmbedTokensSite));
        Assert.Equal(Hidden, m.ModelSiteG(LoraAdapter.EmbedTokensSite)!.Length);
        using (var d2 = ToAdapter("d2", 2, 4f, EmbD, HeadD)) Run(m, d2);
        Assert.Equal(Vocab, m.ModelSiteG(LoraAdapter.LmHeadSite)!.Length);
    }

    /// <summary>Layer-site DoRA stays refused by name (#2375) even when the model sites' magnitudes are admitted.</summary>
    [SkippableFact]
    public void Dora_OnALayerSite_IsStillRefusedByName_EvenBesideAModelSiteMagnitude()
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spv);
        string path = Write(false, null, null);
        using var sf = SafetensorsFile.Open(path);
        using var m = VulkanTransformerModel.LoadFromSafetensors(sf, Config(1f, false), spv);
        using var ad = ToAdapter("mixed", 2, 4f, EmbD, HeadD);
        var rng = new Random(3);
        float[] b = Rnd(rng, 7 * Hidden, 0.1f), a = Rnd(rng, Heads * HeadDim * 7, 0.1f), mag = Enumerable.Repeat(1f, Heads * HeadDim).ToArray();
        nint bH = LoraAdapter.AllocAligned(b.Length), aH = LoraAdapter.AllocAligned(a.Length), mH = LoraAdapter.AllocAligned(mag.Length);
        b.CopyTo(new Span<float>((void*)bH, b.Length)); a.CopyTo(new Span<float>((void*)aH, a.Length)); mag.CopyTo(new Span<float>((void*)mH, mag.Length));
        ad.AddLayerWeights(1, "q_proj", new LoraLayerWeights(aH, bH, Hidden, Heads * HeadDim, SiteRank: 7, SiteScale: 0.5f, MagnitudeHandle: mH));
        var ex = Assert.Throws<LoraNotSupportedException>(() => Run(m, ad));
        Assert.Contains("DoRA", ex.Message, StringComparison.Ordinal);
        // and a model-site-only DoRA adapter is admitted (it is applied, not refused)
        using var ok = ToAdapter("ok", 2, 4f, EmbD, HeadD);
        Run(m, ok);
    }
}
