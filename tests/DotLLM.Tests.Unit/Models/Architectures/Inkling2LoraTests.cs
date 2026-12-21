using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Core.Vision;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Runtime LoRA on the CPU Inkling 2 reference (#2143). The oracle is the adapter MERGED into the F32 weights of an identical synthetic model (<see cref="Inkling2LoraFixture.Merge"/>, no hook code
/// involved): runtime <c>y += (alpha / rank) (x B) A</c> and the merged <c>W + (alpha / rank) A B</c> are the same linear map. Rank 5 and alpha 7 (scale 1.4) so a dropped scale, a rank / alpha mix-up
/// and a transposed factor each give a different model; every dimension of the fixture is distinct (see <see cref="Inkling2LoraFixture"/>).
/// </summary>
public sealed class Inkling2LoraTests : IDisposable
{
    private const int Rank = 5;
    private const float Alpha = 7f;
    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];

    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];

    public Inkling2LoraTests(ITestOutputHelper output) => _output = output;

    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); }

    private static Inkling2Options ExactOptions => new(LoopController: QuantizationType.F32, ConvState: Inkling2ConvStateStorage.F32);

    private (Inkling2TransformerModel Model, Inkling2LoraFixture Fx) Load(Inkling2LoraFixture? fx = null)
    {
        fx ??= new Inkling2LoraFixture();
        _owned.Add(fx);
        var file = GgufFile.Open(fx.WriteGguf(q8: false));
        _owned.Add(file);
        var cfg = GgufModelConfigExtractor.Extract(file.Metadata);
        var model = Inkling2TransformerModel.LoadFromGguf(file, cfg, ThreadingConfig.SingleThreaded, ExactOptions);
        _owned.Add(model);
        return (model, fx);
    }

    private static unsafe float[] Run(Inkling2TransformerModel m, int[] ids, ILoraAdapter? adapter, int[]? chunks = null, int skip = 0)
    {
        using var st = m.CreateState();
        var all = new List<float>();
        int at = 0;
        foreach (int n in chunks ?? [ids.Length])
        {
            using var r = m.ForwardWithState(ids.AsSpan(at, n), Enumerable.Range(at, n).ToArray(), -1, st, lastTokenLogitsOnly: false, adapter);
            all.AddRange(new ReadOnlySpan<float>((void*)r.DataPointer, n * r.Shape[1]).ToArray());
            at += n;
        }
        return all.ToArray();
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { Assert.True(float.IsFinite(a[i]) && float.IsFinite(b[i])); m = Math.Max(m, Math.Abs(a[i] - b[i])); }
        return m;
    }

    // The adapter's effect on the logits must dwarf the merged-vs-runtime difference, or the oracle cannot fail.
    private const float Tol = 2e-3f, MinEffect = 10 * Tol;   // the effect must be 10x the parity bound (k_conv_proj moves the logits by 0.043 with the width-192 experts)

    private static bool IsExpertGroup(string proj, string kind) => proj.StartsWith("mlp.experts.", StringComparison.Ordinal) && proj.EndsWith(kind, StringComparison.Ordinal);

    /// <summary>Site groups: one dense site name at a time (every layer that has it) and each controller matrix kind, so a failure names the site.</summary>
    public static IEnumerable<object[]> Groups()
    {
        foreach (string p in new[] { "q_proj", "k_proj", "v_proj", "o_proj", "gate_attn", "attn_sink_proj", "rel_proj", "k_conv_proj", "v_conv_proj", "mlp.gate",
                                      "experts:gate_proj", "experts:up_proj", "experts:down_proj", "controllers:attn", "controllers:k", "controllers:v", "controllers:mlp" })
            yield return [p];
    }

    private static IEnumerable<(int, string)> SitesOfGroup(string g) => Inkling2LoraFixture.AllSites().Where(s =>
        g.StartsWith("experts:", StringComparison.Ordinal) ? IsExpertGroup(s.Proj, g["experts:".Length..])
        : g.StartsWith("controllers:", StringComparison.Ordinal) ? s.Proj.StartsWith("controllers." + g["controllers:".Length..] + ".", StringComparison.Ordinal)
        : s.Proj == g);

    [Theory]
    [MemberData(nameof(Groups))]
    public void SiteGroup_MatchesTheMergedWeightsOracle(string group)
    {
        var (model, fx) = Load();
        using var adapter = Inkling2LoraFixture.BuildAdapter("g", SitesOfGroup(group), Rank, Alpha);
        float[] baseLogits = Run(model, Prompt, null);
        float[] adapted = Run(model, Prompt, adapter);

        var ofx = new Inkling2LoraFixture();
        ofx.Merge(adapter);
        var (merged, _) = Load(ofx);
        float[] oracle = Run(merged, Prompt, null);

        float effect = MaxDiff(adapted, baseLogits), err = MaxDiff(adapted, oracle);
        _output.WriteLine($"{group}: adapter effect {effect:G4}, runtime-vs-merged {err:G3}");
        Assert.True(effect > MinEffect, $"{group}: the adapter must move the logits (effect {effect}); otherwise the oracle cannot fail");
        Assert.True(err < Tol, $"{group}: runtime LoRA differs from the merged-weights oracle by {err}");
    }

    /// <summary>
    /// The grid fixture behind the Vulkan merged oracle (#2143): the base and a merged all-sites rank-70 grid adapter both store exactly in Q8_0 / BF16, a block that outgrows its anchor
    /// is caught by the self-check, and on the CPU the grid adapter's runtime delta equals its merge like any other adapter.
    /// </summary>
    [Fact]
    public void GridFixture_MergeStaysExact_TheSelfCheckCanFail_AndTheCpuHookMatchesTheMerge()
    {
        using var probe = new Inkling2LoraFixture(grid: true);
        probe.AssertMergedIsExact();   // the base itself
        using var adapter = probe.BuildGridAdapter("grid", Inkling2LoraFixture.AllSites(), 70);
        var mfx = new Inkling2LoraFixture(grid: true);
        mfx.Merge(adapter);
        mfx.AssertMergedIsExact();
        // the Vulkan suite's single-site adapters: gain 10 on every non-expert site of every layer stays exact too
        for (int l = 0; l < Inkling2LoraFixture.NumLayers; l++)
        {
            var dense = Inkling2LoraFixture.SitesOf(l).Where(s => !s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal) && !s.Proj.StartsWith("controllers.", StringComparison.Ordinal)).Select(s => (l, s.Proj));
            var ctrl = Inkling2LoraFixture.SitesOf(l).Where(s => s.Proj.StartsWith("controllers.", StringComparison.Ordinal)).Select(s => (l, s.Proj));
            using var strong = probe.BuildGridAdapter("strong", dense, 16, nnzPerRow: 7, gain: 10);
            using var strongCtrl = probe.BuildGridAdapter("strongc", ctrl, 5, gain: 10);
            if (ctrl.Any()) { using var cfx = new Inkling2LoraFixture(grid: true); cfx.Merge(strongCtrl); cfx.AssertMergedIsExact(); }
            using var sfx = new Inkling2LoraFixture(grid: true);
            sfx.Merge(strong);
            sfx.AssertMergedIsExact();
        }
        // the self-check can fail: push one element past its block's anchor (the block scale changes, the block no longer round-trips)
        using var bad = new Inkling2LoraFixture(grid: true);
        bad.Tensors["blk.0.attn_q.weight"].Data[1] = MathF.ScaleB(200f, -bad.GridExp["blk.0.attn_q.weight"]);
        Assert.Throws<InvalidOperationException>(bad.AssertMergedIsExact);

        var (model, _) = Load(new Inkling2LoraFixture(grid: true));
        var (merged, _) = Load(mfx);
        float[] a = Run(model, Prompt, adapter), o = Run(merged, Prompt, null);
        float effect = MaxDiff(a, Run(model, Prompt, null)), err = MaxDiff(a, o);
        _output.WriteLine($"grid all sites rank 70: effect {effect:G4}, runtime-vs-merged {err:G3}");
        Assert.True(effect > MinEffect);
        Assert.True(err < Tol, $"grid adapter: runtime differs from the merge by {err}");
    }

    /// <summary>DoRA is not additive: the CPU model refuses a DoRA adapter by name at admission, before any state moves, on every adapter-carrying entry point.</summary>
    [Fact]
    public void DoraAdapter_IsRefusedByName_BeforeAnyState()
    {
        var (model, _) = Load();
        using var dora = DotLLM.Tests.Unit.Vulkan.Inkling2VulkanLoraTests.DoraAdapter();
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(dora));
        Assert.Contains("DoRA", ex.Message);
        Assert.Contains("DoRA", Assert.Throws<LoraNotSupportedException>(() => Run(model, Prompt, dora)).Message);
    }

    /// <summary>
    /// The NVFP4 arm of the grid fixture: the written NVFP4 expert banks decode (llama.cpp's <c>dequantize_row_nvfp4</c> port) bit-exactly to the fixture's F32 values, before and
    /// after merging an all-expert grid adapter, and a merged value off the E2M1 integers is caught by the self-check.
    /// </summary>
    [Fact]
    public unsafe void Nvfp4GridFixture_EncodesTheBanksExactly_BeforeAndAfterTheMerge()
    {
        using var fx = new Inkling2LoraFixture(nvfp4Experts: true);
        using var adapter = fx.BuildGridAdapter("x", Inkling2LoraFixture.AllSites(), 5);
        using var mfx = new Inkling2LoraFixture(nvfp4Experts: true);
        mfx.Merge(adapter);
        mfx.AssertMergedIsExact();
        foreach (var f in new[] { fx, mfx })
        {
            using var file = GgufFile.Open(f.WriteGguf(q8: true));
            int banks = 0;
            foreach (var t in file.Tensors.Where(t => t.Name.EndsWith("_exps.weight", StringComparison.Ordinal)))
            {
                Assert.Equal(QuantizationType.NVFP4, t.QuantizationType);
                float[] want = f.Tensors[t.Name].Data, got = new float[want.Length];
                DotLLM.Cpu.Kernels.Dequantize.ToFloat32(file.DataBasePointer + (nint)t.DataOffset, want.Length, QuantizationType.NVFP4, got);
                Assert.True(want.AsSpan().SequenceEqual(got), $"{t.Name} does not decode to the fixture values");
                banks++;
            }
            Assert.Equal(2 * Inkling2LoraFixture.NumLayers, banks);
        }
        Assert.NotEqual(fx.Tensors["blk.3.ffn_down_exps.weight"].Data, mfx.Tensors["blk.3.ffn_down_exps.weight"].Data);
        mfx.Tensors["blk.0.ffn_down_exps.weight"].Data[0] = 5 * MathF.ScaleB(1f, -4);   // 5 steps: not an E2M1 integer
        Assert.Throws<InvalidOperationException>(mfx.AssertMergedIsExact);
    }

    [Fact]
    public void AllSites_ChunkedPrefillAndDecode_MatchTheMergedOracle()
    {
        var (model, _) = Load();
        using var adapter = Inkling2LoraFixture.BuildAdapter("all", Inkling2LoraFixture.AllSites(), Rank, Alpha);
        var mfx = new Inkling2LoraFixture();
        mfx.Merge(adapter);
        var (merged, _) = Load(mfx);
        int[] chunks = [5, 4, 1, 1, 1];   // a prefill split over two chunks, then single-token decode (state carries across both loop passes)
        float[] a = Run(model, Prompt, adapter, chunks), o = Run(merged, Prompt, null, chunks);
        float effect = MaxDiff(a, Run(model, Prompt, null, chunks)), err = MaxDiff(a, o);
        _output.WriteLine($"all sites chunked: effect {effect:G4}, runtime-vs-merged {err:G3}");
        Assert.True(effect > MinEffect);
        Assert.True(err < Tol, $"runtime LoRA differs from the merged oracle by {err}");
        // The chunked adapted run must also equal the single-call adapted run: the adapter does not depend on the chunking.
        Assert.True(MaxDiff(a, Run(model, Prompt, adapter)) < Tol);
    }

    /// <summary>
    /// The conv windows and K/V are conditioned on the adapter that advanced them: continuing a state under another adapter, the base model, or a zero-scale adapter (which counts as the base) is refused
    /// before anything runs; a fresh or reset state starts under any owner. Mutant: no ownership guard.
    /// </summary>
    [Fact]
    public void CrossAdapterContinuation_IsRefused_AndAFreshOrResetStateRestarts()
    {
        var (model, _) = Load();
        using var a = Inkling2LoraFixture.BuildAdapter("a", Inkling2LoraFixture.AllSites(), Rank, Alpha, seed: 11);
        using var c = Inkling2LoraFixture.BuildAdapter("c", Inkling2LoraFixture.AllSites(), Rank, Alpha, seed: 29);
        using var zero = Inkling2LoraFixture.BuildAdapter("zero", Inkling2LoraFixture.AllSites(), Rank, alpha: 0f);
        int n = Prompt.Length;
        using var st = model.CreateState();
        using (var _ = model.ForwardWithState(Prompt, Enumerable.Range(0, n).ToArray(), -1, st, lastTokenLogitsOnly: true, a)) { }
        using (var _ = model.ForwardWithState([4], [n], -1, st, lastTokenLogitsOnly: true, a)) { }   // the same adapter continues
        foreach (var other in new ILoraAdapter?[] { c, null, zero })
            Assert.Throws<LoraStateConflictException>(() => { using var _ = model.ForwardWithState([4], [n + 1], -1, st, lastTokenLogitsOnly: true, other); });
        using (var _ = model.ForwardWithState([4], [n + 1], -1, st, lastTokenLogitsOnly: true, a)) { }   // refusals changed nothing
        // a reset state belongs to nobody; a base-model state refuses an adapter continuation the same way
        st.Reset();
        using (var _ = model.ForwardWithState(Prompt, Enumerable.Range(0, n).ToArray(), -1, st, lastTokenLogitsOnly: true, null)) { }
        Assert.Throws<LoraStateConflictException>(() => { using var _ = model.ForwardWithState([4], [n], -1, st, lastTokenLogitsOnly: true, c); });
        // the default (model-owned) state follows the same rule through the public Forward
        var m = (IModel)model;
        using (var _ = m.Forward(Prompt, Enumerable.Range(0, n).ToArray(), -1, null, a, null, true)) { }
        Assert.Throws<LoraStateConflictException>(() => { using var _ = m.Forward([4], [n], -1, null, c, null, true); });
        using (var _ = m.Forward(Prompt, Enumerable.Range(0, n).ToArray(), -1, null, c, null, true)) { }   // position 0 restarts under another owner
        // mutant: without the guard the cross-adapter continuation runs (so the refusals above are what the guard does)
        model.Mutant = Inkling2Mutant.LoraNoOwnershipGuard;
        try { using var _ = m.Forward([4], [n], -1, null, a, null, true); } finally { model.Mutant = Inkling2Mutant.None; }
    }

    [Fact]
    public void NullAdapter_AndZeroScale_AreBitIdenticalToTheBase()
    {
        var (model, _) = Load();
        float[] baseLogits = Run(model, Prompt, null);
        using var zero = Inkling2LoraFixture.BuildAdapter("zero", Inkling2LoraFixture.AllSites(), Rank, alpha: 0f);   // scale 0
        float[] z = Run(model, Prompt, zero);
        for (int i = 0; i < z.Length; i++) Assert.Equal(baseLogits[i], z[i]);
        using var live = Inkling2LoraFixture.BuildAdapter("live", Inkling2LoraFixture.AllSites(), Rank, Alpha);
        Assert.True(MaxDiff(Run(model, Prompt, live), baseLogits) > MinEffect);
        // After an adapted call the base is untouched (no merge into shared weights, no state left on the model).
        float[] again = Run(model, Prompt, null);
        for (int i = 0; i < again.Length; i++) Assert.Equal(baseLogits[i], again[i]);
    }

    [Fact]
    public void WrongScale_IsADifferentModel_FromTheOracle()
    {
        // Substitution: an oracle merged with scale 1 instead of alpha / rank must NOT match; the oracle test has no slack for a dropped scale.
        var (model, _) = Load();
        using var adapter = Inkling2LoraFixture.BuildAdapter("s", Inkling2LoraFixture.AllSites(), Rank, Alpha);
        using var unscaled = Inkling2LoraFixture.BuildAdapter("s", Inkling2LoraFixture.AllSites(), Rank, alpha: Rank);   // same factors, scale 1
        var mfx = new Inkling2LoraFixture();
        mfx.Merge(unscaled);
        var (wrong, _) = Load(mfx);
        Assert.True(MaxDiff(Run(model, Prompt, adapter), Run(wrong, Prompt, null)) > 10 * Tol);
    }

    public static IEnumerable<object[]> Mutants() =>
    [
        ["LoraSkipSite", "q_proj"], ["LoraSkipSite", "k_proj"], ["LoraSkipSite", "v_proj"], ["LoraSkipSite", "o_proj"],
        ["LoraSkipSite", "gate_attn"], ["LoraSkipSite", "attn_sink_proj"], ["LoraSkipSite", "rel_proj"],
        ["LoraSkipSite", "k_conv_proj"], ["LoraSkipSite", "v_conv_proj"], ["LoraSkipSite", "mlp.gate"],
        ["LoraSkipSite", "mlp.experts.*"], ["LoraSkipSite", "controllers.*"],
        ["LoraSlotKeyed", null!], ["LoraWrongLayer", null!], ["LoraPass0Only", null!],
        ["LoraBeforeExpertScale", null!], ["LoraSwapGateUp", null!], ["LoraDownAfterRouteWeight", null!],
    ];

    [Theory]
    [MemberData(nameof(Mutants))]
    public void Mutant_ChangesTheLogits_SoTheOracleTestsCanFail(string mutantName, string? site)
    {
        var (model, _) = Load();
        using var adapter = Inkling2LoraFixture.BuildAdapter("m", Inkling2LoraFixture.AllSites(), Rank, Alpha);
        float[] good = Run(model, Prompt, adapter);
        var mutant = Enum.Parse<Inkling2Mutant>(mutantName);
        model.Mutant = mutant; model.LoraMutantSite = site;
        float[] bad = Run(model, Prompt, adapter);
        model.Mutant = Inkling2Mutant.None; model.LoraMutantSite = null;
        float diff = MaxDiff(good, bad);
        _output.WriteLine($"{mutant} {site}: mutant moves the logits by {diff:G4}");
        Assert.True(diff > 10 * Tol, $"{mutant} {site} survived: the suite could not tell the wrong implementation from the right one (diff {diff})");
    }

    [Fact]
    public void ControllersApplyOnEveryLoopPass_NotJustTheFirst()
    {
        // Layers 2..3 are the core; controllers run only from pass 1 on, so a controller-only adapter has no effect on a 1-pass model but does here.
        var (model, _) = Load();
        using var adapter = Inkling2LoraFixture.BuildAdapter("c", SitesOfGroup("controllers:attn").Concat(SitesOfGroup("controllers:mlp")), Rank, Alpha);
        Assert.True(MaxDiff(Run(model, Prompt, adapter), Run(model, Prompt, null)) > MinEffect);
    }

    // ───────────────────────────── admission ─────────────────────────────

    private static LoraAdapter OneSite(int layer, string proj, int? inDim = null, int? outDim = null)
    {
        var (i, o) = inDim.HasValue && outDim.HasValue ? (inDim.Value, outDim.Value) : Inkling2LoraFixture.DimsOf(Math.Min(layer, 5), proj);
        var ad = new LoraAdapter("one", Rank, Alpha, ["x"]);
        ad.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned((long)o * Rank), LoraAdapter.AllocAligned((long)Rank * i), i, o));
        return ad;
    }

    [Fact]
    public void Admission_AcceptsEverySite_AndRefusesWhatCannotBeAppliedWhole()
    {
        var (model, _) = Load();
        using var ok = Inkling2LoraFixture.BuildAdapter("ok", Inkling2LoraFixture.AllSites(), Rank, Alpha);
        model.RequireAdapterAcceptable(ok);   // every site of every layer is accepted

        // Not a linear map of an activation: refused by name, never skipped.
        var bad = new LoraAdapter("bad", Rank, Alpha, ["x"]);
        bad.AddLayerWeights(1, "attn_q_clip", new LoraLayerWeights(LoraAdapter.AllocAligned(Inkling2LoraFixture.HeadDim * Rank), LoraAdapter.AllocAligned(Rank * 4), 4, Inkling2LoraFixture.HeadDim));
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(bad));
        Assert.Contains("attn_q_clip", ex.Message);
        bad.Dispose();

        using var convOnLocal = OneSite(0, "k_conv_proj", Inkling2LoraFixture.Hidden, Inkling2LoraFixture.Taps);                       // layer 0 is local
        Assert.Contains("local", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(convOnLocal)).Message);
        using var controllerOutside = OneSite(1, "controllers.k.gain_weight", Inkling2LoraFixture.GateRank, Inkling2LoraFixture.Hidden);  // layer 1 is outside the core
        Assert.Contains("loop", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(controllerOutside)).Message);
        using var expertOut = OneSite(0, $"mlp.experts.{Inkling2LoraFixture.Experts}.up_proj", Inkling2LoraFixture.Hidden, Inkling2LoraFixture.ExpertFf);
        Assert.Contains("expert", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(expertOut)).Message);
        using var wrongShape = OneSite(0, "q_proj", Inkling2LoraFixture.Hidden, Inkling2LoraFixture.QW - 1);
        Assert.Contains("shape", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(wrongShape)).Message);
        using var layerOut = OneSite(Inkling2LoraFixture.NumLayers, "q_proj", Inkling2LoraFixture.Hidden, Inkling2LoraFixture.QW);
        Assert.Contains("layers", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(layerOut)).Message);

        // And the forward refuses before touching state: a refused adapter does not advance the sequence.
        using var st = model.CreateState();
        Assert.Throws<LoraNotSupportedException>(() => model.ForwardWithState(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, st, false, wrongShape));
        Assert.Equal(0, st.Length);
    }

    [Fact]
    public void ModelDeclaresRuntimeLoraAndImageLora()
    {
        var (model, _) = Load();
        Assert.True(((IModel)model).SupportsRuntimeLora);
        Assert.True(((IImageInputModel)model).SupportsImageLora);
    }

    // ───────────────────────────── images ─────────────────────────────

    private ImageEmbeddings MakeImage(int tokens)
    {
        var emb = new ImageEmbeddings(tokens, 1, Inkling2LoraFixture.Hidden, "fixture");
        _owned.Add(emb);
        var rng = new Random(5);
        var rows = emb.Rows;
        for (int i = 0; i < rows.Length; i++) rows[i] = (Half)(((float)rng.NextDouble() * 2f - 1f) * 1.5f);
        return emb;
    }

    private static unsafe float[] RunImages(Inkling2TransformerModel m, int[] ids, IReadOnlyList<ImageSpan> spans, ILoraAdapter? adapter, int[] chunks)
    {
        using var st = m.CreateState();
        var all = new List<float>();
        int at = 0;
        foreach (int n in chunks)
        {
            using var r = m.ForwardWithImagesAndState(ids.AsSpan(at, n), Enumerable.Range(at, n).ToArray(), -1, st, spans, false, adapter);
            all.AddRange(new ReadOnlySpan<float>((void*)r.DataPointer, n * r.Shape[1]).ToArray());
            at += n;
        }
        return all.ToArray();
    }

    [Fact]
    public unsafe void ImagePlusLora_AdapterAppliesToImageRows_MatchesTheOracle_AndTheMutantDies()
    {
        var (model, _) = Load();
        using var adapter = Inkling2LoraFixture.BuildAdapter("img", Inkling2LoraFixture.AllSites(), Rank, Alpha);
        var mfx = new Inkling2LoraFixture();
        mfx.Merge(adapter);
        var (merged, _) = Load(mfx);
        var emb = MakeImage(4);
        var spans = new[] { new ImageSpan(3, emb) };   // positions 3..6 are image rows; chunked so the image straddles a chunk boundary
        int[] chunks = [5, 7];
        float[] a = RunImages(model, Prompt, spans, adapter, chunks);
        float[] o = RunImages(merged, Prompt, spans, null, chunks);
        float[] baseImg = RunImages(model, Prompt, spans, null, chunks);
        float effect = MaxDiff(a, baseImg), err = MaxDiff(a, o);
        _output.WriteLine($"image+lora: effect {effect:G4}, runtime-vs-merged {err:G3}");
        Assert.True(effect > MinEffect);
        Assert.True(err < Tol, $"image prefill + LoRA differs from the merged oracle by {err}");

        // The interface entry point the engine calls (adapter overload, whole-prompt, single call) is the same computation.
        using (var r = ((IImageInputModel)model).ForwardWithImages(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, spans, null, false, adapter))
        {
            float[] viaInterface = new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray();
            Assert.True(MaxDiff(viaInterface, a) < Tol);
        }

        model.Mutant = Inkling2Mutant.LoraDropOnImages;
        using (var r = ((IImageInputModel)model).ForwardWithImages(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, spans, null, false, adapter))
        {
            float[] dropped = new ReadOnlySpan<float>((void*)r.DataPointer, Prompt.Length * r.Shape[1]).ToArray();
            Assert.True(MaxDiff(dropped, a) > 10 * Tol, "the image-path-drops-the-adapter mutant must change the output");
        }
        model.Mutant = Inkling2Mutant.None;
    }

    // ───────────────────────────── concurrency ─────────────────────────────

    [Fact]
    public async Task ConcurrentForwards_OnDifferentStatesAndAdapters_DoNotShareAnAdapter()
    {
        var (model, _) = Load();
        using var a1 = Inkling2LoraFixture.BuildAdapter("a1", Inkling2LoraFixture.AllSites(), Rank, Alpha, seed: 11);
        using var a2 = Inkling2LoraFixture.BuildAdapter("a2", Inkling2LoraFixture.AllSites(), Rank, Alpha, seed: 29);
        float[] r1 = Run(model, Prompt, a1), r2 = Run(model, Prompt, a2), r0 = Run(model, Prompt, null);
        Assert.True(MaxDiff(r1, r2) > MinEffect);
        var results = new float[3][];
        var tasks = new[] { (ILoraAdapter?)a1, a2, null }.Select((ad, i) => Task.Run(() => { for (int k = 0; k < 4; k++) results[i] = Run(model, Prompt, ad); })).ToArray();
        await Task.WhenAll(tasks);
        Assert.True(MaxDiff(results[0], r1) < 1e-6f);
        Assert.True(MaxDiff(results[1], r2) < 1e-6f);
        Assert.True(MaxDiff(results[2], r0) < 1e-6f);
    }

    [Fact]
    public unsafe void ForwardBatch_CarriesTheAdapter_PerRequest_NeverSilentlyDropsIt()
    {
        var (model, _) = Load();
        using var adapter = Inkling2LoraFixture.BuildAdapter("fb", Inkling2LoraFixture.AllSites(), Rank, Alpha);
        var mfx = new Inkling2LoraFixture();
        mfx.Merge(adapter);
        var (merged, _) = Load(mfx);
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        float[] oracleAll = Run(merged, Prompt, null);
        int vocab = oracleAll.Length / Prompt.Length;
        float[] oracleLast = oracleAll[^vocab..];
        float[] baseAll = Run(model, Prompt, null);
        foreach (bool lastOnly in new[] { true, false })
        {
            model.ResetSequenceState();
            var req = new SequenceForwardRequest { TokenIds = Prompt, Positions = pos, KvCache = null!, Adapter = adapter, LastTokenLogitsOnly = lastOnly };
            var outs = ((IModel)model).ForwardBatch([req], -1);
            try
            {
                int rows = outs[0].Shape[0];
                float[] last = new ReadOnlySpan<float>((float*)outs[0].DataPointer + (long)(rows - 1) * vocab, vocab).ToArray();
                Assert.True(MaxDiff(last, oracleLast) < Tol, $"lastOnly={lastOnly}: ForwardBatch did not apply the adapter");
                Assert.True(MaxDiff(last, baseAll[^vocab..]) > MinEffect);
            }
            finally { foreach (var t in outs) t.Dispose(); }
        }
    }

    // ───────────────────────────── interface surface ─────────────────────────────

    [Fact]
    public unsafe void InterfaceForward_WithAdapter_AppliesIt_AndTheMtpOverloadsDoNotRefuse()
    {
        var (model, _) = Load();
        using var adapter = Inkling2LoraFixture.BuildAdapter("i", Inkling2LoraFixture.AllSites(), Rank, Alpha);
        var mfx = new Inkling2LoraFixture();
        mfx.Merge(adapter);
        var (merged, _) = Load(mfx);
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        float[] oracle = Run(merged, Prompt, null);

        model.ResetSequenceState();
        using (var r = ((IModel)model).Forward(Prompt, pos, -1, null, adapter))
            Assert.True(MaxDiff(new ReadOnlySpan<float>((void*)r.DataPointer, oracle.Length).ToArray(), oracle) < Tol);
        // The 6 / 7-argument (MTP-state) overloads with no drafter state: the same adapted forward, not a refusal. (The engine does not speculate under an adapter, and the
        // decoder's actual Inkling 2 verify, ForwardWithRecurrentSnapshots, has no adapter parameter: it refuses on an adapted sequence, see below.)
        model.ResetSequenceState();
        using (var r = ((IModel)model).Forward(Prompt, pos, -1, null, adapter, (IMtpState?)null))
            Assert.True(MaxDiff(new ReadOnlySpan<float>((void*)r.DataPointer, oracle.Length).ToArray(), oracle) < Tol);
        model.ResetSequenceState();
        using (var r = ((IModel)model).Forward(Prompt, pos, -1, null, adapter, (IMtpState?)null, false))
            Assert.True(MaxDiff(new ReadOnlySpan<float>((void*)r.DataPointer, oracle.Length).ToArray(), oracle) < Tol);
    }

    /// <summary>
    /// The recurrent-snapshot verify (what the DSpark / MTP decoder calls on Inkling 2) carries no adapter: after an adapted prefill it refuses by name instead of verifying drafts
    /// against the base model; on a base sequence, and after a restart at position 0 without the adapter, it runs.
    /// </summary>
    [Fact]
    public void SnapshotVerify_RefusesOnAnAdaptedSequence_RunsOnABaseOne()
    {
        var (model, _) = Load();
        using var adapter = Inkling2LoraFixture.BuildAdapter("v", Inkling2LoraFixture.AllSites(), Rank, Alpha);
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        model.ResetSequenceState();
        using (((IModel)model).Forward(Prompt, pos, -1, null, adapter, (IMtpState?)null)) { }
        var ex = Assert.Throws<LoraNotSupportedException>(() => ((IModel)model).ForwardWithRecurrentSnapshots([4], [Prompt.Length], -1, null, null));
        Assert.Contains("ForwardWithRecurrentSnapshots", ex.Message);
        using (((IModel)model).Forward(Prompt, pos, -1, null, null, (IMtpState?)null)) { }   // a base restart at position 0 clears it
        using (((IModel)model).ForwardWithRecurrentSnapshots([4], [Prompt.Length], -1, null, null)) { }
    }
}
