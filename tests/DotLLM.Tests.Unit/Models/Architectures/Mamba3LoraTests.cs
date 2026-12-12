using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Models.SafeTensors;
using Xunit;
using Xunit.Abstractions;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Runtime LoRA on the CPU Mamba-3 model (#2164, epic #2143). Oracle: the adapter MERGED into the F32 in_proj / out_proj weights of an identical model
/// (<c>W' = W + (alpha / rank) A B</c>; this architecture has no per-tensor output scale). Two layers (a wrong-layer bug cannot hide as "skip"), SISO (hidden 7, 3 heads x 5,
/// N 8: in_proj 57 x 7, out_proj 7 x 15) and MIMO (hidden 6, 2 heads x 6, N 8, rank 3: in_proj 80 x 6, out_proj 6 x 12), every dimension non-square. Rank 5, alpha 7 (scale 1.4).
/// </summary>
public sealed unsafe class Mamba3LoraTests : IDisposable
{
    private const int Vocab = Mamba3LoraFixture.Vocab, Layers = Mamba3LoraFixture.Layers, Rank = Mamba3LoraFixture.Rank;
    private const float Alpha = Mamba3LoraFixture.Alpha;
    private static readonly int[] Prompt = Mamba3LoraFixture.Prompt;

    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];
    public Mamba3LoraTests(ITestOutputHelper output) => _output = output;
    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); }

    private static Mamba3LoraFixture.Shape S(bool mimo) => Mamba3LoraFixture.S(mimo);
    public static IEnumerable<object[]> Shapes() => [[false], [true]];
    private static ModelConfig Config(Mamba3LoraFixture.Shape s) => Mamba3LoraFixture.Config(s);
    private static LoraAdapter Adapter(Mamba3LoraFixture.Shape s, string name, IEnumerable<(int Layer, string Proj)> sites, float alpha = Alpha, int seed = 11, float amp = 0.5f)
        => Mamba3LoraFixture.Adapter(s, name, sites, alpha, seed, amp);
    private static IEnumerable<(int, string)> AllSites() => Mamba3LoraFixture.AllSites();
    private static uint Seed(int seed, string name, int salt) => Mamba3LoraFixture.Seed(seed, name, salt);

    private string WriteFixture(Mamba3LoraFixture.Shape s)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dotllm-m3lora-{Environment.ProcessId}-{Guid.NewGuid():N}.safetensors");
        _owned.Add(new TempCleanup(path));
        Mamba3LoraFixture.WriteFixture(s, path);
        return path;
    }

    /// <summary>Loads the fixture; when <paramref name="merge"/> is given its in_proj / out_proj deltas are folded into private F32 copies of the weights (no hook code involved).</summary>
    private Mamba3TransformerModel Model(Mamba3LoraFixture.Shape s, string path, ILoraAdapter? merge = null)
    {
        var sf = SafetensorsFile.Open(path);
        _owned.Add(sf);
        var m = Mamba3TransformerModel.FromLoadedWeights(Config(s), Mamba3LoraFixture.LoadWeights(s, sf, merge), sf);
        _owned.Add(m);
        return m;
    }

    private static float[] Read(ITensor r) => new ReadOnlySpan<float>((void*)r.DataPointer, (int)(r.Shape[0] * r.Shape[1])).ToArray();

    private static float[] Run(Mamba3TransformerModel m, ILoraAdapter? ad)
    {
        using var r = ((IModel)m).Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, ad);
        return Read(r);
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { Assert.True(float.IsFinite(a[i]) && float.IsFinite(b[i])); m = Math.Max(m, Math.Abs(a[i] - b[i])); }
        return m;
    }

    private const float Tol = 1e-5f, MinEffect = 1e-3f;   // measured runtime-vs-merged error: 0 to 1.2e-7 (F32 rounding)

    [Theory]
    [MemberData(nameof(Shapes))]
    public void EverySiteAlone_AndAllSites_MatchTheMergedOracle(bool mimo)
    {
        var s = S(mimo); string path = WriteFixture(s);
        var model = Model(s, path);
        float[] baseLogits = Run(model, null);
        foreach (string proj in new[] { "in_proj", "out_proj", "*" })
        {
            using var ad = Adapter(s, proj, AllSites().Where(x => proj == "*" || x.Item2 == proj));
            var oracle = Model(s, path, ad);
            float[] a = Run(model, ad), o = Run(oracle, null);
            float effect = MaxDiff(a, baseLogits), err = MaxDiff(a, o);
            _output.WriteLine($"mimo={mimo} {proj}: effect {effect:G4}, runtime-vs-merged {err:G3}; a[0..3]={string.Join(",", a.Take(3))} o[0..3]={string.Join(",", o.Take(3))} base[0..3]={string.Join(",", baseLogits.Take(3))}");
            Assert.True(effect > MinEffect, $"{proj}: the adapter must move the logits (effect {effect})");
            Assert.True(err < Tol, $"{proj}: runtime LoRA differs from the merged oracle by {err}");
        }
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void PersistentState_PrefillThenDecode_MatchesTheOracle_AndStatesDoNotAlias(bool mimo)
    {
        var s = S(mimo); string path = WriteFixture(s);
        var model = Model(s, path);
        using var ad = Adapter(s, "st", AllSites());
        var oracle = Model(s, path, ad);
        var cfg = Config(s);
        using var stA = new Mamba3State(cfg); using var stO = new Mamba3State(cfg); using var stBase = new Mamba3State(cfg);
        int[] pre = Prompt[..4];
        float worst = 0;
        using (var a = model.ForwardWithAdapter(pre, [0, 1, 2, 3], -1, stA, ad)) using (var o = oracle.ForwardWithAdapter(pre, [0, 1, 2, 3], -1, stO, null))
            worst = Math.Max(worst, MaxDiff(Read(a), Read(o)));
        using (var b = model.ForwardWithAdapter(pre, [0, 1, 2, 3], -1, stBase, null)) { }
        for (int t = 4; t < Prompt.Length; t++)
        {
            using var a = model.ForwardWithAdapter([Prompt[t]], [t], -1, stA, ad);
            using var o = oracle.ForwardWithAdapter([Prompt[t]], [t], -1, stO, null);
            worst = Math.Max(worst, MaxDiff(Read(a), Read(o)));
        }
        _output.WriteLine($"mimo={mimo}: prefill + decode steps, runtime-vs-merged {worst:G3}");
        Assert.True(worst < Tol);
        // The adapter-conditioned state is NOT the base state: a state advanced under one adapter must never stand in for another's.
        var sa = stA.SsmState(0); var sb = stBase.SsmState(0);
        float diff = 0; for (int i = 0; i < sa.Length; i++) diff = Math.Max(diff, Math.Abs(sa[i] - sb[i]));
        _output.WriteLine($"adapter-vs-base SSM state difference after the prefill: {diff:G3}");
        Assert.True(diff > 0, "the adapter must condition the recurrent state (otherwise the isolation requirement is moot)");
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void RecurrentState_IsBoundToTheAdapterThatAdvancedIt(bool mimo)
    {
        var s = S(mimo); var model = Model(s, WriteFixture(s));
        using var ad = Adapter(s, "bound", AllSites());
        using var other = Adapter(s, "other", AllSites(), seed: 99);
        using var st = new Mamba3State(Config(s));
        using (model.ForwardWithAdapter(Prompt[..4], [0, 1, 2, 3], -1, st, ad)) { }
        // Continuing under the base model, or another adapter, would blend two models: refused before any compute, state untouched.
        var before = st.SsmState(0).ToArray();
        Assert.Contains("base model", Assert.Throws<InvalidOperationException>(() => model.ForwardWithAdapter([Prompt[4]], [4], -1, st, null)).Message);
        Assert.Contains("bound", Assert.Throws<InvalidOperationException>(() => model.ForwardWithAdapter([Prompt[4]], [4], -1, st, other)).Message);
        Assert.Equal(before, st.SsmState(0).ToArray());
        // The same adapter (also re-wrapped at weight 1, as a per-request --lora path=1.0 is) continues it.
        using (model.ForwardWithAdapter([Prompt[4]], [4], -1, st, new ScaledLoraAdapter(ad, 1f))) { }
        Assert.Throws<InvalidOperationException>(() => model.ForwardWithAdapter([Prompt[5]], [5], -1, st, new ScaledLoraAdapter(ad, 0.5f)));
        // A new sequence (reset) is free to use anything; a base state refuses an adapter the same way.
        st.Reset();
        using (model.ForwardWithAdapter(Prompt[..2], [0, 1], -1, st, null)) { }
        Assert.Throws<InvalidOperationException>(() => model.ForwardWithAdapter([Prompt[2]], [2], -1, st, ad));
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void NullAdapter_AndZeroScale_AreBitIdentical_AndTheBaseIsUntouched(bool mimo)
    {
        var s = S(mimo); var model = Model(s, WriteFixture(s));
        float[] b = Run(model, null);
        using var zero = Adapter(s, "z", AllSites(), alpha: 0f);
        float[] z = Run(model, zero);
        for (int i = 0; i < b.Length; i++) Assert.Equal(b[i], z[i]);
        using var live = Adapter(s, "l", AllSites());
        Assert.True(MaxDiff(Run(model, live), b) > MinEffect);
        float[] again = Run(model, null);
        for (int i = 0; i < b.Length; i++) Assert.Equal(b[i], again[i]);
    }

    public static IEnumerable<object[]> Mutants() =>
    [
        [false, "SkipSite", "in_proj"], [false, "SkipSite", "out_proj"], [false, "WrongLayer", null!], [false, "UnscaledDelta", null!],
        [true, "SkipSite", "in_proj"], [true, "SkipSite", "out_proj"], [true, "WrongLayer", null!], [true, "UnscaledDelta", null!],
    ];

    [Theory]
    [MemberData(nameof(Mutants))]
    public void Mutant_ChangesTheLogits_SoTheOracleTestsCanFail(bool mimo, string mutantName, string? site)
    {
        var s = S(mimo); var model = Model(s, WriteFixture(s));
        using var ad = Adapter(s, "m", AllSites());
        float[] good = Run(model, ad);
        model.LoraMutant = Enum.Parse<Mamba3LoraMutant>(mutantName); model.LoraMutantSite = site;
        float[] bad = Run(model, ad);
        model.LoraMutant = Mamba3LoraMutant.None; model.LoraMutantSite = null;
        float moved = MaxDiff(good, bad);
        _output.WriteLine($"mimo={mimo} {mutantName} {site}: mutant moves the logits by {moved:G4}");
        Assert.True(moved > 10 * Tol, $"{mutantName} {site} survived (moved {moved})");
    }

    [Fact]
    public void Admission_AcceptsBothSites_AndRefusesWhatCannotBeAppliedWhole()
    {
        var s = Mamba3LoraFixture.Siso; var model = Model(s, WriteFixture(s));
        using var ok = Adapter(s, "ok", AllSites());
        model.RequireAdapterAcceptable(ok);
        LoraAdapter One(int layer, string proj, int i, int o)
        {
            var ad = new LoraAdapter("one", Rank, Alpha, ["x"]);
            ad.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned((long)o * Rank), LoraAdapter.AllocAligned((long)Rank * i), i, o));
            return ad;
        }
        foreach (string bad in new[] { "q_proj", "norm", "lm_head", "B_bias", "mlp.gate" })
        {
            using var a = One(0, bad, s.Hidden, s.Hidden);
            Assert.Contains(bad, Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(a)).Message);
        }
        using var shape = One(0, "in_proj", s.Hidden, s.InProj - 1);
        Assert.Contains("shape", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(shape)).Message);
        using var layerOut = One(Layers, "out_proj", s.DInner, s.Hidden);
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(layerOut));
        // A refused adapter reaches no compute: the forward throws before touching a state.
        using var st = new Mamba3State(Config(s));
        Assert.Throws<LoraNotSupportedException>(() => model.ForwardWithAdapter(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, st, shape));
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void ForwardBatch_And_TheMtpOverloads_CarryTheAdapter(bool mimo)
    {
        var s = S(mimo); string path = WriteFixture(s);
        var model = Model(s, path);
        using var ad = Adapter(s, "fb", AllSites());
        var oracle = Model(s, path, ad);
        float[] oAll = Run(oracle, null), bAll = Run(model, null);
        Assert.True(((IModel)model).SupportsRuntimeLora);
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        using var st1 = new Mamba3State(Config(s)); using var st2 = new Mamba3State(Config(s));
        var reqs = new[]
        {
            new SequenceForwardRequest { TokenIds = Prompt, Positions = pos, KvCache = null!, Adapter = ad, MambaState = st1 },
            new SequenceForwardRequest { TokenIds = Prompt, Positions = pos, KvCache = null!, Adapter = null, MambaState = st2 },
        };
        var outs = ((IModel)model).ForwardBatch(reqs, -1);
        try
        {
            Assert.True(MaxDiff(Read(outs[0]), oAll) < Tol, "ForwardBatch dropped or mis-applied request 0's adapter");
            Assert.True(MaxDiff(Read(outs[1]), bAll) == 0f, "ForwardBatch leaked request 0's adapter into request 1");
        }
        finally { foreach (var t in outs) t.Dispose(); }
        using var r = ((IModel)model).Forward(Prompt, pos, -1, null, ad, (IMtpState?)null, false);
        Assert.True(MaxDiff(Read(r), oAll) < Tol);
    }

    public static IEnumerable<object[]> RefusedBatches() =>
        new[] { false, true }.SelectMany(m => new[] { "unhooked-site", "foreign-bound-state", "same-state-two-adapters" }.Select(c => new object[] { m, c }));

    /// <summary>
    /// #2164 review (HIGH): a batch is admitted whole BEFORE any request runs. In each case request 0 is valid (adapter A on a fresh state s0) and a later request cannot run:
    /// an adapter with an unhooked site (<c>norm</c>), a state already bound to another adapter, or s0 itself listed again under another adapter. The batch must throw
    /// with no request run: s0 stays unbound and its SSM / angle buffers stay all zero. Before the fix request 0 ran, advanced and bound s0, then request 1 threw (and its
    /// result tensor leaked), so a retry advanced s0 twice.
    /// </summary>
    [Theory]
    [MemberData(nameof(RefusedBatches))]
    public void ForwardBatch_RefusedRequest_RunsNoRequest_AndLeavesEveryStateUntouched(bool mimo, string refusal)
    {
        var s = S(mimo); string path = WriteFixture(s);
        var model = Model(s, path);
        using var a = Adapter(s, "A", AllSites());
        using var b = Adapter(s, "B", AllSites(), seed: 99);
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        using var s0 = new Mamba3State(Config(s));
        using var s1 = new Mamba3State(Config(s));
        ILoraAdapter? second = a;
        Mamba3State secondState = s1;
        LoraAdapter? bad = null;
        switch (refusal)
        {
            case "unhooked-site":
                bad = new LoraAdapter("bad", Rank, Alpha, ["x"]);
                bad.AddLayerWeights(0, "norm", new LoraLayerWeights(LoraAdapter.AllocAligned((long)s.Hidden * Rank), LoraAdapter.AllocAligned((long)Rank * s.Hidden), s.Hidden, s.Hidden));
                second = bad;
                break;
            case "foreign-bound-state":
                using (model.ForwardWithAdapter([Prompt[0]], [0], -1, s1, b)) { }   // s1 now belongs to B
                break;
            case "same-state-two-adapters":
                second = b; secondState = s0;
                break;
        }
        try
        {
            var reqs = new[]
            {
                new SequenceForwardRequest { TokenIds = Prompt, Positions = pos, KvCache = null!, Adapter = a, MambaState = s0 },
                new SequenceForwardRequest { TokenIds = Prompt, Positions = pos, KvCache = null!, Adapter = second, MambaState = secondState },
            };
            var ex = Record.Exception(() => ((IModel)model).ForwardBatch(reqs, -1));
            _output.WriteLine($"mimo={mimo} {refusal}: {ex?.GetType().Name}: {ex?.Message}");
            Assert.True(ex is LoraNotSupportedException or InvalidOperationException, $"expected a refusal, got {ex?.GetType().Name ?? "none"}");
            Assert.False(s0.AdapterBinding.IsBound, "request 0 ran: its state was bound before the batch was refused");
            for (int l = 0; l < Layers; l++)
            {
                Assert.True(s0.SsmState(l).IndexOfAnyExcept(0f) < 0, $"request 0 advanced its SSM state (layer {l})");
                Assert.True(s0.CumAngle(l).IndexOfAnyExcept(0f) < 0, $"request 0 advanced its angle state (layer {l})");
            }
        }
        finally { bad?.Dispose(); }
    }

    /// <summary>
    /// #2164 review (MEDIUM): a zero-scale adapter runs the base forward on every host (validated first, nothing staged), so it is bit-identical to no adapter and the state
    /// it advances belongs to the base model: the base may continue it, a non-zero adapter may not, and the admission still refuses an unhooked site.
    /// </summary>
    [Theory]
    [MemberData(nameof(Shapes))]
    public void ZeroScale_RunsTheBaseForward_AndBindsTheStateToTheBase(bool mimo)
    {
        var s = S(mimo); string path = WriteFixture(s);
        var model = Model(s, path);
        using var zero = Adapter(s, "zero", AllSites(), alpha: 0f);
        using var a = Adapter(s, "A", AllSites());
        using var st = new Mamba3State(Config(s));
        using (model.ForwardWithAdapter(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, st, zero)) { }
        Assert.Equal((true, (ILoraAdapter?)null, 0f), st.AdapterBinding.Owner);
        using (model.ForwardWithAdapter([1], [Prompt.Length], -1, st, null)) { }   // the base continues it
        Assert.Throws<InvalidOperationException>(() => model.ForwardWithAdapter([1], [Prompt.Length + 1], -1, st, a));
        var badZero = new LoraAdapter("bad0", Rank, 0f, ["x"]);
        badZero.AddLayerWeights(0, "norm", new LoraLayerWeights(LoraAdapter.AllocAligned((long)s.Hidden * Rank), LoraAdapter.AllocAligned((long)Rank * s.Hidden), s.Hidden, s.Hidden));
        using (badZero) Assert.Throws<LoraNotSupportedException>(() => model.ForwardWithAdapter(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, badZero));
    }

    // ───────────────────────── per-site rank and scale (#2172, #2207) ─────────────────────────

    // layer 0 in_proj: rank 2; layer 0 out_proj: rank 3 with its own scale 1.5; layer 1: the adapter maximum, rank 5.
    private static (int Rank, float? Scale) MixedSite((int Layer, string Proj) x)
        => x.Layer == 0 ? (x.Proj == "in_proj" ? (2, (float?)null) : (3, 1.5f)) : (Rank, null);

    [Theory]
    [MemberData(nameof(Shapes))]
    public void PerSiteRankAndScale_MatchTheMergedOracle(bool mimo)
    {
        var s = S(mimo); string path = WriteFixture(s);
        var model = Model(s, path);
        using var ad = Mamba3LoraFixture.AdapterPerSite(s, "mixed", MixedSite);
        float[] baseLogits = Run(model, null);
        float[] a = Run(model, ad), o = Run(Model(s, path, ad), null);
        float effect = MaxDiff(a, baseLogits), err = MaxDiff(a, o);
        _output.WriteLine($"mimo={mimo} per-site: effect {effect:G4}, runtime-vs-merged {err:G3}");
        Assert.True(effect > MinEffect, $"degenerate fixture: effect {effect}");
        Assert.True(err < Tol, $"per-site rank / scale not honoured: runtime LoRA differs from the merged oracle by {err}");
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void SiteAtScaleZero_KeepsTheBaseProjection_AndEverySiteZeroIsBitIdentical(bool mimo)
    {
        var s = S(mimo); string path = WriteFixture(s);
        var model = Model(s, path);
        float[] baseLogits = Run(model, null);
        // adapter-wide alpha / rank is non-zero; every site's own scale is zero except layer 1 out_proj: only a per-site read sees the zeros
        using var oneLive = Mamba3LoraFixture.AdapterPerSite(s, "one-live", x => (3, x is (1, "out_proj") ? null : 0f), alpha: 3f);
        float[] a = Run(model, oneLive), o = Run(Model(s, path, oneLive), null);
        Assert.True(MaxDiff(a, baseLogits) > MinEffect, "the live site must move the logits");
        Assert.True(MaxDiff(a, o) < Tol, "the live site must match the merged oracle");
        using var allZero = Mamba3LoraFixture.AdapterPerSite(s, "all-zero", _ => (3, 0f), alpha: 3f);
        float[] z = Run(model, allZero);
        for (int i = 0; i < z.Length; i++) Assert.Equal(baseLogits[i], z[i]);
        using var live = Adapter(s, "blend0", AllSites());
        float[] w = Run(model, new ScaledLoraAdapter(live, 0f));
        for (int i = 0; i < w.Length; i++) Assert.Equal(baseLogits[i], w[i]);
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void ZeroScaleSite_WithPoisonedFactors_IsNeverRun(bool mimo)
    {
        var s = S(mimo); var model = Model(s, WriteFixture(s));
        float[] baseLogits = Run(model, null);
        // nonzero adapter-wide scale, every site's own scale 0, factors NaN: any application of a zero-scale site shows as NaN logits
        using var poisoned = Mamba3LoraFixture.AdapterPerSite(s, "poison", _ => (3, 0f), alpha: 3f, poisonZeroScale: true);
        float[] z = Run(model, poisoned);
        for (int i = 0; i < z.Length; i++) Assert.Equal(baseLogits[i], z[i]);
        // one live site among poisoned zero sites: finite, and equal to the live site alone
        using var one = Mamba3LoraFixture.AdapterPerSite(s, "one", x => (3, x is (1, "out_proj") ? null : 0f), alpha: 3f, poisonZeroScale: true);
        float[] o = Run(model, one);
        Assert.All(o, v => Assert.True(float.IsFinite(v)));
        Assert.True(MaxDiff(o, baseLogits) > MinEffect);
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void Bf16TmpEmulation_ReadsEachSitesOwnRankAndScale(bool mimo)
    {
        var s = S(mimo); string path = WriteFixture(s);
        var model = Model(s, path);
        using var ad = Mamba3LoraFixture.AdapterPerSite(s, "mixed", MixedSite);
        float[] exact = Run(model, ad);
        float effect = MaxDiff(exact, Run(model, null));
        model.LoraEmulateBf16Tmp = true;
        float[] emu = Run(model, ad);
        model.LoraEmulateBf16Tmp = false;
        _output.WriteLine($"mimo={mimo}: BF16-tmp emulation vs exact {MaxDiff(emu, exact):G3} (effect {effect:G3})");
        Assert.True(MaxDiff(emu, exact) < 0.1f * effect, "the BF16-tmp prediction must track the exact delta at every site's own rank and scale");
    }

    [Fact]
    public void Peft_RankPatternAndAlphaPattern_GiveEachMamba3SiteItsOwnRankAndScale()
    {
        var s = Mamba3LoraFixture.Siso;
        string dir = TempPath("");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"),
            "{\"r\":2,\"lora_alpha\":4,\"peft_type\":\"LORA\",\"target_modules\":[\"in_proj\",\"out_proj\"],\"rank_pattern\":{\"layers.1.mixer.in_proj\":4},\"alpha_pattern\":{\"layers.0.mixer.out_proj\":6}}");
        string p = "base_model.model.backbone.layers.";
        var header = new Dictionary<string, object>();
        var blobs = new List<byte[]>();
        long at = 0;
        foreach (var (name, o, i, r) in new[] { (p + "0.mixer.in_proj", s.InProj, s.Hidden, 2), (p + "0.mixer.out_proj", s.Hidden, s.DInner, 2), (p + "1.mixer.in_proj", s.InProj, s.Hidden, 4), (p + "1.mixer.out_proj", s.Hidden, s.DInner, 2) })
            foreach (var (which, shape) in new[] { ("A", new[] { r, i }), ("B", new[] { o, r }) })
            {
                byte[] bytes = new byte[shape[0] * shape[1] * 4];
                for (int k = 0; k < shape[0] * shape[1]; k++) BitConverter.TryWriteBytes(bytes.AsSpan(k * 4), 0.01f * (k % 7 + 1));
                header[$"{name}.lora_{which}.weight"] = new { dtype = "F32", shape, data_offsets = new[] { at, at + bytes.Length } };
                blobs.Add(bytes); at += bytes.Length;
            }
        byte[] json = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(header));
        using (var fs = File.Create(Path.Combine(dir, "adapter_model.safetensors"))) { fs.Write(BitConverter.GetBytes((long)json.Length)); fs.Write(json); foreach (var b in blobs) fs.Write(b); }
        using var ad0 = PeftAdapterLoader.LoadFromDirectory("m3", dir, Config(s));
        ILoraAdapter ad = ad0;
        Assert.Equal(4, ad.Rank);
        var l0in = ad.GetLayerWeights(0, "in_proj")!.Value; var l0out = ad.GetLayerWeights(0, "out_proj")!.Value; var l1in = ad.GetLayerWeights(1, "in_proj")!.Value;
        Assert.Equal((2, 2f), (ad.RankFor(in l0in), ad.ScaleFor(in l0in)));      // alpha 4 / rank 2
        Assert.Equal((2, 3f), (ad.RankFor(in l0out), ad.ScaleFor(in l0out)));     // alpha_pattern 6 / rank 2
        Assert.Equal((4, 1f), (ad.RankFor(in l1in), ad.ScaleFor(in l1in)));       // rank_pattern 4, alpha 4 / 4
    }

    // ───────────────────────────── loaders ─────────────────────────────

    private string TempPath(string suffix)
    {
        string p = Path.Combine(Path.GetTempPath(), $"dotllm-m3lora-{Environment.ProcessId}-{Guid.NewGuid():N}{suffix}");
        _owned.Add(new TempCleanup(p));
        return p;
    }

    private sealed class TempCleanup(string path) : IDisposable
    {
        public void Dispose() { try { if (Directory.Exists(path)) Directory.Delete(path, true); else File.Delete(path); } catch (IOException) { } }
    }

    [Fact]
    public void Peft_HfMixerNames_MapToRuntimeSites_AndAdmit()
    {
        // Module names are the real ones of ib-ssm/mamba3-370M-10BT (backbone.layers.N.mixer.{in_proj,out_proj}.weight, from its safetensors header).
        var s = Mamba3LoraFixture.Siso; var model = Model(s, WriteFixture(s));
        string p = "base_model.model.backbone.layers.";
        (string Name, int Out, int In)[] mods = [(p + "0.mixer.in_proj", s.InProj, s.Hidden), (p + "0.mixer.out_proj", s.Hidden, s.DInner), (p + "1.mixer.in_proj", s.InProj, s.Hidden), (p + "1.mixer.out_proj", s.Hidden, s.DInner)];
        string dir = TempPath("");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), $"{{\"r\":{Rank},\"lora_alpha\":{Rank + 2},\"peft_type\":\"LORA\",\"target_modules\":[\"in_proj\",\"out_proj\"]}}");
        var header = new Dictionary<string, object>();
        var blobs = new List<byte[]>();
        long at = 0;
        foreach (var (name, o, i) in mods)
            foreach (var (which, shape) in new[] { ("A", new[] { Rank, i }), ("B", new[] { o, Rank }) })
            {
                string key = $"{name}.lora_{which}.weight";
                byte[] bytes = new byte[shape[0] * shape[1] * 4];
                var rng = new Random((int)Seed(5, key, 0));
                for (int k = 0; k < shape[0] * shape[1]; k++) BitConverter.TryWriteBytes(bytes.AsSpan(k * 4), ((float)rng.NextDouble() - 0.5f) * 0.2f);
                header[key] = new { dtype = "F32", shape, data_offsets = new[] { at, at + bytes.Length } };
                blobs.Add(bytes); at += bytes.Length;
            }
        byte[] json = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(header));
        using (var fs = File.Create(Path.Combine(dir, "adapter_model.safetensors")))
        {
            fs.Write(BitConverter.GetBytes((long)json.Length)); fs.Write(json);
            foreach (var b in blobs) fs.Write(b);
        }
        using var ad = PeftAdapterLoader.LoadFromDirectory("m3", dir, Config(s));
        var sites = ad.EnumerateWeights()!.Select(e => (e.Layer, e.Proj)).OrderBy(x => x.Layer).ThenBy(x => x.Proj, StringComparer.Ordinal).ToArray();
        Assert.Equal([(0, "in_proj"), (0, "out_proj"), (1, "in_proj"), (1, "out_proj")], sites);
        model.RequireAdapterAcceptable(ad);
        Assert.True(MaxDiff(Run(model, ad), Run(model, null)) > 1e-6f);
    }

    /// <summary>
    /// GGUF adapters (#2164): llama.cpp's mamba naming <c>blk.N.ssm_in</c> / <c>blk.N.ssm_out</c> maps to <c>in_proj</c> / <c>out_proj</c> on a Mamba-3 base, and the loaded adapter
    /// equals the same factors built directly (so the GGUF orientation is right); without a Mamba-3 base config <c>ssm_in</c> is still refused (never guessed).
    /// </summary>
    [Fact]
    public void Gguf_SsmInSsmOut_MapToInProjOutProj_OnAMamba3Base_AndSsmInIsRefusedWithoutOne()
    {
        var s = Mamba3LoraFixture.Siso;
        using var reference = Mamba3LoraFixture.Adapter(s, "ref", [(1, "in_proj"), (0, "out_proj")], narrowToF16: true);
        var w = new GgufWriter();
        w.AddString("general.architecture", "mamba3"); w.AddString("general.type", "adapter"); w.AddString("adapter.type", "lora"); w.AddFloat32("adapter.lora.alpha", reference.Alpha);
        byte[] F32(nint p, long n) { var b = new byte[n * 4]; new ReadOnlySpan<byte>((void*)p, b.Length).CopyTo(b); return b; }
        foreach (var (layer, proj, gg) in new[] { (1, "in_proj", "ssm_in"), (0, "out_proj", "ssm_out") })
        {
            var lw = reference.GetLayerWeights(layer, proj)!.Value;
            string n = $"blk.{layer}.{gg}.weight";
            // llama.cpp lora_a is [rank, in] row-major (ne0 = in), lora_b is [out, rank] (ne0 = rank): the PEFT B / A layouts.
            w.AddTensor(n + ".lora_a", [lw.InputDim, Rank], (uint)QuantizationType.F32, F32(lw.BHandle, (long)Rank * lw.InputDim));
            w.AddTensor(n + ".lora_b", [Rank, lw.OutputDim], (uint)QuantizationType.F32, F32(lw.AHandle, (long)lw.OutputDim * Rank));
        }
        string path = TempPath(".gguf");
        File.WriteAllBytes(path, w.Build());

        using var loaded = GgufLoraAdapterLoader.Load("g", path, Config(s));
        foreach (var (layer, proj) in new[] { (1, "in_proj"), (0, "out_proj") })
        {
            var got = loaded.GetLayerWeights(layer, proj);
            Assert.True(got is not null, $"layer {layer} {proj} not loaded");
            var want = reference.GetLayerWeights(layer, proj)!.Value;
            Assert.Equal((want.InputDim, want.OutputDim), (got!.Value.InputDim, got.Value.OutputDim));
        }

        // Same logits as the directly built adapter: the factors and their orientation survived the GGUF round trip.
        using var sf = SafetensorsFile.Open(WriteFixture(s));
        using var model = Mamba3TransformerModel.FromLoadedWeights(Config(s), Mamba3LoraFixture.LoadWeights(s, sf), sf);
        float diff = MaxDiff(Run(model, loaded), Run(model, reference)), effect = MaxDiff(Run(model, reference), Run(model, null));
        _output.WriteLine($"GGUF ssm_in/ssm_out adapter vs direct: {diff:G3} (effect {effect:G4})");
        Assert.True(effect > 1e-4f && diff < 1e-6f + 1e-5f * effect, $"GGUF-loaded adapter differs from the direct one by {diff}");

        Assert.Throws<NotSupportedException>(() => GgufLoraAdapterLoader.Load("g", path, baseConfig: null));
    }
}
