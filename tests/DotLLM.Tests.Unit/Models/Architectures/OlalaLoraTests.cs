using System.Text;
using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;
using F = DotLLM.Tests.Unit.Models.Architectures.OlalaLoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Runtime LoRA on the CPU Olala model (#2166, epic #2143). Oracle: the adapter MERGED into the F32 weights of an identical model (<c>W' = W + (alpha / rank) A B</c>, written into a second GGUF by
/// <see cref="OlalaLoraFixture"/>; an expert's stacked tensor gets the delta on its own rows). Fixture: four blocks <c>MVMV</c> (two Mamba-3 MIMO, two differential-TPA layers), latent MoE with a shared
/// expert, every dimension distinct and non-square, window 4 shorter than the prompt, rank 5, alpha 7 (scale 1.4). The model reads a real GGUF through the production loader.
/// </summary>
public sealed unsafe class OlalaLoraTests : IDisposable
{
    private const int Rank = F.Rank;
    private readonly ITestOutputHelper _output;
    private readonly List<IDisposable> _owned = [];
    public OlalaLoraTests(ITestOutputHelper output) => _output = output;
    public void Dispose() { for (int i = _owned.Count - 1; i >= 0; i--) _owned[i].Dispose(); }

    private sealed class TempCleanup(string path) : IDisposable
    {
        public void Dispose() { try { if (Directory.Exists(path)) Directory.Delete(path, true); else File.Delete(path); } catch (IOException) { } }
    }

    private string TempPath(string suffix)
    {
        string p = Path.Combine(Path.GetTempPath(), $"dotllm-olalalora-{Environment.ProcessId}-{Guid.NewGuid():N}{suffix}");
        _owned.Add(new TempCleanup(p));
        return p;
    }

    private OlalaTransformerModel Model(ILoraAdapter? merge = null)
    {
        string path = TempPath(".gguf");
        F.WriteGguf(path, merge);
        var gguf = GgufFile.Open(path);
        _owned.Add(gguf);
        var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
        var m = Assert.IsType<OlalaTransformerModel>(ModelLoader.CreateCpuModelFromGguf(gguf, config));
        _owned.Add(m);
        return m;
    }

    private static int[] Pos(int n, int from = 0) => Enumerable.Range(from, n).ToArray();

    private static float[] Read(ITensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, (int)(t.Shape[0] * t.Shape[1])).ToArray();

    private static float[] Run(OlalaTransformerModel m, ILoraAdapter? ad)
    {
        m.ResetSequenceState();
        using var r = ((IModel)m).Forward(F.Prompt, Pos(F.Prompt.Length), -1, null, ad);
        return Read(r);
    }

    private static float MaxDiff(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0;
        for (int i = 0; i < a.Length; i++) { Assert.True(float.IsFinite(a[i]) && float.IsFinite(b[i]), $"non-finite logit at {i}: {a[i]} / {b[i]}"); m = Math.Max(m, Math.Abs(a[i] - b[i])); }
        return m;
    }

    private const float Tol = 1e-5f, MinEffect = 1e-3f;   // measured runtime-vs-merged error: 0 to 3.4e-7 (F32 rounding)

    public static IEnumerable<object[]> Groups() => F.Groups.Select(g => new object[] { g });

    [Fact]
    public void TheFixture_IsAWellFormedOlalaModel()
    {
        var m = Model();
        float[] a = Run(m, null);
        Assert.Contains(a, v => MathF.Abs(v) > 1e-3f);
        // The base model is deterministic and re-runnable (the state resets at position 0).
        Assert.Equal(a, Run(m, null));
    }

    [Theory]
    [MemberData(nameof(Groups))]
    public void SiteGroup_MatchesTheMergedOracle(string group)
    {
        var model = Model();
        using var ad = F.Adapter("g", F.Group(group));
        var oracle = Model(ad);
        float[] b = Run(model, null), a = Run(model, ad), o = Run(oracle, null);
        float effect = MaxDiff(a, b), err = MaxDiff(a, o);
        _output.WriteLine($"{group}: effect {effect:G4}, runtime-vs-merged {err:G3}");
        Assert.True(effect > MinEffect, $"{group}: the adapter must move the logits (effect {effect})");
        Assert.True(err < Tol, $"{group}: runtime LoRA differs from the merged oracle by {err}");
    }

    [Fact]
    public void AllSites_MatchTheMergedOracle_AlsoOverPrefillThenDecode()
    {
        var model = Model();
        using var ad = F.Adapter("all", F.AllSites(), amp: 0.2f);
        var oracle = Model(ad);
        float effect = MaxDiff(Run(model, ad), Run(model, null)), err = MaxDiff(Run(model, ad), Run(oracle, null));
        _output.WriteLine($"all sites: effect {effect:G4}, runtime-vs-merged {err:G3}");
        Assert.True(effect > MinEffect);
        Assert.True(err < Tol);

        // Prefill 4 then decode 3 on explicit states: every decode row of the adapter run matches the oracle.
        using var stA = model.CreateState(); using var stO = oracle.CreateState();
        float worst = 0;
        using (var a = model.ForwardWithStateAndAdapter(F.Prompt[..4], Pos(4), -1, stA, ad)) using (var o = oracle.ForwardWithStateAndAdapter(F.Prompt[..4], Pos(4), -1, stO, null))
            worst = Math.Max(worst, MaxDiff(Read(a), Read(o)));
        for (int t = 4; t < F.Prompt.Length; t++)
        {
            using var a = model.ForwardWithStateAndAdapter([F.Prompt[t]], [t], -1, stA, ad);
            using var o = oracle.ForwardWithStateAndAdapter([F.Prompt[t]], [t], -1, stO, null);
            worst = Math.Max(worst, MaxDiff(Read(a), Read(o)));
        }
        _output.WriteLine($"prefill + decode, runtime-vs-merged {worst:G3}");
        Assert.True(worst < Tol);
    }

    [Fact]
    public void RecurrentState_IsBoundToTheAdapterThatAdvancedIt()
    {
        var model = Model();
        using var ad = F.Adapter("bound", F.AllSites(), amp: 0.2f);
        using var other = F.Adapter("other", F.AllSites(), seed: 99);
        using var st = model.CreateState();
        using (model.ForwardWithStateAndAdapter(F.Prompt[..4], Pos(4), -1, st, ad)) { }
        Assert.Contains("base model", Assert.Throws<InvalidOperationException>(() => model.ForwardWithStateAndAdapter([F.Prompt[4]], [4], -1, st, null)).Message);
        Assert.Contains("bound", Assert.Throws<InvalidOperationException>(() => model.ForwardWithStateAndAdapter([F.Prompt[4]], [4], -1, st, other)).Message);
        Assert.Equal(4, st.Length);   // refused before any compute: the state did not advance
        using (model.ForwardWithStateAndAdapter([F.Prompt[4]], [4], -1, st, new ScaledLoraAdapter(ad, 1f))) { }
        Assert.Throws<InvalidOperationException>(() => model.ForwardWithStateAndAdapter([F.Prompt[5]], [5], -1, st, new ScaledLoraAdapter(ad, 0.5f)));
        st.Reset();
        using (model.ForwardWithStateAndAdapter(F.Prompt[..2], Pos(2), -1, st, null)) { }
        Assert.Throws<InvalidOperationException>(() => model.ForwardWithStateAndAdapter([F.Prompt[2]], [2], -1, st, ad));

        // The model-owned state: a position-0 forward starts a new sequence under any adapter; continuing one under another is refused.
        model.ResetSequenceState();
        using (((IModel)model).Forward(F.Prompt[..3], Pos(3), -1, null, ad)) { }
        Assert.Throws<InvalidOperationException>(() => ((IModel)model).Forward([F.Prompt[3]], [3], -1, null));
        using (((IModel)model).Forward(F.Prompt[..3], Pos(3), -1, null)) { }
    }

    [Fact]
    public void NullAdapter_AndZeroScale_AreBitIdentical_AndTheBaseIsUntouched()
    {
        var model = Model();
        float[] b = Run(model, null);
        using var zero = F.Adapter("z", F.AllSites(), alpha: 0f);
        float[] z = Run(model, zero);
        for (int i = 0; i < b.Length; i++) Assert.Equal(b[i], z[i]);
        using var live = F.Adapter("l", F.AllSites());
        Assert.True(MaxDiff(Run(model, live), b) > MinEffect);
        float[] again = Run(model, null);
        for (int i = 0; i < b.Length; i++) Assert.Equal(b[i], again[i]);
    }

    /// <summary>
    /// #2207: every site runs at ITS OWN rank and scale (a PEFT <c>rank_pattern</c> / <c>alpha_pattern</c> adapter), against the merged oracle built from the same per-site factors. The effect is
    /// asserted well above the threshold, and the per-site configuration is shown to be observable: the same factors read at the adapter-wide scale (what a host that ignored
    /// <c>ScaleFor</c> would compute) land far from the per-site result.
    /// </summary>
    [Fact]
    public void PerSiteRankAndScale_MatchTheMergedOracle_AndTheScaleIsObservable()
    {
        var model = Model();
        using var ad = F.Adapter("mixed", F.AllSites(), amp: 0.2f, rank: 8, perSite: F.MixedRankAndScale());
        var oracle = Model(ad);
        float[] b = Run(model, null), a = Run(model, ad), o = Run(oracle, null);
        float effect = MaxDiff(a, b), err = MaxDiff(a, o);
        // The adapter-wide misreading of the SCALE: the very same factors (same per-site ranks, so the same random draws) with every site at the default alpha / rank.
        var mixed = F.MixedRankAndScale();
        using var wide = F.Adapter("wide", F.AllSites(), amp: 0.2f, rank: 8, perSite: (l, p) => (mixed(l, p).Rank, float.NaN));
        float misread = MaxDiff(Run(model, wide), a);
        _output.WriteLine($"per-site rank/scale: effect {effect:G4}, runtime-vs-merged {err:G3}, adapter-wide-scale misreading differs by {misread:G4}");
        Assert.True(effect > 100 * MinEffect, $"the per-site adapter must move the logits well above the threshold (effect {effect})");
        Assert.True(err < Tol, $"runtime LoRA differs from the per-site merged oracle by {err}");
        Assert.True(misread > 100 * Tol, $"the per-site configuration is not observable (adapter-wide scale reading differs by only {misread})");
    }

    /// <summary>
    /// #2207: a site (or expert group) at scale 0 behaves exactly as if it were not in the adapter. The router, shared up and routed up sites have fused / split base paths on the GPU hosts; here the
    /// CPU host pins the contract: an adapter carrying those sites at scale 0 is bit-identical to the same adapter without them, and a live site beside them still moves the logits.
    /// </summary>
    [Fact]
    public void SitesAtScaleZero_AreBitIdenticalToTheSitesOmitted()
    {
        var model = Model();
        static bool Zeroed(int l, string p) => p is "ffn_gate_inp" or "ffn_up_shexp" || p.StartsWith("ffn_up_exps.", StringComparison.Ordinal);
        using var withZero = F.Adapter("z", F.AllSites(), amp: 0.2f, rank: 8, perSite: F.MixedRankAndScale(Zeroed));
        using var omitted = F.Adapter("o", F.AllSites().Where(s => !Zeroed(s.Item1, s.Item2)), amp: 0.2f, rank: 8, perSite: F.MixedRankAndScale());
        float[] z = Run(model, withZero), o = Run(model, omitted), b = Run(model, null);
        for (int i = 0; i < z.Length; i++) Assert.Equal(o[i], z[i]);
        Assert.True(MaxDiff(z, b) > 100 * MinEffect, "the live sites must still move the logits");
    }

    /// <summary>
    /// A site at scale 0 must not even touch its factors: with every factor of the zeroed sites poisoned with NaN, the logits are still bit-identical to the same adapter without those sites
    /// (before the zero-scale skip in <c>LoraProjection.Apply</c> the two GEMMs ran and <c>0 * NaN</c> leaked into the output). The control: the same poison on a LIVE site makes the logits non-finite,
    /// so the poison does reach the output when the site is applied and the test can fail.
    /// </summary>
    [Fact]
    public void SitesAtScaleZero_NeverReadTheirFactors_NaNPoisonDoesNotLeak()
    {
        var model = Model();
        static bool Zeroed(int l, string p) => p is "ffn_gate_inp" or "ffn_up_shexp" || p.StartsWith("ffn_up_exps.", StringComparison.Ordinal);
        using var withZero = F.Adapter("z", F.AllSites(), amp: 0.2f, rank: 8, perSite: F.MixedRankAndScale(Zeroed));
        using var omitted = F.Adapter("o", F.AllSites().Where(s => !Zeroed(s.Item1, s.Item2)), amp: 0.2f, rank: 8, perSite: F.MixedRankAndScale());
        int poisoned = PoisonSites(withZero, Zeroed);
        Assert.True(poisoned > 0);
        float[] z = Run(model, withZero), o = Run(model, omitted);
        for (int i = 0; i < z.Length; i++) Assert.Equal(o[i], z[i]);

        // Control: poison one LIVE site's factors; the output must go non-finite, proving the poison is observable.
        using var live = F.Adapter("l", F.AllSites(), amp: 0.2f, rank: 8, perSite: F.MixedRankAndScale(Zeroed));
        PoisonSites(live, (l, p) => !Zeroed(l, p) && p == "ffn_down_shexp");
        // The poison is meant to reach the residual: the model's Debug-only unit-norm assert would (rightly) trip on it, which is not what this control tests.
        OlalaTransformerModel.UnitNormAssertOff = true;
        float[] bad;
        try { bad = Run(model, live); }
        finally { OlalaTransformerModel.UnitNormAssertOff = false; }
        Assert.Contains(bad, v => !float.IsFinite(v));
    }

    /// <summary>A first forward that fails after it bound the state (an out-of-range token is only seen in the body) must not wedge the state: position 0 under another adapter starts afresh.</summary>
    [Fact]
    public void FailedFirstForward_DoesNotWedgeTheStateToItsAdapter()
    {
        var model = Model();
        using var a = F.Adapter("a", F.AllSites(), amp: 0.2f, seed: 1);
        using var b = F.Adapter("b", F.AllSites(), amp: 0.2f, seed: 2);
        model.ResetSequenceState();
        int[] bad = [.. F.Prompt]; bad[^1] = int.MaxValue;
        Assert.ThrowsAny<ArgumentOutOfRangeException>(() => ((IModel)model).Forward(bad, Pos(bad.Length), -1, null, a).Dispose());
        float[] viaB = Run(model, b);   // Run resets explicitly; call the forward directly instead to exercise the position-0 path
        model.ResetSequenceState();
        Assert.ThrowsAny<ArgumentOutOfRangeException>(() => ((IModel)model).Forward(bad, Pos(bad.Length), -1, null, a).Dispose());
        using var r = ((IModel)model).Forward(F.Prompt, Pos(F.Prompt.Length), -1, null, b);
        Assert.Equal(viaB, Read(r));
    }

    private static int PoisonSites(LoraAdapter ad, Func<int, string, bool> pick)
    {
        int n = 0;
        foreach (var (layer, proj, _, w) in ad.EnumerateWeights()!)
        {
            if (!pick(layer, proj)) continue;
            int r = ((ILoraAdapter)ad).RankFor(in w);
            float* b = (float*)w.BHandle, a = (float*)w.AHandle;
            for (long k = 0; k < (long)r * w.InputDim; k++) b[k] = float.NaN;
            for (long k = 0; k < (long)w.OutputDim * r; k++) a[k] = float.NaN;
            n++;
        }
        return n;
    }

    public static IEnumerable<object[]> Mutants()
    {
        foreach (string g in new[] { "attn_output", "ssm_in", "ssm_in_dyn", "attn_q", "attn_wa_k", "attn_wa_v", "attn_wb_k", "attn_wb_v", "attn_shift_k", "attn_shift_v", "attn_lambda", "attn_gate",
                                     "ffn_gate_inp", "ffn_latent_down", "ffn_latent_up", "ffn_up_shexp", "ffn_down_shexp", "ffn_up_exps.*", "ffn_down_exps.*" })
            yield return ["SkipSite", g];
        yield return ["WrongLayer", null!];
        yield return ["ExpertDeltaUnweighted", null!];
        yield return ["UpDeltaAfterActivation", null!];
    }

    [Theory]
    [MemberData(nameof(Mutants))]
    public void Mutant_ChangesTheLogits_SoTheOracleTestsCanFail(string mutantName, string? site)
    {
        var model = Model();
        using var ad = F.Adapter("m", F.AllSites(), amp: 0.2f);
        float[] good = Run(model, ad);
        model.LoraMutant = Enum.Parse<OlalaLoraMutant>(mutantName); model.LoraMutantSite = site;
        float[] bad = Run(model, ad);
        model.LoraMutant = OlalaLoraMutant.None; model.LoraMutantSite = null;
        float moved = MaxDiff(good, bad);
        _output.WriteLine($"{mutantName} {site}: mutant moves the logits by {moved:G4}");
        Assert.True(moved > 10 * Tol, $"{mutantName} {site} survived (moved {moved})");
    }

    [Fact]
    public void Admission_AcceptsEverySite_AndRefusesWhatCannotBeAppliedWhole()
    {
        var model = Model();
        Assert.True(((IModel)model).SupportsRuntimeLora);
        using var ok = F.Adapter("ok", F.AllSites());
        model.RequireAdapterAcceptable(ok);

        LoraAdapter One(int layer, string proj, int i, int o)
        {
            var ad = new LoraAdapter("one", Rank, F.Alpha, ["x"]);
            ad.AddLayerWeights(layer, proj, new LoraLayerWeights(LoraAdapter.AllocAligned((long)o * Rank), LoraAdapter.AllocAligned((long)Rank * i), i, o));
            return ad;
        }
        foreach (string bad in new[] { "geo_mixer_scale", "norm", "lm_head", "ssm_d", "exp_probs_b", "q_proj", "down_proj" })
        {
            using var a = One(0, bad, F.Hidden, F.Hidden);
            Assert.Contains(bad, Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(a)).Message);
        }
        using var wrongKind = One(1, "ssm_in", F.Hidden, F.InProj);                 // layer 1 is a V layer
        Assert.Contains("ssm_in", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(wrongKind)).Message);
        using var wrongKind2 = One(0, "attn_q", F.Hidden, 36);                          // layer 0 is an M layer
        Assert.Contains("attn_q", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(wrongKind2)).Message);
        using var badExpert = One(0, $"ffn_up_exps.{F.Experts}", F.Latent, F.ExpertFf);
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(badExpert));
        using var shape = One(1, "attn_q", F.Hidden, 35);
        Assert.Contains("shape", Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(shape)).Message);
        using var layerOut = One(F.Layers, "attn_output", F.Inner, F.Hidden);
        Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(layerOut));
        // A refused adapter reaches no compute and moves no state.
        using var st = model.CreateState();
        Assert.Throws<LoraNotSupportedException>(() => model.ForwardWithStateAndAdapter(F.Prompt, Pos(F.Prompt.Length), -1, st, shape));
        Assert.Equal(0, st.Length);
    }

    [Fact]
    public void ForwardBatch_And_TheMtpOverloads_CarryTheAdapter()
    {
        var model = Model();
        using var ad = F.Adapter("fb", F.AllSites(), amp: 0.2f);
        var oracle = Model(ad);
        float[] oAll = Run(oracle, null);
        model.ResetSequenceState();
        var req = new SequenceForwardRequest { TokenIds = F.Prompt, Positions = Pos(F.Prompt.Length), KvCache = null!, Adapter = ad };
        var outs = ((IModel)model).ForwardBatch([req], -1);
        try { Assert.True(MaxDiff(Read(outs[0]), oAll) < Tol, "ForwardBatch dropped or mis-applied the adapter"); }
        finally { foreach (var t in outs) t.Dispose(); }
        model.ResetSequenceState();
        using var r = ((IModel)model).Forward(F.Prompt, Pos(F.Prompt.Length), -1, null, ad, (IMtpState?)null, false);
        Assert.True(MaxDiff(Read(r), oAll) < Tol);
    }

    // ───────────────────────────── loaders ─────────────────────────────

    [Fact]
    public void Peft_HfModuleNames_MapToRuntimeSites_AndAdmit()
    {
        // Module names are the real ones of OVHaiLLM/Olala-v1.0-mini-7A1B (model.layers.N.mixer.{in_proj,in_proj_dyn,c_q,W_A_k,...}, mixer_proj, gate_proj, mlp.{moe_gate,down_proj,up_proj,shared_experts.fc_1,fc_2}).
        var model = Model();
        var config = GgufModelConfigExtractor.Extract(GgufFile.Open(WriteFixtureGguf()).Metadata);
        string p = "base_model.model.model.layers.";
        (string Name, int Out, int In)[] mods =
        [
            (p + "0.mixer.in_proj", F.InProj, F.Hidden), (p + "0.mixer.in_proj_dyn", F.InProjDyn, F.Hidden), (p + "0.mixer_proj", F.Hidden, F.Inner),
            (p + "1.mixer.c_q", 36, F.Hidden), (p + "1.mixer.W_A_k", 4, F.Hidden), (p + "1.mixer.W_A_v", 4, F.Hidden), (p + "1.mixer.W_B_k", 12, F.Hidden), (p + "1.mixer.W_B_v", 12, F.Hidden),
            (p + "1.mixer.shift_proj_k", 2, F.Hidden), (p + "1.mixer.shift_proj_v", 2, F.Hidden), (p + "1.mixer.lambda_proj", 2, F.Hidden), (p + "1.gate_proj", 24, F.Hidden), (p + "1.mixer_proj", F.Hidden, 24),
            (p + "1.mlp.moe_gate", F.Experts, F.Hidden), (p + "1.mlp.down_proj", F.Latent, F.Hidden), (p + "1.mlp.up_proj", F.Hidden, F.Latent),
            (p + "1.mlp.shared_experts.fc_1", F.SharedFf, F.Hidden), (p + "1.mlp.shared_experts.fc_2", F.Hidden, F.SharedFf),
        ];
        string dir = TempPath("");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), $"{{\"r\":{Rank},\"lora_alpha\":{Rank + 2},\"peft_type\":\"LORA\",\"target_modules\":[\"x\"]}}");
        var header = new Dictionary<string, object>();
        var blobs = new List<byte[]>();
        long at = 0;
        foreach (var (name, o, i) in mods)
            foreach (var (which, shape) in new[] { ("A", new[] { Rank, i }), ("B", new[] { o, Rank }) })
            {
                string key = $"{name}.lora_{which}.weight";
                byte[] bytes = new byte[shape[0] * shape[1] * 4];
                var rng = new Random((int)F.Seed(5, key));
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
        using var ad = PeftAdapterLoader.LoadFromDirectory("olala", dir, config);
        var sites = ad.EnumerateWeights()!.Select(e => (e.Layer, e.Proj)).OrderBy(x => x.Layer).ThenBy(x => x.Proj, StringComparer.Ordinal).ToArray();
        (int, string)[] expected =
        [
            (0, "ssm_in"), (0, "ssm_in_dyn"), (0, "attn_output"),
            (1, "attn_wa_k"), (1, "attn_wa_v"), (1, "attn_wb_k"), (1, "attn_wb_v"), (1, "attn_q"), (1, "attn_gate"), (1, "attn_lambda"), (1, "attn_output"), (1, "ffn_gate_inp"), (1, "ffn_latent_down"), (1, "ffn_latent_up"),
            (1, "ffn_down_shexp"), (1, "ffn_up_shexp"), (1, "attn_shift_k"), (1, "attn_shift_v"),
        ];
        Assert.Equal(expected.OrderBy(x => x.Item1).ThenBy(x => x.Item2, StringComparer.Ordinal).ToArray(), sites);
        model.RequireAdapterAcceptable(ad);                 // every mapped name is a site of the model with the right shape
        Assert.True(ad.IsCompatible(config));
        Assert.True(MaxDiff(Run(model, ad), Run(model, null)) > 1e-6f);
    }

    private string WriteFixtureGguf() { string p = TempPath(".gguf"); F.WriteGguf(p); return p; }

    [Fact]
    public void Peft_FusedExpertParameters_AreRejectedByName_NotDropped()
    {
        // The routed experts are fused 3-D parameters (mlp.experts.experts / output_experts): module-targeted PEFT cannot name them, so such tensors are unrecognised and the load fails naming them.
        string dir = TempPath("");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"), $"{{\"r\":{Rank},\"lora_alpha\":{Rank},\"peft_type\":\"LORA\",\"target_modules\":[\"x\"]}}");
        var header = new Dictionary<string, object>();
        long at = 0;
        var bytes = new byte[Rank * F.Latent * 4];
        foreach (string key in new[] { "base_model.model.model.layers.1.mlp.experts.experts.lora_A.weight", "base_model.model.model.layers.1.mlp.experts.experts.lora_B.weight" })
        {
            header[key] = new { dtype = "F32", shape = new[] { Rank, F.Latent }, data_offsets = new[] { at, at + bytes.Length } };
            at += bytes.Length;
        }
        byte[] json = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(header));
        using (var fs = File.Create(Path.Combine(dir, "adapter_model.safetensors")))
        {
            fs.Write(BitConverter.GetBytes((long)json.Length)); fs.Write(json); fs.Write(bytes); fs.Write(bytes);
        }
        var config = GgufModelConfigExtractor.Extract(GgufFile.Open(WriteFixtureGguf()).Metadata);
        var ex = Assert.ThrowsAny<Exception>(() => PeftAdapterLoader.LoadFromDirectory("fused", dir, config));
        Assert.Contains("experts.experts", ex.Message);
    }

    [Theory]
    [InlineData("ssm_in", "ssm_in", F.Hidden, F.InProj, 0)]
    [InlineData("ssm_in_dyn", "ssm_in_dyn", F.Hidden, F.InProjDyn, 0)]
    [InlineData("attn_output", "attn_output", F.Inner, F.Hidden, 0)]
    [InlineData("attn_q", "attn_q", F.Hidden, 36, 1)]
    [InlineData("attn_wb_v", "attn_wb_v", F.Hidden, 12, 1)]
    [InlineData("attn_gate", "attn_gate", F.Hidden, 24, 1)]
    [InlineData("ffn_gate_inp", "ffn_gate_inp", F.Hidden, F.Experts, 1)]
    [InlineData("ffn_latent_down", "ffn_latent_down", F.Hidden, F.Latent, 1)]
    [InlineData("ffn_up_shexp", "ffn_up_shexp", F.Hidden, F.SharedFf, 1)]
    public void Gguf_ForkNames_MapToRuntimeSites_WithTheOlalaConfig(string ggufSite, string expected, int inDim, int outDim, int layer)
    {
        var config = GgufModelConfigExtractor.Extract(GgufFile.Open(WriteFixtureGguf()).Metadata);
        var w = new GgufWriter();
        w.AddString("general.architecture", "olala"); w.AddString("general.type", "adapter"); w.AddString("adapter.type", "lora"); w.AddFloat32("adapter.lora.alpha", Rank + 2);
        string n = $"blk.{layer}.{ggufSite}.weight";
        byte[] Bytes(int count) { var b = new byte[count * 4]; for (int i = 0; i < count; i++) BitConverter.TryWriteBytes(b.AsSpan(i * 4), 0.01f * (i % 7)); return b; }
        w.AddTensor(n + ".lora_a", [inDim, Rank], (uint)QuantizationType.F32, Bytes(inDim * Rank));
        w.AddTensor(n + ".lora_b", [Rank, outDim], (uint)QuantizationType.F32, Bytes(Rank * outDim));
        string path = TempPath(".gguf");
        File.WriteAllBytes(path, w.Build());
        using var ad = GgufLoraAdapterLoader.Load("g", path, config);
        var e = Assert.Single(ad.EnumerateWeights()!);
        Assert.Equal((layer, expected), (e.Layer, e.Proj));
        Assert.True(ad.IsCompatible(config));
    }

    [Fact]
    public void Gguf_ExpertTensors_AreRejectedByName_NotDropped()
    {
        var config = GgufModelConfigExtractor.Extract(GgufFile.Open(WriteFixtureGguf()).Metadata);
        var w = new GgufWriter();
        w.AddString("general.architecture", "olala"); w.AddString("general.type", "adapter"); w.AddString("adapter.type", "lora"); w.AddFloat32("adapter.lora.alpha", Rank);
        byte[] Bytes(int count) => new byte[count * 4];
        w.AddTensor("blk.0.ffn_up_exps.weight.lora_a", [F.Latent, Rank], (uint)QuantizationType.F32, Bytes(F.Latent * Rank));
        w.AddTensor("blk.0.ffn_up_exps.weight.lora_b", [Rank, F.ExpertFf], (uint)QuantizationType.F32, Bytes(Rank * F.ExpertFf));
        string path = TempPath(".gguf");
        File.WriteAllBytes(path, w.Build());
        Assert.Contains("ffn_up_exps", Assert.Throws<NotSupportedException>(() => GgufLoraAdapterLoader.Load("g", path, config)).Message);
    }
}
