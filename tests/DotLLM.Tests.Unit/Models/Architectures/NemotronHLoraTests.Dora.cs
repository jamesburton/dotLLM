using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// DoRA on the CPU Nemotron-H / Nemotron-H MoE host (#2375, part of #2143). Oracle: the adapter MERGED into the F32 weights of an identical synthetic model as
/// <c>W' = g (.) (K*W0 + s*B*A) / K</c> with <c>K</c> the per-tensor output scale the model multiplies the base product by (<c>ssm_in.scale</c> / <c>ssm_out.scale</c>, 1 elsewhere) and
/// <c>g = m / ||K*W0 + s*B*A||</c> per output row, formed in DOUBLE here and rounded to F16 exactly like the host stores it (peft's own norm, no kernel or host code involved). Magnitudes are
/// drawn at 0.4..2.5 x the true row norm so g is far from 1 and a dropped or misplaced g moves the logits.
/// </summary>
public sealed unsafe partial class NemotronHLoraTests
{
    private static (nint Ptr, long RowOffset, float Mult) DoraBase(Fx fx, int l, string proj, int expertDim)
    {
        if (NemotronHLora.TryParseExpertSite(proj, out int e, out string kind))
            return (fx.Mats[(l, kind == "up_proj" ? "experts_up" : "experts_down")].Ptr, (long)e * (kind == "up_proj" ? MoeInter : expertDim), 1f);
        return (fx.Mats[(l, proj)].Ptr, 0, proj == "in_proj" ? InScale : proj == "out_proj" ? OutScale : 1f);
    }

    /// <summary>A DoRA adapter: the plain-LoRA factors of <see cref="Adapter"/> plus a magnitude per output row at <paramref name="lo"/>..<paramref name="hi"/> x the true norm of the effective weight.</summary>
    private static LoraAdapter DoraAdapter(Fx fx, string name, IEnumerable<(int Layer, string Proj)> sites, float alpha = Alpha, int seed = 11, float amp = 0.3f, float lo = 0.4f, float hi = 2.5f, int magSeed = 3, bool varied = false)
    {
        var ad = new LoraAdapter(name, Rank, alpha, ["x"]);
        foreach (var (l, proj) in sites)
        {
            var (i, o) = Dims(l, proj);
            // varied: every site its own rank (2..5) and scale (0.5..2.0), as peft rank_pattern / alpha_pattern give them; the adapter-level rank (5) is the maximum
            uint h = Fx.Seed(seed, proj, l);
            int rank = varied ? 2 + (int)(h % 4) : Rank;
            float s = varied ? 0.5f + (h >> 3) % 7 * 0.25f : alpha / Rank;
            var rng = new Random((int)Fx.Seed(seed, proj, l));
            nint b = LoraAdapter.AllocAligned((long)rank * i), a = LoraAdapter.AllocAligned((long)o * rank);
            for (long k = 0; k < (long)rank * i; k++) ((float*)b)[k] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            for (long k = 0; k < (long)o * rank; k++) ((float*)a)[k] = ((float)rng.NextDouble() * 2f - 1f) * amp;
            var (wp, rowOff, mult) = DoraBase(fx, l, proj, HasLatent(l) ? Latent : Hidden);
            nint m = LoraAdapter.AllocAligned(o);
            var mrng = new Random((int)Fx.Seed(magSeed, proj, l));
            for (int r = 0; r < o; r++)
            {
                double ss = 0;
                for (int c = 0; c < i; c++)
                {
                    double d = 0;
                    for (int k = 0; k < rank; k++) d += (double)((float*)a)[r * rank + k] * ((float*)b)[k * i + c];
                    double w = mult * (double)((float*)wp)[(rowOff + r) * i + c] + s * d;
                    ss += w * w;
                }
                ((float*)m)[r] = (float)(Math.Sqrt(ss) * (lo + (hi - lo) * mrng.NextDouble()));
            }
            ad.AddLayerWeights(l, proj, varied ? new LoraLayerWeights(a, b, i, o, MagnitudeHandle: m, SiteRank: rank, SiteScale: s) : new LoraLayerWeights(a, b, i, o, MagnitudeHandle: m));
        }
        return ad;
    }

    /// <summary>Merges the DoRA adapter into the oracle fixture: <c>W' = g (.) (K W0 + s B A) / K</c>, g rounded to F16 as the host stores it.</summary>
    private static void MergeDora(Fx fx, ILoraAdapter ad)
    {
        foreach (var (l, proj, _, w) in ad.EnumerateWeights()!)
        {
            float s = ad.ScaleFor(in w);
            int rk = ad.RankFor(in w);
            float* A = (float*)w.AHandle, B = (float*)w.BHandle, M = (float*)w.MagnitudeHandle;
            var (wp, rowOff, mult) = DoraBase(fx, l, proj, HasLatent(l) ? Latent : Hidden);
            float* W = (float*)wp;
            for (int o = 0; o < w.OutputDim; o++)
            {
                var eff = new double[w.InputDim];
                double ss = 0;
                for (int i = 0; i < w.InputDim; i++)
                {
                    double d = 0;
                    for (int r = 0; r < rk; r++) d += (double)A[o * rk + r] * B[r * w.InputDim + i];
                    eff[i] = mult * (double)W[(rowOff + o) * w.InputDim + i] + s * d;
                    ss += eff[i] * eff[i];
                }
                double g = ss == 0 ? 1.0 : (double)(Half)(float)(M[o] / Math.Sqrt(ss));   // a zero effective row: g = 1 (DoraGRule), the merged row stays zero
                for (int i = 0; i < w.InputDim; i++) W[(rowOff + o) * w.InputDim + i] = (float)(g * eff[i] / mult);
            }
        }
    }

    private static float[] RunTokenByToken(NemotronHTransformerModel m, ILoraAdapter? ad, bool grouped)
    {
        bool saved = NemotronHTransformerModel.GroupedMoePrefill;
        NemotronHTransformerModel.GroupedMoePrefill = grouped;
        try
        {
            m.ResetSequenceState();
            var all = new List<float>();
            for (int t = 0; t < Prompt.Length; t++)
            {
                using var r = ((IModel)m).Forward(new[] { Prompt[t] }, new[] { t }, -1, null, ad);
                all.AddRange(new ReadOnlySpan<float>((void*)r.DataPointer, r.Shape[0] * r.Shape[1]).ToArray());
            }
            return all.ToArray();
        }
        finally { NemotronHTransformerModel.GroupedMoePrefill = saved; }
    }

    private const float DoraTol = 2e-3f;   // g is stored F16 (rel. 5e-4 per scale), so looser than the F32 plain-LoRA 1e-4; every mutant below moves the logits by >> 10x this

    [Theory]
    [MemberData(nameof(Groups))]
    public void Dora_SiteGroup_MatchesTheMergedOracle_PrefillAndTokenByToken_GroupedAndPerTokenMoe(string group)
    {
        var fx = new Fx();
        var model = Model(fx);
        using var ad = DoraAdapter(fx, "dg", Group(group));
        var ofx = new Fx();
        MergeDora(ofx, ad);
        var oracle = Model(ofx);
        using var plain = Adapter("plain", Group(group));
        foreach (bool grouped in new[] { true, false })
        {
            float[] b = Run(model, null, grouped), a = Run(model, ad, grouped), o = Run(oracle, null, grouped), p = Run(model, plain, grouped);
            float effect = MaxDiff(a, b), err = MaxDiff(a, o), asPlain = MaxDiff(a, p);
            _output.WriteLine($"{group} grouped={grouped}: effect {effect:G4}, dora-vs-merged {err:G3}, dora-vs-plain-lora {asPlain:G4}");
            Assert.True(effect > MinEffect, $"{group}: the adapter must move the logits (effect {effect})");
            Assert.True(asPlain > 10 * DoraTol, $"{group}: DoRA must differ from plain LoRA (else the magnitude is not exercised): {asPlain}");
            Assert.True(err < DoraTol, $"{group} (grouped={grouped}): DoRA differs from the merged oracle by {err}");
            float[] ta = RunTokenByToken(model, ad, grouped), to = RunTokenByToken(oracle, null, grouped);
            float terr = MaxDiff(ta, to);
            _output.WriteLine($"{group} grouped={grouped} token-by-token: dora-vs-merged {terr:G3}");
            Assert.True(terr < DoraTol, $"{group} (grouped={grouped}, n=1 path): DoRA differs from the merged oracle by {terr}");
        }
    }

    [Fact]
    public void Dora_AllSites_RankAndScaleVariedPerSite_MatchTheMergedOracle()
    {
        var fx = new Fx();
        var model = Model(fx);
        using var ad = DoraAdapter(fx, "all", AllSites(), amp: 0.2f, varied: true);
        var ofx = new Fx();
        MergeDora(ofx, ad);
        var oracle = Model(ofx);
        float err = MaxDiff(Run(model, ad), Run(oracle, null)), effect = MaxDiff(Run(model, ad), Run(model, null));
        _output.WriteLine($"dora all sites: effect {effect:G4}, dora-vs-merged {err:G3}");
        Assert.True(effect > MinEffect);
        Assert.True(err < DoraTol);
        // a different alpha is a different effective scale: the norm pass is redone (new g), not served from the first
        using var ad2 = DoraAdapter(fx, "all2", AllSites(), alpha: 2f * Alpha, amp: 0.2f);
        var ofx2 = new Fx();
        MergeDora(ofx2, ad2);
        Assert.True(MaxDiff(Run(model, ad2), Run(Model(ofx2), null)) < DoraTol);
    }

    [Fact]
    public void Dora_ScaleZero_StillAppliesG_LikePeft_AndTheAdapterSwitchAndRemovalAreExact()
    {
        var fx = new Fx();
        var model = Model(fx);
        float[] baseLogits = Run(model, null);
        using var a = DoraAdapter(fx, "a", AllSites(), amp: 0.2f, magSeed: 3);
        using var b = DoraAdapter(fx, "b", AllSites(), amp: 0.25f, magSeed: 9, seed: 12);
        var oa = new Fx(); MergeDora(oa, a); var oracleA = Model(oa);
        var ob = new Fx(); MergeDora(ob, b); var oracleB = Model(ob);
        float[] expA = Run(oracleA, null), expB = Run(oracleB, null);
        Assert.True(MaxDiff(expA, expB) > MinEffect, "fixture: the two adapters must differ");
        // A -> B -> A -> none -> B: each run uses the adapter it was given, nothing stale from the previous one, and removal restores the base bit for bit
        Assert.True(MaxDiff(Run(model, a), expA) < DoraTol);
        Assert.True(MaxDiff(Run(model, b), expB) < DoraTol);
        Assert.True(MaxDiff(Run(model, a), expA) < DoraTol);
        float[] none = Run(model, null);
        for (int i = 0; i < none.Length; i++) Assert.Equal(baseLogits[i], none[i]);
        Assert.True(MaxDiff(Run(model, b), expB) < DoraTol);
        // scale 0: peft still rescales every row by m / ||W0||, so a DoRA adapter at scale 0 is NOT the base model
        using var zero = DoraAdapter(fx, "z", AllSites(), alpha: 0f, amp: 0.2f);
        Assert.True(MaxDiff(Run(model, zero), baseLogits) > MinEffect, "a scale-0 DoRA adapter must still apply g");
        var oz = new Fx(); MergeDora(oz, zero);
        Assert.True(MaxDiff(Run(model, zero), Run(Model(oz), null)) < DoraTol);
    }

    public static IEnumerable<object[]> DoraMutants() =>
    [
        ["DoraDeltaOnly"], ["IgnoreMagnitude"], ["DeltaOnlyNorm"], ["WrongAxis"], ["StaleAcrossAdapters"],
    ];

    /// <summary>
    /// Each deliberately wrong implementation (scale on the delta only, magnitude ignored, norm without the delta, norm over the wrong axis, a stale g served across an adapter switch) must leave the
    /// merged-DoRA oracle far behind, so the oracle tests above cannot pass by accident. WrongAxis computes the column norm where one exists (the fixture has no square adapted site).
    /// </summary>
    [Theory]
    [MemberData(nameof(DoraMutants))]
    public void Dora_Mutant_MovesTheLogits_SoTheOracleTestsCanFail(string mutantName)
    {
        var fx = new Fx();
        var model = Model(fx);
        using var ad = DoraAdapter(fx, "m", AllSites(), amp: 0.2f);
        float[] good;
        if (mutantName == "StaleAcrossAdapters")
        {
            using var first = DoraAdapter(fx, "first", AllSites(), amp: 0.2f, magSeed: 9, seed: 12);
            Run(model, first);                         // builds and caches the FIRST g set
            good = Run(model, ad);
            model.DoraStore.Mutant = DoraScaleCache.DoraMutant.StaleAcrossAdapters;
            float[] stale = Run(model, ad);
            model.DoraStore.Mutant = DoraScaleCache.DoraMutant.None;
            Assert.True(MaxDiff(good, stale) > 10 * DoraTol, $"stale-g mutant survived (moved {MaxDiff(good, stale)})");
            return;
        }
        if (mutantName == "DoraDeltaOnly")
        {
            good = Run(model, ad);
            model.LoraMutant = NemotronHLoraMutant.DoraDeltaOnly;
            float[] bad = Run(model, ad);
            model.LoraMutant = NemotronHLoraMutant.None;
            Assert.True(MaxDiff(good, bad) > 10 * DoraTol, $"delta-only mutant survived (moved {MaxDiff(good, bad)})");
            return;
        }
        // store-level mutants change g at admission, so they need a fresh model (g is built once per adapter)
        good = Run(model, ad);
        var model2 = Model(new Fx());
        model2.DoraStore.Mutant = Enum.Parse<DoraScaleCache.DoraMutant>(mutantName);
        float[] mut = Run(model2, ad);
        Assert.True(MaxDiff(good, mut) > 10 * DoraTol, $"{mutantName} mutant survived (moved {MaxDiff(good, mut)})");
    }

    /// <summary>The wrong-axis mutant (column norms) on a square site: the correct row norm and the column norm differ, so g differs and the logits move.</summary>
    [Fact]
    public void Dora_WrongAxisNorm_DiffersOnASquareSite()
    {
        // the fixture has no square adapted site; use the kernel-level seam on a square F32 weight
        const int n = 12, rank = 3;
        var rng = new Random(5);
        var w = new float[n * n]; var a = new float[n * rank]; var b = new float[rank * n];
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2 - 1) * (1f + (i % n) * 0.3f);   // column-shaped amplitudes: row and column norms differ
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() - 0.5);
        for (int i = 0; i < b.Length; i++) b[i] = (float)(rng.NextDouble() - 0.5);
        var rowN = new float[n];
        fixed (float* wp = w, ap = a, bp = b, np = rowN)
            DotLLM.Cpu.Kernels.DoraScale.ComputeRowNorms((byte*)wp, DotLLM.Core.Configuration.QuantizationType.F32, n, n, ap, LoraWeightDType.F32, bp, LoraWeightDType.F32, rank, 0.7f, np, null);
        for (int o = 0; o < n; o++)
        {
            double rs = 0, cs = 0;
            for (int i = 0; i < n; i++)
            {
                double dr = 0, dc = 0;
                for (int r = 0; r < rank; r++) { dr += a[o * rank + r] * (double)b[r * n + i]; dc += a[i * rank + r] * (double)b[r * n + o]; }
                double vr = w[o * n + i] + 0.7 * dr, vc = w[i * n + o] + 0.7 * dc;
                rs += vr * vr; cs += vc * vc;
            }
            Assert.Equal(Math.Sqrt(rs), rowN[o], 3);          // the kernel is the ROW norm
        }
        // the column norm (the wrong axis) is a different vector: a norm pass over the wrong axis could not agree with the oracle above
        double diff = 0;
        for (int o = 0; o < n; o++)
        {
            double cs = 0;
            for (int i = 0; i < n; i++)
            {
                double dc = 0; for (int r = 0; r < rank; r++) dc += a[i * rank + r] * (double)b[r * n + o];
                double vc = w[i * n + o] + 0.7 * dc; cs += vc * vc;
            }
            diff = Math.Max(diff, Math.Abs(Math.Sqrt(cs) - rowN[o]));
        }
        Assert.True(diff > 0.5, $"fixture: row and column norms must differ (max {diff})");
    }

    [Fact]
    public void Dora_Admission_RefusesANonDecodableBase_ByName_AndNeverRunsPlainLora()
    {
        // q_proj stored as I2_S (a per-tensor scale outside the row: no exact row decode). Only the type matters at admission, the bytes are never read.
        var fx = new Fx(qProjType: DotLLM.Core.Configuration.QuantizationType.I2_S);
        var model = Model(fx);
        using var bad = DoraAdapter(fx, "bad", Group("q_proj"));
        var ex = Assert.Throws<LoraNotSupportedException>(() => model.RequireAdapterAcceptable(bad));
        _output.WriteLine(ex.Message);
        Assert.Contains("'q_proj'", ex.Message); Assert.Contains("I2_S", ex.Message); Assert.Contains("layer 1", ex.Message);
        // nothing was built, so the site cannot silently run as plain LoRA: Get throws for the magnitude site
        Assert.Null(model.DoraStore.Snapshot(bad, 1, "q_proj", QOut));
        Assert.Throws<InvalidOperationException>(() => model.DoraStore.Get(bad, 1, "q_proj"));
        // a decodable site of the same model still admits, and a DoRA adapter that was never admitted throws instead of running as plain LoRA
        using var ok = DoraAdapter(fx, "ok", Group("up_proj"));
        model.RequireAdapterAcceptable(ok);
        Assert.NotEqual(0, model.DoraStore.Get(ok, Group("up_proj").First().Item1, "up_proj"));
        Assert.Throws<InvalidOperationException>(() => model.DoraStore.Get(bad, 1, "q_proj"));
    }
}
