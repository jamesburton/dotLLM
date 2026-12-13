using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Integration.Cuda;

/// <summary>
/// Runtime LoRA on the CUDA Olala forward (#1984, epic #2143): every linear site of <see cref="OlalaLoraSites"/> on a tiny random Olala model built in memory
/// (<see cref="SyntheticOlalaGguf"/>: no Python, no HF checkpoint, written once per process under the temp directory; same dims as the HF-oracle tiny model).
/// <para>The oracle is the merged-weights CPU forward: the same synthetic adapter is folded into an F32 copy of the GGUF (<c>W + (alpha / rank) A B</c>,
/// <see cref="OlalaLoraTestSupport.WriteMerged"/>) and run on the CPU Olala model, so the CPU needs no LoRA path of its own for this suite. Two arms: the F32-activation CONTROL
/// arm with an F32 stage-1 tmp (float-level agreement, the arm that sees every site and every mutant) and the shipped BF16 arm with the default BF16 tmp.</para>
/// <para><b>All tolerances are PROVISIONAL</b> (set from the base-model measurements in docs/OLALA.md, not from a run with an adapter): the first runner report replaces them.
/// Build-verified only on the dev host (no NVIDIA GPU).</para>
/// </summary>
[Trait("Category", "GPU")]
[Collection(GpuCollection.Name)]
public sealed class CudaOlalaLoraTests
{
    private readonly ITestOutputHelper _out;
    public CudaOlalaLoraTests(ITestOutputHelper output) => _out = output;

    // PROVISIONAL gates. Control arm (F32 activations, F32 tmp) vs the merged CPU forward: the base model agrees to KL 3.5e-14 / |dlogit| 9e-7; a LoRA adds one
    // extra float-level rounding per site, so 1e-9 / 1e-4 leaves three orders of headroom. The BF16 arm inherits the base gate (5e-5) plus the BF16 tmp and the
    // second rounding of every adapted site output; that first guess (2e-4) was never measured and is replaced below.
    //
    // THE CORRECTNESS GATE for sites, shapes, scales and mutants is the F32-activation CONTROL arm (ControlKlGate / ControlAbsGate: float level, sees every site and every
    // mutant). The BF16 arm below is a PRECISION-SANITY check only: it asks whether the shipped BF16-activation path stays near the BF16 storage noise floor.
    //
    // Provenance (measured 2026-12-12, RTX 3060 and ZLUDA gfx1151 identical to 3 digits; the pre-merge head 9d3ecbe9f gives the same 1.63E-3, so no dev change moved it).
    // Tiny fixture, rank 8, alpha 16, prefill + 6 teacher-forced decode rows, worst KL / worst |dlogit|:
    //   BF16 base (no adapter) vs CPU base ........................ 3.97E-5 / 2.26E-2   <- the BF16 FLOOR (the base gate is 5E-5)
    //   mag 0.03: adapter effect (CPU merged vs CPU base) ......... 1.39E-4 / 5.0E-2
    //   mag 0.03: BF16+LoRA default tmp vs CPU merged ............. 5.38E-5 / 2.44E-2   (F32 tmp: 7.54E-5 / 3.22E-2)
    //   mag 0.12: adapter effect .................................. 6.79E-2 / 1.03
    //   mag 0.12: BF16+LoRA default tmp vs CPU merged ............. 1.63E-3 / 1.69E-1   (F32 tmp: 1.59E-3 / 1.67E-1: the BF16 tmp is NOT the cause)
    //   F32-act control + LoRA, F32 tmp, mag 0.12 / 0.03 .......... 4.3E-14 / 9.4E-7 and 3.3E-13 / 2.1E-6 (the LoRA math is right)
    // The mag 0.12 error is BF16 ACTIVATION storage noise amplified by a strong adapter (41x the floor at an effect of |dlogit| 1.0), not a LoRA defect.
    // So the gate sits at the realistic operating point (mag 0.03, where the error is 1.4x the floor): 3x the floor = 1.2E-4 KL, 7E-2 |dlogit|. The mag 0.12 arm is a
    // printed measurement with a loose sanity bound (finite, and under 10x its measured 1.63E-3) so a gross break still fails.
    private const double ControlKlGate = 1e-9, ControlAbsGate = 1e-4;
    private const double Bf16FloorKl = 3.97e-5, Bf16FloorAbs = 2.26e-2;
    private const double Bf16KlGate = 3 * Bf16FloorKl, Bf16AbsGate = 3 * Bf16FloorAbs;     // mag 0.03 operating point
    private const double Bf16StrongKlSanity = 1.63e-2, Bf16StrongAbsSanity = 1.0;           // mag 0.12: 10x the measured KL, ~6x the measured |dlogit|
    private const double Bf16TmpKlGate = 2e-4;
    // An adapter / site is "visible" when it moves the control-arm logits at least this far from the base model (else a skip-mutant of it could not be told apart).
    private const double VisibleKl = 1e-8;

    private static (GgufFile File, ModelConfig Config) OpenTiny()
    {
        var f = GgufFile.Open(OlalaLoraTestSupport.SyntheticPath());
        return (f, GgufModelConfigExtractor.Extract(f.Metadata));
    }

    private static void RequireTiny(out TinyCase c)
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available.");
        c = TinyCase.Instance;
    }

    private static CudaOlalaTransformerModel LoadBf16(GgufFile f, ModelConfig c)
        => Assert.IsType<CudaOlalaTransformerModel>(CudaModelLoader.CreateFromGguf(f, c).Model);

    private static float[] Run(IModel m, int[] ids, int startPos, ILoraAdapter? adapter, int vocab)
    {
        int[] pos = Enumerable.Range(startPos, ids.Length).ToArray();
        using var t = adapter is null ? m.Forward(ids, pos, -1, null, (ILoraAdapter?)null) : m.Forward(ids, pos, -1, null, adapter);
        return OlalaOracleData.Rows(t, ids.Length, vocab);
    }

    private static float[] RunCpu(OlalaTransformerModel m, int[] ids, int startPos, int vocab)
    {
        int[] pos = Enumerable.Range(startPos, ids.Length).ToArray();
        using var t = m.Forward(ids, pos, -1);
        return OlalaOracleData.Rows(t, ids.Length, vocab);
    }

    /// <summary>CPU logits of <paramref name="adapter"/> merged into the weights (prefill of <paramref name="ids"/>, then teacher-forced decode of <paramref name="decode"/>).</summary>
    private static float[] CpuMerged(GgufFile src, ModelConfig cfg, ILoraAdapter adapter, int[] ids, int[] decode, int vocab)
    {
        string path = OlalaLoraTestSupport.WriteMerged(src, cfg, adapter);
        try
        {
            using var mf = GgufFile.Open(path);
            using var cpu = Assert.IsType<OlalaTransformerModel>(ModelLoader.CreateCpuModelFromGguf(mf, cfg));
            var all = new List<float>(RunCpu(cpu, ids, 0, vocab));
            for (int j = 0; j < decode.Length; j++) all.AddRange(RunCpu(cpu, [decode[j]], ids.Length + j, vocab));
            return all.ToArray();
        }
        finally { try { File.Delete(path); } catch (IOException) { } }
    }

    private static float[] CudaWith(IModel m, ILoraAdapter? adapter, int[] ids, int[] decode, int vocab)
    {
        var all = new List<float>(Run(m, ids, 0, adapter, vocab));
        for (int j = 0; j < decode.Length; j++) all.AddRange(Run(m, [decode[j]], ids.Length + j, adapter, vocab));
        return all.ToArray();
    }

    private static int[] Decode(TinyCase c, int n) => c.GreedyIds.Take(Math.Min(n, c.GreedyIds.Length)).ToArray();

    private (double Kl, double Abs) Compare(string label, float[] reference, float[] test, int rows, int vocab)
    {
        var (kl, ab) = OlalaLoraTestSupport.Worst(reference, test, rows, vocab);
        _out.WriteLine($"{label}: worst KL {kl:E2}, worst |dlogit| {ab:E2}");
        return (kl, ab);
    }

    // ───────────────────────────── parity vs the merged-weights CPU oracle ─────────────────────────────

    [SkippableFact]
    public void AllSites_ControlArm_PrefillAndDecode_MatchCpuMerged()
    {
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 16, seed: 11, mag: 0.12f);
        using var ctl = CudaOlalaTransformerModel.LoadF32ActivationControl(f, cfg);
        ctl.LoraTmpModeOverride = 0;   // F32 stage-1 tmp: the float-level arm
        int[] dec = Decode(c, 6);
        float[] want = CpuMerged(f, cfg, ad, c.Ids, dec, c.Vocab);
        float[] got = CudaWith(ctl, ad, c.Ids, dec, c.Vocab);
        float[] baseRows = CudaWith(ctl, null, c.Ids, dec, c.Vocab);
        int rows = c.L + dec.Length;
        var (visKl, _) = Compare("adapter vs base (control)", baseRows, got, rows, c.Vocab);
        Assert.True(visKl > VisibleKl, $"the synthetic adapter must visibly move the logits (KL {visKl:E2}); a parity pass would prove nothing");
        var (kl, ab) = Compare("control+LoRA vs CPU merged", want, got, rows, c.Vocab);
        Assert.True(kl < ControlKlGate, $"control-arm KL {kl:E3}");
        Assert.True(ab < ControlAbsGate, $"control-arm |dlogit| {ab:E3}");
    }

    [SkippableFact]
    public void AllSites_Bf16Arm_DefaultBf16Tmp_PrefillAndDecode_MatchCpuMerged()
    {
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var cuda = LoadBf16(f, cfg);
        int[] dec = Decode(c, 6);
        int rows = c.L + dec.Length;
        // Operating point (mag 0.03): gated at 3x the measured BF16 floor.
        using (var ad = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 16, seed: 12, mag: 0.03f))
        {
            float[] want = CpuMerged(f, cfg, ad, c.Ids, dec, c.Vocab);
            var (kl, ab) = Compare("BF16+LoRA (mag 0.03) vs CPU merged", want, CudaWith(cuda, ad, c.Ids, dec, c.Vocab), rows, c.Vocab);
            Assert.True(kl < Bf16KlGate, $"BF16-arm KL {kl:E3} (gate {Bf16KlGate:E2} = 3x the BF16 floor)");
            Assert.True(ab < Bf16AbsGate, $"BF16-arm |dlogit| {ab:E3} (gate {Bf16AbsGate:E2})");
        }
        // Strong adapter (mag 0.12): printed measurement + gross-break sanity bound only.
        using (var ad = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 16, seed: 12, mag: 0.12f))
        {
            float[] want = CpuMerged(f, cfg, ad, c.Ids, dec, c.Vocab);
            float[] got = CudaWith(cuda, ad, c.Ids, dec, c.Vocab);
            Assert.All(got, v => Assert.True(float.IsFinite(v), "non-finite logit"));
            var (kl, ab) = Compare("BF16+LoRA (mag 0.12, measurement) vs CPU merged", want, got, rows, c.Vocab);
            Assert.True(kl < Bf16StrongKlSanity && ab < Bf16StrongAbsSanity, $"BF16 strong-adapter sanity: KL {kl:E3}, |dlogit| {ab:E3}");
        }
    }

    /// <summary>
    /// Can the BF16 operating-point gate fail? MEASURED on the RTX 3060 (2026-12-12), mag 0.03, gate 1.19E-4 KL / 6.8E-2 |dlogit|:
    /// adapter scale x2 = KL 4.49E-3 / 0.273 (KILLED, 38x over the gate); SkipSite ssm_in = 1.27E-4 / 4.1E-2 (killed by 7%, too marginal to assert);
    /// SkipSite attn_output = 5.08E-5 and SkipSite ffn_up_exps = 4.39E-5 (both SURVIVE: a single dropped site at this adapter strength is below the BF16 floor).
    /// So this gate catches gross scale/magnitude errors only and does NOT discriminate single-site defects: that is the F32-activation control arm's job
    /// (<see cref="Mutant_IsDetectedByTheControlArmGate"/>, all 19 mutants killed). Only the scale mutant is asserted here.
    /// </summary>
    [SkippableFact]
    public void Bf16OperatingPointGate_DetectsAScaleDoubling()
    {
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 16, seed: 12, mag: 0.03f);
        using var ad2 = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 32, seed: 12, mag: 0.03f);   // same factors, scale x2
        using var cuda = LoadBf16(f, cfg);
        int[] dec = Decode(c, 6);
        float[] want = CpuMerged(f, cfg, ad, c.Ids, dec, c.Vocab);
        var (kl, ab) = Compare("BF16 mutant ScaleX2", want, CudaWith(cuda, ad2, c.Ids, dec, c.Vocab), c.L + dec.Length, c.Vocab);
        Assert.True(kl > Bf16KlGate || ab > Bf16AbsGate, $"scale x2 SURVIVED the BF16 operating-point gate (KL {kl:E2}, |dlogit| {ab:E2})");
    }

    /// <summary>Each site alone (router, shared, routed experts, every dense projection): parity with the CPU merged forward AND proof that the site is observable.</summary>
    [SkippableTheory]
    [InlineData("ssm_in")]
    [InlineData("ssm_in_dyn")]
    [InlineData("attn_output")]
    [InlineData("attn_q")]
    [InlineData("attn_wa_k")]
    [InlineData("attn_wa_v")]
    [InlineData("attn_wb_k")]
    [InlineData("attn_wb_v")]
    [InlineData("attn_shift_k")]
    [InlineData("attn_shift_v")]
    [InlineData("attn_lambda")]
    [InlineData("attn_gate")]
    [InlineData("ffn_gate_inp")]
    [InlineData("ffn_latent_down")]
    [InlineData("ffn_latent_up")]
    [InlineData("ffn_up_shexp")]
    [InlineData("ffn_down_shexp")]
    [InlineData("ffn_up_exps.*")]
    [InlineData("ffn_down_exps.*")]
    public void SingleSite_ControlArm_MatchesCpuMerged_AndIsVisible(string site)
    {
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 4, alpha: 8, seed: 21, include: OlalaLoraTestSupport.OnlySite(site));
        Assert.NotEmpty(ad.EnumerateWeights()!);
        using var ctl = CudaOlalaTransformerModel.LoadF32ActivationControl(f, cfg);
        ctl.LoraTmpModeOverride = 0;
        int[] dec = Decode(c, 4);
        float[] want = CpuMerged(f, cfg, ad, c.Ids, dec, c.Vocab);
        float[] got = CudaWith(ctl, ad, c.Ids, dec, c.Vocab);
        float[] baseRows = CudaWith(ctl, null, c.Ids, dec, c.Vocab);
        int rows = c.L + dec.Length;
        var (visKl, _) = Compare($"{site}: adapter vs base", baseRows, got, rows, c.Vocab);
        Assert.True(visKl > VisibleKl, $"{site}: not observable on the tiny model (KL {visKl:E2})");
        var (kl, ab) = Compare($"{site}: control+LoRA vs CPU merged", want, got, rows, c.Vocab);
        Assert.True(kl < ControlKlGate, $"{site}: KL {kl:E3}");
        Assert.True(ab < ControlAbsGate, $"{site}: |dlogit| {ab:E3}");
    }

    /// <summary>Any rank: 1, a non-multiple of anything (33, 130) and above the 256 cap of the dense CUDA host (300).</summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(33)]
    [InlineData(130)]
    [InlineData(300)]
    public void AnyRank_ControlArm_MatchesCpuMerged(int rank)
    {
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var ad = OlalaLoraTestSupport.Build(cfg, rank, alpha: rank * 2f, seed: 31 + rank, mag: 0.4f / MathF.Sqrt(rank));
        using var ctl = CudaOlalaTransformerModel.LoadF32ActivationControl(f, cfg);
        ctl.LoraTmpModeOverride = 0;
        int[] dec = Decode(c, 3);
        float[] want = CpuMerged(f, cfg, ad, c.Ids, dec, c.Vocab);
        float[] got = CudaWith(ctl, ad, c.Ids, dec, c.Vocab);
        var (kl, ab) = Compare($"rank {rank}", want, got, c.L + dec.Length, c.Vocab);
        Assert.True(kl < ControlKlGate, $"rank {rank}: KL {kl:E3}");
        Assert.True(ab < ControlAbsGate, $"rank {rank}: |dlogit| {ab:E3}");
    }

    /// <summary>Only some experts adapted (every other one, up projection only in some layers): an unadapted expert must still get its ReLU^2 and contribute its plain output.</summary>
    [SkippableFact]
    public void PartialExperts_UpOnlyEveryOther_ControlArm_MatchesCpuMerged()
    {
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 5, alpha: 10, seed: 41, include: (l, s) => OlalaLoraTestSupport.OnlySite("ffn_up_exps.*")(l, s) && l % 2 == 0,
                                                  expertStride: 2, expertDown: false);
        using var ctl = CudaOlalaTransformerModel.LoadF32ActivationControl(f, cfg);
        ctl.LoraTmpModeOverride = 0;
        int[] dec = Decode(c, 3);
        float[] want = CpuMerged(f, cfg, ad, c.Ids, dec, c.Vocab);
        float[] got = CudaWith(ctl, ad, c.Ids, dec, c.Vocab);
        var (kl, ab) = Compare("partial experts", want, got, c.L + dec.Length, c.Vocab);
        Assert.True(kl < ControlKlGate && ab < ControlAbsGate, $"partial experts: KL {kl:E3}, |dlogit| {ab:E3}");
    }

    // ───────────────────────────── identity / state ─────────────────────────────

    [SkippableFact]
    public void ZeroScaleAdapter_AndNullAdapter_AreBitIdenticalToTheBaseForward()
    {
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var zero = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 0f, seed: 51);
        using var cuda = LoadBf16(f, cfg);
        int[] dec = Decode(c, 4);
        // the baseline is the plain adapter-less overloads, NOT the adapter overload with null (that would compare a path with itself)
        var plain = new List<float>();
        using (var t = cuda.Forward(c.Ids, Enumerable.Range(0, c.L).ToArray(), -1)) plain.AddRange(OlalaOracleData.Rows(t, c.L, c.Vocab));
        for (int j = 0; j < dec.Length; j++)
            using (var t = cuda.Forward([dec[j]], [c.L + j], -1, null, true)) plain.AddRange(OlalaOracleData.Rows(t, 1, c.Vocab));
        float[] baseRows = plain.ToArray();
        float[] viaNull = CudaWith(cuda, (ILoraAdapter?)null, c.Ids, dec, c.Vocab);
        float[] viaZero = CudaWith(cuda, zero, c.Ids, dec, c.Vocab);
        Assert.True(OlalaLoraTestSupport.BitIdentical(baseRows, viaNull), "a null adapter must not change a single bit");
        Assert.True(OlalaLoraTestSupport.BitIdentical(baseRows, viaZero), "alpha = 0 must not change a single bit (every launch is skipped; the fused base kernels run)");
        // control for the control: a non-zero adapter on the same instance does move the bits
        using var live = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 16, seed: 51);
        Assert.False(OlalaLoraTestSupport.BitIdentical(baseRows, CudaWith(cuda, live, c.Ids, dec, c.Vocab)));
    }

    [SkippableFact]
    public void AdapterSwitching_NeverLeaksStateOrFactors()
    {
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var a = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 16, seed: 61, name: "A");
        using var b = OlalaLoraTestSupport.Build(cfg, rank: 5, alpha: 7, seed: 62, name: "B");
        using var cuda = LoadBf16(f, cfg);
        int[] dec = Decode(c, 3);
        float[] none0 = CudaWith(cuda, null, c.Ids, dec, c.Vocab);
        float[] a1 = CudaWith(cuda, a, c.Ids, dec, c.Vocab);
        float[] b1 = CudaWith(cuda, b, c.Ids, dec, c.Vocab);
        float[] none1 = CudaWith(cuda, null, c.Ids, dec, c.Vocab);
        float[] a2 = CudaWith(cuda, a, c.Ids, dec, c.Vocab);
        Assert.True(OlalaLoraTestSupport.BitIdentical(none0, none1), "back to no adapter must reproduce the base forward");
        Assert.True(OlalaLoraTestSupport.BitIdentical(a1, a2), "re-staging adapter A after B must reproduce A");
        Assert.False(OlalaLoraTestSupport.BitIdentical(a1, b1));
        Assert.Same(a, cuda.LoraWeightsStateForTest.Source);
    }

    [SkippableTheory]
    [InlineData(1)]
    [InlineData(3)]
    public void ChunkedPrefill_UnderAnAdapter_IsBitIdenticalToOneShot(int chunk)
    {
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 16, seed: 71);
        using var cuda = LoadBf16(f, cfg);
        float[] whole = Run(cuda, c.Ids, 0, ad, c.Vocab);
        cuda.ChunkTokens = chunk;
        float[] pieces = Run(cuda, c.Ids, 0, ad, c.Vocab);
        Assert.True(OlalaLoraTestSupport.BitIdentical(whole, pieces), "an adapter must not make the result depend on the chunk size");
    }

    [SkippableFact]
    public void Admission_RefusesWholeAdapter_WithNamedSites_BeforeAnyCompute()
    {
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var cuda = LoadBf16(f, cfg);
        Assert.True(cuda.SupportsRuntimeLora);
        // a V-only site on an M layer (layer 0 of the tiny model is M), and a non-linear target name
        var wrong = new LoraAdapter("wrong", 2, 2, ["x"]);
        var (dIn, dOut) = OlalaLoraSites.SiteShape(cfg, 1, OlalaLoraSites.AttnQ)!.Value;
        unsafe
        {
            nint bH = LoraAdapter.AllocAligned(2L * dIn), aH = LoraAdapter.AllocAligned(2L * dOut);
            new Span<float>((void*)bH, 2 * dIn).Clear(); new Span<float>((void*)aH, 2 * dOut).Clear();
            wrong.AddLayerWeights(0, OlalaLoraSites.AttnQ, new LoraLayerWeights(aH, bH, dIn, dOut));
        }
        using var __ = wrong;
        var ex = Assert.Throws<LoraNotSupportedException>(() => cuda.RequireAdapterAcceptable(wrong));
        Assert.Contains("attn_q", ex.Message, StringComparison.Ordinal);
        Assert.Throws<LoraNotSupportedException>(() => Run(cuda, c.Ids, 0, wrong, c.Vocab));
    }

    // ───────────────────────────── mutants (the tests above must fail against each) ─────────────────────────────

    /// <summary>
    /// "Prove the test can fail": each deliberately wrong implementation (host-side seams of <see cref="CudaOlalaTransformerModel"/>) must break the control-arm gate that the clean run passes.
    /// A mutant that does NOT move the logits past the gate is a finding (the suite is blind to it), reported as a failure here.
    /// </summary>
    [SkippableTheory]
    [InlineData("SkipAll", null)]
    [InlineData("ApplyTwice", null)]
    [InlineData("DropScale", null)]
    [InlineData("RankOffByOne", null)]
    [InlineData("WrongLayer", null)]
    [InlineData("SharedUpReluBeforeDelta", null)]
    [InlineData("SkipSite", "ffn_gate_inp")]
    [InlineData("SkipSite", "ffn_up_shexp")]
    [InlineData("SkipSite", "ffn_down_shexp")]
    [InlineData("SkipSite", "ffn_up_exps.*")]
    [InlineData("SkipSite", "ffn_down_exps.*")]
    [InlineData("SkipSite", "ffn_latent_down")]
    [InlineData("SkipSite", "ffn_latent_up")]
    [InlineData("SkipSite", "ssm_in")]
    [InlineData("SkipSite", "ssm_in_dyn")]
    [InlineData("SkipSite", "attn_output")]
    [InlineData("SkipSite", "attn_q")]
    [InlineData("SkipSite", "attn_wa_k")]
    [InlineData("SkipSite", "attn_wb_v")]
    [InlineData("SkipSite", "attn_shift_k")]
    [InlineData("SkipSite", "attn_lambda")]
    [InlineData("SkipSite", "attn_gate")]
    public void Mutant_IsDetectedByTheControlArmGate(string mutantName, string? site)
    {
        var mutant = Enum.Parse<CudaOlalaLoraMutant>(mutantName);
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 16, seed: 81, mag: 0.12f);
        using var ctl = CudaOlalaTransformerModel.LoadF32ActivationControl(f, cfg);
        ctl.LoraTmpModeOverride = 0;
        ctl.LoraMutant = mutant; ctl.LoraMutantSite = site;
        int[] dec = Decode(c, 4);
        float[] want = CpuMerged(f, cfg, ad, c.Ids, dec, c.Vocab);
        float[] got = CudaWith(ctl, ad, c.Ids, dec, c.Vocab);
        var (kl, ab) = Compare($"mutant {mutant} {site}", want, got, c.L + dec.Length, c.Vocab);
        Assert.True(kl > ControlKlGate || ab > ControlAbsGate, $"mutant {mutant} {site} SURVIVED the control gate (KL {kl:E2}, |dlogit| {ab:E2}): the suite cannot see it");
    }

    /// <summary>
    /// The model-owned SSM and K/V state is bound to the adapter (or the base model) that advanced it, as on the CPU and Vulkan hosts: continuing at position &gt; 0 under a different adapter or none throws
    /// <see cref="InvalidOperationException"/> (RecurrentAdapterBinding) and leaves the state untouched (the owner continues bit-identically to a one-shot run); position 0 under another adapter is a fresh sequence. The control
    /// (<see cref="CudaOlalaLoraMutant.NoOwnershipGuard"/>) lets the same foreign continuation through, so the refusals come from the binding.
    /// </summary>
    [SkippableFact]
    public void OwnershipGuard_RefusesCrossAdapterContinuation()
    {
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var a = OlalaLoraTestSupport.Build(cfg, rank: 4, alpha: 8, seed: 31, mag: 0.12f);
        using var b = OlalaLoraTestSupport.Build(cfg, rank: 4, alpha: 8, seed: 32, mag: 0.12f);
        using var m = CudaOlalaTransformerModel.LoadF32ActivationControl(f, cfg);
        m.LoraTmpModeOverride = 0;
        int n = c.Ids.Length - 1;
        int[] head = c.Ids[..n], next = c.Ids[n..];
        float[] Prefill(ILoraAdapter? ad, int[] ids) { using var t = ((IModel)m).Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, null, ad); return OlalaOracleData.Rows(t, ids.Length, c.Vocab); }
        float[] Cont(ILoraAdapter? ad) { using var t = ((IModel)m).Forward(next, [n], -1, null, ad); return OlalaOracleData.Rows(t, 1, c.Vocab); }
        float[] oneShot = Prefill(a, c.Ids);
        float[] lastOneShot = oneShot[((c.Ids.Length - 1) * c.Vocab)..];

        Prefill(a, head);
        void Refused(Action act) { var ex = Assert.Throws<InvalidOperationException>(act); Assert.Contains("cannot be continued under", ex.Message); Assert.Contains("must never be reused by another adapter", ex.Message); }   // RecurrentAdapterBinding throws a plain InvalidOperationException
        Refused(() => Cont(null));
        Refused(() => Cont(b));
        float[] cont = Cont(a);   // the refusals changed nothing: the owner continues and matches the one-shot run
        for (int i = 0; i < cont.Length; i++) Assert.Equal(lastOneShot[i], cont[i]);

        // Position 0 under another adapter is a new sequence (no throw) and equals that adapter's one-shot run.
        float[] bOne = Prefill(b, c.Ids);
        Assert.NotEqual(oneShot, bOne);
        Prefill(b, c.Ids);

        // Control: with the guard removed the same foreign continuation goes through (silently wrong).
        Prefill(a, head);
        m.LoraMutant = CudaOlalaLoraMutant.NoOwnershipGuard;
        Assert.Null(Record.Exception(() => Cont(b)));
        m.LoraMutant = CudaOlalaLoraMutant.None;
    }

    /// <summary>The truncating BF16 tmp (a plausible wrong rounding) must be told apart from round-to-nearest-even by the control gate; the shipped RNE tmp is bounded.</summary>
    [SkippableFact]
    public void TmpRounding_TruncationMutant_IsDetected_AndRneTmpIsBounded()
    {
        RequireTiny(out var c);
        var (f, cfg) = OpenTiny();
        using var _ = f;
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 16, alpha: 32, seed: 91);
        using var ctl = CudaOlalaTransformerModel.LoadF32ActivationControl(f, cfg);
        int[] dec = Decode(c, 3);
        float[] want = CpuMerged(f, cfg, ad, c.Ids, dec, c.Vocab);
        int rows = c.L + dec.Length;
        ctl.LoraTmpModeOverride = 1;
        var (klRne, _) = Compare("BF16 RNE tmp (control arm)", want, CudaWith(ctl, ad, c.Ids, dec, c.Vocab), rows, c.Vocab);
        ctl.LoraTmpModeOverride = 2;
        var (klTrunc, abTrunc) = Compare("BF16 truncating tmp (mutant)", want, CudaWith(ctl, ad, c.Ids, dec, c.Vocab), rows, c.Vocab);
        Assert.True(klTrunc > ControlKlGate || abTrunc > ControlAbsGate, "the truncating tmp mutant must break the float-level gate");
        Assert.True(klRne < Bf16TmpKlGate, $"BF16 RNE tmp KL {klRne:E3}");
        Assert.True(klRne < klTrunc, $"RNE tmp ({klRne:E2}) must be strictly better than truncation ({klTrunc:E2}); equal means the rounding mode is not being applied");
    }

    // ───────────────────────────── real model smoke (opt-in: needs the 7 GB GGUF) ─────────────────────────────

    /// <summary>
    /// Real q8_0-safe2 under a small all-sites adapter (experts every 32nd, rank 8): runs on a 12 GB card and agrees with the base model's own logits only through the adapter.
    /// Reports peak VRAM use of the adapter (factors + tables) and prefill throughput with the adapter on. Skipped unless the safe2 GGUF is in the HF cache or
    /// <c>DOTLLM_OLALA_Q8_GGUF</c> is set.
    /// </summary>
    [SkippableFact]
    public void RealQ8Safe2_AdapterOn_RunsWithinBudget_AndMovesTheLogits()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available.");
        string? path = OlalaOracleData.Q8Safe2();
        Skip.If(path is null, "Olala q8_0-safe2 GGUF not present");
        using var f = GgufFile.Open(path!);
        var cfg = GgufModelConfigExtractor.Extract(f.Metadata);
        using var ad = OlalaLoraTestSupport.Build(cfg, rank: 8, alpha: 16, seed: 101, mag: 0.02f, expertStride: 32);
        using var cuda = LoadBf16(f, cfg);
        int[] ids = Enumerable.Range(1000, 64).ToArray();
        float[] baseRows = Run(cuda, ids, 0, null, cfg.VocabSize);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        float[] adRows = Run(cuda, ids, 0, ad, cfg.VocabSize);
        sw.Stop();
        _out.WriteLine($"adapter resident {cuda.LoraDeviceBytes / (1 << 20)} MiB; weights {cuda.DeviceWeightBytes / (1 << 20)} MiB; state {cuda.RecurrentStateBytes / (1 << 20)} MiB; adapter prefill {ids.Length} tok in {sw.ElapsedMilliseconds} ms");
        Assert.False(OlalaLoraTestSupport.BitIdentical(baseRows, adRows));
        Assert.All(adRows, v => Assert.True(float.IsFinite(v)));
    }

    /// <summary>The fixed prompt and teacher-forced continuation used on the synthetic model (<see cref="SyntheticOlalaGguf"/>).</summary>
    private sealed class TinyCase
    {
        public static readonly TinyCase Instance = new();
        public int[] Ids { get; } = [5, 17, 3, 42, 8, 71, 20, 9, 33, 64, 12, 50];
        public int[] GreedyIds { get; } = [7, 31, 4, 88, 15, 60, 23, 11];
        public int Vocab => SyntheticOlalaGguf.Vocab;
        public int L => Ids.Length;
    }
}
