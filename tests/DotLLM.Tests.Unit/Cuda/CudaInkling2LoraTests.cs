using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Core.Vision;
using DotLLM.Cuda.Architectures;
using Xunit;
using Xunit.Abstractions;
using static DotLLM.Tests.Unit.Cuda.Inkling2CudaRig;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Runtime LoRA on the CUDA Inkling 2 model (#2165, #2143) on every site of <see cref="Inkling2Lora"/> (the dense projections, the router, the routed experts gate / up / down, the loop controllers), against
/// (1) the CPU reference running the SAME adapter on the oracle weights, compared as the adapter's EFFECT <c>delta = adapted - base</c> on each side (the quantization and activation rounding of the base path are common to both, so the delta
/// isolates the LoRA path), and (2) the CPU model with the adapter MERGED into its weights (<c>W + (alpha / rank) A B</c>, no hook code). Also: any rank (5, 40, 70, 300: no cap), the BF16 stage-1 tmp default and its F32 opt-out, prefill
/// then decode through a ring that wraps, chunking, null / zero-scale / zero-factor identity, adapter switching, the interface surface, admission, and mutants (a skipped site, the wrong layer, the first pass only, a slot-keyed lookup, the
/// swapped gate / up halves, the delta before the expert scale or after the routing weight, a dropped scale) that must each move the output well past the parity bound.
/// <para>
/// <b>Tolerances are PROVISIONAL</b> (<see cref="DeltaFrac"/>, <see cref="MergedAbs"/>, <see cref="MergedRel"/>): chosen from F16 activation storage and the BF16 stage-1 tmp, not measured; every test prints the observed error so the RTX 3060
/// run can set them. <b>Not run on the dev host (no NVIDIA GPU).</b>
/// </para>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed unsafe class CudaInkling2LoraTests
{
    private const float Alpha = 7f;
    // PROVISIONAL until measured on the RTX 3060 runner. The delta mismatch as a fraction of the CPU delta: F16 activations round every stored value; the BF16 tmp rounds the rank-sized intermediate once more.
    private const float DeltaFrac = 0.15f, TmpF32Frac = 0.12f, MinEffect = 0.05f;
    // Merged-weights parity is an ABSOLUTE logit comparison: the base band plus the adapter's own rounding.
    private const float MergedAbs = 0.15f, MergedRel = 0.07f;

    private static readonly int[] Prompt = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11];
    private static readonly int[] Long = [3, 5, 7, 2, 9, 1, 4, 6, 8, 10, 12, 11, 13, 0, 5, 7, 3, 9, 2, 8, 1, 6, 4, 10, 12, 5, 3, 7, 11, 2, 9, 4];

    private readonly ITestOutputHelper _out;
    public CudaInkling2LoraTests(ITestOutputHelper output) => _out = output;

    private static IEnumerable<(int, string)> SitesOfGroup(Inkling2CudaFixture fx, string g) => fx.AllSites().Where(s =>
        g.StartsWith("experts:", StringComparison.Ordinal) ? s.Proj.StartsWith("mlp.experts.", StringComparison.Ordinal) && s.Proj.EndsWith(g["experts:".Length..], StringComparison.Ordinal)
        : g.StartsWith("controllers:", StringComparison.Ordinal) ? s.Proj.StartsWith("controllers." + g["controllers:".Length..] + ".", StringComparison.Ordinal)
        : s.Proj == g);

    public static IEnumerable<object[]> Groups() => new[] { "q_proj", "k_proj", "v_proj", "o_proj", "gate_attn", "attn_sink_proj", "rel_proj", "k_conv_proj", "v_conv_proj", "mlp.gate",
        "experts:gate_proj", "experts:up_proj", "experts:down_proj", "controllers:attn", "controllers:k", "controllers:v", "controllers:mlp" }.Select(g => new object[] { g });

    /// <summary>Delta parity: the adapter's effect on the CUDA logits against its effect on the CPU logits, with proof the adapter did something on both sides.</summary>
    private float CompareDelta(Inkling2CudaRig rig, ILoraAdapter adapter, float frac, string what, int[]? tokens = null)
    {
        tokens ??= Prompt;
        float[] cb = CpuRun(rig.Cpu, tokens), ca = CpuRun(rig.Cpu, tokens, adapter);
        float[] ub = rig.CudaRun(tokens), ua = rig.CudaRun(tokens, adapter);
        float[] dCpu = Sub(ca, cb), dCuda = Sub(ua, ub);
        float effect = MaxAbs(dCpu), err = MaxAbs(Sub(dCuda, dCpu)), floor = MaxAbs(Sub(ub, cb));
        _out.WriteLine($"{what}: CPU delta {effect:G4}, CUDA delta {MaxAbs(dCuda):G4}, delta mismatch {err:G3} ({err / effect:P1}), base parity floor {floor:G3}");
        Assert.True(effect > MinEffect, $"{what}: the adapter must move the CPU logits (effect {effect})");
        Assert.True(MaxAbs(dCuda) > 0.5f * effect, $"{what}: the CUDA model barely applied the adapter (delta {MaxAbs(dCuda)} vs CPU {effect})");
        Assert.True(err <= frac * effect, $"{what}: the CUDA adapter delta differs from the CPU delta by {err} ({err / effect:P1} of {effect}); bound {frac:P0}");
        return effect;
    }

    // ───────────────────────────── site coverage ─────────────────────────────

    [SkippableTheory]
    [MemberData(nameof(Groups))]
    public void SiteGroup_MatchesTheCpuDelta(string group)
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        using var adapter = rig.Fx.BuildAdapter("g", SitesOfGroup(rig.Fx, group), 5, Alpha);
        CompareDelta(rig, adapter, DeltaFrac, group);
    }

    [SkippableTheory]
    [InlineData(Inkling2ExpertFormat.Q8_0)]
    [InlineData(Inkling2ExpertFormat.Nvfp4)]
    public void AllSites_MatchesTheCpuDelta_OnQ8AndNvfp4Banks(Inkling2ExpertFormat format)
    {
        using var rig = Inkling2CudaRig.Build(format, chunk: 128);
        using var adapter = rig.Fx.BuildAdapter("all", rig.Fx.AllSites(), 5, Alpha);
        CompareDelta(rig, adapter, DeltaFrac, $"all sites, {format} banks");
        Assert.True(rig.Cuda.LoraDenseLaunches > 0 && rig.Cuda.LoraExpertLaunches > 0, "the dense and the expert-indexed delta kernels must both have run");
    }

    /// <summary>No rank cap: the old CUDA factor path stopped at 256, the fused kernels loop over any rank.</summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(40)]
    [InlineData(70)]
    [InlineData(300)]
    public void AllSites_AnyRank_MatchesTheCpuDelta(int rank)
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        using var adapter = rig.Fx.BuildAdapter("all", rig.Fx.AllSites(), rank, Alpha, amplitude: 0.1f * MathF.Sqrt(5f / rank));
        CompareDelta(rig, adapter, DeltaFrac, $"rank {rank}");
    }

    // ───────────────────────────── merged weights ─────────────────────────────

    /// <summary>The CPU model with the adapter merged into its weights (no hook code) against the CUDA model applying the same adapter at runtime on the unmerged quantized weights.</summary>
    [SkippableTheory]
    [InlineData(Inkling2ExpertFormat.Q8_0)]
    [InlineData(Inkling2ExpertFormat.Nvfp4)]
    public void RuntimeAdapter_MatchesTheMergedWeightsOracle(Inkling2ExpertFormat format)
    {
        using var rig = Inkling2CudaRig.Build(format, chunk: 128);
        using var adapter = rig.Fx.BuildAdapter("all", rig.Fx.AllSites(), 5, Alpha);
        var merged = rig.MergedOracle(adapter, format);
        float[] baseCpu = CpuRun(rig.Cpu, Prompt), mergedCpu = CpuRun(merged, Prompt), cuda = rig.CudaRun(Prompt, adapter);
        float effect = MaxDiff(mergedCpu, baseCpu);
        _out.WriteLine($"{format}: merged effect {effect:G4}; |cuda(adapter) - cpu(merged)| = {MaxDiff(mergedCpu, cuda):E3}");
        Assert.True(effect > MinEffect, "the adapter must move the merged model");
        AssertClose(mergedCpu, cuda, MergedAbs, MergedRel, $"{format} runtime adapter vs merged weights");
    }

    // ───────────────────────────── stage-1 tmp ─────────────────────────────

    /// <summary>The stage-1 tmp is BF16 by default (precision rule 1, #2142) and F32 on request; both agree with the CPU delta, F32 tighter, and the two differ only by the tmp rounding.</summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void Stage1Tmp_Bf16Default_AndF32OptOut_BothMatchTheCpuDelta(bool bf16)
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        rig.Cuda.LoraTmpBf16Override = bf16;
        using var adapter = rig.Fx.BuildAdapter("all", rig.Fx.AllSites(), 40, Alpha, amplitude: 0.1f);
        CompareDelta(rig, adapter, bf16 ? DeltaFrac : TmpF32Frac, bf16 ? "BF16 tmp" : "F32 tmp");
    }

    [SkippableFact]
    public void Stage1Tmp_ModesDifferOnlyByTheTmpRounding()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        using var adapter = rig.Fx.BuildAdapter("all", rig.Fx.AllSites(), 40, Alpha, amplitude: 0.1f);
        float[] baseL = rig.CudaRun(Prompt);
        rig.Cuda.LoraTmpBf16Override = true; float[] bf = rig.CudaRun(Prompt, adapter);
        rig.Cuda.LoraTmpBf16Override = false; float[] f32 = rig.CudaRun(Prompt, adapter);
        float effect = MaxAbs(Sub(f32, baseL)), gap = MaxAbs(Sub(bf, f32));
        _out.WriteLine($"effect {effect:G4}; BF16 vs F32 tmp gap {gap:E3}");
        Assert.True(effect > MinEffect);
        Assert.True(gap < 0.1f * effect + 1e-3f, $"the BF16 tmp changed the logits by {gap} against an effect of {effect}");
    }

    // ───────────────────────────── decode, chunking ─────────────────────────────

    [SkippableFact]
    public void PrefillThenDecode_WithAdapter_RingWraps_MatchesTheCpuDelta()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        using var adapter = rig.Fx.BuildAdapter("all", rig.Fx.AllSites(), 5, Alpha);
        int[] prompt = Long[..20], steps = Long[20..];
        float[] cb = CpuDecode(rig.Cpu, prompt, steps), ca = CpuDecode(rig.Cpu, prompt, steps, adapter);
        float[] ub = rig.CudaDecode(prompt, steps), ua = rig.CudaDecode(prompt, steps, adapter);
        float effect = MaxAbs(Sub(ca, cb)), err = MaxAbs(Sub(Sub(ua, ub), Sub(ca, cb)));
        _out.WriteLine($"decode: effect {effect:G4}, delta mismatch {err:G3} ({err / effect:P1})");
        Assert.True(effect > MinEffect);
        Assert.True(err <= DeltaFrac * effect, $"adapted decode differs from the CPU delta by {err} ({err / effect:P1})");
    }

    /// <summary>Chunking must not change an adapted forward (a chunk-0-only bug or a stale per-chunk delta buffer shows against the single-chunk run).</summary>
    [SkippableFact]
    public void ChunkedAdaptedPrefill_EqualsTheSingleChunkOne()
    {
        using var small = Inkling2CudaRig.Build(chunk: 5);
        using var whole = Inkling2CudaRig.Build(chunk: 128);
        using var adapter = small.Fx.BuildAdapter("all", small.Fx.AllSites(), 5, Alpha);
        float[] chunked = small.CudaRun(Prompt, adapter), single = whole.CudaRun(Prompt, adapter), baseL = whole.CudaRun(Prompt);
        float effect = MaxAbs(Sub(single, baseL)), err = MaxAbs(Sub(chunked, single));
        _out.WriteLine($"chunked vs whole: err {err:G3}, effect {effect:G4}");
        Assert.True(effect > MinEffect);
        Assert.True(err < 1e-3f * effect + 1e-4f, $"chunked adapted prefill differs from the single-chunk one by {err}");
    }

    // ───────────────────────────── identity ─────────────────────────────

    /// <summary>A null adapter, an adapter whose alpha is 0 and an adapter without entries run the exact base kernels: bit-identical logits. After an adapted forward the base path is untouched.</summary>
    [SkippableFact]
    public void NullZeroScaleAndEmptyAdapter_AreBitIdenticalToTheBase()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        float[] b = rig.CudaRun(Prompt);
        using var zero = rig.Fx.BuildAdapter("zero", rig.Fx.AllSites(), 5, alpha: 0f);
        AssertBitIdentical(b, rig.CudaRun(Prompt, zero), "alpha = 0 adapter");
        using var empty = new LoraAdapter("empty", 5, Alpha, ["x"]);
        AssertBitIdentical(b, rig.CudaRun(Prompt, empty), "adapter without entries");
        using var live = rig.Fx.BuildAdapter("live", rig.Fx.AllSites(), 5, Alpha);
        Assert.True(MaxAbs(Sub(rig.CudaRun(Prompt, live), b)) > MinEffect, "a live adapter must move the logits");
        AssertBitIdentical(b, rig.CudaRun(Prompt), "base after an adapted forward");
    }

    /// <summary>Factors that are all zero add an exact zero: the logits are numerically unchanged (compared as floats, so -0 == +0).</summary>
    [SkippableFact]
    public void ZeroFactors_LeaveTheLogitsUnchanged()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        float[] b = rig.CudaRun(Prompt);
        using var zeros = rig.Fx.BuildAdapter("zeros", rig.Fx.AllSites(), 5, Alpha, amplitude: 0f);
        float[] z = rig.CudaRun(Prompt, zeros);
        Assert.Equal(b, z);
    }

    // ───────────────────────────── adapter lifetime and the interface ─────────────────────────────

    [SkippableFact]
    public void SwitchingAdapters_RestagesAndNeverLeaksTheLastOne()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        using var a = rig.Fx.BuildAdapter("a", rig.Fx.AllSites(), 5, Alpha, seed: 11);
        using var c = rig.Fx.BuildAdapter("c", rig.Fx.AllSites(), 8, Alpha, seed: 29);
        float[] b = rig.CudaRun(Prompt), ra1 = rig.CudaRun(Prompt, a), rc = rig.CudaRun(Prompt, c), ra2 = rig.CudaRun(Prompt, a), b2 = rig.CudaRun(Prompt);
        AssertBitIdentical(ra1, ra2, "adapter A before and after adapter C");
        AssertBitIdentical(b, b2, "base before and after adapters");
        Assert.True(MaxAbs(Sub(ra1, rc)) > MinEffect, "two different adapters must give different logits");
    }

    [SkippableFact]
    public void InterfaceSurface_CarriesTheAdapter_ForwardBatchAndTheSevenArgOverload()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        using var adapter = rig.Fx.BuildAdapter("i", rig.Fx.AllSites(), 5, Alpha);
        Assert.True(((IModel)rig.Cuda).SupportsRuntimeLora);
        int[] pos = Enumerable.Range(0, Prompt.Length).ToArray();
        float[] viaForward = rig.CudaRun(Prompt, adapter), baseline = rig.CudaRun(Prompt);
        int vocab = rig.Vocab;
        Assert.True(MaxAbs(Sub(viaForward[^vocab..], baseline[^vocab..])) > MinEffect);

        rig.Cuda.ResetSequenceState();
        using (var r = ((IModel)rig.Cuda).Forward(Prompt, pos, -1, null, adapter))
            AssertBitIdentical(viaForward, new ReadOnlySpan<float>((void*)r.DataPointer, viaForward.Length).ToArray(), "five-arg Forward");
        rig.Cuda.ResetSequenceState();
        using (var r = ((IModel)rig.Cuda).Forward(Prompt, pos, -1, null, adapter, null, true))
        {
            Assert.Equal(1, r.Shape[0]);
            AssertBitIdentical(viaForward[^vocab..], new ReadOnlySpan<float>((void*)r.DataPointer, vocab).ToArray(), "seven-arg Forward, last row only");
        }
        rig.Cuda.ResetSequenceState();
        var req = new SequenceForwardRequest { TokenIds = Prompt, Positions = pos, KvCache = rig.Cuda.CreateKvCacheHandle(64), Adapter = adapter, LastTokenLogitsOnly = true };
        var outs = ((IModel)rig.Cuda).ForwardBatch([req], -1);
        try { AssertBitIdentical(viaForward[^vocab..], new ReadOnlySpan<float>((void*)outs[0].DataPointer, vocab).ToArray(), "ForwardBatch carries the adapter"); }
        finally { foreach (var t in outs) t.Dispose(); }
    }

    [SkippableFact]
    public void Admission_RefusesWhatCannotBeAppliedWhole_BeforeAnyState()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        using var ok = rig.Fx.BuildAdapter("ok", rig.Fx.AllSites(), 5, Alpha);
        rig.Cuda.RequireAdapterAcceptable(ok);
        using var bad = new LoraAdapter("bad", 5, Alpha, ["x"]);
        bad.AddLayerWeights(1, "attn_q_clip", new LoraLayerWeights(LoraAdapter.AllocAligned(Inkling2CudaFixture.HeadDim * 5), LoraAdapter.AllocAligned(5 * 4), 4, Inkling2CudaFixture.HeadDim));
        var ex = Assert.Throws<LoraNotSupportedException>(() => rig.Cuda.RequireAdapterAcceptable(bad));
        Assert.Contains("attn_q_clip", ex.Message);
        using var wrong = new LoraAdapter("wrong", 5, Alpha, ["x"]);
        wrong.AddLayerWeights(0, "q_proj", new LoraLayerWeights(LoraAdapter.AllocAligned((long)Inkling2CudaFixture.QW * 5), LoraAdapter.AllocAligned(5L * Inkling2CudaFixture.Hidden), Inkling2CudaFixture.Hidden, Inkling2CudaFixture.QW - 1));
        Assert.Throws<LoraNotSupportedException>(() => ((IModel)rig.Cuda).Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null, wrong));
        Assert.Equal(0, rig.Cuda.Length);   // refused before the sequence advanced
    }

    [SkippableFact]
    public void ImagePlusAdapter_IsRefusedByName()
    {
        using var rig = Inkling2CudaRig.Build(chunk: 4);
        using var adapter = rig.Fx.BuildAdapter("img", rig.Fx.AllSites(), 5, Alpha);
        var emb = new ImageEmbeddings(2, 1, Inkling2CudaFixture.Hidden, "fixture");
        try
        {
            var ex = Assert.Throws<NotSupportedException>(() => ((IImageInputModel)rig.Cuda).ForwardWithImages(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, [new ImageSpan(1, emb)], null, false, adapter));
            Assert.Contains("2176", ex.Message);
            Assert.False(((IImageInputModel)rig.Cuda).SupportsImageLora);
        }
        finally { emb.Dispose(); }
    }

    // ───────────────────────────── mutants ─────────────────────────────
    // Each deliberate mistake must move the adapted logits by more than 4x the parity bound, so the parity tests above can fail. Judged only on the GPU: pass = killed, fail = survived (a finding).

    public static IEnumerable<object[]> Mutants() =>
    [
        ["LoraSkipSite", "q_proj"], ["LoraSkipSite", "k_proj"], ["LoraSkipSite", "v_proj"], ["LoraSkipSite", "o_proj"],
        ["LoraSkipSite", "gate_attn"], ["LoraSkipSite", "attn_sink_proj"], ["LoraSkipSite", "rel_proj"],
        ["LoraSkipSite", "k_conv_proj"], ["LoraSkipSite", "v_conv_proj"], ["LoraSkipSite", "mlp.gate"],
        ["LoraSkipSite", "mlp.experts.*.gate_proj"], ["LoraSkipSite", "mlp.experts.*.up_proj"], ["LoraSkipSite", "mlp.experts.*.down_proj"],
        ["LoraSkipSite", "controllers.*"],
        ["LoraWrongLayer", null!], ["LoraPass0Only", null!], ["LoraSlotKeyed", null!],
        ["LoraSwapGateUp", null!], ["LoraBeforeExpertScale", null!], ["LoraDownAfterRouteWeight", null!], ["LoraDropScale", null!],
    ];

    [SkippableTheory]
    [MemberData(nameof(Mutants))]
    public void Mutant_MovesTheOutput_SoTheParityTestsCanFail(string mutantName, string? site)
    {
        var mutant = Enum.Parse<CudaInkling2Mutant>(mutantName);
        using var rig = Inkling2CudaRig.Build(chunk: 128);
        using var adapter = rig.Fx.BuildAdapter("m", rig.Fx.AllSites(), 5, Alpha);
        float[] good = rig.CudaRun(Prompt, adapter);
        float effect = MaxAbs(Sub(good, rig.CudaRun(Prompt)));
        rig.Cuda.Mutant = mutant;
        rig.Cuda.LoraMutantSite = site;
        float[] bad = rig.CudaRun(Prompt, adapter);
        rig.Cuda.Mutant = CudaInkling2Mutant.None;
        float moved = MaxAbs(Sub(bad, good));
        float bar = 4 * DeltaFrac * effect;
        _out.WriteLine($"{mutant} {site}: moves the logits by {moved:G4} (effect {effect:G4}, bar {bar:G3})");
        Assert.True(moved > bar, $"{mutant} {site} survived: it moved the output by {moved}, below 4x the parity bound {bar}");
    }
}
