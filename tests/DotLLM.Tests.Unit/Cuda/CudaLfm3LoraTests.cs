using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cuda.Architectures;
using DotLLM.Tests.Unit.Models.Lfm3;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// Runtime LoRA on the CUDA LFM3 host (#2169, epic #2143), on the synthetic tri-hybrid of <see cref="CudaLfm3ParityTests"/> (7 conv, 3 global and 2 sliding attention layers; hidden 64, 4 query
/// heads over 2 KV heads of 32, FFN 96: every site is non-square). Oracles: the CPU LFM3 model under the SAME adapter (the runtime-LoRA reference, #2199) and the CPU model over the adapter MERGED into
/// the F32 weights. Factors are F16-exact, so only summation order and the F16 K/V separate the device from the CPU.
/// <b>Not run on the dev host (no NVIDIA GPU): the RTX 3060 run is the evidence. Every bound below is provisional until measured; each test prints what it measured.</b>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaLfm3LoraTests
{
    // Provisional: the same bounds as the base-model parity (F32 weights; F16 K/V and summation order only), plus the F32 delta-kernel reduction order.
    private const double RelBound = 3e-3, KlBound = 3e-4;
    private const int T = 37;
    private static readonly int[] Decode = [5, 17, 3, 29, 41, 7];
    private readonly ITestOutputHelper _out;
    public CudaLfm3LoraTests(ITestOutputHelper output) => _out = output;

    public static IEnumerable<object[]> SiteRanks() => Lfm3LoraFixture.Sites.SelectMany(s => new[] { 3, 17 }.Select(r => new object[] { s.Proj, r }));

    private static byte[] Fixture() => SyntheticLfm3Gguf.Build(SyntheticLfm3Gguf.Tiny, QuantizationType.F32);

    /// <summary>All-row logits of a fresh sequence (prefill, then single-token decodes) through the host's KV handle under <paramref name="adapter"/> (null = base).</summary>
    private static float[][] CudaRows(CudaLfm3TransformerModel m, ILoraAdapter? adapter, int[] ids, int[] decode)
    {
        var kv = m.CreateKvCache(ids.Length + decode.Length + 8);
        var rows = new List<float[]>();
        using (var g = m.Forward(ids, Enumerable.Range(0, ids.Length).ToArray(), -1, kv, adapter, null, false))
            for (int r = 0; r < g.Shape[0]; r++) rows.Add(Lfm3LoraFixture.Row(g, r));
        for (int i = 0; i < decode.Length; i++)
        {
            using var g = m.Forward([decode[i]], [ids.Length + i], -1, kv, adapter, null, false);
            rows.Add(Lfm3LoraFixture.Row(g, 0));
        }
        return rows.ToArray();
    }

    private (float[][] CpuRuntime, float[][] Merged, float[][] CpuBase) Oracles(Lfm3CudaRig rig, LoraAdapter ad, int[] ids)
    {
        using var merged = new Lfm3CpuFixtureModel(Lfm3LoraFixture.MergeEdit(rig.Config, ad));
        return (Lfm3LoraFixture.CpuRows(rig.Cpu, ad, ids, Decode), Lfm3LoraFixture.CpuRows(merged.Model, null, ids, Decode), Lfm3LoraFixture.CpuRows(rig.Cpu, null, ids, Decode));
    }

    private void CheckAgainstOracles(string label, Lfm3CudaRig rig, LoraAdapter ad)
    {
        var ids = Lfm3LoraFixture.Ids(T, rig.Config.VocabSize, seed: 11);
        var (cpuRuntime, merged, cpuBase) = Oracles(rig, ad, ids);
        var cuda = CudaRows(rig.Cuda, ad, ids, Decode);
        double effect = Lfm3LoraFixture.Worst(cpuBase, merged).RelL2;
        var vsCpu = Lfm3LoraFixture.Worst(cpuRuntime, cuda);
        var vsMerged = Lfm3LoraFixture.Worst(merged, cuda);
        var cpuVsMerged = Lfm3LoraFixture.Worst(merged, cpuRuntime);
        _out.WriteLine($"{label}: adapter effect {effect:E3}; CUDA vs CPU runtime relL2 {vsCpu.RelL2:E3} KL {vsCpu.Kl:E3}; CUDA vs merged relL2 {vsMerged.RelL2:E3} KL {vsMerged.Kl:E3}; " +
                       $"(CPU runtime vs merged {cpuVsMerged.RelL2:E3}); bounds relL2 {RelBound:E1}, KL {KlBound:E1}");
        Assert.True(effect > 10 * RelBound, $"{label}: the adapter has no measurable effect ({effect:E3}); the oracle could not fail");
        Assert.True(vsCpu.RelL2 < RelBound && vsCpu.Kl < KlBound, $"{label}: CUDA vs CPU runtime relL2 {vsCpu.RelL2:E3} KL {vsCpu.Kl:E3}");
        Assert.True(vsMerged.RelL2 < RelBound && vsMerged.Kl < KlBound, $"{label}: CUDA vs merged relL2 {vsMerged.RelL2:E3} KL {vsMerged.Kl:E3}");
    }

    /// <summary>One site at a time, on every layer that has it, two ranks (one of them odd and larger than a warp's worth of tile rows): the device equals the CPU runtime LoRA and the merged weights.</summary>
    [SkippableTheory]
    [MemberData(nameof(SiteRanks))]
    public void PerSite_MatchesCpuRuntimeAndMergedWeights(string proj, int rank)
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        using var ad = Lfm3LoraFixture.MakeAdapter(rig.Config, rank, rank * 0.5f, Lfm3LoraFixture.OnlySite(proj));
        CheckAgainstOracles($"{proj} rank {rank}", rig, ad);
    }

    /// <summary>All ten sites together, including a rank far above any cap the other hosts carry (48) and rank 1.</summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(48)]
    public void AllSites_MatchCpuRuntimeAndMergedWeights(int rank)
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        using var ad = Lfm3LoraFixture.MakeAdapter(rig.Config, rank, rank * 0.5f, Lfm3LoraFixture.AllSites, magnitude: rank > 8 ? 0.06f : 0.15f);
        CheckAgainstOracles($"all sites rank {rank}", rig, ad);
    }

    /// <summary>
    /// #2207: every site runs at ITS OWN rank and scale (ranks 1, 2, 3, 5, 8; scales 0.5 / default / 2 / 0.25): the device equals the CPU runtime LoRA and the merged weights built from the same per-site factors.
    /// The effect is asserted well above the bound by <see cref="CheckAgainstOracles"/>.
    /// </summary>
    [SkippableFact]
    public void PerSiteRankAndScale_MatchCpuRuntimeAndMergedWeights()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        using var ad = Lfm3LoraFixture.MakeAdapter(rig.Config, 8, 8f, Lfm3LoraFixture.AllSites, perSite: Lfm3LoraFixture.MixedRankAndScale());
        CheckAgainstOracles("per-site rank/scale", rig, ad);
    }

    /// <summary>
    /// #2207: a site at its own scale 0 keeps the base kernel, exactly as if it were not in the adapter: the adapter below has a live default scale and zeroes the attention gate, the FFN and the conv out_proj;
    /// its logits are bit-identical to the same adapter without them (an adapter-wide scale cannot decide this).
    /// </summary>
    [SkippableFact]
    public void SitesAtScaleZero_AreBitIdenticalToTheSitesOmitted()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        static bool Zeroed(int l, string p) => p is Lfm3LoraSites.AttnGate or Lfm3LoraSites.GateProj or Lfm3LoraSites.UpProj or Lfm3LoraSites.DownProj or Lfm3LoraSites.OutProj;
        using var withZero = Lfm3LoraFixture.MakeAdapter(rig.Config, 8, 8f, Lfm3LoraFixture.AllSites, perSite: Lfm3LoraFixture.MixedRankAndScale(Zeroed));
        using var omitted = Lfm3LoraFixture.MakeAdapter(rig.Config, 8, 8f, (l, p) => !Zeroed(l, p), perSite: Lfm3LoraFixture.MixedRankAndScale());
        var ids = Lfm3LoraFixture.Ids(T, rig.Config.VocabSize, 11);
        var baseline = CudaRows(rig.Cuda, null, ids, Decode);
        var z = CudaRows(rig.Cuda, withZero, ids, Decode);
        var o = CudaRows(rig.Cuda, omitted, ids, Decode);
        double effect = Lfm3LoraFixture.Worst(baseline, o).RelL2;
        _out.WriteLine($"live sites move the logits by relL2 {effect:E3}; zeroed-vs-omitted bit-identical: {Lfm3LoraFixture.BitEqual(z, o)}");
        Assert.True(effect > 10 * RelBound, "control failed: the live sites have no effect, so bit identity proves nothing");
        Assert.True(Lfm3LoraFixture.BitEqual(z, o), "a site at scale 0 changed the logits: it is not bit-identical to the site omitted");
    }

    /// <summary>The BF16 stage-1 tmp (the product default since #2126; the rig pins F32 for the tight comparisons) stays within a looser provisional bound of the F32 arm (it is lossy by construction; docs/PRECISION.md E22).</summary>
    [SkippableFact]
    public void Bf16Tmp_StaysCloseToTheF32Default()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        using var ad = Lfm3LoraFixture.MakeAdapter(rig.Config, 8, 4f, Lfm3LoraFixture.AllSites);
        var ids = Lfm3LoraFixture.Ids(T, rig.Config.VocabSize, 11);
        rig.Cuda.LoraTmpBf16Override = false;
        var f32 = CudaRows(rig.Cuda, ad, ids, Decode);
        rig.Cuda.LoraTmpBf16Override = true;
        var bf16 = CudaRows(rig.Cuda, ad, ids, Decode);
        var (rel, kl) = Lfm3LoraFixture.Worst(f32, bf16);
        _out.WriteLine($"BF16 tmp vs F32 tmp: relL2 {rel:E3}, KL {kl:E3} (provisional bound relL2 2e-2)");
        Assert.True(rel < 2e-2, $"BF16 tmp deviates: {rel:E3}");
        Assert.False(Lfm3LoraFixture.BitEqual(f32, bf16), "BF16 and F32 tmp produced bit-identical logits: the tmp mode is not reaching the kernel");
        rig.Cuda.LoraTmpBf16Override = null;   // the product default (no override, no env): it must be the BF16 arm, bit for bit
        Assert.True(Lfm3LoraFixture.BitEqual(bf16, CudaRows(rig.Cuda, ad, ids, Decode)), "the unpinned default is not the BF16 stage-1 tmp");
    }

    // Measured on the RTX 3060 (2026-12-13, 25e025695): the default sits 1.48e-3 relL2 from the CPU BF16 prediction (7.09e-3 from the F32 oracle); the truncate mutant sits 1.64e-2. 3e-3 is ~2x the
    // measured residual and the same bound as the F32-tmp parity; the mutant is 5.5x above it. The old BF16-vs-F32 check (bound 2e-2) let that mutant through at 1.47e-2.
    private const double Bf16PredictionBound = 3e-3;

    /// <summary>
    /// The PRODUCT default (no override, no env: BF16 stage-1 tmp) against a CPU prediction of exactly that rounding (<see cref="DotLLM.Models.Architectures.Lfm3TransformerModel.LoraEmulateBf16Tmp"/>):
    /// the residual is summation order and F16 K/V only, so the bound is the F32-tmp parity bound scaled by what was measured, not the loose 2e-2 BF16-vs-F32 bound. The control: the same device run
    /// against the plain F32 CPU oracle sits far above the bound, so the emulation is what makes the check tight.
    /// </summary>
    [SkippableFact]
    public void Bf16Default_MatchesTheCpuBf16Prediction_AndKillsTheTruncateMutant()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        Skip.If(!string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")), "DOTLLM_LORA_TMP is set: this test measures the unset product default");
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        using var ad = Lfm3LoraFixture.MakeAdapter(rig.Config, 8, 4f, Lfm3LoraFixture.AllSites);
        var ids = Lfm3LoraFixture.Ids(T, rig.Config.VocabSize, 11);
        var cpuF32 = Lfm3LoraFixture.CpuRows(rig.Cpu, ad, ids, Decode);
        rig.Cpu.LoraEmulateBf16Tmp = true;
        float[][] cpuBf16;
        try { cpuBf16 = Lfm3LoraFixture.CpuRows(rig.Cpu, ad, ids, Decode); } finally { rig.Cpu.LoraEmulateBf16Tmp = false; }
        double emulationEffect = Lfm3LoraFixture.Worst(cpuF32, cpuBf16).RelL2;

        rig.Cuda.LoraTmpBf16Override = null;   // the product default
        var device = CudaRows(rig.Cuda, ad, ids, Decode);
        var vsPrediction = Lfm3LoraFixture.Worst(cpuBf16, device);
        var vsF32Oracle = Lfm3LoraFixture.Worst(cpuF32, device);

        rig.Cuda.LoraTmpBf16Override = false;
        var deviceF32 = CudaRows(rig.Cuda, ad, ids, Decode);
        rig.Cuda.LoraTmpBf16Override = null;
        rig.Cuda.LoraTruncateTmpMutant = true;
        var truncated = CudaRows(rig.Cuda, ad, ids, Decode);
        rig.Cuda.LoraTruncateTmpMutant = false;
        var truncVsPrediction = Lfm3LoraFixture.Worst(cpuBf16, truncated);
        var truncVsF32 = Lfm3LoraFixture.Worst(deviceF32, truncated);   // the OLD check's yardstick (BF16-ish vs F32 tmp, bound 2e-2)
        var defaultVsF32 = Lfm3LoraFixture.Worst(deviceF32, device);

        _out.WriteLine($"CPU F32-tmp vs CPU BF16-tmp prediction: relL2 {emulationEffect:E3}");
        _out.WriteLine($"default vs BF16 prediction: relL2 {vsPrediction.RelL2:E3} KL {vsPrediction.Kl:E3} (bound {Bf16PredictionBound:E1}); default vs F32 CPU oracle: {vsF32Oracle.RelL2:E3}");
        _out.WriteLine($"truncate mutant vs BF16 prediction: relL2 {truncVsPrediction.RelL2:E3}; old check (mutant vs device F32 tmp, bound 2e-2): {truncVsF32.RelL2:E3}; default vs device F32 tmp: {defaultVsF32.RelL2:E3}");

        Assert.True(vsPrediction.RelL2 < Bf16PredictionBound, $"the BF16 default deviates from the BF16 prediction: {vsPrediction.RelL2:E3}");
        Assert.True(truncVsPrediction.RelL2 > Bf16PredictionBound, $"the truncate-tmp mutant survives the BF16 prediction check: {truncVsPrediction.RelL2:E3}");
    }

    /// <summary>No adapter, and an adapter whose scale alpha / rank is 0, launch no delta: the logits are bit-identical to the base run. The control shows a live adapter does move them.</summary>
    [SkippableFact]
    public void NullAndZeroScaleAdapters_RunTheBaseKernelsExactly()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        var ids = Lfm3LoraFixture.Ids(T, rig.Config.VocabSize, 11);
        var baseline = CudaRows(rig.Cuda, null, ids, Decode);
        using var zero = Lfm3LoraFixture.MakeAdapter(rig.Config, 6, 0f, Lfm3LoraFixture.AllSites);
        using var live = Lfm3LoraFixture.MakeAdapter(rig.Config, 6, 3f, Lfm3LoraFixture.AllSites);
        bool zeroIdentical = Lfm3LoraFixture.BitEqual(baseline, CudaRows(rig.Cuda, zero, ids, Decode));
        var liveRows = CudaRows(rig.Cuda, live, ids, Decode);
        double liveEffect = Lfm3LoraFixture.Worst(baseline, liveRows).RelL2;
        bool nullAgain = Lfm3LoraFixture.BitEqual(baseline, CudaRows(rig.Cuda, null, ids, Decode));
        _out.WriteLine($"zero-scale bit-identical: {zeroIdentical}; base again bit-identical: {nullAgain}; control: live adapter moves the logits by relL2 {liveEffect:E3}");
        Assert.True(liveEffect > 10 * RelBound, "control failed: the live adapter has no effect, so bit identity proves nothing");
        Assert.True(zeroIdentical, "a zero-scale adapter changed the logits");
        Assert.True(nullAgain, "the base run after adapters is not bit-identical to the base run before (adapter state leaked)");
    }

    /// <summary>Adapter switch without reloading, and base after an adapter: each run equals its own earlier run bit for bit and differs from the others.</summary>
    [SkippableFact]
    public void AdapterSwitch_AndBaseAfterAdapter_DoNotLeak()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        var ids = Lfm3LoraFixture.Ids(T, rig.Config.VocabSize, 11);
        using var a = Lfm3LoraFixture.MakeAdapter(rig.Config, 4, 2f, Lfm3LoraFixture.AllSites, seed: 1);
        using var b = Lfm3LoraFixture.MakeAdapter(rig.Config, 7, 3f, Lfm3LoraFixture.AllSites, seed: 2);
        var baseline = CudaRows(rig.Cuda, null, ids, Decode);
        var ra = CudaRows(rig.Cuda, a, ids, Decode);
        var rb = CudaRows(rig.Cuda, b, ids, Decode);
        bool aAgain = Lfm3LoraFixture.BitEqual(ra, CudaRows(rig.Cuda, a, ids, Decode));
        bool baseAgain = Lfm3LoraFixture.BitEqual(baseline, CudaRows(rig.Cuda, null, ids, Decode));
        double ab = Lfm3LoraFixture.Worst(ra, rb).RelL2, a0 = Lfm3LoraFixture.Worst(ra, baseline).RelL2;
        _out.WriteLine($"A again identical: {aAgain}; base after adapters identical: {baseAgain}; A vs B relL2 {ab:E3}; A vs base {a0:E3}");
        Assert.True(ab > 10 * RelBound && a0 > 10 * RelBound, "control failed: the adapters do not differ measurably");
        Assert.True(aAgain, "adapter A is not reproducible after adapter B ran");
        Assert.True(baseAgain, "the base model is not bit-identical after adapters ran");
        Assert.True(ReferenceEquals(rig.Cuda.LoraWeightsStateForTest.Source, b) || ReferenceEquals(rig.Cuda.LoraWeightsStateForTest.Source, a), "the staged adapter is neither of the two that ran");
    }

    /// <summary>A failed staging (a factor outside the F16 range) refuses before any state moves and leaves the previously staged adapter live and the base model untouched.</summary>
    [SkippableFact]
    public void FailedStaging_LeavesThePreviousAdapterLive()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        var ids = Lfm3LoraFixture.Ids(T, rig.Config.VocabSize, 11);
        using var good = Lfm3LoraFixture.MakeAdapter(rig.Config, 4, 2f, Lfm3LoraFixture.AllSites);
        var first = CudaRows(rig.Cuda, good, ids, Decode);
        using var huge = Lfm3LoraFixture.MakeAdapter(rig.Config, 2, 1f, Lfm3LoraFixture.OnlySite(Lfm3LoraSites.DownProj));
        unsafe { ((float*)huge.GetLayerWeights(0, Lfm3LoraSites.DownProj)!.Value.AHandle)[0] = 1e6f; }
        Assert.ThrowsAny<Exception>(() => CudaRows(rig.Cuda, huge, ids, Decode));
        var state = rig.Cuda.LoraWeightsStateForTest;
        Assert.True(ReferenceEquals(state.Source, good) && state.Live, "the previous adapter's factors were lost by the failed staging");
        Assert.True(Lfm3LoraFixture.BitEqual(first, CudaRows(rig.Cuda, good, ids, Decode)), "the previous adapter no longer reproduces after a failed staging");
    }

    /// <summary>
    /// Ownership: the conv state and the K/V of a sequence belong to the adapter that produced them. Continuing under another adapter or under base throws before any work; the owner's own
    /// continuation matches the one-shot run; a checkpoint restore carries the owner; a restart at position 0 under another adapter is a fresh sequence. The control (guard removed) shows the guard is what refuses.
    /// </summary>
    [SkippableFact]
    public void OwnershipGuard_RefusesCrossAdapterContinuation()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        var m = rig.Cuda;
        int V = rig.Config.VocabSize, N = 20;
        var ids = Lfm3LoraFixture.Ids(N + 4, V, 31);
        using var a = Lfm3LoraFixture.MakeAdapter(rig.Config, 4, 2f, Lfm3LoraFixture.AllSites, seed: 1);
        using var b = Lfm3LoraFixture.MakeAdapter(rig.Config, 4, 2f, Lfm3LoraFixture.AllSites, seed: 2);
        int[] Pos(int from, int n) => Enumerable.Range(from, n).ToArray();
        float[] OneShotLast(ILoraAdapter? ad)
        {
            using var g = m.Forward(ids, Pos(0, ids.Length), -1, m.CreateKvCache(64), ad, null, true);
            return Lfm3LoraFixture.Row(g, 0);
        }
        var oneShotA = OneShotLast(a);

        var kv = m.CreateKvCache(64);
        using (m.Forward(ids.AsSpan(0, N), Pos(0, N), -1, kv, a, null, true)) { }
        int[] next = ids[N..(N + 1)];
        Refused(() => m.Forward(next, [N], -1, kv, null, null, true));
        Refused(() => m.Forward(next, [N], -1, kv, b, null, true));
        // The refusals changed nothing: the owner continues and matches the one-shot run.
        var ckpt = m.CheckpointRecurrentState();
        float[] cont;
        using (var g = m.Forward(ids.AsSpan(N), Pos(N, 4), -1, kv, a, null, true)) cont = Lfm3LoraFixture.Row(g, 0);
        var (rel, _) = Lfm3LoraFixture.Compare(oneShotA, cont);
        _out.WriteLine($"owner continuation vs one-shot relL2 {rel:E3} (bound 1e-4)");
        Assert.True(rel < 1e-4);

        // Checkpoint restore carries the owner: the restored state still belongs to A.
        kv.Rollback(N);
        m.RestoreRecurrentState(ckpt);
        Refused(() => m.Forward(next, [N], -1, kv, null, null, true));
        using (var g = m.Forward(ids.AsSpan(N), Pos(N, 4), -1, kv, a, null, true)) Assert.Equal(cont, Lfm3LoraFixture.Row(g, 0));
        (ckpt as IDisposable)?.Dispose();

        // A restart at position 0 under another adapter is a new sequence (no throw) and equals that adapter's one-shot run.
        using (var g = m.Forward(ids, Pos(0, ids.Length), -1, m.CreateKvCache(64), b, null, true))
            Assert.True(Lfm3LoraFixture.Compare(OneShotLast(b), Lfm3LoraFixture.Row(g, 0)).RelL2 < 1e-5);

        // Control: with the guard removed the same call goes through (silently wrong), so the throws above come from the guard.
        var kv2 = m.CreateKvCache(64);
        using (m.Forward(ids.AsSpan(0, N), Pos(0, N), -1, kv2, null, null, true)) { }
        Refused(() => m.Forward(next, [N], -1, kv2, a, null, true));
        m.LoraMutCuda = CudaLfm3TransformerModel.LoraMutantCuda.NoOwnershipGuard;
        Assert.Null(Record.Exception(() => m.Forward(next, [N], -1, kv2, a, null, true).Dispose()));
    }

    /// <summary>ForwardBatch carries the request's adapter (one sequence) and equals the adapter-aware Forward; several sequences and a caller-threaded state are still refused by name.</summary>
    [SkippableFact]
    public void ForwardBatch_CarriesTheAdapter_AndRefusesSeveralSequencesByName()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        var m = rig.Cuda;
        var ids = Lfm3LoraFixture.Ids(15, rig.Config.VocabSize, 4);
        var pos = Enumerable.Range(0, ids.Length).ToArray();
        using var ad = Lfm3LoraFixture.MakeAdapter(rig.Config, 4, 2f, Lfm3LoraFixture.AllSites);
        float[] viaForward;
        using (var g = m.Forward(ids, pos, -1, m.CreateKvCache(64), ad, null, true)) viaForward = Lfm3LoraFixture.Row(g, 0);
        SequenceForwardRequest Req(ILoraAdapter? adapter) => new() { TokenIds = ids, Positions = pos, KvCache = m.CreateKvCache(64), LastTokenLogitsOnly = true, Adapter = adapter };
        float[] viaBatch, viaBatchBase;
        using (var g = ((IModel)m).ForwardBatch([Req(ad)], -1)[0]) viaBatch = Lfm3LoraFixture.Row(g, 0);
        using (var g = ((IModel)m).ForwardBatch([Req(null)], -1)[0]) viaBatchBase = Lfm3LoraFixture.Row(g, 0);
        Assert.Equal(viaForward, viaBatch);
        Assert.True(Lfm3LoraFixture.Compare(viaForward, viaBatchBase).RelL2 > 10 * RelBound, "the batch request's adapter had no effect");
        var ex = Assert.Throws<NotSupportedException>(() => ((IModel)m).ForwardBatch([Req(ad), Req(ad)], -1));
        Assert.Contains("one model-owned recurrent sequence", ex.Message);
    }

    /// <summary>The ownership refusal is dev's <see cref="DotLLM.Core.Lora.LoraStateConflictException"/> (a client error on the server), not just any InvalidOperationException; the message names the state and the owner.</summary>
    private static void Refused(Action forward)
    {
        var ex = Assert.Throws<DotLLM.Core.Lora.LoraStateConflictException>(forward);
        Assert.Contains("cannot be continued", ex.Message);
        Assert.Contains("sequence state is never shared across adapters", ex.Message);
    }

    /// <summary>
    /// Mutants must each be caught: the parity check passes the correct host (control) and FAILS every deliberately wrong one by a wide margin (skipping a site class, shifting the layer mapping,
    /// adding the gate delta after the sigmoid, dropping the alpha / rank scale). The test passes only when the mutant is caught.
    /// </summary>
    [SkippableTheory]
    [InlineData((int)CudaLfm3TransformerModel.LoraMutantCuda.SkipConv)]
    [InlineData((int)CudaLfm3TransformerModel.LoraMutantCuda.SkipAttention)]
    [InlineData((int)CudaLfm3TransformerModel.LoraMutantCuda.SkipAttnGate)]
    [InlineData((int)CudaLfm3TransformerModel.LoraMutantCuda.SkipDense)]
    [InlineData((int)CudaLfm3TransformerModel.LoraMutantCuda.WrongLayer)]
    [InlineData((int)CudaLfm3TransformerModel.LoraMutantCuda.GateDeltaAfterSigmoid)]
    [InlineData((int)CudaLfm3TransformerModel.LoraMutantCuda.DropScale)]
    public void Mutants_AreCaughtByTheParityCheck(int mutantId)
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        var ids = Lfm3LoraFixture.Ids(T, rig.Config.VocabSize, 11);
        using var ad = Lfm3LoraFixture.MakeAdapter(rig.Config, 4, 2f, Lfm3LoraFixture.AllSites, magnitude: 0.3f);
        var reference = Lfm3LoraFixture.CpuRows(rig.Cpu, ad, ids, Decode);
        double control = Lfm3LoraFixture.Worst(reference, CudaRows(rig.Cuda, ad, ids, Decode)).RelL2;
        var mutant = (CudaLfm3TransformerModel.LoraMutantCuda)mutantId;
        rig.Cuda.LoraMutCuda = mutant;
        double deviation = Lfm3LoraFixture.Worst(reference, CudaRows(rig.Cuda, ad, ids, Decode)).RelL2;
        _out.WriteLine($"mutant {mutant}: relL2 vs the CPU runtime reference {deviation:E3} (correct host {control:E3}; bound {RelBound:E1})");
        Assert.True(control < RelBound, $"control failed: the correct host deviates {control:E3}");
        Assert.True(deviation > 10 * RelBound, $"mutant {mutant} was NOT caught: relL2 {deviation:E3}");
    }

    /// <summary>Restoring from a disposed conv-state checkpoint throws instead of reading freed device memory; disposing twice is harmless; a live checkpoint still restores.</summary>
    [SkippableFact]
    public void RestoreFromDisposedCheckpoint_Throws()
    {
        Lfm3CudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Lfm3CudaRig(Fixture(), ptx);
        var cp = rig.Cuda.CheckpointRecurrentState();
        Assert.NotNull(cp);
        rig.Cuda.RestoreRecurrentState(cp);   // control: a live checkpoint restores
        ((IDisposable)cp!).Dispose();
        ((IDisposable)cp).Dispose();          // idempotent: no double cuMemFree
        Assert.Throws<ObjectDisposedException>(() => rig.Cuda.RestoreRecurrentState(cp));
    }
}
