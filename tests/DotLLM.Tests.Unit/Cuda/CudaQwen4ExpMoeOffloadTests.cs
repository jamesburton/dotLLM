using DotLLM.Cuda;
using DotLLM.Core.Moe;
using DotLLM.Cuda.Architectures;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2184: routed experts on the CPU leg for the CUDA Qwen4-Exp host (<c>--cpu-moe</c> / <c>--n-cpu-moe</c>). A CPU-expert layer reads its banks from the
/// mmap'd GGUF with the CPU model's own expert kernels; the router, shared expert and everything else stay on the device. Checked against the CPU oracle
/// and against the same model with every expert resident, with the multi-token GPU streaming leg (#1202) on and off, on the released UD-Q4_K_M weight
/// mix (IQ4_XS / Q5_K experts) and an F32 fixture.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpMoeOffloadTests(ITestOutputHelper output)
{
    // Against the CPU oracle the bounds are the parity suite's (the CPU leg adds the base paths' activation-quantization difference). Against the same
    // model with every expert resident only the expert arithmetic differs. Measured on the RTX 3060 (2026-12-05, edcd4e440): kq256 (Q4_K banks) relL2 3.6e-3 .. 4.2e-3 (bound 1e-2);
    // the released UD-Q4_K_M mix (IQ4_XS gate+up) 4.1e-2 .. 4.2e-2, because the CPU IQ4_XS kernel and the device one round differently (bound 8e-2).
    // Quantized fixtures only: the CPU leg refuses F32 banks by name (F32Banks_OnTheCpuLeg_AreRefusedByName), so there is no F32 arm to bound.
    private const double QuantRelL2 = 8e-2, QuantKl = 1e-2, ResidentRelL2 = 1e-2, ResidentRelL2Mix = 8e-2;

    public static IEnumerable<object[]> Cases()
    {
        foreach (int variant in new[] { 4, CudaQwen4ExpParityTests.RealMixVariant })   // kq256-kquant (Q4_K banks) and the UD-Q4_K_M mix
            foreach (int cpuLayers in new[] { 2, MoeOffloadOptions.AllLayers })
                foreach (bool stream in new[] { true, false })
                    yield return [variant, cpuLayers, stream];
    }

    /// <summary>
    /// #2311: rows whose CPU-oracle expert selection is a near-tie at any MoE layer (k-th minus (k+1)-th router logit below this) are set aside before
    /// the bounds are applied, because any backend's rounding can flip such a selection and one flipped row then owns the max-over-rows metrics. Measured
    /// (ZLUDA 2026-12-09, same rows on the 3060): the router logits of one row differ by up to 2.3e-2 between the four arms (resident / CPU-expert leg x
    /// device / host n-gram branch); the flips seen had oracle margins 2.4e-2 (variant 4 row 14, layer 3) and 1.7e-3 (variant 100 row 8). At 3e-2 the gate
    /// sets aside 6 of 41 rows (variant 4) and 10 of 41 (variant 100), keeps every row with margin >= 3.2e-2, and refuses to drop more than a quarter.
    /// </summary>
    internal const float TieMargin = 3e-2f;

    /// <summary>
    /// #2311: variant 4's KL vs the CPU oracle over the non-tie rows, the pre-#2289 level (2.5e-4 over all rows). Measured on the non-tie rows: 1.8e-4 .. 2.0e-4 on the RTX 3060, 1.7e-4 .. 1.8e-4
    /// on ZLUDA; a single flipped row is 6.9e-4 .. 7.3e-4. The device n-gram mutant (wrong hash multiplier) reaches 2.4e-1.
    /// </summary>
    private const double KqKlNonTie = 2.5e-4;

    /// <summary>Prefill then 4 decode steps with the first <paramref name="cpuLayers"/> layers' experts on the CPU: matches the CPU oracle and the all-resident CUDA model.</summary>
    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void CpuExpertLayers_MatchCpuOracle_AndResident(int variant, int cpuLayers, bool stream)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var m = Measure(ptx, variant, cpuLayers, stream);
        Assert.True(m.Computed > 0, "the CPU leg computed no experts: the layers were not offloaded");
        // stream=true must really have streamed experts to the GPU (the forced split sends half of each layer's experts there); stream=false must not.
        if (stream) Assert.True(m.Streamed > 0, "the GPU streaming leg moved no experts with streaming on");
        else Assert.Equal(0, m.Streamed);
        AssertWithinBounds(variant, m);
    }

    /// <summary>#2270: with a frozen or fixed split the same prompt twice in one process gives bit-identical logits (frozen: once calibrated, i.e. from the second run on).</summary>
    [SkippableTheory]
    [InlineData(4, 2)]
    [InlineData(CudaQwen4ExpParityTests.RealMixVariant, 2)]
    [InlineData(4, 1)]
    [InlineData(CudaQwen4ExpParityTests.RealMixVariant, 1)]
    public void DeterministicSplit_RepeatedPromptsGiveBitIdenticalLogits(int variant, int modeId)
    {
        var mode = (MoeSplitMode)modeId;   // 1 frozen, 2 fixed
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var prior = MoeSplitCostModel.ModeByDefault;
        MoeSplitCostModel.ModeByDefault = mode;
        try
        {
            using var rig = new Q4eCudaRig(CudaQwen4ExpParityTests.Build(variant));
            int V = rig.Config.VocabSize, T = 37;
            var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 11);
            var pos = Enumerable.Range(0, T).ToArray();
            var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var cg, new MoeOffloadOptions { CpuMoeLayers = MoeOffloadOptions.AllLayers, CpuThreads = 4 });
            try
            {
                var first = Concat(cuda, ids, pos, V, T);     // the calibration run under frozen
                var a = Concat(cuda, ids, pos, V, T); var b = Concat(cuda, ids, pos, V, T);
                int diff = 0; for (int i = 0; i < a.Length; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i])) diff++;
                Assert.True(diff == 0, $"{mode}: {diff} of {a.Length} logits differ between two runs of the same prompt in one process");
                if (mode == MoeSplitMode.Fixed)
                {
                    int d0 = 0; for (int i = 0; i < a.Length; i++) if (BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(first[i])) d0++;
                    Assert.True(d0 == 0, $"fixed: {d0} logits differ between the first and second run");
                }
            }
            finally { cuda.Dispose(); cg.Dispose(); }
        }
        finally { MoeSplitCostModel.ModeByDefault = prior; }
    }

    private static float[] Concat(CudaQwen3MoeHybridTransformerModel cuda, int[] ids, int[] pos, int V, int T)
    {
        var kv = cuda.CreateKvCache(pos[^1] + 8);
        var all = new List<float>();
        using (var g = cuda.Forward(ids, pos, -1, kv)) for (int r = 0; r < T; r++) all.AddRange(Q4eCudaRig.Row(g, r));
        for (int s = 0; s < 3; s++) using (var g = cuda.Forward([(s * 5 + 1) % V], [T + s], -1, kv)) all.AddRange(Q4eCudaRig.Row(g, 0));
        return all.ToArray();
    }

    /// <summary>
    /// #2311 negative control: the tie exclusion must not hide a real device-PLE defect. A wrong n-gram hash multiplier (PLE device mutant 2) on the
    /// device branch trips the gate on the non-tie rows.
    /// </summary>
    [SkippableFact]
    public void CpuExpertLayers_DevicePleMutant_TripsTheGate()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        bool priorEnabled = CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled; int priorMutant = CudaQwen3MoeHybridTransformerModel.PleDeviceMutant;
        CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = true; CudaQwen3MoeHybridTransformerModel.PleDeviceMutant = 2;
        try
        {
            var m = Measure(ptx, 4, MoeOffloadOptions.AllLayers, stream: false);
            Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertWithinBounds(4, m));
        }
        finally { CudaQwen3MoeHybridTransformerModel.PleDeviceEnabled = priorEnabled; CudaQwen3MoeHybridTransformerModel.PleDeviceMutant = priorMutant; }
    }

    private sealed record OffloadMeasure(double RelCpu, double KlCpu, double RelRes, int Excluded, int Rows, long Computed, long Streamed);

    private void AssertWithinBounds(int variant, OffloadMeasure m)
    {
        Assert.True(m.Excluded * 4 <= m.Rows, $"the near-tie exclusion dropped {m.Excluded} of {m.Rows} rows; the gate would no longer cover the model");
        double kl = variant == CudaQwen4ExpParityTests.RealMixVariant ? QuantKl : KqKlNonTie;
        Assert.True(m.RelCpu < QuantRelL2 && m.KlCpu < kl, $"CPU-expert layers diverge from the CPU oracle: relL2 {m.RelCpu:E3}, KL {m.KlCpu:E3}");
        Assert.True(m.RelRes < (variant == CudaQwen4ExpParityTests.RealMixVariant ? ResidentRelL2Mix : ResidentRelL2), $"CPU-expert layers diverge from the resident CUDA model: relL2 {m.RelRes:E3}");
    }

    private OffloadMeasure Measure(string ptx, int variant, int cpuLayers, bool stream, Func<int, bool[]>? mask = null)
    {
        bool saved = CudaTransformerModelStreamSwitch.Get();
        CudaTransformerModelStreamSwitch.Set(stream);
        if (stream)
        {
            // Force both legs: on a fixture this small the cost model keeps every expert on the CPU, which would leave the streaming leg unexercised.
            DotLLM.Cuda.CudaMoeExpertStream.TestWaveExperts = 2;
            if (mask is null) DotLLM.Cuda.CudaMoeExpertStream.TestSplit = experts => experts / 2;
            else DotLLM.Cuda.CudaMoeExpertStream.TestMask = mask;   // #2292: a GPU set that is not an id prefix
        }
        try
        {
            using var rig = new Q4eCudaRig(CudaQwen4ExpParityTests.Build(variant));
            int V = rig.Config.VocabSize, T = 37;
            var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 11);
            var pos = Enumerable.Range(0, T).ToArray();
            var cpuRows = new List<float[]>();
            // Each row's smallest top-k router margin over the MoE layers of the CPU oracle (#2311).
            var margin = new List<float>();
            float[]? pending = null;
            DotLLM.Models.Architectures.Qwen4ExpTransformerModel.RoutingMarginTrace = (_, mg) =>
            {
                if (pending is null) pending = (float[])mg.Clone();
                else for (int i = 0; i < mg.Length; i++) pending[i] = Math.Min(pending[i], mg[i]);
            };
            try
            {
                using (var c = rig.Cpu.Forward(ids, pos, -1)) for (int r = 0; r < T; r++) cpuRows.Add(Q4eCudaRig.Row(c, r));
                margin.AddRange(pending!); pending = null;
                for (int s = 0; s < 4; s++)
                {
                    using (var c = rig.Cpu.Forward([(s * 5 + 1) % V], [T + s], -1)) cpuRows.Add(Q4eCudaRig.Row(c, 0));
                    margin.AddRange(pending!); pending = null;
                }
            }
            finally { DotLLM.Models.Architectures.Qwen4ExpTransformerModel.RoutingMarginTrace = null; }
            Assert.Equal(cpuRows.Count, margin.Count);

            List<float[]> Run(MoeOffloadOptions? offload, out long computed, out long streamed)
            {
                var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var cg, offload);
                try
                {
                    var kv = cuda.CreateKvCache(rig.Config.MaxSequenceLength);
                    var rows = new List<float[]>();
                    using (var g = cuda.Forward(ids, pos, -1, kv)) for (int r = 0; r < T; r++) rows.Add(Q4eCudaRig.Row(g, r));
                    for (int s = 0; s < 4; s++) using (var g = cuda.Forward([(s * 5 + 1) % V], [T + s], -1, kv)) rows.Add(Q4eCudaRig.Row(g, 0));
                    computed = cuda.CpuMoeExpertsComputed; streamed = cuda.CpuMoeExpertsStreamed;
                    output.WriteLine($"  layers on CPU {cuda.CpuMoeLayers}; {cuda.MoeOffloadSummary}");
                    return rows;
                }
                finally { cuda.Dispose(); cg.Dispose(); }
            }

            var resident = Run(null, out _, out _);
            var offloaded = Run(new MoeOffloadOptions { CpuMoeLayers = cpuLayers, CpuThreads = 4 }, out long computed, out long streamed);
            double relCpu = 0, klCpu = 0, relRes = 0, tieRel = 0, tieKl = 0;
            int excluded = 0;
            for (int r = 0; r < cpuRows.Count; r++)
            {
                var (a, b, _) = VulkanQwen4ExpParityTests.Compare(cpuRows[r], offloaded[r]);
                double rr = VulkanQwen4ExpParityTests.Compare(resident[r], offloaded[r]).RelL2;
                if (margin[r] < TieMargin) { excluded++; tieRel = Math.Max(tieRel, rr); tieKl = Math.Max(tieKl, b); continue; }
                relCpu = Math.Max(relCpu, a); klCpu = Math.Max(klCpu, b);
                relRes = Math.Max(relRes, rr);
            }
            output.WriteLine($"variant {variant}, CPU layers {(cpuLayers == MoeOffloadOptions.AllLayers ? "all" : cpuLayers.ToString())}, stream {stream}: " +
                             $"vs CPU oracle worst relL2 {relCpu:E3} KL {klCpu:E3}; vs resident CUDA relL2 {relRes:E3}; CPU-leg experts {computed}, streamed {streamed}");
            output.WriteLine($"  near-tie rows (oracle top-k margin < {TieMargin:E1}) set aside: {excluded} of {cpuRows.Count} " +
                             $"[{string.Join(" ", Enumerable.Range(0, cpuRows.Count).Where(r => margin[r] < TieMargin).Select(r => $"{r}:{margin[r]:E1}"))}]; " +
                             $"their worst KL vs CPU {tieKl:E3}, relL2 vs resident {tieRel:E3}; smallest kept margin {Enumerable.Range(0, cpuRows.Count).Where(r => margin[r] >= TieMargin).Select(r => margin[r]).DefaultIfEmpty(float.NaN).Min():E2}");
            return new OffloadMeasure(relCpu, klCpu, relRes, excluded, cpuRows.Count, computed, streamed);
        }
        finally
        {
            CudaTransformerModelStreamSwitch.Set(saved);
            DotLLM.Cuda.CudaMoeExpertStream.TestWaveExperts = null;
            DotLLM.Cuda.CudaMoeExpertStream.TestSplit = null;
            DotLLM.Cuda.CudaMoeExpertStream.TestMask = null;
        }
    }

    /// <summary>#2292: every third expert (ids 1, 4, 7, ...) on the GPU: not an id prefix, and no two GPU ids consecutive, so every wave copies expert by expert.</summary>
    private static bool[] EveryThird(int experts) => Enumerable.Range(0, experts).Select(e => e % 3 == 1).ToArray();

    /// <summary>
    /// #2292: a GPU expert set that is a mask, not an id prefix (the rows order's general case), streamed in waves over the compacted ids while the CPU leg
    /// computes the complement: same bounds against the CPU oracle and the all-resident model as the prefix split. Needs page-locking, or
    /// <c>DOTLLM_CUDA_MOE_STREAM_PAGEABLE=1</c> (ZLUDA: synchronous copies, correctness only).
    /// </summary>
    [SkippableTheory]
    [InlineData(4, 2)]
    [InlineData(CudaQwen4ExpParityTests.RealMixVariant, 2)]
    [InlineData(4, MoeOffloadOptions.AllLayers)]
    public void MaskedSplit_MatchesCpuOracle_AndResident(int variant, int cpuLayers)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        long nonPrefix0 = CudaMoeExpertStream.MaskNonPrefixCalls;
        var m = Measure(ptx, variant, cpuLayers, stream: true, mask: EveryThird);
        long nonPrefix = CudaMoeExpertStream.MaskNonPrefixCalls - nonPrefix0;
        output.WriteLine($"MASK split calls with a non-prefix GPU set: {nonPrefix}");
        Skip.If(m.Streamed == 0, "no expert was streamed (page-locking unavailable: set DOTLLM_CUDA_MOE_STREAM_PAGEABLE=1 on ZLUDA)");
        Assert.True(m.Computed > 0, "the CPU leg computed no experts");
        Assert.True(nonPrefix > 0, "no split layer call had a non-prefix GPU set: the mask path was not exercised");
        AssertWithinBounds(variant, m);
    }

    /// <summary>
    /// #2292 negative controls for the mask split, each on the masked run above: (1) the CPU leg ignores the mask and recomputes the GPU's experts
    /// (double count); (2) a copied wave points each expert at its neighbour's slot position; (3) the bucketing takes the experts the mask gives to
    /// the CPU instead of the GPU's. All three must trip the bounds. (4) the plan leaves prefetched experts without rows out of the GPU ids, which cannot change
    /// a result, only whether a prefetched wave is reused, so it is judged by the reuse counter; (5) the prefetch-reuse End check is removed: judged by the bounds
    /// when the fixture ever presents a wave that starts right and ends elsewhere, and a stated skip when it never does.
    /// </summary>
    // One fact per mutant (not a theory): a mutant that feeds the kernels wrong row maps can leave the CUDA context in an error state, and each must be
    // runnable on its own by name (a filter on a theory's display name is unreliable).
    [SkippableFact] public void MaskedSplit_Mutant1_CpuLegIgnoresMask_TripsTheGate() => MaskedSplitMutant(1);
    [SkippableFact] public void MaskedSplit_Mutant2_WaveSlotPositions_TripsTheGate() => MaskedSplitMutant(2);
    // Mutant 3 flips the bucket mask polarity, so a kernel indexes the wrong expert ranges: on the RTX 3060 it dies with CUDA error 700 (illegal memory access), which poisons
    // the process's CUDA context for every later test. A crash is a kill, but run it ALONE (DOTLLM_CUDA_POISONING_MUTANTS=1, filter this test by name).
    [SkippableFact]
    public void MaskedSplit_Mutant3_BucketPolarity_TripsTheGate()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_CUDA_POISONING_MUTANTS") == "1", "crashes the CUDA context (illegal address): run alone with DOTLLM_CUDA_POISONING_MUTANTS=1");
        try { MaskedSplitMutant(3); }
        catch (DotLLM.Cuda.Interop.CudaException e) { output.WriteLine($"MASK mutant 3 killed by a device fault: {e.Message}"); }
    }
    [SkippableFact] public void MaskedSplit_Mutant4_PrefetchedIdsDropped_ReducesPrefetchReuse() => MaskedSplitMutant(4);
    [SkippableFact] public void MaskedSplit_Mutant5_WaveEndCheckRemoved_TripsTheGateWhenExercised() => MaskedSplitMutant(5);

    private void MaskedSplitMutant(int mutant)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        long reuse0 = CudaMoeExpertStream.PrefetchReuseCalls, mismatch0 = CudaMoeExpertStream.WaveEndMismatches;
        long cleanReuse = 0, cleanMismatch = 0;
        if (mutant >= 4)
        {
            var clean = Measure(ptx, 4, MoeOffloadOptions.AllLayers, stream: true, mask: EveryThird);
            Skip.If(clean.Streamed == 0, "no expert was streamed (set DOTLLM_CUDA_MOE_STREAM_PAGEABLE=1 on ZLUDA)");
            cleanReuse = CudaMoeExpertStream.PrefetchReuseCalls - reuse0; cleanMismatch = CudaMoeExpertStream.WaveEndMismatches - mismatch0;
            output.WriteLine($"MASK clean run: {cleanReuse} prefetched waves reused, {cleanMismatch} End mismatches");
            Skip.If(cleanReuse == 0, "the Qwen4Exp host never passes nextHostLayer, so it never prefetches and never reuses a wave (#2531: measured 0 on the real Qwen4-35B too); mutants 4 and 5 are killed on the generic host in CudaFlintCpuMoeTests.MaskedSplit_PrefetchReuse_*");
            reuse0 = CudaMoeExpertStream.PrefetchReuseCalls;
        }
        CudaMoeHostExperts.TestMaskMutant = mutant == 1;
        CudaMoeExpertStream.TestWavePositionMutant = mutant == 2;
        CudaMoeFfn.TestBucketPolarityMutant = mutant == 3;
        CudaMoeExpertStream.TestPrefetchedIdsMutant = mutant == 4;
        CudaMoeExpertStream.TestWaveEndMutant = mutant == 5;
        try
        {
            var m = Measure(ptx, 4, mutant >= 4 ? MoeOffloadOptions.AllLayers : 2, stream: true, mask: EveryThird);
            Skip.If(m.Streamed == 0, "no expert was streamed (set DOTLLM_CUDA_MOE_STREAM_PAGEABLE=1 on ZLUDA)");
            output.WriteLine($"MASK mutant {mutant}: relL2 vs CPU {m.RelCpu:E3}, KL {m.KlCpu:E3}, vs resident {m.RelRes:E3}");
            if (mutant == 4)
            {
                long mutReuse = CudaMoeExpertStream.PrefetchReuseCalls - reuse0;
                output.WriteLine($"MASK mutant 4: {mutReuse} prefetched waves reused (clean {cleanReuse})");
                Assert.True(mutReuse < cleanReuse, $"leaving prefetched experts out of the GPU ids did not reduce prefetch reuse ({mutReuse} vs {cleanReuse})");
            }
            else if (mutant == 5)
            {
                Skip.If(cleanMismatch == 0, "no prefetched wave ever started right and ended elsewhere in this fixture, so removing the End check changes nothing here (surviving mutant, see the PR)");
                Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertWithinBounds(4, m));
            }
            else Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertWithinBounds(4, m));
        }
        finally
        {
            CudaMoeHostExperts.TestMaskMutant = false; CudaMoeExpertStream.TestWavePositionMutant = false; CudaMoeFfn.TestBucketPolarityMutant = false;
            CudaMoeExpertStream.TestPrefetchedIdsMutant = false; CudaMoeExpertStream.TestWaveEndMutant = false;
        }
    }

    /// <summary>Per-stage decode time on a K-quant fixture, all experts resident and on the CPU leg (split-submit; for the perf campaign, no gate).</summary>
    [SkippableFact]
    public void StageProfile_Synthetic_IsReported()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var geo = Qwen4ExpRandomGguf.KQuant256 with { Budget = 16, Context = 512, Layers = 8 };
        using var rig = new Q4eCudaRig(Qwen4ExpRandomGguf.Build(geo, Q4eQuant.KQuant));
        foreach (var offload in new MoeOffloadOptions?[] { null, new MoeOffloadOptions { CpuMoeLayers = MoeOffloadOptions.AllLayers, CpuThreads = 4 } })
        {
            var model = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var gf, offload);
            using var cg = new CudaWithGguf(model, gf);
            var cuda = cg.Model;
            var kv = cuda.CreateKvCache(rig.Config.MaxSequenceLength);
            int T = 160, V = rig.Config.VocabSize;
            using (cuda.Forward(VulkanQwen4ExpParityTests.Ids(T, V, seed: 5), Enumerable.Range(0, T).ToArray(), -1, kv)) { }
            for (int w = 0; w < 4; w++) using (cuda.Forward([w % V], [T + w], -1, kv)) { }
            var sw = System.Diagnostics.Stopwatch.StartNew();
            for (int s = 0; s < 16; s++) using (cuda.Forward([(s * 3) % V], [T + 4 + s], -1, kv)) { }
            double plain = sw.Elapsed.TotalMilliseconds / 16;
            var prof = new Dictionary<string, double>();
            cuda.Q4StageProfile = prof;
            for (int s = 0; s < 8; s++) using (cuda.Forward([(s * 7) % V], [T + 20 + s], -1, kv)) { }
            cuda.Q4StageProfile = null;
            output.WriteLine($"[{(offload is null ? "resident" : "CPU leg, all layers")}] plain decode {plain:F2} ms/token; split-submit stages (ms/token):");
            foreach (var (k, v) in prof.OrderByDescending(p => p.Value)) output.WriteLine($"  {k,-12} {v / 8,8:F3}");
            Assert.NotEmpty(prof);
        }
    }

    /// <summary>F32 routed banks (synthetic checkpoints only) cannot go to the CPU leg: refused by name before any upload.</summary>
    [SkippableFact]
    public void F32Banks_OnTheCpuLeg_AreRefusedByName()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(CudaQwen4ExpParityTests.Build(0));
        var ex = Assert.Throws<NotSupportedException>(() =>
        {
            DotLLM.Models.Gguf.GgufFile? g = null;
            try
            {
                using var m = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out g, new MoeOffloadOptions { CpuMoeLayers = 1 });
            }
            finally { g?.Dispose(); }   // after the model (or its failed load)
        });
        output.WriteLine(ex.Message);
        Assert.Contains("ffn_", ex.Message);
    }

    /// <summary>The planner keeps every expert resident when the model fits (auto), and an explicit layer count is honoured.</summary>
    [SkippableFact]
    public void Auto_KeepsASmallModelResident_ExplicitCountIsHonoured()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(CudaQwen4ExpParityTests.Build(CudaQwen4ExpParityTests.RealMixVariant));
        using (var g1 = new CudaWithGguf(Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var f1, MoeOffloadOptions.Default), f1))
        {
            var auto = g1.Model;
            output.WriteLine($"auto: {auto.MoeOffloadSummary}");
            Assert.Equal(0, auto.CpuMoeLayers);
        }
        using (var g2 = new CudaWithGguf(Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var f2, new MoeOffloadOptions { CpuMoeLayers = 2 }), f2))
        {
            var two = g2.Model;
            output.WriteLine($"explicit 2: {two.MoeOffloadSummary}");
            Assert.Equal(2, two.CpuMoeLayers);
        }
    }
}

/// <summary>A CUDA model with the GgufFile it reads: disposes the model first, then the file.</summary>
internal sealed class CudaWithGguf(DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel model, DotLLM.Models.Gguf.GgufFile gguf) : IDisposable
{
    public DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel Model => model;
    public void Dispose() { model.Dispose(); gguf.Dispose(); }
}

/// <summary>Reads and sets the internal GPU-streaming switch of the CPU expert leg (<c>DOTLLM_CUDA_MOE_STREAM</c>) for a test arm.</summary>
internal static class CudaTransformerModelStreamSwitch
{
    public static bool Get() => DotLLM.Cuda.CudaTransformerModel.StreamCpuExperts;
    public static void Set(bool on) => DotLLM.Cuda.CudaTransformerModel.StreamCpuExperts = on;
}
