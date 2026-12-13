using DotLLM.Core.Configuration;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2292 step 3: the in-place expert MMQ wired into the bucketed MoE body (grouping, row offsets, the shared q8 scratch, one-row experts left on the
/// GEMV), end to end on the synthetic qwen4exp fixtures, every expert resident. Same model, same prompt, one process: the MMQ arm against the widen arm
/// (<see cref="CudaKernels.DisableMoeMmq"/>), whose only difference is the expert arithmetic (q8 vs F16-staged activations). The path counters prove
/// which kernel ran each arm; a decode mutant of the MMQ must move the logits far more than the on/off difference.
/// <list type="bullet">
/// <item>variant 100, the released UD-Q4_K_M mix: IQ4_XS gate/up (K = 256), Q5_K down (K = 512).</item>
/// <item>variant 4, kq256: Q4_K experts.</item>
/// </list>
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpExpertMmqTests(ITestOutputHelper output)
{
    /// <summary>
    /// Mean-row relL2 of the logits between the two arms. Both approximate the same F32 product (activations q8 per 32 vs F16; routed experts and, since
    /// the Q8_0 MMQ, the shared expert), so this is a rounding difference amplified through the layers. The mutant arms must exceed 10x it; the real
    /// accuracy gate is the CPU-oracle comparison (the MMQ arm may not land further from the oracle than the widen arm).
    /// </summary>
    private const double OnOffRelL2 = 2e-2;

    [SkippableTheory]
    [InlineData(CudaQwen4ExpParityTests.RealMixVariant, QuantizationType.IQ4_XS, QuantizationType.Q5_K, 4)]
    [InlineData(4, QuantizationType.Q4_K, QuantizationType.Q4_K, 1)]
    public void ExpertMmq_MatchesTheWidenPath_AndAMutantDoesNot(int variant, QuantizationType gateUp, QuantizationType down, int mutant)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        using var rig = new Q4eCudaRig(CudaQwen4ExpParityTests.Build(variant));
        int V = rig.Config.VocabSize, T = 40;
        var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 23);
        var pos = Enumerable.Range(0, T).ToArray();
        var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var cg);
        bool priorDisable = CudaKernels.DisableMoeMmq;
        try
        {
            var paths0 = CudaMoeFfn.ProjectionSnapshot();
            long ip0 = InPlace(gateUp, down), w0 = Widen(gateUp, down);
            CudaKernels.DisableMoeMmq = false;
            var on = Run(cuda, ids, pos, V, T);
            long ip1 = InPlace(gateUp, down), w1 = Widen(gateUp, down);
            var sOn = CudaMoeFfn.ProjectionSnapshot();
            CudaKernels.DisableMoeMmq = true;
            var off = Run(cuda, ids, pos, V, T);
            long ip2 = InPlace(gateUp, down), w2 = Widen(gateUp, down);
            // The fixtures' shared expert is Q8_0 (the 35B's type): in place in the MMQ arm, widened in the other.
            long shOn = CudaMoeFfn.ProjectionCount(QuantizationType.Q8_0, CudaMoeFfn.ProjectionPath.InPlace, paths0) - CudaMoeFfn.ProjectionCount(QuantizationType.Q8_0, CudaMoeFfn.ProjectionPath.InPlace, sOn);
            long shOnW = CudaMoeFfn.ProjectionCount(QuantizationType.Q8_0, CudaMoeFfn.ProjectionPath.Widen, paths0) - CudaMoeFfn.ProjectionCount(QuantizationType.Q8_0, CudaMoeFfn.ProjectionPath.Widen, sOn);
            long shOffW = CudaMoeFfn.ProjectionCount(QuantizationType.Q8_0, CudaMoeFfn.ProjectionPath.Widen, sOn);
            CudaKernels.DisableMoeMmq = false;
            CudaKernels.TestMoeMmqMutant = mutant;
            float[] bad;
            try { bad = Run(cuda, ids, pos, V, T); }
            finally { CudaKernels.TestMoeMmqMutant = 0; }

            output.WriteLine($"EXPERT-PATHS (this test, MMQ + widen + mutant arms) {CudaMoeFfn.ProjectionSummary(paths0)}");
            output.WriteLine($"on arm: {ip1 - ip0} in-place / {w1 - w0} widen {gateUp}+{down} projections; off arm: {ip2 - ip1} in-place / {w2 - w1} widen");
            Assert.True(ip1 - ip0 > 0, "the MMQ arm ran no in-place expert projection: the MMQ path was not taken");
            Assert.Equal(0L, w1 - w0);
            Assert.True(w2 - w1 > 0, "the widen arm ran no widen projection");
            Assert.Equal(0L, ip2 - ip1);
            output.WriteLine($"shared expert (Q8_0): on arm {shOn} in-place / {shOnW} widen; off arm {shOffW} widen");
            Assert.True(shOn > 0 && shOnW == 0, "the shared expert did not read its Q8_0 blocks in place in the MMQ arm");
            Assert.True(shOffW > 0, "the shared expert did not take the widen path in the off arm");

            // Mean over rows: both arms approximate the same product, and one near-tie row whose routing flips owns any max-over-rows figure (#2311).
            double onOff = MeanRelL2(on, off, V, T), mut = MeanRelL2(bad, off, V, T), onOffWorst = WorstRelL2(on, off, V, T);
            var cpu = new float[(long)T * V];
            using (var c = rig.Cpu.Forward(ids, pos, -1)) for (int r = 0; r < T; r++) Q4eCudaRig.Row(c, r).CopyTo(cpu, (long)r * V);
            double onCpu = MeanRelL2(on, cpu, V, T), offCpu = MeanRelL2(off, cpu, V, T);
            output.WriteLine($"variant {variant}: mean-row logits relL2 MMQ vs widen {onOff:E3} (bound {OnOffRelL2:E0}; worst row {onOffWorst:E3}); mutant {mutant} vs widen {mut:E3}; " +
                             $"mean-row relL2 vs the CPU oracle: MMQ {onCpu:E3}, widen {offCpu:E3}");
            // The CPU oracle quantizes activations too (Q8_K / Q8_0 dots), so the MMQ must not land further from it than the widen path by more than noise.
            Assert.True(onCpu < 1.5 * offCpu + 1e-3, $"MMQ is further from the CPU oracle ({onCpu:E3}) than the widen path ({offCpu:E3})");
            Assert.True(onOff < OnOffRelL2, $"MMQ vs widen relL2 {onOff:E3} above {OnOffRelL2:E0}");
            Assert.True(mut > 10 * onOff && mut > OnOffRelL2, $"mutant {mutant} relL2 {mut:E3} not separated from the on/off difference {onOff:E3}");
        }
        finally { CudaKernels.DisableMoeMmq = priorDisable; cuda.Dispose(); cg.Dispose(); }
    }

    private static long InPlace(QuantizationType a, QuantizationType b)
        => CudaMoeFfn.ProjectionCount(a, CudaMoeFfn.ProjectionPath.InPlace) + (a == b ? 0 : CudaMoeFfn.ProjectionCount(b, CudaMoeFfn.ProjectionPath.InPlace));

    private static long Widen(QuantizationType a, QuantizationType b)
        => CudaMoeFfn.ProjectionCount(a, CudaMoeFfn.ProjectionPath.Widen) + (a == b ? 0 : CudaMoeFfn.ProjectionCount(b, CudaMoeFfn.ProjectionPath.Widen));

    private static float[] Run(CudaQwen3MoeHybridTransformerModel cuda, int[] ids, int[] pos, int V, int T)
    {
        var kv = cuda.CreateKvCache(T + 8);
        var all = new float[(long)T * V];
        using var g = cuda.Forward(ids, pos, -1, kv);
        for (int r = 0; r < T; r++) Q4eCudaRig.Row(g, r).CopyTo(all, (long)r * V);
        return all;
    }

    private static double MeanRelL2(float[] a, float[] b, int V, int T)
    {
        double sum = 0;
        for (int r = 0; r < T; r++)
        {
            double num = 0, den = 0;
            for (int i = 0; i < V; i++) { double d = a[(long)r * V + i] - b[(long)r * V + i]; num += d * d; den += (double)b[(long)r * V + i] * b[(long)r * V + i]; }
            sum += Math.Sqrt(num / Math.Max(den, 1e-30));
        }
        return sum / T;
    }

    private static double WorstRelL2(float[] a, float[] b, int V, int T)
    {
        double worst = 0;
        for (int r = 0; r < T; r++)
        {
            double num = 0, den = 0;
            for (int i = 0; i < V; i++) { double d = a[(long)r * V + i] - b[(long)r * V + i]; num += d * d; den += (double)b[(long)r * V + i] * b[(long)r * V + i]; }
            worst = Math.Max(worst, Math.Sqrt(num / Math.Max(den, 1e-30)));
        }
        return worst;
    }
}
