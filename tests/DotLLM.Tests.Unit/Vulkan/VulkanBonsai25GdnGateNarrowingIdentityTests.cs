using DotLLM.Core.Models;
using DotLLM.Models.Architectures;
using DotLLM.Core.Tensors;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Integration.Fixtures;
using DotLLM.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// #2082 on the real file: Bonsai 2.5 27B declares its 96 <c>ssm_alpha</c>/<c>ssm_beta</c> gates F32 although every value is exactly BF16. In every narrowing
/// mode (off, forced host narrowing, the Auto default that narrows a DirectStorage-loaded gate on the device) the prefill logits must be BITWISE identical to the
/// F32-gate run and the greedy decode must match; the byte accounting of each tier is asserted separately. Skips when the file (<c>DOTLLM_BONSAI_PQ2_0_GGUF</c> or the HF cache) is absent.
/// </summary>
[Trait("Category", "GPU")]
[Collection("VulkanKernels")]
public sealed class VulkanBonsai25GdnGateNarrowingIdentityTests(ITestOutputHelper output)
{
    private const long GateElements = 96L * 48 * 5120;                  // 96 gates, NVHead 48, hidden 5120 (Bonsai 2.5 27B)
    private const long GateF32Bytes = GateElements * sizeof(float);     // 94,371,840
    private const long GateBf16Bytes = GateElements * 2;                // 47,185,920

    private static readonly int[] Prompt = [.. Enumerable.Range(0, 40).Select(i => 1000 + i * 37 % 5000)];

    private sealed record Arm(
        float[] Logits, long LiveBytes, long AllocatedBytes, long StagedBytes,
        int ImportedCount, int DirectCount, long DirectBytes, int DirectNarrowedCount, long DirectNarrowedBytes, int InexactCount,
        List<float[]> Trace, List<int> Greedy, double LoadMs = 0);

    private static GdnGateNarrowing.Mode ModeOf(string arm) => arm switch { "off" => GdnGateNarrowing.Mode.Off, "force" => GdnGateNarrowing.Mode.Force, _ => GdnGateNarrowing.Mode.Auto };

    private static unsafe float[] Rows(ITensor t, int vocab)
    {
        var all = new float[t.Shape[0] * vocab];
        new ReadOnlySpan<float>((float*)t.DataPointer, all.Length).CopyTo(all);
        return all;
    }

    private static int Argmax(float[] a, int offset, int vocab)
    {
        int best = 0;
        for (int i = 1; i < vocab; i++) if (a[offset + i] > a[offset + best]) best = i;
        return best;
    }

    /// <summary>Loads the model under <paramref name="arm"/> and runs prefill, 12 greedy decode steps (BF16 GEMV), MTP draft steps and a 5-row verify batch.</summary>
    private Arm Run(string path, string arm)
    {
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        var saved = VulkanQwen3MoeHybridWeights.GdnGateNarrowMode;
        VulkanQwen3MoeHybridWeights.GdnGateNarrowMode = ModeOf(arm);
        try
        {
            using var gguf = GgufFile.Open(path);
            var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
            int vocab = config.VocabSize;
            using var device = VulkanDevice.Create();
            VulkanWeightImportPolicy.Reset();
            long loadStart = System.Diagnostics.Stopwatch.GetTimestamp();
            using var model = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spvDir);
            double loadMs = System.Diagnostics.Stopwatch.GetElapsedTime(loadStart).TotalMilliseconds;
            long live = device.TotalLiveBytes();
            long allocated = model.Weights.AllocatedBytes;
            var counters = (VulkanWeightImportPolicy.StagedBytes, VulkanWeightImportPolicy.ImportedTensorCount, VulkanWeightImportPolicy.DirectTensorCount,
                VulkanWeightImportPolicy.DirectBytes, VulkanWeightImportPolicy.DirectNarrowedCount, VulkanWeightImportPolicy.DirectNarrowedBytes,
                VulkanWeightImportPolicy.DirectNarrowInexactCount);

            var trace = new List<float[]>();
            var greedy = new List<int>();
            using var gdn = model.CreateGdnStateCache();
            var kv = model.CreateKvCache(Prompt.Length + 64);
            using var mtp = model.CreateMtpState();
            try
            {
                Assert.True(model.TrySetAllRowLogitsLimit(16));
                int[] pos = [.. Enumerable.Range(0, Prompt.Length)];
                float[] last;
                using (ITensor logits = model.Forward(Prompt, pos, -1, kv, gdn, mtp)) { last = Rows(logits, vocab); }
                trace.Add(last);
                int next = Argmax(last, (last.Length / vocab - 1) * vocab, vocab);
                int p = Prompt.Length;
                for (int i = 0; i < 12; i++)
                {
                    greedy.Add(next);
                    if (mtp is not null)
                        using (ITensor d = model.ForwardMtp(mtp, next, p)) trace.Add(Rows(d, vocab));
                    using ITensor step = model.Forward([next], [p], -1, kv, gdn, mtp);
                    last = Rows(step, vocab);
                    trace.Add(last);
                    next = Argmax(last, 0, vocab);
                    p++;
                }
                // 2..16-row verify batch (multi-column BF16 GEMV route), all-row logits
                int[] verify = [next, 11, 22, 33, 44];
                int[] vpos = [.. Enumerable.Range(p, verify.Length)];
                using ITensor v = model.Forward(verify, vpos, -1, kv, gdn, mtp);
                trace.Add(Rows(v, vocab));
                return new Arm(trace[0], live, allocated, counters.StagedBytes, counters.ImportedTensorCount, counters.DirectTensorCount, counters.DirectBytes,
                    counters.DirectNarrowedCount, counters.DirectNarrowedBytes, counters.DirectNarrowInexactCount, trace, greedy, loadMs);
            }
            finally { (kv as IDisposable)?.Dispose(); }
        }
        finally { VulkanQwen3MoeHybridWeights.GdnGateNarrowMode = saved; }
    }

    /// <summary>
    /// The prefill rows (all-row GEMM route, same kernel for F32 and BF16 gates) must be bit-identical. The n = 1 decode step and the 2..16-row verify batch run
    /// the BF16 GEMV kernels instead of the F32 GEMM for the gates, whose reduction order differs, so those rows are checked for the same greedy ids, the same
    /// per-row argmax and a bound of 0.25 on the largest logit difference (measured 0.0897 on Bonsai 2.5; ULP-level gate differences are amplified by the Q8 activation quantization of the ternary layers, so only the greedy ids and argmax are expected to be exact).
    /// </summary>
    private void AssertEquivalent(Arm a, Arm b, string what)
    {
        Assert.Equal(a.Greedy, b.Greedy);
        Assert.Equal(a.Trace.Count, b.Trace.Count);
        for (int i = 0; i < a.Trace[0].Length; i++)
            Assert.True(BitConverter.SingleToUInt32Bits(a.Trace[0][i]) == BitConverter.SingleToUInt32Bits(b.Trace[0][i]), $"{what}: prefill logit {i}: {a.Trace[0][i]:G9} vs {b.Trace[0][i]:G9}");
        double worst = 0;
        int differing = 0;
        for (int t = 1; t < a.Trace.Count; t++)
        {
            Assert.Equal(a.Trace[t].Length, b.Trace[t].Length);
            const int vocab = 248320;   // Bonsai 2.5 vocabulary
            for (int r = 0; r < a.Trace[t].Length / vocab; r++)
                Assert.Equal(Argmax(a.Trace[t], r * vocab, vocab), Argmax(b.Trace[t], r * vocab, vocab));
            for (int i = 0; i < a.Trace[t].Length; i++)
            {
                double d = Math.Abs((double)a.Trace[t][i] - b.Trace[t][i]);
                if (d != 0) differing++;
                worst = Math.Max(worst, d);
            }
        }
        output.WriteLine($"{what}: decode/draft/verify rows: {differing:N0} logits differ, max |diff| {worst:E3}");
        Assert.True(worst < 0.25, $"{what}: max |diff| {worst:E3}");
    }

    private void Print(string name, Arm a)
        => output.WriteLine($"{name,-6} live {a.LiveBytes,14:N0}  weights {a.AllocatedBytes,14:N0}  staged {a.StagedBytes,14:N0}  imported#{a.ImportedCount}  direct#{a.DirectCount}/{a.DirectBytes:N0}  directNarrowed#{a.DirectNarrowedCount}/{a.DirectNarrowedBytes:N0}  inexact#{a.InexactCount}  load {a.LoadMs:F0} ms");

    private static string? Path_() => KnownTestFixtures.TernaryBonsai27B_Q2_0.Path;

    /// <summary>Forced host narrowing: bit-identical prefill, same greedy decode / verify / MTP draft; the F32 source is counted as staged.</summary>
    [SkippableFact]
    public void ForcedHostNarrowing_SameGreedy_AndAccountedStaged()
    {
        string? path = Path_();
        Skip.If(path is null, "Bonsai 2.5 27B PQ2_0-mtp GGUF not found.");
        var off = Run(path!, "off");
        var force = Run(path!, "force");
        Print("off", off); Print("force", force);
        AssertEquivalent(off, force, "force vs off");
        // With DirectStorage on the off run stages nothing and forced narrowing stages the 96 F32 sources; when everything is staged anyway (import/DirectStorage off) both stage the same bytes.
        if (off.StagedBytes == 0) Assert.True(force.StagedBytes >= GateF32Bytes, $"staged ledger {off.StagedBytes:N0} -> {force.StagedBytes:N0}");
        else Assert.Equal(off.StagedBytes, force.StagedBytes);
        Assert.Equal(GateBf16Bytes - GateF32Bytes, force.AllocatedBytes - off.AllocatedBytes);   // BF16 copy replaces the F32 one in the model's own accounting
    }

    /// <summary>
    /// The default (Auto) against the REAL tier decisions, each asserted on its own (no slab-slack-sensitive total): where DirectStorage takes the gates,
    /// 96 of them are loaded transiently and narrowed on the device (their F32 bytes leave the persistent DirectStorage ledger exactly, the model holds
    /// 47,185,920 B instead of 94,371,840 B); where it does not and nothing aliases them, they are narrowed on the host as staged tensors; where the
    /// host import aliases them, nothing changes. The prefill logits are bit-identical to the F32-gate run; greedy ids, per-row argmax of the MTP draft rows and the verify batch match with a bounded logit difference (see <see cref="AssertEquivalent"/>).
    /// </summary>
    [SkippableFact]
    public void AutoDefault_NarrowsPerTier_SameGreedy()
    {
        string? path = Path_();
        Skip.If(path is null, "Bonsai 2.5 27B PQ2_0-mtp GGUF not found.");
        var off = Run(path!, "off");
        var auto = Run(path!, "auto");
        Print("off", off); Print("auto", auto);
        AssertEquivalent(off, auto, "auto vs off");
        Assert.Equal(0, auto.InexactCount);

        if (auto.DirectNarrowedCount > 0)
        {
            Assert.Equal(96, auto.DirectNarrowedCount);
            Assert.Equal(GateF32Bytes, auto.DirectNarrowedBytes);
            // The gates left the persistent DirectStorage tier exactly:
            Assert.Equal(96, off.DirectCount - auto.DirectCount);
            Assert.Equal(GateF32Bytes, off.DirectBytes - auto.DirectBytes);
            Assert.Equal(off.ImportedCount, auto.ImportedCount);
            Assert.Equal(off.StagedBytes, auto.StagedBytes);          // nothing staged on the host: no bounce
            Assert.Equal(GateF32Bytes - GateBf16Bytes, off.AllocatedBytes - auto.AllocatedBytes);   // model weight bytes: -47,185,920
            // Total live device bytes include whole 128 MiB DirectStorage slabs, so only the no-growth bound is asserted, with 4 KiB for the narrowing kernel's flag buffer (measured: equal plus 384 B; the BF16 gates take the room the F32 ones had in the slabs).
            Assert.True(auto.LiveBytes <= off.LiveBytes + 4096, $"live {off.LiveBytes:N0} -> {auto.LiveBytes:N0}");
        }
        else if (off.ImportedCount > 0)
        {
            Assert.Equal(off.AllocatedBytes, auto.AllocatedBytes);    // aliased: kept, no change
        }
        else
        {
            Assert.Equal(GateF32Bytes - GateBf16Bytes, off.AllocatedBytes - auto.AllocatedBytes);   // staged anyway: narrowed on the host
        }
    }

    /// <summary>Weight-load time, Auto vs Off, alternated (4 rounds each after one warm-up pair) so the file cache and clocks treat both arms alike. Printed, not asserted.</summary>
    [SkippableFact]
    public void LoadTime_AutoVsOff_Alternated()
    {
        string? path = Path_();
        Skip.If(path is null, "Bonsai 2.5 27B PQ2_0-mtp GGUF not found.");
        VulkanMatMulF32KernelTests.SkipIfUnavailable(out string spvDir);
        double Load(GdnGateNarrowing.Mode mode)
        {
            var saved = VulkanQwen3MoeHybridWeights.GdnGateNarrowMode;
            VulkanQwen3MoeHybridWeights.GdnGateNarrowMode = mode;
            try
            {
                using var gguf = GgufFile.Open(path!);
                var config = GgufModelConfigExtractor.Extract(gguf.Metadata);
                using var device = VulkanDevice.Create();
                VulkanWeightImportPolicy.Reset();
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                using var model = VulkanQwen3HybridDenseTransformerModel.BuildFromGguf(device, gguf, config, spvDir);
                return System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
            }
            finally { VulkanQwen3MoeHybridWeights.GdnGateNarrowMode = saved; }
        }
        Load(GdnGateNarrowing.Mode.Off); Load(GdnGateNarrowing.Mode.Auto);   // warm-up
        var off = new List<double>(); var auto = new List<double>();
        for (int i = 0; i < 4; i++) { off.Add(Load(GdnGateNarrowing.Mode.Off)); auto.Add(Load(GdnGateNarrowing.Mode.Auto)); }
        double Med(List<double> l) { var c = l.OrderBy(x => x).ToList(); return (c[1] + c[2]) / 2; }
        output.WriteLine($"load ms off: {string.Join(", ", off.Select(x => x.ToString("F0")))} (median {Med(off):F0}); auto: {string.Join(", ", auto.Select(x => x.ToString("F0")))} (median {Med(auto):F0}); auto/off {Med(auto) / Med(off):F3}");
    }
}
