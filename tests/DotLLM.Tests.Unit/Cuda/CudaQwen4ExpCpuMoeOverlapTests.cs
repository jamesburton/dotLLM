using DotLLM.Core.Moe;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using DotLLM.Tests.Unit.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2292: the CPU expert leg of a split layer runs on its own thread while the host submits the GPU expert waves. The CPU and GPU expert sets are disjoint and
/// summed by one add after both, so the result must be bit-identical to the serial order. Each arm uses a forced split (both legs real) and compares raw
/// logits bit for bit. The serial-vs-serial arm is the control (it must also be bit-identical, otherwise the instrument sees run-to-run noise); the two mutants
/// (a join that does not wait, a join that drops the CPU part) must NOT be identical, which shows the comparison can fail.
/// </summary>
[Trait("Category", "GPU")]
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpCpuMoeOverlapTests(ITestOutputHelper output)
{
    private static List<float[]> Run(Q4eCudaRig rig, string ptx, bool overlap, CudaMoeHostExperts.OverlapMutant mutant, int legDelayMs)
    {
        bool savedOverlap = CudaMoeHostExperts.OverlapEnabled;
        CudaMoeHostExperts.OverlapEnabled = overlap;
        CudaMoeHostExperts.TestOverlapMutant = mutant;
        CudaMoeHostExperts.TestLegDelayMs = legDelayMs;
        try
        {
            var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var gguf,
                new MoeOffloadOptions { CpuMoeLayers = MoeOffloadOptions.AllLayers, CpuThreads = 4 });
            try
            {
                int V = rig.Config.VocabSize, T = 37;
                var ids = VulkanQwen4ExpParityTests.Ids(T, V, seed: 11);
                var kv = cuda.CreateKvCache(rig.Config.MaxSequenceLength);
                var rows = new List<float[]>();
                using (var g = cuda.Forward(ids, Enumerable.Range(0, T).ToArray(), -1, kv)) for (int r = 0; r < T; r++) rows.Add(Q4eCudaRig.Row(g, r));
                using (var g = cuda.Forward([3 % V], [T], -1, kv)) rows.Add(Q4eCudaRig.Row(g, 0));
                Assert.True(cuda.CpuMoeExpertsComputed > 0, "the CPU leg computed no experts");
                Assert.True(cuda.CpuMoeExpertsStreamed > 0, "the GPU streaming leg moved no experts: the split was not exercised");
                return rows;
            }
            finally { cuda.Dispose(); gguf.Dispose(); }
        }
        finally
        {
            CudaMoeHostExperts.OverlapEnabled = savedOverlap;
            CudaMoeHostExperts.TestOverlapMutant = CudaMoeHostExperts.OverlapMutant.None;
            CudaMoeHostExperts.TestLegDelayMs = 0;
        }
    }

    private static int DifferingRows(List<float[]> a, List<float[]> b)
    {
        int n = 0;
        for (int r = 0; r < a.Count; r++)
            if (!a[r].AsSpan().SequenceEqual(b[r])) n++;   // float == : -0 vs 0 would compare equal, NaN unequal: both fine for "bit identical or flagged"
        return n;
    }

    private (List<float[]> Serial, Func<bool, CudaMoeHostExperts.OverlapMutant, int, List<float[]>> Arm) Prepare(Q4eCudaRig rig, string ptx)
    {
        CudaMoeExpertStream.TestWaveExperts = 2;
        CudaMoeExpertStream.TestSplit = experts => experts / 2;
        return (Run(rig, ptx, overlap: false, CudaMoeHostExperts.OverlapMutant.None, 0), (o, m, d) => Run(rig, ptx, o, m, d));
    }

    private static void Reset()
    {
        CudaMoeExpertStream.TestWaveExperts = null;
        CudaMoeExpertStream.TestSplit = null;
    }

    /// <summary>One prefill of the offloaded model under a forced split with the given seams; returns the exception (if any) with the trace at the moment it was caught and at the end.</summary>
    private static (Exception? Error, List<string> AtCatch, List<string> Final) Attempt(Q4eCudaRig rig, string ptx,
        CudaMoeHostExperts.OverlapMutant mutant, int legDelayMs, bool legThrow, bool gpuThrow)
    {
        var trace = new System.Collections.Concurrent.ConcurrentQueue<string>();
        CudaMoeHostExperts.TestTrace = trace.Enqueue;
        CudaMoeHostExperts.OverlapEnabled = true;
        CudaMoeHostExperts.TestOverlapMutant = mutant;
        CudaMoeHostExperts.TestLegDelayMs = legDelayMs;
        try
        {
            var cuda = Q4eCudaRig.LoadCuda(rig.FilePath, ptx, CudaQwen4ExpPrecision.Compact, out var gguf,
                new MoeOffloadOptions { CpuMoeLayers = MoeOffloadOptions.AllLayers, CpuThreads = 4 });
            Exception? error = null;
            List<string> atCatch = [];
            try
            {
                int V = rig.Config.VocabSize, T = 37;
                var kv = cuda.CreateKvCache(rig.Config.MaxSequenceLength);
                CudaMoeHostExperts.TestLegThrow = legThrow;
                CudaMoeHostExperts.TestGpuThrow = gpuThrow;
                try
                {
                    using var g = cuda.Forward(VulkanQwen4ExpParityTests.Ids(T, V, seed: 11), Enumerable.Range(0, T).ToArray(), -1, kv);
                }
                catch (Exception e) { error = e; atCatch = [.. trace]; }
            }
            finally
            {
                CudaMoeHostExperts.TestLegThrow = false;
                CudaMoeHostExperts.TestGpuThrow = false;
                cuda.Dispose(); gguf.Dispose();
            }
            return (error, atCatch, [.. trace]);
        }
        finally
        {
            CudaMoeHostExperts.TestTrace = null;
            CudaMoeHostExperts.TestOverlapMutant = CudaMoeHostExperts.OverlapMutant.None;
            CudaMoeHostExperts.TestLegDelayMs = 0;
            CudaMoeHostExperts.OverlapEnabled = true;
        }
    }

    private static bool Chain(Exception? e, string text)
    {
        for (; e is not null; e = e.InnerException) if (e.Message.Contains(text, StringComparison.Ordinal)) return true;
        return false;
    }

    /// <summary>The leg must start before the first GPU wave of every layer: bit-identity cannot tell, so the order is recorded. A leg started after the waves (the serial order) is a mutant that must be caught.</summary>
    [SkippableFact]
    public void Overlap_StartsTheLegBeforeTheFirstWave_AndALateStartIsCaught()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        bool savedStream = CudaTransformerModelStreamSwitch.Get();
        CudaTransformerModelStreamSwitch.Set(true);
        try
        {
            using var rig = new Q4eCudaRig(CudaQwen4ExpParityTests.Build(4));
            var (serial, _) = Prepare(rig, ptx);
            bool InOrder(CudaMoeHostExperts.OverlapMutant m, out int layers, out int identicalDiff)
            {
                var order = new System.Collections.Concurrent.ConcurrentQueue<string>();
                CudaMoeHostExperts.TestTrace = s => { if (s is "begin-compute" or "wave-begin") order.Enqueue(s); };
                try
                {
                    identicalDiff = DifferingRows(serial, Run(rig, ptx, true, m, 0));
                }
                finally { CudaMoeHostExperts.TestTrace = null; }
                var seq = order.ToArray();
                layers = seq.Length / 2;
                for (int i = 0; i + 1 < seq.Length; i += 2)
                    if (seq[i] != "begin-compute" || seq[i + 1] != "wave-begin") return false;
                return seq.Length > 0 && seq.Length % 2 == 0;
            }
            bool real = InOrder(CudaMoeHostExperts.OverlapMutant.None, out int layers, out int diffReal);
            bool late = InOrder(CudaMoeHostExperts.OverlapMutant.BeginAfterWaves, out _, out int diffLate);
            output.WriteLine($"split layer calls {layers}; leg-before-first-wave: real {real}, late-start mutant {late}; rows differing from serial: real {diffReal}, late-start mutant {diffLate}");
            Assert.True(layers > 0, "no split layer ran: the order was not observed");
            Assert.Equal(0, diffReal);
            Assert.True(real, "the CPU leg did not start before the first GPU wave of every split layer");
            Assert.Equal(0, diffLate);   // the mutant is bit-identical: only the recorded order can see it
            Assert.False(late, "a leg started after the waves went unnoticed: the test cannot see a lost overlap");
        }
        finally { Reset(); CudaTransformerModelStreamSwitch.Set(savedStream); }
    }

    /// <summary>A failing leg surfaces from the forward; a failing GPU side still joins the leg (the caller's finally) before the exception leaves; both failing logs the leg error once.</summary>
    [SkippableFact]
    public void Overlap_ExceptionPaths_JoinTheLeg_AndSurfaceTheLegError()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        bool savedStream = CudaTransformerModelStreamSwitch.Get();
        CudaTransformerModelStreamSwitch.Set(true);
        try
        {
            using var rig = new Q4eCudaRig(CudaQwen4ExpParityTests.Build(4));
            Prepare(rig, ptx);
            var N = CudaMoeHostExperts.OverlapMutant.None;

            // 1. The leg throws: the forward fails and carries the leg's exception. Mutant: the join swallows it.
            var legFail = Attempt(rig, ptx, N, 0, legThrow: true, gpuThrow: false);
            var legSwallowed = Attempt(rig, ptx, CudaMoeHostExperts.OverlapMutant.SwallowLegError, 0, legThrow: true, gpuThrow: false);
            output.WriteLine($"leg throws: real -> {legFail.Error?.GetType().Name}; swallow mutant -> {(legSwallowed.Error is null ? "no error" : legSwallowed.Error.GetType().Name)}");
            Assert.True(Chain(legFail.Error, "injected CPU-leg failure"), "the CPU leg's exception did not reach the caller");
            Assert.False(Chain(legSwallowed.Error, "injected CPU-leg failure"), "a swallowed leg error still surfaced: the mutant is inert");

            // 2. The GPU side throws while the leg is still sleeping: the finally must join (leg-end recorded) before the exception is observable. Mutant: no finally.
            var gpuFail = Attempt(rig, ptx, N, 150, legThrow: false, gpuThrow: true);
            var noFinally = Attempt(rig, ptx, CudaMoeHostExperts.OverlapMutant.NoFinally, 150, legThrow: false, gpuThrow: true);
            output.WriteLine($"gpu throws (150 ms leg): real trace-at-catch [{string.Join(",", gpuFail.AtCatch)}]; no-finally mutant [{string.Join(",", noFinally.AtCatch)}]");
            Assert.True(Chain(gpuFail.Error, "injected GPU-side failure"), "the GPU-side exception did not surface");
            Assert.Contains("abandon-join", gpuFail.AtCatch);
            Assert.Contains("leg-end", gpuFail.AtCatch);   // the join waited for the sleeping leg
            Assert.DoesNotContain("leg-end", noFinally.AtCatch);   // mutant: the exception left with the leg still running
            Assert.DoesNotContain("abandon-join", noFinally.AtCatch);

            // 3. Both fail: the GPU exception wins, the leg's error is logged exactly once (not dropped, not doubled).
            var both = Attempt(rig, ptx, N, 50, legThrow: true, gpuThrow: true);
            output.WriteLine($"both fail: {both.Error?.Message}; trace [{string.Join(",", both.Final)}]");
            Assert.True(Chain(both.Error, "injected GPU-side failure"));
            Assert.Equal(1, both.Final.Count(s => s == "leg-error-logged"));
        }
        finally { Reset(); CudaTransformerModelStreamSwitch.Set(savedStream); }
    }

    /// <summary>A disposed CPU leg refuses new work with <see cref="ObjectDisposedException"/> instead of hanging on a disposed semaphore. No GPU needed.</summary>
    [Fact]
    public void BeginCompute_AfterDispose_ThrowsObjectDisposed()
    {
        var leg = new CudaMoeHostExperts(1, packedLegacyExperts: false);
        leg.Dispose();
        leg.Dispose();   // idempotent
        Assert.Throws<ObjectDisposedException>(() => leg.BeginCompute(null!, 0, 0, 1, 0));
    }

    [SkippableTheory]
    [InlineData(4)]
    [InlineData(100)]   // CudaQwen4ExpParityTests.RealMixVariant (the UD-Q4_K_M mix)
    public void Overlap_IsBitIdenticalToSerial_AndMutantsAreCaught(int variant)
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        bool savedStream = CudaTransformerModelStreamSwitch.Get();
        CudaTransformerModelStreamSwitch.Set(true);
        try
        {
            using var rig = new Q4eCudaRig(CudaQwen4ExpParityTests.Build(variant));
            var (serial, arm) = Prepare(rig, ptx);

            int control = DifferingRows(serial, arm(false, CudaMoeHostExperts.OverlapMutant.None, 0));
            int overlapped = DifferingRows(serial, arm(true, CudaMoeHostExperts.OverlapMutant.None, 0));
            int overlappedSlowLeg = DifferingRows(serial, arm(true, CudaMoeHostExperts.OverlapMutant.None, 150));   // the join really has to wait
            int noJoin = DifferingRows(serial, arm(true, CudaMoeHostExperts.OverlapMutant.NoJoin, 150));
            int dropped = DifferingRows(serial, arm(true, CudaMoeHostExperts.OverlapMutant.DropCpuPart, 0));
            output.WriteLine($"variant {variant}: rows differing from the serial run of {serial.Count}: serial-vs-serial control {control}, overlap {overlapped}, " +
                             $"overlap with a 150 ms slow leg {overlappedSlowLeg}; mutants: no-join {noJoin}, dropped CPU part {dropped}");

            Assert.Equal(0, control);
            Assert.Equal(0, overlapped);
            Assert.Equal(0, overlappedSlowLeg);
            Assert.True(noJoin > 0, "a join that does not wait went unnoticed: the test cannot see a wrong join");
            Assert.True(dropped > 0, "dropping the CPU part went unnoticed: the test cannot see a lost contribution");
        }
        finally
        {
            Reset();
            CudaTransformerModelStreamSwitch.Set(savedStream);
        }
    }
}
