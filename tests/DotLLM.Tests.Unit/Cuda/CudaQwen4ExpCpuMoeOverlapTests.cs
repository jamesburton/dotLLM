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
