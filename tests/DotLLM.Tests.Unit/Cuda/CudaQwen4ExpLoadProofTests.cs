using DotLLM.Core.Configuration;
using DotLLM.Core.Moe;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Model = DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2357: the qwen4exp 35B nearly fills a 12 GB card, so with no <c>--n-cpu-moe</c> the placement kept every expert on the device and the first long prefill threw
/// <see cref="DeviceMemoryAdmissionException"/> at the chunk floor, after the model had loaded. Now the placement reserves the floor chunk's scratch (so <c>auto</c> puts one more layer on
/// the CPU), and the load proves the floor chunk by allocating it, refusing there, with the way out named, when it does not fit.
/// </summary>
/// <remarks>
/// Mutants (each must fail): drop the floor-scratch term from <c>PlannerReserveBytes</c> (the planner test); drop the dequant term from <c>Q4FloorScratchBytes</c> (the estimate test); drop the <c>ProveMinimumForward</c> call from the loader (the load test).
/// </remarks>
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpLoadProofTests : IDisposable
{
    private const long MiB = 1L << 20;
    private readonly List<string> _files = [];

    public void Dispose()
    {
        CudaAdmission.FreeBytesOverride = null;
        foreach (string f in _files) try { File.Delete(f); } catch (IOException) { }
    }

    /// <summary>A card the weights nearly fill, at the numbers of the 35B on the 12 GB RTX 3060: the old reserve fit it with no CPU layer, the one that keeps the floor chunk's scratch needs one.</summary>
    [Fact]
    public void Auto_placement_keeps_room_for_the_floor_chunk()
    {
        long[] routed = Enumerable.Repeat(480 * MiB, 40).ToArray();
        long weights = 10_200 * MiB, kv = 330 * MiB, free = weights + 512 * MiB + kv + 40 * MiB;   // fits the old reserve with 40 MiB to spare
        var options = MoeOffloadOptions.Default;
        long oldReserve = 512 * MiB + kv;
        long floor = 100 * MiB;
        Assert.Equal(oldReserve, Model.PlannerReserveBytes(options, kv, 0));
        Assert.Equal(oldReserve + floor, Model.PlannerReserveBytes(options, kv, floor));

        int before = Model.PlanAndAdmit(options, routed, weights, free, oldReserve, 0, out _);
        int after = Model.PlanAndAdmit(options, routed, weights, free, Model.PlannerReserveBytes(options, kv, floor), 0, out long kept);
        Assert.Equal(0, before);   // the old plan: everything resident, 40 MiB spare, and the floor chunk needs more
        Assert.Equal(1, after);
        Assert.Equal(480 * MiB, kept);
    }

    /// <summary>
    /// The placement's estimate of the floor chunk (<c>Q4FloorScratchBytes</c>, from the file alone) against what 128 rows really allocate (<c>CudaDriverApi.TestLedger</c>) at the widths of the 35B,
    /// the way <c>CudaQwen4ExpScratchBytesTests</c> counts them: it must cover them, and stay within 4x so the reserve does not push experts off the card for nothing.
    /// </summary>
    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Floor_estimate_covers_the_live_allocations_at_128_rows()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        string path = Path.Combine(Path.GetTempPath(), "dotllm-q4e-floor-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(CudaQwen4ExpScratchBytesTests.RealWidths, Q4eQuant.RealMixQ5KQ80));
        _files.Add(path);
        DotLLM.Cuda.Interop.CudaDriverApi.TestLedger = new();
        try
        {
            using var m = Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Compact, out GgufFile g);
            using var file = g;
            using (m.Forward([1, 2, 3, 4], [0, 1, 2, 3], -1, m.CreateKvCache(4096), true)) { }
            m.Q4Scratch.Yield();
            long idle = DotLLM.Cuda.Interop.CudaDriverApi.TestLedger!.Values.Sum();
            Assert.Equal(128, m.Q4Scratch.Prepare(128, 1, 128));
            long live = DotLLM.Cuda.Interop.CudaDriverApi.TestLedger.Values.Sum() - idle;
            long estimate = Model.Q4FloorScratchBytes(file, m.Config);
            Assert.True(live > 0, "the probe saw no allocation");
            Assert.True(estimate >= live * 3 / 2, $"the estimate {estimate / MiB} MiB does not carry a 50 % margin over the live {live / MiB} MiB at 128 rows");
            Console.WriteLine($"floor estimate {estimate / MiB} MiB vs live {live / MiB} MiB");
            Assert.True(estimate <= 4 * live + 64 * MiB, $"the estimate {estimate / MiB} MiB is far above the live {live / MiB} MiB at 128 rows");
        }
        finally { DotLLM.Cuda.Interop.CudaDriverApi.TestLedger = null; }
    }

    /// <summary>A card where the floor chunk does not fit after the weights: the load says so and names the way out, instead of loading and failing mid-prefill.</summary>
    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Load_refuses_when_the_floor_chunk_does_not_fit_and_names_the_way_out()
    {
        Q4eCudaEnv.SkipUnlessReady(out string ptx);
        var geo = Qwen4ExpRandomGguf.TqQsa with { Context = 2048 };
        string path = Path.Combine(Path.GetTempPath(), "dotllm-q4e-proof-" + Guid.NewGuid().ToString("N") + ".gguf");
        File.WriteAllBytes(path, Qwen4ExpRandomGguf.Build(geo, Q4eQuant.Q8Q51));
        _files.Add(path);

        // Weights fit (their admission reads the driver), but the scratch is admitted against a card with nothing free beyond the reserve.
        CudaAdmission.FreeBytesOverride = () => CudaAdmission.ReserveBytes + 1;
        var ex = Assert.Throws<DeviceMemoryAdmissionException>(() => Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Compact, out _));
        CudaAdmission.FreeBytesOverride = null;
        Assert.Contains("--n-cpu-moe", ex.Message);
        Assert.Contains("128 rows", ex.Message);

        // The same file loads and runs on a card with room, and the proof left no scratch behind.
        using var m = Q4eCudaRig.LoadCuda(path, ptx, CudaQwen4ExpPrecision.Compact, out var g);
        using var gg = g;
        Assert.Equal(0, m.Q4AutoChunkChosen);
        using var t = m.Forward([1, 2, 3], [0, 1, 2], -1, m.CreateKvCache(64), true);
    }
}
