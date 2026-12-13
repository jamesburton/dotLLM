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
/// Mutants (each must fail): drop <c>Q4MinForwardScratchBytes</c> from <c>PlannerReserveBytes</c> (the planner test); drop the <c>ProveMinimumForward</c> call from the loader (the load test).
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
        Assert.Equal(oldReserve, Model.PlannerReserveBytes(options, kv, qwen4Exp: false));
        Assert.Equal(oldReserve + Model.Q4MinForwardScratchBytes, Model.PlannerReserveBytes(options, kv, qwen4Exp: true));

        int before = Model.PlanAndAdmit(options, routed, weights, free, oldReserve, 0, out _);
        int after = Model.PlanAndAdmit(options, routed, weights, free, Model.PlannerReserveBytes(options, kv, qwen4Exp: true), 0, out long kept);
        Assert.Equal(0, before);   // the old plan: everything resident, 40 MiB spare, and the floor chunk needs more
        Assert.Equal(1, after);
        Assert.Equal(480 * MiB, kept);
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
