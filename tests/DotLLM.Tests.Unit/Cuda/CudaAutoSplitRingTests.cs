using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Cuda;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2440: the split planner follows what the hybrid host will really allocate. A Muse model keeps compact sliding-window rings (gate:
/// <see cref="HybridTransformerModel.CanCompactMuseWindows"/>), so charging full-length rows cost dGPU layers, and with them speed.
/// </summary>
public sealed class CudaAutoSplitRingTests
{
    private const long MiB = 1L << 20;
    private const int Ctx = 65_536;
    private const int Chunk = 1024;
    private const int Layers = 52;
    private const long LayerWeights = 250 * MiB;
    private const long Reserve = 256 * MiB;
    private const long Once = 400 * MiB + 1024L * 100_000;   // fixed + the forward scratch at one chunk

    private static ModelConfig Muse(int headDim = 128) => new()
    {
        Architecture = Architecture.MuseGlimmer, VocabSize = 1000, HiddenSize = 6144, IntermediateSize = 16384, NumLayers = Layers,
        NumAttentionHeads = 48, NumKvHeads = 8, HeadDim = headDim, MaxSequenceLength = 131_072, NormEpsilon = 1e-5f,
        SlidingWindowSize = 2048, SlidingWindowPattern = 4, MuseGlimmer = new MuseGlimmerConfig { LogitScale = 1f },
    };

    private static CudaAutoSplit.Measurement Measure(long free) => new(free, ActivationBytesPerToken: 100_000, PendingLazyBytes: 400 * MiB,   // fixed scratch; the split host uploads no embedding table (#2411)
        Enumerable.Repeat(LayerWeights, Layers).ToArray(), EmbeddingBytes: 0, HeadBytes: 600 * MiB);

    private static int Plan(ModelConfig config, long free)
    {
        var input = CudaAutoSplit.BuildInput(config, Measure(free), free, Reserve, Ctx, igpu: null, Chunk);
        return LayerSplitPlanner.Plan(input).DgpuLayers;
    }

    // What the host allocates for the first n layers: the ring bytes of CudaKvCache, via the allocation arithmetic itself.
    private static long Allocated(ModelConfig config, int n, bool ring)
    {
        var geom = KvGeometry.FromConfig(config, compactSlidingWindows: ring).Slice(0, n);
        return new SlidingWindowRows(geom, Ctx).AllocatedBytes(l => 2L * geom.KvStrideOf(l) * sizeof(ushort)) is var rows && ring
            ? rows
            : 2L * n * Ctx * geom.KvStrideOf(0) * sizeof(ushort);
    }

    private static long Weights(int n) => n * LayerWeights;

    [Fact]
    public void TwelveGbBudget_ChosenSplitFitsByAllocatedBytes_AndOneMoreLayerDoesNot()
    {
        var config = Muse();
        long free = 12L * 1024 * MiB;
        long budget = free - Reserve;
        int n = Plan(config, free);

        Assert.InRange(n, 1, Layers - 1);
        Assert.True(Once + Weights(n) + Allocated(config, n, ring: true) <= budget, "the chosen split must fit by allocated bytes");

        // One more layer: its allocated bytes alone may still fit; the planner then stopped for the staging + regrow margin it states.
        var slice = KvGeometry.FromConfig(config, true).Slice(0, n + 1);
        var e = CudaKvCache.EstimateKv(slice, Ctx, Chunk);
        long margin = e.PeakBytes - e.SteadyBytes;
        Assert.True(margin > 0);
        Assert.True(Once + Weights(n + 1) + Allocated(config, n + 1, ring: true) + margin > budget,
            "one more layer would fit even with the stated margin: the planner left a layer on the table");
    }

    [Fact]
    public void RingCounting_KeepsMoreLayersOnTheGpu_ThanFullLengthRows()
    {
        var config = Muse();
        long free = 12L * 1024 * MiB;
        int ring = Plan(config, free);
        var input = CudaAutoSplit.BuildInput(config, Measure(free), free, Reserve, Ctx, igpu: null, Chunk);
        int full = LayerSplitPlanner.Plan(input with { KvBytesOfLayers = null }).DgpuLayers;   // the pre-#2440 full-length counting
        Assert.True(ring > full + 8, $"ring {ring} layers vs full-length {full}");
        // A Muse whose head_dim is not a multiple of 32 keeps full-length rows on both halves (the gate), and the plan must follow.
        Assert.Equal(LayerSplitPlanner.Plan(CudaAutoSplit.BuildInput(Muse(48), Measure(free), free, Reserve, Ctx, null, Chunk) with { KvBytesOfLayers = null }).DgpuLayers,
            Plan(Muse(48), free));
        Assert.Null(CudaAutoSplit.RingKvBytesOfLayers(Muse(headDim: 48), null, Ctx, Chunk));
        Assert.NotNull(CudaAutoSplit.RingKvBytesOfLayers(config, null, Ctx, Chunk));
    }

    [Fact]
    public void ScratchAndRegrow_DecideTheLastLayer_WhenTheAllocatedBytesAloneWouldFit()
    {
        var config = Muse();
        int n = 30;
        var slice = KvGeometry.FromConfig(config, true).Slice(0, n);
        var e = CudaKvCache.EstimateKv(slice, Ctx, Chunk);
        Assert.True(e.PeakBytes - e.SteadyBytes > 4 * MiB);
        // Budget exactly one MiB above the allocated bytes of n layers: steady fits, the staging peak does not.
        long budget = Once + Weights(n) + e.SteadyBytes + MiB;
        int got = Plan(config, budget + Reserve);
        Assert.True(got < n, $"planned {got} layers into a budget that only holds the steady state of {n}");
        // ...and with the peak covered it plans n.
        Assert.Equal(n, Plan(config, Once + Weights(n) + e.PeakBytes + MiB + Reserve));
    }
}
