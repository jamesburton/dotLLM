using DotLLM.Core.Configuration;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2292 step 1: the qwen4exp CUDA prefill chunk is chosen once from the scratch the chunk needs, which includes the MoE routed-expert scratch (F32, rows x top-k assignments: the
/// largest row-dependent consumer, which used to allocate with no admission at all). The pure arms need no GPU; the GPU arm shows the MoE scratch is refused rather than allocated.
/// </summary>
[Collection(CudaCollection.Name)]
public sealed class CudaQwen4ExpChunkChoiceTests
{
    // 35B-A3B shape: 256 experts, top-8, hidden 2048, expert intermediate 512, no shared experts in the routed scratch.
    private const int E = 256, K = 8, H = 2048, I = 512;

    private static long Moe(int rows) => CudaMoeScratch.BytesAt(CudaMoeScratch.CapacityFor(rows), E, K, H, I, 0);

    [Fact]
    public void Moe_scratch_dominates_a_chunk_and_scales_with_rows()
    {
        Assert.Equal(2 * Moe(1024), Moe(2048));
        // ~177 KiB per row at this shape: 2048 rows is ~346 MiB, 4096 rows ~693 MiB (gathered + down alone are 8 x 2048 x 4 B x 2 per row).
        Assert.InRange(Moe(2048), 340L << 20, 360L << 20);
        Assert.InRange(Moe(4096), 680L << 20, 710L << 20);
    }

    [Theory]
    [InlineData(long.MaxValue, 2048)]    // everything fits
    [InlineData(800L << 20, 1024)]       // 2048 rows' scratch (>= 346 MiB MoE + the rest) is refused, 1024 admitted
    [InlineData(0L, 512)]                // nothing fits: the floor, whose allocation admission then refuses with the usual message
    public void Chooser_picks_the_largest_admitted_chunk(long freeBudget, int expected)
    {
        // The rest of the chunk scratch at the 35B shape: ~0.4 MiB per row beyond the MoE scratch (F16 4-stream scratch + F32 sequence buffers).
        long Total(int rows) => Moe(rows) + (long)rows * (400 << 10);
        int got = CudaQwen3MoeHybridTransformerModel.ChooseChunkRows(2048, 512, Total, b => b <= freeBudget);
        Assert.Equal(expected, got);
    }

    /// <summary>Mutant: a chooser that leaves the MoE scratch out of the estimate picks a chunk the full estimate refuses (the pre-#2292 hole).</summary>
    [Fact]
    public void Chooser_that_ignores_the_moe_scratch_is_caught()
    {
        long Rest(int rows) => (long)rows * (100 << 10);
        long Full(int rows) => Moe(rows) + Rest(rows);
        long budget = Full(1024) + (1L << 20);   // admits 1024 rows with the MoE scratch, but 2048 only without it
        int correct = CudaQwen3MoeHybridTransformerModel.ChooseChunkRows(2048, 512, Full, b => b <= budget);
        int mutant = CudaQwen3MoeHybridTransformerModel.ChooseChunkRows(2048, 512, Rest, b => b <= budget);
        Assert.Equal(1024, correct);
        Assert.Equal(2048, mutant);
        Assert.True(Full(mutant) > budget, "the mutant's chunk must be one the full estimate refuses");
    }

    [Fact]
    public void Auto_chunk_ranges_from_2048_down_to_128()
    {
        Assert.Equal(2048, CudaQwen3MoeHybridTransformerModel.Q4AutoChunkMax);
        Assert.Equal(128, CudaQwen3MoeHybridTransformerModel.Q4AutoChunkFloor);
    }

    /// <summary>The MoE scratch growth is admitted: with a fake free-memory source below the need it throws instead of allocating (remove the admission and this arm fails).</summary>
    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Moe_scratch_growth_is_refused_not_allocated()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        using var ctx = CudaContext.Create(0);
        var w = new CudaMoeLayerWeights(
            numExperts: 8, numExpertsPerTok: 2, hiddenSize: 64, moeIntermediateSize: 32, normTopKProb: true, router: 0,
            gateProj: new nint[8], upProj: new nint[8], downProj: new nint[8],
            numSharedExperts: 0, sharedIntermediateSize: 0, sharedGateProj: null, sharedUpProj: null, sharedDownProj: null, sharedExpertGate: 0,
            precision: MoePrecision.F32,
            gateProjQuantType: QuantizationType.F32, upProjQuantType: QuantizationType.F32, downProjQuantType: QuantizationType.F32,
            sharedGateProjQuantType: QuantizationType.F32, sharedUpProjQuantType: QuantizationType.F32, sharedDownProjQuantType: QuantizationType.F32);
        using var scratch = new CudaMoeScratch();
        CudaAdmission.FreeBytesOverride = () => 1L << 20;   // below the 256 MiB reserve alone
        try { Assert.Throws<DeviceMemoryAdmissionException>(() => scratch.EnsureCapacity(1024, w)); }
        finally { CudaAdmission.FreeBytesOverride = null; }
        Assert.Equal(0, scratch.CapacityRows);
        scratch.EnsureCapacity(1024, w);
        Assert.Equal(1024, scratch.CapacityRows);
        Assert.True(scratch.AllocatedBytes >= CudaMoeScratch.BytesAt(1024, 8, 2, 64, 32, 0), "the allocation is at least what the estimate says");
    }
}
