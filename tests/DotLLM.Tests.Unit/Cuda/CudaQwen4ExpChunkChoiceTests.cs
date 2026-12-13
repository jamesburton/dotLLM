using DotLLM.Core.Configuration;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// #2292: the MoE routed-expert scratch (F32, rows x top-k assignments), the largest row-dependent consumer of a qwen4exp prefill chunk: its size, its admission, and that two layer
/// shapes sharing it do not shrink it. The choice of the chunk itself is <see cref="PrefillScratchPlannerTests"/>.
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

    [Fact]
    public void Auto_chunk_ranges_from_2048_down_to_128()
    {
        Assert.Equal(2048, CudaQwen3MoeHybridTransformerModel.Q4AutoChunkMax);
        Assert.Equal(128, CudaQwen3MoeHybridTransformerModel.Q4AutoChunkFloor);
    }

    /// <summary>Under an allocation gate (how the qwen4exp host sizes it, before any state moves) the MoE scratch growth is refused, not allocated, and leaves no capacity that is not there.</summary>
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
        try { using var gate = CudaAdmission.GateAllocations("MoE scratch"); Assert.Throws<DeviceMemoryAdmissionException>(() => scratch.EnsureCapacity(1024, w)); }
        finally { CudaAdmission.FreeBytesOverride = null; }
        Assert.Equal(0, scratch.CapacityRows);
        scratch.EnsureCapacity(1024, w);
        Assert.Equal(1024, scratch.CapacityRows);
        Assert.True(scratch.AllocatedBytes >= CudaMoeScratch.BytesAt(1024, 8, 2, 64, 32, 0), "the allocation is at least what the estimate says");
    }

    /// <summary>A trunk and an MTP head with another expert count share this scratch: the head's one-row step must not shrink the rows (it did, so the next long forward grew it mid-layer).</summary>
    [SkippableFact]
    [Trait("Category", "GPU")]
    public void Moe_scratch_keeps_its_rows_when_layer_shapes_alternate()
    {
        Skip.IfNot(CudaDevice.IsAvailable(), "No CUDA GPU available");
        using var ctx = CudaContext.Create(0);
        static CudaMoeLayerWeights W(int experts, int topK) => new(
            numExperts: experts, numExpertsPerTok: topK, hiddenSize: 64, moeIntermediateSize: 32, normTopKProb: true, router: 0,
            gateProj: new nint[experts], upProj: new nint[experts], downProj: new nint[experts],
            numSharedExperts: 0, sharedIntermediateSize: 0, sharedGateProj: null, sharedUpProj: null, sharedDownProj: null, sharedExpertGate: 0,
            precision: MoePrecision.F32,
            gateProjQuantType: QuantizationType.F32, upProjQuantType: QuantizationType.F32, downProjQuantType: QuantizationType.F32,
            sharedGateProjQuantType: QuantizationType.F32, sharedUpProjQuantType: QuantizationType.F32, sharedDownProjQuantType: QuantizationType.F32);
        using var scratch = new CudaMoeScratch();
        scratch.EnsureCapacity(64, W(8, 4));
        scratch.EnsureCapacity(1, W(16, 2));
        Assert.Equal(64, scratch.CapacityRows);
        int generation = scratch.Generation;
        scratch.EnsureCapacity(64, W(8, 4));
        scratch.EnsureCapacity(1, W(16, 2));
        Assert.Equal(generation, scratch.Generation);   // and neither shape reallocates again
    }
}
