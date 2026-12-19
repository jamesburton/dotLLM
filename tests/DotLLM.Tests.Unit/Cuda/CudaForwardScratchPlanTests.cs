using DotLLM.Core.Configuration;
using DotLLM.Cuda;
using DotLLM.Cuda.Architectures;
using Xunit;
using Shape = DotLLM.Cuda.Architectures.CudaQwen3MoeHybridTransformerModel.ProjectionShape;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// The scratch plan <c>PrewarmForwardScratch</c> allocates before another handle's K/V rows are replaced (#2351, #2292): the widest weight dequant, the F16 activation staging in and out, and the shared
/// experts, which <c>SharedGemm</c> takes in place (q8 staging in the F16 input scratch, no dequant, no output staging) or widens like any projection. Pure arithmetic over the projection list, so it runs without a
/// GPU. Before this plan the prewarm covered only the token mixers' weight dequant: the activation staging and the shared experts' scratch still grew inside the layer loop, after admission. Mutants
/// (each must fail): the shared projections left out of the plan; the activation staging left out; an in-place shared expert planned as a dequant.
/// </summary>
public sealed class CudaForwardScratchPlanTests
{
    private static readonly Func<QuantizationType, int, int, bool> InPlace = (_, m, k) => CudaKernels.MoeMmqShapeOk(m, k);
    private static readonly Func<QuantizationType, int, int, bool> Never = (_, _, _) => false;

    private static (long Weight, long ActIn, long ActOut) Plan(int tokens, Shape[] p, Func<QuantizationType, int, int, bool>? inPlace = null)
        => CudaQwen3MoeHybridTransformerModel.PlanProjectionScratch(tokens, p, inPlace ?? InPlace);

    [Fact]
    public void OneRow_And_F32_NeedNoScratch()
    {
        Assert.Equal((0L, 0L, 0L), Plan(1, [new Shape(QuantizationType.Q8_0, 64, 128, false)]));
        Assert.Equal((0L, 0L, 0L), Plan(16, [new Shape(QuantizationType.F32, 64, 128, false), new Shape(QuantizationType.F32, 512, 2048, true)]));
    }

    [Fact]
    public void TokenMixers_PlanWeightAndBothActivationStagings()
    {
        var (w, i, o) = Plan(16, [new Shape(QuantizationType.Q8_0, 64, 128, false), new Shape(QuantizationType.Q4_K, 256, 512, false)]);
        Assert.Equal(256L * 512, w);          // the widest m*k
        Assert.Equal(16L * 512, i);           // tokens * the widest k
        Assert.Equal(16L * 256, o);           // tokens * the widest m
    }

    [Fact]
    public void ASharedExpertTakenInPlace_PlansQ8Staging_AndNoDequantOrOutputStaging()
    {
        const int m = 512, k = 2048, tokens = 16;
        var (w, i, o) = Plan(tokens, [new Shape(QuantizationType.Q4_K, m, k, true)]);
        Assert.Equal(0L, w);
        Assert.Equal(0L, o);
        Assert.Equal((CudaKernels.MmqSingleScratchBytes(tokens, k) + 1) / 2, i);
        Assert.True(i <= (long)tokens * k, "the q8 staging fits the rows x K halfs a widened projection stages");
    }

    [Fact]
    public void ASharedExpertTheMmqCannotTake_IsPlannedAsAWidenedProjection()
    {
        // M % 64 != 0: the in-place kernel does not apply, SharedGemm falls to Gemm (dequant to F16 + cuBLAS).
        var (w, i, o) = Plan(16, [new Shape(QuantizationType.Q4_K, 520, 2048, true)]);
        Assert.Equal(520L * 2048, w);
        Assert.Equal(16L * 2048, i);
        Assert.Equal(16L * 520, o);
        // F16 is never in place (SharedGemm sends it to Gemm).
        var (w2, _, _) = Plan(16, [new Shape(QuantizationType.F16, 512, 2048, true)], (_, _, _) => true);
        Assert.Equal(512L * 2048, w2);
    }

    [Fact]
    public void SharedExpertsAreIncludedInTheWidest()
    {
        // A shared expert wider than every token mixer sets the dequant size (when it is widened) and the staging.
        var (w, i, _) = Plan(8, [new Shape(QuantizationType.Q8_0, 64, 128, false), new Shape(QuantizationType.Q8_0, 1024, 4096, true)], Never);
        Assert.Equal(1024L * 4096, w);
        Assert.Equal(8L * 4096, i);
    }
}
