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
[Collection(CudaCollection.Name)]   // serial: the plan-mutant seam is a static
public sealed class CudaForwardScratchPlanTests
{
    private static readonly Func<QuantizationType, int, int, bool> InPlace = (_, m, k) => CudaKernels.MoeMmqShapeOk(m, k);
    private static readonly Func<QuantizationType, int, int, bool> Never = (_, _, _) => false;

    private static (long Weight, long ActIn, long ActOut) Plan(int tokens, Shape[] p, Func<QuantizationType, int, int, bool>? inPlace = null)
        => CudaQwen3MoeHybridTransformerModel.PlanProjectionScratch(tokens, p, inPlace ?? InPlace);

    /// <summary>An independent oracle of the plan: widest m*k, tokens * widest k, tokens * widest m over the non-F32, non-in-place projections, plus the q8 staging of in-place shared experts.</summary>
    private static (long, long, long) Oracle(int tokens, Shape[] ps, Func<QuantizationType, int, int, bool> inPlace)
    {
        long w = 0, i = 0, o = 0;
        foreach (var p in ps)
        {
            if (p.Qt == QuantizationType.F32) continue;
            if (p.Shared && p.Qt != QuantizationType.F16 && inPlace(p.Qt, p.OutDim, p.InDim)) { i = Math.Max(i, (CudaKernels.MmqSingleScratchBytes(tokens, p.InDim) + 1) / 2); continue; }
            w = Math.Max(w, (long)p.OutDim * p.InDim); i = Math.Max(i, (long)tokens * p.InDim); o = Math.Max(o, (long)tokens * p.OutDim);
        }
        return (w, i, o);
    }

    // Widest m*k, widest k and widest m come from three different projections, plus a shared expert in place and one widened.
    private static readonly Shape[] Mixed =
    [
        new Shape(QuantizationType.Q8_0, 1024, 64, false), new Shape(QuantizationType.Q4_K, 64, 1024, false), new Shape(QuantizationType.Q6_K, 512, 512, false),
        new Shape(QuantizationType.Q4_K, 512, 2048, true), new Shape(QuantizationType.Q4_K, 520, 256, true),
    ];

    [Fact]
    public void PlanEqualsTheIndependentOracle_WhenTheWidestsComeFromDifferentProjections()
    {
        foreach (int tokens in new[] { 2, 16, 4096 })
            foreach (var inPlace in new[] { InPlace, Never })
                Assert.Equal(Oracle(tokens, Mixed, inPlace), Plan(tokens, Mixed, inPlace));
    }

    /// <summary>Each plan mutant (the test seam in PlanProjectionScratch) must move the plan off the oracle on the Mixed set, i.e. the assertion above fails under it.</summary>
    [Theory]
    [InlineData(1, "the largest projection left out")]
    [InlineData(2, "sized for one row instead of the chunk")]
    [InlineData(3, "the output staging dropped")]
    [InlineData(4, "the weight dequant dropped")]
    public void PlanMutants_AreCaughtByTheOracleComparison(int mutant, string what)
    {
        var expected = Oracle(16, Mixed, Never);
        Assert.Equal(expected, Plan(16, Mixed, Never));   // control: unmutated agrees, so a difference below is the mutant
        try
        {
            CudaQwen3MoeHybridTransformerModel.PlanMutantForTest = mutant;
            Assert.NotEqual(expected, Plan(16, Mixed, Never));
        }
        finally { CudaQwen3MoeHybridTransformerModel.PlanMutantForTest = 0; }
        _ = what;
    }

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
