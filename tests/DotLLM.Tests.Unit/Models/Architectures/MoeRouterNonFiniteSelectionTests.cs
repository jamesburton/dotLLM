using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Router top-k selection is total (#2543): NaN, +Inf and -Inf scores never yield an expert id outside <c>[0, E)</c> or a repeated id, the
/// non-finite score is handed on as the routing weight (so the logits turn NaN and the non-finite refusal fires), and finite input is unchanged.
/// </summary>
public sealed class MoeRouterNonFiniteSelectionTests
{
    private const float NaN = float.NaN, PInf = float.PositiveInfinity, NInf = float.NegativeInfinity;

    public static TheoryData<float[], int[]> Cases => new()
    {
        // scores, expected ids (k = 3, E = 5)
        { [NaN, NaN, NaN, NaN, NaN], [0, 1, 2] },             // the #2543 case: every score NaN
        { [NInf, NInf, NInf, NInf, NInf], [0, 1, 2] },         // nothing beats -inf
        { [NaN, 0.5f, NaN, NaN, NaN], [1, 0, 2] },             // one finite score, then the lowest unclaimed
        { [NaN, NInf, 0.25f, NaN, 0.75f], [4, 2, 0] },         // finite first, descending; then index 0 (1 is also unclaimed but higher)
        { [0.1f, PInf, 0.3f, PInf, 0.2f], [1, 3, 2] },         // +inf is an ordinary maximum, lower index first
        { [0.1f, 0.4f, 0.3f, 0.4f, 0.2f], [1, 3, 2] },         // finite control: unchanged
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void MoeSwiGluMlp_SelectTopK_IsTotal(float[] scores, int[] expected)
    {
        Span<int> idx = stackalloc int[3];
        Span<float> val = stackalloc float[3];
        idx.Fill(int.MinValue);
        MoeSwiGluMlp.SelectTopK(scores, idx, val);
        Assert.Equal(expected, idx.ToArray());
        // The weight of a slot is the selected score itself, bit for bit: a non-finite selection stays visible downstream.
        for (int i = 0; i < 3; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(scores[idx[i]]), BitConverter.SingleToInt32Bits(val[i]));
    }

    public static TheoryData<float[], float[], int[]> NemotronCases => new()
    {
        // router logits (pre-sigmoid), selection bias, expected ids (k = 3, E = 5)
        { [NaN, NaN, NaN, NaN, NaN], [0f, 0f, 0f, 0f, 0f], [0, 1, 2] },
        { [NaN, 0.5f, NaN, NaN, NaN], [0f, 0f, 0f, 0f, 0f], [1, 0, 2] },
        { [0f, 1f, 2f, 3f, 4f], [NInf, NInf, NInf, NInf, NInf], [0, 1, 2] },      // a bias that masks every expert
        { [0f, 1f, 2f, 3f, 4f], [NInf, 0f, NInf, NInf, NInf], [1, 0, 2] },
        { [0f, PInf, 2f, PInf, 1f], [0f, 0f, 0f, 0f, 0f], [1, 3, 2] },            // sigmoid(+inf) = 1: ordinary maxima
        { [0f, 3f, 2f, 3f, 1f], [0f, 0f, 0f, 0f, 0f], [1, 3, 2] },                // finite control
    };

    [Theory]
    [MemberData(nameof(NemotronCases))]
    public void NemotronH_RouteToken_IsTotal(float[] logits, float[] bias, int[] expected)
    {
        var moe = new NemotronHMoeWeights
        {
            GateInpWeight = 1, GateInpQuantType = QuantizationType.F32, SelectionBias = bias,
            UpExpsWeight = 1, UpExpsQuantType = QuantizationType.F32, UpPerExpertBytes = 4,
            DownExpsWeight = 1, DownExpsQuantType = QuantizationType.F32, DownPerExpertBytes = 4,
            UpShexpWeight = 1, UpShexpQuantType = QuantizationType.F32, DownShexpWeight = 1, DownShexpQuantType = QuantizationType.F32,
            NumExperts = 5, NumExpertsPerTok = 3, MoeIntermediateSize = 3, SharedIntermediateSize = 1,
            NormalizeWeights = false, WeightsScale = 1f,
        };
        bool anyNaN = logits.Any(float.IsNaN);
        float[] work = (float[])logits.Clone();
        var ids = new int[3];
        var w = new float[3];
        NemotronHTransformerModel.RouteToken(moe, work, new float[5], ids, w);
        Assert.Equal(expected, ids);
        // A NaN-scored expert that is selected carries a NaN weight: the refusal downstream depends on it.
        for (int i = 0; i < 3; i++) Assert.Equal(float.IsNaN(logits[ids[i]]), float.IsNaN(w[i]));
        if (!anyNaN) Assert.All(w, v => Assert.True(float.IsFinite(v)));
    }

    /// <summary>The insertion-sort selection of the Inkling 2 / Olala / nemochonk CPU hosts was already total; this pins it.</summary>
    [Theory]
    [InlineData(new[] { NaN, NaN, NaN, NaN, NaN })]
    [InlineData(new[] { NInf, NInf, NInf, NInf, NInf })]
    [InlineData(new[] { NaN, 0.5f, NaN, NInf, PInf })]
    [InlineData(new[] { 0.5f, NaN, 0.25f, NaN, 0.75f })]
    public void Inkling2_SelectTopK_StaysInRangeAndDistinct(float[] scores)
    {
        var idx = new int[3];
        Array.Fill(idx, int.MinValue);
        Inkling2TransformerModel.SelectTopK(scores, 3, idx);
        Assert.All(idx, i => Assert.InRange(i, 0, scores.Length - 1));
        Assert.Equal(3, idx.Distinct().Count());
    }

    [Fact]
    public void LowestUnclaimed_SkipsClaimedAndReportsExhaustion()
    {
        Assert.Equal(0, MoeSwiGluMlp.LowestUnclaimed([], 4));
        Assert.Equal(2, MoeSwiGluMlp.LowestUnclaimed([1, 0, 3], 4));
        Assert.Equal(-1, MoeSwiGluMlp.LowestUnclaimed([1, 0, 3, 2], 4));
    }
}
