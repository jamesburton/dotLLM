using DotLLM.Core.Lora;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// The two same-backend arms of the any-rank tests (#2143), over any enumerable F32 adapter: the adapter ZERO-PADDED to more ranks and the adapter TRUNCATED to its first ranks, both with
/// alpha / rank kept (so the scale is unchanged). A correct host gives the padded arm the adapter's own result to ~1e-6 (the extra terms are exact zeros) and the truncated arm a clearly
/// different one; a host with a rank cap or a short tmp stride cannot do both.
/// </summary>
internal static unsafe class LoraRankArms
{
    /// <summary>The first <paramref name="keep"/> ranks of <paramref name="full"/> (rank <paramref name="rank"/>), alpha scaled so alpha / rank is unchanged.</summary>
    public static LoraAdapter Truncate(ILoraAdapter full, int rank, int keep) => Reshape(full, rank, keep, keep);

    /// <summary><paramref name="full"/> (rank <paramref name="rank"/>) zero-padded to <paramref name="padTo"/> ranks, alpha scaled so alpha / rank is unchanged.</summary>
    public static LoraAdapter Pad(ILoraAdapter full, int rank, int padTo) => Reshape(full, rank, rank, padTo);

    private static LoraAdapter Reshape(ILoraAdapter full, int rank, int live, int stored)
    {
        var t = new LoraAdapter($"{full.Name}-r{live}of{stored}", stored, full.Alpha * stored / rank, ["fixture"]);
        foreach (var (layer, proj, _, w) in full.EnumerateWeights()!)
        {
            if (w.WeightDType != LoraWeightDType.F32 || w.ResolvedAWeightDType != LoraWeightDType.F32)
                throw new NotSupportedException("LoraRankArms reshapes F32 factors only.");
            nint b = LoraAdapter.AllocAligned((long)stored * w.InputDim), a = LoraAdapter.AllocAligned((long)w.OutputDim * stored);
            new Span<float>((float*)b, stored * w.InputDim).Clear();
            new Span<float>((float*)a, w.OutputDim * stored).Clear();
            for (int k = 0; k < live; k++) for (int i = 0; i < w.InputDim; i++) ((float*)b)[k * w.InputDim + i] = ((float*)w.BHandle)[k * w.InputDim + i];
            for (int m = 0; m < w.OutputDim; m++) for (int k = 0; k < live; k++) ((float*)a)[m * stored + k] = ((float*)w.AHandle)[m * rank + k];
            t.AddLayerWeights(layer, proj, new LoraLayerWeights(AHandle: a, BHandle: b, InputDim: w.InputDim, OutputDim: w.OutputDim));
        }
        return t;
    }
}
