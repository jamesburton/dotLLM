using DotLLM.Core.Lora;
using Xunit;
using F = DotLLM.Tests.Unit.Models.Architectures.Mamba3LoraFixture;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// Scalar double-precision references for the two device ops a Mamba-3 runtime-LoRA forward runs on the fixture's shapes (#2164): the LoRA site delta
/// <c>y += (alpha / rank) A (B x)</c> (F32 activations, F16-narrowed factors) and the row-wise F32 RMSNorm the host applies before <c>in_proj</c>. Shared by the CPU check
/// (<c>Mamba3LoraDeltaReferenceTests</c>, which validates the reference against the CPU <c>LoraDelta</c> path) and the CUDA kernel check (<c>CudaMamba3LoraKernelTests</c>), so
/// a device fault or mismatch is localised to one kernel call, not the whole model.
/// </summary>
internal static class Mamba3LoraDeltaReference
{
    /// <summary>Delta cases: SISO and MIMO, both sites, layer 1, prefill (the 7-token prompt) and decode (1 row).</summary>
    public static IEnumerable<object[]> Cases()
    {
        foreach (bool mimo in new[] { false, true })
            foreach (string proj in new[] { "in_proj", "out_proj" })
                foreach (int rows in new[] { F.Prompt.Length, 1 })
                    yield return [mimo, proj, rows];
    }

    /// <summary>Deterministic activations in [-1, 1) for <paramref name="n"/> elements.</summary>
    public static float[] Activations(int n, int seed)
    {
        var rng = new Random(seed);
        var v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float)(rng.NextDouble() * 2 - 1);
        return v;
    }

    /// <summary>
    /// <c>y0 + scale * A (B x)</c> in double from the adapter's (F32-held, F16-representable) factors of (<paramref name="layer"/>, <paramref name="proj"/>), and the per-element
    /// magnitude <c>|scale| sum_r |A| sum_k |B||x|</c> that scales the tolerance.
    /// </summary>
    public static unsafe (double[] Y, double[] Mag) Delta(ILoraAdapter ad, int layer, string proj, float[] x, float[] y0, int rows, float scale)
    {
        var w = ad.GetLayerWeights(layer, proj) ?? throw new InvalidOperationException($"adapter has no {proj} at layer {layer}");
        int rank = ad.Rank, inDim = w.InputDim, outDim = w.OutputDim;
        float* A = (float*)w.AHandle, B = (float*)w.BHandle;
        var y = new double[rows * outDim];
        var mag = new double[rows * outDim];
        var tmp = new double[rank];
        var tmpMag = new double[rank];
        for (int t = 0; t < rows; t++)
        {
            for (int r = 0; r < rank; r++)
            {
                double s = 0, sm = 0;
                for (int k = 0; k < inDim; k++) { double p = (double)B[r * inDim + k] * x[t * inDim + k]; s += p; sm += Math.Abs(p); }
                tmp[r] = s; tmpMag[r] = sm;
            }
            for (int m = 0; m < outDim; m++)
            {
                double d = 0, dm = 0;
                for (int r = 0; r < rank; r++) { double a = A[m * rank + r]; d += a * tmp[r]; dm += Math.Abs(a) * tmpMag[r]; }
                y[t * outDim + m] = y0[t * outDim + m] + scale * d;
                mag[t * outDim + m] = Math.Abs(scale) * dm;
            }
        }
        return (y, mag);
    }

    /// <summary>Row-wise RMSNorm <c>y = x / sqrt(mean(x^2) + eps) * w</c> over <paramref name="rows"/> rows of <paramref name="n"/>, in double.</summary>
    public static double[] RmsNorm(float[] x, float[] w, int n, int rows, float eps)
    {
        var y = new double[rows * n];
        for (int t = 0; t < rows; t++)
        {
            double ss = 0;
            for (int i = 0; i < n; i++) ss += (double)x[t * n + i] * x[t * n + i];
            double ri = 1.0 / Math.Sqrt(ss / n + eps);
            for (int i = 0; i < n; i++) y[t * n + i] = x[t * n + i] * ri * w[i];
        }
        return y;
    }

    /// <summary>Worst <c>|got - want| / (rel * mag + abs)</c>; at most 1 passes. Also returns the max absolute error for the log.</summary>
    public static (double Ratio, double MaxAbs) Worst(float[] got, double[] want, double[] mag, double rel, double abs)
    {
        Assert.Equal(want.Length, got.Length);
        double worst = 0, maxAbs = 0;
        for (int i = 0; i < got.Length; i++)
        {
            double e = Math.Abs(got[i] - want[i]);
            maxAbs = Math.Max(maxAbs, e);
            worst = Math.Max(worst, e / (rel * mag[i] + abs));
        }
        return (worst, maxAbs);
    }
}
