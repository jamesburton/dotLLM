using DotLLM.Cpu.Kernels;
using Xunit;

namespace DotLLM.Tests.Unit.Cpu.Kernels;

/// <summary>#2422: a LoRA site at scale 0 contributes nothing and never reads its factors, so non-finite factors cannot leak through 0 * NaN, for every caller of the kernel.</summary>
public sealed unsafe class LoraDeltaScaleZeroTests
{
    private static (float[] x, float[] b, float[] a, float[] y) Make(float poison)
    {
        const int T = 3, In = 8, Out = 5, R = 2;
        var rng = new Random(1);
        float[] F(int n, float? fill = null) { var f = new float[n]; for (int i = 0; i < n; i++) f[i] = fill ?? ((float)rng.NextDouble() - 0.5f); return f; }
        var x = F(T * In); var y = F(T * Out);
        var b = F(R * In, poison); var a = F(Out * R, poison);
        return (x, b, a, y);
    }

    [Fact]
    public void ScaleZero_LeavesYBitIdentical_EvenWithNaNFactors_AndScaleOneLeaksTheNaN()
    {
        var (x, b, a, y) = Make(float.NaN);
        var before = (float[])y.Clone();
        fixed (float* xp = x) fixed (float* bp = b) fixed (float* ap = a) fixed (float* yp = y)
            LoraDelta.Apply(xp, bp, ap, yp, 3, 8, 5, 2, 0f);
        Assert.Equal(before.Select(BitConverter.SingleToInt32Bits), y.Select(BitConverter.SingleToInt32Bits));
        // control: the same NaN factors at scale 1 reach y, so the poison is observable
        fixed (float* xp = x) fixed (float* bp = b) fixed (float* ap = a) fixed (float* yp = y)
            LoraDelta.Apply(xp, bp, ap, yp, 3, 8, 5, 2, 1f);
        Assert.Contains(y, v => float.IsNaN(v));
    }
}
