using DotLLM.Cpu.Kernels;
using DotLLM.Models.Architectures;
using Xunit;
using Xunit.Abstractions;
using F = DotLLM.Tests.Unit.Models.Architectures.Mamba3LoraFixture;
using R = DotLLM.Tests.Unit.Models.Architectures.Mamba3LoraDeltaReference;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// CPU validation of the scalar references that <c>CudaMamba3LoraKernelTests</c> holds the CUDA kernels to (#2164): at the Mamba-3 fixture's exact site shapes, the double
/// reference must agree with the CPU host's own delta path (<see cref="LoraProjection.Apply"/>, i.e. <see cref="LoraDelta"/>), and must be able to disagree (an unscaled delta
/// and a delta from the other layer are rejected by the same bound). So a GPU kernel failure against the reference is a kernel failure, not a reference bug.
/// </summary>
public sealed unsafe class Mamba3LoraDeltaReferenceTests
{
    private readonly ITestOutputHelper _out;
    public Mamba3LoraDeltaReferenceTests(ITestOutputHelper output) => _out = output;

    public static IEnumerable<object[]> Cases() => R.Cases();

    private static float[] CpuDelta(DotLLM.Core.Lora.ILoraAdapter ad, int layer, string proj, float[] x, float[] y0, int rows, int inDim, int outDim)
    {
        var y = (float[])y0.Clone();
        fixed (float* xp = x) fixed (float* yp = y)
            LoraProjection.Apply(ad, layer, proj, xp, yp, rows, inDim, outDim, threadPool: null);
        return y;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void ScalarDeltaReference_MatchesTheCpuLoraDelta_AtTheFixtureShapes_AndCanFail(bool mimo, string proj, int rows)
    {
        var s = F.S(mimo);
        var (inDim, outDim) = F.Dims(s, proj);
        using var ad = F.Adapter(s, "ref", F.AllSites(), narrowToF16: true);
        float scale = ad.Alpha / ad.Rank;
        float[] x = R.Activations(rows * inDim, 1 + rows), y0 = R.Activations(rows * outDim, 2 + rows);
        var (want, mag) = R.Delta(ad, 1, proj, x, y0, rows, scale);

        float[] cpu = CpuDelta(ad, 1, proj, x, y0, rows, inDim, outDim);
        var (ratio, maxAbs) = R.Worst(cpu, want, mag, rel: 1e-5, abs: 1e-6);
        _out.WriteLine($"mimo={mimo} {proj} {inDim}->{outDim} rows={rows}: CPU LoraDelta vs scalar reference max |err| {maxAbs:E2}, worst/allowed {ratio:F4}");
        Assert.True(ratio <= 1, $"CPU LoraDelta differs from the scalar reference by {maxAbs:E2}");

        // The reference and its bound can fail: an unscaled delta and the other layer's delta are both rejected.
        var (unscaled, _) = R.Delta(ad, 1, proj, x, y0, rows, 1f);
        var (otherLayer, _) = R.Delta(ad, 0, proj, x, y0, rows, scale);
        var (rU, aU) = R.Worst(unscaled.Select(v => (float)v).ToArray(), want, mag, 1e-5, 1e-6);
        var (rL, aL) = R.Worst(otherLayer.Select(v => (float)v).ToArray(), want, mag, 1e-5, 1e-6);
        _out.WriteLine($"  mutants: unscaled deviates {aU:E2} (worst/allowed {rU:F1}), wrong layer deviates {aL:E2} (worst/allowed {rL:F1})");
        Assert.True(rU > 1 && rL > 1, "the reference bound cannot tell a mutant delta from the right one");
    }

    [Theory]
    [InlineData(7, 7)]
    [InlineData(6, 7)]
    [InlineData(15, 3)]
    [InlineData(12, 1)]
    public void ScalarRmsNormReference_MatchesTheCpuRmsNorm(int n, int rows)
    {
        float[] x = R.Activations(n * rows, n), w = R.Activations(n, 100 + n);
        double[] want = R.RmsNorm(x, w, n, rows, 1e-5f);
        var got = new float[n * rows];
        for (int t = 0; t < rows; t++)
            RmsNorm.Execute(x.AsSpan(t * n, n), w, 1e-5f, got.AsSpan(t * n, n));
        var (ratio, maxAbs) = R.Worst(got, want, want.Select(Math.Abs).ToArray(), rel: 1e-5, abs: 1e-6);
        _out.WriteLine($"n={n} rows={rows}: CPU RmsNorm vs scalar reference max |err| {maxAbs:E2}");
        Assert.True(ratio <= 1);
    }
}
