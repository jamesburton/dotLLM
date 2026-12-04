using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Lfm3;

/// <summary>
/// CPU emulation of the chunk-size dependence seen on the RTX 3060 (#2169): row 0 of an LFM3 forward differs by 1e-6 in q / k / v / gate between two cuBLAS row-count classes, yet 2.6e-4 after
/// attention. The CUDA host stores K/V as F16, and row 0 attends only to itself, so its attention output is its own V row read back from F16 storage. A relative drift of ~1e-6 on the F32 value flips
/// an F16 rounding with probability about drift / (F16 spacing), and a flip moves that element by one F16 step. This test reproduces the statistics without a GPU: perturb a 64-element V row (2 KV heads
/// of 32, as the fixture) by 1e-6 relative, round both to F16, and measure the max difference relative to the row maximum (the metric of the stage trace).
/// </summary>
public sealed class Lfm3F16KvStepTests(ITestOutputHelper output)
{
    [Fact]
    public void UlpLevelDrift_FlipsF16Rounding_AndMovesTheStoredRowByOneF16Step()
    {
        const int Elements = 64, Trials = 200_000;
        const double Drift = 1e-6;
        var rng = new Random(2191);
        int flipped = 0, atLeast1e4 = 0;
        double worst = 0, sumFlipMagnitude = 0;
        double maxStepRel = 0;
        for (int t = 0; t < Trials; t++)
        {
            double maxAbs = 0, maxDiff = 0, stepOfWorst = 0;
            var v = new float[Elements];
            for (int i = 0; i < Elements; i++) { v[i] = (float)(rng.NextDouble() * 2 - 1); maxAbs = Math.Max(maxAbs, Math.Abs(v[i])); }
            for (int i = 0; i < Elements; i++)
            {
                float drifted = (float)(v[i] * (1 + Drift * (rng.NextDouble() * 2 - 1)));
                double d = Math.Abs((double)(Half)v[i] - (double)(Half)drifted);
                if (d > maxDiff) { maxDiff = d; stepOfWorst = d / Math.Abs((double)(Half)v[i]); }
            }
            double rel = maxDiff / maxAbs;
            if (maxDiff > 0) { flipped++; sumFlipMagnitude += rel; maxStepRel = Math.Max(maxStepRel, stepOfWorst); }
            if (rel >= 1e-4) atLeast1e4++;
            worst = Math.Max(worst, rel);
        }
        double pFlip = (double)flipped / Trials;
        output.WriteLine($"{Trials} rows of {Elements} elements, 1e-6 relative drift before the F16 store: P(any element flips) {pFlip:P2}; mean row-max-relative change when it does {sumFlipMagnitude / Math.Max(1, flipped):E3}; " +
                         $"worst {worst:E3}; P(change >= 1e-4) {(double)atLeast1e4 / Trials:P3}; worst single-element step {maxStepRel:E3} of its value (F16 spacing is 2^-11 .. 2^-10 = {1.0 / 2048:E2} .. {1.0 / 1024:E2})");
        // A flip must exist at a rate of a few percent per row, one step of an element is at most 2^-10 of it, and the row-max-relative change reaches the 1e-4 .. 5e-4 band of the stage trace.
        Assert.InRange(pFlip, 0.005, 0.2);
        Assert.True(maxStepRel <= 1.0 / 1024 * 1.001, $"a flip moved an element by more than one F16 step: {maxStepRel:E3}");
        Assert.True(atLeast1e4 > 0 && worst <= 1.0 / 1024 * 1.001, $"no flip reached 1e-4 (worst {worst:E3}), or one exceeded a step");
    }
}
