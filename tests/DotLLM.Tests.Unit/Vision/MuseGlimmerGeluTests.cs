using DotLLM.Models.Vision;
using Xunit;

namespace DotLLM.Tests.Unit.Vision;

/// <summary>
/// The erf GELU of the Muse Glimmer 1.5 tower (issue #2439). The end-to-end parity gate cannot tell erf from the tanh approximation (their difference, ~5e-4 relative at most,
/// is below the Q8_1 activation noise of the tower: mutant <c>GeluTanh</c> survives it), so the op itself is pinned here against a double-precision erf.
/// </summary>
public sealed class MuseGlimmerGeluTests
{
    /// <summary>erf by its Maclaurin series (|x| &lt;= 6 converges in under 200 terms in double).</summary>
    private static double Erf(double x)
    {
        double sum = x, term = x;
        for (int n = 1; n < 300; n++)
        {
            term *= -x * x / n;
            double add = term / (2 * n + 1);
            sum += add;
            if (Math.Abs(add) < 1e-18) break;
        }
        return 2.0 / Math.Sqrt(Math.PI) * sum;
    }

    private static double Exact(double x) => 0.5 * x * (1 + Erf(x / Math.Sqrt(2)));
    private static double Tanh(double x) => 0.5 * x * (1 + Math.Tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));

    [Theory]
    [InlineData(-4.0)] [InlineData(-2.0)] [InlineData(-0.7)] [InlineData(-0.1)] [InlineData(0.0)] [InlineData(0.3)] [InlineData(1.0)] [InlineData(2.0)] [InlineData(3.5)]
    public void Erf_Gelu_MatchesExact_AndNotTanh(double x)
    {
        double got = MuseGlimmerVisionEncoder.GeluErfScalar((float)x);
        double exact = Exact(x);
        Assert.True(Math.Abs(got - exact) < 2e-6 * Math.Max(1, Math.Abs(x)), $"gelu({x}) = {got}, exact {exact}");
        // Substitution evidence: the tanh approximation is further from the exact value than the implementation, so this bound cannot be met by it at the discriminating points.
        if (Math.Abs(x) >= 1 && Math.Abs(x) <= 3.5)
            Assert.True(Math.Abs(Tanh(x) - exact) > 5 * Math.Abs(got - exact) || Math.Abs(Tanh(x) - exact) > 1e-4,
                $"x={x}: the tanh approximation is not distinguishable from the exact gelu by this test");
    }
}
