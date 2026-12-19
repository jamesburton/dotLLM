using System.Runtime.CompilerServices;

namespace DotLLM.Engine.Samplers;

/// <summary>A draft model's distribution at one draft position: sparse (ids, probabilities). Absent ids have probability 0.</summary>
/// <param name="Ids">Token ids carrying mass.</param>
/// <param name="Probs">Their probabilities (sum to 1 for a proper distribution).</param>
public sealed record DraftDistribution(int[] Ids, double[] Probs)
{
    /// <summary>The point mass on <paramref name="token"/>, i.e. a deterministic (argmax / lookup) draft.</summary>
    public static DraftDistribution PointMass(int token) => new([token], [1.0]);

    /// <summary>Probability of <paramref name="token"/>.</summary>
    public double Of(int token)
    {
        for (int i = 0; i < Ids.Length; i++) if (Ids[i] == token) return Probs[i];
        return 0;
    }
}

/// <summary>
/// Block verification (Sun et al., "Block Verification Accelerates Speculative Decoding", arXiv 2403.10444, Algorithm 2): an alternative to the
/// token-level accept/reject rule that judges the whole draft block jointly. The emitted block (accepted prefix + one correction/bonus token) is
/// distributed exactly as the target model's autoregressive samples, and the expected accepted length is never lower than the token-level rule's.
/// </summary>
/// <remarks>
/// <para>With target rows <c>M_b(.|X^i)</c> (<c>i = 0..k</c>; row <c>i</c> conditions on the first <c>i</c> drafts) and draft distributions
/// <c>M_s(.|X^i)</c> (<c>i = 0..k-1</c>): <c>p_0 = 1</c>, <c>p_i = min(p_{i-1} M_b(X_i|X^{i-1}) / M_s(X_i|X^{i-1}), 1)</c>;
/// <c>h_k = p_k</c> and for <c>i &lt; k</c> <c>h_i = w_i / (w_i + 1 - p_i)</c> with <c>w_i = sum_x max(p_i M_b(x|X^i) - M_s(x|X^i), 0)</c>.
/// Independent <c>eta_i ~ U(0,1)</c>; <c>tau</c> is the LARGEST <c>i</c> with <c>eta_i &lt;= h_i</c> (0 if none): the scan does not stop at a miss.
/// The correction is drawn from <c>M_b(.|X^k)</c> when <c>tau = k</c>, else from the residual <c>max(p_tau M_b(x|X^tau) - M_s(x|X^tau), 0)</c>, normalised.</para>
/// <para>Everything is computed in double on the full prepared distribution (no top-k truncation). The drafts must have been sampled from the supplied
/// <c>M_s</c> (a deterministic draft is a point mass).</para>
/// </remarks>
public static class BlockVerifier
{
    /// <summary>
    /// Verifies one draft block.
    /// </summary>
    /// <param name="targetProbs"><c>k + 1</c> dense target probability rows (row <c>i</c> conditioned on <paramref name="drafts"/>[0..i-1]).</param>
    /// <param name="drafts">The <c>k</c> drafted tokens.</param>
    /// <param name="draftDists">Per-position draft distributions (<c>k</c> entries), or null for point masses on the drafts.</param>
    /// <param name="rng">Uniform source.</param>
    /// <param name="correction">The token to emit after the accepted prefix.</param>
    /// <returns><c>tau</c>, the number of accepted drafts (the emitted block is <c>drafts[0..tau) + correction</c>).</returns>
    public static int Verify(ReadOnlySpan<double[]> targetProbs, ReadOnlySpan<int> drafts, IReadOnlyList<DraftDistribution>? draftDists, Random rng, out int correction)
    {
        int k = drafts.Length;
        if (targetProbs.Length != k + 1) throw new ArgumentException("need k + 1 target rows", nameof(targetProbs));
        if (draftDists is not null && draftDists.Count != k) throw new ArgumentException("need k draft distributions", nameof(draftDists));

        int tau = 0;
        double pTau = 1.0, p = 1.0;
        for (int i = 1; i <= k; i++)
        {
            int x = drafts[i - 1];
            double qx = draftDists is null ? 1.0 : draftDists[i - 1].Of(x);
            if (qx <= 0) throw new ArgumentException($"draft {i - 1} has zero probability under its draft distribution");
            p = Math.Min(p * targetProbs[i - 1][x] / qx, 1.0);
            double h;
            if (i == k) h = p;
            else
            {
                double w = ResidualMass(targetProbs[i], p, draftDists?[i], drafts[i]);
                double denom = w + 1.0 - p;
                h = denom <= 0 ? 1.0 : w / denom;
            }
            if (rng.NextDouble() <= h) { tau = i; pTau = p; }
        }

        correction = tau == k
            ? SampleDense(targetProbs[k], rng)
            : SampleResidual(targetProbs[tau], pTau, draftDists?[tau], drafts[tau], rng);
        return tau;
    }

    /// <summary>Softmax of prepared logits into <paramref name="probs"/>, accumulated in double.</summary>
    public static void SoftmaxDouble(ReadOnlySpan<float> logits, Span<double> probs)
    {
        double max = double.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++) if (logits[i] > max) max = logits[i];
        double sum = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            double e = double.IsNegativeInfinity(logits[i]) ? 0.0 : Math.Exp(logits[i] - max);
            probs[i] = e; sum += e;
        }
        double inv = 1.0 / sum;
        for (int i = 0; i < logits.Length; i++) probs[i] *= inv;
    }

    // q at the residual position: a point mass on `draft` when no distribution is supplied.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Q(DraftDistribution? q, int draft, int x) => q is null ? (x == draft ? 1.0 : 0.0) : q.Of(x);

    private static double ResidualMass(double[] target, double p, DraftDistribution? q, int draft)
    {
        double w = 0;
        if (q is null)
        {
            for (int x = 0; x < target.Length; x++) { double r = p * target[x] - (x == draft ? 1.0 : 0.0); if (r > 0) w += r; }
            return w;
        }
        // sparse q: every id outside its support contributes p * target[x]; inside, max(p*target - q, 0)
        double outside = p;     // p * (1 - sum of target over the support)
        foreach (int id in q.Ids) outside -= p * target[id];
        w = Math.Max(outside, 0);
        for (int j = 0; j < q.Ids.Length; j++) { double r = p * target[q.Ids[j]] - q.Probs[j]; if (r > 0) w += r; }
        return w;
    }

    private static int SampleResidual(double[] target, double p, DraftDistribution? q, int draft, Random rng)
    {
        var res = new double[target.Length];
        double total = 0;
        for (int x = 0; x < target.Length; x++)
        {
            double r = p * target[x] - Q(q, draft, x);
            if (r > 0) { res[x] = r; total += r; }
        }
        return total <= 0 ? SampleDense(target, rng) : SampleDense(res, rng, total);
    }

    private static int SampleDense(double[] weights, Random rng, double total = double.NaN)
    {
        if (double.IsNaN(total)) { total = 0; for (int i = 0; i < weights.Length; i++) total += weights[i]; }
        double r = rng.NextDouble() * total, cumulative = 0;
        int last = 0;
        for (int i = 0; i < weights.Length; i++)
        {
            if (weights[i] <= 0) continue;
            last = i; cumulative += weights[i];
            if (r < cumulative) return i;
        }
        return last;
    }
}
