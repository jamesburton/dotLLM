using DotLLM.Core.Lora;

namespace DotLLM.Models.Architectures;

/// <summary>
/// The one rule that turns a row norm <c>n = ||K*W0 + s*B*A||</c> and a magnitude <c>m</c> into <c>g = m / n</c> (#2375), shared by every host so zero-norm rows are handled identically
/// everywhere (CPU dense, CPU Nemotron-H, Vulkan, CUDA model sites).
/// </summary>
/// <remarks>
/// <para>The norm is the norm of the EFFECTIVE row including the delta, so a zero base row with a nonzero <c>B*A</c> row has a nonzero norm and takes the ordinary <c>m / n</c> path.</para>
/// <para>When the effective row is exactly zero its output <c>W x</c> is zero whatever <c>g</c> is, so <c>g</c> only has to be finite (the bias is untouched: <c>y = g*y + (1-g)*b</c> returns <c>b</c>
/// for any <c>g</c> when <c>y = b</c>). Real checkpoints have such rows (Cascade-3 30B-A3B Q5_0: layer 0 <c>in_proj</c> 9 rows, expert banks tens to hundreds), and peft itself yields <c>0/0 = NaN</c>
/// there, so a refusal would block real adapters. Cases: (1) <c>m == 0</c>: the adapter was trained on the same zero row: <c>g = 1</c>. (2) <c>m</c> at most <see cref="MagnitudeFraction"/> of the tensor's
/// median nonzero row norm: a row that was tiny in the original weights and became exactly zero in the quantized file; its direction is lost, the output stays zero as in the quantized base: <c>g = 1</c>,
/// counted and reported once per adapter. (3) a larger <c>m</c>: the adapter was trained on a nonzero row, so it does not belong to this base: refused by name.</para>
/// </remarks>
internal static class DoraGRule
{
    /// <summary>Test seam (per thread): the wrong rules the zero-row tests must be able to fail against.</summary>
    internal enum ZeroRowMutant { None, RefuseAllZeroRows, AcceptAnyMagnitude }

    [ThreadStatic] internal static ZeroRowMutant Mutant;

    /// <summary>A zero-norm row with a magnitude up to this fraction of the tensor's median nonzero row norm is accepted (g = 1); above it the adapter is refused.</summary>
    public const float MagnitudeFraction = 0.01f;

    /// <summary>What <see cref="Resolve"/> found in one tensor.</summary>
    /// <param name="ZeroRows">Rows with an exactly zero effective norm that were accepted.</param>
    /// <param name="NonZeroMagnitudeRows">Of those, rows whose magnitude was nonzero (case 2).</param>
    /// <param name="MaxMagnitudeRelative">Largest accepted magnitude relative to the median nonzero row norm (0 when none).</param>
    /// <param name="MedianNorm">Median nonzero row norm of the tensor.</param>
    public readonly record struct Stats(int ZeroRows, int NonZeroMagnitudeRows, double MaxMagnitudeRelative, double MedianNorm);

    /// <summary>Fills <paramref name="g"/> with <c>m / n</c> per row (1 for an accepted zero-norm row) and reports the zero rows.</summary>
    /// <param name="what">Names the tensor in a refusal, e.g. <c>adapter 'x' layer 3 'in_proj'</c>.</param>
    /// <param name="norms">Effective row norms.</param>
    /// <param name="magnitudes">The adapter's magnitude vector.</param>
    /// <param name="g">Output, same length.</param>
    /// <exception cref="LoraNotSupportedException">A zero-norm row with a large magnitude, or a g outside F16 range / not finite.</exception>
    public static Stats Resolve(string what, ReadOnlySpan<float> norms, ReadOnlySpan<float> magnitudes, Span<float> g)
    {
        int zero = 0, nonZeroM = 0; double maxRel = 0, median = -1;
        for (int i = 0; i < norms.Length; i++)
        {
            float n = norms[i], m = magnitudes[i];
            if (n > 0f)
            {
                float gv = m / n;
                if (!float.IsFinite(gv) || MathF.Abs(gv) > (float)Half.MaxValue)
                    throw new LoraNotSupportedException($"DoRA {what} row {i}: ||W0 + s*B*A|| = {n}, magnitude = {m}, g = {gv} is not representable (a scale beyond F16 range).");
                g[i] = gv;
                continue;
            }
            if (!float.IsFinite(n) || n < 0f || !float.IsFinite(m)) throw new LoraNotSupportedException($"DoRA {what} row {i}: norm {n} / magnitude {m} is not finite.");
            if (Mutant == ZeroRowMutant.RefuseAllZeroRows) throw new LoraNotSupportedException($"DoRA {what} row {i}: zero-norm row refused (the pre-2375-zero-row behaviour).");
            zero++;
            if (m != 0f)
            {
                if (median < 0) median = MedianNonZero(norms);
                double rel = median > 0 ? Math.Abs(m) / median : double.PositiveInfinity;
                if (rel > MagnitudeFraction && Mutant != ZeroRowMutant.AcceptAnyMagnitude)
                    throw new LoraNotSupportedException(
                        $"DoRA {what} row {i}: the effective row ||W0 + s*B*A|| is exactly zero but the magnitude is {m} ({(double.IsInfinity(rel) ? "the whole tensor is zero" : $"{rel:P1} of the tensor's median row norm {median:G4}")}, above the {MagnitudeFraction:P0} that "
                        + "a row zeroed by quantization would carry): the adapter was trained on a nonzero row of a different base, so it does not belong to this model.");
                nonZeroM++; maxRel = Math.Max(maxRel, rel);
            }
            g[i] = 1f;   // the row's output is 0 whatever g is; 1 keeps the bias term (1 - g) * b at zero
        }
        if (zero == 0) return default;
        if (median < 0) median = MedianNonZero(norms);
        return new Stats(zero, nonZeroM, maxRel, median);
    }

    private static double MedianNonZero(ReadOnlySpan<float> norms)
    {
        var v = new List<float>(norms.Length);
        foreach (float n in norms) if (n > 0f) v.Add(n);
        if (v.Count == 0) return 0;
        v.Sort();
        return v[v.Count / 2];
    }

    /// <summary>The one-line report for an adapter's accepted zero rows (null when there were none).</summary>
    public static string? Report(string adapter, string host, IReadOnlyList<(string Tensor, Stats Stats)> found)
    {
        if (found.Count == 0) return null;
        int rows = found.Sum(f => f.Stats.ZeroRows), nz = found.Sum(f => f.Stats.NonZeroMagnitudeRows);
        double maxRel = found.Max(f => f.Stats.MaxMagnitudeRelative);
        string list = string.Join("; ", found.Take(8).Select(f => $"{f.Tensor} ({f.Stats.ZeroRows} rows)"));
        return $"[dora] '{adapter}' on {host}: {rows:N0} zero-norm rows accepted with g = 1 in {found.Count} tensors ({list}{(found.Count > 8 ? $"; and {found.Count - 8} more" : "")}); "
             + $"{nz:N0} of them carry a nonzero magnitude (largest {maxRel:P2} of its tensor's median row norm; limit {MagnitudeFraction:P0}).";
    }
}
