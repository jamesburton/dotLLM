using DotLLM.Core.Lora;

namespace DotLLM.Tests.Unit.Vulkan;

/// <summary>
/// Shared factor builders for the Vulkan model-site LoRA tests (#2333): random factors for the embedding / LM-head sites with a per-site rank and scale, and the dense
/// deltas they merge to (computed independently, in double), so a host test can build the merged-weights oracle.
/// </summary>
internal static unsafe class ModelSiteLoraVkFixture
{
    internal static float[] Rnd(Random rng, int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * s); return a; }

    /// <summary>One site's host factors: B [rank, in], A [out, rank].</summary>
    internal sealed record Site(string Name, int In, int Out, int Rank, float Scale, float[] B, float[] A, float[]? Mag = null)
    {
        /// <summary>
        /// The full table the DoRA site is equivalent to (peft <c>DoraEmbeddingVariant</c> / <c>DoraLinearLayer</c> merged): <c>g (.) (W0 + s dW)</c> with <c>g = m / ||W0 + s dW||</c>, computed in double.
        /// Embedding: one <c>g</c> per HIDDEN column, the norm over the vocab axis; head: one <c>g</c> per VOCAB row, the norm over the hidden axis. <c>g</c> is rounded to F16 because the host stores it
        /// F16 (a deliberate, documented precision of the implementation, not an error budget). At scale 0 the merged table is still <c>g W0</c>.
        /// </summary>
        internal float[] DoraMergedTable(float[] baseTable, int vocab, int hidden)
        {
            if (Mag is null) throw new InvalidOperationException("not a DoRA site");
            float[] d = MergedTable(vocab, hidden);
            var w = new double[vocab * hidden];
            for (int i = 0; i < w.Length; i++) w[i] = (double)baseTable[i] + d[i];
            var o = new float[vocab * hidden];
            if (Name == LoraAdapter.EmbedTokensSite)
                for (int h = 0; h < hidden; h++)
                {
                    double n = 0; for (int t = 0; t < vocab; t++) n += w[t * hidden + h] * w[t * hidden + h];
                    float g = (float)(Half)(float)(Mag[h] / Math.Sqrt(n));
                    for (int t = 0; t < vocab; t++) o[t * hidden + h] = (float)(g * w[t * hidden + h]);
                }
            else
                for (int v = 0; v < vocab; v++)
                {
                    double n = 0; for (int i = 0; i < hidden; i++) n += w[v * hidden + i] * w[v * hidden + i];
                    float g = (float)(Half)(float)(Mag[v] / Math.Sqrt(n));
                    for (int i = 0; i < hidden; i++) o[v * hidden + i] = (float)(g * w[v * hidden + i]);
                }
            return o;
        }

        /// <summary>This site with a deterministic positive magnitude vector (<c>hidden</c> floats for the embedding, <c>vocab</c> for the head), turning it into a DoRA site.</summary>
        internal Site WithMagnitude(int vocab, int hidden, int seed)
        {
            var rng = new Random(seed);
            int n = Name == LoraAdapter.EmbedTokensSite ? hidden : vocab;
            var m = new float[n];
            for (int i = 0; i < n; i++) m[i] = 0.5f + (float)rng.NextDouble();
            return this with { Mag = m };
        }

        /// <summary>The dense delta as a [vocab, hidden] table to ADD to the base weight (embedding: lookup table; head: head weight), scale applied.</summary>
        internal float[] MergedTable(int vocab, int hidden)
        {
            var d = new float[vocab * hidden];
            if (Name == LoraAdapter.EmbedTokensSite)
            {
                // delta[tok, h] = scale * sum_r A[h, r] * B[r, tok]
                for (int tok = 0; tok < vocab; tok++)
                    for (int h = 0; h < hidden; h++)
                    {
                        double acc = 0;
                        for (int r = 0; r < Rank; r++) acc += (double)A[h * Rank + r] * B[(long)r * vocab + tok];
                        d[tok * hidden + h] = (float)(acc * Scale);
                    }
            }
            else
            {
                // head weight [vocab, hidden]: delta[v, i] = scale * sum_r A[v, r] * B[r, i]
                for (int v = 0; v < vocab; v++)
                    for (int i = 0; i < hidden; i++)
                    {
                        double acc = 0;
                        for (int r = 0; r < Rank; r++) acc += (double)A[v * Rank + r] * B[r * hidden + i];
                        d[v * hidden + i] = (float)(acc * Scale);
                    }
            }
            return d;
        }
    }

    internal static Site MakeEmbedding(int vocab, int hidden, int rank, float scale, int seed, float amp = 0.5f)
    {
        var rng = new Random(seed);
        return new Site(LoraAdapter.EmbedTokensSite, vocab, hidden, rank, scale, Rnd(rng, rank * vocab, amp), Rnd(rng, hidden * rank, amp));
    }

    internal static Site MakeHead(int vocab, int hidden, int rank, float scale, int seed, float amp = 0.5f)
    {
        var rng = new Random(seed);
        return new Site(LoraAdapter.LmHeadSite, hidden, vocab, rank, scale, Rnd(rng, rank * hidden, amp), Rnd(rng, vocab * rank, amp));
    }

    /// <summary>An adapter (default rank/alpha <paramref name="rank"/> / <paramref name="alpha"/>) carrying <paramref name="sites"/> at layer -2, each with its own rank and scale.</summary>
    internal static LoraAdapter ToAdapter(string name, int rank, float alpha, params Site[] sites)
    {
        var adapter = new LoraAdapter(name, rank, alpha, sites.Select(s => s.Name).ToList());
        foreach (var s in sites) AddModelSite(adapter, s);
        return adapter;
    }

    internal static void AddModelSite(LoraAdapter adapter, Site s)
    {
        nint b = LoraAdapter.AllocAligned(s.B.Length), a = LoraAdapter.AllocAligned(s.A.Length);
        s.B.CopyTo(new Span<float>((void*)b, s.B.Length)); s.A.CopyTo(new Span<float>((void*)a, s.A.Length));
        nint mag = 0;
        if (s.Mag is not null) { mag = LoraAdapter.AllocAligned(s.Mag.Length); s.Mag.CopyTo(new Span<float>((void*)mag, s.Mag.Length)); }
        adapter.AddLayerWeights(LoraAdapter.ModelLayerIndex, s.Name, new LoraLayerWeights(a, b, s.In, s.Out, SiteRank: s.Rank, SiteScale: s.Scale, MagnitudeHandle: mag));
    }

    internal static float Worst(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); } return m; }
}
