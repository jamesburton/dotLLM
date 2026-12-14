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
    internal sealed record Site(string Name, int In, int Out, int Rank, float Scale, float[] B, float[] A)
    {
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
        adapter.AddLayerWeights(LoraAdapter.ModelLayerIndex, s.Name, new LoraLayerWeights(a, b, s.In, s.Out, SiteRank: s.Rank, SiteScale: s.Scale));
    }

    internal static float Worst(float[] a, float[] b) { float m = 0; for (int i = 0; i < a.Length; i++) { float d = MathF.Abs(a[i] - b[i]); if (!float.IsFinite(d)) return float.PositiveInfinity; m = MathF.Max(m, d); } return m; }
}
