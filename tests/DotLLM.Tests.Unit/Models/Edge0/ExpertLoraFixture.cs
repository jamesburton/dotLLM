using DotLLM.Core.Lora;

namespace DotLLM.Tests.Unit.Models.Edge0;

/// <summary>Routed-expert LoRA adapters for the #2162 tests: random factors on non-square expert projections, rank 6, scale <c>alpha / rank</c> = 1.5.</summary>
internal static unsafe class ExpertLoraFixture
{
    public const int Rank = 6;
    public const float Alpha = 9f;
    public static float Scale => Alpha / Rank;

    /// <summary>One adapter entry: <c>A</c> is <c>[out, rank]</c>, <c>B</c> is <c>[rank, in]</c> (<c>W += scale * A B</c>).</summary>
    public sealed record Site(int Layer, string Proj, int In, int Out, float[] A, float[] B);

    /// <summary>Gate / up / down sites for the experts <paramref name="pick"/> selects, on every layer; <paramref name="width"/> is the expert's outer width (hidden, or the Edge0 latent).</summary>
    public static List<Site> ExpertSites(int layers, int experts, int width, int inter, int seed, Func<int, int, bool>? pick = null, float gain = 0.5f)
    {
        var rng = new Random(seed);
        float[] R(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }
        var sites = new List<Site>();
        for (int l = 0; l < layers; l++)
            for (int e = 0; e < experts; e++)
            {
                if (pick is not null && !pick(l, e)) continue;
                sites.Add(new Site(l, $"mlp.experts.{e}.gate_proj", width, inter, R(inter * Rank, gain), R(Rank * width, gain / MathF.Sqrt(width))));
                sites.Add(new Site(l, $"mlp.experts.{e}.up_proj", width, inter, R(inter * Rank, gain), R(Rank * width, gain / MathF.Sqrt(width))));
                sites.Add(new Site(l, $"mlp.experts.{e}.down_proj", inter, width, R(width * Rank, gain), R(Rank * inter, gain / MathF.Sqrt(inter))));
            }
        return sites;
    }

    public static LoraAdapter Build(string name, IEnumerable<Site> sites, float alpha = Alpha)
    {
        var list = sites.ToList();
        var ad = new LoraAdapter(name, Rank, alpha, list.Select(s => s.Proj).Distinct().ToList());
        foreach (var s in list)
        {
            nint a = LoraAdapter.AllocAligned(s.A.Length), b = LoraAdapter.AllocAligned(s.B.Length);
            s.A.AsSpan().CopyTo(new Span<float>((void*)a, s.A.Length));
            s.B.AsSpan().CopyTo(new Span<float>((void*)b, s.B.Length));
            ad.AddLayerWeights(s.Layer, s.Proj, new LoraLayerWeights(a, b, s.In, s.Out));
        }
        return ad;
    }

    /// <summary>The independent merged-weights view of <paramref name="sites"/> for <see cref="Edge0LatentMoeReference"/>.</summary>
    public static Edge0LatentMoeReference.ExpertDelta Delta(IEnumerable<Site> sites)
    {
        var map = sites.ToDictionary(s => (s.Layer, s.Proj));
        return new Edge0LatentMoeReference.ExpertDelta((l, p) => map.TryGetValue((l, p), out var s) ? (s.A, s.B, Rank) : null, Scale);
    }

    public static double RelL2(ReadOnlySpan<float> got, ReadOnlySpan<float> want)
    {
        double num = 0, den = 0;
        for (int i = 0; i < got.Length; i++) { double d = got[i] - want[i]; num += d * d; den += (double)want[i] * want[i]; }
        return Math.Sqrt(num / Math.Max(den, 1e-30));
    }
}
