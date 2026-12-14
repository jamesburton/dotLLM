using Xunit;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;

namespace DotLLM.Tests.Unit.Models.Lora;

/// <summary>
/// Shared kit of the per-host <c>*ModelSiteLora*</c> suites (#2334, #2344): a model-sites-only adapter with each site's OWN rank and scale, the dense deltas it merges to (computed in double,
/// never through any hook code), merged-table builders and the mutant harness over <see cref="ModelSiteLora.Mutant"/>.
/// Embedding site: stored in = vocab, out = hidden; B [rank, vocab], A [hidden, rank]; table row t gains <c>scale * A * B[:, t]</c>. Head site: in = hidden, out = vocab; B [rank, hidden], A [vocab, rank];
/// head row v gains <c>scale * A[v, :] * B</c>.
/// </summary>
internal sealed unsafe class ModelSiteLoraKit : IDisposable
{
    /// <summary>Awkward on purpose: not a multiple of any tile or SIMD width, and distinct from every hidden size and rank used.</summary>
    public const int Vocab = 301;
    public const int EmbRank = 3, HeadRank = 5;
    public const float EmbScale = 1.75f, HeadScale = 0.5f;

    public LoraAdapter Adapter { get; }
    /// <summary>Dense delta of the embedding table, [vocab, hidden] row-major (null when the embedding site is absent).</summary>
    public float[]? EmbDelta { get; }
    /// <summary>Dense delta of the head weight, [vocab, hidden] row-major (null when the head site is absent).</summary>
    public float[]? HeadDelta { get; }

    public ModelSiteLoraKit(int vocab, int hidden, bool embed, bool head, int embRank = EmbRank, float embScale = EmbScale, int headRank = HeadRank, float headScale = HeadScale, float amp = 0.3f, int seed = 5)
    {
        int maxRank = Math.Max(embed ? embRank : 0, head ? headRank : 0);
        Adapter = new LoraAdapter("model-sites", maxRank, maxRank * 2f, [embed ? "embed_tokens" : "lm_head"]);   // adapter-level alpha / rank = 2: nothing may fall back to it
        var rng = new Random(seed);
        float[] Draw(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = ((float)rng.NextDouble() * 2f - 1f) * amp; return a; }
        (nint A, nint B, float[] a, float[] b) Alloc(int rank, int inDim, int outDim)
        {
            float[] b = Draw(rank * inDim), a = Draw(outDim * rank);
            nint bh = LoraAdapter.AllocAligned(b.Length), ah = LoraAdapter.AllocAligned(a.Length);
            b.CopyTo(new Span<float>((void*)bh, b.Length)); a.CopyTo(new Span<float>((void*)ah, a.Length));
            return (ah, bh, a, b);
        }
        if (embed)
        {
            var (ah, bh, a, b) = Alloc(embRank, vocab, hidden);
            Adapter.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, new LoraLayerWeights(ah, bh, vocab, hidden, SiteRank: embRank, SiteScale: embScale));
            EmbDelta = new float[vocab * hidden];
            for (int t = 0; t < vocab; t++)
                for (int o = 0; o < hidden; o++)
                {
                    double acc = 0;
                    for (int k = 0; k < embRank; k++) acc += (double)a[o * embRank + k] * b[k * vocab + t];
                    EmbDelta[t * hidden + o] = (float)(acc * embScale);
                }
        }
        if (head)
        {
            var (ah, bh, a, b) = Alloc(headRank, hidden, vocab);
            Adapter.AddLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite, new LoraLayerWeights(ah, bh, hidden, vocab, SiteRank: headRank, SiteScale: headScale));
            HeadDelta = new float[vocab * hidden];
            for (int v = 0; v < vocab; v++)
                for (int i = 0; i < hidden; i++)
                {
                    double acc = 0;
                    for (int k = 0; k < headRank; k++) acc += (double)a[v * headRank + k] * b[k * hidden + i];
                    HeadDelta[v * hidden + i] = (float)(acc * headScale);
                }
        }
    }

    /// <summary>A copy of <paramref name="table"/> with <paramref name="delta"/> added (the merged-weights oracle), or the table itself when there is no delta.</summary>
    public static float[] Merge(float[] table, float[]? delta)
    {
        if (delta is null) return table;
        var m = (float[])table.Clone();
        for (int i = 0; i < m.Length; i++) m[i] += delta[i];
        return m;
    }

    public static float[] RandomTable(int vocab, int hidden, float amp, int seed)
    {
        var rng = new Random(seed); var t = new float[vocab * hidden];
        for (int i = 0; i < t.Length; i++) t[i] = ((float)rng.NextDouble() * 2f - 1f) * amp;
        return t;
    }

    public static float Worst(float[] a, float[] b)
    {
        Assert.Equal(a.Length, b.Length);
        float m = 0; for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }

    public static float Peak(float[] a) { float m = 0; foreach (float x in a) m = MathF.Max(m, MathF.Abs(x)); return m; }

    /// <summary>Runs <paramref name="run"/> with the given mutant armed on this thread and returns its result; the mutant is always disarmed.</summary>
    public static T WithMutant<T>(ModelSiteLora.SiteMutant mutant, Func<T> run)
    {
        ModelSiteLora.Mutant = mutant;
        try { return run(); } finally { ModelSiteLora.Mutant = ModelSiteLora.SiteMutant.None; }
    }

    /// <summary>The mutants that touch the embedding / head site respectively.</summary>
    public static readonly ModelSiteLora.SiteMutant[] EmbeddingMutants =
        [ModelSiteLora.SiteMutant.DropEmbedding, ModelSiteLora.SiteMutant.WrongTokenRow, ModelSiteLora.SiteMutant.EmbeddingIgnoreScale, ModelSiteLora.SiteMutant.EmbeddingTransposedA];
    public static readonly ModelSiteLora.SiteMutant[] HeadMutants =
        [ModelSiteLora.SiteMutant.DropHead, ModelSiteLora.SiteMutant.HeadIgnoreScale, ModelSiteLora.SiteMutant.HeadRowShift];

    public void Dispose() => Adapter.Dispose();
}

/// <summary>Replacement embedding / head tables for a GGUF fixture writer (<c>Head == null</c> writes a tied checkpoint: no separate head tensor).</summary>
public sealed record SiteTables(int Vocab, float[] Emb, float[]? Head);
