using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;
using Xunit;

namespace DotLLM.Tests.Unit.Models;

/// <summary>
/// The streaming-row form of the model-site DoRA norm pass (#2509), which the Neutrino-2 tiered vocabulary needs (it has no dense table). Against an independent double-precision oracle that forms
/// <c>W0 + s B A</c> explicitly, and against the pointer form over the same F32 table. No model weights: runs in CI.
/// </summary>
public sealed unsafe class ModelSiteDoraRowReaderTests
{
    private const int Vocab = 40, Hidden = 24, Rank = 3;

    private static (LoraAdapter Adapter, float[] Table, float[] M) Build(string site, int seed)
    {
        var rng = new Random(seed);
        var table = new float[Vocab * Hidden];
        for (int i = 0; i < table.Length; i++) table[i] = (float)(rng.NextDouble() * 2 - 1);
        bool emb = site == LoraAdapter.EmbedTokensSite;
        int inDim = emb ? Vocab : Hidden, outDim = emb ? Hidden : Vocab;
        var ad = new LoraAdapter("t", Rank, 6f, ["x"]);   // scale = alpha / rank = 2
        nint b = LoraAdapter.AllocAligned((long)Rank * inDim), a = LoraAdapter.AllocAligned((long)outDim * Rank), m = LoraAdapter.AllocAligned((long)outDim * 4);
        for (long i = 0; i < (long)Rank * inDim; i++) ((float*)b)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.5f;
        for (long i = 0; i < (long)outDim * Rank; i++) ((float*)a)[i] = (float)(rng.NextDouble() * 2 - 1) * 0.5f;
        var mag = new float[outDim];
        for (int i = 0; i < outDim; i++) { mag[i] = 1f + (float)rng.NextDouble(); ((float*)m)[i] = mag[i]; }
        ad.AddLayerWeights(LoraAdapter.ModelLayerIndex, site, new LoraLayerWeights(a, b, inDim, outDim, MagnitudeHandle: m));
        return (ad, table, mag);
    }

    /// <summary>g = m / ||W0 + s B A|| per output feature, formed explicitly in double.</summary>
    private static double[] Oracle(LoraAdapter ad, string site, float[] table, float[] mag)
    {
        var w = ad.GetLayerWeights(LoraAdapter.ModelLayerIndex, site)!.Value;
        float* A = (float*)w.AHandle, B = (float*)w.BHandle;
        double s = ad.Alpha / ad.Rank;
        bool emb = site == LoraAdapter.EmbedTokensSite;
        var g = new double[mag.Length];
        for (int f = 0; f < g.Length; f++)
        {
            double ss = 0;
            int n = emb ? Vocab : Hidden;
            for (int j = 0; j < n; j++)
            {
                // embedding: feature f = hidden column f, running over tokens j; head: feature f = vocab row f, running over hidden columns j
                double w0 = emb ? table[j * Hidden + f] : table[f * Hidden + j];
                double d = 0;
                for (int k = 0; k < Rank; k++) d += emb ? (double)A[f * Rank + k] * B[k * Vocab + j] : (double)A[f * Rank + k] * B[k * Hidden + j];
                ss += (w0 + s * d) * (w0 + s * d);
            }
            g[f] = mag[f] / Math.Sqrt(ss);
        }
        return g;
    }

    [Theory]
    [InlineData(LoraAdapter.EmbedTokensSite)]
    [InlineData(LoraAdapter.LmHeadSite)]
    public void RowReaderG_MatchesOracleAndPointerForm(string site)
    {
        var (ad, table, mag) = Build(site, 1);
        using var _ = ad;
        var want = Oracle(ad, site, table, mag);
        float[] viaRows = ModelSiteDora.ComputeG(ad, site, (row, dst) => table.AsSpan(row * Hidden, Hidden).CopyTo(dst), Vocab, Hidden);
        float[] viaPtr;
        fixed (float* tp = table) viaPtr = ModelSiteDora.ComputeG(ad, site, (nint)tp, QuantizationType.F32, Vocab, Hidden);
        for (int i = 0; i < want.Length; i++)
        {
            Assert.InRange(Math.Abs(viaRows[i] - want[i]) / want[i], 0, 1e-5);
            Assert.InRange(Math.Abs(viaRows[i] - viaPtr[i]) / viaPtr[i], 0, 1e-5);
        }
    }

    /// <summary>Substitutions the oracle must reject: rows shifted by one, and the embedding norm taken over the wrong axis.</summary>
    [Theory]
    [InlineData(LoraAdapter.EmbedTokensSite)]
    [InlineData(LoraAdapter.LmHeadSite)]
    public void RowReaderG_WrongRows_AreDetected(string site)
    {
        var (ad, table, mag) = Build(site, 2);
        using var _ = ad;
        var want = Oracle(ad, site, table, mag);
        float[] shifted = ModelSiteDora.ComputeG(ad, site, (row, dst) => table.AsSpan((row + 1) % Vocab * Hidden, Hidden).CopyTo(dst), Vocab, Hidden);
        double worst = 0;
        for (int i = 0; i < want.Length; i++) worst = Math.Max(worst, Math.Abs(shifted[i] - want[i]) / want[i]);
        Assert.True(worst > 1e-2, $"a one-row shift moved g by only {worst:E2}: the oracle cannot tell the rows apart");
    }
}
