using DotLLM.Core.Lora;
using DotLLM.Models.Architectures;

namespace DotLLM.Tests.Unit.Models.Architectures;

/// <summary>
/// DoRA oracles for the Inkling 2 synthetic fixture (#2516), independent of every production DoRA path: the base rows come from the fixture's own F32 tensors, the norm is formed in double,
/// and the merged model stores <c>g (.) (K W0 + s dW) / K</c> per row (the model multiplies the base output of an expert bank by its per-expert scale <c>K</c> and adds the unscaled delta after it,
/// so the merged weight is divided by <c>K</c> again).
/// </summary>
internal static unsafe class Inkling2DoraFixtureExtensions
{
    /// <summary>The tensor, first row and per-expert scale K of (layer, proj) in the fixture; rows are <c>w.OutputDim</c> consecutive rows of <c>w.InputDim</c> floats.</summary>
    public static (string Tensor, long RowBase, float K) Locate(this Inkling2LoraFixture fx, int layer, string proj)
    {
        if (Inkling2Lora.TryParseExpertSite(proj, out int e, out string kind))
        {
            if (kind == "down_proj") return ($"blk.{layer}.ffn_down_exps.weight", (long)e * Inkling2LoraFixture.Hidden, fx.DownScale[layer][e]);
            return ($"blk.{layer}.ffn_gate_up_exps.weight", (long)e * 2 * Inkling2LoraFixture.ExpertFf + (kind == "gate_proj" ? 0 : Inkling2LoraFixture.ExpertFf), fx.GateUpScale[layer][e]);
        }
        return (Inkling2LoraFixture.TensorOf(layer, proj), 0, 1f);
    }

    /// <summary>Row <paramref name="o"/> of <c>K W0 + s dW</c> in double.</summary>
    public static double[] EffectiveRow(this Inkling2LoraFixture fx, int layer, string proj, in LoraLayerWeights w, int rank, float scale, int o, float? scaleOverride = null)
    {
        var (tensor, rowBase, k) = fx.Locate(layer, proj);
        var data = fx.Tensors[tensor].Data;
        float* A = (float*)w.AHandle, B = (float*)w.BHandle;
        var v = new double[w.InputDim];
        for (int i = 0; i < w.InputDim; i++)
        {
            double d = 0;
            for (int r = 0; r < rank; r++) d += (double)A[o * rank + r] * B[r * w.InputDim + i];
            v[i] = k * (double)data[(rowBase + o) * w.InputDim + i] + (scaleOverride ?? scale) * d;
        }
        return v;
    }

    public static double Norm(double[] v) { double s = 0; foreach (double x in v) s += x * x; return Math.Sqrt(s); }

    /// <summary>
    /// A DoRA adapter over <paramref name="sites"/> (random factors as <see cref="Inkling2LoraFixture.BuildAdapter"/>, magnitudes <c>norm * U(lo, hi)</c> so g is clearly not 1) and the per-site F64 g.
    /// <paramref name="plainEvery"/> &gt; 0 leaves every n-th site WITHOUT a magnitude (a plain LoRA site mixed into a DoRA adapter).
    /// </summary>
    public static LoraAdapter BuildDoraAdapter(this Inkling2LoraFixture fx, string name, IEnumerable<(int Layer, string Proj)> sites, int rank, float alpha, out Dictionary<(int, string), double[]> g,
                                               int seed = 11, float amplitude = 0.15f, double lo = 0.7, double hi = 1.3, int plainEvery = 0)
    {
        var plain = Inkling2LoraFixture.BuildAdapter(name + "-factors", sites, rank, alpha, seed, amplitude);
        var adapter = new LoraAdapter(name, rank, alpha, ["fixture"]);
        g = new();
        float scale = alpha / rank;
        int n = 0;
        foreach (var (layer, proj, _, w) in plain.EnumerateWeights()!)
        {
            nint a = LoraAdapter.AllocAligned((long)w.OutputDim * rank), b = LoraAdapter.AllocAligned((long)rank * w.InputDim);
            new ReadOnlySpan<float>((void*)w.AHandle, w.OutputDim * rank).CopyTo(new Span<float>((void*)a, w.OutputDim * rank));
            new ReadOnlySpan<float>((void*)w.BHandle, rank * w.InputDim).CopyTo(new Span<float>((void*)b, rank * w.InputDim));
            bool isPlain = plainEvery > 0 && n++ % plainEvery == plainEvery - 1;
            if (isPlain) { adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, w.InputDim, w.OutputDim)); continue; }
            nint m = LoraAdapter.AllocAligned(w.OutputDim * 4L);
            var rng = new Random((int)Inkling2LoraFixture.StableSeed(seed, proj, layer + 1000));
            var gs = new double[w.OutputDim];
            var probe = new LoraLayerWeights(a, b, w.InputDim, w.OutputDim);
            for (int o = 0; o < w.OutputDim; o++)
            {
                double norm = Norm(fx.EffectiveRow(layer, proj, in probe, rank, scale, o));
                double mag = norm * (lo + (hi - lo) * rng.NextDouble());
                ((float*)m)[o] = (float)mag;
                gs[o] = (float)mag / norm;
            }
            g[(layer, proj)] = gs;
            adapter.AddLayerWeights(layer, proj, new LoraLayerWeights(a, b, w.InputDim, w.OutputDim, MagnitudeHandle: m));
        }
        plain.Dispose();
        return adapter;
    }

    /// <summary>
    /// Merges <paramref name="adapter"/> into this fixture's F32 weights with no hook code involved: a DoRA entry becomes <c>g (.) (K W0 + s dW) / K</c> per row (g from the stored magnitude),
    /// a plain entry <c>W0 + s dW / K</c> (the existing <see cref="Inkling2LoraFixture.Merge"/> contract).
    /// </summary>
    public static void MergeDora(this Inkling2LoraFixture fx, ILoraAdapter adapter)
    {
        int rank = adapter.Rank;
        float scale = adapter.Alpha / rank;
        foreach (var (layer, proj, _, w) in adapter.EnumerateWeights()!)
        {
            var (tensor, rowBase, k) = fx.Locate(layer, proj);
            var data = fx.Tensors[tensor].Data;
            for (int o = 0; o < w.OutputDim; o++)
            {
                var v = fx.EffectiveRow(layer, proj, in w, rank, scale, o);
                double g = w.HasMagnitude ? (double)(float)(Half)(float)(((float*)w.MagnitudeHandle)[o] / Norm(v)) : 1.0;   // g is STORED F16 by design (docs/LORA.md): the oracle holds the same rounding, so what is compared is the application, not the storage format (the weightless test bounds the rounding itself)
                for (int i = 0; i < w.InputDim; i++) data[(rowBase + o) * w.InputDim + i] = (float)(g * v[i] / k);
            }
        }
    }
}
