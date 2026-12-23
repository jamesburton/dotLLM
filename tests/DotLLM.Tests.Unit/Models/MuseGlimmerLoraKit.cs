using DotLLM.Core.Lora;
using DotLLM.Models.Gguf;
using Cfg = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Cfg;
using Layer = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.Layer;
using W = DotLLM.Tests.Unit.Models.MuseGlimmerGgufTests.W;

namespace DotLLM.Tests.Unit.Models;

/// <summary>
/// Synthetic runtime-LoRA adapters for the synthetic <c>muse-glimmer</c> GGUF (#2418, epic #2404) and the merged-weights oracle they are compared with:
/// <c>W' = W + (alpha / rank) * A * B</c>, written into a copy of the fixture weights, so a model loaded from the merged GGUF is the reference every device must
/// reproduce when it applies the same factors at runtime. Factors are stated in the base's own (llama.cpp GGUF) row order, as <see cref="LoraQkRowOrder.LlamaCppPermuted"/>.
/// </summary>
internal static class MuseGlimmerLoraKit
{
    /// <summary>Every site of a Muse Glimmer layer. <c>attn_gate</c> is the gated-attention gate (hidden to heads x head_dim).</summary>
    public static readonly string[] AllSites = ["q_proj", "k_proj", "v_proj", "o_proj", "attn_gate", "gate_proj", "up_proj", "down_proj"];

    public const int Rank = 4;
    public const float Alpha = 4f;   // scale 1

    /// <summary>(input, output) width of <paramref name="site"/>.</summary>
    public static (int In, int Out) Dims(Cfg c, string site)
    {
        int qd = c.Heads * c.HeadDim, kvd = c.KvHeads * c.HeadDim;
        return site switch
        {
            "q_proj" => (c.Hidden, qd),
            "k_proj" or "v_proj" => (c.Hidden, kvd),
            "attn_gate" => (c.Hidden, qd),
            "o_proj" => (qd, c.Hidden),
            "gate_proj" or "up_proj" => (c.Hidden, c.Ffn),
            "down_proj" => (c.Ffn, c.Hidden),
            _ => throw new ArgumentException(site),
        };
    }

    /// <summary>The factors of one site: A is [out, rank], B is [rank, in], both row-major (the runtime's layout).</summary>
    public sealed record Factors(float[] A, float[] B, float[]? M = null);

    /// <summary>Seeded factors for every (layer, site) in <paramref name="layers"/> x <paramref name="sites"/>.</summary>
    public static Dictionary<(int Layer, string Site), Factors> MakeFactors(Cfg c, IEnumerable<string> sites, IEnumerable<int> layers, int seed, float amplitude = 0.5f)
    {
        var map = new Dictionary<(int, string), Factors>();
        var rng = new SyntheticGemma4Gguf.Xorshift((uint)seed);
        foreach (int l in layers)
            foreach (string s in sites)
            {
                var (i, o) = Dims(c, s);
                var a = new float[o * Rank]; var b = new float[Rank * i];
                for (int k = 0; k < a.Length; k++) a[k] = rng.NextSigned(amplitude);
                for (int k = 0; k < b.Length; k++) b[k] = rng.NextSigned(amplitude);
                map[(l, s)] = new Factors(a, b);
            }
        return map;
    }

    /// <summary>The factors moved to another layer (the "wrong layer" mutant: same shapes, same values, different place).</summary>
    public static Dictionary<(int Layer, string Site), Factors> ShiftLayers(Dictionary<(int Layer, string Site), Factors> f, int layers, int by)
        => f.ToDictionary(kv => ((kv.Key.Layer + by) % layers, kv.Key.Site), kv => kv.Value);

    /// <summary>Builds the runtime adapter (the loader's storage: native F32 A / B).</summary>
    public static unsafe LoraAdapter BuildAdapter(Dictionary<(int Layer, string Site), Factors> f, Cfg c, string name = "glimmer-lora", float alpha = Alpha, LoraQkRowOrder order = LoraQkRowOrder.LlamaCppPermuted)
    {
        var ad = new LoraAdapter(name, Rank, alpha, f.Keys.Select(k => k.Site).Distinct().ToArray()) { QkRowOrder = order };
        foreach (var ((l, s), fa) in f)
        {
            var (i, o) = Dims(c, s);
            nint aH = LoraAdapter.AllocAligned(o * Rank), bH = LoraAdapter.AllocAligned(Rank * i);
            fa.A.AsSpan().CopyTo(new Span<float>((void*)aH, fa.A.Length));
            fa.B.AsSpan().CopyTo(new Span<float>((void*)bH, fa.B.Length));
            nint mH = 0;
            if (fa.M is not null) { mH = LoraAdapter.AllocAligned(o); fa.M.AsSpan().CopyTo(new Span<float>((void*)mH, o)); }
            ad.AddLayerWeights(l, s, new LoraLayerWeights(aH, bH, i, o, MagnitudeHandle: mH));
        }
        return ad;
    }

    /// <summary>A copy of <paramref name="w"/> with <c>(alpha / rank) * A * B</c> added into each adapted site (double accumulation, rounded once to F32).</summary>
    public static W Merge(W w, Dictionary<(int Layer, string Site), Factors> f, float alpha = Alpha)
    {
        var c = w.C;
        float scale = alpha / Rank;
        var layers = new Layer[w.Layers.Length];
        for (int l = 0; l < layers.Length; l++)
        {
            var src = w.Layers[l];
            float[] Site(string s, float[] orig)
            {
                if (!f.TryGetValue((l, s), out var fa)) return orig;
                var (i, o) = Dims(c, s);
                var m = (float[])orig.Clone();
                for (int r = 0; r < o; r++)
                    for (int col = 0; col < i; col++)
                    {
                        double d = 0;
                        for (int k = 0; k < Rank; k++) d += (double)fa.A[r * Rank + k] * fa.B[k * i + col];
                        m[(long)r * i + col] = (float)(orig[(long)r * i + col] + scale * d);
                    }
                return m;
            }
            layers[l] = new Layer
            {
                AttnNorm = src.AttnNorm, Q = Site("q_proj", src.Q), K = Site("k_proj", src.K), V = Site("v_proj", src.V), Gate = Site("attn_gate", src.Gate),
                O = Site("o_proj", src.O), QNorm = src.QNorm, KNorm = src.KNorm, PostAttnNorm = src.PostAttnNorm, FfnNorm = src.FfnNorm,
                FfnGate = Site("gate_proj", src.FfnGate), FfnUp = Site("up_proj", src.FfnUp), FfnDown = Site("down_proj", src.FfnDown), PostFfnNorm = src.PostFfnNorm,
            };
        }
        return new W { C = c, Embd = w.Embd, OutNorm = w.OutNorm, Output = w.Output, Layers = layers };
    }

    /// <summary>The same factors with a DoRA magnitude per output row: <paramref name="lo"/>..<paramref name="hi"/> x the true row norm of <c>W0 + scale*A*B</c> (double), so g is far from 1.</summary>
    public static Dictionary<(int Layer, string Site), Factors> WithMagnitudes(W w, Dictionary<(int Layer, string Site), Factors> f, float alpha = Alpha, int seed = 9, float lo = 0.4f, float hi = 2.5f)
    {
        var c = w.C; float scale = alpha / Rank; var rng = new Random(seed);
        var o2 = new Dictionary<(int, string), Factors>();
        foreach (var ((l, s), fa) in f)
        {
            var (i, o) = Dims(c, s);
            float[] orig = BaseOf(w.Layers[l], s);
            var m = new float[o];
            for (int r = 0; r < o; r++)
            {
                double ss = 0;
                for (int col = 0; col < i; col++)
                {
                    double d = 0; for (int k = 0; k < Rank; k++) d += (double)fa.A[r * Rank + k] * fa.B[k * i + col];
                    double v = orig[(long)r * i + col] + scale * d; ss += v * v;
                }
                m[r] = (float)(Math.Sqrt(ss) * (lo + (hi - lo) * rng.NextDouble()));
            }
            o2[(l, s)] = fa with { M = m };
        }
        return o2;
    }

    private static float[] BaseOf(Layer l, string s) => s switch
    {
        "q_proj" => l.Q, "k_proj" => l.K, "v_proj" => l.V, "attn_gate" => l.Gate, "o_proj" => l.O, "gate_proj" => l.FfnGate, "up_proj" => l.FfnUp, "down_proj" => l.FfnDown,
        _ => throw new ArgumentException(s),
    };

    /// <summary>A copy of <paramref name="w"/> with each DoRA site replaced by <c>g (.) (W0 + scale*A*B)</c>, <c>g = m / row norm</c> in double, rounded to F16 as the host stores it.</summary>
    public static W MergeDora(W w, Dictionary<(int Layer, string Site), Factors> f, float alpha = Alpha)
    {
        var c = w.C; float scale = alpha / Rank;
        var layers = new Layer[w.Layers.Length];
        for (int l = 0; l < layers.Length; l++)
        {
            var src = w.Layers[l];
            float[] Site(string s, float[] orig)
            {
                if (!f.TryGetValue((l, s), out var fa)) return orig;
                var (i, o) = Dims(c, s);
                var m = (float[])orig.Clone();
                for (int r = 0; r < o; r++)
                {
                    var eff = new double[i]; double ss = 0;
                    for (int col = 0; col < i; col++)
                    {
                        double d = 0; for (int k = 0; k < Rank; k++) d += (double)fa.A[r * Rank + k] * fa.B[k * i + col];
                        eff[col] = orig[(long)r * i + col] + scale * d; ss += eff[col] * eff[col];
                    }
                    double g = ss == 0 ? 1.0 : (double)(Half)(float)(fa.M![r] / Math.Sqrt(ss));   // zero effective row: g = 1 (DoraGRule)
                    for (int col = 0; col < i; col++) m[(long)r * i + col] = (float)(g * eff[col]);
                }
                return m;
            }
            layers[l] = new Layer
            {
                AttnNorm = src.AttnNorm, Q = Site("q_proj", src.Q), K = Site("k_proj", src.K), V = Site("v_proj", src.V), Gate = Site("attn_gate", src.Gate),
                O = Site("o_proj", src.O), QNorm = src.QNorm, KNorm = src.KNorm, PostAttnNorm = src.PostAttnNorm, FfnNorm = src.FfnNorm,
                FfnGate = Site("gate_proj", src.FfnGate), FfnUp = Site("up_proj", src.FfnUp), FfnDown = Site("down_proj", src.FfnDown), PostFfnNorm = src.PostFfnNorm,
            };
        }
        return new W { C = c, Embd = w.Embd, OutNorm = w.OutNorm, Output = w.Output, Layers = layers };
    }
}
