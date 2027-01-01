using System.Runtime.InteropServices;
using Architecture = DotLLM.Core.Configuration.Architecture;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Engine.KvCache;
using DotLLM.Core.Tensors;
using DotLLM.Models;
using DotLLM.Models.Gguf;
using Xunit;

namespace DotLLM.Tests.Unit.Models;

/// <summary>
/// GGUF <c>muse-glimmer</c> on the CPU backend (#2405). The forward is compared against an independent double-precision reference
/// written from llama.cpp's <c>muse-glimmer.cpp</c> (commit 79513e8fb). Every semantic the architecture adds has an ablation arm: the reference
/// is re-run with that one feature changed and the test asserts the ablated logits differ from the real model by far more than the parity
/// tolerance, so the fixture can tell right from wrong (and a production mutant that makes the model behave like an ablation fails the parity test).
/// </summary>
public sealed class MuseGlimmerGgufTests : IDisposable
{
    private readonly string _scratch = Path.Combine(Path.GetTempPath(), $"dotllm-muse-{Guid.NewGuid():N}");
    public MuseGlimmerGgufTests() => Directory.CreateDirectory(_scratch);
    public void Dispose() { try { Directory.Delete(_scratch, recursive: true); } catch { /* best-effort */ } }

    // 3 sliding : 1 global, window 4, prompt 12 tokens: the window cuts keys on the sliding layers; the global layer sees all 12.
    internal sealed record Cfg
    {
        public int Layers = 4, Hidden = 64, Heads = 4, KvHeads = 2, HeadDim = 16, Ffn = 96, Vocab = 96, Window = 4;
        public float RopeBase = 10000f, NormEps = 1e-5f, LogitScale = 3.0f, Softcap = 5.0f;
        public float SublayerScale = 1f;   // < 1 shrinks attn_output / ffn_down so the post-norm epsilon is observable
        public bool[] Sliding = [true, true, true, false];
        public uint Seed = 0x6d757365;
        public bool Q4KProjections = false;   // #2425: every projection as random Q4_K blocks (device-path tests only; the reference reads F32)
        public bool Q4KEmbedding = false;     // #2411: token_embd as random Q4_K blocks (Hidden % 256 == 0), for the hosts' quantized-table gathers
    }

    internal sealed class Layer
    {
        public required float[] AttnNorm, Q, K, V, Gate, O, QNorm, KNorm, PostAttnNorm, FfnNorm, FfnGate, FfnUp, FfnDown, PostFfnNorm;
    }

    internal sealed class W
    {
        public required Cfg C;
        public required float[] Embd, OutNorm, Output;
        public required Layer[] Layers;
    }

    internal static W BuildWeights(Cfg c)
    {
        var rng = new SyntheticGemma4Gguf.Xorshift(c.Seed);
        float[] Mat(long n, float s) { var f = new float[n]; for (long i = 0; i < n; i++) f[i] = rng.NextSigned(s); return f; }
        float[] Norm(int n) { var f = new float[n]; for (int i = 0; i < n; i++) f[i] = 1.0f + rng.NextSigned(0.3f); return f; }
        int qd = c.Heads * c.HeadDim, kvd = c.KvHeads * c.HeadDim;
        var layers = new Layer[c.Layers];
        for (int l = 0; l < c.Layers; l++)
            layers[l] = new Layer
            {
                AttnNorm = Norm(c.Hidden), Q = Mat((long)qd * c.Hidden, 0.6f), K = Mat((long)kvd * c.Hidden, 0.6f), V = Mat((long)kvd * c.Hidden, 0.5f),
                Gate = Mat((long)qd * c.Hidden, 0.8f),   // large enough that sigmoid is far from 1 and 0.5: the gate visibly changes the output
                O = Mat((long)c.Hidden * qd, 0.4f * c.SublayerScale), QNorm = Norm(c.HeadDim), KNorm = Norm(c.HeadDim),
                PostAttnNorm = Norm(c.Hidden), FfnNorm = Norm(c.Hidden),
                FfnGate = Mat((long)c.Ffn * c.Hidden, 0.3f), FfnUp = Mat((long)c.Ffn * c.Hidden, 0.3f),
                FfnDown = Mat((long)c.Hidden * c.Ffn, 0.3f * c.SublayerScale), PostFfnNorm = Norm(c.Hidden),
            };
        return new W { C = c, Embd = Mat((long)c.Vocab * c.Hidden, 0.5f), OutNorm = Norm(c.Hidden), Output = Mat((long)c.Vocab * c.Hidden, 0.5f), Layers = layers };
    }

    internal static byte[] Serialize(W wts, bool iq4nlProjections = false)
    {
        var c = wts.C;
        const string arch = "muse-glimmer";
        var w = new GgufWriter();
        w.AddString("general.architecture", arch);
        w.AddString("general.name", "synthetic-muse-glimmer");
        w.AddUInt32("general.alignment", 32);
        w.AddUInt32($"{arch}.context_length", 1024);
        w.AddUInt32($"{arch}.embedding_length", (uint)c.Hidden);
        w.AddUInt32($"{arch}.block_count", (uint)c.Layers);
        w.AddUInt32($"{arch}.feed_forward_length", (uint)c.Ffn);
        w.AddUInt32($"{arch}.attention.head_count", (uint)c.Heads);
        w.AddUInt32($"{arch}.attention.head_count_kv", (uint)c.KvHeads);
        w.AddUInt32($"{arch}.attention.key_length", (uint)c.HeadDim);
        w.AddUInt32($"{arch}.attention.value_length", (uint)c.HeadDim);
        w.AddFloat32($"{arch}.attention.layer_norm_rms_epsilon", c.NormEps);
        w.AddFloat32($"{arch}.rope.freq_base", c.RopeBase);
        w.AddUInt32($"{arch}.rope.dimension_count", (uint)c.HeadDim);
        w.AddUInt32($"{arch}.attention.sliding_window", (uint)c.Window);
        w.AddFloat32($"{arch}.final_logit_softcapping", c.Softcap);
        w.AddFloat32($"{arch}.logit_scale", c.LogitScale);
        w.AddBoolArray($"{arch}.attention.sliding_window_pattern", c.Sliding);
        w.AddString("tokenizer.ggml.model", "llama");
        var tokens = new string[c.Vocab]; var types = new int[c.Vocab];
        for (int i = 0; i < c.Vocab; i++) { tokens[i] = i switch { 0 => "<unk>", 1 => "<s>", 2 => "</s>", _ => $"tok{i}" }; types[i] = i == 0 ? 2 : i is 1 or 2 ? 3 : 1; }
        w.AddStringArray("tokenizer.ggml.tokens", tokens);
        w.AddFloat32Array("tokenizer.ggml.scores", new float[c.Vocab]);
        w.AddInt32Array("tokenizer.ggml.token_type", types);
        w.AddUInt32("tokenizer.ggml.bos_token_id", 1);
        w.AddUInt32("tokenizer.ggml.eos_token_id", 2);
        w.AddUInt32("tokenizer.ggml.unknown_token_id", 0);

        void Mat(string name, float[] f, params int[] dims)
        {
            // Projections (2-D, named attn_q/k/v/gate/output, ffn_*) as random Q4_K when asked; norms, embedding and head stay F32.
            if (c.Q4KProjections && dims.Length == 2 && name.StartsWith("blk.", StringComparison.Ordinal) && !name.Contains("norm", StringComparison.Ordinal))
            {
                w.AddTensor(name, dims, (uint)QuantizationType.Q4_K, RandomQ4K(dims[0], dims[1], Fnv(name) ^ c.Seed));
                return;
            }
            if (c.Q4KEmbedding && name == "token_embd.weight")
            {
                w.AddTensor(name, dims, (uint)QuantizationType.Q4_K, RandomQ4K(dims[0], dims[1], Fnv(name) ^ c.Seed));
                return;
            }
            w.AddTensor(name, dims, (uint)QuantizationType.F32, MemoryMarshal.AsBytes(f.AsSpan()).ToArray());
        }
        // #2421: the eight per-layer projections as IQ4_NL (an IQ-quant file); the norms, embedding and output head stay F32.
        void Proj(string name, float[] f, int inK, int outM)
        {
            if (!iq4nlProjections) { Mat(name, f, inK, outM); return; }
            w.AddTensor(name, [inK, outM], (uint)QuantizationType.IQ4_NL, Iq4Nl.Quantize(f, out _));
        }
        int qd = c.Heads * c.HeadDim, kvd = c.KvHeads * c.HeadDim;
        Mat("token_embd.weight", wts.Embd, c.Hidden, c.Vocab);
        for (int l = 0; l < c.Layers; l++)
        {
            var L = wts.Layers[l]; string p = $"blk.{l}";
            Mat($"{p}.attn_norm.weight", L.AttnNorm, c.Hidden);
            Proj($"{p}.attn_q.weight", L.Q, c.Hidden, qd);
            Proj($"{p}.attn_k.weight", L.K, c.Hidden, kvd);
            Proj($"{p}.attn_v.weight", L.V, c.Hidden, kvd);
            Proj($"{p}.attn_gate.weight", L.Gate, c.Hidden, qd);
            Proj($"{p}.attn_output.weight", L.O, qd, c.Hidden);
            Mat($"{p}.attn_q_norm.weight", L.QNorm, c.HeadDim);
            Mat($"{p}.attn_k_norm.weight", L.KNorm, c.HeadDim);
            Mat($"{p}.post_attention_norm.weight", L.PostAttnNorm, c.Hidden);
            Mat($"{p}.ffn_norm.weight", L.FfnNorm, c.Hidden);
            Proj($"{p}.ffn_gate.weight", L.FfnGate, c.Hidden, c.Ffn);
            Proj($"{p}.ffn_up.weight", L.FfnUp, c.Hidden, c.Ffn);
            Proj($"{p}.ffn_down.weight", L.FfnDown, c.Ffn, c.Hidden);
            Mat($"{p}.post_ffw_norm.weight", L.PostFfnNorm, c.Hidden);
        }
        Mat("output_norm.weight", wts.OutNorm, c.Hidden);
        Mat("output.weight", wts.Output, c.Hidden, c.Vocab);
        return w.Build();
    }


    /// <summary>IQ4_NL block quantizer (32 values: Half scale then 16 nibble bytes, low nibbles = elements 0..15), for the #2421 IQ-quant Glimmer fixture.</summary>
    internal static class Iq4Nl
    {
        private static readonly sbyte[] KValues = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

        /// <summary>Quantizes <paramref name="f"/> (rows of a multiple of 32); <paramref name="dequantized"/> is exactly what a reader decodes.</summary>
        public static byte[] Quantize(float[] f, out float[] dequantized)
        {
            const int B = 32, Bytes = 18;
            if (f.Length % B != 0) throw new ArgumentException("length is not a multiple of 32");
            var bytes = new byte[f.Length / B * Bytes]; dequantized = new float[f.Length];
            for (int blk = 0; blk < f.Length / B; blk++)
            {
                float amax = 0; for (int j = 0; j < B; j++) amax = Math.Max(amax, Math.Abs(f[blk * B + j]));
                Half d = (Half)(amax / 127f); float df = (float)d;
                BitConverter.TryWriteBytes(bytes.AsSpan(blk * Bytes, 2), d);
                for (int j = 0; j < B; j++)
                {
                    float x = df == 0 ? 0 : f[blk * B + j] / df; int best = 0; float bd = float.MaxValue;
                    for (int k = 0; k < 16; k++) { float e = Math.Abs(x - KValues[k]); if (e < bd) { bd = e; best = k; } }
                    int o = blk * Bytes + 2 + (j % 16);
                    bytes[o] |= (byte)(j < 16 ? best : best << 4);
                    dequantized[blk * B + j] = df * KValues[best];
                }
            }
            return bytes;
        }
    }

    /// <summary>The same weights as <see cref="Serialize"/> with <c>iq4nlProjections</c>, but with every projection replaced by its IQ4_NL round trip: the reference's input.</summary>
    internal static W DequantizeProjections(W src)
    {
        float[] D(float[] f) { Iq4Nl.Quantize(f, out var d); return d; }
        return new W
        {
            C = src.C, Embd = src.Embd, OutNorm = src.OutNorm, Output = src.Output,
            Layers = src.Layers.Select(L => new Layer
            {
                AttnNorm = L.AttnNorm, Q = D(L.Q), K = D(L.K), V = D(L.V), Gate = D(L.Gate), O = D(L.O), QNorm = L.QNorm, KNorm = L.KNorm,
                PostAttnNorm = L.PostAttnNorm, FfnNorm = L.FfnNorm, FfnGate = D(L.FfnGate), FfnUp = D(L.FfnUp), FfnDown = D(L.FfnDown), PostFfnNorm = L.PostFfnNorm,
            }).ToArray(),
        };
    }

    /// <summary>One knob per semantic; the default instance is llama.cpp's behaviour.</summary>
    internal sealed record Ref
    {
        public bool Gate = true;
        public bool RopeOnGlobal = false;          // llama.cpp: global layers are NoPE
        public bool SoftcapBeforeScale = false;    // llama.cpp: scale THEN softcap
        public int? Window = null;                 // null = cfg window, distance < window is visible
        public bool EmbeddingNorm = true;
        public double PostNormEps = 1e-8;
        public bool Softcap = true;
    }

    internal static double[] Forward(W wts, int[] toks, Ref r)
    {
        var c = wts.C; int H = c.Hidden, hd = c.HeadDim, nh = c.Heads, nkv = c.KvHeads, T = toks.Length, group = nh / nkv;
        int window = r.Window ?? c.Window;
        double[] RmsNorm(double[] x, float[]? w, double eps)
        {
            double ms = 0; foreach (var v in x) ms += v * v; ms /= x.Length; double s = 1.0 / Math.Sqrt(ms + eps);
            var o = new double[x.Length]; for (int i = 0; i < x.Length; i++) o[i] = x[i] * s * (w is null ? 1.0 : w[i]); return o;
        }
        double[] MatVec(float[] m, int outD, int inD, double[] x)
        {
            var o = new double[outD]; for (int i = 0; i < outD; i++) { double a = 0; for (int j = 0; j < inD; j++) a += (double)m[(long)i * inD + j] * x[j]; o[i] = a; } return o;
        }
        void Rope(double[] v, int off, int pos)   // NORM: adjacent pairs (2i, 2i+1), llama.cpp LLAMA_ROPE_TYPE_NORM
        {
            for (int i = 0; i < hd / 2; i++)
            {
                double th = pos * Math.Pow(c.RopeBase, -2.0 * i / hd), cs = Math.Cos(th), sn = Math.Sin(th);
                double a = v[off + 2 * i], b = v[off + 2 * i + 1];
                v[off + 2 * i] = a * cs - b * sn; v[off + 2 * i + 1] = a * sn + b * cs;
            }
        }
        var x = new double[T][];
        for (int t = 0; t < T; t++)
        {
            var e = new double[H]; for (int i = 0; i < H; i++) e[i] = wts.Embd[(long)toks[t] * H + i];
            x[t] = r.EmbeddingNorm ? RmsNorm(e, null, c.NormEps) : e;
        }
        for (int l = 0; l < c.Layers; l++)
        {
            var L = wts.Layers[l]; bool sliding = c.Sliding[l];
            var q = new double[T][]; var k = new double[T][]; var v = new double[T][]; var g = new double[T][];
            for (int t = 0; t < T; t++)
            {
                var n = RmsNorm(x[t], L.AttnNorm, c.NormEps);
                q[t] = MatVec(L.Q, nh * hd, H, n); k[t] = MatVec(L.K, nkv * hd, H, n); v[t] = MatVec(L.V, nkv * hd, H, n);
                g[t] = MatVec(L.Gate, nh * hd, H, n);
                for (int h = 0; h < nh; h++) { var s = RmsNorm(q[t][(h * hd)..((h + 1) * hd)], L.QNorm, c.NormEps); Array.Copy(s, 0, q[t], h * hd, hd); }
                for (int h = 0; h < nkv; h++) { var s = RmsNorm(k[t][(h * hd)..((h + 1) * hd)], L.KNorm, c.NormEps); Array.Copy(s, 0, k[t], h * hd, hd); }
                if (sliding || r.RopeOnGlobal)
                {
                    for (int h = 0; h < nh; h++) Rope(q[t], h * hd, t);
                    for (int h = 0; h < nkv; h++) Rope(k[t], h * hd, t);
                }
            }
            for (int t = 0; t < T; t++)
            {
                var ao = new double[nh * hd];
                for (int h = 0; h < nh; h++)
                {
                    int kh = h / group; var sc = new List<(int j, double s)>();
                    for (int j = 0; j <= t; j++)
                    {
                        if (sliding && t - j >= window) continue;   // llama.cpp LLAMA_SWA_TYPE_STANDARD: masked when pos - p0 >= n_swa
                        double d = 0; for (int i = 0; i < hd; i++) d += q[t][h * hd + i] * k[j][kh * hd + i];
                        sc.Add((j, d / Math.Sqrt(hd)));
                    }
                    double m = sc.Max(p => p.s), z = sc.Sum(p => Math.Exp(p.s - m));
                    foreach (var (j, s) in sc) { double p = Math.Exp(s - m) / z; for (int i = 0; i < hd; i++) ao[h * hd + i] += p * v[j][kh * hd + i]; }
                }
                if (r.Gate) for (int i = 0; i < ao.Length; i++) ao[i] *= 1.0 / (1.0 + Math.Exp(-g[t][i]));
                var o = MatVec(L.O, H, nh * hd, ao);
                o = RmsNorm(o, L.PostAttnNorm, r.PostNormEps);
                for (int i = 0; i < H; i++) x[t][i] += o[i];
            }
            for (int t = 0; t < T; t++)
            {
                var n = RmsNorm(x[t], L.FfnNorm, c.NormEps);
                var gt = MatVec(L.FfnGate, c.Ffn, H, n); var up = MatVec(L.FfnUp, c.Ffn, H, n);
                for (int i = 0; i < c.Ffn; i++) gt[i] = gt[i] / (1.0 + Math.Exp(-gt[i])) * up[i];
                var d = MatVec(L.FfnDown, H, c.Ffn, gt);
                d = RmsNorm(d, L.PostFfnNorm, r.PostNormEps);
                for (int i = 0; i < H; i++) x[t][i] += d[i];
            }
        }
        var fin = RmsNorm(x[T - 1], wts.OutNorm, c.NormEps);
        var logits = MatVec(wts.Output, c.Vocab, H, fin);
        for (int i = 0; i < logits.Length; i++)
        {
            if (!r.Softcap) { logits[i] *= c.LogitScale; continue; }
            logits[i] = r.SoftcapBeforeScale
                ? c.Softcap * Math.Tanh(logits[i] / c.Softcap) * c.LogitScale        // wrong order: cap then scale
                : c.Softcap * Math.Tanh(logits[i] * c.LogitScale / c.Softcap);        // llama.cpp: scale, then cap
        }
        return logits;
    }

    internal static readonly int[] Prompt = [1, 17, 5, 44, 9, 71, 30, 8, 55, 12, 63, 21];

    private static uint Fnv(string s) { uint h = 2166136261; foreach (char ch in s) h = (h ^ ch) * 16777619; return h | 1u; }

    /// <summary>
    /// Random Q4_K blocks for a <paramref name="k"/> x <paramref name="m"/> matrix: random scales / mins / quants with small super-block
    /// d and dmin (as the Vulkan Q4_K kernel tests build them), so every element is a valid, bounded weight.
    /// </summary>
    private static byte[] RandomQ4K(int k, int m, uint seed)
    {
        if (k % 256 != 0) throw new ArgumentException($"Q4_K needs k % 256 == 0, got {k}");
        var rng = new SyntheticGemma4Gguf.Xorshift(seed);
        long blocks = (long)m * (k / 256);
        var b = new byte[blocks * QuantFormat.Q4_KBlockBytes];
        for (long i = 0; i < b.Length; i += 4)
        {
            uint r = rng.NextUInt();
            for (int j = 0; j < 4 && i + j < b.Length; j++) b[i + j] = (byte)(r >> (8 * j));
        }
        for (long blk = 0; blk < blocks; blk++)
        {
            int o = (int)(blk * QuantFormat.Q4_KBlockBytes);
            BitConverter.TryWriteBytes(b.AsSpan(o, 2), (Half)(0.0001f + (rng.NextSigned(1f) + 1f) * 0.00015f));
            BitConverter.TryWriteBytes(b.AsSpan(o + 2, 2), (Half)(0.0001f + (rng.NextSigned(1f) + 1f) * 0.00015f));
        }
        return b;
    }

    /// <summary>
    /// #2425: a Glimmer file whose shapes reach the dense Vulkan host's large-K prefill paths: hidden 256, q width 256, FFN 6144 (at or above
    /// <c>CoopmatF16Gemm.MinK</c>), every projection Q4_K. Head scale 0.05 / cap 30 keep the logits in tanh's linear range so a wrong
    /// activation shows in them. Device-only: there is no reference for the random Q4_K weights; tests compare device paths with each other.
    /// </summary>
    internal static void WriteQ4KLargeFfnGguf(string path) => File.WriteAllBytes(path, Serialize(BuildWeights(new Cfg
    {
        Hidden = 256, Heads = 2, KvHeads = 1, HeadDim = 128, Ffn = 6144, Q4KProjections = true, LogitScale = 0.05f, Softcap = 30f,
    })));

    /// <summary>#2411: <see cref="WriteQ4KLargeFfnGguf"/> with the token embedding as Q4_K too (the split host's host-side row gather).</summary>
    internal static void WriteQ4KLargeFfnQ4KEmbeddingGguf(string path) => File.WriteAllBytes(path, Serialize(BuildWeights(new Cfg
    {
        Hidden = 256, Heads = 2, KvHeads = 1, HeadDim = 128, Ffn = 6144, Q4KProjections = true, Q4KEmbedding = true, LogitScale = 0.05f, Softcap = 30f,
    })));

    /// <summary>Writes the synthetic 4-layer [S,S,S,G] window-4 Muse Glimmer GGUF used by the device parity tests (#2410).</summary>
    internal static void WriteSyntheticGguf(string path) => File.WriteAllBytes(path, Serialize(BuildWeights(new Cfg())));

    /// <summary>As <see cref="WriteSyntheticGguf"/> with attn_output / ffn_down shrunk 1e-3x, so the 1e-8 post-norm epsilon is observable.</summary>
    internal static void WriteTinySublayerGguf(string path) => File.WriteAllBytes(path, Serialize(BuildWeights(new Cfg { SublayerScale = 1e-3f })));

    /// <summary>Reference for <see cref="WriteTinySublayerGguf"/> with the given post-norm epsilon.</summary>
    internal static double[] TinySublayerReference(int[] toks, double postNormEps = 1e-8)
        => Forward(BuildWeights(new Cfg { SublayerScale = 1e-3f }), toks, new Ref { PostNormEps = postNormEps });

    /// <summary>Last-row logits of the independent double-precision reference over <paramref name="toks"/> for the same synthetic file.</summary>
    internal static double[] ReferenceLastRowLogits(int[] toks) => Forward(BuildWeights(new Cfg()), toks, new Ref());

    /// <summary>The same reference with one semantic knocked out, for the device tests' "the ablation is distinguishable" arms.</summary>
    internal static double[] AblatedReferenceLastRowLogits(int[] toks, bool gate = true, bool ropeOnGlobal = false, bool softcapBeforeScale = false,
        int? window = null, bool embeddingNorm = true, double postNormEps = 1e-8)
        => Forward(BuildWeights(new Cfg()), toks, new Ref { Gate = gate, RopeOnGlobal = ropeOnGlobal, SoftcapBeforeScale = softcapBeforeScale, Window = window, EmbeddingNorm = embeddingNorm, PostNormEps = postNormEps });

    private static unsafe float[] LastRow(ITensor logits)
    {
        int rows = logits.Shape[0], vocab = logits.Shape[1]; var row = new float[vocab];
        new ReadOnlySpan<float>((float*)logits.DataPointer + (long)(rows - 1) * vocab, vocab).CopyTo(row); return row;
    }

    private (float[] Logits, ModelConfig Config) RunCpu(W wts, int[]? prompt = null)
    {
        prompt ??= Prompt;
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Serialize(wts));
        var (model, gguf, config) = ModelLoader.LoadFromGguf(path, ThreadingConfig.SingleThreaded);
        using (gguf) using (model)
        {
            using ITensor logits = model.Forward(prompt, Enumerable.Range(0, prompt.Length).ToArray(), deviceId: -1);
            return (LastRow(logits), config);
        }
    }

    internal static double MaxAbsDiff(float[] a, double[] b) { double m = 0; for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i])); return m; }

    private const double Tol = 2e-3;       // parity tolerance (F32 model vs double reference)
    private const double Separation = 5e-2; // an ablated reference must be at least this far from the real model

    [Fact]
    public void Extract_MapsGateNopeSwaPatternAndHead()
    {
        var wts = BuildWeights(new Cfg());
        var (_, cfg) = RunCpu(wts);
        Assert.Equal(Architecture.MuseGlimmer, cfg.Architecture);
        Assert.Equal(RoPEType.Norm, cfg.RoPEConfig!.Value.Type);
        Assert.Equal(new[] { 3 }, cfg.NoRopeLayers!.ToArray());                       // global layers are NoPE
        Assert.Equal(new int?[] { 4, 4, 4, null }, cfg.PerLayerSlidingWindow!.ToArray());
        Assert.Equal(5.0f, cfg.FinalLogitSoftcap);
        Assert.Equal(3.0f, cfg.MuseGlimmer!.LogitScale);
        Assert.Null(cfg.EmbeddingScale);                                                // no sqrt(hidden) scale: an unscaled RMS-norm instead
        Assert.True(cfg.UseQkNorm);
    }

    [Fact]
    public void Forward_MatchesIndependentReference()
    {
        var wts = BuildWeights(new Cfg());
        var (logits, _) = RunCpu(wts);
        Assert.True(MaxAbsDiff(logits, Forward(wts, Prompt, new Ref())) < Tol);
    }

    [Fact]
    public void Forward_MatchesReference_WhenSublayersAreTiny_PostNormEpsilonIs1e8()
    {
        var wts = BuildWeights(new Cfg { SublayerScale = 1e-4f });
        var (logits, _) = RunCpu(wts);
        Assert.True(MaxAbsDiff(logits, Forward(wts, Prompt, new Ref())) < Tol);
        Assert.True(MaxAbsDiff(logits, Forward(wts, Prompt, new Ref { PostNormEps = 1e-5 })) > Separation, "fixture cannot see the post-norm epsilon");
    }

    [Fact] public void Ablation_GateOff_IsDistinguishable() => AssertSeparated(new Ref { Gate = false });
    [Fact] public void Ablation_RopeOnGlobalLayers_IsDistinguishable() => AssertSeparated(new Ref { RopeOnGlobal = true });
    [Fact] public void Ablation_SoftcapBeforeScale_IsDistinguishable() => AssertSeparated(new Ref { SoftcapBeforeScale = true });
    [Fact] public void Ablation_NoSoftcap_IsDistinguishable() => AssertSeparated(new Ref { Softcap = false });
    [Fact] public void Ablation_NoEmbeddingNorm_IsDistinguishable() => AssertSeparated(new Ref { EmbeddingNorm = false });
    [Fact] public void Ablation_WiderWindow_IsDistinguishable() => AssertSeparated(new Ref { Window = 5 });   // off-by-one in the SWA mask
    [Fact] public void Ablation_NarrowerWindow_IsDistinguishable() => AssertSeparated(new Ref { Window = 3 });
    [Fact] public void Ablation_NoWindow_IsDistinguishable() => AssertSeparated(new Ref { Window = 1000 });

    private void AssertSeparated(Ref ablated)
    {
        var wts = BuildWeights(new Cfg());
        var (logits, _) = RunCpu(wts);
        Assert.True(MaxAbsDiff(logits, Forward(wts, Prompt, new Ref())) < Tol);   // control: the real reference still matches
        Assert.True(MaxAbsDiff(logits, Forward(wts, Prompt, ablated)) > Separation, $"ablation {ablated} is not observable");
    }

    /// <summary>
    /// Compact sliding-window KV (#1169): the window-4 layers keep a 134-row buffer, so a 200-token stream compacts the ring (the base advances) and a
    /// single 150-token chunk overflows it. Both must match the independent full-sequence reference, which sees every position.
    /// </summary>
    [Theory]
    [InlineData(8, true)]    // short prefill, then 192 single-token decodes: compaction at the 134-row boundary
    [InlineData(150, true)]  // one chunk larger than the ring, then 50 decodes
    [InlineData(8, false)]   // full-length baseline (must also match; proves the reference, not the ring)
    public void Forward_CompactRingKv_MatchesReference_AcrossCompactions(int prefill, bool compact)
    {
        var rng = new Random(7);
        int[] toks = Enumerable.Range(0, 200).Select(_ => rng.Next(1, 96)).ToArray();
        var wts = BuildWeights(new Cfg());
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Serialize(wts));
        var (model, gguf, config) = ModelLoader.LoadFromGguf(path, ThreadingConfig.SingleThreaded);
        using (gguf) using (model)
        {
            Assert.True(model.SupportsCompactSlidingKv);
            var geo = KvGeometry.FromConfig(config, compact);
            using var cache = new SimpleKvCache(geo, toks.Length + 1);
            if (compact) Assert.True(((IWindowedKvCache)cache).RowBaseOf(0) == 0 && geo.SlidingWindowOf(0) == 4);
            using (model.Forward(toks[..prefill], Enumerable.Range(0, prefill).ToArray(), -1, cache)) { }
            float[] last = [];
            for (int t = prefill; t < toks.Length; t++)
            {
                using ITensor lg = model.Forward(toks.AsSpan(t, 1), [t], -1, cache);
                last = LastRow(lg);
            }
            if (compact) Assert.True(((IWindowedKvCache)cache).RowBaseOf(0) > 0, "the ring never compacted: the test would not see the base logic");
            Assert.True(MaxAbsDiff(last, Forward(wts, toks, new Ref())) < Tol);
        }
    }

    /// <summary>#2421: an IQ4_NL-projection Glimmer file on the CPU host takes the generic path (no IQ-specific whole-forward) and matches the reference over the round-tripped weights.</summary>
    [Fact]
    public void IqQuantGlimmer_Cpu_Cacheless_MatchesReferenceOverDequantizedWeights()
    {
        var wts = BuildWeights(new Cfg());
        string path = Path.Combine(_scratch, $"muse-iq-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Serialize(wts, iq4nlProjections: true));
        var (model, gguf, _) = ModelLoader.LoadFromGguf(path, ThreadingConfig.SingleThreaded);
        using (gguf) using (model)
        {
            using ITensor lg = model.Forward(Prompt, Enumerable.Range(0, Prompt.Length).ToArray(), -1, null);
            var reference = Forward(DequantizeProjections(wts), Prompt, new Ref());
            double d = MaxAbsDiff(LastRow(lg), reference);
            Assert.True(d < 5e-2, $"max diff {d:E3}");   // the CPU quantizes activations to Q8_1 for the packed dot
            // Control: the un-quantized reference is farther off, so the test sees the weights really are IQ4_NL.
            Assert.True(MaxAbsDiff(LastRow(lg), Forward(wts, Prompt, new Ref())) > d);
        }
    }

    [Fact]
    public void Forward_IncrementalDecodeWithKvCache_MatchesPrefill()
    {
        var wts = BuildWeights(new Cfg());
        string path = Path.Combine(_scratch, $"muse-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Serialize(wts));
        var (model, gguf, config) = ModelLoader.LoadFromGguf(path, ThreadingConfig.SingleThreaded);
        using (gguf) using (model)
        {
            using var cache = new SimpleKvCache(KvGeometry.FromConfig(config), Prompt.Length + 1);
            float[] last = [];
            // 8-token prefill, then single-token decode steps (the decode path takes the non-fused QKV branch because of the gate).
            using (model.Forward(Prompt[..8], Enumerable.Range(0, 8).ToArray(), -1, cache)) { }
            for (int t = 8; t < Prompt.Length; t++)
            {
                using ITensor lg = model.Forward(Prompt.AsSpan(t, 1), [t], -1, cache);
                last = LastRow(lg);
            }
            Assert.True(MaxAbsDiff(last, Forward(wts, Prompt, new Ref())) < Tol);
        }
    }
}
