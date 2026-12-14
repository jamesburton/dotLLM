using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;

namespace DotLLM.Models.Gguf;

/// <summary>
/// Deterministic tiny embedding-encoder GGUF fixtures (#2163): <c>bert</c> (learned positions, biased GELU FFN, separate q/k/v), <c>nomic-bert</c> (RoPE, fused
/// <c>attn_qkv</c>, SwiGLU FFN, no biases) and <c>gemma-embedding</c> (bidirectional Gemma 3 tower, head_dim 256, mean pooling). Dimensions satisfy the Vulkan encoders'
/// shape rules (hidden % 64, ffn % 32, head_dim 32 / 256), so the SAME bytes load on the CPU model and on both Vulkan encoders; weights are F32 or F16 (F16 is read in place by
/// the Vulkan GEMM). No tokenizer is written: callers feed token ids.
/// </summary>
public static class SyntheticEncoderGguf
{
    /// <summary>Vocabulary size of every fixture.</summary>
    public const int Vocab = 48;

    /// <summary>Hidden size of every fixture.</summary>
    public const int Hidden = 64;

    /// <summary>Layer count of every fixture.</summary>
    public const int Layers = 4;

    /// <summary>Dimensions of one fixture flavour.</summary>
    /// <param name="Arch">GGUF architecture string.</param>
    /// <param name="Heads">Attention heads.</param>
    /// <param name="KvHeads">KV heads.</param>
    /// <param name="HeadDim">Head dim.</param>
    /// <param name="Ff">FFN width.</param>
    public readonly record struct Dims(string Arch, int Heads, int KvHeads, int HeadDim, int Ff)
    {
        /// <summary>Q width.</summary>
        public int QDim => Heads * HeadDim;
        /// <summary>K / V width.</summary>
        public int KvDim => KvHeads * HeadDim;
    }

    /// <summary>The <c>bert</c> flavour.</summary>
    public static readonly Dims Bert = new("bert", 2, 2, 32, 128);

    /// <summary>The <c>nomic-bert</c> flavour.</summary>
    public static readonly Dims NomicBert = new("nomic-bert", 2, 2, 32, 128);

    /// <summary>The <c>gemma-embedding</c> flavour (2 heads, 1 KV head, head_dim 256).</summary>
    public static readonly Dims GemmaEmbedding = new("gemma-embedding", 2, 1, 256, 128);

    /// <summary>Builds the fixture bytes.</summary>
    /// <param name="d">Flavour (<see cref="Bert"/>, <see cref="NomicBert"/>, <see cref="GemmaEmbedding"/>).</param>
    /// <param name="seed">Xorshift seed.</param>
    /// <param name="weightType">F32 or F16 for the projection weights (norms, biases and embeddings stay F32).</param>
    /// <param name="transform">
    /// Optional per-projection-weight rewrite <c>(tensor name, row-major [out, in] values) -> values</c>, applied after generation and before storage. It must not draw from any RNG:
    /// the merged-weights oracle of the LoRA tests adds <c>(alpha / rank) A B</c> to the base weights through it, so the merged model is the base model's exact bytes plus the delta.
    /// </param>
    public static byte[] Build(Dims d, uint seed = 0x2163u, QuantizationType weightType = QuantizationType.F32, Func<string, float[], float[]>? transform = null)
    {
        if (weightType is not (QuantizationType.F32 or QuantizationType.F16)) throw new ArgumentOutOfRangeException(nameof(weightType));
        bool gemma = d.Arch == "gemma-embedding", nomic = d.Arch == "nomic-bert";
        var w = new GgufWriter();
        var rng = new SyntheticGemma4Gguf.Xorshift(seed);
        string a = d.Arch;
        w.AddString("general.architecture", a);
        w.AddString("general.name", $"synthetic-{a}-tiny");
        w.AddUInt32("general.alignment", 32);
        w.AddUInt32($"{a}.context_length", 32);
        w.AddUInt32($"{a}.embedding_length", Hidden);
        w.AddUInt32($"{a}.block_count", Layers);
        w.AddUInt32($"{a}.feed_forward_length", (uint)d.Ff);
        w.AddUInt32($"{a}.attention.head_count", (uint)d.Heads);
        w.AddUInt32($"{a}.vocab_size", Vocab);
        w.AddUInt32($"{a}.pooling_type", 1);   // mean
        if (gemma)
        {
            w.AddUInt32($"{a}.attention.head_count_kv", (uint)d.KvHeads);
            w.AddUInt32($"{a}.attention.key_length", (uint)d.HeadDim);
            w.AddFloat32($"{a}.attention.layer_norm_rms_epsilon", 1e-6f);
            w.AddFloat32($"{a}.rope.freq_base", 10000.0f);
            w.AddUInt32($"{a}.rope.dimension_count", (uint)d.HeadDim);
        }
        else
        {
            w.AddFloat32($"{a}.attention.layer_norm_epsilon", 1e-12f);
            if (nomic)
            {
                w.AddFloat32($"{a}.rope.freq_base", 1000.0f);
                w.AddUInt32($"{a}.rope.dimension_count", (uint)d.HeadDim);
            }
        }

        float[] Vec(int n, float scale) { var f = new float[n]; for (int i = 0; i < n; i++) f[i] = rng.NextSigned(scale); return f; }
        float[] Gain(int n) { var f = new float[n]; for (int i = 0; i < n; i++) f[i] = 1f + rng.NextSigned(0.05f); return f; }
        void F32(string name, int[] dims, float[] v) => w.AddTensor(name, dims, (uint)QuantizationType.F32, MemoryMarshal.AsBytes(v.AsSpan()).ToArray());
        void Mat(string name, int k, int m, float scale)
        {
            var v = Vec(k * m, scale);
            if (transform is not null) v = transform(name, v);
            if (weightType == QuantizationType.F32) { F32(name, [k, m], v); return; }
            var h = new Half[v.Length];
            for (int i = 0; i < v.Length; i++) h[i] = (Half)v[i];
            w.AddTensor(name, [k, m], (uint)QuantizationType.F16, MemoryMarshal.AsBytes(h.AsSpan()).ToArray());
        }

        AddTokenizer(w);
        { var te = Vec(Hidden * Vocab, 0.5f); F32("token_embd.weight", [Hidden, Vocab], transform is null ? te : transform("token_embd.weight", te)); }   // #2333: the merged-weights oracle covers the embedding table too (MergeTransform ignores names it does not know)
        if (!gemma)
        {
            F32("token_types.weight", [Hidden, 2], Vec(Hidden * 2, 0.1f));
            if (!nomic) F32("position_embd.weight", [Hidden, 32], Vec(Hidden * 32, 0.1f));
            F32("token_embd_norm.weight", [Hidden], Gain(Hidden));
            F32("token_embd_norm.bias", [Hidden], Vec(Hidden, 0.05f));
        }
        else F32("output_norm.weight", [Hidden], Gain(Hidden));

        for (int l = 0; l < Layers; l++)
        {
            string p = $"blk.{l}.";
            if (gemma)
            {
                Mat(p + "attn_q.weight", Hidden, d.QDim, 0.12f);
                Mat(p + "attn_k.weight", Hidden, d.KvDim, 0.12f);
                Mat(p + "attn_v.weight", Hidden, d.KvDim, 0.12f);
                Mat(p + "attn_output.weight", d.QDim, Hidden, 0.05f);
                F32(p + "attn_norm.weight", [Hidden], Gain(Hidden));
                F32(p + "attn_q_norm.weight", [d.HeadDim], Gain(d.HeadDim));
                F32(p + "attn_k_norm.weight", [d.HeadDim], Gain(d.HeadDim));
                F32(p + "post_attention_norm.weight", [Hidden], Gain(Hidden));
                F32(p + "ffn_norm.weight", [Hidden], Gain(Hidden));
                Mat(p + "ffn_gate.weight", Hidden, d.Ff, 0.12f);
                Mat(p + "ffn_up.weight", Hidden, d.Ff, 0.12f);
                Mat(p + "ffn_down.weight", d.Ff, Hidden, 0.12f);
                F32(p + "post_ffw_norm.weight", [Hidden], Gain(Hidden));
                continue;
            }
            if (nomic)
            {
                Mat(p + "attn_qkv.weight", Hidden, 3 * Hidden, 0.12f);
                Mat(p + "attn_output.weight", Hidden, Hidden, 0.12f);
                Mat(p + "ffn_up.weight", Hidden, d.Ff, 0.12f);
                Mat(p + "ffn_gate.weight", Hidden, d.Ff, 0.12f);
                Mat(p + "ffn_down.weight", d.Ff, Hidden, 0.12f);
            }
            else
            {
                foreach (string s in new[] { "attn_q", "attn_k", "attn_v", "attn_output" })
                {
                    Mat($"{p}{s}.weight", Hidden, Hidden, 0.12f);
                    F32($"{p}{s}.bias", [Hidden], Vec(Hidden, 0.05f));
                }
                Mat(p + "ffn_up.weight", Hidden, d.Ff, 0.12f);
                F32(p + "ffn_up.bias", [d.Ff], Vec(d.Ff, 0.05f));
                Mat(p + "ffn_down.weight", d.Ff, Hidden, 0.12f);
                F32(p + "ffn_down.bias", [Hidden], Vec(Hidden, 0.05f));
            }
            F32(p + "attn_output_norm.weight", [Hidden], Gain(Hidden));
            F32(p + "attn_output_norm.bias", [Hidden], Vec(Hidden, 0.05f));
            F32(p + "layer_output_norm.weight", [Hidden], Gain(Hidden));
            F32(p + "layer_output_norm.bias", [Hidden], Vec(Hidden, 0.05f));
        }
        return w.Build();
    }

    /// <summary>The adapter sites of a flavour: every layer, attention q/k/v/o plus the FFN linears the flavour has (gate: nomic-bert, EmbeddingGemma; no gate on bert).</summary>
    public static IReadOnlyList<(string Proj, int In, int Out)> Sites(Dims d)
    {
        var sites = new List<(string, int, int)>
        {
            ("q_proj", Hidden, d.QDim), ("k_proj", Hidden, d.KvDim), ("v_proj", Hidden, d.KvDim), ("o_proj", d.QDim, Hidden),
            ("up_proj", Hidden, d.Ff), ("down_proj", d.Ff, Hidden),
        };
        if (d.Arch != "bert") sites.Add(("gate_proj", Hidden, d.Ff));
        return sites;
    }

    /// <summary>
    /// A deterministic F32 adapter on every site of every layer (non-square: the FFN and Gemma q/o widths differ from the hidden size), factors uniform in +-<paramref name="factorScale"/>.
    /// </summary>
    /// <param name="d">Flavour.</param>
    /// <param name="rank">LoRA rank (any positive value; no cap).</param>
    /// <param name="alpha">LoRA alpha (the delta scale is <c>alpha / rank</c>).</param>
    /// <param name="seed">PRNG seed.</param>
    /// <param name="factorScale">Magnitude of the A / B factors.</param>
    /// <param name="sites">Restrict to these projection names (default: all).</param>
    /// <param name="name">Adapter name.</param>
    /// <param name="siteRankOf">Optional per-site rank (layer, proj); the sites that differ from <c>rank</c> (the adapter maximum) carry their own rank and scale alpha / rank (#2172).</param>
    public static unsafe LoraAdapter BuildAdapter(Dims d, int rank, float alpha, uint seed, float factorScale = 0.2f, IReadOnlyCollection<string>? sites = null, string name = "enc-lora", Func<int, string, int>? siteRankOf = null)
    {
        var rng = new SyntheticGemma4Gguf.Xorshift(seed);
        var all = Sites(d);
        var chosen = all.Where(x => sites is null || sites.Contains(x.Proj)).ToArray();
        var adapter = new LoraAdapter(name, rank, alpha, chosen.Select(x => x.Proj).Distinct().ToArray());
        for (int l = 0; l < Layers; l++)
            foreach (var (proj, inDim, outDim) in chosen)
            {
                // A site of another rank (#2172) carries its own rank and the llama.cpp scale alpha / its rank; <paramref name="rank"/> is then the adapter maximum.
                int sr = siteRankOf?.Invoke(l, proj) ?? rank;
                nint b = LoraAdapter.AllocAligned((long)sr * inDim), a = LoraAdapter.AllocAligned((long)outDim * sr);
                for (long i = 0; i < (long)sr * inDim; i++) ((float*)b)[i] = rng.NextSigned(factorScale);
                for (long i = 0; i < (long)outDim * sr; i++) ((float*)a)[i] = rng.NextSigned(factorScale);
                adapter.AddLayerWeights(l, proj, sr == rank ? new LoraLayerWeights(a, b, inDim, outDim)
                    : new LoraLayerWeights(a, b, inDim, outDim, SiteRank: sr, SiteScale: alpha / sr));
            }
        return adapter;
    }

    /// <summary>
    /// The merged-weights oracle: a <see cref="Build"/> <c>transform</c> that adds <c>(alpha / rank) A B</c> of every site of <paramref name="adapter"/> into the matching base weight
    /// (the fused nomic-bert <c>attn_qkv</c> takes the q / k / v deltas in its three row ranges), in double precision, so a model built from it is the adapter applied exactly.
    /// </summary>
    /// <param name="adapter">An F32 adapter (<see cref="BuildAdapter"/>).</param>
    /// <param name="d">Flavour.</param>
    /// <param name="layerOffset">Applies layer L's factors to layer L + this (a deliberately wrong merge for oracle-sensitivity checks); 0 = correct.</param>
    /// <param name="perSite">False = the deliberately wrong merge: every site at the adapter-level scale alpha / rank.</param>
    public static unsafe Func<string, float[], float[]> MergeTransform(ILoraAdapter adapter, Dims d, int layerOffset = 0, bool perSite = true)
    {
        return (name, w) =>
        {
            // "blk.{L}.{site}.weight"
            var parts = name.Split('.');
            if (parts.Length != 4 || parts[0] != "blk" || !int.TryParse(parts[1], out int layer)) return w;
            string[]? projs = parts[2] switch
            {
                "attn_q" => ["q_proj"], "attn_k" => ["k_proj"], "attn_v" => ["v_proj"], "attn_output" => ["o_proj"],
                "ffn_up" => ["up_proj"], "ffn_gate" => ["gate_proj"], "ffn_down" => ["down_proj"],
                "attn_qkv" => ["q_proj", "k_proj", "v_proj"],
                _ => null,
            };
            if (projs is null) return w;
            var merged = (float[])w.Clone();
            int rowBase = 0;
            foreach (string proj in projs)
            {
                var lw = adapter.GetLayerWeights(layer + layerOffset, proj);
                if (lw is not { } f) { rowBase += Hidden; continue; }   // a missing fused-qkv third still occupies its rows
                // Per-site rank and scale (#2172); perSite=false is the deliberately wrong merge (every site at the adapter-level scale; the rank is the buffer stride, so it stays the site's) for oracle-sensitivity checks.
                int r = adapter.RankFor(in f), inDim = f.InputDim, outDim = f.OutputDim;
                double scale = perSite ? adapter.ScaleFor(in f) : (double)adapter.Alpha / adapter.Rank;
                float* A = (float*)f.AHandle, B = (float*)f.BHandle;
                for (int o = 0; o < outDim; o++)
                    for (int i = 0; i < inDim; i++)
                    {
                        double acc = 0;
                        for (int k = 0; k < r; k++) acc += (double)A[o * r + k] * B[k * inDim + i];
                        merged[(long)(rowBase + o) * inDim + i] += (float)(scale * acc);
                    }
                rowBase += outDim;
            }
            return merged;
        };
    }

    // A minimal SentencePiece-style vocabulary so a server / CLI can load the file (the tests feed token ids; text round-trips are not the point).
    private static void AddTokenizer(GgufWriter w)
    {
        w.AddString("tokenizer.ggml.model", "llama");
        var tokens = new string[Vocab];
        var scores = new float[Vocab];
        var types = new int[Vocab];
        for (int i = 0; i < Vocab; i++)
        {
            tokens[i] = i switch { 0 => "<unk>", 1 => "<bos>", 2 => "<eos>", _ => $"tok{i}" };
            types[i] = i switch { 0 => 2, 1 or 2 => 3, _ => 1 };
        }
        w.AddStringArray("tokenizer.ggml.tokens", tokens);
        w.AddFloat32Array("tokenizer.ggml.scores", scores);
        w.AddInt32Array("tokenizer.ggml.token_type", types);
        w.AddUInt32("tokenizer.ggml.bos_token_id", 1);
        w.AddUInt32("tokenizer.ggml.eos_token_id", 2);
        w.AddUInt32("tokenizer.ggml.unknown_token_id", 0);
    }

    /// <summary>Builds the fixture and writes it to <paramref name="path"/>.</summary>
    /// <param name="path">Destination file.</param>
    /// <param name="d">Flavour.</param>
    /// <param name="seed">Xorshift seed.</param>
    /// <param name="weightType">F32 or F16 projection weights.</param>
    /// <param name="transform">Optional projection-weight rewrite (see <see cref="Build"/>).</param>
    public static string Write(string path, Dims d, uint seed = 0x2163u, QuantizationType weightType = QuantizationType.F32, Func<string, float[], float[]>? transform = null)
    {
        File.WriteAllBytes(path, Build(d, seed, weightType, transform));
        return path;
    }
}
