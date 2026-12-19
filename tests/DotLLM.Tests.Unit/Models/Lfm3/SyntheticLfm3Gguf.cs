using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Gguf;

namespace DotLLM.Tests.Unit.Models.Lfm3;

/// <summary>Geometry of a synthetic <c>lfm3</c> test checkpoint. Defaults give a degenerate-shape-proof tri-hybrid.</summary>
/// <remarks>
/// Layer kinds by index (12 layers): conv at 0 1 3 5 7 9 11, GLOBAL attention at 2 6 10, SLIDING attention at 4 8 (two or more of each, so a window, theta or rope-table swap between the
/// two flavours cannot cancel). 4 query heads over 2 KV heads, head_dim 32, a window of 8 tokens so a few dozen tokens already exercise it, and a <c>rope_freqs.weight</c> that leaves
/// only half of the global layers' pairs rotating.
/// </remarks>
internal sealed record Lfm3Geometry
{
    public int Hidden { get; init; } = 64;
    public int Heads { get; init; } = 4;
    public int KvHeads { get; init; } = 2;
    public int HeadDim { get; init; } = 32;
    public int Ffn { get; init; } = 96;
    public int Vocab { get; init; } = 100;
    /// <summary>Also write a separate <c>output.weight</c> (an untied checkpoint, #2332 model-site LoRA tests).</summary>
    public bool UntiedHead { get; init; }
    public int Context { get; init; } = 256;
    public int LCache { get; init; } = 4;
    public int Window { get; init; } = 8;
    public string Kinds { get; init; } = "CCGCSCGCSCGC";   // C = short conv, G = global attention, S = sliding attention
    public int Layers => Kinds.Length;
    /// <summary>Pairs of a global layer that keep rotating (<c>rope_freqs.weight</c> = 1 there, 1e30 elsewhere); null = a quarter of the head (half of the pairs).</summary>
    public int? RotatedPairs { get; init; }
    public int RotatedGlobalPairs => RotatedPairs ?? HeadDim / 4;
}

/// <summary>Random-weight <c>lfm3</c> GGUF writer for CUDA-vs-CPU-oracle parity (issue #2169): the CPU model is the reference, so no llama.cpp dump is needed.</summary>
internal static unsafe class SyntheticLfm3Gguf
{
    public static Lfm3Geometry Tiny => new();

    /// <summary>Builds the fixture. <paramref name="edit"/> (optional) rewrites each projection matrix <c>[out, in]</c> row-major before encoding (used to merge a LoRA adapter into F32 weights). <paramref name="proj"/> is the storage type of every projection and the (tied) embedding; norms, conv weights and gates' scalars stay F32.</summary>
    public static byte[] Build(Lfm3Geometry g, QuantizationType proj = QuantizationType.F32, uint seed = 0xA17Fu, Func<string, float[], float[]>? edit = null)
    {
        var rng = new Random((int)seed);
        var w = new GgufWriter();
        const string arch = "lfm3";
        w.AddString("general.architecture", arch);
        w.AddString("general.name", "synthetic-lfm3-tiny");
        w.AddUInt32("general.alignment", 32);
        w.AddUInt32($"{arch}.block_count", (uint)g.Layers);
        w.AddUInt32($"{arch}.context_length", (uint)g.Context);
        w.AddUInt32($"{arch}.embedding_length", (uint)g.Hidden);
        w.AddUInt32($"{arch}.feed_forward_length", (uint)g.Ffn);
        w.AddUInt32($"{arch}.attention.head_count", (uint)g.Heads);
        w.AddInt32Array($"{arch}.attention.head_count_kv", g.Kinds.Select(k => k == 'C' ? 0 : g.KvHeads).ToArray());
        w.AddUInt32($"{arch}.attention.key_length", (uint)g.HeadDim);
        w.AddUInt32($"{arch}.attention.value_length", (uint)g.HeadDim);
        w.AddFloat32($"{arch}.attention.layer_norm_rms_epsilon", 1e-5f);
        w.AddUInt32($"{arch}.attention.sliding_window", (uint)g.Window);
        w.AddBoolArray($"{arch}.attention.sliding_window_pattern", g.Kinds.Select(k => k == 'S').ToArray());
        w.AddUInt32($"{arch}.shortconv.l_cache", (uint)g.LCache);
        w.AddFloat32($"{arch}.rope.freq_base", 1_000_000f);
        w.AddFloat32($"{arch}.rope.freq_base_swa", 10_000f);
        w.AddUInt32($"{arch}.rope.dimension_count", (uint)g.HeadDim);
        w.AddUInt32($"{arch}.vocab_size", (uint)g.Vocab);

        float[] R(int n, float s) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * s; return a; }
        float[] Norm(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = 0.8f + 0.4f * (float)rng.NextDouble(); return a; }
        void Mat(string name, int ne0, int ne1, QuantizationType qt)
        {
            float[] data = R(ne0 * ne1, 1.0f / MathF.Sqrt(ne0));      // activations stay O(1) through the sandwich norms
            if (edit is not null) data = edit(name, data);              // LoRA merge oracle (#2169): rewrite the weight before it is encoded
            w.AddTensor(name, [ne0, ne1], (uint)qt, Encode(data, qt));
        }
        void Vec(string name, float[] data) => w.AddTensor(name, [data.Length], (uint)QuantizationType.F32, Encode(data, QuantizationType.F32));

        int H = g.Hidden, nh = g.Heads, nkv = g.KvHeads, hd = g.HeadDim, half = hd / 2;
        Mat("token_embd.weight", H, g.Vocab, proj);
        Vec("output_norm.weight", Norm(H));
        // rope_freqs.weight: divisors for the global layers (1 = rotate, 1e30 = identity), llama.cpp lfm3.cpp.
        var factors = new float[half];
        for (int i = 0; i < half; i++) factors[i] = i < g.RotatedGlobalPairs ? 1f : 1e30f;
        w.AddTensor("rope_freqs.weight", [half], (uint)QuantizationType.F32, Encode(factors, QuantizationType.F32));
        for (int il = 0; il < g.Layers; il++)
        {
            string p = $"blk.{il}.";
            Vec(p + "attn_norm.weight", Norm(H)); Vec(p + "ffn_norm.weight", Norm(H));
            Vec(p + "post_attention_norm.weight", Norm(H)); Vec(p + "post_ffw_norm.weight", Norm(H));
            Mat(p + "ffn_gate.weight", H, g.Ffn, proj); Mat(p + "ffn_up.weight", H, g.Ffn, proj); Mat(p + "ffn_down.weight", g.Ffn, H, proj);
            if (g.Kinds[il] == 'C')
            {
                Mat(p + "shortconv.in_proj.weight", H, 3 * H, proj);
                Mat(p + "shortconv.out_proj.weight", H, H, proj);
                w.AddTensor(p + "shortconv.conv.weight", [g.LCache, H], (uint)QuantizationType.F32, Encode(R(g.LCache * H, 0.6f), QuantizationType.F32));
            }
            else
            {
                Mat(p + "attn_q.weight", H, nh * hd, proj); Mat(p + "attn_k.weight", H, nkv * hd, proj);
                Mat(p + "attn_v.weight", H, nkv * hd, proj); Mat(p + "attn_output.weight", nh * hd, H, proj);
                Vec(p + "attn_q_norm.weight", Norm(hd)); Vec(p + "attn_k_norm.weight", Norm(hd));
                Mat(p + "attn_gate.weight", H, nh, proj);
            }
        }
        if (g.UntiedHead) Mat("output.weight", H, g.Vocab, proj);   // last: the random stream of every other tensor is the same with and without it
        return w.Build();
    }

    /// <summary>
    /// Replaces each projection by its own <paramref name="qt"/> round trip (encode, then decode): an F32 file built with this holds exactly the weights the quantized file holds, so a model over it
    /// is the "F32-decoded control" that separates weight-quantization error from activation-path error (#2169).
    /// </summary>
    public static Func<string, float[], float[]> RoundTripEdit(QuantizationType qt) => (_, data) =>
    {
        byte[] enc = Encode(data, qt);
        var back = new float[data.Length];
        fixed (byte* p = enc) Dequantize.ToFloat32((nint)p, data.Length, qt, back);
        return back;
    };

    /// <summary>ggml block_q4_0: f16 d, 16 bytes of nibbles (element j low, j + 16 high); x = (q - 8) * d, d = max-magnitude element / -8 (the reference quantizer).</summary>
    private static byte[] EncodeQ4_0(float[] data)
    {
        var bytes = new byte[data.Length / 32 * 18];
        for (int b = 0; b < data.Length / 32; b++)
        {
            var x = data.AsSpan(b * 32, 32);
            float amax = 0, max = 0;
            foreach (float v in x) if (MathF.Abs(v) > amax) { amax = MathF.Abs(v); max = v; }
            float d = max / -8f, id = d != 0 ? 1f / d : 0f;
            BitConverter.TryWriteBytes(bytes.AsSpan(b * 18, 2), (Half)d);
            for (int j = 0; j < 16; j++)
            {
                int lo = Math.Min(15, (int)(x[j] * id + 8.5f)), hi = Math.Min(15, (int)(x[j + 16] * id + 8.5f));
                bytes[b * 18 + 2 + j] = (byte)(lo | (hi << 4));
            }
        }
        return bytes;
    }

    private static byte[] Encode(float[] data, QuantizationType qt)
    {
        switch (qt)
        {
            case QuantizationType.F32:
            {
                var b = new byte[data.Length * 4];
                Buffer.BlockCopy(data, 0, b, 0, b.Length);
                return b;
            }
            case QuantizationType.F16:
            {
                var b = new byte[data.Length * 2];
                for (int i = 0; i < data.Length; i++) BitConverter.TryWriteBytes(b.AsSpan(i * 2, 2), (Half)data[i]);
                return b;
            }
            case QuantizationType.BF16:
            {
                var b = new byte[data.Length * 2];
                for (int i = 0; i < data.Length; i++)
                {
                    uint bits = (uint)BitConverter.SingleToInt32Bits(data[i]);
                    bits += 0x7FFFu + ((bits >> 16) & 1u);               // round to nearest even
                    BitConverter.TryWriteBytes(b.AsSpan(i * 2, 2), (ushort)(bits >> 16));
                }
                return b;
            }
            case QuantizationType.Q4_0:
                return EncodeQ4_0(data);
            default:
                return Quantize.FromFloat32(data, data.Length, qt);
        }
    }
}
