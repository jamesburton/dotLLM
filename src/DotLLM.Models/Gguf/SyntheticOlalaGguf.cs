using DotLLM.Core.Configuration;

namespace DotLLM.Models.Gguf;

/// <summary>
/// A tiny random <c>olala</c> GGUF (the dims and the weight statistics of <c>scripts/olala-oracle/olala_oracle.py tiny</c>: hidden 64, layers <c>MVMMV</c>, 8 SSM heads of P = 16, N = 16, MIMO rank 2, 8 experts / 3 used, latent 32,
/// window 5, soft cap 3; BF16 weights, F32 router / MIMO / bias / norm tensors) built in memory, so tests that need an Olala model (the LoRA suites, #1984) run without Python or the HF checkpoint. It is NOT an oracle: nothing
/// here says what the HF model would output, only what the engines must agree on. The numerics are deliberately lively (non-trivial router margins, geodesic rotations, soft cap active).
/// </summary>
public static class SyntheticOlalaGguf
{
    /// <summary>Layer types of the fixture.</summary>
    public const string LayerTypes = "MVMMV";
    /// <summary>Vocabulary size.</summary>
    public const int Vocab = 96;
    /// <summary>Hidden size.</summary>
    public const int Hidden = 64;

    /// <summary>Builds the GGUF bytes for <paramref name="seed"/>.</summary>
    public static byte[] Build(uint seed = 7)
    {
        const int hidden = Hidden, layers = 5, vocab = Vocab, P = 16, N = 16, R = 2, hd = 16, heads = 8, signal = 6, noise = 2, tpaRank = 2;
        const int experts = 8, used = 3, latent = 32, ff = 32, sharedFf = 48, window = 5;
        int dInner = 2 * hidden, hSsm = dInner / P, angles = ((N / 2) - (N / 2) % 2) / 2;
        var rng = new Rng(seed);
        var w = new GgufWriter();
        w.AddString("general.architecture", "olala");
        w.AddUInt32("olala.block_count", layers); w.AddUInt32("olala.context_length", 128); w.AddUInt32("olala.embedding_length", hidden);
        w.AddUInt32("olala.feed_forward_length", 0); w.AddUInt32("olala.attention.head_count", heads); w.AddUInt32("olala.attention.head_count_kv", noise);
        w.AddUInt32("olala.attention.key_length", hd); w.AddUInt32("olala.attention.value_length", hd);
        w.AddFloat32("olala.attention.layer_norm_rms_epsilon", 1e-6f);
        w.AddUInt32("olala.attention.sliding_window", window); w.AddFloat32("olala.attn_logit_softcapping", 3.0f);
        w.AddUInt32("olala.expert_count", experts); w.AddUInt32("olala.expert_used_count", used);
        w.AddUInt32("olala.expert_feed_forward_length", ff); w.AddUInt32("olala.expert_shared_feed_forward_length", sharedFf);
        w.AddFloat32("olala.expert_weights_scale", 2.45f); w.AddUInt32("olala.expert_gating_func", 2); w.AddUInt32("olala.moe_latent_size", latent);
        w.AddUInt32("olala.ssm.inner_size", (uint)dInner); w.AddUInt32("olala.ssm.state_size", N); w.AddUInt32("olala.ssm.group_count", 1);
        w.AddUInt32("olala.mamba_mimo_dim", R); w.AddUInt32("olala.mamba_headdim", P);
        w.AddUInt32("olala.num_signal_heads", signal); w.AddUInt32("olala.num_noise_heads", noise);
        w.AddUInt32("olala.tpa_rank", tpaRank); w.AddUInt32("olala.num_rope_angles", (uint)angles);
        w.AddString("olala.layer_types", LayerTypes); w.AddFloat32("olala.gate_bias", 1.15f);
        w.AddBool("olala.geodesic_update", true); w.AddBool("olala.final_norm", false);
        w.AddStringArray("tokenizer.ggml.tokens", Enumerable.Range(0, vocab).Select(i => $"t{i}").ToArray());

        void Add(string name, int[] dims, Func<float> gen, bool f32)
        {
            long n = 1; foreach (int d in dims) n *= d;
            var v = new float[n];
            for (long i = 0; i < n; i++) v[i] = gen();
            byte[] bytes;
            if (f32) { bytes = new byte[n * 4]; Buffer.BlockCopy(v, 0, bytes, 0, bytes.Length); }
            else
            {
                bytes = new byte[n * 2];
                for (long i = 0; i < n; i++) BitConverter.TryWriteBytes(bytes.AsSpan((int)(i * 2), 2), Bf16Bits(v[i]));
            }
            int pad = (32 - bytes.Length % 32) % 32;                                   // 32-byte aligned tensor data, as llama.cpp writes it
            if (pad > 0) Array.Resize(ref bytes, bytes.Length + pad);
            w.AddTensor(name, dims, f32 ? (uint)QuantizationType.F32 : (uint)QuantizationType.BF16, bytes);
        }
        Func<float> Normal(float std, float mean = 0f) => () => mean + std * rng.NextGaussian();
        Func<float> Uniform(float lo, float hi) => () => lo + (hi - lo) * rng.NextFloat();

        Add("token_embd.weight", [hidden, vocab], Normal(0.5f), false);
        Add("output.weight", [hidden, vocab], Normal(0.5f), false);
        for (int il = 0; il < layers; il++)
        {
            string B(string s) => $"blk.{il}.{s}";
            bool ssm = LayerTypes[il] == 'M';
            Add(B("geo_mixer_scale"), [1], Uniform(0.6f, 1.6f), true); Add(B("geo_mixer_bias"), [1], Normal(0.15f), true);
            Add(B("geo_mlp_scale"), [1], Uniform(0.6f, 1.6f), true); Add(B("geo_mlp_bias"), [1], Normal(0.15f), true);
            Add(B("ffn_gate_inp.weight"), [hidden, experts], Normal(0.5f), true);
            Add(B("exp_probs_b"), [experts], Normal(0.15f), true);
            Add(B("ffn_latent_down.weight"), [hidden, latent], Normal(0.3f), false);
            Add(B("ffn_latent_up.weight"), [latent, hidden], Normal(0.3f), false);
            Add(B("ffn_up_exps.weight"), [latent, ff, experts], Normal(0.3f), false);
            Add(B("ffn_down_exps.weight"), [ff, latent, experts], Normal(0.3f), false);
            Add(B("ffn_up_shexp.weight"), [hidden, sharedFf], Normal(0.3f), false);
            Add(B("ffn_down_shexp.weight"), [sharedFf, hidden], Normal(0.3f), false);
            if (ssm)
            {
                Add(B("attn_output.weight"), [hSsm * P, hidden], Normal(0.3f), false);
                Add(B("ssm_in.weight"), [hidden, hSsm * (2 * P + 3)], Normal(0.3f), false);
                Add(B("ssm_in_dyn.weight"), [hidden, 2 * 1 * N * R + angles], Normal(0.3f), false);
                Add(B("ssm_b_norm.weight"), [N], Normal(0.3f, 1f), true); Add(B("ssm_c_norm.weight"), [N], Normal(0.3f, 1f), true);
                Add(B("ssm_b_bias"), [N, R, hSsm], Normal(0.4f), true); Add(B("ssm_c_bias"), [N, R, hSsm], Normal(0.4f), true);
                Add(B("ssm_dt_bias"), [hSsm], Normal(0.6f, -1f), true); Add(B("ssm_d"), [hSsm], Normal(1f), true);
                Add(B("ssm_mimo_x"), [P, R, hSsm], Normal(0.6f, 0.3f), true); Add(B("ssm_mimo_z"), [P, R, hSsm], Normal(0.6f, 0.3f), true);
                Add(B("ssm_mimo_o"), [P, R, hSsm], Normal(0.6f, 0.3f), true);
            }
            else
            {
                Add(B("attn_output.weight"), [signal * hd, hidden], Normal(0.3f), false);
                Add(B("attn_q.weight"), [hidden, heads * hd], Normal(0.3f), false);
                Add(B("attn_wa_k.weight"), [hidden, noise * tpaRank], Normal(0.3f), false); Add(B("attn_wa_v.weight"), [hidden, noise * tpaRank], Normal(0.3f), false);
                Add(B("attn_wb_k.weight"), [hidden, tpaRank * hd], Normal(0.3f), false); Add(B("attn_wb_v.weight"), [hidden, tpaRank * hd], Normal(0.3f), false);
                Add(B("attn_shift_k.weight"), [hidden, noise], Normal(0.3f), false); Add(B("attn_shift_v.weight"), [hidden, noise], Normal(0.3f), false);
                Add(B("attn_lambda.weight"), [hidden, noise], Normal(0.3f), false);
                Add(B("attn_softmax_scaler"), [heads], Uniform(0.5f, 2f), true);
                Add(B("attn_q_norm.weight"), [hd], Normal(0.3f, 1f), true); Add(B("attn_k_norm.weight"), [hd], Normal(0.3f, 1f), true);
                Add(B("attn_gate.weight"), [hidden, signal * hd], Normal(0.3f), false);
            }
        }
        return w.Build();
    }

    private static ushort Bf16Bits(float f)
    {
        uint b = BitConverter.SingleToUInt32Bits(f);
        b += 0x7fffu + ((b >> 16) & 1u);
        return (ushort)(b >> 16);
    }

    private sealed class Rng(uint seed)
    {
        private readonly Random _r = new((int)seed);
        public float NextFloat() => (float)_r.NextDouble();
        public float NextGaussian()
        {
            double u1 = 1.0 - _r.NextDouble(), u2 = _r.NextDouble();
            return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
        }
    }
}
