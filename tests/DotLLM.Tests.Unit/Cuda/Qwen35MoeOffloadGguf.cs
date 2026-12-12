using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Models.Gguf;
using DotLLM.Tests.Unit.Models.Qwen4Exp;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>
/// A small <c>qwen35moe</c> (Qwen3.5 / 3.6 Gated-DeltaNet + MoE hybrid) checkpoint whose routed expert banks are QUANTIZED, for the CPU expert leg (#2261):
/// the CPU leg reads banks from the mmap'd GGUF with the CPU kernels and refuses F32 banks, so the all-F32
/// <see cref="SyntheticQwen35MoeGguf"/> cannot exercise it. Layer 0 carries Q8_0 banks and every other layer Q4_K gate/up with a Q5_K down, so the
/// CPU-expert layers have two bank layouts (one streaming ring each, one shared page-locked span: the code #2244's review found three bugs in).
/// Hidden and expert width are 256 (a K-quant super-block), 8 experts top-2, four layers (GDN, attention, GDN, attention), so <c>--n-cpu-moe 2</c> splits across a
/// GDN and an attention layer. Weights are scaled so activations stay O(1) and the router has decisive margins (a near-constant model would pass any parity test).
/// </summary>
public static class Qwen35MoeOffloadGguf
{
    public const int Vocab = 64, Hidden = 256, NumHeads = 2, NumKvHeads = 1, HeadDim = 128, RopeDim = 64, Inter = 256, SharedInter = 64,
        Experts = 8, TopK = 2, Layers = 4, NvHead = 2, NkHead = 1, DState = 128, DConv = 4, Context = 64;

    /// <summary>Routed-bank quantization per layer: layer 0 Q8_0 and the rest Q4_K / Q5_K (the default), every layer Q8_0, or every layer Q4_K / Q5_K.</summary>
    public enum BankLayout { Mixed, AllQ8, AllKQuant, AllQ4K }

    /// <summary>Builds the checkpoint. <paramref name="routerGain"/> scales the router (higher = wider top-k margins); <paramref name="embedQt"/> is the token table (a block-quantized one takes the gather-and-dequantize embedding path, not the F32 lookup); <paramref name="sharedQt"/> the shared expert.</summary>
    public static byte[] Build(uint seed = 0x35C0DEu, float routerGain = 16f, QuantizationType embedQt = QuantizationType.Q4_K, QuantizationType sharedQt = QuantizationType.F32, BankLayout bankLayout = BankLayout.Mixed)
    {
        var w = new GgufWriter();
        var rng = new Random(unchecked((int)seed));
        float Gauss() { double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble(); return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2)); }
        float[] Randn(long n, float scale, float offset = 0f) { var a = new float[n]; for (long i = 0; i < n; i++) a[i] = offset + scale * Gauss(); return a; }

        const string arch = "qwen35moe";
        w.AddString("general.architecture", arch);
        w.AddString("general.name", "synthetic-qwen35moe-offload");
        w.AddUInt32("general.alignment", 32);
        w.AddUInt32($"{arch}.context_length", Context);
        w.AddUInt32($"{arch}.embedding_length", Hidden);
        w.AddUInt32($"{arch}.block_count", Layers);
        w.AddUInt32($"{arch}.attention.head_count", NumHeads);
        w.AddUInt32($"{arch}.attention.head_count_kv", NumKvHeads);
        w.AddUInt32($"{arch}.attention.key_length", HeadDim);
        w.AddFloat32($"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
        w.AddUInt32($"{arch}.vocab_size", Vocab);
        w.AddFloat32($"{arch}.rope.freq_base", 10000.0f);
        w.AddUInt32($"{arch}.rope.dimension_count", RopeDim);
        w.AddUInt32($"{arch}.full_attention_interval", 2);
        w.AddUInt32($"{arch}.ssm.inner_size", NvHead * DState);
        w.AddUInt32($"{arch}.ssm.state_size", DState);
        w.AddUInt32($"{arch}.ssm.time_step_rank", NvHead);
        w.AddUInt32($"{arch}.ssm.group_count", NkHead);
        w.AddUInt32($"{arch}.ssm.conv_kernel", DConv);
        w.AddUInt32($"{arch}.expert_count", Experts);
        w.AddUInt32($"{arch}.expert_used_count", TopK);
        w.AddUInt32($"{arch}.expert_feed_forward_length", Inter);
        w.AddUInt32($"{arch}.expert_shared_feed_forward_length", SharedInter);

        w.AddString("tokenizer.ggml.model", "llama");
        var tokens = new string[Vocab];
        var types = new int[Vocab];
        for (int i = 0; i < Vocab; i++) { tokens[i] = i switch { 0 => "<unk>", 1 => "<bos>", 2 => "<eos>", _ => $"tok{i}" }; types[i] = i switch { 0 => 2, 1 or 2 => 3, _ => 1 }; }
        w.AddStringArray("tokenizer.ggml.tokens", tokens);
        w.AddFloat32Array("tokenizer.ggml.scores", new float[Vocab]);
        w.AddInt32Array("tokenizer.ggml.token_type", types);
        w.AddUInt32("tokenizer.ggml.bos_token_id", 1);
        w.AddUInt32("tokenizer.ggml.eos_token_id", 2);
        w.AddUInt32("tokenizer.ggml.unknown_token_id", 0);

        void F32(string name, int[] dims, float[] data)
        {
            var bytes = new byte[data.Length * 4];
            Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
            w.AddTensor(name, dims, (uint)QuantizationType.F32, bytes);
        }
        void Mat(string name, int k, int m, float gain = 1f) => F32(name, [k, m], Randn((long)k * m, gain / MathF.Sqrt(k)));
        void Norm(string name, int n) => F32(name, [n], Randn(n, 0.05f, 1f));
        void Quant(string name, int k, int m, QuantizationType qt, float gain = 1f)
        {
            float[] data = Randn((long)k * m, name == "token_embd.weight" ? 1f : gain / MathF.Sqrt(k));   // the token table has unit-variance rows; projections 1/sqrt(K)
            if (qt == QuantizationType.F32) { F32(name, [k, m], data); return; }
            byte[] bytes = qt == QuantizationType.Q5_K ? Qwen4ExpRandomGguf.EncodeQ5K(data) : Quantize.FromFloat32(data, data.Length, qt);
            w.AddTensor(name, [k, m], (uint)qt, bytes);
        }
        void Bank(string name, int k, int m, QuantizationType qt)
        {
            float[] data = Randn((long)k * m * Experts, 1f / MathF.Sqrt(k));
            byte[] bytes = qt == QuantizationType.Q5_K ? Qwen4ExpRandomGguf.EncodeQ5K(data) : Quantize.FromFloat32(data, data.Length, qt);
            w.AddTensor(name, [k, m, Experts], (uint)qt, bytes);
        }

        Quant("token_embd.weight", Hidden, Vocab, embedQt, 1f);
        Norm("output_norm.weight", Hidden);
        Mat("output.weight", Hidden, Vocab, 3f);

        for (int i = 0; i < Layers; i++)
        {
            string p = $"blk.{i}";
            bool attn = (i + 1) % 2 == 0;
            Norm($"{p}.attn_norm.weight", Hidden);
            Norm($"{p}.post_attention_norm.weight", Hidden);
            if (attn)
            {
                Mat($"{p}.attn_q.weight", Hidden, 2 * NumHeads * HeadDim);
                Mat($"{p}.attn_k.weight", Hidden, NumKvHeads * HeadDim);
                Mat($"{p}.attn_v.weight", Hidden, NumKvHeads * HeadDim);
                Mat($"{p}.attn_output.weight", NumHeads * HeadDim, Hidden);
                Norm($"{p}.attn_q_norm.weight", HeadDim);
                Norm($"{p}.attn_k_norm.weight", HeadDim);
            }
            else
            {
                int qkv = 2 * NkHead * DState + NvHead * DState;
                Mat($"{p}.attn_qkv.weight", Hidden, qkv);
                Mat($"{p}.attn_gate.weight", Hidden, NvHead * DState);
                var a = new float[NvHead];
                for (int h = 0; h < NvHead; h++) a[h] = -0.5f - 0.1f * Math.Abs(Gauss());   // negative: exp(a * dt) < 1
                F32($"{p}.ssm_a", [NvHead], a);
                Mat($"{p}.ssm_alpha.weight", Hidden, NvHead);
                Mat($"{p}.ssm_beta.weight", Hidden, NvHead);
                F32($"{p}.ssm_conv1d.weight", [DConv, qkv], Randn((long)DConv * qkv, 0.1f));
                F32($"{p}.ssm_dt.bias", [NvHead], Randn(NvHead, 0.1f));
                Norm($"{p}.ssm_norm.weight", DState);
                Mat($"{p}.ssm_out.weight", NvHead * DState, Hidden);
            }
            Mat($"{p}.ffn_gate_inp.weight", Hidden, Experts, routerGain);
            bool q8 = bankLayout == BankLayout.AllQ8 || (bankLayout == BankLayout.Mixed && i == 0);
            QuantizationType gu = q8 ? QuantizationType.Q8_0 : QuantizationType.Q4_K, dn = q8 ? QuantizationType.Q8_0 : bankLayout == BankLayout.AllQ4K ? QuantizationType.Q4_K : QuantizationType.Q5_K;
            Bank($"{p}.ffn_gate_exps.weight", Hidden, Inter, gu);
            Bank($"{p}.ffn_up_exps.weight", Hidden, Inter, gu);
            Bank($"{p}.ffn_down_exps.weight", Inter, Hidden, dn);
            Quant($"{p}.ffn_gate_shexp.weight", Hidden, SharedInter, sharedQt);
            Quant($"{p}.ffn_up_shexp.weight", Hidden, SharedInter, sharedQt);
            Quant($"{p}.ffn_down_shexp.weight", SharedInter, Hidden, sharedQt);
            F32($"{p}.ffn_gate_inp_shexp.weight", [Hidden], Randn(Hidden, 0.05f));
        }
        return w.Build();
    }
}
