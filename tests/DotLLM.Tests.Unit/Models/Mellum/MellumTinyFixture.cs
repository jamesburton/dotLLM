using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;
using DotLLM.Models.SafeTensors;
using DotLLM.Tests.Unit.Models.SafeTensors;
using Architecture = DotLLM.Core.Configuration.Architecture;

namespace DotLLM.Tests.Unit.Models.Mellum;

/// <summary>
/// Tiny synthetic Mellum (JetBrains Mellum 2.1, issue #2504) fixture: HF safetensors (Qwen3-MoE tensor names, per-head QK-norm, no shared expert) plus the
/// <c>config.json</c> a real checkpoint would carry, scaled down so that every Mellum-specific mechanism is OBSERVABLE:
/// 4 layers (3 windowed : 1 full, window 4) over a 24-token sequence (windows bite), YaRN factor 4 over an original context of 64 on the full layer
/// only (ramp covers pairs 0..3 of 4), a local theta (10) that differs from the global one (100) so a theta mix-up cannot cancel.
/// </summary>
internal sealed class MellumTinyFixture
{
    public const int Vocab = 16, Hidden = 16, Heads = 4, KvHeads = 2, HeadDim = 8, Layers = 4, Experts = 6, TopK = 2, MoeInter = 12, Window = 4, SeqLen = 24, MaxSeq = 32;
    public const float GlobalTheta = 100f, LocalTheta = 10f, YarnFactor = 4f, Eps = 1e-6f;
    public const int YarnOrigCtx = 64;

    public const string ConfigJson = """
    {
      "architectures": ["MellumForCausalLM"], "model_type": "mellum",
      "hidden_size": 16, "intermediate_size": 48, "moe_intermediate_size": 12, "num_hidden_layers": 4,
      "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "vocab_size": 16, "max_position_embeddings": 32,
      "rms_norm_eps": 1e-6, "tie_word_embeddings": false, "sliding_window": 4, "use_sliding_window": true,
      "num_experts": 6, "num_experts_per_tok": 2, "norm_topk_prob": true,
      "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
      "mlp_layer_types": ["sparse", "sparse", "sparse", "sparse"],
      "rope_parameters": {
        "full_attention": {"rope_type": "yarn", "rope_theta": 100.0, "factor": 4.0, "original_max_position_embeddings": 64, "beta_fast": 32.0, "beta_slow": 1.0, "attention_factor": 1.1386294361},
        "sliding_attention": {"rope_type": "default", "rope_theta": 10.0}
      }
    }
    """;

    public readonly Dictionary<string, float[]> W = [];

    public static ModelConfig Config() => HfConfigExtractor.Extract(ConfigJson);

    public static MellumTinyFixture Build(int seed = 7)
    {
        var f = new MellumTinyFixture();
        var rng = new Random(seed);
        void Add(string n, int count, float amp, float center = 0f) { var a = new float[count]; for (int i = 0; i < count; i++) a[i] = center + amp * (float)(rng.NextDouble() * 2 - 1); f.W[n] = a; }
        Add("model.embed_tokens.weight", Vocab * Hidden, 0.6f);
        Add("model.norm.weight", Hidden, 0.2f, 1f);
        Add("lm_head.weight", Vocab * Hidden, 0.6f);
        for (int l = 0; l < Layers; l++)
        {
            string p = $"model.layers.{l}";
            Add($"{p}.input_layernorm.weight", Hidden, 0.2f, 1f);
            Add($"{p}.post_attention_layernorm.weight", Hidden, 0.2f, 1f);
            Add($"{p}.self_attn.q_proj.weight", Heads * HeadDim * Hidden, 0.5f);
            Add($"{p}.self_attn.k_proj.weight", KvHeads * HeadDim * Hidden, 0.5f);
            Add($"{p}.self_attn.v_proj.weight", KvHeads * HeadDim * Hidden, 0.5f);
            Add($"{p}.self_attn.o_proj.weight", Hidden * Heads * HeadDim, 0.5f);
            Add($"{p}.self_attn.q_norm.weight", HeadDim, 0.5f, 1f);
            Add($"{p}.self_attn.k_norm.weight", HeadDim, 0.5f, 1f);
            Add($"{p}.mlp.gate.weight", Experts * Hidden, 0.8f);
            for (int e = 0; e < Experts; e++)
            {
                Add($"{p}.mlp.experts.{e}.gate_proj.weight", MoeInter * Hidden, 0.5f);
                Add($"{p}.mlp.experts.{e}.up_proj.weight", MoeInter * Hidden, 0.5f);
                Add($"{p}.mlp.experts.{e}.down_proj.weight", Hidden * MoeInter, 0.5f);
            }
        }
        return f;
    }

    /// <summary>Writes the safetensors file, optionally without the QK-norm tensors (the loader discovers norm presence from the tensors).</summary>
    public void Write(string path, bool withQkNorm = true)
    {
        var b = new SafetensorsFixtureBuilder();
        foreach (var (name, data) in W)
        {
            if (!withQkNorm && (name.EndsWith("q_norm.weight") || name.EndsWith("k_norm.weight"))) continue;
            int[] shape = name switch
            {
                _ when name.EndsWith("embed_tokens.weight") || name.EndsWith("lm_head.weight") => [Vocab, Hidden],
                _ when name.EndsWith("norm.weight") && (name.Contains("layernorm") || name == "model.norm.weight") => [Hidden],
                _ when name.EndsWith("q_norm.weight") || name.EndsWith("k_norm.weight") => [HeadDim],
                _ when name.EndsWith("q_proj.weight") => [Heads * HeadDim, Hidden],
                _ when name.EndsWith("k_proj.weight") || name.EndsWith("v_proj.weight") => [KvHeads * HeadDim, Hidden],
                _ when name.EndsWith("o_proj.weight") => [Hidden, Heads * HeadDim],
                _ when name.EndsWith("mlp.gate.weight") => [Experts, Hidden],
                _ when name.EndsWith("down_proj.weight") => [Hidden, MoeInter],
                _ => [MoeInter, Hidden],
            };
            b.AddFloat32(name, shape, data);
        }
        b.WriteTo(path);
    }
}
