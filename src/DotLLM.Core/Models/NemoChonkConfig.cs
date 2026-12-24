namespace DotLLM.Core.Models;

/// <summary>
/// Mistral 5 Nano (<c>nemochonk</c>: llama.cpp <c>src/models/nemochonk.cpp</c>, converter <c>conversion/nemochonk.py</c>) parameters that the generic
/// <see cref="ModelConfig"/> fields cannot express. Non-null iff <see cref="ModelConfig.Architecture"/> is
/// <see cref="DotLLM.Core.Configuration.Architecture.NemoChonk"/>.
/// </summary>
/// <remarks>
/// <para>
/// Per-layer arrays cover every block in the GGUF, trunk first and then the <see cref="NextnLayers"/> MTP block(s); <see cref="ModelConfig.NumLayers"/>
/// is the trunk only (<see cref="TrunkLayers"/>). A block is a gated-delta-product SSM layer when its KV head count is 0, else a multi-query attention
/// layer (one KV head, no RoPE) with a lightning indexer. Its FFN is a latent MoE when <see cref="ExpertFfLength"/> is non-zero, a dense relu^2 FFN
/// when <see cref="FfnLength"/> is non-zero, and absent when both are zero.
/// </para>
/// <para>
/// Constants llama.cpp hard-codes for this architecture (and refuses to run without): 3 Householder updates per SSM token, a relu^2 activation whose
/// input is soft-clamped as <c>16 tanh(x / 16)</c>, 3 hyper-connection streams, sigmoid routing, one shared expert.
/// </para>
/// </remarks>
public sealed record NemoChonkConfig
{
    /// <summary>Householder (delta-rule) updates per token in an SSM layer (llama.cpp <c>ssm_householder_count</c>, hard-coded 3).</summary>
    public const int HouseholderCount = 3;

    /// <summary>Soft clamp of the relu^2 input, <c>limit * tanh(x / limit)</c> (llama.cpp <c>relu_clamp</c>, HF <c>squared_relu_tanh_clamp_scale</c>).</summary>
    public const float ReluClamp = 16f;

    /// <summary>Hyper-connection residual streams (GGUF <c>hyper_connection.count</c>; llama.cpp accepts only 3).</summary>
    public const int Streams = 3;

    /// <summary>Lower clamp of the routing-weight sum before normalisation (llama.cpp clamps to the smallest normal F16).</summary>
    public const float WeightSumFloor = 6.103515625e-5f;

    /// <summary>Trunk blocks (excludes the MTP block).</summary>
    public required int TrunkLayers { get; init; }

    /// <summary>MTP (<c>nextn</c>) blocks after the trunk (0 or 1).</summary>
    public required int NextnLayers { get; init; }

    /// <summary>Per block (trunk + nextn): KV heads; 0 marks an SSM layer.</summary>
    public required int[] KvHeads { get; init; }

    /// <summary>Per block: dense FFN width (0 = none).</summary>
    public required int[] FfnLength { get; init; }

    /// <summary>Per block: routed-expert FFN width (0 = no MoE).</summary>
    public required int[] ExpertFfLength { get; init; }

    /// <summary>SSM convolution kernel (4).</summary>
    public required int SsmConvKernel { get; init; }

    /// <summary>SSM heads (GGUF <c>ssm.group_count</c>; Q/K heads = V heads).</summary>
    public required int SsmHeads { get; init; }

    /// <summary>SSM key / state width per head (128).</summary>
    public required int SsmStateSize { get; init; }

    /// <summary>SSM value width per head (<c>ssm.inner_size / group_count</c>, 64).</summary>
    public required int SsmValueHeadDim { get; init; }

    /// <summary>Optional lower bound of the per-token log-decay (<c>ssm.decay_min</c>); null = unclamped.</summary>
    public float? SsmDecayMin { get; init; }

    /// <summary>Lightning-indexer heads (4).</summary>
    public required int IndexerHeads { get; init; }

    /// <summary>Lightning-indexer key width (128).</summary>
    public required int IndexerHeadDim { get; init; }

    /// <summary>Keys each attention query keeps once more than this many are visible (2048).</summary>
    public required int IndexerTopK { get; init; }

    /// <summary>Epsilon of the indexer's LayerNorms (GGUF <c>attention.layer_norm_epsilon</c>).</summary>
    public required float LayerNormEpsilon { get; init; }

    /// <summary>Routed experts per MoE block (512).</summary>
    public required int ExpertCount { get; init; }

    /// <summary>Experts selected per token (10).</summary>
    public required int ExpertUsedCount { get; init; }

    /// <summary>Latent width the routed experts run in (768).</summary>
    public required int MoeLatentSize { get; init; }

    /// <summary>Multiplier of the routing weights (3.16).</summary>
    public required float ExpertWeightsScale { get; init; }

    /// <summary>Whether the selected sigmoid weights are divided by their sum (NORMALIZED_SIGMOID).</summary>
    public required bool ExpertWeightsNorm { get; init; }

    /// <summary>True when the selection bias is added to the router logits (<c>router_bias_space = logit</c>), false when added to the sigmoid scores.</summary>
    public required bool RouterBiasOnLogits { get; init; }

    /// <summary>Total blocks in the file (trunk + nextn).</summary>
    public int TotalLayers => TrunkLayers + NextnLayers;

    /// <summary>Whether block <paramref name="layer"/> is a gated-delta-product SSM layer.</summary>
    public bool IsSsm(int layer) => KvHeads[layer] == 0;

    /// <summary>SSM conv channels per token: Q (<c>h*d</c>) + 3 K (<c>h*d</c>) + 3 V (<c>h*v</c>).</summary>
    public int SsmConvChannels => SsmHeads * (SsmStateSize + HouseholderCount * (SsmStateSize + SsmValueHeadDim));

    /// <summary>Actionable refusal for loaders that cannot run <see cref="DotLLM.Core.Configuration.Architecture.NemoChonk"/> yet.</summary>
    /// <param name="backend">Backend name shown to the user.</param>
    /// <returns>The message.</returns>
    public static string UnsupportedMessage(string backend)
        => $"Architecture 'nemochonk' (Mistral 5 Nano) has no {backend} forward pass yet: the CPU (issue #2466) and Vulkan (issue #2493) backends run it. "
         + "Run it with --device cpu or --device vulkan; the CUDA host is a later phase of epic #2464.";
}
