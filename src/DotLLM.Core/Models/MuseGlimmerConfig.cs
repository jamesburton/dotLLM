namespace DotLLM.Core.Models;

/// <summary>
/// Muse Glimmer (<c>muse-glimmer</c>: llama.cpp <c>src/models/muse-glimmer.cpp</c>) switches that the generic <see cref="ModelConfig"/>
/// fields cannot express. Non-null iff <see cref="ModelConfig.Architecture"/> is
/// <see cref="DotLLM.Core.Configuration.Architecture.MuseGlimmer"/>.
/// </summary>
/// <remarks>
/// <para>
/// Everything else is carried by generic fields: the 3 sliding : 1 global pattern by <see cref="ModelConfig.PerLayerSlidingWindow"/>
/// (window on sliding layers, <see langword="null"/> on global layers), NoPE on the global layers by <see cref="ModelConfig.NoRopeLayers"/>,
/// NORM (interleaved) RoPE by <see cref="ModelConfig.RoPEConfig"/>, per-head Q/K RMS-norm by <see cref="ModelConfig.UseQkNorm"/>, the head
/// soft-cap by <see cref="ModelConfig.FinalLogitSoftcap"/>.
/// </para>
/// <para>
/// Semantics read from llama.cpp (commit 79513e8fb): the token embeddings go through an <b>unscaled RMS-norm</b> (no weight, no
/// <c>sqrt(hidden)</c> factor); <c>qk_scale_factor</c> (HF 3.87) is NOT a runtime constant: the converter folds it into <c>attn_q_norm</c>,
/// so the score scale stays <c>1/sqrt(head_dim)</c>; the <c>+1</c> of the Gemma-style norms is folded into every norm tensor; the gate is
/// <c>sigmoid(attn_gate · attn_norm_out)</c> multiplied elementwise into the attention output before <c>attn_output</c>; the two
/// post-sublayer norms use epsilon <see cref="PostNormEpsilon"/>, the others <see cref="ModelConfig.NormEpsilon"/>; the head computes
/// <c>cap * tanh(logit_scale * z / cap)</c> (scale first, then soft-cap).
/// </para>
/// </remarks>
public sealed record MuseGlimmerConfig
{
    /// <summary>Epsilon of the post-attention and post-FFN RMSNorms (HF <c>post_norm_eps</c>; hard-coded in llama.cpp, absent from the GGUF).</summary>
    public const float PostNormEpsilon = 1e-8f;

    /// <summary>Multiplier applied to the LM-head logits BEFORE the soft-cap (GGUF <c>muse-glimmer.logit_scale</c>, HF <c>output_multiplier</c>).</summary>
    public required float LogitScale { get; init; }

    /// <summary>Actionable refusal for loaders that cannot run <see cref="DotLLM.Core.Configuration.Architecture.MuseGlimmer"/> yet.</summary>
    /// <param name="backend">Backend name shown to the user.</param>
    /// <returns>The message.</returns>
    public static string UnsupportedMessage(string backend)
        => $"Architecture 'muse-glimmer' (Muse Glimmer 1.5) has no {backend} forward pass yet: only the CPU backend runs it (issue #2405, epic #2404). "
         + "Run it with --device cpu; Vulkan and CUDA ports are tracked in the epic.";
}
