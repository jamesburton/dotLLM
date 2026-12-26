using DotLLM.Core.Configuration;
using DotLLM.Core.PositionEncoding;

namespace DotLLM.Core.Models;

/// <summary>
/// Complete configuration for a transformer model architecture. Populated from GGUF metadata or explicit construction.
/// A single <see cref="ModelConfig"/> parameterizes the transformer block to handle Llama/Mistral/Phi/Qwen/DeepSeek.
/// </summary>
public record ModelConfig
{
    /// <summary>Model architecture family.</summary>
    public required Architecture Architecture { get; init; }

    /// <summary>Vocabulary size (number of token embeddings).</summary>
    public required int VocabSize { get; init; }

    /// <summary>Hidden size (embedding dimension).</summary>
    public required int HiddenSize { get; init; }

    /// <summary>FFN intermediate dimension.</summary>
    public required int IntermediateSize { get; init; }

    /// <summary>Number of transformer layers.</summary>
    public required int NumLayers { get; init; }

    /// <summary>Number of attention heads for queries.</summary>
    public required int NumAttentionHeads { get; init; }

    /// <summary>Number of KV heads. Equal to <see cref="NumAttentionHeads"/> for MHA, 1 for MQA, between for GQA.</summary>
    public required int NumKvHeads { get; init; }

    /// <summary>Dimension per attention head. Typically <see cref="HiddenSize"/> / <see cref="NumAttentionHeads"/>.</summary>
    public required int HeadDim { get; init; }

    /// <summary>Maximum supported sequence length.</summary>
    public required int MaxSequenceLength { get; init; }

    /// <summary>Attention mechanism type (GQA or MLA).</summary>
    public AttentionType AttentionType { get; init; } = AttentionType.GQA;

    /// <summary>Positional encoding type.</summary>
    public PositionEncodingType PositionEncodingType { get; init; } = PositionEncodingType.RoPE;

    /// <summary>RoPE-specific configuration. Null when not using RoPE.</summary>
    public RoPEConfig? RoPEConfig { get; init; }

    /// <summary>Activation function used in FFN layers.</summary>
    public ActivationFunction ActivationFunction { get; init; } = ActivationFunction.SiLU;

    /// <summary>Normalization layer type.</summary>
    public NormType NormType { get; init; } = NormType.RMSNorm;

    /// <summary>Epsilon for normalization layers.</summary>
    public float NormEpsilon { get; init; } = 1e-5f;

    /// <summary>Whether input and output embeddings share weights.</summary>
    public bool TiedEmbeddings { get; init; }

    /// <summary>
    /// Optional multiplier applied to the input embeddings immediately after the
    /// token-embedding lookup. Gemma scales embeddings by <c>sqrt(hidden_size)</c>
    /// (the "normalizer" in HF's <c>Gemma3TextScaledWordEmbedding</c>). Null means
    /// no scaling — every non-Gemma architecture leaves this null and is unaffected.
    /// The value is stored explicitly (rather than derived from the architecture)
    /// so the forward path stays a single multiply with no per-architecture branch.
    /// </summary>
    public float? EmbeddingScale { get; init; }

    /// <summary>Sliding window size for local attention. Null = full attention.</summary>
    public int? SlidingWindowSize { get; init; }

    /// <summary>
    /// Per-layer sliding-window override (length = <see cref="NumLayers"/>). Each
    /// entry is the per-layer window size, or <see langword="null"/> for a full-attention
    /// layer. Null at the model level means "no per-layer override — every layer uses
    /// <see cref="SlidingWindowSize"/>". Populated for Gemma 3's interleaved local/global
    /// attention pattern (<c>sliding_window_pattern</c>); ignored for every architecture
    /// where every layer behaves the same.
    /// </summary>
    public IReadOnlyList<int?>? PerLayerSlidingWindow { get; init; }

    /// <summary>
    /// Optional attention-logit soft-cap (Gemma 2 / Gemma 3 <c>attn_logit_softcapping</c>).
    /// When non-null, attention scores <c>z</c> are transformed in-place between scaling
    /// and softmax as <c>z' = tanh(z / cap) * cap</c>. Gemma 2 sets this to 50.0;
    /// Gemma 3 leaves it null but the field is wired regardless.
    /// </summary>
    public float? AttnLogitSoftcap { get; init; }

    /// <summary>
    /// Optional final-logit soft-cap (Gemma 2 / Gemma 3 <c>final_logit_softcapping</c>).
    /// When non-null, the LM-head logits <c>z</c> are transformed as
    /// <c>z' = tanh(z / cap) * cap</c> after the LM-head projection and before sampling.
    /// Gemma 2 sets this to 30.0; Gemma 3 leaves it null but the field is wired
    /// regardless.
    /// </summary>
    public float? FinalLogitSoftcap { get; init; }

    /// <summary>
    /// Optional attention-score scale multiplier override (Gemma's
    /// <c>query_pre_attn_scalar</c>). When non-null the kernel uses
    /// <c>1 / sqrt(query_pre_attn_scalar)</c> instead of the default
    /// <c>1 / sqrt(<see cref="HeadDim"/>)</c>. Gemma 3 ships this as 256 (matching the
    /// pre-attn-scalar value used when training the 2.6B/9B/27B SKUs).
    /// </summary>
    public float? QueryPreAttnScalar { get; init; }

    /// <summary>
    /// True when the optional Q/K RMSNorm is ONE norm over the whole projection (weight length
    /// <c>n_heads*head_dim</c> for Q, <c>n_kv_heads*head_dim</c> for K, applied before the head reshape: OLMo 2, OLMoE)
    /// instead of the per-head norm (<c>head_dim</c> weights, applied per head: Qwen3, Gemma 3). The CPU backend
    /// discriminates by weight length; the GPU backends must read this flag (a per-head norm over whole-projection
    /// weights is silently wrong).
    /// </summary>
    public bool QkNormWholeProjection { get; init; }

    /// <summary>
    /// Granite attention multiplier (HF <c>attention_multiplier</c>, GGUF <c>{arch}.attention.scale</c>): the
    /// score scale <b>itself</b> (not a divisor operand), replacing <c>1/sqrt(head_dim)</c>. Null = default.
    /// Takes precedence over <see cref="QueryPreAttnScalar"/>. Resolve through <see cref="AttentionScoreScale"/>.
    /// </summary>
    public float? AttentionScale { get; init; }

    /// <summary>
    /// Granite residual multiplier (HF <c>residual_multiplier</c>, GGUF <c>{arch}.residual_scale</c>): every
    /// sublayer output is scaled by this value BEFORE the residual add (<c>h = h + scale * sublayer(h)</c>),
    /// for both the attention and the FFN/MoE sublayer. Null = 1 (no scaling).
    /// </summary>
    public float? ResidualScale { get; init; }

    /// <summary>
    /// Granite logit scale (HF <c>logits_scaling</c>, GGUF <c>{arch}.logit_scale</c>): the LM-head logits are
    /// DIVIDED by this value (llama.cpp <c>ggml_scale(cur, 1/f_logit_scale)</c>). Null = no scaling.
    /// </summary>
    public float? LogitScale { get; init; }

    /// <summary>
    /// True when any Granite-style scalar (<see cref="ResidualScale"/>, <see cref="LogitScale"/>,
    /// <see cref="AttentionScale"/>) is configured. Backends whose layer loop does not implement them must
    /// reject such a model rather than produce silently wrong logits (#313).
    /// </summary>
    public bool HasGraniteScalars => ResidualScale.HasValue || LogitScale.HasValue || AttentionScale.HasValue;

    /// <summary>
    /// True for a dense Granite model whose only non-trivial scalar is the attention multiplier (embedding, residual
    /// and logit scalars are all 1, e.g. TwIL-8B / Granite-4.2: <c>attention.scale</c> = 1/head_dim). Such a model is a
    /// plain Llama-style dense transformer except for the score scale, so a backend whose generic layer loop has a fixed
    /// <c>1/sqrt(head_dim)</c> score scale can run it by folding <see cref="GraniteAttentionRopeMscale"/> into the RoPE
    /// cos/sin multiplier (Q and K each scaled by it, scores by its square). Requires full-width RoPE (the multiplier
    /// would not reach an unrotated tail). Any other Granite scalar value returns false.
    /// </summary>
    public bool GraniteScalarsFoldIntoRope =>
        Architecture == Architecture.Granite
        && AttentionScale.HasValue
        && (EmbeddingScale ?? 1f) == 1f && (ResidualScale ?? 1f) == 1f && (LogitScale ?? 1f) == 1f
        && HeadDim > 0
        && (RoPEConfig is not { } rc || rc.DimensionCount == 0 || rc.DimensionCount == HeadDim);

    /// <summary>
    /// RoPE cos/sin multiplier m such that scaling Q and K by m turns a fixed <c>1/sqrt(head_dim)</c> score scale into
    /// <see cref="AttentionScoreScale"/>: <c>m^2 = AttentionScoreScale * sqrt(head_dim)</c>. Only meaningful when
    /// <see cref="GraniteScalarsFoldIntoRope"/> is true.
    /// </summary>
    public float GraniteAttentionRopeMscale => MathF.Sqrt(AttentionScoreScale(HeadDim) * MathF.Sqrt(HeadDim));

    /// <summary>
    /// The attention score multiplier for a layer whose per-head dim is <paramref name="headDim"/>:
    /// <see cref="AttentionScale"/> if set, else <c>1/sqrt(<see cref="QueryPreAttnScalar"/>)</c> if set,
    /// else <c>1/sqrt(headDim)</c>. Single source of truth for every backend's score scale.
    /// </summary>
    public float AttentionScoreScale(int headDim)
    {
        if (AttentionScale is float a && a > 0f) return a;
        if (QueryPreAttnScalar is float q && q > 0f) return 1.0f / MathF.Sqrt(q);
        return 1.0f / MathF.Sqrt(headDim);
    }

    /// <summary>
    /// Interleaved sliding-window pattern period. 0 (default) = the sliding
    /// window (when set) applies to every layer (Mistral convention). N &gt; 0 =
    /// layer <c>il</c> uses the sliding window iff <c>il % N &lt; N - 1</c>
    /// (llama.cpp <c>set_swa_pattern(N, dense_first=false)</c>); the remaining
    /// layers use dense full-context attention. gpt-oss uses N=2 (even layers
    /// windowed, odd layers dense).
    /// </summary>
    public int SlidingWindowPattern { get; init; }

    /// <summary>MLA configuration. Only set for DeepSeek-style MLA attention.</summary>
    public MlaConfig? MlaConfig { get; init; }

    /// <summary>
    /// Per-layer sub-layer layout for hybrid SSM+Transformer models (e.g. Nemotron-H).
    /// Null for pure-Transformer architectures.
    /// </summary>
    public HybridLayerLayout? HybridLayout { get; init; }

    /// <summary>
    /// LFM2 short-convolution kernel length (<c>{arch}.shortconv.l_cache</c>, 3 for LFM2.5); the recurrent state holds the
    /// last <c>L_cache - 1</c> projected inputs per channel. 0 for architectures without short-conv layers.
    /// </summary>
    public int ShortConvCacheLength { get; init; }

    /// <summary>
    /// Mamba2 SSM configuration shared by all SSM layers in a hybrid model.
    /// Null when the model has no SSM layers.
    /// </summary>
    public MambaSsmConfig? SsmConfig { get; init; }

    /// <summary>
    /// Mamba-3 architecture configuration. Non-null iff <see cref="Architecture"/>
    /// is <see cref="DotLLM.Core.Configuration.Architecture.Mamba3"/>.
    /// Carries the Mamba-3 specific hyperparameters (state size, head count,
    /// MIMO flag, trapezoidal/RoPE floors, …) that do not map onto the
    /// Mamba-2 <see cref="SsmConfig"/>.
    /// </summary>
    public Mamba3Config? Mamba3Config { get; init; }

    /// <summary>
    /// Mixture-of-Experts configuration. Non-null when the per-layer FFN is
    /// replaced by top-k dense routing over <see cref="MoeConfig.NumExperts"/>
    /// experts. Present on <see cref="DotLLM.Core.Configuration.Architecture.Mixtral"/>
    /// today; extensible to Qwen*-MoE and Phi-3.5-MoE via the same record.
    /// </summary>
    public MoeConfig? Moe { get; init; }

    /// <summary>
    /// Gated DeltaNet (GDN) SSM configuration. Non-null iff
    /// <see cref="Architecture"/> is
    /// <see cref="DotLLM.Core.Configuration.Architecture.Qwen3MoeHybrid"/>.
    /// Carries GDN-specific parameters (state size, head counts, attention
    /// interval) that do not map onto the Mamba-2 <see cref="SsmConfig"/>.
    /// </summary>
    public GatedDeltaNetConfig? GdnConfig { get; init; }

    /// <summary>
    /// True when the Gated-DeltaNet weights the model loads from this config are in the Hugging Face value-head order (grouped by key head) instead of the GGUF / llama.cpp tiled order the
    /// recurrence consumes (<c>kh = vh % NKHead</c>). Set by <c>Qwen35MoeConfigExtractor</c>: the safetensors / Mach1 path copies the HF tensors verbatim
    /// (<c>LoadGdnLayerFromMach1</c>, no reorder), which is only consistent when <c>NKHead == NVHead</c>. The PEFT adapter loader refuses GDN sites for such a model with
    /// <c>NKHead != NVHead</c> instead of permuting for a base that is not tiled (#2196).
    /// </summary>
    public bool GdnValueHeadsHfGrouped { get; init; }

    /// <summary>
    /// PrismML blockwise-Hadamard weight fold (GGUF <c>prism.hadamard.*</c>). Non-null only for
    /// checkpoints stored in a rotated basis — currently the Bonsai 2 ternary family.
    /// </summary>
    /// <remarks>
    /// When present, every folded weight's input activation must be transformed before the matmul
    /// (and rotated lookup tables un-transformed after the lookup). Ignoring it does not fail: the
    /// weights are well-formed values in the wrong basis, so the model generates fluent nonsense.
    /// </remarks>
    public HadamardFoldConfig? HadamardFold { get; init; }

    /// <summary>
    /// Number of trailing Multi-Token Prediction (MTP / "NextN") head layers present in the
    /// checkpoint, beyond <see cref="NumLayers"/> trunk layers. 0 (default) means the GGUF has
    /// no MTP head — self-speculative decoding is unavailable and every other code path is
    /// byte-for-byte unaffected. Mirrors llama.cpp's <c>{arch}.nextn_predict_layers</c> GGUF key
    /// (PR ggml-org/llama.cpp#22673) and the DeepSeek-V3 "NextN" naming it reuses. Qwen3.6's MTP
    /// GGUFs set this to 1: the checkpoint's raw <c>block_count</c> is trunk+MTP combined, and
    /// the GGUF config extractor subtracts this value back out so
    /// <see cref="NumLayers"/> always denotes trunk-only layers — every existing consumer of
    /// <see cref="NumLayers"/> (KV-cache sizing, per-layer arrays, hybrid layout) keeps seeing
    /// exactly the trunk stack it already expects, with the MTP head loaded and driven
    /// separately (see <c>IModel.SupportsMtp</c>).
    /// </summary>
    public int NextnPredictLayers { get; init; }

    /// <summary>
    /// Diffusion-decoding configuration for masked-canvas text-diffusion models
    /// (DiffusionGemma). Non-null only for a diffusion checkpoint; null for every
    /// autoregressive architecture — those models are unaffected by this slot.
    /// Carries the canvas length, denoising-step budget, entropy/temperature
    /// schedule, and the tokenizer-resolved mask token id.
    /// </summary>
    public DiffusionConfig? DiffusionConfig { get; init; }

    /// <summary>
    /// Per-Layer Embeddings (PLE) configuration for the Gemma-4 dense text tower
    /// (<c>gemma4_text</c>, e.g. E2B/E4B). Non-null only when the checkpoint ships the
    /// PLE tables (<c>embed_tokens_per_layer</c> + <c>per_layer_model_projection</c> +
    /// the per-layer gate/projection/norm). When set, the forward pass computes the
    /// per-layer input tensor once after the embedding lookup and injects a gated
    /// residual into every decoder layer's output. Null for every other architecture
    /// (including the Gemma-4 MoE backbone and Gemma 3) — those paths are unaffected.
    /// </summary>
    public PerLayerEmbeddingConfig? PerLayerEmbedding { get; init; }

    /// <summary>Jinja2 chat template from model metadata. Null if not present.</summary>
    public string? ChatTemplate { get; init; }

    /// <summary>
    /// Sequence-pooling strategy declared by the checkpoint (GGUF <c>{arch}.pooling_type</c>).
    /// Null when the checkpoint does not declare one — which is the case for every ordinary
    /// generative decoder. Consumed by the embeddings path (issue #451); ignored elsewhere.
    /// </summary>
    public PoolingType? PoolingType { get; init; }

    /// <summary>
    /// True for an embedding-only tower whose attention is bidirectional with symmetric sliding windows
    /// (EmbeddingGemma, GGUF arch <c>gemma-embedding</c>, llama.cpp <c>causal_attn = false</c>). Such a model only
    /// supports the cacheless <see cref="IEmbeddingModel.ForwardHidden(ReadOnlySpan{int}, ReadOnlySpan{int}, int)"/> path; a causal <c>Forward</c> would silently
    /// produce wrong hidden states, so it is refused.
    /// </summary>
    public bool BidirectionalAttention { get; init; }

    /// <summary>
    /// Layer indices that skip RoPE entirely (NoPE — "no positional encoding").
    /// Null or empty means every layer applies RoPE per the standard
    /// <see cref="RoPEConfig"/>. SmolLM3 ships a sparse pattern
    /// (every 4th layer — indices 3, 7, 11, ... on the 3B SKU). The forward
    /// pass tests <see cref="IsNoRopeLayer(int)"/> per layer and conditionally
    /// skips the RoPE rotation while leaving the rest of the GQA pipeline
    /// (projections, attention, output) intact. Non-RoPE architectures
    /// (Mamba-3, MLA decoupled-rope, ...) ignore this field.
    /// </summary>
    public IReadOnlyList<int>? NoRopeLayers { get; init; }

    /// <summary>
    /// True when this configuration targets a Gemma-family architecture. Gemma
    /// requires the four-RMSNorm-per-layer residual layout, the <c>(1+w)</c>
    /// RMSNorm weight convention, GeGLU FFN activation, and <c>sqrt(hidden)</c>
    /// embedding scaling — all gated behind this single predicate so every other
    /// architecture keeps the standard two-norm SwiGLU path untouched.
    /// </summary>
    public bool IsGemmaArchitecture =>
        Architecture is DotLLM.Core.Configuration.Architecture.Gemma3
                     or DotLLM.Core.Configuration.Architecture.Gemma4
                     or DotLLM.Core.Configuration.Architecture.DiffusionGemma
                     or DotLLM.Core.Configuration.Architecture.Gemma3n
                     or DotLLM.Core.Configuration.Architecture.GemmaEmbedding;

    /// <summary>
    /// Gemma-3n AltUp / Laurel / activation-sparsity configuration. Non-null iff
    /// <see cref="Architecture"/> is <see cref="DotLLM.Core.Configuration.Architecture.Gemma3n"/>;
    /// null for every other architecture (including <see cref="DotLLM.Core.Configuration.Architecture.Gemma4"/>,
    /// which reuses the same PLE / shared-KV / dual-RoPE plumbing but has no
    /// AltUp or Laurel blocks). See <see cref="Gemma3nConfig"/>.
    /// </summary>
    public Gemma3nConfig? Gemma3n { get; init; }

    /// <summary>
    /// Qwen4-Exp hyper-connection / QSA-indexer / n-gram-embedding parameters. Non-null iff <see cref="Architecture"/> is
    /// <see cref="DotLLM.Core.Configuration.Architecture.Qwen4Exp"/>; null for every other architecture. See <see cref="Qwen4ExpConfig"/>.
    /// </summary>
    public Qwen4ExpConfig? Qwen4Exp { get; init; }

    /// <summary>
    /// DiffuSpace Clover (<c>clover_moe</c>) block-diffusion metadata. Non-null iff the GGUF declares <c>clover_moe</c>, which runs on the
    /// <see cref="DotLLM.Core.Configuration.Architecture.Qwen3MoeHybrid"/> host (issue #1794). See <see cref="CloverConfig"/>.
    /// </summary>
    public CloverConfig? Clover { get; init; }

    /// <summary>
    /// Ripple (<c>ricursive</c>) gated-attention / value-residual / FFN-clamp / embedding-scale switches. Non-null iff
    /// <see cref="Architecture"/> is <see cref="DotLLM.Core.Configuration.Architecture.Ricursive"/>; null for every other architecture.
    /// See <see cref="RicursiveConfig"/>.
    /// </summary>
    public RicursiveConfig? Ricursive { get; init; }

    /// <summary>
    /// Muse Glimmer (<c>muse-glimmer</c>) head and norm parameters. Non-null iff <see cref="Architecture"/> is
    /// <see cref="DotLLM.Core.Configuration.Architecture.MuseGlimmer"/>; null for every other architecture. See <see cref="MuseGlimmerConfig"/>.
    /// </summary>
    public MuseGlimmerConfig? MuseGlimmer { get; init; }

    /// <summary>
    /// Mistral 5 Nano (<c>nemochonk</c>) layer pattern, SSM, indexer, hyper-connection and MoE parameters. Non-null iff <see cref="Architecture"/> is
    /// <see cref="DotLLM.Core.Configuration.Architecture.NemoChonk"/>; null for every other architecture. See <see cref="NemoChonkConfig"/>.
    /// </summary>
    public NemoChonkConfig? NemoChonk { get; init; }

    /// <summary>
    /// OVHcloud Olala parameters (Mamba-3 MIMO + differential TPA + latent MoE); non-null only when <see cref="Architecture"/> is
    /// <see cref="DotLLM.Core.Configuration.Architecture.Olala"/>. See <see cref="OlalaConfig"/>.
    /// </summary>
    public OlalaConfig? Olala { get; init; }

    /// <summary>
    /// Inkling 2 parameters (loop, depth mixing, relative-position attention, short convs, SITU MoE); non-null only when
    /// <see cref="Architecture"/> is <see cref="DotLLM.Core.Configuration.Architecture.Inkling2"/>. See <see cref="Inkling2Config"/>.
    /// </summary>
    public Inkling2Config? Inkling2 { get; init; }

    /// <summary>
    /// Optional per-attention-type RoPE override for the FULL-attention layers
    /// (Gemma 4 / DiffusionGemma). When non-null, every layer flagged as a
    /// full-attention layer by <see cref="IsFullAttentionLayer(int)"/> applies
    /// this RoPE configuration instead of <see cref="RoPEConfig"/>; sliding-window
    /// layers always use <see cref="RoPEConfig"/>. Gemma 4 ships full layers with a
    /// larger base (<c>rope_theta = 1e6</c>) and a partial-rotary factor (see
    /// <see cref="PartialRotaryFactor"/>) while the sliding layers keep the local
    /// base (<c>rope_theta = 1e4</c>). Null for every architecture that uses a
    /// single RoPE configuration across all layers (including Gemma 3) — the
    /// per-layer dispatch then collapses to the single <see cref="RoPEConfig"/>.
    /// </summary>
    public RoPEConfig? GlobalRoPEConfig { get; init; }

    /// <summary>
    /// Mistral-3 / Ministral-3 (Llama-4-style) attention temperature tuning, GGUF
    /// <c>mistral3.attention.temperature_scale</c>. 0 = disabled (every other model). When non-zero
    /// the post-RoPE query of the token at position <c>p</c> is multiplied by
    /// <see cref="AttnTemperatureAt"/> on every layer — llama.cpp <c>llm_graph_input_attn_temp</c> /
    /// <c>mistral3.cpp</c> (issue #743).
    /// </summary>
    public float AttnTemperatureScale { get; init; }

    /// <summary>
    /// Position bucket width for <see cref="AttnTemperatureScale"/> (llama.cpp
    /// <c>n_attn_temp_floor_scale</c> = the YaRN original context length). Ignored when the scale is 0.
    /// </summary>
    public int AttnTemperatureFloorScale { get; init; }

    /// <summary>
    /// Per-position query multiplier <c>log(floor(pos / floorScale) + 1) * scale + 1</c>
    /// (llama.cpp <c>llm_graph_input_attn_temp::set_input</c>, offset 0, double-precision log).
    /// Returns exactly 1 when the feature is disabled.
    /// </summary>
    /// <param name="position">Absolute token position.</param>
    public float AttnTemperatureAt(int position)
    {
        if (AttnTemperatureScale == 0f || AttnTemperatureFloorScale <= 0) return 1.0f;
        return (float)(Math.Log(Math.Floor((double)position / AttnTemperatureFloorScale) + 1.0) * AttnTemperatureScale + 1.0);
    }

    /// <summary>
    /// Optional partial-rotary factor applied to the FULL-attention layers
    /// (Gemma 4 <c>partial_rotary_factor</c>, e.g. 0.25). When non-null, only the
    /// leading <c>round(PartialRotaryFactor * head_dim)</c> (rounded down to an
    /// even count) dimensions of each head are rotated by the full-attention RoPE;
    /// the remaining dimensions pass through unchanged. Mirrors HF's
    /// <c>partial_rotary_factor</c> on the global attention type. Null means full
    /// rotation (factor 1.0) — the default for every architecture and for Gemma 4's
    /// sliding-window layers.
    /// </summary>
    public float? PartialRotaryFactor { get; init; }

    /// <summary>
    /// Optional KV-head count for the FULL-attention layers (Gemma 4
    /// <c>num_global_key_value_heads</c>, e.g. 2). When non-null, full-attention
    /// layers use this GQA group size instead of <see cref="NumKvHeads"/>;
    /// sliding-window layers always use <see cref="NumKvHeads"/>
    /// (Gemma 4 <c>num_key_value_heads</c>, e.g. 8). Null means a single uniform
    /// KV-head count across all layer types — the default for every architecture
    /// other than Gemma 4.
    /// </summary>
    public int? NumGlobalKvHeads { get; init; }

    /// <summary>
    /// True for the Gemma-4 MoE backbone (and the DiffusionGemma tower that
    /// reuses it), which the forward pass treats with the dedicated Gemma-4 graph:
    /// V projected from the raw K projection on V-less (global) layers, a
    /// weight-less RMSNorm on V, attention softmax scale 1.0, a dual <i>parallel</i>
    /// FFN (a dense GeGLU MLP summed with a 128-expert MoE), a custom router
    /// (<c>rms(attn_out)·1/sqrt(hidden)·ffn_gate_inp_s</c> then <c>ffn_gate_inp·…</c>),
    /// a per-expert down-projection scale, and a per-layer <c>layer_output_scale</c>.
    /// All other Gemma-family configs (Gemma 3) leave this false. Gated as a flag
    /// (not derived from <see cref="Architecture"/>) so the dense-Gemma path stays
    /// untouched and the seam is explicit. See
    /// <c>docs/diffusiongemma/GEMMA4-GRAPH-SPEC.md</c>.
    /// </summary>
    public bool Gemma4DualFfn { get; init; }

    /// <summary>
    /// Optional per-head dimension for the FULL-attention layers (Gemma 4
    /// <c>global_head_dim</c>, e.g. 512 vs the sliding <c>head_dim</c> 256). When
    /// non-null and different from <see cref="HeadDim"/>, the full-attention layers
    /// project Q/K/V at a different per-head width than the sliding layers; the CPU
    /// forward pass resolves the layer head dim per layer via
    /// <see cref="GetLayerHeadDim(int)"/> and sizes its scratch buffers for the
    /// larger of the two. Null, or equal to <see cref="HeadDim"/>, means a uniform
    /// head dimension across all layer types — every non-Gemma-4 architecture
    /// leaves this null and is unaffected.
    /// </summary>
    public int? GlobalHeadDim { get; init; }

    /// <summary>
    /// Per-head dimension of V (and of the attention output feeding <c>o_proj</c>) when it differs from the Q/K head
    /// dim <see cref="HeadDim"/> (MiMo-V2: K 192, V 128). Null = V uses <see cref="HeadDim"/> (every other
    /// non-MLA architecture). Resolve through <see cref="GetValueHeadDim"/>.
    /// </summary>
    public int? ValueHeadDim { get; init; }

    /// <summary>The V head dimension: <see cref="ValueHeadDim"/> when set, else <see cref="HeadDim"/>.</summary>
    public int GetValueHeadDim() => ValueHeadDim ?? HeadDim;

    /// <summary>
    /// True when V's head dim differs from Q/K's (<see cref="ValueHeadDim"/> set and unequal to <see cref="HeadDim"/>).
    /// Backends whose attention kernels assume one head dim for Q, K and V must reject such a model explicitly.
    /// </summary>
    public bool HasDistinctValueHeadDim => ValueHeadDim is int v && v != HeadDim;

    /// <summary>
    /// Constant multiplier applied to the attention-layer value contribution (MiMo-V2 <c>attention_value_scale</c> 0.707,
    /// GGUF <c>{arch}.attention.value_scale</c>). V is linear in the attention output, so it is equivalent to scaling V or
    /// the pre-<c>o_proj</c> attention output. Null = 1.
    /// </summary>
    public float? AttentionValueScale { get; init; }

    /// <summary>
    /// Returns the per-head dimension for <paramref name="layerIdx"/>. Full-attention
    /// layers use <see cref="GlobalHeadDim"/> when set (Gemma 4 <c>global_head_dim</c>);
    /// sliding-window layers and every other architecture use <see cref="HeadDim"/>.
    /// Collapses to a uniform <see cref="HeadDim"/> when <see cref="GlobalHeadDim"/>
    /// is null, so non-Gemma-4 forwards are unaffected.
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(
        System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    public int GetLayerHeadDim(int layerIdx)
    {
        if (GlobalHeadDim is int g && IsFullAttentionLayer(layerIdx))
            return g;
        return HeadDim;
    }

    /// <summary>
    /// Returns the KV-head count for <paramref name="layerIdx"/>. Full-attention
    /// layers use <see cref="NumGlobalKvHeads"/> when set (Gemma 4); sliding-window
    /// layers and every other architecture use <see cref="NumKvHeads"/>. Collapses
    /// to a uniform <see cref="NumKvHeads"/> when <see cref="NumGlobalKvHeads"/> is
    /// null, so non-Gemma-4 models are unaffected. This is the single source of
    /// truth for per-layer KV-head resolution (backends delegate here rather than
    /// re-deriving it) and feeds <see cref="DotLLM.Core.Attention.KvGeometry.FromConfig(ModelConfig)"/>.
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(
        System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    public int GetLayerKvHeads(int layerIdx)
    {
        if (NumGlobalKvHeads is int g && IsFullAttentionLayer(layerIdx))
            return g;
        return NumKvHeads;
    }

    /// <summary>
    /// Returns true when <paramref name="layerIdx"/> is a FULL-attention layer.
    /// A layer is full-attention when <see cref="PerLayerSlidingWindow"/> is set
    /// and the entry for that layer is <see langword="null"/> (no sliding window);
    /// it is a sliding-window layer when the entry is a positive window size. When
    /// <see cref="PerLayerSlidingWindow"/> is null the model has no per-layer
    /// attention-type distinction — every layer is treated as full-attention
    /// (returns true), so the per-attention-type RoPE / KV-head overrides collapse
    /// to the model-wide defaults.
    /// </summary>
    public bool IsFullAttentionLayer(int layerIdx)
    {
        var perLayer = PerLayerSlidingWindow;
        if (perLayer is null || (uint)layerIdx >= (uint)perLayer.Count)
            return true;
        return perLayer[layerIdx] is null;
    }

    /// <summary>
    /// The sliding-window size of <paramref name="layer"/>, or <see langword="null"/> for a full-attention layer.
    /// <see cref="PerLayerSlidingWindow"/> wins when set; otherwise <see cref="SlidingWindowSize"/> applies, modulated by
    /// <see cref="SlidingWindowPattern"/>: pattern N &gt; 0 windows only the layers where <c>layer % N &lt; N - 1</c>
    /// (llama.cpp <c>set_swa_pattern(N, dense_first=false)</c>; gpt-oss N=2: even layers windowed, odd dense).
    /// </summary>
    /// <param name="layer">Model layer index.</param>
    /// <returns>The window in positions, or <see langword="null"/> when the layer attends the whole context.</returns>
    public int? SlidingWindowOf(int layer)
    {
        var perLayer = PerLayerSlidingWindow;
        if (perLayer is not null && (uint)layer < (uint)perLayer.Count)
            return perLayer[layer];
        if (SlidingWindowSize is null) return null;
        int pattern = SlidingWindowPattern;
        if (pattern <= 0) return SlidingWindowSize;
        return (layer % pattern) < pattern - 1 ? SlidingWindowSize : null;
    }

    /// <summary>
    /// Number of trailing layers that REUSE an earlier layer's KV instead of
    /// projecting/caching their own (Gemma-4 E2B/E4B
    /// <c>attention.shared_kv_layers</c>; llama.cpp <c>n_layer_kv_from_start =
    /// n_layer - shared_kv_layers</c>). Zero (the default) means every layer has
    /// its own KV — all non-Gemma-4-PLE architectures are unaffected. When
    /// positive, layers <c>[NumLayers - NumSharedKvLayers, NumLayers)</c> skip
    /// their K/V projections entirely and attend over the KV of
    /// <see cref="SharedKvDonorLayer(int)"/> (the last own-KV layer of the same
    /// attention type: sliding layers borrow the last own-KV sliding layer,
    /// full-attention layers the last own-KV full layer).
    /// </summary>
    public int NumSharedKvLayers { get; init; }

    /// <summary>
    /// True for the dense Gemma-4 variants (E2B/E4B): a Gemma-4 graph with no routed-MoE
    /// block and/or per-layer embeddings (PLE) and trailing shared-KV layers. Implemented
    /// on the CPU backend only; the CUDA and Vulkan backends model Gemma-4 as the dual-FFN
    /// MoE (26B-A4B) and must reject this shape up front (issue #730).
    /// </summary>
    public bool IsGemma4DensePle
        => Gemma4DualFfn && (Moe is null || PerLayerEmbedding is not null || NumSharedKvLayers > 0);

    /// <summary>
    /// Actionable refusal for GPU backends asked to run a MiMo-V2 (<c>mimo2</c>) model. Their attention kernels, KV caches and
    /// generic MoE paths assume one head dim for Q, K and V; MiMo-V2 has K 192 / V 128, a sliding-window ring with sinks on 39
    /// of 48 layers and Q2_K/IQ expert banks that the generic MoE loaders would widen to F32. Running it anyway would load and
    /// produce wrong logits silently, so refuse. CPU is the reference backend (issue #936).
    /// </summary>
    public static string MiMoV2UnsupportedMessage(string backend)
        => $"The MiMo-V2 architecture (GGUF 'mimo2', Xiaomi MiMo-V2 / V2.5 / V2.6-Flash) is not supported on the {backend} backend (or mode) yet - the CPU and the single-device Vulkan model run it: "
         + "its attention uses V head_dim 128 with Q/K head_dim 192 (every GPU attention kernel and KV cache here assumes one head dim), "
         + "it needs a sliding-window KV ring with learned attention sinks on the sliding layers, and its low-bit routed-expert banks "
         + "(Q2_K / IQ1_M / IQ2_*) are not kept packed by the generic MoE path. Use --device cpu. "
         + "Tracked in https://github.com/jamesburton/dotLLM/issues/935 (CPU reference: #936).";

    /// <summary>Actionable refusal for <see cref="Architecture.Mellum"/> (GGUF <c>mellum</c>) on GPU backends (epic #2503: Vulkan and CUDA are later phases).</summary>
    /// <param name="backend">Backend name shown to the user.</param>
    /// <returns>The refusal message.</returns>
    public static string MellumUnsupportedMessage(string backend)
        => $"The mellum architecture (JetBrains Mellum 2.1, GGUF 'mellum') runs on the CPU only for now (issue #2504); the {backend} backend refuses it - "
         + "the generic GPU hosts apply one RoPE table to every layer, but Mellum uses YaRN (factor 16, cos/sin x 1.2773) on its full-attention layers and plain RoPE on the sliding-window ones, "
         + "so loading it there would run and silently produce wrong text. Use --device cpu.";

    /// <summary>Actionable refusal for <see cref="Architecture.Glm4Moe"/> (GGUF <c>glm4moe</c>), whose forward pass is not implemented yet.</summary>
    /// <param name="backend">Backend name shown to the user.</param>
    /// <returns>The refusal message.</returns>
    public static string Glm4MoeUnsupportedMessage(string backend)
        => $"The glm4moe architecture (GGUF 'glm4moe', HF Glm4MoeForCausalLM: GLM-4.5-Air / REAP / GLM-4.5) has CPU (#1599) and Vulkan (#1600) forward passes only; the {backend} backend refuses it - "
         + "loading it through a generic GPU loader would run the wrong layer algebra "
         + "(sigmoid + selection-bias routing, partial NeoX RoPE, QKV bias, shared expert, NextN block) and produce garbage silently. "
         + "Use --device cpu or --device vulkan.";

    /// <summary>
    /// Per-head Q/K RMS-norm switch carried by the HF <c>use_qk_norm</c> flag (GLM-4.5 355B: true; GLM-4.5-Air: false). <see langword="null"/> means
    /// "not declared": GGUF metadata has no such key, the loader must discover it from the presence of <c>blk.N.attn_q_norm.weight</c>
    /// (see <c>Glm4MoeTensorCensus</c>).
    /// </summary>
    public bool? UseQkNorm { get; init; }

    /// <summary>Actionable message for backends that cannot run <see cref="Architecture.Flint"/> yet.</summary>
    /// <param name="backend">Backend name shown to the user.</param>
    /// <returns>The refusal message.</returns>
    public static string FlintUnsupportedMessage(string backend)
        => $"The Flint architecture (GGUF 'flint', Recursive Flint) is not supported on the {backend} backend yet - the CPU backend and the "
         + "single-device Vulkan model run it: this path lacks NoPE on the full-attention layers inside the MoE loop, sinks on every layer, a "
         + "quantised ungated shared-expert path and, for the official file, Q4_1 kernels. Use --device cpu or a single Vulkan device. "
         + "Tracked in https://github.com/jamesburton/dotLLM/issues/1157 (Vulkan F4 #1171, CUDA F6).";

    /// <summary>Actionable message for backends that cannot run <see cref="IsGemma4DensePle"/> models.</summary>
    public static string Gemma4DensePleUnsupportedMessage(string backend)
        => $"The Gemma-4 dense variant (E2B/E4B: per-layer embeddings, shared-KV layers, no MoE block) "
         + $"is not supported on the {backend} backend; only the CPU backend implements it. Support is "
         + "tracked as a priority in https://github.com/jamesburton/dotLLM/issues/734 (dense Gemma-4 E4B on Vulkan and CUDA). "
         + "Use --device cpu (much slower), or --device auto, which falls back to CPU with a warning.";

    /// <summary>
    /// Returns true when <paramref name="layerIdx"/> projects and stores its own
    /// K/V. False only for the trailing <see cref="NumSharedKvLayers"/> shared-KV
    /// layers (Gemma-4 E2B/E4B); always true when sharing is off.
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(
        System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    public bool LayerHasOwnKv(int layerIdx)
        => NumSharedKvLayers <= 0 || layerIdx < NumLayers - NumSharedKvLayers;

    /// <summary>
    /// Returns the donor layer whose KV a shared-KV layer reuses. Mirrors
    /// llama.cpp's gemma3n/gemma4 reuse rule
    /// (<c>n_layer_kv_from_start - (is_swa(il) ? 2 : 1)</c>): with
    /// <c>kvFromStart = NumLayers - NumSharedKvLayers</c>, a sliding-window shared
    /// layer borrows layer <c>kvFromStart - 2</c> (the last own-KV sliding layer)
    /// and a full-attention shared layer borrows <c>kvFromStart - 1</c> (the last
    /// own-KV full layer). Only meaningful when <see cref="LayerHasOwnKv(int)"/>
    /// is false for <paramref name="layerIdx"/>.
    /// </summary>
    public int SharedKvDonorLayer(int layerIdx)
    {
        int kvFromStart = NumLayers - NumSharedKvLayers;
        return kvFromStart - (IsFullAttentionLayer(layerIdx) ? 1 : 2);
    }

    /// <summary>
    /// Returns true when <paramref name="layerIdx"/> should skip the per-layer
    /// RoPE rotation (NoPE behaviour). Defaults to false when
    /// <see cref="NoRopeLayers"/> is null or empty — every layer applies RoPE.
    /// </summary>
    public bool IsNoRopeLayer(int layerIdx)
    {
        if (NoRopeLayers is null || NoRopeLayers.Count == 0)
            return false;
        return NoRopeLayers.Contains(layerIdx);
    }
}
