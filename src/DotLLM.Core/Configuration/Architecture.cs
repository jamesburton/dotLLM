namespace DotLLM.Core.Configuration;

/// <summary>
/// Supported model architectures.
/// </summary>
public enum Architecture
{
    /// <summary>Meta Llama family.</summary>
    Llama,

    /// <summary>Mistral AI family.</summary>
    Mistral,

    /// <summary>Microsoft Phi family.</summary>
    Phi,

    /// <summary>Alibaba Qwen family.</summary>
    Qwen,

    /// <summary>
    /// DeepSeek family (pre-V2; legacy GGUF metadata placeholder).
    /// Prefer <see cref="DeepSeekV2"/> or <see cref="DeepSeekV3"/> for supported
    /// MLA-based checkpoints.
    /// </summary>
    [System.Obsolete("Architecture.DeepSeek is a legacy pre-V2 placeholder kept for GGUF metadata compatibility. Use DeepSeekV2 or DeepSeekV3.")]
    DeepSeek,

    /// <summary>
    /// DeepSeek-V2 family (<c>model_type=deepseek_v2</c>,
    /// <c>architectures[0]=DeepseekV2ForCausalLM</c>). Multi-head Latent
    /// Attention (MLA) with low-rank Q/KV factorisation + decoupled RoPE,
    /// combined with dense MoE in later layers (governed by
    /// <c>first_k_dense_replace</c>). Lite variant: 16 heads, qk_nope=128,
    /// qk_rope=64, v_head=128, kv_lora_rank=512, q_lora_rank=1536. Carries
    /// optional YaRN rope scaling. See <see cref="DotLLM.Core.Models.MlaConfig"/>.
    /// </summary>
    DeepSeekV2,

    /// <summary>
    /// DeepSeek-V3 family (<c>model_type=deepseek_v3</c>,
    /// <c>architectures[0]=DeepseekV3ForCausalLM</c>). Same MLA attention
    /// mechanism as V2 plus V3-specific MoE refinements (sigmoid router
    /// scoring, node-level aux-loss-free routing) — wired into the same
    /// <see cref="DotLLM.Core.Models.MlaConfig"/> for the attention side.
    /// </summary>
    DeepSeekV3,

    /// <summary>
    /// NVIDIA Nemotron-H — hybrid Mamba2 SSM + Transformer attention/MLP per layer.
    /// Used by the Nemotron-3 family. GGUF architecture string: <c>nemotron_h</c>.
    /// </summary>
    NemotronH,

    /// <summary>
    /// NVIDIA Nemotron-H-MoE — the Nemotron-H hybrid Mamba2/attention stack with the
    /// dense MLP replaced by a DeepSeek-V3-style MoE (sigmoid router with per-expert
    /// bias, expert-weight norm + scale, ungated squared-ReLU experts, one shared
    /// expert) plus an optional MTP head layer. Used by Nemotron 3.5 Lightning
    /// (30B-A3B) and Bolt (74B-A9B, LatentMoE). GGUF architecture string: <c>nemotron_h_moe</c> — a separate
    /// llama.cpp arch from <c>nemotron_h</c>. The MoE forward runs on CPU (#375), Vulkan (#1045)
    /// and CUDA (#403, experts resident in VRAM).
    /// </summary>
    NemotronHMoe,

    /// <summary>
    /// Mamba-3 (Lahoti et al., ICLR 2026, arXiv 2603.15569) — pure SSM with
    /// trapezoidal discretization, data-dependent RoPE on B/C, and optional
    /// MIMO. No convolution, no attention. HF <c>model_type</c>: <c>mamba3</c>.
    /// GGUF has no upstream mapping as of 2026-04-19, so loading is
    /// safetensors-first (see <see cref="DotLLM.Core.Models.Mamba3Config"/>).
    /// </summary>
    Mamba3,

    /// <summary>
    /// Mistral Mixtral family — dense transformer with top-k MoE FFN in every
    /// layer. HF <c>model_type</c>: <c>mixtral</c>. Same attention path as
    /// <see cref="Mistral"/> (GQA, RoPE, no sliding window by default); the
    /// MLP is replaced by <c>num_local_experts</c> parallel SwiGLU experts
    /// with <c>num_experts_per_tok</c> active per token. Shared experts are
    /// <b>not</b> a Mixtral thing (DeepSeek-V3 / old Qwen1.5-MoE territory,
    /// tracked separately). See <see cref="DotLLM.Core.Models.MoeConfig"/>.
    /// </summary>
    Mixtral,

    /// <summary>
    /// Alibaba Qwen-MoE family — Qwen1.5-MoE-A2.7B (<c>model_type=qwen2_moe</c>),
    /// Qwen2-MoE, Qwen3-MoE (<c>model_type=qwen3_moe</c>). Shares the Qwen
    /// attention path (GQA, NeoX-pair RoPE, optional sliding window, Qwen3
    /// QK-norm) with the dense <see cref="Qwen"/> variant but replaces the
    /// FFN with a top-k MoE block using HF tensor names
    /// <c>mlp.gate</c> + <c>mlp.experts.{j}.{gate_proj,up_proj,down_proj}</c>
    /// (NOT Mixtral's <c>block_sparse_moe.gate</c> / <c>experts.{j}.w1/w2/w3</c>).
    /// Optional shared-expert branch — a dense SwiGLU MLP running in parallel
    /// on EVERY token, optionally gated by a <c>sigmoid(hidden @ shared_expert_gate)</c>
    /// scalar — is present on Qwen1.5-MoE-A2.7B but absent on Qwen3-MoE.
    /// Qwen3-MoE further interleaves dense-MLP and MoE layers via
    /// <c>decoder_sparse_step</c> and <c>mlp_only_layers</c>. See
    /// <see cref="DotLLM.Core.Models.MoeConfig"/> for the per-layer flags.
    /// </summary>
    QwenMoe,

    /// <summary>
    /// IBM Granite-3.x MoE family — Granite-3.0-3B-A800M-instruct and larger
    /// variants (<c>model_type=granitemoe</c>,
    /// <c>architectures[0]=GraniteMoeForCausalLM</c>). Standard GQA attention
    /// (separate <c>q/k/v/o_proj</c>) paired with a Mixtral-shaped top-k MoE
    /// FFN whose per-expert weights are packed as three fused tensors:
    /// <c>block_sparse_moe.router.layer.weight [E, H]</c>,
    /// <c>block_sparse_moe.input_linear.weight [E, 2*I, H]</c> (per-expert
    /// w1 rows [0:I) + w3 rows [I:2*I)), and
    /// <c>block_sparse_moe.output_linear.weight [E, H, I]</c> (per-expert w2).
    /// No shared expert; top-k is unusually large (8 of 40 for the 3B-A800M
    /// SKU). See <see cref="DotLLM.Core.Models.MoeConfig"/>.
    /// </summary>
    GraniteMoe,

    /// <summary>
    /// Alibaba Qwen3.6 — Gated DeltaNet (GDN) SSM + sparse MoE hybrid.
    /// GGUF architecture string: <c>qwen35moe</c>.
    /// Layers alternate between Gated DeltaNet recurrence (3 of every 4) and full
    /// GQA attention (every 4th layer, controlled by
    /// <c>qwen35moe.full_attention_interval</c>). Both layer types share a sparse
    /// MoE FFN sublayer. The GDN carries a full <c>[n_head, d_k, d_v]</c> matrix
    /// state updated via the delta rule. See
    /// <see cref="DotLLM.Core.Models.GatedDeltaNetConfig"/> for GDN-specific parameters.
    /// References: <see href="https://arxiv.org/abs/2412.06464">Gated Delta Networks
    /// (NVlabs, ICLR 2025)</see>; <see href="https://arxiv.org/abs/2505.09388">Qwen3
    /// Technical Report</see>.
    /// </summary>
    Qwen3MoeHybrid,

    /// <summary>
    /// Dense Qwen3.5 hybrid — the same Gated DeltaNet (GDN) + full-attention layer
    /// alternation as <see cref="Qwen3MoeHybrid"/> (identical GDN recurrence,
    /// <c>qwen35.full_attention_interval</c> gating, RoPE section scheme), but with a
    /// standard dense SwiGLU FFN (<c>ffn_gate/up/down.weight</c>) instead of a sparse MoE
    /// sublayer. GGUF architecture string: <c>qwen35</c> (no <c>moe</c> suffix). First
    /// observed in PrismML's Bonsai-27B ternary model (distilled from Qwen/Qwen3.6-27B).
    /// See <see cref="DotLLM.Core.Models.GatedDeltaNetConfig"/> for GDN-specific parameters.
    /// </summary>
    Qwen3HybridDense,

    /// <summary>
    /// HuggingFace SmolLM3 — Llama-shaped GQA transformer (3B SKU: 36 layers,
    /// 16 Q-heads, 4 KV-heads, head_dim=128, hidden=2048, intermediate=11008,
    /// vocab=128256, max_pos=65536). Distinguishing features vs Llama:
    /// <list type="bullet">
    ///   <item><b>NoPE layers</b> — every 4th layer (indices 3, 7, 11, ...
    ///     in the 3B config, supplied via the HF <c>no_rope_layers</c> 0/1
    ///     mask) skips RoPE entirely, attending on position-free Q/K.
    ///     Threaded as a per-layer boolean inside the forward dispatch;
    ///     see <see cref="DotLLM.Core.Models.ModelConfig.NoRopeLayers"/>.</item>
    ///   <item><b>YaRN context extension</b> — long-context SKUs ship
    ///     <c>rope_scaling</c> (<c>type=yarn</c>, factor &gt; 1) that lifts
    ///     the effective context to 128k. The base 3B checkpoint ships
    ///     <c>rope_scaling=null</c>; YaRN fields are surfaced via
    ///     <see cref="DotLLM.Core.PositionEncoding.RoPEConfig.ScalingType"/>.</item>
    ///   <item>Tool calling — Hermes-compatible
    ///     <c>&lt;tool_call&gt;{...}&lt;/tool_call&gt;</c> XML wrapper or
    ///     Pythonic <c>function_name(arg=value, ...)</c> syntax.</item>
    /// </list>
    /// HF discriminators: <c>architectures[0]=SmolLM3ForCausalLM</c>,
    /// <c>model_type=smollm3</c>. Tensor naming is identical to Llama, so
    /// loading routes through the standard <see cref="Llama"/> safetensors
    /// path with a conditional RoPE per layer.
    /// </summary>
    SmolLM3,

    /// <summary>
    /// Google Gemma 3 family. Text-only checkpoints carry
    /// <c>model_type=gemma3_text</c> + <c>architectures[0]=Gemma3TextForCausalLM</c>;
    /// multimodal checkpoints carry <c>model_type=gemma3</c> +
    /// <c>architectures[0]=Gemma3ForConditionalGeneration</c> and house the text-tower
    /// config under a <c>text_config</c> sub-object (we read only the text tower).
    /// <para>
    /// Distinguishing features vs Llama/Mistral/Qwen:
    /// <list type="bullet">
    ///   <item><b>GeGLU MLP</b> — gate path uses GELU (tanh approximation, HF
    ///     <c>hidden_activation=gelu_pytorch_tanh</c>) instead of SiLU; otherwise
    ///     shape-identical to SwiGLU (<c>down(act(gate(x)) * up(x))</c>).</item>
    ///   <item><b>RMSNorm <c>(1 + weight)</c> convention</b> — every RMSNorm scales by
    ///     <c>(1 + w)</c> rather than <c>w</c>. Absorbed at load time by pre-adding
    ///     <c>1.0</c> to every dequantised norm weight, so the existing kernel runs
    ///     unchanged.</item>
    ///   <item><b>Four RMSNorms per layer</b> — <c>input_layernorm</c>,
    ///     <c>post_attention_layernorm</c>, <c>pre_feedforward_layernorm</c>,
    ///     <c>post_feedforward_layernorm</c>. The post-attn and post-FFN norms run
    ///     <i>between</i> the sublayer output and the residual add (Gemma 2 design,
    ///     retained in Gemma 3).</item>
    ///   <item><b>Per-head Q/K RMSNorms</b> applied before RoPE (dim = <c>head_dim</c>,
    ///     identical plumbing to Qwen3 QK-norm).</item>
    ///   <item><b>Interleaved local/global attention</b> — most layers use
    ///     sliding-window attention of size <c>sliding_window</c>; every
    ///     <c>sliding_window_pattern</c>-th layer (1-indexed) uses full attention.
    ///     Encoded as a per-layer attention-type list on
    ///     <see cref="DotLLM.Core.Models.ModelConfig.PerLayerSlidingWindow"/>.</item>
    ///   <item><b>Query-pre-attn scalar</b> — attention score scale is
    ///     <c>1 / sqrt(query_pre_attn_scalar)</c> instead of the default
    ///     <c>1 / sqrt(head_dim)</c>.</item>
    ///   <item><b>Logit soft-capping</b> — optional <c>tanh(z / cap) * cap</c> applied
    ///     to attention scores (<c>attn_logit_softcapping</c>) and the final LM-head
    ///     logits (<c>final_logit_softcapping</c>). Gemma 2 sets both (50.0 and 30.0);
    ///     Gemma 3 leaves them null but the plumbing is wired regardless via
    ///     <see cref="DotLLM.Core.Models.ModelConfig.AttnLogitSoftcap"/> and
    ///     <see cref="DotLLM.Core.Models.ModelConfig.FinalLogitSoftcap"/>.</item>
    /// </list>
    /// </para>
    /// <para>
    /// Gemma 4 was not yet public when this enum variant was added (2026-05). The
    /// implementation is built for Gemma 3 — the latest publicly-shipped Gemma — and
    /// will forward-port to Gemma 4 cleanly if Google retains the Gemma 2/3 shape. See
    /// <c>.continue-here-step57.md</c> at the repo root for the assumption trail and
    /// the upgrade path when Gemma 4 lands.
    /// </para>
    /// </summary>
    Gemma3,

    /// <summary>
    /// Google Gemma 4 family — the text tower powering DiffusionGemma. Retains the
    /// Gemma 2/3 backbone shape (four RMSNorms per layer, <c>(1 + weight)</c> RMSNorm
    /// convention, GeGLU activation, <c>sqrt(hidden)</c> embedding scaling, per-head
    /// Q/K RMSNorms, interleaved local/global attention, final-logit soft-capping)
    /// and is therefore handled by the same <c>DotLLM.Models</c> transformer
    /// path as <see cref="Gemma3"/> (see
    /// <see cref="DotLLM.Core.Models.ModelConfig.IsGemmaArchitecture"/>).
    /// <para>
    /// <b>Deltas vs <see cref="Gemma3"/>:</b>
    /// <list type="bullet">
    ///   <item><b>Sparse MoE FFN</b> — the dense GeGLU MLP is replaced by a top-k
    ///     dense-routing Mixture-of-Experts block (<c>num_experts</c> experts,
    ///     <c>top_k_experts</c> active per token, per-expert width
    ///     <c>moe_intermediate_size</c>). The MoE variant is identified by
    ///     <see cref="DotLLM.Core.Models.ModelConfig.Moe"/> being non-null. The
    ///     experts are GeGLU (not SwiGLU), honouring
    ///     <see cref="DotLLM.Core.Models.ModelConfig.ActivationFunction"/> exactly as
    ///     the dense Gemma FFN does. Tensor naming follows the Qwen-MoE convention
    ///     (<c>mlp.gate</c> router + <c>mlp.experts.{j}.{gate,up,down}_proj</c>).</item>
    ///   <item><b>Per-attention-type RoPE</b> — full-attention layers and
    ///     sliding-window layers use different RoPE configurations (different
    ///     <c>rope_theta</c>, and the full-attention layers additionally apply a
    ///     <c>partial_rotary_factor</c> so only the leading fraction of each head
    ///     is rotated). Surfaced via
    ///     <see cref="DotLLM.Core.Models.ModelConfig.GlobalRoPEConfig"/> +
    ///     <see cref="DotLLM.Core.Models.ModelConfig.PartialRotaryFactor"/>; the
    ///     sliding layers keep the standard
    ///     <see cref="DotLLM.Core.Models.ModelConfig.RoPEConfig"/>.</item>
    ///   <item><b>Dual KV-head counts / head dims</b> — sliding-window layers use
    ///     <c>num_key_value_heads</c> KV heads at <c>head_dim</c>; full-attention
    ///     layers use <c>num_global_key_value_heads</c> KV heads at
    ///     <c>global_head_dim</c>. Surfaced via
    ///     <see cref="DotLLM.Core.Models.ModelConfig.NumGlobalKvHeads"/> +
    ///     <see cref="DotLLM.Core.Models.ModelConfig.GlobalHeadDim"/>. The current
    ///     CPU forward path supports a uniform head_dim across layer types; a
    ///     checkpoint whose full-attention head_dim differs from its sliding
    ///     head_dim is rejected with a clear deferral message until the shared
    ///     forward-state / KV-cache plumbing is generalised.</item>
    /// </list>
    /// </para>
    /// <para>
    /// HF discriminators: <c>architectures[0]=Gemma4ForCausalLM</c> /
    /// <c>Gemma4TextForCausalLM</c>, <c>model_type=gemma4</c> / <c>gemma4_text</c>.
    /// The DiffusionGemma wrapper (<c>model_type=diffusion_gemma</c> /
    /// <c>diffusion_gemma_text</c>) embeds a Gemma-4 text tower; loading the
    /// diffusion wrapper itself is <see cref="DiffusionGemma"/> (issue #29).
    /// </para>
    /// </summary>
    Gemma4,

    /// <summary>
    /// Google DiffusionGemma — a <b>block masked-diffusion</b> text model built on the
    /// Gemma-4 MoE backbone. HF discriminators: <c>model_type=diffusion_gemma</c>
    /// (text-tower-only checkpoints carry <c>model_type=diffusion_gemma_text</c>),
    /// <c>architectures=["DiffusionGemmaForBlockDiffusion"]</c>.
    /// <para>
    /// <b>Backbone.</b> The transformer tower is byte-identical in shape to
    /// <see cref="Gemma4"/> — four RMSNorms per layer, the <c>(1 + weight)</c>
    /// RMSNorm convention, GeGLU sparse MoE experts, <c>sqrt(hidden)</c> embedding
    /// scaling, per-head Q/K RMSNorms, interleaved local/global attention with
    /// per-attention-type RoPE (full layers <c>rope_theta = 1e6</c> +
    /// <c>partial_rotary_factor = 0.25</c>; sliding layers <c>rope_theta = 1e4</c>),
    /// dual KV-head counts, and final-logit soft-capping. It is therefore handled by
    /// the same <c>DotLLM.Models</c> transformer forward path as <see cref="Gemma4"/>
    /// (<see cref="DotLLM.Core.Models.ModelConfig.IsGemmaArchitecture"/> includes both).
    /// The real 26B-A4B SKU: hidden 2816, 30 layers, 16 heads, 8 sliding-KV / 2
    /// global-KV heads, head_dim 256 (global_head_dim 512), 128 experts top-8,
    /// vocab 262144.
    /// </para>
    /// <para>
    /// <b>Diffusion delta.</b> Instead of autoregressive next-token decoding, the
    /// model refines a fixed-length <c>canvas_length</c> (default 256) canvas of
    /// masked positions over a denoising schedule, attending bidirectionally over the
    /// canvas while cross-attending the causal prompt prefix (the hybrid attention
    /// mask). The diffusion decode parameters (canvas length, denoise schedule,
    /// tokenizer-resolved mask token id) are carried on
    /// <see cref="DotLLM.Core.Models.ModelConfig.DiffusionConfig"/> and consumed by
    /// <c>DiffusionTextGenerator</c>; the backbone weights load through the standard
    /// Gemma-4 MoE safetensors path.
    /// </para>
    /// </summary>
    DiffusionGemma,

    /// <summary>Microsoft BitNet b1.58 family (ternary-weight, I2_S quantization).</summary>
    BitNet,

    /// <summary>
    /// OpenAI gpt-oss family (gpt-oss-20b / gpt-oss-120b). GGUF architecture
    /// string: <c>gpt-oss</c> (llama.cpp <c>LLM_ARCH_OPENAI_MOE</c>). GQA
    /// attention with per-head <b>attention sinks</b> (a learned scalar logit
    /// per head joining the softmax denominator), <b>alternating
    /// sliding-window / dense attention</b> (window on even layers, dense on
    /// odd — llama.cpp <c>set_swa_pattern(2, dense_first=false)</c>), NeoX
    /// RoPE with YaRN scaling, and a routed-MoE FFN in every layer using the
    /// clamped <c>swiglu_oai</c> activation (alpha=1.702, limit=7) with
    /// per-expert biases and softmax-after-top-k router gating. Expert
    /// weights ship in MXFP4.
    /// </summary>
    GptOss,

    /// <summary>
    /// Google Gemma-3n family (e.g. <c>google/gemma-3n-E2B-it</c>,
    /// <c>google/gemma-3n-E4B-it</c>). HF discriminators:
    /// <c>architectures[0]=Gemma3nForConditionalGeneration</c>,
    /// <c>model_type=gemma3n</c> at the top level (multimodal wrapper — text +
    /// vision + audio); the text tower lives under <c>text_config</c>
    /// (<c>model_type=gemma3n_text</c>). Only the text tower is supported here.
    /// <para>
    /// Shares the Gemma 3/4 backbone shape (four RMSNorms per layer, the
    /// <c>(1 + weight)</c> RMSNorm convention, GeGLU-tanh FFN,
    /// <c>sqrt(hidden)</c> embedding scaling, per-head Q/K RMSNorms,
    /// interleaved local/global attention with per-attention-type RoPE base
    /// — <c>rope_theta</c> for full-attention layers,
    /// <c>rope_local_base_freq</c> for sliding layers — and trailing
    /// KV-shared layers via <see cref="DotLLM.Core.Models.ModelConfig.NumSharedKvLayers"/>)
    /// and reuses the same Per-Layer Embeddings (PLE) tables as the dense
    /// Gemma-4 text tower (<see cref="DotLLM.Core.Models.ModelConfig.PerLayerEmbedding"/>
    /// — PLE originated in Gemma 3n). Unlike Gemma 4, Gemma-3n's real config
    /// does not ship a distinct global head-dim / global KV-head count or a
    /// partial-rotary factor — every layer uses the same <c>head_dim</c> /
    /// <c>num_key_value_heads</c>, and both RoPE schedules rotate the full head
    /// (<see cref="DotLLM.Core.Models.ModelConfig.NumGlobalKvHeads"/> /
    /// <see cref="DotLLM.Core.Models.ModelConfig.GlobalHeadDim"/> /
    /// <see cref="DotLLM.Core.Models.ModelConfig.PartialRotaryFactor"/> stay null).
    /// </para>
    /// <para>
    /// <b>Deltas vs <see cref="Gemma4"/> — the genuinely new Gemma-3n-only pieces
    /// (see <see cref="DotLLM.Core.Models.Gemma3nConfig"/>):</b>
    /// <list type="bullet">
    ///   <item><b>AltUp (Alternating Updates)</b> — every decoder layer operates
    ///     on <c>altup_num_inputs</c> (4) parallel hidden-state streams instead of
    ///     one. A per-layer <c>predict</c> step derives a per-token prediction for
    ///     every stream from a router over the active stream (index
    ///     <c>altup_active_idx</c>, default 0); after attention + Laurel + MLP
    ///     produce the "activated" value for the active stream, a per-layer
    ///     <c>correct</c> step propagates that update back across all streams. A
    ///     final unembed-projection + magnitude-matched mean collapses the
    ///     streams to a single hidden vector after the last layer. See
    ///     <c>Gemma3nTextAltUp.predict</c> / <c>.correct</c> in HF
    ///     <c>modeling_gemma3n.py</c>.</item>
    ///   <item><b>Laurel blocks (Learned Augmented Residual Layer)</b> — a
    ///     per-layer low-rank bottleneck (<c>laurel_rank</c>, 64) applied to the
    ///     post-<c>input_layernorm</c> hidden state in parallel with attention;
    ///     its RMSNorm'd output is averaged with the attention residual via
    ///     <c>(attn_gated + laurel_output) / sqrt(2)</c>.</item>
    ///   <item><b>Weight-less V RMSNorm</b> — <c>v_norm</c> has no learned scale
    ///     (<c>with_scale=False</c>), unlike <c>q_norm</c>/<c>k_norm</c>.</item>
    ///   <item><b>Per-layer activation sparsity</b> — a Gaussian top-k gate
    ///     (<c>_gaussian_topk</c>: <c>relu(gate_proj - (mean + std·Φ⁻¹(sparsity)))</c>)
    ///     applied to the FFN gate before the activation function, when
    ///     <c>activation_sparsity_pattern[layer] &gt; 0</c> (the real E4B ships 0.95
    ///     on the first 10 layers, 0.0 thereafter).</item>
    ///   <item><b>PLE injection point differs from Gemma 4</b> — instead of a
    ///     gated residual added directly to the single hidden stream, Gemma-3n's
    ///     PLE gate/act/project/post-norm delta is computed from the
    ///     AltUp-corrected active stream and added only to the NON-active streams
    ///     (<c>corrected_predictions[1:] += first_prediction</c>).</item>
    /// </list>
    /// </para>
    /// <para>
    /// <b>Scope of this pass (issue #136).</b> CPU-only, a dedicated per-layer
    /// method (<c>RunGemma3nLayer</c>) mirroring <c>RunGemma4Layer</c>'s
    /// self-contained style: config detection, weight loading from HF
    /// safetensors, and AltUp/Laurel/PLE/activation-sparsity/shared-KV wired end
    /// to end (including incremental KV-cache decode, reusing the same
    /// <see cref="DotLLM.Core.Attention.IKvCache"/> path as every other
    /// architecture), verified against a synthetic fixture. Every Q/K/V/O/FFN
    /// projection still goes through the quantization-aware GEMM dispatcher, so
    /// quantized checkpoints load and run; the AltUp/Laurel/PLE/activation-
    /// sparsity orchestration itself is F32 scratch (matching the scope PLE's
    /// initial pass set). LoRA is not threaded through this path, and GGUF
    /// loading + the CUDA/Vulkan backends are follow-up work — see the PR
    /// description for the exact boundary.
    /// </para>
    /// </summary>
    Gemma3n,

    /// <summary>
    /// Google Gemma 1 / CodeGemma (llama.cpp GGUF arch <c>gemma</c>). A Llama-shaped
    /// two-norm decoder with GeGLU (tanh-approximate GELU) FFN, <c>sqrt(hidden)</c>
    /// embedding scaling, tied embeddings, NeoX RoPE and head_dim independent of
    /// <c>hidden/heads</c> (2B: MQA, 1 KV head; 7B: MHA). No QK-norm, no post-norms,
    /// no soft-capping, no sliding window. The GGUF converter bakes the <c>(1+w)</c>
    /// RMSNorm convention into the stored weights, so plain-weight RMSNorm kernels apply.
    /// GGUF only (no safetensors mapping yet).
    /// </summary>
    Gemma,

    /// <summary>
    /// Google Gemma 2 (llama.cpp GGUF arch <c>gemma2</c>). The <see cref="Gemma"/> backbone plus
    /// four RMSNorms per layer (post-attention and post-FFN norms before each residual add),
    /// attention-logit soft-capping (50.0), final-logit soft-capping (30.0), alternating
    /// sliding-window / full attention (even layers windowed — llama.cpp
    /// <c>set_swa_pattern(2)</c>) and the <c>query_pre_attn_scalar</c> score scale
    /// (<c>head_dim</c> for 2B/9B, <c>hidden/heads</c> for the 46-layer 27B). GGUF only.
    /// </summary>
    Gemma2,

    /// <summary>
    /// BERT-class bidirectional encoder (llama.cpp <c>bert</c>): post-LayerNorm, learned absolute
    /// positions + token-type embedding, biased projections, GELU FFN. Embedding-only (no LM head);
    /// served via <see cref="DotLLM.Core.Models.IEmbeddingModel"/> (issue #739).
    /// </summary>
    Bert,

    /// <summary>
    /// nomic-embed encoder (llama.cpp <c>nomic-bert</c>): BERT layout with RoPE (NeoX) instead of
    /// absolute positions, fused QKV, SwiGLU FFN, no biases (issue #739).
    /// </summary>
    NomicBert,

    /// <summary>
    /// IBM Granite dense decoder (llama.cpp <c>granite</c>, HF <c>GraniteForCausalLM</c>; Granite-3.x / 4.x). A
    /// Llama-shaped GQA + SwiGLU transformer plus the four Granite scalars: embedding multiplier,
    /// attention multiplier (replaces <c>1/sqrt(head_dim)</c>), residual multiplier (on both sublayer
    /// outputs) and logit scale (logits divided). See <see cref="DotLLM.Core.Models.ModelConfig.ResidualScale"/>,
    /// <see cref="DotLLM.Core.Models.ModelConfig.AttentionScale"/>, <see cref="DotLLM.Core.Models.ModelConfig.LogitScale"/>
    /// and <see cref="DotLLM.Core.Models.ModelConfig.EmbeddingScale"/> (issue #313, #764).
    /// </summary>
    Granite,

    /// <summary>
    /// AllenAI OLMo 2 (llama.cpp <c>olmo2</c>): post-norm-only residual layout (NO attention / FFN pre-norms;
    /// <c>h = x + post_attn_norm(attn(x))</c>, <c>h = h + post_ffn_norm(ffn(h))</c>), full-width Q/K RMSNorm before the
    /// head reshape, NeoX RoPE, SwiGLU. GGUF only; OLMo 3 (sliding window + YaRN) is refused (issue #765).
    /// </summary>
    Olmo2,

    /// <summary>
    /// Qwen4-Exp / Qwen3.8-Flash-Next (llama.cpp <c>qwen4exp</c>, HF <c>qwen4_exp</c>): a 3:1 Gated-DeltaNet / QSA (block-pooled sparse
    /// attention with an indexer) hybrid with a 512-expert softmax MoE + sigmoid-gated shared expert in every layer, a 4-stream gated
    /// residual ("hyper-connection") replacing the pre-norms and final norm, an n-gram hash embedding ("PLE") on one layer and an
    /// optional MTP block. GGUF only (multi-shard). Recognition and config/metadata parsing are implemented; the forward pass is NOT
    /// (every backend refuses it explicitly) — see <see cref="DotLLM.Core.Models.Qwen4ExpConfig"/> and issues #814 / #815.
    /// </summary>
    Qwen4Exp,

    /// <summary>
    /// Xiaomi MiMo-V2 / V2.5 / V2.6-Flash (llama.cpp <c>mimo2</c>, HF <c>MiMoV2ForCausalLM</c>): plain GQA attention + MoE.
    /// Per-layer global/sliding-window mix (<c>hybrid_layer_pattern</c>; window 128 with learned per-head attention sinks on
    /// the sliding layers only), K head_dim 192 but V head_dim 128 (<see cref="DotLLM.Core.Models.ModelConfig.ValueHeadDim"/>),
    /// partial NEOX RoPE (first 64 dims; theta 1e7 global / 1e4 sliding), V scaled by 0.707
    /// (<see cref="DotLLM.Core.Models.ModelConfig.AttentionValueScale"/>), fused QKV, a dense first layer then
    /// sigmoid + selection-bias top-8 MoE with no shared expert. Trailing <c>nextn_predict_layers</c> MTP blocks are
    /// not part of the trunk. See issues #935 / #936.
    /// </summary>
    MiMoV2,

    /// <summary>
    /// Recursive Flint (llama.cpp <c>flint</c>, HF <c>FlintForCausalLM</c>): a Qwen3-MoE-shaped trunk with learned per-head
    /// attention sinks on every layer, a 3:1 sliding-window (513) / full-attention mix with NoPE on the full layers
    /// (<see cref="DotLLM.Core.Models.ModelConfig.NoRopeLayers"/>), per-head QK-RMSNorm, two leading dense layers, then
    /// sigmoid top-6-of-256 routing (renormalised, no selection bias) plus one ungated shared expert. See issues #1157 / #1158.
    /// </summary>
    Flint,

    /// <summary>
    /// Gemma 4 MTP drafter model (llama.cpp GGUF arch <c>gemma4-assistant</c>). A
    /// standalone 4-layer mini-transformer (78M params for E4B, ~407M for larger
    /// variants) that drafts speculative tokens for the <see cref="Gemma4"/> trunk
    /// using Q-only cross-attention into the trunk's KV-cache — no K/V weights, all
    /// layers read K/V directly from the trunk's cache (<c>shared_kv_layers = block_count</c>).
    /// <para>
    /// <b>Forward flow (per draft step):</b>
    /// <c>nextn.pre_projection(concat(embed(token) * sqrt(trunk_hidden), trunk_hidden))</c>
    /// → 4 decoder layers (Q-only GQA cross-attention into trunk KV + GeGLU FFN,
    /// interleaved SWA/full per <c>sliding_window_pattern</c>) →
    /// <c>output_norm</c> → trunk's LM head for logits; <c>nextn.post_projection</c>
    /// output feeds back as the next step's hidden-state input.
    /// </para>
    /// <para>
    /// Ships as a separate GGUF (<c>mtp-*.gguf</c>, ~57 MB for E4B Q4_0) beside the
    /// trunk checkpoint. Attached via <see cref="DotLLM.Core.Models.IMtpHeadAttachable"/>
    /// (issue #959).
    /// </para>
    /// </summary>
    Gemma4Assistant,

    /// <summary>
    /// Liquid AI LFM2 / LFM2.5 MoE (llama.cpp <c>lfm2moe</c>, HF <c>Lfm2MoeForCausalLM</c>): 30 gated short-convolution
    /// layers (<c>in_proj -> B*X -> causal depthwise conv k=L_cache -> C* -> out_proj</c>, no activation, no bias) interleaved
    /// with 10 GQA layers (per-head QK RMS-norm, NeoX RoPE); every layer then has a SwiGLU FFN: dense for the leading
    /// <c>leading_dense_block_count</c> layers, sigmoid + selection-bias top-k MoE (renormalised) after. Tied LM head.
    /// See issue #1015.
    /// </summary>
    Lfm2Moe,

    /// <summary>
    /// Google EmbeddingGemma (llama.cpp <c>gemma-embedding</c>, HF <c>Gemma3TextModel</c> with
    /// <c>use_bidirectional_attention</c>; sentence-transformers Transformer + mean Pooling + Dense + Dense + Normalize).
    /// The <see cref="Gemma3"/> tower (QK-norm, four RMSNorms, GeGLU, dual RoPE, 5:1 local/global) with
    /// <b>bidirectional</b> attention (sliding-window layers see keys within +-<c>(window-1)/2</c> positions on both
    /// sides, llama.cpp <c>LLAMA_SWA_TYPE_SYMMETRIC</c>), no LM head, and two bias-free linear heads
    /// (<c>dense_2</c> 768 to 3072, <c>dense_3</c> 3072 to 768) applied after pooling. CPU only (issue #1399).
    /// </summary>
    GemmaEmbedding,

    /// <summary>
    /// nomic-embed-text-v2-moe (llama.cpp <c>nomic-bert-moe</c>): the <see cref="NomicBert"/> encoder (post-LN, fused QKV, RoPE NeoX)
    /// with a plain biased GELU FFN on even layers and a sparse top-2-of-8 GELU MoE FFN (softmax router, no renormalisation,
    /// no gate projection) on odd layers (<c>moe_every_n_layers = 2</c>); XLM-R SentencePiece Unigram vocabulary. CPU only (issue #1400).
    /// </summary>
    NomicBertMoe,

    /// <summary>
    /// Liquid AI LFM3 (llama.cpp <c>lfm3</c>, HF <c>Lfm3ForCausalLM</c>), a "tri-hybrid": gated short-convolution layers
    /// (<c>L_cache = 7</c>) interleaved with sliding-window (256) and global GQA layers (per-head QK RMS-norm, per-head
    /// sigmoid output gate, NeoX RoPE: theta 1e4 on sliding layers, theta 1e6 with a zero-tail partial rotation on global
    /// layers via <c>rope_freqs.weight</c>), a dense SwiGLU FFN on every layer and sandwich norms (post-operator and post-FFN
    /// RMSNorm before each residual add). Tied LM head. Not a state-space model: only the global layers' KV grows with context.
    /// See issue #1559.
    /// </summary>
    Lfm3,

    /// <summary>
    /// Zhipu GLM-4.5 MoE (llama.cpp <c>glm4moe</c>, HF <c>Glm4MoeForCausalLM</c> / <c>model_type=glm4_moe</c>; GLM-4.5-Air 106B-A12B, the
    /// Cerebras REAP-pruned 82B-A12B with 96 routed experts, GLM-4.5 355B-A32B). Plain GQA (96 q / 8 KV heads, head_dim 128) with
    /// Q/K/V bias and no O bias, partial NeoX RoPE (<c>rope.dimension_count</c> 64 of 128), optional per-head Q/K RMS-norm
    /// (<c>use_qk_norm</c>: false on Air, true on the 355B), pre-norm blocks (<c>blk.N.post_attention_norm</c> is the pre-FFN norm), sigmoid + selection-bias (<c>exp_probs_b</c>)
    /// top-8 routing with renormalised weights, one ungated shared expert, <c>leading_dense_block_count</c> = 1 dense SwiGLU layer, and one
    /// trailing NextN/MTP block counted in <c>block_count</c>. Distinct from GLM-4.7-Flash (<c>deepseek2</c>, MLA).
    /// Config + tensor census only (issue #1598): no forward pass yet, loaders refuse with <see cref="DotLLM.Core.Models.ModelConfig.Glm4MoeUnsupportedMessage"/>.
    /// </summary>
    Glm4Moe,

    /// <summary>
    /// ricursiveAI Ripple (llama.cpp <c>ricursive</c>, HF <c>RicursiveForCausalLM</c> / <c>model_type=ricursive</c>; Ripple-65B-Preview):
    /// a dense, Gemma-3n-like transformer with four RMSNorms per block (sandwich / "PeriNorm"), per-head Q/K RMS-norm, a separate
    /// elementwise sigmoid output gate (<c>attn_gate</c> = HF <c>g_proj</c>, sigmoid in F32) applied before <c>o_proj</c>, a per-layer value
    /// residual (the V input is <c>lerp(x0, normed, sigmoid(lambda_l))</c> with <c>x0</c> the scaled token embeddings), a hybrid of
    /// sliding-window (NeoX RoPE) and full-attention NoPE layers (every 5th layer), a SwiGLU with clamped pre-activations and
    /// embeddings scaled by <c>sqrt(hidden)</c>. No MoE, no biases, no soft-caps. Extra parameters live in
    /// <see cref="DotLLM.Core.Models.ModelConfig.Ricursive"/>. Config + loader + tokenizer only (issue #1643): no forward pass yet,
    /// loaders refuse with <see cref="DotLLM.Core.Models.RicursiveConfig.UnsupportedMessage"/>.
    /// </summary>
    Ricursive,

    /// <summary>
    /// OVHcloud Olala (llama.cpp <c>olala</c>, HF <c>OlalaForCausalLM</c> / <c>model_type=olala</c>; Olala-v1.0-mini-7A1B): a hybrid of
    /// Mamba-3 MIMO mixers (<c>M</c>) and differential tensor-product attention (<c>V</c>, NOT MLA), a 256-expert latent MoE with a
    /// shared expert in every block, no pre-norms (geodesic-rotation residual updates) and no final norm. Layer kinds come from
    /// <see cref="DotLLM.Core.Models.OlalaConfig.LayerTypes"/>. Extra parameters live in
    /// <see cref="DotLLM.Core.Models.ModelConfig.Olala"/>. The Mamba SSM recurrent state is F32 by per-architecture policy
    /// (<see cref="DotLLM.Core.Models.OlalaStatePolicy"/>, issue #1971). See <c>docs/OLALA.md</c>.
    /// </summary>
    Olala,

    /// <summary>
    /// Thinking Machines Inkling 2 (llama.cpp <c>inkling2</c> / <c>inkling2_loop</c>, HF <c>model_type=inkling2_loop</c>;
    /// Inkling-2-Mini): a 24-layer MoE transformer with depth ("attention-residual") mixing of block outputs, local (sliding
    /// window) and global layers that use a learned relative-position bias with per-query sinks instead of RoPE, gated attention,
    /// short causal convolutions on K, V and both sub-layer outputs, a SITU-activated 128-expert sigmoid-routed MoE, and (for
    /// <c>inkling2_loop</c>) a layer range that runs three times with shared weights and rank-64 cross-pass controllers. Extra
    /// parameters live in <see cref="DotLLM.Core.Models.ModelConfig.Inkling2"/>. See <c>docs/INKLING2.md</c>.
    /// </summary>
    Inkling2,

    /// <summary>
    /// Meta Muse Glimmer 1.5 (llama.cpp <c>muse-glimmer</c>): a dense 52-layer transformer with Gemma-style sandwich norms (four RMSNorms per
    /// block), per-head Q/K RMS-norm, a separate elementwise sigmoid output gate (<c>attn_gate</c>, input = the normed block input) applied
    /// before <c>o_proj</c>, a 3 sliding-window (NORM RoPE) : 1 global (NoPE) layer pattern, an unscaled RMS-norm of the token embeddings, and a
    /// head that multiplies the logits by <c>logit_scale</c> and then soft-caps them. Extra parameters live in
    /// <see cref="DotLLM.Core.Models.ModelConfig.MuseGlimmer"/>. CPU only (issue #2405); Vulkan and CUDA refuse with
    /// <see cref="DotLLM.Core.Models.MuseGlimmerConfig.UnsupportedMessage"/>.
    /// </summary>
    MuseGlimmer,

    /// <summary>
    /// Mistral 5 Nano (llama.cpp <c>nemochonk</c>, NemoChonk-Nano-95B-A7B): a 40-block hybrid of gated-delta-product SSM mixers (three
    /// Householder updates per token) and NoPE multi-query attention layers with a DSA lightning-indexer top-k mask, a latent sigmoid-router
    /// MoE with a shared expert (or a dense relu^2 FFN, or none) per block, and three hyper-connection residual streams read and written by
    /// per-sublayer weights. Extra parameters live in <see cref="DotLLM.Core.Models.ModelConfig.NemoChonk"/>. CPU (issue #2466) and Vulkan
    /// (issue #2493) hosts, epic #2464; CUDA refuses with <see cref="DotLLM.Core.Models.NemoChonkConfig.UnsupportedMessage"/>.
    /// </summary>
    NemoChonk,

    /// <summary>
    /// JetBrains Mellum 2.1 (llama.cpp <c>mellum</c>, HF <c>MellumForCausalLM</c>, 12B-A2.5B): a Qwen3-MoE-shaped trunk (GQA with per-head QK
    /// RMS-norm, 64 routed experts, top-8 softmax router with renormalisation, no shared expert, every layer sparse) with a 3 sliding-window :
    /// 1 full-attention layer pattern (window 1024) and a split RoPE: the full-attention layers use YaRN (factor 16, original context 8192,
    /// cos/sin scaled by <c>1 + 0.1 ln(factor)</c>), the windowed layers use plain RoPE at <c>rope.freq_base_swa</c>. Rides the shared
    /// <see cref="QwenMoe"/> transformer host: <see cref="DotLLM.Core.Models.ModelConfig.PerLayerSlidingWindow"/> carries the layer split and
    /// <see cref="DotLLM.Core.Models.ModelConfig.GlobalRoPEConfig"/> the full-layer YaRN table (epic #2503, issue #2504).
    /// </summary>
    Mellum
}
