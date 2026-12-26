using System.Text.Json;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;

namespace DotLLM.Models.SafeTensors;

/// <summary>
/// Parses a HuggingFace <c>config.json</c> for a dense-transformer checkpoint
/// (Llama, Mistral, Phi, Qwen) into a populated <see cref="ModelConfig"/>.
/// </summary>
/// <remarks>
/// <para>
/// Mirrors <see cref="DotLLM.Models.Gguf.GgufModelConfigExtractor"/> but reads
/// JSON rather than GGUF metadata KV pairs. The source of truth for the field
/// names is the <c>transformers</c> per-architecture <c>configuration_*.py</c>
/// file — e.g. <c>LlamaConfig</c> (<c>hidden_size</c>, <c>num_hidden_layers</c>,
/// <c>num_attention_heads</c>, <c>num_key_value_heads</c>, <c>intermediate_size</c>,
/// <c>vocab_size</c>, <c>max_position_embeddings</c>, <c>rope_theta</c>,
/// <c>rms_norm_eps</c>, <c>tie_word_embeddings</c>, <c>architectures[0]</c>).
/// </para>
/// <para>
/// Defensive about common HF quirks: <c>num_key_value_heads</c> may be absent
/// (implies MHA: equal to <c>num_attention_heads</c>), <c>head_dim</c> may be
/// stored explicitly (Qwen3/some Llamas) or implied by <c>hidden_size /
/// num_attention_heads</c>, and the top-level <c>architectures</c> array
/// carries the class name (e.g. <c>LlamaForCausalLM</c>) which disambiguates
/// Llama vs Mistral vs Phi3 vs Qwen2 when <c>model_type</c> alone is ambiguous.
/// </para>
/// </remarks>
public static partial class HfConfigExtractor
{
    /// <summary>
    /// Parses a HF <c>config.json</c> payload (raw string) into a
    /// <see cref="ModelConfig"/>.
    /// </summary>
    public static ModelConfig Extract(string json)
    {
        ArgumentNullException.ThrowIfNull(json);
        using var doc = JsonDocument.Parse(json);
        return Extract(doc.RootElement);
    }

    /// <summary>
    /// Parses a HF <c>config.json</c> already deserialised into a
    /// <see cref="JsonElement"/> into a <see cref="ModelConfig"/>.
    /// </summary>
    /// <exception cref="InvalidDataException">
    /// Required fields missing / illegal values / unsupported architecture.
    /// </exception>
    public static ModelConfig Extract(JsonElement root)
    {
        if (root.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException("HF config.json root must be a JSON object.");

        Architecture architecture = ResolveArchitecture(root);

        // Olala (#1970): the HF checkpoint is custom_code with its own tensor names; only the converted GGUF is loadable (CPU).
        if (architecture == Architecture.Olala)
            throw new NotSupportedException(
                "The olala architecture (OVHcloud Olala, HF OlalaForCausalLM) is not loadable from safetensors in dotLLM yet: use the GGUF "
                + "(OVHaiLLM/Olala-v1.0-mini-7A1B-GGUF) on the CPU backend. Tracked in https://github.com/jamesburton/dotLLM/issues/1969.");

        // Inkling 2 (#2026): the HF checkpoint nests the text config and ships ModelOpt-quantised expert tensors; only the converted GGUF is loadable (CPU).
        if (architecture == Architecture.Inkling2)
            throw new NotSupportedException(
                "The inkling2 architecture (Thinking Machines Inkling 2, HF Inkling2LoopForConditionalGeneration) is not loadable from safetensors in dotLLM: use the GGUF "
                + "(ggml-org/Inkling-2-Mini-GGUF) on the CPU backend. Tracked in https://github.com/jamesburton/dotLLM/issues/2025.");

        // Ripple (#1643): dedicated builder (hybrid layer_types, gated attention, value residual, FFN clamp, embed_scale null = folded).
        if (architecture == Architecture.Ricursive)
            return ExtractRicursive(root);

        // Gemma 3 multimodal checkpoints wrap the text-tower config under a
        // `text_config` sub-object (the top level carries vision_config / model_type
        // = gemma3). Hoist the text sub-object so every field lookup below sees the
        // text-tower shape. Text-only checkpoints (model_type = gemma3_text) have no
        // wrapper.
        // Gemma 4 (Gemma4ForConditionalGeneration) is likewise multimodal: model_type
        // = gemma4 at the top level with the text tower under `text_config` (model_type
        // = gemma4_text). Hoist for both Gemma 3 and Gemma 4.
        if (architecture is Architecture.Gemma3 or Architecture.Gemma4
            && root.TryGetProperty("text_config", out var textCfg)
            && textCfg.ValueKind == JsonValueKind.Object)
        {
            root = textCfg;
        }

        int hiddenSize = GetInt32(root, "hidden_size");
        int numLayers = GetInt32(root, "num_hidden_layers");
        int numAttentionHeads = GetInt32(root, "num_attention_heads");
        int numKvHeads = GetInt32OrDefault(root, "num_key_value_heads", numAttentionHeads);
        int intermediateSize = GetInt32(root, "intermediate_size");
        int vocabSize = GetInt32(root, "vocab_size");
        int maxSeqLen = GetInt32OrDefault(root, "max_position_embeddings", 2048);

        bool isMla = architecture is Architecture.DeepSeekV2 or Architecture.DeepSeekV3;

        // MLA surfaces head_dim via a non-standard split: the Q/K "head_dim"
        // is qk_nope_head_dim + qk_rope_head_dim, while V has its own
        // v_head_dim. The ModelConfig.HeadDim field is reused to carry
        // qk_head_dim so downstream KV-cache / shape logic sees a single
        // number per head; attention callers gate on MlaConfig != null for
        // the MLA-specific per-head splits.
        int headDim;
        MlaConfig? mla;
        if (isMla)
        {
            mla = ExtractMlaConfig(root);
            headDim = mla!.QkHeadDim;
        }
        else
        {
            mla = null;
            headDim = GetInt32OrDefault(root, "head_dim", hiddenSize / numAttentionHeads);
        }

        float normEps = GetFloatOrDefault(root, "rms_norm_eps",
            GetFloatOrDefault(root, "layer_norm_eps", 1e-5f));
        float ropeTheta = ResolveRopeTheta(root, 10000.0f);
        bool tieEmbeddings = GetBoolOrDefault(root, "tie_word_embeddings", DefaultTieForArch(architecture));

        int? slidingWindow = GetInt32NullableIfPositive(root, "sliding_window");

        // ── Gemma-family extras ─────────────────────────────────────────────
        // Per-layer attention-type pattern (Gemma 2/3 interleaves local/global).
        IReadOnlyList<int?>? perLayerSlidingWindow = null;
        float? attnLogitSoftcap = null;
        float? finalLogitSoftcap = null;
        float? queryPreAttnScalar = null;
        ActivationFunction activation = ActivationFunction.SiLU;
        // BitNet b1.58 uses the squared-ReLU FFN (relu2), mirroring the GGUF path.
        if (architecture == Architecture.BitNet)
            activation = ActivationFunction.ReluSquared;
        if (architecture == Architecture.Mellum)
        {
            // layer_types: "sliding_attention" (window) / "full_attention"; absent -> llama.cpp's 3 SWA : 1 full pattern.
            var mellumLayers = new int?[numLayers];
            bool haveTypes = slidingWindow is not null && root.TryGetProperty("layer_types", out var mlt)
                && mlt.ValueKind == JsonValueKind.Array && mlt.GetArrayLength() == numLayers;
            if (slidingWindow is not null)
            {
                int i = 0;
                if (haveTypes)
                    foreach (var el in root.GetProperty("layer_types").EnumerateArray())
                        mellumLayers[i++] = string.Equals(el.GetString(), "full_attention", StringComparison.Ordinal) ? null : slidingWindow;
                else
                    for (; i < numLayers; i++) mellumLayers[i] = (i % 4) < 3 ? slidingWindow : null;
                perLayerSlidingWindow = mellumLayers;
            }
        }
        if (architecture is Architecture.Gemma3 or Architecture.Gemma4)
        {
            // Default sliding_window for Gemma3 if not specified (HF default is 4096).
            // Gemma 4 E2B ships an explicit 512, so this default is not hit there.
            if (slidingWindow is null)
                slidingWindow = 4096;

            // sliding_window_pattern (HF default = 6 on Gemma 2/3): every Nth layer
            // (1-indexed) is full-attention, all others are sliding-window. tiny-random
            // ships small values like 2 — handle defensively.
            int swPattern = GetInt32OrDefault(root, "sliding_window_pattern", 6);
            if (swPattern <= 0) swPattern = 1;

            // Prefer the explicit `layer_types` array when present (HF emits one entry
            // per layer: "sliding_attention" or "full_attention"); fall back to the
            // sliding_window_pattern formula.
            var layerTypes = new int?[numLayers];
            if (root.TryGetProperty("layer_types", out var lt) && lt.ValueKind == JsonValueKind.Array
                && lt.GetArrayLength() == numLayers)
            {
                int i = 0;
                foreach (var el in lt.EnumerateArray())
                {
                    string? s = el.ValueKind == JsonValueKind.String ? el.GetString() : null;
                    bool isFull = string.Equals(s, "full_attention", StringComparison.Ordinal);
                    layerTypes[i] = isFull ? null : slidingWindow;
                    i++;
                }
            }
            else
            {
                for (int i = 0; i < numLayers; i++)
                {
                    bool isFull = ((i + 1) % swPattern) == 0; // HF Gemma3 formula
                    layerTypes[i] = isFull ? null : slidingWindow;
                }
            }
            perLayerSlidingWindow = layerTypes;

            attnLogitSoftcap = GetFloatNullableIfPositive(root, "attn_logit_softcapping");
            finalLogitSoftcap = GetFloatNullableIfPositive(root, "final_logit_softcapping");

            int qpas = GetInt32OrDefault(root, "query_pre_attn_scalar", 0);
            if (qpas > 0) queryPreAttnScalar = qpas;

            // Gemma 3 ships "gelu_pytorch_tanh" (gelu_pytorch_tanh ≡ approximate GELU with
            // tanh). Match HF naming variants defensively.
            string? hiddenAct = GetStringOrDefault(root, "hidden_activation", null)
                              ?? GetStringOrDefault(root, "hidden_act", null);
            activation = (hiddenAct?.ToLowerInvariant()) switch
            {
                "gelu_pytorch_tanh" or "gelu_new" or "gelu_tanh" or "gelu_fast" => ActivationFunction.GELUTanh,
                "gelu" => ActivationFunction.GELU,
                "silu" or "swish" or null => ActivationFunction.GELUTanh, // Gemma default
                _ => ActivationFunction.GELUTanh,
            };
        }

        // RoPE element-pairing convention for HF safetensors.
        //
        // CRITICAL: This extractor differs from GgufModelConfigExtractor because HF
        // safetensors ship raw HuggingFace weights with NO permutation. In contrast,
        // the llama.cpp GGUF converter physically permutes Llama/Mistral Q/K weights
        // so that their original rotate_half (halves) convention can be expressed
        // via adjacent-pair rotation ("Norm"). For raw HF weights the model still
        // mathematically uses HF's rotate_half — which is the halves-style that
        // dotLLM implements as RoPEType.NeoX (pairs (i, i+halfDim)).
        //
        // Reference: transformers/models/llama/modeling_llama.py — rotate_half
        //   def rotate_half(x):
        //       x1 = x[..., : x.shape[-1] // 2]
        //       x2 = x[..., x.shape[-1] // 2 :]
        //       return torch.cat((-x2, x1), dim=-1)
        //   def apply_rotary_pos_emb(q, k, cos, sin, ...):
        //       q_embed = (q * cos) + (rotate_half(q) * sin)
        //
        // Mistral, Mixtral, Qwen, Qwen-MoE, Phi, Granite (Llama-descended), Granite-MoE,
        // and DeepSeek-V2/V3 all inherit this convention from modeling_llama.py via
        // copy-paste, so every HF checkpoint we support is rotate_half = NeoX.
        RoPEType ropeType = RoPEType.NeoX;

        // MoE — Mixtral, Qwen*-MoE, Phi-3.5-MoE, DeepSeek-V2/V3 all expose
        // num_local_experts/num_experts + num_experts_per_tok. DeepSeek adds
        // first_k_dense_replace (dense MLP for first K layers) and
        // moe_intermediate_size × n_shared_experts shared branch (single-
        // shared-expert PoC only — multi-shared is a follow-up).
        MoeConfig? moe = ExtractMoeConfig(root, intermediateSize, numLayers, architecture);

        // Per-Layer Embeddings (PLE) — Gemma-4 dense text tower (E2B/E4B). Present
        // when the text config carries `hidden_size_per_layer_input`. The auxiliary
        // per-layer embedding table (`embed_tokens_per_layer`) and its projection are
        // loaded/injected by the forward pass. Absent on the Gemma-4 MoE backbone,
        // Gemma 3, and every other architecture (stays null → no PLE).
        PerLayerEmbeddingConfig? perLayerEmbedding = null;
        if (architecture == Architecture.Gemma4
            && root.TryGetProperty("hidden_size_per_layer_input", out var hsPle)
            && hsPle.ValueKind == JsonValueKind.Number
            && hsPle.GetInt32() > 0)
        {
            perLayerEmbedding = new PerLayerEmbeddingConfig
            {
                PerLayerDim = hsPle.GetInt32(),
                VocabSize = GetInt32OrDefault(root, "vocab_size_per_layer_input", vocabSize),
            };
        }

        // Dense-path YaRN scaling. MLA handles its own rope_scaling extraction
        // above (carried inside MlaConfig); for non-MLA architectures we surface
        // YaRN into RoPEConfig so TransformerModel can rebuild the cos/sin
        // tables via PrecomputeFrequencyTableYarn. The base SmolLM3-3B ships
        // rope_scaling=null — for the long-context 128k SKUs the same checkpoint
        // family ships {"rope_type":"yarn","factor":...,"original_max_position_embeddings":...}.
        (RoPEScalingType ropeScalingType, float ropeScalingFactor,
         int ropeScalingOrigMax, float ropeScalingBetaFast, float ropeScalingBetaSlow,
         float ropeScalingAttnFactor) = ExtractDenseRopeScaling(root);

        // SmolLM3 NoPE mask: per-layer 0/1 array where the layer skips RoPE
        // when the value is 0 (HF naming is counterintuitive — see
        // modeling_smollm3.py: self.use_rope = config.no_rope_layers[layer_idx]
        // then `if self.use_rope: apply_rotary_pos_emb(...)`). Convert to a
        // list of layer INDICES where RoPE is skipped so the forward pass can
        // gate via ModelConfig.IsNoRopeLayer.
        IReadOnlyList<int>? noRopeLayers = ExtractNoRopeLayers(root);

        // GLM-4.5 MoE: partial rotary. llama.cpp's converter writes rope.dimension_count = int(head_dim * partial_rotary_factor) (default 0.5).
        // transformers >= 5 moves partial_rotary_factor / rope_theta under `rope_parameters`; accept both spellings.
        int ropeDims = headDim;
        float? partialRotaryFactor = null;
        if (architecture == Architecture.Glm4Moe)
        {
            float prf = GetFloatOrDefault(root, "partial_rotary_factor", float.NaN);
            if (float.IsNaN(prf) && root.TryGetProperty("rope_parameters", out var rp) && rp.ValueKind == JsonValueKind.Object)
            {
                prf = GetFloatOrDefault(rp, "partial_rotary_factor", float.NaN);
                if (!root.TryGetProperty("rope_theta", out _))
                    ropeTheta = GetFloatOrDefault(rp, "rope_theta", ropeTheta);
            }
            if (float.IsNaN(prf)) prf = 0.5f;
            if (prf <= 0f || prf > 1f)
                throw new InvalidDataException($"HF config.json partial_rotary_factor={prf} must be in (0, 1].");
            ropeDims = (int)(headDim * prf);
            if (ropeDims < headDim) partialRotaryFactor = (float)ropeDims / headDim;
        }

        var ropeConfig = new RoPEConfig(
            Theta: ropeTheta,
            DimensionCount: ropeDims,
            Type: ropeType,
            ScalingType: ropeScalingType,
            ScalingFactor: ropeScalingFactor,
            OrigMaxSeqLen: ropeScalingOrigMax,
            AttnFactor: ropeScalingAttnFactor,
            BetaFast: ropeScalingBetaFast,
            BetaSlow: ropeScalingBetaSlow);

        // Gemma 3 dual RoPE (HF Gemma3TextModel: rotary_emb for full-attention layers at rope_theta
        // (+ linear rope_scaling), rotary_emb_local for sliding layers at rope_local_base_freq, default
        // 10000, unscaled). RoPEConfig carries the LOCAL table; GlobalRoPEConfig the global one, selected
        // per layer by IsFullAttentionLayer. Before this the model ran every layer on the global theta.
        RoPEConfig? globalRopeConfig = null;
        if (architecture == Architecture.Mellum)
        {
            // rope_parameters.{full_attention,sliding_attention}: YaRN on the full layers, plain RoPE on the windowed ones. HF's
            // attention_factor (1 + 0.1 ln factor) is the default mscale that the CPU table already folds in, so AttnFactor stays 1
            // (same convention as the GGUF path / llama.cpp).
            JsonElement rpFull = default, rpSwa = default;
            bool haveRp = root.TryGetProperty("rope_parameters", out var rpAll) && rpAll.ValueKind == JsonValueKind.Object
                && rpAll.TryGetProperty("full_attention", out rpFull) && rpAll.TryGetProperty("sliding_attention", out rpSwa);
            if (!haveRp)
                throw new InvalidDataException(
                    "mellum config.json needs rope_parameters.full_attention and rope_parameters.sliding_attention (YaRN on the full layers, plain RoPE on the windowed ones); "
                    + "a single RoPE table would run one of the two layer kinds wrongly.");
            {
                string? fullType = GetStringOrDefault(rpFull, "rope_type", null);
                bool yarn = string.Equals(fullType, "yarn", StringComparison.OrdinalIgnoreCase);
                globalRopeConfig = new RoPEConfig(
                    Theta: GetFloatOrDefault(rpFull, "rope_theta", ropeTheta), DimensionCount: headDim, Type: ropeType,
                    ScalingType: yarn ? RoPEScalingType.YaRN : RoPEScalingType.None,
                    ScalingFactor: yarn ? GetFloatOrDefault(rpFull, "factor", 1.0f) : 1.0f,
                    OrigMaxSeqLen: yarn ? GetInt32OrDefault(rpFull, "original_max_position_embeddings", 0) : 0,
                    BetaFast: GetFloatOrDefault(rpFull, "beta_fast", 32.0f), BetaSlow: GetFloatOrDefault(rpFull, "beta_slow", 1.0f));
                ropeConfig = new RoPEConfig(Theta: GetFloatOrDefault(rpSwa, "rope_theta", ropeTheta), DimensionCount: headDim, Type: ropeType);
            }
        }
        else if (architecture == Architecture.Gemma3)
        {
            globalRopeConfig = ropeConfig;
            float localTheta = GetFloatOrDefault(root, "rope_local_base_freq", 10000.0f);
            ropeConfig = new RoPEConfig(Theta: localTheta, DimensionCount: headDim, Type: ropeType);
        }

        return new ModelConfig
        {
            Architecture = architecture,
            VocabSize = vocabSize,
            HiddenSize = hiddenSize,
            IntermediateSize = intermediateSize,
            NumLayers = numLayers,
            // GGUF counts the NextN block inside block_count and ModelConfig.NumLayers is trunk-only; HF's num_hidden_layers is already trunk-only.
            NextnPredictLayers = architecture == Architecture.Glm4Moe ? GetInt32OrDefault(root, "num_nextn_predict_layers", 0) : 0,
            UseQkNorm = architecture == Architecture.Glm4Moe ? GetBoolOrDefault(root, "use_qk_norm", false) : null,
            PartialRotaryFactor = partialRotaryFactor,
            NumAttentionHeads = numAttentionHeads,
            NumKvHeads = numKvHeads,
            HeadDim = headDim,
            MaxSequenceLength = maxSeqLen,
            AttentionType = isMla ? AttentionType.MLA : AttentionType.GQA,
            PositionEncodingType = PositionEncodingType.RoPE,
            RoPEConfig = ropeConfig,
            GlobalRoPEConfig = globalRopeConfig,
            ActivationFunction = activation,
            NormType = NormType.RMSNorm,
            NormEpsilon = normEps,
            TiedEmbeddings = tieEmbeddings,
            SlidingWindowSize = slidingWindow,
            PerLayerSlidingWindow = perLayerSlidingWindow,
            AttnLogitSoftcap = attnLogitSoftcap,
            FinalLogitSoftcap = finalLogitSoftcap,
            QueryPreAttnScalar = queryPreAttnScalar,
            // Gemma scales input embeddings by sqrt(hidden_size) (HF
            // Gemma3TextScaledWordEmbedding). Null for every other architecture
            // so the forward-path multiply is a no-op there.
            EmbeddingScale = architecture is Architecture.Gemma3 or Architecture.Gemma4
                ? MathF.Sqrt(hiddenSize)
                : architecture is Architecture.Granite or Architecture.GraniteMoe && GetFloatOrDefault(root, "embedding_multiplier", 1.0f) is var gEmb && gEmb != 1.0f
                    ? gEmb : null,
            // Granite scalars (#313). HF GraniteConfig defaults every multiplier to 1.0 (including
            // attention_multiplier, i.e. a literal score scale of 1, NOT 1/sqrt(head_dim)); real checkpoints
            // always set them. residual/logits of 1.0 collapse to "none".
            AttentionScale = architecture is Architecture.Granite or Architecture.GraniteMoe
                ? GetFloatOrDefault(root, "attention_multiplier", 1.0f) : null,
            ResidualScale = architecture is Architecture.Granite or Architecture.GraniteMoe
                && GetFloatOrDefault(root, "residual_multiplier", 1.0f) is var gRes && gRes != 1.0f ? gRes : null,
            LogitScale = architecture is Architecture.Granite or Architecture.GraniteMoe
                && GetFloatOrDefault(root, "logits_scaling", 1.0f) is var gLog && gLog != 1.0f ? gLog : null,
            MlaConfig = mla,
            Moe = moe,
            PerLayerEmbedding = perLayerEmbedding,
            ChatTemplate = null,
            NoRopeLayers = noRopeLayers,
            // OLMoE: one RMSNorm over the whole Q/K projection (see ModelConfig.QkNormWholeProjection).
            QkNormWholeProjection = architecture == Architecture.QwenMoe
                && (string.Equals(GetStringOrDefault(root, "model_type", null), "olmoe", StringComparison.OrdinalIgnoreCase)
                    || (root.TryGetProperty("architectures", out var olmoeArchs) && olmoeArchs.ValueKind == JsonValueKind.Array
                        && olmoeArchs.GetArrayLength() > 0
                        && (olmoeArchs[0].GetString() ?? "").Contains("olmoe", StringComparison.OrdinalIgnoreCase))),
        };
    }

    /// <summary>
    /// Pulls the optional <c>rope_scaling</c> block for non-MLA architectures
    /// (SmolLM3, Llama 3.1+, ...). Returns defaults
    /// (<see cref="RoPEScalingType.None"/>, factor=1) when the block is
    /// absent or declares <c>rope_type=default</c>. Recognises HF's modern
    /// keys (<c>rope_type</c>, <c>type</c>) alongside the legacy
    /// <c>linear</c> / <c>dynamic</c> family.
    /// </summary>
    private static (RoPEScalingType Type, float Factor, int OrigMax, float BetaFast, float BetaSlow, float AttnFactor)
        ExtractDenseRopeScaling(JsonElement root)
    {
        if (!TryGetRopeScalingNode(root, out var rs))
            return (RoPEScalingType.None, 1.0f, 0, 32.0f, 1.0f, 1.0f);

        // HF rope_scaling sometimes uses `rope_type`, sometimes `type`.
        string? typeName = null;
        if (rs.TryGetProperty("rope_type", out var rt) && rt.ValueKind == JsonValueKind.String)
            typeName = rt.GetString();
        else if (rs.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String)
            typeName = t.GetString();

        RoPEScalingType scalingType = typeName?.ToLowerInvariant() switch
        {
            "linear" => RoPEScalingType.Linear,
            "yarn" => RoPEScalingType.YaRN,
            "ntk" => RoPEScalingType.NTK,
            "dynamic" or "dynamic_ntk" => RoPEScalingType.DynamicNTK,
            "su" or "longrope" => RoPEScalingType.Su,
            _ => RoPEScalingType.None,
        };

        float factor = 1.0f;
        if (rs.TryGetProperty("factor", out var f) && f.ValueKind == JsonValueKind.Number
            && f.TryGetSingle(out float fv))
            factor = fv;

        int origMax = 0;
        if (rs.TryGetProperty("original_max_position_embeddings", out var om)
            && om.ValueKind == JsonValueKind.Number
            && om.TryGetInt32(out int omv))
            origMax = omv;

        float betaFast = 32.0f;
        if (rs.TryGetProperty("beta_fast", out var bf) && bf.ValueKind == JsonValueKind.Number
            && bf.TryGetSingle(out float bfv))
            betaFast = bfv;

        float betaSlow = 1.0f;
        if (rs.TryGetProperty("beta_slow", out var bs) && bs.ValueKind == JsonValueKind.Number
            && bs.TryGetSingle(out float bsv))
            betaSlow = bsv;

        // attention_factor (HF) — softmax scale multiplier folded into cos/sin.
        // Defaults to 1.0 (SmolLM3 doesn't ship it).
        float attnFactor = 1.0f;
        if (rs.TryGetProperty("attention_factor", out var af) && af.ValueKind == JsonValueKind.Number
            && af.TryGetSingle(out float afv))
            attnFactor = afv;

        return (scalingType, factor, origMax, betaFast, betaSlow, attnFactor);
    }

    /// <summary>
    /// Locates the RoPE scaling object: the legacy top-level <c>rope_scaling</c>, else the transformers-5.x
    /// <c>rope_parameters</c> block (which carries <c>rope_type</c>, <c>factor</c>, ... directly; <c>rope_type=default</c> maps to no scaling).
    /// </summary>
    internal static bool TryGetRopeScalingNode(JsonElement root, out JsonElement node)
    {
        if (root.TryGetProperty("rope_scaling", out node) && node.ValueKind == JsonValueKind.Object)
            return true;
        if (root.TryGetProperty("rope_parameters", out node) && node.ValueKind == JsonValueKind.Object)
            return true;
        node = default;
        return false;
    }

    /// <summary>
    /// Resolves the RoPE base frequency: legacy top-level <c>rope_theta</c> wins, else the transformers-5.x
    /// <c>rope_parameters.rope_theta</c>, else <paramref name="fallback"/>. Before this the nested form silently fell back to 1e4
    /// (TwIL-8B / Granite 4.2 ships 1e7 there), which loads without error and produces wrong text.
    /// </summary>
    internal static float ResolveRopeTheta(JsonElement root, float fallback)
    {
        if (root.TryGetProperty("rope_theta", out var top) && top.ValueKind == JsonValueKind.Number && top.TryGetSingle(out float tv))
            return tv;
        if (root.TryGetProperty("rope_parameters", out var rp) && rp.ValueKind == JsonValueKind.Object)
            return GetFloatOrDefault(rp, "rope_theta", fallback);
        return fallback;
    }

    /// <summary>
    /// Parses SmolLM3's <c>no_rope_layers</c> per-layer mask. HF encodes
    /// <c>1 = apply RoPE</c>, <c>0 = skip RoPE</c> — we invert and return
    /// the indices that SKIP RoPE so downstream code reads naturally
    /// (<c>IsNoRopeLayer(i)</c> matches the field name). Returns null when
    /// the key is absent or every layer applies RoPE.
    /// </summary>
    private static IReadOnlyList<int>? ExtractNoRopeLayers(JsonElement root)
    {
        if (!root.TryGetProperty("no_rope_layers", out var prop) || prop.ValueKind != JsonValueKind.Array)
            return null;
        int len = prop.GetArrayLength();
        if (len == 0) return null;

        List<int>? skipped = null;
        int i = 0;
        foreach (var el in prop.EnumerateArray())
        {
            // 1 = apply RoPE; 0 = skip RoPE (NoPE).
            if (el.ValueKind == JsonValueKind.Number && el.TryGetInt32(out int v) && v == 0)
            {
                skipped ??= new List<int>();
                skipped.Add(i);
            }
            i++;
        }
        return skipped;
    }

    /// <summary>
    /// Extracts <see cref="MlaConfig"/> from a DeepSeek-V2/V3 HF config.json.
    /// Required fields: <c>kv_lora_rank</c>, <c>qk_nope_head_dim</c>,
    /// <c>qk_rope_head_dim</c>, <c>v_head_dim</c>. <c>q_lora_rank</c> is
    /// optional (0 / null means a monolithic <c>q_proj</c> is used instead).
    /// YaRN rope scaling fields are captured but not yet consumed by the
    /// attention kernel — see <see cref="MlaConfig.RopeScalingFactor"/>.
    /// </summary>
    private static MlaConfig ExtractMlaConfig(JsonElement root)
    {
        int kvLoraRank = GetInt32(root, "kv_lora_rank");
        int qkNope = GetInt32(root, "qk_nope_head_dim");
        int qkRope = GetInt32(root, "qk_rope_head_dim");
        int vHead = GetInt32(root, "v_head_dim");

        // q_lora_rank may be absent (V3 variants skip Q factorisation) or null.
        int qLora = 0;
        if (root.TryGetProperty("q_lora_rank", out var qLoraProp)
            && qLoraProp.ValueKind == JsonValueKind.Number
            && qLoraProp.TryGetInt32(out int qLoraVal)
            && qLoraVal > 0)
        {
            qLora = qLoraVal;
        }

        float ropeTheta = ResolveRopeTheta(root, 10000.0f);

        // Optional rope_scaling (YaRN) — surface but do not yet apply.
        float? scalingFactor = null;
        float? scalingMscale = null;
        float? scalingMscaleAllDim = null;
        int? scalingOriginalMax = null;
        float betaFast = 32.0f;
        float betaSlow = 1.0f;
        if (TryGetRopeScalingNode(root, out var rs))
        {
            if (rs.TryGetProperty("factor", out var f)
                && f.ValueKind == JsonValueKind.Number
                && f.TryGetSingle(out float fv))
                scalingFactor = fv;
            if (rs.TryGetProperty("mscale", out var m)
                && m.ValueKind == JsonValueKind.Number
                && m.TryGetSingle(out float mv))
                scalingMscale = mv;
            if (rs.TryGetProperty("mscale_all_dim", out var mad)
                && mad.ValueKind == JsonValueKind.Number
                && mad.TryGetSingle(out float madv))
                scalingMscaleAllDim = madv;
            if (rs.TryGetProperty("original_max_position_embeddings", out var om)
                && om.ValueKind == JsonValueKind.Number
                && om.TryGetInt32(out int omv))
                scalingOriginalMax = omv;
            if (rs.TryGetProperty("beta_fast", out var bf)
                && bf.ValueKind == JsonValueKind.Number
                && bf.TryGetSingle(out float bfv))
                betaFast = bfv;
            if (rs.TryGetProperty("beta_slow", out var bs)
                && bs.ValueKind == JsonValueKind.Number
                && bs.TryGetSingle(out float bsv))
                betaSlow = bsv;
        }

        return new MlaConfig
        {
            KvLoraRank = kvLoraRank,
            QLoraRank = qLora,
            QkNopeHeadDim = qkNope,
            QkRopeHeadDim = qkRope,
            VHeadDim = vHead,
            RopeTheta = ropeTheta,
            RopeScalingFactor = scalingFactor,
            RopeScalingMscale = scalingMscale,
            RopeScalingMscaleAllDim = scalingMscaleAllDim,
            RopeScalingOriginalMaxPositionEmbeddings = scalingOriginalMax,
            RopeScalingBetaFast = betaFast,
            RopeScalingBetaSlow = betaSlow,
            // DeepSeek-V2 / V3 are designed around the latent KV cache.
            // Phase C (hybrid: latent persistence + Phase A-equivalent
            // prefill expand + absorbed decode) is the production-shipping
            // path; Phase A's eager full-expansion cache scales as
            // O(numLayers * maxSeqLen * numHeads * (qkNope + v) * 4 bytes)
            // which for DeepSeek-V2-Lite at max_position_embeddings=163840
            // is ~68 GB and OOMs on most hosts. Phase C scales as
            // O(numLayers * maxSeqLen * (kvLoraRank + qkRope) * 4 bytes)
            // ≈ 9 GB for the same model — within budget.
            UseHybridMlaCache = true,
        };
    }

    /// <summary>
    /// Detects MoE from a HF <c>config.json</c> and returns a
    /// <see cref="MoeConfig"/> when present, else null. Recognises:
    /// <list type="bullet">
    ///   <item><c>num_local_experts</c> (Mixtral) or <c>num_experts</c> (Qwen-MoE, DBRX) &gt; 0</item>
    ///   <item><c>num_experts_per_tok</c> (top-k)</item>
    ///   <item><c>moe_intermediate_size</c> override (Phi-3.5-MoE, Qwen-MoE per-expert width);
    ///     falls back to <paramref name="defaultIntermediateSize"/></item>
    ///   <item><c>norm_topk_prob</c> (Qwen-MoE top-k renormalisation flag; defaults to true — Mixtral behaviour)</item>
    ///   <item><c>shared_expert_intermediate_size</c> (Qwen1.5-MoE shared-expert width); absent → no shared expert</item>
    ///   <item><c>decoder_sparse_step</c> and <c>mlp_only_layers</c> (Qwen3-MoE layer-level sparsity)</item>
    /// </list>
    /// Returns null if neither expert-count key is present — the model is
    /// treated as dense.
    /// </summary>
    private static MoeConfig? ExtractMoeConfig(
        JsonElement root, int defaultIntermediateSize, int numLayers, Architecture architecture)
    {
        bool isDeepSeek = architecture is Architecture.DeepSeekV2 or Architecture.DeepSeekV3;
        bool isGlm4Moe = architecture == Architecture.Glm4Moe;

        int numExperts = GetInt32OrDefault(root, "num_local_experts", 0);
        if (numExperts <= 0)
            numExperts = GetInt32OrDefault(root, "n_routed_experts", 0); // DeepSeek convention
        if (numExperts <= 0)
            numExperts = GetInt32OrDefault(root, "num_experts", 0);
        if (numExperts <= 0)
            return null;

        int numExpertsPerTok = GetInt32OrDefault(root, "num_experts_per_tok", 0);
        if (numExpertsPerTok <= 0)
            throw new InvalidDataException(
                $"HF config.json declares {numExperts} MoE experts but is missing or has invalid 'num_experts_per_tok'.");
        if (numExpertsPerTok > numExperts)
            throw new InvalidDataException(
                $"HF config.json has num_experts_per_tok={numExpertsPerTok} > num_experts={numExperts}.");

        // Phi-3.5-MoE + Qwen-MoE + DeepSeek-V2/V3 expose moe_intermediate_size.
        // Mixtral reuses intermediate_size for the expert width.
        int moeIntermediateSize = GetInt32OrDefault(root, "moe_intermediate_size", defaultIntermediateSize);

        // Qwen-MoE / DeepSeek: norm_topk_prob governs whether top-k probs are
        // renormalised to sum to 1. Mixtral always does this so its config
        // never ships the key — default to true to preserve Mixtral behaviour.
        bool normTopKProb = GetBoolOrDefault(root, "norm_topk_prob", true);

        // Shared-expert intermediate width and count.
        // Qwen1.5-MoE-A2.7B: ships `shared_expert_intermediate_size` directly
        // with a single shared expert (singular `mlp.shared_expert.*`).
        // DeepSeek-V2/V3: at the HF-module level <c>self.shared_experts</c> is a
        // SINGLE <c>DeepseekV2MLP</c> with
        // <c>intermediate_size = moe_intermediate_size * n_shared_experts</c>
        // (modeling_deepseek.py: <c>self.shared_experts = DeepseekV2MLP(
        // config=config, intermediate_size=intermediate_size)</c>). The on-disk
        // tensor names reflect that — <c>mlp.shared_experts.{gate,up,down}_proj</c>
        // WITHOUT a numeric expert index. Mathematically equivalent to
        // <c>n_shared_experts</c> identical-sized experts summed, but the
        // checkpoint stores the fused form. So we represent DeepSeek's
        // shared-expert branch as a single MLP (<c>NumSharedExperts = 1</c>)
        // with <c>SharedExpertIntermediateSize = moe_intermediate_size *
        // n_shared_experts</c>, which matches the actual tensor layout.
        int? sharedExpertIntermediate;
        int numSharedExperts = 1;
        bool hasSharedGate;
        if (isGlm4Moe)
        {
            // GGUF convention (matches GgufModelConfigExtractor.ExtractGlm4MoeConfig): fused width moe * n_shared, count n_shared, ungated.
            int nShared = GetInt32OrDefault(root, "n_shared_experts", 0);
            sharedExpertIntermediate = nShared > 0 ? moeIntermediateSize * nShared : null;
            numSharedExperts = nShared;
            hasSharedGate = false;
        }
        else if (isDeepSeek)
        {
            int nShared = GetInt32OrDefault(root, "n_shared_experts", 0);
            if (nShared > 0)
            {
                // Fused single-MLP representation: one shared expert sized
                // n_shared_experts * moe_intermediate. Matches the on-disk
                // layout (mlp.shared_experts.{gate,up,down}_proj with no
                // numeric index) AND HF's DeepseekV2MoE.__init__ exactly.
                sharedExpertIntermediate = moeIntermediateSize * nShared;
                numSharedExperts = 1;
            }
            else
            {
                sharedExpertIntermediate = null;
            }
            hasSharedGate = false; // DeepSeek does NOT gate the shared expert.
        }
        else
        {
            sharedExpertIntermediate = GetInt32NullableIfPositive(root, "shared_expert_intermediate_size");
            // shared_expert_gate is a tensor (not a config key) — default on
            // when shared_expert_intermediate_size is set (Qwen1.5-MoE always
            // ships the gate when the shared expert is present).
            hasSharedGate = sharedExpertIntermediate is not null;
            // Qwen1.5-MoE ships a single shared expert; keep the default of 1.
        }

        // Qwen3-MoE layer-level sparsity: decoder_sparse_step (default 1 —
        // every layer is MoE) and mlp_only_layers (force-dense overrides).
        int decoderSparseStep = GetInt32OrDefault(root, "decoder_sparse_step", 1);
        if (decoderSparseStep <= 0) decoderSparseStep = 1;
        IReadOnlyList<int>? mlpOnlyLayers = GetInt32ArrayOrDefault(root, "mlp_only_layers");

        // DeepSeek uses first_k_dense_replace: layers [0..K) are dense MLP,
        // [K..num_layers) are MoE. We fold this into the mlp_only_layers list
        // so IsMoeLayer() resolves correctly without a DeepSeek-specific branch.
        if (isDeepSeek || isGlm4Moe)
        {
            int firstKDense = GetInt32OrDefault(root, "first_k_dense_replace", 0);
            if (firstKDense > 0 && numLayers > 0)
            {
                var denseList = new List<int>(capacity: firstKDense);
                int bound = Math.Min(firstKDense, numLayers);
                for (int i = 0; i < bound; i++) denseList.Add(i);
                if (mlpOnlyLayers is not null)
                {
                    foreach (int idx in mlpOnlyLayers)
                        if (!denseList.Contains(idx))
                            denseList.Add(idx);
                }
                mlpOnlyLayers = denseList;
            }
        }

        return new MoeConfig
        {
            NumExperts = numExperts,
            NumExpertsPerTok = numExpertsPerTok,
            MoeIntermediateSize = moeIntermediateSize,
            // glm4moe is sigmoid-routed: normalisation lives in NormalizeExpertWeights (GGUF expert_weights_norm), exactly like the GGUF arm.
            NormTopKProb = !isGlm4Moe && normTopKProb,
            SigmoidGating = isGlm4Moe,
            HasSelectionBias = isGlm4Moe,      // e_score_correction_bias
            NormalizeExpertWeights = isGlm4Moe && normTopKProb,
            ExpertWeightsScale = isGlm4Moe && GetFloatOrDefault(root, "routed_scaling_factor", 1.0f) is var rsf && rsf != 0f ? rsf : 1.0f,
            SharedExpertIntermediateSize = sharedExpertIntermediate,
            NumSharedExperts = numSharedExperts,
            HasSharedExpertGate = hasSharedGate,
            DecoderSparseStep = decoderSparseStep,
            MlpOnlyLayers = mlpOnlyLayers,
        };
    }

    private static IReadOnlyList<int>? GetInt32ArrayOrDefault(JsonElement root, string key)
    {
        if (!root.TryGetProperty(key, out var prop) || prop.ValueKind != JsonValueKind.Array)
            return null;
        int len = prop.GetArrayLength();
        if (len == 0) return null;
        var result = new int[len];
        int i = 0;
        foreach (var el in prop.EnumerateArray())
        {
            if (el.ValueKind != JsonValueKind.Number || !el.TryGetInt32(out int v))
                return null;
            result[i++] = v;
        }
        return result;
    }

    /// <summary>
    /// Peeks at <c>model_type</c> / <c>architectures[0]</c> so the caller
    /// (e.g. <c>ModelLoader.LoadFromSafetensors</c>) can pre-dispatch before
    /// running the full extractor.
    /// </summary>
    public static Architecture ResolveArchitecture(JsonElement root)
    {
        string? archName = null;
        if (root.TryGetProperty("architectures", out var archArr)
            && archArr.ValueKind == JsonValueKind.Array
            && archArr.GetArrayLength() > 0)
        {
            var first = archArr[0];
            if (first.ValueKind == JsonValueKind.String)
                archName = first.GetString();
        }

        string? modelType = GetStringOrDefault(root, "model_type", null);

        return (archName?.ToLowerInvariant(), modelType?.ToLowerInvariant()) switch
        {
            // Zhipu GLM-4.5 MoE — `Glm4MoeForCausalLM` / `model_type=glm4_moe` (#1598). Checked first so no substring arm below can
            // shadow it; the dense `Glm4ForCausalLM` / `glm4` is NOT matched and stays unsupported.
            // ricursiveAI Ripple — `RicursiveForCausalLM` / `model_type=ricursive` (custom_code, #1643).
            (var a, _) when a is not null && a.Contains("ricursive") => Architecture.Ricursive,
            (_, "ricursive") => Architecture.Ricursive,
            // OVHcloud Olala — `OlalaForCausalLM` / `model_type=olala` (custom_code, #1970): recognised so the failure is explicit; GGUF only for now.
            (var a, _) when a is not null && a.Contains("olala") => Architecture.Olala,
            (_, "olala") => Architecture.Olala,
            // Thinking Machines Inkling 2 — `Inkling2LoopForConditionalGeneration` / `model_type=inkling2_loop` (#2026): recognised so the failure is explicit.
            (var a, _) when a is not null && a.Contains("inkling2") => Architecture.Inkling2,
            (_, "inkling2" or "inkling2_loop") => Architecture.Inkling2,
            (var a, _) when a is not null && a.Contains("glm4moe") => Architecture.Glm4Moe,
            (_, "glm4_moe") => Architecture.Glm4Moe,
            // DeepSeek-V3 must be checked before V2 and before any Llama/Mistral
            // fallback — architectures[0] = 'DeepseekV3ForCausalLM'.
            (var a, _) when a is not null && a.Contains("deepseekv3") => Architecture.DeepSeekV3,
            (_, "deepseek_v3") => Architecture.DeepSeekV3,
            (var a, _) when a is not null && a.Contains("deepseekv2") => Architecture.DeepSeekV2,
            (_, "deepseek_v2") => Architecture.DeepSeekV2,
            // Mixtral must be checked before generic "mistral" — the architecture
            // class name is 'MixtralForCausalLM' but the organization namespace
            // is mistralai, so a substring match for "mistral" would otherwise
            // shadow it.
            (var a, _) when a is not null && a.Contains("mixtral") => Architecture.Mixtral,
            (_, "mixtral") => Architecture.Mixtral,
            // Qwen-MoE variants must be checked before generic "qwen" — the
            // architecture class name is Qwen{2,3}MoeForCausalLM.
            (var a, _) when a is not null && (a.Contains("qwen2moe") || a.Contains("qwen3moe")
                || a.Contains("qwen2_moe") || a.Contains("qwen3_moe")
                || a.Contains("qwenmoe") || a.Contains("qwen_moe")) => Architecture.QwenMoe,
            (_, "qwen2_moe" or "qwen3_moe" or "qwen_moe") => Architecture.QwenMoe,
            // JetBrains Mellum 2.1 (#2504) — `MellumForCausalLM` / `model_type=mellum`: Qwen3-MoE tensor names, per-layer SWA + YaRN-on-full RoPE.
            (var a, _) when a is not null && a.Contains("mellum") => Architecture.Mellum,
            (_, "mellum") => Architecture.Mellum,
            // AllenAI OLMoE — `OlmoeForCausalLM` / `model_type=olmoe`. Reuses the
            // Qwen-MoE tensor layout verbatim (`mlp.gate` router +
            // `mlp.experts.{j}.{gate,up,down}_proj`) and the Llama-style GQA
            // attention path, so it dispatches to Architecture.QwenMoe rather than
            // its own enum. Two OLMoE-specific traits are handled downstream:
            //   (1) QK-norm is a SINGLE RMSNorm over the WHOLE Q/K projection
            //       (weight length num_heads*head_dim / num_kv_heads*head_dim),
            //       applied before the reshape into heads — NOT the per-head norm
            //       Qwen3/Gemma use. AttentionTensorLoader auto-detects the norm
            //       length and TransformerModel.ApplyPerHeadNorm applies whole-
            //       projection vs per-head accordingly.
            //   (2) No shared expert (num_experts=64, top-8, norm_topk_prob=false)
            //       — the extractor leaves SharedExpertIntermediateSize null so the
            //       loader takes the routed-only path.
            (var a, _) when a is not null && a.Contains("olmoe") => Architecture.QwenMoe,
            (_, "olmoe") => Architecture.QwenMoe,
            // Granite-3.x MoE — `GraniteMoeForCausalLM` / `model_type=granitemoe`.
            // Must be checked before `Llama` / `Mistral` fall-throughs because the
            // base "Granite" name doesn't collide but the MoE-specific tensor
            // layout requires its own loader path.
            // GraniteMoeShared / GraniteMoeHybrid add an ungated shared-expert branch (and Mamba layers) the
            // fused-expert loader does not implement: refuse instead of silently mapping them to GraniteMoe.
            (var a, _) when a is not null && (a.Contains("granitemoeshared") || a.Contains("granitemoehybrid")) =>
                throw new NotSupportedException(
                    $"HF architecture '{archName}' (Granite MoE with a shared-expert / hybrid Mamba branch) is not implemented; "
                    + "loading it as plain GraniteMoe would silently drop the shared branch. See https://github.com/jamesburton/dotLLM/issues/764."),
            (_, "granitemoeshared" or "granitemoehybrid" or "granite_moe_shared" or "granite_moe_hybrid") =>
                throw new NotSupportedException(
                    $"HF model_type '{modelType}' (Granite MoE shared / hybrid) is not implemented. See https://github.com/jamesburton/dotLLM/issues/764."),
            (var a, _) when a is not null && a.Contains("granitemoe") => Architecture.GraniteMoe,
            (_, "granitemoe" or "granite_moe") => Architecture.GraniteMoe,
            // Granite-3.x / 4.x dense — `GraniteForCausalLM` / `model_type=granite`: Llama tensors + 4 scalars.
            (var a, _) when a is not null && a.Contains("graniteforcausallm") => Architecture.Granite,
            (_, "granite") => Architecture.Granite,
            // SmolLM3 — `SmolLM3ForCausalLM` / `model_type=smollm3`. Llama-shaped
            // tensors but carries `no_rope_layers` mask + (optional) YaRN scaling.
            (var a, _) when a is not null && a.Contains("smollm3") => Architecture.SmolLM3,
            (_, "smollm3") => Architecture.SmolLM3,
            // Gemma 3 — text-only and multimodal. The text-only variant lands directly
            // on the dense-transformer path. The multimodal variant carries
            // model_type=gemma3 and houses the text tower under `text_config`; we hoist
            // that sub-object after architecture resolution. Must be checked before
            // the generic "gemma" → fall-through to ensure later Gemma versions don't
            // silently pick up this row.
            (var a, _) when a is not null
                && (a.Contains("gemma3") || a.Contains("gemma_3")) => Architecture.Gemma3,
            (_, "gemma3" or "gemma3_text" or "gemma_3" or "gemma_3_text") => Architecture.Gemma3,
            // Gemma 4 — the text tower behind DiffusionGemma. Same backbone
            // shape as Gemma 3 (handled by the same transformer path) plus a
            // sparse MoE FFN, per-attention-type RoPE, and dual KV-head counts.
            // Checked before the generic "gemma" fall-through. (The diffusion
            // wrapper model_type=diffusion_gemma is intercepted earlier in
            // ModelLoader and routed to issue #29.)
            (var a, _) when a is not null
                && (a.Contains("gemma4") || a.Contains("gemma_4")) => Architecture.Gemma4,
            (_, "gemma4" or "gemma4_text" or "gemma_4" or "gemma_4_text") => Architecture.Gemma4,
            (var a, _) when a is not null && a.Contains("llama") => Architecture.Llama,
            (var a, _) when a is not null && a.Contains("mistral") => Architecture.Mistral,
            (var a, _) when a is not null && a.StartsWith("phi") => Architecture.Phi,
            (var a, _) when a is not null && a.Contains("qwen") => Architecture.Qwen,
            (_, "llama") => Architecture.Llama,
            (_, "mistral") => Architecture.Mistral,
            (_, "phi" or "phi3" or "phi2") => Architecture.Phi,
            (_, "qwen" or "qwen2" or "qwen3") => Architecture.Qwen,
            // Microsoft BitNet b1.58 — `BitNetForCausalLM` / `model_type=bitnet`.
            (var a, _) when a is not null && a.Contains("bitnet") => Architecture.BitNet,
            (_, "bitnet") => Architecture.BitNet,
            _ => throw new InvalidDataException(
                $"Unsupported HF architecture: architectures[0]='{archName}', model_type='{modelType}'.")
        };
    }

    /// <summary>
    /// Default tie-embeddings behaviour for architectures where HF typically
    /// omits the key. Gemma/Phi3 tie by default; Llama/Mistral/Qwen don't.
    /// Safest behaviour is "don't tie unless declared", which matches the
    /// spec for Llama/Mistral/Qwen. Phi's config almost always states it
    /// explicitly so this fallback rarely fires.
    /// </summary>
    private static bool DefaultTieForArch(Architecture arch) => arch switch
    {
        Architecture.Phi => true,
        Architecture.Gemma3 => true,
        Architecture.Gemma4 => true,
        _ => false,
    };

    private static int GetInt32(JsonElement root, string key)
    {
        if (!root.TryGetProperty(key, out var prop) || prop.ValueKind != JsonValueKind.Number)
            throw new InvalidDataException($"HF config.json missing required integer key '{key}'.");
        if (!prop.TryGetInt32(out int value))
            throw new InvalidDataException($"HF config.json key '{key}' is not a 32-bit integer.");
        return value;
    }

    private static int GetInt32OrDefault(JsonElement root, string key, int fallback)
    {
        if (!root.TryGetProperty(key, out var prop)) return fallback;
        // HF sometimes stores None as JSON null (e.g. num_key_value_heads) —
        // defensively coerce that to the fallback.
        if (prop.ValueKind != JsonValueKind.Number) return fallback;
        return prop.TryGetInt32(out int value) ? value : fallback;
    }

    private static int? GetInt32NullableIfPositive(JsonElement root, string key)
    {
        if (!root.TryGetProperty(key, out var prop)) return null;
        if (prop.ValueKind != JsonValueKind.Number) return null;
        if (!prop.TryGetInt32(out int v)) return null;
        return v > 0 ? v : null;
    }

    private static float? GetFloatNullableIfPositive(JsonElement root, string key)
    {
        if (!root.TryGetProperty(key, out var prop)) return null;
        if (prop.ValueKind != JsonValueKind.Number) return null;
        if (!prop.TryGetSingle(out float v)) return null;
        return v > 0f ? v : null;
    }

    private static float GetFloatOrDefault(JsonElement root, string key, float fallback)
    {
        if (!root.TryGetProperty(key, out var prop) || prop.ValueKind != JsonValueKind.Number)
            return fallback;
        return prop.TryGetSingle(out float value) ? value : fallback;
    }

    private static bool GetBoolOrDefault(JsonElement root, string key, bool fallback)
    {
        if (!root.TryGetProperty(key, out var prop)) return fallback;
        return prop.ValueKind switch
        {
            JsonValueKind.True => true,
            JsonValueKind.False => false,
            _ => fallback,
        };
    }

    private static string? GetStringOrDefault(JsonElement root, string key, string? fallback)
    {
        if (!root.TryGetProperty(key, out var prop) || prop.ValueKind != JsonValueKind.String)
            return fallback;
        return prop.GetString() ?? fallback;
    }
}
