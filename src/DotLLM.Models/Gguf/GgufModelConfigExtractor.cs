using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;

namespace DotLLM.Models.Gguf;

/// <summary>
/// Extracts a <see cref="ModelConfig"/> from GGUF metadata following standard GGUF key conventions.
/// </summary>
public static partial class GgufModelConfigExtractor
{
    /// <summary>
    /// Builds a <see cref="ModelConfig"/> from the given GGUF metadata.
    /// </summary>
    /// <param name="metadata">Parsed GGUF metadata.</param>
    /// <returns>A fully populated <see cref="ModelConfig"/>.</returns>
    /// <exception cref="InvalidDataException">Required metadata keys are missing or have invalid values.</exception>
    public static ModelConfig Extract(GgufMetadata metadata)
    {
        string archString = metadata.GetString("general.architecture");
        Architecture architecture = ParseArchitecture(archString);
        string arch = archString.ToLowerInvariant();

        if (architecture is Architecture.Bert or Architecture.NomicBert or Architecture.NomicBertMoe)
            return BuildBertConfig(metadata, arch, architecture);

        // Gemma 4 / DiffusionGemma have a fundamentally different per-layer shape
        // (dual head_dim, dual KV-head count stored as a per-layer array, dual
        // RoPE per attention type, MoE experts) that does not fit the generic
        // scalar path below — in particular `attention.head_count_kv` is a
        // per-layer Int32 ARRAY here, which the generic GetUInt32 path cannot
        // read. Build it via the dedicated extractor.
        if (architecture is Architecture.Gemma4 or Architecture.DiffusionGemma or Architecture.Gemma4Assistant)
            return BuildGemma4Config(metadata, arch, architecture);

        // MiMo-V2 likewise stores head_count_kv / sliding_window_pattern as per-layer arrays (global vs SWA layers differ),
        // and has K head_dim != V head_dim; dedicated builder. Flint shares the same sinks + SWA-mix + sigmoid-MoE layout.
        if (architecture is Architecture.MiMoV2 or Architecture.Flint)
            return BuildMiMoV2Config(metadata, arch, architecture);

        // Ripple (#1643): dense sandwich-norm blocks, gated attention, value residual, SWA/NoPE hybrid from a per-layer bool pattern.
        if (architecture == Architecture.Ricursive)
            return BuildRicursiveConfig(metadata, arch);

        // Muse Glimmer (#2405): dense sandwich-norm + gated-attention transformer, SWA/NoPE pattern from a per-layer bool array; dedicated builder.
        if (architecture == Architecture.MuseGlimmer)
            return BuildMuseGlimmerConfig(metadata, arch);

        // Mistral 5 Nano (#2466): gated-delta-product SSM + NoPE MQA with a lightning indexer + latent MoE, 3 hyper-connection streams; dedicated builder.
        if (architecture == Architecture.NemoChonk)
            return BuildNemoChonkConfig(metadata, arch);

        // Olala (#1970): Mamba-3 MIMO + differential TPA hybrid with a latent MoE per block; dedicated builder (per-layer letters, no RoPE).
        if (architecture == Architecture.Olala)
            return BuildOlalaConfig(metadata, arch);

        // Inkling 2 (#2026): looped MoE with depth mixing and relative-position attention; dedicated builder (per-layer arrays, no RoPE).
        if (architecture == Architecture.Inkling2)
            return BuildInkling2Config(metadata, arch);

        int hiddenSize = (int)metadata.GetUInt32($"{arch}.embedding_length");
        int numLayers = (int)metadata.GetUInt32($"{arch}.block_count");
        int numAttentionHeads = (int)metadata.GetUInt32($"{arch}.attention.head_count");

        // Multi-Token Prediction (MTP / "NextN") head: llama.cpp PR #22673 stores the trailing
        // MTP block(s) as extra entries appended to block_count (confirmed against the merged
        // convert_hf_to_gguf.py: `block_count = num_hidden_layers + mtp_num_hidden_layers`).
        // Only Qwen3.5/3.6 (Qwen3HybridDense / Qwen3MoeHybrid) ship this key today — every other
        // architecture defaults to 0 and numTrunkLayers == numLayers, so nothing changes for them.
        // nemotron_h_moe ships the same key (Nemotron 3.5 Lightning: 1 MTP layer
        // appended as the final block, carrying BOTH head_count_kv and
        // feed_forward_length — the trunk-exclusive kinds rule does not apply to it).
        // deepseek2 (GLM-4.7-Flash, DeepSeek-V3/R1 conversions) ships it too (#742).
        int nextnPredictLayers = architecture is Architecture.Qwen3MoeHybrid or Architecture.Qwen3HybridDense or Architecture.Qwen4Exp
                or Architecture.NemotronHMoe or Architecture.DeepSeekV2 or Architecture.DeepSeekV3
                // glm4moe (#1598): block_count = trunk + nextn_predict_layers; the trailing block carries blk.N.nextn.* tensors in the trunk file.
                or Architecture.Glm4Moe
            ? (int)metadata.GetUInt32OrDefault($"{arch}.nextn_predict_layers", 0)
            : 0;
        int numTrunkLayers = numLayers - nextnPredictLayers;

        // Hybrid models (Nemotron-H) store head_count_kv and feed_forward_length as
        // per-layer Int32 arrays whose entries are zero for layers of the wrong kind.
        // Build a HybridLayerLayout in that case; for pure-Transformer architectures
        // both keys are scalar UInt32.
        HybridLayerLayout? hybridLayout = architecture == Architecture.Lfm2Moe
            ? BuildLfm2MoeLayout(metadata, arch, numTrunkLayers)
            : architecture == Architecture.Lfm3
            ? BuildLfm3Layout(metadata, arch, numTrunkLayers)
            : TryExtractHybridLayout(metadata, arch, numTrunkLayers, nextnPredictLayers);

        int intermediateSize;
        int numKvHeads;
        if (hybridLayout is not null)
        {
            // Use the *attention-layer* values as the canonical scalar config so existing
            // attention/KV-cache code paths see meaningful sizes. Fall back to zeros only
            // when the model has no attention layers at all (unsupported here).
            numKvHeads = MaxNonZero(hybridLayout.HeadCountKv, numAttentionHeads);
            intermediateSize = MaxNonZero(hybridLayout.FeedForwardLength, 0);
        }
        else
        {
            // Pure-MoE GGUFs (Qwen-MoE, Mixtral) omit feed_forward_length and store the
            // per-expert width in expert_feed_forward_length instead.
            uint ffLen = metadata.GetUInt32OrDefault($"{arch}.feed_forward_length", 0);
            if (ffLen == 0)
                ffLen = metadata.GetUInt32OrDefault($"{arch}.expert_feed_forward_length", 0);
            intermediateSize = (int)ffLen;
            numKvHeads = (int)metadata.GetUInt32OrDefault($"{arch}.attention.head_count_kv", (uint)numAttentionHeads);
        }

        // Head dimension: prefer explicit GGUF key (needed for models like Qwen3 where
        // head_dim != hidden_size / num_heads), fall back to derived value.
        // For DeepSeek-V2/V3 MLA, key_length is the qk_nope_head_dim only — total
        // qk_head_dim is qk_nope + qk_rope; HeadDim is fixed up after MLA config
        // extraction below.
        int headDim = (int)metadata.GetUInt32OrDefault($"{arch}.attention.key_length",
                                                        (uint)(hiddenSize / numAttentionHeads));
        int maxSeqLen = (int)metadata.GetUInt32OrDefault($"{arch}.context_length", 2048);

        float normEps = metadata.GetFloat32OrDefault($"{arch}.attention.layer_norm_rms_epsilon", 1e-5f);

        int? slidingWindowSize = null;
        uint swValue = metadata.GetUInt32OrDefault($"{arch}.attention.sliding_window", 0);
        if (swValue > 0)
            slidingWindowSize = (int)swValue;

        // Interleaved SWA pattern (gpt-oss: window on even layers, dense on odd —
        // llama.cpp set_swa_pattern(2, dense_first=false); the metadata key is
        // optional and defaults to 2 for gpt-oss).
        int slidingWindowPattern = 0;
        if (architecture == Architecture.GptOss && slidingWindowSize is not null)
            slidingWindowPattern = (int)metadata.GetUInt32OrDefault(
                $"{arch}.attention.sliding_window_pattern", 2);
        // Gemma 2: window on even layers, full attention on odd (llama.cpp set_swa_pattern(2)).
        if (architecture == Architecture.Gemma2 && slidingWindowSize is not null)
            slidingWindowPattern = 2;

        // Gemma 3: window pattern is per-layer (llama.cpp load_swa_pattern(ml, 6)); modelled as an
        // explicit per-layer list so every backend resolves it identically (CPU/Vulkan/CUDA all
        // consult PerLayerSlidingWindow before the scalar pattern).
        IReadOnlyList<int?>? perLayerSlidingWindow = architecture is Architecture.Gemma3 or Architecture.GemmaEmbedding && slidingWindowSize is not null
            ? BuildGemma3PerLayerSlidingWindow(metadata, arch, numTrunkLayers, slidingWindowSize.Value)
            // Mellum: llama.cpp load_swa_pattern(ml, 4): explicit bool array wins, else layers with il % 4 < 3 are windowed.
            : architecture == Architecture.Mellum && slidingWindowSize is not null
                ? BuildGemma3PerLayerSlidingWindow(metadata, arch, numTrunkLayers, slidingWindowSize.Value, defaultPattern: 4)
            : architecture == Architecture.Lfm3
                ? (slidingWindowSize is { } lfmWindow
                    ? BuildLfm3PerLayerSlidingWindow(metadata, arch, numTrunkLayers, lfmWindow)
                    : throw new InvalidDataException("LFM3 requires lfm3.attention.sliding_window (llama.cpp load_arch_hparams throws without sliding layers)."))
                : null;

        int vocabSize = ResolveVocabSize(metadata, arch);

        string? chatTemplate = metadata.GetStringOrDefault("tokenizer.chat_template", null!);
        if (string.IsNullOrEmpty(chatTemplate))
            chatTemplate = null;

        RoPEConfig? ropeConfig = ExtractRoPEConfig(metadata, arch, headDim, architecture);

        // Gemma 3 dual RoPE (llama.cpp gemma3.cpp: get_rope_freq_base/scale per layer): windowed layers
        // use rope.freq_base_swa (default 10000, scale 1); global layers use rope.freq_base (1e6) and the
        // GGUF linear scaling (4B+: factor 8). RoPEConfig carries the LOCAL table, GlobalRoPEConfig the
        // global one (selected per layer via IsFullAttentionLayer).
        RoPEConfig? globalRopeConfig = null;
        if (architecture is Architecture.Gemma3 or Architecture.GemmaEmbedding or Architecture.Lfm3 or Architecture.Mellum && ropeConfig is { } gr)
        {
            globalRopeConfig = gr;
            // llama.cpp mellum.cpp: freq_base_swa falls back to freq_base (not Gemma-3's 10000) when the key is absent.
            float localTheta = metadata.GetFloat32OrDefault($"{arch}.rope.freq_base_swa", architecture == Architecture.Mellum ? gr.Theta : 10000.0f);
            ropeConfig = new RoPEConfig(Theta: localTheta, DimensionCount: gr.DimensionCount, Type: gr.Type);
        }

        // Mistral-3 / Ministral-3 attention temperature (llama.cpp mistral3.cpp): Q *= log(floor(pos/n_ctx_orig_yarn)+1)*scale+1.
        float attnTempScale = 0f;
        int attnTempFloor = 0;
        if (string.Equals(archString, "mistral3", StringComparison.OrdinalIgnoreCase))
        {
            attnTempScale = metadata.GetFloat32OrDefault($"{arch}.attention.temperature_scale", 0.0f);
            if (attnTempScale != 0f)
            {
                attnTempFloor = ropeConfig?.OrigMaxSeqLen > 0 ? ropeConfig!.Value.OrigMaxSeqLen : maxSeqLen;
                if (attnTempFloor <= 0)
                    throw new InvalidDataException("mistral3 attention.temperature_scale requires a positive original context length.");
            }
        }

        // OLMo 3 (arch olmo2 + sliding window): local layers use plain RoPE and global layers YaRN-scaled RoPE with a
        // 3:1 pattern. The per-layer local/global rope pair with YaRN on the global table is not implemented: refuse
        // rather than silently run one table on every layer.
        if (architecture == Architecture.Olmo2 && slidingWindowSize is not null)
            throw new NotSupportedException(
                "OLMo 3 (GGUF arch 'olmo2' with attention.sliding_window) is not implemented: it needs per-layer local/global RoPE "
                + "with YaRN on the global layers. Plain OLMo 2 (no sliding window) is supported. "
                + "Tracked in https://github.com/jamesburton/dotLLM/issues/765.");

        // SmolLM3 NoPE (llama.cpp smollm3.cpp: n_no_rope_layer_step = 4, use_rope = (il+1) % 4 != 0): every 4th layer
        // skips RoPE. ModelConfig.NoRopeLayers lists the layer indices that SKIP it.
        IReadOnlyList<int>? noRopeLayers = null;
        if (architecture == Architecture.SmolLM3)
        {
            var skip = new List<int>();
            for (int il = 0; il < numTrunkLayers; il++)
                if ((il + 1) % 4 == 0) skip.Add(il);
            noRopeLayers = skip;
        }

        // GDN models reuse the same {arch}.ssm.* key names as Mamba-2 but with
        // different semantics — skip Mamba-2 SSM config extraction for them.
        MambaSsmConfig? ssmConfig = architecture is Architecture.Qwen3MoeHybrid or Architecture.Qwen3HybridDense or Architecture.Qwen4Exp
            ? null
            : TryExtractSsmConfig(metadata, arch);

        // DeepSeek-V2/V3: extract MLA + MoE config and patch HeadDim to the full
        // qk_head_dim (key_length stores qk_nope only; total = qk_nope + qk_rope).
        MlaConfig? mlaConfig = null;
        MoeConfig? moeConfig = null;
        GatedDeltaNetConfig? gdnConfig = null;
        AttentionType attentionType = AttentionType.GQA;
        if (architecture is Architecture.QwenMoe or Architecture.Mixtral or Architecture.Mellum)
        {
            moeConfig = string.Equals(archString, "olmoe", StringComparison.OrdinalIgnoreCase)
                ? ExtractOlmoeMoeConfig(metadata, arch, intermediateSize)
                : TryExtractQwenMoeConfig(metadata, arch, numLayers);
        }
        else if (architecture is Architecture.DeepSeekV2 or Architecture.DeepSeekV3)
        {
            mlaConfig = ExtractMlaConfig(metadata, arch, ropeConfig);
            moeConfig = TryExtractDeepseekMoeConfig(metadata, arch, intermediateSize, numTrunkLayers, vocabSize);
            attentionType = AttentionType.MLA;
            // GGUF's attention.key_length is qk_nope only. Total per-head dim
            // for MLA attention is qk_nope + qk_rope — patch HeadDim so the
            // GQA-shaped pieces of the model (cache stride etc.) see the full
            // value.
            headDim = mlaConfig.QkNopeHeadDim + mlaConfig.QkRopeHeadDim;
        }
        else if (architecture is Architecture.Qwen3MoeHybrid or Architecture.Qwen3HybridDense or Architecture.Qwen4Exp)
        {
            gdnConfig = TryExtractGdnConfig(metadata, arch);
            if (architecture == Architecture.Qwen4Exp && gdnConfig is null)
                throw new InvalidDataException("GGUF architecture 'qwen4exp' requires the Gated-DeltaNet keys ('qwen4exp.ssm.*'); the file does not carry them.");
            // Dense hybrid (Qwen3HybridDense, e.g. Bonsai) has no MoE sublayer at all —
            // don't call TryExtractQwenMoeConfig for it. It would return null anyway
            // (no {arch}.expert_count key), but calling it only for the MoE variant
            // keeps the intent explicit rather than relying on that null-return.
            if (architecture is Architecture.Qwen3MoeHybrid or Architecture.Qwen4Exp)
                moeConfig = TryExtractQwenMoeConfig(metadata, arch, numLayers);
            if (architecture == Architecture.Qwen4Exp && moeConfig is null)
                throw new InvalidDataException("GGUF architecture 'qwen4exp' requires 'qwen4exp.expert_count' (every block is a routed MoE).");
            // Build per-layer layout from full_attention_interval (not stored as
            // per-layer arrays like Nemotron-H, so TryExtractHybridLayout returned null).
            // Use numTrunkLayers, not raw numLayers: an MTP checkpoint's block_count
            // includes the trailing nextn_predict_layers MTP block(s), which are always
            // full-attention and must not be interleaved into the GDN/full-attn pattern.
            if (gdnConfig is { } gdn)
                hybridLayout = BuildQwen3MoeHybridLayout(numTrunkLayers, gdn.FullAttnInterval, numKvHeads);
            if (hybridLayout is not null)
                ValidateRecurrentLayers(metadata, arch, hybridLayout);
        }
        else if (architecture == Architecture.GptOss)
        {
            moeConfig = ExtractGptOssMoeConfig(metadata, arch, intermediateSize);
        }
        else if (architecture == Architecture.NemotronHMoe)
        {
            moeConfig = ExtractNemotronHMoeConfig(metadata, arch, intermediateSize);
        }
        else if (architecture == Architecture.Lfm2Moe)
        {
            moeConfig = ExtractLfm2MoeConfig(metadata, arch, intermediateSize);
        }
        else if (architecture == Architecture.GraniteMoe)
        {
            moeConfig = ExtractGraniteMoeConfig(metadata, arch, intermediateSize);
        }
        else if (architecture == Architecture.Glm4Moe)
        {
            moeConfig = ExtractGlm4MoeConfig(metadata, arch, intermediateSize);
        }

        // Granite scalars (llama.cpp granite.cpp / granite-moe.cpp; conversion/granite.py writes the HF
        // *_multiplier / logits_scaling values under these keys). 0 / absent = off for embedding, residual and
        // attention; logit_scale is REQUIRED by llama.cpp for both granite arches.
        bool isGranite = architecture is Architecture.Granite or Architecture.GraniteMoe;
        float graniteEmbedding = 0f, graniteResidual = 0f, graniteAttention = 0f, graniteLogit = 0f;
        if (isGranite)
        {
            graniteEmbedding = metadata.GetFloat32OrDefault($"{arch}.embedding_scale", 0f);
            graniteResidual = metadata.GetFloat32OrDefault($"{arch}.residual_scale", 0f);
            graniteAttention = metadata.GetFloat32OrDefault($"{arch}.attention.scale", 0f);
            if (!metadata.ContainsKey($"{arch}.logit_scale"))
                throw new InvalidDataException(
                    $"GGUF architecture '{arch}' requires '{arch}.logit_scale' (llama.cpp reads it as required); the file does not carry it.");
            graniteLogit = metadata.GetFloat32($"{arch}.logit_scale");
        }

        // Qwen4-Exp: hyper-connection / QSA indexer / n-gram embedding parameters (llama.cpp qwen4exp.cpp load_arch_hparams).
        Qwen4ExpConfig? qwen4Exp = architecture == Architecture.Qwen4Exp
            ? ExtractQwen4ExpConfig(metadata, arch, numLayers, numTrunkLayers, hybridLayout!)
            : null;

        bool isGemma2 = architecture == Architecture.Gemma2;
        bool isGemma3 = architecture is Architecture.Gemma3 or Architecture.GemmaEmbedding;
        // Gemma 3 removed the soft-caps (final_logit_softcapping is only written when non-zero).
        float g3FinalCap = isGemma3 ? metadata.GetFloat32OrDefault($"{arch}.final_logit_softcapping", 0.0f) : 0f;
        bool isGemmaFamily = architecture is Architecture.Gemma or Architecture.Gemma2 or Architecture.Gemma3 or Architecture.GemmaEmbedding;

        return new ModelConfig
        {
            Architecture = architecture,
            VocabSize = vocabSize,
            HiddenSize = hiddenSize,
            IntermediateSize = intermediateSize,
            NumLayers = numTrunkLayers,
            NextnPredictLayers = nextnPredictLayers,
            NumAttentionHeads = numAttentionHeads,
            NumKvHeads = numKvHeads,
            HeadDim = headDim,
            MaxSequenceLength = maxSeqLen,
            NormEpsilon = normEps,
            AttentionType = attentionType,
            ActivationFunction = architecture is Architecture.NemotronH or Architecture.NemotronHMoe or Architecture.BitNet
                ? ActivationFunction.ReluSquared
                : isGemmaFamily ? ActivationFunction.GELUTanh : ActivationFunction.SiLU,
            // Gemma scales the token embeddings by sqrt(hidden_size); ties the LM head to them.
            EmbeddingScale = isGemmaFamily ? MathF.Sqrt(hiddenSize)
                : graniteEmbedding > 0f ? graniteEmbedding : null,
            ResidualScale = graniteResidual > 0f ? graniteResidual : null,
            AttentionScale = graniteAttention > 0f ? graniteAttention : null,
            LogitScale = graniteLogit > 0f ? graniteLogit : null,
            TiedEmbeddings = isGemmaFamily,
            AttnLogitSoftcap = isGemma2 ? metadata.GetFloat32OrDefault($"{arch}.attn_logit_softcapping", 50.0f) : null,
            FinalLogitSoftcap = isGemma2 ? metadata.GetFloat32OrDefault($"{arch}.final_logit_softcapping", 30.0f)
                : g3FinalCap > 0f ? g3FinalCap : null,
            // Gemma 3 uses the same size rule as Gemma 2 (llama.cpp gemma3.cpp: only the 62-layer 27B
            // scales by n_embd/n_head, everything else by n_embd_head_k).
            QueryPreAttnScalar = isGemma2 ? ResolveGemma2QueryPreAttnScalar(numTrunkLayers, hiddenSize, numAttentionHeads, headDim)
                : isGemma3 ? ResolveGemma3QueryPreAttnScalar(numTrunkLayers, hiddenSize, numAttentionHeads, headDim)
                : null,
            RoPEConfig = ropeConfig,
            // glm4moe: the rotated slice is rope.dimension_count (64) of the 128-wide head, i.e. partial_rotary_factor 0.5.
            PartialRotaryFactor = architecture == Architecture.Glm4Moe && ropeConfig is { } glmRope && headDim > 0 && glmRope.DimensionCount < headDim
                ? (float)glmRope.DimensionCount / headDim : null,
            NoRopeLayers = noRopeLayers,
            QkNormWholeProjection = architecture == Architecture.Olmo2
                || string.Equals(archString, "olmoe", StringComparison.OrdinalIgnoreCase),
            GlobalRoPEConfig = globalRopeConfig,
            PerLayerSlidingWindow = perLayerSlidingWindow,
            AttnTemperatureScale = attnTempScale,
            AttnTemperatureFloorScale = attnTempFloor,
            PositionEncodingType = ropeConfig.HasValue ? PositionEncodingType.RoPE : PositionEncodingType.None,
            SlidingWindowSize = slidingWindowSize,
            SlidingWindowPattern = slidingWindowPattern,
            HybridLayout = hybridLayout,
            ShortConvCacheLength = architecture is Architecture.Lfm2Moe or Architecture.Lfm3
                ? (int)metadata.GetUInt32($"{arch}.shortconv.l_cache") : 0,
            SsmConfig = ssmConfig,
            MlaConfig = mlaConfig,
            Moe = moeConfig,
            GdnConfig = gdnConfig,
            Qwen4Exp = qwen4Exp,
            Clover = arch == "clover_moe" ? BuildCloverConfig(metadata, arch) : null,
            HadamardFold = GgufHadamardFoldExtractor.TryExtract(metadata),
            ChatTemplate = chatTemplate,
            PoolingType = ExtractPoolingType(metadata, arch),
            BidirectionalAttention = architecture == Architecture.GemmaEmbedding,
        };
    }

    /// <summary>
    /// Gemma 2 attention-score scale operand (<c>query_pre_attn_scalar</c>; the kernels apply
    /// <c>1/sqrt(value)</c>). The GGUF does not store it — llama.cpp derives it from the model
    /// size (<c>llama-model.cpp</c> LLM_ARCH_GEMMA2: the 46-layer 27B uses
    /// <c>n_embd / n_head</c>, i.e. 144 not head_dim 128; 2B / 9B use <c>n_embd_head_k</c>).
    /// </summary>
    internal static float ResolveGemma2QueryPreAttnScalar(int numLayers, int hiddenSize, int numHeads, int headDim)
        => numLayers == 46 ? (float)(hiddenSize / numHeads) : headDim;

    /// <summary>
    /// Gemma 3 attention-score scale operand. llama.cpp <c>gemma3.cpp</c>: <c>f_attention_scale</c> is
    /// <c>1/sqrt(n_embd / n_head)</c> for the 62-layer 27B and <c>1/sqrt(n_embd_head_k)</c> otherwise
    /// (the 270M/1B/4B/12B all have <c>query_pre_attn_scalar == head_dim == 256</c>).
    /// </summary>
    internal static float ResolveGemma3QueryPreAttnScalar(int numLayers, int hiddenSize, int numHeads, int headDim)
        => numLayers == 62 ? (float)(hiddenSize / numHeads) : headDim;

    /// <summary>
    /// Gemma 3 per-layer sliding-window list (llama.cpp <c>load_swa_pattern(ml, 6)</c>): an explicit
    /// <c>{arch}.attention.sliding_window_pattern</c> array wins (true = windowed), else the scalar
    /// pattern N (default 6) marks layers with <c>il % N &lt; N-1</c> windowed and every Nth layer global.
    /// </summary>
    internal static int?[] BuildGemma3PerLayerSlidingWindow(GgufMetadata metadata, string arch, int numLayers, int window, int defaultPattern = 6)
    {
        string key = $"{arch}.attention.sliding_window_pattern";
        int[] flags = GetIntArrayOrEmpty(metadata, key);
        var result = new int?[numLayers];
        if (flags.Length > 0)
        {
            for (int i = 0; i < numLayers; i++)
                result[i] = i < flags.Length && flags[i] != 0 ? window : null;
            return result;
        }
        int pattern = metadata.TryGetValue(key, out var e) && e.Type != GgufValueType.Array
            ? (int)metadata.GetUInt32OrDefault(key, (uint)defaultPattern) : defaultPattern;
        if (pattern <= 0) pattern = 1;
        for (int i = 0; i < numLayers; i++)
            result[i] = (i % pattern) < pattern - 1 ? window : null;
        return result;
    }

    /// <summary>
    /// Reads the GGUF <c>{arch}.pooling_type</c> key. llama.cpp stores the raw
    /// <c>llama_pooling_type</c> enum value there (<c>src/llama-model.cpp</c>:
    /// <c>ml.get_key(LLM_KV_POOLING_TYPE, hparams.pooling_type, false)</c>), so the value maps
    /// one-to-one onto <see cref="DotLLM.Core.Models.PoolingType"/>. Returns <c>null</c> when the
    /// key is absent (every ordinary generative checkpoint) or holds an unrecognised value.
    /// </summary>
    private static PoolingType? ExtractPoolingType(GgufMetadata metadata, string arch)
    {
        if (!metadata.TryGetValue($"{arch}.pooling_type", out _))
            return null;

        // Written as UINT32 by convert_hf_to_gguf.py; accept INT32 too since the underlying
        // C enum is signed and -1 (UNSPECIFIED) is representable.
        uint raw;
        try
        {
            raw = metadata.GetUInt32($"{arch}.pooling_type");
        }
        catch (InvalidOperationException)
        {
            try
            {
                int signed = metadata.GetInt32($"{arch}.pooling_type");
                if (signed < 0)
                    return null; // LLAMA_POOLING_TYPE_UNSPECIFIED
                raw = (uint)signed;
            }
            catch (InvalidOperationException)
            {
                return null;
            }
        }

        return raw switch
        {
            0 => Core.Models.PoolingType.None,
            1 => Core.Models.PoolingType.Mean,
            2 => Core.Models.PoolingType.Cls,
            3 => Core.Models.PoolingType.Last,
            4 => Core.Models.PoolingType.Rank,
            _ => null,
        };
    }

    /// <summary>
    /// Applies user-supplied RoPE overrides (CLI <c>--rope-scaling</c>/<c>--rope-freq-base</c>/etc.,
    /// or server <c>ModelLoadRequest</c> equivalents) on top of the GGUF-derived <see cref="ModelConfig.RoPEConfig"/>
    /// (and <see cref="ModelConfig.GlobalRoPEConfig"/> for dual-RoPE architectures like Gemma 4).
    /// No new scaling math — every override field is a straight replacement of the corresponding
    /// <see cref="RoPEConfig"/> field, everything else derived from GGUF metadata is left as-is.
    /// A no-op (returns <paramref name="config"/> unchanged) when <paramref name="overrides"/> is
    /// null, has no fields set, or the model has no RoPE config to override (non-RoPE architectures).
    /// </summary>
    public static ModelConfig ApplyRoPEOverride(ModelConfig config, RoPEOverrideOptions? overrides)
    {
        if (overrides is null || !overrides.HasAnyOverride)
            return config;

        ModelConfig result = config;
        if (config.RoPEConfig is { } rope)
            result = result with { RoPEConfig = ApplyOverride(rope, overrides) };
        if (config.GlobalRoPEConfig is { } globalRope)
            result = result with { GlobalRoPEConfig = ApplyOverride(globalRope, overrides) };

        // Issue #1101: YaRN exists to run past the trained window, so a YaRN override raises the window to
        // factor × original (Qwen3.8: 4 × 262,144 ≈ 1M). Every cap downstream (the CUDA VRAM fit, --ctx-size, the
        // KV caches' growth limits, the prompt-length checks) reads MaxSequenceLength, so they all follow. Never lowers it.
        if (result.RoPEConfig is { YarnExtendedContextLength: > 0 } yarn
            && yarn.YarnExtendedContextLength > result.MaxSequenceLength)
            result = result with { MaxSequenceLength = yarn.YarnExtendedContextLength };
        return result;
    }

    private static RoPEConfig ApplyOverride(RoPEConfig rope, RoPEOverrideOptions overrides) => rope with
    {
        Theta = overrides.FreqBase ?? rope.Theta,
        ScalingType = overrides.ScalingType ?? rope.ScalingType,
        ScalingFactor = overrides.ScalingFactor ?? rope.ScalingFactor,
        OrigMaxSeqLen = overrides.OrigMaxSeqLen ?? rope.OrigMaxSeqLen,
        AttnFactor = overrides.AttnFactor ?? rope.AttnFactor,
        BetaFast = overrides.BetaFast ?? rope.BetaFast,
        BetaSlow = overrides.BetaSlow ?? rope.BetaSlow,
    };

    /// <summary>
    /// Extracts an <see cref="MlaConfig"/> from DeepSeek-V2/V3 GGUF metadata.
    /// Required keys (per llama.cpp's gguf_writer):
    /// <list type="bullet">
    ///   <item><c>{arch}.attention.q_lora_rank</c> — Q LoRA bottleneck (0 = monolithic, V2-Lite default)</item>
    ///   <item><c>{arch}.attention.kv_lora_rank</c> — KV LoRA bottleneck (typically 512)</item>
    ///   <item><c>{arch}.attention.key_length</c> — TOTAL per-head qk dim (qk_nope + qk_rope; 192 on V2-Lite)</item>
    ///   <item><c>{arch}.attention.value_length</c> — v_head_dim (may differ from qk_nope_head_dim)</item>
    ///   <item><c>{arch}.rope.dimension_count</c> — qk_rope_head_dim (must be even; 64 on V2-Lite)</item>
    /// </list>
    /// <para>
    /// <b>qk_nope_head_dim is derived</b> as <c>key_length - rope.dimension_count</c>.
    /// Confirmed against the bartowski DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf
    /// (key_length=192, rope.dimension_count=64 ⇒ qk_nope=128).
    /// </para>
    /// </summary>
    private static MlaConfig ExtractMlaConfig(GgufMetadata metadata, string arch, RoPEConfig? ropeConfig)
    {
        // q_lora_rank may be absent or zero on V2-Lite (monolithic-Q variant).
        int qLoraRank = (int)metadata.GetUInt32OrDefault($"{arch}.attention.q_lora_rank", 0);
        int kvLoraRank = (int)metadata.GetUInt32($"{arch}.attention.kv_lora_rank");
        // llama.cpp's "MLA" GGUFs (GLM-4.7-Flash, current DeepSeek conversions, #742) store the
        // ABSORBED sizes in attention.key_length / value_length (kv_lora_rank + rope, kv_lora_rank)
        // and the real per-head sizes in key_length_mla / value_length_mla. Legacy GGUFs
        // (DeepSeek-V2-Lite) only carry key_length / value_length with the real sizes.
        int qkTotal = (int)metadata.GetUInt32OrDefault($"{arch}.attention.key_length_mla",
            metadata.GetUInt32($"{arch}.attention.key_length"));
        int vHead = (int)metadata.GetUInt32OrDefault($"{arch}.attention.value_length_mla",
            metadata.GetUInt32($"{arch}.attention.value_length"));
        int qkRope = (int)metadata.GetUInt32($"{arch}.rope.dimension_count");
        int qkNope = qkTotal - qkRope;

        if (kvLoraRank <= 0)
            throw new InvalidDataException(
                $"DeepSeek-V2 MLA requires '{arch}.attention.kv_lora_rank' > 0; got {kvLoraRank}.");
        if (qkRope <= 0 || (qkRope & 1) != 0)
            throw new InvalidDataException(
                $"DeepSeek-V2 MLA requires '{arch}.rope.dimension_count' (qk_rope) to be a positive even number; got {qkRope}.");
        if (qkNope <= 0)
            throw new InvalidDataException(
                $"DeepSeek-V2 MLA requires '{arch}.attention.key_length' > '{arch}.rope.dimension_count' " +
                $"(qk_nope = key_length - rope.dimension_count); got {qkTotal} and {qkRope}.");

        float ropeTheta = ropeConfig?.Theta ?? 10000.0f;

        // YaRN params (when rope.scaling.type=yarn). Already extracted into
        // ropeConfig but MLA carries its own copy for the standalone MLA
        // softmax-scale correction (see MlaConfig.ComputeYarnSoftmaxScaleMultiplier).
        float? ropeScalingFactor = null;
        float? ropeScalingMscale = null;
        float? ropeScalingMscaleAllDim = null;
        int? ropeScalingOrigCtx = null;
        if (ropeConfig is { ScalingType: RoPEScalingType.YaRN } yarn)
        {
            ropeScalingFactor = yarn.ScalingFactor;
            ropeScalingMscale = metadata.GetFloat32OrDefault($"{arch}.rope.scaling.yarn_log_multiplier", 0.0f);
            ropeScalingMscaleAllDim = metadata.GetFloat32OrDefault($"{arch}.rope.scaling.attn_factor", 1.0f);
            ropeScalingOrigCtx = yarn.OrigMaxSeqLen > 0 ? yarn.OrigMaxSeqLen : null;
        }

        return new MlaConfig
        {
            KvLoraRank = kvLoraRank,
            QLoraRank = qLoraRank,
            QkNopeHeadDim = qkNope,
            QkRopeHeadDim = qkRope,
            VHeadDim = vHead,
            RopeTheta = ropeTheta,
            RopeScalingFactor = ropeScalingFactor,
            RopeScalingMscale = ropeScalingMscale,
            RopeScalingMscaleAllDim = ropeScalingMscaleAllDim,
            RopeScalingOriginalMaxPositionEmbeddings = ropeScalingOrigCtx,
            // Phase C latent cache by default — matches HfConfigExtractor's
            // default at 4b54a72. DeepSeek-V2/V3 are designed around the
            // latent KV cache; Phase A's expanded cache scales as O(numLayers
            // × maxSeqLen × numHeads × (qkNope + v) × 4 bytes) which for
            // V2-Lite at max_position_embeddings=163840 is ~68 GB and OOMs.
            // Phase C ≈ 9 GB for the same model.
            UseHybridMlaCache = true,
        };
    }

    /// <summary>
    /// Extracts a <see cref="MoeConfig"/> from DeepSeek-V2/V3 GGUF metadata when
    /// the model declares MoE FFN (<c>{arch}.expert_count</c> &gt; 0). Returns null
    /// for non-MoE checkpoints (e.g. dense-only V2 fine-tunes).
    /// </summary>
    /// <remarks>
    /// Per llama.cpp's gguf_writer: <c>{arch}.expert_count</c> = total routed
    /// experts; <c>{arch}.expert_used_count</c> = top-k; <c>{arch}.expert_shared_count</c>
    /// = N shared experts (V2-Lite=2, V2-full=2, V3=1); <c>{arch}.expert_feed_forward_length</c>
    /// = moe_intermediate_size per expert; <c>{arch}.leading_dense_block_count</c>
    /// = first_k_dense_replace (number of leading layers that stay dense FFN).
    /// </remarks>
    /// <summary>
    /// Extracts the <see cref="MoeConfig"/> for <c>nemotron_h_moe</c> (Nemotron 3.5
    /// Lightning, issue #375). Anchored to llama.cpp's <c>build_moe_ffn</c> call in
    /// <c>src/models/nemotron-h.cpp</c> (<c>build_ffn_layer</c>'s MoE branch — note the
    /// separate nemotron-h-moe.cpp is a subclass shim): <b>sigmoid</b> gating with a
    /// per-expert selection bias (<c>exp_probs_b</c>, applied to selection ONLY),
    /// expert-weight renormalisation, weight scale (2.5 in the shipping checkpoint),
    /// UNGATED squared-ReLU experts, and one shared relu² expert whose output is added
    /// to the routed sum. Grouped routing keys ship as 1/1 (degenerate) and are
    /// validated as such — group-limited routing is NOT implemented.
    /// </summary>
    private static MoeConfig ExtractNemotronHMoeConfig(GgufMetadata metadata, string arch, int denseIntermediate)
    {
        // expert_count is the MAXIMUM routed-expert count. Puzzle derivatives (Nemotron 3.5
        // Bolt, #1037) vary the count per layer; the loader takes each layer's count from its
        // expert-bank tensor shape, as llama.cpp does (ffn_up_exps->ne[2]).
        int expertCount = (int)metadata.GetUInt32($"{arch}.expert_count");

        // Bolt ships expert_used_count / expert_feed_forward_length as per-layer arrays
        // (0 on non-MoE layers); Lightning ships scalars. Accept either form.
        int[]? perLayerUsed = TryGetPerLayerArray(metadata, $"{arch}.expert_used_count");
        int[]? perLayerInter = TryGetPerLayerArray(metadata, $"{arch}.expert_feed_forward_length");
        int expertUsed = perLayerUsed is not null
            ? perLayerUsed.Max()
            : (int)metadata.GetUInt32($"{arch}.expert_used_count");
        int moeIntermediate = perLayerInter is not null
            ? perLayerInter.Max()
            : (int)metadata.GetUInt32OrDefault($"{arch}.expert_feed_forward_length", (uint)denseIntermediate);
        if (expertUsed <= 0 || expertUsed > expertCount)
            throw new InvalidDataException(
                $"nemotron_h_moe expert_used_count={expertUsed} is out of range for expert_count={expertCount}.");
        int latentSize = (int)metadata.GetUInt32OrDefault($"{arch}.moe_latent_size", 0);
        int sharedFf = (int)metadata.GetUInt32OrDefault($"{arch}.expert_shared_feed_forward_length", 0);
        int sharedCount = (int)metadata.GetUInt32OrDefault($"{arch}.expert_shared_count", (uint)(sharedFf > 0 ? 1 : 0));

        // llama.cpp llama_expert_gating_func_type: 1 = softmax, 2 = sigmoid.
        uint gatingFunc = metadata.GetUInt32OrDefault($"{arch}.expert_gating_func", 2);
        if (gatingFunc != 2)
            throw new InvalidDataException(
                $"nemotron_h_moe expert_gating_func={gatingFunc} is not supported — only sigmoid (2) "
                + "is implemented (issue #375), and every published checkpoint ships sigmoid.");

        // Group-limited routing (DeepSeek-V3 node-limited top-k) is not implemented;
        // the shipping checkpoint is degenerate (1 group, 1 used). Refuse loudly if a
        // future file actually needs it rather than silently routing wrong.
        uint groupCount = metadata.GetUInt32OrDefault($"{arch}.expert_group_count", 1);
        uint groupUsed = metadata.GetUInt32OrDefault($"{arch}.expert_group_used_count", 1);
        if (groupCount > 1 || groupUsed > 1)
            throw new InvalidDataException(
                $"nemotron_h_moe grouped expert routing (expert_group_count={groupCount}, "
                + $"expert_group_used_count={groupUsed}) is not implemented (issue #375).");

        return new MoeConfig
        {
            NumExperts = expertCount,
            NumExpertsPerTok = expertUsed,
            MoeIntermediateSize = moeIntermediate,
            NormTopKProb = false, // sigmoid path uses NormalizeExpertWeights below instead
            SharedExpertIntermediateSize = sharedFf > 0 ? sharedFf : null,
            NumSharedExperts = sharedCount,
            HasSharedExpertGate = false,
            DecoderSparseStep = 1,
            SigmoidGating = true,
            HasSelectionBias = true, // blk.N.exp_probs_b.bias — verified present in the GGUF
            NormalizeExpertWeights = metadata.GetBoolOrDefault($"{arch}.expert_weights_norm", false),
            ExpertWeightsScale = metadata.GetFloat32OrDefault($"{arch}.expert_weights_scale", 1.0f),
            UngatedReluSquaredExperts = true,
            PerLayerNumExpertsPerTok = perLayerUsed,
            PerLayerMoeIntermediateSize = perLayerInter,
            LatentSize = latentSize,
        };
    }

    /// <summary>
    /// Returns the per-layer array stored under <paramref name="key"/>, or <see langword="null"/>
    /// when the key is absent or scalar. Tolerates the Int32 and UInt32 element encodings.
    /// </summary>
    /// <param name="metadata">GGUF metadata.</param>
    /// <param name="key">Fully-qualified metadata key.</param>
    /// <returns>The array, or <see langword="null"/> when the key is not an array.</returns>
    private static int[]? TryGetPerLayerArray(GgufMetadata metadata, string key)
    {
        if (!metadata.TryGetValue(key, out var entry) || entry.Type != GgufValueType.Array)
            return null;
        int[] values = GetIntArrayOrEmpty(metadata, key);
        return values.Length > 0 ? values : null;
    }

    private static MoeConfig? TryExtractDeepseekMoeConfig(GgufMetadata metadata, string arch,
                                                           int denseIntermediate, int numTrunkLayers,
                                                           int vocabSize)
    {
        uint expertCount = metadata.GetUInt32OrDefault($"{arch}.expert_count", 0);
        if (expertCount == 0) return null;

        int expertUsed = (int)metadata.GetUInt32($"{arch}.expert_used_count");
        int expertShared = (int)metadata.GetUInt32OrDefault($"{arch}.expert_shared_count", 0);
        int moeIntermediate = (int)metadata.GetUInt32OrDefault(
            $"{arch}.expert_feed_forward_length", (uint)denseIntermediate);
        int leadingDense = (int)metadata.GetUInt32OrDefault($"{arch}.leading_dense_block_count", 0);

        // DeepSeek convention: leading_dense_block_count = N means layers
        // [0, N) are dense FFN, [N, numLayers) are MoE. Map this to MoeConfig's
        // MlpOnlyLayers (the explicit per-index dense override) so the existing
        // IsMoeLayer dispatcher works without extra plumbing.
        int[]? mlpOnlyLayers = null;
        if (leadingDense > 0)
        {
            mlpOnlyLayers = new int[leadingDense];
            for (int i = 0; i < leadingDense; i++) mlpOnlyLayers[i] = i;
        }

        // Shared-expert intermediate: DeepSeek-V2/V3 fuses N shared experts into
        // a single MLP of width (moe_intermediate * n_shared_experts) on disk
        // (HfConfigExtractor docs the same convention). The CudaMoe loader / CPU
        // path consume `SharedExpertIntermediateSize` as the *total* width and
        // `NumSharedExperts` as the count.
        int? sharedIntermediate = null;
        if (expertShared > 0)
            sharedIntermediate = moeIntermediate * expertShared;

        // Routing semantics, mirroring llama.cpp llama_model_deepseek2::load_arch_hparams (#742):
        //   expert_gating_func: 1 = softmax, 2 = sigmoid. When ABSENT: GLM-4.7-Flash
        //   (47/48 layers, 154880-token vocab) is sigmoid, everything else softmax.
        //   expert_weights_norm (default false) renormalises the selected top-k weights;
        //   expert_weights_scale (default 1) scales them afterwards. The pre-#742 code
        //   hard-coded "renormalise" for every DeepSeek GGUF, which is wrong for V2-Lite
        //   (HF norm_topk_prob=false, the GGUF carries no expert_weights_norm key).
        uint gatingFunc = metadata.GetUInt32OrDefault($"{arch}.expert_gating_func", 0);
        if (gatingFunc == 0)
        {
            int nl = numTrunkLayers + (int)metadata.GetUInt32OrDefault($"{arch}.nextn_predict_layers", 0);
            gatingFunc = (nl == 47 || nl == 48) && vocabSize == 154880 ? 2u : 1u;
        }
        if (gatingFunc != 1 && gatingFunc != 2)
            throw new InvalidDataException(
                $"{arch}.expert_gating_func={gatingFunc} is not supported (only 1=softmax, 2=sigmoid).");
        bool sigmoid = gatingFunc == 2;
        bool weightsNorm = metadata.GetBoolOrDefault($"{arch}.expert_weights_norm", false);
        float weightsScale = metadata.GetFloat32OrDefault($"{arch}.expert_weights_scale", 1.0f);
        if (weightsScale == 0.0f) weightsScale = 1.0f; // llama.cpp: scale applied only if != 0 && != 1

        return new MoeConfig
        {
            NumExperts = (int)expertCount,
            NumExpertsPerTok = expertUsed,
            MoeIntermediateSize = moeIntermediate,
            // Softmax path: NormTopKProb == expert_weights_norm. Sigmoid path keeps the
            // Nemotron-H convention (NormTopKProb=false, NormalizeExpertWeights carries it).
            NormTopKProb = !sigmoid && weightsNorm,
            SigmoidGating = sigmoid,
            HasSelectionBias = sigmoid, // blk.N.exp_probs_b.bias; a missing tensor loads as zeros
            NormalizeExpertWeights = sigmoid && weightsNorm,
            ExpertWeightsScale = weightsScale,
            SharedExpertIntermediateSize = sharedIntermediate,
            NumSharedExperts = expertShared,
            HasSharedExpertGate = false,  // DeepSeek convention: no per-token sigmoid gate
            DecoderSparseStep = 1,
            MlpOnlyLayers = mlpOnlyLayers,
        };
    }

    /// <summary>
    /// Extracts a <see cref="MoeConfig"/> for Qwen-MoE and Mixtral GGUF checkpoints.
    /// </summary>
    /// <remarks>
    /// Per llama.cpp's GGUF convention: <c>{arch}.expert_count</c> = total routed experts,
    /// <c>{arch}.expert_used_count</c> = top-k, <c>{arch}.expert_feed_forward_length</c> = per-expert
    /// intermediate width, <c>{arch}.expert_shared_count</c> = shared experts (Qwen1.5-MoE),
    /// <c>{arch}.decoder_sparse_step</c> = Qwen3-MoE alternating-layer stride (default 1 = all MoE).
    /// </remarks>
    private static MoeConfig? TryExtractQwenMoeConfig(GgufMetadata metadata, string arch, int numLayers)
    {
        uint expertCount = metadata.GetUInt32OrDefault($"{arch}.expert_count", 0);
        if (expertCount == 0) return null;

        int expertUsed = (int)metadata.GetUInt32($"{arch}.expert_used_count");
        int moeIntermediate = (int)metadata.GetUInt32($"{arch}.expert_feed_forward_length");
        int expertShared = (int)metadata.GetUInt32OrDefault($"{arch}.expert_shared_count", 0);

        // qwen35moe convention: shared-expert count is implicit (1) and only the intermediate
        // width is stored as `expert_shared_feed_forward_length`. Detect this case so we still
        // mark the layer as having a shared branch + sigmoid gate (ffn_gate_inp_shexp.weight).
        int sharedFfl = (int)metadata.GetUInt32OrDefault($"{arch}.expert_shared_feed_forward_length", 0);
        bool sharedFromFfl = expertShared == 0 && sharedFfl > 0;
        bool hasSharedExpertGate = false;
        if (sharedFromFfl)
        {
            expertShared = 1;
            hasSharedExpertGate = true; // qwen35moe always pairs the shared branch with a sigmoid gate.
        }

        // decoder_sparse_step: Qwen3-MoE alternates dense/MoE every N layers (typically 2).
        // Qwen3.6 / Mixtral have all layers as MoE so this key is absent and defaults to 1.
        int decoderSparseStep = (int)metadata.GetUInt32OrDefault($"{arch}.decoder_sparse_step", 1);

        int[]? mlpOnlyLayers = null;
        if (decoderSparseStep > 1)
        {
            // Layers 0, step, 2*step, … are dense; the rest are MoE.
            var denseLayers = new List<int>();
            for (int i = 0; i < numLayers; i += decoderSparseStep)
                denseLayers.Add(i);
            mlpOnlyLayers = denseLayers.ToArray();
        }

        // qwen35moe: per-expert width (sharedFfl), NOT multiplied by count (count is implicit 1).
        // DeepSeek path: count × moeIntermediate (legacy convention, kept for the historic V2/V3 path).
        int? sharedIntermediate = sharedFromFfl
            ? sharedFfl
            : (expertShared > 0 ? moeIntermediate * expertShared : null);

        return new MoeConfig
        {
            NumExperts = (int)expertCount,
            NumExpertsPerTok = expertUsed,
            MoeIntermediateSize = moeIntermediate,
            // llama.cpp: qwen2moe build_moe_ffn(norm_w=false) keeps the raw softmax probabilities; qwen3moe / qwen35moe /
            // mixtral renormalise. (This used to be a hard-coded true for every arch, silently wrong for Qwen1.5/2-MoE.)
            NormTopKProb = string.Equals(arch, "mellum", StringComparison.Ordinal)
                ? MellumRouting(metadata, arch)
                : !string.Equals(arch, "qwen2moe", StringComparison.OrdinalIgnoreCase),
            SharedExpertIntermediateSize = sharedIntermediate,
            NumSharedExperts = expertShared,
            HasSharedExpertGate = hasSharedExpertGate,
            DecoderSparseStep = decoderSparseStep,
            MlpOnlyLayers = mlpOnlyLayers,
        };
    }

    /// <summary>
    /// Mellum routing (llama.cpp mellum.cpp: <c>expert_weights_norm</c> defaults true, <c>expert_gating_func</c> defaults softmax; both read optionally).
    /// Returns the renormalisation flag; refuses a non-softmax gating function instead of running it as softmax.
    /// </summary>
    private static bool MellumRouting(GgufMetadata metadata, string arch)
    {
        uint gating = metadata.GetUInt32OrDefault($"{arch}.expert_gating_func", 1);
        if (gating != 1)
            throw new InvalidDataException($"{arch}.expert_gating_func={gating} is not supported (mellum routes with softmax gating, value 1).");
        return metadata.GetBoolOrDefault($"{arch}.expert_weights_norm", true);
    }

    /// <summary>
    /// Extracts the gpt-oss MoE configuration. Every layer is a routed-MoE
    /// layer (no dense lead, no shared experts). Router gating is
    /// softmax-after-top-k over raw (bias-added) logits; experts use the
    /// clamped <c>swiglu_oai</c> activation; router and expert projections all
    /// carry biases. Per llama.cpp's <c>LLM_ARCH_OPENAI_MOE</c>.
    /// </summary>
    private static MoeConfig ExtractGptOssMoeConfig(GgufMetadata metadata, string arch,
                                                     int denseIntermediate)
    {
        int expertCount = (int)metadata.GetUInt32($"{arch}.expert_count");
        int expertUsed = (int)metadata.GetUInt32($"{arch}.expert_used_count");
        int moeIntermediate = (int)metadata.GetUInt32OrDefault(
            $"{arch}.expert_feed_forward_length", (uint)denseIntermediate);

        return new MoeConfig
        {
            NumExperts = expertCount,
            NumExpertsPerTok = expertUsed,
            MoeIntermediateSize = moeIntermediate,
            SoftmaxAfterTopK = true,
            UseSwiGluOai = true,
            HasExpertBiases = true,
            DecoderSparseStep = 1,
        };
    }

    /// <summary>
    /// Granite-3.x MoE (llama.cpp <c>granite-moe.cpp</c>): every layer routed-MoE, softmax over all experts then
    /// top-k renormalised (<c>norm_w = true</c>), stacked <c>ffn_{gate,up,down}_exps</c>, no shared expert.
    /// A non-zero <c>expert_shared_feed_forward_length</c> (Granite MoE-shared) is NOT implemented and is
    /// rejected rather than silently dropped.
    /// </summary>
    private static MoeConfig ExtractGraniteMoeConfig(GgufMetadata metadata, string arch, int denseIntermediate)
    {
        uint shared = metadata.GetUInt32OrDefault($"{arch}.expert_shared_feed_forward_length", 0);
        if (shared > 0)
            throw new NotSupportedException(
                $"Granite MoE with a shared expert ('{arch}.expert_shared_feed_forward_length' = {shared}) is not implemented: "
                + "its ungated shared FFN branch would be silently dropped. Tracked in https://github.com/jamesburton/dotLLM/issues/764.");
        int expertCount = (int)metadata.GetUInt32($"{arch}.expert_count");
        int expertUsed = (int)metadata.GetUInt32($"{arch}.expert_used_count");
        int moeIntermediate = (int)metadata.GetUInt32OrDefault(
            $"{arch}.expert_feed_forward_length", (uint)denseIntermediate);
        return new MoeConfig
        {
            NumExperts = expertCount,
            NumExpertsPerTok = expertUsed,
            MoeIntermediateSize = moeIntermediate,
            NormTopKProb = true,
            DecoderSparseStep = 1,
        };
    }

    /// <summary>
    /// OLMoE (llama.cpp <c>olmoe.cpp</c>): every layer routed-MoE (64 experts, top-8), softmax over ALL experts then
    /// top-k WITHOUT renormalisation (<c>norm_w = false</c>), no shared expert; <c>feed_forward_length</c> is per expert.
    /// </summary>
    private static MoeConfig ExtractOlmoeMoeConfig(GgufMetadata metadata, string arch, int denseIntermediate)
    {
        int expertCount = (int)metadata.GetUInt32($"{arch}.expert_count");
        int expertUsed = (int)metadata.GetUInt32($"{arch}.expert_used_count");
        int moeIntermediate = (int)metadata.GetUInt32OrDefault(
            $"{arch}.expert_feed_forward_length", (uint)denseIntermediate);
        return new MoeConfig
        {
            NumExperts = expertCount,
            NumExpertsPerTok = expertUsed,
            MoeIntermediateSize = moeIntermediate,
            NormTopKProb = false,
            DecoderSparseStep = 1,
        };
    }

    private static HybridLayerLayout? TryExtractHybridLayout(
        GgufMetadata metadata, string arch, int numLayers, int trailingMtpLayers)
    {
        string kvKey = $"{arch}.attention.head_count_kv";
        string ffKey = $"{arch}.feed_forward_length";

        if (!metadata.TryGetValue(kvKey, out var kvEntry) || kvEntry.Type != GgufValueType.Array) return null;
        if (!metadata.TryGetValue(ffKey, out var ffEntry) || ffEntry.Type != GgufValueType.Array) return null;

        // Both keys are per-layer Int32 arrays in hybrid models (Nemotron-H).
        int[] headCountKv = metadata.GetInt32Array(kvKey);
        int[] feedForwardLength = metadata.GetInt32Array(ffKey);

        // The GGUF per-layer arrays cover block_count = trunk + MTP layers. MTP head
        // layers (nemotron_h_moe.nextn_predict_layers, appended last) carry BOTH a KV
        // head count and a feed-forward length, so they must be trimmed BEFORE the
        // exclusive-kind classification below — llama.cpp does not run them in
        // standard decode, and dotLLM's trunk NumLayers already excludes them.
        int expectedLength = numLayers + trailingMtpLayers;
        if (headCountKv.Length != expectedLength)
            throw new InvalidDataException(
                $"'{kvKey}' array length {headCountKv.Length} does not match block_count {expectedLength}.");
        if (feedForwardLength.Length != expectedLength)
            throw new InvalidDataException(
                $"'{ffKey}' array length {feedForwardLength.Length} does not match block_count {expectedLength}.");
        if (trailingMtpLayers > 0)
        {
            headCountKv = headCountKv[..numLayers];
            feedForwardLength = feedForwardLength[..numLayers];
        }

        var kinds = new HybridLayerKind[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            bool hasAttn = headCountKv[i] > 0;
            bool hasFfn = feedForwardLength[i] > 0;
            kinds[i] = (hasAttn, hasFfn) switch
            {
                (true, false) => HybridLayerKind.Attention,
                (false, true) => HybridLayerKind.Ffn,
                (false, false) => HybridLayerKind.Ssm,
                (true, true) => throw new InvalidDataException(
                    $"Layer {i} has both non-zero head_count_kv and feed_forward_length; hybrid block kinds must be exclusive.")
            };
        }

        return new HybridLayerLayout
        {
            LayerKind = kinds,
            HeadCountKv = headCountKv,
            FeedForwardLength = feedForwardLength,
        };
    }

    /// <summary>
    /// LFM2 layer layout (llama.cpp <c>llama_model_lfm2moe</c>): <c>head_count_kv</c> is a per-layer array whose zero entries
    /// are the short-conv layers (<c>recurrent_layer_arr[il] = n_head_kv(il) == 0</c>); every layer additionally carries an
    /// FFN (dense for the first <c>leading_dense_block_count</c>, MoE after), so <see cref="HybridLayerLayout.FeedForwardLength"/>
    /// only records the dense width for the leading layers.
    /// </summary>
    private static HybridLayerLayout BuildLfm2MoeLayout(GgufMetadata metadata, string arch, int numLayers)
    {
        string kvKey = $"{arch}.attention.head_count_kv";
        int[] kv = metadata.GetInt32Array(kvKey);
        if (kv.Length != numLayers)
            throw new InvalidDataException($"'{kvKey}' array length {kv.Length} does not match block_count {numLayers}.");
        int dense = (int)metadata.GetUInt32OrDefault($"{arch}.leading_dense_block_count", 0);
        int denseFf = (int)metadata.GetUInt32OrDefault($"{arch}.feed_forward_length", 0);
        var kinds = new HybridLayerKind[numLayers];
        var ff = new int[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            kinds[i] = kv[i] > 0 ? HybridLayerKind.Attention : HybridLayerKind.ShortConv;
            ff[i] = i < dense ? denseFf : 0;
        }
        return new HybridLayerLayout { LayerKind = kinds, HeadCountKv = kv, FeedForwardLength = ff };
    }

    /// <summary>
    /// LFM3 layer layout (llama.cpp <c>llama_model_lfm3</c>): like LFM2, <c>head_count_kv</c> zeros are the short-conv layers;
    /// every layer carries the same dense SwiGLU FFN of width <c>feed_forward_length</c> (no MoE).
    /// </summary>
    private static HybridLayerLayout BuildLfm3Layout(GgufMetadata metadata, string arch, int numLayers)
    {
        string kvKey = $"{arch}.attention.head_count_kv";
        int[] kv = metadata.GetInt32Array(kvKey);
        if (kv.Length != numLayers)
            throw new InvalidDataException($"'{kvKey}' array length {kv.Length} does not match block_count {numLayers}.");
        int ffLen = (int)metadata.GetUInt32($"{arch}.feed_forward_length");
        var kinds = new HybridLayerKind[numLayers];
        var ff = new int[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            kinds[i] = kv[i] > 0 ? HybridLayerKind.Attention : HybridLayerKind.ShortConv;
            ff[i] = ffLen;
        }
        return new HybridLayerLayout { LayerKind = kinds, HeadCountKv = kv, FeedForwardLength = ff };
    }

    /// <summary>
    /// LFM3 per-layer sliding window: <c>attention.sliding_window_pattern</c> is a per-layer bool array (true = windowed,
    /// llama.cpp <c>is_swa_impl</c>); windowed layers get <paramref name="window"/>, global and conv layers get null.
    /// </summary>
    private static IReadOnlyList<int?> BuildLfm3PerLayerSlidingWindow(GgufMetadata metadata, string arch, int numLayers, int window)
    {
        bool[] pattern = metadata.GetBoolArray($"{arch}.attention.sliding_window_pattern");
        if (pattern.Length != numLayers)
            throw new InvalidDataException($"'{arch}.attention.sliding_window_pattern' length {pattern.Length} does not match block_count {numLayers}.");
        var r = new int?[numLayers];
        for (int i = 0; i < numLayers; i++) r[i] = pattern[i] ? window : null;
        return r;
    }

    /// <summary>
    /// LFM2-MoE routing (llama.cpp <c>lfm2moe.cpp</c>): <c>build_moe_ffn(..., LLM_FFN_SILU, norm_w=true, expert_weights_scale,
    /// gating_func=expert_gating_func)</c> with the <c>exp_probs_b</c> selection bias; no shared expert; the first
    /// <c>leading_dense_block_count</c> layers use a dense SwiGLU of width <c>feed_forward_length</c>.
    /// </summary>
    private static MoeConfig ExtractLfm2MoeConfig(GgufMetadata metadata, string arch, int denseIntermediate)
    {
        int expertCount = (int)metadata.GetUInt32($"{arch}.expert_count");
        int expertUsed = (int)metadata.GetUInt32($"{arch}.expert_used_count");
        int moeIntermediate = (int)metadata.GetUInt32($"{arch}.expert_feed_forward_length");
        int leadingDense = (int)metadata.GetUInt32OrDefault($"{arch}.leading_dense_block_count", 0);
        uint gating = metadata.GetUInt32OrDefault($"{arch}.expert_gating_func", 0);
        if (gating != 1 && gating != 2)
            throw new InvalidDataException($"{arch}.expert_gating_func={gating} is not supported (only 1=softmax, 2=sigmoid).");
        float scale = metadata.GetFloat32OrDefault($"{arch}.expert_weights_scale", 1.0f);
        if (scale == 0f) scale = 1.0f;
        int[]? mlpOnly = null;
        if (leadingDense > 0)
        {
            mlpOnly = new int[leadingDense];
            for (int i = 0; i < leadingDense; i++) mlpOnly[i] = i;
        }
        bool sigmoid = gating == 2;
        return new MoeConfig
        {
            NumExperts = expertCount,
            NumExpertsPerTok = expertUsed,
            MoeIntermediateSize = moeIntermediate,
            NormTopKProb = !sigmoid,           // norm_w is a hard-coded `true` in lfm2moe.cpp
            SigmoidGating = sigmoid,
            HasSelectionBias = sigmoid,
            NormalizeExpertWeights = sigmoid,
            ExpertWeightsScale = scale,
            SharedExpertIntermediateSize = null,
            NumSharedExperts = 0,
            HasSharedExpertGate = false,
            DecoderSparseStep = 1,
            MlpOnlyLayers = mlpOnly,
        };
    }

    private static MambaSsmConfig? TryExtractSsmConfig(GgufMetadata metadata, string arch)
    {
        string innerKey = $"{arch}.ssm.inner_size";
        if (!metadata.ContainsKey(innerKey)) return null;

        int dConv = (int)metadata.GetUInt32($"{arch}.ssm.conv_kernel");
        int dInner = (int)metadata.GetUInt32(innerKey);
        int dState = (int)metadata.GetUInt32($"{arch}.ssm.state_size");
        int nGroup = (int)metadata.GetUInt32OrDefault($"{arch}.ssm.group_count", 1);
        int nHead = (int)metadata.GetUInt32($"{arch}.ssm.time_step_rank");

        if (dInner % nHead != 0)
            throw new InvalidDataException(
                $"SSM inner_size {dInner} not divisible by time_step_rank {nHead}.");
        if (dInner % nGroup != 0)
            throw new InvalidDataException(
                $"SSM inner_size {dInner} not divisible by group_count {nGroup}.");
        if (nHead % nGroup != 0)
            throw new InvalidDataException(
                $"SSM time_step_rank {nHead} not divisible by group_count {nGroup}.");

        return new MambaSsmConfig(dConv, dInner, dState, nGroup, nHead);
    }

    /// <summary>
    /// Extracts a <see cref="GatedDeltaNetConfig"/> from Qwen3MoeHybrid GGUF metadata.
    /// Returns null if the defining key (<c>{arch}.ssm.inner_size</c>) is absent.
    /// </summary>
    /// <remarks>
    /// Key mapping (confirmed from llama.cpp <c>src/llama.cpp</c> qwen35moe case):
    /// <list type="bullet">
    ///   <item><c>{arch}.full_attention_interval</c> → <see cref="GatedDeltaNetConfig.FullAttnInterval"/></item>
    ///   <item><c>{arch}.ssm.inner_size</c>          → <see cref="GatedDeltaNetConfig.DInner"/></item>
    ///   <item><c>{arch}.ssm.state_size</c>           → <see cref="GatedDeltaNetConfig.DState"/> (= head_k_dim = head_v_dim)</item>
    ///   <item><c>{arch}.ssm.time_step_rank</c>       → <see cref="GatedDeltaNetConfig.NVHead"/> (num_v_heads)</item>
    ///   <item><c>{arch}.ssm.group_count</c>          → <see cref="GatedDeltaNetConfig.NKHead"/> (num_k_heads)</item>
    ///   <item><c>{arch}.ssm.conv_kernel</c>          → <see cref="GatedDeltaNetConfig.DConv"/></item>
    /// </list>
    /// </remarks>
    private static GatedDeltaNetConfig? TryExtractGdnConfig(GgufMetadata metadata, string arch)
    {
        string innerKey = $"{arch}.ssm.inner_size";
        if (!metadata.ContainsKey(innerKey)) return null;

        int fullAttnInterval = (int)metadata.GetUInt32OrDefault($"{arch}.full_attention_interval", 4);
        int dInner = (int)metadata.GetUInt32(innerKey);
        int dState = (int)metadata.GetUInt32($"{arch}.ssm.state_size");
        int nVHead = (int)metadata.GetUInt32($"{arch}.ssm.time_step_rank");
        int nKHead = (int)metadata.GetUInt32OrDefault($"{arch}.ssm.group_count", 1);
        int dConv = (int)metadata.GetUInt32($"{arch}.ssm.conv_kernel");

        if (nVHead <= 0)
            throw new InvalidDataException(
                $"GDN config requires '{arch}.ssm.time_step_rank' (num_v_heads) > 0; got {nVHead}.");
        if (nVHead % nKHead != 0)
            throw new InvalidDataException(
                $"GDN time_step_rank (nVHead={nVHead}) must be divisible by group_count (nKHead={nKHead}).");

        return new GatedDeltaNetConfig(fullAttnInterval, nVHead, nKHead, dState, dInner, dConv);
    }

    /// <summary>
    /// Constructs a <see cref="HybridLayerLayout"/> for Qwen3MoeHybrid models using
    /// the <paramref name="fullAttnInterval"/> formula rather than per-layer GGUF arrays.
    /// Layer <c>i</c> (0-based) is full attention when <c>(i+1) % fullAttnInterval == 0</c>;
    /// all other layers are <see cref="HybridLayerKind.GatedDeltaNet"/>.
    /// All layers carry a MoE FFN tracked separately via <see cref="ModelConfig.Moe"/>,
    /// so <c>FeedForwardLength</c> is zeroed throughout.
    /// </summary>
    private static HybridLayerLayout BuildQwen3MoeHybridLayout(
        int numLayers, int fullAttnInterval, int numKvHeads)
    {
        var kinds = new HybridLayerKind[numLayers];
        var headCountKv = new int[numLayers];
        var feedForwardLength = new int[numLayers]; // all zero — MoE tracked via ModelConfig.Moe

        for (int i = 0; i < numLayers; i++)
        {
            bool isFullAttn = (i + 1) % fullAttnInterval == 0;
            kinds[i] = isFullAttn ? HybridLayerKind.Attention : HybridLayerKind.GatedDeltaNet;
            headCountKv[i] = isFullAttn ? numKvHeads : 0;
        }

        return new HybridLayerLayout
        {
            LayerKind = kinds,
            HeadCountKv = headCountKv,
            FeedForwardLength = feedForwardLength,
        };
    }

    /// <summary>
    /// <c>{arch}.attention.recurrent_layers</c> (a per-layer bool array; Clover writes it next to <c>full_attention_interval</c>) wins over
    /// the interval in llama.cpp (<c>clover-moe.cpp load_arch_hparams</c>). The host derives the layout from the interval, so a file
    /// whose array disagrees is refused rather than run with the wrong layer kinds.
    /// </summary>
    private static void ValidateRecurrentLayers(GgufMetadata metadata, string arch, HybridLayerLayout layout)
    {
        string key = $"{arch}.attention.recurrent_layers";
        if (!metadata.ContainsKey(key))
            return;
        bool[] recurrent = metadata.GetBoolArray(key);
        int n = layout.LayerKind.Length;
        if (recurrent.Length < n)
            throw new InvalidDataException($"'{key}' has {recurrent.Length} entries; the trunk has {n} layers.");
        for (int i = 0; i < n; i++)
        {
            bool expected = layout.LayerKind[i] == HybridLayerKind.GatedDeltaNet;
            if (recurrent[i] != expected)
                throw new NotSupportedException(
                    $"'{key}'[{i}] = {recurrent[i]} disagrees with full_attention_interval (layer {i} is "
                    + $"{layout.LayerKind[i]}); a non-periodic GDN / attention pattern is not supported by the Qwen3MoeHybrid host.");
        }
    }

    /// <summary>
    /// Clover (<c>clover_moe</c>, #1794) block-diffusion metadata. None of it is read by the causal forward; it is carried for the
    /// bidirectional-preview / block-diffusion / draft-self stages.
    /// </summary>
    private static CloverConfig BuildCloverConfig(GgufMetadata metadata, string arch) => new()
    {
        BlockSize = (int)metadata.GetUInt32OrDefault($"{arch}.block_size", 32),
        MaskTokenId = metadata.TryGetValue("tokenizer.ggml.mask_token_id", out _)
            ? (int)metadata.GetUInt32OrDefault("tokenizer.ggml.mask_token_id", uint.MaxValue)
            : -1,
        MoeBlockCoresetEnabled = metadata.GetBoolOrDefault($"{arch}.moe_block_coreset_enabled", false),
        MoeBlockCoresetTopP = metadata.GetFloat32OrDefault($"{arch}.moe_block_coreset_top_p", 0.9f),
        PadTokenId = metadata.TryGetValue("tokenizer.ggml.padding_token_id", out _)
            ? (int)metadata.GetUInt32OrDefault("tokenizer.ggml.padding_token_id", uint.MaxValue)
            : -1,
    };

    private static int MaxNonZero(int[] values, int fallback)
    {
        int max = 0;
        foreach (int v in values) if (v > max) max = v;
        return max > 0 ? max : fallback;
    }

    /// <summary>
    /// GLM-4.5 MoE routing (llama.cpp <c>glm4-moe.cpp</c>): <c>build_moe_ffn(..., LLM_FFN_SILU, expert_weights_norm, expert_weights_scale,
    /// expert_gating_func)</c> with the <c>exp_probs_b</c> selection bias, plus an ungated shared expert (<c>expert_shared_count</c> copies of
    /// <c>expert_feed_forward_length</c> fused into one SwiGLU of width <c>moe * shared</c>, tensors <c>ffn_{gate,up,down}_shexp</c>); the first
    /// <c>leading_dense_block_count</c> layers use a dense SwiGLU of width <c>feed_forward_length</c>. llama.cpp defaults an absent/NONE gating
    /// function to sigmoid for this arch; <c>expert_weights_norm</c> and <c>expert_weights_scale</c> are optional there (norm false, scale 1).
    /// </summary>
    private static MoeConfig ExtractGlm4MoeConfig(GgufMetadata metadata, string arch, int denseIntermediate)
    {
        // Required (llama.cpp asserts n_expert > 0 and n_expert_used > 0 for GLM4_MOE).
        int expertCount = (int)metadata.GetUInt32($"{arch}.expert_count");
        int expertUsed = (int)metadata.GetUInt32($"{arch}.expert_used_count");
        if (expertCount <= 0 || expertUsed <= 0 || expertUsed > expertCount)
            throw new InvalidDataException(
                $"{arch}: expert_count={expertCount}, expert_used_count={expertUsed} is invalid (need 0 < used <= count).");
        int expertShared = (int)metadata.GetUInt32($"{arch}.expert_shared_count");
        int moeIntermediate = (int)metadata.GetUInt32OrDefault($"{arch}.expert_feed_forward_length", 0);
        if (moeIntermediate <= 0)
            moeIntermediate = denseIntermediate / expertUsed; // llama.cpp: n_ff_exp ? n_ff_exp : n_ff / n_expert_used
        int leadingDense = (int)metadata.GetUInt32OrDefault($"{arch}.leading_dense_block_count", 0);
        uint gating = metadata.GetUInt32OrDefault($"{arch}.expert_gating_func", 0);
        if (gating == 0) gating = 2; // llama.cpp: NONE -> SIGMOID for GLM4_MOE
        if (gating != 1 && gating != 2)
            throw new InvalidDataException($"{arch}.expert_gating_func={gating} is not supported (only 1=softmax, 2=sigmoid).");
        bool sigmoid = gating == 2;
        bool weightsNorm = metadata.GetBoolOrDefault($"{arch}.expert_weights_norm", false);
        float scale = metadata.GetFloat32OrDefault($"{arch}.expert_weights_scale", 1.0f);
        if (scale == 0f) scale = 1.0f;
        int[]? mlpOnly = null;
        if (leadingDense > 0)
        {
            mlpOnly = new int[leadingDense];
            for (int i = 0; i < leadingDense; i++) mlpOnly[i] = i;
        }
        return new MoeConfig
        {
            NumExperts = expertCount,
            NumExpertsPerTok = expertUsed,
            MoeIntermediateSize = moeIntermediate,
            NormTopKProb = !sigmoid && weightsNorm,
            SigmoidGating = sigmoid,
            HasSelectionBias = sigmoid,            // blk.N.exp_probs_b.bias (required by llama.cpp on every MoE block)
            NormalizeExpertWeights = sigmoid && weightsNorm,
            ExpertWeightsScale = scale,
            SharedExpertIntermediateSize = expertShared > 0 ? moeIntermediate * expertShared : null,
            NumSharedExperts = expertShared,
            HasSharedExpertGate = false,           // glm4-moe.cpp: ffn_{up,gate,down}_shexp only, no ffn_gate_inp_shexp
            DecoderSparseStep = 1,
            MlpOnlyLayers = mlpOnly,
        };
    }

    private static Architecture ParseArchitecture(string archString)
    {
        return archString.ToLowerInvariant() switch
        {
            "llama" => Architecture.Llama,
            // LLaDA is a Llama-backbone masked-diffusion LLM (same transformer; the
            // diffusion behaviour comes from the decode loop, not the weights). Its
            // GGUFs declare general.architecture = "llada" and store hyperparameters
            // under "llada.*" — read via the dynamic arch-prefix path, so mapping to
            // the Llama transformer is sufficient.
            "llada" => Architecture.Llama,
            "mistral" or "mistral3" => Architecture.Mistral,
            "phi" or "phi2" or "phi3" => Architecture.Phi,
            "qwen" or "qwen2" or "qwen3" => Architecture.Qwen,
            // Qwen dense MoE variants: Qwen1.5-MoE, Qwen2-MoE, Qwen3-MoE.
            "qwen2moe" or "qwen3moe" or "qwenmoe" => Architecture.QwenMoe,
            // JetBrains Mellum 2.1 (#2504): Qwen3-MoE trunk with a 3 SWA : 1 full layer split and YaRN on the full layers only.
            "mellum" => Architecture.Mellum,
            // Qwen3.6-35B-A3B: Gated DeltaNet hybrid — NOT a plain Qwen-MoE transformer.
            "qwen35moe" => Architecture.Qwen3MoeHybrid,
            // DiffuSpace Clover-35B-A3B (#1794): a block-diffusion fine-tune of Qwen3.6-35B-A3B. Its causal forward is the qwen35moe
            // graph unchanged (llama.cpp PR #31306 src/models/clover-moe.cpp), so it rides the Qwen3MoeHybrid host and keeps every
            // arch-keyed path; the diffusion metadata goes to ModelConfig.Clover (see BuildCloverConfig).
            "clover_moe" => Architecture.Qwen3MoeHybrid,
            // Qwen3.8-Flash-Next (llama.cpp LLM_ARCH_QWEN4EXP): GDN/QSA hybrid + 512-expert MoE + 4-stream gated residual +
            // n-gram embedding + optional MTP block. Config/metadata only; no forward pass yet (#814 / #815).
            "qwen4exp" => Architecture.Qwen4Exp,
            // Dense Qwen3.5 hybrid (no MoE suffix) — same GDN/attention alternation as
            // qwen35moe, dense SwiGLU FFN instead of sparse MoE. First seen in PrismML's
            // Bonsai-27B (distilled from Qwen/Qwen3.6-27B).
            "qwen35" => Architecture.Qwen3HybridDense,
            "mixtral" => Architecture.Mixtral,
#pragma warning disable CS0618 // Preserve legacy GGUF metadata mapping for compatibility diagnostics.
            // Pre-V2 DeepSeek (legacy placeholder — never actually loaded by us).
            "deepseek" => Architecture.DeepSeek,
#pragma warning restore CS0618
            // V2 / V2-Lite — MLA + MoE per <c>convert_hf_to_gguf.py</c>'s
            // <c>DeepseekV2Model</c>. Distinct from V3 only in routing details.
            "deepseek2" => Architecture.DeepSeekV2,
            // V3 / V3-MoE — MLA + sigmoid-gated routing + group-norm experts.
            "deepseek3" => Architecture.DeepSeekV3,
            // Zhipu GLM-4.5 MoE (Air / REAP / 355B): plain GQA + sigmoid-bias MoE, NOT the MLA deepseek2 GLM-4.7-Flash (#1598).
            "glm4moe" => Architecture.Glm4Moe,
            // ricursiveAI Ripple-65B (#1643): community llama.cpp ports + PR #31692.
            "ricursive" => Architecture.Ricursive,
            // Meta Muse Glimmer 1.5 (llama.cpp `muse-glimmer`, #2405).
            "muse-glimmer" => Architecture.MuseGlimmer,
            // Mistral 5 Nano (llama.cpp `nemochonk`, #2466).
            "nemochonk" => Architecture.NemoChonk,
            // OVHcloud Olala-v1.0-mini-7A1B (OVH llama.cpp fork `olala`): Mamba-3 MIMO + differential TPA + latent MoE (#1970).
            "olala" => Architecture.Olala,
            // Thinking Machines Inkling-2-Mini (llama.cpp `inkling2_loop`; plain `inkling2` is the same graph without the loop) (#2026).
            "inkling2" or "inkling2_loop" => Architecture.Inkling2,
            "lfm2moe" => Architecture.Lfm2Moe,
            "lfm3" => Architecture.Lfm3,
            "nemotron_h" => Architecture.NemotronH,
            // Nemotron-H hybrid stack + DeepSeek-V3-style MoE + optional MTP head
            // (Nemotron 3.5 Lightning). Distinct llama.cpp arch from nemotron_h.
            "nemotron_h_moe" => Architecture.NemotronHMoe,
            // Gemma 4 MoE text tower (llama.cpp `gemma4` arch). Dual head-dim /
            // dual KV-head / dual-RoPE-per-attention-type + MoE experts. See
            // BuildGemma4Config for the full GGUF → ModelConfig mapping.
            "gemma4" => Architecture.Gemma4,
            // DiffusionGemma — the Gemma 4 MoE tower run as a masked-canvas block
            // diffusion model. Same `gemma4` backbone; the `diffusion-gemma` GGUF
            // adds `diffusion.canvas_length` + a `<mask>` token, which
            // BuildGemma4Config turns into a non-null DiffusionConfig.
            "diffusion-gemma" or "diffusion_gemma" => Architecture.DiffusionGemma,
            "bitnet" or "bitnet-b1.58" or "bitnet-25" => Architecture.BitNet,
            // OpenAI gpt-oss (llama.cpp LLM_ARCH_OPENAI_MOE).
            "gpt-oss" => Architecture.GptOss,
            // Xiaomi MiMo-V2 (llama.cpp LLM_ARCH_MIMO2): GQA + sinks/SWA mix + K!=V head dim + sigmoid-bias MoE.
            "mimo2" => Architecture.MiMoV2,
            // Recursive Flint (llama.cpp LLM_ARCH_FLINT): sinks on every layer, SWA/full mix with NoPE full layers, sigmoid MoE + shared expert.
            "flint" => Architecture.Flint,
            // Gemma 1 / CodeGemma (llama.cpp LLM_ARCH_GEMMA) and Gemma 2 (LLM_ARCH_GEMMA2).
            "gemma" => Architecture.Gemma,
            "gemma2" => Architecture.Gemma2,
            // Gemma 3 text tower (llama.cpp LLM_ARCH_GEMMA3): QK-norm, dual RoPE, 5:1 local/global.
            "gemma3" => Architecture.Gemma3,
            // EmbeddingGemma (llama.cpp LLM_ARCH_GEMMA_EMBEDDING): the Gemma 3 tower, bidirectional, + dense heads (#1399).
            "gemma-embedding" => Architecture.GemmaEmbedding,
            // IBM Granite (llama.cpp LLM_ARCH_GRANITE / LLM_ARCH_GRANITE_MOE): Llama/Mixtral shape + 4 scalars.
            "granite" => Architecture.Granite,
            "granitemoe" => Architecture.GraniteMoe,
            // SmolLM3 (llama.cpp LLM_ARCH_SMOLLM3): Llama graph + NoPE every 4th layer.
            "smollm3" => Architecture.SmolLM3,
            // OLMoE (LLM_ARCH_OLMOE) reuses the Qwen-MoE tensor layout; mapped to QwenMoe exactly as the HF path does
            // (full-width QK-norm, softmax gating WITHOUT top-k renormalisation).
            "olmoe" => Architecture.QwenMoe,
            // OLMo 2 (LLM_ARCH_OLMO2): post-norm-only residual layout. OLMo 3 shares the arch string.
            "olmo2" => Architecture.Olmo2,
            // BERT-class embedding encoders (#739).
            "bert" => Architecture.Bert,
            "nomic-bert" => Architecture.NomicBert,
            "nomic-bert-moe" => Architecture.NomicBertMoe,
            // Gemma 4 MTP drafter (issue #959): standalone 4-layer mini-transformer
            // that cross-attends into the trunk's KV-cache.
            "gemma4-assistant" or "gemma4_assistant" => Architecture.Gemma4Assistant,
            _ => throw new InvalidDataException($"Unsupported GGUF architecture: '{archString}'.")
        };
    }

    /// <summary>
    /// Builds a <see cref="ModelConfig"/> from a llama.cpp <c>mimo2</c> GGUF (conversion/mimo.py, src/models/mimo2.cpp).
    /// </summary>
    /// <remarks>
    /// <list type="bullet">
    /// <item><c>block_count</c> includes the trailing <c>nextn_predict_layers</c> (3) MTP blocks (the converter writes
    ///   <c>num_hidden_layers + 3</c>, and every per-layer array has that many entries); the trunk is the first
    ///   <c>block_count - nextn_predict_layers</c> blocks.</item>
    /// <item><c>head_count_kv</c> is a per-layer array (global 4, SWA 8) and <c>sliding_window_pattern</c> a per-layer 0/1 array
    ///   (1 = sliding-window layer). Sliding values map onto <see cref="ModelConfig.NumKvHeads"/> /
    ///   <see cref="ModelConfig.RoPEConfig"/>, global onto <see cref="ModelConfig.NumGlobalKvHeads"/> /
    ///   <see cref="ModelConfig.GlobalRoPEConfig"/> (the Gemma-4 mechanism).</item>
    /// <item><c>attention.key_length</c> is the Q/K head dim (192), <c>attention.value_length</c> the V head dim (128);
    ///   <c>rope.dimension_count</c> (64) is the rotated span of EVERY layer (NEOX); theta is <c>rope.freq_base</c> (global)
    ///   and <c>rope.freq_base_swa</c> (sliding).</item>
    /// <item>MoE: sigmoid scoring + <c>exp_probs_b</c> selection bias, renormalised top-k weights, no shared expert; layer 0
    ///   is dense (HF <c>moe_layer_freq[0] = 0</c>; the GGUF does not record it, the loader keys off the presence of the
    ///   <c>ffn_gate_exps</c> tensor and <see cref="MoeConfig.MlpOnlyLayers"/> carries the same default for consumers that
    ///   only see the config).</item>
    /// </list>
    /// <para><b>Flint</b> (llama.cpp <c>flint</c>, src/models/flint.cpp) reuses this layout with: sinks on every layer (loaded by
    /// tensor presence), <c>attention.rope_pattern</c> (per-layer bool, false = NoPE) mapped onto
    /// <see cref="ModelConfig.NoRopeLayers"/>, two leading dense layers, and one ungated shared expert of width
    /// <c>expert_shared_feed_forward_length</c> (<c>expert_shared_count</c> is that width over the expert width, not a count of
    /// separate experts).</para>
    /// </remarks>
    /// <param name="metadata">GGUF metadata.</param>
    /// <param name="arch">Lower-case architecture key prefix.</param>
    /// <param name="architecture">Either <see cref="Architecture.MiMoV2"/> or <see cref="Architecture.Flint"/>.</param>
    /// <returns>The model configuration.</returns>
    private static ModelConfig BuildMiMoV2Config(GgufMetadata metadata, string arch, Architecture architecture)
    {
        int hiddenSize = (int)metadata.GetUInt32($"{arch}.embedding_length");
        int blockCount = (int)metadata.GetUInt32($"{arch}.block_count");
        int nextn = (int)metadata.GetUInt32OrDefault($"{arch}.nextn_predict_layers", 0);
        if (nextn < 0 || nextn >= blockCount)
            throw new InvalidDataException($"{arch}.nextn_predict_layers = {nextn} must be in [0, block_count {blockCount}).");
        int numLayers = blockCount - nextn;
        int numAttentionHeads = (int)metadata.GetUInt32($"{arch}.attention.head_count");
        int maxSeqLen = (int)metadata.GetUInt32OrDefault($"{arch}.context_length", 2048);
        float normEps = metadata.GetFloat32OrDefault($"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
        int vocabSize = ResolveVocabSize(metadata, arch);
        int denseIntermediate = (int)metadata.GetUInt32OrDefault($"{arch}.feed_forward_length", 0);

        int headDim = (int)metadata.GetUInt32($"{arch}.attention.key_length");
        int valueDim = (int)metadata.GetUInt32OrDefault($"{arch}.attention.value_length", (uint)headDim);
        int ropeDim = (int)metadata.GetUInt32OrDefault($"{arch}.rope.dimension_count", (uint)headDim);
        if (ropeDim <= 0 || (ropeDim & 1) != 0 || ropeDim > headDim)
            throw new InvalidDataException($"{arch}.rope.dimension_count = {ropeDim} must be a positive even number <= key_length {headDim}.");

        int window = (int)metadata.GetUInt32($"{arch}.attention.sliding_window");
        int[] pattern = GetIntArrayOrEmpty(metadata, $"{arch}.attention.sliding_window_pattern");
        if (pattern.Length < numLayers)
            throw new InvalidDataException(
                $"{arch}.attention.sliding_window_pattern has {pattern.Length} entries; need at least {numLayers} (one per trunk layer).");
        var perLayerSliding = new int?[numLayers];
        for (int i = 0; i < numLayers; i++)
            perLayerSliding[i] = pattern[i] != 0 ? window : (int?)null;

        int[] kvArray = GetIntArrayOrEmpty(metadata, $"{arch}.attention.head_count_kv");
        int slidingKv = 0, globalKv = 0;
        if (kvArray.Length == 0)
        {
            slidingKv = globalKv = (int)metadata.GetUInt32($"{arch}.attention.head_count_kv");
        }
        else
        {
            if (kvArray.Length < numLayers)
                throw new InvalidDataException(
                    $"{arch}.attention.head_count_kv has {kvArray.Length} entries; need at least {numLayers}.");
            for (int i = 0; i < numLayers; i++)
            {
                bool sliding = perLayerSliding[i] is not null;
                int seen = sliding ? slidingKv : globalKv;
                if (seen == 0)
                {
                    if (sliding) slidingKv = kvArray[i]; else globalKv = kvArray[i];
                }
                else if (seen != kvArray[i])
                {
                    throw new InvalidDataException(
                        $"{arch}.attention.head_count_kv is not uniform within the {(sliding ? "sliding" : "global")} layers (layer {i}: {kvArray[i]} vs {seen}).");
                }
            }
            if (slidingKv == 0) slidingKv = globalKv;   // no sliding layer at all
            if (globalKv == 0) globalKv = slidingKv;    // no global layer at all
        }

        float globalTheta = metadata.GetFloat32OrDefault($"{arch}.rope.freq_base", 10000.0f);
        float slidingTheta = metadata.GetFloat32OrDefault($"{arch}.rope.freq_base_swa", globalTheta);
        var slidingRope = new RoPEConfig(Theta: slidingTheta, DimensionCount: ropeDim, Type: RoPEType.NeoX);
        var globalRope = new RoPEConfig(Theta: globalTheta, DimensionCount: ropeDim, Type: RoPEType.NeoX);

        // Sigmoid + selection bias + renormalised top-k, no shared expert.
        int expertCount = (int)metadata.GetUInt32($"{arch}.expert_count");
        int expertUsed = (int)metadata.GetUInt32($"{arch}.expert_used_count");
        int moeIntermediate = (int)metadata.GetUInt32($"{arch}.expert_feed_forward_length");
        uint gating = metadata.GetUInt32OrDefault($"{arch}.expert_gating_func", 2);
        if (gating != 2)
            throw new InvalidDataException($"{arch}.expert_gating_func = {gating} is not supported ({arch} routes with sigmoid = 2).");
        float weightsScale = metadata.GetFloat32OrDefault($"{arch}.expert_weights_scale", 1.0f);
        if (weightsScale == 0.0f) weightsScale = 1.0f;
        int leadingDense = (int)metadata.GetUInt32OrDefault($"{arch}.leading_dense_block_count", 1);
        var mlpOnly = new int[Math.Max(0, Math.Min(leadingDense, numLayers))];
        for (int i = 0; i < mlpOnly.Length; i++) mlpOnly[i] = i;

        // Shared expert (Flint): one fused, ungated SwiGLU MLP; mimo2 has none.
        int sharedCount = (int)metadata.GetUInt32OrDefault($"{arch}.expert_shared_count", 0);
        int sharedWidth = sharedCount > 0
            ? (int)metadata.GetUInt32OrDefault($"{arch}.expert_shared_feed_forward_length", (uint)(moeIntermediate * sharedCount))
            : 0;

        // attention.rope_pattern (Flint): true = apply RoPE, false = NoPE.
        int[] ropePattern = GetIntArrayOrEmpty(metadata, $"{arch}.attention.rope_pattern");
        List<int>? noRope = null;
        for (int i = 0; i < Math.Min(ropePattern.Length, numLayers); i++)
        {
            if (ropePattern[i] == 0)
                (noRope ??= new List<int>()).Add(i);
        }

        // A global RoPE table only matters when some full-attention layer still rotates.
        bool anyRopedGlobal = false;
        for (int i = 0; i < numLayers && !anyRopedGlobal; i++)
            anyRopedGlobal = perLayerSliding[i] is null && (noRope is null || !noRope.Contains(i));

        var moe = new MoeConfig
        {
            NumExperts = expertCount,
            NumExpertsPerTok = expertUsed,
            MoeIntermediateSize = moeIntermediate,
            NormTopKProb = false,
            SigmoidGating = true,
            HasSelectionBias = true,   // exp_probs_b; a missing tensor loads as "no bias" (Flint ships none)
            NormalizeExpertWeights = metadata.GetBoolOrDefault($"{arch}.expert_weights_norm", true),
            ExpertWeightsScale = weightsScale,
            DecoderSparseStep = 1,
            MlpOnlyLayers = mlpOnly.Length > 0 ? mlpOnly : null,
            SharedExpertIntermediateSize = sharedWidth > 0 ? sharedWidth : null,
            NumSharedExperts = sharedWidth > 0 ? 1 : 0,
            HasSharedExpertGate = false,
        };

        string? chatTemplate = metadata.GetStringOrDefault("tokenizer.chat_template", null!);
        if (string.IsNullOrEmpty(chatTemplate)) chatTemplate = null;

        float valueScale = metadata.GetFloat32OrDefault($"{arch}.attention.value_scale", 1.0f);

        return new ModelConfig
        {
            Architecture = architecture,
            VocabSize = vocabSize,
            HiddenSize = hiddenSize,
            IntermediateSize = denseIntermediate,
            NumLayers = numLayers,
            NextnPredictLayers = nextn,
            NumAttentionHeads = numAttentionHeads,
            NumKvHeads = slidingKv,
            NumGlobalKvHeads = globalKv != slidingKv ? globalKv : null,
            HeadDim = headDim,
            ValueHeadDim = valueDim != headDim ? valueDim : null,
            AttentionValueScale = valueScale != 1.0f && valueScale > 0f ? valueScale : null,
            MaxSequenceLength = maxSeqLen,
            AttentionType = AttentionType.GQA,
            PositionEncodingType = PositionEncodingType.RoPE,
            RoPEConfig = slidingRope,
            GlobalRoPEConfig = anyRopedGlobal ? globalRope : null,
            NoRopeLayers = noRope,
            NormEpsilon = normEps,
            SlidingWindowSize = window,
            PerLayerSlidingWindow = perLayerSliding,
            Moe = moe,
            ChatTemplate = chatTemplate,
        };
    }

    /// <summary>
    /// Builds a Gemma-4 MoE <see cref="ModelConfig"/> from a llama.cpp
    /// <c>gemma4</c> / <c>diffusion-gemma</c> GGUF. This is the GGUF counterpart
    /// of <see cref="DotLLM.Models.SafeTensors.DiffusionGemmaConfigExtractor"/>
    /// and produces an identically-shaped config (dual head dim, dual KV-head
    /// count, dual RoPE per attention type, MoE experts, soft-cap, embedding
    /// scale, per-layer sliding-window pattern).
    /// </summary>
    /// <remarks>
    /// <para><b>Per-layer arrays.</b> Unlike Gemma 3, the gemma4 GGUF stores
    /// <c>attention.head_count_kv</c> as a per-layer Int32 array (e.g.
    /// <c>[8,8,8,8,8,2, …]</c>) and <c>attention.sliding_window_pattern</c> as a
    /// per-layer 0/1 array (<c>1</c> = sliding/local layer, <c>0</c> = full/global
    /// layer). The two arrays are correlated: sliding layers carry the larger KV
    /// count (<c>num_key_value_heads</c>, e.g. 8) and the SWA head dim / local RoPE;
    /// full layers carry the smaller KV count (<c>num_global_key_value_heads</c>,
    /// e.g. 2) and the global head dim / global RoPE. The sliding values land on
    /// <see cref="ModelConfig.NumKvHeads"/>/<see cref="ModelConfig.HeadDim"/>/
    /// <see cref="ModelConfig.RoPEConfig"/>; the full values on
    /// <see cref="ModelConfig.NumGlobalKvHeads"/>/<see cref="ModelConfig.GlobalHeadDim"/>/
    /// <see cref="ModelConfig.GlobalRoPEConfig"/>.</para>
    /// <para><b>Partial rotary.</b> llama.cpp bakes the partial-rotary factor into
    /// <c>rope.dimension_count(_swa)</c> directly (it stores the actual rotated
    /// dim, not a fraction). We therefore set the RoPE <c>DimensionCount</c> from
    /// those keys and leave <see cref="ModelConfig.PartialRotaryFactor"/> null — the
    /// forward path uses <c>DimensionCount</c> as the rotated span when the factor
    /// is null, which is exactly the GGUF representation.</para>
    /// <para><b>PLE / shared KV (dense E2B/E4B).</b> The dense text-tower GGUFs
    /// (<c>unsloth/gemma-4-E4B-it</c>) report
    /// <c>embedding_length_per_layer_input &gt; 0</c> and ship the Gemma-3n-style
    /// <c>per_layer_*</c> PLE tensors, plus <c>attention.shared_kv_layers</c>
    /// (trailing layers reuse an earlier layer's KV) and a <c>rope_freqs</c>
    /// proportional-rope factor tensor for the full-attention layers — all wired
    /// below. The MoE 26B GGUFs report 0 / omit these and are unaffected.</para>
    /// <para><b>AltUp / Laurel / activation sparsity.</b> Gemma-3n-only components
    /// that Gemma 4 dropped: no released <c>gemma4</c> GGUF carries
    /// <c>altup_*</c>/<c>laurel_*</c> tensors and llama.cpp's <c>gemma4.cpp</c>
    /// graph has no gaussian-topk sparsity, so none are wired here.</para>
    /// </remarks>
    private static ModelConfig BuildGemma4Config(GgufMetadata metadata, string arch, Architecture architecture)
    {
        int hiddenSize = (int)metadata.GetUInt32($"{arch}.embedding_length");
        int numLayers = (int)metadata.GetUInt32($"{arch}.block_count");
        int numAttentionHeads = (int)metadata.GetUInt32($"{arch}.attention.head_count");
        int maxSeqLen = (int)metadata.GetUInt32OrDefault($"{arch}.context_length", 2048);
        float normEps = metadata.GetFloat32OrDefault($"{arch}.attention.layer_norm_rms_epsilon", 1e-6f);
        int vocabSize = ResolveVocabSize(metadata, arch);

        // Dense FFN width (the non-expert ffn_up/gate/down on every layer — Gemma 4
        // keeps a dense MLP alongside the routed experts). Stored under
        // feed_forward_length; expert width is separate (expert_feed_forward_length).
        // E2B stores feed_forward_length as a PER-LAYER array (6144 for the first
        // 15 layers, 12288 for the 20 shared-KV layers: HF use_double_wide_mlp);
        // E4B and the 26B store a scalar. IntermediateSize is the WIDEST layer so
        // every shared scratch buffer sized from it fits; each layer's actual
        // width is the dimension of its own gate/up/down weights.
        int intermediateSize = (int)metadata.GetUInt32OrDefault($"{arch}.feed_forward_length", 0);
        if (intermediateSize == 0)
        {
            foreach (int w in GetIntArrayOrEmpty(metadata, $"{arch}.feed_forward_length"))
                intermediateSize = Math.Max(intermediateSize, w);
        }

        // Sliding-window pattern: per-layer 1 (sliding/local) / 0 (full/global).
        int slidingWindow = (int)metadata.GetUInt32OrDefault($"{arch}.attention.sliding_window", 1024);
        if (slidingWindow <= 0) slidingWindow = 1024;
        int[] swPattern = GetIntArrayOrEmpty(metadata, $"{arch}.attention.sliding_window_pattern");
        var perLayerSliding = new int?[numLayers];
        for (int i = 0; i < numLayers; i++)
        {
            bool isSliding = i < swPattern.Length ? swPattern[i] != 0 : false;
            perLayerSliding[i] = isSliding ? slidingWindow : (int?)null;
        }

        // Per-layer KV-head array → (sliding count, full count). When a layer is
        // sliding its entry is the local KV count; full layers carry the global
        // KV count. Derive each by scanning for the first layer of each kind.
        int[] kvArray = GetIntArrayOrEmpty(metadata, $"{arch}.attention.head_count_kv");
        int slidingKv = numAttentionHeads, globalKv = numAttentionHeads;
        bool sawSliding = false, sawGlobal = false;
        for (int i = 0; i < numLayers && i < kvArray.Length; i++)
        {
            bool isSliding = perLayerSliding[i] is not null;
            if (isSliding && !sawSliding) { slidingKv = kvArray[i]; sawSliding = true; }
            if (!isSliding && !sawGlobal) { globalKv = kvArray[i]; sawGlobal = true; }
        }
        if (kvArray.Length == 0)
            slidingKv = globalKv = (int)metadata.GetUInt32OrDefault($"{arch}.attention.head_count_kv", (uint)numAttentionHeads);
        int? numGlobalKvHeads = sawGlobal && globalKv != slidingKv ? globalKv : null;

        // Dual head dim: key_length_swa = sliding head dim, key_length = full head dim.
        int slidingHeadDim = (int)metadata.GetUInt32OrDefault($"{arch}.attention.key_length_swa",
            metadata.GetUInt32OrDefault($"{arch}.attention.key_length", (uint)(hiddenSize / numAttentionHeads)));
        int globalHeadDim = (int)metadata.GetUInt32OrDefault($"{arch}.attention.key_length",
            (uint)slidingHeadDim);
        int? globalHeadDimNullable = globalHeadDim != slidingHeadDim ? globalHeadDim : null;

        // Dual RoPE: *_swa keys are the sliding (local) schedule; the bare keys are
        // the full (global) schedule. llama.cpp bakes the partial-rotary factor into
        // rope.dimension_count(_swa) — we use those dims directly and leave
        // PartialRotaryFactor null.
        float slidingTheta = metadata.GetFloat32OrDefault($"{arch}.rope.freq_base_swa",
            metadata.GetFloat32OrDefault($"{arch}.rope.freq_base", 10000.0f));
        int slidingRopeDim = (int)metadata.GetUInt32OrDefault($"{arch}.rope.dimension_count_swa",
            (uint)slidingHeadDim);
        float globalTheta = metadata.GetFloat32OrDefault($"{arch}.rope.freq_base", 1_000_000.0f);
        int globalRopeDim = (int)metadata.GetUInt32OrDefault($"{arch}.rope.dimension_count",
            (uint)globalHeadDim);

        var slidingRope = new RoPEConfig(Theta: slidingTheta, DimensionCount: slidingRopeDim, Type: RoPEType.NeoX);
        var globalRope = new RoPEConfig(Theta: globalTheta, DimensionCount: globalRopeDim, Type: RoPEType.NeoX);

        // MoE experts (expert_count / expert_used_count / expert_feed_forward_length).
        MoeConfig? moe = null;
        uint expertCount = metadata.GetUInt32OrDefault($"{arch}.expert_count", 0);
        if (expertCount > 0)
        {
            moe = new MoeConfig
            {
                NumExperts = (int)expertCount,
                NumExpertsPerTok = (int)metadata.GetUInt32($"{arch}.expert_used_count"),
                MoeIntermediateSize = (int)metadata.GetUInt32($"{arch}.expert_feed_forward_length"),
                NormTopKProb = true,
            };
        }

        // ── Per-Layer Embeddings (PLE) — the dense Gemma-4 text tower (E2B/E4B). ──
        // embedding_length_per_layer_input > 0 marks the PLE variant: an auxiliary
        // per-layer token-embedding table (per_layer_token_embd, width
        // pleDim*numLayers) plus a context projection (per_layer_model_proj) feed a
        // gated residual into every layer (llama.cpp gemma4.cpp build_inp_per_layer /
        // project_per_layer_inputs). The released MoE 26B GGUFs report 0 here and
        // carry no per_layer_* tensors, so this stays null for them.
        PerLayerEmbeddingConfig? perLayerEmbedding = null;
        uint pleDim = metadata.GetUInt32OrDefault($"{arch}.embedding_length_per_layer_input", 0);
        if (pleDim > 0)
        {
            perLayerEmbedding = new PerLayerEmbeddingConfig
            {
                PerLayerDim = (int)pleDim,
                // The gemma4 GGUF has a single vocabulary — per_layer_token_embd
                // has the same row count as token_embd.
                VocabSize = vocabSize,
            };
        }

        // ── Shared trailing KV layers (Gemma-4 E2B/E4B). ──
        // attention.shared_kv_layers = number of TRAILING layers that reuse an
        // earlier layer's KV (llama.cpp: n_layer_kv_from_start = n_layer - shared).
        // The reuse rule itself lives on ModelConfig.SharedKvDonorLayer.
        int sharedKvLayers = (int)metadata.GetUInt32OrDefault($"{arch}.attention.shared_kv_layers", 0);
        if (sharedKvLayers < 0 || sharedKvLayers >= numLayers)
            throw new InvalidDataException(
                $"gemma4 GGUF '{arch}.attention.shared_kv_layers' = {sharedKvLayers} must be in [0, {numLayers}).");

        // Partial rotary: the MoE 26B rotates only the leading 0.25 fraction of the
        // 512-dim global head (validated end-to-end). The dense-PLE E2B/E4B variant
        // instead rotates the FULL head dim on both layer kinds
        // (rope.dimension_count == key_length, rope.dimension_count_swa ==
        // key_length_swa; llama.cpp n_rot(il) comes straight from those keys) and
        // modulates the global-layer frequencies via the rope_freqs.weight
        // proportional-rope factor tensor (loaded by TransformerWeights). Gate on
        // the PLE marker, which cleanly separates the two released families.
        float? partialRotaryFactor = perLayerEmbedding is null ? 0.25f : null;

        // MTP draft token count (gemma4-assistant: nextn_predict_layers = 4).
        int nextnPredictLayers = (int)metadata.GetUInt32OrDefault($"{arch}.nextn_predict_layers", 0);

        float? finalLogitSoftcap = null;
        float fls = metadata.GetFloat32OrDefault($"{arch}.final_logit_softcapping", 0f);
        if (fls > 0f) finalLogitSoftcap = fls;
        float? attnLogitSoftcap = null;
        float als = metadata.GetFloat32OrDefault($"{arch}.attn_logit_softcapping", 0f);
        if (als > 0f) attnLogitSoftcap = als;

        string? chatTemplate = metadata.GetStringOrDefault("tokenizer.chat_template", null!);
        if (string.IsNullOrEmpty(chatTemplate)) chatTemplate = null;

        // DiffusionGemma: a non-null DiffusionConfig (canvas length + mask token).
        // The DiffusionGemma backbone is the EXACT gemma4 backbone; the diffusion
        // graph adds three region-aware deltas (region embed rms_noscale on the
        // canvas, region per-layer scalar enc_layer_output_scale/layer_output_scale,
        // region-aware Hybrid(P) mask) wired in TransformerModel, gated on
        // Config.DiffusionConfig. Self-conditioning + the PKV prefill/decode cache +
        // the long-sequence sliding-mask clip remain DEFERRED optimizations.
        DiffusionConfig? diffusion = null;
        if (architecture is Architecture.DiffusionGemma)
        {
            int canvas = (int)metadata.GetUInt32OrDefault("diffusion.canvas_length", 256);
            int maskTokenId = (int)metadata.GetUInt32OrDefault("tokenizer.ggml.mask_token_id", uint.MaxValue);
            if (maskTokenId == int.MaxValue || maskTokenId < 0)
                throw new InvalidDataException(
                    "diffusion-gemma GGUF is missing 'tokenizer.ggml.mask_token_id'; a diffusion model cannot decode without a mask token.");
            diffusion = new DiffusionConfig
            {
                CanvasLength = canvas,
                MaskTokenId = maskTokenId,
                CanvasAttentionMode = DotLLM.Core.Attention.AttentionMaskMode.Hybrid,
            };
        }

        return new ModelConfig
        {
            Architecture = architecture,
            VocabSize = vocabSize,
            HiddenSize = hiddenSize,
            IntermediateSize = intermediateSize,
            NumLayers = numLayers,
            NumAttentionHeads = numAttentionHeads,
            NumKvHeads = slidingKv,
            HeadDim = slidingHeadDim,
            MaxSequenceLength = maxSeqLen,
            AttentionType = AttentionType.GQA,
            PositionEncodingType = PositionEncodingType.RoPE,
            RoPEConfig = slidingRope,
            GlobalRoPEConfig = globalRope,
            // Gemma 4 full-attention (global) layers apply RoPE to only the
            // leading 0.25 fraction of the 512-dim head (first 64 pairs = 128
            // dims; the GGUF rope.dimension_count is the FULL head dim, not the
            // rotated span — partial_rotary_factor 0.25 selects the rotated dims).
            // The forward path multiplies this factor by the global head dim and
            // rounds down to even. Sliding layers keep full rotation (factor n/a).
            // Null on the dense-PLE E2B/E4B variant (full-dim rotation + rope_freqs
            // proportional factors — see above).
            PartialRotaryFactor = partialRotaryFactor,
            NumGlobalKvHeads = numGlobalKvHeads,
            GlobalHeadDim = globalHeadDimNullable,
            // Gemma 4 q_norm/k_norm make Q,K unit so the attention softmax scale
            // is exactly 1.0 (NOT 1/sqrt(head_dim)). QueryPreAttnScalar = 1.0
            // routes the forward's scale computation to 1/sqrt(1.0) == 1.0.
            QueryPreAttnScalar = 1.0f,
            // Gemma 4 MoE dual-FFN graph (V-from-K, weight-less V-norm, dense+MoE
            // parallel FFN, custom router, per-expert down scale, layer_output_scale).
            // The gemma4-assistant drafter has no MoE and no dual FFN.
            Gemma4DualFfn = architecture is not Architecture.Gemma4Assistant,
            ActivationFunction = ActivationFunction.GELUTanh,
            NormType = NormType.RMSNorm,
            NormEpsilon = normEps,
            // Gemma ties input/output embeddings.
            TiedEmbeddings = true,
            SlidingWindowSize = slidingWindow,
            PerLayerSlidingWindow = perLayerSliding,
            AttnLogitSoftcap = attnLogitSoftcap,
            FinalLogitSoftcap = finalLogitSoftcap,
            EmbeddingScale = MathF.Sqrt(hiddenSize),
            Moe = moe,
            PerLayerEmbedding = perLayerEmbedding,
            NumSharedKvLayers = sharedKvLayers,
            NextnPredictLayers = nextnPredictLayers,
            ChatTemplate = chatTemplate,
            DiffusionConfig = diffusion,
        };
    }

    /// <summary>
    /// Reads a GGUF metadata key as an Int32 array, tolerating the UInt32 array
    /// encoding llama.cpp uses for unsigned per-layer values. Returns an empty
    /// array when the key is absent or not an array.
    /// </summary>
    internal static int[] GetIntArrayOrEmpty(GgufMetadata metadata, string key)
    {
        if (!metadata.TryGetValue(key, out var entry) || entry.Type != GgufValueType.Array)
            return Array.Empty<int>();
        // The element type can be Int32, UInt32, or Bool depending on the writer.
        // gemma4 stores attention.sliding_window_pattern as a Bool array
        // ([True,True,…,False] — true = sliding/local layer) and
        // attention.head_count_kv as a (U)Int32 array. Map each to int[].
        if (entry.Value is int[] ints)
            return ints;
        if (entry.Value is uint[] uints)
        {
            var r = new int[uints.Length];
            for (int i = 0; i < uints.Length; i++) r[i] = (int)uints[i];
            return r;
        }
        if (entry.Value is bool[] bools)
        {
            var r = new int[bools.Length];
            for (int i = 0; i < bools.Length; i++) r[i] = bools[i] ? 1 : 0;
            return r;
        }
        return Array.Empty<int>();
    }

    private static int ResolveVocabSize(GgufMetadata metadata, string arch)
    {
        uint vocabSize = metadata.GetUInt32OrDefault($"{arch}.vocab_size", 0);
        if (vocabSize > 0)
            return (int)vocabSize;

        // Fallback: count entries in the tokenizer vocabulary array.
        if (metadata.ContainsKey("tokenizer.ggml.tokens"))
        {
            string[] tokens = metadata.GetStringArray("tokenizer.ggml.tokens");
            return tokens.Length;
        }

        throw new InvalidDataException(
            "Cannot determine vocabulary size: neither '{arch}.vocab_size' nor 'tokenizer.ggml.tokens' found.");
    }

    /// <summary>
    /// The RoPE pairing <see cref="ExtractRoPEConfig"/> gives <paramref name="architecture"/> (architectures with their own config builder may override
    /// it). NORM means the GGUF q/k rows are interleaved; whether that is because llama.cpp's converter permuted them is pinned per architecture by
    /// <c>NormRopeArchitectureClassificationTests</c> (#2200). See the comment in <see cref="ExtractRoPEConfig"/> for the per-family reasons.
    /// </summary>
    internal static RoPEType DefaultGgufRopeType(Architecture architecture) => architecture switch
    {
        Architecture.Qwen or Architecture.QwenMoe or Architecture.Mellum
            or Architecture.Qwen3MoeHybrid or Architecture.Qwen3HybridDense or Architecture.Qwen4Exp or Architecture.Phi
            or Architecture.GptOss or Architecture.BitNet
            // llama.cpp llama_model_rope_type: LFM2 / LFM2MOE are NEOX (HF layout).
            or Architecture.Lfm2Moe or Architecture.Lfm3
            // llama.cpp llama_model_rope_type: LLM_ARCH_GLM4_MOE is LLAMA_ROPE_TYPE_NEOX (the converter's
            // Glm4MoeModel does not permute Q/K: "GLM4V_MOE uses Neox ordering already"); n_rot = rope.dimension_count = 64 of 128.
            or Architecture.Glm4Moe
            // llama.cpp llama_model_rope_type: gemma / gemma2 / gemma3 are NEOX, and their
            // converter does not permute Q/K (HF rotate_half layout).
            or Architecture.Gemma or Architecture.Gemma2 or Architecture.Gemma3 or Architecture.GemmaEmbedding
            // llama.cpp llama_model_rope_type: olmo2 / olmoe are NEOX (HF layout, no permute); smollm3 stays NORM.
            or Architecture.Olmo2 => RoPEType.NeoX,
        _ => RoPEType.Norm,
    };

    private static RoPEConfig? ExtractRoPEConfig(GgufMetadata metadata, string arch, int headDim,
        Architecture architecture)
    {
        // If no rope keys exist at all, this model may not use RoPE.
        string freqBaseKey = $"{arch}.rope.freq_base";
        string dimCountKey = $"{arch}.rope.dimension_count";
        // gemma / gemma2 GGUFs carry NEITHER rope key (llama.cpp falls back to its default
        // freq_base 10000 and rotates the full head); returning null here would silently
        // disable RoPE for them.
        bool gemmaImplicitRope = architecture is Architecture.Gemma or Architecture.Gemma2 or Architecture.Gemma3 or Architecture.GemmaEmbedding;
        if (!gemmaImplicitRope && !metadata.ContainsKey(freqBaseKey) && !metadata.ContainsKey(dimCountKey))
            return null;

        float theta = metadata.GetFloat32OrDefault(freqBaseKey, 10000.0f);
        int dimCount = (int)metadata.GetUInt32OrDefault(dimCountKey, (uint)headDim);

        // Determine RoPE element-pairing convention. Must match the GGUF Q/K weight layout:
        // - Llama/Mistral: mainline llama.cpp's converter permutes Q/K weights → interleaved (Norm)
        // - Qwen/Phi: weights kept in HuggingFace order → non-interleaved (NeoX)
        // Qwen family (dense + MoE + GDN hybrid) and Phi keep HF weight order → NeoX pairing.
        //
        // BitNet (issue #247): despite being "Llama-shaped" architecturally, BitNet GGUFs are
        // written by Microsoft's own bitnet.cpp fork of llama.cpp, whose `BitnetModel.modify_tensors`
        // does NOT call the `permute()` step that `LlamaModel.modify_tensors` applies to attn_q/attn_k
        // (verified against bitnet.cpp's `convert-hf-to-gguf-bitnet.py`: `BitnetModel` overrides
        // `modify_tensors` to quantize weights but never invokes `permute`). So BitNet's Q/K weights
        // stay in the original HuggingFace (`rotate_half`) layout, same as Qwen/Phi — NeoX pairing is
        // required, not Norm. Applying Norm (interleaved) pairing to HF-layout weights doesn't corrupt
        // short-range attention (rotation angles are near-identity for small positions/relative
        // distances) but increasingly scrambles the learned phase structure as position grows, which
        // is exactly the "quality degrades with sequence length" symptom this fixes. This is
        // BitNet-specific: other I2_S-quantized GGUFs built on a plain Llama-arch body (e.g.
        // Falcon-E-3B, Falcon3-3B) go through the normal llama.cpp Llama conversion path (with the
        // permute) and correctly resolve to Architecture.Llama, not Architecture.BitNet, so they are
        // unaffected by this case.
        RoPEType ropeType = DefaultGgufRopeType(architecture);

        RoPEScalingType scalingType = RoPEScalingType.None;
        float scalingFactor = 1.0f;
        int origMaxSeqLen = 0;
        float attnFactor = 1.0f;
        float betaFast = 32.0f;
        float betaSlow = 1.0f;

        string scalingTypeKey = $"{arch}.rope.scaling.type";
        if (metadata.ContainsKey(scalingTypeKey))
        {
            string scalingTypeStr = metadata.GetString(scalingTypeKey);
            scalingType = scalingTypeStr.ToLowerInvariant() switch
            {
                "linear" => RoPEScalingType.Linear,
                "yarn" => RoPEScalingType.YaRN,
                "ntk" => RoPEScalingType.NTK,
                "dynamic" or "dynamic_ntk" => RoPEScalingType.DynamicNTK,
                "su" or "longrope" => RoPEScalingType.Su,
                _ => RoPEScalingType.None
            };

            scalingFactor = metadata.GetFloat32OrDefault($"{arch}.rope.scaling.factor", 1.0f);
            origMaxSeqLen = (int)metadata.GetUInt32OrDefault($"{arch}.rope.scaling.original_context_length", 0);
            attnFactor = metadata.GetFloat32OrDefault($"{arch}.rope.scaling.attn_factor", 1.0f);
            betaFast = metadata.GetFloat32OrDefault($"{arch}.rope.scaling.beta_fast", 32.0f);
            betaSlow = metadata.GetFloat32OrDefault($"{arch}.rope.scaling.beta_slow", 1.0f);
            // Mellum (llama.cpp LLM_KV_ROPE_SCALING_YARN_BETA_*): the keys are `yarn_beta_fast/slow`. Scoped to Mellum so no other
            // model's table can move. `yarn_attn_factor` (1.2773 = 1 + 0.1 ln 16) is deliberately NOT read into AttnFactor: llama.cpp's
            // context overrides it with get_yarn_attn_factor() and ggml re-applies 1 + 0.1 ln(factor) itself, so AttnFactor stays 1.
            if (architecture == Architecture.Mellum)
            {
                betaFast = metadata.GetFloat32OrDefault($"{arch}.rope.scaling.yarn_beta_fast", betaFast);
                betaSlow = metadata.GetFloat32OrDefault($"{arch}.rope.scaling.yarn_beta_slow", betaSlow);
            }
        }

        return new RoPEConfig(
            Theta: theta,
            DimensionCount: dimCount,
            Type: ropeType,
            ScalingType: scalingType,
            ScalingFactor: scalingFactor,
            OrigMaxSeqLen: origMaxSeqLen,
            AttnFactor: attnFactor,
            BetaFast: betaFast,
            BetaSlow: betaSlow);
    }
}
