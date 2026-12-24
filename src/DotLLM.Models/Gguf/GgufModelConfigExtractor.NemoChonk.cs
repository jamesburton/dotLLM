using DotLLM.Core.Configuration;
using DotLLM.Core.Models;

namespace DotLLM.Models.Gguf;

public static partial class GgufModelConfigExtractor
{
    /// <summary>
    /// Builds the <see cref="ModelConfig"/> of a <c>nemochonk</c> GGUF (Mistral 5 Nano; issue #2466). Keys and checks follow llama.cpp
    /// <c>llama_model_nemochonk::load_arch_hparams</c>: per-layer <c>attention.head_count_kv</c> (0 = SSM layer), <c>feed_forward_length</c> and
    /// <c>expert_feed_forward_length</c> arrays over trunk + nextn blocks; the SSM, indexer, hyper-connection and MoE scalars. Every configuration
    /// llama.cpp refuses is refused here too, so a variant never runs as a different model.
    /// </summary>
    private static ModelConfig BuildNemoChonkConfig(GgufMetadata metadata, string arch)
    {
        int hidden = RequiredPositiveU32(metadata, $"{arch}.embedding_length");
        int total = RequiredPositiveU32(metadata, $"{arch}.block_count");
        int nextn = (int)metadata.GetUInt32OrDefault($"{arch}.nextn_predict_layers", 0);
        if (nextn > 1 || nextn >= total)
            throw new InvalidDataException($"{arch}: nextn_predict_layers {nextn} is not supported (0 or 1 MTP block).");
        int trunk = total - nextn;
        int numHeads = RequiredPositiveU32(metadata, $"{arch}.attention.head_count");
        int headDim = RequiredPositiveU32(metadata, $"{arch}.attention.key_length");
        if ((int)metadata.GetUInt32OrDefault($"{arch}.attention.value_length", (uint)headDim) != headDim)
            throw new InvalidDataException($"{arch}: key_length != value_length.");

        int[] kv = PerLayerInts(metadata, $"{arch}.attention.head_count_kv", total);
        int[] ff = PerLayerInts(metadata, $"{arch}.feed_forward_length", total);
        int[] ffExp = PerLayerInts(metadata, $"{arch}.expert_feed_forward_length", total);

        int conv = RequiredPositiveU32(metadata, $"{arch}.ssm.conv_kernel");
        int inner = RequiredPositiveU32(metadata, $"{arch}.ssm.inner_size");
        int state = RequiredPositiveU32(metadata, $"{arch}.ssm.state_size");
        int dtRank = RequiredPositiveU32(metadata, $"{arch}.ssm.time_step_rank");
        int groups = RequiredPositiveU32(metadata, $"{arch}.ssm.group_count");
        int hc = RequiredPositiveU32(metadata, $"{arch}.hyper_connection.count");
        uint gating = metadata.GetUInt32OrDefault($"{arch}.expert_gating_func", 0);
        int shared = (int)metadata.GetUInt32OrDefault($"{arch}.expert_shared_count", 0);
        int topK = RequiredPositiveU32(metadata, $"{arch}.attention.indexer.top_k");
        // Same envelope as load_arch_hparams: anything else is a different model.
        if (state != 128 || dtRank != groups || groups > 256 || inner != 64 * groups || conv != 4 || hc != NemoChonkConfig.Streams
            || gating != 2 || shared != 1)
            throw new NotSupportedException(
                $"{arch}: unsupported configuration (state {state}, time_step_rank {dtRank}, groups {groups}, inner {inner}, conv {conv}, hyper-connections {hc}, "
                + $"gating {gating}, shared experts {shared}); llama.cpp accepts only state 128, rank == groups, inner = 64*groups, conv 4, 3 streams, sigmoid, 1 shared expert.");

        string bias = metadata.GetStringOrDefault($"{arch}.router_bias_space", null!) ?? "";
        if (bias != "score" && bias != "logit")
            throw new NotSupportedException($"{arch}: router_bias_space '{bias}' is not supported (score or logit).");

        for (int i = 0; i < total; i++)
        {
            bool ssm = kv[i] == 0;
            if (i >= trunk && (ssm || ffExp[i] == 0 || ff[i] != 0))
                throw new InvalidDataException($"{arch}: block {i} is the MTP block and must be an attention + MoE block.");
            if (!ssm && kv[i] != 1)
                throw new NotSupportedException($"{arch}: block {i} has {kv[i]} KV heads; nemochonk attention is multi-query (1 KV head).");
            if (ff[i] != 0 && ffExp[i] != 0)
                throw new InvalidDataException($"{arch}: block {i} declares both a dense FFN and experts.");
        }

        // llama.cpp reads both with get_key(..., required): a file without them is refused, not defaulted.
        foreach (var key in new[] { $"{arch}.expert_weights_scale", $"{arch}.expert_weights_norm" })
            if (!metadata.ContainsKey(key))
                throw new InvalidDataException($"Required GGUF key '{key}' is missing (nemochonk).");
        int expertCount = RequiredPositiveU32(metadata, $"{arch}.expert_count");
        int expertUsed = RequiredPositiveU32(metadata, $"{arch}.expert_used_count");
        if (expertUsed > expertCount)
            throw new InvalidDataException($"{arch}: expert_used_count {expertUsed} exceeds expert_count {expertCount}.");

        float rmsEps = metadata.GetFloat32($"{arch}.attention.layer_norm_rms_epsilon");
        float lnEps = metadata.GetFloat32($"{arch}.attention.layer_norm_epsilon");
        float? decayMin = metadata.ContainsKey($"{arch}.ssm.decay_min") ? metadata.GetFloat32($"{arch}.ssm.decay_min") : null;
        string? chatTemplate = metadata.GetStringOrDefault("tokenizer.chat_template", null!);
        if (string.IsNullOrEmpty(chatTemplate)) chatTemplate = null;

        return new ModelConfig
        {
            Architecture = Architecture.NemoChonk,
            VocabSize = ResolveVocabSize(metadata, arch),
            HiddenSize = hidden,
            IntermediateSize = ff.Max(),
            NumLayers = trunk,
            NumAttentionHeads = numHeads,
            NumKvHeads = 1,
            HeadDim = headDim,
            MaxSequenceLength = (int)Math.Min(int.MaxValue, metadata.GetUInt32OrDefault($"{arch}.context_length", 4096)),
            NormEpsilon = rmsEps,
            AttentionType = AttentionType.GQA,   // multi-query: one KV head
            ActivationFunction = ActivationFunction.ReluSquared,
            NormType = NormType.RMSNorm,
            TiedEmbeddings = false,
            PositionEncodingType = PositionEncodingType.None,   // nemochonk.cpp applies no RoPE (rope.freq_base is written but unused)
            ChatTemplate = chatTemplate,
            NemoChonk = new NemoChonkConfig
            {
                TrunkLayers = trunk,
                NextnLayers = nextn,
                KvHeads = kv,
                FfnLength = ff,
                ExpertFfLength = ffExp,
                SsmConvKernel = conv,
                SsmHeads = groups,
                SsmStateSize = state,
                SsmValueHeadDim = inner / groups,
                SsmDecayMin = decayMin is < 0f ? decayMin : null,
                IndexerHeads = RequiredPositiveU32(metadata, $"{arch}.attention.indexer.head_count"),
                IndexerHeadDim = RequiredPositiveU32(metadata, $"{arch}.attention.indexer.key_length"),
                IndexerTopK = topK,
                LayerNormEpsilon = lnEps,
                ExpertCount = expertCount,
                ExpertUsedCount = expertUsed,
                MoeLatentSize = RequiredPositiveU32(metadata, $"{arch}.moe_latent_size"),
                ExpertWeightsScale = metadata.GetFloat32($"{arch}.expert_weights_scale"),
                ExpertWeightsNorm = metadata.GetBool($"{arch}.expert_weights_norm"),
                RouterBiasOnLogits = bias == "logit",
            },
        };
    }

    /// <summary>A per-layer integer array (a scalar is broadcast to every layer).</summary>
    private static int[] PerLayerInts(GgufMetadata metadata, string key, int layers)
    {
        if (!metadata.TryGetValue(key, out var value))
            throw new InvalidDataException($"Required GGUF key '{key}' is missing (nemochonk).");
        if (value.Type != GgufValueType.Array)
            return Enumerable.Repeat((int)metadata.GetUInt32(key), layers).ToArray();
        int[] arr = value.Value is uint[] u ? Array.ConvertAll(u, x => (int)x) : metadata.GetInt32Array(key);
        if (arr.Length != layers)
            throw new InvalidDataException($"{key} has {arr.Length} entries, expected block_count {layers}.");
        if (arr.Any(v => v < 0))
            throw new InvalidDataException($"{key} has a negative entry.");
        return arr;
    }
}
