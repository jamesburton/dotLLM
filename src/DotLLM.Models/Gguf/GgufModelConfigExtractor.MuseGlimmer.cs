using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.PositionEncoding;

namespace DotLLM.Models.Gguf;

public static partial class GgufModelConfigExtractor
{
    /// <summary>
    /// Builds the <see cref="ModelConfig"/> of a <c>muse-glimmer</c> GGUF (issue #2405), following llama.cpp
    /// <c>src/models/muse-glimmer.cpp</c> <c>load_arch_hparams</c> (commit 79513e8fb).
    /// </summary>
    /// <remarks>
    /// Keys: <c>block_count</c>, <c>context_length</c>, <c>embedding_length</c>, <c>feed_forward_length</c>, <c>attention.head_count</c>,
    /// <c>attention.head_count_kv</c>, <c>attention.key_length</c> (= <c>value_length</c>), <c>attention.layer_norm_rms_epsilon</c>,
    /// <c>attention.sliding_window</c> (required), <c>attention.sliding_window_pattern</c> (per-layer bool, true = sliding + RoPE; absent =
    /// llama.cpp <c>load_swa_pattern(ml, 4)</c>: layer <c>il</c> is sliding iff <c>il % 4 &lt; 3</c>), <c>rope.freq_base</c> with the optional
    /// <c>rope.freq_base_swa</c> override (only the sliding layers rotate), <c>rope.dimension_count</c>, <c>final_logit_softcapping</c> (optional)
    /// and <c>logit_scale</c> (required). RoPE is the NORM (interleaved) pairing, as in llama.cpp's <c>llama_model_rope_type</c>.
    /// </remarks>
    private static ModelConfig BuildMuseGlimmerConfig(GgufMetadata metadata, string arch)
    {
        int hiddenSize = RequiredPositiveU32(metadata, $"{arch}.embedding_length");
        int numLayers = RequiredPositiveU32(metadata, $"{arch}.block_count");
        int numHeads = RequiredPositiveU32(metadata, $"{arch}.attention.head_count");
        int numKvHeads = RequiredPositiveU32(metadata, $"{arch}.attention.head_count_kv");
        int ffn = RequiredPositiveU32(metadata, $"{arch}.feed_forward_length");
        if (numHeads % numKvHeads != 0)
            throw new InvalidDataException($"{arch}: head_count {numHeads} is not a multiple of head_count_kv {numKvHeads}.");

        int headDim = (int)metadata.GetUInt32OrDefault($"{arch}.attention.key_length", (uint)(hiddenSize / numHeads));
        int valueDim = (int)metadata.GetUInt32OrDefault($"{arch}.attention.value_length", (uint)headDim);
        if (headDim <= 0 || valueDim != headDim)
            throw new InvalidDataException($"{arch}: attention.key_length ({headDim}) and attention.value_length ({valueDim}) must be equal and positive.");

        float normEps = metadata.GetFloat32($"{arch}.attention.layer_norm_rms_epsilon");
        uint window = metadata.GetUInt32OrDefault($"{arch}.attention.sliding_window", 0);
        if (window == 0)
            throw new InvalidDataException($"{arch}: attention.sliding_window is required (llama.cpp reads it as a required key).");
        if (!metadata.ContainsKey($"{arch}.logit_scale"))
            throw new InvalidDataException($"{arch}: logit_scale is required (llama.cpp reads it as a required key).");
        float logitScale = metadata.GetFloat32($"{arch}.logit_scale");
        if (!float.IsFinite(logitScale) || logitScale <= 0f)
            throw new InvalidDataException($"{arch}.logit_scale = {logitScale} must be finite and positive.");
        float softcap = metadata.GetFloat32OrDefault($"{arch}.final_logit_softcapping", 0f);

        bool[] sliding = ReadMuseGlimmerSlidingPattern(metadata, arch, numLayers);

        float theta = metadata.GetFloat32OrDefault($"{arch}.rope.freq_base", 10000.0f);
        theta = metadata.GetFloat32OrDefault($"{arch}.rope.freq_base_swa", theta);
        int ropeDims = (int)metadata.GetUInt32OrDefault($"{arch}.rope.dimension_count", (uint)headDim);
        if (ropeDims != headDim)
            throw new NotSupportedException($"{arch}: rope.dimension_count {ropeDims} != head_dim {headDim}; partial rotary is not implemented for muse-glimmer.");
        if (metadata.ContainsKey($"{arch}.rope.scaling.type") && metadata.GetStringOrDefault($"{arch}.rope.scaling.type", "none") is not ("none" or ""))
            throw new NotSupportedException($"{arch}: rope.scaling.* is not implemented for muse-glimmer (the published GGUFs carry none).");

        var perLayer = new int?[numLayers];
        var noRope = new List<int>();
        for (int l = 0; l < numLayers; l++)
        {
            perLayer[l] = sliding[l] ? (int)window : null;
            if (!sliding[l]) noRope.Add(l);   // llama.cpp: rope_pattern = is_swa_impl; global layers are NoPE
        }

        string? chatTemplate = metadata.GetStringOrDefault("tokenizer.chat_template", null!);
        if (string.IsNullOrEmpty(chatTemplate)) chatTemplate = null;

        return new ModelConfig
        {
            Architecture = Architecture.MuseGlimmer,
            VocabSize = ResolveVocabSize(metadata, arch),
            HiddenSize = hiddenSize,
            IntermediateSize = ffn,
            NumLayers = numLayers,
            NumAttentionHeads = numHeads,
            NumKvHeads = numKvHeads,
            HeadDim = headDim,
            MaxSequenceLength = (int)metadata.GetUInt32OrDefault($"{arch}.context_length", 2048),
            NormEpsilon = normEps,
            AttentionType = AttentionType.GQA,
            ActivationFunction = ActivationFunction.SiLU,
            NormType = NormType.RMSNorm,
            TiedEmbeddings = false,
            FinalLogitSoftcap = softcap > 0f ? softcap : null,
            RoPEConfig = new RoPEConfig(Theta: theta, DimensionCount: ropeDims, Type: RoPEType.Norm),
            PositionEncodingType = PositionEncodingType.RoPE,
            SlidingWindowSize = (int)window,
            PerLayerSlidingWindow = perLayer,
            NoRopeLayers = noRope,
            UseQkNorm = true,
            ChatTemplate = chatTemplate,
            MuseGlimmer = new MuseGlimmerConfig { LogitScale = logitScale },
        };
    }

    /// <summary>Per-layer sliding flags (true = sliding window + RoPE); absent key = llama.cpp <c>load_swa_pattern(ml, 4)</c>.</summary>
    private static bool[] ReadMuseGlimmerSlidingPattern(GgufMetadata metadata, string arch, int numLayers)
    {
        string key = $"{arch}.attention.sliding_window_pattern";
        var sliding = new bool[numLayers];
        if (!metadata.TryGetValue(key, out var entry))
        {
            for (int l = 0; l < numLayers; l++) sliding[l] = l % 4 < 3;
            return sliding;
        }
        if (entry.Type != GgufValueType.Array)
            throw new InvalidDataException($"{key} must be a per-layer bool array for {arch}, got a {entry.Type} scalar.");
        int[] flags = GetIntArrayOrEmpty(metadata, key);
        if (flags.Length != numLayers)
            throw new InvalidDataException($"{key} has {flags.Length} entries, expected {numLayers} (one per layer).");
        for (int l = 0; l < numLayers; l++) sliding[l] = flags[l] != 0;
        return sliding;
    }
}
