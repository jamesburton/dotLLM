using DotLLM.Core.Lora;

namespace DotLLM.Vulkan;

/// <summary>
/// The token-embedding LoRA (#2333) of the encoders whose embedding rows are summed on the HOST before one upload (<see cref="VulkanBertEncoderModel"/>,
/// <see cref="VulkanGemmaEmbeddingModel"/>): the delta row of token <c>t</c> is <c>scale * A * B[:, t]</c> (a column gather of the <c>[rank, vocab]</c> down factor, F32
/// accumulate over the site's OWN rank and scale), added to the looked-up row BEFORE any type / position sum, embedding scale or rounding to the storage type. Nothing is
/// merged into the table, and the factors are read where the adapter holds them (no device copy, no expansion).
/// </summary>
internal sealed class HostEmbeddingLora
{
    /// <summary>Test seam (mutants): a wrong implementation the oracle must notice.</summary>
    internal ModelSiteLoraMutant Mutant { get; set; }

    /// <summary>Rows that received a delta (proof hook: the hook ran).</summary>
    internal long AppliedRows { get; private set; }

    /// <summary>The resolved site, or null when the adapter has no embedding entry or its scale is 0 (the base path runs, bit for bit).</summary>
    internal readonly unsafe struct Site(float* a, float* b, int rank, float scale, int vocab, int hidden)
    {
        internal float* A { get; } = a;
        internal float* B { get; } = b;
        internal int Rank { get; } = rank;
        internal float Scale { get; } = scale;
        internal int Vocab { get; } = vocab;
        internal int Hidden { get; } = hidden;
    }

    /// <summary>Finds the embedding site of <paramref name="adapter"/> (null adapter, no entry or a zero scale: null).</summary>
    internal unsafe Site? Resolve(ILoraAdapter? adapter, int vocab, int hidden)
    {
        if (adapter is null || Mutant == ModelSiteLoraMutant.DropEmbedding) return null;
        if (adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite) is not { } w) return null;
        float scale = adapter.ScaleFor(in w);
        if (scale == 0f) return null;
        if (w.InputDim != vocab || w.OutputDim != hidden)
            throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}': 'embed_tokens' factor shape {w.InputDim}x{w.OutputDim} differs from the embedding table {vocab}x{hidden}.");
        return new Site((float*)w.AHandle, (float*)w.BHandle, adapter.RankFor(in w), Mutant == ModelSiteLoraMutant.EmbeddingDoubled ? 2f * scale : scale, vocab, hidden);
    }

    /// <summary>Adds the delta of <paramref name="token"/> to <paramref name="row"/> (length hidden).</summary>
    internal unsafe void AddDelta(in Site s, int token, Span<float> row)
    {
        int tok = Mutant == ModelSiteLoraMutant.EmbeddingTokenPlusOne ? (token + 1) % s.Vocab : token;
        long stride = Mutant == ModelSiteLoraMutant.EmbeddingWrongStride ? s.Hidden : s.Vocab;   // B is [rank, vocab]: row r starts at r * vocab
        Span<float> col = s.Rank <= 256 ? stackalloc float[s.Rank] : new float[s.Rank];
        for (int r = 0; r < s.Rank; r++) col[r] = s.B[r * stride + tok];
        for (int h = 0; h < s.Hidden; h++)
        {
            float acc = 0f;
            float* a = s.A + (long)h * s.Rank;
            for (int r = 0; r < s.Rank; r++) acc += a[r] * col[r];
            row[h] += s.Scale * acc;
        }
        AppliedRows++;
    }
}
