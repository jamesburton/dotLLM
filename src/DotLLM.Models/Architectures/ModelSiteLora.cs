using System.Buffers;
using System.Numerics.Tensors;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Threading;

namespace DotLLM.Models.Architectures;

/// <summary>
/// CPU application of the two MODEL-level LoRA sites (embedding and LM head; #2173, extended to every host by #2332 / #2333 / #2334 / #2344). The one implementation every CPU
/// host calls, and the CPU reference the GPU hosts' tests compare against. Factors are read as loaded (F32 / F16 / BF16, never widened into a stored copy), accumulation is F32.
/// </summary>
public static unsafe class ModelSiteLora
{
    /// <summary>
    /// Adds the embedding delta of <paramref name="adapter"/> to <paramref name="rows"/> in place: <c>row[t] += scale * A * B[:, token_t]</c>, a column gather of the down factor
    /// (<c>[rank, vocab]</c>, PEFT <c>lora_embedding_A</c>) then the up factor (<c>[hidden, rank]</c>), per token. Call it AFTER the base row is written and BEFORE any embedding
    /// scale (Gemma <c>sqrt(hidden)</c>), like peft. A no-op without an embedding site or at scale 0 (the row stays bit-identical).
    /// </summary>
    /// <param name="adapter">The adapter, or null.</param>
    /// <param name="tokenIds">Token id of each row.</param>
    /// <param name="rows">Row-major <c>[tokenIds.Length, hiddenSize]</c> F32 hidden rows holding the base embeddings.</param>
    /// <param name="hiddenSize">Row width.</param>
    public static void AddEmbeddingRows(ILoraAdapter? adapter, ReadOnlySpan<int> tokenIds, float* rows, int hiddenSize)
    {
        if (LoraModelSites.Embedding(adapter) is not { } w) return;
        for (int t = 0; t < tokenIds.Length; t++)
            AddEmbeddingRow(adapter!, in w, tokenIds[t], new Span<float>(rows + (long)t * hiddenSize, hiddenSize));
    }

    /// <summary>One row of <see cref="AddEmbeddingRows"/>.</summary>
    /// <param name="adapter">The adapter (rank / scale are read through it, per site).</param>
    /// <param name="w">Its embedding site.</param>
    /// <param name="token">Token id (must be inside the site's vocabulary).</param>
    /// <param name="row">The hidden row, updated in place.</param>
    public static void AddEmbeddingRow(ILoraAdapter adapter, in LoraLayerWeights w, int token, Span<float> row)
    {
        if ((uint)token >= (uint)w.InputDim)
            throw new ArgumentOutOfRangeException(nameof(token), $"Token {token} is outside the embedding LoRA's vocabulary [0, {w.InputDim}).");
        if (row.Length != w.OutputDim)
            throw new ArgumentException($"Row width {row.Length} differs from the embedding LoRA's hidden size {w.OutputDim}.", nameof(row));
        int rank = LoraAdapterMath.SiteRank(adapter, in w);   // the one accessor (#2171): per-site rank / scale / blend weight land there
        float scale = LoraAdapterMath.SiteScale(adapter, in w);
        if (scale == 0f) return;
        float[] coefBuf = ArrayPool<float>.Shared.Rent(rank);
        float[] aBuf = ArrayPool<float>.Shared.Rent(rank);
        try
        {
            var coef = coefBuf.AsSpan(0, rank);
            for (int k = 0; k < rank; k++) coef[k] = ReadFactor(w.BHandle, w.WeightDType, (long)k * w.InputDim + token);
            var aDt = w.ResolvedAWeightDType;
            var aRow = aBuf.AsSpan(0, rank);
            for (int o = 0; o < row.Length; o++)
            {
                long baseIdx = (long)o * rank;
                ReadOnlySpan<float> a;
                switch (aDt)
                {
                    case LoraWeightDType.F32: a = new ReadOnlySpan<float>((float*)w.AHandle + baseIdx, rank); break;
                    case LoraWeightDType.F16: TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>((Half*)w.AHandle + baseIdx, rank), aRow); a = aRow; break;
                    default: for (int k = 0; k < rank; k++) aRow[k] = ReadFactor(w.AHandle, aDt, baseIdx + k); a = aRow; break;
                }
                row[o] += scale * TensorPrimitives.Dot(a, coef);
            }
        }
        finally { ArrayPool<float>.Shared.Return(coefBuf); ArrayPool<float>.Shared.Return(aBuf); }
    }

    /// <summary>
    /// Adds the LM-head delta of <paramref name="adapter"/> to <paramref name="logits"/> in place: <c>logits += scale * A (B h)</c> over the final-normed rows
    /// <paramref name="hidden"/>. Call it on the RAW head output, before any logit divisor or soft-cap (llama.cpp applies <c>build_lora_mm(output)</c> before both). A no-op without a
    /// head site or at scale 0. The tied embedding table is never involved: only a site that targets <c>lm_head</c> reaches here, as in peft.
    /// </summary>
    /// <param name="adapter">The adapter, or null.</param>
    /// <param name="hidden">Row-major <c>[rows, hiddenSize]</c> F32 head input.</param>
    /// <param name="logits">Row-major <c>[rows, vocabSize]</c> F32 head output.</param>
    /// <param name="rows">Row count.</param>
    /// <param name="hiddenSize">Hidden size.</param>
    /// <param name="vocabSize">Vocabulary size.</param>
    /// <param name="pool">Compute pool, or null.</param>
    public static void ApplyHead(ILoraAdapter? adapter, float* hidden, float* logits, int rows, int hiddenSize, int vocabSize, ComputeThreadPool? pool)
        => LoraProjection.Apply(adapter, LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite, hidden, logits, rows, hiddenSize, vocabSize, pool);

    /// <summary>Reads one F32 / F16 / BF16 factor element.</summary>
    internal static float ReadFactor(nint basePtr, LoraWeightDType dt, long index) => dt switch
    {
        LoraWeightDType.F32 => ((float*)basePtr)[index],
        LoraWeightDType.F16 => (float)((Half*)basePtr)[index],
        LoraWeightDType.BF16 => BitConverter.UInt32BitsToSingle((uint)((ushort*)basePtr)[index] << 16),
        _ => throw new LoraNotSupportedException($"The embedding LoRA site holds {dt} factors; only F32, F16 and BF16 are read per token."),
    };
}
