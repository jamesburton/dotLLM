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
    /// <summary>Test seam (mutants): a deliberately wrong application of the two sites. <see cref="None"/> in production.</summary>
    internal enum SiteMutant
    {
        /// <summary>The correct implementation.</summary>
        None,
        /// <summary>The embedding delta is dropped.</summary>
        DropEmbedding,
        /// <summary>The embedding delta gathers the column of token + 1 (a wrong-row / off-by-one gather).</summary>
        WrongTokenRow,
        /// <summary>The embedding delta ignores the site's scale.</summary>
        EmbeddingIgnoreScale,
        /// <summary>The up factor is read transposed (<c>[rank, hidden]</c> instead of <c>[hidden, rank]</c>).</summary>
        EmbeddingTransposedA,
        /// <summary>The LM-head delta is dropped.</summary>
        DropHead,
        /// <summary>The LM-head delta ignores the site's scale.</summary>
        HeadIgnoreScale,
        /// <summary>The LM-head delta reads the previous row's hidden state (a one-row shift).</summary>
        HeadRowShift,
        /// <summary>The DoRA per-feature scale <c>g</c> is not applied (the site then runs as plain LoRA).</summary>
        DropDoraScale,
    }

    /// <summary>The active mutant of the CALLING thread (hosts run their forward on the caller's thread).</summary>
    [ThreadStatic] internal static SiteMutant Mutant;

    /// <summary>
    /// Adds the embedding delta of <paramref name="adapter"/> to <paramref name="rows"/> in place: <c>row[t] += scale * A * B[:, token_t]</c>, a column gather of the down factor
    /// (<c>[rank, vocab]</c>, PEFT <c>lora_embedding_A</c>) then the up factor (<c>[hidden, rank]</c>), per token. Call it AFTER the base row is written and BEFORE any embedding
    /// scale (Gemma <c>sqrt(hidden)</c>), like peft. A no-op without an embedding site or at scale 0 (the row stays bit-identical).
    /// </summary>
    /// <param name="adapter">The adapter, or null.</param>
    /// <param name="tokenIds">Token id of each row.</param>
    /// <param name="rows">Row-major <c>[tokenIds.Length, hiddenSize]</c> F32 hidden rows holding the base embeddings.</param>
    /// <param name="hiddenSize">Row width.</param>
    /// <param name="doraG">DoRA (<see cref="ModelSiteDora"/>): the F16 per-hidden-column <c>g</c> of this adapter's embedding site (0 = plain LoRA); each row becomes <c>g (.) (row + delta)</c>.</param>
    public static void AddEmbeddingRows(ILoraAdapter? adapter, ReadOnlySpan<int> tokenIds, float* rows, int hiddenSize, nint doraG = 0)
    {
        if (LoraModelSites.Embedding(adapter) is not { } w) return;
        if (Mutant == SiteMutant.DropEmbedding) return;
        for (int t = 0; t < tokenIds.Length; t++)
            AddEmbeddingRow(adapter!, in w, tokenIds[t], new Span<float>(rows + (long)t * hiddenSize, hiddenSize), doraG);
    }

    /// <summary>One row of <see cref="AddEmbeddingRows"/>.</summary>
    /// <param name="adapter">The adapter (rank / scale are read through it, per site).</param>
    /// <param name="w">Its embedding site.</param>
    /// <param name="token">Token id (must be inside the site's vocabulary).</param>
    /// <param name="row">The hidden row, updated in place.</param>
    /// <param name="doraG">F16 per-hidden-column DoRA scale (0 = plain LoRA). Applied even at scale 0: a DoRA site at scale 0 is still <c>g (.) row</c>.</param>
    public static void AddEmbeddingRow(ILoraAdapter adapter, in LoraLayerWeights w, int token, Span<float> row, nint doraG = 0)
    {
        if (w.HasMagnitude && doraG == 0 && Mutant != SiteMutant.DropDoraScale)
            throw new LoraNotSupportedException($"LoRA adapter '{adapter.Name}' carries a DoRA magnitude on '{LoraAdapter.EmbedTokensSite}' and this host passed no g: it would silently run as plain LoRA.");
        if ((uint)token >= (uint)w.InputDim)
            throw new ArgumentOutOfRangeException(nameof(token), $"Token {token} is outside the embedding LoRA's vocabulary [0, {w.InputDim}).");
        if (row.Length != w.OutputDim)
            throw new ArgumentException($"Row width {row.Length} differs from the embedding LoRA's hidden size {w.OutputDim}.", nameof(row));
        int rank = LoraAdapterMath.SiteRank(adapter, in w);   // the one accessor (#2171): per-site rank / scale / blend weight land there
        float scale = LoraAdapterMath.SiteScale(adapter, in w);
        var mutant = Mutant;
        if (mutant == SiteMutant.DropDoraScale) doraG = 0;
        if (scale == 0f) { ScaleByG(row, doraG); return; }
        if (mutant == SiteMutant.DropEmbedding) return;
        if (mutant == SiteMutant.EmbeddingIgnoreScale) scale = 1f;
        if (mutant == SiteMutant.WrongTokenRow) token = (token + 1) % w.InputDim;
        if (w.WeightDType == LoraWeightDType.Q8_0 && w.InputDim % 32 != 0)
            throw new LoraNotSupportedException($"The embedding LoRA's Q8_0 down factor needs a vocabulary that is a multiple of 32 (each rank row is a whole number of Q8_0 blocks); this one has {w.InputDim}.");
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
                long baseIdx = mutant == SiteMutant.EmbeddingTransposedA ? o : (long)o * rank;   // (transposed: element k at k * hidden + o)
                if (mutant == SiteMutant.EmbeddingTransposedA)
                {
                    for (int k = 0; k < rank; k++) aRow[k] = ReadFactor(w.AHandle, aDt, (long)k * row.Length + o);
                    row[o] += scale * TensorPrimitives.Dot(aRow, coef);
                    continue;
                }
                ReadOnlySpan<float> a;
                switch (aDt)
                {
                    case LoraWeightDType.F32: a = new ReadOnlySpan<float>((float*)w.AHandle + baseIdx, rank); break;
                    case LoraWeightDType.F16: TensorPrimitives.ConvertToSingle(new ReadOnlySpan<Half>((Half*)w.AHandle + baseIdx, rank), aRow); a = aRow; break;
                    default: for (int k = 0; k < rank; k++) aRow[k] = ReadFactor(w.AHandle, aDt, baseIdx + k); a = aRow; break;
                }
                row[o] += scale * TensorPrimitives.Dot(a, coef);
            }
            ScaleByG(row, doraG);
        }
        finally { ArrayPool<float>.Shared.Return(coefBuf); ArrayPool<float>.Shared.Return(aBuf); }
    }

    /// <summary>Measurement seam (#2375 precision study): an exact (or alternatively rounded) g per stored-g pointer, read instead of the F16 table. Null in production.</summary>
    internal static Dictionary<nint, float[]>? GOverrideForMeasurement;

    /// <summary><c>row[i] *= g[i]</c> for an F16 per-feature DoRA scale (a no-op when <paramref name="doraG"/> is 0).</summary>
    private static void ScaleByG(Span<float> row, nint doraG)
    {
        if (doraG == 0) return;
        if (GOverrideForMeasurement is { } ov && ov.TryGetValue(doraG, out var ex)) { for (int i = 0; i < row.Length; i++) row[i] *= ex[i]; return; }
        var g = (Half*)doraG;
        for (int i = 0; i < row.Length; i++) row[i] *= (float)g[i];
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
    /// <param name="doraG">DoRA (<see cref="ModelSiteDora"/>): the F16 per-vocab-row <c>g</c> of this adapter's head site (0 = plain LoRA); each logit row becomes <c>g (.) (W h + delta)</c>, applied even at scale 0.</param>
    public static void ApplyHead(ILoraAdapter? adapter, float* hidden, float* logits, int rows, int hiddenSize, int vocabSize, ComputeThreadPool? pool, nint doraG = 0)
    {
        var mutant = Mutant;
        if (mutant == SiteMutant.DropHead) return;
        if (doraG != 0 || mutant == SiteMutant.DropDoraScale)
        {
            // DoRA is not additive: the delta runs as plain LoRA (allowDora), then every logit row is scaled by g.
            if (mutant != SiteMutant.DropDoraScale) { ApplyHeadDelta(adapter, hidden, logits, rows, hiddenSize, vocabSize, pool, allowDora: true); var g = (Half*)doraG; float[]? ex = null; GOverrideForMeasurement?.TryGetValue(doraG, out ex); for (int r = 0; r < rows; r++) for (int v = 0; v < vocabSize; v++) logits[(long)r * vocabSize + v] *= ex is null ? (float)g[v] : ex[v]; }
            else ApplyHeadDelta(adapter, hidden, logits, rows, hiddenSize, vocabSize, pool, allowDora: true);
            return;
        }
        ApplyHeadDelta(adapter, hidden, logits, rows, hiddenSize, vocabSize, pool, allowDora: false);
    }

    private static void ApplyHeadDelta(ILoraAdapter? adapter, float* hidden, float* logits, int rows, int hiddenSize, int vocabSize, ComputeThreadPool? pool, bool allowDora)
    {
        var mutant = Mutant;
        if (mutant == SiteMutant.HeadIgnoreScale && adapter is not null) adapter = new ScaledLoraAdapter(adapter, adapter.Rank / adapter.Alpha);
        if (mutant == SiteMutant.HeadRowShift && rows > 1) { LoraProjection.Apply(adapter, LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite, hidden, logits + vocabSize, rows - 1, hiddenSize, vocabSize, pool, allowDora: allowDora); return; }
        LoraProjection.Apply(adapter, LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite, hidden, logits, rows, hiddenSize, vocabSize, pool, allowDora: allowDora);
    }

    /// <summary>Reads one F32 / F16 / BF16 factor element.</summary>
    internal static float ReadFactor(nint basePtr, LoraWeightDType dt, long index) => dt switch
    {
        LoraWeightDType.F32 => ((float*)basePtr)[index],
        LoraWeightDType.F16 => (float)((Half*)basePtr)[index],
        LoraWeightDType.BF16 => BitConverter.UInt32BitsToSingle((uint)((ushort*)basePtr)[index] << 16),
        // Q8_0 (#2334): one 34-byte block per 32 consecutive elements of the row-major tensor (f16 scale + 32 int8); the flat element index addresses it directly, so a single
        // token's column of the [rank, vocab] down factor is read without dequantising (or expanding) the factor.
        LoraWeightDType.Q8_0 => (float)*(Half*)((byte*)basePtr + (index >> 5) * 34) * ((sbyte*)((byte*)basePtr + (index >> 5) * 34 + 2))[index & 31],
        _ => throw new LoraNotSupportedException($"The embedding LoRA site holds {dt} factors; only F32, F16, BF16 and Q8_0 are read per token."),
    };
}
