using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Core.Lora;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;

namespace DotLLM.Models.Architectures;

/// <summary>
/// DoRA (<c>use_dora=true</c>) at the two MODEL-level LoRA sites (#2334): the per-feature scale <c>g = m / ||W0 + s * dW||</c> of the token embedding and of the LM head, computed once per
/// (adapter, effective scale) at admission. Backend-neutral: GPU hosts upload the returned vector, the CPU host stores it F16 and applies it.
/// </summary>
/// <remarks>
/// <para>
/// peft 0.18.1 (<c>DoraEmbeddingVariant</c> / <c>DoraLinearLayer</c>, verified against real peft by <c>scripts/lora/peft_embedding_lmhead_oracle.py</c>):
/// </para>
/// <list type="bullet">
/// <item>Embedding (<c>fan_in_fan_out=True</c>): the table <c>W [vocab, hidden]</c> is transposed, so the norm runs over the VOCAB axis, one value per HIDDEN column:
/// <c>g[h] = m[h] / sqrt(sum_t (W[t,h] + s * dW[t,h])^2)</c>, <c>dW[t,:] = A[:, :] . B[:, t]</c>. The adapted row is <c>g (.) (W[t] + s * dW[t])</c>, then the host's embedding scale
/// (peft applies <c>embed_scale</c> AFTER the norm, to the DoRA result too).</item>
/// <item>LM head (an ordinary Linear): one value per VOCAB row, the norm over the hidden axis: <c>g[v] = m[v] / ||W[v,:] + s * dW[v,:]||</c>; the adapted logits are
/// <c>g (.) (W h + s A (B h))</c>.</item>
/// </list>
/// <para>
/// The base table is read once, row by row, through the kernels' own dequantizers and never expanded or copied. Accumulation is F32 per row and F64 across rows (a vocabulary of 10^5-10^6 rows
/// reduced in F32 would lose the low bits of the norm); the result is a per-feature vector, not tensor storage.
/// </para>
/// </remarks>
public static unsafe class ModelSiteDora
{
    /// <summary>The base-table storage types a row decode reads exactly (the same allow-list as the dense DoRA sites).</summary>
    /// <param name="qt">Base table type.</param>
    /// <returns>Whether <see cref="Dequantize.ToFloat32"/> decodes a row of this type from a row pointer.</returns>
    public static bool IsRowDecodable(QuantizationType qt) => qt is
        QuantizationType.F32 or QuantizationType.F16 or QuantizationType.BF16 or QuantizationType.Q8_0 or QuantizationType.Q4_0 or QuantizationType.Q4_1
        or QuantizationType.Q5_0 or QuantizationType.Q5_1 or QuantizationType.Q2_K or QuantizationType.Q3_K or QuantizationType.Q4_K or QuantizationType.Q5_K
        or QuantizationType.Q6_K or QuantizationType.IQ4_NL or QuantizationType.IQ4_XS;

    /// <summary>
    /// <c>g</c> of a model site read through <paramref name="adapter"/> (its own rank and scale, <see cref="LoraAdapterMath"/>).
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="site"><see cref="LoraAdapter.EmbedTokensSite"/> or <see cref="LoraAdapter.LmHeadSite"/>.</param>
    /// <param name="table">Base table pointer: <c>[vocab, hidden]</c> row-major (the embedding table, or the head weight; for a tied checkpoint both are the same table).</param>
    /// <param name="qt">Storage type of <paramref name="table"/>.</param>
    /// <param name="vocab">Vocabulary size (rows).</param>
    /// <param name="hidden">Hidden size (columns).</param>
    /// <param name="pool">Row-parallel pool for the head pass, or null.</param>
    /// <returns>The <c>g</c> vector: <paramref name="hidden"/> floats for the embedding, <paramref name="vocab"/> floats for the head.</returns>
    public static float[] ComputeG(ILoraAdapter adapter, string site, nint table, QuantizationType qt, int vocab, int hidden, ComputeThreadPool? pool = null)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        var w = adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, site)
            ?? throw new ArgumentException($"Adapter '{adapter.Name}' has no '{site}' site.", nameof(site));
        return ComputeG(in w, site, table, qt, vocab, hidden, LoraAdapterMath.SiteRank(adapter, in w), LoraAdapterMath.SiteScale(adapter, in w), pool);
    }

    /// <summary>
    /// <c>g</c> of a model site with an explicit rank and scale.
    /// </summary>
    /// <param name="site">The site's factors and magnitude vector (<see cref="LoraLayerWeights.MagnitudeHandle"/>, F32, <c>hidden</c> floats for the embedding / <c>vocab</c> for the head).</param>
    /// <param name="siteName"><see cref="LoraAdapter.EmbedTokensSite"/> or <see cref="LoraAdapter.LmHeadSite"/>.</param>
    /// <param name="table">Base table pointer, <c>[vocab, hidden]</c> row-major.</param>
    /// <param name="qt">Storage type of <paramref name="table"/>.</param>
    /// <param name="vocab">Vocabulary size.</param>
    /// <param name="hidden">Hidden size.</param>
    /// <param name="rank">The site's LoRA rank.</param>
    /// <param name="scale">The site's effective scale (<c>alpha / rank</c>, or its own).</param>
    /// <param name="pool">Row-parallel pool for the head pass, or null.</param>
    /// <returns>The <c>g</c> vector (see the other overload).</returns>
    /// <exception cref="LoraNotSupportedException">The table type is not row-decodable, or the site has no magnitude vector.</exception>
    /// <exception cref="LoraNotSupportedException">A zero / non-finite norm, or a <c>g</c> beyond F16 range (the host stores it F16).</exception>
    public static float[] ComputeG(in LoraLayerWeights site, string siteName, nint table, QuantizationType qt, int vocab, int hidden, int rank, float scale, ComputeThreadPool? pool = null)
    {
        if (!IsRowDecodable(qt))
            throw new LoraNotSupportedException($"DoRA: the '{siteName}' base table is stored as {qt}, which a row decode does not read exactly (per-tensor scale outside the row, or a packed format); refused rather than run as plain LoRA.");
        if (table == 0) throw new ArgumentOutOfRangeException(nameof(table), "Table, vocabulary, hidden size and rank must be set.");
        long rowBytes = Dequantize.RowByteSize(hidden, qt);
        return ComputeG(in site, siteName, (row, dst) => Dequantize.ToFloat32(table + (nint)(row * rowBytes), hidden, qt, dst), vocab, hidden, rank, scale, pool, kernelTable: table, kernelQt: qt);
    }

    /// <summary>A decoder of one base-table row (token embedding row, or LM-head row, both in the UNROTATED hidden basis) into <c>hidden</c> floats.</summary>
    /// <param name="row">Row (token) index.</param>
    /// <param name="dst">Destination, <c>hidden</c> floats.</param>
    public delegate void RowReader(int row, Span<float> dst);

    /// <summary>
    /// <c>g</c> of a model site whose base table is not a plain row-addressable GGUF tensor (the Neutrino-2 tiered vocabulary): the rows are streamed through <paramref name="readRow"/> one at a time,
    /// so no dense copy of the table is ever held. <paramref name="readRow"/> must be safe to call from several threads.
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="site">Embedding or head site.</param>
    /// <param name="readRow">Row decoder.</param>
    /// <param name="vocab">Vocabulary size.</param>
    /// <param name="hidden">Hidden size.</param>
    /// <param name="pool">Unused; rows are decoded in parallel on the thread pool.</param>
    public static float[] ComputeG(ILoraAdapter adapter, string site, RowReader readRow, int vocab, int hidden, ComputeThreadPool? pool = null)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        var w = adapter.GetLayerWeights(LoraAdapter.ModelLayerIndex, site)
            ?? throw new ArgumentException($"Adapter '{adapter.Name}' has no '{site}' site.", nameof(site));
        return ComputeG(in w, site, readRow, vocab, hidden, LoraAdapterMath.SiteRank(adapter, in w), LoraAdapterMath.SiteScale(adapter, in w), pool);
    }

    /// <inheritdoc cref="ComputeG(ILoraAdapter, string, RowReader, int, int, ComputeThreadPool?)"/>
    /// <param name="site">The site's factors and magnitude vector.</param>
    /// <param name="siteName">Embedding or head site.</param>
    /// <param name="readRow">Row decoder.</param>
    /// <param name="vocab">Vocabulary size.</param>
    /// <param name="hidden">Hidden size.</param>
    /// <param name="rank">Site rank.</param>
    /// <param name="scale">Effective scale.</param>
    /// <param name="pool">Row-parallel pool for the pointer head pass, or null.</param>
    /// <param name="kernelTable">When set (the GGUF path), the head norm pass uses the vectorised kernel over this table.</param>
    /// <param name="kernelQt">Storage type of <paramref name="kernelTable"/>.</param>
    public static float[] ComputeG(in LoraLayerWeights site, string siteName, RowReader readRow, int vocab, int hidden, int rank, float scale, ComputeThreadPool? pool = null, nint kernelTable = 0, QuantizationType kernelQt = default)
    {
        if (!site.HasMagnitude) throw new LoraNotSupportedException($"DoRA: the '{siteName}' site has no magnitude vector.");
        if (vocab <= 0 || hidden <= 0 || rank <= 0) throw new ArgumentOutOfRangeException(nameof(vocab), "Vocabulary, hidden size and rank must be set.");
        bool embedding = siteName == LoraAdapter.EmbedTokensSite;
        if (!embedding && siteName != LoraAdapter.LmHeadSite) throw new ArgumentException($"'{siteName}' is not a model site.", nameof(siteName));
        int features = embedding ? hidden : vocab;
        if (embedding ? (site.InputDim != vocab || site.OutputDim != hidden) : (site.InputDim != hidden || site.OutputDim != vocab))
            throw new InvalidOperationException($"DoRA: the '{siteName}' factors are {site.InputDim}x{site.OutputDim}, the model table is {vocab}x{hidden}.");

        var norms = new float[features];
        if (embedding) ColumnNorms(in site, readRow, vocab, hidden, rank, scale, norms);
        else if (kernelTable != 0)
            fixed (float* n = norms)
                DoraScale.ComputeRowNorms((byte*)kernelTable, kernelQt, vocab, hidden, (void*)site.AHandle, site.ResolvedAWeightDType, (void*)site.BHandle, site.WeightDType, rank, scale, n, pool);
        else HeadNorms(in site, readRow, vocab, hidden, rank, scale, norms);

        var g = new float[features];
        var st = DoraGRule.Resolve($"'{siteName}' feature", norms, new ReadOnlySpan<float>((float*)site.MagnitudeHandle, features), g);   // shared zero-norm rule (#2375)
        if (DoraGRule.Report(siteName, "model site", st.ZeroRows > 0 ? [(siteName, st)] : []) is { } zr) Console.Error.WriteLine(zr);
        return g;
    }

    /// <summary>Per-hidden-column L2 norm of <c>W0 + s * dW</c> over the vocabulary axis, streaming the table once.</summary>
    private static void ColumnNorms(in LoraLayerWeights site, RowReader readRow, int vocab, int hidden, int rank, float scale, float[] norms)
    {
        // up factor A [hidden, rank] widened once (hidden * rank floats, transient); down factor B [rank, vocab] is read per token column.
        var aF = new float[(long)hidden * rank];
        var aDt = site.ResolvedAWeightDType;
        for (long i = 0; i < aF.Length; i++) aF[i] = ModelSiteLora.ReadFactor(site.AHandle, aDt, i);
        var bDt = site.WeightDType;
        nint bHandle = site.BHandle;

        int chunk = Math.Max(1, vocab / (Environment.ProcessorCount * 4));
        int chunks = (vocab + chunk - 1) / chunk;
        var partials = new double[chunks][];
        Parallel.For(0, chunks, c =>
        {
            var acc = new double[hidden];
            float[] row = ArrayPool<float>.Shared.Rent(hidden), coef = ArrayPool<float>.Shared.Rent(rank);
            try
            {
                int hi = Math.Min(vocab, (c + 1) * chunk);
                for (int t = c * chunk; t < hi; t++)
                {
                    readRow(t, row.AsSpan(0, hidden));
                    for (int k = 0; k < rank; k++) coef[k] = ModelSiteLora.ReadFactor(bHandle, bDt, (long)k * vocab + t);
                    var cs = new ReadOnlySpan<float>(coef, 0, rank);
                    for (int o = 0; o < hidden; o++)
                    {
                        float w = row[o] + scale * TensorPrimitives.Dot(new ReadOnlySpan<float>(aF, o * rank, rank), cs);
                        acc[o] += (double)w * w;
                    }
                }
            }
            finally { ArrayPool<float>.Shared.Return(row); ArrayPool<float>.Shared.Return(coef); }
            partials[c] = acc;
        });
        for (int o = 0; o < hidden; o++)
        {
            double s = 0;
            for (int c = 0; c < chunks; c++) s += partials[c][o];
            norms[o] = (float)Math.Sqrt(s);
        }
    }

    /// <summary>Per-vocab-row L2 norm of <c>W0[v] + s * (A[v, :] B)</c> (head site: B <c>[rank, hidden]</c>, A <c>[vocab, rank]</c>), rows decoded through <paramref name="readRow"/>.</summary>
    private static void HeadNorms(in LoraLayerWeights site, RowReader readRow, int vocab, int hidden, int rank, float scale, float[] norms)
        => RowNorms(in site, readRow, vocab, hidden, rank, scale, 1f, norms);

    /// <summary>
    /// Per-row L2 norm of <c>baseScale * W0[o] + s * (A[o, :] B)</c> over the INPUT axis for any linear site whose base rows come from <paramref name="readRow"/> (the LM head, and the Neutrino-2 layer sites of Inkling 2,
    /// #2516): factors <c>A [rows, rank]</c>, <c>B [rank, cols]</c>. The base row is never copied beyond one transient row buffer per worker.
    /// </summary>
    /// <param name="site">The site's factors.</param>
    /// <param name="readRow">Base-row decoder (the unrotated basis).</param>
    /// <param name="rows">Output features.</param>
    /// <param name="cols">Input features.</param>
    /// <param name="rank">The site's rank.</param>
    /// <param name="scale">The site's effective <c>s</c>.</param>
    /// <param name="baseScale">The per-tensor factor the host multiplies the base output by (1 when none).</param>
    /// <param name="norms">Destination, <paramref name="rows"/> floats.</param>
    internal static void RowNorms(in LoraLayerWeights site, RowReader readRow, int rows, int cols, int rank, float scale, float baseScale, Span<float> norms)
    {
        var bF = new float[(long)rank * cols];
        var bDt = site.WeightDType;
        for (long i = 0; i < bF.Length; i++) bF[i] = ModelSiteLora.ReadFactor(site.BHandle, bDt, i);
        var aDt = site.ResolvedAWeightDType;
        nint aHandle = site.AHandle;
        float[] result = new float[rows];
        int chunk = Math.Max(1, rows / (Environment.ProcessorCount * 8));
        Parallel.For(0, (rows + chunk - 1) / chunk, c =>
        {
            float[] row = ArrayPool<float>.Shared.Rent(cols), coef = ArrayPool<float>.Shared.Rent(rank);
            try
            {
                int hi = Math.Min(rows, (c + 1) * chunk);
                for (int v = c * chunk; v < hi; v++)
                {
                    readRow(v, row.AsSpan(0, cols));
                    if (baseScale != 1f) TensorPrimitives.Multiply(row.AsSpan(0, cols), baseScale, row.AsSpan(0, cols));
                    for (int k = 0; k < rank; k++) coef[k] = scale * ModelSiteLora.ReadFactor(aHandle, aDt, (long)v * rank + k);
                    for (int k = 0; k < rank; k++) TensorPrimitives.MultiplyAdd(new ReadOnlySpan<float>(bF, k * cols, cols), coef[k], row.AsSpan(0, cols), row.AsSpan(0, cols));
                    result[v] = MathF.Sqrt(TensorPrimitives.SumOfSquares(new ReadOnlySpan<float>(row, 0, cols)));
                }
            }
            finally { ArrayPool<float>.Shared.Return(row); ArrayPool<float>.Shared.Return(coef); }
        });
        result.CopyTo(norms);
    }
}
