using DotLLM.Core.Models;
using DotLLM.Cpu.Kernels;

namespace DotLLM.Models.Architectures;

/// <summary>
/// Byte accounting of one Qwen4-Exp sequence's state, split by owner so a memory planner can size it:
/// the fixed recurrent part (<see cref="Gdn"/> — ~113 MiB on the released model — and <see cref="Ple"/>) and the parts that
/// grow with context (<see cref="IndexerPooled"/> pooled keys, <see cref="Kv"/> QSA K/V rows) plus the constant
/// <see cref="IndexerTail"/> (raw keys of the incomplete pool block).
/// </summary>
/// <param name="Gdn">Gated-DeltaNet conv + associative-memory state of every GDN layer (constant).</param>
/// <param name="Ple">PLE hash window + dilated-conv history (constant).</param>
/// <param name="IndexerPooled">Pooled indexer keys of the complete blocks (grows with context).</param>
/// <param name="IndexerTail">Raw-key tail block buffers of the QSA layers (constant).</param>
/// <param name="Kv">QSA K/V rows (grows with context); lives in the engine KV cache when one is supplied.</param>
public readonly record struct Qwen4ExpStateBytes(long Gdn, long Ple, long IndexerPooled, long IndexerTail, long Kv)
{
    /// <summary>Sum of all parts.</summary>
    public long Total => Gdn + Ple + IndexerPooled + IndexerTail + Kv;

    /// <summary>The part that does not grow with context (what a checkpoint copies besides the tails).</summary>
    public long Fixed => Gdn + Ple + IndexerTail;

    /// <summary>
    /// Logical size of a sequence state that has consumed <paramref name="contextLength"/> tokens, derived from the model
    /// configuration alone (no model instance needed).
    /// </summary>
    /// <param name="config">A fully populated <see cref="DotLLM.Core.Configuration.Architecture.Qwen4Exp"/> configuration.</param>
    /// <param name="contextLength">Tokens consumed.</param>
    public static Qwen4ExpStateBytes Estimate(ModelConfig config, int contextLength)
        => Estimate(config, contextLength, DotLLM.Core.Configuration.KvCacheDType.F32, DotLLM.Core.Configuration.KvCacheDType.F32, 0);

    /// <summary>
    /// Like <see cref="Estimate(ModelConfig, int)"/> with the QSA K/V rows in an in-place TurboQuant cache (#2299): per QSA layer and side the packed codes
    /// (<c>TurboQuantLayout.CodeBytesPerLayer</c>, guard word included) plus the norms, i.e. exactly what <c>TurboQuantInPlaceKvCache.AllocatedBytes</c>
    /// allocates. No fp32 window and no decoded copy exist, so nothing else is charged.
    /// </summary>
    /// <param name="config">A fully populated <see cref="DotLLM.Core.Configuration.Architecture.Qwen4Exp"/> configuration.</param>
    /// <param name="contextLength">Tokens consumed.</param>
    /// <param name="bits">TurboQuant bits per coordinate.</param>
    /// <param name="norm">Norm storage format (default <c>TurboQuantLayout.DefaultNorm</c>).</param>
    /// <param name="includeMtpHead">Add the MTP head cells (see the KvCacheConfig overload).</param>
    public static Qwen4ExpStateBytes EstimateTurboQuant(ModelConfig config, int contextLength, int bits, DotLLM.Core.Attention.TqNormFormat? norm = null, bool includeMtpHead = false)
        => EstimateTurboQuant(config, contextLength,
            new DotLLM.Core.Configuration.KvCacheConfig(DotLLM.Core.Configuration.KvCacheDType.TurboQuant, DotLLM.Core.Configuration.KvCacheDType.TurboQuant, 0, bits), norm, includeMtpHead);

    /// <summary>
    /// The request-shaped form: each side is charged its OWN format, so a mixed pair (one side TurboQuant, the other F32 / Q8_0 / Q4_0; refused today, but the
    /// estimate must not under-charge it) pays codes + norms for the TurboQuant side and the full F32 / quantised rows for the other. With
    /// <paramref name="includeMtpHead"/> the MTP head's cells are added to <see cref="Qwen4ExpStateBytes.Kv"/>: one more layer of the same geometry, held in
    /// the trunk's format and allocated EAGERLY at the full <paramref name="contextLength"/> (520 B/token at tq4 on the released geometry).
    /// </summary>
    /// <param name="config">A fully populated <see cref="DotLLM.Core.Configuration.Architecture.Qwen4Exp"/> configuration.</param>
    /// <param name="contextLength">Tokens consumed (and the head's cell capacity).</param>
    /// <param name="kv">The KV request.</param>
    /// <param name="norm">TurboQuant norm format.</param>
    /// <param name="includeMtpHead">Whether an MTP head is attached.</param>
    public static Qwen4ExpStateBytes EstimateTurboQuant(ModelConfig config, int contextLength, DotLLM.Core.Configuration.KvCacheConfig kv,
                                                        DotLLM.Core.Attention.TqNormFormat? norm = null, bool includeMtpHead = false)
    {
        var rest = Estimate(config, contextLength);
        var layout = config.HybridLayout!;
        long kvBytes = 0;
        int headKvHeads = 0;
        long Side(DotLLM.Core.Configuration.KvCacheDType t, int kvHeads)
        {
            if (t == DotLLM.Core.Configuration.KvCacheDType.TurboQuant)
            {
                var l = new DotLLM.Core.Attention.TurboQuantLayout(config.HeadDim, kvHeads, kv.TurboQuantBits, norm ?? DotLLM.Core.Attention.TurboQuantLayout.DefaultNorm);
                return l.CodeBytesPerLayer(contextLength) + l.NormBytesPerLayer(contextLength);
            }
            int stride = kvHeads * config.HeadDim;
            long row = t == DotLLM.Core.Configuration.KvCacheDType.F32 ? (long)stride * sizeof(float) : DotLLM.Cpu.Kernels.KvQuantize.QuantizedRowBytes(stride, t);
            return row * contextLength;
        }
        for (int il = 0; il < config.NumLayers; il++)
        {
            if (layout.LayerKind[il] == HybridLayerKind.GatedDeltaNet) continue;
            int kvHeads = layout.HeadCountKv[il];
            if (headKvHeads == 0) headKvHeads = kvHeads;
            kvBytes += Side(kv.KeyDType, kvHeads) + Side(kv.ValueDType, kvHeads);
        }
        if (includeMtpHead && headKvHeads > 0)
            kvBytes += Side(kv.KeyDType, headKvHeads) + Side(kv.ValueDType, headKvHeads);
        return rest with { Kv = kvBytes };
    }

    /// <summary>
    /// Like <see cref="Estimate(ModelConfig, int)"/> with the QSA K/V rows stored in a quantised engine KV cache (#841): rows older than
    /// the fp32 <paramref name="windowSize"/> take <c>QuantizedRowBytes</c> per K and per V row, the newest <paramref name="windowSize"/>
    /// rows (and, for the cache, nothing else) stay fp32. A dtype of <c>F32</c> keeps that side in fp32.
    /// </summary>
    /// <param name="config">A fully populated <see cref="DotLLM.Core.Configuration.Architecture.Qwen4Exp"/> configuration.</param>
    /// <param name="contextLength">Tokens consumed.</param>
    /// <param name="keyDType">K storage type.</param>
    /// <param name="valueDType">V storage type.</param>
    /// <param name="windowSize">fp32 window rows of the quantised cache (0 = every row quantised).</param>
    public static Qwen4ExpStateBytes Estimate(ModelConfig config, int contextLength,
                                              DotLLM.Core.Configuration.KvCacheDType keyDType,
                                              DotLLM.Core.Configuration.KvCacheDType valueDType, int windowSize)
    {
        ArgumentNullException.ThrowIfNull(config);
        if (config.Qwen4Exp is not { } q4 || config.GdnConfig is not { } gdn || config.HybridLayout is not { } layout)
            throw new ArgumentException("A fully populated Architecture.Qwen4Exp configuration is required.", nameof(config));
        if (contextLength < 0) throw new ArgumentOutOfRangeException(nameof(contextLength));

        int numGdn = 0, numQsa = 0;
        long kvBytes = 0;
        int window = Math.Min(Math.Max(windowSize, 0), contextLength);
        for (int il = 0; il < config.NumLayers; il++)
        {
            if (layout.LayerKind[il] == HybridLayerKind.GatedDeltaNet) numGdn++;
            else
            {
                numQsa++;
                int stride = layout.HeadCountKv[il] * config.HeadDim;
                long kRow = keyDType == DotLLM.Core.Configuration.KvCacheDType.F32 ? (long)stride * sizeof(float) : DotLLM.Cpu.Kernels.KvQuantize.QuantizedRowBytes(stride, keyDType);
                long vRow = valueDType == DotLLM.Core.Configuration.KvCacheDType.F32 ? (long)stride * sizeof(float) : DotLLM.Cpu.Kernels.KvQuantize.QuantizedRowBytes(stride, valueDType);
                bool quantized = kRow != (long)stride * sizeof(float) || vRow != (long)stride * sizeof(float);
                // quantised store sized for every row (as QuantizedKvCache allocates it) + the fp32 ring window
                kvBytes += (kRow + vRow) * contextLength + (quantized ? (long)window * stride * 2 * sizeof(float) : 0);
            }
        }

        long gdnBytes = (long)numGdn * (gdn.ConvStateElements + gdn.StateElements) * sizeof(float);
        long ple = 0;
        if (q4.Ple is { } p)
            ple = p.Layers.Count * ((long)(p.NgramSize - 1) * sizeof(int)
                  + (long)(p.ConvKernel - 1) * p.NgramSize * q4.HyperConnectionCount * config.HiddenSize * sizeof(float));
        long pooled = (long)numQsa * (contextLength / q4.IndexerBlockSize) * q4.IndexerKeyLength * sizeof(float);
        long tail = (long)numQsa * q4.IndexerBlockSize * q4.IndexerKeyLength * sizeof(float);
        return new Qwen4ExpStateBytes(gdnBytes, ple, pooled, tail, kvBytes);
    }
}

/// <summary>
/// Per-sequence state of a <see cref="Qwen4ExpTransformerModel"/>: the Gated-DeltaNet recurrent state of every GDN layer, the
/// PLE hash window + dilated-conv history, and each QSA layer's pooled-indexer-key cache (plus its K/V rows when no engine
/// <see cref="DotLLM.Core.Attention.IKvCache"/> carries them). One instance per sequence; chunked prefill, token-by-token
/// decode and the scheduler's interleaved <see cref="IModel.ForwardBatch"/> all thread it.
/// </summary>
/// <remarks>
/// It implements <see cref="IGdnState"/> so the continuous-batch scheduler (which routes a recurrent sequence state through
/// <see cref="SequenceForwardRequest.GdnState"/>) carries it without any scheduler change. All tensor storage is native
/// memory; dispose it when the sequence ends.
/// </remarks>
public sealed class Qwen4ExpSequenceState : IGdnState
{
    internal GdnStateCache Gdn { get; }
    internal Qwen4ExpPleState?[] Ple { get; }
    internal Qwen4ExpQsaState?[] Qsa { get; }

    /// <summary>Tokens consumed so far (the next position).</summary>
    public int Length { get; internal set; }

    /// <inheritdoc/>
    public int NumGdnLayers => Gdn.NumGdnLayers;

    internal Qwen4ExpSequenceState(GdnStateCache gdn, Qwen4ExpPleState?[] ple, Qwen4ExpQsaState?[] qsa)
    {
        Gdn = gdn; Ple = ple; Qsa = qsa;
    }

    /// <inheritdoc/>
    public void Reset()
    {
        Gdn.Reset();
        foreach (var p in Ple) p?.Reset();
        foreach (var q in Qsa) q?.Reset();
        Length = 0;
    }

    /// <summary>
    /// Copies <paramref name="other"/> (same model geometry) into this state: GDN, PLE, the QSA indexers' pooled keys + tails
    /// and, when <paramref name="other"/> keeps them itself, its own K/V rows. K/V rows held by an engine KV cache are the
    /// cache's business. A full copy is what makes a checkpoint valid even when the live state has since moved to a
    /// different history (the text generator's cross-request prefix reuse), not just along one lineage.
    /// </summary>
    public void CopyFrom(Qwen4ExpSequenceState other)
    {
        ArgumentNullException.ThrowIfNull(other);
        if (other.Ple.Length != Ple.Length) throw new ArgumentException("state geometry mismatch.", nameof(other));
        other.Gdn.CopyTo(Gdn);
        for (int i = 0; i < Ple.Length; i++)
        {
            if (Ple[i] is { } p) p.CopyFrom(other.Ple[i]!);
            if (Qsa[i] is { } q) q.CopyFrom(other.Qsa[i]!);
        }
        Length = other.Length;
    }

    /// <summary>
    /// Captures this state into <paramref name="shell"/> (same model geometry) as a checkpoint, cheaply (#840): the GDN part
    /// (~113 MiB) is NOT copied: the shell takes this state's buffers and this state takes the shell's stale ones, lazily pointing
    /// at the shell (<see cref="GdnStateCache.DeferCopyFrom"/>), so the copy is fused into the next forward's first step. The QSA
    /// indexers / own K/V rows are delta-copied by content stamps, the small PLE window and the tails are copied. The shell must
    /// stay unmodified and undisposed while this state still defers from it (see <see cref="ReleaseSource"/>).
    /// </summary>
    internal void CaptureInto(Qwen4ExpSequenceState shell)
    {
        if (shell.Ple.Length != Ple.Length) throw new ArgumentException("state geometry mismatch.", nameof(shell));
        Gdn.MaterializePending();
        shell.Gdn.MaterializePending();
        shell.Gdn.SwapBuffersWith(Gdn);
        Gdn.DeferCopyFrom(shell.Gdn);
        for (int i = 0; i < Ple.Length; i++)
        {
            if (Ple[i] is { } p) shell.Ple[i]!.CopyFrom(p);
            if (Qsa[i] is { } q) shell.Qsa[i]!.CopyFrom(q);
        }
        shell.Length = Length;
    }

    /// <summary>
    /// Rolls this state back to <paramref name="shell"/> (a <see cref="CaptureInto"/> checkpoint, which stays valid and can be
    /// restored again): GDN is deferred (no copy; fused into the next forward), the rest delta-copied.
    /// </summary>
    internal void RestoreFrom(Qwen4ExpSequenceState shell)
    {
        if (shell.Ple.Length != Ple.Length) throw new ArgumentException("state geometry mismatch.", nameof(shell));
        Gdn.DeferCopyFrom(shell.Gdn);
        for (int i = 0; i < Ple.Length; i++)
        {
            if (Ple[i] is { } p) p.CopyFrom(shell.Ple[i]!);
            if (Qsa[i] is { } q) q.CopyFrom(shell.Qsa[i]!);
        }
        Length = shell.Length;
    }

    /// <summary>
    /// Completes any lazy GDN copy that still reads from <paramref name="shell"/> (call before the shell is reused or freed). When
    /// nothing has consumed it yet (the usual restore-then-dispose) the buffers are exchanged instead of copied: the released shell's
    /// content is dead anyway.
    /// </summary>
    internal void ReleaseSource(Qwen4ExpSequenceState shell)
    {
        if (!Gdn.IsPendingOn(shell.Gdn)) return;
        if (!Gdn.TryTakeSourceBuffers(shell.Gdn)) Gdn.MaterializePending();
    }

    /// <summary>
    /// Resident bytes split by owner (allocation sizes, including growth headroom and any row-snapshot scratch).
    /// <see cref="Qwen4ExpStateBytes.Kv"/> is the state's OWN K/V store (zero when an engine KV cache carries the rows).
    /// </summary>
    public Qwen4ExpStateBytes ResidentBytes
    {
        get
        {
            long ple = 0, pooled = 0, kv = 0, tail = 0;
            foreach (var p in Ple) ple += p?.Bytes ?? 0;
            foreach (var q in Qsa)
            {
                if (q is null) continue;
                kv += q.Bytes - q.Indexer.Bytes;
                pooled += q.Indexer.PooledBytes;
                tail += q.Indexer.Bytes - q.Indexer.PooledBytes;
            }
            return new Qwen4ExpStateBytes(Gdn.AllocatedBytes, ple, pooled, tail, kv);
        }
    }

    /// <summary>Total resident bytes (see <see cref="ResidentBytes"/>).</summary>
    public long Bytes => ResidentBytes.Total;

    /// <inheritdoc/>
    public void Dispose()
    {
        Gdn.Dispose();
        foreach (var p in Ple) p?.Dispose();
        foreach (var q in Qsa) q?.Dispose();
    }
}
