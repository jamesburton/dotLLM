using DotLLM.Core.Lora;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// CUDA application of the two MODEL-level LoRA sites (embedding and LM head; #2173 / #2332 / #2344), shared by every CUDA host. The factors are the F16 device buffers of a
/// <see cref="CudaLoraWeightsF16"/> (which enumerates the adapter, so its <c>(LoraAdapter.ModelLayerIndex, site)</c> entries are staged like any other); this class owns the stage-1 scratch
/// and the two apply paths, so a host adds a call at its embedding and a call after its head GEMM and nothing else.
/// <list type="bullet">
/// <item><description><b>Embedding</b>: <c>lora_embed_gather_f16</c> copies the F16 down factor's column of each token EXACTLY into an F32 tmp (never the BF16 default: it would round an exact
/// value), then the stage-2 apply kernel of the LoRA delta family adds <c>scale * A tmp</c> to the hidden rows (F32 stream: <c>lora_delta_a_apply_f16</c>; F16 stream: <c>lora_delta_a_apply_f16act</c>),
/// before any embedding scale. No vocab-wide buffer exists at any point.</description></item>
/// <item><description><b>Head</b>: the ordinary fused low-rank kernel on the final-normed rows, <c>logits += scale * A (B h)</c>, on the RAW head output, before any divisor or soft-cap.</description></item>
/// </list>
/// A site whose own scale is 0 launches nothing, so the output is bit-identical to the base run. Any rank; each site at its own rank and scale.
/// </summary>
internal sealed unsafe class CudaModelSiteLora : IDisposable
{
    /// <summary>Test seam: a deliberately wrong delta. <see cref="None"/> in production.</summary>
    internal enum Mutant
    {
        None,
        /// <summary>The embedding delta is not applied.</summary>
        DropEmbedding,
        /// <summary>The head delta is not applied.</summary>
        DropHead,
        /// <summary>The embedding gathers the column of token + 1.</summary>
        EmbeddingWrongToken,
        /// <summary>The embedding reads the down factor row-major (<c>B[token, r]</c>) instead of column <c>B[:, token]</c>.</summary>
        EmbeddingRowMajor,
        /// <summary>Both sites ignore their scale (apply with 1).</summary>
        ScaleIgnored,
        /// <summary>The head reads its up factor with the wrong stride (rank - 1).</summary>
        HeadWrongARank,
        /// <summary>Both deltas are added twice.</summary>
        ApplyTwice,
        /// <summary>The embedding reads its up factor <c>A [hidden, rank]</c> with the wrong stride (rank - 1).</summary>
        EmbeddingWrongARank,
        /// <summary>The embedding delta joins AFTER the embedding scale (Gemma's sqrt(hidden)) instead of before it. Inert on a host without one.</summary>
        EmbeddingAfterScale,
    }

    private readonly CudaKernels _kernels;
    private nint _tmp;
    private long _tmpBytes;
    private const int CacheSize = 4;   // staged adapters kept (two adapters alternating in a batch do not re-stage on every switch)
    private readonly List<(ILoraAdapter Adapter, CudaLoraWeightsF16? Weights)> _cache = [];   // most recent last; Weights null = the adapter has no model-level site

    /// <summary>The active mutant.</summary>
    internal Mutant Mutation { get => _mutation != Mutant.None ? _mutation : TestOverride; set => _mutation = value; }
    private Mutant _mutation;

    /// <summary>Test seam: a mutant every instance applies (hosts create their applier lazily, so a test cannot reach it before the first adapter forward). <see cref="Mutant.None"/> in production; tests run serially (CUDA collection).</summary>
    internal static Mutant TestOverride { get; set; }

    /// <summary>Delta launches issued (test observable: a scale-0 or absent site must not count).</summary>
    internal long Launches { get; private set; }

    /// <summary>Creates the scratch owner for one host.</summary>
    /// <param name="kernels">The host's kernels.</param>
    public CudaModelSiteLora(CudaKernels kernels) { _kernels = kernels; }

    /// <summary>True for the two model-level site names.</summary>
    /// <param name="proj">Projection name.</param>
    public static bool IsModelSite(string proj) => proj is LoraAdapter.EmbedTokensSite or LoraAdapter.LmHeadSite;

    /// <summary>Stages only the two model-level sites of <paramref name="adapter"/> as F16 factors (null when the adapter carries neither).</summary>
    /// <param name="adapter">The adapter.</param>
    public static CudaLoraWeightsF16? StageSites(ILoraAdapter adapter)
        => LoraModelSites.HasAny(adapter) ? CudaLoraWeightsF16.Stage(adapter, IsModelSite) : null;

    /// <summary>Device bytes <see cref="StageSites"/> allocates.</summary>
    /// <param name="adapter">The adapter.</param>
    public static long PlannedSiteBytes(ILoraAdapter adapter) => LoraModelSites.HasAny(adapter) ? CudaLoraWeightsF16.PlannedBytes(adapter, IsModelSite) : 0;

    /// <summary>
    /// Stages (or finds) the model-level sites of <paramref name="adapter"/> and sizes the scratch for <paramref name="rows"/> rows, all before the forward enqueues anything. A no-op
    /// for an adapter without model-level sites. Throws (admission) with the previously staged adapters still live.
    /// </summary>
    /// <param name="adapter">The adapter of the forward about to run.</param>
    /// <param name="rows">Row count of the forward.</param>
    public void Stage(ILoraAdapter adapter, int rows)
    {
        int at = _cache.FindIndex(e => ReferenceEquals(e.Adapter, adapter));
        if (at < 0)
        {
            var w = StageSites(adapter);
            _cache.Add((adapter, w));
            if (_cache.Count > CacheSize) { _cache[0].Weights?.Dispose(); _cache.RemoveAt(0); }
        }
        else if (at != _cache.Count - 1)
        {
            var hit = _cache[at]; _cache.RemoveAt(at); _cache.Add(hit);
        }
        if (_cache[^1].Weights is not null) EnsureScratch(adapter, rows);
    }

    /// <summary>The staged model-site factors of <paramref name="adapter"/> (null when it has none or was not staged).</summary>
    /// <param name="adapter">The adapter of the forward in flight (null yields null).</param>
    public CudaLoraWeightsF16? Lookup(ILoraAdapter? adapter)
    {
        if (adapter is null) return null;
        for (int i = _cache.Count - 1; i >= 0; i--)
            if (ReferenceEquals(_cache[i].Adapter, adapter)) return _cache[i].Weights;
        return null;
    }

    /// <summary>Device bytes of the staged factors of every cached adapter.</summary>
    public long DeviceBytes { get { long b = 0; foreach (var (_, w) in _cache) b += w?.DeviceBytes ?? 0; return b; } }

    /// <summary>Frees the staged factors of an adapter the registry released (call on the model's own thread).</summary>
    /// <param name="released">The released adapter (or a view of it).</param>
    public void Release(ILoraAdapter released)
    {
        for (int i = _cache.Count - 1; i >= 0; i--)
            if (LoraAdapterLifetime.SameAdapter(_cache[i].Adapter, released)) { _cache[i].Weights?.Dispose(); _cache.RemoveAt(i); }
    }

    /// <summary>True when the kernels a model-site LoRA needs are loaded; throws a stale-PTX message otherwise.</summary>
    /// <param name="host">Host name for the message.</param>
    /// <param name="f16Activations">The host's head runs on F16 activations (needs the F16-activation kernels too).</param>
    public void RequireKernels(string host, bool f16Activations)
    {
        if (!_kernels.HasLoraEmbedGather || !_kernels.HasLoraDeltaF16 || (f16Activations && !_kernels.HasLoraDeltaF16Act))
            throw new NotSupportedException($"{host}: embedding / LM-head LoRA needs lora_embed_gather.ptx, lora_delta_f16.ptx and lora_delta_f16act.ptx in the PTX directory (stale build); rebuild native/ptx.");
    }

    /// <summary>
    /// Sizes the F32 stage-1 scratch for <paramref name="rows"/> rows at the widest model-site rank of <paramref name="adapter"/>, admitted against free device memory. Call it while staging,
    /// before the forward enqueues anything, so a refusal never lands between two launches.
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="rows">Rows of the largest embedding / head call.</param>
    public void EnsureScratch(ILoraAdapter adapter, int rows)
    {
        int maxRank = 0;
        foreach (var site in new[] { LoraModelSites.Embedding(adapter), LoraModelSites.Head(adapter) })
            if (site is { } w) maxRank = Math.Max(maxRank, adapter.RankFor(in w));
        if (maxRank == 0) return;
        long need = Math.Max((long)Math.Max(rows, 1) * maxRank * sizeof(float), 4);
        if (_tmp != 0 && _tmpBytes >= need) return;
        CudaAdmission.EnsureFits($"model-site LoRA stage-1 scratch ({rows} rows x rank {maxRank})", need, releasedBytes: _tmpBytes,
            remedies: "Use a lower-rank adapter or a shorter prompt chunk, or free GPU memory");
        if (_tmp != 0) { CudaDriverApi.cuMemFree_v2(_tmp); _tmp = 0; _tmpBytes = 0; }
        CudaDriverApi.cuMemAlloc_v2(out _tmp, (nuint)need).ThrowOnError();
        _tmpBytes = need;
    }

    /// <summary>The <see cref="Mutant.EmbeddingAfterScale"/> mutant is active: a host that scales its embedding rows applies the delta after the scale instead of before it.</summary>
    internal bool EmbeddingAfterScaleMutant => Mutation == Mutant.EmbeddingAfterScale;

    /// <summary>
    /// Adds the embedding delta to the freshly gathered hidden rows: <c>hidden[t] += scale * A * B[:, token_t]</c>. A no-op without an embedding site or at scale 0.
    /// </summary>
    /// <param name="w">The staged model-site factors.</param>
    /// <param name="tokenIdsDevice">Device int32 token ids of the rows (the buffer the base embedding gather reads).</param>
    /// <param name="hidden">Device hidden rows <c>[rows, hidden]</c> holding the base embeddings.</param>
    /// <param name="hiddenIsF16">The hidden stream is F16 (else F32).</param>
    /// <param name="rows">Row count.</param>
    /// <param name="stream">Stream.</param>
    public void ApplyEmbedding(CudaLoraWeightsF16? w, nint tokenIdsDevice, nint hidden, bool hiddenIsF16, int rows, nint stream)
    {
        if (w is null || Mutation == Mutant.DropEmbedding) return;
        if (!w.TryGet(LoraAdapter.ModelLayerIndex, LoraAdapter.EmbedTokensSite, out nint a, out nint b, out int vocab, out int hiddenDim, out int rank, out float scale)) return;
        if (scale == 0f) return;   // bit-identical to the base lookup
        if (Mutation == Mutant.ScaleIgnored) scale = 1f;
        int gatherMutant = Mutation switch { Mutant.EmbeddingWrongToken => 1, Mutant.EmbeddingRowMajor => 2, _ => 0 };
        int rankA = Mutation == Mutant.EmbeddingWrongARank ? Math.Max(1, rank - 1) : rank;   // rankA != rank only under that mutant
        int passes = Mutation == Mutant.ApplyTwice ? 2 : 1;
        if (_tmpBytes < (long)rows * rank * sizeof(float))
            throw new InvalidOperationException("Model-site LoRA scratch was not sized (EnsureScratch) before the forward.");
        for (int p = 0; p < passes; p++)
        {
            _kernels.LaunchLoraEmbedGather(tokenIdsDevice, b, _tmp, vocab, rank, rows, stream, gatherMutant);
            if (hiddenIsF16) _kernels.LaunchLoraDeltaF16ActApply(_tmp, a, hidden, rows, hiddenDim, rankA, scale, stream, CudaKernels.LoraTmpMode.F32);
            else _kernels.LaunchLoraAApplyF16(_tmp, a, hidden, rows, hiddenDim, rankA, scale, stream);
            Launches++;
        }
    }

    /// <summary>
    /// Adds the LM-head delta to the raw logits: <c>logits += scale * A (B x)</c> over the final-normed rows <paramref name="x"/>. Call it before any divisor / soft-cap.
    /// A no-op without a head site or at scale 0. Both operands share one dtype (F32 or F16).
    /// </summary>
    /// <param name="w">The staged model-site factors.</param>
    /// <param name="x">Final-normed rows <c>[rows, hidden]</c>.</param>
    /// <param name="logits">Raw logits <c>[rows, vocab]</c>, updated in place.</param>
    /// <param name="f16">x and logits are F16 (else F32).</param>
    /// <param name="rows">Row count.</param>
    /// <param name="stream">Stream.</param>
    public void ApplyHead(CudaLoraWeightsF16? w, nint x, nint logits, bool f16, int rows, nint stream)
    {
        if (w is null || Mutation == Mutant.DropHead) return;
        if (!w.TryGet(LoraAdapter.ModelLayerIndex, LoraAdapter.LmHeadSite, out nint a, out nint b, out int inDim, out int outDim, out int rank, out float scale)) return;
        if (scale == 0f) return;
        if (Mutation == Mutant.ScaleIgnored) scale = 1f;
        int rankA = Mutation == Mutant.HeadWrongARank ? Math.Max(1, rank - 1) : rank;
        int passes = Mutation == Mutant.ApplyTwice ? 2 : 1;
        if (_tmpBytes < (long)rows * rank * sizeof(float))
            throw new InvalidOperationException("Model-site LoRA scratch was not sized (EnsureScratch) before the forward.");
        for (int p = 0; p < passes; p++)
        {
            if (f16)
            {
                _kernels.LaunchLoraDeltaF16ActReduce(x, b, _tmp, rows, inDim, rank, stream, CudaKernels.LoraTmpMode.F32, factorsBf16: false);
                _kernels.LaunchLoraDeltaF16ActApply(_tmp, a, logits, rows, outDim, rankA, scale, stream, CudaKernels.LoraTmpMode.F32, factorsBf16: false);   // rankA != rank only under the HeadWrongARank mutant
            }
            else _kernels.LaunchLoraDeltaF16(x, b, a, _tmp, logits, rows, inDim, outDim, rank, scale, stream, rankA, tmpBf16: false);
            Launches++;
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        foreach (var (_, w) in _cache) w?.Dispose();
        _cache.Clear();
        if (_tmp != 0) { CudaDriverApi.cuMemFree_v2(_tmp); _tmp = 0; _tmpBytes = 0; }
    }
}
