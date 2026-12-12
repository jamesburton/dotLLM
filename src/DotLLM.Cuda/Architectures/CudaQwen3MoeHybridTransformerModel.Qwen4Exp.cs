using System.Buffers;
using DotLLM.Core.Attention;
using DotLLM.Core.Configuration;
using DotLLM.Core.Models;
using DotLLM.Core.Moe;
using DotLLM.Core.Tensors;
using DotLLM.Cpu.Kernels;
using DotLLM.Cuda.Interop;
using DotLLM.Models.Architectures;
using DotLLM.Models.Gguf;

namespace DotLLM.Cuda.Architectures;

/// <summary>
/// Qwen4-Exp (Qwen3.8-Flash-Next, GGUF <c>qwen4exp</c>) on CUDA (issue #2168). Qwen4-Exp is a Qwen3.5-style Gated-DeltaNet / attention + MoE hybrid whose only
/// structural differences are the 4-stream gated residual around every block (replacing the pre-norms and residual adds), the sigmoid GDN output gate, the QSA
/// indexer (block-pooled sparse attention) and the n-gram (PLE) branch. It therefore composes this class (the way the Vulkan host does) instead of forking its
/// ~1500 lines of GDN / MoE / quantized-GEMM machinery: <see cref="LoadQwen4ExpFromGguf"/> loads a trunk in "Q4 mode" and <see cref="ForwardQwen4Exp"/> is the layer
/// loop. Runtime LoRA, recurrent checkpointing, KV bookkeeping and the MoE expert LoRA hooks are this class's own.
/// </summary>
public sealed unsafe partial class CudaQwen3MoeHybridTransformerModel : IMtpHeadUnavailable
{
    private Qwen4ExpDevice? _q4;

    /// <inheritdoc/>
    /// <remarks>Only a stale PTX directory (no MTP kernels, #2185) makes a qwen4exp trunk refuse a head by name; otherwise it attaches one (<see cref="AttachMtpHead(string)"/>).</remarks>
    public string? MtpHeadUnavailableReason => _edge0 is not null ? Edge0MtpRefusal
        : _q4 is null || _kernels.HasQwen4ExpMtp ? null
        : "qwen4exp.ptx in this build has no MTP head kernels (#2185); rebuild native/ptx with native/build.ps1, or run with --no-mtp";

    /// <summary>
    /// Rows per internal chunk set by <c>DOTLLM_Q4E_CUDA_CHUNK</c> (0 = unset: the chunk is chosen once per model from the free device memory, <see cref="ChooseChunkRows"/>). An explicit
    /// value is used as given and refused loudly by admission if it does not fit, never silently shrunk.
    /// </summary>
    private static readonly int s_q4ChunkRows = int.TryParse(Environment.GetEnvironmentVariable("DOTLLM_Q4E_CUDA_CHUNK"), out int c) && c > 0 ? c : 0;

    /// <summary>Largest automatic chunk (#2292): 2048 rows measured 1.6-1.9x pp2048 over 512 on the 27-CPU-layer 35B (fewer, larger forwards stream and compute each expert once per chunk).</summary>
    internal const int Q4AutoChunkMax = 2048;

    /// <summary>A forward of at most this many rows (the pre-#2292 chunk) is one chunk and decides nothing; the first longer one chooses the model's chunk.</summary>
    internal const int Q4AutoDecisionRows = 512;

    /// <summary>Smallest automatic chunk (the pre-#2292 default was 512): below it nothing is gained, and a card with a long-context KV cache and few CPU layers can leave room for no more than this. Logged loudly when chosen under 512.</summary>
    internal const int Q4AutoChunkFloor = 128;

    /// <summary>Free device memory left over after the chosen chunk's scratch, for the lazily grown allocations that follow it (LM head tiles, indexer scores, MTP rows).</summary>
    private const long Q4AutoChunkHeadroomBytes = 128L << 20;

    /// <summary>Rows per internal chunk of a forward; 0 (the default) = chosen once from the free memory at the first forward longer than <see cref="Q4AutoDecisionRows"/> (test seam: chunked vs unchunked parity).</summary>
    internal int Q4ChunkRows { get; set; } = s_q4ChunkRows;

    /// <summary>The automatic chunk once chosen (0 before the first forward longer than <see cref="Q4AutoDecisionRows"/>); held for the model's lifetime so the chunking, and with it the CPU/GPU expert split, never depends on another process's memory use mid-run (#2270).</summary>
    internal int Q4AutoChunkChosen { get; private set; }

    /// <summary>
    /// The largest chunk from <paramref name="max"/> down (halving) to <paramref name="floor"/> whose scratch <paramref name="fits"/>; <paramref name="floor"/> when none does (its allocation is
    /// then refused by admission with the usual message). Pure, so the choice is unit-testable without a GPU.
    /// </summary>
    internal static int ChooseChunkRows(int max, int floor, Func<int, long> bytesAt, Func<long, bool> fits)
    {
        for (int rows = max; rows > floor; rows /= 2)
            if (fits(bytesAt(rows))) return rows;
        return floor;
    }

    /// <summary>Device bytes of the row-dependent scratch a forward of <paramref name="rows"/> rows per chunk still has to allocate (what is already held is subtracted): the chunk scratch, the per-token sequence buffers and the MoE scratch.</summary>
    private long Q4ChunkScratchGrowthBytes(int rows)
    {
        var q4 = _q4!;
        long Grow(long need, long have) => Math.Max(0, need - have);
        int S = q4.Streams, H = Config.HiddenSize, e = q4.ScratchBytesPerElement;
        var cfg = q4.Q4;
        long total = Grow((long)rows * S * H * q4.ResidualBytesPerElement, q4.ResidualBytes)
                     + Grow((long)rows * S * H * e, q4.XnBytes) + Grow((long)rows * S * H * e, q4.MixBytes)
                     + Grow((long)rows * q4.LowRank * e, q4.LowBytes) + Grow((long)rows * S * e, q4.GainsBytes)
                     + Grow((long)rows * cfg.IndexerHeadCount * cfg.IndexerKeyLength * e, q4.IqBytes) + Grow((long)rows * cfg.IndexerKeyLength * e, q4.IkBytes);
        total += Grow(_state.SequenceBytesAt(rows), _state.SequenceBytes);
        // Device n-gram branch: each PLE layer keeps its own scratch (embedding, key, value, conv-input (F32), gate, packed rows), allocated lazily per forward. Missing from the first estimate, it let the auto chunk
        // take the memory these layers then needed (framework 12 GB, 1024 rows: 16 MiB short per allocation).
        if (q4.PleDev is { } pleDev)
            for (int il = 0; il < pleDev.Length; il++)
                if (pleDev[il] is { } pd)
                    total += Grow((long)rows * pd.NumHeads * pd.RowDim * sizeof(ushort), pd.EmbBytes) + Grow((long)rows * S * H * sizeof(ushort), pd.KeyBytes)
                             + Grow((long)rows * H * sizeof(ushort), pd.ValBytes) + Grow((long)rows * S * H * sizeof(float), pd.NormedBytes)
                             + Grow((long)rows * S * sizeof(float), pd.GateBytes) + Grow((long)rows * pd.NumHeads * pd.RowBytes, pd.RowsBytes);
        for (int il = 0; il < _layers.Length; il++)
        {
            ref readonly DeviceLayer lw = ref _layers[il];
            if (lw.Moe.NumExperts <= 0) continue;
            total += Grow(CudaMoeScratch.BytesAt(CudaMoeScratch.CapacityFor(rows), lw.Moe.NumExperts, lw.Moe.NumExpertsPerTok, H, lw.Moe.IntermediateSize, 0), _moeScratch.AllocatedBytes);
            break;
        }
        return total;
    }

    /// <summary>
    /// Rows per chunk for a forward of <paramref name="tokens"/> rows. An explicit setting is used as given. Otherwise the chunk is <see cref="Q4AutoChunkMax"/> where the scratch fits (admission
    /// leaves the reserve plus <see cref="Q4AutoChunkHeadroomBytes"/> free), else halves toward <see cref="Q4AutoChunkFloor"/>; it is chosen once, on the first forward longer than 512 rows,
    /// logged, and its scratch allocated up front, so later forwards neither re-decide nor grow.
    /// </summary>
    private int ResolveQ4Chunk(int tokens)
    {
        if (Q4ChunkRows > 0) return Math.Min(tokens, Q4ChunkRows);
        if (Q4AutoChunkChosen == 0)
        {
            if (tokens <= Q4AutoDecisionRows) return tokens;   // up to the pre-#2292 chunk a forward is one chunk, as before: no decision, no up-front allocation
            int rows = ChooseChunkRows(Q4AutoChunkMax, Q4AutoChunkFloor, r => Q4ChunkScratchGrowthBytes(r) + Q4AutoChunkHeadroomBytes, b => CudaAdmission.TryFit(b, out _));
            long bytes = Q4ChunkScratchGrowthBytes(rows);
            Q4AutoChunkChosen = rows;
            if (rows < 512) Console.Error.WriteLine($"[dotllm] WARNING: only a {rows}-row prefill chunk's scratch fits the free device memory; prompt processing will be slower (offload more layers with --n-cpu-moe, or lower the context)");
            Console.Error.WriteLine($"[dotllm] qwen4exp CUDA prefill chunk: {rows} rows (largest of {Q4AutoChunkMax}..{Q4AutoChunkFloor} whose scratch is admitted; {bytes / 1048576.0:F0} MiB still to allocate, " +
                                    $"{(rows > 0 ? bytes / rows : 0):N0} B/row; override with DOTLLM_Q4E_CUDA_CHUNK)");
            long FreeMib() { CudaDriverApi.cuMemGetInfo_v2(out nuint f, out _); return (long)f >> 20; }
            long freeBefore = FreeMib();
            Q4EnsureChunkScratch(rows);
            long freeChunk = FreeMib();
            _state.EnsureCapacity(rows);
            long freeState = FreeMib();
            for (int il = 0; il < _layers.Length; il++)
            {
                ref readonly DeviceLayer lw = ref _layers[il];
                if (lw.Moe.NumExperts <= 0) continue;
                _moeScratch.EnsureCapacity(rows, BuildRoutedMoeLayerWeights(lw.Moe, Config.HiddenSize, null));
                break;
            }
            Console.Error.WriteLine($"[dotllm] qwen4exp chunk scratch allocated: free {freeBefore} MiB before, {freeChunk} after chunk scratch, {freeState} after sequence buffers, {FreeMib()} after MoE scratch (estimate was {bytes >> 20} MiB)");
        }
        return Math.Min(tokens, Q4AutoChunkChosen);
    }

    /// <summary>Rows (positions) each QSA layer's uncached-window K/V scratch holds in the forward in progress.</summary>
    private int _q4UncachedRows;

    /// <summary>Device byte budget of the transient indexer score matrix (<c>rows x visible blocks</c>) per sparse-attention step.</summary>
    private const long Q4ScoreBudgetBytes = 64L << 20;

    /// <summary>Deliberately wrong behaviours the GPU tests apply to prove their assertions can fail (test seam; <see cref="Q4Mutant.None"/> in production).</summary>
    internal enum Q4Mutant
    {
        /// <summary>The shipping behaviour.</summary>
        None,
        /// <summary>The GDN output gate uses silu (the Qwen3.5 form) instead of sigmoid.</summary>
        GdnSiluGate,
        /// <summary>#2292: every LM-head tile after the first reads its residual rows one row late (wrong tile offset).</summary>
        HeadTileRowShift,
        /// <summary>#2292: every chunk after the first of a forward gets its positions shifted by 1000 (a bug that exists only when a forward is chunked).</summary>
        ChunkPositionShift,
        /// <summary>The n-gram branch is skipped.</summary>
        SkipPle,
        /// <summary>The indexer's partial-block tail is never rewritten after a chunk.</summary>
        SkipIndexerTail,
        /// <summary>Q8_0 K/V (#2254): the quantiser truncates toward zero instead of rounding.</summary>
        Q8Truncate,
        /// <summary>Q8_0 K/V (#2254): the attention kernel reads the NEIGHBOUR block's scale (wrong scale index).</summary>
        Q8WrongScaleIndex,
        /// <summary>Q8_0 K/V (#2254): the attention kernel dequantises a V block with K's scale.</summary>
        Q8VReadsKScale,
        /// <summary>TurboQuant K/V (#2299): the output rotation runs after the sigmoid gate instead of before it.</summary>
        TqRotateOAfterGate,
        /// <summary>TurboQuant K/V (#2299): the output rotation is skipped.</summary>
        TqSkipRotateO,
        /// <summary>TurboQuant K/V (#2299): the query rotation is skipped.</summary>
        TqSkipRotateQ,
        /// <summary>TurboQuant K/V (#2299): the query is rotated with the V signs.</summary>
        TqRotateQWithVSigns,
        /// <summary>TurboQuant K/V (#2299): the output is rotated back with the K signs.</summary>
        TqRotateOWithKSigns,
        /// <summary>TurboQuant K/V (#2299): K is encoded from a copy taken BEFORE the k_proj LoRA delta.</summary>
        TqEncodeBeforeKLora,
        /// <summary>TurboQuant MTP head (#2299): the head's K cells are encoded with the V signs.</summary>
        TqMtpHeadKSignsAreV,
        /// <summary>TurboQuant MTP head (#2299): a rewritten cell keeps its old norm (only the codes are rewritten).</summary>
        TqMtpKeepOldNorm,
    }

    /// <summary>Test seam, see <see cref="Q4Mutant"/>.</summary>
    internal Q4Mutant Q4Mutation { get; set; }

    // ── Q8_0 K/V cache for the QSA layers (#2254) ──

    /// <summary>
    /// K/V element format of the QSA layers (precision rule 1 evaluation, #2254): F16 (default) or Q8_0, selected by <c>DOTLLM_CUDA_QWEN4EXP_KV=q8_0</c> at load (or
    /// <see cref="Q4eKvQ8"/> before the first cached forward). Q8_0 rows are ggml blocks (34 bytes: F16 scale + 32 int8), quantised on the device from the F32
    /// projections (round half away from zero) and read in place by <c>q4e_qsa_attention_q8</c>: no widened copy exists (rule 2).
    /// </summary>
    private bool _q4eKvQ8;

    /// <summary>
    /// True when <c>DOTLLM_CUDA_QWEN4EXP_KV</c> selects Q8_0 K/V; <c>f16</c> / unset is the default; anything else is refused by name.
    /// </summary>
    internal static bool Q4eKvQ8FromEnvironment()
    {
        string? v = Environment.GetEnvironmentVariable("DOTLLM_CUDA_QWEN4EXP_KV");
        if (string.IsNullOrWhiteSpace(v) || v.Equals("f16", StringComparison.OrdinalIgnoreCase)) return false;
        if (v.Equals("q8_0", StringComparison.OrdinalIgnoreCase) || v.Equals("q8", StringComparison.OrdinalIgnoreCase)) return true;
        throw new NotSupportedException($"DOTLLM_CUDA_QWEN4EXP_KV='{v}' is not supported on the Qwen4-Exp CUDA host (f16 | q8_0).");
    }

    /// <summary>
    /// Whether a qwen4exp load runs Q8_0 K/V (#2309): the CLI request when one was given, else the legacy <c>DOTLLM_CUDA_QWEN4EXP_KV</c>. A request is attached to the
    /// offload options by <c>DeviceModelLoader</c> only when a <c>--cache-type-k/-v</c> flag was given, so a non-null non-TurboQuant request IS the flag and wins over the
    /// environment variable (which is then not even parsed: an invalid legacy value must not fail a run the flag fully decides). Q8_0 on both sides is Q8_0; any other
    /// non-TurboQuant request is F16. A TurboQuant request keeps the environment's initial format (<c>PrepareTurboQuantKv</c> replaces it).
    /// </summary>
    /// <param name="kvRequest">The request on <see cref="MoeOffloadOptions.KvRequest"/>, or null when no flag was given.</param>
    /// <returns>True for Q8_0 K/V.</returns>
    internal static bool Q4eKvQ8For(KvCacheConfig? kvRequest)
        => kvRequest is { IsTurboQuantAny: false } kv
            ? kv.KeyDType == KvCacheDType.Q8_0 && kv.ValueDType == KvCacheDType.Q8_0
            : Q4eKvQ8FromEnvironment();

    /// <summary>
    /// Checks a <c>--cache-type-k/-v</c> request against the format THIS instance runs (#2309), replacing the static <see cref="ValidateKvStorage"/> for a Qwen4Exp host (which
    /// refused every non-F16 request outright): an unquantized request (<see cref="KvCacheDType.F32"/> both sides, the F16 / unset case) is always fine, because the legacy environment
    /// variable may legitimately have selected Q8_0 for a run with no flag; a Q8_0 request needs an instance that runs Q8_0 (the load plan / <c>ConfigureKvStorage</c> put it there);
    /// anything else (a mixed pair, q4_0, a window) is refused with the reason.
    /// </summary>
    /// <param name="key">Requested K format.</param>
    /// <param name="value">Requested V format.</param>
    /// <param name="cacheWindow">Requested mixed-precision window.</param>
    /// <exception cref="NotSupportedException">The request is not what this instance stores.</exception>
    public void ValidateKvRequest(KvCacheDType key, KvCacheDType value, int cacheWindow = 0)
    {
        if (Config.Architecture != Architecture.Qwen4Exp || _edge0 is not null)
        {
            ValidateKvStorage(key, value, cacheWindow);
            return;
        }
        if (cacheWindow != 0)
            throw new NotSupportedException("CUDA Qwen4-35B-A3B has no mixed-precision cache window (--cache-window); its K/V is one format, F16 or Q8_0.");
        if (key == KvCacheDType.F32 && value == KvCacheDType.F32) return;
        if (key == KvCacheDType.Q8_0 && value == KvCacheDType.Q8_0)
        {
            if (!_q4eKvQ8)
                throw new NotSupportedException("--cache-type-k/-v q8_0 was requested but this CUDA qwen4exp instance runs F16 K/V; the format is fixed at load (pass the flags to the loader) or by ConfigureKvStorage(true) before first use.");
            return;
        }
        throw new NotSupportedException(
            $"CUDA Qwen4-35B-A3B stores K/V as F16 or q8_0 on both sides; got K={key}, V={value}. Pass --cache-type-k and --cache-type-v together as q8_0 (or f16).");
    }

    /// <summary>
    /// Selects the QSA K/V format (<see langword="true"/> = Q8_0). Frees any allocated K/V storage (the next cached forward re-allocates it in the new format),
    /// so call it between sequences; tests use it to score both formats in one process.
    /// </summary>
    internal bool Q4eKvQ8
    {
        get => _q4eKvQ8;
        set
        {
            if (value == _q4eKvQ8 && _q4eTq is null) return;
            if (value && (_q4 is null || !_kernels.HasQwen4ExpQ8Kv)) throw new NotSupportedException("Q8_0 K/V needs qwen4exp.ptx with q4e_qsa_attention_q8 / q4e_quant_q8_kv (rebuild native/ptx).");
            _context.MakeCurrent();
            _stream.Synchronize();
            FreeF16KvStorage(_f16KCache, _f16VCache);
            FreeTqKvNorms();
            _q4eTq?.Dispose(); _q4eTq = null;   // an explicit F16 / Q8_0 format replaces a TurboQuant one (the TurboQuant request goes through PrepareTurboQuantKv)
            _f16KCache = null; _f16VCache = null;
            _f16CacheMaxSeqLen = 0; _f16CacheCurrentLength = 0;
            _lastForwardKvCache = null;
            _q4eKvQ8 = value;
        }
    }

    internal bool Q8KvAvailableForTest => _kernels.HasQwen4ExpQ8Kv;

    /// <summary>Qwen4Exp's host owns its K/V storage (a model-owned device cache) and never uses the engine's paged pool (#2299).</summary>
    public bool NeverUsesPagedKv => NeverUsesPagedKvFor(Config);

    /// <summary>Only the Qwen4Exp configuration of this class is a never-paged host (#2299); the Qwen3.5-MoE hybrid it also serves keeps the default.</summary>
    internal static bool NeverUsesPagedKvFor(ModelConfig config) => config.Architecture == Architecture.Qwen4Exp;

    /// <inheritdoc/>
    /// <remarks>
    /// Prepares the per-instance TurboQuant K/V format (<see cref="PrepareTurboQuantKv"/>): no process-wide state, no environment variable. False (nothing changed)
    /// for a host that cannot run it (not Qwen4Exp, Edge0, ineligible geometry or kernels missing): the request is refused, never served by the F16 cache.
    /// </remarks>
    public bool TryPrepareInPlaceTurboQuantKv(KvCacheConfig kv) => PrepareTurboQuantKv(kv);

    /// <inheritdoc/>
    /// <remarks>True once this instance was prepared for exactly this request (same bits and seed) and can hold it (#2299, flipped in F1).</remarks>
    public bool SupportsInPlaceTurboQuant(KvCacheConfig kv) => _q4eTq is { } t && t.Matches(kv) && CanRunTurboQuantKv(kv);

    /// <inheritdoc/>
    /// <remarks>The MTP head's cells take the trunk's codec, so the head runs in place exactly when the trunk does.</remarks>
    public bool SupportsInPlaceTurboQuantMtp(KvCacheConfig kv) => SupportsInPlaceTurboQuant(kv);

    /// <inheritdoc/>
    public bool IsEdge0Host => _edge0 is not null;

    /// <summary>
    /// Sets this model's QSA K/V element format (<see langword="true"/> = Q8_0, <see langword="false"/> = F16) per instance (#2299), instead of reading
    /// <c>DOTLLM_CUDA_QWEN4EXP_KV</c> once at load: a request can choose its format and one process can hold two models in two formats. Frees any
    /// allocated K/V storage (the next cached forward re-allocates it), so call it between sequences. The environment variable keeps selecting the initial
    /// format of a model that is never configured. TurboQuant is not a format of this method (U1 of #2299).
    /// </summary>
    /// <param name="q8_0">True for Q8_0 K/V, false for F16.</param>
    /// <exception cref="NotSupportedException">The model is not a Qwen4Exp host, or the Q8_0 kernels are not loaded.</exception>
    public void ConfigureKvStorage(bool q8_0)
    {
        if (Config.Architecture != Architecture.Qwen4Exp)
            throw new NotSupportedException("A per-instance QSA K/V format applies to the Qwen4Exp host only.");
        if (q8_0 == _q4eKvQ8 && _q4eTq is null) return;   // same format: idempotent, safe after use
        if (KvInUse)
            throw new InvalidOperationException(
                $"This qwen4exp model already runs in {KvStorageLabel} K/V (a cache handle was handed out or K/V is allocated); it cannot switch to {(q8_0 ? "q8_0" : "f16")}. " +
                "Configure the format right after the load, before the first cache or forward.");
        Q4eKvQ8 = q8_0;
    }

    /// <summary>KV cache handles handed to callers by <c>CreateKvCache</c>; a handle fixes the K/V format of the model that made it.</summary>
    private int _kvHandlesHandedOut;

    /// <summary>True once this instance's K/V format is fixed: storage allocated, a cache handle handed out, or a TurboQuant MTP state alive (#2299).</summary>
    private bool KvInUse => _f16KCache is not null || _kvHandlesHandedOut > 0 || _mtpTqStatesLive > 0;

    /// <summary>The QSA K/V element format of this instance: <c>f16</c> or <c>q8_0</c> (what <see cref="ConfigureKvStorage"/> / the environment selected).</summary>
    public string KvStorageLabel => _q4eKvQ8 ? "q8_0" : "f16";

    /// <summary>Bytes of one K or V row of <paramref name="kvElems"/> elements in the current K/V format.</summary>
    private long KvRowBytes(int kvElems) => _q4eTq is { } tq ? tq.RowBytes : _q4eKvQ8 ? CudaKernels.Q8KvRowBytes(kvElems) : (long)kvElems * sizeof(ushort);

    /// <summary>Device bytes of one position of K plus V across every QSA layer in the current format (the PR table's "K/V bytes per token").</summary>
    internal long KvBytesPerToken => 2L * _attentionLayerCount * KvRowBytes(Config.NumKvHeads * Config.HeadDim);

    /// <summary><see cref="KvBytesPerToken"/> for the startup summary (#2309): 10,880 for Q8_0 and 20,480 for F16 on the released model (10 QSA layers, 2 KV heads, head dim 256).</summary>
    public long KvBytesPerPosition => KvBytesPerToken;

    /// <summary>Test hook: K/V rows quantised so far by the Q8_0 write kernel (launches).</summary>
    internal long Q8KvQuantLaunches { get; private set; }

    /// <summary>
    /// Quantises the F32 K / V rows of one QSA layer into the cached Q8_0 slot (the uncached window quantises into its scratch slab in ForwardQsaBody; the
    /// same kernel). Contiguous positions are one launch; scattered positions one per row.
    /// </summary>
    private void WriteQ8KvRows(int layerSlot, nint kSrcF32, nint vSrcF32, ReadOnlySpan<int> positions, int kvElems)
    {
        nint streamH = _stream.Handle;
        int seqLen = positions.Length;
        long rowBytes = CudaKernels.Q8KvRowBytes(kvElems);
        long rowBlocks = kvElems / 32;
        bool contiguous = seqLen > 0;
        int maxPos = positions[0];
        for (int i = 0; i < seqLen; i++)
        {
            int p = positions[i];
            if ((uint)p >= (uint)_f16CacheMaxSeqLen)
                throw new ArgumentOutOfRangeException(nameof(positions), $"Position {p} at index {i} exceeds Q8_0 KV cache capacity {_f16CacheMaxSeqLen}.");
            if (p > maxPos) maxPos = p;
            if (i > 0 && positions[i] != positions[i - 1] + 1) contiguous = false;
        }
        int mutant = Q4Mutation == Q4Mutant.Q8Truncate ? 2 : 0;
        nint kBase = _f16KCache![layerSlot], vBase = _f16VCache![layerSlot];
        if (contiguous)
        {
            _kernels.LaunchQ4eQuantQ8Kv(kSrcF32, kBase + (nint)((long)positions[0] * rowBytes), seqLen * rowBlocks, mutant, streamH);
            _kernels.LaunchQ4eQuantQ8Kv(vSrcF32, vBase + (nint)((long)positions[0] * rowBytes), seqLen * rowBlocks, mutant, streamH);
            Q8KvQuantLaunches += 2;
        }
        else
        {
            for (int i = 0; i < seqLen; i++)
            {
                _kernels.LaunchQ4eQuantQ8Kv(kSrcF32 + (nint)((long)i * kvElems * sizeof(float)), kBase + (nint)((long)positions[i] * rowBytes), rowBlocks, mutant, streamH);
                _kernels.LaunchQ4eQuantQ8Kv(vSrcF32 + (nint)((long)i * kvElems * sizeof(float)), vBase + (nint)((long)positions[i] * rowBytes), rowBlocks, mutant, streamH);
                Q8KvQuantLaunches += 2;
            }
        }
        int newLength = maxPos + 1;
        if (newLength > _f16CacheCurrentLength) _f16CacheCurrentLength = newLength;
    }

    /// <summary>Test hook: the cached Q8_0 K / V rows <c>[0, rows)</c> of attention slot <paramref name="slot"/>, dequantised to F32 on the host (K then V).</summary>
    internal float[] DebugReadQ8KvRowsForTest(int slot, int rows)
    {
        if (!_q4eKvQ8 || _f16KCache is null || rows <= 0) return [];
        _context.MakeCurrent();
        _stream.Synchronize();
        int kvElems = Config.NumKvHeads * Config.HeadDim;
        long rowBytes = CudaKernels.Q8KvRowBytes(kvElems);
        var all = new float[2 * rows * kvElems];
        var host = new byte[rows * rowBytes];
        int o = 0;
        foreach (nint dev in new[] { _f16KCache[slot], _f16VCache![slot] })
        {
            fixed (byte* p = host) CudaDriverApi.cuMemcpyDtoH_v2((nint)p, dev, (nuint)host.Length).ThrowOnError();
            for (long b = 0; b < (long)rows * kvElems / 32; b++)
            {
                float scale = (float)BitConverter.ToHalf(host, (int)(b * 34));
                for (int i = 0; i < 32; i++) all[o++] = (sbyte)host[b * 34 + 2 + i] * scale;
            }
        }
        return all;
    }

    /// <summary>
    /// Diagnostics seam (null in production, so the forward pays one null check per stage): when set, every stage of a Qwen4-Exp chunk synchronises
    /// the stream and adds its wall time in milliseconds under its name (embed, ple, gr_read, gdn, qsa, gr_write, moe, head). Split-submit timing:
    /// the syncs add their own latency, so read it for where the time goes, not as throughput.
    /// </summary>
    internal Dictionary<string, double>? Q4StageProfile { get; set; }
    private long _q4StageT0;

    private void Q4Stage(string name)
    {
        if (Q4StageProfile is not { } prof) return;
        _stream.Synchronize();
        long now = System.Diagnostics.Stopwatch.GetTimestamp();
        if (_q4StageT0 != 0)
            prof[name] = prof.GetValueOrDefault(name) + System.Diagnostics.Stopwatch.GetElapsedTime(_q4StageT0, now).TotalMilliseconds;
        _q4StageT0 = now;
    }

    /// <summary>
    /// Evaluation seam (precision rule 1: "evaluate formats below FP16"): in the compact arm, round-trips every per-chunk projection scratch buffer through
    /// q8_0 (32-element blocks along each row, F16 absmax scale, int8 values) right after it is written, so a test can measure what 8-bit storage of that
    /// scratch would cost in accuracy before anything is built for it. Off in production.
    /// </summary>
    internal bool Q4FakeQ8Scratch { get; set; }

    private void Q4FakeQ8(nint buf, int rows, int rowLen)
    {
        if (Q4FakeQ8Scratch && !_q4!.Reference) _kernels.LaunchQ4eFakeQ8F16(buf, rows, rowLen, _stream.Handle);
    }

    /// <summary>True when this instance is a <c>qwen4exp</c> trunk.</summary>
    internal bool IsQwen4Exp => _q4 is not null;

    /// <summary>The Qwen4-Exp device bundle (tests: scratch / state sizes), or null for a Qwen3.5 trunk.</summary>
    internal Qwen4ExpDevice? Q4 => _q4;

    /// <summary>Test seam: tokens absorbed by QSA layer <paramref name="layer"/>'s indexer.</summary>
    internal int Q4IndexerTokenCount(int layer) => _q4!.Indexers[layer]?.TokenCount ?? -1;

    // ───────────────────────────────── loading ─────────────────────────────────

    /// <summary>
    /// Loads a stock <c>qwen4exp</c> GGUF (every tensor in one or more shards) onto <paramref name="deviceId"/>. Quantized weights and routed-expert banks are uploaded
    /// as raw blocks and read in place; the n-gram table never leaves the host. Edge0 (strata pack) and the MTP block are not loaded here (named refusals in
    /// <see cref="CudaModelLoader"/>).
    /// </summary>
    internal static CudaQwen3MoeHybridTransformerModel LoadQwen4ExpFromGguf(
        GgufFile gguf, ModelConfig config, CudaQwen4ExpPrecision precision, int deviceId = 0, string? ptxDir = null,
        MoeOffloadOptions? moeOffload = null, DotLLM.Models.Edge0.Edge0Pack? edge0Pack = null, GgufFile? edge0Ple = null)
    {
        ArgumentNullException.ThrowIfNull(gguf);
        ArgumentNullException.ThrowIfNull(config);
        if (config.Architecture != Architecture.Qwen4Exp)
            throw new ArgumentException($"Qwen4Exp CUDA loader requires Architecture.Qwen4Exp, got {config.Architecture}.", nameof(config));
        var q4 = config.Qwen4Exp ?? throw new ArgumentException("Qwen4Exp config must carry Qwen4ExpConfig.", nameof(config));
        var layout = config.HybridLayout ?? throw new ArgumentException("Qwen4Exp config must carry HybridLayout.", nameof(config));
        if (q4.HyperConnectionCount <= 0 || q4.HyperConnectionLowRank <= 0)
            throw new InvalidDataException("Qwen4Exp hyper-connection geometry is not set.");
        for (int i = 0; i < config.NumLayers; i++)
            if (layout.LayerKind[i] == HybridLayerKind.Attention && layout.HeadCountKv[i] != config.NumKvHeads)
                throw new NotSupportedException(
                    $"Qwen4Exp CUDA: attention layer {i} has {layout.HeadCountKv[i]} KV heads but the model config says {config.NumKvHeads}; the shared F16 KV storage needs a uniform count.");
        if (q4.IndexerBlockSize <= 1 || q4.IndexerTopK % q4.IndexerBlockSize != 0)
            throw new InvalidDataException($"Qwen4Exp indexer geometry is invalid (block {q4.IndexerBlockSize}, budget {q4.IndexerTopK}).");

        if (edge0Pack is not null)
        {
            // #2183: the same contract checks as the CPU LoadEdge0, before any device resource exists.
            if (edge0Ple is null || q4.Ple is null)
                throw new ArgumentException("An Edge0 model needs the opened FP8 n-gram file and a configuration with a PLE module.", nameof(edge0Ple));
            var moeCfg = config.Moe ?? throw new InvalidDataException("Edge0 skeleton has no MoE configuration.");
            if (edge0Pack.Layers != config.NumLayers || edge0Pack.Experts != moeCfg.NumExperts || edge0Pack.Hidden != config.HiddenSize || edge0Pack.ExpertFf != moeCfg.MoeIntermediateSize)
                throw new InvalidDataException(
                    $"Edge0 pack ({edge0Pack.Layers} layers, {edge0Pack.Experts} experts, hidden {edge0Pack.Hidden}, ff {edge0Pack.ExpertFf}) does not match the skeleton " +
                    $"({config.NumLayers} layers, {moeCfg.NumExperts} experts, hidden {config.HiddenSize}, ff {moeCfg.MoeIntermediateSize}).");
            if (edge0Pack.LatentDenseType != QuantizationType.Q8_0)
                throw new NotSupportedException($"Edge0 CUDA: D / U are {edge0Pack.LatentDenseType}; only the Q8_0 latent file is supported (DOTLLM_EDGE0_LATENT=q4 packs run on the CPU).");
            var problems = Qwen4ExpTensors.FindProblems(gguf.TensorsByName, config, includeTrunk: true, includeMtp: false, skeleton: true);
            if (problems.Count > 0)
                throw new InvalidDataException("Edge0 skeleton tensor table does not match the qwen4exp contract: " + string.Join("; ", problems.Take(8)) + (problems.Count > 8 ? $"; (+{problems.Count - 8} more)" : ""));
        }

        var model = LoadFromGgufCore(gguf, config, deviceId, ptxDir, qwen4Exp: true, moeOffload, edge0Pack, edge0Ple);   // #2184: null = every expert resident
        try
        {
            if (!model._kernels.HasQwen4Exp)
                throw new NotSupportedException("Qwen4Exp CUDA: qwen4exp.ptx is missing from the PTX directory (stale build); rebuild native/ptx with native/build.ps1.");
            model._context.MakeCurrent();
            model._q4 = BuildQwen4ExpDevice(gguf, config, q4, precision, model._moeHostLeg?.Pool ?? model._edge0?.Pool, model._edge0?.Ple);
            if (Q4eKvQ8For(moeOffload?.KvRequest))
            {
                if (!model._kernels.HasQwen4ExpQ8Kv)
                    throw new NotSupportedException("A q8_0 K/V cache (--cache-type-k/-v q8_0 or DOTLLM_CUDA_QWEN4EXP_KV=q8_0): qwen4exp.ptx has no Q8_0 K/V kernels (stale build); rebuild native/ptx with native/build.ps1.");
                model._q4eKvQ8 = true;
            }
            return model;
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    private static Qwen4ExpDevice BuildQwen4ExpDevice(GgufFile gguf, ModelConfig config, Qwen4ExpConfig q4, CudaQwen4ExpPrecision precision,
        DotLLM.Cpu.Threading.ComputeThreadPool? sharedPool = null, GgufFile? pleFile = null)
    {
        var dataBase = new GgufDataBase(gguf);
        var tensors = gguf.TensorsByName;
        var allocs = new List<nint>();
        int hidden = config.HiddenSize, streams = q4.HyperConnectionCount, lowRank = q4.HyperConnectionLowRank, hcDim = streams * hidden;
        var layout = config.HybridLayout!;
        var indexers = new Q4Indexer?[config.NumLayers];
        var ple = new Qwen4ExpPleBranch?[config.NumLayers];
        var pleState = new Qwen4ExpPleState?[config.NumLayers];
        var pleDev = new Q4PleDevice?[config.NumLayers];
        // #2184: the n-gram layer's key / value projections run on the host (BF16 [2048 x 8192] + [2048 x 2048] on Qwen4-35B-A3B); threaded like the CPU model.
        // With a CPU expert leg its pool is borrowed (measured on the RTX 3060 box: a second 15-thread pool beside the leg's made the n-gram layer 4x
        // SLOWER than single-threaded, 224 vs 53 ms per token, the two sets of spinning workers oversubscribing 16 cores); otherwise an owned pool.
        // An owned pool only pays off for large projections (a synthetic checkpoint's tiny ones run serially, below the row-parallel threshold, and an
        // idle pool's workers only cost); the released file's key projection is 2048 x 8192.
        bool plePoolWorthIt = gguf.TensorsByName.Values.Any(t => t.Name.EndsWith("ple_key.weight", StringComparison.Ordinal) && t.Shape.ElementCount >= (1L << 20));
        DotLLM.Cpu.Threading.ComputeThreadPool? ownedPlePool = q4.Ple is not null && sharedPool is null && plePoolWorthIt
            ? new DotLLM.Cpu.Threading.ComputeThreadPool(Math.Max(1, CudaTransformerModel.DefaultCpuLegThreads())) : null;
        DotLLM.Cpu.Threading.ComputeThreadPool? plePool = sharedPool ?? ownedPlePool;
        try
        {
            Q4GrWeights Gr(string prefix, string norm, string down, string up, string? inject)
            {
                var nd = tensors[prefix + norm];
                var dd = tensors[prefix + down];
                var ud = tensors[prefix + up];
                var w = new Q4GrWeights
                {
                    Norm = UploadF32Tensor(dataBase, nd, hcDim, allocs),
                    Down = UploadRawTensor(dataBase, dd, allocs), DownQt = dd.QuantizationType, DownIn = dd.Shape[0], DownOut = dd.Shape[1],
                    Up = UploadRawTensor(dataBase, ud, allocs), UpQt = ud.QuantizationType, UpIn = ud.Shape[0], UpOut = ud.Shape[1],
                };
                if (w.DownIn != hcDim || w.DownOut != lowRank || w.UpIn != lowRank || w.UpOut != hcDim)
                    throw new InvalidDataException($"{prefix}{down}/{up}: expected [{hcDim} -> {lowRank}] and [{lowRank} -> {hcDim}], got [{w.DownIn} -> {w.DownOut}] and [{w.UpIn} -> {w.UpOut}].");
                if (inject is not null)
                {
                    var id = tensors[prefix + inject];
                    w.Inject = UploadRawTensor(dataBase, id, allocs); w.InjectQt = id.QuantizationType; w.InjectIn = id.Shape[0]; w.InjectOut = id.Shape[1];
                    if (w.InjectIn != hcDim || w.InjectOut != streams)
                        throw new InvalidDataException($"{prefix}{inject}: expected [{hcDim} -> {streams}], got [{w.InjectIn} -> {w.InjectOut}].");
                }
                return w;
            }

            var attnGr = new Q4GrWeights[config.NumLayers];
            var ffnGr = new Q4GrWeights[config.NumLayers];
            float[] F32(string name, long count)
            {
                var d = tensors[name]; var r = new float[count];
                Dequantize.ToFloat32(dataBase.Of(d), count, d.QuantizationType, r);
                return r;
            }

            for (int il = 0; il < config.NumLayers; il++)
            {
                string b = $"blk.{il}.";
                attnGr[il] = Gr(b, "hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight");
                ffnGr[il] = Gr(b, "hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight");

                if (layout.LayerKind[il] == HybridLayerKind.Attention)
                {
                    var qd = tensors[b + "indexer.q_proj.weight"]; var kd = tensors[b + "indexer.k_proj.weight"];
                    var ix = new Q4Indexer
                    {
                        QProj = UploadRawTensor(dataBase, qd, allocs), QQt = qd.QuantizationType, QIn = qd.Shape[0], QOut = qd.Shape[1],
                        KProj = UploadRawTensor(dataBase, kd, allocs), KQt = kd.QuantizationType, KIn = kd.Shape[0], KOut = kd.Shape[1],
                        QNorm = UploadF32Tensor(dataBase, tensors[b + "indexer.q_norm.weight"], q4.IndexerKeyLength, allocs),
                        KNorm = UploadF32Tensor(dataBase, tensors[b + "indexer.k_norm.weight"], q4.IndexerKeyLength, allocs),
                    };
                    if (ix.QOut != q4.IndexerHeadCount * q4.IndexerKeyLength || ix.KOut != q4.IndexerKeyLength || ix.QIn != hidden || ix.KIn != hidden)
                        throw new InvalidDataException($"blk.{il}: indexer projections do not match heads {q4.IndexerHeadCount} x key length {q4.IndexerKeyLength}.");
                    long tailBytes = (long)q4.IndexerBlockSize * q4.IndexerKeyLength * (precision == CudaQwen4ExpPrecision.Reference ? sizeof(float) : sizeof(ushort));
                    ix.Tail = AllocDevice(tailBytes);
                    CudaDriverApi.cuMemsetD8_v2(ix.Tail, 0, (nuint)tailBytes).ThrowOnError();
                    indexers[il] = ix;
                }

                if (q4.Ple is { } pleCfg && pleCfg.Layers.Contains(il))
                {
                    int module = pleCfg.Layers.ToList().IndexOf(il);
                    // Stock file: the table is a tensor of the GGUF (host mapping; it never enters device memory). Edge0 (#2183): the FP8 file, I8 bytes with one table-wide scale, read in place.
                    nint tablePtr; QuantizationType tableQt; long tableRows; float tableScale = 0f;
                    if (pleFile is not null)
                    {
                        (tablePtr, tableRows, tableScale) = DotLLM.Models.Gguf.Fp8PleTable.Open(pleFile, pleCfg.RowDim);
                        tableQt = QuantizationType.I8;
                    }
                    else
                    {
                        var tdesc = tensors[Qwen4ExpTensors.PerLayerTokenEmbd];
                        tablePtr = dataBase.Of(tdesc); tableQt = tdesc.QuantizationType; tableRows = tdesc.Shape[1];
                    }
                    var convRaw = F32(b + "ple_conv1d.weight", (long)pleCfg.ConvKernel * hcDim);
                    var keyD = tensors[b + "ple_key.weight"]; var valD = tensors[b + "ple_value.weight"];
                    ple[il] = new Qwen4ExpPleBranch(
                        tablePtr, tableQt, tableRows, pleCfg.RowDim,
                        pleCfg.NgramSize, pleCfg.HeadsPerNgram, pleCfg.EosTokenId, pleCfg.ConvKernel,
                        pleCfg.MultipliersOf(module).Select(v => unchecked((long)v)).ToArray(),
                        pleCfg.HeadOffsetsOf(module).Select(v => checked((long)v)).ToArray(),
                        pleCfg.HeadVocabSizesOf(module).Select(v => checked((long)v)).ToArray(),
                        streams, hidden, config.NormEpsilon,
                        F32(b + "ple_norm_key.weight", hcDim), F32(b + "ple_norm_query.weight", hcDim), F32(b + "ple_norm_conv.weight", hcDim),
                        Qwen4ExpPle.TransposeConvWeight(convRaw, hcDim, pleCfg.ConvKernel),
                        Qwen4ExpTransformerModel.HostProjection(dataBase.Of(keyD), keyD.QuantizationType, keyD.Shape[0], keyD.Shape[1], plePool),
                        Qwen4ExpTransformerModel.HostProjection(dataBase.Of(valD), valD.QuantizationType, valD.Shape[0], valD.Shape[1], plePool),
                        tableOptions: null, tableScale: tableScale);
                    pleState[il] = ple[il]!.CreateState();
                    if (PleDeviceEnabled && pleFile is null && precision != CudaQwen4ExpPrecision.Reference)
                        pleDev[il] = TryBuildPleDevice(dataBase, keyD, valD, ple[il]!, allocs);
                }
            }

            var head = Gr("", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", null);
            return new Qwen4ExpDevice
            {
                Q4 = q4, Precision = precision, Streams = streams, LowRank = lowRank,
                IndexerBlockSize = q4.IndexerBlockSize, BudgetBlocks = q4.IndexerTopK / q4.IndexerBlockSize,
                AttnGr = attnGr, FfnGr = ffnGr, Head = head, Indexers = indexers, Ple = ple, PleState = pleState, Allocs = allocs, PlePool = ownedPlePool, PleDev = pleDev,
            };
        }
        catch
        {
            foreach (nint p in allocs) if (p != 0) CudaDriverApi.cuMemFree_v2(p);
            foreach (var ix in indexers) if (ix is not null && ix.Tail != 0) CudaDriverApi.cuMemFree_v2(ix.Tail);
            foreach (var s in pleState) s?.Dispose();
            foreach (var pd in pleDev) pd?.Free();
            ownedPlePool?.Dispose();
            throw;
        }
    }

    // ───────────────────────────────── scratch ─────────────────────────────────

    private void Q4Ensure(ref nint buf, ref long have, long need, string what)
    {
        if (need <= have) return;
        if (buf != 0) { _stream.Synchronize(); CudaDriverApi.cuMemFree_v2(buf); buf = 0; have = 0; }
        AdmitDeviceGrowth(need, what);
        buf = AllocDevice(need);
        have = need;
    }

    private void Q4EnsureChunkScratch(int rows)
    {
        var q4 = _q4!;
        int S = q4.Streams, H = Config.HiddenSize;
        Q4Ensure(ref q4.Residual, ref q4.ResidualBytes, (long)rows * S * H * q4.ResidualBytesPerElement, "Qwen4Exp residual streams");
        int e = q4.ScratchBytesPerElement;   // F16 (compact) or F32 (reference arm only)
        Q4Ensure(ref q4.Xn, ref q4.XnBytes, (long)rows * S * H * e, "Qwen4Exp group-norm scratch");
        Q4Ensure(ref q4.Mix, ref q4.MixBytes, (long)rows * S * H * e, "Qwen4Exp mix scratch");
        Q4Ensure(ref q4.Low, ref q4.LowBytes, (long)rows * q4.LowRank * e, "Qwen4Exp low-rank scratch");
        Q4Ensure(ref q4.Gains, ref q4.GainsBytes, (long)rows * S * e, "Qwen4Exp write-gain scratch");
        var cfg = q4.Q4;
        Q4Ensure(ref q4.Iq, ref q4.IqBytes, (long)rows * cfg.IndexerHeadCount * cfg.IndexerKeyLength * e, "Qwen4Exp indexer query scratch");
        Q4Ensure(ref q4.Ik, ref q4.IkBytes, (long)rows * cfg.IndexerKeyLength * e, "Qwen4Exp indexer key scratch");
    }

    private void Q4EnsureIndexerCapacity(Q4Indexer ix, int blocks)
    {
        if (blocks <= ix.PooledCapacityBlocks && ix.Pooled != 0) return;
        var q4 = _q4!;
        int cap = Math.Max(1024, (blocks + 1023) / 1024 * 1024);
        long bytes = (long)cap * q4.Q4.IndexerKeyLength * q4.IndexerBytesPerElement;
        AdmitDeviceGrowth(bytes, $"Qwen4Exp indexer pooled keys ({cap} blocks)");
        nint fresh = AllocDevice(bytes);
        if (ix.Pooled != 0)
        {
            long keep = (long)(ix.TokenCount / q4.IndexerBlockSize) * q4.Q4.IndexerKeyLength * q4.IndexerBytesPerElement;
            if (keep > 0) CudaDriverApi.cuMemcpyDtoDAsync_v2(fresh, ix.Pooled, (nuint)keep, _stream.Handle).ThrowOnError();
            _stream.Synchronize();
            CudaDriverApi.cuMemFree_v2(ix.Pooled);
        }
        ix.Pooled = fresh;
        ix.PooledCapacityBlocks = cap;
    }

    // ───────────────────────────────── forward ─────────────────────────────────

    private ITensor ForwardQwen4Exp(ReadOnlySpan<int> tokenIds, ReadOnlySpan<int> positions, int deviceId, IKvCache? kvCache, bool lastTokenLogitsOnly)
    {
        var q4 = _q4!;
        int T = tokenIds.Length;
        if (T == 0 || T != positions.Length) throw new ArgumentException("tokenIds and positions must have equal, non-zero length.");
        for (int i = 0; i < T; i++)
        {
            if ((uint)tokenIds[i] >= (uint)Config.VocabSize)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), $"Token ID {tokenIds[i]} at index {i} is out of range [0, {Config.VocabSize}).");
            if ((uint)positions[i] >= (uint)Config.MaxSequenceLength)
                throw new ArgumentOutOfRangeException(nameof(positions), $"Position {positions[i]} at index {i} exceeds max sequence length {Config.MaxSequenceLength}.");
            if (i > 0 && positions[i] != positions[i - 1] + 1)
                throw new ArgumentException("Qwen4Exp CUDA forwards need consecutive positions (the QSA indexer pools whole blocks of consecutive tokens).", nameof(positions));
        }
        if (kvCache is not null && kvCache is not CudaHybridKvCacheHandle)
            throw new ArgumentException($"Qwen4Exp CUDA needs the KV handle from CreateKvCache (got {kvCache.GetType().Name}).", nameof(kvCache));
        if (kvCache is null && positions[0] != 0)
            throw new NotSupportedException("Qwen4Exp CUDA: an uncached forward must start at position 0 (it is an independent window); pass the KV handle from CreateKvCache to continue a sequence.");

        _context.MakeCurrent();
        // A forward at position 0 starts a new sequence whether or not a KV handle is supplied (the CPU host resets with a cache too, #1789): drop the model-owned GDN + conv,
        // indexer and n-gram state first (#1786).
        if (positions[0] == 0) { ResetSequenceState(); }
        else
        {
            foreach (var ix in q4.Indexers)
                if (ix is not null && ix.TokenCount != positions[0])
                    throw new InvalidOperationException(
                        $"Qwen4Exp CUDA: the QSA indexer holds {ix.TokenCount} tokens but this forward starts at position {positions[0]}. After a KV rollback the recurrent state must be " +
                        "restored from CheckpointRecurrentState (RestoreRecurrentState) so the indexer's partial block follows it.");
        }

        if (kvCache is CudaHybridKvCacheHandle handle)
        {
            _f16CacheCurrentLength = HybridKvLengthBookkeeping.SyncToCommitted(_f16CacheCurrentLength, Span<int>.Empty, handle.CurrentLength);
            handle.Advance(positions[T - 1] + 1);
            if (!ReferenceEquals(kvCache, _lastForwardKvCache)) { _lastForwardKvCache = kvCache; _f16CacheCurrentLength = 0; }
            EnsureF16KvCache(kvCache.MaxLength, Config.NumKvHeads, Config.HeadDim);
        }
        else
        {
            // Uncached window: this call's K/V for EVERY QSA layer live in per-call F16 scratch, one [T, kvElems] slab per attention layer (a later chunk reads
            // its own layer's earlier rows, so the layers cannot share a slab), indexed by absolute position.
            int kvElems = Config.NumKvHeads * Config.HeadDim;
            long slabBytes = (long)T * KvRowBytes(kvElems) * _attentionLayerCount;
            Q4Ensure(ref q4.UncachedK, ref q4.UncachedKBytes, slabBytes, "Qwen4Exp uncached K scratch (per attention layer)");
            Q4Ensure(ref q4.UncachedV, ref q4.UncachedVBytes, slabBytes, "Qwen4Exp uncached V scratch (per attention layer)");
            _q4UncachedRows = T;
        }

        int chunk = Math.Max(1, ResolveQ4Chunk(T));
        Q4EnsureChunkScratch(chunk);
        _state.EnsureCapacity(chunk);
        // #2185: a forward that carries an MTP state absorbs every chunk into the head as it goes (the chunk's residual rows are overwritten by the next chunk).
        var mtp = _fwdMtp;
        int capFirst = 0;
        if (mtp is not null)
        {
            mtp.BeginAbsorb(positions[0], T);
            capFirst = T - Math.Min(T, CudaQwen4ExpMtpState.CaptureRows);
            mtp.CapturedFirst = capFirst;
            mtp.CapturedTotal = T;
        }
        int vocab = Config.VocabSize;
        int totalRows = lastTokenLogitsOnly ? 1 : T;
        var result = UnmanagedTensor.Allocate(new TensorShape(totalRows, vocab), DType.Float32, deviceId);
        try
        {
            for (int c0 = 0; c0 < T; c0 += chunk)
            {
                int tc = Math.Min(chunk, T - c0);
                bool lastChunk = c0 + tc == T;
                int headRows = lastTokenLogitsOnly ? (lastChunk ? 1 : 0) : tc;
                int resultRow = lastTokenLogitsOnly ? 0 : c0;
                var chunkPositions = positions.Slice(c0, tc);
                if (c0 > 0 && Q4Mutation == Q4Mutant.ChunkPositionShift) { var shifted = chunkPositions.ToArray(); for (int i = 0; i < shifted.Length; i++) shifted[i] += 1000; chunkPositions = shifted; }
                ForwardQwen4ExpChunk(tokenIds.Slice(c0, tc), chunkPositions, kvCache, tc, headRows, result, resultRow);
                if (mtp is not null) AbsorbMtpChunk(mtp, tokenIds.Slice(c0, tc), positions[0], c0, tc, capFirst);
            }
            if (mtp is not null)
            {
                mtp.SetCovered(positions[0] + T);
                mtp.SeedFromCapturedRow(T - 1);   // the next draft step pairs the last token with the batch's last residual row (the decoder re-seeds after a verify)
            }
            _stream.Synchronize();
        }
        catch
        {
            result.Dispose();
            throw;
        }
        return result;
    }

    private void ForwardQwen4ExpChunk(ReadOnlySpan<int> tokens, ReadOnlySpan<int> positions, IKvCache? kvCache, int tc, int headRows, UnmanagedTensor result, int resultRow)
    {
        var q4 = _q4!;
        nint streamH = _stream.Handle;
        int H = Config.HiddenSize, S = q4.Streams;
        float eps = Config.NormEpsilon;
        bool reference = q4.Reference;

        fixed (int* tp = tokens) CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.TokenIdsDevice, (nint)tp, (nuint)(tc * sizeof(int)), streamH).ThrowOnError();
        fixed (int* pp = positions) CudaDriverApi.cuMemcpyHtoDAsync_v2(_state.PositionsDevice, (nint)pp, (nuint)(tc * sizeof(int)), streamH).ThrowOnError();

        // ── embedding -> HiddenState (F32) -> 4 residual streams ──
        if (Q4StageProfile is not null) { _stream.Synchronize(); _q4StageT0 = System.Diagnostics.Stopwatch.GetTimestamp(); }
        Q4EmbedRows(tokens, tc);
        _kernels.LaunchQ4eBroadcast(reference, _state.HiddenState, q4.Residual, tc, S, H, streamH);
        Q4Stage("embed");

        for (int il = 0; il < _layers.Length; il++)
        {
            ref readonly DeviceLayer lw = ref _layers[il];
            if (_moeLora is { } layerLora) { layerLora.Layer = il; layerLora.Mutation = LoraMutation; }

            if (q4.Ple[il] is { } ple && Q4Mutation != Q4Mutant.SkipPle) { Q4ApplyPle(il, ple, tokens, tc); Q4Stage("ple"); }

            // ── token mixer: GR read -> block -> GR write ──
            Q4GrRead(q4.AttnGr[il], tc, wantInject: true, Qwen4ExpLoraSites.AttnHc);
            Q4Stage("gr_read");
            if (lw.Gdn is { } gdnW) { ForwardGdnBody(gdnW, il, tc, H, eps); Q4Stage("gdn"); }
            else { ForwardQsaBody(lw.FullAttn!.Value, q4.Indexers[il]!, il, tc, positions, kvCache); Q4Stage("qsa"); }
            _kernels.LaunchQ4eWrite(reference, q4.Residual, _state.NormOutput, q4.Gains, tc, S, H, streamH);
            Q4Stage("gr_write");

            // ── MoE ──
            Q4GrRead(q4.FfnGr[il], tc, wantInject: true, Qwen4ExpLoraSites.MlpHc);
            Q4Stage("gr_read");
            if (lw.Moe.SharedGateDevice is { Length: > 0 })
                CudaDriverApi.cuMemcpyDtoDAsync_v2(_state.GateScratch, _state.NormOutput, (nuint)((long)tc * H * sizeof(float)), streamH).ThrowOnError();
            ForwardMoeBody(lw, il, tc, H);
            Q4Stage(IsCpuMoeLayer(lw) ? "moe_cpu_leg" : "moe");
            _kernels.LaunchQ4eWrite(reference, q4.Residual, _state.NormOutput, q4.Gains, tc, S, H, streamH);
            Q4Stage("gr_write");
        }

        if (headRows <= 0) return;

        // ── head mixer (replaces the final norm) + LM head, on the last `headRows` rows ──
        int firstRow = tc - headRows;
        if (_moeLora is { } headLora) headLora.Layer = Qwen4ExpLoraSites.HeadLayer;   // the head mixer's sites are model level (#2252)
        // #2292: the head runs in tiles of Q4HeadTileRows rows, so the F32 logits scratch is tile x vocab (127 MiB at 128 rows over this 248k vocabulary) however many rows the chunk
        // returns: a 2048-row chunk that returns every row's logits no longer needs 2 GiB of device scratch for them. A one-row (decode / last-token) head is one tile, unchanged.
        for (int t0 = 0; t0 < headRows; t0 += Q4HeadTileRows)
        {
            int n = Math.Min(Q4HeadTileRows, headRows - t0);
            nint resRows = q4.Residual + (nint)((long)(firstRow + t0 + (t0 > 0 && Q4Mutation == Q4Mutant.HeadTileRowShift ? 1 : 0)) * S * H * q4.ResidualBytesPerElement);
            Q4GrReadFrom(q4.Head, resRows, n, wantInject: false, Qwen4ExpLoraSites.HeadHc);
            _state.EnsureLogitsCapacity(n);
            GemmLmHead(_outputDevice, _outputQt, _state.NormOutput, _state.Logits, _outputOutputDim, _outputInputDim, n);
            Q4Stage("head");
            _stream.Synchronize();
            long bytes = (long)n * Config.VocabSize * sizeof(float);
            CudaDriverApi.cuMemcpyDtoH_v2(result.DataPointer + (nint)((long)(resultRow + t0) * Config.VocabSize * sizeof(float)), _state.Logits, (nuint)bytes).ThrowOnError();
        }
    }

    /// <summary>Rows of the LM head per tile (#2292).</summary>
    internal const int Q4HeadTileRows = 128;

    /// <summary>Gated-residual read over the whole chunk residual: leaves the block input in NormOutput and (optionally) the write gains in <c>Gains</c>.</summary>
    private void Q4GrRead(Q4GrWeights gr, int rows, bool wantInject, string? loraStem = null) => Q4GrReadFrom(gr, _q4!.Residual, rows, wantInject, loraStem);

    /// <summary>
    /// <paramref name="loraStem"/> is the adapter module of this mixer (<see cref="Qwen4ExpLoraSites"/>) of <see cref="CudaMoeLoraHook.Layer"/>; its three deltas join the projection outputs where the CPU host's do (#2252):
    /// down before the low-rank activation, up before the mix-and-mean, inject before the inject-gain activation. The compact arm's scratch is F16 (F16-activation kernels, in place), the reference arm's F32.
    /// </summary>
    private void Q4GrReadFrom(Q4GrWeights gr, nint residual, int rows, bool wantInject, string? loraStem = null)
    {
        var q4 = _q4!;
        nint streamH = _stream.Handle;
        int S = q4.Streams, H = Config.HiddenSize;
        bool reference = q4.Reference, h = !reference;   // compact: the scratch is F16 and the GEMMs read / write it in place
        _kernels.LaunchQ4eGroupRmsNorm(reference, residual, gr.Norm, q4.Xn, rows * S, S, H, Config.NormEpsilon, streamH);
        Q4FakeQ8(q4.Xn, rows * S, H);
        Q4Gemm(gr.Down, gr.DownQt, q4.Xn, h, q4.Low, h, gr.DownOut, gr.DownIn, rows);
        Q4GrLora(loraStem, Qwen4ExpLoraSites.Down, q4.Xn, q4.Low, rows, h);
        _kernels.LaunchQ4eActivateLowRank(reference, q4.Low, (long)rows * gr.DownOut, S, streamH);
        Q4FakeQ8(q4.Low, rows, gr.DownOut);
        Q4Gemm(gr.Up, gr.UpQt, q4.Low, h, q4.Mix, h, gr.UpOut, gr.UpIn, rows);
        Q4GrLora(loraStem, Qwen4ExpLoraSites.Up, q4.Low, q4.Mix, rows, h);
        Q4FakeQ8(q4.Mix, rows * S, H);
        _kernels.LaunchQ4eMixAndMean(reference, q4.Mix, q4.Xn, _state.NormOutput, rows, S, H, streamH);
        if (wantInject && gr.Inject != 0)
        {
            Q4Gemm(gr.Inject, gr.InjectQt, q4.Xn, h, q4.Gains, h, gr.InjectOut, gr.InjectIn, rows);
            Q4GrLora(loraStem, Qwen4ExpLoraSites.Inject, q4.Xn, q4.Gains, rows, h);
            _kernels.LaunchQ4eInjectGains(reference, q4.Gains, (long)rows * S, S, streamH);
            Q4FakeQ8(q4.Gains, rows, S);
        }
    }

    /// <summary>One gated-residual mixer delta (#2252) over <paramref name="rows"/> token rows: the input and output scratch are <c>[rows, inDim]</c> / <c>[rows, outDim]</c> views, F16 on the compact arm, F32 on the reference arm.</summary>
    private void Q4GrLora(string? stem, string part, nint x, nint y, int rows, bool f16)
    {
        if (stem is null || _moeLora is not { } lora) return;
        if (f16) lora.ApplySiteF16(_kernels, _stream.Handle, stem + part, x, y, rows);
        else lora.ApplySite(_kernels, _stream.Handle, stem + part, x, y, rows);
    }

    private void Q4EmbedRows(ReadOnlySpan<int> tokens, int tc)
    {
        nint streamH = _stream.Handle;
        int H = Config.HiddenSize;
        if (_tokenEmbedQt is QuantizationType.F32 or QuantizationType.F16 or QuantizationType.Q8_0)
        {
            _kernels.LaunchEmbeddingLookupF32(_tokenEmbedDevice, _tokenEmbedQt, _state.TokenIdsDevice, _state.HiddenState, tc, H, streamH);
            return;
        }
        // Block-quantized table (Q4_K / Q5_K / Q6_K / IQ*): dequantize only the looked-up rows to F16 and widen (no F32 copy of the vocab table, CLAUDE.md rule 2).
        long rowBytes = Dequantize.RowByteSize(H, _tokenEmbedQt);
        EnsureActivF16InScratch((long)tc * H);
        for (int t = 0; t < tc; t++)
            _kernels.LaunchDequantToF16(_tokenEmbedDevice + (nint)(tokens[t] * rowBytes), _tokenEmbedQt, _activF16InScratch + (nint)((long)t * H * sizeof(ushort)), H, streamH);
        _kernels.LaunchConvertF16ToF32(_activF16InScratch, _state.HiddenState, tc * H, streamH);
    }

    /// <summary>
    /// The n-gram (PLE) layer: round-trips the residual through the host (<see cref="Qwen4ExpPleBranch.Apply"/>, bit-identical to the CPU host), exactly as the
    /// Vulkan host does. One layer on the released model; the table stays in the host mapping.
    /// </summary>
    private void Q4ApplyPle(int layer, Qwen4ExpPleBranch ple, ReadOnlySpan<int> tokens, int tc)
    {
        var q4 = _q4!;
        if (PleDeviceEnabled && !q4.Reference && q4.PleDev?[layer] is { } pdev && _kernels.HasQwen4ExpPleDevice)
        {
            Q4ApplyPleDevice(layer, pdev, ple, tokens, tc);
            return;
        }
        nint streamH = _stream.Handle;
        long n = (long)tc * q4.Streams * Config.HiddenSize;
        if (!q4.Reference)
        {
            // Compact: the BF16 residual goes to the host as is. Default (f32) widens / narrows there with exactly the device conversions (BF16 -> F32 is exact, F32 -> BF16 rounds
            // to nearest even), so no F32 device staging is needed. DOTLLM_CUDA_Q4E_PLE_STAGE=bf16 (#2228) skips the F32 host copy too: the branch reads the BF16 bits and rounds once
            // after its F32 adds (Qwen4ExpPleBranch.ApplyBf16), staging 2 bytes per element instead of 6. Proven: the branch's output is bit-identical to the f32 path per op (unit tests on the branch, same inputs).
            // NOT proven: end-to-end greedy text on the real model. The f32-vs-bf16 greedy text differed there, but that run is confounded by #2270 (the CPU expert leg's timing-chosen GPU/CPU split makes logits
            // non-deterministic run to run) and had no same-arm control, so it neither confirms nor refutes the per-op identity at model level.
            _stream.Synchronize();
            if (q4.PleHostBf16 is null || q4.PleHostBf16.Length < n) q4.PleHostBf16 = new ushort[n];
            if (PleStageBf16)
            {
                fixed (ushort* bp = q4.PleHostBf16)
                {
                    CudaDriverApi.cuMemcpyDtoH_v2((nint)bp, q4.Residual, (nuint)(n * sizeof(ushort))).ThrowOnError();
                    ple.ApplyBf16(tokens, q4.PleState[layer]!, new Span<ushort>(bp, checked((int)n)));
                    CudaDriverApi.cuMemcpyHtoD_v2(q4.Residual, (nint)bp, (nuint)(n * sizeof(ushort))).ThrowOnError();
                }
                return;
            }
            if (q4.PleHost is null || q4.PleHost.Length < n) q4.PleHost = new float[n];
            fixed (ushort* bp = q4.PleHostBf16)
            fixed (float* hp = q4.PleHost)
            {
                CudaDriverApi.cuMemcpyDtoH_v2((nint)bp, q4.Residual, (nuint)(n * sizeof(ushort))).ThrowOnError();
                for (long i = 0; i < n; i++) hp[i] = BitConverter.Int32BitsToSingle(bp[i] << 16);
                ple.Apply(tokens, q4.PleState[layer]!, new Span<float>(hp, checked((int)n)));
                for (long i = 0; i < n; i++) bp[i] = Q4Bf16RoundNearestEven(hp[i]);
                CudaDriverApi.cuMemcpyHtoD_v2(q4.Residual, (nint)bp, (nuint)(n * sizeof(ushort))).ThrowOnError();
            }
            return;
        }
        _kernels.LaunchQ4eResidualToF32(q4.Reference, q4.Residual, q4.Xn, n, streamH);
        _stream.Synchronize();
        if (q4.PleHost is null || q4.PleHost.Length < n) q4.PleHost = new float[n];
        fixed (float* hp = q4.PleHost)
        {
            CudaDriverApi.cuMemcpyDtoH_v2((nint)hp, q4.Xn, (nuint)(n * sizeof(float))).ThrowOnError();
            ple.Apply(tokens, q4.PleState[layer]!, new Span<float>(hp, checked((int)n)));
            CudaDriverApi.cuMemcpyHtoD_v2(q4.Xn, (nint)hp, (nuint)(n * sizeof(float))).ThrowOnError();
        }
        _kernels.LaunchQ4eResidualFromF32(q4.Reference, q4.Xn, q4.Residual, n, streamH);
    }


    /// <summary>
    /// #2239: run the n-gram (PLE) branch on the device (<b>on by default</b>; <c>DOTLLM_CUDA_Q4E_PLE_DEVICE=0</c> at load, or <see cref="PleDeviceEnabled"/> false before the model is built, keeps the host branch).
    /// The host hashes the ids and copies the needed PACKED table rows (<c>numHeads * RowBytes</c> per token, the one PLE host bounce); the device decodes them, runs both projections
    /// (BF16 weights, F16 activations), norms + gate + dilated conv (F32 conv input / history, PRECISION.md E23) + the BF16 residual add, all stream-ordered: no residual download / upload.
    /// Not bit-identical to the host branch (reduction order, <c>expf</c>, F16 gathered rows / projections): gated on KL. The conv history of a sequence lives on the device while this is on,
    /// so the switch must not flip mid-sequence.
    /// </summary>
    internal static bool PleDeviceEnabled { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_CUDA_Q4E_PLE_DEVICE") != "0";

    /// <summary>Test seam (#2239 mutants): 0 none, 1 hash window one token off, 2 wrong hash multiplier, 3 the carried window never advances, 4 wrong table-row offset (all read per forward by the host row gather), 5 the checkpoint restore skips the device conv history, 6 the ping-pong never flips, 7 conv taps read with dilation - 1.</summary>
    internal static int PleDeviceMutant { get; set; }

    /// <summary>Test hook: forwards (chunks) the device n-gram branch ran for layer <paramref name="layer"/>.</summary>
    internal long PleDeviceForwards(int layer) => _q4?.PleDev?[layer]?.ForwardCount ?? 0;

    /// <summary>Test hook: whether layer <paramref name="layer"/>'s n-gram table is mapped for the device kernels.</summary>
    internal bool PleDeviceResident(int layer) => _q4?.PleDev?[layer] is not null;

    private void Q4ApplyPleDevice(int layer, Q4PleDevice pd, Qwen4ExpPleBranch ple, ReadOnlySpan<int> tokens, int tc)
    {
        var q4 = _q4!;
        nint s = _stream.Handle;
        int hc = q4.Streams, hidden = Config.HiddenSize, row = hc * hidden, emb = pd.NumHeads * pd.RowDim;
        var st = q4.PleState[layer]!;
        Q4Ensure(ref pd.Emb, ref pd.EmbBytes, (long)tc * emb * sizeof(ushort), "Qwen4Exp n-gram embedding rows");
        Q4Ensure(ref pd.Key, ref pd.KeyBytes, (long)tc * row * sizeof(ushort), "Qwen4Exp n-gram key rows");
        Q4Ensure(ref pd.Val, ref pd.ValBytes, (long)tc * hidden * sizeof(ushort), "Qwen4Exp n-gram value rows");
        Q4Ensure(ref pd.Normed, ref pd.NormedBytes, (long)tc * row * sizeof(float), "Qwen4Exp n-gram conv input rows");
        Q4Ensure(ref pd.Gate, ref pd.GateBytes, (long)tc * hc * sizeof(float), "Qwen4Exp n-gram gates");
        // llama.cpp-style host get_rows BEFORE the graph: hash the ids, copy only the needed rows (still packed) out of the table mapping in place, upload them (rule 3: this
        // is the one PLE host bounce, numHeads * RowBytes per token = 1152 B on Qwen4-35B-A3B); the device decodes them.
        ReadOnlySpan<int> window = st.TokenHistory;
        if (PleDeviceMutant == 1) window = new[] { window[1], tokens[0] };   // mutant: the hash window slid one token too far
        long[]? mult = null, offs = null;
        if (PleDeviceMutant == 2) { mult = (long[])ple.Multipliers.Clone(); mult[0] += 2; }   // mutant: a wrong hash multiplier
        if (PleDeviceMutant == 4) { offs = (long[])ple.HeadOffsets.Clone(); offs[0] += 1; }   // mutant: a wrong table row of one head
        long packed = (long)tc * pd.NumHeads * pd.RowBytes;
        Q4Ensure(ref pd.Rows, ref pd.RowsBytes, packed, "Qwen4Exp n-gram packed rows");
        byte[] raw = System.Buffers.ArrayPool<byte>.Shared.Rent((int)packed);
        try
        {
            ple.GatherRawRows(tokens, window, raw.AsSpan(0, (int)packed), mult, offs);
            fixed (byte* rp = raw) CudaDriverApi.cuMemcpyHtoDAsync_v2(pd.Rows, (nint)rp, (nuint)packed, s).ThrowOnError();
        }
        finally { System.Buffers.ArrayPool<byte>.Shared.Return(raw); }
        pd.RowBytesCopied += packed;
        _kernels.LaunchQ4ePleGather(pd.Rows, pd.Emb, tc, pd.NumHeads, pd.RowDim, pd.TableKind, pd.RowBytes, s);
        Q4Gemm(pd.KeyW, pd.KeyQt, pd.Emb, true, pd.Key, true, pd.KeyOut, pd.KeyIn, tc);
        Q4Gemm(pd.ValW, pd.ValQt, pd.Emb, true, pd.Val, true, pd.ValOut, pd.ValIn, tc);
        _kernels.LaunchQ4ePleA(false, pd.Key, q4.Residual, pd.Val, pd.Gamma, pd.Normed, pd.Gate, tc, hc, hidden, Config.NormEpsilon, s);
        _kernels.LaunchQ4ePleB(false, q4.Residual, pd.Val, pd.Gate, pd.Normed, pd.Live, pd.Tap, tc, hc, hidden, ple.ConvKernel, PleDeviceMutant == 7 ? ple.NgramSize - 1 : ple.NgramSize, pd.HistRows, s);   // mutant 7: taps one row too close
        _kernels.LaunchQ4ePleHist(pd.Live, pd.Normed, pd.Other, row, pd.HistRows, tc, s);
        if (PleDeviceMutant != 6) pd.Cur ^= 1;   // mutant 6: the ping-pong never flips
        if (PleDeviceMutant != 3) Qwen4ExpPle.AdvanceHistory(st.TokenHistory, tokens);   // mutant 3: stale previous-token ids at decode
        pd.ForwardCount++;
    }

    /// <summary>
    /// Builds the device side of one n-gram layer, or returns null (logged, never silent) when it cannot run there (an unsupported table type / n-gram order). The table stays a
    /// host mapping (nothing resident, nothing pinned): the host copies the needed packed rows per forward.
    /// </summary>
    private static Q4PleDevice? TryBuildPleDevice(GgufDataBase dataBase, GgufTensorDescriptor keyD, GgufTensorDescriptor valD, Qwen4ExpPleBranch ple, List<nint> allocs)
    {
        void Log(string m) => Console.Error.WriteLine("[dotLLM] qwen4exp PLE on the device: " + m);
        int kind = ple.TableQuantType switch { QuantizationType.F32 => 0, QuantizationType.F16 => 1, QuantizationType.BF16 => 2, QuantizationType.IQ4_NL => 3, _ => -1 };
        if (kind < 0) { Log($"stays on the host: the table type {ple.TableQuantType} has no device row decoder."); return null; }
        if (ple.NgramSize != 3 || ple.Hidden % 2 != 0 || (kind == 3 && ple.RowDim % 32 != 0)) { Log("stays on the host: n-gram order / row geometry not covered by the kernels."); return null; }
        int hc = ple.Hc, hidden = ple.Hidden, row = hc * hidden, numHeads = ple.NumHeads;
        var pd = new Q4PleDevice
        {
            TableKind = kind, RowBytes = Dequantize.RowByteSize(ple.RowDim, ple.TableQuantType),
            HistRows = (ple.ConvKernel - 1) * ple.NgramSize, Row = row, RowDim = ple.RowDim, NumHeads = numHeads,
        };
        try
        {
            pd.KeyW = UploadRawTensor(dataBase, keyD, allocs); pd.KeyQt = keyD.QuantizationType; pd.KeyIn = keyD.Shape[0]; pd.KeyOut = keyD.Shape[1];
            pd.ValW = UploadRawTensor(dataBase, valD, allocs); pd.ValQt = valD.QuantizationType; pd.ValIn = valD.Shape[0]; pd.ValOut = valD.Shape[1];
            var gamma = new float[3 * row];
            ple.NormKey.CopyTo(gamma, 0); ple.NormQuery.CopyTo(gamma, row); ple.NormConv.CopyTo(gamma, 2 * row);
            pd.Gamma = UploadFloats(gamma, allocs);
            pd.Tap = UploadFloats(ple.ConvTapMajor, allocs);
            long histBytes = (long)pd.HistRows * row * sizeof(float);
            pd.HistA = AllocDevice(histBytes); pd.HistB = AllocDevice(histBytes);
            CudaDriverApi.cuMemsetD8_v2(pd.HistA, 0, (nuint)histBytes).ThrowOnError();
            CudaDriverApi.cuMemsetD8_v2(pd.HistB, 0, (nuint)histBytes).ThrowOnError();
        }
        catch { pd.Free(); throw; }
        Log($"key / value weights {pd.KeyQt} resident; the table stays a host mapping, {numHeads * pd.RowBytes} B of packed rows per token are copied per forward.");
        return pd;
    }

    private static nint UploadFloats(float[] data, List<nint> allocs)
    {
        nint d = AllocDevice((long)data.Length * sizeof(float), allocs);
        fixed (float* p = data) CudaDriverApi.cuMemcpyHtoD_v2(d, (nint)p, (nuint)((long)data.Length * sizeof(float))).ThrowOnError();
        return d;
    }

    /// <summary>
    /// Test hook (#2239): runs only the device n-gram branch for layer <paramref name="layer"/> on the BF16 residual rows <paramref name="residualBf16"/> (<c>[tokens, streams*hidden]</c> raw bits)
    /// and returns the corrected residual. The hash window and conv history carry across calls, so a sequence of calls is a sequence of chunks.
    /// </summary>
    internal ushort[] Q4PleDeviceApplyForTests(int layer, ReadOnlySpan<int> tokens, ReadOnlySpan<ushort> residualBf16)
    {
        var q4 = _q4!;
        int tc = tokens.Length;
        long n = (long)tc * q4.Streams * Config.HiddenSize;
        if (residualBf16.Length != n) throw new ArgumentException("residual must be [tokens, streams*hidden] BF16 bits.", nameof(residualBf16));
        Q4EnsureChunkScratch(tc);
        fixed (ushort* rp = residualBf16) CudaDriverApi.cuMemcpyHtoD_v2(q4.Residual, (nint)rp, (nuint)(n * sizeof(ushort))).ThrowOnError();
        bool prior = PleDeviceEnabled;
        PleDeviceEnabled = true;
        try { Q4ApplyPleDevice(layer, q4.PleDev![layer]!, q4.Ple[layer]!, tokens, tc); }
        finally { PleDeviceEnabled = prior; }
        _stream.Synchronize();
        var host = new ushort[n];
        fixed (ushort* hp = host) CudaDriverApi.cuMemcpyDtoH_v2((nint)hp, q4.Residual, (nuint)(n * sizeof(ushort))).ThrowOnError();
        return host;
    }

    /// <summary>Test seam (#2239): a recurrent checkpoint of the n-gram state (host window + device conv history) only; pair with <see cref="Q4PleRestoreForTests"/>.</summary>
    internal object Q4PleCheckpointForTests() => CheckpointQwen4Exp(null)!;

    /// <summary>Test seam (#2239): restores a <see cref="Q4PleCheckpointForTests"/> checkpoint.</summary>
    internal void Q4PleRestoreForTests(object checkpoint) => RestoreQwen4Exp((Q4Checkpoint)checkpoint);

    /// <summary>Test seam: the host reference branch (<see cref="Qwen4ExpPleBranch.ApplyBf16"/>'s owner) of <paramref name="layer"/>.</summary>
    internal Qwen4ExpPleBranch? Q4PleBranchForTests(int layer) => _q4?.Ple[layer];

    /// <summary>Test seam (#2228): host staging of the n-gram layer's residual, true = BF16 bits, false = F32; null follows <c>DOTLLM_CUDA_Q4E_PLE_STAGE</c> (<c>f32</c> by default).</summary>
    internal bool? PleStageBf16Override { get; set; }

    /// <summary>Host bytes currently held for the n-gram layer's residual staging (F32 copy + BF16 bounce, or BF16 alone); for the #2228 byte accounting.</summary>
    internal long PleStagingBytes => (_q4?.PleHost?.Length ?? 0) * 4L + (_q4?.PleHostBf16?.Length ?? 0) * 2L;

    private static bool? s_pleStageBf16Env;

    private bool PleStageBf16 => PleStageBf16Override ?? (s_pleStageBf16Env ??= ParsePleStageEnv(Environment.GetEnvironmentVariable("DOTLLM_CUDA_Q4E_PLE_STAGE")));

    /// <summary>Unset or <c>f32</c> = F32 host staging (default until decided), <c>bf16</c> = BF16 staging; any other value is an error rather than a silent default.</summary>
    internal static bool ParsePleStageEnv(string? v) => string.IsNullOrWhiteSpace(v) || v.Equals("f32", StringComparison.OrdinalIgnoreCase) ? false
        : v.Equals("bf16", StringComparison.OrdinalIgnoreCase) ? true
        : throw new ArgumentException($"DOTLLM_CUDA_Q4E_PLE_STAGE='{v}' is not one of f32, bf16.");

    /// <summary>F32 -> BF16 round to nearest even, as <c>__float2bfloat16_rn</c> (NaN -> the canonical quiet NaN 0x7FFF).</summary>
    internal static ushort Q4Bf16RoundNearestEven(float f)
    {
        uint u = BitConverter.SingleToUInt32Bits(f);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFF;
        u += 0x7FFFu + ((u >> 16) & 1u);
        return (ushort)(u >> 16);
    }

    /// <summary>
    /// A projection whose input and / or output is F16 scratch (<paramref name="xF16"/> / <paramref name="yF16"/>). The compact arm's per-chunk scratch is F16,
    /// and the projections consume and produce F16 anyway (the F32 entry <see cref="Gemm"/> only converts at its edges), so this skips those conversions and
    /// stores nothing wider (CLAUDE.md precision rule 1). With both flags false it is <see cref="Gemm"/>. F32 weights (synthetic fixtures) go through the
    /// bounded F16 weight-dequant scratch like any prefill projection.
    /// </summary>
    private void Q4Gemm(nint weight, QuantizationType qt, nint x, bool xF16, nint y, bool yF16, int m, int k, int rows)
    {
        if (!xF16 && !yF16) { Gemm(weight, qt, x, y, m, k, rows); return; }
        nint streamH = _stream.Handle;
        nint xin = x, yout = y;
        if (!xF16)
        {
            EnsureActivF16InScratch((long)rows * k);
            _kernels.LaunchConvertF32ToF16(x, _activF16InScratch, checked(rows * k), streamH);
            xin = _activF16InScratch;
        }
        if (!yF16)
        {
            EnsureActivF16OutScratch((long)rows * m);
            yout = _activF16OutScratch;
        }
        if (rows == 1 && qt != QuantizationType.F32 && (qt == QuantizationType.F16 || _kernels.HasMmq(qt) || _kernels.HasQuantizedGemvKernel(qt)))
        {
            if (qt == QuantizationType.F16) CudaGemm.GemvF16(_cublas.Handle, weight, xin, yout, m, k, streamH);
            else if (_kernels.HasMmq(qt) && !CudaKernels.ForceDirectGemv) _kernels.LaunchQuantizedGemvMmq(weight, qt, xin, yout, m, k, preqScratch: 0, streamH);
            else _kernels.LaunchQuantizedGemv(weight, qt, xin, yout, m, k, streamH);
        }
        else
        {
            long totalElems = (long)m * k;
            EnsureDequantScratchF16Weight(totalElems);   // #495: demand-sized, grow-only, admitted against free VRAM
            _kernels.LaunchDequantToF16(weight, qt, _dequantScratchF16Weight, checked((int)totalElems), streamH);
            CudaGemm.LinearF16(_cublas.Handle, xin, _dequantScratchF16Weight, yout, rows, k, m, streamH);
        }
        if (!yF16) _kernels.LaunchConvertF16ToF32(yout, y, checked(rows * m), streamH);
    }

    // ───────────────────────────────── QSA layer ─────────────────────────────────

    /// <summary>
    /// QSA attention layer: the Qwen3.5 full-attention projections (fused <c>[q | gate]</c>, k, v, o; LoRA sites as the hybrid), the indexer, and the gather attention
    /// over the F16 K/V cache (dense while the visible block count fits the budget, selected blocks plus the partial tail beyond it). Block input in NormOutput;
    /// the output replaces it.
    /// </summary>
    private void ForwardQsaBody(in DeviceFullAttn attn, Q4Indexer ix, int layer, int tc, ReadOnlySpan<int> positions, IKvCache? kvCache)
    {
        var q4 = _q4!;
        var cfg = q4.Q4;
        nint streamH = _stream.Handle;
        int nH = Config.NumAttentionHeads, nKv = Config.NumKvHeads, d = Config.HeadDim;
        int qElems = nH * d, kvElems = nKv * d;
        int idxHeads = cfg.IndexerHeadCount, idxDim = cfg.IndexerKeyLength, bs = q4.IndexerBlockSize, budget = q4.BudgetBlocks;
        float eps = Config.NormEpsilon;
        nint normOut = _state.NormOutput, qgBuf = _state.QGateScratch, q = _state.QScratch, k = _state.KScratch, v = _state.VScratch;
        nint gate = _state.GateScratch, attnOut = _state.AttnOutput;

        Gemm(attn.QDevice, attn.QQt, normOut, qgBuf, attn.QOutputDim, attn.QInputDim, tc);
        ApplyLoraSite("q_proj", normOut, qgBuf, tc);   // on the FUSED [q | gate] output, before the split
        _kernels.LaunchQ4eSplitQGate(qgBuf, q, gate, tc, nH, d, streamH);
        Gemm(attn.KDevice, attn.KQt, normOut, k, attn.KOutputDim, attn.KInputDim, tc);
        Gemm(attn.VDevice, attn.VQt, normOut, v, attn.VOutputDim, attn.VInputDim, tc);
        nint kPreLora = 0;
        if (Q4Mutation == Q4Mutant.TqEncodeBeforeKLora && _q4eTq is not null)
        {
            // Test seam: a copy of K taken before the k_proj delta; QK-norm and RoPE are applied to it below and it is what the encode reads.
            Q4Ensure(ref _tqMutScratch, ref _tqMutScratchBytes, (long)tc * kvElems * sizeof(float), "Qwen4Exp TurboQuant mutant scratch");
            CudaDriverApi.cuMemcpyDtoDAsync_v2(_tqMutScratch, k, (nuint)((long)tc * kvElems * sizeof(float)), streamH).ThrowOnError();
            kPreLora = _tqMutScratch;
        }
        ApplyLoraSite("k_proj", normOut, k, tc);
        ApplyLoraSite("v_proj", normOut, v, tc);
        // The indexer reads the same block input (no LoRA site: it cannot be adapted).
        bool compact = !q4.Reference;   // compact: the indexer q / k rows are F16 (the projection writes them in place)
        Q4Gemm(ix.QProj, ix.QQt, normOut, false, q4.Iq, compact, ix.QOut, ix.QIn, tc);
        Q4Gemm(ix.KProj, ix.KQt, normOut, false, q4.Ik, compact, ix.KOut, ix.KIn, tc);
        Q4FakeQ8(q4.Ik, tc, idxDim);

        _kernels.LaunchRmsNormF32(q, attn.QNormDevice, q, d, eps, tc * nH, streamH);
        _kernels.LaunchRmsNormF32(k, attn.KNormDevice, k, d, eps, tc * nKv, streamH);
        _kernels.LaunchRoPEF32(q, k, _state.PositionsDevice, tc, nH, nKv, d, _ropeDim, _ropeTheta, 1, streamH);
        if (kPreLora != 0)
        {
            _kernels.LaunchRmsNormF32(kPreLora, attn.KNormDevice, kPreLora, d, eps, tc * nKv, streamH);
            _kernels.LaunchRoPEF32(kPreLora, kPreLora, _state.PositionsDevice, tc, nKv, 0, d, _ropeDim, _ropeTheta, 1, streamH);
        }
        var tq = _q4eTq;
        if (tq is not null && Q4Mutation != Q4Mutant.TqSkipRotateQ)
            _kernels.LaunchTqRotateQF32(q, tc, nH, d, Q4Mutation == Q4Mutant.TqRotateQWithVSigns ? tq.SignsV : tq.SignsK, streamH);   // into K code space, after RoPE and the q LoRA delta
        if (compact)
        {
            _kernels.LaunchQ4eIdxQPrepF16(q4.Iq, ix.QNorm, _state.PositionsDevice, tc, idxHeads, idxDim, eps, _ropeDim, _ropeTheta, streamH);
            Q4FakeQ8(q4.Iq, tc * idxHeads, idxDim);
        }
        else
        {
            _kernels.LaunchRmsNormF32(q4.Iq, ix.QNorm, q4.Iq, idxDim, eps, tc * idxHeads, streamH);
            _kernels.LaunchRoPEF32(q4.Iq, q4.Iq, _state.PositionsDevice, tc, idxHeads, 0, idxDim, _ropeDim, _ropeTheta, 1, streamH);
        }

        // ── K/V -> F16 cache (cached) or per-call F16 scratch (uncached window) ──
        nint kc, vc, kn = 0, vn = 0;
        if (kvCache is not null)
        {
            int slot = _kvSlotForLayer[layer];
            if (kPreLora != 0) { var saved = k; k = kPreLora; WriteF16KvRows(slot, k, v, positions, nKv, d); k = saved; }   // mutant: encode the pre-LoRA K
            else WriteF16KvRows(slot, k, v, positions, nKv, d);
            kc = _f16KCache![slot]; vc = _f16VCache![slot];
            if (tq is not null) { kn = _tqKNorm![slot]; vn = _tqVNorm![slot]; }
        }
        else if (tq is not null)
        {
            // Uncached window: this layer's slab holds the codes of T positions then their F16 norms, indexed by absolute position.
            long slabBytes = _q4UncachedRows * tq.RowBytes;
            long slab = (long)_kvSlotForLayer[layer] * slabBytes;
            long normOff = (long)_q4UncachedRows * tq.CodeRowBytes;
            nint kBase = q4.UncachedK + (nint)slab, vBase = q4.UncachedV + (nint)slab;
            EncodeTqRows(tq, kPreLora != 0 ? kPreLora : k, kBase, kBase + (nint)normOff, tq.SignsK, positions, contiguous: true);
            EncodeTqRows(tq, v, vBase, vBase + (nint)normOff, tq.SignsV, positions, contiguous: true);
            kc = kBase; vc = vBase; kn = kBase + (nint)normOff; vn = vBase + (nint)normOff;
        }
        else
        {
            long rowBytes = KvRowBytes(kvElems);
            long slab = (long)_kvSlotForLayer[layer] * _q4UncachedRows * rowBytes;
            if (_q4eKvQ8)
            {
                int mut = Q4Mutation == Q4Mutant.Q8Truncate ? 2 : 0;
                long rowBlocks = kvElems / 32;
                _kernels.LaunchQ4eQuantQ8Kv(k, q4.UncachedK + (nint)(slab + (long)positions[0] * rowBytes), tc * rowBlocks, mut, streamH);
                _kernels.LaunchQ4eQuantQ8Kv(v, q4.UncachedV + (nint)(slab + (long)positions[0] * rowBytes), tc * rowBlocks, mut, streamH);
            }
            else
            {
                _kernels.LaunchConvertF32ToF16(k, q4.UncachedK + (nint)(slab + (long)positions[0] * rowBytes), tc * kvElems, streamH);
                _kernels.LaunchConvertF32ToF16(v, q4.UncachedV + (nint)(slab + (long)positions[0] * rowBytes), tc * kvElems, streamH);
            }
            kc = q4.UncachedK + (nint)slab; vc = q4.UncachedV + (nint)slab;
        }

        // ── indexer append: pool the blocks this chunk completes, then rewrite the partial tail ──
        int first = ix.TokenCount;
        int newTotal = first + tc;
        Q4EnsureIndexerCapacity(ix, newTotal / bs + 1);
        int completed = newTotal / bs - first / bs;
        _kernels.LaunchQ4eIdxPool(q4.Reference, q4.Ik, ix.Tail, ix.Pooled, ix.KNorm, first, completed, bs, idxDim, eps, _ropeDim, _ropeTheta, streamH);
        if (Q4Mutation != Q4Mutant.SkipIndexerTail) _kernels.LaunchQ4eIdxTail(q4.Reference, q4.Ik, ix.Tail, first, tc, bs, idxDim, streamH);
        ix.TokenCount = newTotal;

        // ── attention ──
        float scale = 1.0f / MathF.Sqrt(d);
        int maxVisible = (positions[tc - 1] + 1) / bs;
        if (maxVisible <= budget)
        {
            LaunchQsaAttention(q4, q, kc, vc, 0, positions, attnOut, 0, tc, nH, nKv, d, bs, budget, scale, streamH, kn, vn);
        }
        else
        {
            int esize = q4.IndexerBytesPerElement;
            long stride = maxVisible;
            int rowsPerStep = (int)Math.Clamp(Q4ScoreBudgetBytes / (stride * esize), 1, tc);
            Q4Ensure(ref q4.Scores, ref q4.ScoresBytes, (long)rowsPerStep * stride * esize, "Qwen4Exp indexer scores");
            Q4Ensure(ref q4.Sel, ref q4.SelBytes, (long)rowsPerStep * budget * sizeof(int), "Qwen4Exp selected blocks");
            for (int r0 = 0; r0 < tc; r0 += rowsPerStep)
            {
                int rows = Math.Min(rowsPerStep, tc - r0);
                _kernels.LaunchQ4eIdxScore(q4.Reference, q4.Iq, ix.Pooled, q4.Scores, _state.PositionsDevice, r0, rows, idxHeads, idxDim, bs, budget, maxVisible, stride, streamH);
                _kernels.LaunchQ4eQsaSelect(q4.Reference, q4.Scores, q4.Sel, _state.PositionsDevice, r0, rows, bs, budget, stride, streamH);
                LaunchQsaAttention(q4, q, kc, vc, q4.Sel, positions, attnOut, r0, rows, nH, nKv, d, bs, budget, scale, streamH, kn, vn);
            }
        }

        // TurboQuant: the attention output is in V code space; rotate it back BEFORE the gate (the gate is elementwise in the original space and does not commute with the rotation).
        if (tq is not null && Q4Mutation is not (Q4Mutant.TqSkipRotateO or Q4Mutant.TqRotateOAfterGate))
            _kernels.LaunchTqRotateO(attnOut, tc, nH, d, Q4Mutation == Q4Mutant.TqRotateOWithKSigns ? tq.SignsK : tq.SignsV, streamH);
        if (_kernels.HasElementwiseF32) _kernels.LaunchSigmoidMulF32(attnOut, gate, (long)tc * qElems, streamH);
        else LaunchSigmoidMulHostFallback(attnOut, gate, (long)tc * qElems);
        if (tq is not null && Q4Mutation == Q4Mutant.TqRotateOAfterGate)
            _kernels.LaunchTqRotateO(attnOut, tc, nH, d, tq.SignsV, streamH);
        Gemm(attn.ODevice, attn.OQt, attnOut, _state.NormOutput, attn.OOutputDim, attn.OInputDim, tc);
        ApplyLoraSite("o_proj", attnOut, _state.NormOutput, tc);
    }

    private static bool? s_q4QsaGqaEnv;

    /// <summary>
    /// Whether the GQA-grouped QSA gather (#2239) serves decode / verify rows (1..15) on F16 K/V. <c>DOTLLM_CUDA_QSA_GQA=0</c> keeps the per-head gather; unset or
    /// <c>1</c> uses the grouped one where its shape gate passes. <see cref="Q4QsaGqaOverride"/> wins for in-process A/B.
    /// </summary>
    internal bool Q4QsaGqa => Q4QsaGqaOverride ?? (s_q4QsaGqaEnv ??= Environment.GetEnvironmentVariable("DOTLLM_CUDA_QSA_GQA") != "0");

    /// <summary>Test / bench seam over <see cref="Q4QsaGqa"/> (null = environment).</summary>
    internal bool? Q4QsaGqaOverride { get; set; }

    /// <summary>Keys the QSA gather attends for the token at <paramref name="position"/> (<c>Qwen4ExpQsa.BuildKeyList</c>'s count).</summary>
    internal static int Q4QsaKeyCount(int position, int bs, int budget)
    {
        int nb = (position + 1) / bs;
        return nb <= budget ? position + 1 : budget * bs + (position + 1 - nb * bs);
    }

    /// <summary>
    /// Whether a QSA gather launch takes the grouped kernel. The grouped kernel reads F16 K/V only (16-byte half loads): a Q8_0 cache (#2254) always keeps the
    /// per-head Q8_0 gather, whatever the switch and shape, so Q8_0 blocks are never read as F16.
    /// </summary>
    internal static bool Q4QsaUsesGrouped(bool kvQ8, bool enabled, bool hasKernels, int rows, int nH, int nKv, int d)
        => !kvQ8 && enabled && hasKernels && CudaKernels.Qwen4ExpGqaSupports(rows, nH, nKv, d);

    /// <summary>
    /// One QSA gather launch over <paramref name="rows"/> rows from <paramref name="row0"/> on the F16 or Q8_0 K/V slot (dense and sparse rows share it): the Q8_0
    /// per-head kernel on a Q8_0 cache, else the grouped kernel when it applies (#2239), else the F16 per-head kernel.
    /// </summary>
    private void LaunchQsaAttention(Qwen4ExpDevice q4, nint q, nint kc, nint vc, nint sel, ReadOnlySpan<int> positions, nint attnOut, int row0, int rows, int nH, int nKv,
                                    int d, int bs, int budget, float scale, nint streamH, nint kn = 0, nint vn = 0)
    {
        if (_q4eTq is not null)
        {
            LaunchQsaAttentionTq(q, kc, vc, kn, vn, sel, attnOut, row0, rows, nH, nKv, d, bs, budget, scale);
            return;
        }
        if (_q4eKvQ8)
        {
            int mutant = Q4Mutation switch { Q4Mutant.Q8WrongScaleIndex => 1, Q4Mutant.Q8VReadsKScale => 3, _ => 0 };
            _kernels.LaunchQ4eQsaAttentionQ8(q, kc, vc, sel, _state.PositionsDevice, attnOut, row0, rows, nH, nKv, d, bs, budget, scale, mutant, streamH);
            return;
        }
        if (Q4QsaUsesGrouped(_q4eKvQ8, Q4QsaGqa, _kernels.HasQwen4ExpQsaGqa, rows, nH, nKv, d))
        {
            int maxKeys = 0;
            for (int r = 0; r < rows; r++) maxKeys = Math.Max(maxKeys, Q4QsaKeyCount(positions[row0 + r], bs, budget));
            Q4Ensure(ref q4.GqaPartial, ref q4.GqaPartialBytes, CudaKernels.Qwen4ExpGqaPartialBytes(rows, nH, CudaKernels.Qwen4ExpGqaSplits(rows, nKv, maxKeys)), "Qwen4Exp grouped QSA gather partials");
            _kernels.LaunchQ4eQsaAttentionGqa(q, kc, vc, sel, _state.PositionsDevice, attnOut, q4.GqaPartial, row0, rows, nH, nKv, d, bs, budget, scale, maxKeys, streamH);
            return;
        }
        _kernels.LaunchQ4eQsaAttention(q, kc, vc, sel, _state.PositionsDevice, attnOut, row0, rows, nH, nKv, d, bs, budget, scale, streamH);
    }

    // ───────────────────────────────── checkpoint ─────────────────────────────────

    /// <summary>Recurrent checkpoint of a Qwen4-Exp trunk: the GDN state plus each indexer's partial-block tail and count and each n-gram state.</summary>
    private sealed class Q4Checkpoint(object? gdn, nint[] tails, int[] counts, Qwen4ExpPleState?[] ple, nint[] pleHist) : IDisposable
    {
        /// <summary>#2239: saved device conv history of each layer whose n-gram branch runs on the device (0 elsewhere).</summary>
        public nint[] PleHist { get; } = pleHist;
        public object? Gdn { get; } = gdn;
        public nint[] Tails { get; } = tails;
        public int[] Counts { get; } = counts;
        public Qwen4ExpPleState?[] Ple { get; } = ple;

        public void Dispose()
        {
            (Gdn as IDisposable)?.Dispose();
            foreach (nint t in Tails) if (t != 0) CudaDriverApi.cuMemFree_v2(t);
            foreach (var p in Ple) p?.Dispose();
            foreach (nint h in PleHist) if (h != 0) CudaDriverApi.cuMemFree_v2(h);
        }
    }

    private object? CheckpointQwen4Exp(object? gdn)
    {
        var q4 = _q4!;
        long tailBytes = (long)q4.IndexerBlockSize * q4.Q4.IndexerKeyLength * q4.IndexerBytesPerElement;
        var tails = new nint[q4.Indexers.Length];
        var counts = new int[q4.Indexers.Length];
        var ple = new Qwen4ExpPleState?[q4.Indexers.Length];
        var pleHist = new nint[q4.Indexers.Length];
        try
        {
            for (int i = 0; i < tails.Length; i++)
            {
                if (q4.Indexers[i] is { } ix)
                {
                    AdmitDeviceGrowth(tailBytes, "Qwen4Exp indexer tail checkpoint");
                    tails[i] = AllocDevice(tailBytes);
                    CudaDriverApi.cuMemcpyDtoDAsync_v2(tails[i], ix.Tail, (nuint)tailBytes, _stream.Handle).ThrowOnError();
                    counts[i] = ix.TokenCount;
                }
                if (q4.PleState[i] is { } ps)
                {
                    ple[i] = q4.Ple[i]!.CreateState();
                    ple[i]!.CopyFrom(ps);
                    if (q4.PleDev?[i] is { HistA: not 0 } pd)
                    {
                        long hb = (long)pd.HistRows * pd.Row * sizeof(float);
                        AdmitDeviceGrowth(hb, "Qwen4Exp n-gram conv history checkpoint");
                        pleHist[i] = AllocDevice(hb);
                        CudaDriverApi.cuMemcpyDtoDAsync_v2(pleHist[i], pd.Live, (nuint)hb, _stream.Handle).ThrowOnError();
                    }
                }
            }
            _stream.Synchronize();
        }
        catch
        {
            foreach (nint t in tails) if (t != 0) CudaDriverApi.cuMemFree_v2(t);
            foreach (var p in ple) p?.Dispose();
            foreach (nint h in pleHist) if (h != 0) CudaDriverApi.cuMemFree_v2(h);
            (gdn as IDisposable)?.Dispose();
            throw;
        }
        return new Q4Checkpoint(gdn, tails, counts, ple, pleHist);
    }

    private void RestoreQwen4Exp(Q4Checkpoint cp)
    {
        var q4 = _q4!;
        long tailBytes = (long)q4.IndexerBlockSize * q4.Q4.IndexerKeyLength * q4.IndexerBytesPerElement;
        for (int i = 0; i < q4.Indexers.Length; i++)
        {
            if (q4.Indexers[i] is { } ix)
            {
                if (CheckpointMutation != CheckpointMutant.SkipIndexerTail) CudaDriverApi.cuMemcpyDtoDAsync_v2(ix.Tail, cp.Tails[i], (nuint)tailBytes, _stream.Handle).ThrowOnError();
                if (CheckpointMutation != CheckpointMutant.SkipIndexerCount) ix.TokenCount = cp.Counts[i];
            }
            if (q4.PleState[i] is { } ps && cp.Ple[i] is { } saved && CheckpointMutation != CheckpointMutant.SkipPle) ps.CopyFrom(saved);
            if (PleDeviceMutant != 5 && q4.PleDev?[i] is { HistA: not 0 } pd && cp.PleHist[i] != 0)   // mutant 5: the device conv history is not restored
                CudaDriverApi.cuMemcpyDtoDAsync_v2(pd.Live, cp.PleHist[i], (nuint)((long)pd.HistRows * pd.Row * sizeof(float)), _stream.Handle).ThrowOnError();
        }
        _stream.Synchronize();
    }

    /// <summary>Bytes a Qwen4-Exp checkpoint adds to the GDN snapshot (indexer tails + n-gram state).</summary>
    private long Q4CheckpointExtraBytes()
    {
        var q4 = _q4!;
        long bytes = 0;
        foreach (var ix in q4.Indexers) if (ix is not null) bytes += (long)q4.IndexerBlockSize * q4.Q4.IndexerKeyLength * q4.IndexerBytesPerElement;
        foreach (var s in q4.PleState) if (s is not null) bytes += s.StateBytes;
        if (q4.PleDev is { } pds) foreach (var pd in pds) if (pd is { HistA: not 0 }) bytes += (long)pd.HistRows * pd.Row * sizeof(float);
        return bytes;
    }
}
