using DotLLM.Core.Lora;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// Runtime LoRA for the CUDA MLA attention path (#2143): the CUDA mirror of the CPU <c>MlaAttention.ApplyLoraDelta</c> sites. After each base projection of
/// <see cref="CudaMlaAttention.ForwardF16"/> the delta <c>y += scale * A (B x)</c> (scale <c>alpha / rank</c>) is added to that projection's output:
/// <c>q_a_proj</c> (input: the normed hidden), <c>q_b_proj</c> (input: the normed Q latent), <c>q_proj</c> (monolithic Q, input: the normed hidden),
/// <c>kv_a_proj_with_mqa</c> (input: the normed hidden, before the latent / K_pe split and the latent RMSNorm), <c>kv_b_proj</c> (input: the normed KV latent, before the per-head
/// K_nope / V split, so the delta reaches the cache) and <c>o_proj</c> (input: the attention output).
/// The CUDA path always expands <c>kv_b</c> per forward (expanded cache), so the absorbed-path delta expansion of the CPU (<c>ApplyKvBProjLoraDeltaExpanded</c>) is not needed:
/// adding the delta to the expanded rows is the same maths.
/// Activations on this path are F16 and stay F16: the delta runs through the F16-activation kernels (<see cref="CudaKernels.LaunchLoraDeltaF16Act"/>, lora_delta_f16act.cu), which
/// read the F16 input rows and the F16 factors in registers, accumulate in F32 and add into the F16 output rows in place (round to nearest even). There is no F32 copy of x or y
/// (precision rule 1). The only scratch is the stage-1 partial <c>tmp[rows, rank]</c>: <c>rows * rank * 2</c> bytes as BF16 (the default, owner decision 2026-12-03) or <c>* 4</c> as F32
/// (<c>DOTLLM_LORA_TMP=f32</c>), e.g. 128 KiB for a 4096-row prefill at rank 16 and 32 B for a decode step. It is shared by all sites, grown by powers of two and admitted against
/// free VRAM; a grown-out buffer is retired (freed with the hook) rather than freed mid-stream, so an adapter forward adds no host sync and the hook holds at most twice its
/// largest tmp. Only the MLA attention sites of the adapter are staged here (the dense FFN sites of the same model are staged by <see cref="CudaLoraWeights"/>).
/// This path is eager (MLA models never use a decode graph).
/// <b>Build-verified only on the dev host (no NVIDIA GPU); the CUDA tests listed in the PR must run on the RTX 3060.</b>
/// </summary>
public sealed unsafe class CudaMlaLoraHook : IDisposable
{
    /// <summary>The MLA site names this hook applies (the CPU's names).</summary>
    public static readonly string[] SiteNames = ["q_a_proj", "q_b_proj", "q_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"];

    /// <summary>True for a projection name that is a CUDA MLA LoRA site (<see cref="SiteNames"/>).</summary>
    public static bool IsSite(string proj) => Array.IndexOf(SiteNames, proj) >= 0;

    /// <summary>
    /// Why an adapter entry <paramref name="proj"/> has no apply site on an MLA layer of the given shape (or null when it has one): the entry's shape must match the projection
    /// it adapts, and a projection the layer does not have (a Q factorisation the layer lacks, a separate k / v projection MLA does not have) is refused by name.
    /// </summary>
    public static string? SiteRefusal(string proj, int inputDim, int outputDim, int hidden, int qLoraRank, int qTotal, int kvLoraRank, int kvAOut, int kvBOut, int oInput)
    {
        int inExp, outExp;
        switch (proj)
        {
            case "q_a_proj":
                if (qLoraRank <= 0) return "this layer has a monolithic Q (q_proj), not a factorised one";
                (inExp, outExp) = (hidden, qLoraRank); break;
            case "q_b_proj":
                if (qLoraRank <= 0) return "this layer has a monolithic Q (q_proj), not a factorised one";
                (inExp, outExp) = (qLoraRank, qTotal); break;
            case "q_proj":
                if (qLoraRank > 0) return "this layer has a factorised Q (q_a_proj / q_b_proj), not a monolithic one";
                (inExp, outExp) = (hidden, qTotal); break;
            case "kv_a_proj_with_mqa": (inExp, outExp) = (hidden, kvAOut); break;
            case "kv_b_proj": (inExp, outExp) = (kvLoraRank, kvBOut); break;
            case "o_proj": (inExp, outExp) = (oInput, hidden); break;
            default: return "MLA attention has no separate k / v projection: adapt kv_a_proj_with_mqa / kv_b_proj";
        }
        return inputDim == inExp && outputDim == outExp ? null : $"shape {inputDim}x{outputDim} does not match the MLA projection {inExp}x{outExp}";
    }

    /// <summary>Test seam (mutants), default none.</summary>
    public enum Mutant
    {
        /// <summary>The real behaviour.</summary>
        None,
        /// <summary>Applies nothing.</summary>
        SkipAll,
        /// <summary>Skips <c>kv_b_proj</c> only.</summary>
        SkipKvB,
        /// <summary>Applies the delta of the OTHER layer of the pair (<c>layer ^ 1</c>; the test fixtures pair 0/1 and 2/3).</summary>
        WrongLayer,
        /// <summary>Drops the <c>alpha / rank</c> scale (applies it as 1).</summary>
        DropScale,
        /// <summary>Skips both factorised-Q sites (<c>q_a_proj</c>, <c>q_b_proj</c>).</summary>
        DropQaQb,
        /// <summary>Wrong input: the <c>q_b_proj</c> delta reads the Q latent BEFORE its RMSNorm (same shape as the right input).</summary>
        QbUnnormedInput,
        /// <summary>The <c>kv_a_proj_with_mqa</c> delta reaches the latent columns only: the shared K_pe columns lose it.</summary>
        KpeDropped,
        /// <summary>Wrong place: the latent part of the <c>kv_a_proj_with_mqa</c> delta is added AFTER the latent RMSNorm instead of before it (the K_pe part is right).</summary>
        KvAAfterNorm,
    }

    private static bool? s_tmpBf16Env;

    private readonly CudaLoraWeightsF16 _weights;
    private nint _tmp;                             // [rows, rank], BF16 (default) or F32
    private long _tmpBytes;
    private readonly List<nint> _retired = [];     // grown-out buffers (queued kernels may still read them), freed with the hook
    private nint _mutantA;                         // mutants only: a copy of one site's A with some output rows zeroed
    private bool _disposed;

    /// <summary>The adapter this hook was staged from.</summary>
    public ILoraAdapter Source => _weights.Source;

    /// <summary>Layer the next <see cref="Apply"/> calls address (set by the model before each MLA layer).</summary>
    public int Layer { get; set; }

    /// <summary>Mutation for the test suite; <see cref="Mutant.None"/> in production.</summary>
    public Mutant Mutation { get; set; }

    /// <summary>Overrides the stage-1 tmp storage (true = BF16, false = F32); null follows <c>DOTLLM_LORA_TMP</c> (BF16 unless it is <c>f32</c>).</summary>
    public bool? TmpBf16Override { get; set; }

    private bool TmpBf16 => TmpBf16Override ?? (s_tmpBf16Env ??= TmpBf16FromEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));

    /// <summary>
    /// BF16 by default (owner decision 2026-12-03: BF16 stage-1 tmp everywhere), <c>f32</c> opts out. A set value goes through the shared strict parser of the other CUDA LoRA hooks
    /// (an unknown value throws), so this hook accepts exactly what they accept. Until #2142 flips that parser's own default the unset case is decided here; afterwards the two agree.
    /// </summary>
    internal static bool TmpBf16FromEnv(string? value)
        => string.IsNullOrWhiteSpace(value) || Architectures.CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(value);

    /// <summary>Number of <see cref="Apply"/> calls that found a site and ran the delta (lets a test prove the hook was reached).</summary>
    public long AppliedSites { get; private set; }

    /// <summary>Resident device bytes of the staged F16 factors (MLA attention sites only).</summary>
    public long DeviceBytes => _weights.DeviceBytes;

    /// <summary>Device bytes of the stage-1 tmp scratch this hook holds (the live buffer plus retired ones): the whole scratch of the MLA LoRA path.</summary>
    public long ScratchBytes { get; private set; }

    /// <summary>Stages the MLA attention sites of <paramref name="adapter"/> on the device as F16 factors.</summary>
    public CudaMlaLoraHook(ILoraAdapter adapter) => _weights = CudaLoraWeightsF16.Stage(adapter, IsSite);

    /// <summary>Bytes of the stage-1 tmp allocated for <paramref name="rows"/> token rows at <paramref name="rank"/> (rows rounded up to a power of two).</summary>
    public static long TmpBytesFor(int rows, int rank, bool bf16)
        => (long)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(rows, 1)) * rank * (bf16 ? sizeof(ushort) : sizeof(float));

    private bool Skips(string proj) => Mutation switch
    {
        Mutant.SkipAll => true,
        Mutant.SkipKvB => proj == "kv_b_proj",
        Mutant.DropQaQb => proj is "q_a_proj" or "q_b_proj",
        _ => false,
    };

    /// <summary>True when the adapter targets <paramref name="proj"/> of <see cref="Layer"/> with a non-zero scale (so <see cref="Apply"/> would run the delta).</summary>
    public bool Targets(string proj)
        => !Skips(proj) && _weights.Scale != 0f && _weights.TryGet(ResolveLayer(), proj, out _, out _, out _, out _);

    private int ResolveLayer() => Mutation == Mutant.WrongLayer ? Layer ^ 1 : Layer;

    /// <summary>Test seam: the input rows of the <c>q_b_proj</c> delta, the normed Q latent unless <see cref="Mutant.QbUnnormedInput"/> is set.</summary>
    internal nint QbInput(nint normedLatent, nint unnormedLatent) => Mutation == Mutant.QbUnnormedInput ? unnormedLatent : normedLatent;

    /// <summary>
    /// Adds the adapter's delta for <paramref name="proj"/> of <see cref="Layer"/> to the F16 output rows <paramref name="yF16"/> from the F16 input rows
    /// <paramref name="xF16"/> (the projection's own input), after the base projection, in place. No-op when the adapter does not target the site and when the scale is 0
    /// (so <paramref name="yF16"/> stays bit-identical).
    /// </summary>
    /// <param name="kernels">Kernel launcher.</param>
    /// <param name="stream">Stream the base projection ran on; the delta is stream-ordered after it.</param>
    /// <param name="proj">Site name (<see cref="SiteNames"/>).</param>
    /// <param name="xF16">Device F16 input rows <c>[rows, inDim]</c>.</param>
    /// <param name="yF16">Device F16 output rows <c>[rows, outDim]</c>, updated in place.</param>
    /// <param name="rows">Row count.</param>
    /// <param name="inDim">The projection's input width.</param>
    /// <param name="outDim">The projection's output width.</param>
    /// <param name="latentWidth">For <c>kv_a_proj_with_mqa</c>: the latent width (kv_lora_rank), the columns before the K_pe ones. Only the test mutants read it.</param>
    public void Apply(CudaKernels kernels, nint stream, string proj, nint xF16, nint yF16, int rows, int inDim, int outDim, int latentWidth = 0)
    {
        if (rows <= 0 || Skips(proj)) return;
        if (!_weights.TryGet(ResolveLayer(), proj, out nint a, out nint b, out int wIn, out int wOut)) return;
        if (wIn != inDim || wOut != outDim)
            throw new InvalidOperationException(
                $"LoRA adapter '{Source.Name}' layer={Layer} proj='{proj}' shape ({wIn}x{wOut}) does not match the MLA projection ({inDim}x{outDim}).");
        float scale = _weights.Scale;
        if (scale == 0f) return;   // y + 0 would turn -0 into +0: leave y untouched
        if (!kernels.HasLoraDeltaF16Act)
            throw new NotSupportedException("CUDA MLA LoRA: lora_delta_f16act.ptx is missing from the PTX directory (stale build); rebuild native/ptx.");
        if (Mutation == Mutant.DropScale) scale = 1f;
        int rank = _weights.Rank;
        var mode = TmpBf16 ? CudaKernels.LoraTmpMode.Bf16 : CudaKernels.LoraTmpMode.F32;
        nint tmp = EnsureTmp(rows, rank, mode != CudaKernels.LoraTmpMode.F32);
        if (proj == "kv_a_proj_with_mqa" && Mutation is Mutant.KpeDropped or Mutant.KvAAfterNorm)
            a = Mutation == Mutant.KpeDropped ? MaskedA(a, outDim, rank, latentWidth, outDim) : MaskedA(a, outDim, rank, 0, latentWidth);
        kernels.LaunchLoraDeltaF16ActReduce(xF16, b, tmp, rows, inDim, rank, stream, mode);          // tmp = B x, F32 accumulate
        kernels.LaunchLoraDeltaF16ActApply(tmp, a, yF16, rows, outDim, rank, scale, stream, mode);   // y = rn_f16(y + scale * A tmp), in place
        AppliedSites++;
    }

    /// <summary>
    /// Test seam, a no-op unless <see cref="Mutant.KvAAfterNorm"/> is set: adds the latent part of the <c>kv_a_proj_with_mqa</c> delta to the latent rows AFTER their RMSNorm
    /// (<paramref name="yLatentNormF16"/> <c>[rows, latentWidth]</c>), which is the wrong place; <see cref="Apply"/> then leaves the latent columns of the projection output alone.
    /// </summary>
    internal void ApplyKvAAfterNormMutant(CudaKernels kernels, nint stream, nint xF16, nint yLatentNormF16, int rows, int inDim, int latentWidth)
    {
        if (Mutation != Mutant.KvAAfterNorm || rows <= 0 || _weights.Scale == 0f) return;
        if (!_weights.TryGet(ResolveLayer(), "kv_a_proj_with_mqa", out nint a, out nint b, out _, out _)) return;
        int rank = _weights.Rank;
        var mode = TmpBf16 ? CudaKernels.LoraTmpMode.Bf16 : CudaKernels.LoraTmpMode.F32;
        nint tmp = EnsureTmp(rows, rank, mode != CudaKernels.LoraTmpMode.F32);
        kernels.LaunchLoraDeltaF16ActReduce(xF16, b, tmp, rows, inDim, rank, stream, mode);
        kernels.LaunchLoraDeltaF16ActApply(tmp, a, yLatentNormF16, rows, latentWidth, rank, _weights.Scale, stream, mode);   // A's first latentWidth rows are its latent rows
    }

    /// <summary>True when the adapter has at least one MLA attention site staged here.</summary>
    public bool HasSites => _weights.DeviceBytes > 0;

    /// <summary>Capacity in bytes of the live stage-1 tmp (0 before the first use).</summary>
    internal long TmpCapacityBytes => _tmpBytes;

    /// <summary>
    /// Sizes the stage-1 tmp for a forward of <paramref name="rows"/> rows BEFORE that forward runs (#2131 review): the growth is admitted here, so a refusal is raised at the
    /// forward's entry and never from <see cref="Apply"/> between two MLA layers, where earlier layers' KV rows are already written. A no-op without sites or at scale 0.
    /// </summary>
    /// <param name="rows">Rows of the forward about to run.</param>
    /// <exception cref="DotLLM.Core.Configuration.DeviceMemoryAdmissionException">The tmp does not fit in free VRAM.</exception>
    public void ReserveTmp(int rows)
    {
        if (rows <= 0 || !HasSites || _weights.Scale == 0f) return;
        EnsureTmp(rows, _weights.Rank, TmpBf16);
    }

    /// <summary>The stage-1 tmp for <paramref name="rows"/> x <paramref name="rank"/>. Growth is by powers of two and admitted against free VRAM; the old buffer is retired, not freed (queued kernels may still read it).</summary>
    private nint EnsureTmp(int rows, int rank, bool bf16)
    {
        long need = (long)rows * rank * (bf16 ? sizeof(ushort) : sizeof(float));
        if (_tmp != 0 && _tmpBytes >= need) return _tmp;
        long bytes = TmpBytesFor(rows, rank, bf16);
        CudaAdmission.EnsureFits($"MLA LoRA stage-1 tmp ({rows} rows, rank {rank})", bytes, remedies: "Lower the prefill chunk or the adapter rank, or free VRAM.");
        CudaDriverApi.cuMemAlloc_v2(out nint fresh, (nuint)bytes).ThrowOnError();
        if (_tmp != 0) _retired.Add(_tmp);
        _tmp = fresh; _tmpBytes = bytes; ScratchBytes += bytes;
        return _tmp;
    }

    /// <summary>Mutants only: a device copy of <paramref name="a"/> <c>[outDim, rank]</c> with the output rows <c>[zeroFrom, zeroTo)</c> zeroed.</summary>
    private nint MaskedA(nint a, int outDim, int rank, int zeroFrom, int zeroTo)
    {
        long bytes = (long)outDim * rank * sizeof(ushort);
        if (_mutantA != 0) _retired.Add(_mutantA);   // a queued launch of an earlier site may still read the previous copy
        CudaDriverApi.cuMemAlloc_v2(out _mutantA, (nuint)bytes).ThrowOnError();
        CudaDriverApi.cuMemcpyDtoD_v2(_mutantA, a, (nuint)bytes).ThrowOnError();
        if (zeroTo > zeroFrom)
            CudaDriverApi.cuMemsetD8_v2(_mutantA + (nint)((long)zeroFrom * rank * sizeof(ushort)), 0, (nuint)((long)(zeroTo - zeroFrom) * rank * sizeof(ushort))).ThrowOnError();
        return _mutantA;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _weights.Dispose();
        if (_tmp != 0) { CudaDriverApi.cuMemFree_v2(_tmp); _tmp = 0; }
        if (_mutantA != 0) { CudaDriverApi.cuMemFree_v2(_mutantA); _mutantA = 0; }
        foreach (nint p in _retired) CudaDriverApi.cuMemFree_v2(p);
        _retired.Clear();
        ScratchBytes = 0;
    }
}
