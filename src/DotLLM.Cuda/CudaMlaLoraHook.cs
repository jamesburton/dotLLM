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
/// Activations on this path are F16 and the fused kernel (<see cref="CudaKernels.LaunchLoraDeltaF16"/>, #2110) takes F32 x / y, so each site stages x and y to F32 scratch with the
/// existing convert kernels, applies the fused delta (F16 factors widened in registers, F32 accumulate, F32 stage-1 tmp by default, any rank) and folds y back to F16.
/// Scratch is allocated lazily, only on a forward with an adapter, and grown on demand; there is no host sync. This path is eager (MLA models never use a decode graph).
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
        /// <summary>Applies the <c>q_a_proj</c> delta as <c>q_b_proj</c> and vice versa (when the dims differ the site is dropped, which the test also sees).</summary>
        SwapQaQb,
    }

    private static bool? s_tmpBf16Env;

    private readonly CudaLoraWeightsF16 _weights;
    private nint _tmp;      // [rows, rank], F32 (default) or BF16
    private long _tmpBytes;
    private nint _xF32;     // [rows, inDim]
    private long _xBytes;
    private nint _yF32;     // [rows, outDim]
    private long _yBytes;
    private bool _disposed;

    /// <summary>The adapter this hook was staged from.</summary>
    public ILoraAdapter Source => _weights.Source;

    /// <summary>Layer the next <see cref="Apply"/> calls address (set by the model before each MLA layer).</summary>
    public int Layer { get; set; }

    /// <summary>Mutation for the test suite; <see cref="Mutant.None"/> in production.</summary>
    public Mutant Mutation { get; set; }

    /// <summary>Overrides the stage-1 tmp storage (true = BF16, false = F32); null follows <c>DOTLLM_LORA_TMP</c> (F32 unless it is <c>bf16</c>).</summary>
    public bool? TmpBf16Override { get; set; }

    private bool TmpBf16 => TmpBf16Override ?? (s_tmpBf16Env ??= Architectures.CudaQwen3HybridDenseTransformerModel.ParseLoraTmpEnv(Environment.GetEnvironmentVariable("DOTLLM_LORA_TMP")));

    /// <summary>Number of <see cref="Apply"/> calls that found a site and ran the delta (lets a test prove the hook was reached).</summary>
    public long AppliedSites { get; private set; }

    /// <summary>Resident device bytes of the staged F16 factors.</summary>
    public long DeviceBytes => _weights.DeviceBytes;

    /// <summary>Stages <paramref name="adapter"/> on the device as F16 factors.</summary>
    public CudaMlaLoraHook(ILoraAdapter adapter) => _weights = CudaLoraWeightsF16.Stage(adapter);

    /// <summary>True when the adapter targets <paramref name="proj"/> of <see cref="Layer"/> with a non-zero scale (so <see cref="Apply"/> would run the delta).</summary>
    public bool Targets(string proj)
    {
        if (Mutation == Mutant.SkipAll || (Mutation == Mutant.SkipKvB && proj == "kv_b_proj")) return false;
        return _weights.Scale != 0f && _weights.TryGet(ResolveLayer(), ResolveSite(proj), out _, out _, out _, out _);
    }

    private int ResolveLayer() => Mutation == Mutant.WrongLayer ? Layer ^ 1 : Layer;

    private string ResolveSite(string proj) => Mutation == Mutant.SwapQaQb ? proj switch { "q_a_proj" => "q_b_proj", "q_b_proj" => "q_a_proj", _ => proj } : proj;

    /// <summary>
    /// Adds the adapter's delta for <paramref name="proj"/> of <see cref="Layer"/> to the F16 output rows <paramref name="yF16"/> from the F16 input rows
    /// <paramref name="xF16"/> (the projection's own input), after the base projection. No-op when the adapter does not target the site and when the scale is 0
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
    public void Apply(CudaKernels kernels, nint stream, string proj, nint xF16, nint yF16, int rows, int inDim, int outDim)
    {
        if (rows <= 0 || Mutation == Mutant.SkipAll || (Mutation == Mutant.SkipKvB && proj == "kv_b_proj")) return;
        if (!_weights.TryGet(ResolveLayer(), ResolveSite(proj), out nint a, out nint b, out int wIn, out int wOut)) return;
        if (Mutation == Mutant.SwapQaQb && (wIn != inDim || wOut != outDim)) return;   // the swapped site has other dims: the mutant drops it
        if (wIn != inDim || wOut != outDim)
            throw new InvalidOperationException(
                $"LoRA adapter '{Source.Name}' layer={Layer} proj='{proj}' shape ({wIn}x{wOut}) does not match the MLA projection ({inDim}x{outDim}).");
        float scale = _weights.Scale;
        if (scale == 0f) return;   // y + 0 would turn -0 into +0: leave y untouched
        if (Mutation == Mutant.DropScale) scale = 1f;
        int rank = _weights.Rank;
        bool bf16 = TmpBf16;
        Ensure(ref _tmp, ref _tmpBytes, (long)rows * rank * (bf16 ? sizeof(ushort) : sizeof(float)));
        Ensure(ref _xF32, ref _xBytes, (long)rows * inDim * sizeof(float));
        Ensure(ref _yF32, ref _yBytes, (long)rows * outDim * sizeof(float));
        kernels.LaunchConvertF16ToF32(xF16, _xF32, rows * inDim, stream);
        kernels.LaunchConvertF16ToF32(yF16, _yF32, rows * outDim, stream);
        kernels.LaunchLoraDeltaF16(_xF32, b, a, _tmp, _yF32, rows, inDim, outDim, rank, scale, stream, rank, bf16);   // y += scale * A (B x), F32 accumulate
        kernels.LaunchConvertF32ToF16(_yF32, yF16, rows * outDim, stream);
        AppliedSites++;
    }

    private static void Ensure(ref nint ptr, ref long have, long bytes)
    {
        if (ptr != 0 && have >= bytes) return;
        if (ptr != 0) { CudaDriverApi.cuMemFree_v2(ptr); ptr = 0; have = 0; }
        CudaDriverApi.cuMemAlloc_v2(out ptr, (nuint)bytes).ThrowOnError();
        have = bytes;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _weights.Dispose();
        if (_tmp != 0) { CudaDriverApi.cuMemFree_v2(_tmp); _tmp = 0; }
        if (_xF32 != 0) { CudaDriverApi.cuMemFree_v2(_xF32); _xF32 = 0; }
        if (_yF32 != 0) { CudaDriverApi.cuMemFree_v2(_yF32); _yF32 = 0; }
    }
}
