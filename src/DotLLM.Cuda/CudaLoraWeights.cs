using DotLLM.Core.Lora;
using DotLLM.Core.Models;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// Stages a CPU-side <see cref="ILoraAdapter"/>'s A/B factor pairs onto the
/// CUDA device as FP16 buffers, ready for inference-time delta application.
/// </summary>
/// <remarks>
/// <para>
/// Call <see cref="Stage"/> once per adapter; it iterates all
/// <c>(layer, proj)</c> sites, uploads the host F32 buffers to temporary
/// device scratch, converts them to FP16 via the dedicated PTX kernel, then
/// releases the F32 scratch.  The resulting FP16 device pointers are keyed in
/// a dictionary and retrieved via <see cref="TryGet"/>.
/// </para>
/// <para>
/// Only one synchronization point occurs — after all F32→F16 conversions are
/// queued — so staging is a single stream-ordered GPU burst followed by one
/// host wait.
/// </para>
/// </remarks>
public sealed unsafe class CudaLoraWeights : IDisposable
{
    private static readonly string[] ProjNames =
    [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "attn_gate"   // muse-glimmer gated attention (#2418); staged only when the adapter carries it
    ];

    private readonly Dictionary<(int Layer, string Proj), (nint AF16, nint BF16, int InputDim, int OutputDim, int Rank, float Scale)> _buffers;
    private bool _disposed;

    /// <summary>The adapter whose weights were staged onto the device.</summary>
    public ILoraAdapter Source { get; }

    /// <summary>LoRA rank — inner dimension of the A/B factorisation.</summary>
    public int Rank { get; }

    /// <summary>
    /// Pre-computed LoRA scaling factor: <c>Alpha / Rank</c>.
    /// Applied when accumulating the delta during the forward pass.
    /// </summary>
    public float Scale { get; }

    /// <summary>Number of (layer, projection) sites staged on the device.</summary>
    public int SiteCount => _buffers.Count;

    private CudaLoraWeights(
        ILoraAdapter source,
        int rank,
        float scale,
        Dictionary<(int, string), (nint, nint, int, int, int, float)> buffers)
    {
        Source = source;
        Rank = rank;
        Scale = scale;
        _buffers = buffers;
    }

    /// <summary>
    /// Retrieves the device-side FP16 A/B buffers for the given layer and projection.
    /// </summary>
    /// <param name="layer">Zero-based transformer layer index.</param>
    /// <param name="proj">
    /// Canonical projection name (e.g. <c>q_proj</c>, <c>gate_proj</c>).
    /// </param>
    /// <param name="aF16">
    /// Device pointer to the A matrix (FP16, shape <c>[OutputDim, Rank]</c>).
    /// </param>
    /// <param name="bF16">
    /// Device pointer to the B matrix (FP16, shape <c>[Rank, InputDim]</c>).
    /// </param>
    /// <param name="inputDim">Input dimension of the adapted projection.</param>
    /// <param name="outputDim">Output dimension of the adapted projection.</param>
    /// <param name="rank">This site's own rank (#2172): the A / B buffers are exactly <c>[outputDim, rank]</c> / <c>[rank, inputDim]</c>.</param>
    /// <param name="scale">This site's delta scale (<see cref="ILoraAdapter.ScaleFor"/>: per-site scale, blend weight included).</param>
    /// <returns>
    /// <c>true</c> when this adapter targets the specified site; <c>false</c> otherwise.
    /// </returns>
    public bool TryGet(int layer, string proj,
                       out nint aF16, out nint bF16,
                       out int inputDim, out int outputDim,
                       out int rank, out float scale)
    {
        if (_buffers.TryGetValue((layer, proj), out var entry))
        {
            (aF16, bF16, inputDim, outputDim, rank, scale) = entry;
            return true;
        }

        aF16 = bF16 = 0;
        inputDim = outputDim = rank = 0;
        scale = 0f;
        return false;
    }

    /// <summary>
    /// Stages all adapter weights from <paramref name="adapter"/> onto the CUDA
    /// device as FP16 buffers. Safe to call from a host thread that owns
    /// <paramref name="stream"/>.
    /// </summary>
    /// <param name="adapter">Source adapter whose host F32 buffers to upload.</param>
    /// <param name="cfg">Model configuration; used to iterate layer indices.</param>
    /// <param name="kernels">CUDA kernel launcher (provides F32→F16 conversion).</param>
    /// <param name="stream">CUDA stream on which all uploads and conversions are queued.</param>
    /// <param name="include">Optional site filter: a projection name it rejects is not staged (an MLA model stages its attention sites once, in <see cref="CudaMlaLoraHook"/>).</param>
    /// <returns>A new <see cref="CudaLoraWeights"/> owning all device allocations.</returns>
    public static CudaLoraWeights Stage(
        ILoraAdapter adapter,
        ModelConfig cfg,
        CudaKernels kernels,
        nint stream,
        Func<string, bool>? include = null)
    {
        DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, nameof(CudaLoraWeights), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // #2171
        int rank = adapter.Rank;
        float scale = adapter.Alpha / rank;

        // #2143: no rank cap, so the whole staging is admitted against free VRAM before anything is allocated (PlannedBytes: the F16 factors plus the peak F32 upload scratch).
        long planned = PlannedBytes(adapter, cfg, include);   // only the sites this call stages: an over-count would refuse an adapter that fits
        CudaAdmission.EnsureFits($"LoRA adapter '{adapter.Name}' (rank {rank}) factors", planned,
            remedies: "Use a lower-rank adapter, fewer stacked adapters, F16 adapter factors, or free GPU memory");

        var buffers = new Dictionary<(int, string), (nint, nint, int, int, int, float)>();
        // Temporary F32 device scratch pointers; freed after synchronization.
        var f32Scratch = new List<nint>();
        // Tracks every successfully-allocated persistent F16 pointer for error-path cleanup.
        var f16Allocs = new List<nint>();

        try
        {
            for (int layer = 0; layer < cfg.NumLayers; layer++)
            {
                foreach (string proj in ProjNames)
                {
                    if (include is not null && !include(proj)) continue;
                    LoraLayerWeights? maybeW = adapter.GetLayerWeights(layer, proj);
                    if (maybeW is not { } w)
                        continue;

                    int siteRank = adapter.RankFor(in w);   // this site's own rank (#2172)
                    long aElems = (long)w.OutputDim * siteRank;
                    long bElems = (long)siteRank * w.InputDim;
                    long aF16Bytes = (long)aElems * sizeof(ushort);
                    long bF16Bytes = (long)bElems * sizeof(ushort);

                    // Alloc persistent F16 device buffers (the inference target dtype).
                    // Track in f16Allocs BEFORE any subsequent throw so error cleanup frees them.
                    CudaDriverApi.cuMemAlloc_v2(out nint aF16Dev, (nuint)aF16Bytes).ThrowOnError();
                    f16Allocs.Add(aF16Dev);
                    CudaDriverApi.cuMemAlloc_v2(out nint bF16Dev, (nuint)bF16Bytes).ThrowOnError();
                    f16Allocs.Add(bF16Dev);

                    // Stage A (up-projection) per its resolved dtype.
                    StageFactor(w.ResolvedAWeightDType, w.AHandle, aF16Dev, aElems,
                                kernels, stream, f32Scratch, layer, proj);
                    // Stage B (down-projection) per its dtype.
                    StageFactor(w.WeightDType, w.BHandle, bF16Dev, bElems,
                                kernels, stream, f32Scratch, layer, proj);

                    buffers[(layer, proj)] = (aF16Dev, bF16Dev, w.InputDim, w.OutputDim, siteRank, adapter.ScaleFor(in w));
                }
            }

            // Single synchronization point: wait for all conversions before freeing F32 scratch.
            CudaDriverApi.cuStreamSynchronize(stream);

            // Free F32 scratch
            foreach (nint ptr in f32Scratch)
                CudaDriverApi.cuMemFree_v2(ptr);
            f32Scratch.Clear();
        }
        catch
        {
            // Free F32 scratch on error
            foreach (nint ptr in f32Scratch)
                CudaDriverApi.cuMemFree_v2(ptr);

            // Free any F16 buffers successfully allocated (via f16Allocs, not buffers.Values,
            // to avoid a double-free when the second cuMemAlloc throws before buffers[...] is set).
            foreach (nint ptr in f16Allocs)
                if (ptr != 0) CudaDriverApi.cuMemFree_v2(ptr);

            throw;
        }

        return new CudaLoraWeights(adapter, rank, scale, buffers);
    }

    /// <summary>
    /// Device bytes <see cref="Stage"/> needs at its peak for <paramref name="adapter"/>, without device work: every site's F16 factors plus the F32 upload scratch of every F32-sourced
    /// factor (all of it is held until the one synchronize). A batch admits this for its adapters before any request runs (#2131 review).
    /// </summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="cfg">Model configuration (layer count).</param>
    /// <param name="include">Optional site filter, as for <see cref="Stage"/>: only the sites it accepts are counted.</param>
    /// <returns>Bytes.</returns>
    public static long PlannedBytes(ILoraAdapter adapter, ModelConfig cfg, Func<string, bool>? include = null)
    {
        long f16Total = 0, f32Peak = 0;
        for (int layer = 0; layer < cfg.NumLayers; layer++)
            foreach (string proj in ProjNames)
            {
                if (include is not null && !include(proj)) continue;   // the same site filter as Stage
                if (adapter.GetLayerWeights(layer, proj) is not { } w) continue;
                int rank = adapter.RankFor(in w);   // per site (#2172)
                long elems = (long)w.OutputDim * rank + (long)rank * w.InputDim;
                f16Total += elems * sizeof(ushort);
                if (w.ResolvedAWeightDType == LoraWeightDType.F32) f32Peak += (long)w.OutputDim * rank * sizeof(float);
                if (w.WeightDType == LoraWeightDType.F32) f32Peak += (long)rank * w.InputDim * sizeof(float);
            }
        return f16Total + f32Peak;
    }

    /// <summary>Resident device bytes of the staged F16 factors.</summary>
    public long DeviceBytes
    {
        get
        {
            long b = 0;
            foreach (var (_, _, i, o, r, _) in _buffers.Values) b += ((long)o * r + (long)r * i) * sizeof(ushort);
            return b;
        }
    }

    /// <summary>
    /// Stages one A/B factor buffer from host into the pre-allocated F16 device
    /// target, branching on the factor's source dtype. Host reads are sized by
    /// the SOURCE dtype to avoid the F32-only over-read that triggered #89.
    /// </summary>
    private static void StageFactor(
        LoraWeightDType dtype,
        nint hostHandle,
        nint f16Dev,
        long elements,
        CudaKernels kernels,
        nint stream,
        List<nint> f32Scratch,
        int layer,
        string proj)
    {
        switch (dtype)
        {
            case LoraWeightDType.F32:
            {
                // Legacy path: upload F32 host bytes to scratch, convert F32→F16.
                // Byte-equivalent to the pre-#89 behaviour for F32 adapters.
                long f32Bytes = (long)elements * sizeof(float);
                CudaDriverApi.cuMemAlloc_v2(out nint f32Dev, (nuint)f32Bytes).ThrowOnError();
                f32Scratch.Add(f32Dev);
                CudaDriverApi.cuMemcpyHtoD_v2(f32Dev, hostHandle, (nuint)f32Bytes).ThrowOnError();
                kernels.LaunchConvertF32ToF16(f32Dev, f16Dev, checked((int)elements), stream);   // the conversion kernel indexes in 32-bit: a factor past 2^31 elements is refused, not wrapped
                break;
            }

            case LoraWeightDType.F16:
            {
                // Device target is already F16: upload host F16 bytes directly,
                // no F32 scratch and no conversion. This is the #89 fix.
                long f16Bytes = (long)elements * sizeof(ushort);
                CudaDriverApi.cuMemcpyHtoD_v2(f16Dev, hostHandle, (nuint)f16Bytes).ThrowOnError();
                break;
            }

            default:
                // BF16 (no BF16→F16 kernel exists) and Q8_0 (GPU dequant out of
                // scope) fail safely instead of silently over-reading the host
                // buffer. The F16 device buffers are already tracked in f16Allocs,
                // so the caller's catch frees them.
                throw new NotSupportedException(
                    $"GPU LoRA staging does not yet support {dtype} adapter weights " +
                    $"(proj '{proj}', layer {layer}); use --device cpu, or an F32/F16 adapter. " +
                    "Tracked in #89.");
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;

        foreach (var (aF16, bF16, _, _, _, _) in _buffers.Values)
        {
            if (aF16 != 0) CudaDriverApi.cuMemFree_v2(aF16);
            if (bF16 != 0) CudaDriverApi.cuMemFree_v2(bF16);
        }

        _buffers.Clear();
    }
}
