using System.Buffers;
using DotLLM.Core.Lora;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// A runtime LoRA adapter staged on the device as F16 factors, for models whose activations are F32 (the Qwen3.5 hybrid, Bonsai 2 / 2.5; issue #2097, precision
/// rule 1). <see cref="CudaLoraWeights"/> stages F16 for the F16-activation transformer and multiplies F16 x F16; the F32-activation models cannot hand cuBLAS an
/// F16 factor against an F32 activation; this model reads the F16 factors directly in the fused low-rank kernel (<see cref="CudaKernels.LaunchLoraDeltaF16"/>, #2110),
/// widening in registers with F32 accumulation. Storage is half the F32 size; there is no resident or per-site scratch expansion. Host factors (F32, F16,
/// BF16; not Q8_0) are narrowed to F16 once at staging; a value outside the F16 range is refused (never silently clipped).
/// </summary>
public sealed unsafe class CudaLoraWeightsF16 : IDisposable
{
    private readonly Dictionary<(int Layer, string Proj), (nint A, nint B, int In, int Out, int Rank, float Scale)> _sites;
    private bool _disposed;

    /// <summary>The adapter these buffers were staged from.</summary>
    public ILoraAdapter Source { get; }

    /// <summary>LoRA rank.</summary>
    public int Rank { get; }

    /// <summary><c>alpha / rank</c>.</summary>
    public float Scale { get; }

    /// <summary>Resident device bytes of all F16 factors.</summary>
    public long DeviceBytes { get; private set; }

    /// <summary>True once the device factors have been freed; <see cref="TryGet"/> then refuses rather than hand out freed pointers.</summary>
    public bool IsDisposed => _disposed;

    private CudaLoraWeightsF16(ILoraAdapter source, int rank, float scale, Dictionary<(int, string), (nint, nint, int, int, int, float)> sites)
    {
        Source = source; Rank = rank; Scale = scale; _sites = sites;
    }

    /// <summary>F16 device pointers of one site, or false when the adapter does not target it.</summary>
    public bool TryGet(int layer, string proj, out nint a, out nint b, out int inputDim, out int outputDim, out int rank, out float scale)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_sites.TryGetValue((layer, proj), out var s)) { a = s.A; b = s.B; inputDim = s.In; outputDim = s.Out; rank = s.Rank; scale = s.Scale; return true; }
        a = b = 0; inputDim = outputDim = rank = 0; scale = 0f; return false;
    }

    /// <summary>Device bytes <see cref="Stage"/> allocates for <paramref name="adapter"/> (the F16 factors of the included sites), without device work.</summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="include">Optional site-name filter, as for <see cref="Stage"/>.</param>
    /// <returns>Bytes.</returns>
    public static long PlannedBytes(ILoraAdapter adapter, Func<string, bool>? include = null)
    {
        long need = 0;
        foreach (var (_, proj, _, w) in adapter.EnumerateWeights() ?? [])
            if (include is null || include(proj)) { int rank = adapter.RankFor(in w); need += ((long)rank * w.InputDim + (long)w.OutputDim * rank) * sizeof(ushort); }
        return need;
    }

    /// <summary>Uploads every site of <paramref name="adapter"/> (enumerated, so any projection name) to the device as F16.</summary>
    /// <param name="adapter">The adapter.</param>
    /// <param name="include">Optional site-name filter: only matching entries are uploaded (a host that applies the other sites through another path avoids staging them twice).</param>
    /// <param name="appliesDora">True when the host applies the layer-site magnitudes itself (#2516); otherwise a layer-site DoRA adapter is refused by name.</param>
    public static CudaLoraWeightsF16 Stage(ILoraAdapter adapter, Func<string, bool>? include = null, bool appliesDora = false)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        if (!appliesDora) DotLLM.Core.Lora.LoraDora.RequireNoLayerSiteDora(adapter, nameof(CudaLoraWeightsF16), DotLLM.Core.Lora.ModelSiteSupport.BothWithDora);   // #2171: lora_delta_f16.cu has no per-output scale; a host that applies g itself (#2516) passes appliesDora
        var entries = adapter.EnumerateWeights()
            ?? throw new NotSupportedException($"LoRA adapter '{adapter.Name}' cannot enumerate its sites.");
        int rank = adapter.Rank;
        // #2143: no rank cap, so the whole staging is admitted against free VRAM before anything is allocated (the caller stages before releasing the previous adapter).
        long need = PlannedBytes(adapter, include);
        CudaAdmission.EnsureFits($"LoRA adapter '{adapter.Name}' (rank {rank}) F16 factors", need,
            remedies: "Use a lower-rank adapter, fewer stacked adapters, or free GPU memory");
        var sites = new Dictionary<(int, string), (nint, nint, int, int, int, float)>();
        var allocs = new List<nint>();
        long bytes = 0;
        try
        {
            foreach (var (layer, proj, region, w) in entries)
            {
                if (include is not null && !include(proj)) continue;
                if (region != LoraRegion.Any) throw new NotSupportedException($"LoRA adapter '{adapter.Name}': region-scoped entry '{proj}' is not supported on CUDA.");
                int siteRank = adapter.RankFor(in w);   // this site's own rank (#2172)
                long bElems = (long)siteRank * w.InputDim, aElems = (long)w.OutputDim * siteRank;
                nint bDev = UploadF16(w.BHandle, w.WeightDType, bElems, allocs);
                nint aDev = UploadF16(w.AHandle, w.ResolvedAWeightDType, aElems, allocs);
                sites[(layer, proj)] = (aDev, bDev, w.InputDim, w.OutputDim, siteRank, adapter.ScaleFor(in w));
                bytes += (bElems + aElems) * sizeof(ushort);
            }
        }
        catch
        {
            foreach (nint p in allocs) CudaDriverApi.cuMemFree_v2(p);
            throw;
        }
        return new CudaLoraWeightsF16(adapter, rank, adapter.Alpha / rank, sites) { DeviceBytes = bytes };
    }

    /// <summary>
    /// Uploads one site's factors zero-padded to <paramref name="groupRank"/> with its scale folded into A: B <c>[groupRank, in]</c> (the site's rows, then zero rows) and A <c>[out, groupRank]</c> =
    /// <c>siteScale * A</c> zero-extended, so the padded pair at scale 1 computes exactly <c>siteScale A B x</c>. Lets one indexed launch serve experts of one group whose ranks / scales differ.
    /// </summary>
    internal static (nint A, nint B) UploadPadded(in LoraLayerWeights w, int siteRank, float siteScale, int groupRank, List<nint> allocs)
    {
        int inDim = w.InputDim, outDim = w.OutputDim;
        var bPad = new Half[(long)groupRank * inDim];
        var aPad = new Half[(long)outDim * groupRank];
        for (long i = 0; i < (long)siteRank * inDim; i++) bPad[i] = ToHalf(ReadFactor(w.BHandle, w.WeightDType, i));
        for (int o = 0; o < outDim; o++)
            for (int r = 0; r < siteRank; r++)
                aPad[(long)o * groupRank + r] = ToHalf(siteScale * ReadFactor(w.AHandle, w.ResolvedAWeightDType, (long)o * siteRank + r));
        nint bDev = UploadHalves(bPad, allocs), aDev = UploadHalves(aPad, allocs);
        return (aDev, bDev);
    }

    private static float ReadFactor(nint host, LoraWeightDType dtype, long i) => dtype switch
    {
        LoraWeightDType.F32 => ((float*)host)[i],
        LoraWeightDType.F16 => (float)((Half*)host)[i],
        LoraWeightDType.BF16 => BitConverter.UInt32BitsToSingle((uint)((ushort*)host)[i] << 16),
        _ => throw new NotSupportedException($"CUDA LoRA staging does not support {dtype} adapter factors (F32, F16 or BF16)."),
    };

    private static Half ToHalf(float v) => Math.Abs(v) > 65504f ? throw new ArgumentException($"LoRA factor value {v} does not fit F16.") : (Half)v;

    private static nint UploadHalves(Half[] data, List<nint> allocs)
    {
        long bytes = (long)data.Length * sizeof(ushort);
        CudaDriverApi.cuMemAlloc_v2(out nint dev, (nuint)bytes).ThrowOnError();
        allocs.Add(dev);
        fixed (Half* p = data) CudaDriverApi.cuMemcpyHtoD_v2(dev, (nint)p, (nuint)bytes).ThrowOnError();
        return dev;
    }

    private static nint UploadF16(nint host, LoraWeightDType dtype, long elems, List<nint> allocs)
    {
        long bytes = elems * sizeof(ushort);
        CudaDriverApi.cuMemAlloc_v2(out nint dev, (nuint)bytes).ThrowOnError();
        allocs.Add(dev);
        if (dtype == LoraWeightDType.F16)
        {
            CudaDriverApi.cuMemcpyHtoD_v2(dev, host, (nuint)bytes).ThrowOnError();
            return dev;
        }
        // Narrowed through a bounded host chunk (#2143: with no rank cap a factor can exceed what one managed array should hold).
        const int Chunk = 1 << 20;
        var tmp = ArrayPool<Half>.Shared.Rent((int)Math.Min(elems, Chunk));
        try
        {
            for (long c = 0; c < elems; c += Chunk)
            {
                int n = (int)Math.Min(Chunk, elems - c);
                for (int j = 0; j < n; j++)
                {
                    long i = c + j;
                    float v = dtype switch
                    {
                        LoraWeightDType.F32 => ((float*)host)[i],
                        LoraWeightDType.BF16 => BitConverter.UInt32BitsToSingle((uint)((ushort*)host)[i] << 16),
                        _ => throw new NotSupportedException($"CUDA LoRA staging does not support {dtype} adapter factors (F32, F16 or BF16)."),
                    };
                    if (Math.Abs(v) > 65504f) throw new ArgumentException($"LoRA factor value {v} does not fit F16.");
                    tmp[j] = (Half)v;
                }
                fixed (Half* p = tmp) CudaDriverApi.cuMemcpyHtoD_v2(dev + (nint)(c * sizeof(ushort)), (nint)p, (nuint)((long)n * sizeof(ushort))).ThrowOnError();
            }
        }
        finally { ArrayPool<Half>.Shared.Return(tmp); }
        return dev;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (var s in _sites.Values) { CudaDriverApi.cuMemFree_v2(s.A); CudaDriverApi.cuMemFree_v2(s.B); }
        _sites.Clear();
    }
}
