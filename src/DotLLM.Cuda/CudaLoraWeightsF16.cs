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

    /// <summary>LoRA rank; the MAXIMUM site rank when the sites differ (#2172). A site's own rank is the <c>rank</c> out of <see cref="TryGet"/>.</summary>
    public int Rank { get; }

    /// <summary><c>alpha / rank</c> of the adapter-level defaults; a site's own scale is the <c>scale</c> out of <see cref="TryGet"/>.</summary>
    public float Scale { get; }

    /// <summary>Resident device bytes of all F16 factors.</summary>
    public long DeviceBytes { get; private set; }

    /// <summary>True once the device factors have been freed; <see cref="TryGet"/> then refuses rather than hand out freed pointers.</summary>
    public bool IsDisposed => _disposed;

    private CudaLoraWeightsF16(ILoraAdapter source, int rank, float scale, Dictionary<(int, string), (nint, nint, int, int, int, float)> sites)
    {
        Source = source; Rank = rank; Scale = scale; _sites = sites;
    }

    /// <summary>F16 device pointers of one site and its own rank and scale (#2172), or false when the adapter does not target it.</summary>
    public bool TryGet(int layer, string proj, out nint a, out nint b, out int inputDim, out int outputDim, out int rank, out float scale)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_sites.TryGetValue((layer, proj), out var s)) { a = s.A; b = s.B; inputDim = s.In; outputDim = s.Out; rank = s.Rank; scale = s.Scale; return true; }
        a = b = 0; inputDim = outputDim = rank = 0; scale = 0f; return false;
    }

    /// <summary>Uploads every site of <paramref name="adapter"/> (enumerated, so any projection name) to the device as F16.</summary>
    public static CudaLoraWeightsF16 Stage(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        DotLLM.Core.Lora.LoraDora.RequireNone(adapter, nameof(CudaLoraWeightsF16));   // #2171: lora_delta_f16.cu has no per-output scale yet
        var entries = adapter.EnumerateWeights()
            ?? throw new NotSupportedException($"LoRA adapter '{adapter.Name}' cannot enumerate its sites.");
        int rank = adapter.Rank;
        var sites = new Dictionary<(int, string), (nint, nint, int, int, int, float)>();
        var allocs = new List<nint>();
        long bytes = 0;
        try
        {
            foreach (var (layer, proj, region, w) in entries)
            {
                if (region != LoraRegion.Any) throw new NotSupportedException($"LoRA adapter '{adapter.Name}': region-scoped entry '{proj}' is not supported on CUDA.");
                int siteRank = adapter.RankFor(in w);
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
        var tmp = ArrayPool<Half>.Shared.Rent((int)elems);
        try
        {
            for (long i = 0; i < elems; i++)
            {
                float v = dtype switch
                {
                    LoraWeightDType.F32 => ((float*)host)[i],
                    LoraWeightDType.BF16 => BitConverter.UInt32BitsToSingle((uint)((ushort*)host)[i] << 16),
                    _ => throw new NotSupportedException($"CUDA LoRA staging does not support {dtype} adapter factors (F32, F16 or BF16)."),
                };
                if (Math.Abs(v) > 65504f) throw new ArgumentException($"LoRA factor value {v} does not fit F16.");
                tmp[i] = (Half)v;
            }
            fixed (Half* p = tmp) CudaDriverApi.cuMemcpyHtoD_v2(dev, (nint)p, (nuint)bytes).ThrowOnError();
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
