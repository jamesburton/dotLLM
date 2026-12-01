using System.Buffers;
using DotLLM.Core.Lora;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// A runtime LoRA adapter staged on the device as F16 factors, for models whose activations are F32 (the Qwen3.5 hybrid, Bonsai 2 / 2.5; issue #2097, precision
/// rule 1). <see cref="CudaLoraWeights"/> stages F16 for the F16-activation transformer and multiplies F16 x F16; the F32-activation models cannot hand cuBLAS an
/// F16 factor against an F32 activation, so the caller widens the two factors of ONE site into a small F32 scratch (<c>rank * max(in, out)</c> floats each, a few
/// hundred KB) right before its two F32 GEMMs, which accumulate in F32. Storage is half the F32 size and there is no resident expansion. Host factors (F32, F16,
/// BF16; not Q8_0) are narrowed to F16 once at staging; a value outside the F16 range is refused (never silently clipped).
/// </summary>
public sealed unsafe class CudaLoraWeightsF32 : IDisposable
{
    private readonly Dictionary<(int Layer, string Proj), (nint A, nint B, int In, int Out)> _sites;
    private bool _disposed;

    /// <summary>The adapter these buffers were staged from.</summary>
    public ILoraAdapter Source { get; }

    /// <summary>LoRA rank.</summary>
    public int Rank { get; }

    /// <summary><c>alpha / rank</c>.</summary>
    public float Scale { get; }

    /// <summary>Resident device bytes of all F16 factors.</summary>
    public long DeviceBytes { get; private set; }

    /// <summary>Largest input / output width over all sites (sizes the widen scratch).</summary>
    public int MaxDim { get; private set; }

    private CudaLoraWeightsF32(ILoraAdapter source, int rank, float scale, Dictionary<(int, string), (nint, nint, int, int)> sites)
    {
        Source = source; Rank = rank; Scale = scale; _sites = sites;
    }

    /// <summary>F16 device pointers of one site, or false when the adapter does not target it.</summary>
    public bool TryGet(int layer, string proj, out nint a, out nint b, out int inputDim, out int outputDim)
    {
        if (_sites.TryGetValue((layer, proj), out var s)) { a = s.A; b = s.B; inputDim = s.In; outputDim = s.Out; return true; }
        a = b = 0; inputDim = outputDim = 0; return false;
    }

    /// <summary>Uploads every site of <paramref name="adapter"/> (enumerated, so any projection name) to the device as F16.</summary>
    public static CudaLoraWeightsF32 Stage(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        var entries = adapter.EnumerateWeights()
            ?? throw new NotSupportedException($"LoRA adapter '{adapter.Name}' cannot enumerate its sites.");
        int rank = adapter.Rank;
        var sites = new Dictionary<(int, string), (nint, nint, int, int)>();
        var allocs = new List<nint>();
        long bytes = 0;
        int maxDim = 0;
        try
        {
            foreach (var (layer, proj, region, w) in entries)
            {
                if (region != LoraRegion.Any) throw new NotSupportedException($"LoRA adapter '{adapter.Name}': region-scoped entry '{proj}' is not supported on CUDA.");
                long bElems = (long)rank * w.InputDim, aElems = (long)w.OutputDim * rank;
                nint bDev = UploadF16(w.BHandle, w.WeightDType, bElems, allocs);
                nint aDev = UploadF16(w.AHandle, w.ResolvedAWeightDType, aElems, allocs);
                sites[(layer, proj)] = (aDev, bDev, w.InputDim, w.OutputDim);
                bytes += (bElems + aElems) * sizeof(ushort);
                maxDim = Math.Max(maxDim, Math.Max(w.InputDim, w.OutputDim));
            }
        }
        catch
        {
            foreach (nint p in allocs) CudaDriverApi.cuMemFree_v2(p);
            throw;
        }
        return new CudaLoraWeightsF32(adapter, rank, adapter.Alpha / rank, sites) { DeviceBytes = bytes, MaxDim = maxDim };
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
