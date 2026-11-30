using System.Buffers;
using DotLLM.Core.Lora;
using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// A runtime LoRA adapter staged on the device as F32 factors, for models whose activations are F32 (the Qwen3.5 hybrid, Bonsai 2 / 2.5; issue #2097).
/// <see cref="CudaLoraWeights"/> stages F16 for the F16-activation transformer; this one keeps the factors in the activation type so the delta is two F32 cuBLAS
/// GEMMs (<c>tmp = x B^T</c>, then <c>y += scale * tmp A^T</c>) with no conversion pass. The factors are small (rank x (in + out) per site), so F32 storage costs
/// a few MB, nothing like a weight expansion. Host factors of any <see cref="LoraWeightDType"/> except Q8_0 are widened once at staging.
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

    private CudaLoraWeightsF32(ILoraAdapter source, int rank, float scale, Dictionary<(int, string), (nint, nint, int, int)> sites)
    {
        Source = source; Rank = rank; Scale = scale; _sites = sites;
    }

    /// <summary>Device pointers of one site, or false when the adapter does not target it.</summary>
    public bool TryGet(int layer, string proj, out nint a, out nint b, out int inputDim, out int outputDim)
    {
        if (_sites.TryGetValue((layer, proj), out var s)) { a = s.A; b = s.B; inputDim = s.In; outputDim = s.Out; return true; }
        a = b = 0; inputDim = outputDim = 0; return false;
    }

    /// <summary>Uploads every site of <paramref name="adapter"/> (enumerated, so any projection name) to the device as F32.</summary>
    public static CudaLoraWeightsF32 Stage(ILoraAdapter adapter)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        var entries = adapter.EnumerateWeights()
            ?? throw new NotSupportedException($"LoRA adapter '{adapter.Name}' cannot enumerate its sites.");
        int rank = adapter.Rank;
        var sites = new Dictionary<(int, string), (nint, nint, int, int)>();
        var allocs = new List<nint>();
        try
        {
            foreach (var (layer, proj, region, w) in entries)
            {
                if (region != LoraRegion.Any) throw new NotSupportedException($"LoRA adapter '{adapter.Name}': region-scoped entry '{proj}' is not supported on CUDA.");
                long bElems = (long)rank * w.InputDim, aElems = (long)w.OutputDim * rank;
                nint bDev = UploadF32(w.BHandle, w.WeightDType, bElems, allocs);
                nint aDev = UploadF32(w.AHandle, w.ResolvedAWeightDType, aElems, allocs);
                sites[(layer, proj)] = (aDev, bDev, w.InputDim, w.OutputDim);
            }
        }
        catch
        {
            foreach (nint p in allocs) CudaDriverApi.cuMemFree_v2(p);
            throw;
        }
        return new CudaLoraWeightsF32(adapter, rank, adapter.Alpha / rank, sites);
    }

    private static nint UploadF32(nint host, LoraWeightDType dtype, long elems, List<nint> allocs)
    {
        long bytes = elems * sizeof(float);
        CudaDriverApi.cuMemAlloc_v2(out nint dev, (nuint)bytes).ThrowOnError();
        allocs.Add(dev);
        if (dtype == LoraWeightDType.F32)
        {
            CudaDriverApi.cuMemcpyHtoD_v2(dev, host, (nuint)bytes).ThrowOnError();
            return dev;
        }
        float[] tmp = ArrayPool<float>.Shared.Rent((int)elems);
        try
        {
            switch (dtype)
            {
                case LoraWeightDType.F16:
                    for (long i = 0; i < elems; i++) tmp[i] = (float)((Half*)host)[i];
                    break;
                case LoraWeightDType.BF16:
                    for (long i = 0; i < elems; i++) tmp[i] = BitConverter.UInt32BitsToSingle((uint)((ushort*)host)[i] << 16);
                    break;
                default:
                    throw new NotSupportedException($"CUDA LoRA staging does not support {dtype} adapter factors (F32, F16 or BF16).");
            }
            fixed (float* p = tmp) CudaDriverApi.cuMemcpyHtoD_v2(dev, (nint)p, (nuint)bytes).ThrowOnError();
        }
        finally { ArrayPool<float>.Shared.Return(tmp); }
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
