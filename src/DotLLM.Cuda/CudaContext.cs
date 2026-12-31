using DotLLM.Cuda.Interop;

namespace DotLLM.Cuda;

/// <summary>
/// RAII wrapper around a CUDA context. One context per device.
/// Creating a context makes it current on the calling thread.
/// </summary>
public sealed class CudaContext : IDisposable
{
    private nint _ctx;

    /// <summary>Device ordinal this context is bound to.</summary>
    public int DeviceId { get; }

    /// <summary>The native CUDA context handle.</summary>
    public nint Handle => _ctx;

    private CudaContext(nint ctx, int deviceId)
    {
        _ctx = ctx;
        DeviceId = deviceId;
    }

    /// <summary>
    /// Creates a new CUDA context on the specified device.
    /// Initializes the CUDA driver if not already initialized.
    /// </summary>
    /// <param name="deviceId">Device ordinal (0-based).</param>
    public static CudaContext Create(int deviceId)
    {
        CudaTestGate.Check(); // #2190
        CudaLibraryResolver.Register();
        CudaDriverApi.cuInit(0).ThrowOnError();
        CudaDriverApi.cuDeviceGet(out int device, deviceId).ThrowOnError();
        CudaDriverApi.cuCtxCreate_v2(out nint ctx, 0, device).ThrowOnError();

        // #1295: under DOTLLM_VRAM_BUDGET_MB, everything this context allocates from here on counts against the budget.
        if (DotLLM.Core.Configuration.DeviceMemoryBudget.SimulatedBudgetBytes() is not null
            && CudaDriverApi.cuMemGetInfoRaw(out nuint free, out _) == 0)
            DotLLM.Core.Configuration.DeviceMemoryBudget.ResetSimulatedBaseline(device, (long)free);
        // #2428: an integrated (UMA) device shares memory with the host, so its free memory moves with CPU-side allocations; charge only device allocations.
        if (DotLLM.Core.Configuration.DeviceMemoryBudget.SimulatedBudgetBytes() is not null
            && CudaDriverApi.cuDeviceGetAttribute(out int integrated, 18 /* CU_DEVICE_ATTRIBUTE_INTEGRATED */, device) == 0 && integrated != 0)
            DotLLM.Core.Configuration.DeviceMemoryBudget.SetLedgerMode(device, true);
        return new CudaContext(ctx, deviceId);
    }

    /// <summary>Makes this context current on the calling thread.</summary>
    public void MakeCurrent()
    {
        CudaDriverApi.cuCtxSetCurrent(_ctx).ThrowOnError();
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        nint ctx = Interlocked.Exchange(ref _ctx, 0);
        if (ctx != 0)
            CudaTeardownDiagnostics.RecordDestroy("CUcontext", CudaDriverApi.cuCtxDestroy_v2(ctx));
    }
}
