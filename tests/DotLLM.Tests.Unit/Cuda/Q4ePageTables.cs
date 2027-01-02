using DotLLM.Cuda.Interop;

namespace DotLLM.Tests.Unit.Cuda;

/// <summary>#2299 S2: the QSA gather kernels read K/V through a device table of page base addresses; a test that launches one over a plain contiguous buffer wraps it in a one-page table.</summary>
internal static unsafe class Q4ePageTables
{
    /// <summary>Shift of a one-page table: every position indexes entry 0.</summary>
    public const int SingleShift = 30;

    /// <summary>A device table of one entry pointing at <paramref name="buffer"/> (the handle is small and lives until the process ends, like the raw buffers these tests leave to the context).</summary>
    public static nint Single(nint buffer)
    {
        CudaDriverApi.cuMemAlloc_v2(out nint table, 8).ThrowOnError();
        ulong e = (ulong)buffer;
        CudaDriverApi.cuMemcpyHtoD_v2(table, (nint)(&e), 8).ThrowOnError();
        return table;
    }
}
