using System.Runtime.InteropServices;
using DotLLM.Cpu.Threading;

namespace DotLLM.Models.Neutrino2;

/// <summary>
/// CPU execution context of one model's Neutrino-2 decoders (#2508): the host's <see cref="ComputeThreadPool"/> (so the configured
/// thread count, the decode thread cap and pinning apply) and the per-worker decode tiles, which the model owns and frees.
/// </summary>
internal sealed unsafe class Neutrino2Cpu : IDisposable
{
    /// <summary>Context of decoders built outside a model (tests, the Vulkan host's single-row decodes): caller thread only.</summary>
    internal static readonly Neutrino2Cpu Serial = new(null);

    /// <summary>
    /// Diagnostic and test switch: route every Neutrino-2 GEMM through the phase-1 scalar reference path. Initialised from
    /// <c>DOTLLM_N2_CPU_REFERENCE=1</c> (a decode-changing <c>DOTLLM_N2_*</c> switch, so the runtime gate refuses to run with it set).
    /// </summary>
    internal static bool UseReference { get; set; } = Environment.GetEnvironmentVariable("DOTLLM_N2_CPU_REFERENCE") == "1";

    private const int Header = 64;
    private nint _cached;   // one idle tile block (header + data); swapped atomically so concurrent calls never share one

    internal Neutrino2Cpu(ComputeThreadPool? pool) => Pool = pool;

    /// <summary>The host's worker pool, or null to run on the calling thread.</summary>
    internal ComputeThreadPool? Pool { get; }

    /// <summary>Upper bound of the worker indices a dispatch can use.</summary>
    internal int Threads => Pool?.ThreadCount ?? 1;

    /// <summary>
    /// Rents one 64-byte-aligned tile of at least <paramref name="floats"/> floats per worker. Worker <c>i</c> uses
    /// <c>tiles + i · stride</c>. No allocation once the block has grown to the largest request.
    /// </summary>
    internal float* RentTiles(int floats, out int stride)
    {
        stride = (floats + 16 + 15) & ~15;   // whole cache lines, plus one line of slack between workers
        long need = (long)Threads * stride * sizeof(float);
        nint blk = Interlocked.Exchange(ref _cached, 0);
        if (blk != 0 && *(long*)blk < need) { NativeMemory.AlignedFree((void*)blk); blk = 0; }
        if (blk == 0)
        {
            blk = (nint)NativeMemory.AlignedAlloc((nuint)(need + Header), 64);
            *(long*)blk = need;
        }
        return (float*)(blk + Header);
    }

    /// <summary>Returns a block from <see cref="RentTiles"/>.</summary>
    internal void ReturnTiles(float* tiles)
    {
        nint old = Interlocked.Exchange(ref _cached, (nint)tiles - Header);
        if (old != 0) NativeMemory.AlignedFree((void*)old);
    }

    /// <summary>A pinned copy of a 1024×4 int8 trellis LUT, so the kernels can gather from a stable pointer.</summary>
    internal static sbyte[] PinnedLut(ReadOnlySpan<sbyte> lut)
    {
        if (lut.Length != 4096) throw new InvalidDataException($"trellis LUT is {lut.Length} bytes; expected 4096.");
        sbyte[] a = GC.AllocateUninitializedArray<sbyte>(4096, pinned: true);
        lut.CopyTo(a);
        return a;
    }

    /// <summary>Pointer to a <see cref="PinnedLut"/> array.</summary>
    internal static sbyte* Pointer(sbyte[] pinnedLut) => (sbyte*)System.Runtime.CompilerServices.Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(pinnedLut));

    public void Dispose()
    {
        nint blk = Interlocked.Exchange(ref _cached, 0);
        if (blk != 0) NativeMemory.AlignedFree((void*)blk);
    }
}
