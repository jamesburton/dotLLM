using System.Runtime.InteropServices;
using DotLLM.Cpu.Threading;
using DotLLM.Cpu;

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

    /// <summary>
    /// Derived-table switch (#2508, default ON since 2027-01-01): decode trellis blocks through a table derived at load from the container's own LUT and
    /// the state→code map (<see cref="Neutrino2Kernels.DeriveTrellisTable"/>), one 256 KiB table per distinct LUT (the experts' and the
    /// vocabulary's: 512 KiB in all, shared by every layer). Bit-identical to the table-free path. Unset or <c>1</c> = on, <c>DOTLLM_N2_TRELLIS_TABLE=0</c> = the previous table-free path.
    /// </summary>
    internal static bool TrellisTable { get; set; } = TrellisTableFromEnv(Environment.GetEnvironmentVariable("DOTLLM_N2_TRELLIS_TABLE"));

    /// <summary>Three-state parse of <c>DOTLLM_N2_TRELLIS_TABLE</c>: unset (or anything but <c>0</c>) is on, <c>0</c> is off.</summary>
    internal static bool TrellisTableFromEnv(string? value) => value != "0";

    private static readonly Dictionary<string, nint> s_comb = new();
    private static readonly Dictionary<sbyte[], nint> s_combByRef = new(ReferenceEqualityComparer.Instance);

    /// <summary>
    /// The derived table of <paramref name="pinnedLut"/> when <see cref="TrellisTable"/> is on and the AVX2 decoder is exact for it,
    /// else null. Tables are built once per distinct LUT content and live for the process.
    /// </summary>
    internal static uint* CombFor(sbyte[] pinnedLut, bool lutSimdSafe)
    {
        if (!TrellisTable || !lutSimdSafe || !CpuFeatures.Avx2) return null;
        lock (s_combByRef) { if (s_combByRef.TryGetValue(pinnedLut, out nint hit)) return (uint*)hit; }
        string key = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(MemoryMarshal.AsBytes(pinnedLut.AsSpan())));
        lock (s_comb)
        {
            if (!s_comb.TryGetValue(key, out nint p))
            {
                p = (nint)NativeMemory.AlignedAlloc(Neutrino2Kernels.TrellisTableBytes, 64);
                Neutrino2Kernels.DeriveTrellisTable(Pointer(pinnedLut), Neutrino2TrellisHash.PaddedPointer, (uint*)p);
                s_comb[key] = p;
            }
            lock (s_combByRef) s_combByRef[pinnedLut] = p;
            return (uint*)p;
        }
    }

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

    /// <summary>
    /// Touches one byte per 4 KiB page of the entries of <paramref name="w"/> that <paramref name="wanted"/> selects, on a few threads,
    /// so the first tokens do not take a soft page fault on every weight page they read (#2508: a 48-token run took 1.0 M faults,
    /// with up to 28 decode workers contending on them). Returns the bytes touched. <c>DOTLLM_N2_POPULATE=0</c> skips it.
    /// </summary>
    internal static long Populate(Neutrino2Weights w, Func<Neutrino2Entry, bool> wanted)
    {
        if (Environment.GetEnvironmentVariable("DOTLLM_N2_POPULATE") == "0") return 0;
        const long Step = 8L << 20;
        var chunks = new List<(nint Ptr, long Bytes)>();
        long total = 0;
        foreach (var e in w.Entries)
        {
            if (e.Bytes <= 0 || !wanted(e)) continue;
            nint p = (nint)w.Pointer(e);
            for (long o = 0; o < e.Bytes; o += Step) chunks.Add((p + (nint)o, Math.Min(Step, e.Bytes - o)));
            total += e.Bytes;
        }
        long sink = 0;
        Parallel.For(0, chunks.Count, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount / 2) }, i =>
        {
            byte* p = (byte*)chunks[i].Ptr; long n = chunks[i].Bytes, s = 0;
            for (long o = 0; o < n; o += 4096) s += p[o];
            s += p[n - 1];
            Interlocked.Add(ref sink, s);
        });
        GC.KeepAlive(sink);
        return total;
    }

    public void Dispose()
    {
        nint blk = Interlocked.Exchange(ref _cached, 0);
        if (blk != 0) NativeMemory.AlignedFree((void*)blk);
    }
}
