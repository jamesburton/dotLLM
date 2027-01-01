using System.Diagnostics;
using DotLLM.Cpu;

namespace DotLLM.Models.Neutrino2;

/// <summary>
/// Stopwatch buckets for the Neutrino-2 CPU decoders (#2508), gated by the existing <c>DOTLLM_CPU_PROF=1</c> switch. Wall time of the
/// dispatching thread per kernel family; dumps to stderr at process exit. Disabled cost: one static readonly bool check per probe.
/// </summary>
internal static class Neutrino2Prof
{
    internal const int NfRotate = 0, NfEora = 1, NfGemm = 2, ExpRotate = 3, ExpGateUp = 4, ExpDown = 5, Q8Gemm = 6, HeadRotate = 7, HeadGemm = 8, EmbedRow = 9;
    private static readonly string[] Names = ["nf: r51 rotate", "nf: EoRA", "nf: gemm", "experts: r51 rotate", "experts: gate/up trellis", "experts: down trellis", "q8_g64 gemm", "head: r51 rotate", "head: gemm (nf4/nf3/trellis/f16)", "embed rows"];
    private static readonly long[] Ticks = new long[Names.Length];
    private static readonly long[] Calls = new long[Names.Length];
    private static readonly long[] Rows = new long[Names.Length];

    internal static readonly bool On = CpuStageProf.On;

    static Neutrino2Prof() { if (On) AppDomain.CurrentDomain.ProcessExit += (_, _) => Dump(); }

    internal static long T() => On ? Stopwatch.GetTimestamp() : 0;

    /// <summary>Adds the time since <paramref name="t0"/> to bucket <paramref name="id"/> and returns a fresh timestamp.</summary>
    internal static long E(int id, long t0, int inputRows = 1)
    {
        if (!On) return 0;
        long now = Stopwatch.GetTimestamp();
        Interlocked.Add(ref Ticks[id], now - t0);
        Interlocked.Increment(ref Calls[id]);
        Interlocked.Add(ref Rows[id], inputRows);
        return now;
    }

    internal static void Reset() { Array.Clear(Ticks); Array.Clear(Calls); Array.Clear(Rows); }

    internal static void Dump()
    {
        double f = 1000.0 / Stopwatch.Frequency, total = 0;
        foreach (long t in Ticks) total += t * f;
        Console.Error.WriteLine("[N2Prof] bucket                               total_ms   share     calls  in-rows   us/call");
        for (int i = 0; i < Names.Length; i++)
            if (Calls[i] > 0)
                Console.Error.WriteLine($"[N2Prof] {Names[i],-34} {Ticks[i] * f,10:F1} {Ticks[i] * f / total,7:P1} {Calls[i],9} {Rows[i],8} {Ticks[i] * f * 1000 / Calls[i],9:F1}");
        Console.Error.WriteLine($"[N2Prof] total in Neutrino-2 kernels          {total,10:F1}");
    }
}
