using System.Runtime.InteropServices;
using DotLLM.Core.Configuration;
using DotLLM.Cpu.Kernels;
using DotLLM.Cpu.Threading;
using DotLLM.Tests.Unit.Models.Qwen4Exp;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Cpu;

/// <summary>
/// The CUDA CPU-expert leg's GPU/CPU split (#1202, #2261) calls <see cref="MoeSwiGluMlp.ExecuteRoutedFromAssignments"/> for only the experts at or above a split point
/// (the GPU's assignments carry weight 0). The two partial results must add up to the all-experts result: the same property <c>CudaMoeHostExperts.Compute</c> relies on, checked
/// here for every bank type the CPU leg reads, serial and pooled.
/// </summary>
public sealed unsafe class MoePartialAssignmentTests(ITestOutputHelper output)
{
    private const int E = 8, K = 2, Hidden = 256, Inter = 256, T = 37;

    public static IEnumerable<object[]> Cases()
    {
        foreach (var (gu, dn) in new[] { (QuantizationType.Q8_0, QuantizationType.Q8_0), (QuantizationType.Q4_K, QuantizationType.Q4_K), (QuantizationType.Q4_K, QuantizationType.Q5_K) })
            foreach (bool pooled in new[] { false, true })
                yield return [gu, dn, pooled];
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void SplitResultsAddUpToTheFullResult(QuantizationType gu, QuantizationType dn, bool pooled)
    {
        var rng = new Random(5);
        float Gauss() { double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble(); return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2)); }
        float[] R(long n, float s) { var a = new float[n]; for (long i = 0; i < n; i++) a[i] = s * Gauss(); return a; }
        byte[] Q(float[] d, QuantizationType qt) => qt == QuantizationType.Q5_K ? Qwen4ExpRandomGguf.EncodeQ5K(d) : Quantize.FromFloat32(d, d.Length, qt);
        byte[] gate = Q(R((long)Hidden * Inter * E, 1f / 16), gu), up = Q(R((long)Hidden * Inter * E, 1f / 16), gu), down = Q(R((long)Hidden * Inter * E, 1f / 16), dn);
        var hg = GCHandle.Alloc(gate, GCHandleType.Pinned); var hu = GCHandle.Alloc(up, GCHandleType.Pinned); var hd = GCHandle.Alloc(down, GCHandleType.Pinned);
        using var pool = pooled ? new ComputeThreadPool(4) : null;
        try
        {
            float[] x = R((long)T * Hidden, 1f);
            int[] idx = new int[T * K];
            float[] w = new float[T * K];
            for (int t = 0; t < T; t++)
            {
                int a = rng.Next(E), b = (a + 1 + rng.Next(E - 1)) % E;
                idx[t * K] = a; idx[t * K + 1] = b;
                w[t * K] = 0.6f; w[t * K + 1] = 0.4f;
            }

            float[] Run(int first)
            {
                var weights = (float[])w.Clone();
                var cursors = new int[E + 1];
                var unique = new int[E];
                int uc = 0;
                for (int i = 0; i < idx.Length; i++) { if (idx[i] >= first) cursors[idx[i] + 1]++; else weights[i] = 0f; }
                for (int e = 0; e < E; e++) { if (cursors[e + 1] > 0) unique[uc++] = e; cursors[e + 1] += cursors[e]; }
                var fill = (int[])cursors.Clone();
                var tokens = new int[idx.Length]; var slots = new int[idx.Length];
                for (int i = 0; i < idx.Length; i++) { if (idx[i] < first) continue; int pos = fill[idx[i]]++; tokens[pos] = i / K; slots[pos] = i % K; }
                var outp = new float[T * Hidden];
                MoeSwiGluMlp.ExecuteRoutedFromAssignments(
                    x, hg.AddrOfPinnedObject(), gu, Dequantize.RowByteSize((long)Inter * Hidden, gu), default,
                    hu.AddrOfPinnedObject(), gu, Dequantize.RowByteSize((long)Inter * Hidden, gu), default,
                    hd.AddrOfPinnedObject(), dn, Dequantize.RowByteSize((long)Hidden * Inter, dn), default,
                    idx, weights, cursors, tokens, slots, unique, uc, outp,
                    E, K, Hidden, Inter, T, default, default, default, 0, default, null, -1, pool);
                return outp;
            }

            float[] full = Run(0), a0 = Run(4), a1 = new float[full.Length];
            // The complementary part: experts BELOW the split only (mirror: weights of experts >= split zeroed).
            float[] RunLow(int split)
            {
                var weights = (float[])w.Clone();
                var cursors = new int[E + 1]; var unique = new int[E]; int uc = 0;
                for (int i = 0; i < idx.Length; i++) { if (idx[i] < split) cursors[idx[i] + 1]++; else weights[i] = 0f; }
                for (int e = 0; e < E; e++) { if (cursors[e + 1] > 0) unique[uc++] = e; cursors[e + 1] += cursors[e]; }
                var fill = (int[])cursors.Clone();
                var tokens = new int[idx.Length]; var slots = new int[idx.Length];
                for (int i = 0; i < idx.Length; i++) { if (idx[i] >= split) continue; int pos = fill[idx[i]]++; tokens[pos] = i / K; slots[pos] = i % K; }
                var outp = new float[T * Hidden];
                MoeSwiGluMlp.ExecuteRoutedFromAssignments(
                    x, hg.AddrOfPinnedObject(), gu, Dequantize.RowByteSize((long)Inter * Hidden, gu), default,
                    hu.AddrOfPinnedObject(), gu, Dequantize.RowByteSize((long)Inter * Hidden, gu), default,
                    hd.AddrOfPinnedObject(), dn, Dequantize.RowByteSize((long)Hidden * Inter, dn), default,
                    idx, weights, cursors, tokens, slots, unique, uc, outp,
                    E, K, Hidden, Inter, T, default, default, default, 0, default, null, -1, pool);
                return outp;
            }
            a1 = RunLow(4);
            double num = 0, den = 0;
            for (int i = 0; i < full.Length; i++) { double d = a0[i] + a1[i] - full[i]; num += d * d; den += (double)full[i] * full[i]; }
            double rel = Math.Sqrt(num / den);
            output.WriteLine($"{gu}/{dn} pooled={pooled}: |low + high - full| / |full| = {rel:E3}");
            Assert.True(rel < 1e-4, $"the two halves do not add up to the whole: relL2 {rel:E3}");
        }
        finally { hg.Free(); hu.Free(); hd.Free(); }
    }
}
