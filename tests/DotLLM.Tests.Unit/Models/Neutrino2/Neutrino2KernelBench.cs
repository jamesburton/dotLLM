using System.Diagnostics;
using System.Runtime.InteropServices;
using DotLLM.Models.Neutrino2;
using Xunit;
using Xunit.Abstractions;

namespace DotLLM.Tests.Unit.Models.Neutrino2;

/// <summary>
/// Single-thread timing of the Neutrino-2 CPU decoders (#2508): scalar reference against each instruction tier, in ns per weight,
/// on synthetic payloads at the model's geometry (K = 2304). Report only, and only when <c>DOTLLM_N2_KERNEL_BENCH=1</c>: run it alone
/// under the cpu lock. Best of 7 repetitions; the box is shared, so read ratios within one run, not absolute numbers across runs.
/// </summary>
public sealed unsafe class Neutrino2KernelBench(ITestOutputHelper output)
{
    private const int K = 2304, Rows = 96;

    private static double Best(Action a, long weights)
    {
        // 400 ms of warm-up: each pass is a few ms, so without it the whole measurement runs in the JIT's unoptimised tier
        for (long w0 = Stopwatch.GetTimestamp(); Stopwatch.GetElapsedTime(w0).TotalMilliseconds < 400;) a();
        double best = double.MaxValue;
        for (int rep = 0; rep < 7; rep++)
        {
            long t0 = Stopwatch.GetTimestamp();
            a();
            best = Math.Min(best, (Stopwatch.GetTimestamp() - t0) * 1e9 / Stopwatch.Frequency / weights);
        }
        return best;
    }

    private static Neutrino2Tier[] Tiers()
    {
        var t = new List<Neutrino2Tier> { Neutrino2Tier.Scalar };
        if (Neutrino2Kernels.Avx2Supported) t.Add(Neutrino2Tier.Avx2);
        if (Neutrino2Kernels.Avx512Supported) t.Add(Neutrino2Tier.Avx512);
        return [.. t];
    }

    private void Report(string name, double reference, Func<Neutrino2Tier, double> run)
    {
        var line = $"{name,-26} reference {reference,8:F3} ns/w";
        foreach (var tier in Tiers())
        {
            double ns = run(tier);
            line += $" | {tier} {ns,6:F3} ns/w ({reference / ns,5:F1}x)";
        }
        output.WriteLine(line);
    }

    [SkippableFact]
    public void Decoders_NsPerWeight()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DOTLLM_N2_KERNEL_BENCH") == "1", "set DOTLLM_N2_KERNEL_BENCH=1 (run alone, under the cpu lock)");
        var rng = new Random(1);
        byte[] Bytes(int n) { var b = new byte[n]; rng.NextBytes(b); return b; }
        byte[] Scales(int n) { var h = new Half[n]; for (int i = 0; i < n; i++) h[i] = (Half)(rng.NextDouble() + 0.5); return MemoryMarshal.AsBytes(h.AsSpan()).ToArray(); }
        float[] row = new float[K + 16];
        const int reps = 20;
        long w = (long)reps * Rows * K;

        // nf4 Mac (g128), nf5 Mac (g64), nf4 / nf3 server (g128)
        foreach (var (name, flavor, bits, group, payBytes) in new[]
        {
            ("nf4 mac g128", Neutrino2Flavor.Mac, 4, 128, Rows * K / 2), ("nf5 mac g64", Neutrino2Flavor.Mac, 5, 64, Rows / 32 * (K / 64) * 1280),
            ("nf4 server g128", Neutrino2Flavor.Server, 4, 128, Rows * K / 2), ("nf3 server g128", Neutrino2Flavor.Server, 3, 128, Rows * K * 3 / 8),
        })
        {
            byte[] pay = Bytes(payBytes), sc = Scales(Rows * K / group);
            double reference = Best(() => { for (int r = 0; r < reps; r++) for (int o = 0; o < Rows; o++) Neutrino2Codecs.DecodeNfRow(flavor, pay, sc, bits, group, K, o, row); }, w);
            Report(name, reference, tier => Best(() =>
            {
                fixed (byte* pp = pay, sp = sc) fixed (float* d = row)
                    for (int r = 0; r < reps; r++)
                        for (int o = 0; o < Rows; o++)
                        {
                            if (flavor == Neutrino2Flavor.Mac && bits == 4) Neutrino2Kernels.DecodeNf4RowMac(pp, (Half*)sp, group, K, o, d, tier);
                            else if (flavor == Neutrino2Flavor.Mac) Neutrino2Kernels.DecodeNf5RowMac(pp, (Half*)sp, group, K, o, d, tier);
                            else if (bits == 4) Neutrino2Kernels.DecodeNf4RowServer(pp, (Half*)sp, group, K, o, d, tier);
                            else Neutrino2Kernels.DecodeNf3RowServer(pp, (Half*)sp, group, K, o, d, tier);
                        }
            }, w));
        }

        // q8_g64
        {
            byte[] blob = [.. Bytes(Rows * K), .. Scales(Rows * K / 64)];
            double reference = Best(() =>
            {
                var q = blob.AsSpan(0, Rows * K); var sc = MemoryMarshal.Cast<byte, Half>(blob.AsSpan(Rows * K));
                for (int r = 0; r < reps; r++)
                    for (int o = 0; o < Rows; o++)
                        for (int i = 0; i < K; i++) row[i] = (q[o * K + i] - 128) * (float)sc[(o * K + i) / 64];
            }, w);
            Report("q8_g64", reference, tier => Best(() =>
            {
                fixed (byte* bp = blob) fixed (float* d = row)
                    for (int r = 0; r < reps; r++)
                        for (int o = 0; o < Rows; o++) Neutrino2Kernels.DecodeQ8Row(bp + o * K, (Half*)(bp + Rows * K) + o * (K / 64), 64, K, d, tier);
            }, w));
        }

        // trellis, every rate
        sbyte[] lut = Neutrino2Cpu.PinnedLut(MemoryMarshal.Cast<byte, sbyte>(Bytes(4096).Select(b => b == 0x80 ? (byte)0x7F : b).ToArray()));
        for (int rate = 4; rate <= 8; rate++)
        {
            int bb = Neutrino2Codecs.TrellisBlockBytes(rate), blocks = 512;
            byte[] pay = Bytes(blocks * bb);
            long tw = (long)reps * blocks * 576;
            int rt = rate;
            double reference = Best(() => { for (int r = 0; r < reps; r++) for (int b = 0; b < blocks; b++) Neutrino2Codecs.DecodeTrellisBlock(pay.AsSpan(b * bb, bb), rt, lut, Neutrino2TrellisHash.Map, 0.4f, row); }, tw);
            Report($"trellis rate {rate}", reference, tier => tier == Neutrino2Tier.Avx512 ? double.NaN : Best(() =>
            {
                fixed (byte* pp = pay) fixed (float* d = row)
                    for (int r = 0; r < reps; r++)
                        for (int b = 0; b < blocks; b++) Neutrino2Kernels.DecodeTrellisBlock(pp + b * bb, rt, Neutrino2Cpu.Pointer(lut), Neutrino2TrellisHash.PaddedPointer, 0.4f, d, true, tier);
            }, tw));
        }

        // thread scaling of the trellis decoder (rate 6): per-thread ns/w when N threads decode at once, each on its own payload and tile
        {
            const int rate = 6, blocks = 512, loops = 60;
            int bb = Neutrino2Codecs.TrellisBlockBytes(rate);
            var line = "trellis rate 6, per-thread ns/w by thread count:";
            foreach (int threads in new[] { 1, 4, 8, 12, 16, 24, 28 })
            {
                if (threads > Environment.ProcessorCount) continue;
                var pays = Enumerable.Range(0, threads).Select(_ => Bytes(blocks * bb)).ToArray();
                double best = double.MaxValue;
                for (int rep = 0; rep < 5; rep++)
                {
                    using var go = new ManualResetEventSlim(false);
                    var ts = new Thread[threads];
                    for (int t = 0; t < threads; t++)
                    {
                        byte[] pay = pays[t];
                        ts[t] = new Thread(() =>
                        {
                            float* d = stackalloc float[576];
                            go.Wait();
                            fixed (byte* pp = pay)
                                for (int r = 0; r < loops; r++)
                                    for (int b = 0; b < blocks; b++) Neutrino2Kernels.DecodeTrellisBlock(pp + b * bb, rate, Neutrino2Cpu.Pointer(lut), Neutrino2TrellisHash.PaddedPointer, 0.4f, d);
                        });
                        ts[t].Start();
                    }
                    Thread.Sleep(50);
                    long t0 = Stopwatch.GetTimestamp();
                    go.Set();
                    foreach (var t in ts) t.Join();
                    best = Math.Min(best, (Stopwatch.GetTimestamp() - t0) * 1e9 / Stopwatch.Frequency / ((long)loops * blocks * 576));
                }
                line += $" {threads}t {best,5:F3}";
            }
            output.WriteLine(line);
        }

        // r51 on 2304 (k 9) and 3072 (k 3), per activation element
        foreach (var (k, m) in new[] { (9, 256), (3, 1024) })
        {
            int n = k * m;
            var q = new float[k * k]; var sg = new float[n]; var x = new float[n];
            for (int i = 0; i < q.Length; i++) q[i] = (float)rng.NextDouble() - 0.5f;
            for (int i = 0; i < n; i++) { sg[i] = rng.Next(2) == 0 ? -1f : 1f; x[i] = (float)rng.NextDouble(); }
            const int rr = 2000;
            double reference = Best(() => { for (int r = 0; r < rr; r++) Neutrino2Codecs.ApplyR51(x, sg, q, k); Array.Fill(x, 0.5f); }, (long)rr * n);
            Report($"r51 rotate {n}", reference, tier => tier == Neutrino2Tier.Avx512 ? double.NaN : Best(() =>
            {
                fixed (float* xp = x) for (int r = 0; r < rr; r++) Neutrino2Kernels.ApplyR51(xp, n, sg, q, k, tier);
                Array.Fill(x, 0.5f);
            }, (long)rr * n));
        }
    }
}
