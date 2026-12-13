using System.Diagnostics;
using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;

/// <summary>
/// #2239 P2 kernel-only bench: the dense Q8_0 int8-coopmat MMQ (old port) vs its accumulate variants (magic bias, folded accumulate, both)
/// and a timing-only ceiling (accumulate skipped), next to the F16 coopmat GEMM over F32 activations that the dense projections use today.
/// Arms are interleaved round-robin (rotating start) so clock drift hits every arm alike. Usage: cm1bench [rows=512,2048] [rounds=9]
/// </summary>
internal static class Cm1Bench
{
    public static void Run(string[] args)
    {
        int[] rowsList = args.Length > 1 ? args[1].Split(',').Select(int.Parse).ToArray() : new[] { 512, 2048 };
        int rounds = args.Length > 2 ? int.Parse(args[2]) : 9;
        const int Reps = 10;
        string spv = Path.Combine(AppContext.BaseDirectory, "spv");
        using var device = VulkanDevice.Create();
        var rnd = new Random(7);
        using var cm = MatMulQ8_0GemmCoopmatKernel.Create(device, spv);
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spv)!;
        var variants = new (string Name, string File)[] { ("cm1 old", "matmul_q8_0_mmq_cm1.spv"), ("cm1 magic", "matmul_q8_0_mmq_cm1_magic.spv"),
            ("cm1 fold", "matmul_q8_0_mmq_cm1_fold.spv"), ("cm1 magic+fold", "matmul_q8_0_mmq_cm1_mf.spv"), ("cm1 CEILING", "matmul_q8_0_mmq_cm1_ceil.spv") };
        var kerns = variants.Select(v => MatMulMmqCm1Kernel.CreateDenseQ8VariantForBench(device, spv, v.File)).ToArray();
        var shapes = new (string Name, int M, int K)[] { ("gdn_proj 12288x2048", 12288, 2048), ("attn_q 8192x2048", 8192, 2048), ("out 2048x4096", 2048, 4096) };
        foreach (int rows in rowsList)
        foreach (var (sname, M, K) in shapes)
        {
            long rowBytes = (long)K / 32 * 34;
            var wHost = new byte[rowBytes * M];
            for (long b = 0; b < wHost.Length / 34; b++)
            {
                BitConverter.TryWriteBytes(wHost.AsSpan((int)(b * 34), 2), (Half)0.01f);
                for (int i = 0; i < 32; i++) wHost[b * 34 + 2 + i] = (byte)rnd.Next(256);
            }
            using var w = device.AllocateDeviceLocal(wHost.Length);
            device.Upload(wHost, w);
            long n = (long)rows * K;
            var xHost = new float[n]; for (long i = 0; i < n; i++) xHost[i] = (float)(rnd.NextDouble() * 2 - 1);
            using var x = device.AllocateDeviceLocal(n * 4);
            device.Upload(xHost, x);
            using var xq = device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.PackedBytes(rows, K));
            using var xds = device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.ScaleBytes(rows, K));
            using (var qc = device.CreateSubmitContext()) { qc.Begin(); quant.Record(qc.CommandBuffer, x, xq, xds, rows, K); qc.SubmitAndWait(); }
            using var y = device.AllocateDeviceLocal((long)rows * M * 4);
            var arms = new List<(string Name, Action<nint> Rec)> { ("F16 coopmat (F32 act)", c => cm.Record(c, w, x, y, M, K, rows)) };
            for (int v = 0; v < kerns.Length; v++) { var k = kerns[v]; arms.Add((variants[v].Name, c => k.Record(c, w, xq, xds, y, M, K, rows))); }
            // numerics: each cm1 variant vs the old port (same Q8_1 bytes); the ceiling is expected to differ
            float[] Out(Action<nint> rec)
            {
                using (var c = device.CreateSubmitContext()) { c.Begin(); rec(c.CommandBuffer); KernelSupport.ComputeToHostBarrier(c.CommandBuffer); c.SubmitAndWait(); }
                var o = new float[rows * M]; device.Download(y, o); return o;
            }
            var refOut = Out(arms[1].Rec);
            double refMax = refOut.Max(Math.Abs);
            var diffs = new List<string>();
            for (int a = 2; a < arms.Count; a++)
            {
                var o = Out(arms[a].Rec); double md = 0; for (int i = 0; i < o.Length; i++) md = Math.Max(md, Math.Abs(o[i] - refOut[i]));
                diffs.Add($"{arms[a].Name}: max|d| {md:E2}");
            }
            Console.WriteLine($"[cm1bench] {sname} N={rows}: ref max|y| {refMax:E2}; " + string.Join("; ", diffs));
            var times = arms.Select(_ => new List<double>()).ToArray();
            for (int round = 0; round < rounds + 1; round++)
                for (int j = 0; j < arms.Count; j++)
                {
                    int a = (j + round) % arms.Count;
                    using var ctx = device.CreateSubmitContext();
                    ctx.Begin();
                    KernelSupport.HostToComputeBarrier(ctx.CommandBuffer);
                    for (int i = 0; i < Reps; i++) { arms[a].Rec(ctx.CommandBuffer); KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer); }
                    KernelSupport.ComputeToHostBarrier(ctx.CommandBuffer);
                    var t0 = Stopwatch.GetTimestamp();
                    ctx.SubmitAndWait();
                    if (round > 0) times[a].Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds / Reps);
                }
            double flops = 2.0 * M * K * rows;
            for (int a = 0; a < arms.Count; a++)
            {
                var t = times[a].OrderBy(v => v).ToList();
                double med = t[t.Count / 2];
                Console.WriteLine($"[cm1bench] {sname} N={rows} {arms[a].Name,-22} min {t[0]:F3} med {med:F3} max {t[^1]:F3} ms  ({flops / med / 1e9:F1} TOPS at med)");
            }
        }
        foreach (var k in kerns) k.Dispose();
    }
}
