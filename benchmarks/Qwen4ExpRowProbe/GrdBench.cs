using System.Diagnostics;
using DotLLM.Core.Configuration;
using DotLLM.Vulkan;
using DotLLM.Vulkan.Kernels;

/// <summary>
/// Kernel-only microbench of the qwen4exp gated-residual DOWN (+ inject) projection at prefill (#2239 prefill-B): Q8_0 weight
/// [S*H -> lowRank (+S)], activations rows x S*H. Random weights (timing only). No model load.
/// grdbench [rows=512] [H=2048] [lowRank=256]
/// </summary>
internal static class GrdBench
{
    public static void Run(string[] args)
    {
        int rows = args.Length > 1 ? int.Parse(args[1]) : 512;
        int H = args.Length > 2 ? int.Parse(args[2]) : 2048;
        int lowRank = args.Length > 3 ? int.Parse(args[3]) : 256;
        const int S = 4, Reps = 40;
        int K = S * H, mAll = lowRank + S;
        string spv = Path.Combine(AppContext.BaseDirectory, "spv");
        using var device = VulkanDevice.Create();
        var rnd = new Random(7);

        long rowBytes = (long)K / 32 * 34;
        var wHost = new byte[rowBytes * mAll];
        for (long b = 0; b < wHost.Length / 34; b++)
        {
            BitConverter.TryWriteBytes(wHost.AsSpan((int)(b * 34), 2), (Half)0.01f);
            for (int i = 0; i < 32; i++) wHost[b * 34 + 2 + i] = (byte)rnd.Next(256);
        }
        using var w = device.AllocateDeviceLocal(wHost.Length);
        device.Upload(wHost, w);
        // the split-off inject rows as a separate buffer, like the aliases (a byte range of the same tensor)
        using var wInj = device.AllocateDeviceLocal(rowBytes * S);
        device.Upload(wHost.AsSpan((int)(rowBytes * lowRank), (int)(rowBytes * S)).ToArray(), wInj);

        long n = (long)rows * K;
        var xHost = new float[n]; for (long i = 0; i < n; i++) xHost[i] = (float)(rnd.NextDouble() * 2 - 1);
        using var x = device.AllocateDeviceLocal(n * 4);
        device.Upload(xHost, x);
        using var y = device.AllocateDeviceLocal((long)rows * mAll * 4);
        using var yInj = device.AllocateDeviceLocal((long)rows * S * 4);
        using var xq = device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.PackedBytes(rows, K));
        using var xds = device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.ScaleBytes(rows, K));

        // cold-activation arms: rotate over 6 activation buffers (96 MB of F32 rows, > the 32 MB MALL), like a forward that wrote other data in between
        var xs = Enumerable.Range(0, 6).Select(_ => { var b = device.AllocateDeviceLocal(n * 4); device.Upload(xHost, b); return b; }).ToArray();
        var xqs = Enumerable.Range(0, 6).Select(_ => device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.PackedBytes(rows, K))).ToArray();
        var xdss = Enumerable.Range(0, 6).Select(_ => device.AllocateDeviceLocal(QuantizeQ8_1RowsKernel.ScaleBytes(rows, K))).ToArray();
        int rot = 0;
        using var cm = MatMulQ8_0GemmCoopmatKernel.Create(device, spv);
        using var cmInj = MatMulQ8_0GemmCoopmatKernel.Create(device, spv);
        using var quant = QuantizeQ8_1RowsKernel.TryCreate(device, spv);
        using var mmq = MatMulQ8_0MmqKernel.TryCreate(device, spv);
        using var cm1 = MatMulMmqCm1Kernel.TryCreate(device, spv, QuantizationType.Q8_0);
        using var rms = GroupRmsNormOopF32Kernel.Create(device, spv);
        using var gamma = device.AllocateDeviceLocal(K * 4L);
        device.Upload(Enumerable.Repeat(1.1f, K).ToArray(), gamma);
        using var xn = device.AllocateDeviceLocal(n * 4);
        using var fused = Qwen4ExpGrNormInjectKernel.TryCreate(device, spv);
        Console.WriteLine($"[grdbench] rows={rows} K={K} lowRank={lowRank} coopmat={cm.Variant.SpvFileName} quant={quant is not null} mmq={mmq is not null} cm1={cm1 is not null}");

        var arms = new List<(string Name, Action<nint> Rec)>
        {
            ("grouprms (ref)", c => rms.Record(c, x, gamma, xn, rows, S, H, 1e-6f)),
            ("norm+inject fused", c => fused!.Record(c, x, gamma, xn, wInj, yInj, rows, S, H, 1e-6f)),
            ("coopmat down 256", c => cm.Record(c, w, x, y, lowRank, K, rows)),
            ("coopmat inject 4", c => cmInj.Record(c, wInj, x, yInj, S, K, rows)),
            ("coopmat 256 + 4 (today)", c => { cm.Record(c, w, x, y, lowRank, K, rows); cmInj.Record(c, wInj, x, yInj, S, K, rows); }),
            ("coopmat merged 260", c => cm.Record(c, w, x, y, mAll, K, rows)),
        };
        if (quant is not null)
        {
            arms.Add(("quantize q8_1", c => quant.Record(c, x, xq, xds, rows, K)));
            using (var qc = device.CreateSubmitContext()) { qc.Begin(); for (int i = 0; i < 6; i++) quant.Record(qc.CommandBuffer, xs[i], xqs[i], xdss[i], rows, K); qc.SubmitAndWait(); }
            arms.Add(("COLD coopmat down 256", c => { cm.Record(c, w, xs[rot % 6], y, lowRank, K, rows); rot++; }));
            if (cm1 is not null) arms.Add(("COLD cm1 256 (pre-quantized)", c => { cm1.Record(c, w, xqs[rot % 6], xdss[rot % 6], y, lowRank, K, rows); rot++; }));
            if (mmq is not null) arms.Add(("COLD mmq 256 (pre-quantized)", c => { mmq.Record(c, w, xqs[rot % 6], xdss[rot % 6], y, lowRank, K, rows); rot++; }));
            arms.Add(("COLD norm+inject fused", c => { fused!.Record(c, xs[rot % 6], gamma, xn, wInj, yInj, rows, S, H, 1e-6f); rot++; }));
            if (mmq is not null)
            {
                arms.Add(("mmq 256 (pre-quantized)", c => mmq.Record(c, w, xq, xds, y, lowRank, K, rows)));
                arms.Add(("mmq 260 (pre-quantized)", c => mmq.Record(c, w, xq, xds, y, mAll, K, rows)));
            }
            if (cm1 is not null)
            {
                arms.Add(("cm1 256 (pre-quantized)", c => cm1.Record(c, w, xq, xds, y, lowRank, K, rows)));
                arms.Add(("cm1 260 (pre-quantized)", c => cm1.Record(c, w, xq, xds, y, mAll, K, rows)));
            }
        }

        foreach (var (name, rec) in arms)
        {
            double best = double.MaxValue, sum = 0; int cnt = 0;
            for (int round = 0; round < 5; round++)
            {
                using var ctx = device.CreateSubmitContext();
                ctx.Begin();
                KernelSupport.HostToComputeBarrier(ctx.CommandBuffer);
                for (int i = 0; i < Reps; i++)
                {
                    rec(ctx.CommandBuffer);
                    KernelSupport.ComputeToComputeBarrier(ctx.CommandBuffer);
                }
                KernelSupport.ComputeToHostBarrier(ctx.CommandBuffer);
                var t0 = Stopwatch.GetTimestamp();
                ctx.SubmitAndWait();
                double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds / Reps;
                if (round > 0) { best = Math.Min(best, ms); sum += ms; cnt++; }
            }
            Console.WriteLine($"[grdbench] {name,-26} best {best:F3} ms  mean {sum / cnt:F3} ms  (x80 per pp{rows}: {best * 80:F1} ms)");
        }
    }
}
